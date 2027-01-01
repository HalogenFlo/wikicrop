"""Xây dựng Tầng 5 (:DoanVanBan) bảo toàn 100% nội dung và gom ExtractionBlock (2.5–4KB)."""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import wikitextparser as wtp

from wikicrop_kg.core.json_utils import content_hash
from wikicrop_kg.ingest.sql_mcr_reader import WikiCorpus
from wikicrop_kg.ingest.table_grid_normalizer import normalize_page_tables
from wikicrop_kg.ingest.wikitext_cleaner import (
    ParsedPageMeta,
    clean_wikitext_fragment,
    inspect_page_metadata,
    strip_non_body_templates_and_tables,
)

_REF_HEADINGS = frozenset({
    "tham khảo",
    "tài liệu tham khảo",
    "xem thêm",
    "liên kết ngoài",
    "chú thích",
    "nguồn tham khảo",
    "references",
    "see also",
    "external links",
})
_HEADING_RE = re.compile(r"^\s*(=+)\s*(.*?)\s*\1\s*$", re.MULTILINE)
_SUBSECTION_HEADING_RE = re.compile(r"(?:^|\n)[ \t]*={1,6}[^\n=]+={1,6}[ \t]*(?:<!--.*?-->[ \t]*)*(?:\n|$)", re.DOTALL)


@dataclass
class TextUnit:
    """Đoạn văn bản chuẩn hóa (:DoanVanBan) làm đơn vị neo Vector & dẫn chứng."""

    unit_id: str
    page_id: int
    order_index: int
    chunk_kind: str  # prose_section | table_row_batch | reference_section | infobox_summary
    heading_path: str
    raw_wikitext: str
    clean_text: str
    char_start: int
    char_end: int
    span_hash: str
    page_type: str = ""
    entity_scope: str = ""
    is_reference_section: bool = False
    exclude_from_retrieval: bool = False


@dataclass
class ExtractionBlock:
    """Gói ngữ cảnh thô (2.5–4KB) đưa vào LLM phi trạng thái từng khối."""

    block_id: str
    page_id: int
    page_title: str
    context_card: dict[str, Any]
    unit_ids: list[str]
    chunks: list[dict[str, str]]  # [{chunk_id, chunk_kind, heading_path, clean_text}]
    rendered_prompt_text: str
    total_chars: int


@dataclass
class Stage1Output:
    """Kết quả toàn Stage 1 cho corpus."""

    pages_meta: list[dict[str, Any]]
    text_units: list[TextUnit]
    extraction_blocks: list[ExtractionBlock]
    stats: dict[str, Any] = field(default_factory=dict)


def _locate_headings(wikitext: str) -> list[tuple[int, int, str]]:
    """Trả về danh sách (pos, level, heading_title) để gắn heading_path cho từng bảng."""
    found: list[tuple[int, int, str]] = []
    for m in _HEADING_RE.finditer(wikitext):
        found.append((m.start(), len(m.group(1)), clean_wikitext_fragment(m.group(2))))
    return found


def _heading_at_offset(headings: list[tuple[int, int, str]], offset: int, default: str = "Giới thiệu") -> str:
    stack: dict[int, str] = {}
    for pos, lvl, title in headings:
        if pos > offset:
            break
        for k in list(stack):
            if k >= lvl:
                del stack[k]
        if title:
            stack[lvl] = title
    if not stack:
        return default
    return " > ".join(stack[k] for k in sorted(stack))


def _split_large_clean_text(text: str, max_chars: int = 3800) -> list[str]:
    """Cắt đoạn văn quá dài theo ranh giới dòng/câu, giữ nguyên văn 100% ký tự."""
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            nl = text.rfind("\n", start, end)
            if nl > start + max_chars // 3:
                end = nl + 1
            else:
                dot = text.rfind(". ", start, end)
                if dot > start + max_chars // 3:
                    end = dot + 1
                else:
                    space = text.rfind(" ", start, end)
                    if space > start + max_chars // 3:
                        end = space + 1
        piece = text[start:end].strip()
        if piece:
            parts.append(piece)
        start = end
    return parts


def _norm_cmp_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip().lower()


def _subtokens(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+|\d+", _norm_cmp_text(text))


def _has_shared_distinguishing_token(title_a: str, title_b: str) -> bool:
    """So sánh token phân biệt giữa hai tiêu đề/tên giống sau khi bỏ tiền tố chung."""
    words_a = re.findall(r"[^\W_]+", _norm_cmp_text(title_a))
    words_b = re.findall(r"[^\W_]+", _norm_cmp_text(title_b))
    prefix_len = 0
    while (
        prefix_len < len(words_a)
        and prefix_len < len(words_b)
        and words_a[prefix_len] == words_b[prefix_len]
    ):
        prefix_len += 1
    rem_a = " ".join(words_a[prefix_len:])
    rem_b = " ".join(words_b[prefix_len:])
    toks_a = set(_subtokens(rem_a))
    toks_b = set(_subtokens(rem_b))
    return bool(toks_a & toks_b)


def _extract_first_prose_paragraph(units: list[TextUnit]) -> str:
    for u in units:
        if u.chunk_kind == "prose_section" and u.clean_text.strip():
            first_para = u.clean_text.strip().split("\n\n", 1)[0].strip()
            return _norm_cmp_text(first_para)
    return ""


def _detect_copy_paste_mismatches(
    active_entries: list[dict[str, Any]],
) -> dict[int, int]:
    """Phát hiện trang nghi copy-paste từ trang khác (0 domain whitelist)."""
    title_to_entry: dict[str, dict[str, Any]] = {}
    for entry in active_entries:
        t_norm = _norm_cmp_text(entry["raw_page"].title)
        if t_norm and t_norm not in title_to_entry:
            title_to_entry[t_norm] = entry

    suspect_of: dict[int, int] = {}

    # 1) infobox TenGiong khớp chính xác tiêu đề trang active khác nhưng không chung token phân biệt
    for entry in active_entries:
        pid = entry["raw_page"].page_id
        title = entry["raw_page"].title
        t_norm = _norm_cmp_text(title)
        tg_norm = _norm_cmp_text(entry["meta"].infobox.get("TenGiong", ""))
        if not tg_norm or tg_norm == t_norm:
            continue
        other = title_to_entry.get(tg_norm)
        if other is not None and other["raw_page"].page_id != pid:
            other_title = other["raw_page"].title
            if _norm_cmp_text(other_title) != t_norm and not _has_shared_distinguishing_token(title, tg_norm):
                suspect_of[pid] = other["raw_page"].page_id

    # 2) Đoạn văn sạch mở đầu (>= 160 ký tự) trùng >= 95% với một trang active khác tiêu đề
    def _match_score(entry: dict[str, Any], lead_norm: str) -> int:
        title = entry["raw_page"].title
        t_norm = _norm_cmp_text(title)
        words = re.findall(r"[^\W_]+", t_norm)
        score = 0
        if (t_norm and t_norm in lead_norm) or (words and all(w in lead_norm for w in words)):
            score += 2
        tg_norm = _norm_cmp_text(entry["meta"].infobox.get("TenGiong", ""))
        if tg_norm and (_has_shared_distinguishing_token(title, tg_norm) or tg_norm == t_norm):
            score += 1
        return score

    long_leads = [e for e in active_entries if len(e["lead_norm"]) >= 160]
    for i in range(len(long_leads)):
        e1 = long_leads[i]
        l1 = e1["lead_norm"]
        t1 = _norm_cmp_text(e1["raw_page"].title)
        for j in range(i + 1, len(long_leads)):
            e2 = long_leads[j]
            t2 = _norm_cmp_text(e2["raw_page"].title)
            if t1 == t2:
                continue
            l2 = e2["lead_norm"]
            if abs(len(l1) - len(l2)) > max(len(l1), len(l2)) * 0.06:
                continue
            if l1 != l2:
                matcher = difflib.SequenceMatcher(None, l1[:500], l2[:500])
                if matcher.quick_ratio() < 0.95 or matcher.ratio() < 0.95:
                    continue
            s1 = _match_score(e1, l1)
            s2 = _match_score(e2, l2)
            pid1 = e1["raw_page"].page_id
            pid2 = e2["raw_page"].page_id
            if s1 > s2:
                suspect_of.setdefault(pid2, pid1)
            elif s2 > s1:
                suspect_of.setdefault(pid1, pid2)
            else:
                hi, lo = max(pid1, pid2), min(pid1, pid2)
                suspect_of.setdefault(hi, lo)

    return suspect_of


def _unit_prompt_len(u: TextUnit, *, with_separator: bool) -> int:
    wrapper_overhead = len(
        f'[CHUNK id="{u.unit_id}" kind="{u.chunk_kind}" heading="{u.heading_path}"]\n\n[/CHUNK]'
    )
    return len(u.clean_text) + wrapper_overhead + (2 if with_separator else 0)


def _group_units_into_blocks(
    extractable_units: list[TextUnit],
    *,
    target_block_chars: int,
    max_block_chars: int,
) -> list[list[TextUnit]]:
    """Gom các TextUnit thành ExtractionBlock giữ nguyên ngữ cảnh câu dẫn nhập + bảng."""
    grouped_chunks: list[list[TextUnit]] = []
    current_group: list[TextUnit] = []
    current_chars = 0

    for u in extractable_units:
        u_len = _unit_prompt_len(u, with_separator=bool(current_group))
        table_chars_in_group = sum(
            len(x.clean_text) for x in current_group if x.chunk_kind == "table_row_batch"
        )
        exceeds_table_merge = (
            u.chunk_kind == "table_row_batch"
            and table_chars_in_group > 0
            and table_chars_in_group + len(u.clean_text) > 2400
        )
        would_split = bool(current_group) and (
            current_chars + u_len > max_block_chars
            or (current_chars >= target_block_chars and current_chars + u_len > target_block_chars + 900)
            or exceeds_table_merge
        )
        if would_split:
            last_chunk = current_group[-1]
            is_lead_in = (
                u.chunk_kind == "table_row_batch"
                and last_chunk.chunk_kind == "prose_section"
                and last_chunk.heading_path == u.heading_path
                and (
                    len(last_chunk.clean_text) <= 500
                    or last_chunk.clean_text.rstrip().endswith((":", "(*)"))
                )
            )
            if is_lead_in:
                if len(current_group) >= 2:
                    lead_chunk = current_group.pop()
                    grouped_chunks.append(current_group)
                    current_group = [lead_chunk]
                    current_chars = _unit_prompt_len(lead_chunk, with_separator=False)
                    u_len = _unit_prompt_len(u, with_separator=True)
                    if current_chars + u_len > max_block_chars + 600:
                        grouped_chunks.append(current_group)
                        current_group = []
                        current_chars = 0
                        u_len = _unit_prompt_len(u, with_separator=False)
                elif current_chars + u_len > max_block_chars + 600:
                    grouped_chunks.append(current_group)
                    current_group = []
                    current_chars = 0
                    u_len = _unit_prompt_len(u, with_separator=False)
            else:
                grouped_chunks.append(current_group)
                current_group = []
                current_chars = 0
                u_len = _unit_prompt_len(u, with_separator=False)

        current_group.append(u)
        current_chars += u_len

    if current_group:
        grouped_chunks.append(current_group)
    return grouped_chunks


def build_stage1_artifacts(
    corpus: WikiCorpus,
    *,
    output_dir: Path | None = None,
    target_block_chars: int = 2600,
    max_block_chars: int = 4000,
) -> Stage1Output:
    """Chạy toàn bộ Stage 1 trên WikiCorpus và xuất artifact JSONL quyết định."""
    pages_meta_dicts: list[dict[str, Any]] = []
    all_units: list[TextUnit] = []
    all_blocks: list[ExtractionBlock] = []
    active_entries: list[dict[str, Any]] = []

    table_agg_stats = {
        "tables_total": 0,
        "empty_tables_skipped": 0,
        "no_bang_header_tables": 0,
        "rowspan_tables": 0,
        "colspan_tables": 0,
        "total_data_rows": 0,
        "total_batches": 0,
    }
    page_type_counts: dict[str, int] = {}

    for raw_page in corpus.pages:
        meta: ParsedPageMeta = inspect_page_metadata(
            raw_page.wikitext,
            page_id=raw_page.page_id,
            title=raw_page.title,
            is_redirect_flag=raw_page.is_redirect_flag,
        )
        page_type_counts[meta.page_type] = page_type_counts.get(meta.page_type, 0) + 1

        meta_record: dict[str, Any] = {
            "page_id": raw_page.page_id,
            "title_db": raw_page.title_db,
            "title": raw_page.title,
            "page_latest": raw_page.page_latest,
            "page_type": meta.page_type,
            "redirect_target": meta.redirect_target,
            "infobox_type": meta.infobox_type,
            "infobox": meta.infobox,
            "morphology_ids": meta.morphology_ids,
            "ncbi_txids": meta.ncbi_txids,
            "has_gen_section": meta.has_gen_section,
            "plantdb_id": raw_page.plantdb_id,
            "wiki_approval_status": raw_page.wiki_approval_status,
            "categories": raw_page.categories,
            "resolved_links": raw_page.resolved_links,
            "unresolved_redlinks": raw_page.unresolved_redlinks,
            "flags": meta.flags,
            "entity_scope": meta.entity_scope,
            "page_hash": content_hash(raw_page.wikitext),
        }
        pages_meta_dicts.append(meta_record)

        if meta.page_type in {"redirect", "junk"}:
            continue

        nfc = unicodedata.normalize("NFC", raw_page.wikitext or "")
        headings = _locate_headings(nfc)

        # 1) Normalize all wikitables on this page
        norm_tables, t_stats = normalize_page_tables(
            nfc,
            section_locator=lambda offset, _h=headings: _heading_at_offset(_h, offset),
            batch_size=8,
        )
        for k in table_agg_stats:
            table_agg_stats[k] += t_stats[k]

        # 2) Extract prose & table chunks interleaved in exact section order
        prose_wikitext = strip_non_body_templates_and_tables(nfc, table_placeholders=True)
        parsed_prose = wtp.parse(prose_wikitext)
        page_units: list[TextUnit] = []
        cursor_offset = 0
        unit_seq = 0
        emitted_table_indices: set[int] = set()
        ref_table_indices: set[int] = set()
        table_token_re = re.compile(r"@@WIKICROP_TABLE_(\d+)@@")
        is_excluded_page_type = meta.page_type in {"main_page", "redirect", "junk"}

        def _append_unit(
            kind: str,
            heading: str,
            raw_src: str,
            clean_src: str,
            _pid: int = raw_page.page_id,
            _units: list[TextUnit] = page_units,
            _page_type: str = meta.page_type,
            _entity_scope: str = meta.entity_scope,
            _excl_page: bool = is_excluded_page_type,
        ) -> None:
            nonlocal cursor_offset, unit_seq
            if not clean_src.strip():
                return
            is_ref = kind == "reference_section"
            excl_retrieval = bool(_excl_page or is_ref)
            for sub_idx, sub_clean in enumerate(_split_large_clean_text(clean_src, max_chars=3800)):
                uid = f"u:{_pid}:{unit_seq:04d}"
                start = cursor_offset
                end = start + len(sub_clean)
                cursor_offset = end + 1
                _units.append(
                    TextUnit(
                        unit_id=uid,
                        page_id=_pid,
                        order_index=unit_seq,
                        chunk_kind=kind,
                        heading_path=heading,
                        raw_wikitext=raw_src if sub_idx == 0 else "",
                        clean_text=sub_clean,
                        char_start=start,
                        char_end=end,
                        span_hash=content_hash(sub_clean),
                        page_type=_page_type,
                        entity_scope=_entity_scope,
                        is_reference_section=is_ref,
                        exclude_from_retrieval=excl_retrieval,
                    )
                )
                unit_seq += 1

        if meta.infobox:
            infobox_lines = [f"{k}: {v}" for k, v in meta.infobox.items()]
            _append_unit(
                "infobox_summary",
                f"Hộp thông tin ({meta.infobox_type or 'Infobox'})",
                "",
                "\n".join(infobox_lines),
            )

        # Section-level prose extraction
        section_stack: dict[int, str] = {}
        for sec in parsed_prose.sections:
            sec_title = clean_wikitext_fragment(sec.title or "")
            lvl = sec.level
            if lvl > 0:
                for k in list(section_stack):
                    if k >= lvl:
                        del section_stack[k]
                if sec_title:
                    section_stack[lvl] = sec_title
                heading_path = " > ".join(section_stack[k] for k in sorted(section_stack)) or "Nội dung"
            else:
                heading_path = "Giới thiệu"

            # In wikitextparser, sec.contents does not include sec's own heading; take only text before child '=' heading
            own_raw = _SUBSECTION_HEADING_RE.split(sec.contents, maxsplit=1)[0]
            leaf_low = (sec_title or heading_path).lower().strip()
            in_ref_heading = any(
                part.lower().strip() in _REF_HEADINGS for part in heading_path.split(">")
            ) or leaf_low in _REF_HEADINGS
            kind = "reference_section" if in_ref_heading else "prose_section"

            pos = 0
            for tm in table_token_re.finditer(own_raw):
                prose_part = own_raw[pos : tm.start()]
                clean_part = clean_wikitext_fragment(prose_part)
                if clean_part:
                    _append_unit(kind, heading_path, prose_part.strip(), clean_part)
                tbl_idx = int(tm.group(1))
                if tbl_idx not in emitted_table_indices and tbl_idx < len(norm_tables):
                    emitted_table_indices.add(tbl_idx)
                    tbl_res = norm_tables[tbl_idx]
                    if not tbl_res.is_empty_shell:
                        if in_ref_heading:
                            ref_table_indices.add(tbl_idx)
                            for batch in tbl_res.batches:
                                _append_unit("reference_section", batch.heading_path, batch.raw_wikitext, batch.clean_text)
                        else:
                            for batch in tbl_res.batches:
                                _append_unit("table_row_batch", batch.heading_path, batch.raw_wikitext, batch.clean_text)
                pos = tm.end()
            tail_part = own_raw[pos:]
            clean_tail = clean_wikitext_fragment(tail_part)
            if clean_tail:
                _append_unit(kind, heading_path, tail_part.strip(), clean_tail)

        # 3) Append any trailing table not covered by a section span
        for tbl_idx, tbl_res in enumerate(norm_tables):
            if tbl_idx in emitted_table_indices or tbl_idx in ref_table_indices or tbl_res.is_empty_shell:
                continue
            tbl_heading = getattr(tbl_res, "heading_path", None) or (tbl_res.batches[0].heading_path if tbl_res.batches else "")
            tbl_leaf_low = tbl_heading.lower()
            tbl_in_ref = any(part.strip() in _REF_HEADINGS for part in tbl_leaf_low.split(">"))
            tbl_kind = "reference_section" if tbl_in_ref else "table_row_batch"
            for batch in tbl_res.batches:
                _append_unit(tbl_kind, batch.heading_path, batch.raw_wikitext, batch.clean_text)

        # Guarantee every non-redirect, non-junk page has at least 1 DoanVanBan (100% Coverage Gate)
        if not page_units:
            fallback_clean = clean_wikitext_fragment(nfc) or raw_page.title
            _append_unit("prose_section", "Tổng quan", nfc, fallback_clean)

        all_units.extend(page_units)
        active_entries.append(
            {
                "raw_page": raw_page,
                "meta": meta,
                "meta_record": meta_record,
                "page_units": page_units,
                "lead_norm": _extract_first_prose_paragraph(page_units),
            }
        )

    # 4) Cross-page copy-paste mismatch detection
    suspect_of = _detect_copy_paste_mismatches(active_entries)
    for entry in active_entries:
        raw_page = entry["raw_page"]
        meta = entry["meta"]
        meta_record = entry["meta_record"]
        page_units = entry["page_units"]
        other_pid = suspect_of.get(raw_page.page_id)
        if other_pid is not None and "source_copy_paste_mismatch" not in meta.flags:
            meta.flags.append("source_copy_paste_mismatch")
        if meta_record["flags"] is not meta.flags:
            meta_record["flags"] = list(meta.flags)

        # 5) Group non-reference units into coarse ExtractionBlocks (2.6–4KB target)
        # v7: Do NOT fall back to page_units[:1] when a page only contains reference units.
        extractable_units = [u for u in page_units if u.chunk_kind != "reference_section" and not u.is_reference_section]

        base_context_card: dict[str, Any] = {
            "page_id": raw_page.page_id,
            "title": raw_page.title,
            "page_type": meta.page_type,
            "entity_scope": meta.entity_scope,
            "infobox_type": meta.infobox_type,
            "infobox": meta.infobox,
            "categories": raw_page.categories,
            "plantdb_id": raw_page.plantdb_id,
            "morphology_ids": meta.morphology_ids,
            "ncbi_txids": meta.ncbi_txids,
            "has_gen_section": meta.has_gen_section,
            "resolved_links": list(raw_page.resolved_links),
            "unresolved_redlinks": list(raw_page.unresolved_redlinks),
            "flags": list(meta.flags),
        }
        if other_pid is not None:
            base_context_card["copy_paste_suspect_of"] = other_pid

        grouped_chunks = _group_units_into_blocks(
            extractable_units,
            target_block_chars=target_block_chars,
            max_block_chars=max_block_chars,
        )

        for b_idx, group in enumerate(grouped_chunks):
            block_context_card = dict(base_context_card)
            if b_idx > 0:
                prev_last = grouped_chunks[b_idx - 1][-1]
                if prev_last.heading_path == group[0].heading_path:
                    tail = prev_last.clean_text.strip()[-280:]
                    if tail:
                        block_context_card["preceding_section_tail"] = tail

            chunk_dicts = [
                {
                    "chunk_id": u.unit_id,
                    "chunk_kind": u.chunk_kind,
                    "heading_path": u.heading_path,
                    "clean_text": u.clean_text,
                    "is_reference_section": u.is_reference_section,
                    "exclude_from_retrieval": u.exclude_from_retrieval,
                }
                for u in group
            ]
            rendered_parts = [
                f'[CHUNK id="{u.unit_id}" kind="{u.chunk_kind}" heading="{u.heading_path}"]\n{u.clean_text}\n[/CHUNK]'
                for u in group
            ]
            rendered = "\n\n".join(rendered_parts)
            all_blocks.append(
                ExtractionBlock(
                    block_id=f"blk:{raw_page.page_id}:{b_idx:03d}",
                    page_id=raw_page.page_id,
                    page_title=raw_page.title,
                    context_card=block_context_card,
                    unit_ids=[u.unit_id for u in group],
                    chunks=chunk_dicts,
                    rendered_prompt_text=rendered,
                    total_chars=len(rendered),
                )
            )

    stats = {
        **corpus.stats,
        "page_type_counts": page_type_counts,
        "text_units_total": len(all_units),
        "extraction_blocks_total": len(all_blocks),
        **table_agg_stats,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / "pages.jsonl").open("w", encoding="utf-8") as fh:
            for item in pages_meta_dicts:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        with (output_dir / "text_units.jsonl").open("w", encoding="utf-8") as fh:
            for u in all_units:
                fh.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
        with (output_dir / "extraction_blocks.jsonl").open("w", encoding="utf-8") as fh:
            for blk in all_blocks:
                fh.write(json.dumps(asdict(blk), ensure_ascii=False) + "\n")
        with (output_dir / "stage1_report.json").open("w", encoding="utf-8") as fh:
            json.dump(stats, fh, ensure_ascii=False, indent=2)

    return Stage1Output(
        pages_meta=pages_meta_dicts,
        text_units=all_units,
        extraction_blocks=all_blocks,
        stats=stats,
    )
