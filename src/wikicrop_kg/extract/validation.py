"""Kiểm tra chặt chẽ dẫn chứng nguyên văn (Gate 1 trên ExtractionBlock) và tính toàn vẹn ID."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

from wikicrop_kg.extract.schemas import BlockExtractionResult, EvidenceRef

_WS_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad\u200e\u200f]")
# Single source of truth for polarity/negation regexes (shared by validation.py and schemas_v60.py)
NEG_SUITABILITY_RE = re.compile(
    r"\b(?:không\s+áp\s+dụng|không\s+chịu\s+được|không\s+thích\s+hợp|kém\s+chịu|tránh\s+nơi)\b",
    re.IGNORECASE,
)
CONTRAST_CLAUSE_RE = re.compile(
    r"\b(?:nhưng|tuy\s+nhiên|tuy\s+vậy|tuy|ngược\s+lại|trái\s+lại|mặc\s+dù|dù\s+vậy|song|ngoại\s+trừ|trừ\s+khi)\b",
    re.IGNORECASE,
)
SUSCEPTIBLE_RE = re.compile(
    r"\b(?:nhiễm\s+nhẹ|hơi\s+nhiễm|nhiễm|mẫn\s+cảm|dễ\s+nhiễm|bị\s+hại\s+nặng|cấp\s*[5-9])\b",
    re.IGNORECASE,
)
RESISTANCE_POS_RE = re.compile(r"\b(?:kháng|chống\s+chịu|miễn\s+nhiễm)\b", re.IGNORECASE)
NEG_RESISTANCE_RE = re.compile(r"\b(?:không|kém|chưa|mất|ít)\s+kháng\b", re.IGNORECASE)
NEG_CONTAINS_RE = re.compile(r"\b(?:không\s+chứa|không\s+có|thiếu)\b", re.IGNORECASE)
PEST_INHIBIT_RE = re.compile(r"\b(?:ức\s+chế|tiêu\s+diệt|kháng)\b", re.IGNORECASE)
AVOID_CUE_RE = re.compile(
    r"\b(?:tránh|cấm|không\s+phun|không\s+dùng|không\s+bón|ngưng\s+phun|tuyệt\s+đối\s+không)\b",
    re.IGNORECASE,
)

# Backwards-compatible internal aliases referencing the shared canonical patterns
_NEG_SUITABILITY_RE = NEG_SUITABILITY_RE
_CONTRAST_RE = CONTRAST_CLAUSE_RE
_MILD_INFECTION_RE = SUSCEPTIBLE_RE
_RESISTANCE_RE = RESISTANCE_POS_RE


def _strip_invisibles(text: str) -> str:
    return _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFC", text or "")).replace("\u00a0", " ")


def _normalize_ws(text: str) -> str:
    return _WS_RE.sub(" ", _strip_invisibles(text)).strip()


def _build_punct_tolerant_pattern(norm_q: str) -> re.Pattern[str]:
    """Tạo regex chịu được biến thể gạch nối (-/–/—/−), ngoặc cong và khoảng trắng mà giữ nguyên 100% số/chữ."""
    token_patterns: list[str] = []
    for tok in norm_q.split(" "):
        if not tok:
            continue
        pieces: list[str] = []
        for ch in tok:
            if ch in {"-", "\u2013", "\u2014", "\u2212"}:
                pieces.append(r"[-\u2013\u2014\u2212]")
            elif ch in {'"', "\u201c", "\u201d"}:
                pieces.append(r'["\u201c\u201d]')
            elif ch in {"'", "\u2018", "\u2019"}:
                pieces.append(r"['\u2018\u2019]")
            else:
                pieces.append(re.escape(ch))
        token_patterns.append("".join(pieces))
    return re.compile(r"\s+".join(token_patterns))


def locate_quote_in_clean_text(clean_text: str, quote: str, occurrence_index: int = 0) -> tuple[int, int] | None:
    """Tìm vị trí [char_start, char_end) của quote trong clean_text (exact trước, sau đó chuẩn hóa khoảng trắng/gạch nối)."""
    src = _strip_invisibles(clean_text)
    q = _strip_invisibles(quote).strip()
    if not q or occurrence_index < 0:
        return None

    cursor = 0
    found_start = -1
    for _ in range(occurrence_index + 1):
        pos = src.find(q, cursor)
        if pos < 0:
            found_start = -1
            break
        found_start = pos
        cursor = pos + 1
    if found_start >= 0:
        return found_start, found_start + len(q)

    # Fallback: chuẩn hóa khoảng trắng, gạch nối và HTML entity nhưng KHÔNG bao giờ fuzzy matching số hay chữ
    for cand_q in (q, html.unescape(q)):
        norm_q = _normalize_ws(cand_q)
        if not norm_q:
            continue
        pattern = _build_punct_tolerant_pattern(norm_q)
        matches = list(pattern.finditer(src))
        if occurrence_index < len(matches):
            m = matches[occurrence_index]
            return m.start(), m.end()
    return None


def _rebind_or_verify_evidence(ev: EvidenceRef, chunks_by_id: dict[str, str]) -> tuple[bool, str | None]:
    """Xác thực 1 EvidenceRef; cho phép rebind nếu quote xuất hiện duy nhất ở 1 chunk khác trong cùng block (F-13)."""
    cid = ev.chunk_id
    if cid in chunks_by_id:
        loc = locate_quote_in_clean_text(chunks_by_id[cid], ev.quote, ev.occurrence_index)
        if loc is not None:
            return True, None
        # Chỉ fallback occurrence 0 nếu quote thực sự xuất hiện DUY NHẤT 1 lần trong chunk
        if ev.occurrence_index > 0:
            loc0 = locate_quote_in_clean_text(chunks_by_id[cid], ev.quote, 0)
            loc1 = locate_quote_in_clean_text(chunks_by_id[cid], ev.quote, 1)
            if loc0 is not None and loc1 is None:
                ev.occurrence_index = 0
                return True, None

    # Unique-chunk rebind (F-13): check across all chunks in the same ExtractionBlock
    matched_cids: list[str] = []
    for cand_id, cand_text in chunks_by_id.items():
        if locate_quote_in_clean_text(cand_text, ev.quote, 0) is not None:
            matched_cids.append(cand_id)
    if len(matched_cids) == 1:
        ev.chunk_id = matched_cids[0]
        ev.occurrence_index = 0
        return True, None
    if len(matched_cids) > 1:
        return False, f"AMBIGUOUS_CHUNK_REBIND:{ev.chunk_id}:{ev.quote[:40]}"
    return False, f"EVIDENCE_QUOTE_NOT_FOUND:{ev.chunk_id}:{ev.quote[:60]}"


def _iter_evidence_lists(result: BlockExtractionResult) -> Iterable[tuple[str, list[EvidenceRef]]]:
    for e in result.entities:
        yield e.local_id, e.evidence
    for o in result.trait_observations:
        yield o.local_id, o.evidence
    for p in result.pesticide_guidances:
        yield p.local_id, p.evidence
    for s in result.cultivation_steps:
        yield s.local_id, s.evidence
    for r in result.direct_relations:
        yield r.local_id, r.evidence


def validate_block_extraction(result: BlockExtractionResult, block_dict: dict) -> list[str]:
    """Kiểm tra toàn bộ ràng buộc cấu trúc, tham chiếu local_id, coverage và dẫn chứng nguyên văn."""
    errors: list[str] = []
    if result.block_id != block_dict["block_id"]:
        errors.append(f"BLOCK_ID_MISMATCH:{result.block_id}!={block_dict['block_id']}")
    if result.page_id != block_dict["page_id"]:
        errors.append(f"PAGE_ID_MISMATCH:{result.page_id}!={block_dict['page_id']}")

    chunks_by_id = {c["chunk_id"]: c["clean_text"] for c in block_dict["chunks"]}
    expected_cids = set(chunks_by_id)

    # 1) Check unique local_id across all items
    entities_by_id = {e.local_id: e for e in result.entities}
    entity_ids: set[str] = set()
    all_ids: set[str] = set()
    for e in result.entities:
        if e.local_id in all_ids:
            errors.append(f"DUPLICATE_LOCAL_ID:{e.local_id}")
        all_ids.add(e.local_id)
        entity_ids.add(e.local_id)

    step_ids: set[str] = {s.local_id for s in result.cultivation_steps}
    for coll in (result.trait_observations, result.pesticide_guidances, result.cultivation_steps, result.direct_relations):
        for item in coll:
            if item.local_id in all_ids:
                errors.append(f"DUPLICATE_LOCAL_ID:{item.local_id}")
            all_ids.add(item.local_id)

    # 2) Validate foreign local_id references
    for o in result.trait_observations:
        if o.subject_local_id not in entity_ids:
            errors.append(f"UNKNOWN_SUBJECT:{o.local_id}->{o.subject_local_id}")
    for p in result.pesticide_guidances:
        if p.subject_local_id not in entity_ids:
            errors.append(f"UNKNOWN_SUBJECT:{p.local_id}->{p.subject_local_id}")
        if not p.generic_untargeted and (not p.target_pest_names or not (p.product_names or p.active_ingredient_names)):
            errors.append(f"UNTARGETED_PESTICIDE_FLAG_FALSE:{p.local_id}")
    for s in result.cultivation_steps:
        if s.subject_local_id not in entity_ids:
            errors.append(f"UNKNOWN_SUBJECT:{s.local_id}->{s.subject_local_id}")
        if s.replaces_local_id and s.replaces_local_id not in step_ids:
            errors.append(f"UNKNOWN_REPLACES_REF:{s.local_id}->{s.replaces_local_id}")
    for r in result.direct_relations:
        if r.source_local_id not in entity_ids:
            errors.append(f"UNKNOWN_REL_SOURCE:{r.local_id}->{r.source_local_id}")
        if r.target_local_id not in entity_ids:
            errors.append(f"UNKNOWN_REL_TARGET:{r.local_id}->{r.target_local_id}")
        target_ent = entities_by_id.get(r.target_local_id)
        if r.rel_type == "THUOC_PHAN_LOAI" and target_ent is not None and target_ent.sub_label != "PhanLoaiSinhHoc":
            errors.append(f"INVALID_TAXONOMY_TARGET:{r.local_id}->{target_ent.sub_label}")
        elif r.rel_type == "CO_XUAT_XU_TU" and target_ent is not None and target_ent.sub_label == "DieuKienMoiTruong":
            errors.append(f"INVALID_ORIGIN_TARGET:{r.local_id}->{target_ent.sub_label}")
        elif r.rel_type == "THICH_HOP_VOI":
            qual_norm = _normalize_ws(r.qualifier_text or "")
            if _NEG_SUITABILITY_RE.search(qual_norm) and not _CONTRAST_RE.search(qual_norm):
                errors.append(f"INVERTED_SUITABILITY_POLARITY:{r.local_id}")
            else:
                for ev in r.evidence:
                    q_norm = _normalize_ws(ev.quote)
                    if _NEG_SUITABILITY_RE.search(q_norm) and not _CONTRAST_RE.search(q_norm):
                        errors.append(f"INVERTED_SUITABILITY_POLARITY:{r.local_id}")
                        break
        elif r.rel_type == "KHANG":
            qual_norm = _normalize_ws(r.qualifier_text or "")
            if _MILD_INFECTION_RE.search(qual_norm) and not _RESISTANCE_RE.search(qual_norm):
                errors.append(f"MILD_INFECTION_NOT_KHANG:{r.local_id}")
            else:
                for ev in r.evidence:
                    q_norm = _normalize_ws(ev.quote)
                    if _MILD_INFECTION_RE.search(q_norm) and not _RESISTANCE_RE.search(q_norm):
                        errors.append(f"MILD_INFECTION_NOT_KHANG:{r.local_id}")
                        break

    # 3) Validate coverage covers all chunks in block (no duplicates, no unknown chunk_ids)
    seen_cov_cids: set[str] = set()
    dup_cov_cids: set[str] = set()
    unknown_cov_cids: set[str] = set()
    for cov in result.coverage:
        if cov.chunk_id in seen_cov_cids:
            dup_cov_cids.add(cov.chunk_id)
        seen_cov_cids.add(cov.chunk_id)
        if cov.chunk_id not in expected_cids:
            unknown_cov_cids.add(cov.chunk_id)
    if dup_cov_cids:
        errors.append(f"DUPLICATE_COVERAGE_CHUNKS:{sorted(dup_cov_cids)}")
    if unknown_cov_cids:
        errors.append(f"UNKNOWN_COVERAGE_CHUNKS:{sorted(unknown_cov_cids)}")
    missing_cov = expected_cids - seen_cov_cids
    if missing_cov:
        errors.append(f"MISSING_COVERAGE_CHUNKS:{sorted(missing_cov)}")

    # Numeric intervals must be ordered; leave the correction to Stage 2 repair.
    for obs in result.trait_observations:
        if obs.gia_tri_min is not None and obs.gia_tri_max is not None and obs.gia_tri_min > obs.gia_tri_max:
            errors.append(f"INVERTED_VALUE_RANGE:{obs.local_id}")

    # 4) Verify every EvidenceRef against clean_text (with unique-chunk rebind)
    for item_id, ev_list in _iter_evidence_lists(result):
        if not ev_list:
            errors.append(f"EMPTY_EVIDENCE:{item_id}")
            continue
        for ev in ev_list:
            ok, err = _rebind_or_verify_evidence(ev, chunks_by_id)
            if not ok and err:
                errors.append(f"{item_id}:{err}")

    return errors
