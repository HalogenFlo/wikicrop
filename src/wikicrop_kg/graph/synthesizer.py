"""Bộ tổng hợp chứng cứ GraphRAG (mặc định tất định offline, tùy chọn OpenAI-compatible LLM)."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key, strip_json_fences
from wikicrop_kg.extract.agy_transport import ExtractorPort
from wikicrop_kg.graph.graphrag_index import (
    _PHASE_KEYWORDS,
    _TAXON_KEY_PREFIXES,
    _content_tokens,
    _detect_phase_intents,
    _load_ontology_json,
    _phases_compatible,
    _plain_vi_tokens,
    has_taxonomy_query_intent,
    score_aux_intents_clause_max,
)
from wikicrop_kg.graph.graphrag_query import (
    GraphRAGAnswer,
    _has_global_synthesis_intent,
    classify_query_mode,
)
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
from wikicrop_kg.verify.pesticide_safety_gate import format_banned_bvtv_warning

_SYNTH_LEX = load_vi_normalization_lexicon()
_SYNTH_AUX_PROTOS: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(p) for p in (v.get("prototypes_vi") or ()) if str(p).strip())
    for k, v in (_load_ontology_json("agronomic_concepts.json").get("aux_intent_prototypes") or {}).items()
    if isinstance(v, dict)
}
_SENT_SPLIT_RE = re.compile(
    r"(?<!\d)(?<!\bal\.)(?<!\bTS\.)(?<!\bThS\.)(?<!\bPGS\.)(?<!\bGS\.)(?<!\bTP\.)(?<!\bsp\.)(?<!\bvar\.)(?<!\bsubsp\.)(?<!\bcv\.)(?<!\b[A-ZĐ]\.)(?<=[.!?])\s+(?!\(\d{4}[a-z]?\))(?=[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ0-9\"'(])"
    r"|\n+"
    r"|(?<=[^\s])\s+(?=STT:\s*\d+)",
    re.UNICODE,
)
_DANGLING_CITATION_OPENER_RE = re.compile(r"^\s*\(\d{4}[a-z]?\)")
_CITATION_YEAR_PAREN_RE = re.compile(r"\(\s*(?:19|20)\d{2}[a-z]?\s*\)")
_BARE_COLOR_PEST_WORDS = frozenset({"nâu", "xanh", "đỏ", "vàng", "trắng", "đen", "xám", "tím", "hồng"})


def _concrete_label(e: dict[str, Any]) -> str:
    """Resolve concrete entity label even when Neo4j returns `nhan` as a list or abstract super-label."""
    _abstract = {"ThucTheCayTrong", "KhaiNiemMien"}
    raw = e.get("sub_label") or e.get("label")
    if isinstance(raw, str) and raw.strip() and raw.strip() not in _abstract:
        return raw.strip()
    nhan = e.get("nhan") if e.get("nhan") is not None else e.get("labels")
    if isinstance(nhan, list):
        for x in nhan:
            xs = str(x or "").strip()
            if xs and xs not in _abstract:
                return xs
        return str(nhan[0]).strip() if nhan else ""
    return str(nhan or raw or "").strip()


def _trim_at_word_boundary(text: str, max_chars: int) -> str:
    """Cắt chuỗi theo ranh giới câu hoặc ranh giới từ, tuyệt đối không cắt giữa từ."""
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) <= max_chars:
        return s
    if max_chars <= 0:
        return ""
    window = s[: max_chars + 1]
    out = ""
    for sep in (". ", "; ", " | "):
        pos = window.rfind(sep)
        if pos >= max(20, int(max_chars * 0.5)):
            out = window[: pos + (1 if sep == ". " else 0)].strip()
            break
    if not out:
        ws = window.rfind(" ")
        out = window[:ws].strip(" ,;|") if ws > 0 else s[:max_chars].strip()
    # Balance dangling unmatched '(' introduced by truncation (e.g. "(Lần 1: ...;").
    if out.count("(") > out.count(")"):
        stack: list[int] = []
        for idx, ch in enumerate(out):
            if ch == "(":
                stack.append(idx)
            elif ch == ")" and stack:
                stack.pop()
        if stack:
            trimmed_p = out[: stack[0]].rstrip(" -—;,:.")
            if trimmed_p:
                out = trimmed_p
    return out


def _split_complete_sentences(text: str, *, max_sent_chars: int | None = None) -> list[str]:
    """Tách đoạn văn / bảng thành các câu hoàn chỉnh (không làm gãy số thập phân như 7.5 hay EC 2.5)."""
    raw = (text or "").strip()
    if not raw:
        return []
    parts = [re.sub(r"\s+", " ", p).strip() for p in _SENT_SPLIT_RE.split(raw) if len(p.strip()) >= 8]
    if max_sent_chars is None or max_sent_chars <= 0:
        return parts
    out: list[str] = []
    for p in parts:
        if len(p) <= max_sent_chars:
            out.append(p)
            continue
        sub_parts = [sp.strip() for sp in re.split(r"\s*\|\s*|\s*;\s+", p) if len(sp.strip()) >= 8]
        if len(sub_parts) > 1:
            buf = ""
            for sp in sub_parts:
                cand = f"{buf} | {sp}".strip(" |") if buf else sp
                if len(cand) <= max_sent_chars:
                    buf = cand
                else:
                    if buf:
                        out.append(buf)
                    buf = sp if len(sp) <= max_sent_chars else _trim_at_word_boundary(sp, max_sent_chars)
            if buf:
                out.append(buf)
        else:
            out.append(_trim_at_word_boundary(p, max_sent_chars))
    return out


_V60_TOPO_COMM_HEADER_RE = re.compile(
    r"^Bao\s+gồm\s+\d+\s+nút\s+liên\s+kết\s+quanh:[^.]*\.\s*"
    r"(?:Cây\s+trồng/giống\s+nổi\s+bật:[^.]*\.\s*)?"
    r"(?:Quan\s+hệ\s+chính:[^.]*\.\s*)?",
    re.IGNORECASE,
)


def _compact_community_excerpt(query: str, text: str, max_chars: int = 320) -> str:
    """Rút trích trọn câu liên quan nhất trong báo cáo cộng đồng theo ngân sách ký tự (bỏ tiêu đề topo v6.0)."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if cleaned.startswith("Bao gồm ") and "nút liên kết quanh:" in cleaned:
        stripped = _V60_TOPO_COMM_HEADER_RE.sub("", cleaned).strip()
        # Also remove standalone "Cây trồng/giống nổi bật: ..." boilerplate if nothing agronomic follows
        stripped = re.sub(r"^Cây\s+trồng/giống\s+nổi\s+bật:[^.]*\.\s*", "", stripped, flags=re.IGNORECASE).strip()
        cleaned = stripped
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    q_toks = set(_content_tokens(query))
    sents = _split_complete_sentences(cleaned, max_sent_chars=max_chars)
    if not sents:
        return _trim_at_word_boundary(cleaned, max_chars)
    scored = []
    for idx, s in enumerate(sents):
        stoks = set(_content_tokens(s))
        ov = len(q_toks & stoks) if q_toks else 0
        has_num = 1 if re.search(r"\d", s) else 0
        scored.append((ov, has_num, -idx, s))
    scored.sort(reverse=True)
    picked: list[str] = []
    cur_len = 0
    for _ov, _hn, _idx, s in scored:
        add_len = len(s) + (1 if picked else 0)
        if cur_len + add_len > max_chars:
            if not picked:
                picked.append(_trim_at_word_boundary(s, max_chars))
                cur_len = len(picked[0])
            continue
        picked.append(s)
        cur_len += add_len
        if cur_len >= max_chars:
            break
    return " ".join(picked).strip()


def _split_query_clauses_for_synth(query: str) -> list[set[str]]:
    raw = (query or "").strip()
    if not raw:
        return []
    segs = re.split(
        r"(?:[,;:]|\s+(?:và|với|so\s+với|cùng\s+với|hay|hoặc|khác\s+gì|đối\s+chiếu|giữa)\s+)",
        raw,
        flags=re.IGNORECASE | re.UNICODE,
    )
    clauses: list[set[str]] = []
    for seg in segs:
        toks = set(_content_tokens(seg))
        if toks:
            clauses.append(toks)
    return clauses


_SYNTH_SCAFFOLD_TOKS = frozenset(str(x) for x in (_SYNTH_LEX.get("synth_scaffold_toks") or ()))


_BVTV_FORMULATION_RE = re.compile(
    r"\b[A-Za-z0-9-]+\s*\d+(?:[.,]\d+)?\s*(?:EC|WP|WG|SC|SL|ND|BTN|SP|BHN|EW|ME|FS|GR|AS)\b",
    re.IGNORECASE,
)
_PEST_PHRASE_RE = re.compile(
    r"\b((?:bệnh|sâu|rầy|rệp|bọ|nhện|nấm|tuyến\s+trùng)\s+([^\s,;?!()\"“”]+(?:\s+[^\s,;?!()\"“”]+){0,2}))",
    re.IGNORECASE | re.UNICODE,
)


def _extract_query_pest_phrases(query: str, entities: list[dict[str, Any]] | None = None) -> list[str]:
    qn = norm_vi_key(query or "")
    phrases: list[str] = []
    # Entity-first pest targets from SauBenh
    for e in entities or ():
        if _concrete_label(e) != "SauBenh":
            continue
        for raw_nm in [e.get("ten") or e.get("ten_chinh") or "", *(e.get("cach_goi") or [])]:
            nm = norm_vi_key(str(raw_nm or ""))
            if (
                nm
                and nm not in _BARE_COLOR_PEST_WORDS
                and nm in qn
                and re.search(rf"(?<!\w){re.escape(nm)}(?!\w)", qn)
                and nm not in phrases
            ):
                phrases.append(nm)
    for m in _PEST_PHRASE_RE.finditer(qn):
        full_ph = m.group(1).strip()
        tail_ph = m.group(2).strip()
        tail_ph = re.sub(
            r"\s+(?:gây|hại|trên|của|cho|bằng|là|gì|nào|có|và|hoặc|ở|tại|cần|nên|này|đó|"
            r"không|chưa|được|hay|cấp|mức|thế|sao|nhất|phải)\b.*$",
            "",
            tail_ph,
        ).strip()
        tail_ph = re.sub(r"\s+(?:tốt|khá|nhiều|nặng|nhẹ|mạnh|kém)$", "", tail_ph).strip()
        tail_ph = re.sub(r"^(?:của|cho|trên|ở|tại|về|cần|nên|này|đó)\b.*$", "", tail_ph).strip()
        if not tail_ph or tail_ph in {"hại", "hại chính", "nào", "gì", "chính"}:
            continue
        head_tok = full_ph.split()[0]
        if tail_ph in _BARE_COLOR_PEST_WORDS or head_tok in {"rầy", "rệp", "bọ", "nhện"}:
            cand = f"{head_tok} {tail_ph}".strip()
        else:
            cand = tail_ph
        cand = re.sub(r"\s+", " ", cand).strip()
        if cand and cand not in _BARE_COLOR_PEST_WORDS and cand not in phrases:
            phrases.append(cand)
    return phrases


_SYNTH_DANGLING_ANAPHORA_RE = re.compile(
    r"^(?:kỹ thuật này|phương pháp này|cách này|cách làm này|biện pháp này|quy trình này|điều này)\b",
    re.IGNORECASE,
)
_RAW_META_INFOBOX_RE = re.compile(
    r"^(?:TenGiong|TenCayTrong|TenLoai|CacLoai|XuatXu|NguonGoc|TacGia|Ho|Bo|Chi|MaGiong)\s*:",
    re.IGNORECASE,
)
_TABLE_ROW_START_RE = re.compile(
    r"(?:^|\s|\|)\s*(?=STT\s*:\s*\d+|Tên\s+giống(?:\s+[^|:\n;]{1,25})?\s*:)",
    re.IGNORECASE,
)
_TABLE_VAR_NAME_RE = re.compile(
    r"Tên\s+giống(?:\s+[^|:\n;]{1,25})?\s*:\s*([^|\n;]+)",
    re.IGNORECASE,
)
_V60_SEMI_INFOBOX_RE = re.compile(
    r"^Cây\s+trồng\s+[^;]+;\s*(?:Giới|Bộ|Họ|Chi|Loài|CacLoai)\b",
    re.IGNORECASE,
)
_BINOMIAL_IN_TEXT_RE = re.compile(r"\bLoài\s+([A-Z][a-z]+\s+[a-z]+)\b")


def _split_table_aware_units(text: str) -> list[tuple[str, str]]:
    """Tách đoạn văn dạng bảng nhiều giống thành các đơn vị hàng nguyên tử `(row_variety_norm, chunk_text)`."""
    raw = (text or "").strip()
    if not raw:
        return []
    var_matches = list(_TABLE_VAR_NAME_RE.finditer(raw))
    if len(var_matches) < 2 and not (var_matches and re.search(r"\bSTT\s*:\s*\d+", raw, re.IGNORECASE)):
        return [("", s) for s in _split_complete_sentences(raw)]
    parts = [p.strip(" |") for p in _TABLE_ROW_START_RE.split(raw) if p and p.strip(" |")]
    rows: list[tuple[str, str]] = []
    # Ghép `STT: N` đi liền với hàng `Tên giống: ...` kế tiếp
    i = 0
    while i < len(parts):
        cur = parts[i]
        if re.fullmatch(r"STT\s*:\s*\d+", cur, re.IGNORECASE) and i + 1 < len(parts) and _TABLE_VAR_NAME_RE.search(parts[i + 1]):
            cur = f"{cur} | {parts[i + 1]}"
            i += 2
        else:
            i += 1
        m_v = _TABLE_VAR_NAME_RE.search(cur)
        r_var_norm = norm_vi_key(m_v.group(1).strip()) if m_v else ""
        if len(cur) >= 8:
            rows.append((r_var_norm, _trim_at_word_boundary(cur, 420)))
    return rows


def _score_evidence_text(
    text: str,
    q_toks: set[str],
    clause_tok_sets: list[set[str]],
    q_nums: set[str],
    want_quant: bool,
    *,
    anchor_surfaces: list[str] | None = None,
    has_tax_intent: bool = False,
    has_origin_intent: bool = False,
    has_pest_intent: bool = False,
    has_cult_intent: bool = False,
    pest_query_phrases: list[str] | None = None,
    kind_bonus: float = 0.0,
    orig_idx: int = 0,
) -> float:
    t_toks = set(_content_tokens(text))
    if not t_toks:
        return -1.0
    ov = len(q_toks & t_toks) / max(1, len(q_toks)) if q_toks else 0.0
    clause_hits = sum(1 for cset in clause_tok_sets if cset and (cset & t_toks))
    text_no_cit_yr = _CITATION_YEAR_PAREN_RE.sub(" ", text)
    has_num = bool(re.search(r"(?<![A-Za-zÀ-ỹĐđ0-9])\d+(?:[.,]\d+)?(?![A-Za-zĐđ0-9])", text_no_cit_yr))
    t_nums = set(re.findall(r"\d+(?:[.,]\d+)?", text_no_cit_yr))
    num_match = len(q_nums & t_nums) if q_nums else 0
    quant_bonus = (0.9 if (want_quant and has_num) else (0.25 if has_num else 0.0)) + 0.6 * num_match

    t_norm = norm_vi_key(text)
    anchor_bonus = 0.0
    anchor_toks: set[str] = set()
    if anchor_surfaces:
        for surf in anchor_surfaces:
            anchor_toks.update(_content_tokens(surf))
            if len(surf) >= 2 and surf in t_norm and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", t_norm):
                anchor_bonus = 2.4
                break
    generic_q_toks = {"cây", "giống", "vườn", "trồng", "nào", "gì", "loại", "loài", "bao", "nhiêu"}
    non_anchor_q_toks = {tok for tok in (q_toks - anchor_toks) if tok not in generic_q_toks and len(tok) >= 2}
    specific_tok_bonus = (
        2.2 * (len(non_anchor_q_toks & t_toks) / len(non_anchor_q_toks))
        if non_anchor_q_toks
        else 0.0
    )

    intent_bonus = 0.0
    if has_tax_intent and (
        any(k in t_norm for k in ("thuoc_phan_loai", "tenloai:", "cacloai:", "ho:", "bo:", "chi:", "danh pháp", "họ thực vật"))
        or ("bao_gom" in t_norm and bool(re.search(r"\b[a-z]+(?:aceae|ales)\b", t_norm)))
        or (
            "bao_gom" in t_norm
            and bool(re.search(r"\b(?:[a-z]+(?:aceae|ales)|[A-Z][a-z]{2,}\s+[a-z]{2,})\b", text))
        )
        or (
            not _V60_SEMI_INFOBOX_RE.match(text.strip())
            and bool(re.search(r"(?<![A-Za-zÀ-ỹĐđ])[A-Z][a-z]{3,}\s+[a-z]{3,}(?![A-Za-zÀ-ỹĐđ])", text))
            and not re.search(r"(?<![A-Za-zÀ-ỹĐđ])(?:Khi|Sau|Cho|Theo|Trong|Do|Qua|Cung|Giup|Mang|Thuong|Hoac|Tuy|Ngoai)\s+[a-z]{3,}", text)
        )
        or _V60_SEMI_INFOBOX_RE.match(text.strip())
    ):
        intent_bonus += 5.5
    if has_origin_intent:
        if any(k in t_norm for k in ("co_xuat_xu_tu", "co_nguon_goc_tu", "duoc_chon_tao_boi", "xuatxu:", "tacgia:", "tacgiadonvi:", "xuất xứ", "nguồn gốc", "chọn tạo", "lai tạo", "nhập nội", "công nhận", "tổ hợp lai")):
            intent_bonus += 2.2
        if re.search(r"\b(?:19|20)\d{2}\b", text):
            intent_bonus += 0.6
    if has_pest_intent:
        has_bvtv_code = bool(_BVTV_FORMULATION_RE.search(text))
        has_pest_match = bool(
            pest_query_phrases
            and any(re.search(rf"(?<!\w){re.escape(pp)}(?!\w)", t_norm) for pp in pest_query_phrases)
        )
        if (
            not has_pest_match
            and not pest_query_phrases
            and any(k in t_norm for k in ("phòng trừ", "đặc trị", "kháng bệnh", "chống chịu", "bi_hai_boi", "khang"))
            and any(m.group(1) in t_norm for m in _PEST_PHRASE_RE.finditer(t_norm))
        ):
            has_pest_match = True
        if has_bvtv_code:
            if pest_query_phrases and not has_pest_match:
                intent_bonus -= 3.5
            else:
                intent_bonus += 3.2
        elif has_pest_match:
            intent_bonus += 2.0
    if has_cult_intent:
        has_cult_quant = bool(
            re.search(r"(?:\d+(?:[.,]\d+)?\s*(?:cm|mm|m|kg|g|tấn|tạ|ngày|tháng|cây/m2|cây/ha|vụ)\b|cây/m2)", t_norm)
            or (has_num and bool(re.search(r"\b(?:cm|mm|m|kg|g|tấn|tạ|ngày|tháng|vụ)\b", t_norm)))
            or bool(re.search(r"\bvụ\s+(?:đông\s+xuân|hè\s+thu|xuân|mùa|thu\s+đông|chiêm)\b", t_norm))
        )
        has_cult_op = bool(
            re.search(r"\b(?:luống|liếp|cày|bừa|rạch|rãnh|hàng|hốc|bón|vôi|gieo|trồng|khoảng\s+cách|mật\s+độ)\b", t_norm)
        )
        if has_cult_quant and has_cult_op:
            intent_bonus += 2.6
        elif (
            non_anchor_q_toks
            and (non_anchor_q_toks & t_toks)
            and re.search(
                r"\b(?:không\s+trồng\s+xen|hạn\s+chế\s+trồng\s+xen|trồng\s+xen|xen\s+canh|luân\s+canh|gốc\s+ghép|"
                r"tỉa\s+cành|tạo\s+tán|xử\s+lý\s+ra\s+hoa|bao\s+trái)\b",
                t_norm,
            )
        ):
            intent_bonus += 2.2
    if not has_num and not _BVTV_FORMULATION_RE.search(text) and any(
        k in t_norm for k in ("theo khuyến cáo", "đúng kỹ thuật", "tùy điều kiện")
    ):
        intent_bonus -= 2.2
    if _SYNTH_DANGLING_ANAPHORA_RE.match(text.strip()):
        intent_bonus -= 2.4
    if _DANGLING_CITATION_OPENER_RE.match(text.strip()):
        intent_bonus -= 5.0

    return round(
        ov * 3.5 + clause_hits * 0.9 + quant_bonus + anchor_bonus + specific_tok_bonus + intent_bonus + kind_bonus - 0.01 * orig_idx,
        4,
    )


class OfflineEvidenceSynthesizer(ExtractorPort):
    """Bộ tổng hợp tất định offline từ evidence_context (mặc định không đặt trần ký tự)."""

    model_name = "offline-deterministic-bench"

    def __init__(self, embed_fn: Any = None, *, max_answer_chars: int | None = None) -> None:
        self._embed_fn = embed_fn
        self.max_answer_chars: int | None = (
            int(max_answer_chars) if (max_answer_chars is not None and int(max_answer_chars) > 0) else None
        )

    def synthesize(self, query: str, facts: list[dict[str, Any]]) -> str:
        """Tạo nhanh câu trả lời tổng hợp từ danh sách facts cho một truy vấn."""
        prompt = json.dumps(
            {
                "query": query,
                "mode_used": "local",
                "facts": facts,
                "entities": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
            ensure_ascii=False,
        )
        raw_json, *_ = self.extract_raw(prompt, "", {})
        return str(json.loads(raw_json).get("answer") or "")

    def extract_raw(
        self,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        repair_context: str | None = None,
        timeout_s: float | None = 60,
        max_output_tokens: int = 4096,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
        del repair_context, schema, timeout_s, max_output_tokens, model_override
        obj = json.loads(prompt)
        query_str = str(obj.get("query") or "")
        if "communities" in obj and "query" in obj and "Map" in system_prompt:
            q_toks = set(_content_tokens(query_str))
            comms = obj.get("communities") or []
            matched_keys: list[str] = []
            points: list[str] = []
            for c in comms:
                hay = " ".join([
                    str(c.get("tieu_de", "")),
                    str(c.get("tom_tat", "")),
                    " ".join(str(x) for x in (c.get("target_entities") or [])),
                ])
                c_toks = set(_content_tokens(hay))
                if (not q_toks or (q_toks & c_toks)) and c.get("tom_tat"):
                    matched_keys.append(str(c.get("community_key", "")))
                    points.append(_compact_community_excerpt(query_str, str(c["tom_tat"]), max_chars=300))
            payload = {
                "relevant": bool(points),
                "key_points": points[:4],
                "community_keys": [k for k in matched_keys if k],
            }
            return json.dumps(payload, ensure_ascii=False), 0, 0, self.model_name

        query_for_scoring = re.sub(r"\(\s*(?:cùng|tức|ví dụ)[^)]*\)", " ", query_str, flags=re.IGNORECASE)
        q_norm = norm_vi_key(query_str)
        q_scoring_norm = norm_vi_key(query_for_scoring)
        raw_q_toks = set(_content_tokens(query_for_scoring))
        q_toks = (raw_q_toks - _SYNTH_SCAFFOLD_TOKS) or raw_q_toks
        _clause_extra_scaffold = frozenset({
            "định", "lượng", "mốc", "áp", "dụng", "thông", "số",
            "lưu", "ý", "ghi", "nhận", "giá", "trị", "kỹ", "thuật",
            "thực", "hành", "khâu",
        })
        raw_clause_tok_sets = [
            (ct - _SYNTH_SCAFFOLD_TOKS) or ct
            for ct in _split_query_clauses_for_synth(query_for_scoring)
            if (ct - _SYNTH_SCAFFOLD_TOKS)
        ]
        filtered_clause_tok_sets = [
            ct for ct in raw_clause_tok_sets if len(ct - _clause_extra_scaffold) >= 2
        ]
        clause_tok_sets = filtered_clause_tok_sets if filtered_clause_tok_sets else raw_clause_tok_sets
        q_nums = set(re.findall(r"(?<![A-Za-zĐđ])\d+(?:[.,]\d+)?(?![A-Za-zĐđ])", query_for_scoring))
        _aux_sc, _aux_dense = score_aux_intents_clause_max(
            query_for_scoring,
            _SYNTH_AUX_PROTOS,
            cache_namespace="synth_aux_v75",
            embed_fn=self._embed_fn,
        )
        _aux_thr = 0.20 if _aux_dense else 0.14
        want_quant = bool(q_nums) or _aux_sc.get("quant_numeric_ask", 0.0) >= _aux_thr
        has_tax_intent = has_taxonomy_query_intent(query_for_scoring)["is_tax"] or _aux_sc.get("taxonomy_lookup", 0.0) >= _aux_thr
        has_origin_intent = _aux_sc.get("origin_pedigree_ask", 0.0) >= _aux_thr
        has_material_ask_intent = _aux_sc.get("material_usage_ask", 0.0) >= _aux_thr
        has_pest_intent = (
            has_material_ask_intent
            or _aux_sc.get("pest_damage_or_control", 0.0) >= _aux_thr
        )
        has_cult_intent = bool(_detect_phase_intents(query_for_scoring)) or _aux_sc.get("soil_env_trait", 0.0) >= _aux_thr
        pest_query_phrases = _extract_query_pest_phrases(query_for_scoring, obj.get("entities") or []) if has_pest_intent else []

        alias_to_bucket: dict[str, str] = {}
        ordered_entity_buckets: list[str] = []
        matched_anchor_surfaces: list[str] = []

        def _add_anchor_surface(surf: str) -> None:
            sn = norm_vi_key(surf)
            if sn and len(sn) >= 2 and sn not in matched_anchor_surfaces:
                matched_anchor_surfaces.append(sn)
            for part in re.findall(r"\(([^)]+)\)", surf or ""):
                pn = norm_vi_key(part)
                if pn and len(pn) >= 2 and pn not in matched_anchor_surfaces:
                    matched_anchor_surfaces.append(pn)
            base_no_paren = norm_vi_key(re.sub(r"\([^)]*\)", " ", surf or ""))
            if base_no_paren and len(base_no_paren) >= 2 and base_no_paren not in matched_anchor_surfaces:
                matched_anchor_surfaces.append(base_no_paren)
            for tok in re.findall(r"\b[A-Za-zĐđ]+\d+[A-Za-z0-9-]*\b", surf or ""):
                tn = norm_vi_key(tok)
                if tn and len(tn) >= 2 and tn not in matched_anchor_surfaces:
                    matched_anchor_surfaces.append(tn)

        for qs_a, qs_b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query_str):
            _add_anchor_surface((qs_a or qs_b).strip())

        from wikicrop_kg.graph.entity_linker_v712 import (
            fuzzy_match_single_word_entity,
            match_flexible_alnum_code,
            match_unaccented_window,
        )
        from wikicrop_kg.web.answer_formatter import fuzzy_match_entity_in_query

        def _synth_surf_hit(sf_raw: str, sf_norm: str, ent_obj: dict[str, Any]) -> bool:
            if not sf_norm:
                return False
            if sf_norm in q_norm and re.search(rf"(?<!\w){re.escape(sf_norm)}(?!\w)", q_norm):
                return True
            if any(ch.isdigit() for ch in sf_norm) and match_flexible_alnum_code(sf_norm, q_norm) is not None:
                return True
            return bool(
                (len(sf_norm.split()) >= 2 or any(ch.isdigit() for ch in sf_norm))
                and match_unaccented_window(sf_norm, q_norm) is not None
            )

        for e in obj.get("entities") or []:
            canon_raw = str(e.get("ten") or e.get("ten_chinh") or "")
            canon = norm_vi_key(canon_raw)
            if not canon:
                continue
            elabel = _concrete_label(e)
            is_domain_subj = elabel in {"CayTrong", "GiongCay", "PhanNhomGiong", "SanPhamVatTu", "HoatChatDuongChat", "SauBenh", "TacGiaDonVi", "DiaDanh", "PhanLoaiSinhHoc", "NhomCay"}
            matched_ent_hit = False
            if is_domain_subj and _synth_surf_hit(canon_raw, canon, e):
                if canon not in ordered_entity_buckets:
                    ordered_entity_buckets.append(canon)
                _add_anchor_surface(canon_raw)
                matched_ent_hit = True
            alias_to_bucket[canon] = canon
            for al in e.get("cach_goi") or []:
                an = norm_vi_key(str(al or ""))
                if an:
                    alias_to_bucket.setdefault(an, canon)
                    if is_domain_subj and len(an) >= 3 and _synth_surf_hit(str(al or ""), an, e):
                        if canon not in ordered_entity_buckets:
                            ordered_entity_buckets.append(canon)
                        _add_anchor_surface(str(al or ""))
                        matched_ent_hit = True
            if (
                is_domain_subj
                and not matched_ent_hit
                and (
                    fuzzy_match_entity_in_query(query_str, e) is not None
                    or (
                        elabel in {"HoatChatDuongChat", "SanPhamVatTu", "SauBenh", "CayTrong"}
                        and fuzzy_match_single_word_entity(query_str, e) is not None
                    )
                )
            ):
                if canon not in ordered_entity_buckets:
                    ordered_entity_buckets.append(canon)
                _add_anchor_surface(canon_raw)

        def _bucket_for_name(name: str) -> str:
            nk = norm_vi_key(name or "")
            if not nk:
                return "chung"
            return alias_to_bucket.get(nk, nk)

        parent_crop_buckets: set[str] = set()
        anchor_crop_surfaces: list[str] = list(matched_anchor_surfaces)
        crop_entities_by_canon: dict[str, dict[str, Any]] = {}
        for e in obj.get("entities") or []:
            canon = norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
            elabel = _concrete_label(e)
            if canon and (elabel == "CayTrong" or str(e.get("entity_key") or "").startswith(("crop:", "caytrong:"))):
                crop_entities_by_canon[canon] = e
        for r in obj.get("relationships") or []:
            if str(r.get("rel_type") or "") == "BAO_GOM":
                b_src_r = _bucket_for_name(str(r.get("src_name") or ""))
                b_dst_r = _bucket_for_name(str(r.get("dst_name") or ""))
                sk_r = str(r.get("src_key") or "")
                if (sk_r.startswith(("crop:", "caytrong:")) or b_src_r in crop_entities_by_canon) and b_dst_r in ordered_entity_buckets:
                    parent_crop_buckets.add(b_src_r)
        for c_canon, ce in crop_entities_by_canon.items():
            if c_canon in ordered_entity_buckets or c_canon in parent_crop_buckets or any(
                ob.startswith(f"{c_canon} ") for ob in ordered_entity_buckets
            ):
                parent_crop_buckets.add(c_canon)
                for s_c in (ce.get("ten") or "", *(ce.get("cach_goi") or [])):
                    scn = norm_vi_key(str(s_c or ""))
                    if scn and len(scn) >= 2 and scn not in anchor_crop_surfaces:
                        anchor_crop_surfaces.append(scn)

        bucket_items: dict[str, list[tuple[float, str, dict[str, str] | None]]] = {}
        bucket_order: list[str] = []
        fact_subject_buckets: set[str] = set()

        def _add_bucket_item(bkey: str, score: float, text: str, cit: dict[str, str] | None) -> None:
            clean_t = re.sub(r"\s+", " ", (text or "")).strip()
            if not clean_t:
                return
            if bkey not in bucket_items:
                bucket_items[bkey] = []
                bucket_order.append(bkey)
            bucket_items[bkey].append((score, clean_t, cit))

        wanted_phases_synth = _detect_phase_intents(query_for_scoring)
        is_pure_cult_phase_q = (
            bool(wanted_phases_synth)
            and not has_pest_intent
            and not has_tax_intent
            and len(clause_tok_sets) <= 1
            and not any(
                k in q_scoring_norm
                for k in ("năng suất", "thời gian sinh trưởng", "khối lượng", "chiều cao", "hàm lượng", "độ ngọt", "brix")
            )
        )
        has_specific_plant_buckets = any(
            str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
            and norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) in ordered_entity_buckets
            for e in (obj.get("entities") or [])
        )
        connected_plant_buckets: set[str] = set()
        for r_conn in obj.get("relationships") or []:
            if str(r_conn.get("rel_type") or "") in {"BAO_GOM", "LUAN_CANH_VOI", "XEN_CANH_VOI", "CO_NGUON_GOC_TU"}:
                bs_c = _bucket_for_name(str(r_conn.get("src_name") or ""))
                bd_c = _bucket_for_name(str(r_conn.get("dst_name") or ""))
                if bs_c in ordered_entity_buckets and bd_c:
                    connected_plant_buckets.add(bd_c)
                if bd_c in ordered_entity_buckets and bs_c:
                    connected_plant_buckets.add(bs_c)

        safe_facts = [f for f in (obj.get("facts") or []) if not f.get("source_quarantined")]
        emitted_full_bvtv_warn = False
        for idx_f, f in enumerate(safe_facts):
            ftype = f.get("fact_type")
            subj = str(f.get("subject_name") or "").strip()
            fact_text = ""
            if ftype == "QuanSatTinhTrang":
                trait = str(f.get("trait_name") or "").strip()
                rv = str(f.get("raw_value") or "").strip()
                ur = str(f.get("unit_raw") or "").strip()
                val = f"{rv} {ur}".strip() if (ur and not rv.lower().endswith(ur.lower()) and ur.lower() not in rv.lower()) else rv
                extra_ctx = ", ".join(x for x in [str(f.get("season") or ""), *(f.get("location_names") or [])[:1]] if x)
                suffix = f" ({extra_ctx})" if extra_ctx else ""
                if val:
                    head = f"{subj} {trait}".strip()
                    fact_text = f"{head}: {val}{suffix}".strip() if head else f"{val}{suffix}".strip()
                else:
                    fallback_q = str(f.get("summary") or "").strip()
                    if not fallback_q:
                        for ev_item in f.get("evidence") or []:
                            if isinstance(ev_item, dict) and str(ev_item.get("quote") or "").strip():
                                fallback_q = str(ev_item["quote"]).strip()
                                break
                    if fallback_q:
                        if subj and not fallback_q.lower().startswith(subj.lower()):
                            fact_text = f"{subj}: {fallback_q}"
                        else:
                            fact_text = fallback_q
            elif ftype == "HuongDanDacTri":
                pests = ", ".join(f.get("target_pests") or [])
                mats = ", ".join(f.get("materials") or [])
                dosage = str(f.get("dosage_text") or "").strip()
                timing = str(f.get("timing_text") or "").strip()
                tail_dt = _trim_at_word_boundary(f"{dosage} {timing}".strip(), 260)
                warn = format_banned_bvtv_warning(f)
                if warn:
                    if not emitted_full_bvtv_warn:
                        emitted_full_bvtv_warn = True
                    else:
                        warn = "[Cảnh báo pháp lý: thuốc BVTV cấm hoặc rút khỏi danh mục]"
                if pests and mats:
                    fact_text = f"{subj} phòng trừ {pests} bằng {mats} {tail_dt}".strip()
                elif pests:
                    fact_text = f"{subj} phòng trừ {pests} {tail_dt}".strip()
                elif mats:
                    fact_text = f"{subj} dùng {mats} {tail_dt}".strip()
                else:
                    fact_text = f"{subj} {tail_dt}".strip()
                if warn:
                    fact_text = f"{fact_text} {warn}".strip()
            elif ftype == "BuocCanhTac":
                avoid = ", ".join(f.get("avoid_materials") or [])
                extra = f" (tránh: {avoid})" if avoid else ""
                summ = str(f.get("summary") or "").strip()
                warn = format_banned_bvtv_warning(f)
                if warn:
                    if not emitted_full_bvtv_warn:
                        emitted_full_bvtv_warn = True
                    else:
                        warn = "[Cảnh báo pháp lý: thuốc BVTV cấm hoặc rút khỏi danh mục]"
                warn_txt = f" {warn}" if warn else ""
                if subj and summ and not summ.lower().startswith(subj.lower()):
                    fact_text = f"{subj}: {summ}{extra}{warn_txt}".strip()
                else:
                    fact_text = f"{subj} {summ}{extra}{warn_txt}".strip()

            if fact_text:
                ev_list = [ev for ev in (f.get("evidence") or []) if isinstance(ev, dict) and ev.get("unit_id")]
                cit_obj = (
                    {
                        "source_id": str(ev_list[0]["unit_id"]),
                        "page_title": str(ev_list[0].get("page_title") or subj),
                        "quote": _trim_at_word_boundary(str(ev_list[0].get("quote") or fact_text), 220),
                    }
                    if ev_list
                    else (
                        {"source_id": str(f["fact_id"]), "page_title": subj, "quote": _trim_at_word_boundary(fact_text, 220)}
                        if f.get("fact_id")
                        else None
                    )
                )
                bkey = _bucket_for_name(subj or (ev_list[0].get("page_title") if ev_list else ""))
                if bkey and bkey != "chung":
                    fact_subject_buckets.add(bkey)
                sc = _score_evidence_text(
                    fact_text,
                    q_toks,
                    clause_tok_sets,
                    q_nums,
                    want_quant,
                    anchor_surfaces=matched_anchor_surfaces,
                    has_tax_intent=has_tax_intent,
                    has_origin_intent=has_origin_intent,
                    has_pest_intent=has_pest_intent,
                    has_cult_intent=has_cult_intent,
                    pest_query_phrases=pest_query_phrases,
                    kind_bonus=0.65,
                    orig_idx=idx_f,
                )
                if ftype == "QuanSatTinhTrang":
                    trait_toks_f = set(_content_tokens(str(f.get("trait_name") or "")))
                    if trait_toks_f and (trait_toks_f & q_toks):
                        sc = round(sc + 1.6 * (len(trait_toks_f & q_toks) / max(1, len(trait_toks_f))), 4)
                    elif (has_origin_intent or has_pest_intent) and not want_quant and not (trait_toks_f & q_toks):
                        sc = round(sc - 1.5, 4)
                elif ftype == "BuocCanhTac":
                    if wanted_phases_synth:
                        fp = str(f.get("phase") or "").strip().lower()
                        if fp and _phases_compatible(fp, wanted_phases_synth):
                            sc = round(sc + (1.8 if fp in wanted_phases_synth else 1.4), 4)
                        elif fp and not _phases_compatible(fp, wanted_phases_synth) and is_pure_cult_phase_q:
                            sc = round(sc - 1.2, 4)
                    if len(fact_text) > 220 and not has_cult_intent and not has_pest_intent:
                        sc = round(sc - 0.8, 4)
                elif ftype == "HuongDanDacTri":
                    if has_pest_intent:
                        sc = round(sc + (2.4 if has_material_ask_intent else 1.4), 4)
                    mat_hit = any(
                        len(mn) >= 3 and re.search(rf"(?<!\w){re.escape(mn)}(?!\w)", q_norm)
                        for mn in (norm_vi_key(str(m or "")) for m in (f.get("materials") or []))
                        if mn
                    )
                    pest_hit = any(
                        len(pn) >= 3 and re.search(rf"(?<!\w){re.escape(pn)}(?!\w)", q_norm)
                        for pn in (norm_vi_key(str(p or "")) for p in (f.get("target_pests") or []))
                        if pn
                    )
                    if mat_hit:
                        sc = round(sc + 3.2, 4)
                    if pest_hit:
                        sc = round(sc + 2.2, 4)
                    elif pest_query_phrases and (f.get("target_pests") or []):
                        sc = round(sc - 4.0, 4)
                _add_bucket_item(bkey, sc, fact_text, cit_obj)

        # Nhận diện neo mã giống cụ thể trong câu hỏi để khóa phạm vi hàng bảng Wikipedia (chặn OM5451 -> OM19)
        from wikicrop_kg.graph.graphrag_query import _STAGE_OR_VIT_RE, _is_iupac_chemical_formula

        queried_variety_codes: set[str] = {
            norm_vi_key(tok)
            for tok in re.findall(r"\b(?:[A-Za-zĐđ]{1,5}[-.]?\d{1,5}[A-Za-z0-9.-]*)\b", query_str)
            if tok.upper() not in {"KG", "V5", "V6", "V7", "F1", "F2", "NPK", "DAP", "KCL", "BVTV", "EC", "WP", "SC", "SL", "PH", "CM", "MM", "HA"}
            and not re.match(r"^(?:ph\d|tcvn\d*|qcvn\d*|iso\d*|\d+(?:ec|wp|wg|sc|sl|sp|gr)\b)", tok, re.IGNORECASE)
            and not _is_iupac_chemical_formula(tok)
            and not _STAGE_OR_VIT_RE.fullmatch(tok.replace("-", ""))
        }
        variety_anchor_norms = []
        for e in obj.get("entities") or []:
            if _concrete_label(e) not in {"GiongCay", "PhanNhomGiong"}:
                continue
            for raw_vn in [e.get("ten") or e.get("ten_chinh") or "", *(e.get("cach_goi") or [])]:
                vn = norm_vi_key(str(raw_vn or ""))
                if (
                    len(vn) >= 2
                    and vn in q_norm
                    and re.search(rf"(?<!\w){re.escape(vn)}(?!\w)", q_norm)
                    and vn not in variety_anchor_norms
                ):
                    variety_anchor_norms.append(vn)
        strict_row_filter = bool(queried_variety_codes or variety_anchor_norms)
        is_global_intent = bool(
            obj.get("mode_used") == "global"
            or _has_global_synthesis_intent(query_str)
            or norm_vi_key(query_str).startswith(("tổng hợp ", "tong hop ", "tổng quan ", "tong quan "))
            or (
                obj.get("mode_used") != "local"
                and classify_query_mode(query_str, embed_fn=self._embed_fn) == "global"
            )
        )
        is_global_intent_pre = is_global_intent
        explicit_plant_targets = bool(ordered_entity_buckets and has_specific_plant_buckets and not is_global_intent_pre)

        raw_units = [u for u in (obj.get("text_units") or []) if not u.get("source_quarantined")]
        for idx_u, u in enumerate(raw_units):
            txt = str(u.get("clean_text") or u.get("noi_dung") or "")
            if not txt:
                continue
            ptitle = str(u.get("page_title") or u.get("trang_nguon") or "")
            uid = str(u.get("unit_id") or u.get("chunk_id") or "")
            if (strict_row_filter or explicit_plant_targets) and ptitle:
                ptn_u = norm_vi_key(ptitle)
                pt_bare_u = re.sub(
                    r"^(?:cây|giống|kỹ thuật trồng và chăm sóc|danh sách giống|các giống)\s+",
                    "",
                    ptn_u,
                ).strip()
                is_list_or_guide_page = bool(re.match(r"^(?:danh sách|các giống|kỹ thuật trồng)\b", ptn_u))
                is_exact_parent_crop = bool(pt_bare_u) and (
                    pt_bare_u in anchor_crop_surfaces
                    or pt_bare_u in parent_crop_buckets
                )
                matches_queried_var = any(
                    va and (va in ptn_u or ptn_u in va) for va in variety_anchor_norms
                ) or any(
                    re.search(rf"(?<!\w){re.escape(vc)}(?!\w)", ptn_u) for vc in queried_variety_codes
                )
                matches_target_or_connected = (
                    ptn_u in ordered_entity_buckets
                    or pt_bare_u in ordered_entity_buckets
                    or ptn_u in connected_plant_buckets
                    or pt_bare_u in connected_plant_buckets
                )
                if ptn_u and not matches_queried_var and not is_exact_parent_crop and not is_list_or_guide_page and not matches_target_or_connected:
                    continue
            bkey = _bucket_for_name(ptitle or uid)
            table_units = _split_table_aware_units(txt)
            if not table_units:
                table_units = [("", _trim_at_word_boundary(txt, 360))]
            for s_idx, (row_var_norm, sent) in enumerate(table_units):
                s_strip = sent.strip()
                if _RAW_META_INFOBOX_RE.match(s_strip):
                    continue
                if s_strip.startswith("#") or (len(s_strip) <= 55 and s_strip.endswith(":")) or (len(s_strip.split()) <= 3 and not re.search(r"\d", s_strip)):
                    continue
                if row_var_norm and strict_row_filter:
                    row_matches_var = any(
                        (va and (va in row_var_norm or row_var_norm in va))
                        for va in variety_anchor_norms
                    )
                    row_matches_code = any(
                        re.search(rf"(?<!\w){re.escape(vc)}(?!\w)", row_var_norm)
                        for vc in queried_variety_codes
                    )
                    if not (row_matches_var or row_matches_code):
                        # Loại bỏ hàng của giống khác (vd đang hỏi OM5451 -> bỏ hàng Lúa OM19 / OM6377)
                        continue
                sc = _score_evidence_text(
                    sent,
                    q_toks,
                    clause_tok_sets,
                    q_nums,
                    want_quant,
                    anchor_surfaces=matched_anchor_surfaces,
                    has_tax_intent=has_tax_intent,
                    has_origin_intent=has_origin_intent,
                    has_pest_intent=has_pest_intent,
                    has_cult_intent=has_cult_intent,
                    pest_query_phrases=pest_query_phrases,
                    kind_bonus=0.60 - 0.015 * idx_u,
                    orig_idx=s_idx,
                )
                if wanted_phases_synth:
                    s_plain = _plain_vi_tokens(sent)
                    hit_wanted_ph = any(len(s_plain & _PHASE_KEYWORDS.get(wp, set())) >= 1 for wp in wanted_phases_synth)
                    hit_wrong_ph = any(
                        op not in wanted_phases_synth and len(s_plain & _PHASE_KEYWORDS.get(op, set())) >= 2
                        for op in _PHASE_KEYWORDS
                    )
                    if hit_wanted_ph:
                        sc = round(sc + 1.8, 4)
                    elif hit_wrong_ph and is_pure_cult_phase_q and has_cult_intent:
                        sc = round(sc - 1.2, 4)
                cit_obj = (
                    {"source_id": uid, "page_title": ptitle, "quote": _trim_at_word_boundary(sent, 220)}
                    if uid
                    else None
                )
                _add_bucket_item(bkey, sc, sent, cit_obj)

        taxon_owner_bucket: dict[str, str] = {}
        if ordered_entity_buckets:
            raw_rels_list = obj.get("relationships") or []
            for r in raw_rels_list:
                if str(r.get("rel_type") or "") == "THUOC_PHAN_LOAI":
                    dk_r = str(r.get("dst_key") or "")
                    b_s = _bucket_for_name(str(r.get("src_name") or ""))
                    if dk_r.startswith(_TAXON_KEY_PREFIXES) and (b_s in ordered_entity_buckets or b_s in parent_crop_buckets):
                        owner = b_s if b_s in ordered_entity_buckets else ordered_entity_buckets[0]
                        taxon_owner_bucket.setdefault(dk_r, owner)
            for _step in range(4):
                changed = False
                for r in raw_rels_list:
                    if str(r.get("rel_type") or "") == "BAO_GOM":
                        sk_r, dk_r = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
                        if dk_r in taxon_owner_bucket and sk_r.startswith(_TAXON_KEY_PREFIXES) and sk_r not in taxon_owner_bucket:
                            taxon_owner_bucket[sk_r] = taxon_owner_bucket[dk_r]
                            changed = True
                if not changed:
                    break

        known_active_buckets = set(ordered_entity_buckets) | set(bucket_items.keys()) | parent_crop_buckets
        for idx_r, r in enumerate(obj.get("relationships") or []):
            r_txt = f"{r.get('src_name', '')} {r.get('rel_type', '')} {r.get('dst_name', '')}".strip()
            if not r_txt:
                continue
            b_src = _bucket_for_name(str(r.get("src_name") or ""))
            b_dst = _bucket_for_name(str(r.get("dst_name") or ""))
            rt_str = str(r.get("rel_type") or "")
            sk_r = str(r.get("src_key") or "")
            dk_r = str(r.get("dst_key") or "")
            is_tax_rel = rt_str in {"THUOC_PHAN_LOAI", "BAO_GOM"} and has_tax_intent
            is_tax_pair = (rt_str == "THUOC_PHAN_LOAI") or (
                rt_str == "BAO_GOM"
                and (
                    (sk_r.startswith(_TAXON_KEY_PREFIXES) and dk_r.startswith(_TAXON_KEY_PREFIXES))
                    or (r.get("src_label") == "PhanLoaiSinhHoc" and r.get("dst_label") == "PhanLoaiSinhHoc")
                )
            )
            if (
                b_src not in known_active_buckets
                and b_dst not in known_active_buckets
                and not is_tax_rel
            ):
                continue
            if has_tax_intent and is_tax_pair and ordered_entity_buckets:
                if b_src in ordered_entity_buckets:
                    bkey = b_src
                elif b_dst in ordered_entity_buckets:
                    bkey = b_dst
                elif dk_r in taxon_owner_bucket:
                    bkey = taxon_owner_bucket[dk_r]
                elif sk_r in taxon_owner_bucket:
                    bkey = taxon_owner_bucket[sk_r]
                else:
                    bkey = ordered_entity_buckets[0]
            elif b_src in ordered_entity_buckets:
                bkey = b_src
            elif b_dst in ordered_entity_buckets:
                bkey = b_dst
            elif b_src in known_active_buckets:
                bkey = b_src
            elif b_dst in known_active_buckets:
                bkey = b_dst
            else:
                bkey = ordered_entity_buckets[0] if ordered_entity_buckets else b_src
            sc = _score_evidence_text(
                r_txt,
                q_toks,
                clause_tok_sets,
                q_nums,
                want_quant,
                anchor_surfaces=matched_anchor_surfaces,
                has_tax_intent=has_tax_intent,
                has_origin_intent=has_origin_intent,
                has_pest_intent=has_pest_intent,
                has_cult_intent=has_cult_intent,
                pest_query_phrases=pest_query_phrases,
                kind_bonus=0.6,
                orig_idx=idx_r,
            )
            if has_tax_intent and is_tax_pair and sc < 5.0:
                sc = round(sc + 5.5, 4)
            has_resist_cue = any(k in q_norm for k in ("kháng", "chống chịu"))
            if (
                has_pest_intent
                or has_resist_cue
                or any(k in q_norm for k in ("sâu bệnh", "bệnh hại", "sâu hại"))
            ) and rt_str in {"BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM"}:
                if has_material_ask_intent and not has_resist_cue:
                    rel_pest_bonus = 1.2
                else:
                    rel_pest_bonus = 4.2 if rt_str in {"KHANG", "CHONG_CHIU"} else 3.2
                sc = round(sc + rel_pest_bonus, 4)
            if has_origin_intent and rt_str in {"CO_XUAT_XU_TU", "CO_NGUON_GOC_TU", "DUOC_CHON_TAO_BOI"}:
                sc = round(sc + 4.0, 4)
            _add_bucket_item(bkey, sc, r_txt, None)

        comm_items: list[tuple[float, str, dict[str, str] | None]] = []
        seen_comm_snippets: set[str] = set()
        for pt in obj.get("global_map_points") or []:
            kps = [str(x) for x in (pt.get("key_points") or []) if str(x).strip()]
            cks = [str(x) for x in (pt.get("community_keys") or []) if str(x).strip()]
            for idx_k, kp in enumerate(kps):
                ex = _compact_community_excerpt(query_str, kp, max_chars=280)
                if ex and ex not in seen_comm_snippets:
                    seen_comm_snippets.add(ex)
                    ck = cks[idx_k] if idx_k < len(cks) else (cks[0] if cks else "")
                    cit_c = {"source_id": ck, "page_title": ck, "quote": _trim_at_word_boundary(kp, 200)} if ck else None
                    sc = _score_evidence_text(
                        ex,
                        q_toks,
                        clause_tok_sets,
                        q_nums,
                        want_quant,
                        anchor_surfaces=matched_anchor_surfaces,
                        has_tax_intent=has_tax_intent,
                        has_origin_intent=has_origin_intent,
                        has_pest_intent=has_pest_intent,
                        has_cult_intent=has_cult_intent,
                        pest_query_phrases=pest_query_phrases,
                        kind_bonus=0.5,
                        orig_idx=idx_k,
                    )
                    comm_items.append((sc, ex, cit_c))

        for idx_c, c in enumerate(obj.get("communities") or []):
            if c.get("tom_tat"):
                ex = _compact_community_excerpt(query_str, str(c["tom_tat"]), max_chars=280)
                ck = str(c.get("community_key") or "")
                if ex and ex not in seen_comm_snippets:
                    seen_comm_snippets.add(ex)
                    cit_c = (
                        {"source_id": ck, "page_title": str(c.get("tieu_de") or ""), "quote": _trim_at_word_boundary(str(c.get("tom_tat") or ""), 200)}
                        if ck
                        else None
                    )
                    sc = _score_evidence_text(
                        ex,
                        q_toks,
                        clause_tok_sets,
                        q_nums,
                        want_quant,
                        anchor_surfaces=matched_anchor_surfaces,
                        has_tax_intent=has_tax_intent,
                        has_origin_intent=has_origin_intent,
                        has_pest_intent=has_pest_intent,
                        has_cult_intent=has_cult_intent,
                        pest_query_phrases=pest_query_phrases,
                        kind_bonus=0.4,
                        orig_idx=idx_c,
                    )
                    comm_items.append((sc, ex, cit_c))

        sorted_buckets: dict[str, list[tuple[float, str, dict[str, str] | None]]] = {}
        for bk in bucket_order:
            items_sorted = sorted(bucket_items[bk], key=lambda item: (-item[0], item[1]))
            deduped: list[tuple[float, str, dict[str, str] | None]] = []
            seen_norms: list[str] = []
            seen_tok_sets: list[set[str]] = []
            seen_num_sigs: list[list[str]] = []
            for sc, txt, cit in items_sorted:
                tn = norm_vi_key(txt)
                t_set = set(_content_tokens(tn))
                num_sig = re.findall(r"\d+(?:[.,]\d+)?", tn)
                is_near_dup = any(
                    tn == prev
                    or (len(tn) >= 25 and tn in prev)
                    or (
                        num_sig == prev_nums
                        and len(t_set) >= 6
                        and len(prev_ts) >= 6
                        and (len(t_set & prev_ts) / max(1, len(t_set | prev_ts))) >= 0.86
                    )
                    for prev, prev_ts, prev_nums in zip(seen_norms, seen_tok_sets, seen_num_sigs)
                )
                if is_near_dup:
                    continue
                seen_norms.append(tn)
                seen_tok_sets.append(t_set)
                seen_num_sigs.append(num_sig)
                deduped.append((sc, txt, cit))
            if deduped:
                sorted_buckets[bk] = deduped

        # Fail CLOSED when explicit target entities are present but have zero focus buckets
        has_explicit_target = bool(ordered_entity_buckets or matched_anchor_surfaces)
        all_crop_surfaces = {
            norm_vi_key(str(s_c or ""))
            for ce in crop_entities_by_canon.values()
            for s_c in (ce.get("ten") or "", *(ce.get("cach_goi") or []))
            if norm_vi_key(str(s_c or ""))
        }
        overshadowed_crop_surfaces = {
            c_surf
            for c_surf in all_crop_surfaces
            if any(
                va != c_surf and re.search(rf"(?<!\w){re.escape(c_surf)}(?!\w)", va)
                for va in variety_anchor_norms
            )
        }

        def _is_focus_bucket(bk: str) -> bool:
            if bk == "chung":
                return False
            if bk in ordered_entity_buckets or bk in parent_crop_buckets:
                return True
            if is_global_intent and bk in fact_subject_buckets:
                if len(ordered_entity_buckets) >= 2 and has_specific_plant_buckets:
                    return False
                if len(ordered_entity_buckets) == 1 and has_specific_plant_buckets:
                    target_b = ordered_entity_buckets[0]
                    return bk == target_b or bk.startswith(f"{target_b} ") or target_b in bk or bk in connected_plant_buckets
                return True
            if re.search(r"\b(?:kỹ thuật trồng|trồng và chăm sóc|chăm sóc|quy trình trồng|hướng dẫn trồng)\b", bk) and any(
                len(surf) >= 2 and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", bk)
                for surf in anchor_crop_surfaces
            ):
                return True
            if any(
                len(surf) >= 2
                and (surf not in overshadowed_crop_surfaces or bk == surf)
                and surf in bk
                and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", bk)
                for surf in matched_anchor_surfaces
            ):
                return True
            if re.match(r"^(?:danh sách|các giống|kỹ thuật trồng)\b", bk) and any(
                len(surf) >= 2 and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", norm_vi_key(t_str))
                for _s, t_str, _c in sorted_buckets[bk]
                for surf in matched_anchor_surfaces
            ):
                return True
            if not has_specific_plant_buckets and matched_anchor_surfaces and any(
                len(surf) >= 2 and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", norm_vi_key(t_str))
                for _s, t_str, _c in sorted_buckets[bk]
                for surf in matched_anchor_surfaces
            ):
                return True
            return (not has_explicit_target) and sorted_buckets[bk][0][0] >= 2.8

        active_buckets = sorted(
            sorted_buckets.keys(),
            key=lambda bk: (
                0 if _is_focus_bucket(bk) else 1,
                -sorted_buckets[bk][0][0],
                bucket_order.index(bk),
            ),
        )
        raw_focus_buckets = [bk for bk in active_buckets if _is_focus_bucket(bk)]
        focus_buckets = raw_focus_buckets if (raw_focus_buckets or has_explicit_target) else active_buckets
        needs_equal_parent_crop = bool(
            has_tax_intent
            or has_pest_intent
            or any(
                k in q_norm
                for k in (
                    "loài cây", "cây gốc", "cây trồng gốc", "trang hướng dẫn",
                    "quy trình chung", "tài liệu kỹ thuật canh tác loài", "hướng dẫn canh tác của loài",
                )
            )
        )
        has_explicit_variety_bucket = any(
            str(e.get("label") or "") in {"GiongCay", "PhanNhomGiong"}
            and norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")) in ordered_entity_buckets
            for e in (obj.get("entities") or [])
        )
        secondary_parent_buckets = (
            [bk for bk in focus_buckets if bk in (parent_crop_buckets - set(ordered_entity_buckets))]
            if (has_explicit_variety_bucket and not needs_equal_parent_crop)
            else []
        )
        primary_focus_buckets = (
            [bk for bk in focus_buckets if bk not in secondary_parent_buckets]
            if secondary_parent_buckets
            else focus_buckets
        )

        selected_snippets: list[str] = []
        selected_cits: list[dict[str, str]] = []
        seen_cits: set[str] = set()
        seen_snippet_norms: set[str] = set()
        seen_infobox_binomials: set[str] = set()
        tax_lines_emitted = 0
        is_pure_tax_ranks_q = any(k in q_norm for k in ("thuộc bộ", "họ, chi", "bộ, họ", "chi và loài", "phân loại của"))
        is_mixed_tax_query = has_tax_intent and not is_pure_tax_ranks_q and (has_pest_intent or has_cult_intent or has_origin_intent or want_quant)
        sep_len = 3
        used_chars = 0

        def _is_tax_boilerplate(txt_chk: str) -> bool:
            s_chk = txt_chk.strip()
            if _V60_SEMI_INFOBOX_RE.match(s_chk):
                return True
            if "THUOC_PHAN_LOAI" in s_chk:
                return True
            return "BAO_GOM" in s_chk and bool(re.search(r"\b[A-Z][a-z]+(?:aceae|ales)?\b", s_chk))

        eff_cap: int | None = self.max_answer_chars

        def _try_append(txt: str, cit: dict[str, str] | None, *, cap_limit: int | None = eff_cap) -> bool:
            nonlocal used_chars, tax_lines_emitted
            tn = norm_vi_key(txt)
            if not tn or tn in seen_snippet_norms:
                return False
            is_tax_line = _is_tax_boilerplate(txt)
            if is_mixed_tax_query and is_tax_line and tax_lines_emitted >= 2:
                return False
            # RC-6c: Avoid repeating identical semicolon botanical infoboxes across sibling varieties
            if len(focus_buckets) >= 2 and _V60_SEMI_INFOBOX_RE.match(txt.strip()):
                m_bin = _BINOMIAL_IN_TEXT_RE.search(txt)
                if m_bin:
                    bin_k = norm_vi_key(m_bin.group(1))
                    if bin_k in seen_infobox_binomials:
                        return False
            add_cost = len(txt) + (sep_len if selected_snippets else 0)
            if cap_limit is not None and used_chars + add_cost > cap_limit:
                return False
            seen_snippet_norms.add(tn)
            if is_tax_line:
                tax_lines_emitted += 1
            if _V60_SEMI_INFOBOX_RE.match(txt.strip()):
                m_bin = _BINOMIAL_IN_TEXT_RE.search(txt)
                if m_bin:
                    seen_infobox_binomials.add(norm_vi_key(m_bin.group(1)))
            selected_snippets.append(txt)
            used_chars += add_cost
            if cit and cit.get("source_id") and cit["source_id"] not in seen_cits:
                seen_cits.add(cit["source_id"])
                selected_cits.append(cit)
            return True

        anchor_toks_synth: set[str] = set()
        for _as in matched_anchor_surfaces:
            anchor_toks_synth.update(_content_tokens(_as))
        _synth_generic_aspect = frozenset({"trồng", "cây", "giống", "như", "thế", "nào", "cách", "gì", "loài", "loại"})
        q_aspect_toks = (q_toks - anchor_toks_synth) - _synth_generic_aspect

        def _is_uncapped_relevant(txt: str) -> bool:
            if is_global_intent or not q_aspect_toks:
                return True
            t_toks = set(_content_tokens(txt))
            if q_aspect_toks & t_toks:
                return True
            t_low = norm_vi_key(txt)
            if has_tax_intent and ("thuoc_phan_loai" in t_low or "bao_gom" in t_low or _is_tax_boilerplate(txt)):
                return True
            if has_origin_intent and any(k in t_low for k in ("co_xuat_xu_tu", "co_nguon_goc_tu", "duoc_chon_tao_boi", "xuất xứ", "tác giả", "chọn tạo")):
                return True
            return bool(
                has_pest_intent
                and any(k in t_low for k in ("bi_hai_boi", "khang", "chong_chiu", "nhiem", "phòng trừ", "triệu chứng"))
            )

        def _fill_entity_buckets(total_cap: int | None) -> None:
            if not active_buckets or (total_cap is not None and total_cap <= used_chars):
                return
            fill_tiers: list[tuple[list[str], int | None]]
            if secondary_parent_buckets and primary_focus_buckets:
                primary_cap: int | None = min(total_cap, max(used_chars + 1, 1350)) if total_cap is not None else None
                fill_tiers = [
                    (primary_focus_buckets, primary_cap),
                    (secondary_parent_buckets, total_cap),
                ]
            else:
                fill_tiers = [(focus_buckets, total_cap)]

            bucket_used: dict[str, int] = {bk: 0 for bk in active_buckets}
            bucket_pos: dict[str, int] = {bk: 0 for bk in active_buckets}
            picked_idxs_by_bk: dict[str, set[int]] = {bk: set() for bk in active_buckets}

            if len(clause_tok_sets) >= 2 and not is_global_intent:
                all_focus_pool = [(bk, idx_it, item) for bk in focus_buckets for idx_it, item in enumerate(sorted_buckets[bk])]
                for ctoks in clause_tok_sets:
                    if not ctoks:
                        continue
                    c_is_tax = bool(ctoks & {"họ", "bộ", "chi", "loài", "danh", "pháp", "phân", "loại"})
                    c_anchors = [
                        s for s in matched_anchor_surfaces
                        if set(_content_tokens(s)) & ctoks
                    ]
                    best_pick: tuple[float, str, int, str, dict[str, str] | None] | None = None
                    for bk, idx_it, (base_sc, txt, cit) in all_focus_pool:
                        if norm_vi_key(txt) in seen_snippet_norms:
                            continue
                        t_toks = set(_content_tokens(txt))
                        c_ov = len(ctoks & t_toks) / max(1, len(ctoks))
                        if c_ov <= 0.0 and not (c_is_tax and ("thuoc_phan_loai" in txt.lower() or "bao_gom" in txt.lower())):
                            continue
                        t_norm_c = norm_vi_key(txt)
                        c_score = c_ov * 4.0 + base_sc * 0.55
                        if c_anchors and any(
                            re.search(rf"(?<!\w){re.escape(ca)}(?!\w)", t_norm_c)
                            or re.search(rf"(?<!\w){re.escape(ca)}(?!\w)", bk)
                            for ca in c_anchors
                        ):
                            c_score += 2.2
                        if not re.search(r"(?<![A-Za-zÀ-ỹĐđ0-9])\d+(?:[.,]\d+)?(?![A-Za-zĐđ0-9])", txt) and not _BVTV_FORMULATION_RE.search(txt) and any(
                            k in t_norm_c for k in ("theo khuyến cáo", "đúng kỹ thuật", "tùy điều kiện")
                        ):
                            c_score -= 1.8
                        if c_is_tax and (
                            any(k in t_norm_c for k in ("thuoc_phan_loai", "tenloai:", "cacloai:", "ho:", "bo:", "chi:"))
                            or re.search(r"\b[A-Z][a-z]{2,}\s+[a-z]{3,}\b", txt)
                        ):
                            c_score += 3.0
                        if best_pick is None or c_score > best_pick[0]:
                            best_pick = (c_score, bk, idx_it, txt, cit)
                    if best_pick is not None:
                        _cs, bk_p, idx_p, txt_p, cit_p = best_pick
                        if _try_append(txt_p, cit_p, cap_limit=total_cap):
                            bucket_used[bk_p] += len(txt_p) + sep_len
                            picked_idxs_by_bk[bk_p].add(idx_p)

            if total_cap is None:
                primary_had_hit = False
                for tier_idx, (tier_buckets, _tier_cap) in enumerate(fill_tiers):
                    if not tier_buckets:
                        continue
                    if tier_idx > 0 and primary_had_hit and not (has_cult_intent or has_pest_intent):
                        continue
                    for bk in tier_buckets:
                        items = sorted_buckets[bk]
                        top_sc = items[0][0] if items else 0.0
                        score_floor = max(1.5, top_sc * 0.45)
                        bk_picked = 0
                        for idx_it, (sc_it, txt, cit) in enumerate(items):
                            if idx_it in picked_idxs_by_bk[bk] or norm_vi_key(txt) in seen_snippet_norms:
                                continue
                            if sc_it <= 0.0:
                                continue
                            if bk_picked >= 1 and sc_it < score_floor:
                                continue
                            if _is_uncapped_relevant(txt) and _try_append(txt, cit, cap_limit=None):
                                bucket_used[bk] += len(txt) + sep_len
                                picked_idxs_by_bk[bk].add(idx_it)
                                bk_picked += 1
                                if tier_idx == 0:
                                    primary_had_hit = True
                        if bk_picked == 0 and not picked_idxs_by_bk[bk] and items:
                            _sc0, txt0, cit0 = items[0]
                            if _sc0 > 0.0 and _try_append(txt0, cit0, cap_limit=None):
                                bucket_used[bk] += len(txt0) + sep_len
                                picked_idxs_by_bk[bk].add(0)
                return

            for tier_buckets, tier_cap in fill_tiers:
                if not tier_buckets or (tier_cap is not None and used_chars >= tier_cap):
                    continue
                rem_budget = (tier_cap - used_chars) if tier_cap is not None else 0
                n_b = len(tier_buckets)
                per_bucket_target = max(140 if is_global_intent else 220, rem_budget // max(1, n_b))
                for bk in tier_buckets:
                    if tier_cap is not None and used_chars >= tier_cap:
                        break
                    items = sorted_buckets[bk]
                    chosen_idx: int | None = None
                    if is_global_intent:
                        for idx_it, (_sc, txt, _cit) in enumerate(items):
                            if idx_it in picked_idxs_by_bk[bk] or norm_vi_key(txt) in seen_snippet_norms:
                                continue
                            if len(txt) <= 220:
                                chosen_idx = idx_it
                                break
                    if chosen_idx is None:
                        for idx_it, (_sc, txt, _cit) in enumerate(items):
                            if idx_it in picked_idxs_by_bk[bk] or norm_vi_key(txt) in seen_snippet_norms:
                                continue
                            chosen_idx = idx_it
                            break
                    if chosen_idx is not None:
                        _sc, txt, cit = items[chosen_idx]
                        if _try_append(txt, cit, cap_limit=tier_cap):
                            bucket_used[bk] += len(txt) + sep_len
                            picked_idxs_by_bk[bk].add(chosen_idx)

                while tier_cap is not None and used_chars < tier_cap:
                    progressed = False
                    for bk in tier_buckets:
                        if bucket_used[bk] >= per_bucket_target:
                            continue
                        items = sorted_buckets[bk]
                        pos = bucket_pos[bk]
                        while pos < len(items):
                            cur_idx = pos
                            _sc, txt, cit = items[pos]
                            pos += 1
                            if cur_idx in picked_idxs_by_bk[bk]:
                                continue
                            if bucket_used[bk] + len(txt) > per_bucket_target and bucket_used[bk] > 0:
                                continue
                            if _try_append(txt, cit, cap_limit=tier_cap):
                                bucket_used[bk] += len(txt) + sep_len
                                picked_idxs_by_bk[bk].add(cur_idx)
                                progressed = True
                                break
                        bucket_pos[bk] = pos
                    if not progressed:
                        break

            tail_pools = (
                (primary_focus_buckets, secondary_parent_buckets)
                if secondary_parent_buckets
                else ((focus_buckets,) if has_explicit_target else (focus_buckets, [b for b in active_buckets if b not in focus_buckets]))
            )
            for pool_buckets in tail_pools:
                if not pool_buckets:
                    continue
                for bk in pool_buckets:
                    bucket_pos[bk] = 0
                while total_cap is not None and used_chars < total_cap:
                    progressed = False
                    for bk in pool_buckets:
                        items = sorted_buckets[bk]
                        pos = bucket_pos[bk]
                        while pos < len(items):
                            cur_idx = pos
                            _sc, txt, cit = items[pos]
                            pos += 1
                            if cur_idx in picked_idxs_by_bk[bk]:
                                continue
                            if _try_append(txt, cit, cap_limit=total_cap):
                                picked_idxs_by_bk[bk].add(cur_idx)
                                progressed = True
                                break
                        bucket_pos[bk] = pos
                        if used_chars >= total_cap:
                            break
                    if not progressed:
                        break

        comm_items_sorted = sorted(comm_items, key=lambda item: (-item[0], item[1]))
        has_named_entity_in_global = bool(matched_anchor_surfaces) and any(
            bk in ordered_entity_buckets for bk in active_buckets
        )
        if is_global_intent and comm_items_sorted and not has_named_entity_in_global:
            comm_cap: int | None = (min(eff_cap, 1150 if active_buckets else eff_cap) if eff_cap is not None else None)
            for _sc, ex, cit_c in comm_items_sorted:
                _try_append(ex, cit_c, cap_limit=comm_cap)
            _fill_entity_buckets(eff_cap)
            for _sc, ex, cit_c in comm_items_sorted:
                if eff_cap is not None and used_chars >= eff_cap - 20:
                    break
                _try_append(ex, cit_c, cap_limit=eff_cap)
        elif is_global_intent and comm_items_sorted and has_named_entity_in_global:
            comm_match_surfs = list(dict.fromkeys([*matched_anchor_surfaces, *focus_buckets]))
            quoted_targets_syn = [
                norm_vi_key(a or b)
                for a, b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query_str)
                if (a or b).strip()
            ]
            def _is_compound_crop_conflict(txt_c: str) -> bool:
                tn_c = norm_vi_key(txt_c)
                if not quoted_targets_syn:
                    return False
                for qt in quoted_targets_syn:
                    # Reject longer compound crop names containing the quoted target as a bare prefix (e.g. "lúa" vs "lúa miến"/"lúa mì")
                    if re.search(rf"(?<!\w){re.escape(qt)}\s+(?:miến|mì|mạch|ma)\b", tn_c):
                        return True
                return False
            matching_comms = [
                it for it in comm_items_sorted
                if not _is_compound_crop_conflict(it[1])
                and any(re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", norm_vi_key(it[1])) for surf in comm_match_surfs)
            ]
            other_comms = [
                it for it in comm_items_sorted
                if it not in matching_comms and not _is_compound_crop_conflict(it[1])
            ]
            is_multi_entity_global = len(ordered_entity_buckets) >= 2 or len(variety_anchor_norms) >= 2
            if not is_multi_entity_global:
                for _sc, ex, cit_c in matching_comms[:1]:
                    _try_append(ex, cit_c, cap_limit=340 if eff_cap is not None else None)
            # Bảo vệ tối đa 2 cạnh phân loại THUOC_PHAN_LOAI (loài / họ) của cây đích trong câu tổng hợp đa trang
            ent_rank_by_key = {
                str(e.get("entity_key") or ""): str(e.get("rank") or "").lower()
                for e in (obj.get("entities") or [])
                if isinstance(e, dict)
            }
            tax_added = 0
            for r_tax in obj.get("relationships") or []:
                if str(r_tax.get("rel_type") or "") != "THUOC_PHAN_LOAI":
                    continue
                dk_tax = str(r_tax.get("dst_key") or "")
                b_src_tax = _bucket_for_name(str(r_tax.get("src_name") or ""))
                if b_src_tax in ordered_entity_buckets and (
                    dk_tax.startswith(("taxon:loai:", "taxon:ho:"))
                    or (
                        str(r_tax.get("dst_label") or "") == "PhanLoaiSinhHoc"
                        and ent_rank_by_key.get(dk_tax, "") in {"loai", "ho", ""}
                    )
                ):
                    r_tax_txt = f"{r_tax.get('src_name', '')} THUOC_PHAN_LOAI {r_tax.get('dst_name', '')}".strip()
                    if _try_append(r_tax_txt, None, cap_limit=eff_cap):
                        tax_added += 1
                        if tax_added >= 3:
                            break
            _fill_entity_buckets(eff_cap)
            if is_multi_entity_global:
                for _sc, ex, cit_c in [*matching_comms[:1], *other_comms]:
                    if eff_cap is not None and used_chars >= eff_cap - 140:
                        break
                    _try_append(ex, cit_c, cap_limit=eff_cap)
        else:
            _fill_entity_buckets(eff_cap)

        if not selected_snippets and not has_explicit_target:
            fallback_candidates = [
                *(txt for bk in active_buckets for _sc, txt, _c in sorted_buckets[bk][:1]),
                *(ex for _sc, ex, _c in comm_items_sorted[:1]),
            ]
            if fallback_candidates:
                fc0 = fallback_candidates[0]
                selected_snippets.append(_trim_at_word_boundary(fc0, eff_cap) if eff_cap is not None else fc0)

        ans_text = " | ".join(s for s in selected_snippets if s).strip()
        if eff_cap is not None and len(ans_text) > eff_cap:
            ans_text = _trim_at_word_boundary(ans_text, eff_cap)

        # Only pad citations from units/facts matching focus scope; never pad unrelated citations when target has no evidence
        if selected_snippets and len(selected_cits) < 6:
            focus_surfs_cit = list(dict.fromkeys([*focus_buckets, *matched_anchor_surfaces]))
            for u in raw_units:
                uid = str(u.get("unit_id") or u.get("chunk_id") or "")
                if not uid or uid in seen_cits:
                    continue
                if has_explicit_target and focus_surfs_cit:
                    u_blob = norm_vi_key(
                        f"{u.get('page_title') or u.get('trang_nguon') or ''} {u.get('clean_text') or u.get('noi_dung') or ''}"
                    )
                    if not any(re.search(rf"(?<!\w){re.escape(fs)}(?!\w)", u_blob) for fs in focus_surfs_cit if len(fs) >= 2):
                        continue
                seen_cits.add(uid)
                selected_cits.append({
                    "source_id": uid,
                    "page_title": str(u.get("page_title") or u.get("trang_nguon") or ""),
                    "quote": _trim_at_word_boundary(str(u.get("clean_text") or u.get("noi_dung") or ""), 220),
                })
                if len(selected_cits) >= 6:
                    break
            for f in safe_facts:
                if len(selected_cits) >= 6:
                    break
                if has_explicit_target and focus_buckets:
                    f_bk = _bucket_for_name(str(f.get("subject_name") or ""))
                    if f_bk not in focus_buckets:
                        continue
                for ev in f.get("evidence") or []:
                    uid = str(ev.get("unit_id") or "") if isinstance(ev, dict) else ""
                    if uid and uid not in seen_cits:
                        seen_cits.add(uid)
                        selected_cits.append({
                            "source_id": uid,
                            "page_title": str(ev.get("page_title") or ""),
                            "quote": _trim_at_word_boundary(str(ev.get("quote") or ""), 220),
                        })
                        break

        _comms_used_out: list[str] = []
        for c in obj.get("communities") or []:
            ck_u = str(c.get("community_key") or "").strip()
            if ck_u and ck_u not in _comms_used_out:
                _comms_used_out.append(ck_u)
        for mp_u in obj.get("global_map_points") or []:
            for ck_u in mp_u.get("community_keys") or []:
                ck_s = str(ck_u or "").strip()
                if ck_s and ck_s not in _comms_used_out:
                    _comms_used_out.append(ck_s)

        out = GraphRAGAnswer(
            mode_used=obj.get("mode_used", "local"),
            answer=ans_text or "Không tìm thấy dữ kiện trực tiếp cho đối tượng được hỏi trong WikiCrop.",
            citations=selected_cits[:6],  # type: ignore[arg-type]
            communities_used=_comms_used_out[:4],
            entities_used=[str(e.get("ten")) for e in (obj.get("entities") or []) if e.get("ten")][:4],
            refused=not bool(ans_text),
        )
        return out.model_dump_json(), 0, 0, self.model_name


class OpenAICompatibleSynthesizer(ExtractorPort):
    """Bộ tổng hợp tùy chọn qua API chuẩn OpenAI nếu đặt WIKICROP_LLM_API_KEY."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
    ) -> None:
        self.api_key = (api_key or os.getenv("WIKICROP_LLM_API_KEY") or "").strip()
        self.base_url = (base_url or os.getenv("WIKICROP_LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model_name = (model_name or os.getenv("WIKICROP_LLM_MODEL") or "gpt-4o-mini").strip()
        if not self.api_key:
            raise ValueError("Thiếu WIKICROP_LLM_API_KEY cho OpenAICompatibleSynthesizer.")

    def synthesize(self, query: str, facts: list[dict[str, Any]]) -> str:
        """Tạo nhanh câu trả lời tổng hợp từ danh sách facts cho một truy vấn."""
        prompt = json.dumps(
            {
                "query": query,
                "mode_used": "local",
                "facts": facts,
                "entities": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
            ensure_ascii=False,
        )
        raw_json, *_ = self.extract_raw(prompt, "", {})
        return str(json.loads(raw_json).get("answer") or "")

    def extract_raw(
        self,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        repair_context: str | None = None,
        timeout_s: float | None = 60,
        max_output_tokens: int = 4096,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
        import httpx

        model = model_override or self.model_name
        user_msg = (
            f"{prompt}\n\nYêu cầu trả về đúng JSON tuân thủ JSON Schema:\n"
            f"{json.dumps(schema, ensure_ascii=False)}"
        )
        if repair_context:
            user_msg = f"{user_msg}\n\nGhi chú sửa lỗi JSON trước:\n{repair_context}"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.1,
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=timeout_s or 60.0,
        )
        resp.raise_for_status()
        data = resp.json()
        raw_content = str(data["choices"][0]["message"]["content"] or "")
        usage = data.get("usage") or {}
        return (
            strip_json_fences(raw_content),
            int(usage.get("prompt_tokens") or 0),
            int(usage.get("completion_tokens") or 0),
            str(data.get("model") or model),
        )


def build_web_synthesizer() -> ExtractorPort:
    """Ưu tiên LLM API nếu cấu hình WIKICROP_LLM_API_KEY, mặc định dùng OfflineEvidenceSynthesizer."""
    if (os.getenv("WIKICROP_LLM_API_KEY") or "").strip():
        return OpenAICompatibleSynthesizer()
    return OfflineEvidenceSynthesizer()
