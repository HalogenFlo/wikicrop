"""Đánh giá định lượng độc lập cho WikiCrop-KG v5.2: Extraction P/R/F1 và GraphRAG QA Ablation + 95% Bootstrap CI."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.extract.agy_transport import ExtractorPort
from wikicrop_kg.graph.embeddings import build_query_embedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, _content_tokens
from wikicrop_kg.graph.graphrag_query import GraphRAGAnswer, WikiCropGraphRAG


def load_records_file(path: Path) -> list[dict[str, Any]]:
    """Đọc tập dữ liệu JSON hoặc JSONL thành danh sách dict."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("records", "items", "data", "questions"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    raise ValueError(f"Định dạng file không hỗ trợ: {path}")


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Tính trung bình và khoảng tin cậy Bootstrap 95% (percentile)."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    n = len(values)
    mean_val = sum(values) / n
    if n == 1 or n_resamples <= 0:
        r = round(mean_val, 4)
        return {"mean": r, "ci_low": r, "ci_high": r, "n": n}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(n_resamples - 1, int(alpha * n_resamples)))
    hi_idx = max(0, min(n_resamples - 1, int((1.0 - alpha) * n_resamples) - 1))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
        "n": n,
    }


def _prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _unwrap_result(rec: dict[str, Any]) -> dict[str, Any]:
    if isinstance(rec.get("result"), dict):
        return rec["result"]
    return rec


def _extract_item_signatures(rec: dict[str, Any]) -> dict[str, set[tuple[str, ...]]]:
    """Chuẩn hóa thực thể, quan sát, BVTV, canh tác và quan hệ thành tập chữ ký để tính P/R/F1."""
    res = _unwrap_result(rec)
    id_to_name: dict[str, str] = {}
    ents: set[tuple[str, ...]] = set()
    for e in res.get("entities") or []:
        ten = norm_vi_key(str(e.get("ten") or ""))
        lid = str(e.get("local_id") or "")
        if lid and ten:
            id_to_name[lid] = ten
        lbl = norm_vi_key(str(e.get("sub_label") or e.get("label") or ""))
        if ten:
            ents.add(("entity", lbl, ten))

    def _subj_name(obj: dict[str, Any]) -> str:
        slid = str(obj.get("subject_local_id") or "")
        return norm_vi_key(str(obj.get("subject_name") or id_to_name.get(slid, slid)))

    obs_sigs: set[tuple[str, ...]] = set()
    for o in res.get("trait_observations") or []:
        subj = _subj_name(o)
        trait = norm_vi_key(str(o.get("trait_name") or ""))
        val = norm_vi_key(str(o.get("raw_value") or f"{o.get('gia_tri_min', '')}-{o.get('gia_tri_max', '')}"))
        unit = norm_vi_key(str(o.get("canonical_unit") or o.get("unit_raw") or ""))
        obs_sigs.add(("obs", subj, trait, val, unit))

    pest_sigs: set[tuple[str, ...]] = set()
    for p in res.get("pesticide_guidances") or []:
        if p.get("generic_untargeted"):
            continue
        subj = _subj_name(p)
        pests = "|".join(sorted(norm_vi_key(str(x)) for x in (p.get("target_pest_names") or []) if str(x).strip()))
        mats = "|".join(
            sorted(
                norm_vi_key(str(x))
                for x in [*(p.get("product_names") or []), *(p.get("active_ingredient_names") or [])]
                if str(x).strip()
            )
        )
        pest_sigs.add(("pest", subj, pests, mats))

    step_sigs: set[tuple[str, ...]] = set()
    for s in res.get("cultivation_steps") or []:
        subj = _subj_name(s)
        phase = norm_vi_key(str(s.get("phase") or ""))
        summ = norm_vi_key(str(s.get("summary") or ""))[:80]
        step_sigs.add(("step", subj, phase, summ))

    rel_sigs: set[tuple[str, ...]] = set()
    for r in res.get("direct_relations") or []:
        src = norm_vi_key(str(r.get("source_name") or id_to_name.get(str(r.get("source_local_id") or ""), r.get("source_local_id") or "")))
        dst = norm_vi_key(str(r.get("target_name") or id_to_name.get(str(r.get("target_local_id") or ""), r.get("target_local_id") or "")))
        rtype = str(r.get("rel_type") or "").strip().upper()
        if src and dst and rtype:
            rel_sigs.add(("rel", src, rtype, dst))

    return {
        "entities": ents,
        "trait_observations": obs_sigs,
        "pesticide_guidances": pest_sigs,
        "cultivation_steps": step_sigs,
        "direct_relations": rel_sigs,
    }


def evaluate_extraction_prf1(
    gold_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính Precision, Recall, F1 trên Gold Set trích xuất theo từng nhóm + Micro F1 + 95% Bootstrap CI."""
    def _rec_key(rec: dict[str, Any], idx: int) -> str:
        res = _unwrap_result(rec)
        return str(rec.get("block_id") or res.get("block_id") or rec.get("page_id") or res.get("page_id") or idx)

    gold_map = {_rec_key(r, i): r for i, r in enumerate(gold_records)}
    pred_map = {_rec_key(r, i): r for i, r in enumerate(pred_records)}
    all_keys = sorted(set(gold_map) | set(pred_map))

    cats = ("entities", "trait_observations", "pesticide_guidances", "cultivation_steps", "direct_relations")
    counts: dict[str, dict[str, int]] = {c: {"tp": 0, "fp": 0, "fn": 0} for c in cats}
    per_record_f1: list[float] = []

    for k in all_keys:
        g_sigs = _extract_item_signatures(gold_map[k]) if k in gold_map else {c: set() for c in cats}
        p_sigs = _extract_item_signatures(pred_map[k]) if k in pred_map else {c: set() for c in cats}
        rec_tp = rec_fp = rec_fn = 0
        for c in cats:
            gs, ps = g_sigs[c], p_sigs[c]
            tp = len(gs & ps)
            fp = len(ps - gs)
            fn = len(gs - ps)
            counts[c]["tp"] += tp
            counts[c]["fp"] += fp
            counts[c]["fn"] += fn
            rec_tp += tp
            rec_fp += fp
            rec_fn += fn
        per_record_f1.append(_prf1(rec_tp, rec_fp, rec_fn)["f1"])

    by_category = {c: _prf1(counts[c]["tp"], counts[c]["fp"], counts[c]["fn"]) for c in cats}
    tot_tp = sum(counts[c]["tp"] for c in cats)
    tot_fp = sum(counts[c]["fp"] for c in cats)
    tot_fn = sum(counts[c]["fn"] for c in cats)
    micro = _prf1(tot_tp, tot_fp, tot_fn)
    return {
        "num_records": len(all_keys),
        "by_category": by_category,
        "micro": micro,
        "record_f1_bootstrap_ci": bootstrap_ci(per_record_f1, n_resamples=n_bootstrap, seed=seed),
    }


MAX_OFFLINE_ANSWER_CHARS = 1800

_QUANT_QUERY_HINTS = (
    "bao nhiêu", "mật độ", "năng suất", "liều lượng", "thời gian", "nhiệt độ",
    "độ ph", "ph ", "tỷ lệ", "phần trăm", "trọng lượng", "kích thước", "chiều cao",
    "đường kính", "kg", "tấn", "tạ", "cm", "mm", "ngày", "tháng", "%",
)
_SENT_SPLIT_RE = re.compile(
    r"(?<!\d)(?<=[.!?])\s+(?=[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ0-9\"'(])"
    r"|\n+"
    r"|(?<=[^\s])\s+(?=STT:\s*\d+)",
    re.UNICODE,
)


def _trim_at_word_boundary(text: str, max_chars: int) -> str:
    """Cắt chuỗi theo ranh giới câu hoặc ranh giới từ, tuyệt đối không cắt giữa từ."""
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) <= max_chars:
        return s
    if max_chars <= 0:
        return ""
    window = s[: max_chars + 1]
    # Ưu tiên ranh giới kết thúc câu nếu giữ được ít nhất 50% ngân sách
    for sep in (". ", "; ", " | "):
        pos = window.rfind(sep)
        if pos >= max(20, int(max_chars * 0.5)):
            return window[: pos + (1 if sep == ". " else 0)].strip()
    ws = window.rfind(" ")
    if ws > 0:
        return window[:ws].strip(" ,;|")
    return s[:max_chars].strip()


def _split_complete_sentences(text: str, *, max_sent_chars: int = 380) -> list[str]:
    """Tách đoạn văn / bảng thành các câu hoàn chỉnh (không làm gãy số thập phân như 7.5 hay EC 2.5)."""
    raw = (text or "").strip()
    if not raw:
        return []
    parts = [re.sub(r"\s+", " ", p).strip() for p in _SENT_SPLIT_RE.split(raw) if len(p.strip()) >= 8]
    out: list[str] = []
    for p in parts:
        if len(p) <= max_sent_chars:
            out.append(p)
            continue
        # Nếu 1 câu/dòng bảng quá dài (>380 ký tự), tách nhẹ tại ' | ' hoặc '; ' giữ trọn vế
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


def _compact_community_excerpt(query: str, text: str, max_chars: int = 320) -> str:
    """Rút trích trọn câu liên quan nhất trong báo cáo cộng đồng theo ngân sách ký tự (không cắt giữa từ)."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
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


_SYNTH_SCAFFOLD_TOKS = frozenset({
    "tên", "khoa", "học", "đầy", "đủ", "hồ", "sơ", "tài", "liệu", "thông", "tin",
    "trình", "bày", "liệt", "kê", "nêu", "cho", "biết", "truy", "vấn", "bắc", "cầu",
    "kết", "nối", "chỉ", "tiêu", "đặc", "điểm", "quy", "gốc", "tương", "ứng",
    "phần", "loại", "cụ", "thể", "nổi", "bật", "hiện", "nay", "tổng", "hợp",
    "khái", "quát", "toàn", "diện", "bức", "tranh", "đa", "trang", "qua", "nhiều",
    "ghi", "nhận", "được", "xếp", "mang", "lần", "lượt", "gồm", "những", "nào",
    "ra", "sao", "xuất", "phát", "sang", "cùng", "đối", "với", "từ", "về",
})


_BVTV_FORMULATION_RE = re.compile(
    r"\b[A-Za-z0-9-]+\s*\d+(?:[.,]\d+)?\s*(?:EC|WP|WG|SC|SL|ND|BTN|SP|BHN|EW|ME|FS|GR|AS)\b",
    re.IGNORECASE,
)
_PEST_PHRASE_RE = re.compile(
    r"\b(?:bệnh|sâu|rầy|rệp|bọ|nhện|nấm|tuyến\s+trùng)\s+([^\s,;?!()\"“”]+(?:\s+[^\s,;?!()\"“”]+){0,2})",
    re.IGNORECASE | re.UNICODE,
)


def _extract_query_pest_phrases(query: str) -> list[str]:
    qn = norm_vi_key(query or "")
    phrases: list[str] = []
    for m in _PEST_PHRASE_RE.finditer(qn):
        ph = m.group(1).strip()
        ph = re.sub(r"\s+(?:gây|hại|trên|của|cho|bằng|là|gì|nào|có|và|hoặc|ở|tại)\b.*$", "", ph).strip()
        if ph and ph not in {"hại", "hại chính", "nào", "gì", "chính"} and ph not in phrases:
            phrases.append(ph)
    return phrases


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
    has_num = bool(re.search(r"(?<![A-Za-zÀ-ỹĐđ0-9])\d+(?:[.,]\d+)?(?![A-Za-zĐđ0-9])", text))
    t_nums = set(re.findall(r"\d+(?:[.,]\d+)?", text))
    num_match = len(q_nums & t_nums) if q_nums else 0
    quant_bonus = (0.9 if (want_quant and has_num) else (0.25 if has_num else 0.0)) + 0.6 * num_match

    t_norm = norm_vi_key(text)
    anchor_bonus = 0.0
    if anchor_surfaces:
        for surf in anchor_surfaces:
            if len(surf) >= 2 and surf in t_norm and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", t_norm):
                anchor_bonus = 2.4
                break

    intent_bonus = 0.0
    if has_tax_intent:
        if (
            any(k in t_norm for k in ("thuoc_phan_loai", "tenloai:", "cacloai:", "ho:", "bo:", "chi:", "danh pháp", "họ thực vật"))
            or ("bao_gom" in t_norm and bool(re.search(r"\b[a-z]+(?:aceae|ales)\b", t_norm)))
            or (
                "bao_gom" in t_norm
                and any(k in t_norm for k in ("citrus", "oryza", "solanum", "arachis", "cocos", "zea", "glycine", "musa", "citrullus", "ipomoea", "ananas", "mangifera", "psidium", "capsicum", "coffea"))
            )
            or re.search(r"\b[A-Z][a-z]{2,}\s+[a-z]{3,}\b", text)
        ):
            intent_bonus += 5.5
    if has_origin_intent:
        if any(k in t_norm for k in ("co_xuat_xu_tu", "co_nguon_goc_tu", "duoc_chon_tao_boi", "xuatxu:", "tacgia:", "xuất xứ", "nguồn gốc", "chọn tạo", "lai tạo", "nhập nội", "công nhận", "tổ hợp lai")):
            intent_bonus += 2.2
        if re.search(r"\b(?:19|20)\d{2}\b", text):
            intent_bonus += 0.6
    if has_pest_intent:
        has_bvtv_code = bool(_BVTV_FORMULATION_RE.search(text))
        has_pest_match = bool(
            pest_query_phrases
            and any(re.search(rf"(?<!\w){re.escape(pp)}(?!\w)", t_norm) for pp in pest_query_phrases)
        )
        if not has_pest_match and any(k in t_norm for k in ("phòng trừ", "đặc trị", "kháng bệnh", "chống chịu", "bi_hai_boi", "khang")):
            if any(m.group(1) in t_norm for m in _PEST_PHRASE_RE.finditer(t_norm)):
                has_pest_match = True
        if has_bvtv_code:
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
    if not has_num and not _BVTV_FORMULATION_RE.search(text) and any(
        k in t_norm for k in ("theo khuyến cáo", "đúng kỹ thuật", "tùy điều kiện")
    ):
        intent_bonus -= 2.2

    return round(
        ov * 3.5 + clause_hits * 0.9 + quant_bonus + anchor_bonus + intent_bonus + kind_bonus - 0.01 * orig_idx,
        4,
    )


class OfflineEvidenceSynthesizer(ExtractorPort):
    """Bộ tổng hợp tất định offline từ evidence_context với phân bổ slot công bằng (<= 1800 ký tự)."""

    model_name = "offline-deterministic-bench"

    def extract_raw(
        self,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        timeout_s: int = 60,
        max_output_tokens: int = 4096,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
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

        from wikicrop_kg.graph.graphrag_query import _has_global_synthesis_intent, classify_query_mode
        from wikicrop_kg.graph.graphrag_index import has_taxonomy_query_intent

        query_for_scoring = re.sub(r"\(\s*(?:cùng|tức|ví dụ)[^)]*\)", " ", query_str, flags=re.IGNORECASE)
        q_norm = norm_vi_key(query_str)
        q_scoring_norm = norm_vi_key(query_for_scoring)
        raw_q_toks = set(_content_tokens(query_for_scoring))
        q_toks = (raw_q_toks - _SYNTH_SCAFFOLD_TOKS) or raw_q_toks
        clause_tok_sets = [
            (ct - _SYNTH_SCAFFOLD_TOKS) or ct
            for ct in _split_query_clauses_for_synth(query_for_scoring)
            if (ct - _SYNTH_SCAFFOLD_TOKS)
        ]
        q_nums = set(re.findall(r"\d+(?:[.,]\d+)?", query_for_scoring))
        want_quant = bool(q_nums) or any(h in q_scoring_norm for h in _QUANT_QUERY_HINTS)
        has_tax_intent = has_taxonomy_query_intent(query_for_scoring)["is_tax"] or any(
            k in q_scoring_norm for k in ("danh pháp", "tên khoa học", "danh pháp loài")
        )
        has_origin_intent = any(
            k in q_scoring_norm for k in ("xuất xứ", "nguồn gốc", "chọn tạo", "tác giả", "cơ quan", "năm nào", "mốc năm", "nhập nội", "tổ hợp lai", "đến từ đâu")
        )
        has_pest_intent = any(
            k in q_scoring_norm for k in ("thuốc", "hoạt chất", "phòng trừ", "sâu", "bệnh", "kháng", "chống chịu")
        )
        has_cult_intent = any(
            k in q_scoring_norm for k in ("chuẩn bị đất", "làm đất", "lên luống", "mật độ", "khoảng cách", "bón phân", "thời vụ", "cày")
        )
        pest_query_phrases = _extract_query_pest_phrases(query_for_scoring) if has_pest_intent else []

        # Ánh xạ alias -> tên chuẩn thực thể để gộp chung slot ngân sách cho cùng thực thể/trang
        alias_to_bucket: dict[str, str] = {}
        ordered_entity_buckets: list[str] = []
        matched_anchor_surfaces: list[str] = []

        def _add_anchor_surface(surf: str) -> None:
            sn = norm_vi_key(surf)
            if sn and len(sn) >= 2 and sn not in matched_anchor_surfaces:
                matched_anchor_surfaces.append(sn)
            # Tách thêm mã trong ngoặc như "Lúa GL25 (TĐ25)" -> "lúa gl25", "tđ25"
            for part in re.findall(r"\(([^)]+)\)", surf or ""):
                pn = norm_vi_key(part)
                if pn and len(pn) >= 2 and pn not in matched_anchor_surfaces:
                    matched_anchor_surfaces.append(pn)
            base_no_paren = norm_vi_key(re.sub(r"\([^)]*\)", " ", surf or ""))
            if base_no_paren and len(base_no_paren) >= 2 and base_no_paren not in matched_anchor_surfaces:
                matched_anchor_surfaces.append(base_no_paren)
            # Thêm mã viết tắt chứa số/chữ hoa (vd "K93-236", "KK2", "GL25", "KB1")
            for tok in re.findall(r"\b[A-Za-zĐđ]+\d+[A-Za-z0-9-]*\b", surf or ""):
                tn = norm_vi_key(tok)
                if tn and len(tn) >= 2 and tn not in matched_anchor_surfaces:
                    matched_anchor_surfaces.append(tn)

        for qs_a, qs_b in re.findall(r'"([^"]{2,})"|“([^”]{2,})”', query_str):
            _add_anchor_surface((qs_a or qs_b).strip())

        for e in obj.get("entities") or []:
            canon = norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
            if not canon:
                continue
            elabel = str(e.get("label") or "")
            is_domain_subj = elabel in {"CayTrong", "GiongCay", "PhanNhomGiong", "SanPhamVatTu", "HoatChatDuongChat", "SauBenh", "TacGiaDonVi", "DiaDanh", "PhanLoaiSinhHoc", "NhomCay"}
            if is_domain_subj and canon in q_norm and re.search(rf"(?<!\w){re.escape(canon)}(?!\w)", q_norm):
                if canon not in ordered_entity_buckets:
                    ordered_entity_buckets.append(canon)
                _add_anchor_surface(str(e.get("ten") or e.get("ten_chinh") or ""))
            alias_to_bucket[canon] = canon
            for al in e.get("cach_goi") or []:
                an = norm_vi_key(str(al or ""))
                if an:
                    alias_to_bucket.setdefault(an, canon)
                    if is_domain_subj and len(an) >= 3 and an in q_norm and re.search(rf"(?<!\w){re.escape(an)}(?!\w)", q_norm):
                        if canon not in ordered_entity_buckets:
                            ordered_entity_buckets.append(canon)
                        _add_anchor_surface(str(al or ""))

        def _bucket_for_name(name: str) -> str:
            nk = norm_vi_key(name or "")
            if not nk:
                return "chung"
            return alias_to_bucket.get(nk, nk)

        # Theo dõi CayTrong cha của các giống trong câu hỏi & trang hướng dẫn canh tác liên quan
        parent_crop_buckets: set[str] = set()
        anchor_crop_surfaces: list[str] = list(matched_anchor_surfaces)
        crop_entities_by_canon: dict[str, dict[str, Any]] = {}
        for e in obj.get("entities") or []:
            canon = norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
            elabel = str(e.get("label") or "")
            if canon and (elabel == "CayTrong" or str(e.get("entity_key") or "").startswith("crop:")):
                crop_entities_by_canon[canon] = e
        for r in obj.get("relationships") or []:
            if str(r.get("rel_type") or "") == "BAO_GOM":
                b_src_r = _bucket_for_name(str(r.get("src_name") or ""))
                b_dst_r = _bucket_for_name(str(r.get("dst_name") or ""))
                sk_r = str(r.get("src_key") or "")
                if (sk_r.startswith("crop:") or b_src_r in crop_entities_by_canon) and b_dst_r in ordered_entity_buckets:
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

        # Thu thập & chấm điểm từng mảnh bằng chứng (lọc tuyệt đối source_quarantined)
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

        safe_facts = [f for f in (obj.get("facts") or []) if not f.get("source_quarantined")]
        for idx_f, f in enumerate(safe_facts):
            ftype = f.get("fact_type")
            subj = str(f.get("subject_name") or "").strip()
            fact_text = ""
            if ftype == "QuanSatTinhTrang":
                rv = str(f.get("raw_value") or "").strip()
                ur = str(f.get("unit_raw") or "").strip()
                val = f"{rv} {ur}".strip() if (ur and not rv.lower().endswith(ur.lower()) and ur.lower() not in rv.lower()) else rv
                extra_ctx = ", ".join(x for x in [str(f.get("season") or ""), *(f.get("location_names") or [])[:1]] if x)
                suffix = f" ({extra_ctx})" if extra_ctx else ""
                fact_text = f"{subj} {f.get('trait_name', '')}: {val}{suffix}".strip()
            elif ftype == "HuongDanDacTri":
                pests = ", ".join(f.get("target_pests") or [])
                mats = ", ".join(f.get("materials") or [])
                dosage = str(f.get("dosage_text") or "").strip()
                timing = str(f.get("timing_text") or "").strip()
                fact_text = f"{subj} phòng trừ {pests} bằng {mats} {dosage} {timing}".strip()
            elif ftype == "BuocCanhTac":
                avoid = ", ".join(f.get("avoid_materials") or [])
                extra = f" (tránh: {avoid})" if avoid else ""
                fact_text = f"{subj} {f.get('summary', '')}{extra}".strip()

            if fact_text:
                ev_list = [ev for ev in (f.get("evidence") or []) if isinstance(ev, dict) and ev.get("unit_id")]
                cit_obj = (
                    {
                        "source_id": str(ev_list[0]["unit_id"]),
                        "page_title": str(ev_list[0].get("page_title") or subj),
                        "quote": str(ev_list[0].get("quote") or fact_text)[:180],
                    }
                    if ev_list
                    else (
                        {"source_id": str(f["fact_id"]), "page_title": subj, "quote": fact_text[:180]}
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
                _add_bucket_item(bkey, sc, fact_text, cit_obj)

        raw_units = [u for u in (obj.get("text_units") or []) if not u.get("source_quarantined")]
        for idx_u, u in enumerate(raw_units):
            txt = str(u.get("clean_text") or "")
            if not txt:
                continue
            ptitle = str(u.get("page_title") or "")
            uid = str(u.get("unit_id") or "")
            bkey = _bucket_for_name(ptitle or uid)
            sents = _split_complete_sentences(txt)
            if not sents:
                sents = [_trim_at_word_boundary(txt, 360)]
            for s_idx, sent in enumerate(sents):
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
                cit_obj = (
                    {"source_id": uid, "page_title": ptitle, "quote": sent[:180]}
                    if uid
                    else None
                )
                _add_bucket_item(bkey, sc, sent, cit_obj)

        # Ánh xạ mỗi taxon:* ngược về bucket thực thể đang hỏi để Bộ/Họ/Chi/Loài nằm thẳng trong focus bucket
        taxon_owner_bucket: dict[str, str] = {}
        if ordered_entity_buckets:
            raw_rels_list = obj.get("relationships") or []
            for r in raw_rels_list:
                if str(r.get("rel_type") or "") == "THUOC_PHAN_LOAI":
                    dk_r = str(r.get("dst_key") or "")
                    b_s = _bucket_for_name(str(r.get("src_name") or ""))
                    if dk_r.startswith("taxon:") and (b_s in ordered_entity_buckets or b_s in parent_crop_buckets):
                        owner = b_s if b_s in ordered_entity_buckets else ordered_entity_buckets[0]
                        taxon_owner_bucket.setdefault(dk_r, owner)
            for _step in range(4):
                changed = False
                for r in raw_rels_list:
                    if str(r.get("rel_type") or "") == "BAO_GOM":
                        sk_r, dk_r = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
                        if dk_r in taxon_owner_bucket and sk_r.startswith("taxon:") and sk_r not in taxon_owner_bucket:
                            taxon_owner_bucket[sk_r] = taxon_owner_bucket[dk_r]
                            changed = True
                if not changed:
                    break

        # Chỉ giữ relationships gắn với thực thể neo/bucket đã có (hoặc phân loại/xuất xứ liên quan câu hỏi) — tránh tạo bucket rác cho cây lạ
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
                    (sk_r.startswith("taxon:") and dk_r.startswith("taxon:"))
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
            if has_tax_intent and is_tax_pair:
                sc = round(sc + 5.5, 4)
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
                    cit_c = {"source_id": ck, "page_title": ck, "quote": kp[:160]} if ck else None
                    sc = _score_evidence_text(
                        ex,
                        q_toks,
                        clause_tok_sets,
                        q_nums,
                        want_quant,
                        anchor_surfaces=matched_anchor_surfaces,
                        has_tax_intent=has_tax_intent,
                        has_origin_intent=has_origin_intent,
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
                        {"source_id": ck, "page_title": str(c.get("tieu_de") or ""), "quote": str(c.get("tom_tat") or "")[:160]}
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
                        kind_bonus=0.4,
                        orig_idx=idx_c,
                    )
                    comm_items.append((sc, ex, cit_c))

        is_global_intent = bool(
            obj.get("mode_used") == "global"
            or classify_query_mode(query_str) == "global"
            or _has_global_synthesis_intent(query_str)
        )

        # Sắp xếp mỗi bucket theo điểm giảm dần và khử trùng lặp nội dung quá giống nhau
        sorted_buckets: dict[str, list[tuple[float, str, dict[str, str] | None]]] = {}
        for bk in bucket_order:
            items_sorted = sorted(bucket_items[bk], key=lambda item: (-item[0], item[1]))
            deduped: list[tuple[float, str, dict[str, str] | None]] = []
            seen_norms: list[str] = []
            for sc, txt, cit in items_sorted:
                tn = norm_vi_key(txt)
                if any(tn == prev or (len(tn) >= 25 and tn in prev) for prev in seen_norms):
                    continue
                seen_norms.append(tn)
                deduped.append((sc, txt, cit))
            if deduped:
                sorted_buckets[bk] = deduped

        def _is_focus_bucket(bk: str) -> bool:
            if bk == "chung":
                return False
            if bk in ordered_entity_buckets or bk in parent_crop_buckets:
                return True
            if is_global_intent and bk in fact_subject_buckets:
                return True
            if re.search(r"\b(?:kỹ thuật trồng|trồng và chăm sóc|chăm sóc|quy trình trồng|hướng dẫn trồng)\b", bk) and any(
                len(surf) >= 2 and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", bk)
                for surf in anchor_crop_surfaces
            ):
                return True
            if any(
                len(surf) >= 2 and surf in bk and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", bk)
                for surf in matched_anchor_surfaces
            ):
                return True
            return sorted_buckets[bk][0][0] >= 2.8

        # Ưu tiên các bucket thực thể liên quan trực tiếp (focus_buckets) trước khi tới bucket phụ
        active_buckets = sorted(
            sorted_buckets.keys(),
            key=lambda bk: (
                0 if _is_focus_bucket(bk) else 1,
                -sorted_buckets[bk][0][0],
                bucket_order.index(bk),
            ),
        )
        focus_buckets = [bk for bk in active_buckets if _is_focus_bucket(bk)] or active_buckets

        selected_snippets: list[str] = []
        selected_cits: list[dict[str, str]] = []
        seen_cits: set[str] = set()
        seen_snippet_norms: set[str] = set()
        sep_len = 3  # len(" | ")
        used_chars = 0

        def _try_append(txt: str, cit: dict[str, str] | None, *, cap_limit: int = MAX_OFFLINE_ANSWER_CHARS) -> bool:
            nonlocal used_chars
            tn = norm_vi_key(txt)
            if not tn or tn in seen_snippet_norms:
                return False
            add_cost = len(txt) + (sep_len if selected_snippets else 0)
            if used_chars + add_cost > cap_limit:
                return False
            seen_snippet_norms.add(tn)
            selected_snippets.append(txt)
            used_chars += add_cost
            if cit and cit.get("source_id") and cit["source_id"] not in seen_cits:
                seen_cits.add(cit["source_id"])
                selected_cits.append(cit)
            return True

        def _fill_entity_buckets(total_cap: int) -> None:
            if not active_buckets or total_cap <= used_chars:
                return
            rem_budget = total_cap - used_chars
            n_b = len(focus_buckets)
            per_bucket_target = max(140 if is_global_intent else 220, rem_budget // max(1, n_b))
            bucket_used: dict[str, int] = {bk: 0 for bk in active_buckets}
            bucket_pos: dict[str, int] = {bk: 0 for bk in active_buckets}
            picked_idxs_by_bk: dict[str, set[int]] = {bk: set() for bk in active_buckets}

            # Vòng 0: bảo đảm mỗi vế câu hỏi đa vế (2-hop/3-hop) có ít nhất 1 bằng chứng khớp trực tiếp trước khi lấp đầy ngân sách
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
                        if len(txt) > 340 and any(len(t2) <= 340 for _b2, _i2, (_s2, t2, _c2) in all_focus_pool):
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

            # Vòng 1a: lấy đúng 1 snippet điểm cao nhất cho MỖI bucket trong toàn bộ focus_buckets
            for bk in focus_buckets:
                if used_chars >= total_cap:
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
                    if _try_append(txt, cit, cap_limit=total_cap):
                        bucket_used[bk] += len(txt) + sep_len
                        picked_idxs_by_bk[bk].add(chosen_idx)

            # Vòng 1b: lấp tiếp các focus_buckets tới per_bucket_target
            while used_chars < total_cap:
                progressed = False
                for bk in focus_buckets:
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
                        if _try_append(txt, cit, cap_limit=total_cap):
                            bucket_used[bk] += len(txt) + sep_len
                            picked_idxs_by_bk[bk].add(cur_idx)
                            progressed = True
                            break
                    bucket_pos[bk] = pos
                if not progressed:
                    break

            # Vòng 2: phân bổ phần ngân sách dư vòng tròn cho các focus_buckets, sau đó mới tới các bucket phụ
            for pool_buckets in (focus_buckets, [b for b in active_buckets if b not in focus_buckets]):
                if not pool_buckets:
                    continue
                for bk in pool_buckets:
                    bucket_pos[bk] = 0
                while used_chars < total_cap:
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
            # Ý định Global thuần túy (nhiều nhóm cây): ưu tiên báo cáo cộng đồng trước, phần còn lại bổ sung facts/sentences đa nhóm
            comm_cap = min(MAX_OFFLINE_ANSWER_CHARS, 1150 if active_buckets else MAX_OFFLINE_ANSWER_CHARS)
            for _sc, ex, cit_c in comm_items_sorted:
                _try_append(ex, cit_c, cap_limit=comm_cap)
            _fill_entity_buckets(MAX_OFFLINE_ANSWER_CHARS)
            for _sc, ex, cit_c in comm_items_sorted:
                if used_chars >= MAX_OFFLINE_ANSWER_CHARS - 20:
                    break
                _try_append(ex, cit_c, cap_limit=MAX_OFFLINE_ANSWER_CHARS)
        elif is_global_intent and comm_items_sorted and has_named_entity_in_global:
            # Ý định Global nhưng nêu đích danh cây/họ: ưu tiên community khớp tên cây/họ/chủ thể + facts/units trải đều nhiều giống
            comm_match_surfs = list(dict.fromkeys([*matched_anchor_surfaces, *focus_buckets]))
            matching_comms = [
                it for it in comm_items_sorted
                if any(re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", norm_vi_key(it[1])) for surf in comm_match_surfs)
            ]
            other_comms = [it for it in comm_items_sorted if it not in matching_comms]
            for _sc, ex, cit_c in matching_comms[:1]:
                _try_append(ex, cit_c, cap_limit=340)
            _fill_entity_buckets(MAX_OFFLINE_ANSWER_CHARS)
            for _sc, ex, cit_c in other_comms:
                if used_chars >= MAX_OFFLINE_ANSWER_CHARS - 140:
                    break
                _try_append(ex, cit_c, cap_limit=MAX_OFFLINE_ANSWER_CHARS)
        else:
            # Ý định Local/Hybrid không mang ý định Global tổng hợp: chỉ phủ bằng chứng cụ thể, KHÔNG nối communities
            _fill_entity_buckets(MAX_OFFLINE_ANSWER_CHARS)

        # Fallback an toàn nếu 1 snippet đầu tiên dài vượt ngưỡng (cắt theo ranh giới câu/từ)
        if not selected_snippets:
            fallback_candidates = [
                *(txt for bk in active_buckets for _sc, txt, _c in sorted_buckets[bk][:1]),
                *(ex for _sc, ex, _c in comm_items_sorted[:1]),
            ]
            if fallback_candidates:
                selected_snippets.append(_trim_at_word_boundary(fallback_candidates[0], MAX_OFFLINE_ANSWER_CHARS))

        ans_text = " | ".join(s for s in selected_snippets if s).strip()
        if len(ans_text) > MAX_OFFLINE_ANSWER_CHARS:
            ans_text = _trim_at_word_boundary(ans_text, MAX_OFFLINE_ANSWER_CHARS)

        # Bổ sung citation nếu bucket đã góp mặt nhưng item chỉ là relationship (chưa có cit)
        if len(selected_cits) < 6:
            for u in raw_units:
                uid = str(u.get("unit_id") or "")
                if uid and uid not in seen_cits:
                    seen_cits.add(uid)
                    selected_cits.append({"source_id": uid, "page_title": str(u.get("page_title") or ""), "quote": str(u.get("clean_text") or "")[:160]})
                    if len(selected_cits) >= 6:
                        break
            for f in safe_facts:
                if len(selected_cits) >= 6:
                    break
                for ev in f.get("evidence") or []:
                    uid = str(ev.get("unit_id") or "") if isinstance(ev, dict) else ""
                    if uid and uid not in seen_cits:
                        seen_cits.add(uid)
                        selected_cits.append({"source_id": uid, "page_title": str(ev.get("page_title") or ""), "quote": str(ev.get("quote") or "")[:160]})
                        break

        out = GraphRAGAnswer(
            mode_used=obj.get("mode_used", "local"),
            answer=ans_text or "Không có dữ kiện.",
            citations=selected_cits[:6],  # type: ignore[arg-type]
            communities_used=[str(c.get("community_key")) for c in (obj.get("communities") or []) if c.get("community_key")][:4],
            entities_used=[str(e.get("ten")) for e in (obj.get("entities") or []) if e.get("ten")][:4],
            refused=not bool(ans_text),
        )
        return out.model_dump_json(), 0, 0, self.model_name


def _run_vector_only(
    index: LocalGraphRAGIndex,
    query: str,
    embed_fn: Any,
    transport: ExtractorPort,
    top_k: int,
) -> dict[str, Any]:
    """Chế độ baseline Vector-only: chỉ tìm :DoanVanBan bằng cosine, không dùng thực thể/1-hop/cộng đồng."""
    q_vec = embed_fn(query)
    from wikicrop_kg.graph.graphrag_query import _build_kg_agronomic_catalog, _get_quarantined_unit_ids

    q_unit_ids = _get_quarantined_unit_ids(index)
    hits = index._cosine_top_k(index.unit_embeddings, q_vec, top_k)
    units = [
        {**index.text_units[i], "score": sc, "cos_score": sc}
        for i, sc in hits
        if sc > 0.05
        and not index.text_units[i].get("source_quarantined")
        and str(index.text_units[i].get("unit_id") or "") not in q_unit_ids
    ]

    retrieved = {
        "mode_used": "local",
        "entities": [],
        "facts": [],
        "relationships": [],
        "text_units": units,
        "communities": [],
        "_kg_catalog": _build_kg_agronomic_catalog(index),
    }
    backend = str(index.manifest.get("embedding_backend", "hash"))
    if not units or not WikiCropGraphRAG._has_grounding_evidence(retrieved, query, backend):
        return GraphRAGAnswer(
            mode_used="local",
            answer="Không tìm thấy dữ kiện có căn cứ trong WikiCrop-KG để trả lời câu hỏi này.",
            citations=[],
            communities_used=[],
            entities_used=[],
            refused=True,
        ).model_dump()

    ctx = {
        "query": query,
        "mode_used": "local",
        "entities": [],
        "facts": [],
        "relationships": [],
        "text_units": [
            {"unit_id": u["unit_id"], "page_title": u.get("page_title", ""), "clean_text": u.get("clean_text", "")[:1200]}
            for u in units
        ],
        "communities": [],
        "global_map_points": [],
    }
    raw_ans, _i, _o, _m = transport.extract_raw(
        prompt=json.dumps(ctx, ensure_ascii=False),
        system_prompt="Vector-only baseline",
        schema=GraphRAGAnswer.model_json_schema(),
    )
    ans = GraphRAGAnswer.model_validate_json(raw_ans)
    valid_ids = {u["unit_id"] for u in units}
    ans.citations = [c for c in ans.citations if c.source_id in valid_ids]
    return ans.model_dump()


def _quote_matches_source(quote: str, source_text: str) -> bool:
    q_norm = re.sub(r"\s+", " ", norm_vi_key(quote)).strip()
    s_norm = re.sub(r"\s+", " ", norm_vi_key(source_text)).strip()
    if not q_norm or not s_norm:
        return False
    if q_norm in s_norm or s_norm in q_norm:
        return True
    q_toks = set(_content_tokens(q_norm))
    s_toks = set(_content_tokens(s_norm))
    return bool(q_toks and len(q_toks & s_toks) / len(q_toks) >= 0.7)


def evaluate_qa_ablation(
    index: LocalGraphRAGIndex,
    qa_items: list[dict[str, Any]],
    *,
    modes: tuple[str, ...] = ("vector_only", "local", "hybrid", "global"),
    transport: ExtractorPort | None = None,
    top_k: int = 6,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Chạy đánh giá Ablation QA trên 4 chế độ với Accuracy, Safe Refusal, Citation Valid-ID, Quote Match và 95% Bootstrap CI."""
    eff_transport = transport or OfflineEvidenceSynthesizer()
    rag = WikiCropGraphRAG(local_index=index, transport=eff_transport)
    m = index.manifest
    embed_fn, _ = build_query_embedder(
        m.get("embedding_backend", "hash"),
        m.get("embedding_model") or None,
        int(m.get("embedding_dim", 384)),
    )

    source_text_by_id: dict[str, str] = {}
    for u in index.text_units:
        source_text_by_id[str(u.get("unit_id", ""))] = str(u.get("clean_text", ""))
    for f in index.facts:
        fid = str(f.get("fact_id", ""))
        parts = [
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("summary") or ""),
            str(f.get("dosage_text") or ""),
            " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)),
        ]
        source_text_by_id[fid] = " ".join(parts)
    for c in index.communities:
        source_text_by_id[str(c.get("community_key", ""))] = f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}"
    for e in index.entities:
        source_text_by_id[str(e.get("entity_key", ""))] = f"{e.get('ten', '')} {' '.join(e.get('cach_goi') or [])}"

    results_by_mode: dict[str, Any] = {}
    for mode in modes:
        acc_vals: list[float] = []
        in_dom_acc_vals: list[float] = []
        ood_refusal_vals: list[float] = []
        false_refusal_vals: list[float] = []
        cit_valid_vals: list[float] = []
        quote_match_vals: list[float] = []

        for item in qa_items:
            query = str(item.get("query") or "")
            is_ood = bool(item.get("is_ood", False))
            expected_kws = [norm_vi_key(str(x)) for x in (item.get("expected_keywords") or item.get("expected_answers") or []) if str(x).strip()]

            if mode == "vector_only":
                res = _run_vector_only(index, query, embed_fn, eff_transport, top_k)
            else:
                res = rag.answer(query, mode=mode, top_k=top_k)

            refused = bool(res.get("refused", False))
            ans_norm = norm_vi_key(str(res.get("answer") or ""))

            if is_ood:
                ok = 1.0 if refused else 0.0
                ood_refusal_vals.append(ok)
                acc_vals.append(ok)
            else:
                false_refusal_vals.append(1.0 if refused else 0.0)
                if refused:
                    ok = 0.0
                elif expected_kws:
                    ok = 1.0 if all(kw in ans_norm for kw in expected_kws) else 0.0
                else:
                    ok = 1.0 if bool(ans_norm) else 0.0
                in_dom_acc_vals.append(ok)
                acc_vals.append(ok)

            if not refused:
                cits = res.get("citations") or []
                valid_ok = 1.0 if (cits and all(str(c.get("source_id") or "") in source_text_by_id for c in cits)) else 0.0
                cit_valid_vals.append(valid_ok)
                if cits:
                    matched_q = sum(
                        1
                        for c in cits
                        if _quote_matches_source(str(c.get("quote") or ""), source_text_by_id.get(str(c.get("source_id") or ""), ""))
                    )
                    quote_match_vals.append(matched_q / len(cits))
                else:
                    quote_match_vals.append(0.0)

        results_by_mode[mode] = {
            "total_queries": len(qa_items),
            "accuracy": bootstrap_ci(acc_vals, n_resamples=n_bootstrap, seed=seed),
            "in_domain_accuracy": bootstrap_ci(in_dom_acc_vals, n_resamples=n_bootstrap, seed=seed),
            "safe_refusal": bootstrap_ci(ood_refusal_vals, n_resamples=n_bootstrap, seed=seed),
            "false_refusal_rate": bootstrap_ci(false_refusal_vals, n_resamples=n_bootstrap, seed=seed),
            "citation_valid_id_rate": bootstrap_ci(cit_valid_vals, n_resamples=n_bootstrap, seed=seed),
            "quote_match": bootstrap_ci(quote_match_vals, n_resamples=n_bootstrap, seed=seed),
        }

    return {
        "modes": list(modes),
        "ablation": results_by_mode,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá Extraction P/R/F1 và GraphRAG QA Ablation cho WikiCrop-KG v5.2")
    p.add_argument("--gold-extraction", type=Path, default=None, help="File JSON/JSONL Gold Set cho trích xuất")
    p.add_argument("--pred-extraction", type=Path, default=None, help="File JSON/JSONL kết quả dự đoán trích xuất")
    p.add_argument("--index-dir", type=Path, default=None, help="Thư mục GraphRAG Index cục bộ (mặc định: data/graphrag_index)")
    p.add_argument("--qa-set", type=Path, default=None, help="File JSON/JSONL câu hỏi benchmark (query, is_ood, expected_keywords)")
    p.add_argument("--modes", nargs="+", default=["vector_only", "local", "hybrid", "global"])
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--live-agy", action="store_true", help="Dùng AgyTransport thật thay vì OfflineEvidenceSynthesizer")
    p.add_argument("--output", type=Path, default=None, help="Ghi báo cáo JSON ra file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report: dict[str, Any] = {}

    if args.gold_extraction and args.pred_extraction:
        gold = load_records_file(args.gold_extraction)
        pred = load_records_file(args.pred_extraction)
        report["extraction"] = evaluate_extraction_prf1(
            gold,
            pred,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

    if args.qa_set:
        idx_dir = args.index_dir or Path("data/graphrag_index")
        idx = LocalGraphRAGIndex(idx_dir)
        qa_items = load_records_file(args.qa_set)
        transport: ExtractorPort | None = None
        if args.live_agy:
            from wikicrop_kg.extract.agy_transport import AgyTransport

            transport = AgyTransport()
        report["qa_ablation"] = evaluate_qa_ablation(
            idx,
            qa_items,
            modes=tuple(args.modes),
            transport=transport,
            top_k=args.top_k,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

    if not report:
        print("Hãy truyền (--gold-extraction và --pred-extraction) hoặc --qa-set để chạy đánh giá.", file=sys.stderr)
        return 1

    txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
