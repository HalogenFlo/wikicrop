"""Xuất và nạp GraphRAG Index cục bộ (`data/graphrag_index/`) cho Local Search & Global Map-Reduce Search."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wikicrop_kg.core.json_utils import norm_vi_key

if TYPE_CHECKING:
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

_VI_STOPWORDS = frozenset({
    "là", "gì", "của", "và", "các", "những", "có", "được", "trong", "cho",
    "với", "trên", "tại", "khi", "để", "về", "như", "thế", "nào", "bao", "nhiêu",
    "cây", "trồng", "loại", "cần", "nên", "hay", "hoặc", "bằng", "từ", "đến",
    "một", "này", "đó", "đây", "vậy", "thì", "mà", "rất", "hơn", "nhất",
    "ai", "đâu", "sao", "mấy", "hôm", "nay", "hiện",
})
_TOKEN_RE = re.compile(r"[^\W\d_][\w-]+|\d+", re.UNICODE)
_SINGLE_CAP_RE = re.compile(r"\b[A-Z]\b")

_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "kg/ha": ("yield", 1.0),
    "tạ/ha": ("yield", 100.0),
    "ta/ha": ("yield", 100.0),
    "tấn/ha": ("yield", 1000.0),
    "tan/ha": ("yield", 1000.0),
    "tấn/ha/năm": ("yield_yr", 1000.0),
    "kg/ha/năm": ("yield_yr", 1.0),
    "g/m2": ("yield", 10.0),
    "g/m²": ("yield", 10.0),
    "cây/ha": ("density_ha", 1.0),
    "cây/m2": ("density_ha", 10000.0),
    "cây/m²": ("density_ha", 10000.0),
    "cây/m^2": ("density_ha", 10000.0),
    "mm/năm": ("rain_mm_yr", 1.0),
    "g/quả": ("fruit_mass_g", 1.0),
    "kg/quả": ("fruit_mass_g", 1000.0),
    "mg": ("mass", 1e-6),
    "g": ("mass", 1e-3),
    "kg": ("mass", 1.0),
    "yến": ("mass", 10.0),
    "yen": ("mass", 10.0),
    "tạ": ("mass", 100.0),
    "ta": ("mass", 100.0),
    "tấn": ("mass", 1000.0),
    "tan": ("mass", 1000.0),
    "mm": ("length", 0.001),
    "cm": ("length", 0.01),
    "dm": ("length", 0.1),
    "m": ("length", 1.0),
    "km": ("length", 1000.0),
    "m2": ("area", 1.0),
    "m²": ("area", 1.0),
    "ha": ("area", 10000.0),
    "ngày": ("duration_day", 1.0),
    "ngay": ("duration_day", 1.0),
    "tuần": ("duration_day", 7.0),
    "tuan": ("duration_day", 7.0),
    "tháng": ("duration_day", 30.0),
    "thang": ("duration_day", 30.0),
    "năm": ("duration_day", 365.0),
    "nam": ("duration_day", 365.0),
    "phút": ("duration_hour", 1.0 / 60.0),
    "phut": ("duration_hour", 1.0 / 60.0),
    "giờ": ("duration_hour", 1.0),
    "gio": ("duration_hour", 1.0),
    "°c": ("temp_c", 1.0),
    "độ c": ("temp_c", 1.0),
    "do c": ("temp_c", 1.0),
    "%": ("percent", 1.0),
    "mg/100g": ("vit_conc", 1.0),
    "mg%": ("vit_conc", 1.0),
    "ppm": ("ppm", 1.0),
    "mg/kg": ("ppm", 1.0),
    "mg/l": ("ppm", 1.0),
    "ph": ("ph", 1.0),
    "brix": ("brix", 1.0),
    "°brix": ("brix", 1.0),
    "độ brix": ("brix", 1.0),
    "do brix": ("brix", 1.0),
    "‰": ("permille", 1.0),
}

_UNIT_PAT = (
    r"tấn/ha/năm|kg/ha/năm|tấn/ha|tạ/ha|kg/ha|cây/m\^?2|cây/m²|cây/ha|mm/năm|kg/quả|g/quả|"
    r"g/m[2²]|mg/100g|mg/kg|mg/l|mg%|°\s*brix|độ\s*brix|brix|°\s*c|độ\s*c|"
    r"tấn|tạ|yến|kg|mg|mm|cm|dm|km|m[2²]|ha|ngày|tuần|tháng|năm|giờ|phút|ppm|‰|%|g|m"
)
_NUM_PAT = r"(-?\d+(?:[.,]\d+)?)"
_RANGE_RE = re.compile(
    rf"(?:từ|khoảng)\s+{_NUM_PAT}\s*({_UNIT_PAT})?\s*(?:đến|tới|-|–)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_GE_RE = re.compile(
    rf"(?:(?:>=|≥|tối\s+thiểu|ít\s+nhất)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|từ\s+{_NUM_PAT}\s*({_UNIT_PAT})?\s*trở\s+lên)(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_GT_RE = re.compile(
    rf"(?:>|trên|lớn\s+hơn|cao\s+hơn|nhiều\s+hơn|vượt)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_LE_RE = re.compile(
    rf"(?:(?:<=|≤|tối\s+đa|không\s+quá)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|{_NUM_PAT}\s*({_UNIT_PAT})?\s*trở\s+xuống)(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_LT_RE = re.compile(
    rf"(?:<|dưới|nhỏ\s+hơn|thấp\s+hơn|ít\s+hơn)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)


def _norm_unit_str(unit: str) -> str:
    return (
        re.sub(r"\s+", " ", (unit or "").strip().lower())
        .replace("° c", "°c")
        .replace("° brix", "°brix")
    )


def _canonicalize_unit_value(value: float, unit: str) -> tuple[str, float] | None:
    u = _norm_unit_str(unit)
    if not u:
        return None
    entry = _UNIT_SCALE.get(u)
    if entry is None:
        return None
    return entry[0], value * entry[1]


def _infer_metric_hint(raw: str, match_start: int, unit: str) -> str:
    """Suy ra ngữ cảnh chỉ tiêu gần biểu thức số để tránh so nhầm đơn vị trùng (% độ ẩm vs % Brix, ngày bảo quản vs TGST)."""
    u = _norm_unit_str(unit)
    prefix = norm_vi_key(raw[max(0, match_start - 36) : match_start])
    if u == "ph" or re.search(r"\b(?:độ\s+)?ph\b", prefix):
        return "ph"
    if u == "brix" or "brix" in prefix or "độ ngọt" in prefix or "chất khô hòa tan" in prefix:
        return "brix"
    if u == "permille" or "độ mặn" in prefix or "mặn" in prefix:
        return "salinity"
    if any(k in prefix for k in ("năng suất", "sản lượng")):
        return "nang_suat"
    if any(k in prefix for k in ("thời gian sinh trưởng", "tgst", "sinh trưởng", "ngắn ngày", "dài ngày")):
        return "thoi_gian_sinh_truong"
    if any(k in prefix for k in ("chiều cao", "cao cây")):
        return "chieu_cao_cay"
    if any(k in prefix for k in ("nhiệt độ",)):
        return "nhiet_do"
    if any(k in prefix for k in ("lượng mưa",)):
        return "do_am_luong_mua"
    return ""


def parse_numeric_constraints(query: str) -> list[dict[str, Any]]:
    """Phân tích điều kiện so sánh số học (> X, < X, >= X, <= X, từ X đến Y) kèm đơn vị quy đổi và ngữ cảnh chỉ tiêu."""
    raw = query or ""
    constraints: list[dict[str, Any]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(not (span[1] <= s or span[0] >= e) for s, e in used_spans)

    def _infer_unit(unit_candidate: str | None, match_start: int) -> str:
        u = _norm_unit_str(unit_candidate or "")
        if u:
            return u
        prefix = norm_vi_key(raw[max(0, match_start - 28) : match_start])
        if re.search(r"\bph\b", prefix):
            return "ph"
        if re.search(r"\bbrix\b", prefix):
            return "brix"
        return ""

    for m in _RANGE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        lo = float(m.group(1).replace(",", "."))
        hi = float(m.group(3).replace(",", "."))
        if lo > hi:
            lo, hi = hi, lo
        unit = _infer_unit(m.group(4) or m.group(2), m.start())
        hint = _infer_metric_hint(raw, m.start(), unit)
        constraints.append({"op": "between", "min_val": lo, "max_val": hi, "unit": unit, "metric_hint": hint})

    for m in _GE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val_str = m.group(1) or m.group(3)
        unit_str = m.group(2) or m.group(4)
        val = float(val_str.replace(",", "."))
        unit = _infer_unit(unit_str, m.start())
        hint = _infer_metric_hint(raw, m.start(), unit)
        constraints.append({"op": ">=", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    for m in _LE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val_str = m.group(1) or m.group(3)
        unit_str = m.group(2) or m.group(4)
        val = float(val_str.replace(",", "."))
        unit = _infer_unit(unit_str, m.start())
        hint = _infer_metric_hint(raw, m.start(), unit)
        constraints.append({"op": "<=", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    for m in _GT_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val = float(m.group(1).replace(",", "."))
        unit = _infer_unit(m.group(2), m.start())
        hint = _infer_metric_hint(raw, m.start(), unit)
        constraints.append({"op": ">", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    for m in _LT_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val = float(m.group(1).replace(",", "."))
        unit = _infer_unit(m.group(2), m.start())
        hint = _infer_metric_hint(raw, m.start(), unit)
        constraints.append({"op": "<", "min_val": val, "max_val": val, "unit": unit, "metric_hint": hint})

    return constraints


def _fact_matches_metric_hint(fact: dict[str, Any], hint: str) -> bool:
    """Kiểm tra QuanSatTinhTrang có cùng loại chỉ tiêu với metric_hint của constraint hay không."""
    if not hint:
        return True
    tn = norm_vi_key(str(fact.get("trait_name") or ""))
    tf = str(fact.get("trait_family") or "").strip().lower()
    if hint == "ph":
        return bool(re.search(r"\bph\b", tn)) or "ph " in tn or tn.endswith(" ph")
    if hint == "brix":
        return any(k in tn for k in ("brix", "độ ngọt", "chất khô hòa tan", "chất rắn hòa tan"))
    if hint == "salinity":
        return any(k in tn for k in ("độ mặn", "chịu mặn", "mặn"))
    if hint == "nang_suat":
        return tf == "nang_suat" or any(k in tn for k in ("năng suất", "sản lượng"))
    if hint == "thoi_gian_sinh_truong":
        return tf == "thoi_gian_sinh_truong" or any(k in tn for k in ("thời gian sinh trưởng", "tgst", "thu hoạch", "chín", "sinh trưởng"))
    if hint == "chieu_cao_cay":
        return tf == "chieu_cao_cay" or "chiều cao" in tn
    if hint == "nhiet_do":
        return tf == "nhiet_do" or "nhiệt độ" in tn
    if hint == "do_am_luong_mua":
        return tf == "do_am_luong_mua" or "lượng mưa" in tn or "độ ẩm" in tn
    return True


def evaluate_fact_constraints_strict(fact: dict[str, Any], constraints: list[dict[str, Any]]) -> str:
    """Đánh giá chặt 1 QuanSatTinhTrang: 'contained' | 'overlap' | 'mismatch' | 'other_dim' | 'uncomparable'."""
    if not constraints or fact.get("fact_type") != "QuanSatTinhTrang":
        return "uncomparable"
    if fact.get("canonical_value_min") is not None or fact.get("canonical_value_max") is not None:
        raw_min = fact.get("canonical_value_min")
        raw_max = fact.get("canonical_value_max")
        f_unit = _norm_unit_str(str(fact.get("canonical_unit") or fact.get("unit_raw") or ""))
    else:
        raw_min = fact.get("gia_tri_min")
        raw_max = fact.get("gia_tri_max")
        f_unit = _norm_unit_str(str(fact.get("unit_raw") or fact.get("canonical_unit") or ""))
    if raw_min is None and raw_max is None:
        return "uncomparable"
    try:
        f_min = float(raw_min if raw_min is not None else raw_max)
        f_max = float(raw_max if raw_max is not None else raw_min)
    except (TypeError, ValueError):
        return "uncomparable"
    if f_min > f_max:
        f_min, f_max = f_max, f_min

    tn_low = norm_vi_key(str(fact.get("trait_name") or ""))
    if not f_unit and re.search(r"\bph\b", tn_low):
        f_unit = "ph"
    has_other_dim = False
    for c in constraints:
        hint = str(c.get("metric_hint") or "")
        if hint and not _fact_matches_metric_hint(fact, hint):
            has_other_dim = True
            continue
        q_unit = str(c.get("unit") or "")
        q_lo_raw = float(c["min_val"])
        q_hi_raw = float(c["max_val"])
        if q_unit == "brix" and f_unit in {"%", "brix", "°brix", ""}:
            if hint == "brix" or "brix" in tn_low or "độ ngọt" in tn_low:
                q_lo, q_hi = q_lo_raw, q_hi_raw
                v_lo, v_hi = f_min, f_max
            else:
                has_other_dim = True
                continue
        elif q_unit:
            if not f_unit:
                has_other_dim = True
                continue
            q_canon_lo = _canonicalize_unit_value(q_lo_raw, q_unit)
            q_canon_hi = _canonicalize_unit_value(q_hi_raw, q_unit)
            f_canon_lo = _canonicalize_unit_value(f_min, f_unit)
            f_canon_hi = _canonicalize_unit_value(f_max, f_unit)
            if q_canon_lo is not None and f_canon_lo is not None and q_canon_hi is not None and f_canon_hi is not None:
                if q_canon_lo[0] != f_canon_lo[0]:
                    has_other_dim = True
                    continue
                q_lo, q_hi = q_canon_lo[1], q_canon_hi[1]
                v_lo, v_hi = f_canon_lo[1], f_canon_hi[1]
            elif q_unit == f_unit:
                q_lo, q_hi = q_lo_raw, q_hi_raw
                v_lo, v_hi = f_min, f_max
            else:
                has_other_dim = True
                continue
        else:
            q_lo, q_hi = q_lo_raw, q_hi_raw
            v_lo, v_hi = f_min, f_max

        op = c["op"]
        if op == ">":
            if v_lo > q_lo:
                return "contained"
            if v_hi > q_lo:
                return "overlap"
            return "mismatch"
        if op == ">=":
            if v_lo >= q_lo:
                return "contained"
            if v_hi >= q_lo:
                return "overlap"
            return "mismatch"
        if op == "<":
            if v_hi < q_hi:
                return "contained"
            if v_lo < q_hi:
                return "overlap"
            return "mismatch"
        if op == "<=":
            if v_hi <= q_hi:
                return "contained"
            if v_lo <= q_hi:
                return "overlap"
            return "mismatch"
        # between [q_lo, q_hi]
        if v_lo >= q_lo and v_hi <= q_hi:
            return "contained"
        if v_hi >= q_lo and v_lo <= q_hi:
            return "overlap"
        return "mismatch"
    return "other_dim" if has_other_dim else "uncomparable"


def _evaluate_fact_constraints(fact: dict[str, Any], constraints: list[dict[str, Any]]) -> str:
    """Kiểm tra 1 QuanSatTinhTrang trước các điều kiện số học: match | mismatch | other_dim | uncomparable."""
    res = evaluate_fact_constraints_strict(fact, constraints)
    if res in {"contained", "overlap"}:
        return "match"
    return res


_TAX_COMPOUND_MASK_RE = re.compile(
    r"\b(?:(?:bắc|trung|nam|đông|tây|toàn|cục|nội)\s+bộ|"
    r"bộ\s+(?:rễ|lá|phận|máy|gen|nhiễm|sưu\s+tập)|"
    r"chi\s+(?:phí|tiết|tiêu|nhánh|cục))\b",
    re.IGNORECASE,
)


def has_taxonomy_query_intent(query: str) -> dict[str, bool]:
    """Nhận diện chính xác ý định hỏi phân loại sinh học / nhóm cây (khử nhiễu 'phân' bón và từ ghép 'Bắc Bộ', 'bộ rễ', 'chi phí')."""
    q_norm = norm_vi_key(query or "")
    q_masked = _TAX_COMPOUND_MASK_RE.sub(" ", q_norm)
    toks = set(re.findall(r"[^\W\d_][\w-]+|\d+", q_masked, re.UNICODE))
    ask_ho = "họ" in toks
    ask_chi = "chi" in toks
    ask_bo = "bộ" in toks
    ask_loai = bool(
        re.search(
            r"\b(?:thuộc\s+loài(?!\s+cây\s+trồng\s+nhóm)|loài\s+nào|loài\s+thực\s+vật|tên\s+khoa\s+học|danh\s+pháp)\b",
            q_masked,
        )
    )
    ask_phan_loai = "phân loại" in q_masked
    ask_nhom = "nhóm" in toks and any(
        k in q_norm for k in ("thuộc nhóm", "nhóm cây", "nhóm nào", "phân nhóm", "thuộc loài cây trồng nhóm")
    )
    is_tax = ask_ho or ask_chi or ask_bo or ask_loai or ask_phan_loai
    return {
        "is_tax": is_tax,
        "ask_ho": ask_ho,
        "ask_chi": ask_chi,
        "ask_bo": ask_bo,
        "ask_loai": ask_loai,
        "ask_phan_loai": ask_phan_loai,
        "ask_nhom": ask_nhom,
    }


def _content_tokens(text: str) -> list[str]:
    raw = text or ""
    norm = norm_vi_key(raw)
    toks = [t for t in _TOKEN_RE.findall(norm) if len(t) >= 2 and t not in _VI_STOPWORDS]
    cap_toks = [c.lower() for c in _SINGLE_CAP_RE.findall(raw)]
    if not cap_toks:
        return toks
    seen = set(toks)
    for c in cap_toks:
        if c not in seen:
            seen.add(c)
            toks.append(c)
    return toks


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def export_graphrag_index(
    bundle: GraphBundle,
    out_dir: Path,
    *,
    embedding_backend: str = "hash",
    embedding_model: str = "",
    embedding_dim: int = 384,
) -> dict[str, Any]:
    """Xuất toàn bộ GraphBundle + embedding sang thư mục GraphRAG Index cục bộ tự chứa."""
    from wikicrop_kg.graph.neo4j_loader import enrich_communities_v54

    out_dir.mkdir(parents=True, exist_ok=True)
    if bundle.communities:
        enrich_communities_v54(bundle, embedding_dim=embedding_dim)
    page_titles = {int(p["page_id"]): p["title"] for p in bundle.pages}
    page_types = {int(p["page_id"]): str(p.get("page_type") or "") for p in bundle.pages}
    _excluded_page_types = {"main_page", "list", "variety_list"}

    # 1) TextUnits (loại bỏ vector nặng khỏi JSONL vì đã nén trong embeddings.npz)
    # V7 fail-closed: loại main_page / list / variety_list / quarantined / reference / excluded units
    unit_rows: list[dict[str, Any]] = []
    unit_vecs: list[list[float]] = []
    unit_ids: list[str] = []
    actual_dim = embedding_dim
    for u in bundle.text_units:
        pid = int(u["page_id"])
        ptype = str(u.get("page_type") or page_types.get(pid, "")).strip().lower()
        ptitle = page_titles.get(pid, "")
        ptitle_norm = norm_vi_key(ptitle)
        is_ref = bool(u.get("is_reference_section", False) or u.get("chunk_kind") == "reference_section")
        is_q = bool(u.get("source_quarantined", False))
        is_excl = bool(u.get("exclude_from_retrieval", False))
        if ptype in _excluded_page_types or ptitle_norm in {"main page", "trang chinh"} or is_ref or is_q or is_excl:
            continue
        vec = u.get("embedding") or []
        if vec:
            actual_dim = len(vec)
        unit_vecs.append(vec or [0.0] * actual_dim)
        unit_ids.append(u["unit_id"])
        unit_rows.append({
            "unit_id": u["unit_id"],
            "page_id": pid,
            "page_title": ptitle,
            "page_type": ptype,
            "order_index": int(u["order_index"]),
            "chunk_kind": u["chunk_kind"],
            "heading_path": u["heading_path"],
            "clean_text": u["clean_text"],
            "source_quarantined": is_q,
            "is_reference_section": is_ref,
            "exclude_from_retrieval": is_excl,
        })

    # 2) Entities (Layer 1 + Layer 2)
    entity_rows: list[dict[str, Any]] = []
    entity_name_by_key: dict[str, str] = {}
    for label, items, key_field in (
        ("CayTrong", bundle.crops, "crop_key"),
        ("GiongCay", bundle.varieties, "variety_key"),
        ("NhomCay", bundle.crop_groups, "key"),
        ("PhanNhomGiong", bundle.variety_subgroups, "key"),
        ("PhanLoaiSinhHoc", bundle.taxa, "taxon_key"),
    ):
        for it in items:
            ek = it[key_field]
            ten = it.get("ten", "")
            entity_name_by_key[ek] = ten
            row_e: dict[str, Any] = {
                "entity_key": ek,
                "label": label,
                "ten": ten,
                "cach_goi": list(it.get("cach_goi", [])),
                "mo_ta": it.get("mo_ta", ""),
                "plantdb_id": it.get("plantdb_id", ""),
            }
            if label == "CayTrong":
                row_e["vai_tro"] = it.get("vai_tro", "cay_trong")
            entity_rows.append(row_e)
    for c in bundle.concepts:
        ck = c["concept_key"]
        entity_name_by_key[ck] = c.get("ten", "")
        entity_rows.append({
            "entity_key": ck,
            "label": c["sub_label"],
            "ten": c.get("ten", ""),
            "cach_goi": list(c.get("cach_goi", [])),
            "mo_ta": c.get("mo_ta", ""),
            "properties": c.get("properties", {}),
        })

    # 3) Facts (N-ary Layer 3 với subject, khái niệm và trích dẫn CHUNG_MINH_BOI đã giải mã sẵn)
    fact_subject: dict[str, tuple[str, str]] = {}
    fact_trait: dict[str, str] = {}
    fact_pests: dict[str, list[str]] = {}
    fact_materials: dict[str, list[str]] = {}
    fact_avoid_materials: dict[str, list[str]] = {}
    fact_replaces: dict[str, list[str]] = {}
    fact_baseline: dict[str, list[str]] = {}
    fact_concept_keys: dict[str, list[str]] = {}
    fact_evidence: dict[str, list[dict[str, str]]] = {}
    domain_rels: list[dict[str, Any]] = []
    comm_targets: dict[str, list[str]] = {}
    comm_parent: dict[str, str] = {}
    prov_labels = {"TaiLieuNguon", "DoanVanBan", "TheLoaiWiki", "PhienChay"}
    non_rel_export_labels = prov_labels | {"QuanSatTinhTrang", "HuongDanDacTri", "BuocCanhTac", "CongDong"}

    for e in bundle.edges:
        rt = e["rel_type"]
        sl, sk = e["src_label"], e["src_key"]
        dl, dk = e["dst_label"], e["dst_key"]
        if rt in {"DO_TINH_TRANG", "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "TRANH_VAT_TU", "O_GIAI_DOAN", "TRONG_DIEU_KIEN", "AP_DUNG_TAI", "LIEN_QUAN_DEN", "DOI_CHUNG_VOI"}:
            fact_concept_keys.setdefault(sk, []).append(dk)
        if rt in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
            fact_subject[dk] = (sk, entity_name_by_key.get(sk, sk))
        elif rt == "DO_TINH_TRANG":
            fact_trait[sk] = entity_name_by_key.get(dk, dk)
        elif rt == "DAC_TRI_CHO":
            fact_pests.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "SU_DUNG_VAT_TU":
            fact_materials.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "TRANH_VAT_TU":
            fact_avoid_materials.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "THAY_THE_CHO" and sl == "BuocCanhTac" and dl == "BuocCanhTac":
            fact_replaces.setdefault(sk, []).append(dk)
        elif rt == "DOI_CHUNG_VOI" and sl == "QuanSatTinhTrang":
            fact_baseline.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "CHUNG_MINH_BOI":
            uid = str(dk)
            pid = int(uid.split(":")[1]) if uid.startswith("u:") and uid.split(":")[1].isdigit() else -1
            props = e.get("props") or {}
            quotes_raw = props.get("evidence_quotes") or [props.get("quote", "")]
            seen_q = {(item.get("unit_id"), item.get("quote")) for item in fact_evidence.get(sk, [])}
            for q in quotes_raw:
                q_str = str(q or "")
                if (uid, q_str) in seen_q:
                    continue
                seen_q.add((uid, q_str))
                fact_evidence.setdefault(sk, []).append({
                    "unit_id": uid,
                    "page_title": page_titles.get(pid, ""),
                    "quote": q_str,
                    "char_start": props.get("char_start"),
                    "char_end": props.get("char_end"),
                })
        elif rt == "TOM_TAT" and sl == "CongDong":
            tname = entity_name_by_key.get(dk, dk)
            if tname:
                comm_targets.setdefault(sk, []).append(tname)
        elif rt == "BAO_GOM" and sl == "CongDong" and dl == "CongDong":
            comm_parent[dk] = sk

        if sl not in non_rel_export_labels and dl not in non_rel_export_labels and rt != "CHUNG_MINH_BOI":
            domain_rels.append({
                "rel_type": rt,
                "src_label": sl,
                "src_key": sk,
                "src_name": entity_name_by_key.get(sk, sk),
                "dst_label": dl,
                "dst_key": dk,
                "dst_name": entity_name_by_key.get(dk, dk),
                "props": e.get("props", {}),
            })

    fact_rows: list[dict[str, Any]] = []
    for obs in bundle.observations:
        fid = obs["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "QuanSatTinhTrang",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "trait_name": fact_trait.get(fid, ""),
            "trait_family": obs.get("trait_family", ""),
            "gia_tri_min": obs.get("gia_tri_min"),
            "gia_tri_max": obs.get("gia_tri_max"),
            "canonical_unit": obs.get("canonical_unit", ""),
            "raw_value": obs.get("raw_value", ""),
            "unit_raw": obs.get("unit_raw", ""),
            "unit_conversion_status": obs.get("unit_conversion_status", ""),
            "comparison_type": obs.get("comparison_type", "absolute"),
            "season": obs.get("season", ""),
            "stage_names": list(obs.get("stage_names", [obs["stage_name"]] if obs.get("stage_name") else [])),
            "condition_names": list(obs.get("condition_names", [])),
            "location_names": list(obs.get("location_names", [])),
            "ocr_temp_suspect": bool(obs.get("ocr_temp_suspect", False)),
            "source_quarantined": bool(obs.get("source_quarantined", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "baseline_subject_name": (
                (obs.get("baseline_subject_name") or "").strip()
                or (fact_baseline[fid][0] if fact_baseline.get(fid) else None)
            ) or None,
            "conflict_flag": bool(obs.get("conflict_flag", False)),
            "evidence": fact_evidence.get(fid, []),
        })
    for pg in bundle.pesticide_guidances:
        fid = pg["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "HuongDanDacTri",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "target_pests": fact_pests.get(fid, []),
            "materials": fact_materials.get(fid, []),
            "dosage_text": pg.get("dosage_text", ""),
            "timing_text": pg.get("timing_text", ""),
            "generic_untargeted": bool(pg.get("generic_untargeted", False)),
            "regulatory_status": pg.get("regulatory_status", "standard"),
            "banned_materials": list(pg.get("banned_materials", [])),
            "source_quarantined": bool(pg.get("source_quarantined", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "replaces_fact_id": (fact_replaces[fid][0] if fact_replaces.get(fid) else None),
            "evidence": fact_evidence.get(fid, []),
        })
    for step in bundle.cultivation_steps:
        fid = step["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "BuocCanhTac",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "phase": step.get("phase", ""),
            "step_order": step.get("step_order", 0),
            "summary": step.get("summary", ""),
            "materials": fact_materials.get(fid, []),
            "avoid_materials": fact_avoid_materials.get(fid, []),
            "stage_names": list(step.get("stage_names", [step["stage_name"]] if step.get("stage_name") else [])),
            "condition_names": list(step.get("condition_names", [])),
            "location_names": list(step.get("location_names", [])),
            "ocr_temp_suspect": bool(step.get("ocr_temp_suspect", False)),
            "regulatory_status": step.get("regulatory_status", "standard"),
            "banned_materials": list(step.get("banned_materials", [])),
            "source_quarantined": bool(step.get("source_quarantined", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "replaces_fact_id": (fact_replaces[fid][0] if fact_replaces.get(fid) else None),
            "evidence": fact_evidence.get(fid, []),
        })

    # 4) Communities (Tầng 6)
    comm_rows: list[dict[str, Any]] = []
    comm_vecs: list[list[float]] = []
    comm_keys: list[str] = []
    for c in bundle.communities:
        vec = c.get("embedding") or [0.0] * actual_dim
        comm_vecs.append(vec)
        ck = c["community_key"]
        comm_keys.append(ck)
        comm_rows.append({
            "community_key": ck,
            "level": int(c.get("level", 0)),
            "tieu_de": c.get("tieu_de", ""),
            "tom_tat": c.get("tom_tat", ""),
            "diem_noi_bat": list(c.get("diem_noi_bat", [])),
            "sau_benh_chinh": list(c.get("sau_benh_chinh", [])),
            "ky_thuat_chinh": list(c.get("ky_thuat_chinh", [])),
            "do_quan_trong": float(c.get("do_quan_trong", 0.0)),
            "member_count": int(c.get("member_count", 0)),
            "taxonomy_only": bool(c.get("taxonomy_only", False)),
            "parent_community_key": c.get("parent_community_key") or comm_parent.get(ck),
            "target_entities": sorted(set(comm_targets.get(ck, []))),
        })

    _write_jsonl(out_dir / "text_units.jsonl", unit_rows)
    _write_jsonl(out_dir / "entities.jsonl", entity_rows)
    _write_jsonl(out_dir / "facts.jsonl", fact_rows)
    _write_jsonl(out_dir / "relationships.jsonl", domain_rels)
    _write_jsonl(out_dir / "communities.jsonl", comm_rows)

    unit_arr = (
        np.asarray(unit_vecs, dtype=np.float32)
        if unit_vecs
        else np.zeros((0, actual_dim), dtype=np.float32)
    )
    comm_arr = (
        np.asarray(comm_vecs, dtype=np.float32)
        if comm_vecs
        else np.zeros((0, actual_dim), dtype=np.float32)
    )
    np.savez_compressed(
        out_dir / "embeddings.npz",
        unit_embeddings=unit_arr,
        unit_ids=np.asarray(unit_ids),
        community_embeddings=comm_arr,
        community_keys=np.asarray(comm_keys),
    )

    manifest = {
        "schema_version": getattr(bundle, "schema_version", "wikicrop-v5.4-graphrag"),
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "embedding_dim": int(actual_dim),
        "counts": {
            "pages": len(bundle.pages),
            "text_units": len(unit_rows),
            "entities": len(entity_rows),
            "facts": len(fact_rows),
            "relationships": len(domain_rels),
            "communities": len(comm_rows),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


_HIGH_PRIORITY_REL_TYPES = frozenset({
    "CO_XUAT_XU_TU",
    "THICH_NGHI_TAI",
    "PHAT_SINH_TAI",
    "KE_NHIEM",
    "CHUA_HOAT_CHAT",
    "BI_HAI_BOI",
    "DUNG_DE",
    "KHANG",
    "NHIEM",
    "CHONG_CHIU",
    "THICH_HOP_VOI",
    "CHIU_DUOC",
    "NHAY_CAM_VOI",
    "CO_NGUON_GOC_TU",
    "DUOC_CHON_TAO_BOI",
    "CO_TAI_NGUYEN_GEN",
    "LAM_GOC_GHEP_CHO",
    "TRUYEN_BOI",
    "CO_KY_CHU_PHU",
    "CO_TRIEU_CHUNG",
})
_SEMANTIC_REL_TYPES = _HIGH_PRIORITY_REL_TYPES | frozenset({
    "BAO_GOM",
    "HO_TRO_CHAN_GIO",
    "XEN_CANH_VOI",
    "CUNG_CAP_DUONG_CHAT",
    "LUAN_CANH_VOI",
})


_VI_COMPOUND_MASK_RE = re.compile(
    r"\b(?:"
    r"điều\s+(?:kiện|trị|chỉnh|hòa|hoà|tiết|tra|khiển|chế|dưỡng|hành|lệ|khoản|phối|động|độ|này|đó)"
    r"|đào\s+(?:hố|rãnh|mương|đất|tạo|bới|xới)"
    r"|(?:tiến|thực|lưu|ban|vận)\s+hành"
    r"|tiêu\s+(?:chuẩn|diệt|thụ|hóa|hoá|thoát|nước)|(?:mục|chỉ)\s+tiêu|tưới\s+tiêu"
    r"|(?:biện|phương|giải)\s+pháp|pháp\s+(?:lý|luật)"
    r"|(?:tại|làm|như|vì|ra|cớ|ngôi|xử\s+l[ýí]|xu\s+l[iy])\s+sao"
    r"|\d+\s+sao|sao\s+(?:hỏa|mộc|thổ|kim|thủy|băng|chổi|trời|vàng)"
    r"|mít\s+ướt|dừa\s+cạn"
    r"|cá\s+(?:mập|heo|sấu|rô|lóc|tra|basa|chép)"
    r"|cam\s+(?:kết|đoan)|màu\s+cam"
    r"|bầu\s+(?:dục|trời|không\s+khí|cử|đất|ươm)"
    r"|đậu\s+(?:trái|quả|hoa|hạt)|tỷ\s+lệ\s+đậu"
    r"|(?:cổ|trổ|trỗ|đầu)\s+bông|bông\s+(?:lúa|gạo|hoa|cờ)"
    r"|trà\s+(?:lúa|sớm|muộn|chính\s+vụ|xuân|mùa)"
    r"|nhãn\s+(?:hiệu|mác)"
    r"|(?:công|kỹ)\s+nghệ"
    r"|lạc\s+hậu|liên\s+lạc"
    r"|lây\s+lan|lan\s+rộng|lan\s+truyền"
    r"|khoảng\s+cách"
    r"|(?:có|ra|cho|đậu|mang|đơm)\s+trái"
    r"|bông\s+lúa|trổ\s+bông"
    r"|bầu\s+đất|đất\s+bầu"
    r"|đơn\s+vị|vị\s+(?:trí|ngọt|chua)|(?:hương|mùi)\s+vị"
    r"|(?:công|tuyên|ban|phân)\s+bố|bố\s+(?:trí|mẹ|cục)|cán\s+bộ"
    r"|chỉ\s+dẫn|danh\s+pháp|(?:lưu|chú|như)\s+ý|\bý\s+(?:nghĩa|kiến|tưởng|định)"
    r"|(?:liệt|thống)\s+kê|kê\s+khai"
    r"|(?:đầy|dư|vừa)\s+đủ|hồ\s+sơ|địa\s+(?:danh|lý|phương)"
    r"|nổi\s+tiếng|quốc\s+gia"
    r"|phân\s+(?:loại|tích|biệt|bố|nhánh|hóa|chia|tách|đoạn|cấp|vùng|họ|chi|loài|bộ)"
    r"|thành\s+phần"
    r"|mối\s+(?:liên\s+hệ|quan\s+hệ|tương\s+quan|liên\s+kết)"
    r"|(?:trên\s+|nền\s+|chân\s+)đất\s+(?:trồng\s+)?lúa|đất\s+lúa"
    r"|(?:xen|luân|độc|đa|thâm|quảng|chuyên)\s+canh|canh\s+tác"
    r"|(?:quản\s+lý|dịch\s+hại|cây\s+trồng|biện\s+pháp)\s+tổng\s+hợp"
    r"|thường\s+(?:xuyên|gặp|thấy|dùng)|(?:thông|bình)\s+thường"
    r"|gieo\s+(?:trồng|sạ|hạt|cấy|ươm)"
    r")\b"
)

GENERIC_SINGLE_WORD_ALIAS_NOISE = frozenset({
    "trắng", "đỏ", "vàng", "xanh", "đen", "tím", "nâu", "hồng", "xám",
    "cao", "thấp", "ngắn", "dài", "sớm", "muộn", "lớn", "nhỏ", "mới", "cũ",
    "thơm", "ngọt", "chua", "đắng", "cay", "nhạt", "mặn", "tươi", "khô",
    "sạch", "tốt", "xấu", "nhanh", "chậm", "mạnh", "yếu", "cứng", "mềm",
    "cây", "giống", "bệnh", "sâu", "thuốc", "phân", "lá", "hoa", "quả", "hạt", "rễ", "thân",
})


def mask_vi_compound_homonyms(text_norm: str) -> str:
    """Che các từ ghép tiếng Việt dễ gây nhiễu từ đơn đồng âm với tên cây trồng (điều kiện -> Điều, đào hố -> Đào...).

    Bảo toàn tuyệt đối độ dài & tọa độ ký tự `(start, end)` so với `text_norm` gốc để mọi thuật toán
    non-overlapping span decoding (`find_query_entities`, `_resolve_query_focus_entities`) luôn nhất quán.
    """
    return _VI_COMPOUND_MASK_RE.sub(lambda m: " " * len(m.group(0)), text_norm or "")
_CASE_SENSITIVE_ABBREV_RE = re.compile(r"^(?:[A-Z]{1,4}|[A-Z][a-z])$")
_GENERIC_1WORD_LABELS = frozenset({"DieuKienMoiTruong", "BoPhanCay", "GiaiDoanSinhTruong", "CongDungSanPham"})
_PHASE_KEYWORDS: dict[str, set[str]] = {
    "bon_phan": {"bon", "phan", "dam", "lan", "kali", "ure", "npk", "huu", "co", "chuong"},
    "thoi_vu": {"thoi", "vu", "gieo", "lich", "xuong", "mua"},
    "lam_dat": {"lam", "dat", "cay", "bua", "len", "liep", "ph", "thoat"},
    "tuoi_tieu": {"tuoi", "tieu", "nuoc", "am"},
    "thu_hoach": {"thu", "hoach", "hai", "chin"},
    "mat_do": {"mat", "do", "khoang", "cach", "cay"},
    "chon_giong": {"giong", "ngam", "u"},
}
_PHASE_ACCENTED_TRIGGERS: dict[str, tuple[str, ...]] = {
    "bon_phan": (
        "bón", "bón phân", "phân bón", "bón lót", "bón thúc",
        "phân đạm", "phân lân", "phân kali", "kali", "urê", "ure",
        "npk", "phân chuồng", "phân hữu cơ", "phân hóa học", "vôi bột",
    ),
    "thoi_vu": ("thời vụ", "mùa vụ", "lịch gieo", "gieo trồng", "gieo sạ", "xuống giống"),
    "lam_dat": ("làm đất", "cày bừa", "lên liếp", "đào hố", "chuẩn bị đất"),
    "tuoi_tieu": ("tưới tiêu", "tưới nước", "tưới", "tiêu nước", "thoát nước", "giữ ẩm"),
    "thu_hoach": ("thu hoạch", "độ chín", "bảo quản"),
    "mat_do": ("mật độ", "khoảng cách trồng", "khoảng cách"),
    "chon_giong": ("chọn giống", "ngâm ủ", "xử lý hạt giống", "hom giống"),
}


def _detect_phase_intents(query: str) -> set[str]:
    """Nhận diện giai đoạn canh tác từ câu hỏi bằng từ khóa có dấu, tránh nhiễu đồng âm (bốn/bón, phản/phân)."""
    q_norm = norm_vi_key(query or "")
    matched: set[str] = set()
    for ph, triggers in _PHASE_ACCENTED_TRIGGERS.items():
        if any(re.search(rf"(?<!\w){re.escape(tr)}(?!\w)", q_norm) for tr in triggers):
            matched.add(ph)
    return matched


def _norm_surface_compact(text: str) -> str:
    s = norm_vi_key(text or "")
    s = re.sub(r"\s*-\s*", "-", s)
    s = re.sub(r"\s*/\s*", "/", s)
    return re.sub(r"\s+", " ", s).strip()


def fold_code_tokens_d_stroke(text: str) -> str:
    """Fold Vietnamese Đ/đ -> D/d strictly on alphanumeric tokens containing digits (cultivar codes like ĐT2008 <-> DT2008)."""
    if not text or not any(ch.isdigit() for ch in text):
        return text
    return re.sub(
        r"\b[^\W_]*\d[^\W_]*\b",
        lambda m: m.group(0).replace("đ", "d").replace("Đ", "D"),
        text,
        flags=re.UNICODE,
    )


def _plain_vi_tokens(text: str) -> set[str]:
    """Chuẩn hóa tiếng Việt không dấu (đ->d) để so khớp ý định/heading phase ổn định."""
    raw = (text or "").replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", raw)
    unaccented = "".join(ch for ch in nfd if not unicodedata.combining(ch)).lower()
    return set(re.findall(r"[a-z0-9]+", unaccented))


def _distinct_matched_crop_subjects(query: str, top_entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Xác định các thực thể cây/giống thực sự khớp độc lập trong câu hỏi (loại trừ tiền tố bị bao hàm)."""
    q_norm = norm_vi_key(query)
    candidates: list[dict[str, Any]] = []
    for ent in top_entities:
        labels = ent.get("nhan") or ([ent.get("label")] if ent.get("label") else [])
        if not any(lbl in {"CayTrong", "GiongCay"} for lbl in labels):
            continue
        matched = (
            bool(ent.get("exact_match"))
            or float(ent.get("match_score", 0.0) or 0.0) >= 0.75
        )
        if matched:
            candidates.append(ent)
    if len(candidates) < 2:
        return candidates

    # Sắp xếp bề mặt khớp dài nhất trước (gồm cả tên chính và alias); nếu bề mặt ngắn nằm trong bề mặt dài thì không tính tách biệt
    def _ent_surfaces(e: dict[str, Any]) -> list[str]:
        raw = [
            str(e.get("ten") or e.get("ten_chinh") or ""),
            str(e.get("ten_chinh") or ""),
            *(str(a) for a in (e.get("cach_goi") or [])),
        ]
        out_s: list[str] = []
        seen_s: set[str] = set()
        for r in raw:
            rn = norm_vi_key(r)
            if len(rn) >= 2 and rn not in seen_s:
                seen_s.add(rn)
                out_s.append(rn)
        out_s.sort(key=lambda s: (-len(s), s))
        return out_s

    def _best_surface_in_q(e: dict[str, Any], text: str) -> str:
        for s in _ent_surfaces(e):
            if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text):
                return s
        return ""

    ordered = sorted(
        candidates,
        key=lambda e: (-len(_best_surface_in_q(e, q_norm)), str(e.get("entity_key") or "")),
    )
    residual_q = q_norm
    kept: list[dict[str, Any]] = []
    for ent in ordered:
        surf = _best_surface_in_q(ent, residual_q)
        if not surf:
            continue
        kept.append(ent)
        residual_q = re.sub(rf"(?<!\w){re.escape(surf)}(?!\w)", " ", residual_q)
    return kept


def score_and_filter_facts(
    query: str,
    facts: list[dict[str, Any]],
    top_entities: list[dict[str, Any]],
    top_units: list[dict[str, Any]],
    *,
    top_k_facts: int = 20,
    focus_subj_keys: set[str] | None = None,
    scope_to_focus: bool = False,
) -> list[dict[str, Any]]:
    """Lọc ocr_temp_suspect/generic_untargeted, áp điều kiện số học, chấm điểm & cân bằng slot so sánh."""
    safe_facts = [
        f for f in facts
        if not f.get("ocr_temp_suspect")
        and not f.get("source_quarantined")
        and not (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted"))
    ]
    if not safe_facts:
        return []

    constraints = parse_numeric_constraints(query)
    if constraints:
        filtered: list[dict[str, Any]] = []
        constraint_status: dict[str, str] = {}
        for f in safe_facts:
            fid = str(f.get("fact_id") or "")
            st = _evaluate_fact_constraints(f, constraints)
            if st == "mismatch":
                continue
            constraint_status[fid] = st
            filtered.append(f)
        safe_facts = filtered
        if not safe_facts:
            return []
    else:
        constraint_status = {}

    q_tok_set = set(_content_tokens(query))
    wanted_phases = _detect_phase_intents(query)
    focus_keys = set(focus_subj_keys or set())
    if scope_to_focus and focus_keys:
        # V7 fail-closed: TUYỆT ĐỐI không fallback sang facts ngoại lai khi focused entity có 0 facts;
        # giữ các bộ phận cây (BoPhanCay, vd "Quả bưởi") gắn với đúng cây đích.
        focused_surfs = {
            norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))
            for e in top_entities
            if str(e.get("entity_key") or "") in focus_keys and str(e.get("ten") or e.get("ten_chinh") or "").strip()
        }
        focused_facts = [
            f for f in safe_facts
            if str(f.get("subject_key") or "") in focus_keys
            or (
                str(f.get("subject_key") or "").startswith("bophancay:")
                and any(
                    re.search(rf"(?<!\w){re.escape(fs)}(?!\w)", norm_vi_key(str(f.get("subject_name") or "")))
                    for fs in focused_surfs
                    if len(fs) >= 2
                )
            )
        ]
        if not focused_facts:
            return []
        for f in focused_facts:
            sk_bp = str(f.get("subject_key") or "")
            if sk_bp.startswith("bophancay:"):
                focus_keys.add(sk_bp)
        safe_facts = focused_facts

    exact_subj_keys = {
        str(e.get("entity_key") or "")
        for e in top_entities
        if e.get("exact_match")
        and (e.get("label") or (e.get("nhan") or [""])[0]) in {"CayTrong", "GiongCay", "PhanNhomGiong", "BoPhanCay"}
        and e.get("entity_key")
    }
    has_exact_variety = any(k.startswith(("variety:", "giongcay:")) for k in exact_subj_keys)
    exact_crop_slugs = {
        k.split(":", 2)[1]
        for k in exact_subj_keys
        if k.startswith(("crop:", "caytrong:")) and len(k.split(":", 2)) >= 2
    }
    entity_score_by_key = {
        str(e.get("entity_key") or ""): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("entity_key")
    }
    entity_score_by_name = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("ten") or e.get("ten_chinh")
    }
    unit_score_by_id = {
        str(u.get("unit_id") or u.get("chunk_id") or ""): float(u.get("score", 0.0) or 0.0)
        for u in top_units
        if u.get("unit_id") or u.get("chunk_id")
    }
    pest_intent_tokens = {"thuốc", "trị", "phòng", "sâu", "bệnh", "phun", "rầy", "nhện", "nấm", "diệt"}
    avoid_intent_tokens = {"không", "tránh", "cấm", "hạn", "chế"}
    cultivation_intent_tokens = {
        "kỹ", "thuật", "trồng", "canh", "tác", "chăm", "sóc", "bón",
        "tưới", "mật", "độ", "khoảng", "cách", "tỉa", "tán", "gieo", "cấy",
    }
    soil_env_intent_tokens = {
        "đất", "ph", "mặn", "phèn", "hữu", "cơ", "thủy", "cấp",
        "nhiệt", "ẩm", "mưa", "khí", "hậu", "môi", "trường",
    }
    q_norm_sf = norm_vi_key(query or "")
    has_pest_intent = bool(q_tok_set & pest_intent_tokens) or any(
        p in q_norm_sf for p in ("hoạt chất", "vật tư", "bvtv", "bảo vệ thực vật")
    )
    has_avoid_intent = bool(q_tok_set & avoid_intent_tokens)
    has_cultivation_intent = bool(q_tok_set & cultivation_intent_tokens) or bool(wanted_phases)
    has_soil_env_intent = bool(q_tok_set & soil_env_intent_tokens)
    has_quality_intent = any(
        p in q_norm_sf
        for p in (
            "chất lượng", "phẩm chất", "ngon", "thơm", "dẻo", "ngọt",
            "hương vị", "vị cơm", "chất lượng cơm", "chất lượng gạo", "chất lượng quả",
        )
    )
    has_yield_intent = any(
        p in q_norm_sf
        for p in ("năng suất", "sản lượng", "sai quả", "trái nhiều", "ra nhiều", "cho nhiều", "và nhiều", "thu hoạch nhiều")
    )

    def _score_fact(fact: dict[str, Any]) -> tuple[float, str]:
        hay_parts = [
            str(fact.get("subject_name") or ""),
            str(fact.get("trait_name") or ""),
            str(fact.get("summary") or ""),
            str(fact.get("dosage_text") or ""),
            str(fact.get("timing_text") or ""),
            " ".join(fact.get("target_pests") or []),
            " ".join(fact.get("materials") or []),
            " ".join(fact.get("avoid_materials") or []),
            " ".join(fact.get("stage_names") or []),
            " ".join(fact.get("condition_names") or []),
            " ".join(fact.get("location_names") or []),
            " ".join(str(ev.get("quote") or "") for ev in (fact.get("evidence") or []) if isinstance(ev, dict)),
        ]
        f_toks = set(_content_tokens(" ".join(hay_parts)))
        overlap = len(q_tok_set & f_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
        subj_key = str(fact.get("subject_key") or "")
        subj_name_norm = norm_vi_key(str(fact.get("subject_name") or ""))
        subj_sc = entity_score_by_key.get(subj_key, entity_score_by_name.get(subj_name_norm, 0.0)) * 0.25
        best_u = max(
            (unit_score_by_id.get(str(ev.get("unit_id") or ""), 0.0) for ev in (fact.get("evidence") or []) if isinstance(ev, dict)),
            default=0.0,
        ) * 0.3
        type_boost = 0.0
        ftype = fact.get("fact_type")
        if ftype == "HuongDanDacTri":
            subj_toks = set(_content_tokens(str(fact.get("subject_name") or "")))
            generic_pest_words = {"bệnh", "sâu", "hại", "trên", "cây", "rầy", "nấm", "bọ", "nhện"}
            pest_toks = (
                set(_content_tokens(" ".join(fact.get("target_pests") or [])))
                - subj_toks
                - generic_pest_words
            )
            mat_toks = set(_content_tokens(" ".join(fact.get("materials") or [])))
            if q_tok_set & pest_toks:
                type_boost += 1.4
            if q_tok_set & mat_toks:
                type_boost += 1.2
            if has_pest_intent and not wanted_phases:
                type_boost += 0.35
            elif not has_pest_intent and not (q_tok_set & pest_toks) and not (q_tok_set & mat_toks):
                type_boost -= 1.8
        elif ftype == "QuanSatTinhTrang":
            trait_str = str(fact.get("trait_name") or "")
            trait_toks = set(_content_tokens(trait_str))
            subj_toks = set(_content_tokens(str(fact.get("subject_name") or "")))
            trait_ov = len(q_tok_set & trait_toks)
            if trait_ov:
                type_boost += 1.2 * (trait_ov / max(1, len(trait_toks))) + (0.6 if trait_toks <= q_tok_set else 0.0)
            if q_tok_set & subj_toks:
                type_boost += 0.45
            tf_str = str(fact.get("trait_family") or "")
            trait_norm = norm_vi_key(trait_str)
            if has_quality_intent and tf_str == "pham_chat_cam_quan":
                if any(w in trait_norm for w in ("cứng cây", "cứng thân", "chống đổ")):
                    type_boost += 0.4
                else:
                    type_boost += 1.6
            if has_yield_intent and tf_str == "nang_suat":
                type_boost += 1.6
            if has_soil_env_intent or has_cultivation_intent:
                if tf_str in {"dat_ph_do_man", "nhiet_do", "do_am_luong_mua", "mat_do_khoang_cach", "phan_bo_thich_nghi"}:
                    type_boost += 1.3
                elif not trait_ov and tf_str in {"hinh_dang_cau_truc", "mau_sac", "kich_thuoc_hinh_thai"}:
                    type_boost -= 0.6
            elif (has_quality_intent or has_yield_intent) and not trait_ov and tf_str in {"hinh_dang_cau_truc", "mau_sac", "kich_thuoc_hinh_thai"}:
                type_boost -= 0.6
        elif ftype == "BuocCanhTac":
            avoid_list = fact.get("avoid_materials") or []
            avoid_toks = set(_content_tokens(" ".join(avoid_list)))
            if q_tok_set & avoid_toks:
                type_boost += 0.9
            if has_avoid_intent and avoid_list:
                type_boost += 2.2
            if has_cultivation_intent:
                type_boost += 1.1
            phase = str(fact.get("phase") or "").strip()
            if phase and phase in wanted_phases:
                type_boost += 2.4
            elif wanted_phases:
                summ_plain = _plain_vi_tokens(str(fact.get("summary") or ""))
                matched_wp = any(len(summ_plain & _PHASE_KEYWORDS.get(wp, set())) >= 2 for wp in wanted_phases)
                if matched_wp:
                    type_boost += 1.4
                elif phase and phase not in wanted_phases and not has_pest_intent and not has_yield_intent and not has_quality_intent:
                    # Chỉ phạt pha lệch khi câu hỏi tập trung thuần vào pha canh tác
                    type_boost -= 1.4

        if exact_subj_keys:
            if subj_key in exact_subj_keys:
                type_boost += 1.8 if has_exact_variety else 1.2
            elif subj_key in focus_keys:
                type_boost += 1.0 if not has_exact_variety else 0.75
            elif subj_key.startswith(("variety:", "giongcay:")) and any(
                subj_key.startswith((f"variety:{sl}:", f"giongcay:{sl}_"))
                for sl in exact_crop_slugs
            ):
                type_boost += 0.8 if not has_exact_variety else -1.5
            elif has_exact_variety and subj_key:
                type_boost -= 1.8
        elif focus_keys:
            if subj_key in focus_keys:
                type_boost += 2.4
            elif scope_to_focus:
                type_boost -= 2.5

        fid = str(fact.get("fact_id") or "")
        c_status = constraint_status.get(fid, "")
        if c_status == "match":
            type_boost += 2.5
        elif c_status == "other_dim":
            type_boost -= 0.3
        return (round(overlap * 3.0 + subj_sc + best_u + type_boost, 4), fid)

    scored_safe = [(_score_fact(f), f) for f in safe_facts]
    scored_safe.sort(key=lambda item: (-item[0][0], item[0][1]))

    # Giảm nhẹ lặp cùng (subject_key, fact_type, trait_name) từ mục thứ 3 để đa tính trạng cùng lên top
    sig_seen: dict[tuple[str, str, str], int] = {}
    diversified: list[tuple[float, str, dict[str, Any]]] = []
    for (sc, fid), f in scored_safe:
        ftype_str = str(f.get("fact_type") or "")
        tname = norm_vi_key(str(f.get("trait_name") or "")) if ftype_str == "QuanSatTinhTrang" else ""
        dsig = (str(f.get("subject_key") or ""), ftype_str, tname)
        occ = sig_seen.get(dsig, 0)
        sig_seen[dsig] = occ + 1
        adj_sc = sc - (0.8 * (occ - 1) if (ftype_str == "QuanSatTinhTrang" and occ >= 2) else 0.0)
        diversified.append((round(adj_sc, 4), fid, f))
    diversified.sort(key=lambda item: (-item[0], item[1]))
    ranked_facts = [item[2] for item in diversified]

    # Cân bằng slot khi câu hỏi so sánh >= 2 thực thể cây/giống hoặc câu hỏi họ/nhiều cây focus
    distinct_subjects = _distinct_matched_crop_subjects(query, top_entities)
    if (len(distinct_subjects) >= 2 or (focus_keys and scope_to_focus)) and len(ranked_facts) > 1:
        ds_keys = {str(e.get("entity_key") or "") for e in distinct_subjects if e.get("entity_key")} | (
            focus_keys if scope_to_focus else set()
        )
        buckets: dict[str, list[dict[str, Any]]] = {}
        bucket_order: list[str] = []
        for f in ranked_facts:
            bkey = str(f.get("subject_key") or norm_vi_key(str(f.get("subject_name") or "")) or f.get("fact_id") or "")
            if bkey not in buckets:
                buckets[bkey] = []
                bucket_order.append(bkey)
            buckets[bkey].append(f)
        if ds_keys:
            bucket_order.sort(key=lambda bk: (0 if bk in ds_keys else 1))
        if len(bucket_order) >= 2:
            balanced: list[dict[str, Any]] = []
            idx_pos = 0
            while len(balanced) < top_k_facts:
                added_any = False
                for bkey in bucket_order:
                    b_items = buckets[bkey]
                    if idx_pos < len(b_items):
                        balanced.append(b_items[idx_pos])
                        added_any = True
                        if len(balanced) >= top_k_facts:
                            break
                if not added_any:
                    break
                idx_pos += 1
            return balanced[:top_k_facts]

    return ranked_facts[:top_k_facts]


def score_and_sort_relationships(
    query: str,
    rels: list[dict[str, Any]],
    top_entities: list[dict[str, Any]],
    *,
    top_k_rels: int | None = None,
    parent_crops_by_variety: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Chấm điểm, ưu tiên cạnh cầu nối 2-anchor, đa dạng hóa nhóm cây và xếp hạng quan hệ nhị phân."""
    q_norm = norm_vi_key(query)
    q_tok_set = set(_content_tokens(query))
    has_origin_intent = any(k in q_norm for k in ("xuất xứ", "nguồn gốc", "từ đâu", "ở đâu"))
    has_same_origin_intent = ("cùng xuất xứ" in q_norm or "cùng nguồn gốc" in q_norm)

    generic_labels = {"TinhTrang", "CongDungSanPham", "BoPhanCay", "GiaiDoanSinhTruong", "DieuKienMoiTruong"}
    generic_pest_names = {"sâu bệnh", "sâu", "bệnh"}
    parent_map = parent_crops_by_variety or {}

    exact_subj_keys = {
        str(e.get("entity_key") or "")
        for e in top_entities
        if e.get("exact_match")
        and (e.get("label") or (e.get("nhan") or [""])[0]) in {"CayTrong", "GiongCay", "PhanNhomGiong", "BoPhanCay"}
        and e.get("entity_key")
    }
    anchor_all_keys: set[str] = set()
    specific_concept_keys: set[str] = set()
    for e in top_entities:
        ek = str(e.get("entity_key") or "")
        if not ek or ek == "taxon:plantae":
            continue
        elabel = str(e.get("label") or (e.get("nhan") or [""])[0])
        if elabel in generic_labels:
            continue
        if bool(e.get("exact_match")) or float(e.get("match_score", 0.0) or 0.0) >= 0.75:
            anchor_all_keys.add(ek)
            if elabel in {"DiaDanh", "SauBenh", "TacGiaDonVi", "PhanLoaiSinhHoc"} and norm_vi_key(str(e.get("ten") or "")) not in generic_pest_names:
                specific_concept_keys.add(ek)

    anchor_crop_children: set[str] = set()
    for r in rels:
        if r.get("rel_type") == "BAO_GOM" and str(r.get("src_key") or "") in anchor_all_keys:
            dk_c = str(r.get("dst_key") or "")
            if dk_c.startswith(("variety:", "giongcay:")):
                anchor_crop_children.add(dk_c)
    for vk, pcks in parent_map.items():
        if any(p in anchor_all_keys for p in pcks):
            anchor_crop_children.add(vk)
    bridge_nodes = anchor_all_keys | anchor_crop_children

    entity_score_by_key = {
        str(e.get("entity_key") or ""): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("entity_key")
    }
    entity_score_by_name = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("ten") or e.get("ten_chinh")
    }

    non_self_rels = [r for r in rels if str(r.get("src_key") or "") != str(r.get("dst_key") or "")]

    def _score_rel(rel: dict[str, Any]) -> tuple[float, int, str, str]:
        r_toks = set(_content_tokens(f"{rel.get('src_name', '')} {rel.get('dst_name', '')} {rel.get('rel_type', '').replace('_', ' ')}"))
        ov = len(q_tok_set & r_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        anc = max(
            entity_score_by_key.get(sk, entity_score_by_name.get(norm_vi_key(str(rel.get("src_name") or "")), 0.0)),
            entity_score_by_key.get(dk, entity_score_by_name.get(norm_vi_key(str(rel.get("dst_name") or "")), 0.0)),
        )
        rtype = str(rel.get("rel_type") or "")
        intent_boost = float(rel.get("_hop_boost", 0.0) or 0.0)
        if sk in bridge_nodes and dk in bridge_nodes and sk != dk and rtype in _HIGH_PRIORITY_REL_TYPES:
            intent_boost += 3.6
        elif specific_concept_keys and (sk in specific_concept_keys or dk in specific_concept_keys) and rtype in (_HIGH_PRIORITY_REL_TYPES | {"THUOC_PHAN_LOAI"}):
            intent_boost += 1.6
        if has_origin_intent and rtype in {"CO_XUAT_XU_TU", "CO_NGUON_GOC_TU", "THICH_NGHI_TAI"}:
            intent_boost += 3.2 if sk in exact_subj_keys else (1.5 if not has_same_origin_intent else 1.2)
            if rtype == "CO_XUAT_XU_TU":
                intent_boost += 0.8
        if has_same_origin_intent and rtype == "BI_HAI_BOI" and float(rel.get("_hop_boost", 0.0) or 0.0) <= 0:
            intent_boost -= 1.2
        if sk in exact_subj_keys or dk in exact_subj_keys:
            intent_boost += 1.2
        prio = 2 if rtype in _HIGH_PRIORITY_REL_TYPES else (1 if rtype in _SEMANTIC_REL_TYPES else 0)
        return (-round(ov * 4.0 + 0.1 * anc + 0.5 * prio + intent_boost, 4), -prio, rtype, dk)

    ordered = sorted(non_self_rels, key=_score_rel)
    if top_k_rels is None or top_k_rels <= 0 or len(ordered) <= top_k_rels:
        return [{k: v for k, v in r.items() if k != "_hop_boost"} for r in ordered]

    # Đa dạng hóa nhẹ khi có nhiều cạnh cùng loại/cùng nhóm cây cha so với top_k_rels
    def _div_bucket(rel: dict[str, Any]) -> tuple[str, str]:
        sk = str(rel.get("src_key") or "")
        rt = str(rel.get("rel_type") or "")
        if rt == "BAO_GOM" and sk.startswith("taxon:"):
            return ("TAX_BAO_GOM", sk)
        if rt in {"BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM", "THICH_NGHI_TAI", "PHAT_SINH_TAI", "DUOC_CHON_TAO_BOI", "THUOC_PHAN_LOAI"} and sk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
            pck = parent_map[sk][0] if (sk.startswith(("variety:", "giongcay:")) and parent_map.get(sk)) else sk
            return (rt, pck)
        return (rt, sk)

    distinct_buckets = {_div_bucket(r) for r in ordered}
    if len(distinct_buckets) >= 4:
        selected_idxs: list[int] = []
        used_idxs: set[int] = set()
        bucket_counts: dict[tuple[str, str], int] = {}
        tax_bao_gom_count = 0
        max_tax_bao_gom = max(8, top_k_rels // 2)
        for idx_r, r in enumerate(ordered):
            sk_r = str(r.get("src_key") or "")
            dk_r = str(r.get("dst_key") or "")
            rt_r = str(r.get("rel_type") or "")
            is_query_bridge = (
                (sk_r in bridge_nodes and dk_r in bridge_nodes and sk_r != dk_r and rt_r in _HIGH_PRIORITY_REL_TYPES)
                or (
                    specific_concept_keys
                    and (sk_r in specific_concept_keys or dk_r in specific_concept_keys)
                    and rt_r in (_HIGH_PRIORITY_REL_TYPES | {"THUOC_PHAN_LOAI"})
                )
            )
            b = _div_bucket(r)
            if b[0] == "TAX_BAO_GOM":
                if tax_bao_gom_count >= max_tax_bao_gom:
                    continue
                tax_bao_gom_count += 1
            elif not is_query_bridge and bucket_counts.get(b, 0) >= 2:
                continue
            bucket_counts[b] = bucket_counts.get(b, 0) + 1
            selected_idxs.append(idx_r)
            used_idxs.add(idx_r)
            if len(selected_idxs) >= top_k_rels:
                break
        if len(selected_idxs) < top_k_rels:
            for idx_r in range(len(ordered)):
                if idx_r not in used_idxs:
                    selected_idxs.append(idx_r)
                    if len(selected_idxs) >= top_k_rels:
                        break
        ordered = [ordered[i] for i in selected_idxs]

    return [{k: v for k, v in r.items() if k != "_hop_boost"} for r in ordered[:top_k_rels]]


class LocalGraphRAGIndex:
    """Bộ đọc & truy xuất GraphRAG cục bộ (Local Vector + Graph Expansion + Global Communities)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        manifest_path = index_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Chưa có GraphRAG Index tại {index_dir}. Hãy chạy `wikicrop-kg index` trước.")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_text_units = _read_jsonl(index_dir / "text_units.jsonl")
        self.entities = _read_jsonl(index_dir / "entities.jsonl")
        self.facts = _read_jsonl(index_dir / "facts.jsonl")
        self.relationships = _read_jsonl(index_dir / "relationships.jsonl")
        self.communities = _read_jsonl(index_dir / "communities.jsonl")

        npz = np.load(index_dir / "embeddings.npz", allow_pickle=False)
        raw_unit_embs = _normalize_matrix(npz["unit_embeddings"].astype(np.float32))
        self.community_embeddings = _normalize_matrix(npz["community_embeddings"].astype(np.float32))

        _excluded_ptypes = {"main_page", "list", "variety_list"}
        keep_unit_idxs: list[int] = []
        filtered_units: list[dict[str, Any]] = []
        for idx_u, u in enumerate(raw_text_units):
            u_pt = str(u.get("page_type") or "").strip().lower()
            u_tn = norm_vi_key(str(u.get("page_title") or ""))
            is_bad = (
                u_pt in _excluded_ptypes
                or u_tn in {"main page", "trang chinh"}
                or bool(u.get("source_quarantined"))
                or bool(u.get("is_reference_section"))
                or str(u.get("chunk_kind") or "") == "reference_section"
                or bool(u.get("exclude_from_retrieval"))
            )
            if is_bad:
                continue
            keep_unit_idxs.append(idx_u)
            filtered_units.append(u)
        self.text_units = filtered_units
        if len(keep_unit_idxs) == len(raw_text_units) or raw_unit_embs.shape[0] != len(raw_text_units):
            self.unit_embeddings = raw_unit_embs
        elif keep_unit_idxs:
            self.unit_embeddings = raw_unit_embs[keep_unit_idxs]
        else:
            self.unit_embeddings = np.zeros((0, raw_unit_embs.shape[1] if raw_unit_embs.ndim == 2 else 0), dtype=np.float32)

        self.facts_by_subject: dict[str, list[dict[str, Any]]] = {}
        self.facts_by_concept: dict[str, list[dict[str, Any]]] = {}
        self.facts_by_unit: dict[str, list[dict[str, Any]]] = {}
        for f in self.facts:
            if f.get("subject_key"):
                self.facts_by_subject.setdefault(f["subject_key"], []).append(f)
            for ckey in f.get("concept_keys") or []:
                if ckey:
                    self.facts_by_concept.setdefault(ckey, []).append(f)
            for ev in f.get("evidence", []):
                if ev.get("unit_id"):
                    self.facts_by_unit.setdefault(ev["unit_id"], []).append(f)

        self._entity_by_key: dict[str, dict[str, Any]] = {
            str(e.get("entity_key") or ""): e for e in self.entities if e.get("entity_key")
        }

        # Hydrate page_title cho text_units khi tệp index chưa kèm sẵn (vd graphrag_index_v60)
        page_titles_by_id: dict[int, str] = {}
        stage1_pages_candidates = (
            index_dir.parent / "stage1_v60" / "pages.jsonl",
            index_dir.parent / "stage1" / "pages.jsonl",
        )
        for sp_path in stage1_pages_candidates:
            if sp_path.is_file():
                try:
                    for row in _read_jsonl(sp_path):
                        pid_r = row.get("page_id")
                        ttl_r = str(row.get("title") or "").strip()
                        if pid_r is not None and ttl_r:
                            page_titles_by_id[int(pid_r)] = ttl_r
                except (OSError, ValueError, TypeError):
                    pass
                if page_titles_by_id:
                    break
        if not page_titles_by_id:
            for e in self.entities:
                pid_e = e.get("dedicated_page_id")
                ten_e = str(e.get("ten") or "").strip()
                if pid_e is not None and ten_e:
                    page_titles_by_id.setdefault(int(pid_e), ten_e)
        if page_titles_by_id:
            for u in self.text_units:
                if not str(u.get("page_title") or "").strip() and u.get("page_id") is not None:
                    try:
                        resolved_title = page_titles_by_id.get(int(u["page_id"]), "")
                        if resolved_title:
                            u["page_title"] = resolved_title
                    except (TypeError, ValueError):
                        pass

        self.rels_by_key: dict[str, list[dict[str, Any]]] = {}
        self._origin_by_subject: dict[str, list[dict[str, Any]]] = {}
        self._origin_links_by_loc: dict[str, list[dict[str, Any]]] = {}
        self._pests_by_subject: dict[str, set[str]] = {}
        self._parent_crops_by_variety: dict[str, list[str]] = {}
        for r in self.relationships:
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            src_ent = self._entity_by_key.get(sk)
            dst_ent = self._entity_by_key.get(dk)
            if not str(r.get("src_name") or "").strip():
                r["src_name"] = str((src_ent or {}).get("ten") or sk).strip()
            if not str(r.get("dst_name") or "").strip():
                r["dst_name"] = str((dst_ent or {}).get("ten") or dk).strip()
            if not r.get("src_labels"):
                sl = str(r.get("src_label") or (src_ent or {}).get("sub_label") or (src_ent or {}).get("label") or "").strip()
                r["src_labels"] = [sl] if sl else []
            if not r.get("dst_labels"):
                dl = str(r.get("dst_label") or (dst_ent or {}).get("sub_label") or (dst_ent or {}).get("label") or "").strip()
                r["dst_labels"] = [dl] if dl else []
            self.rels_by_key.setdefault(sk, []).append(r)
            self.rels_by_key.setdefault(dk, []).append(r)
            rt = r.get("rel_type")
            if rt in {"CO_XUAT_XU_TU", "CO_NGUON_GOC_TU", "THICH_NGHI_TAI", "PHAT_SINH_TAI"}:
                self._origin_by_subject.setdefault(sk, []).append(r)
                if rt in {"CO_XUAT_XU_TU", "THICH_NGHI_TAI", "PHAT_SINH_TAI"}:
                    self._origin_links_by_loc.setdefault(dk, []).append(r)
            elif rt == "BI_HAI_BOI" and (r.get("dst_label") == "SauBenh" or dk.startswith("saubenh:")):
                pn = norm_vi_key(str(r.get("dst_name") or ""))
                if pn:
                    self._pests_by_subject.setdefault(sk, set()).add(pn)
                    if pn.startswith("bệnh "):
                        self._pests_by_subject[sk].add(pn[5:])
            elif rt == "BAO_GOM" and sk.startswith(("crop:", "caytrong:")) and dk.startswith(("variety:", "giongcay:")):
                self._parent_crops_by_variety.setdefault(dk, []).append(sk)

        for f in self.facts:
            if f.get("fact_type") == "HuongDanDacTri" and not f.get("generic_untargeted"):
                sk = str(f.get("subject_key") or "")
                if not sk:
                    continue
                for p in f.get("target_pests") or []:
                    pn = norm_vi_key(str(p))
                    if pn:
                        self._pests_by_subject.setdefault(sk, set()).add(pn)
                        if pn.startswith("bệnh "):
                            self._pests_by_subject[sk].add(pn[5:])

        # Tiền xử lý chỉ mục từ khóa cho thực thể và đoạn văn (tăng tốc search_local ở 15k+ thực thể)
        self._entity_names_info: list[list[tuple[str, set[str], str, str]]] = []
        self._token_to_entity_idxs: dict[str, set[int]] = {}
        for idx, ent in enumerate(self.entities):
            name_entries: list[tuple[str, set[str], str, str]] = []
            for nm in [ent.get("ten", ""), *ent.get("cach_goi", [])]:
                nm_raw = str(nm or "").strip()
                nm_norm = norm_vi_key(nm_raw)
                if not nm_norm:
                    continue
                nm_compact = _norm_surface_compact(nm_raw)
                nm_toks = set(_content_tokens(nm_raw))
                if not nm_toks:
                    nm_toks = {t for t in re.findall(r"\w+", nm_norm) if t not in _VI_STOPWORDS}
                name_entries.append((nm_norm, nm_toks, nm_raw, nm_compact))
                for t in nm_toks:
                    self._token_to_entity_idxs.setdefault(t, set()).add(idx)
            self._entity_names_info.append(name_entries)

        self._unit_tokens: list[set[str]] = [set(_content_tokens(u.get("clean_text", ""))) for u in self.text_units]
        self._unit_title_norms: list[str] = [norm_vi_key(u.get("page_title", "")) for u in self.text_units]
        self._unit_idxs_by_title_norm: dict[str, list[int]] = {}
        for idx_u, tnorm in enumerate(self._unit_title_norms):
            if tnorm:
                self._unit_idxs_by_title_norm.setdefault(tnorm, []).append(idx_u)

    def _cosine_top_k(self, mat: np.ndarray, query_vec: list[float], top_k: int) -> list[tuple[int, float]]:
        if mat.shape[0] == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.shape[0] != mat.shape[1]:
            raise ValueError(f"Query vector dim {q.shape[0]} != index dim {mat.shape[1]}")
        qnorm = float(np.linalg.norm(q))
        if qnorm > 0:
            q = q / qnorm
        scores = mat @ q
        k = min(top_k, mat.shape[0])
        idxs = np.argsort(-scores)[:k]
        return [(int(i), round(float(scores[i]), 4)) for i in idxs]

    def search_local(
        self,
        query: str,
        query_vec: list[float],
        *,
        top_k_units: int = 8,
        top_k_entities: int = 8,
    ) -> dict[str, Any]:
        """Truy xuất Local GraphRAG: khớp thực thể giữ dấu + cosine đoạn văn + bung 1-hop dữ kiện & quan hệ."""
        q_norm = norm_vi_key(query)
        q_compact = _norm_surface_compact(query)
        q_norm_single = _VI_COMPOUND_MASK_RE.sub(" ", q_norm)
        q_tokens = _content_tokens(query)
        q_tok_set = set(q_tokens)
        q_single_tok_set = set(_content_tokens(q_norm_single))
        q_lookup_toks = q_tok_set | {t for t in re.findall(r"\w+", q_norm) if t not in _VI_STOPWORDS}
        backend_lower = str(self.manifest.get("embedding_backend", "")).lower()
        is_transformers = backend_lower.startswith("transformers")

        # 1) Rank candidate entities via inverted token index (O(|matched|) instead of O(|entities|))
        candidate_idxs: set[int] = set()
        for tok in q_lookup_toks:
            candidate_idxs.update(self._token_to_entity_idxs.get(tok, ()))
        mid_cap_words = {
            norm_vi_key(m.group(0))
            for m in re.finditer(r"(?<=\s)[A-ZĐÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ][^\W\d_]+", query or "")
        }
        scored_entities: list[tuple[float, bool, int, dict[str, Any], str]] = []
        for ent_idx in candidate_idxs:
            ent = self.entities[ent_idx]
            elabel = str(ent.get("label") or "")
            canon_norm = norm_vi_key(str(ent.get("ten") or ""))
            best = 0.0
            exact_matched = False
            best_overlap = 0
            matched_surface = ""
            for nm_norm, nm_toks, nm_raw, nm_compact in self._entity_names_info[ent_idx]:
                is_single_word = len(nm_norm.split()) == 1
                if _CASE_SENSITIVE_ABBREV_RE.fullmatch(nm_raw) and not re.search(
                    rf"(?<![A-Za-z0-9_]){re.escape(nm_raw)}(?![A-Za-z0-9_])",
                    query or "",
                ):
                    continue
                if is_single_word:
                    if (
                        elabel in {"GiongCay", "CayTrong", "PhanNhomGiong"}
                        and nm_norm != canon_norm
                        and nm_norm in GENERIC_SINGLE_WORD_ALIAS_NOISE
                    ):
                        continue
                    if elabel in _GENERIC_1WORD_LABELS and nm_norm in mid_cap_words and nm_raw[:1].islower():
                        continue
                    if re.search(rf"(?<!\w){re.escape(nm_norm)}(?!\w)", q_norm_single):
                        bonus = 3.2
                        if bonus > best:
                            best = bonus
                            exact_matched = True
                            best_overlap = max(best_overlap, max(1, len(nm_toks)))
                            matched_surface = nm_norm
                    elif q_single_tok_set and nm_toks:
                        ov = len(q_single_tok_set & nm_toks)
                        if ov:
                            cov_e = ov / max(1, len(nm_toks))
                            cov_q = ov / max(1, len(q_single_tok_set))
                            f1 = 2.0 * cov_e * cov_q / (cov_e + cov_q)
                            if f1 > best:
                                best = f1
                                best_overlap = max(best_overlap, ov)
                else:
                    if re.search(rf"(?<!\w){re.escape(nm_norm)}(?!\w)", q_norm) or (
                        q_compact != q_norm and re.search(rf"(?<!\w){re.escape(nm_compact)}(?!\w)", q_compact)
                    ):
                        bonus = 3.0 + min(1.5, 0.2 * len(nm_norm.split()))
                        if bonus > best:
                            best = bonus
                            exact_matched = True
                            best_overlap = max(best_overlap, max(1, len(nm_toks)))
                            matched_surface = nm_norm
                    elif q_tok_set and nm_toks:
                        ov_set = q_tok_set & nm_toks
                        ov = len(ov_set)
                        if ov:
                            if ov == 1 and len(nm_toks) >= 2:
                                only_tok = next(iter(ov_set))
                                is_code_tok = any(ch.isdigit() for ch in only_tok)
                                if not is_code_tok and (
                                    elabel in {"GiongCay", "PhanNhomGiong", "SanPhamVatTu", "TacGiaDonVi", "DiaDanh"}
                                    or only_tok in GENERIC_SINGLE_WORD_ALIAS_NOISE
                                    or only_tok in {
                                        "canh", "xen", "luân", "thường", "tổng", "hợp", "gieo",
                                        "trồng", "vụ", "mùa", "xuân", "hạ", "hè", "thu", "đông",
                                        "nhóm", "phân", "đất", "nước", "cỏ", "dại", "gốc", "ghép",
                                    }
                                ):
                                    continue
                            cov_e = ov / max(1, len(nm_toks))
                            cov_q = ov / max(1, len(q_tok_set))
                            f1 = 2.0 * cov_e * cov_q / (cov_e + cov_q)
                            if f1 > best:
                                best = f1
                                best_overlap = max(best_overlap, ov)
            if best > 0:
                if best >= 0.5 and elabel in {"CayTrong", "GiongCay"}:
                    best *= 1.08
                scored_entities.append((round(best, 4), exact_matched, best_overlap, ent, matched_surface))

        # Chống nhiễu thực thể con nằm trọn bên trong thực thể dài hơn đã exact-match
        longer_exact_surfaces = sorted(
            {
                surf
                for _sc, ex, _ov, ent, surf in scored_entities
                if ex and surf and (len(surf.split()) >= 2 or ent.get("label") in {"CayTrong", "GiongCay", "SauBenh", "SanPhamVatTu"})
            },
            key=lambda s: (-len(s), s),
        )
        if longer_exact_surfaces:
            covered_tokens_by_exact: set[str] = set()
            for ls in longer_exact_surfaces:
                covered_tokens_by_exact.update(_content_tokens(ls))
            suppressed: list[tuple[float, bool, int, dict[str, Any], str]] = []
            for sc, ex, ov, ent, surf in scored_entities:
                if ex and surf:
                    covering = [ls for ls in longer_exact_surfaces if len(ls) > len(surf) and re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", ls)]
                    if covering:
                        residual = q_norm_single if len(surf.split()) == 1 else q_norm
                        for ls in covering:
                            residual = re.sub(rf"(?<!\w){re.escape(ls)}(?!\w)", " ", residual)
                        if not re.search(rf"(?<!\w){re.escape(surf)}(?!\w)", residual):
                            if ent.get("label") not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                                continue
                            sc = round(sc * 0.2, 4)
                            ex = False
                elif not ex and ov == 1:
                    # Loại bỏ ứng viên khớp một phần (1 token) khi toàn bộ token trùng khớp đã nằm trọn trong thực thể exact-match dài hơn
                    cand_ov_toks: set[str] = set()
                    for _nm_n, nm_toks, _nm_r, _nm_c in self._entity_names_info[self._entity_idx_by_key[ent["entity_key"]]] if hasattr(self, "_entity_idx_by_key") else ():
                        cand_ov_toks.update(q_tok_set & nm_toks)
                    if not cand_ov_toks:
                        for nm_s in [str(ent.get("ten") or ""), *(str(a) for a in (ent.get("cach_goi") or []))]:
                            cand_ov_toks.update(q_tok_set & set(_content_tokens(nm_s)))
                    if cand_ov_toks and cand_ov_toks <= covered_tokens_by_exact:
                        # Giữ lại giống cây con nếu khớp tên cây trồng exact (vd Lúa OM5451 khi hỏi "các giống lúa")
                        exact_crop_toks = {
                            t
                            for _sc2, ex2, _ov2, ent2, surf2 in scored_entities
                            if ex2 and ent2.get("label") == "CayTrong" and surf2
                            for t in _content_tokens(surf2)
                        }
                        if not (ent.get("label") in {"GiongCay", "PhanNhomGiong"} and (cand_ov_toks & exact_crop_toks)):
                            sc = round(sc * 0.15, 4)
                suppressed.append((sc, ex, ov, ent, surf))
            scored_entities = suppressed

        scored_entities.sort(key=lambda x: (-x[0], x[3].get("entity_key", "")))
        top_entities = [
            {**ent, "match_score": sc, "exact_match": ex, "overlap_tokens": ov}
            for sc, ex, ov, ent, _surf in scored_entities[:top_k_entities]
        ]

        # 2) Graph expansion 1-hop + 2/3-hop có chọn lọc (vật tư, phân loại họ, thuốc->bón phân, cùng xuất xứ)
        anchor_keys = {e["entity_key"] for e in top_entities}
        expanded_anchor_keys = set(anchor_keys)
        seen_rel_idx: dict[tuple[str, str, str], int] = {}
        expanded_rels: list[dict[str, Any]] = []

        def _add_rel(r: dict[str, Any], *, hop_boost: float = 0.0) -> None:
            sig = (r["src_key"], r["rel_type"], r["dst_key"])
            if sig not in seen_rel_idx:
                seen_rel_idx[sig] = len(expanded_rels)
                expanded_rels.append({**r, "_hop_boost": hop_boost} if hop_boost else r)
            elif hop_boost > float(expanded_rels[seen_rel_idx[sig]].get("_hop_boost", 0.0) or 0.0):
                idx_existing = seen_rel_idx[sig]
                expanded_rels[idx_existing] = {**expanded_rels[idx_existing], "_hop_boost": hop_boost}

        for ak in anchor_keys:
            for r in self.rels_by_key.get(ak, []):
                _add_rel(r)

        has_explicit_crop_anchor = any(
            e.get("exact_match") and e.get("label") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
            for e in top_entities
        )
        focus_subj_keys: set[str] = set()
        scope_to_focus = False

        has_concept_bridge_anchor = any(
            e.get("label") in {"DiaDanh", "SauBenh", "TacGiaDonVi"}
            and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            for e in top_entities
        )
        has_crop_to_variety_intent = bool(
            parse_numeric_constraints(query)
            or (q_tok_set & {"không", "tránh", "cấm", "hạn", "chế", "giống", "liệt", "kê"})
            or (has_explicit_crop_anchor and has_concept_bridge_anchor)
        )
        if has_crop_to_variety_intent:
            wants_pedigree_q = any(
                k in q_norm for k in ("nguồn gốc", "xuất xứ", "lai tạo", "phả hệ", "cùng nguồn gốc", "cùng xuất xứ")
            )
            if not wants_pedigree_q and any(e.get("exact_match") and e.get("label") == "CayTrong" for e in top_entities):
                exact_var_keys_local = {
                    str(e.get("entity_key") or "")
                    for e in top_entities
                    if e.get("exact_match") and e.get("label") == "GiongCay"
                }
                expanded_rels = [
                    r for r in expanded_rels
                    if not (
                        r.get("rel_type") == "CO_NGUON_GOC_TU"
                        and str(r.get("src_key") or "").startswith(("variety:", "giongcay:"))
                        and str(r.get("src_key") or "") not in exact_var_keys_local
                    )
                ]
                seen_rel_idx = {
                    (r["src_key"], r["rel_type"], r["dst_key"]): i
                    for i, r in enumerate(expanded_rels)
                }
            variety_rel_types = {"BI_HAI_BOI", "KHANG", "CHONG_CHIU", "NHIEM", "THICH_NGHI_TAI", "PHAT_SINH_TAI", "DUOC_CHON_TAO_BOI", "CO_XUAT_XU_TU"}
            pure_list_boost = 1.4 if (
                (q_tok_set & {"liệt", "kê"} or "những giống" in q_norm or "các giống" in q_norm)
                and not (q_tok_set & {"sâu", "bệnh", "gây", "hại", "kháng", "thuốc"})
            ) else 0.0
            for ak in list(anchor_keys):
                if not ak.startswith(("crop:", "caytrong:")):
                    continue
                added_vars = 0
                for r in self.rels_by_key.get(ak, []):
                    if r.get("rel_type") == "BAO_GOM" and r.get("src_key") == ak:
                        dk = str(r.get("dst_key") or "")
                        if dk.startswith(("variety:", "giongcay:")):
                            expanded_anchor_keys.add(dk)
                            _add_rel(r, hop_boost=pure_list_boost)
                            if (q_tok_set & {"giống", "liệt", "kê"} or has_concept_bridge_anchor) and added_vars < 25:
                                for vr in self.rels_by_key.get(dk, []):
                                    if vr.get("rel_type") in variety_rel_types:
                                        _add_rel(vr, hop_boost=1.2)
                                added_vars += 1

        extra_2hop: list[str] = []
        extra_drug_unit_ids: set[str] = set()

        # Bung các giống liên kết với TacGiaDonVi khi câu hỏi nêu đơn vị chọn tạo cụ thể
        for e in top_entities:
            ek_tg = str(e.get("entity_key") or "")
            if e.get("label") == "TacGiaDonVi" and ek_tg and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75):
                for r in self.rels_by_key.get(ek_tg, []):
                    if r.get("rel_type") == "DUOC_CHON_TAO_BOI" and r.get("dst_key") == ek_tg:
                        sk_v = str(r.get("src_key") or "")
                        if sk_v.startswith(("variety:", "crop:", "giongcay:", "caytrong:")):
                            _add_rel(r, hop_boost=3.2)
                            if sk_v not in expanded_anchor_keys:
                                extra_2hop.append(sk_v)

        for ak in list(anchor_keys):
            if ak.startswith(("variety:", "giongcay:")):
                for pck in self._parent_crops_by_variety.get(ak, []):
                    expanded_anchor_keys.add(pck)
                    focus_subj_keys.add(pck)

        sub_replace_intent = bool(q_tok_set & {"thay", "thế", "tương", "đương", "hoạt", "chất", "dưỡng", "cùng"})
        sub_intent = sub_replace_intent or bool(q_tok_set & {"thuốc", "phân", "bón", "sử", "dụng"})
        has_material_anchor = any(
            e.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"} and norm_vi_key(e.get("ten", "")) != "phân"
            for e in top_entities
        )
        tax_flags = has_taxonomy_query_intent(query)
        tax_intent = tax_flags["is_tax"]
        has_tax_anchor = any(e.get("label") == "PhanLoaiSinhHoc" and e.get("entity_key") != "taxon:plantae" for e in top_entities)
        if has_material_anchor or sub_intent:
            specific_mat_keys = [
                e["entity_key"]
                for e in top_entities
                if e.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"}
                and norm_vi_key(e.get("ten", "")) not in {"phân", "thuốc"}
                and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            ]
            for ak in anchor_keys:
                for r in self.rels_by_key.get(ak, []):
                    if r.get("rel_type") not in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                        continue
                    mid = r["dst_key"] if r["src_key"] == ak else r["src_key"]
                    if mid and sub_replace_intent and mid not in expanded_anchor_keys:
                        extra_2hop.append(mid)
                    for r2 in self.rels_by_key.get(mid, []):
                        if r2.get("rel_type") not in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                            continue
                        _add_rel(r2)
                        hop2 = r2["dst_key"] if r2["src_key"] == mid else r2["src_key"]
                        if hop2 and sub_replace_intent and hop2 not in expanded_anchor_keys:
                            extra_2hop.append(hop2)
            if specific_mat_keys and not has_explicit_crop_anchor:
                drug_crop_keys: set[str] = set()
                for mk in specific_mat_keys:
                    for f in self.facts_by_concept.get(mk, []):
                        if f.get("fact_type") == "HuongDanDacTri":
                            sk = str(f.get("subject_key") or "")
                            if sk:
                                drug_crop_keys.add(sk)
                                for pck in self._parent_crops_by_variety.get(sk, []):
                                    drug_crop_keys.add(pck)
                            for ev in f.get("evidence") or []:
                                if isinstance(ev, dict) and ev.get("unit_id"):
                                    extra_drug_unit_ids.add(str(ev["unit_id"]))
                if drug_crop_keys:
                    focus_subj_keys.update(drug_crop_keys)
                    scope_to_focus = True
                    for dck in sorted(drug_crop_keys):
                        expanded_anchor_keys.add(dck)
                        for r in self.rels_by_key.get(dck, []):
                            if r.get("rel_type") in {"BAO_GOM", "BI_HAI_BOI"}:
                                _add_rel(r, hop_boost=2.0)

        if has_tax_anchor or tax_intent:
            tax_crop_keys: set[str] = set()
            for ak in anchor_keys:
                if ak == "taxon:plantae" or not ak.startswith("taxon:"):
                    continue
                visited_taxa: set[str] = {ak}
                queue: list[tuple[str, int]] = [(ak, 0)]
                while queue:
                    cur, depth = queue.pop(0)
                    for r in self.rels_by_key.get(cur, []):
                        rt = r.get("rel_type")
                        if rt == "BAO_GOM" and r.get("src_key") == cur:
                            dk = str(r.get("dst_key") or "")
                            if dk.startswith("taxon:") and dk != "taxon:plantae" and depth < 3:
                                _add_rel(r, hop_boost=round(4.2 - 0.3 * depth, 2))
                                if dk not in visited_taxa and len(visited_taxa) < 60:
                                    visited_taxa.add(dk)
                                    queue.append((dk, depth + 1))
                                    if dk not in expanded_anchor_keys:
                                        extra_2hop.append(dk)
                        elif rt == "THUOC_PHAN_LOAI" and r.get("dst_key") == cur:
                            sk = str(r.get("src_key") or "")
                            if sk.startswith(("crop:", "variety:", "caytrong:", "giongcay:")):
                                tax_crop_keys.add(sk)
                                for pck in self._parent_crops_by_variety.get(sk, []):
                                    tax_crop_keys.add(pck)
                                _add_rel(r, hop_boost=round(4.6 - 0.3 * depth, 2))
                                if sk not in expanded_anchor_keys:
                                    extra_2hop.append(sk)
            if tax_crop_keys and not has_explicit_crop_anchor:
                focus_subj_keys.update(tax_crop_keys)
                scope_to_focus = True
                for tck in sorted(tax_crop_keys)[:20]:
                    expanded_anchor_keys.add(tck)

        ask_higher_rank = (
            tax_flags["ask_ho"]
            or tax_flags["ask_chi"]
            or tax_flags["ask_bo"]
            or tax_flags["ask_phan_loai"]
        )
        if (tax_intent or tax_flags["ask_nhom"]) and has_explicit_crop_anchor:
            up_roots: list[str] = []
            seen_up: set[str] = set()
            for e in top_entities:
                ek = str(e.get("entity_key") or "")
                if (
                    e.get("label") in {"CayTrong", "GiongCay"}
                    and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
                    and ek not in seen_up
                ):
                    seen_up.add(ek)
                    up_roots.append(ek)
                    if ek.startswith(("variety:", "giongcay:")):
                        for pck in self._parent_crops_by_variety.get(ek, []):
                            if pck not in seen_up:
                                seen_up.add(pck)
                                up_roots.append(pck)
                            if ask_higher_rank or tax_flags["ask_nhom"]:
                                for pr in self.rels_by_key.get(pck, []):
                                    if pr.get("rel_type") == "BAO_GOM" and pr.get("src_key") == pck and pr.get("dst_key") == ek:
                                        _add_rel(pr, hop_boost=3.8)
            if tax_intent:
                wanted_ranks: set[str] = set()
                if tax_flags["ask_ho"] or tax_flags["ask_phan_loai"]:
                    wanted_ranks.add("ho")
                if tax_flags["ask_chi"] or tax_flags["ask_phan_loai"]:
                    wanted_ranks.add("chi")
                if tax_flags["ask_bo"] or tax_flags["ask_phan_loai"]:
                    wanted_ranks.add("bo")
                if tax_flags["ask_loai"]:
                    wanted_ranks.add("loai")
                for rk in up_roots:
                    t_queue: list[tuple[str, int]] = []
                    visited_up_taxa: set[str] = set()
                    for r in self.rels_by_key.get(rk, []):
                        if r.get("rel_type") == "THUOC_PHAN_LOAI" and r.get("src_key") == rk:
                            dk = str(r.get("dst_key") or "")
                            if not dk.startswith("taxon:") or dk == "taxon:plantae":
                                continue
                            parts_t = dk.split(":", 2)
                            t_rank = parts_t[1] if len(parts_t) >= 3 else ""
                            if ask_higher_rank or t_rank in wanted_ranks:
                                is_target_t = t_rank in wanted_ranks
                                _add_rel(r, hop_boost=(4.8 if (is_target_t and ask_higher_rank) else (2.2 if is_target_t else 4.1)))
                                if dk not in expanded_anchor_keys:
                                    extra_2hop.append(dk)
                            if ask_higher_rank and dk not in visited_up_taxa:
                                visited_up_taxa.add(dk)
                                t_queue.append((dk, 0))
                    while t_queue:
                        cur_t, depth_t = t_queue.pop(0)
                        if depth_t >= 3:
                            continue
                        for r2 in self.rels_by_key.get(cur_t, []):
                            if r2.get("rel_type") == "BAO_GOM" and r2.get("dst_key") == cur_t:
                                pk = str(r2.get("src_key") or "")
                                if not pk.startswith("taxon:") or pk == "taxon:plantae":
                                    continue
                                p_parts = pk.split(":", 2)
                                p_rank = p_parts[1] if len(p_parts) >= 3 else ""
                                _add_rel(r2, hop_boost=4.8 if p_rank in wanted_ranks else 4.1)
                                if pk not in expanded_anchor_keys:
                                    extra_2hop.append(pk)
                                if pk not in visited_up_taxa and len(visited_up_taxa) < 30:
                                    visited_up_taxa.add(pk)
                                    t_queue.append((pk, depth_t + 1))
            if tax_flags["ask_nhom"]:
                for rk in up_roots:
                    for r in self.rels_by_key.get(rk, []):
                        if (
                            r.get("rel_type") == "BAO_GOM"
                            and r.get("dst_key") == rk
                            and str(r.get("src_key") or "").startswith(("group:", "subgroup:"))
                        ):
                            _add_rel(r, hop_boost=4.6)
                            if r["src_key"] not in expanded_anchor_keys:
                                extra_2hop.append(r["src_key"])

        if "cùng xuất xứ" in q_norm or "cùng nguồn gốc" in q_norm:
            pest_anchors = [
                e
                for e in top_entities
                if e.get("label") == "SauBenh"
                and e.get("exact_match")
                and norm_vi_key(e.get("ten", "")) not in {"sâu bệnh", "sâu", "bệnh"}
            ]
            subj_anchors = [
                e
                for e in top_entities
                if e.get("label") in {"GiongCay", "CayTrong"}
                and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            ]
            if subj_anchors and pest_anchors:
                target_pest_norms: set[str] = set()
                for pe in pest_anchors:
                    pn = norm_vi_key(pe.get("ten", ""))
                    target_pest_norms.add(pn)
                    if pn.startswith("bệnh "):
                        target_pest_norms.add(pn[5:])
                g1_key = str(subj_anchors[0]["entity_key"])
                g1_orig_rels = sorted(
                    self._origin_by_subject.get(g1_key, []),
                    key=lambda r: (0 if r.get("rel_type") == "CO_XUAT_XU_TU" else (1 if r.get("rel_type") == "CO_NGUON_GOC_TU" else 2)),
                )
                if g1_orig_rels:
                    for r in g1_orig_rels[:3]:
                        _add_rel(r, hop_boost=5.0)
                    loc_keys = [r["dst_key"] for r in g1_orig_rels if r.get("rel_type") == "CO_XUAT_XU_TU"] or [g1_orig_rels[0]["dst_key"]]
                    direct_witnesses: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
                    parent_witnesses: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
                    for lk in loc_keys:
                        for lr in self._origin_links_by_loc.get(lk, []):
                            v2 = str(lr.get("src_key") or "")
                            if not v2 or v2 == g1_key or not v2.startswith(("variety:", "crop:", "giongcay:", "caytrong:")):
                                continue
                            if self._pests_by_subject.get(v2, set()) & target_pest_norms:
                                pest_rels = [
                                    pr
                                    for pr in self.rels_by_key.get(v2, [])
                                    if pr.get("rel_type") == "BI_HAI_BOI"
                                    and (
                                        norm_vi_key(str(pr.get("dst_name") or "")) in target_pest_norms
                                        or norm_vi_key(str(pr.get("dst_name") or "")).removeprefix("bệnh ") in target_pest_norms
                                    )
                                ]
                                direct_witnesses.append((v2, lr, pest_rels))
                            else:
                                for pck in self._parent_crops_by_variety.get(v2, []):
                                    if self._pests_by_subject.get(pck, set()) & target_pest_norms:
                                        pest_rels = [
                                            pr
                                            for pr in self.rels_by_key.get(pck, [])
                                            if pr.get("rel_type") == "BI_HAI_BOI"
                                            and (
                                                norm_vi_key(str(pr.get("dst_name") or "")) in target_pest_norms
                                                or norm_vi_key(str(pr.get("dst_name") or "")).removeprefix("bệnh ") in target_pest_norms
                                            )
                                        ]
                                        parent_witnesses.append((v2, lr, pest_rels))
                                        break
                            if len(direct_witnesses) >= 8:
                                break
                    for w_idx, (v2_key, orig_r, pest_rels) in enumerate((direct_witnesses + parent_witnesses)[:6]):
                        boost_val = 4.6 - 0.1 * w_idx
                        _add_rel(orig_r, hop_boost=boost_val)
                        for pr in pest_rels[:1]:
                            _add_rel(pr, hop_boost=boost_val - 0.1)
                        if v2_key in self._entity_by_key and len(top_entities) < top_k_entities + 4:
                            top_entities.append({**self._entity_by_key[v2_key], "match_score": 1.0, "exact_match": False, "overlap_tokens": 1})
                        if v2_key not in expanded_anchor_keys:
                            extra_2hop.append(v2_key)

        for k2 in dict.fromkeys(extra_2hop):
            if len(expanded_anchor_keys) >= len(anchor_keys) + 30:
                break
            expanded_anchor_keys.add(k2)

        # 3) Vector search trên :DoanVanBan + xét đầy đủ toàn bộ đoạn thuộc trang thực thể khớp / focus
        matched_titles_norm = {
            norm_vi_key(nm)
            for e in top_entities
            if (
                e.get("label") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            )
            for nm in [e.get("ten", ""), *(e.get("cach_goi") or [])]
            if str(nm).strip()
        }
        focus_titles_norm = {
            norm_vi_key(str(self._entity_by_key[fk].get("ten") or ""))
            for fk in focus_subj_keys
            if fk in self._entity_by_key
        } | matched_titles_norm

        q_vec_arr = np.asarray(query_vec, dtype=np.float32)
        q_norm_val = float(np.linalg.norm(q_vec_arr))
        if q_norm_val > 0:
            q_vec_arr = q_vec_arr / q_norm_val
        all_cos = (self.unit_embeddings @ q_vec_arr) if self.unit_embeddings.shape[0] else np.zeros((0,), dtype=np.float32)
        top_vec_k = min(max(top_k_units * 10, 60), len(all_cos))
        candidate_unit_idxs: set[int] = {int(i) for i in np.argsort(-all_cos)[:top_vec_k]}
        for ftn in focus_titles_norm:
            for ui in self._unit_idxs_by_title_norm.get(ftn, []):
                candidate_unit_idxs.add(ui)
        if extra_drug_unit_ids:
            for ui, u_row in enumerate(self.text_units):
                if u_row.get("unit_id") in extra_drug_unit_ids:
                    candidate_unit_idxs.add(ui)

        matched_variety_cues = [
            nm_n
            for e in top_entities
            if e.get("label") == "GiongCay"
            and (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75)
            for nm_n in (norm_vi_key(str(e.get("ten") or "")),)
            if len(nm_n) >= 3
        ]
        matched_short_codes = {
            re.sub(r"^(?:lúa|lạc|mía|sầu riêng|điều|ngô|đậu tương|cà phê)\s+", "", c).strip()
            for c in matched_variety_cues
        }
        matched_short_codes = {c for c in matched_short_codes if len(c) >= 3}

        wanted_phase_intents = _detect_phase_intents(query)
        intent_kws: set[str] = set()
        for ph in wanted_phase_intents:
            intent_kws.update(_PHASE_KEYWORDS.get(ph, set()))

        reranked_units: list[tuple[float, float, float, dict[str, Any]]] = []
        for idx in candidate_unit_idxs:
            u = self.text_units[idx]
            u_pt = str(u.get("page_type") or "").strip().lower()
            if (
                u_pt in {"main_page", "list", "variety_list"}
                or self._unit_title_norms[idx] in {"main page", "trang chinh"}
                or bool(u.get("source_quarantined"))
                or bool(u.get("is_reference_section"))
                or bool(u.get("exclude_from_retrieval"))
            ):
                continue
            cos_sc = float(all_cos[idx])
            u_toks = self._unit_tokens[idx]
            lex = len(q_tok_set & u_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
            is_title_match = self._unit_title_norms[idx] in matched_titles_norm
            is_focus_title = self._unit_title_norms[idx] in focus_titles_norm or u.get("unit_id") in extra_drug_unit_ids
            if is_transformers and not is_focus_title and cos_sc < 0.80 and not (cos_sc >= 0.78 and lex > 0):
                continue
            title_boost = 0.45 if is_title_match else (0.35 if is_focus_title else 0.0)
            heading_boost = 0.0
            if intent_kws:
                u_plain_head = _plain_vi_tokens(u.get("heading_path", ""))
                u_plain_txt = _plain_vi_tokens(u.get("clean_text", "")[:250])
                if intent_kws & u_plain_head:
                    heading_boost = 0.45
                elif len(intent_kws & u_plain_txt) >= 2:
                    heading_boost = 0.22
            cue_boost = 0.0
            if is_focus_title and matched_short_codes:
                u_norm_txt = norm_vi_key(u.get("clean_text", ""))
                if any(re.search(rf"(?<!\w){re.escape(sc_code)}(?!\w)", u_norm_txt) for sc_code in matched_short_codes):
                    cue_boost = 0.18
            total_sc = round(cos_sc + 0.35 * lex + title_boost + heading_boost + cue_boost, 4)
            if total_sc <= 0.05:
                continue
            reranked_units.append((total_sc, round(cos_sc, 4), round(lex, 4), u))
        reranked_units.sort(key=lambda x: -x[0])

        diversify_titles = focus_titles_norm if (scope_to_focus and len(focus_titles_norm) >= 2) else (matched_titles_norm if len(matched_titles_norm) >= 2 else set())
        if diversify_titles:
            chosen_units: list[dict[str, Any]] = []
            title_pick_counts: dict[str, int] = {}
            seen_u_ids: set[str] = set()
            for pass_cap in (1, 2):
                for sc, cs, lx, u in reranked_units:
                    if u["unit_id"] in seen_u_ids:
                        continue
                    tn = norm_vi_key(u.get("page_title", ""))
                    if tn in diversify_titles and title_pick_counts.get(tn, 0) < pass_cap:
                        title_pick_counts[tn] = title_pick_counts.get(tn, 0) + 1
                        seen_u_ids.add(u["unit_id"])
                        chosen_units.append({**u, "score": sc, "cos_score": cs, "lex_score": lx})
                        if len(chosen_units) >= top_k_units:
                            break
                if len(chosen_units) >= top_k_units:
                    break
            for sc, cs, lx, u in reranked_units:
                if len(chosen_units) >= top_k_units:
                    break
                if u["unit_id"] not in seen_u_ids:
                    seen_u_ids.add(u["unit_id"])
                    chosen_units.append({**u, "score": sc, "cos_score": cs, "lex_score": lx})
            top_units = chosen_units[:top_k_units]
        else:
            top_units = [{**u, "score": sc, "cos_score": cs, "lex_score": lx} for sc, cs, lx, u in reranked_units[:top_k_units]]

        # 4) Bung Facts từ expanded_anchor_keys + top_units
        noisy_generic_keys = (
            {"sanphamvattu:phan", "saubenh:sau_benh", "giaidoansinhtruong:lam_dat"}
            if (scope_to_focus or has_explicit_crop_anchor)
            else set()
        )
        seen_fids: set[str] = set()
        expanded_facts: list[dict[str, Any]] = []
        for ak in expanded_anchor_keys:
            if ak in noisy_generic_keys:
                continue
            for f in self.facts_by_subject.get(ak, []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)
            for f in self.facts_by_concept.get(ak, []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)
        for u in top_units:
            for f in self.facts_by_unit.get(u["unit_id"], []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)

        ranked_facts = score_and_filter_facts(
            query,
            expanded_facts,
            top_entities,
            top_units,
            top_k_facts=20,
            focus_subj_keys=focus_subj_keys,
            scope_to_focus=scope_to_focus,
        )
        ranked_rels = score_and_sort_relationships(
            query,
            expanded_rels,
            top_entities,
            top_k_rels=25,
            parent_crops_by_variety=self._parent_crops_by_variety,
        )

        return {
            "entities": top_entities,
            "text_units": top_units,
            "facts": ranked_facts,
            "relationships": ranked_rels,
        }

    def search_global(
        self,
        query: str,
        query_vec: list[float],
        *,
        top_k_communities: int = 6,
        level: int | None = None,
    ) -> list[dict[str, Any]]:
        """Truy xuất Global GraphRAG trên các báo cáo cộng đồng Tầng 6 (:CongDong)."""
        if not self.communities:
            return []
        l1_count = sum(1 for c in self.communities if c.get("level") == 1)
        eff_level = 1 if (level is None and l1_count >= top_k_communities) else level
        backend_lower = str(self.manifest.get("embedding_backend", "")).lower()
        is_transformers = backend_lower.startswith("transformers")
        q_toks = set(_content_tokens(query))
        cos_hits = self._cosine_top_k(self.community_embeddings, query_vec, len(self.communities))
        scored: list[tuple[float, float, float, dict[str, Any]]] = []
        for idx, cos_sc in cos_hits:
            comm = self.communities[idx]
            if eff_level is not None and comm.get("level") != eff_level:
                continue
            hay = " ".join([
                comm.get("tieu_de", ""),
                comm.get("tom_tat", ""),
                " ".join(comm.get("target_entities", [])),
                " ".join(comm.get("sau_benh_chinh", [])),
            ])
            c_toks = set(_content_tokens(hay))
            lex = len(q_toks & c_toks) / max(1, len(q_toks)) if q_toks else 0.0
            if is_transformers and cos_sc < 0.80 and not (cos_sc >= 0.78 and lex > 0):
                continue
            total = round(cos_sc + 0.3 * lex, 4)
            if total <= 0.05:
                continue
            scored.append((total, round(float(cos_sc), 4), round(float(lex), 4), comm))
        scored.sort(key=lambda x: (bool(x[3].get("taxonomy_only", False)), -x[0], -x[3].get("do_quan_trong", 0.0)))
        return [{**c, "score": sc, "cos_score": cs, "lex_score": lx} for sc, cs, lx, c in scored[:top_k_communities]]
