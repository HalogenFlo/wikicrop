"""Lớp phân tích & tổng hợp toàn kho (Global Analytical & Faceted Aggregation) cho WikiCrop.

Hỗ trợ song song 2 backend (LocalGraphRAGIndex JSONL & Neo4j 5 live Cypher) với cùng hợp đồng
đầu ra, kết hợp Pareto Skyline, Rank-Certificate và diễn giải trung thực nhận thức
(Epistemic Honesty) cho câu hỏi cực trị chủ quan khi đồ thị không có điểm severity vô hướng.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.safety_filters import (
    doc_safe_cypher,
    fact_safe_cypher,
    is_safe_entity,
    is_safe_fact,
    is_safe_rel,
    is_safe_text_unit,
    rel_safe_cypher,
    unit_safe_cypher,
)
from wikicrop_kg.graph.semantic_router import (
    _score_groups,
    classify_query_intents_semantic,
    detect_query_aspects_semantic,
)
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
)

GlobalIntentKind = Literal[
    "pest_disease_ranking",
    "material_ranking",
    "taxonomy_ranking",
    "crop_variety_ranking",
    "author_origin_ranking",
    "quantitative_extrema",
    "crop_groups_overview",
    "thematic_community",
]
PestSubFilter = Literal["disease_only", "pest_only", "all"]

_DOC_SAFE_FILTER = doc_safe_cypher("doc")
_unit_safe_filter = unit_safe_cypher
_rel_safe_filter = rel_safe_cypher
_is_safe_local_text_unit = is_safe_text_unit


def _normalize_extrema_metric_value(
    num: float,
    unit_str: str,
    metric: str,
    *,
    unit_conversion_status: str = "",
    prefer_brix_only: bool = False,
) -> tuple[float | None, str]:
    """Normalize quantitative metrics (yield, duration, height, brix, oil, protein, starch, mass) before ranking extrema."""
    cu = norm_vi_key(unit_str)
    if metric == "nang_suat":
        cu_base = re.sub(r"\s*/\s*(?:năm|nam|vụ|vu)\s*$", "", cu).strip()
        if cu_base not in {"tấn/ha", "tan/ha", "kg/ha", "tạ/ha", "ta/ha"}:
            return None, ""
        norm_num = (
            num / 1000.0
            if ("kg/ha" in cu_base)
            else (num / 10.0 if ("tạ/ha" in cu_base or "ta/ha" in cu_base) else num)
        )
        return (norm_num, "tấn/ha") if norm_num <= 250 else (None, "")
    if metric == "do_man":
        if "‰" in cu or "g/l" in cu or "g/lit" in cu or "phần nghìn" in cu or "phan nghin" in cu:
            return (num, "‰") if 0 < num <= 40 else (None, "")
        if "ds/m" in cu:
            # Standard agronomic conversion: 1 dS/m ≈ 0.64 ‰ (g/L total dissolved salts).
            val_pm = round(num * 0.64, 2)
            return (val_pm, "‰") if 0 < val_pm <= 40 else (None, "")
        if "%" in cu:
            val_pm = num if unit_conversion_status == "ocr_permille_symbol" else (num * 10.0 if num <= 1.2 else num)
            return (val_pm, "‰") if 0 < val_pm <= 40 else (None, "")
        return None, ""
    if metric == "thoi_gian_sinh_truong":
        days: float | None = None
        if "ngày" in cu or "ngay" in cu:
            days = num
        elif "tuần" in cu or "tuan" in cu:
            days = num * 7.0
        elif "tháng" in cu or "thang" in cu:
            days = num * 30.0
        elif "năm" in cu or "nam" in cu:
            days = num * 365.0
        # F-05a: reject implausible full-cycle crop growth durations (< 25 days)
        if days is None or days < 25.0:
            return None, ""
        return days, "ngày"
    if metric == "chieu_cao_cay":
        if "cm" in cu:
            return num, "cm"
        if "mm" in cu:
            return num * 0.1, "cm"
        if cu in {"m", "mét", "met"} or cu.startswith(("m ", "mét ", "met ")):
            return num * 100.0, "cm"
        return None, ""
    if metric == "do_ngot":
        if "brix" in cu:
            return (num, "°Brix") if 0 < num <= 40 else (None, "")
        if "%" in cu and not prefer_brix_only:
            return (num, "%") if 0 < num <= 40 else (None, "")
        return None, ""
    if metric in {"ham_luong_dau", "ham_luong_protein", "ham_luong_tinh_bot"}:
        if "%" in cu or "g/100" in cu:
            return (num, "%") if 0 < num <= 100 else (None, "")
        return None, ""
    if metric == "khoi_luong":
        # Strip per-item suffixes like /quả, /trái, /củ while keeping /100 hạt and /1000 hạt separate
        cu_mass = re.sub(r"/\s*(?:quả|qua|trái|trai|củ|cu|hạt|hat)\s*$", "", cu).strip()
        if re.search(r"/\s*(?:100|1000)\b", cu):
            return None, ""
        if cu_mass in {"kg", "kilogam", "kilogram"}:
            norm_g = num * 1000.0
        elif cu_mass in {"g", "gam", "gr", "gram"}:
            norm_g = num
        else:
            return None, ""
        return (norm_g, "g") if 0 < norm_g <= 50000 else (None, "")
    return num, unit_str


def _format_extrema_count_and_unit(num_v: float, norm_unit: str, raw_disp: str) -> tuple[int | float, str]:
    """Format extrema value/unit identically for local & Neo4j without double parens or trailing .0."""
    num_disp: int | float = round(num_v) if abs(num_v - round(num_v)) < 1e-6 else round(num_v, 2)
    nu = str(norm_unit or "").strip()
    rd = str(raw_disp or "").strip()
    if nu and rd:
        compact_rd = re.sub(r"\s+", "", rd).lower()
        compact_eq = {
            re.sub(r"\s+", "", f"{num_disp}{nu}").lower(),
            re.sub(r"\s+", "", f"{num_v}{nu}").lower(),
        }
        if compact_rd in compact_eq:
            return num_disp, nu
        return num_disp, f"{nu} — gốc: {rd}"
    return num_disp, (nu or rd)


def _extract_extrema_value_and_unit(row: dict[str, Any], *, want_min: bool) -> tuple[float | None, str]:
    """Ưu tiên canonical_value_min/max khi đi kèm canonical_unit; fallback sang gia_tri_min/max + unit_raw."""
    canon_unit = str(row.get("canonical_unit") or "").strip()
    cmin = row.get("canonical_value_min")
    cmax = row.get("canonical_value_max")
    if canon_unit and (cmin is not None or cmax is not None):
        val = (cmin if cmin is not None else cmax) if want_min else (cmax if cmax is not None else cmin)
        return val, canon_unit
    gmin = row.get("gia_tri_min")
    gmax = row.get("gia_tri_max")
    val = (gmin if gmin is not None else gmax) if want_min else (gmax if gmax is not None else gmin)
    return val, str(row.get("unit_raw") or canon_unit or "")


@dataclass(frozen=True)
class GlobalAnalyticalIntent:
    """Ý định phân tích toàn kho đã chuẩn hóa."""

    kind: GlobalIntentKind
    sub_filter: str = "all"
    is_subjective_superlative: bool = False
    metric_focus: str = ""
    target_entity_hint: str = ""
    crop_group_hint: str = ""
    want_min: bool = False
    target_crop_key: str = ""


_CROP_GROUP_HINTS: tuple[tuple[str, str], ...] = (
    ("nhomcay:cay_an_qua_nhiet_doi", "cây ăn quả nhiệt đới"),
    ("nhomcay:cay_an_qua_nhiet_doi", "cây ăn quả"),
    ("nhomcay:cay_an_qua_nhiet_doi", "cây ăn trái"),
    ("nhomcay:cay_ho_dau", "cây họ đậu"),
    ("nhomcay:ngu_coc", "ngũ cốc"),
    ("nhomcay:ngu_coc", "cây lương thực"),
    ("nhomcay:cay_cu", "cây lấy củ"),
    ("nhomcay:cay_an_qua_nhiet_doi", "cây có múi"),
    ("nhomcay:cay_dau_an", "cây công nghiệp ngắn ngày"),
    ("nhomcay:cay_dau_khong_an_duoc", "cây công nghiệp dài ngày"),
    ("nhomcay:rau_mau", "rau màu"),
    ("nhomcay:rau_mau", "cây rau"),
)


def _detect_crop_group_hint(qn: str) -> str:
    for gk, phrase in _CROP_GROUP_HINTS:
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", qn):
            return gk
    return ""


_SUBJECTIVE_SUPERLATIVE_RE = re.compile(
    r"(?:nguy\s+hiểm\s+nhất|nghiêm\s+trọng\s+nhất|đáng\s+sợ\s+nhất|"
    r"gây\s+hại\s+nặng\s+nhất|tác\s+hại\s+lớn\s+nhất|tàn\s+phá\s+nhất|"
    r"khó\s+trị\s+nhất|thiệt\s+hại\s+(?:nặng|lớn)\s+nhất|độc\s+hại\s+nhất)",
    re.IGNORECASE | re.UNICODE,
)
_PEST_DISEASE_GLOBAL_RE = re.compile(
    r"(?<!rễ\s)(?<!đào\s)(?<!cày\s)(?<!ăn\s)(?<!xuống\s)(?<!nước\s)(?<!ngập\s)(?<!đất\s)(?<!trũng\s)(?<!tầng\s)(?<!tỉa\s)(?<!tưới\s)(?<!chìm\s)(?<!hiểu\s)(?<!tích\s)\b(?:bệnh|nấm\s+bệnh|dịch\s+bệnh|sâu\s+hại|sâu\s+bệnh|sâu|dịch\s+hại|"
    r"côn\s+trùng|rầy|rệp|sinh\s+vật\s+gây\s+hại|tác\s+nhân\s+gây\s+bệnh)\b",
    re.IGNORECASE | re.UNICODE,
)
_DISEASE_ONLY_RE = re.compile(
    r"\b(?:bệnh|nấm\s+bệnh|dịch\s+bệnh|vi\s+khuẩn|vi\s+rút|virus)\b",
    re.IGNORECASE | re.UNICODE,
)
_PEST_ONLY_RE = re.compile(
    r"(?<!rễ\s)(?<!đào\s)(?<!cày\s)(?<!ăn\s)(?<!xuống\s)(?<!nước\s)(?<!ngập\s)(?<!đất\s)(?<!trũng\s)(?<!tầng\s)(?<!tỉa\s)(?<!tưới\s)(?<!chìm\s)(?<!hiểu\s)(?<!tích\s)\b(?:sâu\s+hại|sâu\b|côn\s+trùng|rầy|rệp|bọ\s+trĩ|bọ\s+hại|nhện)\b",
    re.IGNORECASE | re.UNICODE,
)
_BOTH_PEST_AND_DISEASE_RE = re.compile(
    r"\b(?:sâu\s+bệnh|dịch\s+hại|sinh\s+vật\s+gây\s+hại)\b",
    re.IGNORECASE | re.UNICODE,
)
_GLOBAL_RANK_OR_LIST_RE = re.compile(
    r"(?:nhất\b|phổ\s+biến|thường\s+gặp|nổi\s+bật|chính\b|đa\s+số|nhiều\s+cây|"
    r"nhiều\s+loài|nhiều\s+giống|thống\s+kê|xếp\s+hạng|top\s+\d+|nào\s+.*(?:nhiều|nặng|lớn|nguy\s+hiểm|phổ\s+biến|cao|ngắn))",
    re.IGNORECASE | re.UNICODE,
)
_CROP_GROUP_OVERVIEW_RE = re.compile(
    r"(?:nhóm\s+cây|các\s+nhóm|nhóm\s+canh\s+tác|có\s+bao\s+nhiêu\s+nhóm|"
    r"phân\s+loại\s+hệ\s+thống|tổng\s+quan\s+kho|cấu\s+trúc\s+kho|"
    r"(?:tổng\s+hợp|khái\s+quát|thống\s+kê)\s+(?:toàn\s+bộ\s+)?(?:kho|hệ\s+thống|dữ\s+liệu|wikicrop)|"
    r"wikicrop\s+(?:gồm|có)\s+những\s+nhóm|trong\s+wikicrop\s*$)",
    re.IGNORECASE | re.UNICODE,
)
_MATERIAL_RANK_RE = re.compile(
    r"\b(?:hoạt\s+chất|thuốc\s+bvtv|thuốc\s+bảo\s+vệ\s+thực\s+vật|thuốc\s+trừ|vật\s+tư|chế\s+phẩm)\b",
    re.IGNORECASE | re.UNICODE,
)
_TAXONOMY_RANK_RE = re.compile(
    r"\b(?:họ\s+thực\s+vật|họ\s+nào|bộ\s+nào|chi\s+nào|những\s+họ|các\s+họ|các\s+bộ|các\s+chi)\b",
    re.IGNORECASE | re.UNICODE,
)
_AUTHOR_RANK_RE = re.compile(
    r"\b(?:tác\s+giả|(?:những\s+|các\s+)?(?:viện|đơn\s+vị|cơ\s+quan|tổ\s+chức|trung\s+tâm)(?:\s+[^\W\d_]+){0,4}\s+nào|ai\s+chọn\s+tạo|nhà\s+khoa\s+học)\b",
    re.IGNORECASE | re.UNICODE,
)
_CROP_VARIETY_RANK_RE = re.compile(
    r"(?:(?:cây(?:\s+trồng)?|loài(?:\s+cây)?(?:\s+trồng)?)\s+nào(?:\s+có)?\s+nhiều\s+giống(?:\s+[^\s,?;.]+){0,4}\s+nhất|"
    r"nhiều\s+giống\s+nhất|"
    r"xếp\s+hạng\s+(?:các\s+)?cây(?:\s+trồng)?\s+theo\s+số(?:\s+lượng)?\s+giống|"
    r"cây(?:\s+trồng)?\s+(?:có\s+)?số(?:\s+lượng)?\s+giống\s+(?:lớn|nhiều)\s+nhất)",
    re.IGNORECASE | re.UNICODE,
)
_LOCATION_RANK_RE = re.compile(
    r"\b(?:vùng\s+nào|địa\s+danh\s+nào|tỉnh\s+nào|địa\s+phương\s+nào|khu\s+vực\s+nào)\b",
    re.IGNORECASE | re.UNICODE,
)
_SUPERLATIVE_CUE_RE = re.compile(
    r"\b(?:nhất|hàng\s+đầu|dẫn\s+đầu|kỷ\s+lục|top\s*\d*|tối\s+đa|tối\s+thiểu)\b",
    re.IGNORECASE | re.UNICODE,
)
_DUAL_SENSORY_CUE_RE = re.compile(
    r"\b(?:ngon|thơm|dẻo|mùi\s+vị|hương\s+vị|cơm\s+ngon|phẩm\s+chất\s+gạo)\b",
    re.IGNORECASE | re.UNICODE,
)
_EXTREMA_METRIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nang_suat", re.compile(r"\b(?:năng\s+suất|sản\s+lượng|cho\s+thu\s+hoạch\s+(?:cao|nhiều|tốt))\b", re.IGNORECASE | re.UNICODE)),
    (
        "thoi_gian_sinh_truong",
        re.compile(
            r"\b(?:thời\s+gian\s+sinh\s+trưởng|tgst|ngắn\s+ngày|dài\s+ngày|sinh\s+trưởng\s+(?:ngắn|dài)|"
            r"thu\s+hoạch\s+(?:nhanh|sớm|muộn|lâu)|chín\s+(?:sớm|muộn))\b",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "do_ngot",
        re.compile(
            r"\b(?:độ\s+ngọt|brix|ngọt\s+nhất|hàm\s+lượng\s+đường|tỷ\s+lệ\s+đường|chữ\s+đường|"
            r"nhiều\s+đường|giàu\s+đường)\b",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "ham_luong_dau",
        re.compile(r"\b(?:hàm\s+lượng\s+dầu|tỷ\s+lệ\s+dầu|nhiều\s+dầu|giàu\s+dầu)\b", re.IGNORECASE | re.UNICODE),
    ),
    (
        "ham_luong_protein",
        re.compile(
            r"\b(?:hàm\s+lượng\s+(?:protein|đạm)|tỷ\s+lệ\s+(?:protein|đạm)|giàu\s+(?:protein|đạm)|nhiều\s+(?:protein|đạm))\b",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "ham_luong_tinh_bot",
        re.compile(
            r"\b(?:hàm\s+lượng\s+tinh\s+bột|tỷ\s+lệ\s+tinh\s+bột|nhiều\s+tinh\s+bột|giàu\s+tinh\s+bột)\b",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "chieu_cao_cay",
        re.compile(r"\b(?:chiều\s+cao|thân\s+cao|thân\s+thấp|cây\s+lùn|thấp\s+cây|cây\s+cao|cây\s+thấp)\b", re.IGNORECASE | re.UNICODE),
    ),
    (
        "do_man",
        re.compile(
            r"\b(?:độ\s+mặn|chịu\s+mặn|ngưỡng\s+mặn|nồng\s+độ\s+mặn)\b",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
    (
        "khoi_luong",
        re.compile(
            r"\b(?:khối\s+lượng\s+(?:quả|trái|củ|hạt|1000\s*hạt)|trọng\s+lượng\s+(?:quả|trái|củ|hạt)|"
            r"p1000|(?:quả|trái|củ)\s+(?:to|nặng)\s+nhất)\b",
            re.IGNORECASE | re.UNICODE,
        ),
    ),
)
_MIN_POLARITY_RE = re.compile(
    r"\b(?:ngắn|nhanh|sớm|thấp|nhỏ|bé|ít|lùn|nhẹ|tối\s+thiểu)\b",
    re.IGNORECASE | re.UNICODE,
)
_MAX_POLARITY_RE = re.compile(
    r"\b(?:dài|lâu|muộn|cao|lớn|tốt|nhiều|giàu|to|nặng|ngọt|khá|vượt\s+trội|tối\s+đa|kỷ\s+lục|hàng\s+đầu|dẫn\s+đầu)\b",
    re.IGNORECASE | re.UNICODE,
)
_METRIC_COLLISION_WORDS = frozenset({
    "protein", "đạm", "đường", "tinh bột", "dầu", "brix", "độ ngọt",
    "quả", "trái", "hạt", "củ", "cây", "thân", "chiều cao", "năng suất", "sản lượng",
})
_QUANT_EXTREMA_RE = re.compile(
    r"(?:(?:năng\s+suất|sản\s+lượng)\s+(?:cao|lớn|tốt|nhiều)\s+nhất|thời\s+gian\s+sinh\s+trưởng\s+(?:ngắn|dài)\s+nhất|"
    r"(?:ngắn|dài)\s+ngày\s+nhất|thu\s+hoạch\s+(?:nhanh|sớm|muộn|lâu)\s+nhất|"
    r"(?:hàm\s+lượng|tỷ\s+lệ)\s+(?:đường|dầu|protein|đạm|tinh\s+bột)\s+(?:cao|lớn|tốt|nhiều)\s+nhất|"
    r"độ\s+ngọt\s+(?:cao|tốt)\s+nhất|ngọt\s+nhất|brix\s+cao\s+nhất|"
    r"chiều\s+cao\s+(?:cao|lớn|thấp)\s+nhất)",
    re.IGNORECASE | re.UNICODE,
)


def _detect_quant_extrema_query(qn: str) -> tuple[str, bool] | None:
    """Compositional Metric × Superlative Polarity detector for single-axis quantitative extrema queries."""
    if not qn or not _SUPERLATIVE_CUE_RE.search(qn):
        return None
    # Skip definitional queries unless they explicitly ask ranking/selection ("nào", "đâu", "top", "xếp hạng")
    if "là gì" in qn and not re.search(r"\b(?:nào|đâu|top|xếp\s+hạng)\b", qn):
        return None
    # Yield + pure sensory quality ("ngon nhất và năng suất cao nhất") stays in hybrid dual-superlative recommender
    if _DUAL_SENSORY_CUE_RE.search(qn) and re.search(r"\b(?:năng\s+suất|sản\s+lượng)\b", qn):
        return None
    # Pick the metric closest to the superlative cue (e.g. "năng suất cao có TGST ngắn nhất" -> thoi_gian_sinh_truong).
    sup_m = _SUPERLATIVE_CUE_RE.search(qn)
    sup_pos = sup_m.start() if sup_m else len(qn)
    matched_metric = ""
    best_dist = 10**9
    for metric_name, pat in _EXTREMA_METRIC_PATTERNS:
        for mm in pat.finditer(qn):
            dist = abs(mm.end() - sup_pos) if mm.end() <= sup_pos else abs(mm.start() - sup_pos) + 50
            if dist < best_dist:
                best_dist = dist
                matched_metric = metric_name
    if not matched_metric:
        return None
    # Handle inverted-polarity modifiers directly preceding max-adjectives ("ít ngọt nhất", "ít dầu nhất", "kém ngọt nhất").
    if re.search(
        r"\b(?:ít|thấp|nhỏ|kém)\s+(?:ngọt|dầu|đường|đạm|protein|tinh\s+bột|cao|năng\s+suất)\s+nhất\b",
        qn,
    ):
        return matched_metric, True
    # Check polarity token directly attached to the superlative first (e.g. "chiều cao thấp nhất" -> min)
    m_adj_min = re.search(
        r"\b(?:ngắn|nhanh|sớm|thấp|nhỏ|bé|ít|lùn|nhẹ|tối\s+thiểu)(?:\s+ngày)?\s+nhất\b",
        qn,
    )
    m_adj_max = re.search(
        r"\b(?:dài|lâu|muộn|cao|lớn|tốt|nhiều|giàu|to|nặng|ngọt|khá|vượt\s+trội|tối\s+đa)(?:\s+ngày)?\s+nhất\b",
        qn,
    )
    if m_adj_min and not m_adj_max:
        return matched_metric, True
    if m_adj_max and not m_adj_min:
        return matched_metric, False
    # Fallback: strip metric noun phrases ("chiều cao", "độ cao", "chiều dài", "độ dài") before polarity scan
    qn_pol = re.sub(r"\b(?:chiều\s+cao|độ\s+cao|chiều\s+dài|độ\s+dài|cao\s+độ)\b", " ", qn)
    has_min = bool(_MIN_POLARITY_RE.search(qn_pol))
    has_max = bool(_MAX_POLARITY_RE.search(qn_pol))
    return matched_metric, (has_min and not has_max)

# Phân loại nút :SauBenh tách bạch bệnh hại thực vật vs sâu/côn trùng/nhện
_DISEASE_PREFIX_RE = re.compile(
    r"^(?:bệnh|nấm|vi\s*rút|virus|vi\s+khuẩn|tuyến\s+trùng|thối|héo|đốm|phấn\s+trắng|"
    r"gỉ\s+sắt|đạo\s+ôn|khô\s+vằn|lở\s+cổ\s+rễ|vàng\s+lá|bạc\s+lá|sương\s+mai|thán\s+thư|"
    r"xì\s+mủ|ghẻ|loét|chết\s+(?:cây|rũ|ẻo|thắt)|cháy\s+(?:lá|bìa)|khảm|xoăn\s+lá|lùn\s+xoắn|"
    r"rỉ\s+sắt|muội\s+đen|hồ\s+điệp|phytophthora|fusarium|rhizoctonia|sclerotinia|aspergillus|"
    r"phomopsis|colletotrichum|pythium|ralstonia|xanthomonas|alternaria|cercospora|botrytis|"
    r"pyricularia|rhizopus|erwinia|oidium|pseudomonas)\b",
    re.IGNORECASE | re.UNICODE,
)
_PEST_PREFIX_RE = re.compile(
    r"^(?:sâu|rầy|rệp|bọ|nhện|mọt|ruồi|muỗi|ốc|sùng|kiến|dế|châu\s+chấu|cào\s+cào|"
    r"côn\s+trùng|bù\s+lạch|ban\s+miêu|ngài|bướm|dòi|sên|chuột|chim|mối|ve\b|diệp\s+hại|"
    r"scirtothrips|thrips|spodoptera|helicoverpa|plutella|nilaparvata|aleurodicus)\b",
    re.IGNORECASE | re.UNICODE,
)

# Từ khóa mô tả mức độ nghiêm trọng trong văn bản nguồn gốc
_SEVERITY_KW_RE = re.compile(
    r"(?:nguy\s+hiểm|nghiêm\s+trọng|thiệt\s+hại\s+nặng|gây\s+hại\s+nặng|gây\s+hại\s+nghiêm\s+trọng|"
    r"mất\s+trắng|chết\s+cây|chết\s+rũ|chết\s+hàng\s+loạt|giảm\s+năng\s+suất|"
    r"bệnh\s+hại\s+(?:chính|nguy\s+hiểm|nghiêm\s+trọng)|sâu\s+hại\s+(?:chính|nguy\s+hiểm)|"
    r"phổ\s+biến\s+nhất|bùng\s+phát|tàn\s+phá|khó\s+(?:trị|phòng\s+trừ))",
    re.IGNORECASE | re.UNICODE,
)
_SPECIFIC_CROP_HINT_RE = re.compile(
    r'\b(?:cây|giống)\s+"([^"]{2,40})"',
    re.IGNORECASE | re.UNICODE,
)
_SPECIFIC_CROP_PLAIN_RE = re.compile(
    r"\b(?:của|về|trên)\s+(?:cây|giống)\s+([a-zà-ỹ0-9][^\s,;?!.()]{1,25}(?:\s+[a-zà-ỹ0-9][^\s,;?!.()]{1,20}){0,2})",
    re.IGNORECASE | re.UNICODE,
)
_GENERIC_HOST_WORDS = frozenset({
    "cây trồng", "các loại cây", "nhiều cây", "nhiều loài", "mọi loại cây",
    "cây ăn quả", "cây lương thực", "cây công nghiệp", "cây rau", "cây họ đậu",
    "cây có múi", "hoa màu", "cây lấy củ", "cây nông nghiệp", "cây", "giống",
    "trồng", "trồng trọt", "nông nghiệp", "đồng ruộng", "cây nhà", "vườn cây",
})
_GENERIC_SAUBENH_NAMES = frozenset({
    "sâu bệnh", "sâu bệnh hại", "sâu hại", "bệnh hại", "dịch hại", "nấm bệnh",
    "sâu", "bệnh", "nấm", "vi khuẩn", "vi rút", "virus", "côn trùng",
    "sinh vật gây hại", "sâu bệnh hại chính", "một số sâu bệnh hại", "bệnh hại chính",
    "côn trùng gây hại bộ rễ non", "sâu hại rễ", "bệnh nấm",
})


def normalize_display_name(name: str) -> str:
    """Chuẩn hóa chữ hoa đầu khi hiển thị tên thực thể nhưng giữ nguyên mã viết tắt."""
    s = re.sub(r"\s+", " ", (name or "")).strip()
    if not s:
        return ""
    if s[0].islower():
        return s[0].upper() + s[1:]
    return s


def classify_saubenh_kind(name: str) -> Literal["disease", "pest", "other"]:
    """Tách bạch nút :SauBenh thành bệnh hại thực vật, sâu/côn trùng/nhện gây hại, hay khác."""
    s = norm_vi_key(name or "")
    if not s or s in _GENERIC_SAUBENH_NAMES:
        return "other"
    if _DISEASE_PREFIX_RE.search(s):
        return "disease"
    if _PEST_PREFIX_RE.search(s):
        return "pest"
    if any(k in s for k in ("bệnh", "nấm", "virus", "vi rút", "vi khuẩn", "thối", "héo", "đốm", "gỉ sắt")):
        return "disease"
    if any(k in s for k in ("sâu", "rầy", "rệp", "bọ", "nhện", "mọt", "ruồi", "muỗi", "ốc")):
        return "pest"
    return "other"


def _has_specific_quoted_or_named_crop(query: str) -> str:
    """Trích tên cây đích nếu câu hỏi nhắm riêng 1 cây (vd 'Tổng hợp về cây xoài', 'cây \"lúa\"')."""
    m_q = _SPECIFIC_CROP_HINT_RE.search(query or "")
    if m_q:
        cand = norm_vi_key(m_q.group(1))
        if cand and cand not in _GENERIC_HOST_WORDS:
            return cand
    m_p = _SPECIFIC_CROP_PLAIN_RE.search(query or "")
    if m_p:
        cand = norm_vi_key(m_p.group(1))
        if cand.startswith(("trồng ", "trồng")):
            return ""
        cand = re.sub(r"\s+(?:cần|nên|là|gồm|có|qua|trong|như|nào|gì|ở|tại|và|hoặc|của|nổi|bật).*$", "", cand).strip()
        if cand and cand not in _GENERIC_HOST_WORDS and f"cây {cand}" not in _GENERIC_HOST_WORDS and len(cand.split()) <= 3:
            return cand
    return ""


def _detect_quant_extrema_params(qn: str) -> tuple[str, bool]:
    res = _detect_quant_extrema_query(qn)
    if res is not None:
        return res
    has_min = bool(_MIN_POLARITY_RE.search(qn))
    has_max = bool(_MAX_POLARITY_RE.search(qn))
    metric = "nang_suat"
    if any(k in qn for k in ("ngắn", "dài ngày", "sinh trưởng", "ngày", "tgst", "thu hoạch")):
        metric = "thoi_gian_sinh_truong"
    elif "đường" in qn or "ngọt" in qn or "brix" in qn:
        metric = "do_ngot"
    elif "dầu" in qn:
        metric = "ham_luong_dau"
    elif "protein" in qn or "đạm" in qn:
        metric = "ham_luong_protein"
    elif "tinh bột" in qn:
        metric = "ham_luong_tinh_bot"
    elif "chiều cao" in qn or "thân thấp" in qn or "cây lùn" in qn:
        metric = "chieu_cao_cay"
    elif "mặn" in qn or "độ mặn" in qn:
        metric = "do_man"
    elif "khối lượng" in qn or "trọng lượng" in qn or "p1000" in qn:
        metric = "khoi_luong"
    return metric, (has_min and not has_max)


def _matches_quant_metric(trait_family: str, trait_name: str, metric: str) -> bool:
    tf = str(trait_family or "").strip()
    tn = norm_vi_key(str(trait_name or ""))
    if metric == "do_ngot":
        return tf in {"pham_chat_cam_quan", "ham_luong_dinh_duong", "do_ngot"} and any(
            k in tn for k in ("brix", "ngọt", "đường")
        )
    if metric == "ham_luong_dau":
        return tf in {"ham_luong_dinh_duong", "ham_luong_dau"} and any(
            k in tn for k in ("dầu", "lipid", "béo")
        )
    if metric == "ham_luong_protein":
        return tf in {"ham_luong_dinh_duong", "ham_luong_protein"} and any(
            k in tn for k in ("protein", "đạm", "prôtêin")
        )
    if metric == "ham_luong_tinh_bot":
        return tf in {"ham_luong_dinh_duong", "ham_luong_tinh_bot"} and "tinh bột" in tn
    if metric == "do_man":
        return tf in {"dat_ph_do_man", "khang_sau_benh_stress", "do_man"} and any(
            k in tn for k in ("mặn", "độ mặn", "ngưỡng muối")
        )
    if metric == "khoi_luong":
        return tf in {"khoi_luong", "kich_thuoc_hinh_thai", "nang_suat"} and any(
            k in tn for k in ("khối lượng", "trọng lượng", "1000 hạt", "p1000", "cân nặng")
        )
    if metric == "thoi_gian_sinh_truong":
        tn_l = norm_vi_key(str(trait_name or ""))
        if any(
            bad in tn_l
            for bad in (
                "rút ngắn", "rut ngan", "mức rút ngắn", "sớm hơn", "muộn hơn",
                "nhanh hơn", "chậm hơn", "chênh lệch", "tăng thêm", "giảm ",
                "thời gian thu hoạch", "sau khi thu hoạch", "chín sau",
                "từ trổ đến", "nảy mầm", "ra hoa", "tồn trữ", "bảo quản",
            )
        ):
            return False
        if not any(k in tn_l for k in ("thời gian sinh trưởng", "thoi gian sinh truong", "tgst", "chu kỳ sinh trưởng", "ngắn ngày", "dài ngày")):
            return False
        return tf == metric
    return tf == metric


_REL_DELTA_TEXT_RE = re.compile(
    r"\b(?:rút\s+ngắn|mức\s+rút\s+ngắn|sớm\s+hơn|muộn\s+hơn|nhanh\s+hơn|chậm\s+hơn|chênh\s+lệch|tăng\s+thêm|giảm\s+đi|kéo\s+dài\s+hơn)\b"
)


def _is_relative_delta_obs(row: dict[str, Any]) -> bool:
    """Return True if an observation row expresses a relative delta rather than an absolute metric value."""
    if str(row.get("comparison_type") or "").strip().lower() == "relative_delta":
        return True
    txt = norm_vi_key(f"{row.get('trait_name') or ''} {row.get('raw_value') or ''}")
    return bool(_REL_DELTA_TEXT_RE.search(txt))


def _collect_local_scope_keys(
    rels: list[dict[str, Any]],
    root_keys: list[str],
    *,
    max_depth: int = 3,
    allow_subgroup_hops: bool = True,
) -> set[str]:
    children: dict[str, set[str]] = {}
    for r in rels:
        if r.get("rel_type") == "BAO_GOM":
            sk = str(r.get("src_key") or "").strip()
            dk = str(r.get("dst_key") or "").strip()
            if sk and dk:
                if not allow_subgroup_hops and dk.startswith("phannhomgiong:"):
                    continue
                children.setdefault(sk, set()).add(dk)
    allowed = {k for k in root_keys if k}
    frontier = set(allowed)
    for _ in range(max_depth):
        nxt: set[str] = set()
        for node_k in frontier:
            for ch in children.get(node_k, ()):
                if ch not in allowed:
                    allowed.add(ch)
                    nxt.add(ch)
        if not nxt:
            break
        frontier = nxt
    return allowed


def classify_global_analytical_intent(
    query: str,
    *,
    entities: list[dict[str, Any]] | None = None,
) -> GlobalAnalyticalIntent:
    """Phân loại ý định phân tích toàn kho một cách chặt chẽ (không rơi nhầm về crop_groups_overview)."""
    raw = (query or "").strip()
    qn = norm_vi_key(raw)
    if not qn:
        return GlobalAnalyticalIntent(kind="thematic_community")

    is_subj_sup = bool(_SUBJECTIVE_SUPERLATIVE_RE.search(qn))
    specific_hint = _has_specific_quoted_or_named_crop(raw)
    quant_extrema_hit = _detect_quant_extrema_query(qn)

    non_group_anchor_labels = {
        "GiongCay", "PhanNhomGiong", "SauBenh", "HoatChatDuongChat",
        "SanPhamVatTu", "DiaDanh", "TacGiaDonVi", "PhanLoaiSinhHoc",
    }
    matched_group_key = ""
    matched_crop_key = ""
    matched_crop_keys: list[str] = []
    matched_crop_name = ""
    has_non_group_anchor = False
    _corpus_scope_places = {"việt nam", "toàn quốc", "cả nước", "trong nước"}
    for ent in entities or ():
        lbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
        if not lbl:
            nhan_list = [
                str(x).strip()
                for x in (ent.get("nhan") or [])
                if str(x).strip() and str(x).strip() not in {"ThucTheCayTrong", "KhaiNiemMien"}
            ]
            lbl = nhan_list[0] if nhan_list else ""
        ek = str(ent.get("entity_key") or "").strip()
        nm = str(ent.get("ten") or ent.get("ten_chinh") or "").strip()
        if not ek or not lbl:
            continue
        if lbl == "NhomCay" and not matched_group_key:
            matched_group_key = ek
        elif lbl == "CayTrong":
            if ek not in matched_crop_keys:
                matched_crop_keys.append(ek)
            if not matched_crop_key:
                matched_crop_key = ek
                matched_crop_name = nm
        elif lbl in non_group_anchor_labels:
            nm_n = norm_vi_key(nm)
            # Generic umbrella SauBenh nodes (e.g. "Sâu", "Bệnh", "Sâu bệnh") are category words,
            # NOT specific pest anchors — they must NOT block pest_disease_ranking.
            if lbl == "SauBenh" and nm_n in _GENERIC_SAUBENH_NAMES:
                continue
            # Country/corpus-scope DiaDanh must not abort global pest/material/taxonomy rankings.
            if lbl == "DiaDanh" and nm_n in _corpus_scope_places:
                continue
            # Metric-colliding nutrient/part/trait nodes (e.g. "protein", "đạm", "đường", "dầu")
            # must NOT abort quantitative extrema routing.
            if quant_extrema_hit is not None and lbl in {"HoatChatDuongChat", "BoPhanCay", "TinhTrang"} and nm_n in _METRIC_COLLISION_WORDS:
                continue
            # Mention-only PhanNhomGiong nodes (0 facts, no dedicated page) must not block extrema or crop ranking.
            if lbl == "PhanNhomGiong" and not bool(ent.get("has_dedicated_page")) and int(ent.get("fact_count") or 0) == 0:
                continue
            # Trait-naming variety subgroups (e.g. "giống lúa dài ngày") must NOT abort extrema ranking
            if (
                quant_extrema_hit is not None
                and quant_extrema_hit[0] == "thoi_gian_sinh_truong"
                and lbl == "PhanNhomGiong"
                and any(k in nm_n for k in ("dài ngày", "ngắn ngày", "trung ngày"))
            ):
                continue
            has_non_group_anchor = True
            if not specific_hint:
                specific_hint = nm

    effective_group_hint = matched_group_key or _detect_crop_group_hint(qn)

    if has_non_group_anchor or len(matched_crop_keys) >= 2:
        return GlobalAnalyticalIntent(kind="thematic_community", target_entity_hint=specific_hint)

    has_explicit_pest_early = bool(_PEST_DISEASE_GLOBAL_RE.search(qn))
    if matched_crop_key:
        if quant_extrema_hit is not None:
            metric, want_min = quant_extrema_hit
            return GlobalAnalyticalIntent(
                kind="quantitative_extrema",
                metric_focus=metric,
                want_min=want_min,
                target_crop_key=matched_crop_key,
                target_entity_hint=matched_crop_name,
            )
        _is_multi_facet_crop_overview = bool(
            re.search(
                r"(?:tổng\s+hợp|bức\s+tranh\s+đa\s+trang|các\s+giống\s+tiêu\s+biểu|"
                r"chỉ\s+tiêu\s+sinh\s+trưởng|khuyến\s+cáo\s+canh\s+tác|kỹ\s+thuật\s+canh\s+tác)",
                qn,
            )
        )
        _has_single_crop_pest_rank_cue = bool(
            is_subj_sup
            or re.search(r"\b(?:nhất|phổ\s+biến|thường\s+gặp|nguy\s+hiểm|nghiêm\s+trọng|xếp\s+hạng|top\s*\d*)\b", qn)
        )
        if has_explicit_pest_early and _has_single_crop_pest_rank_cue and not _is_multi_facet_crop_overview:
            if _BOTH_PEST_AND_DISEASE_RE.search(qn):
                sub_f_c = "all"
            elif _DISEASE_ONLY_RE.search(qn) and not _PEST_ONLY_RE.search(qn):
                sub_f_c = "disease_only"
            elif _PEST_ONLY_RE.search(qn) and not _DISEASE_ONLY_RE.search(qn):
                sub_f_c = "pest_only"
            else:
                sub_f_c = "all"
            return GlobalAnalyticalIntent(
                kind="pest_disease_ranking",
                sub_filter=sub_f_c,
                is_subjective_superlative=is_subj_sup,
                metric_focus="danger_severity" if is_subj_sup else "prevalence",
                target_crop_key=matched_crop_key,
                target_entity_hint=matched_crop_name,
            )
        return GlobalAnalyticalIntent(
            kind="thematic_community",
            target_entity_hint=specific_hint or matched_crop_name,
        )

    sem_intents = classify_query_intents_semantic(raw) if not specific_hint else set()
    sem_aspects = {a for a, _sc in detect_query_aspects_semantic(raw)} if not specific_hint else set()
    has_explicit_tax = bool(_TAXONOMY_RANK_RE.search(qn))
    has_explicit_mat = bool(_MATERIAL_RANK_RE.search(qn))
    has_explicit_author = bool(_AUTHOR_RANK_RE.search(qn))
    has_explicit_pest = bool(_PEST_DISEASE_GLOBAL_RE.search(qn))

    # 1) Nếu hỏi rõ ràng về các nhóm cây trồng / cấu trúc tổng quan WikiCrop -> crop_groups_overview
    _has_specific_group_ent = bool(effective_group_hint) or any(
        str(e.get("label") or "") == "NhomCay" for e in (entities or ())
    )
    _asks_metric_synthesis = bool(
        re.search(r"\b(?:năng\s+suất|sinh\s+trưởng|phẩm\s+chất|kháng\s+bệnh)\b", qn)
    )
    if (
        _CROP_GROUP_OVERVIEW_RE.search(qn)
        and not has_explicit_pest
        and not has_explicit_mat
        and not has_explicit_tax
        and not specific_hint
        and not _has_specific_group_ent
        and not _asks_metric_synthesis
    ):
        return GlobalAnalyticalIntent(kind="crop_groups_overview")

    # 2) Xếp hạng bệnh / sâu hại trên toàn kho (hoặc lọc theo NhomCay)
    has_pest_signal = has_explicit_pest or (
        not (has_explicit_tax or has_explicit_mat or has_explicit_author)
        and "pest_damage" in sem_intents
        and "broad_overview" in sem_intents
    )
    if has_pest_signal and (_GLOBAL_RANK_OR_LIST_RE.search(qn) or is_subj_sup) and not specific_hint:
        if _BOTH_PEST_AND_DISEASE_RE.search(qn):
            sub_f = "all"
        elif _DISEASE_ONLY_RE.search(qn) and not _PEST_ONLY_RE.search(qn):
            sub_f = "disease_only"
        elif _PEST_ONLY_RE.search(qn) and not _DISEASE_ONLY_RE.search(qn):
            sub_f = "pest_only"
        else:
            sub_f = "all"
        return GlobalAnalyticalIntent(
            kind="pest_disease_ranking",
            sub_filter=sub_f,
            is_subjective_superlative=is_subj_sup,
            metric_focus="danger_severity" if is_subj_sup else "prevalence",
            crop_group_hint=effective_group_hint,
        )

    # 3) Hoạt chất / thuốc BVTV / vật tư dùng nhiều nhất
    _asks_product_composition = bool(
        re.search(
            r"(?:chứa|gồm|thành\s+phần).{0,25}hoạt\s+chất|hoạt\s+chất\s+(?:gì|nào|chính\s+nào)",
            qn,
        )
    )
    has_material_signal = has_explicit_mat or (
        not (has_explicit_tax or has_explicit_author or has_explicit_pest)
        and "pesticide_treatment" in sem_intents
        and "broad_overview" in sem_intents
    )
    if (
        has_material_signal
        and (_GLOBAL_RANK_OR_LIST_RE.search(qn) or is_subj_sup)
        and not specific_hint
        and not _asks_product_composition
    ):
        return GlobalAnalyticalIntent(
            kind="material_ranking",
            is_subjective_superlative=is_subj_sup,
            crop_group_hint=effective_group_hint,
        )

    # 4b) Cây trồng nào có nhiều giống nhất toàn kho (ưu tiên trên taxonomy_ranking tránh bị aspect taxonomy chiếm quyền)
    if _CROP_VARIETY_RANK_RE.search(qn) and not specific_hint and not has_explicit_tax and not has_explicit_author:
        return GlobalAnalyticalIntent(kind="crop_variety_ranking", crop_group_hint=effective_group_hint)

    # 4) Họ / bộ / chi có nhiều cây trồng/giống nhất
    has_tax_signal = has_explicit_tax or (
        not (specific_hint or has_explicit_mat or has_explicit_author or has_explicit_pest)
        and "taxonomy" in sem_aspects
        and "broad_overview" in sem_intents
    )
    if (
        has_tax_signal
        and not specific_hint
        and (_GLOBAL_RANK_OR_LIST_RE.search(qn) or "những họ" in qn or "các họ" in qn or "những bộ" in qn or "các bộ" in qn)
    ):
        rank_filter = "ho"
        if "chi nào" in qn or "các chi" in qn or "những chi" in qn:
            rank_filter = "chi"
        elif "bộ nào" in qn or "các bộ" in qn or "những bộ" in qn:
            rank_filter = "bo"
        elif "loài nào" in qn:
            rank_filter = "loai"
        return GlobalAnalyticalIntent(kind="taxonomy_ranking", sub_filter=rank_filter)

    # 5) Tác giả / đơn vị chọn tạo hoặc vùng/địa danh có nhiều giống nhất
    has_author_signal = has_explicit_author or (
        not (specific_hint or has_explicit_tax or has_explicit_mat or has_explicit_pest)
        and "origin_author" in sem_aspects
        and "broad_overview" in sem_intents
    )
    if has_author_signal and _GLOBAL_RANK_OR_LIST_RE.search(qn):
        return GlobalAnalyticalIntent(kind="author_origin_ranking", sub_filter="author")
    if _LOCATION_RANK_RE.search(qn) and _GLOBAL_RANK_OR_LIST_RE.search(qn):
        return GlobalAnalyticalIntent(kind="author_origin_ranking", sub_filter="location")

    # 6) Cực trị định lượng toàn kho (hoặc lọc theo NhomCay)
    if quant_extrema_hit is not None and not specific_hint:
        metric, want_min = quant_extrema_hit
        return GlobalAnalyticalIntent(
            kind="quantitative_extrema",
            metric_focus=metric,
            want_min=want_min,
            crop_group_hint=effective_group_hint,
        )

    # 7) Định tuyến ngữ nghĩa cho câu hỏi liệt kê / tổng quan toàn bộ cây trồng trong hệ thống (không whitelist)
    if (
        "broad_overview" in sem_intents
        and not specific_hint
        and not _has_specific_group_ent
        and not has_explicit_pest
        and not has_explicit_mat
        and not has_explicit_tax
        and not has_explicit_author
        and not _CROP_VARIETY_RANK_RE.search(qn)
        and quant_extrema_hit is None
        and "global_multi_page" not in sem_intents
    ):
        intent_scores, _used_d = _score_groups(raw, "query_intents", top_k=2, use_r2=True)
        sc_broad = float(intent_scores.get("broad_overview", 0.0))
        sc_max = max((float(v) for v in intent_scores.values()), default=0.0)
        if intent_scores and sc_broad >= sc_max - 0.05:
            return GlobalAnalyticalIntent(kind="crop_groups_overview")

    return GlobalAnalyticalIntent(kind="thematic_community", target_entity_hint=specific_hint)


def _compute_pareto_frontier(
    items: list[dict[str, Any]],
    dims: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Tính tập biên Pareto (Skyline) không bị trội trên các trục đo lường dương."""
    if not items:
        return []
    frontier: list[dict[str, Any]] = []
    for a in items:
        va = tuple(float(a.get(d, 0) or 0) for d in dims)
        dominated = False
        for b in items:
            if b is a:
                continue
            vb = tuple(float(b.get(d, 0) or 0) for d in dims)
            if all(x >= y for x, y in zip(vb, va)) and any(x > y for x, y in zip(vb, va)):
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    return frontier


def _trim_quote(text: str, max_len: int = 190) -> str:
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) <= max_len:
        return s
    cut = s[: max_len + 1].rfind(" ")
    return (s[:cut] if cut > 40 else s[:max_len]).strip(" ,;") + "…"


def _extract_severity_evidence_for_term(
    term_norm: str,
    quotes_pool: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Lọc các trích dẫn nguồn nhắc trực tiếp đối tượng kèm mô tả mức độ nghiêm trọng/thiệt hại."""
    hits: list[dict[str, str]] = []
    seen_q: set[str] = set()
    short_term = re.sub(r"^(?:bệnh|sâu|rầy|rệp|bọ|nhện|nấm)\s+", "", term_norm).strip()
    pats = [re.compile(rf"(?<!\w){re.escape(term_norm)}(?!\w)")]
    if len(short_term) >= 4 and len(short_term.split()) >= 2 and short_term != term_norm:
        pats.append(re.compile(rf"(?<!\w){re.escape(short_term)}(?!\w)"))
    for qobj in quotes_pool:
        qtxt = str(qobj.get("quote") or "").strip()
        if not qtxt or not _SEVERITY_KW_RE.search(qtxt):
            continue
        # Bỏ qua mảnh bảng Wikipedia dạng "STT: 16 | Tên giống..." khi trích dẫn mức độ nghiêm trọng
        if re.match(r"^STT\s*:\s*\d+\b", qtxt, re.IGNORECASE):
            continue
        qn = norm_vi_key(qtxt)
        if not any(p.search(qn) for p in pats):
            continue
        sig = qn[:80]
        if sig in seen_q:
            continue
        seen_q.add(sig)
        hits.append({
            "unit_id": str(qobj.get("unit_id") or ""),
            "page_title": str(qobj.get("page_title") or ""),
            "quote": _trim_quote(qtxt, 190),
        })
        if len(hits) >= 4:
            break
    return hits


def _build_pest_disease_response(
    candidates: list[dict[str, Any]],
    *,
    intent: GlobalAnalyticalIntent,
    limit: int,
    page_count: int | None = None,
) -> dict[str, Any]:
    """Tạo câu trả lời trung thực nhận thức (Pareto Skyline + Rank-Certificate) cho xếp hạng bệnh/sâu."""
    sub_f = intent.sub_filter
    if sub_f == "disease_only":
        filtered = [c for c in candidates if c["kind"] == "disease"]
        target_noun = "bệnh hại"
    elif sub_f == "pest_only":
        filtered = [c for c in candidates if c["kind"] == "pest"]
        target_noun = "sâu hại / côn trùng"
    else:
        filtered = [c for c in candidates if c["kind"] in {"disease", "pest"}] or candidates
        target_noun = "sâu bệnh hại"

    if not filtered:
        return {
            "intent_kind": intent.kind,
            "sub_filter": sub_f,
            "is_subjective_superlative": intent.is_subjective_superlative,
            "methodology_note": "Không có dữ liệu phù hợp trong kho tri thức.",
            "rank_certificate": {"epistemic_verdict": "underdetermined", "pareto_leaders": []},
            "summary_paragraphs": [f"Không tìm thấy dữ liệu {target_noun} hợp lệ trong WikiCrop."],
            "key_specs": [],
            "ranked_items": [],
            "entities": [],
            "facts": [],
            "relationships": [],
            "citations": [],
            "source_unit_ids": [],
        }

    # Chấm điểm sắp xếp hiển thị minh bạch (không tuyên bố là thang độc lực sinh học)
    for it in filtered:
        it["severity_mentions_count"] = len(it.get("severity_quotes") or [])
        it["display_name"] = normalize_display_name(it["ten"])
        if intent.is_subjective_superlative:
            it["display_score"] = (
                it["host_crop_count"] * 2.0
                + it["host_variety_count"] * 0.6
                + it["severity_mentions_count"] * 3.0
                + min(it["guidance_count"], 15) * 0.35
            )
        else:
            it["display_score"] = (
                it["host_crop_count"] * 2.5
                + it["host_variety_count"] * 0.8
                + min(it["guidance_count"], 15) * 0.3
            )

    if intent.is_subjective_superlative:
        filtered.sort(
            key=lambda x: (
                -float(x["display_score"]),
                -int(x["host_crop_count"]),
                -int(x["severity_mentions_count"]),
                -int(x["host_variety_count"]),
                x["display_name"],
            )
        )
    else:
        filtered.sort(
            key=lambda x: (
                -int(x["host_crop_count"]),
                -int(x["host_variety_count"]),
                -int(x["severity_mentions_count"]),
                -float(x["display_score"]),
                x["display_name"],
            )
        )
    top_items = filtered[:limit]
    pareto_dims = ("host_crop_count", "host_variety_count", "severity_mentions_count")
    frontier = _compute_pareto_frontier(filtered[: max(limit * 2, 25)], pareto_dims)
    frontier_keys = {it["entity_key"] for it in frontier}
    for it in top_items:
        it["is_pareto_optimal"] = it["entity_key"] in frontier_keys

    top_by_crop = max(filtered, key=lambda x: (x["host_crop_count"], x["host_variety_count"]))
    top_by_sev = max(filtered, key=lambda x: (x["severity_mentions_count"], x["host_crop_count"]))
    top_by_var = max(filtered, key=lambda x: (x["host_variety_count"], x["host_crop_count"]))

    if len(frontier) == 1 and top_by_crop["severity_mentions_count"] > 0:
        verdict = "robustly_dominant"
    elif len(frontier) >= 2:
        verdict = "conditional_superlative"
    else:
        verdict = "underdetermined"

    top_names_summary = "; ".join(
        f"{it['display_name']} ({it['host_crop_count']} loài cây"
        + (f", {it['host_variety_count']} giống" if it["host_variety_count"] else "")
        + (f", {it['severity_mentions_count']} trích dẫn mức nặng" if it["severity_mentions_count"] else "")
        + ")"
        for it in top_items[:5]
    )

    group_label_map: dict[str, str] = {}
    for gk, ph in _CROP_GROUP_HINTS:
        group_label_map.setdefault(gk, ph)
    if intent.target_crop_key and intent.target_entity_hint:
        scope_phrase = f" trên cây {intent.target_entity_hint}"
    elif intent.crop_group_hint in group_label_map:
        scope_phrase = f" trên nhóm {group_label_map[intent.crop_group_hint]}"
    else:
        scope_phrase = ""
    paras: list[str] = []
    if intent.is_subjective_superlative:
        paras.append(
            f"Trong kho tri thức WikiCrop không có một thang điểm định lượng duy nhất để kết luận tuyệt đối 1 {target_noun} \"nguy hiểm nhất\"{scope_phrase or ' cho mọi cây trồng'}. "
            f"Xét theo các chỉ tiêu đo được trực tiếp từ đồ thị — (1) phạm vi ký chủ (số loài cây và giống bị hại) và (2) số trích dẫn tài liệu gốc mô tả trực tiếp mức độ nghiêm trọng/thiệt hại nặng — "
            f"các {target_noun} nổi bật nhất{scope_phrase} gồm: {top_names_summary}."
        )
        if verdict == "conditional_superlative":
            axis_bits = [
                f"rộng nhất theo số loài cây bị hại là {top_by_crop['display_name']} ({top_by_crop['host_crop_count']} loài)"
            ]
            if top_by_var["entity_key"] != top_by_crop["entity_key"] and top_by_var["host_variety_count"] > 0:
                axis_bits.append(
                    f"ghi nhận trên nhiều giống nhất là {top_by_var['display_name']} ({top_by_var['host_variety_count']} giống)"
                )
            if top_by_sev["severity_mentions_count"] > 0:
                axis_bits.append(
                    f"có nhiều trích dẫn mô tả thiệt hại nặng nhất trong nguồn là {top_by_sev['display_name']} ({top_by_sev['severity_mentions_count']} trích dẫn)"
                )
            paras.append(
                "Tùy tiêu chí ưu tiên: " + "; ".join(axis_bits) + "."
            )
    else:
        max_crops = int(top_items[0]["host_crop_count"]) if top_items else 0
        tied_leaders = [
            it["display_name"]
            for it in top_items
            if int(it["host_crop_count"]) == max_crops
        ]
        if len(tied_leaders) >= 2 and max_crops > 0:
            paras.append(
                f"Xét theo số loài cây trồng bị hại trong WikiCrop{scope_phrase}, hiện có {len(tied_leaders)} {target_noun} đồng hạng cao nhất ({max_crops} loài cây): {', '.join(tied_leaders)}. "
                f"Chi tiết các {target_noun} phổ biến nhất (xếp theo số loài cây trồng, sau đó là số giống bị hại) gồm: {top_names_summary}."
            )
        else:
            paras.append(
                f"Theo thống kê toàn đồ thị WikiCrop (loại trừ dữ liệu cách ly), các {target_noun} phổ biến nhất{scope_phrase} xét theo số loài cây trồng và giống bị hại gồm: {top_names_summary}."
            )

    # Thêm trích dẫn mức độ nghiêm trọng thực tế từ nguồn cho top items
    sev_lines: list[str] = []
    for it in top_items[:4]:
        sq_list = it.get("severity_quotes") or []
        if sq_list:
            q0 = sq_list[0]
            src_lbl = f" ({q0['page_title']})" if q0.get("page_title") else ""
            sev_lines.append(f"{it['display_name']}{src_lbl}: “{q0['quote']}”")
    if sev_lines:
        paras.append("Dẫn chứng mô tả mức độ gây hại trong tài liệu gốc: " + " | ".join(sev_lines[:2]))

    corpus_scope_label = (
        f"{page_count} trang WikiCrop" if (page_count is not None and page_count > 0) else "kho tài liệu WikiCrop"
    )
    paras.append(
        f"Lưu ý phương pháp luận (giả định thế giới mở): số liệu phản ánh mức độ ghi nhận trong {corpus_scope_label} (các cây kinh tế lớn như Lúa, Dừa, Ngô có mật độ tài liệu cao hơn). "
        "Số hướng dẫn đặc trị cao không đồng nghĩa độc lực sinh học cao hơn, và việc chưa ghi nhận hướng dẫn trị bệnh (0) không có nghĩa là bệnh ít nguy hiểm."
    )

    specs: list[dict[str, str]] = []
    entities_out: list[dict[str, Any]] = []
    rels_out: list[dict[str, Any]] = []
    seen_rels: set[tuple[str, str, str]] = set()
    cits_out: list[dict[str, str]] = []
    src_uids: list[str] = []
    seen_uids: set[str] = set()
    seen_cits: set[str] = set()
    facts_out: list[dict[str, Any]] = []

    for rank_idx, it in enumerate(top_items, start=1):
        hosts_txt = ", ".join((it.get("sample_hosts") or [])[:5])
        parts_val = [f"{it['host_crop_count']} loài cây"]
        if it["host_variety_count"]:
            parts_val.append(f"{it['host_variety_count']} giống")
        if it["guidance_count"]:
            parts_val.append(f"{it['guidance_count']} hướng dẫn đặc trị")
        if it["severity_mentions_count"]:
            parts_val.append(f"{it['severity_mentions_count']} dẫn chứng mức nặng")
        if hosts_txt:
            parts_val.append(f"Gây hại trên: {hosts_txt}")
        if it.get("severity_quotes"):
            parts_val.append(f"Nguồn: “{it['severity_quotes'][0]['quote']}”")
        specs.append({
            "subject": f"#{rank_idx} {it['display_name']}",
            "label": "Phạm vi gây hại & Dẫn chứng",
            "value": " · ".join(parts_val[:4]) + (" — " + " · ".join(parts_val[4:]) if len(parts_val) > 4 else ""),
        })
        entities_out.append({
            "entity_key": it["entity_key"],
            "label": "SauBenh",
            "ten": it["display_name"],
            "cach_goi": [],
            "match_score": round(float(it["display_score"]), 3),
            "exact_match": True,
        })
        for sr in it.get("sample_rels") or []:
            if not isinstance(sr, dict):
                continue
            sk_s = str(sr.get("src_key") or "").strip()
            rt_s = str(sr.get("rel_type") or "").strip()
            dk_s = str(sr.get("dst_key") or "").strip()
            if not sk_s or not dk_s or not rt_s:
                continue
            sig_s = (sk_s, rt_s, dk_s)
            if sig_s in seen_rels:
                continue
            seen_rels.add(sig_s)
            rels_out.append(sr)
        for qobj in [*(it.get("severity_quotes") or []), *(it.get("evidence_quotes") or [])]:
            uid = str(qobj.get("unit_id") or "").strip()
            if not uid:
                continue
            if uid not in seen_uids:
                seen_uids.add(uid)
                src_uids.append(uid)
            if uid not in seen_cits and len(cits_out) < 10:
                seen_cits.add(uid)
                cits_out.append({
                    "source_id": uid,
                    "page_title": str(qobj.get("page_title") or it["display_name"]),
                    "quote": _trim_quote(str(qobj.get("quote") or ""), 220),
                })
        facts_out.extend((it.get("sample_facts") or [])[:1])

    rank_cert = {
        "epistemic_verdict": verdict,
        "target_filter": sub_f,
        "total_candidates_evaluated": len(filtered),
        "pareto_dimensions": list(pareto_dims),
        "pareto_leaders": [it["display_name"] for it in frontier[:6]],
        "missing_vs_zero_note": "OWA: 0 hướng dẫn đặc trị hoặc 0 trích dẫn mức nặng có nghĩa là chưa ghi nhận trong corpus, không phải an toàn.",
        "exposure_bias_note": "Cây trồng kinh tế lớn có số lượng tài liệu cao hơn nên số lần ghi nhận bệnh nghiêng về các cây này.",
        "treatment_footprint_note": "guidance_count chỉ mang tính tham khảo mức độ phổ biến của tài liệu phòng trừ, không quy đổi tuyến tính sang độc lực.",
        "prohibited_claims": ["điểm nguy hiểm tuyệt đối /10", "% thiệt hại toàn quốc không có trong nguồn"],
    }

    return {
        "intent_kind": intent.kind,
        "sub_filter": sub_f,
        "is_subjective_superlative": intent.is_subjective_superlative,
        "methodology_note": (
            f"Xếp hạng đa tiêu chí Pareto trên {len(filtered)} {target_noun} hợp lệ (đã lọc dữ liệu cách ly)."
        ),
        "rank_certificate": rank_cert,
        "summary_paragraphs": paras,
        "key_specs": specs,
        "ranked_items": [
            {
                "entity_key": it["entity_key"],
                "label": "SauBenh",
                "ten": it["display_name"],
                "kind": it["kind"],
                "host_crop_count": it["host_crop_count"],
                "host_variety_count": it["host_variety_count"],
                "guidance_count": it["guidance_count"],
                "severity_mentions_count": it["severity_mentions_count"],
                "is_pareto_optimal": it["is_pareto_optimal"],
                "sample_hosts": it.get("sample_hosts") or [],
                "severity_quotes": it.get("severity_quotes") or [],
            }
            for it in top_items
        ],
        "entities": entities_out,
        "facts": facts_out,
        "relationships": rels_out,
        "citations": cits_out,
        "source_unit_ids": src_uids[:20],
    }


def _build_simple_ranking_response(
    *,
    intent: GlobalAnalyticalIntent,
    heading_plural: str,
    metric_label: str,
    rows: list[dict[str, Any]],
    limit: int,
    extra_note: str = "",
) -> dict[str, Any]:
    """Tạo phản hồi chuẩn hóa cho material_ranking / taxonomy_ranking / author_origin_ranking."""
    top = rows[:limit]
    if not top:
        return {
            "intent_kind": intent.kind,
            "sub_filter": intent.sub_filter,
            "is_subjective_superlative": intent.is_subjective_superlative,
            "methodology_note": f"Không tìm thấy dữ liệu cho nhóm {heading_plural}.",
            "rank_certificate": {"epistemic_verdict": "underdetermined", "pareto_leaders": []},
            "summary_paragraphs": [f"Không tìm thấy dữ liệu {heading_plural} hợp lệ trong WikiCrop."],
            "key_specs": [],
            "ranked_items": [],
            "entities": [],
            "facts": [],
            "relationships": [],
            "citations": [],
            "source_unit_ids": [],
        }

    top_str = "; ".join(f"{r['ten']} ({r['count']} {r['unit_label']})" for r in top[:5])
    paras = [f"Theo thống kê toàn đồ thị WikiCrop (loại trừ dữ liệu cách ly), các {heading_plural} nổi bật nhất gồm: {top_str}."]
    if intent.kind == "author_origin_ranking" and top[0].get("samples"):
        lead_samples = [str(s).strip() for s in (top[0].get("samples") or []) if str(s).strip()][:15]
        if lead_samples:
            tail_s = "..." if int(top[0].get("count") or 0) > len(lead_samples) else "."
            paras.append(
                f"Các giống/cây tiêu biểu ghi nhận của {top[0]['ten']} gồm: {', '.join(lead_samples)}{tail_s}"
            )
    if any(r.get("warning") for r in top):
        warn_names = ", ".join(r["ten"] for r in top if r.get("warning"))
        paras.append(f"Lưu ý an toàn pháp lý: một số mục ({warn_names}) có gắn cờ hoạt chất/sản phẩm đã bị cấm hoặc rút khỏi danh mục sử dụng tại Việt Nam trong tài liệu nguồn — tuyệt đối không khuyến cáo sử dụng.")
    if extra_note:
        paras.append(extra_note)

    specs: list[dict[str, str]] = []
    ents: list[dict[str, Any]] = []
    rels_out: list[dict[str, Any]] = []
    seen_rels: set[tuple[str, str, str]] = set()
    cits: list[dict[str, str]] = []
    uids: list[str] = []
    seen_u: set[str] = set()
    for idx, r in enumerate(top, start=1):
        val = f"{r['count']} {r['unit_label']}"
        if r.get("samples"):
            val += f" — Tiêu biểu: {', '.join(r['samples'][:5])}"
        if r.get("warning"):
            val += f" · {r['warning']}"
        specs.append({
            "subject": f"#{idx} {r['ten']}",
            "label": metric_label,
            "value": val,
        })
        ents.append({
            "entity_key": r["entity_key"],
            "label": r["label"],
            "ten": r["ten"],
            "cach_goi": [],
            "match_score": float(r["count"]),
            "exact_match": True,
        })
        for sr in r.get("sample_rels") or []:
            if not isinstance(sr, dict):
                continue
            sk_s = str(sr.get("src_key") or "").strip()
            rt_s = str(sr.get("rel_type") or "").strip()
            dk_s = str(sr.get("dst_key") or "").strip()
            if not sk_s or not dk_s or not rt_s:
                continue
            sig_s = (sk_s, rt_s, dk_s)
            if sig_s in seen_rels:
                continue
            seen_rels.add(sig_s)
            rels_out.append(sr)
        for ev in r.get("evidence") or []:
            uid = str(ev.get("unit_id") or "").strip()
            if uid and uid not in seen_u:
                seen_u.add(uid)
                uids.append(uid)
                if len(cits) < 10:
                    cits.append({
                        "source_id": uid,
                        "page_title": str(ev.get("page_title") or r["ten"]),
                        "quote": _trim_quote(str(ev.get("quote") or ""), 200),
                    })
    return {
        "intent_kind": intent.kind,
        "sub_filter": intent.sub_filter,
        "is_subjective_superlative": intent.is_subjective_superlative,
        "methodology_note": f"Xếp hạng trực tiếp trên đồ thị tri thức ({len(rows)} mục hợp lệ).",
        "rank_certificate": {
            "epistemic_verdict": "robustly_dominant" if (len(top) == 1 or top[0]["count"] > top[1]["count"]) else "conditional_superlative",
            "pareto_leaders": [r["ten"] for r in top[:3]],
        },
        "summary_paragraphs": paras,
        "key_specs": specs,
        "ranked_items": top,
        "entities": ents,
        "facts": [],
        "relationships": rels_out,
        "citations": cits,
        "source_unit_ids": uids[:20],
    }


def _collect_local_severity_pool(index: Any) -> list[dict[str, str]]:
    """Thu thập tập trích dẫn nguồn có từ khóa nghiêm trọng từ index cục bộ (cached)."""
    cached = getattr(index, "_severity_quote_pool", None)
    if isinstance(cached, list):
        return cached
    pool: list[dict[str, str]] = []
    for u in getattr(index, "text_units", []) or []:
        if not is_safe_text_unit(u):
            continue
        txt = str(u.get("clean_text") or "")
        if not txt or not _SEVERITY_KW_RE.search(txt):
            continue
        uid = str(u.get("unit_id") or "")
        ptitle = str(u.get("page_title") or "")
        for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
            s = sent.strip()
            if len(s) >= 15 and _SEVERITY_KW_RE.search(s):
                pool.append({"unit_id": uid, "page_title": ptitle, "quote": s})
    try:
        index._severity_quote_pool = pool
    except AttributeError:
        pass
    return pool


def execute_global_analytics_local(
    index: Any,
    intent: GlobalAnalyticalIntent,
    query: str,
    *,
    limit: int = 10,
) -> dict[str, Any] | None:
    """Thực thi truy vấn phân tích toàn kho trên LocalGraphRAGIndex (JSONL)."""
    if intent.kind == "thematic_community":
        return None

    entities = [
        e for e in (getattr(index, "entities", []) or [])
        if isinstance(e, dict) and is_safe_entity(e)
    ]
    rels = [
        r for r in (getattr(index, "relationships", []) or [])
        if isinstance(r, dict) and is_safe_rel(r)
    ]
    facts = [
        f for f in (getattr(index, "facts", []) or [])
        if isinstance(f, dict) and is_safe_fact(f)
    ]
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}

    # Bản đồ giống -> cây cha (BAO_GOM)
    var_to_crop: dict[str, str] = {}
    for r in rels:
        if r.get("rel_type") == "BAO_GOM" and str(r.get("src_key") or "").startswith(("crop:", "caytrong:")) and str(r.get("dst_key") or "").startswith(("variety:", "giongcay:")):
            var_to_crop.setdefault(str(r["dst_key"]), str(r["src_key"]))

    if intent.kind == "pest_disease_ranking":
        sev_pool = _collect_local_severity_pool(index)
        allowed_host_keys: set[str] | None = None
        if intent.target_crop_key:
            allowed_host_keys = _collect_local_scope_keys(
                rels, [intent.target_crop_key], max_depth=2, allow_subgroup_hops=False
            )
            _allowed_page_titles = {
                norm_vi_key(str((ent_by_key.get(hk) or {}).get("ten") or ""))
                for hk in allowed_host_keys
            } - {""}
            sev_pool = [
                sq for sq in sev_pool
                if norm_vi_key(str(sq.get("page_title") or "")) in _allowed_page_titles
                or any(
                    len(pt_n) >= 3 and re.search(rf"(?<!\w){re.escape(pt_n)}(?!\w)", norm_vi_key(str(sq.get("page_title") or "")))
                    for pt_n in _allowed_page_titles
                )
            ]
        elif intent.crop_group_hint:
            allowed_host_keys = _collect_local_scope_keys(rels, [intent.crop_group_hint], max_depth=3)
        by_sb: dict[str, dict[str, Any]] = {}

        def _ensure_sb(key: str, raw_name: str) -> dict[str, Any]:
            rec = by_sb.get(key)
            if rec is None:
                rec = {
                    "entity_key": key,
                    "ten": raw_name,
                    "kind": classify_saubenh_kind(raw_name),
                    "crops": set(),
                    "varieties": set(),
                    "host_names": [],
                    "host_names_seen": set(),
                    "guidance_ids": set(),
                    "sample_rels": [],
                    "sample_rels_seen": set(),
                    "sample_facts": [],
                    "evidence_quotes": [],
                }
                by_sb[key] = rec
            return rec

        for r in rels:
            if r.get("rel_type") != "BI_HAI_BOI":
                continue
            props = r.get("props") or {}
            if props.get("source_quarantined") or r.get("source_quarantined") or props.get("inferred_page_context") or r.get("inferred_page_context"):
                continue
            if r.get("dst_label") != "SauBenh" and not str(r.get("dst_key") or "").startswith("saubenh:"):
                continue
            sk = str(r.get("src_key") or "")
            if allowed_host_keys is not None and sk not in allowed_host_keys:
                continue
            sb_key = str(r.get("dst_key") or "")
            sb_name = str(r.get("dst_name") or (ent_by_key.get(sb_key) or {}).get("ten") or sb_key)
            rec = _ensure_sb(sb_key, sb_name)
            sk = str(r.get("src_key") or "")
            sl = str(r.get("src_label") or "")
            sname = str(r.get("src_name") or (ent_by_key.get(sk) or {}).get("ten") or "")
            edge_src_key = sk
            edge_src_name = sname
            edge_src_labels = [sl] if sl else []
            if sl == "CayTrong" or sk.startswith(("crop:", "caytrong:")):
                rec["crops"].add(sk)
                if sname and sname not in rec["host_names_seen"]:
                    rec["host_names_seen"].add(sname)
                    rec["host_names"].append(sname)
                edge_src_labels = ["CayTrong"]
            elif sl == "GiongCay" or sk.startswith(("variety:", "giongcay:")):
                rec["varieties"].add(sk)
                parent_ck = var_to_crop.get(sk)
                if parent_ck:
                    rec["crops"].add(parent_ck)
                    pn = str((ent_by_key.get(parent_ck) or {}).get("ten") or "")
                    if pn and pn not in rec["host_names_seen"]:
                        rec["host_names_seen"].add(pn)
                        rec["host_names"].append(pn)
                    if not intent.target_crop_key:
                        edge_src_key = parent_ck
                        edge_src_name = pn or parent_ck
                        edge_src_labels = ["CayTrong"]
            rel_sig = (edge_src_key, "BI_HAI_BOI", sb_key)
            if edge_src_key and rel_sig not in rec["sample_rels_seen"]:
                rec["sample_rels_seen"].add(rel_sig)
                rec["sample_rels"].append({
                    "src_key": edge_src_key,
                    "src_name": edge_src_name,
                    "src_labels": edge_src_labels,
                    "rel_type": "BI_HAI_BOI",
                    "dst_key": sb_key,
                    "dst_name": normalize_display_name(sb_name),
                    "dst_labels": ["SauBenh"],
                })
            uid = str(r.get("unit_id") or props.get("unit_id") or "")
            q = str(r.get("quote") or props.get("quote") or "")
            if uid and q and len(rec["evidence_quotes"]) < 5:
                rec["evidence_quotes"].append({"unit_id": uid, "page_title": sname, "quote": q})

        # Kết hợp HuongDanDacTri -> DAC_TRI_CHO -> SauBenh
        sb_by_name = {norm_vi_key(v["ten"]): k for k, v in by_sb.items()}
        for f in facts:
            if f.get("fact_type") != "HuongDanDacTri" or f.get("generic_untargeted"):
                continue
            fid = str(f.get("fact_id") or "")
            sk = str(f.get("subject_key") or "")
            if allowed_host_keys is not None and sk not in allowed_host_keys:
                continue
            sname = str(f.get("subject_name") or "")
            for tp in f.get("target_pests") or []:
                tp_n = norm_vi_key(str(tp or ""))
                sb_k = sb_by_name.get(tp_n)
                if not sb_k:
                    continue
                rec = by_sb[sb_k]
                if fid:
                    rec["guidance_ids"].add(fid)
                if sk.startswith(("crop:", "caytrong:")):
                    rec["crops"].add(sk)
                elif sk.startswith(("variety:", "giongcay:")):
                    rec["varieties"].add(sk)
                    if sk in var_to_crop:
                        rec["crops"].add(var_to_crop[sk])
                if len(rec["sample_facts"]) < 2:
                    rec["sample_facts"].append(f)
                for ev in f.get("evidence") or []:
                    if isinstance(ev, dict) and ev.get("unit_id") and len(rec["evidence_quotes"]) < 6:
                        rec["evidence_quotes"].append({
                            "unit_id": str(ev["unit_id"]),
                            "page_title": str(ev.get("page_title") or sname),
                            "quote": str(ev.get("quote") or ""),
                        })

        candidates: list[dict[str, Any]] = []
        for rec in by_sb.values():
            if rec["kind"] == "other":
                continue
            combined_quotes = [*rec["evidence_quotes"], *sev_pool]
            sev_hits = _extract_severity_evidence_for_term(norm_vi_key(rec["ten"]), combined_quotes)
            candidates.append({
                "entity_key": rec["entity_key"],
                "ten": rec["ten"],
                "kind": rec["kind"],
                "host_crop_count": len(rec["crops"]),
                "host_variety_count": len(rec["varieties"]),
                "guidance_count": len(rec["guidance_ids"]),
                "sample_hosts": rec["host_names"][:6],
                "sample_rels": rec["sample_rels"],
                "sample_facts": rec["sample_facts"],
                "evidence_quotes": rec["evidence_quotes"],
                "severity_quotes": sev_hits,
            })
        page_ids_local = {
            str(u.get("page_id"))
            for u in (getattr(index, "text_units", []) or [])
            if is_safe_text_unit(u) and u.get("page_id") is not None
        }
        meta_pages = getattr(index, "page_count", None)
        dyn_page_count = int(meta_pages) if isinstance(meta_pages, int) and meta_pages > 0 else (len(page_ids_local) or None)
        return _build_pest_disease_response(candidates, intent=intent, limit=limit, page_count=dyn_page_count)

    if intent.kind == "material_ranking":
        by_mat: dict[str, dict[str, Any]] = {}
        allowed_mat_hosts = (
            _collect_local_scope_keys(rels, [intent.crop_group_hint], max_depth=3)
            if intent.crop_group_hint
            else None
        )
        mat_key_by_name: dict[str, tuple[str, str]] = {}
        for ek_m, e_m in ent_by_key.items():
            lbl_m = str(e_m.get("sub_label") or e_m.get("label") or "")
            if lbl_m in {"HoatChatDuongChat", "SanPhamVatTu"}:
                tn_m = norm_vi_key(str(e_m.get("ten") or ""))
                if tn_m and tn_m not in mat_key_by_name:
                    mat_key_by_name[tn_m] = (ek_m, lbl_m)
        for f in facts:
            if f.get("fact_type") != "HuongDanDacTri" or f.get("generic_untargeted") or f.get("source_quarantined"):
                continue
            sk = str(f.get("subject_key") or "")
            if allowed_mat_hosts is not None and sk not in allowed_mat_hosts:
                continue
            if (ent_by_key.get(sk) or {}).get("source_quarantined"):
                continue
            sname = str(f.get("subject_name") or "")
            for m in f.get("materials") or []:
                mname = str(m or "").strip()
                if not mname:
                    continue
                mk = norm_vi_key(mname)
                real_ek, real_lbl = mat_key_by_name.get(mk, (f"sanphamvattu:{mk.replace(' ', '_')}", "SanPhamVatTu"))
                rec = by_mat.setdefault(mk, {
                    "entity_key": real_ek,
                    "label": real_lbl,
                    "ten": mname,
                    "subjects": set(),
                    "pests": [],
                    "pest_seen": set(),
                    "crops": [],
                    "crop_seen": set(),
                    "warning": "",
                    "evidence": [],
                    "sample_rels": [],
                    "sample_rels_seen": set(),
                })
                if sk:
                    rec["subjects"].add(sk)
                    e_sk = sk
                    e_sname = sname or str((ent_by_key.get(sk) or {}).get("ten") or sk)
                    e_ent = ent_by_key.get(sk) or {}
                    e_lbl = str(e_ent.get("sub_label") or e_ent.get("label") or ("GiongCay" if sk.startswith(("variety:", "giongcay:")) else "CayTrong"))
                    if sk.startswith(("variety:", "giongcay:")) and sk in var_to_crop:
                        parent_ck_m = var_to_crop[sk]
                        e_sk = parent_ck_m
                        e_sname = str((ent_by_key.get(parent_ck_m) or {}).get("ten") or parent_ck_m)
                        e_lbl = "CayTrong"
                    sig_m = (e_sk, "SU_DUNG_VAT_TU", rec["entity_key"])
                    if e_sk and sig_m not in rec["sample_rels_seen"]:
                        rec["sample_rels_seen"].add(sig_m)
                        rec["sample_rels"].append({
                            "src_key": e_sk,
                            "src_name": e_sname,
                            "src_labels": [e_lbl],
                            "rel_type": "SU_DUNG_VAT_TU",
                            "dst_key": rec["entity_key"],
                            "dst_name": mname,
                            "dst_labels": [rec["label"]],
                        })
                if sname and sname not in rec["crop_seen"]:
                    rec["crop_seen"].add(sname)
                    rec["crops"].append(sname)
                for p in f.get("target_pests") or []:
                    ps = normalize_display_name(str(p or ""))
                    if ps and ps not in rec["pest_seen"]:
                        rec["pest_seen"].add(ps)
                        rec["pests"].append(ps)
                if not rec["warning"]:
                    self_banned = detect_banned_bvtv_materials([mname])
                    if self_banned:
                        rec["warning"] = format_banned_bvtv_warning({
                            "regulatory_status": "banned_or_withdrawn_vn",
                            "banned_materials": self_banned,
                        })
                for ev in f.get("evidence") or []:
                    if isinstance(ev, dict) and ev.get("unit_id") and len(rec["evidence"]) < 2:
                        rec["evidence"].append({
                            "unit_id": str(ev["unit_id"]),
                            "page_title": str(ev.get("page_title") or sname),
                            "quote": str(ev.get("quote") or ""),
                        })
        rows = sorted(
            (
                {
                    "entity_key": r["entity_key"],
                    "label": r["label"],
                    "ten": r["ten"],
                    "count": len(r["subjects"]),
                    "unit_label": "đối tượng cây/giống",
                    "samples": r["crops"][:5],
                    "warning": r["warning"],
                    "evidence": r["evidence"],
                    "sample_rels": r["sample_rels"],
                }
                for r in by_mat.values()
            ),
            key=lambda x: (-x["count"], x["ten"]),
        )
        return _build_simple_ranking_response(
            intent=intent,
            heading_plural="hoạt chất / vật tư phòng trừ",
            metric_label="Phạm vi sử dụng",
            rows=rows,
            limit=limit,
            extra_note="Số liệu tính từ các hướng dẫn đặc trị hợp lệ (:HuongDanDacTri) đã xác minh trong WikiCrop.",
        )

    if intent.kind == "taxonomy_ranking":
        # Duyệt cây phân loại từ taxon lá lên bậc được yêu cầu (mặc định họ: 'ho')
        target_rank = intent.sub_filter or "ho"
        tax_parent: dict[str, str] = {}
        for r in rels:
            if r.get("rel_type") == "BAO_GOM" and r.get("src_label") == "PhanLoaiSinhHoc" and r.get("dst_label") == "PhanLoaiSinhHoc":
                tax_parent[str(r["dst_key"])] = str(r["src_key"])

        def _ancestor_of_rank(tk: str) -> str:
            cur = tk
            visited: set[str] = set()
            while cur and cur not in visited and cur not in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                visited.add(cur)
                ent_cur = ent_by_key.get(cur) or {}
                if ent_cur.get("is_plant") is False:
                    return ""
                if str(ent_cur.get("rank") or "") == target_rank or cur.startswith(f"taxon:{target_rank}:"):
                    return cur
                cur = tax_parent.get(cur, "")
            return ""

        by_tax: dict[str, dict[str, Any]] = {}
        for r in rels:
            if r.get("rel_type") != "THUOC_PHAN_LOAI":
                continue
            sk = str(r.get("src_key") or "")
            sl = str(r.get("src_label") or "")
            if sl not in {"CayTrong", "GiongCay"}:
                continue
            anc = _ancestor_of_rank(str(r.get("dst_key") or ""))
            if not anc:
                continue
            tname = str((ent_by_key.get(anc) or {}).get("ten") or anc.split(":")[-1])
            rec = by_tax.setdefault(anc, {
                "entity_key": anc,
                "label": "PhanLoaiSinhHoc",
                "ten": tname,
                "crops": set(),
                "vars": set(),
                "samples": [],
                "sample_seen": set(),
                "evidence": [],
                "crop_rels": [],
                "crop_rels_seen": set(),
                "var_rels": [],
                "var_rels_seen": set(),
            })
            sname = str(r.get("src_name") or (ent_by_key.get(sk) or {}).get("ten") or "")
            if sl == "CayTrong":
                rec["crops"].add(sk)
                if sname and sname not in rec["sample_seen"]:
                    rec["sample_seen"].add(sname)
                    rec["samples"].append(sname)
                sig_t = (sk, "THUOC_PHAN_LOAI", anc)
                if sk and sig_t not in rec["crop_rels_seen"]:
                    rec["crop_rels_seen"].add(sig_t)
                    rec["crop_rels"].append({
                        "src_key": sk,
                        "src_name": sname or sk,
                        "src_labels": ["CayTrong"],
                        "rel_type": "THUOC_PHAN_LOAI",
                        "dst_key": anc,
                        "dst_name": tname,
                        "dst_labels": ["PhanLoaiSinhHoc"],
                    })
            else:
                rec["vars"].add(sk)
                sig_tv = (sk, "THUOC_PHAN_LOAI", anc)
                if sk and sig_tv not in rec["var_rels_seen"]:
                    rec["var_rels_seen"].add(sig_tv)
                    rec["var_rels"].append({
                        "src_key": sk,
                        "src_name": sname or sk,
                        "src_labels": ["GiongCay"],
                        "rel_type": "THUOC_PHAN_LOAI",
                        "dst_key": anc,
                        "dst_name": tname,
                        "dst_labels": ["PhanLoaiSinhHoc"],
                    })
            props = r.get("props") or {}
            uid = str(r.get("unit_id") or props.get("unit_id") or "")
            if uid and len(rec["evidence"]) < 2:
                rec["evidence"].append({
                    "unit_id": uid,
                    "page_title": sname,
                    "quote": str(r.get("quote") or props.get("quote") or ""),
                })
        rank_vi = {"ho": "họ thực vật", "chi": "chi thực vật", "bo": "bộ thực vật", "loai": "loài thực vật"}.get(target_rank, "nhóm phân loại")
        rows = sorted(
            (
                {
                    "entity_key": r["entity_key"],
                    "label": r["label"],
                    "ten": r["ten"],
                    "count": len(r["crops"]) or len(r["vars"]),
                    "unit_label": f"cây trồng ({len(r['vars'])} giống)" if r["crops"] else "giống cây",
                    "samples": r["samples"][:5],
                    "evidence": r["evidence"],
                    "sample_rels": r["crop_rels"] if r["crops"] else r["var_rels"],
                }
                for r in by_tax.values()
            ),
            key=lambda x: (-x["count"], x["ten"]),
        )
        return _build_simple_ranking_response(
            intent=intent,
            heading_plural=rank_vi,
            metric_label="Số cây / giống trực thuộc",
            rows=rows,
            limit=limit,
        )

    if intent.kind == "crop_variety_ranking":
        bao_gom_children: dict[str, set[str]] = {}
        for r in rels:
            if r.get("rel_type") == "BAO_GOM":
                sk_b = str(r.get("src_key") or "")
                dk_b = str(r.get("dst_key") or "")
                if sk_b and dk_b:
                    bao_gom_children.setdefault(sk_b, set()).add(dk_b)
        allowed_group_keys = (
            _collect_local_scope_keys(rels, [intent.crop_group_hint], max_depth=3)
            if intent.crop_group_hint
            else None
        )
        # Cross-crop guard: track direct CayTrong parents of each variety
        direct_crop_parents: dict[str, set[str]] = {}
        for sk_p, chs in bao_gom_children.items():
            sk_obj = ent_by_key.get(sk_p) or {}
            if str(sk_obj.get("label") or "") == "CayTrong" or sk_p.startswith(("crop:", "caytrong:")):
                for ch_p in chs:
                    direct_crop_parents.setdefault(ch_p, set()).add(sk_p)
        crop_rows_cv: list[dict[str, Any]] = []
        for ek_c, e_obj in ent_by_key.items():
            if e_obj.get("source_quarantined"):
                continue
            if allowed_group_keys is not None and ek_c not in allowed_group_keys:
                continue
            is_crop = str(e_obj.get("label") or "") == "CayTrong" or ek_c.startswith(("crop:", "caytrong:"))
            if not is_crop:
                continue
            seen_nodes: set[str] = {ek_c}
            frontier: set[str] = {ek_c}
            var_keys_found: set[str] = set()
            for _ in range(3):
                nxt: set[str] = set()
                for node_k in frontier:
                    for ch_k in bao_gom_children.get(node_k, ()):
                        if ch_k in seen_nodes:
                            continue
                        seen_nodes.add(ch_k)
                        ch_obj = ent_by_key.get(ch_k) or {}
                        if ch_obj.get("source_quarantined"):
                            continue
                        if str(ch_obj.get("label") or "") == "GiongCay" or ch_k.startswith(("variety:", "giongcay:")):
                            parents_of_v = direct_crop_parents.get(ch_k, set())
                            if parents_of_v and parents_of_v != {ek_c} and ek_c not in parents_of_v:
                                continue
                            var_keys_found.add(ch_k)
                        nxt.add(ch_k)
                if not nxt:
                    break
                frontier = nxt
            if not var_keys_found:
                continue
            samples_v = sorted(
                str((ent_by_key.get(vk) or {}).get("ten") or vk)
                for vk in var_keys_found
            )[:5]
            crop_name_cv = str(e_obj.get("ten") or ek_c)
            crop_rows_cv.append({
                "entity_key": ek_c,
                "label": "CayTrong",
                "ten": crop_name_cv,
                "count": len(var_keys_found),
                "unit_label": "giống cây",
                "samples": samples_v,
                "sample_rels": [
                    {
                        "src_key": ek_c,
                        "src_name": crop_name_cv,
                        "src_labels": ["CayTrong"],
                        "rel_type": "BAO_GOM",
                        "dst_key": vk,
                        "dst_name": str((ent_by_key.get(vk) or {}).get("ten") or vk),
                        "dst_labels": ["GiongCay"],
                    }
                    for vk in sorted(var_keys_found)
                ],
            })
        crop_rows_cv.sort(key=lambda x: (-x["count"], x["ten"]))
        return _build_simple_ranking_response(
            intent=intent,
            heading_plural="cây trồng theo số lượng giống",
            metric_label="Số giống trực thuộc",
            rows=crop_rows_cv,
            limit=limit,
        )

    if intent.kind == "author_origin_ranking":
        is_author = intent.sub_filter == "author"
        rel_type = "DUOC_CHON_TAO_BOI" if is_author else "THICH_NGHI_TAI"
        safe_unit_by_id: dict[str, dict[str, Any]] = {}
        for u in getattr(index, "text_units", []) or []:
            if not is_safe_text_unit(u):
                continue
            u_id = str(u.get("unit_id") or "").strip()
            if u_id:
                safe_unit_by_id[u_id] = u
        by_node: dict[str, dict[str, Any]] = {}
        for r in rels:
            if r.get("rel_type") != rel_type:
                continue
            props = r.get("props") or {}
            if r.get("source_quarantined") or props.get("source_quarantined"):
                continue
            if r.get("inferred_page_context") or props.get("inferred_page_context"):
                continue
            dk = str(r.get("dst_key") or "")
            dn = str(r.get("dst_name") or (ent_by_key.get(dk) or {}).get("ten") or dk)
            sk = str(r.get("src_key") or "")
            sname = str(r.get("src_name") or (ent_by_key.get(sk) or {}).get("ten") or "")
            rec = by_node.setdefault(dk, {
                "entity_key": dk,
                "label": "TacGiaDonVi" if is_author else "DiaDanh",
                "ten": dn,
                "items": set(),
                "samples": [],
                "sample_seen": set(),
                "evidence": [],
                "sample_rels": [],
                "sample_rels_seen": set(),
            })
            if sk:
                rec["items"].add(sk)
                sl_a = str(r.get("src_label") or (ent_by_key.get(sk) or {}).get("sub_label") or (ent_by_key.get(sk) or {}).get("label") or ("GiongCay" if sk.startswith(("variety:", "giongcay:")) else "CayTrong"))
                sig_a = (sk, rel_type, dk)
                if dk and sig_a not in rec["sample_rels_seen"]:
                    rec["sample_rels_seen"].add(sig_a)
                    rec["sample_rels"].append({
                        "src_key": sk,
                        "src_name": sname or sk,
                        "src_labels": [sl_a],
                        "rel_type": rel_type,
                        "dst_key": dk,
                        "dst_name": dn,
                        "dst_labels": [rec["label"]],
                    })
            if sname and sname not in rec["sample_seen"]:
                rec["sample_seen"].add(sname)
                rec["samples"].append(sname)
            uid = str(r.get("unit_id") or props.get("unit_id") or "").strip()
            quote = str(r.get("quote") or props.get("quote") or "").strip()
            safe_u = safe_unit_by_id.get(uid) if uid else None
            page_title = str((safe_u or {}).get("page_title") or (safe_u or {}).get("doc_title") or "").strip()
            if uid and quote and page_title and len(rec["evidence"]) < 2:
                rec["evidence"].append({
                    "unit_id": uid,
                    "page_title": page_title,
                    "quote": quote,
                })
        rows = sorted(
            (
                {
                    "entity_key": r["entity_key"],
                    "label": r["label"],
                    "ten": r["ten"],
                    "count": len(r["items"]),
                    "unit_label": "giống/cây",
                    "samples": r["samples"][:15],
                    "evidence": r["evidence"],
                    "sample_rels": r["sample_rels"],
                }
                for r in by_node.values()
            ),
            key=lambda x: (-x["count"], x["ten"]),
        )
        return _build_simple_ranking_response(
            intent=intent,
            heading_plural="tác giả / đơn vị chọn tạo" if is_author else "địa danh / vùng thích nghi",
            metric_label="Số giống / cây ghi nhận",
            rows=rows,
            limit=limit,
            extra_note=(
                "Lưu ý phạm vi: thống kê chỉ tính các giống có ghi nhận tường minh đơn vị/tác giả chọn tạo trong WikiCrop; nhiều giống khác trong kho chưa có thông tin tác giả nên danh sách có thể chưa đầy đủ tuyệt đối."
                if is_author
                else ""
            ),
        )

    if intent.kind == "crop_groups_overview":
        groups_by_key: dict[str, dict[str, Any]] = {}
        for e_obj in entities:
            if str(e_obj.get("sub_label") or e_obj.get("label") or "") == "NhomCay":
                gk = str(e_obj.get("entity_key") or "").strip()
                if gk:
                    groups_by_key[gk] = {
                        "key": gk,
                        "ten": str(e_obj.get("ten") or gk),
                        "crops": set(),
                        "vars": set(),
                    }
        children: dict[str, set[str]] = {}
        for rel in rels:
            if rel.get("rel_type") == "BAO_GOM":
                children.setdefault(str(rel.get("src_key") or ""), set()).add(str(rel.get("dst_key") or ""))
        crop_to_groups: dict[str, set[str]] = {}
        for gk, group in groups_by_key.items():
            seen = {gk}
            frontier = {gk}
            for _depth in range(3):
                nxt: set[str] = set()
                for parent in frontier:
                    nxt.update(children.get(parent, set()) - seen)
                seen.update(nxt)
                for child in nxt:
                    de = ent_by_key.get(child) or {}
                    label = str(de.get("sub_label") or de.get("label") or "")
                    if label == "CayTrong":
                        group["crops"].add(child)
                        group.setdefault("crop_names", set()).add(str(de.get("ten") or child))
                        crop_to_groups.setdefault(child, set()).add(gk)
                    elif label == "GiongCay":
                        group["vars"].add(child)
                frontier = nxt
                if not frontier:
                    break
        g_rows = sorted(
            [
                {
                    "entity_key": g["key"],
                    "label": "NhomCay",
                    "ten": g["ten"],
                    "crop_count": len(g["crops"]),
                    "variety_count": len(g["vars"]),
                    "sample_crops": sorted(g.get("crop_names") or set())[:6],
                    "count": len(g["crops"]),
                    "unit_label": f"cây trồng, {len(g['vars'])} giống",
                    "samples": [],
                    "evidence": [],
                }
                for g in groups_by_key.values()
            ],
            key=lambda x: (-x["variety_count"], -x["crop_count"], x["ten"]),
        )
        if not g_rows:
            return None
        total_crops_g = sum(x["crop_count"] for x in g_rows)
        total_vars_g = sum(x["variety_count"] for x in g_rows)
        g_names = ", ".join(x["ten"] for x in g_rows)
        paras_g = [
            (
                f"Kho tri thức WikiCrop phân loại hệ thống cây trồng thành {len(g_rows)} nhóm canh tác chính "
                f"({total_crops_g} lượt cây trồng và {total_vars_g} lượt giống cây liên kết): {g_names}."
            )
        ]
        detail_bits_g = [
            f"{x['ten']} ({x['crop_count']} cây trồng, {x['variety_count']} giống"
            + (f" — gồm: {', '.join(x['sample_crops'])}" if x.get("sample_crops") else "")
            + ")"
            for x in g_rows
        ]
        for start_i in range(0, len(detail_bits_g), 5):
            chunk_g = detail_bits_g[start_i : start_i + 5]
            paras_g.append(
                f"Chi tiết từng nhóm ({start_i + 1}–{start_i + len(chunk_g)}/{len(detail_bits_g)}): "
                + "; ".join(chunk_g)
                + "."
            )
        # F-06: Compound question asking BOTH crop groups AND which species has most varieties
        if _CROP_VARIETY_RANK_RE.search(norm_vi_key(query or "")):
            cv_res = execute_global_analytics_local(
                index,
                GlobalAnalyticalIntent(kind="crop_variety_ranking"),
                query,
                limit=min(limit, 8),
            )
            if cv_res and cv_res.get("summary_paragraphs"):
                paras_g.extend(cv_res["summary_paragraphs"][:1])
        g_rels_local: list[dict[str, Any]] = []
        seen_g_rels_local: set[tuple[str, str, str]] = set()
        for r in rels:
            if r.get("rel_type") != "BAO_GOM":
                continue
            sk_r, dk_r = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            if sk_r in groups_by_key and dk_r in crop_to_groups:
                sig_r = (sk_r, "BAO_GOM", dk_r)
                if sig_r in seen_g_rels_local:
                    continue
                seen_g_rels_local.add(sig_r)
                de_r = ent_by_key.get(dk_r) or {}
                g_rels_local.append({
                    "src_key": sk_r,
                    "src_name": groups_by_key[sk_r]["ten"],
                    "src_labels": ["NhomCay"],
                    "rel_type": "BAO_GOM",
                    "dst_key": dk_r,
                    "dst_name": str(de_r.get("ten") or dk_r),
                    "dst_labels": ["CayTrong"],
                })
        g_rels_local.sort(key=lambda x: (x["src_name"], x["dst_name"]))
        return {
            "kind": "crop_groups_overview",
            "intent_kind": "crop_groups_overview",
            "summary_paragraphs": paras_g,
            "key_specs": [
                {
                    "subject": x["ten"],
                    "label": "Quy mô nhóm",
                    "value": f"{x['crop_count']} cây trồng, {x['variety_count']} giống"
                    + (f" — Gồm: {', '.join(x['sample_crops'])}" if x.get("sample_crops") else ""),
                }
                for x in g_rows
            ],
            "entities": [{"entity_key": x["entity_key"], "label": "NhomCay", "ten": x["ten"]} for x in g_rows],
            "facts": [],
            "relationships": g_rels_local,
            "source_unit_ids": [],
        }

    if intent.kind == "quantitative_extrema":
        metric = intent.metric_focus or "nang_suat"
        q_ext_override = _detect_quant_extrema_query(norm_vi_key(query or ""))
        want_min = (
            q_ext_override[1]
            if (not intent.want_min and q_ext_override is not None and q_ext_override[0] == metric)
            else bool(intent.want_min)
        )
        scope_roots = [k for k in (intent.target_crop_key, intent.crop_group_hint) if k]
        allowed_subj_keys = (
            _collect_local_scope_keys(
                rels,
                scope_roots,
                max_depth=3,
                allow_subgroup_hops=not bool(intent.target_crop_key),
            )
            if scope_roots
            else None
        )
        cands_q: list[tuple[float, dict[str, Any]]] = []
        for f in facts:
            if (
                f.get("fact_type") != "QuanSatTinhTrang"
                or not is_safe_fact(f)
                or f.get("ocr_temp_suspect")
                or f.get("unit_anomaly")
            ):
                continue
            if _is_relative_delta_obs(f):
                continue
            sk_f = str(f.get("subject_key") or "").strip()
            if allowed_subj_keys is not None and sk_f not in allowed_subj_keys:
                continue
            if not _matches_quant_metric(str(f.get("trait_family") or ""), str(f.get("trait_name") or ""), metric):
                continue
            if metric == "thoi_gian_sinh_truong" and intent.target_crop_key:
                sk_check = str(f.get("subject_key") or "").strip()
                if sk_check == intent.target_crop_key:
                    continue
            val, unit_str = _extract_extrema_value_and_unit(f, want_min=want_min)
            if val is None:
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if num <= 0:
                continue
            norm_num, norm_unit = _normalize_extrema_metric_value(
                num,
                unit_str,
                metric,
                unit_conversion_status=str(f.get("unit_conversion_status") or ""),
            )
            if norm_num is None:
                continue
            cands_q.append((norm_num, {**f, "_norm_unit": norm_unit}))
        cands_q.sort(key=lambda pair: (pair[0] if want_min else -pair[0], str(pair[1].get("subject_name") or "")))
        seen_subj: set[str] = set()
        rows_q: list[dict[str, Any]] = []
        for num_v, f in cands_q:
            sn = str(f.get("subject_name") or "")
            if not sn or sn in seen_subj:
                continue
            seen_subj.add(sn)
            rv = str(f.get("raw_value") or "").strip()
            ur = str(f.get("unit_raw") or "").strip()
            nu = str(f.get("_norm_unit") or f.get("canonical_unit") or "").strip()
            disp = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
            num_disp, unit_lbl = _format_extrema_count_and_unit(num_v, nu, disp)
            subj_ent_q = ent_by_key.get(str(f.get("subject_key") or "")) or {}
            subj_lbl_q = str(subj_ent_q.get("sub_label") or subj_ent_q.get("label") or ("GiongCay" if str(f.get("subject_key") or "").startswith(("variety:", "giongcay:")) else "CayTrong"))
            rows_q.append({
                "entity_key": str(f.get("subject_key") or ""),
                "label": subj_lbl_q,
                "ten": sn,
                "count": num_disp,
                "unit_label": unit_lbl,
                "samples": [str(f.get("trait_name") or "")],
                "evidence": [
                    {"unit_id": str(ev["unit_id"]), "page_title": str(ev.get("page_title") or sn), "quote": str(ev.get("quote") or "")}
                    for ev in (f.get("evidence") or [])
                    if isinstance(ev, dict) and ev.get("unit_id")
                ][:1],
            })
            if len(rows_q) >= limit:
                break
        if not rows_q and (intent.target_crop_key or intent.crop_group_hint):
            return None
        scope_label = f"thuộc {intent.target_entity_hint}" if intent.target_entity_hint else "theo chỉ tiêu định lượng"
        return _build_simple_ranking_response(
            intent=intent,
            heading_plural=f"giống / cây trồng {scope_label}",
            metric_label="Giá trị ghi nhận (đã quy chuẩn)",
            rows=rows_q,
            limit=limit,
            extra_note="Đã loại bỏ các giá trị nghi ngờ lỗi OCR và chỉ so sánh các bản ghi có cùng đơn vị chuẩn hóa.",
        )

    return None


def execute_global_analytics_neo4j(
    driver: Any,
    database: str,
    intent: GlobalAnalyticalIntent,
    query: str,
    *,
    limit: int = 10,
) -> dict[str, Any] | None:
    """Thực thi truy vấn phân tích toàn kho trực tiếp trên Neo4j 5 (đồng nhất schema với bản local)."""
    if driver is None or intent.kind == "thematic_community":
        return None

    try:
        with driver.session(database=database) as sess:
            if intent.kind == "pest_disease_ranking":
                if intent.target_crop_key:
                    rows = sess.run(
                        f"""
                        MATCH (mc:CayTrong)
                        WHERE coalesce(mc.crop_key, mc.key) = $crop_key
                          AND coalesce(mc.source_quarantined, false) = false
                        OPTIONAL MATCH (mc)-[:BAO_GOM*1..3]->(mv:GiongCay)
                        WHERE coalesce(mv.source_quarantined, false) = false
                        WITH collect(DISTINCT mc) + collect(DISTINCT mv) AS host_pool
                        UNWIND host_pool AS h
                        WITH DISTINCT h, host_pool
                        WHERE h IS NOT NULL AND coalesce(h.source_quarantined, false) = false
                        MATCH (h)-[r:BI_HAI_BOI]->(sb:SauBenh)
                        WHERE {rel_safe_cypher("r")}
                          AND coalesce(sb.source_quarantined, false) = false
                        OPTIONAL MATCH (p:CayTrong)-[:BAO_GOM]->(h)
                        WHERE h:GiongCay AND coalesce(p.source_quarantined, false) = false
                        WITH sb, host_pool,
                             collect(DISTINCT CASE WHEN h:CayTrong THEN h.crop_key WHEN p IS NOT NULL THEN p.crop_key ELSE null END) AS crops,
                             collect(DISTINCT CASE WHEN h:GiongCay THEN h.variety_key ELSE null END) AS vars,
                             collect(DISTINCT CASE WHEN h:CayTrong THEN h.ten WHEN p IS NOT NULL THEN p.ten ELSE null END)[..8] AS host_names,
                             collect(DISTINCT CASE WHEN r.unit_id IS NOT NULL THEN {{unit_id: r.unit_id, page_title: coalesce(h.ten, ''), quote: coalesce(r.quote, '')}} ELSE null END)[..6] AS evs,
                             collect(DISTINCT {{src_key: coalesce(h.crop_key, h.variety_key, ''), src_name: coalesce(h.ten, ''), src_labels: labels(h), rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}) AS srels
                        OPTIONAL MATCH (h2)-[:CO_HUONG_DAN_DAC_TRI]->(gd:HuongDanDacTri)-[:DAC_TRI_CHO]->(sb)
                        WHERE h2 IN host_pool
                          AND {fact_safe_cypher("gd")}
                          AND coalesce(gd.generic_untargeted, false) = false
                        WITH sb, crops, vars, host_names, evs, srels, count(DISTINCT gd) AS guidance_cnt
                        RETURN sb.concept_key AS entity_key,
                               sb.ten AS ten,
                               size([x IN crops WHERE x IS NOT NULL]) AS host_crop_count,
                               size([x IN vars WHERE x IS NOT NULL]) AS host_variety_count,
                               guidance_cnt,
                               [x IN host_names WHERE x IS NOT NULL] AS sample_hosts,
                               [x IN evs WHERE x IS NOT NULL] AS evidence_quotes,
                               srels AS sample_rels
                        ORDER BY host_crop_count DESC, host_variety_count DESC, guidance_cnt DESC
                        LIMIT 120
                        """,
                        crop_key=intent.target_crop_key,
                    ).data()
                elif intent.crop_group_hint:
                    rows = sess.run(
                        f"""
                        MATCH (g:NhomCay {{key: $group_key}})-[:BAO_GOM*1..3]->(mc:CayTrong)
                        WHERE coalesce(g.source_quarantined, false) = false
                          AND coalesce(mc.source_quarantined, false) = false
                        OPTIONAL MATCH (mc)-[:BAO_GOM*1..3]->(mv:GiongCay)
                        WHERE coalesce(mv.source_quarantined, false) = false
                          AND NOT EXISTS {{ MATCH (oc:CayTrong)-[:BAO_GOM]->(mv) WHERE oc <> mc }}
                        WITH collect(DISTINCT mc) + collect(DISTINCT mv) AS host_pool
                        UNWIND host_pool AS h
                        WITH DISTINCT h, host_pool
                        WHERE h IS NOT NULL AND coalesce(h.source_quarantined, false) = false
                        MATCH (h)-[r:BI_HAI_BOI]->(sb:SauBenh)
                        WHERE {rel_safe_cypher("r")}
                          AND coalesce(sb.source_quarantined, false) = false
                        OPTIONAL MATCH (p:CayTrong)-[:BAO_GOM]->(h)
                        WHERE h:GiongCay AND coalesce(p.source_quarantined, false) = false
                        WITH sb, host_pool,
                             collect(DISTINCT CASE WHEN h:CayTrong THEN h.crop_key WHEN p IS NOT NULL THEN p.crop_key ELSE null END) AS crops,
                             collect(DISTINCT CASE WHEN h:GiongCay THEN h.variety_key ELSE null END) AS vars,
                             collect(DISTINCT CASE WHEN h:CayTrong THEN h.ten WHEN p IS NOT NULL THEN p.ten ELSE null END)[..8] AS host_names,
                             collect(DISTINCT CASE WHEN r.unit_id IS NOT NULL THEN {{unit_id: r.unit_id, page_title: coalesce(h.ten, ''), quote: coalesce(r.quote, '')}} ELSE null END)[..6] AS evs,
                             collect(DISTINCT CASE
                                 WHEN h:CayTrong THEN {{src_key: coalesce(h.crop_key, h.key, ''), src_name: coalesce(h.ten, ''), src_labels: ['CayTrong'], rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}
                                 WHEN p IS NOT NULL THEN {{src_key: coalesce(p.crop_key, p.key, ''), src_name: coalesce(p.ten, ''), src_labels: ['CayTrong'], rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}
                                 ELSE {{src_key: coalesce(h.variety_key, h.key, ''), src_name: coalesce(h.ten, ''), src_labels: labels(h), rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}
                             END) AS srels
                        OPTIONAL MATCH (h2)-[:CO_HUONG_DAN_DAC_TRI]->(gd:HuongDanDacTri)-[:DAC_TRI_CHO]->(sb)
                        WHERE h2 IN host_pool
                          AND {fact_safe_cypher("gd")}
                          AND coalesce(gd.generic_untargeted, false) = false
                        WITH sb, crops, vars, host_names, evs, srels, count(DISTINCT gd) AS guidance_cnt
                        RETURN sb.concept_key AS entity_key,
                               sb.ten AS ten,
                               size([x IN crops WHERE x IS NOT NULL]) AS host_crop_count,
                               size([x IN vars WHERE x IS NOT NULL]) AS host_variety_count,
                               guidance_cnt,
                               [x IN host_names WHERE x IS NOT NULL] AS sample_hosts,
                               [x IN evs WHERE x IS NOT NULL] AS evidence_quotes,
                               srels AS sample_rels
                        ORDER BY host_crop_count DESC, host_variety_count DESC, guidance_cnt DESC
                        LIMIT 120
                        """,
                        group_key=intent.crop_group_hint,
                    ).data()
                else:
                    rows = sess.run(
                        f"""
                        MATCH (h:ThucTheCayTrong)-[r:BI_HAI_BOI]->(sb:SauBenh)
                        WHERE coalesce(h.source_quarantined, false) = false
                          AND coalesce(sb.source_quarantined, false) = false
                          AND {rel_safe_cypher("r")}
                        OPTIONAL MATCH (p:CayTrong)-[:BAO_GOM]->(h)
                        WHERE h:GiongCay AND coalesce(p.source_quarantined, false) = false
                        WITH sb,
                             collect(DISTINCT CASE WHEN h:CayTrong THEN h.crop_key WHEN p IS NOT NULL THEN p.crop_key ELSE null END) AS crops,
                             collect(DISTINCT CASE WHEN h:GiongCay THEN h.variety_key ELSE null END) AS vars,
                             collect(DISTINCT CASE WHEN h:CayTrong THEN h.ten WHEN p IS NOT NULL THEN p.ten ELSE null END)[..6] AS host_names,
                             collect(DISTINCT CASE WHEN r.unit_id IS NOT NULL THEN {{unit_id: r.unit_id, page_title: coalesce(h.ten, ''), quote: coalesce(r.quote, '')}} ELSE null END)[..6] AS evs,
                             collect(DISTINCT CASE
                                 WHEN h:CayTrong THEN {{src_key: coalesce(h.crop_key, h.key, ''), src_name: coalesce(h.ten, ''), src_labels: ['CayTrong'], rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}
                                 WHEN p IS NOT NULL THEN {{src_key: coalesce(p.crop_key, p.key, ''), src_name: coalesce(p.ten, ''), src_labels: ['CayTrong'], rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}
                                 ELSE {{src_key: coalesce(h.variety_key, h.key, ''), src_name: coalesce(h.ten, ''), src_labels: labels(h), rel_type: 'BI_HAI_BOI', dst_key: sb.concept_key, dst_name: sb.ten, dst_labels: ['SauBenh']}}
                             END) AS srels
                        OPTIONAL MATCH (gd:HuongDanDacTri)-[:DAC_TRI_CHO]->(sb)
                        WHERE {fact_safe_cypher("gd")}
                          AND coalesce(gd.generic_untargeted, false) = false
                        WITH sb, crops, vars, host_names, evs, srels, count(DISTINCT gd) AS guidance_cnt
                        RETURN sb.concept_key AS entity_key,
                               sb.ten AS ten,
                               size([x IN crops WHERE x IS NOT NULL]) AS host_crop_count,
                               size([x IN vars WHERE x IS NOT NULL]) AS host_variety_count,
                               guidance_cnt,
                               [x IN host_names WHERE x IS NOT NULL] AS sample_hosts,
                               [x IN evs WHERE x IS NOT NULL] AS evidence_quotes,
                               srels AS sample_rels
                        ORDER BY host_crop_count DESC, host_variety_count DESC, guidance_cnt DESC
                        LIMIT 120
                        """
                    ).data()
                sev_rows = sess.run(
                    f"""
                    MATCH (doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)
                    WHERE {doc_safe_cypher("doc")}
                      AND {unit_safe_cypher("u")}
                      AND (u.clean_text CONTAINS 'nguy hiểm' OR u.clean_text CONTAINS 'nghiêm trọng'
                           OR u.clean_text CONTAINS 'thiệt hại nặng' OR u.clean_text CONTAINS 'mất trắng'
                           OR u.clean_text CONTAINS 'chết rũ' OR u.clean_text CONTAINS 'giảm năng suất'
                           OR u.clean_text CONTAINS 'bệnh hại chính')
                    RETURN u.unit_id AS unit_id, coalesce(doc.title, '') AS page_title, u.clean_text AS clean_text
                    LIMIT 250
                    """
                ).data()
                sev_pool: list[dict[str, str]] = []
                _neo_scope_hint_n = norm_vi_key(intent.target_entity_hint or "") if intent.target_crop_key else ""
                for sr in sev_rows:
                    pt_neo = str(sr.get("page_title") or "")
                    if _neo_scope_hint_n and not re.search(rf"(?<!\w){re.escape(_neo_scope_hint_n)}(?!\w)", norm_vi_key(pt_neo)):
                        continue
                    txt = str(sr.get("clean_text") or "")
                    for sent in re.split(r"(?<=[.!?])\s+|\n+", txt):
                        s = sent.strip()
                        if len(s) >= 15 and _SEVERITY_KW_RE.search(s):
                            sev_pool.append({
                                "unit_id": str(sr.get("unit_id") or ""),
                                "page_title": pt_neo,
                                "quote": s,
                            })
                candidates: list[dict[str, Any]] = []
                for r in rows:
                    ten = str(r.get("ten") or "")
                    kind = classify_saubenh_kind(ten)
                    if kind == "other":
                        continue
                    ev_q = [ev for ev in (r.get("evidence_quotes") or []) if isinstance(ev, dict)]
                    sev_hits = _extract_severity_evidence_for_term(norm_vi_key(ten), [*ev_q, *sev_pool])
                    candidates.append({
                        "entity_key": str(r.get("entity_key") or ""),
                        "ten": ten,
                        "kind": kind,
                        "host_crop_count": int(r.get("host_crop_count") or 0),
                        "host_variety_count": int(r.get("host_variety_count") or 0),
                        "guidance_count": int(r.get("guidance_cnt") or 0),
                        "sample_hosts": list(r.get("sample_hosts") or []),
                        "sample_rels": [
                            sr for sr in (r.get("sample_rels") or [])
                            if isinstance(sr, dict) and str(sr.get("src_key") or "").strip()
                        ],
                        "sample_facts": [],
                        "evidence_quotes": ev_q,
                        "severity_quotes": sev_hits,
                    })
                dyn_page_count_neo: int | None = None
                try:
                    pc_rec = sess.run(
                        f"MATCH (doc:TaiLieuNguon) WHERE {doc_safe_cypher('doc')} RETURN count(doc) AS cnt"
                    ).single()
                    if pc_rec and pc_rec.get("cnt") is not None and int(pc_rec["cnt"]) > 0:
                        dyn_page_count_neo = int(pc_rec["cnt"])
                except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
                    dyn_page_count_neo = None
                return _build_pest_disease_response(candidates, intent=intent, limit=limit, page_count=dyn_page_count_neo)

            if intent.kind == "material_ranking":
                group_match_m = (
                    "MATCH (g_m:NhomCay {key: $group_key})-[:BAO_GOM*1..3]->(subj:ThucTheCayTrong)"
                    if intent.crop_group_hint
                    else "MATCH (subj:ThucTheCayTrong)"
                )
                group_filter_m = "coalesce(g_m.source_quarantined, false) = false AND " if intent.crop_group_hint else ""
                rows = sess.run(
                    f"""
                    {group_match_m}-[:CO_HUONG_DAN_DAC_TRI]->(gd:HuongDanDacTri)-[:SU_DUNG_VAT_TU]->(m:HoatChatDuongChat|SanPhamVatTu)
                    WHERE {group_filter_m}{fact_safe_cypher("gd")}
                      AND coalesce(gd.generic_untargeted, false) = false
                      AND coalesce(subj.source_quarantined, false) = false
                      AND coalesce(m.source_quarantined, false) = false
                    OPTIONAL MATCH (p_m:CayTrong)-[:BAO_GOM]->(subj)
                    WHERE subj:GiongCay AND coalesce(p_m.source_quarantined, false) = false
                    OPTIONAL MATCH (gd)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {doc_safe_cypher("doc")}
                      AND {unit_safe_cypher("u")}
                      AND {rel_safe_cypher("ev")}
                    WITH m,
                         collect(DISTINCT coalesce(subj.crop_key, subj.variety_key, subj.ten)) AS subjs,
                         collect(DISTINCT subj.ten)[..5] AS samples,
                         [x IN collect(DISTINCT CASE WHEN u IS NOT NULL AND doc IS NOT NULL AND trim(coalesce(u.unit_id, '')) <> '' THEN {{unit_id: u.unit_id, page_title: coalesce(doc.title, ''), quote: coalesce(ev.quote, '')}} ELSE null END) WHERE x IS NOT NULL][..2] AS evs,
                         collect(DISTINCT CASE
                             WHEN subj:CayTrong THEN {{src_key: coalesce(subj.crop_key, subj.key, ''), src_name: coalesce(subj.ten, ''), src_labels: ['CayTrong'], rel_type: 'SU_DUNG_VAT_TU', dst_key: m.concept_key, dst_name: m.ten, dst_labels: [coalesce([l IN labels(m) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(m)[0])]}}
                             WHEN p_m IS NOT NULL THEN {{src_key: coalesce(p_m.crop_key, p_m.key, ''), src_name: coalesce(p_m.ten, ''), src_labels: ['CayTrong'], rel_type: 'SU_DUNG_VAT_TU', dst_key: m.concept_key, dst_name: m.ten, dst_labels: [coalesce([l IN labels(m) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(m)[0])]}}
                             ELSE {{src_key: coalesce(subj.variety_key, subj.key, ''), src_name: coalesce(subj.ten, ''), src_labels: labels(subj), rel_type: 'SU_DUNG_VAT_TU', dst_key: m.concept_key, dst_name: m.ten, dst_labels: [coalesce([l IN labels(m) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(m)[0])]}}
                         END) AS srels
                    RETURN m.concept_key AS entity_key,
                           coalesce([l IN labels(m) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(m)[0]) AS label,
                           m.ten AS ten,
                           size(subjs) AS cnt,
                           samples,
                           evs AS evidence,
                           srels AS sample_rels
                    ORDER BY cnt DESC, ten ASC
                    LIMIT $lim
                    """,
                    group_key=intent.crop_group_hint or "",
                    lim=max(limit, 15),
                ).data()
                out_rows = []
                for r in rows:
                    m_ten = str(r.get("ten") or "")
                    self_banned = detect_banned_bvtv_materials([m_ten]) if m_ten else []
                    warn = (
                        format_banned_bvtv_warning({
                            "regulatory_status": "banned_or_withdrawn_vn",
                            "banned_materials": self_banned,
                        })
                        if self_banned
                        else ""
                    )
                    out_rows.append({
                        "entity_key": str(r.get("entity_key") or ""),
                        "label": str(r.get("label") or "SanPhamVatTu"),
                        "ten": m_ten,
                        "count": int(r.get("cnt") or 0),
                        "unit_label": "đối tượng cây/giống",
                        "samples": list(r.get("samples") or []),
                        "warning": warn,
                        "evidence": [
                            ev for ev in (r.get("evidence") or [])
                            if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()
                        ],
                        "sample_rels": [
                            sr for sr in (r.get("sample_rels") or [])
                            if isinstance(sr, dict) and str(sr.get("src_key") or "").strip() and str(sr.get("dst_key") or "").strip()
                        ],
                    })
                return _build_simple_ranking_response(
                    intent=intent,
                    heading_plural="hoạt chất / vật tư phòng trừ",
                    metric_label="Phạm vi sử dụng",
                    rows=out_rows,
                    limit=limit,
                )

            if intent.kind == "taxonomy_ranking":
                target_rank = intent.sub_filter or "ho"
                prefix = f"taxon:{target_rank}:"
                rows = sess.run(
                    f"""
                    MATCH (s:CayTrong|GiongCay)-[r:THUOC_PHAN_LOAI]->(:PhanLoaiSinhHoc)<-[:BAO_GOM*0..4]-(t:PhanLoaiSinhHoc)
                    WHERE (coalesce(t.rank, '') = $rank OR coalesce(t.taxon_key, '') STARTS WITH $prefix)
                      AND coalesce(t.is_plant, true) = true
                      AND coalesce(t.source_quarantined, false) = false
                      AND coalesce(s.source_quarantined, false) = false
                      AND {rel_safe_cypher("r")}
                    WITH t,
                         [x IN collect(DISTINCT CASE WHEN s:CayTrong THEN coalesce(s.crop_key, s.key, s.ten) ELSE null END) WHERE x IS NOT NULL] AS crops,
                         [x IN collect(DISTINCT CASE WHEN s:GiongCay THEN coalesce(s.variety_key, s.key, s.ten) ELSE null END) WHERE x IS NOT NULL] AS vars,
                         [x IN collect(DISTINCT CASE WHEN s:CayTrong THEN s.ten ELSE null END) WHERE x IS NOT NULL][..5] AS crop_samples,
                         collect(DISTINCT s.ten)[..5] AS any_samples,
                         collect(DISTINCT CASE WHEN r.unit_id IS NOT NULL THEN {{unit_id: r.unit_id, page_title: coalesce(s.ten, ''), quote: coalesce(r.quote, '')}} ELSE null END)[..2] AS evs,
                         [x IN collect(DISTINCT CASE WHEN s:CayTrong THEN {{src_key: coalesce(s.crop_key, s.key, ''), src_name: coalesce(s.ten, ''), src_labels: ['CayTrong'], rel_type: 'THUOC_PHAN_LOAI', dst_key: t.taxon_key, dst_name: t.ten, dst_labels: ['PhanLoaiSinhHoc']}} ELSE null END) WHERE x IS NOT NULL] AS crop_rels,
                         collect(DISTINCT {{src_key: coalesce(s.crop_key, s.variety_key, s.key, ''), src_name: coalesce(s.ten, ''), src_labels: labels(s), rel_type: 'THUOC_PHAN_LOAI', dst_key: t.taxon_key, dst_name: t.ten, dst_labels: ['PhanLoaiSinhHoc']}}) AS any_rels
                    RETURN t.taxon_key AS entity_key, 'PhanLoaiSinhHoc' AS label, t.ten AS ten,
                           size(crops) AS crop_cnt,
                           size(vars) AS var_cnt,
                           CASE WHEN size(crop_samples) > 0 THEN crop_samples ELSE any_samples END AS samples,
                           [x IN evs WHERE x IS NOT NULL] AS evidence,
                           CASE WHEN size(crop_rels) > 0 THEN crop_rels ELSE any_rels END AS sample_rels
                    ORDER BY (CASE WHEN size(crops) > 0 THEN size(crops) ELSE size(vars) END) DESC, ten ASC
                    LIMIT $lim
                    """,
                    rank=target_rank,
                    prefix=prefix,
                    lim=limit,
                ).data()
                rank_vi = {"ho": "họ thực vật", "chi": "chi thực vật", "bo": "bộ thực vật", "loai": "loài thực vật"}.get(target_rank, "nhóm phân loại")
                out_rows = [
                    {
                        "entity_key": str(r.get("entity_key") or ""),
                        "label": "PhanLoaiSinhHoc",
                        "ten": str(r.get("ten") or ""),
                        "count": int(r.get("crop_cnt") or 0) or int(r.get("var_cnt") or 0),
                        "unit_label": f"cây trồng ({int(r.get('var_cnt') or 0)} giống)" if int(r.get("crop_cnt") or 0) else "giống cây",
                        "samples": list(r.get("samples") or []),
                        "evidence": list(r.get("evidence") or []),
                        "sample_rels": [
                            sr for sr in (r.get("sample_rels") or [])
                            if isinstance(sr, dict) and str(sr.get("src_key") or "").strip() and str(sr.get("dst_key") or "").strip()
                        ],
                    }
                    for r in rows
                ]
                return _build_simple_ranking_response(
                    intent=intent,
                    heading_plural=rank_vi,
                    metric_label="Số cây trồng trực thuộc",
                    rows=out_rows,
                    limit=limit,
                )

            if intent.kind == "crop_variety_ranking":
                group_match_cv = (
                    "MATCH (g_cv:NhomCay {key: $group_key})-[:BAO_GOM*1..3]->(c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)"
                    if intent.crop_group_hint
                    else "MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)"
                )
                group_filter_cv = "coalesce(g_cv.source_quarantined, false) = false AND " if intent.crop_group_hint else ""
                rows = sess.run(
                    f"""
                    {group_match_cv}
                    WHERE {group_filter_cv}coalesce(c.source_quarantined, false) = false
                      AND coalesce(v.source_quarantined, false) = false
                      AND NOT EXISTS {{ MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }}
                    WITH c, collect(DISTINCT coalesce(v.variety_key, v.key, v.ten)) AS vars,
                         collect(DISTINCT v.ten)[..5] AS samples,
                         collect(DISTINCT {{src_key: coalesce(c.crop_key, c.key, ''), src_name: coalesce(c.ten, ''), src_labels: ['CayTrong'], rel_type: 'BAO_GOM', dst_key: coalesce(v.variety_key, v.key, ''), dst_name: coalesce(v.ten, ''), dst_labels: ['GiongCay']}}) AS srels
                    RETURN coalesce(c.crop_key, c.key, '') AS entity_key, 'CayTrong' AS label, c.ten AS ten,
                           size(vars) AS cnt, samples, srels AS sample_rels
                    ORDER BY cnt DESC, ten ASC
                    LIMIT $lim
                    """,
                    group_key=intent.crop_group_hint or "",
                    lim=limit,
                ).data()
                out_rows = [
                    {
                        "entity_key": str(r.get("entity_key") or ""),
                        "label": "CayTrong",
                        "ten": str(r.get("ten") or ""),
                        "count": int(r.get("cnt") or 0),
                        "unit_label": "giống cây",
                        "samples": list(r.get("samples") or []),
                        "sample_rels": [
                            sr for sr in (r.get("sample_rels") or [])
                            if isinstance(sr, dict) and str(sr.get("src_key") or "").strip() and str(sr.get("dst_key") or "").strip()
                        ],
                    }
                    for r in rows
                ]
                return _build_simple_ranking_response(
                    intent=intent,
                    heading_plural="cây trồng theo số lượng giống",
                    metric_label="Số giống trực thuộc",
                    rows=out_rows,
                    limit=limit,
                )

            if intent.kind == "author_origin_ranking":
                is_author = intent.sub_filter == "author"
                rel_t = "DUOC_CHON_TAO_BOI" if is_author else "THICH_NGHI_TAI"
                rows = sess.run(
                    f"""
                    MATCH (s:ThucTheCayTrong)-[r:{rel_t}]->(d)
                    WHERE coalesce(s.source_quarantined, false) = false
                      AND coalesce(d.source_quarantined, false) = false
                      AND {rel_safe_cypher("r")}
                    OPTIONAL MATCH (unit:DoanVanBan {{unit_id: r.unit_id}})<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {doc_safe_cypher("doc")}
                      AND {unit_safe_cypher("unit")}
                    WITH d, collect(DISTINCT coalesce(s.variety_key, s.crop_key, s.ten)) AS items,
                         collect(DISTINCT s.ten)[..15] AS samples,
                         collect(DISTINCT {{src_key: coalesce(s.variety_key, s.crop_key, s.key, ''), src_name: coalesce(s.ten, ''), src_labels: labels(s), rel_type: '{rel_t}', dst_key: coalesce(d.concept_key, d.key, ''), dst_name: coalesce(d.ten, ''), dst_labels: labels(d)}}) AS srels,
                         collect(DISTINCT CASE
                             WHEN unit IS NOT NULL AND doc IS NOT NULL
                                  AND trim(coalesce(unit.unit_id, '')) <> ''
                                  AND trim(coalesce(r.quote, '')) <> ''
                                  AND trim(coalesce(doc.title, '')) <> ''
                             THEN {{unit_id: unit.unit_id, quote: r.quote, page_title: doc.title}}
                             ELSE null
                         END) AS evidence
                    RETURN d.concept_key AS entity_key, coalesce([l IN labels(d) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(d)[0]) AS label, d.ten AS ten,
                           size(items) AS cnt, samples, srels AS sample_rels,
                           [ev IN evidence WHERE ev IS NOT NULL] AS evidence
                    ORDER BY cnt DESC, ten ASC
                    LIMIT $lim
                    """,
                    lim=limit,
                ).data()
                out_rows = [
                    {
                        "entity_key": str(r.get("entity_key") or ""),
                        "label": "TacGiaDonVi" if is_author else "DiaDanh",
                        "ten": str(r.get("ten") or ""),
                        "count": int(r.get("cnt") or 0),
                        "unit_label": "giống/cây",
                        "samples": list(r.get("samples") or []),
                        "evidence": [
                            {
                                "unit_id": str(ev.get("unit_id") or "").strip(),
                                "quote": str(ev.get("quote") or "").strip(),
                                "page_title": str(ev.get("page_title") or "").strip(),
                            }
                            for ev in (r.get("evidence") or [])
                            if isinstance(ev, dict)
                            and str(ev.get("unit_id") or "").strip()
                            and str(ev.get("quote") or "").strip()
                            and str(ev.get("page_title") or "").strip()
                        ],
                        "sample_rels": [
                            sr for sr in (r.get("sample_rels") or [])
                            if isinstance(sr, dict) and str(sr.get("src_key") or "").strip() and str(sr.get("dst_key") or "").strip()
                        ],
                    }
                    for r in rows
                ]
                return _build_simple_ranking_response(
                    intent=intent,
                    heading_plural="tác giả / đơn vị chọn tạo" if is_author else "địa danh / vùng thích nghi",
                    metric_label="Số giống / cây ghi nhận",
                    rows=out_rows,
                    limit=limit,
                    extra_note=(
                        "Lưu ý phạm vi: thống kê chỉ tính các giống có ghi nhận tường minh đơn vị/tác giả chọn tạo trong WikiCrop; nhiều giống khác trong kho chưa có thông tin tác giả nên danh sách có thể chưa đầy đủ tuyệt đối."
                        if is_author
                        else ""
                    ),
                )

            if intent.kind == "crop_groups_overview":
                g_rows_n = sess.run(
                    """
                    MATCH (g:NhomCay)
                    WHERE coalesce(g.source_quarantined, false) = false
                    OPTIONAL MATCH (g)-[:BAO_GOM]->(c:CayTrong)
                    WHERE coalesce(c.source_quarantined, false) = false
                    OPTIONAL MATCH (c)-[:BAO_GOM*1..3]->(v_sub:GiongCay)
                    WHERE coalesce(v_sub.source_quarantined, false) = false
                      AND NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v_sub) WHERE oc <> c }
                    OPTIONAL MATCH (g)-[:BAO_GOM]->(v_dir:GiongCay)
                    WHERE coalesce(v_dir.source_quarantined, false) = false
                    WITH g, collect(DISTINCT c) AS crops, collect(DISTINCT v_sub) + collect(DISTINCT v_dir) AS vars_all
                    UNWIND CASE WHEN size(vars_all) = 0 THEN [null] ELSE vars_all END AS v
                    WITH g, crops, collect(DISTINCT v) AS vars_uniq
                    RETURN g.key AS entity_key,
                           g.ten AS ten,
                           size(crops) AS crop_count,
                           size([x IN vars_uniq WHERE x IS NOT NULL]) AS variety_count,
                           [x IN crops WHERE x IS NOT NULL | x.ten][..6] AS sample_crops
                    ORDER BY variety_count DESC, crop_count DESC, g.ten ASC
                    LIMIT 100
                    """
                ).data()
                if not g_rows_n:
                    return None
                seen_gn: set[str] = set()
                uniq_gn: list[dict[str, Any]] = []
                for gr in g_rows_n:
                    gn = str(gr.get("ten") or "").strip()
                    gnk = norm_vi_key(gn)
                    if not gn or gnk in seen_gn:
                        continue
                    seen_gn.add(gnk)
                    uniq_gn.append({
                        "entity_key": str(gr.get("entity_key") or ""),
                        "label": "NhomCay",
                        "ten": gn,
                        "crop_count": int(gr.get("crop_count") or 0),
                        "variety_count": int(gr.get("variety_count") or 0),
                        "sample_crops": [str(s).strip() for s in (gr.get("sample_crops") or []) if str(s or "").strip()][:6],
                    })
                total_cn = sum(x["crop_count"] for x in uniq_gn)
                total_vn = sum(x["variety_count"] for x in uniq_gn)
                paras_gn = [
                    (
                        f"Kho tri thức WikiCrop phân loại hệ thống cây trồng thành {len(uniq_gn)} nhóm canh tác chính "
                        f"({total_cn} lượt cây trồng và {total_vn} lượt giống cây liên kết): "
                        f"{', '.join(x['ten'] for x in uniq_gn)}."
                    )
                ]
                detail_bits_gn = [
                    f"{x['ten']} ({x['crop_count']} cây trồng, {x['variety_count']} giống"
                    + (f" — gồm: {', '.join(x['sample_crops'])}" if x.get("sample_crops") else "")
                    + ")"
                    for x in uniq_gn
                ]
                for start_i in range(0, len(detail_bits_gn), 5):
                    chunk_gn = detail_bits_gn[start_i : start_i + 5]
                    paras_gn.append(
                        f"Chi tiết từng nhóm ({start_i + 1}–{start_i + len(chunk_gn)}/{len(detail_bits_gn)}): "
                        + "; ".join(chunk_gn)
                        + "."
                    )
                ent_out_gn = [
                    {"entity_key": x["entity_key"], "label": "NhomCay", "ten": x["ten"]}
                    for x in uniq_gn
                ]
                specs_gn = [
                    {
                        "subject": x["ten"],
                        "label": "Quy mô nhóm",
                        "value": f"{x['crop_count']} cây trồng, {x['variety_count']} giống"
                        + (f" — Gồm: {', '.join(x['sample_crops'])}" if x.get("sample_crops") else ""),
                    }
                    for x in uniq_gn
                ]
                # F-06: Compound question asking BOTH crop groups AND species with most varieties
                if _CROP_VARIETY_RANK_RE.search(norm_vi_key(query or "")):
                    cv_rows_n = sess.run(
                        """
                        MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)
                        WHERE coalesce(c.source_quarantined, false) = false
                          AND coalesce(v.source_quarantined, false) = false
                          AND NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }
                        WITH c, collect(DISTINCT coalesce(v.variety_key, v.key, v.ten)) AS vars
                        RETURN coalesce(c.crop_key, c.key, '') AS entity_key, c.ten AS ten, size(vars) AS cnt
                        ORDER BY cnt DESC, ten ASC
                        LIMIT 5
                        """
                    ).data()
                    if cv_rows_n:
                        top_cv_str = "; ".join(f"{r['ten']} ({int(r['cnt'])} giống)" for r in cv_rows_n if r.get("ten"))
                        paras_gn.append(f"Các loài cây trồng có nhiều giống nhất trong WikiCrop gồm: {top_cv_str}.")
                        for r_cv in cv_rows_n:
                            if r_cv.get("ten"):
                                ent_out_gn.append({"entity_key": str(r_cv.get("entity_key") or ""), "label": "CayTrong", "ten": str(r_cv["ten"])})
                g_rel_rows_n = sess.run(
                    """
                    MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)
                    WHERE coalesce(g.source_quarantined, false) = false
                      AND coalesce(c.source_quarantined, false) = false
                    RETURN DISTINCT g.key AS src_key, g.ten AS src_name,
                           labels(g) AS src_labels,
                           coalesce(c.crop_key, c.key, '') AS dst_key, c.ten AS dst_name,
                           labels(c) AS dst_labels
                    ORDER BY g.ten ASC, c.ten ASC
                    """
                ).data()
                g_rels_neo: list[dict[str, Any]] = []
                seen_g_rels_neo: set[tuple[str, str, str]] = set()
                for rr in g_rel_rows_n:
                    sk_n = str(rr.get("src_key") or "")
                    dk_n = str(rr.get("dst_key") or "")
                    sig_n = (sk_n, "BAO_GOM", dk_n)
                    if sig_n in seen_g_rels_neo:
                        continue
                    seen_g_rels_neo.add(sig_n)
                    g_rels_neo.append({
                        "src_key": sk_n,
                        "src_name": str(rr.get("src_name") or ""),
                        "src_labels": list(rr.get("src_labels") or ["NhomCay"]),
                        "rel_type": "BAO_GOM",
                        "dst_key": dk_n,
                        "dst_name": str(rr.get("dst_name") or ""),
                        "dst_labels": list(rr.get("dst_labels") or ["CayTrong"]),
                    })
                return {
                    "kind": "crop_groups_overview",
                    "intent_kind": "crop_groups_overview",
                    "summary_paragraphs": paras_gn,
                    "key_specs": specs_gn,
                    "entities": ent_out_gn,
                    "facts": [],
                    "relationships": g_rels_neo,
                    "source_unit_ids": [],
                }

            if intent.kind == "quantitative_extrema":
                metric = intent.metric_focus or "nang_suat"
                q_ext_override_neo = _detect_quant_extrema_query(norm_vi_key(query or ""))
                want_min = (
                    q_ext_override_neo[1]
                    if (not intent.want_min and q_ext_override_neo is not None and q_ext_override_neo[0] == metric)
                    else bool(intent.want_min)
                )
                _fam_map = {
                    "do_ngot": ["pham_chat_cam_quan", "ham_luong_dinh_duong", "do_ngot"],
                    "ham_luong_dau": ["ham_luong_dinh_duong", "ham_luong_dau"],
                    "ham_luong_protein": ["ham_luong_dinh_duong", "ham_luong_protein"],
                    "ham_luong_tinh_bot": ["ham_luong_dinh_duong", "ham_luong_tinh_bot"],
                    "do_man": ["dat_ph_do_man", "khang_sau_benh_stress", "do_man"],
                    "khoi_luong": ["khoi_luong", "kich_thuoc_hinh_thai", "nang_suat"],
                }
                fam_list = _fam_map.get(metric, [metric])
                if intent.target_crop_key:
                    match_clause = """
                        MATCH (root:CayTrong)
                        WHERE coalesce(root.crop_key, root.key) = $scope_key
                          AND coalesce(root.source_quarantined, false) = false
                        OPTIONAL MATCH (root)-[bg:BAO_GOM*1..3]->(ch:GiongCay)
                        WHERE coalesce(ch.source_quarantined, false) = false
                          AND ALL(n IN nodes(bg)[1..-1] WHERE NOT n:PhanNhomGiong AND coalesce(n.source_quarantined, false) = false)
                        WITH collect(DISTINCT root) + collect(DISTINCT ch) AS scope_nodes
                        UNWIND scope_nodes AS s
                        WITH DISTINCT s
                        WHERE s IS NOT NULL
                        MATCH (s)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                    """
                    scope_key = intent.target_crop_key
                elif intent.crop_group_hint:
                    match_clause = """
                        MATCH (g:NhomCay {key: $scope_key})-[bg:BAO_GOM*1..3]->(s:ThucTheCayTrong)
                        WHERE coalesce(g.source_quarantined, false) = false
                          AND ALL(n IN nodes(bg) WHERE coalesce(n.source_quarantined, false) = false)
                        MATCH (s)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                    """
                    scope_key = intent.crop_group_hint
                else:
                    match_clause = """
                        MATCH (s:ThucTheCayTrong)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
                    """
                    scope_key = ""
                quant_cypher = f"""
                    {match_clause}
                    WHERE coalesce(s.source_quarantined, false) = false
                      AND {fact_safe_cypher("q")}
                      AND coalesce(q.ocr_temp_suspect, false) = false
                      AND coalesce(q.unit_anomaly, false) = false
                      AND coalesce(q.comparison_type, 'absolute') <> 'relative_delta'
                      AND q.trait_family IN $fam_list
                      AND (trim(coalesce(q.unit_raw, '')) <> '' OR trim(coalesce(q.canonical_unit, '')) <> '')
                      AND (
                        q.canonical_value_min IS NOT NULL
                        OR q.canonical_value_max IS NOT NULL
                        OR q.gia_tri_min IS NOT NULL
                        OR q.gia_tri_max IS NOT NULL
                      )
                      AND (
                        coalesce(q.canonical_value_min, q.gia_tri_min, 0) > 0
                        OR coalesce(q.canonical_value_max, q.gia_tri_max, 0) > 0
                      )
                    OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
                    WHERE {doc_safe_cypher("doc")}
                      AND {unit_safe_cypher("u")}
                      AND {rel_safe_cypher("ev")}
                    WITH s, q, t,
                         [x IN collect(DISTINCT CASE WHEN u IS NOT NULL AND doc IS NOT NULL AND trim(coalesce(u.unit_id, '')) <> '' THEN {{unit_id: u.unit_id, page_title: coalesce(doc.title, ''), quote: coalesce(ev.quote, '')}} ELSE null END) WHERE x IS NOT NULL][..1] AS evidence
                    ORDER BY coalesce(q.fact_id, ''), coalesce(s.variety_key, s.crop_key, s.key, ''), coalesce(t.ten, '')
                    RETURN coalesce(s.variety_key, s.crop_key, '') AS entity_key,
                           coalesce([l IN labels(s) WHERE NOT l IN ['ThucTheCayTrong', 'KhaiNiemMien']][0], labels(s)[0]) AS label,
                           s.ten AS ten,
                           t.ten AS trait_name,
                           q.trait_family AS trait_family,
                           q.gia_tri_min AS gia_tri_min,
                           q.gia_tri_max AS gia_tri_max,
                           q.canonical_value_min AS canonical_value_min,
                           q.canonical_value_max AS canonical_value_max,
                           coalesce(q.canonical_unit, '') AS canonical_unit,
                           coalesce(q.raw_value, '') AS raw_value,
                           coalesce(q.unit_raw, '') AS unit_raw,
                           coalesce(q.unit_conversion_status, '') AS unit_conversion_status,
                           coalesce(q.comparison_type, 'absolute') AS comparison_type,
                           evidence
                    SKIP $skip
                    LIMIT $batch_size
                    """
                rows: list[dict[str, Any]] = []
                batch_size = 2000
                skip = 0
                prev_batch: list[dict[str, Any]] | None = None
                for _page in range(50):
                    batch = sess.run(
                        quant_cypher,
                        fam_list=fam_list,
                        scope_key=scope_key,
                        skip=skip,
                        batch_size=batch_size,
                    ).data()
                    if not batch or batch == prev_batch:
                        break
                    rows.extend(batch)
                    if len(batch) < batch_size:
                        break
                    prev_batch = batch
                    skip += batch_size
                cands_q: list[tuple[float, dict[str, Any]]] = []
                for r in rows:
                    if _is_relative_delta_obs(r):
                        continue
                    if not _matches_quant_metric(str(r.get("trait_family") or ""), str(r.get("trait_name") or ""), metric):
                        continue
                    if metric == "thoi_gian_sinh_truong" and intent.target_crop_key and str(r.get("entity_key") or "").strip() == intent.target_crop_key:
                        continue
                    val, unit_str = _extract_extrema_value_and_unit(r, want_min=want_min)
                    if val is None:
                        continue
                    try:
                        num = float(val)
                    except (TypeError, ValueError):
                        continue
                    if num <= 0:
                        continue
                    norm_num, norm_unit = _normalize_extrema_metric_value(
                        num,
                        unit_str,
                        metric,
                        unit_conversion_status=str(r.get("unit_conversion_status") or ""),
                    )
                    if norm_num is None:
                        continue
                    cands_q.append((norm_num, {**r, "_norm_unit": norm_unit}))
                cands_q.sort(key=lambda pair: (pair[0] if want_min else -pair[0], str(pair[1].get("ten") or "")))
                seen_s: set[str] = set()
                rows_q: list[dict[str, Any]] = []
                for num_v, r in cands_q:
                    sn = str(r.get("ten") or "")
                    if not sn or sn in seen_s:
                        continue
                    seen_s.add(sn)
                    rv = str(r.get("raw_value") or "").strip()
                    ur = str(r.get("unit_raw") or "").strip()
                    nu = str(r.get("_norm_unit") or r.get("canonical_unit") or "").strip()
                    disp = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
                    num_disp, unit_lbl = _format_extrema_count_and_unit(num_v, nu, disp)
                    rows_q.append({
                        "entity_key": str(r.get("entity_key") or ""),
                        "label": str(r.get("label") or "GiongCay"),
                        "ten": sn,
                        "count": num_disp,
                        "unit_label": unit_lbl,
                        "samples": [str(r.get("trait_name") or "")],
                        "evidence": [
                            ev for ev in (r.get("evidence") or [])
                            if isinstance(ev, dict) and str(ev.get("unit_id") or "").strip()
                        ],
                    })
                    if len(rows_q) >= limit:
                        break
                if not rows_q and (intent.target_crop_key or intent.crop_group_hint):
                    return None
                scope_label = f"thuộc {intent.target_entity_hint}" if intent.target_entity_hint else "theo chỉ tiêu định lượng"
                return _build_simple_ranking_response(
                    intent=intent,
                    heading_plural=f"giống / cây trồng {scope_label}",
                    metric_label="Giá trị ghi nhận (đã quy chuẩn)",
                    rows=rows_q,
                    limit=limit,
                    extra_note="Đã loại bỏ các giá trị nghi ngờ lỗi OCR và chỉ so sánh các bản ghi có cùng đơn vị chuẩn hóa.",
                )
    except (OSError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        import logging

        logging.getLogger(__name__).warning("execute_global_analytics_neo4j failed (%s): %s", intent.kind, exc)
        return None
    return None
