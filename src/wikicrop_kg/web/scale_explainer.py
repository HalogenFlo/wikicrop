"""Diễn giải các thang điểm/cấp nông học chuẩn (IRRI SES / TCVN) sang tiếng Việt dễ hiểu."""

from __future__ import annotations

import re

from wikicrop_kg.core.json_utils import norm_vi_key

_GRADE_RE = re.compile(
    r"\b(?:cấp|điểm|mức)\s*(\d+(?:[.,]\d+)?)(?:\s*(?:đến|tới|[-–—])\s*(\d+(?:[.,]\d+)?))?",
    re.IGNORECASE,
)

# Từ/cụm định tính cho thấy giá trị đã có sẵn diễn giải dễ hiểu (tránh chú thích trùng lặp).
# Không đưa tên sâu bệnh (vd "rầy nâu", "đạo ôn") vào đây để "rầy nâu cấp 5" vẫn được giải nghĩa.
_ALREADY_EXPLAINED_MARKERS: tuple[str, ...] = (
    "mềm",
    "cứng",
    "dẻo",
    "nhanh chín",
    "dễ chín",
    "lâu chín",
    "kháng",
    "nhiễm",
    "chống đổ",
    "đổ ngã",
    "bở",
    "ngon",
    "ít bạc",
    "không bạc",
    "nhiều bạc",
    "trung bình",
    "tốt",
    "khá",
    "nhẹ",
    "nặng",
    "yếu",
    "cao",
    "thấp",
    "không bị",
    "hạng cao",
    "loại 1",
    "nhiệt độ hóa hồ",
    "gel ",
)

_PEST_MARKERS: tuple[str, ...] = (
    "rầy",
    "đạo ôn",
    "bạc lá",
    "khô vằn",
    "sâu",
    "bệnh",
    "phấn trắng",
    "khảm",
    "đốm",
)

_RESISTANCE_TRAIT_MARKERS: tuple[str, ...] = (
    "kháng",
    "phản ứng",
    "nhiễm",
    "chống chịu",
)


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "."))


def _gel_consistency_desc(v: float) -> str:
    if v <= 1:
        return "gel rất mềm, cơm dẻo khi để nguội"
    if v <= 3:
        return "gel mềm trung bình"
    if v <= 5:
        return "gel cứng, cơm dễ khô khi để nguội"
    return "gel rất cứng"


def _gelatinization_desc(v: float) -> str:
    if v <= 2:
        return "nhiệt độ hóa hồ cao, nấu lâu chín"
    if v <= 3:
        return "nhiệt độ hóa hồ cao–trung bình"
    if v <= 5:
        return "nhiệt độ hóa hồ trung bình, 70–74 °C"
    if v <= 7:
        return "nhiệt độ hóa hồ thấp, <70 °C, dễ chín, cơm mềm"
    return "nhiệt độ hóa hồ rất thấp, rất dễ chín mềm"


def _culm_strength_desc(v: float) -> str:
    if v <= 1:
        return "rất cứng cây, chống đổ ngã tốt"
    if v <= 3:
        return "cứng cây khá"
    if v <= 5:
        return "độ cứng cây trung bình"
    if v <= 7:
        return "yếu cây, dễ đổ ngã"
    return "rất yếu cây, đổ ngã nặng"


def _chalkiness_desc(v: float) -> str:
    if v == 0:
        return "không bạc bụng, 0%"
    if v <= 1:
        return "rất ít bạc bụng, <10%"
    if v <= 5:
        return "bạc bụng trung bình, 10–20%"
    return "bạc bụng nhiều, >20%"


def _pest_reaction_desc(v: float, *, infection_point_mode: bool) -> str:
    if infection_point_mode and v <= 1:
        return "không nhiễm / rất nhẹ"
    if v <= 1:
        return "kháng cao / rất kháng"
    if v <= 3:
        return "kháng"
    if v <= 5:
        return "kháng trung bình / hơi kháng"
    if v <= 7:
        return "nhiễm"
    return "nhiễm nặng"


def _aroma_desc(v: float) -> str | None:
    if v == 0:
        return "không thơm"
    if v == 1:
        return "thơm nhẹ (thang mùi thơm 0–2)"
    if v == 2:
        return "thơm đậm (thang mùi thơm 0–2)"
    return None


def _explain_level(
    trait_norm: str,
    val_norm: str,
    v: float,
) -> str | None:
    if "độ bền gel" in trait_norm:
        return _gel_consistency_desc(v)
    if "trở hồ" in trait_norm or "hóa hồ" in trait_norm:
        return _gelatinization_desc(v)
    if "độ cứng" in trait_norm or "cứng cây" in trait_norm:
        return _culm_strength_desc(v)
    if "bạc bụng" in trait_norm:
        return _chalkiness_desc(v)
    if any(k in trait_norm for k in _RESISTANCE_TRAIT_MARKERS) and any(
        p in f"{trait_norm} {val_norm}" for p in _PEST_MARKERS
    ):
        infection_pt = "nhiễm" in trait_norm and "điểm" in val_norm
        return _pest_reaction_desc(v, infection_point_mode=infection_pt)
    if "mùi thơm" in trait_norm or "độ thơm" in trait_norm:
        return _aroma_desc(v)
    if "chất lượng xơ" in trait_norm and v == 1:
        return "loại 1 / hạng cao nhất theo TCVN xơ bông"
    return None


def annotate_agronomic_scale(trait_name: str, value_text: str) -> str:
    """Bổ sung giải nghĩa ngắn gọn bằng tiếng Việt cho các giá trị dạng `cấp X` / `điểm X`."""
    raw = str(value_text or "").strip()
    if not raw:
        return raw

    match = _GRADE_RE.search(raw)
    if not match:
        return raw

    val_norm = norm_vi_key(raw)
    # Bảo vệ idempotent: nếu chuỗi đã có mô tả định tính thì giữ nguyên.
    if any(marker in val_norm for marker in _ALREADY_EXPLAINED_MARKERS):
        return raw

    trait_norm = norm_vi_key(trait_name or "")
    try:
        lo = _to_float(match.group(1))
        hi = _to_float(match.group(2)) if match.group(2) else None
    except ValueError:
        return raw

    desc_lo = _explain_level(trait_norm, val_norm, lo)
    if not desc_lo:
        return raw

    if hi is not None and hi != lo:
        desc_hi = _explain_level(trait_norm, val_norm, hi)
        if desc_hi and desc_hi != desc_lo:
            explanation = f"{desc_lo} đến {desc_hi}"
        else:
            explanation = desc_lo
    else:
        explanation = desc_lo

    # Nếu chuỗi kết thúc bằng ngoặc chứa đúng cụm cấp/điểm (vd "2,6% (cấp 1)"), chèn vào trong ngoặc và bỏ ngoặc lồng nhau.
    if raw.endswith(")") and match.end() == len(raw) - 1:
        flat_expl = re.sub(r"\s*\(([^()]+)\)", r", \1", explanation)
        return f"{raw[:-1]}: {flat_expl})"
    return f"{raw} ({explanation})"
