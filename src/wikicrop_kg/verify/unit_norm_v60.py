"""WikiCrop-KG v6.0 — Physical & domain unit normalization preserving original values (F-79)."""

from __future__ import annotations

import copy
import re
from typing import Any

from wikicrop_kg.canonicalize.edc_canonicalizer import (
    is_regional_unconverted_unit,
    normalize_chemical_ocr_text,
)
from wikicrop_kg.verify.physics_unit_gate import _PHYSICS_BOUNDS

_CALENDAR_MONTH_RAW_RE = re.compile(r"\btháng\s*\d{1,2}", re.IGNORECASE)
_CALENDAR_YEAR_ATTR_RE = re.compile(
    r"(?:năm\s*hoàn\s*thiện|năm\s*lai\s*tạo|năm\s*nhập\s*nội|năm\s*công\s*nhận|"
    r"năm\s*chọn\s*tạo|năm\s*phát\s*hiện|năm\s*giải\s*trình\s*tự|năm\s*ra\s*đời|"
    r"năm\s*phóng\s*thích|năm\s*đăng\s*ký|năm\s*ban\s*hành|năm\s*xuất\s*bản)",
    re.IGNORECASE,
)
_SEASON_ATTR_RE = re.compile(r"(?:thời\s*vụ|mùa\s*vụ|tháng\s*thu\s*hoạch|lịch\s*gieo)", re.IGNORECASE)
_RAINFALL_ATTR_RE = re.compile(r"(?:lượng\s*mưa|vũ\s*lượng|mưa)", re.IGNORECASE)
_SALINITY_ATTR_RE = re.compile(r"(?:chịu\s*mặn|độ\s*mặn|\bmặn\b)", re.IGNORECASE)
_BRIX_ATTR_RE = re.compile(r"brix", re.IGNORECASE)
_YIELD_ATTR_RE = re.compile(r"(?:năng\s*suất|sản\s*lượng)", re.IGNORECASE)
_PH_ATTR_RE = re.compile(r"\bph\b", re.IGNORECASE)
_TEMP_ATTR_RE = re.compile(r"(?:nhiệt\s*độ|\bnhiệt\b)", re.IGNORECASE)

# Explicit OCR degree artifacts (does NOT match normal 0 °C / 20°C / 22-30°C / 23-29o C)
_OCR_ZERO_C_RE = re.compile(
    r"(?:(?<!\d)0\s*C\b|\b\d+0\s*C\b)",
)
_OCR_LETTER_OC_UNIT_RE = re.compile(r"^(?:0\s*c)$", re.IGNORECASE)
_NON_BIO_HEAT_ATTR_RE = re.compile(
    r"(?:làm\s*giảm\s*chất\s*độc|chế\s*biến|sấy|rang|nấu|đun|chiên|hấp|luộc|khử\s*trùng|tiệt\s*trùng|nướng|phá\s*hủy)",
    re.IGNORECASE,
)
_COOKING_VERB_PREFIX_RE = re.compile(
    r"(?:đun|nấu|sôi|rang|hấp|chiên|nướng|tiệt\s*trùng|khử\s*trùng)",
    re.IGNORECASE,
)
_OCR_TEMP_SCRUB_RE = re.compile(r"(?<![a-zA-Z0-9°º])(\d{1,2})0\s*[Cc]\b")
_DIMLESS_PCT_RE = re.compile(r"(?:tỷ\s*lệ|hàm\s*lượng|phần\s*trăm)", re.IGNORECASE)
_DIMLESS_DEG_RE = re.compile(r"(?:vĩ\s*tuyến|kinh\s*tuyến|\bgóc\b)", re.IGNORECASE)
_DIMLESS_RATIO_RE = re.compile(r"(?:hệ\s*số|tỷ\s*số|chỉ\s*số)", re.IGNORECASE)
_DIMLESS_SCORE_RE = re.compile(r"(?:điểm|cấp|mức|bậc|mẫu\s*hoa)", re.IGNORECASE)

_NON_TEMP_UNIT_LOWER = frozenset({
    "ngày", "tuần", "tháng", "năm", "giờ", "phút",
    "%", "phần trăm", "‰", "mm", "mm/năm", "mm/tháng",
    "cm", "dm", "m", "cm²", "tấn/ha", "tạ/ha", "kg/ha", "cây/ha", "ph",
})

_SIMPLE_UNIT_MAP: dict[str, tuple[str, float]] = {
    "tấn/ha": ("tấn/ha", 1.0),
    "tấn quả/ha": ("tấn/ha", 1.0),
    "tấn hạt/ha": ("tấn/ha", 1.0),
    "tấn củ/ha": ("tấn/ha", 1.0),
    "tấn/hecta": ("tấn/ha", 1.0),
    "tấn trên ha": ("tấn/ha", 1.0),
    "tấn trên hecta": ("tấn/ha", 1.0),
    "tấn/ha/vụ": ("tấn/ha", 1.0),
    "tấn/ha/năm": ("tấn/ha/năm", 1.0),
    "tạ/ha": ("tấn/ha", 0.1),
    "ta/ha": ("tấn/ha", 0.1),
    "g/lít nước": ("g/lít", 1.0),
    "g/l nước": ("g/lít", 1.0),
    "g/lít": ("g/lít", 1.0),
    "g/l": ("g/lít", 1.0),
    "ml/lít nước": ("ml/lít", 1.0),
    "ml/l nước": ("ml/lít", 1.0),
    "ml/lít": ("ml/lít", 1.0),
    "ml/l": ("ml/lít", 1.0),
    "cây/ha": ("cây/ha", 1.0),
    "vạn cây/ha": ("cây/ha", 10000.0),
    "cây/m2": ("cây/ha", 10000.0),
    "cây/m²": ("cây/ha", 10000.0),
    "cm2": ("cm²", 1.0),
    "cm²": ("cm²", 1.0),
    "cm": ("cm", 1.0),
    "dm": ("cm", 10.0),
    "m": ("cm", 100.0),
    "mét": ("cm", 100.0),
    "mm": ("cm", 0.1),
    "ngày": ("ngày", 1.0),
    "tuần": ("ngày", 7.0),
    "tháng": ("ngày", 30.0),
    "năm": ("ngày", 365.0),
    "kg": ("kg", 1.0),
    "g": ("g", 1.0),
    "gam": ("g", 1.0),
    "gram": ("g", 1.0),
    "mg/100g": ("mg/100g", 1.0),
    "mg/100 g": ("mg/100g", 1.0),
    "mg/kg": ("mg/kg", 1.0),
    "ppm": ("mg/kg", 1.0),
    "g/100g": ("%", 1.0),
    "g/100 g": ("%", 1.0),
    "%": ("%", 1.0),
    "phần trăm": ("%", 1.0),
    "‰": ("‰", 1.0),
    "phần nghìn": ("‰", 1.0),
    "ph": ("pH", 1.0),
    "°c": ("°C", 1.0),
    "ºc": ("°C", 1.0),
    "º c": ("°C", 1.0),
    "oc": ("°C", 1.0),
    "o c": ("°C", 1.0),
    "độ c": ("°C", 1.0),
    "c": ("°C", 1.0),
    "kcal/100g": ("kcal/100g", 1.0),
    "kcal/100 g": ("kcal/100g", 1.0),
    "calo/100g": ("kcal/100g", 1.0),
    "kg/ha": ("kg/ha", 1.0),
    "kg/cây": ("kg/cây", 1.0),
    "kg/cây/năm": ("kg/cây/năm", 1.0),
}


def _clean_unit(unit_raw: str) -> str:
    s = normalize_chemical_ocr_text((unit_raw or "").strip())
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"\s*/\s*", "/", s)
    return s


def _scale_val(val: Any, factor: float) -> float | None:
    if val is None:
        return None
    return round(float(val) * factor, 6)


def _detect_temp_ocr_suspect(
    attr: str,
    raw_value: str,
    unit_low: str,
    canonical_unit: str,
    vmin: float | None,
    vmax: float | None,
) -> bool:
    if canonical_unit == "°Brix":
        return bool((vmax is not None and vmax >= 60.0) or (vmin is not None and vmin >= 60.0))
    if unit_low in _NON_TEMP_UNIT_LOWER:
        return False
    is_temp = canonical_unit == "°C" or bool(_TEMP_ATTR_RE.search(attr)) or bool(_OCR_LETTER_OC_UNIT_RE.match(unit_low))
    if not is_temp:
        return False
    if _OCR_LETTER_OC_UNIT_RE.match(unit_low):
        return True
    has_real_degree = ("°" in unit_low) or ("º" in unit_low) or ("°" in raw_value) or ("º" in raw_value)
    if _NON_BIO_HEAT_ATTR_RE.search(attr) and has_real_degree:
        return False
    if vmax is not None and (vmax >= 100.0 or vmax <= -20.0):
        return True
    if vmin is not None and (vmin >= 100.0 or vmin <= -20.0):
        return True
    # Only flag genuine missing-degree artifacts (e.g. '130 C', '220 C', '-50C', '0 C'); never flag '0 °C' or '23-29o C'
    if has_real_degree:
        return False
    combined = f"{raw_value} {unit_low}"
    return bool(_OCR_ZERO_C_RE.search(combined))


def normalize_observation_unit_v60(obs: dict[str, Any]) -> dict[str, Any]:
    """Normalize an observation's unit without silently altering original raw/min/max values."""
    out = copy.deepcopy(obs)
    attr = str(out.get("attribute_canonical") or out.get("trait_name") or "")
    raw_value = str(out.get("raw_value") or "")
    unit_raw = str(out.get("unit_raw") or "")
    unit_clean = _clean_unit(unit_raw)
    unit_low = unit_clean.lower()

    vmin = float(out["gia_tri_min"]) if out.get("gia_tri_min") is not None else None
    vmax = float(out["gia_tri_max"]) if out.get("gia_tri_max") is not None else None

    out["raw_value"] = raw_value
    out["unit_raw"] = unit_raw
    out["gia_tri_min"] = vmin
    out["gia_tri_max"] = vmax
    out["ocr_temp_suspect"] = False
    out["unit_anomaly"] = False

    if vmin is None and vmax is None:
        out.setdefault("canonical_unit", unit_clean)
        out.setdefault("canonical_value_min", None)
        out.setdefault("canonical_value_max", None)
        out["unit_conversion_status"] = "non_numeric"
        return out

    # 1. Regional units (sào/công): never convert (2.7x-3.6x regional variance)
    if is_regional_unconverted_unit(unit_clean):
        out["canonical_unit"] = unit_clean
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "unconverted"
        return out

    # 2. Rainfall mm / mm/năm / mm/tháng: preserve (do NOT convert to cm)
    if _RAINFALL_ATTR_RE.search(attr) and unit_low in {"mm", "mm/năm", "mm/tháng", "mm/nam", "mm/thang"}:
        canon_u = "mm/năm" if "năm" in unit_low or "nam" in unit_low else (
            "mm/tháng" if "tháng" in unit_low or "thang" in unit_low else "mm"
        )
        out["canonical_unit"] = canon_u
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out
    if unit_low in {"mm/năm", "mm/tháng"}:
        out["canonical_unit"] = unit_low
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out

    # 3. Brix: never collapse to '%'
    if _BRIX_ATTR_RE.search(unit_low) or (_BRIX_ATTR_RE.search(attr) and unit_low in {"", "%", "độ"}):
        out["canonical_unit"] = "°Brix"
        out["ocr_temp_suspect"] = _detect_temp_ocr_suspect(attr, raw_value, unit_low, "°Brix", vmin, vmax)
        if out["ocr_temp_suspect"]:
            out["canonical_value_min"] = None
            out["canonical_value_max"] = None
            out["unit_conversion_status"] = "suspect_ocr"
            out["unit_anomaly"] = True
        else:
            out["canonical_value_min"] = vmin
            out["canonical_value_max"] = vmax
            out["unit_conversion_status"] = "canonical"
        return out

    # 4. Calendar months ("tháng 11-12" or thời vụ + tháng)
    if _CALENDAR_MONTH_RAW_RE.search(raw_value) or (_SEASON_ATTR_RE.search(attr) and unit_low == "tháng"):
        out["canonical_unit"] = "calendar_month"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out

    # 4b. Calendar years (do NOT multiply year numbers by 365 days)
    if _CALENDAR_YEAR_ATTR_RE.search(attr) or (
        unit_low == "năm" and vmin is not None and 1800.0 <= vmin <= 2100.0
    ):
        out["canonical_unit"] = "calendar_year"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out

    # 5. Salinity (% -> ‰ for mặn/chịu mặn)
    if _SALINITY_ATTR_RE.search(attr) and unit_low in {"%", "‰", "phần nghìn"}:
        out["canonical_unit"] = "‰"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out

    # 6. pH with empty unit
    if not unit_low and _PH_ATTR_RE.search(attr):
        out["canonical_unit"] = "pH"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out

    # 7. Energy anomaly check (calo/100mg or absurd kcal/100g)
    if "calo" in unit_low or "kcal" in unit_low:
        if "100mg" in unit_low or "100 mg" in unit_low:
            out["unit_anomaly"] = True
        if vmax is not None and vmax > 900.0:
            out["unit_anomaly"] = True

    # 8. kg/ha for yield converts to tấn/ha; otherwise kept as kg/ha (dosage/fertilizer)
    if unit_low == "kg/ha" and _YIELD_ATTR_RE.search(attr):
        out["canonical_unit"] = "tấn/ha"
        out["canonical_value_min"] = _scale_val(vmin, 0.001)
        out["canonical_value_max"] = _scale_val(vmax, 0.001)
        out["unit_conversion_status"] = "canonical"
        return out

    # 9. General SI / agronomic mapping
    if unit_low in _SIMPLE_UNIT_MAP:
        canon_u, factor = _SIMPLE_UNIT_MAP[unit_low]
        out["canonical_unit"] = canon_u
        out["canonical_value_min"] = _scale_val(vmin, factor)
        out["canonical_value_max"] = _scale_val(vmax, factor)
        out["ocr_temp_suspect"] = _detect_temp_ocr_suspect(attr, raw_value, unit_low, canon_u, vmin, vmax)
        if out["ocr_temp_suspect"]:
            out["canonical_value_min"] = None
            out["canonical_value_max"] = None
            out["unit_conversion_status"] = "suspect_ocr"
            out["unit_anomaly"] = True
        else:
            comparison_type = str(out.get("comparison_type") or "").strip().lower()
            is_relative_cmp = comparison_type in {"relative_delta", "relative_ratio"}
            bounds = _PHYSICS_BOUNDS.get(canon_u) or _PHYSICS_BOUNDS.get(canon_u.lower())
            if not is_relative_cmp and bounds is not None and not _NON_BIO_HEAT_ATTR_RE.search(attr):
                b_lo, b_hi = bounds
                cmin = out["canonical_value_min"]
                cmax = out["canonical_value_max"]
                if (cmin is not None and (cmin < b_lo or cmin > b_hi)) or (cmax is not None and (cmax < b_lo or cmax > b_hi)):
                    out["unit_anomaly"] = True
                    out["unit_conversion_status"] = "physics_outlier"
                else:
                    out["unit_conversion_status"] = "canonical"
            else:
                out["unit_conversion_status"] = "canonical"
        return out

    # 10. OCR temperature unit literal ('0c' / '0 c')
    if _OCR_LETTER_OC_UNIT_RE.match(unit_low):
        out["canonical_unit"] = "°C"
        out["canonical_value_min"] = None
        out["canonical_value_max"] = None
        out["unit_conversion_status"] = "suspect_ocr"
        out["unit_anomaly"] = True
        out["ocr_temp_suspect"] = True
        return out

    # 11. Dimensionless numeric observations (preserve raw_value/unit_raw untouched, F-79)
    if not unit_clean:
        val_ref = vmax if vmax is not None else vmin
        if _DIMLESS_PCT_RE.search(attr) and val_ref is not None and 0.0 <= val_ref <= 100.0:
            canon_dim = "%"
        elif _DIMLESS_DEG_RE.search(attr):
            canon_dim = "°"
        elif _DIMLESS_RATIO_RE.search(attr):
            canon_dim = "ratio"
        elif _DIMLESS_SCORE_RE.search(attr):
            canon_dim = "score"
        else:
            canon_dim = "count"
        out["canonical_unit"] = canon_dim
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return out

    out["canonical_unit"] = unit_clean
    out["ocr_temp_suspect"] = _detect_temp_ocr_suspect(attr, raw_value, unit_low, unit_clean, vmin, vmax)
    if out["ocr_temp_suspect"]:
        out["canonical_value_min"] = None
        out["canonical_value_max"] = None
        out["unit_conversion_status"] = "suspect_ocr"
        out["unit_anomaly"] = True
    else:
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
    return out


def scrub_ocr_temp_label(text: str) -> str:
    """Repair OCR degree-as-zero temperature labels (e.g. '150C' -> '15°C') while preserving real cooking/sterilization 100 C."""
    raw = str(text or "")
    if not raw:
        return ""

    def _replace(match: re.Match[str]) -> str:
        digits = match.group(1)
        prefix = raw[max(0, match.start() - 40):match.start()]
        if digits == "10" and _COOKING_VERB_PREFIX_RE.search(prefix):
            return match.group(0)
        return f"{digits}°C"

    return _OCR_TEMP_SCRUB_RE.sub(_replace, raw)
