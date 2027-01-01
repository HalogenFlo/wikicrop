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
from wikicrop_kg.verify.unit_registry import (
    detect_attribute_contexts,
    get_non_temp_units_norm,
    get_simple_unit_map,
)

_CALENDAR_MONTH_RAW_RE = re.compile(r"\btháng\s*\d{1,2}", re.IGNORECASE)

# Explicit OCR degree artifacts (does NOT match normal 0 °C / 20°C / 22-30°C / 23-29o C)
_OCR_ZERO_C_RE = re.compile(
    r"(?:(?<!\d)0\s*C\b|\b\d+0\s*C\b)",
)
_OCR_LETTER_OC_UNIT_RE = re.compile(r"^(?:0\s*c)$", re.IGNORECASE)
_OCR_TEMP_SCRUB_RE = re.compile(r"(?<![a-zA-Z0-9])([1-5]\d)0\s*[Cc]\b")
_OCR_ANGLE_SCRUB_RE = re.compile(
    r"(?P<prefix>"
    r"\b(?:lệch\s+)?góc"
    r"(?:\s+(?:độ(?:\s+lá)?|lá|cành|nghiêng|mở|phân\s+cành))?"
    r"(?:\s*(?::|khoảng|từ|đến|tới|lớn(?:\s+hơn)?|nhỏ(?:\s+hơn)?|trên|dưới|[><=≈~≥≤]"
    r"|(?:\d+(?:[.,]\d+)?\s*°?\s*[-–—]\s*)))*"
    r"\s*"
    r")"
    r"(?<![\d.,])(?P<deg>[1-8]\d)0(?!\d)"
    r"(?!\s*[°º])"
    r"(?!\s*(?:cm|mm|m|km|kg|g|mg|l|ml|ha|ngày|tháng|năm)\b)",
    re.IGNORECASE,
)

_NON_TEMP_UNIT_LOWER: frozenset[str] = get_non_temp_units_norm()

_SIMPLE_UNIT_MAP: dict[str, tuple[str, float]] = get_simple_unit_map()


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
    attr_ctxs = detect_attribute_contexts(attr)
    is_temp = canonical_unit == "°C" or ("temperature" in attr_ctxs) or bool(_OCR_LETTER_OC_UNIT_RE.match(unit_low))
    if not is_temp:
        return False
    if _OCR_LETTER_OC_UNIT_RE.match(unit_low):
        return True
    has_real_degree = ("°" in unit_low) or ("º" in unit_low) or ("°" in raw_value) or ("º" in raw_value)
    if "non_bio_heat" in attr_ctxs and has_real_degree:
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

    # Repair stale 10x OCR temperature numbers when cleaned raw_value already has valid °C numbers
    _ocr_deg_unit = unit_low in {"0c", "0 c", "oc"}
    if _ocr_deg_unit and (vmin is None or (-15.0 <= vmin <= 60.0)) and (vmax is None or (-15.0 <= vmax <= 60.0)):
        unit_raw = "°C"
        unit_clean = "°C"
        unit_low = "°c"
        out["unit_raw"] = "°C"
    if "°C" in raw_value or ("ºC" in raw_value):
        _parsed_c = [
            float(x.replace(",", "."))
            for x in re.findall(r"(?<![0-9])-\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?", raw_value)
        ]
        if _parsed_c and all(-15.0 <= v <= 60.0 for v in _parsed_c):
            _needs_repair = False
            if vmin is not None and (vmin >= 100.0 or vmin <= -20.0) and any(abs(vmin - p * 10.0) <= 0.5 for p in _parsed_c):
                vmin = next(p for p in _parsed_c if abs(vmin - p * 10.0) <= 0.5)
                _needs_repair = True
            if vmax is not None and (vmax >= 100.0 or vmax <= -20.0) and any(abs(vmax - p * 10.0) <= 0.5 for p in _parsed_c):
                vmax = next(p for p in _parsed_c if abs(vmax - p * 10.0) <= 0.5)
                _needs_repair = True
            if _needs_repair or _ocr_deg_unit or unit_low == "c":
                unit_raw = "°C"
                unit_clean = "°C"
                unit_low = "°c"
                out["unit_raw"] = "°C"
                out["gia_tri_min"] = vmin
                out["gia_tri_max"] = vmax

    _CANONICAL_UNIT_CASE_MAP = {
        "kcal": "kcal",
        "loài": "loài",
        "bông/m2": "bông/m²",
        "m3/ha": "m³/ha",
        "cây/m2": "cây/m²",
        "hạt/m2": "hạt/m²",
    }

    def _finish() -> dict[str, Any]:
        cu = str(out.get("canonical_unit") or "").strip()
        if cu:
            cu_norm = _CANONICAL_UNIT_CASE_MAP.get(cu.lower())
            if cu_norm:
                out["canonical_unit"] = cu_norm
        if out.get("unit_anomaly") is True:
            out["canonical_value_min"] = None
            out["canonical_value_max"] = None
        return out

    attr_ctxs = detect_attribute_contexts(attr)
    comparison_type = str(out.get("comparison_type") or "").strip().lower()
    differential_cues = ("s\u1edbm h\u01a1n", "mu\u1ed9n h\u01a1n", "ch\u1eadm h\u01a1n", "nhanh h\u01a1n", "gi\u1ea3m ", "t\u0103ng th\u00eam", "cao h\u01a1n", "th\u1ea5p h\u01a1n")
    geographic_latitude = "\u0076\u0129 \u0111\u1ed9" in attr.lower() or "vi do" in attr.lower()
    nonnegative_magnitude = bool(attr_ctxs.intersection({"duration", "dimless_pct", "yield"})) or any(
        cue in attr.lower() for cue in ("th\u1eddi gian", "n\u0103ng su\u1ea5t", "s\u1ea3n l\u01b0\u1ee3ng", "ph\u1ea7n tr\u0103m", "t\u1ef7 l\u1ec7", "t\u1ec9 l\u1ec7")
    )
    is_relative_delta = (
        comparison_type == "relative_delta"
        or any(cue in raw_value.lower() for cue in differential_cues)
        or (not geographic_latitude and nonnegative_magnitude and ((vmin is not None and vmin < 0) or (vmax is not None and vmax < 0)))
    )
    if is_relative_delta:
        out["comparison_type"] = "relative_delta"
        out["canonical_value_min"] = None
        out["canonical_value_max"] = None
        out["unit_conversion_status"] = "relative_delta"
        return _finish()

    if vmin is None and vmax is None:
        if _detect_temp_ocr_suspect(attr, raw_value, unit_low, unit_clean, vmin, vmax):
            out["canonical_unit"] = unit_clean or "°C"
            out["ocr_temp_suspect"] = True
            out["unit_anomaly"] = True
            out["unit_conversion_status"] = "suspect_ocr"
            return _finish()
        out.setdefault("canonical_unit", unit_clean)
        out.setdefault("canonical_value_min", None)
        out.setdefault("canonical_value_max", None)
        out["unit_conversion_status"] = "non_numeric"
        return _finish()

    # 1. Regional units (sào/công): never convert (2.7x-3.6x regional variance)
    if is_regional_unconverted_unit(unit_clean):
        out["canonical_unit"] = unit_clean
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "unconverted"
        return _finish()

    unit_ctxs = detect_attribute_contexts(unit_low, include_semantic_fallback=False)

    # 2. Rainfall mm / mm/năm / mm/tháng: preserve (do NOT convert to cm)
    if "rainfall" in attr_ctxs and unit_low in {"mm", "mm/năm", "mm/tháng", "mm/nam", "mm/thang"}:
        canon_u = "mm/năm" if "năm" in unit_low or "nam" in unit_low else (
            "mm/tháng" if "tháng" in unit_low or "thang" in unit_low else "mm"
        )
        out["canonical_unit"] = canon_u
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return _finish()
    if unit_low in {"mm/năm", "mm/tháng"}:
        out["canonical_unit"] = unit_low
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return _finish()

    # 3. Brix: never collapse to '%'
    if "brix" in unit_ctxs or ("brix" in attr_ctxs and unit_low in {"", "%", "độ"}):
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
        return _finish()

    # 4. Calendar months ("tháng 11-12" or thời vụ + tháng)
    if _CALENDAR_MONTH_RAW_RE.search(raw_value) or ("season_month" in attr_ctxs and unit_low == "tháng"):
        out["canonical_unit"] = "calendar_month"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return _finish()

    # 4b. Calendar years (do NOT multiply year numbers by 365 days)
    if "calendar_year" in attr_ctxs or (
        unit_low == "năm" and vmin is not None and 1800.0 <= vmin <= 2100.0
    ):
        out["canonical_unit"] = "calendar_year"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return _finish()

    # 5. Salinity (% -> ‰ for mặn/chịu mặn), never converting percentage ratios/changes
    _sal_ratio_ctx = bool(
        re.search(
            r"\b(?:tỷ\s+lệ|ty\s+le|sống\s+sót|nảy\s+mầm|giảm|tăng|hao\s+hụt|thiệt\s+hại|đậu\s+quả|đậu\s+trái|gạo\s+nguyên|hạt\s+chắc|ẩm\s+độ|độ\s+ẩm)\b",
            f"{attr} {raw_value}".lower(),
        )
    )
    if "salinity" in attr_ctxs and unit_low in {"%", "‰", "phần nghìn"} and not _sal_ratio_ctx:
        out["canonical_unit"] = "‰"
        real_percent = "g/l" in raw_value.lower() or "g/l\u00edt" in raw_value.lower() or "g/lit" in raw_value.lower()
        max_value = max((value for value in (vmin, vmax) if value is not None), default=None)
        multiply = unit_low == "%" and (real_percent or (max_value is not None and max_value <= 1.2))
        out["canonical_value_min"] = _scale_val(vmin, 10.0) if multiply else vmin
        out["canonical_value_max"] = _scale_val(vmax, 10.0) if multiply else vmax
        out["unit_conversion_status"] = "canonical" if multiply or unit_low != "%" else "ocr_permille_symbol"
        return _finish()

    # 6. pH with empty unit
    if not unit_low and "ph" in attr_ctxs:
        out["canonical_unit"] = "pH"
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return _finish()

    # 7. Energy anomaly check (calo/100mg or absurd kcal/100g)
    if "calo" in unit_low or "kcal" in unit_low:
        if "100mg" in unit_low or "100 mg" in unit_low:
            out["unit_anomaly"] = True
        if vmax is not None and vmax > 900.0:
            out["unit_anomaly"] = True

    # 8. kg/ha for yield converts to tấn/ha; otherwise kept as kg/ha (dosage/fertilizer)
    if unit_low == "kg/ha" and "yield" in attr_ctxs:
        out["canonical_unit"] = "tấn/ha"
        out["canonical_value_min"] = _scale_val(vmin, 0.001)
        out["canonical_value_max"] = _scale_val(vmax, 0.001)
        out["unit_conversion_status"] = "canonical"
        return _finish()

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
            if not is_relative_cmp and bounds is not None and "non_bio_heat" not in attr_ctxs:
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
        return _finish()

    # 10. OCR temperature unit literal ('0c' / '0 c')
    if _OCR_LETTER_OC_UNIT_RE.match(unit_low):
        out["canonical_unit"] = "°C"
        out["canonical_value_min"] = None
        out["canonical_value_max"] = None
        out["unit_conversion_status"] = "suspect_ocr"
        out["unit_anomaly"] = True
        out["ocr_temp_suspect"] = True
        return _finish()

    # 11. Dimensionless numeric observations (preserve raw_value/unit_raw untouched, F-79)
    if not unit_clean:
        val_ref = vmax if vmax is not None else vmin
        if "dimless_pct" in attr_ctxs and val_ref is not None and 0.0 <= val_ref <= 100.0:
            canon_dim = "%"
        elif "dimless_deg" in attr_ctxs:
            canon_dim = "°"
        elif "dimless_ratio" in attr_ctxs:
            canon_dim = "ratio"
        elif "dimless_score" in attr_ctxs:
            canon_dim = "score"
        else:
            canon_dim = "count"
        out["canonical_unit"] = canon_dim
        out["canonical_value_min"] = vmin
        out["canonical_value_max"] = vmax
        out["unit_conversion_status"] = "canonical"
        return _finish()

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
    return _finish()



def scrub_ocr_angle_and_punct(text: str) -> str:
    """Repair degree-as-zero OCR in angle contexts and remove common OCR/wikitext debris."""
    raw = str(text or "")
    if not raw:
        return ""
    while True:
        updated = _OCR_ANGLE_SCRUB_RE.sub(r"\g<prefix>\g<deg>°", raw)
        if updated == raw:
            break
        raw = updated
    raw = raw.replace(",.", ".")
    raw = re.sub(r"(?<!\.)\.\.(?!\.)", ".", raw)
    raw = re.sub(r"(?m)^\s*!\s*H\s*$", "", raw)
    raw = re.sub(r"(?m)^\s*!\s*H(?=\s|$)", "", raw)
    return raw


_OCR_LETTER_O_TEMP_RE = re.compile(r"\b(\d{1,2}(?:\s*[-–]\s*\d{1,2})?)\s*[oO]\s*[Cc]\b")
_OCR_SINGLE_DIGIT_TEMP_RE = re.compile(r"(?<![a-zA-Z0-9])([1-9])0\s*C(?![a-zA-ZÀ-ỹ0-9])")
_OCR_TEMP_CUE_PREFIX_RE = re.compile(
    r"(?:nhiệt\s+độ(?:\s+(?:khoảng|từ|ở|dưới|trên))?|âm|lạnh|bảo\s+quản(?:\s+(?:ở|tại|trong))?|mát|đến|tới|[-–])\s*:?\s*$",
    re.IGNORECASE,
)
_OCR_TEMP_RANGE_SUFFIX_RE = re.compile(r"^\s*[-–]\s*\d")


def scrub_ocr_temp_label(text: str) -> str:
    """Repair OCR degree-as-zero temperature labels while preserving cooking/sterilization 100 C."""
    raw = str(text or "")
    if not raw:
        return ""
    raw = _OCR_LETTER_O_TEMP_RE.sub(lambda m: f"{m.group(1)}°C", raw)

    def _replace(match: re.Match[str]) -> str:
        digits = match.group(1)
        prefix = raw[max(0, match.start() - 40) : match.start()]
        prefix_low = prefix.lower()
        if digits == "10" and (
            "cooking_heat" in detect_attribute_contexts(prefix, include_semantic_fallback=False)
            or any(
                cue in prefix_low
                for cue in ("đun", "sôi", "tiệt trùng", "nấu", "cooking", "boil")
            )
        ):
            return match.group(0)
        return f"{digits}°C"

    raw = _OCR_TEMP_SCRUB_RE.sub(_replace, raw)

    def _replace_single_digit(match: re.Match[str]) -> str:
        prefix = raw[max(0, match.start() - 40) : match.start()]
        suffix = raw[match.end() : match.end() + 12]
        if _OCR_TEMP_CUE_PREFIX_RE.search(prefix) or _OCR_TEMP_RANGE_SUFFIX_RE.match(suffix):
            return f"{match.group(1)}°C"
        return match.group(0)

    return _OCR_SINGLE_DIGIT_TEMP_RE.sub(_replace_single_digit, raw)
