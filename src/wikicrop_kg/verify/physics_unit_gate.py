"""Stage 4 (Gate 2): Chuẩn hóa vật lý/đơn vị, bảo toàn đơn vị vùng miền (sào/công), gắn cờ lỗi OCR nhiệt độ & mâu thuẫn."""

from __future__ import annotations

import re
from typing import Any

from wikicrop_kg.canonicalize.edc_canonicalizer import (
    EdcCanonicalizer,
    _concept_lookup_key,
    is_regional_unconverted_unit,
    normalize_concept_surface,
)
from wikicrop_kg.core.json_utils import norm_vi_key

_TEMP_OCR_ARTIFACT_RE = re.compile(r"(?<!\w)-?\d*[0O]\s*C\b", re.IGNORECASE)
_SPACED_OCR_TEMP_UNIT_RE = re.compile(r"(?<=\d)\s+[0O]\s*C\b", re.IGNORECASE)
_TEMP_CONTEXT_RE = re.compile(r"(?:temp|nhi\u1ec7t|\u0111\u1ed9\s*c|\u00b0c|oc|0c)", re.IGNORECASE)
_OCR_DEGREE_RANGE_RE = re.compile(
    r"(?:\b\d{1,2}\s*[-–]\s*[123]\d0\s*°?\s*C\b"
    r"|(?<!\w)(?:[1-4]\d0|[6-9]0)\s*C\b\s*[-–]\s*(?:[1-4]\d0|[6-9]0)\s*C\b"
    r"|\b\d+(?:\s*[-–]\s*\d+)?\s*[0oO]\s*[Cc]\b"
    r"|-50\s*C\b)",
    re.IGNORECASE,
)
_OCR_DEGREE_SINGLE_RE = re.compile(
    r"(?<!\w)(?:(?:[1-4]\d0|[6-9]0)\s*C|\d+[0oO]\s*C)\b",
    re.IGNORECASE,
)
_EXPANDED_OCR_0OC_RE = re.compile(r"\b\d+(?:\s*[-–]\s*\d+)?\s*[0oO][Cc]\b|\b(?:1[4-9]0|[2-4]\d0|[4-9]0)\s*C\b", re.IGNORECASE)
_OCR_AG_TEMP_HINT_RE = re.compile(
    r"(?:nhiệt\s*độ|bảo\s*quản|kho\s*(?:mát|lạnh)|chết|sinh\s*trưởng|rụng\s*hoa|ra\s*hoa|nảy\s*mầm)",
    re.IGNORECASE,
)
_NON_TEMP_OCR_UNITS = frozenset({
    "tuần", "ngày", "tháng", "năm", "giờ", "phút",
    "%", "phần trăm", "g/100g", "mg/100g", "mg/kg", "ppm",
    "ph", "cm", "mm", "mm/năm", "dm", "m", "mét", "kg", "g",
    "tấn/ha", "tạ/ha", "kg/ha", "tấn/ha/năm", "cây/ha",
})


def has_ocr_degree_artifact(
    text: str,
    *,
    unit_raw: str = "",
    vmax: float | None = None,
    canonical_unit: str = "",
) -> bool:
    """Phát hiện lỗi OCR ký hiệu độ (° -> 0/o) cho nhiệt độ bảo quản/sinh thái và độ Brix phi lý."""
    cu = (canonical_unit or "").strip().lower()
    ur = (unit_raw or "").strip().lower()
    txt = text or ""
    if cu == "°brix" or "brix" in ur:
        return bool(vmax is not None and vmax > 90.0)
    if ur in _NON_TEMP_OCR_UNITS or (cu and cu not in {"°c", "c", "°brix"}):
        return False
    if _EXPANDED_OCR_0OC_RE.search(txt):
        return True
    if _OCR_DEGREE_RANGE_RE.search(txt):
        return True
    if _OCR_DEGREE_SINGLE_RE.search(txt) and _OCR_AG_TEMP_HINT_RE.search(txt):
        return True
    return bool(
        (cu in {"°c", "c"} or ur in {"0c", "oc", "0 c", "o c", "°c"})
        and vmax is not None
        and vmax >= 60.0
        and not any(w in txt.lower() for w in ("nấu", "luộc", "chiên", "rang", "sấy", "nước sôi"))
    )

# Ngưỡng vật lý hợp lý theo canonical_unit (vượt ngưỡng -> Tier 3 blocking thay vì xóa lặng lẽ)
_PHYSICS_BOUNDS: dict[str, tuple[float, float]] = {
    "pH": (2.0, 10.5),
    "%": (0.0, 100.0),
    "ngày": (0.01, 50000.0),
    "cm": (0.0, 400000.0),
    "tấn/ha": (0.0001, 250.0),
    "tấn/ha/năm": (0.001, 500.0),
    "cây/ha": (1.0, 20_000_000.0),
    "mm/năm": (10.0, 15_000.0),
    "kg/cây/năm": (0.01, 5_000.0),
    "quả/cây/năm": (0.1, 50_000.0),
    "g/100 hạt": (0.01, 5_000.0),
    "hạt/kg": (1.0, 50_000_000.0),
    "°c": (-30.0, 65.0),
    "°C": (-30.0, 65.0),
}

_LOWER_OPEN_RE = re.compile(r"(?:trở lên|tối thiểu|ít nhất|lớn hơn|>=|≥|>|\btrên\b)", re.IGNORECASE)
_APPROX_RE = re.compile(r"\b(?:trên dưới|xấp xỉ|khoảng chừng|gần)\b", re.IGNORECASE)
_NON_MEASUREMENT_RAW_RE = re.compile(
    r"\b(?:gen|chỉ\s+thị|tháng\s+\d+|giải\s+thưởng|thế\s+giới|vitamin|gấp\s+\d+(?:[.,]\d+)?\s*lần|cấp\s+\d+|mẫu\s+\d+|chẻ\s+\d+)\b",
    re.IGNORECASE,
)
_STAT_OR_REL_RAW_RE = re.compile(
    r"(?:mức\s+tin\s+cậy\s+\d+(?:[.,]\d+)?\s*%|\bp\s*[<≤=]\s*0[.,]0\d|\blsd\b"
    r"|tương\s+đương\s+về\s+mặt\s+thống\s+kê"
    r"|bằng\s+(?:một\s+nửa|1/\d+|hai\s+lần)|gấp\s+\d+(?:[.,]\d+)?\s*lần)",
    re.IGNORECASE,
)
_ALNUM_CODE_RE = re.compile(r"\b(?!(?:\d+(?:[.,]\d+)?(?:mm|cm|dm|km|m|kg|g|mg|ha|ml|l|oc|0c)\b))[A-Za-z]{1,6}\d+[A-Za-z0-9]*\b")
_MIXED_TIME_RANGE_RE = re.compile(
    r"^\s*(?:từ|khoảng)?\s*(-?\d+(?:[.,]\d+)?)\s*(ngày|tuần|tháng|năm)\s*(?:đến|tới|-|–)\s*(-?\d+(?:[.,]\d+)?)\s*(ngày|tuần|tháng|năm)\s*$",
    re.IGNORECASE,
)
_TIME_DAYS = {"ngày": 1.0, "tuần": 7.0, "tháng": 30.0, "năm": 365.0}
_ZERO_LITERAL_RE = re.compile(r"(?<!\d)0(?:[.,]0+)?(?!\d)")
_VI_NUMBER_TOKEN_RE = re.compile(r"(?<![0-9])-?\d+(?:\.\d{3})*(?:[.,]\d+)?")


def _parse_vi_number(token: str) -> float | None:
    """Chuyển đổi chuỗi số tiếng Việt (vd '15.000.000', '4,8', '0.02') sang float."""
    s = (token or "").strip()
    if not s:
        return None
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    elif "," in s and "." not in s:
        s = s.replace(",", ".")
    elif "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def _parse_numeric_bounds_from_raw(
    raw_val: str,
    vmin: float | None,
    vmax: float | None,
    *,
    unit_raw: str = "",
    canonical_unit: str = "",
) -> tuple[float | None, float | None]:
    """Chuẩn hóa cận số học cho câu mở ('50 cm trở lên') và trích số khi LLM để trống min/max."""
    raw = (raw_val or "").strip()
    if (
        vmin == 0.0
        and vmax is not None
        and vmax > 0
        and not _APPROX_RE.search(raw)
        and _LOWER_OPEN_RE.search(raw)
        and not _ZERO_LITERAL_RE.search(raw)
    ):
        return vmax, None
    if vmin is not None or vmax is not None:
        return vmin, vmax
    if not raw or not any(ch.isdigit() for ch in raw):
        return None, None
    # Không tự đoán với biểu thức 2D / tỷ lệ / ngày tháng / lỗi OCR nhiệt độ
    if re.search(r"[×x:/=]", raw, re.IGNORECASE):
        return None, None

    # Khoảng thời gian đơn vị hỗn hợp ("8 tháng đến 1 năm") -> quy đổi khi hệ đơn vị chuẩn là 'ngày'
    m_mix = _MIXED_TIME_RANGE_RE.match(raw)
    if m_mix:
        n1 = _parse_vi_number(m_mix.group(1))
        n2 = _parse_vi_number(m_mix.group(3))
        if n1 is not None and n2 is not None:
            d1 = n1 * _TIME_DAYS[m_mix.group(2).lower()]
            d2 = n2 * _TIME_DAYS[m_mix.group(4).lower()]
            if (not unit_raw.strip()) and canonical_unit.strip().lower() in {"", "ngày"} and d1 <= d2:
                return d1, d2
        return None, None

    # Chặn trích số giả từ mã gen, chỉ thị phân tử, tháng lịch, năm giải thưởng, vitamin, hệ số so sánh hoặc câu văn dài không đơn vị
    if _NON_MEASUREMENT_RAW_RE.search(raw) or _ALNUM_CODE_RE.search(raw):
        return None, None
    if not unit_raw.strip() and not canonical_unit.strip() and (len(raw) > 35 or len(raw.split()) > 6):
        return None, None

    matches = list(_VI_NUMBER_TOKEN_RE.finditer(raw))
    nums = [n for n in (_parse_vi_number(m.group(0)) for m in matches) if n is not None]
    if not nums:
        return None, None
    if len(nums) == 2 and re.search(r"\d\s*(?:[-–]|đến|tới)\s*\d", raw, re.IGNORECASE):
        lo, hi = nums[0], nums[1]
        if lo <= hi:
            return lo, hi
        return None, None
    if len(nums) == 1:
        val = nums[0]
        if not unit_raw.strip() and not canonical_unit.strip() and re.fullmatch(r"(?:19\d{2}|20\d{2})", matches[0].group(0)):
            return None, None
        if _APPROX_RE.search(raw):
            return val, val
        num_escaped = re.escape(matches[0].group(0))
        adj_lower = re.search(
            rf"(?:(?:từ\s+khoảng|tối thiểu|ít nhất|lớn hơn|>=|≥|>|\btrên\b)\s*{num_escaped}|{num_escaped}(?:\s*[^\s\d]{{1,10}}){{0,2}}\s*trở\s+lên)",
            raw,
            re.IGNORECASE,
        )
        if adj_lower:
            return val, None
        adj_upper = re.search(
            rf"(?:(?:tối đa|nhỏ hơn|<=|≤|<|\bdưới\b)\s*{num_escaped}|{num_escaped}(?:\s*[^\s\d]{{1,10}}){{0,2}}\s*(?:trở\s+xuống))",
            raw,
            re.IGNORECASE,
        )
        if adj_upper:
            return None, val
        return val, val
    return None, None


_CALENDAR_MONTH_RE = re.compile(
    r"\b(?:từ\s+tháng|giữa\s+tháng|cuối\s+tháng|đầu\s+tháng|vào\s+tháng|tháng)\s*(\d{1,2})(?:\s*(?:[-–]|đến|tới)\s*(?:tháng\s*)?(\d{1,2}))?",
    re.IGNORECASE,
)
_CLOCK_HOURS_RE = re.compile(r"^\s*(?:từ\s+|khoảng\s+)?(\d{1,2})(?:\s*[-–]\s*(\d{1,2}))?\s*giờ\b", re.IGNORECASE)
_SALINITY_CONTEXT_RE = re.compile(r"\b(?:mặn|độ mặn|chịu mặn|nồng độ muối|salinity)\b", re.IGNORECASE)


def validate_observation_physics_and_units(
    obs: dict[str, Any],
    canonical_unit: str = "",
) -> dict[str, Any]:
    """Chuẩn hóa đơn vị cho QuanSatTinhTrang và phát hiện bất thường vật lý / lỗi OCR 0C/OC."""
    raw_val = str(obs.get("raw_value", ""))
    unit_raw = obs.get("unit_raw") or ""
    if not canonical_unit:
        canonical_unit = str(obs.get("canonical_unit") or "")
    vmin = obs.get("gia_tri_min") if obs.get("gia_tri_min") is not None else obs.get("value_min")
    vmax = obs.get("gia_tri_max") if obs.get("gia_tri_max") is not None else obs.get("value_max")

    temp_text = f"{raw_val} {unit_raw} {obs.get('trait_name', '')} {obs.get('trait', '')}"
    trait_text = f"{obs.get('trait_name', '')} {obs.get('trait', '')}"
    trait_low = trait_text.lower()
    ur_low_init = unit_raw.strip().lower()
    # Giữ mm / mm/năm cho lượng mưa và giữ °Brix cho độ ngọt/độ Brix
    if ("lượng mưa" in trait_low or "rainfall" in trait_low or re.search(r"\bmưa\b", trait_low)) and ur_low_init in {"mm", "mm/năm"}:
        canonical_unit = "mm/năm" if "năm" in ur_low_init else "mm"
    elif "brix" in ur_low_init or "brix" in trait_low:
        canonical_unit = "°Brix"
    temp_trait = bool(_TEMP_CONTEXT_RE.search(trait_text))
    canonical_is_temperature = canonical_unit.strip().lower() in {"c", "°c", "oc", "0c", "độ c"}
    canonical_is_non_temperature = bool(canonical_unit.strip()) and not canonical_is_temperature
    non_temp_context = re.search(r"\b(?:ph|cm|mm|kg|g|ha|%|phan hang|xep hang)\b", f"{trait_text} {unit_raw}", re.IGNORECASE)
    degree_like_raw = bool(re.fullmatch(r"\s*(?:trên|dưới|khoảng|>|<)?\s*-?\d+\s*[0O]?\s*C(?:\s*[-–]\s*-?\d+\s*[0O]?\s*C)?\s*", raw_val, re.IGNORECASE))
    is_temp_candidate = not canonical_is_non_temperature and (
        canonical_is_temperature or temp_trait or (degree_like_raw and not non_temp_context)
    )
    has_spaced_ocr_unit = bool(_SPACED_OCR_TEMP_UNIT_RE.search(raw_val))
    raw_for_probe = _SPACED_OCR_TEMP_UNIT_RE.sub("", raw_val).strip() if has_spaced_ocr_unit else raw_val
    raw_nums_probe = [float(m) for m in re.findall(r"(?<![0-9])-?\d+(?:\.\d+)?", f"{raw_for_probe} {unit_raw}")]

    existing_nums = [float(v) for v in (vmin, vmax) if v is not None]
    raw_nums_only = [float(m) for m in re.findall(r"(?<![0-9])-?\d+(?:\.\d+)?", raw_for_probe)]
    probe_nums = existing_nums or raw_nums_probe
    plausible_ag_temp = (
        bool(probe_nums)
        and all(-15.0 <= v <= 55.0 for v in probe_nums)
        and not any(v >= 60.0 for v in raw_nums_only)
    )
    ocr_temp_suspect = bool(
        (
            _TEMP_OCR_ARTIFACT_RE.search(temp_text)
            and is_temp_candidate
            and not plausible_ag_temp
        )
        or (
            is_temp_candidate
            and bool(re.search(r"(?:(?<!\w)[1-4]\d0\b|(?<!\w)[6-9]0\s*[0O]?\s*C\b)", raw_val.strip(), re.IGNORECASE))
            and any(v >= 60.0 for v in raw_nums_only)
            and not any(w in trait_low for w in ("nấu", "luộc", "chiên", "rang", "sấy"))
        )
        or (
            canonical_unit == "°Brix"
            and probe_nums
            and any(v > 90.0 for v in probe_nums)
        )
    )

    parsed_mixed_days = False
    raw_to_parse = raw_for_probe if (has_spaced_ocr_unit and is_temp_candidate and not ocr_temp_suspect) else raw_val
    if not ocr_temp_suspect:
        if vmin is None and vmax is None and _MIXED_TIME_RANGE_RE.match(raw_to_parse or "") and canonical_unit.strip().lower() in {"", "ngày"}:
            parsed_mixed_days = True
        vmin, vmax = _parse_numeric_bounds_from_raw(
            raw_to_parse,
            vmin,
            vmax,
            unit_raw=unit_raw,
            canonical_unit=canonical_unit,
        )

    eff_unit_raw = unit_raw
    if parsed_mixed_days and (vmin is not None or vmax is not None):
        eff_unit_raw = "ngày"
    elif not unit_raw.strip() and is_temp_candidate and not ocr_temp_suspect and has_spaced_ocr_unit:
        eff_unit_raw = "°C"

    is_stat_or_rel_non_measurement = not unit_raw.strip() and bool(_STAT_OR_REL_RAW_RE.search(raw_val))

    is_calendar_year_trait = any(kw in trait_low for kw in ("năm công nhận", "năm chọn tạo", "năm nhập nội"))
    is_calendar_year_val = any(
        v is not None and float(v).is_integer() and 1800 <= int(v) <= 2100
        for v in (vmin, vmax)
    )
    is_linear_area_mismatch = (
        "diện tích" in trait_low
        and eff_unit_raw.strip().lower() in {"cm", "mm", "m", "mét"}
        and "2" not in eff_unit_raw
        and "²" not in eff_unit_raw
    )
    # Tách tháng dương lịch & giờ đồng hồ trước khi quy đổi sang ngày; giữ chuẩn độ mặn ‰ khi nguồn viết nhầm %
    cal_m = _CALENDAR_MONTH_RE.search(raw_val)
    is_specific_day_date = bool(re.search(r"\bngày\s+\d{1,2}\s+tháng\b", raw_val, re.IGNORECASE))
    is_temporal_trait_or_unit = (
        unit_raw.strip().lower() in {"tháng", "days", "ngày"}
        or canonical_unit.strip().lower() in {"ngày", "days", "calendar_month"}
        or any(
            kw in trait_low
            for kw in ("thu hoạch", "thời vụ", "mùa", "gieo", "trồng", "ra hoa", "trổ", "chín", "thời điểm", "thời gian")
        )
    )
    is_cal_month = bool(
        cal_m
        and not is_specific_day_date
        and is_temporal_trait_or_unit
        and all(1 <= int(g) <= 12 for g in cal_m.groups() if g)
        and "tuổi" not in trait_low
        and "sinh trưởng" not in trait_low
    )
    clk_m = _CLOCK_HOURS_RE.match(raw_val)
    has_clock_hint = bool(
        re.search(r"\b(?:sáng|chiều|tối|đêm)\b", raw_val, re.IGNORECASE)
        or re.search(r"\d{1,2}\s*[-–]\s*\d{1,2}\s*giờ", raw_val, re.IGNORECASE)
        or any(kw in trait_low for kw in ("thời điểm", "tung phấn", "nở hoa"))
        or canonical_unit.strip().lower() == "hours"
    )
    is_clock_hours = bool(
        clk_m
        and has_clock_hint
        and (
            unit_raw.strip().lower() in {"", "giờ", "hours"}
            or canonical_unit.strip().lower() in {"ngày", "days", "hours"}
        )
        and not any(w in trait_low for w in ("chu kỳ", "tuổi", "thời gian sinh trưởng", "bảo quản", "ngâm", "sấy", "ủ"))
    )
    is_salinity_pct_typo = bool(
        _SALINITY_CONTEXT_RE.search(f"{trait_text} {obs.get('quote', '')}")
        and ("%" in raw_val or unit_raw.strip() == "%")
        and any(v is not None and 0.5 <= float(v) <= 20.0 for v in (vmin, vmax))
    )

    if is_stat_or_rel_non_measurement:
        vmin = None
        vmax = None
        cmin, cmax, conv_status = None, None, "non_numeric"
    elif is_cal_month and cal_m:
        m1 = float(int(cal_m.group(1)))
        m2 = float(int(cal_m.group(2))) if cal_m.group(2) else m1
        cmin, cmax = (m1, m2) if m1 <= m2 else (m2, m1)
        canonical_unit = "calendar_month"
        conv_status = "canonical"
    elif is_clock_hours and clk_m:
        h1 = float(int(clk_m.group(1)))
        h2 = float(int(clk_m.group(2))) if clk_m.group(2) else h1
        cmin, cmax = (h1, h2) if h1 <= h2 else (h2, h1)
        canonical_unit = "hours"
        conv_status = "canonical"
    elif is_salinity_pct_typo:
        cmin, cmax = vmin, vmax
        canonical_unit = "‰"
        conv_status = "canonical"
    elif is_linear_area_mismatch:
        cmin, cmax, conv_status = vmin, vmax, "raw_only"
    elif ocr_temp_suspect:
        cmin, cmax, conv_status = (
            (vmin, vmax, "raw_only")
            if (vmin is not None or vmax is not None)
            else (None, None, "non_numeric")
        )
    elif is_calendar_year_trait or (
        eff_unit_raw.strip().lower() in {"năm", "nam"}
        and canonical_unit.strip().lower() in {"ngày", "ngay"}
        and is_calendar_year_val
    ):
        if vmin is None and vmax is None and not is_temp_candidate:
            cmin, cmax, conv_status = None, None, "non_numeric"
        else:
            cmin, cmax, conv_status = vmin, vmax, "raw_only"
    else:
        cmin, cmax, conv_status = EdcCanonicalizer.convert_to_canonical_unit(vmin, vmax, eff_unit_raw, canonical_unit)

    # Giới hạn assumed_canonical chặt chẽ để tránh gán nhầm đơn vị chuẩn cho số không đơn vị hoặc chỉ số thống kê
    if conv_status == "assumed_canonical":
        canon_clean = canonical_unit.strip().lower()
        nums_chk = [float(v) for v in (cmin, cmax) if v is not None]
        if "%" in raw_val and canon_clean in {"%", "°brix", "brix"}:
            conv_status = "canonical"
        elif (
            (canon_clean == "ph" and "ph" in trait_low and nums_chk and all(2.0 <= v <= 10.5 for v in nums_chk))
            or (
                canon_clean in {"%", "°brix", "brix"}
                and any(kw in trait_low for kw in ("tỷ lệ", "tỉ lệ", "brix", "hàm lượng dầu", "chất khô", "độ ẩm", "nảy mầm", "độ đường", "tinh bột"))
                and "chỉ số thu hoạch" not in trait_low
                and nums_chk
                and all(0.0 <= v <= 100.0 for v in nums_chk)
            )
            or (canon_clean == "ngày" and "thời gian sinh trưởng" in trait_low and nums_chk and all(15.0 <= v <= 400.0 for v in nums_chk))
        ):
            pass
        else:
            conv_status = "raw_only"

    findings: list[dict[str, Any]] = []

    if is_regional_unconverted_unit(unit_raw):
        conv_status = "unconverted"
        findings.append({
            "tier": "tier2_clustered",
            "code": "REGIONAL_UNIT_UNCONVERTED",
            "unit_raw": unit_raw,
            "message": f"Đơn vị địa phương '{unit_raw}' thay đổi theo vùng (2.7x-3.6x), giữ nguyên unconverted",
        })

    if ocr_temp_suspect:
        findings.append({
            "tier": "tier3_blocking",
            "code": "OCR_TEMPERATURE_ARTIFACT",
            "raw_value": raw_val,
            "message": f"Nghi lỗi OCR °C -> 0C/OC trong '{raw_val} {unit_raw}'",
        })

    if conv_status == "canonical" and canonical_unit in _PHYSICS_BOUNDS:
        lo, hi = _PHYSICS_BOUNDS[canonical_unit]
        is_growth_rate_pct = canonical_unit == "%" and "tăng" in trait_low
        is_thermal_processing = canonical_unit.lower() == "°c" and any(
            kw in trait_low for kw in ("sấy", "thanh trùng", "tiệt trùng", "chưng cất", "nấu", "chiên", "luộc", "nướng", "rang", "chế biến")
        )
        for val in sorted({v for v in (cmin, cmax) if v is not None}):
            if is_growth_rate_pct and val > hi and val <= 1000.0:
                continue
            if is_thermal_processing:
                continue
            if val < lo or val > hi:
                findings.append({
                    "tier": "tier3_blocking",
                    "code": "PHYSICS_OUTLIER",
                    "value": val,
                    "canonical_unit": canonical_unit,
                    "message": f"Giá trị {val} {canonical_unit} vượt ngưỡng vật lý [{lo}, {hi}]",
                })

    if vmin is not None and vmax is not None and vmin > vmax:
        findings.append({
            "tier": "tier3_blocking",
            "code": "INVERTED_RANGE",
            "message": f"gia_tri_min ({vmin}) > gia_tri_max ({vmax})",
        })

    return {
        "canonical_min": cmin,
        "canonical_max": cmax,
        "canonical_unit": canonical_unit if conv_status in {"canonical", "assumed_canonical"} else "",
        "unit_conversion_status": conv_status,
        "findings": findings,
        "ocr_temp_suspect": ocr_temp_suspect,
    }


def mark_parallel_conflicts(observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Giữ nguyên song song mọi quan sát khác nhau cùng (subject, trait, season, stage, conditions, locations, comparison_type, canonical_unit) và gắn conflict_flag=True."""
    def _norm_concept_field(sub_label: str, raw: str) -> str:
        cleaned = normalize_concept_surface(sub_label, raw)
        return norm_vi_key(_concept_lookup_key(sub_label, cleaned))

    buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for o in observations:
        key = (
            o["subject_key"],
            o["trait_key"],
            norm_vi_key(o.get("season") or ""),
            _norm_concept_field("GiaiDoanSinhTruong", o.get("stage_name") or ""),
            tuple(sorted({
                _norm_concept_field("DieuKienMoiTruong", str(x))
                for x in (o.get("condition_names") or [])
                if str(x).strip()
            })),
            tuple(sorted({
                _norm_concept_field("DiaDanh", str(x))
                for x in (o.get("location_names") or [])
                if str(x).strip()
            })),
            (o.get("comparison_type") or "absolute").strip().lower(),
            (o.get("canonical_unit") or "").strip().lower(),
        )
        buckets.setdefault(key, []).append(o)

    for grp in buckets.values():
        sigs: set[tuple[Any, ...]] = set()
        raw_sigs_by_unit: dict[str, set[tuple[Any, Any]]] = {}
        for o in grp:
            vmin = o.get("canonical_min") if o.get("canonical_min") is not None else o.get("gia_tri_min")
            vmax = o.get("canonical_max") if o.get("canonical_max") is not None else o.get("gia_tri_max")
            conv_status = o.get("unit_conversion_status", "canonical")
            cunit = (o.get("canonical_unit") or "").strip().lower()
            uraw = (o.get("unit_raw") or "").strip().lower()
            if (vmin is not None or vmax is not None) and conv_status in {"canonical", "assumed_canonical", ""}:
                sigs.add(("num", vmin, vmax, cunit))
            elif (vmin is not None or vmax is not None) and conv_status in {"raw_only", "unconverted"} and uraw:
                raw_sigs_by_unit.setdefault(uraw, set()).add((vmin, vmax))
            # Qualitative wording differences do not establish a numeric conflict.
        has_conflict = len(sigs) > 1 or any(len(vals) > 1 for vals in raw_sigs_by_unit.values())
        for o in grp:
            vmin = o.get("canonical_min") if o.get("canonical_min") is not None else o.get("gia_tri_min")
            vmax = o.get("canonical_max") if o.get("canonical_max") is not None else o.get("gia_tri_max")
            conv_status = o.get("unit_conversion_status", "canonical")
            if conv_status == "non_numeric" or (vmin is None and vmax is None):
                o["conflict_flag"] = False
            else:
                o["conflict_flag"] = has_conflict
    return observations
