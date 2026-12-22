"""Bộ hậu kiểm bảo toàn sự thật tất định (`DeterministicFidelityVerifier`) cho bản viết lại AI Local."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from wikicrop_kg.core.json_utils import norm_vi_key

# Nhận diện số định lượng: hàng nghìn `1.000`, thập phân `6,5` / `6.5`, số nguyên
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ0-9])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?![A-Za-zÀ-ỹĐđ0-9])"
)
# Mã định danh có chữ + số (ST25, OM5451, 50EC, 75WP, ĐTDH.02, NPKS, K2O, P2O5...)
_ALNUM_CODE_RE = re.compile(
    r"\b(?:[A-Za-zĐđ]{1,8}[-.]?\d+[A-Za-z0-9.,-]*|\d+[.,]?\d*(?:EC|WP|WG|SC|SL|ND|BTN|SP|BHN|EW|ME|FS|GR|AS|kg|g|ha|cm|mm|m2|ml|l))\b",
    re.IGNORECASE,
)
# Đơn vị đo lường bắt buộc giữ nguyên (phân biệt rạch ròi ‰ vs %)
_TRACKED_UNITS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("permille", re.compile(r"‰|phần\s+nghìn", re.IGNORECASE)),
    ("percent", re.compile(r"%|phần\s+trăm", re.IGNORECASE)),
    ("deg_c", re.compile(r"°\s*c\b|độ\s+c\b", re.IGNORECASE)),
    ("brix", re.compile(r"°?\s*brix\b", re.IGNORECASE)),
    ("tan_ha", re.compile(r"tấn\s*/\s*ha|tấn/ha", re.IGNORECASE)),
    ("ta_ha", re.compile(r"tạ\s*/\s*ha|tạ/ha", re.IGNORECASE)),
    ("kg_ha", re.compile(r"kg\s*/\s*ha|kg/ha", re.IGNORECASE)),
    ("g_l", re.compile(r"g\s*/\s*(?:l|lít)\b", re.IGNORECASE)),
    ("ml_l", re.compile(r"ml\s*/\s*(?:l|lít)\b", re.IGNORECASE)),
    ("sao", re.compile(r"\bsào\b", re.IGNORECASE)),
    ("cong", re.compile(r"\bcông\b", re.IGNORECASE)),
    ("ph", re.compile(r"\bph\b", re.IGNORECASE)),
    ("cm2", re.compile(r"\bcm\s*2\b|cm²", re.IGNORECASE)),
    ("m2", re.compile(r"\bm\s*2\b|m²", re.IGNORECASE)),
)
_GENERIC_IGNORE_CODES = frozenset({
    "m2", "cm2", "p2o5", "k2o", "n", "p", "k",
})

# Nhóm phân cực phủ định & phản ứng sâu bệnh/môi trường nông học (F-57)
_POLARITY_GROUPS: dict[str, tuple[str, ...]] = {
    "negation": ("không ", "chưa ", "tuyệt đối không", "không được", "không nên", "không thích hợp"),
    "avoid": ("tránh ", "hạn chế "),
    "susceptible_pest": ("nhiễm ", "dễ nhiễm", "bị nhiễm", "mẫn cảm", "bị hại"),
    "resistant_pest": ("kháng ", "chống chịu", "miễn nhiễm"),
    "sensitive_env": ("nhạy cảm", "kém chịu", "sợ úng", "sợ lạnh", "dễ đổ"),
    "tolerant_env": ("chịu được", "chịu mặn", "chịu hạn", "chịu úng", "chịu lạnh", "chịu phèn"),
    "legal_ban": ("bị cấm", "rút khỏi danh mục", "không được phép", "loại khỏi danh mục"),
}


@dataclass(frozen=True)
class FidelityCheckResult:
    """Kết quả kiểm định bảo toàn sự thật giữa bản gốc đã khóa và bản viết lại của SLM."""

    ok: bool
    reasons: list[str] = field(default_factory=list)


def _parse_vi_number_sig(token: str) -> tuple[Decimal, int] | None:
    """Chuẩn hóa số tiếng Việt (`6,5` == `6.5`, `1.000` == `1000`) và giữ số chữ số thập phân có nghĩa."""
    raw = token.strip()
    if not raw:
        return None
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", raw):
        normalized = raw.replace(".", "").replace(",", ".")
    elif "," in raw and "." not in raw:
        normalized = raw.replace(",", ".")
    else:
        normalized = raw
    try:
        dec = Decimal(normalized)
    except InvalidOperation:
        return None
    frac_len = len(normalized.split(".")[1]) if "." in normalized else 0
    return dec, frac_len


def extract_numbers_canonical(text: str) -> Counter[tuple[Decimal, int]]:
    """Trích xuất tập đa phần tử các con số kèm độ chính xác thập phân."""
    out: Counter[tuple[Decimal, int]] = Counter()
    for m in _NUMBER_TOKEN_RE.finditer(text or ""):
        parsed = _parse_vi_number_sig(m.group(1))
        if parsed is not None:
            out[parsed] += 1
    return out


def extract_number_values(text: str) -> Counter[Decimal]:
    """Trích xuất tập giá trị Decimal (không phân biệt dấu `.` / `,`)."""
    out: Counter[Decimal] = Counter()
    for (val, _frac), cnt in extract_numbers_canonical(text).items():
        out[val] += cnt
    return out


def extract_codes(text: str) -> set[str]:
    """Trích xuất mã giống, mã thuốc BVTV (EC/WP/WG/SC/SL...) và thông số chữ-số."""
    codes: set[str] = set()
    for m in _ALNUM_CODE_RE.finditer(text or ""):
        raw = m.group(0).strip()
        low = re.sub(r"[\s]+", "", raw.lower())
        # Bỏ các đơn vị thuần kèm số (10kg, 5ha...) vì đã được kiểm tra ở phần số + đơn vị
        if re.fullmatch(r"\d+(?:[.,]\d+)?(?:kg|g|ha|cm|mm|m2|ml|l)", low):
            continue
        if low in _GENERIC_IGNORE_CODES:
            continue
        codes.add(re.sub(r"[-_.\s]+", "", norm_vi_key(raw)))
    return {c for c in codes if len(c) >= 2}


def extract_units(text: str) -> set[str]:
    """Trích xuất các đơn vị đo lường quan trọng cần bảo toàn nguyên vẹn."""
    found: set[str] = set()
    for unit_name, pat in _TRACKED_UNITS:
        if pat.search(text or ""):
            found.add(unit_name)
    return found


def _has_polarity(norm_text: str, phrases: tuple[str, ...]) -> bool:
    padded = f" {norm_text} "
    return any(ph in padded for ph in phrases)


def _query_content_tokens(text: str) -> set[str]:
    stops = {
        "la", "va", "cua", "cho", "co", "o", "tai", "tren", "duoi", "voi", "nhu",
        "cac", "nhung", "mot", "duoc", "bi", "trong", "den", "tu", "hay", "hoac",
        "thi", "ma", "do", "nay", "kia", "nao", "gi", "sao", "nhieu", "bao",
    }
    toks = re.findall(r"[A-Za-zÀ-ỹĐđ0-9]+", norm_vi_key(text or ""))
    return {t for t in toks if len(t) >= 2 and t not in stops}


def verify_rewrite_fidelity(
    source_text: str,
    candidate_text: str,
    *,
    required_entities: list[str] | None = None,
    banned_materials: list[str] | None = None,
    query: str = "",
    max_length_ratio: float = 1.65,
    min_length_ratio: float = 0.45,
) -> FidelityCheckResult:
    """Kiểm chứng bản viết lại tuyệt đối KHÔNG sửa đổi sự thật, số liệu, đơn vị, mã giống hay cực tính."""
    src = (source_text or "").strip()
    cand = (candidate_text or "").strip()
    reasons: list[str] = []

    if not src:
        return FidelityCheckResult(ok=False, reasons=["empty_source"])
    if not cand:
        return FidelityCheckResult(ok=False, reasons=["empty_candidate"])

    # Chặn rò rỉ thẻ suy nghĩ hoặc prompt meta / prompt echo
    low_cand = cand.lower()
    low_src = src.lower()
    if "<think>" in low_cand or "</think>" in low_cand:
        reasons.append("leaked_thinking_tag")
    if re.search(r"^\s*(?:dưới đây là|sau đây là|tôi xin|dựa trên dữ kiện|bản viết lại)", low_cand):
        reasons.append("meta_preamble_detected")
    _echo_hdr_re = re.compile(r"(?:^|\s)(?:bằng\s+chứng|câu\s+hỏi|dữ\s+kiện)\s*:")
    if _echo_hdr_re.search(low_cand) and not _echo_hdr_re.search(low_src):
        reasons.append("prompt_echo_header")
    if "?" in cand and "?" not in src:
        reasons.append("prompt_echo_question")
    _interrogative_echo_re = re.compile(r"^(?:vì\s+sao|tại\s+sao|làm\s+sao)\s+", re.IGNORECASE)
    cand_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cand) if s.strip()]
    src_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", src) if s.strip()]
    if any(_interrogative_echo_re.match(s) for s in cand_sents) and not any(
        _interrogative_echo_re.match(s) for s in src_sents
    ):
        reasons.append("prompt_echo_question")
    q_clean = (query or "").strip()
    if len(q_clean) >= 12:
        q_toks = _query_content_tokens(q_clean)
        if len(q_toks) >= 3:
            src_has_q = any(
                len(q_toks & _query_content_tokens(s)) / len(q_toks) >= 0.80
                for s in src_sents
            )
            if not src_has_q and any(
                len(q_toks & _query_content_tokens(s)) / len(q_toks) >= 0.80
                for s in cand_sents
            ):
                reasons.append("prompt_echo_query")

    # Kiểm soát độ dài hợp lý (chặn cắt xén dữ kiện hoặc bịa thêm đoạn dài)
    src_len = max(1, len(src))
    ratio = len(cand) / src_len
    if src_len >= 40 and ratio < min_length_ratio:
        reasons.append(f"too_short_ratio:{ratio:.2f}")
    if ratio > max_length_ratio and len(cand) > src_len + 120:
        reasons.append(f"too_long_ratio:{ratio:.2f}")

    # 1. Khóa chặt tập giá trị số định lượng & độ chính xác thập phân (`7,0` != `7`)
    # Cho phép gộp hai mệnh đề trùng cùng con số nhưng tuyệt đối cấm thêm/sửa/bớt bất kỳ giá trị nào
    src_num_sig = extract_numbers_canonical(src)
    cand_num_sig = extract_numbers_canonical(cand)
    src_val_set = {k[0] for k in src_num_sig}
    cand_val_set = {k[0] for k in cand_num_sig}

    extra_vals = [str(v) for v in sorted(cand_val_set - src_val_set)]
    missing_vals = [str(v) for v in sorted(src_val_set - cand_val_set)]
    if extra_vals:
        reasons.append(f"extra_numbers:{extra_vals[:5]}")
    if missing_vals:
        reasons.append(f"missing_numbers:{missing_vals[:5]}")
    if not extra_vals and not missing_vals:
        # Kiểm tra không làm mất số 0 thập phân có nghĩa (vd 7,0 -> 7)
        for (val, frac) in src_num_sig:
            if frac > 0 and cand_num_sig.get((val, frac), 0) < 1:
                reasons.append(f"decimal_precision_changed:{val}_frac{frac}")
                break

    # 2. Khóa chặt ký hiệu đơn vị (đặc biệt ‰ vs %)
    src_units = extract_units(src)
    cand_units = extract_units(cand)
    missing_units = sorted(src_units - cand_units)
    extra_units = sorted(cand_units - src_units)
    if missing_units:
        reasons.append(f"missing_units:{missing_units}")
    if extra_units:
        reasons.append(f"extra_units:{extra_units}")

    # 3. Khóa mã giống, hoạt chất/mã thuốc BVTV (EC/WP/WG/SC/SL...)
    src_codes = extract_codes(src)
    cand_comp = re.sub(r"[-_.\s]+", "", norm_vi_key(cand))
    missing_codes = sorted(c for c in src_codes if c not in cand_comp)
    if missing_codes:
        reasons.append(f"missing_codes:{missing_codes[:5]}")

    # 4. Bảo toàn tên thực thể bắt buộc và tên hoạt chất/thuốc BVTV cấm (nếu có)
    cand_norm = norm_vi_key(cand)
    for ent in required_entities or []:
        en = norm_vi_key(ent)
        if len(en) >= 2 and en in norm_vi_key(src) and en not in cand_norm:
            reasons.append(f"missing_entity:{ent}")
            break
    for mat in banned_materials or []:
        mn = norm_vi_key(mat)
        if mn and mn not in cand_norm:
            reasons.append(f"missing_banned_material:{mat}")

    # 5. Khóa cực tính phủ định / kháng-nhiễm / nhạy cảm-chịu được (F-57)
    src_norm = norm_vi_key(src)
    for grp_name, phrases in _POLARITY_GROUPS.items():
        s_has = _has_polarity(src_norm, phrases)
        c_has = _has_polarity(cand_norm, phrases)
        if s_has and not c_has:
            reasons.append(f"dropped_polarity:{grp_name}")
        elif grp_name in {"resistant_pest", "susceptible_pest", "sensitive_env", "tolerant_env"} and c_has and not s_has:
            reasons.append(f"inverted_or_added_polarity:{grp_name}")

    return FidelityCheckResult(ok=not reasons, reasons=reasons)
