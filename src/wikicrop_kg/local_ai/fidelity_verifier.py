"""Bộ hậu kiểm bảo toàn sự thật tất định (`DeterministicFidelityVerifier`) cho bản viết lại AI Local."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon

# Nhận diện số định lượng: hàng nghìn `1.000`, thập phân `6,5` / `6.5`, số nguyên
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ0-9])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
    r"(?=(?:m2|m²|m3|m³|cm2|cm²|mm2|cm|mm|km|m|ha|kg|gam|gr|g|mg|ml|cc|lít|lit|l|ppm|brix|ds/m|sào|công|tấn|tạ|yến|ngày|tháng|năm|giờ|phút|cây|hạt|lá|nhánh|bông|trái|quả|củ|vụ|lần|độ)\b|(?![A-Za-zÀ-ỹĐđ0-9]))",
    re.IGNORECASE,
)
# Mã định danh có chữ + số (ST25, OM5451, 50EC, 75WP, ĐTDH.02, NPKS, K2O, P2O5...)
_ALNUM_CODE_RE = re.compile(
    r"\b(?:[A-Za-zĐđ]{1,8}[-.]?\d+[A-Za-z0-9.,-]*|\d+[.,]?\d*(?:EC|WP|WG|SC|SL|ND|BTN|SP|BHN|EW|ME|FS|GR|AS|kg|g|ha|cm|mm|m2|m3|ml|cc|l))\b",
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
    ("ngay", re.compile(r"\bngày\b", re.IGNORECASE)),
    ("thang", re.compile(r"\btháng\b", re.IGNORECASE)),
    ("nam_u", re.compile(r"\bnăm\b", re.IGNORECASE)),
    ("cm", re.compile(r"(?<![a-zà-ỹđ])cm(?![a-zà-ỹđ0-9²])", re.IGNORECASE)),
    ("mm", re.compile(r"(?<![a-zà-ỹđ])mm(?![a-zà-ỹđ0-9²])", re.IGNORECASE)),
    ("kg_u", re.compile(r"(?<![a-zà-ỹđ])kg(?![a-zà-ỹđ/])", re.IGNORECASE)),
    ("mg_l", re.compile(r"mg\s*/\s*(?:l|lít)\b", re.IGNORECASE)),
    ("mg_kg", re.compile(r"mg\s*/\s*kg\b", re.IGNORECASE)),
    ("mg_u", re.compile(r"(?<![a-zà-ỹđ])mg(?![a-zà-ỹđ/])", re.IGNORECASE)),
    ("gam_u", re.compile(r"(?<![a-zà-ỹđ])(?:gam|g)(?![a-zà-ỹđ/])", re.IGNORECASE)),
    ("lit_u", re.compile(r"(?<![a-zà-ỹđ])lít(?![a-zà-ỹđ/])", re.IGNORECASE)),
    ("ml_u", re.compile(r"(?<![a-zà-ỹđ])ml(?![a-zà-ỹđ/])", re.IGNORECASE)),
    ("cc_u", re.compile(r"(?<![a-zà-ỹđ])cc(?![a-zà-ỹđ/])", re.IGNORECASE)),
    ("ppm", re.compile(r"\bppm\b", re.IGNORECASE)),
    ("ds_m", re.compile(r"\bdS\s*/\s*m\b", re.IGNORECASE)),
    ("m3", re.compile(r"\bm\s*3\b|m³", re.IGNORECASE)),
)
_GENERIC_IGNORE_CODES = frozenset({
    "m2", "cm2", "p2o5", "k2o", "n", "p", "k",
})

# CJK / foreign-script artifact regex (blocks Qwen3 Chinese/Japanese/Korean bleed)
_CJK_BLEED_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

# Small fixed Vietnamese function/connector word set allowed when polishing prose
_VN_SAFE_CONNECTOR_TOKS: frozenset[str] = frozenset({
    "va", "cua", "cho", "voi", "duoc", "trong", "ngoai", "ben", "canh", "dong",
    "thoi", "tuy", "nhien", "theo", "ghi", "nhan", "thay", "muc", "tu", "den",
    "khoang", "la", "co", "gom", "bao", "tren", "duoi", "tai", "khi", "neu",
    "nhung", "ma", "con", "lai", "cac", "mot", "so", "nay", "do", "nhu", "sau",
    "cu", "the", "ve", "phan", "tiep", "doi", "rieng", "cung", "de", "thuong",
    "dat", "nhat", "hon", "hoac", "hay", "thi", "rat", "kha", "nen",
    "can", "chinh", "noi", "bat", "nguoc", "nha", "su",
    "mang", "thuoc", "vao", "ra", "len", "xuong", "vua", "deu",
    "nho", "lon", "cao", "thap", "ngan", "dai", "tot", "manh", "yeu", "nhe",
    "du", "lieu", "thong", "tin", "ket", "qua", "hien", "luu", "y",
    "dang", "chu", "biet", "loai", "nhom", "cay", "giong", "vat", "gia", "tri",
    "gian", "giup", "dung", "phu", "hop", "trung", "binh", "vung",
    "chi", "tieu", "dac", "diem", "nguon", "goc", "on", "dinh",
})

# F-09 Modality, epistemic hedging & conditionality lock groups (diacritic-preserving + safe ASCII aliases)
_EPISTEMIC_UNKNOWN_PHRASES: tuple[str, ...] = (
    "chưa ghi nhận", "chưa được ghi nhận", "chưa thấy ghi nhận",
    "chưa có dữ liệu", "chưa tìm thấy", "chưa có thông tin",
    "chưa rõ", "không rõ", "chưa xác nhận",
    "chưa xác định", "chưa được xác định", "chưa có kết luận",
)
_EPISTEMIC_UNKNOWN_ASCII: tuple[str, ...] = (
    "chua ghi nhan", "chua duoc ghi nhan", "chua thay ghi nhan",
    "chua co du lieu", "chua tim thay", "chua co thong tin",
    "chua ro", "khong ro", "chua xac nhan",
    "chua xac dinh", "chua duoc xac dinh", "chua co ket luan",
)
_CAPABILITY_HEDGE_PHRASES: tuple[str, ...] = (
    "có thể", "có khả năng",
)
_LIMITATION_CAVEAT_PHRASES: tuple[str, ...] = (
    "hạn chế", "đối chiếu nhãn", "kiểm tra đối tượng",
)
_LIMITATION_CAVEAT_ASCII: tuple[str, ...] = (
    "han che", "doi chieu nhan", "kiem tra doi tuong",
)
_HEDGED_CAPABILITY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("recommend", ("khuyến cáo", "đề xuất", "tham khảo")),
    ("depend", ("tùy thuộc", "phụ thuộc", "tùy theo")),
    ("medium", ("trung bình",)),
    ("mild", ("nhẹ",)),
    ("moderate", ("vừa",)),
)
_CORRELATIVE_VUA_RE = re.compile(r"(?<!\w)vừa\b.{1,60}\bvừa(?!\w)", re.IGNORECASE)
_TRONG_KHI_DO_RE = re.compile(r"(?<!\w)trong\s+khi\s+đó(?!\w)", re.IGNORECASE)
_INTERROGATIVE_CUE_RE = re.compile(
    r"(?<!\w)(?:bao\s+nhiêu|mấy|như\s+thế\s+nào|ra\s+sao|ở\s+đâu|khi\s+nào|vì\s+sao|tại\s+sao|làm\s+sao|có\s+phải|được\s+không|có\s+nên)(?!\w)",
    re.IGNORECASE,
)
_NUM_UNIT_PAIR_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ0-9])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)"
    r"(?:\s*(?:[–—\-]|đến|tới)\s*(?:từ\s+)?(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?))?"
    r"\s*(‰|phần\s+nghìn|%|phần\s+trăm|°\s*c\b|độ\s+c\b|°?\s*brix\b|tấn\s*/\s*(?:ha|sào)\b|tạ\s*/\s*ha|kg\s*/\s*(?:ha|sào)\b|mg\s*/\s*(?:l|lít)\b|mg\s*/\s*kg\b|g\s*/\s*(?:l|lít)\b|ml\s*/\s*(?:l|lít)\b|dS\s*/\s*m\b|cm\s*2\b|cm²|m\s*2\b|m²|m\s*3\b|m³|ppm\b|ngày\b|tháng\b|năm\b|cm\b|mm\b|kg\b|mg\b|gam\b|gr\b|lít\b|ml\b|cc\b|l\b|g\b)",
    re.IGNORECASE,
)
_ATTACHED_UNIT_SPACE_RE = re.compile(
    r"(?<=\d)(?=(?:m2|m²|m3|m³|cm2|cm²|mm2|ha|kg|gr|g|ml|cc|lít|tấn/sào|kg/sào|tấn/ha|kg/ha|tạ/ha)\b)",
    re.IGNORECASE,
)
_DATE_TOKEN_RE = re.compile(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b")
_CITATION_PAREN_RE = re.compile(r"\(\s*(?:theo|nguồn)\s+[^)]{2,120}\)", re.IGNORECASE)
_BRACKET_CITE_RE = re.compile(r"\[\d+\]")
_UNIT_ALIAS_MAP: dict[str, str] = {
    "‰": "permille", "phần nghìn": "permille",
    "%": "percent", "phần trăm": "percent",
    "°c": "deg_c", "độ c": "deg_c",
    "brix": "brix", "°brix": "brix",
    "tấn/ha": "tan_ha", "tạ/ha": "ta_ha", "kg/ha": "kg_ha",
    "tấn/sào": "tan_sao", "kg/sào": "kg_sao",
    "g/l": "g_l", "g/lít": "g_l", "ml/l": "ml_l", "ml/lít": "ml_l",
    "mg/l": "mg_l", "mg/lít": "mg_l", "mg/kg": "mg_kg",
    "ds/m": "ds_m", "cm2": "cm2", "cm²": "cm2", "m2": "m2", "m²": "m2",
    "ppm": "ppm", "ngày": "ngay", "tháng": "thang", "năm": "nam_u",
    "cm": "cm", "mm": "mm", "kg": "kg_u", "mg": "mg_u", "gam": "gam_u", "g": "gam_u",
    "lít": "lit_u", "ml": "ml_u",
}
_CONDITIONAL_SCOPE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("condition_if", ("nếu", "trong trường hợp")),
    ("condition_when", ("khi",)),
    ("exception_scope", ("ngoại trừ", "trừ khi", "trừ trường hợp")),
    ("caveat_note", ("lưu ý", "cần lưu ý", "cần chú ý")),
)
_RESTRICTIVE_ONLY_RE = re.compile(
    r"(?<!địa\s)(?<!\w)(?:chỉ(?!\s+(?:tiêu|số|dẫn|định|đạo|huy|trích|thị))|duy\s+nhất)(?!\w)"
)
_ABSOLUTIST_CLAIM_PHRASES: tuple[str, ...] = (
    "trị dứt điểm", "chắc chắn", "hoàn toàn", "tất cả", "luôn luôn", "chữa khỏi hoàn toàn", "tuyệt đối",
)
_ABSOLUTIST_CLAIM_ASCII: tuple[str, ...] = (
    "tri dut diem", "chac chan", "hoan toan", "tat ca", "luon luon", "chua khoi hoan toan", "tuyet doi",
)

# Nhóm phân cực phủ định & phản ứng sâu bệnh/môi trường nông học (F-57, nạp từ ontology JSON)
_POLARITY_GROUPS: dict[str, tuple[str, ...]] = {
    str(k): tuple(str(x) for x in v)
    for k, v in (load_vi_normalization_lexicon().get("fidelity_polarity_groups") or {}).items()
    if isinstance(v, list)
}


def is_materially_changed(source_text: str, candidate_text: str) -> bool:
    """F-10: True khi bản làm mượt thực sự thay đổi diễn đạt so với bản nháp (không chỉ chép nguyên văn)."""
    def _cmp_norm(txt: str) -> str:
        t = re.sub(r"\s+", " ", (txt or "").strip())
        t = re.sub(r"[\s.,;:!?–—\-•*]+", " ", t).strip().casefold()
        return t
    return bool(candidate_text and _cmp_norm(source_text) != _cmp_norm(candidate_text))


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


def _fold_ascii(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return norm_vi_key(s)


def _has_polarity(norm_text: str, phrases: tuple[str, ...]) -> bool:
    surface = _norm_phrase_surface(norm_text)
    cleaned = tuple(p.strip() for p in phrases if p and p.strip())
    return _has_phrase_word_bound(surface, cleaned)


def _norm_phrase_surface(norm_text: str) -> str:
    cleaned = re.sub(r"[.,;:!?–—()\[\]{}\"'/]+", " ", norm_text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def _has_phrase_word_bound(surface_text: str, phrases: tuple[str, ...]) -> bool:
    if not surface_text:
        return False
    return any(re.search(rf"(?<!\w){re.escape(ph)}(?!\w)", surface_text) for ph in phrases)


def extract_number_unit_pairs(text: str) -> Counter[tuple[Decimal, str]]:
    """Trích xuất cặp (giá trị số, đơn vị chuẩn hóa) để chặn tráo đổi đơn vị (vd 95-100 cm -> 95-100 ngày)."""
    pairs: Counter[tuple[Decimal, str]] = Counter()
    normed_text = _ATTACHED_UNIT_SPACE_RE.sub(" ", text or "")
    for m in _NUM_UNIT_PAIR_RE.finditer(normed_text):
        raw_u = re.sub(r"\s+", "", m.group(3).lower())
        if raw_u in {"phầnnghìn", "phầntrăm", "độc"}:
            raw_u = re.sub(r"\s+", " ", m.group(3).lower()).strip()
        unit = _UNIT_ALIAS_MAP.get(raw_u, raw_u)
        for grp in (m.group(1), m.group(2)):
            if not grp:
                continue
            parsed = _parse_vi_number_sig(grp)
            if parsed is not None:
                pairs[(parsed[0], unit)] += 1
    return pairs


def _mask_repeated_entity_digits(text: str, required_entities: list[str] | None) -> str:
    """Ẩn các lần xuất hiện thứ 2+ của tên thực thể có chữ số (vd 'Đài Thơm 8') để không gãy đếm bội số/thứ tự."""
    out = text or ""
    if not required_entities or not out:
        return out
    for ent in sorted(required_entities, key=lambda x: -len(str(x or ""))):
        ent_s = str(ent or "").strip()
        if len(ent_s) < 2 or not re.search(r"\d", ent_s):
            continue
        pat = re.compile(rf"(?<!\w){re.escape(ent_s)}(?!\w)", re.IGNORECASE)
        matches = list(pat.finditer(out))
        if len(matches) <= 1:
            continue
        # Keep the 1st occurrence untouched; replace digit(s) only inside 2nd+ occurrences
        rebuilt: list[str] = []
        last = 0
        for idx, m in enumerate(matches):
            if idx == 0:
                continue
            rebuilt.append(out[last:m.start()])
            rebuilt.append(re.sub(r"\d+", "ENTNUM", m.group(0)))
            last = m.end()
        rebuilt.append(out[last:])
        out = "".join(rebuilt)
    return out


def _query_content_tokens(text: str) -> set[str]:
    stops = {
        "la", "va", "cua", "cho", "co", "o", "tai", "tren", "duoi", "voi", "nhu",
        "cac", "nhung", "mot", "duoc", "bi", "trong", "den", "tu", "hay", "hoac",
        "thi", "ma", "do", "nay", "kia", "nao", "gi", "sao", "nhieu", "bao",
        "nha", "nhe", "a", "oi", "the",
    }
    toks = re.findall(r"[A-Za-zÀ-ỹĐđ0-9]+", norm_vi_key(text or ""))
    return {t for t in toks if len(t) >= 2 and _fold_ascii(t) not in stops}


def verify_rewrite_fidelity(
    source_text: str,
    candidate_text: str,
    *,
    required_entities: list[str] | None = None,
    banned_materials: list[str] | None = None,
    query: str = "",
    max_length_ratio: float = 1.65,
    min_length_ratio: float = 0.45,
    require_material_change: bool = False,
) -> FidelityCheckResult:
    """Kiểm chứng bản viết lại tuyệt đối KHÔNG sửa đổi sự thật, số liệu, đơn vị, mã giống hay cực tính."""
    src = (source_text or "").strip()
    cand = (candidate_text or "").strip()
    reasons: list[str] = []

    if not src:
        return FidelityCheckResult(ok=False, reasons=["empty_source"])
    if not cand:
        return FidelityCheckResult(ok=False, reasons=["empty_candidate"])

    # Chặn rò rỉ thẻ suy nghĩ, ký tự CJK, hoặc prompt meta / prompt echo
    low_cand = cand.lower()
    low_src = src.lower()
    if "<think>" in low_cand or "</think>" in low_cand:
        reasons.append("leaked_thinking_tag")
    if _CJK_BLEED_RE.search(cand) and not _CJK_BLEED_RE.search(src):
        reasons.append("non_vi_cjk_artifact")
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
            src_all_toks = _query_content_tokens(src)
            src_num_set = set(extract_number_values(src))
            q_num_set = set(extract_number_values(q_clean))
            src_has_q = any(
                len(q_toks & _query_content_tokens(s)) / len(q_toks) >= 0.85
                for s in src_sents
            )
            if not src_has_q:
                for s_cand in cand_sents:
                    c_toks = _query_content_tokens(s_cand)
                    if len(q_toks & c_toks) / len(q_toks) < 0.85:
                        continue
                    has_interrog = bool(_INTERROGATIVE_CUE_RE.search(s_cand))
                    adds_grounded_tok = bool((c_toks & src_all_toks) - q_toks)
                    adds_grounded_num = bool((set(extract_number_values(s_cand)) & src_num_set) - q_num_set)
                    if has_interrog or (not adds_grounded_tok and not adds_grounded_num):
                        reasons.append("prompt_echo_query")
                        break

    # Kiểm soát độ dài hợp lý (chặn cắt xén dữ kiện hoặc bịa thêm đoạn dài)
    src_len = max(1, len(src))
    ratio = len(cand) / src_len
    if src_len >= 40 and ratio < min_length_ratio:
        reasons.append(f"too_short_ratio:{ratio:.2f}")
    if ratio > max_length_ratio and len(cand) > src_len + 120:
        reasons.append(f"too_long_ratio:{ratio:.2f}")

    # 1. Khóa chặt tập giá trị số định lượng & độ chính xác thập phân (`7,0` != `7`)
    # Cho phép gộp/lặp tên thực thể có chữ số (vd 'Đài Thơm 8') khi không đổi giá trị định lượng
    src_num_sig = extract_numbers_canonical(src)
    cand_num_sig = extract_numbers_canonical(cand)
    src_num_values = extract_number_values(src)
    cand_num_values = extract_number_values(cand)
    src_val_set = set(src_num_values)
    cand_val_set = set(cand_num_values)

    # Repeated quantities may collapse only for explicitly pipe-separated clauses
    # or when the source refers to at most one entity/cultivar.
    if not re.search(r"\|", src):
        entity_tokens = {code for code in extract_codes(src)}
        for entity in required_entities or []:
            entity_norm = norm_vi_key(str(entity or ""))
            if entity_norm and entity_norm in norm_vi_key(src):
                entity_tokens.add(entity_norm)
        source_has_multiple_entities = len(entity_tokens) > 1
        if source_has_multiple_entities:
            for value, src_cnt in src_num_values.items():
                cand_cnt = cand_num_values.get(value, 0)
                if src_cnt > cand_cnt >= 1:
                    reasons.append("number_multiplicity_changed")
                    break

    extra_vals = [str(v) for v in sorted(cand_val_set - src_val_set)]
    missing_vals = [str(v) for v in sorted(src_val_set - cand_val_set)]
    if extra_vals:
        reasons.append(f"extra_numbers:{extra_vals[:5]}")
    if missing_vals:
        reasons.append(f"missing_numbers:{missing_vals[:5]}")
    src_masked = _mask_repeated_entity_digits(src, required_entities)
    cand_masked = _mask_repeated_entity_digits(cand, required_entities)
    src_order = [sig[0] for match in _NUMBER_TOKEN_RE.finditer(src_masked) if (sig := _parse_vi_number_sig(match.group(1))) is not None]
    cand_order = [sig[0] for match in _NUMBER_TOKEN_RE.finditer(cand_masked) if (sig := _parse_vi_number_sig(match.group(1))) is not None]
    # F-24: Cho phép đảo thứ tự mệnh đề trên câu đơn thực thể (required_entities có đúng 1 thực thể)
    # miễn là mọi cặp (số, đơn vị) giữ nguyên và không đảo ngược thứ tự bên trong từng khoảng số (a - b -> b - a).
    is_single_ent_rewrite = bool(required_entities) and len(required_entities) == 1
    # Exact date preservation (blocks 10/02/2027 -> 02/10/2027 swaps).
    src_dates = Counter(_DATE_TOKEN_RE.findall(src))
    cand_dates = Counter(_DATE_TOKEN_RE.findall(cand))
    if src_dates != cand_dates:
        reasons.append("date_token_changed")

    # Preserve inline attribution citations when present in source.
    for _cit_m in _CITATION_PAREN_RE.findall(src):
        _cit_toks = _query_content_tokens(_cit_m)
        if _cit_toks and not (_cit_toks <= _query_content_tokens(cand)):
            reasons.append("dropped_citation")
            break
    if _BRACKET_CITE_RE.findall(src) and not _BRACKET_CITE_RE.findall(cand):
        reasons.append("dropped_citation")

    if src_order != cand_order:
        # Repeated equal values may be deduplicated during rewriting. Preserve
        # the relative order of remaining values, while still rejecting reorderings.
        cursor = 0
        is_order_preserving_dedup = True
        for value in cand_order:
            try:
                cursor = src_order.index(value, cursor) + 1
            except ValueError:
                is_order_preserving_dedup = False
                break
        if not is_order_preserving_dedup:
            # Always block reversed ranges (including intervening units like "25 °C đến 30 °C")
            # and block value swaps between distinct clauses even for single-entity rewrites.
            _rng_pat = re.compile(
                r"(?<![A-Za-zÀ-ỹĐđ0-9])(\d+(?:[.,]\d+)?)\s*(?:°\s*c|độ\s*c|%|‰|cm|mm|m3|m³|m|kg|gr|g|cc|brix|ds/m|sào|công|ngày|tháng|năm)?\s*(?:[–—\-]|đến|tới)\s*(\d+(?:[.,]\d+)?)(?![A-Za-zÀ-ỹĐđ0-9])",
                re.IGNORECASE,
            )
            src_rngs = {
                (p1[0], p2[0])
                for rm in _rng_pat.finditer(src_masked)
                if (p1 := _parse_vi_number_sig(rm.group(1))) and (p2 := _parse_vi_number_sig(rm.group(2)))
            }
            cand_rngs = {
                (p1[0], p2[0])
                for rm in _rng_pat.finditer(cand_masked)
                if (p1 := _parse_vi_number_sig(rm.group(1))) and (p2 := _parse_vi_number_sig(rm.group(2)))
            }
            if any((b, a) in src_rngs and (a, b) not in src_rngs for a, b in cand_rngs) or not is_single_ent_rewrite:
                reasons.append("number_order_changed")
            elif len(set(src_order)) >= 2:
                # Permit whole-clause reordering on a single-entity sentence only when each number
                # stays bound to its source clause's anchor terms; reject cross-clause/season swaps.
                _clause_split_re = re.compile(r"[;.]+|\b(?:nhưng|trong\s+khi|còn)\b", re.IGNORECASE)
                _clause_stops = frozenset({
                    "có", "và", "là", "của", "cho", "với", "từ", "đến", "tới", "trên", "dưới",
                    "khoảng", "đạt", "mức", "ở", "tại", "khi", "được", "các", "những", "này",
                    "đó", "bị", "theo", "hay", "hoặc", "trong", "ngoài", "về", "như", "rất",
                })

                def _clause_profiles(txt: str) -> list[tuple[set[float], set[str]]]:
                    profs: list[tuple[set[float], set[str]]] = []
                    for seg in _clause_split_re.split(txt):
                        seg = seg.strip()
                        if not seg:
                            continue
                        nums = {
                            p[0]
                            for nm in _NUMBER_TOKEN_RE.finditer(seg)
                            if (p := _parse_vi_number_sig(nm.group(0))) is not None
                        }
                        if not nums:
                            continue
                        toks = {
                            w
                            for w in re.findall(r"[a-zà-ỹđ]+", seg.lower())
                            if len(w) >= 2 and w not in _clause_stops
                        }
                        profs.append((nums, toks))
                    return profs

                src_clauses = _clause_profiles(src_masked)
                cand_clauses = _clause_profiles(cand_masked)
                swapped = False
                if len(src_clauses) >= 2 and len(cand_clauses) >= 2:
                    for c_nums, c_toks in cand_clauses:
                        if not c_toks:
                            continue
                        for val in c_nums:
                            same_src = [s_toks for s_nums, s_toks in src_clauses if val in s_nums]
                            diff_src = [s_toks for s_nums, s_toks in src_clauses if val not in s_nums]
                            if not same_src or not diff_src:
                                continue
                            best_same = max(len(c_toks & st) for st in same_src)
                            best_diff = max(len(c_toks & dt) for dt in diff_src)
                            if best_diff > best_same:
                                swapped = True
                                break
                        if swapped:
                            break
                elif len(src_clauses) <= 1:
                    swapped = True
                if swapped:
                    reasons.append("number_order_changed")
    if not extra_vals and not missing_vals:
        # Kiểm tra không làm mất số 0 thập phân có nghĩa (vd 7,0 -> 7) theo đúng số lượng
        for val, frac in src_num_sig:
            # Deduplication may reduce repeats, but one candidate token must retain
            # the source's meaningful decimal precision for each value.
            if frac > 0 and cand_num_sig.get((val, frac), 0) == 0:
                reasons.append(f"decimal_precision_changed:{val}_frac{frac}")
                break

    # 2. Khóa chặt ký hiệu đơn vị (đặc biệt ‰ vs %) và cặp (số, đơn vị)
    src_units = extract_units(src)
    cand_units = extract_units(cand)
    missing_units = sorted(src_units - cand_units)
    extra_units = sorted(cand_units - src_units)
    if missing_units:
        reasons.append(f"missing_units:{missing_units}")
    if extra_units:
        reasons.append(f"extra_units:{extra_units}")
    if not missing_units and not extra_units:
        src_nu_pairs = set(extract_number_unit_pairs(src))
        cand_nu_pairs = set(extract_number_unit_pairs(cand))
        if src_nu_pairs != cand_nu_pairs:
            swapped = sorted(f"{v}:{u}" for v, u in (cand_nu_pairs ^ src_nu_pairs))
            reasons.append(f"number_unit_pair_mismatch:{swapped[:4]}")

    # 3. Khóa mã giống, hoạt chất/mã thuốc BVTV (EC/WP/WG/SC/SL...) — chặn cả missing lẫn extra (hallucinated)
    src_codes = extract_codes(src)
    cand_codes = extract_codes(cand)
    src_comp = re.sub(r"[-_.\s]+", "", norm_vi_key(src))
    cand_comp = re.sub(r"[-_.\s]+", "", norm_vi_key(cand))
    missing_codes = sorted(c for c in src_codes if c not in cand_comp)
    if missing_codes:
        reasons.append(f"missing_codes:{missing_codes[:5]}")
    # Never whitelist raw user `query` codes/tokens as grounded facts — only `src` is verified evidence.
    extra_codes = sorted(
        c for c in cand_codes
        if c not in src_codes and c not in src_comp
    )
    if extra_codes:
        reasons.append(f"extra_codes:{extra_codes[:5]}")

    # 3b. Chặn tên riêng viết hoa giữa câu hoặc tỷ lệ từ nội dung lạ quá cao (bịa đặt mệnh đề/thực thể)
    src_norm = norm_vi_key(src)
    cand_norm = norm_vi_key(cand)
    src_surface = _norm_phrase_surface(src_norm)
    cand_surface = _norm_phrase_surface(cand_norm)
    src_ascii_surface = _norm_phrase_surface(_fold_ascii(src_norm))
    cand_ascii_surface = _norm_phrase_surface(_fold_ascii(cand_norm))

    src_has_epistemic = _has_phrase_word_bound(src_surface, _EPISTEMIC_UNKNOWN_PHRASES) or _has_phrase_word_bound(
        src_ascii_surface, _EPISTEMIC_UNKNOWN_ASCII
    )
    cand_has_epistemic = _has_phrase_word_bound(cand_surface, _EPISTEMIC_UNKNOWN_PHRASES) or _has_phrase_word_bound(
        cand_ascii_surface, _EPISTEMIC_UNKNOWN_ASCII
    )
    src_has_cap = _has_phrase_word_bound(src_surface, _CAPABILITY_HEDGE_PHRASES)
    cand_has_cap = _has_phrase_word_bound(cand_surface, _CAPABILITY_HEDGE_PHRASES)
    src_has_kha_nang = _has_phrase_word_bound(src_surface, ("khả năng",))
    src_has_if = _has_phrase_word_bound(src_surface, ("nếu", "trong trường hợp"))
    cand_has_if = _has_phrase_word_bound(cand_surface, ("nếu", "trong trường hợp"))

    f09_allowed_paraphrase_toks: set[str] = set()
    if src_has_epistemic and cand_has_epistemic:
        f09_allowed_paraphrase_toks.update(
            token
            for ph in (*_EPISTEMIC_UNKNOWN_PHRASES, *_EPISTEMIC_UNKNOWN_ASCII)
            for token in ph.split()
        )
    if src_has_cap and cand_has_cap:
        f09_allowed_paraphrase_toks.update({"có", "thể", "khả", "năng", "co", "the", "kha", "nang"})
    if src_has_if and cand_has_if:
        f09_allowed_paraphrase_toks.update({"nếu", "trong", "trường", "hợp", "neu", "truong", "hop"})

    src_toks = _query_content_tokens(src)
    cand_toks = _query_content_tokens(cand)
    novel_toks = {
        t for t in (cand_toks - src_toks)
        if _fold_ascii(t) not in _VN_SAFE_CONNECTOR_TOKS and t not in f09_allowed_paraphrase_toks
    }
    src_low_words = {w.casefold() for w in re.findall(r"[A-Za-zÀ-ỹĐđ0-9]+", src)}
    cand_clauses = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\s*[;:]\s+|\n+", cand) if s.strip()]
    mid_caps_novel: list[str] = []
    for s_c in cand_clauses:
        words_sc = re.findall(r"[A-Za-zÀ-ỹĐđ0-9]+", s_c)
        for w_sc in words_sc[1:]:
            if (
                len(w_sc) >= 3
                and w_sc[0].isupper()
                and w_sc.casefold() not in src_low_words
                and _fold_ascii(w_sc) not in _VN_SAFE_CONNECTOR_TOKS
                and w_sc.casefold() not in {"bên", "cạnh", "đồng", "thời", "tuy", "nhiên", "ngoài", "đặc", "biệt", "lưu"}
            ):
                mid_caps_novel.append(w_sc)
    if mid_caps_novel:
        reasons.append(f"hallucinated_proper_noun:{sorted(set(mid_caps_novel))[:3]}")
    elif len(cand_toks) >= 6 and (len(novel_toks) / len(cand_toks)) > 0.22:
        reasons.append(f"hallucinated_novel_terms:{sorted(novel_toks)[:4]}")

    # 4. Bảo toàn tên thực thể bắt buộc và tên hoạt chất/thuốc BVTV cấm (nếu có)
    for ent in required_entities or []:
        en = norm_vi_key(ent)
        if len(en) >= 2 and en in src_norm and en not in cand_norm:
            reasons.append(f"missing_entity:{ent}")
            break
    if required_entities and len(required_entities) >= 2 and len(src_order) >= 2:
        src_ent_pos: list[tuple[int, str]] = []
        cand_ent_pos: list[tuple[int, str]] = []
        for ent in required_entities:
            en = norm_vi_key(ent)
            if len(en) < 2:
                continue
            sp = src_norm.find(en)
            cp = cand_norm.find(en)
            if sp >= 0 and cp >= 0:
                src_ent_pos.append((sp, en))
                cand_ent_pos.append((cp, en))
        if len(src_ent_pos) >= 2 and [e for _, e in sorted(src_ent_pos)] != [e for _, e in sorted(cand_ent_pos)]:
            reasons.append("entity_number_slot_swapped")
    for mat in banned_materials or []:
        mn = norm_vi_key(mat)
        if mn and mn in src_norm and mn not in cand_norm:
            reasons.append(f"missing_banned_material:{mat}")

    # 5. Khóa cực tính phủ định / kháng-nhiễm / nhạy cảm-chịu được / cấm pháp lý (F-57)
    _extra_legal_ban_phrases = ("cấm sử dụng", "bị cấm", "lộ trình loại bỏ", "không được phép sử dụng", "rút đăng ký")
    for grp_name, phrases in _POLARITY_GROUPS.items():
        eff_phrases = tuple(dict.fromkeys([*phrases, *_extra_legal_ban_phrases])) if grp_name == "legal_ban" else phrases
        s_has = _has_polarity(src_norm, eff_phrases)
        c_has = _has_polarity(cand_norm, eff_phrases)
        if grp_name == "tolerant_env":
            s_has = s_has or bool(re.search(r"(?<!\w)chịu(?!\w)", src_norm))
            c_has = c_has or bool(re.search(r"(?<!\w)chịu(?!\w)", cand_norm))
        if s_has and not c_has:
            reasons.append(f"dropped_polarity:{grp_name}")
        elif c_has and not s_has:
            reasons.append(f"inverted_or_added_polarity:{grp_name}")

    # Detect negation scope shift across multi-clause contrasts (e.g. "không thơm nhưng kháng rầy" -> "rất thơm nhưng không kháng rầy").
    _src_cl = [c.strip() for c in re.split(r"\b(?:nhưng|còn|trong khi)\b|;", src_norm) if c.strip()]
    _cand_cl = [c.strip() for c in re.split(r"\b(?:nhưng|còn|trong khi)\b|;", cand_norm) if c.strip()]
    if len(_src_cl) >= 2 and len(_cand_cl) >= 2:
        _neg_re_sc = re.compile(r"(?<!\w)(?:không\s+thể|không|chưa|tránh)(?!\w)")
        _src_neg_toks = {
            tok
            for cl in _src_cl
            if _neg_re_sc.search(cl)
            for tok in _query_content_tokens(_neg_re_sc.sub(" ", cl))
        }
        _cand_neg_toks = {
            tok
            for cl in _cand_cl
            if _neg_re_sc.search(cl)
            for tok in _query_content_tokens(_neg_re_sc.sub(" ", cl))
        }
        if _src_neg_toks and _cand_neg_toks and not (_src_neg_toks & _cand_neg_toks):
            reasons.append("negation_scope_shifted")

    # Catch polarity predicates that remain present but exchange their targets
    # across the two sides of a contrast within the same prose block.
    opposing_pairs = (
        ("resistant_pest", "susceptible_pest"),
        ("sensitive_env", "tolerant_env"),
    )
    for first_group, second_group in opposing_pairs:
        if first_group not in _POLARITY_GROUPS or second_group not in _POLARITY_GROUPS:
            continue

        def _polarity_targets(
            text: str, first_group: str, second_group: str
        ) -> dict[str, set[frozenset[str]]]:
            targets: dict[str, set[frozenset[str]]] = {first_group: set(), second_group: set()}
            clauses = re.split(r"\b(?:nhưng|còn|trong khi)\b", text)
            if len(clauses) < 2:
                return targets
            for clause in clauses:
                for group in (first_group, second_group):
                    matched = next(
                        (phrase for phrase in _POLARITY_GROUPS[group] if _has_polarity(clause, (phrase,))),
                        None,
                    )
                    if matched is None and group == "tolerant_env" and re.search(
                        r"(?<!\w)chịu(?!\w)", clause
                    ):
                        matched = "chịu"
                    if matched is None:
                        continue
                    residual = clause.replace(matched, " ")
                    target_tokens = frozenset(_query_content_tokens(residual))
                    if target_tokens:
                        targets[group].add(target_tokens)
            return targets

        source_targets = _polarity_targets(src_norm, first_group=first_group, second_group=second_group)
        candidate_targets = _polarity_targets(cand_norm, first_group=first_group, second_group=second_group)
        if (
            all(source_targets[group] for group in (first_group, second_group))
            and all(candidate_targets[group] for group in (first_group, second_group))
        ):
            src_first = set().union(*source_targets[first_group])
            src_second = set().union(*source_targets[second_group])
            cand_first = set().union(*candidate_targets[first_group])
            cand_second = set().union(*candidate_targets[second_group])
            if ((src_first - src_second) & cand_second) or ((src_second - src_first) & cand_first):
                reasons.append(f"intra_block_polarity_swap:{first_group}:{second_group}")
                break

    # 6. F-09 Modality, epistemic hedging & conditionality lock (normalized synonym groups)
    modality_drift = False
    if src_has_epistemic and not cand_has_epistemic:
        reasons.append("dropped_epistemic_unknown")
        modality_drift = True
    elif cand_has_epistemic and not src_has_epistemic:
        reasons.append("invented_modality_marker:epistemic_unknown")
        modality_drift = True

    if src_has_cap and not cand_has_cap:
        reasons.append("dropped_capability_hedge")
        modality_drift = True
    elif cand_has_cap and not src_has_cap and not (src_has_kha_nang and _has_phrase_word_bound(cand_surface, ("có khả năng",))):
        reasons.append("invented_modality_marker:co_the")
        modality_drift = True

    src_has_lim = _has_phrase_word_bound(src_surface, _LIMITATION_CAVEAT_PHRASES) or _has_phrase_word_bound(
        src_ascii_surface, _LIMITATION_CAVEAT_ASCII
    )
    cand_has_lim = _has_phrase_word_bound(cand_surface, _LIMITATION_CAVEAT_PHRASES) or _has_phrase_word_bound(
        cand_ascii_surface, _LIMITATION_CAVEAT_ASCII
    )
    if src_has_lim and not cand_has_lim:
        reasons.append("dropped_limitation_caveat")
        modality_drift = True
    elif cand_has_lim and not src_has_lim:
        modality_drift = True

    src_hedge_surface = _CORRELATIVE_VUA_RE.sub(" ", src_surface)
    cand_hedge_surface = _CORRELATIVE_VUA_RE.sub(" ", cand_surface)
    for _grp_name, grp_phrases in _HEDGED_CAPABILITY_GROUPS:
        s_grp = _has_phrase_word_bound(src_hedge_surface, grp_phrases)
        c_grp = _has_phrase_word_bound(cand_hedge_surface, grp_phrases)
        if s_grp != c_grp:
            modality_drift = True

    src_cond_surface = _TRONG_KHI_DO_RE.sub(" ", src_surface)
    cand_cond_surface = _TRONG_KHI_DO_RE.sub(" ", cand_surface)
    for cond_name, cond_phrases in _CONDITIONAL_SCOPE_GROUPS:
        s_cond = _has_phrase_word_bound(src_cond_surface, cond_phrases)
        c_cond = _has_phrase_word_bound(cand_cond_surface, cond_phrases)
        if s_cond and not c_cond:
            reasons.append(f"dropped_conditional_scope:{cond_name}")
            modality_drift = True
        elif c_cond and not s_cond:
            reasons.append(f"added_conditional_scope:{cond_name}")
            modality_drift = True

    s_only = bool(_RESTRICTIVE_ONLY_RE.search(src_surface))
    c_only = bool(_RESTRICTIVE_ONLY_RE.search(cand_surface))
    if s_only and not c_only:
        reasons.append("dropped_conditional_scope:restrictive_only")
        modality_drift = True
    elif c_only and not s_only:
        reasons.append("added_conditional_scope:restrictive_only")
        modality_drift = True

    s_abs = _has_phrase_word_bound(src_surface, _ABSOLUTIST_CLAIM_PHRASES) or _has_phrase_word_bound(
        src_ascii_surface, _ABSOLUTIST_CLAIM_ASCII
    )
    c_abs = _has_phrase_word_bound(cand_surface, _ABSOLUTIST_CLAIM_PHRASES) or _has_phrase_word_bound(
        cand_ascii_surface, _ABSOLUTIST_CLAIM_ASCII
    )
    if c_abs and not s_abs:
        reasons.append("invented_absolutist_claim")
        modality_drift = True
    elif s_abs and not c_abs:
        modality_drift = True

    if modality_drift:
        reasons.append("modality_or_hedge_drift")

    if require_material_change and not is_materially_changed(src, cand):
        reasons.append("unchanged_copy")

    return FidelityCheckResult(ok=not reasons, reasons=reasons)
