"""WikiCrop-KG v6.0 — EDC Canonicalization, composite trait buckets, and bio/chem guards (F-73, F-78)."""

from __future__ import annotations

import copy
import re
import unicodedata
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi

_ORTHO_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("oá", "óa"),
    ("oà", "òa"),
    ("oả", "ỏa"),
    ("oã", "õa"),
    ("oạ", "ọa"),
    ("uý", "úy"),
    ("uỳ", "ùy"),
    ("uỷ", "ủy"),
    ("uỹ", "ũy"),
    ("uỵ", "ụy"),
    ("prôtein", "protein"),
    ("axít", "axit"),
    ("urê", "ure"),
    ("uré", "ure"),
    ("nẩy", "nảy"),
)

_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉²³", "012345678923")

_GENERIC_PREFIX_RE = {
    "CayTrong": re.compile(r"^(?:cây|loài)\s+", re.IGNORECASE),
    "GiongCay": re.compile(r"^(?:giống\s+(?:cây\s+)?|cây\s+)", re.IGNORECASE),
    "SauBenh": re.compile(r"^(?:bệnh|con|loài|sâu hại)\s+", re.IGNORECASE),
    "DiaDanh": re.compile(r"^(?:tỉnh|thành phố|vùng|huyện)\s+", re.IGNORECASE),
    "GiaiDoanSinhTruong": re.compile(r"^(?:giai đoạn|thời kỳ|thời điểm|lúc|khi)\s+", re.IGNORECASE),
    "PhanLoaiSinhHoc": re.compile(r"^(?:giới|ngành|lớp|bộ|họ|chi|loài)\s+", re.IGNORECASE),
}
_TAXON_SUFFIX_RE = re.compile(r"\s*\((?:giới|ngành|lớp|bộ|họ|chi|loài)\)\s*$", re.IGNORECASE)
_TAXON_SYNONYM_MAP: dict[str, str] = {
    "ho dau": "Fabaceae",
    "ho chuoi": "Musaceae",
    "ho bim bim": "Convolvulaceae",
    "chi chuoi": "Musa",
}
_VARIETY_CODE_RE = re.compile(r"\b([A-Za-z]{1,6}[-.]?\d{1,5}[A-Za-z0-9-]*)\b")
_CODE_HYPHEN_RE = re.compile(r"(?<=[a-z])-(?=\d)|(?<=\d)-(?=[a-z0-9])")
_IGNORE_ORPHAN_CODES: frozenset[str] = frozenset({"f1", "f2", "f3", "p1", "p2", "v1", "v2", "r1", "r2"})

# Trailing stage/part modifiers safe to strip when canonicalizing a TinhTrang concept name
# (observations still preserve full qualifier_part / stage_name / season in composite bucket keys).
_TINH_TRANG_TRAILING_MODS_RE = re.compile(
    r"\s+(?:cây\s+con|cây\s+trưởng\s+thành|trưởng\s+thành|lúc\s+chín|khi\s+chín|lúc\s+thu\s+hoạch|cây)$",
    re.IGNORECASE,
)

# Chemical classification for F-78: prevent element <-> oxide <-> fertilizer cross-merging.
_CHEM_ELEMENTS: frozenset[str] = frozenset({
    "kali", "k", "lan", "p", "dam", "nito", "n", "canxi", "ca",
    "magie", "mg", "luu huynh", "s", "sat", "fe", "kem", "zn",
    "dong", "cu", "bo", "b", "mangan", "mn", "silic", "si", "molipden", "mo",
})
_CHEM_OXIDES: frozenset[str] = frozenset({
    "k2o", "p2o5", "cao", "mgo", "so3", "sio2", "fe2o3", "zno", "cuo", "b2o3", "mno",
})
_CHEM_FERTILIZER_KEYWORDS: frozenset[str] = frozenset({
    "kali clorua", "kcl", "kali sunfat", "k2so4", "kali nitrat", "kno3",
    "super lan", "supe lan", "lan nung chay", "lan van dien", "dap", "map",
    "voi", "voi bot", "voi song", "voi nung", "voi nong nghiep", "dolomite",
    "phan ure", "ure", "phan dam ure", "dam ure", "urea",
    "npk", "sa", "dam sunfat", "phan lan", "phan kali", "phan dam", "phan chuong",
    "phan huu co", "phan vi sinh",
})

_UREA_SYNONYMS: frozenset[str] = frozenset({
    "phan ure", "phan dam ure", "dam ure", "ure", "urea",
})

_CROP_SYNONYM_MAP: dict[str, str] = {
    "dau phong": "Lạc",
    "dau phung": "Lạc",
    "bap": "Ngô",
    "bong vai": "Bông",
    "lua nuoc": "Lúa",
    "lua trong": "Lúa",
    "dau nanh": "Đậu tương",
    "b. rapa": "Brassica rapa",
    "b. juncea": "Cải mù tạt Ấn Độ",
    "mu tat an do": "Cải mù tạt Ấn Độ",
}

_NHOM_CAY_SYNONYM_MAP: dict[str, str] = {
    "cay an trai": "Cây ăn quả",
    "cay cu": "Cây lấy củ",
    "cay ngu coc": "Ngũ cốc",
    "ho bau bi": "Họ bầu, bí, dưa",
    "nhom cai dau": "Cải dầu",
    "ngu coc nho hat": "Cây ngũ cốc nhỏ",
    "dau do": "Cây họ đậu",
}

_FORMULATION_SUFFIX_RE = re.compile(r"\d\s*(?:ec|sc|wp|wg|sl|sg|wdg|sp|od|ew|fs|gr)\b", re.IGNORECASE)

_NON_PLANT_TAXON_TOKENS: frozenset[str] = frozenset({
    "fungi", "animalia", "insecta", "bacteria", "oomycota", "oomycetes",
    "ascomycota", "basidiomycota", "arthropoda", "nematoda", "viruses", "virus",
    "protozoa", "chromista", "mollusca", "gastropoda", "arachnida", "acari",
    "lepidoptera", "coleoptera", "hemiptera", "homoptera", "diptera", "thysanoptera",
    "nấm", "vi khuẩn", "côn trùng", "động vật", "tuyến trùng", "nhện",
})

# Hard blocklist ported from v6.5.11 P0/P1/P2 audits (unordered pairs by lowercase stripped text or key suffix)
_RAW_DO_NOT_MERGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("dona", "chom_chom_dona"),
    ("bong_vai_l18", "lac_l18"),
    ("dau_tuong_dt2008", "dau_tuong_dt2008db"),
    ("dua_xiem_luc", "dua_xiem_lun"),
    ("bac_ha_a", "bac_ha_au"),
    ("cam_ba_la", "cam"),
    ("cam_chum", "cam"),
    ("dua_nuoc", "dua"),
    ("barnyard_millet", "japanese_barnyard_millet"),
    ("day", "day_qua_dai"),
    ("lua_nep_phu_tan", "lua_ck92"),
    ("nep_phu_tan", "nep_ag"),
    ("nep_phu_tan", "lua_ck92"),
    ("hldn_29", "omdn_29"),
    ("om49006", "lua_om4900"),
    ("mit_thai", "mit_thai_sieu_som"),
    ("lua_mi_compact", "lua_mi_cung"),
    ("lua_mi_compact", "lua_mi_spelt"),
    ("lua_mi_compact", "lua_mi_thong_thuong"),
    ("lua_mi_cung", "lua_mi_spelt"),
    ("lua_mi_cung", "lua_mi_thong_thuong"),
    ("lua_mi_spelt", "lua_mi_thong_thuong"),
    ("einkorn", "emmer"),
    ("einkorn", "khorasan"),
    ("mtd178", "mtd_176"),
    ("lua_om8928", "om8927"),
    ("vn01_2", "vn02_2"),
    ("vn01_2", "vn01_4"),
    ("vn02_2", "vn01_4"),
    ("rht1", "rht2"),
    ("karate 2.5ec", "karate 25ec"),
    ("dipel 3.2wp", "dipel 32 wp"),
    ("bulldock 2,5ec", "bulldock 25 ec"),
    ("than ho", "thanh go"),
    ("thần hổ", "thanh gỗ"),
    ("axit linoleic", "axit linolenic"),
    ("linoleic", "linolenic"),
    ("pufa", "mufa"),
    ("vĩnh phúc", "vĩnh phú"),
    ("tiền giang", "tiền giang cũ"),
    ("đơn dương", "đông dương"),
    ("hậu giang", "hà giang"),
    ("trung á", "trung âu"),
    ("phú thọ", "phúc thọ"),
    ("bình thuận", "ninh thuận"),
    ("yên quang", "tuyên quang"),
    ("tiền giang", "kiên giang"),
    ("tây nguyên", "thái nguyên"),
    ("thái lan", "hà lan"),
    ("đông nam á", "đông nam bộ"),
    ("đồng bằng sông cửu long", "đồng bằng sông hồng"),
    ("an giang", "hà giang"),
    ("sâu đục trái", "sâu đục vỏ trái"),
    ("vi rút y", "vi rút"),
    ("vi rút x", "vi rút"),
    ("vi rút s", "vi rút"),
    ("vi rút m", "vi rút"),
    ("brassicaceae", "brassiceae"),
    ("crotalaria", "crotalarieae"),
    ("brassica", "brassiceae"),
    ("eleusine coracana subsp. africana", "eleusine coracana subsp. coracana"),
    ("dừa", "dứa"),
    ("tràm", "trâm"),
    ("bọ dưa", "bọ dừa"),
    ("bọ ve", "bọ vẽ"),
    ("dừa dứa", "dừa dừa"),
)


def _strip_key_prefix(key: str) -> str:
    k = str(key or "").strip().lower()
    return k.split(":", 1)[1] if ":" in k else k


DO_NOT_MERGE_BLOCKLIST: frozenset[frozenset[str]] = frozenset(
    frozenset((_strip_key_prefix(a), _strip_key_prefix(b))) for a, b in _RAW_DO_NOT_MERGE_PAIRS
)


def _is_blocked_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
    ka = _strip_key_prefix(str(a.get("entity_key") or ""))
    kb = _strip_key_prefix(str(b.get("entity_key") or ""))
    ta = str(a.get("ten") or "").strip().lower()
    tb = str(b.get("ten") or "").strip().lower()
    for pa, pb in ((ka, kb), (ta, tb)):
        if pa and pb and frozenset((pa, pb)) in DO_NOT_MERGE_BLOCKLIST:
            return True
    return False


_SAFE_SPELLING_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("ròi đục", "giòi đục"),
    ("dòi đục", "giòi đục"),
    ("rỉ sắt", "gỉ sắt"),
    ("vi rút", "virus"),
    ("prôtein", "protein"),
)

_GENERIC_SINGLE_ALIASES: frozenset[str] = frozenset({
    "lúa", "lua", "cây", "cay", "bệnh", "benh", "sâu", "sau", "giống", "giong",
    "hạt", "hat", "quả", "qua", "lá", "la", "trắng", "trang", "đen", "den",
    "đỏ", "do", "xanh", "vàng", "vang", "thơm", "thom", "cao", "thấp", "thap",
    "lùn", "lun", "nếp", "nep", "tẻ", "te", "nấm", "nam", "rầy", "ray",
})

_CULTIVAR_WRONG_TYPE_ALIAS_RE = re.compile(
    r"^(?:gạo|trà|bột|nước|bánh|kẹo|mứt|dầu|rượu|tinh bột)\s+",
    re.IGNORECASE,
)

_KNOWN_CORRUPT_ALIAS_SUBSTRS: tuple[str, ...] = (
    "trà thơm sóc trăng",
    "bình st25",
)

_PHYSIO_SYMPTOMS_AS_PEST: frozenset[str] = frozenset({
    "nứt trái", "rụng trái non", "rụng quả non",
})


def _clean_entity_aliases(label: str, canonical_ten: str, raw_aliases: list[str]) -> list[str]:
    """Lọc bỏ alias rác, trùng tên chuẩn, từ đơn chung, câu dài và cụm sai loại/dịch lỗi."""
    ten_n = norm_vi_key(canonical_ten)
    out: list[str] = []
    seen: set[str] = {ten_n}
    for raw in raw_aliases:
        s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(raw or ""))).strip()
        if not s:
            continue
        nk = norm_vi_key(s)
        if not nk or nk in seen:
            continue
        s_low = s.lower()
        if any(bad in s_low for bad in _KNOWN_CORRUPT_ALIAS_SUBSTRS):
            continue
        if label != "TacGiaDonVi" and (len(s) > 65 or len(s.split()) > 10):
            continue
        is_code = any(ch.isdigit() for ch in s) and len(s) >= 2
        if len(s) <= 2 and not is_code and label not in {"HoatChatDuongChat", "PhanNhomGiong"}:
            continue
        if label in {"CayTrong", "GiongCay", "SauBenh"} and " " not in nk and nk in _GENERIC_SINGLE_ALIASES:
            continue
        if label == "GiongCay" and _CULTIVAR_WRONG_TYPE_ALIAS_RE.match(s):
            continue
        seen.add(nk)
        out.append(s)
    return out


# Distinct SauBenh heads that must never be conflated even via noisy aliases (F-78).
_DISTINCT_PEST_HEAD_PAIRS: frozenset[frozenset[str]] = frozenset({
    frozenset({"than thu", "dom la"}),
    frozenset({"suong mai", "dom nau"}),
    frozenset({"sau duc qua", "sau xam"}),
    frozenset({"sau ve bua", "ruoi duc la"}),
    frozenset({"heo xanh vi khuan", "heo ru"}),
    frozenset({"vang la", "kham vang"}),
})


def _strip_accents(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "").replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", nfc)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _norm_ascii(text: str) -> str:
    s = _strip_accents(text).lower().translate(_SUBSCRIPT_MAP)
    s = s.replace("p205", "p2o5").replace("k20", "k2o")
    return re.sub(r"\s+", " ", s).strip()


def _norm_ortho(text: str) -> str:
    s = norm_vi_key(text).translate(_SUBSCRIPT_MAP)
    for src, dst in _ORTHO_REPLACEMENTS:
        s = s.replace(src, dst)
    for src, dst in _SAFE_SPELLING_REPLACEMENTS:
        s = s.replace(src, dst)
    s = re.sub(r"\bp205\b", "p2o5", s, flags=re.IGNORECASE)
    s = re.sub(r"\bk20\b", "k2o", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _canonical_trait_head(text: str) -> str:
    """Strip trailing stage/part modifiers from a TinhTrang label while preserving non-empty core."""
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()
    while True:
        candidate = _TINH_TRANG_TRAILING_MODS_RE.sub("", cleaned).strip()
        if candidate and candidate != cleaned and len(candidate) >= 3:
            cleaned = candidate
        else:
            break
    return cleaned


_CHEM_PAREN_SYM_RE = re.compile(r"\s*\(\s*(?:n|p|k|ca|mg|s|fe|zn|cu|b|mn|si|mo|naa)\s*\)\s*$", re.IGNORECASE)
_CHEM_ALIAS_CANON: dict[str, str] = {
    "napthalen acetic acid (naa)": "naa",
    "naphthalene acetic acid (naa)": "naa",
}


def _chemical_category(name: str, sub_label: str) -> str:
    low = _norm_ascii(name)
    if not low:
        return "unknown"
    if low in _CHEM_OXIDES:
        return "oxide"
    if sub_label == "SanPhamVatTu" or low in _CHEM_FERTILIZER_KEYWORDS:
        return "fertilizer"
    if low.startswith(("phan ", "super ", "supe ", "che pham ", "thuoc ", "voi ")):
        return "fertilizer"
    low_base = _CHEM_PAREN_SYM_RE.sub("", low).strip()
    if low in _CHEM_ELEMENTS or low_base in _CHEM_ELEMENTS or (sub_label == "HoatChatDuongChat" and low == "manga"):
        return "element"
    return "other"


def _chemical_canonical_key(name: str, sub_label: str) -> str:
    low = _norm_ascii(name)
    if low in _CHEM_ALIAS_CANON:
        return _CHEM_ALIAS_CANON[low]
    low = re.sub(r"(?<=\d)\s+(?=(?:ec|wp|wg|sc|sl|wsg|ew|gr|sp|od|fs|wdg)\b)", "", low)
    low = re.sub(r"\bnpk\s*\(\s*(\d{1,2}[-:]\d{1,2}[-:]\d{1,2}(?:[-+][a-z0-9]+)?)\s*\)", r"npk \1", low)
    low_base = _CHEM_PAREN_SYM_RE.sub("", low).strip()
    if sub_label == "HoatChatDuongChat" and low_base in _CHEM_ELEMENTS:
        low = low_base
    if low in _UREA_SYNONYMS:
        return "phan_ure"
    # Fix known source OCR typo under HoatChatDuongChat ("manga" -> "mangan") without touching GiongCay: Manga
    if sub_label == "HoatChatDuongChat" and low == "manga":
        return "mangan"
    return slugify_vi(low)


def _pest_head_ortho(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", name or "")).strip()
    cleaned = _GENERIC_PREFIX_RE["SauBenh"].sub("", cleaned).strip()
    return _norm_ortho(cleaned)


def _pest_head_ascii(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", unicodedata.normalize("NFC", name or "")).strip()
    cleaned = _GENERIC_PREFIX_RE["SauBenh"].sub("", cleaned).strip()
    return _norm_ascii(cleaned)


def composite_trait_bucket_key(obs: dict[str, Any]) -> tuple[str, str, str, str, str]:
    """Return composite key (norm_attr, norm_part, norm_stage, norm_season, canonical_unit) (F-73)."""
    attr = obs.get("attribute_canonical") or obs.get("trait_name") or ""
    part = obs.get("qualifier_part") or obs.get("bo_phan") or ""
    stage = obs.get("stage_name") or obs.get("giai_doan") or ""
    season = obs.get("season") or obs.get("thoi_vu") or ""
    unit = obs.get("canonical_unit") or obs.get("unit_raw") or ""
    return (
        _norm_ortho(str(attr)),
        _norm_ortho(str(part)),
        _norm_ortho(str(stage)),
        _norm_ortho(str(season)),
        norm_vi_key(str(unit)),
    )


def _numeric_range(obs: dict[str, Any]) -> tuple[float | None, float | None]:
    lo = obs.get("canonical_value_min")
    hi = obs.get("canonical_value_max")
    if lo is None and hi is None:
        lo = obs.get("gia_tri_min")
        hi = obs.get("gia_tri_max")
    lo_f = float(lo) if lo is not None else None
    hi_f = float(hi) if hi is not None else None
    if lo_f is not None and hi_f is not None and lo_f > hi_f:
        lo_f, hi_f = hi_f, lo_f
    return lo_f, hi_f


def _ranges_conflict(
    a_lo: float | None,
    a_hi: float | None,
    b_lo: float | None,
    b_hi: float | None,
    rel_tol: float = 0.05,
) -> bool:
    if a_lo is None and a_hi is None:
        return False
    if b_lo is None and b_hi is None:
        return False
    a_min = float("-inf") if a_lo is None else a_lo
    a_max = float("inf") if a_hi is None else a_hi
    b_min = float("-inf") if b_lo is None else b_lo
    b_max = float("inf") if b_hi is None else b_hi
    ref = max(
        abs(x) for x in (a_lo, a_hi, b_lo, b_hi) if x is not None
    ) if any(x is not None for x in (a_lo, a_hi, b_lo, b_hi)) else 1.0
    tol = max(rel_tol * ref, 1e-6)
    return (a_max + tol < b_min) or (b_max + tol < a_min)


def mark_conflicts_v60(observations: list[dict[str, Any]]) -> int:
    """Flag numeric conflicts strictly within identical (subject_key, composite_trait_bucket_key)."""
    buckets: dict[tuple[str, tuple[str, str, str, str, str]], list[tuple[int, float | None, float | None]]] = {}
    for idx, obs in enumerate(observations):
        obs["conflict_flag"] = False
        if obs.get("ocr_temp_suspect") or obs.get("unit_conversion_status") == "unconverted":
            continue
        lo, hi = _numeric_range(obs)
        if lo is None and hi is None:
            continue
        subj = norm_vi_key(str(obs.get("subject_key") or ""))
        key = (subj, composite_trait_bucket_key(obs))
        buckets.setdefault(key, []).append((idx, lo, hi))

    flagged: set[int] = set()
    for items in buckets.values():
        if len(items) < 2:
            continue
        for i in range(len(items)):
            idx_a, a_lo, a_hi = items[i]
            for j in range(i + 1, len(items)):
                idx_b, b_lo, b_hi = items[j]
                if _ranges_conflict(a_lo, a_hi, b_lo, b_hi):
                    flagged.add(idx_a)
                    flagged.add(idx_b)

    for idx in flagged:
        observations[idx]["conflict_flag"] = True
    return len(flagged)


def scope_growth_stage_key(stage_code: str, crop_slug: str) -> str:
    """Return a crop-scoped growth stage key so R1/R6/V1 never collide across crops."""
    crop_s = slugify_vi(crop_slug or "unknown")
    stage_s = slugify_vi(stage_code or "unknown")
    return f"giaidoan:{crop_s}:{stage_s}"


def can_merge_entities_v60(ent_a: dict[str, Any], ent_b: dict[str, Any]) -> bool:
    """Biological & chemical compatibility guard deciding whether two entities may merge (F-78)."""
    label_a = str(ent_a.get("sub_label") or ent_a.get("label") or "").strip()
    label_b = str(ent_b.get("sub_label") or ent_b.get("label") or "").strip()
    if not label_a or label_a != label_b:
        return False

    name_a = str(ent_a.get("ten") or "").strip()
    name_b = str(ent_b.get("ten") or "").strip()
    if not name_a or not name_b:
        return False
    if _is_blocked_pair(ent_a, ent_b):
        return False

    # SauBenh: never allow alias hijacking or diacritic collisions (Bọ dưa != Bọ dừa, Bọ ve != Bọ vẽ)
    if label_a == "SauBenh":
        head_a_asc = _pest_head_ascii(name_a)
        head_b_asc = _pest_head_ascii(name_b)
        if not head_a_asc or not head_b_asc:
            return False
        if frozenset({head_a_asc, head_b_asc}) in _DISTINCT_PEST_HEAD_PAIRS:
            return False
        return _pest_head_ortho(name_a) == _pest_head_ortho(name_b)

    # HoatChatDuongChat & SanPhamVatTu: block element <-> oxide <-> fertilizer cross-merging
    if label_a in {"HoatChatDuongChat", "SanPhamVatTu"}:
        cat_a = _chemical_category(name_a, label_a)
        cat_b = _chemical_category(name_b, label_b)
        if cat_a != cat_b:
            return False
        key_a = _chemical_canonical_key(name_a, label_a)
        key_b = _chemical_canonical_key(name_b, label_b)
        if key_a == key_b:
            if _norm_ortho(re.sub(r"\s+", " ", name_a.lower())) == _norm_ortho(re.sub(r"\s+", " ", name_b.lower())):
                return True
            if _norm_ascii(name_a) in _UREA_SYNONYMS and _norm_ascii(name_b) in _UREA_SYNONYMS:
                return True
            if _norm_ascii(name_a) in {"p2o5", "k2o", "manga", "mangan"} and _norm_ascii(name_b) in {"p2o5", "k2o", "manga", "mangan"}:
                return True
            base_a = _norm_ortho(_CHEM_PAREN_SYM_RE.sub("", name_a.lower()).strip())
            base_b = _norm_ortho(_CHEM_PAREN_SYM_RE.sub("", name_b.lower()).strip())
            if base_a and base_a == base_b:
                return True
            if _norm_ascii(name_a) in _CHEM_ALIAS_CANON or _norm_ascii(name_b) in _CHEM_ALIAS_CANON:
                return True
        return False

    # TinhTrang: strip trailing stage/part modifiers while PRESERVING Vietnamese tones (Hình dạng != Hình dáng)
    if label_a == "TinhTrang":
        core_a = _norm_ortho(_canonical_trait_head(name_a))
        core_b = _norm_ortho(_canonical_trait_head(name_b))
        return bool(core_a and core_a == core_b)

    # Other labels: accent-preserving _norm_ortho (NEVER raw _norm_ascii) so Dứa != Dừa, Tràm != Trâm, Chín sữa != Chín sửa
    prefix_re = _GENERIC_PREFIX_RE.get(label_a)
    clean_a = prefix_re.sub("", name_a).strip() if prefix_re else name_a
    clean_b = prefix_re.sub("", name_b).strip() if prefix_re else name_b
    norm_a = _norm_ortho(clean_a)
    norm_b = _norm_ortho(clean_b)
    if label_a == "CayTrong":
        syn_a = _CROP_SYNONYM_MAP.get(_norm_ascii(norm_a))
        syn_b = _CROP_SYNONYM_MAP.get(_norm_ascii(norm_b))
        if syn_a:
            norm_a = _norm_ortho(syn_a)
        if syn_b:
            norm_b = _norm_ortho(syn_b)
    elif label_a == "NhomCay":
        syn_a = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(norm_a))
        syn_b = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(norm_b))
        if syn_a:
            norm_a = _norm_ortho(syn_a)
        if syn_b:
            norm_b = _norm_ortho(syn_b)
    elif label_a == "PhanNhomGiong":
        norm_a = re.sub(r"^nhóm\s+", "", norm_a).strip()
        norm_b = re.sub(r"^nhóm\s+", "", norm_b).strip()
    elif label_a == "GiaiDoanSinhTruong":
        norm_a = re.sub(r"^cây\s+", "", norm_a).strip()
        norm_b = re.sub(r"^cây\s+", "", norm_b).strip()
    elif label_a == "DieuKienMoiTruong":
        norm_a = re.sub(r"^vùng\s+", "", norm_a).strip()
        norm_b = re.sub(r"^vùng\s+", "", norm_b).strip()
    elif label_a == "DiaDanh":
        norm_a = re.sub(r",\s*việt\s+nam$", "", norm_a).strip()
        norm_b = re.sub(r",\s*việt\s+nam$", "", norm_b).strip()
    elif label_a == "GiongCay":
        norm_a = _CODE_HYPHEN_RE.sub("", norm_a)
        norm_b = _CODE_HYPHEN_RE.sub("", norm_b)
    elif label_a == "PhanLoaiSinhHoc":
        raw_a = _TAXON_SUFFIX_RE.sub("", name_a).strip()
        raw_b = _TAXON_SUFFIX_RE.sub("", name_b).strip()
        syn_a = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(raw_a)))
        syn_b = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(raw_b)))
        if syn_a:
            norm_a = _norm_ortho(syn_a)
        else:
            norm_a = _norm_ortho(prefix_re.sub("", raw_a).strip() if prefix_re else raw_a)
        if syn_b:
            norm_b = _norm_ortho(syn_b)
        else:
            norm_b = _norm_ortho(prefix_re.sub("", raw_b).strip() if prefix_re else raw_b)
    return bool(norm_a and norm_a == norm_b)


def _is_non_plant_taxon(ent: dict[str, Any]) -> bool:
    label = str(ent.get("sub_label") or ent.get("label") or "")
    if label != "PhanLoaiSinhHoc":
        return False
    kingdom = _norm_ascii(str(ent.get("kingdom") or ent.get("gioi") or ""))
    if kingdom and kingdom != "plantae" and kingdom != "thuc vat":
        return True
    ten_ascii = _norm_ascii(str(ent.get("ten") or ""))
    parent_ascii = _norm_ascii(str(ent.get("parent_taxon") or ""))
    combined = f"{ten_ascii} {parent_ascii}"
    return any(tok in combined.split() for tok in _NON_PLANT_TAXON_TOKENS)


def _canonical_entity_name(label: str, members: list[dict[str, Any]]) -> str:
    names = [str(m.get("ten") or "").strip() for m in members if str(m.get("ten") or "").strip()]
    if not names:
        return ""
    if label == "TinhTrang":
        cores = [_canonical_trait_head(n) for n in names]
        # Prefer shortest core name with Vietnamese diacritics/capitalization
        cores.sort(key=lambda s: (len(s), not any(ord(c) > 127 for c in s), not s[0].isupper(), s))
        return cores[0]
    if label == "CayTrong":
        prefix_re = _GENERIC_PREFIX_RE[label]
        for n in names:
            stripped = prefix_re.sub("", n).strip()
            syn = _CROP_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(stripped)))
            if syn:
                return syn
        cleaned_names = [
            (prefix_re.sub("", n).strip()[:1].upper() + prefix_re.sub("", n).strip()[1:])
            if prefix_re.match(n) and prefix_re.sub("", n).strip()
            else n
            for n in names
        ]
        cleaned_names.sort(
            key=lambda s: (
                not any(ord(c) > 127 for c in s),
                not s[0].isupper(),
                len(s),
                s,
            )
        )
        return cleaned_names[0]
    if label == "NhomCay":
        for n in names:
            syn = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(n)))
            if syn:
                return syn
    if label == "PhanLoaiSinhHoc":
        prefix_re = _GENERIC_PREFIX_RE[label]
        cleaned_taxa: list[str] = []
        for n in names:
            no_suf = _TAXON_SUFFIX_RE.sub("", n).strip()
            syn = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(no_suf)))
            if syn:
                return syn
            stripped = prefix_re.sub("", no_suf).strip()
            if stripped:
                cleaned_taxa.append(stripped)
        if cleaned_taxa:
            cleaned_taxa.sort(
                key=lambda s: (
                    not s[0].isupper(),
                    any(ord(c) > 127 for c in s),
                    len(s),
                    s,
                )
            )
            return cleaned_taxa[0]
    if label == "GiongCay":
        prefix_re = _GENERIC_PREFIX_RE[label]
        # Prefer form without leading "Giống ", with diacritics, capitalized, then shortest
        names.sort(
            key=lambda s: (
                bool(prefix_re.match(s)),
                not any(ord(c) > 127 for c in s),
                not s[0].isupper(),
                len(s),
                s,
            )
        )
        return names[0]
    if label == "HoatChatDuongChat":
        if any(_norm_ascii(n) == "mangan" for n in names):
            return "mangan"
        if all(_norm_ascii(n) == "manga" for n in names):
            return "mangan"
        names = [re.sub(r"\bP205\b", "P2O5", re.sub(r"\bK20\b", "K2O", n, flags=re.IGNORECASE), flags=re.IGNORECASE) for n in names]
    if label == "DiaDanh":
        names = [re.sub(r",\s*Việt\s+Nam$", "", n, flags=re.IGNORECASE).strip() or n for n in names]
    # Prefer non-OCR-typo, capitalized diacritic form, then shortest clean surface
    names.sort(key=lambda s: (bool(re.search(r"\b(?:P205|K20)\b", s, re.IGNORECASE)), not s[0].isupper(), not any(ord(c) > 127 for c in s), len(s), s))
    return names[0]


def _extract_single_variety_code(name: str) -> str:
    """Return normalized single alphanumeric cultivar code if present and unambiguous."""
    matches = _VARIETY_CODE_RE.findall(name or "")
    if len(matches) != 1:
        return ""
    code = re.sub(r"[-_.\s]+", "", matches[0].lower())
    if len(code) < 3 or code in _IGNORE_ORPHAN_CODES:
        return ""
    if re.fullmatch(r"\d+(?:g|kg|cm|mm|m|ha|ml|l|ec|sc|wp|wg|sl)", code):
        return ""
    return code


def _parent_scoped_orphan_code_merge(
    merged_entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    key_remap: dict[str, str],
) -> tuple[list[dict[str, Any]], int]:
    """Merge bare cultivar codes (e.g. 'ST25') into '<Crop> <Code>' ONLY when uniquely mapped to 1 parent crop (CTCR = 0%)."""
    ent_by_key: dict[str, dict[str, Any]] = {str(e.get("entity_key") or ""): e for e in merged_entities if e.get("entity_key")}
    crop_keys: dict[str, str] = {}
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") == "CayTrong":
            ck = str(e.get("entity_key") or "")
            for nm in [e.get("ten"), *list(e.get("aliases") or [])]:
                na = _norm_ascii(_GENERIC_PREFIX_RE["CayTrong"].sub("", str(nm or "")).strip())
                if na and len(na) >= 2:
                    crop_keys.setdefault(na, ck)
    sorted_crop_names = sorted(crop_keys.keys(), key=len, reverse=True)

    # Explicit BAO_GOM (CayTrong -> GiongCay) parents (already remapped by Phase 1)
    explicit_parents: dict[str, set[str]] = {}
    for rel in relationships:
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = key_remap.get(str(rel.get("src_key") or ""), str(rel.get("src_key") or ""))
        dk = key_remap.get(str(rel.get("dst_key") or ""), str(rel.get("dst_key") or ""))
        s_ent = ent_by_key.get(sk)
        d_ent = ent_by_key.get(dk)
        if s_ent and d_ent and s_ent.get("sub_label") == "CayTrong" and d_ent.get("sub_label") == "GiongCay":
            explicit_parents.setdefault(dk, set()).add(sk)

    def _infer_prefix_crop(name: str) -> str:
        clean = _GENERIC_PREFIX_RE["GiongCay"].sub("", name or "").strip()
        na = _norm_ascii(clean)
        for cname in sorted_crop_names:
            if na.startswith(f"{cname} "):
                return crop_keys[cname]
        return ""

    # Index non-bare-code varieties by (code -> parent_crop_key -> list[(is_exact_crop_code, norm_clean, entity_key)])
    code_targets: dict[str, dict[str, list[tuple[bool, str, str]]]] = {}
    bare_code_items: list[tuple[str, str]] = []  # (code, entity_key)
    crop_omitted_items: list[tuple[str, str, str]] = []  # (code, norm_clean, entity_key)
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        ten = str(e.get("ten") or "").strip()
        code = _extract_single_variety_code(ten)
        if not code:
            continue
        clean_ascii = _CODE_HYPHEN_RE.sub("", _norm_ascii(_GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip()))
        compact_clean = re.sub(r"[-_.\s]+", "", clean_ascii)
        if compact_clean == code:
            bare_code_items.append((code, ek))
            continue
        p_crop = _infer_prefix_crop(ten)
        has_crop_prefix = bool(p_crop)
        if not p_crop:
            ep = explicit_parents.get(ek, set())
            if len(ep) == 1:
                p_crop = next(iter(ep))
        if not has_crop_prefix:
            crop_omitted_items.append((code, clean_ascii, ek))
        if not p_crop:
            continue
        # Is this exactly "<crop_name> <code>"?
        p_ten_ascii = _norm_ascii(str(ent_by_key[p_crop].get("ten") or ""))
        expected_compact = re.sub(r"[-_.\s]+", "", f"{p_ten_ascii}{code}")
        is_exact = compact_clean == expected_compact
        code_targets.setdefault(code, {}).setdefault(p_crop, []).append((is_exact, clean_ascii, ek))

    # Merge bare code into target ONLY when code maps to exactly 1 parent crop & unambiguous target
    orphan_remap: dict[str, str] = {}
    strip_giong_prefix_targets: set[str] = set()
    for code, orphan_key in bare_code_items:
        by_crop = code_targets.get(code, {})
        if len(by_crop) != 1:
            continue
        target_crop, candidates = next(iter(by_crop.items()))
        ep_orphan = explicit_parents.get(orphan_key, set())
        if ep_orphan and target_crop not in ep_orphan:
            continue
        if len(ep_orphan) > 1:
            continue
        exact_cands = [ek for is_ex, _nc, ek in candidates if is_ex]
        if len(exact_cands) == 1:
            target_key = exact_cands[0]
        elif len(candidates) == 1:
            # Guard: do not fold a base code (e.g. IR64) into a distinct modified line (e.g. IR64 Saltol)
            p_ten_ascii = _norm_ascii(str(ent_by_key[target_crop].get("ten") or ""))
            cand_norm = candidates[0][1]
            expected_exact = f"{p_ten_ascii} {code}"
            cand_compact = re.sub(r"[-_.\s]+", " ", cand_norm).strip()
            if cand_compact == expected_exact or re.sub(r"\s+", "", cand_compact) == re.sub(r"\s+", "", expected_exact):
                target_key = candidates[0][2]
            else:
                continue
        else:
            continue
        if target_key != orphan_key and not _is_blocked_pair(ent_by_key[orphan_key], ent_by_key[target_key]):
            orphan_remap[orphan_key] = target_key

    # Merge crop-prefix-omitted varieties (e.g. "Japonica DS1" -> "Lúa Japonica DS1", "NK67 BT/GT" -> "Ngô NK67 BT/GT")
    for code, orphan_norm, orphan_key in crop_omitted_items:
        if orphan_key in orphan_remap:
            continue
        by_crop = code_targets.get(code, {})
        if len(by_crop) != 1:
            continue
        target_crop, candidates = next(iter(by_crop.items()))
        ep_orphan = explicit_parents.get(orphan_key, set())
        if ep_orphan and ep_orphan != {target_crop}:
            continue
        p_ten_ascii = _norm_ascii(str(ent_by_key[target_crop].get("ten") or ""))
        expected_norm = f"{p_ten_ascii} {orphan_norm}"
        matched_targets = [
            ek for _is_ex, cand_norm, ek in candidates
            if ek != orphan_key and cand_norm == expected_norm
        ]
        if len(matched_targets) == 1:
            target_key = matched_targets[0]
            if not _is_blocked_pair(ent_by_key[orphan_key], ent_by_key[target_key]):
                orphan_remap[orphan_key] = target_key
                strip_giong_prefix_targets.add(target_key)

    # Also merge safe non-code orphan GiongCay names (e.g. "An Phước" -> "Mận An Phước",
    # "Monthong" -> "Sầu riêng Monthong", "Musang King" -> "Sầu riêng Musang King")
    # ONLY when matching uniquely 1 "<Crop> <OrphanName>" entity with zero trailing modifiers.
    prefixed_var_entries: list[tuple[str, str, str]] = []  # (suffix_ortho, parent_crop_key, var_key)
    orphan_noncode_items: list[tuple[str, str]] = []  # (name_ortho, var_key)
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        ek = str(e.get("entity_key") or "")
        if ek in orphan_remap:
            continue
        ten = str(e.get("ten") or "").strip()
        if _extract_single_variety_code(ten):
            continue
        clean_ten = _GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip()
        clean_ortho = _norm_ortho(clean_ten)
        if not clean_ortho or len(clean_ortho) < 4:
            continue
        p_crop = _infer_prefix_crop(ten)
        if p_crop:
            p_ten_ortho = _norm_ortho(str(ent_by_key[p_crop].get("ten") or ""))
            if clean_ortho.startswith(f"{p_ten_ortho} "):
                suffix = clean_ortho[len(p_ten_ortho) + 1 :].strip()
                if suffix and len(suffix) >= 4:
                    prefixed_var_entries.append((suffix, p_crop, ek))
        else:
            orphan_noncode_items.append((clean_ortho, ek))

    suffix_to_targets: dict[str, list[tuple[str, str]]] = {}
    for suf, p_crop, vk in prefixed_var_entries:
        suffix_to_targets.setdefault(suf, []).append((p_crop, vk))

    for oname, orphan_key in orphan_noncode_items:
        if orphan_key in orphan_remap:
            continue
        cands = [(pc, vk) for pc, vk in suffix_to_targets.get(oname, []) if vk != orphan_key and vk not in orphan_remap]
        if len(cands) != 1:
            continue
        target_crop, target_key = cands[0]
        ep_orphan = explicit_parents.get(orphan_key, set())
        if ep_orphan and target_crop not in ep_orphan:
            continue
        if len(ep_orphan) > 1:
            continue
        if not _is_blocked_pair(ent_by_key[orphan_key], ent_by_key[target_key]):
            orphan_remap[orphan_key] = target_key

    if not orphan_remap:
        return merged_entities, 0

    for orphan_key, target_key in orphan_remap.items():
        orphan = ent_by_key.get(orphan_key)
        target = ent_by_key.get(target_key)
        if not orphan or not target:
            continue
        target_aliases = list(target.get("aliases") or [])
        seen = {norm_vi_key(str(target.get("ten") or ""))} | {norm_vi_key(a) for a in target_aliases}
        if target_key in strip_giong_prefix_targets:
            orig_ten = str(target.get("ten") or "").strip()
            stripped = _GENERIC_PREFIX_RE["GiongCay"].sub("", orig_ten).strip()
            if stripped and stripped != orig_ten:
                canonical_new = stripped[0].upper() + stripped[1:]
                if norm_vi_key(orig_ten) not in {norm_vi_key(a) for a in target_aliases}:
                    target_aliases.append(orig_ten)
                seen.add(norm_vi_key(canonical_new))
                target["ten"] = canonical_new
        for cand in [orphan.get("ten"), *list(orphan.get("aliases") or []), *list(orphan.get("cach_goi") or [])]:
            s = str(cand or "").strip()
            nk = norm_vi_key(s)
            if s and nk and nk not in seen:
                seen.add(nk)
                target_aliases.append(s)
        target["aliases"] = target_aliases
        target["cach_goi"] = list(target_aliases)

    # Fold orphan_remap into key_remap transitively
    for old_k, mapped_k in list(key_remap.items()):
        if mapped_k in orphan_remap:
            key_remap[old_k] = orphan_remap[mapped_k]
    for ok, tk in orphan_remap.items():
        key_remap[ok] = tk

    kept = [e for e in merged_entities if str(e.get("entity_key") or "") not in orphan_remap]
    return kept, len(orphan_remap)


def _resolve_cross_label_collisions(
    entities: list[dict[str, Any]],
    key_remap: dict[str, str],
    relationships: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Resolve EXACT same accented Vietnamese name colliding across conflicting labels.

    CRITICAL: Uses accent-preserving `_norm_ortho(ten)` (NEVER `_norm_ascii`) so Vietnamese
    homographs with different tones/diacritics stay strictly separate:
      - 'dầu dừa' != 'đậu đũa'
      - 'cam' != 'cám'
      - 'Lan' != 'Lân'
      - 'Cà' != 'Ca'
      - 'mận' != 'Mặn'
      - 'củ' != 'Cu'
    """
    ent_lbl_by_key: dict[str, str] = {
        str(e.get("entity_key") or ""): str(e.get("sub_label") or e.get("label") or "")
        for e in entities
        if e.get("entity_key")
    }
    subgroup_with_var_children: set[str] = set()
    for rel in relationships or []:
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = key_remap.get(str(rel.get("src_key") or ""), str(rel.get("src_key") or ""))
        dk = key_remap.get(str(rel.get("dst_key") or ""), str(rel.get("dst_key") or ""))
        if ent_lbl_by_key.get(sk) == "PhanNhomGiong" and ent_lbl_by_key.get(dk) == "GiongCay":
            subgroup_with_var_children.add(sk)

    by_norm: dict[str, list[dict[str, Any]]] = {}
    for e in entities:
        ten = str(e.get("ten") or "").strip()
        na = _norm_ortho(ten)
        if na:
            by_norm.setdefault(na, []).append(e)

    drop_keys: dict[str, str] = {}
    for group in by_norm.values():
        if len(group) < 2:
            continue
        lbls = {str(e.get("sub_label") or e.get("label") or "") for e in group}
        if len(lbls) < 2:
            continue
        by_lbl: dict[str, dict[str, Any]] = {}
        for e in group:
            lbl_e = str(e.get("sub_label") or e.get("label") or "")
            by_lbl.setdefault(lbl_e, e)

        def _merge_into(winner: dict[str, Any], loser: dict[str, Any]) -> None:
            wk = str(winner.get("entity_key") or "")
            lk = str(loser.get("entity_key") or "")
            if not wk or not lk or wk == lk or lk in drop_keys:
                return
            w_aliases = list(winner.get("aliases") or [])
            seen_a = {norm_vi_key(str(winner.get("ten") or ""))} | {norm_vi_key(a) for a in w_aliases}
            for cand in [loser.get("ten"), *list(loser.get("aliases") or []), *list(loser.get("cach_goi") or [])]:
                s = str(cand or "").strip()
                nk = norm_vi_key(s)
                if s and nk and nk not in seen_a:
                    seen_a.add(nk)
                    w_aliases.append(s)
            winner["aliases"] = w_aliases
            winner["cach_goi"] = list(w_aliases)
            drop_keys[lk] = wk

        # 1. CayTrong beats GiongCay / SanPhamVatTu / Vietnamese (diacritic) PhanLoaiSinhHoc
        if "CayTrong" in by_lbl:
            crop_w = by_lbl["CayTrong"]
            for other_lbl in ("GiongCay", "SanPhamVatTu"):
                if other_lbl in by_lbl:
                    _merge_into(crop_w, by_lbl[other_lbl])
            if "PhanLoaiSinhHoc" in by_lbl:
                tax_e = by_lbl["PhanLoaiSinhHoc"]
                if any(ord(ch) > 127 for ch in str(tax_e.get("ten") or "")):
                    _merge_into(crop_w, tax_e)

        # 2. GiongCay beats SanPhamVatTu (exact same cultivar name)
        if "GiongCay" in by_lbl and "SanPhamVatTu" in by_lbl and str(by_lbl["GiongCay"].get("entity_key") or "") not in drop_keys:
            _merge_into(by_lbl["GiongCay"], by_lbl["SanPhamVatTu"])

        # 2b. DieuKienMoiTruong beats SanPhamVatTu (e.g. "đất", "nước", "cát", "bùn")
        if "DieuKienMoiTruong" in by_lbl and "SanPhamVatTu" in by_lbl:
            env_e = by_lbl["DieuKienMoiTruong"]
            prod_e = by_lbl["SanPhamVatTu"]
            if str(env_e.get("entity_key") or "") not in drop_keys and str(prod_e.get("entity_key") or "") not in drop_keys:
                _merge_into(env_e, prod_e)

        # 2c. NhomCay beats SanPhamVatTu (e.g. "Cây họ đậu", "Cây phân xanh", "cây ngắn ngày")
        if "NhomCay" in by_lbl and "SanPhamVatTu" in by_lbl:
            grp_e = by_lbl["NhomCay"]
            prod_e = by_lbl["SanPhamVatTu"]
            if str(grp_e.get("entity_key") or "") not in drop_keys and str(prod_e.get("entity_key") or "") not in drop_keys:
                _merge_into(grp_e, prod_e)

        # 3. HoatChatDuongChat vs SanPhamVatTu (exact same name -> route by chemical category / formulation suffix)
        if "HoatChatDuongChat" in by_lbl and "SanPhamVatTu" in by_lbl:
            act_e = by_lbl["HoatChatDuongChat"]
            prod_e = by_lbl["SanPhamVatTu"]
            if str(act_e.get("entity_key") or "") not in drop_keys and str(prod_e.get("entity_key") or "") not in drop_keys:
                nm = str(act_e.get("ten") or "")
                cat = _chemical_category(nm, "HoatChatDuongChat")
                if cat == "fertilizer" or _FORMULATION_SUFFIX_RE.search(nm):
                    _merge_into(prod_e, act_e)
                else:
                    _merge_into(act_e, prod_e)

        # 4. DiaDanh vs DieuKienMoiTruong for climate/terrain zones (keep DieuKienMoiTruong)
        if "DieuKienMoiTruong" in by_lbl and "DiaDanh" in by_lbl:
            env_e = by_lbl["DieuKienMoiTruong"]
            loc_e = by_lbl["DiaDanh"]
            nm_low = _norm_ortho(str(env_e.get("ten") or ""))
            if (
                any(k in nm_low for k in ("nhiệt đới", "ôn đới", "cận nhiệt", "khí hậu", "miền núi", "trung du"))
                and str(env_e.get("entity_key") or "") not in drop_keys
                and str(loc_e.get("entity_key") or "") not in drop_keys
            ):
                _merge_into(env_e, loc_e)

        # 5. NhomCay beats generic CayTrong ("Rau", "Cây rau")
        if "NhomCay" in by_lbl and "CayTrong" in by_lbl:
            grp_e = by_lbl["NhomCay"]
            crop_e = by_lbl["CayTrong"]
            if (
                _norm_ortho(str(crop_e.get("ten") or "")) in {"rau", "cây rau"}
                and str(grp_e.get("entity_key") or "") not in drop_keys
                and str(crop_e.get("entity_key") or "") not in drop_keys
            ):
                _merge_into(grp_e, crop_e)

        # 6. GiongCay vs PhanNhomGiong exact-name collision: keep PhanNhomGiong if it groups child GiongCay, else keep GiongCay
        if "GiongCay" in by_lbl and "PhanNhomGiong" in by_lbl:
            var_e = by_lbl["GiongCay"]
            sub_e = by_lbl["PhanNhomGiong"]
            vk = str(var_e.get("entity_key") or "")
            sk = str(sub_e.get("entity_key") or "")
            if vk not in drop_keys and sk not in drop_keys and not _is_blocked_pair(var_e, sub_e):
                if sk in subgroup_with_var_children:
                    _merge_into(sub_e, var_e)
                else:
                    _merge_into(var_e, sub_e)

    if not drop_keys:
        return entities, 0

    for old_k, mapped_k in list(key_remap.items()):
        cur = mapped_k
        visited: set[str] = set()
        while cur in drop_keys and cur not in visited:
            visited.add(cur)
            cur = drop_keys[cur]
        key_remap[old_k] = cur
    for lk, wk in drop_keys.items():
        cur = wk
        visited = set()
        while cur in drop_keys and cur not in visited:
            visited.add(cur)
            cur = drop_keys[cur]
        key_remap[lk] = cur

    kept = [e for e in entities if str(e.get("entity_key") or "") not in drop_keys]
    return kept, len(drop_keys)


def _compute_reliability_metrics(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute KG reliability metrics beyond SHACL: CTCR, PCR, and remaining duplicate clusters."""
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    var_parents: dict[str, set[str]] = {}
    for rel in relationships:
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        if ent_by_key.get(sk, {}).get("sub_label") == "CayTrong" and ent_by_key.get(dk, {}).get("sub_label") == "GiongCay":
            var_parents.setdefault(dk, set()).add(sk)
    var_nodes = [e for e in entities if e.get("sub_label") == "GiongCay"]
    contaminated = sum(1 for v in var_nodes if len(var_parents.get(str(v.get("entity_key") or ""), set())) > 1)
    ctcr = round(contaminated / len(var_nodes), 6) if var_nodes else 0.0

    pcr_facts = (
        round(
            sum(1 for o in observations if (o.get("unit_id") or o.get("evidence"))) / len(observations),
            6,
        )
        if observations
        else 1.0
    )
    pcr_rels = (
        round(
            sum(1 for r in relationships if r.get("quote") and r.get("unit_id")) / len(relationships),
            6,
        )
        if relationships
        else 1.0
    )

    crop_pref: dict[str, int] = {}
    var_pref: dict[str, int] = {}
    var_code: dict[str, int] = {}
    for e in entities:
        lbl = str(e.get("sub_label") or e.get("label") or "")
        ten = str(e.get("ten") or "").strip()
        if lbl == "CayTrong":
            k = _norm_ascii(_GENERIC_PREFIX_RE["CayTrong"].sub("", ten).strip())
            if k:
                crop_pref[k] = crop_pref.get(k, 0) + 1
        elif lbl == "GiongCay":
            k = _norm_ascii(_GENERIC_PREFIX_RE["GiongCay"].sub("", ten).strip())
            if k:
                var_pref[k] = var_pref.get(k, 0) + 1
            cd = _extract_single_variety_code(ten)
            if cd:
                var_code[cd] = var_code.get(cd, 0) + 1

    return {
        "ctcr": ctcr,
        "contaminated_variety_count": contaminated,
        "pcr_facts": pcr_facts,
        "pcr_rels": pcr_rels,
        "duplicate_crop_prefix_clusters": sum(1 for v in crop_pref.values() if v > 1),
        "duplicate_variety_prefix_clusters": sum(1 for v in var_pref.values() if v > 1),
        "remaining_code_sharing_clusters": sum(1 for v in var_code.values() if v > 1),
    }


def _entity_merge_bucket_key(ent: dict[str, Any]) -> tuple[str, str]:
    """Fast exact hash bucket matching every branch of `can_merge_entities_v60` (eliminates O(N²) scans)."""
    label = str(ent.get("sub_label") or ent.get("label") or "").strip()
    name = str(ent.get("ten") or "").strip()
    if not label or not name:
        return (label, "")
    if label == "SauBenh":
        return (label, _pest_head_ortho(name))
    if label in {"HoatChatDuongChat", "SanPhamVatTu"}:
        return (label, f"{_chemical_category(name, label)}::{_chemical_canonical_key(name, label)}")
    if label == "TinhTrang":
        return (label, _norm_ortho(_canonical_trait_head(name)))
    prefix_re = _GENERIC_PREFIX_RE.get(label)
    if label == "PhanLoaiSinhHoc":
        raw = _TAXON_SUFFIX_RE.sub("", name).strip()
        syn = _TAXON_SYNONYM_MAP.get(_norm_ascii(_norm_ortho(raw)))
        return (label, _norm_ortho(syn) if syn else _norm_ortho(prefix_re.sub("", raw).strip() if prefix_re else raw))
    clean = prefix_re.sub("", name).strip() if prefix_re else name
    norm = _norm_ortho(clean)
    if label == "CayTrong":
        syn = _CROP_SYNONYM_MAP.get(_norm_ascii(norm))
        if syn:
            norm = _norm_ortho(syn)
    elif label == "NhomCay":
        syn = _NHOM_CAY_SYNONYM_MAP.get(_norm_ascii(norm))
        if syn:
            norm = _norm_ortho(syn)
    elif label == "PhanNhomGiong":
        norm = re.sub(r"^nhóm\s+", "", norm).strip()
    elif label == "GiaiDoanSinhTruong":
        norm = re.sub(r"^cây\s+", "", norm).strip()
    elif label == "DieuKienMoiTruong":
        norm = re.sub(r"^vùng\s+", "", norm).strip()
    elif label == "DiaDanh":
        norm = re.sub(r",\s*việt\s+nam$", "", norm).strip()
    elif label == "GiongCay":
        norm = _CODE_HYPHEN_RE.sub("", norm)
    return (label, norm)


def canonicalize_bundle_v60(
    entities: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, Any]:
    """Canonicalize entities across all labels, remap observations/relationships, and mark conflicts."""
    ent_copies = [copy.deepcopy(e) for e in entities]
    obs_copies = [copy.deepcopy(o) for o in observations]
    rel_copies = [copy.deepcopy(r) for r in relationships]

    non_plant_taxa: list[str] = []
    clusters: list[list[dict[str, Any]]] = []
    clusters_by_bucket: dict[tuple[str, str], list[list[dict[str, Any]]]] = {}
    for ent in ent_copies:
        sub_label = str(ent.get("sub_label") or ent.get("label") or "")
        if _is_non_plant_taxon(ent):
            ent["kingdom"] = ent.get("kingdom") or "non_plant"
            ent["is_plant"] = False
            if not ent.get("vai_tro"):
                ent["vai_tro"] = "phi_thuc_vat"
            ek = str(ent.get("entity_key") or "")
            if ek:
                non_plant_taxa.append(ek)
        elif sub_label == "PhanLoaiSinhHoc" and not ent.get("kingdom"):
            ent["kingdom"] = "Plantae"
            ent["is_plant"] = True

        bkey = _entity_merge_bucket_key(ent)
        bucket_clusters = clusters_by_bucket.setdefault(bkey, [])
        placed = False
        for cluster in bucket_clusters:
            if can_merge_entities_v60(cluster[0], ent):
                cluster.append(ent)
                placed = True
                break
        if not placed:
            new_cluster = [ent]
            clusters.append(new_cluster)
            bucket_clusters.append(new_cluster)

    merged_entities: list[dict[str, Any]] = []
    key_remap: dict[str, str] = {}
    for cluster in clusters:
        rep = copy.deepcopy(cluster[0])
        sub_label = str(rep.get("sub_label") or rep.get("label") or "")
        canonical_key = str(rep.get("entity_key") or "")
        canonical_ten = _canonical_entity_name(sub_label, cluster)
        rep["ten"] = canonical_ten
        raw_alias_pool: list[str] = []
        for m in cluster:
            mk = str(m.get("entity_key") or "")
            if mk and canonical_key:
                key_remap[mk] = canonical_key
            for attr_k in ("vai_tro", "kingdom", "rank", "bac", "bac_phan_loai", "loai_giong", "nam_cong_nhan", "ten_khoa_hoc", "plantdb_id"):
                if not rep.get(attr_k) and m.get(attr_k):
                    rep[attr_k] = m[attr_k]
            if isinstance(m.get("is_plant"), bool) and not isinstance(rep.get("is_plant"), bool):
                rep["is_plant"] = m["is_plant"]
            raw_alias_pool.extend(
                [m.get("ten")]
                + list(m.get("aliases") or [])
                + list(m.get("cach_goi") or [])
            )
        alias_pool = _clean_entity_aliases(sub_label, canonical_ten, raw_alias_pool)
        rep["aliases"] = alias_pool
        rep["cach_goi"] = list(alias_pool)
        merged_entities.append(rep)

    # Phase 2: Parent-scoped orphan cultivar code merge (CTCR = 0%)
    merged_entities, orphan_merged_count = _parent_scoped_orphan_code_merge(
        merged_entities,
        rel_copies,
        key_remap,
    )
    # Phase 3: Exact-name cross-label collision resolution (keeps F-78 bio/chem guard intact)
    merged_entities, cross_label_merged_count = _resolve_cross_label_collisions(
        merged_entities,
        key_remap,
        rel_copies,
    )
    # Phase 3b: Final alias hygiene pass + strip hijacked aliases matching another entity's canonical ten
    canon_tens_by_lbl: dict[str, set[str]] = {}
    for e in merged_entities:
        elbl = str(e.get("sub_label") or e.get("label") or "")
        tn = norm_vi_key(str(e.get("ten") or ""))
        if tn:
            canon_tens_by_lbl.setdefault(elbl, set()).add(tn)
    for e in merged_entities:
        elbl = str(e.get("sub_label") or e.get("label") or "")
        eten = str(e.get("ten") or "")
        cleaned_a = _clean_entity_aliases(elbl, eten, list(e.get("aliases") or []) + list(e.get("cach_goi") or []))
        other_tens = canon_tens_by_lbl.get(elbl, set())
        cleaned_a = [a for a in cleaned_a if norm_vi_key(a) not in other_tens or norm_vi_key(a) == norm_vi_key(eten)]
        e["aliases"] = cleaned_a
        e["cach_goi"] = list(cleaned_a)

    # Phase 4: Reclassify pure physiological symptoms mistakenly tagged as SauBenh -> TrieuChung
    for e in merged_entities:
        if str(e.get("sub_label") or e.get("label") or "") == "SauBenh":
            tn_o = _norm_ortho(str(e.get("ten") or ""))
            if tn_o in _PHYSIO_SYMPTOMS_AS_PEST:
                e["sub_label"] = "TrieuChung"
                e["label"] = "TrieuChung"

    canonical_name_by_key = {
        str(e.get("entity_key") or ""): str(e.get("ten") or "")
        for e in merged_entities
        if e.get("entity_key")
    }
    canonical_label_by_key = {
        str(e.get("entity_key") or ""): str(e.get("sub_label") or e.get("label") or "")
        for e in merged_entities
        if e.get("entity_key")
    }

    def _rk(k: Any) -> Any:
        if isinstance(k, str) and k in key_remap:
            return key_remap[k]
        return k

    for obs in obs_copies:
        for field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if obs.get(field):
                obs[field] = _rk(obs[field])
        tk = str(obs.get("trait_key") or "")
        if tk and tk in canonical_name_by_key and canonical_name_by_key[tk]:
            old_attr = str(obs.get("attribute_canonical") or obs.get("trait_name") or "").strip()
            new_attr = canonical_name_by_key[tk]
            if old_attr and new_attr and old_attr.lower() != new_attr.lower() and old_attr.lower().startswith(new_attr.lower()):
                mod = old_attr[len(new_attr):].strip()
                if mod and not obs.get("stage_name") and not obs.get("qualifier_context"):
                    obs["qualifier_context"] = mod
            obs["attribute_canonical"] = new_attr
            obs["trait_name"] = new_attr
        sk = str(obs.get("subject_key") or "")
        if sk and sk in canonical_name_by_key and canonical_name_by_key[sk]:
            obs["subject_name"] = canonical_name_by_key[sk]
        if sk and sk in canonical_label_by_key and canonical_label_by_key[sk]:
            obs["subject_label"] = canonical_label_by_key[sk]
        bk = str(obs.get("baseline_subject_key") or "")
        if bk and bk in canonical_name_by_key and canonical_name_by_key[bk]:
            obs["baseline_subject_name"] = canonical_name_by_key[bk]
        for list_field in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "concept_keys",
        ):
            if isinstance(obs.get(list_field), list):
                remapped = list(dict.fromkeys(_rk(x) for x in obs[list_field] if x))
                if list_field in ("product_keys", "active_ingredient_keys", "avoid_material_keys"):
                    remapped = [
                        x for x in remapped
                        if canonical_label_by_key.get(str(x), "") in {"SanPhamVatTu", "HoatChatDuongChat"}
                    ]
                obs[list_field] = remapped

    dedup_rels: list[dict[str, Any]] = []
    seen_rels: set[tuple[str, str, str]] = set()
    for rel in rel_copies:
        src = _rk(rel.get("src_key"))
        dst = _rk(rel.get("dst_key"))
        rtype = str(rel.get("rel_type") or "")
        if src and dst and src == dst:
            continue
        sig = (rtype, str(src or ""), str(dst or ""))
        if sig in seen_rels:
            continue
        seen_rels.add(sig)
        rel["src_key"] = src
        rel["dst_key"] = dst
        if src in canonical_label_by_key:
            rel["src_label"] = canonical_label_by_key[src]
        if dst in canonical_label_by_key:
            rel["dst_label"] = canonical_label_by_key[dst]
        dedup_rels.append(rel)

    # Mark non-plant taxa linked from SauBenh (e.g., Pyralidae, Gracillariidae) so they stay out of plant taxonomy
    ent_by_final_key = {str(e.get("entity_key") or ""): e for e in merged_entities if e.get("entity_key")}
    for rel in dedup_rels:
        if str(rel.get("rel_type") or "") != "THUOC_PHAN_LOAI":
            continue
        s_ent = ent_by_final_key.get(str(rel.get("src_key") or ""))
        d_ent = ent_by_final_key.get(str(rel.get("dst_key") or ""))
        if s_ent and d_ent and s_ent.get("sub_label") == "SauBenh" and d_ent.get("sub_label") == "PhanLoaiSinhHoc":
            d_ent["kingdom"] = "Animalia"
            d_ent["is_plant"] = False
            d_ent["vai_tro"] = "phi_thuc_vat"
            dk = str(d_ent.get("entity_key") or "")
            if dk and dk not in non_plant_taxa:
                non_plant_taxa.append(dk)

    conflict_count = mark_conflicts_v60(obs_copies)
    rel_metrics = _compute_reliability_metrics(merged_entities, obs_copies, dedup_rels)
    return {
        "entities": merged_entities,
        "observations": obs_copies,
        "relationships": dedup_rels,
        "key_remap": key_remap,
        "conflict_count": conflict_count,
        "non_plant_taxa": non_plant_taxa,
        "orphan_merged_count": orphan_merged_count,
        "cross_label_merged_count": cross_label_merged_count,
        **rel_metrics,
    }
