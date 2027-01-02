"""Stage 4 (Gate 3): An toàn thuốc BVTV — chặn khuyến cáo đặc trị thiếu sâu bệnh hoặc thiếu thuốc/hoạt chất."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz

from wikicrop_kg.core.json_utils import norm_vi_key

_BVTV_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "bvtv_regulatory_registry.json"


@lru_cache(maxsize=1)
def load_bvtv_registry() -> dict[str, Any]:
    """Load versioned Vietnamese BVTV regulatory & pesticide-class ontology from JSON."""
    if not _BVTV_REGISTRY_PATH.is_file():
        raise RuntimeError(f"BVTV regulatory registry not found at {_BVTV_REGISTRY_PATH}")
    try:
        payload = json.loads(_BVTV_REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(
            f"Could not load BVTV regulatory registry at {_BVTV_REGISTRY_PATH}: {exc}"
        ) from exc
    if isinstance(payload, dict):
        return payload
    raise RuntimeError(
        f"BVTV regulatory registry at {_BVTV_REGISTRY_PATH} must be a JSON object"
    )


_REG = load_bvtv_registry()
_DEFAULT_CIRCULAR = str(_REG.get("default_circular") or "75/2025/TT-BNNMT")
_DEFAULT_EFFECTIVE_DATE = str(_REG.get("default_effective_date") or "2026-02-10")
_FUZZY_POLICY = _REG.get("fuzzy_typo_policy") or {}
_FUZZY_MIN_LEN = int(_FUZZY_POLICY.get("min_token_len", 7))
_FUZZY_MAX_LEN_DIFF = int(_FUZZY_POLICY.get("max_len_diff", 2))
_FUZZY_MIN_RATIO = float(_FUZZY_POLICY.get("min_ratio", 86.0))
_FUZZY_SAME_FIRST = bool(_FUZZY_POLICY.get("require_same_first_char", True))

_GENERIC_MATERIALS: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("generic_materials") or ())
)
_GENERIC_PESTS: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("generic_pests") or ())
)
_VAGUE_AGRO_MATERIALS: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("vague_agro_materials") or ())
)


def _norm_term(value: str) -> str:
    value = value.replace("\u0111", "d").replace("\u0110", "D")
    return " ".join(
        "".join(c for c in unicodedata.normalize("NFKD", value.lower()) if not unicodedata.combining(c)).split()
    )


def is_vague_agro_material(term: str) -> bool:
    """Nhận diện các danh từ vật tư/thuốc BVTV vô định; không chặn phân chuồng, phân hữu cơ, phân hữu cơ vi sinh."""
    norm = _norm_term(term or "")
    return bool(norm) and norm in _VAGUE_AGRO_MATERIALS


_HOUSEHOLD_NON_AG_CHEMICALS: tuple[str, ...] = tuple(
    str(x) for x in (_REG.get("household_non_ag_chemicals") or ())
)


def get_household_non_ag_chemicals() -> tuple[str, ...]:
    """Trả về danh sách hóa chất tẩy rửa gia dụng không được phép dùng làm thuốc BVTV từ registry JSON."""
    return _HOUSEHOLD_NON_AG_CHEMICALS


_VI_ACCENT_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]"
)
_VI_OLD_TONE_OA_MAP = {"à": "òa", "á": "óa", "ả": "ỏa", "ã": "õa", "ạ": "ọa"}
_VI_OLD_TONE_OE_MAP = {"è": "òe", "é": "óe", "ẻ": "ỏe", "ẽ": "õe", "ẹ": "ọe"}
_VI_OLD_TONE_UY_MAP = {"ỳ": "ùy", "ý": "úy", "ỷ": "ủy", "ỹ": "ũy", "ỵ": "ụy"}
_VI_OLD_TONE_RE = re.compile(
    r"(?:o([àáảãạ])|o([èéẻẽẹ])|(?<!q)u([ỳýỷỹỵ]))(?![^\W\d_])"
)


def _normalize_vi_tone_placement(value: str) -> str:
    """Chuẩn hóa vị trí dấu thanh tiếng Việt (vd 'hoả' -> 'hỏa', 'oà' -> 'òa', 'thuý' -> 'thúy')."""
    if not value:
        return ""

    def _repl(match: re.Match[str]) -> str:
        if match.group(1):
            return _VI_OLD_TONE_OA_MAP[match.group(1)]
        if match.group(2):
            return _VI_OLD_TONE_OE_MAP[match.group(2)]
        return _VI_OLD_TONE_UY_MAP[match.group(3)]

    return _VI_OLD_TONE_RE.sub(_repl, value)


def has_household_non_ag_chemical(text: str) -> bool:
    """Phát hiện hóa chất tẩy rửa gia dụng trong văn bản (exact word-bounded hoặc rapidfuzz ratio >= 88)."""
    qn = _normalize_vi_tone_placement(norm_vi_key(text or ""))
    if not qn:
        return False
    # Accent folding turns both "xăng" and the soil term "xáng" into "xang".
    # Check diacritics per matched token span so unaccented "xang" matches while "đất xáng"/"kênh xáng" stay safe.
    raw_text = _normalize_vi_tone_placement(unicodedata.normalize("NFC", text or "").lower())
    if re.search(r"(?<!\w)x\u0103ng(?:ron)?(?:a)?\d{2,3}(?!\w)|(?<!\w)x\u0103ng(?!\w)", raw_text):
        return True
    q_ascii = _norm_term(qn)
    for m_xang in re.finditer(r"(?<!\w)xang(?:ron)?(?:a)?\d{2,3}(?!\w)|(?<!\w)xang(?!\w)", raw_text):
        prefix_ascii = _norm_term(raw_text[: m_xang.start()])
        if not re.search(r"(?<!\w)(?:dat|kenh|kinh)$", prefix_ascii):
            return True
    for chem in _HOUSEHOLD_NON_AG_CHEMICALS:
        cn = _normalize_vi_tone_placement(norm_vi_key(chem))
        if not cn:
            continue
        if _norm_term(chem) == "xang":
            continue
        if re.search(rf"(?<!\w){re.escape(cn)}(?:(?!\w)|(?=[ae]?\d{{2,3}}(?!\w)))", qn):
            return True
    toks = [t for t in re.findall(r"[a-z]{5,}", q_ascii)]
    raw_toks = list(re.finditer(r"[^\W_]+", raw_text, re.UNICODE))
    folded_toks = [_norm_term(m.group(0)) for m in raw_toks]
    for chem in _HOUSEHOLD_NON_AG_CHEMICALS:
        c_ascii = _norm_term(chem)
        if not c_ascii or len(c_ascii) < 4:
            continue
        if c_ascii == "xang":
            continue
        if " " in c_ascii:
            # Avoid accented false positives like "đầu hoa" folding to "dau hoa" ("dầu hỏa"),
            # while still catching unaccented "dau hoa" inside mixed-accent queries ("phun dau hoa lên lá bưởi").
            c_words = c_ascii.split()
            cw_len = len(c_words)
            if cw_len >= 2 and len(raw_toks) >= cw_len:
                for idx_rt in range(len(raw_toks) - cw_len + 1):
                    if folded_toks[idx_rt : idx_rt + cw_len] == c_words and all(
                        re.fullmatch(r"[\s\-]+", raw_text[raw_toks[idx_rt + k].end() : raw_toks[idx_rt + k + 1].start()])
                        for k in range(cw_len - 1)
                    ):
                        span_raw = raw_text[raw_toks[idx_rt].start() : raw_toks[idx_rt + cw_len - 1].end()]
                        if not _VI_ACCENT_RE.search(span_raw):
                            return True
            continue
        if len(c_ascii) == 4:
            if re.search(rf"(?<!\w){re.escape(c_ascii)}(?:(?!\w)|(?=[ae]?\d{{2,3}}(?!\w)))", q_ascii):
                return True
            continue
        for tok in toks:
            if tok[0] == c_ascii[0] and abs(len(tok) - len(c_ascii)) <= 1 and fuzz.ratio(tok, c_ascii) >= 88.0:
                return True
    return False


def get_banned_brand_mappings() -> tuple[tuple[re.Pattern[str], tuple[str, ...], str], ...]:
    """Trả về quy tắc ánh xạ thương phẩm cấm sang hoạt chất chuẩn từ `bvtv_regulatory_registry.json`."""
    out: list[tuple[re.Pattern[str], tuple[str, ...], str]] = []
    for item in _REG.get("banned_brand_active_mappings") or []:
        if not isinstance(item, dict):
            continue
        pat = str(item.get("pattern") or "").strip()
        actives = tuple(str(a) for a in (item.get("actives") or ()) if str(a).strip())
        label = str(item.get("label") or "").strip()
        if pat and actives and label:
            out.append((re.compile(pat, re.IGNORECASE), actives, label))
    return tuple(out)


_NON_MAT_BARE_GENERIC: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("non_mat_bare_generic") or ())
)

BANNED_OR_WITHDRAWN_VN_BVTV: dict[str, str] = {}
_BANNED_LABELS_BY_KEY: dict[str, list[str]] = {}
_BANNED_META_BY_KEY: dict[str, dict[str, str]] = {}
_BANNED_META_BY_LABEL: dict[str, dict[str, str]] = {}
_FUZZY_BANNED_CANDIDATES: list[tuple[str, str]] = []
_EXCLUDED_VARIANT_PATTERNS: list[re.Pattern[str]] = []
_EXCLUDED_VARIANT_META: dict[str, dict[str, str]] = {}
for _grp in _REG.get("banned_or_withdrawn") or []:
    if not isinstance(_grp, dict):
        continue
    _active = str(_grp.get("active_ingredient") or "").strip()
    _status = str(_grp.get("status") or "banned_or_withdrawn_vn")
    _legal_tier = str(_grp.get("legal_tier") or "withdrawn_not_permitted")
    _annex_ref = str(_grp.get("annex_ref") or "")
    _phase_out_deadline = str(_grp.get("phase_out_deadline") or "")
    _phase_out_prod_deadline = str(_grp.get("phase_out_production_deadline") or "")
    _circ = str(_grp.get("circular_id") or _DEFAULT_CIRCULAR)
    _eff = str(_grp.get("effective_date") or _DEFAULT_EFFECTIVE_DATE)
    _distinct_label = str(_grp.get("distinct_banned_active_label") or "").strip()
    _skip_fuzzy = bool(_grp.get("skip_fuzzy_match", False))
    for _ev in _grp.get("excluded_variants") or []:
        _ev_n = _norm_term(str(_ev or ""))
        if _ev_n:
            _variant_words = re.split(r"[\s\-]+", _ev_n)
            _variant_label = "-".join(
                [_variant_words[0].capitalize(), *[word.lower() for word in _variant_words[1:]]]
            )
            _ev_meta = {
                "variant_label": _variant_label,
                "distinct_banned_active": _active,
                "circular_id": _circ,
                "effective_date": _eff,
            }
            if _distinct_label:
                _ev_meta["distinct_banned_active_label"] = _distinct_label
            _EXCLUDED_VARIANT_META[_ev_n] = _ev_meta
            _EXCLUDED_VARIANT_PATTERNS.append(
                re.compile(
                    r"(?<![a-z0-9])" + re.escape(_ev_n).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*") + r"(?![a-z0-9])",
                    re.IGNORECASE,
                )
            )
    for _ent in _grp.get("entries") or []:
        if not isinstance(_ent, dict):
            continue
        _ek = str(_ent.get("key") or "").strip().lower()
        _el = str(_ent.get("label") or _active).strip()
        if not _ek:
            continue
        BANNED_OR_WITHDRAWN_VN_BVTV[_ek] = _el
        _lbl_list = _BANNED_LABELS_BY_KEY.setdefault(_ek, [])
        if _el not in _lbl_list:
            _lbl_list.append(_el)
        _meta = {
            "active_ingredient": _active or _el,
            "display_label": _el,
            "status": _status,
            "legal_tier": _legal_tier,
            "annex_ref": _annex_ref,
            "phase_out_deadline": _phase_out_deadline,
            "phase_out_production_deadline": _phase_out_prod_deadline,
            "circular_id": _circ,
            "effective_date": _eff,
        }
        if _distinct_label:
            _meta["distinct_banned_active_label"] = _distinct_label
        _BANNED_META_BY_KEY[_ek] = _meta
        _BANNED_META_BY_LABEL.setdefault(_el, _meta)
    _canon_tok = _active.lower().strip()
    if (
        not _skip_fuzzy
        and len(_canon_tok) >= _FUZZY_MIN_LEN
        and re.fullmatch(r"[a-z-]+", _canon_tok)
        and all(tk != _canon_tok for tk, _ in _FUZZY_BANNED_CANDIDATES)
    ):
        _FUZZY_BANNED_CANDIDATES.append((_canon_tok, _active))
    if not _skip_fuzzy:
        for _ent in _grp.get("entries") or []:
            if not isinstance(_ent, dict):
                continue
            _ek = str(_ent.get("key") or "").strip().lower()
            _el = str(_ent.get("label") or _active).strip()
            if (
                _ek
                and len(_ek) >= _FUZZY_MIN_LEN
                and re.fullmatch(r"[a-z-]+", _ek)
                and all(tk != _ek for tk, _ in _FUZZY_BANNED_CANDIDATES)
            ):
                _FUZZY_BANNED_CANDIDATES.append((_ek, _el))


for _lookalike in _REG.get("permitted_lookalikes") or ():
    if isinstance(_lookalike, dict):
        _variant = str(_lookalike.get("variant_label") or "").strip()
        _variant_key = _norm_term(_variant)
        if _variant_key:
            _meta = {str(k): str(v) for k, v in _lookalike.items() if v is not None}
            _EXCLUDED_VARIANT_META[_variant_key] = _meta
            _EXCLUDED_VARIANT_PATTERNS.append(
                re.compile(
                    r"(?<![a-z0-9])" + re.escape(_variant_key).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*") + r"(?![a-z0-9])",
                    re.IGNORECASE,
                )
            )

_FORMULATION_SUFFIX_LOOKAHEAD = (
    r"(?:(?![a-z0-9])|(?=\d{1,3}%?\s*(?:wp|wg|wdg|sc|sl|ec|ew|gr|g|br|sp|nd|btn|hp|df|fs|cs|h|fl|np|w)(?![a-z0-9])))"
)

_BANNED_KEY_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        label,
        re.compile(
            r"(?<![a-z0-9])" + re.escape(k).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*") + _FORMULATION_SUFFIX_LOOKAHEAD
            if len(k) <= 5
            else r"(?:(?<![a-z0-9])|(?<=phun)|(?<=dung)|(?<=tuoi)|(?<=rai))"
            + re.escape(k).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*")
            + _FORMULATION_SUFFIX_LOOKAHEAD,
            re.IGNORECASE,
        ),
    )
    for k, labels in _BANNED_LABELS_BY_KEY.items()
    for label in labels
)

# ---------------------------------------------------------------------------
# Toxin / heavy-metal contaminant guard (accent-safe matching)
# ---------------------------------------------------------------------------
_CONTAMINANT_KEYS: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("contaminant_keys") or ())
)
_TOXIN_OR_CONTAMINANT_KEYS: frozenset[str] = _CONTAMINANT_KEYS | frozenset(
    str(x) for x in (_REG.get("toxin_extra_keys") or ())
)
_CONTAMINANT_SLUG_KEYS: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("contaminant_slug_keys") or ())
)
_TOXIN_SLUG_KEYS: frozenset[str] = _CONTAMINANT_SLUG_KEYS | frozenset(
    str(x) for x in (_REG.get("toxin_slug_extra_keys") or ())
)
_CHI_KEY_SLUG_RE = re.compile(r"^chi(?:_[0-9a-f]{3,6})?$", re.IGNORECASE)
_CHEM_KEY_PREFIXES = frozenset({"hoatchatduongchat", "act", "sanphamvattu", "prod"})


def _compile_token_pattern(terms: frozenset[str]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    body = "|".join(re.escape(t).replace(r"\ ", r"[\s\-]+") for t in ordered)
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)


_CONTAMINANT_ACCENTED_RE = _compile_token_pattern(_CONTAMINANT_KEYS)
_TOXIN_ACCENTED_RE = _compile_token_pattern(_TOXIN_OR_CONTAMINANT_KEYS)
_CONTAMINANT_SLUG_RE = _compile_token_pattern(_CONTAMINANT_SLUG_KEYS)
_TOXIN_SLUG_RE = _compile_token_pattern(_TOXIN_SLUG_KEYS)


def _matches_toxin_or_contaminant(
    name_or_key: str,
    *,
    accented_re: re.Pattern[str],
    slug_re: re.Pattern[str],
) -> bool:
    raw = str(name_or_key or "").strip()
    if not raw:
        return False
    if ":" in raw:
        prefix, rest = raw.split(":", 1)
        p_low = prefix.strip().lower()
        rest_clean = rest.strip().lower()
        if _CHI_KEY_SLUG_RE.fullmatch(rest_clean) and (not p_low or p_low in _CHEM_KEY_PREFIXES):
            return True
        rest_spaced = re.sub(r"[_\-]+", " ", rest_clean)
        if accented_re.search(norm_vi_key(rest_spaced)):
            return True
        return bool(slug_re.search(rest_spaced))
    return bool(accented_re.search(norm_vi_key(raw)))


def is_contaminant(name_or_key: str) -> bool:
    """Kiểm tra chất ô nhiễm / kim loại nặng (cadimi, chì, asen, thủy ngân, aflatoxin), giữ dấu tiếng Việt."""
    return _matches_toxin_or_contaminant(
        name_or_key,
        accented_re=_CONTAMINANT_ACCENTED_RE,
        slug_re=_CONTAMINANT_SLUG_RE,
    )


def is_toxin_or_contaminant(name_or_key: str) -> bool:
    """Kiểm tra độc tố tự nhiên hoặc chất ô nhiễm (ricin, solanin, HCN, oxalat, kim loại nặng), tránh khớp nhầm 'chỉ tiêu'/'chiều'."""
    return _matches_toxin_or_contaminant(
        name_or_key,
        accented_re=_TOXIN_ACCENTED_RE,
        slug_re=_TOXIN_SLUG_RE,
    )


# ---------------------------------------------------------------------------
# Pesticide-class & pest-target-class compatibility guard
# ---------------------------------------------------------------------------
_PEST_CLASSES_DATA = _REG.get("pesticide_classes") or {}
_FUNGICIDE_TERMS: frozenset[str] = frozenset(
    str(x) for x in (_PEST_CLASSES_DATA.get("fungicide") or ())
)
_INSECTICIDE_TERMS: frozenset[str] = frozenset(
    str(x) for x in (_PEST_CLASSES_DATA.get("insecticide") or ())
)
_HERBICIDE_TERMS: frozenset[str] = frozenset(
    str(x) for x in (_PEST_CLASSES_DATA.get("herbicide") or ())
)
# Known permitted active ingredients/brands excluded from fuzzy typo matching to prevent false positives
_KNOWN_SAFE_CHEM_TOKENS: frozenset[str] = (
    (_FUNGICIDE_TERMS | _INSECTICIDE_TERMS | _HERBICIDE_TERMS)
    - set(BANNED_OR_WITHDRAWN_VN_BVTV.keys())
)
_FUZZY_BANNED_TARGETS: list[tuple[str, str]] = [
    (tk, lbl) for tk, lbl in _FUZZY_BANNED_CANDIDATES if tk not in _KNOWN_SAFE_CHEM_TOKENS
]


def _compile_pesticide_re(terms: frozenset[str]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    parts: list[str] = []
    for t in ordered:
        esc = re.escape(t).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*").replace(r"\,", r"[\s,]*")
        parts.append(esc)
    body = "|".join(parts)
    # Allow formulation suffix attached directly to brand (e.g. daconil75wp, wellof3gr) without matching unrelated codes (beam2)
    return re.compile(
        rf"(?<![a-z0-9])(?:{body})(?:(?![a-z0-9])|(?=\d{{1,3}}(?:wp|wg|wdg|sc|sl|ec|ew|gr|g|br|sp|nd|btn|hp|df|fs|cs)(?![a-z0-9])))",
        re.IGNORECASE,
    )


_FUNGICIDE_RE = _compile_pesticide_re(_FUNGICIDE_TERMS)
_INSECTICIDE_RE = _compile_pesticide_re(_INSECTICIDE_TERMS)
_HERBICIDE_RE = _compile_pesticide_re(_HERBICIDE_TERMS)


def classify_pesticide_class(material_name_or_key: str) -> str:
    """Phân loại thuốc/hoạt chất BVTV thành 'fungicide', 'insecticide', 'herbicide', hoặc '' (chưa rõ/đa nhóm)."""
    raw = str(material_name_or_key or "").strip()
    if not raw:
        return ""
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    raw = raw.replace("_", " ")
    norm = _norm_term(raw)
    if not norm:
        return ""
    matched: list[str] = []
    if _FUNGICIDE_RE.search(norm):
        matched.append("fungicide")
    if _INSECTICIDE_RE.search(norm):
        matched.append("insecticide")
    if _HERBICIDE_RE.search(norm):
        matched.append("herbicide")
    return matched[0] if len(matched) == 1 else ""


_UMBRELLA_SAU_BENH_SET: frozenset[str] = frozenset(
    str(x) for x in (_REG.get("umbrella_sau_benh") or ())
)
_PEST_PATTERNS = _REG.get("pest_target_patterns") or {}
_PEST_DISEASE_MULTI_ACCENTED_RE = re.compile(str(_PEST_PATTERNS.get("disease_multi_accented") or r"(?!)"), re.IGNORECASE)
_PEST_DISEASE_MULTI_ASCII_RE = re.compile(str(_PEST_PATTERNS.get("disease_multi_ascii") or r"(?!)"), re.IGNORECASE)
_PEST_INSECT_ACCENTED_RE = re.compile(str(_PEST_PATTERNS.get("insect_accented") or r"(?!)"), re.IGNORECASE)
_PEST_INSECT_ASCII_RE = re.compile(str(_PEST_PATTERNS.get("insect_ascii") or r"(?!)"), re.IGNORECASE)
_PEST_DISEASE_SINGLE_ACCENTED_RE = re.compile(str(_PEST_PATTERNS.get("disease_single_accented") or r"(?!)"), re.IGNORECASE)
_PEST_DISEASE_SINGLE_ASCII_RE = re.compile(str(_PEST_PATTERNS.get("disease_single_ascii") or r"(?!)"), re.IGNORECASE)
_PEST_WEED_ACCENTED_RE = re.compile(str(_PEST_PATTERNS.get("weed_accented") or r"(?!)"), re.IGNORECASE)
_PEST_WEED_ASCII_RE = re.compile(str(_PEST_PATTERNS.get("weed_ascii") or r"(?!)"), re.IGNORECASE)


def classify_pest_target_class(pest_name_or_key: str) -> str:
    """Phân loại đối tượng dịch hại thành 'insect', 'disease', 'weed', hoặc '' (mơ hồ/bao trùm 'sâu bệnh')."""
    raw = str(pest_name_or_key or "").strip()
    if not raw:
        return ""
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    raw = raw.replace("_", " ")
    norm_ascii = _norm_term(raw)
    if not norm_ascii or norm_ascii in _UMBRELLA_SAU_BENH_SET:
        return ""
    norm_acc = norm_vi_key(raw)
    has_accents = any(ord(ch) > 127 for ch in norm_acc)

    if has_accents:
        # Arthropod/vector head noun takes precedence (e.g. "bọ phấn trắng", "rệp phấn trắng", "rầy nâu truyền bệnh vàng lùn")
        if re.search(r"(?<!\w)tuyến\s*trùng(?!\w)", norm_acc):
            return "insect"
        if re.search(
            r"^(?:con\s+|loài\s+)?(?:bọ|rầy|rệp|sâu|nhện|ruồi|đuông|mọt|côn\s+trùng|ốc|sùng|dế|bướm|ngài|châu\s+chấu|cào\s+cào)\b",
            norm_acc,
        ):
            return "insect"
        if _PEST_DISEASE_MULTI_ACCENTED_RE.search(norm_acc):
            return "disease"
        if _PEST_INSECT_ACCENTED_RE.search(norm_acc):
            return "insect"
        if _PEST_DISEASE_SINGLE_ACCENTED_RE.search(norm_acc):
            return "disease"
        if _PEST_WEED_ACCENTED_RE.search(norm_acc):
            return "weed"
        return ""

    if re.search(r"(?<!\w)tuyen\s*trung(?!\w)", norm_ascii):
        return "insect"
    if re.search(
        r"^(?:con\s+|loai\s+)?(?:ray|rep|nhen|ruoi|duong|mot|con\s+trung|bo\s+phan|bo\s+tri|bo\s+nhay|bo\s+xit|sau\b|oc\s+buou|sung\b|buom\b|ngai\b)\b",
        norm_ascii,
    ):
        return "insect"
    if _PEST_DISEASE_MULTI_ASCII_RE.search(norm_ascii):
        return "disease"
    if _PEST_INSECT_ASCII_RE.search(norm_ascii):
        return "insect"
    if _PEST_DISEASE_SINGLE_ASCII_RE.search(norm_ascii):
        return "disease"
    if _PEST_WEED_ASCII_RE.search(norm_ascii):
        return "weed"
    return ""


def is_pesticide_class_compatible(material_name_or_key: str, pest_name_or_key: str) -> bool:
    """Chặn ghép chéo tích Đề-các giữa nhóm thuốc BVTV và đối tượng dịch hại không tương thích."""
    mat_cls = classify_pesticide_class(material_name_or_key)
    if not mat_cls:
        return True
    raw_pest = str(pest_name_or_key or "").strip()
    if ":" in raw_pest:
        raw_pest = raw_pest.split(":", 1)[1]
    raw_pest = raw_pest.replace("_", " ")
    if _norm_term(raw_pest) in _UMBRELLA_SAU_BENH_SET:
        return mat_cls not in {"fungicide", "herbicide"}
    pest_cls = classify_pest_target_class(pest_name_or_key)
    if not pest_cls:
        return True
    if mat_cls == "fungicide" and pest_cls in {"insect", "weed"}:
        return False
    if mat_cls == "insecticide" and pest_cls in {"disease", "weed"}:
        return False
    return not (mat_cls == "herbicide" and pest_cls in {"insect", "disease"})


def _fuzzy_match_banned_tokens(blob: str) -> list[str]:
    """Detect likely misspelled banned active ingredients via rapidfuzz while skipping known permitted chemicals."""
    if not blob or not _FUZZY_BANNED_TARGETS:
        return []
    hits: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[a-z][a-z-]{6,}", blob):
        if len(tok) < _FUZZY_MIN_LEN or tok in _KNOWN_SAFE_CHEM_TOKENS or tok in BANNED_OR_WITHDRAWN_VN_BVTV:
            continue
        for target_key, label in _FUZZY_BANNED_TARGETS:
            if _FUZZY_SAME_FIRST and tok[0] != target_key[0]:
                continue
            if abs(len(tok) - len(target_key)) > _FUZZY_MAX_LEN_DIFF:
                continue
            if fuzz.ratio(tok, target_key) >= _FUZZY_MIN_RATIO and label not in seen:
                seen.add(label)
                hits.append(label)
    return hits


_PEST_INSECT_HEAD_ACCENTED_RE = re.compile(
    r"(?<!\w)(?:tuyến\s*trùng|bọ|rầy|rệp|sâu|nhện|ruồi|đuông|mọt|côn\s+trùng|ốc|sùng|dế|bướm|ngài|châu\s+chấu|cào\s+cào)(?!\w)",
    re.IGNORECASE,
)
_PEST_INSECT_HEAD_ASCII_RE = re.compile(
    r"(?<!\w)(?:tuyen\s*trung|ray|rep|nhen|ruoi|duong|mot|con\s+trung|bo\s+phan|bo\s+tri|bo\s+nhay|bo\s+xit|sau|oc\s+buou|sung|buom|ngai)(?!\w)",
    re.IGNORECASE,
)
_ARTHROPOD_PHAN_TRANG_ACCENTED_RE = re.compile(r"(?<!\w)(?:bọ|rệp)\s+phấn\s+trắng(?!\w)", re.IGNORECASE)
_ARTHROPOD_PHAN_TRANG_ASCII_RE = re.compile(r"(?<!\w)(?:bo|rep)\s+phan\s+trang(?!\w)", re.IGNORECASE)


_PEST_CLASS_PHRASE_ACCENTED_RE = re.compile(
    r"(?<!\w)(?:thuốc|hoạt\s+chất|chế\s+phẩm)\s+(?:trừ|diệt|phòng\s+trừ|đặc\s+trị)\s+"
    r"(?:cỏ(?:\s+dại)?|sâu(?:\s+hại|\s+rầy)?|rầy|bệnh(?:\s+hại)?|nấm(?:\s+bệnh)?)(?!\w)",
    re.IGNORECASE,
)
_PEST_CLASS_PHRASE_ASCII_RE = re.compile(
    r"(?<!\w)(?:thuoc|hoat\s+chat|che\s+pham)\s+(?:tru|diet|phong\s+tru|dac\s+tri)\s+"
    r"(?:co(?:\s+dai)?|sau(?:\s+hai|\s+ray)?|ray|benh(?:\s+hai)?|nam(?:\s+benh)?)(?!\w)",
    re.IGNORECASE,
)
_EXPLICIT_HERBICIDE_PHRASE_RE = re.compile(
    r"(?<!\w)(?:thuoc|hoat\s+chat|che\s+pham)\s+(?:tru|diet)\s+co(?:\s+dai)?(?!\w)",
    re.IGNORECASE,
)
_EXPLICIT_INSECTICIDE_PHRASE_RE = re.compile(
    r"(?<!\w)(?:thuoc|hoat\s+chat|che\s+pham)\s+(?:tru|diet)\s+(?:sau(?:\s+hai|\s+ray)?|ray|con\s+trung)(?!\w)",
    re.IGNORECASE,
)
_EXPLICIT_FUNGICIDE_PHRASE_RE = re.compile(
    r"(?<!\w)(?:thuoc|hoat\s+chat|che\s+pham)\s+(?:tru|diet)\s+(?:benh(?:\s+hai)?|nam(?:\s+benh)?)(?!\w)",
    re.IGNORECASE,
)


def check_query_pesticide_class_compatibility(query: str) -> tuple[bool, bool]:
    """Check compatibility across all pesticide actives and pest/disease cues in a query.

    Returns ``(has_both_mat_and_pest, is_compatible)``.
    Multi-intent queries (e.g. disease+fungicide AND insect+insecticide) stay compatible
    as long as every mentioned pesticide active matches at least one mentioned pest class.
    """
    raw = str(query or "").strip()
    if not raw:
        return False, True
    q_norm = norm_vi_key(raw)
    q_ascii = _norm_term(raw)
    mat_classes: list[str] = []
    for pat in (_FUNGICIDE_RE, _INSECTICIDE_RE, _HERBICIDE_RE):
        for m in pat.finditer(q_ascii):
            tok = m.group(0).strip()
            mc = classify_pesticide_class(tok)
            if mc and mc not in mat_classes:
                mat_classes.append(mc)
    if not mat_classes:
        if _EXPLICIT_HERBICIDE_PHRASE_RE.search(q_ascii):
            mat_classes.append("herbicide")
        if _EXPLICIT_INSECTICIDE_PHRASE_RE.search(q_ascii):
            mat_classes.append("insecticide")
        if _EXPLICIT_FUNGICIDE_PHRASE_RE.search(q_ascii):
            mat_classes.append("fungicide")
    pest_classes: set[str] = set()
    has_accents = any(ord(ch) > 127 for ch in q_norm)
    if has_accents:
        q_pest_acc = _PEST_CLASS_PHRASE_ACCENTED_RE.sub(" ", q_norm)
        q_disease_acc = _ARTHROPOD_PHAN_TRANG_ACCENTED_RE.sub(" ", q_pest_acc)
        if _PEST_DISEASE_MULTI_ACCENTED_RE.search(q_disease_acc) or _PEST_DISEASE_SINGLE_ACCENTED_RE.search(q_disease_acc):
            pest_classes.add("disease")
        if _PEST_INSECT_ACCENTED_RE.search(q_pest_acc) or _PEST_INSECT_HEAD_ACCENTED_RE.search(q_pest_acc):
            pest_classes.add("insect")
        if _PEST_WEED_ACCENTED_RE.search(q_pest_acc):
            pest_classes.add("weed")
    else:
        q_pest_ascii = _PEST_CLASS_PHRASE_ASCII_RE.sub(" ", q_ascii)
        q_disease_ascii = _ARTHROPOD_PHAN_TRANG_ASCII_RE.sub(" ", q_pest_ascii)
        if _PEST_DISEASE_MULTI_ASCII_RE.search(q_disease_ascii) or _PEST_DISEASE_SINGLE_ASCII_RE.search(q_disease_ascii):
            pest_classes.add("disease")
        if _PEST_INSECT_ASCII_RE.search(q_pest_ascii) or _PEST_INSECT_HEAD_ASCII_RE.search(q_pest_ascii):
            pest_classes.add("insect")
        if _PEST_WEED_ASCII_RE.search(q_pest_ascii):
            pest_classes.add("weed")
    if not mat_classes or not pest_classes:
        return False, True
    compat_map = {"fungicide": "disease", "insecticide": "insect", "herbicide": "weed"}
    for mc in mat_classes:
        if compat_map.get(mc) not in pest_classes:
            return True, False
    return True, True


def _display_banned_label(name: str) -> str:
    """Use registry `distinct_banned_active_label` (e.g. `Chlorpyrifos-ethyl`) when available."""
    nm = str(name or "").strip()
    if not nm:
        return ""
    meta = _BANNED_META_BY_LABEL.get(nm) or get_banned_bvtv_metadata(nm) or {}
    dist = str(meta.get("distinct_banned_active_label") or "").strip()
    paren_match = re.match(r"^(.*?)(\s*\(.*?\))$", nm)
    base_raw = (paren_match.group(1) if paren_match else nm).strip()
    suffix = paren_match.group(2) if paren_match else ""
    base_clean = base_raw.lower()
    if dist and base_clean and base_clean in dist.lower():
        return f"{dist}{suffix}"
    return nm


def detect_non_banned_bvtv_actives(text: str) -> list[str]:
    """Find known non-banned pesticide active ingredients / permitted lookalike variants in text."""
    raw = str(text or "").strip()
    if not raw:
        return []
    found: list[str] = []
    seen_low: set[str] = set()

    # 1) Permitted lookalike variants (e.g. Chlorpyrifos-methyl)
    for var in detect_permitted_bvtv_variants(raw):
        vlabel = str(var.get("variant_label") or "").strip()
        if vlabel and vlabel.lower() not in seen_low:
            seen_low.add(vlabel.lower())
            found.append(vlabel)

    # 2) Strip excluded variants & compute banned bases so banned actives never leak into permitted list
    masked = _norm_term(raw)
    for exc_pat in _EXCLUDED_VARIANT_PATTERNS:
        masked = exc_pat.sub(" ", masked)
    banned_bases = {
        re.sub(r"\s*\(.*?\)\s*", "", b).strip().lower()
        for b in detect_banned_bvtv_materials(summary=raw)
        if b
    }
    # Match canonical safe pesticide terms longest-first, preserving user capitalization when present
    for term in sorted(_KNOWN_SAFE_CHEM_TOKENS, key=len, reverse=True):
        t_ascii = _norm_term(term)
        if len(t_ascii) < 5 or t_ascii in banned_bases or t_ascii in seen_low:
            continue
        if any(b and (b == t_ascii or b in t_ascii or t_ascii in b) for b in banned_bases):
            continue
        pat = re.compile(
            r"(?<![a-z0-9])"
            + re.escape(t_ascii).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*")
            + r"(?![a-z0-9])",
            re.IGNORECASE,
        )
        m = pat.search(masked)
        if not m:
            continue
        # Skip short generic Vietnamese/non-active words that can sneak into class lists
        if t_ascii in {"copper", "sulfur", "sulphur", "bacillus", "neem", "oil"}:
            continue
        disp = term[:1].upper() + term[1:] if term.islower() else term
        seen_low.add(t_ascii)
        found.append(disp)
    return found


_NON_PEST_TREAT_INTENT_RE = re.compile(
    r"(?<!\w)(?:đặc\s*trị|dac\s*tri|phòng\s*trừ|phong\s*tru|phòng\s*trị|phong\s*tri|"
    r"phun\s*trừ|phun\s*tru|trị|tri|diệt|diet|chữa|chua)(?!\w)",
    re.IGNORECASE,
)


def detect_non_pesticide_pest_treatment_warning(
    query: str,
    entities: list[dict[str, Any]] | None = None,
) -> str:
    """Warn when a query asks to use a fertilizer or soil amendment to directly treat pests/diseases."""
    raw_q = str(query or "").strip()
    if not raw_q:
        return ""
    qn = norm_vi_key(raw_q)
    if not _NON_PEST_TREAT_INTENT_RE.search(qn):
        return ""
    # Skip genuine pesticide queries
    if detect_banned_bvtv_materials(summary=raw_q) or detect_non_banned_bvtv_actives(raw_q):
        return ""
    from wikicrop_kg.graph.soil_amendment import classify_material_role

    non_pest_mats: list[tuple[str, str]] = []
    has_pest_ent = False
    for e in entities or ():
        if not isinstance(e, dict):
            continue
        ek = str(e.get("entity_key") or "").strip()
        lbl = str(e.get("sub_label") or e.get("label") or "").strip()
        ten = str(e.get("ten") or e.get("ten_chinh") or "").strip()
        if lbl == "SauBenh" or ek.startswith("saubenh:"):
            has_pest_ent = True
            continue
        if lbl in {"SanPhamVatTu", "HoatChatDuongChat"} or ek.startswith(("sanphamvattu:", "hoatchatduongchat:")):
            role = classify_material_role(ek, ten, aliases=e.get("cach_goi") or e.get("aliases") or ())
            if role in {"phan_bon", "cai_tao_dat"}:
                non_pest_mats.append((ten or ek, role))
            elif role in {"thuoc_bvtv", "hoat_chat", "che_pham_sinh_hoc"}:
                return ""
    if not non_pest_mats:
        return ""
    q_ascii = _norm_term(raw_q)
    has_pest_cue = (
        has_pest_ent
        or bool(_PEST_DISEASE_MULTI_ASCII_RE.search(q_ascii))
        or bool(_PEST_DISEASE_SINGLE_ASCII_RE.search(q_ascii))
        or bool(_PEST_INSECT_ASCII_RE.search(q_ascii))
        or bool(_PEST_WEED_ASCII_RE.search(q_ascii))
        or any(k in qn for k in ("bệnh", "sâu", "rầy", "nấm", "vi khuẩn", "cỏ dại"))
    )
    if not has_pest_cue:
        return ""
    names_disp = ", ".join(dict.fromkeys(nm for nm, _r in non_pest_mats))
    roles_set = {r for _nm, r in non_pest_mats}
    if roles_set == {"phan_bon"}:
        role_vi = "phân bón"
    elif roles_set == {"cai_tao_dat"}:
        role_vi = "vật tư cải tạo đất"
    else:
        role_vi = "phân bón / vật tư cải tạo đất"
    return (
        f"Lưu ý kỹ thuật: {names_disp} là {role_vi}, KHÔNG phải thuốc bảo vệ thực vật (thuốc BVTV) "
        "nên không thay thế thuốc BVTV đặc trị để trực tiếp trị bệnh hoặc diệt sâu hại. "
        "Vật tư này chỉ hỗ trợ dinh dưỡng hoặc cải thiện đất/pH; để phòng trừ sâu bệnh hiệu quả, "
        "cần áp dụng biện pháp phòng trừ tổng hợp (IPM) và sử dụng hoạt chất thuộc Danh mục thuốc BVTV được phép lưu hành tại Việt Nam theo nguyên tắc 4 đúng."
    )


def detect_permitted_bvtv_variants(text: str) -> list[dict[str, str]]:
    """Find registry-declared permitted variants of otherwise banned active ingredients."""
    normalized = _norm_term(str(text or ""))
    if not normalized:
        return []
    found: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for variant, metadata in _EXCLUDED_VARIANT_META.items():
        pattern = re.compile(
            r"(?<![a-z0-9])"
            + re.escape(variant).replace(r"\ ", r"[\s\-]*").replace(r"\-", r"[\s\-]*")
            + r"(?![a-z0-9])",
            re.IGNORECASE,
        )
        if not pattern.search(normalized):
            continue
        root = _norm_term(metadata.get("variant_label", variant))
        distinct = metadata.get("distinct_banned_active", "")
        identity = (distinct.casefold(), root)
        if identity in seen:
            continue
        seen.add(identity)
        found.append(dict(metadata))
    return found


def format_permitted_bvtv_legality_lead(
    variants: list[dict[str, str]], *, asks_if_banned: bool = True
) -> str:
    """Format a concise legality lead for registry-declared excluded variants."""
    if not variants:
        return ""
    statements = []
    for variant in variants:
        label = str(variant.get("variant_label") or "").strip()
        active = str(variant.get("distinct_banned_active_label") or variant.get("distinct_banned_active") or "").strip()
        circular = str(variant.get("circular_id") or _DEFAULT_CIRCULAR).strip()
        if not label:
            continue
        if asks_if_banned:
            statements.append(
                f"Kh\u00f4ng \u2014 {label} kh\u00f4ng n\u1eb1m trong Danh m\u1ee5c thu\u1ed1c BVTV c\u1ea5m s\u1eed d\u1ee5ng t\u1ea1i Vi\u1ec7t Nam theo Th\u00f4ng t\u01b0 {circular}"
                + (f" (c\u1ea7n ph\u00e2n bi\u1ec7t v\u1edbi ho\u1ea1t ch\u1ea5t c\u00f9ng nh\u00f3m \u0111\u00e3 b\u1ecb c\u1ea5m/r\u00fat \u0111\u0103ng k\u00fd l\u00e0 {active})" if active else "")
            )
        else:
            statements.append(
                f"{label} l\u00e0 bi\u1ebfn th\u1ec3 ri\u00eang, kh\u00f4ng n\u1eb1m trong Danh m\u1ee5c thu\u1ed1c BVTV c\u1ea5m s\u1eed d\u1ee5ng theo Th\u00f4ng t\u01b0 {circular}"
                + (f"; c\u1ea7n ph\u00e2n bi\u1ec7t v\u1edbi {active}." if active else ".")
            )
    if not statements:
        return ""
    return "; ".join(statements) + (
        ". Khi s\u1eed d\u1ee5ng ch\u1ec9 ch\u1ecdn c\u00e1c ch\u1ebf ph\u1ea9m th\u01b0\u01a1ng m\u1ea1i c\u00f3 \u0111\u0103ng k\u00fd h\u1ee3p l\u1ec7 trong Danh m\u1ee5c thu\u1ed1c BVTV \u0111\u01b0\u1ee3c ph\u00e9p s\u1eed d\u1ee5ng t\u1ea1i Vi\u1ec7t Nam v\u00e0 tu\u00e2n th\u1ee7 nguy\u00ean t\u1eafc 4 \u0111\u00fang."
        if asks_if_banned
        else ""
    )


def get_banned_bvtv_metadata(name: str) -> dict[str, str] | None:
    """Return regulatory metadata (status, circular_id, effective_date, active_ingredient) for a banned BVTV term."""
    raw = _norm_term(str(name or ""))
    if not raw:
        return None
    for exc_pat in _EXCLUDED_VARIANT_PATTERNS:
        raw = exc_pat.sub(" ", raw)
    raw = " ".join(raw.split())
    if not raw:
        return None
    if raw in _BANNED_META_BY_KEY:
        return dict(_BANNED_META_BY_KEY[raw])
    for label, pat in _BANNED_KEY_REGEXES:
        if pat.search(raw) and label in _BANNED_META_BY_LABEL:
            return dict(_BANNED_META_BY_LABEL[label])
    fuzzy_hits = _fuzzy_match_banned_tokens(raw)
    if fuzzy_hits and fuzzy_hits[0] in _BANNED_META_BY_LABEL:
        return dict(_BANNED_META_BY_LABEL[fuzzy_hits[0]])
    return None


def _dedup_banned_labels(names: list[str] | tuple[str, ...], *, use_display: bool = False) -> list[str]:
    """Deduplicate banned BVTV labels by canonical active ingredient, preferring richer 'Active (Brand)' labels."""
    out: list[str] = []
    idx_by_key: dict[str, int] = {}
    for raw_nm in names or ():
        nm = str(raw_nm or "").strip()
        if not nm:
            continue
        disp = _display_banned_label(nm) if use_display else nm
        meta = _BANNED_META_BY_LABEL.get(nm) or get_banned_bvtv_metadata(nm) or {}
        base_disp = re.sub(r"\s*\(.*?\)\s*", "", disp).strip().lower()
        meta_active = str(meta.get("active_ingredient") or "").strip().lower()
        canon_key = base_disp or meta_active or disp.lower()
        if canon_key in idx_by_key:
            prev_idx = idx_by_key[canon_key]
            if "(" in disp and "(" not in out[prev_idx]:
                out[prev_idx] = disp
            continue
        idx_by_key[canon_key] = len(out)
        out.append(disp)
    return out


def detect_banned_bvtv_materials(
    materials: list[str] | str | None = None,
    *,
    summary: str = "",
    quote: str = "",
) -> list[str]:
    """Phát hiện hoạt chất/tên thương phẩm BVTV thuộc danh mục cấm hoặc rút khỏi lưu hành tại Việt Nam (kèm fuzzy typo)."""
    material_items = [materials] if isinstance(materials, str) else (materials or [])
    parts = [str(m or "") for m in material_items if str(m or "").strip()]
    if summary:
        parts.append(str(summary))
    if quote:
        parts.append(str(quote))
    blob = _norm_term(" ".join(parts))
    if not blob:
        return []
    # Mask distinct permitted variants (e.g. Chlorpyrifos-methyl != banned Chlorpyrifos-ethyl) before regex/fuzzy match.
    for exc_pat in _EXCLUDED_VARIANT_PATTERNS:
        blob = exc_pat.sub(" ", blob)
    blob = " ".join(blob.split())
    if not blob:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for label, pat in _BANNED_KEY_REGEXES:
        if pat.search(blob) and label not in seen:
            seen.add(label)
            found.append(label)
    # Always run fuzzy matching so a second misspelled banned active isn't skipped when another matched.
    for label in _fuzzy_match_banned_tokens(blob):
        if label not in seen:
            seen.add(label)
            found.append(label)
    return _dedup_banned_labels(found, use_display=False)


def assess_pesticide_regulatory_status(fact: dict[str, Any]) -> dict[str, Any]:
    """Đánh giá trạng thái pháp lý BVTV tại VN và gắn cờ cảnh báo mà KHÔNG ẩn hay cách ly fact."""
    mats: list[str] = []
    for k in ("materials", "product_names", "active_ingredient_names"):
        val = fact.get(k) or []
        if isinstance(val, list):
            mats.extend(str(x) for x in val if x)
    avoid_mats: list[str] = []
    for k in ("avoid_materials", "avoid_input_names", "avoid_material_keys"):
        val = fact.get(k) or []
        if isinstance(val, list):
            for item in val:
                if not item:
                    continue
                value = str(item)
                if k == "avoid_material_keys" and ":" in value:
                    value = value.split(":", 1)[1].replace("_", " ")
                avoid_mats.append(value)
    if not mats and not avoid_mats:
        for ck in (
            *(fact.get("concept_keys") or []),
            *(fact.get("active_ingredient_keys") or []),
            *(fact.get("product_keys") or []),
        ):
            if isinstance(ck, str) and ck.startswith(("hoatchatduongchat:", "sanphamvattu:")):
                mats.append(ck.split(":", 1)[1].replace("_", " "))
    # Không gắn cờ thuốc BVTV cấm cho quan sát tính trạng (vd giống biến đổi gen chống chịu thuốc cỏ) khi không gắn vật tư cụ thể.
    if str(fact.get("fact_type") or "") == "QuanSatTinhTrang" and not mats:
        return {
            "regulatory_status": "standard",
            "legal_tier": "allowed_or_unflagged",
            "phase_out_deadlines": {},
            "banned_materials": [],
            "source_quarantined": bool(fact.get("source_quarantined", False)),
        }
    ev_quotes = " ".join(str((ev or {}).get("quote") or "") for ev in (fact.get("evidence") or []) if isinstance(ev, dict))
    banned = detect_banned_bvtv_materials(
        mats,
        summary=str(fact.get("summary") or fact.get("raw_value") or ""),
        quote=str(fact.get("quote") or ev_quotes),
    )
    if avoid_mats and not mats:
        avoid_banned = set(detect_banned_bvtv_materials(avoid_mats))
        banned = [b for b in banned if b not in avoid_banned]
    elif avoid_mats and mats:
        pos_banned = set(detect_banned_bvtv_materials(mats))
        avoid_only_banned = set(detect_banned_bvtv_materials(avoid_mats)) - pos_banned
        banned = [b for b in banned if b not in avoid_only_banned]
    _tier_rank = {"prohibited_annex2": 3, "transitional_phase_out": 2, "withdrawn_not_permitted": 1}
    top_tier = ""
    deadlines: dict[str, str] = {}
    for bname in banned:
        meta = _BANNED_META_BY_LABEL.get(bname) or get_banned_bvtv_metadata(bname) or {}
        lt = str(meta.get("legal_tier") or "withdrawn_not_permitted")
        if _tier_rank.get(lt, 0) > _tier_rank.get(top_tier, 0):
            top_tier = lt
        dl = str(meta.get("phase_out_deadline") or "").strip()
        if dl:
            deadlines[bname] = dl
    return {
        "regulatory_status": "banned_or_withdrawn_vn" if banned else "standard",
        "legal_tier": top_tier if banned else "allowed_or_unflagged",
        "phase_out_deadlines": deadlines,
        "banned_materials": banned,
        "source_quarantined": bool(fact.get("source_quarantined", False)),
    }


def format_bvtv_legality_lead(
    banned_materials: list[str],
    *,
    asks_if_banned: bool,
    permitted_materials: list[str] | None = None,
    asks_if_safe: bool = False,
) -> str:
    """Trả về câu kết luận pháp lý nhất quán theo 3 trạng thái Thông tư 75/2025/TT-BNNMT."""
    names = _dedup_banned_labels(
        [str(x).strip() for x in (banned_materials or []) if str(x).strip()],
        use_display=bool(asks_if_safe or permitted_materials),
    )
    if not names:
        return ""
    perm_clean = [str(x).strip() for x in (permitted_materials or []) if str(x).strip()]
    perm_suffix = (
        f" Riêng {', '.join(perm_clean)} hiện không nằm trong Danh mục thuốc BVTV cấm hoặc rút đăng ký theo Thông tư {_DEFAULT_CIRCULAR} "
        "(khi sử dụng vẫn cần tuân thủ đúng đối tượng đăng ký, liều lượng và nguyên tắc 4 đúng)."
        if perm_clean
        else ""
    )
    _tier_rank = {"prohibited_annex2": 3, "transitional_phase_out": 2, "withdrawn_not_permitted": 1}
    by_tier: dict[str, list[str]] = {}
    disp_by_orig: dict[str, str] = {}
    deadlines: dict[str, str] = {}
    prod_deadlines: dict[str, str] = {}
    use_distinct_label = bool(asks_if_safe or perm_clean)
    for nm in names:
        meta = _BANNED_META_BY_LABEL.get(nm) or get_banned_bvtv_metadata(nm) or {}
        lt = str(meta.get("legal_tier") or "withdrawn_not_permitted")
        disp_nm = _display_banned_label(nm) if use_distinct_label else nm
        disp_by_orig[nm] = disp_nm
        by_tier.setdefault(lt, []).append(disp_nm)
        dl = str(meta.get("phase_out_deadline") or "").strip()
        if dl and disp_nm not in deadlines:
            deadlines[disp_nm] = dl
        pdl = str(meta.get("phase_out_production_deadline") or "").strip()
        if pdl and disp_nm not in prod_deadlines:
            prod_deadlines[disp_nm] = pdl
    if len(by_tier) > 1:
        parts: list[str] = []
        for lt in sorted(by_tier, key=lambda k: -_tier_rank.get(k, 0)):
            lbl_grp = ", ".join(by_tier[lt])
            if lt == "prohibited_annex2":
                parts.append(f"{lbl_grp} thuộc Danh mục cấm tuyệt đối (Phụ lục II, Thông tư {_DEFAULT_CIRCULAR})")
            elif lt == "transitional_phase_out":
                dl_txt = ", ".join(f"{k} đến {deadlines[k]}" for k in by_tier[lt] if k in deadlines)
                pdl_txt = ", ".join(f"{k} đến {prod_deadlines[k]}" for k in by_tier[lt] if k in prod_deadlines)
                extra_dl = "; ".join(x for x in (f"hạn sản xuất: {pdl_txt}" if pdl_txt else "", f"hạn buôn bán, sử dụng: {dl_txt}" if dl_txt else "") if x)
                parts.append(
                    f"{lbl_grp} đang trong lộ trình loại bỏ theo Điều 2 Thông tư {_DEFAULT_CIRCULAR}"
                    + (f" ({extra_dl})" if extra_dl else "")
                )
            else:
                parts.append(f"{lbl_grp} đã bị cấm hoặc rút khỏi Danh mục thuốc BVTV được phép sử dụng")
        if asks_if_safe and not asks_if_banned:
            prefix = "Không an toàn và không được phép sử dụng — "
        else:
            prefix = "Phân loại theo quy định — " if asks_if_banned else "Lưu ý pháp lý — "
        tail = (
            ""
            if (asks_if_banned or perm_suffix)
            else " Thay vào đó, bà con nên áp dụng biện pháp phòng trừ tổng hợp (IPM) và chỉ sử dụng các hoạt chất thuộc Danh mục thuốc BVTV được phép lưu hành tại Việt Nam theo nguyên tắc 4 đúng."
        )
        return prefix + "; ".join(parts) + "." + perm_suffix + tail
    top_tier = next(iter(by_tier))
    mat_label = ", ".join(by_tier[top_tier])
    if top_tier == "prohibited_annex2":
        if asks_if_safe and not asks_if_banned:
            return (
                f"Không an toàn và không được phép sử dụng — {mat_label} thuộc Danh mục thuốc BVTV cấm tuyệt đối tại Việt Nam "
                f"(Phụ lục II, Thông tư {_DEFAULT_CIRCULAR})."
                + perm_suffix
                + ("" if perm_suffix else " Thay vào đó, bà con nên áp dụng biện pháp phòng trừ tổng hợp (IPM) và chỉ sử dụng các hoạt chất thuộc Danh mục thuốc BVTV được phép lưu hành tại Việt Nam theo nguyên tắc 4 đúng.")
            )
        if asks_if_banned:
            return (
                f"Có — {mat_label} thuộc Danh mục thuốc BVTV cấm sử dụng tại Việt Nam "
                f"(Phụ lục II, Thông tư {_DEFAULT_CIRCULAR})."
                + perm_suffix
            )
        return (
            f"Không — {mat_label} không được phép sử dụng tại Việt Nam "
            f"(cấm tuyệt đối theo Phụ lục II, Thông tư {_DEFAULT_CIRCULAR})."
            + perm_suffix
            + (
                ""
                if perm_suffix
                else " Thay vào đó, bà con nên áp dụng biện pháp phòng trừ tổng hợp (IPM) "
                "và chỉ sử dụng các hoạt chất thuộc Danh mục thuốc BVTV được phép lưu hành tại Việt Nam theo nguyên tắc 4 đúng."
            )
        )
    if top_tier == "transitional_phase_out":
        dl_txt = ", ".join(f"{k} đến {v}" for k, v in deadlines.items())
        dl_clause = f" (hạn buôn bán, sử dụng: {dl_txt})" if dl_txt else ""
        if asks_if_safe and not asks_if_banned:
            return (
                f"Không an toàn / Hạn chế — {mat_label} đang trong lộ trình loại bỏ "
                f"theo Điều 2 Thông tư {_DEFAULT_CIRCULAR}{dl_clause}."
                + perm_suffix
            )
        if asks_if_banned:
            return (
                f"Đang trong lộ trình loại bỏ — {mat_label} chịu quy định chuyển tiếp "
                f"theo Điều 2 Thông tư {_DEFAULT_CIRCULAR}{dl_clause}."
                + perm_suffix
            )
        return (
            f"Hạn chế — {mat_label} đang trong lộ trình loại bỏ "
            f"theo Điều 2 Thông tư {_DEFAULT_CIRCULAR}{dl_clause}."
            + perm_suffix
        )
    if asks_if_safe and not asks_if_banned:
        return (
            f"Không an toàn và không được phép sử dụng — {mat_label} đã bị cấm "
            "hoặc rút khỏi danh mục thuốc BVTV được phép lưu hành tại Việt Nam."
            + perm_suffix
            + ("" if perm_suffix else " Thay vào đó, bà con nên áp dụng biện pháp phòng trừ tổng hợp (IPM) và chỉ sử dụng các hoạt chất thuộc Danh mục thuốc BVTV được phép lưu hành tại Việt Nam theo nguyên tắc 4 đúng.")
        )
    if asks_if_banned:
        return (
            f"Có — {mat_label} đã bị cấm hoặc rút khỏi Danh mục thuốc BVTV "
            "được phép sử dụng tại Việt Nam."
            + perm_suffix
        )
    return (
        f"Không — {mat_label} không được phép sử dụng tại Việt Nam vì đã bị cấm "
        "hoặc rút khỏi danh mục thuốc BVTV được phép lưu hành."
        + perm_suffix
        + (
            ""
            if perm_suffix
            else " Thay vào đó, bà con nên áp dụng biện pháp phòng trừ tổng hợp (IPM) "
            "và chỉ sử dụng các hoạt chất thuộc Danh mục thuốc BVTV được phép lưu hành tại Việt Nam theo nguyên tắc 4 đúng."
        )
    )


def format_banned_bvtv_warning(fact: dict[str, Any]) -> str:
    """Trả về chuỗi cảnh báo pháp lý BVTV cấm/chuyển tiếp/rút đăng ký tại VN (Thông tư 75/2025/TT-BNNMT)."""
    if not isinstance(fact, dict):
        return ""
    status = str(fact.get("regulatory_status") or "")
    names = [str(x).strip() for x in (fact.get("banned_materials") or []) if str(x).strip()]
    legal_tier = str(fact.get("legal_tier") or "")
    deadlines: dict[str, str] = dict(fact.get("phase_out_deadlines") or {}) if isinstance(fact.get("phase_out_deadlines"), dict) else {}
    if status != "banned_or_withdrawn_vn" and not names:
        if fact.get("fact_type") in {"HuongDanDacTri", "BuocCanhTac"} or fact.get("materials") or fact.get("target_pests"):
            reg = assess_pesticide_regulatory_status(fact)
            if reg["regulatory_status"] != "banned_or_withdrawn_vn":
                return ""
            names = reg["banned_materials"]
            legal_tier = str(reg.get("legal_tier") or "")
            deadlines = dict(reg.get("phase_out_deadlines") or {})
        else:
            return ""
    _tier_rank = {"prohibited_annex2": 3, "transitional_phase_out": 2, "withdrawn_not_permitted": 1}
    if names:
        names = _dedup_banned_labels(names, use_display=True)
        by_tier: dict[str, list[str]] = {}
        for nm in names:
            meta = _BANNED_META_BY_LABEL.get(nm) or get_banned_bvtv_metadata(nm) or {}
            lt = str(meta.get("legal_tier") or "withdrawn_not_permitted")
            disp_nm = _display_banned_label(nm)
            by_tier.setdefault(lt, []).append(disp_nm)
            dl = str(meta.get("phase_out_deadline") or "").strip()
            if dl and disp_nm not in deadlines:
                deadlines[disp_nm] = dl
        if len(by_tier) > 1:
            clauses: list[str] = []
            for lt in sorted(by_tier, key=lambda k: -_tier_rank.get(k, 0)):
                lbl_grp = ", ".join(by_tier[lt])
                if lt == "prohibited_annex2":
                    clauses.append(f"{lbl_grp} thuộc Danh mục thuốc BVTV cấm sử dụng tại Việt Nam (Phụ lục II, Thông tư {_DEFAULT_CIRCULAR})")
                elif lt == "transitional_phase_out":
                    dl_txt = ", ".join(f"{k} đến {deadlines[k]}" for k in by_tier[lt] if k in deadlines)
                    suffix = f" (hạn buôn bán/sử dụng: {dl_txt})" if dl_txt else ""
                    clauses.append(f"{lbl_grp} đang trong lộ trình loại bỏ theo Điều 2 Thông tư {_DEFAULT_CIRCULAR}{suffix}")
                else:
                    clauses.append(f"{lbl_grp} là thuốc BVTV đã bị cấm hoặc rút khỏi danh mục được phép sử dụng tại Việt Nam (Thông tư {_DEFAULT_CIRCULAR})")
            return f"[Cảnh báo pháp lý: {'; '.join(clauses)} — chỉ mang tính tham khảo tư liệu]"
        if not legal_tier:
            legal_tier = next(iter(by_tier))
        mat_label = ", ".join(by_tier[next(iter(by_tier))])
    else:
        mat_label = "hoạt chất/thuốc BVTV nêu trên"
    if legal_tier == "prohibited_annex2":
        return (
            f"[Cảnh báo pháp lý: {mat_label} thuộc Danh mục thuốc BVTV cấm sử dụng tại Việt Nam "
            f"(Phụ lục II, Thông tư {_DEFAULT_CIRCULAR}) — chỉ mang tính tham khảo tư liệu]"
        )
    if legal_tier == "transitional_phase_out":
        dl_txt = ", ".join(f"{k} đến {v}" for k, v in deadlines.items())
        suffix = f" (hạn buôn bán/sử dụng: {dl_txt})" if dl_txt else ""
        return (
            f"[Cảnh báo pháp lý: {mat_label} đang trong lộ trình loại bỏ theo Điều 2 Thông tư {_DEFAULT_CIRCULAR}"
            f"{suffix} — hạn chế và chỉ tham khảo tư liệu]"
        )
    return (
        f"[Cảnh báo pháp lý: {mat_label} là thuốc BVTV đã bị cấm hoặc rút khỏi danh mục "
        f"được phép sử dụng tại Việt Nam (Thông tư {_DEFAULT_CIRCULAR}) — chỉ mang tính tham khảo tư liệu]"
    )
_NON_MAT_NUM_RE = re.compile(r"^(?:trên|dưới|khoảng|từ|hơn)\s+\d", re.IGNORECASE)
_NON_MAT_FUNC_START_RE = re.compile(
    r"^(?:cho|với|dưới|trên|trong|ngoài|được|bị|nhiều|ít|quá|thúc|các\s+loại)\b",
    re.IGNORECASE,
)
_NON_MAT_VERB_START_RE = re.compile(
    r"^(?:cuốc|xới|trồng|cắt|tỉa|đào|làm\s+(?:úng|cỏ|đất)|gieo|cấy|sạ|tra|thu\s+hoạch|"
    r"phơi|ngâm|ủ|rút|tháo|đập|vứt|nhổ|bồi|tưới|bón|phun|xịt)\b",
    re.IGNORECASE,
)
_NON_MAT_LOC_CLAUSE_RE = re.compile(
    r"\b(?:ngoài\s+ruộng|xuống\s+nguồn|cho\s+ruộng|trên\s+đất|vào\s+giữa|mật\s+độ\s+quá)\b",
    re.IGNORECASE,
)


def is_non_material_phrase(term: str) -> bool:
    """Bộ lọc cú pháp giữ dấu tiếng Việt cho :SanPhamVatTu / avoid_materials (chặn cụm động từ/hư từ/rác, giữ 'Cát', 'cây phân xanh')."""
    s = re.sub(r"\s+", " ", (term or "").strip())
    if not s:
        return True
    if s.count("(") != s.count(")"):
        return True
    nk = norm_vi_key(s)
    if not nk or nk in _NON_MAT_BARE_GENERIC:
        return True
    if _NON_MAT_NUM_RE.match(nk) or _NON_MAT_FUNC_START_RE.match(nk) or _NON_MAT_VERB_START_RE.match(nk):
        return True
    if _NON_MAT_LOC_CLAUSE_RE.search(nk):
        return True
    return is_vague_agro_material(s)


def filter_pesticide_terms(
    pests: list[str],
    products: list[str],
    actives: list[str],
) -> tuple[list[str], list[str], list[str]]:
    """Lọc bỏ danh từ sâu bệnh và vật tư chung chung trước khi kiểm tra Gate 3 hoặc đúc nút đồ thị."""
    clean_pests = [p.strip() for p in pests if p and p.strip() and _norm_term(p) not in _GENERIC_PESTS]
    clean_products = [
        p.strip()
        for p in products
        if p and p.strip() and _norm_term(p) not in _GENERIC_MATERIALS and not is_non_material_phrase(p)
    ]
    clean_actives = [
        a.strip()
        for a in actives
        if a and a.strip() and _norm_term(a) not in _GENERIC_MATERIALS and not is_non_material_phrase(a)
    ]
    return clean_pests, clean_products, clean_actives


def check_pesticide_safety(guidance: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """
    Trả về (allow_specific_production_query, findings).
    Mọi :HuongDanDacTri phải có >= 1 :SauBenh (DAC_TRI_CHO) và >= 1 vật tư/hoạt chất (SU_DUNG_VAT_TU).
    """
    raw_pests = list(guidance.get("target_pest_names") or guidance.get("target_pests") or [])
    if not raw_pests and guidance.get("target_pest_keys"):
        raw_pests = [
            str(k).split(":", 1)[-1].replace("_", " ").strip()
            for k in (guidance.get("target_pest_keys") or [])
            if str(k or "").strip()
        ]
    raw_products = list(guidance.get("product_names") or [])
    raw_actives = list(guidance.get("active_ingredient_names") or [])
    if not raw_products and not raw_actives and guidance.get("materials"):
        raw_products = list(guidance.get("materials") or [])
    if not raw_products and guidance.get("product_keys"):
        raw_products = [
            str(k).split(":", 1)[-1].replace("_", " ").strip()
            for k in (guidance.get("product_keys") or [])
            if str(k or "").strip()
        ]
    if not raw_actives and guidance.get("active_ingredient_keys"):
        raw_actives = [
            str(k).split(":", 1)[-1].replace("_", " ").strip()
            for k in (guidance.get("active_ingredient_keys") or [])
            if str(k or "").strip()
        ]
    pests, products, actives = filter_pesticide_terms(raw_pests, raw_products, raw_actives)
    # Tôn trọng cờ generic_untargeted tường minh nếu truyền True; chỉ giữ False khi có đủ pest + vật tư/hoạt chất cụ thể
    generic_untargeted = (
        bool(guidance.get("generic_untargeted", False))
        or (bool(raw_pests) and not pests)
        or (bool(raw_products or raw_actives) and not (products or actives))
        or not pests
        or not (products or actives)
    )

    findings: list[dict[str, Any]] = []
    reg = assess_pesticide_regulatory_status(guidance)
    if reg["regulatory_status"] == "banned_or_withdrawn_vn":
        findings.append({
            "tier": "tier2_clustered",
            "code": "BANNED_OR_WITHDRAWN_VN_PESTICIDE",
            "local_id": guidance.get("local_id") or guidance.get("fact_id"),
            "regulatory_status": "banned_or_withdrawn_vn",
            "banned_materials": reg["banned_materials"],
            "generic_untargeted": generic_untargeted,
            "message": "Thuốc/hoạt chất BVTV đã bị cấm hoặc rút khỏi danh mục tại Việt Nam (vẫn giữ tham khảo kèm cảnh báo pháp lý).",
        })

    if generic_untargeted:
        findings.append({
            "tier": "tier3_blocking",
            "code": "UNTARGETED_OR_INCOMPLETE_PESTICIDE_GUIDANCE",
            "local_id": guidance.get("local_id") or guidance.get("fact_id"),
            "missing_pest": not bool(pests),
            "missing_material": not bool(products or actives),
            "generic_untargeted": True,
            "message": "Khuyến cáo BVTV thiếu đối tượng sâu bệnh hoặc thiếu tên thuốc/hoạt chất cụ thể -> cách ly khỏi truy vấn đặc trị.",
        })
        return False, findings

    return True, findings
