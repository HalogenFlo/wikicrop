"""Canonical shared helpers for soil-amendment intent, chemical disambiguation, material roles, and grounded synthesis."""

from __future__ import annotations

import re
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

SOIL_CONDITION_CUES: tuple[str, ...] = (
    "đất phèn",
    "nhiễm phèn",
    "khử phèn",
    "đất chua",
    "giảm chua",
    "nâng ph",
    "đất mặn",
    "rửa mặn",
    "cải tạo đất",
    "xử lý đất",
    "đất tơi xốp",
    "phèn",
    "chua",
)

_SOIL_STRONG_CUES: tuple[str, ...] = (
    "đất phèn",
    "nhiễm phèn",
    "khử phèn",
    "đất chua",
    "giảm chua",
    "nâng ph",
    "đất mặn",
    "rửa mặn",
    "cải tạo đất",
    "xử lý đất",
)

_SOIL_MATERIAL_CUES: tuple[str, ...] = (
    "vôi",
    "cao",
    "canxi oxit",
    "dolomite",
    "đôlômit",
    "phân",
    "lân",
    "hữu cơ",
    "chuồng",
    "phân chuồng",
    "phân xanh",
    "npk",
    "tro trấu",
    "thạch cao",
    "bón ",
    "rải ",
)

_TILLAGE_DEPTH_STRIP_RE = re.compile(
    r"\b(?:cày|đào|xới|lớp\s+đất|tầng\s+canh\s+tác|rễ)\s+sâu\b",
    re.IGNORECASE,
)

_PEST_OR_LEGAL_BLOCK_CUES: tuple[str, ...] = (
    "sâu",
    "bệnh",
    "rầy",
    "rệp",
    "bọ ",
    "nhện",
    "nấm",
    "vi khuẩn",
    "vi rút",
    "virus",
    "trừ ",
    "trị ",
    "diệt ",
    "đặc trị",
    "phòng trừ",
    "phòng trị",
    "sát trùng",
    "thuốc bảo vệ",
    "thuốc bvtv",
    "bị cấm",
    "cấm sử dụng",
    "thông tư",
)

_VARIETY_SELECTION_CUES: tuple[str, ...] = (
    "giống nào",
    "những giống",
    "các giống",
    "cây nào chịu",
    "loài nào chịu",
    "giống chịu",
    "giống lúa nào",
    "tối đa",
    "tối thiểu",
    "cao nhất",
    "nhiều nhất",
    "thấp nhất",
)

_SOIL_EFFECT_CUES: tuple[str, ...] = (
    "khử phèn",
    "rửa mặn",
    "nâng ph",
    "giảm chua",
    "cải tạo đất",
    "cung cấp canxi",
    "tơi xốp",
    "hạn chế bệnh thối rễ",
    "hạn chế tình trạng úng rễ",
    "hoạt động cố định đạm",
    "phơi ải",
    "ổn định ph",
    "trung hòa",
)

_SOIL_METHOD_CUES: tuple[str, ...] = (
    "kg/ha",
    "kg/hố",
    "g/gốc",
    "g/cây",
    "đáy hố",
    "mặt luống",
    "lân nung chảy",
    "lân super",
    "supe lân",
    "bón lót",
    "bón bổ sung",
    "bón thêm",
    "rắc thêm",
    "rải ",
    "phân chuồng",
    "phân xanh",
    "hữu cơ hoai",
)

_STRICT_CHEMICAL_ENTITY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "hoatchatduongchat:cao": (
        re.compile(r"(?<![A-Za-z])CaO(?![A-Za-z])"),
        re.compile(r"\b(?:vôi|canxi\s+oxit|oxit\s+canxi)\b", re.IGNORECASE),
    ),
    "hoatchatduongchat:canxi_oxit_cao": (
        re.compile(r"(?<![A-Za-z])CaO(?![A-Za-z])"),
        re.compile(r"\b(?:vôi|canxi\s+oxit|oxit\s+canxi)\b", re.IGNORECASE),
    ),
}

_SOIL_AMENDMENT_ROLE_RE = re.compile(
    r"(?<!\w)(?:vôi(?:\s+bột|\s+sống|\s+nông\s+nghiệp|\s+xám|\s+tôi|\s+đá)?|"
    r"dolomite|đôlômit|canxi\s+oxit|oxit\s+canxi|thạch\s+cao|"
    r"phân\s+hữu\s+cơ|phân\s+chuồng|phân\s+xanh|phân\s+vi\s+sinh|"
    r"tro\s+trấu|than\s+sinh\s+học|cám\s+vỏ\s+dừa|cải\s+tạo\s+đất)(?!\w)",
    re.IGNORECASE,
)
_CAO_SYMBOL_RE = re.compile(r"(?<![A-Za-z])CaO(?![A-Za-z])")

_FERTILIZER_ROLE_RE = re.compile(
    r"(?<!\w)(?:phân(?=\s+\w)|npk|urê|ure|đạm|lân|kali|dap|kcl|k2so4|kalicorua|kali\s+clorua|"
    r"ca\s*\(\s*no3\s*\)\s*2|vi\s+lượng|trung\s+(?:vi\s+)?lượng|"
    r"supe\s+lân|super\s+lân|lân\s+super|lân\s+nung\s+chảy|"
    r"humic|fulvic|amino|combi|canxi|magie|ma-giê|kẽm|lưu\s+huỳnh|boron|bo\b|silic)(?!\w)",
    re.IGNORECASE,
)
_BIOCONTROL_ROLE_RE = re.compile(
    r"(?<!\w)(?:chế\s+phẩm\s+sinh\s+học|che_pham_sinh_hoc|trichoderma|streptomyces|pseudomonas|"
    r"bacillus|bt\b|metarhizium|beauveria|em\b|vi\s+sinh|nấm\s+xanh|nấm\s+đối\s+kháng|"
    r"vi\s+khuẩn\s+đối\s+kháng|thiên\s+địch|ong\s+ký\s+sinh)(?!\w)",
    re.IGNORECASE,
)
_NON_PESTICIDE_SUPPLY_RE = re.compile(
    r"(?<!\w)(?:rơm|rạ|xơ\s+dừa|mùn\s+dừa|bùn|trấu|cồn|sơn|túi\s+bao\s+trái|"
    r"bẫy|lưới|màng\s+phủ|giá\s+thể|bầu\s+ươm|nước|cọc|giàn)(?!\w)",
    re.IGNORECASE,
)
_PESTICIDE_ROLE_RE = re.compile(
    r"(?:(?<!\w)(?:thuốc|trừ\s+(?:sâu|bệnh|nấm|cỏ|ốc|rầy|nhện|vi\s+khuẩn)|diệt\s+(?:chuột|ốc|cỏ|sâu|côn\s+trùng)|"
    r"đặc\s+trị|bám\s+dính|dầu\s+khoáng)(?!\w)|\d+(?:[.,]\d+)?\s*(?:EC|WP|WG|SC|SL|SP|GR|EW|FS|OD|WSG|WDG|DD|BTN|ND|BHN|FL|AS|ME|CS|G)\b)",
    re.IGNORECASE,
)

_PLANT_PREFIXES: tuple[str, ...] = ("caytrong:", "crop:", "giongcay:", "variety:", "phannhomgiong:")
_EXCLUDED_PAGE_TYPES: frozenset[str] = frozenset({"main_page", "list", "variety_list"})
_SENT_SPLIT_RE = re.compile(r"(?:\r?\n+|\s*\*\s+|\s+-\s+(?=[A-ZĐÀ-Ỹ])|(?<=[.!?])\s+)")
_TABLE_KV_ONLY_RE = re.compile(
    r"^\s*[^:]{1,45}:\s*[\d.,–—\-+\s/%‰°]+(?:kg|g|gam|ml|l|lít|ha|hố|gốc|cây|tấn|tạ)?\s*\.?\s*$",
    re.IGNORECASE,
)
_RAW_LABEL_PREFIX_RE = re.compile(r"^\s*(?:loại\s+đất|biện\s+pháp\s+khắc\s+phục|lưu\s+ý)\s*:\s*$", re.IGNORECASE)
_CROP_TITLE_PREFIX_RE = re.compile(
    r"^\s*kỹ\s+thuật\s+trồng\s+(?:và\s+chăm\s+sóc\s+)?",
    re.IGNORECASE,
)
_CHEM_SHORT_ABBR_RE = re.compile(r"^(?:[A-Z][a-z]?\d*){1,4}$")


def matches_strict_chemical_entity(entity_key: str, text: str) -> bool:
    """Guard ambiguous short chemical entity keys (e.g. CaO vs lowercase 'cao')."""
    ek = str(entity_key or "").strip().lower()
    pats = _STRICT_CHEMICAL_ENTITY_PATTERNS.get(ek)
    if not pats:
        return True
    hay = str(text or "")
    return any(p.search(hay) for p in pats)


def has_soil_amendment_intent(query: str) -> bool:
    """Return True if the query asks about soil-amendment effects/methods (crop-agnostic)."""
    qn = norm_vi_key(query or "")
    if not qn:
        return False
    qn_no_tillage = _TILLAGE_DEPTH_STRIP_RE.sub(" ", qn)
    if any(b in qn_no_tillage for b in _PEST_OR_LEGAL_BLOCK_CUES):
        return False
    if any(vs in qn for vs in _VARIETY_SELECTION_CUES):
        return False
    has_strong_soil = any(sc in qn for sc in _SOIL_STRONG_CUES)
    has_bare_soil = any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", qn) for w in ("phèn", "chua"))
    has_mat_cue = any(mc in qn for mc in _SOIL_MATERIAL_CUES) or bool(_CAO_SYMBOL_RE.search(query or ""))
    return has_strong_soil or (has_bare_soil and has_mat_cue)


def is_soil_amendment_query(
    query: str,
    *,
    entities: list[dict[str, Any]] | None = None,
    anchor_keys: list[str] | set[str] | tuple[str, ...] | None = None,
    has_crop_anchor: bool | None = None,
    has_pest_anchor: bool | None = None,
) -> bool:
    """Return True for unanchored soil-amendment queries (no explicit crop/variety or pest anchor)."""
    if not has_soil_amendment_intent(query):
        return False
    inferred_crop = False
    inferred_pest = False
    if entities:
        for e in entities:
            ek = str(e.get("entity_key") or "")
            lbl = str(e.get("sub_label") or e.get("label") or "")
            if lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} or ek.startswith(_PLANT_PREFIXES):
                inferred_crop = True
            elif lbl == "SauBenh" or ek.startswith("saubenh:"):
                inferred_pest = True
    if anchor_keys:
        for ak in anchor_keys:
            aks = str(ak or "")
            if aks.startswith(_PLANT_PREFIXES):
                inferred_crop = True
            elif aks.startswith("saubenh:"):
                inferred_pest = True
    eff_crop = has_crop_anchor if has_crop_anchor is not None else inferred_crop
    eff_pest = has_pest_anchor if has_pest_anchor is not None else inferred_pest
    return not eff_crop and not eff_pest


def classify_material_role(
    entity_key: str,
    ten: str,
    *,
    aliases: list[str] | tuple[str, ...] | None = None,
    regulatory_status: str = "",
    existing_vai_tro: str = "",
    is_pesticide_linked: bool = False,
) -> str:
    """Assign a clean structured vai_tro for SanPhamVatTu / HoatChatDuongChat nodes."""
    cur = str(existing_vai_tro or "").strip()
    if cur and cur != "thuoc_bvtv":
        return cur
    if str(regulatory_status or "").strip() == "banned_or_withdrawn_vn":
        return "hoat_chat_cam_vn"
    ek = str(entity_key or "").strip().lower()
    raw_blob = " ".join([str(ten or ""), *(str(a) for a in (aliases or ()))])
    if ek in {"hoatchatduongchat:cao", "hoatchatduongchat:canxi_oxit_cao"} or _CAO_SYMBOL_RE.search(raw_blob):
        return "cai_tao_dat"
    if _SOIL_AMENDMENT_ROLE_RE.search(raw_blob):
        return "cai_tao_dat"
    if _FERTILIZER_ROLE_RE.search(raw_blob):
        return "phan_bon"
    if _BIOCONTROL_ROLE_RE.search(raw_blob):
        return "che_pham_sinh_hoc"
    if _NON_PESTICIDE_SUPPLY_RE.search(raw_blob) and not _PESTICIDE_ROLE_RE.search(raw_blob):
        return "vat_tu_nong_nghiep"
    if ek.startswith("sanphamvattu:"):
        if _PESTICIDE_ROLE_RE.search(raw_blob) or is_pesticide_linked:
            return "thuoc_bvtv"
        return "vat_tu_nong_nghiep"
    if ek.startswith("hoatchatduongchat:"):
        return "hoat_chat"
    return cur


def _compile_term_pattern(term: str, *, case_sensitive: bool = False) -> re.Pattern[str]:
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-zÀ-ỹ]){re.escape(term)}(?![A-Za-zÀ-ỹ])", flags)


def _is_short_chem_symbol(term: str) -> bool:
    t = str(term or "").strip()
    if not t or " " in t or len(t) > 6:
        return False
    return (
        (any(c.isupper() for c in t) and any(c.islower() or c.isdigit() for c in t))
        or (len(t) <= 4 and t.isupper())
    ) and bool(_CHEM_SHORT_ABBR_RE.match(t))


def extract_material_search_patterns(
    query: str,
    entities: list[dict[str, Any]] | None = None,
) -> list[re.Pattern[str]]:
    """Build lexical regex patterns for matched materials, expanding closely related soil-amendment families."""
    pats: list[re.Pattern[str]] = []
    seen_keys: set[str] = set()

    def _add(term: str, *, case_sensitive: bool | None = None) -> None:
        t = str(term or "").strip()
        if len(t) < 2:
            return
        cs = _is_short_chem_symbol(t) if case_sensitive is None else case_sensitive
        key = f"{'cs' if cs else 'ci'}:{t if cs else norm_vi_key(t)}"
        if key in seen_keys:
            return
        seen_keys.add(key)
        pats.append(_compile_term_pattern(t, case_sensitive=cs))

    def _expand_family(raw_text: str) -> None:
        tn = norm_vi_key(raw_text)
        if _CAO_SYMBOL_RE.search(raw_text) or any(w in tn for w in ("canxi oxit", "oxit canxi")):
            for fam in ("CaO", "vôi", "vôi bột", "vôi xám", "dolomite"):
                _add(fam)
        elif re.search(r"(?<!\w)vôi(?!\w)", tn):
            for fam in ("vôi", "vôi bột", "vôi xám", "dolomite", "CaO"):
                _add(fam)
        if "dolomite" in tn or "đôlômit" in tn:
            for fam in ("dolomite", "vôi xám"):
                _add(fam)
        if any(w in tn for w in ("phân hữu cơ", "phân chuồng", "phân xanh")):
            for fam in ("phân hữu cơ", "phân chuồng", "phân xanh"):
                _add(fam)
        if any(w in tn for w in ("phân lân", "lân nung chảy", "lân super", "supe lân")):
            for fam in ("phân lân", "lân nung chảy", "lân super", "supe lân"):
                _add(fam)

    for e in entities or ():
        if str(e.get("sub_label") or e.get("label") or "") not in {"SanPhamVatTu", "HoatChatDuongChat"}:
            continue
        if not (e.get("exact_match") or float(e.get("match_score", 0.0) or 0.0) >= 0.75):
            continue
        ten = str(e.get("ten") or "").strip()
        if ten:
            _add(ten)
            _expand_family(ten)

    q_raw = str(query or "")
    q_norm = norm_vi_key(q_raw)
    if _CAO_SYMBOL_RE.search(q_raw):
        _expand_family("CaO")
    for cue in ("vôi bột", "vôi xám dolomite", "dolomite", "vôi", "phân hữu cơ", "phân lân"):
        if cue in q_norm:
            _add(cue)
            _expand_family(cue)
    return pats


def _extract_query_soil_cues(query: str) -> tuple[list[str], list[str]]:
    """Return (exact_asked_cues, fallback_soil_cues) normalized."""
    qn = norm_vi_key(query or "")
    exact: list[str] = []
    for cue in ("phèn", "chua", "mặn", "cải tạo đất", "xử lý đất", "nâng ph", "tơi xốp"):
        if cue in qn:
            exact.append(cue)
    if not exact:
        exact = ["cải tạo đất"]
    fallback = list(dict.fromkeys([*exact, "phèn", "chua", "cải tạo đất", "nâng ph", "rửa mặn", "đất mặn"]))
    return exact, fallback


def _sentence_token_set(text: str) -> set[str]:
    return {t for t in re.findall(r"\w+", norm_vi_key(text)) if len(t) >= 2}


def _clean_crop_label(page_title: str, subject_name: str = "") -> str:
    sn = str(subject_name or "").strip()
    if sn:
        return sn
    pt = str(page_title or "").strip()
    if not pt:
        return ""
    pt_n = norm_vi_key(pt)
    if pt_n in {"cải tạo đất", "main page", "trang chính"}:
        return ""
    stripped = _CROP_TITLE_PREFIX_RE.sub("", pt).strip()
    if not stripped or len(stripped) > 35:
        return ""
    return stripped[0].upper() + stripped[1:]


def _clean_sentence(text: str) -> str:
    s = re.sub(r"\s+", " ", str(text or "").strip())
    s = re.sub(r"^\s*[-*•]+\s*", "", s)
    s = re.sub(r"^\s*lưu\s+ý\s*:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*[,;:]\s*$", "", s).strip()
    if s and s[-1] not in ".!?":
        s += "."
    if s:
        s = s[0].upper() + s[1:]
    return s


def _split_clean_sentences(text: str) -> list[str]:
    out: list[str] = []
    for part in _SENT_SPLIT_RE.split(str(text or "")):
        p = re.sub(r"\s+", " ", part.strip())
        if not p or len(p) < 18 or len(p) > 360:
            continue
        if "|" in p:
            continue
        if _RAW_LABEL_PREFIX_RE.match(p) or _TABLE_KV_ONLY_RE.match(p):
            continue
        if p.endswith(":") and len(p.split()) <= 10:
            continue
        out.append(p)
    return out


def _matches_any_cue(norm_text: str, cues: list[str]) -> bool:
    for c in cues:
        if c in {"phèn", "chua", "mặn"}:
            if re.search(rf"(?<!\w){re.escape(c)}(?!\w)", norm_text):
                return True
        elif c in norm_text:
            return True
    return False


def build_soil_amendment_answer(
    query: str,
    *,
    entities: list[dict[str, Any]] | None = None,
    facts: list[dict[str, Any]] | None = None,
    text_units: list[dict[str, Any]] | None = None,
    local_index: Any = None,
) -> dict[str, Any] | None:
    """Synthesize concise, sentence-filtered soil-amendment guidance with strict citation alignment."""
    if not has_soil_amendment_intent(query):
        return None
    mat_pats = extract_material_search_patterns(query, entities)
    if not mat_pats:
        return None
    exact_cues, soil_cues = _extract_query_soil_cues(query)
    q_norm = norm_vi_key(query or "")

    # Gather non-quarantined candidate sentences from text_units + local_index + BuocCanhTac facts.
    unit_by_id: dict[str, dict[str, Any]] = {}
    cand_units: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    for src_u in (*(text_units or ()), *(getattr(local_index, "text_units", None) or ())):
        if not isinstance(src_u, dict):
            continue
        uid = str(src_u.get("unit_id") or "").strip()
        if not uid or uid in seen_uids:
            continue
        if (
            bool(src_u.get("source_quarantined"))
            or bool(src_u.get("is_reference_section"))
            or bool(src_u.get("exclude_from_retrieval"))
            or str(src_u.get("page_type") or "").strip().lower() in _EXCLUDED_PAGE_TYPES
        ):
            continue
        seen_uids.add(uid)
        unit_by_id[uid] = src_u
        cand_units.append(src_u)

    cand_facts: list[dict[str, Any]] = []
    seen_fids: set[str] = set()
    for src_f in (*(facts or ()), *(getattr(local_index, "facts", None) or ())):
        if not isinstance(src_f, dict):
            continue
        if str(src_f.get("fact_type") or "") != "BuocCanhTac":
            continue
        if bool(src_f.get("source_quarantined")) or bool(src_f.get("ocr_temp_suspect")):
            continue
        fid = str(src_f.get("fact_id") or "").strip()
        if fid and fid in seen_fids:
            continue
        if fid:
            seen_fids.add(fid)
        cand_facts.append(src_f)

    scored_items: list[tuple[float, str, str, str, str, str]] = []
    # Tuple: (score, sentence, crop_label, unit_id, page_title, raw_snippet)

    def _score_sentence(sent: str, crop_lbl: str, *, from_unit: bool) -> float | None:
        if not any(mp.search(sent) for mp in mat_pats):
            return None
        sn = norm_vi_key(sent)
        if not _matches_any_cue(sn, soil_cues):
            return None
        if any(bad in sn for bad in ("thuốc trừ sâu", "diệt sâu", "rụng do ", "nguyên nhân:")) and not any(
            ec in sn for ec in ("khử phèn", "rửa mặn", "cải tạo đất", "nâng ph", "giảm chua", "bón vôi", "bón bổ sung")
        ):
            # Keep only if sentence explicitly describes soil-amendment action rather than pest symptom bullets.
            return None
        score = 0.0
        exact_hits = sum(1 for c in exact_cues if _matches_any_cue(sn, [c]))
        score += 4.0 * exact_hits if exact_hits else 1.0
        effect_hits = sum(1 for ec in _SOIL_EFFECT_CUES if ec in sn)
        if effect_hits:
            score += 3.5 + min(2.0, 0.8 * (effect_hits - 1))
        if any(pv in sn for pv in ("để ", "nhằm ", "giúp ", "hiệu quả", "tăng hiệu quả")):
            score += 1.2
        if any(mc in sn for mc in _SOIL_METHOD_CUES):
            score += 1.5
        # Prefer sentences matching the exact material surface asked in the query.
        if "dolomite" in q_norm and "dolomite" in sn:
            score += 4.5
        elif (
            ("vôi bột" in q_norm and "vôi bột" in sn)
            or ("phân lân" in q_norm and ("lân nung chảy" in sn or "phân lân" in sn))
            or ("phân hữu cơ" in q_norm and "phân hữu cơ" in sn)
        ):
            score += 2.0
        # Avoid mixing pure calcium-oxide/lime with unrelated fertilizers unless asked.
        if (
            ("vôi" in q_norm or _CAO_SYMBOL_RE.search(query or ""))
            and not any(w in q_norm for w in ("phân lân", "phân hữu cơ"))
            and ("vôi" in sn or _CAO_SYMBOL_RE.search(sent) or "dolomite" in sn)
        ):
            score += 1.0
        # Penalize overly dense multi-input NPK recipes when user asks "tác dụng gì".
        if "tác dụng" in q_norm and sn.count(",") >= 4 and not effect_hits:
            score -= 1.8
        # Slight penalty when a sentence mentions pest/disease control alongside liming.
        if any(pc in sn for pc in ("thuốc trừ sâu", "mầm bệnh", "sát trùng")):
            score -= 0.4
        if crop_lbl:
            score += 0.25
        if from_unit:
            score += 0.15
        return round(score, 4)

    for u in cand_units:
        uid = str(u.get("unit_id") or "")
        pt = str(u.get("page_title") or "")
        crop_lbl = _clean_crop_label(pt)
        for sent in _split_clean_sentences(str(u.get("clean_text") or "")):
            sc = _score_sentence(sent, crop_lbl, from_unit=True)
            if sc is None:
                continue
            scored_items.append((sc, _clean_sentence(sent), crop_lbl, uid, pt, sent))

    for f in cand_facts:
        summary = str(f.get("summary") or f.get("quote") or "").strip()
        if not summary:
            continue
        ev_list = [ev for ev in (f.get("evidence") or ()) if isinstance(ev, dict) and ev.get("unit_id")]
        uid = str(ev_list[0]["unit_id"]) if ev_list else ""
        pt = str(ev_list[0].get("page_title") or "") if ev_list else ""
        if uid and uid not in unit_by_id:
            continue
        crop_lbl = _clean_crop_label(pt, str(f.get("subject_name") or ""))
        for sent in _split_clean_sentences(summary):
            sc = _score_sentence(sent, crop_lbl, from_unit=False)
            if sc is None:
                continue
            scored_items.append((sc, _clean_sentence(sent), crop_lbl, uid, pt, sent))

    if not scored_items:
        return None

    scored_items.sort(key=lambda it: (-it[0], len(it[1]), it[3]))

    # Keep top distinct sentences (max 1 per crop until diversity cap of 3 crops reached, max 4 total).
    chosen: list[tuple[float, str, str, str, str, str]] = []
    chosen_toks: list[set[str]] = []
    crop_counts: dict[str, int] = {}
    for item in scored_items:
        _sc, sent, crop_lbl, uid, _pt, _raw = item
        stoks = _sentence_token_set(sent)
        if not stoks:
            continue
        if any(len(stoks & prev) / max(1, min(len(stoks), len(prev))) >= 0.65 for prev in chosen_toks):
            continue
        ck = norm_vi_key(crop_lbl) if crop_lbl else ""
        if ck and crop_counts.get(ck, 0) >= 1 and len(crop_counts) < 3:
            continue
        if ck and crop_counts.get(ck, 0) >= 2:
            continue
        chosen.append(item)
        chosen_toks.append(stoks)
        if ck:
            crop_counts[ck] = crop_counts.get(ck, 0) + 1
        if len(chosen) >= 4:
            break

    # If still fewer than 2 items because of per-crop diversity, allow second sentence from same crop.
    if len(chosen) < 2:
        for item in scored_items:
            if item in chosen:
                continue
            _sc, sent, crop_lbl, uid, _pt, _raw = item
            stoks = _sentence_token_set(sent)
            if any(len(stoks & prev) / max(1, min(len(stoks), len(prev))) >= 0.65 for prev in chosen_toks):
                continue
            chosen.append(item)
            chosen_toks.append(stoks)
            if len(chosen) >= 3:
                break

    if not chosen:
        return None

    # Build clean paragraphs attributed by crop where known, keeping exact source units aligned.
    paras: list[str] = []
    specs: list[dict[str, str]] = []
    used_uids: list[str] = []
    for _sc, sent, crop_lbl, uid, _pt, _raw in chosen:
        display_sent = sent
        if crop_lbl and norm_vi_key(crop_lbl) not in norm_vi_key(sent):
            body = sent[0].lower() + sent[1:] if len(sent) > 1 else sent.lower()
            if re.match(r"^(?:đất|khi|nếu|đối với|trước|có thể|cần|bón|vùng|những|trong)\b", body, re.IGNORECASE):
                display_sent = f"Trên {crop_lbl}: {sent}"
            else:
                display_sent = f"Trên {crop_lbl}, {body}"
        paras.append(display_sent)
        specs.append({
            "subject": crop_lbl or "Cải tạo đất",
            "label": "Cải tạo đất & bón vật tư",
            "value": sent.rstrip("."),
        })
        if uid and uid not in used_uids:
            used_uids.append(uid)

    source_units: list[dict[str, Any]] = []
    for idx_u, uid in enumerate(used_uids):
        base_u = unit_by_id.get(uid)
        if not base_u:
            continue
        matched_quotes = [raw for _sc, _s, _c, u_id, _p, raw in chosen if u_id == uid]
        source_units.append({
            **base_u,
            "unit_id": uid,
            "page_title": str(base_u.get("page_title") or ""),
            "clean_text": str(base_u.get("clean_text") or ""),
            "quotes": matched_quotes,
            "score": round(1.0 - idx_u * 0.05, 4),
        })

    used_uid_set = set(used_uids)
    source_facts = [
        f for f in cand_facts
        if any(
            isinstance(ev, dict) and str(ev.get("unit_id") or "") in used_uid_set
            for ev in (f.get("evidence") or ())
        )
    ]

    return {
        "summary_paragraphs": paras[:3],
        "key_specs": specs[:3],
        "source_units": source_units,
        "source_facts": source_facts[:8],
    }
