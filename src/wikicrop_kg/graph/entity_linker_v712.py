"""Shared, data-independent entity linking guards for retrieval v7.12."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections.abc import Iterable
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

_VI_LEXICON_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "vi_normalization_lexicon.json"

_TRADEMARK_RE = re.compile(r"(?:\u00ae|\u2122|TM)", re.IGNORECASE)
_GENERIC_PEST = frozenset({"ray", "rep", "bo", "sau", "nam", "co", "con trung"})
_CHEMICAL_CONTEXT_RE = re.compile(
    r"\b(?:hoa chat|hoat chat|thuoc|bvtv|phun|bon|ham luong|thanh phan|phan bon|nong do)\b",
    re.IGNORECASE,
)
_LEGALITY_RE = re.compile(r"\b(?:cam|bi cam|hop phap|duoc phep|quy dinh|thong tu|dang ky)\b", re.IGNORECASE)
_FUZZY_STOPWORDS = frozenset({
    "trong", "cung", "cho", "cua", "voi", "tren", "duoi", "nao", "gi", "nhu",
    "khi", "nen", "can", "duoc", "khong", "la", "va", "hay", "hoac", "co",
    "mot", "cac", "nhung", "tu", "den", "bi", "do", "tai", "theo", "ve",
    "de", "nay", "kia", "cap", "san", "nam", "cay", "giong", "benh", "sau",
    "thuoc", "phan", "nuoc", "dat", "hoa", "qua", "trai", "hat", "than",
})


def fold_text(value: str) -> str:
    text = str(value or "").replace("\u0111", "d").replace("\u0110", "D")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", text).strip().lower()


def _fold_preserve_len(value: str) -> str:
    """Fold Vietnamese diacritics keeping 1:1 character offsets with NFC input."""
    text = unicodedata.normalize("NFC", str(value or "").lower())
    out_chars: list[str] = []
    for ch in text:
        if ch in {"\u0111", "\u0110"}:
            out_chars.append("d")
        else:
            decomp = unicodedata.normalize("NFD", ch)
            base = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
            out_chars.append(base[:1] if base else ch)
    return "".join(out_chars)


def _fold_code_d_stroke_inline(text: str) -> str:
    if not text or not any(ch.isdigit() for ch in text):
        return text
    return re.sub(
        r"\b[^\W_]*\d[^\W_]*\b",
        lambda m: m.group(0).replace("đ", "d").replace("Đ", "D"),
        text,
        flags=re.UNICODE,
    )


def damerau_levenshtein(a: str, b: str, max_dist: int = 2) -> int:
    """Bounded optimal string alignment (Damerau-Levenshtein) distance."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2: list[int] | None = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        curr = [i] + [0] * lb
        row_min = i
        ai = a[i - 1]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            cost = 0 if ai == bj else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == bj and prev2 is not None:
                val = min(val, prev2[j - 2] + 1)
            curr[j] = val
            row_min = min(row_min, val)
        if row_min > max_dist:
            return max_dist + 1
        prev2 = prev
        prev = curr
    return prev[lb]


def build_flexible_alnum_pattern(surface_norm: str) -> str | None:
    """Build regex allowing optional space/hyphen across letter<->digit boundaries for code surfaces."""
    sn = str(surface_norm or "").strip().lower()
    if not sn or not any(ch.isdigit() for ch in sn):
        return None
    sn_fold = _fold_code_d_stroke_inline(sn)
    # Also fold đ/Đ on tokens adjacent to a digit (e.g. "đt 12" -> "dt 12")
    raw_words = re.split(r"[\s\-]+", sn_fold)
    if not raw_words or all(not w for w in raw_words):
        return None
    folded_words: list[str] = []
    for idx_w, w in enumerate(raw_words):
        if not w:
            continue
        adj_digit = (
            any(ch.isdigit() for ch in w)
            or (idx_w + 1 < len(raw_words) and any(ch.isdigit() for ch in raw_words[idx_w + 1]))
            or (idx_w > 0 and any(ch.isdigit() for ch in raw_words[idx_w - 1]))
        )
        if adj_digit and re.fullmatch(r"[a-zđ0-9]+", w):
            w = w.replace("đ", "d")
        folded_words.append(w)
    if not folded_words:
        return None
    # Split each word into letter/digit runs (preserving non-ascii tokens as literal words)
    word_pats: list[tuple[str, bool]] = []
    for w in folded_words:
        if any(ch.isdigit() for ch in w) and re.fullmatch(r"[a-z0-9]+", w):
            runs = re.findall(r"[a-z]+|\d+", w)
            word_pats.append((r"[\s\-]*".join(re.escape(r) for r in runs), bool(runs and runs[-1].isdigit())))
        else:
            word_pats.append((re.escape(w), w.isdigit()))
    out_parts: list[str] = [word_pats[0][0]]
    for i in range(1, len(word_pats)):
        prev_w = folded_words[i - 1]
        cur_w = folded_words[i]
        # Allow zero space across letter<->digit word boundaries (e.g. "st 24" <-> "st24", "60 ec" <-> "60ec")
        if (prev_w.isalpha() and cur_w.isdigit() and len(prev_w) <= 5) or (
            prev_w.isdigit() and cur_w.isalpha() and len(cur_w) <= 4
        ) or (
            prev_w.isalpha() and cur_w[0:1].isdigit() and len(prev_w) <= 4
        ):
            out_parts.append(r"[\s\-]*")
        else:
            out_parts.append(r"[\s\-]+")
        out_parts.append(word_pats[i][0])
    return "".join(out_parts)


def match_flexible_alnum_code(surface_norm: str, hay_norm: str) -> tuple[int, int] | None:
    """Match an alphanumeric cultivar/product code flexibly across spaces/hyphens/đ-stroke with digit-lock."""
    pat = build_flexible_alnum_pattern(surface_norm)
    if not pat or not hay_norm:
        return None
    hay_low = str(hay_norm).lower()
    # Fold đ->d strictly on code tokens and short alpha prefixes immediately before a digit (đt/đx/đh/đ...)
    hay_fold = re.sub(
        r"\b[a-zđ]{1,5}(?=[\s\-]*\d)|[^\W_]*\d[^\W_]*",
        lambda m: m.group(0).replace("đ", "d").replace("Đ", "D"),
        hay_low,
        flags=re.UNICODE,
    )
    for m in re.finditer(rf"(?<!\w){pat}(?!\w)", hay_fold):
        span_txt = hay_low[m.start():m.end()]
        if digits_match(span_txt, surface_norm):
            return m.start(), m.end()
    return None


def extract_joined_code_tokens(text: str) -> set[str]:
    """Extract joined alphanumeric tokens from spaced/hyphenated codes (e.g. 'st 24' -> {'st24'})."""
    s = str(text or "").lower()
    if not s or not any(ch.isdigit() for ch in s):
        return set()
    out: set[str] = set()
    for m in re.finditer(r"(?<![^\W_])([a-zđ]{1,5})[\s\-]+(\d{1,5}[a-z0-9]*)(?![^\W_])", s, flags=re.UNICODE):
        pref, num = m.group(1), m.group(2)
        pref_f = pref.replace("đ", "d")
        out.add(f"{pref}{num}")
        out.add(f"{pref_f}{num}")
    for m in re.finditer(r"(?<![^\W_])(\d{1,4})[\s\-]+([a-z]{1,4})(?![^\W_])", s, flags=re.UNICODE):
        out.add(f"{m.group(1)}{m.group(2)}")
    for m in re.finditer(r"(?<![^\W_])([a-zđ]{1,5}\d{1,5}[a-z0-9]*)(?![^\W_])", s, flags=re.UNICODE):
        tok = m.group(1)
        out.add(tok)
        out.add(tok.replace("đ", "d"))
    return out


def match_unaccented_window(surface_norm: str, q_norm: str) -> tuple[int, int] | None:
    """Match a multi-word or code surface against an unaccented window of `q_norm` without blurring accented pairs."""
    sn = unicodedata.normalize("NFC", str(surface_norm or "").strip().lower())
    qn = unicodedata.normalize("NFC", str(q_norm or "").lower())
    if not sn or not qn:
        return None
    sn_fold = fold_text(sn)
    has_digit = any(ch.isdigit() for ch in sn)
    if len(sn_fold.split()) < 2 and not (has_digit and len(sn_fold) >= 4):
        return None
    qn_fold = _fold_preserve_len(qn)
    if len(qn_fold) != len(qn):
        return None
    # Try literal folded regex first
    candidates: list[re.Match[str]] = list(re.finditer(rf"(?<!\w){re.escape(sn_fold)}(?!\w)", qn_fold))
    if not candidates and has_digit:
        flex_pat = build_flexible_alnum_pattern(sn_fold)
        if flex_pat:
            candidates = list(re.finditer(rf"(?<!\w){flex_pat}(?!\w)", qn_fold))
    for m in candidates:
        st, en = m.start(), m.end()
        raw_win = qn[st:en]
        if has_digit and not digits_match(raw_win, sn):
            continue
        # Only allow folded match if the query window is ASCII/unaccented OR every accented query token matches exactly
        if raw_win == _fold_preserve_len(raw_win):
            return st, en
        raw_toks = re.findall(r"[^\W_]+", raw_win, re.UNICODE)
        sn_toks = re.findall(r"[^\W_]+", sn, re.UNICODE)
        if len(raw_toks) == len(sn_toks) and all(
            (rt == _fold_preserve_len(rt)) or (rt == st_tok)
            for rt, st_tok in zip(raw_toks, sn_toks, strict=True)
        ):
            return st, en
    return None


def fuzzy_match_single_word_entity(
    query: str,
    entity: dict[str, Any],
) -> tuple[str, int, str] | None:
    """Safe typo matching for single-word technical/chemical/pest/crop names (>= 6 ASCII chars, DL <= 1)."""
    q_low = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(query or "").strip().lower()))
    if not q_low:
        return None
    q_toks = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", q_low, re.UNICODE)]
    raw_surfs = [
        str(entity.get("ten") or entity.get("ten_chinh") or "").strip(),
        *(str(a or "").strip() for a in (entity.get("cach_goi") or entity.get("aliases") or [])),
    ]
    best: tuple[float, int, str, int, str] | None = None
    for raw_sf in raw_surfs:
        sf_low = unicodedata.normalize("NFC", raw_sf.lower())
        if not sf_low or " " in sf_low:
            continue
        sf_fold = fold_text(sf_low)
        if not allow_single_word_fuzzy(sf_fold) or sf_fold in _FUZZY_STOPWORDS:
            continue
        max_d = 2 if len(sf_fold) >= 10 else 1
        for tok_raw, st, _en in q_toks:
            tok_fold = fold_text(tok_raw)
            if not allow_single_word_fuzzy(tok_fold) or tok_fold in _FUZZY_STOPWORDS:
                continue
            if (any(ch.isdigit() for ch in tok_raw) or any(ch.isdigit() for ch in sf_low)) and not digits_match(tok_raw, sf_low):
                continue
            dist = damerau_levenshtein(tok_fold, sf_fold, max_dist=max_d)
            if dist == 0 or dist > max_d:
                continue
            ratio = SequenceMatcher(None, tok_fold, sf_fold).ratio()
            if ratio < 0.84:
                continue
            # If the query token carries Vietnamese diacritics, also avoid blurring short diacritic contrasts
            if tok_raw != _fold_preserve_len(tok_raw) and SequenceMatcher(None, tok_raw, sf_low).ratio() < 0.78:
                continue
            cand = (ratio, -dist, tok_raw, st, sf_low)
            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                best = cand
    if best is None:
        return None
    return best[2], best[3], best[4]


def normalize_entity_surface(value: str) -> str:
    """Normalize cultivar spacing and trademark marks for matching only."""
    text = _TRADEMARK_RE.sub("", fold_text(value))
    return re.sub(r"(?<=[a-z])\s+(?=\d)|(?<=\d)\s+(?=[a-z])", "", text)


def digits_match(token_a: str, token_b: str) -> bool:
    """Digit-lock alphanumeric token pairs; non-code tokens trivially match."""
    da = "".join(re.findall(r"\d", token_a))
    db = "".join(re.findall(r"\d", token_b))
    return da == db


def allow_single_word_fuzzy(token: str) -> bool:
    return len(re.sub(r"\W", "", token)) >= 6


def is_chemical_legality_query(query: str) -> bool:
    q = fold_text(query)
    if not _LEGALITY_RE.search(q):
        return False
    if re.search(r"\b(?:thuoc|bvtv|hoa chat|hoat chat|endosulfan|chlorpyrifos)\b", q):
        return True
    try:
        from wikicrop_kg.verify.pesticide_safety_gate import detect_banned_bvtv_materials

        return bool(detect_banned_bvtv_materials(query))
    except ImportError:
        return False


def is_chemical_cao_reference(query: str) -> bool:
    raw = str(query or "")
    return bool(_CHEMICAL_CONTEXT_RE.search(fold_text(raw)) or re.search(r"(?<![A-Za-z])CaO(?![A-Za-z])", raw))


_SHORT_CHEM_ELEMENT_SYMS = frozenset({
    "ca", "bo", "cu", "zn", "fe", "mn", "mg", "na", "cl", "s", "p", "k", "n", "b",
})
_CAM_CITRUS_LEFT_RE = re.compile(r"(?:^|\b)(?:cay|tren|cho|vuon|bon\s+goc\s+cho\s+cay)\s*$")
_CAM_CITRUS_RIGHT_RE = re.compile(
    r"^(?:sanh|mat|xoan|canh|vinh|cao\s+phong|bu|duong|quyt|chanh|buoi)\b"
)
_CAM_LEGALITY_LEFT_RE = re.compile(r"(?:^|\b)(?:bi|co\s+bi|da\s+bi|thuoc|co|danh\s+muc)\s*$")
_CAM_LEGALITY_RIGHT_RE = re.compile(r"^(?:su\s+dung|phun|luu\s+hanh)\b")
_TROPICAL_FRUIT_EXPLICIT_RE = re.compile(r"(?<!\w)cay\s+an\s+qua\s+nhiet\s+doi(?!\w)")


@lru_cache(maxsize=1)
def _load_citrus_group_cues() -> tuple[str, ...]:
    """Load folded citrus group cue phrases from vi_normalization_lexicon.json."""
    if not _VI_LEXICON_PATH.is_file():
        return ()
    try:
        payload = json.loads(_VI_LEXICON_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning("Could not load citrus_group_cues: %s", exc)
        return ()
    if not isinstance(payload, dict):
        return ()
    raw_cues = payload.get("citrus_group_cues")
    items: list[Any] = []
    if isinstance(raw_cues, list):
        items = raw_cues
    elif isinstance(raw_cues, dict):
        for val in raw_cues.values():
            if isinstance(val, list):
                items.extend(val)
            elif isinstance(val, str):
                items.append(val)
    seen: list[str] = []
    for raw in items:
        cue = fold_text(str(raw or ""))
        if cue and cue not in seen:
            seen.append(cue)
    return tuple(seen)


def is_citrus_group_query(query: str) -> bool:
    """Return True when the query references citrus/Rutaceae groups via lexicon cues."""
    q_fold = fold_text(query)
    if not q_fold:
        return False
    return any(re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", q_fold) for cue in _load_citrus_group_cues())


def _is_legality_cam_only_query(query: str) -> bool:
    """Return True iff folded 'cam' appears in query and every occurrence is a legality verb/phrase."""
    q_nfc = unicodedata.normalize("NFC", str(query or "")).lower()
    cam_hits: list[tuple[str, str, str]] = []
    for m in re.finditer(r"(?<![^\W_])([^\W_]+)(?![^\W_])", q_nfc, flags=re.UNICODE):
        raw_tok = m.group(1)
        if fold_text(raw_tok) == "cam":
            left_ctx = fold_text(q_nfc[: m.start()])
            right_ctx = fold_text(q_nfc[m.end() :])
            cam_hits.append((raw_tok, left_ctx, right_ctx))
    if not cam_hits:
        return False
    for raw_tok, left_ctx, right_ctx in cam_hits:
        is_citrus = raw_tok == "cam" and (
            bool(_CAM_CITRUS_LEFT_RE.search(left_ctx))
            or bool(_CAM_CITRUS_RIGHT_RE.match(right_ctx))
        )
        if is_citrus:
            return False
        is_legality = raw_tok == "cấm" or (
            raw_tok == "cam"
            and (
                bool(_CAM_LEGALITY_LEFT_RE.search(left_ctx))
                or bool(_CAM_LEGALITY_RIGHT_RE.match(right_ctx))
            )
        )
        if not is_legality:
            return False
    return True


def should_block_ambiguous_short_entity(entity: dict[str, Any], query: str) -> bool:
    key = str(entity.get("key") or entity.get("entity_key") or "").casefold()
    label = str(entity.get("sub_label") or entity.get("label") or "")
    raw_name = str(entity.get("ten") or entity.get("name") or "").strip()
    name = fold_text(raw_name)
    if (key == "caytrong:cam" or (label == "CayTrong" and name == "cam")) and _is_legality_cam_only_query(query):
        return True
    if (
        (key == "nhomcay:cay_an_qua_nhiet_doi" or (label == "NhomCay" and name == "cay an qua nhiet doi"))
        and is_citrus_group_query(query)
        and not _TROPICAL_FRUIT_EXPLICIT_RE.search(fold_text(query))
    ):
        return True
    if key in {"hoatchatduongchat:cao", "hoatchatduongchat:calcium_oxide"}:
        return not is_chemical_cao_reference(query)
    if label == "HoatChatDuongChat" and name in _SHORT_CHEM_ELEMENT_SYMS:
        q_raw = str(query or "")
        q_fold = fold_text(q_raw)
        has_chem_ctx = bool(_CHEMICAL_CONTEXT_RE.search(q_fold))
        has_case_sym = bool(
            re.search(rf"(?<![A-Za-zÀ-ỹĐđ]){re.escape(raw_name)}(?![A-Za-zÀ-ỹĐđ])", q_raw)
            and any(ch.isupper() for ch in raw_name)
        )
        if not has_chem_ctx and not has_case_sym:
            return True
    if label == "PhanNhomGiong" and name in {"lun", "cao"}:
        q = fold_text(query)
        if re.search(r"(?<!\w)(?:benh|sau)\s+(?:vang\s+lun|lun\s+xoan\s+la|lun\s+soc\s+den)(?!\w)", q):
            return True
    return label == "SanPhamVatTu" and name in {"giong", "cay", "hat", "la", "qua", "cu", "re", "than", "hoa", "dat", "nuoc"}


def post_filter_linked_entities(entities: Iterable[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    items = [e for e in entities if isinstance(e, dict) and not should_block_ambiguous_short_entity(e, query)]
    return prune_generic_pest_entities(items, query)


def prune_generic_pest_entities(entities: Iterable[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Drop generic SauBenh umbrella hits when a specific pest/disease is anchored."""
    items = list(entities)
    specific = [e for e in items if str(e.get("sub_label") or e.get("label") or "") == "SauBenh"
                and fold_text(str(e.get("ten") or "")) not in _GENERIC_PEST]
    if not specific:
        return items
    q = fold_text(query)
    has_specific_context = any(
        any(len(t) >= 4 and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", q) for t in fold_text(str(e.get("ten") or "")).split())
        for e in specific
    )
    if not has_specific_context:
        return items
    return [e for e in items if not (str(e.get("sub_label") or e.get("label") or "") == "SauBenh"
        and fold_text(str(e.get("ten") or "")) in _GENERIC_PEST)]
