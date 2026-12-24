"""Tiền xử lý tất định tiếng Việt cho AI Local: giải mã Telex an toàn & khôi phục dấu theo từ điển KG."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

_VI_LEXICON_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "vi_normalization_lexicon.json"


@lru_cache(maxsize=1)
def load_vi_normalization_lexicon() -> dict[str, Any]:
    """Load versioned Vietnamese agronomic normalization lexicons from ontology JSON."""
    if not _VI_LEXICON_PATH.is_file():
        return {}
    try:
        payload = json.loads(_VI_LEXICON_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


_LEXICON = load_vi_normalization_lexicon()

# Loaded dynamically from data/ontology/vi_normalization_lexicon.json
_CORE_DOMAIN_PHRASES: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON.get("core_domain_phrases") or {}).items()
}
_TELEX_COMMON_WORDS: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON.get("telex_common_words") or {}).items()
}
_TONE_ORTHO_PAIRS: tuple[tuple[str, str], ...] = tuple(
    (str(pair[0]), str(pair[1]))
    for pair in (_LEXICON.get("tone_orthography_map") or [])
    if isinstance(pair, list) and len(pair) == 2
)
_BN_UNIT_ACCENTS: dict[str, str] = {
    str(k): str(v) for k, v in (_LEXICON.get("bn_unit_accents") or {}).items()
}

_TELEX_CUE_RE = re.compile(
    r"(?:^dd|aa|ee|oo|aw|ow|uw|[aeiouy][sfrxj]$|[aeiouy][a-z]{0,2}[sfrxj]$)",
    re.IGNORECASE,
)
_VOWEL_BASE_MAP: dict[str, str] = {
    "aa": "â",
    "ee": "ê",
    "oo": "ô",
    "aw": "ă",
    "ow": "ơ",
    "uw": "ư",
    "uow": "ươ",
    "uu": "ú",
}
_TONE_TABLE: dict[str, dict[str, str]] = {
    "a": {"s": "á", "f": "à", "r": "ả", "x": "ã", "j": "ạ"},
    "ă": {"s": "ắ", "f": "ằ", "r": "ẳ", "x": "ẵ", "j": "ặ"},
    "â": {"s": "ấ", "f": "ầ", "r": "ẩ", "x": "ẫ", "j": "ậ"},
    "e": {"s": "é", "f": "è", "r": "ẻ", "x": "ẽ", "j": "ẹ"},
    "ê": {"s": "ế", "f": "ề", "r": "ể", "x": "ễ", "j": "ệ"},
    "i": {"s": "í", "f": "ì", "r": "ỉ", "x": "ĩ", "j": "ị"},
    "o": {"s": "ó", "f": "ò", "r": "ỏ", "x": "õ", "j": "ọ"},
    "ô": {"s": "ố", "f": "ồ", "r": "ổ", "x": "ỗ", "j": "ộ"},
    "ơ": {"s": "ớ", "f": "ờ", "r": "ở", "x": "ỡ", "j": "ợ"},
    "u": {"s": "ú", "f": "ù", "r": "ủ", "x": "ũ", "j": "ụ"},
    "ư": {"s": "ứ", "f": "ừ", "r": "ử", "x": "ữ", "j": "ự"},
    "y": {"s": "ý", "f": "ỳ", "r": "ỷ", "x": "ỹ", "j": "ỵ"},
}
_NON_TELEX_WORDS: frozenset[str] = frozenset(
    str(w).lower() for w in (_LEXICON.get("non_telex_words") or [])
)


def normalize_vi_tone_placement(text: str) -> str:
    """Normalize old vs. new Vietnamese tone placement on open syllables (hoá->hóa, thuỷ->thủy).

    Preserves cultivar codes (ST24/CK92-D11), closed/diphthong syllables (loại/ngoài/hoạt), and 'qu' digraphs (quý).
    """
    if not text or not _TONE_ORTHO_PAIRS:
        return text or ""
    tokens = unicodedata.normalize("NFC", text).split(" ")
    out: list[str] = []
    for tok in tokens:
        if not tok or any(ch.isdigit() for ch in tok) or "-" in tok:
            out.append(tok)
            continue
        m = re.match(r"^([^\wÀ-ỹĐđ]*)([\wÀ-ỹĐđ]+)([^\wÀ-ỹĐđ]*)$", tok)
        if not m:
            out.append(tok)
            continue
        lead, core, trail = m.groups()
        core_low = core.lower()
        updated = core
        for src, dst in _TONE_ORTHO_PAIRS:
            if not core_low.endswith(src):
                continue
            prefix_low = core_low[: -len(src)]
            # Never split 'qu' consonant digraph (e.g. 'quý' must stay 'quý', never 'qúy')
            if src.startswith("u") and prefix_low.endswith("q"):
                continue
            head = core[: -len(src)]
            tail_orig = core[-len(src) :]
            if tail_orig.isupper():
                tail_new = dst.upper()
            elif tail_orig[0].isupper():
                tail_new = dst[0].upper() + dst[1:]
            else:
                tail_new = dst
            updated = head + tail_new
            break
        out.append(f"{lead}{updated}{trail}")
    return " ".join(out)


def _strip_accents_plain(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _apply_tone(syllable: str, tone: str) -> str:
    """Place Vietnamese tone mark onto the canonical vowel in `syllable`."""
    vowels = [(i, ch) for i, ch in enumerate(syllable) if ch in _TONE_TABLE]
    if not vowels:
        return syllable
    # Prefer modified vowel (ê, ơ, ô, â, ă, ư)
    for i, ch in vowels:
        if ch in {"ê", "ơ", "ô", "â", "ă", "ư"} and tone in _TONE_TABLE[ch]:
            return syllable[:i] + _TONE_TABLE[ch][tone] + syllable[i + 1 :]
    if len(vowels) == 1:
        i, ch = vowels[0]
        return syllable[:i] + _TONE_TABLE[ch][tone] + syllable[i + 1 :]
    # Skip leading 'u' in 'qu' or 'i' in 'gi'
    filtered = [
        (i, ch)
        for i, ch in vowels
        if not (i == 1 and ch == "u" and syllable[0] == "q")
        and not (i == 1 and ch == "i" and syllable[0] == "g" and len(vowels) > 1)
    ]
    target_i, target_ch = (filtered[0] if len(filtered) == 1 else (filtered[-2] if syllable[-1] in "aeiouy" and len(filtered) >= 2 else filtered[-1]))
    return syllable[:target_i] + _TONE_TABLE[target_ch][tone] + syllable[target_i + 1 :]


def _decode_telex_token(tok: str) -> str:
    """Safely decode a single Vietnamese Telex token without corrupting codes/scientific names/English."""
    if not tok or not tok.isalpha() or len(tok) < 2 or len(tok) > 9:
        return tok
    if any(ord(c) > 127 for c in tok):
        return tok
    low = tok.lower()
    if low in _TELEX_COMMON_WORDS:
        return _TELEX_COMMON_WORDS[low]
    if low in _NON_TELEX_WORDS:
        return tok
    if not _TELEX_CUE_RE.search(low):
        return tok
    # Avoid touching words with consonants/digraphs typical of Latin/English/pesticide names
    if any(ch in low for ch in ("z", "w")) and not re.search(r"[aou]w", low):
        return tok
    if "f" in low and not low.endswith("f"):
        return tok
    if "j" in low and not low.endswith("j"):
        return tok
    if "s" in low and not low.endswith("s") and not low.startswith("s"):
        return tok
    if re.search(
        r"(?:ae|oe|ps|cs|st|ct|pt|rt|nt|lt|sp|sc|pr|br|cr|dr|fr|gr|pl|bl|cl|fl|gl|kl|sl|sm|sn|sw|tw|wr|rh|sh|ck|tz|zz|ll|ss|tt|rr|nn|mm|pp|cc|dd$)",
        low,
    ):
        return tok

    work = low
    tone = ""
    if work.endswith(("s", "f", "r", "x", "j")) and len(work) >= 3:
        tone = work[-1]
        work = work[:-1]
    if work.startswith("dd"):
        work = "đ" + work[2:]
    for pat, rep in _VOWEL_BASE_MAP.items():
        if pat in work:
            work = work.replace(pat, rep, 1)
    if tone:
        work = _apply_tone(work, tone)
    # Only accept if decoding actually changed the string to valid Vietnamese
    return work if work != low else tok


def normalize_vietnamese_input(
    query: str,
    entity_accent_map: dict[str, str] | None = None,
) -> str:
    """Tiền xử lý tất định: (1) giải mã Telex từng âm tiết an toàn, (2) khôi phục dấu cụm từ từ điển KG + nông học."""
    raw = normalize_vi_tone_placement(re.sub(r"\s+", " ", (query or "").strip()))
    if not raw:
        return ""

    # Preserve codes/punctuation by splitting on whitespace while keeping trailing punctuation attached cleanly
    has_vi_accents = any(ord(c) > 127 for c in raw)
    tokens = raw.split(" ")
    decoded_tokens: list[str] = []
    prev_was_title_ascii = False
    for tok in tokens:
        m = re.match(r"^([^\wÀ-ỹĐđ]*)([\wÀ-ỹĐđ-]+)([^\wÀ-ỹĐđ]*)$", tok)
        if not m:
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        lead, core, trail = m.groups()
        core_low = core.lower()
        cur_is_title_ascii = bool(
            core.isascii() and core.isalpha() and core[0].isupper() and any(ch.islower() for ch in core[1:])
        )
        # Protect alphanumeric cultivar/dosage codes (ST25, OM5451, 50EC, VND95-20)
        if any(ch.isdigit() for ch in core) or "-" in core:
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        # Protect ALL-CAPS acronyms (NPK, BVTV, KG, DONA)
        if core.isupper():
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        # Protect TitleCase scientific/Latin/proper names inside already-accented Vietnamese sentences (e.g. Aegilops, Marabel)
        if has_vi_accents and cur_is_title_ascii:
            decoded_tokens.append(tok)
            prev_was_title_ascii = not any(ch in ",;.?!)" for ch in trail)
            continue
        # Protect lowercase Latin species epithets following a genus name (e.g. napus in Brassica napus)
        if prev_was_title_ascii and core.isascii() and core.isalpha():
            decoded_tokens.append(tok)
            prev_was_title_ascii = False
            continue
        # Protect common Latin/scientific suffixes even when standalone (e.g. napus, sativa, comosus, indicum)
        if (
            core.isascii()
            and core.isalpha()
            and len(core) >= 4
            and core_low not in _TELEX_COMMON_WORDS
            and re.search(r"(?:us|is|es|os|as|um|ae|ii)$", core_low)
        ):
            decoded_tokens.append(tok)
            prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)
            continue
        # Inside an already-accented Vietnamese sentence, never blindly decode a single trailing tone key (s/f/r/x/j)
        if (
            has_vi_accents
            and core_low not in _TELEX_COMMON_WORDS
            and not re.search(r"(?:^dd|aa|ee|oo|aw|ow|uw)", core_low)
        ):
            decoded_tokens.append(tok)
            prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)
            continue
        dec = _decode_telex_token(core)
        decoded_tokens.append(f"{lead}{dec}{trail}")
        prev_was_title_ascii = cur_is_title_ascii and not any(ch in ",;.?!)" for ch in trail)

    text = " ".join(decoded_tokens)
    # Build merged phrase map dynamically from KG entities (+ core Vietnamese grammar/agronomic phrases)
    from wikicrop_kg.local_ai.planner import (
        _get_default_entity_guard,
        _get_default_single_crop_map,
    )

    merged: dict[str, str] = dict(_CORE_DOMAIN_PHRASES)
    eff_entity_map = entity_accent_map if entity_accent_map else _get_default_entity_guard()
    kg_multi_keys: list[tuple[str, str]] = []
    if eff_entity_map:
        for k_ascii, v_canon in eff_entity_map.items():
            kn = re.sub(r"\s+", " ", _strip_accents_plain(k_ascii).lower()).strip()
            if len(kn) >= 4 and " " in kn:
                # Preserve leading Vietnamese classifier "cây " when KG alias maps "cây <X>" -> "<X>"
                if kn.startswith("cay ") and len(kn.split()) == 2 and not v_canon.lower().startswith("cây "):
                    merged.setdefault(kn, f"cây {v_canon.lower()}")
                else:
                    merged.setdefault(kn, v_canon)
                if not re.search(r"\d", kn) and len(kn) >= 8 and 2 <= len(kn.split()) <= 4:
                    kg_multi_keys.append((kn, v_canon))
                # Automatically derive bare disease form ("benh dao on" -> "dao on") and prefixed form
                if kn.startswith("benh ") and len(kn.split()) >= 3:
                    bare_k = kn[5:].strip()
                    bare_v = re.sub(r"^bệnh\s+", "", v_canon, flags=re.IGNORECASE).strip()
                    if bare_k and bare_v and len(bare_k) >= 4:
                        merged.setdefault(bare_k, bare_v)
    merged.setdefault("benhj", "bệnh")
    single_crop_map = _get_default_single_crop_map()

    def _lev_eq_1(a: str, b: str) -> bool:
        la, lb = len(a), len(b)
        if abs(la - lb) > 1 or a == b:
            return False
        if la == lb:
            return sum(1 for x, y in zip(a, b) if x != y) == 1
        short, long_ = (a, b) if la < lb else (b, a)
        si = li = diffs = 0
        while si < len(short) and li < len(long_):
            if short[si] == long_[li]:
                si += 1
                li += 1
            else:
                diffs += 1
                li += 1
                if diffs > 1:
                    return False
        return True

    # Greedy longest-phrase accent restoration on folded positions (exact first, then safe 1-edit KG fuzzy)
    words = text.split(" ")
    folded = [_strip_accents_plain(re.sub(r"^[^\w]+|[^\w]+$", "", w)).lower() for w in words]
    max_span = min(5, max((len(k.split()) for k in merged), default=1))
    _plant_ctx_words = frozenset({"tren", "cay", "trong", "giong", "cho", "cua"})
    # Generic Vietnamese classifier/head words that must NEVER serve as the sole exact anchor for a 1-edit fuzzy match.
    # ("sau" is intentionally NOT here because "sau rieng" is a real crop name, whereas "sau" before a disease/pest phrase is checked via inner-exact overlap.)
    _generic_classifier_toks = frozenset({
        "giong", "cay", "benh", "thuoc", "nhom", "loai", "ho", "bo", "chi",
        "phan", "hat", "la", "qua", "trai", "re", "than", "hoa",
    })
    i = 0
    out_words: list[str] = []
    restored_disease_phrases: set[str] = set()
    while i < len(words):
        replaced = False
        for span in range(min(max_span, len(words) - i), 1, -1):
            span_words = words[i : i + span]
            if all(any(ord(c) > 127 for c in w) for w in span_words):
                continue
            cand_key = " ".join(folded[i : i + span])
            canon = merged.get(cand_key)
            if not canon and span in (2, 3, 4) and len(cand_key) >= 8 and not re.search(r"\d", cand_key):
                # Chặn fuzzy ăn chồng lên một cụm khớp chính xác bắt đầu ngay bên trong span (vd "giong dau" đè lên "dau xanh")
                has_inner_exact = any(
                    " ".join(folded[inner_s : inner_s + inner_l]) in merged
                    for inner_s in range(i + 1, i + span)
                    for inner_l in range(2, min(max_span, len(words) - inner_s) + 1)
                )
                if not has_inner_exact:
                    cand_toks = cand_key.split()
                    for kg_k, kg_v in kg_multi_keys:
                        if len(kg_k.split()) != span or abs(len(kg_k) - len(cand_key)) > 1:
                            continue
                        kg_toks = kg_k.split()
                        # Yêu cầu ít nhất 1 token không phải từ phân loại khớp chính xác và token khác duy nhất dài >= 4 ký tự
                        diff_idxs = [k for k in range(span) if cand_toks[k] != kg_toks[k]]
                        if len(diff_idxs) != 1:
                            continue
                        non_cls_exact = sum(
                            1 for k in range(span)
                            if cand_toks[k] == kg_toks[k] and cand_toks[k] not in _generic_classifier_toks
                        )
                        if non_cls_exact < 1:
                            continue
                        d_i = diff_idxs[0]
                        if len(cand_toks[d_i]) < 4 or len(kg_toks[d_i]) < 4:
                            continue
                        if _lev_eq_1(cand_key, kg_k):
                            canon = kg_v
                            break
            if not canon:
                continue
            m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", span_words[0])
            m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", span_words[-1])
            lead_p = m_lead.group(1) if m_lead else ""
            trail_p = m_trail.group(1) if m_trail else ""
            out_words.append(f"{lead_p}{canon}{trail_p}")
            if canon.lower().startswith("bệnh "):
                restored_disease_phrases.add(canon.lower())
            i += span
            replaced = True
            break
        if not replaced:
            w_cur = words[i]
            f_cur = folded[i]
            # Khôi phục mã giống duy nhất 1 từ có chữ số (vd dx14 -> Đậu xanh ĐX14, dx21 -> Đậu xanh ĐX21)
            if (
                any(ch.isdigit() for ch in f_cur)
                and len(f_cur) >= 3
                and not any(ord(c) > 127 for c in w_cur)
                and eff_entity_map
                and f_cur in eff_entity_map
            ):
                m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", w_cur)
                m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", w_cur)
                lead_p = m_lead.group(1) if m_lead else ""
                trail_p = m_trail.group(1) if m_trail else ""
                c_val = eff_entity_map[f_cur]
                c_parts = c_val.split()
                prev_joined = _strip_accents_plain(" ".join(out_words[-len(c_parts) + 1 :])).lower() if len(c_parts) >= 2 else ""
                prefix_plain = _strip_accents_plain(" ".join(c_parts[:-1])).lower() if len(c_parts) >= 2 else ""
                if prefix_plain and prev_joined == prefix_plain:
                    out_words.append(f"{lead_p}{c_parts[-1]}{trail_p}")
                else:
                    out_words.append(f"{lead_p}{c_val}{trail_p}")
            # Dynamic 1-word crop restoration ONLY immediately after Vietnamese plant-context words
            elif (
                i > 0
                and folded[i - 1] in _plant_ctx_words
                and f_cur in single_crop_map
                and not any(ord(c) > 127 for c in w_cur)
                and not w_cur[:1].isupper()
            ):
                m_lead = re.match(r"^([^\wÀ-ỹĐđ]*)", w_cur)
                m_trail = re.search(r"([^\wÀ-ỹĐđ]*)$", w_cur)
                lead_p = m_lead.group(1) if m_lead else ""
                trail_p = m_trail.group(1) if m_trail else ""
                out_words.append(f"{lead_p}{single_crop_map[f_cur]}{trail_p}")
            else:
                out_words.append(w_cur)
            i += 1

    result = re.sub(r"\s+", " ", " ".join(out_words)).strip()
    # Final safety pass: ensure `"bi cam"` -> `"bị cấm"`, `"benh <restored>"` -> `"bệnh <restored>"`, `"bi <pest/disease>"` -> `"bị ..."`
    result = re.sub(r"(?<!\w)bi cam(?!\w)", "bị cấm", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)có bi cấm(?!\w)", "có bị cấm", result, flags=re.IGNORECASE)
    result = re.sub(
        r"(?<!\w)bi\s+(bệnh|sâu|rầy|rệp|nấm|vi\s+khuẩn|vi\s+rút|virus)(?!\w)",
        r"bị \1",
        result,
        flags=re.IGNORECASE,
    )
    # Restore "bi <KG_accented_disease>" dynamically using entities present in result
    if eff_entity_map and re.search(r"(?<!\w)bi\s+", result, flags=re.IGNORECASE):
        def _restore_bi_ent(m: re.Match[str]) -> str:
            tail = m.group(1)
            t_low = tail.lower()
            t_fold = _strip_accents_plain(t_low)
            if t_low in restored_disease_phrases or t_fold in merged:
                return f"bị {tail}"
            return m.group(0)
        result = re.sub(
            r"(?<!\w)bi\s+([a-zà-ỹđ]+(?:\s+[a-zà-ỹđ]+){1,2})(?=\s|$|[?,.;!])",
            _restore_bi_ent,
            result,
            flags=re.IGNORECASE,
        )
    # Restore unaccented "tren"/"cay"/"trong" immediately before an accented crop/entity token
    result = re.sub(
        r"(?<!\w)(tren)\s+(?=[a-zà-ỹđ]*[à-ỹđ])",
        "trên ",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"(?<!\w)(cay)\s+(?=[a-zà-ỹđ]*[à-ỹđ])",
        "cây ",
        result,
        flags=re.IGNORECASE,
    )
    # Restore unaccented "benh <accented_phrase>" and normalize preceding "bi "
    result = re.sub(
        r"(?<!\w)benh\s+([a-zà-ỹđ]*[à-ỹđ][a-zà-ỹđ]*)",
        r"bệnh \1",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"(?<!\w)bi\s+bệnh(?!\w)", "bị bệnh", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)(?:bao nhiu|bnhiu|bnh)(?!\w)", "bao nhiêu", result, flags=re.IGNORECASE)
    # Chuẩn hóa tổng quát viết tắt 'bn' kèm phục hồi dấu chuẩn cho đơn vị / danh từ đếm được
    def _replace_bn_unit(match: re.Match[str]) -> str:
        raw_u = match.group(1)
        u_low = raw_u.lower()
        return f"bao nhiêu {_BN_UNIT_ACCENTS.get(u_low, raw_u)}"

    result = re.sub(
        r"\bbn\s+(ngày|ngay|tháng|thang|năm|nam|tấn|tan|tạ|ta|kg|g|m2|m|cm|mm|cây|cay|hạt|hat|quả|qua|trái|trai|lít|lit|lần|lan|vụ|vu|tuần|tuan|độ|do|ph|tiền|tien|ha|đời|doi|đốt|dot|lá|la)(?![A-Za-zÀ-ỹĐđ])",
        _replace_bn_unit,
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(
        r"\b(trồng|cao|dài|nặng|giá|cách|tốn|mất|đạt)\s+bn(?=\s*[?,.!]|$)",
        r"\1 bao nhiêu",
        result,
        flags=re.IGNORECASE,
    )
    # Chỉ đổi 'bn' cuối câu sang 'bao nhiêu' khi không phải đại từ 'bạn' đi sau tiếng lóng (vd 'z bn', 'vậy bn', 'nha bn')
    result = re.sub(
        r"(\S+)\s+bn(?=\s*[?,.!]|$)",
        lambda m: (
            m.group(0)
            if m.group(1).lower() in {"z", "zậy", "vậy", "ơi", "oi", "nha", "nhé", "nhe", "hen", "hả", "ha", "ơn", "on", "chào", "chao", "hỏi", "hoi", "giúp", "giup"}
            else f"{m.group(1)} bao nhiêu"
        ),
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"\b(?:xịt|xit)\s+thuốc\s+j\b", "xịt thuốc gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\bthuoc\s+j\b", "thuốc gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\bthuốc\s+j\b", "thuốc gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\b(?:baa|bâ)\s+lau\b", "bao lâu", result, flags=re.IGNORECASE)
    result = re.sub(r"\b(?:tan|tấn)\s+ha\b", "tấn/ha", result, flags=re.IGNORECASE)
    result = re.sub(r"\b(?:ta|tạ)\s+ha\b", "tạ/ha", result, flags=re.IGNORECASE)
    result = re.sub(r"\bkg\s+ha\b", "kg/ha", result, flags=re.IGNORECASE)
    result = re.sub(
        r"\b(thuoc|thuốc|bị|bi|là|la|làm|lam|trị|tri|phun|xịt|xit)\s+ji\b",
        r"\1 gì",
        result,
        flags=re.IGNORECASE,
    )
    result = re.sub(r"\bji(?=\s*[?!.,]|$)", "gì", result, flags=re.IGNORECASE)
    result = re.sub(r"\bnhu\s+nao\b", "như thế nào", result, flags=re.IGNORECASE)
    result = re.sub(r"\bnhư\s+nào\b", "như thế nào", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)tgst(?!\w)", "thời gian sinh trưởng", result, flags=re.IGNORECASE)
    result = re.sub(r"(?<!\w)wikipcrop(?!\w)", "WikiCrop", result, flags=re.IGNORECASE)
    if (not has_vi_accents) or re.search(
        r"(?<!\w)(?:tgst|thời gian sinh trưởng|bn|bao nhiêu|tấn|tạ|ha|khac nhau|khác nhau)(?!\w)",
        raw,
        re.IGNORECASE,
    ):
        result = re.sub(r"(?<!\w)ns(?!\w)", "năng suất", result, flags=re.IGNORECASE)
    if not any(ord(c) > 127 for c in raw):
        result = re.sub(r"\bvs\b", "và", result, flags=re.IGNORECASE)
    return result
