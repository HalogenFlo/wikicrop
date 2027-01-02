"""Helper nhỏ tạo câu hỏi biến thể cố định (không dấu / viết tắt / nhiễu) để đo năng lực chuẩn hóa của AI local."""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata

_ABBREV = (
    ("thời gian sinh trưởng", "tgst"),
    ("năng suất", "ns"),
    ("đông xuân", "dx"),
    ("hè thu", "ht"),
    ("bảo vệ thực vật", "bvtv"),
    ("bao nhiêu", "bn"),
    ("phòng trừ", "phong tru"),
)

_ABBREV_RULES: tuple[tuple[str, str], ...] = (
    ("thời gian sinh trưởng", "tgst"),
    ("năng suất", "ns"),
    ("đông xuân", "dx"),
    ("hè thu", "ht"),
    ("thu đông", "td"),
    ("bảo vệ thực vật", "bvtv"),
    ("đồng bằng sông cửu long", "dbscl"),
    ("bao nhiêu", "bn"),
    ("như thế nào", "ntn"),
    ("hoạt chất", "hc"),
    ("không", "ko"),
    ("được", "dc"),
    ("với", "vs"),
)

_VOWEL_SHAPE_DROP: dict[str, str] = {
    "â": "a", "ấ": "á", "ầ": "à", "ẩ": "ả", "ẫ": "ã", "ậ": "ạ",
    "ă": "a", "ắ": "á", "ằ": "à", "ẳ": "ả", "ẵ": "ã", "ặ": "ạ",
    "ê": "e", "ế": "é", "ề": "è", "ể": "ẻ", "ễ": "ẽ", "ệ": "ẹ",
    "ô": "o", "ố": "ó", "ồ": "ò", "ổ": "ỏ", "ỗ": "õ", "ộ": "ọ",
    "ơ": "o", "ớ": "ó", "ờ": "ò", "ở": "ỏ", "ỡ": "õ", "ợ": "ọ",
    "ư": "u", "ứ": "ú", "ừ": "ù", "ử": "ủ", "ữ": "ũ", "ự": "ụ",
    "đ": "d",
    "Â": "A", "Ấ": "Á", "Ầ": "À", "Ẩ": "Ả", "Ẫ": "Ã", "Ậ": "Ạ",
    "Ă": "A", "Ắ": "Á", "Ằ": "À", "Ẳ": "Ả", "Ẵ": "Ã", "Ặ": "Ạ",
    "Ê": "E", "Ế": "É", "Ề": "È", "Ể": "Ẻ", "Ễ": "Ẽ", "Ệ": "Ẹ",
    "Ô": "O", "Ố": "Ó", "Ồ": "Ò", "Ổ": "Ỏ", "Ỗ": "Õ", "Ộ": "Ọ",
    "Ơ": "O", "Ớ": "Ó", "Ờ": "Ò", "Ở": "Ỏ", "Ỡ": "Õ", "Ợ": "Ọ",
    "Ư": "U", "Ứ": "Ú", "Ừ": "Ù", "Ử": "Ủ", "Ữ": "Ũ", "Ự": "Ụ",
    "Đ": "D",
}

_HOI_NGA_SWAP: dict[str, str] = {
    "ả": "ã", "ã": "ả", "ẳ": "ẵ", "ẵ": "ẳ", "ẩ": "ẫ", "ẫ": "ẩ",
    "ẻ": "ẽ", "ẽ": "ẻ", "ể": "ễ", "ễ": "ể", "ỉ": "ĩ", "ĩ": "ỉ",
    "ỏ": "õ", "õ": "ỏ", "ổ": "ỗ", "ỗ": "ổ", "ở": "ỡ", "ỡ": "ở",
    "ủ": "ũ", "ũ": "ủ", "ử": "ữ", "ữ": "ử", "ỷ": "ỹ", "ỹ": "ỷ",
}

_VI_TO_TELEX: dict[str, tuple[str, str]] = {
    "á": ("a", "s"), "à": ("a", "f"), "ả": ("a", "r"), "ã": ("a", "x"), "ạ": ("a", "j"),
    "ă": ("aw", ""), "ắ": ("aw", "s"), "ằ": ("aw", "f"), "ẳ": ("aw", "r"), "ẵ": ("aw", "x"), "ặ": ("aw", "j"),
    "â": ("aa", ""), "ấ": ("aa", "s"), "ầ": ("aa", "f"), "ẩ": ("aa", "r"), "ẫ": ("aa", "x"), "ậ": ("aa", "j"),
    "é": ("e", "s"), "è": ("e", "f"), "ẻ": ("e", "r"), "ẽ": ("e", "x"), "ẹ": ("e", "j"),
    "ê": ("ee", ""), "ế": ("ee", "s"), "ề": ("ee", "f"), "ể": ("ee", "r"), "ễ": ("ee", "x"), "ệ": ("ee", "j"),
    "í": ("i", "s"), "ì": ("i", "f"), "ỉ": ("i", "r"), "ĩ": ("i", "x"), "ị": ("i", "j"),
    "ó": ("o", "s"), "ò": ("o", "f"), "ỏ": ("o", "r"), "õ": ("o", "x"), "ọ": ("o", "j"),
    "ô": ("oo", ""), "ố": ("oo", "s"), "ồ": ("oo", "f"), "ổ": ("oo", "r"), "ỗ": ("oo", "x"), "ộ": ("oo", "j"),
    "ơ": ("ow", ""), "ớ": ("ow", "s"), "ờ": ("ow", "f"), "ở": ("ow", "r"), "ỡ": ("ow", "x"), "ợ": ("ow", "j"),
    "ú": ("u", "s"), "ù": ("u", "f"), "ủ": ("u", "r"), "ũ": ("u", "x"), "ụ": ("u", "j"),
    "ư": ("uw", ""), "ứ": ("uw", "s"), "ừ": ("uw", "f"), "ử": ("uw", "r"), "ữ": ("uw", "x"), "ự": ("uw", "j"),
    "ý": ("y", "s"), "ỳ": ("y", "f"), "ỷ": ("y", "r"), "ỹ": ("y", "x"), "ỵ": ("y", "j"),
}

_WORD_TOK_RE = re.compile(r"[A-Za-zÀ-ỹĐđ0-9]+")
_VI_DIACRITIC_RE = re.compile(r"[à-ỹÀ-ỸđĐ]")


def _strip_accents(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _strip_vi_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _apply_light_accent_typo(text: str, rng: random.Random) -> str:
    tokens = list(_WORD_TOK_RE.finditer(text))
    cands = [
        m
        for m in tokens
        if len(m.group(0)) >= 2
        and not any(c.isdigit() for c in m.group(0))
        and _VI_DIACRITIC_RE.search(m.group(0))
    ]
    if not cands:
        return text
    out = text
    for m in sorted(rng.sample(cands, k=min(len(cands), rng.randint(1, 2))), key=lambda x: x.start(), reverse=True):
        tok = m.group(0)
        low = tok.lower()
        opts: list[str] = []
        vdrop = "".join(_VOWEL_SHAPE_DROP.get(c, c) for c in low)
        if vdrop != low:
            opts.append(vdrop)
        hn = "".join(_HOI_NGA_SWAP.get(c, c) for c in low)
        if hn != low:
            opts.append(hn)
        if low.startswith("tr") and len(low) > 2:
            opts.append("ch" + low[2:])
        elif low.startswith("ch") and len(low) > 2:
            opts.append("tr" + low[2:])
        elif low.startswith("s") and len(low) > 1:
            opts.append("x" + low[1:])
        elif low.startswith("x") and len(low) > 1:
            opts.append("s" + low[1:])
        elif low.startswith("l") and len(low) > 1:
            opts.append("n" + low[1:])
        elif low.startswith("r") and len(low) > 1:
            opts.append("d" + low[1:])
        elif low.startswith("gi") and len(low) > 2:
            opts.append("d" + low[2:])
        if not opts:
            continue
        rep = rng.choice(opts)
        if tok[0].isupper():
            rep = rep[0].upper() + rep[1:]
        out = out[: m.start()] + rep + out[m.end() :]
    return out


def _apply_telex_leak(text: str, rng: random.Random) -> str:
    tokens = list(_WORD_TOK_RE.finditer(text))
    cands = [
        m
        for m in tokens
        if len(m.group(0)) >= 2
        and not any(c.isdigit() for c in m.group(0))
        and _VI_DIACRITIC_RE.search(m.group(0))
    ]
    if not cands:
        return text
    out = text
    for m in sorted(rng.sample(cands, k=min(len(cands), rng.randint(1, 2))), key=lambda x: x.start(), reverse=True):
        tok = m.group(0)
        chars: list[str] = []
        tone = ""
        for ch in tok.lower():
            if ch == "đ":
                chars.append("dd")
            elif ch in _VI_TO_TELEX:
                b, t = _VI_TO_TELEX[ch]
                chars.append(b)
                if t:
                    tone = t
            else:
                chars.append(ch)
        rep = "".join(chars) + tone
        out = out[: m.start()] + rep + out[m.end() :]
    return out


def _apply_partial_no_accent(text: str, rng: random.Random) -> str:
    tokens = list(_WORD_TOK_RE.finditer(text))
    cands = [
        m
        for m in tokens
        if len(m.group(0)) >= 2
        and not any(c.isdigit() for c in m.group(0))
        and _VI_DIACRITIC_RE.search(m.group(0))
    ]
    if not cands:
        return _strip_vi_accents(text)
    out = text
    k = min(len(cands), rng.randint(1, max(1, min(4, len(cands)))))
    for m in sorted(rng.sample(cands, k=k), key=lambda x: x.start(), reverse=True):
        out = out[: m.start()] + _strip_vi_accents(m.group(0)) + out[m.end() :]
    return out


def _apply_abbrev(text: str, rng: random.Random) -> str:
    out = text
    changed = False
    for full, short in _ABBREV_RULES:
        pat = re.compile(re.escape(full), re.IGNORECASE)
        if pat.search(out) and rng.random() < 0.7:
            out = pat.sub(short, out, count=1)
            changed = True
    return out if changed else _strip_vi_accents(out)


def _apply_space_shift(text: str, rng: random.Random) -> str:
    if " " not in text:
        return text
    if rng.random() < 0.5:
        parts = text.split(" ")
        if len(parts) >= 4:
            idx = rng.randint(1, len(parts) - 2)
            parts[idx] = parts[idx] + parts[idx + 1]
            del parts[idx + 1]
            return " ".join(parts)
    return re.sub(r"\s+", "  ", text, count=1)


def _apply_noise_variant(text: str, variant: str, rng: random.Random) -> str:
    if variant == "no_accent":
        return _strip_vi_accents(text)
    if variant == "partial_no_accent":
        return _apply_partial_no_accent(text, rng)
    if variant == "light_accent_typo":
        return _apply_light_accent_typo(text, rng)
    if variant == "telex_leak":
        return _apply_telex_leak(text, rng)
    if variant == "abbrev":
        return _apply_abbrev(text, rng)
    if variant == "space_shift":
        return _apply_space_shift(text, rng)
    return text


def degrade_eval_query(query: str, seed_key: str) -> str:
    h = int(hashlib.sha256(seed_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(h)
    q = query.strip()
    mode = rng.choice(["clean", "no_accent", "abbrev"])
    if mode == "clean":
        return q
    low = q.lower()
    if mode == "abbrev":
        for src, rep in _ABBREV:
            low = low.replace(src, rep)
        return _strip_accents(low)
    return _strip_accents(low)
