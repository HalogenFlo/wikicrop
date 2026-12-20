"""Sinh tập dữ liệu SFT đa nhiệm v4 (nghiên cứu qua CDP Gemini Web + NotebookLM) — 0% rò rỉ Benchmark.

Cân bằng dữ liệu Task 1 `[NORMALIZE_AND_ROUTE]` dựa trên ACL 2025 (Zhou et al.), Staruch et al. (2025),
ViLexNorm / ViSoLex (COLING 2025) và Nonce-Word OOD Copy Augmentation:
- ~35–42% câu sạch (identity / zero-edit, gồm 10–15% câu giàu thực thể, thương hiệu, mã kỹ thuật, đơn vị đo)
- ~20–24% lỗi chính tả có dấu nhẹ (1–2 lỗi: s/x, tr/ch, gi/d/r, l/n, c/k, g/gh, ng/ngh, t/c, hỏi/ngã, rơi mũ)
- ~16–20% khôi phục dấu tiếng Việt (~11% mất dấu cục bộ 1–4 từ + ~7% mất dấu toàn câu)
- ~10–14% lỗi Telex sót phím (~7%) & lệch/dính dấu cách (~5%) — không chồng quá nhiều nhiễu lên 1 câu
- ~6–8% (<= 10%) viết tắt nông nghiệp ngắn (`ns`, `tgst`, `dx`, `ht`, `tđ`, `bvtv`, `đbscl`, `bn`, `ntn`, `ko`, `dc`, `vs`, `hc`)
- Cặp tương phản phủ định (`không`, `không liên quan`, `chưa`, `ít bị`, `khác với`, `không chịu được`)
- Augmentation sao chép thực thể lạ / Nonce-Word OOD (`Kalenor`, `Zorvex-42`, `Moringa`, `Quinoa`, `WikiCrop`...)
- Định tuyến 5 bucket `top_k` chuẩn: `{5, 8, 12, 20, 26}` khớp `{local/narrow, local/balanced, hybrid/balanced, hybrid/broad, global/broad}`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.planner import SYSTEM_NORMALIZE_AND_ROUTE, deterministic_plan_query
from wikicrop_kg.local_ai.rewriter import (
    SYSTEM_FILTER_IRRELEVANT_FACTS,
    SYSTEM_REWRITE_LOCKED_FACTS,
    SYSTEM_SELECT_AND_REWRITE,
    _split_candidate_facts,
    verbalize_kg_relations,
)

QUARANTINED_PAGE_IDS: frozenset[int] = frozenset({245, 331, 382, 863, 864})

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

_TONE_DROP_SWAP: dict[str, str] = {
    "á": "a", "à": "a", "ả": "a", "ã": "a", "ạ": "a",
    "ấ": "â", "ầ": "â", "ẩ": "â", "ẫ": "â", "ậ": "â",
    "ắ": "ă", "ằ": "ă", "ẳ": "ă", "ẵ": "ă", "ặ": "ă",
    "é": "e", "è": "e", "ẻ": "e", "ẽ": "e", "ẹ": "e",
    "ế": "ê", "ề": "ê", "ể": "ê", "ễ": "ê", "ệ": "ê",
    "í": "i", "ì": "i", "ỉ": "i", "ĩ": "i", "ị": "i",
    "ó": "o", "ò": "o", "ỏ": "o", "õ": "o", "ọ": "o",
    "ố": "ô", "ồ": "ô", "ổ": "ô", "ỗ": "ô", "ộ": "ô",
    "ớ": "ơ", "ờ": "ơ", "ở": "ơ", "ỡ": "ơ", "ợ": "ơ",
    "ú": "u", "ù": "u", "ủ": "u", "ũ": "u", "ụ": "u",
    "ứ": "ư", "ừ": "ư", "ử": "ư", "ữ": "ư", "ự": "ư",
    "ý": "y", "ỳ": "y", "ỷ": "y", "ỹ": "y", "ỵ": "y",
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

_PROTECTED_BRAND_WORDS = frozenset({
    "wikicrop", "wikidata", "agribase", "neo4j", "graphrag", "kg", "ph", "npk", "ec", "wp", "sc", "cm", "mm", "ha",
})

_VI_DIACRITIC_CHAR_RE = re.compile(r"[à-ỹÀ-ỸđĐ]")
_PROTECTED_QUOTE_RE = re.compile(r'"[^"]+"|“[^”]+”')
_WORD_TOK_RE = re.compile(r"[A-Za-zÀ-ỹĐđ0-9]+")


def strip_vi_accents(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def _match_word_case(src: str, rep: str) -> str:
    if src.isupper() and len(src) > 1:
        return rep.upper()
    if src and src[0].isupper():
        return rep[0].upper() + rep[1:]
    return rep


def _is_eligible_vi_token(tok: str) -> bool:
    if len(tok) < 2:
        return False
    if any(ch.isdigit() for ch in tok):
        return False
    if tok.isupper() and len(tok) >= 2:
        return False
    if tok.lower() in _PROTECTED_BRAND_WORDS:
        return False
    return bool(_VI_DIACRITIC_CHAR_RE.search(tok))


def _collect_eligible_tokens(text: str, extra_protected: tuple[str, ...] = ()) -> list[tuple[int, int, str]]:
    spans = [m.span() for m in _PROTECTED_QUOTE_RE.finditer(text)]
    low_txt = text.lower()
    for p in extra_protected:
        pl = p.lower().strip()
        if not pl:
            continue
        start = 0
        while True:
            idx = low_txt.find(pl, start)
            if idx < 0:
                break
            spans.append((idx, idx + len(pl)))
            start = idx + len(pl)

    def _in_prot(s: int, e: int) -> bool:
        return any(not (e <= ps or s >= pe) for ps, pe in spans)

    out: list[tuple[int, int, str]] = []
    for m in _WORD_TOK_RE.finditer(text):
        s, e = m.span()
        if _in_prot(s, e):
            continue
        tok = m.group(0)
        if _is_eligible_vi_token(tok):
            out.append((s, e, tok))
    return out


def _to_telex_leak(tok: str, rng: random.Random) -> str:
    low = tok.lower()
    out_chars: list[str] = []
    tone_key = ""
    mode = rng.choice(("full", "tone_only", "shape_only"))
    for ch in low:
        if ch == "đ":
            out_chars.append("dd" if mode != "tone_only" else "d")
        elif ch in _VI_TO_TELEX:
            base, tone = _VI_TO_TELEX[ch]
            if mode == "tone_only":
                out_chars.append(_VOWEL_SHAPE_DROP.get(ch, ch))
                if tone:
                    tone_key = tone
            elif mode == "shape_only":
                out_chars.append(base)
            else:
                out_chars.append(base)
                if tone:
                    tone_key = tone
        else:
            out_chars.append(ch)
    res = "".join(out_chars)
    if tone_key:
        if rng.random() < 0.75 or len(res) < 2:
            res = res + tone_key
        else:
            pos = max(1, len(res) - 1)
            res = res[:pos] + tone_key + res[pos:]
    if res != low and rng.random() < 0.22 and len(res) >= 3:
        idx = rng.randint(0, len(res) - 2)
        res = res[: idx + 1] + res[idx] + res[idx + 1 :]
    return res


def _perturb_light_vi_token(tok: str, rng: random.Random) -> str:
    """Biến đổi nhẹ 1 âm tiết (chính tả có dấu, vùng miền, hỏi/ngã, rơi dấu mũ — tránh biến dạng quá mức)."""
    low = tok.lower()
    opts: list[str] = []

    keep_d_drop = "".join((ch if ch == "đ" else _VOWEL_SHAPE_DROP.get(ch, ch)) for ch in low)
    if keep_d_drop != low:
        opts.append(keep_d_drop)
    vowel_drop = "".join(_VOWEL_SHAPE_DROP.get(ch, ch) for ch in low)
    if vowel_drop != low:
        opts.append(vowel_drop)
    hoi_nga = "".join(_HOI_NGA_SWAP.get(ch, ch) for ch in low)
    if hoi_nga != low:
        opts.append(hoi_nga)
    tone_drop = "".join(_TONE_DROP_SWAP.get(ch, ch) for ch in low)
    if tone_drop != low:
        opts.append(tone_drop)

    if low.startswith("tr") and len(low) > 2:
        opts.append("ch" + low[2:])
    elif low.startswith("ch") and len(low) > 2:
        opts.append("tr" + low[2:])
    elif low.startswith("gi") and len(low) > 2:
        opts.append("d" + low[2:])
    elif low.startswith("ngh") and len(low) > 3:
        opts.append("ng" + low[3:])
    elif low.startswith("ng") and len(low) > 2:
        opts.append("ngh" + low[2:])
    elif low.startswith("gh") and len(low) > 2:
        opts.append("g" + low[2:])
    elif low.startswith("g") and len(low) > 1 and low[1] in "eiêéèẻẽẹếềểễệ":
        opts.append("gh" + low[1:])
    elif low.startswith("k") and len(low) > 1:
        opts.append("c" + low[1:])
    elif low.startswith("c") and len(low) > 1 and low[1] in "eiêéèẻẽẹếềểễệ":
        opts.append("k" + low[1:])
    elif low.startswith("s") and len(low) > 1:
        opts.append("x" + low[1:])
    elif low.startswith("x") and len(low) > 1:
        opts.append("s" + low[1:])
    elif low.startswith("r") and len(low) > 1:
        opts.append("d" + low[1:])
    elif low.startswith("l") and len(low) > 1:
        opts.append("n" + low[1:])
    elif low.startswith("n") and len(low) > 1:
        opts.append("l" + low[1:])

    if low.endswith("t") and len(low) > 2 and low[-2] not in {"c", "n"}:
        opts.append(low[:-1] + "c")
    elif low.endswith("c") and len(low) > 2 and low[-2] not in {"c", "t"}:
        opts.append(low[:-1] + "t")
    elif low.endswith(("ng", "nh")) and len(low) > 3:
        opts.append(low[:-1])
    elif low.endswith("n") and len(low) > 2 and low[-2] not in {"n", "g"}:
        opts.append(low + "g")

    if len(low) >= 3:
        dup_i = rng.randint(0, len(low) - 1)
        opts.append(low[: dup_i + 1] + low[dup_i] + low[dup_i + 1 :])

    if not opts:
        return tok
    return _match_word_case(tok, rng.choice(opts))


def _inject_space_shift(text: str, rng: random.Random, extra_protected: tuple[str, ...] = ()) -> str:
    """Dịch lệch khoảng trắng 1–2 ký tự hoặc dính 2 từ tiếng Việt liền kề (bảo vệ ngoặc kép/mã/số/thực thể)."""
    spans = [m.span() for m in _PROTECTED_QUOTE_RE.finditer(text)]
    low_txt = text.lower()
    for p in extra_protected:
        pl = p.lower().strip()
        if pl:
            idx = low_txt.find(pl)
            if idx >= 0:
                spans.append((idx, idx + len(pl)))

    def _in_prot(s: int, e: int) -> bool:
        return any(not (e <= ps or s >= pe) for ps, pe in spans)

    toks = [
        (m.start(), m.end(), m.group(0))
        for m in _WORD_TOK_RE.finditer(text)
        if not _in_prot(m.start(), m.end())
    ]
    pairs: list[tuple[tuple[int, int, str], tuple[int, int, str]]] = []
    for i in range(len(toks) - 1):
        a, b = toks[i], toks[i + 1]
        if text[a[1] : b[0]] != " ":
            continue
        wa, wb = a[2], b[2]
        if any(ch.isdigit() for ch in wa + wb):
            continue
        if (wa.isupper() and len(wa) >= 2) or (wb.isupper() and len(wb) >= 2):
            continue
        if wa.lower() in _PROTECTED_BRAND_WORDS or wb.lower() in _PROTECTED_BRAND_WORDS:
            continue
        if len(wa) < 2 or len(wb) < 2:
            continue
        if not (_VI_DIACRITIC_CHAR_RE.search(wa) or _VI_DIACRITIC_CHAR_RE.search(wb)):
            continue
        pairs.append((a, b))

    if not pairs:
        return text
    a, b = rng.choice(pairs)
    wa, wb = a[2], b[2]
    action = rng.choice(("shift_left", "shift_right", "merge"))
    if action == "shift_left" and len(wa) >= 3:
        k = rng.randint(1, min(2, len(wa) - 2))
        rep = f"{wa[:-k]} {wa[-k:]}{wb}"
    elif action == "shift_right" and len(wb) >= 3:
        k = rng.randint(1, min(2, len(wb) - 2))
        rep = f"{wa}{wb[:k]} {wb[k:]}"
    else:
        rep = f"{wa}{wb}"
    return text[: a[0]] + rep + text[b[1] :]


def _inject_vi_semantic_typos(
    text: str,
    rng: random.Random,
    *,
    allow_space_shift: bool = True,
    max_edits: int = 2,
    extra_protected: tuple[str, ...] = (),
) -> str:
    """Tiêm lỗi chính tả có dấu / Telex / lệch dấu cách (giữ nguyên ngoặc kép, mã số, thương hiệu, OOD)."""
    if not text or not text.strip():
        return text
    out = text
    eligible = _collect_eligible_tokens(out, extra_protected=extra_protected)
    changed = False
    if eligible:
        n_picks = rng.randint(1, max(1, min(max_edits, max(1, len(eligible) // 3))))
        chosen = sorted(rng.sample(eligible, k=min(n_picks, len(eligible))), key=lambda x: x[0], reverse=True)
        for s, e, tok in chosen:
            if rng.random() < 0.35:
                rep = _match_word_case(tok, _to_telex_leak(tok, rng))
            else:
                rep = _perturb_light_vi_token(tok, rng)
            if rep != tok:
                out = out[:s] + rep + out[e:]
                changed = True
    if allow_space_shift and (rng.random() < 0.25 or not changed):
        shifted = _inject_space_shift(out, rng, extra_protected=extra_protected)
        if shifted != out:
            out = shifted
    return out


def _apply_variant(query: str, rng: random.Random, variant: str, extra_protected: tuple[str, ...] = ()) -> str:
    q = query.strip()
    if variant == "clean_identity":
        return q
    if variant == "light_accent_typo":
        base = q.lower() if rng.random() < 0.45 else q
        if rng.random() < 0.4:
            base = base.rstrip("?.!").strip()
        eligible = _collect_eligible_tokens(base, extra_protected=extra_protected)
        if not eligible:
            return base
        n_picks = rng.randint(1, min(2, len(eligible)))
        chosen = sorted(rng.sample(eligible, k=n_picks), key=lambda x: x[0], reverse=True)
        out = base
        for s, e, tok in chosen:
            out = out[:s] + _perturb_light_vi_token(tok, rng) + out[e:]
        return out
    if variant == "partial_no_accent":
        base = q.lower() if rng.random() < 0.5 else q
        if rng.random() < 0.4:
            base = base.rstrip("?.!").strip()
        eligible = _collect_eligible_tokens(base, extra_protected=extra_protected)
        if not eligible:
            return base
        n_picks = rng.randint(1, min(4, len(eligible)))
        chosen = sorted(rng.sample(eligible, k=n_picks), key=lambda x: x[0], reverse=True)
        out = base
        for s, e, tok in chosen:
            out = out[:s] + strip_vi_accents(tok) + out[e:]
        return out
    if variant == "no_accent":
        return strip_vi_accents(q).lower()
    if variant == "telex_leak":
        base = q.lower() if rng.random() < 0.65 else q
        if rng.random() < 0.45:
            base = base.rstrip("?.!").strip()
        eligible = _collect_eligible_tokens(base, extra_protected=extra_protected)
        if not eligible:
            return base
        n_picks = rng.randint(1, min(2, len(eligible)))
        chosen = sorted(rng.sample(eligible, k=n_picks), key=lambda x: x[0], reverse=True)
        out = base
        for s, e, tok in chosen:
            out = out[:s] + _match_word_case(tok, _to_telex_leak(tok, rng)) + out[e:]
        return out
    if variant == "space_shift":
        base = q.lower() if rng.random() < 0.55 else q
        if rng.random() < 0.4:
            base = base.rstrip("?.!").strip()
        out = _inject_space_shift(base, rng, extra_protected=extra_protected)
        if out == base:
            return _inject_vi_semantic_typos(base, rng, allow_space_shift=False, max_edits=1, extra_protected=extra_protected)
        return out
    if variant == "abbrev":
        out = q.lower().rstrip("?.!").strip()
        changed = False
        for src, rep in _ABBREV_RULES:
            if src in out and rng.random() < 0.85:
                out = out.replace(src, rep)
                changed = True
        if rng.random() < 0.45:
            out = strip_vi_accents(out)
        return out if changed else strip_vi_accents(out)
    return q


def _infer_route_label_bucketed(query: str, hop: str = "") -> tuple[str, str, int]:
    """Ánh xạ về đúng 5 bucket chuẩn `{5, 8, 12, 20, 26}` để chống mất cân bằng class `top_k`."""
    route = deterministic_plan_query(query)
    mode = route.mode
    tier = route.scope_tier
    n_words = len((query or "").split())
    if hop == "global" or mode == "global":
        return "global", "broad", 26
    if hop == "3-hop":
        return "hybrid", "broad", 20
    if hop == "2-hop":
        return "hybrid", "balanced", 12
    if hop == "1-hop":
        return ("local", "narrow", 5) if n_words <= 18 else ("local", "balanced", 8)
    if tier == "broad":
        return mode, "broad", 20
    if tier == "narrow":
        return mode, "narrow", 5
    return mode, "balanced", 8


def load_forbidden_sets(
    bench_300_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    unseen_60_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
) -> tuple[set[int], set[str]]:
    forbidden_pids: set[int] = set(QUARANTINED_PAGE_IDS)
    forbidden_queries: set[str] = set()
    if bench_300_path.is_file():
        for ln in bench_300_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("split") == "held_out_test":
                for pid in row.get("page_ids") or []:
                    forbidden_pids.add(int(pid))
                qn = norm_vi_key(str(row.get("query") or ""))
                if qn:
                    forbidden_queries.add(qn)
    if unseen_60_path.is_file():
        for ln in unseen_60_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            qn = norm_vi_key(str(row.get("query") or ""))
            if qn:
                forbidden_queries.add(qn)
    return forbidden_pids, forbidden_queries


def _extract_page_id_from_unit_id(uid: str) -> int | None:
    m = re.match(r"^(?:u|page):(\d+):", str(uid or ""))
    return int(m.group(1)) if m else None


def _compose_coherent_rewrite(facts_subset: list[dict[str, Any]], rng: random.Random) -> tuple[str, str] | None:
    raw_clauses: list[str] = []
    prose_parts: list[str] = []
    seen_subjects = {str(f.get("subject_name") or "").strip() for f in facts_subset if f.get("subject_name")}
    single_subj = next(iter(seen_subjects)) if len(seen_subjects) == 1 else ""

    for idx, f in enumerate(facts_subset):
        ftype = str(f.get("fact_type") or "")
        subj = str(f.get("subject_name") or "").strip()
        if not subj or f.get("source_quarantined") or f.get("ocr_temp_suspect"):
            return None
        if f.get("regulatory_status") == "banned_or_withdrawn_vn":
            return None

        if ftype == "QuanSatTinhTrang":
            trait = str(f.get("trait_name") or "").strip()
            val = str(f.get("raw_value") or "").strip()
            unit = str(f.get("unit_raw") or "").strip()
            season = str(f.get("season") or "").strip()
            if not trait or not val or len(val) > 80:
                return None
            val_unit = f"{val} {unit}".strip() if unit and unit.lower() not in val.lower() else val
            s_in = f" (vụ {season})" if season and "vụ" not in season.lower() else (f" ({season})" if season else "")
            raw_clauses.append(f"{subj}: {trait} {val_unit}{s_in}")

            s_prose = f" ở {season}" if season and "vụ" in season.lower() else (f" ở vụ {season}" if season else "")
            if idx == 0 or not single_subj:
                verb = rng.choice(["có", "đạt", "ghi nhận"])
                prose_parts.append(f"{subj} {verb} {trait.lower()} {val_unit}{s_prose}")
            else:
                conn = rng.choice(["đồng thời có", "với", "và"])
                prose_parts.append(f"{conn} {trait.lower()} {val_unit}{s_prose}")
        elif ftype == "HuongDanDacTri":
            pests = ", ".join(str(x).strip() for x in (f.get("target_pests") or []) if str(x).strip())
            mats = ", ".join(str(x).strip() for x in (f.get("materials") or []) if str(x).strip())
            dosage = str(f.get("dosage_text") or "").strip()
            if not pests or not mats:
                return None
            d_in = f" ({dosage})" if dosage and len(dosage) <= 45 else ""
            raw_clauses.append(f"{subj} | phòng trừ {pests}: {mats}{d_in}")
            d_pr = f" với liều lượng {dosage}" if dosage and len(dosage) <= 45 else ""
            if idx == 0 or not single_subj:
                prose_parts.append(f"Đối với {subj}, phòng trừ {pests} bằng {mats}{d_pr}")
            else:
                prose_parts.append(f"phòng trừ {pests} bằng {mats}{d_pr}")
        elif ftype == "BuocCanhTac":
            summary = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip().rstrip(".")
            if not summary or len(summary) < 18 or len(summary) > 140:
                return None
            raw_clauses.append(f"{subj}: {summary}")
            if idx == 0 or not single_subj:
                prose_parts.append(f"{subj}: {summary}")
            else:
                prose_parts.append(summary[0].lower() + summary[1:] if len(summary) > 2 else summary)
        else:
            return None

    if not raw_clauses or not prose_parts:
        return None
    src_text = " | ".join(raw_clauses)
    if len(prose_parts) == 1:
        target = f"{prose_parts[0].strip().rstrip('.')}."
    else:
        joined: list[str] = []
        for i, p in enumerate(prose_parts):
            p_clean = p.strip().rstrip(".,;")
            if i == 0:
                joined.append(p_clean)
            elif p_clean.startswith(("đồng thời ", "với ", "và ", "phòng trừ ")):
                joined[-1] = f"{joined[-1]}, {p_clean}"
            else:
                joined.append(p_clean[0].upper() + p_clean[1:] if len(p_clean) > 1 else p_clean)
        target = ". ".join(joined) + "."

    target = re.sub(r"\s+", " ", target).strip()
    chk = verify_rewrite_fidelity(src_text, target, required_entities=[single_subj] if single_subj else None)
    if not chk.ok:
        return None
    return src_text, target


def _fact_to_single_clause(f: dict[str, Any]) -> tuple[str, str, str] | None:
    """Chuyển 1 fact thành `(aspect_tag, raw_clause, clean_prose)` sạch (0 bịa, 0 đổi số/đơn vị)."""
    ftype = str(f.get("fact_type") or "")
    subj = str(f.get("subject_name") or "").strip()
    if not subj or f.get("source_quarantined") or f.get("ocr_temp_suspect"):
        return None
    if f.get("regulatory_status") == "banned_or_withdrawn_vn":
        return None
    if ftype == "QuanSatTinhTrang":
        trait = str(f.get("trait_name") or "").strip()
        val = str(f.get("raw_value") or "").strip()
        unit = str(f.get("unit_raw") or "").strip()
        season = str(f.get("season") or "").strip()
        if not trait or not val or len(val) > 80:
            return None
        val_unit = f"{val} {unit}".strip() if unit and unit.lower() not in val.lower() else val
        s_in = f" (vụ {season})" if season and "vụ" not in season.lower() else (f" ({season})" if season else "")
        s_pr = f" ở {season}" if season and "vụ" in season.lower() else (f" ở vụ {season}" if season else "")
        clause = f"{subj}: {trait} {val_unit}{s_in}"
        prose = f"{subj} có {trait.lower()} {val_unit}{s_pr}"
        tl = trait.lower()
        if any(k in tl for k in ("năng suất", "sản lượng")):
            asp = "nang_suat"
        elif any(k in tl for k in ("sinh trưởng", "thu hoạch", "ngắn ngày", "thời gian")):
            asp = "sinh_truong"
        elif any(k in tl for k in ("kháng", "chịu", "nhiễm", "sâu", "bệnh")):
            asp = "chong_chiu"
        elif any(k in tl for k in ("chiều cao", "đường kính", "kích thước", "trọng lượng", "khối lượng", "mật độ")):
            asp = "hinh_thai"
        elif any(k in tl for k in ("hàm lượng", "chất lượng", "gạo", "cơm", "độ ngọt", "brix", "mùi thơm", "vị")):
            asp = "chat_luong"
        else:
            asp = "khac"
        return asp, clause, prose
    if ftype == "HuongDanDacTri":
        pests = ", ".join(str(x).strip() for x in (f.get("target_pests") or []) if str(x).strip())
        mats = ", ".join(str(x).strip() for x in (f.get("materials") or []) if str(x).strip())
        dosage = str(f.get("dosage_text") or "").strip()
        if not pests or not mats:
            return None
        d_in = f" ({dosage})" if dosage and len(dosage) <= 45 else ""
        d_pr = f" với liều lượng {dosage}" if dosage and len(dosage) <= 45 else ""
        return "phong_tru", f"{subj} | phòng trừ {pests}: {mats}{d_in}", f"Đối với {subj}, phòng trừ {pests} bằng {mats}{d_pr}"
    if ftype == "BuocCanhTac":
        summary = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip().rstrip(".")
        if not summary or len(summary) < 18 or len(summary) > 130:
            return None
        phase = str(f.get("phase") or "").strip().lower()
        if any(k in phase for k in ("bón", "phan", "bon")):
            asp = "bon_phan"
        elif any(k in phase for k in ("tưới", "tuoi", "nước")):
            asp = "tuoi_tieu"
        elif any(k in phase for k in ("mật độ", "mat do", "gieo", "trồng")):
            asp = "canh_tac"
        else:
            asp = "buoc_ky_thuat"
        return asp, f"{subj}: {summary}", f"{subj}: {summary}"
    return None


_ASPECT_QUESTION_LABEL: dict[str, str] = {
    "nang_suat": "năng suất",
    "sinh_truong": "thời gian sinh trưởng",
    "chong_chiu": "khả năng chống chịu sâu bệnh",
    "hinh_thai": "đặc điểm hình thái",
    "chat_luong": "chất lượng",
    "phong_tru": "cách phòng trừ sâu bệnh và thuốc sử dụng",
    "bon_phan": "kỹ thuật bón phân",
    "tuoi_tieu": "tưới tiêu",
    "canh_tac": "kỹ thuật gieo trồng",
    "buoc_ky_thuat": "kỹ thuật canh tác",
    "khac": "đặc tính",
}


def _build_select_rewrite_sample(
    question: str,
    rel_facts: list[dict[str, Any]],
    distractor_facts: list[dict[str, Any]],
    variant: str,
    rng: random.Random,
) -> dict[str, Any] | None:
    """Sinh 1 mẫu `[SELECT_AND_REWRITE]` với Subset-Fidelity Verification bắt buộc."""
    rel_entries: list[tuple[str, str, list[int]]] = []
    for f in rel_facts:
        conv = _fact_to_single_clause(f)
        if conv is None:
            continue
        _asp, clause, prose = conv
        rel_entries.append((clause, prose, list(f["_pids"])))
    if not rel_entries:
        return None

    dist_entries: list[tuple[str, str, list[int]]] = []
    seen_clauses = {c for c, _, _ in rel_entries}
    for f in distractor_facts:
        conv = _fact_to_single_clause(f)
        if conv is None:
            continue
        _asp, clause, prose = conv
        if clause in seen_clauses:
            continue
        seen_clauses.add(clause)
        dist_entries.append((clause, prose, list(f["_pids"])))
    if variant != "select_all_relevant" and not dist_entries:
        return None

    tagged: list[tuple[bool, str, str, list[int]]] = [
        *[(True, c, p, pids) for c, p, pids in rel_entries],
        *[(False, c, p, pids) for c, p, pids in dist_entries],
    ]
    if len(tagged) < 2 or len(tagged) > 7:
        return None
    rng.shuffle(tagged)

    numbered_lines: list[str] = []
    selected_ids: list[str] = []
    selected_src_parts: list[str] = []
    selected_prose_parts: list[str] = []
    all_pids: set[int] = set()
    for idx, (is_rel, clause, prose, pids) in enumerate(tagged, start=1):
        fid = f"F{idx}"
        numbered_lines.append(f"[{fid}] {clause}")
        all_pids.update(pids)
        if is_rel:
            selected_ids.append(fid)
            selected_src_parts.append(clause)
            selected_prose_parts.append(prose.strip().rstrip("."))

    if not selected_ids:
        return None
    selected_source = " | ".join(selected_src_parts)
    answer = re.sub(r"\s+", " ", ". ".join(selected_prose_parts) + ".").strip()
    if not verify_rewrite_fidelity(selected_source, answer, required_entities=None).ok:
        return None

    return {
        "task": "select_and_rewrite",
        "variant": variant,
        "source_page_ids": sorted(all_pids),
        "system": SYSTEM_SELECT_AND_REWRITE,
        "user": f"Câu hỏi: {question}\nDữ kiện đã khóa:\n" + "\n".join(numbered_lines),
        "assistant": json.dumps({"selected_ids": selected_ids, "answer": answer}, ensure_ascii=False),
    }


_URL_HEADER_RE = re.compile(r"^\s*#|https?://", re.IGNORECASE)
_TAXONOMY_MARK_RE = re.compile(r"\b(?:thuộc phân loại|bao gồm|danh pháp|họ thực vật)\b", re.IGNORECASE)
_VI_STOPWORDS_FILTER: frozenset[str] = frozenset({
    "la", "va", "cua", "cho", "co", "duoc", "trong", "tai", "tu", "voi", "khi", "nao", "gi", "sao",
    "nhu", "the", "bao", "nhieu", "khong", "cac", "nhung", "mot", "hay", "hoac", "theo", "ve",
    "o", "den", "ra", "ban", "biet", "lieu", "thong", "tin", "cay", "giong", "qua", "muc", "so",
    "nguoi", "nong", "dan", "can", "thuc", "hien", "duoi", "day", "sau", "nay", "mo", "ta", "nhac",
})
_SYNTHETIC_NOISE_CLAUSES: tuple[str, ...] = (
    "Lúa (hướng dẫn chung): Biện pháp tưới ngập nông thường được áp dụng để hạn chế cỏ dại",
    "Lúa (hướng dẫn chung): Số vụ lúa trong năm 4 vụ/năm",
    "# Tài liệu tham khảo cây trồng Việt Nam - https://sansangxuatkhau.ppd.gov.vn/thong-tin-san-pham",
    "# Cơ sở dữ liệu bách khoa nông học - https://vi.wikipedia.org/wiki/Nong_nghiep",
    "Cây đậu tương được thuần hóa ở Trung Quốc qua nhiều triều đại tiền phong kiến",
)


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-z0-9]+", norm_vi_key(text))
    return {t for t in toks if len(t) >= 3 and t not in _VI_STOPWORDS_FILTER}


def _build_filter_sample(
    question: str,
    tagged_clauses: list[tuple[bool, str, list[int]]],
    variant: str,
    rng: random.Random,
    *,
    max_total_chars: int = 1650,
    shuffle: bool = True,
) -> dict[str, Any] | None:
    """Sinh 1 mẫu `[FILTER_IRRELEVANT_FACTS]` gọn nhẹ chỉ trả về `{"keep_ids": [...]}`."""
    seen: set[str] = set()
    cleaned: list[tuple[bool, str, list[int]]] = []
    for is_rel, cl, pids in tagged_clauses:
        c = re.sub(r"\s+", " ", str(cl or "")).strip()
        if not c or len(c) < 10 or c in seen:
            continue
        seen.add(c)
        cleaned.append((bool(is_rel), c[:260], list(pids)))
    if len(cleaned) < 2 or len(cleaned) > 10:
        return None
    if shuffle:
        rng.shuffle(cleaned)
    keep_ids: list[str] = []
    numbered: list[str] = []
    all_pids: set[int] = set()
    for idx, (is_rel, c, pids) in enumerate(cleaned, start=1):
        fid = f"F{idx}"
        numbered.append(f"[{fid}] {c}")
        all_pids.update(pids)
        if is_rel:
            keep_ids.append(fid)
    if not keep_ids:
        return None
    user_txt = f"Câu hỏi: {question.strip()}\nDữ kiện:\n" + "\n".join(numbered)
    if len(user_txt) > max_total_chars:
        return None
    return {
        "task": "filter_irrelevant_facts",
        "variant": variant,
        "source_page_ids": sorted(all_pids),
        "system": SYSTEM_FILTER_IRRELEVANT_FACTS,
        "user": user_txt,
        "assistant": json.dumps({"keep_ids": keep_ids}, ensure_ascii=False),
    }


def _collect_dev_graphrag_filter_samples(
    index_dir: Path,
    dev_rows: list[dict[str, Any]],
    forbidden_pids: set[int],
    forbidden_queries: set[str],
    all_dev_facts_pool: list[dict[str, Any]],
    rng: random.Random,
    *,
    target_count: int = 450,
) -> list[dict[str, Any]]:
    """Chạy `WikiCropGraphRAG` offline trên các câu `dev` thật để sinh mẫu lọc đúng phân phối thực tế."""
    from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder, build_query_embedder
    from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    local_idx = LocalGraphRAGIndex(index_dir)
    man = local_idx.manifest
    emb_backend = str(man.get("embedding_backend", "hash"))
    emb_model = str(man.get("embedding_model") or "")
    emb_dim = int(man.get("embedding_dim", 384))
    if emb_backend.lower().startswith("transformers"):
        mdl = emb_backend.split(":", 1)[1].strip() if ":" in emb_backend else (emb_model or "intfloat/multilingual-e5-small")
        emb_obj = LocalTransformersEmbedder(mdl, local_files_only=True)
        embed_fn = emb_obj.embed_query
    else:
        embed_fn, _ = build_query_embedder(emb_backend, emb_model or None, emb_dim)

    engine = WikiCropGraphRAG(
        local_index=local_idx,
        embed_query_fn=embed_fn,
        transport=OfflineEvidenceSynthesizer(),
    )
    out: list[dict[str, Any]] = []
    answer_devs = [
        r for r in dev_rows
        if r.get("expected_behavior") == "answer"
        and not ({int(p) for p in (r.get("page_ids") or [])} & forbidden_pids)
        and norm_vi_key(str(r.get("query") or "")) not in forbidden_queries
    ]
    rng.shuffle(answer_devs)
    for row in answer_devs:
        if len(out) >= target_count:
            break
        q = str(row.get("query") or "").strip()
        pids = sorted({int(p) for p in (row.get("page_ids") or [])})
        res = engine.answer(q, mode="hybrid", top_k=8, include_context=False)
        if res.get("refused"):
            continue
        ans = verbalize_kg_relations(str(res.get("answer") or "").strip())
        clauses = _split_candidate_facts(ans, separator=" | ", max_facts=10)
        if len(clauses) < 3:
            continue
        req_units: list[str] = []
        for u in (row.get("required_answer_units") or []):
            for alt in str(u).split("|"):
                al = norm_vi_key(alt)
                if al:
                    req_units.append(al)
        q_toks = _content_tokens(q)
        base_tagged: list[tuple[bool, str, list[int]]] = []
        for cl in clauses:
            cl_norm = norm_vi_key(cl)
            is_url = bool(_URL_HEADER_RE.search(cl))
            is_tax = bool(_TAXONOMY_MARK_RE.search(cl))
            matches_req = any(ru in cl_norm for ru in req_units)
            tok_overlap = len(q_toks & _content_tokens(cl))
            if is_url:
                keep = False
            elif is_tax or matches_req or tok_overlap >= 1:
                keep = True
            else:
                keep = False
            base_tagged.append((keep, cl, pids))
        if not any(k for k, _, _ in base_tagged):
            continue
        # Bản gốc từ GraphRAG thực tế trên dev
        sm0 = _build_filter_sample(q, base_tagged, "real_dev_graphrag_filter", rng, shuffle=False)
        if sm0 is not None:
            out.append(sm0)
        if len(out) >= target_count:
            break
        # Bản tiêm 1-2 nhiễu điển hình (URL / tưới ngập nông / số vụ / fact cây khác)
        for _aug in range(2):
            if len(out) >= target_count:
                break
            aug_tagged = list(base_tagged)
            n_inj = min(10 - len(aug_tagged), rng.randint(1, 2))
            if n_inj <= 0:
                break
            noise_picks = rng.sample(_SYNTHETIC_NOISE_CLAUSES, k=min(n_inj, len(_SYNTHETIC_NOISE_CLAUSES)))
            for npick in noise_picks:
                aug_tagged.append((False, npick, pids))
            if len(aug_tagged) < 10 and all_dev_facts_pool and rng.random() < 0.5:
                rf = rng.choice(all_dev_facts_pool)
                conv = _fact_to_single_clause(rf)
                if conv is not None and not (_content_tokens(conv[1]) & q_toks):
                    aug_tagged.append((False, conv[1], list(rf["_pids"])))
            sm_aug = _build_filter_sample(q, aug_tagged, "real_dev_graphrag_filter", rng, shuffle=True)
            if sm_aug is not None:
                out.append(sm_aug)
    return out


def build_sft_dataset(
    index_dir: Path,
    out_dir: Path,
    *,
    bench_300_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    unseen_60_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
    seed: int = 42,
    max_rewrite_samples: int = 800,
    max_filter_samples: int = 1800,
    max_extra_entity_routes: int = 1400,
) -> dict[str, Any]:
    rng = random.Random(seed)
    forbidden_pids, forbidden_queries = load_forbidden_sets(bench_300_path, unseen_60_path)

    samples: list[dict[str, Any]] = []
    skipped_forbidden = 0

    def _add_route(
        user_q: str,
        target_q: str,
        mode: str,
        tier: str,
        top_k: int,
        variant: str,
        pids: list[int],
    ) -> bool:
        uq = (user_q or "").strip()
        tq = (target_q or "").strip()
        if not uq or not tq:
            return False
        if norm_vi_key(uq) in forbidden_queries or norm_vi_key(tq) in forbidden_queries:
            return False
        samples.append({
            "task": "normalize_and_route",
            "variant": variant,
            "source_page_ids": pids,
            "system": SYSTEM_NORMALIZE_AND_ROUTE,
            "user": uq,
            "assistant": json.dumps(
                {"normalized_query": tq, "mode": mode, "scope_tier": tier, "top_k": top_k},
                ensure_ascii=False,
            ),
        })
        return True

    # --- TASK 1a: dev_rows từ Benchmark-300 v2.1 (tuyệt đối 0% held_out_test) ---
    bench_rows = [json.loads(ln) for ln in bench_300_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_rows = [r for r in bench_rows if r.get("split") != "held_out_test"]
    for row in dev_rows:
        pids = sorted({int(p) for p in (row.get("page_ids") or [])})
        q_orig = str(row.get("query") or "").strip()
        if not q_orig or (set(pids) & forbidden_pids) or norm_vi_key(q_orig) in forbidden_queries:
            skipped_forbidden += 1
            continue
        mode, tier, tk = _infer_route_label_bucketed(q_orig, str(row.get("hop") or ""))
        # 2x clean_identity để đảm bảo SLM không bị "ngứa tay" sửa câu chuẩn (ACL 2025 / Staruch 2025)
        _add_route(q_orig, q_orig, mode, tier, tk, "clean_identity", pids)
        if rng.random() < 0.65:
            _add_route(q_orig.replace('"', "").replace("“", "").replace("”", ""), q_orig.replace('"', "").replace("“", "").replace("”", ""), mode, tier, tk, "clean_identity", pids)
        # BẮT BUỘC thêm full-sentence no_accent trên dev_rows (khắc phục lỗi 066/068/090/171 ở v4 mà 0% rò rỉ held_out_test!)
        _add_route(_apply_variant(q_orig, rng, "no_accent"), q_orig, mode, tier, tk, "no_accent", pids)
        _add_route(_apply_variant(q_orig, rng, "light_accent_typo"), q_orig, mode, tier, tk, "light_accent_typo", pids)
        _add_route(_apply_variant(q_orig, rng, "partial_no_accent"), q_orig, mode, tier, tk, "partial_no_accent", pids)
        alt_v = rng.choice(["telex_leak", "space_shift", "abbrev"])
        _add_route(_apply_variant(q_orig, rng, alt_v), q_orig, mode, tier, tk, alt_v, pids)

    # --- TASK 1b: Bộ thực thể `dev` an toàn (loại bỏ tuyệt đối trang forbidden) ---
    rels_all = [json.loads(ln) for ln in (index_dir / "relationships.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    safe_dev_ent_pages: dict[str, set[int]] = {}
    safe_dev_crop_names: set[str] = set()
    for r in rels_all:
        props = r.get("props") or {}
        r_pids: set[int] = set()
        spid = props.get("source_page_id")
        if isinstance(spid, int):
            r_pids.add(spid)
        for uid_ev in [props.get("unit_id"), *(props.get("evidence_unit_ids") or [])]:
            pid_ev = _extract_page_id_from_unit_id(str(uid_ev or ""))
            if pid_ev is not None:
                r_pids.add(pid_ev)
        if not r_pids or (r_pids & forbidden_pids):
            continue
        slabel = r.get("src_label")
        if slabel in {"CayTrong", "GiongCay"}:
            sname = str(r.get("src_name") or "").strip()
            if sname:
                safe_dev_ent_pages.setdefault(sname, set()).update(r_pids)
                if slabel == "CayTrong":
                    safe_dev_crop_names.add(sname)

    safe_dev_all = sorted(k for k, pids in safe_dev_ent_pages.items() if pids and not (pids & forbidden_pids))
    safe_dev_crops = sorted(k for k in safe_dev_crop_names if safe_dev_ent_pages.get(k) and not (safe_dev_ent_pages[k] & forbidden_pids))
    rng.shuffle(safe_dev_all)
    rng.shuffle(safe_dev_crops)

    _crop_templates = (
        ("Giống {name} nào được đánh giá cao về chất lượng và đâu là giống có năng suất cao nhất?", "hybrid", "broad", 20),
        ("Trong các giống {name}, đâu là giống ngắn ngày nhất và giống nào chống chịu sâu bệnh tốt nhất?", "hybrid", "broad", 20),
        ("Cây {name} thường hay bị bệnh gì nhất và dùng thuốc nào để phòng trừ hiệu quả?", "hybrid", "balanced", 12),
        ("Tổng hợp các giống {name} nổi bật cùng đặc điểm năng suất và vùng trồng phù hợp?", "global", "broad", 26),
        ("Liệt kê toàn bộ kỹ thuật canh tác và sâu bệnh phổ biến nhất trên cây {name}?", "global", "broad", 26),
    )
    _dev_templates = (
        ("Cho biết năng suất của {name}?", "local", "narrow", 5),
        ("Cho biết năng suất và thời gian sinh trưởng của {name}?", "local", "narrow", 5),
        ("Giống {name} thuộc họ thực vật nào và có nguồn gốc từ đâu?", "hybrid", "balanced", 12),
        ("Tài liệu ghi nhận xuất xứ và đơn vị chọn tạo của \"{name}\" là gì?", "local", "narrow", 5),
        ("Các biện pháp kỹ thuật canh tác và phòng trừ sâu bệnh cho {name}?", "hybrid", "balanced", 12),
        ("So sánh đặc tính chống chịu và năng suất của {name} với các giống khác?", "hybrid", "broad", 20),
        ("Tổng hợp toàn bộ thông tin canh tác và sâu bệnh phổ biến của {name}?", "global", "broad", 26),
        ("Cho hỏi {name} trồng ở đâu thích hợp nhất và thời gian sinh trưởng bao nhiêu ngày?", "local", "balanced", 8),
        ("Đâu là ưu điểm nổi bật về năng suất, chất lượng và khả năng chống chịu của {name}?", "hybrid", "balanced", 12),
        ("Thông số đo được về nhiệt độ sinh trưởng và thời gian sinh trưởng của {name} là bao nhiêu?", "local", "balanced", 8),
        ("Quy trình canh tác phần thời vụ gieo trồng đối với cây {name} quy định thông số gì?", "local", "balanced", 8),
        ("Giống {name} nào chịu hạn tốt nhất và thời gian sinh trưởng ngắn nhất?", "hybrid", "broad", 20),
    )
    # Pool biến thể v5 (nâng full no_accent lên ~8–9%, kết hợp partial thành ~18–20% đúng khuyến nghị NotebookLM)
    _var_pool = (
        "clean_identity", "clean_identity", "clean_identity", "clean_identity",
        "light_accent_typo", "light_accent_typo", "light_accent_typo",
        "partial_no_accent", "no_accent", "no_accent",
        "telex_leak", "space_shift",
    )

    extra_added = 0
    for name in safe_dev_crops:
        if extra_added >= max_extra_entity_routes // 3:
            break
        pids_n = sorted(safe_dev_ent_pages[name])
        tpl, t_mode, t_tier, t_tk = rng.choice(_crop_templates)
        q_clean = tpl.format(name=name)
        prot = (name,)
        # Luôn có 1 mẫu sạch + 1 mẫu lỗi nhẹ/Telex/space
        if _add_route(q_clean, q_clean, t_mode, t_tier, t_tk, "clean_identity", pids_n):
            extra_added += 1
        v_pick = rng.choice(("light_accent_typo", "partial_no_accent", "telex_leak", "space_shift"))
        if _add_route(_apply_variant(q_clean, rng, v_pick, extra_protected=prot), q_clean, t_mode, t_tier, t_tk, v_pick, pids_n):
            extra_added += 1

    for name in safe_dev_all:
        if extra_added >= max_extra_entity_routes:
            break
        pids_n = sorted(safe_dev_ent_pages[name])
        tpl, t_mode, t_tier, t_tk = rng.choice(_dev_templates)
        q_clean = tpl.format(name=name)
        prot = (name,)
        v1 = rng.choice(_var_pool)
        if _add_route(_apply_variant(q_clean, rng, v1, extra_protected=prot), q_clean, t_mode, t_tier, t_tk, v1, pids_n):
            extra_added += 1
        if extra_added >= max_extra_entity_routes:
            break
        v2 = rng.choice(_var_pool)
        if v2 == v1:
            v2 = "clean_identity" if v1 != "clean_identity" else "light_accent_typo"
        if _add_route(_apply_variant(q_clean, rng, v2, extra_protected=prot), q_clean, t_mode, t_tier, t_tk, v2, pids_n):
            extra_added += 1

    # --- TASK 1c: Viết tắt ngắn (<= 10% cap) cân bằng với câu sạch chứa đơn vị/mã ngắn (`pH`, `kg`, `cm`, `ST25`) ---
    abbrev_short_templates = (
        ("ns {name} la bn", "Năng suất {name} là bao nhiêu?", "local", "narrow", 5),
        ("ns {name} vu dx bn", "Năng suất {name} vụ Đông Xuân là bao nhiêu?", "local", "narrow", 5),
        ("tgst {name} la bn ngay", "Thời gian sinh trưởng {name} là bao nhiêu ngày?", "local", "narrow", 5),
        ("tgst {name} vu ht", "Thời gian sinh trưởng {name} vụ Hè Thu là bao nhiêu?", "local", "narrow", 5),
        ("ns va tgst {name}", "Năng suất và thời gian sinh trưởng của {name} là bao nhiêu?", "local", "narrow", 5),
        ("hc bvtv phong tru benh tren {name}", "Hoạt chất bảo vệ thực vật phòng trừ bệnh trên {name} là gì?", "hybrid", "balanced", 12),
        ("{name} chiu man o dbscl ntn", "{name} chịu mặn ở Đồng bằng sông Cửu Long như thế nào?", "local", "balanced", 8),
        ("ns {name} co cao ko", "Năng suất {name} có cao không?", "local", "narrow", 5),
    )
    abbrev_added = 0
    for name in safe_dev_all:
        if abbrev_added >= 160:
            break
        tpl_in, tpl_out, t_mode, t_tier, t_tk = rng.choice(abbrev_short_templates)
        q_in = tpl_in.format(name=strip_vi_accents(name).lower())
        q_out = tpl_out.format(name=name)
        if _add_route(q_in, q_out, t_mode, t_tier, t_tk, "abbrev", sorted(safe_dev_ent_pages[name])):
            abbrev_added += 1

    # Cặp sạch bảo vệ đơn vị đo, mã kỹ thuật, thương hiệu (`WikiCrop`, `pH`, `kg/ha`, `cm`, `v2`)
    brand_code_identity = (
        ("Tổng hợp toàn bộ các nhóm cây trồng chính trong WikiCrop?", "global", "broad", 26),
        ("tong hop toan bo cac nhom cay trong chinh trong WikiCrop", "Tổng hợp toàn bộ các nhóm cây trồng chính trong WikiCrop?", "global", "broad", 26),
        ("tong hop cac nhom cay trong chinh trong wikicrop", "Tổng hợp các nhóm cây trồng chính trong WikiCrop?", "global", "broad", 26),
        ("Liệt kê các họ thực vật phổ biến nhất trong kho dữ liệu WikiCrop-KG?", "global", "broad", 26),
        ("Cho biết mức pH đất thích hợp (kg/ha phân bón) cho cây trồng?", "local", "balanced", 8),
        ("Phân bón NPK 16-16-8 dùng bao nhiêu kg/ha và cách mặt đất bao nhiêu cm?", "local", "narrow", 5),
        ("Giống ST25 đạt năng suất bao nhiêu tấn/ha ở vụ Đông Xuân?", "local", "narrow", 5),
        ("Giống OM5451 và ST24 có chiều cao cây bao nhiêu cm?", "local", "narrow", 5),
        ("Tóm tắt các nhóm sâu bệnh chính trong WikiCrop-KG và hoạt chất đặc trị?", "global", "broad", 26),
        ("AgriBase-VN ghi nhận năng suất của giống HQ2000 là bao nhiêu tấn/ha?", "local", "narrow", 5),
        ("Lúa ST25 khác gì so với ST24 về thời gian sinh trưởng và năng suất?", "hybrid", "balanced", 12),
        ("Thuốc Karate 2.5EC có dùng được ở nồng độ 10 ml/bình hay không?", "local", "narrow", 5),
    )
    for item in brand_code_identity:
        if len(item) == 4:
            q_s, m, t, k = item
            _add_route(q_s, q_s, m, t, k, "clean_identity", [])
        else:
            q_in, q_out, m, t, k = item
            _add_route(q_in, q_out, m, t, k, "clean_identity", [])

    # --- TASK 1d: Cặp tương phản phủ định (Contrastive Negation Minimal-Pairs — chống lật `không` -> `khuyến cáo`) ---
    neg_templates = (
        ("Cây {name} hay bị bệnh gì và không liên quan tới sâu đục thân thì dùng thuốc nào phòng trừ?", "hybrid", "balanced", 12),
        ("Giống {name} có chịu được ngập úng hay không và trồng vụ nào phù hợp?", "local", "balanced", 8),
        ("Trong các giống {name}, giống nào ít bị sâu bệnh nhất và chưa ghi nhận nhiễm đạo ôn?", "hybrid", "broad", 20),
        ("Năng suất {name} khác với giống địa phương ở điểm nào và có nên bón thêm đạm không?", "hybrid", "balanced", 12),
        ("Nếu không dùng thuốc hóa học thì phòng trừ rầy hại trên {name} bằng cách nào?", "hybrid", "balanced", 12),
        ("{name} chưa ra hoa vào mùa mưa có phải do thiếu nước hay không?", "local", "balanced", 8),
    )
    neg_added = 0
    for name in (safe_dev_crops + safe_dev_all):
        if neg_added >= 120:
            break
        tpl, t_mode, t_tier, t_tk = rng.choice(neg_templates)
        q_clean = tpl.format(name=name)
        pids_n = sorted(safe_dev_ent_pages[name])
        # Cặp 1: clean identity (giữ nguyên cực tính)
        if _add_route(q_clean, q_clean, t_mode, t_tier, t_tk, "clean_identity", pids_n):
            neg_added += 1
        # Cặp 2: lỗi Telex / lệch dấu cách ở vùng `không liên quan` / `không` / `chưa` / `ít bị`
        noisy_neg = _apply_variant(q_clean, rng, rng.choice(["space_shift", "telex_leak", "partial_no_accent"]), extra_protected=(name,))
        if _add_route(noisy_neg, q_clean, t_mode, t_tier, t_tk, "negation", pids_n):
            neg_added += 1

    # Cặp tương phản phủ định trực tiếp dạng `khon glieen quan` (phủ định dưới lệch dấu cách — sửa lỗi biên v4)
    neg_space_pairs = (
        ("cây đậu tương bị bệnh gì và khon glieen quan tới sâu đục thân thì dùng thuốc nào", "Cây Đậu tương bị bệnh gì và không liên quan tới sâu đục thân thì dùng thuốc nào?", "hybrid", "balanced", 12),
        ("giống ngô nào chịu hạn tốt nhất và khon glieen quan đến vùng ngập úng", "Giống ngô nào chịu hạn tốt nhất và không liên quan đến vùng ngập úng?", "hybrid", "broad", 20),
        ("cho hỏi cà phê khon glieen quan tới bệnh gỉ sắt thì cần chú ý sâu bệnh nào", "Cho hỏi cà phê không liên quan tới bệnh gỉ sắt thì cần chú ý sâu bệnh nào?", "hybrid", "balanced", 12),
        ("cây cam hay bị bện gì và khong chiu duoc ngập úng thì nên trồng đất nào", "Cây cam hay bị bệnh gì và không chịu được ngập úng thì nên trồng đất nào?", "hybrid", "balanced", 12),
        ("giống lạc nào chiu hạn tốc nhất và chưa ghi nhận nhiễm bệnh héo xanh", "Giống lạc nào chịu hạn tốt nhất và chưa ghi nhận nhiễm bệnh héo xanh?", "hybrid", "broad", 20),
        ("đậu phộng nào chiu lạnh tốc nhất và thời gian sinh trưởng ngắn nhất", "Đậu phộng nào chịu lạnh tốt nhất và thời gian sinh trưởng ngắn nhất?", "hybrid", "broad", 20),
    )
    for u_n, t_n, m_n, tr_n, k_n in neg_space_pairs:
        _add_route(u_n, t_n, m_n, tr_n, k_n, "negation", [])

    # --- TASK 1e: Nonce-Word / Synthetic OOD Copy Augmentation (3-5% — rèn copy-head, chống bịa tên cây OOD) ---
    ood_entities = (
        ("cây Kalenor Tây Nguyên", "cay kalenor tay nguyen"),
        ("giống Zorvex-42", "giong zorvex-42"),
        ("cây Valenta Bắc Bộ", "cay valenta bac bo"),
        ("cây Moringa Ấn Độ", "cay moringa an do"),
        ("cây Quinoa Andes", "cay quinoa andes"),
        ("cây Baobab châu Phi", "cay baobab chau phi"),
        ("cây Macca Đắk Lắk", "cay macca dak lak"),
        ("cây Chùm ngây Ninh Thuận", "cay chum ngay ninh thuan"),
        ("giống Laveno-7B", "giong laveno-7b"),
        ("cây Talora miền Trung", "cay talora mien trung"),
        ("cây Nopal Mexico", "cay nopal mexico"),
        ("cây Salvia sa mạc", "cay salvia sa mac"),
        ("cây Taramira ôn đới", "cay taramira on doi"),
        ("cây Argan Maroc", "cay argan maroc"),
        ("giống Koralis-12", "giong koralis-12"),
        ("cây Cacao rừng cổ", "cay cacao rung co"),
    )
    ood_templates = (
        ("Mật độ trồng {ood} là bao nhiêu?", "mat do trong {ood_ascii} la bao nhieu", "local", "narrow", 5),
        ("Kỹ thuật bón phân và tưới nước cho {ood}?", "ky thuat bon phan va tuoi nuoc cho {ood_ascii}", "local", "balanced", 8),
        ("Cho hỏi {ood} hay bị sâu bệnh gì và dùng thuốc nào phòng trừ?", "cho hoi {ood_ascii} hay bi sau benh gi va dung thuoc nao phong tru", "hybrid", "balanced", 12),
        ("Đặc điểm sinh thái và thời gian thu hoạch của {ood}?", "dac diem sinh thai va thoi gian thu hoach cua {ood_ascii}", "local", "narrow", 5),
        ("Điều kiện pH đất thích hợp để trồng {ood} là bao nhiêu?", "dieu kien ph dat thich hop de trong {ood_ascii} la bao nhieu", "local", "narrow", 5),
    )
    for ood_canon, ood_ascii in ood_entities:
        for tpl_c, tpl_a, m, t, k in ood_templates[:4]:
            qc = tpl_c.format(ood=ood_canon)
            qa = tpl_a.format(ood_ascii=ood_ascii)
            # Bản clean identity giữ nguyên 100% thực thể lạ
            _add_route(qc, qc, m, t, k, "ood_copy", [])
            # Bản chỉ bỏ dấu các từ tiếng Việt, vẫn GIỮ thực thể lạ không bịa sang cây khác
            _add_route(qa, qc, m, t, k, "ood_copy", [])
            # Bản lỗi nhẹ xung quanh thực thể lạ (khóa chặt span OOD)
            qn = _apply_variant(qc, rng, rng.choice(["light_accent_typo", "telex_leak"]), extra_protected=(ood_canon,))
            _add_route(qn, qc, m, t, k, "ood_copy", [])

    # --- TASK 1f: Câu hỏi tổng hợp & câu ghép đa ý chuẩn (đa cây trồng, 0% trùng câu test) ---
    extra_multi = (
        ("Giống ngô nào chịu hạn tốt nhất và đâu là giống có thời gian sinh trưởng ngắn nhất?", "hybrid", "broad", 20),
        ("Cà phê nào chất lượng hạt ngon và đâu là giống năng suất cao nhất?", "hybrid", "broad", 20),
        ("Trong các giống xoài, đâu là giống ít xơ và năng suất ổn định nhất?", "hybrid", "broad", 20),
        ("So sánh năng suất giữa các giống chè và đâu là giống có hương thơm đặc trưng nhất?", "hybrid", "broad", 20),
        ("Thanh long nào vị ngọt nhất và đâu là kỹ thuật cắt tỉa cành hiệu quả?", "hybrid", "broad", 20),
        ("Cho hỏi cây xoài trồng ở đâu hợp nhất và thu hoạch tháng mấy?", "local", "balanced", 8),
        ("Mật độ trồng tiêu là bao nhiêu và nên bón phân gì cho tốt?", "local", "balanced", 8),
        ("Cây cam thường mắc bệnh gì vào mùa mưa và nên dùng hoạt chất nào để xử lý?", "hybrid", "balanced", 12),
        ("Tổng hợp toàn cảnh sâu bệnh trên nhiều loại cây ăn quả?", "global", "broad", 26),
        ("Khái quát các giống lúa chịu mặn phổ biến?", "global", "broad", 26),
    )
    for qc, m, t, k in extra_multi:
        _add_route(qc, qc, m, t, k, "clean_identity", [])
        _add_route(_apply_variant(qc, rng, "light_accent_typo"), qc, m, t, k, "light_accent_typo", [])
        _add_route(_apply_variant(qc, rng, "telex_leak"), qc, m, t, k, "telex_leak", [])
        _add_route(_apply_variant(qc, rng, "space_shift"), qc, m, t, k, "space_shift", [])

    # --- TASK 1g: Mixed-accented preservation (~60 mẫu: tên cây/giống có dấu sạch nằm cạnh lỗi ở chỗ khác) ---
    mixed_preserve_templates = (
        ("Cây {name} hay bị beenhj gì và khon glieen quan tới sâu đục thân thì dungf thuôc nào?", "Cây {name} hay bị bệnh gì và không liên quan tới sâu đục thân thì dùng thuốc nào?", "hybrid", "balanced", 12),
        ("Giống {name} có chiu hạn tốc nhất và thoi gian sinh trưởng ngắn nhất không?", "Giống {name} có chịu hạn tốt nhất và thời gian sinh trưởng ngắn nhất không?", "hybrid", "broad", 20),
        ("cho hỏi {name} trồng ở daau hợp nhất va thu hoạch tháng mấy?", "Cho hỏi {name} trồng ở đâu hợp nhất và thu hoạch tháng mấy?", "local", "balanced", 8),
        ("{name} đạt năng xuất bao nhiêu tấn/ha va co kháng đạo ôn ko?", "{name} đạt năng suất bao nhiêu tấn/ha và có kháng đạo ôn không?", "local", "balanced", 8),
    )
    mixed_added = 0
    multi_word_dev = [nm for nm in (safe_dev_crops + safe_dev_all) if len(nm.split()) >= 2 and nm != strip_vi_accents(nm)]
    rng.shuffle(multi_word_dev)
    for name in multi_word_dev:
        if mixed_added >= 60:
            break
        tpl_in, tpl_out, t_mode, t_tier, t_tk = rng.choice(mixed_preserve_templates)
        if _add_route(
            tpl_in.format(name=name),
            tpl_out.format(name=name),
            t_mode,
            t_tier,
            t_tk,
            "mixed_accent_preserve",
            sorted(safe_dev_ent_pages[name]),
        ):
            mixed_added += 1

    # --- TASK 2 & 3: Chuẩn bị pool facts `dev` an toàn ---
    facts = [json.loads(ln) for ln in (index_dir / "facts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    safe_dev_facts_by_subj: dict[str, list[dict[str, Any]]] = {}
    for f in facts:
        if f.get("source_quarantined") or f.get("ocr_temp_suspect"):
            continue
        if f.get("regulatory_status") == "banned_or_withdrawn_vn":
            continue
        evs = f.get("evidence") or []
        f_pids: set[int] = set()
        for ev in evs:
            if isinstance(ev, dict):
                pid = _extract_page_id_from_unit_id(str(ev.get("unit_id") or ""))
                if pid is not None:
                    f_pids.add(pid)
        if not f_pids or (f_pids & forbidden_pids):
            skipped_forbidden += 1
            continue
        subj = str(f.get("subject_name") or "").strip()
        if not subj:
            continue
        f_copy = dict(f)
        f_copy["_pids"] = sorted(f_pids)
        safe_dev_facts_by_subj.setdefault(subj, []).append(f_copy)

    subjects = list(safe_dev_facts_by_subj.keys())
    rng.shuffle(subjects)
    synth = OfflineEvidenceSynthesizer()

    all_dev_facts_pool: list[dict[str, Any]] = [
        f for s_list in safe_dev_facts_by_subj.values() for f in s_list
    ]
    subj_asp_map: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for subj, s_list in safe_dev_facts_by_subj.items():
        for f in s_list:
            conv = _fact_to_single_clause(f)
            if conv is None:
                continue
            subj_asp_map.setdefault(subj, {}).setdefault(conv[0], []).append(f)

    # --- TASK 2: [FILTER_IRRELEVANT_FACTS] (High-Recall JSON {"keep_ids": [...]}) ---
    filter_samples: list[dict[str, Any]] = []

    # 2a) Real dev GraphRAG filter (~450 mẫu, 4-10 facts thực tế từ GraphRAG offline trên tập dev)
    real_dev_target = int(max_filter_samples * 0.25)
    filter_samples.extend(
        _collect_dev_graphrag_filter_samples(
            index_dir,
            dev_rows,
            forbidden_pids,
            forbidden_queries,
            all_dev_facts_pool,
            rng,
            target_count=real_dev_target,
        )
    )

    # 2b) Taxonomy multi-hop chain retention (~450 mẫu, 4-9 facts, luôn giữ 100% mắt xích phân loại)
    tax_rels_by_src: dict[str, list[tuple[str, list[int]]]] = {}
    parent_bao_gom: dict[str, list[tuple[str, list[int]]]] = {}
    for r in rels_all:
        rt = str(r.get("rel_type") or "")
        if rt not in {"THUOC_PHAN_LOAI", "BAO_GOM"}:
            continue
        props = r.get("props") or {}
        rpids: set[int] = set()
        spid = props.get("source_page_id")
        if isinstance(spid, int):
            rpids.add(spid)
        for uid_ev in [props.get("unit_id"), *(props.get("evidence_unit_ids") or [])]:
            pid_ev = _extract_page_id_from_unit_id(str(uid_ev or ""))
            if pid_ev is not None:
                rpids.add(pid_ev)
        if not rpids or (rpids & forbidden_pids):
            continue
        sn = str(r.get("src_name") or "").strip()
        dn = str(r.get("dst_name") or "").strip()
        if not sn or not dn:
            continue
        cl = verbalize_kg_relations(f"{sn} {rt} {dn}")
        if rt == "THUOC_PHAN_LOAI":
            tax_rels_by_src.setdefault(sn, []).append((cl, sorted(rpids)))
        else:
            parent_bao_gom.setdefault(dn, []).append((cl, sorted(rpids)))

    tax_target = len(filter_samples) + int(max_filter_samples * 0.25)
    tax_srcs = list(tax_rels_by_src.keys())
    rng.shuffle(tax_srcs)
    tax_q_templates = (
        'Về phân loại thực vật học, "{name}" thuộc họ thực vật nào và mang danh pháp loài nào?',
        'Tên khoa học đầy đủ của loài và họ thực vật chứa "{name}" được ghi nhận là gì?',
        'Trong hệ thống phân loại, "{name}" được xếp vào bộ và họ nào, cùng tên loài ra sao?',
        'Phân loại sinh học của "{name}" gồm những bậc nào?',
    )
    for sn in tax_srcs:
        if len(filter_samples) >= tax_target:
            break
        chain: list[tuple[bool, str, list[int]]] = []
        base_links = tax_rels_by_src[sn][:3]
        for cl, rpids in base_links:
            chain.append((True, cl, rpids))
            # Nối thêm cạnh cha BAO_GOM để giữ nguyên chuỗi họ -> chi -> loài
            parts = cl.split(" thuộc phân loại ")
            if len(parts) == 2 and parts[1] in parent_bao_gom:
                pcl, ppids = rng.choice(parent_bao_gom[parts[1]])
                chain.append((True, pcl, ppids))
        if len(chain) < 2:
            continue
        # Thêm 1-3 nhiễu rõ ràng (tiêu đề URL, tưới ngập nông, fact sâu bệnh cây khác)
        n_noise = rng.randint(1, 3)
        for npick in rng.sample(_SYNTHETIC_NOISE_CLAUSES, k=min(n_noise, len(_SYNTHETIC_NOISE_CLAUSES))):
            chain.append((False, npick, []))
        if len(chain) < 4 and all_dev_facts_pool:
            rf = rng.choice(all_dev_facts_pool)
            conv = _fact_to_single_clause(rf)
            if conv is not None and sn.lower() not in conv[1].lower():
                chain.append((False, conv[1], list(rf["_pids"])))
        q_tax = rng.choice(tax_q_templates).format(name=sn)
        if norm_vi_key(q_tax) in forbidden_queries:
            continue
        sm_tax = _build_filter_sample(q_tax, chain, "taxonomy_multihop_keep", rng, shuffle=True)
        if sm_tax is not None:
            filter_samples.append(sm_tax)

    # 2c) Aspect drop noise (~550 mẫu: 2-5 facts đúng khía cạnh + 1-3 nhiễu rõ ràng)
    aspect_target = len(filter_samples) + int(max_filter_samples * 0.305)
    noise_candidates = [
        f for f in all_dev_facts_pool
        if (_fact_to_single_clause(f) or ("", "", ""))[0] in {"tuoi_tieu", "buoc_ky_thuat", "hinh_thai", "khac"}
    ]
    for subj in subjects:
        if len(filter_samples) >= aspect_target:
            break
        amap = subj_asp_map.get(subj) or {}
        focus_asps = [a for a in ("nang_suat", "chat_luong", "phong_tru", "chong_chiu", "sinh_truong", "bon_phan") if a in amap]
        if not focus_asps:
            continue
        picked_asps = rng.sample(focus_asps, k=min(len(focus_asps), rng.randint(1, 2)))
        tagged_asp: list[tuple[bool, str, list[int]]] = []
        for a in picked_asps:
            for f in amap[a][:2]:
                conv = _fact_to_single_clause(f)
                if conv is not None:
                    tagged_asp.append((True, conv[1], list(f["_pids"])))
        if len(tagged_asp) < 2:
            # Bổ sung thêm fact cùng chủ đề để tránh cắt cụt quá mạnh
            extra_same = [f for a in amap if a in picked_asps for f in amap[a]][:3]
            for f in extra_same:
                conv = _fact_to_single_clause(f)
                if conv is not None:
                    tagged_asp.append((True, conv[1], list(f["_pids"])))
        if not tagged_asp:
            continue
        # Bổ sung 1-2 nhiễu từ bảng mẫu / tưới tiêu / số vụ / cây khác
        if rng.random() < 0.7:
            for npick in rng.sample(_SYNTHETIC_NOISE_CLAUSES, k=rng.randint(1, 2)):
                tagged_asp.append((False, npick, []))
        if noise_candidates and len(tagged_asp) < 8:
            for rf in rng.sample(noise_candidates, k=min(2, len(noise_candidates))):
                if rf.get("subject_name") != subj:
                    conv = _fact_to_single_clause(rf)
                    if conv is not None:
                        tagged_asp.append((False, conv[1], list(rf["_pids"])))
        lbls = [_ASPECT_QUESTION_LABEL[a] for a in picked_asps]
        q_txt = f"Cho biết {' và '.join(lbls)} của {subj}?"
        if norm_vi_key(q_txt) in forbidden_queries:
            continue
        sm_a = _build_filter_sample(q_txt, tagged_asp, "aspect_drop_noise", rng, shuffle=True)
        if sm_a is not None:
            filter_samples.append(sm_a)

    # 2d) Broad keep-all (~350 mẫu, 4-10 facts, câu hỏi tổng hợp/so sánh giữ toàn bộ)
    for subj in subjects:
        if len(filter_samples) >= max_filter_samples:
            break
        s_list = safe_dev_facts_by_subj[subj]
        if len(s_list) < 4:
            continue
        picked = rng.sample(s_list, k=min(len(s_list), rng.randint(4, 8)))
        tagged_all: list[tuple[bool, str, list[int]]] = []
        asps_lbl: list[str] = []
        for f in picked:
            conv = _fact_to_single_clause(f)
            if conv is not None:
                tagged_all.append((True, conv[1], list(f["_pids"])))
                asps_lbl.append(_ASPECT_QUESTION_LABEL.get(conv[0], "đặc tính"))
        if len(tagged_all) < 4:
            continue
        q_all = f"Tổng hợp đầy đủ thông tin và so sánh các đặc tính của {subj}?"
        if norm_vi_key(q_all) in forbidden_queries:
            continue
        sm_all = _build_filter_sample(q_all, tagged_all, "broad_keep_all", rng, shuffle=True)
        if sm_all is not None:
            filter_samples.append(sm_all)

    # Nếu chưa đủ target, bổ sung thêm câu so sánh 2 giống (keep-all 4-8 facts)
    attempts = 0
    while len(filter_samples) < max_filter_samples and attempts < 1500 and len(subjects) >= 2:
        attempts += 1
        s_a, s_b = rng.sample(subjects, 2)
        pool_a = safe_dev_facts_by_subj[s_a][:3]
        pool_b = safe_dev_facts_by_subj[s_b][:3]
        tagged_ab: list[tuple[bool, str, list[int]]] = []
        for f in [*pool_a, *pool_b]:
            conv = _fact_to_single_clause(f)
            if conv is not None:
                tagged_ab.append((True, conv[1], list(f["_pids"])))
        if len(tagged_ab) < 4:
            continue
        q_ab = f"So sánh toàn bộ thông tin giữa {s_a} và {s_b}?"
        if norm_vi_key(q_ab) in forbidden_queries:
            continue
        sm_ab = _build_filter_sample(q_ab, tagged_ab, "broad_keep_all", rng, shuffle=True)
        if sm_ab is not None:
            filter_samples.append(sm_ab)

    samples.extend(filter_samples)

    # --- TASK 3: [REWRITE_LOCKED_FACTS] (~800 mẫu chunked <= 380 chars, 100% Subset-Fidelity verified) ---
    rewrite_samples: list[dict[str, Any]] = []
    for subj in subjects:
        s_facts = safe_dev_facts_by_subj[subj]
        if not s_facts:
            continue
        rng.shuffle(s_facts)
        for start in range(0, min(len(s_facts), 9), 3):
            chunk = s_facts[start : start + rng.randint(1, 3)]
            if not chunk:
                continue
            pair = _compose_coherent_rewrite(chunk, rng)
            if pair is None:
                continue
            src_txt, target_txt = pair
            if len(src_txt) > 380:
                continue
            pids_used = sorted({pid for f in chunk for pid in f["_pids"]})
            if set(pids_used) & forbidden_pids:
                continue
            rewrite_samples.append({
                "task": "rewrite_locked_facts",
                "variant": "rewrite",
                "source_page_ids": pids_used,
                "system": SYSTEM_REWRITE_LOCKED_FACTS,
                "user": f"Dữ kiện đã khóa:\n{src_txt}",
                "assistant": target_txt,
            })
            if len(rewrite_samples) >= int(max_rewrite_samples * 0.65):
                break
        if len(rewrite_samples) >= int(max_rewrite_samples * 0.65):
            break

    multi_subj_pool = [s for s in subjects if safe_dev_facts_by_subj[s]]
    for _ in range(min(220, len(multi_subj_pool) * 2)):
        if len(rewrite_samples) >= int(max_rewrite_samples * 0.85):
            break
        s_pair = rng.sample(multi_subj_pool, 2)
        f_a = rng.choice(safe_dev_facts_by_subj[s_pair[0]])
        f_b = rng.choice(safe_dev_facts_by_subj[s_pair[1]])
        pair_ab = _compose_coherent_rewrite([f_a, f_b], rng)
        if pair_ab is None:
            continue
        src_ab, tgt_ab = pair_ab
        if len(src_ab) > 380:
            continue
        pids_ab = sorted({pid for f in (f_a, f_b) for pid in f["_pids"]})
        if set(pids_ab) & forbidden_pids:
            continue
        rewrite_samples.append({
            "task": "rewrite_locked_facts",
            "variant": "rewrite_multi_subj",
            "source_page_ids": pids_ab,
            "system": SYSTEM_REWRITE_LOCKED_FACTS,
            "user": f"Dữ kiện đã khóa:\n{src_ab}",
            "assistant": tgt_ab,
        })

    for subj in subjects[:160]:
        if len(rewrite_samples) >= max_rewrite_samples:
            break
        s_facts = safe_dev_facts_by_subj[subj][:4]
        draft = synth.synthesize(f"Đặc điểm và kỹ thuật đối với {subj}?", s_facts)
        if not draft or " | " not in draft or len(draft) > 380:
            continue
        clean_parts = [p.strip().rstrip(".") for p in draft.split(" | ") if p.strip()]
        if len(clean_parts) < 2:
            continue
        target_draft = ". ".join(clean_parts) + "."
        if verify_rewrite_fidelity(draft, target_draft).ok:
            pids_used = sorted({pid for f in s_facts for pid in f["_pids"]})
            rewrite_samples.append({
                "task": "rewrite_locked_facts",
                "variant": "rewrite_synth",
                "source_page_ids": pids_used,
                "system": SYSTEM_REWRITE_LOCKED_FACTS,
                "user": f"Dữ kiện đã khóa:\n{draft}",
                "assistant": target_draft,
            })

    samples.extend(rewrite_samples)
    rng.shuffle(samples)

    val_count = max(120, int(len(samples) * 0.1))
    val_rows = samples[:val_count]
    train_rows = samples[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    (out_dir / "val.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    task1_vars = Counter(r["variant"] for r in samples if r["task"] == "normalize_and_route")
    task1_total = sum(task1_vars.values()) or 1
    filter_vars = Counter(r["variant"] for r in samples if r["task"] == "filter_irrelevant_facts")
    meta = {
        "version": "v6_filter_and_rewrite",
        "index_dir": str(index_dir),
        "total": len(samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "task_counts": {
            "normalize_and_route": sum(1 for r in samples if r["task"] == "normalize_and_route"),
            "filter_irrelevant_facts": sum(1 for r in samples if r["task"] == "filter_irrelevant_facts"),
            "rewrite_locked_facts": sum(1 for r in samples if r["task"] == "rewrite_locked_facts"),
        },
        "task1_variant_counts": dict(sorted(task1_vars.items())),
        "task1_variant_shares": {k: round(v / task1_total, 4) for k, v in sorted(task1_vars.items())},
        "filter_variant_counts": dict(sorted(filter_vars.items())),
        "forbidden_page_ids_count": len(forbidden_pids),
        "forbidden_queries_count": len(forbidden_queries),
        "skipped_forbidden_items": skipped_forbidden,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build research-backed leak-free v6 SFT dataset for WikiCrop SLM.")
    parser.add_argument("--index-dir", default="")
    parser.add_argument("--out-dir", default="data/slm_sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rewrite-samples", type=int, default=800)
    parser.add_argument("--max-filter-samples", type=int, default=1800)
    parser.add_argument("--max-extra-entity-routes", type=int, default=1400)
    args = parser.parse_args()

    idx = Path(args.index_dir) if args.index_dir else (
        Path("data/graphrag_index_v57") if Path("data/graphrag_index_v57").exists() else Path("data/graphrag_index_v56")
    )
    meta = build_sft_dataset(
        idx,
        Path(args.out_dir),
        seed=args.seed,
        max_rewrite_samples=args.max_rewrite_samples,
        max_filter_samples=args.max_filter_samples,
        max_extra_entity_routes=args.max_extra_entity_routes,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
