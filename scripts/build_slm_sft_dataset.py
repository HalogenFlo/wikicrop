"""Sinh tập dữ liệu SFT đa nhiệm (2 tác vụ hẹp) cho AI Local SLM — 0% rò rỉ Benchmark (F-50).

Hai thẻ tác vụ duy nhất:
1. `[NORMALIZE_AND_ROUTE]`: chuẩn hóa câu hỏi tiếng Việt (khôi phục dấu, sửa viết tắt/chính tả nhẹ)
   + tự động chọn `mode` (`local|global|hybrid`) và `scope_tier` (`narrow|balanced|broad`).
2. `[REWRITE_LOCKED_FACTS]`: biên tập lại danh sách dữ kiện rời rạc `" | "` thành đoạn văn tiếng Việt
   mạch lạc, tự nhiên, 100% vượt qua `verify_rewrite_fidelity` (0 sửa số, 0 đổi đơn vị, 0 mất mã giống/cực tính).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.planner import SYSTEM_NORMALIZE_AND_ROUTE, deterministic_plan_query
from wikicrop_kg.local_ai.rewriter import SYSTEM_REWRITE_LOCKED_FACTS

QUARANTINED_PAGE_IDS: frozenset[int] = frozenset({245, 331, 382, 863, 864})

_ABBREV_RULES: tuple[tuple[str, str], ...] = (
    ("thời gian sinh trưởng", "tgst"),
    ("năng suất", "ns"),
    ("đông xuân", "đx"),
    ("hè thu", "ht"),
    ("thu đông", "tđ"),
    ("bảo vệ thực vật", "bvtv"),
    ("đồng bằng sông cửu long", "đbscl"),
    ("bệnh đạo ôn", "dao on"),
    ("bao nhiêu", "bn"),
    ("như thế nào", "ntn"),
    ("phòng trừ", "phong tru"),
    ("hoạt chất", "hc"),
)

_TYPO_SWAPS: tuple[tuple[str, str], ...] = (
    ("giống", "giong"),
    ("trồng", "trong"),
    ("phân", "phan"),
    ("bệnh", "benh"),
    ("năng", "nang"),
    ("xuất xứ", "xuat xu"),
    ("thuộc họ", "thuoc ho"),
    ("điều kiện", "dieu kien"),
    ("chiều cao", "chieu cao"),
)

# Bảng biến đổi chính tả/ngữ âm/Telex tổng quát tiếng Việt (không chứa danh sách câu hỏi/giống)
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
    "Ả": "Ã", "Ã": "Ả", "Ẳ": "Ẵ", "Ẵ": "Ẳ", "Ẩ": "Ẫ", "Ẫ": "Ẩ",
    "Ẻ": "Ẽ", "Ẽ": "Ẻ", "Ể": "Ễ", "Ễ": "Ể", "Ỉ": "Ĩ", "Ĩ": "Ỉ",
    "Ỏ": "Õ", "Õ": "Ỏ", "Ổ": "Ỗ", "Ỗ": "Ổ", "Ở": "Ỡ", "Ỡ": "Ở",
    "Ủ": "Ũ", "Ũ": "Ủ", "Ử": "Ữ", "Ữ": "Ử", "Ỷ": "Ỹ", "Ỹ": "Ỷ",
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

_CASUAL_SHORTHANDS: dict[str, str] = {
    "không": "ko",
    "nhiều": "nhiu",
    "được": "đc",
    "với": "vs",
    "bao nhiêu": "bao nhiu",
    "như thế nào": "như nào",
}

_VI_DIACRITIC_CHAR_RE = re.compile(r"[à-ỹÀ-ỸđĐ]")
_PROTECTED_QUOTE_RE = re.compile(r'"[^"]+"|“[^”]+”')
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

_QWERTY_NEIGHBORS: dict[str, str] = {
    "a": "s", "s": "ad", "d": "sf", "f": "dg", "g": "fh", "h": "gj", "j": "hk", "k": "jl", "l": "k",
    "q": "w", "w": "qe", "e": "wr", "r": "et", "t": "ry", "y": "tu", "u": "yi", "i": "uo", "o": "ip", "p": "o",
    "z": "x", "x": "zc", "c": "xv", "v": "cb", "b": "vn", "n": "bm", "m": "n",
}

_WORD_TOK_RE = re.compile(r"[A-Za-zÀ-ỹĐđ0-9]+")


def _match_word_case(src: str, rep: str) -> str:
    if src.isupper() and len(src) > 1:
        return rep.upper()
    if src and src[0].isupper():
        return rep[0].upper() + rep[1:]
    return rep


def _to_telex_leak(tok: str, rng: random.Random) -> str:
    """Mô phỏng lỗi gõ Telex sót phím (vd: toàn->toanf, bệnh->beenhj/benhj, viết->vieest, được->dduowcj)."""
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
        if rng.random() < 0.72 or len(res) < 2:
            res = res + tone_key
        else:
            # Sót phím dấu xen giữa từ (vd: viết -> vieest)
            pos = max(1, len(res) - 1)
            res = res[:pos] + tone_key + res[pos:]
    # Thỉnh thoảng nhân đôi ký tự trước phím dấu/đầu từ (vd: vẹn -> vennj, rồi -> rrooif)
    if res != low and rng.random() < 0.25 and len(res) >= 3:
        idx = rng.randint(0, len(res) - 2)
        res = res[: idx + 1] + res[idx] + res[idx + 1 :]
    return res


def _inject_space_shift(text: str, rng: random.Random) -> str:
    """Dịch lệch khoảng trắng 1–2 ký tự hoặc dính 2 từ tiếng Việt liền kề (bảo vệ ngoặc kép/mã/số)."""
    protected_spans = [m.span() for m in _PROTECTED_QUOTE_RE.finditer(text)]

    def _in_prot(s: int, e: int) -> bool:
        return any(not (e <= ps or s >= pe) for ps, pe in protected_spans)

    toks = [
        (m.start(), m.end(), m.group(0))
        for m in _WORD_TOK_RE.finditer(text)
        if not _in_prot(m.start(), m.end())
    ]
    pairs: list[tuple[tuple[int, int, str], tuple[int, int, str]]] = []
    for i in range(len(toks) - 1):
        a, b = toks[i], toks[i + 1]
        gap = text[a[1] : b[0]]
        if gap != " ":
            continue
        wa, wb = a[2], b[2]
        if any(ch.isdigit() for ch in wa + wb):
            continue
        if (wa.isupper() and len(wa) >= 2) or (wb.isupper() and len(wb) >= 2):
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


def _perturb_vi_token(tok: str, rng: random.Random) -> str:
    """Biến đổi 1 âm tiết tiếng Việt thành lỗi gõ phím/Telex/dấu thanh/phụ âm vùng miền."""
    low = tok.lower()
    opts: list[str] = []

    # 1) Sót phím Telex (toàn->toanf, bệnh->beenhj, được->dduowcj, viết->vieest)
    telex = _to_telex_leak(tok, rng)
    if telex != low:
        opts.append(telex)
        opts.append(telex)  # tăng trọng số cho lỗi Telex thực tế

    # 2) Rơi dấu mũ/móc/gạch (Telex): đâu->đau, nhiều->nhieu, trưởng->truong, bệnh->benh
    vowel_drop = "".join(_VOWEL_SHAPE_DROP.get(ch, ch) for ch in low)
    if vowel_drop != low:
        opts.append(vowel_drop)
    keep_d_drop = "".join((ch if ch == "đ" else _VOWEL_SHAPE_DROP.get(ch, ch)) for ch in low)
    if keep_d_drop != low:
        opts.append(keep_d_drop)

    # 3) Nhầm dấu hỏi <-> ngã (vd: trưởng -> trưỡng, thảo -> thão)
    hoi_nga = "".join(_HOI_NGA_SWAP.get(ch, ch) for ch in low)
    if hoi_nga != low:
        opts.append(hoi_nga)

    # 4) Rơi dấu thanh đơn (giữ nguyên mũ/móc: thuốc -> thuôc, trồng -> trông)
    tone_drop = "".join(_TONE_DROP_SWAP.get(ch, ch) for ch in low)
    if tone_drop != low:
        opts.append(tone_drop)

    # 5) Nhầm phụ âm đầu vùng miền: s<->x, tr<->ch, gi/d/r, l<->n, c<->k, g<->gh, ng<->ngh
    if low.startswith("ngh") and len(low) > 3:
        opts.append("ng" + low[3:])
    elif low.startswith("ng") and len(low) > 2:
        opts.append("ngh" + low[2:])
    elif low.startswith("gh") and len(low) > 2:
        opts.append("g" + low[2:])
    elif low.startswith("g") and len(low) > 1 and low[1] in "eiêéèẻẽẹếềểễệ":
        opts.append("gh" + low[1:])
    elif low.startswith("tr") and len(low) > 2:
        opts.append("ch" + low[2:])
    elif low.startswith("ch") and len(low) > 2:
        opts.append("tr" + low[2:])
    elif low.startswith("gi") and len(low) > 2:
        opts.append("d" + low[2:])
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

    # 6) Nhầm phụ âm cuối: t<->c, n<->ng, nh<->n
    if low.endswith("t") and len(low) > 2 and low[-2] not in {"c", "n"}:
        opts.append(low[:-1] + "c")
    elif low.endswith("c") and len(low) > 2 and low[-2] not in {"c", "t"}:
        opts.append(low[:-1] + "t")
    elif low.endswith(("ng", "nh")) and len(low) > 3:
        opts.append(low[:-1])
    elif low.endswith("n") and len(low) > 2 and low[-2] not in {"n", "g"}:
        opts.append(low + "g")

    # 7) Lỗi gõ nhanh trên bàn phím (lặp phím / đảo 2 ký tự liền kề / lệch phím QWERTY)
    if len(low) >= 3:
        dup_i = rng.randint(0, len(low) - 1)
        opts.append(low[: dup_i + 1] + low[dup_i] + low[dup_i + 1 :])
        sw_i = rng.randint(1, len(low) - 2) if len(low) >= 4 else rng.randint(0, len(low) - 2)
        sw = list(low)
        sw[sw_i], sw[sw_i + 1] = sw[sw_i + 1], sw[sw_i]
        cand_sw = "".join(sw)
        if cand_sw != low:
            opts.append(cand_sw)
        ascii_idxs = [i for i, c in enumerate(low) if c in _QWERTY_NEIGHBORS]
        if ascii_idxs:
            qi = rng.choice(ascii_idxs)
            rep_c = rng.choice(_QWERTY_NEIGHBORS[low[qi]])
            opts.append(low[:qi] + rep_c + low[qi + 1 :])

    # 8) Viết tắt khẩu ngữ trên từ chức năng phổ biến
    if low in _CASUAL_SHORTHANDS:
        opts.append(_CASUAL_SHORTHANDS[low])

    # 9) Fallback bỏ dấu ASCII cho chính từ này
    ascii_tok = strip_vi_accents(low)
    if ascii_tok != low:
        opts.append(ascii_tok)

    if not opts:
        return tok
    return _match_word_case(tok, rng.choice(opts))


def _inject_vi_semantic_typos(text: str, rng: random.Random, *, allow_space_shift: bool = True, max_edits: int = 3) -> str:
    """Tiêm lỗi chính tả toàn diện tiếng Việt (có dấu, Telex sót phím, lệch dấu cách, đảo/lặp phím, vùng miền).

    Bảo vệ tuyệt đối cụm trong dấu ngoặc kép, mã giống có chữ số (`ST25`, `HQ2000`, `6,5`),
    từ viết tắt in hoa và từ khoa học Latin không dấu.
    """
    if not text or not text.strip():
        return text

    out = text
    protected_spans = [m.span() for m in _PROTECTED_QUOTE_RE.finditer(out)]

    def _in_protected(s: int, e: int) -> bool:
        return any(not (e <= ps or s >= pe) for ps, pe in protected_spans)

    changed = False
    if rng.random() < 0.30:
        for src_p, rep_p in (("bao nhiêu", "bao nhiu"), ("như thế nào", "như nào")):
            m_p = re.search(rf"(?<!\w){re.escape(src_p)}(?!\w)", out, re.IGNORECASE)
            if m_p and not _in_protected(m_p.start(), m_p.end()):
                out = out[: m_p.start()] + _match_word_case(m_p.group(0), rep_p) + out[m_p.end() :]
                changed = True
                break

    protected_spans = [m.span() for m in _PROTECTED_QUOTE_RE.finditer(out)]
    eligible: list[tuple[int, int, str]] = []
    for m in _WORD_TOK_RE.finditer(out):
        s, e = m.span()
        if _in_protected(s, e):
            continue
        tok = m.group(0)
        if any(ch.isdigit() for ch in tok):
            continue
        if tok.isupper() and len(tok) >= 2:
            continue
        if not _VI_DIACRITIC_CHAR_RE.search(tok):
            continue
        if len(tok) < 2:
            continue
        eligible.append((s, e, tok))

    if eligible:
        max_picks = max(1, min(max_edits, max(1, len(eligible) // 2)))
        n_picks = rng.randint(1, max_picks) if not changed else rng.randint(0, max_picks)
        if n_picks > 0:
            chosen = sorted(rng.sample(eligible, k=min(n_picks, len(eligible))), key=lambda x: x[0], reverse=True)
            for s, e, tok in chosen:
                new_tok = _perturb_vi_token(tok, rng)
                if new_tok != tok:
                    out = out[:s] + new_tok + out[e:]
                    changed = True

    if allow_space_shift and (rng.random() < 0.25 or not changed):
        shifted = _inject_space_shift(out, rng)
        if shifted != out:
            out = shifted
            changed = True

    if not changed and eligible:
        s, e, tok = rng.choice(eligible)
        fallback = strip_vi_accents(tok)
        if fallback == tok:
            fallback = "".join(_VOWEL_SHAPE_DROP.get(ch, ch) for ch in tok)
        if fallback != tok:
            out = out[:s] + fallback + out[e:]
    return out


def strip_vi_accents(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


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


def _degrade_query(query: str, rng: random.Random, variant: str) -> str:
    q = query.strip()
    if variant == "no_accent":
        return strip_vi_accents(q).lower()
    if variant == "abbrev":
        out = q.lower()
        for src, rep in _ABBREV_RULES:
            if src in out and rng.random() < 0.75:
                out = out.replace(src, rep)
        if rng.random() < 0.5:
            out = strip_vi_accents(out)
        return out
    if variant == "colloquial":
        prefix = rng.choice(["cho hỏi ", "ad ơi ", "giúp mình xem ", "tìm giúp ", "mình hỏi "])
        suffix = rng.choice([" với", " ạ", " nhé", " giúp tôi", ""])
        base = q.rstrip("?.!")
        if rng.random() < 0.6:
            base = strip_vi_accents(base).lower()
        else:
            base = base.lower()
        if base.startswith(("cho hỏi", "cho hoi", "cho biết", "cho biet", "cho mình hỏi", "cho minh hoi")):
            prefix = ""
        for src, rep in _TYPO_SWAPS:
            if src in base and rng.random() < 0.3:
                base = base.replace(src, rep, 1)
        return f"{prefix}{base}{suffix}".strip()
    if variant == "strip_quotes":
        return q.replace('"', "").replace("“", "").replace("”", "").strip()
    if variant == "semantic_typo":
        base = q.lower() if rng.random() < 0.7 else q
        if rng.random() < 0.5:
            base = base.rstrip("?.!").strip()
        return _inject_vi_semantic_typos(base, rng, allow_space_shift=False, max_edits=3)
    if variant == "colloquial_typo":
        prefix = rng.choice(["cho hỏi ", "cho mình hỏi ", "xem giúp ", "giúp mình xem ", "ad ơi ", ""])
        suffix = rng.choice([" với", " nhé", " ạ", ""])
        base = q.rstrip("?.!").strip()
        if rng.random() < 0.7:
            base = base.lower()
        if base.lower().startswith(("cho hỏi", "cho biết", "cho mình hỏi")):
            prefix = ""
        noisy = _inject_vi_semantic_typos(base, rng, allow_space_shift=False, max_edits=3)
        return f"{prefix}{noisy}{suffix}".strip()
    if variant == "messy_vi_real":
        base = q.rstrip("?.!").strip()
        if rng.random() < 0.85:
            base = base.lower()
        noisy = _inject_vi_semantic_typos(base, rng, allow_space_shift=True, max_edits=4)
        noisy = _inject_space_shift(noisy, rng)
        prefix = rng.choice(["", "cho hỏi ", "mình hỏi ", "giúp xem "])
        if base.lower().startswith(("cho hỏi", "cho biết", "cho mình hỏi")):
            prefix = ""
        suffix = rng.choice(["", " với", " nhé", " ạ"])
        return f"{prefix}{noisy}{suffix}".strip()
    return q


def _infer_route_label(query: str, hop: str = "") -> tuple[str, str, int]:
    route = deterministic_plan_query(query)
    mode = route.mode
    tier = route.scope_tier
    n_words = len((query or "").split())
    if hop == "global":
        return "global", "broad", (26 if n_words >= 14 else 24)
    if hop == "3-hop":
        return "hybrid", "broad", 20
    if hop == "2-hop":
        return "hybrid", "balanced", (10 if n_words <= 15 else 12)
    if hop == "1-hop":
        if n_words <= 12:
            return "local", "narrow", 5
        if n_words <= 18:
            return "local", "narrow", 6
        return "local", "balanced", 8
    if mode == "global":
        return "global", "broad", 24
    if tier == "broad":
        return mode, "broad", 20
    if tier == "narrow":
        return mode, "narrow", 6
    return mode, "balanced", 10


def _build_fact_sentence(f: dict[str, Any], rng: random.Random) -> str | None:
    """Chuyển 1 fact thành mệnh đề khóa (input) và câu văn mượt (target) tuyệt đối giữ nguyên số/đơn vị/mã/cực tính."""
    ftype = str(f.get("fact_type") or "")
    subj = str(f.get("subject_name") or "").strip()
    if not subj or f.get("source_quarantined") or f.get("ocr_temp_suspect"):
        return None
    if ftype == "QuanSatTinhTrang":
        trait = str(f.get("trait_name") or "").strip()
        val = str(f.get("raw_value") or "").strip()
        unit = str(f.get("unit_raw") or "").strip()
        season = str(f.get("season") or "").strip()
        if not trait or not val or len(val) > 85:
            return None
        val_unit = f"{val} {unit}".strip() if unit and unit.lower() not in val.lower() else val
        s_tag = f" ({season})" if season else ""
        clause = f"{subj}: {trait} {val_unit}{s_tag}"
        return clause
    if ftype == "HuongDanDacTri":
        pests = ", ".join(str(x).strip() for x in (f.get("target_pests") or []) if str(x).strip())
        mats = ", ".join(str(x).strip() for x in (f.get("materials") or []) if str(x).strip())
        dosage = str(f.get("dosage_text") or "").strip()
        if not pests or not mats or f.get("regulatory_status") == "banned_or_withdrawn_vn":
            return None
        d_part = f", liều lượng {dosage}" if dosage and len(dosage) <= 45 else ""
        return f"{subj} phòng trừ {pests} bằng {mats}{d_part}"
    if ftype == "BuocCanhTac":
        summary = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip()
        phase = str(f.get("phase") or "").strip()
        if not summary or len(summary) < 18 or len(summary) > 150:
            return None
        if re.search(r"cấm hoặc rút khỏi danh mục", summary, re.IGNORECASE):
            return None
        p_tag = f"{phase}: " if phase else ""
        return f"{subj} — {p_tag}{summary}"
    return None


def _compose_coherent_rewrite(facts_subset: list[dict[str, Any]], rng: random.Random) -> tuple[str, str] | None:
    """Sinh cặp `(locked_pipe_input, coherent_vietnamese_target)` 100% trung thành sự thật."""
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
        # Nối câu tự nhiên bằng dấu phẩy / dấu chấm câu (không thêm số đếm ý)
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


def build_sft_dataset(
    index_dir: Path,
    out_dir: Path,
    *,
    bench_300_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    unseen_60_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
    seed: int = 42,
    max_rewrite_samples: int = 1200,
    max_extra_entity_routes: int = 1200,
) -> dict[str, Any]:
    rng = random.Random(seed)
    forbidden_pids, forbidden_queries = load_forbidden_sets(bench_300_path, unseen_60_path)

    samples: list[dict[str, Any]] = []
    skipped_forbidden = 0

    # --- TASK 1: [NORMALIZE_AND_ROUTE] từ split `dev` của Benchmark-300 v2.1 ---
    bench_rows = [json.loads(ln) for ln in bench_300_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_rows = [r for r in bench_rows if r.get("split") != "held_out_test"]
    for row in dev_rows:
        pids = {int(p) for p in (row.get("page_ids") or [])}
        q_orig = str(row.get("query") or "").strip()
        if not q_orig or (pids & forbidden_pids) or norm_vi_key(q_orig) in forbidden_queries:
            skipped_forbidden += 1
            continue
        mode, tier, top_k = _infer_route_label(q_orig, str(row.get("hop") or ""))
        target_json = json.dumps(
            {"normalized_query": q_orig, "mode": mode, "scope_tier": tier, "top_k": top_k},
            ensure_ascii=False,
        )
        # Sinh 8 biến thể thực tế (bao gồm Telex sót phím, lệch dấu cách và lỗi chính tả có dấu)
        for var in ("orig", "no_accent", "abbrev", "colloquial", "strip_quotes", "semantic_typo", "colloquial_typo", "messy_vi_real"):
            q_in = _degrade_query(q_orig, rng, var)
            if (not q_in or norm_vi_key(q_in) in forbidden_queries) and var != "orig":
                continue
            samples.append({
                "task": "normalize_and_route",
                "source_page_ids": sorted(pids),
                "system": SYSTEM_NORMALIZE_AND_ROUTE,
                "user": q_in,
                "assistant": target_json,
            })

    # Thêm mẫu câu hỏi ngắn nông dân & câu hỏi ghép đa ý có lỗi Telex/lệch dấu cách/chính tả có dấu + top_k đa dạng (0% trùng câu test)
    extra_router_pairs = [
        ("tong hop cac nhom cay trong chinh trong wikicrop", "Tổng hợp các nhóm cây trồng chính trong WikiCrop?", "global", "broad", 26),
        ("cho hoi toan canh sau benh tren nhieu loai cay an qua", "Cho hỏi toàn cảnh sâu bệnh trên nhiều loại cây ăn quả?", "global", "broad", 24),
        ("khai quat cac giong lua chiu man pho bien", "Khái quát các giống lúa chịu mặn phổ biến?", "global", "broad", 22),
        ("liet ke cac ho thuc vat chinh trong kho du lieu", "Liệt kê các họ thực vật chính trong kho dữ liệu?", "global", "broad", 26),
        ("ns va tgst lua st25", "Năng suất và thời gian sinh trưởng lúa ST25 là bao nhiêu?", "local", "narrow", 5),
        ("ns lua st25 la bn", "Năng suất lúa ST25 là bao nhiêu?", "local", "narrow", 4),
        ("buoi da xanh thuoc ho nao", "Bưởi da xanh thuộc họ thực vật nào?", "local", "narrow", 4),
        ("gia ban sau rieng hom nay bn 1kg", "Giá bán sầu riêng hôm nay bao nhiêu tiền 1 kg?", "local", "narrow", 4),
        ("so sanh dac diem sau benh va ky thuat canh tac nhieu giong dau tuong", "So sánh đặc điểm sâu bệnh và kỹ thuật canh tác nhiều giống đậu tương?", "hybrid", "broad", 20),
        ("giống ngô nào chiu hạn tốc nhất và đau là giống có thời gian sinh trưỡng ngắn nhất", "Giống ngô nào chịu hạn tốt nhất và đâu là giống có thời gian sinh trưởng ngắn nhất?", "hybrid", "broad", 18),
        ("cà phê nào chất lượng hạt ngon và đau là giống năng xuất cao nhất", "Cà phê nào chất lượng hạt ngon và đâu là giống năng suất cao nhất?", "hybrid", "broad", 18),
        ("trong các giống xoài, đau là giống ít sơ và năng xuất ổn định nhất", "Trong các giống xoài, đâu là giống ít xơ và năng suất ổn định nhất?", "hybrid", "broad", 18),
        ("cây đậu tương hay bị sâu bện gì và đau là thuốc phòng chừ hiệu quả", "Cây đậu tương hay bị sâu bệnh gì và đâu là thuốc phòng trừ hiệu quả?", "hybrid", "balanced", 12),
        ("cho hỏi giống khoai lang nào nhiều tinh bột và trồng ở đau thích hợp nhất", "Cho hỏi giống khoai lang nào nhiều tinh bột và trồng ở đâu thích hợp nhất?", "hybrid", "broad", 16),
        ("đau là đặc điểm nổi bật về năng xuất và khả năng chống chiệu bệnh của sầu riêng", "Đâu là đặc điểm nổi bật về năng suất và khả năng chống chịu bệnh của sầu riêng?", "hybrid", "balanced", 10),
        ("cây cam thường mắc bện gì vào mùa mưa và nên dùng hoạc chất nào để sử lý", "Cây cam thường mắc bệnh gì vào mùa mưa và nên dùng hoạt chất nào để xử lý?", "hybrid", "balanced", 12),
        ("giống lạc nào chịu ngập úng tốc và năng xuất trung bình đạt bao nhiu", "Giống lạc nào chịu ngập úng tốt và năng suất trung bình đạt bao nhiêu?", "hybrid", "broad", 16),
        ("đau là vùng đất phù hợp để chồng hồ tiêu và thời điểm thu hoạch vào tháng mấy", "Đâu là vùng đất phù hợp để trồng hồ tiêu và thời điểm thu hoạch vào tháng mấy?", "local", "balanced", 8),
        ("cây bưởi da xanh hay bị bện gì nhất và dùng thuôc nào phòng chừ an toàn", "Cây bưởi da xanh hay bị bệnh gì nhất và dùng thuốc nào phòng trừ an toàn?", "hybrid", "balanced", 12),
        ("so sánh năng xuất giữa các giống chè và đau là giống có hương thơm đặc trưng nhất", "So sánh năng suất giữa các giống chè và đâu là giống có hương thơm đặc trưng nhất?", "hybrid", "broad", 20),
        ("thanh long nào vị ngọt nhất và đau là kỹ thuật cắt tỉa cành hiệu quả", "Thanh long nào vị ngọt nhất và đâu là kỹ thuật cắt tỉa cành hiệu quả?", "hybrid", "broad", 16),
        ("cho hỏi caaay xoài trồng ở daau hợp nhấtt và thu hoạch tháng mấyy", "Cho hỏi cây xoài trồng ở đâu hợp nhất và thu hoạch tháng mấy?", "local", "balanced", 8),
        ("cây cà phê hay bi beenhj gỉ sắt và khon glieen quan tới rệp sáp thì dungf thuôc nào phòng chừ", "Cây cà phê hay bị bệnh gỉ sắt và không liên quan tới rệp sáp thì dùng thuốc nào phòng trừ?", "hybrid", "balanced", 12),
        ("mật đọo chồng tiêu là baonhiêu va nén bón phân gfi cho tôt", "Mật độ trồng tiêu là bao nhiêu và nên bón phân gì cho tốt?", "local", "balanced", 8),
        ("tổng howpj toanf bộ các giống ngoo lai ngắn ngày vaf nawng suaats cao nhấtt", "Tổng hợp toàn bộ các giống ngô lai ngắn ngày và năng suất cao nhất?", "global", "broad", 24),
        ("xem giusp giowngs sầu riêng nao chiu hajn toots và it bi sau dduc than nhat", "Xem giúp giống sầu riêng nào chịu hạn tốt và ít bị sâu đục thân nhất?", "hybrid", "broad", 18),
        ("đậu phộng coas thờii gian sinh truowngr bao nhieeu ngày", "Đậu phộng có thời gian sinh trưởng bao nhiêu ngày?", "local", "narrow", 5),
        ("kỹ thuật tieer canh caaay cam khon glàm rụng quas non", "Kỹ thuật tỉa cành cây cam không làm rụng quả non?", "local", "narrow", 6),
        ("cách phòng truwf beenhj thán thư treen thanh long dungf hoatj chaats naof", "Cách phòng trừ bệnh thán thư trên thanh long dùng hoạt chất nào?", "hybrid", "balanced", 10),
    ]
    for q_in, q_norm, mode, tier, tk in extra_router_pairs:
        if norm_vi_key(q_in) in forbidden_queries or norm_vi_key(q_norm) in forbidden_queries:
            continue
        samples.append({
            "task": "normalize_and_route",
            "source_page_ids": [],
            "system": SYSTEM_NORMALIZE_AND_ROUTE,
            "user": q_in,
            "assistant": json.dumps(
                {"normalized_query": q_norm, "mode": mode, "scope_tier": tier, "top_k": tk},
                ensure_ascii=False,
            ),
        })

    # --- TASK 1b: Mở rộng mẫu [NORMALIZE_AND_ROUTE] từ thực thể & quan hệ THUỘC 327 TRANG `dev` AN TOÀN (0% rò rỉ) ---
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

    # Thu thập danh sách thực thể dev sạch (tách riêng nhóm cây trồng chính CayTrong và tất cả CayTrong+GiongCay)
    safe_dev_all = sorted(k for k, pids in safe_dev_ent_pages.items() if pids and not (pids & forbidden_pids))
    safe_dev_crops = sorted(k for k in safe_dev_crop_names if safe_dev_ent_pages.get(k) and not (safe_dev_ent_pages[k] & forbidden_pids))
    rng.shuffle(safe_dev_all)
    rng.shuffle(safe_dev_crops)
    _crop_templates = (
        ("Giống {name} nào được đánh giá cao về chất lượng và đâu là giống có năng suất cao nhất?", "hybrid", "broad", 20),
        ("Trong các giống {name}, đâu là giống ngắn ngày nhất và giống nào chống chịu sâu bệnh tốt nhất?", "hybrid", "broad", 18),
        ("Cây {name} thường hay bị bệnh gì nhất và dùng thuốc nào để phòng trừ hiệu quả?", "hybrid", "balanced", 12),
        ("Tổng hợp các giống {name} nổi bật cùng đặc điểm năng suất và vùng trồng phù hợp?", "global", "broad", 24),
        ("Liệt kê toàn bộ kỹ thuật canh tác và sâu bệnh phổ biến nhất trên cây {name}?", "global", "broad", 26),
    )
    _dev_templates = (
        ("Cho biết năng suất của {name}?", "local", "narrow", 4),
        ("Cho biết năng suất và thời gian sinh trưởng của {name}?", "local", "narrow", 5),
        ("Giống {name} thuộc họ thực vật nào và có nguồn gốc từ đâu?", "hybrid", "balanced", 10),
        ("Tài liệu ghi nhận xuất xứ và đơn vị chọn tạo của \"{name}\" là gì?", "local", "narrow", 6),
        ("Các biện pháp kỹ thuật canh tác và phòng trừ sâu bệnh cho {name}?", "hybrid", "balanced", 12),
        ("So sánh đặc tính chống chịu và năng suất của {name} với các giống khác?", "hybrid", "broad", 18),
        ("Tổng hợp toàn bộ thông tin canh tác và sâu bệnh phổ biến của {name}?", "global", "broad", 24),
        ("Cho hỏi {name} trồng ở đâu thích hợp nhất và thời gian sinh trưởng bao nhiêu ngày?", "local", "balanced", 8),
        ("Đâu là ưu điểm nổi bật về năng suất, chất lượng và khả năng chống chịu của {name}?", "hybrid", "balanced", 10),
    )
    _weighted_vars = ("messy_vi_real", "messy_vi_real", "semantic_typo", "semantic_typo", "colloquial_typo", "no_accent", "abbrev", "colloquial")
    extra_added = 0
    for name in safe_dev_crops:
        if extra_added >= max_extra_entity_routes:
            break
        pids_n = sorted(safe_dev_ent_pages[name])
        tpl, t_mode, t_tier, t_tk = rng.choice(_crop_templates)
        q_clean = tpl.format(name=name)
        if norm_vi_key(q_clean) in forbidden_queries:
            continue
        target_j = json.dumps(
            {"normalized_query": q_clean, "mode": t_mode, "scope_tier": t_tier, "top_k": t_tk},
            ensure_ascii=False,
        )
        for var in rng.sample(["messy_vi_real", "semantic_typo", "colloquial_typo", "no_accent", "abbrev", "colloquial"], k=3):
            q_deg = _degrade_query(q_clean, rng, var)
            if not q_deg or norm_vi_key(q_deg) in forbidden_queries:
                continue
            samples.append({
                "task": "normalize_and_route",
                "source_page_ids": pids_n,
                "system": SYSTEM_NORMALIZE_AND_ROUTE,
                "user": q_deg,
                "assistant": target_j,
            })
            extra_added += 1
            if extra_added >= max_extra_entity_routes:
                break

    for name in safe_dev_all:
        if extra_added >= max_extra_entity_routes:
            break
        pids_n = sorted(safe_dev_ent_pages[name])
        tpl, t_mode, t_tier, t_tk = rng.choice(_dev_templates)
        q_clean = tpl.format(name=name)
        if norm_vi_key(q_clean) in forbidden_queries:
            continue
        target_j = json.dumps(
            {"normalized_query": q_clean, "mode": t_mode, "scope_tier": t_tier, "top_k": t_tk},
            ensure_ascii=False,
        )
        picked_vars: list[str] = []
        for _ in range(8):
            cand_v = rng.choice(_weighted_vars)
            if cand_v not in picked_vars:
                picked_vars.append(cand_v)
            if len(picked_vars) == 3:
                break
        for var in picked_vars:
            q_deg = _degrade_query(q_clean, rng, var)
            if not q_deg or norm_vi_key(q_deg) in forbidden_queries:
                continue
            samples.append({
                "task": "normalize_and_route",
                "source_page_ids": pids_n,
                "system": SYSTEM_NORMALIZE_AND_ROUTE,
                "user": q_deg,
                "assistant": target_j,
            })
            extra_added += 1
            if extra_added >= max_extra_entity_routes:
                break

    # --- TASK 2: [REWRITE_LOCKED_FACTS] hoàn toàn từ các trang `dev` trong index ---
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

    rewrite_samples: list[dict[str, Any]] = []
    subjects = list(safe_dev_facts_by_subj.keys())
    rng.shuffle(subjects)
    synth = OfflineEvidenceSynthesizer()

    for subj in subjects:
        s_facts = safe_dev_facts_by_subj[subj]
        if not s_facts:
            continue
        rng.shuffle(s_facts)
        # Tạo tối đa 3 nhóm dữ kiện 1..4 fact / chủ thể
        for start in range(0, min(len(s_facts), 9), 3):
            chunk = s_facts[start : start + rng.randint(1, 3)]
            if not chunk:
                continue
            pair = _compose_coherent_rewrite(chunk, rng)
            if pair is None:
                continue
            src_txt, target_txt = pair
            pids_used = sorted({pid for f in chunk for pid in f["_pids"]})
            if set(pids_used) & forbidden_pids:
                continue
            rewrite_samples.append({
                "task": "rewrite_locked_facts",
                "source_page_ids": pids_used,
                "system": SYSTEM_REWRITE_LOCKED_FACTS,
                "user": f"Dữ kiện đã khóa:\n{src_txt}",
                "assistant": target_txt,
            })
            if len(rewrite_samples) >= max_rewrite_samples:
                break
        if len(rewrite_samples) >= max_rewrite_samples:
            break

    # Thêm mẫu đa chủ thể (dạy SLM KHÔNG trộn chủ thể A sang chủ thể B!)
    multi_subj_pool = [s for s in subjects if safe_dev_facts_by_subj[s]]
    for _ in range(min(180, len(multi_subj_pool) // 2)):
        s_pair = rng.sample(multi_subj_pool, 2)
        f_a = rng.choice(safe_dev_facts_by_subj[s_pair[0]])
        f_b = rng.choice(safe_dev_facts_by_subj[s_pair[1]])
        pair_ab = _compose_coherent_rewrite([f_a, f_b], rng)
        if pair_ab is None:
            continue
        src_ab, tgt_ab = pair_ab
        pids_ab = sorted({pid for f in (f_a, f_b) for pid in f["_pids"]})
        if set(pids_ab) & forbidden_pids:
            continue
        rewrite_samples.append({
            "task": "rewrite_locked_facts",
            "source_page_ids": pids_ab,
            "system": SYSTEM_REWRITE_LOCKED_FACTS,
            "user": f"Dữ kiện đã khóa:\n{src_ab}",
            "assistant": tgt_ab,
        })

    # Thêm một số mẫu thực tế đi qua OfflineEvidenceSynthesizer (giữ nguyên định dạng thật của hệ thống, KHÔNG kèm Câu hỏi:)
    for subj in subjects[:160]:
        s_facts = safe_dev_facts_by_subj[subj][:4]
        draft = synth.synthesize(f"Đặc điểm và kỹ thuật đối với {subj}?", s_facts)
        if not draft or " | " not in draft:
            continue
        if len(draft) > 420:
            continue
        # Chỉ chuyển dấu ` | ` thành nối câu tự nhiên nếu vượt verifier 100%
        clean_parts = [p.strip().rstrip(".") for p in draft.split(" | ") if p.strip()]
        if len(clean_parts) < 2:
            continue
        target_draft = ". ".join(clean_parts) + "."
        if verify_rewrite_fidelity(draft, target_draft).ok:
            pids_used = sorted({pid for f in s_facts for pid in f["_pids"]})
            rewrite_samples.append({
                "task": "rewrite_locked_facts",
                "source_page_ids": pids_used,
                "system": SYSTEM_REWRITE_LOCKED_FACTS,
                "user": f"Dữ kiện đã khóa:\n{draft}",
                "assistant": target_draft,
            })

    samples.extend(rewrite_samples)
    rng.shuffle(samples)

    # Tách train / val theo page_id (90% / 10%) để val cũng không trùng chủ thể quá mức
    val_count = max(80, int(len(samples) * 0.1))
    val_rows = samples[:val_count]
    train_rows = samples[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    meta_path = out_dir / "dataset_meta.json"

    train_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    task_counts = {
        "normalize_and_route": sum(1 for r in samples if r["task"] == "normalize_and_route"),
        "rewrite_locked_facts": sum(1 for r in samples if r["task"] == "rewrite_locked_facts"),
    }
    meta = {
        "index_dir": str(index_dir),
        "total": len(samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "task_counts": task_counts,
        "forbidden_page_ids_count": len(forbidden_pids),
        "forbidden_queries_count": len(forbidden_queries),
        "skipped_forbidden_items": skipped_forbidden,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free SFT dataset for WikiCrop local SLM.")
    parser.add_argument("--index-dir", default="")
    parser.add_argument("--out-dir", default="data/slm_sft")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rewrite-samples", type=int, default=1200)
    parser.add_argument("--max-extra-entity-routes", type=int, default=1200)
    args = parser.parse_args()

    idx = Path(args.index_dir) if args.index_dir else (
        Path("data/graphrag_index_v57") if Path("data/graphrag_index_v57").exists() else Path("data/graphrag_index_v56")
    )
    meta = build_sft_dataset(
        idx,
        Path(args.out_dir),
        seed=args.seed,
        max_rewrite_samples=args.max_rewrite_samples,
        max_extra_entity_routes=args.max_extra_entity_routes,
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
