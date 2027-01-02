"""Build clean WikiCrop-KG v6.0 Option B SFT dataset (`[NORMALIZE_AND_ROUTE]` ~65% + `[POLISH_SHORT_SUMMARY]` ~35%).

Strict leakage guard:
- 0% overlap with `held_out_test` (90 pages + 180 questions) from `wikicrop_benchmark_300_v2_1.jsonl`
- 0% overlap with `adversarial_generalization_unseen_60.jsonl` queries
- 0% overlap with copy-paste pages `{245, 331, 382}`
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.planner import SYSTEM_NORMALIZE_AND_ROUTE, deterministic_plan_query
from wikicrop_kg.local_ai.rewriter import SYSTEM_POLISH_SHORT_SUMMARY, verbalize_kg_relations

COPY_PASTE_QUARANTINE_PIDS: frozenset[int] = frozenset({245, 331, 382})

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

_NONCE_ENTITIES: tuple[str, ...] = (
    "Kalenor", "Zorvex-42", "Moringa", "Quinoa", "Veltarion-7", "Solvexa",
    "Brixtonia", "Ardenia-19", "Kramel", "Tundor-X", "Cà phê Arabica", "Hồ tiêu Đắk Lắk",
)

_NEGATION_TEMPLATES: tuple[tuple[str, str, str, int], ...] = (
    ("Giống {name} không chịu được ngập úng đúng không?", "local", "narrow", 5),
    ("Cây {name} chưa có dữ liệu kháng bệnh đạo ôn phải không?", "local", "balanced", 8),
    ("Điểm khác biệt nào của {name} không liên quan đến năng suất?", "hybrid", "balanced", 12),
    ("Những sâu bệnh nào ít bị ghi nhận trên {name}?", "hybrid", "balanced", 12),
    ("Giống {name} không thích hợp trồng trên đất mặn hay đất phèn?", "local", "balanced", 8),
)

_UNIT_ID_PID_RE = re.compile(r"^u:(\d+):")
_WORD_TOK_RE = re.compile(r"[A-Za-zÀ-ỹĐđ0-9]+")
_VI_DIACRITIC_RE = re.compile(r"[à-ỹÀ-ỸđĐ]")


def _strip_vi_accents(text: str) -> str:
    s = (text or "").replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


def _extract_page_id_from_unit_id(uid: str) -> int | None:
    m = _UNIT_ID_PID_RE.match(uid or "")
    return int(m.group(1)) if m else None


def _apply_light_accent_typo(text: str, rng: random.Random) -> str:
    tokens = list(_WORD_TOK_RE.finditer(text))
    cands = [m for m in tokens if len(m.group(0)) >= 2 and not any(c.isdigit() for c in m.group(0)) and _VI_DIACRITIC_RE.search(m.group(0))]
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
    cands = [m for m in tokens if len(m.group(0)) >= 2 and not any(c.isdigit() for c in m.group(0)) and _VI_DIACRITIC_RE.search(m.group(0))]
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
    cands = [m for m in tokens if len(m.group(0)) >= 2 and not any(c.isdigit() for c in m.group(0)) and _VI_DIACRITIC_RE.search(m.group(0))]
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


def _infer_route_bucketed(query: str, hop: str = "") -> tuple[str, str, int]:
    """Ánh xạ về 5 bucket `top_k` chuẩn `{5, 8, 12, 20, 26}` trong khoảng `4..30`."""
    route = deterministic_plan_query(query)
    mode = route.mode
    n_words = len((query or "").split())
    if hop == "global" or mode == "global":
        return "global", "broad", 26
    if hop == "3-hop":
        return "hybrid", "broad", 20
    if hop == "2-hop":
        return "hybrid", "balanced", 12
    if hop == "1-hop":
        return ("local", "narrow", 5) if n_words <= 18 else ("local", "balanced", 8)
    if route.scope_tier == "broad":
        return mode, "broad", 20
    if route.scope_tier == "narrow":
        return mode, "narrow", 5
    return mode, "balanced", 8


def load_forbidden_sets(
    bench_300_path: Path,
    unseen_60_path: Path,
) -> tuple[set[int], set[str]]:
    forbidden_pids: set[int] = set(COPY_PASTE_QUARANTINE_PIDS)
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


def _extract_fact_page_ids(fact: dict[str, Any]) -> set[int]:
    pids: set[int] = set()
    spid = fact.get("source_page_id")
    if isinstance(spid, int):
        pids.add(spid)
    for ev in fact.get("evidence") or []:
        if isinstance(ev, dict):
            uid = str(ev.get("unit_id") or "")
            pid = _extract_page_id_from_unit_id(uid)
            if pid is not None:
                pids.add(pid)
    return pids


def _clean_bullet_text(text: str) -> str:
    s = verbalize_kg_relations(str(text or ""))
    s = re.sub(r"\s+", " ", s).strip().rstrip(".; ")
    return s


def _compose_natural_summary(bullets: list[str], rng: random.Random) -> str:
    clean = [_clean_bullet_text(b) for b in bullets if _clean_bullet_text(b)]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0] + "."
    connectors = (". ", "; đồng thời ", ". Ngoài ra, ")
    out = clean[0]
    for i, nxt in enumerate(clean[1:], start=1):
        conn = rng.choice(connectors) if i == len(clean) - 1 else ". "
        if conn.startswith("."):
            out += conn + nxt
        else:
            # Lowercase first letter after inline Vietnamese conjunction only if not acronym/code/proper
            if len(nxt) >= 2 and nxt[0].isupper() and nxt[1].islower():
                nxt_adj = nxt[0].lower() + nxt[1:]
            else:
                nxt_adj = nxt
            out += conn + nxt_adj
    return out.rstrip(".") + "."


def _format_fact_bullet(fact: dict[str, Any]) -> str:
    """Chuyển một fact `v5.7`/`v6.0` sang 1 gạch đầu dòng tiếng Việt ngắn gọn, bảo toàn số liệu & đơn vị."""
    raw_summary = str(fact.get("summary") or "").strip()
    if raw_summary:
        return _clean_bullet_text(raw_summary)

    ftype = str(fact.get("fact_type") or "")
    subj = str(fact.get("subject_name") or "").strip()
    if ftype == "QuanSatTinhTrang" and subj:
        trait = str(fact.get("attribute_canonical") or fact.get("trait_name") or "").strip()
        qpart = str(fact.get("qualifier_part") or "").strip()
        raw_val = str(fact.get("raw_value") or "").strip()
        unit = str(fact.get("unit_raw") or fact.get("canonical_unit") or "").strip()
        season = str(fact.get("season") or "").strip()
        if trait and raw_val:
            label = f"{trait} ({qpart})" if qpart else trait
            val_str = raw_val
            if unit and unit.lower() not in raw_val.lower():
                val_str = f"{raw_val} {unit}"
            suffix = f" trong vụ {season}" if season else ""
            return _clean_bullet_text(f"{subj} có {label.lower()}: {val_str}{suffix}")

    for ev in fact.get("evidence") or []:
        if isinstance(ev, dict):
            q = str(ev.get("quote") or "").strip()
            if 18 <= len(q) <= 180 and subj:
                txt = q if subj.lower() in q.lower() else f"{subj}: {q}"
                return _clean_bullet_text(txt)
    return ""


def _build_polish_samples(
    index_dir: Path,
    forbidden_pids: set[int],
    forbidden_queries: set[str],
    target_count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    facts_path = index_dir / "facts.jsonl"
    if not facts_path.is_file():
        return []

    by_subj: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    seen_summary: set[str] = set()
    for ln in facts_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            fact = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if fact.get("source_quarantined"):
            continue
        pids = _extract_fact_page_ids(fact)
        if not pids or (pids & forbidden_pids):
            continue
        subj = str(fact.get("subject_name") or fact.get("subject_key") or "").strip()
        summary = _format_fact_bullet(fact)
        if not subj or not summary or len(summary) < 16 or len(summary) > 220:
            continue
        # Skip raw URL lines or banned legal notices (legal warnings are appended verbatim outside SLM)
        if "http://" in summary or "https://" in summary:
            continue
        if re.search(r"cấm hoặc rút khỏi danh mục|đã bị cấm sử dụng tại việt nam", summary, re.IGNORECASE):
            continue
        key_dedup = f"{subj.lower()}::{summary.lower()}"
        if key_dedup in seen_summary:
            continue
        seen_summary.add(key_dedup)
        by_subj[subj].append((summary, sorted(pids)))

    subjects = sorted(by_subj.keys())
    rng.shuffle(subjects)

    q_templates = (
        "Tóm tắt thông tin chính về {subj}?",
        "Cho biết các đặc điểm nổi bật của {subj}?",
        "Các số liệu và kỹ thuật ghi nhận đối với {subj} là gì?",
        "Thông tin phòng trừ sâu bệnh và sinh trưởng của {subj}?",
    )

    out: list[dict[str, Any]] = []
    seen_combos: set[tuple[str, ...]] = set()
    for _round_idx in range(6):
        added_this_round = 0
        for subj in subjects:
            if len(out) >= target_count:
                return out
            pool = by_subj[subj]
            if not pool:
                continue
            k = min(len(pool), rng.randint(2, 4) if len(pool) >= 2 else 1)
            picked = rng.sample(pool, k=k)
            bullets = [b for b, _p in picked]
            combo_key = tuple(sorted(bullets))
            if combo_key in seen_combos:
                continue
            seen_combos.add(combo_key)
            pids_used = sorted({pid for _b, plist in picked for pid in plist})
            if set(pids_used) & forbidden_pids:
                continue
            q_txt = rng.choice(q_templates).format(subj=subj)
            if norm_vi_key(q_txt) in forbidden_queries:
                continue
            src_joined = ". ".join(b.rstrip(".") for b in bullets) + "."
            if len(src_joined) > 650:
                continue
            target_summary = _compose_natural_summary(bullets, rng)
            if not verify_rewrite_fidelity(src_joined, target_summary, max_length_ratio=1.75, min_length_ratio=0.45).ok:
                target_summary = src_joined
                if not verify_rewrite_fidelity(src_joined, target_summary, max_length_ratio=1.75, min_length_ratio=0.45).ok:
                    continue
            bullet_block = "\n".join(f"- {b}" for b in bullets)
            out.append({
                "task": "polish_short_summary",
                "variant": f"polish_{k}bullets",
                "source_page_ids": pids_used,
                "system": SYSTEM_POLISH_SHORT_SUMMARY,
                "user": f"Câu hỏi: {q_txt}\nBằng chứng:\n{bullet_block}",
                "assistant": target_summary,
            })
            added_this_round += 1
        if added_this_round == 0:
            break
    return out


def build_v60_dataset(
    index_dir: Path,
    out_dir: Path,
    *,
    bench_300_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    unseen_60_path: Path = Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
    seed: int = 60,
    target_total: int = 3600,
) -> dict[str, Any]:
    rng = random.Random(seed)
    forbidden_pids, forbidden_queries = load_forbidden_sets(bench_300_path, unseen_60_path)

    target_route = round(target_total * 0.65)
    target_polish = max(1, target_total - target_route)

    route_samples: list[dict[str, Any]] = []

    def _add_route(user_q: str, target_q: str, mode: str, tier: str, top_k: int, variant: str, pids: list[int]) -> bool:
        uq = (user_q or "").strip()
        tq = (target_q or "").strip()
        if not uq or not tq:
            return False
        if set(pids) & forbidden_pids:
            return False
        if norm_vi_key(uq) in forbidden_queries or norm_vi_key(tq) in forbidden_queries:
            return False
        route_samples.append({
            "task": "normalize_and_route",
            "variant": variant,
            "source_page_ids": sorted(set(pids)),
            "system": SYSTEM_NORMALIZE_AND_ROUTE,
            "user": uq,
            "assistant": json.dumps(
                {"normalized_query": tq, "mode": mode, "scope_tier": tier, "top_k": int(top_k)},
                ensure_ascii=False,
            ),
        })
        return True

    # 1a. Benchmark-300 v2.1 dev split only (0% held_out_test)
    if bench_300_path.is_file():
        for ln in bench_300_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if row.get("split") == "held_out_test":
                continue
            pids = [int(p) for p in (row.get("page_ids") or [])]
            q_orig = str(row.get("query") or "").strip()
            if not q_orig or (set(pids) & forbidden_pids) or norm_vi_key(q_orig) in forbidden_queries:
                continue
            mode, tier, tk = _infer_route_bucketed(q_orig, str(row.get("hop") or ""))
            _add_route(q_orig, q_orig, mode, tier, tk, "clean_identity", pids)
            _add_route(_apply_noise_variant(q_orig, "no_accent", rng), q_orig, mode, tier, tk, "no_accent", pids)
            _add_route(_apply_noise_variant(q_orig, "light_accent_typo", rng), q_orig, mode, tier, tk, "light_accent_typo", pids)
            _add_route(_apply_noise_variant(q_orig, "partial_no_accent", rng), q_orig, mode, tier, tk, "partial_no_accent", pids)
            alt_v = rng.choice(("telex_leak", "space_shift", "abbrev"))
            _add_route(_apply_noise_variant(q_orig, alt_v, rng), q_orig, mode, tier, tk, alt_v, pids)

    # 1b. Safe dev entities from relationships.jsonl
    safe_ent_pages: dict[str, set[int]] = defaultdict(set)
    rels_path = index_dir / "relationships.jsonl"
    if rels_path.is_file():
        for ln in rels_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                rel = json.loads(ln)
            except json.JSONDecodeError:
                continue
            props = rel.get("props") or {}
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
            slabel = rel.get("src_label") or rel.get("sub_label") or ""
            sname = str(rel.get("src_name") or "").strip()
            if slabel in {"CayTrong", "GiongCay"} and sname:
                safe_ent_pages[sname].update(rpids)

    safe_entities = sorted(safe_ent_pages.keys())
    rng.shuffle(safe_entities)

    templates = (
        ("Cho biết năng suất của {name}?", "local", "narrow", 5),
        ("Thời gian sinh trưởng và năng suất của {name} là bao nhiêu?", "local", "balanced", 8),
        ("Thuốc hoạt chất nào phòng trừ sâu bệnh trên {name} hiệu quả?", "hybrid", "balanced", 12),
        ("So sánh đặc tính chống chịu và năng suất của {name} với các giống khác?", "hybrid", "broad", 20),
        ("Tổng hợp toàn bộ kỹ thuật canh tác và sâu bệnh phổ biến của {name}?", "global", "broad", 26),
        ("Giống {name} thuộc họ thực vật nào và có nguồn gốc từ đâu?", "hybrid", "balanced", 12),
    )
    variant_weights: list[tuple[str, float]] = [
        ("clean_identity", 0.34),
        ("light_accent_typo", 0.16),
        ("no_accent", 0.14),
        ("partial_no_accent", 0.12),
        ("telex_leak", 0.10),
        ("abbrev", 0.08),
        ("space_shift", 0.06),
    ]
    v_names = [v for v, _w in variant_weights]
    v_probs = [w for _v, w in variant_weights]

    # 1c. Negation contrast & Nonce/OOD copy augmentation (~10% of route samples)
    nonce_target = max(40, int(target_route * 0.05))
    for _ in range(nonce_target):
        ent = rng.choice(_NONCE_ENTITIES)
        tmpl, mode, tier, tk = rng.choice(templates[:3])
        q_clean = tmpl.format(name=ent)
        _add_route(q_clean, q_clean, mode, tier, tk, "nonce_ood_copy", [])

    neg_target = max(40, int(target_route * 0.06))
    for _ in range(neg_target):
        name = rng.choice(safe_entities) if safe_entities else rng.choice(_NONCE_ENTITIES)
        pids = sorted(safe_ent_pages[name]) if name in safe_ent_pages else []
        tmpl, mode, tier, tk = rng.choice(_NEGATION_TEMPLATES)
        q_clean = tmpl.format(name=name)
        var = rng.choices(("clean_identity", "no_accent", "light_accent_typo", "abbrev"), weights=(0.45, 0.25, 0.2, 0.1), k=1)[0]
        _add_route(_apply_noise_variant(q_clean, var, rng), q_clean, mode, tier, tk, f"negation_{var}", pids)

    # 1d. Fill remaining route samples with balanced dev entity variants
    attempts = 0
    while len(route_samples) < target_route and safe_entities and attempts < target_route * 4:
        attempts += 1
        name = rng.choice(safe_entities)
        pids = sorted(safe_ent_pages[name])
        tmpl, mode, tier, tk = rng.choice(templates)
        q_clean = tmpl.format(name=name)
        var = rng.choices(v_names, weights=v_probs, k=1)[0]
        q_in = _apply_noise_variant(q_clean, var, rng)
        _add_route(q_in, q_clean, mode, tier, tk, var, pids)

    route_samples = route_samples[:target_route]

    # 2. Task 2: [POLISH_SHORT_SUMMARY] (~35%)
    polish_samples = _build_polish_samples(
        index_dir=index_dir,
        forbidden_pids=forbidden_pids,
        forbidden_queries=forbidden_queries,
        target_count=target_polish,
        rng=rng,
    )

    all_samples = [*route_samples, *polish_samples]
    rng.shuffle(all_samples)

    # Hard zero-leakage assertion before writing
    leaked_pids = sum(1 for r in all_samples if set(r.get("source_page_ids") or []) & forbidden_pids)
    leaked_queries = sum(1 for r in all_samples if norm_vi_key(str(r.get("user") or "")) in forbidden_queries)
    if leaked_pids or leaked_queries:
        raise RuntimeError(f"Leakage detected! leaked_pids={leaked_pids}, leaked_queries={leaked_queries}")

    val_count = max(100, int(len(all_samples) * 0.1)) if len(all_samples) >= 200 else max(1, len(all_samples) // 10)
    val_rows = all_samples[:val_count]
    train_rows = all_samples[val_count:]

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n",
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n",
        encoding="utf-8",
    )

    task_counts = Counter(r["task"] for r in all_samples)
    total = len(all_samples) or 1
    route_vars = Counter(r["variant"] for r in all_samples if r["task"] == "normalize_and_route")
    route_total = sum(route_vars.values()) or 1
    polish_vars = Counter(r["variant"] for r in all_samples if r["task"] == "polish_short_summary")
    topk_counts = Counter(
        json.loads(r["assistant"])["top_k"]
        for r in all_samples
        if r["task"] == "normalize_and_route"
    )

    meta = {
        "version": "v6.0_option_b",
        "index_dir": str(index_dir),
        "total": len(all_samples),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "task_counts": dict(sorted(task_counts.items())),
        "task_shares": {k: round(v / total, 4) for k, v in sorted(task_counts.items())},
        "route_variant_counts": dict(sorted(route_vars.items())),
        "route_variant_shares": {k: round(v / route_total, 4) for k, v in sorted(route_vars.items())},
        "polish_variant_counts": dict(sorted(polish_vars.items())),
        "top_k_bucket_counts": {str(k): v for k, v in sorted(topk_counts.items())},
        "forbidden_page_ids_count": len(forbidden_pids),
        "forbidden_queries_count": len(forbidden_queries),
        "copy_paste_quarantined_pids": sorted(COPY_PASTE_QUARANTINE_PIDS),
        "leaked_page_ids": leaked_pids,
        "leaked_queries": leaked_queries,
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leak-free v6.0 Option B SFT dataset for WikiCrop SLM.")
    parser.add_argument("--index-dir", default="")
    parser.add_argument("--out-dir", default="data/slm_sft_v60")
    parser.add_argument("--seed", type=int, default=60)
    parser.add_argument("--target-total", type=int, default=3600)
    args = parser.parse_args()

    if args.index_dir:
        idx = Path(args.index_dir)
    elif (Path("data/graphrag_index_v60") / "facts.jsonl").is_file():
        idx = Path("data/graphrag_index_v60")
    else:
        idx = Path("data/graphrag_index_v57")

    meta = build_v60_dataset(idx, Path(args.out_dir), seed=args.seed, target_total=args.target_total)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
