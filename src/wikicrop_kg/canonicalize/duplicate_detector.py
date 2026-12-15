"""Stage 3: Phát hiện trang trùng lặp (Lạc vs Lạc/Đậu phộng, Chuối tá quạ vs tạ quạ) & gộp đa trang về 1 CayTrong."""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key


def _strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in s if not unicodedata.combining(ch)).lower().strip()


def detect_duplicate_page_candidates(pages_meta: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Phát hiện các cặp trang nghi trùng tên/chính tả để đưa vào Tier 2 gộp danh tính an toàn."""
    active = [p for p in pages_meta if p.get("page_type") not in {"redirect", "junk", "main_page"}]
    candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[int, int]] = set()

    # 1) Slash alias overlap (giữ dấu tiếng Việt để tránh Dừa == Dứa)
    by_slash_part: dict[str, list[dict[str, Any]]] = {}
    for p in active:
        for part in re.split(r"/", p["title"]):
            norm_p = norm_vi_key(part)
            if len(norm_p) >= 2:
                by_slash_part.setdefault(norm_p, []).append(p)
    for norm_p, grp in by_slash_part.items():
        if len(grp) > 1:
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    a, b = grp[i], grp[j]
                    pair = (min(a["page_id"], b["page_id"]), max(a["page_id"], b["page_id"]))
                    if pair not in seen_pairs and ("/" in a["title"] or "/" in b["title"]):
                        seen_pairs.add(pair)
                        candidates.append({
                            "tier": "tier2_clustered",
                            "code": "DUPLICATE_PAGE_CANDIDATE",
                            "reason": "slash_alias_match",
                            "page_a": {"page_id": a["page_id"], "title": a["title"]},
                            "page_b": {"page_id": b["page_id"], "title": b["title"]},
                            "similarity": 1.0,
                        })

    # 2) Accent-stripped spelling near-duplicates (e.g., "Chuối tá quạ" vs "Chuối tạ quạ", "Lúa AGPPS103" vs "AGPPS 103")
    n = len(active)
    for i in range(n):
        a = active[i]
        sa = _strip_accents(a["title"])
        comp_a = re.sub(r"[^a-z0-9]", "", sa)
        for j in range(i + 1, n):
            b = active[j]
            pair = (min(a["page_id"], b["page_id"]), max(a["page_id"], b["page_id"]))
            if pair in seen_pairs:
                continue
            ho_a = ((a.get("infobox") or {}).get("Ho") or "").strip().lower()
            ho_b = ((b.get("infobox") or {}).get("Ho") or "").strip().lower()
            if ho_a and ho_b and ho_a != ho_b:
                continue
            sb = _strip_accents(b["title"])
            comp_b = re.sub(r"[^a-z0-9]", "", sb)
            if (
                (not ho_a or not ho_b)
                and norm_vi_key(a["title"]) != norm_vi_key(b["title"])
                and sa == sb
                and (len(comp_a) <= 8 or len(comp_b) <= 8)
            ):
                # Accent collisions on short titles are especially likely to be distinct crops (Dứa/Dừa).
                continue
            if not comp_a or not comp_b:
                continue
            # Ignore pure variety numbering differences like OM5451 vs OM6976
            if comp_a == comp_b or (sa == sb and abs(len(a["title"]) - len(b["title"])) <= 1):
                seen_pairs.add(pair)
                candidates.append({
                    "tier": "tier2_clustered",
                    "code": "DUPLICATE_PAGE_CANDIDATE",
                    "reason": "accent_or_punctuation_variant",
                    "page_a": {"page_id": a["page_id"], "title": a["title"]},
                    "page_b": {"page_id": b["page_id"], "title": b["title"]},
                    "similarity": 0.99,
                })
            elif (
                len(comp_a) >= 8
                and len(comp_b) >= 8
                and not (comp_a.startswith("kythuat") ^ comp_b.startswith("kythuat"))
                and not (comp_a.startswith("danhsach") ^ comp_b.startswith("danhsach"))
            ):
                # Giữ dấu tiếng Việt cho so sánh chuỗi con (tránh ghép dưa hấu <-> dừa)
                vi_a = re.sub(r"[^\w]", "", norm_vi_key(a["title"]))
                vi_b = re.sub(r"[^\w]", "", norm_vi_key(b["title"]))
                if not (vi_a in vi_b or vi_b in vi_a):
                    continue
                # Bỏ qua cặp cây mẹ vs giống con (vd Khoai lang vs Khoai lang KB1) khi không có '/'
                if "/" not in a["title"] and "/" not in b["title"]:
                    w_a = norm_vi_key(a["title"]).split()
                    w_b = norm_vi_key(b["title"]).split()
                    shorter_w, longer_w = (w_a, w_b) if len(w_a) <= len(w_b) else (w_b, w_a)
                    if len(shorter_w) < len(longer_w) and longer_w[: len(shorter_w)] == shorter_w:
                        continue
                # Bỏ qua các mã giống chữ-số khác nhau (vd KT1 vs KT10, OM5451 vs OM6976)
                codes_a = re.findall(r"\b(?:[a-z]+\d+[a-z0-9]*|\d+[a-z]+)\b", sa)
                codes_b = re.findall(r"\b(?:[a-z]+\d+[a-z0-9]*|\d+[a-z]+)\b", sb)
                if codes_a and codes_b and codes_a != codes_b:
                    continue
                if SequenceMatcher(None, comp_a, comp_b).ratio() >= 0.78:
                    seen_pairs.add(pair)
                    candidates.append({
                        "tier": "tier2_clustered",
                        "code": "DUPLICATE_PAGE_CANDIDATE",
                        "reason": "substring_code_variant",
                        "page_a": {"page_id": a["page_id"], "title": a["title"]},
                        "page_b": {"page_id": b["page_id"], "title": b["title"]},
                        "similarity": round(SequenceMatcher(None, comp_a, comp_b).ratio(), 3),
                    })

    return candidates
