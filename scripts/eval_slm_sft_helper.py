"""Helper nhỏ tạo câu hỏi biến thể cố định (không dấu / viết tắt) để đo năng lực chuẩn hóa của AI local."""

from __future__ import annotations

import hashlib
import random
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


def _strip_accents(text: str) -> str:
    s = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")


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
