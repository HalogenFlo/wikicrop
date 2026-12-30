"""Tiện ích JSON chuẩn hóa, băm SHA-256, làm sạch fence và chuẩn hóa slug tiếng Việt."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any


def canonical_json(value: Any) -> str:
    """Tuần tự hóa JSON ổn định theo thứ tự khóa, chuẩn UTF-8."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def content_hash(value: Any) -> str:
    """Tính SHA-256 trên biểu diễn JSON chuẩn hóa (hoặc chuỗi trực tiếp)."""
    if isinstance(value, str):
        raw = unicodedata.normalize("NFC", value).encode("utf-8")
    else:
        raw = canonical_json(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def strip_json_fences(text: str) -> str:
    """Extract the first balanced JSON object or array, including from prose/fences."""
    cleaned = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL)
    source = fenced.group(1) if fenced else cleaned
    for start, char in enumerate(source):
        if char not in "{[":
            continue
        closing = "}" if char == "{" else "]"
        depth = 0
        in_string = False
        escaped = False
        for end in range(start, len(source)):
            current = source[end]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == char:
                depth += 1
            elif current == closing:
                depth -= 1
                if depth == 0:
                    candidate = source[start:end + 1]
                    try:
                        json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    return candidate
        
    return source.strip() if fenced else cleaned


_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def slugify_vi(text: str) -> str:
    """Chuyển chuỗi tiếng Việt có dấu thành slug ASCII ổn định dùng cho khóa đồ thị."""
    nfc = unicodedata.normalize("NFC", text or "").strip()
    nfc = nfc.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", nfc)
    ascii_str = "".join(ch for ch in nfkd if not unicodedata.combining(ch)).lower()
    slug = _NON_ALNUM_RE.sub("_", ascii_str).strip("_")
    return slug or "khong_xac_dinh"


def norm_vi_key(text: str) -> str:
    """Chuẩn hóa khóa so khớp tiếng Việt giữ nguyên dấu (NFC, viết thường, gộp khoảng trắng)."""
    nfc = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", nfc).strip().lower()
