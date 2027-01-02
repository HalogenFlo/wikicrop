"""Shared lightweight helpers for WikiCrop evaluation and audit scripts."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def norm_text(text: str | None) -> str:
    """Normalize Unicode NFC, collapse whitespace, strip, and lowercase."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip().lower()


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load non-empty JSON objects from a UTF-8 JSONL file (returns [] if missing)."""
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> None:
    """Write an iterable of dict rows to a UTF-8 JSONL file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
