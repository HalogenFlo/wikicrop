"""Versioned loader for offline KG curation & canonicalization ontology (`data/ontology/kg_curation_ontology.json`)."""

from __future__ import annotations

import json
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

_CURATION_ONTOLOGY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "kg_curation_ontology.json"
_LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_curation_ontology() -> dict[str, Any]:
    """Load the full KG curation ontology JSON once per process."""
    if not _CURATION_ONTOLOGY_PATH.is_file():
        raise RuntimeError(f"Curation ontology file is missing: {_CURATION_ONTOLOGY_PATH}")
    try:
        data = json.loads(_CURATION_ONTOLOGY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        _LOGGER.warning("Could not load curation ontology %s: %s", _CURATION_ONTOLOGY_PATH, exc)
        raise RuntimeError(
            f"Could not load curation ontology {_CURATION_ONTOLOGY_PATH}: {exc}"
        ) from exc
    if isinstance(data, dict):
        return data
    raise RuntimeError(
        f"Curation ontology {_CURATION_ONTOLOGY_PATH} must contain a JSON object"
    )


def get_curation_section(section: str) -> dict[str, Any]:
    """Return a top-level section (`edc_v60`, `build_v60`, `v53_remediation`)."""
    val = load_curation_ontology().get(section)
    return val if isinstance(val, dict) else {}


def compile_term_word_regex(terms: list[str] | tuple[str, ...]) -> re.Pattern[str]:
    """Compile a boundary-safe case-insensitive regex from an ontology term list."""
    parts = [re.escape(str(t).strip()).replace(r"\ ", r"\s+") for t in terms if str(t).strip()]
    if not parts:
        return re.compile(r"(?!)", re.IGNORECASE)
    parts.sort(key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)", re.IGNORECASE)


def compile_ontology_pattern(pattern: str, fallback: str = r"(?!)") -> re.Pattern[str]:
    """Compile a regex string loaded from ontology JSON."""
    raw = (pattern or "").strip() or fallback
    return re.compile(raw)
