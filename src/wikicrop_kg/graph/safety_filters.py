"""Single source of truth for Cypher and Python retrieval safety predicates."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from typing import Any

EXCLUDED_PAGE_TYPES = frozenset({"main_page", "list", "variety_list"})
EXCLUDED_PAGE_TITLES = frozenset({"main page", "trang chinh"})

_EXCLUDED_PAGE_TYPES_CYPHER = "['main_page', 'list', 'variety_list']"
_EXCLUDED_PAGE_TITLES_CYPHER = "['main page', 'trang chinh', 'trang chính']"
_ALIAS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

__all__ = [
    "EXCLUDED_PAGE_TITLES",
    "EXCLUDED_PAGE_TYPES",
    "doc_safe_cypher",
    "fact_safe_cypher",
    "is_safe_doc",
    "is_safe_entity",
    "is_safe_fact",
    "is_safe_rel",
    "is_safe_text_unit",
    "rel_safe_cypher",
    "unit_safe_cypher",
]


def _validate_alias(alias: str) -> str:
    cleaned = (alias or "").strip()
    if not _ALIAS_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid Cypher alias: {alias!r}")
    return cleaned


def _is_true_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes"}
    return False


def _fold_title(val: Any) -> str:
    s = str(val or "").strip().lower().replace("đ", "d")
    nfd = unicodedata.normalize("NFD", s)
    no_acc = "".join(ch for ch in nfd if not unicodedata.combining(ch))
    return " ".join(no_acc.split())


def _path_has_reference(obj: Mapping[str, Any]) -> bool:
    for field in ("heading_path", "section_path"):
        val = obj.get(field)
        if not val:
            continue
        if isinstance(val, (list, tuple, set)):
            text = " ".join(str(x or "") for x in val)
        else:
            text = str(val)
        low = text.lower()
        if "tham khảo" in low or "tham khao" in low:
            return True
    return False


def _text_has_access_date(obj: Mapping[str, Any]) -> bool:
    low = str(obj.get("clean_text") or "").lower()
    return "truy cập ngày" in low or "truy cap ngay" in low


def _is_safe_common(obj: Mapping[str, Any]) -> bool:
    if _is_true_flag(obj.get("source_quarantined")):
        return False
    if _is_true_flag(obj.get("exclude_from_retrieval")):
        return False
    page_type = str(obj.get("page_type") or "").strip().lower()
    if page_type in EXCLUDED_PAGE_TYPES:
        return False
    for title_field in ("title", "page_title"):
        if _fold_title(obj.get(title_field)) in EXCLUDED_PAGE_TITLES:
            return False
    if _is_true_flag(obj.get("is_reference_section")):
        return False
    if str(obj.get("chunk_kind") or "").strip().lower() == "reference_section":
        return False
    if _path_has_reference(obj):
        return False
    return not _text_has_access_date(obj)


def _common_cypher_clauses(alias: str) -> list[str]:
    a = _validate_alias(alias)
    return [
        f"coalesce({a}.source_quarantined, false) = false",
        f"coalesce({a}.exclude_from_retrieval, false) = false",
        f"NOT (toLower(coalesce({a}.page_type, '')) IN {_EXCLUDED_PAGE_TYPES_CYPHER})",
        f"NOT (toLower(coalesce({a}.title, '')) IN {_EXCLUDED_PAGE_TITLES_CYPHER})",
        f"NOT (toLower(coalesce({a}.page_title, '')) IN {_EXCLUDED_PAGE_TITLES_CYPHER})",
        f"coalesce({a}.is_reference_section, false) = false",
        f"NOT (toLower(coalesce({a}.chunk_kind, '')) = 'reference_section')",
        (
            f"NOT (toLower(coalesce({a}.heading_path, '')) CONTAINS 'tham khảo' "
            f"OR toLower(coalesce({a}.heading_path, '')) CONTAINS 'tham khao' "
            f"OR toLower(coalesce({a}.section_path, '')) CONTAINS 'tham khảo' "
            f"OR toLower(coalesce({a}.section_path, '')) CONTAINS 'tham khao')"
        ),
        (
            f"NOT (toLower(coalesce({a}.clean_text, '')) CONTAINS 'truy cập ngày' "
            f"OR toLower(coalesce({a}.clean_text, '')) CONTAINS 'truy cap ngay')"
        ),
    ]


def doc_safe_cypher(alias: str = "doc") -> str:
    """Return a Cypher boolean predicate excluding unsafe source documents."""
    return "(" + " AND ".join(_common_cypher_clauses(alias)) + ")"


def unit_safe_cypher(alias: str = "u") -> str:
    """Return a Cypher boolean predicate excluding unsafe text units."""
    return "(" + " AND ".join(_common_cypher_clauses(alias)) + ")"


def rel_safe_cypher(alias: str = "r") -> str:
    """Return a Cypher boolean predicate excluding unsafe relationships."""
    a = _validate_alias(alias)
    clauses = [
        f"coalesce({a}.source_quarantined, false) = false",
        f"coalesce({a}.inferred_page_context, false) = false",
        f"coalesce({a}.exclude_from_retrieval, false) = false",
    ]
    return "(" + " AND ".join(clauses) + ")"


def fact_safe_cypher(alias: str = "f") -> str:
    """Return a Cypher boolean predicate excluding unsafe N-ary facts."""
    a = _validate_alias(alias)
    clauses = [
        *_common_cypher_clauses(a),
        f"coalesce({a}.unit_anomaly, false) = false",
    ]
    return "(" + " AND ".join(clauses) + ")"


def is_safe_doc(doc: Mapping[str, Any] | None) -> bool:
    """Return True if a source document dict passes all retrieval safety checks."""
    if not isinstance(doc, Mapping):
        return False
    return _is_safe_common(doc)


def is_safe_text_unit(unit: Mapping[str, Any] | None) -> bool:
    """Return True if a text unit dict passes all retrieval safety checks."""
    if not isinstance(unit, Mapping):
        return False
    return _is_safe_common(unit)


def is_safe_rel(rel: Mapping[str, Any] | None) -> bool:
    """Return True if a relationship dict passes all retrieval safety checks."""
    if not isinstance(rel, Mapping):
        return False
    if not _is_safe_common(rel):
        return False
    if _is_true_flag(rel.get("inferred_page_context")):
        return False
    props = rel.get("props")
    return not (
        isinstance(props, Mapping)
        and (not _is_safe_common(props) or _is_true_flag(props.get("inferred_page_context")))
    )


def is_safe_fact(fact: Mapping[str, Any] | None) -> bool:
    """Return True if a fact dict passes all retrieval safety checks."""
    if not isinstance(fact, Mapping):
        return False
    if not _is_safe_common(fact):
        return False
    return not _is_true_flag(fact.get("unit_anomaly"))


def is_safe_entity(ent: Mapping[str, Any] | None) -> bool:
    """Return True if an entity dict passes all retrieval safety checks."""
    if not isinstance(ent, Mapping):
        return False
    if not _is_safe_common(ent):
        return False
    return _fold_title(ent.get("ten")) not in EXCLUDED_PAGE_TITLES
