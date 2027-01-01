"""Shared, data-independent entity linking guards for retrieval v7.12."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Any

_TRADEMARK_RE = re.compile(r"(?:\u00ae|\u2122|TM)", re.IGNORECASE)
_GENERIC_PEST = frozenset({"ray", "rep", "bo", "sau", "nam", "co"})
_CHEMICAL_CONTEXT_RE = re.compile(
    r"\b(?:hoa chat|hoat chat|thuoc|bvtv|phun|bon|ham luong|thanh phan|phan bon|nong do)\b",
    re.IGNORECASE,
)
_LEGALITY_RE = re.compile(r"\b(?:cam|bi cam|hop phap|duoc phep|quy dinh|thong tu|dang ky)\b", re.IGNORECASE)


def fold_text(value: str) -> str:
    text = str(value or "").replace("\u0111", "d").replace("\u0110", "D")
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", text).strip().lower()


def normalize_entity_surface(value: str) -> str:
    """Normalize cultivar spacing and trademark marks for matching only."""
    text = _TRADEMARK_RE.sub("", fold_text(value))
    return re.sub(r"(?<=[a-z])\s+(?=\d)|(?<=\d)\s+(?=[a-z])", "", text)


def digits_match(token_a: str, token_b: str) -> bool:
    """Digit-lock alphanumeric token pairs; non-code tokens trivially match."""
    da = "".join(re.findall(r"\d", token_a))
    db = "".join(re.findall(r"\d", token_b))
    return da == db


def allow_single_word_fuzzy(token: str) -> bool:
    return len(re.sub(r"\W", "", token)) >= 6


def is_chemical_legality_query(query: str) -> bool:
    q = fold_text(query)
    if not _LEGALITY_RE.search(q):
        return False
    if re.search(r"\b(?:thuoc|bvtv|hoa chat|hoat chat|endosulfan|chlorpyrifos)\b", q):
        return True
    try:
        from wikicrop_kg.verify.pesticide_safety_gate import detect_banned_bvtv_materials

        return bool(detect_banned_bvtv_materials(query))
    except ImportError:
        return False


def is_chemical_cao_reference(query: str) -> bool:
    raw = str(query or "")
    return bool(_CHEMICAL_CONTEXT_RE.search(fold_text(raw)) or re.search(r"(?<![A-Za-z])CaO(?![A-Za-z])", raw))


_SHORT_CHEM_ELEMENT_SYMS = frozenset({
    "ca", "bo", "cu", "zn", "fe", "mn", "mg", "na", "cl", "s", "p", "k", "n", "b",
})


def should_block_ambiguous_short_entity(entity: dict[str, Any], query: str) -> bool:
    key = str(entity.get("key") or entity.get("entity_key") or "").casefold()
    label = str(entity.get("sub_label") or entity.get("label") or "")
    raw_name = str(entity.get("ten") or entity.get("name") or "").strip()
    name = fold_text(raw_name)
    if key in {"hoatchatduongchat:cao", "hoatchatduongchat:calcium_oxide"}:
        return not is_chemical_cao_reference(query)
    if label == "HoatChatDuongChat" and name in _SHORT_CHEM_ELEMENT_SYMS:
        q_raw = str(query or "")
        q_fold = fold_text(q_raw)
        has_chem_ctx = bool(_CHEMICAL_CONTEXT_RE.search(q_fold))
        has_case_sym = bool(
            re.search(rf"(?<![A-Za-zÀ-ỹĐđ]){re.escape(raw_name)}(?![A-Za-zÀ-ỹĐđ])", q_raw)
            and any(ch.isupper() for ch in raw_name)
        )
        if not has_chem_ctx and not has_case_sym:
            return True
    if label == "PhanNhomGiong" and name in {"lun", "cao"}:
        q = fold_text(query)
        if re.search(r"(?<!\w)(?:benh|sau)\s+(?:lun\s+xoan\s+la|lun\s+soc\s+den)(?!\w)", q):
            return True
    return label == "SanPhamVatTu" and name in {"giong", "cay", "hat", "la", "qua", "cu", "re", "than", "hoa", "dat", "nuoc"}


def post_filter_linked_entities(entities: Iterable[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    items = [e for e in entities if isinstance(e, dict) and not should_block_ambiguous_short_entity(e, query)]
    if is_chemical_legality_query(query):
        items = [e for e in items if str(e.get("sub_label") or e.get("label") or "") not in {"CayTrong", "GiongCay"}]
    return prune_generic_pest_entities(items, query)


def prune_generic_pest_entities(entities: Iterable[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    """Drop generic SauBenh umbrella hits when a specific pest/disease is anchored."""
    items = list(entities)
    specific = [e for e in items if str(e.get("sub_label") or e.get("label") or "") == "SauBenh"
                and fold_text(str(e.get("ten") or "")) not in _GENERIC_PEST]
    if not specific:
        return items
    q = fold_text(query)
    has_specific_context = any(
        any(len(t) >= 4 and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", q) for t in fold_text(str(e.get("ten") or "")).split())
        for e in specific
    )
    if not has_specific_context:
        return items
    return [e for e in items if not (str(e.get("sub_label") or e.get("label") or "") == "SauBenh"
        and fold_text(str(e.get("ten") or "")) in _GENERIC_PEST)]
