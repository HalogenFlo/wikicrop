"""Runtime orchestration layer for WikiCrop-KG v7.11 local AI stages."""

from __future__ import annotations

import inspect
import re
import threading
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.core.contracts_v711 import DraftOutline, EvidencePacket, schema_hash_v711
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine
from wikicrop_kg.local_ai.chunk_processor import (
    _ANAPHORA_PRONOUN_RE,
    ChunkProcessResult,
    MicroSection,
    SequentialChunkProcessor,
)
from wikicrop_kg.local_ai.query_decomposer import QueryDecomposer, StructuredQueryPlan
from wikicrop_kg.local_ai.rewriter import RewriteResult, ShortSummaryPolisher
from wikicrop_kg.web.v711_pipeline_fixes import is_protected_caveat_paragraph

_NEO4J_CLASS_LABELS = frozenset({
    "CayTrong",
    "GiongCay",
    "PhanNhomGiong",
    "SauBenh",
    "SanPhamVatTu",
    "HoatChatDuongChat",
    "DiaPhuong",
    "DiaDanh",
    "DonViTacGia",
    "TacGiaDonVi",
    "BoPhanCay",
    "CongDungSanPham",
    "TaiNguyenGen",
    "PhanLoaiSinhHoc",
    "NhomCay",
    "Concept",
    "KhaiNiemMien",
    "ThucTheCayTrong",
    "DieuKienMoiTruong",
    "GiaiDoanSinhTruong",
    "TinhTrang",
    "BuocCanhTac",
    "TrieuChung",
})
_SPECIFIC_ENTITY_TYPES = frozenset({"GiongCay", "PhanNhomGiong", "SauBenh", "SanPhamVatTu", "HoatChatDuongChat"})
_COMPARATIVE_CUE_RE = re.compile(
    r"\b(?:so\s+với|so\s+sánh|khác\s+với|khác\s+nhau|trong\s+khi|hơn\s+so)\b",
    re.IGNORECASE,
)
_UNIT_ID_RE = re.compile(r"u:(-?\d+):(-?\d+)")
_CODE_ENTITY_RE = re.compile(
    r"\b(?!(?:K2O|P2O5|CO2|H2O|NPK|TT-?BNNMT|BNNMT|ND-?CP|TCVN|QCVN|ISO|BVTV|EC|WP|WG|WSG|WDG|SC|SL|SP|SG|EW|FS|GR|OD)(?=[-.\d]|\b))[A-ZĐ]{2,6}[-.]?\d+[A-Z0-9.-]*\b"
)
_NUMBER_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹĐđ0-9])(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?)(?![A-Za-zÀ-ỹĐđ0-9])"
)


@dataclass
class V711OrchestrationResult:
    """Structured output returned by `V711AIOrchestrator.analyze_and_plan`."""

    query_plan: dict[str, Any] = field(default_factory=dict)
    multihop_paths: list[dict[str, Any]] = field(default_factory=list)
    multihop_packet: EvidencePacket | None = None
    outline: DraftOutline | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)
    plan_obj: StructuredQueryPlan | None = None


def _fold_ascii(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text or "").replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", nfc)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


def _first_str(row: Mapping[str, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        val = row.get(key)
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    return default


def _safe_int(value: Any, default: int = -1) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _parse_unit_id(unit_id: str) -> tuple[int, int]:
    match = _UNIT_ID_RE.fullmatch((unit_id or "").strip())
    if not match:
        return -1, -1
    return int(match.group(1)), int(match.group(2))


def _extract_heading_path(row: Mapping[str, Any]) -> str:
    for key in ("heading_path", "headingPath", "heading", "section_path"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            parts = [str(item).strip() for item in val if str(item or "").strip()]
            if parts:
                return " > ".join(parts)
        else:
            text = str(val).strip()
            if text:
                return text
    return ""


def _extract_entity_mentions(row: Mapping[str, Any]) -> tuple[str, ...]:
    for key in ("entity_mentions", "entityMentions", "mentions"):
        raw = row.get(key)
        if raw is None:
            continue
        if isinstance(raw, str):
            text = raw.strip()
            return (text,) if text else ()
        if isinstance(raw, (list, tuple, set)):
            items: list[str] = []
            seen: set[str] = set()
            for item in raw:
                if isinstance(item, Mapping):
                    name = _first_str(item, "name", "label", "name_vi", "ten", "entity_name", "key")
                else:
                    name = str(item or "").strip()
                normed = norm_vi_key(name)
                if name and normed not in seen:
                    seen.add(normed)
                    items.append(name)
            return tuple(items)
    return ()


def _extract_display_name(ent: Mapping[str, Any]) -> str:
    name = _first_str(ent, "ten", "ten_chinh", "name_vi", "entity_name", "name")
    if name:
        return name
    lbl = _first_str(ent, "label")
    if lbl and lbl not in _NEO4J_CLASS_LABELS:
        return lbl
    return ""


def _extract_entity_type(ent: Mapping[str, Any]) -> str:
    for key in ("entity_type", "sub_label", "label", "type", "kind", "label_type"):
        val = _first_str(ent, key)
        if val in _NEO4J_CLASS_LABELS:
            return val
    return _first_str(ent, "entity_type", "type", "kind", "label_type")


def _strip_page_title_prefix(title: str) -> str:
    normed = norm_vi_key(title)
    return re.sub(r"^(?:cây|giống(?:\s+cây)?|bài\s+viết)\s+", "", normed).strip()


def _build_entity_lookups(
    entities: Sequence[Mapping[str, Any]] | None,
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]], list[str]]:
    by_key: dict[str, Mapping[str, Any]] = {}
    by_name: dict[str, Mapping[str, Any]] = {}
    names: list[str] = []
    seen_names: set[str] = set()
    for ent in entities or ():
        if not isinstance(ent, Mapping):
            continue
        key = _first_str(ent, "key", "entity_key", "id", "node_id", "local_id")
        name = _extract_display_name(ent)
        if key:
            by_key.setdefault(norm_vi_key(key), ent)
        if name:
            normed_name = norm_vi_key(name)
            by_name.setdefault(normed_name, ent)
            if normed_name not in seen_names:
                seen_names.add(normed_name)
                names.append(name)
        for alias_key in ("cach_goi", "aliases"):
            raw_aliases = ent.get(alias_key)
            if isinstance(raw_aliases, (list, tuple, set)):
                for alias in raw_aliases:
                    alias_str = str(alias or "").strip()
                    alias_norm = norm_vi_key(alias_str)
                    if len(alias_norm) >= 2:
                        by_name.setdefault(alias_norm, ent)
                        if alias_norm not in seen_names:
                            seen_names.add(alias_norm)
                            names.append(alias_str)
    return by_key, by_name, names


def _resolve_entity_meta(
    row: Mapping[str, Any],
    by_key: dict[str, Mapping[str, Any]],
    by_name: dict[str, Mapping[str, Any]],
) -> tuple[str, str, str]:
    entity_key = _first_str(row, "entity_key", "subject_key", "variety_key", "crop_key", "pest_key", "key")
    entity_name = _first_str(row, "entity_name", "subject_name", "variety_name", "entity", "subject", "ten", "ten_chinh", "name", "name_vi")
    if not entity_name:
        row_lbl = _first_str(row, "label")
        if row_lbl and row_lbl not in _NEO4J_CLASS_LABELS:
            entity_name = row_lbl
    entity_type = _extract_entity_type(row)

    matched: Mapping[str, Any] | None = None
    if entity_key:
        matched = by_key.get(norm_vi_key(entity_key))
    if matched is None and entity_name:
        matched = by_name.get(norm_vi_key(entity_name))
    if matched is not None:
        if not entity_key:
            entity_key = _first_str(matched, "key", "entity_key", "id", "node_id", "local_id")
        if not entity_name:
            entity_name = _extract_display_name(matched)
        if not entity_type:
            entity_type = _extract_entity_type(matched)

    return entity_key, entity_name, entity_type


def _format_fact_field(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Mapping):
        return _first_str(val, "ten", "ten_chinh", "name_vi", "entity_name", "name", "label", "text", "value", "key")
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        parts: list[str] = []
        seen: set[str] = set()
        for item in val:
            text = _format_fact_field(item)
            if text and text not in seen:
                seen.add(text)
                parts.append(text)
        return ", ".join(parts)
    return str(val).strip()


def _append_unit_if_missing(val_text: str, unit: str) -> str:
    val_clean = val_text.strip()
    unit_clean = unit.strip()
    if not val_clean or not unit_clean:
        return val_clean
    val_fold = val_clean.casefold()
    unit_fold = unit_clean.casefold()
    if val_fold == unit_fold or val_fold.endswith(unit_fold):
        return val_clean
    if any(ch.isalnum() for ch in unit_fold):
        if re.search(rf"(?:(?<!\w)|(?<=\d)){re.escape(unit_fold)}(?!\w)", val_fold):
            return val_clean
    elif unit_fold in val_fold:
        return val_clean
    sep = "" if unit_clean.startswith(("%", "°")) else " "
    return f"{val_clean}{sep}{unit_clean}"


def _compose_fact_text(
    row: Mapping[str, Any],
    entity_name: str,
    by_key: dict[str, Mapping[str, Any]],
) -> str:
    entity_norm = norm_vi_key(entity_name) if entity_name else ""
    explicit = _first_str(row, "summary", "formatted", "text", "fact_text", "sentence", "statement")
    if explicit and (not entity_norm or norm_vi_key(explicit) != entity_norm):
        return explicit

    predicate = _first_str(
        row,
        "trait_name",
        "attribute_canonical",
        "attribute_name",
        "trait_label",
        "predicate",
        "relation",
        "rel_type",
        "relation_type",
        "trait",
        "trait_key",
        "slot",
        "aspect",
    )

    val_text = ""
    for val_key in (
        "raw_value",
        "value",
        "object",
        "value_text",
        "display_value",
        "object_name",
        "target_name",
    ):
        cand = row.get(val_key)
        if cand is None:
            continue
        cand_text = _format_fact_field(cand)
        if cand_text:
            val_text = cand_text
            break

    if not val_text:
        obj_key = _first_str(row, "object_key", "target_key")
        obj_ent = by_key.get(norm_vi_key(obj_key)) if obj_key else None
        val_text = _first_str(obj_ent, "name_vi", "label", "name", "ten") if obj_ent is not None else obj_key

    if val_text:
        unit_raw = _first_str(row, "unit_raw", "unit")
        if unit_raw:
            val_text = _append_unit_if_missing(val_text, unit_raw)
        if entity_name and predicate:
            return f"{entity_name} — {predicate}: {val_text}"
        if entity_name:
            return f"{entity_name}: {val_text}"
        if predicate:
            return f"{predicate}: {val_text}"
        return val_text

    materials_txt = _format_fact_field(row.get("materials"))
    pests_txt = _format_fact_field(row.get("target_pests"))
    dosage_txt = _format_fact_field(row.get("dosage_text"))
    timing_txt = _format_fact_field(row.get("timing_text"))
    guide_parts: list[str] = []
    if pests_txt:
        guide_parts.append(f"Đối tượng phòng trừ: {pests_txt}")
    if materials_txt:
        guide_parts.append(f"Vật tư/hoạt chất: {materials_txt}")
    if dosage_txt:
        guide_parts.append(f"Liều lượng: {dosage_txt}")
    if timing_txt:
        guide_parts.append(f"Thời điểm: {timing_txt}")
    if guide_parts:
        guide_text = "; ".join(guide_parts)
        return f"{entity_name} — {guide_text}" if entity_name else guide_text

    return ""


def _unique_sid(preferred: str, prefix: str, counter: int, used: set[str]) -> str:
    base = preferred.strip() if preferred.strip() else f"{prefix}{counter}"
    cand = base
    suffix = 2
    while cand in used:
        cand = f"{base}_{suffix}"
        suffix += 1
    used.add(cand)
    return cand


def _plan_to_dict(plan: StructuredQueryPlan) -> dict[str, Any]:
    return {
        "query_type": str(plan.query_type),
        "logic": str(plan.logic),
        "shared_entities": list((plan.shared or {}).get("entities") or []),
        "asks": [
            {
                "ask_id": ask.ask_id or f"A{idx}",
                "subject": ask.subject,
                "aspect": ask.aspect,
                "requirement": ask.requirement,
                "span": ask.span,
                "condition": ask.condition,
                "negative_constraint": bool(ask.negative_constraint),
            }
            for idx, ask in enumerate(plan.asks, start=1)
        ],
        "target_hops": list(plan.target_hops or []),
    }


def _extract_anchor_candidates(
    entities: Sequence[Mapping[str, Any]] | None,
    shared_entities: Sequence[str] | None,
) -> list[str]:
    anchors: list[str] = []
    seen: set[str] = set()
    for ent in entities or ():
        if not isinstance(ent, Mapping):
            continue
        ident = _first_str(ent, "id", "node_id", "key", "entity_key", "local_id", "name", "label", "name_vi", "ten")
        if ident and ident not in seen:
            seen.add(ident)
            anchors.append(ident)
    if not anchors:
        for name in shared_entities or ():
            text = str(name or "").strip()
            if text and text not in seen:
                seen.add(text)
                anchors.append(text)
    return anchors


def _resolve_engine_anchors(
    engine: MultiHopPathEngine,
    entities: Sequence[Mapping[str, Any]] | None,
    shared_entities: Sequence[str] | None,
) -> list[str]:
    nodes = getattr(engine, "nodes", None)
    if not isinstance(nodes, Mapping) or not nodes:
        return _extract_anchor_candidates(entities, shared_entities)

    name_to_node_id: dict[str, str] = {}
    for node_id, data in nodes.items():
        if isinstance(data, Mapping):
            for field_name in ("name_vi", "label", "name", "ten", "entity_name"):
                val = data.get(field_name)
                if val is not None and str(val).strip():
                    name_to_node_id.setdefault(norm_vi_key(str(val)), str(node_id))

    resolved: list[str] = []
    seen: set[str] = set()
    for ent in entities or ():
        if not isinstance(ent, Mapping):
            continue
        picked = ""
        for key in ("id", "node_id", "key", "entity_key", "local_id", "name", "label", "name_vi", "ten"):
            val = ent.get(key)
            if val is not None and str(val).strip() in nodes:
                picked = str(val).strip()
                break
        if not picked:
            for key in ("name_vi", "label", "name", "ten", "entity_name"):
                val = ent.get(key)
                if val is not None:
                    mapped = name_to_node_id.get(norm_vi_key(str(val)))
                    if mapped:
                        picked = mapped
                        break
        if not picked:
            picked = _first_str(ent, "id", "node_id", "key", "entity_key", "local_id", "name", "label", "name_vi", "ten")
        if picked and picked not in seen:
            seen.add(picked)
            resolved.append(picked)

    if not resolved:
        for name in shared_entities or ():
            raw = str(name or "").strip()
            if not raw:
                continue
            picked = raw if raw in nodes else name_to_node_id.get(norm_vi_key(raw), raw)
            if picked not in seen:
                seen.add(picked)
                resolved.append(picked)
    return resolved


def _is_legal_warning_text(text: str) -> bool:
    return "[cảnh báo pháp lý" in text.casefold() or "[canh bao phap ly" in _fold_ascii(text)


def _collapse_nested_subject_entities(matched: list[str], *, context_text: str = "") -> list[str]:
    """Collapse parent crop names (e.g. 'Lúa') and short aliases ('ST25') when a specific cultivar ('Lúa ST25') is present.
    Keep parent crop alongside cultivar in comparative sentences so F-08 locks multi-entity numeric claims."""
    if len(matched) <= 1:
        return matched
    is_comparative = bool(_COMPARATIVE_CUE_RE.search(context_text or ""))
    def _strip_generic_head(s: str) -> str:
        sn = norm_vi_key(s)
        return re.sub(r"^(?:cây|giống|loài|cay|giong|loai)\s+", "", sn).strip()

    norms = [(_strip_generic_head(m), m) for m in matched]
    kept: list[str] = []
    for idx_i, (ni, raw_i) in enumerate(norms):
        if not ni:
            continue
        is_subsumed = False
        for idx_j, (nj, _raw_j) in enumerate(norms):
            if idx_i == idx_j or len(nj) <= len(ni):
                continue
            if re.search(rf"(?<!\w){re.escape(ni)}(?!\w)", nj):
                if is_comparative and re.search(r"\d", nj) and not re.search(r"\d", ni):
                    continue
                is_subsumed = True
                break
        if not is_subsumed:
            kept.append(raw_i)
    return kept or matched


def _match_entities_in_text(text: str, candidate_names: Sequence[str]) -> list[str]:
    nfc_text = unicodedata.normalize("NFC", text or "")
    if not nfc_text.strip():
        return []

    ordered = sorted(
        {unicodedata.normalize("NFC", str(name).strip()) for name in candidate_names if str(name or "").strip()},
        key=lambda s: (-len(s), s.casefold()),
    )
    matched: list[str] = []
    seen_norm: set[str] = set()
    used_spans: list[tuple[int, int]] = []

    for name in ordered:
        pat = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        for match in pat.finditer(nfc_text):
            span = (match.start(), match.end())
            if any(not (span[1] <= s or span[0] >= e) for s, e in used_spans):
                continue
            used_spans.append(span)
            key = norm_vi_key(name)
            if key not in seen_norm:
                seen_norm.add(key)
                matched.append(name)
            break

    for code_match in _CODE_ENTITY_RE.finditer(nfc_text):
        span = (code_match.start(), code_match.end())
        if any(not (span[1] <= s or span[0] >= e) for s, e in used_spans):
            continue
        code = code_match.group(0)
        key = norm_vi_key(code)
        if key not in seen_norm:
            seen_norm.add(key)
            used_spans.append(span)
            matched.append(code)

    return _collapse_nested_subject_entities(matched, context_text=nfc_text)


_SUBJECT_ENTITY_TYPES_FOR_POLISH: frozenset[str] = frozenset({
    "giongcay",
    "phannhomgiong",
    "caytrong",
    "variety",
    "crop",
})


def _preserve_banned_warnings(paragraphs: Sequence[str], banned_warnings: Sequence[str]) -> list[str]:
    clean_warnings = list(dict.fromkeys(str(w or "").strip() for w in banned_warnings if str(w or "").strip()))
    out = [str(p).strip() for p in paragraphs if str(p or "").strip()]
    if not clean_warnings:
        return out

    # Detach warnings if glued with a space onto ANY paragraph in out (not only out[-1]).
    detached: list[str] = []
    for para in out:
        cur = para
        trailing_warns: list[str] = []
        changed = True
        while changed and cur:
            changed = False
            for warn in clean_warnings:
                if cur != warn and cur.endswith(f" {warn}"):
                    cur = cur[: -len(warn)].strip()
                    trailing_warns.insert(0, warn)
                    changed = True
                    break
        if cur:
            detached.append(cur)
        detached.extend(trailing_warns)
    out = detached

    for warn in clean_warnings:
        if not any(warn in p for p in out):
            out.append(warn)
    return out


class V711AIOrchestrator:
    """High-level coordinator bridging v7.11 query decomposition, multi-hop KG, sequential filtering, and block polishing."""

    def __init__(
        self,
        backend: Any = None,
        *,
        polisher: ShortSummaryPolisher | None = None,
        decomposer: QueryDecomposer | None = None,
        chunk_processor: SequentialChunkProcessor | None = None,
        multihop_engine: MultiHopPathEngine | None = None,
    ) -> None:
        self.backend = backend
        self.decomposer = decomposer if decomposer is not None else QueryDecomposer(backend)
        self.chunk_processor = chunk_processor if chunk_processor is not None else SequentialChunkProcessor(backend)
        self.polisher = polisher if polisher is not None else ShortSummaryPolisher(backend)
        self.multihop_engine = multihop_engine

    def _decompose_query(
        self,
        query: str,
        linked_names: list[str],
        *,
        use_ai: bool,
        cancel_event: threading.Event | None = None,
    ) -> StructuredQueryPlan:
        try:
            params = inspect.signature(self.decomposer.decompose).parameters
            kwargs: dict[str, Any] = {}
            if "linked_entities" in params:
                kwargs["linked_entities"] = linked_names
            if "use_slm" in params:
                kwargs["use_slm"] = bool(use_ai)
            if "cancel_event" in params and cancel_event is not None:
                kwargs["cancel_event"] = cancel_event
            if "lock_wait_s" in params:
                kwargs["lock_wait_s"] = max(2.0, float(getattr(getattr(self.decomposer, "backend", None), "lock_wait_s", 2.0)))
            if not use_ai and getattr(self.decomposer, "backend", None) is not None and "use_slm" not in params:
                return QueryDecomposer(None).decompose(query, linked_entities=linked_names, use_slm=False)
            return self.decomposer.decompose(query, **kwargs)
        except Exception:  # noqa: BLE001 - fail closed to deterministic decomposer
            return QueryDecomposer(None).decompose(query, linked_entities=linked_names, use_slm=False)

    def analyze_and_plan(
        self,
        query: str,
        entities: Sequence[Mapping[str, Any]] | None = None,
        *,
        use_ai: bool = True,
        graph_index: Any = None,
        cancel_event: threading.Event | None = None,
    ) -> V711OrchestrationResult:
        """Decompose the query and optionally execute multi-hop graph path search."""
        _, _, linked_names = _build_entity_lookups(entities)
        plan = self._decompose_query(query, linked_names, use_ai=use_ai, cancel_event=cancel_event)
        plan_dict = _plan_to_dict(plan)

        telemetry: dict[str, Any] = {
            "schema_hash": schema_hash_v711(),
            "use_ai": bool(use_ai),
            "decomposer_used_slm": bool(plan.used_slm),
            "decomposer_fallback_reason": str(plan.fallback_reason or ""),
            "decomposer_latency_ms": float(plan.latency_ms or 0.0),
            "multihop_triggered": False,
            "multihop_mode": "",
            "multihop_paths_count": 0,
            "multihop_truncated": False,
            "multihop_error": "",
        }

        multihop_paths: list[dict[str, Any]] = []
        multihop_packet: EvidencePacket | None = None

        pre_anchors = _extract_anchor_candidates(entities, plan_dict["shared_entities"])
        should_run_multihop = (graph_index is not None or self.multihop_engine is not None) and (
            plan.query_type == "MULTIHOP_CHAIN" or len(pre_anchors) >= 2
        )

        if should_run_multihop:
            telemetry["multihop_triggered"] = True
            try:
                engine = (
                    self.multihop_engine
                    if self.multihop_engine is not None
                    else MultiHopPathEngine(graph_index, slm_backend=(self.backend if use_ai else None))
                )
                anchors = _resolve_engine_anchors(engine, entities, plan_dict["shared_entities"])
                if len(anchors) > 6:
                    # Prefer exact_match / focus anchors so O(N^2) bridge search never explodes on catalog lists.
                    exact_anchors = _resolve_engine_anchors(
                        engine,
                        [e for e in (entities or ()) if isinstance(e, Mapping) and e.get("exact_match")],
                        plan_dict["shared_entities"],
                    )
                    anchors = (exact_anchors or anchors)[:6]
                if len(anchors) >= 2:
                    mh_mode = "bridge"
                    mh_res = engine.find_bridge_paths(anchors)
                elif len(anchors) == 1:
                    mh_mode = "chain"
                    mh_res = engine.find_chain_paths(anchors[0], query=query)
                else:
                    mh_mode = "chain"
                    mh_res = {"paths": [], "truncated": False}

                raw_paths = list(mh_res.get("paths") or [])
                truncated = bool(mh_res.get("truncated", False))
                multihop_paths = engine.render_multihop_proof_chains(raw_paths)
                multihop_packet = engine.to_evidence_packet(raw_paths, mode=mh_mode, truncated=truncated)
                if not multihop_paths and multihop_packet.paths:
                    multihop_paths = list(multihop_packet.paths)
                telemetry["multihop_mode"] = mh_mode
                telemetry["multihop_paths_count"] = len(multihop_paths)
                telemetry["multihop_truncated"] = truncated
            except Exception as exc:  # noqa: BLE001 - graph/engine failures must fail safely
                telemetry["multihop_error"] = f"{type(exc).__name__}:{exc}"
                multihop_paths = []
                multihop_packet = None

        return V711OrchestrationResult(
            query_plan=plan_dict,
            multihop_paths=multihop_paths,
            multihop_packet=multihop_packet,
            outline=None,
            telemetry=telemetry,
            plan_obj=plan,
        )

    def build_micro_sections(
        self,
        excerpts: Sequence[Mapping[str, Any]] | None,
        safe_facts: Sequence[Mapping[str, Any]] | None,
        *,
        entities: Sequence[Mapping[str, Any]] | None = None,
        multihop_packet: EvidencePacket | None = None,
    ) -> list[MicroSection]:
        """Build `MicroSection` records preserving F-19 document-order metadata and multi-hop pinned evidence."""
        by_key, by_name, candidate_names = _build_entity_lookups(entities)
        sections: list[MicroSection] = []
        used_sids: set[str] = set()

        def _row_text(row: Mapping[str, Any]) -> str:
            text = _first_str(
                row,
                "text",
                "clean_text",
                "full_text",
                "noi_dung",
                "content",
                "excerpt",
                "body",
                "snippet",
                "passage",
                "value_text",
                "value",
            )
            if not text:
                raw_quotes = row.get("quotes")
                if isinstance(raw_quotes, (list, tuple)):
                    text = " ".join(str(q).strip() for q in raw_quotes if str(q or "").strip()).strip()
            return text

        def _infer_entity_mentions(
            row_mentions: tuple[str, ...],
            heading_path: str,
            text: str,
            page_title: str,
        ) -> tuple[str, ...]:
            if row_mentions:
                return row_mentions
            if not candidate_names:
                return ()
            heading_leaf = heading_path.split(">")[-1].strip() if heading_path else ""
            combined = f"{heading_leaf}\n{text}" if heading_leaf else text
            raw_hits = _match_entities_in_text(combined, candidate_names)
            if not raw_hits:
                return ()
            page_title_norm = norm_vi_key(page_title)
            page_title_bare = _strip_page_title_prefix(page_title)
            resolved: list[tuple[str, str]] = []
            seen_canon: set[str] = set()
            for hit in raw_hits:
                ent = by_name.get(norm_vi_key(hit))
                canon_name = _extract_display_name(ent) if ent is not None else hit
                canon_type = _extract_entity_type(ent) if ent is not None else ""
                canon_norm = norm_vi_key(canon_name)
                if not canon_norm or canon_norm in seen_canon:
                    continue
                if (
                    page_title_norm
                    and canon_type not in _SPECIFIC_ENTITY_TYPES
                    and (canon_norm == page_title_norm or canon_norm == page_title_bare)
                ):
                    continue
                seen_canon.add(canon_norm)
                resolved.append((canon_name, canon_type))
            has_specific = any(et in _SPECIFIC_ENTITY_TYPES for _, et in resolved)
            if has_specific:
                filtered = [name for name, et in resolved if et != "CayTrong"]
                if filtered:
                    return tuple(filtered)
            return tuple(name for name, _ in resolved)

        def _row_to_section(row: Mapping[str, Any], *, prefix: str, index: int, is_fact: bool) -> MicroSection | None:
            entity_key, entity_name, entity_type = _resolve_entity_meta(row, by_key, by_name)
            text = _compose_fact_text(row, entity_name, by_key) if is_fact else _row_text(row)
            if not text:
                return None

            unit_id = _first_str(row, "unit_id", "source_id", "doan_id", "chunk_id", "id")
            parsed_page_id, parsed_order_idx = _parse_unit_id(unit_id)
            raw_page_id = _safe_int(row.get("page_id", row.get("pageId")), default=-1)
            raw_order_idx = _safe_int(
                row.get("order_index", row.get("orderIndex", row.get("unit_index", row.get("order")))),
                default=-1,
            )
            page_id = raw_page_id if raw_page_id >= 0 else parsed_page_id
            order_index = raw_order_idx if raw_order_idx >= 0 else parsed_order_idx

            heading_path = _extract_heading_path(row)
            page_title = _first_str(row, "page_title", "pageTitle", "trang_nguon", "title", "doc_title")
            raw_mentions = _extract_entity_mentions(row)
            entity_mentions = (
                raw_mentions
                if is_fact
                else _infer_entity_mentions(raw_mentions, heading_path, text, page_title)
            )
            if not is_fact and not entity_name and entity_mentions:
                pick_name = ""
                if len(entity_mentions) == 1:
                    pick_name = entity_mentions[0]
                else:
                    typed_mentions = [
                        (mn, _extract_entity_type(by_name.get(norm_vi_key(mn), {}) or {}))
                        for mn in entity_mentions
                    ]
                    plant_specific = [
                        mn for mn, et in typed_mentions if et in {"GiongCay", "PhanNhomGiong", "SanPhamVatTu"}
                    ]
                    plant_generic = [mn for mn, et in typed_mentions if et == "CayTrong"]
                    if len(plant_specific) == 1:
                        pick_name = plant_specific[0]
                    elif not plant_specific and len(plant_generic) == 1:
                        pick_name = plant_generic[0]
                if pick_name:
                    ent_meta = by_name.get(norm_vi_key(pick_name))
                    if ent_meta is not None:
                        entity_name = _extract_display_name(ent_meta) or pick_name
                        if not entity_key:
                            entity_key = _first_str(ent_meta, "key", "entity_key", "id", "node_id", "local_id")
                        if not entity_type:
                            entity_type = _extract_entity_type(ent_meta)
                    else:
                        entity_name = pick_name

            aspect = _first_str(row, "aspect", "predicate", "relation", "trait", "trait_key", "slot", default="general")
            depends_on = _first_str(row, "depends_on")
            is_safety = bool(row.get("is_safety", False)) or _is_legal_warning_text(text)
            pinned = bool(row.get("pinned", False)) or (is_safety and not depends_on) or (
                is_protected_caveat_paragraph(text) and not depends_on
            )
            preferred_sid = _first_str(row, "sid")
            sid = _unique_sid(preferred_sid, prefix, index, used_sids)

            return MicroSection(
                sid=sid,
                text=text,
                entity_key=entity_key,
                entity_name=entity_name,
                entity_type=entity_type,
                aspect=aspect,
                pinned=pinned,
                is_safety=is_safety,
                depends_on=depends_on,
                score=_safe_float(row.get("score"), default=0.0),
                source_id=unit_id,
                hop_order=_safe_int(row.get("hop_order"), default=0),
                ask_idx=_safe_int(row.get("ask_idx"), default=-1),
                polarity=_first_str(row, "polarity"),
                ask_id=_first_str(row, "ask_id"),
                page_id=page_id,
                order_index=order_index,
                heading_path=heading_path,
                page_title=page_title,
                entity_mentions=entity_mentions,
                carried_over_entity=bool(row.get("carried_over_entity", False)),
            )

        for idx, row in enumerate(excerpts or (), start=1):
            if not isinstance(row, Mapping):
                continue
            sec = _row_to_section(row, prefix="EX", index=idx, is_fact=False)
            if sec is not None:
                sections.append(sec)

        for idx, row in enumerate(safe_facts or (), start=1):
            if not isinstance(row, Mapping):
                continue
            sec = _row_to_section(row, prefix="SF", index=idx, is_fact=True)
            if sec is not None:
                sections.append(sec)

        if multihop_packet is not None:
            for idx, mh_sec in enumerate(multihop_packet.sections or (), start=1):
                if not isinstance(mh_sec, Mapping):
                    continue
                parts: list[str] = []
                direct_text = _first_str(mh_sec, "text", "text_vi")
                if direct_text:
                    parts.append(direct_text)
                claims = mh_sec.get("claims")
                if isinstance(claims, Sequence) and not isinstance(claims, (str, bytes)):
                    claim_texts = [
                        _first_str(c, "text_vi", "text") if isinstance(c, Mapping) else str(c or "").strip()
                        for c in claims
                    ]
                    claim_line = ". ".join(ct.rstrip(".") for ct in claim_texts if ct)
                    if claim_line and claim_line not in direct_text:
                        parts.append(f"{claim_line}.")
                host_crops = mh_sec.get("host_crops")
                if isinstance(host_crops, Sequence) and not isinstance(host_crops, (str, bytes)):
                    crops = [str(c).strip() for c in host_crops if str(c or "").strip()]
                    if crops:
                        parts.append(f"Cây trồng vật chủ liên quan: {', '.join(crops)}.")
                note_vi = _first_str(mh_sec, "epistemic_note_vi")
                if note_vi and note_vi not in " ".join(parts):
                    parts.append(note_vi)

                sec_text = " ".join(parts).strip()
                if not sec_text:
                    continue
                start_node = _first_str(mh_sec, "startNode", "entity_name", "entity")
                ent_key = ""
                ent_type = ""
                if start_node:
                    ent_key, start_node, ent_type = _resolve_entity_meta(
                        {"entity_key": start_node, "entity_name": start_node},
                        by_key,
                        by_name,
                    )
                sid = _unique_sid(_first_str(mh_sec, "section_id", "sid"), "MH", idx, used_sids)
                sections.append(
                    MicroSection(
                        sid=sid,
                        text=sec_text,
                        entity_key=ent_key,
                        entity_name=start_node,
                        entity_type=ent_type,
                        aspect="multihop",
                        pinned=True,
                        is_safety=False,
                        hop_order=idx,
                    )
                )

            existing_texts = {norm_vi_key(s.text) for s in sections}
            for idx, note in enumerate(multihop_packet.epistemic_notes or (), start=1):
                note_text = str(note or "").strip()
                if not note_text or norm_vi_key(note_text) in existing_texts:
                    continue
                existing_texts.add(norm_vi_key(note_text))
                sid = _unique_sid("", "MH_NOTE_", idx, used_sids)
                sections.append(
                    MicroSection(
                        sid=sid,
                        text=note_text,
                        aspect="epistemic",
                        pinned=True,
                        is_safety=False,
                    )
                )

            for idx, flag in enumerate(multihop_packet.safety_flags or (), start=1):
                flag_text = str(flag or "").strip()
                if not flag_text:
                    continue
                rendered_flag = (
                    flag_text
                    if _is_legal_warning_text(flag_text)
                    else f"[Cảnh báo pháp lý / an toàn BVTV] {flag_text}"
                )
                if norm_vi_key(rendered_flag) in existing_texts:
                    continue
                existing_texts.add(norm_vi_key(rendered_flag))
                sid = _unique_sid("", "MH_SAFE_", idx, used_sids)
                sections.append(
                    MicroSection(
                        sid=sid,
                        text=rendered_flag,
                        aspect="safety",
                        pinned=True,
                        is_safety=True,
                    )
                )

        return sections

    def apply_stage0_anaphora_carry_over(
        self,
        query: str,
        rows: Sequence[Mapping[str, Any]] | None,
        *,
        entities: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Run Stage 0 (F-19) document-order entity carry-over without mutating verbatim quotes."""
        if not rows:
            return []
        copied_rows: list[dict[str, Any]] = [dict(r) for r in rows if isinstance(r, Mapping)]
        if not copied_rows:
            return []

        def _row_body(row: Mapping[str, Any]) -> str:
            text = _first_str(
                row,
                "text",
                "clean_text",
                "full_text",
                "noi_dung",
                "content",
                "excerpt",
                "body",
                "snippet",
                "passage",
                "value_text",
                "value",
            )
            if not text:
                raw_quotes = row.get("quotes")
                if isinstance(raw_quotes, (list, tuple)):
                    text = " ".join(str(q).strip() for q in raw_quotes if str(q or "").strip()).strip()
            return text

        if not any(_ANAPHORA_PRONOUN_RE.search(_row_body(r)) for r in copied_rows):
            return copied_rows

        entity_types_by_key = {
            str(entity.get("entity_key") or "").strip(): str(entity.get("label") or entity.get("entity_type") or "").strip()
            for entity in (entities or [])
            if isinstance(entity, Mapping) and str(entity.get("entity_key") or "").strip()
        }

        def _entity_type_for_key(entity_key: str) -> str:
            key = str(entity_key or "").strip()
            if key in entity_types_by_key:
                return entity_types_by_key[key]
            prefix_types = {
                "giongcay:": "GiongCay",
                "caytrong:": "CayTrong",
                "phannhomgiong:": "PhanNhomGiong",
            }
            return next((label for prefix, label in prefix_types.items() if key.lower().startswith(prefix)), "")

        tagged_rows: list[dict[str, Any]] = []
        sid_to_row_idx: dict[str, int] = {}
        for idx, row in enumerate(copied_rows):
            sid = f"__F19_{idx}"
            tagged = dict(row)
            tagged["sid"] = sid
            tagged_rows.append(tagged)
            sid_to_row_idx[sid] = idx

        sections = self.build_micro_sections(tagged_rows, None, entities=entities)
        if not sections:
            return copied_rows
        resolved_sections = self.chunk_processor._resolve_anaphora_carry_over(sections, query)
        resolved_by_row = {
            sid_to_row_idx[sec.sid]: sec
            for sec in resolved_sections
            if sec.sid in sid_to_row_idx
        }
        for sec in resolved_sections:
            row_idx = sid_to_row_idx.get(sec.sid)
            if row_idx is None:
                continue
            cur_row_page = _first_str(copied_rows[row_idx], "page_id", "source_page_id")
            carry_name = sec.entity_name
            carry_key = sec.entity_key
            carry_type = sec.entity_type
            prior_sec = None
            if not carry_name and row_idx > 0:
                prev_row_page = _first_str(copied_rows[row_idx - 1], "page_id", "source_page_id")
                if cur_row_page and prev_row_page and cur_row_page != prev_row_page:
                    continue
                prior_sec = resolved_by_row.get(row_idx - 1)
                if prior_sec is None and row_idx - 1 < len(sections):
                    prior_sec = sections[row_idx - 1]
                raw_current = _row_body(copied_rows[row_idx])
                prior_type = (
                    _first_str(copied_rows[row_idx - 1], "entity_type", "sub_label", "label")
                    or _entity_type_for_key(_first_str(copied_rows[row_idx - 1], "entity_key", "subject_key", "variety_key", "crop_key"))
                )
                prior_type = prior_type or (prior_sec.entity_type if prior_sec else "") or (
                    _entity_type_for_key(prior_sec.entity_key) if prior_sec else ""
                )
                pronoun = _fold_ascii((_ANAPHORA_PRONOUN_RE.search(raw_current).group(0)) if _ANAPHORA_PRONOUN_RE.search(raw_current) else "")
                if prior_sec and prior_sec.entity_name and pronoun.startswith(("giong nay", "cay nay", "cay trong nay")) and prior_type in {"GiongCay", "CayTrong", "PhanNhomGiong"}:
                    carry_name, carry_key, carry_type = prior_sec.entity_name, prior_sec.entity_key, prior_type
            if not carry_name:
                continue
            if sec.carried_over_entity and row_idx > 0:
                prev_row_page = _first_str(copied_rows[row_idx - 1], "page_id", "source_page_id")
                if cur_row_page and prev_row_page and cur_row_page != prev_row_page:
                    continue
            raw_body = _row_body(copied_rows[row_idx])
            pronoun_match = _ANAPHORA_PRONOUN_RE.search(raw_body)
            if pronoun_match:
                pronoun = _fold_ascii(pronoun_match.group(0))
                is_typed_plant_pronoun = pronoun.startswith(("giong nay", "cay nay", "cay trong nay"))
                preceding_type = ""
                for prior_row in reversed(copied_rows[:row_idx]):
                    p_page = _first_str(prior_row, "page_id", "source_page_id")
                    if cur_row_page and p_page and cur_row_page != p_page:
                        break
                    preceding_type = _first_str(prior_row, "entity_type", "sub_label", "label")
                    if not preceding_type:
                        preceding_type = _entity_type_for_key(
                            _first_str(prior_row, "entity_key", "subject_key", "variety_key", "crop_key")
                        )
                    if preceding_type:
                        break
                inferred_type = preceding_type or carry_type or _entity_type_for_key(carry_key)
                if is_typed_plant_pronoun and inferred_type not in {
                    "GiongCay", "CayTrong", "PhanNhomGiong"
                }:
                    continue
            out_row = copied_rows[row_idx]
            raw_body = _row_body(out_row)
            inferred_from_heading = (
                not sec.carried_over_entity
                and not _first_str(out_row, "entity_key", "subject_key", "variety_key", "crop_key", "entity_name", "subject_name")
                and bool(raw_body)
                and bool(_ANAPHORA_PRONOUN_RE.search(raw_body))
            )
            if not sec.carried_over_entity and not inferred_from_heading:
                continue
            out_row["carried_over_entity"] = True
            out_row["entity_name"] = carry_name
            if carry_key:
                out_row["entity_key"] = carry_key
            if raw_body and _ANAPHORA_PRONOUN_RE.search(raw_body) and "resolved_clean_text" not in out_row:
                out_row["resolved_clean_text"] = _ANAPHORA_PRONOUN_RE.sub(
                    lambda _m, _cn=carry_name: _cn, raw_body, count=1
                )
        for row_idx in range(1, len(copied_rows)):
            out_row = copied_rows[row_idx]
            cur_row_page = _first_str(out_row, "page_id", "source_page_id")
            prev_row_page = _first_str(copied_rows[row_idx - 1], "page_id", "source_page_id")
            if cur_row_page and prev_row_page and cur_row_page != prev_row_page:
                continue
            raw_body = _row_body(out_row)
            match = _ANAPHORA_PRONOUN_RE.search(raw_body)
            if not match or _first_str(out_row, "entity_key", "subject_key", "variety_key", "crop_key", "entity_name", "subject_name"):
                continue
            pronoun = _fold_ascii(match.group(0))
            if not pronoun.startswith(("giong nay", "cay nay", "cay trong nay")):
                continue
            prior_sec = resolved_by_row.get(row_idx - 1)
            if not prior_sec or not prior_sec.entity_name:
                continue
            prior_type = prior_sec.entity_type or _entity_type_for_key(prior_sec.entity_key)
            if prior_type not in {"GiongCay", "CayTrong", "PhanNhomGiong"}:
                continue
            out_row["carried_over_entity"] = True
            out_row["entity_name"] = prior_sec.entity_name
            if prior_sec.entity_key:
                out_row["entity_key"] = prior_sec.entity_key
            out_row["resolved_clean_text"] = _ANAPHORA_PRONOUN_RE.sub(
                lambda _m, _cn=prior_sec.entity_name: _cn, raw_body, count=1
            )
        return copied_rows

    def process_sections_sequentially(
        self,
        query: str,
        plan: StructuredQueryPlan | None,
        sections: Sequence[MicroSection],
        *,
        use_ai: bool = True,
        focus_entity_keys: set[str] | None = None,
        deadline_s: float | None = None,
        stitch_discourse: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> ChunkProcessResult:
        """Run sequential ID-only filtering and discourse stitching over `MicroSection`s."""
        sec_list = list(sections or ())
        try:
            proc_params = inspect.signature(self.chunk_processor.process).parameters
            kwargs: dict[str, Any] = {
                "plan": plan,
                "focus_entity_keys": focus_entity_keys,
                "use_slm": bool(use_ai),
                "deadline_s": deadline_s,
            }
            if "stitch_discourse" in proc_params:
                kwargs["stitch_discourse"] = bool(stitch_discourse)
            if "cancel_event" in proc_params and cancel_event is not None:
                kwargs["cancel_event"] = cancel_event
            return self.chunk_processor.process(query, sec_list, **kwargs)
        except Exception as exc:  # noqa: BLE001 - fail closed preserving sections
            return ChunkProcessResult(
                kept_sections=sec_list,
                paragraphs=[s.text for s in sec_list if s.text],
                fallback_reason=f"chunk_processor_error:{type(exc).__name__}",
            )

    def _check_polisher_backend(self) -> tuple[bool, str]:
        if hasattr(self.polisher, "backend"):
            pol_backend = getattr(self.polisher, "backend", None)
        else:
            pol_backend = self.backend

        if pol_backend is None:
            if not hasattr(self.polisher, "backend") and callable(getattr(self.polisher, "polish_blocks", None)):
                return True, ""
            return False, "no_backend"

        try:
            is_avail_fn = getattr(pol_backend, "is_available", None)
            if callable(is_avail_fn) and not is_avail_fn():
                status_fn = getattr(pol_backend, "status", None)
                if callable(status_fn):
                    st = status_fn() or {}
                    return False, str(st.get("fallback_reason") or "unavailable")
                return False, "unavailable"
        except Exception as exc:  # noqa: BLE001 - backend probe must never crash
            return False, f"backend_status_error:{type(exc).__name__}"
        return True, ""

    def polish_final_summary(
        self,
        query: str,
        paragraphs: Sequence[str],
        *,
        use_ai: bool = True,
        banned_warnings: Sequence[str] | None = None,
        banned_materials: Sequence[str] | None = None,
        skip_polish: bool = False,
        required_entities: Sequence[str] | None = None,
        entities: Sequence[Mapping[str, Any]] | None = None,
        deadline_s: float = 12.0,
        max_editable_blocks: int | None = None,
        on_blocks_init: Callable[[list[dict[str, Any]]], None] | None = None,
        on_block_start: Callable[[int, str], None] | None = None,
        on_block_done: Callable[[int, str, str, bool], None] | None = None,
        cancel_event: threading.Event | None = None,
        lock_wait_cap_s: float = 5.0,
    ) -> tuple[list[str], dict[str, Any]]:
        """Polish eligible single-entity paragraphs while locking caveats, legal warnings, and F-08 multi-number blocks."""
        raw_paragraphs = [str(p).strip() for p in (paragraphs or ()) if str(p or "").strip()]
        clean_warnings = list(dict.fromkeys(str(w or "").strip() for w in (banned_warnings or ()) if str(w or "").strip()))
        known_ent_types: dict[str, str] = {}
        for e in entities or ():
            if not isinstance(e, Mapping):
                continue
            et_n = norm_vi_key(_extract_entity_type(e)).replace(" ", "")
            if not et_n:
                continue
            for nm_e in (_extract_display_name(e), *(e.get("cach_goi") or ()), *(e.get("aliases") or ())):
                nk = norm_vi_key(str(nm_e or ""))
                if nk:
                    known_ent_types.setdefault(nk, et_n)
        subject_entities = [
            e for e in (entities or ())
            if isinstance(e, Mapping)
            and (
                not _extract_entity_type(e)
                or norm_vi_key(_extract_entity_type(e)).replace(" ", "") in _SUBJECT_ENTITY_TYPES_FOR_POLISH
            )
        ]
        _, _, entity_names_from_meta = _build_entity_lookups(subject_entities)
        filtered_req_entities = [
            str(e).strip()
            for e in (required_entities or ())
            if str(e or "").strip()
            and (
                known_ent_types.get(norm_vi_key(str(e)), "") == ""
                or known_ent_types.get(norm_vi_key(str(e)), "") in _SUBJECT_ENTITY_TYPES_FOR_POLISH
            )
        ]
        candidate_entities = list(
            dict.fromkeys([*filtered_req_entities, *entity_names_from_meta])
        )

        # F-12: Pre-detach trailing caveat / legal-warning sentences glued onto prose paragraphs
        detached_raw: list[str] = []
        _inline_caveat_split_re = re.compile(
            r"(?<=[.!?])\s+(?=(?:Lưu\s+ý(?:\s+dữ\s+liệu|\s+phạm\s+vi|\s+đánh\s+đổi|\s+suy\s+luận)?\s*:|\[Cảnh\s+báo\s+pháp\s+lý))",
            re.IGNORECASE,
        )
        for _rp in raw_paragraphs:
            _parts_rp = [x.strip() for x in _inline_caveat_split_re.split(_rp) if x and x.strip()]
            detached_raw.extend(_parts_rp if _parts_rp else [_rp])
        raw_paragraphs = detached_raw

        blocks: list[dict[str, Any]] = []
        editable_seen = 0
        for idx, text in enumerate(raw_paragraphs, start=1):
            matched_entities = _match_entities_in_text(text, candidate_entities)
            numbers = _NUMBER_RE.findall(text)
            is_caveat = is_protected_caveat_paragraph(text)
            is_legal = _is_legal_warning_text(text)
            is_safety = is_legal or any(w in text for w in clean_warnings)
            is_multi_entity_multi_num = len(matched_entities) >= 2 and len(numbers) >= 2
            is_epistemic = is_caveat or is_multi_entity_multi_num
            locked_verbatim = is_caveat or is_legal or is_safety or is_multi_entity_multi_num
            if not locked_verbatim:
                editable_seen += 1
                if max_editable_blocks is not None and editable_seen > max_editable_blocks:
                    locked_verbatim = True
            aspect = "safety" if is_safety else ("epistemic" if is_epistemic else "general")
            blocks.append(
                {
                    "block_id": f"B{idx}",
                    "entity": matched_entities[0] if matched_entities else "",
                    "entities": matched_entities,
                    "entity_count": len(matched_entities),
                    "aspect": aspect,
                    "text": text,
                    "locked_verbatim": locked_verbatim,
                    "is_safety": is_safety,
                    "is_epistemic": is_epistemic,
                }
            )

        def _early_return(reason: str) -> tuple[list[str], dict[str, Any]]:
            return _preserve_banned_warnings(raw_paragraphs, clean_warnings), {
                "slm_used": False,
                "slm_accepted": False,
                "slm_accepted_changed": False,
                "slm_blocks_polished": 0,
                "slm_blocks_total": len(blocks),
                "slm_reject_reasons": [],
                "slm_fallback_reason": reason,
                "schema_hash": schema_hash_v711(),
            }

        if skip_polish:
            return _early_return("skip_polish")
        if not use_ai:
            return _early_return("use_ai_disabled")
        if not blocks:
            return _early_return("empty_paragraphs")
        if all(bool(b["locked_verbatim"]) for b in blocks):
            return _early_return("all_blocks_locked")
        editable_count = sum(1 for b in blocks if not b["locked_verbatim"])
        eff_deadline_s = min(300.0, max(24.0, float(deadline_s), editable_count * 10.0))

        has_polish_blocks = callable(getattr(self.polisher, "polish_blocks", None))
        has_legacy_polish = callable(getattr(self.polisher, "polish", None))

        if has_polish_blocks:
            backend_ok, backend_reason = self._check_polisher_backend()
            if not backend_ok:
                return _early_return(backend_reason)

            if callable(on_blocks_init):
                init_blocks = [
                    {
                        "index": i,
                        "block_id": b["block_id"],
                        "status": "locked" if b["locked_verbatim"] else "pending",
                        "text": b["text"] if b["locked_verbatim"] else "",
                        "locked": bool(b["locked_verbatim"]),
                        "polished": False,
                    }
                    for i, b in enumerate(blocks)
                ]
                with suppress(Exception):
                    on_blocks_init(init_blocks)

            missing_warnings = [w for w in clean_warnings if not any(w in p for p in raw_paragraphs)]
            try:
                pb_params = inspect.signature(self.polisher.polish_blocks).parameters
                _pb_kwargs: dict[str, Any] = {
                    "banned_warnings": missing_warnings,
                    "banned_materials": list(banned_materials or ()),
                    "deadline_s": eff_deadline_s,
                }
                if "max_sub_block_chars" in pb_params:
                    _pb_kwargs["max_sub_block_chars"] = 650
                if "on_block_start" in pb_params and on_block_start is not None:
                    _pb_kwargs["on_block_start"] = on_block_start
                if "on_block_done" in pb_params and on_block_done is not None:
                    _pb_kwargs["on_block_done"] = on_block_done
                if "cancel_event" in pb_params and cancel_event is not None:
                    _pb_kwargs["cancel_event"] = cancel_event
                if "lock_wait_cap_s" in pb_params:
                    _pb_kwargs["lock_wait_cap_s"] = lock_wait_cap_s
                res = self.polisher.polish_blocks(query, blocks, **_pb_kwargs)
            except Exception as exc:  # noqa: BLE001 - polishing must never break answer delivery
                return _early_return(f"polisher_error:{type(exc).__name__}")

            if bool(res.accepted) or int(res.blocks_polished or 0) > 0:
                lines = [ln.strip() for ln in str(res.text or "").splitlines() if ln.strip()]
                if not lines:
                    lines = list(raw_paragraphs)
                final_paragraphs = _preserve_banned_warnings(lines, clean_warnings)
            else:
                final_paragraphs = _preserve_banned_warnings(raw_paragraphs, clean_warnings)

            return final_paragraphs, {
                "slm_used": bool(res.used_slm),
                "slm_accepted": bool(res.accepted),
                "slm_accepted_changed": bool(res.accepted_changed),
                "slm_blocks_polished": int(res.blocks_polished or 0),
                "slm_blocks_total": int(res.blocks_total or len(blocks)),
                "slm_reject_reasons": list(res.reject_reasons or []),
                "slm_fallback_reason": str(res.fallback_reason or ""),
                "latency_ms": float(res.latency_ms or 0.0),
                "schema_hash": schema_hash_v711(),
            }

        if has_legacy_polish:
            editable_indices = [i for i, b in enumerate(blocks) if not b["locked_verbatim"]]
            editable = [blocks[i]["text"] for i in editable_indices]
            missing_warnings = [w for w in clean_warnings if not any(w in p for p in raw_paragraphs)]
            try:
                params = inspect.signature(self.polisher.polish).parameters
                kwargs: dict[str, Any] = {}
                if "banned_warnings" in params:
                    kwargs["banned_warnings"] = missing_warnings
                if "banned_materials" in params:
                    kwargs["banned_materials"] = list(banned_materials or ())
                if "required_entities" in params:
                    kwargs["required_entities"] = list(required_entities or ()) or candidate_entities
                res = self.polisher.polish(query, editable, **kwargs)
            except Exception as exc:  # noqa: BLE001 - legacy mock fallback safety
                return _early_return(f"legacy_polisher_error:{type(exc).__name__}")

            if not isinstance(res, RewriteResult) and not hasattr(res, "text"):
                return _early_return("invalid_legacy_polish_result")

            if bool(getattr(res, "accepted", False)) and str(getattr(res, "text", "") or "").strip():
                polished_body = str(res.text).strip()
                combined = []
                replaced = False
                editable_set = set(editable_indices)
                for idx_b, b in enumerate(blocks):
                    if idx_b in editable_set:
                        if not replaced:
                            combined.append(polished_body)
                            replaced = True
                    else:
                        combined.append(b["text"])
            else:
                combined = list(raw_paragraphs)

            final_paragraphs = _preserve_banned_warnings(combined, clean_warnings)
            blocks_polished = int(getattr(res, "blocks_polished", 0) or (len(editable) if getattr(res, "accepted", False) else 0))
            reject_reasons = list(getattr(res, "reject_reasons", None) or getattr(res, "verify_reasons", None) or [])
            return final_paragraphs, {
                "slm_used": bool(getattr(res, "used_slm", False)),
                "slm_accepted": bool(getattr(res, "accepted", False)),
                "slm_accepted_changed": bool(getattr(res, "accepted_changed", False)),
                "slm_blocks_polished": blocks_polished,
                "slm_blocks_total": len(blocks),
                "slm_reject_reasons": reject_reasons,
                "slm_fallback_reason": str(getattr(res, "fallback_reason", "") or ""),
                "latency_ms": float(getattr(res, "latency_ms", 0.0) or 0.0),
                "legacy_polish_fallback": True,
                "schema_hash": schema_hash_v711(),
            }

        return _early_return("no_polisher_method")
