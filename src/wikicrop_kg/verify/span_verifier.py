"""Stage 4 (Gate 1): Kiểm chứng mọi dữ kiện production phải có >= 1 CHUNG_MINH_BOI trỏ về DoanVanBan.clean_text."""

from __future__ import annotations

from wikicrop_kg.core.json_utils import content_hash
from wikicrop_kg.extract.schemas import BlockExtractionResult, EvidenceRef
from wikicrop_kg.extract.validation import _strip_invisibles, locate_quote_in_clean_text


def verify_and_resolve_spans(
    result: BlockExtractionResult,
    units_by_id: dict[str, str],
) -> tuple[list[dict], list[dict]]:
    """
    Trả về (resolved_provenance_records, gate1_failures).
    Chỉ những dữ kiện có 100% EvidenceRef xác thực trên clean_text mới được phép lên production.
    """
    resolved: list[dict] = []
    failures: list[dict] = []

    def _check_ev_list(item_kind: str, item_id: str, evs: list[EvidenceRef]) -> bool:
        if not evs:
            failures.append({"item_kind": item_kind, "item_id": item_id, "reason": "EMPTY_EVIDENCE"})
            return False
        item_resolved: list[dict] = []
        for ev in evs:
            clean = units_by_id.get(ev.chunk_id)
            if clean is None:
                failures.append({"item_kind": item_kind, "item_id": item_id, "reason": f"UNKNOWN_UNIT:{ev.chunk_id}"})
                return False
            loc = locate_quote_in_clean_text(clean, ev.quote, ev.occurrence_index)
            if loc is None:
                failures.append({
                    "item_kind": item_kind,
                    "item_id": item_id,
                    "reason": f"SPAN_MISMATCH:{ev.chunk_id}",
                    "quote": ev.quote,
                })
                return False
            src = _strip_invisibles(clean)
            matched_quote = src[loc[0] : loc[1]]
            item_resolved.append({
                "item_kind": item_kind,
                "item_id": item_id,
                "unit_id": ev.chunk_id,
                "quote": matched_quote,
                "char_start": loc[0],
                "char_end": loc[1],
                "span_hash": content_hash(matched_quote),
            })
        resolved.extend(item_resolved)
        return True

    for e in result.entities:
        _check_ev_list("entity", e.local_id, e.evidence)
    for o in result.trait_observations:
        _check_ev_list("QuanSatTinhTrang", o.local_id, o.evidence)
    for p in result.pesticide_guidances:
        _check_ev_list("HuongDanDacTri", p.local_id, p.evidence)
    for s in result.cultivation_steps:
        _check_ev_list("BuocCanhTac", s.local_id, s.evidence)
    for r in result.direct_relations:
        _check_ev_list("DirectRelation", r.local_id, r.evidence)

    return resolved, failures
