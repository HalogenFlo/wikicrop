"""Đồng bộ idempotent metadata pháp lý BVTV (Thông tư 75/2025/TT-BNNMT) lên các nút :HoatChatDuongChat và :SanPhamVatTu trong Neo4j."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from wikicrop_kg.config import settings
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    get_banned_bvtv_metadata,
    load_bvtv_registry,
)


def main() -> int:
    reg = load_bvtv_registry()
    if not reg:
        print("ERROR: data/ontology/bvtv_regulatory_registry.json is empty or missing.")
        return 1

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        driver.verify_connectivity()
        with driver.session(database=settings.neo4j_database) as sess:
            rows = sess.run(
                """
                MATCH (n)
                WHERE n:HoatChatDuongChat OR n:SanPhamVatTu
                RETURN elementId(n) AS eid,
                       labels(n) AS labels,
                       coalesce(n.concept_key, n.key, '') AS key,
                       coalesce(n.ten, '') AS ten,
                       coalesce(n.aliases, []) AS aliases,
                       coalesce(n.cach_goi, []) AS cach_goi,
                       n.regulatory_status AS regulatory_status,
                       n.banned_canonical_name AS banned_canonical_name,
                       (n.regulatory_status IS NOT NULL
                        OR n.bvtv_legal_tier IS NOT NULL
                        OR n.legal_tier IS NOT NULL
                        OR n.annex_ref IS NOT NULL
                        OR n.phase_out_deadline IS NOT NULL
                        OR n.phase_out_production_deadline IS NOT NULL
                        OR n.regulatory_circular IS NOT NULL
                        OR n.regulatory_effective_date IS NOT NULL
                        OR n.banned_canonical_name IS NOT NULL
                        OR n.banned_display_labels IS NOT NULL) AS has_bvtv_flags
                """
            ).data()
            updates: list[dict[str, Any]] = []
            clear_eids: list[Any] = []
            by_active: dict[str, int] = {}
            for r in rows:
                ten = str(r.get("ten") or "").strip()
                key = str(r.get("key") or "").strip()
                probe_key = key.split(":", 1)[1].replace("_", " ") if ":" in key else key
                aliases = [str(x).strip() for x in (r.get("aliases") or []) if str(x).strip()]
                cach_goi = [str(x).strip() for x in (r.get("cach_goi") or []) if str(x).strip()]
                candidates = list(dict.fromkeys(c for c in [ten, probe_key, *aliases, *cach_goi] if c))
                matches = detect_banned_bvtv_materials(candidates)
                meta = None
                if matches:
                    for cand in [*candidates, *matches]:
                        meta = get_banned_bvtv_metadata(cand)
                        if meta is not None:
                            break
                if not matches or meta is None:
                    has_stale = bool(
                        r.get("has_bvtv_flags")
                        or r.get("regulatory_status") is not None
                        or r.get("banned_canonical_name") is not None
                        or r.get("bvtv_legal_tier") is not None
                        or r.get("legal_tier") is not None
                        or r.get("regulatory_circular") is not None
                    )
                    if has_stale:
                        clear_eids.append(r["eid"])
                    continue
                active = meta["active_ingredient"]
                by_active[active] = by_active.get(active, 0) + 1
                updates.append({
                    "eid": r["eid"],
                    "regulatory_status": meta["status"],
                    "bvtv_legal_tier": meta.get("legal_tier", ""),
                    "legal_tier": meta.get("legal_tier", ""),
                    "annex_ref": meta.get("annex_ref", ""),
                    "phase_out_deadline": meta.get("phase_out_deadline", ""),
                    "phase_out_production_deadline": meta.get("phase_out_production_deadline", ""),
                    "regulatory_circular": meta["circular_id"],
                    "regulatory_effective_date": meta["effective_date"],
                    "banned_canonical_name": active,
                    "banned_display_labels": matches,
                })

            if updates:
                sess.run(
                    """
                    UNWIND $rows AS row
                    MATCH (n)
                    WHERE elementId(n) = row.eid
                    SET n.regulatory_status = row.regulatory_status,
                        n.bvtv_legal_tier = row.bvtv_legal_tier,
                        n.legal_tier = row.legal_tier,
                        n.annex_ref = row.annex_ref,
                        n.phase_out_deadline = row.phase_out_deadline,
                        n.phase_out_production_deadline = row.phase_out_production_deadline,
                        n.regulatory_circular = row.regulatory_circular,
                        n.regulatory_effective_date = row.regulatory_effective_date,
                        n.banned_canonical_name = row.banned_canonical_name,
                        n.banned_display_labels = row.banned_display_labels
                    """,
                    rows=updates,
                ).consume()

            if clear_eids:
                sess.run(
                    """
                    UNWIND $eids AS eid
                    MATCH (n)
                    WHERE elementId(n) = eid
                    REMOVE n.regulatory_status,
                           n.bvtv_legal_tier,
                           n.legal_tier,
                           n.annex_ref,
                           n.phase_out_deadline,
                           n.phase_out_production_deadline,
                           n.regulatory_circular,
                           n.regulatory_effective_date,
                           n.banned_canonical_name,
                           n.banned_display_labels
                    """,
                    eids=clear_eids,
                ).consume()

            print(
                f"Scanned {len(rows)} :HoatChatDuongChat/:SanPhamVatTu nodes; "
                f"synced BVTV regulatory metadata to {len(updates)} banned/withdrawn nodes, "
                f"cleared stale metadata from {len(clear_eids)} nodes "
                f"(circular={reg.get('default_circular')})."
            )
            for k, cnt in sorted(by_active.items(), key=lambda x: (-x[1], x[0])):
                print(f"  - {k}: {cnt}")
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
