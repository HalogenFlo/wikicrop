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
                       coalesce(n.ten, '') AS ten
                """
            ).data()
            updates: list[dict[str, Any]] = []
            by_active: dict[str, int] = {}
            for r in rows:
                ten = str(r.get("ten") or "").strip()
                key = str(r.get("key") or "").strip()
                probe_key = key.split(":", 1)[1].replace("_", " ") if ":" in key else key
                matches = detect_banned_bvtv_materials([ten, probe_key])
                if not matches:
                    continue
                meta = get_banned_bvtv_metadata(ten) or get_banned_bvtv_metadata(probe_key)
                if meta is None:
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

            print(
                f"Scanned {len(rows)} :HoatChatDuongChat/:SanPhamVatTu nodes; "
                f"synced BVTV regulatory metadata to {len(updates)} banned/withdrawn nodes "
                f"(circular={reg.get('default_circular')})."
            )
            for k, cnt in sorted(by_active.items(), key=lambda x: (-x[1], x[0])):
                print(f"  - {k}: {cnt}")
        return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
