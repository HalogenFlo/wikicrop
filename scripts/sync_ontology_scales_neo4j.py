"""Đồng bộ idempotent metadata thang đo ontology (Crop Ontology / QUDT OrdinalScale) lên các nút :TinhTrang trong Neo4j."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from wikicrop_kg.config import settings
from wikicrop_kg.web.scale_explainer import load_agronomic_scales, match_scale_for_trait


def _compact_scale_json(scale_meta: dict[str, Any]) -> str:
    compact = {
        "scale_id": scale_meta.get("scale_id"),
        "qudt_type": scale_meta.get("qudt_type"),
        "standard": scale_meta.get("standard"),
        "name_vi": scale_meta.get("name_vi"),
        "range_label": scale_meta.get("range_label"),
        "direction": scale_meta.get("direction"),
        "context_overrides": scale_meta.get("context_overrides") or [],
        "levels": scale_meta.get("levels") or [],
    }
    return json.dumps(compact, ensure_ascii=False)


def main() -> int:
    scales = load_agronomic_scales()
    if not scales:
        print("ERROR: data/ontology/agronomic_scales.json is empty or missing.")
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
                MATCH (t:TinhTrang)
                RETURN elementId(t) AS eid,
                       coalesce(t.concept_key, t.key, '') AS key,
                       coalesce(t.ten, '') AS ten,
                       coalesce(t.aliases, []) AS aliases,
                       coalesce(t.cach_goi, []) AS cach_goi,
                       t.scale_id AS scale_id,
                       (t.scale_id IS NOT NULL
                        OR t.scale_standard IS NOT NULL
                        OR t.scale_name_vi IS NOT NULL
                        OR t.scale_range_label IS NOT NULL
                        OR t.scale_direction IS NOT NULL
                        OR t.scale_json IS NOT NULL) AS has_scale_flags
                """
            ).data()
            updates: list[dict[str, Any]] = []
            clear_eids: list[Any] = []
            for r in rows:
                ten = str(r.get("ten") or "").strip()
                aliases = [str(x).strip() for x in (r.get("aliases") or []) if str(x).strip()]
                cach_goi = [str(x).strip() for x in (r.get("cach_goi") or []) if str(x).strip()]
                candidates = list(dict.fromkeys(c for c in [ten, *aliases, *cach_goi] if c))
                sc = None
                for cand in candidates:
                    sc = match_scale_for_trait(cand)
                    if sc:
                        break
                if not sc:
                    has_stale = bool(
                        r.get("has_scale_flags")
                        or r.get("scale_id") is not None
                        or r.get("scale_standard") is not None
                        or r.get("scale_name_vi") is not None
                        or r.get("scale_range_label") is not None
                        or r.get("scale_direction") is not None
                        or r.get("scale_json") is not None
                    )
                    if has_stale:
                        clear_eids.append(r["eid"])
                    continue
                updates.append({
                    "eid": r["eid"],
                    "scale_id": str(sc.get("scale_id") or ""),
                    "scale_standard": str(sc.get("standard") or ""),
                    "scale_name_vi": str(sc.get("name_vi") or ""),
                    "scale_range_label": str(sc.get("range_label") or ""),
                    "scale_direction": str(sc.get("direction") or ""),
                    "scale_json": _compact_scale_json(sc),
                })

            if updates:
                sess.run(
                    """
                    UNWIND $rows AS row
                    MATCH (t:TinhTrang)
                    WHERE elementId(t) = row.eid
                    SET t.scale_id = row.scale_id,
                        t.scale_standard = row.scale_standard,
                        t.scale_name_vi = row.scale_name_vi,
                        t.scale_range_label = row.scale_range_label,
                        t.scale_direction = row.scale_direction,
                        t.scale_json = row.scale_json
                    """,
                    rows=updates,
                ).consume()

            if clear_eids:
                sess.run(
                    """
                    UNWIND $eids AS eid
                    MATCH (t:TinhTrang)
                    WHERE elementId(t) = eid
                    REMOVE t.scale_id,
                           t.scale_standard,
                           t.scale_name_vi,
                           t.scale_range_label,
                           t.scale_direction,
                           t.scale_json
                    """,
                    eids=clear_eids,
                ).consume()

            print(
                f"Scanned {len(rows)} :TinhTrang nodes; synced ontology scale metadata to {len(updates)} nodes, "
                f"cleared stale metadata from {len(clear_eids)} nodes."
            )
            by_id: dict[str, int] = {}
            for u in updates:
                by_id[u["scale_id"]] = by_id.get(u["scale_id"], 0) + 1
            for sid, cnt in sorted(by_id.items()):
                print(f"  - {sid}: {cnt}")
    finally:
        driver.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
