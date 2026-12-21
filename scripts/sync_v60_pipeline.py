"""One-command idempotent WikiCrop-KG v6.x build, incremental embedding sync, and optional Neo4j reload."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from neo4j import GraphDatabase

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wikicrop_kg.config import settings
from wikicrop_kg.graph.build_v60 import build_v60_index, export_embeddings_v60
from wikicrop_kg.graph.neo4j_loader_v60 import load_v60_index_to_neo4j


def _verify_live_neo4j(driver: Any, database: str) -> dict[str, Any]:
    with driver.session(database=database) as sess:
        orphans = sess.run(
            "MATCH (n) WHERE NOT (n)--() RETURN labels(n) AS labels, n.entity_key AS key, n.ten AS ten LIMIT 10"
        ).data()
        no_pest_hd = sess.run(
            "MATCH (f:HuongDanDacTri) WHERE NOT (f)-[:DAC_TRI_CHO]->(:SauBenh) RETURN count(f) AS cnt"
        ).single()["cnt"]
        counts = sess.run(
            "RETURN count { (n) } AS nodes, count { ()-[r]->() } AS edges"
        ).single()
        banned_actives = sess.run(
            "MATCH (a:HoatChatDuongChat) WHERE a.regulatory_status = 'banned_or_withdrawn_vn' "
            "RETURN a.ten AS ten ORDER BY ten"
        ).data()
        chua_edges = sess.run(
            "MATCH (:SanPhamVatTu)-[r:CHUA_HOAT_CHAT]->(:HoatChatDuongChat) RETURN count(r) AS cnt"
        ).single()["cnt"]
    return {
        "nodes": int(counts["nodes"]),
        "edges": int(counts["edges"]),
        "isolated_sample": orphans,
        "isolated_count": len(orphans),
        "no_pest_huongdan": int(no_pest_hd),
        "chua_hoat_chat_edges": int(chua_edges),
        "banned_actives": [r["ten"] for r in banned_actives],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WikiCrop-KG v6.x idempotent sync pipeline.")
    parser.add_argument("--stage1-dir", default="data/stage1_v60")
    parser.add_argument("--checkpoint-db", default="data/checkpoints_v60.sqlite")
    parser.add_argument("--index-dir", default="data/graphrag_index_v60")
    parser.add_argument("--reuse-index-dir", default="data/graphrag_index_v60")
    parser.add_argument("--run-id", default="wikicrop-run-v6.4")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-embeddings", action="store_true")
    parser.add_argument("--load-neo4j", action="store_true")
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args()

    idx_dir = Path(args.index_dir)
    reuse_dir = Path(args.reuse_index_dir)
    backup_dir: Path | None = None
    if (
        reuse_dir.resolve() == idx_dir.resolve()
        and (idx_dir / "embeddings.npz").is_file()
        and (idx_dir / "text_units.jsonl").is_file()
    ):
        backup_dir = Path(tempfile.mkdtemp(prefix="wikicrop_emb_cache_"))
        shutil.copy2(idx_dir / "embeddings.npz", backup_dir / "embeddings.npz")
        shutil.copy2(idx_dir / "text_units.jsonl", backup_dir / "text_units.jsonl")
        reuse_dir = backup_dir

    try:
        print(f"[1/3] Building KG index `{args.run_id}` -> {idx_dir} ...")
        build_res = build_v60_index(
            stage1_dir=args.stage1_dir,
            checkpoint_db=args.checkpoint_db,
            out_dir=idx_dir,
            run_id=args.run_id,
        )
        print(json.dumps(build_res["manifest"], ensure_ascii=False, indent=2))
        if not build_res["shacl"]["passed"]:
            print("SHACL FAILED:", json.dumps(build_res["shacl"]["violations"][:20], ensure_ascii=False, indent=2))
            return 1

        if not args.skip_embeddings:
            print(f"[2/3] Syncing embeddings (reusing unchanged units from {reuse_dir}) ...")
            emb_res = export_embeddings_v60(
                idx_dir,
                reuse_index_dir=reuse_dir,
                batch_size=args.batch_size,
                device=args.device,
            )
            print(json.dumps(emb_res, ensure_ascii=False, indent=2))
    finally:
        if backup_dir is not None:
            shutil.rmtree(backup_dir, ignore_errors=True)

    if args.load_neo4j:
        print(f"[3/3] Loading `{args.run_id}` into Neo4j ({settings.neo4j_database}) ...")
        load_stats = load_v60_index_to_neo4j(
            idx_dir,
            stage1_dir=args.stage1_dir,
            run_id=args.run_id,
            reset=not args.no_reset,
        )
        print("LOAD STATS:", json.dumps(load_stats, ensure_ascii=False, indent=2))
        driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        try:
            verify = _verify_live_neo4j(driver, settings.neo4j_database)
            print("LIVE VERIFY:", json.dumps(verify, ensure_ascii=False, indent=2))
            if verify["isolated_count"] > 0 or verify["no_pest_huongdan"] > 0:
                print("LIVE VERIFY FAILED: isolated nodes or pest-less HuongDanDacTri detected!")
                return 2
        finally:
            driver.close()
    else:
        print("[3/3] Skipped Neo4j load (pass --load-neo4j to push live).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
