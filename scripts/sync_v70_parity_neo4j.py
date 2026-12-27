"""Đồng bộ idempotent siêu dữ liệu GraphRAG v7.0 lên Neo4j AuraDB (không xóa dữ liệu live).

Cập nhật 3 hạng mục bằng `UNWIND ... MATCH ... SET` an toàn:
1. Bổ sung các bí danh còn thiếu (`dedicated_page_id` page title, mã giống có dấu cách thay `/`) vào `n.cach_goi` (và `n.aliases` nếu có) mà không xóa bí danh hiện có.
2. Điền `target_pests` và `concept_keys` bị trống trên các nút `:HuongDanDacTri`.
3. Cập nhật `tom_tat`, `target_entities`, `sau_benh_chinh` và `embedding` 384 chiều (Multilingual-E5-Small) cho các nút `:CongDong` đã được làm giàu.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from neo4j import GraphDatabase

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from wikicrop_kg.config import settings
from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex


def _masked_host(uri: str) -> str:
    parsed = urlparse(uri or "")
    scheme = parsed.scheme or "bolt"
    host = parsed.hostname or "unknown"
    return f"{scheme}://{host}"


def _batched(items: list[dict[str, Any]], size: int = 200) -> list[list[dict[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> int:
    index_dir = _ROOT / "data" / "graphrag_index_v60"
    if not (index_dir / "manifest.json").is_file():
        print(f"ERROR: Missing index at {index_dir}")
        return 1

    idx = LocalGraphRAGIndex(index_dir)

    alias_rows: list[dict[str, Any]] = []
    for e in idx.entities:
        ekey = str(e.get("entity_key") or "").strip()
        aliases = [str(a).strip() for a in (e.get("cach_goi") or []) if str(a).strip()]
        if ekey and aliases:
            alias_rows.append({"ekey": ekey, "cach_goi": list(dict.fromkeys(aliases))})

    hddt_rows: list[dict[str, Any]] = []
    for f in idx.facts:
        if f.get("fact_type") != "HuongDanDacTri":
            continue
        fid = str(f.get("fact_id") or "").strip()
        if not fid:
            continue
        t_pests = [str(x).strip() for x in (f.get("target_pests") or []) if str(x).strip()]
        c_keys = [str(x).strip() for x in (f.get("concept_keys") or []) if str(x).strip()]
        if t_pests or c_keys:
            hddt_rows.append({"fact_id": fid, "target_pests": t_pests, "concept_keys": c_keys})

    comm_meta: list[dict[str, Any]] = []
    comm_texts: list[str] = []
    for c in idx.communities:
        ck = str(c.get("community_key") or "").strip()
        if not ck:
            continue
        tieu_de = str(c.get("tieu_de") or "").strip()
        tom_tat = str(c.get("tom_tat") or "").strip()
        comm_meta.append({
            "community_key": ck,
            "tom_tat": tom_tat,
            "target_entities": [str(x).strip() for x in (c.get("target_entities") or []) if str(x).strip()],
            "sau_benh_chinh": [str(x).strip() for x in (c.get("sau_benh_chinh") or []) if str(x).strip()],
        })
        comm_texts.append(f"{tieu_de}. {tom_tat}".strip(". "))

    embedder = LocalTransformersEmbedder("intfloat/multilingual-e5-small", local_files_only=True)
    comm_vecs = embedder.embed_passages(comm_texts, batch_size=64) if comm_texts else []
    comm_rows: list[dict[str, Any]] = []
    for row, vec in zip(comm_meta, comm_vecs, strict=True):
        comm_rows.append({**row, "embedding": [float(v) for v in vec]})

    print(f"Connecting to Neo4j target {_masked_host(settings.neo4j_uri)} (db={settings.neo4j_database})...")
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        driver.verify_connectivity()
        with driver.session(database=settings.neo4j_database) as sess:
            alias_matched = 0
            for chunk in _batched(alias_rows, 250):
                rec = sess.run(
                    """
                    UNWIND $rows AS row
                    MATCH (n:ThucTheCayTrong|KhaiNiemMien)
                    WHERE coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key, n.entity_key) = row.ekey
                    WITH n, row,
                         [x IN coalesce(n.cach_goi, []) | toLower(trim(toString(x)))] AS existing_cg_low,
                         [x IN coalesce(n.aliases, []) | toLower(trim(toString(x)))] AS existing_al_low
                    WITH n,
                         [a IN row.cach_goi WHERE NOT toLower(trim(a)) IN existing_cg_low] AS new_cg,
                         [a IN row.cach_goi WHERE NOT toLower(trim(a)) IN existing_al_low] AS new_al
                    WHERE size(new_cg) > 0 OR (n.aliases IS NOT NULL AND size(new_al) > 0)
                    SET n.cach_goi = coalesce(n.cach_goi, []) + new_cg,
                        n.aliases = CASE WHEN n.aliases IS NOT NULL THEN n.aliases + new_al ELSE n.aliases END
                    RETURN count(n) AS updated
                    """,
                    rows=chunk,
                ).single()
                alias_matched += int(rec["updated"] if rec else 0)

            hddt_updated = 0
            for chunk in _batched(hddt_rows, 200):
                rec = sess.run(
                    """
                    UNWIND $rows AS row
                    MATCH (f:HuongDanDacTri {fact_id: row.fact_id})
                    WHERE size(coalesce(f.target_pests, [])) = 0 OR size(coalesce(f.concept_keys, [])) = 0
                    SET f.target_pests = CASE
                            WHEN size(coalesce(f.target_pests, [])) = 0 AND size(row.target_pests) > 0
                            THEN row.target_pests
                            ELSE f.target_pests
                        END,
                        f.concept_keys = CASE
                            WHEN size(coalesce(f.concept_keys, [])) = 0 AND size(row.concept_keys) > 0
                            THEN row.concept_keys
                            ELSE f.concept_keys
                        END
                    RETURN count(f) AS updated
                    """,
                    rows=chunk,
                ).single()
                hddt_updated += int(rec["updated"] if rec else 0)

            comm_updated = 0
            for chunk in _batched(comm_rows, 50):
                rec = sess.run(
                    """
                    UNWIND $rows AS row
                    MATCH (c:CongDong {community_key: row.community_key})
                    SET c.tom_tat = row.tom_tat,
                        c.target_entities = row.target_entities,
                        c.sau_benh_chinh = row.sau_benh_chinh,
                        c.embedding = row.embedding
                    RETURN count(c) AS updated
                    """,
                    rows=chunk,
                ).single()
                comm_updated += int(rec["updated"] if rec else 0)

            counts = sess.run("RETURN count { (n) } AS nodes, count { ()-[r]->() } AS edges").single()
            hq2000_rec = sess.run(
                """
                MATCH (n:GiongCay)
                WHERE coalesce(n.variety_key, n.key, n.entity_key) = 'giongcay:giong_ngo_lai_hq2000'
                RETURN n.ten AS ten, coalesce(n.cach_goi, []) AS cach_goi
                LIMIT 1
                """
            ).single()
            anvil_rec = sess.run(
                """
                MATCH (f:HuongDanDacTri {fact_id: 'pg:blk:91:001:4'})
                RETURN coalesce(f.target_pests, []) AS target_pests, size(coalesce(f.concept_keys, [])) AS ck_count
                LIMIT 1
                """
            ).single()
            comm_stats = sess.run(
                """
                MATCH (c:CongDong)
                RETURN count(c) AS total,
                       sum(CASE WHEN c.embedding IS NOT NULL AND size(c.embedding) = 384 THEN 1 ELSE 0 END) AS emb384,
                       sum(CASE WHEN coalesce(c.tom_tat, '') STARTS WITH 'Bao gồm '
                                 AND NOT (coalesce(c.tom_tat, '') CONTAINS 'Sâu bệnh'
                                          OR coalesce(c.tom_tat, '') CONTAINS 'Tác giả'
                                          OR coalesce(c.tom_tat, '') CONTAINS 'Đặc trị'
                                          OR coalesce(c.tom_tat, '') CONTAINS 'Chỉ tiêu'
                                          OR coalesce(c.tom_tat, '') CONTAINS 'Tính trạng'
                                          OR coalesce(c.tom_tat, '') CONTAINS 'phòng trừ')
                                THEN 1 ELSE 0 END) AS topo_only_remaining
                """
            ).single()

            summary = {
                "target": _masked_host(settings.neo4j_uri),
                "database": settings.neo4j_database,
                "nodes": int(counts["nodes"] if counts else 0),
                "edges": int(counts["edges"] if counts else 0),
                "entities_alias_updated": alias_matched,
                "huong_dan_dac_tri_updated": hddt_updated,
                "communities_updated": comm_updated,
                "communities_total": int(comm_stats["total"] if comm_stats else 0),
                "communities_emb384": int(comm_stats["emb384"] if comm_stats else 0),
                "communities_topo_only_remaining": int(comm_stats["topo_only_remaining"] if comm_stats else 0),
                "hq2000_has_page_title_alias": (
                    "Giống ngô HQ2000" in list(hq2000_rec["cach_goi"])
                    if hq2000_rec
                    else False
                ),
                "anvil_nk66_target_pests": list(anvil_rec["target_pests"]) if anvil_rec else [],
                "anvil_nk66_concept_keys_count": int(anvil_rec["ck_count"]) if anvil_rec else 0,
            }
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
