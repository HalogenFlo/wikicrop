"""Đồng bộ idempotent siêu dữ liệu GraphRAG v7.0 lên Neo4j AuraDB (không xóa dữ liệu domain live).

Dùng tra cứu có chỉ mục O(1) qua 6 Unique Constraint Index (`NhomCay.key`, `PhanNhomGiong.key`,
`PhanLoaiSinhHoc.taxon_key`, `CayTrong.crop_key`, `GiongCay.variety_key`, `KhaiNiemMien.concept_key`):
1. Bổ sung các bí danh còn thiếu vào `n.cach_goi` (và `n.aliases` nếu có).
2. Điền `target_pests` và `concept_keys` bị trống trên các nút `:HuongDanDacTri`.
3. Upsert cạnh `:BAO_GOM`, MERGE đủ nút `:CongDong` (kèm vector E5-Small 384 chiều) và dựng toàn bộ
   cạnh `:TOM_TAT` TRƯỚC khi dọn các cạnh `:TOM_TAT` cũ & nút `:CongDong` cũ ngoài danh sách hiện hành.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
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

_SPEC_BY_SUBLABEL: dict[str, tuple[str, str]] = {
    "NhomCay": ("NhomCay", "key"),
    "PhanNhomGiong": ("PhanNhomGiong", "key"),
    "PhanLoaiSinhHoc": ("PhanLoaiSinhHoc", "taxon_key"),
    "CayTrong": ("CayTrong", "crop_key"),
    "GiongCay": ("GiongCay", "variety_key"),
}


def _masked_host(uri: str) -> str:
    parsed = urlparse(uri or "")
    scheme = parsed.scheme or "bolt"
    host = parsed.hostname or "unknown"
    return f"{scheme}://{host}"


def _batched(items: list[dict[str, Any]], size: int = 200) -> list[list[dict[str, Any]]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def _neo_spec_for_entity(ent: dict[str, Any]) -> tuple[str, str]:
    sub = str(ent.get("sub_label") or ent.get("label") or "").strip()
    return _SPEC_BY_SUBLABEL.get(sub, ("KhaiNiemMien", "concept_key"))


def _neo_spec_for_label(label: str) -> tuple[str, str]:
    return _SPEC_BY_SUBLABEL.get(label.strip(), ("KhaiNiemMien", "concept_key"))


def main() -> int:
    index_dir = _ROOT / "data" / "graphrag_index_v60"
    if not (index_dir / "manifest.json").is_file():
        print(f"ERROR: Missing index at {index_dir}", flush=True)
        return 1

    print("Loading LocalGraphRAGIndex...", flush=True)
    idx = LocalGraphRAGIndex(index_dir)

    key_to_spec: dict[str, tuple[str, str]] = {}
    alias_rows_by_spec: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in idx.entities:
        ekey = str(e.get("entity_key") or "").strip()
        if not ekey:
            continue
        spec = _neo_spec_for_entity(e)
        key_to_spec[ekey] = spec
        aliases = [str(a).strip() for a in (e.get("cach_goi") or []) if str(a).strip()]
        if aliases:
            alias_rows_by_spec[spec].append({"ekey": ekey, "cach_goi": list(dict.fromkeys(aliases))})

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

    bao_gom_by_specs: dict[tuple[tuple[str, str], tuple[str, str]], list[dict[str, Any]]] = defaultdict(list)
    for rel in idx.relationships:
        if str(rel.get("rel_type") or "").strip() != "BAO_GOM":
            continue
        sk = str(rel.get("src_key") or "").strip()
        dk = str(rel.get("dst_key") or "").strip()
        if not sk or not dk:
            continue
        src_spec = key_to_spec.get(sk) or _neo_spec_for_label(
            str(rel.get("src_sub_label") or rel.get("src_label") or "")
        )
        dst_spec = key_to_spec.get(dk) or _neo_spec_for_label(
            str(rel.get("dst_sub_label") or rel.get("dst_label") or "")
        )
        raw_props = rel.get("props") or {}
        clean_props = {
            k: v
            for k, v in raw_props.items()
            if v is not None
            and (
                isinstance(v, (str, int, float, bool))
                or (isinstance(v, list) and all(isinstance(x, (str, int, float, bool)) for x in v))
            )
        }
        bao_gom_by_specs[(src_spec, dst_spec)].append({"sk": sk, "dk": dk, "props": clean_props})

    comm_meta: list[dict[str, Any]] = []
    comm_texts: list[str] = []
    tom_tat_pairs_by_spec: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for c in idx.communities:
        ck = str(c.get("community_key") or "").strip()
        if not ck:
            continue
        tieu_de = str(c.get("tieu_de") or "").strip()
        tom_tat = str(c.get("tom_tat") or "").strip()
        member_keys = [str(x).strip() for x in (c.get("member_keys") or []) if str(x).strip()]
        comm_meta.append({
            "community_key": ck,
            "level": int(c.get("level", 0)),
            "parent_community_key": str(c.get("parent_community_key") or "").strip(),
            "tieu_de": tieu_de,
            "tom_tat": tom_tat,
            "member_keys": member_keys,
            "member_count": int(c.get("member_count") or len(member_keys)),
            "target_entities": [str(x).strip() for x in (c.get("target_entities") or []) if str(x).strip()],
            "sau_benh_chinh": [str(x).strip() for x in (c.get("sau_benh_chinh") or []) if str(x).strip()],
        })
        comm_texts.append(f"{tieu_de}. {tom_tat}".strip(". "))
        for mk in dict.fromkeys(member_keys):
            spec = key_to_spec.get(mk)
            if spec is not None:
                tom_tat_pairs_by_spec[spec].append({"ck": ck, "mk": mk})

    print(f"Embedding {len(comm_texts)} community summaries with Multilingual-E5-Small...", flush=True)
    embedder = LocalTransformersEmbedder("intfloat/multilingual-e5-small", local_files_only=True)
    comm_vecs = embedder.embed_passages(comm_texts, batch_size=64) if comm_texts else []
    comm_rows = [{**row, "embedding": [float(v) for v in vec]} for row, vec in zip(comm_meta, comm_vecs, strict=True)]

    print(f"Connecting to Neo4j target {_masked_host(settings.neo4j_uri)} (db={settings.neo4j_database})...", flush=True)
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        driver.verify_connectivity()
        with driver.session(database=settings.neo4j_database) as sess:
            alias_matched = 0
            for (neo_label, neo_prop), rows in alias_rows_by_spec.items():
                for chunk in _batched(rows, 250):
                    rec = sess.run(
                        f"""
                        UNWIND $rows AS row
                        MATCH (n:{neo_label} {{{neo_prop}: row.ekey}})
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
            print(f"Aliases updated: {alias_matched}", flush=True)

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
            print(f"HuongDanDacTri updated: {hddt_updated}", flush=True)

            bao_gom_merged = 0
            for ((src_label, src_prop), (dst_label, dst_prop)), pairs in bao_gom_by_specs.items():
                for chunk in _batched(pairs, 250):
                    rec_bg = sess.run(
                        f"""
                        UNWIND $pairs AS p
                        MATCH (s:{src_label} {{{src_prop}: p.sk}})
                        MATCH (d:{dst_label} {{{dst_prop}: p.dk}})
                        MERGE (s)-[r:BAO_GOM]->(d)
                        SET r += p.props
                        RETURN count(*) AS cnt
                        """,
                        pairs=chunk,
                    ).single()
                    bao_gom_merged += int(rec_bg["cnt"] if rec_bg else 0)
            print(f"BAO_GOM edges merged: {bao_gom_merged}", flush=True)

            comm_updated = 0
            for chunk in _batched(comm_rows, 25):
                rec = sess.run(
                    """
                    UNWIND $rows AS row
                    MERGE (c:CongDong {community_key: row.community_key})
                    SET c.level = row.level,
                        c.parent_community_key = row.parent_community_key,
                        c.tieu_de = row.tieu_de,
                        c.tom_tat = row.tom_tat,
                        c.member_keys = row.member_keys,
                        c.member_count = row.member_count,
                        c.target_entities = row.target_entities,
                        c.sau_benh_chinh = row.sau_benh_chinh,
                        c.embedding = row.embedding
                    RETURN count(c) AS updated
                    """,
                    rows=chunk,
                ).single()
                comm_updated += int(rec["updated"] if rec else 0)
            print(f"CongDong upserted: {comm_updated}", flush=True)

            tom_tat_created = 0
            for (neo_label, neo_prop), pairs in tom_tat_pairs_by_spec.items():
                for chunk in _batched(pairs, 500):
                    rec_e = sess.run(
                        f"""
                        UNWIND $pairs AS p
                        MATCH (c:CongDong {{community_key: p.ck}})
                        MATCH (m:{neo_label} {{{neo_prop}: p.mk}})
                        MERGE (c)-[:TOM_TAT]->(m)
                        RETURN count(*) AS cnt
                        """,
                        pairs=chunk,
                    ).single()
                    tom_tat_created += int(rec_e["cnt"] if rec_e else 0)
            print(f"TOM_TAT edges merged (O(1) indexed): {tom_tat_created}", flush=True)

            # Dọn cạnh TOM_TAT và nút CongDong lỗi thời SAU KHI upsert xong để tránh khoảng trống trên đồ thị live
            valid_comm_keys = [r["community_key"] for r in comm_rows]
            tom_tat_deleted = 0
            while True:
                rec_d = sess.run(
                    """
                    CALL () {
                        MATCH (c:CongDong)-[r:TOM_TAT]->(m)
                        WHERE NOT c.community_key IN $valid_keys
                           OR NOT coalesce(m.key, m.taxon_key, m.crop_key, m.variety_key, m.concept_key, m.entity_key, '') IN coalesce(c.member_keys, [])
                        WITH r LIMIT 5000
                        DELETE r
                        RETURN count(r) AS c
                    }
                    RETURN c
                    """,
                    valid_keys=valid_comm_keys,
                ).single()
                cnt_d = int(rec_d["c"] if rec_d else 0)
                tom_tat_deleted += cnt_d
                if cnt_d == 0:
                    break
            print(f"Stale TOM_TAT edges deleted: {tom_tat_deleted}", flush=True)

            del_rec = sess.run(
                """
                MATCH (c:CongDong)
                WHERE NOT c.community_key IN $valid_keys
                DETACH DELETE c
                RETURN count(c) AS deleted
                """,
                valid_keys=valid_comm_keys,
            ).single()
            comm_deleted = int(del_rec["deleted"] if del_rec else 0)
            print(f"Stale CongDong deleted: {comm_deleted}", flush=True)

            counts = sess.run(
                "RETURN count { (n) } AS nodes, count { ()-[r]->() } AS edges, count { (n) WHERE NOT (n)--() } AS isolated_nodes"
            ).single()
            hq2000_rec = sess.run(
                """
                MATCH (n:GiongCay {variety_key: 'giongcay:giong_ngo_lai_hq2000'})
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
                "isolated_nodes": int(counts["isolated_nodes"] if counts else 0),
                "entities_alias_updated": alias_matched,
                "huong_dan_dac_tri_updated": hddt_updated,
                "bao_gom_merged": bao_gom_merged,
                "tom_tat_deleted": tom_tat_deleted,
                "tom_tat_created": tom_tat_created,
                "communities_deleted": comm_deleted,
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
            print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
            return 0
    finally:
        driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
