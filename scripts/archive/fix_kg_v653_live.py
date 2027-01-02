"""Vệ sinh & bổ sung tri thức xác thực v6.5.3 trực tiếp trên Neo4j AuraDB (deterministic, 0 LLM calls)."""

from __future__ import annotations

from neo4j import GraphDatabase

from wikicrop_kg.config import settings


def main() -> None:
    import os as _archive_os

    if _archive_os.environ.get("WIKICROP_ALLOW_ARCHIVED_SCRIPT") != "1":
        raise RuntimeError(
            "Archived dangerous Neo4j mutator; set WIKICROP_ALLOW_ARCHIVED_SCRIPT=1 to override."
        )
    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        with drv.session(database=settings.neo4j_database) as sess:
            # 1. Alias tiếng Việt cho họ Poaceae
            poa = sess.run(
                """
                MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:poaceae'})
                SET t.aliases = reduce(acc = [], x IN (coalesce(t.aliases, []) + ['họ Lúa', 'họ Hòa thảo']) |
                    CASE WHEN x IN acc THEN acc ELSE acc + x END),
                    t.cach_goi = reduce(acc = [], x IN (coalesce(t.cach_goi, []) + ['họ Lúa', 'họ Hòa thảo']) |
                    CASE WHEN x IN acc THEN acc ELSE acc + x END)
                RETURN t.taxon_key AS tk, t.aliases AS al, t.cach_goi AS cg
                """
            ).single()
            print("1. Poaceae aliases updated:", dict(poa) if poa else None)

            # 2. Liên kết phân loại Solanaceae cho các cây họ Cà xác thực còn thiếu taxon
            sol_res = sess.run(
                """
                MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:solanaceae'})
                MATCH (c:CayTrong)
                WHERE c.crop_key IN ['caytrong:ca_chua', 'caytrong:ca_tim', 'caytrong:cay_ot', 'caytrong:cay_thuoc_la']
                MERGE (c)-[r:THUOC_PHAN_LOAI]->(t)
                ON CREATE SET r.source = 'v653_botanical_taxonomy'
                RETURN c.crop_key AS ck, c.ten AS ten
                """
            ).data()
            print("2. Solanaceae linked:", sol_res)

            # 3. Hợp nhất nút trùng 0-fact sau_rieng_sua_hat_lep_chin_hoa vào sau_rieng_chin_hoa (23 facts)
            has_old = sess.run(
                """
                MATCH (z:GiongCay {variety_key: 'giongcay:sau_rieng_sua_hat_lep_chin_hoa'})
                OPTIONAL MATCH (z)-->(f:DuKienNongHoc)
                RETURN count(z) AS cnt, count(DISTINCT f) AS fcnt
                """
            ).single()
            has_tgt = sess.run(
                "MATCH (t:GiongCay {variety_key: 'giongcay:sau_rieng_chin_hoa'}) RETURN count(t) AS cnt"
            ).single()
            if has_old and has_old["cnt"] == 1 and has_old["fcnt"] == 0 and has_tgt and has_tgt["cnt"] == 1:
                # Chuyển mọi cạnh vào/ra an toàn sang node đích (trừ self-loop)
                in_edges = sess.run(
                    """
                    MATCH (s)-[r]->(z:GiongCay {variety_key: 'giongcay:sau_rieng_sua_hat_lep_chin_hoa'})
                    WHERE coalesce(s.variety_key, '') <> 'giongcay:sau_rieng_chin_hoa'
                    RETURN elementId(s) AS sid, type(r) AS rtype, properties(r) AS props
                    """
                ).data()
                out_edges = sess.run(
                    """
                    MATCH (z:GiongCay {variety_key: 'giongcay:sau_rieng_sua_hat_lep_chin_hoa'})-[r]->(d)
                    WHERE coalesce(d.variety_key, '') <> 'giongcay:sau_rieng_chin_hoa'
                    RETURN elementId(d) AS did, type(r) AS rtype, properties(r) AS props
                    """
                ).data()
                for e in in_edges:
                    rtype = str(e["rtype"])
                    sess.run(
                        f"""
                        MATCH (s), (t:GiongCay {{variety_key: 'giongcay:sau_rieng_chin_hoa'}})
                        WHERE elementId(s) = $sid
                        MERGE (s)-[nr:{rtype}]->(t)
                        SET nr += $props
                        """,
                        sid=e["sid"],
                        props=e["props"] or {},
                    )
                for e in out_edges:
                    rtype = str(e["rtype"])
                    sess.run(
                        f"""
                        MATCH (t:GiongCay {{variety_key: 'giongcay:sau_rieng_chin_hoa'}}), (d)
                        WHERE elementId(d) = $did
                        MERGE (t)-[nr:{rtype}]->(d)
                        SET nr += $props
                        """,
                        did=e["did"],
                        props=e["props"] or {},
                    )
                merged_tgt = sess.run(
                    """
                    MATCH (t:GiongCay {variety_key: 'giongcay:sau_rieng_chin_hoa'})
                    SET t.aliases = reduce(acc = [], x IN (coalesce(t.aliases, []) + ['Sầu riêng sữa hạt lép Chín Hóa']) |
                        CASE WHEN x IN acc THEN acc ELSE acc + x END),
                        t.cach_goi = reduce(acc = [], x IN (coalesce(t.cach_goi, []) + ['Sầu riêng sữa hạt lép Chín Hóa']) |
                        CASE WHEN x IN acc THEN acc ELSE acc + x END)
                    RETURN t.variety_key AS vk, t.aliases AS al, t.cach_goi AS cg
                    """
                ).single()
                sess.run("MATCH (z:GiongCay {variety_key: 'giongcay:sau_rieng_sua_hat_lep_chin_hoa'}) DETACH DELETE z")
                print(
                    f"3. Merged sau_rieng_sua_hat_lep_chin_hoa -> sau_rieng_chin_hoa (in={len(in_edges)}, out={len(out_edges)}):",
                    dict(merged_tgt) if merged_tgt else None,
                )
            else:
                print("3. Merge skipped (already merged or unexpected fact count):", dict(has_old) if has_old else None)

            # 4. Alias 'Lúa Nàng Hoa 9' cho giongcay:nang_hoa_9
            nh9 = sess.run(
                """
                MATCH (v:GiongCay {variety_key: 'giongcay:nang_hoa_9'})
                SET v.aliases = reduce(acc = [], x IN (coalesce(v.aliases, []) + ['Lúa Nàng Hoa 9']) |
                    CASE WHEN x IN acc THEN acc ELSE acc + x END),
                    v.cach_goi = reduce(acc = [], x IN (coalesce(v.cach_goi, []) + ['Lúa Nàng Hoa 9']) |
                    CASE WHEN x IN acc THEN acc ELSE acc + x END)
                RETURN v.variety_key AS vk, v.aliases AS al, v.cach_goi AS cg
                """
            ).single()
            print("4. Nàng Hoa 9 aliases updated:", dict(nh9) if nh9 else None)

            # 5. Xác minh 0 orphan nodes và tổng cây Solanaceae
            orph = sess.run(
                """
                MATCH (n)
                WHERE NOT (n)--()
                  AND NOT n:PhienChay
                RETURN count(n) AS orphans
                """
            ).single()
            sol_cnt = sess.run(
                """
                MATCH (c:CayTrong)-[:THUOC_PHAN_LOAI*1..2]->(t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:solanaceae'})
                RETURN collect(DISTINCT c.ten) AS crops
                """
            ).single()
            print("5. Verification:", {"ORPHAN_NODES": orph["orphans"] if orph else -1, "Solanaceae_crops": sol_cnt["crops"] if sol_cnt else []})
    finally:
        drv.close()


if __name__ == "__main__":
    main()
