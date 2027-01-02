"""Vệ sinh toàn đồ thị WikiCrop-KG v6.5.4 trên Neo4j AuraDB (deterministic, 0 LLM calls, idempotent)."""

from __future__ import annotations

from neo4j import GraphDatabase

from wikicrop_kg.config import settings

FAMILY_VI_ALIASES: dict[str, list[str]] = {
    "phanloaisinhhoc:poaceae": ["họ Lúa", "họ Hòa thảo", "Gramineae"],
    "phanloaisinhhoc:annonaceae": ["họ Na", "họ Mãng cầu"],
    "phanloaisinhhoc:apiaceae": ["họ Hoa tán", "họ Cần"],
    "phanloaisinhhoc:caricaceae": ["họ Đu đủ"],
    "phanloaisinhhoc:cucurbitaceae": ["họ Bầu bí"],
    "phanloaisinhhoc:malvaceae": ["họ Bông", "họ Cẩm quỳ"],
    "phanloaisinhhoc:myrtaceae": ["họ Sim", "họ Ổi"],
    "phanloaisinhhoc:rosaceae": ["họ Hoa hồng"],
    "phanloaisinhhoc:sapindaceae": ["họ Bồ hòn", "họ Vải nhãn"],
}

POACEAE_BAD_ALIASES = ["Bộ Poaceae", "Poaceae (Bộ)", "Họ Poaceae", "Poaceae (Họ)"]

CROP_TAXON_LINKS: dict[str, list[str]] = {
    "phanloaisinhhoc:poaceae": [
        "caytrong:lua_mi_emmer",
        "caytrong:lua_nuong",
        "caytrong:lua_xuan",
        "caytrong:cay_nep",
        "caytrong:lua_mien_ngot",
        "caytrong:lua_mua",
        "caytrong:yen_mach_nho",
        "caytrong:ke_proso",
        "caytrong:japanese_barnyard_millet",
        "caytrong:teosinte",
        "caytrong:dai_mach_hoang_dai",
        "caytrong:elyonurus",
        "caytrong:tre_nua",
    ],
    "phanloaisinhhoc:fabaceae": [
        "caytrong:dau",
        "caytrong:dau_phong_bambara",
        "caytrong:dau_nanh_lay_hat_thong_thuong",
        "caytrong:cay_keo_dau",
        "caytrong:binh_linh",
        "caytrong:co_kudzu",
    ],
    "phanloaisinhhoc:rutaceae": [
        "caytrong:cam_ba_la",
        "caytrong:cam_chum",
        "caytrong:cam_ngot",
    ],
    "phanloaisinhhoc:malvaceae": [
        "caytrong:ca_cao",
        "caytrong:dam_but",
    ],
    "phanloaisinhhoc:asteraceae": [
        "caytrong:cuc",
        "caytrong:van_tho",
        "caytrong:thuoc_duoc",
    ],
    "phanloaisinhhoc:rosaceae": [
        "caytrong:tao",
    ],
    "phanloaisinhhoc:solanaceae": [
        "caytrong:cay_bach_anh_doc",
        "caytrong:thien_tien_tu",
    ],
}


def _merge_variety_into(sess, src_vk: str, tgt_vk: str, add_alias: str) -> bool:
    has_old = sess.run(
        """
        MATCH (z:GiongCay {variety_key: $src})
        OPTIONAL MATCH (z)-->(f:DuKienNongHoc)
        RETURN count(z) AS cnt, count(DISTINCT f) AS fcnt
        """,
        src=src_vk,
    ).single()
    has_tgt = sess.run(
        "MATCH (t:GiongCay {variety_key: $tgt}) RETURN count(t) AS cnt",
        tgt=tgt_vk,
    ).single()
    if not (has_old and has_old["cnt"] == 1 and has_old["fcnt"] == 0 and has_tgt and has_tgt["cnt"] == 1):
        return False
    in_edges = sess.run(
        """
        MATCH (s)-[r]->(z:GiongCay {variety_key: $src})
        WHERE coalesce(s.variety_key, '') <> $tgt
        RETURN elementId(s) AS sid, type(r) AS rtype, properties(r) AS props
        """,
        src=src_vk,
        tgt=tgt_vk,
    ).data()
    out_edges = sess.run(
        """
        MATCH (z:GiongCay {variety_key: $src})-[r]->(d)
        WHERE coalesce(d.variety_key, '') <> $tgt
        RETURN elementId(d) AS did, type(r) AS rtype, properties(r) AS props
        """,
        src=src_vk,
        tgt=tgt_vk,
    ).data()
    for e in in_edges:
        rtype = str(e["rtype"])
        sess.run(
            f"""
            MATCH (s), (t:GiongCay {{variety_key: $tgt}})
            WHERE elementId(s) = $sid
            MERGE (s)-[nr:{rtype}]->(t)
            SET nr += $props
            """,
            sid=e["sid"],
            tgt=tgt_vk,
            props=e["props"] or {},
        )
    for e in out_edges:
        rtype = str(e["rtype"])
        sess.run(
            f"""
            MATCH (t:GiongCay {{variety_key: $tgt}}), (d)
            WHERE elementId(d) = $did
            MERGE (t)-[nr:{rtype}]->(d)
            SET nr += $props
            """,
            did=e["did"],
            tgt=tgt_vk,
            props=e["props"] or {},
        )
    sess.run(
        """
        MATCH (t:GiongCay {variety_key: $tgt})
        SET t.aliases = reduce(acc = [], x IN (coalesce(t.aliases, []) + [$alias]) |
            CASE WHEN x IN acc THEN acc ELSE acc + x END),
            t.cach_goi = reduce(acc = [], x IN (coalesce(t.cach_goi, []) + [$alias]) |
            CASE WHEN x IN acc THEN acc ELSE acc + x END)
        """,
        tgt=tgt_vk,
        alias=add_alias,
    )
    sess.run("MATCH (z:GiongCay {variety_key: $src}) DETACH DELETE z", src=src_vk)
    return True


def main() -> None:
    import os as _archive_os

    if _archive_os.environ.get("WIKICROP_ALLOW_ARCHIVED_SCRIPT") != "1":
        raise RuntimeError(
            "Archived dangerous Neo4j mutator; set WIKICROP_ALLOW_ARCHIVED_SCRIPT=1 to override."
        )
    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        with drv.session(database=settings.neo4j_database) as sess:
            # 1a. Làm sạch Poaceae (bỏ 'Bộ Poaceae', đặt 'họ Lúa' lên đầu)
            poa = sess.run(
                """
                MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:poaceae'})
                WITH t,
                     [x IN ($pref + coalesce(t.aliases, [])) WHERE NOT x IN $bad] AS raw_al,
                     [x IN ($pref + coalesce(t.cach_goi, [])) WHERE NOT x IN $bad] AS raw_cg
                SET t.aliases = reduce(acc = [], x IN raw_al | CASE WHEN x IN acc THEN acc ELSE acc + x END),
                    t.cach_goi = reduce(acc = [], x IN raw_cg | CASE WHEN x IN acc THEN acc ELSE acc + x END)
                RETURN t.taxon_key AS tk, t.aliases AS al, t.cach_goi AS cg
                """,
                pref=FAMILY_VI_ALIASES["phanloaisinhhoc:poaceae"],
                bad=POACEAE_BAD_ALIASES,
            ).single()
            print("1a. Poaceae cleaned:", dict(poa) if poa else None)

            # 1b. Bổ sung alias tiếng Việt cho các họ thực vật khác
            for tk, als in FAMILY_VI_ALIASES.items():
                if tk == "phanloaisinhhoc:poaceae":
                    continue
                res = sess.run(
                    """
                    MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk})
                    SET t.aliases = reduce(acc = [], x IN ($als + coalesce(t.aliases, [])) |
                        CASE WHEN x IN acc THEN acc ELSE acc + x END),
                        t.cach_goi = reduce(acc = [], x IN ($als + coalesce(t.cach_goi, [])) |
                        CASE WHEN x IN acc THEN acc ELSE acc + x END)
                    RETURN t.taxon_key AS tk, t.aliases AS al
                    """,
                    tk=tk,
                    als=als,
                ).single()
                print("1b. Family alias:", dict(res) if res else f"{tk} missing")

            # 1c. Hợp nhất Gramineae (synonym cũ của Poaceae) vào Poaceae nếu tồn tại
            has_gram = sess.run("MATCH (g:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:gramineae'}) RETURN count(g) AS cnt").single()
            if has_gram and has_gram["cnt"] == 1:
                g_in = sess.run(
                    """
                    MATCH (s)-[r]->(g:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:gramineae'})
                    WHERE coalesce(s.taxon_key, '') <> 'phanloaisinhhoc:poaceae'
                    RETURN elementId(s) AS sid, type(r) AS rtype, properties(r) AS props
                    """
                ).data()
                g_out = sess.run(
                    """
                    MATCH (g:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:gramineae'})-[r]->(d)
                    WHERE coalesce(d.taxon_key, '') <> 'phanloaisinhhoc:poaceae'
                    RETURN elementId(d) AS did, type(r) AS rtype, properties(r) AS props
                    """
                ).data()
                for e in g_in:
                    rtype = str(e["rtype"])
                    sess.run(
                        f"""
                        MATCH (s), (t:PhanLoaiSinhHoc {{taxon_key: 'phanloaisinhhoc:poaceae'}})
                        WHERE elementId(s) = $sid
                        MERGE (s)-[nr:{rtype}]->(t)
                        SET nr += $props
                        """,
                        sid=e["sid"],
                        props=e["props"] or {},
                    )
                for e in g_out:
                    rtype = str(e["rtype"])
                    sess.run(
                        f"""
                        MATCH (t:PhanLoaiSinhHoc {{taxon_key: 'phanloaisinhhoc:poaceae'}}), (d)
                        WHERE elementId(d) = $did
                        MERGE (t)-[nr:{rtype}]->(d)
                        SET nr += $props
                        """,
                        did=e["did"],
                        props=e["props"] or {},
                    )
                sess.run("MATCH (g:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:gramineae'}) DETACH DELETE g")
                print(f"1c. Merged Gramineae -> Poaceae (in={len(g_in)}, out={len(g_out)})")

            # 2. Hợp nhất NK66 & NK66 Bt (0-fact) vào ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt
            m1 = _merge_variety_into(sess, "giongcay:nk66", "giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt", "NK66")
            m2 = _merge_variety_into(sess, "giongcay:nk66_bt", "giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt", "NK66 Bt")
            print(f"2. Merged NK66={m1}, NK66 Bt={m2}")

            # 3. Nối phân loại THUOC_PHAN_LOAI cho các :CayTrong rõ họ đang rỗng
            total_linked = 0
            for tk, cks in CROP_TAXON_LINKS.items():
                rows = sess.run(
                    """
                    MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk})
                    MATCH (c:CayTrong)
                    WHERE c.crop_key IN $cks AND NOT (c)-[:THUOC_PHAN_LOAI]->(:PhanLoaiSinhHoc)
                    MERGE (c)-[r:THUOC_PHAN_LOAI]->(t)
                    ON CREATE SET r.source = 'v654_botanical_taxonomy'
                    RETURN c.crop_key AS ck, c.ten AS ten
                    """,
                    tk=tk,
                    cks=cks,
                ).data()
                total_linked += len(rows)
                print(f"3. Linked {len(rows)} crops -> {tk}: {[r['ten'] for r in rows]}")

            # 4. Kiểm định cuối
            orph = sess.run("MATCH (n) WHERE NOT (n)--() AND NOT n:PhienChay RETURN count(n) AS cnt").single()
            bad_rank = sess.run(
                "MATCH (t:PhanLoaiSinhHoc) WHERE t.rank = 'ho' AND any(a IN coalesce(t.cach_goi,[]) WHERE a CONTAINS '(Bộ)' OR a STARTS WITH 'Bộ ') RETURN count(t) AS cnt"
            ).single()
            ho_no_vi = sess.run(
                "MATCH (t:PhanLoaiSinhHoc) WHERE t.rank = 'ho' AND NOT any(a IN coalesce(t.aliases,[]) + coalesce(t.cach_goi,[]) WHERE toLower(a) STARTS WITH 'họ ') RETURN collect(t.ten) AS items"
            ).single()
            c_no_tax = sess.run(
                "MATCH (c:CayTrong) WHERE NOT (c)-[:THUOC_PHAN_LOAI]->(:PhanLoaiSinhHoc) RETURN count(c) AS cnt"
            ).single()
            print(
                "4. Verification:",
                {
                    "ORPHAN_NODES": orph["cnt"] if orph else -1,
                    "BAD_RANK_HO": bad_rank["cnt"] if bad_rank else -1,
                    "HO_NO_VI_REMAINING": ho_no_vi["items"] if ho_no_vi else [],
                    "CAYTRONG_NO_TAXON": c_no_tax["cnt"] if c_no_tax else -1,
                    "TOTAL_NEW_LINKS": total_linked,
                },
            )
    finally:
        drv.close()


if __name__ == "__main__":
    main()
