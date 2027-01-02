"""Vệ sinh tăng trưởng v6.5.6 trên Neo4j AuraDB cho 13 bài viết mới (idempotent, tất định, 0 LLM)."""

from __future__ import annotations

from neo4j import GraphDatabase

from wikicrop_kg.config import settings


def _copy_edge(sess, src_clause: str, dst_clause: str, rtype: str, params: dict, props: dict) -> None:
    sess.run(
        f"""
        MATCH {src_clause}
        MATCH {dst_clause}
        MERGE (s)-[nr:{rtype}]->(d)
        SET nr += $props
        """,
        props=props or {},
        **params,
    )


def _merge_variety_full(sess, src_vk: str, tgt_vk: str, add_alias: str) -> bool:
    exists = sess.run(
        """
        OPTIONAL MATCH (z:GiongCay {variety_key: $src})
        OPTIONAL MATCH (t:GiongCay {variety_key: $tgt})
        RETURN count(z) AS zc, count(t) AS tc
        """,
        src=src_vk,
        tgt=tgt_vk,
    ).single()
    if not (exists and exists["zc"] == 1 and exists["tc"] == 1):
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
        _copy_edge(
            sess,
            "(s) WHERE elementId(s) = $sid",
            "(d:GiongCay {variety_key: $tgt})",
            str(e["rtype"]),
            {"sid": e["sid"], "tgt": tgt_vk},
            e["props"] or {},
        )
    for e in out_edges:
        _copy_edge(
            sess,
            "(s:GiongCay {variety_key: $tgt})",
            "(d) WHERE elementId(d) = $did",
            str(e["rtype"]),
            {"tgt": tgt_vk, "did": e["did"]},
            e["props"] or {},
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


def _merge_concept_full(
    sess, label: str, key_prop: str, src_key: str, tgt_key: str, add_alias: str
) -> bool:
    exists = sess.run(
        f"""
        OPTIONAL MATCH (z:{label} {{{key_prop}: $src}})
        OPTIONAL MATCH (t:{label} {{{key_prop}: $tgt}})
        RETURN count(z) AS zc, count(t) AS tc
        """,
        src=src_key,
        tgt=tgt_key,
    ).single()
    if not (exists and exists["zc"] == 1 and exists["tc"] == 1):
        return False

    in_edges = sess.run(
        f"""
        MATCH (s)-[r]->(z:{label} {{{key_prop}: $src}})
        WHERE coalesce(s.{key_prop}, '') <> $tgt
        RETURN elementId(s) AS sid, type(r) AS rtype, properties(r) AS props
        """,
        src=src_key,
        tgt=tgt_key,
    ).data()
    out_edges = sess.run(
        f"""
        MATCH (z:{label} {{{key_prop}: $src}})-[r]->(d)
        WHERE coalesce(d.{key_prop}, '') <> $tgt
        RETURN elementId(d) AS did, type(r) AS rtype, properties(r) AS props
        """,
        src=src_key,
        tgt=tgt_key,
    ).data()

    for e in in_edges:
        _copy_edge(
            sess,
            "(s) WHERE elementId(s) = $sid",
            f"(d:{label} {{{key_prop}: $tgt}})",
            str(e["rtype"]),
            {"sid": e["sid"], "tgt": tgt_key},
            e["props"] or {},
        )
    for e in out_edges:
        _copy_edge(
            sess,
            f"(s:{label} {{{key_prop}: $tgt}})",
            "(d) WHERE elementId(d) = $did",
            str(e["rtype"]),
            {"tgt": tgt_key, "did": e["did"]},
            e["props"] or {},
        )

    sess.run(
        f"""
        MATCH (t:{label} {{{key_prop}: $tgt}})
        SET t.aliases = reduce(acc = [], x IN (coalesce(t.aliases, []) + [$alias]) |
            CASE WHEN x IN acc THEN acc ELSE acc + x END),
            t.cach_goi = reduce(acc = [], x IN (coalesce(t.cach_goi, []) + [$alias]) |
            CASE WHEN x IN acc THEN acc ELSE acc + x END)
        """,
        tgt=tgt_key,
        alias=add_alias,
    )
    sess.run(f"MATCH (z:{label} {{{key_prop}: $src}}) DETACH DELETE z", src=src_key)
    return True


def _resolve_l18_homonym(sess) -> dict[str, int]:
    """Tách bạch đồng âm `giongcay:l18`: cạnh họ Lạc -> `lac_l18`, cạnh họ Bông -> `bong_vai_l18`."""
    chk = sess.run(
        """
        OPTIONAL MATCH (z:GiongCay {variety_key: 'giongcay:l18'})
        OPTIONAL MATCH (lac:GiongCay {variety_key: 'giongcay:lac_l18'})
        OPTIONAL MATCH (bv:GiongCay {variety_key: 'giongcay:bong_vai_l18'})
        RETURN count(z) AS zc, count(lac) AS lacc, count(bv) AS bvc
        """
    ).single()
    if not (chk and chk["zc"] == 1 and chk["lacc"] == 1 and chk["bvc"] == 1):
        return {"rewired_lac": 0, "rewired_cotton": 0, "deleted": 0}

    rewired_lac = 0
    rewired_cotton = 0

    in_edges = sess.run(
        """
        MATCH (s)-[r]->(z:GiongCay {variety_key: 'giongcay:l18'})
        RETURN elementId(s) AS sid, coalesce(s.variety_key, '') AS svk,
               type(r) AS rtype, properties(r) AS props
        """
    ).data()
    for e in in_edges:
        svk = str(e["svk"] or "")
        rtype = str(e["rtype"])
        is_peanut = svk.startswith("giongcay:lac_")
        tgt_vk = "giongcay:lac_l18" if is_peanut else "giongcay:bong_vai_l18"
        if svk == tgt_vk:
            continue
        _copy_edge(
            sess,
            "(s) WHERE elementId(s) = $sid",
            "(d:GiongCay {variety_key: $tgt})",
            rtype,
            {"sid": e["sid"], "tgt": tgt_vk},
            e["props"] or {},
        )
        if is_peanut:
            rewired_lac += 1
        else:
            rewired_cotton += 1

    out_edges = sess.run(
        """
        MATCH (z:GiongCay {variety_key: 'giongcay:l18'})-[r]->(d)
        RETURN elementId(d) AS did, type(r) AS rtype, properties(r) AS props
        """
    ).data()
    for e in out_edges:
        _copy_edge(
            sess,
            "(s:GiongCay {variety_key: 'giongcay:bong_vai_l18'})",
            "(d) WHERE elementId(d) = $did",
            str(e["rtype"]),
            {"did": e["did"]},
            e["props"] or {},
        )
        rewired_cotton += 1

    sess.run(
        """
        MATCH (f:DuKienNongHoc {fact_id: 'obs:blk:903:002:0'})
        SET f.subject_key = 'giongcay:bong_vai_l18',
            f.subject_name = 'Bông vải L18'
        """
    )
    sess.run("MATCH (z:GiongCay {variety_key: 'giongcay:l18'}) DETACH DELETE z")
    return {"rewired_lac": rewired_lac, "rewired_cotton": rewired_cotton, "deleted": 1}


def main() -> None:
    import os as _archive_os

    if _archive_os.environ.get("WIKICROP_ALLOW_ARCHIVED_SCRIPT") != "1":
        raise RuntimeError(
            "Archived dangerous Neo4j mutator; set WIKICROP_ALLOW_ARCHIVED_SCRIPT=1 to override."
        )
    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        with drv.session(database=settings.neo4j_database) as sess:
            # 1. Tách bạch đồng âm L18 (Lạc L18 vs Bông vải L18)
            l18_res = _resolve_l18_homonym(sess)
            print("1. L18 homonym resolved:", l18_res)

            # 2. Gộp 2 cặp giống Sầu riêng trùng
            merged_chanee = _merge_variety_full(sess, "giongcay:chanee", "giongcay:sau_rieng_chanee", "Chanee")
            merged_monthong = _merge_variety_full(sess, "giongcay:monthong", "giongcay:sau_rieng_monthong", "Monthong")
            sess.run(
                """
                MATCH (f:DuKienNongHoc {fact_id: 'step:blk:889:005:3'})
                SET f.subject_key = 'giongcay:sau_rieng_monthong',
                    f.subject_name = 'Sầu riêng Monthong'
                """
            )
            print(f"2. Merged Chanee={merged_chanee}, Monthong={merged_monthong}")

            # 3. Bổ sung cạnh cha (:CayTrong)-[:BAO_GOM]->(:GiongCay)
            parent_links = [
                ("caytrong:cam", "giongcay:cam_mat_khong_hat"),
                ("caytrong:cam", "giongcay:cam_mat_co_hat"),
                ("caytrong:cam", "giongcay:cam_sanh_ld6"),
                ("caytrong:cam", "giongcay:v2"),
                ("caytrong:sau_rieng", "giongcay:sau_rieng_monthong_thai"),
                ("caytrong:sau_rieng", "giongcay:la_queo"),
                ("caytrong:sau_rieng", "giongcay:dona"),
            ]
            bao_gom_added = 0
            for ck, vk in parent_links:
                res = sess.run(
                    """
                    MATCH (c:CayTrong {crop_key: $ck}), (v:GiongCay {variety_key: $vk})
                    MERGE (c)-[r:BAO_GOM]->(v)
                    ON CREATE SET r.provenance = 'hygiene_v656'
                    RETURN count(r) AS cnt
                    """,
                    ck=ck,
                    vk=vk,
                ).single()
                bao_gom_added += int(res["cnt"] or 0) if res else 0
            print(f"3. Parent BAO_GOM ensured: {bao_gom_added}")

            # 4. Neo lại XEN_CANH_VOI ở u:896:0007 từ Cam Mật -> Cam mật không hạt
            xen_rows = sess.run(
                """
                MATCH (old:GiongCay {variety_key: 'giongcay:cam_mat'})-[r:XEN_CANH_VOI {unit_id: 'u:896:0007'}]->(dst)
                RETURN elementId(dst) AS did, properties(r) AS props
                """
            ).data()
            for xr in xen_rows:
                sess.run(
                    """
                    MATCH (s:GiongCay {variety_key: 'giongcay:cam_mat_khong_hat'}), (d)
                    WHERE elementId(d) = $did
                    MERGE (s)-[nr:XEN_CANH_VOI {unit_id: 'u:896:0007'}]->(d)
                    SET nr += $props
                    """,
                    did=xr["did"],
                    props=xr["props"] or {},
                )
            del_xen = sess.run(
                """
                MATCH (:GiongCay {variety_key: 'giongcay:cam_mat'})-[r:XEN_CANH_VOI {unit_id: 'u:896:0007'}]->()
                DELETE r
                RETURN count(r) AS deleted
                """
            ).single()
            print(f"4. Re-anchored u:896:0007 XEN_CANH_VOI: moved={len(xen_rows)}, deleted_old={del_xen['deleted']}")

            # 5. Đánh dấu is_reference_section = true cho TOÀN BỘ chunk_kind = 'reference_section'
            ref_res = sess.run(
                """
                MATCH (u:DoanVanBan)
                WHERE u.chunk_kind = 'reference_section' AND NOT coalesce(u.is_reference_section, false)
                SET u.is_reference_section = true
                RETURN count(u) AS flagged
                """
            ).single()
            print(f"5. Newly flagged reference_section units: {ref_res['flagged']}")

            # 6. Nối họ thực vật cho 3 cây phụ mới
            tax_links = [
                ("caytrong:chanh_tau", "phanloaisinhhoc:rutaceae"),
                ("caytrong:quyt", "phanloaisinhhoc:rutaceae"),
                ("caytrong:cai_xanh", "phanloaisinhhoc:brassicaceae"),
            ]
            for ck, tk in tax_links:
                sess.run(
                    """
                    MATCH (c:CayTrong {crop_key: $ck}), (t:PhanLoaiSinhHoc {taxon_key: $tk})
                    MERGE (c)-[r:THUOC_PHAN_LOAI]->(t)
                    ON CREATE SET r.provenance = 'hygiene_v656'
                    """,
                    ck=ck,
                    tk=tk,
                )
            print(f"6. Taxon links ensured for {len(tax_links)} crops")

            # 6b. Nối loài Durio graveolens lên chi Durio và gắn nhóm NhomCay cho Chanh Tàu, cải xanh
            sess.run(
                """
                MATCH (g:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:durio'}),
                      (s:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:durio_graveolens'})
                MERGE (g)-[r:BAO_GOM]->(s)
                ON CREATE SET r.provenance = 'hygiene_v656'
                """
            )
            group_links = [
                ("nhomcay:cay_co_mui", "caytrong:chanh_tau"),
                ("nhomcay:cay_an_qua", "caytrong:chanh_tau"),
                ("nhomcay:cay_rau", "caytrong:cai_xanh"),
            ]
            for gk, ck in group_links:
                sess.run(
                    """
                    MATCH (g:NhomCay {key: $gk}), (c:CayTrong {crop_key: $ck})
                    MERGE (g)-[r:BAO_GOM]->(c)
                    ON CREATE SET r.provenance = 'hygiene_v656'
                    """,
                    gk=gk,
                    ck=ck,
                )
            print(f"6b. Linked Durio->Durio graveolens and {len(group_links)} NhomCay->CayTrong links")

            # 6c. Xóa cạnh BAO_GOM sai xuyên cây trồng: Đay -> Chuối Sứ
            del_day_chuoi = sess.run(
                """
                MATCH (:CayTrong {crop_key: 'caytrong:day'})-[r:BAO_GOM]->(:GiongCay {variety_key: 'giongcay:chuoi_su'})
                DELETE r
                RETURN count(r) AS deleted
                """
            ).single()
            print(f"6c. Deleted invalid cross-crop BAO_GOM day->chuoi_su: {del_day_chuoi['deleted']}")

            # 6d. Sửa nhầm phân loại Dừa (Arecaceae) bị gắn nhầm vào Bromeliaceae/Ananas comosus;
            # đảm bảo Khóm nối Ananas comosus và bổ sung alias 'Sầu riêng DONA' / 'Sầu riêng Dona' cho giongcay:dona
            del_dua_brom = sess.run(
                """
                MATCH (:CayTrong {crop_key: 'caytrong:dua'})-[r:THUOC_PHAN_LOAI]->(t:PhanLoaiSinhHoc)
                WHERE t.taxon_key IN ['phanloaisinhhoc:bromeliaceae', 'phanloaisinhhoc:ananas_comosus']
                DELETE r
                RETURN count(r) AS deleted
                """
            ).single()
            sess.run(
                """
                MATCH (c:CayTrong {crop_key: 'caytrong:dua'}), (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:arecaceae'})
                MERGE (c)-[r:THUOC_PHAN_LOAI]->(t)
                ON CREATE SET r.provenance = 'hygiene_v657'
                """
            )
            sess.run(
                """
                MATCH (c:CayTrong {crop_key: 'caytrong:khom'}), (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:ananas_comosus'})
                MERGE (c)-[r:THUOC_PHAN_LOAI]->(t)
                ON CREATE SET r.provenance = 'hygiene_v657'
                """
            )
            sess.run(
                """
                MATCH (v:GiongCay {variety_key: 'giongcay:dona'})
                SET v.aliases = reduce(acc = [], x IN (coalesce(v.aliases, []) + ['Sầu riêng DONA', 'Sầu riêng Dona']) |
                    CASE WHEN x IN acc THEN acc ELSE acc + x END),
                    v.cach_goi = reduce(acc = [], x IN (coalesce(v.cach_goi, []) + ['Sầu riêng DONA', 'Sầu riêng Dona']) |
                    CASE WHEN x IN acc THEN acc ELSE acc + x END)
                """
            )
            print(f"6d. Deleted bad Dừa->Bromeliaceae/Ananas links: {del_dua_brom['deleted']}, ensured Dừa->Arecaceae, Khóm->Ananas, DONA aliases")

            # 6e. Gộp nút tác giả trùng (Viện Lúa ĐBSCL, Viện Lúa ĐBCL -> Viện Lúa Đồng Bằng Sông Cửu Long)
            # và bỏ alias 'Monthong' khỏi giongcay:dona để tách bạch DONA vs Monthong Thái khi so sánh
            m_dbscl = _merge_concept_full(
                sess,
                "TacGiaDonVi",
                "concept_key",
                "tacgiadonvi:vien_lua_dbscl",
                "tacgiadonvi:vien_lua_dong_bang_song_cuu_long",
                "Viện Lúa ĐBSCL",
            )
            m_dbcl = _merge_concept_full(
                sess,
                "TacGiaDonVi",
                "concept_key",
                "tacgiadonvi:vien_lua_dbcl",
                "tacgiadonvi:vien_lua_dong_bang_song_cuu_long",
                "Viện Lúa ĐBCL",
            )
            sess.run(
                """
                MATCH (v:GiongCay {variety_key: 'giongcay:dona'})
                SET v.aliases = [x IN coalesce(v.aliases, []) WHERE toLower(x) <> 'monthong'],
                    v.cach_goi = [x IN coalesce(v.cach_goi, []) WHERE toLower(x) <> 'monthong']
                """
            )
            print(f"6e. Merged Vien Lua ĐBSCL={m_dbscl}, ĐBCL={m_dbcl}; cleaned 'Monthong' alias from DONA")

            # 7. Xác minh toàn vẹn
            ver = sess.run(
                """
                WITH count { (n) } AS total_nodes, count { ()-[r]->() } AS total_edges,
                     count { (:TaiLieuNguon) } AS pages, count { (:DoanVanBan) } AS text_units,
                     count { (:CayTrong) } AS crops, count { (:GiongCay) } AS varieties,
                     count { (:DuKienNongHoc) } AS facts, count { (:CongDong) } AS communities
                OPTIONAL MATCH (o) WHERE NOT (o)--()
                WITH total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities, count(o) AS orphans
                OPTIONAL MATCH (ur:DoanVanBan)
                  WHERE ur.chunk_kind = 'reference_section' AND NOT coalesce(ur.is_reference_section, false)
                WITH total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities, orphans, count(ur) AS unflagged_refs
                OPTIONAL MATCH (dup:GiongCay)
                  WHERE dup.variety_key IN ['giongcay:l18', 'giongcay:chanee', 'giongcay:monthong']
                WITH total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities, orphans, unflagged_refs, count(dup) AS dup_left
                OPTIONAL MATCH (bt:PhanLoaiSinhHoc)
                  WHERE bt.rank = 'ho' AND any(a IN coalesce(bt.aliases, []) WHERE toLower(a) STARTS WITH 'bộ ')
                WITH total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities, orphans, unflagged_refs, dup_left, count(bt) AS bad_rank_ho
                OPTIONAL MATCH (:CayTrong {crop_key: 'caytrong:day'})-[dc:BAO_GOM]->(:GiongCay {variety_key: 'giongcay:chuoi_su'})
                WITH total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities, orphans, unflagged_refs, dup_left, bad_rank_ho, count(dc) AS day_chuoi_cnt
                OPTIONAL MATCH (:CayTrong {crop_key: 'caytrong:dua'})-[db:THUOC_PHAN_LOAI]->(bt2:PhanLoaiSinhHoc)
                  WHERE bt2.taxon_key IN ['phanloaisinhhoc:bromeliaceae', 'phanloaisinhhoc:ananas_comosus']
                WITH total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities, orphans, unflagged_refs, dup_left, bad_rank_ho, day_chuoi_cnt, count(db) AS dua_brom_cnt
                OPTIONAL MATCH (va:TacGiaDonVi)
                  WHERE va.concept_key IN ['tacgiadonvi:vien_lua_dbscl', 'tacgiadonvi:vien_lua_dbcl']
                RETURN total_nodes, total_edges, pages, text_units, crops, varieties, facts, communities,
                       orphans, unflagged_refs, dup_left, bad_rank_ho, day_chuoi_cnt, dua_brom_cnt,
                       count(va) AS vien_lua_dup_cnt
                """
            ).single()
            lac_parents = sess.run(
                """
                MATCH (v:GiongCay)-[r:CO_NGUON_GOC_TU]->(p)
                WHERE v.variety_key IN ['giongcay:lac_l27', 'giongcay:lac_l29']
                RETURN v.variety_key AS vk, p.variety_key AS pk
                ORDER BY vk
                """
            ).data()
            cm_parents = sess.run(
                """
                MATCH (c:CayTrong)-[:BAO_GOM]->(v:GiongCay {variety_key: 'giongcay:cam_mat_khong_hat'})
                RETURN collect(c.ten) AS parents
                """
            ).single()
            xen_check = sess.run(
                """
                MATCH (s)-[r:XEN_CANH_VOI {unit_id: 'u:896:0007'}]->(d)
                RETURN collect(DISTINCT s.variety_key) AS srcs, collect(DISTINCT d.crop_key) AS dsts
                """
            ).single()
            dg_root = sess.run(
                """
                MATCH p = (r:PhanLoaiSinhHoc {ten: 'Plantae'})-[:BAO_GOM*1..6]->(t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:durio_graveolens'})
                RETURN count(p) > 0 AS ok
                """
            ).single()
            new_vars_no_parent = sess.run(
                """
                MATCH (v:GiongCay)-[:MO_TA_TRONG]->(p:TaiLieuNguon)
                WHERE p.page_id IN [888,889,896,897,898,901,902,903,905,906,907,908,909]
                  AND NOT (:CayTrong)-[:BAO_GOM]->(v)
                RETURN count(v) AS cnt
                """
            ).single()
            grp_chk = sess.run(
                """
                MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)
                WHERE c.crop_key IN ['caytrong:chanh_tau', 'caytrong:cai_xanh']
                RETURN c.crop_key AS ck, collect(DISTINCT g.ten) AS groups
                """
            ).data()
            grp_map = {x["ck"]: set(x["groups"]) for x in grp_chk}

            summary = dict(ver)
            summary["lac_l27_l29_parents"] = lac_parents
            summary["cam_mat_khong_hat_parents"] = cm_parents["parents"] if cm_parents else []
            summary["xen_u896_check"] = dict(xen_check) if xen_check else {}
            summary["durio_graveolens_has_root"] = bool(dg_root and dg_root["ok"])
            summary["new_vars_no_parent"] = int(new_vars_no_parent["cnt"] or 0) if new_vars_no_parent else 0
            summary["group_map"] = {k: sorted(v) for k, v in grp_map.items()}
            dona_row = sess.run(
                "MATCH (v:GiongCay {variety_key: 'giongcay:dona'}) RETURN coalesce(v.aliases, []) AS aliases"
            ).single()
            dona_aliases = list(dona_row["aliases"]) if dona_row else []
            vl_deg_row = sess.run(
                "MATCH (x)-[:DUOC_CHON_TAO_BOI]->(a:TacGiaDonVi {concept_key: 'tacgiadonvi:vien_lua_dong_bang_song_cuu_long'}) RETURN count(DISTINCT x) AS deg"
            ).single()
            summary["dona_aliases"] = dona_aliases
            summary["vien_lua_deg"] = int(vl_deg_row["deg"] or 0) if vl_deg_row else 0
            print("7. VERIFY:", summary)

            assert summary["orphans"] == 0, f"Orphan nodes found: {summary['orphans']}"
            assert summary["unflagged_refs"] == 0, f"Unflagged refs found: {summary['unflagged_refs']}"
            assert summary["dup_left"] == 0, f"Duplicate nodes left: {summary['dup_left']}"
            assert summary["bad_rank_ho"] == 0, f"Bad rank ho found: {summary['bad_rank_ho']}"
            assert summary["day_chuoi_cnt"] == 0, f"Invalid day->chuoi_su BAO_GOM left: {summary['day_chuoi_cnt']}"
            assert summary["dua_brom_cnt"] == 0, f"Invalid dua->bromeliaceae/ananas left: {summary['dua_brom_cnt']}"
            assert summary["vien_lua_dup_cnt"] == 0, f"Duplicate Vien Lua authors left: {summary['vien_lua_dup_cnt']}"
            assert "Sầu riêng DONA" in dona_aliases, f"Missing 'Sầu riêng DONA' alias: {dona_aliases}"
            assert not any(a.lower() == "monthong" for a in dona_aliases), f"Stale 'Monthong' alias left on DONA: {dona_aliases}"
            assert not any(
                x["pk"] in {"giongcay:l18", "giongcay:bong_vai_l18"} for x in lac_parents
            ), f"Cross-crop peanut parent found: {lac_parents}"
            assert {"giongcay:lac_l27", "giongcay:lac_l29"} == {
                x["vk"] for x in lac_parents if x["pk"] == "giongcay:lac_l18"
            }, f"Missing lac_l18 parent: {lac_parents}"
            assert "cam" in summary["cam_mat_khong_hat_parents"], "Missing cam parent for cam_mat_khong_hat"
            assert summary["xen_u896_check"].get("srcs") == ["giongcay:cam_mat_khong_hat"], "Bad XEN_CANH_VOI src"
            assert summary["durio_graveolens_has_root"], "Durio graveolens missing path from Plantae"
            assert summary["new_vars_no_parent"] == 0, f"New vars without parent: {summary['new_vars_no_parent']}"
            assert "Cây có múi" in grp_map.get("caytrong:chanh_tau", set()), "Chanh Tàu missing Cây có múi"
            assert "Cây rau" in grp_map.get("caytrong:cai_xanh", set()), "cải xanh missing Cây rau"
            print("ALL_V656_HYGIENE_ASSERTIONS_PASSED")
    finally:
        drv.close()


if __name__ == "__main__":
    main()
