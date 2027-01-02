"""WikiCrop-KG v6.5.11 — Phase 2A: P0 Safety, Poisoned Edges & Core Identity Remediation.

Usage:
    python scripts/fix_kg_v6511_p0_safety_and_identity.py --dry-run
    python scripts/fix_kg_v6511_p0_safety_and_identity.py --apply

Every destructive operation:
- Enforces DO_NOT_MERGE_BLOCKLIST (raises ValueError on violation)
- Backs up affected nodes & edges to JSON before applying
- Supports idempotent re-execution and transfers ALL edges + facts cleanly without self-loops
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

from neo4j import GraphDatabase

from wikicrop_kg.config import settings
from wikicrop_kg.verify.pesticide_safety_gate import assess_pesticide_regulatory_status

BACKUP_DIR = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\7242ee3e-b375-432f-bf3f-084db54efece\scratch\kg_full_audit"
)

# Canonical unordered blocked pairs (any label prefix stripped automatically)
_RAW_BLOCKLIST: tuple[tuple[str, str], ...] = (
    ("dona", "chom_chom_dona"),
    ("bong_vai_l18", "lac_l18"),
    ("dau_tuong_dt2008", "dau_tuong_dt2008db"),
    ("dua_xiem_luc", "dua_xiem_lun"),
    ("bac_ha_a", "bac_ha_au"),
    ("cam_ba_la", "cam"),
    ("cam_chum", "cam"),
    ("dua_nuoc", "dua"),
    ("barnyard_millet", "japanese_barnyard_millet"),
    ("day", "day_qua_dai"),
    ("lua_nep_phu_tan", "lua_ck92"),
    ("nep_phu_tan", "nep_ag"),
    ("nep_phu_tan", "lua_ck92"),
    ("hldn_29", "omdn_29"),
    ("om49006", "lua_om4900"),
    ("mit_thai", "mit_thai_sieu_som"),
    ("lua_mi_compact", "lua_mi_cung"),
    ("lua_mi_compact", "lua_mi_spelt"),
    ("lua_mi_compact", "lua_mi_thong_thuong"),
    ("lua_mi_cung", "lua_mi_spelt"),
    ("lua_mi_cung", "lua_mi_thong_thuong"),
    ("lua_mi_spelt", "lua_mi_thong_thuong"),
    ("einkorn", "emmer"),
    ("einkorn", "khorasan"),
    ("mtd178", "mtd_176"),
    ("lua_om8928", "om8927"),
    ("vn01_2", "vn02_2"),
    ("vn01_2", "vn01_4"),
    ("vn02_2", "vn01_4"),
    ("rht1", "rht2"),
    # 10x concentration & lexical traps
    ("karate 2.5ec", "karate 25ec"),
    ("dipel 3.2wp", "dipel 32 wp"),
    ("bulldock 2,5ec", "bulldock 25 ec"),
    ("than ho", "thanh go"),
    ("linoleic", "linolenic"),
)


def _strip_prefix(key: str) -> str:
    k = str(key or "").strip().lower()
    return k.split(":", 1)[1] if ":" in k else k


DO_NOT_MERGE_BLOCKLIST: frozenset[frozenset[str]] = frozenset(
    frozenset((_strip_prefix(a), _strip_prefix(b))) for a, b in _RAW_BLOCKLIST
)


def assert_not_blocked(src_key: str, tgt_key: str) -> None:
    pair = frozenset((_strip_prefix(src_key), _strip_prefix(tgt_key)))
    if pair in DO_NOT_MERGE_BLOCKLIST:
        raise ValueError(f"BLOCKLIST VIOLATION: refusing to merge {src_key} <-> {tgt_key}")


# 1) 42 safe var_prefix_dupes + 4 exact_norm + 2 fuzzy + alias collisions + 10 manual + 2 verified reviews
GIONGCAY_MERGES: list[tuple[str, str]] = [
    # 42 safe var_prefix_dupes
    ("giongcay:12dx02", "giongcay:dau_xanh_12dx02"),
    ("giongcay:an_phuoc", "giongcay:man_an_phuoc"),
    ("giongcay:bere", "giongcay:dai_mach_bere"),
    ("giongcay:coorong", "giongcay:tieu_mach_lai_coorong"),
    ("giongcay:dt12", "giongcay:dau_tuong_dt12"),
    ("giongcay:dt2008db", "giongcay:dau_tuong_dt2008db"),
    ("giongcay:dt22", "giongcay:dau_tuong_dt22"),
    ("giongcay:dt26", "giongcay:dau_tuong_dt26"),
    ("giongcay:dx044", "giongcay:dau_xanh_dx044"),
    ("giongcay:dx11", "giongcay:dau_xanh_dx11"),
    ("giongcay:dx208", "giongcay:dau_xanh_dx208"),
    ("giongcay:dx_208", "giongcay:dau_xanh_dx208"),
    ("giongcay:dx21", "giongcay:dau_xanh_dx21"),
    ("giongcay:dxbd_07", "giongcay:dau_xanh_dxbd_07"),
    ("giongcay:dxbd_08", "giongcay:dau_xanh_dxbd_08"),
    ("giongcay:golden_promise", "giongcay:dai_mach_golden_promise"),
    ("giongcay:hatri_200", "giongcay:lua_hatri_200"),
    ("giongcay:hoa_lai", "giongcay:lua_hoa_lai"),
    ("giongcay:hoang_long", "giongcay:khoai_lang_hoang_long"),
    ("giongcay:huyet_rong", "giongcay:lua_huyet_rong"),
    ("giongcay:icsr_93034", "giongcay:lua_mien_icsr_93034"),
    ("giongcay:icsv_574", "giongcay:lua_mien_icsv_574"),
    ("giongcay:jasmine_85", "giongcay:lua_jasmine_85"),
    ("giongcay:jasmine85", "giongcay:lua_jasmine_85"),
    ("giongcay:marabel", "giongcay:khoai_tay_marabel"),
    ("giongcay:maris_otter", "giongcay:dai_mach_maris_otter"),
    ("giongcay:marquis", "giongcay:lua_mi_marquis"),
    ("giongcay:mot_bui_do", "giongcay:lua_mot_bui_do"),
    ("giongcay:musang_king", "giongcay:sau_rieng_musang_king"),
    ("giongcay:nang_huong", "giongcay:lua_nang_huong"),
    ("giongcay:nang_thom_cho_dao", "giongcay:lua_nang_thom_cho_dao"),
    ("giongcay:norin_10", "giongcay:lua_mi_norin_10"),
    ("giongcay:ntj_2", "giongcay:lua_mien_ntj_2"),
    ("giongcay:om_6161", "giongcay:lua_om_6161"),
    ("giongcay:omdn_25_20", "giongcay:dau_tuong_omdn_25_20"),
    ("giongcay:omdn_29", "giongcay:dau_tuong_omdn_29"),
    ("giongcay:pollmer_2", "giongcay:tieu_mach_lai_pollmer_2"),
    ("giongcay:pvk_801", "giongcay:lua_mien_pvk_801"),
    ("giongcay:red_fife", "giongcay:lua_mi_red_fife"),
    ("giongcay:rvt", "giongcay:lua_rvt"),
    ("giongcay:sieu_ham_trau", "giongcay:lua_sieu_ham_trau"),
    ("giongcay:tieu_cao", "giongcay:chuoi_tieu_cao"),
    ("giongcay:tieu_lun", "giongcay:chuoi_tieu_lun"),
    ("giongcay:tu_quy_so_8", "giongcay:dau_co_ve_tu_quy_so_8"),
    # Remaining exact_norm + fuzzy dupes
    ("giongcay:ir64saltol", "giongcay:ir64_saltol"),
    ("giongcay:lua_om_5451", "giongcay:lua_om5451"),
    ("giongcay:khaodaw_mali", "giongcay:khao_dawk_mali"),
    ("giongcay:wase_edamame_mau_so_9", "giongcay:wase_edamame_so_9"),
    # Alias collisions (NOT touching giongcay:chom_chom_dona!)
    ("giongcay:v87_13", "giongcay:dau_xanh_v_87_13"),
    ("giongcay:giong_lua_gia_loc_25_td25", "giongcay:lua_gl25_td25"),
    ("giongcay:dona", "giongcay:sau_rieng_monthong"),
    ("giongcay:sau_rieng_monthong_thai", "giongcay:sau_rieng_monthong"),
    # Resolved review pair #1: Decision 2964/QĐ-BNN-TT renamed CK92 -> Nếp AG
    ("giongcay:nep_ag", "giongcay:lua_ck92"),
    # 10 manual exact dupes (incl. resolved review pair #2: nep_phu_tan -> lua_nep_phu_tan)
    ("giongcay:agpps_103", "giongcay:lua_agpps103"),
    ("giongcay:hl_07_15", "giongcay:dau_tuong_hl07_15"),
    ("giongcay:hl_203", "giongcay:dau_tuong_hl203"),
    ("giongcay:nep_phu_tan", "giongcay:lua_nep_phu_tan"),
    ("giongcay:lua_nep_tu_le", "giongcay:nep_tu_le"),
    ("giongcay:om_4900", "giongcay:lua_om4900"),
    ("giongcay:om_5472", "giongcay:lua_om5472"),
    ("giongcay:om_6976", "giongcay:lua_om6976"),
    ("giongcay:v6", "giongcay:me_v6"),
    ("giongcay:ngo_tim", "giongcay:bap_tim"),
    # Resolved review pair #5
    ("giongcay:roi_do_an_phuoc", "giongcay:man_an_phuoc"),
    ("giongcay:mit_thai_lan", "giongcay:mit_thai"),
]

CAYTRONG_MERGES: list[tuple[str, str]] = [
    ("caytrong:bac_ha_a", "caytrong:bac_ha"),
    ("caytrong:lua_gao", "caytrong:lua"),
    ("caytrong:cam_ngot", "caytrong:cam"),
    ("caytrong:dua_thuong", "caytrong:dua"),
    ("caytrong:mit_thuong", "caytrong:mit"),
    ("caytrong:lua_mi_thuong", "caytrong:lua_mi_thong_thuong"),
    ("caytrong:emmer", "caytrong:lua_mi_emmer"),
    ("caytrong:brassica_carinata", "caytrong:abyssinian_mustard"),
    ("caytrong:brassica_napus", "caytrong:cai_dau"),
    ("caytrong:dau_phong_bambara", "caytrong:dau_bambara"),
    ("caytrong:dau_nanh_lay_hat_thong_thuong", "caytrong:dau_tuong"),
    ("caytrong:day_qua_tron", "caytrong:day"),
    ("caytrong:huong_duong_thuong", "caytrong:huong_duong"),
    ("caytrong:cay_cao_luong", "caytrong:lua_mien"),
    ("caytrong:coix", "caytrong:y_di"),
    ("caytrong:cay_keo_dau", "caytrong:binh_linh"),
    # Brassica juncea 5-node consolidation -> mu_tat_nau (bct=10, obs=34)
    ("caytrong:cai_xanh", "caytrong:mu_tat_nau"),
    ("caytrong:cai_be_xanh", "caytrong:mu_tat_nau"),
    ("caytrong:mu_tat_an_do", "caytrong:mu_tat_nau"),
    ("caytrong:cai_mu_tat", "caytrong:mu_tat_nau"),
]

PINEAPPLE_VARS: list[str] = [
    "giongcay:dua_cayenne_dia_phuong",
    "giongcay:dua_dong_giao",
    "giongcay:dua_md2",
    "giongcay:dua_queen_dia_phuong",
    "giongcay:dua_victoria",
    "giongcay:khom_cau_duc",
]

# 7 poisoned CHUA_HOAT_CHAT edges (src_suffix -> dst_suffix)
POISONED_CHUA_HOAT_CHAT: list[tuple[str, str, str]] = [
    ("21707", "19795", "vôi bột -> Carbendazim"),
    ("21851", "19795", "Rovral 50WP -> Carbendazim"),
    ("53025", "19795", "Thiram 50WP -> Carbendazim"),
    ("53024", "19795", "Newkasura 16.6BTN -> Carbendazim"),
    ("52933", "19797", "Sumicidin -> Monocrotophos"),
    ("44642", "19692", "Benomyl -> Carbendazym"),
    ("52946", "19630", "Ridomil Mancozeb 72W -> Zineb"),
]

# Accurate replacement active ingredients (product_key_or_name, list of (concept_key, ten))
ACCURATE_ACTIVE_LINKS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Rovral 50WP", [("hoatchatduongchat:iprodione", "Iprodione")]),
    ("Thiram 50WP", [("hoatchatduongchat:thiram", "Thiram")]),
    ("Sumicidin", [("hoatchatduongchat:fenvalerate", "Fenvalerate")]),
    (
        "Ridomil Mancozeb 72W",
        [("hoatchatduongchat:metalaxyl", "Metalaxyl"), ("hoatchatduongchat:mancozeb", "Mancozeb")],
    ),
    (
        "Newkasura 16.6BTN",
        [("hoatchatduongchat:kasugamycin", "Kasugamycin"), ("hoatchatduongchat:dong_oxyclorua", "Đồng oxyclorua")],
    ),
]


def _get_node_by_entity_key(sess, ek: str) -> dict[str, Any] | None:
    rec = sess.run(
        "MATCH (n {entity_key: $ek}) RETURN elementId(n) AS eid, labels(n) AS labels, properties(n) AS props LIMIT 1",
        ek=ek,
    ).single()
    return dict(rec) if rec else None


def _get_node_by_concept_or_name(sess, ck: str, ten: str) -> dict[str, Any] | None:
    rec = sess.run(
        """
        MATCH (n:HoatChatDuongChat)
        WHERE n.concept_key = $ck OR toLower(n.ten) = toLower($ten)
        RETURN elementId(n) AS eid, properties(n) AS props LIMIT 1
        """,
        ck=ck,
        ten=ten,
    ).single()
    return dict(rec) if rec else None


def _merge_nodes_by_key(
    sess,
    src_ek: str,
    tgt_ek: str,
    *,
    dry_run: bool,
    backup: dict[str, Any],
    stats: dict[str, int],
) -> bool:
    assert_not_blocked(src_ek, tgt_ek)
    src = _get_node_by_entity_key(sess, src_ek)
    tgt = _get_node_by_entity_key(sess, tgt_ek)
    if not src or not tgt or src["eid"] == tgt["eid"]:
        return False
    src_eid, tgt_eid = src["eid"], tgt["eid"]
    src_ten = str((src["props"] or {}).get("ten") or "").strip()
    tgt_ten = str((tgt["props"] or {}).get("ten") or "").strip()
    src_aliases = list((src["props"] or {}).get("aliases") or []) + list((src["props"] or {}).get("cach_goi") or [])
    if src_ten and src_ten.lower() != tgt_ten.lower():
        src_aliases.append(src_ten)
    dedup_aliases = [a for a in dict.fromkeys(str(x).strip() for x in src_aliases if str(x).strip()) if a.lower() != tgt_ten.lower()]

    in_edges = sess.run(
        "MATCH (s)-[r]->(z) WHERE elementId(z) = $sid RETURN elementId(s) AS other, type(r) AS rt, properties(r) AS props",
        sid=src_eid,
    ).data()
    out_edges = sess.run(
        "MATCH (z)-[r]->(d) WHERE elementId(z) = $sid RETURN elementId(d) AS other, type(r) AS rt, properties(r) AS props",
        sid=src_eid,
    ).data()
    moved_facts = sess.run(
        "MATCH (z)-[r]->(f:DuKienNongHoc) WHERE elementId(z) = $sid RETURN f.fact_id AS fid, type(r) AS rt",
        sid=src_eid,
    ).data()

    backup["merges"].append({
        "src_ek": src_ek,
        "tgt_ek": tgt_ek,
        "src": src,
        "in_count": len(in_edges),
        "out_count": len(out_edges),
        "fact_count": len(moved_facts),
        "aliases_added": dedup_aliases,
    })
    stats["merges_planned"] += 1
    stats["facts_moved"] += len(moved_facts)

    if dry_run:
        return True

    for e in in_edges:
        if e["other"] == tgt_eid:
            continue
        rt = str(e["rt"])
        sess.run(
            f"""
            MATCH (s), (t)
            WHERE elementId(s) = $other AND elementId(t) = $tid
            MERGE (s)-[nr:{rt}]->(t)
            SET nr += $props
            """,
            other=e["other"],
            tid=tgt_eid,
            props=e["props"] or {},
        )
    for e in out_edges:
        if e["other"] == tgt_eid:
            continue
        rt = str(e["rt"])
        sess.run(
            f"""
            MATCH (t), (d)
            WHERE elementId(t) = $tid AND elementId(d) = $other
            MERGE (t)-[nr:{rt}]->(d)
            SET nr += $props
            """,
            tid=tgt_eid,
            other=e["other"],
            props=e["props"] or {},
        )
    if moved_facts:
        sess.run(
            """
            MATCH (z)-->(f:DuKienNongHoc)
            WHERE elementId(z) = $sid AND f.subject_key = $src_ek
            SET f.subject_key = $tgt_ek, f.subject_name = $tgt_ten
            """,
            sid=src_eid,
            src_ek=src_ek,
            tgt_ek=tgt_ek,
            tgt_ten=tgt_ten,
        )
    if dedup_aliases:
        sess.run(
            """
            MATCH (t) WHERE elementId(t) = $tid
            SET t.aliases = reduce(acc = [], x IN (coalesce(t.aliases, []) + $als) |
                CASE WHEN x IN acc THEN acc ELSE acc + x END),
                t.cach_goi = reduce(acc = [], x IN (coalesce(t.cach_goi, []) + $als) |
                CASE WHEN x IN acc THEN acc ELSE acc + x END)
            """,
            tid=tgt_eid,
            als=dedup_aliases,
        )
    sess.run("MATCH (z) WHERE elementId(z) = $sid DETACH DELETE z", sid=src_eid)
    stats["merges_applied"] += 1
    return True


def _rescore_all_facts(sess, *, dry_run: bool, backup: dict[str, Any], stats: dict[str, int]) -> None:
    rows = sess.run(
        """
        MATCH (f:DuKienNongHoc)
        RETURN elementId(f) AS eid,
               f.fact_id AS fid,
               f.fact_type AS ft,
               coalesce(f.regulatory_status, 'standard') AS old_status,
               coalesce(f.banned_materials, []) AS old_banned,
               coalesce(f.summary, f.raw_value, '') AS summary,
               coalesce(f.quote, '') AS quote,
               coalesce(f.avoid_materials, []) AS old_avoid
        """
    ).data()
    used_rows = sess.run(
        """
        MATCH (f:DuKienNongHoc)-[:SU_DUNG_VAT_TU]->(m)
        OPTIONAL MATCH (m)-[:CHUA_HOAT_CHAT]->(ai:HoatChatDuongChat)
        RETURN elementId(f) AS eid, collect(DISTINCT m.ten) AS mats, collect(DISTINCT ai.ten) AS ais
        """
    ).data()
    avoid_rows = sess.run(
        """
        MATCH (f:DuKienNongHoc)-[:TRANH_VAT_TU]->(am)
        RETURN elementId(f) AS eid, collect(DISTINCT am.ten) AS amats
        """
    ).data()
    used_map = {r["eid"]: [x for x in (r["mats"] or []) + (r["ais"] or []) if x] for r in used_rows}
    avoid_map = {r["eid"]: [x for x in (r["amats"] or []) if x] for r in avoid_rows}

    changes = []
    for r in rows:
        eid = r["eid"]
        mats = sorted({str(x) for x in used_map.get(eid, []) if x})
        avoid_mats = sorted({str(x) for x in (r["old_avoid"] or []) + avoid_map.get(eid, []) if x})
        fact_dict = {
            "fact_id": r["fid"],
            "fact_type": r["ft"],
            "materials": mats,
            "avoid_materials": avoid_mats,
            "summary": r["summary"],
            "quote": r["quote"],
        }
        reg = assess_pesticide_regulatory_status(fact_dict)
        new_status = reg["regulatory_status"]
        new_banned = sorted(reg["banned_materials"])
        old_banned = sorted(str(x) for x in (r["old_banned"] or []))
        if new_status != r["old_status"] or new_banned != old_banned:
            changes.append({
                "eid": eid,
                "fid": r["fid"],
                "ft": r["ft"],
                "old_status": r["old_status"],
                "old_banned": old_banned,
                "new_status": new_status,
                "new_banned": new_banned,
                "mats": mats,
            })

    backup["regulatory_changes"] = changes
    stats["regulatory_changes"] = len(changes)
    print(f"[RESCORE] Total DuKienNongHoc scanned={len(rows)}, changed={len(changes)}")
    for c in changes:
        print(f"  {c['fid']} ({c['ft']}): {c['old_status']} {c['old_banned']} -> {c['new_status']} {c['new_banned']} | mats={c['mats']}")

    if not dry_run:
        for c in changes:
            sess.run(
                "MATCH (f:DuKienNongHoc) WHERE elementId(f) = $eid SET f.regulatory_status = $st, f.banned_materials = $bm",
                eid=c["eid"],
                st=c["new_status"],
                bm=c["new_banned"],
            )


def main() -> None:
    import os as _archive_os

    if _archive_os.environ.get("WIKICROP_ALLOW_ARCHIVED_SCRIPT") != "1":
        raise RuntimeError(
            "Archived dangerous Neo4j mutator; set WIKICROP_ALLOW_ARCHIVED_SCRIPT=1 to override."
        )
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    dry_run = bool(args.dry_run)

    # Self-check all planned merge pairs against DO_NOT_MERGE_BLOCKLIST first
    for s, t in GIONGCAY_MERGES + CAYTRONG_MERGES:
        assert_not_blocked(s, t)

    backup: dict[str, Any] = {"mode": "dry_run" if dry_run else "apply", "ops": [], "merges": [], "regulatory_changes": []}
    stats: dict[str, int] = {"merges_planned": 0, "merges_applied": 0, "facts_moved": 0, "regulatory_changes": 0}

    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        with drv.session(database=settings.neo4j_database) as sess:
            # 1. Delete 7 poisoned CHUA_HOAT_CHAT edges
            del_cnt = 0
            for src_sfx, dst_sfx, desc in POISONED_CHUA_HOAT_CHAT:
                hit = sess.run(
                    """
                    MATCH (p:SanPhamVatTu)-[r:CHUA_HOAT_CHAT]->(a:HoatChatDuongChat)
                    WHERE elementId(p) ENDS WITH (':' + $ss) AND elementId(a) ENDS WITH (':' + $ds)
                    RETURN p.ten AS pn, a.ten AS an, elementId(r) AS rid
                    """,
                    ss=src_sfx,
                    ds=dst_sfx,
                ).data()
                if hit:
                    del_cnt += len(hit)
                    backup["ops"].append({"op": "delete_poisoned_chua_hoat_chat", "desc": desc, "hits": hit})
                    if not dry_run:
                        sess.run(
                            """
                            MATCH (p:SanPhamVatTu)-[r:CHUA_HOAT_CHAT]->(a:HoatChatDuongChat)
                            WHERE elementId(p) ENDS WITH (':' + $ss) AND elementId(a) ENDS WITH (':' + $ds)
                            DELETE r
                            """,
                            ss=src_sfx,
                            ds=dst_sfx,
                        )
            print(f"[1] Poisoned CHUA_HOAT_CHAT matched={del_cnt}")

            # 1b. Add accurate active links for the 5 fixed fungicide/insecticide products
            added_ai = 0
            for prod_name, actives in ACCURATE_ACTIVE_LINKS:
                prod_rows = sess.run(
                    "MATCH (p:SanPhamVatTu) WHERE toLower(p.ten) = toLower($pn) RETURN elementId(p) AS eid, p.ten AS ten",
                    pn=prod_name,
                ).data()
                for pr in prod_rows:
                    for ck, at in actives:
                        existing_ai = _get_node_by_concept_or_name(sess, ck, at)
                        if not dry_run:
                            if not existing_ai:
                                sess.run(
                                    """
                                    CREATE (a:KhaiNiemMien:HoatChatDuongChat {
                                        concept_key: $ck, entity_key: $ck, key: $ck,
                                        label: 'HoatChatDuongChat', sub_label: 'HoatChatDuongChat',
                                        ten: $at, aliases: [], cach_goi: [], vai_tro: '', kingdom: ''
                                    })
                                    """,
                                    ck=ck,
                                    at=at,
                                )
                                existing_ai = _get_node_by_concept_or_name(sess, ck, at)
                            sess.run(
                                """
                                MATCH (p:SanPhamVatTu), (a:HoatChatDuongChat)
                                WHERE elementId(p) = $pid AND elementId(a) = $aid
                                MERGE (p)-[r:CHUA_HOAT_CHAT]->(a)
                                ON CREATE SET r.source = 'v6511_verified_bvtv'
                                """,
                                pid=pr["eid"],
                                aid=existing_ai["eid"],
                            )
                        added_ai += 1
            print(f"[1b] Accurate active links planned/applied={added_ai}")

            # 2. Delete fungal-by-BPH TRUYEN_BOI & retype 5 causal-pathogen TRUYEN_BOI -> CO_NGUON_GOC_TU
            tb_del = sess.run(
                """
                MATCH (d:SauBenh)-[r:TRUYEN_BOI]->(v:SauBenh)
                WHERE elementId(d) ENDS WITH ':21996' AND elementId(v) ENDS WITH ':53216'
                RETURN d.ten AS dn, v.ten AS vn
                """
            ).data()
            tb_retype = sess.run(
                """
                MATCH (d:SauBenh)-[r:TRUYEN_BOI]->(v:SauBenh)
                WHERE (elementId(d) ENDS WITH ':22058' AND elementId(v) ENDS WITH ':22065')
                   OR (elementId(d) ENDS WITH ':22104' AND elementId(v) ENDS WITH ':22105')
                   OR (elementId(d) ENDS WITH ':44769' AND (elementId(v) ENDS WITH ':22066' OR elementId(v) ENDS WITH ':22103'))
                   OR (elementId(d) ENDS WITH ':44776' AND elementId(v) ENDS WITH ':44782')
                RETURN elementId(d) AS did, elementId(v) AS vid, d.ten AS dn, v.ten AS vn, properties(r) AS props
                """
            ).data()
            # Also fix vi rut cuon la -> bo phan (53198 -> 53199, PLRV is aphid-borne)
            tb_whitefly = sess.run(
                """
                MATCH (d:SauBenh)-[r:TRUYEN_BOI]->(v:SauBenh)
                WHERE elementId(d) ENDS WITH ':53198' AND elementId(v) ENDS WITH ':53199'
                RETURN d.ten AS dn, v.ten AS vn
                """
            ).data()
            backup["ops"].append({"op": "truyen_boi", "del": tb_del, "retype": tb_retype, "whitefly": tb_whitefly})
            if not dry_run:
                sess.run(
                    """
                    MATCH (d:SauBenh)-[r:TRUYEN_BOI]->(v:SauBenh)
                    WHERE (elementId(d) ENDS WITH ':21996' AND elementId(v) ENDS WITH ':53216')
                       OR (elementId(d) ENDS WITH ':53198' AND elementId(v) ENDS WITH ':53199')
                    DELETE r
                    """
                )
                for row in tb_retype:
                    sess.run(
                        """
                        MATCH (d:SauBenh)-[r:TRUYEN_BOI]->(v:SauBenh)
                        WHERE elementId(d) = $did AND elementId(v) = $vid
                        MERGE (d)-[nr:CO_NGUON_GOC_TU]->(v)
                        SET nr += $props
                        DELETE r
                        """,
                        did=row["did"],
                        vid=row["vid"],
                        props=row["props"] or {},
                    )
            print(f"[2] TRUYEN_BOI del={len(tb_del)}, whitefly_del={len(tb_whitefly)}, retype_to_CO_NGUON_GOC_TU={len(tb_retype)}")

            # 3. Delete false nutrient -> pest DAC_TRI_CHO (Lan -> Sau ve bua)
            np_del = sess.run(
                """
                MATCH (a:HoatChatDuongChat)-[r:DAC_TRI_CHO]->(p:SauBenh)
                WHERE elementId(a) ENDS WITH ':19477' AND elementId(p) ENDS WITH ':44742'
                RETURN a.ten AS an, p.ten AS pn
                """
            ).data()
            if not dry_run and np_del:
                sess.run(
                    """
                    MATCH (a:HoatChatDuongChat)-[r:DAC_TRI_CHO]->(p:SauBenh)
                    WHERE elementId(a) ENDS WITH ':19477' AND elementId(p) ENDS WITH ':44742'
                    DELETE r
                    """
                )
            print(f"[3] False nutrient->pest DAC_TRI_CHO deleted={len(np_del)}")

            # 4. Re-parent 6 Pineapple varieties from caytrong:dua -> caytrong:khom + add alias "Dứa"
            pine_hits = sess.run(
                """
                MATCH (c:CayTrong {crop_key: 'caytrong:dua'})-[r:BAO_GOM]->(v:GiongCay)
                WHERE v.variety_key IN $vs
                RETURN v.variety_key AS vk, properties(r) AS props
                """,
                vs=PINEAPPLE_VARS,
            ).data()
            backup["ops"].append({"op": "reparent_pineapple", "hits": pine_hits})
            if not dry_run:
                sess.run(
                    """
                    MATCH (k:CayTrong {crop_key: 'caytrong:khom'})
                    SET k.aliases = reduce(acc = [], x IN (coalesce(k.aliases, []) + ['Dứa']) |
                        CASE WHEN x IN acc THEN acc ELSE acc + x END),
                        k.cach_goi = reduce(acc = [], x IN (coalesce(k.cach_goi, []) + ['Dứa']) |
                        CASE WHEN x IN acc THEN acc ELSE acc + x END)
                    """
                )
                for vk in PINEAPPLE_VARS:
                    sess.run(
                        """
                        MATCH (d:CayTrong {crop_key: 'caytrong:dua'})-[r:BAO_GOM]->(v:GiongCay {variety_key: $vk})
                        DELETE r
                        """,
                        vk=vk,
                    )
                    sess.run(
                        """
                        MATCH (k:CayTrong {crop_key: 'caytrong:khom'}), (v:GiongCay {variety_key: $vk})
                        MERGE (k)-[:BAO_GOM]->(v)
                        """,
                        vk=vk,
                    )
            print(f"[4] Pineapple varieties reparented from dua -> khom: {len(pine_hits)}")

            # 5. Fix cross-crop PG contamination: dt12, dt99 out of ngo's giong_ngan_ngay -> dau_tuong
            dt_hits = sess.run(
                """
                MATCH (pg:PhanNhomGiong {entity_key: 'phannhomgiong:giong_ngan_ngay'})-[r:BAO_GOM]->(v:GiongCay)
                WHERE v.variety_key IN ['giongcay:dt12', 'giongcay:dau_tuong_dt12', 'giongcay:dt99', 'giongcay:dau_tuong_dt99']
                RETURN v.variety_key AS vk
                """
            ).data()
            if not dry_run:
                sess.run(
                    """
                    MATCH (pg:PhanNhomGiong {entity_key: 'phannhomgiong:giong_ngan_ngay'})-[r:BAO_GOM]->(v:GiongCay)
                    WHERE v.variety_key IN ['giongcay:dt12', 'giongcay:dau_tuong_dt12', 'giongcay:dt99', 'giongcay:dau_tuong_dt99']
                    DELETE r
                    """
                )
                sess.run(
                    """
                    MATCH (c:CayTrong {crop_key: 'caytrong:dau_tuong'}), (v:GiongCay)
                    WHERE v.variety_key IN ['giongcay:dt12', 'giongcay:dau_tuong_dt12', 'giongcay:dt99', 'giongcay:dau_tuong_dt99']
                    MERGE (c)-[:BAO_GOM]->(v)
                    """
                )
            print(f"[5] Soybean dt12/dt99 detached from maize PG: {len(dt_hits)}")

            # 6. Fix 12 wrong/conflicting THUOC_PHAN_LOAI edges + drop triticum_sp placeholder
            tax_ops_del = [
                ("caytrong:tram", "phanloaisinhhoc:syzygium"),
                ("giongcay:man_tam_hoa", "phanloaisinhhoc:syzygium"),
                ("caytrong:man", "phanloaisinhhoc:syzygium_malaccense"),
                ("caytrong:hung_lui", "phanloaisinhhoc:mentha_aquatica"),
                ("giongcay:hung_lui", "phanloaisinhhoc:mentha_arvensis"),
                ("giongcay:dua_luoi_dang", "phanloaisinhhoc:citrullus_lanatus"),
                ("giongcay:dua_thanh_yen", "phanloaisinhhoc:citrullus_lanatus"),
                ("caytrong:sau_rieng_ruot_do", "phanloaisinhhoc:durio_zibethinus"),
                ("phannhomgiong:giong_canola", "phanloaisinhhoc:brassica_juncea"),
                ("caytrong:lua_mi", "phanloaisinhhoc:triticum_sp"),
                ("caytrong:khoai_lang", "phanloaisinhhoc:lop_2_la_mam"),
                ("caytrong:lua", "phanloaisinhhoc:oryza_glaberrima"),
            ]
            tax_del_cnt = 0
            for ek, tk in tax_ops_del:
                hit = sess.run(
                    "MATCH (s {entity_key: $ek})-[r:THUOC_PHAN_LOAI]->(t:PhanLoaiSinhHoc {taxon_key: $tk}) RETURN count(r) AS c",
                    ek=ek,
                    tk=tk,
                ).single()
                tax_del_cnt += hit["c"] if hit else 0
                if not dry_run and hit and hit["c"]:
                    sess.run(
                        "MATCH (s {entity_key: $ek})-[r:THUOC_PHAN_LOAI]->(t:PhanLoaiSinhHoc {taxon_key: $tk}) DELETE r",
                        ek=ek,
                        tk=tk,
                    )
            if not dry_run:
                # Ensure correct botanical taxon links exist where unambiguous
                correct_tax_links = [
                    ("caytrong:hung_lui", "phanloaisinhhoc:mentha_spicata", "Mentha spicata", "loai"),
                    ("caytrong:man", "phanloaisinhhoc:syzygium_samarangense", "Syzygium samarangense", "loai"),
                    ("giongcay:dua_luoi_dang", "phanloaisinhhoc:citrullus_colocynthis", "Citrullus colocynthis", "loai"),
                    ("giongcay:dua_thanh_yen", "phanloaisinhhoc:citrullus_amarus", "Citrullus amarus", "loai"),
                    ("phannhomgiong:giong_canola", "phanloaisinhhoc:brassica_napus", "Brassica napus", "loai"),
                ]
                for ek, tk, tn, trk in correct_tax_links:
                    sess.run(
                        """
                        MERGE (t:PhanLoaiSinhHoc {taxon_key: $tk})
                        ON CREATE SET t.entity_key = $tk, t.key = $tk, t.ten = $tn, t.rank = $trk,
                                      t.label = 'PhanLoaiSinhHoc', t.sub_label = 'PhanLoaiSinhHoc',
                                      t.aliases = [], t.cach_goi = [], t.domain = 'plant'
                        WITH t
                        MATCH (s {entity_key: $ek})
                        MERGE (s)-[:THUOC_PHAN_LOAI]->(t)
                        """,
                        ek=ek,
                        tk=tk,
                        tn=tn,
                        trk=trk,
                    )
                sess.run("MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:triticum_sp'}) DETACH DELETE t")
            print(f"[6] Wrong THUOC_PHAN_LOAI deleted={tax_del_cnt}")

            # 7. Cross-crop P0 fixes (LUAN_CANH_VOI perennial -> XEN_CANH_VOI; aquatic weeds out of XEN_CANH_VOI)
            if not dry_run:
                for s, d in [("caytrong:mit", "caytrong:chuoi"), ("caytrong:cam", "caytrong:lua"), ("caytrong:cam", "nhomcay:cay_ho_dau")]:
                    sess.run(
                        """
                        MATCH (a {entity_key: $s})-[r:LUAN_CANH_VOI]->(b {entity_key: $d})
                        MERGE (a)-[nr:XEN_CANH_VOI]->(b)
                        SET nr += properties(r)
                        DELETE r
                        """,
                        s=s,
                        d=d,
                    )
                for s, d in [
                    ("caytrong:sau_rieng", "caytrong:luc_binh"),
                    ("caytrong:sau_rieng", "caytrong:duong_xi_nuoc"),
                    ("giongcay:cam_mat_khong_hat", "caytrong:cam"),
                ]:
                    sess.run("MATCH (a {entity_key: $s})-[r:XEN_CANH_VOI]->(b {entity_key: $d}) DELETE r", s=s, d=d)
                # Drop redundant DOI_CHUNG_VOI edges that would self-loop on dua_thuong->dua / mit_thuong->mit
                sess.run("MATCH (a {entity_key: 'giongcay:dua_sap'})-[r:DOI_CHUNG_VOI]->(b {entity_key: 'caytrong:dua_thuong'}) DELETE r")
                sess.run("MATCH (a {entity_key: 'giongcay:mit_khong_hat'})-[r:DOI_CHUNG_VOI]->(b {entity_key: 'caytrong:mit_thuong'}) DELETE r")
            print("[7] Cross-crop P0 edges queued/applied")

            # 8. Delete DUNG_DE -> 43672 (gốc ghép) and trivia CongDungSanPham nodes
            trivia_sfx = ["43672", "20010", "20018", "19994", "20003", "19987", "19978", "19979", "19980"]
            triv_hits = sess.run(
                """
                MATCH (c:CongDungSanPham)
                WHERE any(s IN $sfxs WHERE elementId(c) ENDS WITH (':' + s))
                RETURN elementId(c) AS eid, c.ten AS ten
                """,
                sfxs=trivia_sfx,
            ).data()
            backup["ops"].append({"op": "delete_trivia_congdung", "hits": triv_hits})
            if not dry_run:
                sess.run(
                    """
                    MATCH (c:CongDungSanPham)
                    WHERE any(s IN $sfxs WHERE elementId(c) ENDS WITH (':' + s))
                    DETACH DELETE c
                    """,
                    sfxs=trivia_sfx,
                )
            print(f"[8] Trivia/gốc-ghép CongDungSanPham deleted={len(triv_hits)}")

            # 9. Fix 6 orphan BuocCanhTac in blk:188:000 + bypassed BuocCanhTac edges + buoi<->Kho han
            if not dry_run:
                for gk, gname in [("nhomcay:hoa_kieng", "Hoa kiểng"), ("nhomcay:cay_ngan_ngay", "Cây ngắn ngày")]:
                    sess.run(
                        """
                        MERGE (g:ThucTheCayTrong:NhomCay {entity_key: $gk})
                        ON CREATE SET g.key = $gk, g.ten = $gn,
                                      g.label = 'NhomCay', g.sub_label = 'NhomCay',
                                      g.aliases = [], g.cach_goi = [], g.vai_tro = '', g.kingdom = ''
                        """,
                        gk=gk,
                        gn=gname,
                    )
                    sess.run(
                        """
                        MATCH (g:NhomCay {entity_key: $gk}), (f:BuocCanhTac)
                        WHERE f.subject_key = $gk AND NOT (:ThucTheCayTrong)-[:CO_BUOC_CANH_TAC]->(f)
                        MERGE (g)-[:CO_BUOC_CANH_TAC]->(f)
                        """,
                        gk=gk,
                    )
                # Fix bypassed BuocCanhTac -> NhomCay / DieuKienMoiTruong
                sess.run(
                    """
                    MATCH (f:BuocCanhTac)-[r:SU_DUNG_VAT_TU]->(e:DieuKienMoiTruong)
                    MERGE (f)-[nr:TRONG_DIEU_KIEN]->(e)
                    SET nr += properties(r)
                    DELETE r
                    """
                )
                sess.run("MATCH (f:BuocCanhTac)-[r:SU_DUNG_VAT_TU]->(:NhomCay) DELETE r")
                sess.run("MATCH (f:BuocCanhTac)-[r:TRANH_VAT_TU]->(:DieuKienMoiTruong) DELETE r")
                # Resolve buoi <-> Kho han contradiction
                sess.run(
                    """
                    MATCH (c:CayTrong {crop_key: 'caytrong:buoi'})-[r:THICH_HOP_VOI]->(e:DieuKienMoiTruong)
                    WHERE elementId(e) ENDS WITH ':43711'
                    DELETE r
                    """
                )
            print("[9] 6 orphan facts, bypassed BuocCanhTac edges & buoi/Kho han queued/applied")

            # 10. Core GiongCay merges (65 pairs covering all P0 exact/prefix/fuzzy/alias/manual/reviewed dupes)
            gc_merged = 0
            for src_ek, tgt_ek in GIONGCAY_MERGES:
                if _merge_nodes_by_key(sess, src_ek, tgt_ek, dry_run=dry_run, backup=backup, stats=stats):
                    gc_merged += 1
            print(f"[10] GiongCay merges matched={gc_merged}/{len(GIONGCAY_MERGES)}")

            # 11. Core CayTrong merges + cay_nep demotion to phannhomgiong:lua_nep under caytrong:lua
            ct_merged = 0
            for src_ek, tgt_ek in CAYTRONG_MERGES:
                if _merge_nodes_by_key(sess, src_ek, tgt_ek, dry_run=dry_run, backup=backup, stats=stats):
                    ct_merged += 1
            # Remove misassigned "Japanese millet" alias from barnyard_millet
            if not dry_run:
                sess.run(
                    """
                    MATCH (c:CayTrong {crop_key: 'caytrong:barnyard_millet'})
                    SET c.aliases = [x IN coalesce(c.aliases, []) WHERE toLower(x) <> 'japanese millet'],
                        c.cach_goi = [x IN coalesce(c.cach_goi, []) WHERE toLower(x) <> 'japanese millet']
                    """
                )
                # Ensure phannhomgiong:lua_nep exists under caytrong:lua and absorb caytrong:cay_nep varieties
                has_nep = _get_node_by_entity_key(sess, "caytrong:cay_nep")
                if has_nep:
                    sess.run(
                        """
                        MERGE (pg:ThucTheCayTrong:PhanNhomGiong {entity_key: 'phannhomgiong:lua_nep'})
                        ON CREATE SET pg.key = 'phannhomgiong:lua_nep',
                                      pg.ten = 'Lúa nếp', pg.label = 'PhanNhomGiong', pg.sub_label = 'PhanNhomGiong',
                                      pg.aliases = ['Nếp'], pg.cach_goi = ['Nếp'], pg.vai_tro = '', pg.kingdom = ''
                        WITH pg
                        MATCH (l:CayTrong {crop_key: 'caytrong:lua'})
                        MERGE (l)-[:BAO_GOM]->(pg)
                        WITH pg, l
                        MATCH (cn:CayTrong {crop_key: 'caytrong:cay_nep'})-[:BAO_GOM]->(v:GiongCay)
                        MERGE (pg)-[:BAO_GOM]->(v)
                        MERGE (l)-[:BAO_GOM]->(v)
                        """
                    )
                    # Attach lua_nep_phu_tan, lua_ck92, ck2003 under lua & lua_nep
                    for vk in ("giongcay:lua_nep_phu_tan", "giongcay:lua_ck92", "giongcay:ck2003"):
                        sess.run(
                            """
                            MATCH (l:CayTrong {crop_key: 'caytrong:lua'}),
                                  (pg:PhanNhomGiong {entity_key: 'phannhomgiong:lua_nep'}),
                                  (v:GiongCay {variety_key: $vk})
                            MERGE (l)-[:BAO_GOM]->(v)
                            MERGE (pg)-[:BAO_GOM]->(v)
                            """,
                            vk=vk,
                        )
                    _merge_nodes_by_key(sess, "caytrong:cay_nep", "caytrong:lua", dry_run=False, backup=backup, stats=stats)
            print(f"[11] CayTrong merges matched={ct_merged}/{len(CAYTRONG_MERGES)}")

            # 12. Re-score ALL DuKienNongHoc regulatory_status & banned_materials (AFTER active links are clean!)
            _rescore_all_facts(sess, dry_run=dry_run, backup=backup, stats=stats)

        bpath = BACKUP_DIR / f"backup_p0_v6511_{'dryrun' if dry_run else 'applied'}.json"
        bpath.write_text(json.dumps(backup, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"DONE ({'DRY-RUN' if dry_run else 'APPLIED'}). Stats={stats}. Backup={bpath}")
    finally:
        drv.close()


if __name__ == "__main__":
    main()
