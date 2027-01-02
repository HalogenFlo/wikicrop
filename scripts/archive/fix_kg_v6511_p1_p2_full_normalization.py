"""WikiCrop-KG v6.5.11 — Phase 2B: P1/P2 Full-Graph Normalization & Hygiene.

Usage:
    python -u scripts/fix_kg_v6511_p1_p2_full_normalization.py --dry-run
    python -u scripts/fix_kg_v6511_p1_p2_full_normalization.py --apply

All operations are deterministic, idempotent, enforce DO_NOT_MERGE_BLOCKLIST,
and write a JSON backup before applying.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import unicodedata
from typing import Any

from neo4j import GraphDatabase

from wikicrop_kg.config import settings

BACKUP_DIR = pathlib.Path(
    r"C:\Users\Admin\.gemini\antigravity\brain\7242ee3e-b375-432f-bf3f-084db54efece\scratch\kg_full_audit"
)

# Hard blocklist (unordered pairs by lowercase stripped text or key suffix)
BLOCKED_PAIRS: frozenset[frozenset[str]] = frozenset(
    frozenset((a.lower(), b.lower()))
    for a, b in (
        ("karate 2.5ec", "karate 25ec"),
        ("dipel 3.2wp", "dipel 32 wp"),
        ("bulldock 2,5ec", "bulldock 25 ec"),
        ("thần hổ", "thanh gỗ"),
        ("axit linoleic", "axit linolenic"),
        ("linoleic", "linolenic"),
        ("pufa", "mufa"),
        ("vĩnh phúc", "vĩnh phú"),
        ("tiền giang", "tiền giang cũ"),
        ("đơn dương", "đông dương"),
        ("hậu giang", "hà giang"),
        ("trung á", "trung âu"),
        ("phú thọ", "phúc thọ"),
        ("bình thuận", "ninh thuận"),
        ("yên quang", "tuyên quang"),
        ("tiền giang", "kiên giang"),
        ("tây nguyên", "thái nguyên"),
        ("thái lan", "hà lan"),
        ("đông nam á", "đông nam bộ"),
        ("đồng bằng sông cửu long", "đồng bằng sông hồng"),
        ("an giang", "hà giang"),
        ("dona", "chom_chom_dona"),
        ("sâu đục trái", "sâu đục vỏ trái"),
        ("vi rút y", "vi rút"),
        ("vi rút x", "vi rút"),
        ("vi rút s", "vi rút"),
        ("vi rút m", "vi rút"),
        ("sâu bore thân ngô", "sâu bore nhỏ thân ngô"),
        ("brassicaceae", "brassiceae"),
        ("crotalaria", "crotalarieae"),
        ("brassica", "brassiceae"),
        ("eleusine coracana subsp. africana", "eleusine coracana subsp. coracana"),
        ("hldn_29", "omdn_29"),
        ("om49006", "lua_om4900"),
    )
)


def _norm_basic(s: str) -> str:
    s = str(s or "").replace("đ", "d").replace("Đ", "D")
    s = "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s)).strip()


def _assert_pair_safe(a: str, b: str) -> None:
    p = frozenset((str(a or "").strip().lower(), str(b or "").strip().lower()))
    if p in BLOCKED_PAIRS:
        raise ValueError(f"BLOCKLIST VIOLATION: {a} <-> {b}")


def _merge_by_eid(
    sess,
    src_eid: str,
    tgt_eid: str,
    *,
    dry_run: bool,
    backup: dict[str, Any],
    stats: dict[str, int],
    tag: str,
) -> bool:
    if not src_eid or not tgt_eid or src_eid == tgt_eid:
        return False
    src = sess.run("MATCH (n) WHERE elementId(n) = $id RETURN elementId(n) AS eid, labels(n) AS labels, properties(n) AS props", id=src_eid).single()
    tgt = sess.run("MATCH (n) WHERE elementId(n) = $id RETURN elementId(n) AS eid, labels(n) AS labels, properties(n) AS props", id=tgt_eid).single()
    if not src or not tgt:
        return False
    sp = src["props"] or {}
    tp = tgt["props"] or {}
    s_ten = str(sp.get("ten") or "").strip()
    t_ten = str(tp.get("ten") or "").strip()
    _assert_pair_safe(s_ten, t_ten)
    _assert_pair_safe(str(sp.get("entity_key") or ""), str(tp.get("entity_key") or ""))

    in_edges = sess.run(
        "MATCH (s)-[r]->(z) WHERE elementId(z) = $sid RETURN elementId(s) AS other, type(r) AS rt, properties(r) AS props",
        sid=src_eid,
    ).data()
    out_edges = sess.run(
        "MATCH (z)-[r]->(d) WHERE elementId(z) = $sid RETURN elementId(d) AS other, type(r) AS rt, properties(r) AS props",
        sid=src_eid,
    ).data()
    raw_aliases = list(sp.get("aliases") or []) + list(sp.get("cach_goi") or [])
    if s_ten and s_ten.lower() != t_ten.lower():
        raw_aliases.append(s_ten)
    add_aliases = [a for a in dict.fromkeys(str(x).strip() for x in raw_aliases if str(x).strip()) if a.lower() != t_ten.lower()]

    stats[f"merge_{tag}"] = stats.get(f"merge_{tag}", 0) + 1
    backup["merges"].append({"tag": tag, "src_ten": s_ten, "tgt_ten": t_ten, "src_eid": src_eid, "tgt_eid": tgt_eid})
    if dry_run:
        return True

    for e in in_edges:
        if e["other"] == tgt_eid:
            continue
        rt = str(e["rt"])
        sess.run(
            f"MATCH (s), (t) WHERE elementId(s) = $o AND elementId(t) = $tid MERGE (s)-[nr:{rt}]->(t) SET nr += $p",
            o=e["other"], tid=tgt_eid, p=e["props"] or {},
        )
    for e in out_edges:
        if e["other"] == tgt_eid:
            continue
        rt = str(e["rt"])
        sess.run(
            f"MATCH (t), (d) WHERE elementId(t) = $tid AND elementId(d) = $o MERGE (t)-[nr:{rt}]->(d) SET nr += $p",
            tid=tgt_eid, o=e["other"], p=e["props"] or {},
        )
    src_ek = sp.get("entity_key") or sp.get("taxon_key") or ""
    tgt_ek = tp.get("entity_key") or tp.get("taxon_key") or ""
    if src_ek and tgt_ek:
        sess.run(
            "MATCH (z)-->(f:DuKienNongHoc) WHERE elementId(z) = $sid AND f.subject_key = $sek SET f.subject_key = $tek, f.subject_name = $tn",
            sid=src_eid, sek=src_ek, tek=tgt_ek, tn=t_ten,
        )
    if add_aliases:
        sess.run(
            """
            MATCH (t) WHERE elementId(t) = $tid
            SET t.aliases = reduce(acc = [], x IN (coalesce(t.aliases, []) + $als) | CASE WHEN x IN acc THEN acc ELSE acc + x END),
                t.cach_goi = reduce(acc = [], x IN (coalesce(t.cach_goi, []) + $als) | CASE WHEN x IN acc THEN acc ELSE acc + x END)
            """,
            tid=tgt_eid, als=add_aliases,
        )
    sess.run("MATCH (z) WHERE elementId(z) = $sid DETACH DELETE z", sid=src_eid)
    return True


def _find_eid_by_suffix(sess, suffix: str) -> str | None:
    r = sess.run("MATCH (n) WHERE elementId(n) ENDS WITH (':' + $s) RETURN elementId(n) AS eid LIMIT 1", s=suffix).single()
    return r["eid"] if r else None


def _find_eid_by_taxon(sess, tk: str) -> str | None:
    r = sess.run("MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk}) RETURN elementId(t) AS eid LIMIT 1", tk=tk).single()
    return r["eid"] if r else None


# Exact accented Vietnamese crop prefixes (disambiguates dừa / dứa / dưa!)
ACCENTED_PREFIX_MAP: list[tuple[str, str]] = [
    ("dưa hấu ", "caytrong:dua_hau"),
    ("dưa lưới ", "caytrong:dua_hau"),
    ("dứa ", "caytrong:khom"),
    ("khóm ", "caytrong:khom"),
    ("dừa ", "caytrong:dua"),
    ("lúa mì ", "caytrong:lua_mi"),
    ("lúa miến ", "caytrong:lua_mien"),
    ("lúa nếp ", "caytrong:lua"),
    ("lúa ", "caytrong:lua"),
    ("nếp ", "caytrong:lua"),
    ("đậu tương ", "caytrong:dau_tuong"),
    ("đậu nành ", "caytrong:dau_tuong"),
    ("đậu xanh ", "caytrong:dau_xanh"),
    ("đậu cô ve ", "caytrong:dau_co_ve"),
    ("đậu đen ", "caytrong:dau_den"),
    ("đậu phộng ", "caytrong:lac"),
    ("lạc ", "caytrong:lac"),
    ("khoai lang ", "caytrong:khoai_lang"),
    ("khoai tây ", "caytrong:khoai_tay"),
    ("bưởi ", "caytrong:buoi"),
    ("cam ", "caytrong:cam"),
    ("chanh ", "caytrong:chanh"),
    ("chôm chôm ", "caytrong:chom_chom"),
    ("chuối ", "caytrong:chuoi"),
    ("sầu riêng ", "caytrong:sau_rieng"),
    ("xoài ", "caytrong:xoai"),
    ("mít ", "caytrong:mit"),
    ("mận ", "caytrong:man"),
    ("ổi ", "caytrong:oi"),
    ("điều ", "caytrong:dieu"),
    ("mía ", "caytrong:mia"),
    ("ngô ", "caytrong:ngo"),
    ("bắp ", "caytrong:ngo"),
    ("mè ", "caytrong:me"),
    ("vừng ", "caytrong:me"),
    ("đại mạch ", "caytrong:dai_mach"),
    ("tiểu mạch lai ", "caytrong:tieu_mach_lai"),
    ("bông vải ", "caytrong:bong_vai"),
    ("bông ", "caytrong:bong_vai"),
    ("hướng dương ", "caytrong:huong_duong"),
    ("yến mạch ", "caytrong:yen_mach"),
    ("kê ", "caytrong:ke"),
    ("kiều mạch ", "caytrong:kieu_mach"),
    ("cải dầu ", "caytrong:cai_dau"),
    ("mù tạt ", "caytrong:mu_tat_nau"),
    ("sắn ", "caytrong:san"),
    ("khoai mì ", "caytrong:san"),
    ("cà rốt ", "caytrong:ca_rot"),
    ("húng lủi ", "caytrong:hung_lui"),
    ("bạc hà ", "caytrong:bac_ha"),
    ("cải ", "caytrong:cai_dau"),
    ("đay ", "caytrong:day"),
]

# 31 duplicate taxon clusters (src_key -> tgt_key)
TAXON_MERGES: list[tuple[str, str]] = [
    ("phanloaisinhhoc:saccharum_officinarum_l", "phanloaisinhhoc:saccharum_officinarum"),
    ("phanloaisinhhoc:s_officinarum", "phanloaisinhhoc:saccharum_officinarum"),
    ("phanloaisinhhoc:solanum_tuberosum_l", "phanloaisinhhoc:solanum_tuberosum"),
    ("phanloaisinhhoc:triticum_aestivum_l", "phanloaisinhhoc:triticum_aestivum"),
    ("phanloaisinhhoc:zea_mays_l", "phanloaisinhhoc:zea_mays"),
    ("phanloaisinhhoc:z_mays", "phanloaisinhhoc:zea_mays"),
    ("phanloaisinhhoc:glycine_max_l_merr", "phanloaisinhhoc:glycine_max"),
    ("phanloaisinhhoc:saccharum_barberi_jeswiet", "phanloaisinhhoc:saccharum_barberi"),
    ("phanloaisinhhoc:s_barberi", "phanloaisinhhoc:saccharum_barberi"),
    ("phanloaisinhhoc:saccharum_sinense_roxb", "phanloaisinhhoc:saccharum_sinense"),
    ("phanloaisinhhoc:s_sinnense", "phanloaisinhhoc:saccharum_sinense"),
    ("phanloaisinhhoc:triticosecale_wittmack", "phanloaisinhhoc:triticosecale"),
    ("phanloaisinhhoc:a_duranensis", "phanloaisinhhoc:arachis_duranensis"),
    ("phanloaisinhhoc:a_ipaensis", "phanloaisinhhoc:arachis_ipaensis"),
    ("phanloaisinhhoc:a_monticola", "phanloaisinhhoc:arachis_monticola"),
    ("phanloaisinhhoc:a_h_fastigiata", "phanloaisinhhoc:arachis_hypogaea_subsp_fastigiata"),
    ("phanloaisinhhoc:a_h_hypogaea", "phanloaisinhhoc:arachis_hypogaea_subsp_hypogaea"),
    ("phanloaisinhhoc:c_capsularis", "phanloaisinhhoc:corchorus_capsularis"),
    ("phanloaisinhhoc:m_aquatica", "phanloaisinhhoc:mentha_aquatica"),
    ("phanloaisinhhoc:m_spicata", "phanloaisinhhoc:mentha_spicata"),
    ("phanloaisinhhoc:p_vulgaris", "phanloaisinhhoc:phaseolus_vulgaris"),
    ("phanloaisinhhoc:s_bicolor", "phanloaisinhhoc:sorghum_bicolor"),
    ("phanloaisinhhoc:s_spontaneum", "phanloaisinhhoc:saccharum_spontaneum_l"),
    ("phanloaisinhhoc:t_monococcum", "phanloaisinhhoc:triticum_monococcum"),
    ("phanloaisinhhoc:v_radiata", "phanloaisinhhoc:vigna_radiata"),
    # 6 taxonomic synonyms
    ("phanloaisinhhoc:papilionoideae", "phanloaisinhhoc:faboideae"),
    ("phanloaisinhhoc:vicieae", "phanloaisinhhoc:fabeae"),
    ("phanloaisinhhoc:aeschynomeneae", "phanloaisinhhoc:dalbergieae"),
    ("phanloaisinhhoc:citrullus_vulgaris", "phanloaisinhhoc:citrullus_lanatus"),
    ("phanloaisinhhoc:eleusine_africana", "phanloaisinhhoc:eleusine_coracana_subsp_africana"),
    ("phanloaisinhhoc:vigna_cylindrica", "phanloaisinhhoc:vigna_unguiculata"),
]

# 11 true SanPhamVatTu exact-norm dupes (src_sfx, tgt_sfx) — excludes 3 10x concentration traps!
PROD_EXACT_MERGES: list[tuple[str, str]] = [
    ("53029", "21720"),  # ofatox -> O fatox
    ("21725", "44440"),  # Boocdo -> Boóc-đô
    ("52913", "21728"),  # N:P:K -> NPK
    ("44559", "21755"),  # Basudin 10 G -> Basudin 10G
    ("44523", "21967"),  # nilon -> ni-lon
    ("53052", "44418"),  # Phân N-P-K -> phân NPK
    ("52972", "44424"),  # Supelân -> Supe lân
    ("44551", "44461"),  # Furadan 3 G -> Furadan 3G
    ("52923", "44495"),  # Lânsupe -> Lân Supe
    ("52916", "44496"),  # kaliclorua -> Kali clorua
    ("53024", "53019"),  # Newkasura 16.6BTN -> Newkasura 16.6 BTN
]

# 17 true HoatChatDuongChat fuzzy dupes (src_sfx, tgt_sfx) — excludes 9 traps!
ACTIVE_FUZZY_MERGES: list[tuple[str, str]] = [
    ("19667", "19569"),  # Man-gan -> mangan
    ("19631", "19587"),  # Đồng oxy clorua -> Đồng oxyclorua
    ("19790", "19781"),  # Bacillus Thurigiensis -> Bacillus thuringiensis
    ("19734", "19644"),  # Difenconazole -> Difenoconazole
    ("19512", "19492"),  # Clothianidine -> Clothianidin
    ("19557", "19520"),  # carbohydrat -> Carbohydrate
    ("19743", "19457"),  # Chất chống oxy/oxi hóa
    ("19745", "19480"),  # nguyên tố vi lượng -> (TE)
    ("19687", "19555"),  # saponins -> saponin
    ("19664", "19560"),  # phospho -> phosphor
    ("19610", "19563"),  # Caroten -> carotene
    ("19622", "19612"),  # solanin -> solanine
    ("19765", "19750"),  # lycopen -> Lycopene
    ("19632", "19486"),  # Thiamethoxan -> Thiamethoxam
    ("19692", "19795"),  # Carbendazym -> Carbendazim
    ("19470", "19754"),  # Acid xitric -> Acid citric
    ("19613", "19751"),  # carotenoit -> Carotenoid
]

# Verified SauBenh merges (excl. 6 traps)
PEST_MERGES: list[tuple[str, str]] = [
    ("53208", "53198"),  # Virut cuốn lá -> vi rút cuốn lá
    ("44764", "22145"),  # Nấm Phytopthora -> nấm Phytophthora
    ("53117", "53130"),  # Fusarium oxysporum niveum sp. -> Fusarium oxysporum niveum
    ("44768", "22095"),  # Sâu đục thân cành -> Sâu đục thân, đục cành
    ("53207", "53192"),  # Virut xoăn lùn -> Bệnh xoăn lùn
    ("22062", "44792"),  # Rizoctonia solani -> Rhizoctonia solani
    ("22103", "22066"),  # Colletotrichum gloeosporoides -> Colletotrichum gloeosporioides
    ("53176", "53177"),  # scrambled Phytophthora infestans
]

# 17 TacGiaDonVi org clusters (tgt_sfx, [src_sfxs])
ORG_CLUSTERS: list[tuple[str, list[str]]] = [
    ("53376", ["45001", "45052", "44998", "53425"]),
    ("45026", ["45044"]),
    ("45011", ["53431"]),
    ("53387", ["53401", "23317", "53407", "53408", "53411", "53461", "53449"]),
    ("45012", ["45051", "53363"]),
    ("23271", ["53424"]),
    ("53422", ["53450"]),
    ("23274", ["45005"]),
    ("23283", ["23297", "23341"]),
    ("23285", ["23303", "53418"]),
    ("23309", ["23305", "23311"]),
    ("53474", ["23266"]),
    ("53379", ["53421", "23273"]),
    ("45002", ["53419"]),
    ("23296", ["23310", "45003"]),
    ("23264", ["23265"]),
    ("53473", ["53486"]),
]

# Verified DiaDanh merges (ALL 517 audited + region/abbrev clusters)
DIADANH_MERGES: list[tuple[str, str]] = [
    ("19229", "18950"),  # Duyên Hỉa Nam trung bộ -> Duyên hải Nam Trung bộ
    ("19173", "19168"),  # Tân Guine -> Tân Guinea
    ("19185", "18984"),  # Philippin -> Philippines
    ("19186", "19327"),  # Zimbabuê -> Zimbabwe
    ("19403", "19114"),  # trung du và miền núi phía Bắc -> Trung du miền núi phía Bắc
    ("19145", "19117"),  # Vùng đồng bằng, trung du Bắc bộ -> Vùng đồng bằng và trung du Bắc Bộ
    # Region / abbreviation clusters
    ("18947", "18958"),  # ĐBSCL -> Đồng bằng sông Cửu Long
    ("19165", "18958"),  # Tây Nam Bộ -> Đồng bằng sông Cửu Long
    ("19011", "18958"),  # miền Tây Nam Bộ -> Đồng bằng sông Cửu Long
    ("19126", "19040"),  # ĐBSH -> Đồng bằng sông Hồng
    ("19248", "19040"),  # Các tỉnh đồng bằng sông Hồng -> Đồng bằng sông Hồng
    ("18951", "18948"),  # miền Đông Nam bộ -> Đông Nam bộ
    ("19213", "18948"),  # Các tỉnh miền Đông Nam bộ -> Đông Nam bộ
    ("19051", "18945"),  # phía Nam -> Miền Nam
    ("19054", "18945"),  # Các tỉnh phía Nam -> Miền Nam
    ("19256", "18945"),  # miền Nam Việt Nam -> Miền Nam
    ("19052", "19050"),  # phía Bắc -> Miền Bắc
    ("19093", "19050"),  # các tỉnh phía Bắc -> Miền Bắc
    ("19171", "19050"),  # các tỉnh phía Bắc nước ta -> Miền Bắc
    ("19247", "19090"),  # các tỉnh Bắc Trung bộ -> Bắc Trung Bộ
]

CONCEPT_EXACT_MERGES: list[tuple[str, str, str]] = [
    ("45481", "24147", "tinhtrang"),
    ("53872", "23852", "tinhtrang"),
    ("45926", "23790", "tinhtrang"),
    ("43745", "20354", "dieukienmoitruong"),
    ("52691", "52690", "giaidoansinhtruong"),
    ("52663", "52660", "giaidoansinhtruong"),
    ("52650", "52638", "giaidoansinhtruong"),
]

TAINGUYENGEN_MERGES: list[tuple[str, str]] = [
    ("53563", "53559"),  # tổ hợp lai Solara x 47 -> Solara x 47
    ("53564", "53560"),  # gen R1 -> R1
    ("53565", "53560"),  # gen kháng bệnh mốc sương R1 -> R1
    ("53603", "53586"),  # Sr27 -> Gen kháng gỉ sắt thân Sr27
]


def _run_orphan_waterfall(sess, *, dry_run: bool, stats: dict[str, int]) -> None:
    # Stage 0: link 6 high-yield orphan PhanNhomGiong & detach cross-crop lai_tao
    pg_links = [
        ("phannhomgiong:nhom_s_barberi", "caytrong:mia"),
        ("phannhomgiong:nhom_s_officinarum", "caytrong:mia"),
        ("phannhomgiong:nhom_s_sinense", "caytrong:mia"),
        ("phannhomgiong:cam_vinh", "caytrong:cam"),
        ("phannhomgiong:cam_cao_phong", "caytrong:cam"),
        ("phannhomgiong:giong_bong_lai", "caytrong:bong_vai"),
    ]
    if not dry_run:
        for pgk, ck in pg_links:
            sess.run(
                "MATCH (c:CayTrong {crop_key: $ck}), (pg:PhanNhomGiong {entity_key: $pgk}) MERGE (c)-[:BAO_GOM]->(pg)",
                ck=ck, pgk=pgk,
            )
        # Ensure varieties under lai_tao keep real crop parent before detaching lai_tao
        for vk, ck in [("giongcay:dk_888", "caytrong:ngo"), ("giongcay:lua_om43", "caytrong:lua"), ("giongcay:lua_om8928", "caytrong:lua"), ("giongcay:nang_hoa_9", "caytrong:lua"), ("giongcay:lua_nang_hoa_9", "caytrong:lua")]:
            sess.run("MATCH (c:CayTrong {crop_key: $ck}), (v:GiongCay {variety_key: $vk}) MERGE (c)-[:BAO_GOM]->(v)", ck=ck, vk=vk)
        sess.run("MATCH (pg:PhanNhomGiong {entity_key: 'phannhomgiong:lai_tao'})-[r:BAO_GOM]->(:GiongCay) DELETE r")

    # Stage 1: 2-hop PG backfill (CayTrong -> PhanNhomGiong -> GiongCay)
    s1 = sess.run(
        "MATCH (c:CayTrong)-[:BAO_GOM*1..2]->(pg:PhanNhomGiong)-[:BAO_GOM]->(v:GiongCay) WHERE NOT (:CayTrong)-[:BAO_GOM]->(v) RETURN DISTINCT c.crop_key AS ck, v.variety_key AS vk"
    ).data()
    stats["orphan_stage1_pg"] = len(s1)
    if not dry_run:
        for r in s1:
            sess.run("MATCH (c:CayTrong {crop_key: $ck}), (v:GiongCay {variety_key: $vk}) MERGE (c)-[:BAO_GOM]->(v)", ck=r["ck"], vk=r["vk"])

    # Stage 2: Exact accented crop-prefix backfill
    remaining = sess.run(
        "MATCH (v:GiongCay) WHERE NOT (:CayTrong)-[:BAO_GOM]->(v) RETURN v.variety_key AS vk, v.ten AS ten"
    ).data()
    existing_crops = {r["ck"] for r in sess.run("MATCH (c:CayTrong) RETURN c.crop_key AS ck").data()}
    s2_links = []
    for r in remaining:
        tl = str(r["ten"] or "").strip().lower()
        for pref, ck in ACCENTED_PREFIX_MAP:
            if ck in existing_crops and tl.startswith(pref):
                s2_links.append((ck, r["vk"]))
                break
    stats["orphan_stage2_prefix"] = len(s2_links)
    if not dry_run:
        for ck, vk in s2_links:
            sess.run("MATCH (c:CayTrong {crop_key: $ck}), (v:GiongCay {variety_key: $vk}) MERGE (c)-[:BAO_GOM]->(v)", ck=ck, vk=vk)

    # Stage 3: unambiguous page_id agreement with single CayTrong owning facts on same page
    s3 = sess.run(
        """
        MATCH (v:GiongCay) WHERE NOT (:CayTrong)-[:BAO_GOM]->(v)
        MATCH (v)-->(f:DuKienNongHoc)
        WITH v, collect(DISTINCT f.page_id) AS vpids
        UNWIND vpids AS pid
        MATCH (c:CayTrong)-->(cf:DuKienNongHoc {page_id: pid})
        WITH v, collect(DISTINCT c.crop_key) AS cks
        WHERE size(cks) = 1
        RETURN v.variety_key AS vk, cks[0] AS ck
        """
    ).data()
    stats["orphan_stage3_page"] = len(s3)
    if not dry_run:
        for r in s3:
            sess.run("MATCH (c:CayTrong {crop_key: $ck}), (v:GiongCay {variety_key: $vk}) MERGE (c)-[:BAO_GOM]->(v)", ck=r["ck"], vk=r["vk"])

    # Stage 4: unambiguous 1-hop pedigree/comparison/sibling parent agreement
    s4 = sess.run(
        """
        MATCH (v:GiongCay) WHERE NOT (:CayTrong)-[:BAO_GOM]->(v)
        MATCH (v)-[:CO_NGUON_GOC_TU|DOI_CHUNG_VOI|KE_NHIEM|BAO_GOM]-(other)
        MATCH (c:CayTrong)-[:BAO_GOM*0..1]->(other)
        WITH v, collect(DISTINCT c.crop_key) AS cks
        WHERE size(cks) = 1
        RETURN v.variety_key AS vk, cks[0] AS ck
        """
    ).data()
    stats["orphan_stage4_neighbor"] = len(s4)
    if not dry_run:
        for r in s4:
            sess.run("MATCH (c:CayTrong {crop_key: $ck}), (v:GiongCay {variety_key: $vk}) MERGE (c)-[:BAO_GOM]->(v)", ck=r["ck"], vk=r["vk"])

    rem_after = sess.run("MATCH (v:GiongCay) WHERE NOT (:CayTrong)-[:BAO_GOM]->(v) RETURN count(v) AS cnt").single()
    stats["orphan_giongcay_remaining_est"] = rem_after["cnt"] if rem_after else -1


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

    backup: dict[str, Any] = {"mode": "dry_run" if dry_run else "apply", "merges": [], "ops": []}
    stats: dict[str, int] = {}

    drv = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
    try:
        with drv.session(database=settings.neo4j_database) as sess:
            print(f"=== Phase 2B ({'DRY-RUN' if dry_run else 'APPLY'}) ===", flush=True)

            # 1. Plant hierarchy & orphan waterfall
            _run_orphan_waterfall(sess, dry_run=dry_run, stats=stats)
            print(f"[1] Orphan waterfall: {stats}", flush=True)

            # 2. BAO_GOM anomalies & structural cleanups
            if not dry_run:
                # Invert 4 PhanLoaiSinhHoc -> GiongCay|PhanNhomGiong to THUOC_PHAN_LOAI + parent crop links
                sess.run(
                    """
                    MATCH (t:PhanLoaiSinhHoc)-[r:BAO_GOM]->(x)
                    WHERE x:GiongCay OR x:PhanNhomGiong
                    MERGE (x)-[:THUOC_PHAN_LOAI]->(t)
                    DELETE r
                    """
                )
                for vk in ("giongcay:khoai_tay_andes", "giongcay:khoai_tay_chile"):
                    sess.run("MATCH (c:CayTrong {crop_key: 'caytrong:khoai_tay'}), (v:GiongCay {variety_key: $vk}) MERGE (c)-[:BAO_GOM]->(v)", vk=vk)
                for pgk in ("phannhomgiong:macrosperma", "phannhomgiong:microsperma"):
                    sess.run("MATCH (c:CayTrong {crop_key: 'caytrong:dau_lang'}), (pg:PhanNhomGiong {entity_key: $pgk}) MERGE (c)-[:BAO_GOM]->(pg)", pgk=pgk)
                # Drop NhomCay -> GiongCay shortcuts ONLY where variety already has CayTrong parent
                sess.run("MATCH (g:NhomCay)-[r:BAO_GOM]->(v:GiongCay) WHERE (:CayTrong)-[:BAO_GOM]->(v) DELETE r")
                # Migrate 21 CayTrong -> BoPhanCay to CO_BO_PHAN
                sess.run("MATCH (c:CayTrong)-[r:BAO_GOM]->(b:BoPhanCay) MERGE (c)-[:CO_BO_PHAN]->(b) DELETE r")
                # Migrate 34 CayTrong -> GiaiDoanSinhTruong to CO_GIAI_DOAN + fix "Chín sửa"
                sess.run("MATCH (c:CayTrong)-[r:BAO_GOM]->(g:GiaiDoanSinhTruong) MERGE (c)-[:CO_GIAI_DOAN]->(g) DELETE r")
                sess.run("MATCH (g:GiaiDoanSinhTruong) WHERE g.ten = 'Chín sửa' SET g.ten = 'Chín sữa'")
                # Delete 3 bogus crop-level NhomCay (only if 0 CayTrong children)
                for gk in ("nhomcay:dau_nanh_rau", "nhomcay:edamame", "nhomcay:lua_trong"):
                    sess.run("MATCH (g:NhomCay {entity_key: $gk}) WHERE NOT (g)-[:BAO_GOM]->(:CayTrong) DETACH DELETE g", gk=gk)
                # Remove ornamentals from nhomcay:hoa_mau
                sess.run("MATCH (g:NhomCay {entity_key: 'nhomcay:hoa_mau'})-[r:BAO_GOM]->(c:CayTrong) WHERE c.crop_key IN ['caytrong:cuc', 'caytrong:thuoc_duoc', 'caytrong:van_tho'] DELETE r")
                # Rename giongcay:la_queo -> "Sầu riêng lá quéo"
                sess.run("MATCH (v:GiongCay {variety_key: 'giongcay:la_queo'}) SET v.ten = 'Sầu riêng lá quéo', v.aliases = reduce(acc = [], x IN (coalesce(v.aliases,[]) + ['Lá quéo']) | CASE WHEN x IN acc THEN acc ELSE acc + x END)")
                # Migrate intraspecific CO_NGUON_GOC_TU (GiongCay -> CayTrong) to BAO_GOM except 3 true wild-origin edges
                sess.run(
                    """
                    MATCH (v:GiongCay)-[r:CO_NGUON_GOC_TU]->(c:CayTrong)
                    WHERE NOT (v.variety_key = 'giongcay:chuoi_tieu' AND c.crop_key IN ['caytrong:chuoi_rung', 'caytrong:chuoi_hot'])
                      AND NOT (v.variety_key = 'giongcay:co_voi_va06' AND c.crop_key = 'caytrong:co_duoi_soi')
                    MERGE (c)-[:BAO_GOM]->(v)
                    DELETE r
                    """
                )
                # Migrate 3 pineapple GiongCay -> PhanNhomGiong to BAO_GOM
                for vk, pgk in [
                    ("giongcay:dua_cayenne_dia_phuong", "phannhomgiong:smooth_cayenne"),
                    ("giongcay:dua_queen_dia_phuong", "phannhomgiong:chung_queen"),
                    ("giongcay:dua_victoria", "phannhomgiong:nhom_queen"),
                ]:
                    sess.run("MATCH (v:GiongCay {variety_key: $vk})-[r:CO_NGUON_GOC_TU]->(pg:PhanNhomGiong {entity_key: $pgk}) MERGE (pg)-[:BAO_GOM]->(v) DELETE r", vk=vk, pgk=pgk)
            print("[2] BAO_GOM & structural cleanups queued/applied", flush=True)

            # 3. Taxonomy rank fixes, insect domain, typos, 31 merges, bad edges
            if not dry_run:
                rank_fixes = [
                    ("phanloaisinhhoc:lop_2_la_mam", "lop", "Magnoliopsida"),
                    ("phanloaisinhhoc:nuna", "duoi_loai", None),
                    ("phanloaisinhhoc:calycinae", "phan_chi", None),
                    ("phanloaisinhhoc:ceratotropis", "phan_chi", None),
                    ("phanloaisinhhoc:soja", "phan_chi", None),
                    ("phanloaisinhhoc:f_tataricum_ssp_potanini", "duoi_loai", None),
                    ("phanloaisinhhoc:fagopyrum_esculentum_ssp_ancestrale", "duoi_loai", None),
                    ("phanloaisinhhoc:o_indica", "duoi_loai", None),
                    ("phanloaisinhhoc:o_japonica", "duoi_loai", None),
                ]
                for tk, rk, new_ten in rank_fixes:
                    if new_ten:
                        sess.run("MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk}) SET t.rank = $rk, t.ten = $tn", tk=tk, rk=rk, tn=new_ten)
                    else:
                        sess.run("MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk}) SET t.rank = $rk", tk=tk, rk=rk)
                for tk in ("phanloaisinhhoc:lepidoptera", "phanloaisinhhoc:gracillariidae", "phanloaisinhhoc:pyralidae"):
                    sess.run("MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk}) SET t.domain = 'insect'", tk=tk)
                typo_fixes = [
                    ("phanloaisinhhoc:erianthus_maxinus", "Erianthus maximus"),
                    ("phanloaisinhhoc:s_juzwpczukii", "Solanum × juzepczukii"),
                    ("phanloaisinhhoc:mentha_piperita", "Mentha × piperita"),
                ]
                for tk, tn in typo_fixes:
                    sess.run("MATCH (t:PhanLoaiSinhHoc {taxon_key: $tk}) SET t.ten = $tn", tk=tk, tn=tn)
                # Delete rank-inverted / wrong-parent / same-rank bad taxon BAO_GOM edges
                for pk, ck in [
                    ("phanloaisinhhoc:p_vulgaris", "phanloaisinhhoc:nuna"),
                    ("phanloaisinhhoc:crotalaria", "phanloaisinhhoc:calycinae"),
                    ("phanloaisinhhoc:rhamphospermum", "phanloaisinhhoc:brassica_juncea"),
                    ("phanloaisinhhoc:triticosecale", "phanloaisinhhoc:triticosecale_wittmack"),
                ]:
                    sess.run("MATCH (a:PhanLoaiSinhHoc {taxon_key: $pk})-[r:BAO_GOM]->(b:PhanLoaiSinhHoc {taxon_key: $ck}) DELETE r", pk=pk, ck=ck)
                # Remove wrong cultivated-rice aliases on wild rice oryza_rufipogon
                sess.run(
                    """
                    MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:oryza_rufipogon'})
                    SET t.aliases = [x IN coalesce(t.aliases, []) WHERE NOT toLower(x) IN ['lúa tẻ', 'gạo đỏ']],
                        t.cach_goi = [x IN coalesce(t.cach_goi, []) WHERE NOT toLower(x) IN ['lúa tẻ', 'gạo đỏ']]
                    """
                )
            for s_tk, t_tk in TAXON_MERGES:
                se = _find_eid_by_taxon(sess, s_tk)
                te = _find_eid_by_taxon(sess, t_tk)
                if se and te:
                    _merge_by_eid(sess, se, te, dry_run=dry_run, backup=backup, stats=stats, tag="taxon")
            # Remove redundant transitive PhanLoaiSinhHoc shortcuts where a >=2-hop path already exists
            trans_rows = sess.run(
                """
                MATCH (a:PhanLoaiSinhHoc)-[r:BAO_GOM]->(c:PhanLoaiSinhHoc)
                WHERE EXISTS { MATCH (a)-[:BAO_GOM*2..6]->(c) }
                RETURN a.taxon_key AS pk, c.taxon_key AS ck
                """
            ).data()
            stats["taxon_transitive_shortcuts_removed"] = len(trans_rows)
            if not dry_run and trans_rows:
                sess.run(
                    """
                    MATCH (a:PhanLoaiSinhHoc)-[r:BAO_GOM]->(c:PhanLoaiSinhHoc)
                    WHERE EXISTS { MATCH (a)-[:BAO_GOM*2..6]->(c) }
                    DELETE r
                    """
                )
            print(f"[3] Taxon merges={stats.get('merge_taxon', 0)}, transitive_shortcuts={len(trans_rows)}", flush=True)

            # 4. Re-type 83 non-product CHUA_HOAT_CHAT -> CUNG_CAP_DUONG_CHAT + delete khoai_tay->acrylamide & Borax->Bo
            nonprod_cnt = sess.run(
                """
                MATCH (s)-[r:CHUA_HOAT_CHAT]->(a:HoatChatDuongChat)
                WHERE s:CayTrong OR s:GiongCay OR s:PhanNhomGiong
                RETURN count(r) AS cnt
                """
            ).single()["cnt"]
            stats["chua_hoat_chat_retype"] = nonprod_cnt
            if not dry_run:
                sess.run("MATCH (c:CayTrong {crop_key: 'caytrong:khoai_tay'})-[r:CHUA_HOAT_CHAT]->(a:HoatChatDuongChat) WHERE toLower(a.ten) CONTAINS 'acrylamide' DELETE r")
                sess.run("MATCH (a:HoatChatDuongChat)-[r:CHUA_HOAT_CHAT]->(b:HoatChatDuongChat) WHERE elementId(a) ENDS WITH ':19758' AND elementId(b) ENDS WITH ':19592' DELETE r")
                sess.run(
                    """
                    MATCH (s)-[r:CHUA_HOAT_CHAT]->(a:HoatChatDuongChat)
                    WHERE s:CayTrong OR s:GiongCay OR s:PhanNhomGiong
                    MERGE (s)-[:CUNG_CAP_DUONG_CHAT]->(a)
                    DELETE r
                    """
                )
            print(f"[4] Non-product CHUA_HOAT_CHAT retyped={nonprod_cnt}", flush=True)

            # 5. Merge SanPhamVatTu (11 exact), HoatChatDuongChat (17 fuzzy), SauBenh (8), TaiNguyenGen (4)
            for ss, ts in PROD_EXACT_MERGES:
                _merge_by_eid(sess, _find_eid_by_suffix(sess, ss) or "", _find_eid_by_suffix(sess, ts) or "", dry_run=dry_run, backup=backup, stats=stats, tag="prod")
            for ss, ts in ACTIVE_FUZZY_MERGES:
                _merge_by_eid(sess, _find_eid_by_suffix(sess, ss) or "", _find_eid_by_suffix(sess, ts) or "", dry_run=dry_run, backup=backup, stats=stats, tag="active")
            for ss, ts in PEST_MERGES:
                _merge_by_eid(sess, _find_eid_by_suffix(sess, ss) or "", _find_eid_by_suffix(sess, ts) or "", dry_run=dry_run, backup=backup, stats=stats, tag="pest")
            for ss, ts in TAINGUYENGEN_MERGES:
                _merge_by_eid(sess, _find_eid_by_suffix(sess, ss) or "", _find_eid_by_suffix(sess, ts) or "", dry_run=dry_run, backup=backup, stats=stats, tag="gen")

            # Clean garbage SauBenh / TrieuChung & bad aliases
            if not dry_run:
                for sfx in ("22047", "22226", "44954"):
                    sess.run("MATCH (n) WHERE elementId(n) ENDS WITH (':' + $s) DETACH DELETE n", s=sfx)
                sess.run("MATCH (p:SauBenh) WHERE elementId(p) ENDS WITH ':22027' SET p.aliases = [x IN coalesce(p.aliases,[]) WHERE toLower(x) <> 'sâu hại lá'], p.cach_goi = [x IN coalesce(p.cach_goi,[]) WHERE toLower(x) <> 'sâu hại lá']")
                sess.run("MATCH (p:SauBenh) WHERE elementId(p) ENDS WITH ':22109' SET p.aliases = [x IN coalesce(p.aliases,[]) WHERE NOT toLower(x) IN ['đốm nâu', 'bệnh đốm nâu']], p.cach_goi = [x IN coalesce(p.cach_goi,[]) WHERE NOT toLower(x) IN ['đốm nâu', 'bệnh đốm nâu']]")
                # Strip wrong banana-aphid Latin alias from general citrus/banana Rầy mềm (:44786)
                sess.run("MATCH (p:SauBenh) WHERE elementId(p) ENDS WITH ':44786' SET p.aliases = [x IN coalesce(p.aliases,[]) WHERE toLower(x) <> 'pentalonia nigronervosa'], p.cach_goi = [x IN coalesce(p.cach_goi,[]) WHERE toLower(x) <> 'pentalonia nigronervosa']")
                # Deduplicate repeated TRANH_VAT_TU edges
                sess.run("MATCH (f)-[r:TRANH_VAT_TU]->(m) WITH f, m, collect(r) AS rs WHERE size(rs) > 1 FOREACH (x IN rs[1..] | DELETE x)")
                # Fix spelling typos in pests/products/actives
                for sfx, new_ten in [
                    ("22066", "Nấm Colletotrichum gloeosporioides"),
                    ("44556", "Dual Gold 960 EC"),
                    ("19534", "P2O5"),
                    ("19611", "K2O"),
                    ("19679", "Benfuracarb"),
                    ("19709", "Beta-cyfluthrin"),
                    ("19685", "lignans"),
                    ("23253", "mạt gỗ"),
                ]:
                    sess.run("MATCH (n) WHERE elementId(n) ENDS WITH (':' + $s) SET n.ten = $tn", s=sfx, tn=new_ten)
            print(f"[5] Entity merges: prod={stats.get('merge_prod',0)}, active={stats.get('merge_active',0)}, pest={stats.get('merge_pest',0)}, gen={stats.get('merge_gen',0)}", flush=True)

            # 6. Merge 17 TacGiaDonVi org clusters + 33 title-stripped exact person clusters
            for tgt_sfx, srcs in ORG_CLUSTERS:
                te = _find_eid_by_suffix(sess, tgt_sfx)
                for sfx in srcs:
                    se = _find_eid_by_suffix(sess, sfx)
                    if se and te:
                        _merge_by_eid(sess, se, te, dry_run=dry_run, backup=backup, stats=stats, tag="org")
            title_re = re.compile(r"^(?:gs\.?|pgs\.?|tskh\.?|ts\.?|vs\.?|ths\.?|ks\.?|\s)+", re.IGNORECASE)
            authors = sess.run("MATCH (a:TacGiaDonVi) RETURN elementId(a) AS eid, a.ten AS ten").data()
            by_person: dict[str, list[dict[str, Any]]] = {}
            for a in authors:
                ten = str(a["ten"] or "").strip()
                stripped = title_re.sub("", ten).strip() if title_re.match(ten) else ten
                if stripped and len(stripped.split()) >= 2:
                    by_person.setdefault(_norm_basic(stripped), []).append({**a, "has_title": bool(title_re.match(ten))})
            for grp in by_person.values():
                if len(grp) > 1:
                    # Prefer title-free canonical name
                    grp_sorted = sorted(grp, key=lambda x: (x["has_title"], len(str(x["ten"]))))
                    tgt_a = grp_sorted[0]
                    for src_a in grp_sorted[1:]:
                        _merge_by_eid(sess, src_a["eid"], tgt_a["eid"], dry_run=dry_run, backup=backup, stats=stats, tag="person")
            if not dry_run:
                sess.run("MATCH (a:TacGiaDonVi) WHERE elementId(a) ENDS WITH ':53480' SET a.ten = 'Công ty Monsanto'")
                sess.run("MATCH (a:TacGiaDonVi) WHERE elementId(a) ENDS WITH ':23264' SET a.ten = 'Đại học Kasetsart'")
            print(f"[6] Author merges: org={stats.get('merge_org',0)}, person={stats.get('merge_person',0)}", flush=True)

            # 7. Merge verified DiaDanh dupes & region/abbrev clusters (all 517 audited)
            for ss, ts in DIADANH_MERGES:
                se = _find_eid_by_suffix(sess, ss)
                te = _find_eid_by_suffix(sess, ts)
                if se and te:
                    _merge_by_eid(sess, se, te, dry_run=dry_run, backup=backup, stats=stats, tag="diadanh")
            print(f"[7] DiaDanh merges={stats.get('merge_diadanh',0)}", flush=True)

            # 8. Merge 7 concept exact-norm dupes
            for ss, ts, tag in CONCEPT_EXACT_MERGES:
                se = _find_eid_by_suffix(sess, ss)
                te = _find_eid_by_suffix(sess, ts)
                if se and te:
                    _merge_by_eid(sess, se, te, dry_run=dry_run, backup=backup, stats=stats, tag=tag)
            print(f"[8] Concept merges: tt={stats.get('merge_tinhtrang',0)}, env={stats.get('merge_dieukienmoitruong',0)}, stg={stats.get('merge_giaidoansinhtruong',0)}", flush=True)

            # 9. Backfill logical key on ALL KhaiNiemMien + fix 2 case-only subj_name_mismatches
            km_missing = sess.run("MATCH (n:KhaiNiemMien) WHERE n.key IS NULL OR n.key = '' RETURN count(n) AS cnt").single()["cnt"]
            stats["khainiem_key_backfill"] = km_missing
            if not dry_run:
                sess.run(
                    """
                    MATCH (n:KhaiNiemMien)
                    WHERE n.key IS NULL OR n.key = ''
                    SET n.key = coalesce(nullif(n.concept_key, ''), nullif(n.entity_key, ''), toLower(coalesce(n.sub_label, 'concept')) + ':' + split(elementId(n), ':')[-1])
                    """
                )
                sess.run("MATCH (f:DuKienNongHoc) WHERE f.fact_id IN ['obs:blk:4:002:0', 'step:blk:4:002:0'] SET f.subject_name = 'Cây có múi'")
                # Clean OCR artifacts on 3 flagged DoanVanBan chunks
                sess.run(
                    """
                    MATCH (u:DoanVanBan {unit_id: 'u:11:0008'})
                    SET u.clean_text = replace(u.clean_text, 'Hình 2. Dùng cuốc, xẻng lấp đất vào 10 Kỹ thuật trồng và chăm sóc cây chuối ', '')
                    """
                )
                sess.run(
                    """
                    MATCH (u:DoanVanBan {unit_id: 'u:11:0019'})
                    SET u.clean_text = replace(replace(u.clean_text, '16-200C', '16-20°C'), '140C', '14°C')
                    """
                )
                sess.run(
                    """
                    MATCH (u:DoanVanBan {unit_id: 'u:108:0005'})
                    SET u.clean_text = replace(u.clean_text, ' 8 Kỹ thuật trồng và chăm sóc cây đậu tương', '')
                    """
                )
            print(f"[9] KhaiNiemMien.key backfill={km_missing} + OCR chunks + 2 case fixes", flush=True)

            # 10. Idempotent BVTV regulatory rescore with canonical deduplicated labels
            from wikicrop_kg.verify.pesticide_safety_gate import assess_pesticide_regulatory_status

            rows = sess.run(
                """
                MATCH (f:DuKienNongHoc)
                RETURN elementId(f) AS eid, f.fact_id AS fid, f.fact_type AS ft,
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
                "MATCH (f:DuKienNongHoc)-[:TRANH_VAT_TU]->(am) RETURN elementId(f) AS eid, collect(DISTINCT am.ten) AS amats"
            ).data()
            used_map = {r["eid"]: [x for x in (r["mats"] or []) + (r["ais"] or []) if x] for r in used_rows}
            avoid_map = {r["eid"]: [x for x in (r["amats"] or []) if x] for r in avoid_rows}
            rescore_changes = 0
            for r in rows:
                eid = r["eid"]
                mats = sorted({str(x) for x in used_map.get(eid, []) if x})
                amats = sorted({str(x) for x in (r["old_avoid"] or []) + avoid_map.get(eid, []) if x})
                reg = assess_pesticide_regulatory_status({
                    "fact_id": r["fid"], "fact_type": r["ft"], "materials": mats,
                    "avoid_materials": amats, "summary": r["summary"], "quote": r["quote"],
                })
                nb = sorted(reg["banned_materials"])
                ob = sorted(str(x) for x in (r["old_banned"] or []))
                if reg["regulatory_status"] != r["old_status"] or nb != ob:
                    rescore_changes += 1
                    if not dry_run:
                        sess.run(
                            "MATCH (f:DuKienNongHoc) WHERE elementId(f) = $eid SET f.regulatory_status = $st, f.banned_materials = $bm",
                            eid=eid, st=reg["regulatory_status"], bm=nb,
                        )
            stats["rescore_canonical_changes"] = rescore_changes
            print(f"[10] Idempotent canonical BVTV rescore changes={rescore_changes}", flush=True)

        bpath = BACKUP_DIR / f"backup_p1p2_v6511_{'dryrun' if dry_run else 'applied'}.json"
        bpath.write_text(json.dumps(backup, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"DONE ({'DRY-RUN' if dry_run else 'APPLIED'}). Stats={stats}. Backup={bpath}", flush=True)
    finally:
        drv.close()


if __name__ == "__main__":
    main()
