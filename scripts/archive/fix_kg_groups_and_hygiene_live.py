"""Vệ sinh & hoàn thiện liên kết `:NhomCay`, `:PhanLoaiSinhHoc` và gắn cờ `is_reference_section` trên Neo4j live.

Script hoàn toàn tất định, idempotent, 0 lời gọi LLM, dựa trên dữ liệu có sẵn trong Neo4j
và `data/stage1_v60/pages.jsonl`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader

# Danh sách :NhomCay chuẩn duy nhất trên Neo4j
CANONICAL_GROUPS: dict[str, str] = {
    "nhomcay:cay_luong_thuc": "Cây lương thực",
    "nhomcay:ngu_coc": "Ngũ cốc",
    "nhomcay:gia_ngu_coc": "Giả ngũ cốc",
    "nhomcay:cay_an_qua": "Cây ăn quả",
    "nhomcay:cay_co_mui": "Cây có múi",
    "nhomcay:cay_ho_dau": "Cây họ đậu",
    "nhomcay:cay_cu": "Cây lấy củ",
    "nhomcay:cay_cong_nghiep_ngan_ngay": "Cây công nghiệp ngắn ngày",
    "nhomcay:cay_cong_nghiep_dai_ngay": "Cây công nghiệp dài ngày",
    "nhomcay:cay_rau": "Cây rau",
    "nhomcay:ho_bau_bi": "Họ bầu, bí, dưa",
    "nhomcay:hoa_mau": "Hoa màu",
    "nhomcay:co_lam_thuc_an_cho_gia_suc": "Cây thức ăn chăn nuôi",
    "nhomcay:cay_huong_lieu": "Cây hương liệu",
}

# Ánh xạ nhóm gộp / đồng nghĩa -> danh sách nhóm chuẩn
MERGE_GROUP_MAP: dict[str, list[str]] = {
    "nhomcay:cay_an_qua_nhiet_doi": ["nhomcay:cay_an_qua"],
    "nhomcay:cay_an_qua_cay_cong_nghiep": ["nhomcay:cay_an_qua", "nhomcay:cay_cong_nghiep_dai_ngay"],
    "nhomcay:cay_luong_thuc_cay_cu": ["nhomcay:cay_luong_thuc", "nhomcay:cay_cu"],
    "nhomcay:cay_cong_nghiep_cay_hat": ["nhomcay:cay_cong_nghiep_dai_ngay"],
    "nhomcay:cay_cong_nghiep": ["nhomcay:cay_cong_nghiep_dai_ngay"],
    "nhomcay:ngu_coc_nho_hat": ["nhomcay:ngu_coc"],
    "nhomcay:cay_hoa_mau_ngan_ngay": ["nhomcay:hoa_mau"],
    "nhomcay:cay_ngan_ngay": ["nhomcay:hoa_mau"],
}

# Bổ sung ánh xạ cây -> nhóm chuẩn từ thực thể thật trong WikiCrop-KG
CROP_TO_GROUPS_BY_NORM: dict[str, list[str]] = {
    # Ngũ cốc & lương thực (Poaceae hạt + giả ngũ cốc)
    **{
        norm_vi_key(name): ["nhomcay:ngu_coc", "nhomcay:cay_luong_thuc"]
        for name in (
            "Lúa", "Lúa mì", "Lúa mì emmer", "lúa mì thường", "lúa mì đông",
            "Đại mạch", "Đại mạch hoang dại", "Lúa mạch đen", "Tiểu mạch lai",
            "Ngô", "Lúa miến", "lúa miến ngọt", "Kê Ý", "Kê ngón", "Kê nhỏ",
            "Kê chân vịt", "Kê proso", "Barnyard millet", "Coix", "lúa mùa",
        )
    },
    "kiều mạch": ["nhomcay:ngu_coc", "nhomcay:gia_ngu_coc", "nhomcay:cay_luong_thuc"],
    # Cây có múi & ăn quả (Rutaceae + quả)
    **{
        norm_vi_key(name): ["nhomcay:cay_co_mui", "nhomcay:cay_an_qua"]
        for name in ("Bưởi", "cam", "Chanh", "Chanh ba lá", "Chanh Volkameriana", "Quýt")
    },
    **{
        norm_vi_key(name): ["nhomcay:cay_an_qua"]
        for name in (
            "Xoài", "Sầu riêng", "Chuối", "Chuối rừng", "Chuối hột", "Mít",
            "Chôm chôm", "Đu đủ", "nhãn", "Ổi", "mận", "mận Java",
            "Măng cụt", "Mãng cầu", "Táo", "Dừa", "Dừa thường", "dừa nước",
            "Khóm", "Dưa hấu", "dưa hấu có hạt", "Thanh long",
        )
    },
    # Cây lấy củ & lương thực
    **{
        norm_vi_key(name): ["nhomcay:cay_cu", "nhomcay:cay_luong_thuc"]
        for name in ("Khoai lang", "Khoai tây", "Khoai mỡ", "sắn")
    },
    "cà rốt": ["nhomcay:cay_cu", "nhomcay:cay_rau"],
    # Công nghiệp ngắn ngày / dài ngày
    **{
        norm_vi_key(name): ["nhomcay:cay_cong_nghiep_ngan_ngay"]
        for name in ("Mía", "Lạc", "Đậu tương", "Bông", "Đay quả tròn", "đay quả dài", "Cải dầu", "Hướng dương", "Mè")
    },
    **{
        norm_vi_key(name): ["nhomcay:cay_cong_nghiep_dai_ngay"]
        for name in ("Điều", "Dừa", "Bạch đàn", "tre nứa")
    },
    # Cây rau
    **{
        norm_vi_key(name): ["nhomcay:cay_rau"]
        for name in (
            "Cà chua", "Cà tím", "Rau muống", "Bắp cải", "Cải xoăn", "Cải bẹ xanh",
            "Cải Siberia", "Cải củ Thụy Điển", "Đậu cô ve", "Đậu Hà Lan",
            "Đậu nành rau", "Bầu", "Bí", "Cải mù tạt", "Cải mù tạt Ấn Độ", "Chinese cabbage",
        )
    },
    # Họ bầu bí dưa
    **{
        norm_vi_key(name): ["nhomcay:ho_bau_bi"]
        for name in ("Dưa hấu", "dưa hấu có hạt", "Bầu", "Bí")
    },
    # Thức ăn chăn nuôi / hương liệu
    **{
        norm_vi_key(name): ["nhomcay:co_lam_thuc_an_cho_gia_suc"]
        for name in ("Cỏ Voi", "Cỏ Ruzi", "Cỏ Kudzu", "Cỏ rau trai", "Cỏ lồng vực", "Cỏ đuôi phượng")
    },
    "bạc hà": ["nhomcay:cay_huong_lieu"],
}

# Bổ sung họ thực vật (THUOC_PHAN_LOAI) còn thiếu cho các :CayTrong đã biết rõ phân loại học
MISSING_TAXON_FAMILY_MAP: dict[str, tuple[str, str]] = {
    "chanh": ("phanloaisinhhoc:rutaceae", "Rutaceae"),
    "chuối rừng": ("phanloaisinhhoc:musaceae", "Musaceae"),
    "chuối hột": ("phanloaisinhhoc:musaceae", "Musaceae"),
    "dưa hấu có hạt": ("phanloaisinhhoc:cucurbitaceae", "Cucurbitaceae"),
    "bầu": ("phanloaisinhhoc:cucurbitaceae", "Cucurbitaceae"),
    "dừa thường": ("phanloaisinhhoc:arecaceae", "Arecaceae"),
    "dừa nước": ("phanloaisinhhoc:arecaceae", "Arecaceae"),
    "khóm": ("phanloaisinhhoc:bromeliaceae", "Bromeliaceae"),
    "bạch đàn": ("phanloaisinhhoc:myrtaceae", "Myrtaceae"),
    "mận java": ("phanloaisinhhoc:myrtaceae", "Myrtaceae"),
    "nhãn": ("phanloaisinhhoc:sapindaceae", "Sapindaceae"),
    "brassica napus": ("phanloaisinhhoc:brassicaceae", "Brassicaceae"),
    "brassica rapa": ("phanloaisinhhoc:brassicaceae", "Brassicaceae"),
    "brassica carinata": ("phanloaisinhhoc:brassicaceae", "Brassicaceae"),
    "aegilops speltoides": ("phanloaisinhhoc:poaceae", "Poaceae"),
    "aegilops tauschii": ("phanloaisinhhoc:poaceae", "Poaceae"),
    "coix": ("phanloaisinhhoc:poaceae", "Poaceae"),
    "cỏ ruzi": ("phanloaisinhhoc:poaceae", "Poaceae"),
    "cỏ lồng vực": ("phanloaisinhhoc:poaceae", "Poaceae"),
    "cỏ đuôi phượng": ("phanloaisinhhoc:poaceae", "Poaceae"),
    "đu đủ": ("phanloaisinhhoc:caricaceae", "Caricaceae"),
    "mãng cầu": ("phanloaisinhhoc:annonaceae", "Annonaceae"),
    "cà rốt": ("phanloaisinhhoc:apiaceae", "Apiaceae"),
}

# Các nút trùng chéo nhãn với :NhomCay chuẩn cần chuyển cạnh rồi xóa
DUPLICATE_CROSS_LABEL_MAP: dict[str, str] = {
    "congdungsanpham:cay_luong_thuc": "nhomcay:cay_luong_thuc",
    "congdungsanpham:cay_ngu_coc": "nhomcay:ngu_coc",
    "phannhomgiong:cay_lay_cu": "nhomcay:cay_cu",
    "phannhomgiong:cay_cong_nghiep_ngan_ngay": "nhomcay:cay_cong_nghiep_ngan_ngay",
}


def _load_stage1_metadata(pages_path: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    cats_by_norm: dict[str, list[str]] = {}
    loai_by_norm: dict[str, str] = {}
    if not pages_path.exists():
        return cats_by_norm, loai_by_norm
    for line in pages_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        t_norm = norm_vi_key(str(obj.get("title") or ""))
        if not t_norm:
            continue
        cats = [str(c).strip() for c in (obj.get("categories") or []) if str(c).strip()]
        if cats:
            cats_by_norm[t_norm] = cats
        lg = str((obj.get("infobox") or {}).get("LoaiGiong") or "").strip()
        if lg:
            loai_by_norm[t_norm] = lg
    return cats_by_norm, loai_by_norm


def _transfer_duplicate_node_edges(sess: Any, dup_key: str, target_key: str) -> int:
    """Chuyển liên kết DUNG_DE / BAO_GOM từ nút trùng chéo nhãn về :NhomCay chuẩn rồi xóa nút cũ."""
    exists = sess.run(
        "MATCH (d) WHERE coalesce(d.concept_key, d.key, '') = $dk RETURN count(d) AS c",
        dk=dup_key,
    ).single()
    if not exists or not exists["c"]:
        return 0
    # Với CayTrong/GiongCay nối tới nút trùng qua DUNG_DE hoặc BAO_GOM -> gắn (target)-[:BAO_GOM]->(c)
    sess.run(
        """
        MATCH (d), (g:NhomCay {key: $gk})
        WHERE coalesce(d.concept_key, d.key, '') = $dk
        OPTIONAL MATCH (c:CayTrong|GiongCay)-[:DUNG_DE]->(d)
        FOREACH (_ IN CASE WHEN c IS NOT NULL THEN [1] ELSE [] END |
            MERGE (g)-[:BAO_GOM]->(c)
        )
        """,
        dk=dup_key,
        gk=target_key,
    )
    sess.run(
        """
        MATCH (d), (g:NhomCay {key: $gk})
        WHERE coalesce(d.concept_key, d.key, '') = $dk
        OPTIONAL MATCH (d)-[:BAO_GOM]->(m:CayTrong|GiongCay)
        FOREACH (_ IN CASE WHEN m IS NOT NULL THEN [1] ELSE [] END |
            MERGE (g)-[:BAO_GOM]->(m)
        )
        """,
        dk=dup_key,
        gk=target_key,
    )
    sess.run(
        """
        MATCH (d) WHERE coalesce(d.concept_key, d.key, '') = $dk
        DETACH DELETE d
        """,
        dk=dup_key,
    )
    return 1


def main() -> None:
    import os as _archive_os

    if _archive_os.environ.get("WIKICROP_ALLOW_ARCHIVED_SCRIPT") != "1":
        raise RuntimeError(
            "Archived dangerous Neo4j mutator; set WIKICROP_ALLOW_ARCHIVED_SCRIPT=1 to override."
        )
    pages_path = Path("data/stage1_v60/pages.jsonl")
    cats_by_norm, loai_by_norm = _load_stage1_metadata(pages_path)

    loader = Neo4jV51Loader()
    try:
        with loader.driver.session(database=loader.database) as sess:
            # 1) Tạo / chuẩn hóa toàn bộ :NhomCay chuẩn
            for gk, gname in CANONICAL_GROUPS.items():
                sess.run(
                    """
                    MERGE (g:NhomCay {key: $k})
                    SET g:ThucTheCayTrong, g.ten = $ten
                    """,
                    k=gk,
                    ten=gname,
                )

            # 2) Gắn nhãn is_reference_section cho đoạn mục Tham khảo / Truy cập ngày
            ref_res = sess.run(
                """
                MATCH (u:DoanVanBan)
                WHERE toLower(coalesce(u.heading_path, u.section_path, '')) CONTAINS 'tham khảo'
                   OR u.clean_text CONTAINS 'Truy cập ngày'
                SET u.is_reference_section = true
                RETURN count(u) AS flagged
                """
            ).single()
            print(f"[A3] Flagged is_reference_section={ref_res['flagged'] if ref_res else 0}")

            # 3) Chuyển & hợp nhất các nhóm :NhomCay gộp/đồng nghĩa
            for old_k, new_keys in MERGE_GROUP_MAP.items():
                for nk in new_keys:
                    sess.run(
                        """
                        MATCH (old:NhomCay {key: $ok})-[:BAO_GOM]->(m), (ng:NhomCay {key: $nk})
                        MERGE (ng)-[:BAO_GOM]->(m)
                        """,
                        ok=old_k,
                        nk=nk,
                    )
                    sess.run(
                        """
                        MATCH (m)-[r]->(old:NhomCay {key: $ok}), (ng:NhomCay {key: $nk})
                        WHERE type(r) IN ['XEN_CANH_VOI', 'LUAN_CANH_VOI', 'SU_DUNG_VAT_TU']
                        WITH m, ng, type(r) AS rt
                        CALL (m, ng, rt) {
                            WITH m, ng, rt WHERE rt = 'XEN_CANH_VOI' MERGE (m)-[:XEN_CANH_VOI]->(ng)
                            UNION
                            WITH m, ng, rt WHERE rt = 'LUAN_CANH_VOI' MERGE (m)-[:LUAN_CANH_VOI]->(ng)
                            UNION
                            WITH m, ng, rt WHERE rt = 'SU_DUNG_VAT_TU' MERGE (m)-[:SU_DUNG_VAT_TU]->(ng)
                        }
                        """,
                        ok=old_k,
                        nk=nk,
                    )
                sess.run("MATCH (old:NhomCay {key: $ok}) DETACH DELETE old", ok=old_k)

            # 4) Chuyển nút trùng chéo nhãn (CongDungSanPham / PhanNhomGiong -> NhomCay)
            moved = 0
            for dup_k, tgt_k in DUPLICATE_CROSS_LABEL_MAP.items():
                moved += _transfer_duplicate_node_edges(sess, dup_k, tgt_k)
            print(f"[A1] Deduplicated cross-label group clones={moved}")

            # 5) Backfill THUOC_PHAN_LOAI còn thiếu trên :CayTrong (từ giống con + bản đồ xác minh)
            prop_tax = sess.run(
                """
                MATCH (c:CayTrong)-[:BAO_GOM]->(:GiongCay)-[:THUOC_PHAN_LOAI]->(t:PhanLoaiSinhHoc)
                WHERE NOT (c)-[:THUOC_PHAN_LOAI]->(:PhanLoaiSinhHoc)
                MERGE (c)-[:THUOC_PHAN_LOAI]->(t)
                RETURN count(DISTINCT c) AS cnt
                """
            ).single()
            print(f"[A2] Propagated taxonomy from variety->crop={prop_tax['cnt'] if prop_tax else 0}")

            # Đảm bảo các họ mới hợp lệ tồn tại với rank='ho'
            for tk, tname in set(MISSING_TAXON_FAMILY_MAP.values()):
                sess.run(
                    """
                    MERGE (t:PhanLoaiSinhHoc {taxon_key: $tk})
                    SET t:ThucTheCayTrong, t.ten = coalesce(t.ten, $tname), t.rank = 'ho'
                    """,
                    tk=tk,
                    tname=tname,
                )

            all_crops = sess.run("MATCH (c:CayTrong) RETURN c.crop_key AS k, c.ten AS ten").data()
            tax_added = 0
            grp_added = 0
            for row in all_crops:
                ck = str(row["k"] or "")
                cname = str(row["ten"] or "")
                cn = norm_vi_key(cname)
                if not ck or not cn:
                    continue
                if cn in MISSING_TAXON_FAMILY_MAP:
                    tk, _tn = MISSING_TAXON_FAMILY_MAP[cn]
                    sess.run(
                        """
                        MATCH (c:CayTrong {crop_key: $ck}), (t:PhanLoaiSinhHoc {taxon_key: $tk})
                        MERGE (c)-[:THUOC_PHAN_LOAI]->(t)
                        """,
                        ck=ck,
                        tk=tk,
                    )
                    tax_added += 1

                # Gắn thuộc tính metadata stage1 nếu có
                cats = cats_by_norm.get(cn)
                lg = loai_by_norm.get(cn)
                if cats or lg:
                    sess.run(
                        """
                        MATCH (c:CayTrong {crop_key: $ck})
                        SET c.categories = coalesce($cats, c.categories),
                            c.loai_giong_infobox = coalesce($lg, c.loai_giong_infobox)
                        """,
                        ck=ck,
                        cats=cats,
                        lg=lg,
                    )

                target_groups = list(CROP_TO_GROUPS_BY_NORM.get(cn, []))
                if cats:
                    cat_str = " ".join(norm_vi_key(x) for x in cats)
                    if "cây ăn quả" in cat_str and "nhomcay:cay_an_qua" not in target_groups:
                        target_groups.append("nhomcay:cay_an_qua")
                    if "cây củ" in cat_str and "nhomcay:cay_cu" not in target_groups:
                        target_groups.append("nhomcay:cay_cu")
                    if "cây lấy đường" in cat_str and "nhomcay:cay_cong_nghiep_ngan_ngay" not in target_groups:
                        target_groups.append("nhomcay:cay_cong_nghiep_ngan_ngay")
                    if "cây thức ăn chăn nuôi" in cat_str and "nhomcay:co_lam_thuc_an_cho_gia_suc" not in target_groups:
                        target_groups.append("nhomcay:co_lam_thuc_an_cho_gia_suc")
                    if "cây hương liệu" in cat_str and "nhomcay:cay_huong_lieu" not in target_groups:
                        target_groups.append("nhomcay:cay_huong_lieu")
                for gk in target_groups:
                    sess.run(
                        """
                        MATCH (g:NhomCay {key: $gk}), (c:CayTrong {crop_key: $ck})
                        MERGE (g)-[:BAO_GOM]->(c)
                        """,
                        gk=gk,
                        ck=ck,
                    )
                    grp_added += 1

            print(f"[A2] Verified family links applied={tax_added} | Crop->Group mappings applied={grp_added}")

            # 6) Toàn bộ Fabaceae -> nhomcay:cay_ho_dau
            fab_res = sess.run(
                """
                MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:fabaceae'})-[:BAO_GOM*0..4]->(leaf)<-[:THUOC_PHAN_LOAI]-(c:CayTrong),
                      (g:NhomCay {key: 'nhomcay:cay_ho_dau'})
                MERGE (g)-[:BAO_GOM]->(c)
                RETURN count(DISTINCT c) AS cnt
                """
            ).single()
            print(f"[A1] Fabaceae -> cay_ho_dau linked={fab_res['cnt'] if fab_res else 0}")

            # 7) Toàn bộ Rutaceae -> cay_co_mui & cay_an_qua
            rut_res = sess.run(
                """
                MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:rutaceae'})-[:BAO_GOM*0..4]->(leaf)<-[:THUOC_PHAN_LOAI]-(c:CayTrong),
                      (g1:NhomCay {key: 'nhomcay:cay_co_mui'}),
                      (g2:NhomCay {key: 'nhomcay:cay_an_qua'})
                MERGE (g1)-[:BAO_GOM]->(c)
                MERGE (g2)-[:BAO_GOM]->(c)
                RETURN count(DISTINCT c) AS cnt
                """
            ).single()
            print(f"[A1] Rutaceae -> cay_co_mui & cay_an_qua linked={rut_res['cnt'] if rut_res else 0}")

            # 8) Đẩy ngược liên kết (g:NhomCay)-[:BAO_GOM]->(v:GiongCay)<-[:BAO_GOM]-(c:CayTrong) lên c
            prop_grp = sess.run(
                """
                MATCH (g:NhomCay)-[:BAO_GOM]->(v:GiongCay)<-[:BAO_GOM]-(c:CayTrong)
                WHERE g.key IN $canon_keys
                MERGE (g)-[:BAO_GOM]->(c)
                RETURN count(DISTINCT c) AS cnt
                """,
                canon_keys=list(CANONICAL_GROUPS.keys()),
            ).single()
            print(f"[A1] Propagated NhomCay from variety->crop={prop_grp['cnt'] if prop_grp else 0}")

            # 9) Xóa :NhomCay rỗng (0 thành viên BAO_GOM và không thuộc danh sách chuẩn)
            del_empty = sess.run(
                """
                MATCH (g:NhomCay)
                WHERE NOT (g)-[:BAO_GOM]->() AND NOT g.key IN $canon_keys
                DETACH DELETE g
                RETURN count(g) AS cnt
                """,
                canon_keys=list(CANONICAL_GROUPS.keys()),
            ).single()
            print(f"[A1] Deleted empty non-canonical NhomCay={del_empty['cnt'] if del_empty else 0}")

            # 10) Báo cáo kiểm chứng sau chạy
            summary = sess.run(
                """
                MATCH (g:NhomCay)
                OPTIONAL MATCH (g)-[:BAO_GOM]->(c:CayTrong)
                OPTIONAL MATCH (c)-[:BAO_GOM]->(v:GiongCay)
                RETURN g.key AS k, g.ten AS ten, count(DISTINCT c) AS crops, count(DISTINCT v) AS vars
                ORDER BY crops DESC, vars DESC
                """
            ).data()
            print("\n=== FINAL NHOM_CAY ===")
            for r in summary:
                print(f"  {r['k']:36s} | {r['ten']:28s} | crops={r['crops']:2d} vars={r['vars']:3d}")

            orphans = sess.run("MATCH (n) WHERE NOT (n)--() RETURN count(n) AS cnt").single()
            rut_check = sess.run(
                "MATCH (t:PhanLoaiSinhHoc {taxon_key: 'phanloaisinhhoc:rutaceae'})-[:BAO_GOM*0..4]->(leaf)<-[:THUOC_PHAN_LOAI]-(c:CayTrong) "
                "RETURN count(DISTINCT c) AS cnt, collect(DISTINCT c.ten) AS crops"
            ).single()
            no_grp = sess.run(
                "MATCH (c:CayTrong) WHERE NOT (:NhomCay)-[:BAO_GOM]->(c) RETURN count(c) AS cnt"
            ).single()
            print(f"\nORPHAN_NODES={orphans['cnt']} | CAY_WITHOUT_GROUP={no_grp['cnt']} | RUTACEAE={dict(rut_check)}")
    finally:
        loader.close()


if __name__ == "__main__":
    sys.exit(main() or 0)
