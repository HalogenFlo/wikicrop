"""Các bước hậu xử lý tất định WikiCrop-KG v5.3/v5.4 (Taxonomy, Curation, Polarity, Schema Contract & Provenance)."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from wikicrop_kg.canonicalize.curation_rules import load_curation_v54, load_curation_v55
from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer
from wikicrop_kg.canonicalize.taxonomy_guard import normalize_taxon_rank_and_name
from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed

_RANK_ORDER: dict[str, int] = {
    "gioi": 0,
    "nhanh": 1,
    "bo": 2,
    "ho": 3,
    "chi": 4,
    "loai": 5,
}

_NON_REL_LABELS: frozenset[str] = frozenset({
    "TaiLieuNguon",
    "DoanVanBan",
    "TheLoaiWiki",
    "PhienChay",
    "QuanSatTinhTrang",
    "HuongDanDacTri",
    "BuocCanhTac",
    "CongDong",
})

_RELATIVE_DELTA_RE = re.compile(
    r"(?i)(?<!không\s)(?:\b(?:chậm|sớm|cao|thấp|dài|ngắn|nhiều|ít|nặng|nhẹ|tăng|giảm|vượt)\s+hơn\b"
    r"|\bmức\s+tăng\b|\bgiảm\s+năng\s+suất\b|\btăng\s+thêm\b|\bgiảm\s+đi\b"
    r"|\bvượt\s+(?:đối\s+chứng|giống)\b"
    r"|\bso\s+với\s+(?:đối\s+chứng|giống)\b)"
)
_NEGATIVE_ABS_THRESHOLD_RE = re.compile(
    r"(?i)^(?:không\s+(?:ít|nhiều|lớn|nhỏ|cao|thấp)\s+hơn|tối\s+(?:thiểu|đa))\b"
)
_RELATIVE_RATIO_RE = re.compile(r"(?i)\bgấp\s+\d+(?:[.,]\d+)?\s*lần\b")

_ADVERSE_CONDITION_KEYWORDS: tuple[str, ...] = (
    "biến đổi khí hậu",
    "xâm nhập mặn",
    "hạn hán",
    "khô hạn",
    "đất hạn",
    "khô nóng",
    "ngập úng",
    "úng ngập",
    "phèn",
    "sương muối",
    "rét",
    "bão",
    "lũ",
    "mặn",
    "chua",
    "kiềm",
    "nắng gắt",
    "mưa nhiều",
)

_ADVERSE_NEG_RE = re.compile(
    r"(?i)\b(?:thách\s+thức|đối\s+mặt|bất\s+lợi|bị\s+hại|thiệt\s+hại|ảnh\s+hưởng|rủi\s+ro|"
    r"hạn\s+chế\s+ở|khó\s+khăn|mẫn\s+cảm|nhạy\s+cảm|kém\s+chịu|không\s+chịu|không\s+thích|"
    r"dễ\s+bị|nguy\s+cơ|tác\s+động\s+tiêu\s+cực|suy\s+giảm|tổn\s+thất|tránh\s+phun|tránh\s+lúc)\b"
)

_ADVERSE_POS_RE = re.compile(
    r"(?i)\b(?:chịu\s+(?:được|hạn|mặn|phèn|rét|lạnh|úng|nóng|khô|bão|tốt|khá|trung\s+bình|mạnh|cao|đựng)|"
    r"chống\s+chịu|thích\s+(?:nghi|hợp|ứng)|phù\s+hợp|thuận\s+lợi|sinh\s+trưởng\s+(?:mạnh|tốt|ổn\s+định)|"
    r"phát\s+triển\s+(?:mạnh|tốt|rộ)|phân\s+hoá\s+mầm\s+hoa|hình\s+thành\s+mầm\s+hoa|ít\s+bị\s+ảnh\s+hưởng|ưa\s+ẩm)\b"
)


def infer_relative_comparison_type(raw_value: str, quote: str = "", current: str = "absolute") -> str:
    """Phát hiện giá trị so sánh tương đối (vd 'chậm hơn 2 tháng', 'cao gấp 2 lần') khi LLM để 'absolute'."""
    cur = (current or "absolute").strip() or "absolute"
    if cur != "absolute":
        return cur
    rv = re.sub(r"\s+", " ", (raw_value or "").strip())
    if not rv:
        return cur
    if _RELATIVE_RATIO_RE.search(rv):
        return "relative_ratio"
    if _NEGATIVE_ABS_THRESHOLD_RE.match(rv):
        return cur
    if _RELATIVE_DELTA_RE.search(rv):
        return "relative_delta"
    return cur


def _taxon_rank_from_key_or_node(tkey: str, node: dict[str, Any] | None = None) -> str:
    if tkey == "taxon:plantae":
        return "gioi"
    m = re.match(r"^taxon:(gioi|nhanh|bo|ho|chi|loai):", tkey)
    if m:
        return m.group(1)
    if node and node.get("rank"):
        return str(node["rank"]).strip().lower()
    return ""


def _rewrite_node_refs_in_edges(
    edges: list[dict[str, Any]],
    old_label: str,
    old_key: str,
    new_label: str,
    new_key_field: str,
    new_key: str,
) -> None:
    for e in edges:
        if e["src_label"] == old_label and e["src_key"] == old_key:
            e["src_label"] = new_label
            e["src_key_field"] = new_key_field
            e["src_key"] = new_key
        if e["dst_label"] == old_label and e["dst_key"] == old_key:
            e["dst_label"] = new_label
            e["dst_key_field"] = new_key_field
            e["dst_key"] = new_key


def apply_curation_v53(
    *,
    crops_map: dict[str, dict[str, Any]],
    crop_aliases_map: dict[str, set[str]],
    crop_taxon_meta: dict[str, tuple[str, str]],
    crop_first_pid: dict[str, int],
    crop_groups_map: dict[str, dict[str, Any]],
    group_first_pid: dict[str, int],
    group_aliases_map: dict[str, set[str]],
    page_primary_subject: dict[int, tuple[str, str, str]],
    edc: EdcCanonicalizer,
    concept_first_pid: dict[str, int],
    edges: list[dict[str, Any]],
    taxa_map: dict[str, dict[str, Any]] | None = None,
    varieties_map: dict[str, dict[str, Any]] | None = None,
    variety_aliases_map: dict[str, set[str]] | None = None,
    variety_first_pid: dict[str, int] | None = None,
    variety_subgroups_map: dict[str, dict[str, Any]] | None = None,
    curation: dict[str, Any] | None = None,
) -> None:
    """Áp dụng curation tường minh v5.3/v5.4/v5.5: chuẩn hóa <=14 NhomCay, gộp/chuyển nhãn CayTrong, tên Việt & vai_tro."""
    cur = curation or load_curation_v54()
    nhom_map: dict[str, dict[str, Any]] = cur["nhom_alias_to_canon"]

    # 1) Chuẩn hóa toàn bộ NhomCay về <= 14 nhóm chuẩn
    if nhom_map and crop_groups_map:
        for gk in list(crop_groups_map.keys()):
            gnode = crop_groups_map[gk]
            canon = nhom_map.get(norm_vi_key(gnode.get("ten", "")))
            if not canon:
                continue
            target_k = canon["key"]
            target_ten = canon["ten"]
            if gk == target_k:
                gnode["ten"] = target_ten
                continue
            crop_groups_map.setdefault(target_k, {"key": target_k, "ten": target_ten})
            if gk in group_first_pid and target_k not in group_first_pid:
                group_first_pid[target_k] = group_first_pid[gk]
            if gnode.get("ten") and gnode["ten"] != target_ten:
                group_aliases_map.setdefault(target_k, set()).add(gnode["ten"])
            group_aliases_map.setdefault(target_k, set()).update(group_aliases_map.pop(gk, set()))
            crop_groups_map.pop(gk, None)
            _rewrite_node_refs_in_edges(edges, "NhomCay", gk, "NhomCay", "key", target_k)
            for pid, subj in list(page_primary_subject.items()):
                if subj == ("NhomCay", "key", gk):
                    page_primary_subject[pid] = ("NhomCay", "key", target_k)

        # Loại bỏ 2 nhóm không chuẩn (Điều 'Cây hạt' & 'Cải dầu' vốn là tên cây trồng) để NhomCay <= 14 & tránh va chạm xuyên nhãn
        drop_invalid_groups = {"group:cay_hat", "group:cai_dau"} & set(crop_groups_map.keys())
        if drop_invalid_groups:
            for dg in drop_invalid_groups:
                crop_groups_map.pop(dg, None)
                group_aliases_map.pop(dg, None)
                group_first_pid.pop(dg, None)
            edges[:] = [
                e for e in edges
                if not (
                    (e["src_label"] == "NhomCay" and e["src_key"] in drop_invalid_groups)
                    or (e["dst_label"] == "NhomCay" and e["dst_key"] in drop_invalid_groups)
                )
            ]

    # 2) Chuyển nhãn các CayTrong phi cây trồng hoặc trùng cấp giống/taxon
    reclass_cfg: dict[str, dict[str, str]] = cur["crop_reclassifications"]
    if reclass_cfg:
        for ckey in list(crops_map.keys()):
            cnode = crops_map[ckey]
            rule = reclass_cfg.get(norm_vi_key(cnode.get("ten", "")))
            if not rule:
                continue
            tgt_lbl = rule["target_label"]
            tgt_ten = rule["target_ten"]
            if tgt_lbl == "GiongCay" and varieties_map is not None and rule["target_key"] not in varieties_map:
                # Chỉ chuyển sang GiongCay khi nút giống đích thật sự tồn tại trong corpus
                continue
            aliases = crop_aliases_map.pop(ckey, set())
            src_pid = crop_first_pid.pop(ckey, None)
            crop_taxon_meta.pop(ckey, None)
            crops_map.pop(ckey, None)

            if tgt_lbl == "NhomCay":
                tgt_key = rule["target_key"]
                tgt_kf = "key"
                crop_groups_map.setdefault(tgt_key, {"key": tgt_key, "ten": tgt_ten})
                if src_pid is not None:
                    group_first_pid.setdefault(tgt_key, src_pid)
                if cnode["ten"] != tgt_ten:
                    group_aliases_map.setdefault(tgt_key, set()).add(cnode["ten"])
                group_aliases_map.setdefault(tgt_key, set()).update(aliases)
            elif tgt_lbl == "PhanLoaiSinhHoc":
                tgt_key = rule["target_key"]
                tgt_kf = "taxon_key"
                if taxa_map is not None and tgt_key not in taxa_map:
                    rk = _taxon_rank_from_key_or_node(tgt_key) or "Chi"
                    taxa_map[tgt_key] = {"taxon_key": tgt_key, "rank": rk.capitalize(), "ten": tgt_ten, "ncbi_txid": ""}
            elif tgt_lbl == "GiongCay":
                tgt_key = rule["target_key"]
                tgt_kf = "variety_key"
                if variety_aliases_map is not None:
                    v_al = variety_aliases_map.setdefault(tgt_key, set())
                    if cnode["ten"] != tgt_ten:
                        v_al.add(cnode["ten"])
                    v_al.update(aliases)
                if variety_first_pid is not None and src_pid is not None:
                    variety_first_pid.setdefault(tgt_key, src_pid)
            else:
                tgt_key = edc.canonicalize_domain_concept(
                    tgt_lbl, tgt_ten, extra_aliases=sorted(aliases | {cnode["ten"]})
                )
                tgt_kf = "concept_key"
                if src_pid is not None:
                    concept_first_pid.setdefault(tgt_key, src_pid)

            for pid, subj in list(page_primary_subject.items()):
                if subj == ("CayTrong", "crop_key", ckey):
                    page_primary_subject[pid] = (tgt_lbl, tgt_kf, tgt_key)

            new_edges: list[dict[str, Any]] = []
            for e in edges:
                is_src = e["src_label"] == "CayTrong" and e["src_key"] == ckey
                is_dst = e["dst_label"] == "CayTrong" and e["dst_key"] == ckey
                if is_src and e["rel_type"] == "THUOC_PHAN_LOAI" and e["dst_label"] == "PhanLoaiSinhHoc" and (
                    e["dst_key"] == "taxon:plantae" or tgt_lbl not in {"NhomCay", "GiongCay"}
                ):
                    continue
                if tgt_lbl == "PhanLoaiSinhHoc" and is_dst and e["rel_type"] == "CO_NGUON_GOC_TU":
                    e = dict(e)
                    e["dst_label"], e["dst_key_field"], e["dst_key"] = tgt_lbl, tgt_kf, tgt_key
                    new_edges.append(e)
                    continue
                if tgt_lbl == "CongDungSanPham":
                    if is_src and e["rel_type"] in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
                        e = dict(e)
                        if norm_vi_key(cnode["ten"]) == "gạo" and "crop:lua:oryza_sativa" in crops_map:
                            e["src_label"], e["src_key_field"], e["src_key"] = "CayTrong", "crop_key", "crop:lua:oryza_sativa"
                        elif norm_vi_key(cnode["ten"]) == "đậu khô" and "group:cay_ho_dau" in crop_groups_map:
                            e["src_label"], e["src_key_field"], e["src_key"] = "NhomCay", "key", "group:cay_ho_dau"
                        else:
                            e["src_label"], e["src_key_field"], e["src_key"] = tgt_lbl, tgt_kf, tgt_key
                        new_edges.append(e)
                        continue
                    if is_src and e["rel_type"] == "DUNG_DE":
                        continue
                    if is_dst and e["rel_type"] in {"BAO_GOM", "LUAN_CANH_VOI", "XEN_CANH_VOI"}:
                        if e["src_label"] in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                            e = dict(e)
                            e["rel_type"] = "DUNG_DE"
                        else:
                            continue
                if is_src:
                    e = dict(e)
                    e["src_label"], e["src_key_field"], e["src_key"] = tgt_lbl, tgt_kf, tgt_key
                if is_dst:
                    e = dict(e)
                    e["dst_label"], e["dst_key_field"], e["dst_key"] = tgt_lbl, tgt_kf, tgt_key
                if e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"]:
                    continue
                new_edges.append(e)
            edges[:] = new_edges

    # 3) Gộp các cặp CayTrong đồng nghĩa hoặc chuẩn hóa key đã kiểm chứng
    merge_cfg: dict[str, dict[str, str]] = cur["crop_merge_by_source"]
    if merge_cfg:
        by_norm_ckey = {norm_vi_key(v["ten"]): k for k, v in crops_map.items()}
        for ckey in list(crops_map.keys()):
            if ckey not in crops_map:
                continue
            cnode = crops_map[ckey]
            m_rule = merge_cfg.get(norm_vi_key(cnode.get("ten", "")))
            if not m_rule:
                continue
            tgt_key = m_rule["target_key"]
            if tgt_key == ckey:
                cnode["ten"] = m_rule["target_ten"]
                continue
            if tgt_key not in crops_map:
                # Nếu key đích chưa tồn tại trong crops_map (vd đổi từ vigna_mungo -> vigna_unguiculata hoặc :extracted -> :brassica_juncea)
                same_ten_k = by_norm_ckey.get(norm_vi_key(m_rule["target_ten"]), "")
                if same_ten_k and same_ten_k != ckey and same_ten_k in crops_map:
                    tgt_key = same_ten_k
                elif norm_vi_key(cnode.get("ten", "")) == norm_vi_key(m_rule["target_ten"]):
                    # Đổi tên key trực tiếp cho cùng cây trồng chuẩn hóa
                    moved = crops_map.pop(ckey)
                    moved["crop_key"] = tgt_key
                    moved["ten"] = m_rule["target_ten"]
                    crops_map[tgt_key] = moved
                    crop_aliases_map.setdefault(tgt_key, set()).update(crop_aliases_map.pop(ckey, set()))
                    if ckey in crop_first_pid:
                        crop_first_pid.setdefault(tgt_key, crop_first_pid.pop(ckey))
                    if ckey in crop_taxon_meta:
                        crop_taxon_meta.setdefault(tgt_key, crop_taxon_meta.pop(ckey))
                    by_norm_ckey[norm_vi_key(moved["ten"])] = tgt_key
                    _rewrite_node_refs_in_edges(edges, "CayTrong", ckey, "CayTrong", "crop_key", tgt_key)
                    for pid, subj in list(page_primary_subject.items()):
                        if subj == ("CayTrong", "crop_key", ckey):
                            page_primary_subject[pid] = ("CayTrong", "crop_key", tgt_key)
                    continue
                else:
                    continue
            if tgt_key == ckey or tgt_key not in crops_map:
                continue
            crops_map.pop(ckey, None)
            al = crop_aliases_map.setdefault(tgt_key, set())
            if cnode.get("ten") and cnode["ten"] != crops_map[tgt_key]["ten"]:
                al.add(cnode["ten"])
            al.update(crop_aliases_map.pop(ckey, set()))
            if ckey in crop_first_pid:
                crop_first_pid.setdefault(tgt_key, crop_first_pid.pop(ckey))
            crop_taxon_meta.pop(ckey, None)
            _rewrite_node_refs_in_edges(edges, "CayTrong", ckey, "CayTrong", "crop_key", tgt_key)
            for pid, subj in list(page_primary_subject.items()):
                if subj == ("CayTrong", "crop_key", ckey):
                    page_primary_subject[pid] = ("CayTrong", "crop_key", tgt_key)

    # 4) Việt hóa tên CayTrong tiếng Anh/Latin & gắn vai_tro
    en_to_vi: dict[str, str] = cur["crop_english_to_vi"]
    role_map: dict[str, str] = cur["crop_role_by_norm"]
    for ckey, cnode in crops_map.items():
        orig_ten = str(cnode.get("ten") or "")
        nk = norm_vi_key(orig_ten)
        if nk in en_to_vi:
            vi_ten = en_to_vi[nk]
            if vi_ten != orig_ten:
                crop_aliases_map.setdefault(ckey, set()).add(orig_ten)
                cnode["ten"] = vi_ten
                nk = norm_vi_key(vi_ten)
        cnode["vai_tro"] = role_map.get(norm_vi_key(orig_ten)) or role_map.get(nk) or "cay_trong"

    # 4b) Dọn alias nhiễm chéo & cạnh taxon gắn sai trên CayTrong (v5.4 vòng 2)
    bad_crop_aliases: dict[str, set[str]] = {
        "crop:ca_chua:extracted": {"cà"},
        "crop:dau_co_ve:phaseolus_vulgaris": {"đậu đũa", "vigna unguiculata subsp. sesquipedalis"},
        "crop:man:syzygium_samarangense": {"roi đỏ", "mận điều", "roi hoa đỏ"},
        "crop:dieu:anacardium_occidentale": {"anacardium curatellifolium a.st.-hil."},
    }
    global_garbage_aliases = {"جوز هندي", "quả cứng vĩ đại của ấn độ", "sự sống", "thịt không xương"}
    for ckey in list(crop_aliases_map.keys()):
        bad_set = global_garbage_aliases | bad_crop_aliases.get(ckey, set())
        bad_norms = {norm_vi_key(x) for x in bad_set if norm_vi_key(x)}
        crop_aliases_map[ckey] = {
            a for a in crop_aliases_map[ckey]
            if a.strip().casefold() not in bad_set and norm_vi_key(a) not in bad_norms
        }

    edges[:] = [
        e for e in edges
        if not (
            e["rel_type"] == "THUOC_PHAN_LOAI"
            and (
                (e["src_key"] == "crop:dau_co_ve:phaseolus_vulgaris" and e["dst_key"] == "taxon:chi:vigna")
                or (e["src_key"].startswith("crop:mit_to_nu:") and e["dst_key"] == "taxon:loai:artocarpus_heterophyllus")
                or (e["src_key"] == "crop:man:syzygium_samarangense" and e["dst_key"] == "taxon:loai:syzygium_malaccense")
            )
        )
    ]

    # 4c) Hợp nhất GiongCay mảnh vỡ / trùng lặp & dọn PhanNhomGiong / chiều cạnh BAO_GOM
    if varieties_map is not None:
        def _merge_variety_into(src_vk: str, dst_vk: str, new_ten: str | None = None, skip_alias: bool = False) -> None:
            src_node = varieties_map.pop(src_vk, None)
            if src_node is None:
                return
            if dst_vk not in varieties_map:
                varieties_map[dst_vk] = {
                    "variety_key": dst_vk,
                    "ten": new_ten or src_node.get("ten", ""),
                    "plantdb_id": src_node.get("plantdb_id") or "",
                    "morphology_ids": list(src_node.get("morphology_ids") or []),
                    "has_own_page": bool(src_node.get("has_own_page")),
                }
            else:
                dst_node = varieties_map[dst_vk]
                if new_ten:
                    dst_node["ten"] = new_ten
                dst_node["has_own_page"] = bool(dst_node.get("has_own_page") or src_node.get("has_own_page"))
                if not dst_node.get("plantdb_id") and src_node.get("plantdb_id"):
                    dst_node["plantdb_id"] = src_node["plantdb_id"]
                m_ids = list(dst_node.get("morphology_ids") or [])
                for mid in src_node.get("morphology_ids") or []:
                    if mid not in m_ids:
                        m_ids.append(mid)
                dst_node["morphology_ids"] = m_ids
            if variety_aliases_map is not None:
                src_aliases = variety_aliases_map.pop(src_vk, set())
                dst_aliases = variety_aliases_map.setdefault(dst_vk, set())
                if not skip_alias and src_node.get("ten") and src_node["ten"] != varieties_map[dst_vk]["ten"]:
                    dst_aliases.add(src_node["ten"])
                dst_aliases.update(a for a in src_aliases if a != varieties_map[dst_vk]["ten"])
            if variety_first_pid is not None and src_vk in variety_first_pid:
                spid = variety_first_pid.pop(src_vk)
                variety_first_pid.setdefault(dst_vk, spid)
            _rewrite_node_refs_in_edges(edges, "GiongCay", src_vk, "GiongCay", "variety_key", dst_vk)
            for pid, subj in list(page_primary_subject.items()):
                if subj == ("GiongCay", "variety_key", src_vk):
                    page_primary_subject[pid] = ("GiongCay", "variety_key", dst_vk)

        # Mảnh vỡ 'Black' + 'Cheribon' -> 'Black Cheribon'
        for frag_vk in ("variety:mia:black", "variety:mia:cheribon"):
            _merge_variety_into(frag_vk, "variety:mia:black_cheribon", new_ten="Black Cheribon", skip_alias=True)

        # Gắn nhầm dưới Mít Tố Nữ -> chuyển sang Mít
        _merge_variety_into("variety:mit_to_nu:mit_thai", "variety:mit:mit_thai")
        _merge_variety_into("variety:mit_to_nu:mit_nghe", "variety:mit:mit_nghe")
        edges[:] = [
            e for e in edges
            if not (
                e["rel_type"] == "BAO_GOM"
                and e["src_label"] == "CayTrong"
                and e["src_key"].startswith("crop:mit_to_nu:")
                and e["dst_label"] == "GiongCay"
                and e["dst_key"].startswith("variety:mit:")
            )
        ]

        # 8 cặp giống trùng cùng cây cha (ưu tiên giữ node có plantdb_id / has_own_page=True)
        dup_variety_pairs = [
            ("variety:sau_rieng:sau_rieng_monthong", "variety:sau_rieng:sau_rieng_thai"),
            ("variety:khom:md2", "variety:khom:dua_md2"),
            ("variety:dua:macapuno", "variety:dua:dua_sap"),
            ("variety:man:roi_do_an_phuoc", "variety:man:man_an_phuoc"),
            ("variety:lac:sen_that", "variety:lac:lac_sen_that_nghe_an"),
            ("variety:lua:khaodaw_mali", "variety:lua:khao_dawk_mali"),
            ("variety:dau_nanh_rau:dong_wase_edamame_so_4", "variety:dau_nanh_rau:wase_edamame"),
            ("variety:dau_nanh_rau:wase_edamame_mau_so_9", "variety:dau_nanh_rau:dong_wase_edamame_so_9"),
        ]
        for vk_a, vk_b in dup_variety_pairs:
            if vk_a not in varieties_map or vk_b not in varieties_map:
                continue
            na, nb = varieties_map[vk_a], varieties_map[vk_b]
            score_a = (1 if na.get("plantdb_id") else 0, 1 if na.get("has_own_page") else 0)
            score_b = (1 if nb.get("plantdb_id") else 0, 1 if nb.get("has_own_page") else 0)
            if score_a > score_b:
                _merge_variety_into(vk_b, vk_a)
            else:
                _merge_variety_into(vk_a, vk_b)

    # Gỡ cạnh phân nhóm Lúa nương bị gán dưới Đậu tương & cạnh BAO_GOM sai giữa 2 giống sầu riêng & cạnh ngược Taxon->GiongCay
    cleaned_var_edges: list[dict[str, Any]] = []
    for e in edges:
        if (
            e["rel_type"] == "BAO_GOM"
            and e["src_label"] == "CayTrong"
            and e["src_key"] == "crop:dau_tuong:glycine_max"
            and e["dst_label"] == "PhanNhomGiong"
            and e["dst_key"] == "subgroup:dau_tuong:lua_nuong"
        ):
            continue
        if (
            e["rel_type"] == "BAO_GOM"
            and e["src_label"] == "GiongCay"
            and e["src_key"] == "variety:sau_rieng:sau_rieng_kho_qua_xanh"
            and e["dst_label"] == "GiongCay"
            and e["dst_key"] == "variety:sau_rieng:kho_qua_vang"
        ):
            continue
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "GiongCay":
            flipped = dict(e)
            flipped["rel_type"] = "THUOC_PHAN_LOAI"
            flipped["src_label"], flipped["src_key_field"], flipped["src_key"] = (
                e["dst_label"], e["dst_key_field"], e["dst_key"]
            )
            flipped["dst_label"], flipped["dst_key_field"], flipped["dst_key"] = (
                e["src_label"], e["src_key_field"], e["src_key"]
            )
            cleaned_var_edges.append(flipped)
            continue
        cleaned_var_edges.append(e)
    edges[:] = cleaned_var_edges
    if variety_subgroups_map is not None and "subgroup:dau_tuong:lua_nuong" in variety_subgroups_map:
        still_used = any(
            e["src_key"] == "subgroup:dau_tuong:lua_nuong" or e["dst_key"] == "subgroup:dau_tuong:lua_nuong"
            for e in edges
        )
        if not still_used:
            variety_subgroups_map.pop("subgroup:dau_tuong:lua_nuong", None)

    # 5) Xử lý các va chạm xuyên nhãn rõ ràng trong đồ thị (v5.4)
    _resolve_cross_label_collisions_v54(
        crops_map=crops_map,
        crop_groups_map=crop_groups_map,
        variety_subgroups_map=variety_subgroups_map,
        edc=edc,
        edges=edges,
        page_primary_subject=page_primary_subject,
        curation=cur,
    )

    edges[:] = [
        e for e in edges
        if not (e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"])
    ]


def _resolve_cross_label_collisions_v54(
    *,
    crops_map: dict[str, dict[str, Any]],
    crop_groups_map: dict[str, dict[str, Any]],
    variety_subgroups_map: dict[str, dict[str, Any]] | None,
    edc: EdcCanonicalizer,
    edges: list[dict[str, Any]],
    page_primary_subject: dict[int, tuple[str, str, str]],
    curation: dict[str, Any] | None = None,
) -> None:
    """Dọn các nút KhaiNiemMien/PhanNhomGiong sinh nhầm nhãn gây va chạm xuyên nhãn bất hợp lý."""
    by_label_norm: dict[str, dict[str, str]] = defaultdict(dict)
    for ck, c in edc.concepts.items():
        by_label_norm[c.sub_label][norm_vi_key(c.ten)] = ck

    remap_concept: dict[str, tuple[str, str, str]] = {}
    drop_concepts: set[str] = set()

    # a) sanphamvattu:dau_tuong -> CayTrong Đậu tương
    if "sanphamvattu:dau_tuong" in edc.concepts and "crop:dau_tuong:glycine_max" in crops_map:
        remap_concept["sanphamvattu:dau_tuong"] = ("CayTrong", "crop_key", "crop:dau_tuong:glycine_max")

    # b) diadanh:vien_lua_dong_bang_song_cuu_long -> TacGiaDonVi
    if (
        "diadanh:vien_lua_dong_bang_song_cuu_long" in edc.concepts
        and "tacgiadonvi:vien_lua_dong_bang_song_cuu_long" in edc.concepts
    ):
        remap_concept["diadanh:vien_lua_dong_bang_song_cuu_long"] = (
            "TacGiaDonVi",
            "concept_key",
            "tacgiadonvi:vien_lua_dong_bang_song_cuu_long",
        )

    # c) sanphamvattu:cay_phan_xanh / congdungsanpham:phan_xanh -> NhomCay Cây phân xanh
    if "group:cay_phan_xanh" in crop_groups_map:
        for dup_ck in ("sanphamvattu:cay_phan_xanh", "congdungsanpham:phan_xanh"):
            if dup_ck in edc.concepts:
                remap_concept[dup_ck] = ("NhomCay", "key", "group:cay_phan_xanh")

    # d) Sâu bệnh lọt vào DieuKienMoiTruong (bệnh lùn xoắn lá, bọ vòi voi, v.v.)
    pest_norms = by_label_norm.get("SauBenh", {})
    for ck, c in list(edc.concepts.items()):
        if c.sub_label != "DieuKienMoiTruong":
            continue
        nk = norm_vi_key(c.ten)
        if nk in pest_norms:
            drop_concepts.add(ck)

    # e) PhanNhomGiong nhầm với CongDungSanPham / GiaiDoanSinhTruong ('Ăn được', 'Đậu quả non')
    if variety_subgroups_map is not None:
        bad_sg_norms = set(by_label_norm.get("CongDungSanPham", {})) | set(by_label_norm.get("GiaiDoanSinhTruong", {}))
        drop_sgs: set[str] = set()
        for sgk, sg in list(variety_subgroups_map.items()):
            nk = norm_vi_key(sg.get("ten", ""))
            if nk in bad_sg_norms and nk != "edamame":
                drop_sgs.add(sgk)
                variety_subgroups_map.pop(sgk, None)
        if drop_sgs:
            new_sg_edges: list[dict[str, Any]] = []
            for e in edges:
                if e["src_label"] == "PhanNhomGiong" and e["src_key"] in drop_sgs:
                    if e["rel_type"] in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
                        m_p = re.match(r"^(?:obs|pest|step):blk:(\d+):", str(e["dst_key"]))
                        if m_p and int(m_p.group(1)) in page_primary_subject:
                            p_subj = page_primary_subject[int(m_p.group(1))]
                            e = dict(e)
                            e["src_label"], e["src_key_field"], e["src_key"] = p_subj
                            new_sg_edges.append(e)
                    continue
                if e["dst_label"] == "PhanNhomGiong" and e["dst_key"] in drop_sgs:
                    continue
                new_sg_edges.append(e)
            edges[:] = new_sg_edges

    # f) Chuyển các khái niệm vùng biên lấn nhãn + lỗi chính tả ('manga' -> 'Mangan') theo curation
    cur = curation or load_curation_v54()
    concept_reclass: dict[str, dict[str, str]] = cur.get("concept_reclassifications") or {}
    migrated_aliases: dict[str, set[str]] = defaultdict(set)
    for old_ck, rule in concept_reclass.items():
        if old_ck not in edc.concepts:
            continue
        tgt_lbl = str(rule.get("target_label") or "").strip()
        tgt_key = str(rule.get("target_key") or "").strip()
        tgt_ten = str(rule.get("target_ten") or edc.concepts[old_ck].ten).strip()
        if not tgt_lbl or not tgt_key:
            continue
        old_c = edc.concepts[old_ck]
        if tgt_lbl == "PhanNhomGiong":
            if variety_subgroups_map is None or tgt_key not in variety_subgroups_map:
                continue
            remap_concept[old_ck] = ("PhanNhomGiong", "key", tgt_key)
        else:
            if tgt_key not in edc.concepts:
                created_k = edc.canonicalize_domain_concept(
                    tgt_lbl,
                    tgt_ten,
                    extra_aliases=sorted(set(old_c.aliases) | {old_c.ten}),
                )
                tgt_key = created_k
            migrated_aliases[tgt_key].update(set(old_c.aliases) | {old_c.ten})
            remap_concept[old_ck] = (tgt_lbl, "concept_key", tgt_key)

    if remap_concept or drop_concepts:
        for old_ck in set(remap_concept) | drop_concepts:
            edc.concepts.pop(old_ck, None)
        for tgt_ck, al_set in migrated_aliases.items():
            if tgt_ck in edc.concepts:
                tgt_cf = edc.concepts[tgt_ck].ten.casefold()
                edc.concepts[tgt_ck].aliases.update(a for a in al_set if a and a.casefold() != tgt_cf)
        cleaned: list[dict[str, Any]] = []
        nary_fact_labels = {"QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri"}
        domain_rel_by_dst = {
            "CongDungSanPham": "DUNG_DE",
            "TrieuChung": "CO_TRIEU_CHUNG",
            "GiaiDoanSinhTruong": "CO_GIAI_DOAN",
            "DieuKienMoiTruong": "THICH_HOP_VOI",
            "TacGiaDonVi": "DUOC_CHON_TAO_BOI",
        }
        for e in edges:
            sk, dk = e["src_key"], e["dst_key"]
            if sk in drop_concepts or dk in drop_concepts:
                continue
            if sk in remap_concept:
                nl, nkf, nk = remap_concept[sk]
                e = dict(e)
                e["src_label"], e["src_key_field"], e["src_key"] = nl, nkf, nk
            if dk in remap_concept:
                nl, nkf, nk = remap_concept[dk]
                e = dict(e)
                e["dst_label"], e["dst_key_field"], e["dst_key"] = nl, nkf, nk
                if e["src_label"] in nary_fact_labels:
                    if nl == "GiaiDoanSinhTruong" and e["rel_type"] == "TRONG_DIEU_KIEN":
                        e["rel_type"] = "O_GIAI_DOAN"
                    elif nl == "DieuKienMoiTruong" and e["rel_type"] in {"O_GIAI_DOAN", "SU_DUNG_VAT_TU", "TRANH_VAT_TU"}:
                        e["rel_type"] = "TRONG_DIEU_KIEN"
                    elif nl in {"CongDungSanPham", "TrieuChung", "PhanNhomGiong"} and e["rel_type"] in {
                        "TRONG_DIEU_KIEN",
                        "O_GIAI_DOAN",
                        "SU_DUNG_VAT_TU",
                    }:
                        e["rel_type"] = "LIEN_QUAN_DEN"
                elif e["rel_type"] == "THICH_NGHI_TAI" and nl == "TacGiaDonVi":
                    e["rel_type"] = "DUOC_CHON_TAO_BOI"
                elif e["rel_type"] == "DUNG_DE" and nl == "NhomCay":
                    e["rel_type"] = "LIEN_QUAN_DEN"
                elif not is_domain_rel_allowed(e["rel_type"], e["src_label"], nl):
                    cand_rt = domain_rel_by_dst.get(nl, "LIEN_QUAN_DEN")
                    e["rel_type"] = cand_rt if is_domain_rel_allowed(cand_rt, e["src_label"], nl) else "LIEN_QUAN_DEN"
            if e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"]:
                continue
            cleaned.append(e)
        edges[:] = cleaned
        for pid, subj in list(page_primary_subject.items()):
            if subj[2] in remap_concept:
                page_primary_subject[pid] = remap_concept[subj[2]]


def finalize_taxon_hierarchy_and_parents(
    *,
    taxa_map: dict[str, dict[str, Any]],
    edges: list[dict[str, Any]],
    pest_linked_taxa: set[str],
    triage: list[dict[str, Any]],
    curation: dict[str, Any] | None = None,
) -> None:
    """Làm sạch clade/phân tông -inae, ép DAG đúng thứ tự bậc, bỏ cạnh tắt Plantae và đảm bảo mỗi taxon <= 1 cha."""
    cur = curation or load_curation_v54()
    subrank_deny: set[str] = set(cur.get("subtribe_and_subrank_denylist") or set())
    non_plant_taxa: set[str] = set(cur.get("non_plant_taxon_keys") or set()) | set(pest_linked_taxa)
    backbone_chains: dict[str, dict[str, str]] = dict(cur.get("taxon_backbone_chains") or {})

    # 1) Chuẩn hóa hoặc ánh xạ các node PhanLoaiSinhHoc sai bậc / clade / phân tông -inae / lỗi chính tả
    exact_taxon_typos: dict[str, tuple[str, str]] = {
        "taxon:loai:colletotrichum_gloeosporiodes": ("Loai", "Colletotrichum gloeosporioides"),
        "taxon:loai:colletotrichum_gloeosporoides": ("Loai", "Colletotrichum gloeosporioides"),
        "taxon:loai:sphaerotheca_fuligena": ("Loai", "Sphaerotheca fuliginea"),
        "taxon:loai:solanum_juzwpczukii": ("Loai", "Solanum juzepczukii"),
        "taxon:loai:erianthus_maxinus": ("Loai", "Erianthus maximus"),
        "taxon:chi:rhizobia": ("Chi", "Rhizobium"),
    }
    remap_taxa: dict[str, str | None] = {}
    for tkey in list(taxa_map.keys()):
        if tkey == "taxon:plantae":
            continue
        tnode = taxa_map[tkey]
        raw_ten = str(tnode.get("ten") or "")
        if norm_vi_key(raw_ten) in subrank_deny or raw_ten.strip().lower().endswith("inae"):
            remap_taxa[tkey] = None
            continue
        if tkey in exact_taxon_typos:
            new_rk, new_ten = exact_taxon_typos[tkey]
        else:
            rk = _taxon_rank_from_key_or_node(tkey, tnode)
            norm_res = normalize_taxon_rank_and_name(rk, raw_ten)
            if norm_res is None:
                remap_taxa[tkey] = None
                continue
            new_rk, new_ten = norm_res
        new_key = f"taxon:{new_rk.lower()}:{slugify_vi(new_ten)}"
        if new_key != tkey:
            if new_key not in taxa_map:
                taxa_map[new_key] = {
                    "taxon_key": new_key,
                    "rank": new_rk,
                    "ten": new_ten,
                    "ncbi_txid": tnode.get("ncbi_txid", "") if new_rk == "Loai" else "",
                }
            if tkey in non_plant_taxa:
                non_plant_taxa.add(new_key)
            remap_taxa[tkey] = new_key

    if remap_taxa:
        for old_k in remap_taxa:
            taxa_map.pop(old_k, None)
        cleaned_edges: list[dict[str, Any]] = []
        for e in edges:
            sk = e["src_key"]
            dk = e["dst_key"]
            if e["src_label"] == "PhanLoaiSinhHoc" and sk in remap_taxa:
                if remap_taxa[sk] is None:
                    continue
                e = dict(e)
                e["src_key"] = remap_taxa[sk]
            if e["dst_label"] == "PhanLoaiSinhHoc" and dk in remap_taxa:
                if remap_taxa[dk] is None:
                    continue
                e = dict(e)
                e["dst_key"] = remap_taxa[dk]
            if e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"]:
                continue
            cleaned_edges.append(e)
        edges[:] = cleaned_edges

    # 1b) Tự động nối các Loai về Chi và Chi/Ho mồ côi theo chuỗi taxonomy chuẩn đã biết (giảm taxon:plantae hub)
    # Tìm các loài/chi không gắn nấm/động vật và lan truyền nhánh phi-thực-vật lên/xuống cây BAO_GOM
    plant_subject_labels = {"CayTrong", "GiongCay", "PhanNhomGiong", "NhomCay"}
    direct_plant_taxa: set[str] = set()
    for e in edges:
        if e["src_label"] == "SauBenh" and e["dst_label"] == "PhanLoaiSinhHoc":
            non_plant_taxa.add(e["dst_key"])
        elif e["dst_label"] == "SauBenh" and e["src_label"] == "PhanLoaiSinhHoc":
            non_plant_taxa.add(e["src_key"])
        elif e["src_label"] in plant_subject_labels and e["dst_label"] == "PhanLoaiSinhHoc" and e["dst_key"] != "taxon:plantae":
            direct_plant_taxa.add(e["dst_key"])
        elif e["dst_label"] in plant_subject_labels and e["src_label"] == "PhanLoaiSinhHoc" and e["src_key"] != "taxon:plantae":
            direct_plant_taxa.add(e["src_key"])

    taxon_bao_gom_pairs = [
        (e["src_key"], e["dst_key"])
        for e in edges
        if (
            e["rel_type"] == "BAO_GOM"
            and e["src_label"] == "PhanLoaiSinhHoc"
            and e["dst_label"] == "PhanLoaiSinhHoc"
            and e["src_key"] != "taxon:plantae"
        )
    ]
    has_plant_subtree = set(direct_plant_taxa)
    changed_p = True
    while changed_p:
        changed_p = False
        for pk, ck in taxon_bao_gom_pairs:
            if ck in has_plant_subtree and pk not in has_plant_subtree:
                has_plant_subtree.add(pk)
                changed_p = True
    changed_np = True
    while changed_np:
        changed_np = False
        for pk, ck in taxon_bao_gom_pairs:
            if ck in non_plant_taxa and pk not in has_plant_subtree and pk not in non_plant_taxa:
                non_plant_taxa.add(pk)
                changed_np = True
            if pk in non_plant_taxa and ck not in has_plant_subtree and ck not in non_plant_taxa:
                non_plant_taxa.add(ck)
                changed_np = True

    def _ensure_t(rk: str, name: str) -> str:
        tk = f"taxon:{rk.lower()}:{slugify_vi(name)}"
        if tk not in taxa_map:
            taxa_map[tk] = {"taxon_key": tk, "rank": rk, "ten": name, "ncbi_txid": ""}
        return tk

    extra_tax_edges: list[dict[str, Any]] = []
    for tkey in list(taxa_map.keys()):
        if tkey == "taxon:plantae" or tkey in non_plant_taxa:
            continue
        tnode = taxa_map[tkey]
        rk = _taxon_rank_from_key_or_node(tkey, tnode)
        ten = str(tnode.get("ten") or "")
        if rk == "loai" and " " in ten:
            genus_name = ten.split()[0].strip().capitalize()
            g_key = f"taxon:chi:{slugify_vi(genus_name)}"
            # Nối Loai -> Chi nếu Chi đã tồn tại hoặc nằm trong chuỗi thực vật chuẩn
            if g_key in taxa_map or norm_vi_key(genus_name) in backbone_chains:
                if g_key not in taxa_map:
                    _ensure_t("Chi", genus_name)
                extra_tax_edges.append({
                    "rel_type": "BAO_GOM",
                    "src_label": "PhanLoaiSinhHoc",
                    "src_key_field": "taxon_key",
                    "src_key": g_key,
                    "dst_label": "PhanLoaiSinhHoc",
                    "dst_key_field": "taxon_key",
                    "dst_key": tkey,
                    "props": {"provenance": "taxonomy_backbone"},
                })

    for tkey in list(taxa_map.keys()):
        if tkey == "taxon:plantae" or tkey in non_plant_taxa:
            continue
        tnode = taxa_map[tkey]
        rk = _taxon_rank_from_key_or_node(tkey, tnode)
        nk = norm_vi_key(str(tnode.get("ten") or ""))
        chain = backbone_chains.get(nk)
        if not chain:
            continue
        ho_name = chain.get("ho", "")
        bo_name = chain.get("bo", "")
        cur_child = tkey
        if rk == "chi" and ho_name:
            ho_key = _ensure_t("Ho", ho_name)
            extra_tax_edges.append({
                "rel_type": "BAO_GOM",
                "src_label": "PhanLoaiSinhHoc",
                "src_key_field": "taxon_key",
                "src_key": ho_key,
                "dst_label": "PhanLoaiSinhHoc",
                "dst_key_field": "taxon_key",
                "dst_key": cur_child,
                "props": {"provenance": "taxonomy_backbone"},
            })
            cur_child = ho_key
            rk = "ho"
        if rk == "ho" and bo_name:
            bo_key = _ensure_t("Bo", bo_name)
            extra_tax_edges.append({
                "rel_type": "BAO_GOM",
                "src_label": "PhanLoaiSinhHoc",
                "src_key_field": "taxon_key",
                "src_key": bo_key,
                "dst_label": "PhanLoaiSinhHoc",
                "dst_key_field": "taxon_key",
                "dst_key": cur_child,
                "props": {"provenance": "taxonomy_backbone"},
            })

    # 1c) Nối taxon phi thực vật đã biết về Họ/Bộ/Giới riêng (Fungi / Animalia / Bacteria), KHÔNG nối vào Plantae
    _non_plant_parent_chains: dict[str, tuple[str, str, str]] = {
        "magnaporthe": ("Ho", "Magnaporthaceae", "Magnaporthe"),
        "colletotrichum": ("Ho", "Glomerellaceae", "Colletotrichum"),
        "erysiphe": ("Ho", "Erysiphaceae", "Erysiphe"),
        "sphaerotheca": ("Ho", "Erysiphaceae", "Sphaerotheca"),
        "fusarium": ("Ho", "Nectriaceae", "Fusarium"),
        "phomopsis": ("Ho", "Diaporthaceae", "Phomopsis"),
        "ustilaginoidea": ("Ho", "Clavicipitaceae", "Ustilaginoidea"),
        "rhizopus": ("Ho", "Mucoraceae", "Rhizopus"),
        "nilaparvata": ("Ho", "Delphacidae", "Nilaparvata"),
        "rhizobium": ("Ho", "Rhizobiaceae", "Rhizobium"),
        "pseudococcidae": ("Bo", "Hemiptera", "Pseudococcidae"),
        "homoptera": ("Gioi", "Animalia", "Homoptera"),
        "acari": ("Gioi", "Animalia", "Acari"),
        "lepidoptera": ("Gioi", "Animalia", "Lepidoptera"),
        "diptera": ("Gioi", "Animalia", "Diptera"),
        "thysanoptera": ("Gioi", "Animalia", "Thysanoptera"),
    }
    _np_family_to_order: dict[str, tuple[str, str]] = {
        "magnaporthaceae": ("Magnaporthales", "Fungi"),
        "glomerellaceae": ("Glomerellales", "Fungi"),
        "erysiphaceae": ("Erysiphales", "Fungi"),
        "nectriaceae": ("Hypocreales", "Fungi"),
        "clavicipitaceae": ("Hypocreales", "Fungi"),
        "diaporthaceae": ("Diaporthales", "Fungi"),
        "mucoraceae": ("Mucorales", "Fungi"),
        "rhizobiaceae": ("Hyphomicrobiales", "Bacteria"),
        "delphacidae": ("Hemiptera", "Animalia"),
    }
    _np_existing_parents = {
        e["dst_key"]
        for e in (*edges, *extra_tax_edges)
        if e["rel_type"] == "BAO_GOM"
        and e["src_label"] == "PhanLoaiSinhHoc"
        and e["dst_label"] == "PhanLoaiSinhHoc"
        and e["src_key"] != "taxon:plantae"
    }
    if curation and (
        curation.get("version") in {"wikicrop-curation-v5.5", "wikicrop-curation-v5.6", "5.6", "wikicrop-curation-v5.7", "5.7"}
        or "5.5" in str(curation.get("version_tag") or "")
        or "5.6" in str(curation.get("version_tag") or "")
        or "5.7" in str(curation.get("version_tag") or "")
    ):
        for tkey in list(taxa_map.keys()):
            if tkey == "taxon:plantae" or tkey not in non_plant_taxa or tkey in _np_existing_parents:
                continue
            tnode = taxa_map[tkey]
            rk = _taxon_rank_from_key_or_node(tkey, tnode)
            ten = str(tnode.get("ten") or "").strip()
            nk = norm_vi_key(ten)
            if rk == "loai" and " " in ten:
                gen = ten.split()[0].strip().capitalize()
                gen_nk = norm_vi_key(gen)
                if gen_nk in _non_plant_parent_chains:
                    gk = _ensure_t("Chi", gen)
                    non_plant_taxa.add(gk)
                    extra_tax_edges.append({
                        "rel_type": "BAO_GOM",
                        "src_label": "PhanLoaiSinhHoc",
                        "src_key_field": "taxon_key",
                        "src_key": gk,
                        "dst_label": "PhanLoaiSinhHoc",
                        "dst_key_field": "taxon_key",
                        "dst_key": tkey,
                        "props": {"provenance": "taxonomy_backbone"},
                    })
                    _, ho_nm, _ = _non_plant_parent_chains[gen_nk]
                    hk = _ensure_t("Ho", ho_nm)
                    non_plant_taxa.add(hk)
                    extra_tax_edges.append({
                        "rel_type": "BAO_GOM",
                        "src_label": "PhanLoaiSinhHoc",
                        "src_key_field": "taxon_key",
                        "src_key": hk,
                        "dst_label": "PhanLoaiSinhHoc",
                        "dst_key_field": "taxon_key",
                        "dst_key": gk,
                        "props": {"provenance": "taxonomy_backbone"},
                    })
                    if norm_vi_key(ho_nm) in _np_family_to_order:
                        bo_nm, kg_nm = _np_family_to_order[norm_vi_key(ho_nm)]
                        bk = _ensure_t("Bo", bo_nm)
                        kk = _ensure_t("Gioi", kg_nm)
                        non_plant_taxa.update({bk, kk})
                        extra_tax_edges.append({
                            "rel_type": "BAO_GOM",
                            "src_label": "PhanLoaiSinhHoc",
                            "src_key_field": "taxon_key",
                            "src_key": bk,
                            "dst_label": "PhanLoaiSinhHoc",
                            "dst_key_field": "taxon_key",
                            "dst_key": hk,
                            "props": {"provenance": "taxonomy_backbone"},
                        })
                        extra_tax_edges.append({
                            "rel_type": "BAO_GOM",
                            "src_label": "PhanLoaiSinhHoc",
                            "src_key_field": "taxon_key",
                            "src_key": kk,
                            "dst_label": "PhanLoaiSinhHoc",
                            "dst_key_field": "taxon_key",
                            "dst_key": bk,
                            "props": {"provenance": "taxonomy_backbone"},
                        })
            elif nk in _non_plant_parent_chains:
                p_rk, p_nm, _ = _non_plant_parent_chains[nk]
                pk = _ensure_t(p_rk, p_nm)
                non_plant_taxa.add(pk)
                extra_tax_edges.append({
                    "rel_type": "BAO_GOM",
                    "src_label": "PhanLoaiSinhHoc",
                    "src_key_field": "taxon_key",
                    "src_key": pk,
                    "dst_label": "PhanLoaiSinhHoc",
                    "dst_key_field": "taxon_key",
                    "dst_key": tkey,
                    "props": {"provenance": "taxonomy_backbone"},
                })
                if p_rk == "Ho" and norm_vi_key(p_nm) in _np_family_to_order:
                    bo_nm, kg_nm = _np_family_to_order[norm_vi_key(p_nm)]
                    bk = _ensure_t("Bo", bo_nm)
                    kk = _ensure_t("Gioi", kg_nm)
                    non_plant_taxa.update({bk, kk})
                    extra_tax_edges.append({
                        "rel_type": "BAO_GOM",
                        "src_label": "PhanLoaiSinhHoc",
                        "src_key_field": "taxon_key",
                        "src_key": bk,
                        "dst_label": "PhanLoaiSinhHoc",
                        "dst_key_field": "taxon_key",
                        "dst_key": pk,
                        "props": {"provenance": "taxonomy_backbone"},
                    })
                    extra_tax_edges.append({
                        "rel_type": "BAO_GOM",
                        "src_label": "PhanLoaiSinhHoc",
                        "src_key_field": "taxon_key",
                        "src_key": kk,
                        "dst_label": "PhanLoaiSinhHoc",
                        "dst_key_field": "taxon_key",
                        "dst_key": bk,
                        "props": {"provenance": "taxonomy_backbone"},
                    })
                elif p_rk == "Bo":
                    kk = _ensure_t("Gioi", "Animalia")
                    non_plant_taxa.add(kk)
                    extra_tax_edges.append({
                        "rel_type": "BAO_GOM",
                        "src_label": "PhanLoaiSinhHoc",
                        "src_key_field": "taxon_key",
                        "src_key": kk,
                        "dst_label": "PhanLoaiSinhHoc",
                        "dst_key_field": "taxon_key",
                        "dst_key": pk,
                        "props": {"provenance": "taxonomy_backbone"},
                    })

    if extra_tax_edges:
        edges.extend(extra_tax_edges)

    # 2) Xóa cạnh THUOC_PHAN_LOAI -> taxon:plantae nếu nguồn đã có >=1 taxon cụ thể khác
    src_specific_taxa: set[tuple[str, str]] = {
        (e["src_label"], e["src_key"])
        for e in edges
        if e["rel_type"] == "THUOC_PHAN_LOAI"
        and e["dst_label"] == "PhanLoaiSinhHoc"
        and e["dst_key"] != "taxon:plantae"
    }
    edges[:] = [
        e for e in edges
        if not (
            e["rel_type"] == "THUOC_PHAN_LOAI"
            and e["dst_label"] == "PhanLoaiSinhHoc"
            and e["dst_key"] == "taxon:plantae"
            and (e["src_label"], e["src_key"]) in src_specific_taxa
        )
    ]

    # 3) Lọc các cạnh BAO_GOM: PhanLoaiSinhHoc -> PhanLoaiSinhHoc giữ đúng thứ tự bậc & tối đa 1 cha
    parent_candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    non_taxon_bao_gom: list[dict[str, Any]] = []
    for e in edges:
        if e["rel_type"] == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "PhanLoaiSinhHoc":
            sr = _taxon_rank_from_key_or_node(e["src_key"], taxa_map.get(e["src_key"]))
            dr = _taxon_rank_from_key_or_node(e["dst_key"], taxa_map.get(e["dst_key"]))
            if sr in _RANK_ORDER and dr in _RANK_ORDER and _RANK_ORDER[sr] < _RANK_ORDER[dr]:
                if e["src_key"] == "taxon:plantae" and e["dst_key"] in non_plant_taxa:
                    continue
                parent_candidates[e["dst_key"]].append(e)
        else:
            non_taxon_bao_gom.append(e)

    kept_taxon_edges: list[dict[str, Any]] = []
    for dst_key, cands in parent_candidates.items():
        non_plantae = [c for c in cands if c["src_key"] != "taxon:plantae"]
        pool = non_plantae if non_plantae else cands
        if len(pool) == 1:
            kept_taxon_edges.append(pool[0])
        else:
            def _parent_score(c: dict[str, Any]) -> tuple[int, int, str]:
                sr = _taxon_rank_from_key_or_node(c["src_key"], taxa_map.get(c["src_key"]))
                has_q = 1 if (c.get("props") or {}).get("quote") else 0
                return (_RANK_ORDER.get(sr, -1), has_q, c["src_key"])

            winner = max(pool, key=_parent_score)
            kept_taxon_edges.append(winner)
            for dropped in pool:
                if dropped is not winner:
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "TAXON_EXTRA_PARENT_PRUNED",
                        "dst_taxon": dst_key,
                        "dropped_parent": dropped["src_key"],
                        "kept_parent": winner["src_key"],
                    }])

    # Đảm bảo mọi taxon thực vật chưa có cha (trừ Plantae & nấm/sâu bệnh) nối về taxon:plantae
    has_parent = {e["dst_key"] for e in kept_taxon_edges}
    for tkey in taxa_map:
        if tkey == "taxon:plantae" or tkey in has_parent or tkey in non_plant_taxa:
            continue
        kept_taxon_edges.append({
            "rel_type": "BAO_GOM",
            "src_label": "PhanLoaiSinhHoc",
            "src_key_field": "taxon_key",
            "src_key": "taxon:plantae",
            "dst_label": "PhanLoaiSinhHoc",
            "dst_key_field": "taxon_key",
            "dst_key": tkey,
            "props": {"provenance": "taxonomy_backbone"},
        })

    edges[:] = [*non_taxon_bao_gom, *kept_taxon_edges]


_TITLE_PREFIX_RE = re.compile(
    r"(?i)^(?:gs\.?\s*ts\.?|gs\.?\s*vs\.?|pgs\.?\s*ts\.?|vs\.?\s*tskh\.?|tskh\.?|"
    r"pgs\.?|gs\.?|ts\.?|ths\.?|ks\.?|tiến\s+sĩ|thạc\s+sĩ|kỹ\s+sư|giáo\s+sư|ông|bà)\s+"
)
_PEST_GENERIC_STEMS = frozenset({"vi khuẩn", "virus", "vi rút", "nấm", "tuyến trùng", "côn trùng", "dịch hại", "sâu bệnh"})


def _normalize_vi_tone_author(text: str) -> str:
    s = norm_vi_key(text)
    for src_t, dst_t in (("uý", "úy"), ("oà", "òa"), ("oá", "óa"), ("uỷ", "ủy")):
        s = s.replace(src_t, dst_t)
    return s


def _strip_author_titles(text: str) -> str:
    cur = re.sub(r"\s+", " ", (text or "").strip())
    while True:
        nxt = _TITLE_PREFIX_RE.sub("", cur).strip(" .,:;-")
        if nxt == cur or not nxt:
            break
        cur = nxt
    return cur


def _pest_canon_key(ten: str) -> str:
    nk = norm_vi_key(ten)
    nk = nk.replace("rỉ sắt", "gỉ sắt").replace("nấm bồ hống", "nấm bồ hóng")
    nk = nk.replace("vi rút", "virus").replace("virut", "virus")
    nk = nk.replace("rizoctonia", "rhizoctonia").replace("phytopthora", "phytophthora")
    nk = nk.replace("béo xanh do vi khuẩn", "héo xanh vi khuẩn")
    nk = nk.replace("hai chấm", "2 chấm").replace("–", "-")
    if "lùn xoắn lá" not in nk and "lùn xoăn lá" not in nk:
        nk = nk.replace("xoắn lá", "xoăn lá")
    if nk in {"bệnh khô vằn", "khô vằn", "bệnh đốm vằn", "đốm vằn"}:
        return "syn:benh_kho_van"
    if nk in {"sâu đục thân 2 chấm", "sâu đục thân bướm hai chấm", "sâu đục thân lúa bướm 2 chấm"}:
        return "syn:sau_duc_than_2_cham"
    if nk in {
        "bệnh vàng lùn - lùn xoắn lá",
        "bệnh vàng lùn, lùn xoắn lá",
        "bệnh vàng lá - lùn xoắn lá",
        "vàng lùn - lùn xoắn lá",
        "vàng, lùn xoắn lá",
    }:
        return "syn:benh_vang_lun_lun_xoan_la"
    stem = re.sub(r"^(?:bệnh|nấm)\s+", "", nk).strip()
    if len(stem) >= 5 and stem not in _PEST_GENERIC_STEMS:
        return stem
    return nk


_SAUBENH_BAD_ALIASES_BY_NORM: dict[str, set[str]] = {
    "bệnh thán thư": {
        "bệnh đốm lá", "đốm lá", "cercospora", "cercospora leaf spot",
        "phaeoisariopsis personata", "pseudoperonospora sp", "bệnh đốm trứng quốc",
    },
    "bệnh sương mai": {"bệnh đốm nâu", "đốm nâu", "bipolaris oryzae"},
    "sâu đục quả và hạt": {"sâu xám", "agrotis ypsilon"},
    "bệnh chết ẻo": {"bệnh héo xanh", "héo xanh", "héo xanh vi khuẩn", "héo rũ"},
    "bệnh vàng lá": {"bệnh khảm vàng", "mymd", "mymv"},
    "bệnh sọc trắng lá": {"sương mai"},
    "sâu vẽ bùa": {"ruồi đục lá"},
    "bọ trĩ": {"rầy lửa"},
    "rầy mềm": {"rệp", "pentalonia nigronervosa", "rhopalosiphum maydis", "greenidea sp.", "greenidea sp"},
    "rệp sáp phấn": {"rệp sáp", "planococcus lilacinus", "nipaecoccus viridis"},
    "bệnh bạc lá": {"bệnh cháy bìa lá", "đốm sọc vi khuẩn"},
}
_SAUBENH_FORBIDDEN_ALIAS_MERGE: frozenset[str] = frozenset({
    "bệnh đốm lá", "đốm lá", "bệnh đốm nâu", "đốm nâu", "sâu xám",
    "bệnh héo xanh", "héo xanh", "héo xanh vi khuẩn", "héo rũ",
    "bệnh khảm vàng", "sương mai", "ruồi đục lá", "rầy lửa",
    "rệp", "rệp sáp", "bệnh thán thư", "sâu đục thân",
})
_SCIENTIFIC_BINOMIAL_GENUS_RE = re.compile(r"\b([A-Z][a-z]{3,})\s+(?:[a-z]{3,}|sp\.?)\b")

_ELEMENT_OXIDE_SCRUB: dict[str, set[str]] = {
    "kali": {"k2o", "k2 o", "k20", "k_2o", "kali k2o", "kali (k2o)"},
    "k2o": {"kali", "kali k", "potassium", "ka li", "ka-li"},
    "lân": {"p2o5", "p2 o5", "p205", "p_2o_5", "p2o", "lân p2o5", "lân (p2o5)"},
    "p2o5": {"lân", "lân p", "phospho", "phosphor", "phosphorus", "phốt pho"},
    "cao": {"canxi", "calci", "calcium", "ca"},
    "canxi": {"cao", "canxi cao", "vôi cao"},
}
_FERTILIZER_BARE_ELEMENT_SCRUB: frozenset[str] = frozenset({
    "đạm", "phân đạm", "lân", "kali", "k2o", "p2o5", "cao", "canxi", "ca", "k", "p", "n",
})
_BARE_TRAIT_COLLISION_RENAMES: dict[str, str] = {
    "cánh mầm": "Đặc điểm cánh mầm",
    "phiến lá": "Đặc điểm phiến lá",
    "rãnh mầm": "Đặc điểm rãnh mầm",
    "rễ phụ": "Đặc điểm rễ phụ",
    "đai sinh trưởng": "Đặc điểm đai sinh trưởng",
    "lá già": "Đặc điểm lá già",
    "sinh trưởng": "Sức sinh trưởng",
    "sinh trưởng và phát triển": "Đặc điểm sinh trưởng và phát triển",
    "độ ph đất": "Độ pH đất thích hợp",
    "độ ẩm": "Độ ẩm thích hợp",
    "độ ẩm đất": "Độ ẩm đất thích hợp",
    "nhiệt độ": "Nhiệt độ thích hợp",
}
_DKMT_NOISE_PAT_RE = re.compile(
    r"(?i)^(?:"
    r"(?:trong\s+)?100\s*g\b|mức\s+đạm\s+\d|nồng\s+độ\s+\d|bình\s+quân\s+qua\s+\d|"
    r"cultivar\s+(?:sớm|trung\s+bình|muộn|rất\s+muộn)|năm\s+20\d\d$|ẩm\s+độ\s+0%$|"
    r"sạ\s+với\s+lượng\s+giống|bao\s+trái\s+bằng|làm\s+đất\s+không\s+kỹ|không\s+làm\s+đất|"
    r"cấy\s+giống\s+nhiễm|nấu\s+chín|trữ\s+lạnh|tưới\s+nước\s+tốt|có\s+tưới\s+nước|"
    r"bón\s+\d+\s*kg\s*k2o"
    r")"
)
_BIOINFO_PORTAL_KEYS: frozenset[str] = frozenset({
    "tainguyengen:bo_suu_tap_tieu_chuan_iso_giong_khoai_tay",
    "tainguyengen:ncbi_taxonomy",
    "tainguyengen:ncbi_gene",
    "tainguyengen:uniprot",
    "tainguyengen:ensembl_plants",
    "tainguyengen:kegg",
    "tainguyengen:mdsi",
    "tainguyengen:gca_009758035_1",
    "tainguyengen:genbank_kx756177",
    "tainguyengen:peanutbase",
    "tainguyengen:genome_warehouse_gwhbclc00000000",
    "tainguyengen:phan_loai_va_cong_vao_du_lieu_gen_cua_chi_cai_tren_ncbi_ncbi_taxonomy",
    "tainguyengen:gen_da_chu_thich_chuc_nang_va_vi_tri_tren_nst_cua_cai_dau_ncbi_gene",
    "tainguyengen:protein_da_xac_minh_mo_ta_chuc_nang_gen_cua_cai_dau_uniprot",
    "tainguyengen:cac_ban_lap_rap_bo_gen_cua_cai_dau_jbrowse_2_genomes",
    "tainguyengen:gen_da_chu_thich_chuc_nang_va_vi_tri_tren_nst_cua_mu_tat_an_do_ncbi_gene",
})


def _extract_pest_genera(concept: Any) -> set[str]:
    genera: set[str] = set()
    for txt in (concept.ten, *concept.aliases):
        for m in _SCIENTIFIC_BINOMIAL_GENUS_RE.finditer(str(txt or "")):
            g = m.group(1).lower()
            if g not in {"bệnh", "nấm", "sâu", "rầy", "rệp"}:
                genera.add(g)
    return genera


def consolidate_domain_concepts_v54(
    *,
    edc: EdcCanonicalizer,
    edges: list[dict[str, Any]],
    concept_first_pid: dict[str, int],
    triage: Any = None,
) -> None:
    """Hợp nhất thực thể đồng nghĩa trong cùng sub_label (v5.4/v5.5) & dọn rào cản bản thể Tầng 2."""
    # 1) Xóa node rác dịch máy & alias gây nhiễu (SauBenh cross-pathogen, Nguyên tố/Oxit, Phân bón, BoPhanCay, GiaiDoan R1/R6)
    if "hoatchatduongchat:copresent" in edc.concepts:
        edc.concepts.pop("hoatchatduongchat:copresent", None)
        edges[:] = [
            e for e in edges
            if e["src_key"] != "hoatchatduongchat:copresent" and e["dst_key"] != "hoatchatduongchat:copresent"
        ]

    for ck, c in edc.concepts.items():
        c_nk = norm_vi_key(c.ten)
        if c.sub_label == "HoatChatDuongChat":
            if c_nk == "protein":
                c.aliases = {a for a in c.aliases if norm_vi_key(a) != "đạm"}
            elif c_nk in _ELEMENT_OXIDE_SCRUB:
                bad_al = _ELEMENT_OXIDE_SCRUB[c_nk]
                c.aliases = {a for a in c.aliases if norm_vi_key(a) not in bad_al}
        elif c.sub_label == "SanPhamVatTu":
            c.aliases = {a for a in c.aliases if norm_vi_key(a) not in _FERTILIZER_BARE_ELEMENT_SCRUB}
        elif c.sub_label == "SauBenh" and c_nk in _SAUBENH_BAD_ALIASES_BY_NORM:
            bad_al = _SAUBENH_BAD_ALIASES_BY_NORM[c_nk]
            c.aliases = {a for a in c.aliases if norm_vi_key(a) not in bad_al and a.strip().lower() not in bad_al}
        elif c.sub_label == "BoPhanCay" and c_nk == "rễ phụ":
            c.aliases = {a for a in c.aliases if norm_vi_key(a) != "rễ đực"}
        elif c.sub_label == "GiaiDoanSinhTruong" and c_nk == "ra hoa":
            c.aliases = {a for a in c.aliases if a.strip().upper() not in {"R5", "R6"}}

    # Khử alias R1 / R6 xuất hiện trùng lặp trên nhiều nút GiaiDoanSinhTruong khác nghĩa (giữ ở nút r1/r6 chuẩn nếu có)
    for code_sym in ("r1", "r6"):
        holders = [
            ck for ck, c in edc.concepts.items()
            if c.sub_label == "GiaiDoanSinhTruong"
            and (norm_vi_key(c.ten) == code_sym or any(norm_vi_key(a) == code_sym for a in c.aliases))
        ]
        if len(holders) >= 2:
            for hck in holders:
                hc = edc.concepts[hck]
                if norm_vi_key(hc.ten) != code_sym:
                    hc.aliases = {a for a in hc.aliases if norm_vi_key(a) != code_sym}

    # 1b) Tái phân loại khái niệm sai nhãn cốt lõi (Metarhizium/nam_xanh/phan_dam -> SanPhamVatTu; hat_giong/cu_giong -> SanPhamVatTu; đới khí hậu DiaDanh -> DieuKienMoiTruong)
    tier2_reclass_specs: list[tuple[str, str, str, str]] = [
        ("hoatchatduongchat:nam_xanh", "SanPhamVatTu", "Nấm xanh (Metarhizium anisopliae)", "sanphamvattu:nam_xanh_metarhizium_anisopliae"),
        ("hoatchatduongchat:metarhirium_anisopliae", "SanPhamVatTu", "Nấm xanh (Metarhizium anisopliae)", "sanphamvattu:nam_xanh_metarhizium_anisopliae"),
        ("hoatchatduongchat:phan_dam", "SanPhamVatTu", "Phân đạm", "sanphamvattu:phan_dam"),
        ("giaidoansinhtruong:hat_giong", "SanPhamVatTu", "hạt giống", "sanphamvattu:hat_giong"),
        ("giaidoansinhtruong:cu_giong", "SanPhamVatTu", "củ giống", "sanphamvattu:cu_giong"),
        ("diadanh:nhiet_doi", "DieuKienMoiTruong", "nhiệt đới", "dieukienmoitruong:nhiet_doi"),
        ("diadanh:can_nhiet_doi", "DieuKienMoiTruong", "cận nhiệt đới", "dieukienmoitruong:can_nhiet_doi"),
        ("diadanh:trung_du", "DieuKienMoiTruong", "trung du", "dieukienmoitruong:trung_du"),
        ("diadanh:mien_nui", "DieuKienMoiTruong", "miền núi", "dieukienmoitruong:mien_nui"),
        ("diadanh:cac_vung_nhiet_doi", "DieuKienMoiTruong", "nhiệt đới", "dieukienmoitruong:nhiet_doi"),
    ]
    t2_remap: dict[str, tuple[str, str]] = {}
    for old_ck, tgt_lbl, tgt_ten, pref_tgt_ck in tier2_reclass_specs:
        if old_ck not in edc.concepts:
            continue
        old_c = edc.concepts.pop(old_ck)
        if old_ck == "hoatchatduongchat:metarhirium_anisopliae":
            old_c.aliases.add("Metarhizium anisopliae")
        if pref_tgt_ck in edc.concepts:
            tgt_ck = pref_tgt_ck
        else:
            existing_by_norm = next(
                (ck for ck, cc in edc.concepts.items() if cc.sub_label == tgt_lbl and norm_vi_key(cc.ten) == norm_vi_key(tgt_ten)),
                None,
            )
            if existing_by_norm:
                tgt_ck = existing_by_norm
                edc.concepts[tgt_ck].ten = tgt_ten
            else:
                tgt_ck = edc.canonicalize_domain_concept(tgt_lbl, tgt_ten, extra_aliases=sorted(old_c.aliases | {old_c.ten}))
        if tgt_ck in edc.concepts:
            t_cf = edc.concepts[tgt_ck].ten.casefold()
            edc.concepts[tgt_ck].aliases.update(a for a in (old_c.aliases | {old_c.ten}) if a and a.casefold() != t_cf and "metarhirium" not in a.lower())
            if old_ck in ("hoatchatduongchat:nam_xanh", "hoatchatduongchat:metarhirium_anisopliae"):
                edc.concepts[tgt_ck].aliases.add("Metarhizium anisopliae")
        if old_ck in concept_first_pid:
            concept_first_pid.setdefault(tgt_ck, concept_first_pid.pop(old_ck))
        t2_remap[old_ck] = (tgt_lbl, tgt_ck)

    if t2_remap:
        new_t2_edges: list[dict[str, Any]] = []
        nary_labels = {"QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri"}
        for e in edges:
            e = dict(e)
            if e["src_key"] in t2_remap:
                nl, nk = t2_remap[e["src_key"]]
                e["src_label"], e["src_key_field"], e["src_key"] = nl, "concept_key", nk
            if e["dst_key"] in t2_remap:
                nl, nk = t2_remap[e["dst_key"]]
                e["dst_label"], e["dst_key_field"], e["dst_key"] = nl, "concept_key", nk
                if e["src_label"] in nary_labels:
                    if nl == "SanPhamVatTu" and e["rel_type"] in {"O_GIAI_DOAN", "LIEN_QUAN_DEN"}:
                        e["rel_type"] = "SU_DUNG_VAT_TU"
                    elif nl == "DieuKienMoiTruong" and e["rel_type"] == "AP_DUNG_TAI":
                        e["rel_type"] = "TRONG_DIEU_KIEN"
                elif nl == "DieuKienMoiTruong" and e["rel_type"] in {"THICH_NGHI_TAI", "PHAT_SINH_TAI", "CO_XUAT_XU_TU"}:
                    e["rel_type"] = "THICH_HOP_VOI"
                elif nl == "SanPhamVatTu" and not is_domain_rel_allowed(e["rel_type"], e["src_label"], nl):
                    e["rel_type"] = "LIEN_QUAN_DEN"
            if e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"]:
                continue
            new_t2_edges.append(e)
        edges[:] = new_t2_edges

    # 1c) Xóa các khái niệm rác định lượng / CSDL tin sinh học / vùng chung khi giữ nguyên kết nối nguồn
    drop_junk_keys: set[str] = set()
    for ck, c in list(edc.concepts.items()):
        if ck in _BIOINFO_PORTAL_KEYS:
            drop_junk_keys.add(ck)
        elif c.sub_label == "DiaDanh" and norm_vi_key(c.ten) == "các vùng khác":
            drop_junk_keys.add(ck)
        elif c.sub_label == "DieuKienMoiTruong" and _DKMT_NOISE_PAT_RE.match(norm_vi_key(c.ten)):
            drop_junk_keys.add(ck)
    if drop_junk_keys:
        for dk_j in drop_junk_keys:
            edc.concepts.pop(dk_j, None)
        edges[:] = [e for e in edges if e["src_key"] not in drop_junk_keys and e["dst_key"] not in drop_junk_keys]

    # 2) Sửa lỗi chính tả & khử tên TinhTrang trần trùng BoPhanCay / GiaiDoanSinhTruong / DieuKienMoiTruong
    typo_renames: dict[tuple[str, str], tuple[str, bool]] = {
        ("HoatChatDuongChat", "ignans"): ("Lignans", True),
        ("HoatChatDuongChat", "matalaxyl"): ("Metalaxyl", True),
        ("HoatChatDuongChat", "mancozed"): ("Mancozeb", True),
        ("HoatChatDuongChat", "difenconazole"): ("Difenoconazole", True),
        ("HoatChatDuongChat", "thiamethoxan"): ("Thiamethoxam", True),
        ("HoatChatDuongChat", "beta cyflutlirin"): ("Beta-Cyfluthrin", False),
        ("HoatChatDuongChat", "decamethirin"): ("Deltamethrin", False),
        ("HoatChatDuongChat", "hàm lượng zm"): ("Hàm lượng Zn", False),
        ("SanPhamVatTu", "kali cloarua"): ("Kali clorua", False),
        ("SanPhamVatTu", "kalicorua"): ("Kali clorua", False),
        ("SanPhamVatTu", "phân lân sper"): ("Super lân", False),
        ("SanPhamVatTu", "surpacide 40nd"): ("Supracide 40ND", False),
        ("SanPhamVatTu", "phân chuồng hoại mục"): ("Phân chuồng hoai mục", False),
        ("SanPhamVatTu", "nấm xanh metarhizium anisopliae"): ("Nấm xanh (Metarhizium anisopliae)", False),
        ("SauBenh", "meloidogyne incognit"): ("Meloidogyne incognita", True),
        ("SauBenh", "đào rệp xanh"): ("Rệp đào", False),
        ("SauBenh", "vivoid"): ("Viroid", True),
        ("SauBenh", "bệnh serch"): ("Bệnh sọc", False),
        ("SauBenh", "hiện tượng đen xơ"): ("Hiện tượng đen xơ trên mít", True),
        ("BoPhanCay", "lá bị"): ("Lá bi", False),
        ("BoPhanCay", "mầm mầm"): ("Chồi mầm", False),
        ("DieuKienMoiTruong", "nhiệt độ 1-120 c"): ("nhiệt độ 10-12 °C", False),
        ("DieuKienMoiTruong", "nhiệt độ 120c"): ("nhiệt độ 12 °C", False),
        ("DieuKienMoiTruong", "nhiệt độ 80c"): ("nhiệt độ 8 °C", False),
        ("DieuKienMoiTruong", "đất phù xa"): ("Đất phù sa", True),
        ("DieuKienMoiTruong", "gió bảo"): ("gió bão", True),
        ("DiaDanh", "keynia"): ("Kenya", True),
        ("DiaDanh", "đông nam châu á"): ("Đông Nam Á", True),
    }
    for c in edc.concepts.values():
        nk = norm_vi_key(c.ten)
        if (c.sub_label, nk) in typo_renames:
            new_name, keep_old_alias = typo_renames[(c.sub_label, nk)]
            if keep_old_alias and c.ten and c.ten.casefold() != new_name.casefold():
                c.aliases.add(c.ten)
            else:
                c.aliases = {a for a in c.aliases if norm_vi_key(a) != nk}
            c.ten = new_name
        elif c.sub_label == "TinhTrang":
            fixed = re.sub(r"\bP205\b", "P2O5", c.ten)
            fixed = re.sub(r"\bK20\b", "K2O", fixed)
            if fixed != c.ten:
                c.aliases.add(c.ten)
                c.ten = fixed
            elif nk in _BARE_TRAIT_COLLISION_RENAMES:
                renamed_t = _BARE_TRAIT_COLLISION_RENAMES[nk]
                c.aliases = {a for a in c.aliases if norm_vi_key(a) != nk}
                c.ten = renamed_t
        elif c.sub_label == "GiaiDoanSinhTruong" and nk == "phân hóa đồng":
            c.aliases.add(c.ten)
            c.ten = "phân hóa đòng"

    edge_deg: dict[str, int] = defaultdict(int)
    for e in edges:
        edge_deg[e["src_key"]] += 1
        edge_deg[e["dst_key"]] += 1

    def _merge_concept_group(
        member_keys: list[str],
        *,
        preferred_ten: str | None = None,
        winner_key_fn: Any = None,
        reason_code: str = "CONCEPT_SYNONYM_MERGED",
    ) -> None:
        live = [k for k in member_keys if k in edc.concepts]
        if len(live) < 2:
            return
        if winner_key_fn is not None:
            winner_ck = max(live, key=winner_key_fn)
        elif preferred_ten:
            pref_nk = norm_vi_key(preferred_ten)
            winner_ck = max(
                live,
                key=lambda k: (1 if norm_vi_key(edc.concepts[k].ten) == pref_nk else 0, edge_deg.get(k, 0), -len(k)),
            )
        else:
            winner_ck = max(live, key=lambda k: (edge_deg.get(k, 0), -len(k)))

        winner = edc.concepts[winner_ck]
        if preferred_ten and winner.ten.casefold() != preferred_ten.casefold():
            winner.aliases.add(winner.ten)
            winner.ten = preferred_ten

        remap_local: dict[str, str] = {}
        for lk in live:
            if lk == winner_ck:
                continue
            loser = edc.concepts.pop(lk)
            if loser.ten and loser.ten.casefold() != winner.ten.casefold():
                winner.aliases.add(loser.ten)
            for al in loser.aliases:
                if al and al.casefold() != winner.ten.casefold():
                    winner.aliases.add(al)
            for pk, pv in loser.properties.items():
                winner.properties.setdefault(pk, pv)
            if lk in concept_first_pid:
                concept_first_pid.setdefault(winner_ck, concept_first_pid.pop(lk))
            edge_deg[winner_ck] += edge_deg.get(lk, 0)
            remap_local[lk] = winner_ck

        if remap_local:
            new_edges: list[dict[str, Any]] = []
            for e in edges:
                sk, dk = e["src_key"], e["dst_key"]
                if sk in remap_local or dk in remap_local:
                    e = dict(e)
                    if sk in remap_local:
                        e["src_key"] = remap_local[sk]
                    if dk in remap_local:
                        e["dst_key"] = remap_local[dk]
                if e["src_label"] == e["dst_label"] and e["src_key"] == e["dst_key"]:
                    continue
                new_edges.append(e)
            edges[:] = new_edges
            if triage is not None:
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": reason_code,
                    "sub_label": winner.sub_label,
                    "winner_key": winner_ck,
                    "merged_count": len(remap_local),
                }])

    # 3) Hợp nhất theo bảng đồng nghĩa tường minh trong cùng sub_label
    synonym_tables: dict[str, list[tuple[str, set[str]]]] = {
        "HoatChatDuongChat": [
            ("Đạm", {"n", "đạm", "đạm n", "nitơ", "nitrogen"}),
            ("Lân", {"p", "lân", "lân p", "phốt pho", "phospho", "phosphor", "phosphorus"}),
            ("P2O5", {"p2o5", "lân p2o5", "p2o", "p205"}),
            ("Kali", {"k", "kali", "kali k", "ka-li", "potassium"}),
            ("K2O", {"k2o", "kali k2o", "k20"}),
            ("Canxi", {"ca", "canxi", "calci", "calcium"}),
            ("CaO", {"cao", "canxi cao", "vôi cao"}),
            ("Magiê", {"mg", "magiê", "magie", "ma nhê", "magnesi", "magnesium"}),
            ("Bo", {"b", "bo", "boron"}),
            ("Kẽm", {"zn", "kẽm", "zinc"}),
            ("Đồng", {"cu", "đồng", "copper"}),
            ("Sắt", {"fe", "sắt", "iron"}),
            ("Mangan", {"mn", "mangan"}),
            ("Lưu huỳnh", {"s", "lưu huỳnh", "sulfur", "lưu huỳnh s"}),
            ("Selen", {"se", "selen", "seleni", "selenium"}),
            ("Vitamin B1", {"vitamin b1", "thiamin", "thiamine"}),
            ("Vitamin B2", {"vitamin b2", "riboflavin"}),
            ("Vitamin B3", {"vitamin b3", "vitamin pp", "niacin"}),
            ("Axit folic", {"axit folic", "axít folic", "acid folic", "folate", "vitamin b9"}),
            ("Vitamin E", {"vitamin e", "tocopherol"}),
            ("Carbohydrate", {"carbohydrate", "carbohydrat", "cacbohydrat", "hydrat cac-bon", "gluxit", "glucid"}),
            ("Chất béo", {"chất béo", "lipid", "lipit"}),
            ("Sucrose", {"sucrose", "saccarose", "saccaroza", "đường saccaro", "saccharose"}),
            ("Glucose", {"glucose", "glucoza", "đường gluco"}),
            ("Fructose", {"fructose", "fructoza"}),
            ("Axit amin", {"axit amin", "axít amin", "amino axit", "amino acid", "acid amin"}),
            ("Lysine", {"lysine", "lysin", "li-sin"}),
            ("Axit citric", {"axit citric", "axít citric", "acid citric", "acid xitric", "axit xitric"}),
            ("Lycopene", {"lycopene", "lycopen", "lycopin"}),
            ("Caroten", {"caroten", "carotene"}),
            ("Carotenoid", {"carotenoid", "carotenoit"}),
            ("Solanin", {"solanin", "solanine"}),
            ("Tannin", {"tannin", "tanin"}),
            ("Enzyme", {"enzyme", "enzym"}),
        ],
        "TacGiaDonVi": [
            ("Carl Linnaeus", {"carl linnaeus", "linnaeus", "c. linnaeus"}),
            ("Norman Borlaug", {"norman borlaug", "norman e. borlaug"}),
            (
                "Bộ Nông nghiệp và Phát triển nông thôn",
                {
                    "bộ nông nghiệp và phát triển nông thôn",
                    "bộ nn-ptnt",
                    "bộ nn&ptnt",
                    "bộ nn và ptnt",
                    "bộ nông nghiệp & ptnt",
                    "bộ nông nghiệp và ptnt",
                    "bộ nông nghiệp & phát triển nông thôn",
                },
            ),
            (
                "Trung tâm Nghiên cứu và Phát triển Đậu đỗ",
                {
                    "trung tâm nghiên cứu và phát triển đậu đỗ",
                    "tt nghiên cứu và phát triển đậu đỗ",
                    "trung tâm nc và pt đậu đỗ",
                    "trung tâm nc&pt đậu đỗ",
                    "trung tâm nghiên cứu & phát triển đậu đỗ",
                    "ttnc&pt đậu đỗ",
                    "trung tâm nghiên cứu và pt đậu đỗ",
                },
            ),
            ("Viện Lúa Đồng bằng sông Cửu Long", {"viện lúa đồng bằng sông cửu long", "viện lúa đbscl", "viện lúa đbcl"}),
            (
                "Viện Cây lương thực và Cây thực phẩm",
                {"viện cây lương thực và cây thực phẩm", "viện clt và ctp", "viện clt&ctp", "viện cây lương thực & cây thực phẩm"},
            ),
            ("CIMMYT", {"cimmyt", "trung tâm cải tạo ngô và lúa mì quốc tế", "trung tâm cải tiến ngô và lúa mì quốc tế"}),
            ("ICRISAT", {"icrisat", "viện nghiên cứu cây trồng nhiệt đới bán khô hạn quốc tế"}),
            ("AVRDC", {"avrdc", "trung tâm nghiên cứu và phát triển rau châu á", "trung tâm rau thế giới"}),
            ("IRRI", {"irri", "viện nghiên cứu lúa quốc tế", "viện lúa quốc tế"}),
            (
                "Tập đoàn Giống cây trồng Việt Nam",
                {
                    "vinaseed",
                    "vinaseed group",
                    "tập đoàn giống cây trồng việt nam",
                    "công ty cổ phần giống cây trồng trung ương",
                    "công ty giống cây trồng trung ương",
                    "công ty cổ phần tập đoàn giống cây trồng việt nam",
                },
            ),
            (
                "Tập đoàn Lộc Trời",
                {"tập đoàn lộc trời", "agpps", "công ty bảo vệ thực vật an giang", "công ty cổ phần bảo vệ thực vật an giang"},
            ),
            ("Đại học Kasetsart", {"đại học kasetsart", "đại học kasertsat", "kasetsart university"}),
            ("Công ty Monsanto", {"công ty monsanto", "monsanto", "công ty mosanto", "mosanto"}),
        ],
        "DiaDanh": [
            ("Đồng bằng sông Cửu Long", {"đồng bằng sông cửu long", "đbscl", "vùng đbscl", "vùng đồng bằng sông cửu long"}),
            ("Đồng bằng sông Hồng", {"đồng bằng sông hồng", "đbsh", "vùng đbsh", "vùng đồng bằng sông hồng"}),
            ("Bắc Trung Bộ", {"bắc trung bộ", "btb", "vùng bắc trung bộ"}),
            ("Trung du và miền núi phía Bắc", {"trung du và miền núi phía bắc", "trung du mnpb", "tdmnpb", "trung du miền núi phía bắc"}),
            ("Miền Bắc", {"miền bắc", "phía bắc", "các tỉnh phía bắc", "các tỉnh miền bắc"}),
            ("Miền Nam", {"miền nam", "phía nam", "các tỉnh phía nam", "các tỉnh miền nam"}),
            ("Việt Nam", {"việt nam", "vn"}),
            ("Hoa Kỳ", {"hoa kỳ", "mỹ"}),
            ("Úc", {"úc", "australia"}),
            ("Philippines", {"philippines", "philippin", "phi-líp-pin"}),
            ("Brazil", {"brazil", "brasil"}),
            ("Campuchia", {"campuchia", "cambodia"}),
            ("Mexico", {"mexico", "mêhicô", "mê-hi-cô"}),
            ("Myanmar", {"myanmar", "miến điện"}),
            ("Mỹ Latinh", {"mỹ latinh", "châu mỹ la tinh", "mỹ la tinh", "châu mỹ latinh"}),
            ("Đông Nam Á", {"đông nam á", "đông nam châu á"}),
        ],
        "BoPhanCay": [
            ("Trụ giữa lá mầm", {"trụ giữa lá mầm", "trụ gian lá mầm"}),
            ("Nội nhũ rắn", {"nội nhũ rắn", "cùi dừa", "thịt dừa"}),
            ("Vỏ quả giữa", {"vỏ quả giữa", "vỏ xơ dừa", "xơ dừa"}),
        ],
        "SanPhamVatTu": [
            ("Kali clorua", {"kali clorua", "kali cloarua", "kalicorua", "kcl", "kali kcl"}),
            ("Super lân", {"super lân", "supe lân", "lân supe", "phân lân sper", "phân super lân"}),
        ],
        "TinhTrang": [
            ("Khối lượng 1000 hạt", {"khối lượng 1000 hạt", "khối lượng 1.000 hạt", "trọng lượng 1000 hạt", "trọng lượng 1.000 hạt", "p1000 hạt"}),
        ],
    }
    for sub_lbl, groups in synonym_tables.items():
        for canon_ten, variants in groups:
            matched = [
                ck for ck, c in edc.concepts.items()
                if c.sub_label == sub_lbl and norm_vi_key(c.ten) in variants
            ]
            if len(matched) >= 2:
                _merge_concept_group(matched, preferred_ten=canon_ten, reason_code=f"{sub_lbl.upper()}_SYNONYM_MERGED")
            elif len(matched) == 1 and sub_lbl in {"HoatChatDuongChat", "DiaDanh"}:
                # Giữ nguyên 'Mangan' / 'Việt Nam' không ép đổi tên nếu chỉ có 1 nút
                pass

    # 4) Hợp nhất :SauBenh theo gốc chuẩn hóa & giao thoa alias (bảo vệ Bọ dưa vs Bọ dừa)
    pest_canon_pref: dict[str, str] = {
        "syn:benh_kho_van": "Bệnh khô vằn",
        "syn:sau_duc_than_2_cham": "Sâu đục thân 2 chấm",
        "syn:benh_vang_lun_lun_xoan_la": "Bệnh vàng lùn - lùn xoắn lá",
    }
    pest_buckets: dict[str, list[str]] = defaultdict(list)
    for ck, c in list(edc.concepts.items()):
        if c.sub_label == "SauBenh":
            pest_buckets[_pest_canon_key(c.ten)].append(ck)
    for pkey, cks in pest_buckets.items():
        if len(cks) < 2:
            continue
        # Bỏ qua nếu vô tình gom 'bọ dưa' và 'bọ dừa'
        norms_in_grp = {norm_vi_key(edc.concepts[k].ten) for k in cks}
        if {"bọ dưa", "bọ dừa"}.issubset(norms_in_grp):
            continue
        pref_t = pest_canon_pref.get(pkey)
        _merge_concept_group(
            cks,
            preferred_ten=pref_t,
            winner_key_fn=None if pref_t else (
                lambda k: (1 if norm_vi_key(edc.concepts[k].ten).startswith("bệnh ") else 0, edge_deg.get(k, 0), -len(k))
            ),
            reason_code="SAUBENH_CANON_MERGED",
        )

    # Giao thoa norm_vi_key(ten) nằm trong aliases của node SauBenh khác (kèm rào cản chi khoa học & tên bệnh độc lập)
    pest_by_norm: dict[str, list[str]] = defaultdict(list)
    for ck, c in edc.concepts.items():
        if c.sub_label == "SauBenh":
            pest_by_norm[norm_vi_key(c.ten)].append(ck)
    for host_ck in sorted(edc.concepts.keys()):
        host = edc.concepts.get(host_ck)
        if host is None or host.sub_label != "SauBenh":
            continue
        host_nk = norm_vi_key(host.ten)
        host_genera = _extract_pest_genera(host)
        merge_targets: list[str] = [host_ck]
        for al in list(host.aliases):
            al_nk = norm_vi_key(al)
            if len(al_nk) < 5 or al_nk == host_nk or al_nk in _SAUBENH_FORBIDDEN_ALIAS_MERGE:
                continue
            if {host_nk, al_nk} == {"bọ dưa", "bọ dừa"}:
                continue
            for cand_ck in pest_by_norm.get(al_nk, ()):
                if cand_ck in edc.concepts and cand_ck != host_ck and cand_ck not in merge_targets:
                    cand = edc.concepts[cand_ck]
                    cand_genera = _extract_pest_genera(cand)
                    if host_genera and cand_genera and host_genera.isdisjoint(cand_genera):
                        continue
                    merge_targets.append(cand_ck)
        if len(merge_targets) >= 2:
            _merge_concept_group(
                merge_targets,
                winner_key_fn=lambda k, _h=host_ck: (1 if k == _h else 0, edge_deg.get(k, 0), -len(k)),
                reason_code="SAUBENH_ALIAS_MERGED",
            )

    # 5) Hợp nhất :TacGiaDonVi bỏ học hàm/học vị & dấu uý/úy + giao thoa aliases
    author_buckets: dict[str, list[str]] = defaultdict(list)
    for ck, c in edc.concepts.items():
        if c.sub_label == "TacGiaDonVi":
            stripped = _strip_author_titles(c.ten)
            ak = _normalize_vi_tone_author(stripped)
            if len(ak) >= 6:
                author_buckets[ak].append(ck)
    for ak, cks in author_buckets.items():
        if len(cks) >= 2:
            _merge_concept_group(
                cks,
                winner_key_fn=lambda k: (
                    1 if _strip_author_titles(edc.concepts[k].ten).casefold() == edc.concepts[k].ten.strip().casefold() else 0,
                    edge_deg.get(k, 0),
                    -len(k),
                ),
                reason_code="AUTHOR_TITLE_MERGED",
            )

    author_by_norm: dict[str, list[str]] = defaultdict(list)
    for ck, c in edc.concepts.items():
        if c.sub_label == "TacGiaDonVi":
            author_by_norm[_normalize_vi_tone_author(_strip_author_titles(c.ten))].append(ck)
    for host_ck in sorted(edc.concepts.keys()):
        host = edc.concepts.get(host_ck)
        if host is None or host.sub_label != "TacGiaDonVi":
            continue
        host_nk = _normalize_vi_tone_author(_strip_author_titles(host.ten))
        merge_targets = [host_ck]
        for al in list(host.aliases):
            al_nk = _normalize_vi_tone_author(_strip_author_titles(al))
            if len(al_nk) < 5 or al_nk == host_nk:
                continue
            for cand_ck in author_by_norm.get(al_nk, ()):
                if cand_ck in edc.concepts and cand_ck != host_ck and cand_ck not in merge_targets:
                    merge_targets.append(cand_ck)
        if len(merge_targets) >= 2:
            _merge_concept_group(
                merge_targets,
                winner_key_fn=lambda k: (edge_deg.get(k, 0), -len(k)),
                reason_code="AUTHOR_ALIAS_MERGED",
            )

    # 6) Hợp nhất :GiaiDoanSinhTruong khác nhau trổ <-> trỗ (giữ nguyên số & dấu gạch ngang!)
    stage_buckets: dict[str, list[str]] = defaultdict(list)
    for ck, c in edc.concepts.items():
        if c.sub_label == "GiaiDoanSinhTruong":
            sk_norm = re.sub(r"\btrổ\b", "trỗ", norm_vi_key(c.ten))
            stage_buckets[sk_norm].append(ck)
    for sk_norm, cks in stage_buckets.items():
        if len(cks) >= 2:
            _merge_concept_group(
                cks,
                winner_key_fn=lambda k: (1 if "trỗ" in norm_vi_key(edc.concepts[k].ten) else 0, edge_deg.get(k, 0), -len(k)),
                reason_code="STAGE_TONE_MERGED",
            )

    # 7) Chốt trùng tên chuẩn chính xác trong cùng sub_label sau khi sửa lỗi chính tả
    exact_buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    for ck, c in edc.concepts.items():
        exact_buckets[(c.sub_label, norm_vi_key(c.ten))].append(ck)
    for cks in exact_buckets.values():
        if len(cks) >= 2:
            _merge_concept_group(cks, reason_code="EXACT_NORM_MERGED")

    # 8) Bắc cầu :SauBenh -[:CO_TRIEU_CHUNG]-> :TrieuChung cho các cặp trùng tên chuẩn
    trieu_by_norm: dict[str, str] = {}
    for ck, c in edc.concepts.items():
        if c.sub_label != "TrieuChung":
            continue
        nk = norm_vi_key(c.ten)
        trieu_by_norm.setdefault(nk, ck)
        t_stem = re.sub(r"^(?:triệu chứng|hiện tượng)\s+", "", nk).strip()
        if len(t_stem) >= 4:
            trieu_by_norm.setdefault(t_stem, ck)

    existing_pairs: set[tuple[str, str]] = {
        (e["src_key"], e["dst_key"])
        for e in edges
    } | {
        (e["dst_key"], e["src_key"])
        for e in edges
    }
    bridged_count = 0
    for sb_ck, sb in list(edc.concepts.items()):
        if sb.sub_label != "SauBenh":
            continue
        sb_nk = norm_vi_key(sb.ten)
        sb_stem = re.sub(r"^(?:bệnh|nấm|hiện tượng)\s+", "", sb_nk).strip()
        tc_ck = None
        if len(sb_stem) >= 4 and sb_stem in trieu_by_norm:
            tc_ck = trieu_by_norm[sb_stem]
        elif len(sb_nk) >= 4 and sb_nk in trieu_by_norm:
            tc_ck = trieu_by_norm[sb_nk]
        if not tc_ck or (sb_ck, tc_ck) in existing_pairs:
            continue
        existing_pairs.add((sb_ck, tc_ck))
        bridge_props: dict[str, Any] = {"provenance": "pesticide_guidance_structure"}
        hint_pid = concept_first_pid.get(sb_ck) or concept_first_pid.get(tc_ck)
        if hint_pid is not None:
            bridge_props["source_page_id"] = hint_pid
        edges.append({
            "rel_type": "CO_TRIEU_CHUNG",
            "src_label": "SauBenh",
            "src_key_field": "concept_key",
            "src_key": sb_ck,
            "dst_label": "TrieuChung",
            "dst_key_field": "concept_key",
            "dst_key": tc_ck,
            "props": bridge_props,
        })
        bridged_count += 1
    if bridged_count and triage is not None:
        triage.extend([{
            "tier": "tier1_auto",
            "code": "SAUBENH_TRIEUCHUNG_BRIDGED",
            "bridged_count": bridged_count,
        }])


_OPTIMAL_CONDITION_RE = re.compile(
    r"(?i)\b(?:thích\s+(?:hợp|nghi|ứng)|phù\s+hợp|thuận\s+lợi|sinh\s+trưởng\s+(?:mạnh|tốt|ổn\s+định)|"
    r"phát\s+triển\s+(?:mạnh|tốt|rộ)|ưa\s+ẩm|ưa\s+nắng)\b"
)


def repair_adverse_thich_hop_voi_edges(
    edges: list[dict[str, Any]],
    triage: list[dict[str, Any]],
    entity_names_by_key: dict[str, list[str]] | None = None,
    *,
    promote_chiu_duoc: bool = False,
) -> None:
    """Kiểm tra quote của cạnh THICH_HOP_VOI -> DieuKienMoiTruong mang tính bất lợi; sửa đảo cực, tách CHIU_DUOC (v5.5) hoặc loại bỏ."""
    names_map = entity_names_by_key or {}
    repaired: list[dict[str, Any]] = []
    for e in edges:
        if e["rel_type"] == "THICH_HOP_VOI" and e["dst_label"] == "DieuKienMoiTruong":
            props = dict(e.get("props") or {})
            quote = str(props.get("quote") or "")
            qual = str(props.get("qualifier_text") or "")
            dst_names = " ".join(names_map.get(e["dst_key"], [e["dst_key"]])).lower()
            is_adverse_dst = any(kw in dst_names for kw in _ADVERSE_CONDITION_KEYWORDS)
            txt = f"{quote} {qual}".strip().lower()
            if is_adverse_dst and txt and _ADVERSE_NEG_RE.search(txt) and not _ADVERSE_POS_RE.search(txt):
                if e["src_label"] in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"} and not re.search(
                    r"(?i)\b(?:tránh\s+phun|hạn\s+chế\s+ở|tránh\s+lúc)\b", txt
                ):
                    e = dict(e)
                    e["rel_type"] = "NHAY_CAM_VOI"
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "THICH_HOP_VOI_POLARITY_FIXED",
                        "src_key": e["src_key"],
                        "dst_key": e["dst_key"],
                        "new_rel_type": "NHAY_CAM_VOI",
                    }])
                    repaired.append(e)
                else:
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "THICH_HOP_VOI_INVERSION_DROPPED",
                        "src_key": e["src_key"],
                        "dst_key": e["dst_key"],
                    }])
                continue
            if (
                promote_chiu_duoc
                and is_adverse_dst
                and txt
                and _ENV_TOLERANCE_RE.search(txt)
                and not _OPTIMAL_CONDITION_RE.search(quote)
                and e["src_label"] in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"}
            ):
                e = dict(e)
                e["rel_type"] = "CHIU_DUOC"
                props["qualifier_text"] = "chịu được"
                e["props"] = props
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": "THICH_HOP_VOI_PROMOTED_CHIU_DUOC",
                    "src_key": e["src_key"],
                    "dst_key": e["dst_key"],
                }])
                repaired.append(e)
                continue
        repaired.append(e)
    edges[:] = repaired


def _extract_cooccurrence_snippet(clean_text: str, s_names: list[str], d_names: list[str]) -> str:
    """Trích câu hoặc dòng nguyên văn trong clean_text nơi cả hai đầu mút cùng xuất hiện."""
    if not clean_text:
        return ""
    for seg in re.split(r"(?<=[.!?;])\s+|\n+", clean_text):
        seg_s = seg.strip()
        if not seg_s:
            continue
        seg_norm = norm_vi_key(seg_s)
        if any(sn in seg_norm for sn in s_names) and any(dn in seg_norm for dn in d_names):
            return seg_s[:280] if len(seg_s) > 280 else seg_s
    # Nếu cùng đoạn văn nhưng khác câu, lấy đoạn đầu ngắn gọn đảm bảo là substring nguyên văn
    for ln in clean_text.splitlines():
        ln_s = ln.strip()
        if ln_s and len(ln_s) <= 280:
            ln_n = norm_vi_key(ln_s)
            if any(sn in ln_n for sn in s_names) or any(dn in ln_n for dn in d_names):
                return ln_s
    return clean_text.strip()[:240]


def repair_schema_and_attach_provenance(
    *,
    edges: list[dict[str, Any]],
    pesticide_guidances: list[dict[str, Any]],
    edc: EdcCanonicalizer,
    page_primary_subject: dict[int, tuple[str, str, str]],
    units_by_pid: dict[int, list[dict[str, Any]]],
    units_by_id: dict[str, str],
    crop_first_pid: dict[str, int],
    variety_first_pid: dict[str, int],
    group_first_pid: dict[str, int],
    subgroup_first_pid: dict[str, int],
    taxon_first_pid: dict[str, int],
    concept_first_pid: dict[str, int],
    run_id: str,
    triage: list[dict[str, Any]],
    entity_names_by_key: dict[str, list[str]] | None = None,
) -> None:
    """Sửa các cạnh sai hợp đồng schema và gắn provenance/unit_id/quote theo đồng xuất hiện thực tế."""
    repaired: list[dict[str, Any]] = []
    biocontrol_idx = 0

    sorted_units_by_pid: dict[int, list[dict[str, Any]]] = {
        pid_k: sorted(u_list, key=lambda x: x["order_index"])
        for pid_k, u_list in units_by_pid.items()
    }
    unit_norm_cache: dict[str, str] = {
        u["unit_id"]: norm_vi_key(u["clean_text"])
        for u_list in sorted_units_by_pid.values()
        for u in u_list
    }
    names_cache: dict[tuple[str, str], list[str]] = {}

    def _names_for(lbl: str, key: str) -> list[str]:
        ck = (lbl, key)
        if ck in names_cache:
            return names_cache[ck]
        if entity_names_by_key and key in entity_names_by_key:
            vals = [norm_vi_key(x) for x in entity_names_by_key[key] if len(norm_vi_key(x)) >= 2]
            if vals:
                names_cache[ck] = vals
                return vals
        if lbl == "PhanLoaiSinhHoc":
            raw = key.split(":")[-1].replace("_", " ")
            res = [norm_vi_key(raw)] if len(norm_vi_key(raw)) >= 2 else []
        elif key in edc.concepts:
            c = edc.concepts[key]
            res = [norm_vi_key(x) for x in (c.ten, *c.aliases) if len(norm_vi_key(x)) >= 2]
        else:
            raw = key.split(":")[-1].replace("_", " ")
            res = [norm_vi_key(raw)] if len(norm_vi_key(raw)) >= 2 else []
        names_cache[ck] = res
        return res

    def _first_pid_for(lbl: str, key: str) -> int | None:
        if lbl == "GiongCay":
            return variety_first_pid.get(key)
        if lbl == "CayTrong":
            return crop_first_pid.get(key)
        if lbl == "PhanNhomGiong":
            return subgroup_first_pid.get(key)
        if lbl == "NhomCay":
            return group_first_pid.get(key)
        if lbl == "PhanLoaiSinhHoc":
            return taxon_first_pid.get(key)
        return concept_first_pid.get(key)

    for e in edges:
        rt = e["rel_type"]
        sl, skf, sk = e["src_label"], e["src_key_field"], e["src_key"]
        dl, dkf, dk = e["dst_label"], e["dst_key_field"], e["dst_key"]
        props = dict(e.get("props") or {})

        if sl in _NON_REL_LABELS or dl in _NON_REL_LABELS:
            repaired.append(e)
            continue

        # 1) Thiên địch sinh học (SauBenh -[:BI_HAI_BOI]-> SanPhamVatTu) -> reify thành :HuongDanDacTri sinh học
        if (rt, sl, dl) == ("BI_HAI_BOI", "SauBenh", "SanPhamVatTu"):
            if dk in edc.concepts:
                edc.concepts[dk].properties["loai_vat_tu"] = "thien_dich_sinh_hoc"
            uid = str(props.get("unit_id") or "")
            quote = str(props.get("quote") or "")
            span_hash = str(props.get("span_hash") or "")
            pid = int(uid.split(":")[1]) if uid.startswith("u:") and uid.split(":")[1].isdigit() else None
            subj = page_primary_subject.get(pid) if pid is not None else None
            if subj and uid and quote:
                biocontrol_idx += 1
                fid = f"pest:biocontrol:{pid}:{biocontrol_idx}"
                pesticide_guidances.append({
                    "fact_id": fid,
                    "dosage_text": "",
                    "timing_text": "",
                    "generic_untargeted": False,
                    "biocontrol": True,
                })
                u_raw = units_by_id.get(uid, "")
                u_txt = u_raw if isinstance(u_raw, str) else str((u_raw or {}).get("clean_text") or "")
                c_start = u_txt.find(quote) if u_txt and quote else -1
                if c_start < 0 and u_txt and quote:
                    c_start = u_txt.lower().find(quote.lower())
                if c_start >= 0:
                    c_end = c_start + len(quote)
                elif u_txt:
                    c_start = 0
                    c_end = min(max(1, len(quote)), len(u_txt))
                else:
                    c_start = 0
                    c_end = max(1, len(quote))
                repaired.extend([
                    {
                        "rel_type": "CO_HUONG_DAN_DAC_TRI",
                        "src_label": subj[0],
                        "src_key_field": subj[1],
                        "src_key": subj[2],
                        "dst_label": "HuongDanDacTri",
                        "dst_key_field": "fact_id",
                        "dst_key": fid,
                        "props": {"provenance": "biocontrol_reification"},
                    },
                    {
                        "rel_type": "DAC_TRI_CHO",
                        "src_label": "HuongDanDacTri",
                        "src_key_field": "fact_id",
                        "src_key": fid,
                        "dst_label": "SauBenh",
                        "dst_key_field": "concept_key",
                        "dst_key": sk,
                        "props": {},
                    },
                    {
                        "rel_type": "SU_DUNG_VAT_TU",
                        "src_label": "HuongDanDacTri",
                        "src_key_field": "fact_id",
                        "src_key": fid,
                        "dst_label": "SanPhamVatTu",
                        "dst_key_field": "concept_key",
                        "dst_key": dk,
                        "props": {},
                    },
                    {
                        "rel_type": "CHUNG_MINH_BOI",
                        "src_label": "HuongDanDacTri",
                        "src_key_field": "fact_id",
                        "src_key": fid,
                        "dst_label": "DoanVanBan",
                        "dst_key_field": "unit_id",
                        "dst_key": uid,
                        "props": {
                            "unit_id": uid,
                            "quote": quote,
                            "char_start": int(c_start),
                            "char_end": int(c_end),
                            "span_hash": span_hash,
                            "run_id": run_id,
                        },
                    },
                    {
                        "rel_type": "TAO_BOI",
                        "src_label": "HuongDanDacTri",
                        "src_key_field": "fact_id",
                        "src_key": fid,
                        "dst_label": "PhienChay",
                        "dst_key_field": "run_id",
                        "dst_key": run_id,
                        "props": {},
                    },
                ])
            continue

        # 2) Các lỗi đảo chiều / nhầm nhãn phổ biến
        if (rt, sl, dl) == ("BAO_GOM", "TaiNguyenGen", "PhanNhomGiong"):
            rt = "CO_TAI_NGUYEN_GEN"
            sl, skf, sk, dl, dkf, dk = dl, dkf, dk, sl, skf, sk
        elif (rt, sl, dl) == ("BAO_GOM", "CayTrong", "PhanLoaiSinhHoc"):
            rt = "THUOC_PHAN_LOAI"
        elif (rt, sl, dl) == ("CO_NGUON_GOC_TU", "GiongCay", "TacGiaDonVi"):
            rt = "DUOC_CHON_TAO_BOI"
        elif (rt, sl, dl) == ("CO_XUAT_XU_TU", "TacGiaDonVi", "DiaDanh"):
            uid = str(props.get("unit_id") or "")
            pid = int(uid.split(":")[1]) if uid.startswith("u:") and uid.split(":")[1].isdigit() else None
            subj = page_primary_subject.get(pid) if pid is not None else None
            if subj and subj[0] in {"CayTrong", "GiongCay", "PhanNhomGiong"} and str(props.get("quote") or "").strip():
                sl, skf, sk = subj
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": "SCHEMA_ORG_ORIGIN_REATTACHED",
                    "rel_type": rt,
                    "reattached_subject": sk,
                    "dst_key": dk,
                }])
            else:
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": "SCHEMA_INVALID_EDGE_DROPPED",
                    "rel_type": rt,
                    "src_label": sl,
                    "src_key": sk,
                    "dst_label": dl,
                    "dst_key": dk,
                }])
                continue
        elif (rt, sl, dl) == ("DUNG_DE", "SauBenh", "CongDungSanPham"):
            triage.extend([{
                "tier": "tier1_auto",
                "code": "SCHEMA_INVALID_PEST_USAGE_DROPPED",
                "rel_type": rt,
                "src_label": sl,
                "src_key": sk,
                "dst_label": dl,
                "dst_key": dk,
            }])
            continue
        elif (rt, sl, dl) == ("CO_TAI_NGUYEN_GEN", "TinhTrang", "TaiNguyenGen"):
            uid = str(props.get("unit_id") or "")
            pid = int(uid.split(":")[1]) if uid.startswith("u:") and uid.split(":")[1].isdigit() else None
            subj = page_primary_subject.get(pid) if pid is not None else None
            if subj and subj[0] in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                sl, skf, sk = subj
            else:
                rt = "LIEN_QUAN_DEN"
        elif (rt, sl, dl) in {
            ("THICH_HOP_VOI", "CayTrong", "HoatChatDuongChat"),
            ("NHAY_CAM_VOI", "CayTrong", "HoatChatDuongChat"),
            ("THICH_HOP_VOI", "PhanLoaiSinhHoc", "BoPhanCay"),
            ("CHUA_HOAT_CHAT", "SauBenh", "HoatChatDuongChat"),
        }:
            if not props.get("qualifier_text"):
                props["qualifier_text"] = rt.lower()
            rt = "LIEN_QUAN_DEN"
        elif rt in {"LIEN_QUAN_DEN", "BAO_GOM"} and dl == "GiaiDoanSinhTruong" and sl in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"}:
            rt = "CO_GIAI_DOAN"
        elif rt == "LIEN_QUAN_DEN" and dl == "TrieuChung" and sl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            rt = "CO_TRIEU_CHUNG"

        if not is_domain_rel_allowed(rt, sl, dl):
            triage.extend([{
                "tier": "tier2_clustered",
                "code": "SCHEMA_EDGE_DROPPED",
                "rel_type": rt,
                "src_label": sl,
                "src_key": sk,
                "dst_label": dl,
                "dst_key": dk,
            }])
            continue

        # 3) Provenance nghiêm ngặt: không dùng *_first_pid mù; tìm text_unit đồng xuất hiện thật
        has_q = bool(str(props.get("quote") or "").strip())
        has_p = bool(str(props.get("provenance") or "").strip())

        if rt in {"BAO_GOM", "THUOC_PHAN_LOAI"} and "PhanLoaiSinhHoc" in {sl, dl} and not has_q:
            props.setdefault("provenance", "taxonomy_backbone")
            has_p = True

        # Nếu là page_structure có sẵn nhưng thiếu quote hoặc unit_id lệch trang, thử tìm unit đồng xuất hiện / đúng trang
        if not has_q and (not has_p or props.get("provenance") in {"page_structure", "infobox_structure", "page_context_bridge"}):
            s_names = _names_for(sl, sk)
            d_names = _names_for(dl, dk)
            src_pid = _first_pid_for(sl, sk)
            dst_pid = _first_pid_for(dl, dk)
            hint_pid = props.get("source_page_id")
            cand_pids: list[int] = []
            for p_cand in (hint_pid, dst_pid, src_pid):
                if isinstance(p_cand, int) and p_cand not in cand_pids:
                    cand_pids.append(p_cand)

            matched_unit: dict[str, Any] | None = None
            # Ưu tiên tìm trên các trang ứng viên nơi cả 2 đầu mút cùng xuất hiện trong 1 text_unit
            for cp in cand_pids:
                for u in sorted_units_by_pid.get(cp, []):
                    ut_norm = unit_norm_cache[u["unit_id"]]
                    if any(sn in ut_norm for sn in s_names) and any(dn in ut_norm for dn in d_names):
                        matched_unit = u
                        break
                if matched_unit is not None:
                    break

            # Với cạnh ngoài taxonomy chưa có provenance, thử tìm trên toàn bộ units nếu cần
            if matched_unit is None and not has_p and s_names and d_names:
                for pid_k in sorted(sorted_units_by_pid):
                    if pid_k in cand_pids:
                        continue
                    for u in sorted_units_by_pid[pid_k]:
                        ut_norm = unit_norm_cache[u["unit_id"]]
                        if any(sn in ut_norm for sn in s_names) and any(dn in ut_norm for dn in d_names):
                            matched_unit = u
                            break
                    if matched_unit is not None:
                        break

            if matched_unit is not None:
                props["source_page_id"] = int(matched_unit["page_id"])
                props["unit_id"] = matched_unit["unit_id"]
                snippet = _extract_cooccurrence_snippet(matched_unit["clean_text"], s_names, d_names)
                if snippet:
                    props["quote"] = snippet
                    has_q = True
                props["provenance"] = "infobox_structure" if matched_unit.get("chunk_kind") == "infobox" else (
                    props.get("provenance") or "cooccurrence_verified"
                )
                has_p = True
            elif props.get("provenance") in {"page_structure", "infobox_structure", "page_context_bridge"}:
                # Chỉ giữ page_structure/infobox_structure khi là cạnh cấu trúc cùng trang nguồn
                eff_pid = dst_pid if (rt == "BAO_GOM" and sl in {"CayTrong", "NhomCay"} and dst_pid is not None) else (
                    hint_pid if isinstance(hint_pid, int) else (src_pid if src_pid == dst_pid else None)
                )
                same_page_ok = (
                    (rt in {"BAO_GOM", "THUOC_PHAN_LOAI"} and eff_pid is not None)
                    or (src_pid is not None and src_pid == dst_pid)
                    or (props.get("provenance") == "page_context_bridge" and isinstance(hint_pid, int))
                )
                if same_page_ok and eff_pid is not None:
                    p_units = sorted(units_by_pid.get(eff_pid, []), key=lambda x: x["order_index"])
                    props["source_page_id"] = eff_pid
                    if p_units:
                        props["unit_id"] = p_units[0]["unit_id"]
                    has_p = True
                else:
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "ORPHAN_UNVERIFIED_EDGE_DROPPED",
                        "rel_type": rt,
                        "src_key": sk,
                        "dst_key": dk,
                    }])
                    continue
            else:
                # Cạnh hoàn toàn không có quote, không đồng xuất hiện và không cùng trang -> bỏ cạnh mồ côi
                if src_pid is not None and src_pid == dst_pid and rt in {"BAO_GOM", "THUOC_PHAN_LOAI", "CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                    p_units = sorted(units_by_pid.get(src_pid, []), key=lambda x: x["order_index"])
                    props["source_page_id"] = src_pid
                    if p_units:
                        props["unit_id"] = p_units[0]["unit_id"]
                    props["provenance"] = "page_structure"
                    has_p = True
                else:
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "ORPHAN_UNVERIFIED_EDGE_DROPPED",
                        "rel_type": rt,
                        "src_key": sk,
                        "dst_key": dk,
                    }])
                    continue

        if not has_q and not has_p:
            continue

        repaired.append({
            "rel_type": rt,
            "src_label": sl,
            "src_key_field": skf,
            "src_key": sk,
            "dst_label": dl,
            "dst_key_field": dkf,
            "dst_key": dk,
            "props": props,
        })

    edges[:] = repaired


_PEST_FORMULATION_RE = re.compile(
    r"\s+\d+(?:[.,]\d+)?\s*(?:ec|wp|wg|wdg|sc|sl|sp|ew|me|od|fs|gr|g|bhnt|dd|nd)\b.*$",
    re.IGNORECASE,
)
_GENERIC_STEM_DENY = frozenset({
    "thuốc",
    "phân",
    "phân bón",
    "thuốc trừ sâu",
    "thuốc trừ bệnh",
    "thuốc trừ cỏ",
    "thuốc bvtv",
    "thuốc bảo vệ thực vật",
})


def _pesticide_brand_stem(name: str) -> str:
    stem = _PEST_FORMULATION_RE.sub("", re.sub(r"\s+", " ", (name or "").strip().lower())).strip(" .,:;-")
    if len(stem) < 4 or stem in _GENERIC_STEM_DENY:
        return ""
    return stem


def bridge_pesticide_active_ingredients(
    *,
    edges: list[dict[str, Any]],
    edc: EdcCanonicalizer,
    pesticide_guidances: list[dict[str, Any]],
) -> int:
    """Bắc cầu HuongDanDacTri -> HoatChatDuongChat từ cạnh CHUA_HOAT_CHAT đã xác thực trong kho."""
    exact_prod_to_actives: dict[str, set[str]] = defaultdict(set)
    stem_to_actives: dict[str, set[str]] = defaultdict(set)

    for e in edges:
        if (
            e.get("rel_type") == "CHUA_HOAT_CHAT"
            and e.get("src_label") == "SanPhamVatTu"
            and e.get("dst_label") == "HoatChatDuongChat"
        ):
            pk = str(e.get("src_key") or "")
            ak = str(e.get("dst_key") or "")
            if not pk or not ak:
                continue
            exact_prod_to_actives[pk].add(ak)
            p_con = edc.concepts.get(pk)
            p_name = p_con.ten if p_con else pk.split(":")[-1].replace("_", " ")
            st = _pesticide_brand_stem(p_name)
            if st:
                stem_to_actives[st].add(ak)

    if not exact_prod_to_actives and not stem_to_actives:
        return 0

    active_guidance_fids = {
        str(pg.get("fact_id") or "")
        for pg in pesticide_guidances
        if pg.get("fact_id") and not pg.get("source_quarantined")
    }
    prod_links_by_fid: dict[str, list[str]] = defaultdict(list)
    existing_actives_by_fid: dict[str, set[str]] = defaultdict(set)
    seen_sigs: set[tuple[str, str, str]] = set()

    for e in edges:
        sig = (str(e.get("rel_type") or ""), str(e.get("src_key") or ""), str(e.get("dst_key") or ""))
        seen_sigs.add(sig)
        if e.get("rel_type") == "SU_DUNG_VAT_TU" and e.get("src_label") == "HuongDanDacTri":
            fid = str(e.get("src_key") or "")
            if fid not in active_guidance_fids:
                continue
            if e.get("dst_label") == "SanPhamVatTu":
                prod_links_by_fid[fid].append(str(e.get("dst_key") or ""))
            elif e.get("dst_label") == "HoatChatDuongChat":
                existing_actives_by_fid[fid].add(str(e.get("dst_key") or ""))

    added = 0
    for fid in sorted(prod_links_by_fid):
        cur_actives = existing_actives_by_fid[fid]
        for mk in prod_links_by_fid[fid]:
            cand_actives = set(exact_prod_to_actives.get(mk, ()))
            if not cand_actives:
                m_con = edc.concepts.get(mk)
                m_name = m_con.ten if m_con else mk.split(":")[-1].replace("_", " ")
                st = _pesticide_brand_stem(m_name)
                if st and 1 <= len(stem_to_actives.get(st, ())) <= 2:
                    cand_actives = set(stem_to_actives[st])
            for ak in sorted(cand_actives):
                if ak in cur_actives or ("SU_DUNG_VAT_TU", fid, ak) in seen_sigs:
                    continue
                seen_sigs.add(("SU_DUNG_VAT_TU", fid, ak))
                cur_actives.add(ak)
                edges.append({
                    "rel_type": "SU_DUNG_VAT_TU",
                    "src_label": "HuongDanDacTri",
                    "src_key_field": "fact_id",
                    "src_key": fid,
                    "dst_label": "HoatChatDuongChat",
                    "dst_key_field": "concept_key",
                    "dst_key": ak,
                    "props": {"provenance": "active_ingredient_bridge", "bridged_from_product": mk},
                })
                added += 1
    return added


_SPECIES_BREEDING_RE = re.compile(
    r"(?i)\b(?:chọn\s+giống|nhà\s+chọn\s+giống|lai\s+tạo|chọn\s+tạo|cây\s+lai|thụ\s+phấn\s+nhân\s+tạo)\b"
)
_REGULATORY_ORG_RE = re.compile(
    r"(?i)^(?:bộ\s+(?:nông\s+nghiệp|nông\s+lâm|nn|khoa\s+học)|cục\s+(?:trồng\s+trọt|nông\s+nghiệp)|"
    r"hội\s+đồng\s+khoa\s+học|sở\s+(?:nông\s+nghiệp|công\s+thương|nn|khoa\s+học)|"
    r"ủy\s+ban\s+nhân\s+dân|ubnd|liên\s+hợp\s+quốc|tổ\s+chức\s+lương\s+thực|"
    r"tổ\s+chức\s+y\s+tế\s+thế\s+giới|who\b|ngân\s+hàng\s+kiến\s+thức|quỹ\s+môi\s+trường|"
    r"hội\s+làm\s+vườn|trung\s+tâm\s+khuyến\s+nông|khuyến\s+nông|hợp\s+tác\s+xã|\bhtx\b|"
    r"dự\s+án\s+giz|liên\s+hiệp\s+giải\s+trình\s+tự|chương\s+trình\s+bảo\s+vệ\s+giống)\b"
)
_NON_BREEDING_QUOTE_RE = re.compile(
    r"(?i)\b(?:cấp\s+chứng\s+nhận|đăng\s+ký\s+(?:chỉ\s+dẫn|nhãn\s+hiệu)|độc\s+quyền\s+phân\s+phối|"
    r"phân\s+phối\s+bởi|công\s+nhận\s+(?:chính\s+thức|đặc\s+cách|lưu\s+hành|là\s+giống|giống|"
    r"cho\s+sản\s+xuất|sản\s+xuất\s+thử)|cho\s+phép\s+(?:sản\s+xuất\s+thử|lưu\s+hành)|"
    r"ban\s+hành\s+quyết\s+định|thông\s+qua\s+để\s+công\s+nhận|tiếp\s+nhận\s+hồ\s+sơ|"
    r"rapd|ssr|đa\s+chỉ\s+thị|nhóm\s+di\s+truyền|giải\s+trình\s+tự|khảo\s+sát\s+hương\s+vị|"
    r"vietgap|mô\s+hình\s+trình\s+diễn|lưu\s+giữ|bảo\s+tồn|công\s+bố\s+trong\s+nhóm|"
    r"theo\s+nông\s+dân|thời\s+vụ\s+gieo|quy\s+trình\s+của|chuyển\s+giao\s+bản\s+quyền|"
    r"nhà\s+phân\s+phối|nhập\s+khẩu\s+và\s+phân\s+phối|sở\s+hữu\s+thương\s+mại|"
    r"dùng\s+để\s+lai\s+với\s+các\s+giống\s+địa\s+phương)\b"
)
_DIRECT_BREEDING_QUOTE_RE = re.compile(
    r"(?i)\b(?:lai\s+tạo|chọn\s+tạo|chọn\s+lọc|phục\s+tráng|nhập\s+nội|tác\s+giả)\b"
)
_PATHOGEN_RE = re.compile(
    r"(?i)\b(?:do\s+nấm|gây\s+ra\s+bởi\s+nấm|nấm\s+oomycete|phytophthora|rhizoctonia|"
    r"rizoctonia|sclerotium|pythium|fusarium|colletotrichum|phaeoisariopsis|"
    r"alternaria|ustilaginoidea|ralstonia|xanthomonas)\b"
)
_VECTOR_KW_RE = re.compile(r"(?i)\b(?:truyền|môi\s+giới|trung\s+gian|phát\s+tán)\b")
_VECTOR_ORGANISM_RE = re.compile(r"(?i)\b(?:rầy|rệp|bọ|kiến|sâu|nhện|muỗi|ruồi)\b")
_MODERATE_RES_RE = re.compile(
    r"(?i)(?:chống\s+chịu\s+(?:trung\s+bình|tương\s+đối|khá)|"
    r"kháng\s+(?:vừa|trung\s+bình)|hơi\s+kháng|cấp\s+[4567]\b|điểm\s+[2345]\b)"
)
_SUSCEPTIBLE_RE = re.compile(
    r"(?i)(?:nhiễm\s+(?:nhẹ|trung\s+bình|nặng|\d)|hơi\s+nhiễm|"
    r"phản\s+ứng\s+với\s+bệnh.*cấp\s+[56789]|có\s+độc\s+lực\s+trên)"
)
_REF_COMPARISON_RE = re.compile(r"(?i)ở\s+những\s+vùng\s+giống")
_ENV_TOLERANCE_RE = re.compile(r"(?i)\b(?:chịu|chống\s+chịu)\b")
_IRRI_SUSCEPTIBLE_RE = re.compile(
    r"(?i)(?:\bcấp\s*(?:[6789]\b|5\s*[-–]\s*[789]\b|6\s*[-–]\s*[789]\b|7\s*[-–]\s*[89]\b)|"
    r"trung\s+bình\s+đến\s+yếu|chống\s+chịu\s+(?:kém|yếu)|kháng\s+(?:kém|yếu)|\bnhiễm\s+nặng\b)"
)
_IRRI_MODERATE_RE = re.compile(
    r"(?i)(?:\bcấp\s*(?:4\s*[-–]\s*[56]\b|3\s*[-–]\s*5\b|5\b)|kháng\s+(?:vừa|trung\s+bình)|"
    r"chống\s+chịu\s+trung\s+bình|hơi\s+nhiễm|nhiễm\s+nhẹ)"
)
_CLEAN_SEED_RE = re.compile(
    r"(?i)\b(?:chỉ\s+lấy\s+giống|chọn\s+(?:chồi|củ|hạt|dây|hom|cây\s+giống)\s+[^.;]{0,45}?"
    r"(?:sạch|không\s+bị|không\s+nhiễm)|không\s+có\s+triệu\s+chứng\s+bệnh|"
    r"sử\s+dụng\s+(?:củ|hạt|hom)\s+giống\s+sạch\s+bệnh)\b"
)
_ACTUAL_HARM_RE = re.compile(r"(?i)\b(?:gây\s+hại|nhiễm\s+nặng|bị\s+hại|tấn\s+công|mẫn\s+cảm|nhiễm\s+bệnh)\b")
_SPRAY_WEATHER_RE = re.compile(
    r"(?i)\b(?:không\s+(?:nên\s+)?phun|tránh\s+trời\s+mưa|khi\s+phun\s+thuốc|"
    r"trước\s+mưa\s+\d+\s*giờ|rắc\s+thuốc|phun\s+thuốc\s+trừ)\b"
)
_PEST_OUTBREAK_WEATHER_RE = re.compile(
    r"(?i)(?:bệnh\s+(?:gây\s+hại|thường\s+xuất\s+hiện|phát\s+sinh|phát\s+triển|biểu\s+hiện|lây\s+lan)|"
    r"mật\s+số\s+[^.;]{0,25}?cao|làm\s+tăng\s+tỷ\s+lệ\s+bệnh|gây\s+hại\s+rất\s+nhanh|"
    r"ruồi\s+thường\s+gây\s+hại|sâu\s+[^.;]{0,25}?phát\s+sinh|làm\s+đất\s+không\s+kỹ|"
    r"thiếu\s+ka-?li|vườn\s+trồng\s+dày|đất\s+chặt\s+dí|đất\s+bị\s+nén\s+dẽ|"
    r"thiếu\s+hữu\s+cơ|tốc\s+độ\s+sinh\s+trưởng\s+của\s+cây\s+chậm|hạn\s+chế\s+ở\s+các\s+vùng)"
)
_PREVENTIVE_SYMPTOM_RE = re.compile(
    r"(?i)\b(?:để\s+hạn\s+chế|nhằm\s+hạn\s+chế|hạn\s+chế\s+sự|để\s+chống|tránh\s+hiện\s+tượng|để\s+phòng\s+trị)\b"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.;\n]|,\s+(?:nhưng|tuy\s+nhiên|còn|đối\s+với)\s+|"
    r",\s*(?=[^,]{0,30}\b(?:bệnh|rầy|sâu|bọ|nhện|đạo\s+ôn|khô\s+vằn|bạc\s+lá|đốm|thán\s+thư|gỉ\s+sắt|sương\s+mai|phấn\s+trắng|vàng\s+lùn)\b))"
)
_VN_PLACE_NAMES = frozenset({
    "việt nam", "vn", "miền bắc", "miền nam", "miền trung", "đồng bằng sông cửu long",
    "đbscl", "đồng bằng sông hồng", "đbsh", "bắc trung bộ", "btb", "duyên hải nam trung bộ",
    "nam trung bộ", "đông nam bộ", "tây nam bộ", "tây nguyên", "trung du và miền núi phía bắc",
    "hà nội", "tp hồ chí minh", "tp. hcm", "hải phòng", "đà nẵng", "cần thơ",
    "an giang", "bạc liêu", "bắc giang", "bắc kạn", "bắc ninh", "bến tre", "bình định",
    "bình dương", "bình phước", "bình thuận", "cà mau", "cao bằng", "đắk lắk", "đắk nông",
    "điện biên", "đồng nai", "đồng tháp", "gia lai", "hà giang", "hà nam", "hà tĩnh",
    "hải dương", "hậu giang", "hòa bình", "hưng yên", "khánh hòa", "kiên giang", "kon tum",
    "lai châu", "lâm đồng", "lạng sơn", "lào cai", "long an", "nam định", "nghệ an",
    "ninh bình", "ninh thuận", "phú thọ", "phú yên", "quảng bình", "quảng nam", "quảng ngãi",
    "quảng ninh", "quảng trị", "sóc trăng", "sơn la", "tây ninh", "thái bình", "thái nguyên",
    "thanh hóa", "thừa thiên huế", "huế", "tiền giang", "trà vinh", "tuyên quang",
    "vĩnh long", "vĩnh phúc", "yên bái",
})


def _primary_entity_name(key: str, entity_names_by_key: dict[str, list[str]]) -> str:
    for item in entity_names_by_key.get(key) or ():
        s = str(item or "").strip()
        if s:
            return s
    return key.split(":")[-1].replace("_", " ").strip()


def _extract_target_clause(quote: str, target_names: list[str]) -> str:
    if not quote:
        return ""
    stems: list[str] = []
    for nm in target_names:
        nk = norm_vi_key(nm)
        if len(nk) >= 3:
            stems.append(nk)
        bare = re.sub(r"^(?:bệnh|nấm|hiện\s+tượng)\s+", "", nk).strip()
        if len(bare) >= 3 and bare not in stems:
            stems.append(bare)
    if not stems:
        return quote
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(quote) if c and c.strip()]
    matched = [c for c in clauses if any(st in norm_vi_key(c) for st in stems)]
    return "; ".join(matched) if matched else quote


def _extract_sentence_for_quote(unit_text: str, quote: str) -> str:
    if not unit_text or not quote:
        return quote
    idx = unit_text.find(quote)
    if idx < 0:
        idx = unit_text.lower().find(quote.lower())
    if idx < 0:
        return quote
    left = max(unit_text.rfind(".", 0, idx), unit_text.rfind("\n", 0, idx), unit_text.rfind(";", 0, idx))
    right_candidates = [pos for pos in (unit_text.find(".", idx + len(quote)), unit_text.find("\n", idx + len(quote))) if pos >= 0]
    right = min(right_candidates) if right_candidates else len(unit_text)
    return unit_text[left + 1 : right].strip()


def repair_semantic_relationships(
    edges: list[dict[str, Any]],
    triage: Any,
    entity_names_by_key: dict[str, list[str]] | None = None,
    units_by_id: dict[str, dict[str, Any]] | None = None,
) -> None:
    """Hậu kiểm ngữ nghĩa tất định cho 4 nhóm nhiễu + vòng 2 IRRI/đảo cực/hóa chất rỗng trên bundle.edges."""
    names_map = entity_names_by_key or {}
    units_map = units_by_id or {}
    stage1_edges: list[dict[str, Any]] = []

    for e in edges:
        rt = str(e.get("rel_type") or "")
        sl = str(e.get("src_label") or "")
        dl = str(e.get("dst_label") or "")
        sk = str(e.get("src_key") or "")
        dk = str(e.get("dst_key") or "")
        if rt == "AP_DUNG_TAI" and dl == "TacGiaDonVi" and sl in {"QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri"}:
            e_cur = dict(e)
            e_cur["rel_type"] = "LIEN_QUAN_DEN"
            stage1_edges.append(e_cur)
            continue

        if sl in _NON_REL_LABELS or dl in _NON_REL_LABELS:
            stage1_edges.append(e)
            continue

        e_cur = dict(e)
        props = dict(e_cur.get("props") or {})
        quote = str(props.get("quote") or "")
        dst_names = list(names_map.get(dk) or []) or [_primary_entity_name(dk, names_map)]
        dst_name = _primary_entity_name(dk, names_map)
        uid = str(props.get("unit_id") or "")
        u_entry = units_map.get(uid)
        unit_text = u_entry if isinstance(u_entry, str) else str((u_entry or {}).get("clean_text") or "")
        full_sent = _extract_sentence_for_quote(unit_text, quote)
        ctx_text = full_sent or quote

        # Luật E3 tiền xử lý: loại bỏ các cạnh phủ định / điều kiện bùng phát / hóa chất rỗng / chu trình sai
        if rt == "XEN_CANH_VOI" and re.search(
            r"(?i)\b(?:khó\s+đậu\s+quả|không\s+nên\s+trồng\s+xen|tránh\s+trồng\s+xen|không\s+trồng\s+xen)\b", quote
        ):
            triage.extend([{"tier": "tier1_auto", "code": "XEN_CANH_NEGATED_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if (
            rt == "THICH_HOP_VOI"
            and dl == "DieuKienMoiTruong"
            and sl in {"CayTrong", "GiongCay", "PhanNhomGiong", "NhomCay"}
            and (_SPRAY_WEATHER_RE.search(ctx_text) or (_PEST_OUTBREAK_WEATHER_RE.search(ctx_text) and not _ADVERSE_POS_RE.search(ctx_text)))
        ):
            triage.extend([{"tier": "tier1_auto", "code": "THICH_HOP_PEST_OR_SPRAY_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "CHUA_HOAT_CHAT" and sl == "HoatChatDuongChat" and dl == "HoatChatDuongChat":
            e_cur["rel_type"] = "LIEN_QUAN_DEN"
            props.setdefault("qualifier_text", "chuyen_hoa_hoat_chat")
            e_cur["props"] = props
            stage1_edges.append(e_cur)
            triage.extend([{"tier": "tier1_auto", "code": "CHUA_HOAT_CHAT_SELF_LABEL_DEMOTED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "LIEN_QUAN_DEN" and (
            (uid.startswith("u:1:") and props.get("provenance") == "cooccurrence_verified")
            or (
                props.get("provenance") == "page_context_bridge"
                and re.search(r"(?i)\b(?:hạn\s+chế|tránh|không\s+(?:nên\s+)?)\s*trồng\s+(?:gần|chung|cùng)\b", ctx_text)
            )
        ):
            triage.extend([{"tier": "tier1_auto", "code": "FALSE_COOCCURRENCE_OR_ANTI_INTERCROP_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "CHUA_HOAT_CHAT" and sl == "SanPhamVatTu" and dl == "HoatChatDuongChat":
            if (
                ("thuoc_goc_dong" in sk and "mancozeb" in dk)
                or ("ba_protein" in sk and "methyl_eugenol" in dk)
                or ("vicin" in sk and "npv" in dk)
            ):
                triage.extend([{"tier": "tier1_auto", "code": "WRONG_ACTIVE_PAIR_DROPPED", "src_key": sk, "dst_key": dk}])
                continue
            if not quote.strip() and ("booc_do" in sk or "bordeaux" in sk):
                props.setdefault("provenance", "pesticide_guidance_structure")
                e_cur["props"] = props

        if rt == "CUNG_CAP_DUONG_CHAT" and (
            (sl == "HoatChatDuongChat" and dl == "HoatChatDuongChat")
            or re.search(r"(?i)(?:ở\s+mức\s+không\s+tối\s+ưu|thiếu\s+hụt|đều\s+là\s+chất\s+béo\s+cả)", ctx_text)
        ):
            triage.extend([{"tier": "tier1_auto", "code": "NUTRIENT_FALSE_EDGE_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "CO_KY_CHU_PHU" and "ký chủ chính" in ctx_text.lower() and "ký chủ phụ" not in ctx_text.lower():
            triage.extend([{"tier": "tier1_auto", "code": "PRIMARY_HOST_NOT_SECONDARY_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "TRUYEN_BOI" and "gây những vết thương và là cơ hội" in ctx_text.lower():
            triage.extend([{"tier": "tier1_auto", "code": "MECHANICAL_WOUND_NOT_VECTOR_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "CO_NGUON_GOC_TU" and (
            any(
                phrase in ctx_text.lower()
                for phrase in (
                    "và rằng teosinte là con lai",
                    "có thể là kết quả của việc lai giữa 2 loài sorghum",
                    "ngô nguyên thuỷ bắt nguồn từ lai giữa ngô bọc",
                    "được dùng rộng làm giống nền cho nhiều phiên bản",
                    "thể hiện mối quan hệ rất gần gũi",
                )
            )
            or ("ke_chan_vit" in sk and "e. esculenta" in ctx_text.lower())
        ):
            triage.extend([{"tier": "tier1_auto", "code": "ORIGIN_CYCLE_OR_HOMOLOGY_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "THICH_NGHI_TAI" and re.search(
            r"(?i)(?:chưa\s+hoàn\s+toàn\s+an\s+toàn|trồng\s+hạn\s+chế|xuất\s+hiện\s+ở\s+việt\s+nam\s+vào\s+cuối\s+năm\s+1999|"
            r"trồng\s+không\s+thành\s+công|không\s+kết\s+trái\s+đúng\s+cách)",
            ctx_text,
        ):
            triage.extend([{"tier": "tier1_auto", "code": "REGION_ADAPTATION_NEGATED_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt in {"DUOC_CHON_TAO_BOI", "CO_XUAT_XU_TU"} and uid == "u:796:0002":
            if ("nm94" in sk and dl == "DiaDanh" and "thái lan" in dst_name.lower()) or (
                "kps" in sk and dl == "TacGiaDonVi" and "avrdc" in dst_name.lower()
            ):
                triage.extend([{"tier": "tier1_auto", "code": "PARALLEL_LIST_CROSS_WIRING_DROPPED", "src_key": sk, "dst_key": dk}])
                continue

        if rt == "DUNG_DE" and "gây hại đến sức khoẻ con người khi sử dụng làm thực phẩm" in ctx_text.lower():
            triage.extend([{"tier": "tier1_auto", "code": "TOXIN_USE_EDGE_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        if rt == "CO_TRIEU_CHUNG" and sl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and _PREVENTIVE_SYMPTOM_RE.search(quote):
            triage.extend([{"tier": "tier1_auto", "code": "PREVENTIVE_SYMPTOM_DROPPED", "src_key": sk, "dst_key": dk}])
            continue

        # Luật A: Làm sạch DUOC_CHON_TAO_BOI
        if rt == "DUOC_CHON_TAO_BOI" and dl == "TacGiaDonVi":
            if sl == "CayTrong":
                if not _SPECIES_BREEDING_RE.search(quote):
                    e_cur["rel_type"] = "LIEN_QUAN_DEN"
                    props.setdefault("qualifier_text", "to_chuc_tai_lieu_tham_khao")
                    e_cur["props"] = props
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "CHON_TAO_SPECIES_REF_DEMOTED",
                        "src_key": sk,
                        "dst_key": dk,
                    }])
            elif sl in {"GiongCay", "PhanNhomGiong", "TaiNguyenGen"}:
                is_reg_org = bool(_REGULATORY_ORG_RE.search(dst_name))
                is_non_breed_q = bool(_NON_BREEDING_QUOTE_RE.search(quote)) or (
                    ("dua_sap" in sk and "cấy mô" in quote.lower())
                    or ("dtdh" in sk and "melrose" in quote.lower())
                )
                has_direct_breed = bool(_DIRECT_BREEDING_QUOTE_RE.search(quote))
                if (is_reg_org or is_non_breed_q) and not has_direct_breed:
                    e_cur["rel_type"] = "LIEN_QUAN_DEN"
                    props.setdefault("qualifier_text", "co_quan_cong_nhan_hoac_phan_phoi")
                    e_cur["props"] = props
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "CHON_TAO_REGULATORY_OR_DIST_DEMOTED",
                        "src_key": sk,
                        "dst_key": dk,
                    }])

        # Luật E1: Thang cấp kháng IRRI (0-9) trên KHANG / CHONG_CHIU -> NHIEM / CHONG_CHIU
        elif rt in {"KHANG", "CHONG_CHIU"} and dl == "SauBenh":
            clause = _extract_target_clause(quote, dst_names)
            if _IRRI_SUSCEPTIBLE_RE.search(clause):
                if re.search(r"(?i)\bchống\s+chịu\s+tốt\b", clause):
                    e_cur["rel_type"] = "CHONG_CHIU"
                    props["qualifier_text"] = "chong_chiu_tu_mau_thuan_irri"
                    e_cur["props"] = props
                else:
                    e_cur["rel_type"] = "NHIEM"
                    props["qualifier_text"] = "nhiem_theo_thang_irri_hoac_yeu"
                    e_cur["props"] = props
                    triage.extend([{"tier": "tier1_auto", "code": "IRRI_GRADE_TO_NHIEM", "src_key": sk, "dst_key": dk}])
            elif rt == "KHANG" and _IRRI_MODERATE_RE.search(clause):
                e_cur["rel_type"] = "CHONG_CHIU"
                props["qualifier_text"] = "chong_chiu_trung_binh_irri"
                e_cur["props"] = props
                triage.extend([{"tier": "tier1_auto", "code": "IRRI_GRADE_TO_CHONG_CHIU", "src_key": sk, "dst_key": dk}])

        # Luật E2: Đảo cực trên BI_HAI_BOI -> loại bỏ chọn giống sạch bệnh hoặc câu phủ định ('không lo...') hoặc đổi sang KHANG / CHONG_CHIU
        elif rt == "BI_HAI_BOI" and dl == "SauBenh":
            clause = _extract_target_clause(quote, dst_names)
            if _CLEAN_SEED_RE.search(ctx_text) or re.search(
                r"(?i)\b(?:không\s+lo|không\s+(?:còn\s+)?bị\s+hại\s+bởi|bảo\s+vệ[^.;]{0,30}không\s+lo)\b",
                clause or ctx_text,
            ):
                triage.extend([{"tier": "tier1_auto", "code": "BI_HAI_CLEAN_OR_NEGATED_DROPPED", "src_key": sk, "dst_key": dk}])
                continue
            if clause and not _ACTUAL_HARM_RE.search(clause):
                if re.search(r"(?i)\b(?:giống\s+kháng\s+bệnh|kháng\s+tốt|kháng\s+cao|không\s+nhiễm)\b", clause):
                    e_cur["rel_type"] = "KHANG"
                    props["qualifier_text"] = "khang_dao_cuc_tu_bi_hai"
                    e_cur["props"] = props
                    triage.extend([{"tier": "tier1_auto", "code": "BI_HAI_POLARITY_TO_KHANG", "src_key": sk, "dst_key": dk}])
                elif re.search(r"(?i)\b(?:ít\s+nhiễm|ít\s+bị|chống\s+chịu\s+trung\s+bình|kháng\s+trung\s+bình|kháng\s+vừa)\b", clause):
                    e_cur["rel_type"] = "CHONG_CHIU"
                    props["qualifier_text"] = "chong_chiu_dao_cuc_tu_bi_hai"
                    e_cur["props"] = props
                    triage.extend([{"tier": "tier1_auto", "code": "BI_HAI_POLARITY_TO_CHONG_CHIU", "src_key": sk, "dst_key": dk}])

        # Luật B: Tách nấm/vi sinh gây bệnh trực tiếp khỏi TRUYEN_BOI
        elif rt == "TRUYEN_BOI" and sl == "SauBenh" and dl == "SauBenh":
            pathogen_hit = bool(_PATHOGEN_RE.search(f"{quote} {dst_name}"))
            has_vector_kw = bool(_VECTOR_KW_RE.search(quote))
            is_vector_org = bool(_VECTOR_ORGANISM_RE.search(dst_name))
            if pathogen_hit and not has_vector_kw and not is_vector_org:
                e_cur["rel_type"] = "CO_NGUON_GOC_TU"
                props.setdefault("qualifier_text", "tac_nhan_gay_benh")
                e_cur["props"] = props
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": "TRUYEN_BOI_PATHOGEN_RECLASSIFIED",
                    "src_key": sk,
                    "dst_key": dk,
                }])

        # Luật C: Chuẩn hóa nhãn cạnh giai đoạn & vùng phát sinh dịch hại
        elif rt == "BAO_GOM" and dl == "GiaiDoanSinhTruong" and sl in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"}:
            e_cur["rel_type"] = "CO_GIAI_DOAN"
        elif rt == "THICH_NGHI_TAI" and sl == "SauBenh" and dl == "DiaDanh":
            e_cur["rel_type"] = "PHAT_SINH_TAI"
            triage.extend([{
                "tier": "tier1_auto",
                "code": "PEST_REGION_REL_NORMALIZED",
                "src_key": sk,
                "dst_key": dk,
            }])

        stage1_edges.append(e_cur)

    # Luật D3: Xung đột CO_XUAT_XU_TU -> Việt Nam (từ Infobox :0000) với xuất xứ nước ngoài
    origins_by_subj: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, e in enumerate(stage1_edges):
        if e.get("rel_type") == "CO_XUAT_XU_TU" and e.get("dst_label") == "DiaDanh":
            origins_by_subj[(str(e.get("src_label") or ""), str(e.get("src_key") or ""))].append(idx)
    for (sl_o, sk_o), idxs_o in origins_by_subj.items():
        if len(idxs_o) < 2:
            continue
        has_foreign = False
        vn_infobox_idxs: list[int] = []
        for idx in idxs_o:
            e_o = stage1_edges[idx]
            props_o = e_o.get("props") or {}
            dname_o = norm_vi_key(_primary_entity_name(str(e_o.get("dst_key") or ""), names_map))
            q_o = str(props_o.get("quote") or "")
            uid_o = str(props_o.get("unit_id") or "")
            if dname_o in {"việt nam", "vn"}:
                if uid_o.endswith(":0000") or not q_o.strip():
                    vn_infobox_idxs.append(idx)
            elif dname_o and (
                dname_o not in _VN_PLACE_NAMES
                or re.search(r"(?i)\b(?:nhập\s+nội\s+từ|nguồn\s+gốc\s+từ|xuất\s+xứ\s+từ)\b", q_o)
            ):
                has_foreign = True
        if has_foreign and vn_infobox_idxs:
            for idx in vn_infobox_idxs:
                eo_mod = dict(stage1_edges[idx])
                eo_mod["rel_type"] = "THICH_NGHI_TAI"
                p_mod = dict(eo_mod.get("props") or {})
                p_mod.setdefault("qualifier_text", "thich_nghi_va_pho_bien_tai_vn")
                eo_mod["props"] = p_mod
                stage1_edges[idx] = eo_mod
                triage.extend([{
                    "tier": "tier1_auto",
                    "code": "ORIGIN_VN_INFOBOX_TO_THICH_NGHI",
                    "src_key": sk_o,
                    "dst_key": eo_mod["dst_key"],
                }])

    # Luật D: Giải quyết xung đột KHANG/CHONG_CHIU vs BI_HAI_BOI và THICH_HOP_VOI vs NHAY_CAM_VOI
    pair_indices: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for idx, e in enumerate(stage1_edges):
        sl = str(e.get("src_label") or "")
        dl = str(e.get("dst_label") or "")
        if sl in _NON_REL_LABELS or dl in _NON_REL_LABELS:
            continue
        pair_indices[(sl, str(e.get("src_key") or ""), dl, str(e.get("dst_key") or ""))].append(idx)

    drop_indices: set[int] = set()
    for (sl, sk, dl, dk), idxs in pair_indices.items():
        if len(idxs) < 2:
            continue
        rel_set = {str(stage1_edges[i].get("rel_type") or "") for i in idxs}

        # D1: KHANG / CHONG_CHIU vs BI_HAI_BOI
        if ("KHANG" in rel_set or "CHONG_CHIU" in rel_set) and "BI_HAI_BOI" in rel_set:
            k_idxs = [i for i in idxs if stage1_edges[i].get("rel_type") in {"KHANG", "CHONG_CHIU"}]
            b_idxs = [i for i in idxs if stage1_edges[i].get("rel_type") == "BI_HAI_BOI"]
            q_k = " ".join(str((stage1_edges[i].get("props") or {}).get("quote") or "") for i in k_idxs)
            q_b = " ".join(str((stage1_edges[i].get("props") or {}).get("quote") or "") for i in b_idxs)
            is_moderate = bool(_MODERATE_RES_RE.search(q_k)) or (
                bool(_SUSCEPTIBLE_RE.search(q_b)) and not bool(_REF_COMPARISON_RE.search(q_b))
            )
            if is_moderate:
                for ki in k_idxs:
                    edge_k = dict(stage1_edges[ki])
                    props_k = dict(edge_k.get("props") or {})
                    edge_k["rel_type"] = "CHONG_CHIU"
                    props_k.setdefault("qualifier_text", "chong_chiu_trung_binh_hoac_nhiem_nhe")
                    edge_k["props"] = props_k
                    stage1_edges[ki] = edge_k
            for bi in b_idxs:
                drop_indices.add(bi)
            triage.extend([{
                "tier": "tier1_auto",
                "code": "KHANG_BI_HAI_CONFLICT_RESOLVED",
                "src_key": sk,
                "dst_key": dk,
                "resolved_to": "CHONG_CHIU" if is_moderate else "KHANG",
            }])

        # D2: THICH_HOP_VOI vs NHAY_CAM_VOI
        if "THICH_HOP_VOI" in rel_set and "NHAY_CAM_VOI" in rel_set:
            t_idxs = [i for i in idxs if stage1_edges[i].get("rel_type") == "THICH_HOP_VOI"]
            for ti in t_idxs:
                edge_t = dict(stage1_edges[ti])
                props_t = dict(edge_t.get("props") or {})
                q_t = str(props_t.get("quote") or "")
                q_t_low = q_t.lower()
                has_pos_or_need = bool(_ADVERSE_POS_RE.search(q_t)) or ("cần" in q_t_low)
                if not has_pos_or_need:
                    drop_indices.add(ti)
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "THICH_HOP_NHAY_CAM_DROPPED",
                        "src_key": sk,
                        "dst_key": dk,
                    }])
                elif _ENV_TOLERANCE_RE.search(q_t):
                    edge_t["rel_type"] = "CHIU_DUOC"
                    props_t.setdefault("qualifier_text", "chiu_duoc_co_nguong")
                    edge_t["props"] = props_t
                    stage1_edges[ti] = edge_t
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "THICH_HOP_NHAY_CAM_TO_CHIU_DUOC",
                        "src_key": sk,
                        "dst_key": dk,
                    }])
                else:
                    props_t.setdefault("qualifier_text", "theo_giai_doan_sinh_truong")
                    edge_t["props"] = props_t
                    stage1_edges[ti] = edge_t
                    triage.extend([{
                        "tier": "tier1_auto",
                        "code": "THICH_HOP_NHAY_CAM_QUALIFIED",
                        "src_key": sk,
                        "dst_key": dk,
                    }])

    if drop_indices:
        edges[:] = [e for idx, e in enumerate(stage1_edges) if idx not in drop_indices]
    else:
        edges[:] = stage1_edges


_V56_NEGATED_TAXON_RE = re.compile(r"không\s+có\s+quan\s+hệ\s+họ\s+hàng|không\s+thuộc\s+họ", re.IGNORECASE)
_V56_BIOCONTROL_SUPPRESS_RE = re.compile(r"\b(?:ức\s+chế|tiêu\s+diệt\s+nấm|xông\s+hơi\s+sinh\s+học|kháng\s+nấm)\b", re.IGNORECASE)
_V56_IRRI_HIGH_SCORE_RE = re.compile(
    r"(?:\bnhiễm\b[^.;]{0,25}\bcấp\s*[56789]\b|\bcấp\s*(?:5\s*[-–]\s*[789]|[6789])\b|\b(?:bạc\s+lá|rầy\s+nâu|đạo\s+ôn)\s+[56789]\s*[-–]\s*[789]\b)",
    re.IGNORECASE,
)
_V56_NEGATED_SUITABILITY_RE = re.compile(
    r"\b(?:không\s+áp\s+dụng\s+(?:trong|cho|ở|với)|không\s+thích\s+hợp|không\s+trồng\s+(?:trên|ở))\b",
    re.IGNORECASE,
)
_V56_NEGATED_NUTRIENT_RE = re.compile(r"\b(?:không\s+chứa(?:\s+nhiều)?|hàm\s+lượng\s+bằng\s*0)\b", re.IGNORECASE)
_V56_STRESS_ENV_RE = re.compile(
    r"(?:chịu\s+(?:hạn|mặn|phèn|lạnh|nóng|úng|rét)|nhiễm\s+mặn|khô\s+hạn|đất\s+phèn|đất\s+mặn|đất\s+bạc\s+màu|ngập\s+úng|sương\s+giá|bất\s+lợi)",
    re.IGNORECASE,
)
_V56_BASELINE_CLAUSE_RE = re.compile(
    r"(?:so\s+với(?:\s+(?:giống|các\s+giống|loài|cây))?(?:\s+đối\s+chứng)?|đối\s+chứng(?:\s+với)?|(?:cao|thấp|nhiều|ít|lớn|nhỏ|nhanh|chậm|sớm|muộn|tốt|kém|nghèo|giàu)\s+hơn(?:\s+(?:giống|loài|cây)(?:\s+đối\s+chứng)?)?)\s+([^,.;()\n]{2,55})",
    re.IGNORECASE,
)
_V56_BASELINE_TAIL_RE = re.compile(
    r"\s+(?:khoảng|từ|gấp|lần|\d+(?:[.,]\d+)?\s*(?:%|ngày|tháng|tấn|tạ|kg|cm)|tới|đến)\b.*$",
    re.IGNORECASE,
)


def is_negated_relation_quote(rel_type: str, quote: str) -> bool:
    """Phát hiện cạnh bị đảo cực do phủ định hoặc ức chế sinh học trong câu trích dẫn."""
    rt = (rel_type or "").strip().upper()
    q = (quote or "").strip()
    if not q:
        return False
    if rt == "THUOC_PHAN_LOAI" and _V56_NEGATED_TAXON_RE.search(q):
        return True
    if rt == "BI_HAI_BOI" and _V56_BIOCONTROL_SUPPRESS_RE.search(q):
        return True
    if rt in {"KHANG", "CHONG_CHIU"} and _V56_IRRI_HIGH_SCORE_RE.search(q):
        return True
    if rt == "THICH_HOP_VOI" and _V56_NEGATED_SUITABILITY_RE.search(q):
        return True
    return bool(rt == "CHUA_HOAT_CHAT" and _V56_NEGATED_NUTRIENT_RE.search(q))


def reclassify_v56_semantic_edge(
    rel_type: str,
    *,
    src_label: str,
    dst_label: str,
    dst_name: str,
    quote: str,
) -> str:
    """Chỉnh vị từ ngữ nghĩa v5.6: NHIEM -> BI_HAI_BOI, stress THICH_HOP_VOI -> CHIU_DUOC, crop CUNG_CAP_DUONG_CHAT -> CHUA_HOAT_CHAT."""
    rt = (rel_type or "").strip().upper()
    if rt == "NHIEM" and dst_label == "SauBenh":
        return "BI_HAI_BOI"
    if rt == "CUNG_CAP_DUONG_CHAT" and src_label in {"CayTrong", "GiongCay", "PhanNhomGiong"} and dst_label == "HoatChatDuongChat":
        return "CHUA_HOAT_CHAT"
    if (
        rt == "THICH_HOP_VOI"
        and dst_label == "DieuKienMoiTruong"
        and src_label in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"}
        and _V56_STRESS_ENV_RE.search(f"{dst_name} {quote}")
        and not re.search(r"\bnhạy\s+cảm\b", quote, re.IGNORECASE)
    ):
        return "CHIU_DUOC"
    return rt


def extract_baseline_subject_name(quote: str, raw_value: str = "") -> str:
    """Trích tên đối tượng đối chứng từ quote/raw_value của quan sát so sánh relative_*."""
    for txt in (quote or "", raw_value or ""):
        m = _V56_BASELINE_CLAUSE_RE.search(txt)
        if not m:
            continue
        cand = re.sub(r"\s+", " ", m.group(1)).strip(" .,:;\"'")
        cand = _V56_BASELINE_TAIL_RE.sub("", cand).strip(" .,:;\"'")
        cand_low = cand.lower()
        if not cand or len(cand) < 2:
            continue
        if cand_low in {"các giống khác", "trung bình", "bình thường", "trước đây"}:
            return cand
        return cand
    return ""


def apply_curation_v56(
    *,
    bundle: Any,
    edc: Any,
    taxa_map: dict[str, dict[str, Any]],
    crops_map: dict[str, dict[str, Any]],
    varieties_map: dict[str, dict[str, Any]],
    variety_subgroups_map: dict[str, dict[str, Any]] | None = None,
    crop_aliases_map: dict[str, set[str]],
    variety_aliases_map: dict[str, set[str]],
    page_primary_subject: dict[int, tuple[str, str, str]] | None = None,
    curation: dict[str, Any] | None,
    triage: Any,
) -> None:
    """Áp dụng lớp dọn dẹp v5.6: kingdom cho taxon, gộp/loại nút rác, chặn cực tính đảo & sửa vị từ sai."""
    cur = curation or {}
    non_plant_keys = set(cur.get("non_plant_taxon_keys") or [])
    for tk, tnode in taxa_map.items():
        if tk == "taxon:plantae":
            tnode["kingdom"] = "Plantae"
        elif tk in non_plant_keys:
            if "bacteria" in tk or "rhizob" in tk:
                tnode.setdefault("kingdom", "Bacteria")
            elif any(w in tk for w in ("fungi", "colletotrichum", "fusarium", "magnaporthe", "erysiphe", "sphaerotheca", "rhizopus", "phomopsis", "ustilaginoidea", "hypocreales", "diaporthales", "mucorales", "erysiphales", "glomerellales", "magnaporthales", "nectriaceae", "clavicipitaceae", "diaporthaceae", "mucoraceae", "erysiphaceae", "glomerellaceae", "magnaporthaceae")):
                tnode.setdefault("kingdom", "Fungi")
            else:
                tnode.setdefault("kingdom", "Animalia")
        else:
            tnode.setdefault("kingdom", "Plantae")

    # 1) Áp dụng entity_merges & chuyển chủ thể hợp lệ trước khi lọc drop_entity_keys (tránh làm mồ côi fact)
    entity_merges = dict(cur.get("entity_merges") or {})
    drop_keys = set(cur.get("drop_entity_keys") or [])
    sg_map = variety_subgroups_map if variety_subgroups_map is not None else {}
    pps = page_primary_subject or {}

    rehome_map: dict[str, tuple[str, str, str]] = {
        "variety:cai_dau:cai_dau_he": ("CayTrong", "crop_key", "crop:cai_dau:brassica_napus"),
        "variety:khoai_tay:47": ("CayTrong", "crop_key", "crop:khoai_tay:solanum_tuberosum"),
        "variety:khoai_tay:106": ("CayTrong", "crop_key", "crop:khoai_tay:solanum_tuberosum"),
        "subgroup:dau_nanh_rau:rau_an_qua_ngan_ngay": ("NhomCay", "key", "group:cay_rau"),
    }
    valid_rehome_targets = set(crops_map) | set(varieties_map) | set(edc.concepts) | {"group:cay_rau"}
    for bad_k, (tgt_lbl, tgt_kf, tgt_k) in rehome_map.items():
        if tgt_k not in valid_rehome_targets:
            continue
        if bad_k in varieties_map:
            varieties_map.pop(bad_k, None)
            variety_aliases_map.pop(bad_k, None)
        if bad_k in sg_map:
            sg_map.pop(bad_k, None)
        for e in bundle.edges:
            if e["src_key"] == bad_k:
                e["src_label"], e["src_key_field"], e["src_key"] = tgt_lbl, tgt_kf, tgt_k
            if e["dst_key"] == bad_k:
                if e["rel_type"] == "BAO_GOM" and e["src_key"] == tgt_k:
                    e["rel_type"] = "_DROP_SELF_LOOP"
                else:
                    e["dst_label"], e["dst_key_field"], e["dst_key"] = tgt_lbl, tgt_kf, tgt_k

    for src_k, dst_k in entity_merges.items():
        if src_k in edc.concepts and dst_k in edc.concepts and src_k != dst_k:
            src_c = edc.concepts.pop(src_k)
            dst_c = edc.concepts[dst_k]
            dst_c.aliases.update(src_c.aliases)
            dst_c.aliases.add(src_c.ten)
            for e in bundle.edges:
                if e["src_key"] == src_k:
                    e["src_key"] = dst_k
                if e["dst_key"] == src_k:
                    e["dst_key"] = dst_k
        elif src_k in varieties_map and dst_k in varieties_map and src_k != dst_k:
            src_v = varieties_map.pop(src_k)
            variety_aliases_map.setdefault(dst_k, set()).update(variety_aliases_map.pop(src_k, set()))
            variety_aliases_map[dst_k].add(src_v.get("ten", ""))
            for e in bundle.edges:
                if e["src_key"] == src_k:
                    e["src_key"] = dst_k
                if e["dst_key"] == src_k:
                    e["dst_key"] = dst_k

    for dk in drop_keys:
        edc.concepts.pop(dk, None)
        varieties_map.pop(dk, None)
        sg_map.pop(dk, None)

    drop_rel_tuples = set(cur.get("drop_relationship_tuples") or set())
    name_by_key: dict[str, str] = {}
    for c in edc.concepts.values():
        name_by_key[c.concept_key] = c.ten
    for k, v in crops_map.items():
        name_by_key[k] = v.get("ten", "")
    for k, v in varieties_map.items():
        name_by_key[k] = v.get("ten", "")

    cleaned_edges: list[dict[str, Any]] = []
    for e in bundle.edges:
        rt = str(e.get("rel_type") or "")
        if rt == "_DROP_SELF_LOOP":
            continue
        sk = str(e.get("src_key") or "")
        dk = str(e.get("dst_key") or "")
        if rt in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"} and sk in drop_keys:
            m_pid = re.match(r"^(?:obs|pest|step):blk:(\d+):", dk)
            p_subj = pps.get(int(m_pid.group(1))) if m_pid else None
            if p_subj and p_subj[2] not in drop_keys:
                e = dict(e)
                e["src_label"], e["src_key_field"], e["src_key"] = p_subj
                sk = p_subj[2]
        if sk in drop_keys or dk in drop_keys or sk == dk:
            continue
        if (rt, sk, dk) in drop_rel_tuples:
            triage.extend([{"tier": "tier1_auto", "code": "V56_CURATED_REL_DROPPED", "rel_type": rt, "src_key": sk, "dst_key": dk}])
            continue
        ep = dict(e.get("props") or {})
        q = str(ep.get("quote") or "")
        if e.get("src_label") not in _NON_REL_LABELS and e.get("dst_label") not in _NON_REL_LABELS:
            if is_negated_relation_quote(rt, q):
                triage.extend([{"tier": "tier1_auto", "code": "V56_NEGATED_REL_DROPPED", "rel_type": rt, "src_key": sk, "dst_key": dk}])
                continue
            new_rt = reclassify_v56_semantic_edge(
                rt,
                src_label=str(e.get("src_label") or ""),
                dst_label=str(e.get("dst_label") or ""),
                dst_name=name_by_key.get(dk, dk),
                quote=q,
            )
            if new_rt != rt:
                e = dict(e)
                e["rel_type"] = new_rt
                triage.extend([{"tier": "tier1_auto", "code": "V56_REL_RECLASSIFIED", "from": rt, "to": new_rt, "src_key": sk, "dst_key": dk}])
        cleaned_edges.append(e)
    bundle.edges[:] = cleaned_edges
    # Loại bỏ các concept mất toàn bộ cạnh sau khi dọn dẹp để bảo đảm 0 nút cô lập
    active_edge_keys = {str(e["src_key"]) for e in bundle.edges} | {str(e["dst_key"]) for e in bundle.edges}
    for ck in list(edc.concepts.keys()):
        if ck not in active_edge_keys:
            del edc.concepts[ck]


def apply_curation_v57(
    *,
    bundle: Any,
    edc: Any,
    taxa_map: dict[str, dict[str, Any]],
    crops_map: dict[str, dict[str, Any]],
    varieties_map: dict[str, dict[str, Any]],
    variety_subgroups_map: dict[str, dict[str, Any]] | None = None,
    crop_aliases_map: dict[str, set[str]],
    variety_aliases_map: dict[str, set[str]],
    page_primary_subject: dict[int, tuple[str, str, str]] | None = None,
    curation: dict[str, Any] | None,
    triage: Any,
) -> None:
    """Áp dụng lớp vá kiểm toán v5.7: đổi tên OCR `0oC`, đảo tên loài, tách Robusta, sửa `NHIEM` sót & gắn `relation_scope`."""
    cur = curation or {}
    sg_map = variety_subgroups_map if variety_subgroups_map is not None else {}

    # 1) Áp dụng entity_renames (OCR °C, Phytophthora infestans, Robusta kèm ngữ cảnh loài)
    for ek, spec in (cur.get("entity_renames") or {}).items():
        if not isinstance(spec, dict):
            continue
        new_ten = str(spec.get("ten") or "").strip()
        add_aliases = [str(a).strip() for a in (spec.get("add_aliases") or []) if str(a).strip()]
        extra_props = dict(spec.get("properties") or {})
        if ek in edc.concepts:
            c = edc.concepts[ek]
            old_ten = c.ten
            if new_ten and new_ten != old_ten:
                c.aliases.add(old_ten)
                c.ten = new_ten
            for al in add_aliases:
                c.aliases.add(al)
            if extra_props:
                if isinstance(getattr(c, "properties", None), dict):
                    c.properties.update(extra_props)
                else:
                    c.properties = extra_props  # type: ignore[attr-defined]
            triage.extend([{"tier": "tier1_auto", "code": "V57_ENTITY_RENAMED", "key": ek, "from": old_ten, "to": new_ten}])
        elif ek in sg_map:
            sg = sg_map[ek]
            old_ten = str(sg.get("ten") or "")
            if new_ten and new_ten != old_ten:
                sg["ten"] = new_ten
                sg.setdefault("display_name", new_ten)
            al_list = list(sg.get("cach_goi") or [])
            for al in [old_ten, *add_aliases]:
                if al and al not in al_list:
                    al_list.append(al)
            sg["cach_goi"] = al_list
            triage.extend([{"tier": "tier1_auto", "code": "V57_SUBGROUP_DISAMBIGUATED", "key": ek, "to": new_ten}])

    # 2) Áp dụng edge_remaps (chuyển cạnh NHIEM sót -> BI_HAI_BOI trỏ đúng `Bệnh khảm vàng`)
    for rm in cur.get("edge_remaps") or []:
        if not isinstance(rm, dict):
            continue
        old_rt = str(rm.get("old_rel_type") or "")
        sk = str(rm.get("src_key") or "")
        old_dk = str(rm.get("old_dst_key") or "")
        new_rt = str(rm.get("new_rel_type") or old_rt)
        new_dk = str(rm.get("new_dst_key") or old_dk)
        qual = str(rm.get("qualifier_text") or "")
        for idx, e in enumerate(bundle.edges):
            if (
                e.get("rel_type") == old_rt
                and e.get("src_key") == sk
                and e.get("dst_key") == old_dk
                and (new_dk in edc.concepts or new_dk in crops_map or new_dk in varieties_map)
            ):
                updated = dict(e)
                updated["rel_type"] = new_rt
                updated["dst_key"] = new_dk
                if qual:
                    props = dict(updated.get("props") or {})
                    props["qualifier_text"] = qual
                    updated["props"] = props
                bundle.edges[idx] = updated
                triage.extend([{"tier": "tier1_auto", "code": "V57_EDGE_REMAPPED", "from": f"{old_rt}:{old_dk}", "to": f"{new_rt}:{new_dk}", "src_key": sk}])

    # 3) Đánh dấu `relation_scope` tường minh cho DOI_CHUNG_VOI (variety vs observation theo chuẩn MIAPPE)
    for e in bundle.edges:
        if e.get("rel_type") == "DOI_CHUNG_VOI":
            props = dict(e.get("props") or {})
            src_lbl = str(e.get("src_label") or "")
            props["relation_scope"] = "observation" if src_lbl == "QuanSatTinhTrang" else "variety"
            e["props"] = props

    # 4) Đảm bảo mọi cạnh `Bộ môn Nghiên cứu Đậu đỗ` còn nút cha `Trung tâm Nghiên cứu và Phát triển Đậu đỗ`
    dept_k = "tacgiadonvi:bo_mon_nghien_cuu_dau_do"
    center_k = "tacgiadonvi:trung_tam_nghien_cuu_va_phat_trien_dau_do"
    if dept_k in edc.concepts and center_k in edc.concepts:
        has_link = any(
            e.get("rel_type") == "TRUC_THUOC" and e.get("src_key") == dept_k and e.get("dst_key") == center_k
            for e in bundle.edges
        )
        if not has_link:
            bundle.edges.append({
                "rel_type": "TRUC_THUOC",
                "src_label": "TacGiaDonVi",
                "src_key_field": "concept_key",
                "src_key": dept_k,
                "dst_label": "TacGiaDonVi",
                "dst_key_field": "concept_key",
                "dst_key": center_k,
                "props": {"provenance_kind": "org_hierarchy", "source": "w3c_org_ontology_v57"},
            })

    # 5) Loại bỏ nút tuổi cây bị gán nhầm nhãn DieuKienMoiTruong (`cây trên 15 năm tuổi`, Item 5 FINAL_REPORT)
    age_key = "dieukienmoitruong:cay_tren_15_nam_tuoi"
    if age_key in edc.concepts:
        has_age_edge = any(e.get("src_key") == age_key or e.get("dst_key") == age_key for e in bundle.edges)
        if not has_age_edge:
            del edc.concepts[age_key]
            triage.extend([{"tier": "tier1_auto", "code": "V57_PLANT_AGE_DKMT_DROPPED", "key": age_key}])
        else:
            c_age = edc.concepts.pop(age_key)
            new_age_key = "giaidoansinhtruong:cay_tren_15_nam_tuoi"
            c_age.concept_key = new_age_key
            c_age.sub_label = "GiaiDoanSinhTruong"
            edc.concepts[new_age_key] = c_age
            for idx_e, e in enumerate(bundle.edges):
                if e.get("src_key") == age_key or e.get("dst_key") == age_key:
                    upd = dict(e)
                    if upd.get("src_key") == age_key:
                        upd["src_key"] = new_age_key
                        upd["src_label"] = "GiaiDoanSinhTruong"
                    if upd.get("dst_key") == age_key:
                        upd["dst_key"] = new_age_key
                        upd["dst_label"] = "GiaiDoanSinhTruong"
                    bundle.edges[idx_e] = upd
            triage.extend([{"tier": "tier1_auto", "code": "V57_PLANT_AGE_RELABELED", "from": age_key, "to": new_age_key}])

    # 6) Gắn nhãn phụ `condition_kind` cho các cụm động từ canh tác trong DieuKienMoiTruong (giữ nguyên schema 17 nhãn)
    _practice_verb_prefixes = (
        "trong ", "bon ", "tuoi ", "gieo ", "phun ", "tia ", "cat ", "lam ",
        "vuon trong ", "xu ly ", "thu hoach ", "ngam ", "u ", "cay ", "su dung ",
        "dat trong ", "nuoi ", "be ", "che ", "phu ", "khoanh ", "tiep xuc ",
    )
    import unicodedata as _ud

    for c_obj in edc.concepts.values():
        if getattr(c_obj, "sub_label", "") != "DieuKienMoiTruong":
            continue
        t_raw = (getattr(c_obj, "ten", "") or "").replace("đ", "d").replace("Đ", "D")
        t_asc = "".join(ch for ch in _ud.normalize("NFD", t_raw) if _ud.category(ch) != "Mn").lower().strip()
        if any(t_asc.startswith(p) for p in _practice_verb_prefixes):
            extra_p = getattr(c_obj, "extra_props", None)
            if isinstance(extra_p, dict):
                extra_p["condition_kind"] = "agronomic_practice_condition"

    # Dọn dẹp concept mồ côi nếu có sau khi drop cạnh (giữ các concept được fact N-ary trỏ tới)
    active_edge_keys = {str(e["src_key"]) for e in bundle.edges} | {str(e["dst_key"]) for e in bundle.edges}
    for ck in list(edc.concepts.keys()):
        if ck not in active_edge_keys and ck == age_key:
            del edc.concepts[ck]


_V57_ADVERSE_ENV_CUES = (
    "nén dẽ", "thiếu hữu cơ", "thiếu ka-li", "thiếu kali", "mưa liên tục",
    "nắng mạnh", "nắng gắt", "trồng dày", "úng", "hạn hán", "nhiễm mặn", "phèn",
)


def _infer_lqd_subtype(src_lbl: str, dst_lbl: str, quote: str) -> str:
    ql = (quote or "").lower()
    if dst_lbl == "HoatChatDuongChat":
        if any(k in ql for k in ("thiếu", "suy giảm", "thiếu hụt")):
            return "thieu_hut_dinh_duong"
        if any(k in ql for k in ("acrylamide", "độc", "gây hại")):
            return "tac_dong_che_bien_hoac_doc_tinh"
        return "nhu_cau_dinh_duong"
    if dst_lbl == "TacGiaDonVi":
        if any(k in ql for k in ("phân phối", "độc quyền")):
            return "phan_phoi_boi"
        if any(k in ql for k in ("chứng nhận", "chỉ dẫn địa lý", "công nhận")):
            return "chung_nhan_hoac_cong_nhan_boi"
        if any(k in ql for k in ("tài trợ", "quỹ", "dự án")):
            return "tai_tro_boi"
        return "to_chuc_lien_quan"
    if dst_lbl == "SanPhamVatTu":
        return "vat_tu_lien_quan"
    return "lien_quan_mien"


def _find_best_page_unit_for_dst(
    dst_name: str,
    src_pid: int | None,
    units_by_pid: dict[int, list[dict[str, Any]]] | None,
) -> dict[str, Any] | None:
    if not units_by_pid or not isinstance(src_pid, int):
        return None
    dn = norm_vi_key(dst_name)
    if len(dn) < 2:
        return None
    for u in sorted(units_by_pid.get(src_pid, []), key=lambda x: int(x.get("order_index", 0))):
        txt = str(u.get("clean_text") or "")
        if txt.startswith("TenCayTrong:") and len(txt) < 80:
            continue
        if dn in norm_vi_key(txt):
            return u
    return None


def apply_v57_post_semantic_edges(
    edges: list[dict[str, Any]],
    curation: dict[str, Any] | None,
    edc: Any,
    crops_map: dict[str, dict[str, Any]],
    varieties_map: dict[str, dict[str, Any]],
    triage: Any,
    *,
    units_by_pid: dict[int, list[dict[str, Any]]] | None = None,
    entity_names_by_key: dict[str, str] | None = None,
) -> None:
    """Chạy sau `repair_semantic_relationships`: khóa cứng drop/remap v5.7, phân rã `LIEN_QUAN_DEN` & sửa quote `TenCayTrong:`."""
    cur = curation or {}
    drop_tuples = set(cur.get("drop_relationship_tuples") or set())
    remaps = list(cur.get("edge_remaps") or [])
    valid_targets = set(edc.concepts) | set(crops_map) | set(varieties_map)
    names_lookup = entity_names_by_key or {}

    kept: list[dict[str, Any]] = []
    for e in edges:
        rt = str(e.get("rel_type") or "")
        sl = str(e.get("src_label") or "")
        dl = str(e.get("dst_label") or "")
        sk = str(e.get("src_key") or "")
        dk = str(e.get("dst_key") or "")
        if (rt, sk, dk) in drop_tuples:
            triage.extend([{"tier": "tier1_auto", "code": "V57_POST_SEMANTIC_DROP", "rel_type": rt, "src_key": sk, "dst_key": dk}])
            continue
        remapped_cur = False
        for rm in remaps:
            if (
                isinstance(rm, dict)
                and rt == str(rm.get("old_rel_type") or "")
                and sk == str(rm.get("src_key") or "")
                and dk == str(rm.get("old_dst_key") or "")
                and str(rm.get("new_dst_key") or dk) in valid_targets
            ):
                e = dict(e)
                e["rel_type"] = str(rm.get("new_rel_type") or rt)
                e["dst_key"] = str(rm.get("new_dst_key") or dk)
                qual = str(rm.get("qualifier_text") or "")
                if qual:
                    props = dict(e.get("props") or {})
                    props["qualifier_text"] = qual
                    e["props"] = props
                triage.extend([{"tier": "tier1_auto", "code": "V57_POST_SEMANTIC_REMAP", "src_key": sk, "dst_key": e["dst_key"]}])
                remapped_cur = True
                break

        rt = str(e.get("rel_type") or "")
        props = dict(e.get("props") or {})
        raw_dst_name = names_lookup.get(dk)
        if isinstance(raw_dst_name, (list, tuple, set)):
            dst_name = str(next((x for x in raw_dst_name if str(x).strip()), ""))
        else:
            dst_name = str(raw_dst_name or (edc.concepts[dk].ten if dk in edc.concepts else dk))

        # Sửa trích dẫn fallback `TenCayTrong:` bằng đoạn văn thật chứa thực thể đích (nếu có trên cùng trang nguồn)
        quote_str = str(props.get("quote") or "")
        if quote_str.startswith("TenCayTrong:") and units_by_pid is not None:
            hint_pid = props.get("source_page_id")
            if isinstance(hint_pid, int):
                u_best = _find_best_page_unit_for_dst(dst_name, hint_pid, units_by_pid)
                if u_best is not None:
                    e = dict(e)
                    props["unit_id"] = str(u_best.get("unit_id") or props.get("unit_id") or "")
                    props["quote"] = str(u_best.get("clean_text") or "")[:240].strip()
                    props["quote_repaired_v57"] = True
                    e["props"] = props

        # Phân rã các cạnh `LIEN_QUAN_DEN` đa nghĩa sang vị từ đặc thù đúng schema (Item 7 FINAL_REPORT)
        if not remapped_cur and rt == "LIEN_QUAN_DEN":
            upgraded = False
            if sl in {"CayTrong", "GiongCay"} and dl == "SauBenh" and is_domain_rel_allowed("BI_HAI_BOI", sl, dl):
                e = dict(e)
                e["rel_type"] = "BI_HAI_BOI"
                upgraded = True
            elif sl in {"CayTrong", "GiongCay"} and dl == "TrieuChung" and is_domain_rel_allowed("CO_TRIEU_CHUNG", sl, dl):
                e = dict(e)
                e["rel_type"] = "CO_TRIEU_CHUNG"
                upgraded = True
            elif sl in {"CayTrong", "GiongCay"} and dl == "CongDungSanPham" and is_domain_rel_allowed("DUNG_DE", sl, dl):
                e = dict(e)
                e["rel_type"] = "DUNG_DE"
                upgraded = True
            elif sl == "CayTrong" and dl == "DiaDanh" and is_domain_rel_allowed("THICH_NGHI_TAI", sl, dl):
                e = dict(e)
                e["rel_type"] = "THICH_NGHI_TAI"
                upgraded = True
            elif sl in {"CayTrong", "GiongCay"} and dl == "DieuKienMoiTruong":
                dn_low = dst_name.lower()
                if any(cue in dn_low for cue in _V57_ADVERSE_ENV_CUES) and is_domain_rel_allowed("NHAY_CAM_VOI", sl, dl):
                    e = dict(e)
                    e["rel_type"] = "NHAY_CAM_VOI"
                    upgraded = True
            elif sl == "CayTrong" and dl == "NhomCay" and is_domain_rel_allowed("BAO_GOM", dl, sl):
                e = {
                    **e,
                    "rel_type": "BAO_GOM",
                    "src_label": dl,
                    "src_key_field": e.get("dst_key_field", "group_key"),
                    "src_key": dk,
                    "dst_label": sl,
                    "dst_key_field": e.get("src_key_field", "crop_key"),
                    "dst_key": sk,
                }
                upgraded = True
            elif sl == "GiongCay" and dl == "PhanNhomGiong" and is_domain_rel_allowed("BAO_GOM", dl, sl):
                e = {
                    **e,
                    "rel_type": "BAO_GOM",
                    "src_label": dl,
                    "src_key_field": e.get("dst_key_field", "subgroup_key"),
                    "src_key": dk,
                    "dst_label": sl,
                    "dst_key_field": e.get("src_key_field", "variety_key"),
                    "dst_key": sk,
                }
                upgraded = True

            if upgraded:
                triage.extend([{"tier": "tier1_auto", "code": "V57_LQD_UPGRADED", "to_rel": e["rel_type"], "src_key": e["src_key"], "dst_key": e["dst_key"]}])
            else:
                e = dict(e)
                props["relation_subtype"] = _infer_lqd_subtype(sl, dl, str(props.get("quote") or ""))
                e["props"] = props

        if e.get("rel_type") == "DOI_CHUNG_VOI":
            e = dict(e)
            props = dict(e.get("props") or {})
            props["relation_scope"] = "observation" if str(e.get("src_label") or "") == "QuanSatTinhTrang" else "variety"
            e["props"] = props
        kept.append(e)
    edges[:] = kept
