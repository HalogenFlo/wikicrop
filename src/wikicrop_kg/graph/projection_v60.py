"""WikiCrop-KG v6.0 — Banned BVTV annotation and N-ary -> binary edge projection."""

from __future__ import annotations

import copy
import re
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.verify.pesticide_safety_gate import assess_pesticide_regulatory_status


def _infer_label_from_key(key: str, default: str = "CayTrong") -> str:
    prefix = (key or "").split(":", 1)[0].lower()
    mapping = {
        "crop": "CayTrong",
        "variety": "GiongCay",
        "group": "NhomCay",
        "subgroup": "PhanNhomGiong",
        "taxon": "PhanLoaiSinhHoc",
        "pest": "SauBenh",
        "saubenh": "SauBenh",
        "prod": "SanPhamVatTu",
        "sanphamvattu": "SanPhamVatTu",
        "act": "HoatChatDuongChat",
        "hoatchatduongchat": "HoatChatDuongChat",
        "stage": "GiaiDoanSinhTruong",
        "giaidoan": "GiaiDoanSinhTruong",
        "env": "DieuKienMoiTruong",
        "part": "BoPhanCay",
        "symptom": "TrieuChung",
        "trait": "TinhTrang",
        "loc": "DiaDanh",
        "use": "CongDungSanPham",
        "author": "TacGiaDonVi",
    }
    return mapping.get(prefix, default)


def _extract_provenance(fact: dict[str, Any]) -> dict[str, Any] | None:
    evidence = fact.get("evidence") or []
    for ev in evidence:
        if not isinstance(ev, dict):
            continue
        quote = str(ev.get("quote") or "").strip()
        if not quote:
            continue
        char_start = ev.get("char_start")
        char_end = ev.get("char_end")
        if char_start is None or char_end is None or int(char_end) <= int(char_start):
            char_start = 0
            char_end = len(quote)
        return {
            "unit_id": str(ev.get("unit_id") or fact.get("unit_id") or ""),
            "quote": quote,
            "char_start": int(char_start),
            "char_end": int(char_end),
        }
    quote = str(fact.get("quote") or "").strip()
    if quote:
        char_start = fact.get("char_start")
        char_end = fact.get("char_end")
        if char_start is None or char_end is None or int(char_end) <= int(char_start):
            char_start = 0
            char_end = len(quote)
        return {
            "unit_id": str(fact.get("unit_id") or ""),
            "quote": quote,
            "char_start": int(char_start),
            "char_end": int(char_end),
        }
    return None


def annotate_banned_bvtv_v60(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tag banned/withdrawn VN BVTV materials using `assess_pesticide_regulatory_status` (exempting QuanSatTinhTrang traits)."""
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        status = assess_pesticide_regulatory_status(fact)
        fact["regulatory_status"] = status.get("regulatory_status") or "standard"
        fact["banned_materials"] = list(status.get("banned_materials") or [])
    return facts


def _make_edge(
    *,
    rel_type: str,
    src_key: str,
    dst_key: str,
    src_label: str,
    dst_label: str,
    prov: dict[str, Any],
    fact_id: str,
    provenance: str,
) -> dict[str, Any]:
    return {
        "rel_type": rel_type,
        "src_key": src_key,
        "dst_key": dst_key,
        "src_label": src_label,
        "dst_label": dst_label,
        "quote": prov["quote"],
        "char_start": prov["char_start"],
        "char_end": prov["char_end"],
        "unit_id": prov["unit_id"],
        "fact_id": fact_id,
        "provenance": provenance,
        "props": {
            "provenance": provenance,
            "fact_id": fact_id,
            "unit_id": prov["unit_id"],
            "quote": prov["quote"],
            "char_start": prov["char_start"],
            "char_end": prov["char_end"],
        },
    }


def materialize_binary_edges_v60(
    facts: list[dict[str, Any]],
    existing_edges: list[dict[str, Any]],
    *,
    entities: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Project binary edges with provenance from N-ary facts, deduplicating against existing_edges."""
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    # Build SauBenh surface lookup & canonical label map for safe re-anchoring / label sync
    label_by_key: dict[str, str] = {}
    pest_surfaces: list[tuple[str, str]] = []
    if entities:
        seen_ps: set[tuple[str, str]] = set()
        for ent in entities:
            ek = str(ent.get("entity_key") or "").strip()
            elbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
            if ek and elbl:
                label_by_key[ek] = elbl
            if elbl != "SauBenh" or not ek:
                continue
            for raw_nm in [ent.get("ten"), *list(ent.get("aliases") or []), *list(ent.get("cach_goi") or [])]:
                nm_n = norm_vi_key(str(raw_nm or ""))
                if len(nm_n) >= 3 and (ek, nm_n) not in seen_ps:
                    seen_ps.add((ek, nm_n))
                    pest_surfaces.append((ek, nm_n))
        pest_surfaces.sort(key=lambda x: len(x[1]), reverse=True)

    for edge in existing_edges:
        if not isinstance(edge, dict):
            continue
        props = edge.get("props") if isinstance(edge.get("props"), dict) else {}
        prov_type = str(edge.get("provenance") or props.get("provenance") or "")
        quote = str(edge.get("quote") if "quote" in edge else props.get("quote") or "").strip()
        if prov_type == "page_context_bridge" and not quote:
            continue
        src = str(edge.get("src_key") or "")
        dst = str(edge.get("dst_key") or "")
        src_lbl = label_by_key.get(src) or str(edge.get("src_label") or _infer_label_from_key(src))
        dst_lbl = label_by_key.get(dst) or str(edge.get("dst_label") or _infer_label_from_key(dst))
        rtype = str(edge.get("rel_type") or "")
        if not src or not dst or src == dst:
            continue
        # Normalize canonical direction & predicate for valid biological facts
        if rtype == "THUOC_PHAN_LOAI" and dst_lbl in {"NhomCay", "CayTrong", "PhanNhomGiong"} and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            if not (src_lbl == "CayTrong" and dst_lbl == "CayTrong"):
                rtype, src, dst, src_lbl, dst_lbl = "BAO_GOM", dst, src, dst_lbl, src_lbl
        elif rtype == "THUOC_PHAN_LOAI" and src_lbl == "GiongCay" and dst_lbl == "GiongCay":
            rtype, src, dst, src_lbl, dst_lbl = "BAO_GOM", dst, src, dst_lbl, src_lbl
        elif rtype == "BAO_GOM" and src_lbl == "CayTrong" and dst_lbl == "CayTrong":
            continue
        elif rtype == "THICH_NGHI_TAI" and dst_lbl == "DieuKienMoiTruong":
            rtype = "THICH_HOP_VOI"
        elif rtype == "THICH_NGHI_TAI" and src_lbl == "SauBenh" and dst_lbl == "DiaDanh":
            rtype = "PHAT_SINH_TAI"
        elif rtype == "CO_NGUON_GOC_TU" and dst_lbl == "DieuKienMoiTruong" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            rtype = "THICH_HOP_VOI"
        elif rtype == "CO_TRIEU_CHUNG" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and dst_lbl == "TrieuChung":
            # Re-anchor ONLY to a single unambiguous SauBenh verbatim in quote; drop abiotic/ambiguous without fabricating
            q_norm = norm_vi_key(quote)
            matched_pests: list[str] = []
            for p_key, p_nm in pest_surfaces:
                if p_key in matched_pests:
                    continue
                if re.search(rf"(?<!\w){re.escape(p_nm)}(?!\w)", q_norm):
                    matched_pests.append(p_key)
            if len(matched_pests) == 1:
                src, src_lbl = matched_pests[0], "SauBenh"
            else:
                continue
        elif rtype == "CO_NGUON_GOC_TU" and dst_lbl == "DiaDanh" and src_lbl in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc"}:
            rtype = "CO_XUAT_XU_TU"
        elif rtype in {"CO_NGUON_GOC_TU", "CO_XUAT_XU_TU"} and dst_lbl == "TacGiaDonVi" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong", "TaiNguyenGen"}:
            rtype = "DUOC_CHON_TAO_BOI"
        elif rtype == "DUNG_DE" and src_lbl == "SanPhamVatTu" and dst_lbl == "SauBenh":
            rtype = "DAC_TRI_CHO"
        elif rtype == "NHAY_CAM_VOI" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and dst_lbl == "SauBenh":
            rtype = "BI_HAI_BOI"
        elif rtype == "KHANG" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and dst_lbl == "DieuKienMoiTruong":
            rtype = "THICH_HOP_VOI"
        elif (
            (rtype == "CUNG_CAP_DUONG_CHAT" and src_lbl in {"SanPhamVatTu", "HoatChatDuongChat"} and dst_lbl == "HoatChatDuongChat")
            or (rtype == "CHUA_HOAT_CHAT" and src_lbl == "HoatChatDuongChat" and dst_lbl == "HoatChatDuongChat")
        ):
            pass
        elif rtype == "BAO_GOM" and src_lbl == "CayTrong" and dst_lbl == "PhanLoaiSinhHoc":
            rtype = "THUOC_PHAN_LOAI"
        elif rtype == "BAO_GOM" and src_lbl == "PhanLoaiSinhHoc" and dst_lbl in {"NhomCay", "CayTrong"}:
            rtype, src, dst, src_lbl, dst_lbl = "THUOC_PHAN_LOAI", dst, src, dst_lbl, src_lbl
        # Drop strictly non-canonical / noisy domain edge signatures that don't belong in binary LPG
        elif (
            (rtype == "DOI_CHUNG_VOI" and (src_lbl == "SanPhamVatTu" or dst_lbl == "SanPhamVatTu"))
            or (rtype == "DAC_TRI_CHO" and src_lbl not in {"HoatChatDuongChat", "SanPhamVatTu"})
            or (rtype == "SU_DUNG_VAT_TU" and dst_lbl not in {"HoatChatDuongChat", "SanPhamVatTu"})
            or (rtype == "CO_NGUON_GOC_TU" and src_lbl in {"SanPhamVatTu", "BoPhanCay"})
            or (rtype == "CO_XUAT_XU_TU" and src_lbl in {"SanPhamVatTu", "TacGiaDonVi"})
            or (rtype == "BAO_GOM" and src_lbl == "TaiNguyenGen")
            or (rtype == "BI_HAI_BOI" and dst_lbl == "TinhTrang")
            or (rtype == "THICH_HOP_VOI" and dst_lbl in {"HoatChatDuongChat", "TinhTrang", "PhanLoaiSinhHoc"})
            or (rtype == "THICH_HOP_VOI" and src_lbl in {"SanPhamVatTu", "GiaiDoanSinhTruong"})
            or (rtype == "NHAY_CAM_VOI" and (dst_lbl in {"HoatChatDuongChat", "TinhTrang", "SanPhamVatTu"} or src_lbl == "GiaiDoanSinhTruong"))
            or (rtype == "KHANG" and dst_lbl in {"DieuKienMoiTruong", "HoatChatDuongChat"})
            or (rtype == "CO_TRIEU_CHUNG" and (dst_lbl == "TinhTrang" or src_lbl in {"DieuKienMoiTruong", "TinhTrang", "HoatChatDuongChat"}))
            or (rtype == "DUNG_DE" and src_lbl == "SanPhamVatTu" and dst_lbl in {"TinhTrang", "SanPhamVatTu", "HoatChatDuongChat", "DiaDanh"})
            or (rtype == "CUNG_CAP_DUONG_CHAT" and src_lbl == "PhanLoaiSinhHoc")
            or (rtype == "CO_TAI_NGUYEN_GEN" and src_lbl == "PhanLoaiSinhHoc" and dst_lbl == "PhanLoaiSinhHoc")
            or (rtype == "CO_NGUON_GOC_TU" and src_lbl == "CayTrong" and dst_lbl == "GiongCay")
            or (rtype == "CHUA_HOAT_CHAT" and src_lbl == "HoatChatDuongChat" and dst_lbl == "SanPhamVatTu")
        ):
            continue
        sig = (rtype, src, dst)
        if sig in seen:
            continue
        seen.add(sig)
        norm_edge = copy.deepcopy(edge)
        norm_edge["rel_type"] = rtype
        norm_edge["src_key"] = src
        norm_edge["dst_key"] = dst
        norm_edge["src_label"] = src_lbl
        norm_edge["dst_label"] = dst_lbl
        result.append(norm_edge)

    def _emit(
        rel_type: str,
        src_key: str,
        dst_key: str,
        src_label: str,
        dst_label: str,
        prov: dict[str, Any],
        fact_id: str,
        provenance: str,
    ) -> None:
        if not src_key or not dst_key or src_key == dst_key:
            return
        sig = (rel_type, src_key, dst_key)
        if sig in seen:
            return
        seen.add(sig)
        result.append(
            _make_edge(
                rel_type=rel_type,
                src_key=src_key,
                dst_key=dst_key,
                src_label=src_label,
                dst_label=dst_label,
                prov=prov,
                fact_id=fact_id,
                provenance=provenance,
            )
        )

    for fact in facts:
        if not isinstance(fact, dict):
            continue
        ftype = str(fact.get("fact_type") or "")
        fact_id = str(fact.get("fact_id") or "")
        subject_key = str(fact.get("subject_key") or "")
        subject_label = label_by_key.get(subject_key) or str(fact.get("subject_label") or _infer_label_from_key(subject_key))
        prov = _extract_provenance(fact)
        if prov is None:
            continue

        if ftype == "HuongDanDacTri":
            pests = [str(k) for k in (fact.get("target_pest_keys") or []) if k]
            prods = [str(k) for k in (fact.get("product_keys") or []) if k]
            acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
            if subject_key and subject_label in {"CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "NhomCay"}:
                for pest in pests:
                    p_lbl = label_by_key.get(pest, "SauBenh")
                    if p_lbl == "SauBenh":
                        _emit("BI_HAI_BOI", subject_key, pest, subject_label, p_lbl, prov, fact_id, "nary_projection_v60")
            for act in acts:
                a_lbl = label_by_key.get(act, "HoatChatDuongChat")
                for pest in pests:
                    p_lbl = label_by_key.get(pest, "SauBenh")
                    if a_lbl in {"HoatChatDuongChat", "SanPhamVatTu"} and p_lbl == "SauBenh":
                        _emit("DAC_TRI_CHO", act, pest, a_lbl, p_lbl, prov, fact_id, "nary_projection_v60")
                if subject_key and a_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                    _emit("SU_DUNG_VAT_TU", subject_key, act, subject_label, a_lbl, prov, fact_id, "nary_projection_v60")
            # Only project CHUA_HOAT_CHAT when unambiguous (1 product x 1 active) AND NOT a disjunctive alternative ("hoặc", "hay", "luân phiên", "kết hợp với")
            q_low = (prov.get("quote") or "").lower()
            is_disjunctive = bool(re.search(r"\b(?:hoặc|hay\s+là|hay|kết\s+hợp\s+với|luân\s+phiên)\b", q_low))
            single_pair = len(prods) == 1 and len(acts) == 1 and not is_disjunctive
            for prod in prods:
                pr_lbl = label_by_key.get(prod, "SanPhamVatTu")
                for pest in pests:
                    p_lbl = label_by_key.get(pest, "SauBenh")
                    if pr_lbl in {"HoatChatDuongChat", "SanPhamVatTu"} and p_lbl == "SauBenh":
                        _emit("DAC_TRI_CHO", prod, pest, pr_lbl, p_lbl, prov, fact_id, "nary_projection_v60")
                if single_pair:
                    act = acts[0]
                    a_lbl = label_by_key.get(act, "HoatChatDuongChat")
                    if pr_lbl == "SanPhamVatTu" and a_lbl == "HoatChatDuongChat":
                        _emit("CHUA_HOAT_CHAT", prod, act, pr_lbl, a_lbl, prov, fact_id, "nary_projection_v60")
                if subject_key and pr_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                    _emit("SU_DUNG_VAT_TU", subject_key, prod, subject_label, pr_lbl, prov, fact_id, "nary_projection_v60")

        elif ftype == "BuocCanhTac":
            prods = [str(k) for k in (fact.get("product_keys") or []) if k]
            acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
            mats = [str(k) for k in (fact.get("material_keys") or []) if k]
            if subject_key:
                for act in acts:
                    a_lbl = label_by_key.get(act, "HoatChatDuongChat")
                    if a_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                        _emit("SU_DUNG_VAT_TU", subject_key, act, subject_label, a_lbl, prov, fact_id, "nary_projection_v60")
                for prod in prods:
                    pr_lbl = label_by_key.get(prod, "SanPhamVatTu")
                    if pr_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                        _emit("SU_DUNG_VAT_TU", subject_key, prod, subject_label, pr_lbl, prov, fact_id, "nary_projection_v60")
                for mat in mats:
                    m_lbl = label_by_key.get(mat) or _infer_label_from_key(mat, "SanPhamVatTu")
                    if m_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                        _emit("SU_DUNG_VAT_TU", subject_key, mat, subject_label, m_lbl, prov, fact_id, "nary_projection_v60")

        elif ftype == "QuanSatTinhTrang":
            baseline_key = str(fact.get("baseline_subject_key") or "")
            if subject_key and baseline_key and baseline_key != subject_key:
                dst_label = label_by_key.get(baseline_key) or str(fact.get("baseline_subject_label") or _infer_label_from_key(baseline_key, subject_label))
                if subject_label in {"CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc"} and dst_label in {"CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc"}:
                    _emit("DOI_CHUNG_VOI", subject_key, baseline_key, subject_label, dst_label, prov, fact_id, "nary_projection_v60")

    return result
