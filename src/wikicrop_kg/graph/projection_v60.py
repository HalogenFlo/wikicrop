"""WikiCrop-KG v6.0 — Banned BVTV annotation and N-ary -> binary edge projection."""

from __future__ import annotations

import copy
from typing import Any

from wikicrop_kg.verify.pesticide_safety_gate import detect_banned_bvtv_materials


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
    """Tag banned/withdrawn VN BVTV materials on facts without ever hiding or quarantining them."""
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        mats: list[str] = []
        for k in ("materials", "product_names", "active_ingredient_names"):
            val = fact.get(k) or []
            if isinstance(val, list):
                mats.extend(str(x) for x in val if str(x or "").strip())
        ev_quotes = " ".join(
            str(ev.get("quote") or "")
            for ev in (fact.get("evidence") or [])
            if isinstance(ev, dict)
        )
        banned = detect_banned_bvtv_materials(
            mats,
            summary=str(fact.get("summary") or fact.get("raw_value") or ""),
            quote=str(fact.get("quote") or ev_quotes),
        )
        if banned:
            fact["regulatory_status"] = "banned_or_withdrawn_vn"
            fact["banned_materials"] = banned
        else:
            fact["regulatory_status"] = fact.get("regulatory_status") or "standard"
            fact["banned_materials"] = []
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
) -> list[dict[str, Any]]:
    """Project binary edges with provenance from N-ary facts, deduplicating against existing_edges."""
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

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
        src_lbl = str(edge.get("src_label") or _infer_label_from_key(src))
        dst_lbl = str(edge.get("dst_label") or _infer_label_from_key(dst))
        rtype = str(edge.get("rel_type") or "")
        if not src or not dst or src == dst:
            continue
        # Normalize canonical direction & predicate for valid biological facts
        if rtype == "THUOC_PHAN_LOAI" and dst_lbl in {"NhomCay", "CayTrong", "PhanNhomGiong"} and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            if not (src_lbl == "CayTrong" and dst_lbl == "CayTrong"):
                rtype, src, dst, src_lbl, dst_lbl = "BAO_GOM", dst, src, dst_lbl, src_lbl
        elif rtype == "THICH_NGHI_TAI" and dst_lbl == "DieuKienMoiTruong":
            rtype = "THICH_HOP_VOI"
        elif rtype == "CO_NGUON_GOC_TU" and dst_lbl == "DiaDanh" and src_lbl in {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc"}:
            rtype = "CO_XUAT_XU_TU"
        elif rtype in {"CO_NGUON_GOC_TU", "CO_XUAT_XU_TU"} and dst_lbl == "TacGiaDonVi" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong", "TaiNguyenGen"}:
            rtype = "DUOC_CHON_TAO_BOI"
        elif rtype == "DUNG_DE" and src_lbl == "SanPhamVatTu" and dst_lbl == "SauBenh":
            rtype = "DAC_TRI_CHO"
        elif rtype == "NHAY_CAM_VOI" and src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and dst_lbl == "SauBenh":
            rtype = "BI_HAI_BOI"
        elif rtype == "CUNG_CAP_DUONG_CHAT" and src_lbl == "SanPhamVatTu" and dst_lbl == "HoatChatDuongChat":
            pass
        elif rtype == "BAO_GOM" and src_lbl == "CayTrong" and dst_lbl == "PhanLoaiSinhHoc":
            rtype = "THUOC_PHAN_LOAI"
        elif rtype == "BAO_GOM" and src_lbl == "PhanLoaiSinhHoc" and dst_lbl == "NhomCay":
            rtype, src, dst, src_lbl, dst_lbl = "THUOC_PHAN_LOAI", dst, src, dst_lbl, src_lbl
        # Drop strictly non-canonical / noisy domain edge signatures that don't belong in binary LPG
        elif (
            (rtype == "CO_NGUON_GOC_TU" and src_lbl in {"SanPhamVatTu", "BoPhanCay"})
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
        subject_label = str(fact.get("subject_label") or _infer_label_from_key(subject_key))
        prov = _extract_provenance(fact)
        if prov is None:
            continue

        if ftype == "HuongDanDacTri":
            pests = [str(k) for k in (fact.get("target_pest_keys") or []) if k]
            prods = [str(k) for k in (fact.get("product_keys") or []) if k]
            acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
            for act in acts:
                for pest in pests:
                    _emit("DAC_TRI_CHO", act, pest, "HoatChatDuongChat", "SauBenh", prov, fact_id, "nary_projection_v60")
                if subject_key:
                    _emit("SU_DUNG_VAT_TU", subject_key, act, subject_label, "HoatChatDuongChat", prov, fact_id, "nary_projection_v60")
            for prod in prods:
                for pest in pests:
                    _emit("DAC_TRI_CHO", prod, pest, "SanPhamVatTu", "SauBenh", prov, fact_id, "nary_projection_v60")
                for act in acts:
                    _emit("CHUA_HOAT_CHAT", prod, act, "SanPhamVatTu", "HoatChatDuongChat", prov, fact_id, "nary_projection_v60")
                if subject_key:
                    _emit("SU_DUNG_VAT_TU", subject_key, prod, subject_label, "SanPhamVatTu", prov, fact_id, "nary_projection_v60")

        elif ftype == "BuocCanhTac":
            prods = [str(k) for k in (fact.get("product_keys") or []) if k]
            acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
            mats = [str(k) for k in (fact.get("material_keys") or []) if k]
            if subject_key:
                for act in acts:
                    _emit("SU_DUNG_VAT_TU", subject_key, act, subject_label, "HoatChatDuongChat", prov, fact_id, "nary_projection_v60")
                for prod in prods:
                    _emit("SU_DUNG_VAT_TU", subject_key, prod, subject_label, "SanPhamVatTu", prov, fact_id, "nary_projection_v60")
                for mat in mats:
                    _emit("SU_DUNG_VAT_TU", subject_key, mat, subject_label, _infer_label_from_key(mat, "SanPhamVatTu"), prov, fact_id, "nary_projection_v60")

        elif ftype == "QuanSatTinhTrang":
            baseline_key = str(fact.get("baseline_subject_key") or "")
            if subject_key and baseline_key and baseline_key != subject_key:
                dst_label = str(fact.get("baseline_subject_label") or _infer_label_from_key(baseline_key, subject_label))
                _emit("DOI_CHUNG_VOI", subject_key, baseline_key, subject_label, dst_label, prov, fact_id, "nary_projection_v60")

    return result
