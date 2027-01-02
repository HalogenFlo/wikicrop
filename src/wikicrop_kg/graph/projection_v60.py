"""WikiCrop-KG v6.0 — Banned BVTV annotation and N-ary -> binary edge projection."""

from __future__ import annotations

import copy
import re
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.soil_amendment import classify_material_role
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
    has_household_non_ag_chemical,
    is_contaminant,
    is_pesticide_class_compatible,
    is_toxin_or_contaminant,
)

_NON_PESTICIDE_ROLES: frozenset[str] = frozenset({
    "phan_bon",
    "cai_tao_dat",
    "vat_tu_nong_nghiep",
    "phụ phẩm",
    "sản phẩm chính",
})
_NON_PEST_TARGET_KEYS: frozenset[str] = frozenset({
    "saubenh:bi_trang_an",
    "saubenh:dinh_la_chet",
})
_MEGA_HUB_KEYS: frozenset[str] = frozenset({
    "taxon:plantae",
    "phanloaisinhhoc:plantae",
    "phanloaisinhhoc:animalia",
})


def _infer_label_from_key(key: str, default: str = "CayTrong") -> str:
    prefix = (key or "").split(":", 1)[0].lower()
    mapping = {
        "crop": "CayTrong",
        "caytrong": "CayTrong",
        "variety": "GiongCay",
        "giongcay": "GiongCay",
        "group": "NhomCay",
        "nhomcay": "NhomCay",
        "subgroup": "PhanNhomGiong",
        "phannhomgiong": "PhanNhomGiong",
        "taxon": "PhanLoaiSinhHoc",
        "phanloaisinhhoc": "PhanLoaiSinhHoc",
        "pest": "SauBenh",
        "saubenh": "SauBenh",
        "prod": "SanPhamVatTu",
        "sanphamvattu": "SanPhamVatTu",
        "act": "HoatChatDuongChat",
        "hoatchatduongchat": "HoatChatDuongChat",
        "stage": "GiaiDoanSinhTruong",
        "giaidoan": "GiaiDoanSinhTruong",
        "giaidoansinhtruong": "GiaiDoanSinhTruong",
        "env": "DieuKienMoiTruong",
        "dieukienmoitruong": "DieuKienMoiTruong",
        "part": "BoPhanCay",
        "bophancay": "BoPhanCay",
        "symptom": "TrieuChung",
        "trieuchung": "TrieuChung",
        "trait": "TinhTrang",
        "tinhtrang": "TinhTrang",
        "loc": "DiaDanh",
        "diadanh": "DiaDanh",
        "use": "CongDungSanPham",
        "congdungsanpham": "CongDungSanPham",
        "author": "TacGiaDonVi",
        "tacgiadonvi": "TacGiaDonVi",
        "tainguyengen": "TaiNguyenGen",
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
        fact["legal_tier"] = status.get("legal_tier") or "allowed_or_unflagged"
        fact["phase_out_deadlines"] = dict(status.get("phase_out_deadlines") or {})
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
    regulatory_status: str = "",
    qualifier_text: str = "",
) -> dict[str, Any]:
    props: dict[str, Any] = {
        "provenance": provenance,
        "fact_id": fact_id,
        "unit_id": prov["unit_id"],
        "quote": prov["quote"],
        "char_start": prov["char_start"],
        "char_end": prov["char_end"],
    }
    edge: dict[str, Any] = {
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
        "props": props,
    }
    if regulatory_status:
        edge["regulatory_status"] = regulatory_status
        props["regulatory_status"] = regulatory_status
    if qualifier_text:
        edge["qualifier_text"] = qualifier_text
        props["qualifier_text"] = qualifier_text
    return edge


def _fact_unit_ids(fact: dict[str, Any]) -> set[str]:
    uids: set[str] = set()
    top_uid = str(fact.get("unit_id") or "").strip()
    if top_uid:
        uids.add(top_uid)
    for ev in fact.get("evidence") or []:
        if isinstance(ev, dict):
            eu = str(ev.get("unit_id") or "").strip()
            if eu:
                uids.add(eu)
    return uids


def materialize_binary_edges_v60(
    facts: list[dict[str, Any]],
    existing_edges: list[dict[str, Any]],
    *,
    entities: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Project binary edges with provenance from N-ary facts, deduplicating against existing_edges."""
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    # Build SauBenh surface lookup, canonical label map, display name map, and entity map
    label_by_key: dict[str, str] = {}
    name_by_key: dict[str, str] = {}
    ent_by_key: dict[str, dict[str, Any]] = {}
    pest_surfaces: list[tuple[str, str]] = []
    if entities:
        seen_ps: set[tuple[str, str]] = set()
        for ent in entities:
            ek = str(ent.get("entity_key") or "").strip()
            elbl = str(ent.get("sub_label") or ent.get("label") or "").strip()
            eten = str(ent.get("ten") or "").strip()
            if ek:
                ent_by_key[ek] = ent
            if ek and elbl:
                label_by_key[ek] = elbl
            if ek and eten:
                name_by_key[ek] = eten
            if elbl != "SauBenh" or not ek:
                continue
            for raw_nm in [ent.get("ten"), *list(ent.get("aliases") or []), *list(ent.get("cach_goi") or [])]:
                nm_n = norm_vi_key(str(raw_nm or ""))
                if len(nm_n) >= 3 and (ek, nm_n) not in seen_ps:
                    seen_ps.add((ek, nm_n))
                    pest_surfaces.append((ek, nm_n))
        pest_surfaces.sort(key=lambda x: len(x[1]), reverse=True)

    def _edge_is_pesticide_compat(mat_key: str, pest_key: str) -> bool:
        if pest_key in _NON_PEST_TARGET_KEYS:
            return False
        if label_by_key.get(pest_key) and label_by_key[pest_key] != "SauBenh":
            return False
        mat_ent = ent_by_key.get(mat_key) or {}
        mat_name = name_by_key.get(mat_key) or ""
        pest_name = name_by_key.get(pest_key) or ""
        mat_role = classify_material_role(
            mat_key,
            mat_name or mat_key.split(":", 1)[-1].replace("_", " "),
            aliases=list(mat_ent.get("aliases") or mat_ent.get("cach_goi") or ()),
            regulatory_status=str(mat_ent.get("regulatory_status") or ""),
            existing_vai_tro=str(mat_ent.get("vai_tro") or ""),
            is_pesticide_linked=True,
        )
        if mat_role in _NON_PESTICIDE_ROLES:
            return False
        if has_household_non_ag_chemical(mat_name or mat_key.split(":", 1)[-1].replace("_", " ")):
            return False
        if mat_name and not is_pesticide_class_compatible(mat_name, pest_name or pest_key):
            return False
        if not is_pesticide_class_compatible(mat_key, pest_name or pest_key):
            return False
        return not (pest_name and not is_pesticide_class_compatible(mat_name or mat_key, pest_key))

    def _annotate_banned_edge(rel_type: str, src_key: str, dst_key: str, existing_qualifier: str = "") -> tuple[str, str]:
        if rel_type not in {"SU_DUNG_VAT_TU", "DAC_TRI_CHO"}:
            return "", existing_qualifier
        mat_key = dst_key if rel_type == "SU_DUNG_VAT_TU" else src_key
        mat_candidates = [mat_key.split(":", 1)[-1].replace("_", " ")]
        if name_by_key.get(mat_key):
            mat_candidates.append(name_by_key[mat_key])
        banned = detect_banned_bvtv_materials(mat_candidates)
        if not banned:
            return "", existing_qualifier
        warning = format_banned_bvtv_warning({
            "regulatory_status": "banned_or_withdrawn_vn",
            "banned_materials": banned,
        })
        qual = existing_qualifier.strip()
        if warning and warning not in qual:
            qual = f"{qual} {warning}".strip() if qual else warning
        return "banned_or_withdrawn_vn", qual

    def _is_toxin_key_or_name(key: str) -> bool:
        return is_toxin_or_contaminant(key) or is_toxin_or_contaminant(name_by_key.get(key, ""))

    def _is_contaminant_key_or_name(key: str) -> bool:
        return is_contaminant(key) or is_contaminant(name_by_key.get(key, ""))

    # Collect (subject_key, unit_id, material_key) prohibitions so unconditional SU_DUNG_VAT_TU is suppressed
    avoided_on_subject_unit: set[tuple[str, str, str]] = set()
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        subj = str(fact.get("subject_key") or "").strip()
        avoid_keys = [str(k).strip() for k in (fact.get("avoid_material_keys") or []) if k]
        if not subj or not avoid_keys:
            continue
        for uid in _fact_unit_ids(fact):
            for ak in avoid_keys:
                avoided_on_subject_unit.add((subj, uid, ak))

    # Track verified SanPhamVatTu -> HoatChatDuongChat mappings for HuongDanDacTri backfill
    prod_to_actives: dict[str, list[str]] = {}

    def _register_prod_active(prod_key: str, act_key: str) -> None:
        if not prod_key or not act_key or _is_toxin_key_or_name(act_key):
            return
        cur = prod_to_actives.setdefault(prod_key, [])
        if act_key not in cur:
            cur.append(act_key)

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

        # Domain safety guards: toxins, heavy-metal contaminants, pesticide-class mismatches, and avoided materials
        if rtype == "CUNG_CAP_DUONG_CHAT" and _is_toxin_key_or_name(dst):
            continue
        if rtype == "CHUA_HOAT_CHAT" and src_lbl == "SanPhamVatTu" and _is_contaminant_key_or_name(dst):
            continue
        if rtype == "DAC_TRI_CHO" and not _edge_is_pesticide_compat(src, dst):
            continue
        edge_uid = str(edge.get("unit_id") or props.get("unit_id") or "").strip()
        if rtype == "SU_DUNG_VAT_TU" and (src, edge_uid, dst) in avoided_on_subject_unit:
            continue

        sig = (rtype, src, dst)
        if sig in seen:
            continue
        seen.add(sig)
        if rtype == "CHUA_HOAT_CHAT" and src_lbl == "SanPhamVatTu" and dst_lbl == "HoatChatDuongChat":
            _register_prod_active(src, dst)
        norm_edge = copy.deepcopy(edge)
        norm_edge["rel_type"] = rtype
        norm_edge["src_key"] = src
        norm_edge["dst_key"] = dst
        norm_edge["src_label"] = src_lbl
        norm_edge["dst_label"] = dst_lbl
        existing_qual = str(norm_edge.get("qualifier_text") or props.get("qualifier_text") or "")
        reg_status, qual_text = _annotate_banned_edge(rtype, src, dst, existing_qual)
        if reg_status:
            norm_edge["regulatory_status"] = reg_status
            norm_props = norm_edge.setdefault("props", {})
            if isinstance(norm_props, dict):
                norm_props["regulatory_status"] = reg_status
                if qual_text:
                    norm_props["qualifier_text"] = qual_text
            if qual_text:
                norm_edge["qualifier_text"] = qual_text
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
        if src_key in _MEGA_HUB_KEYS or dst_key in _MEGA_HUB_KEYS:
            return
        if rel_type == "CUNG_CAP_DUONG_CHAT" and _is_toxin_key_or_name(dst_key):
            return
        if rel_type == "CHUA_HOAT_CHAT" and src_label == "SanPhamVatTu" and _is_contaminant_key_or_name(dst_key):
            return
        if rel_type == "DAC_TRI_CHO" and not _edge_is_pesticide_compat(src_key, dst_key):
            return
        if rel_type == "SU_DUNG_VAT_TU" and (src_key, prov["unit_id"], dst_key) in avoided_on_subject_unit:
            return
        sig = (rel_type, src_key, dst_key)
        if sig in seen:
            return
        seen.add(sig)
        reg_status, qual_text = _annotate_banned_edge(rel_type, src_key, dst_key)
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
                regulatory_status=reg_status,
                qualifier_text=qual_text,
            )
        )

    _SU_DUNG_ALLOWED_SUBJECTS = frozenset({
        "CayTrong",
        "GiongCay",
        "NhomCay",
        "PhanNhomGiong",
        "PhanLoaiSinhHoc",
    })

    def _emit_symptom_edges(
        fact: dict[str, Any],
        subject_key: str,
        subject_label: str,
        prov: dict[str, Any],
        fact_id: str,
        pests: list[str],
    ) -> None:
        symptom_keys: list[str] = []
        for ck in fact.get("concept_keys") or []:
            cks = str(ck or "").strip()
            if not cks:
                continue
            c_lbl = label_by_key.get(cks) or _infer_label_from_key(cks, "")
            if c_lbl == "TrieuChung" and cks not in symptom_keys:
                symptom_keys.append(cks)
        if not symptom_keys:
            return
        pest_anchor = ""
        if len(pests) == 1 and (label_by_key.get(pests[0]) or _infer_label_from_key(pests[0], "SauBenh")) == "SauBenh":
            pest_anchor = pests[0]
        elif subject_key and subject_label == "SauBenh":
            pest_anchor = subject_key
        elif pest_surfaces and prov.get("quote"):
            q_norm = norm_vi_key(prov["quote"])
            matched_pests: list[str] = []
            for p_key, p_nm in pest_surfaces:
                if p_key in matched_pests:
                    continue
                if re.search(rf"(?<!\w){re.escape(p_nm)}(?!\w)", q_norm):
                    matched_pests.append(p_key)
            if len(matched_pests) == 1:
                pest_anchor = matched_pests[0]
        if pest_anchor:
            for sym_k in symptom_keys:
                _emit("CO_TRIEU_CHUNG", pest_anchor, sym_k, "SauBenh", "TrieuChung", prov, fact_id, "nary_projection_v60")

    # Pre-scan unambiguous HuongDanDacTri (1 product x 1 active, non-disjunctive) to enrich prod_to_actives
    disjunctive_re = re.compile(r"\b(?:hoặc|hay\s+là|hay|kết\s+hợp\s+với|luân\s+phiên)\b")
    for fact in facts:
        if not isinstance(fact, dict) or str(fact.get("fact_type") or "") != "HuongDanDacTri":
            continue
        prov = _extract_provenance(fact)
        if prov is None:
            continue
        prods = [str(k) for k in (fact.get("product_keys") or []) if k]
        acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
        q_low = (prov.get("quote") or "").lower()
        if len(prods) == 1 and len(acts) == 1 and not disjunctive_re.search(q_low):
            prod, act = prods[0], acts[0]
            pr_lbl = label_by_key.get(prod, "SanPhamVatTu")
            a_lbl = label_by_key.get(act, "HoatChatDuongChat")
            if pr_lbl == "SanPhamVatTu" and a_lbl == "HoatChatDuongChat" and not _is_contaminant_key_or_name(act):
                _register_prod_active(prod, act)

    # Backfill active_ingredient_keys on HuongDanDacTri facts from verified CHUA_HOAT_CHAT edges (excluding toxins/contaminants)
    for fact in facts:
        if not isinstance(fact, dict) or str(fact.get("fact_type") or "") != "HuongDanDacTri":
            continue
        prods = [str(k) for k in (fact.get("product_keys") or []) if k]
        acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
        if not prods:
            continue
        changed = False
        for prod in prods:
            for act_k in prod_to_actives.get(prod, ()):
                if act_k not in acts and not _is_toxin_key_or_name(act_k):
                    acts.append(act_k)
                    changed = True
        if changed:
            fact["active_ingredient_keys"] = acts

    for fact in facts:
        if not isinstance(fact, dict) or fact.get("source_quarantined"):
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
            mats = [str(k) for k in (fact.get("material_keys") or []) if k]
            can_use_mat = bool(subject_key and subject_label in _SU_DUNG_ALLOWED_SUBJECTS)
            if can_use_mat:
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
                if can_use_mat and a_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                    _emit("SU_DUNG_VAT_TU", subject_key, act, subject_label, a_lbl, prov, fact_id, "nary_projection_v60")
            # Only project CHUA_HOAT_CHAT when unambiguous (1 product x 1 active) AND NOT a disjunctive alternative ("hoặc", "hay", "luân phiên", "kết hợp với")
            q_low = (prov.get("quote") or "").lower()
            is_disjunctive = bool(disjunctive_re.search(q_low))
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
                if can_use_mat and pr_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                    _emit("SU_DUNG_VAT_TU", subject_key, prod, subject_label, pr_lbl, prov, fact_id, "nary_projection_v60")
            if can_use_mat:
                for mat in mats:
                    m_lbl = label_by_key.get(mat) or _infer_label_from_key(mat, "SanPhamVatTu")
                    if m_lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                        _emit("SU_DUNG_VAT_TU", subject_key, mat, subject_label, m_lbl, prov, fact_id, "nary_projection_v60")
            _emit_symptom_edges(fact, subject_key, subject_label, prov, fact_id, pests)

        elif ftype == "BuocCanhTac":
            prods = [str(k) for k in (fact.get("product_keys") or []) if k]
            acts = [str(k) for k in (fact.get("active_ingredient_keys") or []) if k]
            mats = [str(k) for k in (fact.get("material_keys") or []) if k]
            if subject_key and subject_label in _SU_DUNG_ALLOWED_SUBJECTS:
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
            _emit_symptom_edges(fact, subject_key, subject_label, prov, fact_id, [])

        elif ftype == "QuanSatTinhTrang":
            baseline_key = str(fact.get("baseline_subject_key") or "")
            if subject_key and baseline_key and baseline_key != subject_key:
                dst_label = label_by_key.get(baseline_key) or str(fact.get("baseline_subject_label") or _infer_label_from_key(baseline_key, subject_label))
                if subject_label in {"CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc"} and dst_label in {"CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc"}:
                    _emit("DOI_CHUNG_VOI", subject_key, baseline_key, subject_label, dst_label, prov, fact_id, "nary_projection_v60")
            _emit_symptom_edges(fact, subject_key, subject_label, prov, fact_id, [])

    return result
