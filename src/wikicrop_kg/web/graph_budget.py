"""Graph relationship pruning, facet degree capping, and comparison interleaving budgets."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import _detect_phase_intents

_FACET_MAP: dict[str, str] = {
    "THUOC_PHAN_LOAI": "taxonomy",
    "CO_XUAT_XU_TU": "origin",
    "DUOC_CHON_TAO_BOI": "origin",
    "CO_NGUON_GOC_TU": "origin",
    "LUAN_CANH_VOI": "cropping_system",
    "XEN_CANH_VOI": "cropping_system",
    "LAM_GOC_GHEP_CHO": "cropping_system",
    "HO_TRO_CHAN_GIO": "cropping_system",
    "KE_NHIEM": "cropping_system",
    "THAY_THE_CHO": "cropping_system",
    "BAO_GOM": "varieties",
    "KHANG": "pests",
    "CHONG_CHIU": "pests",
    "BI_HAI_BOI": "pests",
    "NHIEM": "pests",
    "CO_TRIEU_CHUNG": "pests",
    "TRUYEN_BOI": "pests",
    "GAY_HAI_TREN": "pests",
    "THICH_HOP_VOI": "ecology",
    "CHIU_DUOC": "ecology",
    "NHAY_CAM_VOI": "ecology",
    "THICH_NGHI_TAI": "region",
    "CO_GIAI_DOAN": "cultivation",
    "CO_BO_PHAN": "anatomy",
    "DUNG_DE": "uses",
    "CUNG_CAP_DUONG_CHAT": "nutrition",
    "SU_DUNG_VAT_TU": "materials",
    "DAC_TRI_CHO": "materials",
    "CHUA_HOAT_CHAT": "materials",
    "TRANH_VAT_TU": "materials",
}

_FACET_CAPS: dict[str, int] = {
    "taxonomy": 6,
    "origin": 5,
    "cropping_system": 5,
    "varieties": 6,
    "pests": 6,
    "ecology": 5,
    "region": 4,
    "cultivation": 4,
    "anatomy": 3,
    "uses": 3,
    "nutrition": 3,
    "materials": 3,
    "other": 3,
}

_FACET_ORDER: tuple[str, ...] = (
    "taxonomy",
    "origin",
    "cropping_system",
    "varieties",
    "pests",
    "ecology",
    "region",
    "cultivation",
    "anatomy",
    "uses",
    "nutrition",
    "materials",
    "other",
)

_CROSS_CROP_REL_SET: frozenset[str] = frozenset({
    "LUAN_CANH_VOI",
    "XEN_CANH_VOI",
    "LAM_GOC_GHEP_CHO",
    "HO_TRO_CHAN_GIO",
    "KE_NHIEM",
    "THAY_THE_CHO",
})

_NARROW_ASPECTS: frozenset[str] = frozenset({
    "cropping_system",
    "taxonomy",
    "origin_author",
    "pest_treatment",
    "pest_resistance",
    "season_cultivation",
})

_ALLOWED_PARENT_REL_TYPES: frozenset[str] = frozenset({
    "BI_HAI_BOI",
    "THUOC_PHAN_LOAI",
    "KHANG",
    "CHONG_CHIU",
    "BAO_GOM",
})

_NOISY_ENTITY_LABELS: frozenset[str] = frozenset({
    "GiaiDoanSinhTruong",
    "TinhTrang",
    "CongDungSanPham",
})

_UNANCHORED_DISPLAY_LABELS: frozenset[str] = frozenset({
    "CayTrong",
    "GiongCay",
    "PhanNhomGiong",
    "SauBenh",
    "HoatChatDuongChat",
    "SanPhamVatTu",
    "PhanLoaiSinhHoc",
    "NhomCay",
    "DiaDanh",
    "TacGiaDonVi",
})


def _cap_open_profile_hub_edges(
    edge_list: list[dict[str, Any]],
    primary_entity_key: str,
    *,
    max_per_facet: int = 5,
    max_total: int = 32,
) -> list[dict[str, Any]]:
    """Apply balanced per-facet degree capping for genuinely open-ended super-hub profiles."""
    if len(edge_list) <= max_total:
        return edge_list

    def _edge_prio(r: dict[str, Any]) -> tuple[int, int, str]:
        touches_p = (
            0
            if (
                primary_entity_key
                and (
                    str(r.get("src_key") or "") == primary_entity_key
                    or str(r.get("dst_key") or "") == primary_entity_key
                )
            )
            else 1
        )
        dl = set(r.get("dst_labels") or [])
        lbl_p = (
            0
            if (dl & {"PhanLoaiSinhHoc", "GiongCay", "PhanNhomGiong"})
            else (1 if (dl & {"SauBenh", "DieuKienMoiTruong", "TacGiaDonVi"}) else 2)
        )
        return (touches_p, lbl_p, str(r.get("dst_name") or r.get("dst_key") or ""))

    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in edge_list:
        f_name = _FACET_MAP.get(str(r.get("rel_type") or ""), "other")
        buckets.setdefault(f_name, []).append(r)

    capped: list[dict[str, Any]] = []
    for f_name in _FACET_ORDER:
        items = buckets.get(f_name)
        if not items:
            continue
        items.sort(key=_edge_prio)
        f_cap = min(
            _FACET_CAPS.get(f_name, max_per_facet),
            max_per_facet
            if f_name not in {"taxonomy", "varieties", "pests"}
            else _FACET_CAPS.get(f_name, 6),
        )
        for r in items[:f_cap]:
            capped.append(r)
            if len(capped) >= max_total:
                return capped
    return capped


cap_open_profile_hub_edges = _cap_open_profile_hub_edges


def prune_hub_noise_edges(
    edge_list: list[dict[str, Any]],
    *,
    semantic_rel_allow: Iterable[str] | None,
    primary_entity_key: str = "",
    focus_pest_keys: Iterable[str] = (),
    focus_mat_keys: Iterable[str] = (),
    is_comparison_q: bool = False,
    is_relational_cross_q: bool = False,
    is_variety_list_q: bool = False,
    q_intents_ui: Iterable[str] = (),
    q_aspects_ui: Iterable[str] = (),
    qn: str = "",
    effective_query: str = "",
    has_phase_intents: bool | None = None,
) -> list[dict[str, Any]]:
    """Prune hub noise edges strictly against semantic_rel_allow and focus constraints."""
    allow_set = set(semantic_rel_allow) if semantic_rel_allow else set()
    if not edge_list or not allow_set:
        return edge_list

    pest_set = {str(k) for k in focus_pest_keys if k}
    mat_set = {str(k) for k in focus_mat_keys if k}
    intents_set = set(q_intents_ui)
    aspects_set = set(q_aspects_ui)

    only_variety_bao_gom = allow_set == {"BAO_GOM"} or (
        is_variety_list_q and not pest_set and not mat_set
    )
    pruned: list[dict[str, Any]] = []
    for r in edge_list:
        sk_e = str(r.get("src_key") or "")
        dk_e = str(r.get("dst_key") or "")
        rt_e = str(r.get("rel_type") or "")
        sl_e = set(r.get("src_labels") or [])
        dl_e = set(r.get("dst_labels") or [])

        if rt_e not in allow_set:
            continue
        if (
            rt_e == "BAO_GOM"
            and only_variety_bao_gom
            and ("CayTrong" in sl_e or sk_e.startswith("caytrong:"))
            and not (
                dl_e & {"GiongCay", "PhanNhomGiong"}
                or dk_e.startswith(("giongcay:", "variety:", "phannhomgiong:"))
            )
        ):
            continue
        if (
            rt_e == "BAO_GOM"
            and "taxonomy_query" in intents_set
            and not is_variety_list_q
            and primary_entity_key.startswith(("caytrong:", "crop:", "giongcay:", "variety:"))
            and ("CayTrong" in sl_e or sk_e.startswith(("caytrong:", "crop:")))
            and (
                dl_e & {"GiongCay", "PhanNhomGiong"}
                or dk_e.startswith(("giongcay:", "variety:", "phannhomgiong:"))
            )
        ):
            continue
        if pest_set:
            if rt_e in {"SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT", "BAO_GOM"}:
                continue
            if ("SauBenh" in sl_e and sk_e not in pest_set) or (
                "SauBenh" in dl_e and dk_e not in pest_set
            ):
                continue
        pruned.append(r)

    if pest_set and pruned:
        pruned.sort(
            key=lambda r_p: (
                0
                if (
                    str(r_p.get("src_key") or "") in pest_set
                    or str(r_p.get("dst_key") or "") in pest_set
                )
                else 1,
                0
                if str(r_p.get("rel_type") or "")
                in {"TRUYEN_BOI", "DAC_TRI_CHO", "BI_HAI_BOI", "KHANG", "CHONG_CHIU"}
                else 1,
            )
        )

    phase_active = (
        bool(has_phase_intents)
        if has_phase_intents is not None
        else bool(_detect_phase_intents(effective_query))
    )
    is_narrow_aspect_q = (
        is_relational_cross_q
        or bool(aspects_set & _NARROW_ASPECTS)
        or phase_active
        or ("cách ly" in qn)
    )
    if (
        not pruned
        and primary_entity_key
        and not pest_set
        and not mat_set
        and not is_comparison_q
        and not is_narrow_aspect_q
        and len(edge_list) <= 25
    ):
        return [
            r
            for r in edge_list
            if str(r.get("src_key") or "") == primary_entity_key
            or str(r.get("dst_key") or "") == primary_entity_key
        ]
    return pruned


_prune_hub_noise_edges = prune_hub_noise_edges


def _default_surface_match(qn: str, entity: dict[str, Any]) -> bool:
    for sf in [entity.get("ten"), entity.get("ten_chinh"), *(entity.get("cach_goi") or ())]:
        sfn = norm_vi_key(str(sf or ""))
        if len(sfn) >= 2 and re.search(rf"(?<!\w){re.escape(sfn)}(?!\w)", qn):
            return True
    return False


def _is_crop_child_variety_bao_gom(rel_obj: dict[str, Any]) -> bool:
    if str(rel_obj.get("rel_type") or "") != "BAO_GOM":
        return False
    sk_v = str(rel_obj.get("src_key") or "")
    dk_v = str(rel_obj.get("dst_key") or "")
    sl_v = set(rel_obj.get("src_labels") or [])
    dl_v = set(rel_obj.get("dst_labels") or [])
    src_is_crop = ("CayTrong" in sl_v) or sk_v.startswith(("caytrong:", "crop:"))
    dst_is_var = bool(dl_v & {"GiongCay", "PhanNhomGiong"}) or dk_v.startswith(
        ("giongcay:", "variety:", "phannhomgiong:")
    )
    return src_is_crop and dst_is_var


def _resolve_active_cross_rels(qn: str) -> frozenset[str]:
    specific: set[str] = set()
    if any(k in qn for k in ("xen canh", "trồng xen", "xen với", "cây trồng xen")):
        specific.add("XEN_CANH_VOI")
    if "luân canh" in qn:
        specific.add("LUAN_CANH_VOI")
    if "gốc ghép" in qn:
        specific.add("LAM_GOC_GHEP_CHO")
    if "chắn gió" in qn or "chan gio" in qn:
        specific.add("HO_TRO_CHAN_GIO")
    if "đối chứng" in qn or "doi chung" in qn:
        specific.add("DOI_CHUNG_VOI")
    if "kế nhiệm" in qn or "ke nhiem" in qn:
        specific.add("KE_NHIEM")
    if "thay thế" in qn:
        specific.add("THAY_THE_CHO")
    return frozenset(specific) if specific else _CROSS_CROP_REL_SET


def apply_graph_budget_and_interleave(
    *,
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    primary_focus_keys: Iterable[str],
    primary_entity_key: str,
    focus_var_keys: Iterable[str] = (),
    focus_pest_keys: Iterable[str] = (),
    focus_mat_keys: Iterable[str] = (),
    dropped_focus_keys: Iterable[str] = (),
    semantic_rel_allow: Iterable[str] | None = None,
    is_comparison_q: bool = False,
    is_relational_cross_q: bool = False,
    is_variety_list_q: bool = False,
    wants_pedigree_q: bool = False,
    pairwise_relation_ask: bool = False,
    pairwise_plant_keys: Iterable[str] = (),
    ga_ctx: dict[str, Any] | None = None,
    q_intents_ui: Iterable[str] = (),
    q_aspects_ui: Iterable[str] = (),
    qn: str = "",
    effective_query: str = "",
    has_phase_intents: bool | None = None,
    surface_match_fn: Callable[[dict[str, Any]], Any] | None = None,
    max_cmp_nodes: int = 36,
    max_edges_per_anchor: int = 14,
    max_hub_edges: int = 32,
    max_per_facet: int = 5,
) -> dict[str, Any]:
    """Apply graph pruning, per-facet hub capping, and bounded comparison interleaving."""
    focus_set = {str(k) for k in primary_focus_keys if k}
    var_set = {str(k) for k in focus_var_keys if k}
    pest_set = {str(k) for k in focus_pest_keys if k}
    mat_set = {str(k) for k in focus_mat_keys if k}
    dropped_set = {str(k) for k in dropped_focus_keys if k}
    pairwise_set = {str(k) for k in pairwise_plant_keys if k}
    allow_set = set(semantic_rel_allow) if semantic_rel_allow is not None else None
    out_entities = list(entities)
    out_relationships = list(relationships)
    parent_crop_keys_ui: set[str] = set()

    def _prune(edge_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return prune_hub_noise_edges(
            edge_list,
            semantic_rel_allow=allow_set,
            primary_entity_key=primary_entity_key,
            focus_pest_keys=pest_set,
            focus_mat_keys=mat_set,
            is_comparison_q=is_comparison_q,
            is_relational_cross_q=is_relational_cross_q,
            is_variety_list_q=is_variety_list_q,
            q_intents_ui=q_intents_ui,
            q_aspects_ui=q_aspects_ui,
            qn=qn,
            effective_query=effective_query,
            has_phase_intents=has_phase_intents,
        )

    if ga_ctx is not None:
        return {
            "entities": out_entities,
            "relationships": out_relationships,
            "graph_mode": "analytical_ranking",
            "primary_entity_key": "",
            "parent_crop_keys": parent_crop_keys_ui,
        }

    if len(focus_set) >= 2:
        graph_mode = "comparison"
        raw_cmp_rels = [
            r
            for r in out_relationships
            if (
                str(r.get("src_key") or "") in focus_set
                or str(r.get("dst_key") or "") in focus_set
            )
            and (
                wants_pedigree_q
                or r.get("rel_type") != "CO_NGUON_GOC_TU"
                or str(r.get("src_key") or "") in var_set
            )
            and (is_variety_list_q or var_set or not _is_crop_child_variety_bao_gom(r))
        ]
        if pest_set or mat_set or len(raw_cmp_rels) > 12:
            raw_cmp_rels = _prune(raw_cmp_rels)

        ordered_focus_keys = [
            *([primary_entity_key] if primary_entity_key in focus_set else []),
            *sorted(k for k in focus_set if k != primary_entity_key),
        ]
        buckets: dict[str, list[dict[str, Any]]] = {fk: [] for fk in ordered_focus_keys}
        for r in raw_cmp_rels:
            sk_r = str(r.get("src_key") or "")
            dk_r = str(r.get("dst_key") or "")
            for fk in ordered_focus_keys:
                if sk_r == fk or dk_r == fk:
                    buckets[fk].append(r)
                    break

        anchor_facet_cap = max(1, min(max_per_facet, 4))
        for fk in ordered_focus_keys:
            if len(buckets[fk]) > max_edges_per_anchor:
                buckets[fk] = _cap_open_profile_hub_edges(
                    buckets[fk],
                    fk,
                    max_per_facet=anchor_facet_cap,
                    max_total=max_edges_per_anchor,
                )

        interleaved_cmp: list[dict[str, Any]] = []
        seen_cmp_sig: set[tuple[str, str, str]] = set()
        anchor_edge_counts: dict[str, int] = {fk: 0 for fk in ordered_focus_keys}
        connected_cmp: set[str] = set(focus_set)
        max_bucket_len = max((len(b) for b in buckets.values()), default=0)

        for idx_b in range(max_bucket_len):
            for fk in ordered_focus_keys:
                b = buckets[fk]
                if idx_b >= len(b):
                    continue
                rel_item = b[idx_b]
                sk_i = str(rel_item.get("src_key") or "")
                rt_i = str(rel_item.get("rel_type") or "")
                dk_i = str(rel_item.get("dst_key") or "")
                sig = (sk_i, rt_i, dk_i)
                if sig in seen_cmp_sig:
                    continue
                touched_anchors = [a for a in ordered_focus_keys if a in {sk_i, dk_i}]
                if any(anchor_edge_counts[a] >= max_edges_per_anchor for a in touched_anchors):
                    continue
                new_nodes = {k for k in (sk_i, dk_i) if k and k not in connected_cmp}
                if new_nodes and (len(connected_cmp) + len(new_nodes)) > max_cmp_nodes:
                    continue
                seen_cmp_sig.add(sig)
                interleaved_cmp.append(rel_item)
                connected_cmp |= new_nodes
                for a in touched_anchors:
                    anchor_edge_counts[a] += 1

        out_relationships = interleaved_cmp
        out_entities = [
            e
            for e in out_entities
            if str(e.get("entity_key") or "") in focus_set
            or (
                str(e.get("entity_key") or "") in connected_cmp
                and str(e.get("entity_key") or "") not in dropped_set
                and str(e.get("label") or "") not in _NOISY_ENTITY_LABELS
                and not (
                    str(e.get("label") or "") == "GiongCay"
                    and str(e.get("entity_key") or "") not in var_set
                )
            )
        ]
        out_entities.sort(
            key=lambda e: (
                0
                if str(e.get("entity_key") or "") == primary_entity_key
                else (1 if str(e.get("entity_key") or "") in focus_set else 2),
            )
        )
        if len(out_entities) > max_cmp_nodes:
            out_entities = out_entities[:max_cmp_nodes]
            kept_cmp_keys = {str(e.get("entity_key") or "") for e in out_entities if e.get("entity_key")}
            out_relationships = [
                r
                for r in out_relationships
                if str(r.get("src_key") or "") in kept_cmp_keys
                and str(r.get("dst_key") or "") in kept_cmp_keys
            ]
        return {
            "entities": out_entities,
            "relationships": out_relationships,
            "graph_mode": graph_mode,
            "primary_entity_key": primary_entity_key,
            "parent_crop_keys": parent_crop_keys_ui,
        }

    if focus_set:
        graph_mode = "entity_focus"
        active_cross_rels = _resolve_active_cross_rels(qn)
        if var_set:
            child_frontier = set(var_set)
            for _ in range(3):
                next_frontier: set[str] = set()
                for r in out_relationships:
                    if (
                        r.get("rel_type") == "BAO_GOM"
                        and str(r.get("dst_key") or "") in child_frontier
                    ):
                        sk_p = str(r.get("src_key") or "")
                        if sk_p.startswith(("crop:", "caytrong:")):
                            parent_crop_keys_ui.add(sk_p)
                        elif (
                            sk_p.startswith(("phannhomgiong:", "giongcay:", "variety:"))
                            and sk_p not in child_frontier
                        ):
                            next_frontier.add(sk_p)
                if not next_frontier:
                    break
                child_frontier |= next_frontier

        active_mat_anchors = mat_set - {"sanphamvattu:dat"}
        filtered_rels: list[dict[str, Any]] = []
        for r in out_relationships:
            sk_r = str(r.get("src_key") or "")
            dk_r = str(r.get("dst_key") or "")
            rt_r = str(r.get("rel_type") or "")
            if (
                not wants_pedigree_q
                and rt_r == "CO_NGUON_GOC_TU"
                and sk_r not in var_set
            ):
                continue
            touches_primary = (
                sk_r in focus_set
                or dk_r in focus_set
                or (
                    bool(active_mat_anchors)
                    and (sk_r in active_mat_anchors or dk_r in active_mat_anchors)
                )
            )
            is_parent_safe = (
                sk_r in parent_crop_keys_ui
                and rt_r in _ALLOWED_PARENT_REL_TYPES
                and (
                    not dk_r.startswith(("variety:", "giongcay:"))
                    or dk_r in var_set
                )
            )
            if touches_primary:
                if is_variety_list_q and not var_set and rt_r == "CO_NGUON_GOC_TU":
                    continue
                filtered_rels.append(r)
            elif is_parent_safe and not (
                var_set and rt_r == "BAO_GOM" and dk_r not in var_set
            ):
                filtered_rels.append(r)

        if is_relational_cross_q:
            filtered_rels = [
                r
                for r in filtered_rels
                if str(r.get("rel_type") or "") in active_cross_rels
            ]
        if pairwise_relation_ask:
            filtered_rels = [
                r
                for r in filtered_rels
                if str(r.get("src_key") or "") in pairwise_set
                and str(r.get("dst_key") or "") in pairwise_set
            ]

        filtered_rels.sort(
            key=lambda r: (
                0
                if (
                    str(r.get("src_key") or "") == primary_entity_key
                    or str(r.get("dst_key") or "") == primary_entity_key
                )
                else (
                    1
                    if (
                        str(r.get("src_key") or "") in focus_set
                        or str(r.get("dst_key") or "") in focus_set
                    )
                    else 2
                ),
                0
                if r.get("rel_type")
                in {
                    "KHANG",
                    "CHONG_CHIU",
                    "BI_HAI_BOI",
                    "NHIEM",
                    "DAC_TRI_CHO",
                    "SU_DUNG_VAT_TU",
                    "CHUA_HOAT_CHAT",
                }
                else 1,
            )
        )
        filtered_rels = _prune(filtered_rels)
        if (
            not is_variety_list_q
            and not var_set
            and primary_entity_key.startswith(("caytrong:", "crop:"))
        ):
            filtered_rels = [
                r
                for r in filtered_rels
                if not (
                    str(r.get("rel_type") or "") == "BAO_GOM"
                    and str(r.get("src_key") or "") == primary_entity_key
                    and (
                        bool(set(r.get("dst_labels") or []) & {"GiongCay", "PhanNhomGiong"})
                        or str(r.get("dst_key") or "").startswith(
                            ("giongcay:", "variety:", "phannhomgiong:")
                        )
                    )
                )
            ]

        if not is_variety_list_q:
            filtered_rels = _cap_open_profile_hub_edges(
                filtered_rels,
                primary_entity_key,
                max_per_facet=max_per_facet,
                max_total=max_hub_edges,
            )

        out_relationships = filtered_rels
        connected_to_focus = set(focus_set) | parent_crop_keys_ui
        for r in out_relationships:
            connected_to_focus.add(str(r.get("src_key") or ""))
            connected_to_focus.add(str(r.get("dst_key") or ""))

        out_entities = [
            e
            for e in out_entities
            if str(e.get("entity_key") or "") not in dropped_set
            and (
                str(e.get("entity_key") or "") in focus_set
                or str(e.get("entity_key") or "") in parent_crop_keys_ui
                or (
                    str(e.get("entity_key") or "") in connected_to_focus
                    and str(e.get("label") or "") not in _NOISY_ENTITY_LABELS
                )
            )
            and not (
                str(e.get("label") or "") == "GiongCay"
                and str(e.get("entity_key") or "") not in var_set
                and not (is_variety_list_q and not var_set)
            )
            and not (
                str(e.get("label") or "") == "CayTrong"
                and str(e.get("entity_key") or "") not in (focus_set | parent_crop_keys_ui)
                and not (pest_set or mat_set)
            )
        ]
        out_entities.sort(
            key=lambda e: (
                0
                if str(e.get("entity_key") or "") == primary_entity_key
                else (
                    1
                    if str(e.get("entity_key") or "") in focus_set
                    else (2 if str(e.get("entity_key") or "") in parent_crop_keys_ui else 3)
                ),
            )
        )
        return {
            "entities": out_entities,
            "relationships": out_relationships,
            "graph_mode": graph_mode,
            "primary_entity_key": primary_entity_key,
            "parent_crop_keys": parent_crop_keys_ui,
        }

    # Unanchored fallback when no focus keys are present
    qn_eff = qn or norm_vi_key(effective_query)
    kept_unanchored: list[dict[str, Any]] = []
    for ue in out_entities:
        u_lbl = str(ue.get("label") or "")
        if u_lbl not in _UNANCHORED_DISPLAY_LABELS:
            continue
        matched = (
            surface_match_fn(ue)
            if surface_match_fn is not None
            else _default_surface_match(qn_eff, ue)
        )
        if matched:
            kept_unanchored.append(ue)
    out_entities = kept_unanchored
    kept_ek = {str(e.get("entity_key") or "") for e in out_entities if e.get("entity_key")}
    if kept_ek:
        out_relationships = [
            r
            for r in out_relationships
            if str(r.get("src_key") or "") in kept_ek
            or str(r.get("dst_key") or "") in kept_ek
        ]
        graph_mode = (
            "entity_focus"
            if primary_entity_key
            else ("analytical_ranking" if out_relationships else "empty")
        )
    else:
        out_relationships = []
        graph_mode = "empty"

    return {
        "entities": out_entities,
        "relationships": out_relationships,
        "graph_mode": graph_mode,
        "primary_entity_key": primary_entity_key,
        "parent_crop_keys": parent_crop_keys_ui,
    }


__all__ = [
    "_cap_open_profile_hub_edges",
    "_prune_hub_noise_edges",
    "apply_graph_budget_and_interleave",
    "cap_open_profile_hub_edges",
    "prune_hub_noise_edges",
]
