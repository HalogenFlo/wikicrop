"""WikiCrop-KG v6.0 — Local end-to-end GraphRAG index builder (EDC + Units + Projection + Louvain + SHACL)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx

from wikicrop_kg.canonicalize.edc_v60 import canonicalize_bundle_v60
from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.graph.projection_v60 import (
    annotate_banned_bvtv_v60,
    materialize_binary_edges_v60,
)
from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60
from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60

_GENERIC_HUB_LABELS = frozenset({"BoPhanCay", "TinhTrang", "DieuKienMoiTruong", "CongDungSanPham"})
_FERTILIZER_CUE_RE = re.compile(
    r"\b(?:phân|npk|đạm|lân|kali|vôi|urê|ure|hữu\s+cơ|chuồng|vi\s+sinh|dap|kcl|k2so4|vi\s+lượng|te\b)\b",
    re.IGNORECASE,
)
_OCR_SCRUB_RE = re.compile(
    r"(?:(?<!\d)0\s*[°ºoO]?\s*C\b|\b(?:1[4-9]0|[2-4]\d0)\s*[°ºoO]?\s*C\b|\b\d+\s*[0oO]\s*C\b)"
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_checkpoint_blocks(
    checkpoint_db: Path,
    block_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if not checkpoint_db.exists():
        return []
    conn = sqlite3.connect(str(checkpoint_db), timeout=30.0)
    try:
        rows = conn.execute(
            "SELECT block_id, page_id, result_json FROM block_extractions "
            "WHERE status = 'OK' AND result_json IS NOT NULL "
            "ORDER BY page_id, block_id"
        ).fetchall()
    finally:
        conn.close()
    blocks: list[dict[str, Any]] = []
    for block_id, page_id, result_json in rows:
        if block_ids is not None and block_id not in block_ids:
            continue
        blocks.append({
            "block_id": block_id,
            "page_id": int(page_id),
            "result": json.loads(result_json),
        })
    return blocks


def _scrub_ocr_text(text: str) -> str:
    return _OCR_SCRUB_RE.sub("[nghi lỗi OCR nhiệt độ]", text or "").strip()


def _extract_bundle_from_blocks(
    blocks: list[dict[str, Any]],
    unit_text_by_id: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    entities_by_key: dict[str, dict[str, Any]] = {}
    name_to_key: dict[tuple[str, str], str] = {}
    alias_to_key: dict[tuple[str, str], str] = {}
    facts: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    ut_map = unit_text_by_id or {}

    def _register_entity(sub_label: str, name: str, raw: dict[str, Any] | None = None) -> str:
        clean_name = str(name or "").strip()
        if not clean_name:
            return ""
        nk = norm_vi_key(clean_name)
        existing_key = name_to_key.get((sub_label, nk))
        if existing_key:
            return existing_key
        raw = raw or {}
        ek = str(raw.get("entity_key") or f"{sub_label.lower()}:{slugify_vi(clean_name)}")
        if ek not in entities_by_key:
            attrs = raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {}
            aliases = [str(a).strip() for a in (raw.get("aliases") or raw.get("cach_goi") or []) if str(a or "").strip()]
            entities_by_key[ek] = {
                "entity_key": ek,
                "sub_label": sub_label,
                "label": sub_label,
                "ten": clean_name,
                "aliases": aliases,
                "cach_goi": list(aliases),
                "vai_tro": str(raw.get("vai_tro") or attrs.get("vai_tro") or ""),
                "kingdom": str(raw.get("kingdom") or raw.get("gioi") or attrs.get("gioi") or attrs.get("kingdom") or ""),
            }
            for al in aliases:
                an = norm_vi_key(al)
                if an:
                    alias_to_key.setdefault((sub_label, an), ek)
        name_to_key[(sub_label, nk)] = ek
        return ek

    def _resolve_key(sub_label: str, name: str) -> str:
        if not name:
            return ""
        nk = norm_vi_key(name)
        if (sub_label, nk) in name_to_key:
            return name_to_key[(sub_label, nk)]
        return _register_entity(sub_label, name)

    def _lookup_existing_plant(name: str, preferred_label: str) -> str:
        nk = norm_vi_key(name)
        if not nk:
            return ""
        for lbl in dict.fromkeys((preferred_label, "GiongCay", "CayTrong", "PhanNhomGiong")):
            if lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                continue
            if (lbl, nk) in name_to_key:
                return name_to_key[(lbl, nk)]
            if (lbl, nk) in alias_to_key:
                return alias_to_key[(lbl, nk)]
        return ""

    def _resolve_material_key(name: str) -> tuple[str, str] | None:
        clean = str(name or "").strip()
        nk = norm_vi_key(clean)
        if not nk:
            return None
        if ("HoatChatDuongChat", nk) in name_to_key:
            return ("HoatChatDuongChat", name_to_key[("HoatChatDuongChat", nk)])
        if ("HoatChatDuongChat", nk) in alias_to_key:
            return ("HoatChatDuongChat", alias_to_key[("HoatChatDuongChat", nk)])
        # Never turn an already-known crop/variety into a fake SanPhamVatTu node (e.g. seed/rootstock/intercrop)
        if any((lbl, nk) in name_to_key for lbl in ("CayTrong", "GiongCay", "PhanNhomGiong")):
            return None
        return ("SanPhamVatTu", _resolve_key("SanPhamVatTu", clean))

    def _resolve_ev_offsets(ev_list: list[Any], fallback_quote: str = "") -> tuple[str, int, int, str]:
        ev0 = ev_list[0] if ev_list and isinstance(ev_list[0], dict) else {}
        quote = str(fallback_quote or ev0.get("quote") or "").strip()
        uid = str(ev0.get("unit_id") or ev0.get("chunk_id") or "")
        if ev0.get("char_start") is not None and ev0.get("char_end") is not None:
            cs, ce = int(ev0["char_start"]), int(ev0["char_end"])
            if ce > cs:
                return quote, cs, ce, uid
        src_txt = ut_map.get(uid, "")
        if quote and src_txt:
            pos = src_txt.find(quote)
            if pos >= 0:
                return quote, pos, pos + len(quote), uid
        return quote, 0, len(quote), uid

    # Pass 1: Inventory all explicitly extracted entities across every block
    block_local_id_maps: dict[str, dict[str, tuple[str, str, str]]] = {}
    for blk in blocks:
        block_id = blk["block_id"]
        res = blk["result"]
        if not isinstance(res, dict):
            continue
        local_id_map: dict[str, tuple[str, str, str]] = {}
        for ent in res.get("entities") or []:
            if not isinstance(ent, dict):
                continue
            sl = str(ent.get("sub_label") or ent.get("label") or "CayTrong")
            ten = str(ent.get("ten") or ent.get("canonical_name") or "").strip()
            if ten:
                ek = _register_entity(sl, ten, ent)
                lid = str(ent.get("local_id") or "").strip()
                if lid:
                    local_id_map[lid] = (ek, sl, ten)
        block_local_id_maps[block_id] = local_id_map

    # Pass 2: Extract facts & relations using strict reference resolution (zero blind entity invention!)
    for blk in blocks:
        block_id = blk["block_id"]
        res = blk["result"]
        if not isinstance(res, dict):
            continue
        local_id_map = block_local_id_maps.get(block_id, {})

        for idx, obs in enumerate(res.get("trait_observations") or []):
            if not isinstance(obs, dict):
                continue
            subj_lid = str(obs.get("subject_local_id") or "").strip()
            if subj_lid and subj_lid in local_id_map:
                subj_key, subj_label, subj_name = local_id_map[subj_lid]
            else:
                subj_name = str(obs.get("subject_name") or "").strip()
                subj_label = str(obs.get("subject_label") or "CayTrong")
                subj_key = str(obs.get("subject_key") or _resolve_key(subj_label, subj_name))
            attr_canon = str(obs.get("attribute_canonical") or obs.get("trait_name") or "").strip()
            trait_key = _register_entity("TinhTrang", attr_canon) if attr_canon else ""
            ev_list = list(obs.get("evidence") or [])
            quote, c_start, c_end, uid = _resolve_ev_offsets(ev_list, str(obs.get("quote") or ""))
            baseline_name = str(obs.get("baseline_subject_name") or "").strip()
            baseline_key = str(obs.get("baseline_subject_key") or "")
            if baseline_name and not baseline_key:
                # Only link baseline_subject_key to an EXISTING plant entity; never invent fake CayTrong (e.g. thịt/sữa bò)
                baseline_key = _lookup_existing_plant(baseline_name, subj_label)
            obs_stage_name = str(obs.get("stage_name") or "").strip()
            obs_stage_key = _resolve_key("GiaiDoanSinhTruong", obs_stage_name) if obs_stage_name else ""
            obs_part_name = str(obs.get("qualifier_part") or "").strip()
            obs_part_key = _resolve_key("BoPhanCay", obs_part_name) if obs_part_name else ""
            obs_cond_keys = list(dict.fromkeys(
                _resolve_key("DieuKienMoiTruong", str(c).strip())
                for c in (obs.get("condition_names") or [])
                if str(c or "").strip()
            ))
            obs_loc_keys = list(dict.fromkeys(
                _resolve_key("DiaDanh", str(loc).strip())
                for loc in (obs.get("location_names") or [])
                if str(loc or "").strip()
            ))
            fact = {
                "fact_id": str(obs.get("fact_id") or f"obs:{block_id}:{idx}"),
                "fact_type": "QuanSatTinhTrang",
                "page_id": blk["page_id"],
                "subject_key": subj_key,
                "subject_label": subj_label,
                "subject_name": subj_name,
                "trait_key": trait_key,
                "baseline_subject_key": baseline_key,
                "baseline_subject_name": baseline_name,
                "comparison_type": str(obs.get("comparison_type") or "absolute"),
                "attribute_canonical": attr_canon,
                "trait_name": attr_canon,
                "qualifier_part": obs_part_name,
                "part_key": obs_part_key,
                "qualifier_context": str(obs.get("qualifier_context") or ""),
                "stage_name": obs_stage_name,
                "stage_key": obs_stage_key,
                "season": str(obs.get("season") or ""),
                "condition_keys": obs_cond_keys,
                "location_keys": obs_loc_keys,
                "raw_value": str(obs.get("raw_value") or ""),
                "unit_raw": str(obs.get("unit_raw") or ""),
                "gia_tri_min": obs.get("gia_tri_min"),
                "gia_tri_max": obs.get("gia_tri_max"),
                "avoid_materials": list(obs.get("avoid_materials") or []),
                "quote": quote,
                "char_start": c_start,
                "char_end": c_end,
                "unit_id": uid,
                "evidence": [{"unit_id": uid, "quote": quote, "char_start": c_start, "char_end": c_end}] if quote else [],
            }
            facts.append(normalize_observation_unit_v60(fact))

        for idx, pg in enumerate(res.get("pesticide_guidances") or []):
            if not isinstance(pg, dict):
                continue
            subj_lid = str(pg.get("subject_local_id") or "").strip()
            if subj_lid and subj_lid in local_id_map:
                subj_key, subj_label, subj_name = local_id_map[subj_lid]
            else:
                subj_name = str(pg.get("subject_name") or "").strip()
                subj_label = str(pg.get("subject_label") or "CayTrong")
                subj_key = str(pg.get("subject_key") or _resolve_key(subj_label, subj_name))
            pest_names = [str(x).strip() for x in (pg.get("target_pest_names") or pg.get("target_pests") or []) if str(x or "").strip()]
            prod_names = [str(x).strip() for x in (pg.get("product_names") or []) if str(x or "").strip()]
            act_names = [str(x).strip() for x in (pg.get("active_ingredient_names") or []) if str(x or "").strip()]
            ev_list = list(pg.get("evidence") or [])
            quote, c_start, c_end, uid = _resolve_ev_offsets(ev_list, str(pg.get("quote") or ""))
            pg_prod_keys: list[str] = []
            pg_act_keys: list[str] = [_resolve_key("HoatChatDuongChat", n) for n in act_names]
            for pn in prod_names:
                resolved_m = _resolve_material_key(pn)
                if resolved_m is None:
                    continue
                m_lbl, m_key = resolved_m
                if m_lbl == "HoatChatDuongChat":
                    pg_act_keys.append(m_key)
                else:
                    pg_prod_keys.append(m_key)
            pg_prod_keys = list(dict.fromkeys(pg_prod_keys))
            pg_act_keys = list(dict.fromkeys(pg_act_keys))
            all_mats = list(dict.fromkeys(prod_names + act_names + list(pg.get("materials") or [])))
            dosage_txt = str(pg.get("dosage_text") or "")
            timing_txt = str(pg.get("timing_text") or "")
            summary_txt = str(pg.get("summary") or dosage_txt or "")
            if not pest_names:
                # Reclassify pest-less guidance honestly as BuocCanhTac (never pollute HuongDanDacTri with fertilizers)
                is_fert = bool(_FERTILIZER_CUE_RE.search(" ".join([*all_mats, summary_txt, quote])))
                facts.append({
                    "fact_id": str(pg.get("fact_id") or f"pg:{block_id}:{idx}"),
                    "fact_type": "BuocCanhTac",
                    "page_id": blk["page_id"],
                    "subject_key": subj_key,
                    "subject_label": subj_label,
                    "subject_name": subj_name,
                    "phase": "bon_phan" if is_fert else "phong_tru",
                    "generic_untargeted": not is_fert,
                    "stage_name": timing_txt,
                    "stage_key": _resolve_key("GiaiDoanSinhTruong", timing_txt) if timing_txt and len(timing_txt) <= 40 else "",
                    "condition_keys": [],
                    "location_keys": [],
                    "product_keys": pg_prod_keys,
                    "active_ingredient_keys": pg_act_keys,
                    "materials": all_mats,
                    "avoid_materials": list(pg.get("avoid_materials") or pg.get("avoid_input_names") or []),
                    "avoid_material_keys": [],
                    "summary": summary_txt or quote,
                    "dosage_text": dosage_txt,
                    "timing_text": timing_txt,
                    "quote": quote,
                    "char_start": c_start,
                    "char_end": c_end,
                    "unit_id": uid,
                    "evidence": [{"unit_id": uid, "quote": quote, "char_start": c_start, "char_end": c_end}] if quote else [],
                })
            else:
                facts.append({
                    "fact_id": str(pg.get("fact_id") or f"pg:{block_id}:{idx}"),
                    "fact_type": "HuongDanDacTri",
                    "page_id": blk["page_id"],
                    "subject_key": subj_key,
                    "subject_label": subj_label,
                    "subject_name": subj_name,
                    "target_pest_keys": [_resolve_key("SauBenh", n) for n in pest_names],
                    "product_keys": pg_prod_keys,
                    "active_ingredient_keys": pg_act_keys,
                    "materials": all_mats,
                    "avoid_materials": list(pg.get("avoid_materials") or pg.get("avoid_input_names") or []),
                    "summary": summary_txt,
                    "dosage_text": dosage_txt,
                    "timing_text": timing_txt,
                    "contraindication_text": str(pg.get("contraindication_text") or ""),
                    "quote": quote,
                    "char_start": c_start,
                    "char_end": c_end,
                    "unit_id": uid,
                    "evidence": [{"unit_id": uid, "quote": quote, "char_start": c_start, "char_end": c_end}] if quote else [],
                })

        for idx, step in enumerate(res.get("cultivation_steps") or []):
            if not isinstance(step, dict):
                continue
            subj_lid = str(step.get("subject_local_id") or "").strip()
            if subj_lid and subj_lid in local_id_map:
                subj_key, subj_label, subj_name = local_id_map[subj_lid]
            else:
                subj_name = str(step.get("subject_name") or "").strip()
                subj_label = str(step.get("subject_label") or "CayTrong")
                subj_key = str(step.get("subject_key") or _resolve_key(subj_label, subj_name))
            prod_names = [str(x).strip() for x in (step.get("product_names") or step.get("input_names") or []) if str(x or "").strip()]
            act_names = [str(x).strip() for x in (step.get("active_ingredient_names") or []) if str(x or "").strip()]
            ev_list = list(step.get("evidence") or [])
            quote, c_start, c_end, uid = _resolve_ev_offsets(ev_list, str(step.get("quote") or ""))
            step_stage_name = str(step.get("stage_name") or "").strip()
            step_stage_key = _resolve_key("GiaiDoanSinhTruong", step_stage_name) if step_stage_name else ""
            step_cond_keys = list(dict.fromkeys(
                _resolve_key("DieuKienMoiTruong", str(c).strip())
                for c in (step.get("condition_names") or [])
                if str(c or "").strip()
            ))
            step_loc_keys = list(dict.fromkeys(
                _resolve_key("DiaDanh", str(loc).strip())
                for loc in (step.get("location_names") or [])
                if str(loc or "").strip()
            ))
            st_prod_keys: list[str] = []
            st_act_keys: list[str] = [_resolve_key("HoatChatDuongChat", n) for n in act_names]
            for pn in prod_names:
                resolved_m = _resolve_material_key(pn)
                if resolved_m is None:
                    continue
                m_lbl, m_key = resolved_m
                if m_lbl == "HoatChatDuongChat":
                    st_act_keys.append(m_key)
                else:
                    st_prod_keys.append(m_key)
            avoid_names = [
                str(am).strip()
                for am in (step.get("avoid_materials") or step.get("avoid_input_names") or [])
                if str(am or "").strip()
            ]
            avoid_mat_keys: list[str] = []
            for am in avoid_names:
                resolved_am = _resolve_material_key(am)
                if resolved_am is not None:
                    avoid_mat_keys.append(resolved_am[1])
            facts.append({
                "fact_id": str(step.get("fact_id") or f"step:{block_id}:{idx}"),
                "fact_type": "BuocCanhTac",
                "page_id": blk["page_id"],
                "subject_key": subj_key,
                "subject_label": subj_label,
                "subject_name": subj_name,
                "phase": str(step.get("phase") or ""),
                "stage_name": step_stage_name,
                "stage_key": step_stage_key,
                "condition_keys": step_cond_keys,
                "location_keys": step_loc_keys,
                "product_keys": list(dict.fromkeys(st_prod_keys)),
                "active_ingredient_keys": list(dict.fromkeys(st_act_keys)),
                "materials": list(dict.fromkeys(prod_names + act_names)),
                "avoid_materials": avoid_names,
                "avoid_material_keys": list(dict.fromkeys(avoid_mat_keys)),
                "summary": str(step.get("summary") or step.get("action") or ""),
                "quote": quote,
                "char_start": c_start,
                "char_end": c_end,
                "unit_id": uid,
                "evidence": [{"unit_id": uid, "quote": quote, "char_start": c_start, "char_end": c_end}] if quote else [],
            })

        for rel in (res.get("direct_relations") or res.get("relationships") or []):
            if not isinstance(rel, dict):
                continue
            s_lid = str(rel.get("source_local_id") or "").strip()
            t_lid = str(rel.get("target_local_id") or "").strip()
            if s_lid and s_lid in local_id_map:
                src_key, src_label, _ = local_id_map[s_lid]
            else:
                src_label = str(rel.get("src_label") or "CayTrong")
                src_name = str(rel.get("src_name") or "").strip()
                src_key = str(rel.get("src_key") or _resolve_key(src_label, src_name))
            if t_lid and t_lid in local_id_map:
                dst_key, dst_label, _ = local_id_map[t_lid]
            else:
                dst_label = str(rel.get("dst_label") or "CayTrong")
                dst_name = str(rel.get("dst_name") or "").strip()
                dst_key = str(rel.get("dst_key") or _resolve_key(dst_label, dst_name))
            if not src_key or not dst_key:
                continue
            ev_list = list(rel.get("evidence") or [])
            quote, c_start, c_end, uid = _resolve_ev_offsets(ev_list, str(rel.get("quote") or ""))
            if not quote:
                continue
            relationships.append({
                "rel_type": str(rel.get("rel_type") or ""),
                "src_key": src_key,
                "dst_key": dst_key,
                "src_label": src_label,
                "dst_label": dst_label,
                "qualifier_text": str(rel.get("qualifier_text") or ""),
                "quote": quote,
                "char_start": c_start,
                "char_end": c_end,
                "unit_id": uid,
                "provenance": str(rel.get("provenance") or "extract_v60"),
            })

    return list(entities_by_key.values()), facts, relationships


def build_communities_v60(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build hierarchical Louvain communities (L0, L1) downweighting generic hubs."""
    ent_map = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    g = nx.Graph()

    deg_counter: Counter[str] = Counter()
    for rel in relationships:
        s = str(rel.get("src_key") or "")
        d = str(rel.get("dst_key") or "")
        if s in ent_map and d in ent_map and s != d and s != "taxon:plantae" and d != "taxon:plantae":
            deg_counter[s] += 1
            deg_counter[d] += 1

    for ek in deg_counter:
        ent = ent_map[ek]
        g.add_node(ek, label=str(ent.get("sub_label") or ent.get("label") or ""), ten=str(ent.get("ten") or ek))

    for rel in relationships:
        s = str(rel.get("src_key") or "")
        d = str(rel.get("dst_key") or "")
        if s not in g or d not in g or s == d:
            continue
        s_lbl = str(g.nodes[s].get("label") or "")
        d_lbl = str(g.nodes[d].get("label") or "")
        weight = 1.0
        if s_lbl in _GENERIC_HUB_LABELS or d_lbl in _GENERIC_HUB_LABELS:
            weight *= 0.25
        max_deg = max(deg_counter[s], deg_counter[d], 1)
        if max_deg > 20:
            weight *= 20.0 / float(max_deg)
        if g.has_edge(s, d):
            g[s][d]["weight"] += weight
        else:
            g.add_edge(s, d, weight=weight)

    if g.number_of_nodes() == 0:
        return []

    l1_comms = [s for s in nx.community.louvain_communities(g, weight="weight", resolution=0.5, seed=42) if len(s) >= 2]
    l0_comms = [s for s in nx.community.louvain_communities(g, weight="weight", resolution=1.0, seed=42) if len(s) >= 2]

    node_to_l1: dict[str, str] = {}
    communities: list[dict[str, Any]] = []
    for idx, nodes in enumerate(sorted(l1_comms, key=lambda s: -len(s))):
        ck = f"comm:L1:{idx:03d}"
        for n in nodes:
            node_to_l1[n] = ck
        top_names = [str(ent_map[n].get("ten") or n) for n in sorted(nodes, key=lambda k: -deg_counter[k])[:8]]
        communities.append({
            "community_key": ck,
            "level": 1,
            "parent_community_key": "",
            "tieu_de": _scrub_ocr_text(f"Cộng đồng L1: {', '.join(top_names[:3])}"),
            "tom_tat": _scrub_ocr_text(f"Bao gồm {len(nodes)} nút liên kết quanh: {', '.join(top_names)}."),
            "member_keys": sorted(nodes),
        })

    for idx, nodes in enumerate(sorted(l0_comms, key=lambda s: -len(s))):
        ck = f"comm:L0:{idx:03d}"
        parent_votes = Counter(node_to_l1[n] for n in nodes if n in node_to_l1)
        parent_key = parent_votes.most_common(1)[0][0] if parent_votes else ""
        top_names = [str(ent_map[n].get("ten") or n) for n in sorted(nodes, key=lambda k: -deg_counter[k])[:8]]
        communities.append({
            "community_key": ck,
            "level": 0,
            "parent_community_key": parent_key,
            "tieu_de": _scrub_ocr_text(f"Cộng đồng L0: {', '.join(top_names[:3])}"),
            "tom_tat": _scrub_ocr_text(f"Bao gồm {len(nodes)} nút liên kết quanh: {', '.join(top_names)}."),
            "member_keys": sorted(nodes),
        })

    return communities


_BANNED_PAIR_RE = re.compile(r"^([^()]+?)(?:\s*\(([^()]+)\))?$")
_PARTIAL_RESIST_RE = re.compile(
    r"(?:kháng\s+vừa|kháng\s+trung\s+bình|nhiễm\s+nhẹ|tương\s+đối|chống\s+chịu|hơi\s+nhiễm|ít\s+nhiễm|\bkhá\b)",
    re.IGNORECASE,
)


def _materialize_banned_actives_v60(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> tuple[int, int]:
    """Ensure every banned BVTV active ingredient is a real HoatChatDuongChat node linked via CHUA_HOAT_CHAT."""
    ent_by_key: dict[str, dict[str, Any]] = {
        str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")
    }
    act_key_by_norm: dict[str, str] = {}
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "HoatChatDuongChat":
            continue
        ek = str(e.get("entity_key") or "")
        for nm in [e.get("ten"), *list(e.get("aliases") or []), *list(e.get("cach_goi") or [])]:
            nk = norm_vi_key(str(nm or ""))
            if nk and ek:
                act_key_by_norm.setdefault(nk, ek)

    seen_chua: set[tuple[str, str]] = {
        (str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
        if str(r.get("rel_type") or "") == "CHUA_HOAT_CHAT"
    }
    added_entities = 0
    added_edges = 0

    for fact in facts:
        banned_list = fact.get("banned_materials") or []
        if not banned_list:
            continue
        if fact.get("fact_type") not in {"HuongDanDacTri", "BuocCanhTac"}:
            continue
        quote = str(fact.get("quote") or "").strip()
        if not quote and isinstance(fact.get("evidence"), list) and fact["evidence"]:
            quote = str(fact["evidence"][0].get("quote") or "").strip()
        uid = str(fact.get("unit_id") or "")
        if not uid and isinstance(fact.get("evidence"), list) and fact["evidence"]:
            uid = str(fact["evidence"][0].get("unit_id") or "")
        cs = int(fact.get("char_start") or 0)
        ce = int(fact.get("char_end") or len(quote))
        fact_id = str(fact.get("fact_id") or "")

        act_keys = list(fact.get("active_ingredient_keys") or [])
        prod_keys = list(fact.get("product_keys") or [])

        for raw_bm in banned_list:
            bm_s = str(raw_bm or "").strip()
            m = _BANNED_PAIR_RE.match(bm_s)
            if not m:
                continue
            active_name = m.group(1).strip()
            trade_name = (m.group(2) or "").strip()
            if not active_name:
                continue
            act_norm = norm_vi_key(active_name)
            act_key = act_key_by_norm.get(act_norm)
            if not act_key:
                act_key = f"hoatchatduongchat:{slugify_vi(active_name)}"
                if act_key not in ent_by_key:
                    new_ent = {
                        "entity_key": act_key,
                        "sub_label": "HoatChatDuongChat",
                        "label": "HoatChatDuongChat",
                        "ten": active_name,
                        "aliases": [],
                        "cach_goi": [],
                        "vai_tro": "hoat_chat_cam_vn",
                        "kingdom": "",
                        "regulatory_status": "banned_or_withdrawn_vn",
                    }
                    entities.append(new_ent)
                    ent_by_key[act_key] = new_ent
                    added_entities += 1
                act_key_by_norm[act_norm] = act_key
            else:
                ent_by_key[act_key]["regulatory_status"] = "banned_or_withdrawn_vn"

            if act_key not in act_keys:
                act_keys.append(act_key)

            if trade_name and quote:
                tn_norm = norm_vi_key(trade_name)
                for pk in prod_keys:
                    p_ent = ent_by_key.get(str(pk))
                    if not p_ent or str(p_ent.get("sub_label") or p_ent.get("label") or "") != "SanPhamVatTu":
                        continue
                    p_norm = norm_vi_key(str(p_ent.get("ten") or ""))
                    p_aliases_n = [norm_vi_key(str(a or "")) for a in (p_ent.get("aliases") or [])]
                    if tn_norm in p_norm or any(tn_norm in an for an in p_aliases_n):
                        sig = (str(pk), act_key)
                        if sig not in seen_chua:
                            seen_chua.add(sig)
                            relationships.append({
                                "rel_type": "CHUA_HOAT_CHAT",
                                "src_key": str(pk),
                                "dst_key": act_key,
                                "src_label": "SanPhamVatTu",
                                "dst_label": "HoatChatDuongChat",
                                "quote": quote,
                                "char_start": cs,
                                "char_end": ce,
                                "unit_id": uid,
                                "fact_id": fact_id,
                                "provenance": "banned_bvtv_active_v64",
                                "props": {
                                    "provenance": "banned_bvtv_active_v64",
                                    "fact_id": fact_id,
                                    "unit_id": uid,
                                    "quote": quote,
                                    "char_start": cs,
                                    "char_end": ce,
                                },
                            })
                            added_edges += 1
        fact["active_ingredient_keys"] = list(dict.fromkeys(act_keys))

    return added_entities, added_edges


def _annotate_dual_resistance_v60(relationships: list[dict[str, Any]]) -> int:
    """Annotate KHANG edges that co-occur with BI_HAI_BOI on the same (host, pest) pair."""
    bi_hai_pairs: set[tuple[str, str]] = {
        (str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
        if str(r.get("rel_type") or "") == "BI_HAI_BOI"
    }
    annotated = 0
    for rel in relationships:
        if str(rel.get("rel_type") or "") != "KHANG":
            continue
        pair = (str(rel.get("src_key") or ""), str(rel.get("dst_key") or ""))
        if pair in bi_hai_pairs:
            quote = str(rel.get("quote") or "")
            level = "moderate_or_partial" if _PARTIAL_RESIST_RE.search(quote) else "documented_alongside_pest"
            rel["resistance_level"] = level
            if isinstance(rel.get("props"), dict):
                rel["props"]["resistance_level"] = level
            annotated += 1
    return annotated


def build_v60_index(
    *,
    stage1_dir: Path | str = "data/stage1_v60",
    checkpoint_db: Path | str = "data/checkpoints_v60.sqlite",
    out_dir: Path | str = "data/graphrag_index_v60",
    block_ids: set[str] | None = None,
    run_id: str = "wikicrop-run-v6.0",
) -> dict[str, Any]:
    """Build WikiCrop-KG v6.0 index directory end-to-end (pilot or full corpus)."""
    s1 = Path(stage1_dir)
    ckpt = Path(checkpoint_db)
    out = Path(out_dir)

    text_units = _read_jsonl(s1 / "text_units.jsonl")
    unit_text_by_id = {str(u.get("unit_id") or ""): str(u.get("clean_text") or "") for u in text_units}
    blocks = _load_checkpoint_blocks(ckpt, block_ids=block_ids)

    raw_entities, raw_facts, raw_rels = _extract_bundle_from_blocks(blocks, unit_text_by_id=unit_text_by_id)
    canon = canonicalize_bundle_v60(raw_entities, raw_facts, raw_rels)
    entities = canon["entities"]
    facts = annotate_banned_bvtv_v60(canon["observations"])
    relationships = list(canon["relationships"])
    banned_actives_added, banned_chua_added = _materialize_banned_actives_v60(entities, facts, relationships)
    relationships = materialize_binary_edges_v60(facts, relationships, entities=entities)
    dual_resistance_annotated = _annotate_dual_resistance_v60(relationships)

    # Prune only truly unreferenced degree-0 entities (never fabricate edges for standalone mentions)
    referenced_keys: set[str] = set()
    for rel in relationships:
        if rel.get("src_key"):
            referenced_keys.add(str(rel["src_key"]))
        if rel.get("dst_key"):
            referenced_keys.add(str(rel["dst_key"]))
    for fact in facts:
        for sk_field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if fact.get(sk_field):
                referenced_keys.add(str(fact[sk_field]))
        for lk_field in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "concept_keys",
        ):
            for k in fact.get(lk_field) or []:
                if k:
                    referenced_keys.add(str(k))
    pre_prune_count = len(entities)
    entities = [e for e in entities if str(e.get("entity_key") or "") in referenced_keys]
    pruned_orphan_entities = pre_prune_count - len(entities)

    communities = build_communities_v60(entities, relationships)
    shacl = validate_graph_shacl_v60(entities, facts, relationships, communities)

    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "entities.jsonl", entities)
    _write_jsonl(out / "facts.jsonl", facts)
    _write_jsonl(out / "relationships.jsonl", relationships)
    _write_jsonl(out / "communities.jsonl", communities)
    _write_jsonl(out / "text_units.jsonl", text_units)

    manifest: dict[str, Any] = {
        "schema_version": "wikicrop-v6.0-graphrag",
        "run_id": run_id,
        "PhienChay": {
            "run_id": run_id,
            "schema_version": "wikicrop-v6.0-graphrag",
            "status": "completed",
            "block_count": len(blocks),
        },
        "counts": {
            "text_units": len(text_units),
            "entities": len(entities),
            "facts": len(facts),
            "relationships": len(relationships),
            "communities": len(communities),
            "conflicts": int(canon["conflict_count"]),
            "non_plant_taxa": len(canon["non_plant_taxa"]),
        },
        "shacl": {
            "passed": bool(shacl["passed"]),
            "violation_count": len(shacl["violations"]),
        },
        "reliability_metrics": {
            "ctcr": canon.get("ctcr", 0.0),
            "contaminated_variety_count": canon.get("contaminated_variety_count", 0),
            "pcr_facts": canon.get("pcr_facts", 1.0),
            "pcr_rels": canon.get("pcr_rels", 1.0),
            "orphan_merged_count": canon.get("orphan_merged_count", 0),
            "cross_label_merged_count": canon.get("cross_label_merged_count", 0),
            "pruned_orphan_entities": pruned_orphan_entities,
            "duplicate_crop_prefix_clusters": canon.get("duplicate_crop_prefix_clusters", 0),
            "duplicate_variety_prefix_clusters": canon.get("duplicate_variety_prefix_clusters", 0),
            "remaining_code_sharing_clusters": canon.get("remaining_code_sharing_clusters", 0),
            "banned_actives_added": banned_actives_added,
            "banned_chua_edges_added": banned_chua_added,
            "dual_resistance_annotated": dual_resistance_annotated,
        },
    }
    with (out / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    return {"manifest": manifest, "shacl": shacl}


def export_embeddings_v60(
    index_dir: Path | str = "data/graphrag_index_v60",
    *,
    reuse_index_dir: Path | str = "data/graphrag_index_v57",
    batch_size: int = 32,
    device: str = "cpu",
    model_name: str = "intfloat/multilingual-e5-small",
) -> dict[str, Any]:
    """Sinh `embeddings.npz` (384-d `multilingual-e5-small`) tương thích `LocalGraphRAGIndex`, tái sử dụng vector cũ qua `clean_text` khớp chính xác."""
    import numpy as np

    from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder

    idx_path = Path(index_dir)
    reuse_path = Path(reuse_index_dir)
    units = _read_jsonl(idx_path / "text_units.jsonl")
    comms = _read_jsonl(idx_path / "communities.jsonl")

    # Cache vector E5 cũ nếu clean_text không thay đổi
    cached_unit_vecs: dict[str, np.ndarray] = {}
    if (reuse_path / "embeddings.npz").is_file() and (reuse_path / "text_units.jsonl").is_file():
        old_npz = np.load(reuse_path / "embeddings.npz", allow_pickle=True)
        old_ids = [str(x) for x in old_npz["unit_ids"].tolist()]
        old_vecs = np.asarray(old_npz["unit_embeddings"], dtype=np.float32)
        old_id_to_vec = dict(zip(old_ids, old_vecs, strict=False))
        for row in _read_jsonl(reuse_path / "text_units.jsonl"):
            uid = str(row.get("unit_id") or "")
            txt = str(row.get("clean_text") or "")
            if uid in old_id_to_vec and txt:
                cached_unit_vecs[f"{uid}::{txt}"] = old_id_to_vec[uid]

    unit_ids = [str(u.get("unit_id") or "") for u in units]
    unit_vecs: list[np.ndarray | None] = [None] * len(units)
    miss_indices: list[int] = []
    miss_texts: list[str] = []
    reused = 0
    for i, u in enumerate(units):
        uid = unit_ids[i]
        txt = str(u.get("clean_text") or "")
        hit = cached_unit_vecs.get(f"{uid}::{txt}")
        if hit is not None:
            unit_vecs[i] = hit
            reused += 1
        else:
            miss_indices.append(i)
            miss_texts.append(txt or " ")

    embedder: LocalTransformersEmbedder | None = None
    backend_used = "cached:v57"
    if miss_texts or comms:
        embedder = LocalTransformersEmbedder(model_name, local_files_only=True, device=device)
        backend_used = f"transformers:{model_name}"

    if miss_texts:
        assert embedder is not None
        computed = embedder.embed_passages(miss_texts, batch_size=batch_size)
        for pos, vec in zip(miss_indices, computed, strict=True):
            unit_vecs[pos] = np.asarray(vec, dtype=np.float32)

    dim = int(embedder.dim) if embedder is not None else 384
    unit_mat = np.vstack([v if v is not None else np.zeros(dim, dtype=np.float32) for v in unit_vecs]).astype(np.float32)

    comm_keys = [str(c.get("community_key") or "") for c in comms]
    if comms:
        assert embedder is not None
        comm_texts = [f"{c.get('tieu_de', '')}\n{c.get('tom_tat', '')}".strip() or " " for c in comms]
        comm_mat_list = embedder.embed_passages(comm_texts, batch_size=batch_size)
        comm_mat = np.asarray(comm_mat_list, dtype=np.float32)
    else:
        comm_mat = np.zeros((0, unit_mat.shape[1] if unit_mat.ndim == 2 else dim), dtype=np.float32)

    out_npz = idx_path / "embeddings.npz"
    np.savez_compressed(
        out_npz,
        unit_embeddings=unit_mat,
        unit_ids=np.asarray(unit_ids),
        community_embeddings=comm_mat,
        community_keys=np.asarray(comm_keys),
    )

    manifest_path = idx_path / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["embeddings"] = {
            "backend": backend_used,
            "dim": int(unit_mat.shape[1]),
            "unit_count": len(unit_ids),
            "reused_units": reused,
            "recomputed_units": len(miss_texts),
            "community_count": len(comm_keys),
            "device": device,
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "out_npz": str(out_npz),
        "unit_shape": list(unit_mat.shape),
        "community_shape": list(comm_mat.shape),
        "reused_units": reused,
        "recomputed_units": len(miss_texts),
        "backend": backend_used,
        "device": device,
    }
