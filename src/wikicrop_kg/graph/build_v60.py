"""WikiCrop-KG v6.0 — Local end-to-end GraphRAG index builder (EDC + Units + Projection + Louvain + SHACL)."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx

from wikicrop_kg.canonicalize.edc_v60 import (
    _is_blocked_pair,
    _norm_ortho,
    canonicalize_bundle_v60,
)
from wikicrop_kg.canonicalize.trait_families import assign_trait_family
from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank
from wikicrop_kg.graph.projection_v60 import (
    annotate_banned_bvtv_v60,
    materialize_binary_edges_v60,
)
from wikicrop_kg.ingest.stage1_v60 import fix_broken_order_from_family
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
    key_to_ortho: dict[str, str] = {}
    name_to_key: dict[tuple[str, str], str] = {}
    alias_to_key: dict[tuple[str, str], str] = {}
    facts: list[dict[str, Any]] = []
    relationships: list[dict[str, Any]] = []
    ut_map = unit_text_by_id or {}

    def _safe_entity_key(sub_label: str, clean_name: str, explicit_key: str = "") -> str:
        ortho = _norm_ortho(clean_name)
        base_ek = explicit_key or f"{sub_label.lower()}:{slugify_vi(clean_name)}"
        if base_ek not in entities_by_key:
            key_to_ortho[base_ek] = ortho
            return base_ek
        existing_ortho = key_to_ortho.get(base_ek, "")
        if existing_ortho == ortho:
            return base_ek
        digest = hashlib.sha256(ortho.encode("utf-8")).hexdigest()[:4]
        disambig_ek = f"{base_ek}_{digest}"
        key_to_ortho[disambig_ek] = ortho
        return disambig_ek

    def _merge_entity_meta(ent: dict[str, Any], sub_label: str, raw: dict[str, Any]) -> None:
        if not raw:
            return
        attrs = raw.get("attributes") if isinstance(raw.get("attributes"), dict) else {}
        existing_aliases = list(ent.get("aliases") or [])
        seen_a = {norm_vi_key(str(ent.get("ten") or ""))} | {norm_vi_key(a) for a in existing_aliases}
        for raw_a in (raw.get("aliases") or raw.get("cach_goi") or []):
            sa = str(raw_a or "").strip()
            na = norm_vi_key(sa)
            if sa and na and na not in seen_a:
                seen_a.add(na)
                existing_aliases.append(sa)
                alias_to_key.setdefault((sub_label, na), ent["entity_key"])
        ent["aliases"] = existing_aliases
        ent["cach_goi"] = list(existing_aliases)
        for attr_k, src_keys in (
            ("vai_tro", ("vai_tro",)),
            ("kingdom", ("kingdom", "gioi")),
            ("rank", ("rank", "bac", "bac_phan_loai")),
            ("loai_giong", ("loai_giong",)),
            ("nam_cong_nhan", ("nam_cong_nhan",)),
            ("ten_khoa_hoc", ("ten_khoa_hoc",)),
            ("plantdb_id", ("plantdb_id",)),
        ):
            if not ent.get(attr_k):
                for sk in src_keys:
                    val = raw.get(sk) or attrs.get(sk)
                    if val:
                        ent[attr_k] = str(val).strip()
                        break

    def _register_entity(sub_label: str, name: str, raw: dict[str, Any] | None = None) -> str:
        clean_name = str(name or "").strip()
        if not clean_name:
            return ""
        nk = _norm_ortho(clean_name)
        existing_key = name_to_key.get((sub_label, nk))
        if existing_key:
            if raw and existing_key in entities_by_key:
                _merge_entity_meta(entities_by_key[existing_key], sub_label, raw)
            return existing_key
        raw = raw or {}
        ek = _safe_entity_key(sub_label, clean_name, str(raw.get("entity_key") or ""))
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
                "rank": str(raw.get("rank") or attrs.get("rank") or attrs.get("bac") or attrs.get("bac_phan_loai") or ""),
                "loai_giong": str(raw.get("loai_giong") or attrs.get("loai_giong") or ""),
                "nam_cong_nhan": str(raw.get("nam_cong_nhan") or attrs.get("nam_cong_nhan") or ""),
                "ten_khoa_hoc": str(raw.get("ten_khoa_hoc") or attrs.get("ten_khoa_hoc") or ""),
            }
            for al in aliases:
                an = norm_vi_key(al)
                if an:
                    alias_to_key.setdefault((sub_label, an), ek)
        else:
            _merge_entity_meta(entities_by_key[ek], sub_label, raw)
        name_to_key[(sub_label, nk)] = ek
        return ek

    def _resolve_key(sub_label: str, name: str) -> str:
        if not name:
            return ""
        nk = _norm_ortho(name)
        if (sub_label, nk) in name_to_key:
            return name_to_key[(sub_label, nk)]
        return _register_entity(sub_label, name)

    def _lookup_existing_plant(name: str, preferred_label: str) -> str:
        nk = _norm_ortho(name)
        if not nk:
            return ""
        for lbl in dict.fromkeys((preferred_label, "GiongCay", "CayTrong", "PhanNhomGiong")):
            if lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                continue
            if (lbl, nk) in name_to_key:
                return name_to_key[(lbl, nk)]
            if (lbl, norm_vi_key(name)) in alias_to_key:
                return alias_to_key[(lbl, norm_vi_key(name))]
        return ""

    def _resolve_material_key(name: str) -> tuple[str, str] | None:
        clean = str(name or "").strip()
        nk = _norm_ortho(clean)
        if not nk:
            return None
        if ("HoatChatDuongChat", nk) in name_to_key:
            return ("HoatChatDuongChat", name_to_key[("HoatChatDuongChat", nk)])
        if ("HoatChatDuongChat", norm_vi_key(clean)) in alias_to_key:
            return ("HoatChatDuongChat", alias_to_key[("HoatChatDuongChat", norm_vi_key(clean))])
        if any((lbl, nk) in name_to_key for lbl in ("CayTrong", "GiongCay", "PhanNhomGiong")):
            return None
        return ("SanPhamVatTu", _resolve_key("SanPhamVatTu", clean))

    def _resolve_one_ev(ev: dict[str, Any], fallback_quote: str = "") -> tuple[str, int, int, str]:
        quote = str(fallback_quote or ev.get("quote") or "").strip()
        uid = str(ev.get("unit_id") or ev.get("chunk_id") or "")
        if ev.get("char_start") is not None and ev.get("char_end") is not None:
            cs, ce = int(ev["char_start"]), int(ev["char_end"])
            if ce > cs:
                return quote, cs, ce, uid
        src_txt = ut_map.get(uid, "")
        if quote and src_txt:
            pos = src_txt.find(quote)
            if pos >= 0:
                return quote, pos, pos + len(quote), uid
            q_ws = re.sub(r"\s+", " ", quote).strip()
            s_ws = re.sub(r"\s+", " ", src_txt)
            p_ws = s_ws.find(q_ws)
            if p_ws >= 0:
                return quote, p_ws, p_ws + len(q_ws), uid
        return quote, 0, len(quote), uid

    def _resolve_ev_offsets(ev_list: list[Any], fallback_quote: str = "") -> tuple[str, int, int, str]:
        ev0 = ev_list[0] if ev_list and isinstance(ev_list[0], dict) else {}
        return _resolve_one_ev(ev0, fallback_quote)

    def _resolve_all_evidence(ev_list: list[Any], fallback_quote: str = "") -> list[dict[str, Any]]:
        out_evs: list[dict[str, Any]] = []
        seen_ev: set[tuple[str, str]] = set()
        for item in ev_list:
            if not isinstance(item, dict):
                continue
            q, cs, ce, u = _resolve_one_ev(item, "")
            if q and (u, q) not in seen_ev:
                seen_ev.add((u, q))
                out_evs.append({"unit_id": u, "quote": q, "char_start": cs, "char_end": ce})
        if not out_evs and fallback_quote:
            out_evs.append({"unit_id": "", "quote": fallback_quote, "char_start": 0, "char_end": len(fallback_quote)})
        return out_evs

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
                "evidence": _resolve_all_evidence(ev_list, quote),
                "trait_category": str(obs.get("trait_category") or ""),
            }
            norm_fact = normalize_observation_unit_v60(fact)
            norm_fact["trait_family"] = assign_trait_family(
                str(norm_fact.get("trait_name") or norm_fact.get("attribute_canonical") or ""),
                str(norm_fact.get("canonical_unit") or norm_fact.get("unit_raw") or ""),
            )
            facts.append(norm_fact)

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
            avoid_names_pg = [str(x).strip() for x in (pg.get("avoid_materials") or pg.get("avoid_input_names") or []) if str(x or "").strip()]
            avoid_keys_pg: list[str] = []
            for am in avoid_names_pg:
                ram = _resolve_material_key(am)
                if ram is not None:
                    avoid_keys_pg.append(ram[1])
            avoid_keys_pg = list(dict.fromkeys(avoid_keys_pg))
            all_evs_pg = _resolve_all_evidence(ev_list, quote)
            if not pest_names or (not pg_prod_keys and not pg_act_keys):
                # Reclassify pest-less OR material-less guidance honestly as BuocCanhTac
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
                    "stage_key": _resolve_key("GiaiDoanSinhTruong", timing_txt) if timing_txt else "",
                    "condition_keys": [],
                    "location_keys": [],
                    "product_keys": pg_prod_keys,
                    "active_ingredient_keys": pg_act_keys,
                    "materials": all_mats,
                    "avoid_materials": avoid_names_pg,
                    "avoid_material_keys": avoid_keys_pg,
                    "summary": summary_txt or quote,
                    "dosage_text": dosage_txt,
                    "timing_text": timing_txt,
                    "quote": quote,
                    "char_start": c_start,
                    "char_end": c_end,
                    "unit_id": uid,
                    "evidence": all_evs_pg,
                })
            else:
                facts.append({
                    "fact_id": str(pg.get("fact_id") or f"pg:{block_id}:{idx}"),
                    "fact_type": "HuongDanDacTri",
                    "page_id": blk["page_id"],
                    "subject_key": subj_key,
                    "subject_label": subj_label,
                    "subject_name": subj_name,
                    "generic_untargeted": bool(pg.get("generic_untargeted", False)),
                    "target_pest_keys": [_resolve_key("SauBenh", n) for n in pest_names],
                    "product_keys": pg_prod_keys,
                    "active_ingredient_keys": pg_act_keys,
                    "materials": all_mats,
                    "avoid_materials": avoid_names_pg,
                    "avoid_material_keys": avoid_keys_pg,
                    "stage_name": timing_txt,
                    "stage_key": _resolve_key("GiaiDoanSinhTruong", timing_txt) if timing_txt and len(timing_txt) <= 80 else "",
                    "condition_keys": [],
                    "location_keys": [],
                    "summary": summary_txt,
                    "dosage_text": dosage_txt,
                    "timing_text": timing_txt,
                    "contraindication_text": str(pg.get("contraindication_text") or ""),
                    "quote": quote,
                    "char_start": c_start,
                    "char_end": c_end,
                    "unit_id": uid,
                    "evidence": all_evs_pg,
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
                "step_order": step.get("step_order"),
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
                "evidence": _resolve_all_evidence(ev_list, quote),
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
        explicit_mats_n = {norm_vi_key(str(m or "")) for m in (fact.get("materials") or []) if str(m or "").strip()}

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
            matched_prod_keys: list[str] = []
            if trade_name and quote:
                tn_norm = norm_vi_key(trade_name)
                for pk in prod_keys:
                    p_ent = ent_by_key.get(str(pk))
                    if not p_ent or str(p_ent.get("sub_label") or p_ent.get("label") or "") != "SanPhamVatTu":
                        continue
                    p_norm = norm_vi_key(str(p_ent.get("ten") or ""))
                    p_aliases_n = [norm_vi_key(str(a or "")) for a in (p_ent.get("aliases") or [])]
                    if tn_norm in p_norm or any(tn_norm in an for an in p_aliases_n):
                        matched_prod_keys.append(str(pk))
            active_explicit_in_mats = act_norm in explicit_mats_n or any(act_norm in mn for mn in explicit_mats_n)
            if not matched_prod_keys and not active_explicit_in_mats:
                continue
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

            if act_key not in act_keys and (matched_prod_keys or active_explicit_in_mats):
                act_keys.append(act_key)

            for pk in matched_prod_keys:
                sig = (pk, act_key)
                if sig not in seen_chua:
                    seen_chua.add(sig)
                    relationships.append({
                        "rel_type": "CHUA_HOAT_CHAT",
                        "src_key": pk,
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


_TAXON_RANK_NORM_MAP: dict[str, str] = {
    "gioi": "gioi", "giới": "gioi", "kingdom": "gioi",
    "nganh": "nganh", "ngành": "nganh", "phylum": "nganh", "division": "nganh",
    "lop": "lop", "lớp": "lop", "class": "lop",
    "bo": "bo", "bộ": "bo", "order": "bo",
    "phanho": "phan_ho", "phan_ho": "phan_ho", "phân họ": "phan_ho", "subfamily": "phan_ho",
    "ho": "ho", "họ": "ho", "family": "ho",
    "tong": "tong", "tông": "tong", "tribe": "tong",
    "phantong": "phan_tong", "phan_tong": "phan_tong", "phân tông": "phan_tong", "subtribe": "phan_tong",
    "chi": "chi", "genus": "chi",
    "phanchi": "phan_chi", "phan_chi": "phan_chi", "chi phụ": "phan_chi", "chi phu": "phan_chi", "phân chi": "phan_chi", "subgenus": "phan_chi",
    "loai": "loai", "loài": "loai", "species": "loai",
    "duoi_loai": "duoi_loai", "duoiloai": "duoi_loai", "phanloai": "duoi_loai", "phan_loai": "duoi_loai",
    "phân loài": "duoi_loai", "loaiphu": "duoi_loai", "loai_phu": "duoi_loai",
    "thu": "duoi_loai", "thứ": "duoi_loai", "variety": "duoi_loai", "var": "duoi_loai",
    "subspecies": "duoi_loai", "subsp": "duoi_loai", "ssp": "duoi_loai", "forma": "duoi_loai",
}


def normalize_taxon_rank(raw: str) -> str:
    """Chuẩn hóa `PhanLoaiSinhHoc.rank` về tập mã ASCII chuẩn (`gioi`, `nganh`, `lop`, `bo`, `ho`, `chi`, `loai`, `duoi_loai`...)."""
    s = re.sub(r"\s+", " ", str(raw or "").strip().lower())
    if not s:
        return ""
    if s in _TAXON_RANK_NORM_MAP:
        return _TAXON_RANK_NORM_MAP[s]
    s_compact = re.sub(r"[\s_-]+", "", s)
    if s_compact in _TAXON_RANK_NORM_MAP:
        return _TAXON_RANK_NORM_MAP[s_compact]
    return ""


def _backfill_page_metadata_and_hierarchy(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
) -> dict[str, int]:
    """Deterministically backfill plantdb_id, NhomCay->CayTrong, CayTrong->GiongCay, taxon rank/is_plant from stage1_v60."""
    ent_by_key: dict[str, dict[str, Any]] = {
        str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")
    }
    by_lbl_ortho: dict[tuple[str, str], str] = {}
    for e in entities:
        ek = str(e.get("entity_key") or "")
        lbl = str(e.get("sub_label") or e.get("label") or "")
        if not ek or not lbl:
            continue
        tn = _norm_ortho(str(e.get("ten") or ""))
        if tn:
            by_lbl_ortho.setdefault((lbl, tn), ek)
        for al in list(e.get("aliases") or []) + list(e.get("cach_goi") or []):
            an = _norm_ortho(str(al or ""))
            if an and len(an) >= 3:
                by_lbl_ortho.setdefault((lbl, an), ek)

    seen_rels: set[tuple[str, str, str]] = {
        (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
    }

    def _add_rel(
        rel_type: str,
        src_key: str,
        dst_key: str,
        src_lbl: str,
        dst_lbl: str,
        unit_id: str,
        quote: str,
        prov: str,
    ) -> bool:
        if not src_key or not dst_key or src_key == dst_key:
            return False
        sig = (rel_type, src_key, dst_key)
        if sig in seen_rels:
            return False
        seen_rels.add(sig)
        q = quote or f"{ent_by_key.get(src_key, {}).get('ten', src_key)} -> {ent_by_key.get(dst_key, {}).get('ten', dst_key)}"
        relationships.append({
            "rel_type": rel_type,
            "src_key": src_key,
            "dst_key": dst_key,
            "src_label": src_lbl,
            "dst_label": dst_lbl,
            "quote": q,
            "char_start": 0,
            "char_end": len(q),
            "unit_id": unit_id,
            "provenance": prov,
            "props": {
                "provenance": prov,
                "unit_id": unit_id,
                "quote": q,
                "char_start": 0,
                "char_end": len(q),
            },
        })
        return True

    def _ensure_entity(lbl: str, name: str) -> str:
        clean = str(name or "").strip()
        if not clean:
            return ""
        on = _norm_ortho(clean)
        if (lbl, on) in by_lbl_ortho:
            return by_lbl_ortho[(lbl, on)]
        base_ek = f"{lbl.lower()}:{slugify_vi(clean)}"
        if base_ek in ent_by_key:
            existing_on = _norm_ortho(str(ent_by_key[base_ek].get("ten") or ""))
            if existing_on == on:
                by_lbl_ortho[(lbl, on)] = base_ek
                return base_ek
            digest = hashlib.sha256(on.encode("utf-8")).hexdigest()[:4]
            ek = f"{base_ek}_{digest}"
        else:
            ek = base_ek
        if ek not in ent_by_key:
            new_ent: dict[str, Any] = {
                "entity_key": ek,
                "sub_label": lbl,
                "label": lbl,
                "ten": clean,
                "aliases": [],
                "cach_goi": [],
                "vai_tro": "",
                "kingdom": "Plantae" if lbl == "PhanLoaiSinhHoc" else "",
                "is_plant": True if lbl == "PhanLoaiSinhHoc" else None,
            }
            entities.append(new_ent)
            ent_by_key[ek] = new_ent
        by_lbl_ortho[(lbl, on)] = ek
        return ek

    # Index infobox unit_id per page
    infobox_uid_by_pid: dict[int, tuple[str, str]] = {}
    main_page_units: list[dict[str, Any]] = []
    for u in text_units:
        pid = int(u.get("page_id", -1))
        if pid == 1 and u.get("chunk_kind") == "prose_section":
            main_page_units.append(u)
        if u.get("chunk_kind") == "infobox_summary":
            infobox_uid_by_pid[pid] = (str(u.get("unit_id") or ""), str(u.get("clean_text") or ""))

    plantdb_joined = 0
    group_edges_added = 0
    parent_edges_added = 0
    taxon_edges_added = 0

    # 1. Main Page (page_id=1) group sections -> NhomCay -[:BAO_GOM]-> CayTrong
    _MAIN_GROUP_HEADING_RE = re.compile(r"^\d+\.\s*(?:[^\w\s]+\s*)?([^(\n]+)")
    for u in main_page_units:
        hp = str(u.get("heading_path") or "")
        if "nhóm cây trồng" not in hp.lower() or ">" not in hp:
            continue
        leaf = hp.split(">")[-1].strip()
        m_grp = _MAIN_GROUP_HEADING_RE.match(leaf)
        if not m_grp:
            continue
        grp_name = re.sub(r"\s+", " ", m_grp.group(1)).strip()
        if not grp_name:
            continue
        grp_key = by_lbl_ortho.get(("NhomCay", _norm_ortho(grp_name))) or _ensure_entity("NhomCay", grp_name)
        uid = str(u.get("unit_id") or "")
        for line in str(u.get("clean_text") or "").splitlines():
            ls = line.strip().lstrip("*#-• ").strip()
            if not ls:
                continue
            crop_part = re.sub(r"\s*\([^)]*\)\s*", "", ls).strip()
            for cand in re.split(r"\s*/\s*", crop_part):
                cn = cand.strip()
                if len(cn) < 2:
                    continue
                ck = by_lbl_ortho.get(("CayTrong", _norm_ortho(cn)))
                if ck and _add_rel("BAO_GOM", grp_key, ck, "NhomCay", "CayTrong", uid, line.strip(), "stage1_mainpage_group_v66"):
                    group_edges_added += 1

    # 2. Join pages.jsonl plantdb_id, infobox taxonomy, parent crop, and group links
    crop_keys_sorted: list[tuple[str, str]] = sorted(
        [
            (_norm_ortho(str(e.get("ten") or "")), str(e.get("entity_key") or ""))
            for e in entities
            if str(e.get("sub_label") or e.get("label") or "") == "CayTrong" and len(_norm_ortho(str(e.get("ten") or ""))) >= 2
        ],
        key=lambda x: -len(x[0]),
    )
    has_crop_parent: set[str] = {
        str(r.get("dst_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "BAO_GOM"
        and str(ent_by_key.get(str(r.get("src_key") or ""), {}).get("sub_label") or "") == "CayTrong"
        and str(ent_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") or "") == "GiongCay"
    }
    has_taxon_link: set[str] = {
        str(r.get("src_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "THUOC_PHAN_LOAI"
    }

    for p in pages_meta:
        pid = int(p.get("page_id", -1))
        title = str(p.get("title") or "").strip()
        if not title or pid <= 1:
            continue
        p_scope = str(p.get("entity_scope") or "")
        ibox, _bo_fix = fix_broken_order_from_family(dict(p.get("infobox") or {}))
        uid, u_quote = infobox_uid_by_pid.get(pid, ("", title))
        plantdb_id = p.get("plantdb_id")

        # Match page's primary entity
        page_ent_key = ""
        page_ent_lbl = ""
        for cand_lbl in (("CayTrong", "GiongCay") if p_scope == "taxon_or_crop" else ("GiongCay", "CayTrong")):
            k = by_lbl_ortho.get((cand_lbl, _norm_ortho(title)))
            if k:
                page_ent_key = k
                page_ent_lbl = cand_lbl
                break
        if not page_ent_key:
            continue

        if plantdb_id and not ent_by_key[page_ent_key].get("plantdb_id"):
            ent_by_key[page_ent_key]["plantdb_id"] = str(plantdb_id)
            plantdb_joined += 1

        # Backfill NhomCay -> CayTrong from infobox.NhomCay
        nhom_val = str(ibox.get("NhomCay") or "").strip()
        if page_ent_lbl == "CayTrong" and nhom_val and nhom_val not in {"-", "—", "Chưa rõ"}:
            gk = by_lbl_ortho.get(("NhomCay", _norm_ortho(nhom_val))) or _ensure_entity("NhomCay", nhom_val)
            if _add_rel("BAO_GOM", gk, page_ent_key, "NhomCay", "CayTrong", uid, u_quote, "stage1_infobox_group_v66"):
                group_edges_added += 1

        # Backfill CayTrong -> GiongCay from infobox.TenCayTrong or unambiguous title prefix
        if page_ent_lbl == "GiongCay" and page_ent_key not in has_crop_parent:
            parent_crop_key = ""
            tct = str(ibox.get("TenCayTrong") or "").strip()
            if tct:
                parent_crop_key = by_lbl_ortho.get(("CayTrong", _norm_ortho(tct))) or ""
            if not parent_crop_key:
                t_ortho = _norm_ortho(title)
                for c_on, c_ek in crop_keys_sorted:
                    if t_ortho.startswith(f"{c_on} "):
                        parent_crop_key = c_ek
                        break
            if (
                parent_crop_key
                and parent_crop_key != page_ent_key
                and not _is_blocked_pair(ent_by_key[parent_crop_key], ent_by_key[page_ent_key])
                and _add_rel("BAO_GOM", parent_crop_key, page_ent_key, "CayTrong", "GiongCay", uid, u_quote, "stage1_infobox_parent_v66")
            ):
                has_crop_parent.add(page_ent_key)
                parent_edges_added += 1

        # Backfill missing THUOC_PHAN_LOAI + taxon chain from infobox
        if page_ent_lbl in {"CayTrong", "GiongCay"} and page_ent_key not in has_taxon_link and ibox:
            chain_keys: list[tuple[str, str]] = []
            for rank_key, rank_val in (("bo", "Bo"), ("ho", "Ho"), ("chi", "Chi"), ("loai", "TenLoai")):
                tv = str(ibox.get(rank_val) or "").strip()
                if not tv or tv in {"-", "—", "Chưa rõ", "Chưa xác định"}:
                    continue
                tk = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho(tv))) or _ensure_entity("PhanLoaiSinhHoc", tv)
                ent_by_key[tk]["rank"] = ent_by_key[tk].get("rank") or rank_key
                ent_by_key[tk]["is_plant"] = True
                ent_by_key[tk]["kingdom"] = ent_by_key[tk].get("kingdom") or "Plantae"
                chain_keys.append((rank_key, tk))
            for i in range(len(chain_keys) - 1):
                if _add_rel("BAO_GOM", chain_keys[i][1], chain_keys[i + 1][1], "PhanLoaiSinhHoc", "PhanLoaiSinhHoc", uid, u_quote, "stage1_infobox_taxon_v66"):
                    taxon_edges_added += 1
            if chain_keys:
                leaf_tk = chain_keys[-1][1]
                if _add_rel("THUOC_PHAN_LOAI", page_ent_key, leaf_tk, page_ent_lbl, "PhanLoaiSinhHoc", uid, u_quote, "stage1_infobox_taxon_v66"):
                    has_taxon_link.add(page_ent_key)
                    taxon_edges_added += 1

    # 2b. Expand deterministic orphan GiongCay -> CayTrong parent backfill (CTCR=0%, PCR=1.0)
    # Build mapping: variety -> existing subgroup parent's crop parent (don't count subgroup-linked vars as orphans)
    subgroup_to_crop: dict[str, str] = {}
    for r in relationships:
        if str(r.get("rel_type") or "") != "BAO_GOM":
            continue
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if ent_by_key.get(sk, {}).get("sub_label") == "CayTrong" and ent_by_key.get(dk, {}).get("sub_label") == "PhanNhomGiong":
            subgroup_to_crop.setdefault(dk, sk)
    has_any_parent: set[str] = set(has_crop_parent)
    for r in relationships:
        if str(r.get("rel_type") or "") != "BAO_GOM":
            continue
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if ent_by_key.get(sk, {}).get("sub_label") == "PhanNhomGiong" and ent_by_key.get(dk, {}).get("sub_label") == "GiongCay":
            has_any_parent.add(dk)

    # First-seen real evidence per entity (from existing rels or facts) so PCR remains 1.0
    ev_by_ent: dict[str, tuple[str, str]] = {}
    for r in relationships:
        u = str(r.get("unit_id") or "")
        q = str(r.get("quote") or "")
        if u and q:
            ev_by_ent.setdefault(str(r.get("src_key") or ""), (u, q))
            ev_by_ent.setdefault(str(r.get("dst_key") or ""), (u, q))
    for f in facts:
        u = str(f.get("unit_id") or "")
        q = str(f.get("quote") or "")
        if u and q and f.get("subject_key"):
            ev_by_ent.setdefault(str(f["subject_key"]), (u, q))

    # Map page_id -> unique CayTrong (title, infobox.TenCayTrong, guide/list title)
    _GUIDE_TITLE_RE = re.compile(
        r"^(?:kỹ\s+thuật\s+(?:trồng(?:\s+và\s+chăm\s+sóc)?|canh\s+tác)\s+|danh\s+sách\s+giống\s+)(.+)$",
        re.IGNORECASE,
    )
    page_to_crop: dict[int, str] = {}
    for p in pages_meta:
        pid = int(p.get("page_id", -1))
        title = str(p.get("title") or "").strip()
        if pid <= 1 or not title:
            continue
        ibox_p = dict(p.get("infobox") or {})
        tct = str(ibox_p.get("TenCayTrong") or "").strip()
        ck = ""
        if tct:
            ck = by_lbl_ortho.get(("CayTrong", _norm_ortho(tct))) or ""
        if not ck:
            ck = by_lbl_ortho.get(("CayTrong", _norm_ortho(title))) or ""
        if not ck:
            m_g = _GUIDE_TITLE_RE.match(title)
            if m_g:
                g_name = m_g.group(1).strip()
                ck = by_lbl_ortho.get(("CayTrong", _norm_ortho(g_name))) or ""
        if not ck:
            t_o = _norm_ortho(title)
            for c_on, c_ek in crop_keys_sorted:
                if t_o.startswith(f"{c_on} "):
                    ck = c_ek
                    break
        if ck:
            page_to_crop[pid] = ck

    # Track single known crop parent per GiongCay
    var_to_crop: dict[str, str] = {}
    for r in relationships:
        if str(r.get("rel_type") or "") != "BAO_GOM":
            continue
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if ent_by_key.get(sk, {}).get("sub_label") == "CayTrong" and ent_by_key.get(dk, {}).get("sub_label") == "GiongCay":
            var_to_crop.setdefault(dk, sk)
        elif sk in subgroup_to_crop and ent_by_key.get(dk, {}).get("sub_label") == "GiongCay":
            var_to_crop.setdefault(dk, subgroup_to_crop[sk])

    def _link_orphan_var(vk: str, ck: str, prov: str) -> bool:
        nonlocal parent_edges_added
        if not ck or ck == vk or vk in has_any_parent:
            return False
        if _is_blocked_pair(ent_by_key[ck], ent_by_key[vk]):
            return False
        uid, q = ev_by_ent.get(vk, ("", ""))
        if not uid or not q:
            return False
        if _add_rel("BAO_GOM", ck, vk, "CayTrong", "GiongCay", uid, q, prov):
            has_crop_parent.add(vk)
            has_any_parent.add(vk)
            var_to_crop[vk] = ck
            parent_edges_added += 1
            return True
        return False

    _VAR_PREFIX_STRIP_RE = re.compile(r"^(?:giống|dòng|cây)\s+", re.IGNORECASE)
    # Pass (a): Exact crop prefix on orphan GiongCay.ten (longest-first, accent-preserving _norm_ortho)
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        vk = str(e.get("entity_key") or "")
        if vk in has_any_parent:
            continue
        raw_t = _VAR_PREFIX_STRIP_RE.sub("", str(e.get("ten") or "").strip()).strip()
        t_ortho = _norm_ortho(raw_t)
        for c_on, c_ek in crop_keys_sorted:
            if t_ortho.startswith(f"{c_on} "):
                _link_orphan_var(vk, c_ek, "stage1_var_prefix_parent_v66")
                break

    # Pass (b): Unambiguous 1-crop lineage via CO_NGUON_GOC_TU / DOI_CHUNG_VOI / KE_NHIEM
    lineage_neighbors: dict[str, set[str]] = {}
    for r in relationships:
        if str(r.get("rel_type") or "") not in {"CO_NGUON_GOC_TU", "DOI_CHUNG_VOI", "KE_NHIEM"}:
            continue
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        lineage_neighbors.setdefault(sk, set()).add(dk)
        lineage_neighbors.setdefault(dk, set()).add(sk)
    for _round in range(2):
        added_this = 0
        for e in entities:
            if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
                continue
            vk = str(e.get("entity_key") or "")
            if vk in has_any_parent:
                continue
            cand_crops: set[str] = set()
            for nb in lineage_neighbors.get(vk, set()):
                nb_lbl = ent_by_key.get(nb, {}).get("sub_label")
                if nb_lbl == "CayTrong":
                    cand_crops.add(nb)
                elif nb in var_to_crop:
                    cand_crops.add(var_to_crop[nb])
            if len(cand_crops) == 1 and _link_orphan_var(vk, next(iter(cand_crops)), "stage1_lineage_parent_v66"):
                added_this += 1
        if not added_this:
            break

    # Pass (c): Exclusive single-crop source page(s) for remaining orphan GiongCay
    var_pages: dict[str, set[int]] = {}
    for r in relationships:
        u = str(r.get("unit_id") or "")
        if not u.startswith("u:"):
            continue
        parts = u.split(":")
        if len(parts) < 2 or not parts[1].isdigit():
            continue
        pid_i = int(parts[1])
        for end_k in (str(r.get("src_key") or ""), str(r.get("dst_key") or "")):
            if ent_by_key.get(end_k, {}).get("sub_label") == "GiongCay":
                var_pages.setdefault(end_k, set()).add(pid_i)
    for f in facts:
        sk = str(f.get("subject_key") or "")
        pid_v = f.get("page_id")
        if pid_v is not None and ent_by_key.get(sk, {}).get("sub_label") == "GiongCay":
            var_pages.setdefault(sk, set()).add(int(pid_v))
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "GiongCay":
            continue
        vk = str(e.get("entity_key") or "")
        if vk in has_any_parent:
            continue
        pids = var_pages.get(vk, set())
        if not pids:
            continue
        page_crops = {page_to_crop[pid] for pid in pids if pid in page_to_crop}
        if len(page_crops) == 1:
            _link_orphan_var(vk, next(iter(page_crops)), "stage1_exclusive_page_parent_v66")

    # 3. Guarantee normalized ASCII rank & boolean is_plant on 100% of PhanLoaiSinhHoc with graph parent/child context
    tax_parents: dict[str, list[str]] = {}
    tax_children: dict[str, list[str]] = {}
    non_plant_linked: set[str] = set()
    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        s_ent = ent_by_key.get(sk)
        d_ent = ent_by_key.get(dk)
        if not s_ent or not d_ent:
            continue
        if rt == "BAO_GOM" and s_ent.get("sub_label") == "PhanLoaiSinhHoc" and d_ent.get("sub_label") == "PhanLoaiSinhHoc":
            tax_parents.setdefault(dk, []).append(str(s_ent.get("ten") or ""))
            tax_children.setdefault(sk, []).append(str(d_ent.get("ten") or ""))
        if rt == "THUOC_PHAN_LOAI" and s_ent.get("sub_label") == "SauBenh" and d_ent.get("sub_label") == "PhanLoaiSinhHoc":
            non_plant_linked.add(dk)

    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "PhanLoaiSinhHoc":
            continue
        ek = str(e.get("entity_key") or "")
        if ek in non_plant_linked or str(e.get("kingdom") or "").lower() in {"animalia", "fungi", "bacteria", "chromista", "non_plant"}:
            e["is_plant"] = False
        elif not isinstance(e.get("is_plant"), bool):
            e["is_plant"] = True
            e["kingdom"] = e.get("kingdom") or "Plantae"
        norm_r = normalize_taxon_rank(str(e.get("rank") or ""))
        if norm_r:
            e["rank"] = norm_r
        else:
            inferred = infer_taxon_rank(
                str(e.get("ten") or ek),
                parents=tax_parents.get(ek),
                children=tax_children.get(ek),
            )
            e["rank"] = normalize_taxon_rank(inferred) or "chi"

    return {
        "plantdb_joined": plantdb_joined,
        "group_edges_backfilled": group_edges_added,
        "parent_edges_backfilled": parent_edges_added,
        "taxon_edges_backfilled": taxon_edges_added,
    }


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
    pages_meta = _read_jsonl(s1 / "pages.jsonl")
    for u in text_units:
        u["is_reference_section"] = u.get("chunk_kind") == "reference_section"
    unit_text_by_id = {str(u.get("unit_id") or ""): str(u.get("clean_text") or "") for u in text_units}
    blocks = _load_checkpoint_blocks(ckpt, block_ids=block_ids)

    raw_entities, raw_facts, raw_rels = _extract_bundle_from_blocks(blocks, unit_text_by_id=unit_text_by_id)
    canon = canonicalize_bundle_v60(raw_entities, raw_facts, raw_rels)
    entities = canon["entities"]
    ent_lbl_map = {str(e.get("entity_key") or ""): str(e.get("sub_label") or e.get("label") or "") for e in entities}
    facts = annotate_banned_bvtv_v60(canon["observations"])
    # Reclassify any HuongDanDacTri whose target_pest_keys contain no SauBenh (e.g. reclassified physiological TrieuChung) to BuocCanhTac
    for f in facts:
        if f.get("fact_type") != "HuongDanDacTri":
            continue
        pest_keys = [k for k in (f.get("target_pest_keys") or []) if ent_lbl_map.get(str(k)) == "SauBenh"]
        if not pest_keys:
            is_fert = bool(_FERTILIZER_CUE_RE.search(" ".join([*list(f.get("materials") or []), str(f.get("summary") or ""), str(f.get("quote") or "")])))
            f["fact_type"] = "BuocCanhTac"
            f["phase"] = "bon_phan" if is_fert else "cham_soc"
            f["generic_untargeted"] = True
            f.pop("target_pest_keys", None)
        else:
            f["target_pest_keys"] = pest_keys
    relationships = list(canon["relationships"])
    banned_actives_added, banned_chua_added = _materialize_banned_actives_v60(entities, facts, relationships)
    relationships = materialize_binary_edges_v60(facts, relationships, entities=entities)
    backfill_stats = _backfill_page_metadata_and_hierarchy(entities, facts, relationships, pages_meta, text_units)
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
            **backfill_stats,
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
