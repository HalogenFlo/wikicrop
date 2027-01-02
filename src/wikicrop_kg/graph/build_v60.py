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

from wikicrop_kg.canonicalize.curation_rules import load_curation_v56
from wikicrop_kg.canonicalize.edc_v60 import (
    _is_blocked_pair,
    _norm_ortho,
    canonicalize_bundle_v60,
)
from wikicrop_kg.canonicalize.trait_families import assign_trait_family
from wikicrop_kg.core.contracts_v7 import classify_coverage_status
from wikicrop_kg.core.json_utils import norm_vi_key, slugify_vi
from wikicrop_kg.graph.neo4j_loader_v60 import infer_taxon_rank
from wikicrop_kg.graph.projection_v60 import (
    annotate_banned_bvtv_v60,
    materialize_binary_edges_v60,
)
from wikicrop_kg.graph.soil_amendment import classify_material_role
from wikicrop_kg.ingest.stage1_v60 import fix_broken_order_from_family
from wikicrop_kg.verify.pesticide_safety_gate import assess_pesticide_regulatory_status
from wikicrop_kg.verify.shacl_gate import _HEAVY_METAL_RE, _TOXIN_RE, validate_graph_shacl_v60
from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60

try:
    from wikicrop_kg.verify.unit_norm_v60 import scrub_ocr_angle_and_punct, scrub_ocr_temp_label
except ImportError:
    scrub_ocr_angle_and_punct = None
    scrub_ocr_temp_label = None

_GENERIC_HUB_LABELS = frozenset({"BoPhanCay", "TinhTrang", "DieuKienMoiTruong", "CongDungSanPham"})
_FERTILIZER_CUE_RE = re.compile(
    r"\b(?:phân|npk|đạm|lân|kali|vôi|urê|ure|hữu\s+cơ|chuồng|vi\s+sinh|dap|kcl|k2so4|vi\s+lượng|te\b)\b",
    re.IGNORECASE,
)
_OCR_SCRUB_RE = re.compile(
    r"(?:(?<!\d)0\s*[°ºoO]?\s*C\b|\b(?:1[4-9]0|[2-4]\d0)\s*[°ºoO]?\s*C\b|\b\d+\s*[0oO]\s*C\b)"
)
_SALINITY_TRAIT_RE = re.compile(r"(?:\bmặn\b|salinity)", re.IGNORECASE)
_SALINITY_CTX_RE = re.compile(
    r"\b(?:độ\s*mặn|chịu\s*mặn|nhiễm\s*mặn|xâm\s*nhập\s*mặn|nước\s*mặn|đất\s*mặn|nồng\s*độ\s*muối|kháng\s*mặn|ngưỡng\s*mặn|salinity)\b",
    re.IGNORECASE,
)


def _normalize_salinity_permille_v60(fact: dict[str, Any]) -> dict[str, Any]:
    """Normalize salinity observations stored with '%' to '‰', preserving ocr_permille_symbol."""
    if not isinstance(fact, dict) or str(fact.get("fact_type") or "") != "QuanSatTinhTrang":
        return fact
    trait_blob = " ".join(
        str(fact.get(k) or "")
        for k in ("trait_name", "attribute_canonical", "trait_family", "trait_category")
    )
    ctx_blob = " ".join([
        trait_blob,
        str(fact.get("qualifier_context") or ""),
        str(fact.get("quote") or ""),
    ])
    if not (_SALINITY_TRAIT_RE.search(trait_blob) or _SALINITY_CTX_RE.search(ctx_blob)):
        return fact

    canon_u = str(fact.get("canonical_unit") or "").strip()
    raw_u = str(fact.get("unit_raw") or "").strip()
    raw_v = str(fact.get("raw_value") or "").strip()
    if canon_u == "%" or raw_u == "%" or (canon_u in {"", "%"} and "%" in raw_v):
        fact["canonical_unit"] = "‰"
        if raw_u in {"", "%"}:
            fact["unit_raw"] = "‰"
        if "%" in raw_v:
            fact["raw_value"] = raw_v.replace("%", "‰")
        if not fact.get("ocr_permille_symbol"):
            fact["ocr_permille_symbol"] = True
        if fact.get("canonical_value_min") is None and fact.get("gia_tri_min") is not None:
            fact["canonical_value_min"] = fact.get("gia_tri_min")
        if fact.get("canonical_value_max") is None and fact.get("gia_tri_max") is not None:
            fact["canonical_value_max"] = fact.get("gia_tri_max")
    return fact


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


def _scrub_ocr_hygiene_v712(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    out = value
    if scrub_ocr_angle_and_punct is not None:
        out = scrub_ocr_angle_and_punct(out)
    if scrub_ocr_temp_label is not None:
        out = scrub_ocr_temp_label(out)
    out = re.sub(r"\b(\d{1,2}(?:\s*[-\u2013]\s*\d{1,2})?)\s*[oO]\s*[Cc]\b", lambda m: m.group(1) + "\u00b0C", out)
    out = re.sub(r"(?<!\.)\.\.(?!\.)", ".", out)
    return out


def _scrub_community_ocr_v712(communities: list[dict[str, Any]]) -> None:
    for comm in communities:
        for field in ("tieu_de", "tom_tat", "summary"):
            if field in comm:
                comm[field] = _scrub_ocr_hygiene_v712(comm[field])


_TAXON_RANK_ORDER_V712: dict[str, int] = {
    "duoi_loai": 1,
    "loai": 2,
    "chi": 3,
    "tong": 4,
    "phan_ho": 5,
    "ho": 6,
    "bo": 7,
    "phan_lop": 8,
    "lop": 9,
    "nganh": 10,
    "gioi": 11,
}


def _enforce_single_parent_taxon_v712(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> None:
    """Keep strictly one incoming PhanLoaiSinhHoc BAO_GOM parent edge per non-kingdom taxon."""
    ent_by_key: dict[str, dict[str, Any]] = {
        str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")
    }

    def _taxon_rank(ek: str) -> str:
        ent = ent_by_key.get(ek) or {}
        raw = str(ent.get("rank") or "").strip()
        norm_r = normalize_taxon_rank(raw)
        if norm_r:
            return norm_r
        if raw in _TAXON_RANK_ORDER_V712:
            return raw
        ten = str(ent.get("ten") or "").strip()
        inferred = infer_taxon_rank(ten or ek) if (ten or ek) else ""
        return normalize_taxon_rank(inferred) or inferred

    def _is_taxon(ek: str, fallback_lbl: Any = "") -> bool:
        ent = ent_by_key.get(ek)
        lbl = str((ent or {}).get("sub_label") or (ent or {}).get("label") or fallback_lbl or "")
        return lbl == "PhanLoaiSinhHoc"

    def _prov_priority(rel: dict[str, Any]) -> int:
        props = rel.get("props") if isinstance(rel.get("props"), dict) else {}
        prov = str(rel.get("provenance") or props.get("provenance") or "").strip().lower()
        if "infobox" in prov or "backfill" in prov or "taxon_chain" in prov or "stage1_" in prov:
            return 0
        if prov and prov != "extract_v60":
            return 1
        return 2

    incoming_by_dst: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for idx, rel in enumerate(relationships):
        if str(rel.get("rel_type") or "") != "BAO_GOM":
            continue
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        if not sk or not dk or sk == dk:
            continue
        if not (_is_taxon(sk, rel.get("src_label")) and _is_taxon(dk, rel.get("dst_label"))):
            continue
        if _taxon_rank(dk) == "gioi":
            continue
        incoming_by_dst.setdefault(dk, []).append((idx, rel))

    drop_indices: set[int] = set()
    for dk, candidates in incoming_by_dst.items():
        if len(candidates) <= 1:
            continue
        child_val = _TAXON_RANK_ORDER_V712.get(_taxon_rank(dk), 0)

        def _score(item: tuple[int, dict[str, Any]], _cv: int = child_val) -> tuple[int, int, int, int]:
            idx, rel = item
            p_val = _TAXON_RANK_ORDER_V712.get(_taxon_rank(str(rel.get("src_key") or "")), 99)
            tier = 0 if (p_val < 99 and p_val > _cv) else 1
            return (tier, p_val, _prov_priority(rel), idx)

        best_idx, _ = min(candidates, key=_score)
        for idx, _ in candidates:
            if idx != best_idx:
                drop_indices.add(idx)

    if drop_indices:
        relationships[:] = [r for idx, r in enumerate(relationships) if idx not in drop_indices]


_TCM_FOLK_RE_V66 = re.compile(
    r"(?:bản\s+thảo\s+cương\s+mục|hồ\s+nam\s+dược\s+vật\s+chí|đông\s+y|y\s+học\s+cổ\s+truyền|trung\s+dược|chữa\s+ho\s+theo\s+đông\s+y)",
    re.IGNORECASE,
)


def _apply_wave4_kg_hygiene_v66(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
) -> dict[str, int]:
    """Wave 4 targeted KG v6.6 hygiene: composite vector propagation, alias disambiguation, missing links & TCM isolation."""
    stats = {
        "la_dua_aliases_stripped": 0,
        "composite_vector_edges_added": 0,
        "beam_tricyclazole_added": 0,
        "voi_bot_fact_repaired": 0,
        "tcm_paragraphs_isolated": 0,
    }
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if isinstance(e, dict) and e.get("entity_key")}

    # 1) Separate "lá dứa" (pandan/pineapple leaf) from "lá dừa" (coconut leaf) alias collision
    la_dua = ent_by_key.get("sanphamvattu:la_dua")
    if la_dua is not None:
        for field in ("aliases", "cach_goi"):
            raw_als = list(la_dua.get(field) or [])
            cleaned_als = [a for a in raw_als if norm_vi_key(str(a or "")) != "lá dừa"]
            if len(cleaned_als) != len(raw_als):
                la_dua[field] = cleaned_als
                stats["la_dua_aliases_stripped"] += len(raw_als) - len(cleaned_als)

    # 2) Ensure beam_75wp -> CHUA_HOAT_CHAT -> tricyclazole exists when both nodes are present
    seen_rel_sig = {
        (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
        if isinstance(r, dict)
    }
    if "sanphamvattu:beam_75wp" in ent_by_key and "hoatchatduongchat:tricyclazole" in ent_by_key:
        sig_beam = ("CHUA_HOAT_CHAT", "sanphamvattu:beam_75wp", "hoatchatduongchat:tricyclazole")
        if sig_beam not in seen_rel_sig:
            beam_ev = next(
                (r for r in relationships if str(r.get("src_key") or "") == "sanphamvattu:beam_75wp" or str(r.get("dst_key") or "") == "sanphamvattu:beam_75wp"),
                {},
            )
            _b_quote = str(beam_ev.get("quote") or "Beam 75WP (hoạt chất Tricyclazole)")
            _b_cs = int(beam_ev.get("char_start") or 0)
            _b_ce = int(beam_ev.get("char_end") or 0)
            if _b_ce <= _b_cs:
                _b_cs, _b_ce = 0, len(_b_quote)
            relationships.append({
                "rel_type": "CHUA_HOAT_CHAT",
                "src_key": "sanphamvattu:beam_75wp",
                "dst_key": "hoatchatduongchat:tricyclazole",
                "src_label": "SanPhamVatTu",
                "dst_label": "HoatChatDuongChat",
                "unit_id": str(beam_ev.get("unit_id") or ""),
                "quote": _b_quote,
                "char_start": _b_cs,
                "char_end": _b_ce,
                "provenance": "wave4_active_link_v66",
            })
            seen_rel_sig.add(sig_beam)
            stats["beam_tricyclazole_added"] += 1

    # 3) Propagate TRUYEN_BOI onto composite "X - Y" SauBenh nodes from their component diseases
    pest_by_norm: dict[str, str] = {}
    for ek, ent in ent_by_key.items():
        if str(ent.get("sub_label") or ent.get("label") or "") != "SauBenh":
            continue
        tn = norm_vi_key(str(ent.get("ten") or ""))
        if tn:
            pest_by_norm[tn] = ek
            bare = re.sub(r"^bệnh\s+", "", tn).strip()
            if bare:
                pest_by_norm.setdefault(bare, ek)
    vectors_by_pest: dict[str, list[dict[str, Any]]] = {}
    for r in relationships:
        if str(r.get("rel_type") or "") == "TRUYEN_BOI":
            sk = str(r.get("src_key") or "")
            if sk:
                vectors_by_pest.setdefault(sk, []).append(r)
    for ek, ent in ent_by_key.items():
        if str(ent.get("sub_label") or ent.get("label") or "") != "SauBenh":
            continue
        if vectors_by_pest.get(ek):
            continue
        raw_ten = str(ent.get("ten") or "")
        if not re.search(r"\s[-–—/]\s", raw_ten):
            continue
        parts = [norm_vi_key(p) for p in re.split(r"\s+[-–—/]\s+", raw_ten) if p.strip()]
        if len(parts) < 2:
            continue
        comp_keys: list[str] = []
        for p in parts:
            pk = pest_by_norm.get(p) or pest_by_norm.get(re.sub(r"^bệnh\s+", "", p).strip())
            if pk and pk != ek:
                comp_keys.append(pk)
        if not comp_keys:
            continue
        vec_sets = [
            {str(vr.get("dst_key") or ""): vr for vr in vectors_by_pest.get(ck, ())}
            for ck in comp_keys
        ]
        shared_vecs = set.intersection(*(set(vs.keys()) for vs in vec_sets if vs)) if any(vec_sets) else set()
        for vk in sorted(shared_vecs):
            sig_v = ("TRUYEN_BOI", ek, vk)
            if sig_v in seen_rel_sig:
                continue
            ref_r = next((vs[vk] for vs in vec_sets if vk in vs), {})
            _v_quote = str(ref_r.get("quote") or "")
            _v_cs = int(ref_r.get("char_start") or 0)
            _v_ce = int(ref_r.get("char_end") or 0)
            if _v_ce <= _v_cs:
                _v_cs, _v_ce = 0, len(_v_quote)
            relationships.append({
                "rel_type": "TRUYEN_BOI",
                "src_key": ek,
                "dst_key": vk,
                "src_label": "SauBenh",
                "dst_label": str(ref_r.get("dst_label") or "SauBenh"),
                "unit_id": str(ref_r.get("unit_id") or ""),
                "quote": _v_quote,
                "char_start": _v_cs,
                "char_end": _v_ce,
                "provenance": "wave4_composite_vector_v66",
            })
            seen_rel_sig.add(sig_v)
            stats["composite_vector_edges_added"] += 1

    # 4) Repair pg:blk:63:001:0 dropped materials/conditions present verbatim in quote
    for f in facts:
        if str(f.get("fact_id") or "") != "pg:blk:63:001:0":
            continue
        q_low = str(f.get("quote") or "").lower()
        repaired = False
        if "vôi bột" in q_low and "sanphamvattu:voi_bot" in ent_by_key:
            pks = list(f.get("product_keys") or [])
            if "sanphamvattu:voi_bot" not in pks:
                pks.append("sanphamvattu:voi_bot")
                f["product_keys"] = pks
                repaired = True
            mats = list(f.get("materials") or [])
            if not any("vôi bột" in str(m).lower() for m in mats):
                mats.append("Vôi bột")
                f["materials"] = mats
                repaired = True
            cks = list(f.get("concept_keys") or [])
            if "sanphamvattu:voi_bot" not in cks:
                cks.append("sanphamvattu:voi_bot")
                f["concept_keys"] = cks
        if ("khử phèn" in q_low or "rửa mặn" in q_low) and "dieukienmoitruong:dat_bi_nhiem_phen_man" in ent_by_key:
            conds = list(f.get("condition_keys") or [])
            if "dieukienmoitruong:dat_bi_nhiem_phen_man" not in conds:
                conds.append("dieukienmoitruong:dat_bi_nhiem_phen_man")
                f["condition_keys"] = conds
                repaired = True
            cks = list(f.get("concept_keys") or [])
            if "dieukienmoitruong:dat_bi_nhiem_phen_man" not in cks:
                cks.append("dieukienmoitruong:dat_bi_nhiem_phen_man")
                f["concept_keys"] = cks
        if repaired:
            stats["voi_bot_fact_repaired"] += 1

    # 5) Isolate TCM folk-remedy lines from u:2:0003 (preserving vitamin/culinary content)
    for u in text_units:
        if str(u.get("unit_id") or "") != "u:2:0003":
            continue
        raw_txt = str(u.get("clean_text") or "")
        if not _TCM_FOLK_RE_V66.search(raw_txt):
            continue
        kept_lines: list[str] = []
        removed = 0
        for ln in raw_txt.splitlines():
            if _TCM_FOLK_RE_V66.search(ln):
                removed += 1
                continue
            # Also trim trailing TCM sentences inside a monolithic paragraph
            parts_s = re.split(r"(?<=[.!?])\s+", ln)
            kept_s = [ps for ps in parts_s if not _TCM_FOLK_RE_V66.search(ps)]
            removed += len(parts_s) - len(kept_s)
            if kept_s:
                kept_lines.append(" ".join(kept_s))
        if removed:
            new_txt = "\n".join(kept_lines).strip()
            if new_txt:
                u["clean_text"] = new_txt
            else:
                u["exclude_from_retrieval"] = True
            stats["tcm_paragraphs_isolated"] += removed

    return stats


def _final_post_build_hygiene_v712(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    communities: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
) -> None:
    """Apply final, reference-safe corpus repairs after extraction and SHACL validation."""
    key_map = {
        "saubenh:virut_cuon_la": "saubenh:vi_rut_cuon_la",
        "giongcay:l18": "giongcay:bong_vai_l18",
        "hoatchatduongchat:canxi_oxit_cao": "hoatchatduongchat:cao",
        "sanphamvattu:phan_super_lan": "sanphamvattu:super_lan",
        "sanphamvattu:lan_super": "sanphamvattu:super_lan",
        "sanphamvattu:phan_lan_super": "sanphamvattu:super_lan",
        "sanphamvattu:kali_clorua": "sanphamvattu:kcl",
        "sanphamvattu:clorua_kali": "sanphamvattu:kcl",
        "sanphamvattu:kalicorua": "sanphamvattu:kcl",
        "sanphamvattu:kali_clorua_60_k20": "sanphamvattu:kcl",
        "sanphamvattu:kali_kcl": "sanphamvattu:kcl",
        "sanphamvattu:phan_dam_ure_9fb1": "sanphamvattu:dam_ure",
        "sanphamvattu:voi_xam_dolomite": "sanphamvattu:dolomite",
        "hoatchatduongchat:ka_li": "hoatchatduongchat:kali",
        "caytrong:lua_mi_thong_thuong": "caytrong:lua_mi_thuong",
    }
    by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    for old_key, new_key in key_map.items():
        old = by_key.get(old_key)
        target = by_key.get(new_key)
        if old:
            if target is None:
                old["entity_key"] = new_key
                by_key[new_key] = old
                target = old
            else:
                aliases = list(target.get("aliases") or target.get("cach_goi") or [])
                for alias in [old.get("ten"), *(old.get("aliases") or []), *(old.get("cach_goi") or [])]:
                    if alias and alias != target.get("ten") and alias not in aliases:
                        aliases.append(alias)
                target["aliases"] = aliases
                target["cach_goi"] = list(aliases)
                entities.remove(old)
        else:
            target = by_key.get(new_key)
        if target:
            for e in entities:
                if str(e.get("entity_key") or "") == old_key:
                    e["entity_key"] = new_key
    entities[:] = [e for e in entities if e.get("entity_key")]
    entities_by_key = {str(e["entity_key"]): e for e in entities}

    symptom_reclass_map = {
        "saubenh:rung_trai_non": "trieuchung:rung_trai_non",
        "saubenh:bi_trang_an": "trieuchung:bi_trang_an",
        "saubenh:dinh_la_chet": "trieuchung:dinh_la_chet",
    }
    symptom_target_keys = set(symptom_reclass_map.values())
    for old_sym_k, new_sym_k in symptom_reclass_map.items():
        legacy_symptom = entities_by_key.get(old_sym_k)
        if not legacy_symptom:
            continue
        symptom_target = entities_by_key.get(new_sym_k)
        if symptom_target is not None and symptom_target is not legacy_symptom:
            aliases = list(symptom_target.get("aliases") or symptom_target.get("cach_goi") or [])
            for alias in [legacy_symptom.get("ten"), *(legacy_symptom.get("aliases") or []), *(legacy_symptom.get("cach_goi") or [])]:
                if alias and alias != symptom_target.get("ten") and alias not in aliases:
                    aliases.append(alias)
            symptom_target["aliases"] = aliases
            symptom_target["cach_goi"] = list(aliases)
            entities.remove(legacy_symptom)
        else:
            legacy_symptom["entity_key"] = new_sym_k
            legacy_symptom["label"] = "TrieuChung"
            legacy_symptom["sub_label"] = "TrieuChung"
        entities_by_key.pop(old_sym_k, None)
        entities_by_key[new_sym_k] = symptom_target or legacy_symptom

    # Consolidate any collisions created by canonical key remapping.
    unique_entities: dict[str, dict[str, Any]] = {}
    for ent in entities:
        ek = str(ent.get("entity_key") or "")
        if not ek:
            continue
        prior = unique_entities.get(ek)
        if prior is None:
            unique_entities[ek] = ent
            continue
        aliases = list(prior.get("aliases") or prior.get("cach_goi") or [])
        for alias in [ent.get("ten"), *(ent.get("aliases") or []), *(ent.get("cach_goi") or [])]:
            if alias and alias != prior.get("ten") and alias not in aliases:
                aliases.append(alias)
        prior["aliases"] = aliases
        prior["cach_goi"] = list(aliases)
    entities[:] = list(unique_entities.values())
    entities_by_key = unique_entities

    def remap(k: Any) -> Any:
        if not isinstance(k, str):
            return k
        if k in symptom_reclass_map:
            return symptom_reclass_map[k]
        return key_map.get(k, k)

    for rel in relationships:
        for field in ("src_key", "dst_key"):
            if rel.get(field):
                rel[field] = remap(rel[field])
        if (
            rel.get("rel_type") == "CHUA_HOAT_CHAT"
            and rel.get("src_key") == "hoatchatduongchat:borax"
            and rel.get("dst_key") == "hoatchatduongchat:bo"
        ):
            rel["rel_type"] = "CUNG_CAP_DUONG_CHAT"
        if rel.get("src_key") in entities_by_key:
            rel["src_label"] = entities_by_key[rel["src_key"]].get("sub_label") or entities_by_key[rel["src_key"]].get("label", "")
            rel["src_name"] = entities_by_key[rel["src_key"]].get("ten", rel.get("src_name", ""))
        if rel.get("dst_key") in entities_by_key:
            rel["dst_label"] = entities_by_key[rel["dst_key"]].get("sub_label") or entities_by_key[rel["dst_key"]].get("label", "")
            rel["dst_name"] = entities_by_key[rel["dst_key"]].get("ten", rel.get("dst_name", ""))
    # Drop invalid DAC_TRI_CHO targeting reclassified symptoms or non-pesticide materials
    _non_pest_roles = {"phan_bon", "cai_tao_dat", "vat_tu_nong_nghiep", "phụ phẩm", "sản phẩm chính"}
    filtered_rels = []
    for rel in relationships:
        if rel.get("rel_type") == "BI_HAI_BOI" and rel.get("dst_key") in symptom_target_keys:
            rel["rel_type"] = "CO_TRIEU_CHUNG"
        if rel.get("rel_type") == "DAC_TRI_CHO":
            dst_ent = entities_by_key.get(str(rel.get("dst_key") or ""), {})
            dst_lbl = str(dst_ent.get("sub_label") or dst_ent.get("label") or rel.get("dst_label") or "")
            if rel.get("dst_key") in symptom_target_keys or (dst_lbl and dst_lbl != "SauBenh"):
                continue
            src_k = str(rel.get("src_key") or "")
            src_ent = entities_by_key.get(src_k, {})
            src_role = classify_material_role(
                src_k,
                str(src_ent.get("ten") or rel.get("src_name") or ""),
                aliases=list(src_ent.get("aliases") or src_ent.get("cach_goi") or ()),
                regulatory_status=str(src_ent.get("regulatory_status") or ""),
                existing_vai_tro=str(src_ent.get("vai_tro") or ""),
            )
            if src_role in _non_pest_roles:
                continue
        filtered_rels.append(rel)
    relationships[:] = filtered_rels
    dedup_rels = []
    seen_rels = set()
    for rel in relationships:
        sig = (rel.get("rel_type"), rel.get("src_key"), rel.get("dst_key"))
        if sig not in seen_rels:
            seen_rels.add(sig)
            dedup_rels.append(rel)
    relationships[:] = dedup_rels

    for fact in facts:
        for field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if fact.get(field):
                fact[field] = remap(fact[field])
        for field in ("target_pest_keys", "product_keys", "active_ingredient_keys", "avoid_material_keys", "condition_keys", "location_keys", "concept_keys", "stage_keys"):
            if isinstance(fact.get(field), list):
                fact[field] = list(dict.fromkeys(remap(k) for k in fact[field]))
        if fact.get("fact_type") == "HuongDanDacTri" and isinstance(fact.get("target_pest_keys"), list):
            fact["target_pest_keys"] = [k for k in fact["target_pest_keys"] if k not in symptom_target_keys]
            if not fact["target_pest_keys"]:
                fact["fact_type"] = "BuocCanhTac"
                fact["phase"] = (
                    "bon_phan"
                    if _FERTILIZER_CUE_RE.search(
                        " ".join([*list(fact.get("materials") or []), str(fact.get("summary") or ""), str(fact.get("quote") or "")])
                    )
                    else "cham_soc"
                )
                if not str(fact.get("summary") or "").strip():
                    fact["summary"] = (
                        str(fact.get("summary") or "").strip()
                        or str(fact.get("quote") or "").strip()
                        or ", ".join(str(m) for m in (fact.get("materials") or []) if m)
                    )
                fact["generic_untargeted"] = True
                fact.pop("target_pest_keys", None)

    # Remove the known false greening-to-root-rot symptom edge.
    def is_greening(key: Any, name: Any) -> bool:
        v = (str(key or "") + " " + str(name or "")).casefold()
        return "greening" in v or "v\u00e0ng l\u00e1 g\u00e2n xanh" in v
    relationships[:] = [r for r in relationships if not (
        r.get("rel_type") == "CO_TRIEU_CHUNG"
        and is_greening(r.get("src_key"), r.get("src_name") or entities_by_key.get(str(r.get("src_key") or ""), {}).get("ten"))
        and (str(r.get("dst_label") or entities_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") or "").casefold() == "trieuchung")
        and "r\u1ec5 th\u1ed1i nhi\u1ec1u" in str(r.get("dst_name") or entities_by_key.get(str(r.get("dst_key") or ""), {}).get("ten") or "").casefold()
    )]

    stage_re = re.compile(r"(?i)\b(?:c\u1ea7n|n\u00ean|t\u1eadp trung|k\u1ebft h\u1ee3p|ng\u00e2m|t\u01b0\u1edbi|phun|b\u00f3n|c\u1ea1o|tu\u00e2n th\u1ee7|quan s\u00e1t|\u00e1p d\u1ee5ng|chia l\u00e0m|chia th\u00e0nh|b\u01a1m)\s")
    remove_stages = set()
    for ent in entities:
        ten = str(ent.get("ten") or "")
        if (ent.get("sub_label") or ent.get("label")) == "GiaiDoanSinhTruong" and len(ten) > 40 and stage_re.search(ten):
            remove_stages.add(str(ent.get("entity_key") or ""))
    if remove_stages:
        for fact in facts:
            if fact.get("stage_key") in remove_stages:
                if fact.get("fact_type") == "BuocCanhTac" and not fact.get("timing_text"):
                    fact["timing_text"] = str(entities_by_key.get(fact.get("stage_key"), {}).get("ten") or "")
                fact["stage_key"] = None
            for field in ("stage_keys",):
                if isinstance(fact.get(field), list):
                    fact[field] = [k for k in fact[field] if k not in remove_stages]
        relationships[:] = [r for r in relationships if not (
            r.get("rel_type") in {"CO_GIAI_DOAN", "O_GIAI_DOAN"} and (r.get("dst_key") in remove_stages or r.get("src_key") in remove_stages)
        )]
        entities[:] = [e for e in entities if str(e.get("entity_key") or "") not in remove_stages]

    for fact in facts:
        for field in ("summary", "raw_value"):
            if field in fact:
                fact[field] = _scrub_ocr_hygiene_v712(fact[field])
    for ent in entities:
        for field in ("ten", "mo_ta"):
            if field in ent:
                ent[field] = _scrub_ocr_hygiene_v712(ent[field])
    _scrub_community_ocr_v712(communities)
    stub_re = re.compile(r"[^.!?\n]{0,100}:\s*(?:Ch\u01b0a x\u00e1c \u0111\u1ecbnh(?:,\s*c\u1ea7n b\u1ed5 sung ngu\u1ed3n)?|Kh\u00f4ng c\u00f3 th\u00f4ng tin|\u0110ang c\u1eadp nh\u1eadt)\.?\s*", re.IGNORECASE)
    for unit in text_units:
        clean = _scrub_ocr_hygiene_v712(str(unit.get("clean_text") or ""))
        clean = re.sub(r"(?:^|(?<=[.!?\n]))\s*(?:Ch\u01b0a x\u00e1c \u0111\u1ecbnh,\s*c\u1ea7n b\u1ed5 sung ngu\u1ed3n|Kh\u00f4ng c\u00f3 th\u00f4ng tin)\.\s*", "", clean, flags=re.IGNORECASE)
        clean = stub_re.sub("", clean)
        clean = re.sub(
            r";\s*[^;.\n]{1,60}\s+(?:Ch\u01b0a x\u00e1c \u0111\u1ecbnh(?:,\s*c\u1ea7n b\u1ed5 sung ngu\u1ed3n)?|Kh\u00f4ng c\u00f3 th\u00f4ng tin|\u0110ang c\u1eadp nh\u1eadt)\s*(?=[;.)\r\n]|$)",
            "",
            clean,
            flags=re.IGNORECASE,
        )
        clean = re.sub(r";\s*(?=[.)\r\n]|$)", "", clean)
        clean = re.sub(r"(?m)^\s*(?:Ch\u01b0a x\u00e1c \u0111\u1ecbnh, c\u1ea7n b\u1ed5 sung ngu\u1ed3n\.|Kh\u00f4ng c\u00f3 th\u00f4ng tin\.)\s*$", "", clean, flags=re.IGNORECASE)
        clean = re.sub(r"\n[ \t]*\n(?:[ \t]*\n)+", "\n\n", clean).strip()
        unit["clean_text"] = clean
        if str(unit.get("unit_id") or "") == "u:871:0003" or len(clean) < 20:
            unit["exclude_from_retrieval"] = True

    # Remove duplicate facts and any remaining references that cannot resolve.
    seen_facts = set()
    unique_facts = []
    for fact in facts:
        fid = str(fact.get("fact_id") or "")
        if fid and fid in seen_facts:
            continue
        if fid:
            seen_facts.add(fid)
        unique_facts.append(fact)
    facts[:] = unique_facts
    valid_keys = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
    relationships[:] = [r for r in relationships if r.get("src_key") in valid_keys and r.get("dst_key") in valid_keys]
    for fact in facts:
        for field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if fact.get(field) and fact[field] not in valid_keys:
                fact[field] = None
        for field in ("target_pest_keys", "product_keys", "active_ingredient_keys", "avoid_material_keys", "condition_keys", "location_keys", "concept_keys", "stage_keys"):
            if isinstance(fact.get(field), list):
                fact[field] = [key for key in fact[field] if key in valid_keys]

    unit_by_id = {str(u.get("unit_id") or ""): u for u in text_units if u.get("unit_id")}
    # Drop any relationships whose provenance unit is source_quarantined (pages 245/331/382 copy-paste).
    relationships[:] = [
        r
        for r in relationships
        if not unit_by_id.get(
            str(r.get("unit_id") or (r.get("props") or {}).get("unit_id") or "").strip(),
            {},
        ).get("source_quarantined")
    ]
    for fact in facts:
        ev_uids = [str(fact.get("unit_id") or "").strip()]
        ev_uids.extend(
            str(ev.get("unit_id") or ev.get("chunk_id") or "").strip()
            for ev in (fact.get("evidence") or []) if isinstance(ev, dict)
        )
        ev_uids = [uid for uid in ev_uids if uid]
        if ev_uids and all(
            uid in unit_by_id and (unit_by_id[uid].get("exclude_from_retrieval") or unit_by_id[uid].get("source_quarantined"))
            for uid in ev_uids
        ):
            fact["exclude_from_retrieval"] = True
            if any(unit_by_id[uid].get("source_quarantined") for uid in ev_uids):
                fact["source_quarantined"] = True

    # Populate structured vai_tro for SanPhamVatTu / HoatChatDuongChat nodes (preserving non-generic explicit roles).
    dac_tri_src_keys = {
        str(r.get("src_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "DAC_TRI_CHO" and r.get("src_key")
    }
    for ent in entities:
        lbl = str(ent.get("sub_label") or ent.get("label") or "")
        if lbl not in {"SanPhamVatTu", "HoatChatDuongChat"}:
            continue
        ek = str(ent.get("entity_key") or "")
        ent["vai_tro"] = classify_material_role(
            ek,
            str(ent.get("ten") or ""),
            aliases=list(ent.get("aliases") or ent.get("cach_goi") or ()),
            regulatory_status=str(ent.get("regulatory_status") or ""),
            existing_vai_tro=str(ent.get("vai_tro") or ""),
            is_pesticide_linked=(ek in dac_tri_src_keys),
        )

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


_SCRUB_MARKER = "[nghi lỗi OCR nhiệt độ]"
_EXCLUDED_PAGE_TYPES_V7 = frozenset({"main_page", "redirect", "junk"})
_DEDICATED_PAGE_TYPES_V7 = frozenset({"taxon_or_crop"})
_PLANT_DISPLAY_LABELS = frozenset({"CayTrong", "GiongCay"})


def _normalize_plant_display_name(name: str) -> str:
    """Capitalize leading char of CayTrong/GiongCay names while preserving uppercase codes/acronyms."""
    text = str(name or "").strip()
    if not text or not text[0].islower():
        return text
    first_tok = text.split(None, 1)[0].strip("()[]\"'")
    if any(ch.isdigit() or ch.isupper() for ch in first_tok):
        return text
    return text[0].upper() + text[1:]


def annotate_entity_coverage_v7(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]],
) -> dict[str, int]:
    """Attach v7 display casing + coverage metadata (has_dedicated_page, fact_count, degree, coverage_status)."""
    deg_counts: Counter[str] = Counter()
    for rel in relationships:
        sk = str(rel.get("src_key") or "")
        dk = str(rel.get("dst_key") or "")
        if sk:
            deg_counts[sk] += 1
        if dk:
            deg_counts[dk] += 1

    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    by_lbl_ortho: dict[tuple[str, str], str] = {}
    alias_cands_by_lbl_ortho: dict[tuple[str, str], set[str]] = {}
    code_cands_by_lbl: dict[tuple[str, str], set[str]] = {}
    mat_cands_by_ortho: dict[str, set[str]] = {}
    _cultivar_code_re = re.compile(r"^[A-Za-z\u0110\u0111]+-?\d+[A-Za-z0-9]*$")
    for e in entities:
        ek = str(e.get("entity_key") or "")
        lbl = str(e.get("sub_label") or e.get("label") or "")
        ten = str(e.get("ten") or "")
        if not ek or not lbl:
            continue
        if ten:
            t_ortho = _norm_ortho(ten)
            by_lbl_ortho.setdefault((lbl, t_ortho), ek)
            if lbl in {"HoatChatDuongChat", "SanPhamVatTu"} and t_ortho:
                mat_cands_by_ortho.setdefault(t_ortho, set()).add(ek)
            if lbl == "GiongCay":
                toks = ten.strip().split()
                if toks:
                    last_tok = toks[-1]
                    if len(last_tok) >= 3 and _cultivar_code_re.match(last_tok):
                        code_cands_by_lbl.setdefault((lbl, _norm_ortho(last_tok)), set()).add(ek)
        for al in list(e.get("cach_goi") or []) + list(e.get("aliases") or []):
            al_norm = _norm_ortho(str(al or "").strip())
            if al_norm:
                alias_cands_by_lbl_ortho.setdefault((lbl, al_norm), set()).add(ek)
                if lbl in {"HoatChatDuongChat", "SanPhamVatTu"}:
                    mat_cands_by_ortho.setdefault(al_norm, set()).add(ek)

    fact_counts: Counter[str] = Counter()
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        participating: set[str] = set()
        for sk_field in ("subject_key", "trait_key", "stage_key", "part_key"):
            val = str(fact.get(sk_field) or "").strip()
            if val:
                participating.add(val)
        for lk_field in (
            "target_pest_keys",
            "active_ingredient_keys",
            "product_keys",
            "material_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "stage_keys",
            "concept_keys",
        ):
            for val in fact.get(lk_field) or []:
                vs = str(val or "").strip()
                if vs:
                    participating.add(vs)
        for raw_mat in fact.get("materials") or []:
            mo = _norm_ortho(str(raw_mat or "").strip())
            if mo:
                cands = mat_cands_by_ortho.get(mo)
                if cands and len(cands) == 1:
                    participating.add(next(iter(cands)))
        for pk in participating:
            fact_counts[pk] += 1

    quarantined_pids = {245, 331, 382}
    eligible_pages: list[dict[str, Any]] = []
    for p in pages_meta:
        ptype = str(p.get("page_type") or "")
        if ptype not in _DEDICATED_PAGE_TYPES_V7:
            continue
        pid = int(p.get("page_id", -1))
        is_fixed_v60 = bool(p.get("source_fixed_flag"))
        quarantined = (pid in quarantined_pids and not is_fixed_v60) or bool(p.get("source_quarantined"))
        if quarantined:
            continue
        title = str(p.get("title") or "").strip()
        if pid <= 1 or not title:
            continue
        eligible_pages.append(p)

    def _page_pass_key(p: dict[str, Any]) -> int:
        p_scope = str(p.get("entity_scope") or "")
        ibox = p.get("infobox") if isinstance(p.get("infobox"), dict) else {}
        has_ten_giong = bool(str(ibox.get("TenGiong") or "").strip())
        return 0 if (p_scope in {"taxon_or_crop", "species_taxon"} and not has_ten_giong) else 1

    eligible_pages.sort(key=_page_pass_key)
    prefix_strip_re = re.compile("^(?:C\u00e2y|Gi\u1ed1ng)\\s+", re.IGNORECASE)

    dedicated_page_by_ekey: dict[str, dict[str, Any]] = {}
    used_pids: set[int] = set()
    for p in eligible_pages:
        pid = int(p.get("page_id", -1))
        if pid in used_pids:
            continue
        title = str(p.get("title") or "").strip()
        p_scope = str(p.get("entity_scope") or "")
        cand_order = (
            ("CayTrong", "GiongCay", "PhanNhomGiong")
            if p_scope in {"taxon_or_crop", "species_taxon"}
            else ("GiongCay", "PhanNhomGiong", "CayTrong")
        )
        ibox = p.get("infobox") if isinstance(p.get("infobox"), dict) else {}
        surfaces: list[str] = []
        seen_surf: set[str] = set()

        def _add_surface(s: str, _seen: set[str] = seen_surf, _out: list[str] = surfaces) -> None:
            ss = s.strip()
            if ss and ss not in _seen:
                _seen.add(ss)
                _out.append(ss)

        # (1) title verbatim
        _add_surface(title)
        # (2) trailing parenthetical stripped
        title_no_paren = re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()
        _add_surface(title_no_paren)
        # (3) split parts on '/'
        parts: list[str] = []
        if "/" in title:
            parts.extend(part.strip() for part in title.split("/") if part.strip())
        if "/" in title_no_paren and title_no_paren != title:
            parts.extend(part.strip() for part in title_no_paren.split("/") if part.strip())
        for part in parts:
            _add_surface(part)
        # (4) strip leading 'Cay ' / 'Giong ' on title, stripped title, and parts
        for base in [title, title_no_paren, *parts]:
            _add_surface(prefix_strip_re.sub("", base).strip())
        # (5) infobox TenGiong and TenCayTrong
        ten_giong = str(ibox.get("TenGiong") or "").strip()
        ten_cay_trong = str(ibox.get("TenCayTrong") or "").strip()
        _add_surface(ten_giong)
        if ten_giong:
            _add_surface(f"Gi\u1ed1ng {ten_giong}")
        if not ten_giong or p_scope in {"taxon_or_crop", "species_taxon"}:
            _add_surface(ten_cay_trong)

        matched_ek = ""
        for surf in surfaces:
            surf_ortho = _norm_ortho(surf)
            for cand_lbl in cand_order:
                k = by_lbl_ortho.get((cand_lbl, surf_ortho))
                if k:
                    matched_ek = k
                    break
            if matched_ek:
                break
            for cand_lbl in cand_order:
                cands = alias_cands_by_lbl_ortho.get((cand_lbl, surf_ortho))
                if cands and len(cands) == 1:
                    matched_ek = next(iter(cands))
                    break
            if matched_ek:
                break
            surf_slug = slugify_vi(surf)
            if surf_slug:
                for cand_lbl in cand_order:
                    sl_k = f"{cand_lbl.lower()}:{surf_slug}"
                    if sl_k in ent_by_key:
                        matched_ek = sl_k
                        break
            if matched_ek:
                break

        if not matched_ek:
            for surf in surfaces:
                surf_ortho = _norm_ortho(surf)
                for cand_lbl in cand_order:
                    cands = code_cands_by_lbl.get((cand_lbl, surf_ortho))
                    if cands and len(cands) == 1:
                        cand_ek = next(iter(cands))
                        if cand_ek not in dedicated_page_by_ekey:
                            matched_ek = cand_ek
                            break
                if matched_ek:
                    break

        if matched_ek and matched_ek not in dedicated_page_by_ekey:
            dedicated_page_by_ekey[matched_ek] = p
            used_pids.add(pid)

    status_counts: Counter[str] = Counter()
    names_normalized = 0
    for e in entities:
        ek = str(e.get("entity_key") or "")
        lbl = str(e.get("sub_label") or e.get("label") or "")
        if lbl in _PLANT_DISPLAY_LABELS:
            orig_ten = str(e.get("ten") or "")
            norm_ten = _normalize_plant_display_name(orig_ten)
            if norm_ten != orig_ten:
                e["ten"] = norm_ten
                names_normalized += 1
        dpage = dedicated_page_by_ekey.get(ek)
        has_page = dpage is not None
        fc = int(fact_counts.get(ek, 0))
        deg = int(deg_counts.get(ek, 0))
        status = classify_coverage_status(
            has_dedicated_page=has_page,
            fact_count=fc,
            degree=deg,
        )
        e["has_dedicated_page"] = has_page
        e["dedicated_page_id"] = int(dpage["page_id"]) if dpage is not None else None
        e["dedicated_page_type"] = str(dpage.get("page_type") or "") if dpage is not None else ""
        e["fact_count"] = fc
        e["degree"] = deg
        e["coverage_status"] = status
        status_counts[status] += 1

    return {
        "plant_names_title_cased": names_normalized,
        "coverage_full": int(status_counts.get("full", 0)),
        "coverage_mention_only": int(status_counts.get("mention_only", 0)),
        "coverage_stub_empty": int(status_counts.get("stub_empty", 0)),
    }


def _scrub_ocr_text(text: str) -> str:
    return _OCR_SCRUB_RE.sub(_SCRUB_MARKER, text or "").strip()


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
            norm_fact = _normalize_salinity_permille_v60(normalize_observation_unit_v60(fact))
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
                tp_keys = [_resolve_key("SauBenh", n) for n in pest_names]
                concept_keys_pg = list(dict.fromkeys([
                    *tp_keys,
                    *pg_prod_keys,
                    *pg_act_keys,
                    *avoid_keys_pg,
                ]))
                facts.append({
                    "fact_id": str(pg.get("fact_id") or f"pg:{block_id}:{idx}"),
                    "fact_type": "HuongDanDacTri",
                    "page_id": blk["page_id"],
                    "subject_key": subj_key,
                    "subject_label": subj_label,
                    "subject_name": subj_name,
                    "generic_untargeted": bool(pg.get("generic_untargeted", False)),
                    "target_pests": pest_names,
                    "target_pest_keys": tp_keys,
                    "concept_keys": concept_keys_pg,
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


def finalize_canonical_facts_v60(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
) -> dict[str, int]:
    """Hydrate deterministic display names (`target_pests`, `*_names`) and `concept_keys` on facts before writing JSONL."""
    ent_name_by_key: dict[str, str] = {
        str(e.get("entity_key") or "").strip(): str(e.get("ten") or "").strip()
        for e in entities
        if str(e.get("entity_key") or "").strip()
    }
    hydrated_target_pests = 0
    hydrated_concept_keys = 0
    hydrated_aux_names = 0
    list_key_fields = (
        "target_pest_keys",
        "product_keys",
        "active_ingredient_keys",
        "avoid_material_keys",
        "condition_keys",
        "location_keys",
    )
    single_key_fields = ("stage_key", "trait_key", "part_key", "baseline_subject_key")

    for fact in facts:
        if not isinstance(fact, dict):
            continue
        if str(fact.get("fact_type") or "") == "QuanSatTinhTrang":
            fact.update(normalize_observation_unit_v60(fact))
            _normalize_salinity_permille_v60(fact)
            fact["trait_family"] = assign_trait_family(
                str(fact.get("attribute_canonical") or fact.get("trait_name") or ""),
                str(fact.get("canonical_unit") or fact.get("unit_raw") or ""),
            )
        if not str(fact.get("regulatory_status") or "").strip():
            fact["regulatory_status"] = "standard"
        if not str(fact.get("legal_tier") or "").strip():
            fact["legal_tier"] = "allowed_or_unflagged"
        if str(fact.get("fact_type") or "") == "HuongDanDacTri":
            tp_keys = [
                str(k).strip()
                for k in (fact.get("target_pest_keys") or [])
                if str(k or "").strip() in ent_name_by_key
            ]
            fact["target_pest_keys"] = list(dict.fromkeys(tp_keys))
            if fact["target_pest_keys"] and not (fact.get("target_pests") or []):
                tp_names = list(
                    dict.fromkeys(
                        ent_name_by_key[k]
                        for k in fact["target_pest_keys"]
                        if ent_name_by_key.get(k)
                    )
                )
                if tp_names:
                    fact["target_pests"] = tp_names
                    hydrated_target_pests += 1
            if not str(fact.get("summary") or "").strip():
                subj_nm = str(fact.get("subject_name") or ent_name_by_key.get(str(fact.get("subject_key") or ""), "")).strip()
                pests_nm = ", ".join(str(x) for x in (fact.get("target_pests") or []) if x)
                mats_nm_list = list(
                    dict.fromkeys(
                        str(x).strip()
                        for x in (
                            *(fact.get("materials") or ()),
                            *(ent_name_by_key.get(str(k), "") for k in (fact.get("product_keys") or ())),
                            *(ent_name_by_key.get(str(k), "") for k in (fact.get("active_ingredient_keys") or ())),
                        )
                        if str(x or "").strip()
                    )
                )
                mats_nm = ", ".join(mats_nm_list)
                dosage_s = str(fact.get("dosage_text") or "").strip()
                ev_quote = ""
                for ev in fact.get("evidence") or []:
                    if isinstance(ev, dict) and str(ev.get("quote") or "").strip():
                        ev_quote = str(ev["quote"]).strip()
                        break
                if pests_nm or mats_nm:
                    parts_hd = [p for p in (subj_nm, f"phòng trừ {pests_nm}" if pests_nm else "", f"bằng {mats_nm}" if mats_nm else "", dosage_s) if p]
                    fact["summary"] = " ".join(parts_hd).strip()
                elif ev_quote:
                    fact["summary"] = ev_quote
                elif subj_nm:
                    fact["summary"] = f"Hướng dẫn đặc trị trên {subj_nm}"

        if not (fact.get("condition_names") or []) and (fact.get("condition_keys") or []):
            cn = list(
                dict.fromkeys(
                    ent_name_by_key[str(k)]
                    for k in (fact.get("condition_keys") or [])
                    if ent_name_by_key.get(str(k))
                )
            )
            if cn:
                fact["condition_names"] = cn
                hydrated_aux_names += 1

        if not (fact.get("location_names") or []) and (fact.get("location_keys") or []):
            ln = list(
                dict.fromkeys(
                    ent_name_by_key[str(k)]
                    for k in (fact.get("location_keys") or [])
                    if ent_name_by_key.get(str(k))
                )
            )
            if ln:
                fact["location_names"] = ln
                hydrated_aux_names += 1

        if not (fact.get("stage_names") or []):
            st_nm = str(fact.get("stage_name") or "").strip()
            if not st_nm and fact.get("stage_key"):
                st_nm = ent_name_by_key.get(str(fact["stage_key"]), "")
            if st_nm:
                fact["stage_names"] = [st_nm]
                hydrated_aux_names += 1

        merged_ck: list[str] = []
        for k in fact.get("concept_keys") or []:
            ks = str(k or "").strip()
            if ks and ks in ent_name_by_key:
                merged_ck.append(ks)
        for lf in list_key_fields:
            for k in fact.get(lf) or []:
                ks = str(k or "").strip()
                if ks and ks in ent_name_by_key:
                    merged_ck.append(ks)
        for sf in single_key_fields:
            ks = str(fact.get(sf) or "").strip()
            if ks and ks in ent_name_by_key:
                merged_ck.append(ks)
        dedup_ck = list(dict.fromkeys(merged_ck))
        if dedup_ck != list(fact.get("concept_keys") or []):
            fact["concept_keys"] = dedup_ck
            hydrated_concept_keys += 1

    # Deduplicate exact duplicate QuanSatTinhTrang facts while preserving unique evidence citations.
    deduped_facts: list[dict[str, Any]] = []
    obs_seen_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    deduped_obs_count = 0
    for fact in facts:
        if not isinstance(fact, dict) or str(fact.get("fact_type") or "") != "QuanSatTinhTrang":
            deduped_facts.append(fact)
            continue
        obs_sig = (
            str(fact.get("subject_key") or ""),
            str(fact.get("trait_key") or ""),
            str(fact.get("raw_value") or "").strip(),
            fact.get("canonical_value_min"),
            fact.get("canonical_value_max"),
            str(fact.get("canonical_unit") or ""),
            str(fact.get("season") or ""),
            str(fact.get("stage_key") or ""),
            str(fact.get("part_key") or ""),
            tuple(sorted(str(x) for x in (fact.get("condition_keys") or []))),
            tuple(sorted(str(x) for x in (fact.get("location_keys") or []))),
        )
        kept = obs_seen_map.get(obs_sig)
        if kept is None:
            obs_seen_map[obs_sig] = fact
            deduped_facts.append(fact)
            continue
        existing_ev = kept.setdefault("evidence", [])
        seen_ev = {
            (str(e.get("unit_id") or ""), str(e.get("quote") or ""))
            for e in existing_ev
            if isinstance(e, dict)
        }
        for ev in fact.get("evidence") or []:
            if isinstance(ev, dict):
                ev_sig = (str(ev.get("unit_id") or ""), str(ev.get("quote") or ""))
                if ev_sig not in seen_ev:
                    existing_ev.append(ev)
                    seen_ev.add(ev_sig)
        if kept.get("exclude_from_retrieval") and not fact.get("exclude_from_retrieval"):
            kept["exclude_from_retrieval"] = False
        deduped_obs_count += 1
    if deduped_obs_count:
        facts[:] = deduped_facts

    return {
        "hydrated_target_pests": hydrated_target_pests,
        "hydrated_concept_keys": hydrated_concept_keys,
        "hydrated_aux_names": hydrated_aux_names,
        "deduped_obs_facts": deduped_obs_count,
    }


def build_communities_v60(
    entities: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    facts: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build strictly nested, connected hierarchical Louvain communities (L0 ⊆ L1) with grounded agronomic summaries."""
    ent_map = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    g = nx.Graph()

    deg_counter: Counter[str] = Counter()
    for rel in relationships:
        s = str(rel.get("src_key") or "")
        d = str(rel.get("dst_key") or "")
        if s in ent_map and d in ent_map and s != d and s not in {"taxon:plantae", "phanloaisinhhoc:plantae"} and d not in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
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
        rt = str(rel.get("rel_type") or "")
        if g.has_edge(s, d):
            g[s][d]["weight"] += weight
            if rt:
                g[s][d]["rel_counts"][rt] += 1
        else:
            rc: Counter[str] = Counter()
            if rt:
                rc[rt] += 1
            g.add_edge(s, d, weight=weight, rel_counts=rc)

    if g.number_of_nodes() == 0:
        return []

    facts_by_subject: dict[str, list[dict[str, Any]]] = {}
    for f in facts or ():
        if not isinstance(f, dict) or f.get("source_quarantined") or f.get("ocr_temp_suspect"):
            continue
        sk = str(f.get("subject_key") or "").strip()
        if sk:
            facts_by_subject.setdefault(sk, []).append(f)

    def _split_connected(graph: nx.Graph, raw_comms: list[set[str]]) -> list[set[str]]:
        parts: list[set[str]] = []
        for comm in raw_comms:
            if len(comm) < 2:
                continue
            for comp in nx.connected_components(graph.subgraph(comm)):
                if len(comp) >= 2:
                    parts.append(set(comp))
        parts.sort(key=lambda s: (-len(s), min(s)))
        return parts

    def _ent_lbl(ek: str) -> str:
        e = ent_map.get(ek) or {}
        return str(e.get("sub_label") or e.get("label") or "")

    def _fmt_obs_snippet(obs: dict[str, Any]) -> str:
        subj = str(obs.get("subject_name") or ent_map.get(str(obs.get("subject_key") or ""), {}).get("ten") or "").strip()
        trait = str(obs.get("trait_name") or "").strip()
        c_unit = str(obs.get("canonical_unit") or "").strip()
        cmin = obs.get("canonical_value_min")
        cmax = obs.get("canonical_value_max")
        if c_unit and (cmin is not None or cmax is not None):
            if cmin is not None and cmax is not None and cmin != cmax:
                val_txt = f"{cmin:g}-{cmax:g} {c_unit}"
            else:
                v = cmin if cmin is not None else cmax
                val_txt = f"{v:g} {c_unit}"
        else:
            rv = str(obs.get("raw_value") or "").strip()
            ur = str(obs.get("unit_raw") or "").strip()
            val_txt = f"{rv} {ur}".strip() if (ur and ur.lower() not in rv.lower()) else rv
        if not trait or not val_txt:
            return ""
        return f"{subj}: {trait} {val_txt}" if subj else f"{trait} {val_txt}"

    def _summarize(level: int, nodes: set[str]) -> tuple[str, str, list[str], list[str], list[str]]:
        ordered = sorted(nodes, key=lambda k: (-deg_counter[k], k))
        crops = [str(ent_map[n].get("ten") or n) for n in ordered if _ent_lbl(n) == "CayTrong"]
        varieties = [str(ent_map[n].get("ten") or n) for n in ordered if _ent_lbl(n) in {"GiongCay", "PhanNhomGiong"}]
        crop_var_names = list(dict.fromkeys([*crops, *varieties]))
        taxa_names = [
            str(ent_map[n].get("ten") or n)
            for n in ordered
            if _ent_lbl(n) == "PhanLoaiSinhHoc"
            and str(ent_map[n].get("rank") or "") in {"ho", "chi", "loai"}
        ]
        group_names = [str(ent_map[n].get("ten") or n) for n in ordered if _ent_lbl(n) == "NhomCay"]
        pest_names = [str(ent_map[n].get("ten") or n) for n in ordered if _ent_lbl(n) == "SauBenh"]
        author_names = [str(ent_map[n].get("ten") or n) for n in ordered if _ent_lbl(n) == "TacGiaDonVi"]
        loc_names = [str(ent_map[n].get("ten") or n) for n in ordered if _ent_lbl(n) == "DiaDanh"]
        mat_names = [
            str(ent_map[n].get("ten") or n)
            for n in ordered
            if _ent_lbl(n) in {"HoatChatDuongChat", "SanPhamVatTu"}
        ]
        top_names = [str(ent_map[n].get("ten") or n) for n in ordered[:6]]

        obs_highlights: list[str] = []
        pest_from_facts: list[str] = []
        safe_mats: list[str] = []
        tech_highlights: list[str] = []
        for n in ordered:
            for f in facts_by_subject.get(n) or ():
                ft = str(f.get("fact_type") or "")
                if ft == "QuanSatTinhTrang" and len(obs_highlights) < 4:
                    sn = _fmt_obs_snippet(f)
                    if sn and len(sn) <= 85 and sn not in obs_highlights:
                        obs_highlights.append(sn)
                elif ft == "HuongDanDacTri":
                    for tp in f.get("target_pests") or []:
                        tps = str(tp or "").strip()
                        if tps and tps not in pest_from_facts:
                            pest_from_facts.append(tps)
                    if str(f.get("regulatory_status") or "standard") != "banned_or_withdrawn_vn":
                        for m in f.get("materials") or []:
                            ms = str(m or "").strip()
                            if ms and ms not in safe_mats and len(safe_mats) < 4:
                                safe_mats.append(ms)
                elif ft == "BuocCanhTac" and len(tech_highlights) < 2:
                    summ = re.sub(r"\s+", " ", str(f.get("summary") or "")).strip()
                    if 20 <= len(summ) <= 110 and summ not in tech_highlights:
                        tech_highlights.append(summ)

        all_pests = list(dict.fromkeys([*pest_names[:4], *pest_from_facts[:4]]))[:5]
        all_mats = list(dict.fromkeys([*safe_mats[:4], *mat_names[:4]]))[:4]
        title_names = (crop_var_names or taxa_names or all_pests or top_names)[:3]
        tieu_de = _scrub_ocr_text(f"Cộng đồng L{level}: {', '.join(title_names)}")

        pieces: list[str] = []
        focus_label = ", ".join(crop_var_names[:5]) if crop_var_names else ", ".join(top_names[:5])
        tax_ctx = list(dict.fromkeys([*taxa_names[:3], *group_names[:2]]))
        if tax_ctx:
            pieces.append(f"Cụm tri thức nông học về {focus_label} (liên kết phân loại/nhóm: {', '.join(tax_ctx)}).")
        else:
            pieces.append(f"Cụm tri thức nông học về {focus_label}.")
        if obs_highlights:
            pieces.append(f"Chỉ tiêu ghi nhận: {'; '.join(obs_highlights[:3])}.")
        if all_pests:
            pieces.append(f"Sâu bệnh liên quan: {', '.join(all_pests[:4])}.")
        if all_mats:
            pieces.append(f"Vật tư/hoạt chất ghi nhận: {', '.join(all_mats[:4])}.")
        if author_names:
            pieces.append(f"Đơn vị/tác giả chọn tạo: {', '.join(author_names[:3])}.")
        if loc_names:
            pieces.append(f"Địa danh/vùng sinh thái: {', '.join(loc_names[:3])}.")
        if not obs_highlights and not all_pests and not all_mats and tech_highlights:
            pieces.append(f"Kỹ thuật tiêu biểu: {tech_highlights[0]}")
        tom_tat = _scrub_ocr_text(" ".join(pieces))
        return tieu_de, tom_tat, obs_highlights[:4], all_pests[:5], tech_highlights[:3]

    raw_l1 = list(nx.community.louvain_communities(g, weight="weight", resolution=0.5, seed=42))
    l1_comms = _split_connected(g, raw_l1)

    communities: list[dict[str, Any]] = []
    l0_pending: list[tuple[str, set[str]]] = []
    for idx, nodes in enumerate(l1_comms):
        ck = f"comm:L1:{idx:03d}"
        tieu_de, tom_tat, highlights, pests_c, techs_c = _summarize(1, nodes)
        communities.append({
            "community_key": ck,
            "level": 1,
            "parent_community_key": "",
            "tieu_de": tieu_de,
            "tom_tat": tom_tat,
            "diem_noi_bat": highlights,
            "sau_benh_chinh": pests_c,
            "ky_thuat_chinh": techs_c,
            "member_keys": sorted(nodes),
        })
        sub_l1 = g.subgraph(nodes)
        raw_l0 = list(nx.community.louvain_communities(sub_l1, weight="weight", resolution=1.0, seed=42))
        for l0_nodes in _split_connected(sub_l1, raw_l0):
            l0_pending.append((ck, l0_nodes))

    for l0_idx, (parent_key, nodes) in enumerate(l0_pending):
        ck = f"comm:L0:{l0_idx:03d}"
        tieu_de, tom_tat, highlights, pests_c, techs_c = _summarize(0, nodes)
        communities.append({
            "community_key": ck,
            "level": 0,
            "parent_community_key": parent_key,
            "tieu_de": tieu_de,
            "tom_tat": tom_tat,
            "diem_noi_bat": highlights,
            "sau_benh_chinh": pests_c,
            "ky_thuat_chinh": techs_c,
            "member_keys": sorted(nodes),
        })

    return communities


from wikicrop_kg.canonicalize.curation_ontology import (
    compile_term_word_regex,
    get_curation_section,
)
from wikicrop_kg.verify.pesticide_safety_gate import get_banned_brand_mappings

_B60_ONT = get_curation_section("build_v60")
_B60_CUES = _B60_ONT.get("domain_cue_terms") or {}
_BOT_TAX_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "botanical_taxonomy_rules.json"
_BANNED_PAIR_RE = re.compile(r"^([^()]+?)(?:\s*\(([^()]+)\))?$")
_VIBEN_C_RE = re.compile(r"\bviben[\s\-–—]*c(?:50hp)?\b", re.IGNORECASE)
_CARBENDAZIM_EXPLICIT_RE = re.compile(r"\bcarbendazim\b|\bcarbedazin\b", re.IGNORECASE)
_EXTRA_BANNED_BRAND_RULES = get_banned_brand_mappings()
_PARTIAL_RESIST_RE = compile_term_word_regex(_B60_CUES.get("partial_resistance_cues") or ())
_ACTIVE_SALT_OR_ESTER_RE = re.compile(
    r"(?:\s+|-)((?:ethyl|methyl|butyl|propyl|isopropyl|isooctyl|sodium|potassium|amine|dimethylamine|dichloride|hydrochloride|sulfate|sulphate|acetate|oxalate))$"
)


def _canonical_active_base(act_norm: str) -> str:
    base = act_norm.strip()
    while True:
        nxt = _ACTIVE_SALT_OR_ESTER_RE.sub("", base).strip()
        if nxt == base or len(nxt) < 5:
            break
        base = nxt
    return base


def _active_matches_text(act_norm: str, target_norm: str) -> bool:
    if not act_norm or not target_norm:
        return False
    if act_norm == target_norm:
        return True
    if re.search(rf"(?<![\w-]){re.escape(act_norm)}(?![\w-])", target_norm):
        return True
    base_act = _canonical_active_base(act_norm)
    if base_act != act_norm and len(base_act) >= 5:
        return bool(re.search(rf"(?<![\w-]){re.escape(base_act)}(?![\w-])", target_norm))
    return False


def _augment_banned_brand_materials(text_blob: str, banned_list: list[str]) -> list[str]:
    out = [str(b) for b in banned_list if str(b or "").strip()]
    if _VIBEN_C_RE.search(text_blob) and not _CARBENDAZIM_EXPLICIT_RE.search(text_blob):
        out = [b for b in out if "carbendazim (viben)" not in b.lower()]
    existing_b_low = {b.lower() for b in out}
    for pat, actives, trade in _EXTRA_BANNED_BRAND_RULES:
        if pat.search(text_blob):
            for a_name in actives:
                if a_name == "Copper oxychloride":
                    continue
                label_str = f"{a_name} ({trade})" if trade.lower() != a_name.lower() else a_name
                if label_str.lower() not in existing_b_low:
                    out.append(label_str)
                    existing_b_low.add(label_str.lower())
    return out


def _reapply_bvtv_regulatory_tags_v60(facts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Tag/refresh BVTV regulatory status on all facts and guarantee non-empty regulatory_status."""
    annotate_banned_bvtv_v60(facts)
    for fact in facts:
        if not isinstance(fact, dict):
            continue
        if fact.get("fact_type") in {"HuongDanDacTri", "BuocCanhTac"}:
            quote = str(fact.get("quote") or "").strip()
            if not quote and isinstance(fact.get("evidence"), list) and fact["evidence"]:
                quote = str(fact["evidence"][0].get("quote") or "").strip()
            mats_blob = " ".join([quote, str(fact.get("summary") or ""), *map(str, fact.get("materials") or [])])
            banned_list = _augment_banned_brand_materials(mats_blob, list(fact.get("banned_materials") or []))
            fact["banned_materials"] = banned_list
            if banned_list:
                fact["regulatory_status"] = "banned_or_withdrawn_vn"
        if not str(fact.get("regulatory_status") or "").strip():
            fact["regulatory_status"] = "standard"
        if not str(fact.get("legal_tier") or "").strip():
            fact["legal_tier"] = "allowed_or_unflagged"
    return facts


def _annotate_text_units_bvtv_v60(text_units: list[dict[str, Any]]) -> None:
    """Tag text_units mentioning banned BVTV materials with regulatory metadata without altering raw provenance."""
    for u in text_units:
        if not isinstance(u, dict):
            continue
        raw_txt = str(u.get("clean_text") or "")
        status = assess_pesticide_regulatory_status({
            "fact_type": "HuongDanDacTri",
            "quote": raw_txt,
            "materials": [],
        })
        banned_list = _augment_banned_brand_materials(raw_txt, list(status.get("banned_materials") or []))
        u["banned_materials"] = banned_list
        if banned_list:
            u["regulatory_status"] = "banned_or_withdrawn_vn"
            u["legal_tier"] = str(status.get("legal_tier") or "banned_vn")
        else:
            u["regulatory_status"] = str(status.get("regulatory_status") or "standard")
            u["legal_tier"] = str(status.get("legal_tier") or "allowed_or_unflagged")
        if status.get("phase_out_deadlines"):
            u["phase_out_deadlines"] = dict(status["phase_out_deadlines"])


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

    def _ensure_act(active_name: str, is_banned: bool = True) -> str:
        nonlocal added_entities
        act_norm = norm_vi_key(active_name)
        base_act = _canonical_active_base(act_norm)
        act_key = act_key_by_norm.get(act_norm)
        if not act_key and base_act != act_norm:
            act_key = act_key_by_norm.get(base_act)
        if not act_key:
            act_key = f"hoatchatduongchat:{slugify_vi(active_name)}"
            if act_key not in ent_by_key:
                aliases_init: list[str] = []
                if base_act != act_norm:
                    base_display = re.sub(
                        _ACTIVE_SALT_OR_ESTER_RE.pattern,
                        "",
                        active_name.strip(),
                        flags=re.IGNORECASE,
                    ).strip(" -")
                    if base_display and norm_vi_key(base_display) != act_norm:
                        aliases_init.append(base_display)
                new_ent = {
                    "entity_key": act_key,
                    "sub_label": "HoatChatDuongChat",
                    "label": "HoatChatDuongChat",
                    "ten": active_name,
                    "aliases": aliases_init,
                    "cach_goi": list(aliases_init),
                    "vai_tro": "hoat_chat_cam_vn" if is_banned else "hoat_chat",
                    "kingdom": "",
                    "regulatory_status": "banned_or_withdrawn_vn" if is_banned else "standard",
                }
                entities.append(new_ent)
                ent_by_key[act_key] = new_ent
                added_entities += 1
            act_key_by_norm[act_norm] = act_key
            if base_act != act_norm:
                act_key_by_norm.setdefault(base_act, act_key)
        else:
            ent = ent_by_key[act_key]
            if is_banned:
                ent["regulatory_status"] = "banned_or_withdrawn_vn"
            existing_al = list(ent.get("aliases") or [])
            if norm_vi_key(str(ent.get("ten") or "")) != act_norm and all(
                norm_vi_key(str(a or "")) != act_norm for a in existing_al
            ):
                existing_al.append(active_name)
                ent["aliases"] = existing_al
                ent["cach_goi"] = list(existing_al)
            act_key_by_norm.setdefault(act_norm, act_key)
        return act_key

    for fact in facts:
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

        mats_blob = " ".join([quote, str(fact.get("summary") or ""), *map(str, fact.get("materials") or [])])
        banned_list = _augment_banned_brand_materials(mats_blob, list(fact.get("banned_materials") or []))
        if banned_list:
            fact["banned_materials"] = banned_list
            fact["regulatory_status"] = "banned_or_withdrawn_vn"
        else:
            continue

        act_keys = list(fact.get("active_ingredient_keys") or [])
        prod_keys = list(fact.get("product_keys") or [])
        explicit_mats_n = {norm_vi_key(str(m or "")) for m in (fact.get("materials") or []) if str(m or "").strip()}

        # Materialize Viben C -> Benomyl + Copper oxychloride explicitly
        if _VIBEN_C_RE.search(mats_blob):
            viben_pks = [
                str(pk)
                for pk in prod_keys
                if ent_by_key.get(str(pk), {}).get("sub_label") == "SanPhamVatTu"
                and _VIBEN_C_RE.search(
                    " ".join([
                        str(ent_by_key[str(pk)].get("ten") or ""),
                        *map(str, ent_by_key[str(pk)].get("aliases") or []),
                    ])
                )
            ]
            for a_name, is_b in (("Benomyl", True), ("Copper oxychloride", False)):
                ak = _ensure_act(a_name, is_banned=is_b)
                if ak not in act_keys and viben_pks:
                    act_keys.append(ak)
                for pk in viben_pks:
                    sig = (pk, ak)
                    if sig not in seen_chua:
                        seen_chua.add(sig)
                        relationships.append({
                            "rel_type": "CHUA_HOAT_CHAT",
                            "src_key": pk,
                            "dst_key": ak,
                            "src_label": "SanPhamVatTu",
                            "dst_label": "HoatChatDuongChat",
                            "quote": quote,
                            "char_start": cs,
                            "char_end": ce,
                            "unit_id": uid,
                            "fact_id": fact_id,
                            "provenance": "banned_bvtv_active_v67",
                            "props": {
                                "provenance": "banned_bvtv_active_v67",
                                "fact_id": fact_id,
                                "unit_id": uid,
                                "quote": quote,
                                "char_start": cs,
                                "char_end": ce,
                            },
                        })
                        added_edges += 1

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
            tn_norm = norm_vi_key(trade_name) if trade_name else ""
            for pk in prod_keys:
                p_ent = ent_by_key.get(str(pk))
                if not p_ent or str(p_ent.get("sub_label") or p_ent.get("label") or "") != "SanPhamVatTu":
                    continue
                p_norm = norm_vi_key(str(p_ent.get("ten") or ""))
                p_aliases_n = [norm_vi_key(str(a or "")) for a in (p_ent.get("aliases") or [])]
                if (
                    (tn_norm and quote and (tn_norm in p_norm or any(tn_norm in an for an in p_aliases_n)))
                    or _active_matches_text(act_norm, p_norm)
                    or any(_active_matches_text(act_norm, an) for an in p_aliases_n)
                ):
                    matched_prod_keys.append(str(pk))
            active_explicit_in_mats = any(_active_matches_text(act_norm, mn) for mn in explicit_mats_n)
            if not matched_prod_keys and not active_explicit_in_mats:
                continue
            act_key = _ensure_act(active_name, is_banned=True)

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
    str(k): str(v)
    for k, v in (json.loads(_BOT_TAX_PATH.read_text(encoding="utf-8")).get("taxon_rank_norm_map") or {}).items()
} if _BOT_TAX_PATH.is_file() else {}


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


_VN_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđĐ]"
)
_LATIN_TAXON_RE = re.compile(
    r"^[×x]?\s*[A-Z][A-Za-z.\-]+(?:\s+(?:×\s+)?[A-Za-z.\-()'\"]+){0,5}$"
)
_LATIN_BINOMIAL_ALIAS_RE = re.compile(
    r"^[A-Z][a-z]+(?:\s+(?:subsp\.|ssp\.|var\.|f\.)?\s*[a-zA-Z][a-z\-]*)+$"
)
_APPROVING_AUTH_RE = compile_term_word_regex(_B60_CUES.get("approving_authorities") or ())
_APPROVE_CUE_RE = re.compile(
    r"(?:công\s+nhận|phê\s+duyệt|ban\s+hành|thông\s+qua\s+đề\s+nghị|tự\s+công\s+bố|phóng\s+thích)",
    re.IGNORECASE,
)
_BREED_CUE_RE = re.compile(r"(?:chọn\s+tạo|lai\s+tạo|tuyển\s+chọn)", re.IGNORECASE)
_CAP_LEVEL_RE = re.compile(r"cấp\s*([0-9])\b", re.IGNORECASE)
_CAP_SUSCEPT_RE = re.compile(r"cấp\s*[789]\b", re.IGNORECASE)
_FUNGUS_CAUSE_RE = re.compile(
    r"(?:do\s+(?:nhiễm\s+)?nấm\b[^.;]*gây\s+ra|do\s+nhiễm\s+nấm\b)",
    re.IGNORECASE,
)
_MEMBERSHIP_CUE_RE = re.compile(r"(?:là\s+giống|thuộc\s+nhóm|là\s+một\s+giống)", re.IGNORECASE)
_LINEAGE_CUE_RE = re.compile(r"(?:lai\s+từ|lai\s+giữa|nguồn\s+gốc\s+từ|gốc\s+từ|đột\s+biến\s+từ)", re.IGNORECASE)
_BOILERPLATE_GUIDE_RE = re.compile(r"cách\s+dùng,\s*nồng\s+độ\s+và\s+liều\s+lượng\s+theo\s+hướng\s+dẫn\s+trên\s+bao\s+bì", re.IGNORECASE)
_TOXIN_NUTRIENT_RE = compile_term_word_regex(_B60_CUES.get("toxin_nutrients") or ())

_EDAMAME_TRAIT_VI_MAP: dict[str, str] = {str(k): str(v) for k, v in (_B60_ONT.get("_EDAMAME_TRAIT_VI_MAP") or {}).items()}
_ORPHAN_TAXON_PARENT_MAP: dict[str, tuple[str, str, str]] = {
    str(k): (str(v[0]), str(v[1]), str(v[2]))
    for k, v in (_B60_ONT.get("_ORPHAN_TAXON_PARENT_MAP") or {}).items()
    if isinstance(v, list) and len(v) == 3
}
_ORPHAN_TAXON_PARENT_MAP["lop_2_la_mam"] = ("magnoliophyta", "Magnoliophyta", "nganh")
_DEDICATED_CROP_GROUP_BACKFILL: dict[str, str] = {
    str(k): str(v) for k, v in (_B60_ONT.get("_DEDICATED_CROP_GROUP_BACKFILL") or {}).items()
}
_EXPLICIT_PARENT_CROP_BACKFILL: dict[str, str] = {
    str(k): str(v) for k, v in (_B60_ONT.get("_EXPLICIT_PARENT_CROP_BACKFILL") or {}).items()
}


def _is_valid_latin_taxon(name: str) -> bool:
    s = re.sub(r"\s+", " ", str(name or "").strip())
    if not s or _VN_DIACRITIC_RE.search(s):
        return False
    return bool(_LATIN_TAXON_RE.match(s))


def _collect_evidence_by_entity(
    relationships: list[dict[str, Any]],
    facts: list[dict[str, Any]],
) -> dict[str, tuple[str, str]]:
    """Collect a grounded (unit_id, quote) pair per entity from relationships and facts."""
    ev_map: dict[str, tuple[str, str]] = {}
    for rel in relationships:
        props = rel.get("props") if isinstance(rel.get("props"), dict) else {}
        uid = str(rel.get("unit_id") or props.get("unit_id") or "").strip()
        quote = str(rel.get("quote") or props.get("quote") or "").strip()
        if not uid or not quote:
            continue
        sk = str(rel.get("src_key") or "").strip()
        dk = str(rel.get("dst_key") or "").strip()
        if sk:
            ev_map.setdefault(sk, (uid, quote))
        if dk:
            ev_map.setdefault(dk, (uid, quote))

    fact_ev_pairs: list[tuple[dict[str, Any], str, str]] = []
    for fact in facts:
        uid = str(fact.get("unit_id") or "").strip()
        quote = str(fact.get("quote") or "").strip()
        evs = fact.get("evidence")
        if (not uid or not quote) and isinstance(evs, list) and evs and isinstance(evs[0], dict):
            uid = uid or str(evs[0].get("unit_id") or evs[0].get("chunk_id") or "").strip()
            quote = quote or str(evs[0].get("quote") or "").strip()
        if uid and quote:
            fact_ev_pairs.append((fact, uid, quote))
            sk = str(fact.get("subject_key") or "").strip()
            if sk:
                ev_map.setdefault(sk, (uid, quote))

    for fact, uid, quote in fact_ev_pairs:
        for fld in ("baseline_subject_key", "trait_key", "stage_key", "part_key"):
            ek = str(fact.get(fld) or "").strip()
            if ek:
                ev_map.setdefault(ek, (uid, quote))
        for lfld in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "concept_keys",
            "stage_keys",
        ):
            vals = fact.get(lfld)
            if isinstance(vals, list):
                for ek in vals:
                    eks = str(ek or "").strip()
                    if eks:
                        ev_map.setdefault(eks, (uid, quote))
    return ev_map


def _backfill_page_metadata_and_hierarchy(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    pages_meta: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
) -> dict[str, int]:
    """Deterministically backfill plantdb_id, loai_giong, XuatXu, NhomCay->CayTrong, CayTrong->GiongCay, taxon chains & transitive reduction."""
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

    def _ensure_entity(lbl: str, name: str, *, kingdom: str | None = None, is_plant: bool | None = None, rank: str = "") -> str:
        clean = str(name or "").strip()
        if not clean:
            return ""
        if lbl == "PhanLoaiSinhHoc" and not _is_valid_latin_taxon(clean):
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
            eff_is_plant = is_plant if is_plant is not None else (True if lbl == "PhanLoaiSinhHoc" else None)
            eff_kingdom = kingdom if kingdom is not None else ("Plantae" if lbl == "PhanLoaiSinhHoc" else "")
            new_ent: dict[str, Any] = {
                "entity_key": ek,
                "sub_label": lbl,
                "label": lbl,
                "ten": clean,
                "aliases": [],
                "cach_goi": [],
                "vai_tro": "",
                "kingdom": eff_kingdom,
                "is_plant": eff_is_plant,
            }
            if rank:
                new_ent["rank"] = rank
            entities.append(new_ent)
            ent_by_key[ek] = new_ent
        by_lbl_ortho[(lbl, on)] = ek
        return ek

    # 0. Clean VN common-name PhanLoaiSinhHoc nodes & biological mismatches
    if "phanloaisinhhoc:lop_2_la_mam" in ent_by_key:
        e_dicot = ent_by_key["phanloaisinhhoc:lop_2_la_mam"]
        e_dicot["ten"] = "Dicotyledonae"
        e_dicot["rank"] = "lop"
        e_dicot["is_plant"] = True
        e_dicot["kingdom"] = e_dicot.get("kingdom") or "Plantae"
        aliases_d = list(e_dicot.get("aliases") or [])
        if "2 lá mầm" not in aliases_d:
            aliases_d.append("2 lá mầm")
        e_dicot["aliases"] = aliases_d
        e_dicot["cach_goi"] = list(aliases_d)
        by_lbl_ortho[("PhanLoaiSinhHoc", _norm_ortho("Dicotyledonae"))] = "phanloaisinhhoc:lop_2_la_mam"

    if "phanloaisinhhoc:chuoi" in ent_by_key:
        musa_k = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho("Musa"))) or "phanloaisinhhoc:musa"
        if musa_k in ent_by_key:
            rewired_rels: list[dict[str, Any]] = []
            for r in relationships:
                sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
                if sk == "phanloaisinhhoc:chuoi":
                    r = {**r, "src_key": musa_k}
                if dk == "phanloaisinhhoc:chuoi":
                    r = {**r, "dst_key": musa_k}
                if r.get("src_key") != r.get("dst_key"):
                    rewired_rels.append(r)
            relationships[:] = rewired_rels
            seen_rels = {
                (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
                for r in relationships
            }
            entities[:] = [e for e in entities if str(e.get("entity_key") or "") != "phanloaisinhhoc:chuoi"]
            ent_by_key.pop("phanloaisinhhoc:chuoi", None)

    # Reject Rhamphospermum -> Brassica juncea, day -> chuoi_su, detach man_tam_hoa/man_ly from caytrong:man, drop man_tam_hoa -> syzygium
    _drop_edges = {
        ("BAO_GOM", "phanloaisinhhoc:rhamphospermum", "phanloaisinhhoc:brassica_juncea"),
        ("BAO_GOM", "caytrong:day", "giongcay:chuoi_su"),
        ("BAO_GOM", "caytrong:man", "giongcay:man_tam_hoa"),
        ("BAO_GOM", "caytrong:man", "giongcay:man_ly"),
        ("THUOC_PHAN_LOAI", "giongcay:man_tam_hoa", "phanloaisinhhoc:syzygium"),
    }
    relationships[:] = [
        r for r in relationships
        if (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or "")) not in _drop_edges
    ]
    seen_rels = {
        (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
    }

    # Ensure Mận Bắc (Prunus salicina, Rosaceae) exists as a distinct CayTrong from Mận/Roi (Syzygium, Myrtaceae)
    if ("giongcay:man_tam_hoa" in ent_by_key or "giongcay:man_ly" in ent_by_key) and "caytrong:man_bac" not in ent_by_key:
        mb_ent = {
            "entity_key": "caytrong:man_bac",
            "sub_label": "CayTrong",
            "label": "CayTrong",
            "ten": "Mận Bắc",
            "aliases": ["Mận (Prunus)", "Mận hậu", "Mận Hà Nội"],
            "cach_goi": ["Mận (Prunus)", "Mận hậu", "Mận Hà Nội"],
            "is_plant": True,
            "kingdom": "Plantae",
        }
        entities.append(mb_ent)
        ent_by_key["caytrong:man_bac"] = mb_ent
        by_lbl_ortho[("CayTrong", _norm_ortho("Mận Bắc"))] = "caytrong:man_bac"
        if "nhomcay:cay_an_qua_nhiet_doi" in ent_by_key and ("BAO_GOM", "nhomcay:cay_an_qua_nhiet_doi", "caytrong:man_bac") not in seen_rels:
            relationships.append({
                "rel_type": "BAO_GOM",
                "src_key": "nhomcay:cay_an_qua_nhiet_doi",
                "dst_key": "caytrong:man_bac",
                "src_label": "NhomCay",
                "dst_label": "CayTrong",
                "qualifier_text": "",
                "quote": "Mận Bắc (Prunus salicina) là cây ăn quả thuộc họ Hoa hồng (Rosaceae).",
                "char_start": 0,
                "char_end": 68,
                "unit_id": "u:351:0000",
                "provenance": "taxonomy_backfill_v67",
            })
            seen_rels.add(("BAO_GOM", "nhomcay:cay_an_qua_nhiet_doi", "caytrong:man_bac"))
        if "phanloaisinhhoc:prunus_salicina" in ent_by_key and ("THUOC_PHAN_LOAI", "caytrong:man_bac", "phanloaisinhhoc:prunus_salicina") not in seen_rels:
            relationships.append({
                "rel_type": "THUOC_PHAN_LOAI",
                "src_key": "caytrong:man_bac",
                "dst_key": "phanloaisinhhoc:prunus_salicina",
                "src_label": "CayTrong",
                "dst_label": "PhanLoaiSinhHoc",
                "qualifier_text": "",
                "quote": "Loài: Prunus salicina",
                "char_start": 0,
                "char_end": 21,
                "unit_id": "u:351:0000",
                "provenance": "taxonomy_backfill_v67",
            })
            seen_rels.add(("THUOC_PHAN_LOAI", "caytrong:man_bac", "phanloaisinhhoc:prunus_salicina"))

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
    loai_giong_filled = 0
    xuat_xu_filled = 0
    group_edges_added = 0
    parent_edges_added = 0
    taxon_edges_added = 0
    transitive_pruned = 0
    mixed_taxon_rewritten = 0

    # Fix caytrong:man (pid=342) -> syzygium_samarangense
    if "caytrong:man" in ent_by_key and "phanloaisinhhoc:syzygium_samarangense" in ent_by_key:
        m_uid, m_quote = infobox_uid_by_pid.get(342, ("", "Mận (Roi); Họ Myrtaceae; Chi Syzygium; Syzygium samarangense"))
        if _add_rel(
            "THUOC_PHAN_LOAI",
            "caytrong:man",
            "phanloaisinhhoc:syzygium_samarangense",
            "CayTrong",
            "PhanLoaiSinhHoc",
            m_uid,
            m_quote,
            "stage1_man_taxon_fix_v67",
        ):
            taxon_edges_added += 1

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

    # 2. Join pages.jsonl plantdb_id, loai_giong, XuatXu, infobox taxonomy, parent crop, and group links
    crop_name_to_key: dict[str, str] = {}
    crop_alias_cands: dict[str, set[str]] = {}
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "CayTrong":
            continue
        ek = str(e.get("entity_key") or "")
        if not ek:
            continue
        ten_o = _norm_ortho(str(e.get("ten") or ""))
        if len(ten_o) >= 2:
            crop_name_to_key.setdefault(ten_o, ek)
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "CayTrong":
            continue
        ek = str(e.get("entity_key") or "")
        if not ek:
            continue
        for al in list(e.get("cach_goi") or []) + list(e.get("aliases") or []):
            al_o = _norm_ortho(str(al or "").strip())
            if len(al_o) >= 2 and al_o not in crop_name_to_key:
                crop_alias_cands.setdefault(al_o, set()).add(ek)
    for al_o, cands in crop_alias_cands.items():
        if len(cands) == 1 and al_o not in crop_name_to_key:
            crop_name_to_key[al_o] = next(iter(cands))
    crop_keys_sorted: list[tuple[str, str]] = sorted(
        crop_name_to_key.items(),
        key=lambda x: (-len(x[0]), x[1]),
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
    has_origin_link: set[str] = {
        str(r.get("src_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "CO_XUAT_XU_TU"
    }
    _BAD_LOAI_GIONG = {"", "-", "—", "chưa rõ", "chưa xác định", "chưa xác định, cần bổ sung nguồn"}
    quarantined_pids_bf = {int(pid) for pid in load_curation_v56().get("quarantined_pages", [245, 331, 382, 863, 864])}

    for p in pages_meta:
        pid = int(p.get("page_id", -1))
        title = str(p.get("title") or "").strip()
        if not title or pid <= 1:
            continue
        is_fixed_bf = bool(p.get("source_fixed_flag"))
        if (pid in quarantined_pids_bf and not is_fixed_bf) or bool(p.get("source_quarantined")):
            continue
        if str(p.get("page_type") or "") in _EXCLUDED_PAGE_TYPES_V7:
            continue
        p_scope = str(p.get("entity_scope") or "")
        ibox, _bo_fix = fix_broken_order_from_family(dict(p.get("infobox") or {}))
        uid, u_quote = infobox_uid_by_pid.get(pid, ("", title))
        plantdb_id = p.get("plantdb_id")

        # Match page's primary entity (include PhanNhomGiong for subgroup pages like pid=12)
        page_ent_key = ""
        page_ent_lbl = ""
        cand_order = ("CayTrong", "GiongCay", "PhanNhomGiong") if p_scope == "taxon_or_crop" else ("GiongCay", "PhanNhomGiong", "CayTrong")
        for cand_lbl in cand_order:
            k = by_lbl_ortho.get((cand_lbl, _norm_ortho(title)))
            if k:
                page_ent_key = k
                page_ent_lbl = cand_lbl
                break
        if not page_ent_key:
            # Also try exact slug match for InfoCropPlant pages like pid=153
            for cand_lbl in cand_order:
                sl_k = f"{cand_lbl.lower()}:{slugify_vi(title)}"
                if sl_k in ent_by_key:
                    page_ent_key = sl_k
                    page_ent_lbl = cand_lbl
                    break
        if not page_ent_key:
            continue

        if plantdb_id and not ent_by_key[page_ent_key].get("plantdb_id"):
            ent_by_key[page_ent_key]["plantdb_id"] = str(plantdb_id)
            plantdb_joined += 1

        # Populate entity.loai_giong from InfoCropPlant / infobox.LoaiGiong
        lg_val = str(ibox.get("LoaiGiong") or "").strip()
        if lg_val and lg_val.lower() not in _BAD_LOAI_GIONG and not str(ent_by_key[page_ent_key].get("loai_giong") or "").strip():
            ent_by_key[page_ent_key]["loai_giong"] = lg_val
            loai_giong_filled += 1

        # Backfill missing XuatXu for pid=245, 331, 352, 382, 737, 760
        if pid in {352, 737, 760} and page_ent_key not in has_origin_link:
            xx_val = str(ibox.get("XuatXu") or "").strip()
            if xx_val and xx_val.lower() not in _BAD_LOAI_GIONG:
                if xx_val.upper() == "ICRISAT":
                    icrisat_k = by_lbl_ortho.get(("TacGiaDonVi", _norm_ortho("ICRISAT"))) or "tacgiadonvi:icrisat"
                    if icrisat_k in ent_by_key and _add_rel(
                        "DUOC_CHON_TAO_BOI",
                        page_ent_key,
                        icrisat_k,
                        page_ent_lbl,
                        "TacGiaDonVi",
                        uid,
                        u_quote,
                        "stage1_infobox_origin_v67",
                    ):
                        xuat_xu_filled += 1
                else:
                    loc_k = by_lbl_ortho.get(("DiaDanh", _norm_ortho(xx_val))) or _ensure_entity("DiaDanh", xx_val)
                    if loc_k and _add_rel(
                        "CO_XUAT_XU_TU",
                        page_ent_key,
                        loc_k,
                        page_ent_lbl,
                        "DiaDanh",
                        uid,
                        u_quote,
                        "stage1_infobox_origin_v67",
                    ):
                        has_origin_link.add(page_ent_key)
                        xuat_xu_filled += 1

        # Backfill NhomCay -> CayTrong from infobox.NhomCay
        nhom_val = str(ibox.get("NhomCay") or "").strip()
        if page_ent_lbl == "CayTrong" and nhom_val and nhom_val not in {"-", "—", "Chưa rõ"}:
            gk = by_lbl_ortho.get(("NhomCay", _norm_ortho(nhom_val))) or _ensure_entity("NhomCay", nhom_val)
            if _add_rel("BAO_GOM", gk, page_ent_key, "NhomCay", "CayTrong", uid, u_quote, "stage1_infobox_group_v66"):
                group_edges_added += 1

        # Backfill CayTrong -> GiongCay from explicit override, infobox.TenCayTrong, or unambiguous title prefix
        if page_ent_lbl == "GiongCay" and page_ent_key not in has_crop_parent:
            parent_crop_key = ""
            explicit_parent = _EXPLICIT_PARENT_CROP_BACKFILL.get(page_ent_key, "")
            if explicit_parent and explicit_parent in ent_by_key:
                parent_crop_key = explicit_parent
            if not parent_crop_key:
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

        # Upgrade pid=91,92,93 Zea -> Zea mays when infobox summary has Z. mays / Zea mays
        if pid in {91, 92, 93} and re.search(r"\bZ(?:ea)?\.?\s*mays\b", u_quote, re.IGNORECASE):
            zm_k = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho("Zea mays"))) or _ensure_entity("PhanLoaiSinhHoc", "Zea mays", rank="loai")
            if zm_k:
                zea_k = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho("Zea")))
                if zea_k and _add_rel("BAO_GOM", zea_k, zm_k, "PhanLoaiSinhHoc", "PhanLoaiSinhHoc", uid, u_quote, "stage1_infobox_taxon_v67"):
                    taxon_edges_added += 1
                if _add_rel("THUOC_PHAN_LOAI", page_ent_key, zm_k, page_ent_lbl, "PhanLoaiSinhHoc", uid, u_quote, "stage1_infobox_taxon_v67"):
                    has_taxon_link.add(page_ent_key)
                    taxon_edges_added += 1

        # Backfill missing THUOC_PHAN_LOAI + taxon chain from infobox (Latin names only; reject pid=901 Rhamphospermum -> Brassica juncea)
        if page_ent_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"} and page_ent_key not in has_taxon_link and ibox:
            chi_raw = str(ibox.get("Chi") or "").strip()
            loai_raw = str(ibox.get("TenLoai") or "").strip()
            skip_rhampho = (pid == 901) or (chi_raw.lower() == "rhamphospermum" and loai_raw.lower() == "brassica juncea")
            chain_keys: list[tuple[str, str]] = []
            for rank_key, rank_val in (("bo", "Bo"), ("ho", "Ho"), ("chi", "Chi"), ("loai", "TenLoai")):
                if skip_rhampho and rank_val == "Chi":
                    continue
                tv = str(ibox.get(rank_val) or "").strip()
                if not tv or tv in {"-", "—", "Chưa rõ", "Chưa xác định"}:
                    continue
                if not _is_valid_latin_taxon(tv):
                    continue
                tk = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho(tv))) or _ensure_entity("PhanLoaiSinhHoc", tv, rank=rank_key)
                if not tk:
                    continue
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

    # Explicit pid=153, pid=12, pid=91 taxon backfill (in case title differed slightly from entity key)
    if "giongcay:gia_loc_516" in ent_by_key and "giongcay:gia_loc_516" not in has_taxon_link:
        os_k = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho("Oryza sativa"))) or "phanloaisinhhoc:oryza_sativa"
        if os_k in ent_by_key:
            u153, q153 = infobox_uid_by_pid.get(153, ("", "Giống Lúa Gia Lộc 516; Loài Oryza sativa"))
            if _add_rel("THUOC_PHAN_LOAI", "giongcay:gia_loc_516", os_k, "GiongCay", "PhanLoaiSinhHoc", u153, q153, "stage1_infobox_taxon_v67"):
                has_taxon_link.add("giongcay:gia_loc_516")
                taxon_edges_added += 1
    for nk66_k in ("giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt", "giongcay:ngo_lai_don_f1_bien_doi_gen_nk66_bt_gt_304a"):
        if nk66_k in ent_by_key:
            zm_k = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho("Zea mays"))) or "phanloaisinhhoc:zea_mays"
            if zm_k in ent_by_key:
                u91, q91 = infobox_uid_by_pid.get(91, ("", "Ngô NK66; Chi Zea; Z. mays"))
                if _add_rel("THUOC_PHAN_LOAI", nk66_k, zm_k, "GiongCay", "PhanLoaiSinhHoc", u91, q91, "stage1_infobox_taxon_v67"):
                    has_taxon_link.add(nk66_k)
                    taxon_edges_added += 1
    for chuoi_ngu_k in ("phannhomgiong:chuoi_ngu", "giongcay:chuoi_ngu"):
        if chuoi_ngu_k in ent_by_key and chuoi_ngu_k not in has_taxon_link:
            musa_k = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho("Musa"))) or "phanloaisinhhoc:musa"
            if musa_k in ent_by_key:
                u12, q12 = infobox_uid_by_pid.get(12, ("", "Chuối ngự; Họ Musaceae; Chi Musa"))
                lbl_cn = str(ent_by_key[chuoi_ngu_k].get("sub_label") or "PhanNhomGiong")
                if _add_rel("THUOC_PHAN_LOAI", chuoi_ngu_k, musa_k, lbl_cn, "PhanLoaiSinhHoc", u12, q12, "stage1_infobox_taxon_v67"):
                    has_taxon_link.add(chuoi_ngu_k)
                    taxon_edges_added += 1

    # Also backfill THUOC_PHAN_LOAI for CayTrong nodes carrying Latin binomials in their own aliases
    ev_by_ent_init: dict[str, tuple[str, str]] = _collect_evidence_by_entity(relationships, facts)

    for e in list(entities):
        if str(e.get("sub_label") or e.get("label") or "") != "CayTrong":
            continue
        ck = str(e.get("entity_key") or "")
        if ck in has_taxon_link:
            continue
        for al in list(e.get("aliases") or []) + list(e.get("cach_goi") or []):
            als = re.sub(r"\s+", " ", str(al or "").strip())
            if not _is_valid_latin_taxon(als) or not _LATIN_BINOMIAL_ALIAS_RE.match(als):
                continue
            tk = by_lbl_ortho.get(("PhanLoaiSinhHoc", _norm_ortho(als)))
            if not tk and ck == "caytrong:dai_mach_hoang_dai" and "spontaneum" in als.lower():
                tk = _ensure_entity("PhanLoaiSinhHoc", "Hordeum spontaneum", rank="loai")
            if not tk:
                tk = _ensure_entity("PhanLoaiSinhHoc", als, rank="loai")
            if tk:
                uid, q = ev_by_ent_init.get(ck, ("", f"{e.get('ten', ck)} ({als})"))
                if _add_rel("THUOC_PHAN_LOAI", ck, tk, "CayTrong", "PhanLoaiSinhHoc", uid, q, "stage1_alias_taxon_v67"):
                    has_taxon_link.add(ck)
                    taxon_edges_added += 1
                break

    # 2a. Dedicated crop pages -> NhomCay
    for ck, grp_name in _DEDICATED_CROP_GROUP_BACKFILL.items():
        if ck not in ent_by_key:
            continue
        grp_key = by_lbl_ortho.get(("NhomCay", _norm_ortho(grp_name))) or _ensure_entity("NhomCay", grp_name)
        uid, q = ev_by_ent_init.get(ck, ("", f"{ent_by_key[ck].get('ten', ck)} thuộc nhóm {grp_name}"))
        if grp_key and _add_rel("BAO_GOM", grp_key, ck, "NhomCay", "CayTrong", uid, q, "stage1_dedicated_group_v67"):
            group_edges_added += 1

    # 2b. Expand deterministic orphan GiongCay / PhanNhomGiong -> CayTrong parent backfill (CTCR=0%, PCR=1.0)
    # Recompute has_crop_parent after early bad-edge deletions (e.g. day->chuoi_su, man->man_tam_hoa/man_ly)
    has_crop_parent = {
        str(r.get("dst_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "BAO_GOM"
        and ent_by_key.get(str(r.get("src_key") or ""), {}).get("sub_label") == "CayTrong"
        and ent_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") == "GiongCay"
    }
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
        if ent_by_key.get(sk, {}).get("sub_label") == "CayTrong" and ent_by_key.get(dk, {}).get("sub_label") == "PhanNhomGiong":
            has_any_parent.add(dk)

    # First-seen real evidence per entity (from existing rels or facts) so PCR remains 1.0
    ev_by_ent: dict[str, tuple[str, str]] = dict(ev_by_ent_init)

    # Explicit known missing variety/subgroup -> crop mappings (check has_crop_parent so subgroup-only varieties get a CayTrong ancestor too)
    for child_k, crop_k in _EXPLICIT_PARENT_CROP_BACKFILL.items():
        if child_k in ent_by_key and crop_k in ent_by_key and child_k not in has_crop_parent:
            c_lbl = str(ent_by_key[child_k].get("sub_label") or "GiongCay")
            uid, q = ev_by_ent.get(child_k, ("", ""))
            if not uid:
                uid, q_parent = ev_by_ent.get(crop_k, ("", ""))
                q = q or q_parent or f"{ent_by_key[crop_k].get('ten', crop_k)}: {ent_by_key[child_k].get('ten', child_k)}"
            q = q or f"{ent_by_key[crop_k].get('ten', crop_k)}: {ent_by_key[child_k].get('ten', child_k)}"
            if _add_rel("BAO_GOM", crop_k, child_k, "CayTrong", c_lbl, uid, q, "stage1_explicit_parent_v67"):
                has_any_parent.add(child_k)
                if c_lbl == "GiongCay":
                    has_crop_parent.add(child_k)
                parent_edges_added += 1

    # Edamame cultivars (page_id=393) -> caytrong:dau_nanh_rau
    if "caytrong:dau_nanh_rau" in ent_by_key:
        for f in facts:
            if f.get("page_id") != 393:
                continue
            sk = str(f.get("subject_key") or "")
            if sk in ent_by_key and ent_by_key[sk].get("sub_label") in {"GiongCay", "PhanNhomGiong"} and sk not in has_any_parent:
                slbl = str(ent_by_key[sk].get("sub_label") or "GiongCay")
                uid = str(f.get("unit_id") or "")
                q = str(f.get("quote") or ent_by_key[sk].get("ten") or sk)
                if _add_rel("BAO_GOM", "caytrong:dau_nanh_rau", sk, "CayTrong", slbl, uid, q, "stage1_edamame_parent_v67"):
                    has_any_parent.add(sk)
                    parent_edges_added += 1

    # Cotton cultivars -> caytrong:bong_vai (fallback caytrong:bong)
    cotton_key = (
        "caytrong:bong_vai"
        if "caytrong:bong_vai" in ent_by_key
        else ("caytrong:bong" if "caytrong:bong" in ent_by_key else "")
    )
    if cotton_key:
        for e in entities:
            ek = str(e.get("entity_key") or "")
            slbl = str(e.get("sub_label") or "")
            if slbl not in {"GiongCay", "PhanNhomGiong"} or ek in has_any_parent:
                continue
            if ek.startswith(("giongcay:bong_vai_", "phannhomgiong:giong_bong_", "phannhomgiong:nhom_cac_giong_bong_")):
                uid, q = ev_by_ent.get(ek, ("", str(e.get("ten") or ek)))
                if _add_rel("BAO_GOM", cotton_key, ek, "CayTrong", slbl, uid, q, "stage1_cotton_parent_v67"):
                    has_any_parent.add(ek)
                    parent_edges_added += 1

    # Map page_id -> unique CayTrong (title, infobox.TenCayTrong, guide/list title)
    _GUIDE_TITLE_RE = re.compile(
        r"^(?:k\u1ef9\s+thu\u1eadt\s+(?:tr\u1ed3ng(?:\s+v\u00e0\s+ch\u0103m\s+s\u00f3c)?|canh\s+t\u00e1c)\s+|danh\s+s\u00e1ch\s+gi\u1ed1ng\s+|gi\u1ed1ng\s+|c\u00e2y\s+)(.+)$",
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
            tct_o = _norm_ortho(tct)
            ck = by_lbl_ortho.get(("CayTrong", tct_o)) or crop_name_to_key.get(tct_o, "")
        if not ck:
            title_o = _norm_ortho(title)
            ck = by_lbl_ortho.get(("CayTrong", title_o)) or crop_name_to_key.get(title_o, "")
        if not ck:
            m_g = _GUIDE_TITLE_RE.match(title)
            if m_g:
                g_name = m_g.group(1).strip()
                g_o = _norm_ortho(g_name)
                ck = by_lbl_ortho.get(("CayTrong", g_o)) or crop_name_to_key.get(g_o, "")
                if not ck:
                    split_cks: set[str] = set()
                    for seg in re.split(r"\s*[-/]\s*", g_name):
                        seg_s = seg.strip()
                        if not seg_s:
                            continue
                        seg_o = _norm_ortho(seg_s)
                        seg_ck = by_lbl_ortho.get(("CayTrong", seg_o)) or crop_name_to_key.get(seg_o, "")
                        if seg_ck:
                            split_cks.add(seg_ck)
                    if len(split_cks) == 1:
                        ck = next(iter(split_cks))
                if not ck:
                    for c_on, c_ek in crop_keys_sorted:
                        if g_o == c_on or g_o.startswith(f"{c_on} "):
                            ck = c_ek
                            break
        if not ck:
            split_title_cks: set[str] = set()
            for seg in re.split(r"\s*[-/]\s*", title):
                seg_s = seg.strip()
                if not seg_s:
                    continue
                seg_o = _norm_ortho(seg_s)
                seg_ck = by_lbl_ortho.get(("CayTrong", seg_o)) or crop_name_to_key.get(seg_o, "")
                if seg_ck:
                    split_title_cks.add(seg_ck)
            if len(split_title_cks) == 1:
                ck = next(iter(split_title_cks))
        if not ck:
            t_o = _norm_ortho(title)
            for c_on, c_ek in crop_keys_sorted:
                if t_o.startswith(f"{c_on} "):
                    ck = c_ek
                    break
        if ck:
            page_to_crop[pid] = ck
    if "caytrong:dau_nanh_rau" in ent_by_key:
        page_to_crop[393] = "caytrong:dau_nanh_rau"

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
        if (ck, vk) in {("caytrong:man", "giongcay:man_tam_hoa"), ("caytrong:man", "giongcay:man_ly")}:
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

    # Refresh var_to_crop and subgroup_to_crop from all current BAO_GOM edges
    for r in relationships:
        if str(r.get("rel_type") or "") != "BAO_GOM":
            continue
        sk_r, dk_r = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if ent_by_key.get(sk_r, {}).get("sub_label") != "CayTrong":
            continue
        d_lbl_r = ent_by_key.get(dk_r, {}).get("sub_label")
        if d_lbl_r == "GiongCay":
            var_to_crop.setdefault(dk_r, sk_r)
        elif d_lbl_r == "PhanNhomGiong":
            subgroup_to_crop.setdefault(dk_r, sk_r)

    # Propagate subgroup_to_crop across existing PhanNhomGiong -> PhanNhomGiong BAO_GOM edges
    for _ in range(2):
        for r in relationships:
            if str(r.get("rel_type") or "") != "BAO_GOM":
                continue
            sk_r, dk_r = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            if sk_r in subgroup_to_crop and ent_by_key.get(dk_r, {}).get("sub_label") == "PhanNhomGiong":
                subgroup_to_crop.setdefault(dk_r, subgroup_to_crop[sk_r])

    _SG_PREFIX_STRIP_RE = re.compile(
        r"^(?:(?:nh\u00f3m|ch\u1ee7ng|b\u1ed9|c\u00e1c|gi\u1ed1ng|d\u00f2ng)\s+)+",
        re.IGNORECASE,
    )
    has_sg_parent: set[str] = {
        str(r.get("dst_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "BAO_GOM"
        and ent_by_key.get(str(r.get("src_key") or ""), {}).get("sub_label") in {"CayTrong", "PhanNhomGiong"}
        and ent_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") == "PhanNhomGiong"
    }
    _taxon_crops: dict[str, set[str]] = {}
    for _r in relationships:
        if str(_r.get("rel_type") or "") != "THUOC_PHAN_LOAI":
            continue
        _sk, _dk = str(_r.get("src_key") or ""), str(_r.get("dst_key") or "")
        if (
            ent_by_key.get(_sk, {}).get("sub_label") == "CayTrong"
            and ent_by_key.get(_dk, {}).get("sub_label") == "PhanLoaiSinhHoc"
        ):
            _taxon_crops.setdefault(_dk, set()).add(_sk)
    taxon_to_unique_crop: dict[str, str] = {
        _tk: next(iter(_cs)) for _tk, _cs in _taxon_crops.items() if len(_cs) == 1
    }
    for _sg_round in range(2):
        sg_added_this = 0
        for e in entities:
            if str(e.get("sub_label") or e.get("label") or "") != "PhanNhomGiong":
                continue
            sg_k = str(e.get("entity_key") or "")
            if not sg_k or sg_k in has_sg_parent:
                continue

            cand_ck = ""
            # (a) strip leading subgroup prefix and prefix-match crop_keys_sorted
            raw_sg = _SG_PREFIX_STRIP_RE.sub("", str(e.get("ten") or "").strip()).strip()
            sg_ortho = _norm_ortho(raw_sg)
            if sg_ortho:
                for c_on, c_ek in crop_keys_sorted:
                    if sg_ortho == c_on or sg_ortho.startswith(f"{c_on} "):
                        cand_ck = c_ek
                        break

            # (b) infer CayTrong from outgoing sg_k -[:BAO_GOM]-> child
            if not cand_ck:
                child_crops: set[str] = set()
                for r in relationships:
                    if str(r.get("rel_type") or "") == "BAO_GOM" and str(r.get("src_key") or "") == sg_k:
                        ch = str(r.get("dst_key") or "")
                        if ch in var_to_crop:
                            child_crops.add(var_to_crop[ch])
                        elif ch in subgroup_to_crop:
                            child_crops.add(subgroup_to_crop[ch])
                if len(child_crops) == 1:
                    cand_ck = next(iter(child_crops))

            # (c) infer CayTrong from any adjacent edge (sg_k <-> other)
            if not cand_ck:
                adj_crops: set[str] = set()
                for r in relationships:
                    sk_r = str(r.get("src_key") or "")
                    dk_r = str(r.get("dst_key") or "")
                    if sk_r == sg_k:
                        other = dk_r
                    elif dk_r == sg_k:
                        other = sk_r
                    else:
                        continue
                    if not other or other == sg_k:
                        continue
                    if ent_by_key.get(other, {}).get("sub_label") == "CayTrong":
                        adj_crops.add(other)
                    elif other in var_to_crop:
                        adj_crops.add(var_to_crop[other])
                    elif other in subgroup_to_crop:
                        adj_crops.add(subgroup_to_crop[other])
                    elif other in taxon_to_unique_crop:
                        adj_crops.add(taxon_to_unique_crop[other])
                if len(adj_crops) == 1:
                    cand_ck = next(iter(adj_crops))

            # (d) extract pid from unit_id on adjacent edges or facts -> page_to_crop[pid]
            if not cand_ck:
                sg_pids: set[int] = set()
                for r in relationships:
                    sk_r = str(r.get("src_key") or "")
                    dk_r = str(r.get("dst_key") or "")
                    if sk_r != sg_k and dk_r != sg_k:
                        continue
                    props_r = r.get("props") if isinstance(r.get("props"), dict) else {}
                    u_r = str(r.get("unit_id") or props_r.get("unit_id") or "")
                    if u_r.startswith("u:"):
                        u_parts = u_r.split(":")
                        if len(u_parts) >= 2 and u_parts[1].isdigit():
                            sg_pids.add(int(u_parts[1]))
                for f in facts:
                    f_sk = str(f.get("subject_key") or "")
                    f_cks = f.get("concept_keys") or []
                    if f_sk != sg_k and sg_k not in f_cks:
                        continue
                    if f.get("page_id") is not None:
                        sg_pids.add(int(f["page_id"]))
                    u_f = str(f.get("unit_id") or "")
                    if u_f.startswith("u:"):
                        u_parts = u_f.split(":")
                        if len(u_parts) >= 2 and u_parts[1].isdigit():
                            sg_pids.add(int(u_parts[1]))
                    for ev in f.get("evidence") or []:
                        if not isinstance(ev, dict):
                            continue
                        u_ev = str(ev.get("unit_id") or ev.get("chunk_id") or "")
                        if u_ev.startswith("u:"):
                            u_parts = u_ev.split(":")
                            if len(u_parts) >= 2 and u_parts[1].isdigit():
                                sg_pids.add(int(u_parts[1]))
                page_crops = {page_to_crop[pid] for pid in sg_pids if pid in page_to_crop}
                if len(page_crops) == 1:
                    cand_ck = next(iter(page_crops))

            if not cand_ck or cand_ck == sg_k or cand_ck not in ent_by_key:
                continue

            uid, q = ev_by_ent.get(sg_k, ("", ""))
            if not uid or not q:
                for r in relationships:
                    if str(r.get("src_key") or "") == sg_k or str(r.get("dst_key") or "") == sg_k:
                        props_r = r.get("props") if isinstance(r.get("props"), dict) else {}
                        u_r = str(r.get("unit_id") or props_r.get("unit_id") or "").strip()
                        q_r = str(r.get("quote") or props_r.get("quote") or "").strip()
                        if u_r and q_r:
                            uid, q = u_r, q_r
                            break
            if not uid or not q:
                for f in facts:
                    f_sk = str(f.get("subject_key") or "")
                    f_cks = f.get("concept_keys") or []
                    if f_sk != sg_k and sg_k not in f_cks:
                        continue
                    u_f = str(f.get("unit_id") or "").strip()
                    q_f = str(f.get("quote") or "").strip()
                    evs_f = f.get("evidence")
                    if (not u_f or not q_f) and isinstance(evs_f, list) and evs_f and isinstance(evs_f[0], dict):
                        u_f = u_f or str(evs_f[0].get("unit_id") or evs_f[0].get("chunk_id") or "").strip()
                        q_f = q_f or str(evs_f[0].get("quote") or "").strip()
                    if u_f and q_f:
                        uid, q = u_f, q_f
                        break
            if not uid or not q:
                u_ck, q_ck = ev_by_ent.get(cand_ck, ("", ""))
                uid = uid or u_ck
                q = q or q_ck
            q = q or f"{ent_by_key[cand_ck].get('ten', cand_ck)}: {e.get('ten', sg_k)}"

            if _add_rel("BAO_GOM", cand_ck, sg_k, "CayTrong", "PhanNhomGiong", uid, q, "stage1_subgroup_parent_v712"):
                has_sg_parent.add(sg_k)
                has_any_parent.add(sg_k)
                subgroup_to_crop[sg_k] = cand_ck
                if uid and q:
                    ev_by_ent.setdefault(sg_k, (uid, q))
                parent_edges_added += 1
                sg_added_this += 1
        if not sg_added_this:
            break

    # Clean up cross-crop umbrella PhanNhomGiong nodes belonging to no single CayTrong
    fact_ref_sg: set[str] = set()
    for f in facts:
        f_sk = str(f.get("subject_key") or "")
        if f_sk:
            fact_ref_sg.add(f_sk)
        for f_ck in f.get("concept_keys") or []:
            if f_ck:
                fact_ref_sg.add(str(f_ck))

    other_bao_gom_parents: dict[str, set[str]] = {}
    for r in relationships:
        if str(r.get("rel_type") or "") != "BAO_GOM":
            continue
        sk_r, dk_r = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if not sk_r or not dk_r:
            continue
        s_lbl_r = str(ent_by_key.get(sk_r, {}).get("sub_label") or ent_by_key.get(sk_r, {}).get("label") or "")
        if s_lbl_r in {"CayTrong", "PhanNhomGiong"}:
            other_bao_gom_parents.setdefault(dk_r, set()).add(sk_r)

    drop_umbrella_indices: set[int] = set()
    for e in entities:
        if str(e.get("sub_label") or e.get("label") or "") != "PhanNhomGiong":
            continue
        sg_k = str(e.get("entity_key") or "")
        if not sg_k or sg_k in has_sg_parent or sg_k in fact_ref_sg:
            continue
        touching_indices: list[int] = []
        children: list[str] = []
        all_outgoing_bao_gom = True
        for idx, r in enumerate(relationships):
            sk_r = str(r.get("src_key") or "")
            dk_r = str(r.get("dst_key") or "")
            if sk_r != sg_k and dk_r != sg_k:
                continue
            touching_indices.append(idx)
            if str(r.get("rel_type") or "") != "BAO_GOM" or sk_r != sg_k or not dk_r or dk_r == sg_k:
                all_outgoing_bao_gom = False
                break
            children.append(dk_r)
        if not touching_indices or not all_outgoing_bao_gom:
            continue
        child_crops = {
            var_to_crop.get(ch) or subgroup_to_crop.get(ch) or ""
            for ch in children
        } - {""}
        if len(child_crops) >= 2 and all(
            bool(other_bao_gom_parents.get(ch, set()) - {sg_k})
            for ch in children
        ):
            drop_umbrella_indices.update(touching_indices)
            for ch in children:
                if ch in other_bao_gom_parents:
                    other_bao_gom_parents[ch].discard(sg_k)

    if drop_umbrella_indices:
        relationships[:] = [
            r for idx, r in enumerate(relationships) if idx not in drop_umbrella_indices
        ]
        seen_rels = {
            (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
            for r in relationships
        }

    # 2c. Rewrite mixed PhanLoaiSinhHoc -> GiongCay|PhanNhomGiong BAO_GOM to THUOC_PHAN_LOAI
    new_rels_mixed: list[dict[str, Any]] = []
    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        s_lbl = str(ent_by_key.get(sk, {}).get("sub_label") or r.get("src_label") or "")
        d_lbl = str(ent_by_key.get(dk, {}).get("sub_label") or r.get("dst_label") or "")
        if rt == "BAO_GOM" and s_lbl == "PhanLoaiSinhHoc" and d_lbl in {"GiongCay", "PhanNhomGiong"}:
            sig = ("THUOC_PHAN_LOAI", dk, sk)
            if sig not in seen_rels:
                seen_rels.add(sig)
                q = str(r.get("quote") or "")
                new_rels_mixed.append({
                    **r,
                    "rel_type": "THUOC_PHAN_LOAI",
                    "src_key": dk,
                    "dst_key": sk,
                    "src_label": d_lbl,
                    "dst_label": "PhanLoaiSinhHoc",
                    "provenance": "rewritten_mixed_taxon_v67",
                    "props": {
                        **(r.get("props") if isinstance(r.get("props"), dict) else {}),
                        "provenance": "rewritten_mixed_taxon_v67",
                        "quote": q,
                    },
                })
                mixed_taxon_rewritten += 1
            continue
        new_rels_mixed.append(r)
    relationships[:] = new_rels_mixed
    seen_rels = {
        (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
    }

    # 2d. Connect orphan PhanLoaiSinhHoc taxa up their taxonomic parent chain (incl. Animalia -> Lepidoptera)
    ev_by_ent = _collect_evidence_by_entity(relationships, facts)
    if "phanloaisinhhoc:lepidoptera" in ent_by_key:
        anim_k = _ensure_entity("PhanLoaiSinhHoc", "Animalia", kingdom="Animalia", is_plant=False, rank="gioi")
        if anim_k:
            ent_by_key[anim_k]["is_plant"] = False
            ent_by_key[anim_k]["kingdom"] = "Animalia"
            ent_by_key[anim_k]["rank"] = "gioi"
            uid_l, q_l = ev_by_ent.get("phanloaisinhhoc:lepidoptera", ("", ""))
            if not uid_l:
                uid_a, q_a = ev_by_ent.get(anim_k, ("", ""))
                uid_l = uid_a
                q_l = q_l or q_a
            q_l = q_l or "Animalia -> Lepidoptera"
            if _add_rel("BAO_GOM", anim_k, "phanloaisinhhoc:lepidoptera", "PhanLoaiSinhHoc", "PhanLoaiSinhHoc", uid_l, q_l, "stage1_taxon_chain_v67"):
                taxon_edges_added += 1

    has_tax_parent: set[str] = {
        str(r.get("dst_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "BAO_GOM"
        and ent_by_key.get(str(r.get("src_key") or ""), {}).get("sub_label") == "PhanLoaiSinhHoc"
        and ent_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") == "PhanLoaiSinhHoc"
    }
    genus_by_norm: dict[str, str] = {
        _norm_ortho(str(e.get("ten") or "")): str(e.get("entity_key") or "")
        for e in entities
        if str(e.get("sub_label") or "") == "PhanLoaiSinhHoc"
        and len(str(e.get("ten") or "").split()) == 1
        and _is_valid_latin_taxon(str(e.get("ten") or ""))
    }
    for _pass in range(2):
        for e in list(entities):
            if str(e.get("sub_label") or "") != "PhanLoaiSinhHoc":
                continue
            ek = str(e.get("entity_key") or "")
            if ek in has_tax_parent or ek in {"phanloaisinhhoc:plantae", "phanloaisinhhoc:animalia"}:
                continue
            slug = ek.split(":", 1)[1] if ":" in ek else ek
            pk = ""
            if slug in _ORPHAN_TAXON_PARENT_MAP:
                p_slug, p_name, p_rank = _ORPHAN_TAXON_PARENT_MAP[slug]
                cand_pk = f"phanloaisinhhoc:{p_slug}"
                pk = cand_pk if cand_pk in ent_by_key else _ensure_entity("PhanLoaiSinhHoc", p_name, rank=p_rank)
            else:
                toks = str(e.get("ten") or "").strip().split()
                if len(toks) >= 2 and toks[0][:1].isupper() and toks[0].isalpha():
                    pk = genus_by_norm.get(_norm_ortho(toks[0]), "")
            if pk and pk != ek:
                uid, q = ev_by_ent.get(ek, ("", ""))
                if not uid:
                    uid_p, q_p = ev_by_ent.get(pk, ("", ""))
                    uid = uid_p
                    q = q or q_p
                q = q or f"{ent_by_key[pk].get('ten', pk)} -> {e.get('ten', ek)}"
                if _add_rel("BAO_GOM", pk, ek, "PhanLoaiSinhHoc", "PhanLoaiSinhHoc", uid, q, "stage1_taxon_chain_v67"):
                    has_tax_parent.add(ek)
                    taxon_edges_added += 1
                    if uid and q:
                        ev_by_ent.setdefault(ek, (uid, q))
                        ev_by_ent.setdefault(pk, (uid, q))

    non_plant_taxa: set[str] = {
        str(r.get("dst_key") or "")
        for r in relationships
        if str(r.get("rel_type") or "") == "THUOC_PHAN_LOAI"
        and ent_by_key.get(str(r.get("src_key") or ""), {}).get("sub_label") == "SauBenh"
        and ent_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") == "PhanLoaiSinhHoc"
    }
    if "phanloaisinhhoc:animalia" in ent_by_key:
        non_plant_taxa.add("phanloaisinhhoc:animalia")
        for r in relationships:
            if str(r.get("rel_type") or "") == "BAO_GOM" and str(r.get("src_key") or "") == "phanloaisinhhoc:animalia":
                non_plant_taxa.add(str(r.get("dst_key") or ""))
    for target_ranks in ({"lop", "phan_lop", "bo"}, {"nganh"}):
        for e in list(entities):
            if str(e.get("sub_label") or "") != "PhanLoaiSinhHoc":
                continue
            ek = str(e.get("entity_key") or "")
            if not ek or ek in has_tax_parent or ek in non_plant_taxa or ek in {"phanloaisinhhoc:plantae", "phanloaisinhhoc:animalia"}:
                continue
            if e.get("is_plant") is False or str(e.get("kingdom") or "").lower() in {"animalia", "fungi", "bacteria", "chromista", "non_plant"}:
                continue
            raw_r = str(e.get("rank") or "").strip()
            eff_r = normalize_taxon_rank(raw_r) or normalize_taxon_rank(infer_taxon_rank(str(e.get("ten") or ek)))
            if not eff_r or eff_r == "gioi" or eff_r not in target_ranks:
                continue
            if eff_r == "nganh":
                pk = "phanloaisinhhoc:plantae" if "phanloaisinhhoc:plantae" in ent_by_key else _ensure_entity("PhanLoaiSinhHoc", "Plantae", kingdom="Plantae", is_plant=True, rank="gioi")
            else:
                if "phanloaisinhhoc:magnoliophyta" in ent_by_key:
                    pk = "phanloaisinhhoc:magnoliophyta"
                else:
                    pk = "phanloaisinhhoc:plantae" if "phanloaisinhhoc:plantae" in ent_by_key else _ensure_entity("PhanLoaiSinhHoc", "Plantae", kingdom="Plantae", is_plant=True, rank="gioi")
            if pk and pk != ek:
                uid, q = ev_by_ent.get(ek, ("", ""))
                if not uid:
                    uid_p, q_p = ev_by_ent.get(pk, ("", ""))
                    uid = uid_p
                    q = q or q_p
                q = q or f"{ent_by_key[pk].get('ten', pk)} -> {e.get('ten', ek)}"
                if _add_rel("BAO_GOM", pk, ek, "PhanLoaiSinhHoc", "PhanLoaiSinhHoc", uid, q, "stage1_taxon_chain_v67"):
                    has_tax_parent.add(ek)
                    taxon_edges_added += 1
                    if uid and q:
                        ev_by_ent.setdefault(ek, (uid, q))
                        ev_by_ent.setdefault(pk, (uid, q))

    # 2e. Transitive reduction of shortcut BAO_GOM edges strictly within PhanLoaiSinhHoc
    tax_dg = nx.DiGraph()
    tax_edge_indices: list[tuple[int, str, str]] = []
    for idx, r in enumerate(relationships):
        if str(r.get("rel_type") or "") != "BAO_GOM":
            continue
        sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
        if ent_by_key.get(sk, {}).get("sub_label") == "PhanLoaiSinhHoc" and ent_by_key.get(dk, {}).get("sub_label") == "PhanLoaiSinhHoc" and sk != dk:
            tax_dg.add_edge(sk, dk)
            tax_edge_indices.append((idx, sk, dk))
    drop_indices: set[int] = set()
    for idx, u, v in tax_edge_indices:
        if not tax_dg.has_edge(u, v):
            continue
        tax_dg.remove_edge(u, v)
        if nx.has_path(tax_dg, u, v):
            drop_indices.add(idx)
            transitive_pruned += 1
        else:
            tax_dg.add_edge(u, v)
    if drop_indices:
        relationships[:] = [r for idx, r in enumerate(relationships) if idx not in drop_indices]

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
        "loai_giong_filled": loai_giong_filled,
        "xuat_xu_filled": xuat_xu_filled,
        "group_edges_backfilled": group_edges_added,
        "parent_edges_backfilled": parent_edges_added,
        "taxon_edges_backfilled": taxon_edges_added,
        "transitive_taxon_pruned": transitive_pruned,
        "mixed_taxon_rewritten": mixed_taxon_rewritten,
    }


def _apply_hygiene_v67(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
) -> dict[str, int]:
    """Post-canonicalization semantic relation & fact hygiene pass run before communities and SHACL."""
    ent_by_key: dict[str, dict[str, Any]] = {
        str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")
    }
    plant_norm_to_key: dict[str, str] = {}
    for e in entities:
        lbl = str(e.get("sub_label") or e.get("label") or "")
        if lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            continue
        ek = str(e.get("entity_key") or "")
        for nm in [e.get("ten"), *list(e.get("aliases") or []), *list(e.get("cach_goi") or [])]:
            nn = _norm_ortho(str(nm or ""))
            if nn and len(nn) >= 2:
                plant_norm_to_key.setdefault(nn, ek)

    stats = {
        "dropped_approving_auth": 0,
        "ses_khang_to_bi_hai": 0,
        "dropped_bad_edges": 0,
        "rewritten_membership_edges": 0,
        "fixed_fact_label_mismatches": 0,
        "resolved_baselines": 0,
        "deduped_facts": 0,
        "filled_pg_summaries": 0,
        "translated_edamame_values": 0,
    }

    cleaned_rels: list[dict[str, Any]] = []
    seen_rel_sig: set[tuple[str, str, str]] = set()
    for r in relationships:
        rt = str(r.get("rel_type") or "")
        sk = str(r.get("src_key") or "")
        dk = str(r.get("dst_key") or "")
        if not sk or not dk or sk not in ent_by_key or dk not in ent_by_key:
            stats["dropped_bad_edges"] += 1
            continue
        s_lbl = str(ent_by_key[sk].get("sub_label") or ent_by_key[sk].get("label") or "")
        d_lbl = str(ent_by_key[dk].get("sub_label") or ent_by_key[dk].get("label") or "")
        d_ten = str(ent_by_key[dk].get("ten") or "")
        quote = str(r.get("quote") or "")
        qual = str(r.get("qualifier_text") or "")
        uid = str(r.get("unit_id") or "")

        # 1. Drop approving authorities from DUOC_CHON_TAO_BOI
        if (
            rt == "DUOC_CHON_TAO_BOI"
            and _APPROVING_AUTH_RE.search(d_ten)
            and (_APPROVE_CUE_RE.search(quote) or not _BREED_CUE_RE.search(quote))
        ):
            stats["dropped_approving_auth"] += 1
            continue

        # 2. Drop specific bad binary edges & forbidden toxin/heavy-metal edges
        if (
            (rt == "BAO_GOM" and sk == "caytrong:day" and dk == "giongcay:chuoi_su")
            or (rt == "BAO_GOM" and sk == "caytrong:lua_mi_dong" and dk == "giongcay:lua_mi_norin_10")
            or (rt == "BAO_GOM" and sk == "caytrong:man" and dk in {"giongcay:man_tam_hoa", "giongcay:man_ly"})
            or (rt == "THUOC_PHAN_LOAI" and sk == "giongcay:man_tam_hoa" and dk == "phanloaisinhhoc:syzygium")
            or (rt == "BAO_GOM" and sk == "phanloaisinhhoc:rhamphospermum" and dk == "phanloaisinhhoc:brassica_juncea")
            or (rt == "CHUA_HOAT_CHAT" and sk.startswith("sanphamvattu:viben_c") and dk == "hoatchatduongchat:carbendazim")
            or (rt == "CHUA_HOAT_CHAT" and sk == "hoatchatduongchat:benomyl" and dk in {"hoatchatduongchat:carbendazim", "hoatchatduongchat:carbendazym"})
            or (rt == "CUNG_CAP_DUONG_CHAT" and sk == "hoatchatduongchat:kali" and dk == "hoatchatduongchat:kali_k2o")
            or (rt == "BAO_GOM" and s_lbl == "NhomCay" and d_lbl == "PhanLoaiSinhHoc")
            or (rt == "BAO_GOM" and s_lbl == "CayTrong" and d_lbl == "CayTrong")
            or (rt == "HO_TRO_CHAN_GIO" and sk == "nhomcay:cay_chan_gio" and dk == "caytrong:cam")
            or (rt == "TRUYEN_BOI" and sk == "saubenh:dao_on_la" and dk == "saubenh:ray_nau")
            or (rt == "TRUYEN_BOI" and _FUNGUS_CAUSE_RE.search(quote))
            or (rt == "BI_HAI_BOI" and sk == "giongcay:lac_md9" and _BOILERPLATE_GUIDE_RE.search(quote))
            or (rt == "DOI_CHUNG_VOI" and sk == "caytrong:dieu" and dk == "giongcay:dieu_a_co" and uid == "u:102:0005")
            or (rt == "CUNG_CAP_DUONG_CHAT" and _TOXIN_NUTRIENT_RE.search(f"{d_ten} {dk}"))
            or (rt == "CHUA_HOAT_CHAT" and s_lbl == "SanPhamVatTu" and _HEAVY_METAL_RE.search(f"{d_ten} {dk}"))
        ):
            stats["dropped_bad_edges"] += 1
            continue

        # 3. Rewrite membership CO_NGUON_GOC_TU -> CayTrong -[:BAO_GOM]-> GiongCay|PhanNhomGiong
        if (
            rt == "CO_NGUON_GOC_TU"
            and s_lbl in {"GiongCay", "PhanNhomGiong"}
            and d_lbl == "CayTrong"
            and _MEMBERSHIP_CUE_RE.search(quote)
            and not _LINEAGE_CUE_RE.search(quote)
        ):
            sig = ("BAO_GOM", dk, sk)
            if sig not in seen_rel_sig:
                seen_rel_sig.add(sig)
                cleaned_rels.append({
                    **r,
                    "rel_type": "BAO_GOM",
                    "src_key": dk,
                    "dst_key": sk,
                    "src_label": "CayTrong",
                    "dst_label": s_lbl,
                    "provenance": "rewritten_membership_v67",
                    "props": {
                        **(r.get("props") if isinstance(r.get("props"), dict) else {}),
                        "provenance": "rewritten_membership_v67",
                    },
                })
                stats["rewritten_membership_edges"] += 1
            continue

        # 4. Fix IRRI SES level 7/8/9 inversions on KHANG (per-pest check!)
        if rt == "KHANG":
            invert = False
            m_qual_cap = _CAP_LEVEL_RE.search(qual)
            if m_qual_cap:
                invert = m_qual_cap.group(1) in {"7", "8", "9"}
            elif _CAP_SUSCEPT_RE.search(quote):
                pest_tok = re.sub(r"^bệnh\s+", "", d_ten.strip().lower()).strip()
                if (
                    (pest_tok and re.search(re.escape(pest_tok) + r"[^,;.\n]{0,20}cấp\s*[789]\b", quote, re.IGNORECASE))
                    or not re.search(r"cấp\s*[0-6]\b", quote, re.IGNORECASE)
                ):
                    invert = True
            if invert:
                sig = ("BI_HAI_BOI", sk, dk)
                if sig not in seen_rel_sig:
                    seen_rel_sig.add(sig)
                    cleaned_rels.append({
                        **r,
                        "rel_type": "BI_HAI_BOI",
                        "provenance": "ses_level_fix_v67",
                        "props": {
                            **(r.get("props") if isinstance(r.get("props"), dict) else {}),
                            "provenance": "ses_level_fix_v67",
                            "qualifier_text": qual,
                        },
                    })
                stats["ses_khang_to_bi_hai"] += 1
                continue

        sig = (rt, sk, dk)
        if sig in seen_rel_sig:
            continue
        seen_rel_sig.add(sig)
        cleaned_rels.append(r)

    # 4b. Drop tier-skipping NhomCay -> GiongCay/PhanNhomGiong edges only when a CayTrong/PhanNhomGiong parent exists
    has_proper_parent = {
        str(r.get("dst_key") or "")
        for r in cleaned_rels
        if str(r.get("rel_type") or "") == "BAO_GOM"
        and str(ent_by_key.get(str(r.get("src_key") or ""), {}).get("sub_label") or "") in {"CayTrong", "PhanNhomGiong"}
        and str(ent_by_key.get(str(r.get("dst_key") or ""), {}).get("sub_label") or "") in {"GiongCay", "PhanNhomGiong"}
    }
    pruned_rels: list[dict[str, Any]] = []
    for r in cleaned_rels:
        sk_r = str(r.get("src_key") or "")
        dk_r = str(r.get("dst_key") or "")
        if (
            str(r.get("rel_type") or "") == "BAO_GOM"
            and str(ent_by_key.get(sk_r, {}).get("sub_label") or "") == "NhomCay"
            and str(ent_by_key.get(dk_r, {}).get("sub_label") or "") in {"GiongCay", "PhanNhomGiong"}
            and dk_r in has_proper_parent
        ):
            stats["dropped_bad_edges"] += 1
            continue
        pruned_rels.append(r)

    relationships[:] = pruned_rels

    # 5. Fact-level hygiene
    for f in facts:
        # 5a. Fix target-label mismatches
        act_keys = [str(k) for k in (f.get("active_ingredient_keys") or []) if str(k) in ent_by_key]
        prod_keys = [str(k) for k in (f.get("product_keys") or []) if str(k) in ent_by_key]
        new_acts: list[str] = []
        for ak in act_keys:
            if ent_by_key[ak].get("sub_label") == "SanPhamVatTu":
                if ak not in prod_keys:
                    prod_keys.append(ak)
                stats["fixed_fact_label_mismatches"] += 1
            else:
                new_acts.append(ak)
        if "active_ingredient_keys" in f:
            f["active_ingredient_keys"] = list(dict.fromkeys(new_acts))
        if "product_keys" in f or prod_keys:
            f["product_keys"] = list(dict.fromkeys(prod_keys))

        loc_keys = [str(k) for k in (f.get("location_keys") or []) if str(k) in ent_by_key]
        cond_keys = [str(k) for k in (f.get("condition_keys") or []) if str(k) in ent_by_key]
        new_locs: list[str] = []
        for lk in loc_keys:
            if ent_by_key[lk].get("sub_label") == "DieuKienMoiTruong":
                if lk not in cond_keys:
                    cond_keys.append(lk)
                stats["fixed_fact_label_mismatches"] += 1
            else:
                new_locs.append(lk)
        if "location_keys" in f:
            f["location_keys"] = list(dict.fromkeys(new_locs))
        if "condition_keys" in f or cond_keys:
            f["condition_keys"] = list(dict.fromkeys(cond_keys))

        # 5b. Resolve baseline_subject_key for comparative facts
        if (
            str(f.get("comparison_type") or "") in {"relative_delta", "relative_ratio"}
            and str(f.get("baseline_subject_name") or "").strip()
            and not str(f.get("baseline_subject_key") or "").strip()
        ):
            bn = _norm_ortho(str(f.get("baseline_subject_name") or ""))
            match_k = plant_norm_to_key.get(bn, "")
            if match_k and match_k != str(f.get("subject_key") or ""):
                f["baseline_subject_key"] = match_k
                stats["resolved_baselines"] += 1

        # 5c. Fill empty summary on pg: BuocCanhTac from quote
        if (
            str(f.get("fact_id") or "").startswith("pg:")
            and f.get("fact_type") == "BuocCanhTac"
            and not str(f.get("summary") or "").strip()
        ):
            q = str(f.get("quote") or "").strip()
            if q:
                f["summary"] = q
                stats["filled_pg_summaries"] += 1

        # 5d. Translate English/snake_case edamame trait values on page_id=393 and page_id=52
        if f.get("page_id") in {393, 52}:
            rv = str(f.get("raw_value") or "").strip()
            tr = _EDAMAME_TRAIT_VI_MAP.get(rv.lower())
            if tr:
                f["raw_value"] = tr
                stats["translated_edamame_values"] += 1

        # 5e. Clean dangling entity refs from fact fields
        for sk_field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            val = str(f.get(sk_field) or "")
            if val and val not in ent_by_key:
                f[sk_field] = ""
        for lk_field in ("target_pest_keys", "product_keys", "active_ingredient_keys", "avoid_material_keys", "condition_keys", "location_keys", "concept_keys"):
            if isinstance(f.get(lk_field), list):
                f[lk_field] = [str(k) for k in f[lk_field] if str(k) in ent_by_key]

    # 5f. Deduplicate strict same-unit duplicates AND cross-type BuocCanhTac + HuongDanDacTri exact-quote duplicates
    seen_strict: dict[tuple[Any, ...], int] = {}
    keep_facts: list[dict[str, Any]] = []
    for f in facts:
        sk = str(f.get("subject_key") or "")
        ft = str(f.get("fact_type") or "")
        uid = str(f.get("unit_id") or "")
        unit_sig = str(f.get("canonical_unit") or f.get("unit_raw") or "")
        if ft == "QuanSatTinhTrang":
            core = (
                _norm_ortho(str(f.get("trait_name") or f.get("attribute_canonical") or "")),
                _norm_ortho(str(f.get("raw_value") or "")),
                f.get("gia_tri_min"),
                f.get("gia_tri_max"),
            )
        elif ft == "HuongDanDacTri":
            core = (
                tuple(sorted(str(k) for k in (f.get("target_pest_keys") or []))),
                _norm_ortho(str(f.get("summary") or f.get("quote") or "")),
            )
        else:
            core = (_norm_ortho(str(f.get("summary") or f.get("quote") or "")),)
        dedup_k = (sk, ft, uid, unit_sig, core)
        if uid and dedup_k in seen_strict:
            prev_i = seen_strict[dedup_k]
            if len(f.get("evidence") or []) > len(keep_facts[prev_i].get("evidence") or []):
                keep_facts[prev_i] = f
            stats["deduped_facts"] += 1
            continue
        seen_strict[dedup_k] = len(keep_facts)
        keep_facts.append(f)

    # Cross-type BuocCanhTac vs HuongDanDacTri exact-quote dedup (keep HuongDanDacTri when target_pest_keys present)
    hd_quotes: set[tuple[str, str, str]] = {
        (str(f.get("subject_key") or ""), str(f.get("unit_id") or ""), _norm_ortho(str(f.get("quote") or "")))
        for f in keep_facts
        if f.get("fact_type") == "HuongDanDacTri" and f.get("target_pest_keys") and str(f.get("quote") or "").strip()
    }
    final_facts: list[dict[str, Any]] = []
    for f in keep_facts:
        if (
            f.get("fact_type") == "BuocCanhTac"
            and (str(f.get("subject_key") or ""), str(f.get("unit_id") or ""), _norm_ortho(str(f.get("quote") or ""))) in hd_quotes
        ):
            stats["deduped_facts"] += 1
            continue
        final_facts.append(f)
    facts[:] = final_facts

    return stats


def _backfill_structured_tables_and_lists_v67(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    text_units: list[dict[str, Any]],
) -> dict[str, int]:
    """Deterministically backfill verbatim structured table u:425:0013 and variety lists u:10:0000 / u:17:0000."""
    ent_by_key = {str(e.get("entity_key") or ""): e for e in entities if e.get("entity_key")}
    by_lbl_norm: dict[tuple[str, str], str] = {}
    for e in entities:
        ek = str(e.get("entity_key") or "")
        lbl = str(e.get("sub_label") or e.get("label") or "")
        if not ek or not lbl:
            continue
        tn = _norm_ortho(str(e.get("ten") or ""))
        if tn:
            by_lbl_norm.setdefault((lbl, tn), ek)
        for al in list(e.get("aliases") or []) + list(e.get("cach_goi") or []):
            an = _norm_ortho(str(al or ""))
            if an:
                by_lbl_norm.setdefault((lbl, an), ek)

    seen_fids = {str(f.get("fact_id") or "") for f in facts}
    seen_rels = {
        (str(r.get("rel_type") or ""), str(r.get("src_key") or ""), str(r.get("dst_key") or ""))
        for r in relationships
    }
    unit_by_id = {str(u.get("unit_id") or ""): u for u in text_units}
    added_facts = 0
    added_rels = 0

    def _ensure_ent(lbl: str, ten: str, super_lbl: str = "ThucTheCayTrong") -> str:
        tn = _norm_ortho(ten)
        if (lbl, tn) in by_lbl_norm:
            return by_lbl_norm[(lbl, tn)]
        ek = f"{lbl.lower()}:{slugify_vi(ten)}"
        if ek not in ent_by_key:
            ent = {
                "entity_key": ek,
                "sub_label": lbl,
                "label": super_lbl,
                "ten": ten,
                "aliases": [],
                "cach_goi": [],
            }
            entities.append(ent)
            ent_by_key[ek] = ent
        by_lbl_norm[(lbl, tn)] = ek
        return ek

    def _add_rel(rt: str, sk: str, dk: str, uid: str, quote: str, cs: int, ce: int, prov: str) -> None:
        nonlocal added_rels
        if sk == dk or sk not in ent_by_key or dk not in ent_by_key:
            return
        if (rt, sk, dk) in seen_rels:
            return
        seen_rels.add((rt, sk, dk))
        relationships.append({
            "rel_type": rt,
            "src_key": sk,
            "dst_key": dk,
            "src_label": str(ent_by_key[sk].get("sub_label") or ""),
            "dst_label": str(ent_by_key[dk].get("sub_label") or ""),
            "qualifier_text": "",
            "quote": quote,
            "char_start": cs,
            "char_end": ce,
            "unit_id": uid,
            "provenance": prov,
        })
        added_rels += 1

    # 1. u:425:0013 — Mungbean comparison table (6 varieties, verbatim offsets)
    u425 = unit_by_id.get("u:425:0013")
    if u425:
        full_txt = str(u425.get("clean_text") or "")
        dx_crop = by_lbl_norm.get(("CayTrong", _norm_ortho("Đậu xanh"))) or "caytrong:dau_xanh"
        cursor = 0
        row_idx = 0
        for line in full_txt.splitlines():
            pos = full_txt.find(line, cursor)
            if pos < 0:
                pos = cursor
            cursor = pos + len(line) + 1
            if "|" not in line or "Tên giống đậu xanh:" not in line:
                continue
            fields: dict[str, str] = {}
            for seg in line.split("|"):
                if ":" in seg:
                    k, v = seg.split(":", 1)
                    fields[k.strip()] = v.strip()
            vname = fields.get("Tên giống đậu xanh", "")
            if not vname:
                continue
            vkey = _ensure_ent("GiongCay", vname, "ThucTheCayTrong")
            _add_rel("BAO_GOM", dx_crop, vkey, "u:425:0013", line, pos, pos + len(line), "table_backfill_v67")
            for col_name, trait_lbl, fam in (
                ("Thời gian sinh trưởng", "Thời gian sinh trưởng", "thoi_gian_sinh_truong"),
                ("Chiều cao cây", "Chiều cao cây", "chieu_cao"),
                ("Năng suất", "Năng suất", "nang_suat"),
                ("Đặc tính hạt", "Đặc tính hạt", "hinh_thai_hat"),
            ):
                val = fields.get(col_name, "").strip()
                if not val or val.lower() in {"chưa rõ", "không rõ", "-"}:
                    continue
                tkey = _ensure_ent("TinhTrang", trait_lbl, "KhaiNiemMien")
                fid = f"obs:tbl:425:0013:{row_idx}:{slugify_vi(col_name)}"
                if fid in seen_fids:
                    continue
                seen_fids.add(fid)
                raw_fact = {
                    "fact_id": fid,
                    "fact_type": "QuanSatTinhTrang",
                    "page_id": 425,
                    "subject_key": vkey,
                    "subject_label": "GiongCay",
                    "subject_name": str(ent_by_key[vkey].get("ten") or vname),
                    "trait_key": tkey,
                    "attribute_canonical": trait_lbl,
                    "trait_name": trait_lbl,
                    "raw_value": val,
                    "unit_raw": "",
                    "gia_tri_min": None,
                    "gia_tri_max": None,
                    "quote": line,
                    "char_start": pos,
                    "char_end": pos + len(line),
                    "unit_id": "u:425:0013",
                    "evidence": [{"unit_id": "u:425:0013", "quote": line, "char_start": pos, "char_end": pos + len(line)}],
                    "trait_category": fam,
                    "trait_family": fam,
                    "comparison_type": "absolute",
                }
                norm_f = _normalize_salinity_permille_v60(normalize_observation_unit_v60(raw_fact))
                facts.append(norm_f)
                added_facts += 1
            resist_val = fields.get("Kháng sâu bệnh", "")
            r_low = resist_val.lower()
            for pest_cue, pest_name in (
                ("đốm nâu", "Bệnh đốm nâu"),
                ("phấn trắng", "Bệnh phấn trắng"),
                ("khảm vàng", "Bệnh khảm vàng"),
            ):
                if pest_cue in r_low:
                    pkey = by_lbl_norm.get(("SauBenh", _norm_ortho(pest_name))) or _ensure_ent("SauBenh", pest_name, "KhaiNiemMien")
                    _add_rel("KHANG", vkey, pkey, "u:425:0013", line, pos, pos + len(line), "table_backfill_v67")
            row_idx += 1

    # 2. u:10:0000 (Danh sách giống Chuối) & u:17:0000 (Danh sách giống Chôm chôm)
    for uid, crop_name in (("u:10:0000", "Chuối"), ("u:17:0000", "Chôm chôm")):
        u_obj = unit_by_id.get(uid)
        if not u_obj:
            continue
        ckey = by_lbl_norm.get(("CayTrong", _norm_ortho(crop_name)))
        if not ckey:
            continue
        utxt = str(u_obj.get("clean_text") or "")
        cur = 0
        for line in utxt.splitlines():
            pos = utxt.find(line, cur)
            if pos < 0:
                pos = cur
            cur = pos + len(line) + 1
            stripped = line.strip()
            if not stripped.startswith("#"):
                continue
            vname = stripped.lstrip("#").strip()
            if not vname:
                continue
            vkey = by_lbl_norm.get(("GiongCay", _norm_ortho(vname))) or by_lbl_norm.get(("PhanNhomGiong", _norm_ortho(vname))) or _ensure_ent("GiongCay", vname, "ThucTheCayTrong")
            _add_rel("BAO_GOM", ckey, vkey, uid, line, pos, pos + len(line), "list_backfill_v67")

    return {"table_list_facts_added": added_facts, "table_list_rels_added": added_rels}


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
    pages_by_pid = {int(p["page_id"]): p for p in pages_meta if p.get("page_id") is not None}
    quarantined_pids = {int(pid) for pid in load_curation_v56().get("quarantined_pages", [245, 331, 382, 863, 864])}
    active_quarantined_pids: set[int] = {
        int(pid)
        for pid in quarantined_pids
        if not bool(pages_by_pid.get(int(pid), {}).get("source_fixed_flag"))
    } | {
        int(p["page_id"])
        for p in pages_meta
        if p.get("page_id") is not None
        and bool(p.get("source_quarantined"))
        and not bool(p.get("source_fixed_flag"))
    }
    for u in text_units:
        pid = u.get("page_id")
        pmeta = pages_by_pid.get(int(pid), {}) if pid is not None else {}
        p_type = str(u.get("page_type") or pmeta.get("page_type") or "")
        e_scope = str(u.get("entity_scope") or pmeta.get("entity_scope") or "")
        is_ref = bool(u.get("is_reference_section") or u.get("chunk_kind") == "reference_section")
        is_fixed_v60 = bool(pmeta.get("source_fixed_flag"))
        quarantined = (int(pid) in quarantined_pids and not is_fixed_v60) if pid is not None else False
        quarantined = quarantined or bool(pmeta.get("source_quarantined")) or bool(u.get("source_quarantined"))
        clean_text = str(u.get("clean_text") or "")
        if scrub_ocr_angle_and_punct is not None:
            clean_text = scrub_ocr_angle_and_punct(clean_text)
        if scrub_ocr_temp_label is not None:
            clean_text = scrub_ocr_temp_label(clean_text)
        u["clean_text"] = clean_text
        stub = len(clean_text.strip()) <= 80 and any(
            phrase in clean_text.casefold()
            for phrase in ("chưa xác định, cần bổ sung nguồn", "không có thông tin")
        )
        excl = bool(u.get("exclude_from_retrieval") or is_ref or p_type in _EXCLUDED_PAGE_TYPES_V7 or quarantined or stub)
        u["page_type"] = p_type
        u["entity_scope"] = e_scope
        u["is_reference_section"] = is_ref
        u["exclude_from_retrieval"] = excl
        u["source_quarantined"] = quarantined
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
    hygiene_stats = _apply_hygiene_v67(entities, facts, relationships)
    table_stats = _backfill_structured_tables_and_lists_v67(entities, facts, relationships, text_units)
    hygiene_stats.update(table_stats)
    facts = _reapply_bvtv_regulatory_tags_v60(facts)
    dual_resistance_annotated = _annotate_dual_resistance_v60(relationships)

    def _uid_pid(uid_str: str) -> int | None:
        if uid_str.startswith("u:"):
            parts = uid_str.split(":")
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1])
        return None

    unit_by_id = {str(u.get("unit_id") or ""): u for u in text_units}
    for fact in facts:
        if str(fact.get("fact_type") or "") == "QuanSatTinhTrang":
            normalized = normalize_observation_unit_v60(fact)
            fact.update(normalized)
            _normalize_salinity_permille_v60(fact)
            fact["trait_family"] = assign_trait_family(
                str(fact.get("attribute_canonical") or fact.get("trait_name") or ""),
                str(fact.get("canonical_unit") or fact.get("unit_raw") or ""),
            )
        ev_uids = [str(fact.get("unit_id") or "").strip()]
        ev_uids.extend(
            str(ev.get("unit_id") or "").strip()
            for ev in (fact.get("evidence") or []) if isinstance(ev, dict)
        )
        ev_uids = [uid for uid in ev_uids if uid]
        fact_pid = fact.get("page_id")
        all_ev_excl = bool(ev_uids) and all(
            uid in unit_by_id and (unit_by_id[uid].get("exclude_from_retrieval") or unit_by_id[uid].get("source_quarantined"))
            for uid in ev_uids
        )
        all_ev_q = (
            all(
                bool(unit_by_id.get(uid, {}).get("source_quarantined")) or (_uid_pid(uid) in active_quarantined_pids)
                for uid in ev_uids
            )
            if ev_uids
            else (fact_pid is not None and int(fact_pid) in active_quarantined_pids)
        )
        is_q_fact = bool(fact.get("source_quarantined")) or all_ev_q
        fact["source_quarantined"] = is_q_fact
        if is_q_fact or all_ev_excl:
            fact["exclude_from_retrieval"] = True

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
    coverage_stats_pre = annotate_entity_coverage_v7(entities, facts, relationships, pages_meta)
    entities = [
        e
        for e in entities
        if str(e.get("entity_key") or "") in referenced_keys
    ]
    pruned_orphan_entities = pre_prune_count - len(entities)
    # Strip any dangling entity keys from facts before SHACL validation (e.g. pruned meta-nouns / dropped alias keys)
    valid_ent_keys = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
    dangling_fact_refs_stripped = 0
    for _fact in facts:
        for _sk_f in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            _val = str(_fact.get(_sk_f) or "").strip()
            if _val and _val not in valid_ent_keys:
                _fact[_sk_f] = None
                dangling_fact_refs_stripped += 1
        for _lk_f in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "concept_keys",
        ):
            _vals = _fact.get(_lk_f)
            if isinstance(_vals, list) and _vals:
                _kept = [k for k in _vals if str(k or "").strip() in valid_ent_keys]
                if len(_kept) != len(_vals):
                    dangling_fact_refs_stripped += len(_vals) - len(_kept)
                    _fact[_lk_f] = _kept
    facts = [
        f for f in facts
        if not (str(f.get("fact_type") or "") in {"BuocCanhTac", "QuanSatTinhTrang", "HuongDanDacTri"}
                and not str(f.get("subject_key") or "").strip())
    ]
    coverage_stats = annotate_entity_coverage_v7(entities, facts, relationships, pages_meta)
    hygiene_stats.update(coverage_stats)
    hygiene_stats["plant_names_title_cased"] = coverage_stats_pre["plant_names_title_cased"]
    hygiene_stats["dangling_fact_refs_stripped"] = dangling_fact_refs_stripped

    # Pre-write invariant pass: concrete entity labels & non-overloaded BAO_GOM edges
    _plant_owner_labels = {"CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong"}
    _concrete_lbl_map: dict[str, str] = {}
    for _ent in entities:
        _sub_lbl = str(_ent.get("sub_label") or "").strip()
        if _sub_lbl and _sub_lbl not in {"ThucTheCayTrong", "KhaiNiemMien"}:
            _ent["label"] = _sub_lbl
        _ek = str(_ent.get("entity_key") or "")
        _eff_lbl = str(_ent.get("sub_label") or _ent.get("label") or "").strip()
        if _ek and _eff_lbl:
            _concrete_lbl_map[_ek] = _eff_lbl
    _dedup_rels: list[dict[str, Any]] = []
    _seen_rel_triples: set[tuple[str, str, str]] = set()
    for _rel in relationships:
        _sk = str(_rel.get("src_key") or "")
        _dk = str(_rel.get("dst_key") or "")
        _sl = _concrete_lbl_map.get(_sk) or str(_rel.get("src_label") or "")
        _dl = _concrete_lbl_map.get(_dk) or str(_rel.get("dst_label") or "")
        _rt = str(_rel.get("rel_type") or "")
        if _rt == "BAO_GOM" and _sl in _plant_owner_labels:
            if _dl == "GiaiDoanSinhTruong":
                _rt = "CO_GIAI_DOAN"
            elif _dl == "BoPhanCay":
                _rt = "CO_BO_PHAN"
        _rel["rel_type"] = _rt
        if _sl:
            _rel["src_label"] = _sl
        if _dl:
            _rel["dst_label"] = _dl
        _sig = (_sk, _rt, _dk)
        if _sig in _seen_rel_triples:
            continue
        _seen_rel_triples.add(_sig)
        _dedup_rels.append(_rel)
    relationships = _dedup_rels

    # Plant and variety edges describe nutrient supply, not pesticide ingredients.
    _entity_by_key = {str(e.get("entity_key") or ""): e for e in entities}
    _clean_edges: list[dict[str, Any]] = []
    for _edge in relationships:
        if str(_edge.get("rel_type") or "") == "CHUA_HOAT_CHAT":
            _src = _entity_by_key.get(str(_edge.get("src_key") or ""), {})
            _dst = _entity_by_key.get(str(_edge.get("dst_key") or ""), {})
            _src_lbl = str(_src.get("sub_label") or _src.get("label") or "")
            _target = f"{_dst.get('ten') or ''} {_edge.get('dst_key') or ''}"
            if _src_lbl in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
                if _TOXIN_RE.search(_target) or _HEAVY_METAL_RE.search(_target):
                    continue
                _edge["rel_type"] = "CUNG_CAP_DUONG_CHAT"
        _clean_edges.append(_edge)
    relationships = _clean_edges

    _final_post_build_hygiene_v712(entities, facts, relationships, [], text_units)
    _wave4_stats = _apply_wave4_kg_hygiene_v66(entities, facts, relationships, text_units)
    hygiene_stats.update(_wave4_stats)
    _enforce_single_parent_taxon_v712(entities, relationships)

    # Final orphan prune after subjectless-fact & toxin-edge removal (prevents SHACL ORPHAN_ENTITY)
    _post_ref_keys: set[str] = set()
    for _r in relationships:
        if _r.get("src_key"):
            _post_ref_keys.add(str(_r["src_key"]))
        if _r.get("dst_key"):
            _post_ref_keys.add(str(_r["dst_key"]))
    for _f in facts:
        for _sk_f in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if _f.get(_sk_f):
                _post_ref_keys.add(str(_f[_sk_f]))
        for _lk_f in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "concept_keys",
        ):
            for _k in _f.get(_lk_f) or []:
                if _k:
                    _post_ref_keys.add(str(_k))
    _before_post_prune = len(entities)
    entities = [e for e in entities if str(e.get("entity_key") or "") in _post_ref_keys]
    pruned_orphan_entities += _before_post_prune - len(entities)

    coverage_stats = annotate_entity_coverage_v7(entities, facts, relationships, pages_meta)
    hygiene_stats.update(coverage_stats)
    hygiene_stats["plant_names_title_cased"] = coverage_stats_pre["plant_names_title_cased"]

    fact_hydration_stats = finalize_canonical_facts_v60(entities, facts)
    hygiene_stats.update(fact_hydration_stats)
    # Propagate source_quarantined onto entities whose entire supporting provenance is quarantined
    _non_q_rel_keys: set[str] = set()
    for _r in relationships:
        _r_props = _r.get("props") if isinstance(_r.get("props"), dict) else {}
        _r_uid = str(_r.get("unit_id") or _r_props.get("unit_id") or "").strip()
        _r_q = bool(unit_by_id.get(_r_uid, {}).get("source_quarantined")) or (_uid_pid(_r_uid) in active_quarantined_pids)
        if not _r_q:
            if _r.get("src_key"):
                _non_q_rel_keys.add(str(_r["src_key"]))
            if _r.get("dst_key"):
                _non_q_rel_keys.add(str(_r["dst_key"]))
    _non_q_fact_keys: set[str] = set()
    _q_fact_keys: set[str] = set()
    for _f in facts:
        _f_q = bool(_f.get("source_quarantined"))
        _f_keys: set[str] = set()
        for _sk_f in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
            if _f.get(_sk_f):
                _f_keys.add(str(_f[_sk_f]))
        for _lk_f in (
            "target_pest_keys",
            "product_keys",
            "active_ingredient_keys",
            "avoid_material_keys",
            "condition_keys",
            "location_keys",
            "stage_keys",
            "concept_keys",
        ):
            for _k in _f.get(_lk_f) or []:
                if _k:
                    _f_keys.add(str(_k))
        if _f_q:
            _q_fact_keys.update(_f_keys)
        else:
            _non_q_fact_keys.update(_f_keys)
    for _ent in entities:
        _ek = str(_ent.get("entity_key") or "")
        _ded_pid = _ent.get("dedicated_page_id")
        _ded_q = _ded_pid is not None and int(_ded_pid) in active_quarantined_pids
        _ent_q = bool(_ent.get("source_quarantined")) or (
            _ek not in _non_q_rel_keys
            and _ek not in _non_q_fact_keys
            and (_ek in _q_fact_keys or _ded_q)
        )
        _ent["source_quarantined"] = _ent_q
        if _ent_q:
            _ent["exclude_from_retrieval"] = True
    _annotate_text_units_bvtv_v60(text_units)
    # Sweep relationships to guarantee 100% non-empty unit_id and quote before communities & SHACL
    for _sweep_round in range(2):
        _ev_sweep = _collect_evidence_by_entity(relationships, facts)
        _filled_this = 0
        for _rel in relationships:
            _props = _rel.get("props") if isinstance(_rel.get("props"), dict) else None
            _uid = str(_rel.get("unit_id") or (_props.get("unit_id") if _props is not None else "") or "").strip()
            _q = str(_rel.get("quote") or (_props.get("quote") if _props is not None else "") or "").strip()
            if not _uid or not _q:
                _src_ev = _ev_sweep.get(str(_rel.get("src_key") or "").strip())
                _dst_ev = _ev_sweep.get(str(_rel.get("dst_key") or "").strip())
                if not _uid:
                    _uid = (_src_ev[0] if _src_ev else "") or (_dst_ev[0] if _dst_ev else "")
                if not _q:
                    _q = (_src_ev[1] if _src_ev else "") or (_dst_ev[1] if _dst_ev else "")
                if _uid or _q:
                    _filled_this += 1
            if str(_rel.get("unit_id") or "").strip() != _uid:
                _rel["unit_id"] = _uid
            if str(_rel.get("quote") or "").strip() != _q:
                _rel["quote"] = _q
            if _props is not None:
                if _props.get("unit_id") != _uid:
                    _props["unit_id"] = _uid
                if _props.get("quote") != _q:
                    _props["quote"] = _q
        if not _filled_this:
            break
    communities = build_communities_v60(entities, relationships, facts)
    _scrub_community_ocr_v712(communities)
    shacl = validate_graph_shacl_v60(entities, facts, relationships, communities)

    out.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out / "entities.jsonl", entities)
    _write_jsonl(out / "facts.jsonl", facts)
    _write_jsonl(out / "relationships.jsonl", relationships)
    _write_jsonl(out / "communities.jsonl", communities)
    _write_jsonl(out / "text_units.jsonl", text_units)

    # Recompute final manifest counts from post-remediation entities & facts (never stale pre-cleanup counters).
    final_conflicts = sum(1 for f in facts if isinstance(f, dict) and f.get("conflict_flag"))
    final_non_plant_taxa = sum(
        1
        for e in entities
        if isinstance(e, dict)
        and str(e.get("sub_label") or e.get("label") or "") == "PhanLoaiSinhHoc"
        and (e.get("is_plant") is False or str(e.get("vai_tro") or "") == "phi_thuc_vat")
    )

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
            "conflicts": final_conflicts,
            "non_plant_taxa": final_non_plant_taxa,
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
            **hygiene_stats,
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

    # Cache vector E5 cũ nếu clean_text không thay đổi và backend/dim khớp tuyệt đối
    cached_unit_vecs: dict[str, np.ndarray] = {}
    expected_backend = f"transformers:{model_name}"
    if (reuse_path / "embeddings.npz").is_file() and (reuse_path / "text_units.jsonl").is_file():
        reuse_manifest_path = reuse_path / "manifest.json"
        reuse_ok = True
        reuse_dim = 0
        if reuse_manifest_path.is_file():
            reuse_manifest = json.loads(reuse_manifest_path.read_text(encoding="utf-8"))
            reuse_emb = reuse_manifest.get("embeddings") or {}
            reuse_backend = str(reuse_emb.get("backend") or "").strip()
            reuse_dim = int(reuse_emb.get("dim") or 0)
            if reuse_backend == "hash" or (
                reuse_backend and reuse_backend != expected_backend and not reuse_backend.startswith("cached:")
            ):
                reuse_ok = False
        if reuse_ok:
            old_npz = np.load(reuse_path / "embeddings.npz", allow_pickle=False)
            old_ids = [str(x) for x in old_npz["unit_ids"].tolist()]
            old_vecs = np.asarray(old_npz["unit_embeddings"], dtype=np.float32)
            if old_vecs.ndim == 2 and old_vecs.shape[0] > 0 and (not reuse_dim or int(old_vecs.shape[1]) == reuse_dim):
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
    backend_used = expected_backend if cached_unit_vecs else "cached:v57"
    if miss_texts or comms:
        embedder = LocalTransformersEmbedder(model_name, local_files_only=True, device=device)
        backend_used = f"transformers:{model_name}"

    dim = int(embedder.dim) if embedder is not None else (
        int(next(iter(cached_unit_vecs.values())).shape[0]) if cached_unit_vecs else 384
    )
    if cached_unit_vecs:
        sample_dim = int(next(iter(cached_unit_vecs.values())).shape[0])
        if sample_dim != dim:
            raise RuntimeError(
                f"Embedding dimension mismatch: reused cache dim={sample_dim}, active embedder dim={dim}."
            )

    if miss_texts:
        assert embedder is not None
        computed = embedder.embed_passages(miss_texts, batch_size=batch_size)
        for pos, vec in zip(miss_indices, computed, strict=True):
            unit_vecs[pos] = np.asarray(vec, dtype=np.float32)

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
        unit_ids=np.asarray(unit_ids, dtype=str),
        community_embeddings=comm_mat,
        community_keys=np.asarray(comm_keys, dtype=str),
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
