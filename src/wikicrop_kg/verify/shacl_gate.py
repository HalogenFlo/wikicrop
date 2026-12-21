"""WikiCrop-KG v6.0 — Declarative SHACL-style validation gate (zero manual waivers)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from wikicrop_kg.verify.pesticide_safety_gate import detect_banned_bvtv_materials

_DEFAULT_RULES_PATH = Path(__file__).with_name("rules_v60.json")


def load_rules_v60(rules_path: Path | str | None = None) -> dict[str, Any]:
    path = Path(rules_path) if rules_path is not None else _DEFAULT_RULES_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_graph_shacl_v60(
    entities: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    relationships: list[dict[str, Any]],
    communities: list[dict[str, Any]],
    rules_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate entities, facts, relationships, and communities against declarative rules_v60.json."""
    rules = load_rules_v60(rules_path)
    allowed = {tuple(sig) for sig in rules.get("allowed_edge_signatures", [])}
    reversed_sigs = {tuple(sig) for sig in rules.get("disallowed_reversed_signatures", [])}
    disallow_self_loops = bool(rules.get("disallow_self_loops", True))
    require_quote = bool(rules.get("require_quote", True))
    require_offsets = bool(rules.get("require_char_offsets", True))
    require_min_le_max = bool(rules.get("require_min_le_max", True))
    require_banned_annot = bool(rules.get("require_banned_bvtv_annotation", True))
    disallow_orphans = bool(rules.get("disallow_orphan_entities", False))
    ocr_pat_raw = str(rules.get("ocr_leak_pattern") or "")
    ocr_pat = re.compile(ocr_pat_raw) if ocr_pat_raw else None

    label_by_key: dict[str, str] = {}
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        ek = str(ent.get("entity_key") or "")
        lbl = str(ent.get("sub_label") or ent.get("label") or "")
        if ek and lbl:
            label_by_key[ek] = lbl

    violations: list[dict[str, Any]] = []

    for idx, rel in enumerate(relationships):
        if not isinstance(rel, dict):
            continue
        props = rel.get("props") if isinstance(rel.get("props"), dict) else {}
        rtype = str(rel.get("rel_type") or "")
        src_key = str(rel.get("src_key") or "")
        dst_key = str(rel.get("dst_key") or "")
        src_label = str(rel.get("src_label") or label_by_key.get(src_key) or "")
        dst_label = str(rel.get("dst_label") or label_by_key.get(dst_key) or "")
        quote = str(rel.get("quote") if "quote" in rel else props.get("quote") or "").strip()
        char_start = rel.get("char_start") if "char_start" in rel else props.get("char_start")
        char_end = rel.get("char_end") if "char_end" in rel else props.get("char_end")

        if disallow_self_loops and src_key and src_key == dst_key:
            violations.append({
                "code": "SELF_LOOP",
                "target": f"rel[{idx}]",
                "message": f"Self-loop edge {rtype} on {src_key}",
            })

        sig = (rtype, src_label, dst_label)
        if sig in reversed_sigs:
            violations.append({
                "code": "REVERSED_EDGE_DIRECTION",
                "target": f"rel[{idx}]",
                "message": f"Reversed edge direction: {rtype} ({src_label} -> {dst_label})",
            })
        elif allowed and src_label and dst_label and sig not in allowed:
            violations.append({
                "code": "DISALLOWED_EDGE_SIGNATURE",
                "target": f"rel[{idx}]",
                "message": f"Disallowed edge signature: {rtype} ({src_label} -> {dst_label})",
            })

        if require_quote and not quote:
            violations.append({
                "code": "MISSING_QUOTE",
                "target": f"rel[{idx}]",
                "message": f"Edge {rtype} ({src_key} -> {dst_key}) is missing quote provenance",
            })

        if require_offsets and (
            char_start is None
            or char_end is None
            or not isinstance(char_start, (int, float))
            or not isinstance(char_end, (int, float))
            or int(char_end) <= int(char_start)
        ):
            violations.append({
                "code": "INVALID_CHAR_OFFSET",
                "target": f"rel[{idx}]",
                "message": f"Edge {rtype} ({src_key} -> {dst_key}) has missing/invalid char offsets",
            })

    for idx, fact in enumerate(facts):
        if not isinstance(fact, dict):
            continue
        fid = str(fact.get("fact_id") or f"fact[{idx}]")
        if require_min_le_max:
            for lo_k, hi_k in (("gia_tri_min", "gia_tri_max"), ("canonical_value_min", "canonical_value_max")):
                lo = fact.get(lo_k)
                hi = fact.get(hi_k)
                if lo is not None and hi is not None and float(lo) > float(hi):
                    violations.append({
                        "code": "MIN_GT_MAX",
                        "target": fid,
                        "message": f"Fact {fid} has {lo_k}={lo} > {hi_k}={hi}",
                    })

        if require_banned_annot:
            mats: list[str] = []
            for mk in ("materials", "product_names", "active_ingredient_names"):
                val = fact.get(mk) or []
                if isinstance(val, list):
                    mats.extend(str(x) for x in val if str(x or "").strip())
            ev_quotes = " ".join(
                str(ev.get("quote") or "")
                for ev in (fact.get("evidence") or [])
                if isinstance(ev, dict)
            )
            banned = detect_banned_bvtv_materials(
                mats,
                summary=str(fact.get("summary") or ""),
                quote=str(fact.get("quote") or ev_quotes),
            )
            if banned and fact.get("regulatory_status") != "banned_or_withdrawn_vn":
                violations.append({
                    "code": "MISSING_BANNED_BVTV_ANNOTATION",
                    "target": fid,
                    "message": f"Fact {fid} mentions banned BVTV {banned} without regulatory_status='banned_or_withdrawn_vn'",
                })

    if ocr_pat is not None:
        for idx, comm in enumerate(communities):
            if not isinstance(comm, dict):
                continue
            ck = str(comm.get("community_key") or f"comm[{idx}]")
            text = f"{comm.get('tieu_de') or ''} {comm.get('tom_tat') or ''}"
            if ocr_pat.search(text):
                violations.append({
                    "code": "OCR_LEAK_IN_COMMUNITY",
                    "target": ck,
                    "message": f"Community {ck} contains OCR degree artifact in title/summary",
                })

    if disallow_orphans and (facts or relationships):
        referenced_keys: set[str] = set()
        for rel in relationships:
            if isinstance(rel, dict):
                if rel.get("src_key"):
                    referenced_keys.add(str(rel["src_key"]))
                if rel.get("dst_key"):
                    referenced_keys.add(str(rel["dst_key"]))
        for fact in facts:
            if not isinstance(fact, dict):
                continue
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
        for ent in entities:
            if not isinstance(ent, dict):
                continue
            ek = str(ent.get("entity_key") or "")
            if ek and ek not in referenced_keys:
                violations.append({
                    "code": "ORPHAN_ENTITY",
                    "target": ek,
                    "message": f"Entity {ek} ({ent.get('sub_label') or ent.get('label') or ''}) has degree 0",
                })

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "stats": {
            "entity_count": len(entities),
            "fact_count": len(facts),
            "relationship_count": len(relationships),
            "community_count": len(communities),
            "violation_count": len(violations),
        },
    }
