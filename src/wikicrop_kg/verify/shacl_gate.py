"""WikiCrop-KG v6.0 — Declarative SHACL-style validation gate (zero manual waivers)."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx

from wikicrop_kg.verify.pesticide_safety_gate import assess_pesticide_regulatory_status

_DEFAULT_RULES_PATH = Path(__file__).with_name("rules_v60.json")

_VN_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđĐ]"
)
_TOXIN_RE = re.compile(
    r"\b(?:ricin|abrin|cyanide|xianua|aflatoxin|solanin|solanine|độc\s+tố|doc\s+to)\b",
    re.IGNORECASE,
)
_HEAVY_METAL_RE = re.compile(
    r"(?<!\w)(?:cadimi|cadmium|arsen|asen|thủy\s+ngân|thuy\s+ngan|mercury|lead|chì)(?!\w)",
    re.IGNORECASE,
)
_LOWER_TAXON_RANKS = frozenset({"ho", "phan_ho", "tong", "phan_tong", "chi", "phan_chi", "loai", "duoi_loai"})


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
    disallow_toxins = bool(rules.get("disallow_forbidden_toxin_nutrient", True))
    require_comm_hier = bool(rules.get("require_community_hierarchy", True))
    disallow_taxon_jump = bool(rules.get("disallow_taxon_shortcut_jump", True))
    disallow_day_exp = bool(rules.get("disallow_calendar_year_day_explosion", True))
    disallow_ocr_leak = bool(rules.get("disallow_ocr_canonical_numeric_leak", True))
    require_fact_key_labels = bool(rules.get("require_fact_key_target_labels", True))
    disallow_cross_species = bool(rules.get("disallow_cross_species_variety_contamination", True))
    require_concrete_labels = bool(rules.get("require_concrete_entity_labels", False))
    disallow_dangling = bool(rules.get("disallow_dangling_references", False))
    ocr_pat_raw = str(rules.get("ocr_leak_pattern") or "")
    ocr_pat = re.compile(ocr_pat_raw) if ocr_pat_raw else None

    ent_by_key: dict[str, dict[str, Any]] = {}
    label_by_key: dict[str, str] = {}
    for ent in entities:
        if not isinstance(ent, dict):
            continue
        ek = str(ent.get("entity_key") or "")
        lbl = str(ent.get("sub_label") or ent.get("label") or "")
        if ek:
            ent_by_key[ek] = ent
            if lbl:
                label_by_key[ek] = lbl

    violations: list[dict[str, Any]] = []

    if require_concrete_labels:
        _abstract_super = {"ThucTheCayTrong", "KhaiNiemMien"}
        for idx, ent in enumerate(entities):
            if not isinstance(ent, dict):
                continue
            ek = str(ent.get("entity_key") or f"ent[{idx}]")
            lbl_raw = str(ent.get("label") or "").strip()
            sub_raw = str(ent.get("sub_label") or "").strip()
            if lbl_raw in _abstract_super or (sub_raw and lbl_raw and lbl_raw != sub_raw):
                violations.append({
                    "code": "ENTITY_LABEL_SUBLABEL_MISMATCH",
                    "target": ek,
                    "message": f"Entity {ek} has abstract/mismatched label={lbl_raw!r} vs sub_label={sub_raw!r}",
                })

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

        if disallow_dangling and ent_by_key:
            if src_key and src_key not in ent_by_key:
                violations.append({
                    "code": "DANGLING_EDGE_ENDPOINT",
                    "target": f"rel[{idx}]",
                    "message": f"Edge {rtype} has dangling src_key={src_key!r}",
                })
            if dst_key and dst_key not in ent_by_key:
                violations.append({
                    "code": "DANGLING_EDGE_ENDPOINT",
                    "target": f"rel[{idx}]",
                    "message": f"Edge {rtype} has dangling dst_key={dst_key!r}",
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

        if disallow_toxins:
            dst_ent = ent_by_key.get(dst_key, {})
            dst_name = f"{dst_ent.get('ten') or ''} {dst_key}"
            if rtype == "CUNG_CAP_DUONG_CHAT" and _TOXIN_RE.search(dst_name):
                violations.append({
                    "code": "FORBIDDEN_TOXIN_NUTRIENT",
                    "target": f"rel[{idx}]",
                    "message": f"Toxin linked as nutrient via CUNG_CAP_DUONG_CHAT: {src_key} -> {dst_key}",
                })
            elif rtype == "CHUA_HOAT_CHAT" and src_label == "SanPhamVatTu" and _HEAVY_METAL_RE.search(dst_name):
                violations.append({
                    "code": "FORBIDDEN_TOXIN_NUTRIENT",
                    "target": f"rel[{idx}]",
                    "message": f"Heavy metal linked as active ingredient via CHUA_HOAT_CHAT: {src_key} -> {dst_key}",
                })

        if disallow_taxon_jump and rtype == "BAO_GOM" and src_label == "PhanLoaiSinhHoc" and dst_label == "PhanLoaiSinhHoc":
            src_ten = str(ent_by_key.get(src_key, {}).get("ten") or "").strip().lower()
            dst_rank = str(ent_by_key.get(dst_key, {}).get("rank") or "").strip().lower()
            if (src_key == "phanloaisinhhoc:plantae" or src_ten == "plantae") and dst_rank in _LOWER_TAXON_RANKS:
                violations.append({
                    "code": "TAXON_SHORTCUT_JUMP",
                    "target": f"rel[{idx}]",
                    "message": f"Direct Plantae -> {dst_rank} shortcut jump: {src_key} -> {dst_key}",
                })

    if disallow_taxon_jump:
        for ent in entities:
            if not isinstance(ent, dict):
                continue
            ek = str(ent.get("entity_key") or "")
            lbl = str(ent.get("sub_label") or ent.get("label") or "")
            if lbl == "PhanLoaiSinhHoc":
                ten = str(ent.get("ten") or "").strip()
                if ten and _VN_DIACRITIC_RE.search(ten):
                    violations.append({
                        "code": "TAXON_SHORTCUT_JUMP",
                        "target": ek,
                        "message": f"Vietnamese common name used as PhanLoaiSinhHoc: {ek} ({ten!r})",
                    })

    if disallow_cross_species:
        var_parents: dict[str, set[str]] = defaultdict(set)
        for rel in relationships:
            if not isinstance(rel, dict) or str(rel.get("rel_type") or "") != "BAO_GOM":
                continue
            sk = str(rel.get("src_key") or "")
            dk = str(rel.get("dst_key") or "")
            sl = str(rel.get("src_label") or label_by_key.get(sk) or "")
            dl = str(rel.get("dst_label") or label_by_key.get(dk) or "")
            if sl == "CayTrong" and dl == "GiongCay" and sk and dk:
                var_parents[dk].add(sk)
        for vk, parents in sorted(var_parents.items()):
            if len(parents) >= 2:
                violations.append({
                    "code": "CROSS_SPECIES_VARIETY_CONTAMINATION",
                    "target": vk,
                    "message": f"GiongCay {vk} has multiple CayTrong parents via BAO_GOM: {sorted(parents)}",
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
            reg = assess_pesticide_regulatory_status(fact)
            banned = list(reg.get("banned_materials") or [])
            if reg.get("regulatory_status") == "banned_or_withdrawn_vn" and fact.get("regulatory_status") != "banned_or_withdrawn_vn":
                violations.append({
                    "code": "MISSING_BANNED_BVTV_ANNOTATION",
                    "target": fid,
                    "message": f"Fact {fid} mentions banned BVTV {banned} without regulatory_status='banned_or_withdrawn_vn'",
                })

        if (
            disallow_day_exp
            and str(fact.get("fact_type") or "") == "QuanSatTinhTrang"
            and str(fact.get("canonical_unit") or "") == "ngày"
        ):
            cmin = fact.get("canonical_value_min")
            cmax = fact.get("canonical_value_max")
            if (isinstance(cmin, (int, float)) and cmin > 500000) or (
                isinstance(cmax, (int, float)) and cmax > 500000
            ):
                violations.append({
                    "code": "CALENDAR_YEAR_DAY_EXPLOSION",
                    "target": fid,
                    "message": f"Fact {fid} has exploded day value: min={cmin}, max={cmax}",
                })

        if (
            disallow_ocr_leak
            and fact.get("ocr_temp_suspect") is True
            and (fact.get("canonical_value_min") is not None or fact.get("canonical_value_max") is not None)
        ):
            violations.append({
                "code": "OCR_CANONICAL_NUMERIC_LEAK",
                "target": fid,
                "message": f"Fact {fid} has ocr_temp_suspect=True with non-null canonical numeric values",
            })

        if (
            disallow_dangling
            and ent_by_key
            and str(fact.get("fact_type") or "") == "HuongDanDacTri"
            and (fact.get("target_pest_keys") or [])
            and not (fact.get("target_pests") or [])
            and any(str(k or "").strip() in ent_by_key and ent_by_key[str(k or "").strip()].get("ten") for k in (fact.get("target_pest_keys") or []))
            and str(fact.get("fact_id") or "").startswith("pg:")
            and bool(fact.get("concept_keys"))
        ):
            violations.append({
                "code": "PESTICIDE_MISSING_TARGET_PEST_NAMES",
                "target": fid,
                "message": f"Fact {fid} has target_pest_keys but empty target_pests display names",
            })

        if require_fact_key_labels:
            for ak in fact.get("active_ingredient_keys") or []:
                aks = str(ak or "")
                if aks in label_by_key and label_by_key[aks] != "HoatChatDuongChat":
                    violations.append({
                        "code": "FACT_KEY_TARGET_LABEL_MISMATCH",
                        "target": fid,
                        "message": f"Fact {fid} active_ingredient_keys contains {aks} ({label_by_key[aks]})",
                    })
            for lk in fact.get("location_keys") or []:
                lks = str(lk or "")
                if lks in label_by_key and label_by_key[lks] != "DiaDanh":
                    violations.append({
                        "code": "FACT_KEY_TARGET_LABEL_MISMATCH",
                        "target": fid,
                        "message": f"Fact {fid} location_keys contains {lks} ({label_by_key[lks]})",
                    })

        if disallow_dangling and ent_by_key:
            for sk_field in ("subject_key", "baseline_subject_key", "trait_key", "stage_key", "part_key"):
                ref_k = str(fact.get(sk_field) or "").strip()
                if ref_k and ref_k not in ent_by_key:
                    violations.append({
                        "code": "DANGLING_FACT_ENTITY_KEY",
                        "target": fid,
                        "message": f"Fact {fid} field {sk_field} references missing entity {ref_k!r}",
                    })
            for lk_field in (
                "target_pest_keys",
                "product_keys",
                "active_ingredient_keys",
                "avoid_material_keys",
                "condition_keys",
                "location_keys",
                "concept_keys",
            ):
                for raw_k in fact.get(lk_field) or []:
                    ref_k = str(raw_k or "").strip()
                    if ref_k and ref_k not in ent_by_key:
                        violations.append({
                            "code": "DANGLING_FACT_ENTITY_KEY",
                            "target": fid,
                            "message": f"Fact {fid} field {lk_field} references missing entity {ref_k!r}",
                        })

    if ocr_pat is not None:
        for idx, ent in enumerate(entities):
            if not isinstance(ent, dict):
                continue
            ek = str(ent.get("entity_key") or f"ent[{idx}]")
            ten = str(ent.get("ten") or "")
            if ten and ocr_pat.search(ten):
                violations.append({
                    "code": "OCR_LEAK_IN_ENTITY",
                    "target": ek,
                    "message": f"Entity {ek} name {ten!r} contains OCR degree artifact",
                })
        for idx, fact in enumerate(facts):
            if not isinstance(fact, dict):
                continue
            if fact.get("exclude_from_retrieval") or fact.get("source_quarantined"):
                continue
            fid = str(fact.get("fact_id") or f"fact[{idx}]")
            f_text = f"{fact.get('raw_value') or ''} {fact.get('unit_raw') or ''}".strip()
            is_safely_quarantined = (
                fact.get("unit_anomaly") is True
                and fact.get("canonical_value_min") is None
                and fact.get("canonical_value_max") is None
            )
            if is_safely_quarantined:
                continue
            has_ocr_match = bool(f_text and ocr_pat.search(f_text)) and not (
                fact.get("unit_raw") in {"°C", "ºC"} and re.search(r"[°º]\s*C", str(fact.get("raw_value") or ""))
            )
            if fact.get("ocr_temp_suspect") is True or has_ocr_match:
                violations.append({
                    "code": "OCR_LEAK_IN_FACT",
                    "target": fid,
                    "message": f"Active fact {fid} contains OCR degree artifact ({f_text!r})",
                })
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

    if require_comm_hier and communities:
        comm_by_key = {
            str(c.get("community_key") or ""): c
            for c in communities
            if isinstance(c, dict) and c.get("community_key")
        }
        rel_graph = nx.Graph()
        for rel in relationships:
            if not isinstance(rel, dict):
                continue
            sk = str(rel.get("src_key") or "")
            dk = str(rel.get("dst_key") or "")
            if sk and dk and sk != dk and sk not in {"taxon:plantae", "phanloaisinhhoc:plantae"} and dk not in {"taxon:plantae", "phanloaisinhhoc:plantae"}:
                rel_graph.add_edge(sk, dk)

        for ck, comm in comm_by_key.items():
            members = [str(m) for m in (comm.get("member_keys") or []) if m]
            member_set = set(members)
            if int(comm.get("level", -1)) == 0:
                pck = str(comm.get("parent_community_key") or "")
                parent = comm_by_key.get(pck)
                if not parent:
                    violations.append({
                        "code": "COMMUNITY_HIERARCHY_VIOLATION",
                        "target": ck,
                        "message": f"L0 community {ck} has missing parent_community_key={pck!r}",
                    })
                else:
                    parent_set = {str(m) for m in (parent.get("member_keys") or []) if m}
                    if not member_set.issubset(parent_set):
                        diff = len(member_set - parent_set)
                        violations.append({
                            "code": "COMMUNITY_HIERARCHY_VIOLATION",
                            "target": ck,
                            "message": f"L0 community {ck} has {diff} member(s) not in parent {pck}",
                        })
            if len(member_set) >= 2:
                present = [m for m in member_set if m in rel_graph]
                if len(present) != len(member_set) or not nx.is_connected(rel_graph.subgraph(present)):
                    violations.append({
                        "code": "COMMUNITY_HIERARCHY_VIOLATION",
                        "target": ck,
                        "message": f"Community {ck} is internally disconnected in the relationship graph",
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
