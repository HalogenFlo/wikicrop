"""Nạp cấu hình curation tường minh cho WikiCrop-KG v5.3 và v5.4."""

from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key

_CURATION_DIR = Path(__file__).resolve().parents[3] / "data" / "curation"
_DEFAULT_CURATION_V53_PATH = _CURATION_DIR / "kg_curation_v53.json"
_DEFAULT_CURATION_V54_PATH = _CURATION_DIR / "kg_curation_v54.json"
_DEFAULT_CURATION_V55_PATH = _CURATION_DIR / "kg_curation_v55.json"
_DEFAULT_CURATION_V56_PATH = _CURATION_DIR / "kg_curation_v56.json"
_DEFAULT_CURATION_V57_PATH = _CURATION_DIR / "kg_curation_v57.json"


def _empty_curation() -> dict[str, Any]:
    return {
        "canonical_nhom_cay": [],
        "nhom_alias_to_canon": {},
        "crop_taxon_overrides": {},
        "infobox_taxon_sanitization": {},
        "crop_group_overrides": {},
        "crop_merge_by_source": {},
        "crop_reclassifications": {},
        "crop_english_to_vi": {},
        "crop_role_by_norm": {},
        "quarantined_infobox_pages": set(),
        "quarantined_forbidden_aliases": {},
        "subtribe_and_subrank_denylist": set(),
        "non_plant_taxon_keys": set(),
        "taxon_backbone_chains": {},
        "concept_reclassifications": {},
    }


@lru_cache(maxsize=8)
def _load_curation_from_path(path_str: str) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        return _empty_curation()
    raw = json.loads(path.read_text(encoding="utf-8"))

    nhom_alias_to_canon: dict[str, dict[str, Any]] = {}
    for grp in raw.get("canonical_nhom_cay") or []:
        canon_entry = {"key": str(grp["key"]), "ten": str(grp["ten"])}
        nhom_alias_to_canon[norm_vi_key(canon_entry["ten"])] = canon_entry
        for al in grp.get("aliases") or []:
            nhom_alias_to_canon[norm_vi_key(str(al))] = canon_entry

    crop_merge_by_source: dict[str, dict[str, str]] = {}
    for m in raw.get("crop_merges") or []:
        tgt_ten = str(m["target_ten"])
        tgt_key = str(m["target_key"])
        for src in m.get("source_names") or []:
            crop_merge_by_source[norm_vi_key(str(src))] = {
                "target_ten": tgt_ten,
                "target_key": tgt_key,
            }

    crop_reclass: dict[str, dict[str, str]] = {
        norm_vi_key(k): dict(v) for k, v in (raw.get("crop_reclassifications") or {}).items()
    }
    crop_taxon_overrides: dict[str, dict[str, str]] = {
        norm_vi_key(k): dict(v) for k, v in (raw.get("crop_taxon_overrides") or {}).items()
    }
    crop_en_to_vi: dict[str, str] = {
        norm_vi_key(k): str(v) for k, v in (raw.get("crop_english_to_vi") or {}).items()
    }
    crop_role_by_norm: dict[str, str] = {}
    for role_name, names in (raw.get("crop_roles") or {}).items():
        for nm in names or []:
            crop_role_by_norm[norm_vi_key(str(nm))] = str(role_name)

    forbidden_aliases: dict[int, set[str]] = {}
    for pid_k, vals in (raw.get("quarantined_forbidden_aliases") or {}).items():
        if str(pid_k).isdigit():
            forbidden_aliases[int(pid_k)] = {norm_vi_key(str(v)) for v in (vals or []) if str(v).strip()}

    infobox_sanitization: dict[int, dict[str, Any]] = {}
    for pid_k, spec in (raw.get("infobox_taxon_sanitization") or {}).items():
        if str(pid_k).isdigit() and isinstance(spec, dict):
            infobox_sanitization[int(pid_k)] = dict(spec)

    return {
        "version": str(raw.get("version") or ""),
        "canonical_nhom_cay": list(raw.get("canonical_nhom_cay") or []),
        "nhom_alias_to_canon": nhom_alias_to_canon,
        "crop_taxon_overrides": crop_taxon_overrides,
        "infobox_taxon_sanitization": infobox_sanitization,
        "crop_group_overrides": {
            norm_vi_key(str(k)): str(v) for k, v in (raw.get("crop_group_overrides") or {}).items()
        },
        "crop_merge_by_source": crop_merge_by_source,
        "crop_reclassifications": crop_reclass,
        "crop_english_to_vi": crop_en_to_vi,
        "crop_role_by_norm": crop_role_by_norm,
        "quarantined_infobox_pages": {int(x) for x in (raw.get("quarantined_infobox_pages") or [])},
        "quarantined_forbidden_aliases": forbidden_aliases,
        "subtribe_and_subrank_denylist": {
            norm_vi_key(str(x)) for x in (raw.get("subtribe_and_subrank_denylist") or []) if str(x).strip()
        },
        "non_plant_taxon_keys": {str(x) for x in (raw.get("non_plant_taxon_keys") or []) if str(x).strip()},
        "taxon_backbone_chains": {
            norm_vi_key(str(k)): dict(v) for k, v in (raw.get("taxon_backbone_chains") or {}).items()
        },
        "concept_reclassifications": {
            str(k): dict(v) for k, v in (raw.get("concept_reclassifications") or {}).items()
        },
    }


def load_curation_v53(path_str: str | None = None) -> dict[str, Any]:
    """Đọc và chuẩn bị bảng tra cứu curation v5.3 từ JSON (giữ tương thích ngược)."""
    path = Path(path_str) if path_str else _DEFAULT_CURATION_V53_PATH
    return copy.deepcopy(_load_curation_from_path(str(path)))


def load_curation_v54(path_str: str | None = None) -> dict[str, Any]:
    """Đọc và chuẩn bị bảng tra cứu curation v5.4 từ JSON (fallback sang v5.3 nếu thiếu)."""
    path = Path(path_str) if path_str else (
        _DEFAULT_CURATION_V54_PATH if _DEFAULT_CURATION_V54_PATH.exists() else _DEFAULT_CURATION_V53_PATH
    )
    return copy.deepcopy(_load_curation_from_path(str(path)))


def load_curation_v55(path_str: str | None = None) -> dict[str, Any]:
    """Đọc và chuẩn bị bảng tra cứu curation v5.5 từ JSON (fallback sang v5.4 nếu thiếu)."""
    path = Path(path_str) if path_str else (
        _DEFAULT_CURATION_V55_PATH if _DEFAULT_CURATION_V55_PATH.exists() else _DEFAULT_CURATION_V54_PATH
    )
    return copy.deepcopy(_load_curation_from_path(str(path)))


def load_curation_v56(path_str: str | None = None) -> dict[str, Any]:
    """Đọc và chuẩn bị bảng tra cứu curation v5.6 từ JSON (kế thừa đầy đủ v5.5 + quy tắc mở rộng)."""
    path = Path(path_str) if path_str else (
        _DEFAULT_CURATION_V56_PATH if _DEFAULT_CURATION_V56_PATH.exists() else _DEFAULT_CURATION_V55_PATH
    )
    res = copy.deepcopy(_load_curation_from_path(str(path)))
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    ver_raw = str(raw.get("version") or "5.6")
    res["version"] = "5.6" if "5.6" in ver_raw or path == _DEFAULT_CURATION_V56_PATH else ver_raw
    res["version_tag"] = ver_raw
    res["quarantined_pages"] = sorted(
        {int(p) for p in (raw.get("quarantined_pages") or res.get("quarantined_infobox_pages") or {245, 331, 382, 863, 864})}
    )
    res["banned_bvtv_active_keys"] = list(raw.get("banned_bvtv_active_keys") or [])
    res["drop_entity_keys"] = set(raw.get("drop_entity_keys") or [])
    res["entity_merges"] = dict(raw.get("entity_merges") or {})
    res["drop_relationship_tuples"] = {tuple(x) for x in (raw.get("drop_relationship_tuples") or []) if len(x) == 3}
    res["qualitative_vi_map"] = dict(raw.get("qualitative_vi_map") or {})
    res["fact_patches"] = dict(raw.get("fact_patches") or {})
    return res


def load_curation_v57(path_str: str | None = None) -> dict[str, Any]:
    """Đọc và chuẩn bị bảng tra cứu curation v5.7 từ JSON (kế thừa đầy đủ v5.6 + bản vá kiểm toán)."""
    path = Path(path_str) if path_str else (
        _DEFAULT_CURATION_V57_PATH if _DEFAULT_CURATION_V57_PATH.exists() else _DEFAULT_CURATION_V56_PATH
    )
    res = load_curation_v56(str(path))
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    ver_raw = str(raw.get("version") or "5.7")
    res["version"] = "5.7" if "5.7" in ver_raw or path == _DEFAULT_CURATION_V57_PATH else ver_raw
    res["version_tag"] = ver_raw
    res["entity_renames"] = dict(raw.get("entity_renames") or {})
    res["edge_remaps"] = list(raw.get("edge_remaps") or [])
    return res
