"""Phân nhóm họ tính trạng nông học (trait_family) từ Ontology JSON + sparse semantic fallback."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.semantic_router import _cosine_sparse, _sparse_features

_ONTOLOGY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "trait_families.json"


@lru_cache(maxsize=1)
def load_trait_family_ontology() -> dict[str, Any]:
    """Load versioned agronomic trait-family definitions & unit fallbacks from JSON."""
    if not _ONTOLOGY_PATH.is_file():
        return {}
    try:
        payload = json.loads(_ONTOLOGY_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError, ValueError):
        return {}


_TF_DATA = load_trait_family_ontology()
_SEMANTIC_THRESHOLD = float(_TF_DATA.get("semantic_fallback_threshold", 0.24))

_TRAIT_FAMILY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (str(item["family_id"]), re.compile(str(item["pattern"])))
    for item in (_TF_DATA.get("families") or [])
    if isinstance(item, dict) and item.get("family_id") and item.get("pattern")
)

_TRAIT_FAMILY_PROTOS: tuple[tuple[str, list[Any]], ...] = tuple(
    (
        str(item["family_id"]),
        [_sparse_features(str(p)) for p in (item.get("prototypes_vi") or []) if str(p).strip()],
    )
    for item in (_TF_DATA.get("families") or [])
    if isinstance(item, dict) and item.get("family_id") and item.get("prototypes_vi")
)

_UNIT_FALLBACKS: dict[str, str] = {
    str(k): str(v) for k, v in (_TF_DATA.get("unit_fallbacks") or {}).items()
}


def assign_trait_family(trait_name: str, canonical_unit: str = "") -> str:
    """Ánh xạ tên tính trạng chi tiết (và đơn vị chuẩn nếu có) sang 1 họ tính trạng thống nhất, tôn trọng tương thích đơn vị."""
    nk = norm_vi_key(trait_name)
    u_nk = norm_vi_key(canonical_unit)
    # Tách rõ trường hợp tính trạng năng suất/tăng trưởng đo bằng % (so sánh tương đối) khỏi năng suất tấn/ha
    if u_nk == "%" and re.search(r"\b(?:năng suất|sản lượng|tăng|giảm)\b", nk):
        return "ty_le_thanh_phan"
    if u_nk == "calendar_month":
        return "thoi_vu_thang"
    if u_nk in {"‰", "ppt"} and re.search(r"\b(?:mặn|muối|nước)\b", nk):
        return "dat_ph_do_man"
    if u_nk == "mm" and "lượng mưa" in nk:
        return "do_am_luong_mua"
    for fam, pat in _TRAIT_FAMILY_RULES:
        if pat.search(nk):
            return fam
    if u_nk in _UNIT_FALLBACKS:
        return _UNIT_FALLBACKS[u_nk]
    if nk and _TRAIT_FAMILY_PROTOS:
        q_feat = _sparse_features(nk)
        best_fam = ""
        best_score = 0.0
        for fam_id, proto_feats in _TRAIT_FAMILY_PROTOS:
            for pf in proto_feats:
                sc = _cosine_sparse(q_feat, pf)
                if sc > best_score:
                    best_score = sc
                    best_fam = fam_id
        if best_fam and best_score >= _SEMANTIC_THRESHOLD:
            return best_fam
    return "khac"
