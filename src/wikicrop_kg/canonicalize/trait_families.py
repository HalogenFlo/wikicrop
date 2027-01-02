"""Phân nhóm họ tính trạng nông học (trait_family) từ Ontology JSON + dense E5-small / QUDT fallback (v7)."""

from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.semantic_router import EmbedFn, score_named_prototype_groups

_ONTOLOGY_PATH = Path(__file__).resolve().parents[3] / "data" / "ontology" / "trait_families.json"


@lru_cache(maxsize=1)
def load_trait_family_ontology() -> dict[str, Any]:
    """Load versioned agronomic trait-family definitions & unit fallbacks from JSON."""
    if not _ONTOLOGY_PATH.is_file():
        logging.getLogger(__name__).warning("Trait-family ontology is missing: %s", _ONTOLOGY_PATH)
        raise RuntimeError(f"Trait-family ontology is missing: {_ONTOLOGY_PATH}")
    try:
        payload = json.loads(_ONTOLOGY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        logging.getLogger(__name__).warning(
            "Could not load trait-family ontology %s: %s", _ONTOLOGY_PATH, exc
        )
        raise RuntimeError(f"Could not load trait-family ontology {_ONTOLOGY_PATH}: {exc}") from exc
    if isinstance(payload, dict):
        return payload
    raise RuntimeError(f"Trait-family ontology {_ONTOLOGY_PATH} must contain a JSON object")


_TF_DATA = load_trait_family_ontology()
_SPARSE_THRESHOLD = float(_TF_DATA.get("semantic_fallback_threshold", 0.24))
_DENSE_THRESHOLD = float(_TF_DATA.get("semantic_dense_threshold", 0.80))

_TRAIT_FAMILY_PROTO_MAP: dict[str, list[str]] = {}
for _item in _TF_DATA.get("families") or []:
    if isinstance(_item, dict) and _item.get("family_id") and _item.get("prototypes_vi"):
        fid = str(_item["family_id"])
        protos = [str(p).strip() for p in _item["prototypes_vi"] if str(p).strip()]
        if protos:
            _TRAIT_FAMILY_PROTO_MAP.setdefault(fid, []).extend(protos)

_UNIT_FALLBACKS: dict[str, str] = {
    str(k): str(v) for k, v in (_TF_DATA.get("unit_fallbacks") or {}).items()
}


def assign_trait_family(
    trait_name: str,
    canonical_unit: str = "",
    *,
    embed_fn: EmbedFn | None = None,
) -> str:
    """Ánh xạ tên tính trạng (và đơn vị chuẩn QUDT nếu có) sang 1 họ tính trạng thống nhất.

    v7 Zero-Regex: dùng dense E5-small (qua `embed_fn` hoặc singleton đã đăng ký trong `semantic_router`)
    trên `prototypes_vi` + tương thích đơn vị QUDT. Khi chưa nạp embedder sẽ dùng sparse n-gram fallback.
    """
    nk = norm_vi_key(trait_name)
    u_nk = norm_vi_key(canonical_unit)
    unit_literal = canonical_unit.strip().lower()

    if u_nk == "calendar_month":
        return "thoi_vu_thang"

    if "hóa hồ" in nk or "hoá hồ" in nk or "hoa ho" in nk:
        return (
            "chat_luong_gao_nong_san"
            if "chat_luong_gao_nong_san" in _TRAIT_FAMILY_PROTO_MAP
            else "ham_luong_dinh_duong"
        )

    _duration_guard_units = {"ngày", "tháng", "năm", "ngay", "thang", "nam", "calendar_year"}
    if (
        u_nk in _duration_guard_units
        and "\u00b0" not in canonical_unit
        and ("nhiệt độ" in nk or "nhiet do" in nk)
    ):
        return "thoi_gian_sinh_truong"

    # Enforce QUDT-compatible unit families before semantic scoring.
    temperature_units = {"\u00b0c", "\u00b0f", "k"}
    if unit_literal in temperature_units or u_nk in temperature_units:
        return "nhiet_do"
    if unit_literal in {"cm", "m"} or u_nk in {"cm", "m"}:
        if any(term in nk for term in ("cao do", "do cao", "elevation", "altitude", "vi do")):
            return "phan_bo_thich_nghi"
        return "kich_thuoc_hinh_thai"
    output_units = {
        "tấn", "ngàn tấn", "triệu tấn", "tỷ tấn", "tấn/năm", "triệu tấn/năm", "tấn/tháng",
        "tan", "ngan tan", "trieu tan", "ty tan", "tan/nam", "trieu tan/nam", "tan/thang",
        "kg", "l/năm", "l/nam",
    }
    area_units = {"ha", "m2"}
    time_units = {"ngày", "tháng", "ngay", "thang"}
    energy_units = {"kj/100g", "kcal/100g", "calo/100g"}
    yield_terms = ("năng suất", "sản lượng", "nang suat", "san luong", "yield")
    if unit_literal in energy_units or u_nk in energy_units:
        return "ty_le_thanh_phan"
    if (
        unit_literal in output_units
        or u_nk in output_units
        or unit_literal in area_units
        or u_nk in area_units
    ) and any(term in nk for term in yield_terms):
        return "khac"
    if (unit_literal in time_units or u_nk in time_units) and any(
        term in nk for term in yield_terms
    ):
        return "thoi_gian_sinh_truong"

    scores, used_dense = score_named_prototype_groups(
        nk,
        _TRAIT_FAMILY_PROTO_MAP,
        cache_namespace="trait_families_v2",
        embed_fn=embed_fn,
        top_k=1,
    ) if nk else ({}, False)
    thr = _DENSE_THRESHOLD if used_dense else _SPARSE_THRESHOLD

    # Ràng buộc tương thích đơn vị QUDT (không dùng domain regex):
    # - "%" gắn với năng suất/sản lượng là tỷ lệ biến đổi tương đối, không phải năng suất tấn/ha.
    if u_nk == "%" and scores.get("nang_suat", 0.0) >= thr:
        return "ty_le_thanh_phan"
    if u_nk in {"‰", "ppt"} and scores.get("dat_ph_do_man", 0.0) >= thr:
        return "dat_ph_do_man"
    if u_nk == "mm" and scores.get("do_am_luong_mua", 0.0) >= thr:
        return "do_am_luong_mua"

    if scores:
        best_fam, best_score = max(scores.items(), key=lambda x: x[1])
        if best_fam and best_score >= thr:
            if unit_literal in {"%", "rh", "%rh"} and best_fam == "nhiet_do":
                return "do_am_luong_mua"
            if u_nk in _duration_guard_units and "\u00b0" not in canonical_unit and best_fam == "nhiet_do":
                return "thoi_gian_sinh_truong"
            # Nếu đơn vị QUDT là % nhưng tên chỉ khớp năng suất -> vẫn ưu tiên ty_le_thanh_phan
            if u_nk == "%" and best_fam == "nang_suat":
                return "ty_le_thanh_phan"
            if best_fam == "nang_suat" and (
                unit_literal in output_units
                or u_nk in output_units
                or unit_literal in area_units
                or u_nk in area_units
            ):
                return "khac"
            return best_fam

    if u_nk in _UNIT_FALLBACKS:
        return _UNIT_FALLBACKS[u_nk]
    return "khac"
