"""Shared canonical v6.0/v7.15 test doubles for WikiCrop-KG isolated unit tests."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable
from typing import Any

_VALID_FACT_TYPES = frozenset({"QuanSatTinhTrang", "HuongDanDacTri", "BuocCanhTac"})
_DEFAULT_INVERSE_LABELS: tuple[str, ...] = (
    "DieuKienMoiTruong",
    "CongDungSanPham",
    "TrieuChung",
    "TaiNguyenGen",
    "BoPhanCay",
    "GiaiDoanSinhTruong",
)


def _norm_vi(text: str) -> str:
    """Normalize Vietnamese text to lowercase NFC with collapsed whitespace."""
    nfc = unicodedata.normalize("NFC", str(text or ""))
    return re.sub(r"\s+", " ", nfc).strip().lower()


def _fold_vi(text: str) -> str:
    """Fold Vietnamese diacritics and đ/Đ to ASCII lowercase for fallback matching."""
    s = unicodedata.normalize("NFC", str(text or "")).replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", _norm_vi(text), re.UNICODE)


def _surface_matches_query(surface: str, q_norm: str, q_fold: str) -> bool:
    """Return True if surface appears as a word/phrase boundary match in query."""
    sn = _norm_vi(surface)
    if not sn:
        return False
    if re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", q_norm):
        return True
    sf = _fold_vi(surface)
    if sf and (len(sf.split()) >= 2 or any(ch.isdigit() for ch in sf)):
        return bool(re.search(rf"(?<!\w){re.escape(sf)}(?!\w)", q_fold))
    return False


def _default_embed_query(text: str) -> list[float]:
    """Deterministic 8-dim unit-like query embedding for isolated fake tests."""
    digest = hashlib.sha256(_norm_vi(text).encode("utf-8")).digest()
    vec = [round((digest[i] / 255.0) * 2.0 - 1.0, 6) for i in range(8)]
    if not any(vec):
        vec[0] = 1.0
    return vec


def make_canonical_entity(
    *,
    entity_key: str,
    ten: str,
    label: str = "CayTrong",
    sub_label: str | None = None,
    key: str | None = None,
    cach_goi: list[str] | None = None,
    aliases: list[str] | None = None,
    coverage_status: str = "full",
    has_dedicated_page: bool = True,
    dedicated_page_id: int | None = None,
    fact_count: int = 1,
    degree: int = 1,
    source_quarantined: bool = False,
    mo_ta: str = "",
) -> dict[str, Any]:
    """Construct an entity dict adhering to the canonical v6.0/v7.15 contract."""
    ek = str(entity_key or key or "").strip()
    resolved_key = str(key or ek).strip()
    resolved_label = str(label or sub_label or "CayTrong").strip()
    resolved_sub_label = str(sub_label or resolved_label).strip()
    raw_aliases = list(dict.fromkeys(str(a).strip() for a in [*(cach_goi or []), *(aliases or [])] if str(a or "").strip()))
    return {
        "entity_key": ek,
        "key": resolved_key,
        "label": resolved_label,
        "sub_label": resolved_sub_label,
        "labels": [resolved_label],
        "ten": str(ten or ek),
        "cach_goi": list(raw_aliases),
        "aliases": list(raw_aliases),
        "coverage_status": str(coverage_status or "full"),
        "has_dedicated_page": bool(has_dedicated_page),
        "dedicated_page_id": dedicated_page_id,
        "fact_count": int(fact_count),
        "degree": int(degree),
        "source_quarantined": bool(source_quarantined),
        "mo_ta": str(mo_ta or ""),
    }


def _normalize_entity(raw: dict[str, Any]) -> dict[str, Any]:
    """Ensure any user-supplied entity dict carries all canonical v7.15 fields."""
    ek = str(raw.get("entity_key") or raw.get("key") or raw.get("crop_key") or raw.get("variety_key") or "").strip()
    lbl = str(raw.get("label") or raw.get("sub_label") or "CayTrong").strip()
    sub_lbl = str(raw.get("sub_label") or lbl).strip()
    aliases = list(
        dict.fromkeys(
            str(a).strip()
            for a in [*(raw.get("cach_goi") or ()), *(raw.get("aliases") or ())]
            if str(a or "").strip()
        )
    )
    has_ded = bool(raw.get("has_dedicated_page", raw.get("dedicated_page_id") is not None))
    fact_cnt = int(raw.get("fact_count") or 0)
    deg = int(raw.get("degree") or 0)
    cov = str(raw.get("coverage_status") or "").strip()
    if cov not in {"full", "mention_only", "stub_empty"}:
        if has_ded or fact_cnt > 0:
            cov = "full"
        elif deg > 0:
            cov = "mention_only"
        else:
            cov = "stub_empty"
    out = dict(raw)
    out.update({
        "entity_key": ek,
        "key": str(raw.get("key") or ek).strip(),
        "label": lbl,
        "sub_label": sub_lbl,
        "labels": list(raw.get("labels") or [lbl]),
        "ten": str(raw.get("ten") or raw.get("ten_chinh") or ek),
        "cach_goi": list(aliases),
        "aliases": list(aliases),
        "coverage_status": cov,
        "has_dedicated_page": has_ded,
        "dedicated_page_id": raw.get("dedicated_page_id"),
        "fact_count": fact_cnt,
        "degree": deg,
        "source_quarantined": bool(raw.get("source_quarantined", False)),
        "mo_ta": str(raw.get("mo_ta") or ""),
    })
    return out


def make_canonical_fact(
    *,
    fact_id: str,
    fact_type: str = "QuanSatTinhTrang",
    subject_key: str,
    subject_name: str,
    trait_name: str = "",
    raw_value: str = "",
    unit_raw: str = "",
    materials: list[str] | None = None,
    target_pests: list[str] | None = None,
    dosage_text: str = "",
    timing_text: str = "",
    regulatory_status: str = "standard",
    banned_materials: list[str] | None = None,
    legal_tier: str = "",
    phase_out_deadlines: list[Any] | None = None,
    summary: str = "",
    evidence: list[dict[str, Any]] | None = None,
    source_quarantined: bool = False,
    exclude_from_retrieval: bool = False,
    unit_anomaly: bool = False,
) -> dict[str, Any]:
    """Construct a fact dict adhering to the canonical v6.0/v7.15 contract."""
    ftype = fact_type if fact_type in _VALID_FACT_TYPES else "QuanSatTinhTrang"
    return {
        "fact_id": str(fact_id),
        "fact_type": ftype,
        "subject_key": str(subject_key),
        "subject_name": str(subject_name),
        "trait_name": str(trait_name),
        "raw_value": str(raw_value),
        "unit_raw": str(unit_raw),
        "materials": [str(x) for x in (materials or ()) if str(x or "").strip()],
        "target_pests": [str(x) for x in (target_pests or ()) if str(x or "").strip()],
        "dosage_text": str(dosage_text),
        "timing_text": str(timing_text),
        "regulatory_status": str(regulatory_status or "standard"),
        "banned_materials": [str(x) for x in (banned_materials or ()) if str(x or "").strip()],
        "legal_tier": str(legal_tier or ""),
        "phase_out_deadlines": list(phase_out_deadlines or ()),
        "summary": str(summary),
        "evidence": [dict(ev) for ev in (evidence or ()) if isinstance(ev, dict)],
        "source_quarantined": bool(source_quarantined),
        "exclude_from_retrieval": bool(exclude_from_retrieval),
        "unit_anomaly": bool(unit_anomaly),
    }


def _normalize_fact(raw: dict[str, Any]) -> dict[str, Any]:
    """Ensure any user-supplied fact dict carries all canonical v7.15 fields."""
    ftype = str(raw.get("fact_type") or "QuanSatTinhTrang")
    if ftype not in _VALID_FACT_TYPES:
        ftype = "QuanSatTinhTrang"
    out = dict(raw)
    out.update({
        "fact_id": str(raw.get("fact_id") or ""),
        "fact_type": ftype,
        "subject_key": str(raw.get("subject_key") or ""),
        "subject_name": str(raw.get("subject_name") or ""),
        "trait_name": str(raw.get("trait_name") or ""),
        "raw_value": str(raw.get("raw_value") or ""),
        "unit_raw": str(raw.get("unit_raw") or ""),
        "materials": [str(x) for x in (raw.get("materials") or ()) if str(x or "").strip()],
        "target_pests": [str(x) for x in (raw.get("target_pests") or ()) if str(x or "").strip()],
        "dosage_text": str(raw.get("dosage_text") or ""),
        "timing_text": str(raw.get("timing_text") or ""),
        "regulatory_status": str(raw.get("regulatory_status") or "standard"),
        "banned_materials": [str(x) for x in (raw.get("banned_materials") or ()) if str(x or "").strip()],
        "legal_tier": str(raw.get("legal_tier") or ""),
        "phase_out_deadlines": list(raw.get("phase_out_deadlines") or ()),
        "summary": str(raw.get("summary") or ""),
        "evidence": [dict(ev) for ev in (raw.get("evidence") or ()) if isinstance(ev, dict)],
        "source_quarantined": bool(raw.get("source_quarantined", False)),
        "exclude_from_retrieval": bool(raw.get("exclude_from_retrieval", False)),
        "unit_anomaly": bool(raw.get("unit_anomaly", False)),
    })
    return out


def _default_entities() -> list[dict[str, Any]]:
    return [
        make_canonical_entity(
            entity_key="crop:lua",
            ten="Lúa",
            label="CayTrong",
            cach_goi=["cây lúa", "Oryza sativa"],
            coverage_status="full",
            has_dedicated_page=True,
            dedicated_page_id=101,
            fact_count=2,
            degree=6,
            mo_ta="Cây lương thực chủ lực trồng phổ biến tại Việt Nam.",
        ),
        make_canonical_entity(
            entity_key="var:om18",
            ten="OM 18",
            label="GiongCay",
            cach_goi=["OM18", "giống lúa OM 18"],
            coverage_status="full",
            has_dedicated_page=True,
            dedicated_page_id=102,
            fact_count=2,
            degree=4,
            mo_ta="Giống lúa thơm ngắn ngày chịu mặn khá.",
        ),
        make_canonical_entity(
            entity_key="pest:ray_nau",
            ten="Rầy nâu",
            label="SauBenh",
            cach_goi=["Nilaparvata lugens", "rầy nâu hại lúa"],
            coverage_status="full",
            has_dedicated_page=True,
            dedicated_page_id=103,
            fact_count=1,
            degree=4,
            mo_ta="Môi giới truyền bệnh vàng lùn và lùn xoắn lá trên lúa.",
        ),
        make_canonical_entity(
            entity_key="pest:benh_vang_lun",
            ten="Bệnh vàng lùn",
            label="SauBenh",
            cach_goi=["vàng lùn", "bệnh vàng lùn lúa"],
            coverage_status="mention_only",
            has_dedicated_page=False,
            dedicated_page_id=None,
            fact_count=0,
            degree=3,
            mo_ta="Bệnh virus do rầy nâu truyền.",
        ),
        make_canonical_entity(
            entity_key="env:chiu_man",
            ten="Chịu mặn",
            label="DieuKienMoiTruong",
            cach_goi=["đất mặn", "vùng nhiễm mặn"],
            coverage_status="mention_only",
            has_dedicated_page=False,
            dedicated_page_id=None,
            fact_count=0,
            degree=6,
            mo_ta="Điều kiện canh tác vùng xâm nhập mặn.",
        ),
        make_canonical_entity(
            entity_key="mat:imidacloprid",
            ten="Imidacloprid",
            label="HoatChatDuongChat",
            cach_goi=["hoạt chất Imidacloprid"],
            coverage_status="mention_only",
            has_dedicated_page=False,
            dedicated_page_id=None,
            fact_count=1,
            degree=3,
            mo_ta="Hoạt chất trừ rầy.",
        ),
    ]


def _default_facts() -> list[dict[str, Any]]:
    return [
        make_canonical_fact(
            fact_id="obs:var_om18_tgst",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Thời gian sinh trưởng",
            raw_value="95-100",
            unit_raw="ngày",
            summary="Giống lúa OM 18 có thời gian sinh trưởng 95-100 ngày.",
            evidence=[
                {
                    "unit_id": "u:102:1",
                    "page_title": "OM 18",
                    "quote": "Giống lúa OM 18 có thời gian sinh trưởng 95-100 ngày, chịu mặn khá.",
                }
            ],
        ),
        make_canonical_fact(
            fact_id="obs:var_om18_yield",
            fact_type="QuanSatTinhTrang",
            subject_key="var:om18",
            subject_name="OM 18",
            trait_name="Năng suất",
            raw_value="6.5-8.0",
            unit_raw="tấn/ha",
            summary="Năng suất giống OM 18 đạt 6.5-8.0 tấn/ha.",
            evidence=[
                {
                    "unit_id": "u:102:1",
                    "page_title": "OM 18",
                    "quote": "Năng suất trung bình 6.5-8.0 tấn/ha.",
                }
            ],
        ),
        make_canonical_fact(
            fact_id="pest:lua_ray_nau",
            fact_type="HuongDanDacTri",
            subject_key="crop:lua",
            subject_name="Lúa",
            materials=["Imidacloprid"],
            target_pests=["Rầy nâu"],
            dosage_text="0.2-0.3 lít/ha",
            timing_text="Khi rầy tuổi 1-2",
            regulatory_status="standard",
            summary="Phòng trừ rầy nâu trên lúa bằng Imidacloprid khi rầy tuổi 1-2.",
            evidence=[
                {
                    "unit_id": "u:103:1",
                    "page_title": "Rầy nâu",
                    "quote": "Phun Imidacloprid liều 0.2-0.3 lít/ha khi rầy nâu ở tuổi 1-2.",
                }
            ],
        ),
        make_canonical_fact(
            fact_id="step:lua_bon_phan",
            fact_type="BuocCanhTac",
            subject_key="crop:lua",
            subject_name="Lúa",
            summary="Bón lót kết hợp làm đất kỹ trước khi gieo sạ lúa.",
            evidence=[
                {
                    "unit_id": "u:101:1",
                    "page_title": "Lúa",
                    "quote": "Làm đất kỹ và bón lót đầy đủ trước khi gieo sạ.",
                }
            ],
        ),
    ]


def _default_passages() -> dict[str, dict[str, Any]]:
    return {
        "u:101:1": {
            "unit_id": "u:101:1",
            "page_id": 101,
            "page_title": "Lúa",
            "section_path": "Kỹ thuật canh tác",
            "unit_index": 1,
            "clean_text": "Làm đất kỹ và bón lót đầy đủ trước khi gieo sạ.",
            "prev_unit": None,
            "next_unit": None,
            "wiki_page_url": "https://wikicrop.lab.io.vn/wikicrop/index.php/Lúa",
            "wiki_url": "https://wikicrop.lab.io.vn/wikicrop/index.php/Lúa#K.E1.BB.B9_thu.E1.BA.ADt_canh_t.C3.A1c",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
        "u:102:1": {
            "unit_id": "u:102:1",
            "page_id": 102,
            "page_title": "OM 18",
            "section_path": "Đặc tính nông học",
            "unit_index": 1,
            "clean_text": "Giống lúa OM 18 có thời gian sinh trưởng 95-100 ngày, năng suất trung bình 6.5-8.0 tấn/ha, chịu mặn khá.",
            "prev_unit": None,
            "next_unit": None,
            "wiki_page_url": "https://wikicrop.lab.io.vn/wikicrop/index.php/OM_18",
            "wiki_url": "https://wikicrop.lab.io.vn/wikicrop/index.php/OM_18#.C4.90.E1.BA.B7c_t.C3.ADnh_n.C3.B4ng_h.E1.BB.8Dc",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
        "u:103:1": {
            "unit_id": "u:103:1",
            "page_id": 103,
            "page_title": "Rầy nâu",
            "section_path": "Phòng trừ",
            "unit_index": 1,
            "clean_text": "Phun Imidacloprid liều 0.2-0.3 lít/ha khi rầy nâu ở tuổi 1-2.",
            "prev_unit": None,
            "next_unit": None,
            "wiki_page_url": "https://wikicrop.lab.io.vn/wikicrop/index.php/Rầy_nâu",
            "wiki_url": "https://wikicrop.lab.io.vn/wikicrop/index.php/Rầy_nâu#Ph.C3.B2ng_tr.E1.BB.AB",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
    }


def _default_communities() -> list[dict[str, Any]]:
    return [
        {
            "community_key": "comm:lua_tong_hop",
            "tieu_de": "Nhóm giống lúa và phòng trừ rầy nâu",
            "tom_tat": "Tổng hợp đặc tính giống lúa OM 18 và biện pháp quản lý rầy nâu trên lúa.",
            "target_entities": ["Lúa", "OM 18", "Rầy nâu"],
            "level": 0,
        }
    ]


class CanonicalFakeExplorer:
    """In-memory canonical test double matching Neo4jExplorer v6.0/v7.15 contracts."""

    def __init__(
        self,
        *,
        entities: list[dict[str, Any]] | None = None,
        facts: list[dict[str, Any]] | None = None,
        passages: dict[str, dict[str, Any]] | None = None,
        taxonomy_by_key: dict[str, dict[str, Any]] | None = None,
        pest_transmission: dict[str, Any] | None = None,
        varieties_overview_by_crop: dict[str, dict[str, Any]] | None = None,
        relationships: list[dict[str, Any]] | None = None,
        wiki_catalog: dict[str, Any] | None = None,
        health_stats: dict[str, Any] | None = None,
        database: str = "neo4j",
        local_index: Any = None,
    ) -> None:
        self.database = database
        self.local_index = local_index
        self.entities: list[dict[str, Any]] = [
            _normalize_entity(e) for e in (entities if entities is not None else _default_entities())
        ]
        self.facts: list[dict[str, Any]] = [
            _normalize_fact(f) for f in (facts if facts is not None else _default_facts())
        ]
        self.passages: dict[str, dict[str, Any]] = dict(
            passages if passages is not None else _default_passages()
        )
        self.relationships: list[dict[str, Any]] = list(
            relationships
            if relationships is not None
            else [
                {
                    "src_key": "crop:lua",
                    "src_name": "Lúa",
                    "src_labels": ["ThucTheCayTrong", "CayTrong"],
                    "rel_type": "BAO_GOM",
                    "dst_key": "var:om18",
                    "dst_name": "OM 18",
                    "dst_labels": ["ThucTheCayTrong", "GiongCay"],
                },
                {
                    "src_key": "pest:benh_vang_lun",
                    "src_name": "Bệnh vàng lùn",
                    "src_labels": ["SauBenh"],
                    "rel_type": "TRUYEN_BOI",
                    "dst_key": "pest:ray_nau",
                    "dst_name": "Rầy nâu",
                    "dst_labels": ["SauBenh"],
                },
            ]
        )
        self.taxonomy_by_key: dict[str, dict[str, Any]] = dict(
            taxonomy_by_key
            if taxonomy_by_key is not None
            else {
                "crop:lua": {
                    "entity_key": "crop:lua",
                    "subject_name": "Lúa",
                    "crop_name": "Lúa",
                    "taxa": [
                        {"taxon_key": "taxon:oryza_sativa", "ten": "Oryza sativa", "rank": "loài", "hop": 0},
                        {"taxon_key": "taxon:poaceae", "ten": "Poaceae", "rank": "họ", "hop": 1},
                    ],
                    "crop_groups": ["Cây lương thực"],
                },
                "var:om18": {
                    "entity_key": "var:om18",
                    "subject_name": "OM 18",
                    "crop_name": "Lúa",
                    "taxa": [
                        {"taxon_key": "taxon:oryza_sativa", "ten": "Oryza sativa", "rank": "loài", "hop": 1},
                        {"taxon_key": "taxon:poaceae", "ten": "Poaceae", "rank": "họ", "hop": 2},
                    ],
                    "crop_groups": ["Cây lương thực"],
                },
            }
        )
        self.pest_transmission: dict[str, Any] = dict(
            pest_transmission
            if pest_transmission is not None
            else {
                "vectors_of": {"pest:benh_vang_lun": ["Rầy nâu"]},
                "transmitted_by": {"pest:ray_nau": ["Bệnh vàng lùn"]},
                "causes_of": {"pest:benh_vang_lun": ["Virus vàng lùn (RGSV)"]},
                "vector_keys_of": {"pest:benh_vang_lun": ["pest:ray_nau"]},
            }
        )
        self.varieties_overview_by_crop: dict[str, dict[str, Any]] = dict(
            varieties_overview_by_crop
            if varieties_overview_by_crop is not None
            else {
                "crop:lua": {
                    "crop_key": "crop:lua",
                    "crop_name": "Lúa",
                    "total_varieties": 1,
                    "varieties_with_data": 1,
                    "subgroups": [{"name": "Lúa thơm", "count": 1, "varieties": ["OM 18"]}],
                    "direct_unassigned_varieties": [],
                    "varieties": [
                        {
                            "variety_key": "var:om18",
                            "variety_name": "OM 18",
                            "fact_count": 2,
                            "duration": "95-100 ngày",
                            "yield_val": "6.5-8.0 tấn/ha",
                            "height": "",
                            "resistance": "Chịu mặn khá",
                            "quality": "",
                            "other_traits": [],
                            "evidence": [
                                {
                                    "unit_id": "u:102:1",
                                    "page_title": "OM 18",
                                    "quote": "Giống lúa OM 18 có thời gian sinh trưởng 95-100 ngày, chịu mặn khá.",
                                }
                            ],
                        }
                    ],
                    "all_sample_names": ["OM 18"],
                }
            }
        )
        self._wiki_catalog = wiki_catalog
        self._health_stats = health_stats

    def _safe_entities(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self.entities if not e.get("source_quarantined")]

    def _entity_by_key(self) -> dict[str, dict[str, Any]]:
        return {e["entity_key"]: e for e in self._safe_entities() if e.get("entity_key")}

    def get_wiki_page_catalog(self) -> dict[str, Any]:
        """Return page_title_by_id, page_by_norm_title, and dedicated_by_key mappings."""
        if self._wiki_catalog is not None:
            return dict(self._wiki_catalog)
        page_title_by_id: dict[int, str] = {}
        page_by_norm_title: dict[str, tuple[int | None, str]] = {}
        dedicated_by_key: dict[str, tuple[int, str]] = {}
        for p in self.passages.values():
            if p.get("source_quarantined") or p.get("exclude_from_retrieval"):
                continue
            pid = p.get("page_id")
            title = str(p.get("page_title") or "").strip()
            if isinstance(pid, int) and pid > 0 and title:
                page_title_by_id[pid] = title
                page_by_norm_title.setdefault(_norm_vi(title), (pid, title))
        for ent in self._safe_entities():
            pid = ent.get("dedicated_page_id")
            if ent.get("has_dedicated_page") and isinstance(pid, int) and pid > 0:
                title = page_title_by_id.get(pid) or str(ent.get("ten") or "")
                if title:
                    page_title_by_id.setdefault(pid, title)
                    page_by_norm_title.setdefault(_norm_vi(title), (pid, title))
                    dedicated_by_key[ent["entity_key"]] = (pid, title)
        return {
            "page_title_by_id": page_title_by_id,
            "page_by_norm_title": page_by_norm_title,
            "dedicated_by_key": dedicated_by_key,
        }

    def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
        """Match non-quarantined entities mentioned in query, with 2+ word fuzzy recovery."""
        q_norm = _norm_vi(query)
        q_fold = _fold_vi(query)
        if not q_norm:
            return []
        cap = max(1, int(limit))
        hits: list[tuple[int, tuple[int, int], bool, dict[str, Any]]] = []
        for ent in self._safe_entities():
            surfaces = [ent["ten"], *ent["cach_goi"], *ent["aliases"]]
            best_len = 0
            best_span: tuple[int, int] | None = None
            for sf in surfaces:
                sn = _norm_vi(sf)
                if not sn:
                    continue
                m = re.search(rf"(?<!\w){re.escape(sn)}(?!\w)", q_norm)
                if m:
                    if len(sn) > best_len:
                        best_len = len(sn)
                        best_span = (m.start(), m.end())
                    continue
                sf_fold = _fold_vi(sf)
                if sf_fold and (len(sf_fold.split()) >= 2 or any(ch.isdigit() for ch in sf_fold)):
                    mf = re.search(rf"(?<!\w){re.escape(sf_fold)}(?!\w)", q_fold)
                    if mf and len(sf_fold) > best_len:
                        best_len = len(sf_fold)
                        best_span = (mf.start(), mf.end())
            if best_len > 0 and best_span is not None:
                is_1w_stub = (
                    len(q_norm[best_span[0]:best_span[1]].split()) == 1
                    and str(ent.get("label") or "") in {"CayTrong", "PhanNhomGiong", "SanPhamVatTu"}
                    and (
                        str(ent.get("coverage_status") or "") in {"mention_only", "stub_empty"}
                        or (int(ent.get("fact_count") or 0) == 0 and not bool(ent.get("has_dedicated_page")))
                    )
                )
                item = {**ent, "score": float(10.0 + best_len), "exact_match": True}
                hits.append((best_len, best_span, is_1w_stub, item))
        hits.sort(key=lambda pair: (-pair[0], pair[3]["entity_key"]))
        kept_pairs = list(hits)
        cov_spans = [sp for _, sp, is_1w, _ in kept_pairs if not is_1w]
        kept_keys = {item["entity_key"] for _, _, _, item in kept_pairs}
        try:
            from rapidfuzz import fuzz as _rf_fuzz
        except ImportError:
            _rf_fuzz = None
        if _rf_fuzz is not None:
            q_tok_matches = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", q_norm, re.UNICODE)]
            q_tok_folds = [(_fold_vi(t), st, en) for t, st, en in q_tok_matches]
            superseded: set[str] = set()
            fz_added: list[dict[str, Any]] = []
            for ent in self._safe_entities():
                ek = ent["entity_key"]
                if ek in kept_keys or str(ent.get("label") or "") not in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh"}:
                    continue
                is_rich = bool(ent.get("has_dedicated_page")) or int(ent.get("fact_count") or 0) > 0
                best_ratio = 0.0
                best_sp: tuple[int, int] | None = None
                for sf in [ent["ten"], *ent["cach_goi"], *ent["aliases"]]:
                    sf_fold = re.sub(r"^(?:cay|giong)\s+", "", _fold_vi(sf)).strip()
                    sf_words = sf_fold.split()
                    if len(sf_words) < 2 or len(sf_words) > 5 or any(ch.isdigit() for ch in sf_fold):
                        continue
                    w_len = len(sf_words)
                    for i in range(len(q_tok_folds) - w_len + 1):
                        win_st, win_en = q_tok_folds[i][1], q_tok_folds[i + w_len - 1][2]
                        if any(not (win_en <= a_st or win_st >= a_en) for a_st, a_en in cov_spans):
                            continue
                        win_str = " ".join(q_tok_folds[j][0] for j in range(i, i + w_len))
                        ratio = float(_rf_fuzz.ratio(win_str, sf_fold))
                        if ratio >= 88.0 and ratio > best_ratio and all(
                            _rf_fuzz.ratio(q_tok_folds[i + off][0], sf_words[off]) >= 75.0 for off in range(w_len)
                        ):
                            best_ratio = ratio
                            best_sp = (win_st, win_en)
                if best_sp is not None:
                    fz_added.append({**ent, "score": round(best_ratio / 10.0, 4), "exact_match": False})
                    kept_keys.add(ek)
                    if is_rich:
                        for _, a_sp, is_1w, a_item in kept_pairs:
                            if is_1w and not (best_sp[1] <= a_sp[0] or best_sp[0] >= a_sp[1]):
                                superseded.add(a_item["entity_key"])
            out_items = [item for _, _, _, item in kept_pairs if item["entity_key"] not in superseded]
            out_items.extend(fz_added)
            return out_items[:cap]
        return [item for _, _, _, item in kept_pairs[:cap]]

    def find_inverse_concept_entities(
        self,
        query: str,
        *,
        labels: tuple[str, ...] = _DEFAULT_INVERSE_LABELS,
        allow_single_env: bool = True,
        limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Find concept entities matching inverse-attribute query surfaces."""
        q_norm = _norm_vi(query)
        q_fold = _fold_vi(query)
        if not q_norm or not labels:
            return []
        allowed = set(labels)
        cap = max(1, int(limit))
        hits: list[tuple[int, int, dict[str, Any]]] = []
        for ent in self._safe_entities():
            lbl = str(ent.get("sub_label") or ent.get("label") or "")
            if lbl not in allowed:
                continue
            deg = int(ent.get("degree") or 0)
            matched_len = 0
            for sf in [ent["ten"], *ent["cach_goi"], *ent["aliases"]]:
                sn = _norm_vi(sf)
                n_words = len(sn.split())
                if n_words < 2 and not (
                    allow_single_env and lbl == "DieuKienMoiTruong" and n_words == 1 and len(sn) >= 3 and deg >= 5
                ):
                    continue
                if _surface_matches_query(sf, q_norm, q_fold):
                    matched_len = max(matched_len, len(sn))
            if matched_len > 0:
                item = {**ent, "match_score": 1.0, "exact_match": True}
                hits.append((matched_len, deg, item))
        hits.sort(key=lambda tup: (-tup[0], -tup[1], tup[2]["entity_key"]))
        return [tup[2] for tup in hits[:cap]]

    def get_pest_transmission_info(self, pest_keys: list[str]) -> dict[str, Any]:
        """Return vector and transmission mappings filtered by requested pest keys."""
        keys = {str(k).strip() for k in (pest_keys or ()) if str(k or "").strip()}
        out: dict[str, Any] = {"vectors_of": {}, "transmitted_by": {}, "causes_of": {}, "vector_keys_of": {}}
        if not keys:
            return out
        for field in ("vectors_of", "transmitted_by", "causes_of", "vector_keys_of"):
            src_map = self.pest_transmission.get(field) or {}
            if isinstance(src_map, dict):
                out[field] = {k: list(v) for k, v in src_map.items() if k in keys}
        return out

    def get_taxonomy_for_entities(self, entity_keys: list[str]) -> list[dict[str, Any]]:
        """Return biological taxonomy chains and crop groups for requested entity keys."""
        keys = [str(k).strip() for k in (entity_keys or ()) if str(k or "").strip()]
        if not keys:
            return []
        return [dict(self.taxonomy_by_key[k]) for k in keys if k in self.taxonomy_by_key]

    def get_crop_varieties_overview(self, crop_key: str, *, limit: int | None = None) -> dict[str, Any] | None:
        """Return variety overview summary for a crop key, or None if unavailable."""
        ck = str(crop_key or "").strip()
        if not ck or ck not in self.varieties_overview_by_crop:
            return None
        overview = dict(self.varieties_overview_by_crop[ck])
        if limit is not None and int(limit) > 0:
            overview["varieties"] = list(overview.get("varieties") or [])[: int(limit)]
        return overview

    def get_facts_for_entities(
        self,
        entity_keys: list[str],
        *,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Return safe, non-quarantined canonical facts for the given subject keys."""
        keys = [str(k).strip() for k in (entity_keys or ()) if str(k or "").strip()]
        if not keys:
            return []
        key_set = set(keys)
        cap = max(1, min(int(limit), 120))
        safe = [
            dict(f)
            for f in self.facts
            if f.get("subject_key") in key_set
            and not f.get("source_quarantined")
            and not f.get("exclude_from_retrieval")
            and not f.get("unit_anomaly")
        ]
        return safe[:cap]

    def search_entities(self, query: str, *, limit: int = 12) -> list[dict[str, Any]]:
        """Search non-quarantined entities by exact/substring/token overlap."""
        q_norm = _norm_vi(query)
        q_fold = _fold_vi(query)
        if not q_norm:
            return []
        q_toks = set(_tokens(q_norm))
        cap = max(1, min(int(limit), 30))
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for ent in self._safe_entities():
            surfaces = [ent["ten"], *ent["cach_goi"], *ent["aliases"], ent["entity_key"]]
            best = 0.0
            for sf in surfaces:
                sn = _norm_vi(sf)
                s_fold = _fold_vi(sf)
                if not sn:
                    continue
                if sn == q_norm or s_fold == q_fold:
                    best = max(best, 100.0)
                elif q_norm in sn or q_fold in s_fold:
                    best = max(best, 50.0)
                s_toks = set(_tokens(sn))
                if q_toks and s_toks:
                    ov = len(q_toks & s_toks)
                    if ov:
                        best = max(best, (2.0 * ov / (len(q_toks) + len(s_toks))) * 20.0)
            if best > 0.0:
                scored.append((best, ent["entity_key"], {**ent, "score": round(best, 4)}))
        scored.sort(key=lambda tup: (-tup[0], tup[1]))
        return [tup[2] for tup in scored[:cap]]

    def get_entity_detail(self, entity_key: str) -> dict[str, Any] | None:
        """Return full entity dossier including taxonomy, relationships, facts, and excerpts."""
        ek = str(entity_key or "").strip()
        if not ek:
            return None
        ent = self._entity_by_key().get(ek)
        if ent is None:
            return None
        tax_entry = self.taxonomy_by_key.get(ek)
        taxonomy = list(tax_entry.get("taxa") or []) if isinstance(tax_entry, dict) else []
        rels = [
            dict(r)
            for r in self.relationships
            if not r.get("source_quarantined") and (r.get("src_key") == ek or r.get("dst_key") == ek)
        ]
        facts = self.get_facts_for_entities([ek], limit=100)
        excerpts: list[dict[str, Any]] = []
        seen_uids: set[str] = set()
        for f in facts:
            for ev in f.get("evidence") or []:
                uid = str(ev.get("unit_id") or "").strip()
                if not uid or uid in seen_uids:
                    continue
                passage = self.get_document_passage(uid)
                if passage is not None:
                    seen_uids.add(uid)
                    excerpts.append({
                        "unit_id": uid,
                        "page_id": passage.get("page_id"),
                        "page_title": passage.get("page_title") or ev.get("page_title") or "",
                        "section_path": passage.get("section_path") or "",
                        "quotes": [str(ev.get("quote") or "").strip()] if ev.get("quote") else [],
                        "full_text": passage.get("clean_text") or "",
                        "wiki_page_url": passage.get("wiki_page_url") or "",
                        "wiki_url": passage.get("wiki_url") or "",
                    })
        cat = self.get_wiki_page_catalog()
        ded = (cat.get("dedicated_by_key") or {}).get(ek)
        wiki_url = f"https://wikicrop.lab.io.vn/wikicrop/index.php/{ded[1].replace(' ', '_')}" if ded else ""
        return {
            "entity": {**ent, "wiki_url": wiki_url},
            "taxonomy": taxonomy,
            "relationships": rels,
            "facts": facts,
            "source_excerpts": excerpts,
        }

    def get_document_passage(self, unit_id: str) -> dict[str, Any] | None:
        """Return passage dict for unit_id if present and safe."""
        uid = str(unit_id or "").strip()
        if not uid:
            return None
        row = self.passages.get(uid)
        if not isinstance(row, dict):
            return None
        if row.get("source_quarantined") or row.get("exclude_from_retrieval"):
            return None
        return dict(row)

    def resolve_entity_describing_pages(
        self,
        entity_keys: list[str],
    ) -> dict[str, tuple[int | None, str]]:
        """Return describing wiki page `(page_id, page_title)` mapping for entities."""
        out: dict[str, tuple[int | None, str]] = {}
        ent_map = self._entity_by_key()
        for ek in entity_keys or ():
            ent = ent_map.get(str(ek))
            if not ent:
                continue
            pid = ent.get("dedicated_page_id")
            if isinstance(pid, int) and pid > 0:
                out[str(ek)] = (pid, str(ent.get("ten") or ""))
        return out

    def enrich_source_excerpts(
        self,
        citations: list[dict[str, Any]],
        facts: list[dict[str, Any]],
        text_units: list[dict[str, Any]],
        *,
        max_excerpts: int = 12,
    ) -> list[dict[str, Any]]:
        """Assemble normalized source excerpts from passages, units, and fact evidence."""
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for src in (*(text_units or ()), *(citations or ())):
            if not isinstance(src, dict):
                continue
            uid = str(src.get("unit_id") or src.get("source_id") or "").strip()
            if not uid or uid in seen:
                continue
            passage = self.get_document_passage(uid) or {}
            row = {**src, **passage} if passage else dict(src)
            if row.get("source_quarantined") or row.get("exclude_from_retrieval"):
                continue
            seen.add(uid)
            out.append(row)
            if len(out) >= max_excerpts:
                return out
        for f in facts or ():
            if not isinstance(f, dict) or f.get("source_quarantined"):
                continue
            for ev in f.get("evidence") or ():
                if not isinstance(ev, dict):
                    continue
                uid = str(ev.get("unit_id") or ev.get("source_id") or "").strip()
                if not uid or uid in seen:
                    continue
                passage = self.get_document_passage(uid) or {}
                row = {**ev, **passage} if passage else dict(ev)
                if row.get("source_quarantined") or row.get("exclude_from_retrieval"):
                    continue
                seen.add(uid)
                out.append(row)
                if len(out) >= max_excerpts:
                    return out
        return out

    def get_crop_group_members(self, group_keys: list[str] | str) -> list[dict[str, Any]]:
        """Return crop members linked via BAO_GOM from requested NhomCay keys."""
        keys = [group_keys] if isinstance(group_keys, str) else list(group_keys or ())
        key_set = {str(k).strip() for k in keys if str(k or "").strip()}
        if not key_set:
            return []
        ent_map = self._entity_by_key()
        out: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for r in self.relationships:
            if r.get("source_quarantined") or str(r.get("rel_type") or "") != "BAO_GOM":
                continue
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            if sk in key_set and dk in ent_map and (sk, dk) not in seen:
                seen.add((sk, dk))
                g_ent = ent_map.get(sk) or {}
                c_ent = ent_map.get(dk) or {}
                out.append({
                    "group_key": sk,
                    "group_name": str(g_ent.get("ten") or r.get("src_name") or sk),
                    "crop_key": dk,
                    "crop_name": str(c_ent.get("ten") or r.get("dst_name") or dk),
                })
        return out

    def get_location_member_plants(
        self,
        location_keys: list[str] | str,
        *,
        crop_keys: list[str] | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Return canonical location member plants dict for requested DiaDanh keys."""
        keys = [location_keys] if isinstance(location_keys, str) else list(location_keys or ())
        loc_list = [str(k).strip() for k in keys if str(k or "").strip()]
        loc_set = set(loc_list)
        crop_filter = {str(k).strip() for k in (crop_keys or ()) if str(k or "").strip()}
        ent_map = self._entity_by_key()
        locations = [
            {
                "location_key": lk,
                "location_name": str((ent_map.get(lk) or {}).get("ten") or lk),
            }
            for lk in loc_list
        ]
        origin_plants: list[dict[str, Any]] = []
        adapted_plants: list[dict[str, Any]] = []
        for r in self.relationships:
            if r.get("source_quarantined"):
                continue
            rt = str(r.get("rel_type") or "")
            dk = str(r.get("dst_key") or "")
            sk = str(r.get("src_key") or "")
            if dk not in loc_set or rt not in {"CO_XUAT_XU_TU", "THICH_NGHI_TAI"}:
                continue
            if crop_filter and sk not in crop_filter:
                continue
            pe = ent_map.get(sk) or {}
            le = ent_map.get(dk) or {}
            row = {
                "plant_key": sk,
                "plant_name": str(pe.get("ten") or r.get("src_name") or sk),
                "plant_label": str(pe.get("label") or "CayTrong"),
                "loc_key": dk,
                "loc_name": str(le.get("ten") or r.get("dst_name") or dk),
            }
            if rt == "CO_XUAT_XU_TU":
                origin_plants.append(row)
            else:
                adapted_plants.append(row)
        cap = max(1, int(limit))
        return {
            "locations": locations,
            "origin_plants": origin_plants[:cap],
            "adapted_plants": adapted_plants[:cap],
            "pest_occurrences": [],
        }

    def get_taxon_member_crops(self, taxon_keys: list[str], *, limit: int = 80) -> list[dict[str, Any]]:
        """Return crops belonging to requested PhanLoaiSinhHoc keys."""
        key_set = {str(k).strip() for k in (taxon_keys or ()) if str(k or "").strip()}
        if not key_set:
            return []
        ent_map = self._entity_by_key()
        out: list[dict[str, Any]] = []
        for ek, tax in self.taxonomy_by_key.items():
            for tk in tax.get("taxa") or ():
                t_key = str(tk.get("taxon_key") or "")
                if t_key in key_set and ek in ent_map:
                    out.append({
                        "taxon_key": t_key,
                        "taxon_name": str(tk.get("ten") or t_key),
                        "crop_key": ek,
                        "crop_name": str(ent_map[ek].get("ten") or ek),
                    })
                    if len(out) >= limit:
                        return out
        return out

    def get_author_member_plants(
        self,
        author_keys: list[str],
        *,
        crop_keys: list[str] | None = None,
        pest_keys: list[str] | None = None,
        limit: int = 200,
    ) -> dict[str, Any]:
        """Return plants bred by requested TacGiaDonVi keys."""
        del pest_keys
        a_set = {str(k).strip() for k in (author_keys or ()) if str(k or "").strip()}
        c_set = {str(k).strip() for k in (crop_keys or ()) if str(k or "").strip()}
        ent_map = self._entity_by_key()
        authors = [
            {"author_key": ak, "author_name": str((ent_map.get(ak) or {}).get("ten") or ak)}
            for ak in a_set
        ]
        bred: list[dict[str, Any]] = []
        for r in self.relationships:
            if r.get("source_quarantined") or str(r.get("rel_type") or "") != "DUOC_CHON_TAO_BOI":
                continue
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            if dk not in a_set or (c_set and sk not in c_set):
                continue
            pe = ent_map.get(sk) or {}
            ae = ent_map.get(dk) or {}
            bred.append({
                "plant_key": sk,
                "plant_name": str(pe.get("ten") or sk),
                "plant_label": str(pe.get("label") or "GiongCay"),
                "author_key": dk,
                "author_name": str(ae.get("ten") or dk),
            })
        return {"authors": authors, "bred_plants": bred[: max(1, int(limit))]}

    def get_nutrient_member_plants(
        self,
        nutrient_keys: list[str],
        *,
        nutrient_names: list[str] | None = None,
        crop_keys: list[str] | None = None,
        limit: int = 80,
    ) -> dict[str, Any]:
        """Return empty-safe nutrient member plants summary for isolated fakes."""
        del nutrient_names, crop_keys, limit
        return {"nutrients": [{"nutrient_key": str(k)} for k in (nutrient_keys or ())], "plants": []}

    def get_dual_stress_varieties(
        self,
        crop_keys: list[str] | None = None,
        *,
        stress_keys: list[str] | None = None,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Return empty-safe dual-stress variety list for isolated fakes."""
        del crop_keys, stress_keys, limit
        return []

    def get_direct_typed_edges(
        self,
        entity_keys: list[str],
        rel_types: list[str] | None = None,
        *,
        limit: int = 40,
    ) -> list[dict[str, Any]]:
        """Return safe direct typed edges touching any requested entity_key."""
        e_set = {str(k).strip() for k in (entity_keys or ()) if str(k or "").strip()}
        rt_set = {str(rt).strip() for rt in (rel_types or ()) if str(rt or "").strip()}
        out: list[dict[str, Any]] = []
        for r in self.relationships:
            if r.get("source_quarantined"):
                continue
            sk, dk = str(r.get("src_key") or ""), str(r.get("dst_key") or "")
            rt = str(r.get("rel_type") or "")
            if (sk in e_set or dk in e_set) and (not rt_set or rt in rt_set):
                out.append(dict(r))
                if len(out) >= max(1, int(limit)):
                    break
        return out

    def health_and_stats(self) -> dict[str, Any]:
        """Return canonical explorer health and graph count summary."""
        if self._health_stats is not None:
            return dict(self._health_stats)
        safe_ents = self._safe_entities()
        safe_facts = [
            f
            for f in self.facts
            if not f.get("source_quarantined") and not f.get("exclude_from_retrieval") and not f.get("unit_anomaly")
        ]
        safe_passages = [
            p
            for p in self.passages.values()
            if not p.get("source_quarantined") and not p.get("exclude_from_retrieval")
        ]
        page_ids = {p.get("page_id") for p in safe_passages if p.get("page_id") is not None}
        return {
            "status": "ok",
            "neo4j_connected": True,
            "database": self.database,
            "run_info": {
                "run_id": "fake-v715",
                "schema_version": "v7.15",
                "embedding_backend": "hash",
                "embedding_model": "fake-hash",
                "embedding_dim": 8,
            },
            "stats": {
                "pages": len(page_ids),
                "text_units": len(safe_passages),
                "crops": sum(1 for e in safe_ents if e.get("label") == "CayTrong"),
                "varieties": sum(1 for e in safe_ents if e.get("label") == "GiongCay"),
                "facts": len(safe_facts),
                "communities": 1,
                "relationships": len(self.relationships),
            },
        }


class CanonicalFakeTransport:
    """Minimal ExtractorPort-compatible fake transport returning valid JSON strings."""

    def __init__(self, *, response_override: str | None = None) -> None:
        self.response_override = response_override
        self.calls: list[dict[str, Any]] = []

    def extract_raw(
        self,
        *,
        prompt: str,
        system_prompt: str = "",
        schema: dict[str, Any] | None = None,
        timeout_s: float = 30.0,
        max_output_tokens: int = 2048,
        model_override: str | None = None,
        **kwargs: Any,
    ) -> tuple[str, int, int, str]:
        self.calls.append({
            "prompt": prompt,
            "system_prompt": system_prompt,
            "schema": schema,
            "timeout_s": timeout_s,
            "max_output_tokens": max_output_tokens,
            "model_override": model_override,
            **kwargs,
        })
        model_name = model_override or "fake-transport"
        if self.response_override is not None:
            return self.response_override, 10, 10, model_name
        payload = json.dumps(
            {
                "mode_used": "local",
                "answer": "Thông tin tổng hợp từ WikiCrop.",
                "citations": [],
                "communities_used": [],
                "entities_used": [],
                "refused": False,
                "response_status": "answered",
            },
            ensure_ascii=False,
        )
        return payload, 10, 10, model_name


class CanonicalFakeLocalIndex:
    """Lightweight LocalGraphRAGIndex double attached to CanonicalFakeEngine.local_index."""

    def __init__(
        self,
        *,
        entities: list[dict[str, Any]] | None = None,
        facts: list[dict[str, Any]] | None = None,
        text_units: list[dict[str, Any]] | None = None,
        relationships: list[dict[str, Any]] | None = None,
        communities: list[dict[str, Any]] | None = None,
        manifest: dict[str, Any] | None = None,
    ) -> None:
        self.entities = [_normalize_entity(e) for e in (entities if entities is not None else _default_entities())]
        self.facts = [_normalize_fact(f) for f in (facts if facts is not None else _default_facts())]
        self.text_units = list(text_units if text_units is not None else _default_passages().values())
        self.relationships = list(relationships if relationships is not None else [])
        self.communities = list(communities if communities is not None else _default_communities())
        self.manifest = dict(
            manifest
            if manifest is not None
            else {"embedding_backend": "hash", "embedding_model": "fake-hash", "embedding_dim": 8}
        )
        self.facts_by_subject: dict[str, list[dict[str, Any]]] = {}
        for f in self.facts:
            sk = str(f.get("subject_key") or "")
            if sk:
                self.facts_by_subject.setdefault(sk, []).append(f)

    def find_fuzzy_entity_candidates(
        self,
        query: str,
        *,
        covered_spans: list[tuple[int, int]] | None = None,
        allowed_labels: set[str] | frozenset[str] | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Recover 2+ word fuzzy typo entity matches on uncovered query spans."""
        q_norm = _norm_vi(query)
        if not q_norm:
            return []
        try:
            from rapidfuzz import fuzz as _rf_fuzz
        except ImportError:
            return []
        cov = list(covered_spans or ())
        q_tok_matches = [(m.group(0), m.start(), m.end()) for m in re.finditer(r"[^\W_]+", q_norm, re.UNICODE)]
        q_tok_folds = [(_fold_vi(t), st, en) for t, st, en in q_tok_matches]
        scored: list[tuple[float, int, str, dict[str, Any]]] = []
        for ent in self.entities:
            if ent.get("source_quarantined"):
                continue
            lbl = str(ent.get("sub_label") or ent.get("label") or "")
            if allowed_labels is not None and lbl not in allowed_labels:
                continue
            if lbl not in {"CayTrong", "GiongCay", "PhanNhomGiong", "SauBenh"}:
                continue
            best_ratio = 0.0
            for sf in [ent["ten"], *ent["cach_goi"], *ent["aliases"]]:
                sf_fold = re.sub(r"^(?:cay|giong)\s+", "", _fold_vi(sf)).strip()
                sf_words = sf_fold.split()
                if len(sf_words) < 2 or len(sf_words) > 5 or any(ch.isdigit() for ch in sf_fold):
                    continue
                w_len = len(sf_words)
                for i in range(len(q_tok_folds) - w_len + 1):
                    win_st, win_en = q_tok_folds[i][1], q_tok_folds[i + w_len - 1][2]
                    if any(not (win_en <= a_st or win_st >= a_en) for a_st, a_en in cov):
                        continue
                    win_str = " ".join(q_tok_folds[j][0] for j in range(i, i + w_len))
                    ratio = float(_rf_fuzz.ratio(win_str, sf_fold))
                    if ratio >= 88.0 and ratio > best_ratio and all(
                        _rf_fuzz.ratio(q_tok_folds[i + off][0], sf_words[off]) >= 75.0 for off in range(w_len)
                    ):
                        best_ratio = ratio
            if best_ratio >= 88.0:
                scored.append((best_ratio, int(ent.get("fact_count") or 0), ent["entity_key"], {**ent, "score": round(best_ratio / 10.0, 4)}))
        scored.sort(key=lambda tup: (-tup[0], -tup[1], tup[2]))
        return [tup[3] for tup in scored[: max(1, int(limit))]]

    def search_local(
        self,
        query: str,
        q_vec: list[float],
        *,
        top_k_units: int = 8,
        top_k_entities: int = 8,
    ) -> dict[str, Any]:
        del q_vec
        q_norm = _norm_vi(query)
        q_fold = _fold_vi(query)
        matched_ents = [
            {**e, "exact_match": True, "match_score": 1.0}
            for e in self.entities
            if not e.get("source_quarantined")
            and any(_surface_matches_query(sf, q_norm, q_fold) for sf in (e["ten"], *e["cach_goi"], *e["aliases"]))
        ][:top_k_entities]
        ent_keys = {e["entity_key"] for e in matched_ents}
        matched_facts = [
            dict(f)
            for f in self.facts
            if not f.get("source_quarantined")
            and not f.get("exclude_from_retrieval")
            and not f.get("unit_anomaly")
            and (not ent_keys or f.get("subject_key") in ent_keys)
        ]
        matched_units = [
            dict(u)
            for u in self.text_units
            if not u.get("source_quarantined") and not u.get("exclude_from_retrieval")
        ][:top_k_units]
        return {
            "entities": matched_ents,
            "facts": matched_facts,
            "relationships": list(self.relationships),
            "text_units": matched_units,
        }


class CanonicalFakeEngine:
    """In-memory canonical test double matching WikiCropGraphRAG v6.0/v7.15 contracts."""

    def __init__(
        self,
        *,
        explorer: CanonicalFakeExplorer | None = None,
        local_index: Any = None,
        transport: Any = None,
        embed_query_fn: Callable[[str], list[float]] | None = None,
        backend_name: str = "hash",
        communities: list[dict[str, Any]] | None = None,
        retrieve_override: dict[str, Any] | None = None,
        answer_override: dict[str, Any] | None = None,
    ) -> None:
        self._explorer = explorer or CanonicalFakeExplorer()
        self.local_index = local_index if local_index is not None else CanonicalFakeLocalIndex(
            entities=self._explorer.entities,
            facts=self._explorer.facts,
            text_units=list(self._explorer.passages.values()),
            relationships=self._explorer.relationships,
            communities=communities,
        )
        self.transport = transport if transport is not None else CanonicalFakeTransport()
        self.embed_query_fn: Callable[[str], list[float]] = embed_query_fn or _default_embed_query
        self._backend_name: str = str(backend_name or "hash")
        self._communities = list(communities if communities is not None else _default_communities())
        self._retrieve_override = retrieve_override
        self._answer_override = answer_override
        self.retrieve_calls: list[dict[str, Any]] = []
        self.answer_calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        prelinked_entities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Retrieve canonical context matching WikiCropGraphRAG.retrieve."""
        self.retrieve_calls.append({
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "prelinked_entities": prelinked_entities,
        })
        if self._retrieve_override is not None:
            return dict(self._retrieve_override)

        _ = self.embed_query_fn(query)
        resolved_mode = "local" if mode == "auto" else mode
        if mode == "auto" and any(kw in _norm_vi(query) for kw in ("tổng quan", "tong quan", "tổng hợp", "tong hop")):
            resolved_mode = "global"

        entities = (
            [_normalize_entity(e) for e in prelinked_entities if not e.get("source_quarantined")]
            if prelinked_entities is not None
            else self._explorer.find_query_entities(query, limit=max(1, int(top_k)))
        )
        ent_keys = [e["entity_key"] for e in entities if e.get("entity_key")]
        facts = self._explorer.get_facts_for_entities(ent_keys, limit=max(1, int(top_k) * 4)) if ent_keys else []

        text_units: list[dict[str, Any]] = []
        seen_uids: set[str] = set()
        for f in facts:
            for ev in f.get("evidence") or []:
                uid = str(ev.get("unit_id") or "").strip()
                if uid and uid not in seen_uids:
                    passage = self._explorer.get_document_passage(uid)
                    if passage is not None:
                        seen_uids.add(uid)
                        text_units.append(passage)

        relationships = [
            dict(r)
            for r in self._explorer.relationships
            if not r.get("source_quarantined")
            and (not ent_keys or r.get("src_key") in ent_keys or r.get("dst_key") in ent_keys)
        ]
        communities = list(self._communities) if resolved_mode in {"global", "hybrid"} else []

        return {
            "mode_used": resolved_mode,
            "source": "fake",
            "entities": entities,
            "text_units": text_units[: max(1, int(top_k))],
            "facts": facts,
            "relationships": relationships,
            "communities": communities,
            "intents_used": ["local_detail"] if resolved_mode == "local" else ["broad_overview"],
        }

    def answer(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        retrieval_only: bool = False,
        include_context: bool = False,
        use_premise_verifier: bool = True,
        prelinked_entities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Return canonical GraphRAGAnswer-compatible dict or raw retrieval context."""
        self.answer_calls.append({
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "retrieval_only": retrieval_only,
            "include_context": include_context,
            "use_premise_verifier": use_premise_verifier,
            "prelinked_entities": prelinked_entities,
        })
        retrieved = self.retrieve(
            query,
            mode=mode,
            top_k=top_k,
            prelinked_entities=prelinked_entities,
        )
        if retrieval_only:
            return {"query": query, **retrieved}
        if self._answer_override is not None:
            out = dict(self._answer_override)
            if include_context and "context" not in out:
                out["context"] = retrieved
            return out

        mode_used = str(retrieved.get("mode_used") or "local")
        facts = retrieved.get("facts") or []
        units = retrieved.get("text_units") or []
        comms = retrieved.get("communities") or []
        ents = retrieved.get("entities") or []

        if not facts and not units and not comms:
            out_ref: dict[str, Any] = {
                "mode_used": mode_used,
                "answer": "Không tìm thấy dữ kiện có căn cứ trong WikiCrop để trả lời câu hỏi này.",
                "citations": [],
                "communities_used": [],
                "entities_used": [],
                "refused": True,
                "response_status": "stub_empty" if ents else "refused_no_evidence",
            }
            if include_context:
                out_ref["context"] = retrieved
            return out_ref

        citations: list[dict[str, str]] = []
        for u in units[:2]:
            uid = str(u.get("unit_id") or "")
            if uid:
                citations.append({
                    "source_id": uid,
                    "page_title": str(u.get("page_title") or ""),
                    "quote": str(u.get("clean_text") or "")[:200],
                })
        if not citations and facts:
            f0 = facts[0]
            citations.append({
                "source_id": str(f0.get("fact_id") or ""),
                "page_title": str(f0.get("subject_name") or ""),
                "quote": str(f0.get("summary") or f0.get("trait_name") or "")[:200],
            })
        if not citations and comms:
            c0 = comms[0]
            citations.append({
                "source_id": str(c0.get("community_key") or ""),
                "page_title": str(c0.get("tieu_de") or ""),
                "quote": str(c0.get("tom_tat") or "")[:200],
            })

        summary_parts = [str(f.get("summary") or "").strip() for f in facts if str(f.get("summary") or "").strip()]
        if not summary_parts and comms:
            summary_parts = [str(c.get("tom_tat") or "").strip() for c in comms if str(c.get("tom_tat") or "").strip()]
        answer_text = " ".join(summary_parts) or "Đã tìm thấy dữ liệu liên quan trong WikiCrop."

        out_ok: dict[str, Any] = {
            "mode_used": mode_used,
            "answer": answer_text,
            "citations": citations,
            "communities_used": [str(c.get("community_key") or "") for c in comms if c.get("community_key")],
            "entities_used": [str(e.get("ten") or "") for e in ents if e.get("ten")],
            "refused": False,
            "response_status": "answered",
        }
        if include_context:
            out_ok["context"] = retrieved
        return out_ok


class CanonicalFakeSLM:
    """In-memory canonical test double for local SLM inference lifecycle."""

    def __init__(
        self,
        *,
        available: bool = True,
        model_name: str = "fake-slm-v715",
        backend: str = "fake",
        default_response: str = "OK",
        response_fn: Callable[..., str] | None = None,
    ) -> None:
        self._available = bool(available)
        self._warmed_up = False
        self._closed = False
        self.model_name = str(model_name)
        self.backend = str(backend)
        self.default_response = str(default_response)
        self._response_fn = response_fn
        self.prompts: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        """Return True when the fake SLM is available and not closed."""
        return self._available and not self._closed

    def status(self) -> dict[str, Any]:
        """Return runtime status dictionary for the fake SLM."""
        return {
            "available": self.is_available(),
            "loaded": self._warmed_up and not self._closed,
            "closed": self._closed,
            "model_name": self.model_name,
            "backend": self.backend,
        }

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 512,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        """Generate a deterministic response string for the given prompt."""
        self.prompts.append({
            "prompt": prompt,
            "system_prompt": system_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **kwargs,
        })
        if not self.is_available():
            return ""
        if self._response_fn is not None:
            return str(
                self._response_fn(
                    prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **kwargs,
                )
            )
        return self.default_response

    def warmup(self) -> bool:
        """Mark fake SLM as warmed up when available."""
        if not self.is_available():
            return False
        self._warmed_up = True
        return True

    def close(self) -> None:
        """Release fake SLM resources and mark closed."""
        self._warmed_up = False
        self._closed = True


__all__ = [
    "CanonicalFakeEngine",
    "CanonicalFakeExplorer",
    "CanonicalFakeLocalIndex",
    "CanonicalFakeSLM",
    "CanonicalFakeTransport",
    "make_canonical_entity",
    "make_canonical_fact",
]
