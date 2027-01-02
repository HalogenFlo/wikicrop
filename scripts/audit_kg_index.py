"""Kiểm toán tự động toàn diện GraphRAG Index & Triage Report của WikiCrop-KG."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from wikicrop_kg.canonicalize.curation_rules import load_curation_v54, load_curation_v55, load_curation_v56
from wikicrop_kg.canonicalize.edc_canonicalizer import fuzzy_concept_surface_key
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.v53_remediation import _ADVERSE_CONDITION_KEYWORDS, _ADVERSE_NEG_RE, _ADVERSE_POS_RE
from wikicrop_kg.verify.pesticide_safety_gate import assess_pesticide_regulatory_status

_RANK_ORDER: dict[str, int] = {
    "gioi": 0,
    "nhanh": 1,
    "bo": 2,
    "ho": 3,
    "chi": 4,
    "loai": 5,
}

_CLADE_NAMES: frozenset[str] = frozenset({
    "plantae",
    "angiospermae",
    "angiosperms",
    "magnoliophyta",
    "eudicots",
    "monocots",
    "commelinids",
    "rosids",
    "fabids",
    "malvids",
    "asterids",
    "lamiids",
    "campanulids",
    "tracheophyta",
    "spermatophyta",
})

_NON_STANDARD_SUBRANKS: frozenset[str] = frozenset({
    "cajaninae",
    "phaseolinae",
    "ricininae",
    "calycinae",
    "ceratotropis",
})

_CONSERVED_FAMILY_NAMES: frozenset[str] = frozenset({
    "gramineae",
    "leguminosae",
    "cruciferae",
    "compositae",
    "umbelliferae",
    "labiatae",
    "palmae",
    "guttiferae",
})

_NON_CROP_CONCEPT_NAMES: frozenset[str] = frozenset({
    "phân xanh",
    "gạo",
    "ngũ cốc",
    "đậu khô",
    "rau cải",
    "đậu đỗ",
    "đậu",
    "bầu bí",
})

_KNOWN_ENGLISH_CROPS_WITH_VI: frozenset[str] = frozenset({
    "abyssinian mustard",
    "adzuki",
    "barnyard millet",
    "black gram",
    "chinese cabbage",
    "einkorn",
    "emmer",
    "khorasan",
    "rice bean",
    "turnip",
    "turnip rape",
    "echinochloa colona",
    "teosinte",
    "tripsacum",
    "volkameriana",
})

_RELATIVE_VALUE_RE = re.compile(
    r"(?i)(?<!không\s)(?:\b(?:chậm|sớm|cao|thấp|dài|ngắn|nhiều|ít|nặng|nhẹ|tăng|giảm|vượt)\s+hơn\b"
    r"|\bvượt\s+(?:đối\s+chứng|giống)\b"
    r"|\bso\s+với\s+(?:đối\s+chứng|giống)\b"
    r"|\bgấp\s+\d+(?:[.,]\d+)?\s*lần\b)"
)
_NEGATIVE_ABS_THRESHOLD_RE = re.compile(
    r"(?i)^(?:không\s+(?:ít|nhiều|lớn|nhỏ|cao|thấp)\s+hơn|tối\s+(?:thiểu|đa))\b"
)

_CROP_SUBJ = ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "TaiNguyenGen")

_DEFAULT_ALLOWED_SIGNATURES: frozenset[tuple[str, str, str]] = frozenset(
    {
        ("BAO_GOM", "NhomCay", "CayTrong"),
        ("BAO_GOM", "NhomCay", "PhanNhomGiong"),
        ("BAO_GOM", "NhomCay", "GiongCay"),
        ("BAO_GOM", "NhomCay", "PhanLoaiSinhHoc"),
        ("BAO_GOM", "CayTrong", "PhanNhomGiong"),
        ("BAO_GOM", "CayTrong", "GiongCay"),
        ("BAO_GOM", "CayTrong", "BoPhanCay"),
        ("BAO_GOM", "CayTrong", "GiaiDoanSinhTruong"),
        ("BAO_GOM", "PhanNhomGiong", "PhanNhomGiong"),
        ("BAO_GOM", "PhanNhomGiong", "GiongCay"),
        ("BAO_GOM", "GiongCay", "GiongCay"),
        ("BAO_GOM", "GiongCay", "BoPhanCay"),
        ("BAO_GOM", "PhanLoaiSinhHoc", "PhanLoaiSinhHoc"),
        ("BAO_GOM", "PhanLoaiSinhHoc", "PhanNhomGiong"),
        ("BAO_GOM", "PhanLoaiSinhHoc", "GiongCay"),
        ("BAO_GOM", "BoPhanCay", "BoPhanCay"),
        ("BAO_GOM", "DiaDanh", "DiaDanh"),
        ("BAO_GOM", "GiaiDoanSinhTruong", "GiaiDoanSinhTruong"),
        ("BAO_GOM", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("BAO_GOM", "SauBenh", "SauBenh"),
        ("BAO_GOM", "TacGiaDonVi", "TacGiaDonVi"),
        ("THUOC_PHAN_LOAI", "CayTrong", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "GiongCay", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "NhomCay", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "PhanNhomGiong", "PhanLoaiSinhHoc"),
        ("THUOC_PHAN_LOAI", "SauBenh", "PhanLoaiSinhHoc"),
        ("TRUYEN_BOI", "SauBenh", "SauBenh"),
        ("CO_KY_CHU_PHU", "SauBenh", "CayTrong"),
        ("CO_KY_CHU_PHU", "SauBenh", "GiongCay"),
        ("CO_TRIEU_CHUNG", "SauBenh", "TrieuChung"),
        ("CO_TRIEU_CHUNG", "CayTrong", "TrieuChung"),
        ("CO_TRIEU_CHUNG", "GiongCay", "TrieuChung"),
        ("CO_TRIEU_CHUNG", "PhanNhomGiong", "TrieuChung"),
        ("GAY_HAI_TREN", "SauBenh", "BoPhanCay"),
        ("CHUA_HOAT_CHAT", "SanPhamVatTu", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "CayTrong", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "GiongCay", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "PhanNhomGiong", "HoatChatDuongChat"),
        ("CHUA_HOAT_CHAT", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "SanPhamVatTu", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "HoatChatDuongChat", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "CayTrong", "HoatChatDuongChat"),
        ("CUNG_CAP_DUONG_CHAT", "GiongCay", "HoatChatDuongChat"),
        ("TRUC_THUOC", "TacGiaDonVi", "TacGiaDonVi"),
        ("TRUC_THUOC", "DiaDanh", "DiaDanh"),
        ("KE_NHIEM", "GiongCay", "GiongCay"),
        ("KE_NHIEM", "CayTrong", "CayTrong"),
        ("LAM_GOC_GHEP_CHO", "CayTrong", "CayTrong"),
        ("LAM_GOC_GHEP_CHO", "CayTrong", "GiongCay"),
        ("LAM_GOC_GHEP_CHO", "GiongCay", "CayTrong"),
        ("LAM_GOC_GHEP_CHO", "GiongCay", "GiongCay"),
        ("HO_TRO_CHAN_GIO", "CayTrong", "CayTrong"),
        ("HO_TRO_CHAN_GIO", "GiongCay", "CayTrong"),
        ("HO_TRO_CHAN_GIO", "CayTrong", "GiongCay"),
        ("HO_TRO_CHAN_GIO", "GiongCay", "GiongCay"),
    }
    | {("CO_XUAT_XU_TU", s, "DiaDanh") for s in _CROP_SUBJ}
    | {("THICH_NGHI_TAI", s, "DiaDanh") for s in (*_CROP_SUBJ, "SauBenh")}
    | {("PHAT_SINH_TAI", "SauBenh", "DiaDanh")}
    | {("DUOC_CHON_TAO_BOI", s, "TacGiaDonVi") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "TaiNguyenGen")}
    | {("CO_TAI_NGUYEN_GEN", s, "TaiNguyenGen") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("CO_TAI_NGUYEN_GEN", "CayTrong", "PhanLoaiSinhHoc")}
    | {("DUNG_DE", s, "CongDungSanPham") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "HoatChatDuongChat", "SanPhamVatTu", "BoPhanCay")}
    | {("KHANG", s, "SauBenh") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("NHIEM", s, "SauBenh") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("CHONG_CHIU", s, "SauBenh") for s in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("BI_HAI_BOI", s, "SauBenh") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("THICH_HOP_VOI", s, "DieuKienMoiTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "SauBenh")}
    | {("THICH_HOP_VOI", "SauBenh", "GiaiDoanSinhTruong")}
    | {("CHIU_DUOC", s, "DieuKienMoiTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("NHAY_CAM_VOI", s, "DieuKienMoiTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("CO_NGUON_GOC_TU", s, d) for s in _CROP_SUBJ for d in ("CayTrong", "GiongCay", "PhanNhomGiong", "PhanLoaiSinhHoc", "TaiNguyenGen")}
    | {("CO_NGUON_GOC_TU", "SauBenh", d) for d in ("SauBenh", "PhanLoaiSinhHoc")}
    | {("TIEN_HOA_TU", s, d) for s in _CROP_SUBJ for d in _CROP_SUBJ}
    | {("LAI_TAO_TU", s, d) for s in ("GiongCay", "CayTrong") for d in ("GiongCay", "CayTrong", "PhanNhomGiong", "PhanLoaiSinhHoc")}
    | {("CHON_LOC_TU", s, d) for s in ("GiongCay", "CayTrong") for d in ("GiongCay", "CayTrong", "PhanNhomGiong", "TaiNguyenGen")}
    | {("LUAN_CANH_VOI", s, d) for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong") for d in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("XEN_CANH_VOI", s, d) for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong") for d in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("DOI_CHUNG_VOI", s, d) for s in ("GiongCay", "CayTrong") for d in ("GiongCay", "CayTrong")}
    | {("CO_GIAI_DOAN", s, "GiaiDoanSinhTruong") for s in ("CayTrong", "GiongCay", "NhomCay", "PhanNhomGiong")}
    | {("LIEN_QUAN_DEN", "HoatChatDuongChat", "HoatChatDuongChat")}
)

_LIEN_QUAN_ALLOWED_DST: frozenset[str] = frozenset({
    "CayTrong",
    "GiongCay",
    "NhomCay",
    "PhanNhomGiong",
    "PhanLoaiSinhHoc",
    "GiaiDoanSinhTruong",
    "DieuKienMoiTruong",
    "BoPhanCay",
    "HoatChatDuongChat",
    "SanPhamVatTu",
    "TrieuChung",
    "TinhTrang",
    "SauBenh",
    "DiaDanh",
    "CongDungSanPham",
    "TaiNguyenGen",
    "TacGiaDonVi",
})


_REQUIRED_INDEX_FILES: tuple[str, ...] = (
    "entities.jsonl",
    "facts.jsonl",
    "relationships.jsonl",
    "text_units.jsonl",
    "communities.jsonl",
)


def _norm(s: str | None) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", s or "")).strip().lower()


def _entity_label(ent: dict[str, Any]) -> str:
    return str(ent.get("sub_label") or ent.get("label") or "").strip()


def _rel_endpoint_label(rel: dict[str, Any], side: str, ent_by_key: dict[str, dict[str, Any]]) -> str:
    key = str(rel.get(f"{side}_key") or "")
    if key in ent_by_key:
        lbl = _entity_label(ent_by_key[key])
        if lbl:
            return lbl
    return str(rel.get(f"{side}_sub_label") or rel.get(f"{side}_label") or "").strip()


def _load_jsonl(path: Path, *, required: bool = False) -> list[dict[str, Any]]:
    if not path.is_file():
        if required:
            raise FileNotFoundError(f"Missing required index file: {path}")
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _get_allowed_signatures() -> frozenset[tuple[str, str, str]]:
    try:
        from wikicrop_kg.graph.schema_contract import ALLOWED_DOMAIN_REL_SIGNATURES

        return ALLOWED_DOMAIN_REL_SIGNATURES
    except ImportError:
        return _DEFAULT_ALLOWED_SIGNATURES


def _is_signature_allowed(rel_type: str, src_label: str, dst_label: str, allowed: frozenset[tuple[str, str, str]]) -> bool:
    try:
        from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed

        return is_domain_rel_allowed(rel_type, src_label, dst_label)
    except ImportError:
        pass
    if (rel_type, src_label, dst_label) in allowed:
        return True
    if rel_type == "LIEN_QUAN_DEN" and src_label in _CROP_SUBJ and dst_label in _LIEN_QUAN_ALLOWED_DST:
        return True
    if rel_type == "LIEN_QUAN_DEN" and src_label == "SauBenh" and dst_label in {"HoatChatDuongChat", "SanPhamVatTu", "BoPhanCay", "TrieuChung"}:
        return True
    return bool(rel_type == "LIEN_QUAN_DEN" and src_label == "PhanLoaiSinhHoc" and dst_label in {"BoPhanCay", "HoatChatDuongChat"})


def _parse_taxon_rank_from_key(taxon_key: str) -> str:
    if taxon_key == "taxon:plantae":
        return "gioi"
    m = re.match(r"^taxon:(gioi|nhanh|bo|ho|chi|loai):", taxon_key)
    return m.group(1) if m else ""


def _compute_flat_lcc(
    entities: list[dict[str, Any]],
    rels: list[dict[str, Any]],
    facts: list[dict[str, Any]],
    *,
    include_facts: bool,
) -> tuple[int, int, float, list[str]]:
    dom = {e["entity_key"] for e in entities if e.get("entity_key") != "taxon:plantae"}
    if not dom:
        return 0, 0, 1.0, []
    adj: dict[str, set[str]] = {k: set() for k in dom}
    for r in rels:
        u, v = r.get("src_key"), r.get("dst_key")
        if u in adj and v in adj:
            adj[u].add(v)
            adj[v].add(u)
    if include_facts:
        for f in facts:
            sk = f.get("subject_key")
            if sk in adj:
                for ck in f.get("concept_keys") or []:
                    if ck in adj:
                        adj[sk].add(ck)
                        adj[ck].add(sk)
    visited: set[str] = set()
    comps: list[list[str]] = []
    for k in sorted(dom):
        if k in visited:
            continue
        q = deque([k])
        visited.add(k)
        comp: list[str] = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    lcc_size = len(comps[0]) if comps else 0
    disconnected = [k for comp in comps[1:] for k in comp]
    return lcc_size, len(dom), round(lcc_size / len(dom), 4), disconnected[:25]


def audit_index_dir(
    index_dir: Path,
    triage_path: Path | None = None,
    waivers_path: Path | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Chạy đầy đủ bộ kiểm toán chất lượng lên thư mục GraphRAG index."""
    for fname in _REQUIRED_INDEX_FILES:
        req_p = index_dir / fname
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required index file: {req_p}")
    entities = _load_jsonl(index_dir / "entities.jsonl", required=True)
    facts = _load_jsonl(index_dir / "facts.jsonl", required=True)
    rels = _load_jsonl(index_dir / "relationships.jsonl", required=True)
    text_units = _load_jsonl(index_dir / "text_units.jsonl", required=True)
    communities = _load_jsonl(index_dir / "communities.jsonl", required=True)

    manifest_p = index_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}

    schema_ver = str(schema_version or manifest.get("schema_version") or "")
    cur = (
        load_curation_v56()
        if schema_ver == "wikicrop-v5.6-graphrag"
        else (load_curation_v55() if schema_ver == "wikicrop-v5.5-graphrag" else load_curation_v54())
    )
    forbidden_aliases_cfg: dict[int, set[str]] = cur.get("quarantined_forbidden_aliases") or {}
    default_forbidden_by_pid: dict[int, set[str]] = {
        245: {"mía roc27", "roc27"},
        331: {"chuối cau"},
        382: {"taiwan guava", "ổi lê", "ổi đài loan", "ổi đài loan (ổi lê)", "psidium"},
        **forbidden_aliases_cfg,
    }

    waivers: dict[str, Any] = {}
    if waivers_path and waivers_path.exists():
        waivers = json.loads(waivers_path.read_text(encoding="utf-8"))
    waived_homonyms = {
        (str(item.get("label") or ""), _norm(str(item.get("ten") or "")))
        for item in (waivers.get("same_label_homonyms") or [])
    }
    waived_cross_homonyms = {
        _norm(str(item.get("ten") or ""))
        for item in (waivers.get("cross_label_homonyms") or [])
        if str(item.get("ten") or "").strip()
    }
    waived_t3_keys: set[tuple[str, int | None, str]] = set()
    for item in waivers.get("tier3_waivers") or []:
        waived_t3_keys.add((
            str(item.get("code") or ""),
            int(item["page_id"]) if item.get("page_id") is not None else None,
            str(item.get("fact_id") or ""),
        ))

    # 1. Structural
    ek = {e["entity_key"]: e for e in entities}
    fk = {f["fact_id"]: f for f in facts}
    tu = {t["unit_id"]: t for t in text_units}
    all_keys = set(ek) | set(fk)

    dup_entity_keys = len(entities) - len(ek)
    dup_fact_ids = len(facts) - len(fk)
    rel_key_counts = Counter((r["rel_type"], r["src_key"], r["dst_key"]) for r in rels)
    dup_relationships = sum(v - 1 for v in rel_key_counts.values() if v > 1)
    dangling_rel_endpoints = sum(
        1 for r in rels if r.get("src_key") not in all_keys or r.get("dst_key") not in all_keys
    )
    self_loops = sum(1 for r in rels if r.get("src_key") == r.get("dst_key"))
    facts_missing_subject = sum(1 for f in facts if f.get("subject_key") not in ek)

    facts_missing_evidence = 0
    fact_quotes_not_in_unit = 0
    facts_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for f in facts:
        ev = f.get("evidence") or []
        if not ev:
            facts_missing_evidence += 1
            continue
        seen_p: set[int] = set()
        for item in ev:
            uid_f = str(item.get("unit_id") or "")
            if uid_f.startswith("u:") and len(uid_f.split(":")) >= 2 and uid_f.split(":")[1].isdigit():
                pid_f = int(uid_f.split(":")[1])
                if pid_f not in seen_p:
                    seen_p.add(pid_f)
                    facts_by_pid[pid_f].append(f)
            u = tu.get(uid_f)
            if not u or _norm(item.get("quote")) not in _norm(u.get("clean_text")):
                fact_quotes_not_in_unit += 1

    rel_quotes_not_in_unit = 0
    for r in rels:
        props = r.get("props") or {}
        q = str(props.get("quote") or "").strip()
        uid = str(props.get("unit_id") or "").strip()
        if q and uid:
            u = tu.get(uid)
            if not u or _norm(q) not in _norm(u.get("clean_text")):
                rel_quotes_not_in_unit += 1

    obs_min_gt_max = sum(
        1
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and f.get("gia_tri_min") is not None
        and f.get("gia_tri_max") is not None
        and float(f["gia_tri_min"]) > float(f["gia_tri_max"])
    )

    # 2. Taxonomy
    taxon_rank_violation_samples: list[str] = []
    taxon_rank_violations = 0
    subtribe_samples: list[str] = []
    for e in entities:
        if _entity_label(e) != "PhanLoaiSinhHoc":
            continue
        tkey = str(e.get("entity_key") or "")
        rk = _parse_taxon_rank_from_key(tkey)
        nm = _norm(e.get("ten"))
        if tkey != "taxon:plantae" and nm in _CLADE_NAMES:
            taxon_rank_violations += 1
            taxon_rank_violation_samples.append(f"clade_node:{tkey}({e.get('ten')})")
        elif nm in _NON_STANDARD_SUBRANKS or (nm.endswith("inae") and len(nm.split()) == 1):
            taxon_rank_violations += 1
            subtribe_samples.append(f"subtribe_node:{tkey}({e.get('ten')})")
            taxon_rank_violation_samples.append(f"subtribe_node:{tkey}({e.get('ten')})")
        elif (nm.endswith("ales") and rk != "bo") or (
            (nm.endswith(("aceae", "eae")) or nm in _CONSERVED_FAMILY_NAMES) and rk != "ho"
        ):
            taxon_rank_violations += 1
            taxon_rank_violation_samples.append(f"suffix_rank:{tkey}({e.get('ten')})")
        elif rk == "loai" and len(nm.split()) < 2:
            taxon_rank_violations += 1
            taxon_rank_violation_samples.append(f"non_binomial_loai:{tkey}({e.get('ten')})")

    taxon_parents: dict[str, set[str]] = defaultdict(set)
    src_specific_taxa: set[tuple[str, str]] = set()
    plantae_children_count = 0
    non_bo_plantae_children = 0
    for r in rels:
        src_lbl = _rel_endpoint_label(r, "src", ek)
        dst_lbl = _rel_endpoint_label(r, "dst", ek)
        if (
            r.get("rel_type") == "BAO_GOM"
            and src_lbl == "PhanLoaiSinhHoc"
            and dst_lbl == "PhanLoaiSinhHoc"
        ):
            sk = str(r.get("src_key") or "")
            dk = str(r.get("dst_key") or "")
            taxon_parents[dk].add(sk)
            if sk == "taxon:plantae":
                plantae_children_count += 1
                if not dk.startswith("taxon:bo:"):
                    non_bo_plantae_children += 1
            sr = _parse_taxon_rank_from_key(sk)
            dr = _parse_taxon_rank_from_key(dk)
            if sr in _RANK_ORDER and dr in _RANK_ORDER and _RANK_ORDER[sr] >= _RANK_ORDER[dr]:
                taxon_rank_violations += 1
                taxon_rank_violation_samples.append(f"edge_rank:{sk}->{dk}")
        elif (
            r.get("rel_type") == "THUOC_PHAN_LOAI"
            and dst_lbl == "PhanLoaiSinhHoc"
            and r.get("dst_key") != "taxon:plantae"
        ):
            src_specific_taxa.add((src_lbl, str(r.get("src_key") or "")))

    redundant_plantae_links = sum(
        1
        for r in rels
        if r.get("rel_type") == "THUOC_PHAN_LOAI"
        and r.get("dst_key") == "taxon:plantae"
        and (_rel_endpoint_label(r, "src", ek), str(r.get("src_key") or "")) in src_specific_taxa
    )
    taxa_with_multiple_parents = sum(1 for v in taxon_parents.values() if len(v) > 1)

    # 3. Entities & Naming (exact + near-duplicate + cross-label)
    by_label_name: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_label_fuzzy: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
    by_name_cross: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for e in entities:
        lbl = _entity_label(e)
        ten = str(e.get("ten") or "")
        key = str(e.get("entity_key") or "")
        by_label_name[(lbl, _norm(ten))].add(key)
        fk_surf = fuzzy_concept_surface_key(lbl, ten)
        if fk_surf:
            by_label_fuzzy[(lbl, fk_surf)].append((key, ten))
        by_name_cross[_norm(ten)].append((lbl, key))

    same_label_dup_list = [
        {"label": k[0], "ten": k[1], "keys": sorted(v)}
        for k, v in sorted(by_label_name.items())
        if len(v) > 1 and k not in waived_homonyms
    ]
    near_dup_list = [
        {"label": k[0], "fuzzy_key": k[1], "items": sorted(v)}
        for k, v in sorted(by_label_fuzzy.items())
        if len({x[0] for x in v}) > 1 and (k[0], _norm(v[0][1])) not in waived_homonyms
    ]
    cross_label_list = [
        {"ten": nm, "items": sorted(v)}
        for nm, v in sorted(by_name_cross.items())
        if len({x[0] for x in v}) > 1 and nm not in waived_cross_homonyms
    ]

    crops = [e for e in entities if _entity_label(e) == "CayTrong"]
    crop_name_set = {_norm(c.get("ten")) for c in crops}
    crops_non_crop_concepts = sorted(
        c["ten"] for c in crops if _norm(c.get("ten")) in _NON_CROP_CONCEPT_NAMES
    )
    crops_untranslated_english_ten = sorted(
        c["ten"] for c in crops if _norm(c.get("ten")) in _KNOWN_ENGLISH_CROPS_WITH_VI
    )

    subgroups_matching_crop_names_list = sorted(
        e["entity_key"]
        for e in entities
        if _entity_label(e) == "PhanNhomGiong" and _norm(e.get("ten")) in crop_name_set
    )

    nhom_cay_nodes = [e for e in entities if _entity_label(e) == "NhomCay"]
    nhom_cay_count = len(nhom_cay_nodes)

    quant_facts = [
        f
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and (f.get("gia_tri_min") is not None or f.get("gia_tri_max") is not None)
    ]
    quant_with_family = sum(
        1 for f in quant_facts if str(f.get("trait_family") or "").strip() not in {"", "khac"}
    )
    quant_family_cov = round(quant_with_family / max(1, len(quant_facts)), 4)

    # 4. Schema, Grounding, Polarity & Provenance
    allowed = _get_allowed_signatures()
    schema_violation_counts: Counter[tuple[str, str, str]] = Counter()
    edges_with_verbatim_quote = 0
    structural_edges_provenance_only = 0
    structural_prov_breakdown: Counter[str] = Counter()
    edges_without_quote_or_provenance = 0
    adverse_inversions: list[dict[str, str]] = []
    unverified_page_structure_edges = 0

    for r in rels:
        sig = (
            str(r.get("rel_type") or ""),
            _rel_endpoint_label(r, "src", ek),
            _rel_endpoint_label(r, "dst", ek),
        )
        if not _is_signature_allowed(*sig, allowed):
            schema_violation_counts[sig] += 1
        props = r.get("props") or {}
        q = str(props.get("quote") or "").strip()
        uid = str(props.get("unit_id") or "").strip()
        prov = str(props.get("provenance") or "").strip()
        if q and uid and uid in tu and _norm(q) in _norm(tu[uid].get("clean_text")):
            edges_with_verbatim_quote += 1
        elif prov:
            structural_edges_provenance_only += 1
            structural_prov_breakdown[prov] += 1
            if prov in {"page_structure", "page_context_bridge"}:
                spid = props.get("source_page_id")
                if not spid or not uid or not uid.startswith(f"u:{spid}:"):
                    unverified_page_structure_edges += 1
        else:
            edges_without_quote_or_provenance += 1

        if sig[0] == "THICH_HOP_VOI" and sig[2] == "DieuKienMoiTruong":
            dst_low = str(r.get("dst_name") or "").lower()
            qual = str(props.get("qualifier_text") or "")
            txt = f"{q} {qual}".strip()
            if (
                any(kw in dst_low for kw in _ADVERSE_CONDITION_KEYWORDS)
                and txt
                and _ADVERSE_NEG_RE.search(txt)
                and not _ADVERSE_POS_RE.search(txt)
            ):
                adverse_inversions.append({
                    "src": str(r.get("src_name") or r.get("src_key")),
                    "dst": str(r.get("dst_name") or r.get("dst_key")),
                    "quote": q[:160],
                })

    unconverted_or_raw_with_canonical_unit = sum(
        1
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and str(f.get("unit_conversion_status") or "") not in {"canonical", "assumed_canonical", ""}
        and bool(str(f.get("canonical_unit") or "").strip())
    )

    unmarked_relative_observations = sum(
        1
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and str(f.get("comparison_type") or "absolute") == "absolute"
        and not _NEGATIVE_ABS_THRESHOLD_RE.match(str(f.get("raw_value") or "").strip())
        and _RELATIVE_VALUE_RE.search(str(f.get("raw_value") or ""))
    )

    source_quarantined_count = sum(1 for f in facts if f.get("source_quarantined"))
    ocr_temp_suspect_count = sum(1 for f in facts if f.get("ocr_temp_suspect"))

    # 5. Strict Waiver Gate Verification
    def _is_waiver_verified_in_index(code: str, pid: int | None, fid: str) -> bool:
        if code == "OCR_TEMPERATURE_ARTIFACT":
            if fid and fid in fk:
                f_obj = fk[fid]
                if f_obj.get("ocr_temp_suspect"):
                    return True
                f_max = f_obj.get("gia_tri_max")
                f_min = f_obj.get("gia_tri_min")
                return (f_max is None or float(f_max) <= 50.0) and (f_min is None or float(f_min) <= 50.0)
            if pid is not None:
                return any(bool(f.get("ocr_temp_suspect")) for f in facts_by_pid.get(pid, []))
            return False
        if pid is None:
            return False
        p_facts = facts_by_pid.get(pid, [])
        if p_facts and not all(bool(f.get("source_quarantined")) for f in p_facts):
            return False
        forbid = default_forbidden_by_pid.get(pid, set())
        if forbid:
            for e in entities:
                if _entity_label(e) in {"GiongCay", "CayTrong"}:
                    ek_low = str(e.get("entity_key") or "").lower()
                    pid_match = (
                        (pid == 245 and "mia_vn08_270" in ek_low)
                        or (pid == 331 and "chuoi_sap" in ek_low)
                        or (pid == 382 and "oi_ruot_do" in ek_low)
                    )
                    if pid_match:
                        aliases_norm = {norm_vi_key(a) for a in (e.get("cach_goi") or [])}
                        if aliases_norm & forbid:
                            return False
        return not (
            pid == 382
            and any(
                r.get("rel_type") == "CO_XUAT_XU_TU"
                and r.get("src_key") == "variety:oi:oi_ruot_do"
                and r.get("dst_key") == "diadanh:dai_loan"
                for r in rels
            )
        )

    unwaived_tier3 = 0
    tier3_total = 0
    tier3_quarantined_waived = 0
    rejected_waivers: list[dict[str, Any]] = []
    if triage_path and triage_path.exists():
        tdata = json.loads(triage_path.read_text(encoding="utf-8"))
        t3_list = tdata.get("tier3_blocking") or []
        tier3_total = len(t3_list)
        for item in t3_list:
            code = str(item.get("code") or "")
            pid = int(item["page_id"]) if item.get("page_id") is not None else None
            fid = str(item.get("fact_id") or "")
            has_waiver = (code, pid, fid) in waived_t3_keys or (code, pid, "") in waived_t3_keys
            if has_waiver:
                if _is_waiver_verified_in_index(code, pid, fid):
                    tier3_quarantined_waived += 1
                    continue
                rejected_waivers.append({"code": code, "page_id": pid, "fact_id": fid})
            unwaived_tier3 += 1

    # 6. Flat JSONL Connectivity (LCC)
    flat_lcc, flat_total, flat_lcc_ratio, flat_disconnected = _compute_flat_lcc(entities, rels, facts, include_facts=True)
    rel_only_lcc, _, rel_only_ratio, _ = _compute_flat_lcc(entities, rels, facts, include_facts=False)

    crops_with_nhom = {
        r["dst_key"]
        for r in rels
        if r.get("rel_type") == "BAO_GOM"
        and _rel_endpoint_label(r, "src", ek) == "NhomCay"
        and _rel_endpoint_label(r, "dst", ek) == "CayTrong"
    }
    crops_missing_nhom = [
        str(e.get("ten") or e.get("entity_key"))
        for e in entities
        if _entity_label(e) == "CayTrong" and e.get("entity_key") not in crops_with_nhom
    ]
    taxon_adj: dict[str, set[str]] = defaultdict(set)
    for r in rels:
        if (
            r.get("rel_type") == "BAO_GOM"
            and _rel_endpoint_label(r, "src", ek) == "PhanLoaiSinhHoc"
            and _rel_endpoint_label(r, "dst", ek) == "PhanLoaiSinhHoc"
        ):
            taxon_adj[str(r.get("dst_key") or "")].add(str(r.get("src_key") or ""))
    taxon_roots: list[str] = []
    for tkey in (
        str(e.get("entity_key") or "")
        for e in entities
        if _entity_label(e) == "PhanLoaiSinhHoc"
        and e.get("entity_key") not in {"taxon:plantae", "taxon:fungi", "taxon:animalia", "taxon:bacteria"}
    ):
        cur_t = tkey
        seen_tr: set[str] = set()
        found_top = False
        while cur_t and cur_t not in seen_tr:
            seen_tr.add(cur_t)
            if cur_t in {"taxon:plantae", "taxon:fungi", "taxon:animalia", "taxon:bacteria"} or cur_t.startswith(("taxon:bo:", "taxon:gioi:")):
                found_top = True
                break
            parents_t = sorted(taxon_adj.get(cur_t) or ())
            if not parents_t:
                break
            cur_t = parents_t[0]
        if not found_top and not taxon_adj.get(tkey):
            taxon_roots.append(tkey)
    saubenh_cross_pathogen_aliases = []
    element_oxide_cross_aliases = []
    for e in entities:
        lbl = _entity_label(e)
        ten_n = _norm(e.get("ten"))
        aliases_n = [_norm(a) for a in (e.get("aliases") or [])]
        if lbl == "SauBenh":
            for a_n in aliases_n:
                if any(g in ten_n for g in ("sphaerotheca", "alternaria", "cercospora", "ralstonia", "bacillus")) and any(
                    g in a_n for g in ("sphaerotheca", "alternaria", "cercospora", "ralstonia", "bacillus")
                ):
                    t_g = next((g for g in ("sphaerotheca", "alternaria", "cercospora", "ralstonia", "bacillus") if g in ten_n), "")
                    a_g = next((g for g in ("sphaerotheca", "alternaria", "cercospora", "ralstonia", "bacillus") if g in a_n), "")
                    if t_g and a_g and t_g != a_g:
                        saubenh_cross_pathogen_aliases.append(f"{e.get('ten')}<-{a_n}")
        elif lbl == "HoatChatDuongChat" and (
            (ten_n in {"kali", "k2o"} and any(x in aliases_n for x in ("k2o", "kali")) and "k2o" != ten_n)
            or (ten_n in {"lan", "p2o5"} and any(x in aliases_n for x in ("p2o5", "lan")) and "p2o5" != ten_n)
        ):
            element_oxide_cross_aliases.append(f"{e.get('ten')}:{aliases_n[:4]}")
    rainfall_cm_errors = sum(
        1
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and "mua" in _norm(f.get("trait_name"))
        and str(f.get("canonical_unit") or "").lower() == "cm"
    )
    brix_percent_errors = sum(
        1
        for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and "brix" in _norm(f.get("trait_name"))
        and str(f.get("canonical_unit") or "") == "%"
    )
    _expanded_ocr_re = re.compile(
        r"\b\d+(?:\s*[-–]\s*\d+)?\s*[0oO]\s*[Cc]\b|\b(?:1[4-9]0|[2-4]\d0|[4-9]0)\s*C\b",
        re.IGNORECASE,
    )
    community_0oc_leaks = sum(
        1
        for cm in communities
        if _expanded_ocr_re.search(str(cm.get("tom_tat") or ""))
        or _expanded_ocr_re.search(str(cm.get("tieu_de") or ""))
        or any(_expanded_ocr_re.search(str(d)) for d in (cm.get("diem_noi_bat") or []))
    )

    q_pids_cfg = {int(p) for p in (cur.get("quarantined_pages") or cur.get("quarantined_infobox_pages") or {245, 331, 382, 863, 864})}
    q_only_entity_keys = {
        "crop:mu_tat_trang:sinapis",
        "crop:cai_camelina:camelina",
        "variety:mia:mia_vn08_270",
        "variety:chuoi:chuoi_sap",
        "variety:oi:oi_ruot_do",
    }
    quarantined_community_leaks = sum(
        1
        for cm in communities
        if "mù tạt trắng" in _norm(str(cm.get("tieu_de") or ""))
        or "mù tạt trắng" in _norm(str(cm.get("tom_tat") or ""))
        or any("mù tạt trắng" in _norm(str(x)) for x in (cm.get("target_entities") or []))
    )
    unlabelled_banned_bvtv_facts = 0
    for f in facts:
        if f.get("fact_type") not in {"HuongDanDacTri", "BuocCanhTac"}:
            continue
        if f.get("source_quarantined"):
            continue
        if assess_pesticide_regulatory_status(f)["regulatory_status"] == "banned_or_withdrawn_vn" and f.get("regulatory_status") != "banned_or_withdrawn_vn":
            unlabelled_banned_bvtv_facts += 1
    quarantined_edges_missing_flag = 0
    ungrounded_page_context_bridge_edges = 0
    doi_chung_voi_edge_count = 0
    for r in rels:
        rp = r.get("props") or {}
        rt_r = str(r.get("rel_type") or "")
        if rt_r == "DOI_CHUNG_VOI":
            doi_chung_voi_edge_count += 1
        if rp.get("provenance") == "page_context_bridge" and not str(rp.get("quote") or "").strip():
            ungrounded_page_context_bridge_edges += 1
        spid_r = rp.get("source_page_id")
        uid_r = str(rp.get("unit_id") or "")
        u_pid_r = int(uid_r.split(":")[1]) if uid_r.startswith("u:") and uid_r.split(":")[1].isdigit() else None
        touches_q_key = (str(r.get("src_key") or "") in q_only_entity_keys) or (str(r.get("dst_key") or "") in q_only_entity_keys)
        if (touches_q_key or spid_r in q_pids_cfg or u_pid_r in q_pids_cfg) and not rp.get("source_quarantined"):
            quarantined_edges_missing_flag += 1
    rel_obs_total = sum(
        1 for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang" and str(f.get("comparison_type") or "").startswith("relative")
    )
    rel_obs_with_baseline = sum(
        1 for f in facts
        if f.get("fact_type") == "QuanSatTinhTrang"
        and str(f.get("comparison_type") or "").startswith("relative")
        and bool(str(f.get("baseline_subject_name") or "").strip())
    )

    return {
        "index_dir": str(index_dir),
        "schema_version": schema_ver,
        "community_0oc_leaks": community_0oc_leaks,
        "counts": {
            "entities": len(entities),
            "facts": len(facts),
            "relationships": len(rels),
            "text_units": len(text_units),
            "communities": len(communities),
        },
        "structural": {
            "dup_entity_keys": dup_entity_keys,
            "dup_fact_ids": dup_fact_ids,
            "dup_relationships": dup_relationships,
            "dangling_rel_endpoints": dangling_rel_endpoints,
            "self_loops": self_loops,
            "facts_missing_subject": facts_missing_subject,
            "facts_missing_evidence": facts_missing_evidence,
            "fact_quotes_not_in_unit": fact_quotes_not_in_unit,
            "rel_quotes_not_in_unit": rel_quotes_not_in_unit,
            "obs_min_gt_max": obs_min_gt_max,
        },
        "taxonomy": {
            "taxon_rank_violations": taxon_rank_violations,
            "taxon_rank_violation_samples": taxon_rank_violation_samples[:20],
            "subtribe_rank_violations": len(subtribe_samples),
            "subtribe_samples": subtribe_samples,
            "taxa_with_multiple_parents": taxa_with_multiple_parents,
            "redundant_plantae_links": redundant_plantae_links,
            "plantae_children_count": plantae_children_count,
            "non_bo_plantae_children": non_bo_plantae_children,
        },
        "entities": {
            "same_label_duplicate_names": len(same_label_dup_list),
            "same_label_duplicate_samples": same_label_dup_list[:20],
            "near_duplicate_same_label": len(near_dup_list),
            "near_duplicate_samples": near_dup_list[:20],
            "cross_label_collisions": len(cross_label_list),
            "cross_label_collision_samples": cross_label_list[:20],
            "crops_non_crop_concepts": len(crops_non_crop_concepts),
            "crops_non_crop_samples": crops_non_crop_concepts,
            "crops_untranslated_english_ten": len(crops_untranslated_english_ten),
            "crops_untranslated_samples": crops_untranslated_english_ten,
            "subgroups_matching_crop_names": len(subgroups_matching_crop_names_list),
            "subgroups_matching_crop_samples": subgroups_matching_crop_names_list,
            "nhom_cay_count": nhom_cay_count,
            "nhom_cay_excess_over_14": max(0, nhom_cay_count - 14),
            "quant_facts_trait_family_coverage": quant_family_cov,
        },
        "schema_and_grounding": {
            "schema_violations": sum(schema_violation_counts.values()),
            "schema_violation_breakdown": {
                f"{k[0]}:{k[1]}->{k[2]}": v for k, v in schema_violation_counts.most_common(20)
            },
            "edges_with_verbatim_quote": edges_with_verbatim_quote,
            "structural_edges_provenance_only": structural_edges_provenance_only,
            "structural_provenance_breakdown": dict(sorted(structural_prov_breakdown.items())),
            "edges_missing_both_quote_and_provenance": edges_without_quote_or_provenance,
            "edges_without_quote_or_provenance": edges_without_quote_or_provenance,
            "unverified_page_structure_edges": unverified_page_structure_edges,
            "adverse_thich_hop_voi_inversions": len(adverse_inversions),
            "adverse_thich_hop_voi_samples": adverse_inversions[:20],
            "unconverted_or_raw_with_canonical_unit": unconverted_or_raw_with_canonical_unit,
            "unmarked_relative_observations": unmarked_relative_observations,
            "source_quarantined_count": source_quarantined_count,
            "ocr_temp_suspect_count": ocr_temp_suspect_count,
        },
        "connectivity": {
            "flat_domain_entities_excl_plantae": flat_total,
            "flat_lcc_nodes_excl_plantae": flat_lcc,
            "flat_lcc_ratio_excl_plantae": flat_lcc_ratio,
            "flat_disconnected_entities": flat_disconnected,
            "flat_rel_only_lcc_ratio_excl_plantae": rel_only_ratio,
            "flat_rel_only_lcc_nodes_excl_plantae": rel_only_lcc,
        },
        "gates": {
            "tier3_total": tier3_total,
            "tier3_quarantined_waived": tier3_quarantined_waived,
            "unwaived_tier3_blocking": unwaived_tier3,
            "rejected_waivers": rejected_waivers,
        },
        "v55_deep_checks": {
            "crops_missing_nhom_cay": len(crops_missing_nhom),
            "crops_missing_nhom_samples": crops_missing_nhom[:15],
            "orphan_taxa_count": len(taxon_roots),
            "orphan_taxa_samples": taxon_roots[:15],
            "saubenh_cross_pathogen_aliases": len(saubenh_cross_pathogen_aliases),
            "element_oxide_cross_aliases": len(element_oxide_cross_aliases),
            "rainfall_cm_errors": rainfall_cm_errors,
            "brix_percent_errors": brix_percent_errors,
            "community_0oc_leaks": community_0oc_leaks,
        },
        "v56_deep_checks": {
            "community_0oc_leaks": community_0oc_leaks,
            "quarantined_community_leaks": quarantined_community_leaks,
            "unlabelled_banned_bvtv_facts": unlabelled_banned_bvtv_facts,
            "quarantined_edges_missing_flag": quarantined_edges_missing_flag,
            "ungrounded_page_context_bridge_edges": ungrounded_page_context_bridge_edges,
            "relative_obs_total": rel_obs_total,
            "relative_obs_with_baseline": rel_obs_with_baseline,
            "doi_chung_voi_edge_count": doi_chung_voi_edge_count,
        },
        "v57_deep_checks": {
            "remaining_nhiem_edges": sum(1 for r in rels if r.get("rel_type") == "NHIEM"),
            "entity_0oc_leaks": sum(
                1 for e in entities if re.search(r"\b\d+\s*(?:-\s*\d+\s*)?[0oO]\s*[Cc]\b", str(e.get("ten") or ""))
            ),
            "bad_saubenh_self_disease_origin": sum(
                1
                for r in rels
                if r.get("rel_type") == "CO_NGUON_GOC_TU"
                and (r.get("src_key"), r.get("dst_key"))
                in {
                    ("saubenh:benh_thoi_nhun", "saubenh:benh_kho_van"),
                    ("saubenh:benh_dom_nau_la", "saubenh:benh_dom_la"),
                }
            ),
            "inverted_phytophthora_name": sum(
                1 for e in entities if str(e.get("ten") or "").strip() == "nấm oomycete infestans Phytophthora"
            ),
            "unmerged_dau_do_center_dups": sum(
                1
                for e in entities
                if _entity_label(e) == "TacGiaDonVi"
                and "đậu đỗ" in str(e.get("ten") or "").lower()
                and "bộ môn" not in str(e.get("ten") or "").lower()
                and str(e.get("entity_key") or "") != "tacgiadonvi:trung_tam_nghien_cuu_va_phat_trien_dau_do"
            ),
            "ambiguous_robusta_subgroups": sum(
                1 for e in entities if _entity_label(e) == "PhanNhomGiong" and str(e.get("ten") or "").strip() == "Robusta"
            ),
            "plant_age_in_dkmt": sum(
                1
                for e in entities
                if _entity_label(e) == "DieuKienMoiTruong"
                and re.search(r"\b(?:năm\s+tuổi|tháng\s+tuổi)\b", str(e.get("ten") or ""), re.IGNORECASE)
            ),
            "untyped_lien_quan_den": sum(
                1
                for r in rels
                if r.get("rel_type") == "LIEN_QUAN_DEN" and not (r.get("props") or {}).get("relation_subtype")
            ),
        },
    }


def run_audit(
    index_dir: Path | str,
    triage_path: Path | str | None = None,
    waiver_path: Path | str | None = None,
    schema_version: str | None = None,
) -> dict[str, Any]:
    """Alias tiện ích cho audit_index_dir."""
    return audit_index_dir(
        Path(index_dir),
        triage_path=Path(triage_path) if triage_path else None,
        waivers_path=Path(waiver_path) if waiver_path else None,
        schema_version=schema_version,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kiểm toán toàn diện GraphRAG Index WikiCrop-KG")
    parser.add_argument("--index-dir", default="data/graphrag_index_v54")
    parser.add_argument("--triage", default="data/runs/triage_report_v54.json")
    parser.add_argument("--waivers", default="data/curation/triage_waivers_v54.json")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)

    waivers_p = None if str(args.waivers).strip().lower() in {"", "none", "null"} else Path(args.waivers)
    try:
        rep = audit_index_dir(
            Path(args.index_dir),
            triage_path=Path(args.triage) if args.triage else None,
            waivers_path=waivers_p,
        )
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
