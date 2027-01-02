"""WikiCrop-KG v6.0 — Neo4j 5 Multi-Label loader compatible with `Neo4jExplorer` & Web App."""

from __future__ import annotations

import json
import logging
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from neo4j import GraphDatabase
from neo4j.exceptions import DriverError, Neo4jError

from wikicrop_kg.config import settings
from wikicrop_kg.core.contracts_v7 import classify_coverage_status
from wikicrop_kg.graph.cdc_sync import apply_cdc_sync_v60
from wikicrop_kg.graph.neo4j_loader import (
    _DU_KIEN_SUBLABELS,
    _KHAI_NIEM_SUBLABELS,
    _sanitize_neo4j_props,
)

_logger = logging.getLogger(__name__)
_SAFE_REL_RE = re.compile(r"^[A-Z][A-Z0-9_]+$")
_SAFE_LABEL_RE = re.compile(r"^[A-Z][A-Za-z0-9]+$")

_ENTITY_LABEL_MAP: dict[str, tuple[str, str]] = {
    "NhomCay": ("ThucTheCayTrong:NhomCay", "key"),
    "PhanNhomGiong": ("ThucTheCayTrong:PhanNhomGiong", "key"),
    "PhanLoaiSinhHoc": ("ThucTheCayTrong:PhanLoaiSinhHoc", "taxon_key"),
    "CayTrong": ("ThucTheCayTrong:CayTrong", "crop_key"),
    "GiongCay": ("ThucTheCayTrong:GiongCay", "variety_key"),
}


_KINGDOM_NAMES = frozenset({"plantae", "animalia", "fungi", "bacteria", "chromista"})
_INSECT_ORDERS = frozenset({"lepidoptera", "hemiptera", "coleoptera", "diptera", "thysanoptera", "orthoptera", "hymenoptera", "homoptera"})
_CLASSIC_FAMILIES = frozenset({"gramineae", "leguminosae", "compositae", "palmae", "umbelliferae", "cruciferae", "labiatae", "guttiferae"})
_CLASS_NAMES = frozenset({"monocots", "eudicots", "dicotyledonae", "monocotyledonae", "magnoliopsida", "liliopsida"})


def infer_taxon_rank(
    ten: str,
    *,
    parents: list[str] | None = None,
    children: list[str] | None = None,
) -> str:
    """Suy luận cấp bậc phân loại học (ICN/ICZN) chuẩn từ tên khoa học và ngữ cảnh cây cha/con."""
    raw = (ten or "").strip()
    if not raw:
        return ""
    low = raw.lower()
    if low in _KINGDOM_NAMES or low.startswith("giới "):
        return "gioi"
    if low.startswith("bộ ") or low in _INSECT_ORDERS or low.endswith("ales"):
        return "bo"
    if low.startswith("họ ") or low in _CLASSIC_FAMILIES or low.endswith(("aceae", "idae")):
        return "ho"
    if low.endswith("phyta") or low.startswith("ngành "):
        return "nganh"
    if low in _CLASS_NAMES or low.startswith("lớp ") or low.endswith(("opsida", "phyceae")):
        return "lop"
    if low.startswith("chi "):
        return "chi"
    if low.endswith("oideae"):
        return "phan_ho"
    if low.endswith("inae"):
        return "phan_tong"
    if low.endswith("eae") and len(low) >= 6:
        return "tong"
    if (
        any(tok in low for tok in (" subsp.", " var.", " f."))
        or low.startswith(("var. ", "subsp. "))
        or re.fullmatch(r"[A-Z]\.\s*[a-z]\.\s*[a-z-]+", raw)
    ):
        return "duoi_loai"
    # Abbreviated genus without space (e.g., S.ajanhuiri, S.chaucha)
    if re.fullmatch(r"[A-Z]\.[a-z]{3,}", raw):
        return "loai"
    # Hybrid names with × (e.g., Citrus × sinensis, × Triticosecale, × Triticosecale semisecale)
    if raw.startswith(("× ", "x ")) or " × " in raw:
        core_toks = [t for t in raw.split() if t not in {"×", "x"}]
        if len(core_toks) >= 2 and core_toks[1][:1].islower():
            return "loai"
        if core_toks and core_toks[0][:1].isupper():
            return "chi"
    toks = raw.split()
    if (
        len(toks) >= 2
        and (toks[0][:1].isupper() or (len(toks[0]) == 2 and toks[0].endswith(".")))
        and re.fullmatch(r"[a-z][a-z-]*", toks[1].lower())
        and (toks[1][:1].islower() or (len(toks) >= 3 and toks[2].rstrip(".").isalpha()))
    ):
        return "loai"
    if len(toks) == 1 and toks[0][:1].isupper() and toks[0].isalpha():
        if parents and any(p.lower().endswith(("aceae", "oideae", "eae", "inae")) or p.lower() in _CLASSIC_FAMILIES for p in parents):
            return "chi"
        if children and any(len(c.split()) >= 2 and c.split()[1][:1].islower() for c in children):
            return "chi"
        return "chi"
    return ""


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _unit_page_id(uid: str) -> int | None:
    if uid.startswith("u:"):
        parts = uid.split(":")
        if len(parts) >= 2 and parts[1].isdigit():
            return int(parts[1])
    return None


def resolve_node_spec(sub_label: str) -> tuple[str, str]:
    """Map v6.0 `sub_label` / `label` -> `(cypher_label_expr, unique_key_field)` compatible with Neo4j v5.x constraints."""
    lbl = str(sub_label or "").strip()
    if lbl in _ENTITY_LABEL_MAP:
        return _ENTITY_LABEL_MAP[lbl]
    if lbl in _KHAI_NIEM_SUBLABELS:
        if not _SAFE_LABEL_RE.match(lbl):
            raise ValueError(f"Unsafe Neo4j concept label: {lbl}")
        return (f"KhaiNiemMien:{lbl}", "concept_key")
    if lbl in _DU_KIEN_SUBLABELS:
        if not _SAFE_LABEL_RE.match(lbl):
            raise ValueError(f"Unsafe Neo4j fact label: {lbl}")
        return (f"DuKienNongHoc:{lbl}", "fact_id")
    if lbl == "DoanVanBan":
        return ("DoanVanBan", "unit_id")
    if lbl == "CongDong":
        return ("CongDong", "community_key")
    if lbl == "TaiLieuNguon":
        return ("TaiLieuNguon", "page_id")
    if lbl == "PhienChay":
        return ("PhienChay", "run_id")
    raise ValueError(f"Unsupported v6.0 Neo4j node label: {lbl!r}")


def _load_embeddings(index_path: Path) -> tuple[dict[str, list[float]], dict[str, list[float]], int]:
    npz_path = index_path / "embeddings.npz"
    if not npz_path.is_file():
        return {}, {}, int(settings.embedding_dim)
    data = np.load(npz_path, allow_pickle=False)
    unit_ids = [str(x) for x in data["unit_ids"].tolist()] if "unit_ids" in data else []
    unit_mat = (
        np.asarray(data["unit_embeddings"], dtype=np.float32)
        if "unit_embeddings" in data
        else np.zeros((0, 384), dtype=np.float32)
    )
    comm_keys = [str(x) for x in data["community_keys"].tolist()] if "community_keys" in data else []
    comm_mat = (
        np.asarray(data["community_embeddings"], dtype=np.float32)
        if "community_embeddings" in data
        else np.zeros((0, unit_mat.shape[1] if unit_mat.ndim == 2 else 384), dtype=np.float32)
    )

    dim = int(unit_mat.shape[1]) if unit_mat.ndim == 2 and unit_mat.shape[0] > 0 else int(settings.embedding_dim)
    u_map = {uid: vec.tolist() for uid, vec in zip(unit_ids, unit_mat, strict=False)}
    c_map = {ck: vec.tolist() for ck, vec in zip(comm_keys, comm_mat, strict=False)}
    return u_map, c_map, dim


def build_neo4j_load_plan_v60(
    index_dir: Path | str,
    *,
    stage1_dir: Path | str | None = "data/stage1_v60",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Convert `data/graphrag_index_v60/` + optional `stage1_v60/pages.jsonl` + `embeddings.npz` into batched Neo4j rows."""
    idx_path = Path(index_dir)
    manifest_path = idx_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    eff_run_id = str(run_id or manifest.get("run_id") or "wikicrop-run-v6.0")
    schema_version = str(manifest.get("schema_version") or "wikicrop-v6.0-graphrag")
    emb_meta = manifest.get("embeddings") or {}

    unit_emb, comm_emb, emb_dim = _load_embeddings(idx_path)

    # Read rich page metadata from stage1_v60/pages.jsonl if available
    pages_meta_by_id: dict[int, dict[str, Any]] = {}
    if stage1_dir is not None:
        s1_pages_path = Path(stage1_dir) / "pages.jsonl"
        for prow in _read_jsonl(s1_pages_path):
            pid = prow.get("page_id")
            if pid is None:
                continue
            pages_meta_by_id[int(pid)] = {
                "page_id": int(pid),
                "title": str(prow.get("title") or ""),
                "title_db": str(prow.get("title_db") or ""),
                "page_type": str(prow.get("page_type") or ""),
                "infobox_type": str(prow.get("infobox_type") or ""),
                "entity_scope": str(prow.get("entity_scope") or ""),
                "categories": [str(c) for c in (prow.get("categories") or [])],
                "source_quarantined": bool(prow.get("source_quarantined")) and not bool(prow.get("source_fixed_flag")),
                "schema_version": schema_version,
            }

    raw_entities = _read_jsonl(idx_path / "entities.jsonl")
    raw_facts = _read_jsonl(idx_path / "facts.jsonl")
    raw_rels = _read_jsonl(idx_path / "relationships.jsonl")
    raw_units = _read_jsonl(idx_path / "text_units.jsonl")
    raw_comms = _read_jsonl(idx_path / "communities.jsonl")

    main_page_ids: set[int] = {
        pid
        for pid, pmeta in pages_meta_by_id.items()
        if str(pmeta.get("page_type") or "") == "main_page"
    }
    for urow in raw_units:
        upid = urow.get("page_id")
        if upid is not None and str(urow.get("page_type") or "") == "main_page":
            main_page_ids.add(int(upid))

    # Fallback counts for indexes built before v7 coverage metadata existed
    rel_degree_by_key: dict[str, int] = defaultdict(int)
    for rrow in raw_rels:
        sk = str(rrow.get("src_key") or "").strip()
        dk = str(rrow.get("dst_key") or "").strip()
        if sk:
            rel_degree_by_key[sk] += 1
        if dk:
            rel_degree_by_key[dk] += 1
    fact_count_by_key: dict[str, int] = defaultdict(int)
    for frow in raw_facts:
        participating_keys: set[str] = set()
        for sk_field in ("subject_key", "trait_key", "stage_key", "part_key"):
            val = str(frow.get(sk_field) or "").strip()
            if val:
                participating_keys.add(val)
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
            for val in frow.get(lk_field) or []:
                vs = str(val or "").strip()
                if vs:
                    participating_keys.add(vs)
        for pk in participating_keys:
            fact_count_by_key[pk] += 1

    key_to_spec: dict[str, tuple[str, str]] = {}
    entities_by_spec: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in raw_entities:
        ekey = str(row.get("entity_key") or "").strip()
        if not ekey:
            continue
        sub_lbl = str(row.get("sub_label") or row.get("label") or "").strip()
        label_expr, key_field = resolve_node_spec(sub_lbl)
        extra_props: dict[str, Any] = {}
        if sub_lbl == "PhanLoaiSinhHoc" and not str(row.get("rank") or "").strip():
            inferred_r = infer_taxon_rank(str(row.get("ten") or ekey))
            if inferred_r:
                extra_props["rank"] = inferred_r
        has_page = bool(row.get("has_dedicated_page"))
        fc = int(row["fact_count"]) if row.get("fact_count") is not None else int(fact_count_by_key.get(ekey, 0))
        deg = int(row["degree"]) if row.get("degree") is not None else int(rel_degree_by_key.get(ekey, 0))
        cov_status = str(
            row.get("coverage_status")
            or classify_coverage_status(has_dedicated_page=has_page, fact_count=fc, degree=deg)
        )
        cov_props: dict[str, Any] = {
            "fact_count": fc,
            "degree": deg,
            "coverage_status": cov_status,
        }
        if label_expr.startswith("ThucTheCayTrong") or "has_dedicated_page" in row:
            cov_props["has_dedicated_page"] = has_page
            cov_props["dedicated_page_id"] = row.get("dedicated_page_id")
            cov_props["dedicated_page_type"] = str(row.get("dedicated_page_type") or "")
        props = _sanitize_neo4j_props({
            **row,
            **extra_props,
            **cov_props,
            key_field: ekey,
            "key": ekey,
            "entity_key": ekey,
            "ten": str(row.get("ten") or ekey),
            "aliases": list(row.get("aliases") or []),
            "cach_goi": list(row.get("cach_goi") or []),
        })
        key_to_spec[ekey] = (label_expr, key_field)
        entities_by_spec.setdefault((label_expr, key_field), []).append(props)

    facts_by_label: dict[str, list[dict[str, Any]]] = {}
    fact_pages: dict[int, list[dict[str, Any]]] = {}
    for row in raw_facts:
        fid = str(row.get("fact_id") or "").strip()
        if not fid:
            continue
        ftype = str(row.get("fact_type") or "QuanSatTinhTrang").strip()
        label_expr, key_field = resolve_node_spec(ftype)
        props = _sanitize_neo4j_props({
            **row,
            "fact_id": fid,
        })
        key_to_spec[fid] = (label_expr, key_field)
        facts_by_label.setdefault(label_expr, []).append(props)
        pid = row.get("page_id")
        if pid is not None:
            fact_pages.setdefault(int(pid), []).append(row)

    page_ids_seen: set[int] = set(pages_meta_by_id.keys())
    units_by_page: dict[int, list[tuple[int, str]]] = defaultdict(list)
    unit_rows: list[dict[str, Any]] = []
    for row in raw_units:
        uid = str(row.get("unit_id") or "").strip()
        if not uid:
            continue
        pid = row.get("page_id")
        if pid is not None:
            pid_int = int(pid)
            page_ids_seen.add(pid_int)
            units_by_page[pid_int].append((int(row.get("order_index") or 0), uid))
        clean_row = {k: v for k, v in row.items() if k != "raw_wikitext"}
        pid_meta = pages_meta_by_id.get(int(pid)) if pid is not None else None
        u_page_type = str(clean_row.get("page_type") or (pid_meta or {}).get("page_type") or "")
        u_entity_scope = str(clean_row.get("entity_scope") or (pid_meta or {}).get("entity_scope") or "")
        u_is_ref = bool(
            clean_row.get("is_reference_section") or clean_row.get("chunk_kind") == "reference_section"
        )
        u_excl = bool(
            clean_row.get("exclude_from_retrieval")
            or u_is_ref
            or u_page_type in {"main_page", "redirect", "junk"}
        )
        clean_row["page_type"] = u_page_type
        if u_entity_scope:
            clean_row["entity_scope"] = u_entity_scope
        clean_row["is_reference_section"] = u_is_ref
        clean_row["source_quarantined"] = bool(clean_row.get("source_quarantined")) or bool((pid_meta or {}).get("source_quarantined"))
        if clean_row["source_quarantined"]:
            u_excl = True
        clean_row["exclude_from_retrieval"] = u_excl
        # Compatibility alias for Neo4jExplorer queries using `section_path` / `unit_index`
        if "heading_path" in clean_row and "section_path" not in clean_row:
            clean_row["section_path"] = clean_row["heading_path"]
        if "order_index" in clean_row and "unit_index" not in clean_row:
            clean_row["unit_index"] = clean_row["order_index"]
        if uid in unit_emb:
            clean_row["embedding"] = unit_emb[uid]
        unit_rows.append(_sanitize_neo4j_props(clean_row))
        key_to_spec[uid] = ("DoanVanBan", "unit_id")

    unit_q_flags_by_page: dict[int, list[bool]] = defaultdict(list)
    for urow in unit_rows:
        upid = urow.get("page_id")
        if upid is not None:
            unit_q_flags_by_page[int(upid)].append(bool(urow.get("source_quarantined")))
    fact_q_flags_by_page: dict[int, list[bool]] = defaultdict(list)
    for pid_i, flist in fact_pages.items():
        for frow in flist:
            fact_q_flags_by_page[pid_i].append(bool(frow.get("source_quarantined")))

    page_rows: list[dict[str, Any]] = []
    for pid in sorted(page_ids_seen):
        if not (units_by_page.get(pid) or fact_pages.get(pid)):
            continue
        pmeta = dict(pages_meta_by_id.get(pid) or {"page_id": pid, "title": "", "schema_version": schema_version})
        u_flags = unit_q_flags_by_page.get(pid)
        f_flags = fact_q_flags_by_page.get(pid)
        is_q = bool(pmeta.get("source_quarantined"))
        if not is_q and ((u_flags and all(u_flags)) or (not u_flags and f_flags and all(f_flags))):
            is_q = True
        pmeta["source_quarantined"] = is_q
        page_rows.append(_sanitize_neo4j_props(pmeta))
    active_page_ids = {int(p["page_id"]) for p in page_rows}

    comm_rows: list[dict[str, Any]] = []
    for row in raw_comms:
        ck = str(row.get("community_key") or "").strip()
        if not ck:
            continue
        c_copy = dict(row)
        c_copy["ten"] = str(row.get("ten") or row.get("tieu_de") or "")
        c_copy.setdefault("member_count", len(row.get("member_keys") or []))
        if ck in comm_emb:
            c_copy["embedding"] = comm_emb[ck]
        comm_rows.append(_sanitize_neo4j_props(c_copy))
        key_to_spec[ck] = ("CongDong", "community_key")

    emb_backend = str(emb_meta.get("backend") or ("transformers:intfloat/multilingual-e5-small" if unit_emb else "none"))
    emb_model = emb_backend.split(":", 1)[1] if ":" in emb_backend else emb_backend
    run_rows = [
        _sanitize_neo4j_props({
            "run_id": eff_run_id,
            "schema_version": schema_version,
            "status": "loading",
            "block_count": int((manifest.get("PhienChay") or {}).get("block_count") or 0),
            "embedding_backend": emb_backend,
            "embedding_model": emb_model,
            "embedding_dim": emb_dim,
            "loaded_at": time.time(),
        })
    ]

    grouped_edges: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    edge_dedup: set[tuple[str, str, str]] = set()
    skipped_edges = 0

    def _queue_edge(
        rtype: str,
        src_spec: tuple[str, str],
        src_key: Any,
        dst_spec: tuple[str, str],
        dst_key: Any,
        props: dict[str, Any] | None = None,
    ) -> None:
        if not _SAFE_REL_RE.match(rtype):
            raise ValueError(f"Unsafe Cypher relationship type: {rtype}")
        dk = (rtype, str(src_key), str(dst_key))
        if dk in edge_dedup:
            return
        edge_dedup.add(dk)
        sig = (rtype, src_spec[0], src_spec[1], dst_spec[0], dst_spec[1])
        grouped_edges.setdefault(sig, []).append({
            "s": src_key,
            "d": dst_key,
            "props": _sanitize_neo4j_props(props or {}),
        })

    # 1. Domain relationships + MO_TA_TRONG provenance
    for rel in raw_rels:
        rtype = str(rel.get("rel_type") or "").strip()
        sk = str(rel.get("src_key") or "").strip()
        dk = str(rel.get("dst_key") or "").strip()
        if not rtype or not sk or not dk:
            skipped_edges += 1
            continue
        s_spec = key_to_spec.get(sk)
        d_spec = key_to_spec.get(dk)
        if s_spec is None and rel.get("src_label"):
            s_spec = resolve_node_spec(str(rel["src_label"]))
        if d_spec is None and rel.get("dst_label"):
            d_spec = resolve_node_spec(str(rel["dst_label"]))
        if s_spec is None or d_spec is None:
            skipped_edges += 1
            continue
        nested_props = rel.get("props") if isinstance(rel.get("props"), dict) else {}
        props = {
            k: v
            for k, v in {**nested_props, **rel}.items()
            if k not in {"rel_type", "src_key", "dst_key", "src_label", "dst_label", "props"} and v not in ("", None)
        }
        _queue_edge(rtype, s_spec, sk, d_spec, dk, props)
        r_pid = _unit_page_id(str(rel.get("unit_id") or ""))
        if r_pid is not None and r_pid in active_page_ids and r_pid not in main_page_ids:
            if sk in key_to_spec:
                _queue_edge("MO_TA_TRONG", s_spec, sk, ("TaiLieuNguon", "page_id"), r_pid)
            if dk in key_to_spec and d_spec[0].startswith("ThucTheCayTrong"):
                _queue_edge("MO_TA_TRONG", d_spec, dk, ("TaiLieuNguon", "page_id"), r_pid)

    # 2. TaiLieuNguon -[:CO_DOAN_VAN]-> DoanVanBan & DOAN_TIEP_THEO chain
    for pid_int, u_list in units_by_page.items():
        u_list_sorted = sorted(u_list, key=lambda x: (x[0], x[1]))
        prev_uid: str | None = None
        for _ord, uid in u_list_sorted:
            _queue_edge("CO_DOAN_VAN", ("TaiLieuNguon", "page_id"), pid_int, ("DoanVanBan", "unit_id"), uid)
            if prev_uid is not None:
                _queue_edge("DOAN_TIEP_THEO", ("DoanVanBan", "unit_id"), prev_uid, ("DoanVanBan", "unit_id"), uid)
            prev_uid = uid

    # 3. Fact structural links expected by Neo4jExplorer & Web App
    for row in raw_facts:
        fid = str(row.get("fact_id") or "").strip()
        if not fid or fid not in key_to_spec:
            continue
        f_spec = key_to_spec[fid]
        ftype = str(row.get("fact_type") or "").strip()
        subj_key = str(row.get("subject_key") or "").strip()
        pid = row.get("page_id")

        if subj_key and subj_key in key_to_spec:
            s_spec = key_to_spec[subj_key]
            if ftype == "QuanSatTinhTrang":
                _queue_edge("CO_QUAN_SAT", s_spec, subj_key, f_spec, fid)
            elif ftype == "HuongDanDacTri":
                _queue_edge("CO_HUONG_DAN_DAC_TRI", s_spec, subj_key, f_spec, fid)
            elif ftype == "BuocCanhTac":
                _queue_edge("CO_BUOC_CANH_TAC", s_spec, subj_key, f_spec, fid)
            if pid is not None and int(pid) in active_page_ids and int(pid) not in main_page_ids:
                _queue_edge("MO_TA_TRONG", s_spec, subj_key, ("TaiLieuNguon", "page_id"), int(pid))

        trait_key = str(row.get("trait_key") or "").strip()
        if ftype == "QuanSatTinhTrang" and trait_key and trait_key in key_to_spec:
            _queue_edge("DO_TINH_TRANG", f_spec, fid, key_to_spec[trait_key], trait_key)

        if ftype in {"QuanSatTinhTrang", "BuocCanhTac", "HuongDanDacTri"}:
            stage_keys_all: list[str] = []
            stage_key = str(row.get("stage_key") or "").strip()
            if stage_key:
                stage_keys_all.append(stage_key)
            for sk_item in row.get("stage_keys") or []:
                sks = str(sk_item).strip()
                if sks and sks not in stage_keys_all:
                    stage_keys_all.append(sks)
            for sks in stage_keys_all:
                if sks in key_to_spec:
                    _queue_edge("O_GIAI_DOAN", f_spec, fid, key_to_spec[sks], sks)
            part_key = str(row.get("part_key") or "").strip()
            if part_key and part_key in key_to_spec:
                _queue_edge("TREN_BO_PHAN", f_spec, fid, key_to_spec[part_key], part_key)
            for ck in row.get("condition_keys") or []:
                cks = str(ck).strip()
                if cks in key_to_spec:
                    _queue_edge("TRONG_DIEU_KIEN", f_spec, fid, key_to_spec[cks], cks)
            for lk in row.get("location_keys") or []:
                lks = str(lk).strip()
                if lks in key_to_spec:
                    _queue_edge("AP_DUNG_TAI", f_spec, fid, key_to_spec[lks], lks)

        _VALID_MATERIAL_SPECS = {"KhaiNiemMien:SanPhamVatTu", "KhaiNiemMien:HoatChatDuongChat"}
        fact_reg_props = (
            {"regulatory_status": str(row["regulatory_status"])}
            if row.get("regulatory_status") not in ("", None)
            else None
        )
        if ftype == "BuocCanhTac":
            for mk in list(row.get("product_keys") or []) + list(row.get("active_ingredient_keys") or []):
                mks = str(mk).strip()
                if mks in key_to_spec and key_to_spec[mks][0] in _VALID_MATERIAL_SPECS:
                    _queue_edge("SU_DUNG_VAT_TU", f_spec, fid, key_to_spec[mks], mks, fact_reg_props)
            for amk in row.get("avoid_material_keys") or []:
                amks = str(amk).strip()
                if amks in key_to_spec and key_to_spec[amks][0] in _VALID_MATERIAL_SPECS:
                    _queue_edge("TRANH_VAT_TU", f_spec, fid, key_to_spec[amks], amks)
            for ck in row.get("concept_keys") or []:
                cks = str(ck).strip()
                if cks in key_to_spec and key_to_spec[cks][0] == "KhaiNiemMien:TrieuChung":
                    _queue_edge("CO_TRIEU_CHUNG", f_spec, fid, key_to_spec[cks], cks)

        if ftype == "HuongDanDacTri":
            for pk in row.get("target_pest_keys") or []:
                pks = str(pk).strip()
                if pks in key_to_spec:
                    _queue_edge("DAC_TRI_CHO", f_spec, fid, key_to_spec[pks], pks, fact_reg_props)
            for mk in list(row.get("product_keys") or []) + list(row.get("active_ingredient_keys") or []):
                mks = str(mk).strip()
                if mks in key_to_spec and key_to_spec[mks][0] in _VALID_MATERIAL_SPECS:
                    _queue_edge("SU_DUNG_VAT_TU", f_spec, fid, key_to_spec[mks], mks, fact_reg_props)
            for amk in row.get("avoid_material_keys") or []:
                amks = str(amk).strip()
                if amks in key_to_spec and key_to_spec[amks][0] in _VALID_MATERIAL_SPECS:
                    _queue_edge("TRANH_VAT_TU", f_spec, fid, key_to_spec[amks], amks)
            for ck in row.get("concept_keys") or []:
                cks = str(ck).strip()
                if cks in key_to_spec and key_to_spec[cks][0] == "KhaiNiemMien:TrieuChung":
                    _queue_edge("CO_TRIEU_CHUNG", f_spec, fid, key_to_spec[cks], cks)

        # Emit CHUNG_MINH_BOI for ALL evidence unit_ids (not only primary row["unit_id"])
        emitted_ev_uids: set[str] = set()
        uid = str(row.get("unit_id") or "").strip()
        if uid and uid in key_to_spec:
            ev_props = {
                k: row[k]
                for k in ("quote", "char_start", "char_end")
                if row.get(k) not in ("", None)
            }
            _queue_edge("CHUNG_MINH_BOI", f_spec, fid, ("DoanVanBan", "unit_id"), uid, ev_props)
            emitted_ev_uids.add(uid)
        for ev in row.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            ev_uid = str(ev.get("unit_id") or "").strip()
            if ev_uid and ev_uid not in emitted_ev_uids and ev_uid in key_to_spec:
                ev_props = {
                    k: ev[k]
                    for k in ("quote", "char_start", "char_end")
                    if ev.get(k) not in ("", None)
                }
                _queue_edge("CHUNG_MINH_BOI", f_spec, fid, ("DoanVanBan", "unit_id"), ev_uid, ev_props)
                emitted_ev_uids.add(ev_uid)

        _queue_edge("TAO_BOI", f_spec, fid, ("PhienChay", "run_id"), eff_run_id)

    # 4. CongDong -[:TOM_TAT]-> member entities
    for row in raw_comms:
        ck = str(row.get("community_key") or "").strip()
        if not ck:
            continue
        for mk in row.get("member_keys") or []:
            mkey = str(mk).strip()
            if mkey in key_to_spec:
                _queue_edge("TOM_TAT", ("CongDong", "community_key"), ck, key_to_spec[mkey], mkey)
        parent_ck = str(row.get("parent_community_key") or "").strip()
        if parent_ck:
            _queue_edge("BAO_GOM", ("CongDong", "community_key"), parent_ck,
                        ("CongDong", "community_key"), ck)

    cdc_pages = [
        {"page_id": pid, "facts": flist}
        for pid, flist in sorted(fact_pages.items())
    ]

    return {
        "run_id": eff_run_id,
        "schema_version": schema_version,
        "embedding_dim": emb_dim,
        "runs": run_rows,
        "pages": page_rows,
        "text_units": unit_rows,
        "entities_by_spec": entities_by_spec,
        "facts_by_label": facts_by_label,
        "communities": comm_rows,
        "grouped_edges": grouped_edges,
        "skipped_edges": skipped_edges,
        "cdc_pages": cdc_pages,
        "counts": {
            "pages": len(page_rows),
            "text_units": len(unit_rows),
            "entities": sum(len(v) for v in entities_by_spec.values()),
            "facts": sum(len(v) for v in facts_by_label.values()),
            "communities": len(comm_rows),
            "edges": sum(len(v) for v in grouped_edges.values()),
            "skipped_edges": skipped_edges,
            "unit_embeddings": len(unit_emb),
            "community_embeddings": len(comm_emb),
        },
    }


def _ensure_schema_v60(driver: Any, database: str, embedding_dim: int) -> None:
    statements = [
        "CREATE CONSTRAINT uq_nhom_cay IF NOT EXISTS FOR (n:NhomCay) REQUIRE n.key IS UNIQUE",
        "CREATE CONSTRAINT uq_phan_nhom IF NOT EXISTS FOR (n:PhanNhomGiong) REQUIRE n.key IS UNIQUE",
        "CREATE CONSTRAINT uq_phan_loai IF NOT EXISTS FOR (n:PhanLoaiSinhHoc) REQUIRE n.taxon_key IS UNIQUE",
        "CREATE CONSTRAINT uq_cay_trong IF NOT EXISTS FOR (n:CayTrong) REQUIRE n.crop_key IS UNIQUE",
        "CREATE CONSTRAINT uq_giong_cay IF NOT EXISTS FOR (n:GiongCay) REQUIRE n.variety_key IS UNIQUE",
        "CREATE CONSTRAINT uq_khai_niem IF NOT EXISTS FOR (n:KhaiNiemMien) REQUIRE n.concept_key IS UNIQUE",
        "CREATE CONSTRAINT uq_du_kien IF NOT EXISTS FOR (n:DuKienNongHoc) REQUIRE n.fact_id IS UNIQUE",
        "CREATE CONSTRAINT uq_tai_lieu IF NOT EXISTS FOR (n:TaiLieuNguon) REQUIRE n.page_id IS UNIQUE",
        "CREATE CONSTRAINT uq_phien_chay IF NOT EXISTS FOR (n:PhienChay) REQUIRE n.run_id IS UNIQUE",
        "CREATE CONSTRAINT uq_doan_van IF NOT EXISTS FOR (n:DoanVanBan) REQUIRE n.unit_id IS UNIQUE",
        "CREATE CONSTRAINT uq_cong_dong IF NOT EXISTS FOR (n:CongDong) REQUIRE n.community_key IS UNIQUE",
        "CREATE INDEX idx_qs_range IF NOT EXISTS FOR (n:QuanSatTinhTrang) ON (n.gia_tri_min, n.gia_tri_max)",
        "CREATE INDEX idx_doan_page IF NOT EXISTS FOR (n:DoanVanBan) ON (n.page_id)",
        "CREATE INDEX idx_thucthe_ten IF NOT EXISTS FOR (n:ThucTheCayTrong) ON (n.ten)",
        "CREATE INDEX idx_vattu_ten IF NOT EXISTS FOR (n:SanPhamVatTu) ON (n.ten)",
        "CREATE FULLTEXT INDEX wikicrop_vietnamese_ft IF NOT EXISTS FOR (n:ThucTheCayTrong|KhaiNiemMien) ON EACH [n.ten, n.cach_goi, n.aliases]",
        (
            "CREATE VECTOR INDEX doan_van_embedding_index IF NOT EXISTS "
            "FOR (n:DoanVanBan) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(embedding_dim)}, `vector.similarity_function`: 'cosine'}}}}"
        ),
        (
            "CREATE VECTOR INDEX cong_dong_embedding_index IF NOT EXISTS "
            "FOR (n:CongDong) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {int(embedding_dim)}, `vector.similarity_function`: 'cosine'}}}}"
        ),
    ]
    with driver.session(database=database) as sess:
        for stmt in statements:
            sess.run(stmt)


def load_v60_index_to_neo4j(
    index_dir: Path | str = "data/graphrag_index_v60",
    *,
    stage1_dir: Path | str | None = "data/stage1_v60",
    uri: str | None = None,
    user: str | None = None,
    password: str | None = None,
    database: str | None = None,
    reset: bool = False,
    batch_size: int = 200,
    cdc_state_path: Path | str | None = None,
    run_id: str | None = None,
    driver: Any | None = None,
) -> dict[str, Any]:
    """Load `data/graphrag_index_v60/` into Neo4j 5 (explicit opt-in; compatible with `Neo4jExplorer`)."""
    plan = build_neo4j_load_plan_v60(index_dir, stage1_dir=stage1_dir, run_id=run_id)
    eff_db = database or settings.neo4j_database
    owns_driver = driver is None
    eff_driver = driver or GraphDatabase.driver(
        uri or settings.neo4j_uri,
        auth=(user or settings.neo4j_user, password or settings.neo4j_password),
        keep_alive=True,
        liveness_check_timeout=60.0,
        connection_timeout=60.0,
        max_connection_lifetime=1800.0,
    )

    try:
        if reset:
            with eff_driver.session(database=eff_db) as sess:
                sess.run("DROP INDEX wikicrop_vietnamese_ft IF EXISTS")
                sess.run("DROP INDEX doan_van_embedding_index IF EXISTS")
                sess.run("DROP INDEX cong_dong_embedding_index IF EXISTS")
                sess.run("CALL () { MATCH (n) DETACH DELETE n } IN TRANSACTIONS OF 500 ROWS")

        _ensure_schema_v60(eff_driver, eff_db, int(plan["embedding_dim"]))

        with eff_driver.session(database=eff_db) as sess:
            def _run_chunk(query: str, chunk: list[dict[str, Any]], attempt: int = 0) -> None:
                try:
                    res = sess.run(query, rows=chunk)
                    if hasattr(res, "consume"):
                        res.consume()
                except (DriverError, Neo4jError, OSError):
                    if attempt >= 4:
                        raise
                    if attempt >= 1 and len(chunk) > 10:
                        mid = len(chunk) // 2
                        _run_chunk(query, chunk[:mid], attempt)
                        _run_chunk(query, chunk[mid:], attempt)
                        return
                    time.sleep(min(4.0, 1.0 * (attempt + 1)))
                    _run_chunk(query, chunk, attempt + 1)

            def _batched(query: str, rows: list[dict[str, Any]], *, chunk_size: int | None = None) -> None:
                step = max(1, chunk_size or batch_size)
                for start in range(0, len(rows), step):
                    _run_chunk(query, rows[start : start + step])

            if plan["runs"]:
                _batched("UNWIND $rows AS r MERGE (n:PhienChay {run_id: r.run_id}) SET n += r", plan["runs"])
            if plan["pages"]:
                _batched("UNWIND $rows AS r MERGE (n:TaiLieuNguon {page_id: r.page_id}) SET n += r", plan["pages"])
            if plan["text_units"]:
                _batched(
                    "UNWIND $rows AS r MERGE (n:DoanVanBan {unit_id: r.unit_id}) SET n += r",
                    plan["text_units"],
                    chunk_size=min(batch_size, 25),
                )
            for (label_expr, key_field), rows in plan["entities_by_spec"].items():
                if not rows:
                    continue
                labels = [part.strip() for part in label_expr.split(":") if part.strip()]
                if labels[0] == "ThucTheCayTrong" and len(labels) >= 2:
                    # Unique constraints live on the concrete child labels (:CayTrong, :GiongCay, etc.).
                    merge_label = labels[1]
                    extra_labels = [labels[0], *labels[2:]]
                    stale_labels = [
                        lbl for lbl in sorted(_ENTITY_LABEL_MAP) if lbl != merge_label and _SAFE_LABEL_RE.match(lbl)
                    ]
                elif labels[0] == "KhaiNiemMien" and len(labels) >= 2:
                    merge_label = labels[0]
                    extra_labels = labels[1:]
                    stale_labels = [
                        lbl for lbl in sorted(_KHAI_NIEM_SUBLABELS) if lbl not in extra_labels and _SAFE_LABEL_RE.match(lbl)
                    ]
                else:
                    merge_label = labels[0]
                    extra_labels = labels[1:]
                    stale_labels = []
                remove_labels = f" REMOVE n:{':'.join(stale_labels)}" if (not reset and stale_labels) else ""
                add_labels = "".join(f" SET n:{label}" for label in extra_labels)
                _batched(
                    f"UNWIND $rows AS r MERGE (n:{merge_label} {{{key_field}: r.{key_field}}})"
                    f"{remove_labels}{add_labels} SET n += r",
                    rows,
                )
            for label_expr, rows in plan["facts_by_label"].items():
                if not rows:
                    continue
                labels = [part.strip() for part in label_expr.split(":") if part.strip()]
                base_label = labels[0]
                target_subs = labels[1:]
                stale_labels = [
                    lbl for lbl in sorted(_DU_KIEN_SUBLABELS) if lbl not in target_subs and _SAFE_LABEL_RE.match(lbl)
                ]
                remove_labels = f" REMOVE n:{':'.join(stale_labels)}" if (not reset and stale_labels) else ""
                add_labels = "".join(f" SET n:{label}" for label in target_subs)
                _batched(
                    f"UNWIND $rows AS r MERGE (n:{base_label} {{fact_id: r.fact_id}}){remove_labels}{add_labels} SET n += r",
                    rows,
                )
            if plan["communities"]:
                sess.run("MATCH (c:CongDong) DETACH DELETE c")
                _batched(
                    "UNWIND $rows AS r MERGE (n:CongDong {community_key: r.community_key}) SET n += r",
                    plan["communities"],
                    chunk_size=min(batch_size, 40),
                )
            for (rtype, s_lbl, s_kf, d_lbl, d_kf), rows in plan["grouped_edges"].items():
                q = (
                    f"UNWIND $rows AS r "
                    f"MATCH (a:{s_lbl} {{{s_kf}: r.s}}), (b:{d_lbl} {{{d_kf}: r.d}}) "
                    f"MERGE (a)-[rel:{rtype}]->(b) SET rel += r.props"
                )
                _batched(q, rows)
            if plan["runs"]:
                _batched(
                    "UNWIND $rows AS r MATCH (n:PhienChay {run_id: r.run_id}) SET n.status = 'completed'",
                    plan["runs"],
                )
            try:
                sess.run("CALL db.awaitIndexes(300)")
            except (Neo4jError, OSError, RuntimeError, ValueError, TypeError, LookupError, AttributeError) as exc:
                _logger.debug("Skipping db.awaitIndexes(300): %s", exc)

        cdc_summary: dict[str, Any] | None = None
        if cdc_state_path is not None:
            def _delete_superseded_facts(summary: dict[str, Any]) -> None:
                superseded = summary.get("superseded_fact_ids") or []
                if superseded:
                    with eff_driver.session(database=eff_db) as cdc_sess:
                        res = cdc_sess.run(
                            "UNWIND $fids AS fid MATCH (f:DuKienNongHoc {fact_id: fid}) DETACH DELETE f",
                            fids=superseded,
                        )
                        if hasattr(res, "consume"):
                            res.consume()

            cdc_summary = apply_cdc_sync_v60(
                plan["cdc_pages"],
                cdc_state_path,
                commit_fn=_delete_superseded_facts,
            )

        return {
            "run_id": plan["run_id"],
            "schema_version": plan["schema_version"],
            "reset": bool(reset),
            "counts": plan["counts"],
            "cdc": cdc_summary,
        }
    finally:
        if owns_driver:
            eff_driver.close()
