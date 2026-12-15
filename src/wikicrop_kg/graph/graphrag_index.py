"""Xuất và nạp GraphRAG Index cục bộ (`data/graphrag_index/`) cho Local Search & Global Map-Reduce Search."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from wikicrop_kg.core.json_utils import norm_vi_key

if TYPE_CHECKING:
    from wikicrop_kg.graph.neo4j_loader import GraphBundle

_VI_STOPWORDS = frozenset({
    "là", "gì", "của", "và", "các", "những", "có", "được", "trong", "cho",
    "với", "trên", "tại", "khi", "để", "về", "như", "thế", "nào", "bao", "nhiêu",
    "cây", "trồng", "loại", "cần", "nên", "hay", "hoặc", "bằng", "từ", "đến",
    "một", "này", "đó", "đây", "vậy", "thì", "mà", "rất", "hơn", "nhất",
    "ai", "đâu", "sao", "mấy", "hôm", "nay", "hiện",
})
_TOKEN_RE = re.compile(r"[^\W\d_][\w-]+|\d+", re.UNICODE)
_SINGLE_CAP_RE = re.compile(r"\b[A-Z]\b")

_UNIT_SCALE: dict[str, tuple[str, float]] = {
    "kg/ha": ("yield", 1.0),
    "tạ/ha": ("yield", 100.0),
    "ta/ha": ("yield", 100.0),
    "tấn/ha": ("yield", 1000.0),
    "tan/ha": ("yield", 1000.0),
    "g/m2": ("yield", 10.0),
    "g/m²": ("yield", 10.0),
    "mg": ("mass", 1e-6),
    "g": ("mass", 1e-3),
    "kg": ("mass", 1.0),
    "yến": ("mass", 10.0),
    "yen": ("mass", 10.0),
    "tạ": ("mass", 100.0),
    "ta": ("mass", 100.0),
    "tấn": ("mass", 1000.0),
    "tan": ("mass", 1000.0),
    "mm": ("length", 0.001),
    "cm": ("length", 0.01),
    "dm": ("length", 0.1),
    "m": ("length", 1.0),
    "km": ("length", 1000.0),
    "m2": ("area", 1.0),
    "m²": ("area", 1.0),
    "ha": ("area", 10000.0),
    "ngày": ("duration_day", 1.0),
    "ngay": ("duration_day", 1.0),
    "tuần": ("duration_day", 7.0),
    "tuan": ("duration_day", 7.0),
    "tháng": ("duration_day", 30.0),
    "thang": ("duration_day", 30.0),
    "năm": ("duration_day", 365.0),
    "nam": ("duration_day", 365.0),
    "phút": ("duration_hour", 1.0 / 60.0),
    "phut": ("duration_hour", 1.0 / 60.0),
    "giờ": ("duration_hour", 1.0),
    "gio": ("duration_hour", 1.0),
    "°c": ("temp_c", 1.0),
    "độ c": ("temp_c", 1.0),
    "do c": ("temp_c", 1.0),
    "%": ("percent", 1.0),
    "mg/100g": ("vit_conc", 1.0),
    "mg%": ("vit_conc", 1.0),
    "ppm": ("ppm", 1.0),
    "mg/kg": ("ppm", 1.0),
    "mg/l": ("ppm", 1.0),
    "ph": ("ph", 1.0),
}

_UNIT_PAT = (
    r"tấn/ha|tạ/ha|kg/ha|g/m[2²]|mg/100g|mg/kg|mg/l|mg%|°\s*c|độ\s*c|"
    r"tấn|tạ|yến|kg|mg|mm|cm|dm|km|m[2²]|ha|ngày|tuần|tháng|năm|giờ|phút|ppm|%|g|m"
)
_NUM_PAT = r"(-?\d+(?:[.,]\d+)?)"
_RANGE_RE = re.compile(
    rf"(?:từ|khoảng)\s+{_NUM_PAT}\s*({_UNIT_PAT})?\s*(?:đến|tới|-|–)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_GE_RE = re.compile(
    rf"(?:(?:>=|≥|tối\s+thiểu|ít\s+nhất)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|từ\s+{_NUM_PAT}\s*({_UNIT_PAT})?\s*trở\s+lên)(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_GT_RE = re.compile(
    rf"(?:>|trên|lớn\s+hơn|cao\s+hơn|nhiều\s+hơn|vượt)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_LE_RE = re.compile(
    rf"(?:(?:<=|≤|tối\s+đa|không\s+quá)\s*{_NUM_PAT}\s*({_UNIT_PAT})?|{_NUM_PAT}\s*({_UNIT_PAT})?\s*trở\s+xuống)(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)
_LT_RE = re.compile(
    rf"(?:<|dưới|nhỏ\s+hơn|thấp\s+hơn|ít\s+hơn)\s*{_NUM_PAT}\s*({_UNIT_PAT})?(?=\s|$|[,.;:?!])",
    re.IGNORECASE | re.UNICODE,
)


def _norm_unit_str(unit: str) -> str:
    return re.sub(r"\s+", " ", (unit or "").strip().lower()).replace("° c", "°c")


def _canonicalize_unit_value(value: float, unit: str) -> tuple[str, float] | None:
    u = _norm_unit_str(unit)
    if not u:
        return None
    entry = _UNIT_SCALE.get(u)
    if entry is None:
        return None
    return entry[0], value * entry[1]


def parse_numeric_constraints(query: str) -> list[dict[str, Any]]:
    """Phân tích điều kiện so sánh số học (> X, < X, >= X, <= X, từ X đến Y) kèm đơn vị quy đổi."""
    raw = query or ""
    constraints: list[dict[str, Any]] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(span: tuple[int, int]) -> bool:
        return any(not (span[1] <= s or span[0] >= e) for s, e in used_spans)

    def _infer_unit(unit_candidate: str | None, match_start: int) -> str:
        u = _norm_unit_str(unit_candidate or "")
        if u:
            return u
        prefix = raw[max(0, match_start - 12) : match_start].lower()
        if re.search(r"\bph\b", prefix):
            return "ph"
        return ""

    for m in _RANGE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        lo = float(m.group(1).replace(",", "."))
        hi = float(m.group(3).replace(",", "."))
        if lo > hi:
            lo, hi = hi, lo
        unit = _infer_unit(m.group(4) or m.group(2), m.start())
        constraints.append({"op": "between", "min_val": lo, "max_val": hi, "unit": unit})

    for m in _GE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val_str = m.group(1) or m.group(3)
        unit_str = m.group(2) or m.group(4)
        val = float(val_str.replace(",", "."))
        constraints.append({"op": ">=", "min_val": val, "max_val": val, "unit": _infer_unit(unit_str, m.start())})

    for m in _LE_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val_str = m.group(1) or m.group(3)
        unit_str = m.group(2) or m.group(4)
        val = float(val_str.replace(",", "."))
        constraints.append({"op": "<=", "min_val": val, "max_val": val, "unit": _infer_unit(unit_str, m.start())})

    for m in _GT_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val = float(m.group(1).replace(",", "."))
        constraints.append({"op": ">", "min_val": val, "max_val": val, "unit": _infer_unit(m.group(2), m.start())})

    for m in _LT_RE.finditer(raw):
        if _overlaps(m.span()):
            continue
        used_spans.append(m.span())
        val = float(m.group(1).replace(",", "."))
        constraints.append({"op": "<", "min_val": val, "max_val": val, "unit": _infer_unit(m.group(2), m.start())})

    return constraints


def _evaluate_fact_constraints(fact: dict[str, Any], constraints: list[dict[str, Any]]) -> str:
    """Kiểm tra 1 QuanSatTinhTrang trước các điều kiện số học: match | mismatch | other_dim | uncomparable."""
    if not constraints or fact.get("fact_type") != "QuanSatTinhTrang":
        return "uncomparable"
    raw_min = fact.get("gia_tri_min")
    raw_max = fact.get("gia_tri_max")
    if raw_min is None and raw_max is None:
        return "uncomparable"
    try:
        f_min = float(raw_min if raw_min is not None else raw_max)
        f_max = float(raw_max if raw_max is not None else raw_min)
    except (TypeError, ValueError):
        return "uncomparable"
    if f_min > f_max:
        f_min, f_max = f_max, f_min

    f_unit = _norm_unit_str(str(fact.get("canonical_unit") or fact.get("unit_raw") or ""))
    has_other_dim = False
    for c in constraints:
        q_unit = c.get("unit", "")
        q_lo_raw = float(c["min_val"])
        q_hi_raw = float(c["max_val"])
        if q_unit:
            if not f_unit:
                has_other_dim = True
                continue
            q_canon_lo = _canonicalize_unit_value(q_lo_raw, q_unit)
            q_canon_hi = _canonicalize_unit_value(q_hi_raw, q_unit)
            f_canon_lo = _canonicalize_unit_value(f_min, f_unit)
            f_canon_hi = _canonicalize_unit_value(f_max, f_unit)
            if q_canon_lo is not None and f_canon_lo is not None and q_canon_hi is not None and f_canon_hi is not None:
                if q_canon_lo[0] != f_canon_lo[0]:
                    has_other_dim = True
                    continue
                q_lo, q_hi = q_canon_lo[1], q_canon_hi[1]
                v_lo, v_hi = f_canon_lo[1], f_canon_hi[1]
            elif q_unit == f_unit:
                q_lo, q_hi = q_lo_raw, q_hi_raw
                v_lo, v_hi = f_min, f_max
            else:
                has_other_dim = True
                continue
        else:
            q_lo, q_hi = q_lo_raw, q_hi_raw
            v_lo, v_hi = f_min, f_max

        op = c["op"]
        if op == ">":
            ok = v_hi > q_lo
        elif op == ">=":
            ok = v_hi >= q_lo
        elif op == "<":
            ok = v_lo < q_hi
        elif op == "<=":
            ok = v_lo <= q_hi
        else:
            ok = v_hi >= q_lo and v_lo <= q_hi
        return "match" if ok else "mismatch"
    return "other_dim" if has_other_dim else "uncomparable"


def _content_tokens(text: str) -> list[str]:
    raw = text or ""
    norm = norm_vi_key(raw)
    toks = [t for t in _TOKEN_RE.findall(norm) if len(t) >= 2 and t not in _VI_STOPWORDS]
    cap_toks = [c.lower() for c in _SINGLE_CAP_RE.findall(raw)]
    if not cap_toks:
        return toks
    seen = set(toks)
    for c in cap_toks:
        if c not in seen:
            seen.add(c)
            toks.append(c)
    return toks


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def export_graphrag_index(
    bundle: GraphBundle,
    out_dir: Path,
    *,
    embedding_backend: str = "hash",
    embedding_model: str = "",
    embedding_dim: int = 384,
) -> dict[str, Any]:
    """Xuất toàn bộ GraphBundle + embedding sang thư mục GraphRAG Index cục bộ tự chứa."""
    out_dir.mkdir(parents=True, exist_ok=True)
    page_titles = {int(p["page_id"]): p["title"] for p in bundle.pages}

    # 1) TextUnits (loại bỏ vector nặng khỏi JSONL vì đã nén trong embeddings.npz)
    unit_rows: list[dict[str, Any]] = []
    unit_vecs: list[list[float]] = []
    unit_ids: list[str] = []
    actual_dim = embedding_dim
    for u in bundle.text_units:
        vec = u.get("embedding") or []
        if vec:
            actual_dim = len(vec)
        unit_vecs.append(vec or [0.0] * actual_dim)
        unit_ids.append(u["unit_id"])
        unit_rows.append({
            "unit_id": u["unit_id"],
            "page_id": int(u["page_id"]),
            "page_title": page_titles.get(int(u["page_id"]), ""),
            "order_index": int(u["order_index"]),
            "chunk_kind": u["chunk_kind"],
            "heading_path": u["heading_path"],
            "clean_text": u["clean_text"],
        })

    # 2) Entities (Layer 1 + Layer 2)
    entity_rows: list[dict[str, Any]] = []
    entity_name_by_key: dict[str, str] = {}
    for label, items, key_field in (
        ("CayTrong", bundle.crops, "crop_key"),
        ("GiongCay", bundle.varieties, "variety_key"),
        ("NhomCay", bundle.crop_groups, "key"),
        ("PhanNhomGiong", bundle.variety_subgroups, "key"),
        ("PhanLoaiSinhHoc", bundle.taxa, "taxon_key"),
    ):
        for it in items:
            ek = it[key_field]
            ten = it.get("ten", "")
            entity_name_by_key[ek] = ten
            entity_rows.append({
                "entity_key": ek,
                "label": label,
                "ten": ten,
                "cach_goi": list(it.get("cach_goi", [])),
                "mo_ta": it.get("mo_ta", ""),
                "plantdb_id": it.get("plantdb_id", ""),
            })
    for c in bundle.concepts:
        ck = c["concept_key"]
        entity_name_by_key[ck] = c.get("ten", "")
        entity_rows.append({
            "entity_key": ck,
            "label": c["sub_label"],
            "ten": c.get("ten", ""),
            "cach_goi": list(c.get("cach_goi", [])),
            "mo_ta": c.get("mo_ta", ""),
            "properties": c.get("properties", {}),
        })

    # 3) Facts (N-ary Layer 3 với subject, khái niệm và trích dẫn CHUNG_MINH_BOI đã giải mã sẵn)
    fact_subject: dict[str, tuple[str, str]] = {}
    fact_trait: dict[str, str] = {}
    fact_pests: dict[str, list[str]] = {}
    fact_materials: dict[str, list[str]] = {}
    fact_avoid_materials: dict[str, list[str]] = {}
    fact_concept_keys: dict[str, list[str]] = {}
    fact_evidence: dict[str, list[dict[str, str]]] = {}
    domain_rels: list[dict[str, Any]] = []
    comm_targets: dict[str, list[str]] = {}
    prov_labels = {"TaiLieuNguon", "DoanVanBan", "TheLoaiWiki", "PhienChay"}

    for e in bundle.edges:
        rt = e["rel_type"]
        sl, sk = e["src_label"], e["src_key"]
        dl, dk = e["dst_label"], e["dst_key"]
        if rt in {"DO_TINH_TRANG", "DAC_TRI_CHO", "SU_DUNG_VAT_TU", "TRANH_VAT_TU", "O_GIAI_DOAN", "TRONG_DIEU_KIEN", "AP_DUNG_TAI"}:
            fact_concept_keys.setdefault(sk, []).append(dk)
        if rt in {"CO_QUAN_SAT", "CO_HUONG_DAN_DAC_TRI", "CO_BUOC_CANH_TAC"}:
            fact_subject[dk] = (sk, entity_name_by_key.get(sk, sk))
        elif rt == "DO_TINH_TRANG":
            fact_trait[sk] = entity_name_by_key.get(dk, dk)
        elif rt == "DAC_TRI_CHO":
            fact_pests.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "SU_DUNG_VAT_TU":
            fact_materials.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "TRANH_VAT_TU":
            fact_avoid_materials.setdefault(sk, []).append(entity_name_by_key.get(dk, dk))
        elif rt == "CHUNG_MINH_BOI":
            uid = str(dk)
            pid = int(uid.split(":")[1]) if uid.startswith("u:") and uid.split(":")[1].isdigit() else -1
            props = e.get("props") or {}
            quotes_raw = props.get("evidence_quotes") or [props.get("quote", "")]
            seen_q = {(item.get("unit_id"), item.get("quote")) for item in fact_evidence.get(sk, [])}
            for q in quotes_raw:
                q_str = str(q or "")
                if (uid, q_str) in seen_q:
                    continue
                seen_q.add((uid, q_str))
                fact_evidence.setdefault(sk, []).append({
                    "unit_id": uid,
                    "page_title": page_titles.get(pid, ""),
                    "quote": q_str,
                })
        elif rt == "TOM_TAT" and sl == "CongDong":
            tname = entity_name_by_key.get(dk, dk)
            if tname:
                comm_targets.setdefault(sk, []).append(tname)

        if sl not in prov_labels and dl not in prov_labels and rt != "CHUNG_MINH_BOI":
            domain_rels.append({
                "rel_type": rt,
                "src_label": sl,
                "src_key": sk,
                "src_name": entity_name_by_key.get(sk, sk),
                "dst_label": dl,
                "dst_key": dk,
                "dst_name": entity_name_by_key.get(dk, dk),
                "props": e.get("props", {}),
            })

    fact_rows: list[dict[str, Any]] = []
    for obs in bundle.observations:
        fid = obs["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "QuanSatTinhTrang",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "trait_name": fact_trait.get(fid, ""),
            "gia_tri_min": obs.get("gia_tri_min"),
            "gia_tri_max": obs.get("gia_tri_max"),
            "canonical_unit": obs.get("canonical_unit", ""),
            "raw_value": obs.get("raw_value", ""),
            "unit_raw": obs.get("unit_raw", ""),
            "unit_conversion_status": obs.get("unit_conversion_status", ""),
            "season": obs.get("season", ""),
            "stage_names": list(obs.get("stage_names", [obs["stage_name"]] if obs.get("stage_name") else [])),
            "condition_names": list(obs.get("condition_names", [])),
            "location_names": list(obs.get("location_names", [])),
            "ocr_temp_suspect": bool(obs.get("ocr_temp_suspect", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "conflict_flag": bool(obs.get("conflict_flag", False)),
            "evidence": fact_evidence.get(fid, []),
        })
    for pg in bundle.pesticide_guidances:
        fid = pg["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "HuongDanDacTri",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "target_pests": fact_pests.get(fid, []),
            "materials": fact_materials.get(fid, []),
            "dosage_text": pg.get("dosage_text", ""),
            "timing_text": pg.get("timing_text", ""),
            "generic_untargeted": bool(pg.get("generic_untargeted", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "evidence": fact_evidence.get(fid, []),
        })
    for step in bundle.cultivation_steps:
        fid = step["fact_id"]
        subj_key, subj_name = fact_subject.get(fid, ("", ""))
        fact_rows.append({
            "fact_id": fid,
            "fact_type": "BuocCanhTac",
            "subject_key": subj_key,
            "subject_name": subj_name,
            "phase": step.get("phase", ""),
            "step_order": step.get("step_order", 0),
            "summary": step.get("summary", ""),
            "materials": fact_materials.get(fid, []),
            "avoid_materials": fact_avoid_materials.get(fid, []),
            "stage_names": list(step.get("stage_names", [step["stage_name"]] if step.get("stage_name") else [])),
            "condition_names": list(step.get("condition_names", [])),
            "location_names": list(step.get("location_names", [])),
            "ocr_temp_suspect": bool(step.get("ocr_temp_suspect", False)),
            "concept_keys": sorted(set(fact_concept_keys.get(fid, []))),
            "evidence": fact_evidence.get(fid, []),
        })

    # 4) Communities (Tầng 6)
    comm_rows: list[dict[str, Any]] = []
    comm_vecs: list[list[float]] = []
    comm_keys: list[str] = []
    for c in bundle.communities:
        vec = c.get("embedding") or [0.0] * actual_dim
        comm_vecs.append(vec)
        ck = c["community_key"]
        comm_keys.append(ck)
        comm_rows.append({
            "community_key": ck,
            "level": int(c.get("level", 0)),
            "tieu_de": c.get("tieu_de", ""),
            "tom_tat": c.get("tom_tat", ""),
            "diem_noi_bat": list(c.get("diem_noi_bat", [])),
            "sau_benh_chinh": list(c.get("sau_benh_chinh", [])),
            "ky_thuat_chinh": list(c.get("ky_thuat_chinh", [])),
            "do_quan_trong": float(c.get("do_quan_trong", 0.0)),
            "member_count": int(c.get("member_count", 0)),
            "taxonomy_only": bool(c.get("taxonomy_only", False)),
            "target_entities": sorted(set(comm_targets.get(ck, []))),
        })

    _write_jsonl(out_dir / "text_units.jsonl", unit_rows)
    _write_jsonl(out_dir / "entities.jsonl", entity_rows)
    _write_jsonl(out_dir / "facts.jsonl", fact_rows)
    _write_jsonl(out_dir / "relationships.jsonl", domain_rels)
    _write_jsonl(out_dir / "communities.jsonl", comm_rows)

    unit_arr = (
        np.asarray(unit_vecs, dtype=np.float32)
        if unit_vecs
        else np.zeros((0, actual_dim), dtype=np.float32)
    )
    comm_arr = (
        np.asarray(comm_vecs, dtype=np.float32)
        if comm_vecs
        else np.zeros((0, actual_dim), dtype=np.float32)
    )
    np.savez_compressed(
        out_dir / "embeddings.npz",
        unit_embeddings=unit_arr,
        unit_ids=np.asarray(unit_ids),
        community_embeddings=comm_arr,
        community_keys=np.asarray(comm_keys),
    )

    manifest = {
        "schema_version": "wikicrop-v5.2-graphrag",
        "embedding_backend": embedding_backend,
        "embedding_model": embedding_model,
        "embedding_dim": int(actual_dim),
        "counts": {
            "pages": len(bundle.pages),
            "text_units": len(unit_rows),
            "entities": len(entity_rows),
            "facts": len(fact_rows),
            "relationships": len(domain_rels),
            "communities": len(comm_rows),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


_HIGH_PRIORITY_REL_TYPES = frozenset({
    "CO_XUAT_XU_TU",
    "THICH_NGHI_TAI",
    "KE_NHIEM",
    "CHUA_HOAT_CHAT",
    "BI_HAI_BOI",
    "DUNG_DE",
    "KHANG",
    "THICH_HOP_VOI",
    "NHAY_CAM_VOI",
    "CO_NGUON_GOC_TU",
    "DUOC_CHON_TAO_BOI",
    "CO_TAI_NGUYEN_GEN",
    "LAM_GOC_GHEP_CHO",
    "TRUYEN_BOI",
    "CO_KY_CHU_PHU",
    "CO_TRIEU_CHUNG",
})
_SEMANTIC_REL_TYPES = _HIGH_PRIORITY_REL_TYPES | frozenset({
    "BAO_GOM",
    "HO_TRO_CHAN_GIO",
    "XEN_CANH_VOI",
    "CUNG_CAP_DUONG_CHAT",
    "LUAN_CANH_VOI",
})


def _distinct_matched_crop_subjects(query: str, top_entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Xác định các thực thể cây/giống thực sự khớp độc lập trong câu hỏi (loại trừ tiền tố bị bao hàm)."""
    q_norm = norm_vi_key(query)
    candidates: list[dict[str, Any]] = []
    for ent in top_entities:
        labels = ent.get("nhan") or ([ent.get("label")] if ent.get("label") else [])
        if not any(lbl in {"CayTrong", "GiongCay"} for lbl in labels):
            continue
        matched = (
            bool(ent.get("exact_match"))
            or int(ent.get("overlap_tokens", 0) or 0) >= 1
            or float(ent.get("match_score", 0.0) or 0.0) >= 0.5
        )
        if matched:
            candidates.append(ent)
    if len(candidates) < 2:
        return candidates

    # Sắp xếp tên dài trước; nếu tên ngắn chỉ xuất hiện bên trong tên dài đã khớp thì không tính là 2 đối tượng so sánh
    def _ent_name(e: dict[str, Any]) -> str:
        return norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or ""))

    ordered = sorted(candidates, key=lambda e: (-len(_ent_name(e)), str(e.get("entity_key") or "")))
    residual_q = q_norm
    kept: list[dict[str, Any]] = []
    for ent in ordered:
        nm = _ent_name(ent)
        if not nm:
            continue
        if re.search(rf"(?<!\w){re.escape(nm)}(?!\w)", residual_q):
            kept.append(ent)
            residual_q = re.sub(rf"(?<!\w){re.escape(nm)}(?!\w)", " ", residual_q)
        elif not any(nm != _ent_name(k) and nm in _ent_name(k) for k in kept):
            kept.append(ent)
    return kept


def score_and_filter_facts(
    query: str,
    facts: list[dict[str, Any]],
    top_entities: list[dict[str, Any]],
    top_units: list[dict[str, Any]],
    *,
    top_k_facts: int = 20,
) -> list[dict[str, Any]]:
    """Lọc ocr_temp_suspect/generic_untargeted, áp điều kiện số học, chấm điểm & cân bằng slot so sánh."""
    safe_facts = [
        f for f in facts
        if not f.get("ocr_temp_suspect")
        and not (f.get("fact_type") == "HuongDanDacTri" and f.get("generic_untargeted"))
    ]
    if not safe_facts:
        return []

    constraints = parse_numeric_constraints(query)
    if constraints:
        filtered: list[dict[str, Any]] = []
        constraint_status: dict[str, str] = {}
        for f in safe_facts:
            fid = str(f.get("fact_id") or "")
            st = _evaluate_fact_constraints(f, constraints)
            if st == "mismatch":
                continue
            constraint_status[fid] = st
            filtered.append(f)
        safe_facts = filtered
        if not safe_facts:
            return []
    else:
        constraint_status = {}

    q_tok_set = set(_content_tokens(query))
    entity_score_by_key = {
        str(e.get("entity_key") or ""): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("entity_key")
    }
    entity_score_by_name = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("ten") or e.get("ten_chinh")
    }
    unit_score_by_id = {
        str(u.get("unit_id") or u.get("chunk_id") or ""): float(u.get("score", 0.0) or 0.0)
        for u in top_units
        if u.get("unit_id") or u.get("chunk_id")
    }
    pest_intent_tokens = {"thuốc", "hoạt", "chất", "trị", "phòng", "sâu", "bệnh", "phun", "rầy", "nhện", "nấm"}
    avoid_intent_tokens = {"không", "tránh", "cấm", "hạn", "chế"}
    has_pest_intent = bool(q_tok_set & pest_intent_tokens)
    has_avoid_intent = bool(q_tok_set & avoid_intent_tokens)

    def _score_fact(fact: dict[str, Any]) -> tuple[float, str]:
        hay_parts = [
            str(fact.get("subject_name") or ""),
            str(fact.get("trait_name") or ""),
            str(fact.get("summary") or ""),
            str(fact.get("dosage_text") or ""),
            str(fact.get("timing_text") or ""),
            " ".join(fact.get("target_pests") or []),
            " ".join(fact.get("materials") or []),
            " ".join(fact.get("avoid_materials") or []),
            " ".join(fact.get("stage_names") or []),
            " ".join(fact.get("condition_names") or []),
            " ".join(fact.get("location_names") or []),
            " ".join(str(ev.get("quote") or "") for ev in (fact.get("evidence") or []) if isinstance(ev, dict)),
        ]
        f_toks = set(_content_tokens(" ".join(hay_parts)))
        overlap = len(q_tok_set & f_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
        subj_key = str(fact.get("subject_key") or "")
        subj_name_norm = norm_vi_key(str(fact.get("subject_name") or ""))
        subj_sc = entity_score_by_key.get(subj_key, entity_score_by_name.get(subj_name_norm, 0.0)) * 0.25
        best_u = max(
            (unit_score_by_id.get(str(ev.get("unit_id") or ""), 0.0) for ev in (fact.get("evidence") or []) if isinstance(ev, dict)),
            default=0.0,
        ) * 0.3
        type_boost = 0.0
        ftype = fact.get("fact_type")
        if ftype == "HuongDanDacTri":
            pest_toks = set(_content_tokens(" ".join(fact.get("target_pests") or [])))
            mat_toks = set(_content_tokens(" ".join(fact.get("materials") or [])))
            if q_tok_set & pest_toks:
                type_boost += 1.2
            if q_tok_set & mat_toks:
                type_boost += 0.6
            if has_pest_intent:
                type_boost += 0.35
        elif ftype == "QuanSatTinhTrang":
            trait_toks = set(_content_tokens(str(fact.get("trait_name") or "")))
            subj_toks = set(_content_tokens(str(fact.get("subject_name") or "")))
            trait_ov = len(q_tok_set & trait_toks)
            if trait_ov:
                type_boost += 1.2 * (trait_ov / max(1, len(trait_toks))) + (0.6 if trait_toks <= q_tok_set else 0.0)
            if q_tok_set & subj_toks:
                type_boost += 0.45
        elif ftype == "BuocCanhTac":
            avoid_list = fact.get("avoid_materials") or []
            avoid_toks = set(_content_tokens(" ".join(avoid_list)))
            if q_tok_set & avoid_toks:
                type_boost += 0.9
            if has_avoid_intent and avoid_list:
                type_boost += 0.8

        fid = str(fact.get("fact_id") or "")
        c_status = constraint_status.get(fid, "")
        if c_status == "match":
            type_boost += 2.5
        elif c_status == "other_dim":
            type_boost -= 0.3
        return (round(overlap * 3.0 + subj_sc + best_u + type_boost, 4), fid)

    scored_safe = [(_score_fact(f), f) for f in safe_facts]
    scored_safe.sort(key=lambda item: (-item[0][0], item[0][1]))
    ranked_facts = [f for _, f in scored_safe]

    # Cân bằng slot khi câu hỏi so sánh >= 2 thực thể cây/giống
    distinct_subjects = _distinct_matched_crop_subjects(query, top_entities)
    if len(distinct_subjects) >= 2 and len(ranked_facts) > 1:
        buckets: dict[str, list[dict[str, Any]]] = {}
        bucket_order: list[str] = []
        for f in ranked_facts:
            bkey = str(f.get("subject_key") or norm_vi_key(str(f.get("subject_name") or "")) or f.get("fact_id") or "")
            if bkey not in buckets:
                buckets[bkey] = []
                bucket_order.append(bkey)
            buckets[bkey].append(f)
        if len(bucket_order) >= 2:
            balanced: list[dict[str, Any]] = []
            idx_pos = 0
            while len(balanced) < top_k_facts:
                added_any = False
                for bkey in bucket_order:
                    b_items = buckets[bkey]
                    if idx_pos < len(b_items):
                        balanced.append(b_items[idx_pos])
                        added_any = True
                        if len(balanced) >= top_k_facts:
                            break
                if not added_any:
                    break
                idx_pos += 1
            return balanced[:top_k_facts]

    return ranked_facts[:top_k_facts]


def score_and_sort_relationships(
    query: str,
    rels: list[dict[str, Any]],
    top_entities: list[dict[str, Any]],
    *,
    top_k_rels: int = 25,
) -> list[dict[str, Any]]:
    """Chấm điểm và xếp hạng quan hệ nhị phân theo mức độ liên quan với câu hỏi."""
    q_tok_set = set(_content_tokens(query))
    entity_score_by_key = {
        str(e.get("entity_key") or ""): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("entity_key")
    }
    entity_score_by_name = {
        norm_vi_key(str(e.get("ten") or e.get("ten_chinh") or "")): float(e.get("match_score", 0.0) or 0.0)
        for e in top_entities
        if e.get("ten") or e.get("ten_chinh")
    }

    def _score_rel(rel: dict[str, Any]) -> tuple[float, int, str, str]:
        r_toks = set(_content_tokens(f"{rel.get('src_name', '')} {rel.get('dst_name', '')} {rel.get('rel_type', '').replace('_', ' ')}"))
        ov = len(q_tok_set & r_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
        anc = max(
            entity_score_by_key.get(str(rel.get("src_key") or ""), entity_score_by_name.get(norm_vi_key(str(rel.get("src_name") or "")), 0.0)),
            entity_score_by_key.get(str(rel.get("dst_key") or ""), entity_score_by_name.get(norm_vi_key(str(rel.get("dst_name") or "")), 0.0)),
        )
        rtype = str(rel.get("rel_type") or "")
        prio = 2 if rtype in _HIGH_PRIORITY_REL_TYPES else (1 if rtype in _SEMANTIC_REL_TYPES else 0)
        return (-round(ov * 4.0 + 0.1 * anc + 0.5 * prio, 4), -prio, rtype, str(rel.get("dst_key") or ""))

    ordered = sorted(rels, key=_score_rel)
    return ordered[:top_k_rels]


class LocalGraphRAGIndex:
    """Bộ đọc & truy xuất GraphRAG cục bộ (Local Vector + Graph Expansion + Global Communities)."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = index_dir
        manifest_path = index_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Chưa có GraphRAG Index tại {index_dir}. Hãy chạy `wikicrop-kg index` trước.")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.text_units = _read_jsonl(index_dir / "text_units.jsonl")
        self.entities = _read_jsonl(index_dir / "entities.jsonl")
        self.facts = _read_jsonl(index_dir / "facts.jsonl")
        self.relationships = _read_jsonl(index_dir / "relationships.jsonl")
        self.communities = _read_jsonl(index_dir / "communities.jsonl")

        npz = np.load(index_dir / "embeddings.npz", allow_pickle=False)
        self.unit_embeddings = _normalize_matrix(npz["unit_embeddings"].astype(np.float32))
        self.community_embeddings = _normalize_matrix(npz["community_embeddings"].astype(np.float32))

        self.facts_by_subject: dict[str, list[dict[str, Any]]] = {}
        self.facts_by_concept: dict[str, list[dict[str, Any]]] = {}
        self.facts_by_unit: dict[str, list[dict[str, Any]]] = {}
        for f in self.facts:
            if f.get("subject_key"):
                self.facts_by_subject.setdefault(f["subject_key"], []).append(f)
            for ckey in f.get("concept_keys") or []:
                if ckey:
                    self.facts_by_concept.setdefault(ckey, []).append(f)
            for ev in f.get("evidence", []):
                if ev.get("unit_id"):
                    self.facts_by_unit.setdefault(ev["unit_id"], []).append(f)

        self.rels_by_key: dict[str, list[dict[str, Any]]] = {}
        for r in self.relationships:
            self.rels_by_key.setdefault(r["src_key"], []).append(r)
            self.rels_by_key.setdefault(r["dst_key"], []).append(r)

        # Tiền xử lý chỉ mục từ khóa cho thực thể và đoạn văn (tăng tốc search_local ở 15k+ thực thể)
        self._entity_names_info: list[list[tuple[str, set[str]]]] = []
        self._token_to_entity_idxs: dict[str, set[int]] = {}
        for idx, ent in enumerate(self.entities):
            name_entries: list[tuple[str, set[str]]] = []
            for nm in [ent.get("ten", ""), *ent.get("cach_goi", [])]:
                nm_norm = norm_vi_key(nm)
                if not nm_norm:
                    continue
                nm_toks = set(_content_tokens(nm))
                if not nm_toks:
                    nm_toks = {t for t in re.findall(r"\w+", nm_norm) if t not in _VI_STOPWORDS}
                name_entries.append((nm_norm, nm_toks))
                for t in nm_toks:
                    self._token_to_entity_idxs.setdefault(t, set()).add(idx)
            self._entity_names_info.append(name_entries)

        self._unit_tokens: list[set[str]] = [set(_content_tokens(u.get("clean_text", ""))) for u in self.text_units]
        self._unit_title_norms: list[str] = [norm_vi_key(u.get("page_title", "")) for u in self.text_units]

    def _cosine_top_k(self, mat: np.ndarray, query_vec: list[float], top_k: int) -> list[tuple[int, float]]:
        if mat.shape[0] == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        if q.shape[0] != mat.shape[1]:
            raise ValueError(f"Query vector dim {q.shape[0]} != index dim {mat.shape[1]}")
        qnorm = float(np.linalg.norm(q))
        if qnorm > 0:
            q = q / qnorm
        scores = mat @ q
        k = min(top_k, mat.shape[0])
        idxs = np.argsort(-scores)[:k]
        return [(int(i), round(float(scores[i]), 4)) for i in idxs]

    def search_local(
        self,
        query: str,
        query_vec: list[float],
        *,
        top_k_units: int = 8,
        top_k_entities: int = 8,
    ) -> dict[str, Any]:
        """Truy xuất Local GraphRAG: khớp thực thể giữ dấu + cosine đoạn văn + bung 1-hop dữ kiện & quan hệ."""
        q_norm = norm_vi_key(query)
        q_tokens = _content_tokens(query)
        q_tok_set = set(q_tokens)
        q_lookup_toks = q_tok_set | {t for t in re.findall(r"\w+", q_norm) if t not in _VI_STOPWORDS}
        backend_lower = str(self.manifest.get("embedding_backend", "")).lower()
        is_transformers = backend_lower.startswith("transformers")

        # 1) Rank candidate entities via inverted token index (O(|matched|) instead of O(|entities|))
        candidate_idxs: set[int] = set()
        for tok in q_lookup_toks:
            candidate_idxs.update(self._token_to_entity_idxs.get(tok, ()))
        scored_entities: list[tuple[float, bool, int, dict[str, Any]]] = []
        for ent_idx in candidate_idxs:
            ent = self.entities[ent_idx]
            best = 0.0
            exact_matched = False
            best_overlap = 0
            for nm_norm, nm_toks in self._entity_names_info[ent_idx]:
                if re.search(rf"(?<!\w){re.escape(nm_norm)}(?!\w)", q_norm):
                    bonus = 3.0 + min(1.5, 0.2 * len(nm_norm.split()))
                    if bonus > best:
                        best = bonus
                        exact_matched = True
                        best_overlap = max(best_overlap, max(1, len(nm_toks)))
                elif q_tok_set and nm_toks:
                    ov = len(q_tok_set & nm_toks)
                    if ov:
                        cov_e = ov / max(1, len(nm_toks))
                        cov_q = ov / max(1, len(q_tok_set))
                        f1 = 2.0 * cov_e * cov_q / (cov_e + cov_q)
                        if f1 > best:
                            best = f1
                            best_overlap = max(best_overlap, ov)
            if best > 0:
                if best >= 0.5 and ent.get("label") in {"CayTrong", "GiongCay"}:
                    best *= 1.08
                scored_entities.append((round(best, 4), exact_matched, best_overlap, ent))

        scored_entities.sort(key=lambda x: (-x[0], x[3].get("entity_key", "")))
        top_entities = [
            {**ent, "match_score": sc, "exact_match": ex, "overlap_tokens": ov}
            for sc, ex, ov, ent in scored_entities[:top_k_entities]
        ]

        # 2) Vector search trên :DoanVanBan + boost nhẹ cho unit thuộc trang thực thể khớp
        matched_titles_norm = {norm_vi_key(e.get("ten", "")) for e in top_entities}
        vec_hits = self._cosine_top_k(self.unit_embeddings, query_vec, max(top_k_units * 10, 60))
        reranked_units: list[tuple[float, float, float, dict[str, Any]]] = []
        for idx, cos_sc in vec_hits:
            u = self.text_units[idx]
            u_toks = self._unit_tokens[idx]
            lex = len(q_tok_set & u_toks) / max(1, len(q_tok_set)) if q_tok_set else 0.0
            if is_transformers and cos_sc < 0.78 and not (cos_sc >= 0.72 and lex > 0):
                continue
            title_boost = 0.35 if self._unit_title_norms[idx] in matched_titles_norm else 0.0
            total_sc = round(cos_sc + 0.35 * lex + title_boost, 4)
            if total_sc <= 0.05:
                continue
            reranked_units.append((total_sc, round(float(cos_sc), 4), round(float(lex), 4), u))
        reranked_units.sort(key=lambda x: -x[0])
        top_units = [{**u, "score": sc, "cos_score": cs, "lex_score": lx} for sc, cs, lx, u in reranked_units[:top_k_units]]

        # 3) Graph expansion 1-hop + 2-hop có chọn lọc (thay thế vật tư & phân loại họ/chi)
        anchor_keys = {e["entity_key"] for e in top_entities}
        expanded_anchor_keys = set(anchor_keys)
        seen_rel_sigs: set[tuple[str, str, str]] = set()
        expanded_rels: list[dict[str, Any]] = []

        def _add_rel(r: dict[str, Any]) -> None:
            sig = (r["src_key"], r["rel_type"], r["dst_key"])
            if sig not in seen_rel_sigs:
                seen_rel_sigs.add(sig)
                expanded_rels.append(r)

        for ak in anchor_keys:
            for r in self.rels_by_key.get(ak, []):
                _add_rel(r)

        sub_intent = bool(q_tok_set & {"thay", "thế", "tương", "đương", "hoạt", "chất", "dưỡng", "thuốc", "phân", "cùng"})
        has_material_anchor = any(e.get("label") in {"SanPhamVatTu", "HoatChatDuongChat"} for e in top_entities)
        tax_intent = bool(q_tok_set & {"họ", "chi", "loài", "bộ", "phân", "loại"})
        has_tax_anchor = any(e.get("label") == "PhanLoaiSinhHoc" and e.get("entity_key") != "taxon:plantae" for e in top_entities)

        extra_2hop: list[str] = []
        if has_material_anchor or sub_intent:
            for ak in anchor_keys:
                for r in self.rels_by_key.get(ak, []):
                    if r.get("rel_type") not in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                        continue
                    mid = r["dst_key"] if r["src_key"] == ak else r["src_key"]
                    if mid and mid not in expanded_anchor_keys:
                        extra_2hop.append(mid)
                    for r2 in self.rels_by_key.get(mid, []):
                        if r2.get("rel_type") not in {"CHUA_HOAT_CHAT", "CUNG_CAP_DUONG_CHAT"}:
                            continue
                        _add_rel(r2)
                        hop2 = r2["dst_key"] if r2["src_key"] == mid else r2["src_key"]
                        if hop2 and hop2 not in expanded_anchor_keys:
                            extra_2hop.append(hop2)

        if has_tax_anchor or tax_intent:
            for ak in anchor_keys:
                if ak == "taxon:plantae":
                    continue
                for r in self.rels_by_key.get(ak, []):
                    if r.get("rel_type") not in {"THUOC_PHAN_LOAI", "BAO_GOM"}:
                        continue
                    hop1 = r["dst_key"] if r["src_key"] == ak else r["src_key"]
                    if not hop1 or hop1 == "taxon:plantae":
                        continue
                    if hop1 not in expanded_anchor_keys:
                        extra_2hop.append(hop1)
                    for r2 in self.rels_by_key.get(hop1, []):
                        if r2.get("rel_type") not in {"THUOC_PHAN_LOAI", "BAO_GOM"}:
                            continue
                        hop2 = r2["dst_key"] if r2["src_key"] == hop1 else r2["src_key"]
                        if hop2 and hop2 != "taxon:plantae":
                            _add_rel(r2)
                            if hop2 not in expanded_anchor_keys:
                                extra_2hop.append(hop2)

        for k2 in dict.fromkeys(extra_2hop):
            if len(expanded_anchor_keys) >= len(anchor_keys) + 25:
                break
            expanded_anchor_keys.add(k2)

        seen_fids: set[str] = set()
        expanded_facts: list[dict[str, Any]] = []
        for ak in expanded_anchor_keys:
            for f in self.facts_by_subject.get(ak, []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)
            for f in self.facts_by_concept.get(ak, []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)
        for u in top_units:
            for f in self.facts_by_unit.get(u["unit_id"], []):
                if f["fact_id"] not in seen_fids:
                    seen_fids.add(f["fact_id"])
                    expanded_facts.append(f)

        ranked_facts = score_and_filter_facts(query, expanded_facts, top_entities, top_units, top_k_facts=20)
        ranked_rels = score_and_sort_relationships(query, expanded_rels, top_entities, top_k_rels=25)

        return {
            "entities": top_entities,
            "text_units": top_units,
            "facts": ranked_facts,
            "relationships": ranked_rels,
        }

    def search_global(
        self,
        query: str,
        query_vec: list[float],
        *,
        top_k_communities: int = 6,
        level: int | None = None,
    ) -> list[dict[str, Any]]:
        """Truy xuất Global GraphRAG trên các báo cáo cộng đồng Tầng 6 (:CongDong)."""
        if not self.communities:
            return []
        l1_count = sum(1 for c in self.communities if c.get("level") == 1)
        eff_level = 1 if (level is None and l1_count >= top_k_communities) else level
        backend_lower = str(self.manifest.get("embedding_backend", "")).lower()
        is_transformers = backend_lower.startswith("transformers")
        q_toks = set(_content_tokens(query))
        cos_hits = self._cosine_top_k(self.community_embeddings, query_vec, len(self.communities))
        scored: list[tuple[float, float, float, dict[str, Any]]] = []
        for idx, cos_sc in cos_hits:
            comm = self.communities[idx]
            if eff_level is not None and comm.get("level") != eff_level:
                continue
            hay = " ".join([
                comm.get("tieu_de", ""),
                comm.get("tom_tat", ""),
                " ".join(comm.get("target_entities", [])),
                " ".join(comm.get("sau_benh_chinh", [])),
            ])
            c_toks = set(_content_tokens(hay))
            lex = len(q_toks & c_toks) / max(1, len(q_toks)) if q_toks else 0.0
            if is_transformers and cos_sc < 0.78 and not (cos_sc >= 0.72 and lex > 0):
                continue
            total = round(cos_sc + 0.3 * lex, 4)
            if total <= 0.05:
                continue
            scored.append((total, round(float(cos_sc), 4), round(float(lex), 4), comm))
        scored.sort(key=lambda x: (bool(x[3].get("taxonomy_only", False)), -x[0], -x[3].get("do_quan_trong", 0.0)))
        return [{**c, "score": sc, "cos_score": cs, "lex_score": lx} for sc, cs, lx, c in scored[:top_k_communities]]
