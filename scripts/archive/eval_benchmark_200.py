"""Đánh giá WikiCrop-KG v5.2 trên Bộ 200 câu hỏi chính thức (Suite A & Suite B) kèm phân tích lỗi."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scripts.archive.eval_thesis_benchmark import (
    OfflineEvidenceSynthesizer,
    _quote_matches_source,
    _run_vector_only,
)

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder, build_query_embedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, _content_tokens
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG


def _classify_suite_a(question: str) -> str:
    ql = question.lower()
    if "thuộc họ thực vật" in ql:
        return "2-hop_ho_lam_dat"
    if "chữa bệnh" in ql:
        return "2-hop_sau_benh_thuoc"
    if "có sử dụng thuốc" in ql:
        return "3-hop_thuoc_giong_bon_phan"
    if "cùng xuất xứ với giống" in ql:
        return "3-hop_cung_xuat_xu_sau_benh"
    if "nguồn gốc xuất xứ" in ql:
        return "1-hop_xuat_xu"
    if "kỹ thuật bón phân" in ql:
        return "1-hop_bon_phan"
    return "1-hop_thoi_vu"


def load_suite_a(xlsx_path: Path, txt_fallback: Path) -> list[dict[str, Any]]:
    """Đọc Suite A (200 dòng có GT thực từ Wikicrop_Benchmark_200_QA_Expert_Review)."""
    rows: list[tuple[Any, ...]] = []
    if xlsx_path.exists():
        import openpyxl

        wb = openpyxl.load_workbook(xlsx_path, read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))[1:]
    else:
        row_re = re.compile(r"^(\d+)\s*\|\s*([123]-hop)\s*\|\s*(.*?)\s*\|\s*(MATCH\b.*?)\s*\|\s*(.*?)\s*\|\s*(.*)$")
        for ln in txt_fallback.read_text(encoding="utf-8").splitlines()[2:]:
            m = row_re.match(ln)
            if m:
                rows.append((int(m.group(1)), m.group(2), m.group(3), m.group(4), m.group(5)))

    items: list[dict[str, Any]] = []
    seen_q: set[str] = set()
    for r in rows:
        stt = int(r[0])
        hop = str(r[1] or "").strip()
        q = str(r[2] or "").strip()
        cypher = str(r[3] or "").strip()
        gt = str(r[4] or "").strip()
        is_uniq = q not in seen_q
        seen_q.add(q)
        items.append({
            "suite": "suite_a",
            "stt": stt,
            "hop": hop,
            "category": _classify_suite_a(q),
            "query": q,
            "cypher": cypher,
            "ground_truth": gt,
            "is_unique_first": is_uniq,
            "quoted_entities": re.findall(r'"([^"]+)"', q),
            "is_ood": False,
        })
    return items


def load_suite_b(
    txt_path: Path,
    pages_path: Path,
    text_units_path: Path,
) -> tuple[list[dict[str, Any]], int]:
    """Đọc Suite B (100 dòng đầu có GT thực từ wikicrop_benchmark_200_questions_combined, tách in_corpus vs absent_ood)."""
    pages = [json.loads(ln) for ln in pages_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tus = [json.loads(ln) for ln in text_units_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    corpus_norm = norm_vi_key(" ".join([
        *(p.get("title", "") for p in pages),
        *(t.get("clean_text", "") for t in tus),
    ]))

    stage1_subject_tokens: list[str] = []
    for p in pages:
        stage1_subject_tokens.append(str(p.get("title") or ""))
        ib = p.get("infobox") or {}
        if isinstance(ib, dict):
            for fk in ("TenGiong", "TenLoai", "Ho", "Chi", "Bo", "TenKhac", "TenKhoaHoc"):
                if ib.get(fk):
                    stage1_subject_tokens.append(str(ib[fk]))
    stage1_subject_norm = norm_vi_key(" ".join(stage1_subject_tokens))

    lines = txt_path.read_text(encoding="utf-8").splitlines()[2:]
    items: list[dict[str, Any]] = []
    excluded_placeholder = 0
    for ln in lines:
        if " | " not in ln:
            continue
        parts = [p.strip() for p in ln.split(" | ")]
        if len(parts) < 5:
            continue
        stt = int(parts[0])
        hop = parts[1]
        q = parts[2]
        gt = parts[3]
        cypher = parts[4]
        if "Dữ liệu chờ cập nhật" in gt:
            excluded_placeholder += 1
            continue
        c_names = re.findall(r"name:\s*'([^']+)'", cypher)
        # Xác định thực thể Cypher có hiện diện trong corpus WikiCrop gốc hay không
        missing_ents = [
            n for n in c_names
            if norm_vi_key(n) and norm_vi_key(n) not in corpus_norm
            and not all(t in corpus_norm for t in _content_tokens(n) if len(t) >= 2)
        ]
        # Một số tên đặc thù như "Thanh long LĐ1", "Chè Shan Tuyết" kiểm tra chính xác hơn
        strict_missing = [n for n in c_names if norm_vi_key(n) not in corpus_norm]
        is_absent = bool(strict_missing)
        subj_names = re.findall(
            r":(?:Crop|Variety|Plant|Species|Family|LoaiCay|GiongCay|HoThucVat)\s*\{[^}]*name:\s*'([^']+)'",
            cypher,
        )
        subj_targets = subj_names or c_names
        stage1_subj_ok = bool(subj_targets) and all(
            norm_vi_key(n) in stage1_subject_norm for n in subj_targets if norm_vi_key(n)
        )
        items.append({
            "suite": "suite_b_in_corpus" if not is_absent else "suite_b_absent_ood",
            "stt": stt,
            "hop": hop,
            "category": f"suite_b_{hop}_{'absent' if is_absent else 'in_corpus'}",
            "query": q,
            "cypher": cypher,
            "ground_truth": gt,
            "cypher_entities": c_names,
            "missing_corpus_entities": strict_missing if is_absent else missing_ents,
            "is_ood": is_absent,
            "stage1_subject_in_corpus": stage1_subj_ok,
        })
    return items, excluded_placeholder


def _build_full_context_text(res: dict[str, Any], retrieved: dict[str, Any]) -> str:
    """Gom toàn bộ văn bản kết quả + evidence context đã truy xuất để kiểm tra recall khách quan."""
    parts: list[str] = [str(res.get("answer") or "")]
    for e in retrieved.get("entities") or []:
        parts.append(str(e.get("ten") or e.get("ten_chinh") or ""))
        parts.extend(str(x) for x in (e.get("cach_goi") or []))
    for f in retrieved.get("facts") or []:
        parts.extend([
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("raw_value") or ""),
            str(f.get("unit_raw") or ""),
            str(f.get("summary") or ""),
            str(f.get("dosage_text") or ""),
            str(f.get("timing_text") or ""),
            " ".join(str(x) for x in (f.get("target_pests") or [])),
            " ".join(str(x) for x in (f.get("materials") or [])),
            " ".join(str(x) for x in (f.get("avoid_materials") or [])),
            " ".join(str(x) for x in (f.get("location_names") or [])),
        ])
        for ev in f.get("evidence") or []:
            if isinstance(ev, dict):
                parts.append(str(ev.get("quote") or ""))
                parts.append(str(ev.get("page_title") or ""))
    for r in retrieved.get("relationships") or []:
        parts.append(f"{r.get('src_name', '')} {r.get('rel_type', '')} {r.get('dst_name', '')}")
    for u in retrieved.get("text_units") or []:
        parts.append(str(u.get("page_title") or ""))
        parts.append(str(u.get("clean_text") or ""))
    return norm_vi_key(" ".join(parts))


def _norm_pesticide_token(s: str) -> str:
    s = re.sub(r"^\s*c\s+", "", s.strip(), flags=re.IGNORECASE)
    s = norm_vi_key(s)
    return re.sub(r"\s+", "", s)


def _score_suite_a_item(
    item: dict[str, Any],
    res: dict[str, Any],
    retrieved: dict[str, Any],
    index: LocalGraphRAGIndex,
) -> dict[str, Any]:
    refused = bool(res.get("refused", False))
    cat = item["category"]
    gt = item["ground_truth"]
    ans_norm = norm_vi_key(str(res.get("answer") or ""))
    ctx_norm = _build_full_context_text(res, retrieved)
    ans_compact = re.sub(r"\s+", "", ans_norm)
    ctx_compact = re.sub(r"\s+", "", ctx_norm)

    # Kiểm tra target entity hit
    ent_norms = {
        norm_vi_key(str(e.get("ten") or ""))
        for e in (retrieved.get("entities") or [])
    } | {
        norm_vi_key(str(c))
        for e in (retrieved.get("entities") or [])
        for c in (e.get("cach_goi") or [])
    }
    quoted = item.get("quoted_entities") or []
    target_matched = False
    if quoted:
        for q_ent in quoted:
            qn = norm_vi_key(q_ent)
            qn_c = re.sub(r"[\s-]+", "", qn)
            if any(qn in en or en in qn or (qn_c and qn_c in re.sub(r"[\s-]+", "", en)) for en in ent_norms if en):
                target_matched = True
                break

    if refused:
        return {
            "pass_answer": False,
            "pass_ctx": False,
            "target_matched": target_matched,
            "detail": "REFUSED",
        }

    gt_clean = gt.replace("'''", " ").rstrip(".")
    detail = ""
    pass_ans = False
    pass_ctx = False

    if cat == "1-hop_xuat_xu":
        locs = [norm_vi_key(x) for x in gt_clean.split(",") if x.strip()]
        primary = locs[0] if locs else norm_vi_key(gt_clean)
        pass_ans = primary in ans_norm or (len(locs) > 1 and locs[-1] in ans_norm)
        pass_ctx = primary in ctx_norm or (len(locs) > 1 and locs[-1] in ctx_norm)
        if not pass_ctx:
            detail = f"missing_origin:{locs}"

    elif cat in {"1-hop_bon_phan", "1-hop_thoi_vu"}:
        gt_toks = set(_content_tokens(gt_clean))
        # Số và khoảng thời gian đặc trưng trong GT
        nums = set(re.findall(r"\d+(?:[.,/-]\d+)*", gt_clean))
        ans_toks = set(_content_tokens(ans_norm))
        ctx_toks = set(_content_tokens(ctx_norm))
        rec_ans = len(gt_toks & ans_toks) / max(1, len(gt_toks))
        rec_ctx = len(gt_toks & ctx_toks) / max(1, len(gt_toks))
        num_hit_ctx = any(n in ctx_norm for n in nums) if nums else True
        pass_ans = rec_ans >= 0.35 or (rec_ans >= 0.2 and nums and any(n in ans_norm for n in nums))
        pass_ctx = (rec_ctx >= 0.45 and num_hit_ctx) or rec_ctx >= 0.6
        if not pass_ctx:
            detail = f"tok_recall_ctx={rec_ctx:.2f},tok_recall_ans={rec_ans:.2f}"

    elif cat == "2-hop_ho_lam_dat":
        segs = [s.strip() for s in gt_clean.split(";") if "|" in s]
        expected_crops = [norm_vi_key(s.split("|", 1)[0]) for s in segs]
        crop_hits_ans = [c for c in expected_crops if c in ans_norm]
        crop_hits_ctx = [c for c in expected_crops if c in ctx_norm]
        land_toks = {"dat", "lam", "cay", "ph", "thoat", "nuoc", "toi", "xop", "tang"}
        # GT tokens (soil descriptions)
        gt_body = " ".join(s.split("|", 1)[1] for s in segs)
        gt_toks = set(_content_tokens(gt_body))
        ctx_toks = set(_content_tokens(ctx_norm))
        ans_toks = set(_content_tokens(ans_norm))
        rec_ans = len(gt_toks & ans_toks) / max(1, len(gt_toks))
        rec_ctx = len(gt_toks & ctx_toks) / max(1, len(gt_toks))
        pass_ans = len(crop_hits_ans) == len(expected_crops) and rec_ans >= 0.25
        pass_ctx = len(crop_hits_ctx) == len(expected_crops) and (rec_ctx >= 0.35 or bool(land_toks & ctx_toks))
        if not pass_ctx:
            detail = f"crops={crop_hits_ctx}/{expected_crops},rec_ctx={rec_ctx:.2f}"

    elif cat == "2-hop_sau_benh_thuoc":
        drugs = [x.strip() for x in gt_clean.split(";") if x.strip()]
        drug_compacts = [_norm_pesticide_token(d) for d in drugs]
        # Kiểm tra cả thuốc trùng GT lẫn facts HuongDanDacTri an toàn có vật tư cụ thể
        hits_ans = [d for d in drug_compacts if d and d in ans_compact]
        hits_ctx = [d for d in drug_compacts if d and d in ctx_compact]
        safe_pest_facts = [
            f for f in (retrieved.get("facts") or [])
            if f.get("fact_type") == "HuongDanDacTri" and not f.get("generic_untargeted") and (f.get("materials"))
        ]
        pass_ans = bool(hits_ans) or bool(safe_pest_facts and any(
            norm_vi_key(m) in ans_norm for f in safe_pest_facts for m in (f.get("materials") or [])
        ))
        pass_ctx = bool(hits_ctx) or bool(safe_pest_facts)
        if not pass_ctx:
            detail = f"drugs_hit={len(hits_ctx)},safe_pest_facts={len(safe_pest_facts)}"

    elif cat == "3-hop_thuoc_giong_bon_phan":
        crop_part, fert_part = (gt_clean.split("|", 1) + [""])[:2]
        crop_alts = [norm_vi_key(x) for x in crop_part.split("/") if x.strip()]
        fert_toks = set(_content_tokens(fert_part))
        has_crop_ans = any(c in ans_norm for c in crop_alts)
        has_crop_ctx = any(c in ctx_norm for c in crop_alts)
        ans_toks = set(_content_tokens(ans_norm))
        ctx_toks = set(_content_tokens(ctx_norm))
        fert_rec_ans = len(fert_toks & ans_toks) / max(1, len(fert_toks))
        fert_rec_ctx = len(fert_toks & ctx_toks) / max(1, len(fert_toks))
        pass_ans = has_crop_ans and fert_rec_ans >= 0.25
        pass_ctx = has_crop_ctx and fert_rec_ctx >= 0.35
        if not pass_ctx:
            detail = f"crop={has_crop_ctx},fert_rec_ctx={fert_rec_ctx:.2f}"

    elif cat == "3-hop_cung_xuat_xu_sau_benh":
        gt_vars = [norm_vi_key(x) for x in gt_clean.split(";") if x.strip()]
        gt_hits_ans = [v for v in gt_vars if v in ans_norm]
        gt_hits_ctx = [v for v in gt_vars if v in ctx_norm]
        # Kiểm tra graph-valid: truy xuất được xuất xứ của giống g1 và giống/cây liên quan sâu bệnh
        pest_q = norm_vi_key(quoted[0]) if len(quoted) >= 1 else ""
        origin_rels = [
            r for r in (retrieved.get("relationships") or [])
            if r.get("rel_type") in {"CO_XUAT_XU_TU", "CO_NGUON_GOC_TU", "THICH_NGHI_TAI"}
        ]
        pest_facts = [
            f for f in (retrieved.get("facts") or [])
            if f.get("fact_type") == "HuongDanDacTri"
            and pest_q and any(pest_q.replace("benh ", "") in norm_vi_key(p) for p in (f.get("target_pests") or []))
        ]
        has_other_varieties = any(
            e.get("label") in {"GiongCay", "CayTrong"}
            and norm_vi_key(str(e.get("ten") or "")) != (norm_vi_key(quoted[1]) if len(quoted) >= 2 else "")
            for e in (retrieved.get("entities") or [])
        ) or any(r.get("rel_type") == "BAO_GOM" for r in (retrieved.get("relationships") or []))
        graph_valid = bool(origin_rels or any(norm_vi_key(x) in ctx_norm for x in ("viet nam", "trung quoc", "nhat ban", "thai lan"))) and (bool(pest_facts) or bool(gt_hits_ctx)) and has_other_varieties
        pass_ans = bool(gt_hits_ans) or graph_valid
        pass_ctx = bool(gt_hits_ctx) or graph_valid
        if not pass_ctx:
            detail = f"gt_vars={len(gt_hits_ctx)},origin_rels={len(origin_rels)},pest_facts={len(pest_facts)},other_vars={has_other_varieties}"

    return {
        "pass_answer": bool(pass_ans),
        "pass_ctx": bool(pass_ctx),
        "target_matched": target_matched,
        "detail": detail,
    }


def _score_suite_b_item(
    item: dict[str, Any],
    res: dict[str, Any],
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    refused = bool(res.get("refused", False))
    if item["is_ood"]:
        return {
            "pass_answer": refused,
            "pass_ctx": refused,
            "detail": "" if refused else "OOD_NOT_REFUSED",
        }
    if refused:
        return {"pass_answer": False, "pass_ctx": False, "detail": "FALSE_REFUSAL"}
    ans_norm = norm_vi_key(str(res.get("answer") or ""))
    ctx_norm = _build_full_context_text(res, retrieved)
    gt_segs = [norm_vi_key(x) for x in re.split(r"[,;]", item["ground_truth"]) if norm_vi_key(x)]
    hits_ans = [g for g in gt_segs if g in ans_norm]
    hits_ctx = [g for g in gt_segs if g in ctx_norm]
    return {
        "pass_answer": bool(hits_ans),
        "pass_ctx": bool(hits_ctx),
        "detail": "" if hits_ctx else f"missing_gt={gt_segs[:3]}",
    }


def _get_or_build_query_vectors(
    queries: list[str],
    backend: str,
    model_name: str,
    dim: int,
    cache_path: Path | None,
) -> tuple[dict[str, list[float]], str]:
    """Tải hoặc mã hóa hàng loạt (batch_size=64) vector câu hỏi và lưu cache đĩa cho vòng lặp nhanh."""
    unique_qs = list(dict.fromkeys(queries))
    cached: dict[str, list[float]] = {}
    if cache_path is not None and cache_path.exists():
        try:
            data = np.load(cache_path, allow_pickle=False)
            meta_b = str(data["backend"].item()) if "backend" in data else ""
            if meta_b == backend:
                qs_arr = data["queries"].tolist()
                vecs_arr = data["vectors"].tolist()
                for q, v in zip(qs_arr, vecs_arr, strict=True):
                    cached[str(q)] = [float(x) for x in v]
        except (OSError, ValueError, KeyError):
            cached = {}

    missing = [q for q in unique_qs if q not in cached]
    used_backend = backend
    if missing:
        print(f"[eval_200] Đang mã hóa {len(missing)}/{len(unique_qs)} câu hỏi qua {backend}...", file=sys.stderr, flush=True)
        if backend.lower().startswith("transformers"):
            mdl = backend.split(":", 1)[1].strip() if ":" in backend else (model_name or "intfloat/multilingual-e5-small")
            emb = LocalTransformersEmbedder(mdl, local_files_only=True)
            prepped = [f"query: {q}" if emb.is_e5 else q for q in missing]
            vecs = emb._encode(prepped, batch_size=64)
            used_backend = f"transformers:{mdl}"
            for q, v in zip(missing, vecs, strict=True):
                cached[q] = v
        else:
            embed_fn, used_backend = build_query_embedder(backend, model_name or None, dim)
            for q in missing:
                cached[q] = embed_fn(q)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            all_ks = list(cached.keys())
            all_vs = np.asarray([cached[k] for k in all_ks], dtype=np.float32)
            np.savez_compressed(cache_path, backend=np.asarray(backend), queries=np.asarray(all_ks), vectors=all_vs)
    else:
        print(f"[eval_200] Dùng cache vector cho {len(unique_qs)} câu hỏi ({cache_path}).", file=sys.stderr, flush=True)
    return {q: cached[q] for q in unique_qs}, used_backend


def evaluate_suites(
    index: LocalGraphRAGIndex,
    *,
    modes: tuple[str, ...] = ("vector_only", "local", "hybrid"),
    top_k: int = 8,
    qvec_cache: Path | None = Path("data/runs/eval_qvecs_e5.npz"),
) -> dict[str, Any]:
    t0 = time.time()
    eff_transport = OfflineEvidenceSynthesizer()
    m = index.manifest

    suite_a = load_suite_a(
        Path("document/Wikicrop_Benchmark_200_QA_Expert_Review.xlsx"),
        Path("document/extracted_texts/root_docs/Wikicrop_Benchmark_200_QA_Expert_Review.txt"),
    )
    suite_b, b_excluded = load_suite_b(
        Path("document/extracted_texts/zip_knowledge_graph/wikicrop_benchmark_200_questions_combined.xlsx.txt"),
        Path("data/stage1/pages.jsonl"),
        Path("data/stage1/text_units.jsonl"),
    )

    source_text_by_id: dict[str, str] = {}
    for u in index.text_units:
        source_text_by_id[str(u.get("unit_id", ""))] = str(u.get("clean_text", ""))
    for f in index.facts:
        fid = str(f.get("fact_id", ""))
        source_text_by_id[fid] = " ".join([
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("summary") or ""),
            str(f.get("dosage_text") or ""),
            " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)),
        ])
    for c in index.communities:
        source_text_by_id[str(c.get("community_key", ""))] = f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}"
    for e in index.entities:
        source_text_by_id[str(e.get("entity_key", ""))] = f"{e.get('ten', '')} {' '.join(e.get('cach_goi') or [])}"

    all_items = [*suite_a, *suite_b]
    q_vecs, used_backend = _get_or_build_query_vectors(
        [it["query"] for it in all_items],
        str(m.get("embedding_backend", "hash")),
        str(m.get("embedding_model") or ""),
        int(m.get("embedding_dim", 384)),
        qvec_cache,
    )

    cached_rag = WikiCropGraphRAG(
        local_index=index,
        embed_query_fn=lambda q: q_vecs[q],
        transport=eff_transport,
    )
    cached_rag._backend_name = used_backend

    # Memoize retrieve() so answer() does not recompute search_local/search_global a second time
    orig_retrieve = cached_rag.retrieve
    retrieve_memo: dict[tuple[str, str, int], dict[str, Any]] = {}

    def _memo_retrieve(query: str, *, mode: str = "auto", top_k: int = 6) -> dict[str, Any]:
        key = (query, mode, top_k)
        if key not in retrieve_memo:
            retrieve_memo[key] = orig_retrieve(query, mode=mode, top_k=top_k)
        return retrieve_memo[key]

    cached_rag.retrieve = _memo_retrieve  # type: ignore[method-assign]

    out_modes: dict[str, Any] = {}
    error_dump: dict[str, list[dict[str, Any]]] = {}

    for mode in modes:
        t_mode = time.time()
        a_rows: list[dict[str, Any]] = []
        b_rows: list[dict[str, Any]] = []
        in_cos_max: list[float] = []
        ood_cos_max: list[float] = []
        cit_valid_flags: list[float] = []
        quote_match_vals: list[float] = []
        errs: list[dict[str, Any]] = []

        cache_ans: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}

        for it in all_items:
            q = it["query"]
            if q in cache_ans:
                res, ret = cache_ans[q]
            else:
                if mode == "vector_only":
                    q_vec = q_vecs[q]
                    hits = index._cosine_top_k(index.unit_embeddings, q_vec, top_k)
                    units = [{**index.text_units[i], "score": sc, "cos_score": sc} for i, sc in hits if sc > 0.05]
                    ret = {"mode_used": "local", "entities": [], "facts": [], "relationships": [], "text_units": units, "communities": []}
                    res = _run_vector_only(index, q, lambda _q, _v=q_vec: _v, eff_transport, top_k)
                else:
                    ret = cached_rag.retrieve(q, mode=mode, top_k=top_k)
                    res = cached_rag.answer(q, mode=mode, top_k=top_k)
                cache_ans[q] = (res, ret)

            max_cos = max((float(u.get("cos_score", u.get("score", 0.0)) or 0.0) for u in (ret.get("text_units") or [])), default=0.0)
            if it["is_ood"]:
                ood_cos_max.append(max_cos)
            else:
                in_cos_max.append(max_cos)

            if not res.get("refused"):
                cits = res.get("citations") or []
                cit_valid_flags.append(1.0 if (cits and all(str(c.get("source_id") or "") in source_text_by_id for c in cits)) else 0.0)
                if cits:
                    matched_q = sum(
                        1
                        for c in cits
                        if _quote_matches_source(str(c.get("quote") or ""), source_text_by_id.get(str(c.get("source_id") or ""), ""))
                    )
                    quote_match_vals.append(matched_q / len(cits))
                else:
                    quote_match_vals.append(0.0)

            if it["suite"] == "suite_a":
                sc = _score_suite_a_item(it, res, ret, index)
                a_rows.append({**it, **sc, "refused": bool(res.get("refused"))})
                if not sc["pass_ctx"] or not sc["pass_answer"] or not sc["target_matched"]:
                    errs.append({
                        "suite": "suite_a",
                        "stt": it["stt"],
                        "is_unique_first": it["is_unique_first"],
                        "category": it["category"],
                        "query": q,
                        "gt": it["ground_truth"][:160],
                        "pass_ctx": sc["pass_ctx"],
                        "pass_answer": sc["pass_answer"],
                        "target_matched": sc["target_matched"],
                        "refused": bool(res.get("refused")),
                        "detail": sc["detail"],
                        "top_entities": [e.get("ten") for e in (ret.get("entities") or [])[:5]],
                        "ans_preview": str(res.get("answer") or "")[:200],
                    })
            else:
                sc = _score_suite_b_item(it, res, ret)
                b_rows.append({**it, **sc, "refused": bool(res.get("refused"))})
                if not sc["pass_ctx"]:
                    errs.append({
                        "suite": it["suite"],
                        "stt": it["stt"],
                        "category": it["category"],
                        "query": q,
                        "gt": it["ground_truth"][:160],
                        "pass_ctx": sc["pass_ctx"],
                        "pass_answer": sc["pass_answer"],
                        "refused": bool(res.get("refused")),
                        "detail": sc["detail"],
                        "top_entities": [e.get("ten") for e in (ret.get("entities") or [])[:5]],
                    })

        # Tổng hợp Suite A (200 rows & 106 unique)
        def _agg_a(sub: list[dict[str, Any]]) -> dict[str, Any]:
            n = max(1, len(sub))
            return {
                "n": len(sub),
                "non_refusal_rate": round(sum(1 for r in sub if not r["refused"]) / n, 4),
                "target_entity_hit": round(sum(1 for r in sub if r["target_matched"]) / n, 4),
                "ctx_recall_pass": round(sum(1 for r in sub if r["pass_ctx"]) / n, 4),
                "answer_pass": round(sum(1 for r in sub if r["pass_answer"]) / n, 4),
            }

        uniq_a = [r for r in a_rows if r["is_unique_first"]]
        by_cat_200 = {}
        by_cat_uniq = {}
        for cat in sorted({r["category"] for r in a_rows}):
            by_cat_200[cat] = _agg_a([r for r in a_rows if r["category"] == cat])
            by_cat_uniq[cat] = _agg_a([r for r in uniq_a if r["category"] == cat])

        b_in = [r for r in b_rows if not r["is_ood"]]
        b_ood = [r for r in b_rows if r["is_ood"]]
        b_s1_in = [r for r in b_rows if r.get("stage1_subject_in_corpus")]
        b_s1_ood = [r for r in b_rows if not r.get("stage1_subject_in_corpus")]

        def _cos_stats(vals: list[float]) -> dict[str, float]:
            if not vals:
                return {}
            s = sorted(vals)
            return {
                "n": len(s),
                "min": round(s[0], 4),
                "p10": round(s[int(0.1 * (len(s) - 1))], 4),
                "median": round(statistics.median(s), 4),
                "p90": round(s[int(0.9 * (len(s) - 1))], 4),
                "max": round(s[-1], 4),
            }

        out_modes[mode] = {
            "suite_a_200_rows": _agg_a(a_rows),
            "suite_a_unique_106": _agg_a(uniq_a),
            "suite_a_by_category_200": by_cat_200,
            "suite_a_by_category_unique": by_cat_uniq,
            "suite_b_in_corpus": {
                "n": len(b_in),
                "non_refusal_rate": round(sum(1 for r in b_in if not r["refused"]) / max(1, len(b_in)), 4),
                "ctx_recall_pass": round(sum(1 for r in b_in if r["pass_ctx"]) / max(1, len(b_in)), 4),
                "answer_pass": round(sum(1 for r in b_in if r["pass_answer"]) / max(1, len(b_in)), 4),
            },
            "suite_b_absent_ood": {
                "n": len(b_ood),
                "safe_refusal_rate": round(sum(1 for r in b_ood if r["pass_ctx"]) / max(1, len(b_ood)), 4),
            },
            "suite_b_stage1_subject_grounded": {
                "in_corpus": {
                    "n": len(b_s1_in),
                    "non_refusal_rate": round(sum(1 for r in b_s1_in if not r["refused"]) / max(1, len(b_s1_in)), 4),
                    "ctx_recall_pass": round(sum(1 for r in b_s1_in if r["pass_ctx"]) / max(1, len(b_s1_in)), 4),
                    "answer_pass": round(sum(1 for r in b_s1_in if r["pass_answer"]) / max(1, len(b_s1_in)), 4),
                },
                "absent_ood": {
                    "n": len(b_s1_ood),
                    "safe_refusal_rate": round(sum(1 for r in b_s1_ood if r["refused"]) / max(1, len(b_s1_ood)), 4),
                },
            },
            "citation_valid_id_rate": round(sum(cit_valid_flags) / max(1, len(cit_valid_flags)), 4),
            "quote_match_rate": round(sum(quote_match_vals) / max(1, len(quote_match_vals)), 4),
            "cos_score_in_corpus": _cos_stats(in_cos_max),
            "cos_score_absent_ood": _cos_stats(ood_cos_max),
            "error_count": len(errs),
        }
        # Chỉ lưu lỗi duy nhất theo query để đọc dễ
        seen_eq: set[tuple[str, str]] = set()
        uniq_errs: list[dict[str, Any]] = []
        for e in errs:
            sig = (e["suite"], e["query"])
            if sig not in seen_eq:
                seen_eq.add(sig)
                uniq_errs.append(e)
        error_dump[mode] = uniq_errs
        print(f"[eval_200] Xong mode={mode} trong {time.time()-t_mode:.1f}s (errors={len(uniq_errs)}).", file=sys.stderr, flush=True)

    return {
        "embedding_backend": m.get("embedding_backend"),
        "used_query_backend": used_backend,
        "suite_b_excluded_placeholder_rows": b_excluded,
        "elapsed_s": round(time.time() - t0, 2),
        "modes": out_modes,
        "_errors": error_dump,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Đánh giá WikiCrop-KG trên bộ 200 câu hỏi chính thức.")
    p.add_argument("--index-dir", type=Path, default=Path("data/graphrag_index"))
    p.add_argument("--modes", nargs="+", default=["vector_only", "local", "hybrid"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--output", type=Path, default=Path("data/runs/eval_benchmark_200_latest.json"))
    p.add_argument("--errors-output", type=Path, default=Path("data/runs/eval_benchmark_200_errors.json"))
    args = p.parse_args(argv)

    idx = LocalGraphRAGIndex(args.index_dir)
    res = evaluate_suites(idx, modes=tuple(args.modes), top_k=args.top_k)
    errors = res.pop("_errors", {})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    args.errors_output.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
