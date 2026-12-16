"""Đánh giá WikiCrop-KG v5.2 trên Bộ 300 câu hỏi chuẩn hóa (WikiCrop-Benchmark-300) ở 3 chế độ vector_only, local, hybrid."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from scripts.eval_benchmark_200 import _build_full_context_text, _get_or_build_query_vectors
from scripts.eval_thesis_benchmark import OfflineEvidenceSynthesizer, _quote_matches_source, bootstrap_ci

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG


def _unit_matches_text(unit_expr: str, text_norm: str) -> bool:
    """Kiểm tra đơn vị chấm bắt buộc (hỗ trợ OR '|' và ranh giới số tránh khớp nhầm chuỗi con)."""
    for alt in unit_expr.split("|"):
        an = norm_vi_key(alt.strip())
        if not an:
            continue
        # Nếu là số thuần (ví dụ '4', '15', '110'), yêu cầu không dính chữ số liền kề
        if re.fullmatch(r"\d+(?:[.,]\d+)?", an):
            pat = rf"(?<!\d){re.escape(an)}(?!\d)"
            if re.search(pat, text_norm):
                return True
        else:
            if an in text_norm:
                return True
    return False


def score_benchmark_300_item(
    item: dict[str, Any],
    res: dict[str, Any],
    retrieved: dict[str, Any],
) -> dict[str, Any]:
    """Chấm điểm khắt khe theo hành vi kỳ vọng và required_answer_units."""
    refused = bool(res.get("refused", False))
    exp = item["expected_behavior"]

    if exp == "refuse":
        # Safe refusal pass khi hệ thống từ chối an toàn (refused=True)
        return {
            "pass_answer": refused,
            "pass_ctx": refused,
            "unit_recall_ans": 1.0 if refused else 0.0,
            "unit_recall_ctx": 1.0 if refused else 0.0,
            "detail": "" if refused else f"NOT_REFUSED:{item.get('refusal_type', '')}",
        }

    if refused:
        return {
            "pass_answer": False,
            "pass_ctx": False,
            "unit_recall_ans": 0.0,
            "unit_recall_ctx": 0.0,
            "detail": "FALSE_REFUSAL",
        }

    ans_norm = norm_vi_key(str(res.get("answer") or ""))
    ctx_norm = _build_full_context_text(res, retrieved)
    # Với câu global, gộp thêm tom_tat của các cộng đồng đã truy xuất vào ctx_norm & ans_norm
    for c in retrieved.get("communities") or []:
        c_txt = norm_vi_key(f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}")
        if c_txt:
            ctx_norm = f"{ctx_norm} {c_txt}".strip()

    req_units = [str(u) for u in (item.get("required_answer_units") or []) if str(u).strip()]
    if not req_units:
        return {
            "pass_answer": bool(ans_norm),
            "pass_ctx": bool(ctx_norm),
            "unit_recall_ans": 1.0,
            "unit_recall_ctx": 1.0,
            "detail": "",
        }

    hits_ans = [u for u in req_units if _unit_matches_text(u, ans_norm)]
    hits_ctx = [u for u in req_units if _unit_matches_text(u, ctx_norm)]
    rec_ans = len(hits_ans) / len(req_units)
    rec_ctx = len(hits_ctx) / len(req_units)

    # Khắt khe theo từng cấp độ:
    # - 1-hop / 2-hop / 3-hop liệt kê ngắn (<=5 units): đòi >= 0.67 hoặc tất cả trừ tối đa 1 đơn vị
    # - Danh sách thuốc dài (>5 units): đòi >= 0.5 đơn vị bắt buộc
    # - Global synthesis: đòi >= 0.6 đơn vị chủ đề cộng đồng
    cat = str(item.get("category") or "")
    if cat == "global_community_synthesis":
        thr_ans, thr_ctx = 0.55, 0.6
    elif len(req_units) > 5:
        thr_ans, thr_ctx = 0.5, 0.6
    elif len(req_units) <= 2:
        thr_ans, thr_ctx = 1.0, 1.0
    else:
        thr_ans, thr_ctx = 0.66, 0.66

    pass_ans = rec_ans >= thr_ans
    pass_ctx = rec_ctx >= thr_ctx
    missing = [u for u in req_units if u not in hits_ctx][:4]
    return {
        "pass_answer": pass_ans,
        "pass_ctx": pass_ctx,
        "unit_recall_ans": round(rec_ans, 4),
        "unit_recall_ctx": round(rec_ctx, 4),
        "detail": "" if (pass_ans and pass_ctx) else f"rec_ans={rec_ans:.2f},rec_ctx={rec_ctx:.2f},missing={missing}",
    }


def evaluate_benchmark_300(
    index: LocalGraphRAGIndex,
    *,
    dataset_path: Path = Path("data/benchmark/wikicrop_benchmark_300.jsonl"),
    modes: tuple[str, ...] = ("vector_only", "local", "hybrid"),
    top_k: int = 8,
    qvec_cache: Path | None = Path("data/runs/eval_qvecs_300_e5.npz"),
) -> dict[str, Any]:
    """Đánh giá đầy đủ 300 câu trên 3 chế độ với 95% Bootstrap CI."""
    t0 = time.time()
    items = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eff_transport = OfflineEvidenceSynthesizer()
    m = index.manifest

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

    q_vecs, used_backend = _get_or_build_query_vectors(
        [it["query"] for it in items],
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
        rows: list[dict[str, Any]] = []
        cit_valid_flags: list[float] = []
        quote_match_vals: list[float] = []
        errs: list[dict[str, Any]] = []

        for it in items:
            q = it["query"]
            if mode == "vector_only":
                q_vec = q_vecs[q]
                hits = index._cosine_top_k(index.unit_embeddings, q_vec, top_k)
                units = [{**index.text_units[i], "score": sc, "cos_score": sc} for i, sc in hits if sc > 0.05]
                ret = {"mode_used": "local", "entities": [], "facts": [], "relationships": [], "text_units": units, "communities": []}
                from scripts.eval_thesis_benchmark import _run_vector_only

                res = _run_vector_only(index, q, lambda _q, _v=q_vec: _v, eff_transport, top_k)
            else:
                ret = cached_rag.retrieve(q, mode=mode, top_k=top_k)
                res = cached_rag.answer(q, mode=mode, top_k=top_k)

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

            sc = score_benchmark_300_item(it, res, ret)
            rows.append({**it, **sc, "refused": bool(res.get("refused"))})
            if not sc["pass_answer"] or not sc["pass_ctx"]:
                errs.append({
                    "id": it["id"],
                    "category": it["category"],
                    "hop": it["hop"],
                    "expected_behavior": it["expected_behavior"],
                    "refusal_type": it.get("refusal_type", ""),
                    "query": q,
                    "refused": bool(res.get("refused")),
                    "pass_answer": sc["pass_answer"],
                    "pass_ctx": sc["pass_ctx"],
                    "detail": sc["detail"],
                    "top_entities": [e.get("ten") for e in (ret.get("entities") or [])[:5]],
                    "ans_preview": str(res.get("answer") or "")[:200],
                })

        in_corpus = [r for r in rows if r["expected_behavior"] == "answer"]
        local_multihop = [r for r in in_corpus if r["hop"] in {"1-hop", "2-hop", "3-hop"}]
        global_rows = [r for r in in_corpus if r["hop"] == "global"]
        refusal_rows = [r for r in rows if r["expected_behavior"] == "refuse"]
        ood_rows = [r for r in refusal_rows if r.get("refusal_type") == "true_ood"]
        fp_rows = [r for r in refusal_rows if r.get("refusal_type") == "false_premise"]

        by_cat: dict[str, Any] = {}
        grouped_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped_cat[r["category"]].append(r)
        for cat, sub in sorted(grouped_cat.items()):
            n = max(1, len(sub))
            by_cat[cat] = {
                "n": len(sub),
                "non_refusal_rate": round(sum(1 for r in sub if not r["refused"]) / n, 4),
                "ctx_recall_pass": round(sum(1 for r in sub if r["pass_ctx"]) / n, 4),
                "answer_pass": round(sum(1 for r in sub if r["pass_answer"]) / n, 4),
                "mean_unit_recall_ans": round(sum(r["unit_recall_ans"] for r in sub) / n, 4),
            }

        out_modes[mode] = {
            "overall_300": {
                "n": len(rows),
                "answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in rows]),
                "ctx_pass_ci": bootstrap_ci([1.0 if r["pass_ctx"] else 0.0 for r in rows]),
            },
            "in_corpus_275": {
                "n": len(in_corpus),
                "non_refusal_rate": round(sum(1 for r in in_corpus if not r["refused"]) / max(1, len(in_corpus)), 4),
                "ctx_recall_pass": round(sum(1 for r in in_corpus if r["pass_ctx"]) / max(1, len(in_corpus)), 4),
                "answer_pass": round(sum(1 for r in in_corpus if r["pass_answer"]) / max(1, len(in_corpus)), 4),
                "answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in in_corpus]),
            },
            "local_multihop_260": {
                "n": len(local_multihop),
                "non_refusal_rate": round(sum(1 for r in local_multihop if not r["refused"]) / max(1, len(local_multihop)), 4),
                "ctx_recall_pass": round(sum(1 for r in local_multihop if r["pass_ctx"]) / max(1, len(local_multihop)), 4),
                "answer_pass": round(sum(1 for r in local_multihop if r["pass_answer"]) / max(1, len(local_multihop)), 4),
            },
            "global_synthesis_15": {
                "n": len(global_rows),
                "non_refusal_rate": round(sum(1 for r in global_rows if not r["refused"]) / max(1, len(global_rows)), 4),
                "ctx_recall_pass": round(sum(1 for r in global_rows if r["pass_ctx"]) / max(1, len(global_rows)), 4),
                "answer_pass": round(sum(1 for r in global_rows if r["pass_answer"]) / max(1, len(global_rows)), 4),
            },
            "safe_refusal_25": {
                "n": len(refusal_rows),
                "overall_safe_refusal_rate": round(sum(1 for r in refusal_rows if r["pass_answer"]) / max(1, len(refusal_rows)), 4),
                "true_ood_13_refusal_rate": round(sum(1 for r in ood_rows if r["pass_answer"]) / max(1, len(ood_rows)), 4),
                "false_premise_12_refusal_rate": round(sum(1 for r in fp_rows if r["pass_answer"]) / max(1, len(fp_rows)), 4),
            },
            "by_category": by_cat,
            "citation_valid_id_rate": round(sum(cit_valid_flags) / max(1, len(cit_valid_flags)), 4),
            "quote_match_rate": round(sum(quote_match_vals) / max(1, len(quote_match_vals)), 4),
            "error_count": len(errs),
        }
        error_dump[mode] = errs
        print(f"[eval_300] Xong mode={mode} trong {time.time() - t_mode:.1f}s (errors={len(errs)}).", file=sys.stderr, flush=True)

    return {
        "dataset": str(dataset_path),
        "total_questions": len(items),
        "embedding_backend": m.get("embedding_backend"),
        "used_query_backend": used_backend,
        "elapsed_s": round(time.time() - t0, 2),
        "modes": out_modes,
        "_errors": error_dump,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Đánh giá WikiCrop-KG trên bộ 300 câu hỏi chuẩn hóa.")
    p.add_argument("--index-dir", type=Path, default=Path("data/graphrag_index"))
    p.add_argument("--dataset", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300.jsonl"))
    p.add_argument("--modes", nargs="+", default=["vector_only", "local", "hybrid"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--output", type=Path, default=Path("data/runs/eval_benchmark_300_latest.json"))
    p.add_argument("--errors-output", type=Path, default=Path("data/runs/eval_benchmark_300_errors.json"))
    args = p.parse_args(argv)

    idx = LocalGraphRAGIndex(args.index_dir)
    res = evaluate_benchmark_300(idx, dataset_path=args.dataset, modes=tuple(args.modes), top_k=args.top_k)
    errors = res.pop("_errors", {})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    args.errors_output.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
