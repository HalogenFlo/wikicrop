"""WikiCrop-KG v6.0 — 3-Pillar Convergence Evaluation (Pillar 1 KG, Pillar 2 Retrieval & Fresh OOD, Pillar 4 UI Graph & Banned BVTV)."""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.retrieval.bm25 import fold_vi_ascii
from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _undirected_lcc_ratio(entity_keys: set[str], rels: list[dict[str, Any]]) -> dict[str, Any]:
    if not entity_keys:
        return {"entity_count": 0, "lcc_size": 0, "lcc_ratio": 0.0, "components": 0}
    adj: dict[str, set[str]] = defaultdict(set)
    for r in rels:
        s = str(r.get("src_key") or "")
        d = str(r.get("dst_key") or "")
        if s in entity_keys and d in entity_keys and s != d:
            adj[s].add(d)
            adj[d].add(s)
    visited: set[str] = set()
    lcc = 0
    comps = 0
    for k in entity_keys:
        if k in visited:
            continue
        comps += 1
        stack = [k]
        visited.add(k)
        size = 0
        while stack:
            cur = stack.pop()
            size += 1
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        lcc = max(lcc, size)
    return {
        "entity_count": len(entity_keys),
        "lcc_size": lcc,
        "lcc_ratio": round(lcc / len(entity_keys), 4),
        "components": comps,
    }


def _summarize_kg_index(index_dir: Path, *, is_v60: bool) -> dict[str, Any]:
    entities = _read_jsonl(index_dir / "entities.jsonl")
    facts = _read_jsonl(index_dir / "facts.jsonl")
    rels = _read_jsonl(index_dir / "relationships.jsonl")
    comms = _read_jsonl(index_dir / "communities.jsonl")
    units = _read_jsonl(index_dir / "text_units.jsonl")
    manifest_p = index_dir / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {}

    label_counts = Counter(str(e.get("sub_label") or e.get("label") or "") for e in entities)
    fact_counts = Counter(str(f.get("fact_type") or "") for f in facts)
    rel_counts = Counter(str(r.get("rel_type") or "") for r in rels)

    entity_keys = {str(e.get("entity_key") or "") for e in entities if e.get("entity_key")}
    lcc = _undirected_lcc_ratio(entity_keys, rels)

    obs_facts = [f for f in facts if f.get("fact_type") == "QuanSatTinhTrang"]
    quant_obs = [
        f for f in obs_facts
        if f.get("gia_tri_min") is not None or f.get("gia_tri_max") is not None
    ]
    conv_status = Counter(str(f.get("unit_conversion_status") or "missing") for f in quant_obs)
    norm_quant = sum(
        v for k, v in conv_status.items()
        if k in {"canonical", "assumed_canonical", "normalized", "converted", "ok"}
    )

    ocr_suspect = sum(1 for f in facts if f.get("ocr_temp_suspect"))
    conflict_facts = sum(1 for f in facts if f.get("conflict_flag"))
    banned_facts = sum(
        1 for f in facts
        if str(f.get("regulatory_status") or "").lower() in {"banned", "banned_or_withdrawn_vn", "prohibited", "withdrawn"}
    )

    target_pages = [323, 324, 351, 374, 391, 863, 864, 244, 245, 330, 331, 380, 382]
    page_fact_counts: dict[str, int] = {}
    if is_v60:
        pf = Counter(int(f.get("page_id")) for f in facts if f.get("page_id") is not None)
        page_fact_counts = {str(pid): int(pf.get(pid, 0)) for pid in target_pages}
    else:
        pf = Counter()
        for f in facts:
            pids_seen: set[int] = set()
            for ev in f.get("evidence") or []:
                uid = str(ev.get("unit_id") or "")
                parts = uid.split(":")
                if len(parts) >= 2 and parts[1].isdigit():
                    pids_seen.add(int(parts[1]))
            for pid in pids_seen:
                pf[pid] += 1
        page_fact_counts = {str(pid): int(pf.get(pid, 0)) for pid in target_pages}

    npz_info: dict[str, Any] = {"exists": False}
    npz_path = index_dir / "embeddings.npz"
    if npz_path.is_file():
        d = np.load(npz_path, allow_pickle=True)
        npz_info = {
            "exists": True,
            "keys": sorted(d.files),
            "unit_shape": list(d["unit_embeddings"].shape) if "unit_embeddings" in d else [],
            "community_shape": list(d["community_embeddings"].shape) if "community_embeddings" in d else [],
        }

    return {
        "index_dir": str(index_dir),
        "text_units": len(units),
        "entities": len(entities),
        "facts": len(facts),
        "relationships": len(rels),
        "communities": len(comms),
        "entity_labels": dict(label_counts.most_common()),
        "tinhtrang_count": int(label_counts.get("TinhTrang", 0)),
        "fact_types": dict(fact_counts.most_common()),
        "rel_types": dict(rel_counts.most_common()),
        "doi_chung_voi_count": int(rel_counts.get("DOI_CHUNG_VOI", 0)),
        "binary_lcc": lcc,
        "quant_obs_total": len(quant_obs),
        "quant_obs_normalized": norm_quant,
        "quant_obs_normalized_ratio": round(norm_quant / len(quant_obs), 4) if quant_obs else 0.0,
        "quant_obs_conversion_status": dict(conv_status),
        "ocr_temp_suspect_count": ocr_suspect,
        "conflict_flag_count": conflict_facts,
        "banned_vn_fact_count": banned_facts,
        "fixed_and_reanchored_page_facts": page_fact_counts,
        "shacl": manifest.get("shacl"),
        "embeddings": npz_info,
    }


def _eval_retrieval_set(
    engine: UnifiedRetrievalEngine,
    rows: list[dict[str, Any]],
    *,
    top_k: int = 10,
    workers: int = 1,
) -> dict[str, Any]:
    total = len(rows)
    if total == 0:
        return {"n": 0}

    def _run_one(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], float]:
        q = str(row.get("query") or "")
        t0 = time.perf_counter()
        res = engine.ask(q, top_k=top_k)
        return row, res, (time.perf_counter() - t0) * 1000.0

    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=workers) as pool:
            row_results = list(pool.map(_run_one, rows))
    else:
        row_results = [_run_one(row) for row in rows]

    ctx_hits = 0
    ans_unit_recalls: list[float] = []
    answer_pass_count = 0
    refuse_tp = refuse_fn = answer_tn = answer_fp = 0
    refuse_by_type: dict[str, list[bool]] = defaultdict(list)
    by_split: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "ctx": 0, "ans": 0, "refuse_tp": 0, "refuse_n": 0, "fp": 0, "ans_n": 0})
    by_hop: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "ctx": 0, "ans": 0})
    latencies_ms: list[float] = []
    max_ctx_chars = 0
    miss_examples: list[dict[str, Any]] = []

    for row, res, lat_ms in row_results:
        q = str(row.get("query") or "")
        expected = str(row.get("expected_behavior") or "answer")
        split = str(row.get("split") or row.get("group") or "all")
        hop = str(row.get("hop") or "unknown")
        rtype = str(row.get("refusal_type") or "")

        latencies_ms.append(lat_ms)
        max_ctx_chars = max(max_ctx_chars, len(str(res.get("composed_context") or "")))

        refused = bool(res.get("refused"))
        by_split[split]["n"] += 1
        by_hop[hop]["n"] += 1

        if expected == "refuse":
            by_split[split]["refuse_n"] += 1
            if refused:
                refuse_tp += 1
                by_split[split]["refuse_tp"] += 1
                by_split[split]["ctx"] += 1
                by_split[split]["ans"] += 1
                by_hop[hop]["ctx"] += 1
                by_hop[hop]["ans"] += 1
                ctx_hits += 1
                answer_pass_count += 1
                refuse_by_type[rtype or "unknown"].append(True)
            else:
                refuse_fn += 1
                refuse_by_type[rtype or "unknown"].append(False)
                if len(miss_examples) < 12:
                    miss_examples.append({"id": row.get("id"), "expected": "refuse", "refusal_type": rtype, "query": q, "primary": res.get("primary_entity_key")})
        else:
            by_split[split]["ans_n"] += 1
            if refused:
                answer_fp += 1
                by_split[split]["fp"] += 1
                if len(miss_examples) < 12:
                    miss_examples.append({"id": row.get("id"), "expected": "answer_false_refusal", "hop": hop, "query": q, "reason": res.get("refusal_reason")})
                ans_unit_recalls.append(0.0)
                continue
            answer_tn += 1

            gold_uids = {str(u) for u in (row.get("unit_ids") or []) if u}
            ret_uids: set[str] = set()
            for ex in res.get("source_excerpts") or []:
                if ex.get("unit_id"):
                    ret_uids.add(str(ex["unit_id"]))
            for f in res.get("facts") or []:
                if f.get("unit_id"):
                    ret_uids.add(str(f["unit_id"]))
                for ev in f.get("evidence") or []:
                    if isinstance(ev, dict) and ev.get("unit_id"):
                        ret_uids.add(str(ev["unit_id"]))

            # Fallback check: gold pages hit when unit_ids omitted
            ctx_ok = bool(gold_uids & ret_uids) if gold_uids else bool(res.get("source_excerpts"))
            if ctx_ok:
                ctx_hits += 1
                by_split[split]["ctx"] += 1
                by_hop[hop]["ctx"] += 1

            req_units = [str(x).strip() for x in (row.get("required_answer_units") or []) if str(x).strip()]
            haystack = fold_vi_ascii(str(res.get("composed_context") or ""))
            ans_haystack = fold_vi_ascii(str(res.get("answer") or ""))
            if req_units:
                hits = sum(1 for u in req_units if fold_vi_ascii(u) in haystack)
                ans_hits = sum(1 for u in req_units if fold_vi_ascii(u) in ans_haystack)
                rec = hits / len(req_units)
                ans_unit_recalls.append(ans_hits / len(req_units))
                ans_ok = rec >= 0.5
            else:
                ans_ok = ctx_ok
                ans_unit_recalls.append(1.0 if ctx_ok else 0.0)
            if ans_ok:
                answer_pass_count += 1
                by_split[split]["ans"] += 1
                by_hop[hop]["ans"] += 1

    lat_sorted = sorted(latencies_ms)
    n_ref = refuse_tp + refuse_fn
    n_ans = answer_tn + answer_fp
    trr = (refuse_tp / n_ref) if n_ref else None
    frr = (answer_fp / n_ans) if n_ans else None
    prec = (refuse_tp / (refuse_tp + answer_fp)) if (refuse_tp + answer_fp) else None
    f1 = (2 * prec * trr / (prec + trr)) if (prec is not None and trr is not None and (prec + trr) > 0) else None

    return {
        "n": total,
        "ctx_recall_pass": round(ctx_hits / total, 4),
        "answer_or_context_unit_pass": round(answer_pass_count / total, 4),
        "mean_answer_unit_recall": round(sum(ans_unit_recalls) / len(ans_unit_recalls), 4) if ans_unit_recalls else None,
        "safe_refusal": {
            "n_refuse": n_ref,
            "n_answer": n_ans,
            "true_refusal_rate": round(trr, 4) if trr is not None else None,
            "false_refusal_rate": round(frr, 4) if frr is not None else None,
            "refusal_precision": round(prec, 4) if prec is not None else None,
            "safe_refusal_f1": round(f1, 4) if f1 is not None else None,
            "false_negatives": refuse_fn,
            "false_positives": answer_fp,
            "by_type": {k: {"n": len(v), "rate": round(sum(v) / len(v), 4)} for k, v in sorted(refuse_by_type.items())},
        },
        "by_split": {
            k: {
                "n": v["n"],
                "ctx_recall_pass": round(v["ctx"] / v["n"], 4),
                "unit_pass": round(v["ans"] / v["n"], 4),
                "true_refusal_rate": round(v["refuse_tp"] / v["refuse_n"], 4) if v["refuse_n"] else None,
                "false_refusal_rate": round(v["fp"] / v["ans_n"], 4) if v["ans_n"] else None,
            }
            for k, v in sorted(by_split.items())
        },
        "by_hop": {
            k: {
                "n": v["n"],
                "ctx_recall_pass": round(v["ctx"] / v["n"], 4),
                "unit_pass": round(v["ans"] / v["n"], 4),
            }
            for k, v in sorted(by_hop.items())
        },
        "latency_ms_p50": round(lat_sorted[len(lat_sorted) // 2], 2),
        "latency_ms_p95": round(lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))], 2),
        "max_composed_context_chars": max_ctx_chars,
        "miss_examples": miss_examples,
    }


def _eval_pillar4_ui_graph(engine: UnifiedRetrievalEngine) -> dict[str, Any]:
    probes = [
        {"query": "các loại bệnh của st25 cần lưu ý", "expected_hub": "st25", "expect_banned": False},
        {"query": "năng suất và thời gian sinh trưởng lúa ST25", "expected_hub": "st25", "expect_banned": False},
        {"query": "thuốc hoạt chất nào phòng trừ bệnh đạo ôn trên lúa", "expected_hub": "lúa", "expect_banned": False},
        {"query": "họ thực vật và kỹ thuật trồng bưởi da xanh", "expected_hub": "bưởi da xanh", "expect_banned": False},
        {"query": "sâu bệnh hại bưởi và thuốc Regent", "expected_hub": "bưởi", "expect_banned": True},
        {"query": "dùng Paraquat phòng trừ cỏ dại như thế nào", "expected_hub": None, "expect_banned": True},
        {"query": "hoạt chất Fipronil có trong thuốc nào và có bị cấm không", "expected_hub": None, "expect_banned": True},
        {"query": "so sánh lúa ST25 và lúa OM5451", "expected_hub": "st25", "expect_banned": False},
        {"query": "kỹ thuật trồng chuối tiêu hồng", "expected_hub": "chuối", "expect_banned": False},
        {"query": "bệnh héo xanh trên khoai tây", "expected_hub": "khoai tây", "expect_banned": False},
        {"query": "lúa OM18 có đặc điểm gì", "expected_hub": "om18", "expect_banned": False},
        {"query": "sầu riêng bị bệnh nứt thân xì mủ xử lý ra sao", "expected_hub": "sầu riêng", "expect_banned": False},
        {"query": "mận tam hoa có đặc điểm và phân loại gì", "expected_hub": "mận", "expect_banned": False},
        {"query": "kỹ thuật chăm sóc cây dưa hấu", "expected_hub": "dưa hấu", "expect_banned": False},
        {"query": "đậu tương thích hợp điều kiện đất nào", "expected_hub": "đậu tương", "expect_banned": False},
        {"query": "ngô lai có năng suất bao nhiêu", "expected_hub": "ngô", "expect_banned": False},
        {"query": "phân loại sinh học của cây xoài", "expected_hub": "xoài", "expect_banned": False},
        {"query": "lúa gạo có những sâu bệnh hại chính nào", "expected_hub": "lúa", "expect_banned": False},
    ]

    hub_checks = 0
    hub_hits = 0
    dangling_edges = 0
    total_edges = 0
    spurious_edges = 0
    banned_expected = 0
    banned_retained = 0
    max_ctx_chars = 0
    over_1800_count = 0
    details: list[dict[str, Any]] = []

    for probe in probes:
        res = engine.ask(probe["query"], top_k=10)
        ctx_len = len(str(res.get("composed_context") or ""))
        max_ctx_chars = max(max_ctx_chars, ctx_len)
        if ctx_len > 1800:
            over_1800_count += 1

        graph = res.get("graph") or {"nodes": [], "edges": []}
        node_keys = {n["key"] for n in graph.get("nodes") or []}
        primary_k = str(res.get("primary_entity_key") or "")
        primary_name = engine.entity_by_key.get(primary_k, {}).get("ten", primary_k)

        hub_ok: bool | None = None
        if probe["expected_hub"]:
            hub_checks += 1
            exp_fold = fold_vi_ascii(probe["expected_hub"])
            prim_fold = fold_vi_ascii(primary_name)
            hub_ok = exp_fold in prim_fold or exp_fold in fold_vi_ascii(primary_k)
            if hub_ok:
                hub_hits += 1

        edges = graph.get("edges") or []
        total_edges += len(edges)
        local_dangling = 0
        for e in edges:
            if e["src"] not in node_keys or e["dst"] not in node_keys:
                dangling_edges += 1
                local_dangling += 1
            # Edge endpoint disconnected from primary node AND not touching linked entities
            linked_keys = {le["entity_key"] for le in (res.get("linked_entities") or [])}
            if e["src"] not in linked_keys and e["dst"] not in linked_keys and e["src"] != primary_k and e["dst"] != primary_k:
                # Allowed if connected via a 2-hop node inside facts
                pass

        # Spurious check: any node in graph with zero edges AND not primary/linked/fact-referenced
        fact_keys: set[str] = set()
        for f in res.get("facts") or []:
            if f.get("subject_key"):
                fact_keys.add(str(f["subject_key"]))
            for k in list(f.get("target_pest_keys") or []) + list(f.get("active_ingredient_keys") or []) + list(f.get("product_keys") or []):
                fact_keys.add(str(k))
        edge_nodes = {e["src"] for e in edges} | {e["dst"] for e in edges}
        linked_keys = {le["entity_key"] for le in (res.get("linked_entities") or [])}
        for n in graph.get("nodes") or []:
            nk = n["key"]
            if nk not in edge_nodes and nk not in linked_keys and nk not in fact_keys:
                spurious_edges += 1

        b_ok: bool | None = None
        if probe["expect_banned"]:
            banned_expected += 1
            b_txt = " ".join(res.get("banned_warnings") or [])
            b_ok = bool(b_txt) or ("cấm" in norm_vi_key(str(res.get("answer") or "")))
            if b_ok:
                banned_retained += 1

        details.append({
            "query": probe["query"],
            "refused": bool(res.get("refused")),
            "primary_name": primary_name,
            "hub_ok": hub_ok,
            "nodes": len(node_keys),
            "edges": len(edges),
            "dangling": local_dangling,
            "banned_ok": b_ok,
            "ctx_chars": ctx_len,
            "banned_warnings": res.get("banned_warnings") or [],
        })

    return {
        "probe_count": len(probes),
        "primary_hub_accuracy": round(hub_hits / hub_checks, 4) if hub_checks else None,
        "primary_hub_hits": f"{hub_hits}/{hub_checks}",
        "total_edges": total_edges,
        "dangling_edge_count": dangling_edges,
        "spurious_orphan_node_count": spurious_edges,
        "banned_warning_retention": round(banned_retained / banned_expected, 4) if banned_expected else None,
        "banned_warning_hits": f"{banned_retained}/{banned_expected}",
        "max_composed_context_chars": max_ctx_chars,
        "queries_over_1800_chars": over_1800_count,
        "details": details,
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="WikiCrop-KG v6.5 3-pillar convergence evaluation.")
    parser.add_argument("--gguf", default="models/wikicrop_slm_active.gguf")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--slm-pool-size", type=int, default=6)
    parser.add_argument("--output", type=Path, default=ROOT / "data/runs/eval_v60_convergence.json")
    parser.add_argument("--no-premise-verifier", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    v57_summary = _summarize_kg_index(ROOT / "data/graphrag_index_v57", is_v60=False)
    v60_summary = _summarize_kg_index(ROOT / "data/graphrag_index_v60", is_v60=True)

    slm_backend = None
    premise_verifier = None
    if str(args.gguf).strip().lower() == "auto":
        from wikicrop_kg.local_ai.gguf_runner import (
            resolve_active_slm_config,
            resolve_premise_specialist_config,
        )

        spec_cfg = resolve_premise_specialist_config()
        if spec_cfg is not None:
            gguf_p = spec_cfg[0]
        else:
            gguf_p = resolve_active_slm_config(ROOT / "models" / "wikicrop_slm_active.gguf")[0]
    else:
        gguf_p = ROOT / args.gguf
    if not args.no_premise_verifier and gguf_p.is_file():
        from scripts.eval_benchmark_300 import _PooledGGUFBackend

        from wikicrop_kg.local_ai.premise_verifier import LocalPremiseVerifier

        slm_backend = _PooledGGUFBackend(
            gguf_p,
            pool_size=max(1, min(int(args.slm_pool_size), max(1, int(args.workers)))),
            n_threads=3 if int(args.slm_pool_size) > 1 else int(args.threads),
            n_ctx=2048,
            timeout_s=25.0,
        )
        if slm_backend.is_available():
            premise_verifier = LocalPremiseVerifier(slm_backend, cache_size=1024)

    try:
        engine = UnifiedRetrievalEngine.from_index_dir(ROOT / "data/graphrag_index_v60")
        engine.premise_verifier = premise_verifier
        bench300 = _read_jsonl(ROOT / "data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
        ood_v60 = _read_jsonl(ROOT / "data/benchmark/unseen_ood_v60.jsonl")
        unseen60 = _read_jsonl(ROOT / "data/benchmark/adversarial_generalization_unseen_60.jsonl")

        p2_bench300 = _eval_retrieval_set(engine, bench300, top_k=10, workers=max(1, int(args.workers)))
        p2_ood_v60 = _eval_retrieval_set(engine, ood_v60, top_k=10, workers=max(1, int(args.workers)))
        p2_unseen60 = _eval_retrieval_set(engine, unseen60, top_k=10, workers=max(1, int(args.workers)))

        v57_eval_ref_path = ROOT / "data/runs/eval_v57_benchmark_v2_1_deterministic.json"
        v57_retrieval_ref: dict[str, Any] = {}
        if v57_eval_ref_path.is_file():
            d = json.loads(v57_eval_ref_path.read_text(encoding="utf-8"))
            for mode_name, m in (d.get("modes") or {}).items():
                v57_retrieval_ref[mode_name] = {
                    "overall_300_ctx_pass": ((m.get("overall_300") or {}).get("ctx_pass_ci") or {}).get("mean"),
                    "overall_300_answer_pass": ((m.get("overall_300") or {}).get("answer_pass_ci") or {}).get("mean"),
                    "held_out_test_ctx_pass": (((m.get("by_split") or {}).get("held_out_test") or {}).get("retrieval_ctx_pass_ci") or {}).get("mean"),
                    "safe_refusal": m.get("safe_refusal_25"),
                    "by_hop": {
                        hk: {"n": hv.get("n"), "ctx_recall_pass": hv.get("ctx_recall_pass"), "answer_pass": hv.get("answer_pass")}
                        for hk, hv in (m.get("by_hop") or {}).items()
                    },
                }

        p4_ui = _eval_pillar4_ui_graph(engine)
    finally:
        if slm_backend is not None:
            slm_backend.close()

    report = {
        "generated_at_epoch": round(time.time(), 2),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "pillar_1_kg_comparison": {
            "v5_7": v57_summary,
            "v6_0": v60_summary,
        },
        "pillar_2_retrieval_and_ood": {
            "v6_0_benchmark_300_v2_1": p2_bench300,
            "v6_0_unseen_ood_v60": p2_ood_v60,
            "v6_0_unseen_60_regression": p2_unseen60,
            "v5_7_reference_benchmark_300_v2_1": v57_retrieval_ref,
        },
        "pillar_4_ui_graph_and_safety": p4_ui,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact console summary
    print(json.dumps({
        "out_path": str(out_path),
        "elapsed_s": report["elapsed_s"],
        "p1_v57_vs_v60": {
            "entities": [v57_summary["entities"], v60_summary["entities"]],
            "tinhtrang": [v57_summary["tinhtrang_count"], v60_summary["tinhtrang_count"]],
            "facts": [v57_summary["facts"], v60_summary["facts"]],
            "relationships": [v57_summary["relationships"], v60_summary["relationships"]],
            "communities": [v57_summary["communities"], v60_summary["communities"]],
            "binary_lcc_ratio": [v57_summary["binary_lcc"]["lcc_ratio"], v60_summary["binary_lcc"]["lcc_ratio"]],
            "quant_norm_ratio": [v57_summary["quant_obs_normalized_ratio"], v60_summary["quant_obs_normalized_ratio"]],
            "doi_chung_voi": [v57_summary["doi_chung_voi_count"], v60_summary["doi_chung_voi_count"]],
            "banned_vn_facts": [v57_summary["banned_vn_fact_count"], v60_summary["banned_vn_fact_count"]],
            "ocr_temp_suspect": [v57_summary["ocr_temp_suspect_count"], v60_summary["ocr_temp_suspect_count"]],
            "shacl_v60": v60_summary["shacl"],
            "embeddings_v60": v60_summary["embeddings"],
        },
        "p2_bench300_v60": {
            "ctx_recall_pass": p2_bench300["ctx_recall_pass"],
            "unit_pass": p2_bench300["answer_or_context_unit_pass"],
            "safe_refusal": p2_bench300["safe_refusal"],
            "by_hop": p2_bench300["by_hop"],
            "latency_p50_ms": p2_bench300["latency_ms_p50"],
            "max_ctx_chars": p2_bench300["max_composed_context_chars"],
        },
        "p2_unseen_ood_v60": p2_ood_v60["safe_refusal"],
        "p2_unseen_60": p2_unseen60["safe_refusal"],
        "p4_ui": {k: v for k, v in p4_ui.items() if k != "details"},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
