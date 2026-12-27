"""WikiCrop-KG v7.0 post-patch read-only evaluation on sealed_test.jsonl (620 ID/OOD + 3 stub).

Strict safeguards:
- Verifies SHA-256 of tests/eval_v7/sealed_test.jsonl against manifest.sha256 before scoring.
- Reads existing calibration thresholds from data/ontology/semantic_router_config.json (NO sweep, NO overwrite).
- Writes ONLY to data/runs/eval_v70_postpatch_620.json (NEVER touches tests/eval_v7/sealed_eval_report.json).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from wikicrop_kg.core.contracts_v7 import DeterministicTieBreaker
from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.semantic_router import (
    _canonicalize_for_router,
    _get_proto_vectors,
    clear_proto_cache,
    load_router_config,
    register_default_embed_fn,
    route_query_v7,
)
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "tests" / "eval_v7"
INDEX_DIR = ROOT / "data" / "graphrag_index_v60"
OUT_PATH = ROOT / "data" / "runs" / "eval_v70_postpatch_620.json"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


def _score_ood_contrast(
    q_vec: list[float],
    ood_vecs: dict[str, list[list[float]]],
    *,
    top_k: int = 3,
) -> tuple[str | None, float, float, float]:
    """Return `(best_ood_domain, best_ood_score, in_domain_score, margin)`."""

    def _group_score(vecs: list[list[float]]) -> float:
        if not vecs:
            return 0.0
        sims = sorted((_cosine(q_vec, v) for v in vecs), reverse=True)
        k = min(top_k, len(sims))
        return sum(sims[:k]) / k

    in_sc = _group_score(ood_vecs.get("in_domain_agronomy") or [])
    best_dom: str | None = None
    best_ood = -1.0
    for dom, vecs in ood_vecs.items():
        if dom == "in_domain_agronomy":
            continue
        sc = _group_score(vecs)
        if sc > best_ood:
            best_ood = sc
            best_dom = dom
    return best_dom, best_ood, in_sc, best_ood - in_sc


def _clopper_pearson_upper_95(k: int, n: int) -> float:
    if n <= 0:
        return 1.0
    if k == 0:
        return 1.0 - (0.05 ** (1.0 / n))
    lo, hi = k / n, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        cdf = 0.0
        for i in range(k + 1):
            cdf += math.comb(n, i) * (mid**i) * ((1.0 - mid) ** (n - i))
        if cdf > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def _percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def main() -> int:
    import argparse
    import threading
    from concurrent.futures import ThreadPoolExecutor

    parser = argparse.ArgumentParser(description="Read-only post-patch evaluation on sealed_test.jsonl (620 rows).")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    eff_workers = max(1, int(args.workers))

    # 1. Verify sealed_test.jsonl SHA-256 BEFORE doing anything
    manifest = json.loads((EVAL_DIR / "manifest.sha256").read_text(encoding="utf-8"))
    for fname, exp_sha in manifest["sha256"].items():
        raw = (EVAL_DIR / fname).read_text(encoding="utf-8")
        act_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {exp_sha}, got {act_sha}")

    # 2. Read existing thresholds (strictly read-only — NO sweep, NO config overwrite)
    cfg_raw = load_router_config()
    cal_cfg = cfg_raw.get("calibration") or {}
    ood_min = float(cal_cfg.get("ood_min_e5", 0.85))
    ood_marg = float(cal_cfg.get("ood_contrast_margin_e5", 0.0))

    t_start = time.perf_counter()
    print(
        f"[1/3] Loading multilingual-e5-small & LocalGraphRAGIndex (read-only thresholds: ood_min={ood_min}, margin={ood_marg})...",
        flush=True,
    )
    embedder = LocalTransformersEmbedder("intfloat/multilingual-e5-small", local_files_only=True)

    emb_cache: dict[str, list[float]] = {}
    all_protos: list[str] = []
    for sec in ("mode_prototypes", "relation_groups", "trait_groups", "ood_domains", "query_intents"):
        grp = cfg_raw.get(sec) or {}
        for val in grp.values():
            items = val.get("prototypes_vi") if isinstance(val, dict) else val
            if isinstance(items, list):
                for p in items:
                    ps = str(p).strip()
                    if ps and ps not in emb_cache:
                        emb_cache[ps] = []
                        all_protos.append(ps)

    sealed_rows = _load_jsonl(EVAL_DIR / "sealed_test.jsonl")
    all_queries = [str(r["query"]).strip() for r in sealed_rows if str(r["query"]).strip()]
    to_batch = list(dict.fromkeys([_canonicalize_for_router(t) for t in (*all_protos, *all_queries) if t.strip()]))
    print(
        f"[1/3] Batch-encoding {len(to_batch)} unique canonical texts ({len(all_protos)} prototypes + {len(all_queries)} queries)...",
        flush=True,
    )
    batch_vecs = embedder._encode([f"query: {t}" for t in to_batch], batch_size=64)
    for t, v in zip(to_batch, batch_vecs, strict=True):
        emb_cache[t] = v

    _emb_lock = threading.Lock()

    def _fast_embed(text: str) -> list[float]:
        s = _canonicalize_for_router(text)
        v = emb_cache.get(s)
        if v is not None:
            return v
        with _emb_lock:
            v = emb_cache.get(s)
            if v is not None:
                return v
            v_new = embedder.embed_query(s)
            emb_cache[s] = v_new
            return v_new

    register_default_embed_fn(_fast_embed)
    clear_proto_cache()
    ood_sec = _get_proto_vectors(_fast_embed).get("ood_domains") or {}
    ood_vecs = ood_sec.get("raw", ood_sec)

    local_idx = LocalGraphRAGIndex(INDEX_DIR)
    rag = WikiCropGraphRAG(
        local_index=local_idx,
        embed_query_fn=_fast_embed,
        transport=OfflineEvidenceSynthesizer(embed_fn=_fast_embed),
        min_cosine=0.80,
    )

    # 3. Single read-only evaluation on sealed_test.jsonl
    print(f"[2/3] Evaluating {len(sealed_rows)} rows on post-patch v7.0 (workers={eff_workers})...", flush=True)
    tb = DeterministicTieBreaker()

    def _eval_row(row: dict[str, Any]) -> dict[str, Any]:
        lbl = row["label"]
        q = str(row["query"])
        if lbl == "stub":
            ctx = rag.retrieve(q, mode="hybrid", top_k=6)
            return {
                "kind": "stub",
                "data": {
                    "id": row["id"],
                    "query": q,
                    "response_status": ctx.get("response_status"),
                    "n_facts": len(ctx.get("facts") or []),
                    "n_excerpts": len(ctx.get("text_units") or []),
                },
            }
        if lbl not in {"id", "ood"}:
            return {"kind": "skip"}

        t0 = time.perf_counter()
        qv = _fast_embed(q)
        dom, ood_sc, _in_sc, margin = _score_ood_contrast(qv, ood_vecs, top_k=3)
        refused_l1 = ood_sc >= ood_min and margin >= ood_marg

        kg_refused = False
        kg_status = ""
        if not refused_l1:
            ans = rag.answer(q, mode="hybrid", top_k=6)
            kg_refused = bool(ans.get("refused"))
            kg_status = str(ans.get("response_status") or "")

        refused_ai0 = refused_l1 or kg_refused
        rd = route_query_v7(q, embed_fn=_fast_embed, tie_breaker=tb)
        refused_ai1 = refused_ai0 or (rd.status_hint is not None and rd.status_hint.value == "out_of_domain")
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "kind": lbl,
            "row": row,
            "q": q,
            "dom": dom,
            "ood_sc": ood_sc,
            "margin": margin,
            "refused_l1": refused_l1,
            "kg_status": kg_status,
            "refused_ai0": refused_ai0,
            "refused_ai1": refused_ai1,
            "lat_ms": lat_ms,
        }

    if eff_workers > 1:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            row_outs = list(pool.map(_eval_row, sealed_rows))
    else:
        row_outs = [_eval_row(r) for r in sealed_rows]

    l1_id_fr = 0
    l1_ood_tr = 0
    l1_far_tr = 0
    l1_near_tr = 0

    full_id_fr = 0
    full_ood_tr = 0
    full_far_tr = 0
    full_near_tr = 0

    id_total = 0
    ood_total = 0
    far_total = 0
    near_total = 0
    latencies_ms: list[float] = []
    symmetry_mismatches = 0
    false_reject_samples: list[dict[str, Any]] = []
    missed_ood_samples: list[dict[str, Any]] = []
    stub_results: list[dict[str, Any]] = []

    for out in row_outs:
        kind = out["kind"]
        if kind == "stub":
            stub_results.append(out["data"])
            continue
        if kind == "skip":
            continue
        row = out["row"]
        q = out["q"]
        dom = out["dom"]
        ood_sc = out["ood_sc"]
        margin = out["margin"]
        refused_l1 = out["refused_l1"]
        kg_status = out["kg_status"]
        refused_ai0 = out["refused_ai0"]
        refused_ai1 = out["refused_ai1"]
        if refused_ai0 != refused_ai1:
            symmetry_mismatches += 1
        latencies_ms.append(out["lat_ms"])

        if kind == "id":
            id_total += 1
            if refused_l1:
                l1_id_fr += 1
            if refused_ai0:
                full_id_fr += 1
                if len(false_reject_samples) < 10:
                    false_reject_samples.append({
                        "id": row["id"],
                        "query": q,
                        "layer": "L1" if refused_l1 else f"L2({kg_status})",
                        "dom": dom,
                        "ood_sc": round(ood_sc, 4),
                        "margin": round(margin, 4),
                    })
        else:
            ood_total += 1
            is_far = str(row.get("stratum") or "").startswith("far_ood")
            if is_far:
                far_total += 1
                if refused_l1:
                    l1_far_tr += 1
                if refused_ai0:
                    full_far_tr += 1
            else:
                near_total += 1
                if refused_l1:
                    l1_near_tr += 1
                if refused_ai0:
                    full_near_tr += 1
            if refused_l1:
                l1_ood_tr += 1
            if refused_ai0:
                full_ood_tr += 1
            elif len(missed_ood_samples) < 10:
                missed_ood_samples.append({
                    "id": row["id"],
                    "stratum": row.get("stratum"),
                    "query": q,
                    "dom": dom,
                    "ood_sc": round(ood_sc, 4),
                    "margin": round(margin, 4),
                    "kg_status": kg_status,
                })

    report = {
        "version": "v7.0-postpatch-r2",
        "note": "Read-only re-evaluation on sealed_test.jsonl without recalibration; sealed_eval_report.json untouched.",
        "embedding_model": "intfloat/multilingual-e5-small",
        "sealed_sha256": manifest["sha256"]["sealed_test.jsonl"],
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "thresholds_read_only": {
            "ood_min_e5": ood_min,
            "ood_contrast_margin_e5": ood_marg,
            "intent_rel_margin_e5": cal_cfg.get("intent_rel_margin_e5"),
            "temperature_T": cal_cfg.get("temperature_T"),
        },
        "sealed_test_layer1_e5_only": {
            "id_false_rejections": l1_id_fr,
            "id_frr": round(l1_id_fr / id_total, 4) if id_total else 0.0,
            "ood_true_rejections": l1_ood_tr,
            "ood_trr": round(l1_ood_tr / ood_total, 4) if ood_total else 0.0,
            "far_ood_trr": round(l1_far_tr / far_total, 4) if far_total else 0.0,
            "near_ood_trr": round(l1_near_tr / near_total, 4) if near_total else 0.0,
            "far_ood_counts": f"{l1_far_tr}/{far_total}",
            "near_ood_counts": f"{l1_near_tr}/{near_total}",
        },
        "sealed_test_full_two_layer_gate": {
            "id_total": id_total,
            "id_false_rejections": full_id_fr,
            "id_frr": round(full_id_fr / id_total, 4) if id_total else 0.0,
            "id_frr_95_upper_bound": round(_clopper_pearson_upper_95(full_id_fr, id_total), 4),
            "ood_total": ood_total,
            "ood_true_rejections": full_ood_tr,
            "ood_trr": round(full_ood_tr / ood_total, 4) if ood_total else 0.0,
            "far_ood_trr": round(full_far_tr / far_total, 4) if far_total else 0.0,
            "near_ood_trr": round(full_near_tr / near_total, 4) if near_total else 0.0,
            "far_ood_counts": f"{full_far_tr}/{far_total}",
            "near_ood_counts": f"{full_near_tr}/{near_total}",
            "ai0_ai1_refusal_symmetry_mismatches": symmetry_mismatches,
            "latency_p50_ms": round(_percentile(latencies_ms, 50), 2),
            "latency_p95_ms": round(_percentile(latencies_ms, 95), 2),
            "false_reject_samples": false_reject_samples,
            "missed_ood_samples": missed_ood_samples,
            "stub_results": stub_results,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[3/3] Wrote {OUT_PATH}", flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
