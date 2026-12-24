"""WikiCrop-KG v7 LTT Calibration (calibration.jsonl) & Single Sealed Evaluation (sealed_test.jsonl).

Evaluates BOTH:
- Layer 1: Pure `intfloat/multilingual-e5-small` semantic `ood_domains` contrast (top-3 prototype mean).
- Full v7 Two-Layer Gate: Layer 1 `ood_domains` contrast + Layer 2 fail-closed KG grounding gate
  via `LocalGraphRAGIndex` (real `data/graphrag_index_v60` + live E5-small embeddings), catching
  near-OOD unseen crops/cultivars as well as far-OOD non-agronomy queries.

Strict discipline:
- All threshold sweeps run EXCLUSIVELY on `tests/eval_v7/calibration.jsonl`.
- `tests/eval_v7/sealed_test.jsonl` SHA-256 is verified against `manifest.sha256` before scoring.
- Never modifies thresholds after inspecting `sealed_test.jsonl` results.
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
    _get_proto_vectors,
    _score_groups,
    clear_proto_cache,
    load_router_config,
    register_default_embed_fn,
    route_query_v7,
)
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "tests" / "eval_v7"
INDEX_DIR = ROOT / "data" / "graphrag_index_v60"
CFG_PATH = ROOT / "data" / "ontology" / "semantic_router_config.json"
REPORT_PATH = EVAL_DIR / "sealed_eval_report.json"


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
    """Exact 95% one-sided upper confidence bound for binomial proportion k/n."""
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


def main() -> None:
    # 1. Verify sealed_test.jsonl SHA-256 BEFORE doing anything
    manifest = json.loads((EVAL_DIR / "manifest.sha256").read_text(encoding="utf-8"))
    for fname, exp_sha in manifest["sha256"].items():
        raw = (EVAL_DIR / fname).read_text(encoding="utf-8")
        act_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if act_sha != exp_sha:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {exp_sha}, got {act_sha}")

    # 2. Load live multilingual-e5-small + real LocalGraphRAGIndex (read-only)
    t_start = time.perf_counter()
    print("[1/4] Loading multilingual-e5-small & LocalGraphRAGIndex...", flush=True)
    embedder = LocalTransformersEmbedder("intfloat/multilingual-e5-small", local_files_only=True)

    # Batch-encode all prototypes + unique queries once into a memoized embed_fn (15x faster on CPU)
    _emb_cache: dict[str, list[float]] = {}
    _cfg_raw = load_router_config()
    _all_protos: list[str] = []
    for _sec in ("mode_prototypes", "relation_groups", "trait_groups", "ood_domains", "query_intents"):
        _grp = _cfg_raw.get(_sec) or {}
        for _val in _grp.values():
            _items = _val.get("prototypes_vi") if isinstance(_val, dict) else _val
            if isinstance(_items, list):
                for _p in _items:
                    _ps = str(_p).strip()
                    if _ps and _ps not in _emb_cache:
                        _emb_cache[_ps] = []
                        _all_protos.append(_ps)
    _cal_rows = _load_jsonl(EVAL_DIR / "calibration.jsonl")
    _sealed_rows = _load_jsonl(EVAL_DIR / "sealed_test.jsonl")
    _all_queries = [str(r["query"]).strip() for r in (*_cal_rows, *_sealed_rows) if str(r["query"]).strip()]
    _to_batch = list(dict.fromkeys([*_all_protos, *_all_queries]))
    print(f"[1/4] Batch-encoding {len(_to_batch)} unique texts ({len(_all_protos)} prototypes + {len(_all_queries)} queries)...", flush=True)
    _batch_vecs = embedder._encode([f"query: {t}" for t in _to_batch], batch_size=64)
    for _t, _v in zip(_to_batch, _batch_vecs, strict=True):
        _emb_cache[_t] = _v

    def _fast_embed(text: str) -> list[float]:
        s = (text or "").strip()
        v = _emb_cache.get(s)
        if v is not None:
            return v
        v_new = embedder.embed_query(s)
        _emb_cache[s] = v_new
        return v_new

    register_default_embed_fn(_fast_embed)
    clear_proto_cache()
    proto_store = _get_proto_vectors(_fast_embed)
    ood_vecs = proto_store.get("ood_domains") or {}

    local_idx = LocalGraphRAGIndex(INDEX_DIR)
    rag = WikiCropGraphRAG(
        local_index=local_idx,
        embed_query_fn=_fast_embed,
        transport=OfflineEvidenceSynthesizer(),
        min_cosine=0.80,
    )
    print(f"[2/4] Loaded & embedded in {time.perf_counter() - t_start:.1f}s. Running LTT sweep on calibration.jsonl ({len(_cal_rows)} rows)...", flush=True)

    # 3. LTT Sweep on calibration.jsonl ONLY
    cal_rows = _cal_rows
    cal_features: list[dict[str, Any]] = []
    for row in cal_rows:
        q = str(row["query"])
        qv = _fast_embed(q)
        dom, ood_sc, in_sc, margin = _score_ood_contrast(qv, ood_vecs, top_k=3)
        cal_features.append({
            "label": row["label"],
            "stratum": row.get("stratum", ""),
            "query": q,
            "best_dom": dom,
            "ood_sc": ood_sc,
            "in_sc": in_sc,
            "margin": margin,
        })

    id_cal = [f for f in cal_features if f["label"] == "id"]
    ood_cal = [f for f in cal_features if f["label"] == "ood"]

    best_cfg = {"ood_min_e5": 0.80, "ood_contrast_margin_e5": 0.02, "cal_fr": len(id_cal), "cal_trr": 0.0}
    for ood_min in (0.76, 0.78, 0.80, 0.81, 0.82, 0.83, 0.84, 0.85, 0.86, 0.87, 0.88):
        for marg in (-0.01, 0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10):
            fr = sum(1 for f in id_cal if f["ood_sc"] >= ood_min and f["margin"] >= marg)
            tr = sum(1 for f in ood_cal if f["ood_sc"] >= ood_min and f["margin"] >= marg)
            trr = tr / len(ood_cal) if ood_cal else 0.0
            if fr == 0 and (best_cfg["cal_fr"] > 0 or trr > best_cfg["cal_trr"]):
                best_cfg = {
                    "ood_min_e5": ood_min,
                    "ood_contrast_margin_e5": marg,
                    "cal_fr": fr,
                    "cal_trr": round(trr, 4),
                }

    # Measure calibration intent entropy distribution under T=0.05
    cal_entropies: list[float] = []
    for f in id_cal[:80]:
        sc_map, used = _score_groups(f["query"], "query_intents", embed_fn=_fast_embed)
        if used and sc_map:
            vals = list(sc_map.values())
            mx = max(vals)
            exps = [math.exp((v - mx) / 0.05) for v in vals]
            z = sum(exps) or 1.0
            ps = [e / z for e in exps]
            h = -sum(p * math.log(max(p, 1e-12)) for p in ps) / math.log(len(ps))
            cal_entropies.append(h)

    cal_summary = {
        "n_id": len(id_cal),
        "n_ood": len(ood_cal),
        "selected_ood_min_e5": best_cfg["ood_min_e5"],
        "selected_ood_contrast_margin_e5": best_cfg["ood_contrast_margin_e5"],
        "cal_layer1_id_false_rejections": best_cfg["cal_fr"],
        "cal_layer1_ood_trr": best_cfg["cal_trr"],
        "cal_id_max_margin": round(max(f["margin"] for f in id_cal), 4),
        "cal_ood_min_margin": round(min(f["margin"] for f in ood_cal), 4),
        "cal_ood_median_margin": round(_percentile([f["margin"] for f in ood_cal], 50), 4),
        "cal_intent_entropy_p50": round(_percentile(cal_entropies, 50), 4),
        "cal_intent_entropy_p90": round(_percentile(cal_entropies, 90), 4),
    }

    # Write calibrated Layer 1 params back ONLY when calibration FR == 0
    cfg = load_router_config()
    cfg.setdefault("calibration", {})
    cfg["calibration"]["v7_ltt_measured"] = {
        "calibrated_on": "tests/eval_v7/calibration.jsonl",
        "embedding_model": "intfloat/multilingual-e5-small",
        **cal_summary,
    }
    if best_cfg["cal_fr"] == 0:
        cfg["calibration"]["ood_min_e5"] = best_cfg["ood_min_e5"]
        cfg["calibration"]["ood_contrast_margin_e5"] = best_cfg["ood_contrast_margin_e5"]
        cfg["calibration"]["temperature_T"] = 0.05
    CFG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    load_router_config.cache_clear()

    # 4. Single Sealed Test Run (NEVER tune after seeing these numbers!)
    print(f"[3/4] LTT selected: {best_cfg}. Running single sealed eval on sealed_test.jsonl ({len(_sealed_rows)} rows)...", flush=True)
    sealed_rows = _sealed_rows
    tb = DeterministicTieBreaker()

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

    for row in sealed_rows:
        lbl = row["label"]
        q = str(row["query"])
        if lbl == "stub":
            ctx = rag.retrieve(q, mode="hybrid", top_k=6)
            stub_results.append({
                "id": row["id"],
                "query": q,
                "response_status": ctx.get("response_status"),
                "n_facts": len(ctx.get("facts") or []),
                "n_excerpts": len(ctx.get("text_units") or []),
            })
            continue
        if lbl not in {"id", "ood"}:
            continue

        t0 = time.perf_counter()
        qv = _fast_embed(q)
        dom, ood_sc, _in_sc, margin = _score_ood_contrast(qv, ood_vecs, top_k=3)
        refused_l1 = ood_sc >= best_cfg["ood_min_e5"] and margin >= best_cfg["ood_contrast_margin_e5"]

        # Layer 2: real fail-closed KG grounding gate (no LLM call)
        kg_refused = False
        kg_status = ""
        if not refused_l1:
            ans = rag.answer(q, mode="hybrid", top_k=6)
            kg_refused = bool(ans.get("refused"))
            kg_status = str(ans.get("response_status") or "")

        refused_ai0 = refused_l1 or kg_refused
        rd = route_query_v7(q, embed_fn=_fast_embed, tie_breaker=tb)
        refused_ai1 = refused_ai0 or (rd.status_hint is not None and rd.status_hint.value == "out_of_domain")
        if refused_ai0 != refused_ai1:
            symmetry_mismatches += 1
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        if lbl == "id":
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
        "version": "v7.0",
        "embedding_model": "intfloat/multilingual-e5-small",
        "sealed_sha256": manifest["sha256"]["sealed_test.jsonl"],
        "calibration": cal_summary,
        "sealed_test_layer1_e5_only": {
            "id_false_rejections": l1_id_fr,
            "id_frr": round(l1_id_fr / id_total, 4) if id_total else 0.0,
            "ood_true_rejections": l1_ood_tr,
            "ood_trr": round(l1_ood_tr / ood_total, 4) if ood_total else 0.0,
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
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
