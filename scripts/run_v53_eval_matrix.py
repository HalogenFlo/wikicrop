"""Chạy ma trận đánh giá tất định 2x2 kèm kiểm định McNemar và Paired Bootstrap CI."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.eval_benchmark_300 import evaluate_benchmark_300

from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Kiểm định McNemar hai phía chính xác trên hai cặp bất đồng (b: A=1,B=0; c: A=0,B=1)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p_one_side = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return round(min(1.0, 2.0 * p_one_side), 6)


def paired_comparison(
    a_map: dict[str, bool],
    b_map: dict[str, bool],
    item_ids: list[str] | None = None,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính chênh lệch ghép cặp, McNemar exact p-value và 95% Paired Bootstrap CI."""
    keys = item_ids if item_ids is not None else sorted(set(a_map) & set(b_map))
    pairs = [(bool(a_map[k]), bool(b_map[k])) for k in keys if k in a_map and k in b_map]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "p_value_mcnemar": 1.0}
    pass_a = sum(1 for x, _ in pairs if x) / n
    pass_b = sum(1 for _, y in pairs if y) / n
    both_pass = sum(1 for x, y in pairs if x and y)
    a_only = sum(1 for x, y in pairs if x and not y)
    b_only = sum(1 for x, y in pairs if not x and y)
    both_fail = sum(1 for x, y in pairs if not x and not y)

    rng = random.Random(seed)
    diffs: list[float] = []
    delta_vec = [int(x) - int(y) for x, y in pairs]
    for _ in range(n_resamples):
        sample = [delta_vec[rng.randrange(n)] for _ in range(n)]
        diffs.append(sum(sample) / n)
    diffs.sort()
    ci_lo = diffs[int(0.025 * (n_resamples - 1))]
    ci_hi = diffs[int(0.975 * (n_resamples - 1))]
    return {
        "n": n,
        "pass_rate_a": round(pass_a, 4),
        "pass_rate_b": round(pass_b, 4),
        "delta_a_minus_b": round(pass_a - pass_b, 4),
        "delta_95_bootstrap_ci": [round(ci_lo, 4), round(ci_hi, 4)],
        "discordant_a_only": a_only,
        "discordant_b_only": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "p_value_mcnemar": mcnemar_exact_pvalue(a_only, b_only),
    }


def main() -> int:
    idx_v52 = LocalGraphRAGIndex(Path("data/graphrag_index"))
    idx_v53 = LocalGraphRAGIndex(Path("data/graphrag_index_v53"))

    configs = [
        ("v52_on_v1", idx_v52, Path("data/benchmark/wikicrop_benchmark_300.jsonl"), Path("data/runs/eval_qvecs_300_e5.npz")),
        ("v52_on_v2", idx_v52, Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"), Path("data/runs/eval_qvecs_300_v2_e5.npz")),
        ("v53_on_v1", idx_v53, Path("data/benchmark/wikicrop_benchmark_300.jsonl"), Path("data/runs/eval_qvecs_300_e5.npz")),
        ("v53_on_v2", idx_v53, Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"), Path("data/runs/eval_qvecs_300_v2_e5.npz")),
    ]

    matrix: dict[str, Any] = {}
    pass_vectors: dict[tuple[str, str], dict[str, bool]] = {}
    meta_by_ds: dict[str, dict[str, dict[str, str]]] = {}

    for label, idx, ds_path, qcache in configs:
        print(f"[matrix] Running {label}...", file=sys.stderr, flush=True)
        res = evaluate_benchmark_300(
            idx,
            dataset_path=ds_path,
            modes=("vector_only", "local", "hybrid"),
            top_k=8,
            qvec_cache=qcache,
        )
        res.pop("_errors", None)
        meta_by_ds[label] = res.pop("_item_meta", {})
        for m_name, m_obj in (res.get("modes") or {}).items():
            pv = m_obj.pop("_item_pass", {})
            pass_vectors[(label, m_name)] = pv
        matrix[label] = res

    v2_meta = meta_by_ds.get("v53_on_v2", {})
    v2_held_ids = sorted(iid for iid, mp in v2_meta.items() if mp.get("split") == "held_out_test")
    v2_2hop_ids = sorted(iid for iid, mp in v2_meta.items() if mp.get("hop") == "2-hop")
    v2_3hop_ids = sorted(iid for iid, mp in v2_meta.items() if mp.get("hop") == "3-hop")
    v2_held_3hop_ids = sorted(iid for iid, mp in v2_meta.items() if mp.get("split") == "held_out_test" and mp.get("hop") == "3-hop")
    v2_in_corpus_ids = sorted(iid for iid, mp in v2_meta.items() if mp.get("expected_behavior") == "answer")

    matrix["statistical_comparisons"] = {
        "v53_vs_v52_hybrid_on_v1_300": paired_comparison(
            pass_vectors[("v53_on_v1", "hybrid")],
            pass_vectors[("v52_on_v1", "hybrid")],
        ),
        "v53_vs_v52_hybrid_on_v2_300": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v52_on_v2", "hybrid")],
        ),
        "v53_vs_v52_hybrid_on_v2_held_out_105": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v52_on_v2", "hybrid")],
            item_ids=v2_held_ids,
        ),
        "v53_hybrid_vs_vector_only_on_v2_300": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v53_on_v2", "vector_only")],
        ),
        "v53_hybrid_vs_vector_only_on_v2_held_out_105": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v53_on_v2", "vector_only")],
            item_ids=v2_held_ids,
        ),
        "v53_hybrid_vs_vector_only_on_v2_in_corpus_275": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v53_on_v2", "vector_only")],
            item_ids=v2_in_corpus_ids,
        ),
        "v53_hybrid_vs_vector_only_on_v2_cross_page_2hop_85": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v53_on_v2", "vector_only")],
            item_ids=v2_2hop_ids,
        ),
        "v53_hybrid_vs_vector_only_on_v2_cross_page_3hop_75": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v53_on_v2", "vector_only")],
            item_ids=v2_3hop_ids,
        ),
        "v53_hybrid_vs_vector_only_on_v2_held_out_3hop_26": paired_comparison(
            pass_vectors[("v53_on_v2", "hybrid")],
            pass_vectors[("v53_on_v2", "vector_only")],
            item_ids=v2_held_3hop_ids,
        ),
    }

    out_path = Path("data/runs/eval_v53_benchmark_v2_deterministic.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved deterministic 2x2 matrix to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
