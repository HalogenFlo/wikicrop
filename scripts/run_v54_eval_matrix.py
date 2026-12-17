"""Chạy ma trận đánh giá tất định v5.2 / v5.3 / v5.4 trên Benchmark v2, v2.1 và v1 kèm McNemar exact p và 1,000-resample Paired Bootstrap 95% CI."""

from __future__ import annotations

import argparse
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
    """Tính chênh lệch ghép cặp, McNemar exact p-value và 1,000-resample Paired Bootstrap 95% CI."""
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


def run_v54_eval_matrix(
    *,
    v52_index_dir: Path = Path("data/graphrag_index"),
    v53_index_dir: Path = Path("data/graphrag_index_v53"),
    v54_index_dir: Path = Path("data/graphrag_index_v54"),
    v1_dataset: Path = Path("data/benchmark/wikicrop_benchmark_300.jsonl"),
    v2_dataset: Path = Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"),
    v21_dataset: Path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
    v1_qcache: Path = Path("data/runs/eval_qvecs_300_e5.npz"),
    v2_qcache: Path = Path("data/runs/eval_qvecs_300_v2_e5.npz"),
    v21_qcache: Path = Path("data/runs/eval_qvecs_300_v2_1_e5.npz"),
    modes: tuple[str, ...] = ("vector_only", "local", "hybrid"),
    top_k: int = 8,
    n_bootstrap: int = 1000,
    seed: int = 42,
    skip_missing: bool = False,
) -> dict[str, Any]:
    """Chạy ma trận đánh giá tất định v5.2 / v5.3 / v5.4 trên v2, v2.1 và v1."""
    index_specs = [
        ("v52", v52_index_dir),
        ("v53", v53_index_dir),
        ("v54", v54_index_dir),
    ]
    ds_specs = [
        ("v2_1", v21_dataset, v21_qcache),
        ("v2", v2_dataset, v2_qcache),
        ("v1", v1_dataset, v1_qcache),
    ]

    loaded_indexes: dict[str, LocalGraphRAGIndex] = {}
    for ver, idx_dir in index_specs:
        if not (idx_dir / "manifest.json").exists():
            if skip_missing:
                continue
            raise FileNotFoundError(f"Thiếu GraphRAG index {ver} tại {idx_dir}")
        loaded_indexes[ver] = LocalGraphRAGIndex(idx_dir)

    matrix: dict[str, Any] = {
        "matrix_config": {
            "versions": list(loaded_indexes.keys()),
            "datasets": [d for d, p, _qc in ds_specs if p.exists() or not skip_missing],
            "modes": list(modes),
            "top_k": top_k,
            "n_bootstrap": n_bootstrap,
            "seed": seed,
        },
    }
    pass_vectors: dict[tuple[str, str, str], dict[str, bool]] = {}
    meta_by_ds: dict[str, dict[str, dict[str, str]]] = {}

    for ver, idx in loaded_indexes.items():
        for ds_tag, ds_path, qcache in ds_specs:
            if not ds_path.exists():
                if skip_missing:
                    continue
                raise FileNotFoundError(f"Thiếu benchmark dataset {ds_tag} tại {ds_path}")
            label = f"{ver}_on_{ds_tag}"
            print(f"[v54_matrix] Running {label}...", file=sys.stderr, flush=True)
            res = evaluate_benchmark_300(
                idx,
                dataset_path=ds_path,
                modes=modes,
                top_k=top_k,
                qvec_cache=qcache,
            )
            res.pop("_errors", None)
            meta_by_ds[ds_tag] = res.pop("_item_meta", {})
            for m_name, m_obj in (res.get("modes") or {}).items():
                pv = m_obj.pop("_item_pass", {})
                pass_vectors[(ver, ds_tag, m_name)] = pv
            matrix[label] = res

    comparisons: dict[str, Any] = {}

    def _add_cmp(
        name: str,
        k_a: tuple[str, str, str],
        k_b: tuple[str, str, str],
        item_ids: list[str] | None = None,
    ) -> None:
        if k_a in pass_vectors and k_b in pass_vectors:
            comparisons[name] = paired_comparison(
                pass_vectors[k_a],
                pass_vectors[k_b],
                item_ids=item_ids,
                n_resamples=n_bootstrap,
                seed=seed,
            )

    for ds_tag in ("v2_1", "v2", "v1"):
        ds_meta = meta_by_ds.get(ds_tag, {})
        held_ids = sorted(iid for iid, mp in ds_meta.items() if mp.get("split") == "held_out_test")
        in_corpus_ids = sorted(iid for iid, mp in ds_meta.items() if mp.get("expected_behavior") == "answer")
        hop2_ids = sorted(iid for iid, mp in ds_meta.items() if mp.get("hop") == "2-hop")
        hop3_ids = sorted(iid for iid, mp in ds_meta.items() if mp.get("hop") == "3-hop")
        held_3hop_ids = sorted(
            iid for iid, mp in ds_meta.items() if mp.get("split") == "held_out_test" and mp.get("hop") == "3-hop"
        )
        global_ids = sorted(iid for iid, mp in ds_meta.items() if mp.get("hop") == "global")
        refuse_ids = sorted(iid for iid, mp in ds_meta.items() if mp.get("expected_behavior") == "refuse")

        _add_cmp(f"v54_vs_v53_hybrid_on_{ds_tag}_all", ("v54", ds_tag, "hybrid"), ("v53", ds_tag, "hybrid"))
        _add_cmp(f"v54_vs_v52_hybrid_on_{ds_tag}_all", ("v54", ds_tag, "hybrid"), ("v52", ds_tag, "hybrid"))
        _add_cmp(f"v53_vs_v52_hybrid_on_{ds_tag}_all", ("v53", ds_tag, "hybrid"), ("v52", ds_tag, "hybrid"))
        _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_all", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"))
        _add_cmp(f"v54_hybrid_vs_local_on_{ds_tag}_all", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "local"))

        if held_ids:
            _add_cmp(f"v54_vs_v53_hybrid_on_{ds_tag}_held_out", ("v54", ds_tag, "hybrid"), ("v53", ds_tag, "hybrid"), held_ids)
            _add_cmp(f"v54_vs_v52_hybrid_on_{ds_tag}_held_out", ("v54", ds_tag, "hybrid"), ("v52", ds_tag, "hybrid"), held_ids)
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_held_out", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), held_ids)
        if in_corpus_ids:
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_in_corpus", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), in_corpus_ids)
        if hop2_ids:
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_2hop", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), hop2_ids)
        if hop3_ids:
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_3hop", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), hop3_ids)
        if held_3hop_ids:
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_held_out_3hop", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), held_3hop_ids)
        if global_ids:
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_global", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), global_ids)
        if refuse_ids:
            _add_cmp(f"v54_hybrid_vs_vector_only_on_{ds_tag}_refuse", ("v54", ds_tag, "hybrid"), ("v54", ds_tag, "vector_only"), refuse_ids)

    matrix["statistical_comparisons"] = comparisons
    return matrix


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chạy ma trận đánh giá WikiCrop-KG v5.2/v5.3/v5.4 trên Benchmark v2, v2.1 và v1")
    p.add_argument("--v52-index", type=Path, default=Path("data/graphrag_index"))
    p.add_argument("--v53-index", type=Path, default=Path("data/graphrag_index_v53"))
    p.add_argument("--v54-index", type=Path, default=Path("data/graphrag_index_v54"))
    p.add_argument("--v1-dataset", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300.jsonl"))
    p.add_argument("--v2-dataset", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"))
    p.add_argument("--v21-dataset", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"))
    p.add_argument("--v1-qcache", type=Path, default=Path("data/runs/eval_qvecs_300_e5.npz"))
    p.add_argument("--v2-qcache", type=Path, default=Path("data/runs/eval_qvecs_300_v2_e5.npz"))
    p.add_argument("--v21-qcache", type=Path, default=Path("data/runs/eval_qvecs_300_v2_1_e5.npz"))
    p.add_argument("--modes", nargs="+", default=["vector_only", "local", "hybrid"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-missing", action="store_true")
    p.add_argument("--output", type=Path, default=Path("data/runs/eval_v54_benchmark_v2_1_deterministic.json"))
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    matrix = run_v54_eval_matrix(
        v52_index_dir=args.v52_index,
        v53_index_dir=args.v53_index,
        v54_index_dir=args.v54_index,
        v1_dataset=args.v1_dataset,
        v2_dataset=args.v2_dataset,
        v21_dataset=args.v21_dataset,
        v1_qcache=args.v1_qcache,
        v2_qcache=args.v2_qcache,
        v21_qcache=args.v21_qcache,
        modes=tuple(args.modes),
        top_k=args.top_k,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        skip_missing=args.skip_missing,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(matrix, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved v5.4 evaluation matrix to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
