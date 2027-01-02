"""Kiểm thử khóa cứng chống rò rỉ dữ liệu Benchmark vào tập train/val SFT của AI Local (F-50)."""

from __future__ import annotations

import json
from pathlib import Path

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity


def test_sft_dataset_zero_leakage_and_fidelity_pass() -> None:
    sft_dir = Path("data/slm_sft")
    if not (sft_dir / "train.jsonl").is_file():
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from scripts.archive.build_slm_sft_dataset import build_sft_dataset

        idx_dir = (
            Path("data/graphrag_index_v57")
            if Path("data/graphrag_index_v57").exists()
            else Path("data/graphrag_index_v56")
        )
        build_sft_dataset(idx_dir, sft_dir)

    bench_rows = [
        json.loads(ln)
        for ln in Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    unseen_rows = [
        json.loads(ln)
        for ln in Path("data/benchmark/adversarial_generalization_unseen_60.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    forbidden_pids = {245, 331, 382, 863, 864}
    forbidden_queries: set[str] = set()
    for r in bench_rows:
        if r.get("split") == "held_out_test":
            forbidden_pids.update(int(p) for p in (r.get("page_ids") or []))
            forbidden_queries.add(norm_vi_key(str(r.get("query") or "")))
    for r in unseen_rows:
        forbidden_queries.add(norm_vi_key(str(r.get("query") or "")))

    all_sft = []
    for fn in ("train.jsonl", "val.jsonl"):
        all_sft.extend(
            json.loads(ln)
            for ln in (sft_dir / fn).read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )

    assert len(all_sft) >= 800
    n_route = 0
    n_rewrite = 0
    for row in all_sft:
        pids = {int(p) for p in (row.get("source_page_ids") or [])}
        assert not (pids & forbidden_pids), f"Rò rỉ page_id cấm: {pids & forbidden_pids}"
        if row["task"] == "normalize_and_route":
            n_route += 1
            user_norm = norm_vi_key(row["user"])
            assert user_norm not in forbidden_queries, f"Rò rỉ câu hỏi test: {row['user']}"
            parsed = json.loads(row["assistant"])
            assert parsed["mode"] in {"local", "global", "hybrid"}
            assert parsed["scope_tier"] in {"narrow", "balanced", "broad"}
        elif row["task"] == "rewrite_locked_facts":
            n_rewrite += 1
            src = row["user"].split("Dữ kiện đã khóa:\n", 1)[-1]
            chk = verify_rewrite_fidelity(src, row["assistant"])
            assert chk.ok, f"Mẫu SFT viết lại trượt hậu kiểm: {chk.reasons} | src={src} | tgt={row['assistant']}"

    assert n_route >= 300
    assert n_rewrite >= 400
