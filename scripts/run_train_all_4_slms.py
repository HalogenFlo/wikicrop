"""Huấn luyện tuần tự 4 SLM tiếng Việt trên RTX 3060, xuất GGUF Q4_K_M, kiểm tra SHA-256 và dọn tạm."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODELS = [
    {
        "slug": "qwen2.5-0.5b",
        "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "family": "qwen2.5",
        "use_4bit": False,
        "batch_size": 2,
        "grad_accum": 8,
        "max_seq_len": 512,
        "epochs": 2,
    },
    {
        "slug": "qwen2.5-1.5b",
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "family": "qwen2.5",
        "use_4bit": True,
        "batch_size": 2,
        "grad_accum": 8,
        "max_seq_len": 512,
        "epochs": 1,
    },
    {
        "slug": "qwen3-1.7b-nothink",
        "base_model": "Qwen/Qwen3-1.7B",
        "family": "qwen3",
        "use_4bit": True,
        "batch_size": 2,
        "grad_accum": 8,
        "max_seq_len": 512,
        "epochs": 1,
    },
    {
        "slug": "qwen2.5-3b",
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "family": "qwen2.5",
        "use_4bit": True,
        "batch_size": 1,
        "grad_accum": 16,
        "max_seq_len": 512,
        "epochs": 1,
    },
]

CONVERT_SCRIPT = Path("models/tools/llama_cpp_src/convert_hf_to_gguf.py")
QUANTIZE_BIN = Path("models/tools/llama_cpp_b13494/bin/llama-quantize.exe")
MANIFEST_PATH = Path("models/manifest_sha256.json")


def main() -> int:
    py = sys.executable
    summary: list[dict] = []
    for cfg in MODELS:
        slug = cfg["slug"]
        out_gguf = Path(f"models/{slug}-wikicrop-q4_k_m.gguf")
        work_dir = Path(f"models/runs/{slug}")
        if out_gguf.is_file() and MANIFEST_PATH.is_file():
            m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if slug in (m.get("models") or {}):
                print(f"[SKIP] {slug} already exported: {out_gguf}", flush=True)
                summary.append({"slug": slug, "skipped": True})
                continue

        print(f"\n========== [TRAIN] {slug} ({cfg['base_model']}) ==========", flush=True)
        t0 = time.perf_counter()
        cmd_train = [
            py,
            "scripts/train_slm_lora.py",
            "--base-model",
            cfg["base_model"],
            "--family",
            cfg["family"],
            "--sft-dir",
            "data/slm_sft",
            "--out-dir",
            str(work_dir),
            "--epochs",
            str(cfg.get("epochs", 2)),
            "--batch-size",
            str(cfg["batch_size"]),
            "--grad-accum",
            str(cfg["grad_accum"]),
            "--lr",
            "2e-4",
            "--max-seq-len",
            str(cfg.get("max_seq_len", 512)),
            "--lora-r",
            "16",
        ]
        if cfg["use_4bit"]:
            cmd_train.append("--use-4bit")
        subprocess.run(cmd_train, check=True)

        print(f"========== [EXPORT GGUF Q4_K_M] {slug} ==========", flush=True)
        cmd_exp = [
            py,
            "scripts/export_slm_gguf.py",
            "--merged-dir",
            str(work_dir / "merged_hf"),
            "--out-gguf",
            str(out_gguf),
            "--convert-script",
            str(CONVERT_SCRIPT),
            "--quantize-bin",
            str(QUANTIZE_BIN),
            "--quant-type",
            "Q4_K_M",
            "--manifest",
            str(MANIFEST_PATH),
            "--slug",
            slug,
            "--family",
            cfg["family"],
        ]
        subprocess.run(cmd_exp, check=True)

        # Clean up large temporary merged_hf & checkpoints to keep disk lean
        for sub in ("merged_hf", "checkpoints"):
            p = work_dir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)

        elapsed = round(time.perf_counter() - t0, 1)
        summary.append({"slug": slug, "ok": True, "gguf": str(out_gguf), "total_elapsed_s": elapsed})
        print(f"[DONE] {slug} in {elapsed}s -> {out_gguf}", flush=True)

    Path("data/runs/slm_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\nALL 4 SLMs TRAINED & EXPORTED SUCCESSFULLY!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
