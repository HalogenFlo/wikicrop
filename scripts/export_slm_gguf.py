"""Chuyển HF merged model sang GGUF FP16 -> lượng tử hóa Q4_K_M và ghi manifest SHA-256 (Security Gate)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from wikicrop_kg.core.contracts_v711 import SCHEMA_VERSION, atomic_write_json, file_sha256, schema_hash_v711

_sha256 = file_sha256


def verify_export_schema_hash(
    merged_dir: Path | None = None,
    *,
    expected_schema_hash: str | None = None,
) -> str:
    """Verify v7.11 schema_hash before converting or writing the GGUF export manifest."""
    sh = schema_hash_v711()
    if not sh:
        raise ValueError("schema_hash_v711() returned an empty hash")
    if expected_schema_hash is not None and expected_schema_hash != sh:
        raise ValueError(f"Schema hash mismatch: expected {expected_schema_hash}, got {sh}")
    if merged_dir is not None:
        candidates = (
            merged_dir / "train_metrics.json",
            merged_dir / "schema_meta.json",
            merged_dir / "COMPLETE.json",
            merged_dir.parent / "train_metrics.json",
            merged_dir.parent / "best_lora_adapter" / "best_meta.json",
        )
        found_meta = False
        for meta_path in candidates:
            if not meta_path.is_file():
                continue
            found_meta = True
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON metadata in {meta_path}: {exc}") from exc
            got_hash = meta.get("schema_hash") if isinstance(meta, dict) else None
            if got_hash != sh:
                raise ValueError(
                    f"Schema hash mismatch in {meta_path}: expected {sh}, got {got_hash!r}"
                )
        if not found_meta:
            print(
                f"WARNING: No schema_hash metadata found for {merged_dir}; proceeding with {sh}",
                flush=True,
            )
    return sh


def write_export_manifest(
    manifest_path: Path,
    *,
    slug: str,
    out_gguf: Path,
    family: str,
    quant_type: str,
    merged_dir: Path | None = None,
    expected_schema_hash: str | None = None,
) -> dict[str, Any]:
    """Record SHA-256, size_bytes, and schema metadata atomically into manifest_sha256.json."""
    sh = verify_export_schema_hash(merged_dir, expected_schema_hash=expected_schema_hash)
    size_bytes = out_gguf.stat().st_size
    size_mb = round(size_bytes / (1024 * 1024), 2)
    digest = file_sha256(out_gguf)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            manifest = {"models": {}}
        existing_hash = manifest.get("schema_hash")
        if existing_hash is not None and existing_hash != sh:
            other_models = {
                k: v for k, v in (manifest.get("models") or {}).items() if k != slug
            }
            if other_models:
                raise ValueError(
                    f"Existing manifest {manifest_path} has incompatible schema_hash "
                    f"{existing_hash!r} (expected {sh!r})"
                )
    else:
        manifest = {"models": {}}
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["schema_hash"] = sh
    manifest.setdefault("models", {})[slug] = {
        "path": str(out_gguf),
        "family": family,
        "quant_type": quant_type,
        "size_mb": size_mb,
        "size_bytes": size_bytes,
        "sha256": digest,
        "schema_version": SCHEMA_VERSION,
        "schema_hash": sh,
    }
    atomic_write_json(manifest_path, manifest)
    return {
        "ok": True,
        "slug": slug,
        "path": str(out_gguf),
        "size_mb": size_mb,
        "size_bytes": size_bytes,
        "sha256": digest,
        "schema_version": SCHEMA_VERSION,
        "schema_hash": sh,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert merged HF SLM to GGUF Q4_K_M.")
    parser.add_argument("--merged-dir", required=True)
    parser.add_argument("--out-gguf", required=True)
    parser.add_argument(
        "--convert-script",
        default="models/tools/llama_cpp_src/convert_hf_to_gguf.py",
        help="Path to ggml-org/llama.cpp convert_hf_to_gguf.py",
    )
    parser.add_argument(
        "--quantize-bin",
        default="models/tools/llama_cpp_b13494/bin/llama-quantize.exe",
        help="Path to official llama-quantize.exe",
    )
    parser.add_argument("--quant-type", default="Q4_K_M")
    parser.add_argument("--manifest", default="models/manifest_sha256.json")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--family", default="qwen2.5")
    parser.add_argument("--expected-schema-hash", default=None)
    args = parser.parse_args()

    merged_dir = Path(args.merged_dir)
    convert_script = Path(args.convert_script)
    quantize_bin = Path(args.quantize_bin)
    if not merged_dir.is_dir():
        raise FileNotFoundError(f"Merged model directory not found: {merged_dir}")
    if not convert_script.is_file():
        raise FileNotFoundError(f"GGUF converter script not found: {convert_script}")
    if not quantize_bin.is_file():
        raise FileNotFoundError(f"llama-quantize binary not found: {quantize_bin}")
    verify_export_schema_hash(merged_dir, expected_schema_hash=args.expected_schema_hash)

    out_gguf = Path(args.out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_f16 = out_gguf.with_suffix(".f16.gguf")
    tmp_quant = out_gguf.with_suffix(".quant.tmp.gguf")

    try:
        cmd_conv = [
            sys.executable,
            str(convert_script),
            str(merged_dir),
            "--outtype",
            "f16",
            "--outfile",
            str(tmp_f16),
        ]
        subprocess.run(cmd_conv, check=True)

        cmd_quant = [
            str(quantize_bin),
            str(tmp_f16),
            str(tmp_quant),
            str(args.quant_type),
        ]
        subprocess.run(cmd_quant, check=True)
        tmp_f16.unlink(missing_ok=True)

        with tmp_quant.open("rb") as fh:
            magic = fh.read(4)
        if magic != b"GGUF":
            raise RuntimeError(f"Output file failed GGUF magic check: {magic!r}")
        os.replace(tmp_quant, out_gguf)
    finally:
        tmp_f16.unlink(missing_ok=True)
        tmp_quant.unlink(missing_ok=True)

    summary = write_export_manifest(
        Path(args.manifest),
        slug=args.slug,
        out_gguf=out_gguf,
        family=args.family,
        quant_type=args.quant_type,
        merged_dir=merged_dir,
        expected_schema_hash=args.expected_schema_hash,
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
