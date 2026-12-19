"""Chuyển HF merged model sang GGUF FP16 -> lượng tử hóa Q4_K_M và ghi manifest SHA-256 (Security Gate)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert merged HF SLM to GGUF Q4_K_M.")
    parser.add_argument("--merged-dir", required=True)
    parser.add_argument("--out-gguf", required=True)
    parser.add_argument("--convert-script", required=True, help="Path to ggml-org/llama.cpp convert_hf_to_gguf.py")
    parser.add_argument("--quantize-bin", required=True, help="Path to official llama-quantize.exe")
    parser.add_argument("--quant-type", default="Q4_K_M")
    parser.add_argument("--manifest", default="models/manifest_sha256.json")
    parser.add_argument("--slug", required=True)
    parser.add_argument("--family", default="qwen2.5")
    args = parser.parse_args()

    out_gguf = Path(args.out_gguf)
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_f16 = out_gguf.with_suffix(".f16.gguf")

    cmd_conv = [
        sys.executable,
        str(args.convert_script),
        str(args.merged_dir),
        "--outtype",
        "f16",
        "--outfile",
        str(tmp_f16),
    ]
    subprocess.run(cmd_conv, check=True)

    cmd_quant = [
        str(args.quantize_bin),
        str(tmp_f16),
        str(out_gguf),
        str(args.quant_type),
    ]
    subprocess.run(cmd_quant, check=True)
    tmp_f16.unlink(missing_ok=True)

    with out_gguf.open("rb") as fh:
        magic = fh.read(4)
    if magic != b"GGUF":
        raise RuntimeError(f"Output file failed GGUF magic check: {magic!r}")

    size_mb = round(out_gguf.stat().st_size / (1024 * 1024), 2)
    digest = _sha256(out_gguf)

    manifest_p = Path(args.manifest)
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {"models": {}}
    manifest.setdefault("models", {})[args.slug] = {
        "path": str(out_gguf),
        "family": args.family,
        "quant_type": args.quant_type,
        "size_mb": size_mb,
        "sha256": digest,
    }
    manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "slug": args.slug, "path": str(out_gguf), "size_mb": size_mb, "sha256": digest}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
