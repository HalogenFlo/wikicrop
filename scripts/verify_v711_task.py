"""Trình kiểm chứng & lưu checkpoint nguyên tử cho từng task WikiCrop-KG v7.11."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from wikicrop_kg.core.contracts_v711 import (
    SCHEMA_VERSION,
    VALID_TASK_NAMES,
    DraftOutline,
    EvidencePacket,
    atomic_write_json,
    file_sha256,
    load_resumable_jsonl,
    schema_hash_v711,
    validate_task_payload,
)

_CONTRACT_HELPERS_V711 = (EvidencePacket, DraftOutline, load_resumable_jsonl)

CKPT_DIR = ROOT / "data" / "runs" / "v711_checkpoints"
MASTER_STATE_PATH = CKPT_DIR / "MASTER_STATE.json"
SFT_DIR = ROOT / "data" / "runs" / "slm_sft_v711"


def _load_master_state() -> dict[str, Any]:
    if MASTER_STATE_PATH.is_file():
        try:
            data = json.loads(MASTER_STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "version": SCHEMA_VERSION,
        "schema_hash": schema_hash_v711(),
        "tasks": {},
    }


def _save_task_checkpoint(task_id: str, files: list[Path], summary: dict[str, Any]) -> dict[str, Any]:
    sh = schema_hash_v711()
    hashes: dict[str, str] = {}
    for fp in files:
        if fp.is_file():
            rel = str(fp.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
            hashes[rel] = file_sha256(fp)
    ckpt = {
        "task_id": task_id,
        "status": "passed",
        "schema_version": SCHEMA_VERSION,
        "schema_hash": sh,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "output_hashes": hashes,
        "summary": summary,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write_json(CKPT_DIR / f"{task_id}.ckpt.json", ckpt)
    state = _load_master_state()
    state["version"] = SCHEMA_VERSION
    state["schema_hash"] = sh
    state.setdefault("tasks", {})[task_id] = {
        "status": "passed",
        "timestamp": ckpt["timestamp"],
        "summary": summary,
        "ckpt_file": f"data/runs/v711_checkpoints/{task_id}.ckpt.json",
    }
    atomic_write_json(MASTER_STATE_PATH, state)
    return ckpt


def _parse_powershell_ast(ps_path: Path) -> tuple[bool, str]:
    if not ps_path.is_file():
        return False, f"missing_ps1:{ps_path}"
    escaped = str(ps_path).replace("'", "''")
    cmd = (
        "$errors = $null; $tokens = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{escaped}', [ref]$tokens, [ref]$errors); "
        "if ($errors.Count -gt 0) { $errors | ForEach-Object { $_.Message }; exit 1 }"
    )
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", cmd],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False, (proc.stdout + proc.stderr).strip() or "ps_ast_parse_failed"
    return True, "ast_ok"


def _write_full_checkpoint(ckpt_dir: Path, files: tuple[str, ...], tag: bytes = b"ok") -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for name in files:
        (ckpt_dir / name).write_bytes(tag + b":" + name.encode("utf-8"))


def verify_t01() -> tuple[bool, dict[str, Any]]:
    """Verify frozen JSON contracts, round-trip validation on all 7 tasks, and atomic helpers."""
    samples: dict[str, tuple[str, str]] = {
        "normalize_and_route": (
            json.dumps({"query": "giong lua dai thom 8 nang xuat bn?"}, ensure_ascii=False),
            json.dumps(
                {"normalized_query": "Giống lúa Đài Thơm 8 năng suất bao nhiêu?", "mode": "local", "scope_tier": "narrow", "top_k": 5},
                ensure_ascii=False,
            ),
        ),
        "verify_premise": (
            json.dumps({"query": "Cạo mủ cây lúa được không?", "plant_profile": "Lúa (CayTrong)"}, ensure_ascii=False),
            json.dumps({"verdict": "FALSE_PREMISE", "reason": "Lúa là cây thân thảo họ Hòa thảo, không lấy mủ."}, ensure_ascii=False),
        ),
        "decompose_query": (
            json.dumps({"query": "Lúa ST25 vừa thơm dẻo vừa kháng sâu bệnh", "linked_entities": ["Lúa ST25"]}, ensure_ascii=False),
            json.dumps(
                {
                    "query_type": "SINGLE_CONJUNCTIVE",
                    "logic": "AND",
                    "shared_entities": ["Lúa ST25"],
                    "asks": [
                        {
                            "ask_id": "A1",
                            "subject": "Lúa ST25",
                            "aspect": "quality,resistance",
                            "requirement": "thơm dẻo và kháng sâu bệnh",
                            "span": "vừa thơm dẻo vừa kháng sâu bệnh",
                            "negative_constraint": False,
                        }
                    ],
                    "target_hops": [],
                },
                ensure_ascii=False,
            ),
        ),
        "select_metapath": (
            json.dumps(
                {
                    "query": "Bệnh chùn đọt truyền bởi côn trùng nào?",
                    "anchors": ["Bệnh chùn đọt"],
                    "candidates": [{"path_id": "P1", "chain": "SauBenh -TRUYEN_BOI-> SauBenh"}],
                },
                ensure_ascii=False,
            ),
            json.dumps({"path_id": "P1", "op": "CHAIN"}, ensure_ascii=False),
        ),
        "seq_id_filter": (
            json.dumps(
                {
                    "query": "Năng suất lúa OM18?",
                    "asks": [{"ask_id": "A1", "requirement": "năng suất"}],
                    "ledger": {"seen": ["Lúa OM18"], "covered": [], "open": ["A1"]},
                    "sections": [{"sid": "S1", "entity": "Lúa OM18", "aspect": "nang_suat", "text": "6-8 tấn/ha"}],
                },
                ensure_ascii=False,
            ),
            json.dumps({"keep_ids": ["S1"], "covered_ask_ids": ["A1"], "missing_ask_ids": []}, ensure_ascii=False),
        ),
        "pick_connectors": (
            json.dumps(
                {
                    "blocks": [
                        {"block_id": "B1", "ask_id": "A1", "entity": "Lúa OM18", "aspect": "nang_suat", "hop_order": 0, "preview": "..."},
                        {"block_id": "B2", "ask_id": "A1", "entity": "Lúa OM18", "aspect": "mau_sac", "hop_order": 0, "preview": "..."},
                    ]
                },
                ensure_ascii=False,
            ),
            json.dumps({"connectors": ["none", "them"]}, ensure_ascii=False),
        ),
        "polish_block": (
            json.dumps(
                {
                    "block_id": "B1",
                    "query": "Đặc điểm Lúa OM18",
                    "entity": "Lúa OM18",
                    "aspect": "nang_suat",
                    "locked_facts": ["Lúa OM18 có năng suất: 6-8 tấn/ha."],
                },
                ensure_ascii=False,
            ),
            json.dumps({"block_id": "B1", "prose": "Giống Lúa OM18 đạt năng suất 6-8 tấn/ha."}, ensure_ascii=False),
        ),
    }

    for task_name in VALID_TASK_NAMES:
        u_s, a_s = samples[task_name]
        ok, err = validate_task_payload(task_name, u_s, a_s)
        if not ok:
            return False, {"failed_task": task_name, "error": err}

    bad_ok, _ = validate_task_payload(
        "select_metapath",
        samples["select_metapath"][0],
        json.dumps({"path_id": "P1", "op": "CHAIN", "extra": 1}),
    )
    if bad_ok:
        return False, {"error": "extra_field_not_rejected"}

    bad_pid_ok, _ = validate_task_payload(
        "select_metapath",
        samples["select_metapath"][0],
        json.dumps({"path_id": "P99", "op": "CHAIN"}),
    )
    if bad_pid_ok:
        return False, {"error": "unknown_path_id_not_rejected"}

    files = [ROOT / "src" / "wikicrop_kg" / "core" / "contracts_v711.py", ROOT / "scripts" / "verify_v711_task.py"]
    summary = {"tasks_validated": len(VALID_TASK_NAMES), "schema_hash": schema_hash_v711()}
    _save_task_checkpoint("T01", files, summary)
    return True, summary


def verify_t09() -> tuple[bool, dict[str, Any]]:
    """Verify generated v7.11-v2 SFT dataset passes ALL 10 automated quality gates G1..G10."""
    complete_p = SFT_DIR / "COMPLETE.json"
    train_p = SFT_DIR / "train.jsonl"
    val_p = SFT_DIR / "val.jsonl"
    gold_p = SFT_DIR / "gold_eval.jsonl"
    meta_p = SFT_DIR / "dataset_meta.json"
    audit_p = SFT_DIR / "quality_audit_report.json"
    for p in (complete_p, train_p, val_p, gold_p, meta_p, audit_p):
        if not p.is_file():
            return False, {"error": f"missing_file:{p.name}"}

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    audit = json.loads(audit_p.read_text(encoding="utf-8"))
    sh = schema_hash_v711()
    if meta.get("schema_hash") != sh or audit.get("schema_hash") != sh:
        return False, {"error": "schema_hash_mismatch"}
    if not audit.get("all_hard_gates_passed"):
        failed = [k for k, v in (audit.get("gates") or {}).items() if not v.get("pass")]
        return False, {"error": "quality_gates_failed", "failed_gates": failed}

    summary = {
        "version": meta.get("version"),
        "train": meta.get("train_count"),
        "val": meta.get("val_count"),
        "gold_eval": meta.get("gold_eval_count"),
        "gates_passed": f"{audit.get('passed_count')}/{audit.get('total_gates')}",
        "task_counts": meta.get("task_counts", {}),
        "schema_hash": sh,
    }
    _save_task_checkpoint(
        "T09",
        [ROOT / "scripts" / "build_slm_sft_v711.py", ROOT / "scripts" / "audit_slm_sft_v711.py", meta_p, audit_p, complete_p],
        summary,
    )
    return True, summary


def verify_t10() -> tuple[bool, dict[str, Any]]:
    """Behavioral verification for T10 detached training infrastructure."""
    try:
        import export_slm_gguf
        import jobctl_v711
        from train_slm_lora import (
            SealCheckpointCallback,
            build_sft_config_kwargs,
            find_latest_sealed_checkpoint,
            resolve_training_dtype,
            select_adapter_for_merge,
            training_cfg_hash,
        )
    except ImportError as exc:
        return False, {"error": f"import_failed:{exc}"}

    checks: dict[str, Any] = {"schema_hash": schema_hash_v711()}

    # 1. cfg_hash invariance across 4x8 vs 2x16
    first = argparse.Namespace(
        base_model="Qwen/Qwen3-1.7B",
        family="qwen3",
        max_seq_len=1600,
        lora_r=16,
        lora_alpha=32,
        sft_dir="data/runs/slm_sft_v711",
        batch_size=4,
        grad_accum=8,
    )
    second = argparse.Namespace(
        base_model="Qwen/Qwen3-1.7B",
        family="qwen3",
        max_seq_len=1600,
        lora_r=16,
        lora_alpha=32,
        sft_dir="data/runs/slm_sft_v711",
        batch_size=2,
        grad_accum=16,
    )
    cfg_a, cfg_b = training_cfg_hash(first), training_cfg_hash(second)
    checks["cfg_hash_batch_invariant"] = cfg_a == cfg_b
    if cfg_a != cfg_b:
        return False, checks

    # 2. save_steps=50 / eval_steps=550 sets load_best_model_at_end=False cleanly
    fake_torch_no_cuda = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        cuda=SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
    )
    fake_torch_no_bf16 = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: False),
    )
    fake_torch_bf16 = SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True),
    )
    sft_args = argparse.Namespace(
        epochs=10,
        max_steps=-1,
        batch_size=4,
        eval_batch_size=8,
        grad_accum=8,
        lr=1e-4,
        warmup_steps=100,
        save_steps=50,
        eval_steps=550,
        save_total_limit=4,
        group_by_length=True,
        max_seq_len=1600,
        seed=42,
    )
    kw = build_sft_config_kwargs(
        sft_args,
        eval_enabled=True,
        dtype="bf16",
        ckpt_dir=Path("checkpoints"),
        cuda_available=False,
        torch_module=fake_torch_bf16,
    )
    sft_ok = (
        kw["load_best_model_at_end"] is False
        and kw["eval_strategy"] == "steps"
        and kw["eval_steps"] == 550
        and kw["save_steps"] == 50
        and kw["metric_for_best_model"] == "eval_loss"
        and kw["greater_is_better"] is False
    )
    try:
        from trl import SFTConfig

        cfg_obj = SFTConfig(**kw)
        sft_ok = sft_ok and (cfg_obj.load_best_model_at_end is False and cfg_obj.save_steps == 50 and cfg_obj.eval_steps == 550)
    except ImportError:
        pass
    checks["sft_config_50_550_valid"] = sft_ok
    if not sft_ok:
        return False, checks

    # 3. Strict Pure BF16 enforcement
    bf16_raises_no_cuda = False
    try:
        resolve_training_dtype(use_4bit=False, bf16=True, torch_module=fake_torch_no_cuda)
    except RuntimeError:
        bf16_raises_no_cuda = True
    bf16_raises_no_hw = False
    try:
        resolve_training_dtype(use_4bit=False, bf16=True, torch_module=fake_torch_no_bf16)
    except RuntimeError:
        bf16_raises_no_hw = True
    bf16_ok = (
        bf16_raises_no_cuda
        and bf16_raises_no_hw
        and resolve_training_dtype(use_4bit=False, bf16=True, torch_module=fake_torch_bf16) == "bf16"
    )
    checks["strict_pure_bf16"] = bf16_ok
    if not bf16_ok:
        return False, checks

    # 4. Checkpoint sealing (reject partial, quarantine malformed/cfg_hash/traversal) & best_lora_adapter
    class _FakeModel:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def save_pretrained(self, out: str) -> None:
            p = Path(out)
            p.mkdir(parents=True, exist_ok=True)
            (p / "adapter_config.json").write_text(json.dumps({"tag": self.tag}), encoding="utf-8")
            (p / "adapter_model.safetensors").write_bytes(self.tag.encode("utf-8"))

    class _FakeTok:
        def save_pretrained(self, out: str) -> None:
            (Path(out) / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="v711-t10-") as temp:
        base = Path(temp)
        ckpt_root = base / "checkpoints"
        ckpt_root.mkdir()
        best_dir = base / "best_lora_adapter"
        final_dir = base / "lora_adapter"
        _FakeModel("final").save_pretrained(str(final_dir))

        cb = SealCheckpointCallback(
            cfg_a,
            base / "train_status.json",
            time.perf_counter(),
            -1,
            best_adapter_dir=best_dir,
            tokenizer=_FakeTok(),
        )

        # Partial checkpoint (only optimizer.pt) must NOT be sealed, and newest partial gets quarantined
        partial = ckpt_root / "checkpoint-30"
        partial.mkdir()
        (partial / "optimizer.pt").write_bytes(b"only-optimizer")
        cb.on_save(SimpleNamespace(output_dir=str(ckpt_root)), SimpleNamespace(global_step=30), None)
        partial_rejected = not (partial / "COMPLETE.json").exists()

        # Full checkpoint with all 5 mandatory files MUST be sealed
        good = ckpt_root / "checkpoint-10"
        _write_full_checkpoint(good, SealCheckpointCallback.FILES, b"good10")
        cb.on_save(SimpleNamespace(output_dir=str(ckpt_root)), SimpleNamespace(global_step=10), None)
        good_sealed = (good / "COMPLETE.json").is_file()

        # Malformed checkpoint-foo must be quarantined without crashing
        malformed = ckpt_root / "checkpoint-foo"
        malformed.mkdir()

        # Mismatched cfg_hash must be quarantined (not silently skipped)
        wrong_cfg = ckpt_root / "checkpoint-15"
        _write_full_checkpoint(wrong_cfg, SealCheckpointCallback.FILES, b"wrongcfg")
        atomic_write_json(
            wrong_cfg / "COMPLETE.json",
            {
                "cfg_hash": "0" * 64,
                "schema_hash": schema_hash_v711(),
                "global_step": 15,
                "file_sizes": {n: (wrong_cfg / n).stat().st_size for n in SealCheckpointCallback.FILES},
            },
        )

        # Path-traversal / negative size seal must be quarantined
        escaped = ckpt_root / "checkpoint-20"
        _write_full_checkpoint(escaped, SealCheckpointCallback.FILES, b"esc")
        atomic_write_json(
            escaped / "COMPLETE.json",
            {
                "cfg_hash": cfg_a,
                "schema_hash": schema_hash_v711(),
                "global_step": 20,
                "file_sizes": {
                    **{n: (escaped / n).stat().st_size for n in SealCheckpointCallback.FILES},
                    "../outside.pt": 1,
                },
            },
        )

        # Partial COMPLETE.json listing only optimizer.pt must be quarantined
        partial_seal = ckpt_root / "checkpoint-25"
        partial_seal.mkdir()
        (partial_seal / "optimizer.pt").write_bytes(b"partial")
        atomic_write_json(
            partial_seal / "COMPLETE.json",
            {"cfg_hash": cfg_a, "file_sizes": {"optimizer.pt": 7}},
        )

        chosen = find_latest_sealed_checkpoint(ckpt_root, cfg_a)
        quarantine_ok = (
            partial_rejected
            and good_sealed
            and chosen == good
            and (ckpt_root / "bad-checkpoint-30").is_dir()
            and (ckpt_root / "bad-checkpoint-foo").is_dir()
            and (ckpt_root / "bad-checkpoint-15").is_dir()
            and (ckpt_root / "bad-checkpoint-20").is_dir()
            and (ckpt_root / "bad-checkpoint-25").is_dir()
        )
        checks["checkpoint_seal_and_quarantine"] = quarantine_ok
        if not quarantine_ok:
            return False, checks

        # Best adapter saving on strict eval_loss improvement + fallback
        fallback_sel, _ = select_adapter_for_merge(best_dir, final_dir, cfg_a)
        cb.on_evaluate(
            SimpleNamespace(output_dir=str(ckpt_root)),
            SimpleNamespace(global_step=550, epoch=0.8),
            None,
            metrics={"eval_loss": 1.25},
            model=_FakeModel("step550"),
        )
        cb.on_evaluate(
            SimpleNamespace(output_dir=str(ckpt_root)),
            SimpleNamespace(global_step=1100, epoch=1.6),
            None,
            metrics={"eval_loss": 0.92},
            model=_FakeModel("step1100"),
        )
        cb.on_evaluate(
            SimpleNamespace(output_dir=str(ckpt_root)),
            SimpleNamespace(global_step=1650, epoch=2.4),
            None,
            metrics={"eval_loss": 1.05},
            model=_FakeModel("step1650"),
        )
        best_sel, best_meta = select_adapter_for_merge(best_dir, final_dir, cfg_a)
        saved_cfg = json.loads((best_dir / "adapter_config.json").read_text(encoding="utf-8"))
        best_ok = (
            fallback_sel == final_dir
            and best_sel == best_dir
            and best_meta is not None
            and best_meta.get("global_step") == 1100
            and saved_cfg.get("tag") == "step1100"
        )
        checks["best_lora_adapter_atomic_reload"] = best_ok
        if not best_ok:
            return False, checks

        # 5. jobctl OOM-only retry vs immediate non-OOM failure
        oom_match_ok = (
            jobctl_v711.is_oom_error("RuntimeError: CUDA out of memory. Tried to allocate 2 GiB")
            and jobctl_v711.is_oom_error("torch.cuda.OutOfMemoryError: failed")
            and jobctl_v711.is_oom_error("CUBLAS_STATUS_ALLOC_FAILED")
            and not jobctl_v711.is_oom_error("ValueError: eval_steps mismatch")
        )
        non_oom_calls: list[list[str]] = []
        rc_non_oom, fb_non_oom, reason_non_oom = jobctl_v711.execute_with_oom_retry(
            lambda cmd: (non_oom_calls.append(cmd) or 1, "ImportError: missing module"),
            Path("python.exe"),
            Path("train.py"),
        )
        oom_calls: list[list[str]] = []

        def _oom_then_ok(cmd: list[str]) -> tuple[int, str]:
            oom_calls.append(cmd)
            if len(oom_calls) == 1:
                return 1, "torch.cuda.OutOfMemoryError: CUDA out of memory"
            return 0, "done"

        rc_oom, fb_oom, reason_oom = jobctl_v711.execute_with_oom_retry(
            _oom_then_ok,
            Path("python.exe"),
            Path("train.py"),
        )
        retry_ok = (
            oom_match_ok
            and len(non_oom_calls) == 1
            and rc_non_oom == 1
            and not fb_non_oom
            and reason_non_oom == "non_oom_error"
            and len(oom_calls) == 2
            and rc_oom == 0
            and fb_oom
            and reason_oom == "ok"
            and oom_calls[0][oom_calls[0].index("--batch-size") + 1] == "2"
            and oom_calls[0][oom_calls[0].index("--eval-batch-size") + 1] == "2"
            and oom_calls[1][oom_calls[1].index("--batch-size") + 1] == "1"
            and oom_calls[1][oom_calls[1].index("--grad-accum") + 1] == "32"
            and "--resume" in oom_calls[1]
        )
        checks["jobctl_oom_only_retry"] = retry_ok
        if not retry_ok:
            return False, checks

        # 6. DONE.json SHA-256 + cfg_hash validation + export manifest
        fake_gguf = base / "model.gguf"
        fake_gguf.write_bytes(b"GGUF" + b"\x00" * 64)
        done_file = base / "DONE.json"
        run_cfg = jobctl_v711.expected_run_cfg_hash()
        stale_without_done = not jobctl_v711.is_done_marker_valid(done_file, fake_gguf, run_cfg)
        atomic_write_json(
            done_file,
            {
                "state": "DONE",
                "cfg_hash": "bad" * 21 + "x",
                "schema_hash": schema_hash_v711(),
                "gguf_sha256": file_sha256(fake_gguf),
                "gguf_size_bytes": fake_gguf.stat().st_size,
            },
        )
        wrong_cfg_done = not jobctl_v711.is_done_marker_valid(done_file, fake_gguf, run_cfg)
        atomic_write_json(
            done_file,
            {
                "state": "DONE",
                "cfg_hash": run_cfg,
                "schema_hash": schema_hash_v711(),
                "gguf_sha256": "f" * 64,
                "gguf_size_bytes": fake_gguf.stat().st_size,
            },
        )
        wrong_sha_done = not jobctl_v711.is_done_marker_valid(done_file, fake_gguf, run_cfg)
        atomic_write_json(
            done_file,
            {
                "state": "DONE",
                "cfg_hash": run_cfg,
                "schema_hash": schema_hash_v711(),
                "gguf_sha256": file_sha256(fake_gguf),
                "gguf_size_bytes": fake_gguf.stat().st_size,
            },
        )
        valid_done = jobctl_v711.is_done_marker_valid(done_file, fake_gguf, run_cfg)
        manifest_path = base / "manifest_sha256.json"
        manifest_res = export_slm_gguf.write_export_manifest(
            manifest_path,
            slug="qwen3-1.7b-nothink-v711",
            out_gguf=fake_gguf,
            family="qwen3",
            quant_type="Q4_K_M",
        )
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = manifest_data["models"]["qwen3-1.7b-nothink-v711"]
        done_and_manifest_ok = (
            stale_without_done
            and wrong_cfg_done
            and wrong_sha_done
            and valid_done
            and manifest_res["sha256"] == file_sha256(fake_gguf)
            and entry["size_bytes"] == fake_gguf.stat().st_size
            and entry["schema_hash"] == schema_hash_v711()
            and entry["quant_type"] == "Q4_K_M"
        )
        checks["done_hash_and_export_manifest"] = done_and_manifest_ok
        if not done_and_manifest_ok:
            return False, checks

    # 7. PowerShell AST syntax check of launch_train_v711_external.ps1
    ps_ok, ps_msg = _parse_powershell_ast(SCRIPTS_DIR / "launch_train_v711_external.ps1")
    checks["ps1_ast_syntax"] = ps_ok
    if not ps_ok:
        checks["ps1_ast_error"] = ps_msg
        return False, checks

    _save_task_checkpoint(
        "T10",
        [
            SCRIPTS_DIR / "verify_v711_task.py",
            SCRIPTS_DIR / "train_slm_lora.py",
            SCRIPTS_DIR / "export_slm_gguf.py",
            SCRIPTS_DIR / "jobctl_v711.py",
            SCRIPTS_DIR / "launch_train_v711_external.ps1",
        ],
        checks,
    )
    return True, checks


def _verify_added(task_id: str) -> tuple[bool, dict[str, Any]]:
    """Behavioral and artifact checks for T02..T08 and T11..T14 matching v7.11 master plan."""
    sh = schema_hash_v711()
    checks: dict[str, Any] = {"schema_hash": sh}
    ckpt_files: list[Path] = []
    ok = False

    if task_id == "T02":
        from wikicrop_kg.local_ai import planner as planner_mod
        from wikicrop_kg.local_ai.query_decomposer import QueryDecomposer

        pl_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "planner.py"
        qd_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "query_decomposer.py"
        pl_src = pl_path.read_text(encoding="utf-8")
        qd_src = qd_path.read_text(encoding="utf-8")
        qd = QueryDecomposer(backend=None)
        p_ent = qd.decompose("Viện Cây lương thực và Cây thực phẩm chọn tạo giống nào?", linked_entities=["Viện Cây lương thực và Cây thực phẩm"], use_slm=False)
        p_int = qd.decompose("Tìm giống lúa chịu phèn và mặn", linked_entities=["Lúa"], use_slm=False)
        p_or = qd.decompose("Cho biết giống chịu hạn và giống chịu mặn và giống kháng đạo ôn", linked_entities=[], use_slm=False)
        p_cmp = qd.decompose("So sánh năng suất ST25 và OM5451", linked_entities=["ST25", "OM5451"], use_slm=False)
        checks.update({
            "planner_dynamic_len_guard": (
                "max_allowed_len = max(48, int(base_ref_len * 1.85)" in pl_src
                or "max_allowed_len = max(36, int(len(orig) * 1.85)" in pl_src
            ),
            "planner_v711_schema": 'JSON_SCHEMAS_V711["normalize_and_route"]' in pl_src,
            "planner_class_present": hasattr(planner_mod, "LocalQueryPlanner"),
            "decomposer_no_min_complex_chars": not hasattr(QueryDecomposer, "MIN_COMPLEX_CHARS") and "MIN_COMPLEX_CHARS" not in qd_src,
            "decomposer_no_asks_4_cap": "asks[:4]" not in qd_src and "clauses[:4]" not in qd_src,
            "f01_roles_ok": (
                p_ent.query_type == "SINGLE"
                and p_int.query_type == "SINGLE_CONJUNCTIVE" and p_int.logic == "AND"
                and p_or.query_type == "MULTI_INTENT" and p_or.logic == "OR" and len(p_or.asks) == 3
                and p_cmp.query_type == "COMPARATIVE" and p_cmp.logic == "AND"
            ),
        })
        ok = all(bool(v) for k, v in checks.items() if k != "schema_hash")
        ckpt_files = [pl_path, qd_path]

    elif task_id == "T03":
        from wikicrop_kg.local_ai.premise_verifier import LocalPremiseVerifier, build_plant_profile_text

        pv_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "premise_verifier.py"
        pv_src = pv_path.read_text(encoding="utf-8")
        ents = [{"label": "CayTrong", "ten": f"Cây thử {i}", "family": "Poaceae"} for i in range(1, 6)]
        prof = build_plant_profile_text(ents)
        checks.update({
            "max_plants_uncapped": all(f"Cây thử {i}" in prof for i in range(1, 6)),
            "verify_premise_schema": 'JSON_SCHEMAS_V711["verify_premise"]' in pv_src,
            "verifier_class_present": callable(LocalPremiseVerifier),
        })
        ok = all(bool(v) for k, v in checks.items() if k != "schema_hash")
        ckpt_files = [pv_path]

    elif task_id == "T04":
        from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine

        sem_path = ROOT / "data" / "ontology" / "multihop_relation_semantics.json"
        me_path = ROOT / "src" / "wikicrop_kg" / "graph" / "multihop_engine.py"
        sem = json.loads(sem_path.read_text(encoding="utf-8"))
        rels = sem.get("relations") or {}
        me_src = me_path.read_text(encoding="utf-8")
        checks.update({
            "relations_count": len(rels),
            "has_35_relations": len(rels) >= 35,
            "three_modes_present": all(hasattr(MultiHopPathEngine, fn) for fn in ("find_chain_paths", "find_bridge_paths", "find_branch_intersection", "render_multihop_proof_chains")),
            "safety_gate_wired": "check_pesticide_safety" in me_src,
        })
        ok = checks["has_35_relations"] and checks["three_modes_present"] and checks["safety_gate_wired"]
        ckpt_files = [sem_path, me_path]

    elif task_id == "T05":
        from wikicrop_kg.local_ai.chunk_processor import MicroSection, SequentialChunkProcessor

        cp_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "chunk_processor.py"
        cp_src = cp_path.read_text(encoding="utf-8")
        proc = SequentialChunkProcessor(backend=None)
        secs = [
            MicroSection(sid="S1", text="Lúa ST25 cho năng suất cao.", page_id=10, order_index=1, heading_path="Giống > 1. ST25", page_title="Lúa", entity_key="giongcay:lua_st25", entity_name="Lúa ST25", entity_mentions=("Lúa ST25",)),
            MicroSection(sid="S2", text="Giống này chống chịu mặn khá.", page_id=10, order_index=2, heading_path="Giống > 1. ST25", page_title="Lúa"),
            MicroSection(sid="S3", text="Giống này thuộc mục khác.", page_id=10, order_index=3, heading_path="Giống > 2. Chung", page_title="Lúa"),
            MicroSection(sid="S4", text="So sánh Lúa ST24 và Lúa ST25.", page_id=10, order_index=4, heading_path="Giống > 3. So sánh", page_title="Lúa", entity_mentions=("Lúa ST24", "Lúa ST25")),
            MicroSection(sid="S5", text="Cái này cần lưu ý thêm.", page_id=10, order_index=5, heading_path="Giống > 3. So sánh", page_title="Lúa"),
        ]
        resolved = proc._resolve_anaphora_carry_over(secs, "chống chịu mặn Lúa ST25")
        checks.update({
            "f19_carry_over_ok": resolved[1].carried_over_entity and resolved[1].entity_name == "Lúa ST25",
            "f19_heading_reset_ok": not resolved[2].carried_over_entity and not resolved[2].entity_name,
            "f19_ambiguous_guard_ok": not resolved[4].carried_over_entity and not resolved[4].entity_name,
            "no_hard_caps": all(bad not in cp_src for bad in ("max_batch_chars = 1800", "[:420]", "chunks[:6]", "missing_asks[:3]")),
        })
        ok = all(bool(v) for k, v in checks.items() if k != "schema_hash")
        ckpt_files = [cp_path]

    elif task_id == "T06":
        from wikicrop_kg.local_ai import fidelity_verifier, gguf_runner
        from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher

        gr_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "gguf_runner.py"
        fv_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "fidelity_verifier.py"
        rw_path = ROOT / "src" / "wikicrop_kg" / "local_ai" / "rewriter.py"
        fv_src = fv_path.read_text(encoding="utf-8")
        rw_src = rw_path.read_text(encoding="utf-8")
        checks.update({
            "active_slm_resolver": callable(getattr(gguf_runner, "resolve_active_slm_config", None)),
            "premise_specialist_resolver": callable(getattr(gguf_runner, "resolve_premise_specialist_config", None)),
            "fidelity_5_gates": all(k in fv_src for k in ("non_vi_cjk_artifact", "extra_codes", "hallucinated_proper_noun", "is_materially_changed")),
            "polish_blocks_present": callable(getattr(ShortSummaryPolisher, "polish_blocks", None)),
            "v711_bypasses_legacy_caps": "is_v711 = _is_v711_backend(self.backend)" in rw_src and "if not is_v711 and len(clean_bullets)" in rw_src,
            "fidelity_callable": callable(getattr(fidelity_verifier, "verify_rewrite_fidelity", None)),
        })
        ok = all(bool(v) for k, v in checks.items() if k != "schema_hash")
        ckpt_files = [gr_path, fv_path, rw_path]

    elif task_id == "T07":
        from wikicrop_kg.web import v711_pipeline_fixes as pf

        pf_path = ROOT / "src" / "wikicrop_kg" / "web" / "v711_pipeline_fixes.py"
        pf_src = pf_path.read_text(encoding="utf-8")
        req_fns = (
            "backfill_single_cultivar_missing_specs",
            "build_pure_active_composition_answer",
            "is_symptom_only_query",
            "build_symptom_only_summary",
            "filter_conflicting_region_facts",
            "extract_cultivation_step_facts",
            "filter_unasked_postharvest_facts",
            "compute_shared_crop_management_intersection",
            "normalize_salinity_and_numeric_bound",
            "is_protected_caveat_paragraph",
            "format_dual_stress_varieties_summary",
            "build_regulatory_fallback_citation",
        )
        checks.update({
            "no_app_import": "wikicrop_kg.web.app" not in pf_src,
            "all_helpers_present": all(callable(getattr(pf, fn, None)) for fn in req_fns),
        })
        ok = all(bool(v) for k, v in checks.items() if k != "schema_hash")
        ckpt_files = [pf_path]

    elif task_id == "T08":
        from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

        ne_path = ROOT / "src" / "wikicrop_kg" / "web" / "neo4j_explorer.py"
        ga_path = ROOT / "src" / "wikicrop_kg" / "graph" / "global_analytics.py"
        ga_src = ga_path.read_text(encoding="utf-8")
        checks.update({
            "dual_stress_helper": callable(getattr(Neo4jExplorer, "get_dual_stress_varieties", None)),
            "pest_symptoms_bulk_helper": callable(getattr(Neo4jExplorer, "get_pest_symptoms_bulk", None)),
            "author_origin_evidence_present": "author_origin_ranking" in ga_src and "evidence" in ga_src,
        })
        ok = all(bool(v) for k, v in checks.items() if k != "schema_hash")
        ckpt_files = [ne_path, ga_path]

    elif task_id == "T10":
        return verify_t10()

    elif task_id == "T11":
        from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator

        orch_path = ROOT / "src" / "wikicrop_kg" / "web" / "v711_ai_orchestrator.py"
        app_path = ROOT / "src" / "wikicrop_kg" / "web" / "app.py"
        test_path = ROOT / "tests" / "test_v711_local_ai_multihop_and_fixes.py"
        app_src = app_path.read_text(encoding="utf-8")
        telemetry_keys = ("slm_accepted_changed", "slm_blocks_polished", "slm_blocks_total", "slm_reject_reasons", "query_plan", "multihop_paths")
        gguf_out = ROOT / "models" / "qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf"
        checks.update({
            "orchestrator_stage0_and_3": all(
                callable(getattr(V711AIOrchestrator, fn, None))
                for fn in ("analyze_and_plan", "build_micro_sections", "apply_stage0_anaphora_carry_over", "process_sections_sequentially", "polish_final_summary")
            ),
            "app_wired_stage0_and_3": (
                "apply_stage0_anaphora_carry_over" in app_src
                and "process_sections_sequentially" in app_src
                and "polish_final_summary" in app_src
                and "resolve_premise_specialist_config" in app_src
            ),
            "app_cap_uncapped_by_default": "max_total_chars: int | None = None" in app_src,
            "telemetry_fields_present": all(k in app_src for k in telemetry_keys),
            "comprehensive_test_file_present": test_path.is_file(),
            "gguf_present": gguf_out.is_file(),
            "runtime_status": "ready" if gguf_out.is_file() else "pending_training_run",
        })
        ok = (
            checks["orchestrator_stage0_and_3"]
            and checks["app_wired_stage0_and_3"]
            and checks["app_cap_uncapped_by_default"]
            and checks["telemetry_fields_present"]
            and checks["comprehensive_test_file_present"]
        )
        ckpt_files = [orch_path, app_path, test_path]

    elif task_id == "T12":
        import jobctl_v711

        run_dir = ROOT / "models" / "runs" / "qwen3-1.7b-nothink-v711"
        done_json = run_dir / "DONE.json"
        best_meta = run_dir / "best_lora_adapter" / "best_meta.json"
        best_weights = run_dir / "best_lora_adapter" / "adapter_model.safetensors"
        gguf_out = ROOT / "models" / "qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf"
        done_valid = jobctl_v711.is_done_marker_valid(done_json, gguf_out, jobctl_v711.expected_run_cfg_hash())
        checks.update({
            "jobctl_module_verified": callable(getattr(jobctl_v711, "supervise", None)),
            "best_adapter_sealed": best_meta.is_file() and best_weights.is_file(),
            "done_marker_valid": done_valid,
            "gguf_present": gguf_out.is_file(),
        })
        ok = checks["jobctl_module_verified"] and checks["best_adapter_sealed"] and checks["done_marker_valid"] and checks["gguf_present"]
        ckpt_files = [p for p in (done_json, best_meta) if p.is_file()]

    elif task_id == "T13":
        live_p = CKPT_DIR / "live_eval_progress.jsonl"
        rows: list[dict[str, Any]] = []
        if live_p.is_file():
            for line in live_p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        no_ai_qids = {str(r.get("query_id")) for r in rows if r.get("mode") == "no_ai" and r.get("query_id")}
        local_ai_qids = {str(r.get("query_id")) for r in rows if r.get("mode") == "local_ai" and r.get("query_id")}
        checks.update({
            "live_eval_file_present": live_p.is_file(),
            "total_rows": len(rows),
            "no_ai_qids": len(no_ai_qids),
            "local_ai_qids": len(local_ai_qids),
        })
        ok = live_p.is_file() and len(no_ai_qids) >= 25 and len(local_ai_qids) >= 25
        ckpt_files = [live_p] if live_p.is_file() else []

    else:
        # T14: verify GGUF, manifest SHA-256, gold 906 report, A/B gates, and active_slm.json
        import jobctl_v711

        gguf_out = ROOT / "models" / "qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf"
        done_json = ROOT / "models" / "runs" / "qwen3-1.7b-nothink-v711" / "DONE.json"
        manifest_json = ROOT / "models" / "manifest_sha256.json"
        active_json = ROOT / "models" / "active_slm.json"
        gold_json = CKPT_DIR / "t14_gold_906_gpu_report.json"
        ab_json = CKPT_DIR / "t14_ab_report.json"
        missing = [
            str(p.relative_to(ROOT)).replace("\\", "/")
            for p in (gguf_out, done_json, manifest_json, active_json, gold_json, ab_json)
            if not p.is_file()
        ]
        done_valid = jobctl_v711.is_done_marker_valid(done_json, gguf_out, jobctl_v711.expected_run_cfg_hash())
        ab_gates_ok = False
        gold_total = 0
        active_ok = False
        if not missing:
            ab_data = json.loads(ab_json.read_text(encoding="utf-8"))
            gates = ab_data.get("activation_gates") or ab_data.get("gates") or {}
            ab_gates_ok = bool(gates) and all(bool(v) for v in gates.values())
            gold_data = json.loads(gold_json.read_text(encoding="utf-8"))
            gold_total = int(gold_data.get("total") or 0)
            act_data = json.loads(active_json.read_text(encoding="utf-8"))
            active_ok = (
                act_data.get("sha256") == file_sha256(gguf_out)
                and isinstance(act_data.get("premise_specialist"), dict)
                and bool(act_data["premise_specialist"].get("sha256"))
            )
        ok = (not missing) and done_valid and ab_gates_ok and gold_total == 906 and active_ok
        checks.update({
            "pending": not ok,
            "missing_artifacts": missing,
            "done_marker_valid": done_valid,
            "gold_906_total": gold_total,
            "ab_gates_all_passed": ab_gates_ok,
            "active_slm_dual_specialist_valid": active_ok,
            "note": "Ready" if ok else "Missing or invalid T14 verification artifacts.",
        })
        if ok:
            _save_task_checkpoint(task_id, [done_json, manifest_json, active_json, gold_json, ab_json], checks)
        return ok, checks

    if not ok:
        return False, checks
    _save_task_checkpoint(task_id, ckpt_files, checks)
    return True, checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify & checkpoint WikiCrop-KG v7.11 atomic tasks.")
    parser.add_argument("task_id", nargs="?", help="Task ID (T01, T09) or omitted with --status.")
    parser.add_argument("--status", action="store_true", help="Print MASTER_STATE.json status summary.")
    args = parser.parse_args()

    if args.status:
        state = _load_master_state()
        print(json.dumps(state, ensure_ascii=False, indent=2))
        return 0

    tid = (args.task_id or "").strip().upper()
    if tid == "T01":
        ok, info = verify_t01()
    elif tid == "T09":
        ok, info = verify_t09()
    elif tid in {f"T{i:02d}" for i in (*range(2, 9), *range(10, 15))}:
        ok, info = _verify_added(tid)
    else:
        print(json.dumps({"ok": False, "error": f"unsupported_task_in_this_phase:{tid}"}, ensure_ascii=False))
        return 2

    print(json.dumps({"ok": ok, "task_id": tid, "info": info}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
