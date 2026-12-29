"""Detached Windows training supervisor and status CLI for the v7.11 SLM run."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_slm_lora import find_latest_sealed_checkpoint, training_cfg_hash

from wikicrop_kg.core.contracts_v711 import atomic_write_json, file_sha256, schema_hash_v711

RUN = ROOT / "models" / "runs" / "qwen3-1.7b-nothink-v711"
SFT = ROOT / "data" / "runs" / "slm_sft_v711"
LOG = RUN / "train.log"
STATUS = RUN / "train_status.json"
PID_FILE = RUN / "supervisor_pid.txt"
SUPERVISOR_LOCK = RUN / "supervisor.lock"
GGUF = ROOT / "models" / "qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf"

OOM_PATTERNS: tuple[str, ...] = (
    "cuda out of memory",
    "outofmemoryerror",
    "cublas_status_alloc_failed",
)


def is_oom_error(output: str) -> bool:
    """Return True only when normalized stderr/stdout matches recognized CUDA OOM markers."""
    if not output:
        return False
    normalized = " ".join(output.lower().split())
    return any(pattern in normalized for pattern in OOM_PATTERNS)


def expected_run_cfg_hash() -> str:
    """Compute the deterministic cfg_hash for the canonical v7.11 Qwen3-1.7B run."""
    return training_cfg_hash(
        argparse.Namespace(
            base_model="Qwen/Qwen3-1.7B",
            family="qwen3",
            max_seq_len=1600,
            lora_r=16,
            lora_alpha=32,
            sft_dir=str(SFT),
        )
    )


def is_done_marker_valid(
    done_path: Path,
    gguf_path: Path,
    expected_cfg_hash: str,
) -> bool:
    """Require DONE.json matching cfg_hash, schema_hash, and actual GGUF SHA-256."""
    if not done_path.is_file() or not gguf_path.is_file():
        return False
    try:
        marker = json.loads(done_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(marker, dict):
        return False
    if marker.get("state") != "DONE":
        return False
    if marker.get("cfg_hash") != expected_cfg_hash:
        return False
    if marker.get("schema_hash") != schema_hash_v711():
        return False
    expected_sha = marker.get("gguf_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        return False
    if "gguf_size_bytes" in marker and gguf_path.stat().st_size != marker.get("gguf_size_bytes"):
        return False
    try:
        return file_sha256(gguf_path) == expected_sha
    except OSError:
        return False


def build_train_command(
    py: Path,
    train_script: Path,
    *,
    fallback: bool = False,
    resume: bool = False,
) -> list[str]:
    cmd = [
        str(py),
        "-u",
        str(train_script),
        "--base-model",
        "Qwen/Qwen3-1.7B",
        "--family",
        "qwen3",
        "--sft-dir",
        str(SFT),
        "--out-dir",
        str(RUN),
        "--max-seq-len",
        "1600",
        "--epochs",
        "10",
        "--batch-size",
        "1" if fallback else "2",
        "--eval-batch-size",
        "2",
        "--grad-accum",
        "32" if fallback else "16",
        "--lr",
        "1e-4",
        "--warmup-steps",
        "100",
        "--lora-r",
        "16",
        "--lora-alpha",
        "32",
        "--group-by-length",
        "--bf16",
        "--save-steps",
        "50",
        "--eval-steps",
        "550",
        "--save-total-limit",
        "4",
        "--early-stopping-patience",
        "3",
        "--gpu-lock",
        str(ROOT / "models/runs/gpu.lock"),
    ]
    if resume:
        cmd.append("--resume")
    return cmd


def execute_with_oom_retry(
    run_attempt: Callable[[list[str]], tuple[int, str]],
    py: Path,
    train_script: Path,
    *,
    max_attempts: int = 4,
    initial_resume: bool = False,
) -> tuple[int, bool, str]:
    """Run training; retry ONLY on recognized CUDA OOM errors, fail immediately on all other errors."""
    fallback = False
    last_rc = 1
    for attempt in range(max_attempts):
        cmd = build_train_command(py, train_script, fallback=fallback, resume=bool(initial_resume or attempt or fallback))
        rc, attempt_output = run_attempt(cmd)
        if rc == 0:
            return 0, fallback, "ok"
        last_rc = rc or 1
        if not is_oom_error(attempt_output):
            return last_rc, fallback, "non_oom_error"
        fallback = True
    return last_rc, fallback, "oom_exhausted"


def _alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(0x1000, False, pid)
            if handle:
                try:
                    exit_code = ctypes.c_ulong()
                    if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                        return exit_code.value == 259  # STILL_ACTIVE
                    return True
                finally:
                    kernel32.CloseHandle(handle)
            err = ctypes.get_last_error()
            if err == 87:  # ERROR_INVALID_PARAMETER: PID does not exist
                return False
            if err == 5:  # ERROR_ACCESS_DENIED: process exists but is protected
                return True
        except (AttributeError, OSError):
            pass
        try:
            result = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            return str(pid) in result.stdout
        except (OSError, subprocess.TimeoutExpired):
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _status() -> dict[str, Any]:
    try:
        data = json.loads(STATUS.read_text(encoding="utf-8")) if STATUS.is_file() else {}
    except (OSError, json.JSONDecodeError):
        data = {}
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip()) if PID_FILE.is_file() else data.get("pid")
    except ValueError:
        pid = None
    alive = _alive(pid)
    expected_cfg = expected_run_cfg_hash()
    done_valid = is_done_marker_valid(RUN / "DONE.json", GGUF, expected_cfg)
    if alive:
        state = "RUNNING"
    elif done_valid:
        state = "DONE"
    else:
        raw_state = data.get("state", "STOPPED")
        state = "STOPPED" if raw_state in ("RUNNING", "DONE") else raw_state
    step, maximum = int(data.get("global_step") or 0), int(data.get("max_steps") or 0)
    vram = None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        vram = [int(line.strip()) for line in proc.stdout.splitlines() if line.strip().isdigit()]
    except (OSError, subprocess.TimeoutExpired):
        pass
    latest = find_latest_sealed_checkpoint(RUN / "checkpoints", expected_cfg)
    return {
        "state": state,
        "pid": pid,
        "pid_alive": alive,
        "global_step": step,
        "max_steps": maximum,
        "pct": round(step * 100 / maximum, 2) if maximum > 0 else None,
        "loss": data.get("loss"),
        "eta_s": data.get("eta_s"),
        "vram_mb": vram,
        "latest_sealed_checkpoint": str(latest) if latest else None,
        "gguf_exists": GGUF.is_file(),
        "done_valid": done_valid,
        "gguf_ready": done_valid,
        "updated_at": data.get("updated_at"),
    }


def _supervisor_lock():
    SUPERVISOR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fh = SUPERVISOR_LOCK.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            if not fh.read(1):
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        raise RuntimeError("another supervisor holds supervisor.lock")
    return fh


def _read_log_from_offset(log_path: Path, offset: int) -> str:
    if not log_path.is_file():
        return ""
    with log_path.open("rb") as fh:
        fh.seek(max(0, offset))
        return fh.read().decode("utf-8", errors="replace")


def supervise() -> int:
    lock = _supervisor_lock()
    RUN.mkdir(parents=True, exist_ok=True)
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    (RUN / "DONE.json").unlink(missing_ok=True)
    train_script = ROOT / "scripts" / "train_slm_lora.py"
    py = ROOT / ".venv-slm" / "Scripts" / "python.exe"
    cfg_hash = expected_run_cfg_hash()

    attempt_counter = 0

    def _run_attempt(cmd: list[str]) -> tuple[int, str]:
        nonlocal attempt_counter
        attempt_counter += 1
        offset = LOG.stat().st_size if LOG.is_file() else 0
        with LOG.open("a", encoding="utf-8", newline="\n") as log:
            log.write(f"\n[{datetime.now(UTC).isoformat()}] attempt={attempt_counter} cmd={' '.join(cmd)}\n")
            log.flush()
            result = subprocess.run(
                cmd,
                cwd=ROOT,
                env={
                    **os.environ,
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                    "PYTHONUTF8": "1",
                    "PYTHONIOENCODING": "utf-8",
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        attempt_output = _read_log_from_offset(LOG, offset)
        return result.returncode, attempt_output

    try:
        has_sealed = find_latest_sealed_checkpoint(RUN / "checkpoints", cfg_hash) is not None
        rc, _, reason = execute_with_oom_retry(
            _run_attempt,
            py,
            train_script,
            max_attempts=4,
            initial_resume=has_sealed,
        )
        if rc != 0:
            atomic_write_json(
                STATUS,
                {
                    "state": "FAILED",
                    "reason": reason,
                    "cfg_hash": cfg_hash,
                    "pid": os.getpid(),
                    "updated_at": datetime.now(UTC).isoformat(),
                },
            )
            return rc

        merged = RUN / "merged_hf"
        export = [
            str(py),
            "-u",
            str(ROOT / "scripts/export_slm_gguf.py"),
            "--merged-dir",
            str(merged),
            "--out-gguf",
            str(GGUF),
            "--slug",
            "qwen3-1.7b-nothink-v711",
            "--family",
            "qwen3",
        ]
        with LOG.open("a", encoding="utf-8") as log:
            result = subprocess.run(
                export,
                cwd=ROOT,
                env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        if result.returncode:
            atomic_write_json(
                STATUS,
                {
                    "state": "FAILED",
                    "reason": "export_failed",
                    "cfg_hash": cfg_hash,
                    "pid": os.getpid(),
                    "updated_at": datetime.now(UTC).isoformat(),
                },
            )
            return result.returncode

        gguf_sha = file_sha256(GGUF)
        atomic_write_json(
            RUN / "DONE.json",
            {
                "state": "DONE",
                "pid": os.getpid(),
                "cfg_hash": cfg_hash,
                "schema_hash": schema_hash_v711(),
                "gguf": str(GGUF),
                "gguf_sha256": gguf_sha,
                "gguf_size_bytes": GGUF.stat().st_size,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        atomic_write_json(
            STATUS,
            {
                "state": "DONE",
                "pid": os.getpid(),
                "cfg_hash": cfg_hash,
                "global_step": 0,
                "max_steps": 0,
                "updated_at": datetime.now(UTC).isoformat(),
            },
        )
        return 0
    finally:
        lock.close()


def main() -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Control detached WikiCrop v7.11 SLM training.")
    parser.add_argument("command", choices=["supervise", "status", "resume", "tail"])
    args = parser.parse_args()
    if args.command == "supervise":
        return supervise()
    if args.command == "status":
        print(json.dumps(_status(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "tail":
        print("\n".join(LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]) if LOG.is_file() else "train.log not found")
        return 0
    current = _status()
    if current["pid_alive"]:
        print(json.dumps({"state": "RUNNING", "pid": current["pid"]}))
        return 0
    launcher = ROOT / "scripts" / "launch_train_v711_external.ps1"
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(launcher)],
        cwd=ROOT,
        check=False,
    )
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
