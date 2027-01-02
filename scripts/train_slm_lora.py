"""Completion-only LoRA trainer with sealed, resumable checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wikicrop_kg.core.contracts_v711 import atomic_write_json, file_sha256, schema_hash_v711


class TrainerCallback:  # lightweight base avoids slow transformers import during status/checkpoint checks
    def _noop(self, *args: Any, **kwargs: Any) -> None:
        return None

    on_init_end = _noop
    on_train_begin = _noop
    on_train_end = _noop
    on_epoch_begin = _noop
    on_epoch_end = _noop
    on_step_begin = _noop
    on_pre_optimizer_step = _noop
    on_optimizer_step = _noop
    on_substep_end = _noop
    on_step_end = _noop
    on_evaluate = _noop
    on_predict = _noop
    on_save = _noop
    on_log = _noop
    on_prediction_step = _noop

_CKPT_STEP_RE = re.compile(r"^checkpoint-(\d+)$")


def _format_prompt_completion(row: dict[str, Any], family: str) -> dict[str, str]:
    sys_txt, usr_txt, ans_txt = (str(row[k]).strip() for k in ("system", "user", "assistant"))
    if family == "qwen3" and not usr_txt.endswith("/no_think"):
        usr_txt += "\n/no_think"
    if family == "llama":
        prompt = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_txt}<|eot_id|>"
            f"<|start_header_id|>user<|end_header_id|>\n\n{usr_txt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        return {"prompt": prompt, "completion": f"{ans_txt}<|eot_id|>"}
    think = "<think>\n\n</think>\n\n" if family == "qwen3" else ""
    return {
        "prompt": (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
            f"<|im_start|>assistant\n{think}"
        ),
        "completion": f"{ans_txt}<|im_end|>",
    }


def training_cfg_hash(args: argparse.Namespace, *, train_sha256: str | None = None) -> str:
    train_path = Path(args.sft_dir) / "train.jsonl"
    if train_sha256 is None:
        train_sha256 = file_sha256(train_path) if train_path.is_file() else ""
    cfg = {
        "base_model": args.base_model,
        "family": args.family,
        "max_seq_len": args.max_seq_len,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha or args.lora_r * 2,
        "lr": getattr(args, "lr", None),
        "epochs": getattr(args, "epochs", None),
        "init_adapter": str(getattr(args, "init_adapter", "") or ""),
        "sft_dir": str(args.sft_dir),
        "train_sha256": train_sha256,
        "schema_hash": schema_hash_v711(),
    }
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve_training_dtype(
    *,
    use_4bit: bool,
    bf16: bool,
    torch_module: Any | None = None,
) -> Any:
    """Resolve compute dtype with strict Pure BF16 enforcement when --bf16 is requested."""
    if torch_module is None:
        import torch as torch_module
    cuda_ok = bool(torch_module.cuda.is_available())
    bf16_ok = bool(cuda_ok and torch_module.cuda.is_bf16_supported())
    if bf16:
        mode = "Pure BF16 (--bf16 without --use-4bit)" if not use_4bit else "BF16 (--bf16)"
        if not cuda_ok:
            raise RuntimeError(
                f"{mode} requested, but CUDA is unavailable; refusing silent FP16 fallback."
            )
        if not bf16_ok:
            raise RuntimeError(
                f"{mode} requested, but CUDA device lacks bfloat16 support; refusing silent FP16 fallback."
            )
        return torch_module.bfloat16
    return torch_module.bfloat16 if bf16_ok else torch_module.float16


def build_sft_config_kwargs(
    args: argparse.Namespace,
    *,
    eval_enabled: bool,
    dtype: Any,
    ckpt_dir: Path,
    cuda_available: bool,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Build SFTConfig kwargs compatible with transformers>=4.56 when save_steps % eval_steps != 0."""
    if torch_module is None:
        import torch as torch_module
    if args.save_steps <= 0:
        raise ValueError("save_steps must be positive")
    if eval_enabled and args.eval_steps <= 0:
        raise ValueError("eval_steps must be positive when evaluation is enabled")
    load_best = bool(eval_enabled and (args.save_steps % args.eval_steps == 0))
    return {
        "output_dir": str(ckpt_dir),
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": args.warmup_steps,
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "logging_steps": 10,
        "eval_strategy": "steps" if eval_enabled else "no",
        "eval_steps": args.eval_steps if eval_enabled else None,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": load_best,
        "metric_for_best_model": "eval_loss" if eval_enabled else None,
        "greater_is_better": False if eval_enabled else None,
        "group_by_length": args.group_by_length,
        "bf16": bool(dtype == torch_module.bfloat16 and cuda_available),
        "fp16": bool(dtype == torch_module.float16 and cuda_available),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_length": args.max_seq_len,
        "completion_only_loss": True,
        "packing": False,
        "seed": args.seed,
        "report_to": "none",
    }


def _rename_with_retry(src: Path, dst: Path, retries: int = 8) -> None:
    last_exc: OSError | None = None
    for attempt in range(retries):
        try:
            src.rename(dst)
            return
        except PermissionError as exc:
            last_exc = exc
            time.sleep(0.05 * (attempt + 1))
    if last_exc is not None:
        raise last_exc


def _quarantine_checkpoint(ckpt_dir: Path, path: Path) -> Path:
    suffix_tag = path.name.removeprefix("checkpoint-") or "unknown"
    bad = ckpt_dir / f"bad-checkpoint-{suffix_tag}"
    counter = 1
    while bad.exists():
        bad = ckpt_dir / f"bad-checkpoint-{suffix_tag}-{counter}"
        counter += 1
    _rename_with_retry(path, bad)
    return bad


def _is_confined_regular_file(root_dir: Path, root_resolved: Path, name: Any) -> Path | None:
    if not isinstance(name, str) or not name or name in (".", ".."):
        return None
    if "/" in name or "\\" in name or Path(name).name != name:
        return None
    candidate = root_dir / name
    if candidate.is_symlink() or not candidate.is_file():
        return None
    try:
        if candidate.resolve().parent != root_resolved:
            return None
    except OSError:
        return None
    return candidate


class SealCheckpointCallback(TrainerCallback):
    FILES = ("adapter_model.safetensors", "optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth")

    def __init__(
        self,
        cfg_hash: str,
        status_path: Path,
        started_at: float,
        max_steps: int,
        *,
        best_adapter_dir: Path | None = None,
        tokenizer: Any | None = None,
        resume: bool = False,
    ):
        self.cfg_hash = cfg_hash
        self.status_path = status_path
        self.started_at = started_at
        self.max_steps = max_steps
        self.best_adapter_dir = best_adapter_dir
        self.tokenizer = tokenizer
        self.best_eval_loss: float = float("inf")
        self.best_saved: bool = False
        if resume and best_adapter_dir is not None:
            meta_path = best_adapter_dir / "best_meta.json"
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(meta, dict)
                        and meta.get("cfg_hash") == self.cfg_hash
                        and meta.get("schema_hash") == schema_hash_v711()
                        and isinstance(meta.get("eval_loss"), (int, float))
                        and not isinstance(meta.get("eval_loss"), bool)
                        and math.isfinite(float(meta["eval_loss"]))
                    ):
                        self.best_eval_loss = float(meta["eval_loss"])
                        self.best_saved = True
                    elif best_adapter_dir.exists():
                        shutil.rmtree(best_adapter_dir, ignore_errors=True)
                except (OSError, ValueError, TypeError, json.JSONDecodeError):
                    if best_adapter_dir.exists():
                        shutil.rmtree(best_adapter_dir, ignore_errors=True)

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        ckpt = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if not ckpt.is_dir():
            return control
        ckpt_resolved = ckpt.resolve()
        sizes: dict[str, int] = {}
        missing: list[str] = []
        for name in self.FILES:
            target = _is_confined_regular_file(ckpt, ckpt_resolved, name)
            if target is None:
                missing.append(name)
                continue
            size = target.stat().st_size
            if size < 0:
                missing.append(name)
                continue
            sizes[name] = size
        if missing:
            (ckpt / "COMPLETE.json").unlink(missing_ok=True)
            print(f"[SEAL_REJECT] Skipping COMPLETE.json for {ckpt.name}; missing={missing}", flush=True)
            return control
        atomic_write_json(
            ckpt / "COMPLETE.json",
            {
                "cfg_hash": self.cfg_hash,
                "file_sizes": sizes,
                "global_step": state.global_step,
                "schema_hash": schema_hash_v711(),
            },
        )
        return control

    def _save_best_adapter_atomic(
        self,
        *,
        best_dir: Path,
        model: Any,
        tokenizer: Any | None,
        eval_loss: float,
        step: int,
        epoch: Any,
    ) -> None:
        best_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = best_dir.parent / f".tmp-{best_dir.name}-{os.getpid()}"
        backup_dir = best_dir.parent / f".old-{best_dir.name}-{os.getpid()}"
        shutil.rmtree(tmp_dir, ignore_errors=True)
        shutil.rmtree(backup_dir, ignore_errors=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            model.save_pretrained(str(tmp_dir))
            if tokenizer is not None:
                tokenizer.save_pretrained(str(tmp_dir))
            atomic_write_json(
                tmp_dir / "best_meta.json",
                {
                    "cfg_hash": self.cfg_hash,
                    "schema_hash": schema_hash_v711(),
                    "eval_loss": eval_loss,
                    "global_step": step,
                    "epoch": epoch,
                    "updated_at": datetime.now(UTC).isoformat(),
                },
            )
            if best_dir.exists():
                _rename_with_retry(best_dir, backup_dir)
            try:
                _rename_with_retry(tmp_dir, best_dir)
            except Exception:
                if backup_dir.exists() and not best_dir.exists():
                    _rename_with_retry(backup_dir, best_dir)
                raise
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            shutil.rmtree(backup_dir, ignore_errors=True)

    def on_evaluate(
        self,
        args: Any,
        state: Any,
        control: Any,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        eval_metrics = metrics if isinstance(metrics, dict) else kwargs.get("metrics")
        if not isinstance(eval_metrics, dict):
            return control
        self._status(state, eval_metrics)
        raw_loss = eval_metrics.get("eval_loss")
        if raw_loss is None or isinstance(raw_loss, bool):
            return control
        try:
            eval_loss = float(raw_loss)
        except (TypeError, ValueError):
            return control
        if not math.isfinite(eval_loss) or eval_loss >= self.best_eval_loss:
            return control
        model = kwargs.get("model")
        if model is None:
            return control
        tok = kwargs.get("processing_class") or self.tokenizer
        best_dir = self.best_adapter_dir or (Path(args.output_dir) / "best_lora_adapter")
        step = int(getattr(state, "global_step", 0) or 0)
        self._save_best_adapter_atomic(
            best_dir=best_dir,
            model=model,
            tokenizer=tok,
            eval_loss=eval_loss,
            step=step,
            epoch=getattr(state, "epoch", None),
        )
        self.best_eval_loss = eval_loss
        self.best_saved = True
        return control

    def _status(self, state: Any, logs: dict[str, Any] | None = None) -> None:
        step = int(getattr(state, "global_step", 0))
        elapsed = max(0.0, time.perf_counter() - self.started_at)
        maximum = self.max_steps if self.max_steps > 0 else int(getattr(state, "max_steps", 0) or 0)
        eta = (elapsed / step * max(0, maximum - step)) if step and maximum else None
        vram = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                vram = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        except ImportError:
            pass
        data = {
            "state": "RUNNING",
            "global_step": step,
            "max_steps": maximum,
            "cfg_hash": self.cfg_hash,
            "epoch": getattr(state, "epoch", None),
            "loss": (logs or {}).get("loss"),
            "eval_loss": (logs or {}).get("eval_loss"),
            "best_eval_loss": self.best_eval_loss if math.isfinite(self.best_eval_loss) else None,
            "learning_rate": (logs or {}).get("learning_rate"),
            "elapsed_s": round(elapsed, 1),
            "eta_s": round(eta, 1) if eta is not None else None,
            "vram_allocated_mb": vram,
            "pid": os.getpid(),
            "updated_at": datetime.now(UTC).isoformat(),
        }
        atomic_write_json(self.status_path, data)

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        if int(getattr(state, "global_step", 0)) % 10 == 0:
            self._status(state, logs)
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if int(getattr(state, "global_step", 0)) % 10 == 0:
            self._status(state)
        return control


def find_latest_sealed_checkpoint(ckpt_dir: Path, expected_cfg_hash: str) -> Path | None:
    if not ckpt_dir.is_dir():
        return None
    numeric_candidates: list[tuple[int, Path]] = []
    for path in ckpt_dir.glob("checkpoint-*"):
        if path.is_symlink() or not path.is_dir():
            continue
        match = _CKPT_STEP_RE.fullmatch(path.name)
        if match is None:
            _quarantine_checkpoint(ckpt_dir, path)
            continue
        numeric_candidates.append((int(match.group(1)), path))

    numeric_candidates.sort(key=lambda item: item[0], reverse=True)
    expected_schema = schema_hash_v711()
    for step, path in numeric_candidates:
        try:
            seal_path = path / "COMPLETE.json"
            if seal_path.is_symlink() or not seal_path.is_file():
                raise ValueError("missing COMPLETE.json")
            seal = json.loads(seal_path.read_text(encoding="utf-8"))
            if not isinstance(seal, dict):
                raise TypeError("seal is not a dict")
            if seal.get("cfg_hash") != expected_cfg_hash:
                raise ValueError("cfg_hash mismatch")
            if "schema_hash" in seal and seal.get("schema_hash") != expected_schema:
                raise ValueError("schema_hash mismatch")
            if "global_step" in seal:
                gs = seal["global_step"]
                if isinstance(gs, bool) or gs != step:
                    raise ValueError("global_step mismatch")
            sizes = seal.get("file_sizes")
            if not isinstance(sizes, dict) or not sizes:
                raise ValueError("empty checkpoint seal")
            missing_mandatory = [req for req in SealCheckpointCallback.FILES if req not in sizes]
            if missing_mandatory:
                raise ValueError(f"missing mandatory checkpoint files: {missing_mandatory}")
            path_resolved = path.resolve()
            for name, size in sizes.items():
                if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                    raise ValueError(f"invalid file size for {name!r}")
                target = _is_confined_regular_file(path, path_resolved, name)
                if target is None:
                    raise ValueError(f"invalid or escaped checkpoint file: {name!r}")
                if target.stat().st_size != size:
                    raise ValueError(f"checkpoint size mismatch: {name!r}")
            return path
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            _quarantine_checkpoint(ckpt_dir, path)
    return None


def select_adapter_for_merge(
    best_dir: Path,
    final_adapter_dir: Path,
    expected_cfg_hash: str,
) -> tuple[Path, dict[str, Any] | None]:
    """Select best_lora_adapter if valid and matching cfg_hash, else fall back to final adapter."""
    meta_path = best_dir / "best_meta.json"
    if best_dir.is_dir() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            has_weights = any(p.name != "best_meta.json" for p in best_dir.iterdir())
            if (
                isinstance(meta, dict)
                and meta.get("cfg_hash") == expected_cfg_hash
                and meta.get("schema_hash") == schema_hash_v711()
                and has_weights
            ):
                return best_dir, meta
        except (OSError, json.JSONDecodeError):
            pass
    return final_adapter_dir, None


class WarmupSafeEarlyStoppingCallback(TrainerCallback):
    def __init__(self, patience: int, threshold: float, steps_per_epoch: int):
        from transformers import EarlyStoppingCallback

        self.inner = EarlyStoppingCallback(early_stopping_patience=patience, early_stopping_threshold=threshold)
        self.steps_per_epoch = steps_per_epoch

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        return self.inner.on_train_begin(args, state, control, **kwargs)

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if float(getattr(state, "epoch", 0) or 0) < 1.0 or int(getattr(state, "global_step", 0)) < self.steps_per_epoch:
            return control
        return self.inner.on_evaluate(args, state, control, **kwargs)


def _gpu_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+b")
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
    fh.seek(0)
    fh.truncate()
    fh.write(json.dumps({"pid": os.getpid(), "started_at": datetime.now(UTC).isoformat()}).encode())
    fh.flush()
    return fh


def main() -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Fine-tune local SLM with sealed completion-only LoRA checkpoints.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--init-adapter", default="", help="Optional existing LoRA adapter path for warm-start continuation.")
    parser.add_argument("--family", choices=["qwen2.5", "qwen3", "llama"], default="qwen2.5")
    parser.add_argument("--sft-dir", default="data/slm_sft")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=550)
    parser.add_argument("--save-total-limit", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-threshold", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--gpu-lock", default="models/runs/gpu.lock")
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--bf16", action="store_true", help="Require strict pure bfloat16 (no silent FP16 fallback).")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    lock = _gpu_lock(Path(args.gpu_lock))
    try:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        sft_dir = Path(args.sft_dir)
        complete = sft_dir / "COMPLETE.json"
        if complete.is_file():
            marker = json.loads(complete.read_text(encoding="utf-8"))
            if marker.get("schema_hash") != schema_hash_v711():
                raise ValueError("SFT COMPLETE.json schema_hash does not match v7.11")
        else:
            print("WARNING: SFT COMPLETE.json absent; allowed for rehearsal", flush=True)

        train_raw = [json.loads(x) for x in (sft_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        val_path = sft_dir / "val.jsonl"
        val_raw = [json.loads(x) for x in val_path.read_text(encoding="utf-8").splitlines() if x.strip()] if val_path.is_file() else []
        train_ds = Dataset.from_list([_format_prompt_completion(x, args.family) for x in train_raw])
        val_ds = Dataset.from_list([_format_prompt_completion(x, args.family) for x in val_raw]) if val_raw else None

        t0 = time.perf_counter()
        dtype = resolve_training_dtype(use_4bit=args.use_4bit, bf16=args.bf16, torch_module=torch)
        cuda_ok = bool(torch.cuda.is_available())

        tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": "auto" if cuda_ok else "cpu",
            "trust_remote_code": False,
        }
        if args.use_4bit and cuda_ok:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        model = AutoModelForCausalLM.from_pretrained(args.base_model, **kwargs)
        model.config.use_cache = False
        if args.use_4bit and cuda_ok:
            model = prepare_model_for_kbit_training(model)
        else:
            model.enable_input_require_grads()

        alpha = args.lora_alpha or args.lora_r * 2
        if args.init_adapter:
            init_path = Path(args.init_adapter)
            if not init_path.is_dir():
                raise FileNotFoundError(f"--init-adapter directory not found: {init_path}")
            model = PeftModel.from_pretrained(model, str(init_path), is_trainable=True)
            print(f"[INIT_ADAPTER] Loaded trainable LoRA adapter from {init_path}", flush=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=args.lora_r,
                    lora_alpha=alpha,
                    lora_dropout=args.lora_dropout,
                    bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                ),
            )

        rehearsal = args.max_steps > 0
        eval_enabled = bool(val_ds is not None and not rehearsal)
        ckpt_dir = out_dir / "checkpoints"
        best_dir = out_dir / "best_lora_adapter"
        if not args.resume and best_dir.exists():
            shutil.rmtree(best_dir, ignore_errors=True)

        cfg_hash = training_cfg_hash(args)
        sft_kwargs = build_sft_config_kwargs(
            args,
            eval_enabled=eval_enabled,
            dtype=dtype,
            ckpt_dir=ckpt_dir,
            cuda_available=cuda_ok,
            torch_module=torch,
        )
        train_args = SFTConfig(**sft_kwargs)

        cb = SealCheckpointCallback(
            cfg_hash,
            out_dir / "train_status.json",
            t0,
            args.max_steps,
            best_adapter_dir=best_dir,
            tokenizer=tokenizer,
            resume=args.resume,
        )
        callbacks: list[TrainerCallback] = [cb]
        steps_per_epoch = max(
            1,
            (len(train_ds) + args.batch_size * args.grad_accum - 1) // (args.batch_size * args.grad_accum),
        )
        if eval_enabled:
            callbacks.append(
                WarmupSafeEarlyStoppingCallback(
                    args.early_stopping_patience,
                    args.early_stopping_threshold,
                    steps_per_epoch,
                )
            )

        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            args=train_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            callbacks=callbacks,
        )
        first = next(iter(trainer.get_train_dataloader()))
        labels = first["labels"][0]
        supervised = labels[labels != -100]
        decoded = tokenizer.decode(supervised, skip_special_tokens=False)
        print(f"[MASK_CHECK] supervised_tokens={len(supervised)} preview={decoded[:200]!r}", flush=True)
        if len(supervised) == 0 or "<|im_start|>system" in decoded or "<|start_header_id|>system" in decoded:
            raise RuntimeError("completion_only_loss masking sanity check failed")

        latest = find_latest_sealed_checkpoint(ckpt_dir, cfg_hash) if args.resume else None
        result = trainer.train(resume_from_checkpoint=str(latest) if latest else None)
        evaluation = trainer.evaluate() if val_ds is not None else {}

        adapter_dir, merged_dir = out_dir / "lora_adapter", out_dir / "merged_hf"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        merge_adapter_dir, best_meta = select_adapter_for_merge(best_dir, adapter_dir, cfg_hash)
        peak = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if cuda_ok else 0.0
        if not args.skip_merge:
            del trainer, model
            if cuda_ok:
                torch.cuda.empty_cache()
            base = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype, device_map="cpu", trust_remote_code=False)
            merged = PeftModel.from_pretrained(base, str(merge_adapter_dir)).merge_and_unload()
            merged.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))

        metrics = {
            "base_model": args.base_model,
            "family": args.family,
            "schema_hash": schema_hash_v711(),
            "cfg_hash": cfg_hash,
            "use_4bit": args.use_4bit,
            "bf16": bool(dtype == torch.bfloat16),
            "dtype": str(dtype).replace("torch.", ""),
            "completion_only_loss": True,
            "epochs": args.epochs,
            "lora_r": args.lora_r,
            "lora_alpha": alpha,
            "train_samples": len(train_raw),
            "val_samples": len(val_raw),
            "train_loss": round(float(result.training_loss), 4),
            "eval_loss": round(float(evaluation.get("eval_loss", 0.0)), 4),
            "best_eval_loss": round(float(best_meta["eval_loss"]), 4) if best_meta else None,
            "merged_from_adapter": str(merge_adapter_dir),
            "peak_vram_mb": peak,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "merged_dir": str(merged_dir),
            "adapter_dir": str(adapter_dir),
            "best_adapter_dir": str(best_dir) if best_meta else None,
        }
        atomic_write_json(out_dir / "train_metrics.json", metrics)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
        return 0
    finally:
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
