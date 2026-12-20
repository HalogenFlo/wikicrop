"""Huấn luyện SFT LoRA/QLoRA (completion_only_loss=True) cho SLM tiếng Việt trên RTX 3060 12GB."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any


def _format_prompt_completion(row: dict[str, Any], family: str) -> dict[str, str]:
    """Định dạng cặp `{prompt, completion}` khớp 100% với `LocalGGUFRunner._format_chatml_prompt`."""
    sys_txt = str(row["system"]).strip()
    usr_txt = str(row["user"]).strip()
    ans_txt = str(row["assistant"]).strip()
    if family == "qwen3":
        if not usr_txt.endswith("/no_think"):
            usr_txt = f"{usr_txt}\n/no_think"
        return {
            "prompt": (
                f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
                f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
            "completion": f"{ans_txt}<|im_end|>",
        }
    if family == "llama":
        return {
            "prompt": (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_txt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{usr_txt}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n"
            ),
            "completion": f"{ans_txt}<|eot_id|>",
        }
    return {
        "prompt": (
            f"<|im_start|>system\n{sys_txt}<|im_end|>\n"
            f"<|im_start|>user\n{usr_txt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        ),
        "completion": f"{ans_txt}<|im_end|>",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune local SLM with completion-only LoRA on WikiCrop SFT.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--family", choices=["qwen2.5", "qwen3", "llama"], default="qwen2.5")
    parser.add_argument("--sft-dir", default="data/slm_sft")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--max-seq-len", type=int, default=640)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=0, help="0 means 2 * lora_r.")
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    out_dir = Path(args.out_dir)
    merged_dir = out_dir / "merged_hf"
    adapter_dir = out_dir / "lora_adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_dir = Path(args.sft_dir)
    train_raw = [json.loads(ln) for ln in (sft_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    val_raw = [json.loads(ln) for ln in (sft_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]

    train_ds = Dataset.from_list([_format_prompt_completion(r, args.family) for r in train_raw])
    val_ds = Dataset.from_list([_format_prompt_completion(r, args.family) for r in val_raw])

    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": "auto" if torch.cuda.is_available() else "cpu",
        "trust_remote_code": False,
    }
    if args.use_4bit and torch.cuda.is_available():
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **load_kwargs)
    model.config.use_cache = False
    if args.use_4bit and torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)
    else:
        model.enable_input_require_grads()

    lora_alpha = args.lora_alpha if args.lora_alpha > 0 else args.lora_r * 2
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=20,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        bf16=(dtype == torch.bfloat16 and torch.cuda.is_available()),
        fp16=(dtype == torch.float16 and torch.cuda.is_available()),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_seq_len,
        completion_only_loss=True,
        packing=False,
        seed=args.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )

    # First-batch masking sanity check (fail-fast nếu completion bị cắt hoặc rò loss sang system/prompt)
    first_batch = next(iter(trainer.get_train_dataloader()))
    labels0 = first_batch["labels"][0]
    unmasked_ids = labels0[labels0 != -100]
    decoded_sup = tokenizer.decode(unmasked_ids, skip_special_tokens=False)
    print(
        f"[MASK_CHECK] total_tokens={len(labels0)} | supervised_tokens={len(unmasked_ids)} | "
        f"preview={decoded_sup[:200]!r}",
        flush=True,
    )
    if len(unmasked_ids) == 0:
        raise RuntimeError("completion_only_loss masking check failed: supervised_tokens == 0!")
    if "<|im_start|>system" in decoded_sup or "<|start_header_id|>system" in decoded_sup:
        raise RuntimeError("completion_only_loss masking check failed: system prompt leaked into supervised labels!")

    ckpt_dir = out_dir / "checkpoints"
    has_ckpt = bool(args.resume and ckpt_dir.is_dir() and any(ckpt_dir.glob("checkpoint-*")))
    train_res = trainer.train(resume_from_checkpoint=True if has_ckpt else None)
    eval_res = trainer.evaluate()
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_fp = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=dtype,
        device_map="cpu",
        trust_remote_code=False,
    )
    merged = PeftModel.from_pretrained(base_fp, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))

    elapsed_s = round(time.perf_counter() - t0, 2)
    meta = {
        "base_model": args.base_model,
        "family": args.family,
        "use_4bit": args.use_4bit,
        "completion_only_loss": True,
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": lora_alpha,
        "lr": args.lr,
        "train_samples": len(train_raw),
        "val_samples": len(val_raw),
        "train_loss": round(float(train_res.training_loss), 4),
        "eval_loss": round(float(eval_res.get("eval_loss", 0.0)), 4),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": elapsed_s,
        "merged_dir": str(merged_dir),
        "adapter_dir": str(adapter_dir),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
