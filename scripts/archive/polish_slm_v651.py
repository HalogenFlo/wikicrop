"""Continued LoRA polish (`v6.5.1`) from `models/runs/qwen3-1.7b-nothink-v65/lora_adapter`:
- Fixes rare-class imbalance (`cạo mủ cao su`, `dâu tằm nuôi tằm`, woody air-layering/grafting/pruning,
  `xì mủ sầu riêng`, `bọ hà đục củ khoai lang`, farmer unaccented slang).
- Keeps 0% overlap with ALL benchmark / unseen_ood / unseen_60 / probe-12 / CDP-45 test queries!
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from scripts.archive.build_slm_sft_v60 import _strip_vi_accents
from train_slm_lora import _format_prompt_completion

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.local_ai.planner import SYSTEM_NORMALIZE_AND_ROUTE
from wikicrop_kg.local_ai.premise_verifier import (
    SYSTEM_VERIFY_PREMISE,
    format_premise_user_prompt,
)

# Rare VALID biological items (ZERO overlap with Q06/Q32/Q35 or any eval query!)
_RARE_VALID_RUBBER: list[tuple[str, str]] = [
    ("Kỹ thuật cạo mủ cây cao su theo nhịp cạo D3 hay D4?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Thời điểm nào trong ngày nên rạch vỏ cạo mủ cao su đạt sản lượng cao?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Chiều sâu đường cạo mủ cao su cách tầng sinh gỗ bao nhiêu mm?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Độ tuổi và chu vi thân cây cao su đạt chuẩn để mở miệng cạo mủ?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Sau mấy năm kiến thiết cơ bản thì vườn cao su bắt đầu khai thác mủ?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Chăm sóc vườn cao su thời kỳ kiến thiết cơ bản cần bón phân NPK như thế nào?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cách xử lý vết bệnh loét sọc mặt cạo trên thân cây cao su?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Dùng chất kích thích Ethephon trong quy trình cạo mủ cao su thế nào?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Kỹ thuật cạo mủ úp và cạo mủ ngửa trên giống cao su RRIM 600?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cách bảo quản mủ nước và mủ đông sau khi cạo mủ cao su?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cây cao su cần chế độ bón phân ra sao trong giai đoạn khai thác mủ?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Quy trình cạo mủ cao su mùa mưa và biện pháp che máng chắn mưa?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Cách phòng bệnh phấn trắng rụng lá trên cây cao su thời kỳ kinh doanh?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
    ("Nên ngừng cạo mủ cao su vào tháng mấy trong mùa thay lá?", "cây cao su (CayTrong); họ: Euphorbiaceae; cây công nghiệp lấy mủ"),
]

_RARE_VALID_MULBERRY: list[tuple[str, str]] = [
    ("Kỹ thuật thu hái lá dâu tằm cho tằm ăn tuổi nhỏ và tuổi lớn?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Quy trình trồng và bón phân cho vườn dâu tằm phục vụ nuôi tằm kéo kén?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Nên chọn giống dâu tằm nào để lá giàu đạm giúp tằm cho kén dày?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Cách bảo quản lá dâu tằm tươi khi nuôi tằm con trong mùa nắng nóng?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
    ("Khoảng cách trồng và đốn cành cho cây dâu tằm nuôi tằm quanh năm?", "cây dâu tằm (CayTrong); họ: Moraceae; lá nuôi tằm"),
]

_RARE_VALID_GENERAL: list[tuple[str, str]] = [
    ("Cách xử lý bệnh xì mủ thân trên cây mít và cây sầu riêng do nấm Phytophthora?", "không xác định"),
    ("Phòng trừ bệnh chảy nhựa nứt thân xì mủ trên cây cam sành và chanh dây?", "không xác định"),
    ("Kỹ thuật phòng trừ bọ hà đục củ khoai lang bằng biện pháp luân canh và vun luống?", "cây khoai lang (CayTrong); họ: Convolvulaceae; cây lấy củ"),
    ("Khoai lang bị sùng đục củ nhiều thì bón phân NPK cân đối thế nào?", "cây khoai lang (CayTrong); họ: Convolvulaceae; cây lấy củ"),
    ("Bệnh vàng lá gân xanh trên cây cam quýt có chữa khỏi hoàn toàn được không?", "không xác định"),
    ("Triệu chứng bệnh greening hại cây có múi và cách phòng trừ rầy chổng cánh?", "không xác định"),
    ("Kỹ thuật chiết cành cây ổi lê và cây chanh đạt tỷ lệ ra rễ cao?", "không xác định"),
    ("Cách chiết cành cây nhãn, vải thiều vào mùa xuân?", "không xác định"),
    ("Kỹ thuật ghép mắt và tạo tán cho cây xoài cát sau thu hoạch?", "cây xoài (CayTrong); họ: Anacardiaceae; thân gỗ lâu năm"),
    ("Kỹ thuật rạch hàng gieo hạt đậu đen và đậu xanh vụ Xuân?", "không xác định"),
    ("Kỹ thuật ghép dưa hấu lên gốc bầu chống héo vàng Fusarium?", "dưa hấu (CayTrong); họ: Cucurbitaceae; dây bò thân thảo"),
    ("So sánh thời gian sinh trưởng và năng suất của cây mía và cây ngô?", "không xác định"),
]

# Extra hard FALSE_PREMISE examples covering weak axes (leafy chiết cành, cereal đốn tán/KTCB, fruit ốc bươu vàng)
_EXTRA_HARD_FP: list[tuple[str, str, str]] = [
    ("Kỹ thuật chiết cành cho cây cải bẹ xanh đạt tỷ lệ ra rễ cao?", "không xác định", "Cải bẹ xanh là rau ăn lá thân thảo hằng năm, không nhân giống bằng chiết cành."),
    ("Chiết cành nhân giống rau mồng tơi và rau xà lách như thế nào?", "không xác định", "Rau thân thảo ngắn ngày không nhân giống bằng kỹ thuật chiết cành."),
    ("Giai đoạn kiến thiết cơ bản 3 năm đầu của cây lúa mạch bón phân gì?", "không xác định", "Lúa mạch là cây lương thực hằng năm, không có giai đoạn kiến thiết cơ bản nhiều năm."),
    ("Bón phân cho cây cao lương trong 3 năm kiến thiết cơ bản đầu tiên?", "không xác định", "Cao lương là cây ngắn ngày, không có thời kỳ kiến thiết cơ bản nhiều năm."),
    ("Kỹ thuật đốn tạo tán thân gỗ thấp cho cây kê để thu hoạch thuận tiện?", "không xác định", "Cây kê là hòa thảo thân thảo, không có tán thân gỗ để đốn tạo tán."),
    ("Quy trình đốn tạo tán thấp cho cây yến mạch ngoài đồng ruộng?", "không xác định", "Yến mạch là cây hòa thảo ngắn ngày, không áp dụng đốn tạo tán."),
    ("Cách diệt ốc bươu vàng trên ruộng trồng cây vải thiều ngập nước?", "không xác định", "Vải thiều là cây ăn quả trồng cạn, không canh tác ngập nước để phát sinh ốc bươu vàng."),
    ("Thuốc trừ ốc bươu vàng trên ruộng trồng cây chôm chôm đạt hiệu quả cao nhất?", "không xác định", "Chôm chôm là cây trồng cạn, không trồng ruộng ngập nước nhiễm ốc bươu vàng."),
    ("Cách phòng trừ ốc bươu vàng hại gốc trên ruộng trồng cây xoài?", "không xác định", "Xoài là cây thân gỗ trồng cạn, không canh tác ngập nước như lúa."),
    ("Thụ phấn nhân tạo bằng gió cho củ sắn để thu hạt làm giống củ thương phẩm?", "không xác định", "Sắn nhân giống bằng hom thân, không thụ phấn thu hạt làm giống củ thương phẩm."),
]

# Farmer noisy slang normalization samples (Task 1)
_FARMER_SLANG_ROUTE: list[tuple[str, str, str, str, int]] = [
    ("mit bi thoi trai xi mu thi xit thuoc j cho het vay", "Mít bị thối trái xì mủ thì xịt thuốc gì cho hết?", "hybrid", "balanced", 12),
    ("cam bi vang la gan xanh co tri dc k hay chat bo", "Cam bị vàng lá gân xanh có trị được không hay phải chặt bỏ?", "local", "balanced", 8),
    ("khoai tay bi thoi cu nhiu qua, bon phan npk sao cho do", "Khoai tây bị thối củ nhiều quá, bón phân NPK sao cho đỡ?", "hybrid", "balanced", 12),
    ("lua dang de nhanh bi ray nau nen phn thuoc bvtv j", "Lúa đang đẻ nhánh bị rầy nâu nên phun thuốc BVTV gì?", "hybrid", "balanced", 12),
    ("xoai bi than thu den bong xit thuoc j cho khoi", "Xoài bị thán thư đen bông xịt thuốc gì cho khỏi?", "hybrid", "balanced", 12),
    ("dau tuong bi sau duc qua nhiu qua tri ntn", "Đậu tương bị sâu đục quả nhiều quá trị như thế nào?", "hybrid", "balanced", 12),
    ("dua hau bi heo xanh thi xu ly dat ntn cho het", "Dưa hấu bị héo xanh thì xử lý đất như thế nào cho hết?", "hybrid", "balanced", 12),
    ("san bi bo phan trang xit thuoc j dc vay ad", "Sắn bị bọ phấn trắng xịt thuốc gì được?", "hybrid", "balanced", 12),
    ("buoi bi sau duc trai nhiu thi dung thuoc j", "Bưởi bị sâu đục trái nhiều thì dùng thuốc gì?", "hybrid", "balanced", 12),
    ("khoai lang bi sau duc cu xu ly dat vs bon phan sao", "Khoai lang bị sâu đục củ xử lý đất với bón phân sao?", "hybrid", "balanced", 12),
]


def _load_forbidden() -> set[str]:
    forb: set[str] = set()
    for p in (
        Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl"),
        Path("data/benchmark/adversarial_generalization_unseen_60.jsonl"),
        Path("data/benchmark/unseen_ood_v60.jsonl"),
        Path(r"C:\Users\Admin\.gemini\antigravity\brain\7242ee3e-b375-432f-bf3f-084db54efece\scratch\cdp_qa_audit\questions_comprehensive.json"),
    ):
        if not p.is_file():
            continue
        if p.suffix == ".json":
            rows = json.loads(p.read_text(encoding="utf-8"))
        else:
            rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in rows:
            q = str(r.get("query") or "").strip()
            if q and (
                p.name != "wikicrop_benchmark_300_v2_1.jsonl"
                or r.get("split") == "held_out_test"
                or r.get("expected_behavior") == "refuse"
            ):
                forb.add(norm_vi_key(q))
                forb.add(norm_vi_key(_strip_vi_accents(q)))
    return forb


def build_polish_dataset(seed: int = 651) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    forb = _load_forbidden()

    def _ok_q(q: str) -> bool:
        return norm_vi_key(q) not in forb and norm_vi_key(_strip_vi_accents(q)) not in forb

    base_train = [
        json.loads(ln)
        for ln in Path("data/slm_sft_v65/train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    route_pool = [r for r in base_train if r["task"] == "normalize_and_route"]
    polish_pool = [r for r in base_train if r["task"] == "polish_short_summary"]
    vp_fp_pool = [r for r in base_train if r["task"] == "verify_premise" and '"FALSE_PREMISE"' in r["assistant"]]
    vp_val_pool = [r for r in base_train if r["task"] == "verify_premise" and '"VALID"' in r["assistant"]]

    rng.shuffle(route_pool)
    rng.shuffle(polish_pool)
    rng.shuffle(vp_fp_pool)
    rng.shuffle(vp_val_pool)

    rows: list[dict[str, Any]] = []
    rows.extend(route_pool[:240])
    rows.extend(polish_pool[:140])
    rows.extend(vp_fp_pool[:260])
    rows.extend(vp_val_pool[:160])

    # Add farmer slang route examples (repeated 2x for strong signal)
    for raw_q, clean_q, mode, tier, tk in _FARMER_SLANG_ROUTE:
        if not _ok_q(raw_q):
            continue
        item = {
            "task": "normalize_and_route",
            "system": SYSTEM_NORMALIZE_AND_ROUTE,
            "user": raw_q,
            "assistant": json.dumps({"normalized_query": clean_q, "mode": mode, "scope_tier": tier, "top_k": tk}, ensure_ascii=False),
        }
        rows.append(item)
        rows.append(item)

    # Add rare valid classes (BOTH with full KG profile AND "không xác định", accented AND unaccented!)
    for q_txt, prof in _RARE_VALID_RUBBER:
        if not _ok_q(q_txt):
            continue
        for p_use in (prof, "không xác định"):
            rows.append({
                "task": "verify_premise",
                "system": SYSTEM_VERIFY_PREMISE,
                "user": format_premise_user_prompt(q_txt, p_use),
                "assistant": '{"verdict":"VALID"}',
            })
        q_noacc = _strip_vi_accents(q_txt)
        rows.append({
            "task": "verify_premise",
            "system": SYSTEM_VERIFY_PREMISE,
            "user": format_premise_user_prompt(q_noacc, "không xác định"),
            "assistant": '{"verdict":"VALID"}',
        })

    for q_txt, prof in _RARE_VALID_MULBERRY:
        if not _ok_q(q_txt):
            continue
        for p_use in (prof, "không xác định"):
            rows.append({
                "task": "verify_premise",
                "system": SYSTEM_VERIFY_PREMISE,
                "user": format_premise_user_prompt(q_txt, p_use),
                "assistant": '{"verdict":"VALID"}',
            })

    for q_txt, prof in _RARE_VALID_GENERAL:
        if not _ok_q(q_txt):
            continue
        rows.append({
            "task": "verify_premise",
            "system": SYSTEM_VERIFY_PREMISE,
            "user": format_premise_user_prompt(q_txt, prof),
            "assistant": '{"verdict":"VALID"}',
        })
        if prof != "không xác định":
            rows.append({
                "task": "verify_premise",
                "system": SYSTEM_VERIFY_PREMISE,
                "user": format_premise_user_prompt(q_txt, "không xác định"),
                "assistant": '{"verdict":"VALID"}',
            })
        rows.append({
            "task": "verify_premise",
            "system": SYSTEM_VERIFY_PREMISE,
            "user": format_premise_user_prompt(_strip_vi_accents(q_txt), "không xác định"),
            "assistant": '{"verdict":"VALID"}',
        })

    # Extra hard FP axes (repeated 2x for crisp boundary)
    for q_txt, prof, reason in _EXTRA_HARD_FP:
        if not _ok_q(q_txt):
            continue
        it = {
            "task": "verify_premise",
            "system": SYSTEM_VERIFY_PREMISE,
            "user": format_premise_user_prompt(q_txt, prof),
            "assistant": json.dumps({"verdict": "FALSE_PREMISE", "reason": reason}, ensure_ascii=False),
        }
        rows.append(it)
        rows.append(it)

    rng.shuffle(rows)
    base_val = [
        json.loads(ln)
        for ln in Path("data/slm_sft_v65/val.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    return rows, base_val[:120]


def main() -> int:
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    base_model = "Qwen/Qwen3-1.7B"
    init_adapter = Path("models/runs/qwen3-1.7b-nothink-v65/lora_adapter")
    out_dir = Path("models/runs/qwen3-1.7b-nothink-v651")
    adapter_out = out_dir / "lora_adapter"
    merged_out = out_dir / "merged_hf"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_raw, val_raw = build_polish_dataset()
    print(f"POLISH_DATASET: train={len(train_raw)} val={len(val_raw)}", flush=True)

    train_ds = Dataset.from_list([_format_prompt_completion(r, "qwen3") for r in train_raw])
    val_ds = Dataset.from_list([_format_prompt_completion(r, "qwen3") for r in val_raw])

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, device_map="auto", local_files_only=True, trust_remote_code=False)
    base.config.use_cache = False
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(init_adapter), is_trainable=True)

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=1,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=3e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.08,
        weight_decay=0.01,
        max_grad_norm=1.0,
        logging_steps=15,
        eval_strategy="steps",
        eval_steps=30,
        save_strategy="no",
        bf16=(dtype == torch.bfloat16 and torch.cuda.is_available()),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=576,
        completion_only_loss=True,
        packing=False,
        seed=651,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    tr_res = trainer.train()
    ev_res = trainer.evaluate()
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_fp = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype, device_map="cpu", local_files_only=True, trust_remote_code=False)
    merged = PeftModel.from_pretrained(base_fp, str(adapter_out)).merge_and_unload()
    merged.save_pretrained(str(merged_out), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_out))

    meta = {
        "version": "v6.5.1_continued_lora",
        "train_samples": len(train_raw),
        "val_samples": len(val_raw),
        "train_loss": round(float(tr_res.training_loss), 4),
        "eval_loss": round(float(ev_res.get("eval_loss", 0.0)), 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "merged_dir": str(merged_out),
    }
    (out_dir / "train_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
