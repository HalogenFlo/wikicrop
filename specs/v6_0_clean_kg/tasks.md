# Tasks: WikiCrop-KG v6.0 Clean Rebuild

## Pha 0 — SDD Specification (`F-60..F-82`)
- [x] `T-01`: Tạo & cập nhật `specs/v6_0_clean_kg/spec.md`, `plan.md`, `tasks.md` (`REQ-V60-*`, `F-60..F-82`, chốt Phương án B + AGY 10–15 luồng + sửa 6 trang lỗi Infobox + neo 3 trang copy-paste + Test-First TDD).

## Pha 1 — Stage 1 sạch + Schema/Prompt `v6.0` + AGY Đa luồng 10–15 workers
- [x] `T-02` **[TEST-FIRST RED]**: Cập nhật `tests/test_v60_stage1_and_extract.py` (bao phủ `AC-V60-STAGE1-01..03`, `AC-V60-SCHEMA-01..04`, `F-60..F-64`, `F-74..F-77`).
- [x] `T-03` **[TEST-FIRST RED]**: Cập nhật `tests/test_v60_parallel_extract_resume.py` (bao phủ `AC-V60-PARALLEL-01..04`, `F-65..F-67`, `F-80` 12 workers step-down).
- [x] `T-04` **[RED GATE]**: Chạy toàn bộ 4 file test `v6.0` xác nhận `20 failed` (`ModuleNotFoundError` / `ImportError`).
- [x] `T-05` **[IMPLEMENT GREEN]**: Tạo `src/wikicrop_kg/ingest/stage1_v60.py`.
- [x] `T-06` **[IMPLEMENT GREEN]**: Tạo `src/wikicrop_kg/extract/schemas_v60.py` và `src/wikicrop_kg/extract/prompts_v60.py`.
- [x] `T-07` **[IMPLEMENT GREEN]**: Tạo `src/wikicrop_kg/extract/parallel_runner.py` và nối CLI `stage1-v60` / `extract-v60` (`max_concurrency=workers`) / `build-v60` trong `src/wikicrop_kg/cli.py`.
- [x] `T-08` **[VERIFY]**: Chạy `pytest -m "not integration" -q` -> **`238 passed, 1 deselected, 0 failed`**, `ruff check` sạch, bảo toàn 100% file đóng băng.

## Pha 2 — Canonicalization (EDC), Chiếu cạnh N-ary, SHACL & CDC Upsert
- [x] `T-09` **[TEST-FIRST RED]**: Viết `tests/test_v60_canon_shacl_cdc.py`.
- [x] `T-10` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/canonicalize/edc_v60.py` + `src/wikicrop_kg/verify/unit_norm_v60.py`.
- [x] `T-11` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/verify/shacl_gate.py` + `rules_v60.json`.
- [x] `T-12` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/graph/projection_v60.py` + `cdc_sync.py` + `build_v60.py`.

## Pha 3 — Pilot 30 Block & Full 828 Block Extraction (Live AGY)
- [x] `T-13`: Xuất `data/stage1_v60/` giữ 100% `unit_id` parity (`4,932 / 4,932`).
- [x] `T-14`: Chạy Pilot 30 block khó nhất (`--workers 12`) vào `data/checkpoints_v60.sqlite` → kiểm định `build-v60` + `shacl_gate.py` (`30/30 OK`, `0` lỗi SHACL).
- [x] `T-15`: Chạy Full 828/828 block (`12` luồng, `--resume` WAL) → xuất `data/graphrag_index_v60/` (`9,057` thực thể, `13,816` dữ kiện, `13,073` quan hệ, `162` cộng đồng, `SHACL PASS 0 vi phạm`, `embeddings.npz [4932, 384]/[162, 384]`).

## Pha 4 — `UnifiedRetrievalEngine` + AI Local Phương án B
- [x] `T-16` **[TEST-FIRST RED]**: Viết `tests/test_v60_retrieval_and_local_ai.py`.
- [x] `T-17` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/retrieval/` (`bm25.py`, `cross_encoder.py`, `ppr.py`, `engine.py`).
- [x] `T-18` **[IMPLEMENT GREEN]**: Tích hợp Option B (`SYSTEM_POLISH_SHORT_SUMMARY`, `ShortSummaryPolisher`, `size_bytes` manifest lookup) giữ `DeterministicFidelityVerifier`.
- [x] `T-19`: Sinh `data/slm_sft_v60/` (`3,240`/`360`, 0% leak); train xong LoRA `qwen3-1.7b-nothink-v60` (`train_loss=0.0049`, `eval_loss=0.0172`); xuất GGUF `models/qwen3-1.7b-nothink-v60-wikicrop-q4_k_m.gguf` (`1056.11 MB`, không ghi đè `v5.7`).

## Pha 5 — Đánh giá 4 Mặt & Convergence Audit
- [x] `T-19b`: Tạo bộ `data/benchmark/unseen_ood_v60.jsonl` mới (`18` `true_ood` + `20` `false_premise`, 0 trùng `Unseen60`).
- [x] `T-20`: Chạy `build-v60` + `shacl_gate.py` + `eval_v60_convergence.py` đối chứng `v5.7` vs `v6.0` (`SHACL PASS 0 vi phạm`, `LCC 51.69% -> 60.48%`, `quant_norm 78.25% -> 96.31%`, `TinhTrang 3,048 -> 2,578`, `DOI_CHUNG_VOI 80 -> 207`).
- [x] `T-21`: Chạy Benchmark 300 `v2.1` (`false_refusal=0.0%`, `ctx_recall=57.33%`, `3-hop=61.11%`) + `unseen_ood_v60.jsonl` (`TRR=84.21%`, `false_premise=100%`) + `Unseen60` (`FRR=0.0%`, `F1=0.8571`).
- [x] `T-22`: Chạy UI Graph Fidelity (`primary_hub=14/16 [87.5%]`, `dangling=0`, `spurious=0`, `banned_warning=3/3 [100%]`, `18/18` > `1,800` chars).
- [x] `T-23`: Chạy Local AI Option B CPU 4-thread (`eval_v60_local_ai_cpu.json`: planner `100%` SLM/anchor p50=`3.33s`, polish `100%` fidelity `8/8` p50=`3.60s`).
- [x] `T-24`: Convergence Audit toàn bộ + `neo4j_loader_v60.py` sẵn sàng local → dừng ở LOCAL báo cáo người dùng.
