# Tasks & Convergence Matrix: WikiCrop-KG v5.7 & Local SLM Assistant

## Danh sách Công việc (`T-01` .. `T-08`)

- [x] **T-01**: Lưu spec SDD, cập nhật `.gitignore`, viết `scripts/export_kg_audit_dossier.py` (local `v5.6` + READ-ONLY Live Neo4j) và chạy `/cdp-research-orchestrator` kiểm toán toàn bộ node & quan hệ -> `FINAL_REPORT.md` (12 nguồn NotebookLM `cc27ca99-e404-4dfc-ae63-d1627265fde9`, synthesis 14.982 ký tự).
- [x] **T-02**: Lập nhánh vá đồ thị `v5.7` ở local (`kg_curation_v57.json`, `v53_remediation.py`, `audit_kg_index.py`), đồng bộ Cypher 2-hop trong `graphrag_query.py` (23 cạnh domain), build `data/graphrag_index_v57` đạt **0 lỗi trên mọi gate** (`data/runs/audit_kg_v57.json`; không reset Neo4j AuraDB từ xa).
- [x] **T-03**: Xây dựng `src/wikicrop_kg/local_ai/` (`gguf_runner` ưu tiên tiến trình con `llama-server` dynamic CPU SIMD + fallback `llama-cpp-python` -> tất định, `fidelity_verifier`, `planner`, `rewriter`, `facade`), cập nhật `config.py`, `pyproject.toml`, `.env.example`, `deploy/install_linux.sh`, CLI `wikicrop-kg ask`, kèm TDD `tests/test_local_ai_fidelity.py` (đã smoke test `qwen2.5-0.5b` GGUF qua `llama-server.exe` thành công: `used_slm=True`, `accepted=True`).
- [x] **T-04**: Cập nhật Web App (`app.py`, `index.html`, `app.js`) bỏ `#mode-select` và `#topk-select`, co giãn `visibleExcerptCount`, hiển thị badge tự chọn & câu chuẩn hóa, đóng sạch `local_ai_backend` trong lifespan, cập nhật `tests/test_web_app.py`.
- [x] **T-05**: Viết `scripts/build_slm_sft_dataset.py` sinh tập SFT 2 tác vụ (`1.719 train / 190 val`) hoàn toàn từ phía `dev`, kiểm chứng `0%` rò rỉ bằng `tests/test_slm_dataset_no_leakage.py` (pass).
- [x] **T-06**: Dựng `.venv-slm`, tải `llama-quantize`/`llama-server` xác thực (`ggml-org/llama.cpp@b13494`), huấn luyện LoRA 4 mô hình (`Qwen2.5-0.5B-Instruct` 379,38 MB, `Qwen2.5-1.5B-Instruct` 940,38 MB, `Qwen3-1.7B no_think` 1056,11 MB, `Qwen2.5-3B-Instruct` 1840,51 MB) trên RTX 3060 và xuất `GGUF Q4_K_M` + `models/manifest_sha256.json`.
- [x] **T-07**: Viết & chạy `scripts/eval_slm_arena_agy_judge.py` chấm mù 5 hệ thống (CPU `n_threads=4`, lead-clause budget `≤ 380` ký tự, cache resume) trên `held_out_test (120)` + `unseen_60 (40 refuse)` bằng trọng tài `agy` (`gemini-4-hydrogen-high`, `30/30` batch) -> `data/runs/eval_slm_arena_v57_agy_judge.json` & `data/runs/eval_slm_arena_v57_summary.md`. *(Lưu ý: phiên CDP wrap-up đã nạp `eval_slm_arena_v57_summary.md` vào NotebookLM `cc27ca99-e404-4dfc-ae63-d1627265fde9`; Gemini Web timed out ở 240s khi đang suy luận và NotebookLM chỉ chụp dòng đầu `Examining file content limits...` — không mở lại Chrome để tránh bật/tắt liên tục).*
- [x] **T-08**: Kích hoạt model thắng cuộc **`qwen3-1.7b-nothink`** làm `models/wikicrop_slm_active.gguf` (SHA-256 khớp `31fea6f3...`), vá dọn tiến trình `llama-server` nhánh early-return trong `app.py` lifespan, pass `pytest -m "not integration" -q` (**199 passed, 1 deselected**), `ruff check` sạch trên các file mới/sửa, smoke test FastAPI cả 2 chế độ (Live GGUF + Forced Fallback), `git status` sạch file nặng (100% local, chưa commit/push/reset Neo4j).

## Convergence Matrix

| Mục tiêu | Bằng chứng kiểm chứng | Trạng thái |
|---|---|---|
| `REQ-AUDIT-01` / `F-54` | `FINAL_REPORT.md` (14.982 ký tự) + `audit_kg_v57.json` (`0` lỗi mọi cổng, `v57_deep_checks` toàn `0`) + `test_kg_v57_remediation.py` | PASS |
| `REQ-SLM-01` / `F-50` / `F-56` | `test_slm_dataset_no_leakage.py` (`0%` rò rỉ) + 4 `GGUF Q4_K_M` trong `models/manifest_sha256.json` (`0.5B`, `1.5B`, `Qwen3-1.7B no_think`, `3B`) | PASS |
| `REQ-SLM-02` / `F-46..F-49` / `F-52` / `F-57` | `test_local_ai_fidelity.py` (8 passed, gồm `llama-server` HTTP/cleanup, anchor khôi phục chữ hoa tên giống, lead-clause `≤380`, dedup số trùng) | PASS |
| `REQ-UI-01` / `F-53` / `F-58` | `test_web_app.py` + FastAPI smoke test (bỏ `#mode-select`/`#topk-select`, Live GGUF `slm_used=True, slm_accepted=True`, Forced Fallback HTTP 200, cleanup OK) | PASS |
| `REQ-EVAL-01` / `F-51` / `F-55` | `eval_slm_arena_v57_agy_judge.json` (`n_judged=120 × 5` qua `gemini-4-hydrogen-high`; `qwen3-1.7b-nothink`: `40/40` Safe Refusal, `0.3000` Degraded Pass, `0.9083` Route Acc, `0.3667` AGY Pass, `1.758` Coherence, `3.617` Fidelity) | PASS (partial CDP wrap-up*) |
