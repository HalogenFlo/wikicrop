# Kế hoạch Kỹ thuật (`HOW`): WikiCrop-KG v5.7 & Local SLM Assistant (`rev-3`)

## 1. Kiến trúc Tích hợp 2 Biên + Fallback 3 Tầng

```text
User Query (raw)
   │
   ▼
[Out-of-Scope Gate] (kiểm tra trên raw)
   │
   ▼
[LocalQueryPlanner]  <-- Optional GGUF SLM (`[NORMALIZE_AND_ROUTE]`)
   │   ├── Fallback tất định (`classify_query_mode` + `_resolve_retrieval_budget`)
   │   └── Anchor-Union (bảo toàn 100% mã giống, con số, cụm ngoặc kép từ raw)
   ▼
[Out-of-Scope & False-Premise Gate] (kiểm tra thêm trên normalized_query)
   │
   ▼
[WikiCropGraphRAG + OfflineEvidenceSynthesizer] (giữ nguyên Map-Reduce & Safe Refusal)
   │   └── Raw `" | "` draft_answer + retrieved context + banned_bvtv warnings
   ▼
[format_web_answer] (dựng `key_specs`, `answer_points`, `summary_paragraphs` tất định)
   │
   ▼
[LockedFactRewriter] <-- Optional GGUF SLM (`[REWRITE_LOCKED_FACTS]`)
   │   ├── Tách riêng cảnh báo pháp lý BVTV cấm trước khi gọi SLM
   │   ├── Strip `<think>` cho Qwen3, non-blocking lock `timeout=0.3s`
   │   ▼
   └── [DeterministicFidelityVerifier] (số Decimal VN, đơn vị, mã giống/BVTV, cực tính phủ định)
         ├── PASS -> giữ bản viết lại mạch lạc + ghép nguyên văn cảnh báo BVTV cấm
         └── FAIL / TIMEOUT / FALLBACK -> giữ nguyên bản tất định gốc (`0%` sửa nội dung)
```

## 2. Phân tách File & Module
- **Kiểm toán & Đồ thị `v5.7` (local only)**:
  - `scripts/export_kg_audit_dossier.py` (mới, read-only local + Live Neo4j read-only)
  - `data/curation/kg_curation_v57.json`, `data/curation/triage_waivers_v57.json`
  - `src/wikicrop_kg/canonicalize/curation_rules.py`, `src/wikicrop_kg/graph/v53_remediation.py`, `src/wikicrop_kg/graph/graphrag_query.py`, `src/wikicrop_kg/cli.py`, `scripts/audit_kg_index.py`
  - `tests/test_kg_v57_remediation.py`
- **AI Local Chuyên biệt 2 Tác vụ**:
  - `src/wikicrop_kg/local_ai/{__init__.py, gguf_runner.py, fidelity_verifier.py, planner.py, rewriter.py, facade.py}`
  - `src/wikicrop_kg/config.py`, `pyproject.toml`, `.env.example`, `deploy/install_linux.sh`
  - `src/wikicrop_kg/web/{app.py, static/index.html, static/app.js}`
  - `tests/test_local_ai_fidelity.py`, `tests/test_web_app.py`
- **Dataset SFT, Huấn luyện 4 Model & Benchmark Arena (`agy` Judge)**:
  - `scripts/build_slm_sft_dataset.py`, `tests/test_slm_dataset_no_leakage.py`
  - `scripts/train_slm_lora.py`, `scripts/export_slm_gguf.py` (chạy trong `.venv-slm`)
  - `scripts/eval_slm_arena_agy_judge.py`
- **Đóng gói cục bộ (không commit/push)**: `models/*.gguf`, `models/manifest_sha256.json`, `.venv-slm/`, `data/slm_sft/`, `data/graphrag_index_v57/` (đều nằm trong `.gitignore`).

## 3. Chiến lược Kiểm chứng
1. TDD Red -> Green cho `v5.7`, `DeterministicFidelityVerifier`, `LocalQueryPlanner`, Graceful Fallback, Web UI bỏ 2 nút chọn và kiểm tra chống rò rỉ dữ liệu SFT.
2. Kiểm toán độc lập qua `/cdp-research-orchestrator` (`FINAL_REPORT.md`) + `audit_kg_v57.json`.
3. Chấm mù 5 hệ thống (`OfflineDeterministic` + 4 SLM GGUF chạy CPU `n_threads=4`) trên `held_out_test (120)` và `unseen_60` bằng trọng tài LLM `agy.exe` (`AgyTransport`, `max_concurrency=1`, `timeout_s=240`, `agy_model_pass2`).
4. Đúc kết `LESSONS_BRIEF.md` qua `research_loop.py distill-results`.
5. `pytest -m "not integration" -q`, `ruff check`, FastAPI smoke test (bật GGUF & cưỡng bức fallback tắt GGUF), kiểm tra `git status` sạch file nặng.
