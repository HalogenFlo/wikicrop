# Technical Plan: WikiCrop-KG v6.0 Clean Rebuild

## 1. Chiến lược Kiến trúc Tổng thể

```text
data/stage1 (frozen)
   └─► ingest/stage1_v60.py ──► data/stage1_v60/ (clean infobox, ocr_zero_c_flag, content_hash, 100% unit_id parity)
                                       │
                                       ▼
extract/schemas_v60.py + prompts_v60.py + parallel_runner.py (AGY 10–15 workers, adaptive throttle, WAL resume)
                                       │
                                       ▼
                           data/checkpoints_v60.sqlite (OK / PASS1_OK)
                                       │
                                       ▼
canonicalize/v60_pipeline.py (EDC + clustering + alias guard + unit canonicalizer)
   + graph/v60_builder.py (Materialized N-ary → Binary Projection)
   + verify/shacl_gate.py + rules_v60.json (Declarative hard gate, 0 waivers)
   + graph/v60_cdc_loader.py (content_hash idempotent MERGE upsert)
                                       │
                                       ▼
                           data/graphrag_index_v60/
                                       │
                                       ▼
retrieval/ (UnifiedRetrievalEngine: EntityLinker + Hybrid RRF + Cross-Encoder CPU + PPR + Typed IR)
   + Local AI Option B:
       • Input:  LocalQueryPlanner (`[NORMALIZE_AND_ROUTE]`)
       • Output: Cross-Encoder filtered evidence → Structured Evidence Composer → Optional `[POLISH_SHORT_SUMMARY]` + DeterministicFidelityVerifier
```

## 2. Bản đồ Module (Tách sạch khỏi `v5.x`)

| Pha | Module mới | Vai trò | Không đụng vào |
|---|---|---|---|
| **1** | `src/wikicrop_kg/ingest/stage1_v60.py` | Dọn tiền tố infobox thô, gắn cờ `ocr_zero_c_flag`, sinh `content_hash`, giữ 100% `unit_id` | `data/stage1/` |
| **1** | `src/wikicrop_kg/extract/schemas_v60.py` | `ExtractedEntityV60`, `ExtractedTraitObservationV60`, `BlockExtractionResultV60` | `extract/schemas.py` |
| **1** | `src/wikicrop_kg/extract/prompts_v60.py` | Prompt `v6.0` gọn, schema-first (`attribute_canonical` + qualifiers) | `extract/prompts.py` |
| **1** | `src/wikicrop_kg/extract/parallel_runner.py` | `BlockExtractorV60` + `ParallelExtractionRunner` (10–15 luồng, adaptive throttle, retry, resume) | `data/checkpoints.sqlite` |
| **1** | `src/wikicrop_kg/cli.py` | Thêm subcommand `stage1-v60`, `extract-v60`, `build-v60` (non-breaking) | Lệnh cũ `stage1`, `extract`, `index` |
| **2** | `src/wikicrop_kg/canonicalize/edc_v60.py` | EDC + rào cản sinh học/hóa học (`F-78`) + khóa tổ hợp (`F-73`) | `v53_remediation.py` |
| **2** | `src/wikicrop_kg/verify/unit_norm_v60.py` | Chuẩn hóa đơn vị vật lý & giữ cờ OCR không chia 10 (`F-79`) | `physics_unit_gate.py` |
| **2** | `src/wikicrop_kg/verify/shacl_gate.py` + `rules_v60.json` | Cổng SHACL/Schema khai báo (chặn trước khi ghi, 0 waiver) | `triage_waivers_v57.json` |
| **2** | `src/wikicrop_kg/graph/projection_v60.py` + `build_v60.py` + `cdc_sync.py` | Chiếu cạnh N-ary → Binary + cảnh báo BVTV cấm + Louvain + CDC upsert | `data/graphrag_index_v52..v57` |
| **4** | `src/wikicrop_kg/retrieval/` | `UnifiedRetrievalEngine` (`BM25+`, Cross-Encoder CPU, HippoRAG 2 PPR, Typed IR, không trần 1.800) | Không xóa file cũ trước khi parity pass |
| **4** | `src/wikicrop_kg/local_ai/` | Chế độ `[POLISH_SHORT_SUMMARY]` (Option B), bỏ LLM line-filtering | Giữ `DeterministicFidelityVerifier` |

## 3. Quyết định Kiến trúc (ADR ngắn)

- **ADR-01 (Đóng băng `v5.x`, mở nhánh `v60`):** Cho phép đối chứng A/B công bằng giữa `v5.7` và `v6.0` trên cùng Benchmark 300 `v2.1` và dễ rollback.
- **ADR-02 (Phương án B cho AI Local trên server `/home/sv/wikicrop`):** Giữ SLM GGUF CPU cho chuẩn hóa/định tuyến đầu vào (`96.7%` accuracy) và trau chuốt tóm tắt ngắn đầu ra sau khi Cross-Encoder lọc sạch; loại bỏ lọc từng dòng bằng LLM (nguồn gây trễ `15.5s` và tụt điểm).
- **ADR-03 (Pilot 30 block trước Full 828):** 828 blocks tốn nhiều giờ AGY quota; chạy Pilot 30 block khó nhất để kiểm định schema/prompt/SHACL và đo mức `--workers` tối ưu (5–10 luồng) trước khi mở rộng full.
- **ADR-04 (Test-First Strict TDD):** Mỗi pha đều viết test từ `REQ-*`/`AC-*`/`F-*`, chạy thấy **RED**, rồi mới triển khai tối thiểu để **GREEN**; cấm sửa/làm yếu test đã khóa.

## 4. Chiến lược Kiểm thử & Đánh giá (`EVAL-*`)
- **Pha 1 (Unit & Concurrency Tests):**
  - `tests/test_v60_stage1_and_extract.py`: infobox cleaning, `ocr_zero_c_flag` precision, `unit_id` parity, Pydantic validators cho `attribute_canonical`/alias/cultivar codes/`DieuKienMoiTruong`, contract `prompts_v60`.
  - `tests/test_v60_parallel_extract_resume.py`: 8-worker SQLite WAL thread safety + concurrency proof, transient retry không abort batch, adaptive throttle + graceful stop khi quota, exact `--resume` từ `OK` & `PASS1_OK`.
- **Pha 2 (Canonicalization, SHACL, Projection, CDC):** `tests/test_v60_canonicalize_shacl_cdc.py`.
- **Pha 4 (Unified Retrieval, UI Graph Fidelity, Option B SLM):** `tests/test_v60_unified_retrieval_and_ui.py`.
- **Pha 5 (Benchmark E2E):** `eval_benchmark_300.py`, `eval_unseen_adversarial.py`, `eval_ui_graph_fidelity.py`, `eval_global_analytics.py`, Live Neo4j Parity, LLM-Judge mới + bảng chấm tay `KC1`.
