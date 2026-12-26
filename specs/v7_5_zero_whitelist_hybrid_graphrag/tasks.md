# Danh sách Công việc (`v7_5_zero_whitelist_hybrid_graphrag`)

- [x] `T-06`: Lưu gói đặc tả SDD `spec.md`, `plan.md`, `tasks.md` (`rev-3`).
- [x] `T-01`: Tạo `data/ontology/agronomic_concepts.json`; mở rộng `unit_registry.json` (`query_dimension_scales`, `unit_dimension_to_metric_hints`, `query_metric_prototypes` — giữ nguyên `simple_unit_map`/`unit_conversions`) và `vi_normalization_lexicon.json` (Bucket B).
- [x] `T-07a`: TDD RED — mở rộng `tests/test_v68_zero_domain_regex.py` (static guards cả 7 file runtime) và tạo `tests/test_v75_zero_whitelist_hybrid_rag.py` (`CON-01..04`, `F-01..F-13`).
- [x] `T-02`: Cài đặt `parse_vi_syllable_5slot`, Exact KG/Lexicon Surface Lock (Step 0) + Adjacent Bigram Lock (Step 1) + 5-slot coda / missing-offglide edit (Step 2) trong `vi_input_norm.py` và Two-Tier Accent Map trong `planner.py` (cả JSONL lẫn Neo4j).
- [x] `T-03`: Chuyển `graphrag_index.py` & `cross_encoder.py` sang 0-whitelist (`query_dimension_scales`, `infer_metric_hint_semantic`, `entity_df` gate + ngoại lệ 3 ký tự phi âm tiết Việt cứu `"gel"`, JSON stopwords/compound masks).
- [x] `T-04`: Viết lại `concept_qa.py` theo Dual-Path Hybrid GraphRAG + 3-Tier Epistemic Grounding (0-whitelist, `F-03`, `F-04`, `F-06`, `F-08`, `F-12`, `F-13`).
- [x] `T-05`: Tích hợp `app.py` (Biocontrol OOD veto tách `biocontrol_entities`, Tier C trước SLM, polarity alignment, dọn Bucket A), `synthesizer.py` (tách import trực tiếp JSON tránh circular import), `answer_formatter.py`, và chặn fallback TF-IDF trên chuỗi de-lexicalized trong `semantic_router.py`.
- [x] `T-08`: Kiểm chứng hoàn tất:
  - `python -m ruff check src/wikicrop_kg tests/test_v68_zero_domain_regex.py tests/test_v74_query_coverage.py tests/test_v75_zero_whitelist_hybrid_rag.py` → **All checks passed (0 errors)**.
  - `python -m pytest` (toàn bộ repo) → **531 passed, 0 failed** (22 warnings cũ, `550.60s`).
  - `git status --short` → **0** tệp đóng băng hay tệp ngoài phạm vi (`paper/*`, `data/live_wiki_delta_20261123.json`, `start_wikicrop.bat`) bị sửa đổi.
