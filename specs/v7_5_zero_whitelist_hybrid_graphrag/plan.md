# Kế hoạch Kỹ thuật WikiCrop-KG v7.5 (`rev-3`)

## 1. Kiến trúc 4 Trụ cột
1. **Versioned Ontologies (`data/ontology/`)**:
   - `agronomic_concepts.json` *(mới)*: toàn bộ prototype E5+R2 cho `unanchored_query_intents`, `polarity_prototypes`, `definitional_discourse_prototypes`, `relation_concepts`, `metric_concepts`, `practice_concepts`, `season_concepts`, `cultivation_phase_prototypes`, `forward_attribute_prototypes`, `query_intent_prototypes` (tách riêng khỏi `semantic_router_config.json` để bảo toàn tuyệt đối `mu_hat` và ngưỡng đã hiệu chuẩn cho OOD Gate 623 câu).
   - `unit_registry.json`: bổ sung `query_dimension_scales`, `unit_dimension_to_metric_hints`, `query_metric_prototypes` (giữ nguyên `simple_unit_map` & `unit_conversions` Stage-2).
   - `vi_normalization_lexicon.json`: bổ sung `compound_homonym_patterns`, `tax_compound_mask_patterns`, `generic_single_word_alias_noise`, `vi_stopwords`, `synth_scaffold_toks`, `cross_encoder_tokens`, `subject_scaffold_patterns`, `norm_context_guards`, `regional_concept_synonyms`.
2. **Syllable-Aware 5-Slot NFD Guard & Two-Tier Accent Map (`vi_input_norm.py`, `planner.py`)**:
   - `parse_vi_syllable_5slot(word)` + `load_known_accented_surfaces()` (lazy-cached, fallback an toàn Neo4j-only) + Exact Surface Lock + Adjacent Bigram Lock.
   - `planner.py`: Tier 1 (12 nhãn `_GUARD_LABELS`) giữ nguyên 100%; Tier 2 (`_SECONDARY_SELF_ACCENT_LABELS`) chỉ tự đăng ký `folded -> s.lower()` khi khóa chưa từng có ở Tier 1.
3. **Zero-Whitelist Index & Reranker (`graphrag_index.py`, `cross_encoder.py`)**:
   - `query_dimension_scales` + `infer_metric_hint_semantic` (cửa sổ cục bộ + R2).
   - `entity_df` gate thay tập 26 từ cứng + ngoại lệ 3 ký tự phi âm tiết Việt (`gel`).
   - Dọn sạch từ khóa Bucket A khỏi `cross_encoder.py`.
4. **Dual-Path Hybrid GraphRAG & 3-Tier Epistemic Verifier (`concept_qa.py`, `app.py`, `synthesizer.py`, `answer_formatter.py`)**:
   - Kết nối trực tiếp KG Tầng 2–5 + `text_units` Tầng 1 (`unit_embeddings` + lexical/synonym + Neo4j `:DoanVanBan`).
   - Guardrails: BVTV cấm (`75/2025/TT-BNNMT`), Unexplained Head-Concept Residual (Tier C trước SLM), Anchored GraphRAG preservation, biocontrol fungus OOD veto, environment polarity alignment (`THICH_HOP_VOI`/`CHIU_DUOC` vs `NHAY_CAM_VOI`), OCR fragment filter & `p_subj=1`.

## 2. Tệp Đóng băng (Cấm sửa)
- `src/wikicrop_kg/extract/schemas.py`, `src/wikicrop_kg/extract/prompts.py`
- `data/checkpoints*.sqlite`, `data/graphrag_index_v5*`, `data/graphrag_index_v60/*.jsonl`
- `tests/eval_v7/sealed_test.jsonl`, `tests/eval_v7/sealed_eval_report.json`
- Các thay đổi chưa commit của user trong `paper/*`, `data/live_wiki_delta_20261123.json`, `start_wikicrop.bat`.
