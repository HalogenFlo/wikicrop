# Checklist Nguyên Tử Đa Tác Tử & Điểm Chốt Carbon (`v7_12_holistic_root_remediation`)

- **Coordinator & Final Referee**: Carbon (Plan Mode)
- **Wave Dispatcher**: Execution turn (Tier 2 `gpt-6-luna` via `local_gpt_orchestrator.py`, Tier 3 Hydrogen `Model="flash"` fallback/targeted UTF-8 cleanup)
- **Strict Separation**: `paper/`, `data/benchmark/`, `tests/eval_v7/`, and `src/wikicrop_kg/core/contracts_v711.py` untouched.

## Wave 1 — `W1-red-tests` (`CP-1`: Carbon kiểm định 6 bộ test RED)
- [x] **AT-01..AT-06**: `tests/test_v712_phase1..6_*.py` + `tests/test_v712_anti_hardcode_contracts.py`
- [x] **CP-1**: Carbon kiểm tra và xác nhận `RED` (`SD-01` ghi nhận)

## Wave 2 & 2R — `W2-phase1-kg-green` (`CP-2`: Pha 1 GREEN 100%)
- [x] **AT-07 / AT-07R**: `unit_norm_v60.py`, `trait_families.py`, `trait_families.json`, `wikitext_cleaner.py`, `block_builder.py`, `schemas_v60.py`
- [x] **AT-08**: `edc_v60.py`, `curation_rules.py`, `curation_ontology.py`, `taxonomy_guard.py`, `build_v60.py`, `neo4j_loader_v60.py`, `embeddings.py`, `cli.py`
- [x] `scripts/sync_v60_pipeline.py` (kèm embeddings): `SHACL passed: true, violation_count: 0`, `embeddings.npz` `[5130, 384]` + `[285, 384]`, `degree_corruptions: 0`
- [x] **CP-2**: `45/45 passed`

## Wave 3 & 3R — `W3-phase2-retrieval-multihop-green` (`CP-3`: Pha 2 GREEN 100%)
- [x] **AT-09 / AT-09R / AT-29 / AT-41**: `entity_linker_v712.py`, `graphrag_index.py`, `global_analytics.py`, `retrieval/engine.py`
- [x] **AT-10 / AT-10R**: `graphrag_query.py`, `multihop_engine.py`, `multihop_relation_semantics.json`
- [x] **AT-11 / AT-11R / AT-11R2 / AT-23 / AT-27**: `neo4j_explorer.py`
- [x] **CP-3**: `11/11 passed`

## Wave 4 & 4R — `W4-phase3-safety-premise-fidelity-green` (`CP-4`: Pha 3 GREEN 100%)
- [x] **AT-12 / AT-12R**: `pesticide_safety_gate.py`, `unit_registry.py`, `bvtv_regulatory_registry.json`, `concept_qa.py`
- [x] **AT-13 / AT-13R / AT-34**: `premise_verifier.py`, `botanical_taxonomy_rules.json` (`common_crop_families`)
- [x] **AT-14 / AT-14R / AT-34**: `fidelity_verifier.py`
- [x] **CP-4**: `40/40 passed`

## Wave 5..12 — Tổng hợp, Đa luồng, Anaphora, AST & UI/Ops (`CP-5` & `CP-6`)
- [x] **AT-15..AT-15R / AT-25 / AT-28 / AT-29 / AT-34**: `gguf_runner.py`, `rewriter.py`, `planner.py`, `vi_input_norm.py`
- [x] **AT-16..AT-16R**: `semantic_router.py`, `ppr.py`, `cross_encoder.py`, `embeddings.py`
- [x] **AT-17 / Wave7-H / AT-35**: `answer_formatter.py`, `v711_ai_orchestrator.py`
- [x] **AT-18R / AT-22 / AT-30 / Wave9-App / AT-36 / Wave11-App / Wave12-App**: `app.py`, `config.py`
- [x] **AT-19..AT-21 / AT-37**: `app.js`, `styles.css`, `index.html` (`?v=25`), `deploy/wikicrop-web.service`, `deploy/start.sh`, `neo4j_loader.py`, `neo4j_loader_v60.py`
- [x] **REV-SPEC-13 & REV-QUALITY-13**: Two-stage non-author review trên `gpt-6-luna` cho `rev-13`; finding `RQ13-01` (`load_bvtv_registry` log cảnh báo khi thiếu file) đã đóng sạch (`check-gate: accepted`)
- [x] **SD-01..SD-04**: Ghi nhận trong `specs/v7_12_holistic_root_remediation/spec.md`
- [x] **Wave 13 (`AT-42..AT-45`, `Wave 13H/13P`)**: Khép kín cả 7 nguyên nhân gốc rễ E2E thực tế trên `data/graphrag_index_v60` (`test_v712_e2e_real_index_contracts.py` `8/8 RED -> GREEN`)
- [x] **CP-6**: Đã kiểm chứng toàn bộ `464/464` test, `21/21` E2E thực tế, `8/8` đồng thời, `check-gate: accepted`

## Ma trận Hội tụ
| Mã | Bộ kiểm chứng | Điểm chốt | Trạng thái |
|---|---|---|---|
| `AST-01` | `tests/test_v712_anti_hardcode_contracts.py` | `CP-5` | GREEN (3/3) |
| `CON-01..03` | `tests/test_v712_phase1_kg_hygiene_contracts.py` | `CP-2` | GREEN (45/45 kèm `test_v60_*`) |
| `CON-04..05` | `tests/test_v712_phase2_unified_retrieval_multihop.py` | `CP-3` | GREEN (11/11) |
| `CON-06..07` | `tests/test_v712_phase3_safety_premise_fidelity.py` | `CP-4` | GREEN (34/34 kèm `test_premise_verifier`) |
| `REQ-05` | `tests/test_v712_phase4_synthesis_anaphora_citations.py` | `CP-5` | GREEN (13/13) |
| `CON-08` | `tests/test_v712_phase5_concurrency_and_fairness.py` | `CP-5` | GREEN (18/18) |
| `REQ-07` | `tests/test_v712_phase6_ui_wikilinks_and_ops.py` | `CP-6` | GREEN (17/17) |
| `REG-01` | 12 file hồi quy (`v60..v711`, `web_app`, `local_ai_fidelity`, ...) | `CP-6` | GREEN (347/347) |
| `E2E-01` | Live E2E 21 câu + 8-user concurrency (`e2e_v712_smoke.py`) | `CP-6` | GREEN (21/21 HTTP 200, 0 warned leaks, 0 para-cite mismatch, 8/8 OK 40.9s) |
| `E2E-02` | `tests/test_v712_e2e_real_index_contracts.py` | `CP-6` | GREEN (8/8 RED -> GREEN) |
| `AUDIT-01` | `tests/test_v712_clean_architecture_audit.py` | `rev-15` | GREEN (21/21 RED -> GREEN) |
| `UI-E2E` | `tests/test_web_ui_playwright.py` | `rev-15` | GREEN (2/2) |
| `FULL-SUITE` | Toàn bộ non-eval pytest + `ruff check` + `node --check` | `rev-15` | GREEN (860/860 pytest, `ruff` 0 lỗi, `node --check` 0 lỗi, `check-gate: accepted`) |

## Wave 14–21 (`rev-15`) — Holistic Clean-Architecture Audit & Full 860-Test Convergence
- [x] **Clean-Architecture Audit (`tests/test_v712_clean_architecture_audit.py`)**: `21/21 RED -> GREEN`.
- [x] **Rà soát & chuẩn hóa kiến trúc sạch**:
  - Loại bỏ `locals()` trong `app.py`.
  - Hợp nhất entity linker: phân biệt mã giống không phân biệt hoa/thường (`ST25`) với ký hiệu hóa học phân biệt hoa/thường (`CaO`), chặn nhiễu danh từ đơn chung của `SanPhamVatTu` (`giống`, `cây`, ...), và khớp số nghiêm ngặt theo phạm vi cây trồng.
  - Cắt tỉa cạnh mật độ trồng thuần túy (`_is_pure_density_q`).
  - Chuẩn hóa E5 pooling / dynamic dim, ép `allow_pickle=False`, và bổ sung `_SPARSE_PROTO_CACHE` an toàn đa luồng (giảm thời gian build `5m48s -> 2m48s`).
  - Gán `HQ2000` `dedicated_page_id=234` và xác minh toàn bộ bất biến KG 6-tier: `13 NhomCay` (với `nhomcay:rau_mau=15`), `PhanLoaiSinhHoc` đơn cha, `0` ghost merges, `orphan_sg=[]`, `ungrounded=[]`, `SHACL passed=true, violation_count=0`, `text_units=5130`, `entities=9531`, `facts=14198`, `relationships=13601`, `communities=252`.
- [x] **SD-05**: Ghi nhận phán quyết `SD-05` dung hòa việc loại bỏ `phannhomgiong:lai_tao` (đảm bảo bất biến 6-tier `orphan_sg == []`) cùng cơ chế chặn runtime `_generic_metadata_subgroup_keys` vẫn đang hoạt động.
- [x] **Hội tụ toàn bộ (`rev-16`)**: Cập nhật từ nền `rev-15` (`860/860` non-eval pytest GREEN, `tests/test_web_ui_playwright.py` `2/2` GREEN, `ruff check` `0` lỗi, `node --check` `0` lỗi, `check-gate: accepted`); Wave 22 (`rev-16`) khép kín `RQ-14-01`, `RQ-14-05`, `RQ-14-06`, `RQ-15-01`, `F-03`, `F-04`, và `F-05`.
