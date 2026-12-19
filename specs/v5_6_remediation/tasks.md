# Tasks & Convergence Audit: WikiCrop-KG v5.6 Remediation

## Danh sách Công việc (`T-01` .. `T-10`)

- [x] **T-01**: Viết `specs/v5_6_remediation/{spec.md, plan.md, tasks.md}` chốt toàn bộ `REQ-KG56-01..10`, `F-36..F-45`, `EVAL-KG56-01..02`.
- [x] **T-02**: Viết bộ kiểm thử TDD Red (`tests/test_kg_v56_remediation.py`) phủ `REQ-KG56-01..09` và chạy `pytest` xác nhận trạng thái Red -> Green.
- [x] **T-03**: Tạo `data/curation/kg_curation_v56.json`, `data/curation/triage_waivers_v56.json`, cập nhật `curation_rules.py` (`load_curation_v56`).
- [x] **T-04**: Cập nhật `pesticide_safety_gate.py` (cảnh báo BVTV cấm tại VN giữ hiển thị, bỏ `generic_untargeted` sai, mở rộng lọc phi vật tư), `physics_unit_gate.py` (mở rộng OCR độ nhiệt/Brix giữ nguyên số, tháng dương lịch/giờ đồng hồ, `3-4‰`, cận mở, sót định lượng), `edc_canonicalizer.py` & `trait_families.py` (`P2O5`/`K2O`, tách `trait_family` đơn vị).
- [x] **T-05**: Cập nhật `v53_remediation.py` & `neo4j_loader.py` cho nhánh `is_v56`: đóng kín cách ly `{245,331,382,863,864}`, đảo/xóa/tái phân loại các cạnh phủ định & sai vị từ, sửa tách chủ thể đa loài, bỏ `page_context_bridge` thiếu `quote`, trích `baseline_subject_name` + phát sinh `DOI_CHUNG_VOI`, sửa `LIEN_KET_TOI`, gán `PhienChay.status = "completed"`.
- [x] **T-06**: Cập nhật `community_builder.py` (loại `taxonomy_backbone` khỏi `non_q_nodes`, siết OCR `260C`/`5-25oC`, tăng thuần nhất họ thực vật), `graphrag_index.py` (xuất `char_start`/`char_end`, `regulatory_status`, `banned_materials`, `baseline_subject_name`), `cli.py`, và `scripts/audit_kg_index.py` (`v56_deep_checks`).
- [x] **T-07**: Cập nhật `graphrag_query.py`, `synthesizer.py`, `neo4j_explorer.py`, `answer_formatter.py`, `app.py` để giữ khả năng truy xuất và render cảnh báo pháp lý BVTV cấm nhất quán, không vi phạm `ungrounded_sentence_rate`.
- [x] **T-08**: Chạy TDD Green (`pytest tests/test_kg_v56_remediation.py -q`, `pytest -q`, `ruff check`).
- [x] **T-09**: Build `data/graphrag_index_v56` và chạy `scripts/audit_kg_index.py` -> `data/runs/audit_kg_v56.json` xác thực 0 lỗi.
- [x] **T-10**: Nạp `--reset` lên Live Neo4j AuraDB, đối khớp 1-1 node/cạnh/`PhienChay.status`, chạy Web App `/api/health` + `/api/ask` smoke test, và cập nhật bảng Hội tụ (`Convergence Matrix`) bên dưới.

---

## Convergence Matrix (Cập nhật sau bước T-10)

| Yêu cầu | Kiểm thử TDD (`tests/test_kg_v56_remediation.py`) | Cổng Audit (`audit_kg_v56.json`) / Live Neo4j | Trạng thái |
|---|---|---|---|
| `REQ-KG56-01` (BVTV cấm có cảnh báo) | PASS (`test_v56_banned_bvtv_*`) | `unlabelled_banned_bvtv_facts = 0`; Live: `95` `HuongDanDacTri` + `10` `BuocCanhTac` gắn `banned_or_withdrawn_vn` | **DONE** |
| `REQ-KG56-02` (Cực tính, vị từ & chủ thể) | PASS (`test_v56_negation_polarity_*`) | `adverse_thich_hop_voi_inversions = 0`; `facts_missing_subject = 0` | **DONE** |
| `REQ-KG56-03` (Đóng kín cách ly & cộng đồng) | PASS (`test_v56_quarantine_community_exclusion`) | `quarantined_community_leaks = 0`; `quarantined_edges_missing_flag = 0` | **DONE** |
| `REQ-KG56-04` (OCR độ nhiệt/Brix/hóa chất) | PASS (`test_v56_ocr_degree_detection_*`) | `community_0oc_leaks = 0`; `element_oxide_cross_aliases = 0`; `ocr_temp_suspect_count = 68` | **DONE** |
| `REQ-KG56-05` (Đơn vị, tháng, định tính VI) | PASS (`test_v56_calendar_months_*`) | `rainfall_cm_errors = 0`; `brix_percent_errors = 0`; `unconverted_or_raw_with_canonical_unit = 0` | **DONE** |
| `REQ-KG56-06` (Làm sạch bản thể 17 nhãn) | PASS (`test_v56_curation_loader_present`) | `cross_label_collisions = 0`; `taxon_rank_violations = 0`; `orphan_taxa_count = 0` | **DONE** |
| `REQ-KG56-07` (Cộng đồng & 0 empty quote) | PASS (`test_v56_quarantine_community_exclusion`) | `ungrounded_page_context_bridge_edges = 0`; `flat_lcc_ratio_excl_plantae = 1.0` (`9.462 / 9.462`) | **DONE** |
| `REQ-KG56-08` (`DOI_CHUNG_VOI`, `baseline`, `status`, offsets) | PASS (`test_v56_negation_polarity_*`) | `relative_obs_with_baseline = 245 / 259`; `doi_chung_voi_edges = 198`; `PhienChay.status = "completed"`; `missing_evidence_offsets = 0` | **DONE** |
| `REQ-KG56-09` (`audit_kg_index.py` `v56_deep_checks`) | PASS (`test_v56_audit_deep_checks_*`) | `audit_kg_v56.json`: `schema_violations = 0`, `unwaived_tier3_blocking = 0`, tất cả deep checks `= 0` | **DONE** |
| `REQ-KG56-10` (Live AuraDB `--reset` & Web smoke) | PASS (Live Parity + TestClient) | Live AuraDB `29.024` nodes, `85.056` edges, `all_passed = true`; `/api/health` 200; `/api/ask` 200 có cảnh báo cấm | **DONE** |
