# Tasks: WikiCrop-KG v7.4 Query Coverage & Entity Hygiene

## Danh sách Task Nguyên tử

- [x] **T-01**: Lập bộ tài liệu đặc tả SDD (`spec.md`, `plan.md`, `tasks.md`) tại `specs/v7_4_query_coverage/`.
- [x] **T-02**: Pha RED — Viết `tests/test_v74_query_coverage.py` bao phủ `AC-V74-01a..d` .. `AC-V74-06b` và `F-83..F-88`, chạy xác nhận FAIL hợp lệ.
- [x] **T-03**: Cập nhật `src/wikicrop_kg/graph/graphrag_index.py` (hydrate relationships & `page_title`, mở rộng `_VI_COMPOUND_MASK_RE`, siết khớp 1-token rời, nâng cấp `parse_numeric_constraints` + `evaluate_fact_constraints_strict` ưu tiên `canonical_value_min/max`).
- [x] **T-04**: Tạo `src/wikicrop_kg/web/concept_qa.py` hỗ trợ song song Neo4j và `LocalGraphRAGIndex` cho `banned_bvtv_catalog`, `relation_centric`, `concept_definition`, `numeric_corpus_filter`, `season_inverse`.
- [x] **T-05**: Bổ sung 6 phương thức Cypher an toàn vào `src/wikicrop_kg/web/neo4j_explorer.py` (và bổ sung `canonical_value_min/max` vào truy vấn fact/trait).
- [x] **T-06**: Cập nhật `src/wikicrop_kg/graph/synthesizer.py` và `src/wikicrop_kg/web/answer_formatter.py` (làm sạch tên sâu bệnh, lọc số học, `_format_nutrient_overview`, trả lời Yes/No trực diện).
- [x] **T-07**: Tích hợp `concept_qa`, `nutrient_members`, kích hoạt numeric trait query, khóa vệ sinh đồ thị trong `src/wikicrop_kg/web/app.py`, và khóa tạm nút gạt `AI Cục bộ` khi đang gửi trong `src/wikicrop_kg/web/static/app.js`.
- [x] **T-08**: Chạy toàn bộ test mới + hồi quy (`179/179 passed`) + `ruff check` (`All checks passed!`) + smoke test 25 câu trên `LocalGraphRAGIndex` với E5 embedder thật; cập nhật ma trận hội tụ dưới đây.

## Ma trận Hội tụ (`REQ-*` / `AC-*` / `F-*`)

| Mã | Mô tả | Task | Bằng chứng kiểm chứng | Trạng thái |
|---|---|---|---|---|
| `REQ-V74-01` / `AC-V74-01a..d` / `F-83` | Vệ sinh thực thể 1-token, hydrate local index, khóa đồ thị rỗng, khóa toggle AI khi đang chạy | T-03, T-07 | `test_local_index_hydrates_relationship_names_and_masks_compounds`, `test_concept_definition_xen_canh_no_spurious_cam_canh`, `test_web_app.py` (59 passed), `app.js` `isAskingInFlight` | Done |
| `REQ-V74-02` / `AC-V74-02a..c` / `F-84` | Định nghĩa khái niệm canh tác, chỉ tiêu/thang đo, kỹ thuật/phân biệt & giữ cổng OOD | T-04, T-05, T-07 | `test_metric_and_practice_definitions_brix_ph_rootstock_ipm_fertilizer`, `test_ood_and_non_kg_crop_guards_preserved`, smoke test 9/9 câu định nghĩa `answered` | Done |
| `REQ-V74-03` / `AC-V74-03a..c` / `F-85` | Truy vấn quan hệ toàn kho + lọc đích (`CO_KY_CHU_PHU` cỏ dại...) | T-04, T-05, T-07 | `test_relation_centric_corpus_queries`, smoke test 7/7 câu quan hệ `answered` | Done |
| `REQ-V74-04` / `AC-V74-04a..c` / `F-86` | Lọc ngưỡng số học & khoảng giá trị có quy đổi đơn vị + từ chối cực đoan trung thực | T-03, T-04, T-06, T-07 | `test_numeric_and_range_constraints`, smoke test 4/4 câu (`>8 tấn/ha`, `>50 tấn/ha`, `<95 ngày`, `pH 5.5-6.5`) | Done |
| `REQ-V74-05` / `AC-V74-05a..c` / `F-87` | Danh mục BVTV cấm toàn cục + inverse Dưỡng chất & Mùa vụ | T-04, T-05, T-06, T-07 | `test_global_banned_bvtv_catalog_and_nutrient_season_inverse`, smoke test 3/3 câu (`49` hoạt chất cấm, `28` kết quả Vitamin C, `40` kết quả Đông Xuân) | Done |
| `REQ-V74-06` / `AC-V74-06a..b` / `F-88` | Xác minh Có/Không trực diện cặp quan hệ & kháng sâu bệnh 1 giống + sạch `"đạo ôn không"` | T-06 | `test_yes_no_verification_cross_crop_and_pest_resistance`, smoke test 2/2 câu | Done |
