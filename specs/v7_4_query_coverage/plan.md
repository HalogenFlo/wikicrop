# Technical Plan: WikiCrop-KG v7.4 Query Coverage & Entity Hygiene

## 1. Phân tích Nguyên nhân Gốc rễ (RCA)

| Nhóm lỗi | Nguyên nhân gốc rễ | Cách xử lý tận gốc |
|---|---|---|
| Nhiễm `Cam Canh`, `Cải bẹ xanh`, `Dừa thường`, `phân tổng hợp` | `_VI_COMPOUND_MASK_RE` chưa che các từ ghép kỹ thuật canh tác/tần suất; `LocalGraphRAGIndex.search_local` cho điểm `f1` với chỉ 1 token chung trên thực thể nhiều từ; `app.py` chưa lọc `entities` khi `primary_focus_keys` rỗng; `LocalGraphRAGIndex` chưa hydrate `src_name`/`dst_name`. | Che từ ghép giữ nguyên tọa độ ký tự; siết matching `ov == 1`; hydrate `relationships` & `page_title`; khóa đồ thị khi `primary_focus_keys` rỗng. |
| Định nghĩa `xen canh`, `gốc ghép`, `độ Brix`, `pH`, `IPM`, `bón lót vs bón thúc` | Không có nhánh tổng hợp khái niệm từ ontology + cạnh quan hệ + `BuocCanhTac`/`QuanSatTinhTrang`; cổng `no_domain_entity` chặn `NOT_FOUND`. | Tạo module chuyên biệt `src/wikicrop_kg/web/concept_qa.py` hỗ trợ cả Neo4j và `LocalGraphRAGIndex`. |
| Truy vấn quan hệ toàn kho (`XEN_CANH_VOI`, `LUAN_CANH_VOI`, `LAM_GOC_GHEP_CHO`, `HO_TRO_CHAN_GIO`, `TRUYEN_BOI`, `CO_KY_CHU_PHU`, `KE_NHIEM`) | Chỉ xử lý khi có neo thực thể cây/giống; thiếu truy vấn trực tiếp theo `rel_type` + `target_filter`. | Bổ sung `relation_centric` trong `concept_qa.py` + `Neo4jExplorer.get_edges_by_rel_types`. |
| Lọc ngưỡng số học & khoảng (`> 8 tấn/ha`, `< 95 ngày`, `pH 5.5-6.5`) | `parse_numeric_constraints` chưa hỗ trợ `brix` / ngữ cảnh `pH` rộng và chưa gắn `metric_hint`; `_build_variety_recommendation_answer` chưa áp bộ lọc số học; thiếu nhánh lọc toàn kho không neo cây. | Mở rộng `parse_numeric_constraints` + hàm `evaluate_fact_constraints_strict`; áp lọc trong `_build_variety_recommendation_answer` và nhánh `numeric_corpus_filter`. |
| Danh mục BVTV cấm, Dưỡng chất, Mùa vụ | `DiaDanh:viet_nam` chiếm quyền câu hỏi danh mục cấm toàn cục; thiếu `get_nutrient_member_plants` / `get_season_member_plants` và `_format_nutrient_overview`. | Chặn `DiaDanh:viet_nam` khi `banned_bvtv_catalog`; bổ sung truy vấn tổng hợp từ `bvtv_regulatory_registry.json` + facts `banned_or_withdrawn_vn`; thêm nhánh dưỡng chất và mùa vụ sạch chủ thể. |
| Câu hỏi `Yes/No` & chuỗi `"đạo ôn không"` | `_extract_query_pest_phrases` chưa cắt tiểu từ nghi vấn cuối cụm; `_build_direct_graph_answers` chưa có nhánh kết luận trực diện cho cặp quan hệ 2 thực thể và kháng bệnh 1 giống cụ thể. | Cắt sạch tiểu từ nghi vấn và gộp biến thể `"bệnh "`/`"nấm "`; thêm nhánh kết luận Có/Không trực diện và lọc `prose_candidates`. |
| Lệch trạng thái nút gạt `AI Cục bộ` khi đang chạy | `useAiToggle` không bị khóa trong lúc `/api/ask` đang thực thi. | Theo dõi `isAskingInFlight` trong `app.js`, khóa tạm `useAiToggle.disabled = true` và khôi phục ở `finally`. |

## 2. Bản đồ Module Thay đổi

| Tệp | Vai trò |
|---|---|
| `src/wikicrop_kg/graph/graphrag_index.py` | Hydrate `relationships` & `page_title` trong `LocalGraphRAGIndex.__init__`; mở rộng `_VI_COMPOUND_MASK_RE`; siết khớp bán phần 1-token; nâng cấp `parse_numeric_constraints` & thêm `evaluate_fact_constraints_strict`. |
| `src/wikicrop_kg/web/concept_qa.py` *(mới)* | `classify_unanchored_agronomic_query` & `execute_unanchored_agronomic_query` cho `banned_bvtv_catalog`, `relation_centric`, `concept_definition`, `numeric_corpus_filter`, `season_inverse` (hỗ trợ song song Neo4j và `LocalGraphRAGIndex`). |
| `src/wikicrop_kg/web/neo4j_explorer.py` | Thêm `get_edges_by_rel_types`, `get_trait_metric_examples`, `get_practice_concept_evidence`, `get_all_banned_material_facts`, `get_nutrient_member_plants`, `get_season_member_plants`. |
| `src/wikicrop_kg/graph/synthesizer.py` | Làm sạch `_extract_query_pest_phrases` (cắt tiểu từ nghi vấn/mức độ cuối cụm). |
| `src/wikicrop_kg/web/answer_formatter.py` | Khử trùng lặp tên sâu bệnh trong `_extract_pest_focus`; áp lọc số học trong `_build_variety_recommendation_answer`; thêm `_format_nutrient_overview`; thêm kết luận Có/Không trực diện cho cặp quan hệ và kháng bệnh 1 giống. |
| `src/wikicrop_kg/web/app.py` | Tích hợp `concept_qa`, chặn `DiaDanh:viet_nam` ở `banned_bvtv_catalog`, bổ sung `nutrient_members`, kích hoạt `get_crop_varieties_by_traits` khi có `parse_numeric_constraints`, khóa đồ thị khi `primary_focus_keys` rỗng. Mọi lời gọi method mới trên `exp` dùng `hasattr(exp, "...")`. |
| `src/wikicrop_kg/web/static/app.js` | Thêm cờ `isAskingInFlight` khóa tạm `useAiToggle` trong khi `/api/ask` đang xử lý. |
| `tests/test_v74_query_coverage.py` *(mới)* | Bộ test TDD khóa toàn bộ `AC-V74-*` và `F-83..F-88`. |

## 3. Ràng buộc Tương thích ngược & An toàn
- Không sửa bất kỳ chữ ký public method cũ nào của `Neo4jExplorer`, `WikiCropGraphRAG`, `format_web_answer` (chỉ thêm tham số keyword-only mặc định `None`), `_evaluate_fact_constraints` (giữ nguyên giá trị trả về `"match" | "mismatch" | "other_dim" | "uncomparable"`).
- `Neo4jExplorer(None)` vẫn trả rỗng như trước khi `eng` không có `local_index` (giữ nguyên behavior cho các test mock cũ).
- Cổng OOD (Cổng 1/Cổng 2) và kiểm tra mã giống/cây ngoài kho (`_has_unmatched_cultivar_code`, `_has_grounding_evidence`) luôn chạy trước hoặc chặn `classify_unanchored_agronomic_query`.

## 4. Chiến lược Kiểm thử
1. **Red**: Tạo `tests/test_v74_query_coverage.py` và chạy `pytest` xác nhận FAIL đúng hành vi chưa có.
2. **Green & Refactor**: Triển khai theo thứ tự `graphrag_index.py` -> `concept_qa.py` -> `neo4j_explorer.py` -> `synthesizer.py` -> `answer_formatter.py` -> `app.py` -> `app.js`.
3. **Regression & Lint**:
   - `pytest tests/test_v74_query_coverage.py tests/test_v73_audit_regressions.py tests/test_v7_live_audit_regressions.py tests/test_v7_regressions.py -q`
   - `pytest tests/test_web_app.py tests/test_global_analytics_and_root_fixes.py tests/test_graphrag_index_and_query.py -q`
   - `ruff check` trên các tệp sửa/mới.
4. **Live Local Index Smoke Test**: Chạy 20+ câu hỏi đại diện cả 6 họ trên `LocalGraphRAGIndex(data/graphrag_index_v60)` với E5 embedder thật.
