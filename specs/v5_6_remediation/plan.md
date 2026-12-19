# Technical Plan: WikiCrop-KG v5.6 Remediation (`wikicrop-v5.6-graphrag`)

## 1. Kiến trúc & Nguyên tắc Cô lập Phiên bản (`ADR-KG56-01`)
- **Bối cảnh**: Bộ test `tests/test_kg_v54_remediation.py` và `tests/test_kg_v55_remediation.py` khóa chặt hành vi mặc định `v5.4` (giữ `source_quarantined` trên node/edge/fact, gộp `Karate 25EC` == `Karate 2.5EC` ở `fuzzy_concept_surface_key`) và nhãn `v5.5` (`wikicrop-v5.5-graphrag`).
- **Quyết định**:
  1. Thêm cờ `is_v56` trong `assemble_graph_bundle` (`schema_version == "wikicrop-v5.6-graphrag"` hoặc `"v5.6"`/`"v56"` trong `run_id`), cùng `is_v55_or_v56 = is_v55 or is_v56`. Khi gọi mặc định không chỉ định `v5.6`, hành vi `v5.4`/`v5.5` được bảo toàn 100%.
  2. `cli.py` cập nhật ưu tiên mặc định sang `v5.6` (`wikicrop-run-v5.6`, `wikicrop-v5.6-graphrag`, `data/graphrag_index_v56`) khi chạy trực tiếp nhưng vẫn hỗ trợ `--run-id`, `--schema-version`, `--index-dir` rõ ràng cho các bản cũ.
  3. Không sửa `fuzzy_concept_surface_key("SanPhamVatTu", "Karate 25EC")` để tránh vỡ `test_v54_near_duplicate_canonicalization_and_preserves_age_ranges`; thay vào đó sửa lỗi OCR nồng độ thuốc ở lớp hiển thị/curation trên fact và thực thể chuẩn `v5.6`.

## 2. Thiết kế Chi tiết Theo Lớp Code

### Lớp 1: Curation Rules & Waiver (`curation_rules.py`, `data/curation/*_v56.json`)
- Tạo `data/curation/kg_curation_v56.json` kế thừa toàn bộ luật `v5.5` và bổ sung dữ liệu sửa lỗi xác thực từ kiểm toán `v5.5`:
  - `quarantined_pages`: `{245, 331, 382, 863, 864}` + cờ đóng cứng mọi phụ thuộc cô lập.
  - `drop_relationships` / `reclassify_relationships`: danh sách cạnh phủ định (`rel 10340`, `10311`, `10312`, `3350`, `3351`, `3409`, `3437`, `5270`, `5271`, `1147`, `20` cạnh `THICH_HOP_VOI`, `3506`, `659`, `4339`, `9910`, `8871`, `8872`, `9632`, `4798`, `645`, `12` edamame RAPD/SSR, `59` stress `THICH_HOP_VOI -> CHIU_DUOC`, `58` `CUNG_CAP_DUONG_CHAT -> CHUA_HOAT_CHAT`, `6` `NHIEM -> BI_HAI_BOI`, `13` `CO_TAI_NGUYEN_GEN` đảo hướng, v.v.) cùng luật ngữ nghĩa tổng quát (`repair_adverse_thich_hop_voi_edges`, negated-predicate detector).
  - `entity_merges` / `entity_reclassifications` / `drop_entities`: tách `54` taxon phi thực vật khỏi `PhanLoaiSinhHoc` thực vật, dọn `CayTrong` phi cây trồng, gộp các cụm trùng lặp `TinhTrang`, `PhanNhomGiong`, `TacGiaDonVi`, `DiaDanh`, `TrieuChung`, `SanPhamVatTu`, `HoatChatDuongChat`, `CongDungSanPham`, tách `R1–R9`/`V1–V3` theo loài, dọn `Cholesterol`/`Chất tro`/`Kiềm`/thiên địch/thao tác canh tác khỏi sai nhãn.
  - `fact_patches` / `qualitative_vi_map`: sửa chủ thể `blk:81:004`, `blk:714:000`, `blk:275:000`; sửa `step:blk:18:003:step:2`, `step:blk:61:004:cs_12`, `obs:blk:209:000:obs:1`, `obs:blk:90:008:obs_dien_tich_la_1_cay`; Việt hóa `142` `raw_value` định tính (`yellow_green -> vàng lục`, v.v.); sửa OCR nồng độ thuốc trên text/summary (`Karate 25 EC`, `Dipel 32 WP`, `Dual Gold 906 EC`, `01-0,15%`).
- Cập nhật `curation_rules.py` thêm `_DEFAULT_CURATION_V56_PATH` và `load_curation_v56`.
- Tạo `data/curation/triage_waivers_v56.json` sạch sẽ chỉ giữ các waiver thực sự bất khả kháng (nếu còn), không waive lỗi P0/P1 đã sửa.

### Lớp 2: Cổng An toàn BVTV & Vật lý/Đơn vị (`pesticide_safety_gate.py`, `physics_unit_gate.py`, `edc_canonicalizer.py`, `trait_families.py`)
- **`pesticide_safety_gate.py`**:
  - Bổ sung `BANNED_OR_WITHDRAWN_VN_BVTV` (mapping chuẩn hóa key -> tên hiển thị chuẩn VN theo Thông tư/Danh mục cấm tại VN: `paraquat`, `gramoxone`, `2,4-d`, `2,4d`, `glyphosate`, `monocrotophos`, `carbofuran`, `furadan`, `carbendazim`, `vicarben`, `benomyl`, `fipronil`, `regent`, `diazinon`, `methidathion`, `supracide`, `trichlorfon`, `carbaryl`, `sevin`, `fenitrothion`, `sumithion`, `methyl parathion`, `methamidophos`, `monitor`, `endosulfan`, `chlorpyrifos`, `cartap`, `padan`, `acetochlor`, `aldicarb`, `chlordane`, `ddt`, `heptachlor`, `lindane`, `phorate`, `profenofos` nếu thuộc danh mục rút, v.v. — xác thực đối chiếu chính xác với `88` fact trong `v5.5`).
  - Thêm `detect_banned_bvtv_materials(materials, summary="", quote="") -> list[str]` dùng cả regex biên từ lẫn dò substring viết dính (`phunGramoxone`) trên normalized text.
  - Bổ sung các cụm phi vật tư mới (`che mát quả`, `tránh trời mưa`, `phân khác ngoài đạm`, `cà chua thối`, `bao phân`, `tầng sét`...) vào `_NON_MAT_BARE_GENERIC` / `is_non_material_phrase`.
  - Bỏ gắn nhầm `generic_untargeted = True` khi fact đã có `target_pests` cụ thể.
- **`physics_unit_gate.py` + `edc_canonicalizer.py` + `trait_families.py`**:
  - Mở rộng `has_ocr_degree_artifact(raw_value, quote, summary)` dùng regex `\b\d+\s*(?:-\s*\d+\s*)?[0oO]\s*[Cc]\b` + kiểm tra các dải độ nhiệt/Brix bị OCR nhân 10 (`160-200`, `60-80`, `80`, `10-150`, `180-240 °Brix` trên `temp`/`brix`), gắn `ocr_temp_suspect = True` và giữ nguyên giá trị số gốc.
  - Ngăn đổi tháng dương lịch (`tháng ...`, `giữa tháng ...`) thành `days` (`canonical_unit = "calendar_month"`, `trait_family = "thoi_vu_thang"`); tách `giờ đồng hồ` thành `"hours"` (khi không phải chu kỳ nhiều ngày); xử lý `"không quá 50-60%"`, `22` định lượng bị sót, và `35` `unconverted`.
  - Mở rộng chuẩn hóa `P205 -> P2O5`, `K20 -> K2O` trong `edc_canonicalizer.py` cho `TinhTrang`, alias và văn bản `BuocCanhTac.summary`.
  - Tách `trait_family` theo đơn vị tương thích ở `trait_families.py` để chấm dứt `31` nút `TinhTrang` trộn đơn vị.

### Lớp 3: Sửa Đồ thị, Cộng đồng, Baseline, Indexing & Audit (`v53_remediation.py`, `neo4j_loader.py`, `community_builder.py`, `graphrag_index.py`, `cli.py`, `scripts/audit_kg_index.py`)
- **`v53_remediation.py` & `neo4j_loader.py`**:
  - Khi `is_v56`: áp dụng `curation_v56`, chạy kiểm định phủ định & đổi vị từ mở rộng, xóa `page_context_bridge` (`quote=""`), đóng kín `quarantined_pages` (gắn cờ cho mọi cạnh liên quan kể cả trang 0 fact `245, 331` rồi lọc bỏ hoàn toàn khỏi tập xuất `is_v56`), sửa trích xuất `quote` cho các cạnh thiếu `quote`.
  - Sửa đối sánh `LIEN_KET_TOI` giữa các trang (chuẩn hóa khoảng trắng/chữ hoa thường & fallback alias).
  - Thêm hàm trích xuất xác định `baseline_subject_name` từ `quote`/`raw_value` cho các `QuanSatTinhTrang` có `comparison_type` là `relative_delta`/`relative_ratio`, và phát sinh cạnh `DOI_CHUNG_VOI` (thay vì `LIEN_QUAN_DEN {role: 'baseline_control'}`).
  - Gán `PhienChay.status = "completed"` khi nạp Neo4j thành công.
  - Tinh chỉnh `mark_parallel_conflicts` xét thêm ngữ cảnh giống/vùng/mùa và so sánh thực tế trên Shard 08–09.
- **`community_builder.py`**:
  - Bỏ qua `taxonomy_backbone` khi tính `non_q_nodes` để không kéo nút cách ly (`Mù tạt trắng`) vào cộng đồng.
  - Tăng trọng số cạnh cùng họ thực vật / `THUOC_PHAN_LOAI` nhẹ hợp lý trong Louvain (hoặc giảm cầu yếu không cùng họ) để tăng độ thuần nhất họ thực vật ở L0.
  - Cập nhật `_OCR_0OC_RE` sang `\b\d+\s*(?:-\s*\d+\s*)?[0oO]\s*[Cc]\b` (khớp với `audit_kg_index.py`) và lọc bỏ/sửa các chuỗi OCR trong `tom_tat`/`top_entities` của `communities.jsonl`.
- **`graphrag_index.py`**:
  - Xuất `char_start`, `char_end`, `regulatory_status`, `banned_materials`, `baseline_subject_name` trong `facts.jsonl`.
  - Bảo đảm chỉ truyền `regulatory_status`/`banned_materials` vào index mà không gắn `source_quarantined=True` cho `banned_or_withdrawn_vn`.
- **`scripts/audit_kg_index.py`**:
  - Cập nhật `v56_deep_checks` kiểm tra toàn bộ các điều kiện `REQ-KG56-01..09` (`0` quarantine leaks, `0` expanded community OCR leaks, `0` unlabelled banned BVTV, `0` empty quotes, `0` `relative_*` unexamined baseline, `DOI_CHUNG_VOI > 0`).

### Lớp 4: Hiển thị Cảnh báo Pháp lý Trên Truy vấn, Tổng hợp & Web App (`graphrag_query.py`, `synthesizer.py`, `neo4j_explorer.py`, `answer_formatter.py`, `app.py`)
- **`graphrag_query.py`**: Đảm bảo `_filter_quarantined_facts` chỉ lọc `source_quarantined`, KHÔNG lọc `banned_or_withdrawn_vn`; nạp `regulatory_status` và `banned_materials` trong các truy vấn đọc Neo4j và local index.
- **`synthesizer.py`**: Khi `fact.get("regulatory_status") == "banned_or_withdrawn_vn"`, gắn hậu tố/tiền tố cảnh báo cố định không chứa số mới: `"[CẢNH BÁO BVTV CẤM TẠI VN: hoạt chất/thuốc <names> đã bị cấm hoặc rút khỏi danh mục được phép sử dụng tại Việt Nam]"`. Cập nhật tương tự trong prompt của `WebSynthesizer` và format của `OfflineEvidenceSynthesizer`.
- **`neo4j_explorer.py`, `answer_formatter.py`, `app.py`**: Gắn `regulatory_status`, `banned_materials`, và `warning_badge` / nhãn cảnh báo vào `formatted_facts`, `key_specs`, `pest_rows`, `step_rows`, và `/api/ask` response.

## 3. Kế hoạch Kiểm chứng 3 Tầng
1. **Tầng Unit & TDD (`pytest`)**: `pytest tests/test_kg_v56_remediation.py -q` (Red -> Green) và toàn bộ `pytest -q` (`181` test cũ + tất cả test `v5.6`), kèm `ruff check src tests scripts`.
2. **Tầng Index Build & Deep Audit**: Build `data/graphrag_index_v56` với `wikicrop-kg index` và chạy `scripts/audit_kg_index.py` xác thực `0` lỗi ở mọi cổng `v56_deep_checks`.
3. **Tầng Live Neo4j AuraDB & Web Smoke Test**: Chạy `wikicrop-kg load-neo4j --reset` (`BypassSandbox: true`), kiểm tra đối khớp 1-1 Live Neo4j, `PhienChay.status == "completed"`, `/api/health` 200 OK và `/api/ask` trả cảnh báo thuốc BVTV cấm.
