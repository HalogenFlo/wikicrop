# Spec: WikiCrop-KG v5.6 Remediation & Quality Gate (`wikicrop-v5.6-graphrag`)

- **Phiên bản mục tiêu**: `schema_version = "wikicrop-v5.6-graphrag"`, `run_id = "wikicrop-run-v5.6"`, index directory mặc định `data/graphrag_index_v56`
- **Cơ sở đầu vào**: Kết quả kiểm toán 100% `WikiCrop-KG v5.5` (`29,061` nút, `85,090` cạnh, `207` nhóm phát hiện gồm `39 P0`, `108 P1`, `51 P2`, `9 P3`) và các quyết định thiết kế đã được người dùng phê duyệt.
- **Nguyên tắc đóng băng**: Giữ nguyên không sửa `data/graphrag_index_v52..v55`, `specs/v5_4_remediation`, `specs/v5_5_remediation`, `schemas.py`, `prompts.py`, `data/checkpoints.sqlite`, và bảo toàn 100% `181` kiểm thử hiện có (`tests/test_kg_v54_remediation.py`, `tests/test_kg_v55_remediation.py`, v.v.). Mọi hành vi mới chỉ kích hoạt ở nhánh `v5.6` (`is_v56`) hoặc bổ sung hàm/bộ cờ không phá vỡ hợp đồng `v5.4`/`v5.5`.

---

## 1. Yêu cầu Chức năng & Đặc tả Nghiệm thu (`REQ-KG56-01` .. `REQ-KG56-10`)

### `REQ-KG56-01`: Cảnh báo Pháp lý Thuốc BVTV Cấm/Rút khỏi Danh mục Việt Nam (Vẫn Hiển thị, Không Ẩn)
- **WHAT/WHY**: `88` fact (`83` `HuongDanDacTri`, `5` `BuocCanhTac`) đề cập hoạt chất/sản phẩm BVTV đã cấm hoặc rút khỏi danh mục được phép sử dụng tại Việt Nam (`Paraquat`, `Gramoxone`, `2,4-D`, `Glyphosate`, `Monocrotophos`, `Carbofuran`, `Furadan`, `Carbendazim`, `Vicarben`, `Benomyl`, `Fipronil`, `Regent`, `Diazinon`, `Methidathion`, `Trichlorfon`, `Carbaryl`, `Fenitrothion`, `Methyl parathion`, `Methamidophos`, `Endosulfan`, `Chlorpyrifos`, `Cartap`... theo quy định VN). Theo quyết định người dùng: **vẫn cho phép truy xuất và xem thông tin lịch sử/tham khảo, nhưng bắt buộc gắn nhãn và cảnh báo rõ là thuốc đã bị cấm tại Việt Nam**.
- **Acceptance Criteria (`AC-KG56-01`)**:
  1. `pesticide_safety_gate.py` bổ sung danh mục/bộ dò `BANNED_OR_WITHDRAWN_VN_BVTV` và hàm `detect_banned_bvtv_materials(...)`; gắn `regulatory_status = "banned_or_withdrawn_vn"` và `banned_materials = [...]` cho mọi `HuongDanDacTri` & `BuocCanhTac` khớp hoạt chất/tên thương phẩm cấm (bất kể viết thường/dính liền như `phunGramoxone`, `Regent`, `Furadan`, `Glyphosate`).
  2. Các fact `banned_or_withdrawn_vn` **KHÔNG** bị gắn `source_quarantined = True` và **KHÔNG** bị lọc bỏ khỏi truy xuất ở `graphrag_query.py`, `neo4j_explorer.py`, `answer_formatter.py`, hay `/api/ask`.
  3. `HuongDanDacTri` có `target_pests` không rỗng (`87` fact) không còn bị gắn nhầm `generic_untargeted = True`. Các cụm phi vật tư (`che mát quả`, `tránh trời mưa`, `phân khác ngoài đạm`, `cà chua thối`, `bột`...) bị loại khỏi `materials`/`avoid_materials` qua `is_non_material_phrase` và `avoid_materials` trên `step:blk:18:003:step:2` được đảo/sửa đúng.
  4. `synthesizer.py` (cả `OfflineEvidenceSynthesizer` và prompt/format cho `WebSynthesizer`), `answer_formatter.py`, `neo4j_explorer.py`, và `/api/ask` hiển thị cảnh báo pháp lý rõ ràng (không đưa thêm số mới ngoài ngữ cảnh để bảo toàn `ungrounded_sentence_rate <= 0.35`).

### `REQ-KG56-02`: Sửa Cực tính Phủ định, Đối kháng Sinh học & Gán Sai Chủ thể (`P0`)
- **WHAT/WHY**: Sửa dứt điểm các cạnh và fact đảo cực hoặc gán nhầm chủ thể xuyên loài/giống đã xác thực trong kiểm toán `v5.5`.
- **Acceptance Criteria (`AC-KG56-02`)**:
  1. Xóa/sửa các cạnh đảo cực phủ định đã xác thực: `Cây lanh -> Linaceae` (`u:863:0001`), `Cải dầu Hè -[BI_HAI_BOI]-> nấm` (`u:861:0011`, câu tiết chất ức chế), `Lúa -[KHANG|CHONG_CHIU]-> ...` khi quote ghi nhiễm cấp 5–9 (`u:62:0025, 0029, 0032`), `Đậu tương -[THICH_HOP_VOI]-> vụ đông / Đất ướt` (`u:108:0010`), `20` cạnh `THICH_HOP_VOI` gán điều kiện phát bệnh/lịch phun/đất xấu thành điều kiện thích hợp cây chủ, và `Chuối tiêu -[CHUA_HOAT_CHAT]-> Canxi` (`rel 1147`).
  2. Tái phân loại vị từ sai: chuyển `59` cạnh `THICH_HOP_VOI` mô tả khả năng chịu hạn/mặn/lạnh/pH bất lợi sang `CHIU_DUOC`; chuyển `58` cạnh `CUNG_CAP_DUONG_CHAT` gắn cây/quả cho dinh dưỡng người sang `CHUA_HOAT_CHAT`; chuyển `6/6` cạnh `NHIEM` sang `BI_HAI_BOI` (riêng `9744` trỏ đúng `Bệnh khảm vàng`); sửa/xóa `CO_NGUON_GOC_TU` dùng nhầm cho bệnh→tác nhân, `CO_TAI_NGUYEN_GEN` đảo hướng, và `TRUYEN_BOI` sai sinh học (`Đạo ôn lá -> Rầy nâu`, `Rệp sáp -> Kiến`).
  3. Tách đúng `subject_key` đa loài trên `obs:blk:714:000:o_ploidy_*` (*G. arboreum*, *G. herbaceum*, *G. barbadense* khỏi *G. hirsutum*), `obs:blk:81:004:obs_bar_*` / `obs_sin_*` (*S. barberi*, *S. sinense* khỏi *S. officinarum*), và sửa `blk:275:000` (`Nếp AG` / `Lúa nếp Phú Tân` thay cho `Lúa CK92`).
  4. Sửa các sai sót liên kết tác giả/xuất xứ ở `DUOC_CHON_TAO_BOI` (12 giống edamame Nhật gán nhầm nhóm tác giả RAPD/SSR, `rel 9910`, các cạnh khảo nghiệm/nhập nội) và tách đúng loài cây trồng bị lẫn (`Tràm`/`Trâm`, `Húng lũi`/`Bạc hà`, `Kê chân vịt`, `Chuối -> M. troglodytarum`, `Cỏ Đuôi Sói -> Phleum pratense`).

### `REQ-KG56-03`: Đóng kín Bao đóng Cách ly (`source_quarantined`) & Chặn Rò rỉ Cộng đồng (`P0`)
- **WHAT/WHY**: Ở `v5.5`, vẫn còn `86+2` cạnh và `111` fact gắn hoặc phụ thuộc trang cách ly `{245, 331, 382, 863, 864}` trong JSONL index phát hành, khiến `Mù tạt trắng` (`pid=864`) lọt vào `communities.jsonl` và Neo4j.
- **Acceptance Criteria (`AC-KG56-03`)**:
  1. Ở chế độ `is_v56`, tất cả nút/cạnh/fact đến từ hoặc chỉ được chứng minh bởi `quarantined_pages` (`{245, 331, 382, 863, 864}`) hoặc thực thể cách ly đơn độc bị loại hoàn toàn khỏi `entities.jsonl`, `relationships.jsonl`, `facts.jsonl`, `communities.jsonl` (trừ trường metadata thống kê nếu cần).
  2. Mọi cạnh phát sinh trước khi lọc phải được gắn đủ `source_quarantined=True` nếu chạm `quarantined_pages` (kể cả `pid=245, 331` có 0 fact).
  3. `community_builder.py` bỏ qua cạnh `taxonomy_backbone` khi tính tập `non_q_nodes`, đảm bảo 0 thực thể từ trang cách ly (như `Mù tạt trắng`, `Sinapis`) lọt vào `communities.jsonl`.

### `REQ-KG56-04`: Chống Lỗi OCR Độ Nhiệt / Brix / Độ Mặn / Hóa chất & Bảo toàn Số Gốc (`P0–P1`)
- **WHAT/WHY**: Theo quyết định người dùng, giữ cờ cách ly `ocr_temp_suspect = True` đối với giá trị độ nhiệt/Brix bị OCR nhân 10 (`° -> 0/o`) và tuyệt đối không tự chia 10 làm biến đổi số liệu gốc; đồng thời mở rộng phát hiện để bắt hết mọi chuỗi lọt ở `v5.5`, chuẩn hóa `P205 -> P2O5`, `K20 -> K2O`, sửa `3-4%` độ mặn -> `3-4‰` (hoặc cách ly/gắn cờ nếu đơn vị sai thang đo).
- **Acceptance Criteria (`AC-KG56-04`)**:
  1. `has_ocr_degree_artifact(...)` và regex `_OCR_0OC_RE` (trong cả `physics_unit_gate.py`, `community_builder.py`, `scripts/audit_kg_index.py`) bắt toàn bộ biến thể `\b\d+\s*(?:-\s*\d+\s*)?[0oO]\s*[Cc]\b` (bao gồm `260C`, `5-25oC`, `54oC`, `54OC`, `350C`, `330C`, `140C`, `40C`, `150C`, `220 C`, `400 C`, `80c`, `120c`) và các ngưỡng nhân 10 độ nhiệt/Brix đã xác nhận (`160-200`, `60-80`, `80`, `10-150`, `180-240 °Brix` trên `blk:4:007`, `blk:7:001`, `blk:18:003`, `blk:87:000`) để gắn `ocr_temp_suspect = True`.
  2. `communities.jsonl` đạt `0` chuỗi rò rỉ OCR (`community_0oc_leaks == 0` với regex mở rộng).
  3. Chuẩn hóa `P205 -> P2O5`, `K20 -> K2O` không chỉ trên `HoatChatDuongChat`/`SanPhamVatTu` mà cả trên `TinhTrang`, alias, `BuocCanhTac.summary`, và cụm cộng đồng; sửa nồng độ thuốc OCR rõ ràng (`Karate 25 EC -> 2.5 EC` ở cấp fact text/hiển thị mà không phá vỡ `fuzzy_concept_surface_key` của `test_kg_v54_remediation.py`).
  4. Sửa `obs:blk:209:000:obs:1` và `rel 6255` (`Lúa OM2517` độ mặn `3-4%` -> `3-4‰` / `unit_family = salinity_permille`) và `obs:blk:90:008:obs_dien_tich_la_1_cay` (`6100 cm -> cm2`).

### `REQ-KG56-05`: Chuẩn hóa Thang đo Thời gian, Liều lượng, Đơn vị Tương thích & Tiếng Việt Định tính (`P1`)
- **WHAT/WHY**: Chặn chuyển đổi sai tháng dương lịch (`tháng 11-12`, `tháng 6-7`) hoặc giờ đồng hồ (`12 giờ`) thành `days`, tách `trait_family` trộn đơn vị không tương thích (`31` nút `TinhTrang`), và Việt hóa/chuẩn hóa `142` `raw_value` định tính tiếng Anh/`snake_case`.
- **Acceptance Criteria (`AC-KG56-05`)**:
  1. Tháng dương lịch (có tiền tố `tháng`, `từ tháng`, `giữa tháng` hoặc ngữ cảnh mùa vụ) được phân loại `trait_family = "thoi_vu_thang"` / `canonical_unit = "calendar_month"` (không đổi sang `days`); thời lượng theo giờ đồng hồ gắn `"hours"` hoặc tách khỏi `"days"` khi không phải chu kỳ nhiều ngày; xử lý cận mở `"không quá 50-60%"`, `35` fact `unconverted`, và `22` fact định lượng bị sót từ `non_numeric`.
  2. `31` nút `TinhTrang` bị trộn đơn vị không tương thích được tách hoặc gán `trait_family` chuẩn xác (`trait:nang_suat` không trộn `tấn/ha` với `%`), tách liều gieo `kg/ha` vs năng suất `tấn/ha`.
  3. Toàn bộ `142` `raw_value` tiếng Anh/`snake_case` (`yellow_green`, `dark_tan`, `short_elliptical`, v.v.) và `raw_value` quá dài/mất trích dẫn (`12` quote cụt + `38` step lấy số ngoài quote + `step:blk:61:004:cs_12` `140%`) được Việt hóa/chỉnh lý.

### `REQ-KG56-06`: Làm sạch Bản thể 17 Nhãn Miền, Phân biệt Ranh giới Cây trồng/Dược/Sâu bệnh/Môi trường (`P0–P1`)
- **WHAT/WHY**: Loại bỏ ô nhiễm phi thực thể ở `PhanLoaiSinhHoc` (`54` taxon `Animalia`/`Fungi`/`Bacteria`), `CayTrong` (`27` cỏ dại/hoang dại/lâm nghiệp), `DieuKienMoiTruong` (`~148` phi môi trường), `GiaiDoanSinhTruong` (`88` thao tác + `4` vòng đời sâu hại), `TinhTrang` (`36` đặc điểm sâu bệnh + `125` kinh tế vĩ mô + `123` thao tác), `HoatChatDuongChat` (`Cholesterol`, `Chất tro`, `Kiềm`, BT/NPV), `SanPhamVatTu` (thiên địch, phi vật tư), `TacGiaDonVi`, `TaiNguyenGen`, `DiaDanh`, `CongDungSanPham`, `SauBenh`, `TrieuChung`, `BoPhanCay`.
- **Acceptance Criteria (`AC-KG56-06`)**:
  1. Taxon phi thực vật (`Animalia`, `Fungi`, `Bacteria`) không được xếp chung làm đích `CayTrong` hoặc `THUOC_PHAN_LOAI` như thực vật (nếu thuộc sâu/nấm/vi khuẩn hại thì nối đúng vai trò `SauBenh` hoặc đánh dấu `kingdom` chính xác nếu `PhanLoaiSinhHoc` giữ phân loại sinh học sâu bệnh).
  2. Tách/gộp các nhóm trùng lặp: `87` cụm `TinhTrang`, `13` cặp va chạm hash `TinhTrang`, `25` `PhanNhomGiong`, `10+` `TacGiaDonVi` (như FCRI Đậu đỗ, AVRDC, TSRI, Kasetsart), `56` `DiaDanh`, `~26` `TrieuChung`, phân mảnh `SanPhamVatTu` (`Urê`, `Boóc đô`, `Kali clorua`, `K2SO4`, `mùn dừa`, `Virtako`, `Norshield`).
  3. Giải quyết va chạm mã giai đoạn sinh trưởng liên loài (`R1–R9`, `V1–V3`) bằng định danh kèm loài/nhóm cây hoặc tách ngữ cảnh để không trộn Đậu tương vs Lúa vs Ngô.
  4. Đồng nhất thực thể `TinhTrang` có `5` nút mồ côi 0 fact (dọn sạch hoặc nối đủ).

### `REQ-KG56-07`: Hoàn thiện Phân rã Cộng đồng Louvain & Chặn Cạnh Bắt cầu Vô trích dẫn (`P1–P2`)
- **WHAT/WHY**: Chặn `26` cạnh `LIEN_QUAN_DEN` (`page_context_bridge`, `11075..11100`) có `quote=""` và `unit_id=*:0000`, tăng trọng số đồng họ thực vật (`THUOC_PHAN_LOAI`/`NhomCay`) trong `community_builder.py` để giảm trộn chéo họ (`comm:L0:002`, `comm:L0:003`, `comm:L0:000`), và siết `quote` cho `14` `CO_TRIEU_CHUNG` + `2` `CO_GIAI_DOAN` + `2` `CHUA_HOAT_CHAT` bị thiếu trích dẫn.
- **Acceptance Criteria (`AC-KG56-07`)**:
  1. `page_context_bridge` không phát sinh cạnh `LIEN_QUAN_DEN` có `quote=""` ở `is_v56`; đồng thời `flat_lcc_ratio_excl_plantae == 1.0`.
  2. Mọi cạnh trong `relationships.jsonl` và `facts.jsonl` ở `v5.6` đều có `quote` hợp lệ khớp nguyên văn `clean_text` (không còn cạnh `evidence_count == 0` tự lặp hay `quote == ""`).
  3. Cộng đồng L0/L1 không chứa chuỗi OCR và không chứa nút từ trang cách ly.

### `REQ-KG56-08`: Hiện thực hóa Quan hệ Đối chứng (`DOI_CHUNG_VOI`), `baseline_subject_name`, `PhienChay.status` & `char_start`/`char_end` (`P1–P3`)
- **WHAT/WHY**: Ở `v5.5`, `259/259` fact so sánh (`relative_delta`/`relative_ratio`) đều trống `baseline_subject_name`, Live Neo4j có `0` cạnh `DOI_CHUNG_VOI` (dùng nhầm `LIEN_QUAN_DEN {role: 'baseline_control'}`), `49` `LIEN_KET_TOI` bị rơi do exact title, `PhienChay.status` là `null`, và `facts.jsonl` thiếu `char_start`/`char_end`.
- **Acceptance Criteria (`AC-KG56-08`)**:
  1. Triển khai bộ trích xuất xác định `baseline_subject_name` từ `quote`/`raw_value` cho các quan sát `relative_delta`/`relative_ratio`, phát sinh cạnh `DOI_CHUNG_VOI` trong `relationships.jsonl` và Neo4j LPG (bên cạnh `GAY_HAI_TREN`, `TIEN_HOA_TU`, `LAI_TAO_TU`, `CHON_LOC_TU` khi có dữ liệu tương ứng).
  2. Sửa đối sánh `LIEN_KET_TOI` (case-insensitive / chuẩn hóa khoảng trắng / alias title) để khôi phục liên kết trang bị rơi.
  3. Xuất `char_start` và `char_end` trong `facts.jsonl` (`graphrag_index.py`), và gán `PhienChay.status = "completed"` sau khi `load-neo4j` hoàn tất toàn bộ bước nạp.
  4. Tinh chỉnh `mark_parallel_conflicts` để giảm xung đột giả (`69` ở Shard 07 do khác mùa/vùng/nhóm giống) nhưng không bỏ sót xung đột thật ở Shard 08–09; sửa mục hiển thị `Main Page` (`u:1:0004`) nếu thuộc tập nguồn.

### `REQ-KG56-09`: Mở rộng Cổng Kiểm toán `scripts/audit_kg_index.py` & `triage_waivers_v56.json` (`P1`)
- **WHAT/WHY**: Đóng các kẽ hở kiểm toán đã phát hiện ở `v5.5` để đảm bảo không thể phát hành bản nào lọt lỗi tương tự.
- **Acceptance Criteria (`AC-KG56-09`)**:
  1. `v56_deep_checks` kiểm tra thêm: regex OCR nhiệt độ mở rộng (`\b\d+\s*(?:-\s*\d+\s*)?[0oO]\s*[Cc]\b`) trên cả `facts.jsonl`, `relationships.jsonl`, và `communities.jsonl`; rò rỉ node/cộng đồng từ trang `quarantined_pages` (kể cả trang có `0` fact như `pid=245, 331`); tỉ lệ gắn nhãn `banned_or_withdrawn_vn` đầy đủ cho mọi fact nhắc thuốc BVTV cấm; tỉ lệ `relationships` thiếu `quote`; và thống kê `baseline_subject_name` / `DOI_CHUNG_VOI`.
  2. `audit_kg_v56.json` đạt `0` lỗi schema, `0` cross-label collision, `0` unwaived tier3 blocking, `flat_lcc_ratio_excl_plantae == 1.0`, `community_0oc_leaks == 0`, và mọi `v56_deep_checks` lỗi bằng `0`.

### `REQ-KG56-10`: Triển khai Live Neo4j AuraDB & Smoke Test Web App (`Deployment Gate`)
- **WHAT/WHY**: Sau khi vượt qua toàn bộ kiểm thử TDD và kiểm toán `v5.6`, dựng `data/graphrag_index_v56`, nạp lại hoàn chỉnh lên Live Neo4j AuraDB với `--reset`, kiểm tra đối khớp 1-1 và smoke test Web App.
- **Acceptance Criteria (`AC-KG56-10`)**:
  1. `wikicrop-kg index --index-dir data/graphrag_index_v56 --run-id wikicrop-run-v5.6 --schema-version wikicrop-v5.6-graphrag` thành công.
  2. `wikicrop-kg load-neo4j --reset --index-dir data/graphrag_index_v56 --run-id wikicrop-run-v5.6 --schema-version wikicrop-v5.6-graphrag` vượt 5 cổng Cypher kiểm định (`all_passed == true`), `PhienChay.status == "completed"`, và đối khớp 1-1 số node/cạnh/cờ giữa `data/graphrag_index_v56` và AuraDB.
  3. FastAPI `/api/health` trả `200 OK` với `wikicrop-run-v5.6` và `/api/ask` trả lời truy vấn có thuốc BVTV cấm kèm cảnh báo pháp lý rõ ràng.

---

## 2. Bộ Test Phủ định (`F-36` .. `F-45`) & Đánh giá (`EVAL-KG56-01` .. `EVAL-KG56-02`)

| Mã | Điều kiện Phủ định / Kiểm chứng (Falsification Condition) | Yêu cầu liên kết |
|---|---|---|
| `F-36` | Truy vấn câu hỏi chứa thuốc cấm VN (`Paraquat`, `2,4-D`, `Carbendazim`, `Fipronil`, `Glyphosate`...): nếu fact biến mất (bị quarantine) HOẶC đáp án thiếu chữ cảnh báo cấm sử dụng tại Việt Nam -> **FAIL**. | `REQ-KG56-01` |
| `F-37` | Còn tồn tại `rel` đảo cực phủ định (`Cây lanh -> Linaceae`, `Cải dầu Hè -> BI_HAI_BOI`, nhiễm cấp 5–9 gắn `KHANG`/`CHONG_CHIU`, `Đậu tương -> vụ đông`, `Chuối tiêu -> Canxi`) hoặc gán nhầm chủ thể (`Lúa CK92` cho `Nếp AG`, *S. barberi*/*G. arboreum* gán sai chủ) -> **FAIL**. | `REQ-KG56-02` |
| `F-38` | Bất kỳ node/cạnh/fact/cộng đồng nào xuất phát độc quyền từ `{245, 331, 382, 863, 864}` (gồm `Mù tạt trắng`) xuất hiện trong `v5.6` index JSONL hoặc `communities.jsonl` -> **FAIL**. | `REQ-KG56-03` |
| `F-39` | Chuỗi `260C`, `5-25oC`, `54oC`, `350C`, `P205`, `K20` lọt vào `communities.jsonl`, HOẶC `160-200 °C`/`180-240 °Brix` bị tự ý chia 10 mất số gốc hoặc mất cờ `ocr_temp_suspect=True` -> **FAIL**. | `REQ-KG56-04` |
| `F-40` | Tháng dương lịch (`tháng 11-12`) bị quy đổi thành `334.7-365.25 days`, hoặc `3-4%` độ mặn trên `Lúa OM2517` không xử lý về `‰`, hoặc `yellow_green` còn nguyên trong `raw_value` định tính `v5.6` -> **FAIL**. | `REQ-KG56-05` |
| `F-41` | Taxon `Animalia`/`Fungi`/`Bacteria` nằm trong `CayTrong`/`THUOC_PHAN_LOAI` như thực vật, hoặc `Cholesterol`/`Kiến vàng` nằm trong `HoatChatDuongChat`/`SanPhamVatTu` -> **FAIL**. | `REQ-KG56-06` |
| `F-42` | Xuất hiện cạnh `page_context_bridge` có `quote=""` hoặc cạnh trong `relationships.jsonl` thiếu trích dẫn -> **FAIL**. | `REQ-KG56-07` |
| `F-43` | Quan sát `relative_*` còn trống 100% `baseline_subject_name`, `DOI_CHUNG_VOI` có `0` cạnh, `facts.jsonl` thiếu `char_start`/`char_end`, hoặc `PhienChay.status != "completed"` -> **FAIL**. | `REQ-KG56-08` |
| `F-44` | Chạy `pytest tests/test_kg_v54_remediation.py tests/test_kg_v55_remediation.py` thất bại bất kỳ ca nào do thay đổi `v5.6` (vd phá `fuzzy_concept_surface_key("SanPhamVatTu", "Karate 25EC")`) -> **FAIL**. | Đóng băng `v5.4`/`v5.5` |
| `F-45` | `ungrounded_sentence_rate` tăng vượt ngưỡng do chuỗi cảnh báo BVTV cấm chèn số không có trong ngữ cảnh -> **FAIL**. | `EVAL-KG56-01` |

- **`EVAL-KG56-01` (Ungrounded & Schema Compliance)**: Toàn bộ câu cảnh báo BVTV chỉ dùng từ ngữ pháp lý không chèn con số ngoài ngữ cảnh; `audit_kg_v56.json` đạt `0` lỗi ở mọi deep checks.
- **`EVAL-KG56-02` (Live Parity & End-to-End Check)**: Live Neo4j AuraDB khớp 1-1 với `data/graphrag_index_v56`, `PhienChay.status == "completed"`, `/api/health` 200 OK và `/api/ask` hiển thị cảnh báo thuốc cấm.
