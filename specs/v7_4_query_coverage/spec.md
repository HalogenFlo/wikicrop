# Spec: Bao phủ Toàn diện 6 Họ Truy vấn & Vệ sinh Thực thể (`WikiCrop-KG v7.4`)

- **Phiên bản mục tiêu**: `v7.4` (Query Coverage & Entity Hygiene Delta trên nền `v7.3`).
- **Phạm vi dữ liệu đóng băng**: KHÔNG sửa `src/wikicrop_kg/extract/schemas.py`, `src/wikicrop_kg/extract/prompts.py`, `data/checkpoints*.sqlite`, `data/graphrag_index_v5*`, `data/graphrag_index_v60/*.jsonl`, `tests/eval_v7/sealed_test.jsonl`, `tests/eval_v7/sealed_eval_report.json`.
- **Không mục tiêu (Non-goals)**:
  - Không thay đổi schema Neo4j / GraphRAG Index hiện có, không re-extract dữ liệu.
  - Không ghi lên Live Neo4j AuraDB từ xa.
  - Không nới lỏng cổng OOD (`realtime_weather`, `household_cooking`, `human_medicine`, `sports_entertainment`, `mushroom_cultivation`, `software_tech`, `finance_business`, `aquaculture_livestock`, `market_price`) hay cổng từ chối cây/mã giống ngoài kho.
  - Không sửa đổi các thay đổi không liên quan trong `paper/` hay `start_wikicrop.bat`.

---

## 1. Bối cảnh & Vấn đề (WHAT & WHY)

Qua kiểm toán thực nghiệm trên `data/graphrag_index_v60` và pipeline Web Q&A `v7.3`, hệ thống đã xử lý tốt các câu hỏi neo thực thể cụ thể nhưng còn **6 họ truy vấn chưa bao phủ trọn vẹn** và lỗi nhiễm thực thể 1-token rời (điển hình: `"xen canh là gì"` bị kéo `Cam Canh`, `Cải bẹ xanh` và vẽ 46 nút lạc đề):

1. **Nhiễm thực thể khớp bán phần 1-token & đồng âm từ ghép kỹ thuật** (`canh` trong `xen canh` -> `Cam Canh`; `tổng hợp` trong `quản lý dịch hại tổng hợp IPM` -> `phân tổng hợp`, `Nhóm Cúc tổng hợp`; `thường` trong `thường luân canh` -> `Dừa thường`, `Mít thường`; `gieo` -> `lúc gieo`, `Giống gieo vào mùa thu`).
2. **Định nghĩa / khái niệm nông học & chỉ tiêu đo** (`xen canh là gì`, `luân canh là gì`, `gốc ghép là gì`, `độ Brix là gì`, `độ pH đất là gì`, `độ bền gel là gì`, `IPM là gì`, `bón lót và bón thúc khác nhau thế nào`).
3. **Truy vấn quan hệ toàn kho không neo tên cây cụ thể** (`XEN_CANH_VOI`, `LUAN_CANH_VOI`, `LAM_GOC_GHEP_CHO`, `HO_TRO_CHAN_GIO`, `TRUYEN_BOI`, `CO_KY_CHU_PHU`, `KE_NHIEM`, `DOI_CHUNG_VOI`).
4. **Lọc theo ngưỡng số học / khoảng giá trị** có quy đổi đơn vị cả khi neo cây (`năng suất trên 8 tấn/ha`, `TGST dưới 95 ngày`) lẫn toàn kho không neo cây (`pH từ 5.5 đến 6.5`).
5. **Danh mục hoạt chất BVTV bị cấm toàn cục** (tránh bị `DiaDanh:viet_nam` chiếm quyền) và **truy vấn nghịch đảo theo Dưỡng chất / Mùa vụ**.
6. **Xác minh Có/Không (`Yes/No`)** trên quan hệ canh tác giữa 2 thực thể và mức độ kháng/chống chịu sâu bệnh của 1 giống cụ thể.

---

## 2. Spec Delta (ADDED / MODIFIED)

- **ADDED**: Nhánh xử lý truy vấn nông học không neo thực thể (`concept_definition`, `relation_centric`, `numeric_corpus_filter`, `banned_bvtv_catalog`, `season_inverse`) dùng chung cho cả Neo4j và `LocalGraphRAGIndex`.
- **ADDED**: Nhánh truy vấn nghịch đảo theo dưỡng chất (`CUNG_CAP_DUONG_CHAT` + `QuanSatTinhTrang` `ham_luong_dinh_duong`).
- **ADDED**: Lọc ngưỡng số học & khoảng giá trị trong `_build_variety_recommendation_answer` và toàn kho không neo cây.
- **ADDED**: Xác minh trực diện câu hỏi Có/Không trên quan hệ canh tác 2 thực thể và kháng sâu bệnh 1 giống cụ thể.
- **MODIFIED**: Mở rộng `_VI_COMPOUND_MASK_RE`, siết khớp bán phần 1-token trong `LocalGraphRAGIndex.search_local`, hydrate tên/nhãn cạnh cho `LocalGraphRAGIndex`, khóa đồ thị khi `primary_focus_keys` rỗng, và khóa tạm nút gạt `AI Cục bộ` trong khi request `/api/ask` đang chạy.

---

## 3. Yêu cầu Chức năng & Tiêu chí Nghiệm thu (`REQ-*` / `AC-*`)

### `REQ-V74-01`: Vệ sinh Thực thể, Đồ thị & Đồng bộ UI
- **`AC-V74-01a`**: *Given* câu hỏi chứa từ ghép kỹ thuật canh tác (`xen canh`, `luân canh`, `đa canh`, `thâm canh`, `canh tác`, `tổng hợp`, `thường xuyên`/`thường gặp`/`thông thường`, `gieo trồng`/`gieo sạ`), *When* truy xuất thực thể trên `LocalGraphRAGIndex` hoặc `app.py`, *Then* các thực thể khớp 1-token rời (`Cam Canh`, `phân tổng hợp`, `Nhóm Cúc tổng hợp`, `Dừa thường`, `Mít thường`, `Lúa mì thường`, `lúc gieo`, `Giống gieo vào mùa thu`) không xuất hiện trong `entities` hay đồ thị.
- **`AC-V74-01b`**: *Given* truy vấn không có `primary_focus_keys`, không thuộc `ga_ctx`, không thuộc inverse/unanchored handler có đồ thị riêng, *When* trả kết quả qua `/api/ask`, *Then* mọi thực thể không khớp bề mặt câu hỏi bị loại khỏi `entities`, cạnh không chạm thực thể còn lại bị loại, và nếu `entities` rỗng thì `relationships = []` và `graph_mode = "empty"`.
- **`AC-V74-01c`**: *Given* `LocalGraphRAGIndex` đọc dữ liệu `v60`, *When* khởi tạo index, *Then* `relationships` được hydrate `src_name`, `dst_name`, `src_labels`, `dst_labels` từ `entities` (không còn `None`) và `text_units` được bổ sung `page_title` khi nguồn trang sẵn có.
- **`AC-V74-01d`**: *Given* người dùng gửi `/api/ask` trên Web UI, *When* request đang chạy, *Then* công tắc `AI Cục bộ` bị khóa tạm để thông điệp gợi ý không lệch với `qaStatus`, và được khôi phục lại theo trạng thái `serverAiAvailable` sau khi hoàn tất.

### `REQ-V74-02`: Định nghĩa Khái niệm Nông học & Chỉ tiêu / Thang đo
- **`AC-V74-02a`**: *Given* câu hỏi định nghĩa khái niệm hệ thống canh tác (`xen canh là gì`, `luân canh là gì`, `gốc ghép là gì`, `chắn gió là gì`), *When* gọi `/api/ask`, *Then* trả `status == "answered"`, `refused == False`, câu giải thích bám bằng chứng KG, kèm các cặp cạnh quan hệ thực tế tương ứng và `0` thực thể nhiễu (`Cam Canh`, `Cải bẹ xanh`).
- **`AC-V74-02b`**: *Given* câu hỏi định nghĩa chỉ tiêu/thang đo (`độ Brix là gì`, `độ pH đất là gì`, `độ bền gel là gì`), *When* gọi `/api/ask`, *Then* trả `refused == False`, nêu đúng chuẩn/mức thang từ ontology `agronomic_scales.json` (nếu có) và ví dụ thực tế từ `QuanSatTinhTrang` trong kho.
- **`AC-V74-02c`**: *Given* câu hỏi khái niệm kỹ thuật hoặc phân biệt (`quản lý dịch hại tổng hợp IPM là gì`, `thời gian cách ly là gì`, `bón lót và bón thúc khác nhau thế nào`), *When* gọi `/api/ask`, *Then* trả `refused == False`, không lọt thực thể rác (`phân tổng hợp`, `Nhóm Cúc tổng hợp`), tách rõ đối tượng khi so sánh 2 khái niệm.

### `REQ-V74-03`: Truy vấn Quan hệ Toàn kho (Relation-Centric)
- **`AC-V74-03a`**: *Given* câu hỏi quan hệ không neo tên cây cụ thể (`những cây nào trồng xen canh với nhau?`, `những cây nào thường luân canh với nhau?`, `cây nào dùng làm gốc ghép?`, `cây nào trồng để hỗ trợ chắn gió?`, `những côn trùng nào là môi giới truyền bệnh trên cây trồng?`, `giống nào kế nhiệm hoặc thay thế giống cũ?`), *When* gọi `/api/ask`, *Then* trả `status == "answered"`, `refused == False`, có đúng cạnh thuộc loại quan hệ đích trong `relationships` và `key_specs`.
- **`AC-V74-03b`**: *Given* câu hỏi có lọc đích (`sâu bệnh nào có ký chủ phụ là cỏ dại?`), *When* gọi `/api/ask`, *Then* trả các cạnh `CO_KY_CHU_PHU` khớp đích `cỏ` (`Cỏ lồng vực`, `Cỏ đuôi phượng`, `Cỏ môi`), không trả bảng thuốc trừ cỏ lạc đề.
- **`AC-V74-03c`**: *Given* câu hỏi quan hệ có neo tên riêng hoặc mã giống ngoài kho, *When* gọi `/api/ask`, *Then* nhánh relation-centric không chiếm quyền mà vẫn fail-closed an toàn.

### `REQ-V74-04`: Lọc Ngưỡng Số học & Khoảng Giá trị
- **`AC-V74-04a`**: *Given* câu hỏi gợi ý giống có neo cây và ngưỡng số học (`giống lúa nào có năng suất trên 8 tấn/ha?`, `giống lúa nào có thời gian sinh trưởng dưới 95 ngày?`), *When* gọi `/api/ask`, *Then* chỉ trả giống thực sự thỏa mãn ngưỡng (loại `6-8 tấn/ha` với `> 8`, loại `95-100 ngày` với `< 95`), có quy đổi đơn vị chuẩn (`kg/ha`, `tạ/ha`, `tấn/ha`).
- **`AC-V74-04b`**: *Given* câu hỏi lọc khoảng giá trị không neo cây (`cây trồng nào thích hợp đất có độ pH từ 5.5 đến 6.5?`), *When* gọi `/api/ask`, *Then* trả `refused == False` kèm các cây trồng có quan sát pH nằm trong hoặc giao `[5.5, 6.5]`.
- **`AC-V74-04c`**: *Given* ngưỡng cực đoan không có giống nào đạt (ví dụ `năng suất trên 50 tấn/ha`), *When* gọi `/api/ask`, *Then* trả lời trung thực rằng không có giống nào đạt ngưỡng và nêu giống cao nhất/ngắn nhất thực tế để tham khảo (không liệt kê sai giống dưới ngưỡng như thể đạt).

### `REQ-V74-05`: Danh mục BVTV Cấm Toàn cục & Inverse Dưỡng chất / Mùa vụ
- **`AC-V74-05a`**: *Given* câu hỏi danh mục hoạt chất thuốc BVTV bị cấm ở Việt Nam không nêu chất cụ thể, *When* gọi `/api/ask`, *Then* không kích hoạt location overview của `DiaDanh:viet_nam`, liệt kê đầy đủ từ `bvtv_regulatory_registry.json` kèm văn bản pháp lý và dữ kiện `banned_or_withdrawn_vn` trong KG.
- **`AC-V74-05b`**: *Given* câu hỏi nghịch đảo theo dưỡng chất (`những cây trồng nào giàu vitamin C?`), *When* gọi `/api/ask`, *Then* trả các cây có cạnh `CUNG_CAP_DUONG_CHAT` hoặc `QuanSatTinhTrang` `ham_luong_dinh_duong` tương ứng.
- **`AC-V74-05c`**: *Given* câu hỏi nghịch đảo theo mùa vụ (`những cây nào gieo trồng vào vụ Đông Xuân?`), *When* gọi `/api/ask`, *Then* không lọt thực thể nhiễu (`lúc gieo`, `Giống gieo vào mùa thu`) và mỗi dòng thông số/ý trả lời đều gắn tên cây/giống chủ thể tường minh.

### `REQ-V74-06`: Xác minh Có/Không (`Yes/No`)
- **`AC-V74-06a`**: *Given* câu hỏi Có/Không về quan hệ canh tác giữa 2 thực thể (`Chôm chôm có trồng xen canh với cây họ Đậu được không?`), *When* gọi `/api/ask`, *Then* mở đầu bằng khẳng định/phủ định trực tiếp dựa trên cạnh KG và không kéo đoạn văn của cây thứ 3 (như cây dừa) lên mở đầu.
- **`AC-V74-06b`**: *Given* câu hỏi Có/Không về kháng bệnh của 1 giống cụ thể (`Lúa ST25 có kháng bệnh đạo ôn không?`), *When* gọi `/api/ask`, *Then* trả lời trực diện cho riêng `Lúa ST25`, không in mẫu liệt kê đa giống và không để lọt chuỗi `"đạo ôn không"` trong tên bệnh.

---

## 4. Chốt chặn Phủ định (`F-83` .. `F-88`)
- **`F-83`**: Không để thực thể khớp 1-token rời hoặc không khớp bề mặt câu hỏi (`Cam Canh`, `Cải bẹ xanh`, `Dừa thường`, `Mít thường`, `phân tổng hợp`, `lúc gieo`) lọt vào `entities`/`relationships` của câu hỏi khái niệm/mở.
- **`F-84`**: Không để bộ cứu trợ khái niệm/unanchored ghi đè cổng OOD (`nấu ăn`, `y tế`, `thể thao`, `thời tiết`, `công nghệ`...) hoặc bỏ qua kiểm tra mã giống/cây ngoài kho (`KM94`, `cà phê vối`).
- **`F-85`**: Không dùng bảng thuốc trừ cỏ trên bắp để trả lời câu hỏi `CO_KY_CHU_PHU` về cỏ dại.
- **`F-86`**: Không coi `6-8 tấn/ha` là đạt `> 8 tấn/ha`, không coi `95-100 ngày` là đạt `< 95 ngày`, và không so nhầm `%` độ ẩm với `%` Brix hay `ngày` bảo quản với `ngày` TGST.
- **`F-87`**: Không để `DiaDanh:viet_nam` chiếm quyền câu hỏi danh mục hoạt chất BVTV bị cấm toàn cục.
- **`F-88`**: Không để tiểu từ nghi vấn (`không`, `hay không`, `chưa`, `được không`, `cấp mấy`...) dính vào tên sâu bệnh trong câu trả lời hoặc chip.
