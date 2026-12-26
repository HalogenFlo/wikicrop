# Đặc tả WikiCrop-KG v7.5: Zero-Whitelist Hybrid GraphRAG & 3-Tier Epistemic Grounding

- **Slug**: `v7_5_zero_whitelist_hybrid_graphrag`
- **Phiên bản thiết kế**: `rev-3` (hội tụ 3 vòng phản biện với *Fresh-Eyes Adversarial Critic* — `0 critical | 0 major | 0 minor`)
- **Chế độ**: `Hybrid R&D` (`Large`)
- **Phiên nghiên cứu CDP / NotebookLM**: `scratch/research_v75_zero_whitelist` / `a5a8ff47-4de2-4cad-a3ac-e231b5cdebfd` (`coverage_score = 0.91`, `sufficient = True`)
- **Trạng thái**: `In Implementation (Fast-Track SDD Phases 4–5)`

## 1. Mục tiêu (`WHY`)
Khắc phục triệt để 4 lỗ hổng gốc rễ được phát hiện từ thực chứng trên `data/graphrag_index_v60`:
1. Còn danh sách từ khóa/regex phân loại ý định, khái niệm và chỉ tiêu đơn vị (Bucket A) nằm cứng trong `concept_qa.py`, `graphrag_index.py`, `app.py`, `synthesizer.py`, `answer_formatter.py`, `cross_encoder.py`.
2. `_lev_eq_1` đo Levenshtein NFC trên `vi_input_norm.py` làm biến dạng thực thể tiếng Việt có dấu hợp lệ (`"đất phèn"` → `"đất phấn"`, `"đất mặn"` → `"Đất mùn"`, `"cây thanh trà"` → `"cây thanh tre"`).
3. Chưa mở luồng Dual-Path Hybrid GraphRAG (Tầng 1 `text_units` + KG Tầng 2–5) kèm phân cực cạnh môi trường cho truy vấn khái niệm/hiện tượng không neo tên cây (`"đất phèn là gì"`, `"hiện tượng rụng trái non là gì"`, `"cây nào chịu được đất phèn"`).
4. Phản hồi lan man trên khái niệm chỉ nhắc thoáng (`"biochar là gì"` rút nhầm câu `"quét vôi"`) và mảnh bảng OCR (`"STT: 1 | Giống: Đất phèn"`) lọt vào câu trả lời.

## 2. Yêu cầu & Tiêu chí Chấp nhận (`REQ-*` / `AC-*`)
- **[REQ-01] `0-Whitelist` toàn diện trên đường dẫn hỏi đáp runtime**:
  - **[AC-01.1]**: `0` danh sách từ khóa/regex phân loại chủ đề, ý định, khái niệm hay chỉ tiêu đơn vị (Bucket A) nằm cứng trong 7 file runtime (`concept_qa.py`, `graphrag_index.py`, `app.py`, `synthesizer.py`, `answer_formatter.py`, `cross_encoder.py`, `vi_input_norm.py`). Mọi phân loại ngữ nghĩa dùng `Multilingual-E5-Small + R2` từ `data/ontology/*.json`; từ vựng ngữ pháp/đồng âm tiếng Việt (Bucket B) nạp từ `data/ontology/vi_normalization_lexicon.json`.
- **[REQ-02] Cổng bảo vệ âm tiết tiếng Việt 5 khe NFD & Khóa bề mặt tồn tại**:
  - **[AC-02.1]**: Giữ nguyên 100% các cụm có dấu hợp lệ (`"đất phèn"`, `"đất mặn"`, `"cây thanh trà"`).
  - **[AC-02.2]**: Sửa đúng các lỗi gõ thiếu phụ âm cuối / không dấu (`"khoai lan" -> "Khoai lang"`, `"măng cụ" -> "Măng cụt"`, `"đậu tươn" -> "Đậu tương"`, `"bưởi da xan" -> "Bưởi da xanh"`, `"rung trai non la gi" -> "rụng trái non là gì"`), bảo toàn 100% 7.923 ánh xạ thực thể chính (`"lam dong" -> "Lâm Đồng"`, `"cay me" -> "Mè"`), không biến dạng `"ra hoa"` thành `"Khi cây ra hoa"`.
- **[REQ-03] Dual-Path Hybrid GraphRAG & Phân cực quan hệ**:
  - **[AC-03.1]**: Phân biệt theo ngữ nghĩa E5+R2 giữa *giải thích/định nghĩa* và *liệt kê nghịch đảo*.
  - **[AC-03.2]**: Phân cực `THICH_HOP_VOI`/`CHIU_DUOC`/`CHONG_CHIU`/`KHANG` tách khỏi `NHAY_CAM_VOI`/`NHIEM`: `"cây nào chịu được đất phèn?"` không liệt kê `Sầu riêng Ri6` hay `Xoài tím Thái Lan`.
- **[REQ-04] Cổng 3 mức Trung thực Nhận thức (Phương án A)**:
  - **[AC-04.1] Tier A**: Có mục/câu định nghĩa trực tiếp thỏa `p_subj = 1` (lọc sạch mảnh bảng OCR) → tổng hợp trực tiếp kèm trích dẫn.
  - **[AC-04.2] Tier B**: Không có mục định nghĩa riêng nhưng có ngữ cảnh ứng dụng/nhắc tên (`"đất phèn là gì"`, `"biochar là gì"`, `"nấm Trichoderma là gì"`) → thông báo minh bạch chưa có mục định nghĩa riêng về «X», chỉ trích câu thực sự nói về «X» (không kéo `"quét vôi"`).
  - **[AC-04.3] Tier C**: Ngoài kho (`"thủy canh là gì"`, `"nhà màng là gì"`, `"trồng dưa lưới trong nhà màng là gì"`) → chốt cứng `status="not_found"`, `refused=True`, `slm_used=False` trước khi gọi SLM; hoạt chất BVTV cấm 0 bài viết (`Paraquat`, `Chlorpyrifos Ethyl`, `Endosulfan`) luôn trả hồ sơ pháp lý Thông tư `75/2025/TT-BNNMT`.
- **[REQ-05] Tương thích ngược & Độ trễ CPU**:
  - **[AC-05.1]**: Pass 100% toàn bộ bộ test repo (`pytest`), không tải thêm model ngoài `intfloat/multilingual-e5-small`, bảo toàn OOD Gate 623 câu và Anchored GraphRAG (`mention_only` cho `"cây dừa nước là gì"`).

## 3. Hợp đồng Hành vi & Bất biến (`CON-*`)
- **[CON-01]** `parse_vi_syllable_5slot(word)` & `normalize_vietnamese_input`: Tách `(O, V_base, M_vowel, T, C)` xử lý `đ`, `gi`, `qu`, tuple `M_vowel` (`ươ` ≠ `uơ`), thanh điệu toàn âm tiết (`hoà == hòa`, miễn nhiễm `ccc=220`), trả `None` cho tên Latin/ngoại lai. Exact Surface Lock + Adjacent Bigram Lock trước sửa 1 ký tự coda; Tier 2 self-accent không bao giờ ghi đè Tier 1 `buckets`.
- **[CON-02]** `infer_metric_hint_semantic` & `evaluate_fact_constraints_strict`: Đọc `query_dimension_scales` riêng biệt trong `unit_registry.json` (giữ nguyên `simple_unit_map`/`unit_conversions` Stage-2), bảo toàn bắc cầu `7000 kg/ha == 7 tấn/ha`, `1500 g == 1.5 kg`, không parse chữ `"c"`/`"oc"`/`"0c"` trần thành `°C`, chấm R2 trên cửa sổ cục bộ cho đơn vị đa nghĩa.
- **[CON-03]** `LocalGraphRAGIndex.search_local`: Cổng `entity_df` nội sinh 0-whitelist cho khớp `ov == 1` trên thực thể nhiều từ (chặn nhãn tên riêng định danh trừ mã số; cho phép nhãn khái niệm/khoa học khi `len(nm_toks) <= 3`, `only_tok in q_single_tok_set`, và `(len >= 4, df_ent <= 12)` hoặc `(len == 3, parse_vi_syllable_5slot is None, df_ent <= 5)`).
- **[CON-04]** `execute_unanchored_agronomic_query`: Chỉ nhận thực thể `exact_match=True` làm chủ thể `X`; chặn OCR table fragments; bắt buộc `p_subj = 1` (hoặc 1 câu quy chiếu kế tiếp trực tiếp cùng đoạn); chốt cứng Tier C trả `NOT_FOUND` (không bao giờ trả `None` rơi xuống SLM).

## 4. Ma trận Phản biện đã đóng (`F-01`..`F-13`)
| Mã | Mức độ | Tóm tắt & Cách vá | Trạng thái |
|---|---|---|---|
| `F-01` | critical | `detect_attribute_contexts` nổ 11 nhãn → `infer_metric_hint_semantic` cửa sổ cục bộ + chiều đơn vị + R2 | `verified_closed` |
| `F-02` | critical | Gate 1 `freq >= 2` chặn `"khoai lan"`/`"măng cụ"` → Exact Surface Lock + Adjacent Bigram Lock | `verified_closed` |
| `F-03` | critical | Overclaim Cross-Encoder & ô bảng OCR `"Giống: Đất phèn"` → lọc bảng OCR + E5+R2 vị ngữ Tier A/B | `verified_closed` |
| `F-04` | critical | Trộn `NHAY_CAM_VOI` vào cây chịu phèn → phân cực 3 chế độ `positive_tolerance`/`negative_sensitivity`/`neutral_both` | `verified_closed` |
| `F-05` | major | Chặn cứng `ov == 1` xóa `amylose`, `brix`, `cadimi`, `Colletotrichum` → cổng `entity_df <= 12` | `verified_closed` |
| `F-06` | major | Đa chủ thể `"bón lót và bón thúc"`, residual `"nhà màng"`, `TrieuChung`, OOD nấm `Trichoderma` | `verified_closed` |
| `F-07` | major | Dọn nốt Bucket A trên cả 7 file runtime + AST/static guard | `verified_closed` |
| `F-08` | major | Tier C không được trả `None` rơi xuống SLM; fallback an toàn khi vắng `text_units.jsonl` | `verified_closed` |
| `F-09` | minor | `parse_vi_syllable_5slot` xử lý `gi`, `qu`, `ươ`, `hoà/hòa`, từ Latin | `verified_closed` |
| `F-10` | critical | Bảng `query_dimension_scales` riêng giữ bắc cầu `kg/ha <-> tấn/ha`, `g <-> kg`, chặn `"c"` trần | `verified_closed` |
| `F-11` | major | 2 tầng khôi phục dấu trong `planner.py` (bảo toàn `"lam dong" -> "Lâm Đồng"`, `"cay me" -> "Mè"`) | `verified_closed` |
| `F-12` | minor | `exact_match=True` cho chủ thể `X` & ngoại lệ 3 ký tự phi âm tiết Việt cứu `"gel"` | `verified_closed` |
| `F-13` | major | Thứ tự Tier C trước `slm_planner`/`slm_verifier`; rào biên BVTV cấm `75/2025` & Anchored GraphRAG | `verified_closed` |
