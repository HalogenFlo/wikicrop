# Spec: WikiCrop-KG v6.0 Clean Rebuild (`wikicrop-v6.0-graphrag`)

- **Phiên bản mục tiêu**: `schema_version = "wikicrop-v6.0-graphrag"`, `run_id = "wikicrop-run-v6.0"`.
- **Thư mục dữ liệu cô lập (không ghi đè bản cũ)**: `data/stage1_v60/`, `data/checkpoints_v60.sqlite`, `data/graphrag_index_v60/`.
- **Nguyên tắc đóng băng tuyệt đối**: KHÔNG sửa `src/wikicrop_kg/extract/schemas.py`, `src/wikicrop_kg/extract/prompts.py`, `data/checkpoints.sqlite`, `data/graphrag_index_v52..v57`, `specs/v5_4..v5_7`, không `git commit/push`, không ghi lên Live Neo4j AuraDB từ xa khi chưa được duyệt.
- **Lựa chọn kiến trúc đã chốt của người dùng**:
  1. Trích xuất lại 100% (828 blocks) bằng **AGY CLI (`gemini-4-hydrogen-medium` / `gemini-4-hydrogen-high`)**, hỗ trợ **10–15 luồng song song** (`--workers 12` mặc định, cho phép `1..15`) với adaptive throttling & resume 2 nấc an toàn qua SQLite WAL (`PASS1_OK` + `completed_critique_rounds` + `OK`).
  2. Phục vụ Web Q&A **100% local cho server `/home/sv/wikicrop`** theo **Phương án B**: giữ AI local đã fine-tune cho **cả Đầu vào** (`LocalQueryPlanner` chạy trên 100% câu hỏi, không `fast_clean_bypass`, không whitelist sửa tay) **và Đầu ra** (`[POLISH_SHORT_SUMMARY]` trau chuốt tóm tắt ngắn từ bằng chứng đã lọc), **bỏ** bước bắt SLM lọc từng dòng bằng LLM (thay bằng Cross-Encoder Reranker cục bộ CPU nhanh hơn), khóa cứng `DeterministicFidelityVerifier` (100% số liệu/đơn vị/cảnh báo BVTV cấm), và train lại LoRA `v6.0` trên dữ liệu `dev` sạch của `v6.0` (0% rò rỉ `held_out_test`) **song song** trên RTX 3060 cùng lúc trích xuất AGY.
  3. **Kỷ luật Test-First TDD (`Red → Green → Refactor`)**: viết bộ test khóa chuẩn từ đặc tả TRƯỚC khi viết code triển khai, xác nhận FAIL hợp lệ (RED) rồi mới code để pass (GREEN); tuyệt đối không sửa/làm yếu test đúng để pass.
  4. **Sửa lỗi nguồn thay vì bỏ**: Sửa 1 dòng `TenLoai` sai trong infobox `:0000` của 6 trang sạch (`863`, `864`, `323`, `324`, `374`, `391`) + `351` (*Mận Tam Hoa*) + `u:1:0004` (`Main Page`) và giữ lại 100% dữ kiện; với 3 trang wiki copy-paste trùng bài gốc (`245 → 244`, `331 → 330`, `382 → 380`), neo/khử trùng lặp về đúng chủ thể trong thân bài mà không làm bẩn `VN08-270`/`Chuối sáp`/`Ổi ruột đỏ` hay bịa dữ kiện.
  5. **Không dùng domain whitelist và không áp cứng `≤ 5–6 từ`**: kiểm tra `attribute_canonical` theo cấu trúc/đơn vị/mệnh đề dài/danh sách nhiều mục thay vì cắt cứng theo số từ.

---

## 1. Nguyên nhân gốc rễ đã kiểm chứng ở `v5.7` (Không phải tràn context!)

Số liệu đo thực tế từ `data/stage1/extraction_blocks.jsonl` và `data/checkpoints.sqlite`:
- **Kích thước prompt đầu vào KHÔNG tràn context**: `828` block, `min = 138`, `median = 2,854` ký tự (~`815` tokens), `p90 = 3,451` (~`986` tokens), **`max = 3,965` ký tự (~`1,132` tokens)**; median `5` chunks/block (`max = 13`).
- **Đầu ra JSON rất dày**: `median = 20,100` ký tự, `p90 = 32,459`, **`max = 64,015` ký tự**.
- **Nguyên nhân thực sự gây lỗi trích xuất & phân mảnh KG**:
  1. `807/828` block chạy bằng `gemini-4-hydrogen-medium` (`16` block `high`, `5` skip) phải gánh cùng lúc 9 nhóm luật dài trong 1 lượt trích đơn (`155/828` block còn đánh cờ `PARTIAL`).
  2. Schema `trait_name` là chuỗi tự do nên LLM trộn chung thuộc tính + bộ phận + ngữ cảnh (đẻ ra **3,048 `TinhTrang`** với `46.6% ≥ 5 từ`; `52` biến thể `năng suất`, `35` `chiều cao`, `10` `phân chuồng`).
  3. Không chặn alias bẩn tại Pydantic (`56` alias ≤ 2 ký tự như `bẹ`, `sù`, `bố`; `4` alias 1 từ chung `Trắng`, `Đen`, `Thơm`, `Hoa`).
  4. Trích độc lập từng block không có vòng chuẩn hóa xuyên corpus (EDC/clustering) nên phải đắp **7,768 dòng vá hậu kỳ** (`v53_remediation.py` + `neo4j_loader.py`) và `53.9 KB` file curation.
  5. Stage 1 còn **390** đoạn `infobox_summary` dính tiền tố thô (`TenGiong:`, `TenCayTrong:`, `Hinh:`, `MoTaHinh:`) và **22** đoạn chứa lỗi OCR `0°C`/`0oC`.

---

## 2. Yêu cầu Chức năng & Tiêu chí Nghiệm thu (`REQ-*` / `AC-*`)

### `REQ-V60-STAGE1`: Làm sạch đầu vào Stage 1 (`data/stage1_v60/`)
- **`AC-V60-STAGE1-01`**: *Given* các đoạn `infobox_summary` chứa khóa kỹ thuật/giao diện (`Hinh:`, `MoTaHinh:`, `TenGiong:`, `TenCayTrong:`, `MaGiong:`, `KhongPhanLoai*`), *When* chạy `clean_infobox_summary_v60` / `export_stage1_v60`, *Then* toàn bộ tiền tố khóa thô/ảnh bị loại bỏ khỏi `clean_text`, giữ nguyên thông tin nông học/phân loại có giá trị (`Bộ`, `Họ`, `Chi`, `Loài`, `Xuất xứ`...) dưới dạng câu tiếng Việt sạch.
- **`AC-V60-STAGE1-02`**: *Given* văn bản có cụm nhiệt độ nghi lỗi OCR (`0°C`, `0oC`, `0ºC`, `0 C`), *When* chạy `detect_true_ocr_zero_c`, *Then* gắn cờ `ocr_zero_c_flag = True`, **và** tuyệt đối KHÔNG báo động giả trên `20°C`, `22-30°C`, `28oC - 30oC`.
- **`AC-V60-STAGE1-03`**: *Given* `data/stage1/text_units.jsonl`, *When* xuất `data/stage1_v60/`, *Then* bảo toàn **100% `unit_id`** khớp 1–1 với `wikicrop_benchmark_300_v2_1.jsonl`, đồng thời sinh `content_hash` SHA-256 cho CDC và `unit_id_map.json`.

### `REQ-V60-SCHEMA`: Schema-First `v6.0` & Prompt tách nhiệm vụ (`schemas_v60.py`, `prompts_v60.py`)
- **`AC-V60-SCHEMA-01`**: *Given* `ExtractedTraitObservationV60`, *When* LLM trả về tính trạng định lượng, *Then* bắt buộc tách `attribute_canonical` (nguyên tử `≤ 6` từ, không chứa đơn vị/mẫu đo kiểu `trong 100g`, `tấn/ha`, `kg/ha`, `mg/100g`), `qualifier_part`, `qualifier_context`, `raw_value`, `unit_raw`, `gia_tri_min`, `gia_tri_max` (ép `gia_tri_min <= gia_tri_max` khi cả 2 khác `None`), giữ property tương thích `trait_name -> attribute_canonical`.
- **`AC-V60-SCHEMA-02`**: *Given* `ExtractedEntityV60`, *When* validate `aliases`, *Then* tự động loại alias rỗng, trùng `ten`, từ đơn ≤ 2 ký tự không phải mã giống (`bẹ`, `sù`, `bố`...), và từ đơn chung/tính từ (`Trắng`, `Đen`, `Thơm`, `Hoa`, `Lúa`, `Cây`, `Bệnh`...); đồng thời **bảo toàn** mã giống hợp lệ (`ST25`, `OM5451`, `IR64`, `K84-200`, `Đ8`, `V6`).
- **`AC-V60-SCHEMA-03`**: *Given* `ExtractedEntityV60` có `sub_label = "DieuKienMoiTruong"`, *When* `ten` chứa lỗi OCR `0°C`/`0oC` hoặc là cụm động từ canh tác (`tưới nước...`, `bón phân...`, `làm đất...`, `thu hoạch...`, `phun thuốc...`, `lên liếp...`, `đào hố...`, `cắt tỉa...`), *Then* Pydantic từ chối bằng `ValidationError`.
- **`AC-V60-SCHEMA-04`**: `prompts_v60.py` (`KNOWLEDGE_PROMPT_VERSION_V60` bắt đầu bằng `"wikicrop-v6.0"`) ngắn gọn, rõ ràng, tách biệt nhiệm vụ trích xuất khỏi nhiệm vụ gom cụm khái niệm xuyên corpus, hướng dẫn rõ `attribute_canonical`, `qualifier_part`, `qualifier_context`, cấm alias bẩn & cấm bịa sửa `0°C`.

### `REQ-V60-PARALLEL`: Runner AGY Đa luồng (5–10 luồng) & Resume SQLite WAL
- **`AC-V60-PARALLEL-01`**: `ParallelExtractionRunner` chạy song song `workers` (`1..10`, mặc định `6`) trên `data/checkpoints_v60.sqlite` chế độ `WAL` thread-safe, ghi nguyên tử từng block hoàn tất, `0` lỗi `database is locked`, đạt concurrency thực sự (nhiều lệnh chạy đồng thời).
- **`AC-V60-PARALLEL-02`**: Lỗi tạm thời (`AGY_TIMEOUT`, `AGY_UNAVAILABLE`) được retry cục bộ theo từng block có jitter/backoff mà không làm dừng cả batch.
- **`AC-V60-PARALLEL-03`**: Khi gặp `AGY_QUOTA_EXCEEDED`, runner tự **hạ số luồng hiệu dụng (adaptive throttle)** + chờ cooldown ngắn; chỉ dừng toàn batch khi lỗi quota liên tiếp vượt ngưỡng hoặc gặp `AGY_AUTH_REQUIRED`, giữ nguyên 100% block đã xong trong SQLite.
- **`AC-V60-PARALLEL-04`**: Khi chạy lại với `--resume`, bỏ qua 100% block đã `OK` (`cache_hit=True`) và tiếp tục đúng từ nấc 2 cho các block đã lưu `PASS1_OK` (không chạy lặp Pass 1).

### `REQ-V60-CANON-SHACL-CDC`: EDC Canonicalization, Chiếu cạnh N-ary, SHACL & CDC (Pha 2)
- **`AC-V60-CANON-01`**: Hợp nhất cụm đồng nghĩa `TinhTrang`, `SanPhamVatTu`, `DieuKienMoiTruong` bằng EDC + clustering; đưa ≥ `95%` quan sát định lượng về `canonical_unit` (xử lý `tấn quả/ha`, `g/lít nước`, `mm/tháng`, `pH` rỗng đơn vị, kiểm tra bất thường `calo/100 mg`).
- **`AC-V60-PROJ-01`**: Chiếu tự động cạnh nhị phân có provenance từ N-ary `HuongDanDacTri`/`BuocCanhTac` (`HoatChat -[DAC_TRI_CHO]-> SauBenh`, `CayTrong -[SU_DUNG_VAT_TU]-> HoatChat`, `SanPham -[CHUA_HOAT_CHAT]-> HoatChat`), nâng mạnh `binary LCC` (mục tiêu `0` hoạt chất/vật tư có hướng dẫn bị cụt cạnh).
- **`AC-V60-SHACL-01`**: Cổng `shacl_gate.py` + `rules_v60.json` chặn cứng mọi vi phạm schema, alias bẩn, `0°C` / động từ trong `DieuKienMoiTruong`, `min > max`, thiếu trích dẫn — không dùng file miễn trừ tay.
- **`AC-V60-CDC-01`**: Cập nhật tăng trưởng theo `content_hash`: trang không đổi không chạy lại; trang sửa đánh dấu `superseded` dữ kiện cũ; trang mới `MERGE` không tạo nút trùng.

### `REQ-V60-PILOT`: Cổng Pilot 30 block trước khi chạy Full 828 (Pha 3)
- **`AC-V60-PILOT-01`**: Chạy thử AGY đa luồng trên 30 block khó nhất (dính `0°C`, bảng `ST25`/`OM5451`, `Bưởi da xanh`/`Chuối`, thuốc `Azoxystrobin`/`Imidacloprid`) vào `checkpoints_v60.sqlite`. Chỉ chạy Full 828 khi Pilot đạt 100% SHACL gate, giảm mạnh phân mảnh `TinhTrang`, `100%` citation nguyên văn và xác định được `--workers` tối ưu.

### `REQ-V60-RETRIEVAL-SLM`: `UnifiedRetrievalEngine` + AI Local Phương án B (Pha 4)
- **`AC-V60-RET-01`**: 1 lõi truy xuất thống nhất cho Local, Neo4j, Web, CLI: `EntityLinker` + Hybrid RRF (`BM25` + Dense `e5` + Graph) + local CPU Cross-Encoder Reranker + Personalized PageRank (HippoRAG 2) + `Typed Query IR` + Structured Evidence Composer (gỡ trần `1,800` ký tự).
- **`AC-V60-SLM-01`**: Giữ AI local (GGUF CPU, 0 API) cho **Đầu vào** (`LocalQueryPlanner`) và **Đầu ra** (`[POLISH_SHORT_SUMMARY]` chỉ trau chuốt tóm tắt ngắn từ bằng chứng đã lọc bởi Cross-Encoder, **bỏ** lọc từng dòng bằng LLM), khóa cứng `DeterministicFidelityVerifier`, graceful fallback về bản tất định nếu thiếu/lỗi/timeout; train lại LoRA `v6.0` trên `dev` sạch của `v6.0` (0% rò rỉ `held_out_test`).

### `REQ-V60-EVAL`: Đánh giá 4 mặt toàn diện (Pha 5)
- **`AC-V60-EVAL-01`**: Báo cáo đối chứng trực tiếp `v5.7` vs `v6.0` trên: (1) Audit KG + SHACL, (2) Benchmark 300 `v2.1` (`1-hop`, `2-hop`, `3-hop`, `global`, `adversarial`), (3) Unseen Adversarial 60 (`100%` từ chối an toàn, `0%` từ chối nhầm), (4) UI Graph Fidelity (`Primary Hub Acc = 100%`, `Spurious Edge Rate = 0%`) + Global Analytics + Live Neo4j Parity (khi được phép nạp) + LLM-Judge cập nhật + bảng chấm tay `KC1`.

---

## 3. Chốt chặn Phủ định (`F-60` .. `F-82`)
- `F-60`: Không để `schemas.py`/`prompts.py`/`checkpoints.sqlite`/`graphrag_index_v52..v57` bị sửa.
- `F-61`: Không kết luận lỗi trích xuất là do tràn context khi max prompt chỉ ~1,132 tokens.
- `F-62`: Không làm đổi `unit_id` giữa `data/stage1/` và `data/stage1_v60/` (chống gãy Benchmark 300).
- `F-63`: Không chặn nhầm mã giống ngắn hợp lệ (`ST25`, `Đ8`, `V6`, `IR64`, `K84-200`) khi lọc alias ≤ 2 ký tự.
- `F-64`: Không báo động giả `ocr_zero_c_flag` / `ocr_temp_suspect` trên nhiệt độ bình thường kết thúc bằng số 0 (`20°C`, `30°C`), thời gian (`tuần`, `tháng`) hay `%`.
- `F-65`: Không để `checkpoints_v60.sqlite` khóa file (`database is locked`) khi chạy 10–15 worker song song (`WAL` + `busy_timeout=30000`).
- `F-66`: Không đốt quota hàng loạt khi chạm `AGY_QUOTA_EXCEEDED` (phải adaptive throttle hạ dần số luồng và dừng sớm an toàn).
- `F-67`: Không lặp lại Pass 1 cho block đã có checkpoint `PASS1_OK` khi `--resume` (bảo toàn `completed_critique_rounds`).
- `F-68`: Không phụ thuộc `v53_remediation.py` hay file miễn trừ `triage_waivers` ở pipeline `v6.0`.
- `F-69`: Không cắt trần `1,800` ký tự làm rơi ý cuối ở câu hỏi đa hop.
- `F-70`: Không giao lại tác vụ lọc từng dòng bằng LLM cho SLM 1.7B trên CPU.
- `F-71`: Không để rò rỉ `held_out_test` (90 trang + 180 câu) vào dữ liệu train LoRA `v6.0`.
- `F-72`: Không sửa/làm yếu test đã viết trước để ép code pass.
- `F-73`: Không gộp/so sánh/kiểm tra xung đột xuyên `qualifier_part`, `stage_name`, `season` (ví dụ `Chiều cao cây` vs `Chiều cao cây con`, `Hoa` vs `Hoa bưởi`) — dùng khóa tổ hợp `(attribute_canonical, qualifier_part, stage_name, season)`.
- `F-74`: Chặn ngược chiều cạnh (khác nhãn như `SauBenh -[BI_HAI_BOI]-> CayTrong`, `HoatChatDuongChat -[CHUA_HOAT_CHAT]-> SanPhamVatTu`; cùng nhãn như `CO_NGUON_GOC_TU`, `KE_NHIEM`, `LAM_GOC_GHEP_CHO`, đảo bậc `PhanLoaiSinhHoc`; chuẩn hóa `GAY_HAI_TREN → BI_HAI_BOI`, `TRUC_THUOC → BAO_GOM`, `NHIEM → BI_HAI_BOI`) và đảo cực tính (`THICH_HOP_VOI` vs `CHIU_DUOC` vs `NHAY_CAM_VOI`, `KHANG` vs `BI_HAI_BOI`, thuốc/vật tư cấm-tránh lọt vào `input_names`) ngay tại `validate_block_extraction_v60` để kích hoạt `SYSTEM_REPAIR_V60`.
- `F-75`: Không áp cứng `≤ 5–6 từ` cho `attribute_canonical` (chặn theo cấu trúc: đơn vị/mẫu đo `trong 100g`, `tấn/ha`, `mg/100g`, mệnh đề điều kiện dài `nếu...`/`muốn...`, danh sách `,`/`;`) và không dùng domain whitelist / `fast_clean_bypass` trong `LocalQueryPlanner`.
- `F-76`: Sửa dòng `TenLoai` sai của 6 trang sạch (`863`, `864`, `323`, `324`, `374`, `391`) + `351` + `u:1:0004` ngay tại Stage 1 thay vì vứt bỏ; neo/khử trùng lặp 3 trang copy-paste (`245→244`, `331→330`, `382→380`) về đúng chủ thể thật trong bài.
- `F-77`: Chặn trôi chủ thể/hồi chỉ (`"giống này"`, `"cây này"`, `"loài này"`), cấm gắn `QuanSatTinhTrang` trực tiếp vào `BoPhanCay` chung, tách đúng chủ thể đa loài trong cùng chunk.
- `F-78`: Rào cản tương thích sinh học/hóa học trong `edc_v60.py` (cấm `SauBenh` cướp alias xuyên chi/bộ, cấm đảo chéo `kali`/`K2O`/`lân`/`P2O5`/`CaO`/phân bón, gắn phạm vi cây cho mã `R1–R9`/`V1–V3`, tách taxon phi thực vật khỏi `Plantae`, gắn `vai_tro` cho cỏ dại/thiên địch).
- `F-79`: Bảo toàn đơn vị & đối chứng vật lý (`mm`/`mm/năm`, `°Brix`, `calendar_month`, `sào/công` unconverted, `3-4‰`, `cm²`, `P2O5`/`K2O`, cờ `ocr_temp_suspect` không tự `/10`, trích `baseline_subject_name` và materialize `DOI_CHUNG_VOI`).
- `F-80`: Hỗ trợ 10–15 luồng AGY song song (`--workers 12` mặc định, `1..15`), SQLite WAL `busy_timeout=30000`, checkpoint 2 nấc kèm `completed_critique_rounds`, adaptive step-down khi gặp `429`/`AGY_QUOTA_EXCEEDED`, và `--resume` sạch.
- `F-81`: AI Local Phương án B hoàn chỉnh: `LocalQueryPlanner` chạy 100% câu hỏi (SFT cân bằng cả lỗi có dấu/Telex lẫn mất dấu + `top_k`), Cross-Encoder CPU thay lọc LLM từng dòng, `[POLISH_SHORT_SUMMARY]` + `DeterministicFidelityVerifier` + `anti-over-dropping`, `detect_model_family` tra SHA-256 manifest, nút gạt `use_local_ai` (không hiện lại 2 nút chọn chế độ/phạm vi thủ công), 3 tầng graceful fallback.
- `F-82`: Tạo bộ `unseen_ood_v60.jsonl` mới tách biệt khỏi `Unseen60` (giờ là dev/regression), cộng kiểm thử tự động `UI Graph Fidelity` (`Primary Hub = 100%`, `Spurious Edge = 0%`).
