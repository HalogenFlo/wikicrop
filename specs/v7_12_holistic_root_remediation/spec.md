# Đặc tả Kỹ thuật WikiCrop-KG v7.12: Khắc phục Tận gốc Toàn diện (`v7_12_holistic_root_remediation`)

- **Slug**: `v7_12_holistic_root_remediation`
- **Tầng SDD**: Tầng 3 (`Large` — Data/KG + Retrieval + Safety + Synthesis + Concurrency + UI/Ops)
- **Baseline**: `6911f52` (Neo4j AuraDB `29,640` nodes, `106,831` edges; local `data/graphrag_index_v60`)
- **Trạng thái**: `Approved — In TDD Execution`

## 1. Phạm vi & Ràng buộc Không Vi phạm (`SCOPE GUARDRAILS`)
- **Trong phạm vi**: `src/wikicrop_kg/{ingest,extract,canonicalize,verify,graph,retrieval,local_ai,web}/`, `data/ontology/*.json`, `scripts/sync_v60_pipeline.py`, `deploy/`, `tests/test_v712_*.py`, `specs/v7_12_holistic_root_remediation/`.
- **Nghiêm cấm chạm**: `paper/`, `data/benchmark/`, `tests/eval_v7/`, `SYSTEM_PROMPTS_V711` & `JSON_SCHEMAS_V711` trong `src/wikicrop_kg/core/contracts_v711.py`.
- **Không sửa tay dữ liệu sinh**: Mọi sửa đổi `data/graphrag_index_v60/*.jsonl` bắt buộc tái tạo tất định qua `scripts/sync_v60_pipeline.py`.
- **Không commit/push/deploy live** khi chưa được user xác nhận.

## 2. Yêu cầu (`REQ-*`) & Tiêu chí Chấp nhận (`AC-*`)
- **[REQ-01] Vệ sinh KG, Corpus & Chuẩn hóa Đơn vị / Họ tính trạng**
  - **AC-01.1**: 100% `text_units` của các trang sai tiêu đề↔ruột (`245, 331, 382`) có `source_quarantined=True` và `exclude_from_retrieval=True`; `GiongCay` không trỏ `dedicated_page_id` vào trang cách ly.
  - **AC-01.2**: 0 đoạn giữ chỗ rỗng (`"Chưa xác định, cần bổ sung nguồn."`, `"Không có thông tin."`) còn active trong vector index; 0 fact chỉ dựa vào chunk bị loại trừ/cách ly còn active; facts `unit_anomaly=True` bị loại khỏi truy vấn định lượng.
  - **AC-01.3**: Độ mặn `% -> ‰` nhân 10 với giá trị thực (`0.2% -> 2.0 ‰`, `0.4% -> 4.0 ‰`), giữ nguyên khi phát hiện lỗi ký hiệu OCR (`3-4%` kèm `3-4‰` -> `ocr_permille_symbol`, `3.0–4.0 ‰`); biến thiên tương đối (`relative_delta`) không lưu giá trị tuyệt đối âm giả; `trait_family` tách bạch `nang_suat` / sản lượng / diện tích / độ cao / `nhiet_do` / `do_am_luong_mua`.
  - **AC-01.4**: Giữ dấu thập phân nồng độ thuốc BVTV (`2.5EC`, `3.2WP`), hợp nhất thực thể trùng (`AGPPS103` `284/733`, `vi rút cuốn lá`, `bệnh xoăn/xoắn lá`), loại bỏ câu dài thành `GiaiDoanSinhTruong`, sửa OCR góc độ (`300 -> 30°`), nhiệt độ (`16-200C -> 16-20°C`), dấu `,.` / `..`, mảnh Wikitext `! H`, sửa cạnh `CHUA_HOAT_CHAT -> CUNG_CAP_DUONG_CHAT` cho thực vật, dọn `BuocCanhTac` mồ côi, bảo toàn phân cấp `CongDong`.
  - **Spec-Delta SD-02**: Với `ThucTheCayTrong:SubLabel`, các unique constraint nằm trên nhãn con cụ thể (`:CayTrong(crop_key)`, `:GiongCay(variety_key)`, `:PhanLoaiSinhHoc(taxon_key)`, `:NhomCay(key)`, `:PhanNhomGiong(key)`), nên `neo4j_loader_v60.py` MUST `MERGE` theo nhãn con cụ thể rồi `SET n:ThucTheCayTrong`; ngược lại `KhaiNiemMien:SubLabel` và `DuKienNongHoc:SubLabel` giữ `MERGE` trên super-label có constraint (`:KhaiNiemMien(concept_key)`, `:DuKienNongHoc(fact_id)`) rồi `SET n:SubLabel`.
- **[REQ-02] Hợp nhất Truy xuất & Entity Linking 3 Tầng (Digit Lock)**
  - **AC-02.1**: Bắt đủ mã giống có khoảng trắng (`st 24` -> `Lúa ST24`, `om 5451` -> `Lúa OM5451`) và tên thuốc có `®/TM` (`Prevathon 5SC`).
  - **AC-02.2**: Khớp mờ 3 tầng có Digit Lock 100% (`24 != 25`, `L27 != L29`, `ST 99` bị chặn), không nuốt `K2SO4`/`MgSO4`/`P1000`/`EC2`, không link `"cao"` sang `CaO`, không chạy tra cứu địa danh cho câu pháp lý thuốc BVTV, tỉa node sâu bệnh chung khi có bệnh cụ thể.
- **[REQ-03] Tra cứu Ngược Triệu chứng & Đa Chặng Trước Tổng hợp**
  - **AC-03.1**: `_already_claimed` không khóa tra cứu ngược `TrieuChung -> SauBenh -> SanPhamVatTu -> HoatChatDuongChat` khi có tên thuốc hoặc cây trồng.
  - **AC-03.2**: `bridge_rows` & `MultiHop` duyệt `DAC_TRI_CHO`, `SU_DUNG_VAT_TU`, `CO_KY_CHU_PHU`, chiều đến `LAM_GOC_GHEP_CHO` & `HO_TRO_CHAN_GIO`, sửa `dst_key` thiếu `crop_key/variety_key`, không chặn bởi `COUNT{(b)--()} <= 35` đếm cạnh nội bộ, truy xuất facts/dẫn chứng trước khi tổng hợp.
  - **AC-03.3**: Diễn đạt đúng chiều tiếng Việt (`HO_TRO_CHAN_GIO`, `TRUYEN_BOI`), phả hệ 2–3 đời (`Lạc L27/L29 -> L18 -> Tập đoàn lạc nhập nội, Dòng lạc Số 7`), khoanh đồ thị con đa cây (<35 nút), gom nhóm `PhanNhomGiong -> GiongCay` 2 tầng và hỗ trợ `BAO_GOM*1..3`.
- **[REQ-04] An toàn Pháp lý BVTV Đầu ra, Sai Tiền đề & Fidelity Verifier**
  - **AC-04.1**: 100% văn bản đầu ra (từ `text_units` lẫn `CongDong`) được quét `detect_banned_bvtv_materials` (kể cả biến thể lỗi chính tả `"Gramaxone"`); lọc câu khuyến nghị lạc đề hoặc gắn cảnh báo Thông tư `75/2025/TT-BNNMT`.
  - **AC-04.2**: `Chlorpyrifos-methyl` không bị gộp nhầm `Chlorpyrifos Ethyl`; đúng thứ tự cổng an toàn (Gia dụng có ngoại lệ cồn 70° -> Pháp lý BVTV -> Sai tiền đề -> Concept/Unanchored).
  - **AC-04.3**: Bỏ bypass `"IPM"/"PHI"/"4 đúng"` và `"và/với"` trong `PremiseVerifier`; bổ sung luật hình thái `Poaceae` & cây ăn quả thân gỗ không có `"cạo mủ"` / `"củ ngầm"`.
  - **AC-04.4**: `FidelityVerifier` bắt số dính liền đơn vị (`10l -> 999l`, `5ha -> 50ha`), cho phép gộp số trùng giữa 2 mệnh đề nguồn nhưng bảo toàn độ chính xác thập phân (`7,0 != 7`).
- **[REQ-05] Tổng hợp Trọng tâm, Anaphora Có Kiểm Kiểu, Neo Trích dẫn & Xóa Hardcode**
  - **AC-05.1**: Thế đại từ kiểm tra nhãn thực thể (`"Giống này"` chỉ nhận `GiongCay`, không tạo `"bệnh đạo ôn mẫn cảm với bệnh đạo ôn"`); giữ đúng chủ ngữ từng chặng phả hệ.
  - **AC-05.2**: Thu hẹp `key_specs` & văn bản theo đúng thuộc tính/khâu canh tác được hỏi; không in `"chưa ghi nhận..."` ngay trước đoạn trả lời đúng; không lặp thuốc; không còn `"m06"` hay `locals().get(...)` trong production.
  - **AC-05.3**: Ánh xạ trích dẫn `[N]` theo `unit_id` thực tế (`paragraph_citations`), bảo toàn qua tách/ghép AI block và dòng cảnh báo pháp lý.
- **[REQ-06] Đa Người Dùng Đồng Thời (5–10 Users) & An Toàn Luồng**
  - **AC-06.1**: Xóa race `lock_handed_to_worker`, dùng hàng đợi FIFO có quyền sở hữu độc quyền context C++, tách `queue_wait` khỏi trần `300s` biên tập từng người, ưu tiên slot cho `PremiseVerifier`, truyền `cancel_event` xuyên suốt, bảo vệ thread-safe cho cache/tokenizer/job store (deep-copy snapshot, TTL thu hồi job treo).
- **[REQ-07] Frontend UI, Deep-Link MediaWiki & Vận hành Server/AuraDB**
  - **AC-07.1**: Dừng poll khi lỗi backend, dọn skeleton khi hủy/lỗi, giữ nguyên `useLocalAi` khi bấm chip gợi ý, chỉ tô `isFocus=true` cho `focus_keys` thực sự (sửa Ảnh 3), tách màu chú thích, sửa đè `.graph-controls`, `safeJson`.
  - **AC-07.2**: Mở rộng fallback `MO_TA_TRONG` mọi nhãn + `is_parent=True` + bỏ `missing[:80]`, mã hóa `#anchor` chuẩn MediaWiki.
  - **AC-07.3**: C?u h?nh AuraDB keep-alive/retry, `/api/health` trung th?c, v? th?m `deploy/wikicrop-web.service`. **Spec-Delta SD-01**: `data/graphrag_index_v60/manifest.json` ghi nh?n `embeddings.npz` d?ng `intfloat/multilingual-e5-small` v?i 384 dimensions; v? v?y `config.py` MUST kh?p manifest (`embedding_dim=384`, `embedding_model="intfloat/multilingual-e5-small"`) v? kh?ng hardcode ???ng d?n `C:\Users\Admin` ho?c m?t kh?u fallback `wikicrop_local_dev`.

## 3. Hợp đồng Bất biến (`CON-*`)
- **[CON-01] Quarantine & Stub Isolation**: `requires`: `page` hoặc `text_unit` đã qua Stage 1/build; `ensures`: trang `title_body_mismatch` => 100% `unit.source_quarantined=True` & `unit.exclude_from_retrieval=True`; `unit` chỉ chứa placeholder rỗng => `exclude_from_retrieval=True`; `invariants`: `GiongCay.dedicated_page_id` không thuộc tập trang cách ly.
- **[CON-02] Unit Normalization & Trait Family**: `requires`: `obs` có `unit_raw`, `gia_tri_min/max`, `attribute_canonical`; `ensures`: độ mặn `%` thực (`<=1.2` hoặc có `g/lít`) => `val * 10` tại `‰`; `ocr_permille_symbol` giữ nguyên số tại `‰`; `relative_delta` không tạo cực trị âm tuyệt đối; `invariants`: `nang_suat` không nhận `tấn`/`ha`, `nhiet_do` chỉ nhận đơn vị nhiệt độ.
- **[CON-03] Entity & OCR Hygiene**: `requires`: thực thể và văn bản đã trích xuất; `ensures`: bảo toàn số thập phân nồng độ thuốc (`2.5EC`), không biến câu thao tác thành `GiaiDoanSinhTruong`, `°C`/góc độ/dấu câu sạch OCR; `invariants`: mọi `SanPhamVatTu` có thập phân không bị gộp với dạng mất dấu chấm.
- **[CON-04] Entity Linker & Digit Lock**: `requires`: chuỗi truy vấn `query`; `ensures`: khớp khoảng trắng mã giống (`st 24`), bỏ `®/TM`, fuzzy 3 tầng tuân thủ Digit Lock 100% (`digits(q_tok) == digits(e_tok)`), `"cao"` không link `CaO`; `invariants`: 1 nguồn sự thật dùng chung giữa Explorer/GraphRAG/Formatter.
- **[CON-05] Scoped Symptom & Pre-Synthesis Multi-Hop**: `requires`: `query` đã nhận diện thực thể; `ensures`: tra cứu ngược triệu chứng chạy cả khi có thuốc/cây, đa chặng lấy đầy đủ edges/facts/text_units trước khi format, diễn đạt đúng chiều `(src)-[r]->(dst)`; `invariants`: `dst_key != ''` cho mọi nút đích có `crop_key`/`variety_key`.
- **[CON-06] Zero Unwarned Banned BVTV**: `requires`: mọi `summary` + `communities` cuối cùng; `ensures`: 0 khuyến nghị thuốc cấm không kèm cảnh báo pháp lý Thông tư `75/2025/TT-BNNMT`, `Chlorpyrifos-methyl` không bị gắn nhãn cấm `Chlorpyrifos Ethyl`; `invariants`: cổng an toàn chạy trước `unanchored`/`concept_qa`.
- **[CON-07] Premise & Fidelity Soundness**: `requires`: `(query, plant_profile)` / `(src, cand)`; `ensures`: không bypass sai tiền đề bởi `"IPM"`/`"và"`; `FidelityVerifier` bắt mọi sai lệch số dính đơn vị (`10l != 999l`) và bảo toàn gộp số trùng hợp lệ; `invariants`: 0 exception nuốt lỗi âm thầm ở bộ nạp ontology.
- **[CON-08] Thread-Safe Fair AI Execution**: `requires`: `N >= 1` request gọi đồng thời; `ensures`: tối đa `1` worker truy cập context C++ tại mọi thời điểm, 0 double-release lock, `queue_wait` tách khỏi `execution_budget`, `PremiseVerifier` không bị `SKIPPED` do `0.3s busy_lock_fallback`; `invariants`: snapshot trả về là bản copy không chia sẻ reference đột biến.

- **Spec-Delta SD-03**: SD-03a restores the real `LocalTransformersEmbedder` after the single-flight mock check so the tokenizer-lock assertion exercises `_encode_lock`; SD-03b removes the variety proper name `đài thơm 8` before checking that `thơm` prose did not leak.

- **Spec-Delta SD-04**: Supersedes five pre-v7.12 assertions: degraded Neo4j `/api/health` returns `503`; the static app.js test accepts any numeric cache-buster; the `TRUYEN_BOI` claim direction is `R\u1ea7y n\u00e2u -> V\u00e0ng l\u00f9n`; MediaWiki section anchors use the escaped-dot form `#.C4.90.E1.BA.B7c_.C4.91i.E1.BB.83m`; and the parent-page description lookup records both `dieukienmoitruong:nhiet_doi` and `phannhomgiong:nhom_indica`.

- **Spec-Delta SD-05**: Reconciles the 6-tier KG invariant orphan_sg == [] (which prunes the unparented cross-crop umbrella node phannhomgiong:lai_tao spanning Ngô + Lúa during build_v60.py) with runtime generic metadata subgroup suppression in tests/test_v76_graphrag_v60_parity.py by asserting both "phannhomgiong:lai_tao" not in idx._entity_by_key and {"phannhomgiong:giong_lai", "phannhomgiong:giong_lai_f1", "phannhomgiong:lai_f1"} <= idx._generic_metadata_subgroup_keys.
