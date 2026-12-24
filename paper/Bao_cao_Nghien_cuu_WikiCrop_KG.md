# XÂY DỰNG ĐỒ THỊ TRI THỨC NÔNG HỌC TIẾNG VIỆT WIKICROP KẾT HỢP ĐỊNH TUYẾN NGỮ NGHĨA KHÔNG WHITELIST, TRUY XUẤT LAI VÀ MÔ HÌNH NGÔN NGỮ CỤC BỘ

*Building WikiCrop: A provenance-grounded Vietnamese agricultural knowledge graph with zero-whitelist semantic routing, hybrid retrieval, and a CPU-local language model*

**Trương Xuân Việt¹\* và Nhóm nghiên cứu WikiCrop¹**  
¹ *Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ*  
*\*Tác giả liên hệ: [điền email chính thức của tác giả liên hệ]*

*(Bản thảo định dạng theo chuẩn Tạp chí Khoa học Đại học Cần Thơ — Phần A: Khoa học Tự nhiên, Công nghệ và Môi trường)*

---

## TÓM TẮT

Các hệ thống hỏi đáp dựa trên truy xuất đoạn văn phẳng gặp nhiều hạn chế khi xử lý dữ liệu cây trồng tiếng Việt do làm đứt mạch suy luận qua nhiều bài viết, tách rời số liệu định lượng khỏi ngữ cảnh sinh trưởng và dễ nhầm lẫn giữa câu hỏi ngoài phạm vi với câu hỏi thiếu dữ liệu. Nghiên cứu này đề xuất **WikiCrop v7.0**, một đồ thị tri thức nông học 6 tầng trên Neo4j gắn trích dẫn nguyên văn theo chuẩn W3C PROV-O, kết hợp bộ định tuyến ngữ nghĩa không danh sách từ khóa cứng (*zero-whitelist*) dựa trên không gian nhúng đa ngữ *Multilingual-E5-Small* (`d = 384`), hợp đồng phản hồi 8 trạng thái tách bạch mức độ phủ thực thể (`full`, `mention_only`, `stub_empty`), kiểm soát pháp lý thuốc bảo vệ thực vật theo Thông tư 75/2025/TT-BNNMT và mô hình AI cục bộ *Qwen3-1.7B* lượng tử hóa `Q4_K_M` chạy trực tiếp trên CPU. Phiên bản đồ thị `wikicrop-run-v7.0` bao gồm 435 bài viết (5.130 đoạn văn), 9.606 thực thể thuộc 17 nhãn nghiệp vụ, 14.204 dữ kiện đa ngôi, 13.551 quan hệ thuộc 26 loại và 281 cộng đồng Louvain (trên Neo4j AuraDB gồm 29.657 nút và 106.482 cạnh), đạt 0 vi phạm SHACL, 0 lỗi kiểm toán mức P0 và giảm số quan sát nghi lỗi OCR nhiệt độ từ 28 xuống còn 7. Trên bộ chuẩn *WikiCrop-Benchmark-300 v2.1* chấm mù độc lập (`n = 120` tách trang), truy xuất lai nâng tỷ lệ đạt từ 31,67% lên 55,00% (`p = 0,000008`), giải đúng 36,67% câu suy luận 3 bước (so với 0,00%) và đưa tỷ lệ từ chối nhầm từ 23,81% về 0,00%. Trên đánh giá niêm phong v7.0 (`n = 620`, đối xứng 100% giữa chế độ tắt và bật AI cục bộ), cổng từ chối 2 tầng đạt tỷ lệ từ chối đúng câu ngoài miền 83,23% với tỷ lệ từ chối nhầm câu trong miền 0,65% (2/310). Vòng lặp hội tụ hỏi đáp tự do 40 câu qua 12 nhóm trên E5-Small sống tăng từ 29/40 lên 40/40 (độ trễ trung vị 1,83 giây), cùng 443/443 kiểm thử tự động đạt yêu cầu.

**Từ khóa:** *Đồ thị tri thức nông học, định tuyến ngữ nghĩa, GraphRAG, hỏi đáp tiếng Việt, mô hình AI cục bộ, PROV-O.*

## ABSTRACT

Flat passage-based Retrieval-Augmented Generation (RAG) frequently breaks multi-page reasoning chains, detaches quantitative measurements from agronomic context, and conflates out-of-domain queries with sparse entities in Vietnamese crop corpora. This paper presents **WikiCrop v7.0**, a six-tier Neo4j agricultural knowledge graph grounded with verbatim W3C PROV-O citations, coupled with a zero-whitelist semantic router powered by *Multilingual-E5-Small* (`d = 384`), an eight-state response contract distinguishing entity coverage (`full`, `mention_only`, `stub_empty`), pesticide regulatory safety aligned with Circular 75/2025/TT-BNNMT, and a CPU-local Q4_K_M *Qwen3-1.7B* model. The `wikicrop-run-v7.0` graph covers 435 articles (5,130 text units), 9,606 entities across 17 domain labels, 14,204 reified N-ary facts, 13,551 verified relationships across 26 types, and 281 Louvain communities (29,657 nodes and 106,482 edges on Neo4j AuraDB), passing SHACL with zero violations, zero P0 audit issues, and reducing suspected OCR temperature anomalies from 28 to 7. Under blind cross-model evaluation on the page-disjoint *WikiCrop-Benchmark-300 v2.1* test set (`n = 120`), hybrid GraphRAG raises pass rate from 31.67% to 55.00% (`p = 0.000008`), improves three-hop accuracy from 0.00% to 36.67%, and reduces false refusals from 23.81% to 0.00%. On the sealed v7.0 evaluation (`n = 620`, zero AI=0/AI=1 refusal mismatches), the two-layer gate achieves 83.23% out-of-domain true refusal rate at 0.65% in-domain false refusal rate (2/310). A four-round live-E5 QA convergence loop on 40 free-form questions across 12 categories progresses from 29/40 to 40/40 (median latency 1.83 s), supported by 443/443 passing automated tests.

**Keywords:** *Agricultural knowledge graph, CPU-local language model, GraphRAG, PROV-O provenance, semantic routing, Vietnamese crop QA.*

---

## 1. GIỚI THIỆU

Ứng dụng hỏi đáp kết hợp truy xuất tăng cường sinh (RAG) mang lại hiệu quả cao cho các truy vấn tra cứu đơn lẻ trên văn bản tự nhiên (Lewis et al., 2020). Tuy nhiên, khi triển khai trên kho tài liệu nông học tiếng Việt mô tả hàng trăm giống cây trồng, phân loại sinh học, đặc tính sinh lý, mùa vụ, dịch hại và thuốc bảo vệ thực vật (BVTV), kiến trúc tìm kiếm theo từng đoạn văn phẳng bộc lộ ba hạn chế căn bản: (1) dễ đứt mắt xích suy luận khi câu hỏi đòi hỏi liên kết qua nhiều trang tài liệu (Edge et al., 2024); (2) tách rời các con số định lượng (năng suất, thời gian sinh trưởng, liều lượng phân bón) khỏi ngữ cảnh mùa vụ, giai đoạn sinh trưởng và đơn vị vùng miền; và (3) khó phân biệt rành mạch giữa câu hỏi ngoài miền kiến thức, câu hỏi sai tiền đề nông học và thực thể chỉ được nhắc thoáng qua trong bài viết của cây trồng khác.

Bên cạnh hạn chế về cấu trúc dữ liệu, các hệ thống hỏi đáp đời đầu thường dựa vào danh sách từ khóa cứng (*whitelist*) hoặc biểu thức chính quy (*regex*) để phân loại ý định, chặn câu ngoài miền và nhận diện câu trả lời thiếu dữ liệu. Cách làm này giòn vỡ trước biến thể diễn đạt mới, câu không dấu, lỗi gõ Telex và dễ gây bất đối xứng khi bật hoặc tắt mô hình ngôn ngữ cục bộ. Hơn nữa, trong lĩnh vực BVTV tại Việt Nam, việc truy xuất sai hoặc bỏ sót cảnh báo đối với các hoạt chất bị cấm theo Thông tư số 75/2025/TT-BNNMT (Bộ Nông nghiệp và Môi trường, 2025) tiềm ẩn rủi ro thực tiễn đáng kể.

Bốn đóng góp chính của nghiên cứu gồm:
1. **Đồ thị tri thức nông học 6 tầng có dẫn chứng nguyên văn:** Tổ chức 435 bài viết (5.130 đoạn văn) theo hai trục phân cấp song song (phân loại thực vật ICN và nhóm cây trồng canh tác), 14.204 nút dữ kiện đa ngôi gắn trích dẫn nguyên văn theo chuẩn W3C PROV-O (Lebo et al., 2013) và liên kết chuẩn từ vựng AGROVOC (Caracciolo et al., 2013).
2. **Kiến trúc hướng dữ liệu ontology và bộ định tuyến ngữ nghĩa không whitelist:** Tách toàn bộ quy tắc miền ra 7 tệp ontology JSON có phiên bản, kết hợp định tuyến ngữ nghĩa bằng *Multilingual-E5-Small* (Wang et al., 2024) với dải ngưỡng tương đối theo câu trả lời đầu bảng và cơ chế cổng từ chối 2 tầng đối xứng 100% giữa chế độ tắt AI và bật AI.
3. **Hợp đồng phản hồi 8 trạng thái và kiểm soát độ phủ thực thể (`coverage_status`):** Gắn nhãn tường minh `full`, `mention_only` và `stub_empty` trên cả chỉ mục cục bộ và Neo4j AuraDB để ngăn chặn hiện tượng trả lời lạc đề từ các trích dẫn nhắc thoáng, đồng thời giữ toàn bộ cảnh báo pháp lý BVTV theo Thông tư 75/2025/TT-BNNMT.
4. **Đánh giá thực nghiệm đa kênh và tích hợp AI cục bộ trên CPU:** Kiểm chứng minh bạch qua chấm mù độc lập trên bộ *WikiCrop-Benchmark-300 v2.1*, đánh giá niêm phong cổng từ chối v7.0 (`n = 620`), vòng lặp hội tụ hỏi đáp tự do 40 câu trên 12 nhóm và đánh giá mô hình *Qwen3-1.7B* (Yang et al., 2025) chạy CPU 4–6 luồng kèm hậu kiểm số liệu tất định.

---

## 2. PHƯƠNG PHÁP NGHIÊN CỨU

### 2.1 Kiến trúc đồ thị tri thức 6 tầng và chuẩn hóa dữ liệu

Đồ thị tri thức *WikiCrop* được mô hình hóa dưới dạng đồ thị thuộc tính có hướng đa nhãn trên Neo4j theo 6 tầng liên thông:

| Tầng kiến trúc | Loại nút chính | v5.7 | v6.5 | v7.0 | Vai trò chính |
| --- | --- | ---: | ---: | ---: | --- |
| Tầng 1: Ngữ liệu nguồn | Bài viết / Đoạn văn | 422 / 4.932 | 422 / 4.932 | 435 / 5.130 | Toàn văn + vector 384 chiều |
| Tầng 2: Phân loại & nhóm | Phân loại / Nhóm cây | 382 / 13 | — / 13 | 299 / 13 | Xương sống ICN & nhóm cây |
| Tầng 3: Cây & giống cây | Cây / Phân nhóm / Giống | 143 / 220 / 694 | — | 155 / 224 / 693 | Phân biệt giống trùng tên |
| Tầng 4: Khái niệm miền | 12 nhãn nghiệp vụ | 8.003 | — | 8.222 | Tính trạng, môi trường, BVTV |
| Tầng 5: Dữ kiện đa ngôi | Quan sát / Canh tác / Đặc trị | 14.142 | 13.816 | 14.204 | Giữ ngữ cảnh & dẫn chứng |
| Tầng 6: Cụm cộng đồng | Cụm Louvain (Blondel et al., 2008) | 39 | 147 | 281 | Tóm tắt tổng hợp toàn cục |
| **Tổng thực thể / Quan hệ** | | **9.455 / 11.117** | **9.445 / 12.424** | **9.606 / 13.551** | 26 loại quan hệ (v7.0) |

Theo tinh thần quy trình *Extract–Define–Canonicalize* (Zhang & Soh, 2024), toàn bộ quy tắc miền được tách ra **7 tệp ontology JSON có phiên bản** trong `data/ontology/`:
- `vi_normalization_lexicon.json`: chuẩn hóa dấu thanh cũ→mới, lỗi Telex, cụm không dấu và bảo vệ giới từ ASCII.
- `semantic_router_config.json`: prototype cho 8 miền OOD/trong miền, 19 ý định truy vấn và ngưỡng hiệu chuẩn (`tau_lo = 0,78`, `tau_hi = 0,85`, `intent_rel_margin_e5 = 0,025`, `temperature_T = 0,015`).
- `bvtv_regulatory_registry.json`: mã hóa 23 nhóm hoạt chất cấm/rút lưu hành theo Thông tư 75/2025/TT-BNNMT kèm đối sánh `rapidfuzz`.
- `unit_registry.json`: chuẩn hóa đơn vị đo SI/QUDT và giới hạn vật lý; v7.0 nâng ngưỡng sparse từ `0,34 → 0,60` và không ép đơn vị phi-Brix sang `°Brix`, giúp giảm `ocr_temp_suspect` từ 28 xuống còn 7 (khôi phục 21 dữ kiện dinh dưỡng).
- `trait_families.json` (20 họ tính trạng nông học), `botanical_taxonomy_rules.json` (danh pháp ICN) và `agronomic_scales.json` (9 thang đo IRRI SES / Crop Ontology `CO_320`).

Khóa thực thể giữ dấu kết hợp hậu tố SHA-256 4 ký tự tách triệt để *Dừa* (`caytrong:dua`) và *Dứa* (`caytrong:dua_b760`), loại bỏ 672 đoạn mục *Tham khảo* cùng 28 đoạn trang chủ khỏi chỉ mục truy xuất, và gắn thuộc tính `coverage_status` cho 100% thực thể (`full`, `mention_only`, `stub_empty`).

### 2.2 Định tuyến ngữ nghĩa không whitelist, truy xuất lai và hợp đồng 8 trạng thái

Bộ định tuyến `semantic_router.py` thay thế toàn bộ danh sách từ khóa cứng bằng cosine similarity trên vector chuẩn hóa L2 của *Multilingual-E5-Small* (`d = 384`), sử dụng dải ngưỡng tương đối so với ý định đầu bảng:

$$\tau_{\text{eff}}(q) = \max\big(\tau_{\text{base}},\; s_{\max}(q) - \delta_{\text{rel}}\big)$$

với `tau_base = 0,80` và `delta_rel = 0,025`. Cổng từ chối 2 tầng đối xứng 100% giữa `AI=0` và `AI=1`: Tầng 1 phân loại miền trên vector E5-Small (`tau_OOD = 0,85`); Tầng 2 kiểm chứng sự hiện diện và độ phủ `coverage_status` trên đồ thị tri thức. Hợp đồng phản hồi 8 trạng thái (`ResponseStatus`) tách rõ trả lời đầy đủ, thực thể nhắc thoáng, câu ngoài 7 miền phi nông học, câu sai tiền đề và cảnh báo pháp lý BVTV.

### 2.3 Trợ lý AI cục bộ chạy trên CPU và hậu kiểm số liệu

Hệ thống tích hợp *Qwen3-1.7B* lượng tử hóa `Q4_K_M` (1.056,11 MB, vận hành qua `llama.cpp` với chế độ `/no_think`) cho chuẩn hóa câu hỏi tiếng Việt, phân giải ý định biên (`TieBreakerProtocol`: `A | B | BOTH | U | none`) và biên tập tóm tắt ngắn. Mọi con số, khoảng số thập phân, đơn vị đo, mã giống, cực tính phủ định và cảnh báo hoạt chất BVTV cấm đều được khóa qua bộ hậu kiểm tất định.

### 2.4 Dữ liệu kiểm định và giao thức đánh giá

Bốn kênh đánh giá được tách bạch minh bạch:
1. ***WikiCrop-Benchmark-300 v2.1* (bản đối chuẩn v5.4):** 300 câu hỏi từ văn bản gốc trên 231 trang, tách tuyệt đối *dev* (180 câu, 141 trang) và *held-out test* (120 câu, 90 trang), chấm mù độc lập với kiểm định *McNemar* chính xác và *Bootstrap* 95% CI.
2. **Đánh giá mô hình AI cục bộ trên CPU (bản v5.7):** So sánh 6 cấu hình trên 120 câu kiểm tra độc lập và 60 câu đối kháng mới (40 câu cần từ chối).
3. **Đánh giá niêm phong v7.0 (`tests/eval_v7/sealed_eval_report.json`):** `dev` (390), `calibration` (385: 206 ID / 175 OOD / 4 stub) và `sealed_test` (623: 310 ID / 310 OOD / 3 stub), giữ nguyên mã băm SHA-256 `203162a0...` (đo trước 4 vòng vá runtime QA).
4. **Vòng lặp hội tụ hỏi đáp tự do 40 câu (bản v7.0 sau vá runtime):** 40 câu qua 12 nhóm trên E5-Small sống ở cả `AI=0` và `AI=1`.

---

## 3. KẾT QUẢ VÀ THẢO LUẬN

### 3.1 Quy mô đồ thị, kiểm toán cấu trúc và độ phủ thực thể v7.0

Bản đồ thị `wikicrop-run-v7.0` trên Neo4j AuraDB gồm **29.657 nút** và **106.482 cạnh** (0 cạnh bị bỏ qua). Trong 9.606 thực thể thuộc 17 nhãn nghiệp vụ (`TinhTrang`: 2.613, `GiaiDoanSinhTruong`: 1.021, `DieuKienMoiTruong`: 883, ...), phân bố `coverage_status` là: **`full = 660 (6,9%)`**, **`mention_only = 4.689 (48,8%)`**, **`stub_empty = 4.257 (44,3%)`**. Trong 14.204 dữ kiện đa ngôi có `QuanSatTinhTrang`: 9.999, `BuocCanhTac`: 3.854, `HuongDanDacTri`: 351.

| Chỉ số kiểm toán | v6.5 | v6.6.2 | v6.7 | v7.0 (mới nhất) |
| --- | ---: | ---: | ---: | ---: |
| Trang nguồn / Đoạn văn | 422 / 4.932 | 435 / 5.130 | 435 / 5.130 | **435 / 5.130** |
| Thực thể / Dữ kiện đa ngôi | 9.445 / 13.816 | 10.077 / 14.328 | 9.606 / 14.204 | **9.606 / 14.204** |
| Quan hệ kiểm toán / Cộng đồng | 12.424 / 147 | 13.546 / 163 | 13.551 / 282 | **13.551 / 281** |
| Nút / Cạnh live Neo4j AuraDB | 28.763 / 101.373 | 30.134 / 107.721 | 29.658 / 106.536 | **29.657 / 106.482** |
| Lỗi kiểm toán mức P0 / P1 / P2 | — | 965 / 669 / 438 | 0 / 145 / 122 | **0 / 145 / 122** |
| Cờ xung đột (`conflict_flag`) | 297 | 302 | 29 | **29** |
| Nghi lỗi OCR nhiệt độ/Brix | 8 | 8 (28\*) | 7 | **7** |
| Vi phạm SHACL | 0 | 0 | 0 | **0** |
| Gắn nhãn `coverage_status` | Chưa có | Chưa có | Chưa có | **660 / 4.689 / 4.257** |

*\*Trước khi sửa ngưỡng sparse `unit_registry.py` (`0,34 → 0,60`), cờ Stage-1 ghi nhận 28 mục nghi OCR.*

Trên AuraDB live có 17 nút hoạt chất cấm gắn cờ và 229 cạnh `CHUA_HOAT_CHAT` (lưu ý Phụ lục II Thông tư 75/2025/TT-BNNMT quy định 31 hoạt chất cấm, trong khi registry hiện mã hóa 23 nhóm hoạt chất và kho bài viết hiện chứa 17 hoạt chất).

### 3.2 Hiệu quả truy xuất đa bước trên *WikiCrop-Benchmark-300 v2.1*

| Chỉ số đánh giá (`n = 120`) | Thuần vector | Truy xuất lai | Chênh lệch / Kiểm định |
| --- | ---: | ---: | --- |
| Tỷ lệ đạt chung (CI 95%) | 31,67% [23,33; 40,00] | 55,00% [45,83; 63,33] | +23,33 điểm % (`p = 0,000008`) |
| Câu hỏi trong kho (`n = 105`) | 23,81% [15,24; 32,38] | 50,48% [40,95; 59,05] | +26,67 điểm % (`p = 0,000008`) |
| Điểm đúng (1–5): Chung / Trong kho | 2,708 / 2,457 | 3,492 / 3,352 | +0,784 / +0,895 |
| Độ trung thực chứng cứ | 0,4600 | 0,7021 | +0,2421 |
| 1 bước (`n = 35`) / 2 bước (`n = 30`) | 54,29% / 20,00% | 82,86% / 43,33% | +28,57 / +23,33 điểm % |
| 3 bước (`n = 30`) / Toàn cục (`n = 10`) | 0,00% / 0,00% | 36,67% / 0,00% | +36,67 điểm % / +0,400 CL |
| Từ chối đúng (`n = 15`) / Từ chối nhầm (`n = 105`) | 86,67% / 23,81% | 86,67% / 0,00% | Triệt tiêu từ chối nhầm |
| F1 từ chối / F1 cân bằng | 0,4906 / 0,8109 | 0,9286 / 0,9286 | +0,4380 / +0,1177 |

Trên toàn tập 300 câu chấm tất định (ngân sách 1.800 ký tự), truy xuất lai nâng tỷ lệ đạt từ 31,67% lên 46,67% và độ phủ ngữ cảnh từ 40,67% lên 82,33%. Ở mốc `v6.7-ontology` với *Qwen3-1.7B v6.5*, độ phủ ngữ cảnh đạt 90,00% (`1 bước`: 90,53%; `2 bước`: 90,36%; `3 bước`: 88,89%; `toàn cục`: 80,00%; `đối kháng`: 96,67%), F1 từ chối 0,9831, độ trễ `p50 = 2,27 s` (`p95 = 2,93 s`).

### 3.3 Đánh giá an toàn từ chối v7.0, hội tụ hỏi đáp tự do và mô hình AI cục bộ

- **Đánh giá niêm phong v7.0 (`sealed_eval_report.json`):** Tầng 1 (chỉ E5-Small) đạt ID FRR = `0,32%` (1/310) và OOD TRR = `71,94%` (223/310). Cổng 2 tầng đầy đủ đạt **OOD TRR = 83,23%** (258/310; cận OOD 208/236 = `88,14%`, xa OOD 50/74 = `67,57%`), **ID FRR = 0,65%** (2/310, cận trên 95% = `2,02%`), **0 lệch đối xứng `AI=0`/`AI=1`**, `p50 = 735,56 ms`, `p95 = 1.341,49 ms`.
- **Hội tụ hỏi đáp tự do 40 câu (12 nhóm, E5-Small sống):**
  - Vòng 1: `29/40 (72,5%)` | `symmetry_mismatches = 0` | `p50 = 2,05 s` | `p95 = 2,84 s`
  - Vòng 2: `34/40 (85,0%)` | `symmetry_mismatches = 0` | `p50 = 1,82 s` | `p95 = 5,19 s`
  - Vòng 3: `40/40 (100,0%)` | `symmetry_mismatches = 0` | `p50 = 1,67 s` | `p95 = 2,53 s`
  - Vòng 4: **`40/40 (100,0%)`** | `symmetry_mismatches = 0` | `p50 = 1,83 s` | `p95 = 3,48 s`
- **Mô hình AI cục bộ trên CPU (`n = 120` + `60` đối kháng):**

| Hệ thống | Route | Top-k | Hậu kiểm | Mạch lạc | Chuẩn hóa | Định tuyến |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Không dùng AI (tất định) | 0,808 | 0,483 | 0,000 | 1,800 | 2,817 | 3,017 |
| Qwen2.5-0.5B (379 MB) | 0,925 | 0,700 | 0,879 | 1,792 | 2,575 | 4,217 |
| Qwen3-1.7B v1 | 0,908 | 0,625 | 0,738 | 1,800 | 3,058 | 3,975 |
| Qwen3-1.7B v4 | 0,933 | 0,925 | 0,991 | 2,392 | 4,100 | 4,533 |
| **Qwen3-1.7B v6 (đã chọn)** | **0,967** | **0,967** | **1,000** | **2,392** | **4,508** | **4,617** |

Kiểm thử khói trực tiếp GGUF Q4_K_M trên v7.0 (`llama-cli.exe` với ChatML `/no_think`) trả đúng `{"choice":"BOTH"}`, `HAS_THINK_LEAK = False`, `4.279,9 ms`. Bộ kiểm thử tự động đạt **443/443 passed**, 0 lỗi `ruff`, 0 lỗi cú pháp JavaScript.

### 3.4 Triển khai thực tế và hạn chế còn tồn tại

Mã nguồn **WikiCrop v7.0** đã được đẩy lên `origin/main` (bản vá live AuraDB **`e6fa119`**), đồng bộ trực tiếp lên Neo4j AuraDB (`wikicrop-run-v7.0`: 29.657 nút, 106.482 cạnh, 0 vi phạm SHACL) và triển khai trực tuyến trên máy chủ công khai (cổng `:8000`, PID `30752`; `/api/health` trả HTTP `200 OK`, `neo4j_connected = true`, `local_ai.loaded = true` với `llama_cpp` 6 luồng CPU). Kiểm thử 31 câu hỏi mới trực tiếp trên AuraDB live đạt **29/29** câu tất định (0 lỗi HTTP `503` sau khi sửa lỗi `Session closed`, 0 lệch đối xứng `AI=0`/`AI=1`; probe thật `Qwen3-1.7B` chặn đúng `Lúa ST25 tỉa cành` = `FALSE_PREMISE`, còn `bón phân cho củ cây mít` vẫn trả `VALID`). Cả **5/5 phép thử khói trực tuyến `/api/ask`** đều đạt: `năng suất lúa ST25` (`answered`, 19 dữ kiện), `cây vú sữa` và `cây dừa nước` (`mention_only`, 0 dữ kiện), `Viben C` (cảnh báo pháp lý `Benomyl` + `Copper Oxychloride` trong payload), `giá vàng hôm nay` (`out_of_domain`, từ chối 31,0 ms). Tổng bộ kiểm thử tự động đạt **451/451 passed**.

Bốn hạn chế thực tế còn tồn tại: (1) ở mức P1/P2 còn 91 cây phụ thiếu liên kết nhóm cây, 54 cây phụ thiếu phân loại sinh học và 92 đoạn văn xuôi dài chưa trích xuất lại bằng LLM; (2) `bvtv_regulatory_registry.json` mã hóa 23 nhóm hoạt chất (17 hoạt chất xuất hiện trong kho dữ liệu), chưa phủ đủ 31 hoạt chất thuộc Phụ lục II Thông tư 75/2025/TT-BNNMT; (3) tập chấm chuyên gia nông học (KC1: 108 khối và kiểm toán mù 50 mẫu) chưa hoàn tất chấm người độc lập; và (4) kết quả niêm phong v7.0 được đo trước 4 vòng vá runtime QA nên cần đánh giá lại trên tập niêm phong mới.

---

## 4. KẾT LUẬN

Nghiên cứu đã xây dựng và kiểm định thành công hệ thống đồ thị tri thức nông học tiếng Việt **WikiCrop v7.0** kết hợp định tuyến ngữ nghĩa không whitelist, truy xuất lai GraphRAG và trợ lý AI cục bộ chạy trên CPU. Đồ thị `wikicrop-run-v7.0` (29.657 nút, 106.482 cạnh trên Neo4j AuraDB) bảo đảm trích dẫn nguyên văn PROV-O, 0 vi phạm SHACL và 0 lỗi kiểm toán mức P0. Thực nghiệm chứng minh truy xuất lai nâng mạnh hiệu quả suy luận đa bước (+23,33 điểm % chấm mù, 0,00% từ chối nhầm), cổng từ chối 2 tầng đạt đối xứng 100% giữa tắt/bật AI (83,23% TRR / 0,65% FRR) và vòng lặp hỏi đáp tự do 40 câu đạt hội tụ 40/40 với độ trễ trung vị 1,83 giây.

---

## LỜI CẢM TẠ

Nghiên cứu này được thực hiện trong khuôn khổ đề tài khoa học và công nghệ cấp cơ sở mã số **CTCS2025-01-01** (*"Xây dựng nền tảng Bách khoa tri thức mở về giống cây trồng"*) do Trường Đại học Cần Thơ tài trợ. Nhóm tác giả trân trọng cảm ơn các giảng viên và cộng tác viên đã hỗ trợ rà soát dữ liệu cây trồng và kiểm thử giao diện hệ thống.

---

## TÀI LIỆU THAM KHẢO

- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008. https://doi.org/10.1088/1742-5468/2008/10/P10008
- Bộ Nông nghiệp và Môi trường. (2025). *Thông tư số 75/2025/TT-BNNMT ngày 26/12/2025 ban hành Danh mục thuốc bảo vệ thực vật được phép sử dụng và cấm sử dụng tại Việt Nam*. Cục Bảo vệ Thực vật. (Có hiệu lực từ ngày 10/02/2026).
- Caracciolo, C., Stellato, A., Morshed, A., Johannsen, G., Rajbhandari, S., Jaques, Y., & Keizer, J. (2013). The AGROVOC Linked Dataset. *Semantic Web*, 4(3), 341–348. https://doi.org/10.3233/SW-130106
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). From local to global: A Graph RAG approach to query-focused summarization. *arXiv preprint arXiv:2404.16130*. https://arxiv.org/abs/2404.16130
- Lebo, T., Sahoo, S., & McGuinness, D. (2013). *PROV-O: The PROV Ontology*. W3C Recommendation. https://www.w3.org/TR/prov-o/
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 9459–9474. https://arxiv.org/abs/2005.11401
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. *arXiv preprint arXiv:2402.05672*. https://arxiv.org/abs/2402.05672
- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., ... & Qiu, Z. (2025). Qwen3 technical report. *arXiv preprint arXiv:2505.09388*. https://arxiv.org/abs/2505.09388
- Zhang, B., & Soh, H. (2024). Extract, define, canonicalize: An LLM-based framework for knowledge graph construction. *Proceedings of EMNLP 2024*. https://arxiv.org/abs/2404.03868
