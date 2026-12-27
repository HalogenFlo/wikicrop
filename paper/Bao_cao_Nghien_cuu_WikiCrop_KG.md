# XÂY DỰNG ĐỒ THỊ TRI THỨC NÔNG HỌC TIẾNG VIỆT WIKICROP KẾT HỢP ĐỊNH TUYẾN NGỮ NGHĨA KHÔNG WHITELIST, TRUY XUẤT LAI VÀ MÔ HÌNH NGÔN NGỮ CỤC BỘ

*Building WikiCrop: A provenance-grounded Vietnamese agricultural knowledge graph with zero-whitelist semantic routing, hybrid retrieval, and a CPU-local language model*

**Lưu Tiến Đạo¹, Nguyễn Tiến Phát¹, Trương Xuân Việt¹,², Nguyễn Đỗ Châu Giang³ và Nguyễn Hữu Hòa¹\***  
¹ *Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ, Việt Nam*  
² *Trung tâm Công nghệ Phần mềm, Đại học Cần Thơ, Việt Nam*  
³ *Trường Nông nghiệp, Đại học Cần Thơ, Việt Nam*  
*\*Tác giả liên hệ (Corresponding author): nhhoa@ctu.edu.vn*

*(Bản thảo định dạng theo chuẩn Tạp chí Khoa học Đại học Cần Thơ — Phần A: Khoa học Tự nhiên, Công nghệ và Môi trường)*

---

## TÓM TẮT

Các hệ thống hỏi đáp dựa trên truy xuất đoạn văn phẳng gặp nhiều hạn chế khi xử lý dữ liệu cây trồng tiếng Việt do làm đứt mạch suy luận qua nhiều bài viết, tách rời số liệu định lượng khỏi ngữ cảnh sinh trưởng và dễ nhầm lẫn giữa câu hỏi ngoài phạm vi với câu hỏi thiếu dữ liệu. Nghiên cứu này đề xuất **WikiCrop v7.0**, một đồ thị tri thức nông học 6 tầng trên Neo4j gắn trích dẫn nguyên văn theo chuẩn W3C PROV-O, kết hợp bộ định tuyến ngữ nghĩa không danh sách từ khóa cứng (*zero-whitelist*) dựa trên không gian nhúng đa ngữ *Multilingual-E5-Small* (`d = 384`) khử hiệu ứng co cụm cosine (*anisotropy*) bằng phép chiếu trực giao *R2 Refined Renormalization*, hợp đồng phản hồi 8 trạng thái tách bạch mức độ phủ thực thể (`full`, `mention_only`, `stub_empty`), kiểm soát pháp lý thuốc bảo vệ thực vật theo Thông tư 75/2025/TT-BNNMT và mô hình AI cục bộ *Qwen3-1.7B* lượng tử hóa `Q4_K_M` chạy trực tiếp trên CPU. Phiên bản đồ thị `wikicrop-run-v7.0` bao gồm 435 bài viết (5.130 đoạn văn), 9.651 thực thể thuộc 17 nhãn nghiệp vụ, 14.204 dữ kiện đa ngôi, 13.765 quan hệ thuộc 26 loại (`PCR = 100,00%`) và 241 cộng đồng Louvain (trên Neo4j AuraDB gồm 29.662 nút và 106.885 cạnh), đạt 0 vi phạm SHACL, 0 lỗi kiểm toán mức P0, đủ dữ liệu trên toàn bộ 13 nhóm cây trồng (gồm *Rau màu* với 16 cây), 0 phân nhóm giống mồ côi, mã hóa đầy đủ 3 trạng thái pháp lý của Thông tư 75/2025/TT-BNNMT (31 hoạt chất cấm Phụ lục II, 2 hoạt chất chuyển tiếp, 16 hoạt chất rút đăng ký) và giảm số quan sát nghi lỗi OCR nhiệt độ từ 28 xuống còn 7. Trên bộ chuẩn *WikiCrop-Benchmark-300 v2.1* chấm mù độc lập (`n = 120` tách trang, 8 luồng *gpt-6-luna*), truy xuất lai nâng tỷ lệ đạt từ 35,00% lên **60,00%** (trong kho 54,29% so với 28,57%; *McNemar* 35 thắng – 5 thua, `p = 1,0×10⁻⁶`), giải đúng 63,33% câu 2 bước (nhóm sâu bệnh–thuốc đạt 90,91%) và 30,00% câu 3 bước (so với 16,67% và 3,33%), chặn đúng 100,00% câu hỏi bẫy (15/15) và đưa tỷ lệ từ chối nhầm từ 26,67% về 0,00% (`F1 = 1,0000`). Trên bộ 300 câu quy tắc cố định, truy xuất lai đạt **86,67%** độ phủ ngữ cảnh (`held_out_120`: 92,50%) và **52,33%** đạt câu trả lời; truy xuất thống nhất `UnifiedRetrievalEngine` (sau sửa `dedicated_page_id` 393/393) đạt **95,00%** độ phủ ngữ cảnh và **63,67%** đạt đơn vị đáp án. Trên đánh giá niêm phong v7.0 (`n = 620`, đối xứng 100% giữa chế độ tắt và bật AI cục bộ), cổng từ chối 2 tầng đạt 83,23% TRR ngoài miền ở FRR trong miền 0,65% (2/310); khi đánh giá lại chỉ đọc hậu vá R2 và kiểm toán 6 tầng (ngưỡng hiệu chuẩn từ `calibration.jsonl`: `0,86 / 0,005`), FRR giảm tuyệt đối về **0,00%** (0/310, cận trên 95% là 0,96%), chặn cận OOD đạt **72,03%** (170/236), xa OOD đạt **56,76%** (42/74) và tổng OOD TRR đạt **68,39%** (212/310, `p50 = 808,01 ms`, `p95 = 1.505,13 ms`). Vòng lặp hội tụ hỏi đáp tự do 40 câu đạt 40/40, kiểm thử mở rộng 50 câu trực tiếp trên AuraDB sống đạt 50/50, kiểm chứng sống 76/76 lượt (38 câu × `AI=0`/`AI=1`, bao gồm phát hiện sai tiền đề T48 ở `AI=1`) và toàn bộ **549/549** kiểm thử tự động đều đạt yêu cầu.

**Từ khóa:** *Đồ thị tri thức nông học, định tuyến ngữ nghĩa, GraphRAG, hỏi đáp tiếng Việt, mô hình AI cục bộ, PROV-O.*

## ABSTRACT

Flat passage-based Retrieval-Augmented Generation (RAG) frequently breaks multi-page reasoning chains, detaches quantitative measurements from agronomic context, and conflates out-of-domain queries with sparse entities in Vietnamese crop corpora. This paper presents **WikiCrop v7.0**, a six-tier Neo4j agricultural knowledge graph grounded with verbatim W3C PROV-O citations, coupled with a zero-whitelist semantic router powered by *Multilingual-E5-Small* (`d = 384`) with training-free *R2 Refined Renormalization* anisotropy correction, an eight-state response contract distinguishing entity coverage (`full`, `mention_only`, `stub_empty`), pesticide regulatory safety aligned with Circular 75/2025/TT-BNNMT, and a CPU-local Q4_K_M *Qwen3-1.7B* model. The `wikicrop-run-v7.0` graph covers 435 articles (5,130 text units), 9,651 entities across 17 domain labels, 14,204 reified N-ary facts, 13,765 verified relationships across 26 types (`PCR = 100.00%`), and 241 Louvain communities (29,662 nodes and 106,885 edges on Neo4j AuraDB), passing SHACL with zero violations, zero P0 audit issues, all 13 canonical crop groups populated (including *Rau màu* with 16 vegetable crops), zero orphan variety subgroups, full three-tier Circular 75/2025/TT-BNNMT pesticide encoding (31 Annex II prohibited, 2 transitional, 16 withdrawn), and reducing suspected OCR temperature anomalies from 28 to 7. Under blind cross-model evaluation on the page-disjoint *WikiCrop-Benchmark-300 v2.1* test set (`n = 120`, 8 parallel *gpt-6-luna* judges), hybrid GraphRAG raises pass rate from 35.00% to **60.00%** (in-corpus 54.29% vs. 28.57%; McNemar 35 wins – 5 losses, `p = 1.0×10⁻⁶`), raises two-hop accuracy from 16.67% to 63.33% (pest-treatment 90.91%) and three-hop accuracy from 3.33% to 30.00%, achieves 100.00% adversarial refusal (15/15), and eliminates false refusals (26.67% → 0.00%, `F1 = 1.0000`). On the 300-item deterministic suite, hybrid retrieval achieves **86.67%** context coverage and **52.33%** answer pass rate, while `UnifiedRetrievalEngine` reaches **95.00%** context coverage and **63.67%** unit pass rate. On the sealed v7.0 evaluation (`n = 620`, zero AI=0/AI=1 refusal mismatches), the two-layer gate achieves 83.23% out-of-domain true refusal rate at 0.65% in-domain false refusal rate (2/310); in a read-only post-patch R2 and six-tier audit re-evaluation (calibration-selected thresholds `0.86/0.005`), FRR drops to **0.00%** (0/310, 95% upper bound 0.96%), near-OOD TRR reaches **72.03%** (170/236), far-OOD TRR reaches **56.76%** (42/74), and overall OOD TRR reaches **68.39%** (212/310, median latency `808.01 ms`, p95 `1,505.13 ms`). The system achieves 40/40 on the free-form QA loop, 50/50 on an expanded live AuraDB test suite, 76/76 on live retrieval and knowledge-graph diagram verification (38 queries × `AI=0`/`AI=1`, including false-premise rejection of T48 at `AI=1`), and **549/549** passing automated tests.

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

Đồ thị tri thức *WikiCrop* được mô hình hóa dưới dạng đồ thị thuộc tính có hướng đa nhãn trên Neo4j theo 6 tầng liên thông với **hai trục phân cấp song song** gặp nhau tại nút *Cây trồng*: (i) trục phân loại sinh học ICN gồm `348` nút thuộc `12` bậc (`Giới [2] → Ngành [1] → Lớp [1] → Bộ [21] → Họ [31] / Phân họ [4] / Tông [9] / Phân tông [1] → Chi [68] / Phân chi [2] → Loài [160] → Dưới loài [46]`) tuân thủ danh pháp Latin, trong khi tên tiếng Việt lưu ở `aliases`; và (ii) trục nhóm canh tác nông học (`Nhóm cây [13] → Cây trồng [156] → Phân nhóm giống [224] → Giống cây [687]`).

![Hình 0: Kiến trúc tổng thể và cấu trúc phân cấp 6 tầng của WikiCrop v7.0](figures/fig0_v7_system_architecture.png)

| Tầng kiến trúc | Loại nút chính | v5.7 | v6.5 | v7.0 | Vai trò chính |
| --- | --- | ---: | ---: | ---: | --- |
| Tầng 1: Ngữ liệu nguồn | Bài viết / Đoạn văn | 422 / 4.932 | 422 / 4.932 | 435 / 5.130 | Toàn văn + vector 384 chiều |
| Tầng 2: Phân loại & nhóm | Phân loại / Nhóm cây | 382 / 13 | — / 13 | 348 / 13 | Xương sống ICN & 13 nhóm cây |
| Tầng 3: Cây & giống cây | Cây / Phân nhóm / Giống | 143 / 220 / 694 | — | 156 / 224 / 687 | Phân biệt giống trùng tên |
| Tầng 4: Khái niệm miền | 12 nhãn nghiệp vụ | 8.003 | — | 8.223 | Tính trạng, môi trường, BVTV |
| Tầng 5: Dữ kiện đa ngôi | Quan sát / Canh tác / Đặc trị | 14.142 | 13.816 | 14.204 | Giữ ngữ cảnh & dẫn chứng |
| Tầng 6: Cụm cộng đồng | Cụm Louvain (Blondel et al., 2008) | 39 | 147 | 265 | Tóm tắt tổng hợp toàn cục |
| **Tổng thực thể / Quan hệ** | | **9.455 / 11.117** | **9.445 / 12.424** | **9.651 / 13.765** | 26 loại quan hệ (PCR 100%) |

Theo tinh thần quy trình *Extract–Define–Canonicalize* (Zhang & Soh, 2024), toàn bộ quy tắc miền được tách ra **7 tệp ontology JSON có phiên bản** trong `data/ontology/`:
- `vi_normalization_lexicon.json`: chuẩn hóa dấu thanh cũ→mới, lỗi Telex, cụm không dấu và bảo vệ giới từ ASCII.
- `semantic_router_config.json`: prototype cho 8 miền OOD/trong miền, 19 ý định truy vấn và ngưỡng hiệu chuẩn (`tau_lo = 0,78`, `tau_hi = 0,85`, `intent_rel_margin_e5 = 0,025`, `temperature_T = 0,015`).
- `bvtv_regulatory_registry.json`: mã hóa đầy đủ 3 trạng thái pháp lý theo Thông tư 75/2025/TT-BNNMT (31 hoạt chất cấm Phụ lục II, 2 hoạt chất chuyển tiếp *Carbosulfan*/*Benfuracarb*, 16 hoạt chất rút đăng ký) kèm đối sánh `rapidfuzz`.
- `unit_registry.json`: chuẩn hóa đơn vị đo SI/QUDT và giới hạn vật lý; v7.0 nâng ngưỡng sparse từ `0,34 → 0,60` và không ép đơn vị phi-Brix sang `°Brix`, giúp giảm `ocr_temp_suspect` từ 28 xuống còn 7 (khôi phục 21 dữ kiện dinh dưỡng).
- `trait_families.json` (20 họ tính trạng nông học), `botanical_taxonomy_rules.json` (danh pháp ICN) và `agronomic_scales.json` (9 thang đo IRRI SES / Crop Ontology `CO_320`).

Khóa thực thể giữ dấu kết hợp hậu tố SHA-256 4 ký tự tách triệt để *Dừa* (`caytrong:dua`) và *Dứa* (`caytrong:dua_b760`), loại bỏ 672 đoạn mục *Tham khảo* cùng 28 đoạn trang chủ khỏi chỉ mục truy xuất, và gắn thuộc tính `coverage_status` cho 100% thực thể (`full`, `mention_only`, `stub_empty`).

### 2.2 Định tuyến ngữ nghĩa không whitelist, khử anisotropy và cô lập đồ thị con

Bộ định tuyến `semantic_router.py` thay thế toàn bộ danh sách từ khóa cứng bằng cosine similarity trên vector chuẩn hóa L2 của *Multilingual-E5-Small* (`d = 384`). Do đặc trưng huấn luyện InfoNCE nhiệt độ thấp gây hiện tượng co cụm cosine (*anisotropy*, $\|\boldsymbol{\mu}\| \approx 0,90$) và bộ tách từ XLM-RoBERTa phân biệt chữ hoa/thường, hệ thống chuẩn hóa đồng nhất Unicode `NFC → casefold() → NFC` cho cả truy vấn lẫn prototype, sau đó áp dụng phép chiếu trực giao **R2 Refined Renormalization** không cần huấn luyện (Ren et al., 2026) theo hướng trung bình đơn vị $\hat{\boldsymbol{\mu}} = \boldsymbol{\mu}/\|\boldsymbol{\mu}\|_2$:

$$\mathbf{e}'_{\text{R2}} = \frac{\mathbf{e} - (\mathbf{e} \cdot \hat{\boldsymbol{\mu}})\hat{\boldsymbol{\mu}}}{\|\mathbf{e} - (\mathbf{e} \cdot \hat{\boldsymbol{\mu}})\hat{\boldsymbol{\mu}}\|_2}$$

Trên không gian R2, hệ thống áp dụng trung bình `top-2` prototype với dải ngưỡng tương đối so với câu trả lời đầu bảng:

$$\tau_{\text{eff}}(q) = \max\big(\tau_{\text{base}},\; s_{\max}(q) - \delta_{\text{rel}}\big)$$

với các ngưỡng hiệu chuẩn: `trait_groups` (`0,18`, ngưỡng phụ `0,13`, `delta_rel = 0,13`), `relation_groups` (`0,28 / 0,11`), và `query_intents` (`0,33 / 0,17`); tầng OOD thô (`ood_domains["raw"]`) được tách riêng để không làm tăng từ chối nhầm. Ở tầng truy vấn đồ thị, truy vấn Cypher 5 live (`COUNT { (b)--() } <= 35` kèm bộ chặn nhãn trung gian chung) và bộ lọc API bắt buộc giữ bất biến **ego-subgraph 1 bước** cho thực thể trọng tâm, ngăn rò rỉ cạnh 2 bước qua các nút bậc cao chung. Cổng từ chối 2 tầng đối xứng 100% giữa `AI=0` và `AI=1`, kết hợp hợp đồng phản hồi 8 trạng thái (`ResponseStatus`). Ở tầng trình bày web, đồ thị SVG lưỡng phân cỡ lớn (`maxRows > 18`) chuyển sang bố cục vòng tròn đồng tâm phân cụm (~tỷ lệ 1:1) hỗ trợ phóng to/thu nhỏ và kéo thả.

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

Bản đồ thị `wikicrop-run-v7.0` trên Neo4j AuraDB gồm **29.662 nút** và **106.885 cạnh** (0 cạnh bị bỏ qua). Trong 9.651 thực thể thuộc 17 nhãn nghiệp vụ (`TinhTrang`: 2.613, `GiaiDoanSinhTruong`: 1.021, `DieuKienMoiTruong`: 883, ...), phân bố `coverage_status` là: **`full = 655 (6,8%)`**, **`mention_only = 4.739 (49,1%)`**, **`stub_empty = 4.257 (44,1%)`**. Trong 14.204 dữ kiện đa ngôi có `QuanSatTinhTrang`: 9.999, `BuocCanhTac`: 3.854, `HuongDanDacTri`: 351.

| Chỉ số kiểm toán | v6.5 | v6.6.2 | v6.7 | v7.0 (mới nhất) |
| --- | ---: | ---: | ---: | ---: |
| Trang nguồn / Đoạn văn | 422 / 4.932 | 435 / 5.130 | 435 / 5.130 | **435 / 5.130** |
| Thực thể / Dữ kiện đa ngôi | 9.445 / 13.816 | 10.077 / 14.328 | 9.606 / 14.204 | **9.651 / 14.204** |
| Quan hệ kiểm toán / Cộng đồng | 12.424 / 147 | 13.546 / 163 | 13.551 / 282 | **13.765 / 241** |
| Nút / Cạnh live Neo4j AuraDB | 28.763 / 101.373 | 30.134 / 107.721 | 29.658 / 106.536 | **29.662 / 106.885** |
| Lỗi kiểm toán mức P0 / P1 / P2 | — | 965 / 669 / 438 | 0 / 145 / 122 | **0 / 36 / 121** |
| Cờ xung đột (`conflict_flag`) | 297 | 302 | 29 | **29** |
| Nghi lỗi OCR nhiệt độ/Brix | 8 | 8 (28\*) | 7 | **7** |
| Vi phạm SHACL | 0 | 0 | 0 | **0** |
| Gắn nhãn `coverage_status` | Chưa có | Chưa có | Chưa có | **655 / 4.739 / 4.257** |

*\*Trước khi sửa ngưỡng sparse `unit_registry.py` (`0,34 → 0,60`), cờ Stage-1 ghi nhận 28 mục nghi OCR.*

Trên AuraDB live có 17 nút hoạt chất cảnh báo gắn cờ và 230 cạnh `CHUA_HOAT_CHAT` (gồm *Captan*); `bvtv_regulatory_registry.json` v2 đã mã hóa đầy đủ cả 3 trạng thái pháp lý Thông tư 75/2025/TT-BNNMT (31 cấm Phụ lục II, 2 chuyển tiếp, 16 rút đăng ký).

![Hình 1: Cấu trúc đồ thị WikiCrop-KG v7.0](figures/fig1_v7_graph_coverage.png)

### 3.2 Hiệu quả truy xuất đa bước trên *WikiCrop-Benchmark-300 v2.1*

| Chỉ số đánh giá (120 câu hỏi, chấm mù *gpt-6-luna*) | Thuần vector | Truy xuất lai | Chênh lệch / Kiểm định |
| --- | ---: | ---: | --- |
| Tỷ lệ đạt chung | 35,00% | **60,00%** | +25,00 điểm % (`p = 1,0×10⁻⁶`) |
| Câu hỏi trong kho | 28,57% | **54,29%** | +25,71 điểm % (`p = 7,0×10⁻⁶`) |
| Điểm đúng (1–5): Chung / Trong kho | 2,942 / 2,743 | **3,900 / 3,743** | +0,958 / +1,000 |
| Độ trung thực chứng cứ | 0,5017 | **0,7729** | +0,2712 |
| 1 bước / 2 bước | 68,57% / 16,67% | **82,86% / 63,33%** | +14,29 / +46,66 điểm % |
| 3 bước / Toàn cục | 3,33% / 0,00% | **30,00%** / 0,00% | +26,67 điểm % / +0,500 điểm đúng |
| Tỷ lệ chặn đúng câu hỏi bẫy | 80,00% | **100,00%** | +20,00 điểm % |
| F1 từ chối / F1 cân bằng | 0,4364 / 0,7652 | **1,0000 / 1,0000** | +0,5636 / +0,2348 |

Trên toàn tập 300 câu chấm tất định (bộ ghép trích dẫn ngoại tuyến giới hạn 1.800 ký tự, có 44/120 câu lai tập kiểm tra chạm trần độ dài), truy xuất lai sau đợt kiểm toán vá 13 lỗi lệch schema `v5.4 ↔ v6.0/v7.0` (`F-01`–`F-13`) nâng tỷ lệ đạt từ 29,00% lên **52,33%** (`local`: 51,67%), độ phủ đơn vị đáp án từ 42,00% lên **72,44%**, giảm tỷ lệ câu thiếu căn cứ còn **1,60%** (thuần vector: 2,68%) và nâng độ phủ ngữ cảnh từ 40,00% lên **86,67%** (`local`: 80,67%; `held_out_120`: 92,50%; cộng đồng Louvain đóng góp thêm **+6,00 điểm %**, nâng nhóm toàn cục từ 30,00% lên 70,00%), đạt tỷ lệ chặn đúng câu hỏi bẫy **96,67%** (29/30), **0,00%** từ chối nhầm (`F1 = 0,9831`), **100,00%** mã trích dẫn hợp lệ và **99,94%** khớp nguyên văn câu trích. Ở bộ kiểm chứng hội tụ toàn hệ thống kèm *Qwen3-1.7B v6.5* (`eval_v70_convergence.json`, `751,63 s`, `--workers 4 --slm-pool-size 2`), độ phủ ngữ cảnh đạt **95,00%** (`1 bước`: **93,68%**; `2 bước`: **98,80%**; `3 bước`: **97,22%**; `đối kháng`: **96,67%**; `toàn cục`: **75,00%**), tỷ lệ đạt đơn vị **63,67%**, F1 từ chối **0,9831** (TRR `29/30 = 96,67%`, FRR `0,00%`). Trên các tập độc lập bổ sung: `unseen_ood_v60` (`n = 38`) đạt TRR **97,37%** (`37/38`, `F1 = 0,9867`); `unseen_60` (`n = 60`) đạt TRR **87,50%** / FRR **0,00%** (`F1 = 0,9333`); `p4_ui` (`18` probes) đạt **16/16** nút trung tâm chính xác (100%), `0` cạnh treo, `0` nút mồ côi và `3/3` cảnh báo hoạt chất cấm.

![Hình 2: Đánh giá truy xuất và cổng từ chối an toàn](figures/fig2_v7_retrieval_benchmark.png)

### 3.3 Đánh giá an toàn từ chối v7.0, hội tụ hỏi đáp tự do và mô hình AI cục bộ

- **Đánh giá niêm phong v7.0 (`sealed_eval_report.json`, ngưỡng LTT `0,85 / 0,0`):** Tầng 1 (chỉ E5-Small) đạt ID FRR = `0,32%` (1/310) và OOD TRR = `71,94%` (223/310). Cổng 2 tầng đầy đủ đạt **OOD TRR = 83,23%** (258/310; cận OOD 208/236 = `88,14%`, xa OOD 50/74 = `67,57%`), **ID FRR = 0,65%** (2/310, cận trên 95% = `2,02%`), **0 lệch đối xứng `AI=0`/`AI=1`**, `p50 = 735,56 ms`, `p95 = 1.341,49 ms`.
- **Đánh giá chỉ đọc hậu vá R2 & kiểm toán 6 tầng (`eval_v70_postpatch_620.json`, ngưỡng tối ưu từ `calibration.jsonl`: `0,86 / 0,005`, `520,09 s` không tranh chấp CPU):** Không chỉnh lại trên tập test và giữ nguyên mã băm tệp niêm phong gốc (`203162a0...`). Tầng 1 đạt **ID FRR = 0,00% (0/310)**, OOD TRR = `53,87%` (`167/310`, cận OOD `60,59%`, xa OOD `32,43%`). Đầy đủ 2 tầng đạt **ID FRR = 0,00% (0/310, cận trên 95% = 0,96%)**, **cận OOD TRR = 72,03% (170/236, +11,44 điểm % so với bước 1)**, tổng **OOD TRR = 68,39% (212/310)**, xa OOD TRR = `56,76%` (`42/74`), **0 lệch đối xứng `AI=0`/`AI=1`**, **`p50 = 808,01 ms`**, **`p95 = 1.505,13 ms`**.
- **Hội tụ hỏi đáp tự do 40 câu (12 nhóm, E5-Small sống):**
  - Vòng 1: `29/40 (72,5%)` | `symmetry_mismatches = 0` | `p50 = 2,05 s` | `p95 = 2,84 s`
  - Vòng 2: `34/40 (85,0%)` | `symmetry_mismatches = 0` | `p50 = 1,82 s` | `p95 = 5,19 s`
  - Vòng 3: `40/40 (100,0%)` | `symmetry_mismatches = 0` | `p50 = 1,67 s` | `p95 = 2,53 s`
  - Vòng 4: `40/40 (100,0%)` | `symmetry_mismatches = 0` | `p50 = 1,83 s` | `p95 = 3,48 s`
  - Vòng 5 (hồi quy sau vá AuraDB): **`40/40 (100,0%)`** | `symmetry_mismatches = 0` | `p50 = 2,54 s` | `p95 = 5,64 s`

![Hình 3: Tiến trình hội tụ kiểm thử hỏi đáp tự do 40 câu](figures/fig3_v7_qa_convergence.png)

- **Kiểm chứng sống sau bản sửa 4 tầng:** Bộ mở rộng **50/50** câu trên Neo4j AuraDB sống (`p50 = 3,93 s`, `p95 = 6,47 s`, 0 lỗi HTTP 503); **20/20** truy vấn cục bộ R2 (`so sánh chất lượng của các loại lúa`: đủ **84/84 giống lúa** cả `AI=0` và `AI=1`; `cây bông`/`bông vải`: đúng **62 cạnh trực tiếp**, 0 rò rỉ cải mù tạt; `cây vú sữa`: `mention_only` nhãn `(bao gồm)` có dấu); và **10/10** truy vấn danh mục hệ thống (`tên các loại cây trồng trong hệ thống`: **12 nhóm cây**, `67` liên kết cây, `717` liên kết giống, không trộn lẫn *Chuối hột* với họ *Lamiaceae* của *Bạc hà*).
- **Mô hình AI cục bộ trên CPU (`n = 120` + `60` đối kháng):**

| Hệ thống | Route | Top-k | Hậu kiểm | Mạch lạc | Chuẩn hóa | Định tuyến |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Không dùng AI (tất định) | 0,808 | 0,483 | 0,000 | 1,800 | 2,817 | 3,017 |
| Qwen2.5-0.5B (379 MB) | 0,925 | 0,700 | 0,879 | 1,792 | 2,575 | 4,217 |
| Qwen3-1.7B v1 | 0,908 | 0,625 | 0,738 | 1,800 | 3,058 | 3,975 |
| Qwen3-1.7B v4 | 0,933 | 0,925 | 0,991 | 2,392 | 4,100 | 4,533 |
| **Qwen3-1.7B v6 (đã chọn)** | **0,967** | **0,967** | **1,000** | **2,392** | **4,508** | **4,617** |

- **Kiểm chứng sống 6 tầng (38 câu × `AI=0`/`AI=1` = 76 lượt):** Đạt **76/76** cả về chất lượng truy xuất lẫn sơ đồ tri thức (phát hiện tiền đề sai `T48` ở `AI=1`, cảnh báo 3 trạng thái cho *Captan*, *Carbosulfan* đến `2028-02-10` và *Paraquat*, giải nghĩa *độ bền gel cấp 1* trên *Lúa CK92*, đủ `84/84` giống lúa trên sơ đồ chất lượng, đủ 13 nhóm gồm *Rau màu*).
- **Bộ kiểm thử tự động:** đạt **549/549 passed**, 0 lỗi `ruff`, 0 lỗi cú pháp JavaScript.

### 3.4 Triển khai thực tế và hạn chế còn tồn tại

Mã nguồn **WikiCrop v7.0** đã đồng bộ bản kiểm toán 6 tầng lên Neo4j AuraDB (`wikicrop-run-v7.0`: 29.662 nút, 106.885 cạnh, `PCR = 100,00%`, 0 vi phạm SHACL, 0 lỗi P0) và kiểm chứng trực tiếp trên máy chủ cục bộ (`http://127.0.0.1:8000`; `/api/health` HTTP `200 OK`, `neo4j_connected = true`, `local_ai.loaded = true` với `llama_cpp` 6 luồng CPU). Tổng bộ kiểm thử tự động đạt **549/549 passed**.

Bốn hạn chế thực tế còn tồn tại: (1) ở mức P1/P2 còn 20 thực thể ngoài nhóm cây canh tác chuẩn (cỏ dại, loài xâm hại, cây gỗ lâm nghiệp, cây cảnh/cao su) và 16 thực thể ngoại biên không ép vào 13 nhóm nông nghiệp, cùng 91 đoạn văn xuôi dài chưa trích xuất lại bằng LLM; (2) tập chấm chuyên gia nông học (KC1: 108 khối và kiểm toán mù 50 mẫu) chưa hoàn tất chấm người độc lập; (3) ngưỡng hiệu chuẩn `0,86 / 0,005` đã triệt tiêu từ chối nhầm (`0,00%`) và nâng *cận OOD* lên `72,03%`, nhưng nhóm *xa OOD* (`56,76%`) cần tách riêng cổng lọc cho truy vấn đời sống có điểm E5 < 0,86; và (4) bộ thẩm định tiền đề cục bộ *Qwen3-1.7B v6.5* vẫn trả `VALID` trên một số câu bẫy rất tinh vi như *"bón phân cho củ cây mít"*.

---

## 4. KẾT LUẬN

Nghiên cứu đã thiết kế, xây dựng và đánh giá thành công hệ thống đồ thị tri thức nông học tiếng Việt **WikiCrop-KG** trên nền tảng dữ liệu WikiCrop. Bốn đóng góp cốt lõi gồm: (1) lược đồ đồ thị sáu tầng trên Neo4j kết nối song song trục phân loại thực vật học với trục nông học và bảo toàn câu trích nguyên văn theo chuẩn PROV-O; (2) cơ chế truy xuất lai GraphRAG kết hợp định tuyến ngữ nghĩa không whitelist, phép chiếu R2, cô lập đồ thị con và cổng kiểm tra hai bước giúp giải quyết hiệu quả truy vấn suy luận nhiều bước và hạn chế từ chối nhầm; (3) bộ quy tắc pháp lý thuốc BVTV tách biệt thành tệp cấu hình độc lập theo ba mức kiểm soát của Thông tư số 75/2025/TT-BNNMT; và (4) mô hình ngôn ngữ cỡ nhỏ chạy cục bộ trên CPU đi kèm khóa kiểm tra số liệu và nguồn trích dẫn. Nhờ vận hành ổn định trên CPU không cần GPU chuyên dụng, hệ thống phù hợp cho giảng dạy, nghiên cứu và khuyến nông tại Đồng bằng sông Cửu Long; hướng phát triển tiếp theo tập trung tách riêng ngưỡng lọc cho câu hỏi đời sống xa ngoài miền, bổ sung trích xuất đoạn văn bản dài và nhóm thực vật ngoại biên, và thực hiện thẩm định thực tế bởi hội đồng chuyên gia nông nghiệp.

---

## LỜI CẢM TẠ

Nghiên cứu này được tài trợ bởi **Đại học Cần Thơ**, mã số: **CTCS2025-01-02**. Nhóm tác giả trân trọng cảm ơn nhóm phát triển nền tảng bách khoa tri thức WikiCrop, các giảng viên và cộng tác viên đã hỗ trợ rà soát dữ liệu cây trồng, kiểm thử giao diện hệ thống và đóng góp ý kiến chuyên môn cho nghiên cứu.

---

## TÀI LIỆU THAM KHẢO

- Blondel, V. D., Guillaume, J.-L., Lambiotte, R., & Lefebvre, E. (2008). Fast unfolding of communities in large networks. *Journal of Statistical Mechanics: Theory and Experiment*, 2008(10), P10008. https://doi.org/10.1088/1742-5468/2008/10/P10008
- Bộ Nông nghiệp và Môi trường. (2025). *Thông tư số 75/2025/TT-BNNMT ngày 26/12/2025 ban hành Danh mục thuốc bảo vệ thực vật được phép sử dụng và cấm sử dụng tại Việt Nam*. Cục Bảo vệ Thực vật. (Có hiệu lực từ ngày 10/02/2026).
- Caracciolo, C., Stellato, A., Morshed, A., Johannsen, G., Rajbhandari, S., Jaques, Y., & Keizer, J. (2013). The AGROVOC Linked Dataset. *Semantic Web*, 4(3), 341–348. https://doi.org/10.3233/SW-130106
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). From local to global: A Graph RAG approach to query-focused summarization. *arXiv preprint arXiv:2404.16130*. https://arxiv.org/abs/2404.16130
- Lebo, T., Sahoo, S., & McGuinness, D. (2013). *PROV-O: The PROV Ontology*. W3C Recommendation. https://www.w3.org/TR/prov-o/
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., ... & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 9459–9474. https://arxiv.org/abs/2005.11401
- Ren, X., Sun, Y., & Liang, H. (2026). Correcting mean bias in text embeddings: A refined renormalization with training-free improvements on MMTEB. *arXiv preprint arXiv:2511.11041*. https://arxiv.org/abs/2511.11041
- Wang, L., Yang, N., Huang, X., Yang, L., Majumder, R., & Wei, F. (2024). Multilingual E5 text embeddings: A technical report. *arXiv preprint arXiv:2402.05672*. https://arxiv.org/abs/2402.05672
- Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., ... & Qiu, Z. (2025). Qwen3 technical report. *arXiv preprint arXiv:2505.09388*. https://arxiv.org/abs/2505.09388
- Zhang, B., & Soh, H. (2024). Extract, define, canonicalize: An LLM-based framework for knowledge graph construction. *Proceedings of EMNLP 2024*. https://arxiv.org/abs/2404.03868
