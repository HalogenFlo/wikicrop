# Báo cáo Tổng hợp Toàn diện Hệ sinh thái Tài liệu WikiCrop & Agricultural Knowledge Graph / GraphRAG

- **Phạm vi khảo sát:** Toàn bộ **12 tệp gốc** trong [document](file:///c:/Users/Admin/Desktop/wikicrop/document), bao gồm **39 tệp con** giải nén từ [Knowledge graph -20261211T160551Z-1-001.zip](file:///c:/Users/Admin/Desktop/wikicrop/document/Knowledge%20graph%20-20261211T160551Z-1-001.zip), **19 mục mã nguồn/cấu hình** trong [WikiKGExtractor.rar](file:///c:/Users/Admin/Desktop/wikicrop/document/WikiKGExtractor.rar) và toàn bộ lược đồ/thống kê dữ liệu từ [mediawiki_20261027.sql](file:///c:/Users/Admin/Desktop/wikicrop/document/mediawiki_20261027.sql).
- **Phương pháp thực hiện:** Trích xuất trực tiếp toàn văn (PyMuPDF, `python-docx`, `openpyxl`, phân tích luồng SQL và giải nén `zip`/`tar`), đối chiếu chéo số liệu thực chứng giữa mã nguồn, cơ sở dữ liệu, báo cáo đề tài, luận văn, bài báo khoa học và tài liệu tham khảo.
- **Ngày xuất báo cáo:** 13/12/2026
- **Tài liệu đi kèm:** [Ho_so_trich_xuat_tung_file.md](file:///c:/Users/Admin/Desktop/wikicrop/Ho_so_trich_xuat_tung_file.md) (hồ sơ trích xuất riêng biệt cho toàn bộ 12 tệp gốc, 39 tệp trong ZIP, 19 mục trong RAR và cấu trúc SQL) | Thư mục văn bản trích xuất: [extracted_texts](file:///c:/Users/Admin/Desktop/wikicrop/extracted_texts)

---

## 1. Bức tranh Tổng thể & Bản đồ Hệ sinh thái Tài liệu

Kho tài liệu xoay quanh **Chương trình nghiên cứu tại Đại học Cần Thơ (CTU)** (liên kết Trường CNTT&TT, Trung tâm Công nghệ Phần mềm ĐHCT – CUSC, và Trường Nông nghiệp) về xây dựng **Bách khoa tri thức mở giống cây trồng (WikiCrop)** và **Đồ thị tri thức nông nghiệp / GraphRAG**. Toàn bộ 12 tệp gốc phân thành **5 nhóm chức năng**:

```mermaid
flowchart TD
    A["Kho tài liệu WikiCrop (12 tệp gốc)"] --> B["1. Đề tài & Nền tảng WikiCrop"]
    A --> C["2. Đồ thị Tri thức WikiCrop-KG (4 thế hệ)"]
    A --> D["3. Dữ liệu, CSDL & Benchmark"]
    A --> E["4. Mở rộng Video GraphRAG (PRD & URD)"]
    A --> F["5. Tài liệu Tham khảo Học thuật (13 bài)"]

    B --> B1["Báo cáo tổng kết CTCS2025-01-01"]
    B --> B2["CSDL mediawiki_20261027.sql (864 trang)"]
    B --> B3["Phiếu tiếp nhận SV Nguyễn Tiến Phát"]

    C --> C1["Gen 1: Regex XML/TXT + Lightweight NLP"]
    C --> C2["Gen 2: 12 nhãn Cây trồng + Kỹ thuật canh tác"]
    C --> C3["Gen 3: Extension WikiKGExtractor 2.0 (B2207519)"]
    C --> C4["Gen 4: KG + Provenance + GraphRAG (B2113348)"]

    D --> D1["Danh mục 300 giống & backup_current.xml"]
    D --> D2["wikicrop_extracted_kg.json (470 nút / 852 cạnh)"]
    D --> D3["5 bộ Benchmark QA (50 / 100 / 200 câu)"]
```

### Bảng Kiểm kê Toàn bộ 12 Tệp gốc

| # | Tên tệp gốc | Định dạng / Dung lượng | Nội dung chính & Vai trò |
|---|---|---|---|
| 1 | [Bao cao tong ket de tai CTCS2025-01-01-Bao thao 05-11-2026-Final.docx](file:///c:/Users/Admin/Desktop/wikicrop/document/Bao%20cao%20tong%20ket%20de%20tai%20CTCS2025-01-01-Bao%20thao%2005-11-2026-Final.docx) | `.docx` (1,49 MB; 529 đoạn, 17 bảng) | Báo cáo tổng kết đề tài cấp cơ sở `CTCS2025-01-01`: nền tảng WikiCrop, kiến trúc 4 trụ cột, 326 giống (13 nhóm `BT01`–`BT13`), Edge LLM + HITL. |
| 2 | [B2113348-NguyenHuyVu-LuanVan-WikiCrop.pdf](file:///c:/Users/Admin/Desktop/wikicrop/document/B2113348-NguyenHuyVu-LuanVan-WikiCrop.pdf) | `.pdf` (2,47 MB; 55 trang) | Luận văn K47 (12/2026): xây dựng KG Neo4j (806 nút, 2.074 cạnh) có provenance, GraphRAG reranking (`gemini-3.5-flash-lite`), đạt 92,9% (26/28) và 91,7% (11/12). |
| 3 | [B2207519_Mạch Gia Hân_Báo cáo thực tập thực tế.docx](file:///c:/Users/Admin/Desktop/wikicrop/document/B2207519_M%E1%BA%A1ch%20Gia%20H%C3%A2n_B%C3%A1o%20c%C3%A1o%20th%E1%BB%B1c%20t%E1%BA%ADp%20th%E1%BB%B1c%20t%E1%BA%BF.docx) | `.docx` (737 KB; 200 đoạn, 8 bảng) | Báo cáo thực tập CUSC (05–08/2026): chuẩn hóa 247 giống/50 loài, tích hợp 22 đậu nành rau từ PlantDB, phát triển extension `WikiKGExtractor` & WikiLab API. |
| 4 | [Phiếu nhận SV_NguyenTienPhat_B2306569.doc](file:///c:/Users/Admin/Desktop/wikicrop/document/Phi%E1%BA%BFu%20nh%E1%BA%ADn%20SV_NguyenTienPhat_B2306569.doc) | `.doc` (41 KB) | Phiếu tiếp nhận thực tập SV Nguyễn Tiến Phát (`B2306569`, lớp `DI23V7A1`) tại CUSC (18/05–08/08/2026), nhiệm vụ *"Xây dựng đồ thị tri thức cho wikicrop"*. |
| 5 | [Hướng dẫn tích hợp WikiKGExtractor.pdf](file:///c:/Users/Admin/Desktop/wikicrop/document/H%C6%B0%E1%BB%9Bng%20d%E1%BA%ABn%20t%C3%ADch%20h%E1%BB%A3p%20WikiKGExtractor.pdf) | `.pdf` (471 KB; 5 trang) | Hướng dẫn cài đặt, cấu hình `LocalSettings.php`, `GEMINI_API_KEY`, Neo4j Desktop/Aura và khắc phục sự cố cho `WikiKGExtractor` trên XAMPP. |
| 6 | [WikiKGExtractor.rar](file:///c:/Users/Admin/Desktop/wikicrop/document/WikiKGExtractor.rar) | `.rar` (39 KB; 19 mục) | Mã nguồn hoàn chỉnh của MediaWiki extension **WikiKGExtractor 2.0** (PHP + `kg_worker.py` dùng `gemini-2.5-flash` và fallback theo luật). |
| 7 | [mediawiki_20261027.sql](file:///c:/Users/Admin/Desktop/wikicrop/document/mediawiki_20261027.sql) | `.sql` (76,9 MB; 145.214 dòng, 105 bảng) | Bản dump MariaDB `mediawiki_new1` ngày 27/10/2026: 864 trang (425 `ns=0`), 402 bài chuẩn, 1.995 sửa đổi + các bảng AI Notebook/Approval Queue. |
| 8 | [Wikicrop_Benchmark_200_QA_Expert_Review.xlsx](file:///c:/Users/Admin/Desktop/wikicrop/document/Wikicrop_Benchmark_200_QA_Expert_Review.xlsx) | `.xlsx` (18,8 KB; 200 câu) | Bộ benchmark 200 câu (93 1-hop, 48 2-hop, 59 3-hop) + Cypher + Ground Truth cho các nhãn kỹ thuật canh tác (`LamDat`, `BonPhan`, ...), chưa có đánh giá chuyên gia. |
| 9 | [Knowledge graph -20261211T160551Z-1-001.zip](file:///c:/Users/Admin/Desktop/wikicrop/document/Knowledge%20graph%20-20261211T160551Z-1-001.zip) | `.zip` (42,6 MB; 39 tệp) | Kho tổng hợp: các bản thảo & bản cuối bài báo khoa học WikiCrop-KG, PRD & URD v1–v3 Video GraphRAG, mã nguồn pipeline, bộ dữ liệu XML/TXT/JSON/Excel và 10 bài tham khảo. |
| 10 | [#19 - GraphRAG - Từ văn bản tới Knowledge Graph.pdf](file:///c:/Users/Admin/Desktop/wikicrop/document/%2319%20-%20GraphRAG%20-%20Tu%CC%9B%CC%80%20va%CC%86n%20ba%CC%89n%20to%CC%9B%CC%81i%20Knowledge%20Graph.pdf) | `.pdf` (1,84 MB; 27 trang) | Hướng dẫn thực hành Microsoft GraphRAG v3.1.1 trên văn bản tiếng Việt (`deepseek-v4-flash` + `BAAI/bge-m3` + RRF). |
| 11 | [1-s2.0-S0168169925005022-main.pdf](file:///c:/Users/Admin/Desktop/wikicrop/document/1-s2.0-S0168169925005022-main.pdf) | `.pdf` (1,89 MB; 13 trang) | Bài tổng quan *Computers and Electronics in Agriculture* (2025) về xu hướng KG & LLM tương hỗ (`KG-LLM-Mcom`) trong nông nghiệp. |
| 12 | [BUILDING A KNOWLEDGE GRAPH ON NEO4J TO SUPPORT KNOWLEDGE RETRIEVAL FOR DATABASE COURSE.pdf](file:///c:/Users/Admin/Desktop/wikicrop/document/BUILDING%20A%20KNOWLEDGE%20GRAPH%20ON%20NEO4J%20TO%20SUPPORT%20KNOWLEDGE%20RETRIEVAL%20FOR%20DATABASE%20COURSE.pdf) | `.pdf` (990 KB; 9 trang) | Bài báo *TNU-JST* (2026) của Lương Trần Hy Hiến và cs. về KG Neo4j + Bi-MM tiếng Việt không dùng LLM (F1 = 92%, ~150 ms). |

---

## 2. Phân tích Chi tiết Nhóm 1: Đề tài Nền tảng WikiCrop & Cơ sở dữ liệu

### 2.1 Báo cáo Tổng kết Đề tài `CTCS2025-01-01`
- **Tên đề tài:** *Xây dựng nền tảng Bách khoa tri thức mở về giống cây trồng* (Đề tài con 1 thuộc chương trình tổng thể về Hệ tri thức & Tư vấn cộng đồng cho ĐBSCL).
- **Nhóm thực hiện:** TS. Trương Xuân Việt (Chủ nhiệm, CUSC/CNTT&TT), TS. Nguyễn Hữu Hòa, TS. Lưu Tiến Đạo, PGS.TS. Huỳnh Kỳ (Trường Nông nghiệp), ThS. Trần Thị Minh Thảo. Thời gian: 08/2025–10/2026 (có gia hạn; cập nhật dữ liệu 24/10/2026).
- **Kiến trúc 4 trụ cột & công nghệ:**
  1. **Giao diện người dùng (Web Portal):** Tra cứu, tìm kiếm ngữ nghĩa, biên tập nội dung (`https://wikicrop.ctu.edu.vn` / `:8080`, bản thử nghiệm `https://wikicrop.lab.io.vn/`).
  2. **MediaWiki Core + Keycloak:** Quản lý trang, lịch sử chỉnh sửa, xác thực tập trung SSO qua **Keycloak**.
  3. **WikiLab (JupyterLab):** Môi trường khai phá dữ liệu bằng Python/R, hỗ trợ cả LLM cục bộ và đám mây.
  4. **PlantDB:** Cơ sở dữ liệu cây trồng chuyên sâu tới cấp **Giống/Thứ (`Variety/Cultivar`)**, giải quyết hạn chế của Wikipedia vốn chỉ dừng ở cấp Loài.
- **Mô hình dữ liệu & Pipeline tự động:**
  - Kiến trúc tách biệt Dữ liệu–Bản mẫu (*Decoupled Data-Template*): lớp dữ liệu giữ cặp khóa-giá trị trong `{{Infobox_Crop}}`, `{{InfoPlant1}}`, `{{InfoCropPlant}}`.
  - Pipeline AI thu thập & bóc tách 3 lớp: BeautifulSoup + MediaWiki API (kết nối qua **MCP – Model Context Protocol**) $\rightarrow$ Edge GenAI Agent cục bộ chạy **`Qwen2.5-7B-Instruct` qua Ollama** $\rightarrow$ **LangChain** (`PromptTemplate`, `PydanticOutputParser`, `ChatOllama`) ép giải mã theo lược đồ **`CropWikiSchema` (Pydantic)**.
  - **Cơ chế kiểm duyệt 2 tầng (Human-in-the-Loop – HITL):** Tầng 1 (`Pending Revision / Staging Queue`) giữ bản nháp từ cộng đồng/AI; Tầng 2 (`Approved Revision`) cho phép Hội đồng chuyên gia so sánh trực quan bằng **Side-by-side Diff Viewer** (30 giây–1 phút/bài) trước khi `Approve & Sync`. Báo cáo ghi nhận quy trình HITL + GenAI giúp tăng tốc mở rộng cơ sở tri thức **15–20 lần** so với biên tập thủ công.
- **Quy mô dữ liệu & Sản phẩm:**
  - **326 giống cây trồng** (mốc 24/10/2026) tổ chức theo **13 nhóm phân loại (`BT01`–`BT13`)** kết hợp thực vật học và nông học: Ngũ cốc `BT01` (100 trong văn bản / 99 dòng bảng Phụ lục I: Lúa 84–85, Ngô 15), Cây họ đậu `BT03` (35), Cây dầu ăn `BT04` (22), Cây dầu không ăn được `BT05` (1), Thức ăn gia súc `BT07` (4), Cây lấy đường `BT08` (Mía 17), Cây củ `BT09` (31), Dược liệu `BT11` (5), Hương liệu `BT12` (13), Cây ăn quả nhiệt đới `BT13` (104); các nhóm `BT02` (Kê), `BT06` (Lấy sợi), `BT10` (Kích thích) hiện có 0 giống. *(Lưu ý: tổng số liệu ghi trong mô tả 13 nhóm là 332, còn bảng Phụ lục I đánh số 326 giống).*
  - **Sản phẩm khoa học:** 01 bài báo đăng/chấp nhận đăng trên *Tạp chí Khoa học Đại học Cần Thơ* (2026), nền tảng WikiCrop + WikiLab + ứng dụng di động, 01 bản tin, 01 báo cáo tóm tắt, 01 video clip.

### 2.2 Hiện trạng Cơ sở dữ liệu [mediawiki_20261027.sql](file:///c:/Users/Admin/Desktop/wikicrop/document/mediawiki_20261027.sql)
Phân tích trực tiếp tệp dump SQL (`mediawiki_new1`, tạo ngày 27/10/2026 trên MariaDB 10.4.32, **105 bảng**, **145.214 dòng**) cho thấy:
- **Thống kê `site_stats`:** **864 trang** (`425` trang nội dung `ns=0`, `391` tệp/ảnh `ns=6`, `41` trang thể loại `ns=14`, `6` template `ns=10`, `1` project, `1` MediaWiki msg), **402 bài viết tốt**, **1.995 lượt chỉnh sửa**, **21 người dùng** (3 người dùng hoạt động), **390 ảnh** (`image`).
- **Hệ thống bảng mở rộng tùy biến ngoài chuẩn MediaWiki:**
  - **Kiểm duyệt & Tích hợp:** `approve_queue` (1.172 bản ghi, trạng thái `approved`, gắn người duyệt như `Ltdao4`), `plantdb_map` (24 ánh xạ trang WikiCrop – PlantDB), `nongnghiep40_resources` (8 tài nguyên YouTube Nông nghiệp 4.0).
  - **Phân hệ Notebook/AI Soạn bài tích hợp (kiểu NotebookLM nội bộ):** `notebooks` (3 sổ tay: `st25`, `Các giống lúa tại Việt Nam`, `Đất khỏe và Cây trồng khỏe`), `sources` (5 nguồn PDF/YouTube/URL), `source_chunks` (1.604 đoạn văn bản), `templates` (2 dàn ý), `articles` (2 bài tổng hợp), `citations` (13 trích dẫn `[1]..`), `mindmap`, `llm_configs`.

### 2.3 Thực tập CUSC 2026 (Mạch Gia Hân & Nguyễn Tiến Phát)
- **Mạch Gia Hân (`B2207519`, 18/05–08/08/2026, hướng dẫn: TS. Trương Xuân Việt, TS. Lưu Tiến Đạo):** Chuẩn hóa **247 giống thuộc 50 loài** trên WikiCrop; tích hợp **22 giống đậu nành rau** từ PlantDB; xây dựng extension **`WikiKGExtractor`** và **WikiLab API** tự động xuất bảng so sánh giống ghi ngược lại trang WikiCrop; chạy thử trên cây **Lúa** thu thập **84 trang giống** $\rightarrow$ sinh **109 nút & 263 cạnh** trên Neo4j.
- **Nguyễn Tiến Phát (`B2306569`, 18/05–08/08/2026, hướng dẫn: TS. Trương Xuân Việt):** Phiếu tiếp nhận thực tập tại CUSC với nhiệm vụ *"Xây dựng đồ thị tri thức cho wikicrop"*.

---

## 3. Phân tích Chuyên sâu Nhóm 2: Sự Tiến hóa của 4 Thế hệ WikiCrop-KG & GraphRAG

Qua đối chiếu toàn bộ mã nguồn (`ipynb`, `.py`, `WikiKGExtractor.rar`), bài báo khoa học và luận văn, có thể xác định **4 thế hệ kiến trúc** phát triển nối tiếp và bổ sung lẫn nhau:

| Tiêu chí | Thế hệ 1: Baseline Regex & Lightweight NLP | Thế hệ 2: Dual-Pillar 12 nhãn (Bài báo & `live_wikicrop_to_neo4j.py`) | Thế hệ 3: MediaWiki Extension `WikiKGExtractor 2.0` (`B2207519`) | Thế hệ 4: Provenance KG + GraphRAG Reranking (`B2113348`, 12/2026) |
|---|---|---|---|---|
| **Nguồn đại diện** | `extract_wikicrop_kg.ipynb`, `wikicrop_extracted_kg.json`, `huong_dan_ky_thuat_kg_wikimedia-v6.pdf`, `bai_bao_khoa_hoc_wikicrop_kg.pdf` | `live_wikicrop_to_neo4j.py`, Drafts `(1)`–`(6)`, `bai_bao_khoa_hoc_wikicrop_kg.docx`, `en_final` | `WikiKGExtractor.rar` (`SpecialWikiKGExtractor.php`, `kg_worker.py`), `Hướng dẫn tích hợp` | `B2113348-NguyenHuyVu-LuanVan-WikiCrop.pdf` (`kg_worker_2_5_0/2_6_0.py`) |
| **Cách trích xuất** | Regex trên `{{InfoPlant1}}`/`{{InfoCropPlant}}` hoặc 2-pass `Underthesea/PyVi` + `Bi-MM` (0 dùng LLM) | `dumpBackup.php` cron `02:00 AM` + Regex 6 mục kỹ thuật canh tác + Smart Prefix Matching + lọc nhiễu 2 tầng + Quality Gates (`en_final`) | Trực tiếp từ trang Wiki thông qua `LocalWikiExtractor.php` $\rightarrow$ `kg_worker.py` (**Gemini `gemini-2.5-flash`**, fallback theo luật) | Đọc MariaDB -> trích xuất tất định hai nhánh (Infobox + Regex) gắn **`supporting_span` & `span_hash`** -> hàng đợi HITL `staged_pending_hitl` |
| **Ontology (Nút / Quan hệ)** | 7 nhãn VN (`GiongCay`, `LoaiCay`, `SauBenh`, `ThuocBVTV`, `DiaDanh`, `HoThucVat`, `TacGiaDonVi`) hoặc 4 nhãn (`CayTrong`, `SauBenh`, `ThuocBVTV`, `TrieuChung`) | **12 nhãn VN**: 6 nhãn Cây trồng/Sâu bệnh/Thuốc + **6 nhãn Kỹ thuật** (`ThoiVu`, `LamDat`, `BonPhan`, `QuanLyNuoc`, `XuLyRaHoa`, `ThuHoach`) | **3 nhãn EN chuẩn hóa**: `Crop` (gộp taxonomy), `Variety` (`+ :<Crop>Variety`, `crossbred_from`), `Pest`; **4 quan hệ**: `HAS_VARIETY`, `RESISTANT_TO`, `SUSCEPTIBLE_TO`, `AFFECTED_BY` | **9+ nhãn EN**: `Taxonomy` (Family, Genus), `Crop`, `Species`, `Ancestor`, `Subgroup`, `Variety` (`has_own_page`), `Region`, `Breeder`, `Pest`; **14 quan hệ** + thuộc tính PROV-DM |
| **Quy mô đồ thị** | **470 nút / 852 cạnh** (`wikicrop_extracted_kg.json`) hoặc **70 nút / 150 cạnh** (bài báo VN nhẹ) | Draft 5: 365/554; Drafts 1–4,6: 385/610; Bản cuối: **1.085 nút / 1.660 cạnh** | Chạy theo từng loài (thử nghiệm Lúa: **84 giống -> 109 nút / 263 cạnh**) | Toàn kho 412 bài dev (52 nhóm cây): **806 nút / 2.074 cạnh**, 0 nút cô lập, 1 thành phần liên thông |
| **Tích hợp & Hỏi đáp** | Script offline / FastAPI Cypher tĩnh | FastAPI + MediaWiki `WikiCropGraph` (`Vis-Network.js`) | Nút `Special:WikiKGExtractor` + tự ghi bảng wikitext (`WikiTablePublisher.php`) + đẩy Neo4j Desktop/Aura | `ArticleGraphPanel`, `Special:WikiKGGraph`, `Special:WikiKGReview`, `WikiChatbot` (`CurrentEvidenceGate` + Cypher 9 lớp + **Gemini `gemini-3.5-flash-lite`** rerank + trích dẫn `?oldid=`) |
| **Kết quả đánh giá** | Bài báo nhẹ (50 câu): **F1 = 92,0%** (1-hop 97%, 2-hop 91%, 3-hop 81%), ~150 ms | 100 câu: **F1 = 96,0%** (3-hop 83%); 200 câu (`en_final`): Bảng 3 ghi **F1 = 92,0%** (P=94,2%, R=89,8%) vs BM25 57,0% *(Abstract ghi 96,0%)* | Kiểm thử chịu lỗi (mất API, timeout, lỗi Neo4j) và chạy thực nghiệm trên cây Lúa | Extraction (10 bài lúa *held-out*): **P=0,8739, R=0,5359, F1=0,6644**. Hỏi đáp: **26/28 (92,9%)** & **11/12 (91,7%)**, từ chối an toàn **100%**, vượt **+64–67 điểm %** so với Text-RAG BM25; E2E **13/13** trích dẫn đúng `?oldid=` |

### Điểm sáng kỹ thuật từ Thế hệ 3 (`WikiKGExtractor 2.0`) và Thế hệ 4 (Luận văn `B2113348`)
1. **`WikiKGExtractor 2.0`** giải quyết bài toán vận hành thực tế trong MediaWiki: không cần xuất dump ngoài, kiểm tra quyền MediaWiki, xuất đồng bộ 7 tệp đầu ra (`raw_data.txt`, `raw_data.json`, `graph_data_raw.json`, `graph_nodes_edges.json`, `neo4j_import.cypher`, `mediawiki_bang_thuoc_tinh_cay_trong.txt`, `kg_summary.json`) và tự động cập nhật bảng so sánh giống vào giữa cặp marker `<!-- WIKIKG:COMPARISON_TABLE:START/END -->`.
2. **Luận văn `B2113348`** nâng chuẩn khoa học và độ tin cậy lên mức tái lập được (*reproducible*):
   - Khẳng định hạn chế nghiêm trọng của Text-RAG BM25 trên câu hỏi đa bước và lọc định lượng (chỉ đạt **25,0%–28,6%**, tỷ lệ từ chối an toàn **0%–16,7%**), trong khi truy vấn Cypher trực tiếp 9 lớp trên Neo4j (kết hợp tách riêng 4 cấp `Taxonomy/Crop/Species/Variety`, không làm tròn khoảng số và điểm ưu tiên độ đặc hiệu 3 mức) đạt **92,9%** và **91,7%**.
   - Thay vì dùng LLM trích xuất/sinh tự do dễ ảo giác, hệ thống chỉ dùng `gemini-3.5-flash-lite` (`temperature=0`) để **sắp xếp lại danh sách `claim_ids`** đã truy xuất hợp lệ (kèm kiểm tra song ánh `validate_llm_order` và fallback tất định nếu quá thời gian 10 giây), sau đó lắp câu trả lời bằng template kèm liên kết phiên bản `?oldid=`.

---

## 4. Phân tích Nhóm 3: Dữ liệu, Danh mục Cây trồng & Các bộ Benchmark QA

### 4.1 Dữ liệu Wiki & Danh mục Cây trồng
- [backup_current.xml](file:///c:/Users/Admin/Desktop/wikicrop/document/Knowledge%20graph%20-20261211T160551Z-1-001.zip) & `wikicrop_content_20260926.txt`: Chứa **456 trang/revisions** (`backup_current.xml`) và **27.690 dòng / 1,66 MB văn bản** (`wikicrop_content_20260926.txt`, chuyển đổi qua `xml2txt.ipynb`), là đầu vào trực tiếp tạo ra `wikicrop_extracted_kg.json` (**470 nút, 852 cạnh**).
- `Danh mục 300 giống cây trồng - Đầy đủ.xlsx` & `danh_muc_cay_trong.md` (chuyển đổi qua `xlsx2md.ipynb` để nạp NotebookLM): Gồm 3 sheet (`Danh mục giống cây`: 14 nhóm BT, 47 dòng loài, 295 dòng giống; `Thông tin loài`: 201 dòng; `Thông tin giống & Canh tác`: 277 dòng). Lưu ý có ghi nhận người chỉnh sửa/chuẩn hóa dữ liệu như `Phạm Minh Bảo`.

### 4.2 Đối chiếu 5 Bộ Benchmark QA trong Kho Tài liệu
Kiểm tra trực tiếp tất cả các tệp Excel/TXT benchmark cho thấy có **2 dòng bộ câu hỏi song song** (cả hai bộ *Expert Review* hiện **chưa có chữ ký/điền đánh giá của chuyên gia**):

| Tệp Benchmark | Nguồn | Tổng câu | Phân bố Hop | Phạm vi / Trọng tâm |
|---|---|---|---|---|
| `wikicrop_benchmark_50_questions.xlsx` | Trong ZIP | 50 | 20 / 20 / 10 | Giống, Loài, Họ, Địa danh, Sâu bệnh (thế hệ đầu) |
| `wikicrop_benchmark_100_questions.xlsx` | Trong ZIP | 100 | 40 / 40 / 20 | Mở rộng từ bộ 50 câu (thêm Thuốc BVTV, đối chiếu bài báo Draft 1–4, 6) |
| `wikicrop_benchmark_200_questions_combined.xlsx` | Trong ZIP | 200 | **90 / 68 / 42** | Hợp nhất 200 câu về `GiongCay`, `LoaiCay`, `HoThucVat`, `DiaDanh`, `SauBenh`, `ThuocBVTV` |
| `wikicrop_benchmark_200_questions_expert_review.xlsx` | Trong ZIP | 200 | **90 / 68 / 42** | Bản thẩm định chuyên gia của bộ combined trên (2 cột ĐÚNG / CẦN SỬA hiện trống) |
| `wikicrop_200_qa.txt` | Trong ZIP | 200 | *(1.006 dòng)* | Định dạng Markdown/TXT dùng để nạp huấn luyện/tra cứu trên **Google NotebookLM** |
| [Wikicrop_Benchmark_200_QA_Expert_Review.xlsx](file:///c:/Users/Admin/Desktop/wikicrop/document/Wikicrop_Benchmark_200_QA_Expert_Review.xlsx) | Thư mục gốc | 200 *(106 câu duy nhất)* | **93 / 48 / 59** | **Bộ khác biệt**: tập trung truy vấn nhãn **Kỹ thuật canh tác** (`LamDat`, `BonPhan`, ...), 2 cột chuyên gia hiện trống |

---

## 5. Phân tích Nhóm 4: Luồng Mở rộng GraphRAG cho Video Nông nghiệp (PRD & URD v1–v3)

Song song với WikiCrop từ văn bản wiki, các tệp đặc tả trong file ZIP (`PRD-GraphRAG-Agriculture.md` và `user-requirements-graphrag.docx` v1, v2, v3) định hình một **nhánh mở rộng đa phương tiện** từ **video khuyến nông YouTube tiếng Việt**:

- **Bài toán & Cơ chế cốt lõi:** Thu thập bản chép lời (transcript) từ playlist/kênh YouTube nông nghiệp (`scrapetube`, `youtube-transcript-api`), cắt đoạn **45 giây** gắn liên kết thời gian chính xác (`timestamp_url` dạng `&t=...s`), khử trùng lặp 2 tầng bằng Neo4j APOC (`apoc.text.clean` + `AGRICULTURE_SYNONYM_MAP` + `apoc.refactor.mergeNodes`), giao diện **Streamlit** (`st.video` phát ngay tại giây chứa bằng chứng) và đánh giá qua **Ragas** (`Faithfulness`, `Answer Relevance`, `Context Precision`, `Context Recall`).
- **Tiến hóa Kiến trúc từ URD v1 $\rightarrow$ v2 $\rightarrow$ v3:**
  1. **URD v1 (`22/10/2026`):** Dùng `OpenAI gpt-4o` + `text-embedding-3-small` + `GraphCypherQAChain`; mục tiêu `< 3,5 giây`, Faithfulness $\ge 0,85$, quy mô `> 100.000` thực thể. Hạn chế: tốn chi phí token khi xử lý hàng trăm video.
  2. **URD v2 (`2026`):** Chuyển hướng hoàn toàn sang **`PhoBERT-NER` (`vinai/phobert-base-v2`) chạy On-Premise** để gán nhãn thực thể với **0 đồng chi phí token**, kết hợp bộ máy truy vấn lai (*Template Cypher* `< 0,5 giây` làm chính + *GraphRAG* khi cần).
  3. **URD v3 (`2026`):** Hợp nhất toàn diện bối cảnh v1 và kiến trúc `PhoBERT-NER` (BIO tagging) + APOC của v2; tách rõ SLA **`< 0,5 giây`** (Template Cypher) và **`< 3 giây`** (GraphRAG), cam kết **0% Hallucination** và trích dẫn timestamp 100%.
- **`PRD-GraphRAG-Agriculture.md`:** Nâng tầm đặc tả sản phẩm bằng cách bổ sung **Hàng đợi kiểm duyệt Video Seed (`Seed Data Strategy`)**, **15 loại thực thể & 19 loại quan hệ**, và **ánh xạ sang các Ontology chuẩn quốc tế** gồm **AGROVOC**, **Crop Ontology**, **Plant Ontology** và **FoodOn**.

---

## 6. Tổng hợp Nhóm 5: 13 Tài liệu Tham khảo Học thuật & Kinh nghiệm Chuyển giao

| Nhóm | Tài liệu tiêu biểu | Đóng góp & Bài học rút ra cho WikiCrop |
|---|---|---|
| **Tổng quan & Chuẩn quốc tế về Nông nghiệp** | • `1-s2.0-S0168169925005022` (*Comp. Electron. Agric.* 2025)<br>• `fpls-16-1696872` (*Crop GraphRAG*, *Front. Plant Sci.* 2026)<br>• `2502.19507v2` (*Wheat Datahub*, 17,16M triples)<br>• `agronomy-14-01903-v3` (*Agronomy* 2024)<br>• `2403.11920v2` (*BDAKG* 2024, 382k triples) | • Khung lý thuyết `KG-LLM-Mcom` (KG và LLM hỗ trợ hai chiều).<br>• *Crop GraphRAG*: định tuyến động **Local Query** / **Global Query** với ngưỡng cắt tỉa `θ=3` (loại 76% nhiễu, F1 đạt **88,0%**, Acc **89,4%**).<br>• Thiết kế ontology nông nghiệp chuẩn FAIR: tách biệt **TBox / Reference ABox / Observation ABox**, tách *Disease* vs *Pathogen*, liên kết `CropOntology` & `Wikidata`, mô hình vòng đời canh tác 4 pha giúp tăng F1 trích xuất từ `0,5347` lên `0,7567`. |
| **Nền tảng GraphRAG & KGR** | • `2404.16130v2` (Microsoft GraphRAG, Edge et al. 2025)<br>• `#19 - GraphRAG` (Hoàng Duy Hưng, Microsoft GraphRAG v3.1.1)<br>• `jsan-11-00078-v2` (Survey KGR, 2022) | • Thuật toán Leiden phân cụm + tóm tắt cộng đồng map-reduce giúp giảm **>97% token ngữ cảnh** và thắng Vector RAG **72–83%** về độ toàn diện.<br>• Khi dùng trên ngữ liệu tiếng Việt, kết hợp **`Graph + RRF`** giúp cải thiện `Recall@5` (`0,8205` vs `0,7532`), nhưng bắt buộc kiểm duyệt thủ công triple do LLM sinh ra. |
| **KG & Trợ lý ảo tiếng Việt (trong & ngoài CTU)** | • `2024.08.07.606195v1` (*VieMedKG*, 41,5k nút)<br>• `TNU-JST 2026` (Database KG Neo4j + Bi-MM)<br>• `B2207519` (Mạch Gia Hân – CICTBot Quy chế)<br>• `B2207538` (Nguyễn Nhựt Linh – CICTBot CTĐT)<br>• `B2207546` (Trần Thị Hồng Ngọc – ORCHGRAPH-RAG) | • *VieMedKG*: KG-RAG tăng điểm BLEU **7,19x–11,19x** so với zero-shot.<br>• *Database KG*: Bi-MM đạt F1 **92%** trong **150 ms** nhưng vướng 50% lỗi từ điển cứng $\rightarrow$ lý do cần GraphRAG.<br>• 3 khóa luận CTU 04/2026 cung cấp kinh nghiệm thực chiến tại trường: **`GTE-multilingual-base`** đạt `Recall@5 = 0,9722` vượt xa `BGE-M3` (`0,3890`) và `PhoBERT` (`0,6694`) trên dữ liệu song ngữ Việt–Anh; cảnh báo lỗi chậm (2–3 phút/câu ở `B2207538`) nếu lạm dụng nhiều bước LLM tuần tự, qua đó lý giải vì sao kiến trúc rerank 1-lần ở `B2113348` ưu việt hơn về độ trễ và độ tin cậy. |

---

## 7. Kiểm toán Rủi ro, Mâu thuẫn Số liệu & Khoảng trống Cần xử lý

Quá trình đối chiếu chéo toàn bộ tệp phát hiện **5 điểm không nhất quán hoặc khoảng trống kỹ thuật quan trọng**:

1. **Mâu thuẫn số liệu thực nghiệm trong nhóm bản thảo `bai_bao_khoa_hoc_wikicrop_kg`:**
   - Bản `en_final` và `bai_bao_khoa_hoc_wikicrop_kg.docx` nêu **F1 = 96,0%** trong phần *Abstract*, nhưng trong *Bảng 3* và *Kết luận* lại ghi **P = 94,2%, R = 89,8%, F1 = 92,0%** (là kết quả từ bản thảo Draft 5 chạy trên bộ 50 câu).
   - Các bản thảo từ Draft 1–3, 5–6 và `en_final` vẫn giữ tên đồng tác giả giả định (`Nguyen Van A, Tran Thi B`), chỉ riêng Draft 4 (`_4_.docx`) ghi đầy đủ nhóm tác giả thực (`Lưu Tiến Đạo, Trương Xuân Việt, Nguyễn Hữu Hòa, Nguyễn Đỗ Châu Giang, Huỳnh Quang Nghi`).
2. **Chưa thống nhất một Ontology duy nhất giữa các phân hệ:**
   - Hiện tồn tại song song ít nhất 4 schema khác nhau: (a) 7 nhãn VN cũ (`wikicrop_extracted_kg.json`), (b) 12 nhãn VN kèm 6 nhãn kỹ thuật canh tác (`live_wikicrop_to_neo4j.py`), (c) 3 nhãn EN tối giản (`WikiKGExtractor 2.0`), và (d) 9+ nhãn EN kèm PROV-DM (`B2113348`), chưa kể schema 15 nhãn chuẩn AGROVOC ở PRD Video GraphRAG.
3. **Khoảng trống về thẩm định chuyên gia & bộ dữ liệu chuẩn:**
   - Cả hai tệp Excel 200 câu dành cho chuyên gia (`Wikicrop_Benchmark_200_QA_Expert_Review.xlsx` ở gốc và `wikicrop_benchmark_200_questions_expert_review.xlsx` trong ZIP) đều **chưa có cột thẩm định được điền**, đồng thời cấu trúc câu hỏi hai tệp khác nhau (kỹ thuật canh tác vs giống/sâu bệnh). Bên cạnh đó, `Wikicrop_Benchmark_200_QA_Expert_Review.xlsx` có 200 dòng nhưng chỉ có **106 câu hỏi duy nhất** (có trùng lặp câu hỏi giữa các dòng).
   - Luận văn `B2113348` chỉ đánh giá trích xuất tự động trên 10 bài **Lúa** (nhãn vàng do AI agent độc lập tạo) và bản release trong MariaDB mới ở mốc **4 cây trồng** (696 claims) dù Neo4j đã nạp đủ **52 nhóm cây** (806 nút).
4. **Rủi ro bảo mật cấu hình mẫu:**
   - Một số script/hướng dẫn mẫu (`live_wikicrop_to_neo4j.py`, `seed_data.py` trong tài liệu v6) có gán mật khẩu mặc định dạng demo (`agri_password_123`). `WikiKGExtractor 2.0` đã khắc phục bằng `getenv('GEMINI_API_KEY')` và `getenv('NEO4J_PASSWORD')`, cần duy trì chuẩn biến môi trường này trên toàn bộ hệ thống triển khai thật.
5. **Khác biệt thống kê số lượng giống theo từng mốc thời gian:**
   - `247 giống / 50 loài` (thực tập `B2207519`, 08/2026) $\rightarrow$ `295 dòng giống` (`Danh mục 300 giống`) $\rightarrow$ `326 giống / 13 nhóm BT` (Báo cáo tổng kết, 24/10/2026) $\rightarrow$ `326 trang giống riêng + 98 giống bố mẹ = 424 nút Variety` (Luận văn `B2113348` từ dump `27/10/2026`). Sự tăng tiến này hợp lý theo thời gian nhưng cần ghi rõ mốc snapshot khi công bố bài báo.

---

## 8. Đề xuất Hướng hành động Tiếp theo

1. **Hiệu chỉnh bài báo khoa học trước khi nộp (`en_final` & bản tiếng Việt):** Đồng bộ nhất quán số liệu thực nghiệm giữa *Abstract* và *Bảng kết quả* (92,0% vs 96,0% trên bộ 200 câu), cập nhật đúng danh sách tác giả như Draft 4, và cân nhắc tích hợp bằng chứng mạnh từ luận văn `B2113348` (92,9% trên tập 28 câu & 91,7% trên tập 12 câu với cơ chế rerank + trích dẫn `?oldid=`).
2. **Chuẩn hóa Ontology thống nhất (Unified WikiCrop Ontology):** Lấy kiến trúc 9+ nhãn có PROV-DM của `B2113348` làm lõi (bảo toàn `supporting_span`, `revision_id`), bổ sung các lớp Kỹ thuật canh tác (`ThoiVu`, `LamDat`, `BonPhan`, `QuanLyNuoc`, `XuLyRaHoa`, `ThuHoach`) và chuẩn bị ánh xạ sang **AGROVOC / Crop Ontology** theo định hướng của `PRD-GraphRAG-Agriculture.md`.
3. **Hoàn tất vòng thẩm định chuyên gia Nông nghiệp:** Mời chuyên gia Trường Nông nghiệp rà soát và điền xác nhận cho bộ `Benchmark 200 QA` (sau khi loại bỏ câu trùng trong `Wikicrop_Benchmark_200_QA_Expert_Review.xlsx`) cũng như rà soát hàng đợi `staged_pending_hitl` ngoài phạm vi 4 cây trồng đầu tiên.
4. **Kết nối `WikiKGExtractor 2.0` + GraphRAG Chatbot vào sản phẩm thực tế:** Giữ ưu thế trích xuất trực tiếp trong MediaWiki + xuất bảng wikitext của `WikiKGExtractor 2.0`, nâng cấp worker để ghi kèm `supporting_span` và `revision_id` thay vì ghi `"Chưa rõ"` cứng, rồi nối với tầng truy vấn Cypher + Gemini reranker + trích dẫn `?oldid=`.
