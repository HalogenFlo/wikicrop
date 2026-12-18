# Đặc tả Web App Hỏi đáp & Dẫn chứng Tài liệu Gốc (WikiCrop-KG + Neo4j)

Tài liệu đặc tả cho hệ thống Web App kết nối trực tiếp cơ sở dữ liệu đồ thị **Neo4j** (AuraDB hoặc cục bộ), trả lời câu hỏi nông học tiếng Việt theo kiến trúc **WikiCrop-KG GraphRAG**, hiển thị phần **Trích xuất từ tài liệu gốc (dẫn chứng trả lời)** với đoạn trích nguyên văn từ Wikipedia cây trồng, hỗ trợ tra cứu thực thể trực tiếp trên Neo4j, và sẵn sàng triển khai độc lập lên máy chủ Linux tại `/home/sv/wikicrop` (cổng `8000`).

## 1. Yêu cầu chức năng (`REQ-WEB-*`)

- **`REQ-WEB-01` (Hỏi đáp GraphRAG kết nối trực tiếp Neo4j — `POST /api/ask`)**:
  - `AC-WEB-01a`: Nhận JSON `{ "query": string, "mode": "auto"|"local"|"global"|"hybrid", "top_k": int }` (từ chối rỗng với HTTP `422`).
  - `AC-WEB-01b`: Gọi `WikiCropGraphRAG(neo4j_driver=..., neo4j_database=..., transport=...)` để truy xuất trực tiếp từ Neo4j theo ngữ nghĩa vector (`doan_van_embedding_index`, `cong_dong_embedding_index`), fulltext (`wikicrop_vietnamese_ft`), dữ kiện đa ngôi (`QuanSatTinhTrang`, `HuongDanDacTri`, `BuocCanhTac`) và cạnh quan hệ đồ thị.
  - `AC-WEB-01c`: Mặc định sử dụng `OfflineEvidenceSynthesizer` (tất định, không cần API key LLM ngoài); tùy chọn hỗ trợ `OpenAICompatibleSynthesizer` nếu người dùng cấu hình `WIKICROP_LLM_API_KEY`.
  - `AC-WEB-01d`: Bảo toàn cơ chế **từ chối an toàn** (`refused = true` đối với câu hỏi ngoài kho hoặc sai tiền đề sinh học/nông học) và lọc bỏ 100% dữ kiện cách ly (`source_quarantined = true`).

- **`REQ-WEB-02` (Trích xuất từ tài liệu gốc dẫn chứng câu trả lời — `source_excerpts` & `GET /api/document/passage/{unit_id}`)**:
  - `AC-WEB-02a`: Phản hồi `POST /api/ask` bắt buộc trả về danh sách `source_excerpts` (khi không từ chối) gồm thông tin đối chiếu từ tài liệu gốc Neo4j (`TaiLieuNguon` & `DoanVanBan`): `unit_id`, `page_id`, `page_title`, `quotes` (các câu trích nguyên văn làm căn cứ), `full_text` (toàn văn đoạn `DoanVanBan.clean_text` tại Neo4j), `excerpt_origin` (`citation` | `fact_evidence` | `retrieved_passage`), `score`, và `related_facts` (tóm tắt dữ kiện đa ngôi gắn với đoạn đó).
  - `AC-WEB-02b`: Truy vấn Neo4j theo lô (1 truy vấn Cypher duy nhất cho danh sách `unit_id`) để lấy `clean_text` nguyên bản của từng đoạn dẫn chứng, giữ thứ tự ưu tiên: trích dẫn trực tiếp (`citation`) -> chứng cứ dữ kiện (`fact_evidence`) -> đoạn văn truy xuất liên quan (`retrieved_passage`), loại trùng theo `unit_id`.
  - `AC-WEB-02c`: Cung cấp endpoint `GET /api/document/passage/{unit_id:path}` trả về đoạn văn gốc kèm đoạn liền trước và liền sau qua cạnh `DOAN_TIEP_THEO` trên Neo4j để người dùng đọc đầy đủ ngữ cảnh bài viết gốc (trả `404` nếu không tồn tại).

- **`REQ-WEB-03` (Tra cứu trực tiếp đồ thị Neo4j & Kiểm tra sức khỏe)**:
  - `AC-WEB-03a`: `GET /api/health` kiểm tra kết nối Neo4j thực tế, trả về trạng thái (`ok` / `degraded`), tên database, metadata `:PhienChay`, embedding backend/model và số lượng nút tổng quan (`pages`, `text_units`, `crops`, `varieties`, `facts`, `communities`, `relationships`).
  - `AC-WEB-03b`: `GET /api/suggestions` trả về danh sách câu hỏi gợi ý mẫu tiếng Việt theo từng nhóm (1 bước, 2–3 bước, tổng quan, câu bẫy sai tiền đề) để thử nghiệm nhanh bằng 1 chạm.
  - `AC-WEB-03c`: `GET /api/explore/search?q=...&limit=12` tìm kiếm thực thể trên Neo4j (ưu tiên chỉ mục fulltext `wikicrop_vietnamese_ft`, fallback `CONTAINS` không phân biệt hoa thường).
  - `AC-WEB-03d`: `GET /api/explore/entity/{entity_key:path}` trả về hồ sơ chi tiết thực thể trên Neo4j (nhãn, tên, đồng nghĩa `cach_goi`, nhánh phân loại sinh học, danh sách dữ kiện đa ngôi không bị cách ly, các cạnh quan hệ 1 bước, và các đoạn tài liệu gốc `MO_TA_TRONG`/`CHUNG_MINH_BOI`). Trả `404` khi không tìm thấy.

- **`REQ-WEB-04` (Giao diện Web tiếng Việt trực quan, an toàn XSS, không phụ thuộc CDN)**:
  - `AC-WEB-04a`: `GET /` phục vụ HTML/CSS/JS thuần nội bộ (`src/wikicrop_kg/web/static/`), không yêu cầu bước build Node.js hay tải thư viện ngoài từ CDN.
  - `AC-WEB-04b`: Hiển thị câu trả lời thành các ý rõ ràng (`answer_points`), hiển thị nổi bật mục **"Trích xuất từ tài liệu gốc (Dẫn chứng trả lời)"** với tiêu đề bài viết gốc, `unit_id`, phần câu trích dẫn được tô sáng bên trong đoạn văn gốc đầy đủ, nút xem đoạn trước/sau trong tài liệu gốc, và bảng dữ kiện + sơ đồ quan hệ SVG tương tác.
  - `AC-WEB-04c`: Thoát mã HTML (`escapeHtml`) toàn bộ dữ liệu đọc từ Neo4j trước khi đưa vào DOM để chống XSS.

- **`REQ-WEB-05` (Đóng gói chạy cục bộ & Sẵn sàng triển khai Linux `/home/sv/wikicrop`)**:
  - `AC-WEB-05a`: Thêm lệnh `wikicrop-kg serve --host 127.0.0.1 --port 8000` vào CLI.
  - `AC-WEB-05b`: Cung cấp `.env.example` (chỉ chứa placeholder, không chứa secret thật) và bộ script `deploy/` (`install_linux.sh`, `start.sh`, `stop.sh`, `uninstall.sh`) tự chứa cho user `sv` trên cổng `8000` (tách biệt hoàn toàn với `plantdb` ở cổng `3000`/`5432`).
