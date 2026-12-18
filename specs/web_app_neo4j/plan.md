# Kế hoạch Kỹ thuật (HOW): Web App WikiCrop-KG + Neo4j

## 1. Kiến trúc tổng thể

```
Browser (HTML/CSS/JS thuần, 0 CDN)
   │  GET /, /static/*
   │  POST /api/ask
   │  GET /api/document/passage/{unit_id}
   │  GET /api/explore/search, /api/explore/entity/{entity_key}
   │  GET /api/health, /api/suggestions
   ▼
FastAPI App (`src/wikicrop_kg/web/app.py`)
   ├── WikiCropGraphRAG(neo4j_driver=..., transport=Synthesizer)
   │     ├── Local/Global/Hybrid retrieval từ Neo4j (`graphrag_query.py`)
   │     └── OfflineEvidenceSynthesizer (`src/wikicrop_kg/graph/synthesizer.py`)
   │         (hoặc OpenAICompatibleSynthesizer nếu đặt WIKICROP_LLM_API_KEY)
   └── Neo4jExplorer (`src/wikicrop_kg/web/neo4j_explorer.py`)
         ├── Enrich `source_excerpts` từ `:TaiLieuNguon-[:CO_DOAN_VAN]->:DoanVanBan`
         ├── Đọc ngữ cảnh liền kề qua `:DOAN_TIEP_THEO`
         └── Tìm kiếm & chi tiết thực thể Neo4j
```

## 2. Quyết định kiến trúc (ADR ngắn)

1. **Tách `OfflineEvidenceSynthesizer` sang `src/wikicrop_kg/graph/synthesizer.py`**:
   - Tránh `src/` phụ thuộc ngược vào `scripts/eval_thesis_benchmark.py`.
   - Bổ sung hỗ trợ đồng nhất cả key từ Neo4j (`chunk_id`, `trang_nguon`, `noi_dung`) lẫn key từ Local Index (`unit_id`, `page_title`, `clean_text`) khi tổng hợp ngữ cảnh.
   - Re-export toàn bộ ký hiệu từ `scripts/eval_thesis_benchmark.py` để giữ 100% tương thích ngược cho mọi script và test hiện hữu.
2. **Bổ sung `include_context: bool = False` vào `WikiCropGraphRAG.answer()`**:
   - Mặc định `False` không làm đổi output của các lệnh CLI và benchmark hiện tại.
   - Khi Web App truyền `include_context=True`, câu trả lời mang theo ngữ cảnh `retrieved` (`entities`, `facts`, `relationships`, `text_units`, `communities`) trong đúng một lần truy vấn Neo4j.
3. **Frontend Vanilla HTML/CSS/JS tự chứa**:
   - Không cần `npm install`/`vite build` trên máy chủ Linux hoặc máy người dùng, giảm tối đa điểm gãy khi triển khai lên `/home/sv/wikicrop`.
   - Thoát mã HTML nghiêm ngặt cho mọi dữ liệu từ Neo4j; nối dây SVG nhẹ để trực quan hóa đồ thị quan hệ 1–2 bước quanh thực thể trả lời.
4. **Cổng & Bảo mật**:
   - Cục bộ chạy mặc định `127.0.0.1:8000`; script triển khai Linux cấu hình cổng `8000` (tránh cổng `3000`/`5432` của `plantdb`), không commit `.env` thật.

## 3. Chiến lược kiểm chứng

- **Unit & API tests (`tests/test_web_app.py`)**: Viết theo TDD (Red -> Green) kiểm tra mọi endpoint với mock Neo4j driver/engine, xác thực cấu trúc `source_excerpts`, thứ tự ưu tiên dẫn chứng, xử lý lỗi Neo4j `503`, `404`, `422`, safe refusal và XSS escaping / UI markers.
- **Regression suite**: `pytest -m "not integration" -q` và `ruff check` trên toàn bộ file sửa/thêm.
- **Live Neo4j AuraDB Smoke Test**: Khởi chạy `uvicorn` nối tới Neo4j AuraDB thật qua `.env`, gọi thử `GET /api/health`, `GET /api/explore/search`, `POST /api/ask` (câu hỏi trong kho + câu hỏi bẫy sai tiền đề) và `GET /api/document/passage/{unit_id}` để kiểm chứng đầu-cuối thực tế.
