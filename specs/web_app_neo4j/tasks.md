# Danh sách Task & Ma trận Hội tụ (`web_app_neo4j`)

## Danh sách công việc
- [x] `T-01`: Tách `OfflineEvidenceSynthesizer` sang `src/wikicrop_kg/graph/synthesizer.py` + hỗ trợ `chunk_id`/`trang_nguon`/`noi_dung` từ Neo4j + re-export ở `scripts/eval_thesis_benchmark.py`. (`REQ-WEB-01`)
- [x] `T-02`: Thêm `include_context: bool = False` vào `WikiCropGraphRAG.answer()` trong `src/wikicrop_kg/graph/graphrag_query.py`. (`REQ-WEB-01`, `REQ-WEB-02`)
- [x] `T-03`: Viết bộ test TDD `tests/test_web_app.py` (xác nhận Red -> Green). (`REQ-WEB-01..04`)
- [x] `T-04`: Cài đặt `src/wikicrop_kg/web/neo4j_explorer.py` (enrich `source_excerpts`, xem đoạn gốc liền kề, tìm kiếm & chi tiết thực thể, health/stats). (`REQ-WEB-02`, `REQ-WEB-03`)
- [x] `T-05`: Cài đặt `src/wikicrop_kg/web/app.py` và thêm subcommand `wikicrop-kg serve` vào `src/wikicrop_kg/cli.py` + cập nhật `pyproject.toml`. (`REQ-WEB-01..05`)
- [x] `T-06`: Xây dựng giao diện web `src/wikicrop_kg/web/static/{index.html,styles.css,app.js}` với mục **Trích xuất từ tài liệu gốc (Dẫn chứng trả lời)**, sơ đồ SVG và tab tra cứu Neo4j. (`REQ-WEB-02`, `REQ-WEB-04`)
- [x] `T-07`: Tạo `.env.example` và các script triển khai Linux `deploy/{install_linux.sh,start.sh,stop.sh,uninstall.sh}` cho `/home/sv/wikicrop` cổng `8000`. (`REQ-WEB-05`)
- [x] `T-08`: Chạy `pytest`, `ruff check` và smoke test trực tiếp với Neo4j AuraDB thật; cập nhật ma trận hội tụ bên dưới. (`REQ-WEB-01..05`)

## Ma trận hội tụ

| Mã yêu cầu | Trạng thái | Tệp triển khai | Bằng chứng kiểm chứng |
| --- | --- | --- | --- |
| `REQ-WEB-01` | Đạt | [synthesizer.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/graph/synthesizer.py), [graphrag_query.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/graph/graphrag_query.py), [app.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/app.py) | `pytest -m "not integration" -q`: 148 passed (gồm `tests/test_web_app.py`); live smoke test `POST /api/ask` (ST25 `2.4s`, `refused=False`, `28` điểm; câu bẫy `refused=True`, `excerpts=0`). |
| `REQ-WEB-02` | Đạt | [neo4j_explorer.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/neo4j_explorer.py), [app.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/app.py), [app.js](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/static/app.js) | `test_ask_returns_answer_points_and_source_excerpts_priority` + `test_document_passage_and_explore_endpoints` passed; live smoke test trả `11` đoạn `source_excerpts` (`u:66:0003`, `954` ký tự nguyên văn) và `GET /api/document/passage/u:66:0003` -> HTTP 200. |
| `REQ-WEB-03` | Đạt | [neo4j_explorer.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/neo4j_explorer.py), [app.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/app.py) | `GET /api/health` xác nhận Neo4j AuraDB `99ccf254` (`422` trang, `4.932` đoạn, `14.140` dữ kiện, `85.284` cạnh); `GET /api/explore/search?q=ST25` -> `variety:lua:lua_st25`; `GET /api/explore/entity/variety:lua:lua_st25` -> `34` dữ kiện, `8` trích xuất nguồn. |
| `REQ-WEB-04` | Đạt | [index.html](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/static/index.html), [styles.css](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/static/styles.css), [app.js](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/web/static/app.js) | `test_frontend_static_routes_served` passed (`GET /`, `/static/styles.css`, `/static/app.js` HTTP 200); `ruff check` clean. |
| `REQ-WEB-05` | Đạt | [cli.py](file:///c:/Users/Admin/Desktop/wikicrop/src/wikicrop_kg/cli.py), [pyproject.toml](file:///c:/Users/Admin/Desktop/wikicrop/pyproject.toml), [.env.example](file:///c:/Users/Admin/Desktop/wikicrop/.env.example), `deploy/*` | Đã kiểm tra `ruff check` sạch; bộ script tự chứa `/home/sv/wikicrop` cổng `8000` (tách biệt cổng `3000`/`5432` của `plantdb`), sẵn sàng đẩy lên server khi được duyệt. |
