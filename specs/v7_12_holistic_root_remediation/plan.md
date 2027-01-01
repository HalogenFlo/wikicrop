# Kế hoạch Kỹ thuật WikiCrop-KG v7.12 (`plan.md`)

## 1. Phân tích Nguyên nhân Gốc rễ (RCA) & Thiết kế Tận gốc
1. **Nhóm 0 — Kiến trúc truy xuất phân mảnh**: Hợp nhất bộ chuẩn hóa/nhận diện thực thể và chuyển tra cứu đa chặng (`DAC_TRI_CHO`, `SU_DUNG_VAT_TU`, `CO_KY_CHU_PHU`, chiều đến `LAM_GOC_GHEP_CHO`, `HO_TRO_CHAN_GIO`, `CO_NGUON_GOC_TU*1..3`, `BAO_GOM*1..3`) lên **trước** bước lấy facts/dẫn chứng và tổng hợp. Không gắn thêm nhánh hậu xử lý rời rạc.
2. **Nhóm 1 — Dữ liệu gốc & Pipeline KG**: Sửa tại nguồn (`ingest/`, `verify/unit_norm_v60.py`, `canonicalize/`, `graph/build_v60.py`, `graph/neo4j_loader_v60.py`, `data/ontology/trait_families.json`) và tái tạo `data/graphrag_index_v60` qua `scripts/sync_v60_pipeline.py` (tái dùng embeddings không đổi).
3. **Nhóm 2 — Entity Linking / Typo / Triệu chứng**: Chuẩn hóa mã giống bỏ khoảng trắng trong đối chiếu hậu kiểm, sửa `continue` chết ở `fuzzy_match_entity_in_query`, khóa Digit Lock 100%, tỉa node sâu bệnh chung khi đã có bệnh cụ thể, gỡ khóa `_already_claimed` cho tra cứu ngược triệu chứng có phạm vi cây trồng.
4. **Nhóm 3 — Multi-hop & Hướng quan hệ**: Sửa `bridge_rows` Cypher & `LocalGraphRAGIndex`, sửa chiều `TRUYEN_BOI`/`HO_TRO_CHAN_GIO`, khoanh đồ thị con kết nối đa cây và gom nhóm `PhanNhomGiong -> GiongCay`.
5. **Nhóm 4 — An toàn BVTV / Sai tiền đề / Fidelity**: Đặt cổng Output BVTV Guard quét văn bản cuối cùng + `CongDong`, sửa thứ tự cổng an toàn, bỏ 2 nhánh bypass `"IPM"` và `"và/với"` trong `PremiseVerifier`, mở rộng luật hình thái thực vật, vá regex số dính đơn vị & gộp số trùng trong `FidelityVerifier`.
6. **Nhóm 5 — Tổng hợp / Anaphora / Trích dẫn**: Kiểm tra tương thích nhãn trước khi thế đại từ, thu hẹp `key_specs` & đoạn văn theo khía cạnh được hỏi, xóa câu `"chưa ghi nhận..."` mâu thuẫn, gắn `paragraph_citations` theo `unit_id`, dọn `"m06"`/`locals().get`.
7. **Nhóm 6 — Đa người dùng (5–10 users)**: Bỏ `lock_handed_to_worker`, dùng FIFO priority worker executor giữ độc quyền context C++ (`PremiseVerifier` làn ưu tiên cao), tách `queue_wait` khỏi `300s` execution budget, khóa thread-safe các cache/tokenizer, giới hạn job store theo client/TTL, deep-copy snapshot.
8. **Nhóm 7 — UI / MediaWiki / Ops**: Sửa vòng poll lỗi & skeleton, giữ `useLocalAi` khi bấm chip, chỉ tô `isFocus` cho `focus_keys`, tách màu legend, sửa `.graph-controls`, `safeJson`, mở rộng `MO_TA_TRONG` + MediaWiki `#anchor`, AuraDB keep-alive/retry, `/api/health` trung thực, `config.py`, `deploy/wikicrop-web.service`.

## 2. Thang Kiểm chứng Shift-Left 3 Tầng
- **Tầng A (Static/Schema/AST)**: `tests/test_v712_anti_hardcode_contracts.py`, `ruff check`, `node --check src/wikicrop_kg/web/static/app.js`.
- **Tầng B (Contract/Property)**: Ma trận biên có `seed` cố định kiểm chứng `CON-01..CON-08` trên dải đầu vào biên/song sinh độc lập (Unseen Structural Twins).
- **Tầng C (Strict TDD `RED -> GREEN -> Refactor`)**: Mỗi pha viết test trước -> xác nhận FAIL đúng lỗi gốc -> sửa code tổng quát -> xác nhận PASS -> chạy hồi quy toàn diện.

## 3. Điều kiện Dừng (`Re-plan if`)
- Thiếu dữ liệu nguồn `data/stage1_v60` / `data/checkpoints_v60.sqlite` hoặc SHACL fail schema mới.
- Xung đột trực tiếp giữa hợp đồng test cũ và `REQ-01..REQ-07`.
- Cần sửa `contracts_v711.py` hoặc cài thư viện ngoài môi trường hiện có.
