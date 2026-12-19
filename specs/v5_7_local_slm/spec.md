# Spec: WikiCrop-KG v5.7 Deep Audit & Local SLM Assistant (`wikicrop-v5.7-graphrag`)

- **Phiên bản mục tiêu**: `schema_version = "wikicrop-v5.7-graphrag"`, `run_id = "wikicrop-run-v5.7"`, index directory cục bộ `data/graphrag_index_v57`.
- **Ràng buộc triển khai tối cao**: **Chỉ chạy & kiểm chứng ở LOCAL**. Tuyệt đối chưa `git commit`/`push`, chưa đẩy file lên server `/home/sv/wikicrop`, và chưa chạy `load-neo4j --reset` lên Live Neo4j AuraDB từ xa khi người dùng chưa duyệt kết quả local.
- **Nguyên tắc đóng băng**: Không sửa `data/graphrag_index_v52..v56`, `specs/v5_4_remediation`, `specs/v5_5_remediation`, `specs/v5_6_remediation`, `src/wikicrop_kg/extract/schemas.py`, `src/wikicrop_kg/extract/prompts.py`, `data/checkpoints.sqlite`. Bảo toàn 100% test hồi quy `v5.4..v5.6`.

---

## 1. Yêu cầu Chức năng & Tiêu chí Nghiệm thu (`REQ-*` / `AC-*`)

### `REQ-AUDIT-01`: Kiểm toán toàn diện Node & Quan hệ bằng `/cdp-research-orchestrator` & Nhánh vá `v5.7`
- **`AC-AUDIT-01a`**: Xuất hồ sơ kiểm toán chỉ-đọc (`scripts/export_kg_audit_dossier.py`) từ cả `data/graphrag_index_v56` lẫn Live Neo4j AuraDB (READ-ONLY Cypher), bao phủ toàn bộ 17 nhãn thực thể, 3 nhãn dữ kiện N-ary, 29 loại quan hệ miền, mẫu phân tầng và các ca nghi vấn ngữ nghĩa thực tế. Nạp vào `research_loop.py` (Gemini Web CDP + NotebookLM CDP) để đối chiếu chuẩn nông học/ontology (AGROVOC, Crop Ontology, W3C SOSA/SSN) và xuất `FINAL_REPORT.md`.
- **`AC-AUDIT-01b`**: Xây dựng nhánh vá `v5.7` (`is_v57`) khắc phục các lỗi xác thực từ kiểm toán thực nghiệm + `FINAL_REPORT.md`, đồng bộ truy vấn bắc cầu 2-hop trong Cypher Neo4j (`graphrag_query.py`), xuất `data/graphrag_index_v57` và `data/runs/audit_kg_v57.json` đạt `0` lỗi trên mọi cổng kiểm toán, đồng thời pass 100% test hồi quy `v5.4..v5.6`.

### `REQ-SLM-01`: AI Local chuyên biệt 2 tác vụ hẹp + So sánh 4 mô hình GGUF
- **`AC-SLM-01a`**: Sinh tập dữ liệu SFT sạch (100% từ phân vùng `dev`, khóa cứng `0%` rò rỉ 90 trang `held_out_test` và 5 trang cách ly + 180 câu test) cho đúng 2 thẻ nhiệm vụ:
  1. `[NORMALIZE_AND_ROUTE]`: Chuẩn hóa câu hỏi tiếng Việt (không dấu, viết tắt nông học, sai chính tả, khẩu ngữ) + tự động đánh giá chọn `mode` (`local` | `global` | `hybrid`) và `scope_tier` (`narrow` | `balanced` | `broad`).
  2. `[REWRITE_LOCKED_FACTS]`: Nhận danh sách mệnh đề dữ kiện đã khóa ngăn cách bởi `" | "` và **chỉ viết lại cho mạch lạc bằng tiếng Việt, tuyệt đối không sửa nội dung**.
- **`AC-SLM-01b`**: Fine-tune LoRA/QLoRA trong môi trường cô lập `.venv-slm` trên RTX 3060 12GB, merge và xuất `GGUF Q4_K_M` cho 4 mô hình:
  1. `Qwen/Qwen2.5-0.5B-Instruct`
  2. `Qwen/Qwen2.5-1.5B-Instruct`
  3. `Qwen/Qwen3-1.7B` (khóa chế độ `no_think`)
  4. `Qwen/Qwen2.5-3B-Instruct` (đối chứng quy mô, mở hoàn toàn trên HuggingFace).

### `REQ-SLM-02`: Khóa cứng `0%` sửa nội dung & 3 tầng Graceful Fallback cho Server
- **`AC-SLM-02a`**: `DeterministicFidelityVerifier` kiểm tra đối xứng 1–1 sau khi AI viết lại: chuẩn hóa tương đương số tiếng Việt (`6,5 == 6.5`, `1.000 == 1000`) nhưng **cấm** mất chữ số có nghĩa, **cấm** thêm số mới (kể cả câu dẫn đếm ý), giữ nguyên đơn vị (`‰`, `%`, `°C`, `°Brix`, `kg/ha`, `tấn/ha`, `sào`, `công`), mã giống, hoạt chất/mã thuốc BVTV (`EC/WP/WG/SC/SL`), và khóa cực tính phủ định (`không`, `tránh`, `hạn chế`, `nhiễm`, `kháng`, `nhạy cảm`, `chịu được`). Câu cảnh báo pháp lý thuốc BVTV cấm tại VN (`banned_or_withdrawn_vn`) tách ra trước khi viết lại và ghép nguyên văn sau hậu kiểm. Trượt 1 chi tiết -> fallback tức thì về bản tất định gốc.
- **`AC-SLM-02b`**: 3 tầng Graceful Fallback an toàn trên server `/home/sv/wikicrop` không cần root/Docker/GPU:
  1. Tầng 1: Thiếu `llama_cpp`, tắt `WIKICROP_LOCAL_AI_ENABLED`, thiếu file `.gguf`, sai magic header `b"GGUF"` hoặc lệch `SHA-256`.
  2. Tầng 2: Lỗi bộ nhớ/khởi tạo `Llama(...)`.
  3. Tầng 3: Bận khóa (`lock.acquire(timeout=0.3)` thất bại) hoặc quá `WIKICROP_LOCAL_AI_TIMEOUT_S`.
  Mọi tầng lỗi đều trả lời êm qua luồng tất định hiện nay (`0` HTTP 500).

### `REQ-UI-01`: Bỏ 2 nút chọn Chế độ & Phạm vi trên Giao diện Web
- **`AC-UI-01a`**: Loại bỏ hoàn toàn `#mode-select` và `#topk-select` khỏi `index.html` và `app.js`; giao diện gửi `POST /api/ask` chỉ với `{ "query": ... }` để AI tự chọn `mode` và `effective_top_k`. Vẫn giữ mặc định tùy chọn `mode="auto", top_k=0` trong `AskRequest` để tương thích ngược API/test.
- **`AC-UI-01b`**: `visibleExcerptCount` tự co giãn theo `data.effective_top_k`, hiển thị rõ trên `#answer-mode-badge` chế độ/phạm vi tự chọn và hiển thị câu hỏi chuẩn hóa (nếu khác câu gốc). Cập nhật `tests/test_web_app.py`.

### `REQ-EVAL-01`: Đánh giá Benchmark bằng Trọng tài LLM `agy` & Đúc kết NotebookLM
- **`AC-EVAL-01a`**: So sánh cả 5 hệ thống (`OfflineDeterministic` + 4 SLM GGUF chạy **CPU** qua `llama-cpp-python`) trên `held_out_test (120)` và `unseen_60` bằng cả bộ chấm tất định lẫn **Trọng tài LLM độc lập qua `agy.exe` (`AgyTransport`, `max_concurrency=1`, `timeout_s=240`, model `agy_model_pass2`)** ở chế độ chấm mù hoán vị hạt giống (`passed`, `correctness_1_5`, `coherence_1_5`, `fidelity_1_5`).
- **`AC-EVAL-01b`**: Đẩy tóm tắt kết quả huấn luyện & benchmark lên NotebookLM qua `research_loop.py distill-results` để xuất `LESSONS_BRIEF.md`.

---

## 2. Chốt chặn Phủ định (`F-46` .. `F-58`)
- `F-46`: Đặt SLM ở 2 biên (`LocalQueryPlanner`, `LockedFactRewriter`), không nhúng vào Map-Reduce `OfflineEvidenceSynthesizer`.
- `F-47`: Cấm câu dẫn đếm ý; giữ 100% số gốc, đơn vị, mã giống, cảnh báo BVTV cấm.
- `F-48`: `llama-cpp-python` tách thành optional extra `[local_ai]`, 0 gãy `install_linux.sh`.
- `F-49`: Kiểm tra `_check_out_of_scope_query` & `_has_agronomic_false_premise` trên cả câu gốc lẫn câu chuẩn hóa; truy xuất giữ Anchor-Union mã giống/số/ngoặc kép.
- `F-50`: Khóa cứng `FORBIDDEN_PAGE_IDS` (90 trang `held_out_test` + 5 trang cách ly) và 180 câu test khỏi SFT.
- `F-51`: Chấm mù đa ứng viên (`Blind Multi-Candidate Arena`) qua `AgyTransport` + JSONL cache.
- `F-52`: `.gitignore` chặn `*.gguf`/`.venv*/`/`models/`; `config.py` đọc fallback `WIKICROP_HOME/.env`; kiểm tra `GGUF` magic header + `SHA-256`.
- `F-53`: Dùng chung facade cho Web `/api/ask`, CLI `wikicrop-kg ask` và Benchmark; giữ `" | "` đi qua `format_web_answer` để bảo toàn `key_specs` & `answer_points`.
- `F-54`: Kiểm toán trực tiếp Live Neo4j READ-ONLY đối khớp 1–1 JSONL + đồng bộ cạnh bắc cầu Cypher 2-hop.
- `F-55`: Trọng tài `AgyTransport` dùng `timeout_s=240`, `model=agy_model_pass2`, `max_concurrency=1`, hoán vị thứ tự mù theo SHA-256.
- `F-56`: Adapter `Qwen3` khóa `/no_think` + prefill `<think>\n\n</think>\n\n` + strip regex; `n_threads<=4`, `lock.acquire(timeout=0.3)`.
- `F-57`: Chuẩn số thập phân/hàng nghìn tiếng Việt + khóa cực tính phủ định nông học trong `DeterministicFidelityVerifier`.
- `F-58`: Co giãn `visibleExcerptCount` theo `effective_top_k`, dọn `modeSetBySuggestion`/`data-mode`, giữ API mặc định `mode="auto", top_k=0`.
