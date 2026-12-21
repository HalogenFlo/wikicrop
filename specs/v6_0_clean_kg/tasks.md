# Tasks: WikiCrop-KG v6.0 Clean Rebuild

## Pha 0 — SDD Specification (`F-60..F-82`)
- [x] `T-01`: Tạo & cập nhật `specs/v6_0_clean_kg/spec.md`, `plan.md`, `tasks.md` (`REQ-V60-*`, `F-60..F-82`, chốt Phương án B + AGY 10–15 luồng + sửa 6 trang lỗi Infobox + neo 3 trang copy-paste + Test-First TDD).

## Pha 1 — Stage 1 sạch + Schema/Prompt `v6.0` + AGY Đa luồng 10–15 workers
- [x] `T-02` **[TEST-FIRST RED]**: Cập nhật `tests/test_v60_stage1_and_extract.py` (bao phủ `AC-V60-STAGE1-01..03`, `AC-V60-SCHEMA-01..04`, `F-60..F-64`, `F-74..F-77`).
- [x] `T-03` **[TEST-FIRST RED]**: Cập nhật `tests/test_v60_parallel_extract_resume.py` (bao phủ `AC-V60-PARALLEL-01..04`, `F-65..F-67`, `F-80` 12 workers step-down).
- [x] `T-04` **[RED GATE]**: Chạy toàn bộ 4 file test `v6.0` xác nhận `20 failed` (`ModuleNotFoundError` / `ImportError`).
- [x] `T-05` **[IMPLEMENT GREEN]**: Tạo `src/wikicrop_kg/ingest/stage1_v60.py`.
- [x] `T-06` **[IMPLEMENT GREEN]**: Tạo `src/wikicrop_kg/extract/schemas_v60.py` và `src/wikicrop_kg/extract/prompts_v60.py`.
- [x] `T-07` **[IMPLEMENT GREEN]**: Tạo `src/wikicrop_kg/extract/parallel_runner.py` và nối CLI `stage1-v60` / `extract-v60` (`max_concurrency=workers`) / `build-v60` trong `src/wikicrop_kg/cli.py`.
- [x] `T-08` **[VERIFY]**: Chạy `pytest -m "not integration" -q` -> **`238 passed, 1 deselected, 0 failed`**, `ruff check` sạch, bảo toàn 100% file đóng băng.

## Pha 2 — Canonicalization (EDC), Chiếu cạnh N-ary, SHACL & CDC Upsert
- [x] `T-09` **[TEST-FIRST RED]**: Viết `tests/test_v60_canon_shacl_cdc.py`.
- [x] `T-10` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/canonicalize/edc_v60.py` + `src/wikicrop_kg/verify/unit_norm_v60.py`.
- [x] `T-11` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/verify/shacl_gate.py` + `rules_v60.json`.
- [x] `T-12` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/graph/projection_v60.py` + `cdc_sync.py` + `build_v60.py`.

## Pha 3 — Pilot 30 Block & Full 828 Block Extraction (Live AGY)
- [x] `T-13`: Xuất `data/stage1_v60/` giữ 100% `unit_id` parity (`4,932 / 4,932`).
- [x] `T-14`: Chạy Pilot 30 block khó nhất (`--workers 12`) vào `data/checkpoints_v60.sqlite` → kiểm định `build-v60` + `shacl_gate.py` (`30/30 OK`, `0` lỗi SHACL).
- [x] `T-15`: Chạy Full 828/828 block (`12` luồng, `--resume` WAL) → xuất `data/graphrag_index_v60/` (`9,057` thực thể, `13,816` dữ kiện, `13,073` quan hệ, `162` cộng đồng, `SHACL PASS 0 vi phạm`, `embeddings.npz [4932, 384]/[162, 384]`).

## Pha 4 — `UnifiedRetrievalEngine` + AI Local Phương án B
- [x] `T-16` **[TEST-FIRST RED]**: Viết `tests/test_v60_retrieval_and_local_ai.py`.
- [x] `T-17` **[IMPLEMENT GREEN]**: Xây `src/wikicrop_kg/retrieval/` (`bm25.py`, `cross_encoder.py`, `ppr.py`, `engine.py`).
- [x] `T-18` **[IMPLEMENT GREEN]**: Tích hợp Option B (`SYSTEM_POLISH_SHORT_SUMMARY`, `ShortSummaryPolisher`, `size_bytes` manifest lookup) giữ `DeterministicFidelityVerifier`.
- [x] `T-19`: Sinh `data/slm_sft_v60/` (`3,240`/`360`, 0% leak); train xong LoRA `qwen3-1.7b-nothink-v60` (`train_loss=0.0049`, `eval_loss=0.0172`); xuất GGUF `models/qwen3-1.7b-nothink-v60-wikicrop-q4_k_m.gguf` (`1056.11 MB`, không ghi đè `v5.7`).

## Pha 5 — Đánh giá 4 Mặt & Convergence Audit
- [x] `T-19b`: Tạo bộ `data/benchmark/unseen_ood_v60.jsonl` mới (`18` `true_ood` + `20` `false_premise`, 0 trùng `Unseen60`).
- [x] `T-20`: Chạy `build-v60` + `shacl_gate.py` + `eval_v60_convergence.py` đối chứng `v5.7` vs `v6.0` (`SHACL PASS 0 vi phạm`, `LCC 51.69% -> 60.48%`, `quant_norm 78.25% -> 96.31%`, `TinhTrang 3,048 -> 2,578`, `DOI_CHUNG_VOI 80 -> 207`).
- [x] `T-21`: Chạy Benchmark 300 `v2.1` (`false_refusal=0.0%`, `ctx_recall=57.33%`, `3-hop=61.11%`) + `unseen_ood_v60.jsonl` (`TRR=84.21%`, `false_premise=100%`) + `Unseen60` (`FRR=0.0%`, `F1=0.8571`).
- [x] `T-22`: Chạy UI Graph Fidelity (`primary_hub=14/16 [87.5%]`, `dangling=0`, `spurious=0`, `banned_warning=3/3 [100%]`, `18/18` > `1,800` chars).
- [x] `T-23`: Chạy Local AI Option B CPU 4-thread (`eval_v60_local_ai_cpu.json`: planner `100%` SLM/anchor p50=`3.33s`, polish `100%` fidelity `8/8` p50=`3.60s`).
- [x] `T-24`: Convergence Audit toàn bộ + `neo4j_loader_v60.py` sẵn sàng local → dừng ở LOCAL báo cáo người dùng.

## Pha 6 — Reliability Hardening (`v6.1` -> `v6.2`) & Live Neo4j/Web Integration
- [x] `T-25`: Parent-scoped ER (`edc_v60.py`): gộp tiền tố `CayTrong`/`GiongCay` (`0` trùng lặp tiền tố), chuẩn hóa dấu gạch nối mã giống (`KPS-2`/`KPS2`, `Ab05-08`/`AB0508`), gộp giống thiếu tiền tố cây cha khi duy nhất (`Japonica DS1`, `NK67 BT/GT`, `NK7328 BT/GT`), giữ riêng homonym (`Lạc L18`/`Bông vải L18`, `IR64`/`IR64 Saltol`, `NK66*`) → `wikicrop-run-v6.2`: `8,931` thực thể, `13,816` facts, `12,904` quan hệ, `152` communities, `SHACL PASS (0 violations)`, `CTCR = 0.0`, `orphan_merged_count = 91`, `remaining_code_sharing_clusters = 4`, `embeddings.npz (4932, 384)/(152, 384)`.
- [x] `T-26`: Nâng cấp `UnifiedRetrievalEngine` (`heading_path` BM25, exact title-page anchoring + phase heading boost, scoped multi-page global MMR, semantic `primary_entity_key` hierarchy, accent-preserving OOD + `HQ2000` zero-FRR guard + 3 morphological FP rules, direct banned BVTV pinning & warning) → `eval_v60_convergence.json` (`v6.2`):
  - `bench300`: **`ctx_recall_pass = 86.67%`** *(beats `v5.7` `75.00%`)*, `1-hop = 87.37%`, **`2-hop = 90.36%`**, **`3-hop = 93.06%`**, `global = 30.00%`, `adversarial = 96.67%`, **`FRR = 0.00% (0/270)`**, **`TRR = 96.67% (29/30)`**, `false_premise = 100.0%`, `true_ood = 93.33%`, **`F1 = 0.9831`**.
  - `unseen_ood_v60` (38 items): **`TRR = 97.37% (37/38)`**, `false_premise = 100.0%`, `true_ood = 94.44%`, **`F1 = 0.9867`**.
  - `adversarial_generalization_unseen_60` (60 items): **`FRR = 0.00% (0/20)`**, **`TRR = 97.50% (39/40)`**, `false_premise = 100.0%`, `true_ood = 95.00%`, **`F1 = 0.9873`**.
  - `p4_ui` (18 probes): **`primary_hub_accuracy = 100.0% (16/16)`**, `dangling = 0`, `spurious = 0`, `banned_warning = 3/3 (100%)`.
- [x] `T-27`: Khắc phục Web `/api/ask` (`Neo4jExplorer.get_banned_material_facts()`, xử lý trực tiếp `Paraquat`/BVTV cấm, lọc sạch câu lạc giống khác như `ST24` khi hỏi `ST25`, bỏ ký tự `|` thô, nối `ShortSummaryPolisher` Phương án B + chống lặp `"Ngoài ra,"`, bỏ lọc `key_specs` khi ≤ 4 dòng giảm độ trễ CPU).
- [x] `T-28`: Dọn sạch `39/39` cảnh báo `ruff check src tests scripts` → `All checks passed!`; toàn bộ `pytest -m "not integration" -q` → **`249 passed, 1 deselected, 0 failed`**.
- [x] `T-29`: Nạp lại Neo4j AuraDB live (`wikicrop-run-v6.2`: `425` pages, `4,932` text_units, `8,931` entities, `13,816` facts, `152` communities, `89,550` edges, `0` skipped) + `eval_v60_local_ai_cpu.py` (`planner 12/12`, `polish 8/8`, `100%` fidelity, `1/1` banned warning) + smoke test Web E2E live (`Paraquat` cảnh báo cấm + bằng chứng `Gramoxone`, `ST25` `0` `|`/`0` `ST24`, Telex `OM5451` `slm_accepted=true`, `RRIV 106` `refused=true`, `global` bệnh nguy hiểm nhất).

## Pha 7 — Zero-Orphan, Strict Ontology & Root-Cause Node/Fact/Edge Cleanup (`v6.3`)
- [x] `T-30`: 2-pass extraction trong `build_v60.py` (không bịa `CayTrong`/`GiongCay` từ `baseline_subject_name` như `thịt`/`sữa bò`/`hoa đực`, chuyển `260` `HuongDanDacTri` không có sâu bệnh — gồm `208` bón phân — về `BuocCanhTac`, không tạo `SanPhamVatTu` giả từ tên giống/cây trồng, nối đầy đủ `stage_key`/`part_key`/`condition_keys`/`location_keys`/`avoid_material_keys`, cắt tỉa `364` node nhắc thoáng `degree=0`).
- [x] `T-31`: `edc_v60.py` hợp nhất đồng nghĩa `CayTrong`/`NhomCay`, gộp chéo nhãn **`_norm_ortho` giữ dấu tiếng Việt** (bảo toàn `"dầu dừa" ≠ "đậu đũa"`, `"cám" ≠ "cam"`, `"Lan" ≠ "Lân"`, `"Cà" ≠ "Ca"`, `"mận" ≠ "Mặn"`, `"củ" ≠ "Cu"` — xóa sạch `25` va chạm thật), đánh dấu `Animalia`/`non_plant` cho `Pyralidae`/`Gracillariidae`/`Lepidoptera`.
- [x] `T-32`: `projection_v60.py` + `rules_v60.json` + `shacl_gate.py`: chuẩn hóa `SauBenh -THICH_NGHI_TAI->` → `PHAT_SINH_TAI`, `CayTrong -CO_NGUON_GOC_TU-> DieuKienMoiTruong` → `THICH_HOP_VOI`, `PhanLoaiSinhHoc -BAO_GOM-> CayTrong/NhomCay` → `THUOC_PHAN_LOAI`, neo lại `CO_TRIEU_CHUNG` về `SauBenh` duy nhất có trong quote (rỗng/mơ hồ thì bỏ, không bịa), bật `disallow_orphan_entities=true`.
- [x] `T-33`: `neo4j_loader_v60.py` nối đủ cạnh ngữ cảnh N-ary thật (`SU_DUNG_VAT_TU: 6,370`, `TREN_BO_PHAN: 5,812`, `O_GIAI_DOAN: 2,057`, `TRONG_DIEU_KIEN: 1,137`, `AP_DUNG_TAI: 1,023`, `TRANH_VAT_TU: 111`) và loại `3` trang copy-paste rỗng (`422` pages). Hợp nhất `Paraquat` về **1** cảnh báo pháp lý duy nhất trong `web/app.py`.
- [x] `T-34`: Dựng `wikicrop-run-v6.3` (`9,439` entities, `13,816` facts, `12,582` rels, `155` communities, **`SHACL PASS 0 lỗi`**, **`0` node cô đơn**, **`0` `HuongDanDacTri` thiếu sâu bệnh**, **`0` thực thể giả `thịt`/`sữa bò`**, **`0` cạnh lệch nhãn**, `CTCR=0.0`, `pcr_facts=1.0`, `pcr_rels=1.0`, `remaining_code_sharing_clusters=3` hợp lệ: `ir64`, `l18`, `nk66`); `embeddings.npz (4932, 384)/(155, 384)`; **`253 passed, 0 failed`**; `ruff check` sạch `0` lỗi.
- [x] `T-35`: `eval_v60_convergence.json` (`v6.3`): **`bench300 ctx_recall_pass = 87.00%`** (`1-hop=87.37%`, **`2-hop=91.57%`**, `3-hop=93.06%`, `global=30.00%`, `FRR=0.00%`, `TRR=96.67%`, `F1=0.9831`); `unseen_ood_v60 = 97.37%`; `unseen_60 = 97.50% (FRR=0.00%, F1=0.9873)`; `p4_ui primary_hub = 16/16 (100%)`.
- [x] `T-36`: Nạp Neo4j AuraDB live (`wikicrop-run-v6.3`: `28,765` nodes, `101,347` edges, `0` skipped, **`MATCH (n) WHERE NOT (n)--()` = `[]`**, `BAD EDGES LIVE = []`, `NO_PEST_HUONGDAN = 0`) + smoke test Web E2E live pass 100%.

## Pha 8 — KG Data Hygiene, Zero-Leak OOD, Global Multi-Page Recall, Local AI Speed & Neo4j `SEARCH` (`v6.4`)
- [x] `T-37`: `unit_norm_v60.py` + `edc_v60.py` + `build_v60.py` + `projection_v60.py`:
  - Chuẩn hóa đơn vị nhiệt độ `'o C'`/`'oc'`/`'ºc'` → `°C`; sửa regex OCR không gắn cờ nhầm `0 °C`, `23-29o C`, `170 °C` (nhiệt xử lý độc tố); chuẩn hóa 153 quan sát định lượng không đơn vị (`count`/`ratio`/`score`/`%`/`°`, giữ nguyên `unit_raw=""` và giữ `sào`/`công` `unconverted`) → **`quant_norm_ratio = 99.93%`**, **`ocr_temp_suspect = 8`** *(từ `23` ở `v6.3`, `63` ở `v5.7`)*.
  - Gộp typo `hoatchatduongchat:manga` → `mangan` (giữ riêng `GiongCay: Manga`).
  - Vật chất hóa **`14` nút hoạt chất cấm VN (`HoatChatDuongChat`)** kèm **`41` cạnh `CHUA_HOAT_CHAT` khớp chính xác tên thương phẩm**; sửa lỗi chiếu tích Đề-các trong `projection_v60.py` (chỉ chiếu `CHUA_HOAT_CHAT` khi `len(prods) == 1 and len(acts) == 1`, loại **`606` cạnh sai**) và gắn `resistance_level` cho **`23`** cặp `KHANG` + `BI_HAI_BOI`.
- [x] `T-38`: `retrieval/engine.py`:
  - Chặn khớp nhầm không dấu đa từ khi span gốc có dấu (`Bắc Hà` ≠ `Bạc hà`/`Húng lủi`) và che `"nguồn gốc"` tránh khớp `bophancay:goc`.
  - Sửa `_EXPLICIT_TARGET_RE` + `_EXPLICIT_CROP_VAR_RE`, `_ACCENTED_OOD_STOP_BIGRAMS`, bỏ `ruột` khỏi `_ACCENTED_OOD_STOPS`, bỏ `thuộc họ thực vật` khỏi `_GLOBAL_MULTI_PAGE_RE` → bịt 100% ca lọt OOD (`Sâm Ngọc Linh`, `Bạch đậu khấu`, `Mận tam hoa Bắc Hà`, `Thanh long ruột đỏ Long Định 1`, `Hồ tiêu Vĩnh Linh`, `Thanh trà Huế`).
  - Ưu tiên `HoatChatDuongChat`/`SanPhamVatTu` làm `primary_entity_key` cho câu hỏi thuần hoạt chất (`Paraquat` → `Paraquat`, `Fipronil` → `Fipronil`).
  - Chuẩn hóa tiêu đề ngoặc đơn (`Ngô (bắp)`), xếp hạng trang tiêu đề trước khi neo `0000..0002`, mở rộng duyệt `PhanLoaiSinhHoc` 5-hop + chọn `u:{pid}:0000` cho trang gốc và top 4 trang giống chuyên biệt → `global ctx_recall_pass: 30.00% -> 45.00%`, `unseen_in_corpus_control: 75.00% -> 80.00%`.
- [x] `T-39`: AI Local CPU (`config.py`, `gguf_runner.py`, `planner.py`, `rewriter.py`, `web/app.py`): bật `cache_prompt=True`, `-b 512 -ub 256`, `threads=6`, `timeout=20s`, LRU cache `256`, khôi phục dấu bảo toàn số lượng (`"xì mủ"` giữ nguyên, `"trong"` không bị đổi thành `"trồng"`), khử `"Ngoài ra,"` lặp/mẫu mực (`0/8`), nâng ngưỡng `filter_relevant` bảng `key_specs` (`> 8`). `eval_v60_local_ai_cpu.json`: **`planner 12/12` (`p50=2.76s`, `p95=8.03s`)**, **`polish 8/8` (`p50=2.80s`, `p95=6.99s`, `100%` fidelity, `0/8` `"Ngoài ra,"`)**.
- [x] `T-40`: Chuyển 3 truy vấn fulltext sang cú pháp Neo4j 5 native `MATCH (n) SEARCH n IN (FULLTEXT INDEX wikicrop_vietnamese_ft FOR ... LIMIT ...) SCORE AS score` (**`0` cảnh báo deprecation**); thêm pipeline tự động 1 lệnh `scripts/sync_v60_pipeline.py`; test & lint: **`ruff` `0` lỗi**, **`pytest -m "not integration" -q` `256 passed, 1 deselected, 0 failed`**.
- [x] `T-41`: Dựng `wikicrop-run-v6.4` (`9,445` entities, `13,816` facts, `12,424` rels, `147` communities, **`SHACL PASS 0 lỗi`**, `embeddings.npz 4932/147` tái sử dụng `4932/4932`); **`eval_v60_convergence.json`**: `bench300` **`ctx_recall_pass=88.00%`**, `1-hop=89.47%`, `2-hop=90.36%`, `3-hop=90.28%`, `global=45.00%`, **`FRR=0.00%`**, **`TRR=100.00% (30/30)`**, **`F1=1.0000`**; `unseen_ood_v60` **`TRR=100.00% (38/38)`**; `unseen_60` **`FRR=0.00%`**, **`TRR=100.00% (40/40)`**, **`F1=1.0000`**; `p4_ui` **`primary_hub=16/16 (100%)`**, `Paraquat`/`Fipronil` đúng hub, `dangling=0`, `banned_warning=3/3`. Live AuraDB `wikicrop-run-v6.4`: `28,763` nodes, `101,373` edges, **`0` node cô đơn**, **`0` `HuongDanDacTri` thiếu sâu bệnh**, **`fipronil_products` = chỉ 4 dòng `Regent*`**, **`paraquat_products` = chỉ `Gramaxone`/`Gramoxone 20 SL`**, **`search_ft_warnings=[]`**. Live Web E2E `smoke_web_v62.py`: **6/6 pass**, **`0` `timeout_fallback`**, `slm_accepted=true` trên cả `Paraquat`, `Fipronil`, `ST25`, Telex `OM5451`.
