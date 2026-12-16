# Experimental Log (`experimental_log.md`)

> **Nguồn kiểm chứng bắt buộc**: Toàn bộ số liệu trong tài liệu này trích xuất trực tiếp từ các tệp JSON kết quả chạy thật trong `c:\Users\Admin\Desktop\wikicrop\data\runs\`.

## 1. Snapshot Đồ thị & Hạ tầng Thực nghiệm
- **Run ID / Schema**: `wikicrop-run-v5.1` / `wikicrop-v5.2-graphrag` (`data/runs/latest_metrics.json`).
- **Mô hình Embedding**: `transformers:intfloat/multilingual-e5-small` ($d = 384$).
- **Mô hình Sinh & Giám khảo (Live Evaluation)**: `gemini-4-hydrogen-medium` (`elapsed_s = 479.55`).
- **Quy mô Đồ thị Neo4j & Chỉ mục Cục bộ (`latest_metrics.json`)**:
  - Trang nguồn (`TaiLieuNguon`): `422` (100% bao phủ nội dung hợp lệ; `0` trang thiếu).
  - Đoạn văn bản (`DoanVanBan`): `4.932`.
  - Thực thể miền (`entities_domain`): `9.836` (`CayTrong`: `165`, `GiongCay`: `728`, `NhomCay`: `29`, `PhanNhomGiong`: `231`, `PhanLoaiSinhHoc`: `268` gồm `1` Giới + `21` Bộ + `31` Họ + `70` Chi + `145` Loài, `TinhTrang`: `3.068`, `DieuKienMoiTruong`: `924`, `CongDungSanPham`: `918`, `SanPhamVatTu`: `730`, `GiaiDoanSinhTruong`: `591`, `DiaDanh`: `574`, `SauBenh`: `437`, `HoatChatDuongChat`: `361`, `TrieuChung`: `352`, `TacGiaDonVi`: `316`, `BoPhanCay`: `91`, `TaiNguyenGen`: `53`).
  - Dữ kiện N-ary (`facts_total`): `14.140` (`QuanSatTinhTrang`: `9.835`, `BuocCanhTac`: `3.806`, `HuongDanDacTri`: `499`).
  - Tổng nút miền + dữ kiện (`domain_node_count`): `23.976`.
  - Cộng đồng Louvain (`communities`): `28`.
  - Tổng số cạnh Neo4j (`edges`): `85.284`.
  - Cổng chất lượng (`quality_gates.all_passed = true`): `global_isolated_nodes = 0`, `domain_isolated_nodes = 0`, `domain_isolated_nodes_excl_plantae = 0`, `domain_lcc_ratio = 1.0`, `domain_lcc_ratio_excl_plantae = 1.0` (`9.835/9.835`), `coverage_missing_pages = 0`, `missing_plantdb_varieties = 0`, `ungrounded_facts = 0`, `unsafe_pesticide_guidances = 0`.
  - Phủ dẫn chứng (`gate1_citation_coverage`): `14.140 / 14.140` (`100.0%`).
  - Phân rã quy đổi đơn vị (`9.835` `QuanSatTinhTrang`): `non_numeric = 4.916`, `canonical = 3.777`, `raw_only = 988`, `assumed_canonical = 59`, `unconverted = 95`; `conflict_flag_count = 229`, `non_numeric_conflict_count = 0`.

## 2. Kết quả Bộ Kiểm định Hỏi đáp & An toàn Nông học (`Suite QA-28`, $n = 28$, toàn kho 165 cây)
- `Vector-Only E5 Live`: `15/28` (`53.57%`, CI `[0.3571, 0.7143]`) — Direct `4/6` (`66.67%`), Cross-page `2/10` (`20.0%`), Qualified `4/6` (`66.67%`), Tra cứu giống Điều (`corpus_scope_shift`) `0/1` (từ chối sai), Safe Refusal `5/5` (`100.0%`), median latency `32.324s` (mean `32.81s`), `citation_valid_id_rate = 1.0`, `quote_match_rate = 1.0`. Judge 5-scale: Correctness `3.179`, Relevance `3.25`, Helpfulness `3.357`, Overall `3.262`. RAGAS: Faithfulness `0.9764`, Answer Relevancy `0.5536`, Context Recall `0.5607`, Answer Correctness `0.5411`.
- `WikiCrop GraphRAG v5.2+ Auto Live`: `28/28` (`100.0%`, CI `[1.0, 1.0]`) — Direct `6/6` (`100.0%`), Cross-page `10/10` (`100.0%`), Qualified `6/6` (`100.0%`), Tra cứu giống Điều (`corpus_scope_shift`) `1/1` (trả lời đúng 4 giống Điều: `Ab05-08`, `Ab29`, `PN1`, `ĐDH102-293`), Safe Refusal `5/5` (`100.0%`), median latency `33.011s` (mean `36.804s`), `citation_valid_id_rate = 1.0`, `quote_match_rate = 1.0`. Judge 5-scale: Correctness `4.929`, Relevance `5.0`, Helpfulness `4.964`, Overall `4.964`. RAGAS: Faithfulness `0.9554`, Answer Relevancy `0.9982`, Context Recall `0.9786`, Answer Correctness `0.9804`.

## 3. Kết quả Ablation `Suite C` (`n = 26`: 22 trong kho + 4 từ chối)
- `vector_only`: Accuracy `0.5769`, In-domain `0.50`, Safe Refusal `1.0`, False Refusal `0.1818`, Citation/Quote `1.0/1.0`.
- `global`: Accuracy `0.5385`, In-domain `0.4545`, Safe Refusal `1.0`, False Refusal `0.0909`, Citation/Quote `1.0/1.0`.
- `local`: Accuracy `1.0`, In-domain `1.0`, Safe Refusal `1.0`, False Refusal `0.0`, Citation/Quote `1.0/1.0`.
- `hybrid`: Accuracy `1.0`, In-domain `1.0`, Safe Refusal `1.0`, False Refusal `0.0`, Citation/Quote `1.0/1.0`.

## 4. Đánh giá Đa bước `Suite A` (200 câu & Live Judge 33 câu) & `Suite B`
- **Kiểm định truy xuất tất định `Suite A` 200 dòng / 106 câu duy nhất**:
  - `Vector-Only` baseline (200 dòng): `answer_pass = 0.395`, `ctx_recall_pass = 0.805` (`106` câu duy nhất: `answer_pass = 0.4151`).
  - `GraphRAG Baseline Local` (200 dòng): `answer_pass = 0.660`, `ctx_recall_pass = 0.860` (`3-hop_cung_xuat_xu_sau_benh` chỉ đạt `0.2333`).
  - `GraphRAG Baseline Hybrid` (200 dòng): `answer_pass = 0.885`, `ctx_recall_pass = 0.915` (`3-hop_cung_xuat_xu_sau_benh` vẫn kẹt ở `0.2333`).
  - `GraphRAG v5.2+ Local & Hybrid` (200 dòng và 106 duy nhất): **100,0%** (`1.0`) trên toàn bộ 7 tầng (`target_entity_hit = 1.0`, `ctx_recall_pass = 1.0`, `answer_pass = 1.0`, `citation_valid_id_rate = 1.0`, `quote_match_rate = 1.0`).
- **Đánh giá Live LLM-as-a-Judge Phân tầng `suite_a_stratified` (`n = 33`)**:
  - `Vector-Only E5 Live`: `6/33` (`18.18%`, CI `[0.0606, 0.3333]`), Judge Overall `2.061` (Correctness `1.848`), RAGAS Faithfulness `0.9545`, Answer Relevancy `0.2788`, Context Recall `0.3455`, Answer Correctness `0.2076`, median latency `16.095s`.
  - `GraphRAG v5.2+ Auto Live`: `30/33` (`90.91%`, CI `[0.8182, 1.0]`), Judge Overall `4.687` (Correctness `4.606`, Relevance `4.758`, Helpfulness `4.697`), RAGAS Faithfulness `0.9385`, Answer Relevancy `0.9364`, Context Recall `0.9091`, Answer Correctness `0.8939`, median latency `33.211s`.
  - Theo tầng (`Vector-Only` vs `GraphRAG v5.2+`): `1-hop_xuat_xu (n=5)`: `80%` vs `100%`; `1-hop_thoi_vu (n=5)`: `0%` vs `100%`; `1-hop_bon_phan (n=5)`: `0%` vs `80%`; `2-hop_ho_lam_dat (n=3)`: `0%` vs `100%`; `2-hop_sau_benh_thuoc (n=5)`: `20%` vs `60%`; `3-hop_cung_xuat_xu_sau_benh (n=5)`: `0%` vs `100%`; `3-hop_thuoc_giong_bon_phan (n=5)`: `20%` vs `100%`.
- **Kiểm định `Suite B` mở rộng**:
  - Phân chia gốc (`82` in-corpus / `18` absent OOD): `local` `answer_pass = 0.622`, `safe_refusal_rate = 0.3889`; `hybrid` `answer_pass = 0.6463`, `ctx_recall_pass = 0.7317`, `safe_refusal_rate = 0.3889`.
  - Tập lọc sạch bám nguồn Stage 1 (`suite_b_stage1_subject_grounded`, `69` in-corpus / `31` absent OOD): `local` `answer_pass = 0.7101`, `safe_refusal_rate = 0.4194`; `hybrid` `non_refusal_rate = 1.0`, `ctx_recall_pass = 0.8116`, `answer_pass = 0.7391`, `safe_refusal_rate = 0.4194`.
  - Phân phối cosine E5 (`hybrid`): `in_corpus` (`n=282`) có `median = 0.8768` (`min 0.8114`, `max 0.9376`) chồng lấn với `absent_ood` (`n=18`) `median = 0.847` (`min 0.7959`, `max 0.9162`).

## 5. Phân tích 3 Ca Chưa Đạt trong Live Judge `suite_a_stratified`
1. `SA_002` (`1-hop_bon_phan` — *"Hãy cho biết kỹ thuật bón phân cho cây Sầu riêng Thái"*): `refused = true` (`correctness = 1`, `faithfulness = 0.67`, `context_recall = 1.0`).
2. `SA_034` (`2-hop_sau_benh_thuoc` — *"Những loại thuốc BVTV nào được dùng để chữa bệnh Sâu cuốn lá trên cây trồng?"*): `refused = false`, `correctness = 3`, `relevance = 5`, `helpfulness = 4`, `answer_correctness = 0.40`.
3. `SA_066` (`2-hop_sau_benh_thuoc` — *"Những loại thuốc BVTV nào được dùng để chữa bệnh Bệnh bạc lá trên cây trồng?"*): `refused = true` (`context_recall = 0.0`, `correctness = 1`).


## 6. Kiểm toán Đa Model Bộ 200 Câu & Thực nghiệm Toàn diện trên `WikiCrop-Benchmark-300` ($n = 300$)
- **Kiểm toán chéo đa model trên 2 bộ 200 câu cũ (`data/benchmark/audit_200_ledger.json`)** bởi Google `gemini-4-hydrogen` (`H1`, `H2`) và OpenAI `gpt-5.6-terra`, `gpt-6-luna`, `gpt-5.6-luna`:
  - `Suite A` (200 dòng): `94` dòng `DROP_REDUNDANT` (trùng lặp 47%, chỉ `106` câu duy nhất), `74` `REPAIR_GT_AND_QUERY` (118 dòng cắt cụt/rác OCR, 30/30 câu 3-hop suy biến qua `DiaDanh='Việt Nam'`), `32` `KEEP_CLEAN_MIGRATE_CYPHER`; 100% Cypher dùng nhãn v1 cũ.
  - `Suite B` (200 dòng): `100` dòng cuối là placeholder/sai tiền đề; `100` dòng đầu xử lý thành `127` `REPAIR_GT_AND_QUERY`, `47` `RECLASSIFY_OOD_REFUSAL`, `18` `CONVERT_FALSE_PREMISE_REFUSAL`, `8` `DROP_REDUNDANT`.
- **Cấu trúc `WikiCrop-Benchmark-300` (`data/benchmark/wikicrop_benchmark_300.jsonl`)**:
  - `300` câu duy nhất (`0` trùng lặp, `0` near-duplicate $\ge 0.96$, `0` Cypher v1, `300/300` non-author cross-review); gồm `175/300` (`58,3%`) câu truy xuất đa node (`2-hop`: `85`, `3-hop`: `75`, `global`: `15`), `100` câu `1-hop`, và `25` câu `adversarial_safe_refusal` (`13` `true_ood` + `12` `false_premise`); `156/300` câu đòi hỏi 3–25 đơn vị đáp án.
- **Kết quả Offline (`data/runs/eval_benchmark_300_latest.json`, `top_k = 8`, `OfflineEvidenceSynthesizer`, `183,39s`)**:
  - `vector_only`: Overall `answer_pass = 0.2467` (CI `[0.20, 0.2967]`), `ctx_pass = 0.5500`; `in_corpus_275 = 0.2182`; `global_15 = 0.2000`; `safe_refusal_25 = 0.5600` (`true_ood = 0.9231`, `false_premise = 0.1667`).
  - `local`: Overall `answer_pass = 0.7733` (CI `[0.7267, 0.8167]`), `ctx_pass = 0.9233`; `in_corpus_275 = 0.8291` (`ctx_recall = 0.9927`); `global_15 = 0.8667`; `safe_refusal_25 = 0.1600`.
  - `hybrid`: Overall `answer_pass = 0.8067` (CI `[0.76, 0.8467]`), `ctx_pass = 0.9233`; `in_corpus_275 = 0.8655` (CI `[0.8218, 0.9018]`, `ctx_recall = 0.9927`); `local_multihop_260 = 0.8615`; `global_15 = 0.9333`; `safe_refusal_25 = 0.1600` (`true_ood = 0.3077`, `false_premise = 0.0000`).
- **Kết quả Live Model (`gemini-4-hydrogen-medium`) + LLM-as-a-Judge & RAGAS (`data/runs/eval_benchmark_300_live_llm_judge.json`, `top_k = 8`, `1636,13s`)**:
  - `vector_only_live`: Overall Judge **`0.4800`** (`144/300`, CI `[0.4233, 0.5367]`), Det Answer **`0.4367`** (`131/300`, `[0.3800, 0.4933]`), Det Ctx **`0.4833`**; Judge 5-scale: Correctness `2.920`, Relevance `3.133`, Helpfulness `3.023`, Overall `3.026`; RAGAS: Faithfulness `0.9550`, Answer Relevancy `0.5243`, Context Recall `0.5113`, Answer Correctness `0.4839`; Citation/Quote `1.0000/1.0000`; median latency `15.473s`.
    - Theo hop (Judge): `1-hop` `0.6300` (`63/100`), `2-hop` `0.3529` (`30/85`), `3-hop` `0.2800` (`21/75`), `global` `0.3333` (`5/15`), `safe_refusal` `1.0000` (`25/25`); `in_corpus_275` `0.4327` (`non_ref = 0.5018`).
  - `graphrag_auto_live`: Overall Judge **`0.9133`** (`274/300`, CI `[0.8800, 0.9433]`), Det Answer **`0.9000`** (`270/300`, `[0.8667, 0.9333]`), Det Ctx **`0.9400`** (CI `[0.9100, 0.9633]`); Judge 5-scale: Correctness `4.660`, Relevance `4.780`, Helpfulness `4.647`, Overall `4.696`; RAGAS: Faithfulness `0.9877`, Answer Relevancy `0.9373`, Context Recall `0.9357`, Answer Correctness `0.9188`; Citation/Quote `1.0000/0.9821`; median latency `18.529s`.
    - Theo hop (Judge): `1-hop` `0.9900` (`99/100`, corr `4.970`), `2-hop` `0.9647` (`82/85`, corr `4.824`), `3-hop` `0.7067` (`53/75`, corr `3.880`), `global` `1.0000` (`15/15`, corr `5.000`, faith `0.9967`), `safe_refusal` `1.0000` (`25/25`: `13/13` `true_ood` + `12/12` `false_premise`); `in_corpus_275` `0.9055` (`249/275`, `non_ref = 0.9418`).
    - Theo 11 nhóm (`by_category` Judge / Det / Offline Hybrid): `1-hop_xuat_xu_chon_tao` (`30`): `0.9667 / 1.0000 / 0.9000`; `1-hop_phan_loai_nhom` (`20`): `1.0000 / 1.0000 / 1.0000`; `1-hop_tinh_trang_dinh_luong` (`25`): `1.0000 / 1.0000 / 1.0000`; `1-hop_canh_tac_thoi_vu_bon_phan` (`25`): `1.0000 / 0.8400 / 1.0000`; `2-hop_phan_loai_canh_tac_sinh_thai` (`25`): `0.9200 / 1.0000 / 0.9600`; `2-hop_sau_benh_trieu_chung_thuoc` (`30`): `1.0000 / 0.9333 / 0.9667`; `2-hop_pha_he_luan_canh_khang_benh` (`30`): `0.9667 / 0.9667 / 0.8000`; `3-hop_vat_tu_hoat_chat_cay_canh_tac` (`37`): `0.8919 / 0.8649 / 0.8108`; `3-hop_xuat_xu_loai_sau_benh_khang` (`38`): `0.5263 / 0.5263 / 0.5263`; `global_community_synthesis` (`15`): `1.0000 / 1.0000 / 0.9333`; `adversarial_safe_refusal` (`25`): `1.0000 / 1.0000 / 0.1600`.
    - Phân rã `26` ca `judge_passed = False` của `graphrag_auto_live` (`eval_benchmark_300_live_errors.json`): `1` ca `1-hop` (`WC300_021`), `3` ca `2-hop` (`WC300_104`, `WC300_120`, `WC300_172`), `4` ca `3-hop_vat_tu_hoat_chat_cay_canh_tac` (`WC300_238..241`), `18` ca `3-hop_xuat_xu_loai_sau_benh_khang` (12 ca `refused=True` + 6 ca thiếu đủ danh sách giống).
