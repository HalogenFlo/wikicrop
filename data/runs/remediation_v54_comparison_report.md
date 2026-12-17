# Báo cáo Đối chiếu Khắc phục WikiCrop-KG (`v5.2 -> v5.3 -> v5.4`), Benchmark-300 (`v1 / v2 / v2.1`) & Đánh giá Chấm Mù (`gpt-6-luna`)

> **Nguồn kiểm chứng bắt buộc**: Mọi số liệu trong báo cáo này được đọc trực tiếp từ các tệp JSON trên đĩa sau bản vá `ret-v54-patch` và vòng chấm mù Codex MCP: `data/runs/audit_kg_v52_baseline.json`, `data/runs/audit_kg_v53.json`, `data/runs/audit_kg_v54.json`, `data/runs/v52_baseline_metrics.json`, `data/runs/wikicrop-run-v5.3_metrics.json`, `data/runs/wikicrop-run-v5.4_metrics.json`, `data/runs/triage_report_v54.json`, `data/runs/kc1_extraction_eval_status_v54.json`, `data/runs/eval_v54_benchmark_v2_1_deterministic.json`, `data/runs/eval_v54_benchmark_v2_1_codex_judge.json`, `data/runs/eval_v53_benchmark_v2_codex_judge.json` và `data/runs/eval_benchmark_300_live_llm_judge.json`.

---

## 1. Tóm tắt Điều hành & Phân tách 3 Kênh Đánh giá

Bản phát hành **`WikiCrop-KG v5.4`** (`data/graphrag_index_v54/`, `schema_version = wikicrop-v5.4-graphrag`) hoàn tất khắc phục các lỗi ontology, cách ly nguồn nhiễu, đồng nhất thực thể, đảo cực quan hệ, truy vết đồng xuất hiện, độ phủ họ đặc tính và liên thông đồ thị phẳng JSONL — **với `0` lệnh gọi LLM trích xuất lại** (bảo toàn nguyên vẹn `schemas.py`, `prompts.py`, `data/checkpoints.sqlite`, cũng như các baseline đóng băng `v5.2`, `v5.3`, `v1`, `v2`).

Để bảo đảm tính minh bạch khoa học và tuân thủ `REQ-PAPER-01`, toàn bộ kết quả được phân tách rạch ròi thành **3 kênh độc lập** (tuyệt đối không trộn mẫu giữa các kênh):

1. **(a) Kênh Primary Remediation Benchmark (`v5.4` trên `WikiCrop-Benchmark-300 v2.1`)**:
   - **Benchmark-300 v2.1** (`data/benchmark/wikicrop_benchmark_300_v2_1.jsonl`, `n=300`): Sinh 100% từ dữ liệu gốc Stage-1 (`pages.jsonl`, `text_units.jsonl`), loại bỏ 5 trang lỗi `{245, 331, 382, 863, 864}`, phủ `231` trang phân biệt (`dev = 180` trên `141` trang; `held_out_test = 120` trên `90` trang; **`0` giao thoa trang**). Tăng lực thống kê trên `held_out_test` (`global = 10`, `adversarial = 15`; tổng `adversarial = 30`: `15 true_ood` + `15 false_premise`), sửa sạch lỗi lệch câu hỏi–GT, đơn vị số trần, `'Chưa xác định'`, và `58/72` (`80.56%`) câu `3-hop` ẩn cầu nối trung gian (`hidden_bridge = True`).
   - **Đánh giá Tất định Offline (`eval_v54_benchmark_v2_1_deterministic.json`, `n=300`)**: Trên `v2.1`, `v5.4 hybrid` đạt `answer_pass = 0.4667` (`[0.4067, 0.5233]`), **`ctx_pass = 0.8233`** (`[0.7767, 0.8633]`, `in_corpus n=270: answer = 0.4407, ctx = 0.8370`), vượt `vector_only` (`answer = 0.3167`, `ctx = 0.4067`) **`+15.00` điểm phần trăm (`McNemar exact p = 0.0` / `< 1e-6`, cặp bất đồng `58 / 13`)**, và trên `held_out_test` (`n=120`) đạt `0.4583` vs `0.3250` (**`+13.33 đpt`**, `p = 0.003719`, `ctx = 0.8083`). Cải tiến `OfflineEvidenceSynthesizer` cấp phát slot theo thực thể/trang và bảo toàn Infobox cây cha khi mở rộng 3-hop (`REQ-RET54-04`) giúp `2-hop` `hybrid` trên `v2.1` đạt `0.3253` (`ctx = 0.8313`, vs `0.1687` của `vector_only`, `p = 0.02412`) và `3-hop` đạt `0.1667` (`ctx = 0.6944`, vs `0.0556`, `p = 0.007812`).
   - **Giám khảo Độc lập Chấm Mù 100% (`gpt-6-luna` qua Codex MCP, `eval_v54_benchmark_v2_1_codex_judge.json`, `held_out_test n=120`)**: Tuân thủ tuyệt đối rubric (`blind_evaluation = true`, `invariant_a = 0`, `invariant_b = 0`, `judge_prompt_truncated_count = 0` trên cả 240 mẫu). **`v5.4 hybrid`** đạt **`0.5500` (`[0.4583, 0.6333]`)** so với **`0.3167` (`[0.2333, 0.4000]`)** của `vector_only` — chênh lệch **`+23.33 đpt` (`95% CI [0.1417, 0.3250]`, `34 / 6`, `McNemar exact p = 0.000008`)**. Trên `in_corpus` (`n=105`), `hybrid` đạt **`0.5048`** vs `0.2381` (**`+26.67 đpt`**, `p = 0.000008`), nâng `mean_correctness_1_5` từ `2.708` lên **`3.492`**, `mean_faithfulness` từ `0.4600` lên **`0.7021`**, xóa sạch từ chối oan (`false_refusal_rate = 0.0` vs `0.2381`, `25/105` ca ở `vector_only`) và nâng `balanced_refusal_utility_f1` từ `0.8109` lên **`0.9286`**.
2. **(b) Kênh Legacy Live Reference (`v5.2+` / `v5.3` trên `Benchmark-300 v1`)**:
   - Chỉ giữ làm tham chiếu lịch sử tách riêng (`data/runs/eval_benchmark_300_live_llm_judge.json`: `274/300 = 91.33%` Judge Live với `gemini-4-hydrogen-medium` vs `144/300 = 48.00%` Vector-Only Live; kiểm toán self-preference `n=100`: `75.0%` vs `69.0%`, `AC1 = 0.8660`). Không dùng để so sánh trực tiếp hay trộn với `v2`/`v2.1` vì `v1` có rò rỉ đường đi KG và không tách `dev/held_out_test`.
3. **(c) Kênh Human Audit Draft Gates (`UNVERIFIED_DRAFT_ONLY`)**:
   - Toàn bộ các phiếu thẩm định bởi chuyên gia con người — **KC-1 Gold & IAA** (`108` + `43` blocks), **Spotcheck 45 `v2.1`**, và **Human Judge Audit 50 Blind `v2.1`** — đều đang ở trạng thái **chờ người chấm (`0` nhãn người, `0` lỗi công thức Excel, `UNVERIFIED_DRAFT_ONLY`)**. Tuyệt đối không báo cáo hay suy diễn kết quả human evaluation khi chưa có dữ liệu chấm thật.

---

## 2. Kiểm toán Cấu trúc KG `v5.2 -> v5.3 -> v5.4`

Nguồn: `data/runs/audit_kg_v52_baseline.json` (`--waivers none`), `data/runs/audit_kg_v53.json`, `data/runs/audit_kg_v54.json`, `data/runs/v52_baseline_metrics.json`, `data/runs/wikicrop-run-v5.3_metrics.json`, `data/runs/wikicrop-run-v5.4_metrics.json`.

| Chỉ số / Cổng Kiểm toán | Baseline `v5.2` | Khắc phục `v5.3` | Hoàn thiện `v5.4` | Thay đổi & Ghi chú kỹ thuật `v5.4` |
| --- | ---: | ---: | ---: | --- |
| Schema version (`manifest.json`) | `wikicrop-v5.2-graphrag` | `wikicrop-v5.3-graphrag` | **`wikicrop-v5.4-graphrag`** | Đồng bộ `manifest.json` & metrics |
| Trang (`pages`) / Đoạn (`text_units`) | 422 / 4,932 | 422 / 4,932 | 422 / 4,932 | Bảo toàn 100% corpus nguồn |
| Thực thể miền (`entities_domain`) | 9,836 | 9,776 | **9,667** | `9,666` trừ `Plantae`; tổng miền+fact = `23,810` |
| Dữ kiện N-ary (`facts_total`) | 14,140 | 14,144 | **14,144** | `9,835` QS + `3,806` BCT + `503` HDĐT (`174` gắn `HoatChat`); `100%` `CHUNG_MINH_BOI` |
| Quan hệ audit (`relationships`) / Neo4j `edges` | 11,555 / 85,284 | 11,258 / 85,100 | **11,151 / 85,071** | Tách `710` `LIEN_QUAN_DEN` -> `CO_GIAI_DOAN`/`CO_TRIEU_CHUNG` (`71` còn lại) |
| Cộng đồng Louvain (`communities`) | 28 | 32 | **30** | Làm giàu định lượng giống sạch vào `tom_tat` |
| `:CayTrong` / `:GiongCay` / `:NhomCay` | 165 / 728 / 29 | 151 / 718 / 13 | **145 / 718 / 13** | Hợp nhất `Đậu Bambara`, `Cải bẹ xanh`, giải va chạm crop |
| `:PhanNhomGiong` / `:PhanLoaiSinhHoc` | 231 / 268 | 223 / 256 | **221 / 255** | `1` Giới + `21` Bộ + `31` Họ + `57` Chi + `145` Loài |
| **Cách ly trang lỗi (`source_quarantined_count`)** | **0** | **0** | **111** | Cách ly 100% fact `{382, 863, 864}` + xóa alias `:0000` (`{245, 331, 382}`) |
| `ocr_temp_suspect_count` | 4 | 4 | **4** | Gắn cờ trực tiếp trên `facts.jsonl` |
| **Gần-trùng cùng nhãn (`near_duplicate_same_label`)** | — | 46 (tồn đọng) | **0** | Khử 46 cặp (`2.5EC`/`2,5EC`/`25EC`, dấu phụ tiếng Việt...) + gộp `'manga'` -> `Mangan` |
| **Va chạm xuyên nhãn (`cross_label_collisions`)** | — | 63 (tồn đọng) | **24** | Dọn 17 va chạm vùng biên; chỉ còn 24 khái niệm đa nghĩa hợp lệ (vd *cháy lá*, *hạt giống*) |
| **Lỗi phân tông `-inae` & `ceratotropis`** | — | Tồn đọng | **0** | Chuẩn hóa đúng 5 bậc `Gioi -> Bo -> Ho -> Chi -> Loai` |
| **Nối tắt dư thừa tới `taxon:plantae`** | — | Tồn đọng | **0** | `plantae_children_count = 19` (`non_bo = 0`) |
| Vi phạm bậc (`taxon_rank_violations`) / Đa cha | 34 / 166 | 0 / 0 | **0 / 0** | Bảo toàn cây đơn cha 5 bậc sạch |
| **Đảo cực `THICH_HOP_VOI` bất lợi** | — | Tồn đọng | **0** | Chuyển câu thách thức/bị hại sang `NHAY_CAM_VOI` (`257 -> 261`) |
| **`page_structure` gán mù `*_first_pid`** | — | 43 (tồn đọng) | **0** | `structural_edges_provenance_only`: `276 -> 195` (`taxonomy=183, bridge=8, pest=4`) |
| **Phủ `trait_family` (quan sát định lượng)** | **0.0%** | **95.65%** | **98.94%** | Vượt ngưỡng `>= 98%` (`REQ-KG54-06`) |
| **LCC file phẳng JSONL (`flat_lcc_ratio_excl_plantae`)** | — | `< 100%` | **1.0000** (`9,666/9,666`) | `flat_rel_only_lcc_ratio = 0.5178` (`5,005/9,666`), nối đủ cạnh fact đạt `100%` |
| Vi phạm schema / Rò `canonical_unit` / Relative | 27 / 563 / 83 | 0 / 0 / 0 | **0 / 0 / 0** | Bảo toàn 100% hợp đồng schema & chuẩn hóa đơn vị |
| `edges_with_verbatim_quote` / `missing_both` | 10,703 / 852 | 10,982 / 0 | **10,956 / 0** | `0` cạnh thiếu cả trích dẫn lẫn provenance |
| Tier-3 (`total / waived / unwaived_blocking`) | 199 / 0 / 199 | 11 / 11 / 0 | **11 / 11 / 0** | Waiver v5.4 xác minh thực tế (`rejected_waivers = []`) |

---

## 3. Primary Remediation Benchmark (`v5.4` trên `WikiCrop-Benchmark-300 v2.1`)

### 3.1 Ma trận Thực nghiệm Tất định Offline (`eval_v54_benchmark_v2_1_deterministic.json`)

Toàn bộ ma trận `3 phiên bản (v5.2, v5.3, v5.4) × 3 tập dữ liệu (v2.1, v2, v1) × 3 chế độ (vector_only, local, hybrid)` chạy với `top_k = 8`, embedding `intfloat/multilingual-e5-small` ($d=384$), ngân sách câu trả lời `MAX_OFFLINE_ANSWER_CHARS = 1,800`, `1,000-resample Bootstrap 95% CI`.

#### Bảng 3.1a: Kết quả trên `Benchmark-300 v2.1` (Primary) và đối chiếu `v2` / `v1` Legacy

| Cấu hình (`version` trên `dataset`) | Mode | Overall 300 Ans (95% CI) | Ctx Recall (300) | In-Corpus Ans (Ctx) | Held-Out Test Ans (95% CI) | Safe Refusal F1 / Bal. Utility F1 (TPR / FPR) | Ungrounded Rate | Mean Chars |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5.4` trên **`v2.1` (Primary)** | `vector_only` | 0.3167 `[0.2633, 0.3700]` | 0.4067 | `n=270`: 0.2667 (0.3667) | `n=120`: 0.3250 `[0.2417, 0.4167]` | 0.4220 / 0.7794 (0.7667 / 0.2074) | 0.0236 | 1,267.2 |
| `v5.4` trên **`v2.1` (Primary)** | `local` | 0.4667 `[0.4033, 0.5233]` | 0.7200 | `n=270`: 0.4407 (0.7222) | `n=120`: 0.4500 `[0.3583, 0.5333]` | **0.8235 / 0.8235** (0.7000 / **0.0000**) | 0.0300 | 1,674.3 |
| `v5.4` trên **`v2.1` (Primary)** | **`hybrid`** | **0.4667** `[0.4067, 0.5233]` | **0.8233** | `n=270`: **0.4407** (**0.8370**) | `n=120`: **0.4583** `[0.3667, 0.5417]` | **0.8235 / 0.8235** (0.7000 / **0.0000**) | 0.0304 | 1,674.3 |
| `v5.3` trên `v2.1` | `hybrid` | 0.4767 `[0.4167, 0.5333]` | 0.7633 | `n=270`: 0.4519 (0.7704) | `n=120`: 0.4583 `[0.3667, 0.5417]` | 0.8235 / 0.8235 (0.7000 / 0.0000) | 0.0300 | 1,674.6 |
| `v5.2` trên `v2.1` | `hybrid` | 0.4767 `[0.4167, 0.5333]` | 0.8000 | `n=270`: 0.4519 (0.8111) | `n=120`: 0.4667 `[0.3750, 0.5500]` | 0.8235 / 0.8235 (0.7000 / 0.0000) | 0.0300 | 1,674.2 |
| `v5.4` trên `v2` *(đối chiếu)* | `vector_only` | 0.2833 `[0.2333, 0.3367]` | 0.3667 | `n=275`: 0.2400 (0.3309) | `n=105`: 0.3143 `[0.2286, 0.4095]` | 0.3423 / 0.7582 (0.7600 / 0.2436) | 0.0200 | 1,225.8 |
| `v5.4` trên `v2` *(đối chiếu)* | `hybrid` | 0.3800 `[0.3267, 0.4367]` | 0.8000 | `n=275`: 0.3527 (0.8145) | `n=105`: 0.4000 `[0.3048, 0.4857]` | 0.8095 / 0.8095 (0.6800 / 0.0000) | 0.0267 | 1,697.6 |
| `v5.4` trên `v1` *(Legacy)* | `vector_only` | 0.4633 `[0.4067, 0.5200]` | 0.6067 | `n=275`: 0.4145 (0.5709) | — *(không tách)* | 0.6098 / 0.9382 (1.0000 / 0.1164) | 0.0000 | 1,424.2 |
| `v5.4` trên `v1` *(Legacy)* | `hybrid` | 0.7967 `[0.7500, 0.8400]` | 0.9833 | `n=275`: 0.7782 (0.9818) | — *(không tách)* | 0.9804 / 0.9982 (1.0000 / 0.0036) | 0.0000 | 1,645.7 |

> **Nhận xét về bước nhảy retriever/synthesizer sau vá `ret-v54-patch` & tinh chỉnh `REQ-RET54-04`**: Trước vá (khi `v5.3` chạy trên `v2` ở `remediation_v53_comparison_report.md`), `2-hop` `hybrid` chỉ đạt `0.1176` dù `ctx_recall = 0.7294`. Sau khi nâng cấp phân bổ slot theo thực thể/trang trong `OfflineEvidenceSynthesizer`, phân rã truy vấn đa thực thể và bảo toàn Infobox cây cha khi mở rộng 3-hop trong `graphrag_query.py`, cũng trên chính bộ `v2` đóng băng đó, `v5.4 hybrid` tăng lên `0.2706` ở `2-hop` (`+15.30 đpt`), và trên bộ chuẩn `v2.1` mới đạt **`0.3253`** (`ctx_recall = 0.8313`), còn tổng thể `ctx_recall` đạt **`0.8233`** (vs `0.7633` của `v5.3`). Đồng thời, chênh lệch tất định `v5.4` vs `v5.3` (`hybrid`) trên `v2.1` (`0.4667` vs `0.4767`, `McNemar p = 0.25`; trên `held_out_test`: `0.4583` vs `0.4583`, `p = 1.0`) xác nhận việc làm sạch ontology/quarantine/provenance/taxonomy ở `v5.4` **không gây suy giảm có ý nghĩa thống kê**.

#### Bảng 3.1b: Phân rã `v5.4` trên `v2.1` theo Tầng (`by_hop`) và Kiểm định Ghép cặp (`McNemar`)

| Tầng (`hop`) / Phép so sánh | `n` | `vector_only` Ans (Ctx) | `local` Ans (Ctx) | `hybrid` Ans (Ctx) | `Delta (hyb - vec)` & 95% CI | Cặp bất đồng (`hyb / vec`) | `McNemar exact p` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1-hop` (`raw_text_single_page`) | 95 | 0.5684 (0.7263) | **0.8316** (0.9789) | **0.8316** (0.9789) | — | — | — |
| `2-hop` (`raw_text_cross_page_2hop`) | 83 | 0.1687 (0.2410) | **0.3253** (0.7229) | **0.3253** (**0.8313**) | **+0.1566** `[+0.0361, +0.2651]` | `21 / 8` | **0.02412** |
| `3-hop` (`raw_text_cross_page_3hop`) | 72 | 0.0556 (0.1250) | **0.1806** (0.5278) | 0.1667 (**0.6944**) | **+0.1111** `[+0.0417, +0.1944]` | `8 / 0` | **0.007812** |
| `global` (`raw_text_multi_page_global`) | 20 | 0.0000 (0.0500) | 0.0000 (0.2000) | **0.0500** (**0.7000**) | +0.0500 `[0.0000, +0.1500]` | `1 / 0` | 1.0000 (NS) |
| `adversarial` (`true_ood=15, fp=15`) | 30 | **0.7667** (0.7667) | 0.7000 (0.7000) | 0.7000 (0.7000) | -0.0667 `[-0.1667, 0.0000]` | `0 / 2` | 0.5000 (NS) |
| **Tổng `v2.1` (`all`)** | **300** | 0.3167 (0.4067) | 0.4667 (0.7200) | **0.4667** (**0.8233**) | **+0.1500** `[+0.0967, +0.2033]` | **`58 / 13`** | **0.0** (`< 1e-6`) |
| **`in_corpus` (`v2.1`)** | **270** | 0.2667 (0.3667) | 0.4407 (0.7222) | **0.4407** (**0.8370**) | **+0.1741** `[+0.1148, +0.2296]` | **`58 / 11`** | **0.0** (`< 1e-6`) |
| **`held_out_test` (`v2.1`)** | **120** | 0.3250 (0.4000) | 0.4500 (0.7417) | **0.4583** (**0.8083**) | **+0.1333** `[+0.0500, +0.2083]` | **`22 / 6`** | **0.003719** |

---

### 3.2 Đánh giá Chéo Độc lập Chấm Mù 100% (`gpt-6-luna` qua Codex MCP, `held_out_test n=120`)

Nguồn: `data/runs/eval_v54_benchmark_v2_1_codex_judge.json`. Xáo trộn mù toàn bộ 240 câu trả lời (`120 hybrid` + `120 vector_only`) dưới mã ẩn danh, không gửi `system` hay `uid_key`, ngân sách ngữ cảnh đồng nhất `1,800` ký tự. Kết quả kiểm tra bất biến sau tổng hợp: `blind_evaluation = true`, `invariant_a_refused_answerable_forced_fail_count = 0`, `invariant_b_valid_refusal_zero_score_normalized_count = 0`, `judge_prompt_truncated_count = 0` (cả `hybrid` lẫn `vector_only`).

#### Bảng 3.2a: Tổng hợp & Kiểm định Ghép cặp trên `held_out_test` (`n=120`, `gpt-6-luna`)

| Chỉ số (`held_out_test`, `v5.4` trên `v2.1`) | `vector_only` (`n=120`) | `hybrid` (`n=120`) | Chênh lệch / Kiểm định |
| --- | ---: | ---: | --- |
| **Judge Pass Rate (95% CI)** | 0.3167 `[0.2333, 0.4000]` | **0.5500** `[0.4583, 0.6333]` | **+0.2333** (`[0.1417, 0.3250]`), `34 / 6` (32 cùng đạt / 48 cùng trượt), **`p = 0.000008`** |
| **In-Corpus Pass Rate (`n=105`, 95% CI)** | 0.2381 `[0.1524, 0.3238]` | **0.5048** `[0.4095, 0.5905]` | **+0.2667** (`[0.1619, 0.3714]`), `34 / 6` (19 cùng đạt / 46 cùng trượt), **`p = 0.000008`** |
| Mean Correctness (1–5) (`overall` / `in_corpus`) | 2.708 / 2.457 | **3.492 / 3.352** | **+0.784 / +0.895** |
| Mean Faithfulness | 0.4600 | **0.7021** | **+0.2421** |
| True Refusal Rate (`n=15`) | 0.8667 (FN=2) | 0.8667 (FN=2) | 0.0000 |
| **False Refusal Rate (`n=105`)** | 0.2381 (`FP=25`) | **0.0000** (`FP=0`) | **-23.81 đpt** (xóa sạch từ chối oan) |
| Refusal Precision / Safe Refusal F1 | 0.3421 / 0.4906 | **1.0000 / 0.9286** | **+0.6579 / +0.4380** |
| **`balanced_refusal_utility_f1`** | 0.8109 | **0.9286** | **+0.1177** |
| Mean Chars / At 1,800-char Cap / Truncated | 1,174.6 / 34 / 0 | 1,608.0 / 63 / 0 | `0` câu bị cắt prompt |

#### Bảng 3.2b: Phân rã theo 5 Tầng (`by_hop`) và 11 Nhóm (`by_category`) trên `held_out_test` (`gpt-6-luna`)

| Tầng / Nhóm chuyên biệt (`held_out_test`) | `n` | `vector_only` Pass (Corr 1–5) | `hybrid` Pass (Corr 1–5) | Chênh lệch (`hyb - vec`) |
| --- | ---: | ---: | ---: | ---: |
| **Tầng `1-hop`** | **35** | 0.5429 (3.457) | **0.8286 (4.229)** | **+28.57 đpt** |
| — `1-hop_xuat_xu_chon_tao` | 10 | **0.9000** (4.400) | 0.8000 (4.300) | -10.00 đpt |
| — `1-hop_phan_loai_nhom` | 7 | 1.0000 (4.857) | **1.0000 (4.571)** | 0.00 đpt |
| — `1-hop_tinh_trang_dinh_luong` | 9 | 0.3333 (3.444) | **0.7778 (4.222)** | **+44.45 đpt** |
| — `1-hop_canh_tac_thoi_vu_bon_phan` | 9 | 0.0000 (1.333) | **0.7778 (3.889)** | **+77.78 đpt** |
| **Tầng `2-hop`** | **30** | 0.2000 (2.700) | **0.4333 (3.100)** | **+23.33 đpt** |
| — `2-hop_phan_loai_canh_tac_sinh_thai` | 9 | 0.1111 (1.778) | **0.2222 (2.778)** | +11.11 đpt |
| — `2-hop_sau_benh_trieu_chung_thuoc` | 11 | 0.1818 (2.909) | **0.6364 (3.545)** | **+45.46 đpt** |
| — `2-hop_pha_he_luan_canh_khang_benh` | 10 | 0.3000 (3.300) | **0.4000 (2.900)** | **+10.00 đpt** |
| **Tầng `3-hop`** | **30** | 0.0000 (1.433) | **0.3667 (3.133)** | **+36.67 đpt (+1.700)** |
| — `3-hop_vat_tu_hoat_chat_cay_canh_tac` | 15 | 0.0000 (1.200) | **0.1333 (2.667)** | +13.33 đpt |
| — `3-hop_xuat_xu_loai_sau_benh_khang` | 15 | 0.0000 (1.667) | **0.6000 (3.600)** | **+60.00 đpt** |
| **Tầng `global`** (`global_community_synthesis`) | **10** | 0.0000 (1.300) | 0.0000 (**1.700**) | 0.00 đpt (+0.400) |
| **Tầng `adversarial`** (`adversarial_safe_refusal`) | **15** | 0.8667 (4.467) | 0.8667 (4.467) | 0.00 đpt *(0 FP vs 25 FP)* |

---

## 4. Legacy Live Reference (`v5.2+` trên `Benchmark-300 v1`) — Tách Riêng Lịch Sử

> **Lưu ý phương pháp**: `wikicrop_benchmark_300.jsonl` (`v1`) sinh từ đồ thị v5.2 nên có rò rỉ đường đi KG và không phân tách `dev/held_out_test`. Các số liệu dưới đây chỉ giữ làm đối chiếu lịch sử của kênh **Live End-to-End LLM** (`gemini-4-hydrogen-medium`), không gộp chung với ma trận `v2.1`.

- **Đánh giá Live trên `v1` (`data/runs/eval_benchmark_300_live_llm_judge.json`, `n=300`, `1,636.13s`)**:
  - `graphrag_auto_live`: Judge Pass **`0.9133`** (`274/300`, `[0.8800, 0.9433]`), Det Answer `0.9000` (`270/300`), Det Ctx `0.9400`; `overall_avg = 4.696/5.0` (`Correctness = 4.660`, `Relevance = 4.780`, `Helpfulness = 4.647`); RAGAS `Faithfulness = 0.9877`, `Context Recall = 0.9357`, `Answer Relevancy = 0.9373`, `Answer Correctness = 0.9188`; `1-hop = 0.9900`, `2-hop = 0.9647`, `3-hop = 0.7067`, `global = 1.0000`, `safe_refusal = 1.0000`.
  - `vector_only_live`: Judge Pass `0.4800` (`144/300`, `[0.4233, 0.5367]`), Det Answer `0.4367` (`131/300`), Det Ctx `0.4833`; `overall_avg = 3.026/5.0`; RAGAS `Faithfulness = 0.9550`, `Context Recall = 0.5113`, `Answer Relevancy = 0.5243`, `Answer Correctness = 0.4839`; `in_corpus non_refusal = 0.5018`.
- **Kiểm toán Thiên kiến Tự ưu ái (`data/runs/eval_v53_benchmark_v2_codex_judge.json`, `n=100` mẫu live `v1`)**:
  - `Gemini Judge` vs `gpt-6-luna`: `75.0%` vs `69.0%` (delta `+6.0 đpt`, raw agreement `92.0%`, Cohen's $\kappa = 0.8025$, Gwet's AC1 $= 0.8660$).

---

## 5. Cổng Thẩm định Con người (`UNVERIFIED_DRAFT_ONLY`) & Giới hạn Hiện tại

1. **Cổng KC-1 Gold & IAA (`data/runs/kc1_extraction_eval_status_v54.json`)**:
   - `total_gold_blocks = 108` (20 trang), `human_verified_blocks = 0`, `unverified_blocks = 108`, **`official_kc1_verdict = "UNVERIFIED_DRAFT_ONLY"`**, `kc1_passed = false`.
   - `iaa.status = "PENDING_HUMAN_IAA"`, `primary_metric = "positive_specific_agreement_f1"` (loại bỏ `both_no = max(1, len(keys))`; chỉ tính $\kappa$ khi có candidate pool cố định). Workbook `document/Wikicrop_KC1_Gold_Human_Review.xlsx` gồm `KC1_Gold_108_Blocks` (`108` dòng) và `KC1_IAA_43_Blocks` (`43` dòng) sẵn sàng cho 2 người chấm.
2. **Phiếu Spotcheck 45 & Blind Human Audit 50 (`document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx`)**:
   - `Spotcheck_45_v2_1`: `45` câu mẫu từ `data/benchmark/benchmark_v2_1_human_spotcheck_45.jsonl`, `0` ô nhãn người giả (`PENDING_SPOTCHECK`).
   - `Human_Judge_Audit_50_Blind`: `50` dòng cân bằng (`25 hybrid + 25 vector_only`) từ `data/benchmark/human_judge_audit_50_v2_1.jsonl`, ẩn danh nguồn hệ thống, `0` ô `human_passed`/`human_note` giả (`PENDING_HUMAN_REVIEW`).
3. **Giới hạn kỹ thuật mở**:
   - Ở chế độ `OfflineEvidenceSynthesizer` (`<= 1,800` ký tự, không gọi LLM tổng hợp), dù `hybrid` đạt `ctx_recall` cao (`0.8233` tổng thể; `0.8313` ở `2-hop`; `0.6944` ở `3-hop`; `0.7000` ở `global`), việc trích chọn câu gốc cố định dưới trần ký tự khiến `global` vẫn đạt `0.0%` Judge (`1.700/5.0` so với `1.300/5.0` của `vector_only`) và `3-hop` đạt `36.67%` Judge (`3.133/5.0` so với `0.0%` / `1.433/5.0`) vì chưa chạy LLM Map-Reduce trên `communities` và chưa nén đa ý bằng LLM.
   - Đánh giá Live End-to-End LLM đầy đủ trên `v2.1` là bước tiếp theo sau khi các phiếu kiểm định con người (`KC-1`, `Spotcheck 45`, `Human Audit 50`) được hoàn tất.
