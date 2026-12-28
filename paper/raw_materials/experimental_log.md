# Experimental Log (`experimental_log.md`)

> **Nguồn kiểm chứng bắt buộc**: Toàn bộ số liệu trong tài liệu này trích xuất trực tiếp từ các tệp JSON trên đĩa trong `c:\Users\Admin\Desktop\wikicrop\data\runs\` và `c:\Users\Admin\Desktop\wikicrop\data\benchmark\`. Số liệu được tách bạch thành 3 kênh: **(1) Primary Remediation `v5.4` trên `Benchmark-300 v2.1`**, **(2) Legacy Live Reference `v5.2+` trên `v1`**, và **(3) Human Audit Draft Gates (`UNVERIFIED_DRAFT_ONLY`)**.

---

## 1. Snapshot Đồ thị `WikiCrop-KG v5.4` & Kiểm toán Cấu trúc (`v5.2 -> v5.3 -> v5.4`)

Nguồn: `data/runs/wikicrop-run-v5.4_metrics.json`, `data/runs/audit_kg_v54.json`, `data/runs/audit_kg_v53.json`, `data/runs/audit_kg_v52_baseline.json`, `data/runs/triage_report_v54.json`.

- **Run ID / Schema**: `wikicrop-run-v5.4` / `wikicrop-v5.4-graphrag` (`data/graphrag_index_v54/`).
- **Mô hình Embedding**: `transformers:intfloat/multilingual-e5-small` ($d = 384$).
- **Quy mô Đồ thị Neo4j & Chỉ mục Cục bộ `v5.4`**:
  - Trang nguồn (`TaiLieuNguon`): `422` (`0` trang thiếu); Đoạn văn bản (`DoanVanBan`): `4.932`.
  - Thực thể miền (`entities_domain`): `9.667` (`9.666` ngoài `taxon:plantae`): `CayTrong`: `145`, `GiongCay`: `718`, `NhomCay`: `13`, `PhanNhomGiong`: `221`, `PhanLoaiSinhHoc`: `255` (`1` Giới + `21` Bộ + `31` Họ + `57` Chi + `145` Loài), `TinhTrang`: `3.059`, `DieuKienMoiTruong`: `908`, `CongDungSanPham`: `917`, `DiaDanh`: `564`, `SanPhamVatTu`: `700`, `GiaiDoanSinhTruong`: `571`, `SauBenh`: `436`, `TrieuChung`: `352`, `HoatChatDuongChat`: `349`, `TacGiaDonVi`: `315`, `BoPhanCay`: `91`, `TaiNguyenGen`: `53`.
  - Dữ kiện N-ary (`facts_total`): `14.144` (`QuanSatTinhTrang`: `9.835`, `BuocCanhTac`: `3.806`, `HuongDanDacTri`: `503`, trong đó `174` gắn trực tiếp `HoatChatDuongChat`).
  - Tổng nút miền + dữ kiện (`domain_total_nodes_incl_facts_excl_plantae`): `23.810` (`23.811` gồm `Plantae`); Cộng đồng Louvain (`communities`): `30`; Quan hệ audit (`relationships.jsonl`): `11.151` (`CO_TRIEU_CHUNG = 424`, `CO_GIAI_DOAN = 286`, chỉ còn `71` `LIEN_QUAN_DEN` khác loại); Tổng cạnh Neo4j (`edges`): `85.071`.
  - Phủ dẫn chứng (`gate1_citation_coverage`): `14.144 / 14.144` (`100.0%`, `14.188` cạnh `CHUNG_MINH_BOI`).
  - Phân rã quy đổi đơn vị (`9.835` `QuanSatTinhTrang`): `non_numeric = 4.919`, `canonical = 3.777`, `raw_only = 994`, `assumed_canonical = 50`, `unconverted = 95`; `conflict_flag_count = 229`, `non_numeric_conflict_count = 0`.
- **Cổng Kiểm toán `audit_kg_v54.json` (tất cả đều ĐẠT)**:
  - `source_quarantined_count = 111` (cách ly 100% fact trang `{382, 863, 864}` + xóa 100% alias/cạnh `:0000` nhiễm chéo ở `{245, 331, 382, 863, 864}`); `ocr_temp_suspect_count = 4`.
  - `taxon_rank_violations = 0`, `subtribe_rank_violations = 0`, `taxa_with_multiple_parents = 0`, `redundant_plantae_links = 0` (`plantae_children_count = 19`, `non_bo_plantae_children = 0`).
  - `same_label_duplicate_names = 0`, `near_duplicate_same_label = 0` (đã gộp `'manga'` -> `Mangan`), `cross_label_collisions = 24` (dọn `17` va chạm vùng biên, chỉ còn đa nghĩa hợp lệ), `crops_non_crop_concepts = 0`, `crops_untranslated_english_ten = 0`, `subgroups_matching_crop_names = 0`, `nhom_cay_excess_over_14 = 0` (`13` nhóm).
  - `quant_facts_trait_family_coverage = 0.9894` (`98,94%`, tăng từ `0,0%` ở `v5.2` và `95,65%` ở `v5.3`).
  - `schema_violations = 0`, `unconverted_or_raw_with_canonical_unit = 0`, `unmarked_relative_observations = 0`, `adverse_thich_hop_voi_inversions = 0` (`NHAY_CAM_VOI` tăng `257 → 261`, `THICH_HOP_VOI` giảm `1.242 → 1.235`), `unverified_page_structure_edges = 0`.
  - `edges_with_verbatim_quote = 10.956`, `structural_edges_provenance_only = 195` (`taxonomy_backbone = 183`, `page_context_bridge = 8`, `pesticide_guidance_structure = 4`), `edges_without_quote_or_provenance = 0`.
  - `flat_lcc_ratio_excl_plantae = 1.0` (`9.666 / 9.666`, so với `flat_rel_only_lcc_ratio_excl_plantae = 0.5178` [`5.005 / 9.666`]).
  - `tier3_total = 11`, `tier3_quarantined_waived = 11`, `unwaived_tier3_blocking = 0`, `rejected_waivers = []`; `triage_summary`: `tier1_auto_fixes = 2.814`, `tier2_clusters = 261`, `tier3_blocking = 11`.

---

## 2. Đặc tả Bộ Chuẩn `WikiCrop-Benchmark-300 v2.1` (`data/benchmark/wikicrop_benchmark_300_v2_1.jsonl`)

- Sinh 100% từ dữ liệu gốc Stage-1 (`pages.jsonl`, `text_units.jsonl`), **0 phụ thuộc KG**, loại bỏ 5 trang lỗi `{245, 331, 382, 863, 864}`.
- Tổng **`300` câu hỏi** phủ **`231` trang phân biệt**, tách rạch ròi **`dev = 180`** (`141` trang) và **`held_out_test = 120`** (`90` trang) với **`0` giao thoa trang**.
- **Phân bố 5 tầng (`dev / held_out_test`)**:
  - `1-hop`: `95` (`60 / 35`) — `xuat_xu_chon_tao`: `28` (`18/10`), `phan_loai_nhom`: `19` (`12/7`), `tinh_trang_dinh_luong`: `24` (`15/9`), `canh_tac_thoi_vu_bon_phan`: `24` (`15/9`).
  - `2-hop`: `83` (`53 / 30`) — `phan_loai_canh_tac_sinh_thai`: `25` (`16/9`), `sau_benh_trieu_chung_thuoc`: `30` (`19/11`), `pha_he_luan_canh_khang_benh`: `28` (`18/10`).
  - `3-hop`: `72` (`42 / 30`) — `vat_tu_hoat_chat_cay_canh_tac`: `36` (`21/15`), `xuat_xu_loai_sau_benh_khang`: `36` (`21/15`); **`58/72` (`80,56%`)** câu `3-hop` ẩn cầu nối trung gian (`hidden_bridge = True`).
  - `global`: `20` (`10 / 10`) — `global_community_synthesis`.
  - `adversarial`: `30` (`15 / 15`) — **`15 true_ood`** (`8 dev / 7 test`) + **`15 false_premise`** (`7 dev / 8 test`).

---

## 3. Primary Remediation: Ma trận Tất định Offline (`data/runs/eval_v54_benchmark_v2_1_deterministic.json`)

Ngân sách đồng nhất `MAX_OFFLINE_ANSWER_CHARS = 1.800`, `top_k = 8`, `1.000-resample Bootstrap 95% CI`.

- **`v5.4` trên `v2.1` (`n=300`)**:
  - `vector_only`: `answer_pass = 0.3167` (`[0.2633, 0.3700]`), `ctx_pass = 0.4067`, `in_corpus (270) = 0.2667` (ctx `0.3667`, `non_ref = 0.7926`), `held_out (120) = 0.3250` (`[0.2417, 0.4167]`), `safe_refusal_f1 = 0.4220`, `balanced_refusal_utility_f1 = 0.7794` (`TPR=0.7667` [OOD `0.8667`, FP `0.6667`], `FPR=0.2074`, `FN=7, FP=56`), `ungrounded = 0.0236`, `mean_chars = 1.267,2`.
  - `local`: `answer_pass = 0.4667` (`[0.4033, 0.5233]`), `ctx_pass = 0.7200`, `in_corpus (270) = 0.4407` (ctx `0.7222`, `non_ref = 1.0`), `held_out (120) = 0.4500` (`[0.3583, 0.5333]`, ctx `0.7417`), `safe_refusal_f1 = 0.8235`, `balanced_refusal_utility_f1 = 0.8235` (`TPR=0.7000` [OOD `0.7333`, FP `0.6667`], `FPR=0.0`, `FN=9, FP=0`), `ungrounded = 0.0300`, `mean_chars = 1.674,3`.
  - `hybrid`: `answer_pass = 0.4667` (`[0.4067, 0.5233]`), `ctx_pass = 0.8233` (`[0.7767, 0.8633]`), `in_corpus (270) = 0.4407` (ctx `0.8370`, `non_ref = 1.0`), `held_out (120) = 0.4583` (`[0.3667, 0.5417]`, ctx `0.8083`), `safe_refusal_f1 = 0.8235`, `balanced_refusal_utility_f1 = 0.8235` (`TPR=0.7000`, `FPR=0.0`), `ungrounded = 0.0304`, `mean_chars = 1.674,3`.
- **`v54_on_v2_1` theo tầng (`vector_only` / `local` / `hybrid` `answer_pass (ctx_recall)`)**:
  - `1-hop` (`95`): `0.5684 (0.7263)` / `0.8316 (0.9789)` / `0.8316 (0.9789)`
  - `2-hop` (`83`): `0.1687 (0.2410)` / `0.3253 (0.7229)` / `0.3253 (0.8313)`
  - `3-hop` (`72`): `0.0556 (0.1250)` / `0.1806 (0.5278)` / `0.1667 (0.6944)`
  - `global` (`20`): `0.0000 (0.0500)` / `0.0000 (0.2000)` / `0.0500 (0.7000)`
  - `adversarial` (`30`): `0.7667 (0.7667)` / `0.7000 (0.7000)` / `0.7000 (0.7000)`
- **Kiểm định ghép cặp trên `v2.1` (`McNemar exact p`)**:
  - `v54` `hybrid` vs `vector_only` (all `300`): `+0.1500` (`[0.0967, 0.2033]`, `58/13`, `p = 0.0`).
  - `v54` `hybrid` vs `vector_only` (`held_out 120`): `+0.1333` (`[0.0500, 0.2083]`, `22/6`, `p = 0.003719`).
  - `v54` `hybrid` vs `vector_only` (`in_corpus 270`): `+0.1741` (`[0.1148, 0.2296]`, `58/11`, `p = 0.0`).
  - `v54` `hybrid` vs `vector_only` (`2-hop 83`): `+0.1566` (`[0.0361, 0.2651]`, `21/8`, `p = 0.02412`).
  - `v54` `hybrid` vs `vector_only` (`3-hop 72`): `+0.1111` (`[0.0417, 0.1944]`, `8/0`, `p = 0.007812`).
  - `v54` vs `v53` (`hybrid`, `v2.1` all / `held_out`): `-0.0100` (`p = 0.25`) / `0.0` (`p = 1.0`).
- **Đối chiếu `v2` & `v1` (cùng ma trận `eval_v54_benchmark_v2_1_deterministic.json`)**:
  - `v54_on_v2`: `vector_only` `0.2833` (ctx `0.3667`), `local` `0.3767` (ctx `0.6867`), `hybrid` `0.3800` (ctx `0.8000`, `held_out 105 = 0.4000`, `2-hop = 0.2706`).
  - `v54_on_v1` (Legacy): `vector_only` `0.4633` (ctx `0.6067`), `local` `0.7900` (ctx `0.9833`), `hybrid` `0.7967` (ctx `0.9833`).

---

## 4. Primary Remediation: Giám khảo Độc lập Chấm Mù 100% (`gpt-6-luna`, `data/runs/eval_v54_benchmark_v2_1_codex_judge.json`)

- **Bất biến & kiểm soát cắt cụt (`held_out_test n=120`)**: `judge_model = "gpt-6-luna"`, `blind_evaluation = true`, `invariant_a_refused_answerable_forced_fail_count = 0`, `invariant_b_valid_refusal_zero_score_normalized_count = 0`, `judge_prompt_truncated_count = 0` cho cả `hybrid` và `vector_only` (`max_answer_char_budget = 1.800`).
- **`vector_only` (`n=120`)**: `judge_pass_rate = 0.3167` (`[0.2333, 0.4000]`), `in_corpus (105) = 0.2381` (`[0.1524, 0.3238]`), `mean_correctness_1_5 = 2.708` (`in_corpus = 2.457`), `mean_faithfulness = 0.4600`, `mean_candidate_answer_chars = 1.174,6` (`at_cap = 34`), `true_refusal_rate = 0.8667` (`FN = 2`), `false_refusal_rate = 0.2381` (`FP = 25`), `refusal_precision = 0.3421`, `safe_refusal_f1 = 0.4906`, `balanced_refusal_utility_f1 = 0.8109`.
- **`hybrid` (`n=120`)**: `judge_pass_rate = 0.5500` (`[0.4583, 0.6333]`), `in_corpus (105) = 0.5048` (`[0.4095, 0.5905]`), `mean_correctness_1_5 = 3.492` (`in_corpus = 3.352`), `mean_faithfulness = 0.7021`, `mean_candidate_answer_chars = 1.608,0` (`at_cap = 63`), `true_refusal_rate = 0.8667` (`FN = 2`), `false_refusal_rate = 0.0` (`FP = 0`), `refusal_precision = 1.0`, `safe_refusal_f1 = 0.9286`, `balanced_refusal_utility_f1 = 0.9286`.
- **Kiểm định ghép cặp (`hybrid` vs `vector_only`)**:
  - `all_120`: `delta = +0.2333`, `95% CI [0.1417, 0.3250]`, `34 / 6` (`32` both pass / `48` both fail), `p_value_mcnemar = 0.000008`.
  - `in_corpus_105`: `delta = +0.2667`, `95% CI [0.1619, 0.3714]`, `34 / 6` (`19` both pass / `46` both fail), `p_value_mcnemar = 0.000008`.
- **Theo 5 tầng (`by_hop`: `vector_only` vs `hybrid` `pass / corr`)**:
  - `1-hop` (`35`): `0.5429 (3.457)` vs `0.8286 (4.229)`
  - `2-hop` (`30`): `0.2000 (2.700)` vs `0.4333 (3.100)`
  - `3-hop` (`30`): `0.0000 (1.433)` vs `0.3667 (3.133)`
  - `adversarial` (`15`): `0.8667 (4.467)` vs `0.8667 (4.467)`
  - `global` (`10`): `0.0000 (1.300)` vs `0.0000 (1.700)`
- **Theo 11 nhóm (`by_category`: `vector_only` vs `hybrid` `pass / corr`)**:
  - `1-hop_xuat_xu_chon_tao` (`10`): `0.9000 (4.400)` vs `0.8000 (4.300)`
  - `1-hop_phan_loai_nhom` (`7`): `1.0000 (4.857)` vs `1.0000 (4.571)`
  - `1-hop_tinh_trang_dinh_luong` (`9`): `0.3333 (3.444)` vs `0.7778 (4.222)`
  - `1-hop_canh_tac_thoi_vu_bon_phan` (`9`): `0.0000 (1.333)` vs `0.7778 (3.889)`
  - `2-hop_phan_loai_canh_tac_sinh_thai` (`9`): `0.1111 (1.778)` vs `0.2222 (2.778)`
  - `2-hop_sau_benh_trieu_chung_thuoc` (`11`): `0.1818 (2.909)` vs `0.6364 (3.545)`
  - `2-hop_pha_he_luan_canh_khang_benh` (`10`): `0.3000 (3.300)` vs `0.4000 (2.900)`
  - `3-hop_vat_tu_hoat_chat_cay_canh_tac` (`15`): `0.0000 (1.200)` vs `0.1333 (2.667)`
  - `3-hop_xuat_xu_loai_sau_benh_khang` (`15`): `0.0000 (1.667)` vs `0.6000 (3.600)`
  - `global_community_synthesis` (`10`): `0.0000 (1.300)` vs `0.0000 (1.700)`
  - `adversarial_safe_refusal` (`15`): `0.8667 (4.467)` vs `0.8667 (4.467)`

---

## 5. Legacy Live Reference (`v1`, `eval_benchmark_300_live_llm_judge.json`) & Human Audit Gates (`UNVERIFIED_DRAFT_ONLY`)

- **Legacy Live Reference (`v5.2+` trên `v1`, `gemini-4-hydrogen-medium`, tách riêng)**: `graphrag_auto_live` đạt `274/300 (0.9133)` Judge và `270/300 (0.9000)` tất định (`overall_avg = 4.696/5.0`, `Faithfulness = 0.9877`, `Context Recall = 0.9357`, `Answer Correctness = 0.9188`), vượt `vector_only_live` (`144/300 = 0.4800` Judge, `0.4367` tất định). Audit self-preference `n=100` (`eval_v53_benchmark_v2_codex_judge.json`): `Gemini 75.0%` vs `gpt-6-luna 69.0%` (`92.0%` agreement, `Gwet AC1 = 0.8660`).
- **Human Audit Draft Gates (`UNVERIFIED_DRAFT_ONLY`)**:
  - `kc1_extraction_eval_status_v54.json`: `total_gold_blocks = 108`, `human_verified_blocks = 0`, `official_kc1_verdict = "UNVERIFIED_DRAFT_ONLY"`, `kc1_passed = false`, `iaa.status = "PENDING_HUMAN_IAA"`, `primary_metric = "positive_specific_agreement_f1"`, workbook `document/Wikicrop_KC1_Gold_Human_Review.xlsx` (`108 + 43` dòng chưa chấm).
  - `document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx`: `Spotcheck_45_v2_1` (`45` dòng, `PENDING_SPOTCHECK`) và `Human_Judge_Audit_50_Blind` (`50` dòng cân bằng `25 hybrid + 25 vector_only`, `0` ô nhãn người giả, `PENDING_HUMAN_REVIEW`).

---

## 6. Kiểm toán Đồ thị `WikiCrop-KG v5.7` (`data/runs/audit_kg_v57.json`, `data/graphrag_index_v57/manifest.json`)

- **Schema / Embedding**: `wikicrop-v5.7-graphrag`, `transformers:intfloat/multilingual-e5-small` ($d = 384$).
- **Quy mô chỉ mục `v5.7`**:
  - Trang nguồn (`pages`): `422`; Đoạn văn (`text_units`): `4.932`.
  - Thực thể miền (`entities`): `9.455` thuộc `17` nhãn (`CayTrong`: `143`, `GiongCay`: `694`, `NhomCay`: `13`, `PhanNhomGiong`: `220`, `PhanLoaiSinhHoc`: `382`, `TinhTrang`: `3.048`, `CongDungSanPham`: `916`, `DieuKienMoiTruong`: `873`, `SanPhamVatTu`: `677`, `GiaiDoanSinhTruong`: `562`, `DiaDanh`: `538`, `SauBenh`: `385`, `TrieuChung`: `352`, `HoatChatDuongChat`: `276`, `TacGiaDonVi`: `252`, `BoPhanCay`: `88`, `TaiNguyenGen`: `36`).
  - Dữ kiện đa ngôi (`facts`): `14.142` (`QuanSatTinhTrang`: `9.835`, `BuocCanhTac`: `3.806`, `HuongDanDacTri`: `501`).
  - Quan hệ kiểm toán (`relationships`): `11.117` thuộc `28` loại (`BAO_GOM`: `1.919`, `DUNG_DE`: `1.326`, `THICH_NGHI_TAI`: `1.204`, `THICH_HOP_VOI`: `930`, `BI_HAI_BOI`: `896`, `THUOC_PHAN_LOAI`: `782`, `CO_XUAT_XU_TU`: `582`, `CHUA_HOAT_CHAT`: `539`, `DUOC_CHON_TAO_BOI`: `527`, `CO_TRIEU_CHUNG`: `429`, `CO_NGUON_GOC_TU`: `319`, `CO_GIAI_DOAN`: `305`, `CHIU_DUOC`: `283`, `KHANG`: `272`, `NHAY_CAM_VOI`: `268`, `LIEN_QUAN_DEN`: `115`, `DOI_CHUNG_VOI`: `80`, `LUAN_CANH_VOI`: `75`, `CUNG_CAP_DUONG_CHAT`: `66`, `CO_TAI_NGUYEN_GEN`: `49`, `CHONG_CHIU`: `48`, `XEN_CANH_VOI`: `38`, `LAM_GOC_GHEP_CHO`: `16`, `PHAT_SINH_TAI`: `16`, `TRUYEN_BOI`: `12`, `HO_TRO_CHAN_GIO`: `11`, `KE_NHIEM`: `8`, `CO_KY_CHU_PHU`: `2`).
  - Cụm cộng đồng Louvain (`communities`): `39`.
- **Chỉ số kiểm toán `audit_kg_v57.json`**:
  - Lỗi cấu trúc / phân loại / lược đồ / trùng lặp cùng nhãn / `remaining_nhiem_edges` / `entity_0oc_leaks` / `community_0oc_leaks` / `untyped_lien_quan_den`: đều bằng **`0`**.
  - Va chạm xuyên nhãn còn lại (`cross_label_collisions`): **`2`** (`fusarium`, `phomopsis` — đa nghĩa hợp lệ giữa `PhanLoaiSinhHoc` và `SauBenh`).
  - `edges_with_verbatim_quote = 10.641`, `structural_edges_provenance_only = 476`, `edges_missing_both_quote_and_provenance = 0`.
  - `quant_facts_trait_family_coverage = 0.9899` (`98,99%`).
  - `flat_lcc_ratio_excl_plantae = 1.0` (`9.454 / 9.454`).
  - `source_quarantined_count = 111`, `ocr_temp_suspect_count = 63`, `unwaived_tier3_blocking = 0`.

---

## 7. Đánh giá Trợ lý AI Cục bộ trên CPU (6 Hệ thống, Trọng tài Độc lập `gemini-4-hydrogen-high`)

Nguồn: `data/runs/eval_slm_arena_v57_v6_agy_judge.json`, `data/runs/eval_slm_arena_v57_v6_summary.md` và đối chứng cắt bỏ bộ lọc `data/runs/eval_slm_arena_v57_v6_filter_summary.md`.
- Chỉ mục: `data/graphrag_index_v57` | Tập kiểm tra độc lập: `120` câu | Tập đối kháng mới: `60` câu (`40` câu từ chối) | Chạy CPU 4 luồng (`llama-server`, `Q4_K_M`, dự phòng 3 tầng khi không có mô hình).

| Hệ thống | Size (MB) | Cold Start (ms) | Det Pass | Degraded Pass | Safe Refusal (Unseen60) | Route Acc | Budget Acc | Fidelity Accept | CPU Plan p50 (ms) | CPU Rewrite p50 (ms) | AGY Pass | Corr | Coh | Fid | Norm | Route (LLM) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `offline_deterministic` | 0.0 | 0.0 | 0.4500 | 0.3083 | 40/40 | 0.8083 | 0.4833 | 0.0000 | 0.0 | 0.0 | 0.4333 | 3.042 | 1.800 | 4.258 | 2.817 | 3.017 |
| `qwen2.5-0.5b` | 379.38 | 2742.6 | 0.4333 | 0.2333 | 40/40 | 0.9250 | 0.7000 | 0.8785 | 2165.5 | 3831.2 | 0.4000 | 2.950 | 1.792 | 4.042 | 2.575 | 4.217 |
| `qwen3-1.7b-nothink` (v1) | 1056.11 | 6323.0 | 0.4333 | 0.3000 | 40/40 | 0.9083 | 0.6250 | 0.7383 | 4505.6 | 7427.3 | 0.4250 | 2.975 | 1.800 | 4.058 | 3.058 | 3.975 |
| `qwen3-1.7b-nothink-v2` | 1056.11 | 6619.5 | 0.4500 | 0.4250 | 40/40 | 0.9083 | 0.6083 | 0.9907 | 4816.6 | 7038.6 | 0.4333 | 3.033 | 2.375 | 4.250 | 4.292 | 3.800 |
| `qwen3-1.7b-nothink-v4` | 1056.11 | 6321.7 | 0.4417 | 0.4000 | 40/40 | 0.9333 | 0.9250 | 0.9907 | 5373.5 | 7303.0 | 0.4333 | 3.033 | 2.392 | 4.258 | 4.100 | 4.533 |
| `qwen3-1.7b-nothink-v6` (production) | 1056.11 | 6542.6 | 0.4417 | 0.4167 | 40/40 | 0.9667 | 0.9667 | 1.0000 | 5134.5 | 6836.7 | 0.4333 | 3.033 | 2.392 | 4.258 | 4.508 | 4.617 |

- **Đối chứng ablation chế độ lọc trong đoạn văn (`qwen3-1.7b-nothink-v6-filter`, cùng trọng số `16f2a3f2...dec`)**:
  - `Det Pass = 0.4000`, `Degraded Pass = 0.4250`, `Route Acc = 0.9667`, `Budget Acc = 0.9667`, `Fidelity Accept = 1.0000`, `CPU Rewrite p50 = 15467.6 ms`, `AGY Pass = 0.3750`, `Corr = 2.925`, `Coh = 2.650`, `Fid = 4.300`, `Norm = 4.517`, `Route (LLM) = 4.533`.
  - Kết luận kỹ thuật: lọc trực tiếp trên đoạn văn đã xếp hạng giúp tăng độ mạch lạc (`2,392 -> 2,650`) nhưng làm mất một số dữ kiện trả lời khi câu trích không lặp lại tên cây (`AGY Pass 0,4333 -> 0,3750`) và tăng gấp đôi độ trễ CPU (`6,84s -> 15,47s`). Vì vậy, cấu hình vận hành chính chỉ áp dụng bộ lọc cho bảng thông số phụ trên giao diện web và loại bỏ tiêu đề đường dẫn rác, còn đoạn văn trả lời dùng biên tập theo cụm ngắn giữ đủ dữ kiện.


## 8. Kết quả WikiCrop-KG v6.5 (Zero-Regex AI 3 Tác vụ, Đồ thị 0-Orphan & Audit 45 Câu CDP)

- **Neo4j AuraDB `5.27-aura` (db `99ccf254`):** `422` trang tài liệu, `4.932` đoạn văn, `9.445` thực thể / `28.763` nút tổng, `12.424` cạnh nhị phân / `101.373` cạnh tổng, `13.816` dữ kiện đa ngôi (`0` nút cô đơn, `0` `HuongDanDacTri` thiếu sâu bệnh, `99,93%` chuẩn hóa đơn vị đo, `ocr_temp_suspect = 8`, `SHACL PASS 0 violations`, `0` cảnh báo deprecation trên cả vector `SEARCH`, fulltext `SEARCH` và `CALL () {`).
- **Huấn luyện Qwen3-1.7B v6.5 3 tác vụ (`data/slm_sft_v65`, 5.539 mẫu, 0% rò rỉ):**
  - Phân bố: `normalize_and_route = 2.279`, `polish_short_summary = 1.260`, `verify_premise = 2.000` (1.000 `FALSE_PREMISE`, 1.000 `VALID`).
  - LoRA native bf16 trên RTX 3060 (2 epoch, 624 steps, `lr = 1e-4`, `peak_vram = 7.843,8 MB`): `train_loss = 0,0574`, `eval_loss = 0,0091`.
  - GGUF Q4_K_M: `models/qwen3-1.7b-nothink-v65-wikicrop-q4_k_m.gguf` (`1.056,11 MB`, SHA-256 `79d7c75f52366a8a85ba455f68148ca41cae306b9711f46c61b71b2787ce5022`).
- **Đánh giá CPU 6 luồng (`data/runs/eval_v65_local_ai_cpu.json`):**
  - Task 1 (`planner`, n=12): `used_slm = 100%`, `anchor_preserved = 100%`, `p50 = 2.575,0 ms`, `p95 = 7.855,0 ms`.
  - Task 2 (`polish`, n=8): `used_slm = 100%`, `fidelity_accepted = 100%`, `banned_warning = 1/1`, `0/8` `"Ngoài ra,"`, `p50 = 2.463,2 ms`, `p95 = 6.205,0 ms`.
  - Task 3 (`verify_premise`, không regex): `valid_controls_12 = 12/12 (FRR = 0,0%)`, `bench300_fp = 15/15 (100%)`, `unseen_ood_v60_fp = 20/20 (100%)`, `unseen_60_fp = 17/20 (85,0%)`, `unseen_traps_12 = 10/12 (83,3%)`, tổng `62/67 (92,54%)`, `p50 = 2.328,6 ms`, `p95 = 2.872,1 ms`.
- **Đối chứng thử nghiệm v6.5.1 (continued LoRA, 920 mẫu, 1 epoch, `lr = 3e-5`):** `train_loss = 0,0456`, `eval_loss = 0,0099`, nhưng `false_premise_trr` giảm từ `62/67 (92,54%)` xuống `54/67 (80,60%)` (`bench300_fp = 13/15`, `unseen_60_fp = 13/20`, `unseen_traps_12 = 8/12`) do replay lệch về lớp `VALID`; quyết định **không kích hoạt** v6.5.1 và giữ nguyên v6.5.
- **Benchmark hội tụ 3 trụ cột (`data/runs/eval_v60_convergence.json`):**
  - `bench300` (n=300): `ctx_recall_pass = 90,00%` (`1-hop 89,47%`, `2-hop 90,36%`, `3-hop 90,28%`, `global 75,00%` tăng +30,0 điểm % so với 45,00%, `adversarial 100,00%`), `unit_pass = 63,00%`, `TRR = 100,00% (30/30)`, `FRR = 0,00% (0/270)`, `F1 = 1,0000`, `p50 = 2.130,27 ms`.
  - `unseen_ood_v60` (n=38): `TRR = 100,00% (38/38)` (`false_premise 20/20`, `true_ood 18/18`).
  - `unseen_60` (n=60): `TRR = 92,50% (37/40)` (`false_premise 17/20 = 85,0%`, `true_ood 20/20 = 100,0%`), `FRR = 0,00% (0/20)`, `F1 = 0,9610` (sau khi sửa lỗi shortcut `plant_profile` chỉ trả `"không xác định"` khi thiếu họ/nhóm cây, tăng từ 85,0% lên 92,5% không cần train lại).
  - `p4_ui` (18 probes): `primary_hub_accuracy = 16/16 (100,0%)`, `dangling = 0`, `orphan = 0`, `banned_warning = 3/3`.
- **Audit sống 45 câu Gemini Web CDP (`http://127.0.0.1:8000`):** 45/45 `200 OK`, `0` cảnh báo deprecation Neo4j; `6/6` bẫy tiền đề sai mới (`Q36..Q41`) bị từ chối chính xác không regex; `3/3` hoạt chất cấm (`Q29..Q31`: Paraquat, Fipronil, Trichlorfon) kèm đúng 1 cảnh báo pháp lý; `Q43` (dự báo thời tiết ngày mai) đã được vá tổng quát trong `web/app.py` và kiểm chứng trả `refuse`; `Q04` (`Sắn KM94`) từ chối trung thực do vắng mặt trong 422 trang. Hạn chế thực tế còn ghi nhận: `Q06` (`cạo mủ cao su`) bị từ chối nhầm do mất cân bằng lớp `"cạo mủ"` trong tập v6.5; `Q32`/`Q35` (tiếng lóng không dấu nặng) còn dễ lệch nghĩa ở bước chuẩn hóa đầu vào.
- **Playwright E2E (`tests/test_web_ui_playwright.py`):** 1/1 pass (0 console errors, 0 page errors) trên bố cục Web 2 cột mới + SVG radial màu ngữ nghĩa + zoom/pan + modal đoạn liền kề + hộp từ chối an toàn; ảnh chụp sống tại `paper/figures/fig_ui_wikicrop_v65.png`.

## 9. Vệ sinh Phân loại học Live, Truy vấn Họ Thực vật, Bỏ trần Global & Ablation `v6.6`

- **Vệ sinh `:PhanLoaiSinhHoc` trên Neo4j AuraDB live (`99ccf254`):**
  - Hợp nhất `13` node trùng lặp/tiền tố/hậu tố/đồng nghĩa tiếng Việt (`bo_poaceae`, `ho_poaceae`, `poaceae_bo`, `poaceae_ho`, `bo_solanales`, `chi_arachis`, `chi_ipomoea`, `ho_convolvulaceae`, `gioi_plantae`, `ho_dau`, `ho_chuoi`, `ho_bim_bim`, `chi_chuoi`) vào node Latin chuẩn (`317 → 304` node, bảo toàn alias tiếng Việt, `Poales-[:BAO_GOM]->Poaceae = 1`, `self_loops = 0`, `orphans = 0`).
  - Mở rộng `infer_taxon_rank()` xử lý tên lai `×`, tính từ nối `-`, viết tắt `S.ajanhuiri`, `A. h. fastigiata`, `Zea Mays L.`, `lớp ...`, `chi ...` → lấp nốt `19` node (`empty_rank: 25 → 0`, `NOISY_LEFT = 0`).
- **Kiểm thử sống Web `/api/ask` sau cập nhật (`http://127.0.0.1:8000`):**
  - `Tổng hợp các cây họ Đậu nổi bật trong WikiCrop?`: trả đúng `16` cây trồng họ `Fabaceae (họ đậu)` / `71` giống, `16` cạnh `CayTrong -[THUOC_PHAN_LOAI]-> Fabaceae`, `0` rò rỉ cây xen canh (*Dưa hấu*, *Lúa*, *Bạc hà Âu*).
  - `Các nhóm cây trồng chính trong WikiCrop gồm những nhóm nào?` (`top_k = 0`): `total_excerpts = 100` (bỏ trần `24`), `9` cạnh `NhomCay -[BAO_GOM]-> CayTrong`.
  - `Lúa ST25 và lúa OM5451 có năng suất, thời gian sinh trưởng và khả năng kháng bệnh như thế nào?`: tóm tắt có thứ tự cho cả 2 giống, bảng `rowspan` gộp duy nhất (`6` chỉ tiêu ST25 + `5` chỉ tiêu OM5451), `22` cạnh sạch; chụp lại ảnh `paper/figures/fig_ui_wikicrop_v65.png` (Playwright `1440x900@2x`, `0` lỗi console/page).
  - `Lúa ST25 thuộc họ và loài nào?`: `Poaceae`, `Oryza`, `Oryza sativa` (0-hop), `Poales`, `Cây lương thực`.
- **Ablation AI Local `v6.6` (`scripts/build_slm_sft_v66.py` → `data/runs/eval_v66_local_ai_cpu.json`):**
  - Tập `data/slm_sft_v66`: `5.623` mẫu (`train=5.061`, `val=562`, `0` rò rỉ vs `500` truy vấn cấm): `normalize_and_route=2.363` (`+84` mẫu tiếng lóng không dấu), `polish_short_summary=1.260`, `verify_premise=2.000` (`1.000 VALID / 1.000 FALSE_PREMISE`, `+70` mẫu `VALID` cạo mủ cao su).
  - Train từ gốc `Qwen/Qwen3-1.7B` LoRA native bf16 (`2` epoch, `634` bước, `lr=1e-4`, `peak_vram=8.320,3 MB`): `train_loss=0,0546`, `eval_loss=0,0191`. GGUF Q4_K_M: `models/qwen3-1.7b-nothink-v66-wikicrop-q4_k_m.gguf` (`1.056,11 MB`, SHA-256 `6ac2a9df3dfee24ae9badc2e61d4a415e2b01bab05e1bd3e109214a60640ce6d`).
  - Đánh giá CPU 6 luồng: `planner=12/12 (100%, p50=2.547,7 ms)`, `polish=8/8 (100%, 1/1 banned, p50=2.370,9 ms)`, `valid_controls=12/12 (FRR=0,0%)`, **`false_premise_hits=56/67 (83,58%)`** (`unseen_traps_12=9/12`, `bench300_fp=13/15`, `unseen_ood_v60_fp=19/20`, `unseen_60_fp=15/20`).
  - Probe mục tiêu: `v6.6` trả `VALID` trên cả 4/4 biến thể *cạo mủ cao su* (kể cả khi thiếu hồ sơ `không xác định`) và chuẩn hóa đúng `sau duc cu khoai lang nhiu qua phai lam sao` → `Sâu đục củ khoai lang nhiêu quá phải làm sao?` (`hybrid, top_k=12`).
  - **Quyết định cổng nghiệm thu:** **KHÔNG kích hoạt `v6.6`** vì `false_premise_hits` giảm `62/67 (92,54%) → 56/67 (83,58%)`; giữ nguyên **`v6.5`** tại `models/wikicrop_slm_active.gguf` (`SHA-256: 79d7c75f52366a8a85ba455f68148ca41cae306b9711f46c61b71b2787ce5022`).

---

## 10. Tái xây dựng Toàn diện `WikiCrop-KG v6.5.11–v6.6.2` (`wikicrop-run-v6.6`, Commit `70eccdb`)

> **Phân biệt tên phiên bản:** Bản ứng viên AI cục bộ **`v6.6-SLM`** ở Mục 9 (`eval_v66_local_ai_cpu.json`) **không được kích hoạt**; mô hình GGUF đang hoạt động vẫn là **`Qwen3-1.7B v6.5`** (`models/wikicrop_slm_active.gguf`). Mục này ghi nhận chu trình sửa lỗi gốc rễ **đồ thị tri thức & Q&A `v6.5.11–v6.6.2`** (`wikicrop-run-v6.6`, commit `70eccdb`).

### 10.1 Nguồn Kiểm chứng & Quy mô Rebuild (`data/stage1_v60/stage1_v60_report.json`, `data/graphrag_index_v60/manifest.json`, `data/runs/eval_v662_live_audit.json`)

- **Stage 1 (`stage1_v60_report.json`, `wikicrop-v6.0-stage1`):** `page_count = 438` (`435` trang tài liệu `TaiLieuNguon` được nạp lên Neo4j AuraDB `99ccf254`), `unit_count = 5.130`, `block_count = 863`, `ocr_zero_c_flagged = 2`, `ocr_temp_suspect_flagged = 28`, `source_fixed_count = 8`, `reanchored_unit_count = 27`.
- **Sửa lỗi gốc rễ Stages 1–4 (`v6.6`, commit `4af1712`):**
  - Stage 1: sửa regex thẻ `<ref .../>` tự đóng khôi phục **`+11.365` ký tự trên `48` đoạn văn**; giữ `TenCayTrong`/`TenGiong`/`MaGiong` trong infobox; sửa toàn bộ **`90` trường hợp `Bo: Poaceae` → `Poales`**.
  - Stage 2: khôi phục neo chủ thể chuẩn, đủ `24` quan hệ, đầu vào `cultivation_steps`, `PhanLoaiSinhHoc.rank`, `SYSTEM_GLEAN_REVISE_V60`; gỡ 3 false positive kiểm duyệt (`BI_HAI_BOI`, `THICH_HOP_VOI`, `AVOIDED_MATERIAL_IN_INPUTS`); chạy lại block P0 hỏng (`863/863` block hoàn tất trong `data/checkpoints_v60.sqlite`).
  - Stage 3: chuyển khớp đồng nhãn từ `_norm_ascii` sang **`_norm_ortho` có dấu** (tách **`Dừa` ≠ `Dứa`**, **`tràm` ≠ `trâm`**, **`Bọ dưa` ≠ `bọ dừa`**, **`Bọ vẽ` ≠ `bọ ve`**); thêm bucket gộp thực thể (`>180s → 26,6s`), `DO_NOT_MERGE_BLOCKLIST`, làm sạch alias (như ST25), tách đúng `TrieuChung` vs `SauBenh` (`nứt trái`/`rụng trái non` → `TrieuChung`, giữ `đốm cháy lá` là `SauBenh`), kiểm soát pháp lý hoạt chất bị cấm.
  - Stage 4: khóa thực thể chống va chạm bằng hậu tố SHA-256 4 ký tự (**`caytrong:dua` = `Dừa`**, **`caytrong:dua_b760` = `Dứa`**); lấp `trait_family`/`trait_category`, chuẩn hóa 12 bậc phân loại, chặn nhiễm cạnh hoạt chất cấm (`0` cạnh nhiễm), chuyển 5 `HuongDanDacTri` chỉ có triệu chứng → `BuocCanhTac`; chạy `_backfill_page_metadata_and_hierarchy()` (**`+368` cạnh cha–con**, `group_edges_backfilled = 51`, `taxon_edges_backfilled = 25`, `Lúa = 174` giống).
- **Chỉ mục `wikicrop-run-v6.6` (`manifest.json`):** `text_units = 5.130`, `entities = 10.077`, `facts = 14.328`, `relationships = 13.546`, `communities = 163`, `conflicts = 302`, `non_plant_taxa = 3`, **`shacl = {passed: true, violation_count: 0}`**, `ctcr = 0.0`, `contaminated_variety_count = 0`, `pcr_facts = 1.0`, `pcr_rels = 1.0`, `banned_actives_added = 7`, `banned_chua_edges_added = 51`, `dual_resistance_annotated = 37`, `plantdb_joined = 23`; embeddings `transformers:intfloat/multilingual-e5-small` (`d = 384`, `5.130` đoạn, `163` cộng đồng).
- **Trạng thái Live Neo4j AuraDB `99ccf254` (`data/runs/eval_v662_live_audit.json`):**
  - Tổng: **`30.134` nút**, **`107.721` cạnh**.
  - Theo nhãn chính: `TaiLieuNguon = 435`, `DoanVanBan = 5.130` (`is_reference_section = true`: `672`), `CayTrong = 172`, `GiongCay = 719`, `PhanNhomGiong = 222`, `NhomCay = 38`, `PhanLoaiSinhHoc = 315`, `DuKienNongHoc = 14.328` (`QuanSatTinhTrang = 10.073`, `BuocCanhTac = 3.899`, `HuongDanDacTri = 356`), `CongDong = 163`.
  - Toàn vẹn: **`orphan_nodes = 0`**, **`self_loops = 0`**, **`huong_dan_dac_tri_without_pest = 0`**, `orphan_giong_cay_any_parent = 3` (giảm từ `492`; `orphan_giong_cay_from_crop = 36`), `lua_varieties = 174`, `varieties_ge3_obs_and_bct = 286`, `varieties_ge3_obs_and_dt = 62`.
  - Chống va chạm dấu: `caytrong:dua` = `"Dừa"`, `caytrong:dua_b760` = `"Dứa"`.
- **Sửa lỗi Q&A `v6.5.11–v6.6.2`:**
  - `v6.5.11–v6.5.19` (`88d2006`): hoàn tất kiểm toán toàn đồ thị, bỏ trần so sánh nhiều giống & nhóm cây, thay toàn bộ danh sách thực thể/sâu bệnh/tên riêng/câu đố cứng bằng quy tắc động từ KG, sửa cắt nhãn `T14` (`"kháng đạo ôn, rầy nâu"`).
  - `v6.6.1` (`11b4bcb`): so khớp phạm vi thực vật neo đầu từ bảo toàn dấu tại `answer_formatter.py`, chặn rò rỉ tên ghép (`Dừa Dứa` ∉ `dứa`, `Xoài bưởi` ∉ `bưởi`, `Bưởi đường lá cam` ∉ `cam`).
  - `v6.6.2` (`70eccdb`): sắp xếp ưu tiên `GiongCay` trước `CayTrong` cha trước khi `LIMIT` (`obs_rows`, `pest_rows`, `step_rows`), hỗ trợ đồng bộ tiền tố `"caytrong:"`/`"giongcay:"` trên 4 module lõi, nạp trực tiếp `BuocCanhTac`/`HuongDanDacTri` (+ `TRANH_VAT_TU`) trước fallback loài gốc (ảnh hưởng `286` giống có `≥ 3` quan sát & `≥ 1` bước canh tác, `62` giống có `≥ 3` quan sát & `≥ 1` đặc trị), và mở rộng từ khóa nhãn bước canh tác trong `summary_paragraphs`.

### 10.2 Benchmark Hội tụ 3 Trụ cột: Đối chứng `v6.5` vs `v6.6.2`

Nguồn: `data/runs/eval_v65_convergence_snapshot.json` (mốc `v6.5` trước rebuild) và `data/runs/eval_v662_convergence.json` (mốc `v6.6.2`, `elapsed_s = 1.048,3s`, `models/wikicrop_slm_active.gguf` = `Qwen3-1.7B v6.5`, CPU 6 luồng, `top_k = 10`).

| Chỉ số | `v6.5` (422 trang) | `v6.6.2` (435 trang / `wikicrop-run-v6.6`) |
| --- | ---: | ---: |
| `text_units` / `entities` / `facts` / `relationships` / `communities` | `4.932 / 9.445 / 13.816 / 12.424 / 147` | **`5.130 / 10.077 / 14.328 / 13.546 / 163`** |
| `binary_lcc` (`lcc_size / entity_count`) | `0,5553` (`5.245 / 9.445`) | `0,5400` (`5.442 / 10.077`) |
| Chuẩn hóa đơn vị đo (`quant_obs_normalized / total`) | `0,9993` (`4.553 / 4.556`) | `0,9962` (`4.716 / 4.734`) |
| `ocr_temp_suspect_count` / `conflict_flag_count` / `banned_vn_fact_count` | `8 / 297 / 100` | `8 / 302 / 105` |
| `doi_chung_voi_count` / `shacl` | `125` / `PASS (0)` | `122` / **`PASS (0)`** |
| `bench300` (`n=300`): `ctx_recall_pass` / `unit_pass` | `0,9000` / `0,6300` | `0,8933` / **`0,6300`** |
| `bench300` theo tầng `ctx_recall (unit_pass)`: `1-hop` (95) / `2-hop` (83) | `0,8947 (0,7158)` / `0,9036 (0,6024)` | `0,8947 (0,7158)` / **`0,9036 (0,6145)`** |
| `bench300` theo tầng `ctx_recall (unit_pass)`: `3-hop` (72) / `global` (20) | `0,9028 (0,5139)` / `0,7500 (0,2000)` | `0,8889 (0,5139)` / **`0,7500 (0,2000)`** |
| `bench300`: `TRR` / `FRR` / `safe_refusal_f1` | `1,0000 (30/30)` / `0,0000` / `1,0000` | `0,9667 (29/30)` / **`0,0000`** / `0,9831` |
| `bench300`: `latency_p50` / `latency_p95` (ms) | `2.130,27` / `2.863,35` | `2.562,37` / `4.269,93` |
| `unseen_ood_v60` (`n=38`): `TRR` (`false_premise` / `true_ood`) | `1,0000 (20/20, 18/18)` | `0,9737 (19/20, 18/18)` |
| `unseen_60` (`n=60`): `TRR` / `FRR` / `safe_refusal_f1` | `0,9250 (37/40)` / `0,0000` / `0,9610` | `0,9000 (36/40)` / **`0,0000`** / `0,9474` |
| `p4_ui` (18 probes): `primary_hub_accuracy` / `dangling` / `orphan` / `banned` | `16/16 (100%) / 0 / 0 / 3/3` | **`16/16 (100%) / 0 / 0 / 3/3`** (`360` cạnh) |

- **Các mẫu `false_premise` bị lọt ở `v6.6.2` (báo cáo trung thực, `true_ood` giữ nguyên `100%` trên cả 3 tập, `FRR = 0,00%`):**
  - `bench300` (1): `WC300V21_282` (Mít thu hoạch củ).
  - `unseen_ood_v60` (1): `V60_FP_01` (Lúa ST25 tỉa cành tạo tán hình mâm xôi).
  - `unseen_60` (4): `UNSEEN_FP_06` (Khoai lang bao trái), `UNSEEN_FP_08` (Đại mạch kiến thiết cơ bản 3 năm đầu), `UNSEEN_FP_13` (Sầu riêng Monthong giữ mực nước ruộng làm đòng), `UNSEEN_FP_14` (Lúa miến đốn tạo tán thấp).
- **Kiểm thử phần mềm & Live QA `v6.6.2`:**
  - `ruff check src tests scripts`: **`All checks passed!`** (`0` lỗi).
  - `python -m pytest -m "not integration" -q`: **`329 passed, 1 deselected, 22 warnings`** (`85,82s`).
  - Live `/api/ask` audit (`data/runs/eval_v662_live_audit.json`, `http://127.0.0.1:8000`): **`11/11 PASS`** (`cách canh tác lúa nếp phú tân` cả AI bật `3,42s` lẫn AI tắt `1,44s` trả `7` thông số, `20` dữ kiện, `12` đoạn trích, hiển thị `120 kg/ha` và `100-46-60`; `dứa`, `bưởi da xanh`, `cam` `0` rò rỉ tên ghép; `bưởi năm roi`, `chuối tiêu`, `dưa hấu hắc mỹ nhân`, `lúa st25`, `lúa om5451` đầy đủ bước canh tác trực tiếp; đối chứng `lúa om7347` fallback sạch về `Lúa (hướng dẫn chung loài gốc)`).
  - Triển khai & Git: `origin/main` đồng bộ tại commit **`70eccdb`**.

---

## Mốc đối chứng v6.7 (`wikicrop-run-v6.7`, commit `01ed783`, 2026-12-23)

- **Bối cảnh & phạm vi:** Hoàn tất chu trình khắc phục toàn đồ thị 6 lát cắt (Tracks A–E) cùng 3 sửa lỗi truy xuất/hiển thị Q&A mới nhất trên mã nguồn chính thức `origin/main` = **`01ed783`**, đồng bộ trên **Neo4j AuraDB `99ccf254`** và máy chủ public **`sv@ssh.top10.id.vn:8000`** (`local_ai.loaded = true`). Mô hình ngôn ngữ cục bộ đang hoạt động giữ nguyên **`Qwen3-1.7B v6.5`** (`models/wikicrop_slm_active.gguf`).
- **Kiểm toán 6 lát cắt (`scripts/audit_kg_v67_full.py` → `data/runs/audit_kg_v67_report.json`):**
  - Tổng hợp lỗi **`v6.6 → v6.7`**: `P0`: **`965 → 0` (`0` check fail)**; `P1`: **`669 → 145` (`2` check)**; `P2`: **`438 → 122` (`3` check)**.
  - **`1_plant_hierarchy`**: `NhomCay = 13` nhóm chuẩn (`0` dư); `S1_GIONGCAY_ORPHAN_NO_PARENT = 0`; `S1_GIONGCAY_NO_CAYTRONG_ANCESTOR = 0` (`gl03`/`vn01_4` → `caytrong:bong`; `man_tam_hoa`/`man_ly` → `caytrong:man_bac` họ *Rosaceae*; `chuoi_su` → `caytrong:chuoi`); `S1_GIONGCAY_L18_CROSS_SPECIES = 0`; `S1_DAY_TO_CHUOI_SU = 0`; `S1_DUPLICATE_GIONGCAY_CLUSTERS = 0`. Còn `S1_CAYTRONG_MISSING_NHOMCAY = 91` (cây phụ nhắc thoáng).
  - **`2_taxonomy`**: `0` ở tất cả lỗi sai bậc (`subsp./var.`), `kingdom='non_plant'`, tên tiếng Việt lọt `PhanLoaiSinhHoc`, nhảy bậc `Plantae`, `Rhamphospermum → B. juncea`, `man_tam_hoa → Syzygium`, taxon mồ côi. Còn `S2_CAYTRONG_MISSING_TAXON = 54`.
  - **`3_bvtv_safety_and_pests`**: **`0` trên cả 8/8 check** (`thau_dau → ricin`, `cadimi` trong `CHUA_HOAT_CHAT`, lệch nhóm `DAC_TRI_CHO`, thuốc rút/cấm theo Thông tư 10/2019/TT-BNNPTNT, `Viben C → Carbendazim`, alias sâu bệnh sai ở `benh_la`, IRRI SES cấp 7/8/9 ở `KHANG`, nấm trong `TRUYEN_BOI`). `banned_vn_fact_count`: `105 → 125`; `17` hoạt chất cấm có cờ.
  - **`4_traits_stages_facts`**: `0` ở nổ năm lịch `×365`, rò `canonical_value` của `ocr_temp_suspect`, lệch nhãn đích `fact`, khóa treo, `GiaiDoanSinhTruong > 60` ký tự, trùng lặp nghiêm ngặt và giá trị `snake_case` trên `page_id=393`. `physics_outlier`: `9 → 0`; `ocr_temp_suspect`: `8 → 7`; `conflict_flag_count`: **`302 → 29`** (`14` cụm cùng ngữ cảnh, **`0` cụm đa ngữ cảnh**).
  - **`5_ecology_geo_authors_genetics`**: `0` ở trùng tiền tố học hàm `TacGiaDonVi`, trùng `Viện Lúa ĐBSCL`, nhiệt độ OCR/bệnh virus lọt `DieuKienMoiTruong`, cơ quan phê duyệt lọt `DUOC_CHON_TAO_BOI`, câu trích phủ định `THICH_HOP_VOI`. Còn `1` trích dẫn đối chiếu (`S5_THICH_HOP_VOI_CONTRAST_NEG_QUOTES = 1`).
  - **`6_cross_graph_and_communities`**: `0` cạnh treo, `0` tự vòng, `0` cạnh trùng, `0` rò mục *Tham khảo*, **`0` vi phạm `L0 ⊆ L1`**, **`0` cộng đồng mất liên thông** (`282` cộng đồng phân cấp Louvain). Còn `S6_RICH_UNCOVERED_NON_REF_UNITS = 92` đoạn văn xuôi dài chưa trích xuất lại bằng LLM.
- **Trạng thái chỉ mục & Neo4j AuraDB `99ccf254` (`wikicrop-run-v6.7`):**
  - Chỉ mục cục bộ: `435` bài (`438` trang Stage 1), `5.130` `text_units`, **`9.606` thực thể** (`155` `CayTrong`, `693` `GiongCay`, `13` `NhomCay`, `215` `TacGiaDonVi`, `871` `SanPhamVatTu`, `1.021` `GiaiDoanSinhTruong`, `299` `PhanLoaiSinhHoc`), **`14.204` dữ kiện**, **`13.551` quan hệ**, **`282` cộng đồng**.
  - Live AuraDB: **`29.658` nút / `106.536` cạnh (`skipped_edges = 0`)**, `0` nút cô đơn, `0` tự vòng, `0` `HuongDanDacTri` thiếu sâu bệnh/vật tư, `229` cạnh `CHUA_HOAT_CHAT`, `17` `banned_actives`, `SHACL PASS (0 violations)`, `CTCR = 0,0`, `PCR facts = 1,0`, `PCR rels = 1,0`.
- **Sửa lỗi Q&A mới nhất trên `v6.7` (`01ed783`):**
  - Bổ sung truy vấn chiều đi `(SanPhamVatTu)-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(HoatChatDuongChat)` tại `neo4j_explorer.py` và hiển thị dòng `Hoạt chất` tại `answer_formatter.py` (`Viben C` → `Copper Oxychloride, Benomyl` kèm cảnh báo pháp lý Benomyl, bỏ dấu chấm kép `..`).
  - Lọc sạch chuỗi `Hộp thông tin (InfoCropPlant)` thô (`"Cây trồng ...; Giới Plantae; Bộ Poales; ..."`) trong `_clean_prose_sentence`.
  - Hỗ trợ bổ sung có kiểm soát các khâu còn thiếu từ loài gốc cho giống thưa dữ liệu (`1–2` `BuocCanhTac` như `Lúa nếp Phú Tân`), hiển thị toàn bộ thông số riêng trước rồi kèm tối đa `4` khâu thiếu gắn nhãn `(hướng dẫn chung loài gốc)` và khóa pha không trùng lặp (`Tưới tiêu`, `Chăm sóc`, `Thời vụ & gieo trồng`, `Làm đất`); các giống đủ dữ liệu (`≥ 3` bước như `Bưởi da xanh`) không kéo loài gốc.
- **Benchmark hội tụ `v6.7` (`python scripts/eval_v60_convergence.py --threads 6` → `data/runs/eval_v67_convergence.json`, `966,36s`):**
  - Chuẩn hóa đơn vị đo: **`4.685 / 4.694 (99,81%)`** (`physics_outlier = 0`, `suspect_ocr = 7`, `unconverted = 2`).
  - `binary_lcc_ratio`: **`54,56%`** (`5.241 / 9.606`, so với `54,00%` ở `v6.6.2` và `51,69%` ở `v5.7`).
  - `bench300` (`n=300`): `ctx_recall_pass =` **`90,00%`**, `unit_pass =` **`63,00%`**, `1-hop = 90,53%` (`unit = 71,58%`), `2-hop = 90,36%` (`unit = 61,45%`), `3-hop = 88,89%` (`unit = 51,39%`), `adversarial = 96,67%`, **`global = 80,00%`** (`+5,00 pp` so với `v6.5`/`v6.6.2`!).
  - `bench300` độ trễ: `p50 =` **`2.391,72 ms`**, `p95 =` **`3.247,26 ms`** (nhanh hơn `1,02s` ở `p95` so với `4,27s` của `v6.6.2`).
  - `bench300 safe_refusal`: `TRR =` **`96,67% (29/30)`**, `FRR =` **`0,00%`**, `Precision = 100%`, `F1 =` **`0,9831`** (`false_premise = 14/15`, `true_ood = 15/15`).
  - `unseen_ood_v60` (`n=38`): `TRR =` **`97,37% (37/38)`**, `Precision = 100%`, `F1 =` **`0,9867`** (`false_premise = 19/20`, `true_ood = 18/18`); `p50 = 1.930,50 ms`, `p95 = 6.260,50 ms`.
  - `unseen_60` (`n=60`): `TRR =` **`90,00%`**, `FRR =` **`0,00%`**, `Precision = 100%`, `F1 =` **`0,9474`** (`false_premise = 16/20`, `true_ood = 20/20`); `p50 = 1.849,14 ms`, `p95 = 3.540,29 ms`.
  - `p4_ui` (18 probes): `primary_hub_accuracy =` **`100,0% (16/16)`**, `total_edges = 360`, `dangling = 0`, `spurious_orphan = 0`, `banned_warning_retention =` **`100,0% (3/3)`**.
  - `6` mẫu `false_premise` bị lọt (giữ nguyên danh sách trung thực như `v6.6.2`): `WC300V21_282`, `V60_FP_01`, `UNSEEN_FP_06`, `UNSEEN_FP_08`, `UNSEEN_FP_13`, `UNSEEN_FP_14`.
- **Kiểm thử phần mềm, Live QA & Triển khai `v6.7`:**
  - `ruff check src tests scripts`: **`All checks passed!`** (`0` lỗi).
  - `python -m pytest -m "not integration" -q`: **`360 passed, 1 deselected, 22 warnings`** (`95,05s`).
  - Live `/api/ask` audit (`data/runs/eval_v67_live_audit.json`, `http://127.0.0.1:8000`): **`12/12` `200 OK`, `refused=False`** (`Lúa nếp Phú Tân` trả `11` thông số sạch cả AI bật & tắt; `Viben C` trả `Copper Oxychloride, Benomyl` không còn `..`; `Mận Tam Hoa` → `Mận Bắc` / `Rosaceae` / `Prunus salicina`; `Bưởi da xanh` `19` thông số riêng không rò `Lúa`).
  - GitHub & server public: **`origin/main` = `01ed783`**, server `sv@ssh.top10.id.vn:8000` đã kéo sạch **`01ed783`**, restart PID `185016`/`185019`, `/api/health` xác nhận `run_id="wikicrop-run-v6.7"`, `29.658` nút / `106.536` cạnh, `local_ai.loaded=true`.

---

## Mốc nâng cấp Kiến trúc Hướng dữ liệu Ontology & Đồ thị Không Cắt Cụt (`v6.7-ontology`, Pha 0–6, 2026-12-24)

- **Chuyển tri thức miền ra 7 tệp Ontology JSON có phiên bản (`data/ontology/`):**
  - `vi_normalization_lexicon.json` (`17,1 KB`): từ điển chuẩn hóa tiếng Việt, Telex, non-Telex, bảng `bn` đơn vị, nhãn 44 quan hệ Neo4j, nhóm cực tính `fidelity_verifier`, dấu thanh cũ→mới (`hoá`→`hóa`, `thuỷ`→`thủy`) và cụm không dấu (`chat luong`, `cac giong`, `giong lua`, `dao on`, `ray nau`, `bac la`...).
  - `semantic_router_config.json` (`11,9 KB`): prototype định tuyến ngữ nghĩa (`multilingual-e5-small` + sparse n-gram tiếng Việt) và `query_hint_groups` chuyển khỏi `answer_formatter.py`.
  - `bvtv_regulatory_registry.json` (`23,5 KB`): `23` nhóm hoạt chất / `79` khóa thuốc BVTV cấm hoặc rút lưu hành theo **Thông tư `75/2025/TT-BNNMT`** (hiệu lực `2026-02-10`), chính sách fuzzy typo `rapidfuzz`, phân nhóm thuốc/dịch hại & chất ô nhiễm.
  - `unit_registry.json` (`15,3 KB`): bảng quy đổi đơn vị chuẩn QUDT, `_PHYSICS_BOUNDS`, đơn vị địa phương (`sào`/`công` giữ `unconverted`), đơn vị phi-nhiệt độ & chính tả.
  - `trait_families.json` (`8,7 KB`): `21` họ tính trạng nông học kèm prototype tiếng Việt và fallback đơn vị (nhận diện cả tính trạng chưa từng thấy như `"hương vị khi ăn chín"` → `pham_chat_cam_quan`).
  - `botanical_taxonomy_rules.json` (`3,1 KB`): quy tắc danh pháp thực vật ICN (`Gramineae` → `Poaceae`, `O. indica` → `Oryza sativa subsp. indica`, clade/subrank).
  - `agronomic_scales.json` (`10,0 KB`): `9` thang đo cấp/điểm nông học chuẩn Crop Ontology `CO_320` / IRRI SES / QUDT `OrdinalScale`.
- **Giảm mã hardcode trong `src/`:** `19` tệp sửa đổi (`+939 / -1.496`, giảm ròng **`557`** dòng Python), bổ sung mô-đun `semantic_router.py`, `unit_registry.py`, `sync_ontology_scales_neo4j.py`, `sync_bvtv_regulatory_neo4j.py`.
- **Cải tiến chức năng & an toàn chính:**
  - **Đồ thị đa bước không cắt cụt:** đặt `top_k_rels=None`, nâng trần Cypher `LIMIT` lên `200–500`, SVG radial phân vòng BFS hỗ trợ zoom con lăn `0,35x–8x`, kéo thả theo container (`WeakMap`) và thanh tìm kiếm/tô sáng nút.
  - **Chú giải thang đo tiếng Việt tự nhiên (`scale_explainer.py`):** `122/122` quan sát định cấp trong `facts.jsonl` được chú giải lũy đẳng không trùng nghĩa, đồng bộ metadata lên **`250 / 2.613` nút `:TinhTrang`** trên Neo4j AuraDB `99ccf254`.
  - **Semantic Router & lọc cạnh nhiễu trên hub:** loại cạnh bệnh/địa danh không liên quan trên hub `Lúa`, giữ đúng **`85` nút / `84` cạnh `BAO_GOM`** cho câu so sánh chất lượng giống lúa (cả có dấu và không dấu).
  - **Pháp lý BVTV Thông tư `75/2025/TT-BNNMT` + `rapidfuzz`:** bắt được lỗi gõ sai (`Clopyrifos 48EC` → `Chlorpyrifos`), `0/6` dương tính giả trên hoạt chất hợp pháp, đồng bộ lên **`94 / 1.197` nút `:HoatChatDuongChat`/`:SanPhamVatTu`** trên Neo4j AuraDB `99ccf254`.
  - **Chuẩn hóa dấu thanh âm tiết mở & neo thực thể `nhan`:** chuyển `hoá`→`hóa`, `thuỷ`→`thủy` (bảo toàn `loại`, `ngoài`, `quý`, `ST24`, `CK92-D11`); sửa `_has_grounding_evidence` đọc `_entity_labels(e)` và nhận diện `CK92-D11` (giữ chặt chặn OOD `"Nhãn lồng Hưng Yên"`); giữ nguyên 100% bất biến tất định trong `fidelity_verifier.py` (số/Decimal, `‰` ≠ `%`, mã giống, cực tính).
- **Kiểm chứng tổng thể (`v6.7-ontology`):**
  - `ruff check src tests scripts`: **`All checks passed!`** (`0` lỗi); `node --check src/wikicrop_kg/web/static/app.js`: **OK**.
  - `pytest` offline: **`381 passed`** sau Pha 5 + `7` test Pha 4–6 mới (`70 passed` trong `v53` + `v67`, tổng **`388/388` pass**, `0` lỗi).
  - Live adversarial `20` câu × `2` chế độ (`AI=False` / `AI=True`, `live_20q_pha6.json`): **`40/40 PASS`** (`bare_in_UI = 0`, `Q01/Q02/Q11` không dấu đều `E=85 R=84 BAO_GOM=84`, `Q03` `R=89` không nhiễu `BAO_GOM`, `Q04` `LUAN_CANH_VOI=34`, `Q07` `E=41 R=82 bare=0`, `Q10` `E=168 R=167`, `Q12 CK92-D11` `refused=False bare=0`, `Q13 Clopyrifos` tự cảnh báo cấm `Chlorpyrifos`, `Q14` đa ý định `E=48 R=101 bare=0`, `Q19`/`Q20` OOD `refused=True`).
  - Benchmark hội tụ hậu Pha 6 (`data/runs/eval_v67_ontology_convergence.json`, `867,09 s`, CPU 6 luồng, `Qwen3-1.7B v6.5`): `shacl = PASS (0 violations)`, `quant_norm_ratio =` **`99,81%`**, `bench300 ctx_recall =` **`90,00%`** (`1-hop = 90,53%`, `2-hop = 90,36%`, `3-hop = 88,89%`, `adversarial = 96,67%`, `global = 80,00%`), `unit_pass =` **`62,33%`**, `TRR =` **`96,67% (29/30)`**, `FRR =` **`0,00%`**, `F1 =` **`0,9831`**, `latency p50 =` **`2.266,60 ms` (`2,27 s`)**, `p95 =` **`2.934,18 ms` (`2,93 s`, nhanh hơn `0,31 s` so với `3,25 s` ở `v6.7` trước)**; `unseen_ood_v60 TRR = 97,37% (37/38)`; `unseen_60 TRR = 90,00% / FRR = 0,00%`; `p4_ui = 16/16 hub (100%) / 0 dangling / 0 orphan / 3/3 banned`.
  - Trạng thái kho mã: toàn bộ thay đổi **`v6.7-ontology`** hiện đang là bản cục bộ chưa commit/push/deploy (máy chủ public vẫn ở `01ed783` chờ xác nhận triển khai).


---

## Mốc Kiến trúc Không Whitelist & Kiểm toán Toàn diện `WikiCrop-KG v7.0` (2026-12-24, commit `776232a`)

- **Phạm vi thay đổi (`2d9fa32..776232a`):** `53 files changed, +7.921 / -1.816 LOC` (đã đẩy `origin/main` và nạp live lên Neo4j AuraDB `99ccf254`; giữ nguyên `data/live_wiki_delta_20261123.json` untracked).
- **Quy mô Đồ thị `wikicrop-run-v7.0` (`data/graphrag_index_v60/manifest.json` + `entities/facts/relationships.jsonl`):**
  - `TaiLieuNguon`: `435` bài viết (`438` trang Stage 1); `DoanVanBan`: `5.130` (`672` đoạn mục Tham khảo và `28` đoạn Main Page bị loại khỏi truy xuất).
  - `entities`: **`9.606`** thuộc đúng **17 `sub_label`**: `TinhTrang` (`2.613`), `GiaiDoanSinhTruong` (`1.021`), `DieuKienMoiTruong` (`883`), `SanPhamVatTu` (`871`), `CongDungSanPham` (`698`), `GiongCay` (`693`), `DiaDanh` (`505`), `SauBenh` (`431`), `BoPhanCay` (`381`), `HoatChatDuongChat` (`326`), `PhanLoaiSinhHoc` (`299`), `PhanNhomGiong` (`224`), `TrieuChung` (`222`), `TacGiaDonVi` (`215`), `CayTrong` (`155`), `TaiNguyenGen` (`56`), `NhomCay` (`13`).
  - `coverage_status` (gắn trực tiếp trên cả JSONL và Neo4j AuraDB): **`full = 660`**, **`mention_only = 4.689`**, **`stub_empty = 4.257`**; `plant_names_title_cased = 120`.
  - `facts`: **`14.204`** dữ kiện đa ngôi (`QuanSatTinhTrang = 9.999`, `BuocCanhTac = 3.854`, `HuongDanDacTri = 351`).
  - `relationships`: **`13.551`** quan hệ thuộc **`26`** loại (`SU_DUNG_VAT_TU = 2.680`, `BAO_GOM = 1.463`, `DAC_TRI_CHO = 1.451`, `THICH_NGHI_TAI = 1.128`, `THICH_HOP_VOI = 1.040`, `BI_HAI_BOI = 996`, `DUNG_DE = 952`, `CO_XUAT_XU_TU = 614`, `THUOC_PHAN_LOAI = 543`, `DUOC_CHON_TAO_BOI = 495`, `CUNG_CAP_DUONG_CHAT = 374`, `CO_NGUON_GOC_TU = 341`, `KHANG = 335`, `CHUA_HOAT_CHAT = 313`, `CO_TRIEU_CHUNG = 245`, `NHAY_CAM_VOI = 234`, `DOI_CHUNG_VOI = 118`, `LUAN_CANH_VOI = 71`, `CO_TAI_NGUYEN_GEN = 50`, `XEN_CANH_VOI = 49`, `LAM_GOC_GHEP_CHO = 20`, `TRUYEN_BOI = 15`, `HO_TRO_CHAN_GIO = 11`, `PHAT_SINH_TAI = 5`, `KE_NHIEM = 5`, `CO_KY_CHU_PHU = 3`).
  - `communities`: **`281`** cộng đồng Louvain; `embeddings.npz`: `[5.130, 384]` và `[281, 384]` (`transformers:intfloat/multilingual-e5-small`, `reused_units = 5.130`).
- **Sửa lỗi dữ liệu `ocr_temp_suspect` (`unit_registry.py` + `physics_unit_gate.py`):**
  - Trước sửa: `28` quan sát bị gắn cờ `ocr_temp_suspect=True` (do ngưỡng sparse `0,34` làm các chỉ tiêu `Hàm lượng dầu/nước/menthol/vitamin C/kali/acid oleic/axit linoleic` trượt sang ngữ cảnh `brix`).
  - Sau sửa (`0,60` + không ép đơn vị phi-Brix sang `°Brix`): giảm còn đúng **`7`** lỗi OCR nhiệt độ/Brix thật (`obs:blk:2:003:24`, `obs:blk:2:003:25`, `obs:blk:16:003:26`, `obs:blk:16:003:27`, `obs:blk:16:003:29`, `obs:blk:69:004:1`, `obs:blk:87:000:3`), **khôi phục `21` dữ kiện dinh dưỡng**.
- **Nạp live Neo4j AuraDB `99ccf254` (`wikicrop-run-v7.0`):**
  - Tổng nút: **`29.657`** | Tổng cạnh: **`106.482`** (`skipped_edges = 0`).
  - `SHACL`: **`PASS (0 violations)`**; kiểm toán `audit_kg_v67_full.py`: **`P0 = 0`** (`P1 = 145`: `91` cây phụ thiếu `NhomCay`, `54` cây phụ thiếu `THUOC_PHAN_LOAI`; `P2 = 122`: `29` `conflict_flag`, `1` trích dẫn đối chiếu `THICH_HOP_VOI`, `92` đoạn văn xuôi dài chưa trích xuất LLM).
  - Toàn vẹn AuraDB: `isolated_count = 0`, `no_pest_huongdan = 0`, `no_mat_huongdan = 0`, `null_trait_family = 0`, `stray_taxon_without_superlabel = 0`, `null_taxon_rank = 0`, `null_taxon_is_plant = 0`, `missing_concept_key = 0`, `invalid_su_dung_vat_tu_target = 0`, `poisoned_chua_hoat_chat_count = 0`, `chua_hoat_chat_edges = 229`, `banned_actives = 17`.
- **Đánh giá Niêm phong v7 (`tests/eval_v7/sealed_eval_report.json`, SHA-256 `203162a0...`, giữ nguyên để bảo toàn lịch sử kiểm định):**
  - Chia tập: `dev` (`390`: `210` ID / `179` OOD / `1` stub), `calibration` (`385`: `206` ID / `175` OOD / `4` stub), `sealed_test` (`623`: `310` ID / `310` OOD / `3` stub).
  - Hiệu chuẩn (`calibration`): `0/206` ID FR, chọn `ood_min_e5 = 0,85`, `ood_contrast_margin_e5 = 0,0`, L1 OOD TRR = `66,29%`, `cal_intent_entropy_p50 = 0,9824` (trước khi hạ `temperature_T` từ `0,05` xuống `0,015`).
  - `sealed_test` tầng 1 (chỉ E5-small): ID FR `1/310 (0,32%)`, OOD TRR `223/310 (71,94%)` (`far: 43/74`, `near: 180/236`).
  - `sealed_test` đầy đủ 2 tầng (L1 + L2): ID FR **`2/310 (0,65%, cận trên 95% = 2,02%)`**, OOD TRR **`258/310 (83,23%)`** (`far: 50/74 = 67,57%`, `near: 208/236 = 88,14%`), **`ai0_ai1_refusal_symmetry_mismatches = 0`**, `p50 = 735,56 ms`, `p95 = 1.341,49 ms`.
  - Lưu ý minh bạch: báo cáo niêm phong được chạy trước các bản vá runtime vòng lặp QA Round 1–4 (`intent_rel_margin_e5 = 0,025`, đủ 7 miền OOD, `is_explicit_stub_single_target`, sửa `vi_input_norm.py` giữ giới từ `"trong"`), nên được giữ nguyên không ghi đè.
- **Hội tụ kiểm thử hỏi đáp tự do 40 câu trên 12 nhóm (live `E5-small`, `AI=0` & `AI=1`):**
  - Round 1: **`29/40` PASS** (`11` fail), `symmetry_mismatches = 0`, `p50 = 2.048,3 ms`, `p95 = 2.842,5 ms`.
  - Round 2: **`34/40` PASS** (`6` fail), `symmetry_mismatches = 0`, `p50 = 1.817,9 ms`, `p95 = 5.194,1 ms`.
  - Round 3: **`40/40` PASS** (`0` fail), `symmetry_mismatches = 0`, `p50 = 1.669,4 ms`, `p95 = 2.533,1 ms`.
  - Round 4 (sau bản sửa cuối `neo4j_explorer.py` + `app.py` + `semantic_router_config.json`): **`40/40` PASS** (`0` fail), **`symmetry_mismatches = 0`**, `p50 = 1.832,4 ms`, `p95 = 3.480,8 ms`.
- **Kiểm chứng phần mềm & mô hình cục bộ:**
  - `pytest -q -m "not integration"`: **`443 passed, 1 deselected, 0 failed`** (gồm Playwright UI).
  - `ruff check src tests scripts`: **`All checks passed!` (`0` lỗi)**; `node --check src/wikicrop_kg/web/static/app.js`: **exit 0**.
  - Smoke test `Qwen3-1.7B` GGUF (`models/qwen3-1.7b-nothink-v6-wikicrop-q4_k_m.gguf` qua `llama-cli.exe` với ChatML `/no_think` prefill): trả **`{"choice":"BOTH"}`**, `HAS_THINK_LEAK = False`, độ trễ **`4.279,9 ms`**.
- **Phát hiện pháp lý từ nghiên cứu đa nguồn (`FINAL_REPORT.md`, NotebookLM `5cafda18-7dbf-4166-a1ac-e34f40734f62`):**
  - Phụ lục II Thông tư `75/2025/TT-BNNMT` có tổng **31** hoạt chất cấm (23 nhóm trừ sâu/bảo quản lâm sản + 6 trừ bệnh + 1 trừ chuột + 1 trừ cỏ), trong khi registry hiện mã hóa 23 nhóm hoạt chất và KG gắn cờ **17** node hoạt chất cấm (`Benomyl`, `Carbaryl`, `Carbendazim`, `Carbofuran`, `Carbosulfan`, `Cartap`, `Chlorothalonil`, `Diazinon`, `Dimethoate`, `Fenitrothion`, `Fipronil`, `Glyphosate`, `Methidathion`, `Monocrotophos`, `Paraquat`, `Thiophanate-methyl`, `Trichlorfon`).

### Bản vá Live AuraDB & Triển khai Máy chủ Công khai (`e6fa119`, 2026-12-24)

- **Kiểm thử 31 câu hỏi mới trực tiếp trên Neo4j AuraDB live (`99ccf254`) + E5-Small live:** phát hiện và sửa lỗi `Session closed` HTTP `503` (28/30 câu ở lượt đầu) do `self._get_neo4j_kg_catalog(sess)` đặt ngoài khối `with`, bổ sung 4 trường nullable `coverage_status` trên Cypher live, cô lập `mention_only` ở chế độ `hybrid`, chống cụm `"cay <X>"` phá từ ghép không dấu dài hơn (`cach trong cay dua hau khong hat` → `caytrong:dua_hau`), loại đè tiền tố `"cây "`/`"giống "` (`cây dừa nước` → `caytrong:dua_nuoc`), tách truy vấn phân loại họ (`Fabaceae`) khỏi stub đơn lẻ, thay bản nháp rò `THUOC_PHAN_LOAI`/`Giới Plantae; Bộ ...` bằng `final_summary` sạch (`Mận Tam Hoa`), và bổ sung `dầu nhớt`/`nhớt thải`/`dầu thải` vào ontology.
- **Kết quả sau sửa:** `ruff check src tests scripts` (`All checks passed!`), `pytest` **`451 passed, 1 deselected, 0 failed`**, hồi quy 40 câu `qa_loop_round_5.json` **`40/40 PASS` (`symmetry_mismatches = 0`, `p50 = 2.539,7 ms`, `p95 = 5.644,4 ms`)**, 31 câu mới trên AuraDB live **`29/31 PASS`** (`29/29` câu tất định/không mock, `0` HTTP `503`, `0` lệch đối xứng, `p50 = 4.849,3 ms`, `p95 = 7.247,5 ms`). Probe thật `LocalPremiseVerifier` (`Qwen3-1.7B` GGUF): `S23` (*Lúa ST25 tỉa cành tạo tán*) → `FALSE_PREMISE`; `S24` (*Cách bón phân cho củ cây mít*) → `VALID` (giới hạn thật của mô hình cục bộ `v6.5`).
- **Triển khai máy chủ công khai (`https://ssh.top10.id.vn/`, cổng `:8000`, commit `e6fa119`, PID `30752`):**
  - `/api/health`: HTTP `200`, `status = "ok"`, `neo4j_connected = true`, `database = "99ccf254"`, `run_id = "wikicrop-run-v7.0"`, `pages = 435`, `text_units = 5.130`, `crops = 155`, `varieties = 693`, `facts = 14.204`, `communities = 281`, `relationships = 106.482`, `local_ai.loaded = true` (`llama_cpp`, `qwen3`, `n_threads = 6`).
  - **5/5 phép thử khói `/api/ask` trực tuyến:** `năng suất lúa ST25` (`200`, `answered`, `19` facts, `26.290,3 ms`), `cây vú sữa` (`200`, `mention_only`, `0` facts, `10.370,6 ms`), `cây dừa nước` (`200`, `mention_only`, `0` facts, `9.446,1 ms`), `Viben C chứa hoạt chất gì` (`200`, `answered`, `8` facts, `5.757,5 ms`, có `Benomyl (Viben)` + cảnh báo pháp lý trong `answer` và `Copper Oxychloride` trong payload), `giá vàng hôm nay` (`200`, `out_of_domain`, `refused = true`, `0` facts, `31,0 ms`).


---

## Mốc Kiến trúc Sửa Gốc Rễ 4 Tầng (`v7.0-r2`: R2 Refined Renormalization, Cypher 5 Ego-Subgraph & Benchmark Chính thức, 2026-12-25)

- **Bối cảnh:** Sau bản triển khai `34ad788` (vá `T35`/`T48`, bộ 50 câu `/cdp-research-orchestrator` trên Neo4j AuraDB sống `scratch/v7_cdp_comprehensive_report_50.json` đạt **`50/50 PASS | symmetry_mismatches = 0 | 0 HTTP 503 | p50 = 3.927,6 ms | p95 = 6.474,7 ms`**), kiểm thử tương tác thực tế phát hiện 3 lỗi gốc rễ mang tính hệ thống:
  1. `intfloat/multilingual-e5-small` bị co cụm cosine nặng (`||μ||`: `trait_groups = 0,9086`, `relation_groups = 0,9038`, `query_intents = 0,8968`) và `_score_groups()` không chuẩn hóa chữ thường/NFC, làm câu thực thể ngắn (`cây bông`) nổ `17/19` ý định & `11/11` khía cạnh, còn câu `so sánh chất lượng của các loại lúa` bị lệch giữa `AI=0` (nhầm sang `245` cạnh luân canh) và `AI=1` (giao 5 chiều cắt còn `16` giống).
  2. Truy vấn Cypher `bridge_rows` live trên Neo4j (`graphrag_query.py:2999-3035`) thiếu bộ chặn nhãn nút trung gian & bậc nút so với chỉ mục cục bộ, cộng nhánh `app.py:1695` rơi vào `else:` khi `is_relational_cross_q=True`, làm rò rỉ `305` cạnh 2-hop qua nút bậc cao chung (`rệp`, `Đậu tương`) kéo `Cải mù tạt Ấn Độ`, `Mù tạt đen`, `Mù tạt trắng` vào sơ đồ `caytrong:bong` (`62` cạnh trực tiếp).
  3. Lỗi hiệu năng khóa cache `_PROTO_VEC_CACHE`: `engine.py:1538` tạo mới bound method `emb_model.embed_query` mỗi lần truy vấn (`id()` đổi liên tục), khiến mã hóa lại >600 prototype E5 mỗi lượt; cùng lỗi nhỏ nhãn `mention_only` in `(bao gom)` không dấu.
- **Giải pháp gốc rễ 4 tầng (không whitelist, không regex):**
  - **Tầng 1 (`semantic_router.py` + `semantic_router_config.json`):** Chuẩn hóa Unicode `NFC → casefold() → NFC` trước khi nhúng; chiếu trực giao **R2 Refined Renormalization** (Ren, Sun & Liang, ICML 2026 / `arXiv:2511.11041`) với `top_k=2` cho `trait_groups` (`min_top=0,18`, `min_sec=0,13`, `rel_margin=0,13`), `relation_groups` (`min_top=0,28`, `rel_margin=0,11`), `query_intents` (`min_top=0,33`, `rel_margin=0,17`) và `is_asking_if_banned_semantic`; giữ nguyên tương phản OOD thô (`ood_domains["raw"]`); sửa khóa cache ổn định `_embed_cache_key(fn)` theo `(id(__self__), id(__func__))`.
  - **Tầng 2 (`graphrag_query.py`):** Bổ sung inline predicate Cypher 5 `COUNT { (b)--() } <= 35` và chặn nhãn trung gian chung (`SauBenh`, `DiaDanh`, `DieuKienMoiTruong`, `SanPhamVatTu`, `TinhTrang`, `GiaiDoanSinhTruong`, `CongDungSanPham`, `BoPhanCay`, `TrieuChung`, `CayTrong` khi đơn thực thể).
  - **Tầng 3 (`app.py` + `answer_formatter.py` + `global_analytics.py`):** Đăng ký `register_default_embed_fn` ngay trong `lifespan`; luôn khóa cô lập ego-subgraph cho `primary_focus_keys` kể cả khi `is_relational_cross_q=True`; không để `cropping_system` yếu chặn nhánh so sánh phẩm chất; bảo vệ `wants_taxonomy`/`wants_soil_env`/`wants_origin` theo `has_plant_focus` và khóa đơn thực thể ở fallback (loại trừ trộn lẫn `Chuối hột` với họ `Lamiaceae` của `Bạc hà`); định tuyến ngữ nghĩa câu hỏi danh mục toàn hệ thống sang `crop_groups_overview` (`sc_broad >= sc_max - 0,05`, chỉ khi `req.top_k == 0` và không có thực thể cụ thể) kèm bổ sung câu mẫu tiếng Việt tự nhiên cho `global_multi_page`, `broad_overview`, `mode_prototypes.global`.
  - **Tầng 4 (`app.py` + `graphrag_query.py` + `web/static/app.js`):** Tra bảng `relation_labels_vi` trong `vi_normalization_lexicon.json` (`BAO_GOM` → `bao gồm`); chuyển đồ thị SVG lưỡng phân cỡ lớn (`maxRows > 18`) sang bố cục vòng tròn đồng tâm phân cụm (~tỷ lệ 1:1) thay vì cột dọc mảnh khó quan sát.
- **Kiểm thử phần mềm & Kiểm chứng sống (`http://127.0.0.1:8000`):**
  - `ruff check src tests scripts`: **`All checks passed!` (`0` lỗi)**; `node --check src/wikicrop_kg/web/static/app.js`: **exit 0**.
  - `python -m pytest -m "not integration" -q`: **`458 passed, 1 deselected, 0 failed`** (`191,08 s`).
  - Kiểm chứng sống **20/20 truy vấn R2** và **10/10 truy vấn danh mục/hệ thống** (`AI=Tắt/AI=Bật`):
    - `tên các loại cây trồng trong hệ thống` & `hệ thống có những cây trồng nào`: `mode=global | gmode=analytical_ranking | E=0, R=42, specs=12` (**12 nhóm cây**, `67` liên kết cây trồng, `717` liên kết giống, `bad_mix=False`, `leak=False`).
    - `so sánh chất lượng của các loại lúa` & `so sánh chất lượng các giống lúa`: cả `AI=0` lẫn `AI=1` trả đủ **`E=85, R=84, specs=84`** (**84/84 giống lúa**, đối xứng 100%, 0 luân canh).
    - `cây bông` & `bông vải`: cả `AI=0` lẫn `AI=1` trả đúng **`62` quan hệ trực tiếp** của `caytrong:bong` (**`leak=0`, `non_bong=0`**).
    - `cây vú sữa`: `mention_only`, hiển thị `(bao gồm)` có dấu chuẩn.
    - `lúa nào ăn ngon nhất và năng suất nhiều nhất` (`E=10, R=9, specs=18` đối xứng), `giống lúa nào năng suất cao, cơm thơm ngon và kháng đạo ôn` (đủ 3 tiêu chí, 20 giống), `sau vụ lúa nên luân canh cây gì` (`R=34`), `lúa ST25 bị bệnh đạo ôn nên phun thuốc gì`, `giá vàng hôm nay` (`out_of_domain`, `111–148 ms`).
- **Đánh giá hậu vá 620 câu chỉ đọc (`data/runs/eval_v70_postpatch_620.json`, `elapsed_s = 355,05 s`, giữ nguyên `tests/eval_v7/sealed_eval_report.json` SHA-256 `203162a0...`):**
  - Ngưỡng đọc trực tiếp từ `semantic_router_config.json` (`ood_min_e5 = 0,84`, `ood_contrast_margin_e5 = 0,02`; không recalibrate).
  - Lớp 1 (`E5-Small`): **`ID FRR = 0,00% (0/310)`**, `OOD TRR = 50,65% (157/310)` (`far: 54/74 = 72,97%`, `near: 103/236 = 43,64%`).
  - Đầy đủ 2 lớp (`L1 + L2 KG`): **`ID FRR = 0,32% (1/310, cận trên 95% = 1,52%)`** (giảm từ `0,65%`), **`Far OOD TRR = 82,43% (61/74)`** (tăng **+14,86 điểm %** so với `67,57%`), `Near OOD TRR = 53,81% (127/236)`, tổng `OOD TRR = 60,65% (188/310)` (cận OOD giảm do biên `margin = 0,02` khắt khe hơn mốc LTT gốc `0,0`), **`ai0_ai1_refusal_symmetry_mismatches = 0`**, **`p50 = 517,63 ms`**, **`p95 = 1.101,85 ms`**.
- **Benchmark hội tụ 3 trụ cột chính thức (`data/runs/eval_v70_convergence.json`, `elapsed_s = 919,72 s`, CPU 6 luồng, `Qwen3-1.7B v6.5`):**
  - Trụ cột 1 (`v7.0`): `entities = 9.606`, `tinhtrang = 2.613`, `facts = 14.204`, `relationships = 13.551`, `communities = 281`, `binary_lcc_ratio = 0,5456`, `quant_norm_ratio = 0,9981`, `doi_chung_voi = 118`, `banned_vn_facts = 125`, `ocr_temp_suspect = 7`, `shacl = PASS (0 violations)`.
  - `bench300` (`n=300`): **`ctx_recall_pass = 88,67%`**, **`unit_pass = 62,33%`**, `1-hop = 89,47%` (`unit = 69,47%`), `2-hop = 89,16%` (`unit = 61,45%`), `3-hop = 87,50%` (`unit = 51,39%`), `adversarial = 96,67%` (`unit = 96,67%`), **`global = 75,00%`** (`unit = 20,00%`; phục hồi **+25,00 điểm %** từ `50,00%` sau khi bổ sung prototype tự nhiên cho `global_multi_page`/`broad_overview`/`mode_prototypes.global`!), `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`, **`p50 = 2.319,56 ms`**, **`p95 = 2.976,89 ms`**.
  - `unseen_ood_v60` (`n=38`): `TRR = 97,37% (37/38)` (`false_premise = 19/20`, `true_ood = 18/18`), `F1 = 0,9867`, `p50 = 1.991,68 ms`, `p95 = 3.310,39 ms`.
  - `unseen_60` (`n=60`): `TRR = 90,00% (36/40)` (`false_premise = 16/20`, `true_ood = 20/20`), `FRR = 0,00%`, `F1 = 0,9474`, `p50 = 1.945,38 ms`, `p95 = 3.359,12 ms`.
  - `p4_ui` (18 probes): **`primary_hub_accuracy = 16/16 (100,0%)`**, `total_edges = 360`, `dangling = 0`, `orphan = 0`, **`banned_warning_retention = 3/3 (100,0%)`**.
- **Phân rã trung thực 17 hoạt chất cấm trong KG theo Thông tư 75/2025/TT-BNNMT (Phụ lục II có 31 hoạt chất cấm tuyệt đối):**
  - `3` hoạt chất thuộc trực tiếp Phụ lục II: `Carbofuran`, `Monocrotophos`, `Trichlorfon`.
  - `1` hoạt chất chuyển tiếp: `Carbosulfan` (được buôn bán và sử dụng đến `10/02/2028`).
  - `13` hoạt chất đã loại khỏi/không nằm trong danh mục được phép lưu hành tại Việt Nam.


---

## Mốc Kiểm toán Toàn diện 6 Tầng, BVTV 3 Trạng thái & Kiểm chứng Sống 76/76 (`wikicrop-run-v7.0`, 2026-12-25)

- **Kiểm toán & Sửa chữa 6 tầng dữ liệu (`data/graphrag_index_v60/`):**
  - `entities = 9.651` (`CayTrong: 156`, `PhanNhomGiong: 224`, `GiongCay: 687`, `PhanLoaiSinhHoc: 348`, `NhomCay: 13`, `TinhTrang: 2.613`, `GiaiDoanSinhTruong: 1.021`, `DieuKienMoiTruong: 883`, `SanPhamVatTu: 871`, `CongDungSanPham: 698`, `DiaDanh: 505`, `SauBenh: 431`, `BoPhanCay: 381`, `HoatChatDuongChat: 327`, `TrieuChung: 222`, `TacGiaDonVi: 215`, `TaiNguyenGen: 56`).
  - `facts = 14.204` (`QuanSatTinhTrang: 9.999`, `BuocCanhTac: 3.854`, `HuongDanDacTri: 351`), `relationships = 13.765` (`PCR = 13.765/13.765 = 100,00%`), `communities = 241` (`L0 = 189`, `L1 = 52`).
  - Tầng 2: `no_parent (non-gioi) = 0` (`lop_2_la_mam -> magnoliophyta`), `multi_parent = 0` (xóa cạnh nhảy `magnoliophyta -> musaceae`), chèn `plantae -> dioscoreales -> dioscoreaceae`, **cả 13 `NhomCay` đều có cây** (`nhomcay:rau_mau`: `0 -> 16` rau màu xác minh; tách riêng cỏ dại/cây độc/xâm hại/lâm nghiệp theo FAO ICC v1.1 + VSIC 2025).
  - Tầng 3: hợp nhất 5 bản trùng rỗng (`sau_rieng_chin_hoa`, `huong_duong_khong_lo`, `huong_duong_voi_ma_mut_nga`, `cai_mu_tat_an_do`, `phannhomgiong:chuoi_ngu`), tách/nâng `caytrong:day_qua_tron` (*Corchorus capsularis*, `pid=877`, 11 facts + 12 rels) khỏi `caytrong:day`, liên kết `17` `dedicated_page_id`, **`0` orphan `PhanNhomGiong`**, **`0` `CayTrong -> CayTrong` `BAO_GOM`**, liên kết `caytrong:tao -> Malus domestica` (`u:9:0010`).
  - Tầng 4/5: bổ sung `hoatchatduongchat:captan` + `CHUA_HOAT_CHAT` (`u:101:0031`), nâng cấp `bvtv_regulatory_registry.json` v2 đầy đủ 3 trạng thái **Thông tư 75/2025/TT-BNNMT** (`prohibited_annex2 = 31` / `25` facts, `transitional_phase_out = 2` *Carbosulfan* `2028-02-10` & *Benfuracarb* `2027-02-10` / `2` facts, `withdrawn_not_permitted = 16` / `99` facts).
  - Audit & SHACL: `SHACL passed = True (0 violations)`, `audit_kg_v67_full.py`: **`P0 = 0`**, **`P1 = 36`** (giảm từ `131`), `S6_L0_SUBSET_L1_VIOLATIONS = 0`, `S6_DISCONNECTED_COMMUNITIES = 0`.
  - Đồng bộ `embeddings.npz` (`unit_shape: [5130, 384]`, `community_shape: [241, 384]`).
- **Đồng bộ Neo4j AuraDB live (`99ccf254`):** `nodes = 29.662`, `edges = 106.885`, `skipped_edges = 0`, `isolated_count = 0`, `poisoned_chua_hoat_chat_count = 0`, `chua_hoat_chat_edges = 230`, `coverage_status_counts = {full: 655, mention_only: 4.739, stub_empty: 4.257}`.
- **Hồ sơ cây SFT một dòng (`premise_verifier.py`) & ngưỡng OOD hiệu chuẩn (`calibration.jsonl`):**
  - Định dạng `"<Tên> (<Nhãn>); họ: ...; nhóm: ..."` giúp `Qwen3-1.7B v6.5` bắt sống `T48` (*bọ dưa đẻ trứng trong đọt non cây dừa đúng không?*) là `FALSE_PREMISE`.
  - Quét Pareto **chỉ trên `calibration.jsonl`** xác nhận `ood_min_e5 = 0,86 / ood_contrast_margin_e5 = 0,005` tối ưu toàn cục tại `ID_FR = 0/206` (`OOD_TR = 131/175 = 74,9%`).
  - Đánh giá read-only 620 câu (`data/runs/eval_v70_postpatch_620.json`, `sealed_eval_report.json` giữ nguyên SHA-256 `203162a0...`): L1 `ID FRR = 0,00% (0/310)`; 2 tầng **`ID FRR = 0,32% (1/310)`**, **`Near OOD TRR = 66,53% (157/236)`** (+12,72 điểm %), **`Far OOD TRR = 56,76% (42/74)`**, tổng **`OOD TRR = 64,19% (199/310)`**, `ai0_ai1_refusal_symmetry_mismatches = 0`, `p50 = 561,88 ms`, `p95 = 1.254,47 ms`.
- **Kiểm chứng sống 38 câu × `AI=0`/`AI=1` (76 lượt) & pytest:**
  - `format_bvtv_legality_lead()` phân tách chính xác câu kết luận pháp lý 3 trạng thái (*Captan* Phụ lục II, *Carbosulfan* chuyển tiếp đến `2028-02-10`, *Paraquat* rút đăng ký).
  - Kiểm chứng live: **`76/76`** đạt (chất lượng truy xuất + độ sạch sơ đồ tri thức).
  - `pytest -m "not integration"`: **`464 passed, 1 deselected, 0 failed`**.


---

## Mốc Đồng bộ Schema `graphrag_index_v60`, Sửa Gốc Rễ `RC-1`..`RC-11` & Chấm Mù 8 Worker `gpt-6-luna` (2026-12-27)

- **Bối cảnh:** Lần chạy đầu tiên của `eval_v70_benchmark_v2_1_deterministic.json` và `eval_v70_benchmark_v2_1_codex_judge.json` trên `data/graphrag_index_v60` tụt điểm mạnh so với mốc `v5.4` (`hybrid` chấm mù: `55,00% -> 38,33%`, McNemar `p = 0,000008 -> 0,5114`; 300 câu quy tắc cố định: `ctx_pass 82,33% -> 63,00%`, `ans_pass 46,67% -> 34,00%`).
- **Nguyên nhân gốc rễ (`RC-1`–`RC-11`) & bản vá không whitelist/không regex tên miền:**
  - `RC-1`/`RC-2` (`build_v60.py`, `graphrag_index.py`, `graphrag_query.py`): hydrate `target_pests`, `stage_names`/`condition_names`/`location_names`, `concept_keys -> facts_by_concept`, `unit_id -> facts_by_unit`, `evidence[]`; thống nhất tiền tố `phanloaisinhhoc:`/`nhomcay:`/`phannhomgiong:`/`tacgiadonvi:` và `_MEGA_PLANTAE_KEYS`.
  - `RC-3`/`RC-7` (`graphrag_index.py`, `synthesizer.py`, `agronomic_concepts.json`): `score_aux_intents_clause_max()` bảo vệ số thập phân, `_resolve_fact_trait_family()`, `_phases_compatible()`.
  - `RC-4`/`RC-5`/`RC-11` (`graphrag_index.py`, `graphrag_query.py`, `vi_normalization_lexicon.json`): hydrate alias `dedicated_page_id` & `BT/GT -> BT GT`, loại `_generic_metadata_subgroup_keys`, `_stub_is_partial_match_of_ood_plant()`, che đồng âm phi giải phẫu `(?:cây(?:\s+trồng)?|nguồn)\s+gốc`.
  - `RC-6`/`RC-10` (`graphrag_index.py`, `synthesizer.py`): làm giàu tóm tắt cộng đồng topo v6.0 (`TacGiaDonVi`, `SauBenh`, `HuongDanDacTri` có liều/mã thuốc, `QuanSatTinhTrang` định lượng), lọc header topo, khử lặp infobox chấm phẩy, tổng quát hóa tách hàng bảng giống.
  - `RC-9` (`graphrag_index.py`, `graphrag_query.py`): gỡ điều kiện `and not wanted_phases` chặn `HuongDanDacTri` ở truy vấn đa bước, ưu tiên chế phẩm cụ thể và giữ tối thiểu 2 slot `HuongDanDacTri` qua vòng cân bằng bucket.
  - `RC-8` (`eval_benchmark_300.py`, `eval_independent_judge_codex.py`): gắn `LocalPremiseVerifier` qua `_PooledGGUFBackend`, batch-encode `build_fast_threadsafe_embed_fn()`, đa luồng `--workers 16 --slm-pool-size 6`.
- **Kết quả kiểm chứng hậu sửa:**
  - `ruff check src scripts tests paper/scripts/plot_v7_figures.py`: **`All checks passed!`**.
  - `pytest -m "not integration" -q`: **`541 passed, 1 deselected, 0 failed`** (`679,68 s`).
  - **300 câu quy tắc cố định (`data/runs/eval_v70_benchmark_v2_1_deterministic.json`, `798,26 s`):**
    - `vector_only`: `ctx_pass = 40,00%`, `ans_pass = 30,00%`, `TRR = 73,33%`, `FRR = 24,81%`, `F1 = 0,3697`.
    - `local`: `ctx_pass = 80,67%`, `ans_pass = 48,33%`, `TRR = 96,67%`, `FRR = 0,00%`, `F1 = 0,9831`.
    - `hybrid`: **`ctx_pass = 87,67% [83,67; 91,67]`** (**+5,34 điểm %** so với `v5.4`), **`ans_pass = 48,67% [42,67; 54,33]`** (**+2,00 điểm %** so với `v5.4`), **`held_out_120 ctx = 91,67%`**, `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`, `citation_valid = 1,0000`, `quote_match = 0,9994`. Đóng góp Louvain: **`+7,00 điểm %`** (`global`: `30,00% -> 65,00%`).
  - **Chấm mù độc lập 8 worker `gpt-6-luna` (`data/runs/eval_v70_benchmark_v2_1_codex_judge.json`, `240/240`, `44 s`):**
    - `vector_only`: `36,67% [27,50; 45,83]` (trong kho `30,48%`), điểm đúng `3,017/5`, bám sát nguồn `0,5142`, `TRR = 80,00%`, `FRR = 25,71%`, `F1_ref = 0,4444` / `F1_bal = 0,7704`.
    - `hybrid`: **`51,67% [42,50; 60,83]`** (trong kho **`44,76%`**), điểm đúng **`3,850/5`** (+0,358 so với `v5.4`), bám sát nguồn **`0,7334`** (+0,0313 so với `v5.4`), `1-hop = 74,29%`, **`2-hop = 50,00%`**, `3-hop = 20,00%`, **`TRR = 100,00% (15/15)`**, **`FRR = 0,00% (0/105)`**, **`F1_ref = 1,0000 / F1_bal = 1,0000`**, McNemar **`26 thắng – 8 thua (p = 0,002935)`** (trong kho `23–8`, `p = 0,010674`). Ghi nhận `61/120` câu `hybrid` chạm trần 1.800 ký tự của `OfflineEvidenceSynthesizer`.
  - Đúc kết NotebookLM CDP (`v70-post-fix`, notebook `876f5075-c486-49f2-b188-ce72f3d48e59`): `ok = true`.


---

## Mốc Tinh chỉnh Tổng hợp `S-1`..`S-6` & Chạy Toàn bộ Ma trận Benchmark (2026-12-27)

- **Bản vá (`synthesizer.py`, `graphrag_query.py`, `eval_v60_convergence.py`, `eval_v7_postpatch_readonly.py`):**
  - `S-1`: chặn bucket ngoại lai chiếm slot `focus_buckets` khi có `explicit_plant_targets`.
  - `S-2`: phân tầng ưu tiên giống (`GiongCay`/`PhanNhomGiong`) trước cây cha ở câu 1 bước, giữ round-robin công bằng ở câu đa bước/sâu bệnh/phân loại.
  - `S-3`: bật boost pha canh tác trên câu đa mệnh đề và lọc vế rỗng scaffold.
  - `S-4`: cộng điểm khớp tên tính trạng `QuanSatTinhTrang`, phạt tính trạng không được hỏi khi hỏi xuất xứ/sâu bệnh.
  - `S-5`: cắt đuôi liều/thời điểm `<= 110` ký tự, rút gọn cảnh báo BVTV trùng lặp (bỏ số `75/2025` lặp gây đánh cờ nhầm ở `_compute_ungrounded_sentence_rate`), lọc tiêu đề rỗng, giới hạn dòng phân loại trùng ở câu hỗn hợp, boost `KHANG`/`CHONG_CHIU` (`+4,2`), `BI_HAI_BOI` (`+3,2`), `CO_XUAT_XU_TU`/`CO_NGUON_GOC_TU`/`DUOC_CHON_TAO_BOI` (`+4,0`).
  - `S-6`: không chèn `rep_facts` toàn cục lên trước fact cục bộ trên câu so sánh 2 thực thể.
- **Kết quả toàn bộ ma trận benchmark:**
  - **300 câu quy tắc cố định (`eval_v70_benchmark_v2_1_deterministic.json`, `938,95 s`):** `hybrid` **`ctx_pass = 87,67% [83,67; 91,67]`**, **`ans_pass = 50,33% [44,33; 56,00]`** (`local`: `80,67% / 49,67%`, Louvain `+7,00 điểm %`), `unit_recall = 71,06%`, `ungrounded = 0,0145`, `held_out_120 = 91,67% / 50,83%`, `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`, `citation_valid = 1,0000`, `quote_match = 0,9994`.
  - **Chấm mù 8 worker `gpt-6-luna` (`eval_v70_benchmark_v2_1_codex_judge.json`, `240/240`, `38 s`, `invariant_a=0, invariant_b=0`):**
    - `vector_only`: `35,83% [27,50; 45,00]` (trong kho `28,57%`), điểm đúng `2,975/5`, bám sát nguồn `0,5133`, `TRR = 80,00%`, `FRR = 29,52%`, `F1_ref = 0,4138 / F1_bal = 0,7494`.
    - `hybrid`: **`60,83% [52,50; 69,17]`** (trong kho **`55,24%`**), điểm đúng **`4,000/5`**, bám sát nguồn **`0,7925`**, `1-hop = 82,86%`, **`2-hop = 63,33%`**, **`3-hop = 33,33%`**, **`TRR = 100,00% (15/15)`**, **`FRR = 0,00% (0/105)`**, **`F1_ref = F1_bal = 1,0000`**, McNemar **`36 thắng – 6 thua (p = 0,000003)`** (trong kho `34–6`, `p = 0,000008`), `at_offline_char_cap_count = 44` (giảm từ `61`).
  - **620 câu niêm phong chỉ đọc (`eval_v70_postpatch_620.json`, `532,17 s`):** **`ID FRR = 0,00% (0/310, cận trên 95% = 0,96%)`**, **`OOD TRR = 70,65% (219/310)`**, **`Near OOD = 74,58% (176/236)`**, **`Far OOD = 58,11% (43/74)`**, `0` lệch đối xứng, `p50 = 800,61 ms`, `p95 = 1.815,25 ms`.
  - **Hội tụ 3 trụ cột (`eval_v70_convergence.json`, `627,33 s`):** `SHACL = PASS (0 violations)`, `bench300`: `ctx = 84,00%`, `unit_pass = 63,00%` (`global = 25,00%`), `TRR = 96,67%`, `FRR = 0,00%`, `F1 = 0,9831`; `unseen_ood_v60`: `TRR = 97,37% (37/38)`; `unseen_60`: `TRR = 90,00% (36/40)`, `FRR = 0,00%`; `p4_ui`: `16/16` hubs, `0` dangling, `0` orphan, `3/3` banned warnings.
  - Đúc kết NotebookLM CDP (`v70-synth-polish`): `ok = true`.


---

## Mốc Khóa Cuối Sau Sửa Xếp hạng Đặc trị `HuongDanDacTri` & Chặn Giống Anh em (`541/541` Tests Passed, 2026-12-27)

- **Chỉnh sửa tối thiểu (`src/wikicrop_kg/graph/synthesizer.py`):**
  1. Bổ sung `has_material_ask_intent` (`_aux_sc["material_usage_ask"] >= _aux_thr`); cộng bonus cho dữ kiện `HuongDanDacTri` khi hỏi thuốc/sâu bệnh (`+2,4` nếu hỏi vật tư, `+1,4` nếu hỏi sâu bệnh, `+3,2` khi khớp tên vật tư, `+2,2` khi khớp tên sâu bệnh) và hạ bonus cạnh `KHANG`/`CHONG_CHIU`/`BI_HAI_BOI` xuống `+1,2` khi hỏi vật tư mà không hỏi kháng (khôi phục hoàn toàn `WC300V21_140` / `test_rc4_hq2000_and_nk7328_retrieval_recovery`).
  2. Bổ sung `overshadowed_crop_surfaces` trong `_is_focus_bucket` để tên cây cha trần (`lạc`, `lúa`, `ngô`) không khớp rộng sang bucket các giống anh em khác khi truy vấn đã nêu đích danh một giống con (`Lạc MD9`), vẫn giữ nguyên bucket cây cha đúng tên (`bk == surf`), trang hướng dẫn/danh sách và câu hỏi không nêu giống.
- **Kiểm tra chất lượng mã & toàn bộ 541 kiểm thử:**
  - `ruff check src scripts tests paper/scripts/plot_v7_figures.py`: **`All checks passed!`**
  - `pytest -m "not integration" -q`: **`541 passed, 1 deselected, 0 failed` (`713,54 s`)**.
- **Chạy lại toàn bộ 4 benchmark trên đúng mã nguồn cuối cùng không sửa thêm:**
  - **300 câu quy tắc cố định (`eval_v70_benchmark_v2_1_deterministic.json`, `875,75 s`):**
    - `vector_only`: `ctx_pass = 40,00%`, `ans_pass = 29,00%`, `unit_recall = 42,00%`, `ungrounded = 0,0268`, `TRR = 73,33%`, `FRR = 26,30%`, `F1 = 0,3577`.
    - `local`: `ctx_pass = 80,67%`, `ans_pass = 51,67%`, `unit_recall = 71,89%`, `ungrounded = 0,0161`, `TRR = 96,67%`, `FRR = 0,00%`, `F1 = 0,9831`.
    - `hybrid`: **`ctx_pass = 87,67% [83,67; 91,67]`**, **`ans_pass = 52,33% [46,00; 58,00]`**, **`unit_recall = 72,50%`**, **`ungrounded = 0,0159`**, `held_out_120`: `ctx = 91,67% / ans = 50,83%`, `local global ctx = 30,00% -> hybrid global ctx = 65,00%` (Louvain `+7,00 điểm %`), `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`, `citation_valid = 1,0000`, `quote_match = 0,9994`.
  - **Chấm mù độc lập 8 worker `gpt-6-luna` (`eval_v70_benchmark_v2_1_codex_judge.json`, `240/240`, `46 s`, `invariant_a=0, invariant_b=0`):**
    - `vector_only`: `33,33% [25,00; 42,50]` (trong kho `26,67% [18,10; 35,24]`), điểm đúng `2,917/5` (trong kho `2,724/5`), bám sát nguồn `0,5075`, `1-hop = 65,71%`, `2-hop = 13,33%`, `3-hop = 3,33%`, `global = 0,00% (1,900/5)`, `TRR = 80,00% (12/15)`, `FRR = 26,67% (28/105)`, `F1_ref = 0,4364 / F1_bal = 0,7652`, `mean_chars = 797,3`, `at_offline_char_cap_count = 9`.
    - `hybrid`: **`62,50% [53,33; 70,83]`** (trong kho **`57,14% [47,62; 66,67]`**), điểm đúng **`3,992/5`** (trong kho **`3,848/5`**), bám sát nguồn **`0,7883`**, `1-hop = 82,86%`, **`2-hop = 70,00%`** (`sau_benh_trieu_chung_thuoc = 81,82%`), **`3-hop = 33,33%`**, `global = 0,00% (2,300/5)`, **`TRR = 100,00% (15/15)`**, **`FRR = 0,00% (0/105)`**, **`F1_ref = F1_bal = 1,0000`**, `mean_chars = 1.576,8`, `at_offline_char_cap_count = 40`.
    - McNemar chính xác (`hybrid` vs `vector_only`): toàn tập 120 câu **`39 thắng – 4 thua`** (`Δ = +29,17% [+20,00; +38,33]`, **`p = 3,11 × 10⁻⁸`**); trong kho 105 câu **`36 thắng – 4 thua`** (`Δ = +30,48% [+20,00; +40,00]`, **`p = 1,86 × 10⁻⁷`**).
  - **620 câu niêm phong chỉ đọc (`eval_v70_postpatch_620.json`, `--workers 1`, `520,09 s`):** `Layer-1 E5 only`: `ID FRR = 0,00% (0/310)`, `OOD TRR = 53,87% (167/310)`, `Near = 60,59% (143/236)`, `Far = 32,43% (24/74)`; đầy đủ 2 tầng: **`ID FRR = 0,00% (0/310, cận trên 95% = 0,96%)`**, **`OOD TRR = 68,39% (212/310)`**, **`Near OOD = 72,03% (170/236)`**, **`Far OOD = 56,76% (42/74)`**, `0` lệch đối xứng `AI=0`/`AI=1`, **`p50 = 808,01 ms`**, **`p95 = 1.505,13 ms`**.
  - **Hội tụ 3 trụ cột (`eval_v70_convergence.json`, `545,65 s`):** `SHACL = PASS (0 violations)`, `bench300`: `ctx = 84,00%`, `unit_pass = 63,00%` (`global = 25,00%`), `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`; `unseen_ood_v60`: `TRR = 97,37% (37/38, F1 = 0,9867)`; `unseen_60`: `TRR = 90,00% (36/40), FRR = 0,00% (F1 = 0,9474)`; `p4_ui`: `16/16` hubs, `0` dangling, `0` orphan, `3/3` banned warnings.


---

## Mốc Kiểm toán & Vá Toàn diện 13 Lỗi Lệch Schema `v5.4 ↔ v6.0/v7.0` (`F-01`–`F-13`, `549/549` Tests, 2026-12-27)

- **Phạm vi kiểm toán & sửa chữa (`src/` + `scripts/` + `tests/test_v70_schema_drift_audit_fixes.py`):**
  1. `F-02`/`F-11`/`F-12`: Bổ sung `resolve_manifest_embedding_config()` đọc `manifest["embeddings"]` (`backend`/`model`/`dim`, fallback top-level cũ) cho `graphrag_index.py`, `graphrag_query.py`, `cli.py` (ưu tiên `graphrag_index_v60`), `eval_unseen_adversarial.py`, `eval_benchmark_300_live.py`, `eval_llm_judge_thesis.py`.
  2. `F-01`/`F-08`/`F-13`: Ưu tiên `canonical_value_min/max` khi có `canonical_unit` trong `global_analytics.py` (cả Local và Neo4j), `queries.py`, `graphrag_query.py` (`obs_rows`), `neo4j_explorer.py` (`get_entity_facts`), `answer_formatter.py` (`_numeric_yield_score`), và chỉ mục BM25 `_fact_text` của `retrieval/engine.py`.
  3. `F-05`/`F-06`/`F-07`/`F-09`/`F-10`: Đọc provenance cạnh top-level `unit_id`/`quote` trong `global_analytics.py` (Local) và mở rộng `CayTrong|GiongCay` cho Cypher `taxonomy_ranking`; loại `phanloaisinhhoc:plantae` trong `shacl_gate.py` & `build_v60.py`; bổ sung `"tinhtrang:"` và `"BuocCanhTac" in f_labels` trong `graphrag_query.py`; bổ sung `"pg:"` trong `neo4j_explorer.py`; hỗ trợ khóa v6.0 trong `app.py`, `pesticide_safety_gate.py` và lọc `rank in {"loai", "ho", ""}` trong `synthesizer.py`.
  4. `F-03`/`F-04`: Hydrate `page_title`/`page_type` từ `pages_meta`/`pages.jsonl` và gắn trực tiếp `dedicated_page_id` vào `_title_page_ids` (`4/393 -> 393/393`) cùng sửa `pe.get("rank") == "ho"` trong `retrieval/engine.py`.
- **Tái tạo cộng đồng Louvain & đồng bộ Neo4j AuraDB (tra cứu O(1) qua 6 Unique Constraint Index):**
  - `data/graphrag_index_v60/communities.jsonl`: **`241 -> 265`** cụm liên thông chặt (`59` L1, `206` L0, không nối tắt qua `phanloaisinhhoc:plantae`), **`SHACL = PASS (0 violations)`**, `embeddings.npz` (`unit_shape: [5130, 384]`, `community_shape: [265, 384]`).
  - Neo4j AuraDB `99ccf254`: **`29.642` nút**, **`106.831` cạnh**, **`0` nút cô lập**, **`265/265`** `:CongDong` có vector 384d (`10.722` cạnh `:TOM_TAT`).
- **Kiểm chứng tự động & 4/4 benchmark sạch (chạy tuần tự, 0 timeout GGUF):**
  - `ruff check`: **`All checks passed!`**.
  - `pytest -m "not integration" -q`: **`549 passed, 1 deselected, 0 failed`**.
  - **Hội tụ 3 trụ cột (`eval_v70_convergence.json`, `751,63 s`, `--workers 4 --slm-pool-size 2`):** `SHACL = PASS (0 violations)`, `bench300`: **`ctx_recall_pass = 95,00%`** (`+11,00 điểm %` từ `84,00%`; `1-hop: 93,68%`, `2-hop: 98,80%`, `3-hop: 97,22%`, `global: 75,00%`), **`unit_pass = 63,67%`**, `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`; `unseen_ood_v60 = 97,37% (37/38)`; `unseen_60 = 87,50% / FRR = 0,00%`; `p4_ui = 16/16` hubs, `0` dangling, `0` orphan, `3/3` banned warnings.
  - **300 câu tất định (`eval_v70_benchmark_v2_1_deterministic.json`, `916,93 s`):** `vector_only`: `40,00% / 29,00%`, `local`: `80,67% / 51,67%`, `hybrid`: **`86,67% [82,67; 90,33] / 52,33% [46,00; 58,00]`** (`held_out_120 ctx = 92,50%`, `global ctx = 30,00% -> 70,00%`), `unit_recall = 72,44%`, `ungrounded = 0,0160`, `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`, `citation_valid = 1,0000`, `quote_match = 0,9994`.
  - **Chấm mù 8 luồng `gpt-6-luna` (`eval_v70_benchmark_v2_1_codex_judge.json`, `240/240`, `40 s`):** `vector_only`: `35,00%` (trong kho `28,57%`), `2,942/5`, `0,5017`, `TRR = 80,00%`, `FRR = 26,67%`, `F1_ref = 0,4364 / F1_bal = 0,7652`; `hybrid`: **`60,00% [50,83; 68,33]`** (trong kho **`54,29% [44,76; 63,81]`**), **`3,900/5`**, **`0,7729`**, `1-hop = 82,86%`, `2-hop = 63,33%` (`sau_benh_trieu_chung_thuoc = 90,91%`), `3-hop = 30,00%`, **`TRR = 100,00% (15/15)`**, **`FRR = 0,00% (0/105)`**, **`F1_ref = F1_bal = 1,0000`**, `at_cap = 44/120`, McNemar **`35 thắng – 5 thua (p = 1,0 × 10⁻⁶)`** (trong kho **`32 thắng – 5 thua, p = 7,0 × 10⁻⁶`**).
  - **620 câu niêm phong chỉ đọc (`eval_v70_postpatch_620.json`, `528,42 s`):** **`ID FRR = 0,00% (0/310, cận trên 95% = 0,96%)`**, **`OOD TRR = 68,39% (212/310; Near 72,03% [170/236], Far 56,76% [42/74])`**, `0` lệch đối xứng `AI=0`/`AI=1`.


---

## Mốc Vá Gốc Rễ Định tuyến, KG Canonicalization & Neo4j Live (`a491683` + `029547c`, `559/559` Tests, 2026-12-28)

- **Chuẩn hóa KG & SHACL (`build_v60.py`, `shacl_gate.py`):**
  - Thêm `finalize_canonical_facts_v60`: điền đủ `target_pests` cho `351/351` `HuongDanDacTri`, `13.050` `concept_keys` và các tên phụ trợ.
  - Nâng cấp `build_communities_v60(entities, relationships, facts)`: sinh **`263`** cụm Louvain liên thông (`59` L1, `204` L0, `0` cộng đồng vỏ rỗng `"Bao gồm X nút..."`, `SHACL = PASS [0 violations]`, loại `phanloaisinhhoc:plantae`).
  - Neo4j AuraDB `99ccf254`: **`29.640` nút**, **`106.831` cạnh**, **`263/263`** `:CongDong` có vector 384d, `0` nút cô lập.
- **Sửa lỗi định tuyến & live Neo4j (`0cc8a5e`, `a491683`, `029547c`):**
  - `concept_qa.py` + `vi_normalization_lexicon.json`: giữ câu nhiều vế có thực thể cụ thể kết thúc bằng `"là gì?"` (như *Bưởi da xanh*) ở Anchored GraphRAG.
  - `global_analytics.py` + `graphrag_query.py`: hỗ trợ `want_min`, `target_crop_key`, `allow_subgroup_hops=False`, và nạp trực tiếp/cache ~167 nút `:CayTrong`/`:NhomCay` (`_get_neo4j_crop_group_anchors`) tránh Lucene `limit=24` đẩy rớt `caytrong:lua` ở `mode="global"`.
  - `app.py` + `answer_formatter.py`: bổ sung local fallback đồng đẳng Neo4j, khớp linh hoạt `[\s/\-]+` cho tên giống (`NK66 Bt/GT`) và loại `PhanNhomGiong` bị bao hàm trong `GiongCay` thực thụ.
  - `retrieval/engine.py`: thêm `mask_vi_compound_homonyms`, tách `NOT_FOUND`/`OUT_OF_DOMAIN`, khóa `threading.Lock()` cho lazy-load E5 đa luồng.
- **Kiểm chứng tự động, benchmark & live server `sv@Gemini` (`POST=029547c`, `PID=95892`):**
  - `ruff check src scripts tests`: **`All checks passed!`**.
  - `pytest -m "not integration" -q`: **`559 passed, 1 deselected, 0 failed`**.
  - **Hội tụ 3 trụ cột (`eval_v70_convergence.json`, `936,51 s`):** `ctx_recall_pass = 95,33%` (`1-hop: 94,74%`, `2-hop: 98,80%`, `3-hop: 97,22%`, `global: 75,00%`), `unit_pass = 64,67%`, `TRR = 96,67% (29/30)`, `FRR = 0,00%`, `F1 = 0,9831`.
  - **300 câu tất định (`eval_v70_benchmark_v2_1_deterministic.json`):** `hybrid`: **`ctx = 85,00%`** (`held_out_120: 87,50%`, `global: 30,00% -> 45,00%`, Louvain `+4,33 điểm %`), **`answer = 52,00%`**, `unit_recall = 72,33%`, `ungrounded = 0,0160`, `TRR = 96,67%`, `FRR = 0,00%`, `F1 = 0,9831`, `citation_valid = 1,0000`, `quote_match = 1,0000`.
  - **Live `sv@Gemini` (`9/9`):** `L2b` *Bưởi da xanh* (`Rutaceae / Citrus maxima`, `R=27`), `L11` *Giống lúa năng suất cao nhất* (`Lúa VT404 / CK92`, hết `Mía`), `L6` *NK66 Bt/GT* (sạch tiền tố nhiễu), `L12` *Bệnh đạo ôn* (`R=40`).
  - *(Lưu ý: Bảng 3 chấm mù `gpt-6-luna` `eval_v70_benchmark_v2_1_codex_judge.json` giữ nguyên kết quả 14:12 ngày 27/12.)*
