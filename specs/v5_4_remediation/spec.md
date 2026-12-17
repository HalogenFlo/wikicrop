# WikiCrop-KG v5.4 Remediation Specification (SDD)

Tài liệu đặc tả hệ thống cho bản sửa lỗi toàn diện **WikiCrop-KG v5.4**, **Benchmark-300 v2.1**, **GraphRAG Retriever & Judge v5.4**, **KC-1 Human Review Tooling** và **Paper Sync**. Bản `v5.4` bảo toàn nguyên vẹn `schemas.py`, `prompts.py`, `data/checkpoints.sqlite` (`0` LLM re-extraction) và các artifact đóng băng của `v5.2`/`v5.3` (`data/graphrag_index/`, `data/graphrag_index_v53/`, `wikicrop_benchmark_300_v2.jsonl`).

## 1. Yêu cầu Knowledge Graph v5.4 (`REQ-KG54-01..07`)

- **REQ-KG54-01 (Cách ly triệt để trang nguồn lỗi `{245, 331, 382, 863, 864}` — Sửa Blocker `REQ-KG-10`)**:
  - `AC-KG54-01a`: Mọi `QuanSatTinhTrang`, `HuongDanDacTri`, `BuocCanhTac` thuộc `quarantined_infobox_pages` (`{245, 331, 382, 863, 864}`) MUST có `source_quarantined = True` trên mọi `unit_id` (không lọc theo `.endswith(":0000")`).
  - `AC-KG54-01b`: Loại bỏ 100% `cach_goi` và cạnh infobox nhiễm chéo từ `:0000` của các trang này (vd `'Taiwan Guava'`, `'Ổi Lê'`, `'Ổi Đài Loan'`, `'Ổi Đài Loan (Ổi Lê)'`, `CO_XUAT_XU_TU -> diadanh:dai_loan` trên `variety:oi:oi_ruot_do`; `'Mía ROC27'` trên `variety:mia:mia_vn08_270`; `'Chuối Cau'` trên `variety:chuoi:chuoi_sap`).
  - `AC-KG54-01c`: `scripts/audit_kg_index.py` chỉ tính `tier3_quarantined_waived` khi xác minh thực tế trên `facts.jsonl`/`entities.jsonl` thỏa điều kiện cách ly (`source_quarantined == True` cho toàn bộ fact trang đó + 0 alias nhiễm chéo, hoặc `ocr_temp_suspect == True` cho đúng `fact_id`).

- **REQ-KG54-02 (Hợp nhất gần-trùng cùng nhãn & Xử lý va chạm xuyên nhãn)**:
  - `AC-KG54-02a`: Dùng `data/curation/kg_curation_v54.json` + chuẩn hóa khóa khử dấu chấm/phẩy/khoảng trắng/gạch nối (bảo toàn khoảng số dạng `1-2` vs `12`) và hậu tố `__hash` trong cùng nhãn (`Karate 2.5EC`/`2,5EC`/`25EC`, `Bulldock 2,5EC`/`25EC`, `Dipel 3.2WP`/`32WP`, `Canxi`/`Can xi`, `Kali`/`Ka li`, `Thừa Thiên - Huế`/`Thừa Thiên Huế`...); giữ biến thể vào `cach_goi`.
  - `AC-KG54-02b`: Gộp `:CayTrong` trùng (`Đậu Bambara` + `Đậu phộng Bambara`, `Cải Mù tạt` + `Cải bẹ xanh`, hợp nhất/phân định `Đậu tương`/`Đậu nành rau` theo curation v5.4); Việt hóa tên khoa học còn sót (`Echinochloa colona`, `Teosinte`, `Tripsacum`, `Volkameriana`, v.v.) kèm `vai_tro` chuẩn.
  - `AC-KG54-02c`: Xử lý sạch va chạm xuyên nhãn bất hợp lý (`crop:bac_ha_au:extracted`, `crop:chuoi_hot:extracted`, `crop:hung_lui:extracted`, `crop:coix:extracted`, `crop:co_long_vuc:extracted`, các bệnh/sâu lọt sang `DieuKienMoiTruong`, v.v.).

- **REQ-KG54-03 (Làm sạch `taxon:plantae` & Phân tông `-inae`)**:
  - `AC-KG54-03a`: Loại/ánh xạ `cajaninae`, `phaseolinae`, `ricininae`, `calycinae` (hậu tố `-inae`) và phân chi `ceratotropis` khỏi bậc `Chi`; chỉ giữ đúng 5 bậc `Gioi -> Bo -> Ho -> Chi -> Loai`.
  - `AC-KG54-03b`: `0` cạnh `THUOC_PHAN_LOAI -> taxon:plantae` khi thực thể đã có taxon cụ thể hơn.
  - `AC-KG54-03c`: Nối các loài/chi/họ mồ côi về chi/họ/bộ hợp lệ đã có trong đồ thị (và tách taxon nấm/vi khuẩn khỏi `taxon:plantae`), giảm tối đa `taxon:plantae -> PhanLoaiSinhHoc`.

- **REQ-KG54-04 (Sửa đảo cực ngữ nghĩa `THICH_HOP_VOI`)**:
  - `AC-KG54-04a`: Kiểm tra `quote` của mọi cạnh `THICH_HOP_VOI -> DieuKienMoiTruong` mang điều kiện bất lợi (`biến đổi khí hậu`, `xâm nhập mặn`, `hạn hán`, `ngập úng`, `phèn`, `sương muối`, `rét`, ...); nếu câu gốc nói thách thức/bất lợi/bị hại mà không khẳng định chịu/thích hợp với điều kiện đó thì chuyển thành `NHAY_CAM_VOI` hoặc loại bỏ.

- **REQ-KG54-05 (Sửa backfill `page_structure`)**:
  - `AC-KG54-05a`: Loại bỏ gán mù `*_first_pid`; tìm `text_unit` nơi hai đầu mút cùng xuất hiện để gắn đúng `unit_id` + `quote` nguyên văn, chỉ giữ `page_structure` khi cả 2 cùng trang nguồn, và bỏ cạnh mồ côi không có bằng chứng đồng xuất hiện.

- **REQ-KG54-06 (Mở rộng `trait_families.py`)**:
  - `AC-KG54-06a`: Bổ sung regex cho `Phản ứng với rầy nâu/đạo ôn/...`, `Độ trở hồ`/`Nhiệt độ hóa hồ`, `Diện tích trồng/gieo trồng`, `Giá bán/Doanh thu`, `Số nải/gióng/chồi/dảnh`, `Mức bội thể/Nhiễm sắc thể`, đạt `quant_facts_trait_family_coverage >= 0.98` (`98%`).

- **REQ-KG54-07 (Làm giàu `communities.jsonl` + `manifest.json` + LCC phẳng)**:
  - `AC-KG54-07a`: `communities.jsonl` bổ sung tóm tắt định lượng tiêu biểu theo giống (năng suất, TGST, tính kháng từ fact hợp lệ không `source_quarantined`) vào `tom_tat` & `diem_noi_bat`, tách nhiễu nối chéo (vd `Sắn` trong cộng đồng `Lúa`).
  - `AC-KG54-07b`: `data/graphrag_index_v54/manifest.json` ghi `"schema_version": "wikicrop-v5.4-graphrag"`.
  - `AC-KG54-07c`: Xuất đủ cạnh/liên kết nối fact trong `graphrag_index.py` để LCC trên file phẳng JSONL đạt `100%` (`1.0`).

- **REQ-KG54-08 (Khử va chạm xuyên nhãn vùng biên & lỗi chính tả `'manga'`)**:
  - `AC-KG54-08a`: Bổ sung `concept_reclassifications` vào `data/curation/kg_curation_v54.json` chuyển 17 khái niệm vùng biên lấn nhãn (chế biến sang `CongDungSanPham`, `củ nhỏ` sang `TrieuChung`, `cải dầu mùa đông` sang `PhanNhomGiong`, giai đoạn/sau thu hoạch sang `GiaiDoanSinhTruong`, 4 mùa vụ + `đất phèn`/`đất thịt`/`nước mặn` sang `DieuKienMoiTruong`) và gộp `hoatchatduongchat:manga` về `hoatchatduongchat:mangan` (giữ `'manga'` trong `aliases`), viết lại toàn bộ cạnh N-ary/domain hợp đồng.

- **REQ-KG54-09 (Cụ thể hóa `LIEN_QUAN_DEN` cho `GiaiDoanSinhTruong` và `TrieuChung`)**:
  - `AC-KG54-09a`: Bổ sung `CO_GIAI_DOAN` vào `schema_contract.py` & `audit_kg_index.py`; chuyển `LIEN_QUAN_DEN` sang `CO_GIAI_DOAN` (`GiaiDoanSinhTruong`) và `CO_TRIEU_CHUNG` (`TrieuChung`), hỗ trợ mở rộng cầu nối trong `graphrag_query.py`.

- **REQ-KG54-10 (Bắc cầu tự động `HuongDanDacTri -> HoatChatDuongChat` từ `CHUA_HOAT_CHAT`)**:
  - `AC-KG54-10a`: Bổ sung `bridge_pesticide_active_ingredients` nối `SU_DUNG_VAT_TU` tới `HoatChatDuongChat` qua tên sản phẩm chính xác hoặc gốc tên thuốc sạch (`<= 2` hoạt chất, không từ chung), không ảnh hưởng fact cách ly và không sinh cạnh domain thiếu quote.

## 2. Yêu cầu Benchmark-300 v2.1 (`REQ-B300V21-01..06`)

- **REQ-B300V21-01**: Sinh 100% từ dữ liệu thô Stage-1 (`pages.jsonl`, `text_units.jsonl`), loại 5 trang lỗi `{245, 331, 382, 863, 864}`, `0` giao thoa trang giữa `dev` (`180`) và `held_out_test` (`120`).
- **REQ-B300V21-02**: Tăng lực thống kê `held_out_test` với `global >= 10` và `adversarial = 15` (`30` adversarial toàn bộ: `15 true_ood` vắng mặt 100% toàn văn + `15 false_premise`).
- **REQ-B300V21-03**: `0` lệch câu hỏi↔GT (`1-hop_xuat_xu_chon_tao`), `0` `'Chưa xác định'`/`'Không rõ'`, `0` số trần/đơn vị đứng lẻ, sửa fallback `3b_t1`/`t3a_t2`, bắt trọn `'Tilt Super 300EC'`.
- **REQ-B300V21-04**: `>= 60%` câu `3-hop` ẩn ít nhất 1 thực thể/trang cầu nối trung gian; 100% `2-hop`/`3-hop` qua `_verify_cross_page_non_redundant`.
- **REQ-B300V21-05**: `0` câu chứa `"(hồ sơ kỹ thuật)"`, không dùng dấu `/` tên trường, `<= 12` câu/khung, `0` query-echo, `100%` quote nguyên văn.
- **REQ-B300V21-06**: Siết `_compute_ungrounded_sentence_rate` (kiểm tra số định lượng + `>= 2` content tokens) và thay ngưỡng `0.67` bằng `required_unit_hits(n_units, category)`; đồng bộ Excel (`Benchmark_300_v2_1`, `Spotcheck_45_v2_1`).

## 3. Yêu cầu Retriever, Synthesizer & Judge v5.4 (`REQ-RET54-01..03`)

- **REQ-RET54-01**: Giữ bất biến chống overfit từ chối (`REQ-BENCH-03`: không đọc benchmark để hardcode rule từ chối) và lọc bỏ 100% fact `source_quarantined == True` trong `WikiCropGraphRAG.retrieve()`.
- **REQ-RET54-02**: Phân rã truy vấn đa thực thể & phân bổ slot cân bằng, mở rộng bắc cầu 1–2 hop có kiểm soát; `OfflineEvidenceSynthesizer` cấp phát slot ngân sách công bằng theo thực thể/trang trong trần `1800` ký tự và chọn trọn câu.
- **REQ-RET54-03**: `eval_independent_judge_codex.py` thay `answer_truncated=False` bằng `judge_prompt_truncated` & `at_offline_char_cap`, xuất `human_judge_audit_50_v2_1.jsonl` (`25 hybrid + 25 vector_only`, mù), thêm sheet vào Excel và chạy `run_v54_eval_matrix.py` (`McNemar exact p`, `1,000-resample Paired Bootstrap 95% CI`).
- **REQ-RET54-04**: Bảo toàn đoạn Infobox danh pháp khoa học của trang `CayTrong` cha khi `ask_tax_or_sci` bật trên truy vấn 3-hop mở rộng trang hướng dẫn canh tác.

## 4. Yêu cầu KC-1 & Đồng bộ Bài báo (`REQ-KC1-03`, `REQ-PAPER-01`)

- **REQ-KC1-03**: `scripts/eval_extraction_kc1.py` bỏ `both_no = max(1, len(keys))` tùy tiện, dùng `positive_specific_agreement_f1` làm chỉ số chính cho trích xuất mở (chỉ tính $\kappa$ khi có pool ứng viên xác định), giữ nguyên `"official_kc1_verdict": "UNVERIFIED_DRAFT_ONLY"` khi `0/108` human-verified; xuất `document/Wikicrop_KC1_Gold_Human_Review.xlsx` gồm 2 sheet (`KC1_Gold_108_Blocks`, `KC1_IAA_43_Blocks`).
- **REQ-PAPER-01**: Sau khi toàn bộ số liệu KG v5.4 + Benchmark v2.1 hoàn tất, đồng bộ báo cáo tổng hợp v5.4 và `paper/` bằng số liệu thật (không dùng số liệu v1).

## 5. Phản biện giả thuyết & Hồi quy (`F-*`)

- `F-18`: `source_quarantined_count = 0` và rò rỉ alias/cạnh `:0000` trên `{245, 331, 382, 863, 864}` + waiver mù trong `audit_kg_index.py:436`.
- `F-19`: `taxon:plantae` nối tắt dư thừa (`79 + 122` cạnh) và `4` phân tông `-inae` + `ceratotropis` ở bậc `Chi`.
- `F-20`: `46` cặp gần-trùng cùng nhãn & `63` va chạm xuyên nhãn + `:CayTrong` trùng/chưa Việt hóa.
- `F-21`: Đảo cực `THICH_HOP_VOI -> DieuKienMoiTruong` cho điều kiện bất lợi (`biến đổi khí hậu`, `xâm nhập mặn`...).
- `F-22`: Backfill `*_first_pid` (`page_structure`) gán đại `unit_id` đầu tiên dù 2 đầu mút không đồng xuất hiện.
- `F-23`: `communities.jsonl` thiếu định lượng theo giống + `manifest.json` lệch `v5.2` + LCC phẳng JSONL `< 100%`.
- `F-24`: `trait_family="khac"` còn `4.35%` (`214/4,916`) ở các họ phổ biến (`Phản ứng`, `Độ trở hồ`, `Diện tích`, `Giá bán`, `Số nải/gióng`).
- `F-25`: `eval_extraction_kc1.py` dùng `both_no = max(1, len(keys))` sai thống kê trên trích xuất mở.
- `F-26`: Lỗi Benchmark v2 (`1-hop_xuat_xu_chon_tao`, `'Chưa xác định'`, `3b_t1`/`t3a_t2`, `Super 300EC`, `3-hop` thiếu hidden-bridge, `global`/`adversarial` nhỏ) & `OfflineEvidenceSynthesizer` / `answer_truncated=False` & `paper/` lệch số liệu.

## 6. Cổng đánh giá (`EVAL-*`)

- `EVAL-KG54-01`: `audit_kg_v54.json` đạt `0` `taxon_rank_violations`, `0` `taxa_with_multiple_parents`, `0` `schema_violations`, `0` `same_label_near_duplicates`, `0` `redundant_plantae_links`, `0` `subtribe_rank_errors`, `0` `adverse_thich_hop_voi_inversions`, `0` `unverified_page_structure_edges`, `trait_family_coverage >= 0.98`, `flat_lcc_ratio == 1.0`, `source_quarantined_count > 0` (đủ `111/111` fact của `{382, 863, 864}` + 0 alias nhiễm chéo trên `{245, 331, 382}`), `unwaived_tier3_blocking == 0`.
- `EVAL-KC1-01`: `kc1_extraction_eval_status_v54.json` giữ `official_kc1_verdict == "UNVERIFIED_DRAFT_ONLY"`, dùng `positive_specific_agreement_f1` làm chỉ số chính, xuất `Wikicrop_KC1_Gold_Human_Review.xlsx` đủ `108` + `43` dòng.
- `EVAL-BENCH-01`: Bộ test `test_kg_v53_remediation.py`, `test_kg_v54_remediation.py`, `test_kc1_gold_tooling.py`, `test_benchmark_300_v2_1_integrity.py`, `test_graphrag_index_and_query.py` pass 100%; ma trận `v5.4` trên `v2.1` cho kết quả trung thực với `McNemar exact p` và `Paired Bootstrap 95% CI`.
