# Kế hoạch Triển khai WikiCrop-KG v5.4 (SDD Plan)

## 1. Kiến trúc & Nguyên tắc phân vùng sở hữu

Pipeline v5.4 chạy hoàn toàn tất định hậu trích xuất trên `data/stage1/` + `data/checkpoints.sqlite` (`0` lời gọi LLM extract lại), xuất index mới vào `data/graphrag_index_v54/` (tái sử dụng cache vector `text_units` từ `data/graphrag_index_v53/`), giữ nguyên `data/graphrag_index/` và `data/graphrag_index_v53/`.

| Thành phần | Agent phụ trách | Tệp đích chính |
| --- | --- | --- |
| KG v5.4 Remediation, Curation, Audit & KC-1 Excel | `kg-fixer` | `src/wikicrop_kg/canonicalize/*`, `src/wikicrop_kg/graph/{neo4j_loader,v53_remediation,graphrag_index,quality_gates}.py`, `src/wikicrop_kg/cli.py`, `scripts/{audit_kg_index,eval_extraction_kc1}.py`, `data/curation/*_v54.json`, `data/graphrag_index_v54/*`, `document/Wikicrop_KC1_Gold_Human_Review.xlsx` |
| Benchmark-300 v2.1 & Spotcheck Excel | `b300-fixer` | `scripts/{build_benchmark_300_v2_1,eval_benchmark_300}.py`, `data/benchmark/wikicrop_benchmark_300_v2_1.jsonl`, `document/Wikicrop_Benchmark_300_QA_MultiAgent_Verified.xlsx`, `document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx` |
| GraphRAG Retrieval, Synthesizer, Codex Judge & Eval Matrix | `retriever-fixer` | `src/wikicrop_kg/graph/graphrag_query.py`, `scripts/{eval_thesis_benchmark,eval_independent_judge_codex,run_v54_eval_matrix}.py`, `data/runs/eval_v54_*` |
| Báo cáo tổng hợp & Paper Sync | `paper-sync` | `data/runs/remediation_v54_comparison_report.md`, `paper/*` |

## 2. Thiết kế kỹ thuật KG v5.4 (`kg-fixer`)

1. **Cách ly nguồn lỗi `REQ-KG54-01`**:
   - `taxonomy_guard.py`: Nhận biết trang thuộc `quarantined_infobox_pages` (`{245, 331, 382, 863, 864}`) qua tham số hoặc cấu hình curation để không nạp `TenCayTrong`/`TenGiong` sai từ infobox vào `variety_cach_goi`/`cach_goi`.
   - `neo4j_loader.py`: Gắn `source_quarantined = True` cho mọi `QuanSatTinhTrang`, `HuongDanDacTri`, `BuocCanhTac` có `pid in quarantined_pages` (không lọc `.endswith(":0000")`); bỏ qua/dọn sạch `cach_goi` và cạnh sinh ra từ unit `:0000` của `quarantined_pages` (trừ nhánh taxonomy hợp lệ không bị mismatch).
   - `scripts/audit_kg_index.py`: Siết cổng waiver `tier3_quarantined_waived` kiểm chứng trực tiếp trên `facts.jsonl` (`source_quarantined=True` toàn bộ fact của `page_id` hoặc `ocr_temp_suspect=True` cho `fact_id`) và `entities.jsonl` (`0` alias nhiễm chéo). Bổ sung kiểm tra tổng quát cho near-dup, cross-label collision, `taxon:plantae` dư thừa, `-inae`/`ceratotropis`, đảo cực `THICH_HOP_VOI`, `page_structure` không đồng xuất hiện, và LCC file phẳng JSONL.

2. **Hợp nhất gần-trùng, Va chạm xuyên nhãn & Curation v5.4 (`REQ-KG54-02`)**:
   - Tạo `data/curation/kg_curation_v54.json` & `data/curation/triage_waivers_v54.json` (kế thừa v5.3; chỉ nạp v5.4 khi cấu hình/phiên bản v5.4 được bật hoặc đảm bảo test v5.3 giữ xanh 100%).
   - `edc_canonicalizer.py`: Mở rộng `normalize_concept_surface` và `_concept_lookup_key` khử dấu chấm/phẩy/khoảng trắng/gạch nối (giữ phân biệt khoảng số `1-2` vs `12` ở `GiaiDoanSinhTruong`), chuẩn hóa mã thuốc (`2.5EC`/`2,5EC`/`25EC`), dấu phụ tiếng Việt (`Hoá`/`Hóa`, `Chilê`/`Chile`, `Boocđô`/`Boocdo`, `Prôtein`/`Protein`, `Axít`/`Axit`) để khử 46 cặp gần-trùng và giữ biến thể trong `cach_goi`.
   - `v53_remediation.py` (kèm hàm v5.4 tương thích ngược): Gộp `Đậu Bambara` + `Đậu phộng Bambara`, `Cải Mù tạt` + `Cải bẹ xanh`, hợp nhất/phân định `Đậu tương`/`Đậu nành rau`; Việt hóa `Echinochloa colona`, `Teosinte`, `Tripsacum`, `Volkameriana`...; giải quyết va chạm xuyên nhãn (`crop:bac_ha_au:extracted`, `crop:chuoi_hot:extracted`, `crop:hung_lui:extracted`, `crop:coix:extracted`, `crop:co_long_vuc:extracted`, các khái niệm `SauBenh` lọt vào `DieuKienMoiTruong`...).

3. **Taxonomy sạch, Polarity `THICH_HOP_VOI`, Backfill `page_structure` & `trait_family` (`REQ-KG54-03..06`)**:
   - `taxonomy_guard.py` & `v53_remediation.py`: Chặn hậu tố `-inae` (`cajaninae`, `phaseolinae`, `ricininae`, `calycinae`) và phân chi `ceratotropis` khỏi bậc `Chi`; tự động nối `taxon:loai:<chi>_<sp>` vào `taxon:chi:<chi>` nếu đã có; nối chi/họ mồ côi theo bảng ánh xạ chi->họ->bộ chuẩn và tách taxon nấm/vi khuẩn khỏi `taxon:plantae`; xóa 100% `THUOC_PHAN_LOAI -> taxon:plantae` khi thực thể có taxon cụ thể hơn.
   - `v53_remediation.py` / `neo4j_loader.py`: Kiểm tra `quote` trên `THICH_HOP_VOI -> DieuKienMoiTruong` có từ khóa bất lợi; nếu câu mang nghĩa thách thức/bị hại mà không có cụm khẳng định chịu/thích hợp (`chịu`, `thích hợp`, `thích nghi`, `kháng`, `chống chịu`, `phù hợp`) thì chuyển sang `NHAY_CAM_VOI` hoặc loại bỏ cạnh mâu thuẫn.
   - `v53_remediation.py`: Thay logic backfill `*_first_pid` bằng tìm `text_unit` đồng xuất hiện cả 2 đầu mút để gắn `unit_id` + `quote` thật, chỉ giữ `page_structure` khi cùng trang nguồn (và cấu trúc hợp lệ), bỏ cạnh mồ côi thiếu đồng xuất hiện.
   - `trait_families.py`: Bổ sung regex cho `phản ứng với`, `độ trở hồ`/`nhiệt độ hóa hồ`, `diện tích`, `giá bán`/`doanh thu`, `số nải/gióng/chồi/dảnh`, `mức bội thể`/`nhiễm sắc thể`.

4. **Communities, Manifest, Flat LCC & KC-1 (`REQ-KG54-07`, `REQ-KC1-03`)**:
   - `neo4j_loader.py` & `graphrag_index.py`: Bổ sung tóm tắt định lượng theo giống (từ `QuanSatTinhTrang` hợp lệ không `source_quarantined`) vào `tom_tat` & `diem_noi_bat` của `communities`, giảm nhiễu nối chéo; xuất `"schema_version": "wikicrop-v5.4-graphrag"` trong `manifest.json`; xuất đủ liên kết từ fact (`LIEN_QUAN_DEN` / `DOI_CHUNG_VOI` hoặc mở rộng `concept_keys` + cạnh đồng liên kết) để LCC trên file phẳng đạt `100%`.
   - `scripts/eval_extraction_kc1.py`: Loại bỏ `both_no = max(1, len(keys))`, đặt `positive_specific_agreement_f1` làm chỉ số chính cho mở-trích-xuất, hỗ trợ xuất `document/Wikicrop_KC1_Gold_Human_Review.xlsx` 2 sheet (`KC1_Gold_108_Blocks`, `KC1_IAA_43_Blocks`).

5. **Tinh chỉnh sâu đợt 2 (`REQ-KG54-08..10`, `REQ-RET54-04`)**:
   - `data/curation/kg_curation_v54.json` + `curation_rules.py` + `v53_remediation.py`: dọn 18 va chạm xuyên nhãn vùng biên + `'manga' -> 'Mangan'`.
   - `schema_contract.py` + `audit_kg_index.py` + `neo4j_loader.py` + `v53_remediation.py`: thêm `CO_GIAI_DOAN`, cụ thể hóa `LIEN_QUAN_DEN -> CO_GIAI_DOAN / CO_TRIEU_CHUNG`, và bắc cầu `HuongDanDacTri -> HoatChatDuongChat` qua `CHUA_HOAT_CHAT`.
   - `graphrag_query.py`: thêm `CO_GIAI_DOAN`, `CO_TRIEU_CHUNG` vào mở rộng cầu nối và giữ đoạn Infobox cây cha khi hỏi phân loại/danh pháp khoa học.
