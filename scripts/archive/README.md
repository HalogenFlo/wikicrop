# `scripts/archive/` — Lưu trữ các script cũ & mutator Neo4j nguy hiểm (`v7.15`)

Thư mục này giữ lại 23 script lịch sử đã **ngừng sử dụng cho vận hành hiện hành** để đảm bảo khả năng truy vết lịch sử và giữ tương thích cho một số tiện ích kiểm thử cũ (`scripts.archive.*`).

## 1. Nhóm Neo4j mutator nguy hiểm (6 file — đã khóa guard runtime)
- `fix_kg_v653_live.py`
- `fix_kg_v654_full_hygiene.py`
- `fix_kg_v656_delta_hygiene.py`
- `fix_kg_groups_and_hygiene_live.py`
- `fix_kg_v6511_p0_safety_and_identity.py`
- `fix_kg_v6511_p1_p2_full_normalization.py`

**Lý do cô lập:** các script này từng thực thi `DETACH DELETE` trực tiếp lên Neo4j AuraDB không có giao dịch/backup/dry-run mặc định hoặc khớp theo hậu tố `elementId` nội bộ dễ xóa/nối nhầm node. Hàm `main()` của cả 6 file đã được khóa bằng biến môi trường `WIKICROP_ALLOW_ARCHIVED_SCRIPT=1` (chỉ import helper thuần túy như `assert_not_blocked` cho unit test là không bị chặn).

## 2. Nhóm SFT / Train thế hệ cũ (7 file)
- `build_slm_sft_dataset.py`
- `build_slm_sft_v60.py`
- `build_slm_sft_v65.py`
- `build_slm_sft_v66.py`
- `polish_slm_v651.py`
- `run_train_all_4_slms.py`
- `run_m05_spike.py`

## 3. Nhóm Eval / Audit / Benchmark v1–v5.7 lỗi thời (10 file)
- `audit_all_nodes_and_relations_v57.py`
- `run_v53_eval_matrix.py`
- `run_v54_eval_matrix.py`
- `build_and_verify_benchmark_300.py`
- `build_benchmark_300_v2.py`
- `eval_benchmark_200.py`
- `eval_llm_judge_thesis.py`
- `eval_unseen_adversarial.py`
- `eval_thesis_benchmark.py`
- `export_kg_audit_dossier.py`

## Quy trình thay thế chuẩn (`v6.0` / `v7.15`)
- **Xây dựng chỉ mục KG:** `wikicrop-kg build-v60` (hoặc `wikicrop_kg.graph.build_v60.build_v60_index` + `export_embeddings_v60`).
- **Đồng bộ Neo4j an toàn (`reset=False` mặc định):** `scripts/sync_v60_pipeline.py`, `scripts/sync_v70_parity_neo4j.py`, `scripts/sync_bvtv_regulatory_neo4j.py`, `scripts/sync_ontology_scales_neo4j.py`.
- **Kiểm toán chỉ mục KG:** `scripts/audit_kg_index.py`, `scripts/audit_kg_v67_full.py`.
- **SFT / Huấn luyện / Xuất mô hình v7.11:** `scripts/build_slm_sft_v711.py`, `scripts/build_slm_sft_v711_stage2.py`, `scripts/audit_slm_sft_v711.py`, `scripts/train_slm_lora.py`, `scripts/export_slm_gguf.py`.
- **Đánh giá chỉ đọc trên bộ eval khóa:** `scripts/eval_v7_postpatch_readonly.py`.
