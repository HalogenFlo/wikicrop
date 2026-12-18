# Danh sách Tác vụ & Ma trận Hội tụ WikiCrop-KG v5.5 (SDD Tasks)

## 1. Tác vụ triển khai (`T-*`)

- [x] `T-01` (**SDD Pha 1–3**): Hoàn tất `specs/v5_5_remediation/{spec.md, plan.md, tasks.md}` bao phủ đầy đủ `REQ-KG55-01..10`, `F-27..F-35`, `EVAL-KG55-01..02`.
- [x] `T-02` (**TDD Red**): Viết `tests/test_kg_v55_remediation.py` tái hiện toàn bộ `REQ-KG55-01..09` và chạy `pytest` xác nhận Red (9 failed).
- [x] `T-03` (**Curation & Waivers v5.5**): Xây dựng `data/curation/kg_curation_v55.json`, `data/curation/triage_waivers_v55.json` và `load_curation_v55()` trong `curation_rules.py` (giữ nguyên `*_v54.json`).
- [x] `T-04` (**Canonicalizer & Gates `REQ-KG55-02,07`**): Sửa `edc_canonicalizer.py`, `physics_unit_gate.py`, `pesticide_safety_gate.py` (`giai đoạn ba`, lượng mưa `mm`, `°Brix`, scoped `ocr_temp_suspect`, đơn vị mới, `generic_untargeted`, `is_non_material_phrase`).
- [x] `T-05` (**Remediation `REQ-KG55-01,02,05,06,08`**): Sửa `v53_remediation.py` (chặn cướp alias `SauBenh`, rào cản nguyên tố/oxit/phân bón + *Metarhizium*, giải nhập nhằng `R1`/`R6`/`BoPhanCay`/`Vinaseed`, dọn Tầng 2 + 0 `cross_label_collisions`, tách `CHIU_DUOC` cho `v5.5` & sửa đảo cực/2×2/`Benomyl`/`Main Page`/`KT1`/`AP_DUNG_TAI`, tính `char_start`/`char_end` sinh học).
- [x] `T-06` (**Graph Assembly, Quarantine & Taxonomy `REQ-KG55-03,04`**): Sửa `neo4j_loader.py` & `quality_gates.py` (`schema_version` v5.5, tách *Đậu đen*/*Black gram*, *Mận Tam Hoa*/*Mận An Phước*, sanitize infobox `{323,324,351,374,391}`, `pid=382` prose, *Brassica*, phủ `NhomCay` + `taxon_backbone_chains`, sửa `_deduplicate_edges` + lan truyền `source_quarantined`, kiểm tra offset `CHUNG_MINH_BOI`).
- [x] `T-07` (**Communities, JSONL Export, CLI & Audit `REQ-KG55-08,09`**): Sửa `community_builder.py`, `graphrag_index.py`, `cli.py`, `scripts/audit_kg_index.py`, `schema_contract.py`.
- [x] `T-08` (**TDD Green + Build `v5.5` + Offline Deep Audit**): Chạy `pytest -q` (`181 passed`), dựng `data/graphrag_index_v55/`, chạy `audit_kg_index.py` xuất `data/runs/audit_kg_v55.json` với `0` lỗi cấu trúc/schema/taxonomy/orphan/duplicate/unit/quarantine và `quality_gates.all_passed = true`.
- [x] `T-09` (**Live Neo4j AuraDB Reload & Parity + Web App Smoke `REQ-KG55-10`**): Chạy `wikicrop-kg load-neo4j --reset` nạp `v5.5` (`422` trang, `4,932` đoạn, `14,144` sự kiện, `40` cộng đồng, `85,090` cạnh) lên Live Neo4j AuraDB (`db: 99ccf254`), đối chiếu parity 1-1 read-only (`rel_type_diffs = {}`, `cmb_missing_offsets = 0`, `ocr = 31 == 31`) và smoke test Web App FastAPI (`/api/health` 200 OK, `pytest tests/test_web_app.py` 26/26).
- [x] `T-10` (**Convergence Sync**): Cập nhật kết quả thực tế đã xác minh vào Ma trận Hội tụ bên dưới và xác nhận `git diff` bảo toàn 100% `schemas.py`, `prompts.py`, `checkpoints.sqlite` và `data/graphrag_index_v54/`.

## 2. Ma trận Hội tụ (`REQ -> AC -> F -> Test / Artifact`)

| REQ | AC | Phản biện (`F-*`) | Kiểm chứng (`tests/` / Artifact) | Trạng thái |
|---|---|---|---|---|
| `REQ-KG55-01` | `AC-KG55-01a..b` | `F-27` (`SauBenh` cross-pathogen alias hijacking) | `tests/test_kg_v55_remediation.py`, `audit_kg_v55.json` (`saubenh_cross_pathogen_aliases=0`) | Đạt (`0` lỗi) |
| `REQ-KG55-02` | `AC-KG55-02a..c` | `F-28` (nguyên tố/oxit/phân bón, R1/R6, Vinaseed) | `tests/test_kg_v55_remediation.py`, `audit_kg_v55.json` (`element_oxide_cross_aliases=0`) | Đạt (`0` lỗi) |
| `REQ-KG55-03` | `AC-KG55-03a..d` | `F-29` (Đậu đen vs Đậu đen Ấn Độ, Mận Tam Hoa, infobox, Brassica, backbone) | `tests/test_kg_v55_remediation.py`, `audit_kg_v55.json` (`crops_missing_nhom_cay=0`, `crops_only_plantae=0`, `orphan_taxa_count=0`, `same_label_duplicate_names=0`) | Đạt (`0` lỗi) |
| `REQ-KG55-04` | `AC-KG55-04a..c` | `F-30` (quarantine `BAO_GOM`, `Camelina` khỏi cộng đồng, `u:864`) | `tests/test_kg_v55_remediation.py`, `relationships.jsonl`, Live Neo4j (`camelina_in_comms=0`, `576` cạnh quarantined) | Đạt (`0` lọt cộng đồng) |
| `REQ-KG55-05` | `AC-KG55-05a..b` | `F-31` (`CHIU_DUOC`, đảo cực, `u:796:0002`, `Benomyl`, `AP_DUNG_TAI`) | `tests/test_kg_v55_remediation.py`, `relationships.jsonl` (`chiu_duoc_edges=167`, `chua_hoat_chat_self=0`, `schema_violations=0`) | Đạt (`0` vi phạm) |
| `REQ-KG55-06` | `AC-KG55-06a..b` | `F-32` (Tầng 2 rác, `cross_label_collisions`) | `tests/test_kg_v55_remediation.py`, `audit_kg_v55.json` (`cross_label_collisions=0`) | Đạt (`0` va chạm) |
| `REQ-KG55-07` | `AC-KG55-07a..c` | `F-33` (mm->cm, Brix->%, 400C, 180-240 Brix, tuần/%) | `tests/test_canonicalize_and_verify.py` (`23/23`), `tests/test_kg_v55_remediation.py`, `audit_kg_v55.json` (`rainfall_cm_errors=0`, `brix_percent_errors=0`) | Đạt (`0` lỗi) |
| `REQ-KG55-08` | `AC-KG55-08a..c` | `F-34` (biocontrol offsets, `cli.py:575`, JSONL fields) | `tests/test_kg_v55_remediation.py`, `wikicrop-run-v5.5_metrics.json` (`ocr=31 == 31`, `missing_evidence_offsets=0`, `facts_with_replaces=2`, `comms_with_parent=26`) | Đạt (parity 1-1) |
| `REQ-KG55-09` | `AC-KG55-09a` | `F-35` (Louvain hub noise & `0oC`) | `tests/test_kg_v55_remediation.py`, `communities.jsonl` (`40` cụm, `max_l0=1024`, `community_0oc_leaks=0`) | Đạt (`0` rò rỉ) |
| `REQ-KG55-10` | `AC-KG55-10a` | `EVAL-KG55-02` | Live Neo4j AuraDB `--reset` parity (`85,090 == 85,090`) + `tests/test_web_app.py` (`26/26`) + `/api/health` (`200 OK`) | Đạt (parity 1-1) |
