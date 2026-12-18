# Kế hoạch Kỹ thuật WikiCrop-KG v5.5 Remediation (SDD Plan)

## 1. Kiến trúc & Nguyên tắc Tương thích Ngược

1. **Zero LLM Re-extraction:** Toàn bộ pipeline `v5.5` chạy tất định 100% trên `data/stage1/` + `data/checkpoints.sqlite` (828 block OK), tái sử dụng cache vector 384-dim (`intfloat/multilingual-e5-small`) từ `data/graphrag_index_v54/` sang `data/graphrag_index_v55/`. Tuyệt đối KHÔNG chỉnh sửa `schemas.py`, `prompts.py`, `data/checkpoints.sqlite`, hay bất kỳ artifact nào thuộc `v5.2` / `v5.3` / `v5.4`.
2. **Rẽ nhánh `schema_version` bảo toàn 172 test gốc:**
   - Thêm thuộc tính `schema_version: str = "wikicrop-v5.4-graphrag"` vào `GraphBundle` và tham số tùy chọn `schema_version: str | None = None`, `curation_path: Path | None = None` vào `assemble_graph_bundle(...)`.
   - Khi gọi từ Python API với tham số mặc định (`schema_version=None` và `run_id` không mang `v5.5`/`v55`): mặc định `wikicrop-v5.4-graphrag`, nạp `load_curation_v54()`, giữ nguyên hành vi `THICH_HOP_VOI` cho các test `v5.4` (`test_stage5_graph_assembly.py:1958`, `test_kg_v54_remediation.py:314,398`).
   - Khi `schema_version="wikicrop-v5.5-graphrag"` hoặc `run_id` chứa `v5.5`/`v55` (mặc định của CLI `index` / `load-neo4j`): nạp `load_curation_v55()`, tách `CHIU_DUOC` cho stress phi sinh học, xuất `manifest["schema_version"] = "wikicrop-v5.5-graphrag"`.
   - Mọi bản sửa lỗi thực sự mang tính phổ quát (chặn cướp alias `SauBenh`, rào cản nguyên tố/oxide, giữ `mm` cho lượng mưa & `°Brix`, sửa scoping `ocr_temp_suspect`, lan truyền `source_quarantined`, sửa phủ định, tính `char_start`/`char_end` sinh học, sửa `cli.py:575`, xuất đầy đủ JSONL, cân bằng Louvain) chạy phổ quát mà vẫn giữ 100% 172 test hiện có xanh.

## 2. Bản đồ Sửa đổi theo Tầng

| Tầng | Tệp đích | Thay đổi chính |
|---|---|---|
| Curation v5.5 | `data/curation/kg_curation_v55.json`, `data/curation/triage_waivers_v55.json`, `src/wikicrop_kg/canonicalize/curation_rules.py` | Tách *Đậu đen* vs *Black gram*, override *Mận Tam Hoa* (*Prunus salicina*), sanitize infobox `pid={323,324,374,391}`, tách *Brassica juncea*, mở rộng `taxon_backbone_chains` + `non_plant_taxon_keys`, `concept_reclassifications` Tầng 2, `load_curation_v55()`, waivers sạch cho v5.5. |
| Canonicalize & Verify | `src/wikicrop_kg/canonicalize/edc_canonicalizer.py`, `src/wikicrop_kg/verify/physics_unit_gate.py`, `src/wikicrop_kg/verify/pesticide_safety_gate.py` | Giữ nguyên `"giai đoạn ba"` (không cắt thành `"ba"`); giữ `mm` cho lượng mưa & `°Brix` cho độ ngọt; bổ sung đơn vị `dm`, `ký`, `tấn/hecta`, `tấn hạt/ha`, `inch`, `vạn cây/ha`, `Kcal/100g`, `phút`; mở rộng `_RELATIVE_DELTA_RE`; thu hẹp `has_ocr_degree_artifact` đúng ngữ cảnh nhiệt/Brix & bắt `400 C` / `180-240 Brix` / `100 m` / `6100 cm`; mở rộng `_GENERIC_PESTS` & `is_non_material_phrase`. |
| Remediation & Semantic Repair | `src/wikicrop_kg/graph/v53_remediation.py` | Thay `SAUBENH_ALIAS_MERGED` bằng rào cản chi/bộ & làm sạch alias đa tác nhân; rào cản `HoatChatDuongChat` (nguyên tố/oxit) vs `SanPhamVatTu` (phân bón) + chuyển *Metarhizium* sang `SanPhamVatTu`; giải nhập nhằng `R1`/`R6`, `BoPhanCay`, `Vinaseed`; làm sạch Tầng 2 rác & đổi tên `TinhTrang` khử `cross_label_collisions`; tách `CHIU_DUOC` (`promote_chiu_duoc`), sửa 3 đảo cực, tách cặp 2×2 `u:796:0002`, `Benomyl`, `Main Page`, `Khoai tây KT1 -> Bí đỏ`, `AP_DUNG_TAI -> TacGiaDonVi`; tính `char_start`/`char_end` cho `CHUNG_MINH_BOI` sinh học. |
| Assembly, Communities, Export & CLI | `src/wikicrop_kg/graph/neo4j_loader.py`, `src/wikicrop_kg/graph/quality_gates.py`, `src/wikicrop_kg/graph/community_builder.py`, `src/wikicrop_kg/graph/graphrag_index.py`, `src/wikicrop_kg/cli.py`, `scripts/audit_kg_index.py` | Hỗ trợ `schema_version` v5.5; mở rộng phủ `NhomCay` + `taxon_backbone_chains`; dọn `pid=382` prose & *Brassica* / footnote / công thức lai; sửa `_deduplicate_edges` + lan truyền `source_quarantined` cho mọi cạnh; lọc cách ly + `"0oC"` và giảm trọng số siêu hub trong Louvain; kiểm tra offset `CHUNG_MINH_BOI` trong `quality_gates.py`; xuất `parent_community_key` & `THAY_THE_CHO` / `DOI_CHUNG_VOI` / `TRANH_VAT_TU` trong `graphrag_index.py`; sửa `cli.py:575` & mặc định `v5.5`; đồng bộ `audit_kg_index.py`. |

## 3. Kế hoạch Kiểm chứng 3 Tầng

1. **Unit & Regression TDD:** `pytest tests/test_kg_v55_remediation.py -q` (Red trước -> Green sau) + toàn bộ `pytest -q` (172 test cũ + test mới) + `ruff check src tests scripts`.
2. **Offline Index & Deep Audit:** `wikicrop-kg index --index-dir data/graphrag_index_v55 --run-id wikicrop-run-v5.5` -> `scripts/audit_kg_index.py` (`audit_kg_v55.json`) -> kiểm chứng lại các chỉ số P0–P3 trên `data/graphrag_index_v55/`.
3. **Live Neo4j AuraDB & Web App:** `wikicrop-kg load-neo4j --reset --index-dir data/graphrag_index_v55 --run-id wikicrop-run-v5.5` -> truy vấn read-only đối chiếu 1-1 node/edge/offset/quarantine/ocr_temp_suspect -> `pytest tests/test_web_app.py -q` + smoke test `create_app()`.
