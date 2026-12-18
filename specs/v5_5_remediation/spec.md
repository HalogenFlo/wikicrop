# WikiCrop-KG v5.5 Remediation Specification (SDD)

Tài liệu đặc tả hệ thống cho bản sửa lỗi toàn diện **WikiCrop-KG v5.5** (`P0 + P1 + P2 + P3`) được suy dẫn từ báo cáo kiểm toán sâu 100% dữ liệu (`deep_kg_audit_report.md`). Bản `v5.5` bảo toàn nguyên vẹn `src/wikicrop_kg/extract/schemas.py`, `src/wikicrop_kg/extract/prompts.py`, `data/checkpoints.sqlite` (`0` LLM re-extraction) và giữ đóng băng 100% các artifact `v5.2` / `v5.3` / `v5.4` (`data/graphrag_index/`, `data/graphrag_index_v53/`, `data/graphrag_index_v54/`, `data/curation/*_v54.json`, `data/runs/audit_kg_v54.json`, `data/runs/wikicrop-run-v5.4_metrics.json`).

## 1. Yêu cầu Knowledge Graph v5.5 (`REQ-KG55-01..10`)

- **REQ-KG55-01 (`P0` — Chống cướp alias đa tác nhân trên `SauBenh`, `C1`)**:
  - `AC-KG55-01a`: Khi chạy hợp nhất khái niệm, `consolidate_domain_concepts_v54` MUST áp dụng rào cản tương thích tác nhân sinh học và loại bỏ alias đa nghĩa/khác chi-bộ trước khi thực hiện hợp nhất theo alias (`SAUBENH_ALIAS_MERGED`).
  - `AC-KG55-01b`: Các nút `saubenh:benh_than_thu`, `saubenh:benh_suong_mai`, `saubenh:sau_duc_qua_va_hat`, `saubenh:benh_chet_eo`, `saubenh:benh_vang_la`, `saubenh:sau_duc_than`, `saubenh:ray_mem`, `saubenh:rep_sap_phan`, `saubenh:benh_soc_trang_la`, `saubenh:sau_ve_bua`, `saubenh:bo_tri` MUST NOT chứa hoặc sáp nhập các alias thuộc bệnh/sâu khác loài/chi/bộ (`bệnh đốm lá` / `Cercospora` / `Phaeoisariopsis personata`, `Bệnh đốm nâu` / `Bipolaris oryzae`, `Sâu xám` / `Agrotis ypsilon`, `héo xanh vi khuẩn`, `Bệnh khảm vàng` / `MYMV`, `ruồi đục lá`, `sương mai`, `rệp`, `rệp sáp`, `rầy lửa`), trừ khi thuộc đúng một bệnh đồng nghĩa sinh học cùng chi/loài.

- **REQ-KG55-02 (`P0` — Rào cản Nguyên tố ↔ Oxide ↔ Phân bón & Sáp nhập nội nhãn `C2 + C3`)**:
  - `AC-KG55-02a`: Trong `HoatChatDuongChat` và `SanPhamVatTu`, loại bỏ alias chéo giữa nguyên tố và oxide (`K2O`/`K2 O` khỏi `kali`, `kali` khỏi `k2o`, `P2O5`/`P2 O5` khỏi `lan`, `lân` khỏi `p2o5`, `canxi` khỏi `cao`) và loại tên nguyên tố/oxide trần (`đạm`, `phân đạm`, `lân`, `kali`, `CaO`) khỏi `aliases` của phân bón thương phẩm (`dam_ure`, `phan_lan`, `phan_kali`, `voi_bot`, ...).
  - `AC-KG55-02b`: Chuyển `hoatchatduongchat:nam_xanh`, `hoatchatduongchat:metarhirium_anisopliae` (sửa tên chuẩn thành *Metarhizium anisopliae*), và `hoatchatduongchat:phan_dam` sang `SanPhamVatTu` (tái viết lại toàn bộ cạnh/fact tham chiếu hợp lệ).
  - `AC-KG55-02c`: Khử nhập nhằng mã `R1` (trên 3 nút `GiaiDoanSinhTruong`) và `R6` (trên 4 nút `GiaiDoanSinhTruong` gồm gán nhầm `ra_hoa`), sửa `_concept_lookup_key("GiaiDoanSinhTruong", "giai đoạn ba")` để không rút gọn thành `"ba"`, chuẩn hóa `BoPhanCay` (`re_phu` không cướp `rễ đực`, gộp `noi_nhu_ran`/`cui_dua` và `vo_qua_giua`/`xo_dua`), và gộp `Vinaseed` (`Công ty cổ phần Tập đoàn Giống cây trồng Việt Nam`) về một nút `TacGiaDonVi`.

- **REQ-KG55-03 (`P0 + P1` — Phân loại & Định danh Tầng 1 `C4 + H2`)**:
  - `AC-KG55-03a`: Trong `kg_curation_v55.json` (`v5.5`), tách `Black gram` (*Đậu đen Ấn Độ*, `Vigna mungo`) khỏi `Đậu đen` (`crop:dau_den:vigna_unguiculata`, thuộc `group:cay_ho_dau`); loại bỏ 5 loại đậu khác trên `u:326:0002` (`Đậu đỏ`, `Đậu trắng`, `Đậu trắng Lạng Sơn`, `Đậu mắt cua`, `Đậu cật lợn`) khỏi `variety:dau_den:*`.
  - `AC-KG55-03b`: Đặt lại `Mận Tam Hoa` (`pid=351`) dưới *Mận Bắc* (*Prunus salicina*, họ `Rosaceae`, bộ `Rosales`) thay vì *Syzygium samarangense* (`Myrtaceae`).
  - `AC-KG55-03c`: Làm sạch infobox `:0000` sai `TenLoai` / alias trên `pid={323, 324, 374, 391}` (*Bạc hà Âu*, *Húng lũi*, *Mít Tố Nữ*, *Đậu đen xanh lòng*) để không tạo cạnh phân loại/alias sai từ `:0000` trong khi vẫn giữ các fact văn bản hợp lệ; dọn 7 cạnh prose bị nhiễm trên `pid=382` (`variety:oi:oi_ruot_do`, `source_quarantined=True`).
  - `AC-KG55-03d`: Tách sạch các phân nhóm/giống *Brassica juncea* (`14` `subgroup:cai_dau:*` + `variety:cai_dau:mu_tat_nau` + `crop:mu_tat_lay_hat_dau:extracted`) khỏi `crop:cai_dau:brassica_napus` về `Cải bẹ xanh` (`Brassica juncea`); đổi `subgroup:dau_tuong:lua_nuong -> subgroup:lua:lua_nuong`; làm sạch giống lúa dính footnote (`OM42186 -> OM4218`, `OM49006 -> OM4900`), loại cụm mô tả/công thức lai giả giống, sửa alias `cach_goi` nhiễm (`Kê ngón`, `Cam`, `Đay quả dài`), sửa `taxon:loai:sphaerotheca_fuligena -> Sphaerotheca fuliginea`, tách taxon phi thực vật khỏi `taxon:plantae`, và mở rộng phủ `NhomCay` + `taxon_backbone_chains` cho toàn bộ cây trồng (`crops_only_plantae_count` và `crops_missing_nhom_cay_count` giảm về 0 hoặc sát 0 có lý giải rõ ràng).

- **REQ-KG55-04 (`P0` — Lan truyền `source_quarantined` trên Cạnh & Cộng đồng `C5`)**:
  - `AC-KG55-04a`: Mọi cạnh mà toàn bộ bằng chứng (`unit_id` / `source_page_id`) hoặc thực thể đặc thù thuộc trang cách ly MUST có `source_quarantined = True` (khắc phục 5 cạnh `BAO_GOM` bị lọt trên `pid={245, 331, 863}`, `idx=171, 254, 10490, 10491, 10910`).
  - `AC-KG55-04b`: Khi `_deduplicate_edges` gộp một cạnh xuất hiện ở cả trang sạch lẫn trang cách ly (ví dụ `u:720:0001` và `u:864:0000`), hệ thống MUST loại bỏ `unit_id` cách ly khỏi danh sách bằng chứng của cạnh đó và giữ `source_quarantined = False`.
  - `AC-KG55-04c`: `communities.jsonl` và đồ thị Louvain MUST chứa `0` thực thể cách ly thuần (như `crop:cai_camelina:camelina`) và `0` chuỗi lỗi OCR như `"0oC"`.

- **REQ-KG55-05 (`P1` — Độ chính xác Quan hệ Nhị nguyên `H1 + M6`)**:
  - `AC-KG55-05a`: Khi chạy ở chế độ `schema_version="wikicrop-v5.5-graphrag"` (giữ tương thích ngược cho API `v5.4` mặc định), các cạnh `THICH_HOP_VOI -> DieuKienMoiTruong` mang điều kiện stress bất lợi (`hạn`, `mặn`, `phèn`, `ngập`, `úng`, `rét`, `lạnh`, `nóng`, `bóng`, ...) có trích dẫn thể hiện năng lực chịu (`chịu`, `chống chịu`) và không phải điều kiện tối ưu (`thích hợp/phù hợp/ưa`) MUST được tách thành `CHIU_DUOC`.
  - `AC-KG55-05b`: Xóa/đảo cực cạnh phủ định sai: `"không lo sâu xám"` (xóa `BI_HAI_BOI`), `"việc trồng không thành công"` (`idx=1358`, xóa `THICH_NGHI_TAI`), `"không kết trái đúng cách... Bermuda"` (`idx=1732`, xóa `THICH_NGHI_TAI`); sửa ghép chéo 2×2 tại `u:796:0002` (`NM94 -> AVRDC`, `KPS-2 -> Thái Lan`); hạ `CHUA_HOAT_CHAT(Benomyl -> Carbendazym)` về `LIEN_QUAN_DEN`; loại `cooccurrence_verified` nhiễu từ `Main Page` (`pid=1`, `idx=10921`); chặn `page_context_bridge` trái nghĩa (`Khoai tây KT1 -> Bí đỏ`, `idx=10941`); chuyển `AP_DUNG_TAI(Fact -> TacGiaDonVi)` sang `LIEN_QUAN_DEN`.

- **REQ-KG55-06 (`P2` — Làm sạch Bản thể Tầng 2 & `0` `cross_label_collisions` mở `H3 + M7`)**:
  - `AC-KG55-06a`: Loại/tái phân loại các nút sai bản thể trong `DieuKienMoiTruong` (rác định lượng `100g...`, liều/nồng độ `mức đạm 20 kg`, thao tác canh tác, năm, giống), `GiaiDoanSinhTruong` (`hạt giống`/`củ giống` -> `SanPhamVatTu`, `"ba"`, thao tác canh tác/vụ), `DiaDanh` (6 vùng khí hậu/địa hình chung về `DieuKienMoiTruong` hoặc loại bỏ), `TaiNguyenGen` (16 CSDL/accession `NCBI`, `UniProt`, `KEGG`, `Ensembl`, `GenBank`, ISO), `SauBenh` (rối loạn sinh lý `Hiện tượng đen xơ`, `Lem lép`, `địa y`), và sửa lỗi chính tả (`Lignans`, `Metarhizium anisopliae`, `Beta Cyfluthrin`, `Kali clorua`, ...).
  - `AC-KG55-06b`: Chuẩn hóa tên `TinhTrang` trùng bộ phận cây trần (`cánh mầm -> Đặc điểm cánh mầm`, `phiến lá -> Đặc điểm phiến lá`, `rãnh mầm -> Đặc điểm rãnh mầm`, `rễ phụ -> Đặc điểm rễ phụ`, `đai sinh trưởng -> Đặc điểm đai sinh trưởng`), giai đoạn trần (`lá già -> Đặc điểm lá già`, `sinh trưởng -> Sức sinh trưởng`, `sinh trưởng và phát triển -> Khả năng sinh trưởng và phát triển`), và tham số môi trường (`Độ pH đất -> Độ pH đất thích hợp`, `Độ ẩm -> Độ ẩm thích hợp`, `Độ ẩm đất -> Độ ẩm đất thích hợp`, `Nhiệt độ -> Nhiệt độ thích hợp`), đưa `cross_label_collisions` chưa waiver về `0`.

- **REQ-KG55-07 (`P2` — Vật lý, Đơn vị & Bộ lọc BVTV `H4 + M2 + M4 + M5`)**:
  - `AC-KG55-07a`: `Lượng mưa` dùng `mm` hoặc `mm/năm` MUST giữ nguyên đơn vị khí tượng `mm` / `mm/năm` (tuyệt đối không quy đổi sang `cm`). `Độ Brix` / `°Brix` MUST giữ `canonical_unit = "°Brix"` (tuyệt đối không quy đổi sang `%`).
  - `AC-KG55-07b`: `has_ocr_degree_artifact` MUST NOT gắn `ocr_temp_suspect = True` cho fact thời gian (`tuần`, `tháng`, `ngày`) hoặc độ ẩm (`%`), đồng thời MUST bắt đúng `"trên 400 C"` (`obs:blk:16:003:obs_nhiet_do_rung_hoa_qua`), `"180 đến 240 độ Brix"` (`obs:blk:87:000:obs_do_ngot_brix`), và cô lập placeholder `"một trăm mét"` (`obs:blk:96:000:obs_chieucaocay`); `Diện tích lá` dùng đơn vị dài `cm` (`obs:blk:90:008:obs_dien_tich_la_1_cay`) chuyển sang `raw_only`.
  - `AC-KG55-07c`: Mở rộng quy đổi đơn vị (`dm -> cm`, `ký -> kg`, `tấn/hecta -> tấn/ha`, `tấn hạt/ha -> tấn/ha`, `inch -> cm`, `vạn cây/ha -> cây/ha`, `kcal/100g`, `phút`), mở rộng `_RELATIVE_DELTA_RE` (`mức tăng`, `giảm năng suất`), mở rộng `_GENERIC_PESTS` (`bệnh hại lá`, `cỏ dại` khi thiếu loài cụ thể) và `is_non_material_phrase` (`dây gốc`, `dây già`, `chồi ngọn`, `tầng sét`, `bao phân`).

- **REQ-KG55-08 (`P3` — Full LPG Parity, JSONL Export & Metrics Sync `M1 + M2 + M3 + L1`)**:
  - `AC-KG55-08a`: Mọi cạnh `CHUNG_MINH_BOI` sinh học tạo thêm trong `v53_remediation.py` MUST có `char_start >= 0` và `char_end > char_start` hợp lệ theo `DoanVanBan.clean_text` (`0` cạnh thiếu offset trên Neo4j & JSONL).
  - `AC-KG55-08b`: `cli.py` (`_compute_bundle_metrics`) MUST đếm `ocr_temp_suspect_count` trên cả `observations` và `cultivation_steps` để khớp 1-1 với `audit_kg_index.py` và Neo4j.
  - `AC-KG55-08c`: `graphrag_index.py` xuất `manifest["schema_version"] = "wikicrop-v5.5-graphrag"` (khi build `v5.5`), xuất `parent_community_key` trên `communities.jsonl`, và xuất `replaces_fact_id` (`THAY_THE_CHO`), `baseline_subject_name` (`DOI_CHUNG_VOI`), `avoid_materials` (`TRANH_VAT_TU`) đầy đủ trong `facts.jsonl`. Đồng bộ `_DEFAULT_ALLOWED_SIGNATURES` (`DUNG_DE` với `BoPhanCay`) và thêm kiểm tra sâu `v5.5` trong `scripts/audit_kg_index.py`.

- **REQ-KG55-09 (`P3` — Cân bằng Phân cụm Louvain `H4-F08`)**:
  - `AC-KG55-09a`: `community_builder.py` MUST giảm trọng số các nút siêu trung gian phi phân loại (địa danh/tính trạng/điều kiện bậc rất cao và cầu yếu `LIEN_QUAN_DEN`) trong phép chiếu Louvain, ưu tiên cạnh cấu trúc phân loại (`LA_GIONG_CUA`, `THUOC_NHOM`, `THUOC_PHAN_LOAI` cấp họ/chi trừ `Plantae`) để các nhóm/họ cây trồng phân tách sắc nét, không kéo `Sắn` vào `Lúa` hay `Ớt` vào `Mía`.

- **REQ-KG55-10 (Live Neo4j AuraDB Reload & 1-1 Parity)**:
  - `AC-KG55-10a`: Chạy `wikicrop-kg load-neo4j --reset --index-dir data/graphrag_index_v55 --run-id wikicrop-run-v5.5` đạt `all_passed == True` trên toàn bộ 5 Cypher Quality Gates, `0` lỗi multi-label, `0` `CHUNG_MINH_BOI` thiếu `char_start`/`char_end`, khớp 1-1 số lượng node/edge/flag giữa `wikicrop-run-v5.5_metrics.json` ↔ `graphrag_index_v55` ↔ Live Neo4j AuraDB, và Web App FastAPI smoke check pass.

## 2. Phản biện Giả thuyết & Hồi quy (`F-27..F-35`)

- `F-27`: `SAUBENH_ALIAS_MERGED` gộp bắc cầu `Bệnh thán thư` + `bệnh đốm lá` (`29` cạnh), `Bệnh sương mai` + `đốm nâu` (`24` cạnh + `5` fact), `Sâu đục quả và hạt` + `sâu xám` (`13` cạnh + `17` fact).
- `F-28`: Đảo chéo `kali`/`K2O`, `lân`/`P2O5`, `CaO`/`canxi`, phân bón chiếm tên nguyên tố và `Metarhizium` nằm trong `HoatChatDuongChat`.
- `F-29`: `Black gram` (*Vigna mungo*) gộp nhầm vào `Đậu đen` (*Vigna unguiculata*), `Mận Tam Hoa` gán *Syzygium*, `pid={323,324,374,391}` infobox `:0000` sai loài, *Brassica juncea* trộn *B. napus*, `90/143` thiếu `NhomCay`, `58/143` `only_plantae`.
- `F-30`: `5` cạnh `BAO_GOM` của trang cách ly (`pid=863, 245, 331`) thiếu `source_quarantined=True` làm lọt `Cải Camelina` vào 2 cộng đồng; trộn `u:864:0000` làm oan `Cải bẹ xanh -> B. juncea`.
- `F-31`: `183` cạnh chịu stress bị sáp nhập vào `THICH_HOP_VOI`, `3` cạnh đảo cực (`4846`, `1358`, `1732`), cặp 2×2 `u:796:0002`, `Benomyl -> Carbendazym`, `Main Page` `pid=1`, `Khoai tây KT1 -> Bí đỏ`, `AP_DUNG_TAI -> TacGiaDonVi`.
- `F-32`: `DieuKienMoiTruong`/`GiaiDoanSinhTruong` chứa rác định lượng/canh tác/`"ba"`/`"hạt giống"`, `DiaDanh` chứa đới khí hậu, `TaiNguyenGen` chứa CSDL tin sinh học, `20` `cross_label_collisions` mở.
- `F-33`: Lượng mưa `mm -> cm`, `°Brix -> %`, `"trên 400 C"` thành `40 °C`, `180-240 °Brix` qua cổng, `tuần`/`%` bị gắn cờ oan `ocr_temp_suspect`, `100 m` Xoài & `6100 cm` diện tích lá.
- `F-34`: `4` cạnh `CHUNG_MINH_BOI` sinh học thiếu `char_start/char_end`, `cli.py:575` lệch `7` `ocr_temp_suspect`, `graphrag_index.py` rơi `THAY_THE_CHO` & `parent_community_key`.
- `F-35`: Louvain chiếu hub chung kéo `Sắn` vào `Lúa` và `Ớt` vào `Mía`.

## 3. Cổng đánh giá (`EVAL-KG55-01..02`)

- `EVAL-KG55-01`: `pytest -q` (172 test gốc + toàn bộ test `tests/test_kg_v55_remediation.py`) pass 100%, `ruff check src tests scripts` sạch 0 lỗi, `audit_kg_v55.json` đạt `0` vi phạm schema, `0` `cross_label_collisions` mở, `0` stale waivers, `flat_lcc_ratio == 1.0`, `Domain LCC == 100.0%`, `citation_coverage == 100.0%`, `0` rò rỉ trang cách ly & `0` lỗi C1–C5/H1–H4/M1–M7.
- `EVAL-KG55-02`: `wikicrop-kg load-neo4j --reset --index-dir data/graphrag_index_v55 --run-id wikicrop-run-v5.5` pass 100% 5 Cypher Gates + đối chiếu read-only Live Neo4j AuraDB khớp 1-1 với `wikicrop-run-v5.5_metrics.json` + Web App FastAPI smoke check pass.
