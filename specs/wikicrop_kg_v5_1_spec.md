# Đặc tả Kiến trúc WikiCrop-KG v5.1

## 1. Kiến trúc Đồ thị (Multi-Label LPG — 100% tiếng Việt)
Mỗi node nghiệp vụ mang **1 nhãn tầng tổng** + **1 nhãn chi tiết** (ASCII PascalCase để viết Cypher sạch; thuộc tính `ten`, `mo_ta`, `trich_dan` giữ đủ dấu tiếng Việt; mọi node khái niệm đều có `external_ids` FAIR tùy chọn: `ncbi_txid`, `agrovoc_uri`, `co_uri`, `eppo_code`, `po_uri`, `wikidata_id`).

- **Tầng 6 (Global GraphRAG — `:CongDong` & Local GraphRAG Index)**:
  - Phân cụm cộng đồng Louvain đa cấp (`L0`, `L1`), tóm tắt + phản biện Grounding Critic (`community_summary_audit`), đánh chỉ mục `cong_dong_embedding_index` (`QUERY_GLOBAL_GRAPHRAG_COMMUNITIES`), nối `(:CongDong)-[:TOM_TAT]->(:ThucTheCayTrong)` và `(:CongDong L1)-[:BAO_GOM]->(:CongDong L0)`.
  - Xuất GraphRAG Index cục bộ (`data/graphrag_index/`: `text_units.jsonl`, `entities.jsonl`, `facts.jsonl`, `relationships.jsonl`, `communities.jsonl`, `embeddings.npz`, `manifest.json`) qua `wikicrop-kg index` và truy vấn Local / Global Map-Reduce / Hybrid + Safe Refusal qua `wikicrop-kg ask`.
- **Tầng 1 — `:ThucTheCayTrong`** (5 sub-labels):
  - `:NhomCay` (`BT01..BT13`, `Hoa_kieng`)
  - `:PhanLoaiSinhHoc` (`Bo -> Ho -> Chi -> Loai`, `ncbi_txid`)
  - `:CayTrong` — khóa ghép `crop:<slug>:<primary_taxon_slug>`
  - `:PhanNhomGiong` *(tùy chọn)*
  - `:GiongCay` — khóa ghép `variety:<crop_slug>:<slug>`, chứa `plantdb_id?`, `morphology_id?`, `has_own_page`
  - Quan hệ: `BAO_GOM`, `THUOC_PHAN_LOAI`, `TIEN_HOA_TU`, `LAI_TAO_TU`, `CHON_LOC_TU`, `KE_NHIEM`, `DUOC_CHON_TAO_BOI`, `CO_TAI_NGUYEN_GEN`, `LUAN_CANH_VOI`, `XEN_CANH_VOI`, `HO_TRO_CHAN_GIO`, `LAM_GOC_GHEP_CHO`.
- **Tầng 2 — `:KhaiNiemMien`** (12 sub-labels):
  - `:TinhTrang`, `:SauBenh`, `:TrieuChung`, `:BoPhanCay`, `:GiaiDoanSinhTruong`, `:SanPhamVatTu`, `:HoatChatDuongChat`, `:DieuKienMoiTruong`, `:DiaDanh`, `:TacGiaDonVi`, `:TaiNguyenGen`, `:CongDungSanPham`.
  - Quan hệ nội tầng: `TRUYEN_BOI`, `CO_KY_CHU_PHU`, `CO_TRIEU_CHUNG`, `GAY_HAI_TREN`, `CHUA_HOAT_CHAT`, `CUNG_CAP_DUONG_CHAT`, `TRUC_THUOC`.
- **Tầng 3 — `:DuKienNongHoc`** (3 sub-labels N-ary reified; không ghi shortcut rời trên `:GiongCay`):
  - `:QuanSatTinhTrang` (`DO_TINH_TRANG`, `O_GIAI_DOAN`, `TRONG_DIEU_KIEN`, `AP_DUNG_TAI`)
  - `:HuongDanDacTri` (`DAC_TRI_CHO -> :SauBenh`, `SU_DUNG_VAT_TU -> :SanPhamVatTu/:HoatChatDuongChat`)
  - `:BuocCanhTac` (`BUOC_TIEP_THEO`, `THAY_THE_CHO`, `O_GIAI_DOAN`, `SU_DUNG_VAT_TU`, `TRONG_DIEU_KIEN`, `AP_DUNG_TAI`)
  - Quan hệ nhị phân trực tiếp: `CO_XUAT_XU_TU`, `THICH_NGHI_TAI`, `KHANG`, `NHIEM`, `CHONG_CHIU`, `BI_HAI_BOI`, `THICH_HOP_VOI`, `CHIU_DUOC`, `NHAY_CAM_VOI`, `DUNG_DE`.
- **Tầng 4 — `:TaiLieuNguon` / `:PhienChay` / `:TheLoaiWiki`** (`W3C PROV-O`):
  - `MO_TA_TRONG`, `LIEN_KET_TOI`, `THUOC_THE_LOAI`, `TAO_BOI`.
- **Tầng 5 — `:DoanVanBan`**:
  - Khóa `u:<page_id>:<idx>`; Vector index `doan_van_embedding_index` (mặc định tạo qua model ngữ nghĩa local `intfloat/multilingual-e5-small` dùng `transformers`/`torch`, fallback hashing `n-gram` khi offline); quan hệ `CO_DOAN_VAN`, `DOAN_TIEP_THEO`, `CHUNG_MINH_BOI {quote, char_start, char_end, span_hash}`.

## 2. 5 Ngưỡng Cứng (Kill Criteria `KC-1..KC-5`)
- `KC-1`: Gold Extraction Set (20 trang khóa SHA-256) Recall $\ge 0.80$, Precision $\ge 0.85$.
- `KC-2`: `0%` dữ kiện production không có `CHUNG_MINH_BOI` xác thực; `0%` nhầm lẫn thuốc BVTV không rõ đối tượng.
- `KC-3`: Mở rộng cây/tính trạng mới không cần sửa cứng schema Neo4j hay regex.
- `KC-4`: `0` nút cô đơn ở cả Global Graph Gate và Domain-Only Connectivity Gate (Domain LCC $\ge 98\%$).
- `KC-5`: Phủ `100%` nội dung hợp lệ (425 trang NS0, 59 bảng wikitables, 47 mục Gen, 24 `plantdb_map`).

## 3. Hồi quy kiểm chứng (`F-01..F-17`)
- `F-01`: 0 external LLM API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY` bị lọc khỏi subprocess AGY).
- `F-02`/`F-13`: Coarse `ExtractionBlock` (`2.5-4KB`) gắn nhãn `[CHUNK id=...]` + unique-chunk rebind.
- `F-03`/`F-14`: 2D Table Grid Normalizer mở rộng `rowspan/colspan` trước khi batch (gồm cả bảng không dùng `!` có header `rowspan=2`), tách section chuẩn không lặp `DoanVanBan`, dọn sạch thẻ `<references>`/`<nowiki>`/`<blockquote>`.
- `F-04`: `24/24 plantdb_map` gắn đúng vào `:GiongCay`; nhận diện giống `InfoCropPlant` qua alias corpus giữ dấu tiếng Việt (`norm_vi_key`) để không rò giống lên `:CayTrong` và không va chạm mất dấu (`Dừa` vs `Dứa` vs `dưa`).
- `F-12`: 1 subprocess AGY cô lập cho mỗi block + `--settings` chặn tool + `--disable-slash-commands`; checkpoint SQLite khóa theo `block_id + input_hash + schema_hash + prompt_hash`, lọc bản ghi cũ lệch `input_hash` khi nạp Neo4j/Index, lưu nháp 2 nấc (`PASS1_OK`) trước vòng phản biện & bỏ qua `main_page` tất định; cooldown phân biệt auth/quota vs lỗi tạm thời; hỗ trợ `--workers`; vòng phản biện lặp lại ở Stage 2 (`Extractor <-> Adversarial Auditor` + Selective Gleaning + Monotonic Quality Ratchet) & Stage 3 (`Resolver <-> Independent Auditor` + `AiCanonicalizer` chia lô 25 + 1 vòng JSON repair + 2 vòng xuyên batch).
- `F-16`: Không materialization thuộc tính tắt trên `:GiongCay`; `EdcCanonicalizer` tự suy luận đơn vị chuẩn SI/nông học từ `unit_raw` khi AI không cấp `canonical_unit`; `QUERY_VARIETY_BY_TRAIT_RANGE` bắt buộc lọc `unit_conversion_status = 'canonical'`; `mark_parallel_conflicts` đối chiếu theo giá trị đã quy đổi.
- `F-17` / Toàn vẹn nạp Neo4j: Kiểm chứng span nguyên tử (100% `EvidenceRef` đạt mới ghi), `MERGE` cạnh có `span_hash` theo khóa `span_hash`, trang `non_crop_guide` gắn vào `:NhomCay`, `clear_database` dọn cả vector index.
- Taxonomy & Units: Tự động sửa `Bo=Poaceae -> Poales`; tách khóa đồng âm *Mận Roi* vs *Mận Bắc*; loại danh pháp non-ASCII/tên tác giả viết hoa (`Chuối` != `Chu i`, `Wittmack`); tách `CacLoai` nhiều dòng; bắt bẫy *Chuối Sứ* (`Corchorus capsularis`); bắt mâu thuẫn nội trang `pid=342 Mận`; giữ nguyên `sào/công` là `unconverted`; gắn cờ `0C/OC`.
