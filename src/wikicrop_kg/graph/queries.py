"""Thư viện mẫu truy vấn Cypher cho WikiCrop-KG v5.1 (lọc đa tiêu chí, thay thế vật tư/giống, GraphRAG)."""

from __future__ import annotations

# 1. Truy vấn giống cây theo tính trạng chuẩn hóa (F-16: không dùng thuộc tính tắt trên :GiongCay)
QUERY_VARIETY_BY_TRAIT_RANGE = """
MATCH (c:CayTrong)-[:BAO_GOM]->(v:GiongCay)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)-[:DO_TINH_TRANG]->(t:TinhTrang)
MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)
WHERE t.concept_key = $trait_key
  AND coalesce(doc.source_quarantined, false) = false
  AND coalesce(doc.page_type, '') <> 'main_page'
  AND coalesce(doc.exclude_from_retrieval, false) = false
  AND coalesce(u.source_quarantined, false) = false
  AND coalesce(u.is_reference_section, false) = false
  AND coalesce(u.exclude_from_retrieval, false) = false
  AND q.unit_conversion_status = 'canonical'
  AND coalesce(q.ocr_temp_suspect, false) = false
  AND coalesce(q.source_quarantined, false) = false
  AND coalesce(q.canonical_value_max, q.canonical_value_min, q.gia_tri_max, q.gia_tri_min) >= $min_val
  AND (($canonical_unit <> '' AND q.canonical_unit = $canonical_unit)
       OR ($canonical_unit = '' AND (t.canonical_unit IS NULL OR t.canonical_unit = '' OR q.canonical_unit = t.canonical_unit)))
  AND ($season = '' OR toLower(q.season) = toLower($season))
RETURN v.ten AS giong, c.ten AS cay_trong, q.raw_value AS gia_tri_goc,
       q.canonical_unit AS don_vi, q.season AS mua_vu, q.conflict_flag AS mau_thuan,
       ev.quote AS trich_dan, coalesce(ev.evidence_quotes, [ev.quote]) AS cac_trich_dan, doc.title AS trang_nguon
ORDER BY coalesce(q.canonical_value_max, q.canonical_value_min, q.gia_tri_max, q.gia_tri_min) DESC
LIMIT $limit
"""

# 2. Tìm thuốc/phân bón thay thế dựa trên cùng Hoạt chất / Dưỡng chất (CHUA_HOAT_CHAT / CUNG_CAP_DUONG_CHAT)
QUERY_SUBSTITUTE_MATERIAL_BY_ACTIVE = """
MATCH (p1:SanPhamVatTu)-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]->(hc:HoatChatDuongChat)
      <-[:CHUA_HOAT_CHAT|CUNG_CAP_DUONG_CHAT]-(p2:SanPhamVatTu)
WHERE toLower(p1.ten) CONTAINS toLower($product_name) AND p1 <> p2
OPTIONAL MATCH (gd:HuongDanDacTri {generic_untargeted: false})-[:SU_DUNG_VAT_TU]->(p2)
WHERE coalesce(gd.source_quarantined, false) = false
OPTIONAL MATCH (gd)-[:DAC_TRI_CHO]->(sb:SauBenh)
RETURN p1.ten AS vat_tu_hien_tai, hc.ten AS hoat_chat_chung,
       p2.ten AS vat_tu_thay_the, collect(DISTINCT sb.ten) AS sau_benh_dac_tri
LIMIT $limit
"""

# 3. Tìm chuỗi kế nhiệm / thay thế giống cây (KE_NHIEM) và biện pháp thay thế (THAY_THE_CHO)
QUERY_VARIETY_AND_STEP_REPLACEMENT = """
MATCH (v_moi:GiongCay)-[:KE_NHIEM]->(v_cu:GiongCay)
RETURN v_moi.ten AS giong_moi, v_cu.ten AS giong_cu
UNION
MATCH (b_moi:BuocCanhTac)-[:THAY_THE_CHO]->(b_cu:BuocCanhTac)
WHERE coalesce(b_moi.source_quarantined, false) = false
  AND coalesce(b_cu.source_quarantined, false) = false
  AND coalesce(b_moi.ocr_temp_suspect, false) = false
  AND coalesce(b_cu.ocr_temp_suspect, false) = false
RETURN b_moi.summary AS giong_moi, b_cu.summary AS giong_cu
"""

# 4. Hybrid Vector-Anchored GraphRAG (Vector Index Tầng 5 -> CHUNG_MINH_BOI -> DuKienNongHoc -> ThucTheCayTrong)
QUERY_HYBRID_VECTOR_GRAPHRAG = """
MATCH (u)
SEARCH u IN (VECTOR INDEX doan_van_embedding_index FOR $query_vector LIMIT $top_k)
SCORE AS score
MATCH (doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u)
WHERE score >= $min_cosine
  AND coalesce(doc.source_quarantined, false) = false
  AND coalesce(doc.page_type, '') <> 'main_page'
  AND coalesce(doc.exclude_from_retrieval, false) = false
  AND coalesce(u.source_quarantined, false) = false
  AND coalesce(u.is_reference_section, false) = false
  AND coalesce(u.exclude_from_retrieval, false) = false
  AND NOT toLower(coalesce(u.heading_path, u.section_path, '')) CONTAINS 'tham khảo'
  AND NOT coalesce(u.clean_text, '') CONTAINS 'Truy cập ngày'
OPTIONAL MATCH (f:DuKienNongHoc)-[ev:CHUNG_MINH_BOI]->(u)
WHERE coalesce(f.generic_untargeted, false) = false
  AND coalesce(f.ocr_temp_suspect, false) = false
  AND coalesce(f.source_quarantined, false) = false
OPTIONAL MATCH (subj:ThucTheCayTrong|KhaiNiemMien)-[:CO_QUAN_SAT|CO_HUONG_DAN_DAC_TRI|CO_BUOC_CANH_TAC]->(f)
RETURN u.unit_id AS chunk_id, score, doc.title AS trang_nguon, u.clean_text AS noi_dung,
       coalesce(u.source_quarantined, doc.source_quarantined, false) AS source_quarantined,
       collect(DISTINCT CASE WHEN f IS NULL THEN null ELSE {fact_id: f.fact_id, fact_labels: labels(f), source_quarantined: coalesce(f.source_quarantined, false), subject: subj.ten, quote: ev.quote, quotes: coalesce(ev.evidence_quotes, [ev.quote])} END) AS du_kien_lien_ket
ORDER BY score DESC
"""

# 5. Tìm cây trồng hoặc giống cây theo BẤT KỲ tên gọi / tên vùng miền nào (qua Fulltext + mảng cach_goi)
QUERY_FIND_CROP_BY_ANY_NAME = """
MATCH (n)
SEARCH n IN (FULLTEXT INDEX wikicrop_vietnamese_ft FOR $search_text LIMIT $limit)
SCORE AS score
WHERE (n:ThucTheCayTrong OR n:KhaiNiemMien)
RETURN labels(n) AS nhan, coalesce(n.crop_key, n.variety_key, n.concept_key, n.key, n.taxon_key) AS entity_key,
       n.ten AS ten_chinh, n.cach_goi AS cach_goi, n.mo_ta AS mo_ta,
       n.coverage_status AS coverage_status, n.has_dedicated_page AS has_dedicated_page,
       n.fact_count AS fact_count, n.degree AS degree,
       score AS match_score
ORDER BY match_score DESC
LIMIT $limit
"""

# 6. Global GraphRAG trên Tầng 6 (:CongDong): trả lời câu hỏi tổng quan toàn bộ corpus qua báo cáo cộng đồng
QUERY_GLOBAL_GRAPHRAG_COMMUNITIES = """
MATCH (c)
SEARCH c IN (VECTOR INDEX cong_dong_embedding_index FOR $query_vector LIMIT $top_k)
SCORE AS score
WHERE ($level IS NULL OR c.level = $level)
OPTIONAL MATCH (c)-[:TOM_TAT]->(e:ThucTheCayTrong)
RETURN c.community_key AS community_key, c.level AS level, c.tieu_de AS tieu_de,
       c.tom_tat AS tom_tat, c.diem_noi_bat AS diem_noi_bat,
       c.sau_benh_chinh AS sau_benh_chinh, c.ky_thuat_chinh AS ky_thuat_chinh,
       c.do_quan_trong AS do_quan_trong, coalesce(c.taxonomy_only, false) AS taxonomy_only,
       score,
       collect(DISTINCT e.ten)[..15] AS target_entities
ORDER BY coalesce(c.taxonomy_only, false) ASC, score DESC
"""

