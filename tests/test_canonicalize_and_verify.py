"""Kiểm thử hồi quy Stage 3 & Stage 4 phi-whitelist: Taxonomy Guard, AiCanonicalizer, Physics/Units, Pesticide Safety."""

from __future__ import annotations

import json
from pathlib import Path

from wikicrop_kg.canonicalize import edc_canonicalizer, taxonomy_guard
from wikicrop_kg.canonicalize.ai_canonicalizer import (
    AiCanonicalizer,
    ConceptCanonicalizationResult,
    ConceptCluster,
    CropCanonicalizationResult,
    CropCluster,
    ResolverAuditResult,
    _enforce_concept_merge_barriers,
)
from wikicrop_kg.canonicalize.duplicate_detector import detect_duplicate_page_candidates
from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer
from wikicrop_kg.canonicalize.taxonomy_guard import (
    assess_page_taxonomy,
    derive_corpus_crop_titles,
)
from wikicrop_kg.extract.schemas import BlockExtractionResult
from wikicrop_kg.verify.pesticide_safety_gate import check_pesticide_safety
from wikicrop_kg.verify.physics_unit_gate import (
    mark_parallel_conflicts,
    validate_observation_physics_and_units,
)
from wikicrop_kg.verify.span_verifier import verify_and_resolve_spans


def test_zero_whitelist_invariants_and_structural_taxonomy_guard(tmp_path: Path):
    # Đảm bảo đã xóa sạch mọi whitelist tên cây/tính trạng cứng
    assert not hasattr(taxonomy_guard, "CROP_SYNONYM_GROUPS")
    assert not hasattr(taxonomy_guard, "CANONICAL_NCBI_SPECIES")
    assert not hasattr(edc_canonicalizer, "_TRAIT_SYNONYMS")

    # 1) Luật cấu trúc Bộ kết thúc '-aceae' -> tự suy luận Bộ chuẩn (không phải hardcode riêng cho lúa)
    corpus_pages = [
        {"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1"},
        {"page_id": 500, "title": "Cây Xạ Đen Lạ", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1"},
    ]
    known_titles = derive_corpus_crop_titles(corpus_pages)
    rice_var = {
        "page_id": 200,
        "title": "Lúa OM5451",
        "infobox_type": "InfoCropPlant",
        "infobox": {"Bo": "Poaceae", "KhongPhanLoai2": "Poales", "Chi": "Oryza", "TenLoai": "Oryza sativa", "TenGiong": "OM5451 (OM 5451)"},
        "resolved_links": ["Lúa"],
        "categories": [],
        "ncbi_txids": [],
        "plantdb_id": "1162",
    }
    res_rice = assess_page_taxonomy(rice_var, known_crop_titles=known_titles)
    assert any(fx["rule"] == "bo_family_suffix_mismatch" for fx in res_rice.auto_fixes)
    assert res_rice.taxonomy_nodes[0]["bo"] == "Poales"
    assert res_rice.variety_key == "variety:lua:lua_om5451"
    assert "OM5451" in res_rice.variety_cach_goi

    # 2) Bất kỳ cây mới nào cũng suy luận được cha dựa trên corpus, không cần whitelist
    new_var = {
        "page_id": 501,
        "title": "Cây Xạ Đen Lạ Giống A1",
        "infobox_type": "InfoCropPlant",
        "infobox": {"Chi": "Celastrus", "TenLoai": "Celastrus hindsii"},
        "resolved_links": ["Cây Xạ Đen Lạ"],
        "categories": [],
        "ncbi_txids": [],
    }
    res_new = assess_page_taxonomy(new_var, known_crop_titles=known_titles)
    assert res_new.crop_ten == "Xạ Đen Lạ"
    assert res_new.variety_key == "variety:xa_den_la:xa_den_la_giong_a1"

    # 3) Mâu thuẫn nội trang cùng Chi (tự động cho mọi Chi, không whitelist)
    man_roi = {
        "page_id": 342,
        "title": "Mận",
        "infobox_type": "InfoPlant1",
        "infobox": {"Ho": "Myrtaceae", "Chi": "Syzygium", "TenLoai": "Syzygium samarangense"},
        "ncbi_txids": [],
    }
    res_mr = assess_page_taxonomy(
        man_roi,
        body_text="Cây còn được nhắc tới là Syzygium malaccense trong tài liệu cũ.",
        known_crop_titles=known_titles,
    )
    assert any(f["code"] == "INTRA_PAGE_TAXON_CONFLICT" for f in res_mr.triage_findings)

    # 4) AiCanonicalizer dùng LLM (mocked) để phát hiện bất thường phân loại + gộp đồng nghĩa + giữ rào chắn Họ thực vật
    call_count = 0

    class FakeAiPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, timeout_s=None, max_output_tokens=None, model_override=None):
            nonlocal call_count
            call_count += 1
            if "clusters" in schema.get("properties", {}) and "member_keys" in str(schema):
                out = {
                    "clusters": [
                        {
                            "canonical_ten": "Khoai Tím Lạ",
                            "member_keys": ["k1", "k2"],
                            "cach_goi": ["Củ Tím Lạ"],
                            "rationale": "Cùng 1 cây lạ",
                        },
                        {
                            "canonical_ten": "Cây Đồng Âm Bị Chặn",
                            "member_keys": ["h1", "h2"],
                            "cach_goi": ["Quả X"],
                            "rationale": "Thử gộp sai khác họ để kiểm chứng rào chắn",
                        },
                    ]
                }
            elif "clusters" in schema.get("properties", {}):
                out = {
                    "clusters": [
                        {
                            "ten_chuan": "Năng suất",
                            "member_names": ["Năng suất trung bình", "Năng suất"],
                            "canonical_unit": "tấn/ha",
                            "scale_type": "ratio",
                        }
                    ]
                }
            else:
                out = {
                    "anomalies": [
                        {
                            "page_id": 310,
                            "title": "Chuối Sứ",
                            "code": "TAXONOMIC_INCOMPATIBILITY",
                            "severity": "tier3_blocking",
                            "message": "Chuối Sứ không thể thuộc Corchorus capsularis (Malvaceae).",
                        }
                    ]
                }
            return json.dumps(out, ensure_ascii=False), 50, 30, "gemini-4-hydrogen-medium"

    canon = AiCanonicalizer(transport=FakeAiPort(), cache_path=tmp_path / "ai_cache.sqlite")
    clusters_res, barrier_warnings = canon.canonicalize_crops([
        {"candidate_key": "k1", "ten": "Khoai Tím Lạ", "ho": "Dioscoreaceae"},
        {"candidate_key": "k2", "ten": "Củ Tím Lạ", "ho": ""},
        {"candidate_key": "h1", "ten": "Quả X", "ho": "Myrtaceae"},
        {"candidate_key": "h2", "ten": "Quả X", "ho": "Rosaceae"},
    ])
    assert len(clusters_res.clusters) == 1
    assert clusters_res.clusters[0].canonical_ten == "Khoai Tím Lạ"
    assert any(w["code"] == "AI_MERGE_BLOCKED_BY_FAMILY_BARRIER" for w in barrier_warnings)

    # Kiểm tra cache SQLite (lần gọi thứ 2 không gọi transport nữa)
    before_calls = call_count
    clusters_res2, _ = canon.canonicalize_crops([
        {"candidate_key": "k1", "ten": "Khoai Tím Lạ", "ho": "Dioscoreaceae"},
        {"candidate_key": "k2", "ten": "Củ Tím Lạ", "ho": ""},
        {"candidate_key": "h1", "ten": "Quả X", "ho": "Myrtaceae"},
        {"candidate_key": "h2", "ten": "Quả X", "ho": "Rosaceae"},
    ])
    assert call_count == before_calls and len(clusters_res2.clusters) == 1

    concept_map = canon.canonicalize_concepts("TinhTrang", [{"name": "Năng suất trung bình"}])
    assert ("TinhTrang", "nang_suat_trung_binh") in concept_map

    anomalies = canon.audit_taxonomy_anomalies([
        {"page_id": 310, "title": "Chuối Sứ", "ho": "Malvaceae", "chi": "Corchorus", "loai": "Corchorus capsularis", "snippet": "..."}
    ])
    assert any(a["code"] == "TAXONOMIC_INCOMPATIBILITY" for a in anomalies)
    canon.close()


def test_duplicate_detector_and_edc_unit_pesticide_and_span_gates():
    dups = detect_duplicate_page_candidates([
        {"page_id": 10, "title": "Lạc", "page_type": "taxon_or_crop", "infobox_type": "InfoCropPlant"},
        {"page_id": 708, "title": "Lạc/Đậu phộng", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1"},
        {"page_id": 21, "title": "Chuối tá quạ", "page_type": "taxon_or_crop", "infobox_type": "InfoCropPlant"},
        {"page_id": 22, "title": "Chuối tạ quạ", "page_type": "taxon_or_crop", "infobox_type": "InfoCropPlant"},
    ])
    reasons = {d["reason"] for d in dups}
    assert "slash_alias_match" in reasons
    assert "accent_or_punctuation_variant" in reasons

    # EDC dùng ai_concept_map (không phụ thuộc _TRAIT_SYNONYMS)
    edc = EdcCanonicalizer(ai_concept_map={
        ("TinhTrang", "nang_suat_trung_binh"): {
            "ten_chuan": "Năng suất",
            "cach_goi": ["Năng suất trung bình"],
            "canonical_unit": "tấn/ha",
            "scale_type": "ratio",
        }
    })
    tkey, tprops = edc.canonicalize_trait("Năng suất trung bình", "yield_quality")
    assert tkey == "trait:nang_suat"
    assert tprops["canonical_unit"] == "tấn/ha"

    # Regional unit sào/công stays unconverted
    reg = validate_observation_physics_and_units(
        {"raw_value": "200", "gia_tri_min": 200.0, "gia_tri_max": 200.0, "unit_raw": "sào"},
        canonical_unit="tấn/ha",
    )
    assert reg["unit_conversion_status"] == "unconverted"
    assert any(f["code"] == "REGIONAL_UNIT_UNCONVERTED" for f in reg["findings"])

    # OCR °C -> 0C artifact caught
    ocr = validate_observation_physics_and_units(
        {"raw_value": "130 C", "gia_tri_min": None, "gia_tri_max": None, "unit_raw": ""},
        canonical_unit="",
    )
    assert any(f["code"] == "OCR_TEMPERATURE_ARTIFACT" for f in ocr["findings"])

    # Parallel conflict preserved instead of overwritten
    obs_list = mark_parallel_conflicts([
        {"subject_key": "variety:lua:st25", "trait_key": "trait:nang_suat", "season": "Đông Xuân", "canonical_min": 7.0, "canonical_max": 8.0, "raw_value": "7-8"},
        {"subject_key": "variety:lua:st25", "trait_key": "trait:nang_suat", "season": "Đông Xuân", "canonical_min": 6.5, "canonical_max": 7.0, "raw_value": "6.5-7"},
    ])
    assert all(o["conflict_flag"] is True for o in obs_list)

    # Gate 3 Pesticide safety blocks untargeted claims
    ok_bad, f_bad = check_pesticide_safety({
        "local_id": "p1",
        "target_pest_names": [],
        "product_names": ["Thuốc trừ sâu"],
        "generic_untargeted": False,
    })
    assert ok_bad is False
    assert f_bad[0]["code"] == "UNTARGETED_OR_INCOMPLETE_PESTICIDE_GUIDANCE"

    # Gate 1 Span verifier rejects 100% ungrounded span
    res = BlockExtractionResult.model_validate({
        "block_id": "b1",
        "page_id": 1,
        "entities": [{"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25", "evidence": [{"chunk_id": "u:1:0000", "quote": "Bịa đặt"}]}],
    })
    resolved, errs = verify_and_resolve_spans(res, {"u:1:0000": "Giống lúa ST25 năng suất cao."})
    assert len(resolved) == 0 and len(errs) == 1


def test_audit_regressions_binomial_varieties_diacritics_batching_and_gates(tmp_path: Path):
    from wikicrop_kg.canonicalize.taxonomy_guard import (
        _normalize_binomial,
        derive_corpus_crop_alias_map,
    )

    # 1) REQ-03: tiếng Việt có dấu không thành binomial giả; bỏ tác giả viết hoa; tách CacLoai theo dòng
    assert _normalize_binomial("Chuối") == ""
    assert _normalize_binomial("× Triticosecale Wittmack") == "Triticosecale"
    chuoi_assess = assess_page_taxonomy({
        "page_id": 12,
        "title": "Chuối ngự",
        "infobox_type": "InfoCropPlant",
        "infobox": {"Bo": "Zingiberales", "Ho": "Musaceae", "Chi": "Musa", "TenLoai": "Chuối"},
        "ncbi_txids": [],
    })
    assert chuoi_assess.primary_species == ""
    assert chuoi_assess.crop_key != "crop:chuoi_ngu:chu_i"

    mia_assess = assess_page_taxonomy({
        "page_id": 159,
        "title": "Mía F156",
        "infobox_type": "InfoCropPlant",
        "infobox": {
            "Ho": "Poaceae",
            "Chi": "Saccharum",
            "CacLoai": "Saccharum barberi: Mía\nSaccharum officinarum: Mía (trồng tại VN)",
        },
        "ncbi_txids": [],
    })
    assert any(t["loai"] == "Saccharum officinarum" for t in mia_assess.taxonomy_nodes)

    # 2) REQ-04: tách đúng giống Ngô / Khóm Cầu Đúc thành GiongCay nhưng giữ Lạc ở cấp CayTrong
    pages = [
        {"page_id": 90, "title": "Ngô Bắp", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"TenCayTrong": "Ngô"}},
        {"page_id": 384, "title": "Khóm / Dứa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"TenCayTrong": "Dứa / Khóm"}},
        {"page_id": 708, "title": "Lạc/Đậu phộng", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"TenCayTrong": "Lạc"}},
    ]
    known = derive_corpus_crop_titles(pages)
    alias_map = derive_corpus_crop_alias_map(pages)

    dk888 = assess_page_taxonomy(
        {"page_id": 230, "title": "Giống ngô DK-888", "infobox_type": "InfoCropPlant", "infobox": {"Ho": "Poaceae", "Chi": "Zea", "TenLoai": "Zea mays"}, "ncbi_txids": []},
        known_crop_titles=known,
        crop_alias_map=alias_map,
    )
    assert dk888.variety_key is not None and dk888.crop_ten == "Ngô Bắp"

    khom_cd = assess_page_taxonomy(
        {"page_id": 390, "title": "Khóm Cầu Đúc", "infobox_type": "InfoCropPlant", "infobox": {"Ho": "Bromeliaceae", "TenLoai": "Ananas comosus"}, "ncbi_txids": []},
        known_crop_titles=known,
        crop_alias_map=alias_map,
    )
    assert khom_cd.variety_key is not None and khom_cd.crop_ten == "Khóm"

    lac = assess_page_taxonomy(
        {"page_id": 70, "title": "Lạc", "infobox_type": "InfoCropPlant", "infobox": {"Chi": "Arachis", "TenLoai": "Arachis hypogaea"}, "ncbi_txids": []},
        known_crop_titles=known,
        crop_alias_map=alias_map,
    )
    assert lac.variety_key is None and lac.crop_ten == "Lạc"

    # 3) REQ-05: không va chạm mất dấu tiếng Việt ở duplicate_detector & EdcCanonicalizer
    dups = detect_duplicate_page_candidates([
        {"page_id": 30, "title": "Dừa", "page_type": "taxon_or_crop", "infobox": {"Ho": "Arecaceae"}},
        {"page_id": 384, "title": "Khóm / Dứa", "page_type": "taxon_or_crop", "infobox": {"Ho": "Bromeliaceae"}},
    ])
    assert dups == []

    edc = EdcCanonicalizer()
    k_dau = edc.canonicalize_domain_concept("TinhTrang", "Đậu quả")
    k_dau2 = edc.canonicalize_domain_concept("TinhTrang", "Dầu quả")
    assert k_dau != k_dau2

    # 4) REQ-06: AiCanonicalizer tự động chia batch
    batch_prompts: list[int] = []

    class BatchPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            items = obj["items"] if isinstance(obj, dict) else obj
            batch_prompts.append(len(items))
            clusters = [
                {"ten_chuan": it["name"], "member_names": [it["name"]], "canonical_unit": "", "scale_type": "nominal"}
                for it in items
            ]
            return json.dumps({"clusters": clusters}, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=BatchPort(), cache_path=tmp_path / "batch.sqlite")
    cmap = canon.canonicalize_concepts("TinhTrang", [{"name": f"TT {i}"} for i in range(5)], batch_size=2)
    assert batch_prompts == [2, 2, 1, 4, 1]
    assert len(cmap) >= 5
    canon.close()

    # 5) REQ-07 & REQ-08: parallel conflict theo giá trị chuẩn hóa & span_verifier nguyên tử
    no_conflict = mark_parallel_conflicts([
        {"subject_key": "v1", "trait_key": "trait:nang_suat", "season": "Đông Xuân", "gia_tri_min": 5.0, "gia_tri_max": 5.0, "canonical_unit": "tấn/ha", "raw_value": "50", "unit_raw": "tạ/ha", "unit_conversion_status": "canonical"},
        {"subject_key": "v1", "trait_key": "trait:nang_suat", "season": "Đông Xuân", "gia_tri_min": 5.0, "gia_tri_max": 5.0, "canonical_unit": "tấn/ha", "raw_value": "5", "unit_raw": "tấn/ha", "unit_conversion_status": "canonical"},
    ])
    assert all(o["conflict_flag"] is False for o in no_conflict)

    partial_res = BlockExtractionResult.model_validate({
        "block_id": "b1",
        "page_id": 1,
        "entities": [{
            "local_id": "e1",
            "sub_label": "GiongCay",
            "ten": "ST25",
            "evidence": [
                {"chunk_id": "u:1:0000", "quote": "Giống lúa ST25"},
                {"chunk_id": "u:1:0000", "quote": "CHUOI_KHONG_TON_TAI"},
            ],
        }],
    })
    p_resolved, p_errs = verify_and_resolve_spans(partial_res, {"u:1:0000": "Giống lúa ST25 năng suất cao."})
    assert p_resolved == [] and len(p_errs) == 1


def test_ai_canonicalizer_cross_batch_hierarchical_merge(tmp_path: Path):
    # 1) Cross-batch concept merge: "Bệnh cháy lá" (batch 1) và "Đạo ôn" (batch 2) gặp nhau ở Pass 2
    class CrossBatchPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            if isinstance(obj, dict) and "items" in obj:
                items = obj["items"]
                names = [it["name"] for it in items]
                if "Bệnh cháy lá" in names and "Đạo ôn" in names:
                    # Pass 2 representative merge
                    clusters = [
                        {
                            "ten_chuan": "Bệnh đạo ôn",
                            "member_names": ["Bệnh cháy lá", "Đạo ôn"],
                            "canonical_unit": "",
                            "scale_type": "nominal",
                        }
                    ]
                else:
                    clusters = [
                        {
                            "ten_chuan": nm,
                            "member_names": [nm],
                            "canonical_unit": "",
                            "scale_type": "nominal",
                        }
                        for nm in names
                    ]
                return json.dumps({"clusters": clusters}, ensure_ascii=False), 10, 10, self.model_name

            # Crop batches & Pass 2 crop merge
            by_ten = {c["ten"]: c["candidate_key"] for c in obj}
            clusters = []
            if "Bắp" in by_ten and "Ngô" in by_ten:
                clusters.append({
                    "canonical_ten": "Ngô",
                    "member_keys": [by_ten["Bắp"], by_ten["Ngô"]],
                    "cach_goi": ["Bắp"],
                    "rationale": "Đồng nghĩa khác batch",
                })
            if "Mận Roi" in by_ten and "Mận Bắc" in by_ten:
                clusters.append({
                    "canonical_ten": "Mận",
                    "member_keys": [by_ten["Mận Roi"], by_ten["Mận Bắc"]],
                    "cach_goi": ["Mận Roi", "Mận Bắc"],
                    "rationale": "Thử gộp khác họ ở Pass 2 để kiểm chứng barrier",
                })
            return json.dumps({"clusters": clusters}, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=CrossBatchPort(), cache_path=tmp_path / "cross_batch.sqlite")
    cmap = canon.canonicalize_concepts(
        "SauBenh",
        [
            {"name": "Bệnh cháy lá"},
            {"name": "Bệnh rầy nâu"},
            {"name": "Đạo ôn"},
            {"name": "Sâu đục thân"},
        ],
        batch_size=2,
    )
    assert cmap[("SauBenh", "bệnh cháy lá")]["ten_chuan"] == "Bệnh đạo ôn"
    assert cmap[("SauBenh", "đạo ôn")]["ten_chuan"] == "Bệnh đạo ôn"
    assert "Bệnh cháy lá" in cmap[("SauBenh", "đạo ôn")]["cach_goi"]

    crops_res, crop_warnings = canon.canonicalize_crops(
        [
            {"candidate_key": "c1", "ten": "Bắp", "ho": "Poaceae"},
            {"candidate_key": "c2", "ten": "Cà chua", "ho": "Solanaceae"},
            {"candidate_key": "c3", "ten": "Mận Bắc", "ho": "Rosaceae"},
            {"candidate_key": "c4", "ten": "Mận Roi", "ho": "Myrtaceae"},
            {"candidate_key": "c5", "ten": "Ngô", "ho": "Poaceae"},
        ],
        batch_size=2,
    )
    canon.close()
    assert any(cl.canonical_ten == "Ngô" and set(cl.member_keys) == {"c1", "c5"} for cl in crops_res.clusters)
    assert not any("Mận" in cl.canonical_ten for cl in crops_res.clusters)
    assert any(w["code"] == "AI_MERGE_BLOCKED_BY_FAMILY_BARRIER" for w in crop_warnings)


def test_ai_canonicalizer_resolver_auditor_critique_loop_and_family_barrier(tmp_path: Path):
    calls = 0

    class AuditorLoopPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            nonlocal calls
            calls += 1
            obj = json.loads(prompt)
            if "Adversarial Resolver Auditor" in system_prompt:
                if "proposed_clusters" in obj and obj["proposed_clusters"] and (
                    len(obj["proposed_clusters"][0].get("member_keys", [])) == 1
                    or obj["proposed_clusters"][0].get("ten_chuan") == "Độ cao cây"
                ):
                    return json.dumps({
                        "verdict": "NEEDS_REVISION",
                        "missed_merges": ["Gộp cặp đồng nghĩa bị sót"],
                        "false_merges": [],
                        "fixes": ["Chuẩn hóa tên và đơn vị"],
                    }, ensure_ascii=False), 20, 20, self.model_name
                return json.dumps({"verdict": "PASS"}, ensure_ascii=False), 10, 10, self.model_name

            if "audit_feedback" in obj and "candidates" in obj:
                return json.dumps({
                    "clusters": [
                        {
                            "canonical_ten": "Ngô",
                            "member_keys": ["k1", "k2"],
                            "cach_goi": ["Bắp"],
                            "rationale": "Đã gộp theo phản biện Auditor",
                        },
                        {
                            "canonical_ten": "Mận (bị barrier chặn)",
                            "member_keys": ["h1", "h2"],
                            "cach_goi": ["Mận Roi", "Mận Bắc"],
                            "rationale": "Thử gộp khác họ để kiểm tra rào chắn",
                        },
                    ]
                }, ensure_ascii=False), 20, 20, self.model_name

            if "audit_feedback" in obj and "sub_label" in obj:
                return json.dumps({
                    "clusters": [
                        {
                            "ten_chuan": "Chiều cao cây",
                            "member_names": ["Độ cao cây", "Chiều cao thân"],
                            "canonical_unit": "cm",
                            "scale_type": "ratio",
                        }
                    ]
                }, ensure_ascii=False), 20, 20, self.model_name

            if "candidates" in obj or isinstance(obj, list):
                return json.dumps({
                    "clusters": [{"canonical_ten": "Ngô", "member_keys": ["k1"], "cach_goi": []}]
                }, ensure_ascii=False), 10, 10, self.model_name

            return json.dumps({
                "clusters": [
                    {"ten_chuan": "Độ cao cây", "member_names": ["Độ cao cây"], "canonical_unit": "", "scale_type": "nominal"},
                    {"ten_chuan": "Chiều cao thân", "member_names": ["Chiều cao thân"], "canonical_unit": "cm", "scale_type": "ratio"},
                ]
            }, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=AuditorLoopPort(), cache_path=tmp_path / "auditor.sqlite", max_critique_rounds=2)
    crops_res, warnings = canon.canonicalize_crops([
        {"candidate_key": "k1", "ten": "Ngô", "ho": "Poaceae"},
        {"candidate_key": "k2", "ten": "Bắp", "ho": "Poaceae"},
        {"candidate_key": "h1", "ten": "Mận Roi", "ho": "Myrtaceae"},
        {"candidate_key": "h2", "ten": "Mận Bắc", "ho": "Rosaceae"},
    ])
    assert {key for cl in crops_res.clusters for key in cl.member_keys} == {"k1", "k2", "h1", "h2"}
    assert all(not ({"h1", "h2"} <= set(cl.member_keys)) for cl in crops_res.clusters)
    assert any(w["code"] == "AI_MERGE_BLOCKED_BY_FAMILY_BARRIER" for w in warnings)

    cmap = canon.canonicalize_concepts("TinhTrang", [{"name": "Độ cao cây"}, {"name": "Chiều cao thân"}])
    assert cmap[("TinhTrang", "độ cao cây")]["ten_chuan"] == "Chiều cao cây"
    assert cmap[("TinhTrang", "chiều cao thân")]["canonical_unit"] == "cm"

    before = calls
    canon.canonicalize_crops([
        {"candidate_key": "k1", "ten": "Ngô", "ho": "Poaceae"},
        {"candidate_key": "k2", "ten": "Bắp", "ho": "Poaceae"},
        {"candidate_key": "h1", "ten": "Mận Roi", "ho": "Myrtaceae"},
        {"candidate_key": "h2", "ten": "Mận Bắc", "ho": "Rosaceae"},
    ])
    assert calls == before
    canon.close()


def test_ai_canonicalizer_json_repair_and_deterministic_si_unit_inference(tmp_path: Path):
    # 1) F-20: AiCanonicalizer tự repair 1 lần nếu JSON lần đầu bị cắt cụt / lỗi ValidationError
    class RepairPort:
        model_name = "gemini-4-hydrogen-medium"
        calls = 0

        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, **kwargs):
            self.calls += 1
            if repair_context is None:
                return "{broken json", 10, 5, self.model_name
            return json.dumps({
                "clusters": [{"ten_chuan": "Năng suất", "member_names": ["Năng suất"], "canonical_unit": "tấn/ha", "scale_type": "ratio"}]
            }, ensure_ascii=False), 20, 20, self.model_name

    rp = RepairPort()
    canon = AiCanonicalizer(transport=rp, cache_path=tmp_path / "repair_ai.sqlite")
    cmap = canon.canonicalize_concepts("TinhTrang", [{"name": "Năng suất"}])
    canon.close()
    assert rp.calls == 2
    assert cmap[("TinhTrang", "năng suất")]["ten_chuan"] == "Năng suất"

    # 2) F-21: EdcCanonicalizer tự suy luận đơn vị chuẩn SI từ unit_raw (trừ sào/công vẫn unconverted)
    edc = EdcCanonicalizer()
    u_ta = EdcCanonicalizer.infer_canonical_unit_from_raw("tạ/ha")
    u_mm = EdcCanonicalizer.infer_canonical_unit_from_raw("mm")
    u_sao = EdcCanonicalizer.infer_canonical_unit_from_raw("sào")
    assert u_ta == "tấn/ha" and u_mm == "cm" and u_sao == ""

    tk, tp = edc.canonicalize_trait("Năng suất", "yield_quality", unit_hint=u_ta)
    cmin, cmax, st = EdcCanonicalizer.convert_to_canonical_unit(60.0, 70.0, "tạ/ha", tp["canonical_unit"])
    assert tk == "trait:nang_suat" and (cmin, cmax, st) == (6.0, 7.0, "canonical")


def test_semantic_merge_barriers_and_tightened_clause_filter(tmp_path: Path):
    from wikicrop_kg.canonicalize.edc_canonicalizer import is_valid_concept_phrase

    class OverMergePort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            sub = obj.get("sub_label")
            if sub == "BoPhanCay":
                return json.dumps({
                    "clusters": [
                        {"ten_chuan": "Hoa bưởi", "member_names": ["Hoa", "Hoa bưởi"]},
                        {"ten_chuan": "Quả", "member_names": ["Quả", "Trái"]},
                        {"ten_chuan": "Quả bưởi", "member_names": ["Quả bưởi", "trái bưởi"]},
                    ]
                }, ensure_ascii=False), 20, 20, self.model_name
            if sub == "DiaDanh":
                return json.dumps({
                    "clusters": [
                        {
                            "ten_chuan": "Bến Tre",
                            "member_names": [
                                "Bến Tre",
                                "tỉnh Bến Tre",
                                "Bến Tre, Việt Nam",
                                "xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre",
                            ],
                        }
                    ]
                }, ensure_ascii=False), 20, 20, self.model_name
            if sub == "SanPhamVatTu":
                return json.dumps({
                    "clusters": [
                        {"ten_chuan": "bột ngô", "member_names": ["ngô", "bột ngô"]},
                        {"ten_chuan": "túi bao trái chuyên dùng", "member_names": ["túi bao trái chuyên dùng", "Lưới nhựa 49 lỗ.cm-2"]},
                        {"ten_chuan": "Aliette", "member_names": ["Aliette", "Alliette"]},
                        {"ten_chuan": "Virtako 40WG", "member_names": ["Virtako 40 WG", "Virtako 40WG"]},
                    ]
                }, ensure_ascii=False), 20, 20, self.model_name
            return json.dumps({"clusters": []}, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=OverMergePort(), cache_path=tmp_path / "barrier.sqlite")

    # 1) BoPhanCay: chặn Hoa <-> Hoa bưởi, giữ nguyên Quả <-> Trái và Quả bưởi <-> trái bưởi
    bpc = canon.canonicalize_concepts(
        "BoPhanCay",
        [{"name": "Hoa"}, {"name": "Hoa bưởi"}, {"name": "Quả"}, {"name": "Trái"}, {"name": "Quả bưởi"}, {"name": "trái bưởi"}],
        known_crop_names={"bưởi"},
    )
    assert bpc[("BoPhanCay", "hoa")]["ten_chuan"] == "Hoa"
    assert bpc[("BoPhanCay", "hoa bưởi")]["ten_chuan"] == "Hoa bưởi"
    assert bpc[("BoPhanCay", "trái")]["ten_chuan"] == "Quả"
    assert bpc[("BoPhanCay", "trái bưởi")]["ten_chuan"] == "Quả bưởi"
    assert any(w["code"] == "AI_MERGE_BLOCKED_GENERIC_VS_CROP_SPECIFIC" for w in canon.last_barrier_warnings)

    # 2) DiaDanh: chặn xã <-> tỉnh, giữ Bến Tre <-> tỉnh Bến Tre <-> Bến Tre, Việt Nam
    dd = canon.canonicalize_concepts(
        "DiaDanh",
        [{"name": "Bến Tre"}, {"name": "tỉnh Bến Tre"}, {"name": "Bến Tre, Việt Nam"}, {"name": "xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre"}],
    )
    assert dd[("DiaDanh", "tỉnh bến tre")]["ten_chuan"] == "Bến Tre"
    assert dd[("DiaDanh", "bến tre, việt nam")]["ten_chuan"] == "Bến Tre"
    assert dd[("DiaDanh", "xã phước mỹ trung, huyện mỏ cày bắc, tỉnh bến tre")]["ten_chuan"] == "xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre"
    assert any(w["code"] == "AI_MERGE_BLOCKED_ADMIN_LEVEL_MISMATCH" for w in canon.last_barrier_warnings)

    # 3) SanPhamVatTu: chặn bột ngô <-> ngô và 49 lỗ.cm-2 <-> túi bao trái, giữ Aliette <-> Alliette & Virtako
    sp = canon.canonicalize_concepts(
        "SanPhamVatTu",
        [{"name": "ngô"}, {"name": "bột ngô"}, {"name": "túi bao trái chuyên dùng"}, {"name": "Lưới nhựa 49 lỗ.cm-2"}, {"name": "Aliette"}, {"name": "Alliette"}, {"name": "Virtako 40 WG"}, {"name": "Virtako 40WG"}],
    )
    assert sp[("SanPhamVatTu", "ngô")]["ten_chuan"] == "ngô"
    assert sp[("SanPhamVatTu", "bột ngô")]["ten_chuan"] == "bột ngô"
    assert sp[("SanPhamVatTu", "lưới nhựa 49 lỗ.cm-2")]["ten_chuan"] == "Lưới nhựa 49 lỗ.cm-2"
    assert sp[("SanPhamVatTu", "alliette")]["ten_chuan"] == "Aliette"
    assert sp[("SanPhamVatTu", "virtako 40 wg")]["ten_chuan"] == "Virtako 40WG"
    assert any(w["code"] == "AI_MERGE_BLOCKED_FORM_OR_SPEC_MISMATCH" for w in canon.last_barrier_warnings)
    canon.close()

    # 4) Clause & non-concept filters
    assert is_valid_concept_phrase("GiaiDoanSinhTruong", "con cái") is False
    assert is_valid_concept_phrase("GiaiDoanSinhTruong", "con đực") is False
    assert is_valid_concept_phrase("GiaiDoanSinhTruong", "sau khi thu hoạch") is True
    assert is_valid_concept_phrase("DieuKienMoiTruong", "sau khi bón phân") is False
    assert is_valid_concept_phrase("DieuKienMoiTruong", "trước khi phun dầu khoáng") is False
    assert is_valid_concept_phrase("DieuKienMoiTruong", "xuất khẩu") is False
    assert is_valid_concept_phrase("DieuKienMoiTruong", "khô hạn") is True


def test_stage2_alias_sanitization_and_cross_batch_overlap_collapse(tmp_path: Path):
    # 1) EdcCanonicalizer không đổ ngược extra_aliases bẩn từ Stage 2 khi có ai_entry, và tự lọc khi rule-only
    edc_rule = EdcCanonicalizer(known_crop_names={"bưởi"})
    k_hb = edc_rule.canonicalize_domain_concept("BoPhanCay", "hoa bưởi", extra_aliases=["Hoa", "Hoa bưởi"])
    k_bt = edc_rule.canonicalize_domain_concept(
        "DiaDanh",
        "Bến Tre",
        extra_aliases=["tỉnh Bến Tre", "xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre"],
    )
    k_bn = edc_rule.canonicalize_domain_concept("SanPhamVatTu", "bột ngô", extra_aliases=["ngô"])
    assert "Hoa" not in edc_rule.concepts[k_hb].aliases
    assert "xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre" not in edc_rule.concepts[k_bt].aliases
    assert "tỉnh Bến Tre" in edc_rule.concepts[k_bt].aliases
    assert "ngô" not in edc_rule.concepts[k_bn].aliases

    edc_ai = EdcCanonicalizer(
        ai_concept_map={
            ("BoPhanCay", "hoa bưởi"): {"ten_chuan": "hoa bưởi", "cach_goi": [], "canonical_unit": "", "scale_type": "nominal"},
            ("DiaDanh", "bến tre"): {"ten_chuan": "Bến Tre", "cach_goi": ["tỉnh Bến Tre"], "canonical_unit": "", "scale_type": "nominal"},
        },
        known_crop_names={"bưởi"},
    )
    k_hb_ai = edc_ai.canonicalize_domain_concept("BoPhanCay", "hoa bưởi", extra_aliases=["Hoa"])
    k_bt_ai = edc_ai.canonicalize_domain_concept(
        "DiaDanh",
        "Bến Tre",
        extra_aliases=["xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre"],
    )
    assert "Hoa" not in edc_ai.concepts[k_hb_ai].aliases
    assert "xã Phước Mỹ Trung, huyện Mỏ Cày Bắc, tỉnh Bến Tre" not in edc_ai.concepts[k_bt_ai].aliases

    # 2) AiCanonicalizer tự sụp các cụm chồng lấn từ nhiều lô khác nhau (Bệnh đạo ôn <-> đạo ôn, N <-> đạm)
    class CrossBatchOverlapPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            sub = obj.get("sub_label")
            items = obj.get("items", [])
            names = {it["name"] for it in items}
            if sub == "SauBenh":
                clusters = []
                if "Bệnh đạo ôn" in names:
                    clusters.append({"ten_chuan": "Bệnh đạo ôn", "member_names": ["Bệnh đạo ôn", "đạo ôn"]})
                if "đạo ôn" in names:
                    clusters.append({"ten_chuan": "đạo ôn", "member_names": ["đạo ôn", "bệnh đạo ôn"]})
                return json.dumps({"clusters": clusters}, ensure_ascii=False), 10, 10, self.model_name
            if sub == "HoatChatDuongChat":
                clusters = []
                if "N" in names:
                    clusters.append({"ten_chuan": "N", "member_names": ["N", "đạm"]})
                if "đạm" in names:
                    clusters.append({"ten_chuan": "đạm", "member_names": ["đạm", "N"]})
                return json.dumps({"clusters": clusters}, ensure_ascii=False), 10, 10, self.model_name
            return json.dumps({"clusters": [{"ten_chuan": it["name"], "member_names": [it["name"]]} for it in items]}, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=CrossBatchOverlapPort(), cache_path=tmp_path / "overlap.sqlite")
    sb_map = canon.canonicalize_concepts(
        "SauBenh",
        [{"name": "Bệnh đạo ôn", "aliases": ["đạo ôn"]}, {"name": "đạo ôn", "aliases": ["bệnh đạo ôn"]}],
        batch_size=1,
    )
    assert sb_map[("SauBenh", "bệnh đạo ôn")]["ten_chuan"] == "Bệnh đạo ôn"
    assert sb_map[("SauBenh", "đạo ôn")]["ten_chuan"] == "Bệnh đạo ôn"

    hc_map = canon.canonicalize_concepts(
        "HoatChatDuongChat",
        [{"name": "N", "aliases": ["đạm"]}, {"name": "đạm", "aliases": ["N"]}],
        batch_size=1,
    )
    assert hc_map[("HoatChatDuongChat", "n")] is hc_map[("HoatChatDuongChat", "đạm")]
    canon.close()


def test_pass2_sparse_merge_only_cross_letter_and_barriers(tmp_path: Path):
    seen_merge_sizes: list[int] = []

    class SparseMergePort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            items = obj.get("items", [])
            if "Cross-Batch Semantic Equivalence Merger" in system_prompt:
                seen_merge_sizes.append(len(items))
                # Chỉ trả về đúng cụm gộp >= 2 phần tử, bỏ qua các singleton còn lại
                return json.dumps({
                    "clusters": [
                        {
                            "ten_chuan": "Hàm lượng chất khô",
                            "member_names": ["Hàm lượng chất khô", "Độ Brix"],
                            "canonical_unit": "%",
                            "scale_type": "ratio",
                        }
                    ]
                }, ensure_ascii=False), 10, 10, self.model_name
            return json.dumps({
                "clusters": [
                    {"ten_chuan": it["name"], "member_names": [it["name"]], "canonical_unit": "", "scale_type": "nominal"}
                    for it in items
                ]
            }, ensure_ascii=False), 10, 10, self.model_name

    # Tạo 30 items (> batch_size=25 -> Pass 2 sparse merge với merge_batch_size=180 gửi tất cả trong 1 call)
    items = [{"name": f"Chỉ tiêu phụ {i:02d}"} for i in range(28)] + [
        {"name": "Hàm lượng chất khô"},
        {"name": "Độ Brix"},
    ]
    canon = AiCanonicalizer(transport=SparseMergePort(), cache_path=tmp_path / "sparse_merge.sqlite")
    tmap = canon.canonicalize_concepts("TinhTrang", items, batch_size=25)
    canon.close()

    assert seen_merge_sizes == [30]
    assert tmap[("TinhTrang", "độ brix")]["ten_chuan"] == "Hàm lượng chất khô"
    assert tmap[("TinhTrang", "hàm lượng chất khô")]["ten_chuan"] == "Hàm lượng chất khô"
    assert tmap[("TinhTrang", "chỉ tiêu phụ 00")]["ten_chuan"] == "Chỉ tiêu phụ 00"


def test_extended_si_unit_conversions_and_meta_parens_cleanup():
    from wikicrop_kg.canonicalize.ai_canonicalizer import _strip_llm_meta_parens

    assert EdcCanonicalizer.convert_to_canonical_unit(1.3, 1.3, "kg", "g") == (1300.0, 1300.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(28.0, 29.0, "tuần", "ngày") == (196.0, 203.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(23.0, 29.0, "độ C", "°C") == (23.0, 29.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(10.0, 12.0, "%", "°Brix") == (10.0, 12.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(43.0, 43.0, "calo", "kcal") == (43.0, 43.0, "canonical")
    # Đơn vị mật độ theo cây / vùng miền vẫn giữ unconverted
    assert EdcCanonicalizer.convert_to_canonical_unit(120.0, 150.0, "kg/cây/năm", "tấn/ha")[2] == "unconverted"
    assert EdcCanonicalizer.convert_to_canonical_unit(200.0, 200.0, "sào", "tấn/ha")[2] == "unconverted"

    assert _strip_llm_meta_parens("giai đoạn nhỏ (chưa rõ đối tượng)") == "giai đoạn nhỏ"
    assert _strip_llm_meta_parens("NPK (16-16-8)") == "NPK (16-16-8)"



def test_npk_formulation_barriers_and_critique_completeness(tmp_path: Path, monkeypatch):
    for names in (["NPK 16-16-8", "NPK 20-20-15"], ["Thuốc A 25WG", "Thuốc A 50SC"]):
        split, warnings = _enforce_concept_merge_barriers(
            "SanPhamVatTu", [ConceptCluster(ten_chuan=names[0], member_names=names)]
        )
        assert len(split) == 2
        assert {m for cluster in split for m in cluster.member_names} == set(names)
        assert any(w["code"] == "AI_MERGE_BLOCKED_FORM_OR_SPEC_MISMATCH" for w in warnings)

    canon = AiCanonicalizer(max_critique_rounds=1, cache_path=tmp_path / "critique.sqlite")
    candidates = [
        {"candidate_key": "a", "ten": "A", "ho": "FamA"},
        {"candidate_key": "b", "ten": "B", "ho": "FamB"},
    ]
    monkeypatch.setattr(canon, "_call_cached", lambda task, *_args, **_kwargs: (
        (ResolverAuditResult(verdict="NEEDS_REVISION", false_merges=["mixed"]), None)
        if task == "crop_resolver_audit" else
        (CropCanonicalizationResult(clusters=[CropCluster(canonical_ten="mixed", member_keys=["a", "b"])]), None)
    ))
    crops, _ = canon._critique_crop_clusters(candidates, {c["candidate_key"]: c for c in candidates},
        [CropCluster(canonical_ten="initial", member_keys=["a", "b"])], [])
    assert {key for cluster in crops for key in cluster.member_keys} == {"a", "b"}
    assert all(len({candidates[0 if key == "a" else 1]["ho"] for key in cluster.member_keys}) == 1 for cluster in crops)

    def concept_call(task, *_args, **_kwargs):
        if task == "concept_Test_audit":
            return ResolverAuditResult(verdict="NEEDS_REVISION", fixes=["revise"]), None
        return ConceptCanonicalizationResult(clusters=[ConceptCluster(ten_chuan="kept", member_names=["kept"]) ]), None
    monkeypatch.setattr(canon, "_call_cached", concept_call)
    preserved = canon._critique_concept_clusters("Test", [
        ConceptCluster(ten_chuan="kept", member_names=["kept"]),
        ConceptCluster(ten_chuan="omitted", member_names=["omitted"]),
    ])
    assert {name for cluster in preserved for name in cluster.member_names} == {"kept", "omitted"}
    canon.close()


def test_f10_f16_regressions(tmp_path: Path):
    from wikicrop_kg.canonicalize.ai_canonicalizer import (
        _dia_danh_admin_level,
        _extract_crop_refs,
    )
    from wikicrop_kg.canonicalize.taxonomy_guard import _infer_parent_crop_name

    class InvalidOnce(Exception):
        code = "AGY_INVALID_RESPONSE"

    class RetryPort:
        model_name = "test-model"
        calls = 0
        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise InvalidOnce("truncated")
            return json.dumps({"clusters": [{"ten_chuan": "N", "member_names": ["N"]}]}, ensure_ascii=False), 1, 1, self.model_name

    port = RetryPort()
    ai = AiCanonicalizer(transport=port, cache_path=tmp_path / "invalid_once.sqlite")
    ai.canonicalize_concepts("HoatChatDuongChat", [{"name": "N"}])
    ai.close()
    assert port.calls == 2
    assert _dia_danh_admin_level("Nh\u1eadt B\u1ea3n") == 1
    assert _dia_danh_admin_level("th\u00e0nh ph\u1ed1 H\u00e0 N\u1ed9i") == 1
    assert _extract_crop_refs("h\u01b0\u01a1ng th\u01a1m", ["h\u01b0\u01a1ng"]) == ()

    inferred, explicit = _infer_parent_crop_name(
        "Khoai lang", {"resolved_links": ["Khoai"], "infobox_type": "InfoCropPlant"},
        known_crop_titles=["Khoai", "Khoai lang"],
    )
    assert inferred == "Khoai lang" and explicit is True
    candidates = detect_duplicate_page_candidates([
        {"page_id": 1, "title": "D\u1eeba", "infobox": {"Ho": ""}},
        {"page_id": 2, "title": "D\u1ee9a", "infobox": {"Ho": ""}},
    ])
    assert not any(c.get("tier") == "tier2_clustered" for c in candidates)

    long = validate_observation_physics_and_units({"raw_value": "5000", "gia_tri_min": 5000, "unit_raw": "ng\u00e0y"}, "ng\u00e0y")
    assert not any(f["code"] == "PHYSICS_OUTLIER" for f in long["findings"])
    non_temp = validate_observation_physics_and_units({"raw_value": "20 C", "gia_tri_min": 20, "unit_raw": ""}, "cm")
    assert non_temp["ocr_temp_suspect"] is False
    qualitative = mark_parallel_conflicts([
        {"subject_key": "s", "trait_key": "t", "raw_value": "xanh", "stage_name": "non", "condition_names": []},
        {"subject_key": "s", "trait_key": "t", "raw_value": "m\u00e0u xanh", "stage_name": "non", "condition_names": []},
    ])
    assert not any(o["conflict_flag"] for o in qualitative)

    allow, findings = check_pesticide_safety({
        "target_pest_names": ["s\u00e2u b\u1ec7nh"], "product_names": ["thu\u1ed1c tr\u1eeb s\u00e2u"],
    })
    assert allow is False and findings[0]["generic_untargeted"] is True


def test_readiness_ocr_temp_plausible_duplicate_guards_and_critique_split_fixes(tmp_path: Path):
    import json

    # 1) Gate 2 không báo nhầm nhiệt độ nông học hợp lệ ("23-29o C", "20 C", "30 C") nhưng vẫn bắt "-50C", "130 C", "160C- 200C"
    for valid_raw in ("23-29o C", "20 C", "30 C", "0 C"):
        res_ok = validate_observation_physics_and_units(
            {"raw_value": valid_raw, "gia_tri_min": None, "gia_tri_max": None, "unit_raw": "", "trait_name": "Nhiệt độ"},
            "°C",
        )
        assert not any(f["code"] == "OCR_TEMPERATURE_ARTIFACT" for f in res_ok["findings"])
    for bad_raw in ("-50C", "130 C", "160C- 200C"):
        res_bad = validate_observation_physics_and_units(
            {"raw_value": bad_raw, "gia_tri_min": None, "gia_tri_max": None, "unit_raw": "", "trait_name": "Nhiệt độ"},
            "°C",
        )
        assert any(f["code"] == "OCR_TEMPERATURE_ARTIFACT" for f in res_bad["findings"])

    # 2) duplicate_detector bỏ qua dưa hấu/dừa, cây mẹ vs giống con, mã giống KT1 vs KT10; giữ Lạc/Đậu phộng và Chuối tá quạ
    dups = detect_duplicate_page_candidates([
        {"page_id": 1, "title": "Danh sách giống dưa hấu", "infobox": {"Ho": ""}},
        {"page_id": 2, "title": "Danh sách giống dừa", "infobox": {"Ho": ""}},
        {"page_id": 3, "title": "Khoai lang", "infobox": {"Ho": "Convolvulaceae"}},
        {"page_id": 4, "title": "Khoai lang KB1", "infobox": {"Ho": "Convolvulaceae"}},
        {"page_id": 5, "title": "Khoai tây KT1", "infobox": {"Ho": "Solanaceae"}},
        {"page_id": 6, "title": "Khoai tây KT10", "infobox": {"Ho": "Solanaceae"}},
        {"page_id": 7, "title": "Lạc", "infobox": {"Ho": "Fabaceae"}},
        {"page_id": 8, "title": "Lạc/Đậu phộng", "infobox": {"Ho": "Fabaceae"}},
        {"page_id": 9, "title": "Chuối tá quạ", "infobox": {"Ho": "Musaceae"}},
        {"page_id": 10, "title": "Chuối tạ quạ", "infobox": {"Ho": "Musaceae"}},
    ])
    pairs = {(c["page_a"]["title"], c["page_b"]["title"]) for c in dups}
    assert ("Lạc", "Lạc/Đậu phộng") in pairs
    assert ("Chuối tá quạ", "Chuối tạ quạ") in pairs
    assert ("Danh sách giống dưa hấu", "Danh sách giống dừa") not in pairs
    assert ("Khoai lang", "Khoai lang KB1") not in pairs
    assert ("Khoai tây KT1", "Khoai tây KT10") not in pairs

    # 3) Sửa lỗi rò alias khi tách họ & va chạm slug mất dấu mặn/mận
    class CollisionPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            if "proposed_clusters" in obj and "clusters" in str(schema) and "canonical_ten" in str(schema):
                return json.dumps({
                    "clusters": [
                        {"canonical_ten": "Chung", "member_keys": ["k1", "k2"], "cach_goi": ["Tên A", "Tên B"], "rationale": "x"}
                    ]
                }, ensure_ascii=False), 10, 10, self.model_name
            if "proposed_clusters" in obj and "verdict" in schema.get("properties", {}):
                return json.dumps({
                    "verdict": "NEEDS_REVISION",
                    "false_merges": ["x"],
                    "missed_merges": [],
                    "fixes": [],
                }, ensure_ascii=False), 10, 10, self.model_name
            if "items" in obj:
                return json.dumps({
                    "clusters": [
                        {"ten_chuan": "Nước mặn", "member_names": ["Nước mặn"], "canonical_unit": "", "scale_type": "nominal"},
                        {"ten_chuan": "Nước mận", "member_names": ["Nước mận"], "canonical_unit": "", "scale_type": "nominal"},
                    ]
                }, ensure_ascii=False), 10, 10, self.model_name
            return json.dumps({"clusters": []}, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=CollisionPort(), cache_path=tmp_path / "split_fix.sqlite", max_critique_rounds=1)
    by_key = {
        "k1": {"candidate_key": "k1", "ten": "Tên A", "observed_aliases": ["Tên A"], "ho": "Rosaceae"},
        "k2": {"candidate_key": "k2", "ten": "Tên B", "observed_aliases": ["Tên B"], "ho": "Myrtaceae"},
    }
    split_cls, _w = canon._critique_crop_clusters(
        list(by_key.values()),
        by_key,
        [CropCluster(canonical_ten="Chung", member_keys=["k1", "k2"], cach_goi=["Tên A", "Tên B"])],
        [],
    )
    assert len(split_cls) == 2
    assert "Tên B" not in split_cls[0].cach_goi and "Tên A" not in split_cls[1].cach_goi

    cmap = canon.canonicalize_concepts("DieuKienMoiTruong", [{"name": "Nước mặn"}, {"name": "Nước mận"}])
    canon.close()
    assert cmap[("DieuKienMoiTruong", "nước mặn")]["ten_chuan"] == "Nước mặn"
    assert cmap[("DieuKienMoiTruong", "nước mận")]["ten_chuan"] == "Nước mận"
    assert ("DieuKienMoiTruong", "nuoc_man") not in cmap


def test_soft_concept_phrase_filter_and_gate2_numeric_bounds_and_22_relations():
    from wikicrop_kg.canonicalize.edc_canonicalizer import is_valid_concept_phrase
    from wikicrop_kg.extract.schemas import ExtractedDirectRelation, ExtractedEntity

    # 1) Soft concept phrase filter: allow valid 6-word agronomic phrase, block clauses/schedules/comma-lists
    assert is_valid_concept_phrase("DieuKienMoiTruong", "đất phù sa ven sông thoát nước") is True
    assert is_valid_concept_phrase("DieuKienMoiTruong", "nếu cây được trồng từ hạt") is False
    assert is_valid_concept_phrase("DieuKienMoiTruong", "đất phèn, đất mặn") is False
    assert is_valid_concept_phrase("GiaiDoanSinhTruong", "từ năm thứ 3 trở đi") is False
    assert is_valid_concept_phrase("GiaiDoanSinhTruong", "2 tuần sau trồng") is False
    assert is_valid_concept_phrase("GiaiDoanSinhTruong", "một câu điều kiện kéo dài rất nhiều từ vượt quá giới hạn") is False

    # 2) Gate 2 automatic numeric bound extraction, open lower-bound repair, and widened perennial/insect bounds
    r1 = validate_observation_physics_and_units(
        {"raw_value": "74-80", "gia_tri_min": None, "gia_tri_max": None, "unit_raw": "ngày", "trait_name": "Thời gian sinh trưởng"},
        "ngày",
    )
    assert r1["canonical_min"] == 74.0 and r1["canonical_max"] == 80.0

    r2 = validate_observation_physics_and_units(
        {"raw_value": "từ 4,8 trở lên", "gia_tri_min": None, "gia_tri_max": None, "unit_raw": "", "trait_name": "pH đất"},
        "pH",
    )
    assert r2["canonical_min"] == 4.8 and r2["canonical_max"] is None

    r3 = validate_observation_physics_and_units(
        {"raw_value": "dưới 600", "gia_tri_min": None, "gia_tri_max": None, "unit_raw": "m", "trait_name": "Cao độ"},
        "cm",
    )
    assert r3["canonical_min"] is None and r3["canonical_max"] == 60000.0

    r4 = validate_observation_physics_and_units(
        {"raw_value": "khoảng 50 cm trở lên", "gia_tri_min": 0.0, "gia_tri_max": 50.0, "unit_raw": "cm", "trait_name": "Độ sâu tầng đất"},
        "cm",
    )
    assert r4["canonical_min"] == 50.0 and r4["canonical_max"] is None

    r5 = validate_observation_physics_and_units(
        {"raw_value": "20 năm", "gia_tri_min": 20.0, "gia_tri_max": 20.0, "unit_raw": "năm", "trait_name": "Chu kỳ khai thác"},
        "ngày",
    )
    assert not any(f["code"] == "PHYSICS_OUTLIER" for f in r5["findings"])

    r6 = validate_observation_physics_and_units(
        {"raw_value": "0,02-0,03 mm", "gia_tri_min": 0.02, "gia_tri_max": 0.03, "unit_raw": "mm", "trait_name": "Kích thước trứng"},
        "cm",
    )
    assert not any(f["code"] == "PHYSICS_OUTLIER" for f in r6["findings"])

    # 3) Entity alias dedup (case-only duplicates & self duplicates removed)
    ent = ExtractedEntity(
        local_id="e1",
        sub_label="GiongCay",
        ten="Bưởi Năm Roi",
        aliases=["bưởi Năm roi", "Bưởi không hạt", "bưởi không hạt", ""],
        evidence=[{"chunk_id": "u:1:0000", "quote": "Bưởi Năm Roi"}],
    )
    assert ent.aliases == ["Bưởi không hạt"]

    # 4) Legacy relation normalization to 22 canonical DirectRelationTypes
    ev = [{"chunk_id": "u:1:0000", "quote": "test"}]
    dr_gh = ExtractedDirectRelation(local_id="r1", rel_type="GAY_HAI_TREN", source_local_id="pest", target_local_id="crop", evidence=ev)
    assert dr_gh.rel_type == "BI_HAI_BOI" and dr_gh.source_local_id == "crop" and dr_gh.target_local_id == "pest"

    dr_tt = ExtractedDirectRelation(local_id="r2", rel_type="TRUC_THUOC", source_local_id="var", target_local_id="crop", evidence=ev)
    assert dr_tt.rel_type == "BAO_GOM" and dr_tt.source_local_id == "crop" and dr_tt.target_local_id == "var"

    dr_cc = ExtractedDirectRelation(local_id="r3", rel_type="CHONG_CHIU", source_local_id="crop", target_local_id="pest", evidence=ev)
    assert dr_cc.rel_type == "KHANG" and "chống chịu" in dr_cc.qualifier_text.lower()

    dr_nh = ExtractedDirectRelation(local_id="r4", rel_type="NHIEM", source_local_id="crop", target_local_id="pest", evidence=ev)
    assert dr_nh.rel_type == "BI_HAI_BOI" and "nhiễm" in dr_nh.qualifier_text.lower()

    dr_cd = ExtractedDirectRelation(local_id="r5", rel_type="CHIU_DUOC", source_local_id="crop", target_local_id="env", evidence=ev)
    assert dr_cd.rel_type == "THICH_HOP_VOI" and "chịu được" in dr_cd.qualifier_text.lower()

    for old_lin, kw in (("TIEN_HOA_TU", "tiến hóa"), ("LAI_TAO_TU", "lai tạo"), ("CHON_LOC_TU", "chọn lọc")):
        dr_lin = ExtractedDirectRelation(local_id="r6", rel_type=old_lin, source_local_id="v", target_local_id="p", evidence=ev)
        assert dr_lin.rel_type == "CO_NGUON_GOC_TU" and kw in dr_lin.qualifier_text.lower()


def test_ai_non_crop_reclassification_only_accepts_unclassified_extracted(tmp_path: Path):
    import json

    class NonCropPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            out = {
                "clusters": [],
                "non_crop_candidates": [
                    {"candidate_key": "crop:vu_dong:extracted", "suggested_label": "DieuKienMoiTruong", "reason": "mùa vụ"},
                    {"candidate_key": "crop:hoa_mau:extracted", "suggested_label": "NhomCay", "reason": "nhóm cây chung"},
                    {"candidate_key": "crop:cay_nay:extracted", "suggested_label": "drop", "reason": "cụm hồi chỉ"},
                    # Phải bị rào chắn từ chối vì không phải :extracted hoặc có taxonomy
                    {"candidate_key": "crop:lua:oryza_sativa", "suggested_label": "drop", "reason": "sai"},
                    {"candidate_key": "crop:bi_an:extracted", "suggested_label": "drop", "reason": "có họ thực vật"},
                ],
            }
            return json.dumps(out, ensure_ascii=False), 20, 20, self.model_name

    canon = AiCanonicalizer(transport=NonCropPort(), cache_path=tmp_path / "nc.sqlite", max_critique_rounds=0)
    res, _warnings = canon.canonicalize_crops([
        {"candidate_key": "crop:vu_dong:extracted", "ten": "vụ đông", "bo": "", "ho": "", "chi": "", "loai": ""},
        {"candidate_key": "crop:hoa_mau:extracted", "ten": "Hoa màu", "bo": "", "ho": "", "chi": "", "loai": ""},
        {"candidate_key": "crop:cay_nay:extracted", "ten": "cây này", "bo": "", "ho": "", "chi": "", "loai": ""},
        {"candidate_key": "crop:lua:oryza_sativa", "ten": "Lúa", "bo": "Poales", "ho": "Poaceae", "chi": "Oryza", "loai": "Oryza sativa"},
        {"candidate_key": "crop:bi_an:extracted", "ten": "Bí ẩn", "bo": "", "ho": "Cucurbitaceae", "chi": "", "loai": ""},
    ])
    canon.close()

    by_key = {item.candidate_key: item.suggested_label for item in res.non_crop_candidates}
    assert by_key == {
        "crop:vu_dong:extracted": "DieuKienMoiTruong",
        "crop:hoa_mau:extracted": "NhomCay",
        "crop:cay_nay:extracted": "drop",
    }


def test_gate2_noise_guards_unit_parsing_and_location_conflicts():
    from wikicrop_kg.verify.physics_unit_gate import (
        mark_parallel_conflicts,
        validate_observation_physics_and_units,
    )

    # 1) Chặn số giả từ mã gen, dòng, năm lịch và chữ không đơn vị
    for fake_raw in ("gen sh4", "IbY47", "C3", "2020", "từ ngày 12 tháng 3"):
        out = validate_observation_physics_and_units(
            {"trait_name": "Đặc điểm hình thái", "raw_value": fake_raw, "unit_raw": "", "gia_tri_min": None, "gia_tri_max": None},
            "",
        )
        assert out["unit_conversion_status"] == "non_numeric", f"False numeric parse on '{fake_raw}': {out}"

    # 2) "trên dưới X" và khoảng thời gian hỗn hợp "8 tháng đến 1 năm"
    approx_out = validate_observation_physics_and_units(
        {"trait_name": "Chiều cao cây", "raw_value": "trên dưới 10", "unit_raw": "cm", "gia_tri_min": None, "gia_tri_max": None},
        "cm",
    )
    assert approx_out["canonical_min"] == 10.0 and approx_out["canonical_max"] == 10.0

    mixed_out = validate_observation_physics_and_units(
        {"trait_name": "Thời gian sinh trưởng", "raw_value": "8 tháng đến 1 năm", "unit_raw": "", "gia_tri_min": None, "gia_tri_max": None},
        "ngày",
    )
    assert mixed_out["canonical_min"] == 240.0 and mixed_out["canonical_max"] == 365.0
    assert mixed_out["unit_conversion_status"] == "canonical"

    # 3) Deduplicate PHYSICS_OUTLIER khi min == max vượt ngưỡng
    outlier_out = validate_observation_physics_and_units(
        {"trait_name": "Năng suất", "raw_value": "999", "unit_raw": "tấn/ha", "gia_tri_min": 999.0, "gia_tri_max": 999.0},
        "tấn/ha",
    )
    assert len([f for f in outlier_out["findings"] if f["code"] == "PHYSICS_OUTLIER"]) == 1

    # 4) mark_parallel_conflicts: khác location_names không xung đột; trùng nhóm raw_only vẫn bắt xung đột
    obs_list = [
        {
            "fact_id": "o1",
            "subject_key": "crop:lua:oryza_sativa",
            "trait_key": "trait:nang_suat",
            "season": "Đông Xuân",
            "stage_name": "",
            "condition_names": [],
            "location_names": ["Đồng bằng sông Cửu Long"],
            "unit_conversion_status": "raw_only",
            "unit_raw": "chỉ số",
            "raw_value": "10",
            "canonical_min": 10.0,
            "canonical_max": 10.0,
            "canonical_unit": "",
        },
        {
            "fact_id": "o2",
            "subject_key": "crop:lua:oryza_sativa",
            "trait_key": "trait:nang_suat",
            "season": "Đông Xuân",
            "stage_name": "",
            "condition_names": [],
            "location_names": ["Tây Nguyên"],
            "unit_conversion_status": "raw_only",
            "unit_raw": "chỉ số",
            "raw_value": "15",
            "canonical_min": 15.0,
            "canonical_max": 15.0,
            "canonical_unit": "",
        },
        {
            "fact_id": "o3",
            "subject_key": "crop:lua:oryza_sativa",
            "trait_key": "trait:nang_suat",
            "season": "Đông Xuân",
            "stage_name": "",
            "condition_names": [],
            "location_names": ["Tây Nguyên"],
            "unit_conversion_status": "raw_only",
            "unit_raw": "chỉ số",
            "raw_value": "20",
            "canonical_min": 20.0,
            "canonical_max": 20.0,
            "canonical_unit": "",
        },
    ]
    marked = mark_parallel_conflicts(obs_list)
    by_fid = {item["fact_id"]: item for item in marked}
    assert by_fid["o1"]["conflict_flag"] is False
    assert by_fid["o2"]["conflict_flag"] is True and by_fid["o3"]["conflict_flag"] is True


def test_gate3_filter_pesticide_terms_and_edc_v52_normalizations():
    from wikicrop_kg.canonicalize.edc_canonicalizer import EdcCanonicalizer
    from wikicrop_kg.verify.pesticide_safety_gate import filter_pesticide_terms

    clean_pests, clean_prods, clean_act = filter_pesticide_terms(
        ["sâu bệnh", "Rầy nâu"],
        ["thuốc trừ sâu", "Regent 800WG"],
        ["hóa chất", "Fipronil"],
    )
    assert clean_pests == ["Rầy nâu"]
    assert clean_prods == ["Regent 800WG"]
    assert clean_act == ["Fipronil"]

    edc = EdcCanonicalizer()
    assert edc.convert_to_canonical_unit(500.0, 1000.0, "gam", "kg") == (0.5, 1.0, "canonical")
    assert edc.infer_canonical_unit_from_raw("mét") == "cm"
    assert edc.convert_to_canonical_unit(1.5, 2.0, "mét", "cm") == (150.0, 200.0, "canonical")
    assert edc.convert_to_canonical_unit(12.0, 14.0, "độ brix", "%") == (12.0, 14.0, "canonical")

    npk_k1 = edc.canonicalize_domain_concept("SanPhamVatTu", "NPK (16-16-8)")
    npk_k2 = edc.canonicalize_domain_concept("SanPhamVatTu", "NPK 16-16-8")
    assert npk_k1 == npk_k2

    loc_k1 = edc.canonicalize_domain_concept("DiaDanh", "tỉnh Thanh Hóa")
    loc_k2 = edc.canonicalize_domain_concept("DiaDanh", "Thanh Hóa")
    assert loc_k1 == loc_k2

    trait_k = edc.canonicalize_domain_concept("TinhTrang", "Chiều cao cây")
    assert trait_k == "trait:chieu_cao_cay"


def test_taxonomy_guard_v52_genus_species_mismatch_slash_codes_and_main_page():
    from wikicrop_kg.canonicalize.taxonomy_guard import assess_page_taxonomy, extract_name_variants

    # 1) extract_name_variants không cắt sai ký hiệu trong ngoặc "(BT/GT)"
    vars_bt = extract_name_variants("Ngô lai DK9955S (BT/GT)")
    assert not any(v.endswith("(BT") or v == "GT)" for v in vars_bt)

    # 2) main_page thoát sớm
    main_assess = assess_page_taxonomy(
        {"page_id": 1, "title": "Trang Chính", "page_type": "main_page", "infobox_type": None, "infobox": {}},
        "Cây lúa là cây lương thực.",
    )
    assert main_assess.triage_findings == [] and main_assess.taxonomy_nodes == []

    # 3) Chi khác với TenLoai bị phát hiện INFOBOX_GENUS_SPECIES_MISMATCH và loại loài sai
    cam_assess = assess_page_taxonomy(
        {
            "page_id": 500,
            "title": "Cải Camelina",
            "page_type": "taxon_or_crop",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Brassicales", "Ho": "Brassicaceae", "Chi": "Camelina", "TenLoai": "Brassica napus, Camelina sativa"},
        },
        "",
    )
    assert any(f["code"] == "INFOBOX_GENUS_SPECIES_MISMATCH" for f in cam_assess.triage_findings)
    assert [t["loai"] for t in cam_assess.taxonomy_nodes] == ["Camelina sativa"]

    # 4) TenLoai không parse được ra danh pháp Latin hợp lệ
    unp_assess = assess_page_taxonomy(
        {
            "page_id": 501,
            "title": "Cây test loài",
            "page_type": "taxon_or_crop",
            "infobox_type": "InfoPlant1",
            "infobox": {"Bo": "Poales", "Ho": "Poaceae", "Chi": "Oryza", "TenLoai": "không rõ loài"},
        },
        "",
    )
    assert any(f["code"] == "UNPARSED_INFOBOX_SPECIES" for f in unp_assess.triage_findings)


def test_w3_taxonomy_guard_hybrids_genus_barrier_and_variety_aliases():
    from wikicrop_kg.canonicalize.taxonomy_guard import (
        _normalize_binomial,
        assess_page_taxonomy,
        derive_corpus_crop_alias_map,
        extract_name_variants,
    )

    # 1) Slash & parenthetical rules
    ngo_vars = extract_name_variants("Ngô/Bắp DK9955S")
    assert "Ngô" not in ngo_vars
    assert "Ngô DK9955S" in ngo_vars and "Bắp DK9955S" in ngo_vars

    roi_vars = extract_name_variants("Mận (Roi)")
    assert "Roi" in roi_vars
    assert "gồm A, B" not in extract_name_variants("Cây (gồm A, B)")
    assert "xem thêm" not in extract_name_variants("Cây (xem thêm)")
    assert "Citrus × sinensis" not in extract_name_variants("Cam (Citrus × sinensis)")

    # 2) Hybrid binomials & hyphenated epithets & × Triticosecale Chi prefix
    assert _normalize_binomial("Citrus × sinensis") == "Citrus sinensis"
    assert _normalize_binomial("Coix lacryma-jobi") == "Coix lacryma-jobi"
    trit = assess_page_taxonomy({
        "page_id": 801,
        "title": "Tiểu mạch lai",
        "page_type": "taxon_or_crop",
        "infobox_type": "InfoPlant1",
        "infobox": {"Ho": "Poaceae", "Chi": "× Triticosecale", "TenLoai": "× Triticosecale rimpaui"},
    })
    assert not any(f["code"] == "INFOBOX_GENUS_SPECIES_MISMATCH" for f in trit.triage_findings)

    # 3) Anti-hijacking across genus/family, entity_scope=species_taxon, source_copy_paste_mismatch
    corpus = [
        {"page_id": 1, "title": "Cải dầu", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Brassicaceae", "Chi": "Brassica", "TenCayTrong": "Cải dầu / Mù tạt"}},
        {"page_id": 2, "title": "Mận", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Myrtaceae", "Chi": "Syzygium", "TenCayTrong": "Mận (Roi)"}},
        {"page_id": 3, "title": "Khóm / Dứa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Bromeliaceae", "Chi": "Ananas"}},
        {"page_id": 4, "title": "Ổi", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Myrtaceae", "Chi": "Psidium"}},
        {"page_id": 5, "title": "Lúa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "infobox": {"Ho": "Poaceae", "Chi": "Oryza"}},
    ]
    alias_map = derive_corpus_crop_alias_map(corpus)
    genus_map = {p["title"]: p["infobox"]["Chi"] for p in corpus}
    family_map = {p["title"]: p["infobox"]["Ho"] for p in corpus}

    mu_tat = assess_page_taxonomy(
        {"page_id": 10, "title": "Mù tạt trắng", "infobox_type": "InfoCropPlant", "infobox": {"Ho": "Brassicaceae", "Chi": "Sinapis", "TenLoai": "Sinapis alba"}},
        crop_alias_map=alias_map,
        crop_genus_by_title=genus_map,
        crop_family_by_title=family_map,
    )
    assert mu_tat.variety_key is None and mu_tat.crop_ten == "Mù tạt trắng"

    man_ly = assess_page_taxonomy(
        {"page_id": 11, "title": "Mận Lý", "infobox_type": "InfoCropPlant", "infobox": {"Ho": "Rosaceae", "Chi": "Prunus", "TenLoai": "Prunus salicina"}},
        crop_alias_map=alias_map,
        crop_genus_by_title=genus_map,
        crop_family_by_title=family_map,
    )
    assert man_ly.variety_key is None and man_ly.crop_ten == "Mận Lý"

    sp_scope = assess_page_taxonomy(
        {
            "page_id": 12,
            "title": "Lúa miến",
            "entity_scope": "species_taxon",
            "flags": ["source_copy_paste_mismatch"],
            "infobox_type": "InfoCropPlant",
            "infobox": {"Ho": "Poaceae", "Chi": "Sorghum", "TenLoai": "Sorghum bicolor"},
        },
        crop_alias_map=alias_map,
        crop_genus_by_title=genus_map,
        crop_family_by_title=family_map,
    )
    assert sp_scope.variety_key is None
    assert any(f["code"] == "SOURCE_COPY_PASTE_MISMATCH" and f["tier"] == "tier3_blocking" for f in sp_scope.triage_findings)

    # 4) variety_cach_goi parent leak prevention & INFOBOX_TITLE_MISMATCH
    dua_md2 = assess_page_taxonomy(
        {"page_id": 13, "title": "Dứa MD2", "infobox_type": "InfoCropPlant", "infobox": {"TenCayTrong": "Khóm / Dứa", "TenGiong": "MD2", "Chi": "Ananas"}},
        crop_alias_map=alias_map,
        crop_genus_by_title=genus_map,
        crop_family_by_title=family_map,
    )
    assert "Khóm" not in dua_md2.variety_cach_goi and "Dứa" not in dua_md2.variety_cach_goi
    assert "MD2" in dua_md2.variety_cach_goi

    oi_dl = assess_page_taxonomy(
        {"page_id": 14, "title": "Ổi Đài Loan", "infobox_type": "InfoCropPlant", "infobox": {"TenCayTrong": "Ổi", "TenGiong": "Cà chua bi", "Chi": "Psidium"}},
        crop_alias_map=alias_map,
        crop_genus_by_title=genus_map,
        crop_family_by_title=family_map,
    )
    assert "Ổi" not in oi_dl.variety_cach_goi
    assert "Cà chua bi" not in oi_dl.variety_cach_goi
    assert any(f["code"] == "INFOBOX_TITLE_MISMATCH" and f["tier"] == "tier3_blocking" for f in oi_dl.triage_findings)

    # 5) INTRA_PAGE_TAXON_CONFLICT false-positive filter & body-only tier2 downgrade
    no_fp = assess_page_taxonomy(
        {"page_id": 15, "title": "Lúa", "infobox_type": "InfoPlant1", "infobox": {"Chi": "Oryza", "TenLoai": "Oryza sativa"}},
        body_text="Oryza trong vung nay cho hat chac, Oryza sinh truong tot.",
    )
    assert not any(f["code"] == "INTRA_PAGE_TAXON_CONFLICT" for f in no_fp.triage_findings)

    body_only = assess_page_taxonomy(
        {"page_id": 16, "title": "Cam", "infobox_type": "InfoPlant1", "infobox": {"Chi": "Citrus"}},
        body_text="Bao gồm Citrus sinensis và Citrus reticulata.",
    )
    body_conflicts = [f for f in body_only.triage_findings if f["code"] == "INTRA_PAGE_TAXON_CONFLICT"]
    assert len(body_conflicts) == 1 and body_conflicts[0]["tier"] == "tier2_clustered"


def test_w3_pesticide_units_physics_and_semantic_canopies(tmp_path: Path, monkeypatch):
    from wikicrop_kg.canonicalize.ai_canonicalizer import _pack_similarity_batches
    from wikicrop_kg.verify.pesticide_safety_gate import is_vague_agro_material

    # 1) is_vague_agro_material vs organic fertilizers
    for vague in ("thuốc trừ sâu", "Thuốc BVTV", "phân bón", "hóa chất", "nước rửa chén", "sơn"):
        assert is_vague_agro_material(vague) is True
    for kept in ("phân chuồng", "phân hữu cơ", "phân hữu cơ vi sinh", "Regent 800WG"):
        assert is_vague_agro_material(kept) is False

    # 2) Calendar year guard, compound regional units, extended SI units, °C bounds & OCR temp consistency
    yr1 = validate_observation_physics_and_units(
        {"trait_name": "Thời gian", "raw_value": "2018", "gia_tri_min": 2018.0, "gia_tri_max": 2018.0, "unit_raw": "năm"},
        "ngày",
    )
    assert yr1["unit_conversion_status"] == "raw_only" and yr1["canonical_min"] == 2018.0

    yr2 = validate_observation_physics_and_units(
        {"trait_name": "Năm công nhận", "raw_value": "2019", "gia_tri_min": 2019.0, "gia_tri_max": 2019.0, "unit_raw": "năm"},
        "ngày",
    )
    assert yr2["unit_conversion_status"] == "raw_only" and yr2["canonical_min"] == 2019.0

    for reg_unit in ("cây/sào Bắc bộ", "kg/sào", "cây/1000m2 (công)"):
        reg_res = validate_observation_physics_and_units(
            {"trait_name": "Mật độ", "raw_value": "500", "gia_tri_min": 500.0, "gia_tri_max": 500.0, "unit_raw": reg_unit},
            "tấn/ha",
        )
        assert reg_res["unit_conversion_status"] == "unconverted"
        assert any(f["code"] == "REGIONAL_UNIT_UNCONVERTED" for f in reg_res["findings"])

    assert EdcCanonicalizer.infer_canonical_unit_from_raw("g/100g") == "%"
    assert EdcCanonicalizer.convert_to_canonical_unit(12.0, 14.0, "g/100 g", "%") == (12.0, 14.0, "canonical")
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("mg%") == "mg/100g"
    assert EdcCanonicalizer.convert_to_canonical_unit(50.0, 50.0, "mg%", "%") == (0.05, 0.05, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(5.0, 5.0, "‰", "%") == (0.5, 0.5, "canonical")
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("ppm") == "mg/kg"
    assert EdcCanonicalizer.convert_to_canonical_unit(10.0, 20.0, "ppm", "mg/kg") == (10.0, 20.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(500.0, 500.0, "mg", "g") == (0.5, 0.5, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(2.0, 2.0, "tấn", "kg") == (2000.0, 2000.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(3.0, 3.0, "tạ", "kg") == (300.0, 300.0, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(12.0, 12.0, "giờ", "ngày") == (0.5, 0.5, "canonical")
    assert EdcCanonicalizer.convert_to_canonical_unit(90.0, 100.0, "NSG", "ngày") == (90.0, 100.0, "canonical")
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("g/l") == "g/lít"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("ml/l") == "ml/lít"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("g/1000 hạt") == "g/1000 hạt"

    temp_out = validate_observation_physics_and_units(
        {"trait_name": "Nhiệt độ thích hợp", "raw_value": "80", "gia_tri_min": 80.0, "gia_tri_max": 80.0, "unit_raw": "°C"},
        "°C",
    )
    assert any(f["code"] == "PHYSICS_OUTLIER" for f in temp_out["findings"])
    temp_dry = validate_observation_physics_and_units(
        {"trait_name": "Nhiệt độ sấy", "raw_value": "80", "gia_tri_min": 80.0, "gia_tri_max": 80.0, "unit_raw": "°C"},
        "°C",
    )
    assert not any(f["code"] == "PHYSICS_OUTLIER" for f in temp_dry["findings"])

    for raw_t, expected in (("20 0C", 20.0), ("25 OC", 25.0)):
        t_res = validate_observation_physics_and_units(
            {"trait_name": "Nhiệt độ", "raw_value": raw_t, "gia_tri_min": None, "gia_tri_max": None, "unit_raw": ""},
            "°C",
        )
        assert t_res["ocr_temp_suspect"] is False
        assert t_res["canonical_min"] == expected and t_res["unit_conversion_status"] == "canonical"

    # 3) mark_parallel_conflicts normalization & comparison_type/unit separation
    no_false_conf = mark_parallel_conflicts([
        {"subject_key": "s", "trait_key": "t", "comparison_type": "relative_delta", "canonical_unit": "%", "canonical_min": 10.0, "canonical_max": 10.0},
        {"subject_key": "s", "trait_key": "t", "comparison_type": "absolute", "canonical_unit": "tấn/ha", "canonical_min": 7.0, "canonical_max": 7.0},
    ])
    assert all(not o["conflict_flag"] for o in no_false_conf)

    real_conf = mark_parallel_conflicts([
        {"subject_key": "s", "trait_key": "t", "stage_name": "giai đoạn ra hoa", "location_names": ["tỉnh An Giang"], "canonical_unit": "tấn/ha", "canonical_min": 6.0, "canonical_max": 6.0},
        {"subject_key": "s", "trait_key": "t", "stage_name": "ra hoa", "location_names": ["An Giang"], "canonical_unit": "tấn/ha", "canonical_min": 8.0, "canonical_max": 8.0},
    ])
    assert all(o["conflict_flag"] for o in real_conf)

    # 4) Dynamic IDF in _pack_similarity_batches (>80 postings not cut) + semantic canopies
    many_items = [{"name": f"bệnh đốm lá {i}"} for i in range(95)] + [{"name": f"khác biệt {i}"} for i in range(105)]
    packed = _pack_similarity_batches(many_items, lambda x: x["name"], batch_size=100)
    first_batch_benh = sum(1 for it in packed[0] if "bệnh đốm lá" in it["name"])
    assert first_batch_benh >= 90

    def fake_embed(texts: list[str]) -> list[list[float]]:
        vecs = []
        for t in texts:
            tl = t.lower()
            if any(k in tl for k in ("quả", "trái")):
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif any(k in tl for k in ("fe", "sắt")):
                vecs.append([0.0, 1.0, 0.0, 0.0])
            elif any(k in tl for k in ("cu", "đồng")):
                vecs.append([0.0, 0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 0.0, 1.0])
        return vecs

    monkeypatch.setattr("wikicrop_kg.canonicalize.ai_canonicalizer._embed_concept_texts", fake_embed)

    class CanopyPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            obj = json.loads(prompt)
            names = [it["name"] for it in obj.get("items", [])]
            if "Cross-Batch Semantic Equivalence Merger" in system_prompt:
                clusters = []
                if "Quả" in names and "Trái" in names:
                    clusters.append({"ten_chuan": "Quả", "member_names": ["Quả", "Trái"]})
                if "Fe" in names and "sắt" in names:
                    clusters.append({"ten_chuan": "Fe", "member_names": ["Fe", "sắt"]})
                if "Cu" in names and "đồng" in names:
                    clusters.append({"ten_chuan": "Cu", "member_names": ["Cu", "đồng"]})
                return json.dumps({"clusters": clusters}, ensure_ascii=False), 10, 10, self.model_name
            return json.dumps({"clusters": [{"ten_chuan": n, "member_names": [n]} for n in names]}, ensure_ascii=False), 10, 10, self.model_name

    canon = AiCanonicalizer(transport=CanopyPort(), cache_path=tmp_path / "canopy.sqlite")
    # 22 items with batch_size=10 -> merge_batch_size=20 -> 2 sim-batches; cross-batch synonyms united by semantic canopies
    c_items = [
        {"name": "Cu"},
        {"name": "Fe"},
        {"name": "Quả"},
        *[
            {"name": f"Mục A{i:02d}"}
            for i in range(16)
        ],
        {"name": "đồng"},
        {"name": "sắt"},
        {"name": "Trái"},
    ]
    canopy_map = canon.canonicalize_concepts("HoatChatDuongChat", c_items, batch_size=10)
    canon.close()
    assert canopy_map[("HoatChatDuongChat", "trái")] is canopy_map[("HoatChatDuongChat", "quả")]
    assert canopy_map[("HoatChatDuongChat", "sắt")] is canopy_map[("HoatChatDuongChat", "fe")]
    assert canopy_map[("HoatChatDuongChat", "đồng")] is canopy_map[("HoatChatDuongChat", "cu")]


def test_audit_fixes_ocr_physics_non_numeric_conflict_and_si_units():
    # 1) ocr_temp_suspect=True must NOT become canonical and must NOT also emit PHYSICS_OUTLIER
    ocr_res = validate_observation_physics_and_units(
        {"raw_value": "10-150", "gia_tri_min": 10.0, "gia_tri_max": 150.0, "unit_raw": "C", "trait_name": "Nhiệt độ bảo quản quả"},
        canonical_unit="°C",
    )
    assert ocr_res["ocr_temp_suspect"] is True
    assert ocr_res["unit_conversion_status"] == "raw_only"
    assert any(f["code"] == "OCR_TEMPERATURE_ARTIFACT" for f in ocr_res["findings"])
    assert not any(f["code"] == "PHYSICS_OUTLIER" for f in ocr_res["findings"])

    # 2) Cooking / thermal processing temperature above 65°C must not be flagged PHYSICS_OUTLIER
    cook_res = validate_observation_physics_and_units(
        {"raw_value": "trên 170", "gia_tri_min": 170.0, "gia_tri_max": None, "unit_raw": "°C", "trait_name": "Nhiệt độ nấu ăn làm giảm chất độc"},
        canonical_unit="°C",
    )
    assert cook_res["unit_conversion_status"] == "canonical"
    assert not any(f["code"] == "PHYSICS_OUTLIER" for f in cook_res["findings"])

    # 3) mark_parallel_conflicts must keep conflict_flag=False on non_numeric rows in a conflicting bucket
    obs_list = mark_parallel_conflicts([
        {"subject_key": "v1", "trait_key": "trait:ns", "canonical_min": 6.0, "canonical_max": 7.0, "canonical_unit": "tấn/ha", "unit_conversion_status": "canonical"},
        {"subject_key": "v1", "trait_key": "trait:ns", "canonical_min": 8.0, "canonical_max": 9.0, "canonical_unit": "tấn/ha", "unit_conversion_status": "canonical"},
        {"subject_key": "v1", "trait_key": "trait:ns", "canonical_min": None, "canonical_max": None, "canonical_unit": "tấn/ha", "unit_conversion_status": "non_numeric", "raw_value": "cao"},
    ])
    assert obs_list[0]["conflict_flag"] is True
    assert obs_list[1]["conflict_flag"] is True
    assert obs_list[2]["conflict_flag"] is False

    # 4) Extended SI/agronomic unit normalization while keeping regional sào/công unconverted
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("0C") == "°C"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("tấn trên hecta") == "tấn/ha"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("tấn trên ha") == "tấn/ha"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("phần trăm") == "%"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("% brix") == "°Brix"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("pound/acre") == "tấn/ha"

    valid_0c = validate_observation_physics_and_units(
        {"raw_value": "27-29", "gia_tri_min": 27.0, "gia_tri_max": 29.0, "unit_raw": "0C", "trait_name": "Nhiệt độ thích hợp"},
        canonical_unit="°C",
    )
    assert valid_0c["ocr_temp_suspect"] is False
    assert valid_0c["unit_conversion_status"] == "canonical"

    pa_res = validate_observation_physics_and_units(
        {"raw_value": "1000", "gia_tri_min": 1000.0, "gia_tri_max": 1000.0, "unit_raw": "pound/acre", "trait_name": "Năng suất"},
        canonical_unit="tấn/ha",
    )
    assert pa_res["unit_conversion_status"] == "canonical"
    assert abs(pa_res["canonical_min"] - 1.12085) < 1e-6

    sao_res = validate_observation_physics_and_units(
        {"raw_value": "500", "gia_tri_min": 500.0, "gia_tri_max": 500.0, "unit_raw": "kg/sào", "trait_name": "Năng suất"},
        canonical_unit="tấn/ha",
    )
    assert sao_res["unit_conversion_status"] == "unconverted"


def test_v52plus_f03_f05_f06_units_materials_and_trophic_promotion():
    from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle
    from wikicrop_kg.verify.pesticide_safety_gate import is_non_material_phrase

    # 1) F-05: Syntactic diacritic-preserving filter blocks verb/prep junk while preserving valid materials
    for junk in (
        "cuốc xới nhiều",
        "thúc nhiều",
        "phơi lúa ngoài ruộng",
        "rút nước",
        "với các loại phân khác",
        "chứa phấn lạ)",
        "dưới 20gram",
        "phân",
        "nước",
    ):
        assert is_non_material_phrase(junk) is True, f"Should filter {junk}"
    for valid_mat in ("Cát", "cây phân xanh", "Phân chuồng", "Vôi bột", "NPK 16-16-8", "Paraquat"):
        assert is_non_material_phrase(valid_mat) is False, f"False positive on {valid_mat}"

    # 2) F-03: Compound unit normalization + F-16 compliance + mark_parallel_conflicts fruit mass
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("cây/m^2") == "cây/ha"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("gram/100 gram") == "%"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("g/100g thịt mít") == "%"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("kg/ năm/ cây") == "kg/cây/năm"
    assert EdcCanonicalizer.infer_canonical_unit_from_raw("g/100 hạt") == "g/100 hạt"

    dens = validate_observation_physics_and_units(
        {"raw_value": "4", "gia_tri_min": 4.0, "gia_tri_max": 4.0, "unit_raw": "cây/m^2", "trait_name": "Mật độ"},
        canonical_unit="cây/ha",
    )
    assert dens["unit_conversion_status"] == "canonical"
    assert dens["canonical_min"] == 40000.0
    assert not dens["findings"]

    seed100 = validate_observation_physics_and_units(
        {"raw_value": "25-30", "gia_tri_min": 25.0, "gia_tri_max": 30.0, "unit_raw": "g/100 hạt", "trait_name": "Khối lượng 100 hạt"},
        canonical_unit="g/100 hạt",
    )
    assert seed100["unit_conversion_status"] == "canonical"
    assert seed100["canonical_min"] == 25.0 and seed100["canonical_max"] == 30.0

    fruit_a = validate_observation_physics_and_units(
        {"raw_value": "500", "gia_tri_min": 500.0, "gia_tri_max": 500.0, "unit_raw": "g", "trait_name": "Trọng lượng quả"},
        canonical_unit="g",
    )
    fruit_b = validate_observation_physics_and_units(
        {"raw_value": "0,8", "gia_tri_min": 0.8, "gia_tri_max": 0.8, "unit_raw": "kg/quả", "trait_name": "Trọng lượng quả"},
        canonical_unit="g",
    )
    assert fruit_b["unit_conversion_status"] == "canonical" and fruit_b["canonical_min"] == 800.0
    fruit_obs = mark_parallel_conflicts([
        {"subject_key": "c1", "trait_key": "t_fruit", "canonical_unit": fruit_a["canonical_unit"], "canonical_min": fruit_a["canonical_min"], "canonical_max": fruit_a["canonical_max"], "unit_conversion_status": fruit_a["unit_conversion_status"]},
        {"subject_key": "c1", "trait_key": "t_fruit", "canonical_unit": fruit_b["canonical_unit"], "canonical_min": fruit_b["canonical_min"], "canonical_max": fruit_b["canonical_max"], "unit_conversion_status": fruit_b["unit_conversion_status"]},
    ])
    assert all(o["conflict_flag"] is True for o in fruit_obs)

    sao_area = validate_observation_physics_and_units(
        {"raw_value": "20", "gia_tri_min": 20.0, "gia_tri_max": 20.0, "unit_raw": "kg/sào (360m2)", "trait_name": "Bón phân"},
        canonical_unit="kg",
    )
    assert sao_area["unit_conversion_status"] == "unconverted"

    # 3) F-05 & F-06: Pipeline assembly filters action-verb avoid_materials & promotes biocontrol agents
    pages_meta = [
        {"page_id": 4, "title": "Bưởi", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Sapindales", "Ho": "Rutaceae", "Chi": "Citrus", "TenLoai": "Citrus maxima"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h4"},
        {"page_id": 27, "title": "Dưa hấu", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Cucurbitales", "Ho": "Cucurbitaceae", "Chi": "Citrullus", "TenLoai": "Citrullus lanatus"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h27"},
    ]
    text_units = [
        {"unit_id": "u:4:0000", "page_id": 4, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Chăm sóc", "clean_text": "Bưởi không nên cuốc xới nhiều rễ, tuyệt đối không dùng Paraquat. Sâu đục trái bị Kiến vàng và Nấm ký sinh Beauveria tấn công.", "char_start": 0, "char_end": 135, "span_hash": "s4"},
        {"unit_id": "u:27:0000", "page_id": 27, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Sâu bệnh", "clean_text": "Dưa hấu bị bọ rùa phá hoại, phun Selecron để trị bọ rùa.", "char_start": 0, "char_end": 57, "span_hash": "s27"},
    ]
    extracted = [
        {
            "block_id": "blk:4:000",
            "page_id": 4,
            "result": {
                "block_id": "blk:4:000",
                "page_id": 4,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_buoi", "sub_label": "CayTrong", "ten": "Bưởi", "evidence": [{"chunk_id": "u:4:0000", "quote": "Bưởi"}]},
                    {"local_id": "e_sdt", "sub_label": "SauBenh", "ten": "Sâu đục trái", "evidence": [{"chunk_id": "u:4:0000", "quote": "Sâu đục trái"}]},
                    {"local_id": "e_kv", "sub_label": "SauBenh", "ten": "Kiến vàng", "evidence": [{"chunk_id": "u:4:0000", "quote": "Kiến vàng"}]},
                    {"local_id": "e_beau", "sub_label": "SauBenh", "ten": "Nấm ký sinh Beauveria", "evidence": [{"chunk_id": "u:4:0000", "quote": "Nấm ký sinh Beauveria"}]},
                ],
                "cultivation_steps": [
                    {"local_id": "cs1", "subject_local_id": "e_buoi", "phase": "cham_soc", "step_order": 1, "summary": "Không nên cuốc xới nhiều.", "avoid_input_names": ["cuốc xới nhiều"], "evidence": [{"chunk_id": "u:4:0000", "quote": "không nên cuốc xới nhiều"}]},
                    {"local_id": "cs2", "subject_local_id": "e_buoi", "phase": "cham_soc", "step_order": 2, "summary": "Tuyệt đối không dùng Paraquat.", "avoid_input_names": ["Paraquat"], "evidence": [{"chunk_id": "u:4:0000", "quote": "tuyệt đối không dùng Paraquat"}]},
                ],
                "direct_relations": [
                    {"local_id": "r1", "source_local_id": "e_sdt", "rel_type": "BI_HAI_BOI", "target_local_id": "e_kv", "evidence": [{"chunk_id": "u:4:0000", "quote": "Sâu đục trái bị Kiến vàng"}]},
                ],
                "coverage": [{"chunk_id": "u:4:0000", "status": "COVERED", "extracted_ids": ["e_buoi", "e_sdt", "e_kv", "e_beau", "cs1", "cs2", "r1"]}],
            },
        },
        {
            "block_id": "blk:27:000",
            "page_id": 27,
            "result": {
                "block_id": "blk:27:000",
                "page_id": 27,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_dh", "sub_label": "CayTrong", "ten": "Dưa hấu", "evidence": [{"chunk_id": "u:27:0000", "quote": "Dưa hấu"}]},
                    {"local_id": "e_br", "sub_label": "SauBenh", "ten": "bọ rùa", "evidence": [{"chunk_id": "u:27:0000", "quote": "bọ rùa"}]},
                    {"local_id": "e_sel", "sub_label": "SanPhamVatTu", "ten": "Selecron", "evidence": [{"chunk_id": "u:27:0000", "quote": "Selecron"}]},
                ],
                "pesticide_guidances": [
                    {"local_id": "pg1", "subject_local_id": "e_dh", "target_pest_names": ["bọ rùa"], "product_names": ["Selecron"], "evidence": [{"chunk_id": "u:27:0000", "quote": "phun Selecron để trị bọ rùa"}]},
                ],
                "direct_relations": [
                    {"local_id": "r2", "source_local_id": "e_dh", "rel_type": "BI_HAI_BOI", "target_local_id": "e_br", "evidence": [{"chunk_id": "u:27:0000", "quote": "Dưa hấu bị bọ rùa phá hoại"}]},
                ],
                "coverage": [{"chunk_id": "u:27:0000", "status": "COVERED", "extracted_ids": ["e_dh", "e_br", "e_sel", "pg1", "r2"]}],
            },
        },
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted)
    by_ck = {c["concept_key"]: c for c in bundle.concepts}
    assert not any("cuốc xới" in (c.get("ten") or "").lower() for c in bundle.concepts)
    cs1_row = next(cs for cs in bundle.cultivation_steps if cs["fact_id"] == "step:blk:4:000:cs1")
    assert cs1_row["avoid_input_names"] == []
    assert "sanphamvattu:paraquat" in by_ck
    assert "sanphamvattu:kien_vang" in by_ck and "saubenh:kien_vang" not in by_ck
    assert by_ck["sanphamvattu:kien_vang"]["properties"].get("vai_tro_sinh_hoc") == "thien_dich"
    assert "sanphamvattu:nam_ky_sinh_beauveria" in by_ck and "saubenh:nam_ky_sinh_beauveria" not in by_ck
    assert not any(
        e["rel_type"] == "BI_HAI_BOI" and e["src_label"] == "CayTrong" and e["dst_key"] in {"sanphamvattu:kien_vang", "sanphamvattu:nam_ky_sinh_beauveria"}
        for e in bundle.edges
    )
    assert "saubenh:bo_rua" in by_ck and by_ck["saubenh:bo_rua"]["sub_label"] == "SauBenh"


def test_nhom_cay_intercrop_does_not_emit_false_bao_gom():
    from wikicrop_kg.graph.neo4j_loader import assemble_graph_bundle

    pages_meta = [
        {"page_id": 31, "title": "Dừa", "page_type": "taxon_or_crop", "wiki_approval_status": "approved_current", "infobox_type": "InfoPlant1", "infobox": {"Bo": "Arecales", "Ho": "Arecaceae", "Chi": "Cocos", "TenLoai": "Cocos nucifera"}, "categories": [], "resolved_links": [], "unresolved_redlinks": [], "ncbi_txids": [], "morphology_ids": [], "plantdb_id": None, "page_hash": "h31"},
    ]
    text_units = [
        {"unit_id": "u:31:0000", "page_id": 31, "order_index": 0, "chunk_kind": "prose_section", "heading_path": "Tổng quan", "clean_text": "Dừa thuộc nhóm Cây ăn quả, thường trồng xen canh với Cây họ đậu để che phủ đất.", "char_start": 0, "char_end": 85, "span_hash": "s31"},
    ]
    extracted = [
        {
            "block_id": "blk:31:000",
            "page_id": 31,
            "result": {
                "block_id": "blk:31:000",
                "page_id": 31,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e_dua", "sub_label": "CayTrong", "ten": "Dừa", "evidence": [{"chunk_id": "u:31:0000", "quote": "Dừa"}]},
                    {"local_id": "e_caq", "sub_label": "NhomCay", "ten": "Cây ăn quả", "evidence": [{"chunk_id": "u:31:0000", "quote": "Cây ăn quả"}]},
                    {"local_id": "e_chd", "sub_label": "NhomCay", "ten": "Cây họ đậu", "evidence": [{"chunk_id": "u:31:0000", "quote": "Cây họ đậu"}]},
                ],
                "direct_relations": [
                    {"local_id": "r_xen", "source_local_id": "e_dua", "rel_type": "XEN_CANH_VOI", "target_local_id": "e_chd", "evidence": [{"chunk_id": "u:31:0000", "quote": "trồng xen canh với Cây họ đậu"}]},
                ],
                "coverage": [{"chunk_id": "u:31:0000", "status": "COVERED", "extracted_ids": ["e_dua", "e_caq", "e_chd", "r_xen"]}],
            },
        }
    ]
    bundle = assemble_graph_bundle(pages_meta, text_units, extracted)
    edge_sigs = {(e["src_key"], e["rel_type"], e["dst_key"]) for e in bundle.edges}
    assert ("crop:dua:cocos_nucifera", "XEN_CANH_VOI", "group:cay_ho_dau") in edge_sigs
    assert ("group:cay_an_qua", "BAO_GOM", "crop:dua:cocos_nucifera") in edge_sigs
    assert ("group:cay_ho_dau", "BAO_GOM", "crop:dua:cocos_nucifera") not in edge_sigs
