"""Wave 3 TDD tests: multi-intent, routing, multi-hop, formatter & v711 pipeline fixes."""

from __future__ import annotations

from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent
from wikicrop_kg.graph.graphrag_query import _BRIDGE_EXPANDED_REL_TYPES
from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine
from wikicrop_kg.web import answer_formatter as af
from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale
from wikicrop_kg.web.v711_pipeline_fixes import (
    build_pure_active_composition_answer,
    is_symptom_only_query,
    normalize_salinity_and_numeric_bound,
)


def test_w3_t1_01_yield_label_merge_and_compound_subsumption() -> None:
    specs = af._collect_key_specs(
        facts=[
            {
                "fact_id": "f1",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "trait_name": "Năng suất trung bình",
                "raw_value": "6,5 - 7,5 tấn/ha",
                "summary": "Lúa ST25 năng suất trung bình 6,5 - 7,5 tấn/ha",
            },
            {
                "fact_id": "f2",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "trait_name": "Năng suất",
                "raw_value": "6.5-7.5 tấn/ha",
                "summary": "Lúa ST25 năng suất 6.5-7.5 tấn/ha",
            },
        ],
        table_points=[],
        variety_surfaces={"lua st25"},
        parent_crop_noise=set(),
    )
    yield_rows = [s for s in specs if "năng suất" in s["label"].lower()]
    assert len(yield_rows) == 1, f"duplicate yield rows: {yield_rows}"


def test_w3_t1_03_global_analytics_does_not_hijack_specific_crop_group() -> None:
    intent = classify_global_analytical_intent(
        "Các giống cây lương thực trong WikiCrop gồm những cây nào?",
        entities=[
            {"entity_key": "nhomcay:cay_luong_thuc", "label": "NhomCay", "ten": "Cây lương thực", "cach_goi": []},
        ],
    )
    assert intent.kind != "crop_groups_overview", f"Step 7 hijacked specific NhomCay: {intent}"


def test_w3_t3_12_multihop_hub_cap_allows_vector_transit_and_bridge_rels() -> None:
    assert "DAC_TRI_CHO" in _BRIDGE_EXPANDED_REL_TYPES

    nodes = {"saubenh:benh_lun_xoan_la": {"label": "SauBenh", "name": "Bệnh lùn xoắn lá"},
             "saubenh:ray_nau": {"label": "SauBenh", "name": "Rầy nâu"},
             "hoatchatduongchat:buprofezin": {"label": "HoatChatDuongChat", "name": "Buprofezin"}}
    edges = [
        {"src": "saubenh:benh_lun_xoan_la", "dst": "saubenh:ray_nau", "rel": "TRUYEN_BOI"},
        {"src": "hoatchatduongchat:buprofezin", "dst": "saubenh:ray_nau", "rel": "DAC_TRI_CHO"},
    ]
    # Inflate degree of saubenh:ray_nau past p99 cap
    for i in range(60):
        nk = f"giongcay:lua_fake_{i}"
        nodes[nk] = {"label": "GiongCay", "name": f"Lúa {i}"}
        edges.append({"src": nk, "dst": "saubenh:ray_nau", "rel": "BI_HAI_BOI"})
    from types import SimpleNamespace

    eng = MultiHopPathEngine(SimpleNamespace(nodes=nodes, edges=edges), hub_cap=20)
    res = eng.find_chain_paths("saubenh:benh_lun_xoan_la", targets=["hoatchatduongchat:buprofezin"], min_hops=2, max_hops=2)
    assert res["paths"], f"vector transit via ray_nau was blocked by hub_cap: {res}"


def test_w3_t3_16_tillage_depth_and_bare_phan_guard() -> None:
    fw = af.format_web_answer(
        "Cày sâu và phơi ải đất lúa có giúp cải tạo đất phèn không?",
        "Cày sâu 20-25 cm giúp thoáng khí.",
        mode_used="local",
        refused=False,
        entities=[{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}],
        facts=[
            {
                "fact_id": "f_tax",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa",
                "trait_name": "Phân bố địa lý",
                "raw_value": "Châu Á (indica và japonica từ 1928)",
                "summary": "Lúa phân bố địa lý ở châu Á",
            },
            {
                "fact_id": "f_pest",
                "fact_type": "HuongDanDacTri",
                "subject_name": "Lúa",
                "target_pests": ["Sâu cuốn lá"],
                "materials": ["Chlorantraniliprole"],
                "summary": "Phòng trừ sâu cuốn lá bằng Chlorantraniliprole",
            },
        ],
        relationships=[],
        text_units=[],
        rejected_units=[],
        communities=[],
    )
    joined = " ".join(fw["summary_paragraphs"]).lower()
    assert "sâu cuốn lá" not in joined, f"cày sâu wrongly triggered pest facts: {joined}"
    assert "phân bố địa lý" not in joined and "japonica" not in joined, f"1928 taxonomy leaked into soil amendment: {joined}"


def test_w3_t3_16_blocks_1928_indica_japonica_in_soil_query() -> None:
    fw = af.format_web_answer(
        "Bón vôi, phân lân và cày sâu cải tạo đất phèn cho cây lúa như thế nào?",
        "",
        mode_used="local",
        refused=False,
        entities=[{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}],
        facts=[
            {
                "fact_id": "step:test",
                "fact_type": "BuocCanhTac",
                "subject_name": "Lúa",
                "phase": "bon_phan",
                "summary": "Bón lót phân lân kết hợp vôi bột để cải tạo đất phèn.",
            },
        ],
        relationships=[],
        text_units=[
            {
                "unit_id": "u:62:0004",
                "page_title": "Lúa",
                "clean_text": "Năm 1928 – 1930, các nhà nghiên cứu Nhật Bản đã đưa lúa trồng thành 2 loại phụ: “indica” và “japonica” trên cơ sở phân bố địa lý và phản ứng huyết thanh (Serological reaction).",
            },
        ],
        rejected_units=[],
        communities=[],
    )
    joined = " ".join(fw["summary_paragraphs"]).lower()
    assert "japonica" not in joined and "phân bố địa lý" not in joined and "serological" not in joined


def test_w3_t3_18_cross_crop_alias_matching_luan_canh() -> None:
    fw = af.format_web_answer(
        "Cây đậu phộng có thể luân canh với những cây gì?",
        "",
        mode_used="local",
        refused=False,
        entities=[
            {"entity_key": "caytrong:lac", "label": "CayTrong", "ten": "Lạc", "cach_goi": ["đậu phộng"]},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
        ],
        facts=[],
        relationships=[
            {
                "src_key": "caytrong:lua",
                "src_name": "Lúa",
                "src_labels": ["CayTrong"],
                "rel_type": "LUAN_CANH_VOI",
                "dst_key": "caytrong:lac",
                "dst_name": "Lạc",
                "dst_labels": ["CayTrong"],
            },
        ],
        text_units=[],
        rejected_units=[],
        communities=[],
    )
    joined = " ".join(fw["summary_paragraphs"])
    assert "Lúa" in joined, f"missed LUAN_CANH_VOI match via alias đậu phộng -> Lạc: {joined}"


def test_w3_t4_24_parent_crop_noise_keeps_unrelated_crop_and_chua_hoat_chat() -> None:
    scope = af._build_plant_scope(
        "So sánh vitamin của bưởi và xoài tượng",
        entities=[
            {"entity_key": "caytrong:buoi", "label": "CayTrong", "ten": "Bưởi", "cach_goi": []},
            {"entity_key": "giongcay:xoai_tuong", "label": "GiongCay", "ten": "Xoài tượng", "cach_goi": []},
            {"entity_key": "caytrong:xoai", "label": "CayTrong", "ten": "Xoài", "cach_goi": []},
        ],
        relationships=[
            {"src_key": "caytrong:xoai", "src_name": "Xoài", "src_labels": ["CayTrong"],
             "rel_type": "BAO_GOM", "dst_key": "giongcay:xoai_tuong", "dst_name": "Xoài tượng", "dst_labels": ["GiongCay"]},
        ],
    )
    assert "bưởi" not in scope["parent_crop_noise"], f"unrelated CayTrong Bưởi wrongly marked parent_crop_noise: {scope['parent_crop_noise']}"
    assert "xoài" in scope["parent_crop_noise"] or "xoài" in scope["crop_surfaces"]


def test_w3_v711_pipeline_fixes_bugs() -> None:
    # 1) is_symptom_only_query must be False when user asks to treat ("trị", "chữa", "phòng trị")
    assert is_symptom_only_query("Triệu chứng bệnh đạo ôn và trị bằng thuốc nào?", ["saubenh:benh_dao_on"]) is False
    assert is_symptom_only_query("Triệu chứng bệnh đạo ôn là gì và chữa sao?", ["saubenh:benh_dao_on"]) is False
    assert is_symptom_only_query("Triệu chứng bệnh đạo ôn trên lúa là gì?", ["saubenh:benh_dao_on"]) is True

    # 2) build_pure_active_composition_answer must bail when query asks treatment/legality
    rels = [{"predicate": "chua_hoat_chat", "subject_key": "sanphamvattu:beam_75wp", "object_key": "hoatchatduongchat:tricyclazole"}]
    ents = [{"entity_key": "sanphamvattu:beam_75wp", "label": "SanPhamVatTu", "ten": "Beam 75WP"}]
    assert build_pure_active_composition_answer("Beam 75WP chứa hoạt chất gì và có bị cấm không?", ents, rels, True) is None
    assert build_pure_active_composition_answer("Beam 75WP chứa hoạt chất gì để trị đạo ôn?", ents, rels, True) is None

    # 3) normalize_salinity_and_numeric_bound: "1.200" thousands separator & ALL % -> ‰
    _txt1, num1 = normalize_salinity_and_numeric_bound("1.200 kg/ha", unit_raw="kg/ha")
    assert num1 == 1200.0, f"expected 1200.0, got {num1}"
    txt2, _num2 = normalize_salinity_and_numeric_bound("2% đến 4%", context="độ mặn nước tưới", trait="Chịu mặn")
    assert "%" not in txt2 and txt2.count("‰") == 2, f"expected both % converted to ‰, got {txt2!r}"


def test_w3_scale_explainer_nested_parens_and_muc() -> None:
    out = annotate_agronomic_scale("Phản ứng bệnh đạo ôn", "cấp 1 (tốt (rất kháng))")
    assert "cấp 1" in out
    # "hạn mức 2" / "định mức 2" must NOT be annotated as disease grade
    assert annotate_agronomic_scale("Định mức phân bón", "định mức 2") == "định mức 2"
