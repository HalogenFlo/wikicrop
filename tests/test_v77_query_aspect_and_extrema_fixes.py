"""Regression tests for v7.7 compositional extrema, crop-neutral templates,
aspect-level epistemic honesty, and ego-subgraph aspect pruning."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from wikicrop_kg.graph.global_analytics import (
    _detect_quant_extrema_query,
    _normalize_extrema_metric_value,
    classify_global_analytical_intent,
)
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer, _score_evidence_text
from wikicrop_kg.web.answer_formatter import _build_variety_recommendation_answer, format_web_answer
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer


def _make_local_client() -> TestClient:
    idx = LocalGraphRAGIndex(Path("data/graphrag_index_v60"))
    rag = WikiCropGraphRAG(
        neo4j_driver=None,
        neo4j_database="neo4j",
        local_index=idx,
        transport=OfflineEvidenceSynthesizer(),
    )
    app = create_app(engine=rag, explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=False)
    return TestClient(app)


def test_compositional_quant_extrema_polarity_and_units() -> None:
    assert _detect_quant_extrema_query("mía nào có sản lượng tốt nhất") == ("nang_suat", False)
    assert _detect_quant_extrema_query("giống lúa nào dài ngày nhất") == ("thoi_gian_sinh_truong", False)
    assert _detect_quant_extrema_query("giống ngô nào thu hoạch nhanh nhất") == ("thoi_gian_sinh_truong", True)
    assert _detect_quant_extrema_query("giống bưởi nào ngọt nhất") == ("do_ngot", False)
    assert _detect_quant_extrema_query("giống đậu tương nào hàm lượng protein cao nhất") == ("ham_luong_protein", False)
    assert _detect_quant_extrema_query("giống lạc nào hàm lượng dầu tốt nhất") == ("ham_luong_dau", False)
    # Dual sensory + yield must stay in hybrid dual-superlative recommender, not single-axis global extrema
    assert _detect_quant_extrema_query("sầu riêng nào ngon nhất và năng suất cao nhất") is None

    # Perennial / seasonal yield units normalize cleanly
    assert _normalize_extrema_metric_value(20.0, "tấn/ha/năm", "nang_suat") == (20.0, "tấn/ha")
    assert _normalize_extrema_metric_value(150.0, "tấn/ha/vụ", "nang_suat") == (150.0, "tấn/ha")
    assert _normalize_extrema_metric_value(65.0, "tạ/ha/vụ", "nang_suat") == (6.5, "tấn/ha")
    assert _normalize_extrema_metric_value(42.0, "%", "ham_luong_protein") == (42.0, "%")
    assert _normalize_extrema_metric_value(12.5, "°Brix", "do_ngot") == (12.5, "°Brix")


def test_metric_entity_collision_does_not_block_extrema() -> None:
    ents = [
        {"entity_key": "caytrong:dau_tuong", "label": "CayTrong", "ten": "Đậu tương"},
        {"entity_key": "hoatchatduongchat:protein", "label": "HoatChatDuongChat", "ten": "protein"},
    ]
    intent = classify_global_analytical_intent("giống đậu tương nào hàm lượng protein cao nhất", entities=ents)
    assert intent.kind == "quantitative_extrema"
    assert intent.metric_focus == "ham_luong_protein"
    assert intent.target_crop_key == "caytrong:dau_tuong"
    assert intent.want_min is False

    pest_intent = classify_global_analytical_intent(
        "bệnh nào nguy hiểm nhất trên cây lúa?",
        entities=[{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
    )
    assert pest_intent.kind == "pest_disease_ranking"
    assert pest_intent.sub_filter == "disease_only"
    assert pest_intent.target_crop_key == "caytrong:lua"


def test_variety_recommendation_uses_crop_neutral_template() -> None:
    facts = [
        {
            "subject_key": "giongcay:mia_k95_156",
            "subject_name": "Mía K95-156",
            "crop_name": "Mía",
            "trait_family": "pham_chat_cam_quan",
            "trait_name": "Chất lượng",
            "raw_value": "khá tốt",
            "unit_raw": "",
            "evidence": [{"unit_id": "u:1"}],
        },
        {
            "subject_key": "giongcay:mia_f156",
            "subject_name": "Mía F156",
            "crop_name": "Mía",
            "trait_family": "pham_chat_cam_quan",
            "trait_name": "Cứng cây",
            "raw_value": "cứng",
            "unit_raw": "",
            "evidence": [{"unit_id": "u:2"}],
        },
        {
            "subject_key": "giongcay:mia_k95_156",
            "subject_name": "Mía K95-156",
            "crop_name": "Mía",
            "trait_family": "nang_suat",
            "trait_name": "Năng suất",
            "raw_value": "100",
            "unit_raw": "tấn/ha",
            "gia_tri_max": 100.0,
            "evidence": [{"unit_id": "u:1"}],
        },
    ]
    sents, specs = _build_variety_recommendation_answer(
        facts,
        ["pham_chat_cam_quan", "nang_suat"],
        {"crop_surfaces": {"mía"}, "variety_surfaces": set(), "parent_crop_noise": set(), "is_cross_crop": False},
        [],
        query="giống mía nào ngon nhất và năng suất cao nhất",
    )
    joined = " ".join(sents)
    assert "chất lượng gạo" not in joined.lower()
    assert "phẩm chất cảm quan" in joined.lower()
    assert "Mía F156" not in joined.split("năng suất cao nhất")[0]
    assert all(sp["label"] != "Chất lượng cơm" for sp in specs)


def test_synthesizer_prefers_non_numeric_aspect_rule_over_random_numbers() -> None:
    q_toks = {"trồng", "xen", "canh", "vườn", "bưởi", "da", "xanh"}
    sc_rule = _score_evidence_text(
        "Chọn giống bưởi da xanh thuần, ưu tiên trồng cây bưởi chiết, không trồng xen các loại cây có múi khác để tránh thụ phấn chéo.",
        q_toks,
        [q_toks],
        set(),
        False,
        anchor_surfaces=["bưởi da xanh"],
        has_cult_intent=True,
    )
    sc_num = _score_evidence_text(
        "Khó áp dụng cho cây bưởi đã nhiều năm tuổi, cây cao trên 3 mét, già cỗi. Năm 2018, bưởi da xanh được cấp chỉ dẫn địa lý.",
        q_toks,
        [q_toks],
        set(),
        False,
        anchor_surfaces=["bưởi da xanh"],
        has_cult_intent=True,
    )
    assert sc_rule > sc_num


def test_aspect_honesty_keeps_refused_false_for_in_corpus_variety() -> None:
    out = format_web_answer(
        "Lúa ST25 trồng xen canh với cây gì?",
        "Sau khi thu hoạch, không nên phơi lúa quá lâu ngoài nắng gắt.",
        entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "exact_match": True}],
        facts=[
            {
                "fact_type": "BuocCanhTac",
                "subject_key": "giongcay:lua_st25",
                "subject_name": "Lúa ST25",
                "phase": "thu_hoach",
                "summary": "Sau khi thu hoạch, không nên phơi lúa quá lâu ngoài nắng gắt.",
            }
        ],
        relationships=[],
        text_units=[],
    )
    joined = " ".join(out["summary_paragraphs"]).lower()
    assert "chưa ghi nhận" in joined
    assert "trồng xen" in joined
    assert "phơi lúa" not in joined


def test_live_local_api_screenshot_and_sibling_queries() -> None:
    if not Path("data/graphrag_index_v60/entities.jsonl").is_file():
        return
    with _make_local_client() as client:
        # Screenshot 1: intercropping on Bưởi da xanh (no vitamin/weight-loss/DOI_CHUNG_VOI leakage)
        r1 = client.post("/api/ask", json={"query": "Trồng xen canh trên vườn bưởi da xanh là gì?", "use_local_ai": False})
        assert r1.status_code == 200
        d1 = r1.json()
        txt1 = " ".join(d1.get("summary_paragraphs") or []).lower()
        assert "không trồng xen" in txt1
        assert "thụ phấn chéo" in txt1
        assert "cao trên 3 mét" not in txt1
        assert all(
            rel.get("rel_type") not in {"DUNG_DE", "CUNG_CAP_DUONG_CHAT", "DOI_CHUNG_VOI"}
            for rel in (d1.get("relationships") or [])
        )
        assert any((s.get("unit_id") or s.get("source_id")) == "u:5:0008" for s in (d1.get("source_excerpts") or []))

        # Screenshot 2: sugarcane yield superlative (no rice template!)
        r2 = client.post("/api/ask", json={"query": "mía nào có sản lượng tốt nhất", "use_local_ai": False})
        assert r2.status_code == 200
        d2 = r2.json()
        txt2 = " ".join(d2.get("summary_paragraphs") or []).lower()
        assert "chất lượng gạo" not in txt2
        assert "ku 60-3" in txt2 or "suphanburi" in txt2 or "150" in txt2 or "155" in txt2

        # Longest growth duration must NOT invert to shortest, truncate lead sentence, or claim Lúa has no varieties
        r3 = client.post("/api/ask", json={"query": "giống lúa nào dài ngày nhất", "use_local_ai": False})
        assert r3.status_code == 200
        d3 = r3.json()
        txt3 = " ".join(d3.get("summary_paragraphs") or []).lower()
        assert "chưa ghi nhận danh sách giống con" not in txt3
        assert "huyết rồng" in txt3 or "nàng thơm" in txt3 or "nàng hương" in txt3 or "180" in txt3 or "165" in txt3

        # Single-crop pest ranking with bare "sâu"
        rp = client.post("/api/ask", json={"query": "sâu nào gây hại phổ biến nhất trên cây bưởi?", "use_local_ai": False})
        assert rp.status_code == 200
        dp = rp.json()
        assert dp.get("refused") is False
        assert dp.get("mode_used") == "global"
        assert "bưởi" in " ".join(dp.get("summary_paragraphs") or []).lower()

        # Specific cultivation phase: density/spacing on Bưởi da xanh (no vitamin/disease noise edges)
        rm = client.post("/api/ask", json={"query": "mật độ trồng bưởi da xanh là bao nhiêu?", "use_local_ai": False})
        assert rm.status_code == 200
        dm = rm.json()
        txtm = " ".join(dm.get("summary_paragraphs") or []).lower()
        assert "500-600 cây/ha" in txtm
        assert "4m" in txtm
        assert all(
            rel.get("rel_type") not in {"DUNG_DE", "CUNG_CAP_DUONG_CHAT", "BI_HAI_BOI", "SU_DUNG_VAT_TU"}
            for rel in (dm.get("relationships") or [])
        )

        # Spacing on Sầu riêng Ri6 must NOT leak "tỷ lệ hạt lép: khoảng 40%" or bio trivia
        rr = client.post("/api/ask", json={"query": "khoảng cách trồng sầu riêng Ri6 là bao nhiêu?", "use_local_ai": False})
        assert rr.status_code == 200
        dr = rr.json()
        txtr = " ".join(dr.get("summary_paragraphs") or []).lower()
        assert dr.get("refused") is False
        assert "hạt lép" not in txtr
        assert "ông sáu ri" not in txtr
        assert any(tok in txtr for tok in ("chưa ghi nhận", "6,5 x 7", "8 x 8"))

        # Narrow unrecorded aspects on in-corpus ST25 keep refused=False and answer honestly with 0 noise edges
        for q_unrec in (
            "lúa ST25 trồng xen canh với cây gì?",
            "Gốc ghép cho lúa ST25 là gì?",
            "thời gian cách ly khi phun thuốc trên lúa ST25 là bao lâu?",
        ):
            ru = client.post("/api/ask", json={"query": q_unrec, "use_local_ai": False})
            assert ru.status_code == 200
            du = ru.json()
            assert du.get("refused") is False
            assert "chưa ghi nhận" in " ".join(du.get("summary_paragraphs") or []).lower()
            assert len(du.get("relationships") or []) == 0

        # Taxonomy query from earlier screenshot
        r4 = client.post(
            "/api/ask",
            json={"query": "Bưởi da xanh thuộc họ thực vật nào và danh pháp khoa học là gì?", "use_local_ai": False},
        )
        assert r4.status_code == 200
        d4 = r4.json()
        txt4 = " ".join(d4.get("summary_paragraphs") or []).lower()
        assert "rutaceae" in txt4
        assert "citrus maxima" in txt4


def test_concrete_entity_label_strips_neo4j_superclass_labels() -> None:
    from wikicrop_kg.graph.graphrag_index import _concrete_entity_label

    assert _concrete_entity_label({"nhan": ["ThucTheCayTrong", "GiongCay"]}) == "GiongCay"
    assert _concrete_entity_label({"nhan": ["KhaiNiemMien", "CongDungSanPham"]}) == "CongDungSanPham"
    assert _concrete_entity_label({"label": "KhaiNiemMien", "nhan": ["KhaiNiemMien", "DieuKienMoiTruong"]}) == "DieuKienMoiTruong"
    assert _concrete_entity_label({"sub_label": "CayTrong", "nhan": ["ThucTheCayTrong", "CayTrong"]}) == "CayTrong"


def test_intercropping_drops_neo4j_multilabel_superclass_noise_chips() -> None:
    class _StubEngine:
        local_index = None
        embed_query_fn = None
        embed_backend = ""

        def answer(self, query: str, **_kwargs: object) -> dict[str, object]:
            return {
                "query": query,
                "mode_used": "local",
                "answer": "Bưởi da xanh: Chọn giống bưởi da xanh thuần, ưu tiên trồng cây bưởi chiết, không trồng xen các loại cây có múi khác để tránh thụ phấn chéo.",
                "context": {
                    "entities": [
                        {"entity_key": "giongcay:buoi_da_xanh", "nhan": ["ThucTheCayTrong", "GiongCay"], "ten": "Bưởi da xanh", "exact_match": True},
                        {"entity_key": "congdungsanpham:giam_can", "nhan": ["KhaiNiemMien", "CongDungSanPham"], "ten": "Đốt cháy mỡ thừa, hỗ trợ giảm cân"},
                        {"entity_key": "dieukienmoitruong:tang_sinh_phen", "nhan": ["KhaiNiemMien", "DieuKienMoiTruong"], "ten": "tầng sinh phèn"},
                    ],
                    "relationships": [
                        {
                            "src_key": "giongcay:buoi_da_xanh",
                            "src_name": "Bưởi da xanh",
                            "src_labels": ["ThucTheCayTrong", "GiongCay"],
                            "rel_type": "DUNG_DE",
                            "dst_key": "congdungsanpham:giam_can",
                            "dst_name": "Đốt cháy mỡ thừa, hỗ trợ giảm cân",
                            "dst_labels": ["KhaiNiemMien", "CongDungSanPham"],
                        },
                        {
                            "src_key": "giongcay:buoi_da_xanh",
                            "src_name": "Bưởi da xanh",
                            "src_labels": ["ThucTheCayTrong", "GiongCay"],
                            "rel_type": "NHAY_CAM_VOI",
                            "dst_key": "dieukienmoitruong:tang_sinh_phen",
                            "dst_name": "tầng sinh phèn",
                            "dst_labels": ["KhaiNiemMien", "DieuKienMoiTruong"],
                        },
                    ],
                    "facts": [
                        {
                            "fact_id": "step:blk:5:001:0",
                            "fact_type": "BuocCanhTac",
                            "subject_key": "giongcay:buoi_da_xanh",
                            "subject_name": "Bưởi da xanh",
                            "phase": "cham_soc",
                            "summary": "Chọn giống bưởi da xanh thuần, ưu tiên trồng cây bưởi chiết, không trồng xen các loại cây có múi khác để tránh thụ phấn chéo.",
                            "evidence": [{"unit_id": "u:5:0008", "page_title": "Bưởi da xanh", "quote": "không trồng xen"}],
                        }
                    ],
                    "text_units": [],
                },
                "citations": [],
            }

    app = create_app(engine=_StubEngine(), explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=False)  # type: ignore[arg-type]
    with TestClient(app) as client:
        d = client.post("/api/ask", json={"query": "Trồng xen canh trên vườn bưởi da xanh là gì?", "use_local_ai": False}).json()
    assert d["refused"] is False
    assert d["relationships"] == []
    ent_labels = {str(e.get("label") or "") for e in (d.get("entities") or [])}
    assert "KhaiNiemMien" not in ent_labels
    assert "CongDungSanPham" not in ent_labels
    assert "DieuKienMoiTruong" not in ent_labels
    assert len(d.get("entities") or []) == 1
    assert "không trồng xen" in " ".join(d.get("summary_paragraphs") or []).lower()
