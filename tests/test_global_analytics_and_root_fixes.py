"""Kiểm thử hồi quy & chức năng cho Global Analytics, lọc phạm vi thực thể ST25, planner, tabular scoping, OOD và v5.7 gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

from fastapi.testclient import TestClient

from wikicrop_kg.graph.global_analytics import (
    classify_global_analytical_intent,
    classify_saubenh_kind,
    execute_global_analytics_local,
)
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer, _split_table_aware_units
from wikicrop_kg.local_ai.planner import restore_kg_entities_from_raw
from wikicrop_kg.web.answer_formatter import format_web_answer
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

_V57_INDEX_DIR = Path("data/graphrag_index_v57")


def _load_v57_engine() -> WikiCropGraphRAG:
    idx = LocalGraphRAGIndex(_V57_INDEX_DIR)
    return WikiCropGraphRAG(local_index=idx, transport=OfflineEvidenceSynthesizer())


class _EmptyDriver:
    class _Sess:
        def __enter__(self) -> _EmptyDriver._Sess:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, *_args: object, **_kwargs: object) -> Any:
            class _Res:
                def data(self) -> list[dict[str, Any]]:
                    return []

                def single(self) -> None:
                    return None

            return _Res()

    def session(self, **_kwargs: object) -> _EmptyDriver._Sess:
        return self._Sess()


class _OfflineSLM:
    def is_available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {"enabled": False, "available": False}


def test_saubenh_kind_separation() -> None:
    assert classify_saubenh_kind("Bệnh đạo ôn") == "disease"
    assert classify_saubenh_kind("Bệnh đốm lá") == "disease"
    assert classify_saubenh_kind("nấm Fusarium") == "disease"
    assert classify_saubenh_kind("Sâu đục thân") == "pest"
    assert classify_saubenh_kind("Rầy nâu") == "pest"
    assert classify_saubenh_kind("sâu cuốn lá") == "pest"
    assert classify_saubenh_kind("Bọ trĩ") == "pest"
    assert classify_saubenh_kind("sâu bệnh hại") == "other"


def test_global_intent_routing_no_crop_group_hijack() -> None:
    i1 = classify_global_analytical_intent("bệnh nào nguy hiểm nhất đối với cây trồng")
    assert i1.kind == "pest_disease_ranking"
    assert i1.sub_filter == "disease_only"
    assert i1.is_subjective_superlative is True

    i2 = classify_global_analytical_intent("sâu hại nào phổ biến nhất trên cây trồng")
    assert i2.kind == "pest_disease_ranking"
    assert i2.sub_filter == "pest_only"

    i3 = classify_global_analytical_intent("hoạt chất thuốc BVTV nào được sử dụng nhiều nhất")
    assert i3.kind == "material_ranking"

    i4 = classify_global_analytical_intent("họ thực vật nào có nhiều cây trồng nhất trong WikiCrop")
    assert i4.kind == "taxonomy_ranking"
    assert i4.sub_filter == "ho"

    i5 = classify_global_analytical_intent("viện nào chọn tạo nhiều giống nhất")
    assert i5.kind == "author_origin_ranking"
    assert i5.sub_filter == "author"

    i6 = classify_global_analytical_intent("Các nhóm cây trồng chính trong WikiCrop")
    assert i6.kind == "crop_groups_overview"


def test_most_dangerous_disease_end_to_end_v57() -> None:
    eng = _load_v57_engine()
    res = eng.answer("bệnh nào nguy hiểm nhất đối với cây trồng", mode="global", top_k=26, include_context=True)
    assert res["mode_used"] == "global"
    assert res["refused"] is False
    assert "13 nhóm canh tác chính" not in res["answer"]
    assert "không có một thang điểm định lượng duy nhất" in res["answer"].lower()
    assert len(res["citations"]) >= 1

    ga = res["context"]["global_analytics"]
    assert ga["intent_kind"] == "pest_disease_ranking"
    assert ga["sub_filter"] == "disease_only"
    names = [x["ten"] for x in ga["ranked_items"]]
    assert any(n in names for n in ("Bệnh gỉ sắt", "Bệnh phấn trắng", "Bệnh đốm lá", "Bệnh thán thư", "Bệnh đạo ôn"))
    for forbidden_pest in ("Sâu đục thân", "Rầy nâu", "Bọ trĩ", "Sâu cuốn lá", "Rệp"):
        assert forbidden_pest not in names

    # Xác nhận qua FastAPI /api/ask
    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_EmptyDriver(), "test"),
        local_ai_backend=_OfflineSLM(),
    )
    resp = TestClient(app).post("/api/ask", json={"query": "bệnh nào nguy hiểm nhất đối với cây trồng", "mode": "global", "top_k": 26})
    assert resp.status_code == 200
    body = resp.json()
    joined = " ".join(body["summary_paragraphs"])
    assert "13 nhóm canh tác chính" not in joined
    assert "Cây lương thực" not in joined or "Bệnh " in joined
    assert len(body["key_specs"]) >= 5
    assert all("Bệnh" in sp["subject"] or "Nấm" in sp["subject"] or "Thối" in sp["subject"] or "Héo" in sp["subject"] or "Đốm" in sp["subject"] or "Đạo" in sp["subject"] or "Khô" in sp["subject"] or "Gỉ" in sp["subject"] or "Phấn" in sp["subject"] or "Sương" in sp["subject"] or "Lở" in sp["subject"] or "Vàng" in sp["subject"] for sp in body["key_specs"][:5])


def test_st25_disease_profile_clean_scope_and_formatter() -> None:
    # Kiểm thử planner không nối đuôi `(Lúa ST25)` khi câu đã chứa `ST25`
    restored = restore_kg_entities_from_raw(
        "các loại bệnh của st25 cần lưu ý",
        "Các loại bệnh của ST25 cần lưu ý?",
        entity_map={"lua st25": "Lúa ST25", "st25": "Lúa ST25"},
    )
    assert "(Lúa ST25)" not in restored
    assert "Lúa ST25" in restored

    # Kiểm thử app.py + answer_formatter lọc sạch giống/bệnh ngoại lai & metadata infobox thô
    mock_res = {
        "mode_used": "hybrid",
        "answer": "Lúa ST25: Mặc dù ST25 là giống lúa chống bệnh chịu sâu bệnh tốt. | Bệnh do vi khuẩn gây ra và phát triển mạnh. | Lúa ST25 kháng Bệnh đạo ôn. | Lúa ST25 kháng Bệnh bạc lá. | TenGiong: ST25.",
        "refused": False,
        "citations": [],
        "entities_used": ["Lúa ST25"],
        "communities_used": [],
        "context": {
            "mode_used": "hybrid",
            "entities": [
                {"entity_key": "variety:lua:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
                {"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
                {"entity_key": "variety:lua:lua_hd16", "label": "GiongCay", "ten": "Lúa HD16", "cach_goi": []},
                {"entity_key": "variety:lua:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": []},
                {"entity_key": "saubenh:benh_thoi_do", "label": "SauBenh", "ten": "Bệnh thối đỏ", "cach_goi": []},
                {"entity_key": "saubenh:benh_loet_la", "label": "SauBenh", "ten": "Bệnh loét lá", "cach_goi": []},
            ],
            "relationships": [
                {"src_key": "variety:lua:lua_st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:benh_dao_on", "dst_name": "Bệnh đạo ôn", "dst_labels": ["SauBenh"]},
                {"src_key": "variety:lua:lua_st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:benh_bac_la", "dst_name": "Bệnh bạc lá", "dst_labels": ["SauBenh"]},
                {"src_key": "crop:lua:oryza_sativa", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BAO_GOM", "dst_key": "variety:lua:lua_st25", "dst_name": "Lúa ST25", "dst_labels": ["GiongCay"]},
                {"src_key": "crop:lua:oryza_sativa", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:benh_lua_von", "dst_name": "Bệnh lúa von", "dst_labels": ["SauBenh"]},
                {"src_key": "variety:lua:lua_hd16", "src_name": "Lúa HD16", "src_labels": ["GiongCay"], "rel_type": "CO_NGUON_GOC_TU", "dst_key": "variety:lua:238h", "dst_name": "238H", "dst_labels": ["GiongCay"]},
                {"src_key": "variety:lua:lua_om8", "src_name": "Lúa OM8", "src_labels": ["GiongCay"], "rel_type": "CO_NGUON_GOC_TU", "dst_key": "variety:lua:basmati", "dst_name": "Basmati", "dst_labels": ["GiongCay"]},
            ],
            "facts": [
                {"fact_id": "obs:1", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Chiều cao cây", "raw_value": "105 – 110", "unit_raw": "cm"},
                {"fact_id": "obs:2", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Dạng lá", "raw_value": "lá đứng", "unit_raw": ""},
                {"fact_id": "obs:3", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Kháng bệnh đạo ôn", "raw_value": "cấp 2", "unit_raw": ""},
            ],
            "text_units": [],
            "communities": [],
        },
    }

    class _MockEng:
        def answer(self, *_args: object, **_kwargs: object) -> dict[str, Any]:
            return mock_res

    app = create_app(
        engine=_MockEng(),
        explorer=Neo4jExplorer(_EmptyDriver(), "test"),
        local_ai_backend=_OfflineSLM(),
    )
    resp = TestClient(app).post("/api/ask", json={"query": "các loại bệnh của st25 cần lưu ý", "mode": "hybrid", "top_k": 12})
    assert resp.status_code == 200
    body = resp.json()

    # Entity chips & graph sạch
    ent_names = [e["ten"] for e in body["entities"]]
    assert ent_names[0] == "Lúa ST25"
    for bad in ("Lúa HD16", "Lúa OM5451", "Bệnh thối đỏ", "Bệnh loét lá"):
        assert bad not in ent_names
    rel_nodes = {r["src_name"] for r in body["relationships"]} | {r["dst_name"] for r in body["relationships"]}
    for bad_node in ("Lúa HD16", "Lúa OM8", "Basmati", "238H"):
        assert bad_node not in rel_nodes

    # Summary sạch metadata thô & nêu đúng bệnh ST25
    prose = " ".join(body["summary_paragraphs"])
    assert "TenGiong:" not in prose
    assert "Bệnh do vi khuẩn" not in prose
    assert "Bệnh đạo ôn" in prose
    assert "Bệnh bạc lá" in prose

    # key_specs không lẫn Chiều cao cây / Dạng lá
    spec_labels = [s["label"] for s in body["key_specs"]]
    assert "Chiều cao cây" not in spec_labels
    assert "Dạng lá" not in spec_labels
    assert any("Kháng" in lbl or "Bệnh" in lbl for lbl in spec_labels)


def test_tabular_row_scoping_and_synthesizer() -> None:
    chunk = (
        "STT: 34 | Tên giống lúa: Lúa OM19 | Thời gian sinh trưởng: 95 ngày | Năng suất: 6 tấn/ha | "
        "STT: 42 | Tên giống lúa: Lúa OM5451 | Thời gian sinh trưởng: 95-100 ngày | Năng suất: 7-8 tấn/ha"
    )
    rows = _split_table_aware_units(chunk)
    assert len(rows) == 2
    synth = OfflineEvidenceSynthesizer()
    prompt = json.dumps({
        "query": 'Thông số năng suất đối với "Lúa OM5451"?',
        "mode_used": "local",
        "entities": [{"entity_key": "variety:lua:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]}],
        "facts": [],
        "relationships": [],
        "text_units": [{"unit_id": "u:1", "page_title": "Danh sách giống lúa", "clean_text": chunk}],
        "communities": [],
    }, ensure_ascii=False)
    raw, *_ = synth.extract_raw(prompt, "", {})
    ans = json.loads(raw)["answer"]
    assert "OM5451" in ans
    assert "OM19" not in ans


def test_global_lua_does_not_leak_lua_mien_and_ood_refusal() -> None:
    from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

    class _StubVer:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định") -> PremiseCheckResult:
            bad = "cưa đốn toàn bộ thân gỗ" in query.lower() or "ngập nước liên tục trên ruộng khoai lang" in query.lower()
            return PremiseCheckResult(bad, "FALSE_PREMISE" if bad else "VALID", "stub" if bad else "", used_slm=True)

    eng = _load_v57_engine()
    eng.premise_verifier = _StubVer()
    ans_lua = eng.answer(
        'Tổng hợp bức tranh đa trang về cây "lúa": các giống tiêu biểu, chỉ tiêu sinh trưởng và năng suất, sâu bệnh chính và khuyến cáo canh tác nổi bật là gì?',
        mode="global",
        top_k=12,
        include_context=True,
    )
    assert "Oryza sativa" in ans_lua["answer"]
    assert "Lúa miến" not in ans_lua["answer"]

    for ood_q in (
        "Khoảng cách trồng và độ pH đất lý tưởng cho ruộng Măng tây xanh đạt năng suất cao là bao nhiêu?",
        "Chu kỳ khai thác vỏ Quế Trà My thương phẩm đạt hàm lượng tinh dầu cao là bao nhiêu năm sau trồng?",
        "Liều lượng bón phân và kỹ thuật thu hoạch cụm hoa Atiso Đà Lạt để đạt chất lượng dược liệu là gì?",
        "Khi cưa đốn toàn bộ thân gỗ chính của cây Ngô bắp để nuôi chồi gốc tái sinh vụ sau cần chừa lại bao nhiêu cm?",
        "Biện pháp đánh rãnh giữ ngập nước liên tục trên ruộng Khoai lang trong suốt thời gian nuôi trái trên cành gồm những bước nào?",
    ):
        r = eng.answer(ood_q, mode="hybrid", top_k=8)
        assert r["refused"] is True, f"Should refuse OOD/false-premise query: {ood_q} -> {r['answer'][:120]}"


def test_global_other_analytics_and_positive_control() -> None:
    idx = LocalGraphRAGIndex(_V57_INDEX_DIR)
    for q, expected_kind in [
        ("sâu hại nào phổ biến nhất trên cây trồng", "pest_disease_ranking"),
        ("hoạt chất thuốc BVTV nào được sử dụng nhiều nhất", "material_ranking"),
        ("họ thực vật nào có nhiều cây trồng nhất trong WikiCrop", "taxonomy_ranking"),
        ("viện nào chọn tạo nhiều giống nhất", "author_origin_ranking"),
    ]:
        intent = classify_global_analytical_intent(q)
        assert intent.kind == expected_kind
        res = execute_global_analytics_local(idx, intent, q, limit=5)
        assert res is not None and len(res["ranked_items"]) >= 3

    # Positive control cho bảng nhóm cây
    fmt = format_web_answer(
        "Các nhóm cây trồng chính trong WikiCrop",
        "Tổng quan.",
        mode_used="global",
        crop_groups=[{"key": "group:lua", "ten": "Cây lương thực", "crop_count": 31, "variety_count": 295, "sample_crops": ["Lúa"]}],
    )
    assert any("Cây lương thực" in p for p in fmt["summary_paragraphs"])


def test_graph_entity_scoping_across_local_index_queries() -> None:
    idx = LocalGraphRAGIndex(_V57_INDEX_DIR)
    dim = int(idx.unit_embeddings.shape[1]) if idx.unit_embeddings.ndim == 2 else 384
    eng = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=lambda q: [0.0] * dim,
        transport=OfflineEvidenceSynthesizer(),
    )
    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_EmptyDriver(), "test"),
        local_ai_backend=_OfflineSLM(),
    )
    client = TestClient(app)

    # 1) "liệt kê các loại bệnh của st25": không lọt Kê Ý/chân vịt/ngón, hub đúng là Lúa ST25
    r1 = client.post("/api/ask", json={"query": "liệt kê các loại bệnh của st25", "use_local_ai": False}).json()
    assert r1["primary_entity_key"] == "variety:lua:lua_st25"
    assert r1["graph_mode"] == "entity_focus"
    ent1 = [e["ten"] for e in r1["entities"]]
    assert ent1[0] == "Lúa ST25"
    for bad in ("Kê Ý", "Kê chân vịt", "Kê ngón", "Kê nhỏ", "Kê proso"):
        assert bad not in ent1

    # 2) "bệnh phấn trắng gây hại cây nào": không lọt Mè trắng (alias "Trắng"), hub đúng là Bệnh phấn trắng
    r2 = client.post("/api/ask", json={"query": "bệnh phấn trắng gây hại cây nào", "use_local_ai": False}).json()
    assert r2["primary_entity_key"] == "saubenh:benh_phan_trang"
    assert r2["graph_mode"] == "entity_focus"
    assert "Mè trắng" not in [e["ten"] for e in r2["entities"]]
    assert r2["relationships"]
    assert all(
        x["src_key"] == "saubenh:benh_phan_trang" or x["dst_key"] == "saubenh:benh_phan_trang"
        for x in r2["relationships"]
    )

    # 3) "các giống lúa năng suất cao": không lấy trait hay Lúa HD16/OM8 làm hub, không rò rỉ CO_NGUON_GOC_TU
    r3 = client.post("/api/ask", json={"query": "các giống lúa năng suất cao", "use_local_ai": False}).json()
    assert r3["primary_entity_key"] == "crop:lua:oryza_sativa"
    assert r3["graph_mode"] == "entity_focus"
    assert all(x["rel_type"] != "CO_NGUON_GOC_TU" for x in r3["relationships"])
    assert all(
        x["src_key"] == "crop:lua:oryza_sativa" or x["dst_key"] == "crop:lua:oryza_sativa"
        for x in r3["relationships"]
    )
    rel_nodes_3 = {x["src_name"] for x in r3["relationships"]} | {x["dst_name"] for x in r3["relationships"]}
    assert "Lúa HD16" not in rel_nodes_3
    assert "Lúa OM8" not in rel_nodes_3

    # 4) "hoạt chất azoxystrobin dùng trị bệnh gì": không rò rỉ Bạc hà/Chuối tiêu/Lạc DUNG_DE
    r4 = client.post("/api/ask", json={"query": "hoạt chất azoxystrobin dùng trị bệnh gì", "use_local_ai": False}).json()
    assert r4["primary_entity_key"] == "hoatchatduongchat:azoxystrobin"
    assert r4["graph_mode"] == "entity_focus"
    rel_nodes_4 = {x["src_name"] for x in r4["relationships"]} | {x["dst_name"] for x in r4["relationships"]}
    for bad in ("Bạc hà", "Chuối tiêu", "Sầu Riêng"):
        assert bad not in rel_nodes_4
    assert all(
        x["src_key"] == "hoatchatduongchat:azoxystrobin" or x["dst_key"] == "hoatchatduongchat:azoxystrobin"
        for x in r4["relationships"]
    )

    # 5) "so sánh lúa st24 và st25": không lọt Lúa mì, graph_mode=comparison
    r5 = client.post("/api/ask", json={"query": "so sánh lúa st24 và st25", "use_local_ai": False}).json()
    assert r5["graph_mode"] == "comparison"
    assert "Lúa mì" not in [e["ten"] for e in r5["entities"]]
    assert all(
        x["src_key"] in {"variety:lua:lua_st24", "variety:lua:lua_st25"}
        or x["dst_key"] in {"variety:lua:lua_st24", "variety:lua:lua_st25"}
        for x in r5["relationships"]
    )

    # 6) Global analytics ranking -> graph_mode=analytical_ranking
    r6 = client.post("/api/ask", json={"query": "bệnh nào nguy hiểm nhất đối với cây trồng", "use_local_ai": False}).json()
    assert r6["graph_mode"] == "analytical_ranking"
    assert r6["primary_entity_key"] == ""


def test_neo4j_backend_rescue_homonym_mask_and_no_sibling_explosion() -> None:
    recorded_queries: list[tuple[str, dict[str, Any]]] = []

    class _MockRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

        def single(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

    class _MockSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **kwargs: Any) -> _MockRes:
            recorded_queries.append((cypher, kwargs))
            if "wikicrop_vietnamese_ft" in cypher:
                return _MockRes([
                    {
                        "nhan": ["ThucTheCayTrong", "GiongCay"],
                        "entity_key": "variety:lua:lua_hd16",
                        "ten_chinh": "Lúa HD16",
                        "cach_goi": ["HD16"],
                        "mo_ta": "",
                        "match_score": 5.0,
                    },
                    {
                        "nhan": ["ThucTheCayTrong", "CayTrong"],
                        "entity_key": "crop:dieu:extracted",
                        "ten_chinh": "Điều",
                        "cach_goi": [],
                        "mo_ta": "",
                        "match_score": 4.5,
                    },
                    {
                        "nhan": ["ThucTheCayTrong", "CayTrong"],
                        "entity_key": "crop:ke_y:setaria_italica",
                        "ten_chinh": "Kê Ý",
                        "cach_goi": [],
                        "mo_ta": "",
                        "match_score": 4.2,
                    },
                ])
            if "toLower(coalesce(n.ten" in cypher:
                # Rescue ST25 via exact surface lookup
                if "st25" in [str(x).lower() for x in (kwargs.get("terms") or [])]:
                    return _MockRes([
                        {
                            "nhan": ["ThucTheCayTrong", "GiongCay"],
                            "entity_key": "variety:lua:lua_st25",
                            "ten_chinh": "Lúa ST25",
                            "cach_goi": ["ST25"],
                            "mo_ta": "",
                            "match_score": 10.0,
                        }
                    ])
                return _MockRes([])
            if "MATCH (c:CayTrong)-[:BAO_GOM]->(v:GiongCay)" in cypher:
                return _MockRes([{"crop_key": "crop:lua:oryza_sativa", "ten": "Lúa"}])
            if "NOT type(r) IN ['MO_TA_TRONG'" in cypher:
                return _MockRes([
                    {
                        "src_labels": ["GiongCay"],
                        "src_key": "variety:lua:lua_st25",
                        "src_name": "Lúa ST25",
                        "rel_type": "KHANG",
                        "dst_labels": ["SauBenh"],
                        "dst_key": "saubenh:benh_dao_on",
                        "dst_name": "Bệnh đạo ôn",
                        "props": {},
                    }
                ])
            if "WITH b, r, a" in cypher:
                # Should NOT execute for single-variety ST25 query
                raise AssertionError("2-hop bridge_rows must not execute for single-variety query")
            return _MockRes([])

    class _MockDriver:
        def session(self, **_kwargs: Any) -> _MockSess:
            return _MockSess()

    eng = WikiCropGraphRAG(
        neo4j_driver=_MockDriver(),
        neo4j_database="test",
        embed_query_fn=lambda _q: [0.0] * 16,
        transport=OfflineEvidenceSynthesizer(),
    )
    ctx = eng.retrieve("liệt kê các loại bệnh của st25 và điều kiện trồng", mode="local", top_k=6)
    ent_keys = [e["entity_key"] for e in ctx["entities"]]
    assert ent_keys[0] == "variety:lua:lua_st25"
    assert "variety:lua:lua_hd16" not in ent_keys
    assert "crop:dieu:extracted" not in ent_keys
    assert "crop:ke_y:setaria_italica" not in ent_keys
    assert any(r["src_key"] == "variety:lua:lua_st25" for r in ctx["relationships"])
    # Ensure 1-hop relationship query excluded parent_crop_keys_neo so sibling BAO_GOM edges can't starve LIMIT 60
    rel_calls = [kw for cy, kw in recorded_queries if "NOT type(r) IN ['MO_TA_TRONG'" in cy]
    assert rel_calls and "crop:lua:oryza_sativa" not in rel_calls[0]["entity_keys"]


def test_v652_group_hint_and_homonym_masking() -> None:
    from wikicrop_kg.graph.global_analytics import classify_global_analytical_intent
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms

    intent = classify_global_analytical_intent(
        "Thống kê các loại sâu bệnh hại phổ biến nhất xuất hiện trên nhiều loài cây ăn quả nhất trong toàn bộ kho tri thức."
    )
    assert intent.kind == "pest_disease_ranking"
    assert intent.crop_group_hint == "nhomcay:cay_an_qua_nhiet_doi"

    masked = mask_vi_compound_homonyms("bệnh héo xanh lây lan khoảng cách trồng có trái")
    assert "lan" not in masked.split()
    assert "khoang" not in masked.split()
    assert "trai" not in masked.split()


def test_v655_single_variety_blocks_sibling_pages_and_keeps_requested_specs() -> None:
    fmt = format_web_answer(
        "Lúa ST25 năng suất bao nhiêu tấn/ha và thời gian sinh trưởng bao nhiêu ngày?",
        "ST25 là giống lúa ngắn ngày.",
        mode_used="local",
        entities=[
            {"entity_key": "variety:lua:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
            {"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa"},
        ],
        facts=[
            {
                "fact_id": "f_st25_yield",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "subject_key": "variety:lua:lua_st25",
                "trait_name": "Năng suất",
                "raw_value": "6,5 – 7,0 tấn/ha",
            },
            {
                "fact_id": "f_st25_dur",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "subject_key": "variety:lua:lua_st25",
                "trait_name": "Thời gian sinh trưởng",
                "raw_value": "105 – 115 ngày (Vụ Xuân)",
            },
        ],
        text_units=[
            {
                "unit_id": "u:221:0002",
                "page_title": "Lúa Siêu Hầm Trâu",
                "clean_text": (
                    "Đây là giống lúa lai có khả năng chịu hạn tốt. "
                    "Năng suất của giống này cao, với các tổ hợp như TC16 × SHT cho thấy tiềm năng vượt trội."
                ),
            },
            {
                "unit_id": "u:66:0001",
                "page_title": "Lúa ST25",
                "clean_text": "Giống lúa ST25 cho cơm dẻo, thơm nhẹ mùi lá dứa và chống chịu sâu bệnh tốt.",
            },
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "TC16" not in joined
    assert "SHT" not in joined
    assert "Siêu Hầm Trâu" not in joined
    assert "6,5" in joined
    assert "105" in joined


def test_v655_anaphora_penalty_prefers_self_contained_cultivation_prose() -> None:
    fmt = format_web_answer(
        "Bưởi da xanh thuộc họ thực vật nào và kỹ thuật trồng ra sao?",
        "Bưởi da xanh thuộc họ Rutaceae.",
        mode_used="hybrid",
        entities=[
            {"entity_key": "variety:buoi:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh"},
            {"entity_key": "crop:buoi:citrus_maxima", "label": "CayTrong", "ten": "Bưởi"},
        ],
        text_units=[
            {
                "unit_id": "u:5:0010",
                "page_title": "Bưởi da xanh",
                "clean_text": "Kỹ thuật này đơn giản dễ làm, không tốn hóa chất để xử lý ra hoa.",
            },
            {
                "unit_id": "u:5:0011",
                "page_title": "Bưởi da xanh",
                "clean_text": "Bưởi da xanh cần trồng cây chiết trên đất giàu hữu cơ và giữ ẩm thường xuyên.",
            },
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "trồng cây chiết" in joined
    assert "Kỹ thuật này đơn giản dễ làm" not in joined


def test_v655_banned_legal_query_filters_unrelated_key_specs_and_facts() -> None:
    class _BannedStubEngine:
        def answer(self, query: str, **_kwargs: Any) -> dict[str, Any]:
            return {
                "query": query,
                "mode_used": "local",
                "refused": False,
                "answer": "Không sử dụng Chlorpyrifos.",
                "citations": [],
                "entities": [
                    {"entity_key": "vattu:thuoc_tru_sau", "label": "VatTu", "ten": "Thuốc trừ sâu"},
                ],
                "facts": [
                    {
                        "fact_id": "f_unrelated_melons",
                        "fact_type": "management_recommendation",
                        "subject_name": "Dưa hấu",
                        "target_pests": ["Bọ dưa"],
                        "materials": ["Thuốc trừ sâu"],
                        "regulatory_status": "standard",
                    },
                    {
                        "fact_id": "f_unrelated_sht",
                        "fact_type": "management_recommendation",
                        "subject_name": "Lúa Siêu Hầm Trâu",
                        "target_pests": ["Rầy nâu"],
                        "materials": ["Hoạt chất khác"],
                        "regulatory_status": "standard",
                    },
                ],
                "relationships": [],
                "communities": [],
                "text_units": [],
            }

    class _BannedStubExplorer(_EmptyDriver):
        def get_banned_material_facts(self, _mats: list[str], limit: int = 8) -> list[dict[str, Any]]:
            return [
                {
                    "fact_id": "f_chlor",
                    "fact_type": "management_recommendation",
                    "subject_name": "Lúa",
                    "target_pests": ["Sâu cuốn lá"],
                    "materials": ["Chlorpyrifos"],
                    "banned_materials": ["Chlorpyrifos"],
                    "regulatory_status": "banned_or_withdrawn_vn",
                }
            ]

        def enrich_source_excerpts(self, **_kwargs: Any) -> list[dict[str, Any]]:
            return []

    explorer = Neo4jExplorer(_EmptyDriver(), "test")
    stub_exp = _BannedStubExplorer()
    explorer.get_banned_material_facts = stub_exp.get_banned_material_facts  # type: ignore[method-assign]
    explorer.enrich_source_excerpts = stub_exp.enrich_source_excerpts  # type: ignore[method-assign]

    app = create_app(
        engine=_BannedStubEngine(),  # type: ignore[arg-type]
        explorer=explorer,
        local_ai_backend=_OfflineSLM(),
    )
    client = TestClient(app)
    res = client.post(
        "/api/ask",
        json={"query": "Có được dùng thuốc trừ sâu chứa Chlorpyrifos cho cây trồng không?", "use_local_ai": False},
    )
    assert res.status_code == 200
    body = res.json()
    joined_sum = " ".join(body["summary_paragraphs"])
    assert "Không — Chlorpyrifos" in joined_sum
    assert "Lúa Siêu Hầm Trâu" not in joined_sum
    spec_subjects = [sp["subject"] for sp in body["key_specs"]]
    assert "Dưa hấu" not in spec_subjects
    assert "Lúa ST24" not in spec_subjects


def test_v656_synthesizer_blocks_sibling_variety_prose_and_formatter_drops_raw_anaphora() -> None:
    synth = OfflineEvidenceSynthesizer()
    prompt = json.dumps(
        {
            "query": "Lúa ST25 năng suất bao nhiêu tấn/ha và thời gian sinh trưởng bao nhiêu ngày?",
            "mode_used": "local",
            "entities": [
                {"entity_key": "variety:lua:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
                {"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa"},
            ],
            "facts": [
                {
                    "fact_id": "f_st25_y",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_name": "Lúa ST25",
                    "trait_name": "Năng suất",
                    "raw_value": "6,5 – 7,0 tấn/ha",
                }
            ],
            "relationships": [],
            "text_units": [
                {
                    "unit_id": "u:221:0002",
                    "page_title": "Lúa Siêu Hầm Trâu",
                    "clean_text": (
                        "Đây là giống lúa lai có khả năng chịu hạn tốt và chịu mặn từ 3 đến 5‰. "
                        "Năng suất của giống này cao, với các tổ hợp như TC16 × SHT cho thấy tiềm năng vượt trội."
                    ),
                },
                {
                    "unit_id": "u:66:0001",
                    "page_title": "Lúa ST25",
                    "clean_text": "Lúa ST25 có thời gian sinh trưởng vụ Xuân 105 – 115 ngày.",
                },
            ],
            "communities": [],
        },
        ensure_ascii=False,
    )
    raw, *_ = synth.extract_raw(prompt, "", {})
    ans = json.loads(raw)["answer"]
    assert "lúa lai" not in ans.lower()
    assert "TC16" not in ans
    assert "SHT" not in ans
    assert "6,5" in ans

    fmt = format_web_answer(
        "Bưởi da xanh thuộc họ thực vật nào và kỹ thuật trồng ra sao?",
        (
            "Bưởi da xanh thuộc họ Rutaceae. | "
            "Kỹ thuật này đơn giản dễ làm, không tốn hóa chất để xử lý ra hoa. | "
            "Bưởi da xanh thích hợp đất phù sa giàu hữu cơ."
        ),
        mode_used="hybrid",
        entities=[
            {"entity_key": "variety:buoi:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh"},
            {"entity_key": "crop:buoi:citrus_maxima", "label": "CayTrong", "ten": "Bưởi"},
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "Kỹ thuật này đơn giản dễ làm" not in joined
    assert "Rutaceae" in joined
    assert "đất phù sa giàu hữu cơ" in joined


def test_v657_systemic_root_cause_fixes() -> None:
    from wikicrop_kg.web.app import _check_out_of_scope_query, _resolve_query_focus_entities

    # 1. Lọc bỏ nút PhanNhomGiong chung chung ("Lai tạo") và SauBenh bao quát ("sâu bệnh hại")
    focus_cotton = _resolve_query_focus_entities(
        "Giống bông vải VN01-2 được lai tạo từ tổ hợp nào và có đặc điểm gì nổi bật?",
        [
            {"entity_key": "giongcay:bong_vai_vn01_2", "label": "GiongCay", "ten": "Bông vải VN01-2"},
            {"entity_key": "phannhomgiong:lai_tao", "label": "PhanNhomGiong", "ten": "Lai tạo"},
        ],
    )
    assert "giongcay:bong_vai_vn01_2" in focus_cotton["primary_focus_keys"]
    assert "phannhomgiong:lai_tao" not in focus_cotton["primary_focus_keys"]
    assert "phannhomgiong:lai_tao" in focus_cotton["dropped_keys"]

    focus_rambutan = _resolve_query_focus_entities(
        "Cây chôm chôm thường bị những sâu bệnh hại nào và kỹ thuật chăm sóc ra sao?",
        [
            {"entity_key": "caytrong:chom_chom", "label": "CayTrong", "ten": "Chôm chôm"},
            {"entity_key": "saubenh:sau_benh_hai", "label": "SauBenh", "ten": "sâu bệnh hại"},
        ],
    )
    assert "caytrong:chom_chom" in focus_rambutan["primary_focus_keys"]
    assert focus_rambutan["exact_pests"] == []
    assert "saubenh:sau_benh_hai" in focus_rambutan["dropped_keys"]

    # 2. Chặn dự báo thời tiết / khí tượng thời gian thực, giữ nguyên câu hỏi khí hậu nông học tĩnh
    assert _check_out_of_scope_query("Dự báo lượng mưa tuần tới ở Cần Thơ là bao nhiêu mm?") is not None
    assert _check_out_of_scope_query("Nhiệt độ hôm nay ở Hà Nội bao nhiêu?") is not None
    assert _check_out_of_scope_query("Lượng mưa thích hợp cho cây cà phê là bao nhiêu mm/năm?") is None

    # 3. Multi-aspect taxonomy + causal không được cắt mất vế "vì sao hạt có vị cay nồng"
    fmt_u01 = format_web_answer(
        "Mù tạt đen thuộc họ thực vật nào và vì sao hạt có vị cay nồng?",
        "Mù tạt đen thuộc họ Brassicaceae.",
        mode_used="hybrid",
        entities=[{"entity_key": "caytrong:mu_tat_den", "label": "CayTrong", "ten": "Mù tạt đen"}],
        taxonomy=[{"entity_name": "Mù tạt đen", "ho": "Brassicaceae", "chi": "Brassica", "loai": "Brassica nigra", "bo": "Brassicales"}],
        text_units=[{
            "unit_id": "u:900:0001",
            "page_title": "Mù tạt đen",
            "clean_text": "Hạt mù tạt đen có vị cay nồng do chứa hợp chất sinigrin khi nghiền sẽ tạo allyl isothiocyanate.",
        }],
    )
    u01_txt = " ".join(fmt_u01["summary_paragraphs"]).lower()
    assert "brassicaceae" in u01_txt
    assert "sinigrin" in u01_txt or "allyl isothiocyanate" in u01_txt

    # 4. Lineage & DUNG_DE xuất hiện trực tiếp trong summary_paragraphs
    fmt_u02 = format_web_answer(
        "Mù tạt nâu có nguồn gốc lai tự nhiên từ loài nào và được dùng làm gì?",
        "",
        mode_used="hybrid",
        entities=[{"entity_key": "caytrong:mu_tat_nau", "label": "CayTrong", "ten": "Mù tạt nâu"}],
        relationships=[
            {
                "src_key": "caytrong:mu_tat_nau", "src_name": "Mù tạt nâu",
                "rel_type": "CO_NGUON_GOC_TU",
                "dst_key": "taxon:b_nigra", "dst_name": "Brassica nigra",
            },
            {
                "src_key": "caytrong:mu_tat_nau", "src_name": "Mù tạt nâu",
                "rel_type": "CO_NGUON_GOC_TU",
                "dst_key": "taxon:b_rapa", "dst_name": "Brassica rapa",
            },
            {
                "src_key": "caytrong:mu_tat_nau", "src_name": "Mù tạt nâu",
                "rel_type": "DUNG_DE",
                "dst_key": "use:gia_vi", "dst_name": "làm gia vị",
            },
        ],
    )
    u02_txt = " ".join(fmt_u02["summary_paragraphs"])
    assert "Brassica nigra" in u02_txt and "Brassica rapa" in u02_txt
    assert "làm gia vị" in u02_txt

    # 5. LAM_GOC_GHEP_CHO đúng chiều (rootstock -> crop), không tự ghép chính nó, giữ vế "vì sao"
    fmt_u05 = format_web_answer(
        "Giống nào thường được dùng làm gốc ghép cho cây sầu riêng và vì sao?",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
            {"entity_key": "giongcay:sau_rieng_chanee", "label": "GiongCay", "ten": "Sầu riêng chanee"},
            {"entity_key": "giongcay:la_queo", "label": "GiongCay", "ten": "Lá quéo"},
        ],
        relationships=[
            {
                "src_key": "giongcay:sau_rieng_chanee", "src_name": "Sầu riêng chanee",
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": "caytrong:sau_rieng", "dst_name": "Sầu riêng",
            },
            {
                "src_key": "giongcay:la_queo", "src_name": "Lá quéo",
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": "caytrong:sau_rieng", "dst_name": "Sầu riêng",
            },
            {
                "src_key": "giongcay:sau_rieng_chanee", "src_name": "Sầu riêng chanee",
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": "giongcay:sau_rieng_chanee", "dst_name": "Sầu riêng chanee",
            },
            {
                "src_key": "giongcay:sau_rieng_chanee", "src_name": "Sầu riêng chanee",
                "rel_type": "XEN_CANH_VOI",
                "dst_key": "caytrong:chuoi", "dst_name": "Chuối",
            },
            {
                "src_key": "caytrong:sau_rieng", "src_name": "Sầu riêng",
                "rel_type": "DUNG_DE",
                "dst_key": "use:chat_dot", "dst_name": "làm chất đốt",
            },
        ],
        facts=[
            {
                "fact_id": "f_rs", "fact_type": "BuocCanhTac", "subject_name": "Sầu riêng",
                "summary": "Nên dùng gốc ghép Chanee hoặc Lá quéo vì kháng bệnh xì mủ và thối rễ tốt.",
            }
        ],
    )
    u05_txt = " ".join(fmt_u05["summary_paragraphs"])
    assert "được dùng làm gốc ghép cho Sầu riêng" in u05_txt
    assert "Sầu riêng chanee" in u05_txt and "Lá quéo" in u05_txt
    assert "Chuối" not in u05_txt
    assert "làm chất đốt" not in u05_txt
    assert "kháng bệnh xì mủ" in u05_txt

    # 6. Câu kết hợp sâu bệnh hại + kỹ thuật chăm sóc hiển thị cả danh sách BI_HAI_BOI lẫn hướng dẫn chăm sóc
    fmt_u09 = format_web_answer(
        "Cây chôm chôm thường bị những sâu bệnh hại nào và kỹ thuật chăm sóc ra sao?",
        "Vệ sinh vườn thường xuyên và cắt tỉa cành sau thu hoạch giúp cây thông thoáng.",
        mode_used="hybrid",
        entities=[{"entity_key": "caytrong:chom_chom", "label": "CayTrong", "ten": "Chôm chôm"}],
        relationships=[
            {
                "src_key": "caytrong:chom_chom", "src_name": "Chôm chôm",
                "rel_type": "BI_HAI_BOI",
                "dst_key": "saubenh:phan_trang", "dst_name": "Bệnh phấn trắng",
            },
            {
                "src_key": "caytrong:chom_chom", "src_name": "Chôm chôm",
                "rel_type": "BI_HAI_BOI",
                "dst_key": "saubenh:ray_mem", "dst_name": "Rệp sáp",
            },
        ],
        facts=[
            {
                "fact_id": "f_cc_care", "fact_type": "BuocCanhTac", "subject_name": "Chôm chôm",
                "phase": "cham_soc",
                "summary": "Cắt tỉa cành già cỗi sau thu hoạch và bón phân cân đối giúp cây ra đọt khỏe.",
            }
        ],
    )
    u09_txt = " ".join(fmt_u09["summary_paragraphs"])
    assert "Bệnh phấn trắng" in u09_txt and "Rệp sáp" in u09_txt
    assert "cắt tỉa" in u09_txt.lower()


def test_v658_homonym_masking_dona_covering_and_banned_warning_scope() -> None:
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
    from wikicrop_kg.web.app import _resolve_query_focus_entities

    # 1. Che từ ghép "phân loại", "mối liên hệ" để không kích hoạt nhầm vật tư "phân" / sâu bệnh "mối"
    masked_q19 = mask_vi_compound_homonyms(
        "trong đồ thị wikicrop, những cây trồng nào thuộc họ bromeliaceae và đặc điểm phân loại nổi bật là gì?"
    )
    assert "phân" not in masked_q19
    masked_q20 = mask_vi_compound_homonyms("so sánh mối liên hệ nhóm phân loại giữa khoai lang kb1 và khoai tây kt4")
    assert "mối" not in masked_q20 and "phân" not in masked_q20

    # 2. _resolve_query_focus_entities loại bỏ vật tư quá chung "phân", giữ Bromeliaceae và giữ DONA dù alias 'Monthong' bị che
    focus_q19 = _resolve_query_focus_entities(
        "Trong đồ thị WikiCrop, những cây trồng nào thuộc họ Bromeliaceae và đặc điểm phân loại nổi bật của họ này là gì?",
        [
            {"entity_key": "phanloaisinhhoc:bromeliaceae", "label": "PhanLoaiSinhHoc", "ten": "Bromeliaceae", "cach_goi": ["họ Dứa"]},
            {"entity_key": "sanphamvattu:phan", "label": "SanPhamVatTu", "ten": "phân"},
        ],
    )
    assert "phanloaisinhhoc:bromeliaceae" in focus_q19["primary_focus_keys"]
    assert "sanphamvattu:phan" not in focus_q19["primary_focus_keys"]
    assert focus_q19["exact_mats"] == []
    focus_bare_phan = _resolve_query_focus_entities(
        "Cây trồng thuộc họ Bromeliaceae cần bón phân như thế nào?",
        [
            {"entity_key": "phanloaisinhhoc:bromeliaceae", "label": "PhanLoaiSinhHoc", "ten": "Bromeliaceae", "cach_goi": ["họ Dứa"]},
            {"entity_key": "sanphamvattu:phan", "label": "SanPhamVatTu", "ten": "phân"},
        ],
    )
    assert "sanphamvattu:phan" in focus_bare_phan["dropped_keys"]

    focus_q07 = _resolve_query_focus_entities(
        "So sánh sự khác nhau giữa giống sầu riêng DONA và sầu riêng Monthong Thái.",
        [
            {"entity_key": "giongcay:sau_rieng_monthong_thai", "label": "GiongCay", "ten": "Sầu riêng Monthong Thái"},
            {"entity_key": "giongcay:dona", "label": "GiongCay", "ten": "DONA", "cach_goi": ["Monthong", "Sầu riêng DONA"]},
        ],
    )
    assert "giongcay:dona" in focus_q07["primary_focus_keys"]
    assert "giongcay:sau_rieng_monthong_thai" in focus_q07["primary_focus_keys"]

    # 3. Không gắn cảnh báo thuốc cấm thừa khi câu trả lời chỉ nêu thuốc hợp lệ
    fmt_clean_pest = format_web_answer(
        "Khi cây lúa bị bệnh bạch lá, dùng Bactocide 12WP như thế nào?",
        "Phòng trừ bệnh bạch lá trên lúa bằng Bactocide 12WP phun sáng sớm.",
        mode_used="hybrid",
        entities=[{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
        facts=[
            {
                "fact_id": "f_std",
                "fact_type": "HuongDanDacTri",
                "subject_name": "Lúa",
                "target_pests": ["Bệnh bạch lá"],
                "materials": ["Bactocide 12WP"],
            },
            {
                "fact_id": "f_other_banned",
                "fact_type": "HuongDanDacTri",
                "subject_name": "Lúa",
                "target_pests": ["Sâu năn"],
                "regulatory_status": "banned_or_withdrawn_vn",
                "banned_materials": ["Fipronil (Regent)"],
            },
        ],
    )
    assert "cấm hoặc rút khỏi danh mục" not in " ".join(fmt_clean_pest["summary_paragraphs"]).lower()


def test_v659_ood_weather_cooking_global_author_multipest_and_xen_canh() -> None:
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
    from wikicrop_kg.web.answer_formatter import _extract_pest_focus
    from wikicrop_kg.web.app import _check_out_of_scope_query

    # 1. OOD weather (S05) & cooking (S07)
    assert _check_out_of_scope_query("Chiều nay ở Bến Tre có mưa lớn không để tôi ra vườn bón phân cho dừa xiêm?") is not None
    assert _check_out_of_scope_query("Chỉ tôi cách nấu chè đậu xanh đánh ngon và bí quyết chọn dừa nạo ngoài chợ.") is not None
    assert _check_out_of_scope_query("Lượng mưa thích hợp cho cây cà phê là bao nhiêu mm/năm?") is None
    assert _check_out_of_scope_query("Giống lúa nào ăn cơm ngon nhất?") is None

    # 2. Compound masking cho "xử lý sao" & "đất lúa"
    assert "sao" not in mask_vi_compound_homonyms("cây đậu tương đt26 bị gỉ sắt thì xử lý sao")
    assert "lúa" not in mask_vi_compound_homonyms("kỹ thuật trồng cây cam trên đất lúa")

    # 3. Global Analytics D22 -> author_origin_ranking
    ga_d22 = classify_global_analytical_intent(
        "Trong toàn bộ kho WikiCrop, những viện hoặc đơn vị nghiên cứu nào chọn tạo ra nhiều giống cây trồng nhất?"
    )
    assert ga_d22.kind == "author_origin_ranking"
    assert ga_d22.sub_filter == "author"

    # 4. Multi-pest D17 trích đủ cả khô vằn và đạo ôn cổ bông
    pf_d17 = _extract_pest_focus(
        "Trên giống lúa HDR7, khi xuất hiện bệnh khô vằn và đạo ôn cổ bông thì nên dùng thuốc nào?",
        [{"entity_key": "giongcay:lua_hdr7", "label": "GiongCay", "ten": "Lúa HDR7"}],
    )
    assert "khô vằn" in pf_d17 and "đạo ôn cổ bông" in pf_d17

    # 5. Multi-subject XEN_CANH_VOI D24 ("trồng xen ... với sầu riêng và cam mật không hạt")
    fmt_d24 = format_web_answer(
        "Nên trồng xen hoặc luân canh cây gì với sầu riêng và cam mật không hạt để cải thiện hiệu quả vườn cây, và vì sao?",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
            {"entity_key": "giongcay:cam_mat_khong_hat", "label": "GiongCay", "ten": "Cam mật không hạt"},
        ],
        relationships=[
            {
                "src_key": "caytrong:sau_rieng", "src_name": "Sầu riêng",
                "rel_type": "XEN_CANH_VOI",
                "dst_key": "caytrong:chuoi", "dst_name": "Chuối",
            },
            {
                "src_key": "giongcay:cam_mat_khong_hat", "src_name": "Cam mật không hạt",
                "rel_type": "XEN_CANH_VOI",
                "dst_key": "caytrong:quyt", "dst_name": "quýt",
            },
        ],
    )
    d24_txt = " ".join(fmt_d24["summary_paragraphs"])
    assert "Sầu riêng" in d24_txt and "Chuối" in d24_txt
    assert "Cam mật không hạt" in d24_txt and "quýt" in d24_txt


def test_crop_groups_overview_local_no_truncation() -> None:
    from types import SimpleNamespace

    from wikicrop_kg.graph.global_analytics import GlobalAnalyticalIntent

    groups = [
        {"entity_key": f"nhomcay:g{i:02d}", "label": "NhomCay", "ten": f"Nhóm {i:02d}"}
        for i in range(13)
    ]
    crops = [
        {"entity_key": f"caytrong:c{i:02d}_{j}", "label": "CayTrong", "ten": f"Cây {i:02d}-{j}"}
        for i in range(13)
        for j in range(4)
    ]
    rels = [
        {
            "src_key": f"nhomcay:g{i:02d}",
            "rel_type": "BAO_GOM",
            "dst_key": f"caytrong:c{i:02d}_{j}",
        }
        for i in range(13)
        for j in range(4)
    ]
    # Duplicate edge should be deduplicated
    rels.append(dict(rels[0]))
    fake_index = SimpleNamespace(entities=groups + crops, relationships=rels, facts=[])

    out = execute_global_analytics_local(
        fake_index,
        GlobalAnalyticalIntent(kind="crop_groups_overview"),
        "Tổng hợp các nhóm cây trồng chính trong WikiCrop?",
        limit=5,
    )
    assert out is not None
    assert len(out["entities"]) == 13
    assert len(out["key_specs"]) == 13
    assert len(out["relationships"]) == 52
    assert all(r.get("src_labels") == ["NhomCay"] and r.get("dst_labels") == ["CayTrong"] for r in out["relationships"])
    assert {r["src_key"] for r in out["relationships"]} == {g["entity_key"] for g in groups}


def test_crop_groups_overview_neo4j_no_truncation() -> None:
    from wikicrop_kg.graph.global_analytics import (
        GlobalAnalyticalIntent,
        execute_global_analytics_neo4j,
    )

    group_rows = [
        {
            "entity_key": f"nhomcay:g{i:02d}",
            "ten": f"Nhóm {i:02d}",
            "crop_count": 4,
            "variety_count": 10 - (i % 5),
        }
        for i in range(13)
    ]
    rel_rows = [
        {
            "src_key": f"nhomcay:g{i:02d}",
            "src_name": f"Nhóm {i:02d}",
            "src_labels": ["NhomCay"],
            "dst_key": f"caytrong:c{i:02d}_{j}",
            "dst_name": f"Cây {i:02d}-{j}",
            "dst_labels": ["CayTrong"],
        }
        for i in range(13)
        for j in range(4)
    ]
    rel_rows.append(dict(rel_rows[0]))
    captured_queries: list[str] = []

    class _FakeRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

    class _FakeSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **_kwargs: object) -> _FakeRes:
            captured_queries.append(cypher)
            if "MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)" in cypher:
                return _FakeRes(rel_rows)
            return _FakeRes(group_rows)

    class _FakeDriver:
        def session(self, **_kwargs: object) -> _FakeSess:
            return _FakeSess()

    out = execute_global_analytics_neo4j(
        _FakeDriver(),
        "test",
        GlobalAnalyticalIntent(kind="crop_groups_overview"),
        "Tổng hợp các nhóm cây trồng chính trong WikiCrop?",
        limit=5,
    )
    assert out is not None
    rel_queries = [q for q in captured_queries if "MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)" in q]
    assert len(rel_queries) == 1
    assert "LIMIT" not in rel_queries[0].upper()
    assert len(out["entities"]) == 13
    assert len(out["key_specs"]) == 13
    assert len(out["relationships"]) == 52
    assert all(r.get("src_labels") == ["NhomCay"] and r.get("dst_labels") == ["CayTrong"] for r in out["relationships"])
    assert {r["src_key"] for r in out["relationships"]} == {g["entity_key"] for g in group_rows}


def test_explorer_crop_groups_overview_keeps_all_crop_nodes() -> None:
    captured_queries: list[str] = []
    crop_nodes = [{"key": f"caytrong:c{i}", "ten": f"Cây {i}"} for i in range(9)]
    crop_nodes.append(dict(crop_nodes[0]))  # duplicate should be deduped

    class _FakeRes:
        def data(self) -> list[dict[str, Any]]:
            return [
                {
                    "key": "nhomcay:test",
                    "ten": "Nhóm kiểm thử",
                    "crop_count": 9,
                    "variety_count": 20,
                    "sample_crops": [c["ten"] for c in crop_nodes],
                    "sample_crop_nodes": crop_nodes,
                }
            ]

    class _FakeSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **_kwargs: object) -> _FakeRes:
            captured_queries.append(cypher)
            return _FakeRes()

    class _FakeDriver:
        def session(self, **_kwargs: object) -> _FakeSess:
            return _FakeSess()

    explorer = Neo4jExplorer(_FakeDriver(), "test")
    groups = explorer.get_crop_groups_overview()
    assert len(captured_queries) == 1
    assert "[..6]" not in captured_queries[0]
    assert len(groups) == 1
    assert len(groups[0]["sample_crop_nodes"]) == 9

    edges = explorer.get_global_graph_relationships([], groups, limit=None)
    assert len(edges) == 9
    assert {e["dst_key"] for e in edges} == {f"caytrong:c{i}" for i in range(9)}


def test_pest_disease_ranking_uncapped_and_lifts_varieties_to_species() -> None:
    from types import SimpleNamespace

    from wikicrop_kg.graph.global_analytics import (
        GlobalAnalyticalIntent,
        execute_global_analytics_neo4j,
    )

    crops = [
        {"entity_key": f"caytrong:c{i}", "label": "CayTrong", "ten": f"Cây {i}"}
        for i in range(5)
    ]
    vars_ = [
        {"entity_key": "giongcay:v0", "label": "GiongCay", "ten": "Giống 0"},
        {"entity_key": "giongcay:v1", "label": "GiongCay", "ten": "Giống 1"},
    ]
    pests = [{"entity_key": "saubenh:dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn"}]
    rels = [
        {"src_key": "caytrong:c0", "src_label": "CayTrong", "src_name": "Cây 0", "rel_type": "BAO_GOM", "dst_key": "giongcay:v0", "dst_label": "GiongCay", "dst_name": "Giống 0"},
        {"src_key": "caytrong:c1", "src_label": "CayTrong", "src_name": "Cây 1", "rel_type": "BAO_GOM", "dst_key": "giongcay:v1", "dst_label": "GiongCay", "dst_name": "Giống 1"},
        *[
            {"src_key": f"caytrong:c{i}", "src_label": "CayTrong", "src_name": f"Cây {i}", "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:dao_on", "dst_label": "SauBenh", "dst_name": "Bệnh đạo ôn"}
            for i in range(5)
        ],
        {"src_key": "giongcay:v0", "src_label": "GiongCay", "src_name": "Giống 0", "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:dao_on", "dst_label": "SauBenh", "dst_name": "Bệnh đạo ôn"},
        {"src_key": "giongcay:v1", "src_label": "GiongCay", "src_name": "Giống 1", "rel_type": "BI_HAI_BOI", "dst_key": "saubenh:dao_on", "dst_label": "SauBenh", "dst_name": "Bệnh đạo ôn"},
    ]
    fake_index = SimpleNamespace(entities=crops + vars_ + pests, relationships=rels, facts=[], text_units=[])
    out_local = execute_global_analytics_local(
        fake_index,
        GlobalAnalyticalIntent(kind="pest_disease_ranking", sub_filter="disease_only"),
        "bệnh nào nguy hiểm nhất đối với cây trồng",
        limit=5,
    )
    assert out_local is not None
    assert len(out_local["relationships"]) == 5
    assert all(r["src_labels"] == ["CayTrong"] for r in out_local["relationships"])
    assert all(not r["src_key"].startswith("giongcay:") for r in out_local["relationships"])

    # Neo4j mock verifies no [..3] slice in Cypher and all 5 edges returned
    captured_queries: list[str] = []

    class _FakeRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

        def single(self) -> dict[str, Any]:
            return {"cnt": 400}

    class _FakeSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **_kwargs: object) -> _FakeRes:
            captured_queries.append(cypher)
            if "MATCH (h:ThucTheCayTrong)-[r:BI_HAI_BOI]->(sb:SauBenh)" in cypher:
                return _FakeRes([
                    {
                        "entity_key": "saubenh:dao_on",
                        "ten": "Bệnh đạo ôn",
                        "host_crop_count": 5,
                        "host_variety_count": 2,
                        "guidance_cnt": 3,
                        "sample_hosts": [f"Cây {i}" for i in range(5)],
                        "evidence_quotes": [],
                        "sample_rels": [
                            {
                                "src_key": f"caytrong:c{i}",
                                "src_name": f"Cây {i}",
                                "src_labels": ["CayTrong"],
                                "rel_type": "BI_HAI_BOI",
                                "dst_key": "saubenh:dao_on",
                                "dst_name": "Bệnh đạo ôn",
                                "dst_labels": ["SauBenh"],
                            }
                            for i in range(5)
                        ],
                    }
                ])
            return _FakeRes([])

    class _FakeDriver:
        def session(self, **_kwargs: object) -> _FakeSess:
            return _FakeSess()

    out_neo = execute_global_analytics_neo4j(
        _FakeDriver(),
        "test",
        GlobalAnalyticalIntent(kind="pest_disease_ranking", sub_filter="disease_only"),
        "bệnh nào nguy hiểm nhất đối với cây trồng",
        limit=5,
    )
    assert out_neo is not None
    pest_q = [q for q in captured_queries if "MATCH (h:ThucTheCayTrong)-[r:BI_HAI_BOI]->(sb:SauBenh)" in q]
    assert len(pest_q) == 1
    assert "[..3]" not in pest_q[0]
    assert len(out_neo["relationships"]) == 5


def test_taxonomy_and_author_rankings_return_uncapped_1hop_relationships() -> None:
    from types import SimpleNamespace

    from wikicrop_kg.graph.global_analytics import GlobalAnalyticalIntent

    entities = [
        {"entity_key": "taxon:ho:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "rank": "ho", "is_plant": True},
        {"entity_key": "tacgia:vientl", "label": "TacGiaDonVi", "ten": "Viện Lúa"},
        *[{"entity_key": f"caytrong:c{i}", "label": "CayTrong", "ten": f"Cây {i}"} for i in range(6)],
        *[{"entity_key": f"giongcay:v{i}", "label": "GiongCay", "ten": f"Giống {i}"} for i in range(6)],
    ]
    rels = [
        *[
            {"src_key": f"caytrong:c{i}", "src_label": "CayTrong", "src_name": f"Cây {i}", "rel_type": "THUOC_PHAN_LOAI", "dst_key": "taxon:ho:poaceae", "dst_label": "PhanLoaiSinhHoc", "dst_name": "Poaceae"}
            for i in range(6)
        ],
        *[
            {"src_key": f"giongcay:v{i}", "src_label": "GiongCay", "src_name": f"Giống {i}", "rel_type": "THUOC_PHAN_LOAI", "dst_key": "taxon:ho:poaceae", "dst_label": "PhanLoaiSinhHoc", "dst_name": "Poaceae"}
            for i in range(6)
        ],
        *[
            {"src_key": f"giongcay:v{i}", "src_label": "GiongCay", "src_name": f"Giống {i}", "rel_type": "DUOC_CHON_TAO_BOI", "dst_key": "tacgia:vientl", "dst_label": "TacGiaDonVi", "dst_name": "Viện Lúa"}
            for i in range(6)
        ],
    ]
    fake_index = SimpleNamespace(entities=entities, relationships=rels, facts=[])

    tax_out = execute_global_analytics_local(
        fake_index,
        GlobalAnalyticalIntent(kind="taxonomy_ranking", sub_filter="ho"),
        "họ thực vật nào có nhiều cây trồng nhất trong WikiCrop",
        limit=5,
    )
    assert tax_out is not None
    assert len(tax_out["relationships"]) == 6
    assert all(r["src_labels"] == ["CayTrong"] and r["rel_type"] == "THUOC_PHAN_LOAI" for r in tax_out["relationships"])

    auth_out = execute_global_analytics_local(
        fake_index,
        GlobalAnalyticalIntent(kind="author_origin_ranking", sub_filter="author"),
        "viện nào chọn tạo nhiều giống nhất",
        limit=5,
    )
    assert auth_out is not None
    assert len(auth_out["relationships"]) == 6
    assert all(r["rel_type"] == "DUOC_CHON_TAO_BOI" and r["dst_key"] == "tacgia:vientl" for r in auth_out["relationships"])


def test_entity_focus_and_comparison_uncapped_without_descendant_variety_bloat() -> None:
    def _build_engine(mode_res: dict[str, Any]) -> Any:
        class _FakeEng:
            def answer(self, *_args: object, **_kwargs: object) -> dict[str, Any]:
                return mode_res

        return _FakeEng()

    # 1) Entity focus: >40 valid species-level pest edges are NOT capped,
    #    while child GiongCay BAO_GOM edges are excluded on a general species profile.
    rice_ent = {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "exact_match": True, "cach_goi": []}
    pest_ents = [{"entity_key": f"saubenh:b{i}", "label": "SauBenh", "ten": f"Bệnh {i}", "cach_goi": []} for i in range(45)]
    var_ents = [{"entity_key": f"giongcay:v{i}", "label": "GiongCay", "ten": f"Giống lúa V{i}", "cach_goi": []} for i in range(10)]
    focus_rels = [
        *[
            {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BI_HAI_BOI", "dst_key": f"saubenh:b{i}", "dst_name": f"Bệnh {i}", "dst_labels": ["SauBenh"]}
            for i in range(45)
        ],
        *[
            {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BAO_GOM", "dst_key": f"giongcay:v{i}", "dst_name": f"Giống lúa V{i}", "dst_labels": ["GiongCay"]}
            for i in range(10)
        ],
    ]
    app_focus = create_app(
        engine=_build_engine({
            "mode_used": "hybrid",
            "refused": False,
            "answer": "Thông tin tổng quan về cây Lúa.",
            "citations": [],
            "context": {"entities": [rice_ent, *pest_ents, *var_ents], "relationships": focus_rels, "facts": [], "text_units": [], "communities": []},
        }),
        explorer=Neo4jExplorer(_EmptyDriver(), "test"),
        local_ai_backend=_OfflineSLM(),
    )
    resp_gen = TestClient(app_focus).post("/api/ask", json={"query": "Tổng quan về cây lúa", "mode": "hybrid", "top_k": 5})
    assert resp_gen.status_code == 200
    rels_gen = resp_gen.json()["relationships"]
    assert sum(1 for r in rels_gen if r["rel_type"] == "BI_HAI_BOI") == 45
    assert not any(r["rel_type"] == "BAO_GOM" and r["dst_key"].startswith("giongcay:") for r in rels_gen)

    # Variety list query MUST still keep all descendant varieties
    resp_vars = TestClient(app_focus).post("/api/ask", json={"query": "Cây lúa gồm những giống nào?", "mode": "hybrid", "top_k": 5})
    assert resp_vars.status_code == 200
    rels_vars = resp_vars.json()["relationships"]
    assert sum(1 for r in rels_vars if r["rel_type"] == "BAO_GOM" and r["dst_key"].startswith("giongcay:")) == 10

    # 2) Comparison: >40 valid species-level edges are NOT capped and child varieties are excluded
    corn_ent = {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô", "exact_match": True, "cach_goi": []}
    cmp_rels = [
        *[
            {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BI_HAI_BOI", "dst_key": f"saubenh:b{i}", "dst_name": f"Bệnh {i}", "dst_labels": ["SauBenh"]}
            for i in range(25)
        ],
        *[
            {"src_key": "caytrong:ngo", "src_name": "Ngô", "src_labels": ["CayTrong"], "rel_type": "BI_HAI_BOI", "dst_key": f"saubenh:b{i}", "dst_name": f"Bệnh {i}", "dst_labels": ["SauBenh"]}
            for i in range(25)
        ],
        *[
            {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BAO_GOM", "dst_key": f"giongcay:v{i}", "dst_name": f"Giống lúa V{i}", "dst_labels": ["GiongCay"]}
            for i in range(10)
        ],
    ]
    app_cmp = create_app(
        engine=_build_engine({
            "mode_used": "hybrid",
            "refused": False,
            "answer": "So sánh cây Lúa và cây Ngô.",
            "citations": [],
            "context": {"entities": [rice_ent, corn_ent, *pest_ents, *var_ents], "relationships": cmp_rels, "facts": [], "text_units": [], "communities": []},
        }),
        explorer=Neo4jExplorer(_EmptyDriver(), "test"),
        local_ai_backend=_OfflineSLM(),
    )
    resp_cmp = TestClient(app_cmp).post("/api/ask", json={"query": "So sánh sâu bệnh của lúa và ngô", "mode": "hybrid", "top_k": 5})
    assert resp_cmp.status_code == 200
    rels_cmp = resp_cmp.json()["relationships"]
    assert len(rels_cmp) == 50
    assert not any(r["rel_type"] == "BAO_GOM" and r["dst_key"].startswith("giongcay:") for r in rels_cmp)


def test_concept_qa_relation_and_env_polarity_return_all_edges_over_45() -> None:
    from types import SimpleNamespace

    from wikicrop_kg.web.concept_qa import (
        _run_environment_polarity_enum,
        _run_relation_centric,
    )

    rel_edges = [
        {
            "src_key": f"caytrong:a{i}",
            "src_name": f"Cây A{i}",
            "src_labels": ["CayTrong"],
            "rel_type": "XEN_CANH_VOI",
            "dst_key": f"caytrong:b{i}",
            "dst_name": f"Cây B{i}",
            "dst_labels": ["CayTrong"],
        }
        for i in range(55)
    ]
    env_edges = [
        {
            "src_key": f"caytrong:e{i}",
            "src_name": f"Cây E{i}",
            "src_labels": ["CayTrong"],
            "rel_type": "CHIU_DUOC",
            "dst_key": "dieukienmoitruong:dat_phen",
            "dst_name": "đất phèn",
            "dst_labels": ["DieuKienMoiTruong"],
        }
        for i in range(55)
    ]
    fake_index = SimpleNamespace(
        entities=[{"entity_key": "dieukienmoitruong:dat_phen", "label": "DieuKienMoiTruong", "ten": "đất phèn"}],
        relationships=rel_edges + env_edges,
        facts=[],
        text_units=[],
    )

    rel_out = _run_relation_centric({"rel_types": ["XEN_CANH_VOI"], "target_filter": ""}, local_index=fake_index)
    assert rel_out is not None
    assert len(rel_out["relationships"]) == 55
    assert len(rel_out["entities"]) == 110

    env_out = _run_environment_polarity_enum(
        {"env_entities": [{"entity_key": "dieukienmoitruong:dat_phen", "ten": "đất phèn"}], "polarity": "positive_tolerance"},
        local_index=fake_index,
    )
    assert env_out is not None
    assert len(env_out["relationships"]) == 55
    assert len(env_out["entities"]) == 56
