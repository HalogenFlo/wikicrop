"""Kiểm thử TDD cho Web App WikiCrop-KG + Neo4j & dẫn chứng tài liệu gốc."""

from __future__ import annotations

import re
from typing import Any, Self

from fastapi.testclient import TestClient

from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG


class _OfflineSLMBackend:
    """Backend giả lập offline để cô lập unit test khỏi suy luận GGUF thật trên CPU."""

    model_name: str | None = None

    def is_available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "available": False,
            "loaded": False,
            "model_name": None,
            "fallback_reason": "test_offline",
        }


class _FakeSession:
    def __init__(self, runner: Any) -> None:
        self._runner = runner

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, query: str, **params: Any) -> _FakeResult:
        return _FakeResult(self._runner(query, params))


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _FakeDriver:
    def __init__(self, runner: Any) -> None:
        self._runner = runner

    def session(self, database: str | None = None) -> _FakeSession:
        del database
        return _FakeSession(self._runner)

    def close(self) -> None:
        return None


class _FakeEngine:
    def __init__(self, response: dict[str, Any] | None = None, *, error: Exception | None = None) -> None:
        self._response = response or {}
        self._error = error
        self.calls: list[dict[str, Any]] = []
        self._backend_name = "transformers"

    def answer(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        retrieval_only: bool = False,
        include_context: bool = False,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "query": query,
                "mode": mode,
                "top_k": top_k,
                "retrieval_only": retrieval_only,
                "include_context": include_context,
            }
        )
        if self._error is not None:
            raise self._error
        return dict(self._response)


def _sample_driver_runner(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    q = " ".join(query.split())
    if "RETURN 1 AS ok" in q:
        return [{"ok": 1}]
    if "MATCH (r:PhienChay)" in q:
        return [
            {
                "run_id": "wikicrop-run-v5.4",
                "schema_version": "wikicrop-v5.4-graphrag",
                "embedding_backend": "transformers",
                "embedding_model": "intfloat/multilingual-e5-small",
                "embedding_dim": 384,
            }
        ]
    if "count { (n:TaiLieuNguon) }" in q:
        return [
            {
                "pages": 422,
                "text_units": 4932,
                "crops": 145,
                "varieties": 718,
                "facts": 14144,
                "communities": 30,
                "relationships": 85071,
            }
        ]
    if "u.unit_id IN $unit_ids" in q:
        wanted = set(params.get("unit_ids") or [])
        db = {
            "page:10:0001": {
                "unit_id": "page:10:0001",
                "page_id": 10,
                "page_title": "Lúa ST25",
                "section_path": "Đặc điểm nông học",
                "unit_index": 1,
                "clean_text": (
                    "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân. "
                    "Thời gian sinh trưởng từ 95 đến 105 ngày, chống chịu khá với bệnh đạo ôn."
                ),
            },
            "page:10:0002": {
                "unit_id": "page:10:0002",
                "page_id": 10,
                "page_title": "Lúa ST25",
                "section_path": "Nguồn gốc chọn tạo",
                "unit_index": 2,
                "clean_text": (
                    "Giống ST25 do nhóm tác giả Hồ Quang Cua, Trần Tấn Phương và Nguyễn Thị Thu Hương "
                    "chọn tạo tại Sóc Trăng và đạt giải Gạo ngon nhất thế giới năm 2019."
                ),
            },
            "page:11:0003": {
                "unit_id": "page:11:0003",
                "page_id": 11,
                "page_title": "Cây Lúa",
                "section_path": "Phân loại",
                "unit_index": 3,
                "clean_text": "Lúa (Oryza sativa) thuộc họ Hòa thảo (Poaceae), bộ Hòa thảo (Poales).",
            },
        }
        return [db[uid] for uid in params.get("unit_ids") or [] if uid in wanted and uid in db]
    if "MATCH (u:DoanVanBan {unit_id: $unit_id})" in q:
        uid = params.get("unit_id")
        if uid != "page:10:0001":
            return []
        return [
            {
                "unit_id": "page:10:0001",
                "page_id": 10,
                "page_title": "Lúa ST25",
                "section_path": "Đặc điểm nông học",
                "unit_index": 1,
                "clean_text": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
                "prev_unit": {
                    "unit_id": "page:10:0000",
                    "section_path": "Mở đầu",
                    "clean_text": "ST25 là giống lúa thơm đặc sản Sóc Trăng.",
                },
                "next_unit": {
                    "unit_id": "page:10:0002",
                    "section_path": "Nguồn gốc chọn tạo",
                    "clean_text": "Giống ST25 do nhóm tác giả Hồ Quang Cua chọn tạo.",
                },
            }
        ]
    if "wikicrop_vietnamese_ft" in q:
        return [
            {
                "nhan": ["ThucTheCayTrong", "GiongCay"],
                "entity_key": "variety:lua:st25",
                "ten_chinh": "Lúa ST25",
                "cach_goi": ["ST25", "Gạo ST25"],
                "mo_ta": "Giống lúa thơm Sóc Trăng",
                "match_score": 4.2,
            }
        ]
    if "RETURN labels(n) AS labels" in q:
        if params.get("entity_key") != "variety:lua:st25":
            return []
        return [
            {
                "labels": ["ThucTheCayTrong", "GiongCay"],
                "entity_key": "variety:lua:st25",
                "ten": "Lúa ST25",
                "cach_goi": ["ST25", "Gạo ST25"],
                "mo_ta": "Giống lúa thơm Sóc Trăng",
            }
        ]
    if "THUOC_PHAN_LOAI]->(leaf:PhanLoaiSinhHoc)" in q:
        return [
            {"taxon_key": "taxon:loai:oryza_sativa", "ten": "Oryza sativa", "rank": "loai"},
            {"taxon_key": "taxon:ho:poaceae", "ten": "Poaceae", "rank": "ho"},
        ]
    if "MATCH (n:ThucTheCayTrong|KhaiNiemMien)-[r]->(m:ThucTheCayTrong|KhaiNiemMien)" in q:
        return [
            {
                "src_key": "variety:lua:st25",
                "src_name": "Lúa ST25",
                "src_labels": ["GiongCay"],
                "rel_type": "DUOC_CHON_TAO_BOI",
                "dst_key": "tacgia:ho_quang_cua",
                "dst_name": "Hồ Quang Cua",
                "dst_labels": ["TacGiaDonVi"],
            }
        ]
    if "MATCH (n)-[:CO_QUAN_SAT]->(q:QuanSatTinhTrang)" in q:
        return [
            {
                "fact_id": "obs:st25:yield",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa ST25",
                "trait_name": "Năng suất",
                "raw_value": "6,5 - 7,0",
                "unit_raw": "tấn/ha",
                "season": "Đông Xuân",
                "evidence": [
                    {
                        "unit_id": "page:10:0001",
                        "page_title": "Lúa ST25",
                        "quote": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
                    }
                ],
            }
        ]
    if "MATCH (n)-[:MO_TA_TRONG]->(doc:TaiLieuNguon)-[:CO_DOAN_VAN]->(u:DoanVanBan)" in q:
        return [
            {
                "unit_id": "page:10:0001",
                "page_id": 10,
                "page_title": "Lúa ST25",
                "section_path": "Đặc điểm nông học",
                "clean_text": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
            }
        ]
    if "MATCH (g:NhomCay)" in q:
        return [
            {
                "key": "group:cay_luong_thuc",
                "ten": "Cây lương thực",
                "crop_count": 12,
                "variety_count": 180,
                "sample_crops": ["Lúa", "Ngô", "Khoai lang"],
            },
            {
                "key": "group:cay_an_qua",
                "ten": "Cây ăn quả",
                "crop_count": 28,
                "variety_count": 140,
                "sample_crops": ["Bưởi", "Xoài", "Sầu riêng"],
            },
        ]
    if "MATCH (c:CongDong)-[:TOM_TAT]->(e:ThucTheCayTrong)-[:MO_TA_TRONG]->" in q:
        return [
            {
                "unit_id": "page:11:0000",
                "page_id": 11,
                "page_title": "Cây Lúa",
                "section_path": "Tổng quan",
                "unit_index": 0,
                "clean_text": "Cây lúa (Oryza sativa) là cây lương thực chủ lực thuộc họ Hòa thảo.",
            }
        ]
    return []


def test_synthesizer_reexports_and_include_context_compat() -> None:
    import importlib.util
    from pathlib import Path

    from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer as SrcSynth

    eval_path = Path(__file__).resolve().parents[1] / "scripts" / "archive" / "eval_thesis_benchmark.py"
    spec = importlib.util.spec_from_file_location("eval_thesis_benchmark", eval_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.OfflineEvidenceSynthesizer is SrcSynth

    # Kiểm tra tham số include_context mặc định giữ nguyên format cũ, bật lên trả context
    fake_rows_driver = _FakeDriver(
        lambda q, _p: (
            [{"b": "hash", "m": "hash", "d": 384}]
            if "PhienChay" in q
            else (
                [
                    {
                        "nhan": ["ThucTheCayTrong", "GiongCay"],
                        "entity_key": "variety:lua:st25",
                        "ten_chinh": "Lúa ST25",
                        "cach_goi": ["ST25"],
                        "mo_ta": "",
                        "match_score": 5.0,
                    }
                ]
                if "wikicrop_vietnamese_ft" in q
                else (
                    [
                        {
                            "chunk_id": "page:10:0001",
                            "score": 0.91,
                            "trang_nguon": "Lúa ST25",
                            "noi_dung": "Giống lúa ST25 có năng suất 6,5 - 7,0 tấn/ha.",
                            "du_kien_lien_ket": [],
                        }
                    ]
                    if "doan_van_embedding_index" in q
                    else []
                )
            )
        )
    )
    engine = WikiCropGraphRAG(
        neo4j_driver=fake_rows_driver,
        embed_query_fn=lambda _q: [0.1] * 384,
        transport=SrcSynth(),
    )
    plain = engine.answer("Giống lúa ST25 có năng suất bao nhiêu?", mode="local", include_context=False)
    assert "context" not in plain
    assert not plain["refused"]

    with_ctx = engine.answer("Giống lúa ST25 có năng suất bao nhiêu?", mode="local", include_context=True)
    assert "context" in with_ctx
    assert with_ctx["context"]["source"] == "neo4j"
    assert len(with_ctx["context"]["text_units"]) == 1


def test_web_health_and_suggestions() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    driver = _FakeDriver(_sample_driver_runner)
    app = create_app(engine=_FakeEngine(), explorer=Neo4jExplorer(driver, "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["neo4j_connected"] is True
    assert body["database"] == "99ccf254"
    assert body["stats"]["pages"] == 422
    assert body["stats"]["facts"] == 14144

    r_sug = client.get("/api/suggestions")
    assert r_sug.status_code == 200
    sugs = r_sug.json()["suggestions"]
    assert len(sugs) >= 4
    assert all("query" in s and "category" in s for s in sugs)


def test_web_health_degraded_when_neo4j_unavailable() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _boom(_q: str, _p: dict[str, Any]) -> list[dict[str, Any]]:
        raise OSError("Neo4j unreachable")

    app = create_app(engine=_FakeEngine(), explorer=Neo4jExplorer(_FakeDriver(_boom), "neo4j"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 503
    data = r.json()
    assert data["status"] == "degraded"
    assert data["neo4j_connected"] is False


def test_ask_returns_answer_points_and_source_excerpts_priority() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    fake_resp = {
        "mode_used": "hybrid",
        "answer": "Lúa ST25 Năng suất: 6,5 - 7,0 tấn/ha (Đông Xuân) | Thời gian sinh trưởng 95 - 105 ngày",
        "citations": [
            {
                "source_id": "page:10:0001",
                "page_title": "Lúa ST25",
                "quote": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
            }
        ],
        "communities_used": ["comm:lua"],
        "entities_used": ["Lúa ST25"],
        "refused": False,
        "context": {
            "mode_used": "hybrid",
            "source": "neo4j",
            "entities": [
                {
                    "entity_key": "variety:lua:st25",
                    "label": "GiongCay",
                    "ten": "Lúa ST25",
                    "cach_goi": ["ST25"],
                }
            ],
            "facts": [
                {
                    "fact_id": "obs:st25:origin",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_name": "Lúa ST25",
                    "trait_name": "Tác giả",
                    "raw_value": "Hồ Quang Cua",
                    "unit_raw": "",
                    "evidence": [
                        {
                            "unit_id": "page:10:0002",
                            "page_title": "Lúa ST25",
                            "quote": "Giống ST25 do nhóm tác giả Hồ Quang Cua",
                        }
                    ],
                },
                {
                    "fact_id": "obs:st25:quarantined",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_name": "Nhiễu",
                    "source_quarantined": True,
                    "evidence": [{"unit_id": "page:245:0000", "page_title": "Nhiễu", "quote": "bad"}],
                },
            ],
            "relationships": [
                {
                    "src_key": "variety:lua:st25",
                    "src_name": "Lúa ST25",
                    "src_labels": ["GiongCay"],
                    "rel_type": "DUOC_CHON_TAO_BOI",
                    "dst_key": "tacgia:ho_quang_cua",
                    "dst_name": "Hồ Quang Cua",
                    "dst_labels": ["TacGiaDonVi"],
                }
            ],
            "text_units": [
                {
                    "chunk_id": "page:10:0001",
                    "trang_nguon": "Lúa ST25",
                    "noi_dung": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
                    "score": 0.92,
                },
                {
                    "chunk_id": "page:11:0003",
                    "trang_nguon": "Cây Lúa",
                    "noi_dung": "Lúa (Oryza sativa) thuộc họ Hòa thảo (Poaceae), bộ Hòa thảo (Poales).",
                    "score": 0.84,
                },
            ],
            "communities": [],
        },
    }
    engine = _FakeEngine(fake_resp)
    app = create_app(engine=engine, explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)

    r = client.post("/api/ask", json={"query": "Giống lúa ST25 có năng suất bao nhiêu?", "mode": "auto", "top_k": 6})
    assert r.status_code == 200
    assert engine.calls[0]["include_context"] is True

    data = r.json()
    assert data["refused"] is False
    assert len(data["answer_points"]) == 2
    assert "6,5 - 7,0 tấn/ha" in data["answer_points"][0]

    excerpts = data["source_excerpts"]
    # Thứ tự ưu tiên: citation -> fact_evidence (lọc sạch trang loài cha Lúa không nhắc ST25 ở v7.6 F-RT-11)
    assert [e["unit_id"] for e in excerpts] == ["page:10:0001", "page:10:0002"]
    assert [e["excerpt_origin"] for e in excerpts] == ["citation", "fact_evidence"]
    assert "chống chịu khá với bệnh đạo ôn" in excerpts[0]["full_text"]
    assert excerpts[0]["page_title"] == "Lúa ST25"
    assert excerpts[1]["related_facts"] == ["Lúa ST25 — Tác giả: Hồ Quang Cua"]
    assert len(data["facts"]) == 1  # fact bị source_quarantined đã bị loại


def test_ask_validation_refusal_and_service_error() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    driver = _FakeDriver(_sample_driver_runner)
    explorer = Neo4jExplorer(driver, "99ccf254")

    # Empty query -> 422
    app_ok = create_app(engine=_FakeEngine({"refused": True, "answer": "Không tìm thấy.", "mode_used": "local", "citations": [], "communities_used": [], "entities_used": []}), explorer=explorer, local_ai_backend=_OfflineSLMBackend())
    client_ok = TestClient(app_ok)
    assert client_ok.post("/api/ask", json={"query": "   "}).status_code == 422

    # Refusal -> source_excerpts rỗng
    r_ref = client_ok.post("/api/ask", json={"query": "Sầu riêng trồng trên sao Hỏa?"})
    assert r_ref.status_code == 200
    assert r_ref.json()["refused"] is True
    assert r_ref.json()["source_excerpts"] == []

    # Neo4j/engine error -> 503
    app_err = create_app(engine=_FakeEngine(error=RuntimeError("Neo4j timeout")), explorer=explorer, local_ai_backend=_OfflineSLMBackend())
    r_err = TestClient(app_err).post("/api/ask", json={"query": "Lúa ST25"})
    assert r_err.status_code == 503


def test_document_passage_and_explore_endpoints() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    app = create_app(engine=_FakeEngine(), explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)

    r_pass = client.get("/api/document/passage/page:10:0001")
    assert r_pass.status_code == 200
    p_data = r_pass.json()
    assert p_data["page_title"] == "Lúa ST25"
    assert p_data["prev_unit"]["unit_id"] == "page:10:0000"
    assert p_data["next_unit"]["unit_id"] == "page:10:0002"
    assert client.get("/api/document/passage/page:999:9999").status_code == 404

    r_search = client.get("/api/explore/search", params={"q": "ST25"})
    assert r_search.status_code == 200
    assert r_search.json()["items"][0]["entity_key"] == "variety:lua:st25"

    r_ent = client.get("/api/explore/entity/variety:lua:st25")
    assert r_ent.status_code == 200
    ent = r_ent.json()
    assert ent["entity"]["ten"] == "Lúa ST25"
    assert len(ent["taxonomy"]) == 2
    assert len(ent["relationships"]) == 1
    assert len(ent["facts"]) == 1
    assert len(ent["source_excerpts"]) == 1
    assert client.get("/api/explore/entity/variety:unknown:none").status_code == 404


def test_frontend_static_routes_served() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    app = create_app(engine=_FakeEngine(), explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200
    assert "no-store" in r_idx.headers.get("cache-control", "").lower()
    assert 'data-zoom="labels"' in r_idx.text
    assert re.search(r'/static/app\.js\?v=\d+', r_idx.text)
    assert "Trích xuất từ tài liệu gốc" in r_idx.text
    assert 'id="topk-select"' not in r_idx.text
    assert 'id="mode-select"' not in r_idx.text
    assert "Cách tìm kiếm:" not in r_idx.text
    assert "Số tài liệu đối chiếu:" not in r_idx.text
    assert "AI tự động chuẩn hóa câu hỏi" in r_idx.text
    r_css = client.get("/static/styles.css")
    assert r_css.status_code == 200
    assert "no-cache" in r_css.headers.get("cache-control", "").lower()
    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "no-cache" in r_js.headers.get("cache-control", "").lower()
    assert "initGraphPhysicsModel" in r_js.text
    assert "Trích xuất từ tài liệu gốc" in r_js.text


def test_no_dangling_colon_and_table_regrouping() -> None:
    import json

    from wikicrop_kg.graph.graphrag_query import _SYSTEM_GRAPHRAG_ANSWER, GraphRAGAnswer
    from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
    from wikicrop_kg.web.app import create_app, split_answer_points
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer, format_fact_summary

    # 1) Kiểm tra OfflineEvidenceSynthesizer không sinh '<Tên> :' khi fact thiếu raw_value/trait_name
    synth = OfflineEvidenceSynthesizer()
    ctx_payload = {
        "query": "giống lúa nào cho chất lượng tốt nhất",
        "mode_used": "local",
        "entities": [{"entity_key": "variety:lua:nang_hoa_9", "label": "GiongCay", "ten": "Lúa Nàng Hoa 9", "cach_goi": []}],
        "facts": [
            {
                "fact_id": "obs:empty",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa Nàng Hoa 9",
                "trait_name": "",
                "raw_value": "",
                "summary": "",
                "evidence": [],
            },
            {
                "fact_id": "obs:with_summary",
                "fact_type": "QuanSatTinhTrang",
                "subject_name": "Lúa OM5451",
                "trait_name": "",
                "raw_value": "",
                "summary": "Hạt gạo thon dài, cơm dẻo, chất lượng xuất khẩu.",
                "evidence": [{"unit_id": "page:10:0001", "page_title": "Lúa OM5451", "quote": "Hạt gạo thon dài, cơm dẻo"}],
            },
        ],
        "relationships": [],
        "text_units": [],
        "communities": [],
        "global_map_points": [],
    }
    raw_out, _, _, _ = synth.extract_raw(
        json.dumps(ctx_payload, ensure_ascii=False),
        _SYSTEM_GRAPHRAG_ANSWER,
        GraphRAGAnswer.model_json_schema(),
    )
    ans = json.loads(raw_out)
    assert "Lúa Nàng Hoa 9 :" not in ans["answer"]
    assert "Hạt gạo thon dài" in ans["answer"]

    # 2) format_fact_summary không trả dấu ':' rỗng
    assert format_fact_summary(ctx_payload["facts"][0]) == ""
    assert "Hạt gạo thon dài" in format_fact_summary(ctx_payload["facts"][1])

    # 3) split_answer_points gom dòng bảng STT & Việt hóa nhãn cạnh Neo4j & bỏ '<Tên> :'
    pts = split_answer_points(
        "STT: 37 | Tên giống lúa: Lúa VND95-20 | Năng suất: Chưa rõ | Đặc tính gạo/Cơm: Hạt thon dài"
        " | Lúa OM3 : | Lúa HD16 CO_NGUON_GOC_TU 238H | Lúa THICH_HOP_VOI thoát nước tốt"
    )
    assert len(pts) == 3
    assert pts[0] == "Tên giống lúa: Lúa VND95-20 — Đặc tính gạo/Cơm: Hạt thon dài"
    assert pts[1] == "Lúa HD16 có nguồn gốc từ 238H"
    assert pts[2] == "Lúa thích hợp với thoát nước tốt"

    # 4) /api/ask lọc bỏ fact format rỗng khỏi facts & related_facts
    eng = _FakeEngine(
        {
            "mode_used": "local",
            "answer": ans["answer"],
            "citations": [],
            "communities_used": [],
            "entities_used": ["Lúa Nàng Hoa 9"],
            "refused": False,
            "context": ctx_payload,
        }
    )
    app = create_app(engine=eng, explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    r = TestClient(app).post("/api/ask", json={"query": "giống lúa nào cho chất lượng tốt nhất"})
    assert r.status_code == 200
    body = r.json()
    assert len(body["facts"]) == 1
    assert all(not p.endswith(":") for p in body["answer_points"])


def test_web_answer_formatter_focus_and_comparison() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    raw_ans = (
        "Giống lúa ST25 có khả năng sinh trưởng tốt, lá cứng, mật độ gieo cấy lý tưởng là 30 - 35 khóm/m2. | "
        "Lúa CO_XUAT_XU_TU châu Phi | "
        "Lúa BAO_GOM Indica | "
        "Lúa ST25 Chiều cao cây: 105 - 110 cm | "
        "Lúa ST25 Thời gian sinh trưởng: 105 - 115 ngày (Vụ Xuân) | "
        "Lúa ST25 Thời gian sinh trưởng: 102 - 110 ngày (Vụ Mùa) | "
        "ST25 là giống lúa ngắn ngày, thời gian sinh trưởng vụ Xuân từ 105 - 115 ngày và vụ Mùa từ 102 - 110 ngày."
    )
    entities = [
        {"entity_key": "variety:lua:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
        {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
    ]
    facts = [
        {
            "fact_id": "obs:1",
            "fact_type": "QuanSatTinhTrang",
            "subject_name": "Lúa ST25",
            "trait_name": "Thời gian sinh trưởng",
            "raw_value": "105 - 115",
            "unit_raw": "ngày",
            "season": "Vụ Xuân",
        },
        {
            "fact_id": "obs:2",
            "fact_type": "QuanSatTinhTrang",
            "subject_name": "Lúa ST25",
            "trait_name": "Thời gian sinh trưởng",
            "raw_value": "102 - 110",
            "unit_raw": "ngày",
            "season": "Vụ Mùa",
        },
        {
            "fact_id": "obs:3",
            "fact_type": "QuanSatTinhTrang",
            "subject_name": "Lúa",
            "trait_name": "Số loài",
            "raw_value": "2",
            "unit_raw": "loài",
        },
        {
            "fact_id": "obs:4",
            "fact_type": "QuanSatTinhTrang",
            "subject_name": "Sầu riêng không gai",
            "trait_name": "Năng suất trung bình",
            "raw_value": "15 - 25",
            "unit_raw": "tấn/ha/năm",
        },
    ]
    rels = [
        {"src_name": "Lúa", "rel_type": "BAO_GOM", "dst_name": "Lúa ST25"},
        {"src_name": "Lúa", "rel_type": "CO_XUAT_XU_TU", "dst_name": "châu Phi"},
    ]
    formatted = format_web_answer(
        "Lúa ST25 có dễ trồng không?",
        raw_ans,
        mode_used="local",
        entities=entities,
        facts=facts,
        relationships=rels,
    )
    joined_prose = " ".join(formatted["summary_paragraphs"])
    assert "châu Phi" not in joined_prose
    assert "Indica" not in joined_prose
    assert "30 - 35 khóm/m2" in joined_prose
    assert "ngắn ngày" in joined_prose
    # Gộp Vụ Xuân + Vụ Mùa thành 1 dòng bảng duy nhất cho Lúa ST25, bỏ thông số cây cha "Lúa"
    assert len(formatted["key_specs"]) == 1
    assert formatted["key_specs"][0]["subject"] == "Lúa ST25"
    assert "105 - 115 ngày (Vụ Xuân)" in formatted["key_specs"][0]["value"]
    assert "102 - 110 ngày (Vụ Mùa)" in formatted["key_specs"][0]["value"]

    # So sánh 2 giống giữ nguyên cả 2 đối tượng trong key_specs
    cmp_fmt = format_web_answer(
        "So sánh Mía K93-236 và Mía KK2",
        "Mía K93-236 chịu hạn tốt. | Mía KK2 cho năng suất cao.",
        entities=[
            {"entity_key": "v1", "label": "GiongCay", "ten": "Mía K93-236", "cach_goi": ["K93-236"]},
            {"entity_key": "v2", "label": "GiongCay", "ten": "Mía KK2", "cach_goi": ["KK2"]},
        ],
        facts=[
            {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_name": "Mía K93-236", "trait_name": "Năng suất", "raw_value": "90", "unit_raw": "tấn/ha"},
            {"fact_id": "f2", "fact_type": "QuanSatTinhTrang", "subject_name": "Mía KK2", "trait_name": "Năng suất", "raw_value": "105", "unit_raw": "tấn/ha"},
        ],
    )
    assert {s["subject"] for s in cmp_fmt["key_specs"]} == {"Mía K93-236", "Mía KK2"}


def test_web_answer_formatter_pest_focus_filters_unrelated_pests() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    raw_ans = (
        "Lúa phòng trừ Bệnh đạo ôn bằng New Hinosan 30EC, Kitazin 50EC, Kasai 21,2% | "
        "Lúa phòng trừ Bệnh đạo ôn bằng Fujione 40EC, Beam 75WP | "
        "Lúa HD16 phòng trừ Bệnh đạo ôn bằng Azoxystrobin, Tricyclazole | "
        "Khi mật độ rầy cám từ 18 - 27 con/khóm có thể dùng Bassa 50 EC."
    )
    entities = [
        {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
        {"entity_key": "saubenh:dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn", "cach_goi": ["đạo ôn"]},
    ]
    facts = [
        {
            "fact_id": "pest:1",
            "fact_type": "HuongDanDacTri",
            "subject_name": "Lúa",
            "target_pests": ["Bệnh đạo ôn"],
            "materials": ["Fujione 40EC", "Beam 75WP"],
            "dosage_text": "",
            "timing_text": "trừ đạo ôn lá, cổ bông",
        },
        {
            "fact_id": "pest:2",
            "fact_type": "HuongDanDacTri",
            "subject_name": "Lúa",
            "target_pests": ["Bệnh khô vằn"],
            "materials": ["Validacin 3SL"],
            "dosage_text": "",
            "timing_text": "",
        },
        {
            "fact_id": "pest:3",
            "fact_type": "HuongDanDacTri",
            "subject_name": "Lúa HD16",
            "target_pests": ["Bệnh đạo ôn"],
            "materials": ["Azoxystrobin", "Tricyclazole"],
            "dosage_text": "",
            "timing_text": "ngay khi phát hiện vết bệnh",
        },
        {
            "fact_id": "pest:4",
            "fact_type": "HuongDanDacTri",
            "subject_name": "Lúa",
            "target_pests": ["Sâu năn hại lúa"],
            "materials": ["Furadan 3G"],
            "dosage_text": "",
            "timing_text": "",
        },
        {
            "fact_id": "pest:5",
            "fact_type": "HuongDanDacTri",
            "subject_name": "Lúa HDR7",
            "target_pests": ["Bệnh đạo ôn"],
            "materials": ["Fujione 40EC", "Katana 20SC"],
            "dosage_text": "",
            "timing_text": "",
        },
    ]
    formatted = format_web_answer(
        "Bệnh đạo ôn trên cây lúa phòng trừ bằng thuốc hoặc hoạt chất nào?",
        raw_ans,
        mode_used="hybrid",
        entities=entities,
        facts=facts,
    )
    joined_prose = " ".join(formatted["summary_paragraphs"])
    assert "rầy cám" not in joined_prose
    assert "Bassa 50 EC" not in joined_prose
    assert "Bệnh khô vằn" not in joined_prose
    assert "Lúa phòng trừ Bệnh đạo ôn bằng" not in joined_prose
    assert "Lúa HD16" in joined_prose
    assert "Lúa HDR7" in joined_prose

    subjects = [r["subject"] for r in formatted["key_specs"]]
    labels = [r["label"] for r in formatted["key_specs"]]
    assert subjects == ["Lúa (hướng dẫn chung)", "Lúa HD16", "Lúa HDR7"]
    assert all("đạo ôn" in lbl.lower() for lbl in labels)
    assert all("khô vằn" not in lbl.lower() and "sâu năn" not in lbl.lower() for lbl in labels)


def test_global_overview_uses_crop_groups_and_drops_fragments() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    eng = _FakeEngine(
        {
            "mode_used": "global",
            "answer": "dùng kim tiêm vào lỗ đục kết hợp với thuốc bám dính sinh học để diệt sâu non.",
            "citations": [{"source_id": "comm:1", "page_title": "Cộng đồng", "quote": "dùng kim tiêm..."}],
            "communities_used": ["comm:1"],
            "entities_used": [],
            "refused": False,
            "context": {
                "mode_used": "global",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [
                    {
                        "community_key": "comm:1",
                        "tieu_de": "Nhóm cây lương thực và lúa gạo",
                        "tom_tat": "Tập trung vào lúa và cây lương thực.",
                    }
                ],
            },
        }
    )
    app = create_app(engine=eng, explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    r = TestClient(app).post(
        "/api/ask",
        json={
            "query": "Tổng hợp các nhóm cây trồng chính và đặc điểm nổi bật trong WikiCrop?",
            "mode": "global",
            "top_k": 4,
        },
    )
    assert r.status_code == 200
    body = r.json()
    joined_prose = " ".join(body["summary_paragraphs"])
    assert "dùng kim tiêm" not in joined_prose
    assert "Cây lương thực" in joined_prose
    assert "Cây ăn quả" in joined_prose
    assert len(body["key_specs"]) == 2
    assert {s["subject"] for s in body["key_specs"]} == {"Cây lương thực", "Cây ăn quả"}
    assert body["graph_mode"] == "analytical_ranking"
    assert len(body["relationships"]) >= 2
    assert all(rel["rel_type"] == "BAO_GOM" for rel in body["relationships"])
    assert len(body["source_excerpts"]) >= 1
    assert body["source_excerpts"][0]["page_title"] == "Cây Lúa"


def test_global_mode_dynamic_specific_crop_without_whitelist() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _mango_runner(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        if "wikicrop_vietnamese_ft" in q:
            return [
                {
                    "nhan": ["ThucTheCayTrong", "CayTrong"],
                    "entity_key": "crop:xoai",
                    "ten_chinh": "Xoài",
                    "cach_goi": ["Cây xoài"],
                    "mo_ta": "Cây ăn quả nhiệt đới phổ biến.",
                    "match_score": 4.8,
                }
            ]
        if "MATCH (g:NhomCay)" in q:
            return [
                {
                    "key": "group:cay_luong_thuc",
                    "ten": "Cây lương thực",
                    "crop_count": 12,
                    "variety_count": 180,
                    "sample_crops": ["Lúa", "Ngô"],
                },
                {
                    "key": "group:cay_an_qua",
                    "ten": "Cây ăn quả",
                    "crop_count": 28,
                    "variety_count": 140,
                    "sample_crops": ["Xoài", "Bưởi"],
                },
            ]
        if "IN $focus_keys" in q and "MO_TA_TRONG" in q:
            return [
                {
                    "unit_id": "page:77:0000",
                    "page_id": 77,
                    "page_title": "Cây Xoài",
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": "Xoài là cây ăn quả nhiệt đới lâu năm trồng phổ biến tại Đồng bằng sông Cửu Long.",
                }
            ]
        return []

    eng = _FakeEngine(
        {
            "mode_used": "global",
            "answer": "Cộng đồng cây ăn quả nhiệt đới gồm Xoài, Chôm chôm.",
            "citations": [],
            "communities_used": ["comm:fruit"],
            "entities_used": [],
            "refused": False,
            "context": {
                "mode_used": "global",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [
                    {
                        "community_key": "comm:rice",
                        "tieu_de": "Nhóm cây lương thực và lúa gạo",
                        "tom_tat": "Tập trung vào các giống lúa cao sản.",
                        "target_entities": ["Lúa", "Lúa ST25"],
                    },
                    {
                        "community_key": "comm:fruit",
                        "tieu_de": "Cụm cây ăn quả nhiệt đới (Xoài)",
                        "tom_tat": "Xoài thích hợp vùng đất phù sa thoát nước tốt và cần phòng bệnh thán thư.",
                        "target_entities": ["Xoài", "Xoài Cát Hòa Lộc"],
                        "sau_benh_chinh": ["Bệnh thán thư"],
                        "ky_thuat_chinh": ["Tỉa cành tạo tán"],
                    },
                ],
            },
        }
    )
    app = create_app(engine=eng, explorer=Neo4jExplorer(_FakeDriver(_mango_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    r = TestClient(app).post(
        "/api/ask",
        json={"query": "Tổng hợp về cây xoài", "mode": "global", "top_k": 4},
    )
    assert r.status_code == 200
    body = r.json()
    joined_prose = " ".join(body["summary_paragraphs"])
    assert "nhóm canh tác chính" not in joined_prose
    assert "Cây lương thực" not in joined_prose
    assert "Xoài" in joined_prose
    assert any(e["entity_key"] == "crop:xoai" for e in body["entities"])
    assert len(body["key_specs"]) == 1
    assert "Xoài" in body["key_specs"][0]["subject"]
    assert any(ex["page_title"] == "Cây Xoài" for ex in body["source_excerpts"])


def test_cultivation_steps_included_in_key_specs() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    formatted = format_web_answer(
        "Kỹ thuật làm đất và bón phân cho dưa hấu?",
        "Dưa hấu cần lên luống cao thoát nước tốt và bón phân cân đối.",
        mode_used="hybrid",
        entities=[{"entity_key": "crop:dua_hau", "label": "CayTrong", "ten": "Dưa hấu", "cach_goi": []}],
        facts=[
            {
                "fact_id": "step:1",
                "fact_type": "BuocCanhTac",
                "subject_name": "Dưa hấu",
                "phase": "lam_dat",
                "summary": "Cày bừa kỹ, lên luống rộng 2,5 - 3 m, cao 25 - 30 cm để thoát nước tốt.",
                "materials": ["Vôi bột"],
                "avoid_materials": [],
            },
            {
                "fact_id": "step:2",
                "fact_type": "BuocCanhTac",
                "subject_name": "Dưa hấu",
                "phase": "bon_phan",
                "summary": "Bón lót phân chuồng hoai mục và lân; bón thúc NPK chia làm 3 đợt.",
                "materials": ["Phân chuồng hoai mục", "NPK"],
                "avoid_materials": ["Phân tươi chưa ủ"],
            },
            {
                "fact_id": "step:3",
                "fact_type": "BuocCanhTac",
                "subject_name": "Dưa hấu",
                "phase": "thu_hoach",
                "summary": "Thu hoạch khi cuống quả có tua khô và gõ nghe tiếng trầm.",
                "materials": [],
                "avoid_materials": [],
            },
        ],
    )
    labels = [row["label"] for row in formatted["key_specs"]]
    assert labels == ["Làm đất", "Bón phân"]
    assert "Thu hoạch & bảo quản" not in labels
    assert "Vật tư: Vôi bột" in formatted["key_specs"][0]["value"]
    assert "Tránh: Phân tươi chưa ủ" in formatted["key_specs"][1]["value"]


def test_global_source_excerpts_diverse_pages() -> None:
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _diverse_runner(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        if "MATCH (c:CongDong)-[:TOM_TAT]->(e:ThucTheCayTrong)-[:MO_TA_TRONG]->" in q:
            return [
                {
                    "unit_id": "page:11:0000",
                    "page_id": 11,
                    "page_title": "Cây Lúa",
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": "Cây lúa là cây lương thực quan trọng hàng đầu.",
                },
                {
                    "unit_id": "page:22:0000",
                    "page_id": 22,
                    "page_title": "Cây Ngô",
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": "Cây ngô thích hợp đất phù sa và đất thịt nhẹ giàu hữu cơ.",
                },
            ]
        if "MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)-[:MO_TA_TRONG]->" in q:
            return [
                {
                    "unit_id": "page:33:0000",
                    "page_id": 33,
                    "page_title": "Bưởi da xanh",
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": "Bưởi da xanh là giống cây ăn quả đặc sản vùng nhiệt đới.",
                },
                {
                    "unit_id": "page:44:0000",
                    "page_id": 44,
                    "page_title": "Cà phê vối",
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": "Cà phê vối là cây công nghiệp lâu năm chủ lực vùng Tây Nguyên.",
                },
            ]
        return []

    explorer = Neo4jExplorer(_FakeDriver(_diverse_runner), "99ccf254")
    excerpts = explorer.get_global_source_excerpts(
        communities=[{"community_key": "comm:1"}],
        crop_groups=[{"key": "g:1"}, {"key": "g:2"}],
        limit=6,
    )
    titles = [ex["page_title"] for ex in excerpts]
    assert len(excerpts) == 4
    assert len(set(titles)) == 4
    assert set(titles) == {"Cây Lúa", "Cây Ngô", "Bưởi da xanh", "Cà phê vối"}


def test_ask_respects_requested_top_k_for_excerpts() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    many_units = [
        {
            "unit_id": f"page:{i}:0000",
            "page_id": i,
            "page_title": f"Cây thử nghiệm {i}",
            "clean_text": f"Đoạn tài liệu số {i} mô tả đặc điểm nông học chi tiết.",
            "score": round(0.95 - i * 0.01, 3),
        }
        for i in range(1, 13)
    ]

    local_eng = _FakeEngine(
        {
            "mode_used": "local",
            "answer": "Thông tin nông học tổng hợp.",
            "citations": [],
            "communities_used": [],
            "entities_used": [],
            "refused": False,
            "context": {
                "mode_used": "local",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": many_units,
                "communities": [],
            },
        }
    )

    def _many_runner(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        lim = int(params.get("limit") or 10)
        if "u.unit_id IN $unit_ids" in q:
            return [
                {
                    "unit_id": u["unit_id"],
                    "page_id": u["page_id"],
                    "page_title": u["page_title"],
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": u["clean_text"],
                }
                for u in many_units
                if u["unit_id"] in set(params.get("unit_ids") or [])
            ]
        if "MATCH (g:NhomCay)" in q and "OPTIONAL MATCH" in q:
            return [
                {
                    "key": "group:cay_luong_thuc",
                    "ten": "Cây lương thực",
                    "crop_count": 10,
                    "variety_count": 50,
                    "sample_crops": ["Lúa"],
                }
            ]
        if "MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)-[:MO_TA_TRONG]->" in q:
            return [
                {
                    "unit_id": u["unit_id"],
                    "page_id": u["page_id"],
                    "page_title": u["page_title"],
                    "section_path": "Tổng quan",
                    "unit_index": 0,
                    "clean_text": u["clean_text"],
                }
                for u in many_units[:lim]
            ]
        return []

    local_app = create_app(engine=local_eng, explorer=Neo4jExplorer(_FakeDriver(_many_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(local_app)
    for k in (4, 6, 10):
        resp = client.post("/api/ask", json={"query": "Thông tin nông học?", "mode": "local", "top_k": k})
        assert resp.status_code == 200
        assert len(resp.json()["source_excerpts"]) == k

    global_eng = _FakeEngine(
        {
            "mode_used": "global",
            "answer": "Tổng quan toàn kho.",
            "citations": [],
            "communities_used": ["comm:1"],
            "entities_used": [],
            "refused": False,
            "context": {
                "mode_used": "global",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [{"community_key": "comm:1", "tieu_de": "Cụm tổng quan", "tom_tat": "Tóm tắt."}],
            },
        }
    )
    global_app = create_app(engine=global_eng, explorer=Neo4jExplorer(_FakeDriver(_many_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    g_client = TestClient(global_app)
    for k in (4, 10):
        resp = g_client.post(
            "/api/ask",
            json={"query": "Tổng hợp các nhóm cây trồng chính trong WikiCrop?", "mode": "global", "top_k": k},
        )
        assert resp.status_code == 200
        assert len(resp.json()["source_excerpts"]) == k


def test_ask_auto_scale_allows_over_20_excerpts() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    many_units = [
        {
            "unit_id": f"page:{i}:0000",
            "page_id": i,
            "page_title": f"Giống lúa {i}",
            "clean_text": f"Giống lúa {i} có khả năng kháng đạo ôn và năng suất cao.",
            "score": round(0.95 - i * 0.005, 3),
        }
        for i in range(1, 27)
    ]
    eng = _FakeEngine(
        {
            "mode_used": "hybrid",
            "answer": "Tổng hợp các giống lúa kháng đạo ôn.",
            "citations": [],
            "communities_used": [],
            "entities_used": [],
            "refused": False,
            "context": {
                "mode_used": "hybrid",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": many_units,
                "communities": [],
            },
        }
    )

    def _runner_26(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        if "u.unit_id IN $unit_ids" in q:
            wanted = set(params.get("unit_ids") or [])
            return [
                {
                    "unit_id": u["unit_id"],
                    "page_id": u["page_id"],
                    "page_title": u["page_title"],
                    "section_path": "Đặc điểm",
                    "unit_index": 0,
                    "clean_text": u["clean_text"],
                }
                for u in many_units
                if u["unit_id"] in wanted
            ]
        return []

    app = create_app(engine=eng, explorer=Neo4jExplorer(_FakeDriver(_runner_26), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)

    r_auto = client.post(
        "/api/ask",
        json={"query": "Liệt kê tất cả các giống lúa kháng đạo ôn?", "mode": "auto", "top_k": 0},
    )
    assert r_auto.status_code == 200
    body_auto = r_auto.json()
    assert eng.calls[0]["top_k"] == 20
    assert body_auto["effective_top_k"] == 20
    assert body_auto["total_excerpts"] == 26
    assert len(body_auto["source_excerpts"]) == 26

    r_explicit = client.post(
        "/api/ask",
        json={"query": "Liệt kê tất cả các giống lúa kháng đạo ôn?", "mode": "auto", "top_k": 4},
    )
    assert r_explicit.status_code == 200
    assert len(r_explicit.json()["source_excerpts"]) == 4


def test_bug1_taxonomy_and_rotation_frontloaded() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    tax_fmt = format_web_answer(
        "Họ thực vật của bưởi da xanh là gì?",
        "Đối với áp - xe vú nên dùng lá bưởi 4-7 cái.",
        entities=[{"entity_key": "variety:buoi:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []}],
        facts=[
            {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_name": "Bưởi da xanh", "trait_name": "Đường kính quả", "raw_value": "18-20", "unit_raw": "cm"},
        ],
        taxonomy=[
            {
                "entity_key": "variety:buoi:buoi_da_xanh",
                "subject_name": "Bưởi da xanh",
                "crop_name": "Bưởi",
                "taxa": [
                    {"taxon_key": "taxon:ho:rutaceae", "ten": "Rutaceae", "rank": "Ho"},
                    {"taxon_key": "taxon:chi:citrus", "ten": "Citrus", "rank": "Chi"},
                    {"taxon_key": "taxon:loai:citrus_maxima", "ten": "Citrus maxima", "rank": "Loai"},
                ],
                "crop_groups": ["Cây có múi", "Cây ăn quả"],
            }
        ],
    )
    joined_tax = " ".join(tax_fmt["summary_paragraphs"])
    assert "Rutaceae" in joined_tax
    assert "Citrus maxima" in joined_tax
    assert "áp - xe vú" not in joined_tax
    assert any(s["label"] == "Họ thực vật" and s["value"] == "Rutaceae" for s in tax_fmt["key_specs"])

    rot_fmt = format_web_answer(
        "Cây lạc luân canh với cây gì?",
        "Giống lạc L17. | 1 tơ + 3 gốc + 1 luân canh.",
        entities=[{"entity_key": "crop:lac:arachis_hypogaea", "label": "CayTrong", "ten": "Lạc", "cach_goi": []}],
        relationships=[
            {"src_key": "crop:lac:arachis_hypogaea", "src_name": "Lạc", "src_labels": ["CayTrong"], "rel_type": "LUAN_CANH_VOI", "dst_key": "crop:lua", "dst_name": "Lúa", "dst_labels": ["CayTrong"]},
            {"src_key": "crop:lac:arachis_hypogaea", "src_name": "Lạc", "src_labels": ["CayTrong"], "rel_type": "LUAN_CANH_VOI", "dst_key": "crop:mia", "dst_name": "Mía", "dst_labels": ["CayTrong"]},
        ],
    )
    joined_rot = " ".join(rot_fmt["summary_paragraphs"])
    assert "Lúa" in joined_rot and "Mía" in joined_rot
    assert "1 tơ + 3 gốc" not in joined_rot
    assert rot_fmt["key_specs"][0]["label"] == "Cây trồng luân canh"


def test_bug2_and_bug3_foreign_crop_isolation_and_clean_prose() -> None:
    from wikicrop_kg.web.answer_formatter import filter_excerpts_by_plant_scope, format_web_answer

    fmt = format_web_answer(
        "Bệnh thán thư trên cây xoài phòng trừ bằng thuốc gì?",
        (
            "# Kỹ thuật trồng xoài - https://example.com/xoai | "
            "Lúa DUNG_DE sản xuất lương thực | "
            "Xoài tượng phòng trừ Bệnh thán thư bằng Benlat C"
        ),
        entities=[
            {"entity_key": "crop:xoai", "label": "CayTrong", "ten": "Xoài", "cach_goi": []},
            {"entity_key": "saubenh:than_thu", "label": "SauBenh", "ten": "Bệnh thán thư", "cach_goi": ["thán thư"]},
            {"entity_key": "crop:dieu", "label": "CayTrong", "ten": "Điều", "cach_goi": []},
        ],
        facts=[
            {"fact_id": "p1", "fact_type": "HuongDanDacTri", "subject_name": "Xoài", "subject_key": "crop:xoai", "target_pests": ["Bệnh thán thư"], "materials": ["Benomyl", "Mancozeb"]},
            {"fact_id": "p2", "fact_type": "HuongDanDacTri", "subject_name": "Điều", "subject_key": "crop:dieu", "target_pests": ["Bệnh thán thư"], "materials": ["Gốc đồng"]},
            {"fact_id": "p3", "fact_type": "HuongDanDacTri", "subject_name": "Đậu tương", "subject_key": "crop:dau_tuong", "target_pests": ["Bệnh thán thư"], "materials": ["Somec 2SL"]},
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "https://" not in joined
    assert "DUNG_DE" not in joined
    assert "Điều" not in joined
    assert "Đậu tương" not in joined
    assert {r["subject"] for r in fmt["key_specs"]} == {"Xoài"}

    scoped_ex = filter_excerpts_by_plant_scope(
        "Bệnh thán thư trên cây xoài",
        [
            {"unit_id": "u1", "page_title": "Kỹ thuật trồng và chăm sóc xoài"},
            {"unit_id": "u2", "page_title": "Kỹ thuật trồng và chăm sóc điều"},
            {"unit_id": "u3", "page_title": "Xoài tượng"},
        ],
        entities=[{"entity_key": "crop:xoai", "label": "CayTrong", "ten": "Xoài", "cach_goi": []}],
        relationships=[],
    )
    assert [e["page_title"] for e in scoped_ex] == ["Kỹ thuật trồng và chăm sóc xoài", "Xoài tượng"]


def test_bug4_resistant_varieties_vs_pesticide_treatment() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    fmt = format_web_answer(
        "Liệt kê các giống lúa kháng đạo ôn và đặc điểm năng suất?",
        (
            "Lúa phòng trừ Bệnh đạo ôn bằng Fujione 40EC, Beam 75WP | "
            "Lúa OM3: Tên giống lúa: OM3 | Thời gian sinh trưởng: 98-105 ngày | "
            "Năng suất: 6.0-8.0 tấn/ha | Kháng sâu bệnh: Kháng đạo ôn cấp 3-5"
        ),
        entities=[
            {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
            {"entity_key": "saubenh:dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn", "cach_goi": ["đạo ôn"]},
        ],
        facts=[
            {"fact_id": "p1", "fact_type": "HuongDanDacTri", "subject_name": "Lúa", "subject_key": "crop:lua", "target_pests": ["Bệnh đạo ôn"], "materials": ["Fujione 40EC", "Beam 75WP"]},
            {"fact_id": "o1", "fact_type": "QuanSatTinhTrang", "subject_name": "Lúa ST25", "subject_key": "variety:lua:st25", "trait_name": "Kháng bệnh đạo ôn", "raw_value": "cấp 2"},
            {"fact_id": "o2", "fact_type": "QuanSatTinhTrang", "subject_name": "Lúa ST25", "subject_key": "variety:lua:st25", "trait_name": "Năng suất", "raw_value": "6,5 - 7,0", "unit_raw": "tấn/ha"},
        ],
        relationships=[
            {"src_key": "variety:lua:c70", "src_name": "C70", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:dao_on", "dst_name": "Bệnh đạo ôn", "dst_labels": ["SauBenh"]},
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "Fujione 40EC" not in joined
    assert "Lúa OM3" in joined or "OM3" in joined
    assert "Lúa ST25" in joined
    assert "C70" in joined
    assert all("Phòng trừ" not in r["label"] for r in fmt["key_specs"])


def test_bug5_active_ingredient_focus_without_foreign_crop_noise() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    fmt = format_web_answer(
        "Thuốc có hoạt chất Tricyclazole dùng trị bệnh gì?",
        "Mít: Thường xuyên thăm vườn và phun thuốc chứa Mancozeb, Metalaxyl. | Lúa HD16 dùng Beam 75WP chứa Tricyclazole phòng Bệnh đạo ôn.",
        entities=[{"entity_key": "hoatchatduongchat:tricyclazole", "label": "HoatChatDuongChat", "ten": "Tricyclazole", "cach_goi": []}],
        material_usage=[
            {
                "material_key": "hoatchatduongchat:tricyclazole",
                "material_name": "Tricyclazole",
                "linked_products": ["Beam 75WP", "Katana 20SC"],
                "fact_id": "pest:hd16",
                "subject_name": "Lúa HD16",
                "subject_key": "variety:lua:hd16",
                "target_pests": ["Bệnh đạo ôn"],
                "dosage_text": "",
                "timing_text": "ngay khi phát hiện vết bệnh",
                "evidence": [],
            }
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "Tricyclazole" in joined
    assert "Beam 75WP" in joined
    assert "Bệnh đạo ôn" in joined
    assert "Mancozeb" not in joined
    assert "Mít" not in joined


def test_bug6_market_price_refused_while_nutritional_value_allowed() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    eng = _FakeEngine({"mode_used": "local", "answer": "Sầu riêng có giá trị kinh tế cao.", "refused": False, "context": {}})
    app = create_app(engine=eng, explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app)

    r_price = client.post("/api/ask", json={"query": "Giá sầu riêng hôm nay bao nhiêu tiền 1 kg?"})
    assert r_price.status_code == 200
    body_price = r_price.json()
    assert body_price["refused"] is True
    assert "giá cả thị trường" in body_price["answer"].lower()
    assert len(eng.calls) == 0

    r_econ = client.post("/api/ask", json={"query": "Sầu riêng có giá trị kinh tế như thế nào?"})
    assert r_econ.status_code == 200
    assert r_econ.json()["refused"] is False
    assert len(eng.calls) == 1


def test_bug8_explorer_search_ranks_exact_phrase_first() -> None:
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _search_runner(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        if "wikicrop_vietnamese_ft" in q:
            return [
                {"nhan": ["GiongCay"], "entity_key": "variety:buoi:buoi_do", "ten_chinh": "Bưởi Đỏ", "cach_goi": [], "mo_ta": "", "match_score": 9.0},
                {"nhan": ["GiongCay"], "entity_key": "variety:buoi:buoi_ruby", "ten_chinh": "Bưởi Ruby", "cach_goi": [], "mo_ta": "", "match_score": 8.5},
                {"nhan": ["GiongCay"], "entity_key": "variety:buoi:buoi_da_xanh", "ten_chinh": "Bưởi da xanh", "cach_goi": [], "mo_ta": "", "match_score": 6.2},
            ]
        return []

    explorer = Neo4jExplorer(_FakeDriver(_search_runner), "99ccf254")
    items = explorer.search_entities("bưởi da xanh", limit=10)
    assert items[0]["ten"] == "Bưởi da xanh"
    assert items[0]["entity_key"] == "variety:buoi:buoi_da_xanh"


def test_humanize_relationship_line_and_cross_crop_partner_isolation() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer, humanize_relationship_line

    assert (
        humanize_relationship_line({
            "rel_type": "CO_NGUON_GOC_TU",
            "src_label": "SauBenh",
            "src_key": "saubenh:benh_thoi_nhun",
            "src_name": "Bệnh thối nhũn",
            "dst_name": "Rizoctonia solani",
        })
        == "Bệnh thối nhũn do tác nhân gây bệnh Rizoctonia solani"
    )
    assert (
        humanize_relationship_line({
            "rel_type": "PHAT_SINH_TAI",
            "src_label": "SauBenh",
            "src_key": "saubenh:benh_lun_xoan_la",
            "src_name": "Bệnh lùn xoắn lá",
            "dst_name": "Tiền Giang",
        })
        == "Bệnh lùn xoắn lá phát sinh gây hại tại Tiền Giang"
    )

    fmt = format_web_answer(
        "Cây lạc luân canh với cây gì?",
        "Theo đồ thị tri thức, Lạc luân canh với Lúa, Mía.",
        entities=[{"entity_key": "crop:lac:arachis_hypogaea", "label": "CayTrong", "ten": "Lạc", "cach_goi": ["Đậu phộng"]}],
        facts=[
            {
                "fact_type": "BuocCanhTac",
                "subject_name": "Mía",
                "subject_key": "crop:mia:saccharum",
                "summary": "Luân canh với cây họ đậu (lạc, đậu xanh).",
                "materials": [],
            },
            {
                "fact_type": "BuocCanhTac",
                "subject_name": "Lạc",
                "subject_key": "crop:lac:arachis_hypogaea",
                "summary": "Luân canh với lúa nước và ngô giúp giảm bệnh héo xanh.",
                "materials": [],
            },
        ],
        relationships=[
            {
                "rel_type": "LUAN_CANH_VOI",
                "src_label": "CayTrong",
                "src_key": "crop:lac:arachis_hypogaea",
                "src_name": "Lạc",
                "dst_label": "CayTrong",
                "dst_key": "crop:lua:oryza_sativa",
                "dst_name": "Lúa",
            }
        ],
    )
    assert fmt["summary_paragraphs"][0].startswith("Theo đồ thị tri thức, Lạc có quan hệ luân canh với:")
    assert not any(p.startswith("Mía:") for p in fmt["summary_paragraphs"])


def test_explorer_heading_path_and_quarantine_guards() -> None:
    from pathlib import Path

    from wikicrop_kg.graph.graphrag_query import _BRIDGE_REL_TYPES
    from wikicrop_kg.graph.queries import QUERY_HYBRID_VECTOR_GRAPHRAG

    assert "NHIEM" in _BRIDGE_REL_TYPES
    assert "source_quarantined" in QUERY_HYBRID_VECTOR_GRAPHRAG
    explorer_src = Path("src/wikicrop_kg/web/neo4j_explorer.py").read_text(encoding="utf-8")
    assert "coalesce(u.heading_path, u.section_path, '') AS section_path" in explorer_src
    assert "u.section_path" not in explorer_src.replace("coalesce(u.heading_path, u.section_path, '')", "")


def test_suggestions_omit_trap_and_homonym_mask_prevents_crop_leak() -> None:
    from wikicrop_kg.core.json_utils import norm_vi_key
    from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.app import _SUGGESTED_QUERIES

    assert all("bẫy" not in s["label"].lower() for s in _SUGGESTED_QUERIES)
    masked = mask_vi_compound_homonyms(norm_vi_key("điều kiện đất đào hố trổ bông tiến hành tiêu diệt trà lúa"))
    for bad_tok in ("điều", "đào", "bông", "hành", "tiêu", "trà"):
        assert bad_tok not in masked.split()

    fmt = format_web_answer(
        "Bưởi da xanh thuộc họ thực vật nào và cần điều kiện đất, kỹ thuật trồng ra sao?",
        "Bưởi Mực nước trong mương cần khống chế.",
        entities=[
            {"entity_key": "variety:buoi:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []},
            {"entity_key": "crop:buoi:citrus_maxima", "label": "CayTrong", "ten": "Bưởi", "cach_goi": []},
            {"entity_key": "crop:dieu:anacardium_occidentale", "label": "CayTrong", "ten": "Điều", "cach_goi": []},
        ],
        facts=[
            {"fact_id": "f_morph", "fact_type": "QuanSatTinhTrang", "subject_name": "Bưởi da xanh", "trait_name": "Đường kính quả", "raw_value": "18-20", "unit_raw": "cm"},
            {"fact_id": "f_step", "fact_type": "BuocCanhTac", "subject_name": "Bưởi da xanh", "phase": "cham_soc", "summary": "Cắt tỉa tạo tán 50cm cành cấp I."},
            {"fact_id": "f_pest", "fact_type": "HuongDanDacTri", "subject_name": "Bưởi da xanh", "target_pests": ["Sâu vẽ bùa"], "materials": ["Polytin"]},
        ],
        relationships=[
            {"src_key": "crop:buoi:citrus_maxima", "src_name": "Bưởi", "rel_type": "BAO_GOM", "dst_key": "variety:buoi:buoi_da_xanh", "dst_name": "Bưởi da xanh"},
            {"src_key": "variety:buoi:buoi_da_xanh", "src_name": "Bưởi da xanh", "rel_type": "THICH_HOP_VOI", "dst_key": "dieukien:1", "dst_name": "đất cơ giới nhẹ"},
        ],
        taxonomy=[
            {"entity_key": "variety:buoi:buoi_da_xanh", "subject_name": "Bưởi da xanh", "crop_name": "Bưởi", "taxa": [{"rank": "Ho", "ten": "Rutaceae"}, {"rank": "Chi", "ten": "Citrus"}], "crop_groups": ["Cây ăn quả", "Cây có múi"]},
            {"entity_key": "crop:dieu:anacardium_occidentale", "subject_name": "Điều", "crop_name": "Điều", "taxa": [{"rank": "Ho", "ten": "Anacardiaceae"}], "crop_groups": ["Cây công nghiệp dài ngày"]},
        ],
    )
    joined_summary = " ".join(fmt["summary_paragraphs"])
    assert "Cây công nghiệp dài ngày" not in joined_summary
    assert "Mực nước" not in joined_summary
    assert "đất cơ giới nhẹ" in joined_summary
    assert not any(sp["label"].startswith("Phòng trừ") for sp in fmt["key_specs"])
    assert any(sp["label"] == "Điều kiện đất & môi trường" for sp in fmt["key_specs"])
    assert fmt["key_specs"][0]["subject"] == "Bưởi da xanh"


def test_rice_quality_yield_recommendation_no_pesticide_or_foreign_crop_leak() -> None:
    from wikicrop_kg.graph.graphrag_index import score_and_filter_facts
    from wikicrop_kg.web.answer_formatter import (
        _sentence_has_foreign_plant,
        detect_variety_recommendation_traits,
        format_web_answer,
    )
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    query = "lúa nào ra chất lượng ngon và nhiều"
    assert detect_variety_recommendation_traits(query) == ["pham_chat_cam_quan", "nang_suat"]

    # 1) "chất lượng" không được kích hoạt pest_intent
    scored = score_and_filter_facts(
        query,
        [
            {
                "fact_id": "f_pest",
                "fact_type": "HuongDanDacTri",
                "subject_key": "crop:lua:oryza_sativa",
                "subject_name": "Lúa",
                "target_pests": ["Sâu năn hại lúa"],
                "materials": ["Furadan 3G"],
                "evidence": [],
            },
            {
                "fact_id": "f_qual",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "variety:lua:lua_st25",
                "subject_name": "Lúa ST25",
                "trait_name": "Chất lượng cơm",
                "trait_family": "pham_chat_cam_quan",
                "raw_value": "cơm dẻo, mềm, thơm lá dứa",
                "evidence": [],
            },
            {
                "fact_id": "f_yield",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "variety:lua:lua_st25",
                "subject_name": "Lúa ST25",
                "trait_name": "Năng suất",
                "trait_family": "nang_suat",
                "raw_value": "6,5-7,0",
                "unit_raw": "tấn/ha",
                "evidence": [],
            },
        ],
        [{"entity_key": "crop:lua:oryza_sativa", "ten": "Lúa", "label": "CayTrong", "exact_match": True, "match_score": 5.0}],
        [],
        top_k_facts=10,
    )
    assert [f["fact_id"] for f in scored[:2]] == ["f_qual", "f_yield"] or [f["fact_id"] for f in scored[:2]] == ["f_yield", "f_qual"]

    # 2) Câu mở đầu bằng cây ngoại lai ("Đậu xanh HL89-E3 ... sau 2 vụ lúa") phải bị loại
    scope = {
        "variety_surfaces": set(),
        "crop_surfaces": {"lúa"},
        "is_cross_crop": False,
        "variety_codes": set(),
    }
    assert _sentence_has_foreign_plant(
        "Đậu xanh HL89-E3 Giống trồng thích hợp trên đất đỏ bazan luân canh sau 2 vụ lúa (có tưới).",
        scope,
        {"đậu xanh", "đậu xanh hl89-e3"},
    ) is True
    assert _sentence_has_foreign_plant(
        "Lúa ST25 cho cơm dẻo thơm và có thể luân canh với đậu xanh.",
        scope,
        {"đậu xanh", "đậu xanh hl89-e3"},
    ) is False

    # 3) Format câu trả lời gợi ý giống + chặn sạch HuongDanDacTri khi không hỏi sâu bệnh
    fmt = format_web_answer(
        query,
        "Lúa VNR-20 Gặt lúa khi vừa độ chín. | Đậu xanh HL89-E3 Giống trồng luân canh sau 2 vụ lúa.",
        entities=[
            {"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
            {"entity_key": "crop:dau_xanh:vigna", "label": "CayTrong", "ten": "Đậu xanh", "cach_goi": []},
        ],
        facts=[
            {
                "fact_id": "f_pest",
                "fact_type": "HuongDanDacTri",
                "subject_name": "Lúa",
                "subject_key": "crop:lua:oryza_sativa",
                "target_pests": ["Sâu năn hại lúa"],
                "materials": ["Furadan 3G"],
            }
        ],
        variety_trait_facts=[
            {
                "fact_id": "v1_y",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "variety:lua:dai_thom_8",
                "subject_name": "Lúa Đài Thơm 8",
                "crop_name": "Lúa",
                "trait_name": "Năng suất",
                "trait_family": "nang_suat",
                "raw_value": "7-9",
                "unit_raw": "tấn/ha",
                "gia_tri_max": 9.0,
            },
            {
                "fact_id": "v1_q",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "variety:lua:dai_thom_8",
                "subject_name": "Lúa Đài Thơm 8",
                "crop_name": "Lúa",
                "trait_name": "Chất lượng cơm",
                "trait_family": "pham_chat_cam_quan",
                "raw_value": "cơm mềm, dẻo, thơm nhẹ, vị đậm",
                "unit_raw": "",
            },
            {
                "fact_id": "v2_q",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "variety:lua:st25",
                "subject_name": "Lúa ST25",
                "crop_name": "Lúa",
                "trait_name": "Chất lượng cơm",
                "trait_family": "pham_chat_cam_quan",
                "raw_value": "cơm dẻo, thơm lá dứa, ngọt đậm",
                "unit_raw": "",
            },
        ],
        wanted_rec_traits=["pham_chat_cam_quan", "nang_suat"],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    assert "Lúa Đài Thơm 8" in joined
    assert "Đậu xanh" not in joined
    assert not any(sp["label"].startswith("Phòng trừ") for sp in fmt["key_specs"])
    assert fmt["key_specs"][0]["subject"] == "Lúa Đài Thơm 8"

    # 4) find_query_entities khớp Lúa mà vẫn không khớp Điều trong "điều kiện đất"
    def _entity_runner(q_cypher: str, _params: dict[str, Any]) -> list[dict[str, Any]]:
        if "CayTrong OR n:GiongCay" in q_cypher:
            return [
                {"nhan": ["CayTrong"], "entity_key": "crop:lua:oryza_sativa", "ten_chinh": "Lúa", "cach_goi": [], "mo_ta": "", "match_score": 10.0},
                {"nhan": ["CayTrong"], "entity_key": "crop:dieu:anacardium", "ten_chinh": "Điều", "cach_goi": [], "mo_ta": "", "match_score": 5.0},
            ]
        return []

    explorer = Neo4jExplorer(_FakeDriver(_entity_runner), "99ccf254")
    ents_rice = explorer.find_query_entities("lúa nào ra chất lượng ngon và nhiều")
    assert [e["entity_key"] for e in ents_rice] == ["crop:lua:oryza_sativa"]
    assert explorer.find_query_entities("cây cần điều kiện đất gì") == []


def test_dual_superlative_rice_ai_normalization_yield_units_and_chip_filtering() -> None:
    import json as _json

    from wikicrop_kg.web.answer_formatter import (
        _numeric_yield_score,
        detect_variety_recommendation_traits,
        format_web_answer,
    )
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    raw_q = "lúa nào được đánh giá là ngon nhất và đau là lúa có năng xuất nhiều nhất"
    ai_norm_q = "Lúa nào được đánh giá là ngon nhất và đâu là lúa có năng suất nhiều nhất?"

    traits = detect_variety_recommendation_traits(ai_norm_q)
    assert "pham_chat_cam_quan" in traits and "nang_suat" in traits

    assert _numeric_yield_score({"gia_tri_max": 11.0, "canonical_unit": "tấn/ha", "unit_raw": "tấn/ha/vụ", "raw_value": "8.5-11 tấn/ha/vụ"}) > _numeric_yield_score({"gia_tri_max": 1500.0, "canonical_unit": "", "unit_raw": "kg/rai", "raw_value": "1.200-1.500 kg/rai"})
    assert _numeric_yield_score({"gia_tri_max": 11.0, "canonical_unit": "tấn/ha", "unit_raw": "tấn/ha", "raw_value": "8.5-11"}) > _numeric_yield_score({"gia_tri_max": 71.02, "canonical_unit": "", "unit_raw": "tạ/ha", "raw_value": "54,20-71,02 tạ/ha"})

    vtf = [
        {"fact_id": "q_st25", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:st25", "subject_name": "Lúa ST25", "crop_name": "Lúa", "trait_name": "Chất lượng cơm", "trait_family": "pham_chat_cam_quan", "raw_value": "Hương thơm lá dứa tự nhiên; cơm dẻo, mềm, vị ngọt đậm, giữ dẻo và thơm khi nguội", "unit_raw": "", "evidence": [{"unit_id": "u:st25", "page_title": "Lúa ST25", "quote": "Hương thơm lá dứa"}]},
        {"fact_id": "y_st25", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:st25", "subject_name": "Lúa ST25", "crop_name": "Lúa", "trait_name": "Năng suất", "trait_family": "nang_suat", "raw_value": "6,5-7,0", "unit_raw": "tấn/ha", "gia_tri_max": 7.0, "canonical_unit": "tấn/ha", "evidence": [{"unit_id": "u:st25", "page_title": "Lúa ST25", "quote": "6,5-7,0 tấn/ha"}]},
        {"fact_id": "y_vt404", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:vt404", "subject_name": "Lúa VT404", "crop_name": "Lúa", "trait_name": "Năng suất", "trait_family": "nang_suat", "raw_value": "8.5-11 tấn/ha/vụ", "unit_raw": "tấn/ha/vụ", "gia_tri_max": 11.0, "canonical_unit": "tấn/ha", "evidence": [{"unit_id": "u:vt404", "page_title": "Lúa VT404", "quote": "8.5-11 tấn/ha/vụ"}]},
        {"fact_id": "y_jas", "fact_type": "QuanSatTinhTrang", "subject_key": "variety:lua:jasmine_85", "subject_name": "Lúa Jasmine 85", "crop_name": "Lúa", "trait_name": "Năng suất", "trait_family": "nang_suat", "raw_value": "1.200-1.500 kg/rai", "unit_raw": "kg/rai", "gia_tri_max": 1500.0, "canonical_unit": "", "evidence": []},
    ]
    fmt = format_web_answer(
        ai_norm_q,
        "Lúa có 4 vụ/năm.",
        entities=[{"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}],
        facts=[
            {"fact_id": "f_irr", "fact_type": "BuocCanhTac", "subject_name": "Lúa", "phase": "tuoi_tieu", "summary": "Tưới ngập nông"},
            {"fact_id": "f_h", "fact_type": "QuanSatTinhTrang", "subject_name": "OM8928", "trait_name": "Chiều cao cây", "raw_value": "95-100 cm"},
        ],
        variety_trait_facts=vtf,
        wanted_rec_traits=traits,
    )
    prose = " ".join(fmt["summary_paragraphs"])
    assert "Lúa ST25" in prose and "Lúa VT404" in prose
    assert all(sp["label"] not in {"Tưới tiêu", "Chiều cao cây"} for sp in fmt["key_specs"])
    assert fmt["key_specs"][0]["subject"] == "Lúa ST25"

    # Kiểm tra /api/ask luôn đưa câu có dấu qua AI Local (slm_used=True), lọc sạch chip nhiễu và sinh cạnh đồ thị đề xuất
    class _RecExplorer(Neo4jExplorer):
        def find_query_entities(self, query: str, *, limit: int = 8) -> list[dict[str, Any]]:
            return [{"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}]

        def get_crop_varieties_by_traits(self, crop_keys: list[str], trait_families: list[str], *, limit: int = 200) -> list[dict[str, Any]]:
            return vtf

    class _MockPlannerSLM:
        def __init__(self) -> None:
            self.calls = 0

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"available": True, "model_name": "mock-qwen3"}

        def generate(self, system_prompt: str, user_prompt: str, **_kw: Any) -> tuple[str | None, str, float]:
            self.calls += 1
            if "NORMALIZE_AND_ROUTE" in system_prompt:
                return (
                    _json.dumps(
                        {"normalized_query": ai_norm_q, "mode": "hybrid", "scope_tier": "broad"},
                        ensure_ascii=False,
                    ),
                    "ok",
                    40.0,
                )
            return None, "skip", 0.0

    mock_slm = _MockPlannerSLM()
    eng = _FakeEngine(
        {
            "mode_used": "hybrid",
            "answer": "Lúa có 4 vụ/năm.",
            "citations": [],
            "entities_used": ["Lúa"],
            "communities_used": [],
            "refused": False,
            "context": {
                "entities": [
                    {"entity_key": "crop:lua:oryza_sativa", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
                    {"entity_key": "congdungsanpham:san_xuat_kem_danh_rang", "label": "CongDungSanPham", "ten": "sản xuất kem đánh răng", "cach_goi": []},
                    {"entity_key": "tinhtrang:gia_xuat_khau", "label": "TinhTrang", "ten": "Giá xuất khẩu", "cach_goi": []},
                ],
                "facts": [{"fact_id": "f_irr", "fact_type": "BuocCanhTac", "subject_name": "Lúa", "phase": "tuoi_tieu", "summary": "Tưới ngập nông"}],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app = create_app(
        engine=eng,
        explorer=_RecExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"),
        local_ai_backend=mock_slm,
    )
    resp = TestClient(app).post("/api/ask", json={"query": raw_q})
    assert resp.status_code == 200
    body = resp.json()
    assert mock_slm.calls >= 1
    assert body["slm_used"] is True
    assert body["normalized_query"] == ai_norm_q
    chip_names = {e["ten"] for e in body["entities"]}
    assert "sản xuất kem đánh răng" not in chip_names
    assert "Giá xuất khẩu" not in chip_names
    assert "Lúa ST25" in chip_names and "Lúa VT404" in chip_names
    assert any(r["rel_type"] == "BAO_GOM" and r["dst_name"] == "Lúa ST25" for r in body["relationships"])
    assert all("Tưới ngập nông" not in f["formatted"] for f in body["facts"])


def test_web_v62_paraquat_banned_lookup_and_st25_short_summary_polisher() -> None:
    import json as _json

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _pq_runner(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        if "regulatory_status = 'banned_or_withdrawn_vn'" in q:
            return [
                {
                    "fact_id": "pg:blk:80:004:2",
                    "fact_type": "HuongDanDacTri",
                    "subject_name": "Cỏ dại",
                    "subject_key": "saubenh:co_dai",
                    "summary": "Gramoxone 20 SL 2-2,5 lít/ha",
                    "dosage_text": "2-2,5 lít/ha",
                    "timing_text": "",
                    "materials": ["Gramoxone 20 SL"],
                    "target_pests": ["Cỏ dại"],
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": ["Paraquat (Gramoxone)"],
                    "evidence": [{"unit_id": "u:80:0004", "page_title": "Thuốc cỏ", "quote": "Gramoxone 20 SL 2-2,5 lít/ha"}],
                }
            ]
        if "u.unit_id IN $unit_ids" in q:
            return [
                {
                    "unit_id": "u:80:0004",
                    "page_id": 80,
                    "page_title": "Thuốc cỏ",
                    "section_path": "Phòng trừ cỏ",
                    "unit_index": 4,
                    "clean_text": "Gramoxone 20 SL (Paraquat) 2-2,5 lít/ha.",
                }
            ]
        return []

    class _PolisherSLM:
        def __init__(self) -> None:
            self.saw_polish_prompt = False

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"available": True, "model_name": "mock-qwen3-v60"}

        def generate(self, system_prompt: str, user_prompt: str, **_kw: Any) -> tuple[str | None, str, float]:
            if "NORMALIZE_AND_ROUTE" in system_prompt:
                return (
                    _json.dumps({"normalized_query": "Hoạt chất Paraquat có bị cấm ở Việt Nam không?", "mode": "hybrid", "scope_tier": "balanced"}, ensure_ascii=False),
                    "ok",
                    10.0,
                )
            if "POLISH_SHORT_SUMMARY" in system_prompt:
                self.saw_polish_prompt = True
                if "Paraquat" in user_prompt:
                    return (
                        "Có — Paraquat nằm trong danh mục thuốc BVTV đã bị cấm hoặc rút khỏi lưu hành tại Việt Nam, trong đó Cỏ dại từng dùng Gramoxone 20 SL liều 2-2,5 lít/ha.",
                        "ok",
                        15.0,
                    )
                return (
                    "Lúa ST25 kháng bệnh bạc lá và cần chú ý sâu bệnh hại lá.",
                    "ok",
                    15.0,
                )
            return None, "skip", 0.0

    # 1. Paraquat direct banned lookup replaces unrelated fungicide fact
    mock_slm = _PolisherSLM()
    eng_pq = _FakeEngine(
        {
            "mode_used": "hybrid",
            "answer": "Thuốc trừ nấm dùng cho cây điều.",
            "citations": [],
            "entities_used": ["Việt Nam"],
            "communities_used": [],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "diadanh:viet_nam", "label": "DiaDanh", "ten": "Việt Nam", "cach_goi": []}],
                "facts": [{"fact_id": "f_noise", "fact_type": "HuongDanDacTri", "subject_name": "Điều", "materials": ["Azoxystrobin"], "target_pests": ["Thán thư"]}],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app_pq = create_app(engine=eng_pq, explorer=Neo4jExplorer(_FakeDriver(_pq_runner), "99ccf254"), local_ai_backend=mock_slm)
    resp_pq = TestClient(app_pq).post("/api/ask", json={"query": "hoat chat paraquat co bi cam o viet nam khong"})
    assert resp_pq.status_code == 200
    body_pq = resp_pq.json()
    # v7.11 legal safety lock: banned BVTV legality queries bypass the LLM polisher
    assert mock_slm.saw_polish_prompt is False
    assert body_pq["slm_accepted"] is False
    assert "Paraquat" in body_pq["answer"]
    assert "cấm" in body_pq["answer"].lower()
    assert "Điều" not in " ".join(body_pq["summary_paragraphs"])
    assert " ".join(body_pq["summary_paragraphs"]).count("[Cảnh báo pháp lý:") == 1

    # 2. Single-variety ST25 uses ShortSummaryPolisher, strips raw '|', and drops stray ST24 sentence
    class _St25SLM(_PolisherSLM):
        def generate(self, system_prompt: str, user_prompt: str, **_kw: Any) -> tuple[str | None, str, float]:
            if "NORMALIZE_AND_ROUTE" in system_prompt:
                return (
                    _json.dumps({"normalized_query": "Các loại bệnh của ST25 cần lưu ý?", "mode": "hybrid", "scope_tier": "balanced"}, ensure_ascii=False),
                    "ok",
                    10.0,
                )
            return super().generate(system_prompt, user_prompt, **_kw)

    st25_slm = _St25SLM()
    eng_st25 = _FakeEngine(
        {
            "mode_used": "hybrid",
            "answer": "Lúa ST25 kháng bệnh bạc lá | Lúa ST24 nhiễm bệnh đạo ôn | Lúa ST25 cần chú ý sâu bệnh hại lá",
            "citations": [],
            "entities_used": ["Lúa ST25"],
            "communities_used": [],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]}],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app_st25 = create_app(engine=eng_st25, explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"), local_ai_backend=st25_slm)
    resp_st25 = TestClient(app_st25).post("/api/ask", json={"query": "các loại bệnh của st25 cần lưu ý"})
    assert resp_st25.status_code == 200
    body_st25 = resp_st25.json()
    joined_st25 = " ".join(body_st25["summary_paragraphs"])
    assert st25_slm.saw_polish_prompt is True
    assert "|" not in joined_st25
    assert "ST24" not in joined_st25
    assert "ST25" in joined_st25


def test_web_v64_full_endpoint_contract() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    app = create_app(
        engine=_FakeEngine({"mode_used": "local", "answer": "Lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha.", "citations": [], "entities_used": ["Lúa ST25"], "communities_used": [], "refused": False, "context": {"entities": [], "facts": [], "relationships": [], "text_units": [], "communities": []}}),
        explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"),
    )
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/explore/search?q=ST25").json()["items"][0]["entity_key"] == "variety:lua:st25"
    assert client.get("/api/explore/entity/variety:lua:st25").status_code == 200
    assert client.get("/api/document/passage/page:10:0001").status_code == 200


def test_web_global_common_diseases_routing_and_single_inline_warning() -> None:
    import json as _json

    from fastapi.testclient import TestClient

    from wikicrop_kg.graph.graphrag_query import classify_query_mode
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    # 1. classify_query_mode routes whole-corpus common diseases directly to global
    assert classify_query_mode("các bệnh cây trồng thường gặp") == "global"

    # 2. /api/ask promotes global even when SLM planner picks hybrid (when no specific crop entity is mentioned)
    class _HybridPlannerSLM:
        model_name = "mock"
        def is_available(self) -> bool:
            return True
        def status(self) -> dict[str, Any]:
            return {"available": True}
        def generate(self, system_prompt: str, user_prompt: str, **_kw: Any) -> tuple[str | None, str, float]:
            if "NORMALIZE_AND_ROUTE" in system_prompt:
                return _json.dumps({"normalized_query": "Các bệnh cây trồng thường gặp?", "mode": "hybrid", "scope_tier": "balanced", "top_k": 12}, ensure_ascii=False), "ok", 5.0
            return "Bệnh phấn trắng thường gặp trên nhiều cây trồng.", "ok", 5.0

    def _empty_ent_runner(q: str, p: dict[str, Any]) -> list[dict[str, Any]]:
        if "wikicrop_vietnamese_ft" in q or "toLower(coalesce(n.ten, '')) IN $terms" in q:
            return []
        return _sample_driver_runner(q, p)

    eng_gl = _FakeEngine(
        {
            "mode_used": "global",
            "answer": "Các bệnh hại phổ biến gồm Bệnh phấn trắng, Bệnh thán thư và Bệnh đạo ôn.",
            "citations": [],
            "entities_used": ["Bệnh phấn trắng"],
            "communities_used": [],
            "refused": False,
            "context": {
                "global_analytics": {"kind": "pest_disease_ranking"},
                "entities": [{"entity_key": "saubenh:phan_trang", "label": "SauBenh", "ten": "Bệnh phấn trắng", "cach_goi": []}],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app_gl = create_app(
        engine=eng_gl,
        explorer=Neo4jExplorer(_FakeDriver(_empty_ent_runner), "99ccf254"),
        local_ai_backend=_HybridPlannerSLM(),
    )
    resp_gl = TestClient(app_gl).post("/api/ask", json={"query": "các bệnh cây trồng thường gặp"})
    assert resp_gl.status_code == 200
    assert resp_gl.json()["mode_used"] == "global"
    assert resp_gl.json()["planned_mode"] == "global"

    # 3. General query with inline [Cảnh báo pháp lý: ...] never duplicates the warning badge
    eng_warn = _FakeEngine(
        {
            "mode_used": "hybrid",
            "answer": (
                "Đậu tương ĐT12 dùng Trichlorfon (Ofatox) 0,1-0,2% — "
                "[Cảnh báo pháp lý: Trichlorfon (Ofatox) là thuốc BVTV đã bị cấm hoặc rút khỏi danh mục được phép sử dụng tại Việt Nam — chỉ mang tính tham khảo tư liệu]"
            ),
            "citations": [],
            "entities_used": [],
            "communities_used": [],
            "refused": False,
            "context": {
                "entities": [],
                "facts": [
                    {
                        "fact_id": "f_ofatox",
                        "fact_type": "HuongDanDacTri",
                        "subject_name": "Đậu tương ĐT12",
                        "materials": ["Trichlorfon (Ofatox)"],
                        "target_pests": ["Sâu đục quả"],
                        "regulatory_status": "banned_or_withdrawn_vn",
                        "banned_materials": ["Trichlorfon (Ofatox)"],
                    }
                ],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app_warn = create_app(
        engine=eng_warn,
        explorer=Neo4jExplorer(_FakeDriver(_empty_ent_runner), "99ccf254"),
        local_ai_backend=None,
    )
    resp_warn = TestClient(app_warn).post("/api/ask", json={"query": "Đậu tương ĐT12 phòng trừ sâu đục quả thế nào", "use_local_ai": False})
    assert resp_warn.status_code == 200
    joined_warn = " ".join(resp_warn.json()["summary_paragraphs"])
    assert joined_warn.count("[Cảnh báo pháp lý:") == 1

    # 4. Non-regex LocalPremiseVerifier catches false premises on live Web and blocks cleanly with reason
    import wikicrop_kg.retrieval.engine as eng_mod

    assert not hasattr(eng_mod, "has_morphological_false_premise")
    assert not hasattr(eng_mod, "_MORPH_FALSE_PREMISE_RULES")

    class _MockPremiseBackend:
        model_name = "mock-v65"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock-v65"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            if "cạo mủ" in user_prompt.lower() and "đậu hà lan" in user_prompt.lower():
                return '{"verdict":"FALSE_PREMISE","reason":"Đậu Hà Lan là cây thân thảo họ đậu, không lấy mủ."}', "ok", 10.0
            if "cạo mủ" in user_prompt.lower() and "bưởi da xanh" in user_prompt.lower():
                return '{"verdict":"FALSE_PREMISE","reason":"Bưởi da xanh là cây ăn quả có múi, không cạo mủ."}', "ok", 10.0
            return '{"verdict":"VALID"}', "ok", 8.0

    app_pv = create_app(
        engine=eng_gl,
        explorer=Neo4jExplorer(_FakeDriver(_empty_ent_runner), "99ccf254"),
        local_ai_backend=_MockPremiseBackend(),
    )
    for fp_q in (
        "Kỹ thuật rạch vỏ cạo mủ trên cây Đậu Hà Lan thực hiện vào tháng mấy?",
        "Kỹ thuật cạo mủ trên cây bưởi da xanh",
    ):
        r_fp = TestClient(app_pv).post("/api/ask", json={"query": fp_q, "use_local_ai": True})
        assert r_fp.status_code == 200
        assert r_fp.json()["refused"] is True
        assert r_fp.json()["entities"] == []
        assert r_fp.json()["facts"] == []
        assert "không" in r_fp.json()["answer"].lower()
    r_ok = TestClient(app_pv).post("/api/ask", json={"query": "Kỹ thuật rạch hàng gieo hạt đậu Hà Lan", "use_local_ai": True})
    assert r_ok.status_code == 200
    assert r_ok.json()["refused"] is False

    # 5. Weather forecast out-of-scope check catches tomorrow/week variants too
    for wx_q in (
        "Dự báo thời tiết ngày mai tại Đồng bằng sông Cửu Long có mưa lớn không?",
        "Dự báo thời tiết hôm nay ở Sóc Trăng?",
    ):
        r_wx = TestClient(app_pv).post("/api/ask", json={"query": wx_q, "use_local_ai": True})
        assert r_wx.status_code == 200
        assert r_wx.json()["refused"] is True


def test_buoi_da_xanh_generic_dat_does_not_wipe_relationships() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    q = "Bưởi da xanh thuộc họ thực vật nào và cần điều kiện đất, kỹ thuật trồng ra sao?"
    eng = _FakeEngine(
        response={
            "mode_used": "hybrid",
            "answer": "Bưởi da xanh thuộc họ Rutaceae, thích hợp đất phù sa ngọt.",
            "citations": [{"source_id": "u:5:0001", "page_title": "Bưởi da xanh", "quote": "đất phù sa ngọt"}],
            "refused": False,
            "context": {
                "source": "neo4j",
                "entities": [
                    {"entity_key": "giongcay:buoi_da_xanh", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten": "Bưởi da xanh", "cach_goi": []},
                    {"entity_key": "sanphamvattu:dat", "nhan": ["SanPhamVatTu", "KhaiNiemMien"], "ten": "đất", "cach_goi": []},
                    {"entity_key": "caytrong:buoi", "nhan": ["CayTrong", "ThucTheCayTrong"], "ten": "Bưởi", "cach_goi": []},
                ],
                "facts": [],
                "relationships": [
                    {
                        "src_key": "giongcay:buoi_da_xanh",
                        "src_name": "Bưởi da xanh",
                        "src_labels": ["GiongCay"],
                        "rel_type": "THUOC_PHAN_LOAI",
                        "dst_key": "phanloaisinhhoc:citrus_maxima",
                        "dst_name": "Citrus maxima",
                        "dst_labels": ["PhanLoaiSinhHoc"],
                    },
                    {
                        "src_key": "giongcay:buoi_da_xanh",
                        "src_name": "Bưởi da xanh",
                        "src_labels": ["GiongCay"],
                        "rel_type": "CO_XUAT_XU_TU",
                        "dst_key": "diadanh:ben_tre",
                        "dst_name": "Bến Tre",
                        "dst_labels": ["DiaDanh"],
                    },
                ],
                "text_units": [{"unit_id": "u:5:0001", "page_title": "Bưởi da xanh", "clean_text": "Bưởi da xanh thích hợp đất phù sa ngọt."}],
                "communities": [],
            },
        }
    )

    def _buoi_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "FULLTEXT" in cypher or "SEARCH n IN" in cypher or "CONTAINS" in cypher:
            return [
                {"entity_key": "giongcay:buoi_da_xanh", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten_chinh": "Bưởi da xanh", "cach_goi": [], "mo_ta": "", "match_score": 10.0},
                {"entity_key": "sanphamvattu:dat", "nhan": ["SanPhamVatTu", "KhaiNiemMien"], "ten_chinh": "đất", "cach_goi": [], "mo_ta": "", "match_score": 5.0},
            ]
        return []

    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_FakeDriver(_buoi_runner), "99ccf254"),
        local_ai_backend=_OfflineSLMBackend(),
    )
    resp = TestClient(app).post("/api/ask", json={"query": q, "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["primary_entity_key"] == "giongcay:buoi_da_xanh"
    # v7 intent-scoped edge pruning keeps taxonomy edge (THUOC_PHAN_LOAI) and drops unrelated origin (CO_XUAT_XU_TU)
    assert len(data["relationships"]) >= 1
    assert any(r["rel_type"] == "THUOC_PHAN_LOAI" for r in data["relationships"])
    assert all(r["src_key"] == "giongcay:buoi_da_xanh" for r in data["relationships"])


def test_multi_entity_query_without_comparison_word_interleaves_graph() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    q = "Lúa ST25 và lúa OM5451 có năng suất và khả năng kháng bệnh như thế nào?"
    eng = _FakeEngine(
        response={
            "mode_used": "hybrid",
            "answer": "Lúa ST25 và lúa OM5451 đều kháng đạo ôn tốt.",
            "citations": [],
            "refused": False,
            "context": {
                "source": "neo4j",
                "entities": [
                    {"entity_key": "giongcay:lua_st25", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten": "Lúa ST25", "cach_goi": ["ST25"]},
                    {"entity_key": "giongcay:lua_om5451", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
                ],
                "facts": [],
                "relationships": [
                    {"src_key": "giongcay:lua_st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:dao_on", "dst_name": "Bệnh đạo ôn", "dst_labels": ["SauBenh"]},
                    {"src_key": "giongcay:lua_st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "CO_XUAT_XU_TU", "dst_key": "diadanh:soc_trang", "dst_name": "Sóc Trăng", "dst_labels": ["DiaDanh"]},
                    {"src_key": "giongcay:lua_om5451", "src_name": "Lúa OM5451", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:bac_la", "dst_name": "Bệnh bạc lá", "dst_labels": ["SauBenh"]},
                    {"src_key": "giongcay:lua_om5451", "src_name": "Lúa OM5451", "src_labels": ["GiongCay"], "rel_type": "CO_XUAT_XU_TU", "dst_key": "diadanh:dbscl", "dst_name": "ĐBSCL", "dst_labels": ["DiaDanh"]},
                ],
                "text_units": [],
                "communities": [],
            },
        }
    )

    def _multi_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "FULLTEXT" in cypher or "SEARCH n IN" in cypher or "CONTAINS" in cypher:
            return [
                {"entity_key": "giongcay:lua_st25", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten_chinh": "Lúa ST25", "cach_goi": ["ST25"], "mo_ta": "", "match_score": 10.0},
                {"entity_key": "giongcay:lua_om5451", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten_chinh": "Lúa OM5451", "cach_goi": ["OM5451"], "mo_ta": "", "match_score": 10.0},
            ]
        return []

    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_FakeDriver(_multi_runner), "99ccf254"),
        local_ai_backend=_OfflineSLMBackend(),
    )
    resp = TestClient(app).post("/api/ask", json={"query": q, "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["graph_mode"] == "comparison"
    rels = data["relationships"]
    assert len(rels) == 4
    assert rels[0]["src_key"] != rels[1]["src_key"]
    assert {rels[0]["src_key"], rels[1]["src_key"]} == {"giongcay:lua_st25", "giongcay:lua_om5451"}
    assert rels[2]["src_key"] != rels[3]["src_key"]
    assert {rels[2]["src_key"], rels[3]["src_key"]} == {"giongcay:lua_st25", "giongcay:lua_om5451"}


def test_format_web_answer_multi_subject_2_and_3_varieties() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    # 1) 2 giống: raw_answer chỉ nhắc OM5451 + có biến thể "Lúa OM 5451"
    res2 = format_web_answer(
        "Lúa ST25 và lúa OM5451 có năng suất, thời gian sinh trưởng và khả năng kháng bệnh như thế nào?",
        "Lúa OM5451 có thời gian sinh trưởng 90-105 ngày, năng suất 6-8 tấn/ha.",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
            {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
        ],
        facts=[
            {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM 5451", "trait_name": "Thời gian sinh trưởng", "raw_value": "90-105", "unit_raw": "ngày"},
            {"fact_id": "f2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Năng suất", "raw_value": "6-8", "unit_raw": "tấn/ha"},
            {"fact_id": "f3", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Thời gian sinh trưởng", "raw_value": "95-115", "unit_raw": "ngày"},
            {"fact_id": "f4", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Kháng sâu bệnh", "raw_value": "Kháng bệnh đạo ôn", "unit_raw": ""},
        ],
        relationships=[
            {"src_key": "giongcay:lua_st25", "src_name": "Lúa ST25", "rel_type": "KHANG", "dst_key": "saubenh:dao_on", "dst_name": "Bệnh đạo ôn"},
            {"src_key": "giongcay:lua_om5451", "src_name": "Lúa OM5451", "rel_type": "KHANG", "dst_key": "saubenh:bac_la", "dst_name": "Bệnh bạc lá"},
        ],
    )
    paras2 = res2["summary_paragraphs"]
    assert len(paras2) == 2
    assert paras2[0].startswith("Lúa ST25:")
    assert paras2[1].startswith("Lúa OM5451:")
    assert "95-115 ngày" in paras2[0]
    assert "6-8 tấn/ha" in paras2[1]
    assert "Lúa OM 5451" not in {sp["subject"] for sp in res2["key_specs"]}
    assert {"Lúa ST25", "Lúa OM5451"} <= {sp["subject"] for sp in res2["key_specs"]}

    # 2) 3 giống: giống thứ 3 thiếu dữ kiện vẫn phải hiện trung thực, không bị nuốt mất
    res3 = format_web_answer(
        "Lúa ST25, lúa OM5451 và lúa Đài Thơm 8 có năng suất thế nào?",
        "Lúa OM5451 có năng suất 6-8 tấn/ha.",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
            {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
            {"entity_key": "giongcay:lua_dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8", "cach_goi": ["Đài Thơm 8"]},
        ],
        facts=[
            {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,5", "unit_raw": "tấn/ha"},
            {"fact_id": "f2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Năng suất", "raw_value": "6-8", "unit_raw": "tấn/ha"},
        ],
        relationships=[],
    )
    paras3 = res3["summary_paragraphs"]
    assert len(paras3) == 3
    assert paras3[0].startswith("Lúa ST25:")
    assert paras3[1].startswith("Lúa OM5451:")
    assert paras3[2].startswith("Lúa Đài Thơm 8:")
    assert "chưa ghi nhận" in paras3[2].lower()


def test_web_ask_multi_entity_preserves_paragraphs_with_local_ai() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    class _CollapsingPolisherSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock-v65"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            if "[VERIFY_PREMISE]" in user_prompt:
                return '{"verdict":"VALID"}', "ok", 5.0
            if "[POLISH_SHORT_SUMMARY]" in user_prompt:
                return "Chỉ còn một câu rút gọn làm mất giống thứ hai.", "ok", 5.0
            return '{"normalized_query":"Lúa ST25 và lúa OM5451 có năng suất thế nào?","mode":"hybrid"}', "ok", 5.0

    eng = _FakeEngine(
        response={
            "mode_used": "local",
            "answer": "Lúa OM5451 có năng suất 6-8 tấn/ha.",
            "citations": [],
            "refused": False,
            "context": {
                "source": "neo4j",
                "entities": [
                    {"entity_key": "giongcay:lua_st25", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten": "Lúa ST25", "cach_goi": ["ST25"]},
                    {"entity_key": "giongcay:lua_om5451", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
                ],
                "facts": [
                    {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,5", "unit_raw": "tấn/ha"},
                    {"fact_id": "f2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Năng suất", "raw_value": "6-8", "unit_raw": "tấn/ha"},
                ],
                "relationships": [
                    {"src_key": "giongcay:lua_st25", "src_name": "Lúa ST25", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:dao_on", "dst_name": "Bệnh đạo ôn", "dst_labels": ["SauBenh"]},
                    {"src_key": "giongcay:lua_om5451", "src_name": "Lúa OM5451", "src_labels": ["GiongCay"], "rel_type": "KHANG", "dst_key": "saubenh:bac_la", "dst_name": "Bệnh bạc lá", "dst_labels": ["SauBenh"]},
                ],
                "text_units": [],
                "communities": [],
            },
        }
    )

    def _runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "FULLTEXT" in cypher or "SEARCH n IN" in cypher or "CONTAINS" in cypher:
            return [
                {"entity_key": "giongcay:lua_st25", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten_chinh": "Lúa ST25", "cach_goi": ["ST25"], "mo_ta": "", "match_score": 10.0},
                {"entity_key": "giongcay:lua_om5451", "nhan": ["GiongCay", "ThucTheCayTrong"], "ten_chinh": "Lúa OM5451", "cach_goi": ["OM5451"], "mo_ta": "", "match_score": 10.0},
            ]
        return []

    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_FakeDriver(_runner), "99ccf254"),
        local_ai_backend=_CollapsingPolisherSLM(),
    )
    resp = TestClient(app).post(
        "/api/ask",
        json={"query": "Lúa ST25 và lúa OM5451 có năng suất thế nào?", "use_local_ai": True},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["summary_paragraphs"]) == 2
    assert data["summary_paragraphs"][0].startswith("Lúa ST25:")
    assert data["summary_paragraphs"][1].startswith("Lúa OM5451:")
    assert "mất giống thứ hai" not in data["answer"]


def test_format_web_answer_specs_uncapped_grouped_and_markdown_clean() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    facts = []
    for i in range(1, 10):
        facts.append({
            "fact_id": f"st_{i}",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_st25",
            "subject_name": "Lúa ST25",
            "trait_name": f"Chỉ tiêu ST {i}",
            "raw_value": f"giá trị {i}",
            "unit_raw": "",
        })
        facts.append({
            "fact_id": f"om_{i}",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_om5451",
            "subject_name": "Lúa OM 5451",
            "trait_name": f"Chỉ tiêu OM {i}",
            "raw_value": f"mức {i}",
            "unit_raw": "",
        })
    facts.append({
        "fact_id": "om_md",
        "fact_type": "BuocCanhTac",
        "subject_key": "giongcay:lua_om5451",
        "subject_name": "Lúa OM 5451",
        "phase": "bon_phan",
        "summary": "Biện pháp phòng trừ: * Biện pháp canh tác: ** Chọn giống kháng sâu bệnh.",
    })
    res = format_web_answer(
        "Lúa ST25 và lúa OM5451 có đặc điểm gì?",
        "Lúa ST25 và lúa OM5451.",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
            {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
        ],
        facts=facts,
        relationships=[],
    )
    specs = res["key_specs"]
    # Không bị cắt ở 16 dòng: đủ 9 + 9 + 1 = 19 dòng
    assert len(specs) == 19
    subjects = [sp["subject"] for sp in specs]
    assert "Lúa OM 5451" not in subjects
    # Gom liên tiếp thành 2 nhóm theo đúng thứ tự người dùng hỏi (ST25 rồi OM5451)
    assert subjects[:9] == ["Lúa ST25"] * 9
    assert subjects[9:] == ["Lúa OM5451"] * 10
    # Đã làm sạch dấu Markdown thô * / **
    md_rows = [sp for sp in specs if sp["label"] == "Bón phân"]
    assert md_rows and "*" not in md_rows[0]["value"]


def test_multi_subject_origin_and_taxonomy_no_cross_contamination() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    # 1) Bưởi da xanh & Bưởi Năm Roi: nguồn gốc/tác giả tách riêng, gom liên tiếp cho rowspan
    res_orig = format_web_answer(
        "Bưởi da xanh và Bưởi Năm Roi có xuất xứ, sâu bệnh và kỹ thuật trồng ra sao?",
        "",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []},
            {"entity_key": "giongcay:buoi_nam_roi", "label": "GiongCay", "ten": "Bưởi Năm Roi", "cach_goi": []},
        ],
        facts=[],
        relationships=[
            {"src_key": "giongcay:buoi_da_xanh", "src_name": "Bưởi da xanh", "rel_type": "CO_XUAT_XU_TU", "dst_key": "diadanh:ben_tre", "dst_name": "Bến Tre"},
            {"src_key": "giongcay:buoi_nam_roi", "src_name": "Bưởi Năm Roi", "rel_type": "DUOC_CHON_TAO_BOI", "dst_key": "tacgia:tran_van_buoi", "dst_name": "Trần Văn Bưởi"},
            {"src_key": "giongcay:buoi_nam_roi", "src_name": "Bưởi Năm Roi", "rel_type": "CO_XUAT_XU_TU", "dst_key": "diadanh:hau_giang", "dst_name": "Hậu Giang"},
        ],
    )
    dx_rows = [sp for sp in res_orig["key_specs"] if sp["subject"] == "Bưởi da xanh"]
    nr_rows = [sp for sp in res_orig["key_specs"] if sp["subject"] == "Bưởi Năm Roi"]
    assert dx_rows and nr_rows
    assert any(r["label"] == "Xuất xứ" and "Bến Tre" in r["value"] and "Hậu Giang" not in r["value"] for r in dx_rows)
    assert any(r["label"] == "Xuất xứ" and "Hậu Giang" in r["value"] for r in nr_rows)
    # Bưởi da xanh nằm gọn trước Bưởi Năm Roi
    subjs = [sp["subject"] for sp in res_orig["key_specs"]]
    assert subjs[: len(dx_rows)] == ["Bưởi da xanh"] * len(dx_rows)
    assert subjs[len(dx_rows) :] == ["Bưởi Năm Roi"] * len(nr_rows)

    # 2) Phân loại đa đối tượng: Lúa ST25 -> Poaceae, Bưởi da xanh -> Rutaceae
    res_tax = format_web_answer(
        "Lúa ST25 và Bưởi da xanh thuộc họ thực vật nào?",
        "",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
            {"entity_key": "giongcay:buoi_da_xanh", "label": "GiongCay", "ten": "Bưởi da xanh", "cach_goi": []},
        ],
        taxonomy=[
            {"entity_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "taxa": [{"rank": "ho", "ten": "Poaceae"}]},
            {"entity_key": "giongcay:buoi_da_xanh", "subject_name": "Bưởi da xanh", "taxa": [{"rank": "ho", "ten": "Rutaceae"}]},
        ],
        relationships=[],
    )
    assert any(sp["subject"] == "Lúa ST25" and sp["value"] == "Poaceae" for sp in res_tax["key_specs"])
    assert any(sp["subject"] == "Bưởi da xanh" and sp["value"] == "Rutaceae" for sp in res_tax["key_specs"])
    assert len(res_tax["summary_paragraphs"]) == 2
    assert "Poaceae" in res_tax["summary_paragraphs"][0]
    assert "Rutaceae" in res_tax["summary_paragraphs"][1]


def test_global_community_query_populates_real_graph_relationships() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    eng = _FakeEngine(
        response={
            "mode_used": "global",
            "answer": "Tổng hợp cộng đồng cây họ Đậu.",
            "citations": [],
            "refused": False,
            "context": {
                "mode_used": "global",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [{"community_key": "comm:dau:1", "tieu_de": "Cụm họ Đậu", "tom_tat": "Lạc, Đậu tương."}],
            },
        }
    )

    def _comm_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "MATCH (c:CongDong)-[:TOM_TAT]->(a:ThucTheCayTrong)-[r]->" in cypher:
            return [
                {"src_key": "caytrong:lac", "src_name": "Lạc", "src_labels": ["CayTrong"], "rel_type": "THUOC_PHAN_LOAI", "dst_key": "taxon:ho:fabaceae", "dst_name": "Fabaceae", "dst_labels": ["PhanLoaiSinhHoc"]},
                {"src_key": "caytrong:dau_tuong", "src_name": "Đậu tương", "src_labels": ["CayTrong"], "rel_type": "THUOC_PHAN_LOAI", "dst_key": "taxon:ho:fabaceae", "dst_name": "Fabaceae", "dst_labels": ["PhanLoaiSinhHoc"]},
            ]
        return []

    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_FakeDriver(_comm_runner), "99ccf254"),
        local_ai_backend=_OfflineSLMBackend(),
    )
    resp = TestClient(app).post(
        "/api/ask",
        json={"query": "Các cây họ Đậu có đặc điểm nổi bật nào trong WikiCrop?", "mode": "global", "use_local_ai": False},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["graph_mode"] == "analytical_ranking"
    assert len(data["relationships"]) == 2
    assert {r["src_name"] for r in data["relationships"]} == {"Lạc", "Đậu tương"}


def test_taxonomy_prefers_direct_variety_hop_over_parent_species() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _tax_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "THUOC_PHAN_LOAI" in cypher:
            # Simulate Neo4j returning 2 separate rows grouped by crop_name (hop=1 first, hop=0 second)
            return [
                {
                    "entity_key": "giongcay:lua_st25",
                    "subject_name": "Lúa ST25",
                    "crop_name": "Lúa",
                    "taxa": [
                        {"taxon_key": "phanloaisinhhoc:oryza_glaberrima", "ten": "Oryza glaberrima", "rank": "loai", "hop": 1},
                        {"taxon_key": "phanloaisinhhoc:ho_poaceae", "ten": "Họ Poaceae", "rank": "ho", "hop": 1},
                        {"taxon_key": "phanloaisinhhoc:bo_poaceae", "ten": "Bộ Poaceae", "rank": "bo", "hop": 1},
                        {"taxon_key": "phanloaisinhhoc:poaceae", "ten": "Poaceae", "rank": "ho", "hop": 1},
                        {"taxon_key": "phanloaisinhhoc:poales", "ten": "Poales", "rank": "bo", "hop": 1},
                    ],
                    "crop_groups": ["Cây lương thực"],
                },
                {
                    "entity_key": "giongcay:lua_st25",
                    "subject_name": "Lúa ST25",
                    "crop_name": "Lúa ST25",
                    "taxa": [
                        {"taxon_key": "phanloaisinhhoc:oryza_sativa", "ten": "Oryza sativa", "rank": "loai", "hop": 0},
                        {"taxon_key": "phanloaisinhhoc:poaceae", "ten": "Poaceae", "rank": "ho", "hop": 0},
                        {"taxon_key": "phanloaisinhhoc:poales", "ten": "Poales", "rank": "bo", "hop": 0},
                    ],
                    "crop_groups": [],
                },
            ]
        return []

    tax_rows = Neo4jExplorer(_FakeDriver(_tax_runner), "99ccf254").get_taxonomy_for_entities(["giongcay:lua_st25"])
    assert len(tax_rows) == 1
    assert tax_rows[0]["crop_name"] == "Lúa"
    assert tax_rows[0]["taxa"][0]["ten"] == "Oryza sativa"
    assert tax_rows[0]["taxa"][0]["hop"] == 0

    fmt = format_web_answer(
        "Lúa ST25 thuộc họ và loài nào?",
        "",
        mode_used="local",
        entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]}],
        taxonomy=tax_rows,
        relationships=[],
    )
    prose = " ".join(fmt["summary_paragraphs"])
    assert "Oryza sativa" in prose
    assert "Oryza glaberrima" not in prose
    assert "Họ Poaceae" not in prose
    assert "Bộ Poaceae" not in prose
    assert any(sp["label"] == "Họ thực vật" and sp["value"] == "Poaceae" for sp in fmt["key_specs"])
    assert any(sp["label"] == "Bộ" and sp["value"] == "Poales" for sp in fmt["key_specs"])
    assert any(sp["label"] == "Tên khoa học (Loài)" and sp["value"] == "Oryza sativa" for sp in fmt["key_specs"])


def test_taxon_family_overview_no_intercrop_leak() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    taxon_members = [
        {
            "taxon_key": "phanloaisinhhoc:fabaceae",
            "taxon_name": "Fabaceae",
            "taxon_rank": "ho",
            "taxon_aliases": ["họ Đậu"],
            "crop_key": "caytrong:dau_tuong",
            "crop_name": "Đậu tương",
            "variety_count": 12,
            "sample_varieties": ["ĐT12", "ĐT26"],
        },
        {
            "taxon_key": "phanloaisinhhoc:fabaceae",
            "taxon_name": "Fabaceae",
            "taxon_rank": "ho",
            "taxon_aliases": ["họ Đậu"],
            "crop_key": "caytrong:lac",
            "crop_name": "Lạc",
            "variety_count": 8,
            "sample_varieties": ["L14", "L23"],
        },
    ]
    fmt = format_web_answer(
        "Tổng hợp các cây họ Đậu nổi bật trong WikiCrop?",
        "Một số nguồn có nhắc xen canh Dưa hấu và Lúa VNR-20.",
        mode_used="hybrid",
        entities=[
            {"entity_key": "phanloaisinhhoc:fabaceae", "label": "PhanLoaiSinhHoc", "ten": "Fabaceae", "cach_goi": ["họ Đậu"]},
        ],
        facts=[{"subject_name": "Dưa hấu", "fact_type": "QuanSatTinhTrang", "trait_name": "Năng suất", "value_text": "30 tấn/ha"}],
        taxon_members=taxon_members,
    )
    prose = " ".join(fmt["summary_paragraphs"])
    assert "Fabaceae (họ Đậu)" in prose
    assert "Đậu tương" in prose and "Lạc" in prose
    assert "Dưa hấu" not in prose and "Lúa VNR-20" not in prose
    subjects = [sp["subject"] for sp in fmt["key_specs"]]
    assert subjects == ["Đậu tương", "Lạc"]


def test_global_mode_uncaps_excerpts_above_24_when_auto() -> None:
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    units_40 = [
        {
            "unit_id": f"page:{i}:0000",
            "page_id": i,
            "page_title": f"Cây trồng số {i}",
            "section_path": "Tổng quan",
            "unit_index": 0,
            "clean_text": f"Tài liệu nông học số {i} mô tả đầy đủ nhóm cây trồng và kỹ thuật canh tác.",
        }
        for i in range(1, 41)
    ]

    def _runner_40(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        q = " ".join(query.split())
        lim = int(params.get("limit") or 10)
        if "MATCH (g:NhomCay)" in q and "OPTIONAL MATCH" in q:
            return [{"key": "group:luong_thuc", "ten": "Cây lương thực", "crop_count": 5, "variety_count": 30, "sample_crops": ["Lúa"]}]
        if "MATCH (g:NhomCay)-[:BAO_GOM]->(c:CayTrong)-[:MO_TA_TRONG]->" in q:
            return units_40[:lim]
        return []

    global_eng = _FakeEngine(
        {
            "mode_used": "global",
            "answer": "Tổng quan toàn kho.",
            "citations": [],
            "communities_used": ["comm:1"],
            "entities_used": [],
            "refused": False,
            "context": {
                "mode_used": "global",
                "source": "neo4j",
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [{"community_key": "comm:1", "tieu_de": "Cụm tổng quan", "tom_tat": "Tóm tắt."}],
            },
        }
    )
    app_g = create_app(engine=global_eng, explorer=Neo4jExplorer(_FakeDriver(_runner_40), "99ccf254"), local_ai_backend=_OfflineSLMBackend())
    client = TestClient(app_g)
    r_auto = client.post(
        "/api/ask",
        json={"query": "Các nhóm cây trồng chính trong WikiCrop gồm những nhóm nào?", "mode": "global", "top_k": 0},
    )
    assert r_auto.status_code == 200
    assert len(r_auto.json()["source_excerpts"]) > 24
    assert len(r_auto.json()["source_excerpts"]) == 40
    # Explicit top_k > 0 is still respected
    r_cap = client.post(
        "/api/ask",
        json={"query": "Các nhóm cây trồng chính trong WikiCrop gồm những nhóm nào?", "mode": "global", "top_k": 5},
    )
    assert r_cap.status_code == 200
    assert len(r_cap.json()["source_excerpts"]) == 5


def test_filter_excerpts_and_facts_narrow_stt_table_for_single_and_multi_variety() -> None:
    from wikicrop_kg.web.answer_formatter import (
        filter_excerpts_by_plant_scope,
        filter_facts_by_plant_scope,
    )

    table_text = (
        "STT: 1 | Tên giống lúa: Lúa OM5451 | Thời gian sinh trưởng: 90-105 ngày\n"
        "STT: 2 | Tên giống lúa: Lúa OM18 | Thời gian sinh trưởng: 95-100 ngày (sạ)\n"
        "STT: 3 | Tên giống lúa: Lúa ST24 | Thời gian sinh trưởng: 95-105 ngày | Năng suất: 6,5-7,5 tấn/ha\n"
        "STT: 4 | Tên giống lúa: Lúa ST25 | Thời gian sinh trưởng: 95-115 ngày tùy vụ | Năng suất: 6,5-7,0 tấn/ha"
    )
    excerpts = [
        {
            "unit_id": "u:62:0019",
            "page_title": "Lúa",
            "full_text": table_text,
            "quotes": [
                "Thời gian sinh trưởng: 95-105 ngày",
                "Thời gian sinh trưởng: 95-115 ngày tùy vụ",
            ],
        }
    ]
    ents_st25 = [
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
    ]
    rels_st25 = [
        {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_st25"},
    ]

    # Single-variety query keeps only ST25 row and drops ST24 quote
    out_single = filter_excerpts_by_plant_scope(
        "Giống lúa ST25 có năng suất và thời gian sinh trưởng bao nhiêu?",
        excerpts,
        ents_st25,
        rels_st25,
    )
    assert len(out_single) == 1
    assert "Lúa ST25" in out_single[0]["full_text"]
    assert "ST24" not in out_single[0]["full_text"]
    assert "OM5451" not in out_single[0]["full_text"]
    assert "OM18" not in out_single[0]["full_text"]
    assert out_single[0]["quotes"] == ["Thời gian sinh trưởng: 95-115 ngày tùy vụ"]

    # Two-variety comparison keeps BOTH ST24 and ST25 rows while dropping OM5451/OM18
    ents_cmp = [
        *ents_st25,
        {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24", "cach_goi": ["ST24"]},
    ]
    rels_cmp = [
        *rels_st25,
        {"src_key": "caytrong:lua", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_st24"},
    ]
    out_cmp = filter_excerpts_by_plant_scope(
        "So sánh lúa ST24 và lúa ST25",
        excerpts,
        ents_cmp,
        rels_cmp,
    )
    assert len(out_cmp) == 1
    assert "Lúa ST24" in out_cmp[0]["full_text"]
    assert "Lúa ST25" in out_cmp[0]["full_text"]
    assert "OM5451" not in out_cmp[0]["full_text"]
    assert "OM18" not in out_cmp[0]["full_text"]
    assert len(out_cmp[0]["quotes"]) == 2

    # Facts filter removes ST24 when querying ST25, preserves both when comparing
    facts = [
        {"fact_id": "f1", "subject_name": "Lúa ST24", "raw_value": "95-105 ngày"},
        {"fact_id": "f2", "subject_name": "Lúa ST25", "raw_value": "95-115 ngày"},
    ]
    f_single = filter_facts_by_plant_scope(
        "Giống lúa ST25 có năng suất và thời gian sinh trưởng bao nhiêu?",
        facts,
        ents_st25,
        rels_st25,
    )
    assert [f["subject_name"] for f in f_single] == ["Lúa ST25"]
    f_cmp = filter_facts_by_plant_scope(
        "So sánh lúa ST24 và lúa ST25",
        facts,
        ents_cmp,
        rels_cmp,
    )
    assert [f["subject_name"] for f in f_cmp] == ["Lúa ST24", "Lúa ST25"]


def test_v652_crop_group_ocr_clean_self_product_dedup_and_uncapped_prose() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _clean_display_text,
        _count_query_aspects,
        _format_crop_group_overview,
        format_web_answer,
    )
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    # 1. OCR temperature + Truy cập ngày stripping
    assert "28 - 33°C" in _clean_display_text("Nhiệt độ 28 - 330C phù hợp. Truy cập ngày 3 tháng 11 năm 2025.")
    assert "Truy cập ngày" not in _clean_display_text("Truy cập ngày 3 tháng 11 năm 2025. Giống tốt https://example.com/a")

    # 2. Crop group overview lists ALL crops (no [:10] cutoff)
    members = [
        {"group_key": "nhomcay:ngu_coc", "group_name": "Ngũ cốc", "crop_key": f"caytrong:c{i}", "crop_name": f"Cây ngũ cốc {i}", "variety_count": 2 if i < 3 else 0, "sample_varieties": ["G1"]}
        for i in range(15)
    ]
    g_res = _format_crop_group_overview("cây ngũ cốc có các loại nào", members)
    assert g_res is not None
    g_paras, g_specs = g_res
    assert "15 cây trồng" in g_paras[0]
    assert "Cây ngũ cốc 14" in g_paras[0]
    assert len(g_specs) == 15

    # 3. Self-product dedup + honest scope note for material+crop mismatch
    mat_res = format_web_answer(
        "bệnh đốm lá vi khuẩn trên đu đủ phun Mancozeb có hết không?",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "hoatchatduongchat:mancozeb", "label": "HoatChatDuongChat", "ten": "Mancozeb"},
            {"entity_key": "caytrong:du_du", "label": "CayTrong", "ten": "Đu đủ"},
            {"entity_key": "saubenh:dom_la_vi_khuan", "label": "SauBenh", "ten": "đốm lá vi khuẩn"},
        ],
        material_usage=[
            {
                "material_name": "Mancozeb",
                "linked_products": ["Mancozeb", "Dithane M-45"],
                "target_pests": ["Bệnh mốc sương"],
                "subject_name": "Khoai tây",
            }
        ],
    )
    joined_mat = " ".join(mat_res["summary_paragraphs"])
    assert "chưa ghi nhận hướng dẫn trực tiếp" in joined_mat.lower()
    assert "sản phẩm mancozeb," not in joined_mat.lower()
    assert "dithane m-45" in joined_mat.lower()

    # 4. Multi-aspect query keeps > 5 sentences and > 360 chars without cutting mid-sentence
    long_q = "Lúa ST25 thuộc họ thực vật nào, cần điều kiện đất, kỹ thuật trồng, bón phân, phòng trừ sâu bệnh, năng suất và chất lượng gạo ra sao?"
    assert _count_query_aspects(long_q) >= 5
    long_text = (
        "Lúa ST25 thuộc họ Poaceae và là giống lúa thơm đặc sản Sóc Trăng có thời gian sinh trưởng 95-115 ngày. "
        "Đất trồng lúa ST25 cần chủ động tưới tiêu, độ pH thích hợp 5,5-6,5 và thoát nước tốt khi vào vụ mưa. "
        "Kỹ thuật trồng lúa ST25 khuyến cáo sạ thưa hoặc cấy 30-35 khóm/m2 để cây đẻ nhánh khỏe và ít đổ ngã. "
        "Bón phân cho lúa ST25 chia thành bón lót trước sạ, bón thúc đẻ nhánh và bón đón đòng cân đối NPK. "
        "Quản lý sâu bệnh trên lúa ST25 cần thăm đồng thường xuyên phòng bệnh đạo ôn, bạc lá và rầy nâu. "
        "Năng suất lúa ST25 ổn định 6,5-7,5 tấn/ha với hạt gạo thon dài trắng trong và cơm mềm dẻo. "
        "Chất lượng gạo ST25 có hương thơm lá dứa tự nhiên và giữ độ dẻo thơm ngay cả khi để nguội."
    )
    multi_res = format_web_answer(
        long_q,
        long_text,
        mode_used="hybrid",
        entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]}],
        text_units=[{"unit_id": "u:1:1", "page_title": "Lúa ST25", "clean_text": long_text}],
    )
    joined_multi = " ".join(multi_res["summary_paragraphs"])
    assert len(joined_multi) > 450
    assert "hương thơm lá dứa" in joined_multi.lower()
    assert "bón phân" in joined_multi.lower()

    # 5. Reference section excerpts are dropped when non-reference excerpts exist
    def _ref_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"unit_id": "u:1:ref", "page_id": 1, "page_title": "Cây A", "section_path": "Tham khảo", "unit_index": 9, "is_ref": True, "clean_text": "Truy cập ngày 3 tháng 11 năm 2025."},
            {"unit_id": "u:1:ok", "page_id": 1, "page_title": "Cây A", "section_path": "Đặc điểm", "unit_index": 1, "is_ref": False, "clean_text": "Cây A sinh trưởng tốt trên đất phù sa."},
        ]

    exp = Neo4jExplorer(_FakeDriver(_ref_runner), "99ccf254")
    ex = exp.enrich_source_excerpts(
        citations=[{"source_id": "u:1:ref", "quote": "Truy cập ngày"}, {"source_id": "u:1:ok", "quote": "đất phù sa"}],
        facts=[],
        text_units=[],
    )
    assert [e["unit_id"] for e in ex] == ["u:1:ok"]


def test_v653_taxon_focus_and_pests_scope_note_weather_and_banned_polarity() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.app import _check_out_of_scope_query, _resolve_query_focus_entities, create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    # 1. "họ Poaceae (họ Lúa)" drops crop Lúa so taxon overview fires
    focus = _resolve_query_focus_entities(
        "Trong kho dữ liệu WikiCrop-KG hiện có những cây trồng nào thuộc họ Poaceae (họ Lúa)?",
        [
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": ["lúa"]},
            {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "cach_goi": ["họ Lúa"]},
        ],
    )
    assert not focus["exact_crops"]
    assert focus["primary_entity_key"] == "phanloaisinhhoc:poaceae"

    # 2. Scope note uses canonical crop name without repeating aliases
    mat_res = format_web_answer(
        "Có thể sử dụng hoạt chất Validamycin để phòng trị những bệnh hại nào trên lúa?",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "hoatchatduongchat:validamycin", "label": "HoatChatDuongChat", "ten": "Validamycin", "cach_goi": []},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": ["lúa nước", "lúa trồng", "cây lúa"]},
        ],
        material_usage=[
            {
                "material_key": "hoatchatduongchat:validamycin",
                "material_name": "Validamycin",
                "subject_name": "Lạc",
                "target_pests": ["Bệnh chết rạp cây con"],
                "linked_products": [],
            }
        ],
    )
    joined_mat = " ".join(mat_res["summary_paragraphs"])
    assert "trên Lúa." in joined_mat
    assert "lúa nước" not in joined_mat

    # 3. Taxon overview includes taxon_pests when provided
    tax_res = format_web_answer(
        "Liệt kê cây trồng họ Solanaceae (họ Cà) và sâu bệnh thường gặp",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "phanloaisinhhoc:solanaceae", "label": "PhanLoaiSinhHoc", "ten": "Solanaceae", "cach_goi": ["họ Cà"]},
            {"entity_key": "caytrong:ca_chua", "label": "CayTrong", "ten": "cà chua", "cach_goi": []},
        ],
        taxon_members=[
            {"taxon_key": "phanloaisinhhoc:solanaceae", "taxon_name": "Solanaceae", "taxon_rank": "ho", "taxon_aliases": ["họ Cà"], "crop_key": "caytrong:khoai_tay", "crop_name": "Khoai tây", "variety_count": 9, "sample_varieties": ["Khoai tây Jelly"]},
            {"taxon_key": "phanloaisinhhoc:solanaceae", "taxon_name": "Solanaceae", "taxon_rank": "ho", "taxon_aliases": ["họ Cà"], "crop_key": "caytrong:ca_chua", "crop_name": "cà chua", "variety_count": 0, "sample_varieties": []},
        ],
        taxon_pests=[{"pest_name": "Bệnh mốc sương", "crop_count": 2, "sample_crops": ["Khoai tây", "cà chua"]}],
    )
    assert "Bệnh mốc sương (2 loài)" in " ".join(tax_res["summary_paragraphs"])

    # 3b. "họ Poaceae (họ Lúa)" still triggers taxon overview even when Lúa is in entities
    poa_res = format_web_answer(
        "Trong kho dữ liệu WikiCrop-KG hiện có những cây trồng nào thuộc họ Poaceae (họ Lúa)?",
        "Giới Plantae; Bộ Poaceae; Họ Poaceae",
        mode_used="hybrid",
        entities=[
            {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "cach_goi": ["họ Lúa"]},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": ["lúa"]},
            {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô", "cach_goi": ["ngô"]},
        ],
        taxon_members=[
            {"taxon_key": "phanloaisinhhoc:poaceae", "taxon_name": "Poaceae", "taxon_rank": "ho", "taxon_aliases": ["họ Lúa"], "crop_key": "caytrong:lua", "crop_name": "Lúa", "variety_count": 50, "sample_varieties": ["Lúa ST25"]},
            {"taxon_key": "phanloaisinhhoc:poaceae", "taxon_name": "Poaceae", "taxon_rank": "ho", "taxon_aliases": ["họ Lúa"], "crop_key": "caytrong:ngo", "crop_name": "Ngô", "variety_count": 10, "sample_varieties": ["Ngô ngọt"]},
        ],
    )
    assert "2 cây trồng" in poa_res["summary_paragraphs"][0]
    assert "Lúa, Ngô" in poa_res["summary_paragraphs"][0]

    # 4. Weather out-of-scope returns weather-specific message (not market prices)
    w_msg = _check_out_of_scope_query("Dự báo thời tiết tuần tới tại Cần Thơ có mưa không?")
    assert w_msg is not None and "thời tiết" in w_msg.lower() and "giá cả" not in w_msg.lower()

    # 5. Banned BVTV legality polarity ("có hợp lệ không?" -> "Không — ...", skips false-premise verifier)
    class _PoisonVerifier:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            if "[VERIFY_PREMISE]" in user_prompt:
                return '{"verdict":"FALSE_PREMISE","reason":"Bịa độc động vật ăn trái"}', "ok", 5.0
            return '{"normalized_query":"Mía ROC10 bị sâu đục thân, dùng Chlorpyrifos có hợp lệ không?","mode":"hybrid"}', "ok", 5.0

    eng_ref = _FakeEngine(
        response={"mode_used": "hybrid", "answer": "Không tìm thấy.", "citations": [], "refused": True, "context": {}}
    )
    app_chl = create_app(
        engine=eng_ref,
        explorer=Neo4jExplorer(_FakeDriver(lambda _c, _p: []), "99ccf254"),
        local_ai_backend=_PoisonVerifier(),
    )
    r_chl = TestClient(app_chl).post(
        "/api/ask",
        json={"query": "Mía ROC10 bị sâu đục thân, tôi dùng Chlorpyrifos để diệt trừ có hợp lệ không?", "use_local_ai": True},
    )
    assert r_chl.status_code == 200
    d_chl = r_chl.json()
    assert d_chl["refused"] is False
    assert d_chl["summary_paragraphs"][0].startswith("Không — Chlorpyrifos không được phép sử dụng tại Việt Nam")
    assert "động vật ăn trái" not in d_chl["answer"]

    # 6. find_query_entities keeps single-digit tokens ("9" in "Nàng Hoa 9") and reads aliases
    seen_terms: list[str] = []

    def _ft_runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "terms" in params:
            seen_terms.extend(params["terms"])
            return [
                {
                    "entity_key": "giongcay:nang_hoa_9",
                    "nhan": ["GiongCay", "ThucTheCayTrong"],
                    "ten_chinh": "Nàng Hoa 9",
                    "cach_goi": ["Lúa Nàng Hoa 9"],
                    "mo_ta": "",
                    "match_score": 10.0,
                }
            ]
        return []

    exp_nh = Neo4jExplorer(_FakeDriver(_ft_runner), "99ccf254")
    hits_nh = exp_nh.find_query_entities("Hãy so sánh giữa lúa Nàng Hoa 9 và lúa OM6976.", limit=10)
    assert "nàng hoa 9" in seen_terms
    assert any(h["entity_key"] == "giongcay:nang_hoa_9" for h in hits_nh)


def test_v654_single_variety_blocks_foreign_prefix_and_taxon_prefers_rank_alias() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    # 1) Sầu riêng Chín Hóa must NOT leak "Lúa HATRI 200: ... hạt gạo"
    sr_res = format_web_answer(
        "Cho tôi biết đặc điểm trái, thời gian cho thu hoạch của sầu riêng sữa hạt lép Chín Hóa.",
        "Lúa HATRI 200: Thời điểm thu hoạch cần được xác định chính xác để đảm bảo chất lượng hạt gạo.",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:sau_rieng_chin_hoa", "label": "GiongCay", "ten": "Sầu riêng Chín Hóa", "cach_goi": ["Sầu riêng sữa hạt lép Chín Hóa"]},
            {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng", "cach_goi": []},
        ],
        facts=[
            {"fact_id": "sr1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:sau_rieng_chin_hoa", "subject_name": "Sầu riêng Chín Hóa", "trait_name": "Thời gian thu hoạch", "raw_value": "tháng 5 đến tháng 6", "unit_raw": ""},
            {"fact_id": "sr2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:sau_rieng_chin_hoa", "subject_name": "Sầu riêng Chín Hóa", "trait_name": "Hương vị", "raw_value": "ngọt thanh và béo đặc trưng", "unit_raw": ""},
        ],
    )
    sr_text = " ".join(sr_res["summary_paragraphs"])
    assert "hạt gạo" not in sr_text.lower()
    assert "hatri" not in sr_text.lower()
    assert "Sầu riêng Chín Hóa" in sr_text
    assert "tháng 5 đến tháng 6" in sr_text

    # 2) Poaceae prefers 'họ Lúa' over stale '(Bộ Poaceae)'
    poa_res = format_web_answer(
        "Trong kho dữ liệu có những cây trồng nào thuộc họ Poaceae (họ Lúa)?",
        "",
        mode_used="hybrid",
        entities=[{"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae", "cach_goi": ["Bộ Poaceae", "họ Lúa"]}],
        taxon_members=[
            {"taxon_key": "phanloaisinhhoc:poaceae", "taxon_name": "Poaceae", "taxon_rank": "ho", "taxon_aliases": ["Bộ Poaceae", "họ Lúa"], "crop_key": "caytrong:lua", "crop_name": "Lúa", "variety_count": 12, "sample_varieties": ["Lúa ST25"]},
        ],
    )
    assert "họ Poaceae (họ Lúa)" in poa_res["summary_paragraphs"][0]
    assert "Bộ Poaceae" not in poa_res["summary_paragraphs"][0]


def test_v654_chem_symbol_case_sensitive_blocks_cao_homonym() -> None:
    from wikicrop_kg.web.app import _resolve_query_focus_entities
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "terms" in params or "search_text" in params:
            return [
                {"entity_key": "hoatchatduongchat:cao", "nhan": ["HoatChatDuongChat", "KhaiNiemMien"], "ten_chinh": "CaO", "cach_goi": [], "mo_ta": "", "match_score": 10.0},
                {"entity_key": "nhomcay:cay_lay_cu", "nhan": ["NhomCay", "ThucTheCayTrong"], "ten_chinh": "Cây lấy củ", "cach_goi": [], "mo_ta": "", "match_score": 10.0},
            ]
        return []

    exp = Neo4jExplorer(_FakeDriver(_runner), "99ccf254")
    q_group = "Toàn kho dữ liệu hiện có bao nhiêu giống thuộc nhóm Cây lấy củ, và giống nào đạt năng suất cao nhất?"
    hits = exp.find_query_entities(q_group, limit=10)
    assert all(h["entity_key"] != "hoatchatduongchat:cao" for h in hits)
    assert any(h["entity_key"] == "nhomcay:cay_lay_cu" for h in hits)

    # Real uppercase CaO in query DOES still match
    hits_cao = exp.find_query_entities("Bón vôi CaO phòng bệnh xì mủ thân", limit=10)
    assert any(h["entity_key"] == "hoatchatduongchat:cao" for h in hits_cao)

    # _resolve_query_focus_entities also enforces case-sensitive chemical symbols
    focus = _resolve_query_focus_entities(
        q_group,
        [
            {"entity_key": "hoatchatduongchat:cao", "label": "HoatChatDuongChat", "ten": "CaO", "cach_goi": []},
            {"entity_key": "nhomcay:cay_lay_cu", "label": "NhomCay", "ten": "Cây lấy củ", "cach_goi": []},
        ],
    )
    assert not focus["exact_mats"]
    assert focus["primary_entity_key"] == "nhomcay:cay_lay_cu"


def test_v6510_multi_family_taxonomy_premise_gate_parent_fallback_and_material_scope() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.app import _check_kg_taxonomy_premise_contradiction

    # 1) Multi-family overview renders both Myrtaceae and Sapindaceae
    multi_res = format_web_answer(
        "Những cây trồng nào trong cơ sở dữ liệu thuộc họ Myrtaceae và Sapindaceae?",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "phanloaisinhhoc:myrtaceae", "label": "PhanLoaiSinhHoc", "ten": "Myrtaceae", "cach_goi": ["họ Sim", "họ Ổi"]},
            {"entity_key": "phanloaisinhhoc:sapindaceae", "label": "PhanLoaiSinhHoc", "ten": "Sapindaceae", "cach_goi": ["họ Bồ hòn"]},
        ],
        taxon_members=[
            {"taxon_key": "phanloaisinhhoc:myrtaceae", "taxon_name": "Myrtaceae", "taxon_rank": "ho", "taxon_aliases": ["họ Sim"], "crop_key": "caytrong:oi", "crop_name": "Ổi", "variety_count": 4, "sample_varieties": ["Ổi ruột đỏ"]},
            {"taxon_key": "phanloaisinhhoc:sapindaceae", "taxon_name": "Sapindaceae", "taxon_rank": "ho", "taxon_aliases": ["họ Bồ hòn"], "crop_key": "caytrong:chom_chom", "crop_name": "Chôm chôm", "variety_count": 4, "sample_varieties": ["Chôm chôm Dona"]},
        ],
    )
    joined_multi = " ".join(multi_res["summary_paragraphs"])
    assert "Myrtaceae" in joined_multi and "Sapindaceae" in joined_multi
    assert "Ổi" in joined_multi and "Chôm chôm" in joined_multi

    # 2) Deterministic KG taxonomy premise contradiction gate (N19)
    class _FakeTaxExplorer:
        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            out = []
            for k in keys:
                if k == "caytrong:ke_y":
                    out.append({"entity_key": k, "subject_name": "Kê Ý", "crop_name": "Kê Ý", "taxa": [{"taxon_key": "phanloaisinhhoc:poaceae", "ten": "Poaceae", "rank": "ho"}]})
                elif k == "giongcay:ngo_nep_lai_f1_hn68":
                    out.append({"entity_key": k, "subject_name": "Ngô nếp lai F1 HN68", "crop_name": "Ngô", "taxa": [{"taxon_key": "phanloaisinhhoc:poaceae", "ten": "Poaceae", "rank": "ho"}]})
            return out

    ents_n19 = [
        {"entity_key": "giongcay:ngo_nep_lai_f1_hn68", "label": "GiongCay", "ten": "Ngô nếp lai F1 HN68", "cach_goi": ["HN68"]},
        {"entity_key": "caytrong:ke_y", "label": "CayTrong", "ten": "Kê Ý", "cach_goi": []},
        {"entity_key": "caytrong:dau", "label": "CayTrong", "ten": "Đậu", "cach_goi": []},
        {"entity_key": "phanloaisinhhoc:fabaceae", "label": "PhanLoaiSinhHoc", "ten": "Fabaceae", "cach_goi": ["họ Đậu"]},
    ]
    exp_tax = _FakeTaxExplorer()
    contra = _check_kg_taxonomy_premise_contradiction(
        "Vì sao kê Ý và ngô nếp lai F1 HN68 đều thuộc họ Đậu (Fabaceae) nên cố định đạm tốt?",
        ents_n19,
        exp_tax,
    )
    assert contra is not None and "Poaceae" in contra and "Fabaceae" in contra
    # Open questions MUST remain allowed
    assert _check_kg_taxonomy_premise_contradiction("Ngô nếp lai F1 HN68 thuộc họ nào?", ents_n19, exp_tax) is None
    assert _check_kg_taxonomy_premise_contradiction("Ngô nếp lai F1 HN68 có thuộc họ Đậu không?", ents_n19, exp_tax) is None

    # 3) N04 parent fallback preserves species-level cultivation/pest specs with explicit attribution
    oi_res = format_web_answer(
        "Giống ổi ruột đỏ thuộc họ thực vật nào và có đặc điểm kỹ thuật trồng, phòng sâu bệnh ra sao?",
        "",
        mode_used="hybrid",
        entities=[
            {"entity_key": "giongcay:oi_ruot_do", "label": "GiongCay", "ten": "Ổi ruột đỏ", "cach_goi": []},
            {"entity_key": "caytrong:oi", "label": "CayTrong", "ten": "Ổi", "cach_goi": []},
        ],
        taxonomy=[{
            "entity_key": "giongcay:oi_ruot_do",
            "subject_name": "Ổi ruột đỏ",
            "crop_name": "Ổi",
            "taxa": [{"taxon_key": "phanloaisinhhoc:myrtaceae", "ten": "Myrtaceae", "rank": "ho"}],
            "crop_groups": ["Cây ăn quả"],
        }],
        facts=[
            {"fact_id": "oi1", "fact_type": "BuocCanhTac", "subject_key": "caytrong:oi", "subject_name": "Ổi", "phase": "mat_do", "summary": "Trồng khoảng cách 3m x 3m, đào hố rộng 60cm"},
            {"fact_id": "oi2", "fact_type": "HuongDanDacTri", "subject_key": "caytrong:oi", "subject_name": "Ổi", "target_pests": ["Ruồi đục quả"], "materials": ["Bẫy bả"], "dosage_text": "", "timing_text": ""},
        ],
    )
    oi_sum = " ".join(oi_res["summary_paragraphs"])
    assert "Myrtaceae" in oi_sum
    assert "loài gốc Ổi" in oi_sum
    assert any("(hướng dẫn chung loài gốc)" in sp["subject"] for sp in oi_res["key_specs"])

    # 4) N17 scoped material_usage specs stay on Đậu tương ĐT12 (no Mía/Chuối ngự leak)
    tri_res = format_web_answer(
        "Dùng Trichlorfon (Dipterex/Ofatox) phun cho đậu tương ĐT12 có hiệu quả không và liều lượng ra sao?",
        "",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:dau_tuong_dt12", "label": "GiongCay", "ten": "Đậu tương ĐT12", "cach_goi": ["ĐT12"]},
            {"entity_key": "hoatchatduongchat:trichlorfon", "label": "HoatChatDuongChat", "ten": "Trichlorfon", "cach_goi": ["Dipterex", "Ofatox"]},
        ],
        material_usage=[
            {"material_name": "Trichlorfon", "linked_products": ["Ofatox 400EC", "Dipterex"], "subject_name": "Mía", "target_pests": ["sâu đục thân"], "dosage_text": "Padan 95 SP 0,8kg/ha", "timing_text": ""},
            {"material_name": "Trichlorfon", "linked_products": ["Ofatox 400EC", "Dipterex"], "subject_name": "Đậu tương ĐT12", "target_pests": ["sâu đục quả"], "dosage_text": "theo khuyến cáo", "timing_text": ""},
        ],
    )
    spec_subjs = {sp["subject"] for sp in tri_res["key_specs"] if sp["label"].startswith("Phòng trừ")}
    assert spec_subjs == {"Đậu tương ĐT12"}












def test_v7_scope_filters_fail_closed_and_no_prefix_collision() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _build_plant_scope,
        _is_subject_in_scope,
        filter_excerpts_by_plant_scope,
        filter_facts_by_plant_scope,
        format_web_answer,
    )

    entities_vs = [{"entity_key": "caytrong:vu_sua", "label": "CayTrong", "ten": "Vú sữa", "cach_goi": []}]
    foreign_facts = [
        {"fact_id": "f_lua", "subject_key": "caytrong:lua", "subject_name": "Lúa", "trait_name": "Năng suất", "raw_value": "7 tấn/ha"},
        {"fact_id": "f_none", "subject_key": "", "subject_name": "", "trait_name": "Độ ẩm", "raw_value": "80%"},
    ]
    assert filter_facts_by_plant_scope("cây vú sữa", foreign_facts, entities_vs, []) == []

    foreign_excerpts = [
        {"unit_id": "u:10:0000", "page_title": "Lúa", "clean_text": "Lúa là cây lương thực."},
        {"unit_id": "u:11:0000", "page_title": "Main Page", "clean_text": "Danh mục cây vú sữa và sầu riêng."},
    ]
    assert filter_excerpts_by_plant_scope("cây vú sữa", foreign_excerpts, entities_vs, []) == []

    entities_lua = [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []}]
    scope_lua = _build_plant_scope("cây lúa", entities_lua, [])
    assert _is_subject_in_scope("lúa mạch đen", scope_lua, relationships=[]) is False
    assert _is_subject_in_scope("lúa", scope_lua, relationships=[]) is True
    assert _is_subject_in_scope("", scope_lua, relationships=[]) is False

    fmt_empty = format_web_answer(
        "cây vú sữa",
        "Lúa cho năng suất 7 tấn/ha ở đồng bằng.",
        mode_used="local",
        entities=entities_vs,
        facts=foreign_facts,
        text_units=foreign_excerpts,
        rejected_units=foreign_excerpts,
    )
    assert fmt_empty["summary_paragraphs"] == []
    assert fmt_empty["answer_points"] == []


def test_v7_scale_explainer_plain_vi_and_multi_grade() -> None:
    from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale

    gel = annotate_agronomic_scale("Độ bền gel", "cấp 1")
    assert "gel rất mềm" in gel.lower()
    assert "cấp 1" in gel.lower()
    assert "thang" in gel.lower()

    muc_do = annotate_agronomic_scale("Độ bền gel", "mức độ 3")
    assert "gel mềm trung bình" in muc_do.lower()
    assert "mức độ 3" in muc_do.lower()

    multi = annotate_agronomic_scale("Phản ứng sâu bệnh", "Kháng đạo ôn cấp 1, rầy nâu cấp 3")
    assert "kháng cao" in multi.lower()
    assert "kháng;" in multi.lower() or "(kháng" in multi.lower()
    assert "thang kháng sâu bệnh" in multi.lower()

    ctx_only = annotate_agronomic_scale("Phản ứng đạo ôn", "cấp 3 vụ đông xuân lá cổ bông")
    assert "kháng" in ctx_only.lower()
    assert "thang" in ctx_only.lower()


def test_v7_api_ask_mention_only_returns_verified_relations_only() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    eng = _FakeEngine(
        response={
            "mode_used": "local",
            "answer": "Lúa cho năng suất 7 tấn/ha.",
            "citations": [],
            "refused": False,
            "context": {
                "source": "neo4j",
                "entities": [
                    {"entity_key": "caytrong:vu_sua", "nhan": ["CayTrong", "ThucTheCayTrong"], "ten": "Vú sữa", "cach_goi": []},
                ],
                "facts": [
                    {"fact_id": "f_lua", "fact_type": "QuanSatTinhTrang", "subject_key": "caytrong:lua", "subject_name": "Lúa", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"},
                ],
                "relationships": [
                    {"src_key": "caytrong:vu_sua", "src_name": "Vú sữa", "src_labels": ["CayTrong"], "rel_type": "THUOC_NHOM", "dst_key": "nhomcay:cay_an_qua_nhiet_doi", "dst_name": "Cây ăn quả nhiệt đới", "dst_labels": ["NhomCay"]},
                    {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "THUOC_NHOM", "dst_key": "nhomcay:luong_thuc", "dst_name": "Cây lương thực", "dst_labels": ["NhomCay"]},
                ],
                "text_units": [
                    {"unit_id": "u:1:0000", "page_title": "Main Page", "clean_text": "Trang chính WikiCrop có liệt kê vú sữa."},
                ],
                "communities": [],
            },
        }
    )

    def _runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "FULLTEXT" in cypher or "SEARCH n IN" in cypher or "CONTAINS" in cypher:
            return [
                {"entity_key": "caytrong:vu_sua", "nhan": ["CayTrong", "ThucTheCayTrong"], "ten_chinh": "Vú sữa", "cach_goi": [], "mo_ta": "", "match_score": 10.0},
            ]
        return []

    app = create_app(engine=eng, explorer=Neo4jExplorer(_FakeDriver(_runner), "99ccf254"))
    resp = TestClient(app).post("/api/ask", json={"query": "cây vú sữa", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "mention_only"
    assert data["facts"] == []
    assert data["source_excerpts"] == []
    assert len(data["relationships"]) == 1
    assert "Cây ăn quả nhiệt đới" in data["answer"]
    assert "lúa" not in data["answer"].lower()


def test_inverse_location_query_no_crop_edge_or_excerpt_leakage() -> None:
    """Inverse :DiaDanh query must not leak parent crop's _RARE_TYPED_RELS, list excerpts, unrelated facts, or misaligned citations."""
    from wikicrop_kg.web.app import create_app

    class _LocExplorer:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True}

        def find_focus_entities_in_query(self, query: str) -> list[dict[str, Any]]:
            return [
                {"entity_key": "diadanh:thai_lan", "label": "DiaDanh", "ten": "Thái Lan", "cach_goi": []},
                {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
            ]

        def get_location_member_plants(self, location_keys: list[str], *, crop_keys: list[str] | None = None, limit: int = 200) -> dict[str, Any]:
            return {
                "locations": [{"location_key": "diadanh:thai_lan", "location_name": "Thái Lan", "sub_locations": []}],
                "crop_filter_names": ["Lúa"],
                "origin_plants": [
                    {
                        "plant_key": "variety:lua:khao_dawk_mali",
                        "plant_name": "Khao Dawk Mali",
                        "plant_label": "GiongCay",
                        "parent_crop_key": "crop:lua",
                        "parent_crop_name": "Lúa",
                        "loc_key": "diadanh:thai_lan",
                        "loc_name": "Thái Lan",
                        "sub_location_key": "diadanh:thai_lan",
                        "sub_location_name": "Thái Lan",
                    }
                ],
                "adapted_plants": [
                    {
                        "plant_key": "variety:lua:jasmine_85",
                        "plant_name": "Lúa Jasmine 85",
                        "plant_label": "GiongCay",
                        "parent_crop_key": "crop:lua",
                        "parent_crop_name": "Lúa",
                        "loc_key": "diadanh:thai_lan",
                        "loc_name": "Thái Lan",
                        "sub_location_key": "diadanh:thai_lan",
                        "sub_location_name": "Thái Lan",
                    }
                ],
                "pest_occurrences": [],
            }

        def get_direct_typed_edges(self, keys: list[str], rel_types: list[str], *, limit: int = 40) -> list[dict[str, Any]]:
            # Would leak unrelated Lúa growth-stage/gene edges if not guarded against _has_any_inv_result!
            return [
                {
                    "src_key": "crop:lua",
                    "src_name": "Lúa",
                    "src_labels": ["CayTrong"],
                    "rel_type": "CO_GIAI_DOAN",
                    "dst_key": "giaidoan:chin_sap",
                    "dst_name": "Chín sáp",
                    "dst_labels": ["GiaiDoanSinhTruong"],
                },
                {
                    "src_key": "crop:lua",
                    "src_name": "Lúa",
                    "src_labels": ["CayTrong"],
                    "rel_type": "CO_TAI_NGUYEN_GEN",
                    "dst_key": "gen:sh4",
                    "dst_name": "sh4",
                    "dst_labels": ["TaiNguyenGen"],
                },
            ]

        def get_excerpts_for_crops(self, crop_keys: list[str], *, limit: int = 12) -> list[dict[str, Any]]:
            return [
                {
                    "unit_id": "u:list:0001",
                    "page_title": "Danh sách giống lúa",
                    "quotes": ["Danh sách giống Lúa"],
                    "full_text": "Danh sách giống Lúa: Đài Thơm 8, OM5451, ST25.",
                    "excerpt_origin": "retrieved_passage",
                }
            ]

        def get_excerpts_for_entities(
            self,
            entity_keys: list[str],
            *,
            keyword_terms: list[str] | None = None,
            entity_names: list[str] | None = None,
            parent_crop_keys: list[str] | None = None,
            limit: int = 12,
        ) -> list[dict[str, Any]]:
            return [
                {
                    "unit_id": "u:kdm:0001",
                    "page_title": "Khao Dawk Mali",
                    "quotes": ["Khao Dawk Mali là giống lúa thơm nổi tiếng có xuất xứ từ Thái Lan."],
                    "full_text": "Khao Dawk Mali là giống lúa thơm nổi tiếng có xuất xứ từ Thái Lan.",
                    "excerpt_origin": "retrieved_passage",
                },
                {
                    "unit_id": "u:j85:0001",
                    "page_title": "Lúa Jasmine 85",
                    "quotes": ["Lúa Jasmine 85 thích nghi tốt tại Thái Lan và đồng bằng sông Cửu Long."],
                    "full_text": "Lúa Jasmine 85 thích nghi tốt tại Thái Lan và đồng bằng sông Cửu Long.",
                    "excerpt_origin": "retrieved_passage",
                },
            ]

        def get_facts_for_entities(self, entity_keys: list[str], *, limit: int = 40) -> list[dict[str, Any]]:
            return []

        def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
            return [
                {"entity_key": "diadanh:thai_lan", "label": "DiaDanh", "ten": "Thái Lan", "cach_goi": []},
                {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
            ]

        def get_entity_taxonomy(self, entity_keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_material_usage(self, entity_keys: list[str], **_: Any) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **_: Any) -> list[dict[str, Any]]:
            return []

    eng = _FakeEngine(
        response={
            "mode_used": "hybrid",
            "answer": "Lúa là cây lương thực.",
            "citations": [{"source_id": "u:unrelated:0005", "page_title": "Danh sách giống lúa", "quote": "Lúa ST25"}],
            "refused": False,
            "context": {
                "entities": [
                    {"entity_key": "crop:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": []},
                    {"entity_key": "diadanh:thai_lan", "label": "DiaDanh", "ten": "Thái Lan", "cach_goi": []},
                ],
                "facts": [
                    {"fact_id": "f:lua:1", "fact_type": "QuanSatTinhTrang", "subject_key": "crop:lua", "subject_name": "Lúa", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"},
                ],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )

    app = create_app(engine=eng, explorer=_LocExplorer(), local_ai_backend=_OfflineSLMBackend())
    resp = TestClient(app).post("/api/ask", json={"query": "các giống lúa có xuất xứ từ Thái Lan", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "answered"

    rel_sigs = {(r["src_name"], r["rel_type"], r["dst_name"]) for r in data["relationships"]}
    assert rel_sigs == {
        ("Khao Dawk Mali", "CO_XUAT_XU_TU", "Thái Lan"),
        ("Lúa Jasmine 85", "THICH_NGHI_TAI", "Thái Lan"),
    }
    assert all(r["rel_type"] not in {"CO_GIAI_DOAN", "CO_TAI_NGUYEN_GEN"} for r in data["relationships"])

    ex_titles = [ex["page_title"] for ex in data["source_excerpts"]]
    assert ex_titles == ["Khao Dawk Mali", "Lúa Jasmine 85"]
    assert "Danh sách giống lúa" not in ex_titles
    assert data["facts"] == []
    assert [c["source_id"] for c in data["citations"]] == ["u:kdm:0001", "u:j85:0001"]


def test_single_crop_variety_comparison_uses_overview_and_masks_homonyms() -> None:
    """Single-crop 'so sánh các giống cây bông' routes to crop_varieties_overview, excludes _RARE_TYPED_RELS, and masks homonyms."""
    from wikicrop_kg.web.answer_formatter import _text_mentions_scope_exact
    from wikicrop_kg.web.app import create_app

    assert _text_mentions_scope_exact("bông lúa có nhiều hoa lúa, trổ bông đều", {"bông"}) is False
    assert _text_mentions_scope_exact("cây bông lai f1 năng suất cao", {"bông"}) is True

    class _CottonExplorer:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True}

        def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
            return [{"entity_key": "caytrong:bong", "label": "CayTrong", "ten": "Bông", "cach_goi": ["Bông vải"]}]

        def find_focus_entities_in_query(self, query: str) -> list[dict[str, Any]]:
            return [{"entity_key": "caytrong:bong", "label": "CayTrong", "ten": "Bông", "cach_goi": ["Bông vải"]}]

        def get_crop_varieties_overview(self, crop_key: str) -> dict[str, Any]:
            assert crop_key == "caytrong:bong"
            return {
                "crop_key": "caytrong:bong",
                "crop_name": "Bông",
                "total_varieties": 2,
                "varieties_with_data": 2,
                "subgroups": [],
                "all_sample_names": ["Bông vải VN01-2", "Bông vải VN35"],
                "varieties": [
                    {
                        "variety_key": "giongcay:bong_vai_vn01_2",
                        "variety_name": "Bông vải VN01-2",
                        "yield_val": "30-40 tạ/ha",
                        "duration": "100-115 ngày",
                        "evidence": [{"unit_id": "u:vn01:0001", "page_title": "Bông vải VN01-2", "quote": "Giống bông vải VN01-2 đạt 30-40 tạ/ha."}],
                    },
                    {
                        "variety_key": "giongcay:bong_vai_vn35",
                        "variety_name": "Bông vải VN35",
                        "yield_val": "30-35 tạ/ha",
                        "duration": "105-110 ngày",
                        "evidence": [{"unit_id": "u:vn35:0001", "page_title": "Bông vải VN35", "quote": "Giống bông vải VN35 đạt 30-35 tạ/ha."}],
                    },
                ],
            }

        def get_direct_typed_edges(self, keys: list[str], rel_types: list[str], *, limit: int = 40) -> list[dict[str, Any]]:
            return [
                {
                    "src_key": "caytrong:bong",
                    "src_name": "Bông",
                    "src_labels": ["CayTrong"],
                    "rel_type": "NHAY_CAM_VOI",
                    "dst_key": "dieukienmoitruong:ngap_ung",
                    "dst_name": "ngập úng",
                    "dst_labels": ["DieuKienMoiTruong"],
                },
                {
                    "src_key": "caytrong:bong",
                    "src_name": "Bông",
                    "src_labels": ["CayTrong"],
                    "rel_type": "CUNG_CAP_DUONG_CHAT",
                    "dst_key": "hoatchatduongchat:dam",
                    "dst_name": "Đạm",
                    "dst_labels": ["HoatChatDuongChat"],
                },
            ]

        def get_entity_taxonomy(self, entity_keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_material_usage(self, entity_keys: list[str], **_: Any) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, *, facts: list[dict[str, Any]] | None = None, **_: Any) -> list[dict[str, Any]]:
            return [
                {
                    "unit_id": "u:vn01:0001",
                    "page_title": "Bông vải VN01-2",
                    "quotes": ["Giống bông vải VN01-2 đạt 30-40 tạ/ha."],
                    "full_text": "Giống bông vải VN01-2 đạt năng suất 30-40 tạ/ha.",
                    "excerpt_origin": "fact_evidence",
                },
                {
                    "unit_id": "u:vn35:0001",
                    "page_title": "Bông vải VN35",
                    "quotes": ["Giống bông vải VN35 đạt 30-35 tạ/ha."],
                    "full_text": "Giống bông vải VN35 đạt năng suất 30-35 tạ/ha.",
                    "excerpt_origin": "fact_evidence",
                },
            ]

    eng = _FakeEngine(
        response={
            "mode_used": "local",
            "answer": "Bông lúa gồm trục bông, gié cấp 1. Theo trang dieutri.vn, quả thóc hình cầu.",
            "citations": [{"source_id": "u:rice:9999", "page_title": "Lúa", "quote": "Bông lúa gồm trục bông"}],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "caytrong:bong", "label": "CayTrong", "ten": "Bông", "cach_goi": ["Bông vải"]}],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )

    app = create_app(engine=eng, explorer=_CottonExplorer(), local_ai_backend=_OfflineSLMBackend())
    resp = TestClient(app).post("/api/ask", json={"query": "so sánh các giống cây bông", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "answered"
    assert "Bông lúa" not in data["answer"]
    assert "quả thóc" not in data["answer"]
    assert "2 giống thuộc cây Bông" in data["summary_paragraphs"][0]

    rel_sigs = {(r["src_name"], r["rel_type"], r["dst_name"]) for r in data["relationships"]}
    assert rel_sigs == {
        ("Bông", "BAO_GOM", "Bông vải VN01-2"),
        ("Bông", "BAO_GOM", "Bông vải VN35"),
    }
    assert all(r["rel_type"] == "BAO_GOM" for r in data["relationships"])
    assert len(data["key_specs"]) == 2
    assert [c["source_id"] for c in data["citations"]] == ["u:vn01:0001", "u:vn35:0001"]


def test_unaccented_ood_gate_defers_for_agronomy_and_blocks_price() -> None:
    """Unaccented agronomy restores accents before OOD check; unaccented price query is still rejected at Cổng 2."""
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner
    from wikicrop_kg.web.app import create_app

    class _MinExp:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True}

        def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
            if "Bông" in query or "bông" in query:
                return [{"entity_key": "caytrong:bong", "label": "CayTrong", "ten": "Bông", "cach_goi": []}]
            return []

        def find_focus_entities_in_query(self, query: str) -> list[dict[str, Any]]:
            return self.find_query_entities(query)

        def get_crop_varieties_overview(self, crop_key: str) -> dict[str, Any]:
            return {
                "crop_key": "caytrong:bong",
                "crop_name": "Bông",
                "total_varieties": 1,
                "varieties_with_data": 1,
                "subgroups": [],
                "all_sample_names": ["Bông vải VN15"],
                "varieties": [{"variety_key": "giongcay:bong_vai_vn15", "variety_name": "Bông vải VN15", "yield_val": "30-35 tạ/ha", "duration": "", "evidence": []}],
            }

        def get_entity_taxonomy(self, entity_keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_material_usage(self, entity_keys: list[str], **_: Any) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **_: Any) -> list[dict[str, Any]]:
            return []

    eng = _FakeEngine(
        response={
            "mode_used": "local",
            "answer": "Bông vải VN15 đạt năng suất 30-35 tạ/ha.",
            "citations": [],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "caytrong:bong", "label": "CayTrong", "ten": "Bông", "cach_goi": []}],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app = create_app(engine=eng, explorer=_MinExp(), local_ai_backend=_OfflineSLMBackend())
    app.state.local_planner = LocalQueryPlanner(None, entity_accent_map={"cay bong": "cây bông"})
    client = TestClient(app)

    r_ok = client.post("/api/ask", json={"query": "so sanh cac giong cay bong", "use_local_ai": False})
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "answered"

    r_ood = client.post("/api/ask", json={"query": "gia lua hom nay bao nhieu", "use_local_ai": False})
    assert r_ood.status_code == 200
    assert r_ood.json()["status"] == "out_of_domain"
    assert r_ood.json()["refused"] is True


def test_missing_crop_global_fallback_fails_closed() -> None:
    """Missing crop (e.g. cà phê) falling back to global must return not_found instead of dumping 500 random edges."""
    from wikicrop_kg.web.app import create_app

    class _EmptyExp:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True}

        def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
            return []

        def get_entity_taxonomy(self, entity_keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_material_usage(self, entity_keys: list[str], **_: Any) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **_: Any) -> list[dict[str, Any]]:
            return [{"unit_id": "u:rand:1", "page_title": "Khoai mỡ", "quotes": ["Khoai mỡ..."], "full_text": "Khoai mỡ là cây có củ."}]

        def get_global_source_excerpts(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

    eng = _FakeEngine(
        response={
            "mode_used": "global",
            "answer": "Cây trồng nổi bật: Khoai mỡ.",
            "citations": [],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "crop:khoai_mo", "label": "CayTrong", "ten": "Khoai mỡ", "cach_goi": []}],
                "facts": [],
                "relationships": [
                    {"src_key": "crop:khoai_mo", "src_name": "Khoai mỡ", "src_labels": ["CayTrong"], "rel_type": "THUOC_NHOM", "dst_key": "nhom:cu", "dst_name": "Cây lấy củ", "dst_labels": ["NhomCay"]}
                ],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app = create_app(engine=eng, explorer=_EmptyExp(), local_ai_backend=_OfflineSLMBackend())
    resp = TestClient(app).post("/api/ask", json={"query": "có những giống cà phê nào", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "not_found"
    assert data["refused"] is True
    assert data["relationships"] == []
    assert data["source_excerpts"] == []


def test_universal_citation_alignment_filters_dangling_ids() -> None:
    """Only citations whose source_id exists in displayed source_excerpts may be returned."""
    from wikicrop_kg.web.app import create_app

    class _CiteExp:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True}

        def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
            return [{"entity_key": "caytrong:cam", "label": "CayTrong", "ten": "Cam", "cach_goi": []}]

        def get_entity_taxonomy(self, entity_keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_material_usage(self, entity_keys: list[str], **_: Any) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **_: Any) -> list[dict[str, Any]]:
            return [
                {"unit_id": "u:cam:1", "page_title": "Cam", "quotes": ["Cam bị bệnh ghẻ."], "full_text": "Cây cam thường bị bệnh ghẻ và bệnh loét."}
            ]

        def get_facts_for_entities(self, entity_keys: list[str], *, limit: int = 40) -> list[dict[str, Any]]:
            return []

    eng = _FakeEngine(
        response={
            "mode_used": "local",
            "answer": "Cam bị bệnh ghẻ.",
            "citations": [
                {"source_id": "u:cam:1", "page_title": "Cam", "quote": "Cam bị bệnh ghẻ."},
                {"source_id": "u:filtered:2", "page_title": "Lúa", "quote": "Lúa đạo ôn."},
                {"source_id": "u:filtered:3", "page_title": "Ngô", "quote": "Ngô sâu keo."},
            ],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "caytrong:cam", "label": "CayTrong", "ten": "Cam", "cach_goi": []}],
                "facts": [{"fact_id": "f:cam:1", "fact_type": "QuanSatTinhTrang", "subject_key": "caytrong:cam", "subject_name": "Cam", "trait_name": "Đặc điểm", "raw_value": "cây ăn quả có múi"}],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app = create_app(engine=eng, explorer=_CiteExp(), local_ai_backend=_OfflineSLMBackend())
    resp = TestClient(app).post("/api/ask", json={"query": "cây cam bị sâu bệnh gì", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    ex_uids = {ex["unit_id"] for ex in data["source_excerpts"]}
    assert ex_uids == {"u:cam:1"}
    assert [c["source_id"] for c in data["citations"]] == ["u:cam:1"]


def test_symptom_tokenset_fallback_matches_inverted_phrase() -> None:
    """'chùn đọt là triệu chứng bệnh gì' matches :TrieuChung 'đọt chùn lại' via token-set overlap."""
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    def _runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        if "n:TrieuChung" in cypher and "$q_tokens" in cypher:
            return [
                {"entity_key": "trieuchung:dot_chun_lai", "ten": "đọt chùn lại", "cach_goi": [], "deg": 3},
                {"entity_key": "trieuchung:unrelated", "ten": "lá xoăn vàng úa mép", "cach_goi": [], "deg": 2},
            ]
        return []

    exp = Neo4jExplorer(_FakeDriver(_runner), "99ccf254")
    hits = exp.find_inverse_concept_entities("chùn đọt là triệu chứng bệnh gì", limit=4)
    assert any(h["entity_key"] == "trieuchung:dot_chun_lai" and h["label"] == "TrieuChung" for h in hits)


def test_dual_space_folded_routing_for_unaccented_queries() -> None:
    """Auto-folded prototype space routes partial/unaccented queries without keyword whitelists or touching accented queries."""
    from wikicrop_kg.graph.semantic_router import (
        _needs_folded_space,
        classify_query_intents_semantic,
        detect_recommendation_traits_semantic,
    )

    assert _needs_folded_space("giống cây này thuoc ho nao") is True
    assert _needs_folded_space("các giống cây trồng này chiu phen") is True
    assert _needs_folded_space("giống cây này thuộc họ thực vật nào") is False
    assert _needs_folded_space("so sánh các giống cây trồng này") is False

    intents = classify_query_intents_semantic("giống cây này thuoc ho nao")
    assert "taxonomy_query" in intents

    traits_phen = detect_recommendation_traits_semantic("các giống cây trồng này chiu phen")
    assert "chong_chiu_moi_truong" in traits_phen

    traits_neutral = detect_recommendation_traits_semantic("so sánh các giống cây trồng này")
    assert traits_neutral == []


def test_accented_one_edit_typo_correction_and_guards() -> None:
    """Strict accented 1-edit typo fix restores 'đậu tươn', 'khoai lan', 'dưa hấ' without corrupting normal phrases."""
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    amap = {
        "dau tuong": "Đậu tương",
        "xoai tuong": "Xoài tượng",
        "buoi bung": "Bưởi bung",
        "khoai lang": "Khoai lang",
        "dua hau": "Dưa hấu",
    }
    assert "Đậu tương" in normalize_vietnamese_input("so sánh các giống đậu tươn", entity_accent_map=amap)
    assert "Khoai lang" in normalize_vietnamese_input("so sánh các giống khoai lan", entity_accent_map=amap)
    assert "Dưa hấu" in normalize_vietnamese_input("dưa hấ có đặc điểm gì", entity_accent_map=amap)
    assert normalize_vietnamese_input("xoài trong vườn", entity_accent_map=amap) == "xoài trong vườn"
    assert normalize_vietnamese_input("bưởi cung cấp vitamin", entity_accent_map=amap) == "bưởi cung cấp vitamin"


def test_crop_varieties_overview_ownership_guard_and_dash_dedup() -> None:
    """get_crop_varieties_overview must enforce cross-crop ownership guard and deduplicate hyphen vs en-dash values."""
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    seen_cyphers: list[str] = []

    def _runner(cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        seen_cyphers.append(cypher)
        if "total_varieties" in cypher:
            return [{"crop_key": "caytrong:dau_tuong", "crop_name": "Đậu tương", "total_varieties": 1, "all_sample_names": ["Đậu tương ĐT32"]}]
        if "pg:PhanNhomGiong" in cypher:
            return []
        if "count(DISTINCT v) AS cnt" in cypher:
            return [{"cnt": 1}]
        if "obs_cnt" in cypher:
            return [{"variety_key": "giongcay:dau_tuong_dt32", "variety_name": "Đậu tương ĐT32", "obs_cnt": 2}]
        if "DO_TINH_TRANG" in cypher:
            return [
                {"variety_key": "giongcay:dau_tuong_dt32", "trait_name": "Thời gian sinh trưởng", "raw_value": "91-98", "unit_raw": "ngày", "season": "", "scale_json": "", "unit_id": "u:1", "page_title": "ĐT32", "quote": ""},
                {"variety_key": "giongcay:dau_tuong_dt32", "trait_name": "Thời gian sinh trưởng", "raw_value": "91 – 98", "unit_raw": "ngày", "season": "", "scale_json": "", "unit_id": "u:1", "page_title": "ĐT32", "quote": ""},
                {"variety_key": "giongcay:dau_tuong_dt32", "trait_name": "Năng suất", "raw_value": "1,6-2,88", "unit_raw": "tấn/ha", "season": "", "scale_json": "", "unit_id": "u:1", "page_title": "ĐT32", "quote": ""},
                {"variety_key": "giongcay:dau_tuong_dt32", "trait_name": "Năng suất", "raw_value": "1,6 – 2,88", "unit_raw": "tấn/ha", "season": "", "scale_json": "", "unit_id": "u:1", "page_title": "ĐT32", "quote": ""},
            ]
        return []

    ov = Neo4jExplorer(_FakeDriver(_runner), "99ccf254").get_crop_varieties_overview("caytrong:dau_tuong")
    assert ov is not None
    v0 = ov["varieties"][0]
    assert v0["duration"] == "91-98 ngày"
    assert v0["yield_val"] == "1,6-2,88 tấn/ha"
    assert sum(1 for c in seen_cyphers if "NOT EXISTS { MATCH (oc:CayTrong)-[:BAO_GOM]->(v) WHERE oc <> c }" in c) == 4


def test_deterministic_typo_fix_not_reverted_by_slm_entity_guard() -> None:
    """Deterministic typo fix ('khoai lan' -> 'Khoai lang', used_slm=False) must NOT be reverted by _slm_altered_entity matching 'Lan'."""
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner
    from wikicrop_kg.web.app import create_app

    class _KhoaiExp:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True}

        def find_query_entities(self, query: str, *, limit: int = 10) -> list[dict[str, Any]]:
            if "Khoai lang" in query:
                return [{"entity_key": "caytrong:khoai_lang", "label": "CayTrong", "ten": "Khoai lang", "cach_goi": []}]
            if "lan" in query.lower():
                return [{"entity_key": "caytrong:lan", "label": "CayTrong", "ten": "Lan", "cach_goi": []}]
            return []

        def get_crop_varieties_overview(self, crop_key: str) -> dict[str, Any]:
            assert crop_key == "caytrong:khoai_lang"
            return {
                "crop_key": "caytrong:khoai_lang",
                "crop_name": "Khoai lang",
                "total_varieties": 1,
                "varieties_with_data": 1,
                "subgroups": [],
                "all_sample_names": ["Khoai lang KL03"],
                "varieties": [{"variety_key": "giongcay:khoai_lang_kl03", "variety_name": "Khoai lang KL03", "yield_val": "20 tấn/ha", "duration": "", "evidence": []}],
            }

        def get_entity_taxonomy(self, entity_keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_material_usage(self, entity_keys: list[str], **_: Any) -> list[dict[str, Any]]:
            return []

        def find_inverse_concept_entities(self, query: str, limit: int = 4) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **_: Any) -> list[dict[str, Any]]:
            return []

    eng = _FakeEngine(
        response={
            "mode_used": "local",
            "answer": "Khoai lang KL03 đạt năng suất 20 tấn/ha.",
            "citations": [],
            "refused": False,
            "context": {
                "entities": [{"entity_key": "caytrong:khoai_lang", "label": "CayTrong", "ten": "Khoai lang", "cach_goi": []}],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [],
            },
        }
    )
    app = create_app(engine=eng, explorer=_KhoaiExp(), local_ai_backend=_OfflineSLMBackend())
    app.state.local_planner = LocalQueryPlanner(None, entity_accent_map={"khoai lang": "Khoai lang"})
    resp = TestClient(app).post("/api/ask", json={"query": "so sánh các giống khoai lan", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "answered"
    assert "Khoai lang" in data["normalized_query"]
    assert data["primary_entity_key"] == "caytrong:khoai_lang"
    assert all(e["entity_key"] != "caytrong:lan" for e in data["entities"])


def test_document_passage_rejects_path_traversal() -> None:
    """Path traversal attempts on /api/document/passage/ must be rejected without leaking files or passages."""
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    app = create_app(
        engine=_FakeEngine(),
        explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"),
        local_ai_backend=_OfflineSLMBackend(),
    )
    client = TestClient(app)

    assert client.get("/api/document/passage/page:10:0001").status_code == 200

    for payload in (
        "../../.env",
        "%2e%2e%2f%2e%2e%2f.env",
        "..%2F..%2F.env",
        "..%5C..%5C.env",
        "page:10:..%2F.env",
    ):
        resp = client.get(f"/api/document/passage/{payload}")
        assert resp.status_code in {400, 404, 422}, f"Unexpected status {resp.status_code} for {payload!r}"
        assert "application/json" in resp.headers.get("content-type", "").lower()
        assert "clean_text" not in resp.text
        assert "NEO4J" not in resp.text


def test_web_xss_payload_escaping_and_safe_url_contract() -> None:
    """Web UI static JS and API responses must avoid HTML reflection and enforce escaping / safe URL checks."""
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    app = create_app(
        engine=_FakeEngine(
            {
                "mode_used": "local",
                "answer": "Lúa ST25 <img src=x onerror=alert(1)> javascript:alert(1)",
                "citations": [],
                "refused": False,
                "context": {
                    "entities": [{"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []}],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }
        ),
        explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "99ccf254"),
        local_ai_backend=_OfflineSLMBackend(),
    )
    client = TestClient(app)

    r_idx = client.get("/?q=<script>alert(1)</script>")
    assert r_idx.status_code == 200
    assert "<script>alert(1)</script>" not in r_idx.text

    r_bad_passage = client.get("/api/document/passage/<script>alert(1)</script>")
    assert r_bad_passage.status_code in {400, 404, 422}
    assert "text/html" not in r_bad_passage.headers.get("content-type", "").lower()

    r_ask = client.post(
        "/api/ask",
        json={"query": "Lúa ST25 <script>alert(1)</script> javascript:alert(1)", "use_local_ai": False},
    )
    assert r_ask.status_code == 200
    assert "application/json" in r_ask.headers.get("content-type", "").lower()

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    js_src = r_js.text
    assert any(tok in js_src for tok in ("&amp;", "&lt;", "textContent", "createTextNode"))
    assert any(tok in js_src for tok in ("javascript:", "http:", "https:", "https?:", "safeUrl", "sanitizeUrl"))
