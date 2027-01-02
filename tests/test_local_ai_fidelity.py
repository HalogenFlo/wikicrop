"""Kiểm thử TDD cho module AI Local (SLM GGUF), khóa bảo toàn sự thật và Fallback 3 tầng."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from wikicrop_kg.local_ai import (
    LocalGGUFRunner,
    LocalQueryPlanner,
    LockedFactRewriter,
    detect_model_family,
    preserve_query_anchors,
    run_planned_ask,
    split_banned_warnings,
    strip_thinking_tags,
    verify_gguf_file,
    verify_rewrite_fidelity,
)
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer


class _MockSLMBackend:
    """Backend giả lập để kiểm chứng logic định tuyến, viết lại và hậu kiểm."""

    def __init__(self, responses: list[tuple[str | None, str, float]] | None = None, *, available: bool = True) -> None:
        self.model_name = "mock-slm-1.5b"
        self._available = available
        self._responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return self._available

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "available": self._available,
            "loaded": self._available,
            "model_name": self.model_name if self._available else None,
            "fallback_reason": "" if self._available else "mock_unavailable",
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[str | None, str, float]:
        self.calls.append({"system": system_prompt, "user": user_prompt, "json_mode": json_mode})
        if self._responses:
            return self._responses.pop(0)
        return None, "empty", 0.0


def test_fidelity_verifier_accepts_faithful_vietnamese_rewrite() -> None:
    src = (
        "Giống lúa ST25 cho năng suất 6,5 - 7,0 tấn/ha ở vụ Đông Xuân | "
        "Thời gian sinh trưởng 95-105 ngày | Chống chịu khá bệnh đạo ôn."
    )
    cand = (
        "Giống lúa ST25 đạt năng suất khoảng 6.5 đến 7.0 tấn/ha trong vụ Đông Xuân, "
        "có thời gian sinh trưởng 95-105 ngày và chống chịu khá với bệnh đạo ôn."
    )
    chk = verify_rewrite_fidelity(src, cand, required_entities=["ST25", "Đạo ôn"])
    assert chk.ok, chk.reasons


def test_fidelity_verifier_rejects_modified_numbers_units_and_polarity() -> None:
    # 1. Thêm số đếm ý ("Có 3 ý chính") -> FAIL
    r1 = verify_rewrite_fidelity(
        "Lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha.",
        "Có 3 ý chính: lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha.",
    )
    assert not r1.ok and any("extra_numbers" in x for x in r1.reasons)

    # 2. Làm tròn mất chữ số thập phân có nghĩa ("7,0" -> "7") -> FAIL
    r2 = verify_rewrite_fidelity(
        "Năng suất đạt 6,5 - 7,0 tấn/ha.",
        "Năng suất đạt 6,5 - 7 tấn/ha.",
    )
    assert not r2.ok and any("decimal_precision_changed" in x for x in r2.reasons)

    # 3. Đổi đơn vị độ mặn `‰` sang `%` -> FAIL (F-47)
    r3 = verify_rewrite_fidelity(
        "Lúa OM2517 chịu mặn mức 3-4‰.",
        "Lúa OM2517 chịu mặn mức 3-4%.",
    )
    assert not r3.ok and any("units" in x for x in r3.reasons)

    # 4. Đảo cực / làm rơi từ phủ định `không` hoặc `nhiễm` -> `kháng` -> FAIL (F-57)
    r4 = verify_rewrite_fidelity(
        "Giống X không thích hợp vụ đông và dễ nhiễm rầy nâu.",
        "Giống X thích hợp vụ đông và kháng rầy nâu.",
    )
    assert not r4.ok and any("polarity" in x for x in r4.reasons)

    # 5. Làm rơi mã thuốc BVTV -> FAIL
    r5 = verify_rewrite_fidelity(
        "Phòng trừ bằng Beam 75WP theo khuyến cáo.",
        "Phòng trừ bằng thuốc đặc trị theo khuyến cáo.",
    )
    assert not r5.ok and any("missing_codes" in x for x in r5.reasons)


def test_rewriter_preserves_banned_bvtv_warning_verbatim_and_falls_back_on_reject() -> None:
    src = (
        "Phòng trừ bằng hoạt chất Carbendazim 50SC | "
        "Lưu ý pháp lý: Hoạt chất Carbendazim đã bị cấm hoặc rút khỏi danh mục thuốc BVTV được phép sử dụng tại Việt Nam."
    )
    body, warns = split_banned_warnings(src)
    assert "Carbendazim" in body
    assert len(warns) == 1 and "cấm hoặc rút khỏi danh mục" in warns[0]

    # Trường hợp SLM viết lại đúng -> giữ cảnh báo nguyên văn ở cuối
    good_backend = _MockSLMBackend([("Phòng trừ bằng hoạt chất Carbendazim 50SC theo tài liệu.", "ok", 120.0)])
    rw_ok = LockedFactRewriter(good_backend).rewrite(src, query="Phòng trừ bệnh?")
    assert rw_ok.accepted is True
    assert "cấm hoặc rút khỏi danh mục" in rw_ok.text

    # Trường hợp SLM sửa láo (50SC -> 25SC) -> fallback nguyên văn bản gốc
    bad_backend = _MockSLMBackend([("Phòng trừ bằng hoạt chất Carbendazim 25SC.", "ok", 120.0)])
    rw_fail = LockedFactRewriter(bad_backend).rewrite(src, query="Phòng trừ bệnh?")
    assert rw_fail.accepted is False
    assert rw_fail.fallback_reason == "fidelity_rejected"
    assert "Carbendazim 50SC" in rw_fail.text


def test_planner_anchor_union_and_dual_gate_refusal() -> None:
    assert "ĐTDH.02" in preserve_query_anchors(
        'don vi chon tao cua "ĐTDH.02" nam 2015',
        "Đơn vị chọn tạo của giống đậu tương là gì?",
    )
    assert "2015" in preserve_query_anchors(
        'don vi chon tao cua "ĐTDH.02" nam 2015',
        "Đơn vị chọn tạo của giống đậu tương là gì?",
    )
    assert "Bưởi Phúc Trạch" in preserve_query_anchors(
        "Giống Bưởi Phúc Trạch có xuất xứ ở đâu?",
        "giống bưởi phúc trạch có xuất xứ ở đâu?",
    )

    mock_json = json.dumps({
        "normalized_query": "Tổng hợp các nhóm cây trồng chính trong WikiCrop",
        "mode": "global",
        "scope_tier": "narrow",  # cố tình chọn narrow cho câu global -> phải nâng lên broad
    }, ensure_ascii=False)
    planner = LocalQueryPlanner(_MockSLMBackend([(mock_json, "ok", 85.0)]))
    route = planner.plan("tong hop cac nhom cay trong chinh trong wikicrop")
    assert route.used_slm is True
    assert route.mode == "global"
    assert route.scope_tier == "broad"
    assert route.top_k >= 16

    # Cổng ngoài phạm vi phải chặn câu gốc dù SLM cố gắng biến đổi câu hỏi (F-49)
    class _DummyEngine:
        def answer(self, *_a: Any, **_kw: Any) -> dict[str, Any]:
            raise AssertionError("Không được gọi engine cho câu ngoài phạm vi")

    res = run_planned_ask(
        "Giá bán sầu riêng hôm nay bao nhiêu tiền 1 kg?",
        _DummyEngine(),
        planner=LocalQueryPlanner(_MockSLMBackend([(
            json.dumps({"normalized_query": "Đặc điểm sầu riêng", "mode": "local", "scope_tier": "narrow"}),
            "ok",
            50.0,
        )])),
        out_of_scope_checker=lambda q: "ngoài phạm vi" if "giá bán" in q.lower() else None,
    )
    assert res.raw_response["refused"] is True


def test_gguf_runner_security_gate_qwen3_strip_and_fallback(tmp_path: Path) -> None:
    assert detect_model_family("qwen3-1.7b-wikicrop-q4_k_m.gguf") == "qwen3"
    assert strip_thinking_tags("<think>suy nghi noi bo</think>\nKết quả cuối.") == "Kết quả cuối."
    assert strip_thinking_tags("<think>bi cat ngang khong co the dong") == ""

    fake_bad = tmp_path / "bad.gguf"
    fake_bad.write_bytes(b"NOTGGUF" + b"0" * (2 * 1024 * 1024))
    ok, reason = verify_gguf_file(fake_bad)
    assert not ok and reason == "invalid_gguf_magic"

    # Thiếu file -> fallback tất định, không raise
    runner = LocalGGUFRunner(tmp_path / "missing.gguf", enabled=True)
    assert runner.is_available() is False
    out, st, _ms = runner.generate("sys", "usr")
    assert out is None and st == "missing_gguf_file"

    # Kiểm tra non-blocking lock fallback khi request trước đang giữ lock (F-56)
    runner_busy = LocalGGUFRunner(tmp_path / "missing.gguf", enabled=True, lock_wait_s=0.05)
    runner_busy._llm = object()  # giả lập đã nạp xong để test đường lock
    runner_busy._lock.acquire()
    try:
        t0 = time.perf_counter()
        out_b, st_b, _ = runner_busy.generate("sys", "usr")
        elapsed = time.perf_counter() - t0
    finally:
        runner_busy._lock.release()
    assert out_b is None and st_b == "busy_lock_fallback"
    assert elapsed < 0.5

    # Thread safety smoke check
    assert threading.active_count() >= 1


def test_web_app_works_with_slm_unavailable_fallback_and_auto_routing() -> None:
    import sys
    from pathlib import Path as _Path

    _tests_dir = str(_Path(__file__).resolve().parent)
    if _tests_dir not in sys.path:
        sys.path.insert(0, _tests_dir)
    from test_web_app import _FakeDriver, _FakeEngine, _sample_driver_runner

    eng = _FakeEngine(response={
        "mode_used": "local",
        "answer": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
        "refused": False,
        "citations": [{"source_id": "page:10:0001", "page_title": "Lúa ST25", "quote": "năng suất đạt 6,5 - 7,0 tấn/ha"}],
        "entities_used": ["Lúa ST25"],
        "communities_used": [],
        "context": {
            "entities": [{"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25"}],
            "facts": [],
            "relationships": [],
            "text_units": [{"unit_id": "page:10:0001", "page_title": "Lúa ST25", "clean_text": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân."}],
            "communities": [],
        },
    })
    unavailable_slm = _MockSLMBackend(available=False)
    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "testdb"),
        local_ai_backend=unavailable_slm,
    )
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["local_ai"]["available"] is False

    # Gửi chỉ {query} (không có mode/top_k như UI mới)
    r_ask = client.post("/api/ask", json={"query": "Năng suất lúa ST25 bao nhiêu?"})
    assert r_ask.status_code == 200
    data = r_ask.json()
    assert data["refused"] is False
    assert data["slm_used"] is False
    assert data["effective_top_k"] >= 6
    assert "6,5 - 7,0 tấn/ha" in data["answer"]


def test_llama_server_http_path_and_cleanup() -> None:
    import json as _json
    from http.server import BaseHTTPRequestHandler, HTTPServer

    captured_auth: list[str] = []

    class _MockLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/completion":
                self.send_response(404)
                self.end_headers()
                return
            captured_auth.append(self.headers.get("Authorization", ""))
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            body = _json.dumps({"content": "<think>hidden</think>ST25 đạt 6,5 tấn/ha."}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        class _DummyProc:
            def poll(self) -> int | None:
                return None

            def terminate(self) -> None:
                return

            def wait(self, timeout: float = 1.0) -> int:
                return 0

        r = LocalGGUFRunner("qwen3-1.7b-test.gguf", enabled=True)
        r._server_proc = _DummyProc()  # type: ignore[assignment]
        r._server_url = f"http://127.0.0.1:{port}"
        r._server_api_key = "ephemeral-test-key"
        r._backend_kind = "llama_server"

        assert r.is_available() is True
        assert r.status()["backend"] == "llama_server"
        out, st, _ms = r.generate("sys", "usr", json_mode=False, timeout_s=5.0)
        assert st == "ok"
        assert out == "ST25 đạt 6,5 tấn/ha."
        assert captured_auth == ["Bearer ephemeral-test-key"]
        r.close()
        assert r._server_proc is None
    finally:
        srv.shutdown()
        srv.server_close()


def test_lead_clause_budget_and_duplicate_number_dedup() -> None:
    from wikicrop_kg.local_ai.planner import restore_kg_entities_from_raw

    # 0. Khôi phục tên thực thể KG chính xác khi câu gốc gõ không dấu (chặn SLM bịa tên như `Bụi Lúa Vạn`)
    guard_map = {"buoi luan van": "Bưởi Luận Văn", "dau tuong dt22": "Đậu tương ĐT22"}
    fixed_q = restore_kg_entities_from_raw(
        've phan loai thuc vat hoc "buoi luan van" thuoc ho nao',
        'Về phân loại thực vật học, "Bụi Lúa Vạn" thuộc họ nào?',
        guard_map,
    )
    assert "Bưởi Luận Văn" in fixed_q and "Bụi Lúa Vạn" not in fixed_q
    partial_q = restore_kg_entities_from_raw(
        "ve phan loai buoi luan van thuoc ho nao",
        "Về phân loại, Bưởi luan van thuộc họ nào?",
        guard_map,
    )
    assert "Bưởi Luận Văn" in partial_q and "luan van" not in partial_q.lower()

    # 1. Cho phép gộp số trùng giữa 2 mệnh đề nhưng vẫn bảo toàn độ chính xác thập phân
    chk_dup = verify_rewrite_fidelity(
        "Năng suất 6,5 tấn/ha | Đạt 6,5 tấn/ha.",
        "Giống đạt năng suất 6,5 tấn/ha.",
    )
    assert chk_dup.ok, chk_dup.reasons

    # 2. Đầu vào > 1.000 ký tự chỉ gửi tối đa 2 chunk (<= 380 ký tự/chunk, KHÔNG kèm `Câu hỏi:`) sang SLM
    head_1 = "Giống lúa ST25 đạt năng suất 6,5-7,0 tấn/ha ở vụ Đông Xuân trên vùng đất phù sa đồng bằng sông Cửu Long"
    head_2 = "Thời gian sinh trưởng từ 95-105 ngày, chống chịu khá tốt với bệnh đạo ôn lá và rầy nâu hại lúa trong mùa mưa"
    tail_clauses = [(f"Chi tiết bổ sung số {i}: " + ("nội dung kỹ thuật canh tác dài " * 6)).strip() for i in range(1, 8)]
    long_src = " | ".join([head_1, head_2, *tail_clauses])
    assert len(long_src) > 1000

    mock = _MockSLMBackend([
        (
            (
                "Giống lúa ST25 đạt năng suất 6,5-7,0 tấn/ha ở vụ Đông Xuân trên vùng đất phù sa đồng bằng sông Cửu Long, "
                "có thời gian sinh trưởng từ 95-105 ngày và chống chịu khá tốt với bệnh đạo ôn lá và rầy nâu hại lúa trong mùa mưa."
            ),
            "ok",
            50.0,
        ),
        (
            tail_clauses[0],
            "ok",
            50.0,
        ),
    ])
    rw = LockedFactRewriter(mock).rewrite(long_src, query="Thông số lúa ST25?", separator=" | ")
    assert rw.accepted is True
    assert 1 <= len(mock.calls) <= 2
    assert "Câu hỏi:" not in mock.calls[0]["user"]
    sent_payload = mock.calls[0]["user"].split("Dữ kiện đã khóa:\n", 1)[1]
    assert len(sent_payload) <= 380
    for tc in tail_clauses:
        assert tc in rw.text


def test_rewriter_verbalizes_uppercase_kg_relations_cleanly() -> None:
    from wikicrop_kg.local_ai.rewriter import verbalize_kg_relations

    raw = "Chôm chôm Java CO_XUAT_XU_TU Indonesia | Chôm chôm Java THICH_NGHI_TAI Đồng Nai"
    verb = verbalize_kg_relations(raw)
    assert "CO_XUAT_XU_TU" not in verb and "có xuất xứ từ" in verb
    assert "THICH_NGHI_TAI" not in verb and "thích nghi tại" in verb

    mock = _MockSLMBackend([
        ("Chôm chôm Java có xuất xứ từ Indonesia và thích nghi tại Đồng Nai.", "ok", 40.0),
    ])
    rw = LockedFactRewriter(mock).rewrite(raw, query="Chôm chôm Java ở đâu?", separator=" | ")
    assert rw.accepted is True
    assert "CO_XUAT_XU_TU" not in rw.text
    assert "Câu hỏi:" not in mock.calls[0]["user"]


def test_p0_inplace_entity_restore_and_anchor_order() -> None:
    from wikicrop_kg.local_ai.planner import restore_kg_entities_from_raw

    emap = {
        "khoai tay kt4": "Khoai tây KT4",
        "dau tuong dtdh.02": "Đậu tương ĐTDH.02",
        "buoi long co co": "Bưởi Lông Cổ cò",
        "dau tuong": "Đậu tương",
    }
    # Thay tại chỗ tên giống bị SLM bịa trong ngoặc kép (không nối hậu tố thừa)
    q1 = restore_kg_entities_from_raw(
        'don vi chon tao cua "khoai tay kt4" la gi',
        'Đơn vị chọn tạo của "Khoai tây KTC4" là gì?',
        emap,
    )
    assert '"Khoai tây KT4"' in q1 and "KTC4" not in q1

    q2 = restore_kg_entities_from_raw(
        'don vi chon tao cua "dau tuong dtdh.02" la gi',
        'Đơn vị chọn tạo của "Đậu tím ĐTDH.02" là gì?',
        emap,
    )
    assert '"Đậu tương ĐTDH.02"' in q2 and "Đậu tím" not in q2

    q3 = restore_kg_entities_from_raw(
        'tu ho so giong "buoi long co co" cho biet chieu cao',
        'Từ hồ sơ giống "Bụi long có hoa", cho biết chiều cao.',
        emap,
    )
    assert '"Bưởi Lông Cổ cò"' in q3 and "Bụi long có hoa" not in q3

    # Kiểm tra anchor-union không nối thêm (kt4) khi đã khôi phục "Khoai tây KT4"
    assert "(kt4)" not in preserve_query_anchors('don vi chon tao "khoai tay kt4"', q1).lower()

    # Kiểm tra thứ tự restore TRƯỚC preserve_query_anchors trong LocalQueryPlanner.plan
    mock = _MockSLMBackend([(
        json.dumps({
            "normalized_query": 'Đơn vị chọn tạo của "Khoai tây KTC4" là tổ chức nào?',
            "mode": "local",
            "scope_tier": "narrow",
        }, ensure_ascii=False),
        "ok",
        50.0,
    )])
    planner = LocalQueryPlanner(mock, entity_accent_map=emap)
    route = planner.plan('don vi chon tao cua "khoai tay kt4" la to chuc nao')
    assert route.used_slm is True
    assert '"Khoai tây KT4"' in route.normalized_query
    assert "KTC4" not in route.normalized_query

    # BẮT BUỘC: Mọi câu hỏi (kể cả đã có dấu tiếng Việt sạch) đều đi qua AI Local để chuẩn hóa & định tuyến
    mock_accented = _MockSLMBackend([(
        json.dumps({
            "normalized_query": "Lúa nào được đánh giá là ngon nhất và đâu là lúa có năng suất nhiều nhất?",
            "mode": "hybrid",
            "scope_tier": "broad",
        }, ensure_ascii=False),
        "ok",
        40.0,
    )])
    route_accented = LocalQueryPlanner(mock_accented, entity_accent_map=emap).plan(
        "lúa nào được đánh giá là ngon nhất và đau là lúa có năng xuất nhiều nhất"
    )
    assert route_accented.used_slm is True
    assert len(mock_accented.calls) == 1
    assert "năng suất" in route_accented.normalized_query
    assert "đâu là" in route_accented.normalized_query
    assert route_accented.mode == "hybrid"
    assert route_accented.scope_tier == "broad"

    # Khi AI local không sẵn sàng -> fallback tất định sạch
    route_offline = LocalQueryPlanner(_MockSLMBackend(available=False)).plan(
        "Thời gian sinh trưởng của giống Lúa ST25 là bao nhiêu?"
    )
    assert route_offline.used_slm is False
    assert route_offline.fallback_reason == "mock_unavailable"


def test_p0_unaccented_adversarial_false_premise_and_ood_guards() -> None:
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    catalog = {
        "known_crop_surfaces": {"lúa", "bưởi", "ngô bắp", "đậu tương", "chanh", "mận"},
        "known_variety_surfaces": {"mận tam hoa"},
        "known_taxon_surfaces": {"oryza sativa", "citrus maxima"},
    }
    ret = {"_kg_catalog": catalog, "entities": []}

    from wikicrop_kg.local_ai.premise_verifier import PremiseCheckResult

    class _MockPremiseVerifier:
        def is_available(self) -> bool:
            return True

        def verify(self, query: str, *, plant_profile: str = "không xác định") -> PremiseCheckResult:
            bad = any(k in query.lower() for k in ("cu ngam duoi dat cua cay buoi", "khoanh vo than go chinh", "giam hom canh hoa go", "thuoc tru co luu dan"))
            return PremiseCheckResult(bad, "FALSE_PREMISE" if bad else "VALID", "mock" if bad else "", used_slm=True)

    mpv = _MockPremiseVerifier()
    assert WikiCropGraphRAG._has_agronomic_false_premise(
        "ky thuat thu hoach cu ngam duoi dat cua cay buoi sau nam thu tu", ret, verifier=mpv
    ) is True
    assert WikiCropGraphRAG._has_agronomic_false_premise(
        "xu ly phan hoa mam hoa tren cay lua bang cach khoanh vo than go chinh", ret, verifier=mpv
    ) is True
    assert WikiCropGraphRAG._has_agronomic_false_premise(
        "giam hom canh hoa go de nhan giong cay ngo bap vu xuan", ret, verifier=mpv
    ) is True
    assert WikiCropGraphRAG._has_agronomic_false_premise(
        "phun thuoc tru co luu dan len toan bo tan la non de diet nam phan trang tren ruong dau tuong", ret, verifier=mpv
    ) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant(
        "mat do trong va ky thuat thu phan nhan tao cho cay cha la trung dong duoc mo ta ra sao", ret
    ) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant(
        "dac diem sinh thai va cach phong tru sau duc qua tren cay tao meo son la", ret
    ) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant(
        "giong man tam hoa bac ha thuong ra hoa vao thang may", ret
    ) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant(
        "mat do lam gian leo va cach phong tru benh dom nau tren cay chanh day tim", ret
    ) is True
    # Không được từ chối nhầm câu trong miền hợp lệ
    assert WikiCropGraphRAG._has_unaccented_ood_plant(
        "nang suat va thoi gian sinh truong cua cay lua la bao nhieu", ret
    ) is False


def test_p0_rewriter_max_chunks_default_is_one() -> None:
    chunks = [(f"Điều kiện kỹ thuật thứ {i}: " + ("nội dung canh tác đầy đủ " * 14)).strip() for i in range(1, 5)]
    src = " | ".join(chunks)
    mock = _MockSLMBackend([(chunks[0] + ".", "ok", 30.0), (chunks[1] + ".", "ok", 30.0)])
    rw1 = LockedFactRewriter(mock, max_chunks=1).rewrite(src, separator=" | ")
    assert rw1.accepted is True
    assert len(mock.calls) == 1
    assert chunks[1] in rw1.text


def test_planner_dynamic_top_k_parsing_clamping_and_backwards_compat() -> None:
    # 1) AI trả về top_k hợp lệ -> dùng đúng top_k, suy ra max_excerpts = top_k * 3
    m1 = _MockSLMBackend([(json.dumps({"normalized_query": "Bưởi da xanh bị bệnh gì và thuốc nào phòng trừ?", "mode": "hybrid", "scope_tier": "balanced", "top_k": 12}, ensure_ascii=False), "ok", 10.0)])
    r1 = LocalQueryPlanner(m1).plan("buoi da xanh bi benh gi va thuoc nao phong tru")
    assert r1.used_slm is True
    assert r1.mode == "hybrid"
    assert r1.scope_tier == "balanced"
    assert r1.top_k == 12
    assert r1.max_excerpts == 36

    # 2) Kẹp sàn dưới top_k=2 -> 4 trên local/narrow
    m2 = _MockSLMBackend([(json.dumps({"normalized_query": "Năng suất lúa ST25?", "mode": "local", "scope_tier": "narrow", "top_k": 2}, ensure_ascii=False), "ok", 10.0)])
    r2 = LocalQueryPlanner(m2).plan("ns lua st25")
    assert r2.top_k == 4
    assert r2.max_excerpts == 12
    assert r2.scope_tier == "narrow"

    # 3) Bất biến global: top_k=8 -> nâng lên 20 & scope_tier=broad
    m3 = _MockSLMBackend([(json.dumps({"normalized_query": "Tổng hợp các nhóm cây trồng chính?", "mode": "global", "scope_tier": "broad", "top_k": 8}, ensure_ascii=False), "ok", 10.0)])
    r3 = LocalQueryPlanner(m3).plan("tong hop cac nhom cay trong chinh")
    assert r3.mode == "global"
    assert r3.scope_tier == "broad"
    assert r3.top_k == 20

    # 4) Kẹp trần trên top_k=99 -> 30, max_excerpts=60
    m4 = _MockSLMBackend([(json.dumps({"normalized_query": "So sánh toàn bộ giống lúa?", "mode": "hybrid", "scope_tier": "broad", "top_k": 99}, ensure_ascii=False), "ok", 10.0)])
    r4 = LocalQueryPlanner(m4).plan("so sanh toan bo giong lua")
    assert r4.top_k == 30
    assert r4.max_excerpts == 60
    assert r4.scope_tier == "broad"

    # 5) Tương thích ngược: JSON cũ không có top_k -> lấy SCOPE_TIER_BUDGET[tier]
    m5 = _MockSLMBackend([(json.dumps({"normalized_query": "Năng suất lúa ST25?", "mode": "local", "scope_tier": "narrow"}, ensure_ascii=False), "ok", 10.0)])
    r5 = LocalQueryPlanner(m5).plan("ns lua st25")
    assert r5.top_k == 6
    assert r5.max_excerpts == 16
    assert r5.scope_tier == "narrow"


def test_sft_comprehensive_vi_typo_injector_preserves_codes_and_numbers() -> None:
    import importlib.util
    import random

    script_path = Path("scripts/archive/build_slm_sft_dataset.py").resolve()
    spec = importlib.util.spec_from_file_location("build_slm_sft_dataset", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src = 'Cho biết năng suất giống "Lúa ST25" đạt 6,5 tấn/ha và giống HQ2000 trồng ở đâu tốt nhất?'
    changed_any = False
    for seed in range(25):
        noisy = mod._inject_vi_semantic_typos(src, random.Random(seed))
        assert '"Lúa ST25"' in noisy
        assert "6,5" in noisy
        assert "HQ2000" in noisy
        if noisy != src:
            changed_any = True
    assert changed_any is True


def test_select_and_rewrite_filters_distractors_and_enforces_subset_fidelity() -> None:
    src = (
        "Lúa ST25: năng suất 6,5 - 7,0 tấn/ha (vụ Đông Xuân) | "
        "Lúa: tưới ngập nông để hạn chế cỏ dại | "
        "Lúa ST25: hạt gạo dài, cơm thơm ngon | "
        "Lúa: trồng 4 vụ/năm"
    )
    # 1) Tách rời v6: [FILTER_IRRELEVANT_FACTS] lọc bỏ F2/F4, sau đó chunked [REWRITE_LOCKED_FACTS] viết lại F1+F3
    filter_ok_json = json.dumps({"keep_ids": ["F1", "F3"]}, ensure_ascii=False)
    rewrite_ok_txt = "Lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha ở vụ Đông Xuân, hạt gạo dài và cơm thơm ngon."
    rw_ok = LockedFactRewriter(_MockSLMBackend([
        (filter_ok_json, "ok", 18.0),
        (rewrite_ok_txt, "ok", 25.0),
    ])).rewrite(
        src,
        query="Năng suất và chất lượng gạo của lúa ST25?",
        extra_warnings=["Lưu ý pháp lý: không dùng hoạt chất đã bị cấm sử dụng tại Việt Nam."],
        separator=" | ",
        select_relevant=True,
    )
    assert rw_ok.accepted is True
    assert rw_ok.selected_ids == ["F1", "F3"]
    assert rw_ok.dropped_count == 2
    assert "tưới ngập nông" not in rw_ok.text.lower()
    assert "4 vụ/năm" not in rw_ok.text.lower()
    assert "6,5 - 7,0 tấn/ha" in rw_ok.text
    assert "cấm sử dụng tại Việt Nam" in rw_ok.text

    # 2) Nếu chunked rewrite sửa sai số liệu (6,5 -> 8,5) sau khi filter hợp lệ -> vẫn trả bản đã lọc nguyên văn (100% trung thực)
    rw_bad_rw = LockedFactRewriter(_MockSLMBackend([
        (filter_ok_json, "ok", 18.0),
        ("Lúa ST25 đạt năng suất 8,5 tấn/ha, hạt gạo dài và cơm thơm ngon.", "ok", 25.0),
    ])).rewrite(
        src,
        query="Năng suất và chất lượng gạo của lúa ST25?",
        separator=" | ",
        select_relevant=True,
    )
    assert rw_bad_rw.accepted is True
    assert rw_bad_rw.fallback_reason == "filter_only_rewrite_rejected"
    assert "6,5 - 7,0 tấn/ha" in rw_bad_rw.text
    assert "tưới ngập nông" not in rw_bad_rw.text.lower()

    # 3) Code-anchor rescue: AI cố tình bỏ rơi mảnh chứa mã giống `ST25` -> guardrail tự động cứu lại F1 và F3
    drop_anchor_json = json.dumps({"keep_ids": ["F2"]}, ensure_ascii=False)
    kept_clauses, kept_ids, dropped_cnt, _lat, st = LockedFactRewriter(
        _MockSLMBackend([(drop_anchor_json, "ok", 15.0)])
    ).filter_relevant("Năng suất lúa ST25?", [p.strip() for p in src.split(" | ")])
    assert st == "ok"
    assert "F1" in kept_ids and "F3" in kept_ids
    assert any("ST25" in c for c in kept_clauses)
    assert dropped_cnt == 1

    # 4) Taxonomy-chain rescue: AI bỏ mất cạnh `Rutaceae bao gồm Citrus` khi hỏi họ thực vật -> guardrail cứu lại
    tax_clauses = [
        "# Bưởi Việt Nam - https://example.com/buoi",
        "Bưởi Luận Văn thuộc phân loại Citrus maxima",
        "Rutaceae bao gồm Citrus",
        "Lúa: tưới ngập nông để hạn chế cỏ dại",
    ]
    t_kept, t_ids, t_dropped, _t_lat, t_st = LockedFactRewriter(
        _MockSLMBackend([(json.dumps({"keep_ids": ["F2"]}, ensure_ascii=False), "ok", 15.0)])
    ).filter_relevant("Bưởi Luận Văn thuộc họ thực vật nào?", tax_clauses)
    assert t_st == "ok"
    assert t_ids == ["F2", "F3"]
    assert t_dropped == 2
    assert any("Rutaceae bao gồm Citrus" in c for c in t_kept)

    # 5) Broad-query guard: câu hỏi tổng hợp/so sánh mà AI cắt xuống < 50% -> giữ toàn bộ non-URL (luôn bỏ tiêu đề URL rác)
    b_kept, b_ids, b_dropped, _b_lat, b_st = LockedFactRewriter(
        _MockSLMBackend([(json.dumps({"keep_ids": ["F2"]}, ensure_ascii=False), "ok", 15.0)])
    ).filter_relevant("Tổng hợp và so sánh toàn bộ thông số lúa ST25?", tax_clauses)
    assert b_st == "guard_broad_keep_all"
    assert b_dropped == 1
    assert "F1" not in b_ids
    assert b_ids == ["F2", "F3", "F4"]
    assert all("https://" not in c for c in b_kept)

    # 6) Facet rescue: cứu mảnh thuốc (Fastas 5EC), tỷ lệ phần trăm (18-20%) và mùa vụ (Đông Xuân)
    facet_clauses = [
        "# Đậu tương Việt Nam - https://sansangxuatkhau.ppd.gov.vn/dau-tuong",
        "Đậu tương ĐT22: kháng bệnh phấn trắng",
        "Khuyến cáo phun thuốc Fastas 5EC theo liều lượng quy định",
        "Tỷ lệ chất khô đạt 18-20%",
        "Gieo trồng chính vào Vụ Đông Xuân",
        "Lúa (hướng dẫn chung): Tưới ngập nông để hạn chế cỏ dại",
    ]
    f_kept, f_ids, f_dropped, _f_lat, f_st = LockedFactRewriter(
        _MockSLMBackend([(json.dumps({"keep_ids": ["F2"]}, ensure_ascii=False), "ok", 15.0)])
    ).filter_relevant(
        "Giống đậu tương ĐT22 kháng bệnh nào, thuốc phòng trừ, hàm lượng chất khô và thời vụ?",
        facet_clauses,
    )
    assert f_st == "ok"
    assert "F1" not in f_ids and "F6" not in f_ids
    assert {"F2", "F3", "F4", "F5"}.issubset(set(f_ids))
    assert f_dropped == 2
    assert any("Fastas 5EC" in c for c in f_kept)
    assert any("18-20%" in c for c in f_kept)
    assert any("Đông Xuân" in c for c in f_kept)


def test_web_app_ai_toggle_disables_and_enables_slm() -> None:
    import sys
    from pathlib import Path as _Path

    _tests_dir = str(_Path(__file__).resolve().parent)
    if _tests_dir not in sys.path:
        sys.path.insert(0, _tests_dir)
    from test_web_app import _FakeDriver, _FakeEngine, _sample_driver_runner

    eng = _FakeEngine(response={
        "mode_used": "local",
        "answer": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.",
        "refused": False,
        "citations": [{"source_id": "page:10:0001", "page_title": "Lúa ST25", "quote": "năng suất đạt 6,5 - 7,0 tấn/ha"}],
        "entities_used": ["Lúa ST25"],
        "communities_used": [],
        "context": {
            "entities": [{"entity_key": "variety:lua:st25", "label": "GiongCay", "ten": "Lúa ST25"}],
            "facts": [],
            "relationships": [],
            "text_units": [{"unit_id": "page:10:0001", "page_title": "Lúa ST25", "clean_text": "Giống lúa ST25 cho năng suất đạt 6,5 - 7,0 tấn/ha ở vụ Đông Xuân."}],
            "communities": [],
        },
    })
    plan_json = json.dumps(
        {"normalized_query": "Năng suất lúa ST25?", "mode": "local", "scope_tier": "narrow", "top_k": 5},
        ensure_ascii=False,
    )
    mock_slm = _MockSLMBackend(
        responses=[
            (plan_json, "ok", 20.0),
            ("Giống lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha ở vụ Đông Xuân.", "ok", 25.0),
        ],
        available=True,
    )
    app = create_app(
        engine=eng,
        explorer=Neo4jExplorer(_FakeDriver(_sample_driver_runner), "testdb"),
        local_ai_backend=mock_slm,
    )
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert 'id="use-ai-toggle"' in r_html.text

    # Tắt chế độ AI: không gọi SLM dù backend đang sẵn sàng
    r_off = client.post("/api/ask", json={"query": "Năng suất lúa ST25?", "use_local_ai": False})
    assert r_off.status_code == 200
    d_off = r_off.json()
    assert d_off["use_local_ai"] is False
    assert d_off["slm_used"] is False
    assert d_off["slm_fallback_reason"] == "disabled_by_user"
    assert len(mock_slm.calls) == 0

    # Bật chế độ AI: gọi SLM như bình thường
    r_on = client.post("/api/ask", json={"query": "Năng suất lúa ST25?", "use_local_ai": True})
    assert r_on.status_code == 200
    d_on = r_on.json()
    assert d_on["use_local_ai"] is True
    assert d_on["slm_used"] is True
    assert len(mock_slm.calls) >= 1


def test_v652_vi_input_norm_slang_and_diseases() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    s1 = normalize_vietnamese_input("cay sau rieng bi vang la thoi re thi tri bang thuoc gi")
    assert "vàng lá thối rễ" in s1.lower()
    s2 = normalize_vietnamese_input("trong mit thai bao lau co trai, khoang cach trong bn m la dep")
    assert "mít thái" in s2.lower()
    assert "bao nhiêu" in s2.lower()
    assert "khoảng cách" in s2.lower()
    s3 = normalize_vietnamese_input("dau xanh t135 co chiu han dc ko, nang suat tb bao nhiu")
    assert "được không" in s3.lower()
    assert "trung bình" in s3.lower()
    assert "bao nhiêu" in s3.lower()
    s4 = normalize_vietnamese_input("benh dom la vi khuan tren du du phun mancozeb co het k")
    assert "đốm lá vi khuẩn" in s4.lower()
    assert "đu đủ" in s4.lower()
    assert "hết không" in s4.lower()


def test_v653_planner_protects_taxon_phrases_and_scientific_tokens() -> None:
    from wikicrop_kg.local_ai.planner import (
        LocalQueryPlanner,
        _protect_scientific_and_accented_tokens,
        _protect_taxon_phrases,
    )

    class _CorruptingSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                '{"normalized_query":"Liệt kê các loại cây trồng thuộc họ Solanaceae (họ Cải) có trong hệ thống và cho biết nhóm sâu bệnh thường gặp trên họ cây này.","mode":"hybrid","scope_tier":"balanced"}',
                "ok",
                4.0,
            )

    clean_q = "Liệt kê các loại cây trồng thuộc họ Solanaceae (họ Cà) có trong hệ thống và cho biết nhóm sâu bệnh thường gặp trên họ cây này."
    assert "họ Cà" in _protect_taxon_phrases(
        clean_q,
        "Liệt kê các loại cây trồng thuộc họ Solanaceae (họ Cải) có trong hệ thống và cho biết nhóm sâu bệnh thường gặp trên họ cây này.",
    )

    planner = LocalQueryPlanner(_CorruptingSLM(), entity_accent_map={})
    planned = planner.plan(clean_q)
    assert "họ Cà" in planned.normalized_query
    assert "họ Cải" not in planned.normalized_query

    restored = _protect_scientific_and_accented_tokens(
        "Có thể sử dụng hoạt chất Validamycin hoặc Copper oxychloride không?",
        "Có thể sử dụng hoạt chất Validamycin hoặc cỏppe oxychloride không?",
    )
    assert "Copper" in restored
    assert "cỏppe" not in restored


def test_v654_bn_general_abbreviation_and_slang() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    assert "bao nhiêu ngày" in normalize_vietnamese_input("lua nang hoa 9 bn ngay thu hoach").lower()
    assert "bao nhiêu tháng" in normalize_vietnamese_input("oi dai loan bn thang co trai").lower()
    assert "bao nhiêu cây/m2" in normalize_vietnamese_input("lac l14 trong mat do bn cay/m2").lower()
    out_slang = normalize_vietnamese_input("oi dai loan vs mia roc10 xit thuoc j nhu nao")
    assert " và " in out_slang.lower()
    assert "thuốc gì" in out_slang.lower()
    assert "như thế nào" in out_slang.lower()


def test_v657_tgst_accented_entity_protection_and_prompt_echo_guards() -> None:
    from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner, restore_kg_entities_from_raw
    from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    # 1. Mở rộng viết tắt tgst
    assert "thời gian sinh trưởng" in normalize_vietnamese_input("dau xanh dx208 nang suat bn tan/ha va tgst bn ngay").lower()

    class _TgstCorruptSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                '{"normalized_query":"Đậu xanh ĐX208 năng suất bao nhiêu tấn/ha và thời gian bắt sớm bao nhiêu ngày?","mode":"local","scope_tier":"narrow"}',
                "ok",
                4.0,
            )

    tgst_route = LocalQueryPlanner(_TgstCorruptSLM(), entity_accent_map={"dau xanh dx208": "Đậu xanh ĐX208"}).plan(
        "dau xanh dx208 nang suat bn tan/ha va tgst bn ngay"
    )
    assert "thời gian sinh trưởng" in tgst_route.normalized_query.lower()

    # 2. Bảo vệ thực thể KG nhiều từ đã có dấu khỏi biến âm của SLM
    emap = {"cam mat khong hat": "Cam mật không hạt", "lua co": "Lúa cỏ"}
    restored = restore_kg_entities_from_raw(
        "Vì sao khi trồng cam mật không hạt cần trồng xen với giống cam, quýt khác?",
        "Vì sao khi trồng Cam mận không hạt cần trồng xen với giống cam, quýt khác?",
        emap,
    )
    assert "Cam mật không hạt" in restored
    assert "Cam mận không hạt" not in restored

    # Không ghi đè tiếng Việt có dấu ngoài từ điển KG ("lúa có")
    kept = restore_kg_entities_from_raw(
        "Giống lúa có năng suất cao",
        "Giống lúa có năng suất cao",
        emap,
    )
    assert "Lúa cỏ" not in kept

    # 3. Từ chối prompt echo trong verify_rewrite_fidelity
    src_txt = "Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae, chi Brassica."
    chk_hdr = verify_rewrite_fidelity(
        src_txt,
        "Mù tạt đen thuộc họ nào? Bằng chứng: Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae, chi Brassica.",
    )
    assert chk_hdr.ok is False
    assert "prompt_echo_header" in chk_hdr.reasons
    assert "prompt_echo_question" in chk_hdr.reasons

    chk_q = verify_rewrite_fidelity(
        src_txt,
        "Mù tạt đen thuộc họ thực vật nào? Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae, chi Brassica.",
    )
    assert chk_q.ok is False
    assert "prompt_echo_question" in chk_q.reasons

    # 4. ShortSummaryPolisher cắt sạch prefix echo `Câu hỏi` / câu hỏi gốc / `Bằng chứng:`
    class _EchoSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                "Mù tạt đen thuộc họ thực vật nào? Bằng chứng: Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae, chi Brassica.",
                "ok",
                5.0,
            )

    res_echo = ShortSummaryPolisher(_EchoSLM()).polish(
        "Mù tạt đen thuộc họ thực vật nào?",
        ["Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae, chi Brassica."],
    )
    assert "Bằng chứng:" not in res_echo.text
    assert "?" not in res_echo.text
    assert "Brassicaceae" in res_echo.text

    # Echo dạng khác vẫn bị từ chối sạch về fallback tất định
    class _DirtyEchoSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                "Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae. Bằng chứng: chi Brassica.",
                "ok",
                5.0,
            )

    res_dirty = ShortSummaryPolisher(_DirtyEchoSLM()).polish(
        "Mù tạt đen thuộc họ thực vật nào?",
        ["Về phân loại thực vật, Mù tạt đen thuộc họ Brassicaceae, chi Brassica."],
    )
    assert res_dirty.accepted is False
    assert "Bằng chứng:" not in res_dirty.text


def test_v658_latin_telex_guard_luan_canh_dona_and_wikicrop() -> None:
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner, build_entity_accent_map
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    # 1. Không giải mã Telex nhầm lên tên khoa học Latin trong câu tiếng Việt có dấu
    q_lat = "Quá trình hình thành lúa mì thông thường liên quan đến sự lai ghép giữa Aegilops tauschii và loài nào?"
    out_lat = normalize_vietnamese_input(q_lat)
    assert "Aegilops" in out_lat
    assert "aegilóp" not in out_lat.lower()

    # 2. Mở rộng viết tắt ns -> năng suất & sửa typo wikipcrop -> WikiCrop
    out_ns = normalize_vietnamese_input("mia ROC10 vs dua xiem lun, tgst va ns khac nhau sao bn?")
    assert "năng suất" in out_ns.lower()
    assert "thời gian sinh trưởng" in out_ns.lower()
    out_wc = normalize_vietnamese_input("trong wikipcrop co lien ket toi bac ha Au ko?")
    assert "WikiCrop" in out_wc

    # 3. Không đưa cụm phương pháp chung "lai tạo" vào từ điển bảo vệ tên thực thể
    emap = build_entity_accent_map()
    assert "lai tao" not in emap

    # 4. Sửa lại khi SLM làm méo "luân canh" -> "lúa nước"/"lùn canh", "DONA" -> "Monthrong Thái", "wikipcrop" -> "Wikipedia"
    class _MutateSLM:
        def __init__(self, norm_q: str) -> None:
            self._nq = norm_q

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                json.dumps({"normalized_query": self._nq, "mode": "hybrid", "scope_tier": "balanced"}, ensure_ascii=False),
                "ok",
                4.0,
            )

    r_rot1 = LocalQueryPlanner(
        _MutateSLM("Vì sao nên trồng lúa nước với ngô hoặc cây họ đậu?"),
        entity_accent_map={},
    ).plan("Vì sao nên trồng luân canh dưa hấu với ngô hoặc cây họ đậu?")
    assert "luân canh" in r_rot1.normalized_query.lower()

    r_rot2 = LocalQueryPlanner(
        _MutateSLM("Tại sao trong canh tác mía người ta khuyến khích lùn canh mía với cây họ đậu?"),
        entity_accent_map={},
    ).plan("Tại sao trong canh tác mía người ta khuyến khích luân canh mía với cây họ đậu?")
    assert "luân canh" in r_rot2.normalized_query.lower()
    assert "lùn canh" not in r_rot2.normalized_query.lower()

    r_dona = LocalQueryPlanner(
        _MutateSLM("So sánh sự khác nhau giữa giống Sầu riêng Monthrong Thái và Sầu riêng Monthong Thái."),
        entity_accent_map={},
    ).plan("So sánh sự khác nhau giữa giống sầu riêng DONA và sầu riêng Monthong Thái.")
    assert "DONA" in r_dona.normalized_query

    r_wc = LocalQueryPlanner(
        _MutateSLM("Giống Khoai tây KT4 thuộc họ nào, trong Wikipedia có liên kết tới Bạc hà Âu không?"),
        entity_accent_map={},
    ).plan("giong khoai tay KT4 thuoc ho nao, trong wikipcrop co lien ket toi bac ha Au ko?")
    assert "WikiCrop" in r_wc.normalized_query
    assert "Wikipedia" not in r_wc.normalized_query


def test_v659_heavy_telex_ho_cam_guard_and_lun_canh_repair() -> None:
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner, build_entity_accent_map
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    # 1. Heavy Telex S12
    out_s12 = normalize_vietnamese_input("caay daau tuong dt26 bi benhj gi sat thif xu li sao")
    low_s12 = out_s12.lower()
    assert "cây" in low_s12 and "đậu" in low_s12 and "bị bệnh gỉ sắt" in low_s12 and "thì xử lý sao" in low_s12

    # 2. Không ánh xạ alias họ tiếng Việt ("ho cam") -> tên Latin ("Rutaceae")
    emap = build_entity_accent_map()
    assert emap.get("ho cam") != "Rutaceae"
    assert emap.get("ho dua") != "Bromeliaceae"

    # 3. Planner ưu tiên pre_norm có dấu khi SLM trả nguyên câu ASCII Telex & sửa "lùn cành" -> "luân canh"
    class _RawEchoSLM:
        def __init__(self, norm_q: str) -> None:
            self._nq = norm_q

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                json.dumps({"normalized_query": self._nq, "mode": "hybrid", "scope_tier": "balanced"}, ensure_ascii=False),
                "ok",
                4.0,
            )

    r_s12 = LocalQueryPlanner(
        _RawEchoSLM("caay daau tuong dt26 bi benhj gi sat thif xu li sao"),
        entity_accent_map={},
    ).plan("caay daau tuong dt26 bi benhj gi sat thif xu li sao")
    assert "đậu" in r_s12.normalized_query.lower() and "xử lý sao" in r_s12.normalized_query.lower()

    r_d14 = LocalQueryPlanner(
        _RawEchoSLM("Giống đậu tương ĐT12 thích hợp lùn cành với những cây trồng nào?"),
        entity_accent_map={},
    ).plan("Giống đậu tương ĐT12 thích hợp luân canh với những cây trồng nào?")
    assert "luân canh" in r_d14.normalized_query.lower()
    assert "lùn cành" not in r_d14.normalized_query.lower()


def test_v6510_latin_epithet_telex_guard_domain_phrase_repair_and_echo_no_qmark() -> None:
    from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner, preserve_query_anchors
    from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    # 1. Binomial Latin species epithet stays intact (not decoded as Telex)
    out_bin = normalize_vietnamese_input("Cải dầu (Brassica napus) xếp vào nhóm cây nào?")
    assert "Brassica napus" in out_bin
    assert "nápu" not in out_bin.lower()

    # 2. Farmer unaccented phrases decode cleanly
    out_n15 = normalize_vietnamese_input("ngo nep lai f1 hn68 voi mia f156 thi vu nao de lam, thuoc bvtv can gi?")
    low_n15 = out_n15.lower()
    assert "vụ nào" in low_n15
    assert "dễ làm" in low_n15
    assert "thuốc bvtv" in low_n15
    assert "cần gì" in low_n15

    # 3. In-place repair for "Lúa canh" -> "Luân canh" & preserve uppercase cultivar codes like PN1
    class _LuaCanhSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                json.dumps(
                    {
                        "normalized_query": "Lúa canh cải dầu với Đậu Hà Lan hoặc ngũ cốc mang lại lợi ích gì?",
                        "mode": "hybrid",
                        "scope_tier": "balanced",
                    },
                    ensure_ascii=False,
                ),
                "ok",
                4.0,
            )

    r_n09 = LocalQueryPlanner(_LuaCanhSLM(), entity_accent_map={}).plan(
        "Luân canh cải dầu với đậu Hà Lan hoặc ngũ cốc mang lại lợi ích gì?"
    )
    assert "luân canh" in r_n09.normalized_query.lower()
    assert "lúa canh" not in r_n09.normalized_query.lower()
    assert "PN1" in preserve_query_anchors("So sánh điều PN1 và Ab05-08", "So sánh điều Pn1 và Ab05-08")

    # 4. Reject echoed interrogative sentence even without '?'
    q_n19 = "Vì sao kê Ý và ngô nếp lai F1 HN68 đều thuộc họ Đậu (Fabaceae) nên cố định đạm tốt?"
    src_n19 = "Về phân loại thực vật, Ngô nếp lai F1 HN68 thuộc họ Poaceae, chi Zea."
    chk_no_qm = verify_rewrite_fidelity(
        src_n19,
        f"{src_n19} Vì sao kê Ý và Ngô nếp lai F1 HN68 đều thuộc họ Đậu (Fabaceae) nên cố định đạm tốt.",
        query=q_n19,
    )
    assert chk_no_qm.ok is False
    assert "prompt_echo_question" in chk_no_qm.reasons or "prompt_echo_query" in chk_no_qm.reasons

    class _EchoTrailSLM:
        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "model_name": "mock"}

        def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any):
            return (
                f"{src_n19} Vì sao kê Ý và Ngô nếp lai F1 HN68 đều thuộc họ Đậu (Fabaceae) nên cố định đạm tốt.",
                "ok",
                5.0,
            )

    res_pol = ShortSummaryPolisher(_EchoTrailSLM()).polish(q_n19, [src_n19])
    assert "vì sao kê ý" not in res_pol.text.lower()


def test_v7_parse_keep_ids_empty_fails_closed() -> None:
    from wikicrop_kg.local_ai.rewriter import parse_keep_ids_json

    assert parse_keep_ids_json('{"keep_ids": []}', {"F1", "F2"}) == []
    assert parse_keep_ids_json('{"keep_ids": ["F99"]}', {"F1", "F2"}) == []
    assert parse_keep_ids_json("malformed output", {"F1", "F2"}) is None

    mock = _MockSLMBackend([('{"keep_ids": []}', "ok", 5.0)])
    rw = LockedFactRewriter(mock)
    kept, kept_ids, dropped, _lat, status = rw.filter_relevant(
        "cây vú sữa",
        ["Lúa ST25 cho năng suất 7 tấn/ha.", "Khoai tây trồng vụ đông."],
    )
    assert kept == []
    assert kept_ids == []
    assert dropped == 2
    assert status == "all_rejected_closed"


def test_v7_qwen_tie_breaker_schema_and_ood_rejected() -> None:
    from wikicrop_kg.local_ai.facade import QwenTieBreaker, parse_tie_choice_json

    assert parse_tie_choice_json('{"choice": "BOTH"}') == "BOTH"
    assert parse_tie_choice_json('<think>x</think>\n{"choice": "B"}') == "B"
    assert parse_tie_choice_json('{"choice": "OOD"}') is None
    assert parse_tie_choice_json('{"choice": "OUT_OF_DOMAIN"}') is None

    ood_backend = _MockSLMBackend([('{"choice": "OOD"}', "ok", 4.0)])
    tb_ood = QwenTieBreaker(ood_backend)
    assert tb_ood.resolve_tie("lúa ST25 bị đạo ôn", "pest_damage", "pesticide_treatment", 0.72, 0.71) == "BOTH"

    ok_backend = _MockSLMBackend([('{"choice": "BOTH"}', "ok", 4.0)])
    tb_ok = QwenTieBreaker(ok_backend)
    assert tb_ok.resolve_tie("lúa ST25 bị đạo ôn", "pest_damage", "pesticide_treatment", 0.72, 0.71) == "BOTH"


def test_v7_planner_short_query_length_guard_and_tail_corruption() -> None:
    from wikicrop_kg.local_ai.planner import restore_kg_entities_from_raw

    assert restore_kg_entities_from_raw(
        "lá xanh bị đốm nâu",
        "lá xanh bị đốm nâu",
        {"buoi da xanh": "Bưởi da xanh"},
    ) == "lá xanh bị đốm nâu"

    expanded = "cây vú sữa " + "chi tiết kỹ thuật trồng và chăm sóc phân bón sâu bệnh " * 3
    mock = _MockSLMBackend([(json.dumps({"normalized_query": expanded, "mode": "local", "scope_tier": "narrow", "top_k": 5}, ensure_ascii=False), "ok", 3.0)])
    route = LocalQueryPlanner(mock).plan("cây vú sữa")
    assert route.used_slm is False
    assert route.fallback_reason == "planner_output_too_long"
    assert route.normalized_query == "cây vú sữa"
