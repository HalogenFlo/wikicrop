"""Behavioral TDD tests for Wave 4 webapp, orchestrator, and concurrency hardening."""

from __future__ import annotations

import inspect
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from fastapi.testclient import TestClient
from tests.fakes_v715 import (
    CanonicalFakeEngine,
    CanonicalFakeExplorer,
    CanonicalFakeLocalIndex,
    CanonicalFakeSLM,
    make_canonical_entity,
    make_canonical_fact,
)

from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner
from wikicrop_kg.web import graph_budget, wiki_links
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.job_store import AskJobStore
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer
from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator, _compose_fact_text


class _DescribingPagesFakeExplorer(CanonicalFakeExplorer):
    """Canonical explorer stub that also offers describing pages for any requested key."""

    def __init__(self, *, describe_keys: set[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._describe_keys = set(describe_keys)

    def resolve_entity_describing_pages(
        self,
        entity_keys: list[str],
    ) -> dict[str, tuple[int | None, str]]:
        return {
            str(ek): (101, "Lúa")
            for ek in (entity_keys or ())
            if str(ek) in self._describe_keys
        }


class _TrackingSlowEngine(CanonicalFakeEngine):
    """Fake engine measuring simultaneous active retrieve() calls."""

    def __init__(self, *, delay_s: float = 0.12, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.delay_s = float(delay_s)
        self._conc_lock = threading.Lock()
        self.active_count = 0
        self.max_active = 0

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        prelinked_entities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._conc_lock:
            self.active_count += 1
            self.max_active = max(self.max_active, self.active_count)
        try:
            time.sleep(self.delay_s)
            return super().retrieve(
                query,
                mode=mode,
                top_k=top_k,
                prelinked_entities=prelinked_entities,
            )
        finally:
            with self._conc_lock:
                self.active_count -= 1


class _BlockingCancelEngine(CanonicalFakeEngine):
    """Fake engine that pauses inside retrieve() until a release event fires."""

    def __init__(self, started_ev: threading.Event, release_ev: threading.Event, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._started_ev = started_ev
        self._release_ev = release_ev

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "auto",
        top_k: int = 6,
        prelinked_entities: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        self._started_ev.set()
        self._release_ev.wait(timeout=3.0)
        return super().retrieve(
            query,
            mode=mode,
            top_k=top_k,
            prelinked_entities=prelinked_entities,
        )


def test_compose_fact_text_preserves_quansat_trait_value_and_unit_without_doubling() -> None:
    """_compose_fact_text preserves trait_name + raw_value + unit_raw without duplicating unit."""
    fact_separate_unit = make_canonical_fact(
        fact_id="obs:tgst",
        fact_type="QuanSatTinhTrang",
        subject_key="var:om18",
        subject_name="OM 18",
        trait_name="Thời gian sinh trưởng",
        raw_value="95-100",
        unit_raw="ngày",
        summary="",
    )
    text_sep = _compose_fact_text(fact_separate_unit, "OM 18", {})
    assert "OM 18" in text_sep
    assert "Thời gian sinh trưởng" in text_sep
    assert "95-100" in text_sep
    assert "ngày" in text_sep
    assert text_sep.lower().count("ngày") == 1

    fact_embedded_unit = make_canonical_fact(
        fact_id="obs:yield",
        fact_type="QuanSatTinhTrang",
        subject_key="var:om18",
        subject_name="OM 18",
        trait_name="Năng suất",
        raw_value="6.5-8.0 tấn/ha",
        unit_raw="tấn/ha",
        summary="",
    )
    text_emb = _compose_fact_text(fact_embedded_unit, "OM 18", {})
    assert "Năng suất" in text_emb
    assert "6.5-8.0" in text_emb
    assert "tấn/ha" in text_emb
    assert text_emb.lower().count("tấn/ha") == 1
    assert "tấn/ha tấn/ha" not in text_emb.lower()


def test_compose_fact_text_preserves_summary_formatted_and_huong_dan_dac_tri() -> None:
    """_compose_fact_text preserves summary/formatted and HuongDanDacTri fields for v6.0 facts."""
    fact_summary = make_canonical_fact(
        fact_id="step:1",
        fact_type="BuocCanhTac",
        subject_key="crop:lua",
        subject_name="Lúa",
        summary="Làm đất kỹ và bón lót đầy đủ trước khi gieo sạ.",
    )
    out_sum = _compose_fact_text(fact_summary, "Lúa", {})
    assert "Làm đất kỹ và bón lót đầy đủ trước khi gieo sạ." in out_sum

    fact_formatted = {
        "fact_id": "obs:fmt",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "var:om18",
        "subject_name": "OM 18",
        "formatted": "OM 18 — Chịu mặn: Chịu mặn khá (3-4 g/l)",
    }
    out_fmt = _compose_fact_text(fact_formatted, "OM 18", {})
    assert "Chịu mặn khá (3-4 g/l)" in out_fmt

    fact_hd = make_canonical_fact(
        fact_id="pest:hd1",
        fact_type="HuongDanDacTri",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Imidacloprid", "Pymetrozine"],
        target_pests=["Rầy nâu"],
        dosage_text="0.2-0.3 lít/ha",
        timing_text="Khi rầy tuổi 1-2",
        summary="",
    )
    out_hd = _compose_fact_text(fact_hd, "Lúa", {})
    assert out_hd.strip() != "Lúa"
    assert "Imidacloprid" in out_hd
    assert "Pymetrozine" in out_hd
    assert "Rầy nâu" in out_hd
    assert "0.2-0.3 lít/ha" in out_hd
    assert "Khi rầy tuổi 1-2" in out_hd

    orch = V711AIOrchestrator(None)
    sections = orch.build_micro_sections(
        [],
        [fact_summary, fact_formatted, fact_hd],
        entities=[
            make_canonical_entity(entity_key="crop:lua", ten="Lúa", label="CayTrong"),
            make_canonical_entity(entity_key="var:om18", ten="OM 18", label="GiongCay"),
        ],
    )
    assert len(sections) == 3
    hd_section = sections[2]
    assert "Imidacloprid" in hd_section.text
    assert "Rầy nâu" in hd_section.text
    assert "0.2-0.3 lít/ha" in hd_section.text
    assert "Khi rầy tuổi 1-2" in hd_section.text


def test_gguf_runner_single_end_to_end_monotonic_deadline(tmp_path: Path) -> None:
    """Lock wait and inference share one end-to-end monotonic deadline instead of stacking."""
    runner = LocalGGUFRunner(
        model_path=tmp_path / "dummy.gguf",
        enabled=True,
        timeout_s=0.40,
        lock_wait_s=0.40,
    )
    sleep_duration = 0.45

    def _slow_llm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        time.sleep(sleep_duration)
        return {"choices": [{"text": "OK"}]}

    runner._llm = _slow_llm

    try:
        lock_acquired = threading.Event()

        def _hold_lock() -> None:
            runner._lock.acquire()
            lock_acquired.set()
            try:
                time.sleep(0.22)
            finally:
                runner._lock.release()

        holder = threading.Thread(target=_hold_lock, daemon=True)
        holder.start()
        assert lock_acquired.wait(timeout=1.5)

        t_start = time.monotonic()
        text, status, _ = runner.generate(
            "system",
            "user",
            timeout_s=0.40,
            lock_wait_s=0.40,
        )
        elapsed_s = time.monotonic() - t_start
        holder.join(timeout=1.5)

        assert text is None
        assert status != "ok"
        assert elapsed_s < 0.62

        # Positive companion: when lock wait + inference fit within the single budget, return ok.
        sleep_duration = 0.04
        text_ok, status_ok, _ = runner.generate(
            "system",
            "user",
            timeout_s=0.50,
            lock_wait_s=0.50,
        )
        assert text_ok == "OK"
        assert status_ok == "ok"
    finally:
        runner.close()


def test_gguf_runner_close_wakes_queued_waiting_threads_immediately(tmp_path: Path) -> None:
    """close() drains queued waiting threads immediately instead of letting them wait for timeout."""
    runner = LocalGGUFRunner(
        model_path=tmp_path / "dummy.gguf",
        enabled=True,
        timeout_s=5.0,
        lock_wait_s=5.0,
    )
    job1_started = threading.Event()
    job2_returned = threading.Event()

    def _blocking_llm(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        if not job1_started.is_set():
            job1_started.set()
            job2_returned.wait(timeout=2.5)
            return {"choices": [{"text": "first"}]}
        return {"choices": [{"text": "second"}]}

    runner._llm = _blocking_llm
    job2_result: list[tuple[str | None, str, float]] = []

    def _run_job1() -> None:
        runner.generate("system", "first", timeout_s=5.0, lock_wait_s=5.0)

    def _run_job2() -> None:
        try:
            res = runner.generate("system", "second", timeout_s=5.0, lock_wait_s=5.0)
            job2_result.append(res)
        finally:
            job2_returned.set()

    t1 = threading.Thread(target=_run_job1, daemon=True)
    t2 = threading.Thread(target=_run_job2, daemon=True)
    t1.start()
    assert job1_started.wait(timeout=2.0)

    t2.start()
    time.sleep(0.08)

    t_close = time.monotonic()
    runner.close()
    assert job2_returned.wait(timeout=1.5)
    wake_elapsed = time.monotonic() - t_close
    t1.join(timeout=1.5)
    t2.join(timeout=1.5)

    assert wake_elapsed < 1.0
    assert len(job2_result) == 1
    assert job2_result[0][0] is None
    assert job2_result[0][1] == "unavailable"


def test_ask_job_store_monotonic_stage_transitions() -> None:
    """AskJobStore never regresses stage (synthesize -> queued or after partial_ready=True)."""
    store = AskJobStore()
    snap = store.create("Lúa OM 18 có đặc điểm gì?", use_local_ai=True, client_id="client-1")
    job_id = str(snap["job_id"])

    store.set_stage(job_id, "entity_detect", "Nhận diện thực thể", "analyze")
    store.set_stage(job_id, "retrieve", "Truy vấn Neo4j", "retrieve")
    store.set_stage(job_id, "synthesize", "Tổng hợp dữ kiện", "synthesize")
    assert store.get_snapshot(job_id)["stage"] == "synthesize"

    # Regression attempts from synthesize -> queued or earlier must be ignored.
    store.set_stage(job_id, "queued", "Đang chờ hàng đợi AI...")
    assert store.get_snapshot(job_id)["stage"] == "synthesize"

    store.set_stage(job_id, "retrieve", "Quay lại truy vấn")
    assert store.get_snapshot(job_id)["stage"] == "synthesize"

    # Even stage="polish" (which historically mapped to "queued") must not regress synthesize -> queued.
    store.set_stage(job_id, "polish", "Chờ biên tập", "polish")
    cur_after_polish = store.get_snapshot(job_id)
    assert cur_after_polish["stage"] != "queued"

    store.set_partial_and_blocks(
        job_id,
        {"answer": "Tóm tắt tạm"},
        [{"index": 0, "block_id": "B1", "text": "Khối 1", "locked": False}],
    )
    after_partial = store.get_snapshot(job_id)
    assert after_partial["partial_ready"] is True
    assert after_partial["stage"] == "polish"

    # Once partial_ready=True, queued/synthesize/retrieve must never overwrite stage.
    store.set_stage(job_id, "queued", "Quay lại hàng đợi")
    store.set_stage(job_id, "synthesize", "Quay lại tổng hợp")
    store.set_stage(job_id, "retrieve", "Quay lại truy vấn")
    still_polish = store.get_snapshot(job_id)
    assert still_polish["partial_ready"] is True
    assert still_polish["stage"] == "polish"

    store.complete(job_id, {"answer": "Hoàn tất"})
    store.set_stage(job_id, "queued", "Không được lùi sau done")
    assert store.get_snapshot(job_id)["stage"] == "done"


def test_ask_job_store_client_id_cancel_isolation(monkeypatch: Any) -> None:
    """Wrong client_id cannot cancel another client's job; matching client_id succeeds."""
    monkeypatch.setenv("WIKICROP_TRUSTED_PROXY_IPS", "testclient")
    store = AskJobStore()
    snap = store.create("Lúa ST25", use_local_ai=False, client_id="owner-client")
    job_id = str(snap["job_id"])

    try:
        denied = store.cancel(job_id, client_id="other-client")
    except (PermissionError, HTTPException):
        denied = False
    assert denied is False

    cur = store.get_snapshot(job_id)
    assert cur is not None
    assert cur["status"] == "running"
    cancel_ev = store.get_cancel_event(job_id)
    assert cancel_ev is not None and not cancel_ev.is_set()

    assert store.cancel(job_id, client_id="owner-client") is True
    assert store.get_snapshot(job_id)["status"] == "cancelled"
    assert cancel_ev.is_set()

    # Also verify HTTP /api/ask/cancel/{job_id} enforces client_id isolation.
    started_ev = threading.Event()
    release_ev = threading.Event()
    blocking_engine = _BlockingCancelEngine(started_ev, release_ev)
    app = create_app(
        engine=blocking_engine,
        explorer=blocking_engine._explorer,
        local_ai_backend=CanonicalFakeSLM(available=False),
    )
    try:
        with TestClient(app) as client:
            start_resp = client.post(
                "/api/ask/start",
                json={"query": "Giống lúa OM 18 có năng suất bao nhiêu?", "use_local_ai": False},
                headers={"X-Forwarded-For": "10.10.1.1"},
            )
            assert start_resp.status_code == 200
            http_jid = start_resp.json()["job_id"]
            assert started_ev.wait(timeout=2.0)

            wrong_cancel = client.post(
                f"/api/ask/cancel/{http_jid}",
                headers={"X-Forwarded-For": "10.10.1.2"},
            )
            assert wrong_cancel.status_code in {403, 404}
            assert client.get(f"/api/ask/status/{http_jid}").json()["status"] == "running"

            right_cancel = client.post(
                f"/api/ask/cancel/{http_jid}",
                headers={"X-Forwarded-For": "10.10.1.1"},
            )
            assert right_cancel.status_code == 200
            assert right_cancel.json()["cancelled"] is True
            assert client.get(f"/api/ask/status/{http_jid}").json()["status"] == "cancelled"
    finally:
        release_ev.set()


def test_ask_job_store_bounded_concurrency_under_10_submissions() -> None:
    """10 concurrent /api/ask/start submissions never exceed AskJobStore max_workers simultaneously."""
    slow_engine = _TrackingSlowEngine(delay_s=0.12)
    app = create_app(
        engine=slow_engine,
        explorer=slow_engine._explorer,
        local_ai_backend=CanonicalFakeSLM(available=False),
    )
    store_sig = inspect.signature(AskJobStore.__init__).parameters
    custom_store = AskJobStore(max_workers=2) if "max_workers" in store_sig else None

    try:
        with TestClient(app) as client:
            if custom_store is not None:
                orig_store = getattr(app.state, "ask_jobs", None)
                if orig_store is not None and callable(getattr(orig_store, "shutdown", None)):
                    orig_store.shutdown()
                app.state.ask_jobs = custom_store
            active_store = app.state.ask_jobs
            max_workers = int(
                getattr(active_store, "max_workers", 0)
                or getattr(getattr(active_store, "_executor", None), "_max_workers", 0)
                or 4
            )
            assert max_workers < 10

            job_ids: list[str] = []
            for idx in range(10):
                ip = "10.20.0.1" if idx < 5 else "10.20.0.2"
                resp = client.post(
                    "/api/ask/start",
                    json={"query": "Giống lúa OM 18 có năng suất bao nhiêu?", "use_local_ai": False},
                    headers={"X-Forwarded-For": ip},
                )
                assert resp.status_code == 200
                job_ids.append(str(resp.json()["job_id"]))

            deadline = time.monotonic() + 10.0
            pending = set(job_ids)
            while pending and time.monotonic() < deadline:
                for jid in list(pending):
                    st = client.get(f"/api/ask/status/{jid}").json()["status"]
                    if st in {"done", "error", "cancelled"}:
                        assert st == "done"
                        pending.discard(jid)
                if pending:
                    time.sleep(0.03)

            assert not pending
            assert 1 <= slow_engine.max_active <= max_workers
    finally:
        if custom_store is not None:
            shutdown_fn = getattr(custom_store, "shutdown", None)
            if callable(shutdown_fn):
                shutdown_fn()


def test_graph_budget_caps_hub_edges_without_touches_specific_focus_bypass() -> None:
    """graph_budget caps hub edges even when edges touch specific focus anchors (no bypass)."""
    assert graph_budget is not None
    pest_ent = make_canonical_entity(
        entity_key="pest:ray_nau",
        ten="Rầy nâu",
        label="SauBenh",
        has_dedicated_page=True,
        dedicated_page_id=103,
        fact_count=1,
        degree=80,
    )
    crop_ent = make_canonical_entity(
        entity_key="crop:lua",
        ten="Lúa",
        label="CayTrong",
        has_dedicated_page=True,
        dedicated_page_id=101,
        fact_count=1,
        degree=30,
    )
    hub_entities: list[dict[str, Any]] = [pest_ent, crop_ent]
    hub_rels: list[dict[str, Any]] = []
    for i in range(30):
        ck = f"crop:hub_{i}"
        cn = f"Cây phụ {i}"
        hub_entities.append(make_canonical_entity(entity_key=ck, ten=cn, label="CayTrong"))
        hub_rels.append({
            "src_key": ck,
            "src_name": cn,
            "src_labels": ["CayTrong"],
            "rel_type": "BI_HAI_BOI",
            "dst_key": "pest:ray_nau",
            "dst_name": "Rầy nâu",
            "dst_labels": ["SauBenh"],
        })
    for i in range(30):
        mk = f"mat:hub_{i}"
        mn = f"Hoạt chất {i}"
        hub_entities.append(make_canonical_entity(entity_key=mk, ten=mn, label="HoatChatDuongChat"))
        hub_rels.append({
            "src_key": mk,
            "src_name": mn,
            "src_labels": ["HoatChatDuongChat"],
            "rel_type": "DAC_TRI_CHO",
            "dst_key": "pest:ray_nau",
            "dst_name": "Rầy nâu",
            "dst_labels": ["SauBenh"],
        })
    for i in range(20):
        sk = f"sym:hub_{i}"
        sn = f"Triệu chứng {i}"
        hub_entities.append(make_canonical_entity(entity_key=sk, ten=sn, label="TrieuChung"))
        hub_rels.append({
            "src_key": "pest:ray_nau",
            "src_name": "Rầy nâu",
            "src_labels": ["SauBenh"],
            "rel_type": "CO_TRIEU_CHUNG",
            "dst_key": sk,
            "dst_name": sn,
            "dst_labels": ["TrieuChung"],
        })

    hd_fact = make_canonical_fact(
        fact_id="pest:lua_ray_nau",
        fact_type="HuongDanDacTri",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Imidacloprid"],
        target_pests=["Rầy nâu"],
        dosage_text="0.2-0.3 lít/ha",
        timing_text="Khi rầy tuổi 1-2",
        summary="Phòng trừ rầy nâu trên lúa bằng Imidacloprid.",
        evidence=[{"unit_id": "u:103:1", "page_title": "Rầy nâu", "quote": "Phun Imidacloprid khi rầy tuổi 1-2."}],
    )
    explorer = CanonicalFakeExplorer(
        entities=[pest_ent, crop_ent],
        facts=[hd_fact],
        relationships=hub_rels,
    )
    engine = CanonicalFakeEngine(
        explorer=explorer,
        retrieve_override={
            "mode_used": "local",
            "source": "fake",
            "entities": hub_entities,
            "text_units": [explorer.passages["u:103:1"]],
            "facts": [hd_fact],
            "relationships": hub_rels,
            "communities": [],
            "intents_used": ["local_detail"],
        },
    )
    app = create_app(engine=engine, explorer=explorer, local_ai_backend=CanonicalFakeSLM(available=False))
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={"query": "Rầy nâu gây hại và phòng trừ như thế nào?", "use_local_ai": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["refused"] is False
        assert len(data["relationships"]) <= 36
        assert len(data["relationships"]) < len(hub_rels)


def test_graph_budget_interleaved_cmp_caps_nodes_and_per_anchor_edges() -> None:
    """interleaved_cmp stays <= 36 unique nodes and <= 14 per anchor on multi-anchor fan-out."""
    anchors = [
        ("var:om18", "OM 18", 201),
        ("var:st25", "ST 25", 202),
        ("var:om5451", "OM 5451", 203),
    ]
    anchor_entities = [
        make_canonical_entity(
            entity_key=ek,
            ten=name,
            label="GiongCay",
            has_dedicated_page=True,
            dedicated_page_id=pid,
            fact_count=1,
            degree=20,
        )
        for ek, name, pid in anchors
    ]
    all_entities = list(anchor_entities)
    all_rels: list[dict[str, Any]] = []
    all_facts: list[dict[str, Any]] = []
    passages: dict[str, dict[str, Any]] = {}

    for a_idx, (ek, name, pid) in enumerate(anchors):
        uid = f"u:{pid}:1"
        passages[uid] = {
            "unit_id": uid,
            "page_id": pid,
            "page_title": name,
            "section_path": "Đặc tính",
            "unit_index": 1,
            "clean_text": f"Giống {name} đạt năng suất 7.0 tấn/ha.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        }
        all_facts.append(
            make_canonical_fact(
                fact_id=f"obs:{a_idx}",
                fact_type="QuanSatTinhTrang",
                subject_key=ek,
                subject_name=name,
                trait_name="Năng suất",
                raw_value="7.0",
                unit_raw="tấn/ha",
                summary=f"Giống {name} đạt năng suất 7.0 tấn/ha.",
                evidence=[{"unit_id": uid, "page_title": name, "quote": f"Giống {name} đạt năng suất 7.0 tấn/ha."}],
            )
        )
        for i in range(20):
            pk = f"pest:fan_{a_idx}_{i}"
            pn = f"Sâu bệnh {a_idx}-{i}"
            all_entities.append(make_canonical_entity(entity_key=pk, ten=pn, label="SauBenh"))
            all_rels.append({
                "src_key": ek,
                "src_name": name,
                "src_labels": ["GiongCay"],
                "rel_type": "KHANG",
                "dst_key": pk,
                "dst_name": pn,
                "dst_labels": ["SauBenh"],
            })

    explorer = CanonicalFakeExplorer(
        entities=anchor_entities,
        facts=all_facts,
        passages=passages,
        relationships=all_rels,
    )
    engine = CanonicalFakeEngine(
        explorer=explorer,
        retrieve_override={
            "mode_used": "local",
            "source": "fake",
            "entities": all_entities,
            "text_units": list(passages.values()),
            "facts": all_facts,
            "relationships": all_rels,
            "communities": [],
            "intents_used": ["local_detail"],
        },
    )
    app = create_app(engine=engine, explorer=explorer, local_ai_backend=CanonicalFakeSLM(available=False))
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={
                "query": "So sánh giống lúa OM 18, ST 25 và OM 5451 về khả năng kháng sâu bệnh",
                "use_local_ai": False,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["graph_mode"] == "comparison"
        rels = data["relationships"]
        unique_nodes = {
            k
            for r in rels
            for k in (r.get("src_key"), r.get("dst_key"))
            if k
        }
        assert len(unique_nodes) <= 36
        assert len(data["entities"]) <= 36
        for ek, _, _ in anchors:
            anchor_edges = [r for r in rels if r.get("src_key") == ek or r.get("dst_key") == ek]
            assert 1 <= len(anchor_edges) <= 14


def test_wiki_links_mota_eligible_labels_gating_excludes_ineligible_labels() -> None:
    """_mota_eligible_labels gating excludes ineligible labels from mo_ta fallback links."""
    attach_fn = getattr(wiki_links, "attach_wiki_links", None) or wiki_links._attach_wiki_links
    crop_lua = make_canonical_entity(
        entity_key="crop:lua",
        ten="Lúa",
        label="CayTrong",
        has_dedicated_page=True,
        dedicated_page_id=101,
    )
    eligible_var = make_canonical_entity(
        entity_key="var:om5451",
        ten="OM 5451",
        label="GiongCay",
        has_dedicated_page=False,
        dedicated_page_id=None,
    )
    ineligible_entities = [
        make_canonical_entity(
            entity_key="env:dat_phen",
            ten="Đất phèn",
            label="DieuKienMoiTruong",
            has_dedicated_page=False,
            dedicated_page_id=None,
        ),
        make_canonical_entity(
            entity_key="loc:dbscl",
            ten="Đồng bằng sông Cửu Long",
            label="DiaDanh",
            has_dedicated_page=False,
            dedicated_page_id=None,
        ),
        make_canonical_entity(
            entity_key="part:re",
            ten="Rễ cây",
            label="BoPhanCay",
            has_dedicated_page=False,
            dedicated_page_id=None,
        ),
        make_canonical_entity(
            entity_key="sym:chay_la",
            ten="Cháy lá",
            label="TrieuChung",
            has_dedicated_page=False,
            dedicated_page_id=None,
        ),
        make_canonical_entity(
            entity_key="author:vclr",
            ten="Viện Lúa ĐBSCL",
            label="TacGiaDonVi",
            has_dedicated_page=False,
            dedicated_page_id=None,
        ),
    ]
    all_ents = [eligible_var, *ineligible_entities]
    describe_keys = {e["entity_key"] for e in all_ents}
    explorer = _DescribingPagesFakeExplorer(
        describe_keys=describe_keys,
        entities=[crop_lua, *all_ents],
        wiki_catalog={
            "page_title_by_id": {101: "Lúa"},
            "page_by_norm_title": {"lúa": (101, "Lúa")},
            "dedicated_by_key": {"crop:lua": (101, "Lúa")},
        },
    )
    facts = [
        make_canonical_fact(
            fact_id="f:env",
            subject_key="env:dat_phen",
            subject_name="Đất phèn",
            summary="Mô tả đất phèn.",
            evidence=[{"unit_id": "u:101:1", "page_id": 101, "page_title": "Lúa", "quote": "Đất phèn"}],
        ),
        make_canonical_fact(
            fact_id="f:var",
            subject_key="var:om5451",
            subject_name="OM 5451",
            summary="Mô tả OM 5451.",
            evidence=[{"unit_id": "u:101:1", "page_id": 101, "page_title": "Lúa", "quote": "OM 5451"}],
        ),
    ]
    rels = [
        {
            "src_key": "crop:lua",
            "src_name": "Lúa",
            "src_labels": ["CayTrong"],
            "rel_type": "BAO_GOM",
            "dst_key": e["entity_key"],
            "dst_name": e["ten"],
            "dst_labels": [e["label"]],
        }
        for e in all_ents
    ]

    links = attach_fn(
        all_ents,
        [],
        [],
        explorer=explorer,
        facts=facts,
        relationships=rels,
    )

    assert eligible_var.get("wiki_url")
    assert any(lk.get("entity_key") == "var:om5451" for lk in links)
    for inel in ineligible_entities:
        assert not inel.get("wiki_url")
        assert not any(lk.get("entity_key") == inel["entity_key"] for lk in links)


def test_api_health_503_on_missing_engine_or_init_error_and_unified_retrieval_wiring() -> None:
    """/api/health returns 503 when engine is None or init_error is set, 200 when healthy; unified_retrieval wired."""
    explorer = CanonicalFakeExplorer()
    engine = CanonicalFakeEngine(explorer=explorer)
    app = create_app(engine=engine, explorer=explorer, local_ai_backend=CanonicalFakeSLM(available=False))

    with TestClient(app) as client:
        healthy_resp = client.get("/api/health")
        assert healthy_resp.status_code == 200
        assert healthy_resp.json()["neo4j_connected"] is True
        assert getattr(app.state, "unified_retrieval", None) is not None

        saved_engine = app.state.engine
        app.state.engine = None
        no_eng_resp = client.get("/api/health")
        assert no_eng_resp.status_code == 503
        app.state.engine = saved_engine

        app.state.init_error = "Neo4j init failure"
        err_resp = client.get("/api/health")
        assert err_resp.status_code == 503
        app.state.init_error = None

        assert client.get("/api/health").status_code == 200

    engine_no_idx = CanonicalFakeEngine(explorer=explorer)
    engine_no_idx.local_index = None
    app_no_idx = create_app(
        engine=engine_no_idx,
        explorer=explorer,
        local_ai_backend=CanonicalFakeSLM(available=False),
    )
    with TestClient(app_no_idx) as client_no_idx:
        assert client_no_idx.get("/api/health").status_code == 200
        assert getattr(app_no_idx.state, "unified_retrieval", None) is None


def test_neo4j_explorer_offline_with_local_index_and_webapp_ask_without_driver() -> None:
    """Neo4jExplorer serves offline queries via local_index and app.py /api/ask works with driver=None."""
    rels = [
        {
            "src_key": "crop:lua",
            "src_name": "Lúa",
            "src_labels": ["CayTrong"],
            "rel_type": "BAO_GOM",
            "dst_key": "var:om18",
            "dst_name": "OM 18",
            "dst_labels": ["GiongCay"],
        },
        {
            "src_key": "pest:benh_vang_lun",
            "src_name": "Bệnh vàng lùn",
            "src_labels": ["SauBenh"],
            "rel_type": "TRUYEN_BOI",
            "dst_key": "pest:ray_nau",
            "dst_name": "Rầy nâu",
            "dst_labels": ["SauBenh"],
        },
    ]
    local_idx = CanonicalFakeLocalIndex(relationships=rels)
    local_idx._entity_by_key = {e["entity_key"]: e for e in local_idx.entities}
    local_idx.rels_by_key = {}
    for rel in rels:
        local_idx.rels_by_key.setdefault(rel["src_key"], []).append(rel)
        local_idx.rels_by_key.setdefault(rel["dst_key"], []).append(rel)
    local_idx._parent_crops_by_variety = {"var:om18": ["crop:lua"]}

    offline_explorer = Neo4jExplorer(None, "neo4j")
    offline_explorer.bind_local_index(local_idx)

    found = offline_explorer.find_query_entities("Giống lúa OM 18", limit=5)
    assert any(e.get("entity_key") == "var:om18" for e in found)

    facts = offline_explorer.get_facts_for_entities(["var:om18"], limit=20)
    assert any(f.get("fact_id") == "obs:var_om18_tgst" for f in facts)

    searched = offline_explorer.search_entities("Lúa", limit=10)
    assert any(e.get("entity_key") == "crop:lua" for e in searched)

    passage = offline_explorer.get_document_passage("u:102:1")
    assert passage is not None
    assert "OM 18" in str(passage.get("clean_text") or "")

    edges = offline_explorer.get_direct_typed_edges(["var:om18"], ["BAO_GOM"], limit=10)
    assert any(r.get("src_key") == "crop:lua" and r.get("dst_key") == "var:om18" for r in edges)

    # Also exercise /api/ask parent-crop fallback path offline with driver=None and empty ctx relationships.
    engine = CanonicalFakeEngine(
        explorer=CanonicalFakeExplorer(relationships=[]),
        local_index=local_idx,
    )
    app = create_app(
        engine=engine,
        explorer=offline_explorer,
        local_ai_backend=CanonicalFakeSLM(available=False),
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/ask",
            json={
                "query": "Kỹ thuật trồng và chăm sóc giống lúa OM 18 như thế nào?",
                "use_local_ai": False,
            },
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] in {"answered", "partial"}
        assert "OM 18" in payload["answer"] or "Lúa" in payload["answer"]
