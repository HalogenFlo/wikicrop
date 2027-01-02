"""Phase 5 (CON-08) RED contract tests for concurrency, fairness, cancellation, and caching."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterator
from collections.abc import Set as AbstractSet
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.graph import embeddings as embeddings_mod
from wikicrop_kg.local_ai import gguf_runner as gguf_runner_mod
from wikicrop_kg.local_ai import vi_input_norm as vi_norm_mod
from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner, verify_gguf_file
from wikicrop_kg.local_ai.planner import LocalQueryPlanner
from wikicrop_kg.local_ai.premise_verifier import LocalPremiseVerifier
from wikicrop_kg.local_ai.rewriter import LockedFactRewriter, ShortSummaryPolisher
from wikicrop_kg.retrieval.cross_encoder import LocalCrossEncoderReranker
from wikicrop_kg.retrieval.ppr import PersonalizedPageRankIndex
from wikicrop_kg.web import app as web_app_mod
from wikicrop_kg.web.app import _AskJobStore, create_app


def _make_mock_runner(
    tmp_path: Path,
    handler: Callable[[str, dict[str, Any]], dict[str, Any]],
    *,
    timeout_s: float = 1.0,
    lock_wait_s: float = 0.25,
    family: str = "qwen3",
) -> LocalGGUFRunner:
    """Create a LocalGGUFRunner backed by an in-memory deterministic callable (no GGUF disk load)."""
    runner = LocalGGUFRunner(
        model_path=tmp_path / "mock-qwen3.gguf",
        enabled=True,
        expected_sha256="",
        timeout_s=timeout_s,
        lock_wait_s=lock_wait_s,
        family=family,
    )
    runner._backend_kind = "llama_cpp"
    runner._init_attempted = True

    def _fake_llm(prompt: str, **kwargs: Any) -> dict[str, Any]:
        return handler(prompt, kwargs)

    runner._llm = _fake_llm
    return runner


def _make_fake_explorer(
    *,
    entities: list[dict[str, Any]] | None = None,
) -> SimpleNamespace:
    ent_list = entities or [
        {
            "entity_key": "variety:lua:st25",
            "label": "GiongCay",
            "ten": "Lúa ST25",
            "cach_goi": ["ST25", "lua st25"],
            "coverage_status": "full",
            "has_dedicated_page": True,
            "fact_count": 4,
            "degree": 8,
        }
    ]
    return SimpleNamespace(
        driver=None,
        database="neo4j",
        health_and_stats=lambda: {"ok": True, "neo4j_connected": True},
        find_query_entities=lambda query, limit=10: list(ent_list[:limit]),
        get_taxonomy_for_entities=lambda keys: [],
        get_facts_for_entities=lambda keys, limit=30: [],
        has_direct_relation=lambda keys, rel_types: False,
        find_inverse_concept_entities=lambda query, **kwargs: [],
        enrich_source_excerpts=lambda **kwargs: [],
        get_global_source_excerpts=lambda *args, **kwargs: [],
    )


def _make_fake_engine(
    *,
    on_query: Callable[[str], None] | None = None,
) -> SimpleNamespace:
    def _query(
        query: str,
        *,
        mode: str = "hybrid",
        top_k: int = 8,
        include_context: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del top_k, include_context, kwargs
        if on_query is not None:
            on_query(query)
        return {
            "query": query,
            "mode_used": mode,
            "answer": "Lúa ST25 đạt năng suất 6,5 tấn/ha và thời gian sinh trưởng 105 ngày.",
            "refused": False,
            "entities_used": ["Lúa ST25"],
            "communities_used": [],
            "citations": [
                {
                    "source_id": "u_st25_1",
                    "page_title": "Lúa ST25",
                    "quote": "Giống lúa ST25 đạt năng suất 6,5 tấn/ha.",
                }
            ],
            "context": {
                "entities": [
                    {
                        "entity_key": "variety:lua:st25",
                        "label": "GiongCay",
                        "ten": "Lúa ST25",
                        "cach_goi": ["ST25"],
                        "coverage_status": "full",
                        "has_dedicated_page": True,
                        "fact_count": 4,
                        "degree": 8,
                    }
                ],
                "facts": [
                    {
                        "fact_id": "f_st25_1",
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "variety:lua:st25",
                        "subject_name": "Lúa ST25",
                        "trait_name": "Năng suất",
                        "raw_value": "6,5",
                        "unit_raw": "tấn/ha",
                        "evidence": [
                            {
                                "unit_id": "u_st25_1",
                                "page_title": "Lúa ST25",
                                "quote": "Giống lúa ST25 đạt năng suất 6,5 tấn/ha.",
                            }
                        ],
                    }
                ],
                "relationships": [],
                "text_units": [
                    {
                        "unit_id": "u_st25_1",
                        "page_title": "Lúa ST25",
                        "clean_text": "Giống lúa ST25 đạt năng suất 6,5 tấn/ha và thời gian sinh trưởng 105 ngày.",
                    }
                ],
                "communities": [],
            },
        }

    return SimpleNamespace(
        local_index=None,
        transport=None,
        embed_query_fn=None,
        query=_query,
        answer=_query,
    )


# ---------------------------------------------------------------------------
# (1) 10-thread stress test on LocalGGUFRunner.generate + error handling
# ---------------------------------------------------------------------------


def test_gguf_runner_10_thread_stress_zero_double_release_and_no_overlap(tmp_path: Path) -> None:
    """10 threads hammering generate with slow calls, timeouts, and cancel toggles never overlap/double-release."""
    probe_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    total_calls = 0

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        nonlocal in_flight, max_in_flight, total_calls
        del kwargs
        with probe_lock:
            in_flight += 1
            total_calls += 1
            max_in_flight = max(max_in_flight, in_flight)
        try:
            if "slow" in prompt:
                time.sleep(0.06)
            elif "boundary" in prompt:
                time.sleep(0.015)
            else:
                time.sleep(0.005)
            return {"choices": [{"text": "kết quả hợp lệ"}]}
        finally:
            with probe_lock:
                in_flight -= 1

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=0.3, lock_wait_s=2.0)
    n_threads = 10
    barrier = threading.Barrier(n_threads)
    errors: list[BaseException] = []
    statuses: list[str] = []
    res_lock = threading.Lock()

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=2.0)
            for step in range(4):
                mode = (tid + step) % 4
                if mode == 0:
                    _, st, _ = runner.generate("sys", f"slow-{tid}-{step}", timeout_s=0.02, lock_wait_s=2.0)
                elif mode == 1:
                    ev = threading.Event()
                    timer = threading.Timer(0.01, ev.set)
                    timer.start()
                    try:
                        _, st, _ = runner.generate(
                            "sys", f"slow-{tid}-{step}", timeout_s=0.5, lock_wait_s=2.0, cancel_event=ev
                        )
                    finally:
                        timer.cancel()
                elif mode == 2:
                    _, st, _ = runner.generate("sys", f"boundary-{tid}-{step}", timeout_s=0.015, lock_wait_s=2.0)
                else:
                    _, st, _ = runner.generate("sys", f"fast-{tid}-{step}", timeout_s=0.5, lock_wait_s=2.0)
                with res_lock:
                    statuses.append(st)
        except BaseException as exc:  # noqa: BLE001 - capture any RuntimeError/deadlock in thread
            with res_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive(), "Worker thread deadlocked during LocalGGUFRunner stress test"

    assert errors == [], f"Unexpected thread exceptions: {errors!r}"
    assert total_calls > 0
    assert max_in_flight <= 1, f"Simulated C++ critical section overlapped: max_in_flight={max_in_flight}"
    assert len(statuses) == n_threads * 4

    final_txt, final_status, _ = runner.generate("sys", "fast-final", timeout_s=0.5, lock_wait_s=1.0)
    assert final_status == "ok"
    assert final_txt == "kết quả hợp lệ"


def test_gguf_runner_timeout_boundary_never_double_releases_lock(tmp_path: Path) -> None:
    """Repeated timeout-boundary collisions across 10 threads must never trigger RuntimeError double-release."""

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        del prompt, kwargs
        time.sleep(0.012)
        return {"choices": [{"text": "ok"}]}

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=0.01, lock_wait_s=2.0)
    errors: list[BaseException] = []
    err_lock = threading.Lock()
    barrier = threading.Barrier(10)

    def _worker() -> None:
        try:
            barrier.wait(timeout=2.0)
            for _ in range(6):
                runner.generate("sys", "edge", timeout_s=0.01, lock_wait_s=2.0)
        except BaseException as exc:  # noqa: BLE001
            with err_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)
        assert not t.is_alive()

    assert errors == [], f"Lock release race triggered exceptions: {errors!r}"


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: KeyError("choices"),
        lambda: IndexError("list index out of range"),
        lambda: MemoryError("simulated cpp oom"),
    ],
)
def test_gguf_runner_handles_key_index_memory_errors_and_releases_lock(
    tmp_path: Path,
    exc_factory: Callable[[], BaseException],
) -> None:
    """KeyError, IndexError, and MemoryError in C++ backend must report inference_error and release lock."""
    should_fail = True

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        del prompt, kwargs
        if should_fail:
            raise exc_factory()
        return {"choices": [{"text": "recovered"}]}

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=1.0, lock_wait_s=0.5)
    out, status, _ = runner.generate("sys", "trigger-error", timeout_s=0.5, lock_wait_s=0.5)

    assert out is None
    assert status.startswith("inference_error:"), f"Expected inference_error:*, got {status!r}"

    should_fail = False
    ok_out, ok_status, _ = runner.generate("sys", "recover", timeout_s=0.5, lock_wait_s=0.5)
    assert ok_status == "ok"
    assert ok_out == "recovered"


# ---------------------------------------------------------------------------
# (2) queue_wait separated from execution budget & clear queued status reporting
# ---------------------------------------------------------------------------


def test_queue_wait_separated_from_execution_budget_in_runner_and_polisher(tmp_path: Path) -> None:
    """Waiting in queue longer than execution timeout_s/deadline_s must not consume execution budget."""
    holder_entered = threading.Event()
    holder_release = threading.Event()

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        del kwargs
        if "holder" in prompt:
            holder_entered.set()
            holder_release.wait(timeout=3.0)
            return {"choices": [{"text": "holder-done"}]}
        time.sleep(0.02)
        if "polish_block" in prompt or "B1" in prompt:
            return {
                "choices": [
                    {
                        "text": json.dumps(
                            {
                                "block_id": "B1",
                                "prose": "Lúa ST25 cho năng suất đạt mức 6,5 tấn/ha ổn định.",
                            },
                            ensure_ascii=False,
                        )
                    }
                ]
            }
        return {"choices": [{"text": "queued-ok"}]}

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=0.15, lock_wait_s=2.0)
    runner.is_v711_model = True

    holder_thread = threading.Thread(
        target=lambda: runner.generate("sys", "holder", timeout_s=2.0, lock_wait_s=2.0),
        daemon=True,
    )
    holder_thread.start()
    assert holder_entered.wait(timeout=1.0)

    polisher = ShortSummaryPolisher(runner)
    blocks = [
        {
            "block_id": "B1",
            "entity": "Lúa ST25",
            "aspect": "năng suất",
            "text": "Lúa ST25 đạt năng suất 6,5 tấn/ha.",
            "entity_count": 1,
        }
    ]
    polish_box: list[Any] = []
    polisher_thread = threading.Thread(
        target=lambda: polish_box.append(
            polisher.polish_blocks(
                "Năng suất lúa ST25?",
                blocks,
                deadline_s=0.6,
                lock_wait_cap_s=2.0,
            )
        ),
        daemon=True,
    )
    polisher_thread.start()
    # Hold lock longer than polisher's 0.6s execution budget so queue_wait > execution budget
    time.sleep(0.68)
    holder_release.set()

    holder_thread.join(timeout=2.0)
    polisher_thread.join(timeout=2.0)
    assert len(polish_box) == 1
    res = polish_box[0]
    assert res.accepted is True, (
        f"Queue wait ate execution budget: fallback={res.fallback_reason}, rejects={res.reject_reasons}"
    )
    assert not any("deadline" in r for r in res.reject_reasons)

    # Also verify direct LocalGGUFRunner.generate separates queue_wait from timeout_s
    holder_entered.clear()
    holder_release.clear()
    holder2 = threading.Thread(
        target=lambda: runner.generate("sys", "holder", timeout_s=2.0, lock_wait_s=2.0),
        daemon=True,
    )
    holder2.start()
    assert holder_entered.wait(timeout=1.0)

    gen_box: list[tuple[str | None, str, float]] = []
    gen_thread = threading.Thread(
        target=lambda: gen_box.append(runner.generate("sys", "worker-2", timeout_s=0.15, lock_wait_s=2.0)),
        daemon=True,
    )
    gen_thread.start()
    time.sleep(0.25)
    holder_release.set()
    holder2.join(timeout=2.0)
    gen_thread.join(timeout=2.0)
    assert gen_box and gen_box[0][1] == "ok"


def test_ask_job_reports_queued_status_while_waiting_for_slm_worker(tmp_path: Path) -> None:
    """While Job 1 holds the SLM worker, Job 2 must report queued status instead of falsely reporting polishing."""
    job1_entered = threading.Event()
    job1_release = threading.Event()
    first_b1_blocked = False
    flag_lock = threading.Lock()

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        nonlocal first_b1_blocked
        del kwargs
        should_block = False
        if "B1" in prompt:
            with flag_lock:
                if not first_b1_blocked:
                    first_b1_blocked = True
                    should_block = True
        if should_block:
            job1_entered.set()
            job1_release.wait(timeout=5.0)
        if "B1" in prompt:
            return {
                "choices": [
                    {
                        "text": json.dumps(
                            {
                                "block_id": "B1",
                                "prose": "Giống lúa ST25 đạt mức năng suất 6,5 tấn/ha ổn định.",
                            },
                            ensure_ascii=False,
                        )
                    }
                ]
            }
        return {"choices": [{"text": json.dumps({"verdict": "VALID"}, ensure_ascii=False)}]}

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=2.0, lock_wait_s=5.0)
    runner.is_v711_model = True
    orig_generate = runner.generate
    gen_entries = 0
    gen_lock = threading.Lock()
    job2_in_queue = threading.Event()

    def _tracked_generate(*args: Any, **kwargs: Any) -> tuple[str | None, str, float]:
        nonlocal gen_entries
        with gen_lock:
            gen_entries += 1
            if gen_entries >= 3:
                # 1=Job1 verify_premise, 2=Job1 B1 polish_block, 3=Job2 entering SLM worker queue
                job2_in_queue.set()
        return orig_generate(*args, **kwargs)

    runner.generate = _tracked_generate  # type: ignore[method-assign]
    app = create_app(
        engine=_make_fake_engine(),
        explorer=_make_fake_explorer(),
        local_ai_backend=runner,
    )

    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/api/ask/start",
                json={"query": "Năng suất lúa ST25?", "mode": "local", "top_k": 8, "use_local_ai": True},
            )
            assert r1.status_code == 200
            assert job1_entered.wait(timeout=3.0)

            r2 = client.post(
                "/api/ask/start",
                json={"query": "Năng suất lúa ST25 bao nhiêu?", "mode": "local", "top_k": 8, "use_local_ai": True},
            )
            assert r2.status_code == 200
            job2_id = r2.json()["job_id"]

            assert job2_in_queue.wait(timeout=2.0)
            time.sleep(0.05)
            queued_snap = client.get(f"/api/ask/status/{job2_id}").json()
            job1_release.set()

            assert queued_snap["status"] == "running"
            stage_low = str(queued_snap.get("stage") or "").lower()
            label_low = str(queued_snap.get("stage_label") or "").lower()
            is_queued_reported = (
                "queue" in stage_low
                or "wait" in stage_low
                or "chờ" in label_low
                or "hàng đợi" in label_low
                or "queue" in label_low
                or int(queued_snap.get("queue_position") or 0) >= 1
            )
            assert is_queued_reported, (
                f"Job 2 waiting in SLM queue falsely reported stage={queued_snap.get('stage')!r}, "
                f"stage_label={queued_snap.get('stage_label')!r}"
            )
    finally:
        job1_release.set()


def test_ask_job_status_stage_is_monotonic_across_polls(tmp_path: Path) -> None:
    """Across repeated /api/ask/status polls, stage must progress monotonically and never regress to queued."""
    job1_entered = threading.Event()
    job1_release = threading.Event()
    first_b1_blocked = False
    flag_lock = threading.Lock()

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        nonlocal first_b1_blocked
        del kwargs
        should_block = False
        if "B1" in prompt:
            with flag_lock:
                if not first_b1_blocked:
                    first_b1_blocked = True
                    should_block = True
        if should_block:
            job1_entered.set()
            job1_release.wait(timeout=5.0)
        else:
            time.sleep(0.03)
        if "B1" in prompt:
            return {
                "choices": [
                    {
                        "text": json.dumps(
                            {
                                "block_id": "B1",
                                "prose": "Giống lúa ST25 đạt mức năng suất 6,5 tấn/ha ổn định.",
                            },
                            ensure_ascii=False,
                        )
                    }
                ]
            }
        return {"choices": [{"text": json.dumps({"verdict": "VALID"}, ensure_ascii=False)}]}

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=2.0, lock_wait_s=5.0)
    runner.is_v711_model = True
    orig_generate = runner.generate
    gen_entries = 0
    gen_lock = threading.Lock()
    job2_in_queue = threading.Event()

    def _tracked_generate(*args: Any, **kwargs: Any) -> tuple[str | None, str, float]:
        nonlocal gen_entries
        with gen_lock:
            gen_entries += 1
            if gen_entries >= 3:
                job2_in_queue.set()
        return orig_generate(*args, **kwargs)

    runner.generate = _tracked_generate  # type: ignore[method-assign]

    def _on_query(query: str) -> None:
        if "bao nhiêu" in query:
            time.sleep(0.04)

    app = create_app(
        engine=_make_fake_engine(on_query=_on_query),
        explorer=_make_fake_explorer(),
        local_ai_backend=runner,
    )

    def _stage_rank(snap: dict[str, Any]) -> int | None:
        st = str(snap.get("status") or "").lower()
        stage = str(snap.get("stage") or "").lower()
        if st != "running" or any(tok in stage for tok in ("done", "complete", "finish", "answer")):
            return 5
        if "queue" in stage or "wait" in stage:
            return 0
        if any(tok in stage for tok in ("norm", "plan", "verif", "premise")):
            return 1
        if any(tok in stage for tok in ("retriev", "search", "graph")):
            return 2
        if any(tok in stage for tok in ("synth", "format")):
            return 3
        if any(tok in stage for tok in ("polish", "rewrite")):
            return 4
        return None

    snapshots: list[dict[str, Any]] = []
    try:
        with TestClient(app) as client:
            r1 = client.post(
                "/api/ask/start",
                json={"query": "Năng suất lúa ST25?", "mode": "local", "top_k": 8, "use_local_ai": True},
            )
            assert r1.status_code == 200
            assert job1_entered.wait(timeout=3.0)

            r2 = client.post(
                "/api/ask/start",
                json={"query": "Năng suất lúa ST25 bao nhiêu?", "mode": "local", "top_k": 8, "use_local_ai": True},
            )
            assert r2.status_code == 200
            job2_id = r2.json()["job_id"]

            assert job2_in_queue.wait(timeout=2.0)
            for _ in range(2):
                time.sleep(0.01)
                snapshots.append(client.get(f"/api/ask/status/{job2_id}").json())

            job1_release.set()

            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                snap = client.get(f"/api/ask/status/{job2_id}").json()
                snapshots.append(snap)
                if snap.get("status") != "running":
                    break
                time.sleep(0.005)

            assert snapshots[-1].get("status") not in {"running", "error"}, f"Job 2 did not finish cleanly: {snapshots[-1]}"
            assert any(
                "queue" in str(s.get("stage") or "").lower() or int(s.get("queue_position") or 0) >= 1
                for s in snapshots
            ), f"Expected at least one queued poll snapshot, got {[s.get('stage') for s in snapshots]}"

            max_rank = -1
            seen_late_stage = False
            observed_stages: list[str] = []
            for snap in snapshots:
                stage_str = str(snap.get("stage") or "").lower()
                observed_stages.append(stage_str)
                rank = _stage_rank(snap)
                if rank is not None:
                    assert rank >= max_rank, (
                        f"Stage regressed backward from rank {max_rank} to {rank} "
                        f"({stage_str!r}) across polls: {observed_stages}"
                    )
                    max_rank = rank
                    if rank >= 3:
                        seen_late_stage = True
                if seen_late_stage:
                    assert "queue" not in stage_str and "wait" not in stage_str, (
                        f"Stage regressed to queued after synthesize/polish: {observed_stages}"
                    )
    finally:
        job1_release.set()


# ---------------------------------------------------------------------------
# (3) High-priority slot / fair lock for LocalPremiseVerifier.verify
# ---------------------------------------------------------------------------


def test_premise_verifier_high_priority_slot_not_starved_by_rewriter(tmp_path: Path) -> None:
    """LocalPremiseVerifier.verify must not return SKIPPED/busy_lock_fallback while rewriter holds worker."""
    block1_entered = threading.Event()
    block1_release = threading.Event()
    execution_order: list[str] = []
    order_lock = threading.Lock()

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        del kwargs
        if "VERIFY_PREMISE" in prompt or "mọc củ ngầm" in prompt:
            with order_lock:
                execution_order.append("verifier")
            return {
                "choices": [
                    {
                        "text": json.dumps(
                            {
                                "verdict": "FALSE_PREMISE",
                                "reason": "Cây lúa thuộc họ Hòa thảo, không hình thành củ ngầm.",
                            },
                            ensure_ascii=False,
                        )
                    }
                ]
            }
        if "BLOCK_1" in prompt:
            with order_lock:
                execution_order.append("rewriter_b1")
            block1_entered.set()
            block1_release.wait(timeout=3.0)
            return {"choices": [{"text": "Lúa ST25 cho năng suất đạt 6,5 tấn/ha."}]}
        with order_lock:
            execution_order.append("rewriter_queued")
        time.sleep(0.02)
        return {"choices": [{"text": "Lúa OM5451 cho năng suất đạt 7,0 tấn/ha."}]}

    # Short default lock_wait_s (0.12s) < rewriter hold time (0.35s) to catch busy_lock_fallback bug
    runner = _make_mock_runner(tmp_path, _handler, timeout_s=2.0, lock_wait_s=0.12)
    rewriter = LockedFactRewriter(runner)
    verifier = LocalPremiseVerifier(runner, cache_size=0, timeout_s=2.0)

    rw_t1 = threading.Thread(
        target=lambda: rewriter.rewrite("BLOCK_1 lúa ST25 đạt năng suất 6,5 tấn/ha"),
        daemon=True,
    )
    rw_t1.start()
    assert block1_entered.wait(timeout=1.0)

    # Queue a competing lower-priority rewriter turn while BLOCK_1 holds the lock
    rw_t2 = threading.Thread(
        target=lambda: rewriter.rewrite("BLOCK_2 lúa OM5451 đạt năng suất 7,0 tấn/ha"),
        daemon=True,
    )
    rw_t2.start()
    time.sleep(0.03)

    # Now User B calls LocalPremiseVerifier.verify (high priority)
    verify_box: list[Any] = []
    ver_t = threading.Thread(
        target=lambda: verify_box.append(verifier.verify("Cây lúa có mọc củ ngầm dưới đất không?")),
        daemon=True,
    )
    ver_t.start()
    time.sleep(0.35)
    block1_release.set()

    rw_t1.join(timeout=3.0)
    rw_t2.join(timeout=3.0)
    ver_t.join(timeout=3.0)

    assert len(verify_box) == 1
    vres = verify_box[0]
    assert vres.verdict != "SKIPPED", f"Verifier starved: fallback_reason={vres.fallback_reason!r}"
    assert "busy_lock_fallback" not in vres.fallback_reason
    assert vres.used_slm is True
    assert vres.is_false_premise is True
    assert vres.verdict == "FALSE_PREMISE"
    assert "verifier" in execution_order and "rewriter_queued" in execution_order
    assert execution_order.index("verifier") < execution_order.index("rewriter_queued"), (
        f"High-priority verifier did not preempt queued rewriter: order={execution_order}"
    )


# ---------------------------------------------------------------------------
# (4) cancel_event propagates through planner / verifier / rewriter
# ---------------------------------------------------------------------------


def test_cancel_event_propagates_through_planner_verifier_rewriter_without_llm_turn(
    tmp_path: Path,
) -> None:
    """Pre-cancelled and queued-cancelled calls across planner/verifier/rewriter consume zero LLM turns."""
    llm_calls: list[str] = []
    calls_lock = threading.Lock()
    holder_entered = threading.Event()
    holder_release = threading.Event()

    def _handler(prompt: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        del kwargs
        if "HOLD_SLOT" in prompt:
            holder_entered.set()
            holder_release.wait(timeout=3.0)
            return {"choices": [{"text": "hold-done"}]}
        with calls_lock:
            llm_calls.append(prompt)
        return {"choices": [{"text": "{}"}]}

    runner = _make_mock_runner(tmp_path, _handler, timeout_s=2.0, lock_wait_s=2.0)
    planner = LocalQueryPlanner(runner)
    verifier = LocalPremiseVerifier(runner, cache_size=0, timeout_s=2.0)
    rewriter = LockedFactRewriter(runner)
    polisher = ShortSummaryPolisher(runner)

    # Part A: pre-cancelled event exits immediately without calling backend
    pre_cancel = threading.Event()
    pre_cancel.set()

    p_sig = inspect.signature(planner.plan)
    assert "cancel_event" in p_sig.parameters, "LocalQueryPlanner.plan must accept cancel_event"
    v_sig = inspect.signature(verifier.verify)
    assert "cancel_event" in v_sig.parameters, "LocalPremiseVerifier.verify must accept cancel_event"
    r_sig = inspect.signature(rewriter.rewrite)
    assert "cancel_event" in r_sig.parameters, "LockedFactRewriter.rewrite must accept cancel_event"
    pol_sig = inspect.signature(polisher.polish)
    assert "cancel_event" in pol_sig.parameters, "ShortSummaryPolisher.polish must accept cancel_event"

    planner.plan("lua st25 nang suat bao nhieu", cancel_event=pre_cancel)
    vres = verifier.verify("Lúa có mọc củ không?", cancel_event=pre_cancel)
    rres = rewriter.rewrite("Lúa ST25 đạt năng suất 6,5 tấn/ha.", cancel_event=pre_cancel)
    pres = polisher.polish("Năng suất lúa ST25?", ["Lúa ST25 đạt 6,5 tấn/ha."], cancel_event=pre_cancel)
    bres = polisher.polish_blocks(
        "Năng suất lúa ST25?",
        [{"block_id": "B1", "entity": "Lúa ST25", "text": "Lúa ST25 đạt 6,5 tấn/ha.", "entity_count": 1}],
        cancel_event=pre_cancel,
    )

    assert vres.used_slm is False
    assert rres.used_slm is False
    assert pres.used_slm is False
    assert bres.used_slm is False
    assert llm_calls == [], f"Pre-cancelled jobs consumed LLM turns: {len(llm_calls)}"

    # Part B: queued job cancelled while waiting for lock exits promptly (< 0.2s) before holder finishes
    holder = threading.Thread(
        target=lambda: runner.generate("sys", "HOLD_SLOT", timeout_s=3.0, lock_wait_s=2.0),
        daemon=True,
    )
    holder.start()
    assert holder_entered.wait(timeout=1.0)

    q_cancel = threading.Event()
    t_start = time.monotonic()
    queued_thread = threading.Thread(
        target=lambda: verifier.verify("Cây bưởi có lá kim không?", cancel_event=q_cancel),
        daemon=True,
    )
    queued_thread.start()
    time.sleep(0.03)
    q_cancel.set()
    queued_thread.join(timeout=0.35)
    elapsed = time.monotonic() - t_start

    holder_release.set()
    holder.join(timeout=2.0)

    assert not queued_thread.is_alive(), "Queued cancelled job did not exit immediately on cancel_event"
    assert elapsed < 0.35
    assert llm_calls == [], f"Cancelled queued job still consumed LLM turn: {len(llm_calls)}"


# ---------------------------------------------------------------------------
# (5) _AskJobStore: TTL stale running reclaim, per-client limit, deep copy
# ---------------------------------------------------------------------------


def test_ask_job_store_reclaims_stale_running_jobs_past_ttl() -> None:
    """_AskJobStore must reclaim stale running jobs whose updated_at exceeds ttl_s."""
    store = _AskJobStore(ttl_s=0.05, max_jobs=16)
    stale_snap = store.create("Lúa ST25 có năng suất bao nhiêu?", True)
    stale_id = stale_snap["job_id"]
    stale_cancel = store.get_cancel_event(stale_id)
    assert stale_cancel is not None

    time.sleep(0.09)
    fresh_snap = store.create("Lúa OM5451 có năng suất bao nhiêu?", True)
    fresh_id = fresh_snap["job_id"]

    old_after = store.get_snapshot(stale_id)
    assert old_after is None or old_after["status"] != "running", (
        f"Stale running job {stale_id} was not reclaimed past TTL: {old_after!r}"
    )
    assert store.get_snapshot(fresh_id)["status"] == "running"


def test_ask_job_store_enforces_per_client_active_limit(tmp_path: Path) -> None:
    """Single client bursting concurrent /api/ask/start jobs beyond active cap must be rejected (429)."""
    entered = threading.Event()
    release = threading.Event()

    def _blocking_query(q: str) -> None:
        del q
        entered.set()
        release.wait(timeout=5.0)

    runner = _make_mock_runner(tmp_path, lambda p, kw: {"choices": [{"text": "{}"}]}, timeout_s=1.0)
    app = create_app(
        engine=_make_fake_engine(on_query=_blocking_query),
        explorer=_make_fake_explorer(),
        local_ai_backend=runner,
    )

    try:
        with TestClient(app) as client:
            statuses: list[int] = []
            created_ids: list[str] = []
            for idx in range(12):
                resp = client.post(
                    "/api/ask/start",
                    json={"query": f"Năng suất lúa ST25 câu {idx}?", "mode": "local", "use_local_ai": False},
                )
                statuses.append(resp.status_code)
                if resp.status_code == 200:
                    created_ids.append(resp.json()["job_id"])

            assert 200 in statuses
            assert 429 in statuses, f"Per-client active job limit was not enforced: statuses={statuses}"

            # Releasing/cancelling active jobs restores capacity for the client
            for jid in created_ids:
                client.post(f"/api/ask/cancel/{jid}")
            release.set()
            time.sleep(0.05)

            after_resp = client.post(
                "/api/ask/start",
                json={"query": "Năng suất lúa ST25 sau khi hủy?", "mode": "local", "use_local_ai": False},
            )
            assert after_resp.status_code == 200
    finally:
        release.set()


def test_ask_job_store_snapshot_returns_deep_copy_safe_from_mutation() -> None:
    """Mutating nested dicts/lists returned by get_snapshot/_snapshot_locked must not mutate store state."""
    store = _AskJobStore()
    snap = store.create("Lúa ST25?", True)
    jid = snap["job_id"]

    partial = {
        "entities": [{"ten": "Lúa ST25", "tags": ["a"]}],
        "facts": [{"trait": "Năng suất", "value": "6,5 tấn/ha"}],
    }
    store.set_partial_and_blocks(jid, partial, [{"index": 0, "block_id": "B1", "text": "orig"}])
    store.complete(jid, {"answer": "ok", "facts": [{"k": "v"}], "nested": {"x": [1, 2]}})

    snap1 = store.get_snapshot(jid)
    assert snap1 is not None
    snap1["partial"]["entities"][0]["ten"] = "MUTATED"
    snap1["partial"]["entities"][0]["tags"].append("corrupted")
    snap1["result"]["facts"][0]["k"] = "MUTATED"
    snap1["result"]["nested"]["x"].append(999)

    snap2 = store.get_snapshot(jid)
    assert snap2 is not None
    assert snap2["partial"]["entities"][0]["ten"] == "Lúa ST25"
    assert snap2["partial"]["entities"][0]["tags"] == ["a"]
    assert snap2["result"]["facts"][0]["k"] == "v"
    assert snap2["result"]["nested"]["x"] == [1, 2]


# ---------------------------------------------------------------------------
# (6) create_app() initializes local AI components exactly once
# ---------------------------------------------------------------------------


def test_create_app_initializes_local_ai_components_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_app() + FastAPI lifespan must construct local AI components once, not twice."""
    counts = {
        "runner": 0,
        "planner": 0,
        "rewriter": 0,
        "polisher": 0,
        "verifier": 0,
    }
    mock_runner = _make_mock_runner(tmp_path, lambda p, kw: {"choices": [{"text": "{}"}]})

    class _SpyRunner:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            counts["runner"] += 1

        def __getattr__(self, name: str) -> Any:
            return getattr(mock_runner, name)

    class _SpyPlanner(LocalQueryPlanner):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            counts["planner"] += 1
            super().__init__(*args, **kwargs)

    class _SpyRewriter(LockedFactRewriter):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            counts["rewriter"] += 1
            super().__init__(*args, **kwargs)

    class _SpyPolisher(ShortSummaryPolisher):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            counts["polisher"] += 1
            super().__init__(*args, **kwargs)

    class _SpyVerifier(LocalPremiseVerifier):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            counts["verifier"] += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(web_app_mod, "LocalGGUFRunner", _SpyRunner)
    monkeypatch.setattr(web_app_mod, "LocalQueryPlanner", _SpyPlanner)
    monkeypatch.setattr(web_app_mod, "LockedFactRewriter", _SpyRewriter)
    monkeypatch.setattr(web_app_mod, "ShortSummaryPolisher", _SpyPolisher)
    monkeypatch.setattr(web_app_mod, "LocalPremiseVerifier", _SpyVerifier)
    monkeypatch.setattr(web_app_mod, "build_entity_accent_map", dict)
    monkeypatch.setattr(web_app_mod, "resolve_premise_specialist_config", lambda: None)

    app = create_app(engine=_make_fake_engine(), explorer=_make_fake_explorer())
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200

    assert counts == {
        "runner": 1,
        "planner": 1,
        "rewriter": 1,
        "polisher": 1,
        "verifier": 1,
    }, f"Local AI components initialized multiple times: {counts}"


# ---------------------------------------------------------------------------
# (7) GGUF SHA-256 verification caches by (size, mtime_ns)
# ---------------------------------------------------------------------------


def test_verify_gguf_file_caches_sha256_by_size_and_mtime_ns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """verify_gguf_file caches SHA-256 by (size, mtime_ns) and invalidates when size or mtime_ns changes."""
    gguf_path = tmp_path / "model.gguf"
    payload1 = b"GGUF" + b"\x01" * 124
    gguf_path.write_bytes(payload1)
    expected_sha = hashlib.sha256(payload1).hexdigest()

    hash_calls = 0
    real_sha256 = hashlib.sha256

    def _spy_sha256(*args: Any, **kwargs: Any) -> Any:
        nonlocal hash_calls
        hash_calls += 1
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(gguf_runner_mod.hashlib, "sha256", _spy_sha256)

    ok1, msg1 = verify_gguf_file(gguf_path, expected_sha256=expected_sha, min_bytes=64)
    ok2, msg2 = verify_gguf_file(gguf_path, expected_sha256=expected_sha, min_bytes=64)
    assert (ok1, msg1) == (True, "ok")
    assert (ok2, msg2) == (True, "ok")
    assert hash_calls == 1, f"Expected SHA-256 cache hit on unchanged (size, mtime_ns), got {hash_calls} calls"

    # Same size, different content + bumped mtime_ns -> must invalidate cache and fail SHA check
    st_before = gguf_path.stat()
    payload2 = b"GGUF" + b"\x02" * 124
    gguf_path.write_bytes(payload2)
    os.utime(gguf_path, ns=(st_before.st_atime_ns, st_before.st_mtime_ns + 5_000_000))

    ok3, msg3 = verify_gguf_file(gguf_path, expected_sha256=expected_sha, min_bytes=64)
    assert ok3 is False and msg3.startswith("sha256_mismatch:")
    assert hash_calls == 2

    # Different size -> must invalidate cache again
    payload3 = payload1 + b"\x03" * 16
    gguf_path.write_bytes(payload3)
    sha3 = hashlib.sha256(payload3).hexdigest()
    hash_calls = 0
    ok4, _ = verify_gguf_file(gguf_path, expected_sha256=sha3, min_bytes=64)
    assert ok4 is True
    assert hash_calls == 1


# ---------------------------------------------------------------------------
# (8) PPR OrderedDict LRU lock, embeddings cache/tokenizer lock, vi_input_norm
# ---------------------------------------------------------------------------


def test_ppr_masked_cache_is_thread_safe_under_concurrent_lru_eviction() -> None:
    """PersonalizedPageRankIndex must guard _masked_cache OrderedDict with a lock and stay bounded."""
    edges = [
        ("n0", "n1", 1.0, "REL_0"),
        ("n1", "n2", 1.0, "REL_1"),
        ("n2", "n3", 1.0, "REL_2"),
        ("n3", "n0", 1.0, "REL_3"),
    ]
    index = PersonalizedPageRankIndex(edges)
    lock_types = (type(threading.Lock()), type(threading.RLock()))
    assert any(isinstance(v, lock_types) for v in index.__dict__.values()), (
        "PersonalizedPageRankIndex lacks a threading lock protecting _masked_cache LRU"
    )

    barrier = threading.Barrier(10)
    errors: list[BaseException] = []
    err_lock = threading.Lock()

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=2.0)
            for step in range(25):
                mask_id = (tid * 7 + step) % 28
                scores = index.score(
                    {"n0": 1.0},
                    intent_mask={f"REL_{mask_id % 4}": 1.0 + 0.01 * mask_id, "*": 0.5},
                )
                assert scores
        except BaseException as exc:  # noqa: BLE001
            with err_lock:
                errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)
        assert not t.is_alive()

    assert errors == [], f"Concurrent PPR scoring raised: {errors!r}"
    assert len(index._masked_cache) <= 16


def test_embeddings_cache_single_flight_and_tokenizer_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_get_or_load_embedder and LocalTransformersEmbedder._encode must be thread-safe."""
    monkeypatch.setattr(embeddings_mod, "_EMBEDDER_CACHE", {})

    init_calls = 0
    init_lock = threading.Lock()

    orig_embedder_cls = embeddings_mod.LocalTransformersEmbedder

    class _FakeSlowEmbedder:
        def __init__(self, model_name: str, *, local_files_only: bool = False, device: str | None = None) -> None:
            nonlocal init_calls
            del local_files_only, device
            time.sleep(0.03)
            with init_lock:
                init_calls += 1
            self.model_name = model_name
            self.dim = 4

    monkeypatch.setattr(embeddings_mod, "LocalTransformersEmbedder", _FakeSlowEmbedder)

    barrier = threading.Barrier(8)
    instances: list[Any] = []
    inst_lock = threading.Lock()

    def _load_worker() -> None:
        barrier.wait(timeout=2.0)
        emb = embeddings_mod._get_or_load_embedder("mock/e5-small", local_files_only=True)
        with inst_lock:
            instances.append(emb)

    threads = [threading.Thread(target=_load_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert init_calls == 1, f"_EMBEDDER_CACHE race created {init_calls} embedders instead of 1"
    assert len({id(x) for x in instances}) == 1
    monkeypatch.setattr(embeddings_mod, 'LocalTransformersEmbedder', orig_embedder_cls)

    # Verify tokenizer concurrency lock inside LocalTransformersEmbedder._encode
    import torch

    tok_in_flight = 0
    max_tok_in_flight = 0
    tok_probe_lock = threading.Lock()

    def _fake_tokenizer(batch: list[str], **kwargs: Any) -> dict[str, Any]:
        nonlocal tok_in_flight, max_tok_in_flight
        del kwargs
        with tok_probe_lock:
            tok_in_flight += 1
            max_tok_in_flight = max(max_tok_in_flight, tok_in_flight)
        try:
            time.sleep(0.02)
            bsz = len(batch)
            return {
                "input_ids": torch.ones((bsz, 3), dtype=torch.long),
                "attention_mask": torch.ones((bsz, 3), dtype=torch.long),
            }
        finally:
            with tok_probe_lock:
                tok_in_flight -= 1

    class _FakeModel:
        config = SimpleNamespace(hidden_size=4)

        def to(self, device: str) -> _FakeModel:
            del device
            return self

        def eval(self) -> _FakeModel:
            return self

        def __call__(self, **encoded: Any) -> SimpleNamespace:
            bsz, seq = encoded["attention_mask"].shape
            return SimpleNamespace(last_hidden_state=torch.ones((bsz, seq, 4), dtype=torch.float32))

    embedder = embeddings_mod.LocalTransformersEmbedder(
        "mock/e5-small",
        device="cpu",
        tokenizer=_fake_tokenizer,
        model=_FakeModel(),
    )

    enc_barrier = threading.Barrier(8)
    enc_errors: list[BaseException] = []

    def _encode_worker(tid: int) -> None:
        try:
            enc_barrier.wait(timeout=2.0)
            vec = embedder.embed_query(f"truy vấn {tid}")
            assert len(vec) == 4
        except BaseException as exc:  # noqa: BLE001
            enc_errors.append(exc)

    enc_threads = [threading.Thread(target=_encode_worker, args=(i,)) for i in range(8)]
    for t in enc_threads:
        t.start()
    for t in enc_threads:
        t.join(timeout=5.0)

    assert enc_errors == []
    assert max_tok_in_flight <= 1, f"Concurrent tokenizer calls detected: max_tok_in_flight={max_tok_in_flight}"


def test_vi_input_norm_does_not_copy_entire_corpus_frozenset_per_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """normalize_vietnamese_input must not iterate/copy the corpus frozenset on every query."""

    class _NoCopyCorpusSet(AbstractSet[str]):
        def __init__(self, items: frozenset[str]) -> None:
            self._items = items
            self.iter_count = 0

        def __contains__(self, item: object) -> bool:
            return item in self._items

        def __len__(self) -> int:
            return len(self._items)

        def __iter__(self) -> Iterator[str]:
            self.iter_count += 1
            return iter(self._items)

    corpus_kg = _NoCopyCorpusSet(frozenset({"đất phèn", "đất mặn"}))
    corpus_all = _NoCopyCorpusSet(frozenset({"đất phèn", "đất mặn", "bệnh đạo ôn", "lúa st25"}))

    monkeypatch.setattr(
        vi_norm_mod,
        "_load_known_accented_surface_tiers",
        lambda: (corpus_kg, corpus_all),
    )

    for idx in range(5):
        out = vi_norm_mod.normalize_vietnamese_input(
            f"cay lua st25 bi benh dao on {idx}",
            entity_accent_map={"lua st25": "Lúa ST25", "benh dao on": "Bệnh đạo ôn"},
        )
        assert "Lúa ST25" in out

    assert corpus_kg.iter_count == 0 and corpus_all.iter_count == 0, (
        "normalize_vietnamese_input copied/iterated corpus frozenset "
        f"(kg={corpus_kg.iter_count}, all={corpus_all.iter_count})"
    )


# ---------------------------------------------------------------------------
# (9) cross_encoder does not mutate global torch.set_num_threads per call
# ---------------------------------------------------------------------------


def test_cross_encoder_does_not_mutate_global_torch_set_num_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LocalCrossEncoderReranker must never mutate global torch.set_num_threads on load or rerank."""
    import torch

    initial_threads = torch.get_num_threads()
    set_calls: list[int] = []

    def _spy_set_num_threads(n: int) -> None:
        set_calls.append(int(n))

    monkeypatch.setattr(torch, "set_num_threads", _spy_set_num_threads)

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakeTokenizer:
            del args, kwargs
            return cls()

        def __call__(self, pairs: list[tuple[str, str]], **kwargs: Any) -> dict[str, Any]:
            del kwargs
            return {"input_ids": torch.ones((len(pairs), 2), dtype=torch.long)}

    class _FakeCEModel:
        config = SimpleNamespace(id2label={0: "negative", 1: "positive"})

        @classmethod
        def from_pretrained(cls, *args: Any, **kwargs: Any) -> _FakeCEModel:
            del args, kwargs
            return cls()

        def eval(self) -> _FakeCEModel:
            return self

        def __call__(self, **enc: Any) -> SimpleNamespace:
            bsz = enc["input_ids"].shape[0]
            logits = torch.tensor([[0.1, 0.9]] * bsz, dtype=torch.float32)
            return SimpleNamespace(logits=logits)

    fake_transformers = ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    fake_transformers.AutoModelForSequenceClassification = _FakeCEModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    reranker = LocalCrossEncoderReranker(model_name="mock/bge-reranker", timeout_s=2.0)
    docs = [{"id": "1", "text": "Lúa ST25 đạt 6,5 tấn/ha"}, {"id": "2", "text": "Cà phê vối"}]
    ranked1 = reranker.rerank("năng suất lúa st25", docs)
    ranked2 = reranker.rerank("năng suất lúa st25", docs)

    assert len(ranked1) == 2 and len(ranked2) == 2
    assert set_calls == [], f"cross_encoder mutated global torch.set_num_threads: {set_calls!r}"
    assert torch.get_num_threads() == initial_threads
