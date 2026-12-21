"""Test-First (RED) cho Pha 1 WikiCrop-KG v6.0: Trích xuất AGY đa luồng 5-10 workers & SQLite WAL Resume."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from wikicrop_kg.extract.agy_transport import AgyError
from wikicrop_kg.extract.checkpoint_store import CheckpointStore


def _make_block(idx: int) -> dict[str, Any]:
    cid = f"u:{idx}:0000"
    txt = f"Lúa ST{idx} thích hợp đất phù sa, năng suất 7 tấn/ha."
    return {
        "block_id": f"blk:{idx}:000",
        "page_id": idx,
        "page_title": f"Lúa ST{idx}",
        "context_card": {"page_title": f"Lúa ST{idx}"},
        "unit_ids": [cid],
        "chunks": [{"chunk_id": cid, "chunk_kind": "prose_section", "heading_path": "Tổng quan", "clean_text": txt}],
        "rendered_prompt_text": f'[CHUNK id="{cid}"]\n{txt}\n[/CHUNK]',
        "total_chars": len(txt),
    }


def _valid_v60_json(blk: dict[str, Any]) -> str:
    cid = blk["chunks"][0]["chunk_id"]
    title = blk["page_title"]
    payload = {
        "entities": [
            {
                "local_id": "e1",
                "sub_label": "GiongCay",
                "ten": title,
                "aliases": [],
                "attributes": {},
                "evidence": [{"chunk_id": cid, "quote": title, "occurrence_index": 0}],
            }
        ],
        "trait_observations": [
            {
                "local_id": "o1",
                "subject_local_id": "e1",
                "attribute_canonical": "Năng suất",
                "qualifier_part": None,
                "qualifier_context": None,
                "trait_category": "yield_quality",
                "gia_tri_min": 7.0,
                "gia_tri_max": 7.0,
                "raw_value": "7",
                "unit_raw": "tấn/ha",
                "comparison_type": "absolute",
                "baseline_subject_name": None,
                "season": None,
                "stage_name": None,
                "condition_names": [],
                "location_names": [],
                "evidence": [{"chunk_id": cid, "quote": "năng suất 7 tấn/ha", "occurrence_index": 0}],
            }
        ],
        "pesticide_guidances": [],
        "cultivation_steps": [],
        "direct_relations": [],
        "coverage": [{"chunk_id": cid, "status": "EXTRACTED", "reason": None}],
        "unresolved": [],
    }
    return json.dumps(payload, ensure_ascii=False)


def _block_from_prompt(prompt: str, blocks_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    parsed = json.loads(prompt)
    return blocks_by_id[parsed["block_id"]]


def test_parallel_runner_8_workers_wal_thread_safety(tmp_path: Path) -> None:
    from wikicrop_kg.extract.parallel_runner import ParallelExtractionRunner

    blocks = [_make_block(i) for i in range(1, 25)]
    blocks_by_id = {b["block_id"]: b for b in blocks}

    lock = threading.Lock()
    active = 0
    peak = 0

    class _ConcurrentTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            nonlocal active, peak
            with lock:
                active += 1
                if active > peak:
                    peak = active
            try:
                time.sleep(0.03)
                blk = _block_from_prompt(prompt, blocks_by_id)
                return _valid_v60_json(blk), 100, 120, self.model_name
            finally:
                with lock:
                    active -= 1

    db_path = tmp_path / "checkpoints_v60.sqlite"
    runner = ParallelExtractionRunner(
        transport=_ConcurrentTransport(),
        db_path=db_path,
        workers=8,
        run_id="wikicrop-run-v6.0",
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
    )
    summary = runner.run(blocks, resume=True)
    assert summary["total"] == 24
    assert summary["ok"] == 24
    assert summary["fail"] == 0
    assert summary["cache_hits"] == 0
    assert summary["stopped_reason"] is None
    assert peak >= 4

    store = CheckpointStore(db_path)
    try:
        assert store.count_ok_records() == 24
    finally:
        store.close()


def test_parallel_runner_transient_retry_does_not_abort_batch(tmp_path: Path) -> None:
    from wikicrop_kg.extract.parallel_runner import ParallelExtractionRunner

    blocks = [_make_block(i) for i in range(1, 11)]
    blocks_by_id = {b["block_id"]: b for b in blocks}
    flaky_ids = {"blk:2:000", "blk:5:000", "blk:8:000"}
    attempts: dict[str, int] = {}
    lock = threading.Lock()

    class _FlakyTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            blk = _block_from_prompt(prompt, blocks_by_id)
            bid = blk["block_id"]
            with lock:
                attempts[bid] = attempts.get(bid, 0) + 1
                cnt = attempts[bid]
            if bid in flaky_ids and cnt == 1:
                raise AgyError("AGY_TIMEOUT" if bid != "blk:5:000" else "AGY_UNAVAILABLE: temp")
            return _valid_v60_json(blk), 80, 90, self.model_name

    db_path = tmp_path / "checkpoints_v60.sqlite"
    runner = ParallelExtractionRunner(
        transport=_FlakyTransport(),
        db_path=db_path,
        workers=5,
        run_id="wikicrop-run-v6.0",
        max_transient_retries=2,
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
    )
    summary = runner.run(blocks, resume=True)
    assert summary["ok"] == 10
    assert summary["fail"] == 0
    assert summary["stopped_reason"] is None
    assert all(attempts[fid] == 2 for fid in flaky_ids)


def test_parallel_runner_adaptive_throttle_on_quota_and_clean_resume(tmp_path: Path) -> None:
    from wikicrop_kg.extract.parallel_runner import ParallelExtractionRunner

    blocks = [_make_block(i) for i in range(1, 17)]
    blocks_by_id = {b["block_id"]: b for b in blocks}
    completed_first: set[str] = set()
    lock = threading.Lock()

    class _QuotaTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            blk = _block_from_prompt(prompt, blocks_by_id)
            bid = blk["block_id"]
            with lock:
                if len(completed_first) >= 6:
                    raise AgyError("AGY_QUOTA_EXCEEDED: 429 rate limit")
                completed_first.add(bid)
            time.sleep(0.01)
            return _valid_v60_json(blk), 80, 90, self.model_name

    db_path = tmp_path / "checkpoints_v60.sqlite"
    runner1 = ParallelExtractionRunner(
        transport=_QuotaTransport(),
        db_path=db_path,
        workers=6,
        run_id="wikicrop-run-v6.0",
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
        max_consecutive_quota_errors=3,
    )
    s1 = runner1.run(blocks, resume=True)
    assert s1["stopped_reason"] == "AGY_QUOTA_EXCEEDED"
    assert s1["effective_workers"] < 6
    assert s1["ok"] >= 1

    # Resume with healthy transport: must skip all previously completed blocks
    called_second: list[str] = []

    class _HealthyTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            blk = _block_from_prompt(prompt, blocks_by_id)
            with lock:
                called_second.append(blk["block_id"])
            return _valid_v60_json(blk), 80, 90, self.model_name

    runner2 = ParallelExtractionRunner(
        transport=_HealthyTransport(),
        db_path=db_path,
        workers=6,
        run_id="wikicrop-run-v6.0",
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
    )
    s2 = runner2.run(blocks, resume=True)
    assert s2["ok"] == 16
    assert s2["fail"] == 0
    assert s2["cache_hits"] == s1["ok"]
    assert not (set(called_second) & completed_first)


def test_parallel_runner_resume_after_interrupt_and_pass1_ok(tmp_path: Path) -> None:
    from wikicrop_kg.extract.parallel_runner import BlockExtractorV60, ParallelExtractionRunner

    blocks = [_make_block(i) for i in range(1, 11)]
    blocks_by_id = {b["block_id"]: b for b in blocks}
    db_path = tmp_path / "checkpoints_v60.sqlite"
    store = CheckpointStore(db_path)
    try:
        meta_ext = BlockExtractorV60(transport=None, checkpoint_store=store, run_id="wikicrop-run-v6.0")  # type: ignore[arg-type]
        for b in blocks[:4]:
            store.save_record(
                block_id=b["block_id"],
                page_id=b["page_id"],
                run_id="wikicrop-run-v6.0",
                input_hash=meta_ext.input_hash(b),
                prompt_hash=meta_ext.prompt_hash,
                schema_hash=meta_ext.schema_hash,
                pass_used="pass1",
                model_used="mock-hydrogen-medium",
                status="OK",
                result_dict=json.loads(_valid_v60_json(b)),
                trace_dict={"cache_hit": False},
                error_text=None,
                latency_ms=10,
            )
        for b in blocks[4:6]:
            store.save_record(
                block_id=b["block_id"],
                page_id=b["page_id"],
                run_id="wikicrop-run-v6.0",
                input_hash=meta_ext.input_hash(b),
                prompt_hash=meta_ext.prompt_hash,
                schema_hash=meta_ext.schema_hash,
                pass_used="pass1",
                model_used="mock-hydrogen-medium",
                status="PASS1_OK",
                result_dict=json.loads(_valid_v60_json(b)),
                trace_dict={"cache_hit": False},
                error_text=None,
                latency_ms=10,
            )
    finally:
        store.close()

    pass1_calls: list[str] = []
    lock = threading.Lock()

    class _ResumeTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            # Critic calls return PASS verdict; extract calls return v60 JSON
            if "auditor" in system_prompt.lower() or "kiểm toán" in system_prompt.lower():
                return json.dumps({"verdict": "PASS", "missed_facts": [], "issues": [], "coverage_gaps": []}), 40, 40, self.model_name
            blk = _block_from_prompt(prompt, blocks_by_id)
            with lock:
                pass1_calls.append(blk["block_id"])
            return _valid_v60_json(blk), 80, 90, self.model_name

    runner = ParallelExtractionRunner(
        transport=_ResumeTransport(),
        db_path=db_path,
        workers=4,
        run_id="wikicrop-run-v6.0",
        max_critique_rounds=1,
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
    )
    summary = runner.run(blocks, resume=True)
    assert summary["ok"] == 10
    assert summary["fail"] == 0
    assert summary["cache_hits"] == 4
    # PASS1_OK blocks (5, 6) must NOT re-run Pass 1 extraction
    for b in blocks[:6]:
        assert b["block_id"] not in pass1_calls
    for b in blocks[6:]:
        assert b["block_id"] in pass1_calls


def test_parallel_runner_12_workers_step_down_and_critique_round_resume(tmp_path: Path) -> None:
    from wikicrop_kg.extract.parallel_runner import BlockExtractorV60, ParallelExtractionRunner

    blocks = [_make_block(i) for i in range(1, 29)]
    blocks_by_id = {b["block_id"]: b for b in blocks}
    db_path = tmp_path / "checkpoints_v60.sqlite"
    lock = threading.Lock()
    active = 0
    peak = 0
    seen_ok = 0

    class _TwelveWorkerQuotaTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            nonlocal active, peak, seen_ok
            with lock:
                active += 1
                if active > peak:
                    peak = active
            try:
                time.sleep(0.02)
                blk = _block_from_prompt(prompt, blocks_by_id)
                with lock:
                    if seen_ok >= 14:
                        raise AgyError("AGY_QUOTA_EXCEEDED: HTTP 429")
                    seen_ok += 1
                return _valid_v60_json(blk), 90, 100, self.model_name
            finally:
                with lock:
                    active -= 1

    runner = ParallelExtractionRunner(
        transport=_TwelveWorkerQuotaTransport(),
        db_path=db_path,
        workers=12,
        run_id="wikicrop-run-v6.0",
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
        max_consecutive_quota_errors=4,
    )
    s1 = runner.run(blocks, resume=True)
    assert s1["stopped_reason"] == "AGY_QUOTA_EXCEEDED"
    assert s1["effective_workers"] < 12
    assert s1["ok"] >= 1
    assert peak >= 6

    # Save a PASS1_OK block with completed_critique_rounds=1 and verify resume preserves it
    store = CheckpointStore(db_path)
    try:
        ext = BlockExtractorV60(transport=None, checkpoint_store=store, run_id="wikicrop-run-v6.0")  # type: ignore[arg-type]
        target = blocks[-1]
        store.save_record(
            block_id=target["block_id"],
            page_id=target["page_id"],
            run_id="wikicrop-run-v6.0",
            input_hash=ext.input_hash(target),
            prompt_hash=ext.prompt_hash,
            schema_hash=ext.schema_hash,
            pass_used="pass1",
            model_used="mock-hydrogen-medium",
            status="PASS1_OK",
            result_dict=json.loads(_valid_v60_json(target)),
            trace_dict={"completed_critique_rounds": 1},
            error_text=None,
            latency_ms=10,
        )
    finally:
        store.close()

    critic_calls = 0

    class _FinishTransport:
        model_name = "mock-hydrogen-medium"

        def extract_raw(self, prompt: str, system_prompt: str, schema: dict[str, Any], **_kw: Any) -> tuple[str, int, int, str]:
            nonlocal critic_calls
            if "auditor" in system_prompt.lower() or "kiểm toán" in system_prompt.lower():
                with lock:
                    critic_calls += 1
                return json.dumps({"verdict": "PASS", "missed_facts": [], "issues": [], "coverage_gaps": []}), 30, 30, self.model_name
            blk = _block_from_prompt(prompt, blocks_by_id)
            return _valid_v60_json(blk), 90, 100, self.model_name

    runner2 = ParallelExtractionRunner(
        transport=_FinishTransport(),
        db_path=db_path,
        workers=12,
        run_id="wikicrop-run-v6.0",
        max_critique_rounds=1,
        transient_backoff_s=0.005,
        quota_backoff_steps=(0.01, 0.02),
    )
    s2 = runner2.run(blocks, resume=True)
    assert s2["ok"] == 28
    assert s2["fail"] == 0
