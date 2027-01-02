"""Thread-safe bounded job store for async `/api/ask/start` polling requests."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from fastapi import HTTPException

_STAGE_RANK: dict[str, int] = {
    "queued": 0,
    "entity_detect": 1,
    "queued_slm": 2,
    "plan": 2,
    "retrieve": 3,
    "format": 4,
    "partial_ready": 5,
    "synthesize": 6,
    "verify": 7,
    "done": 8,
    "error": 9,
    "cancelled": 9,
}


def _rank_for_stage(stage: str) -> int:
    if stage in _STAGE_RANK:
        return _STAGE_RANK[stage]
    if stage in {"polish", "polishing"}:
        return 7
    return -1


class _AskJobCancelled(Exception):
    """Internal signal raised when an async /api/ask/start job is cancelled by the user."""


AskJobCancelled = _AskJobCancelled


class _AskJobStore:
    """In-memory thread-safe store for async /api/ask/start polling jobs."""

    def __init__(
        self,
        *,
        ttl_s: float = 600.0,
        max_jobs: int = 64,
        max_workers: int = 8,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.max_jobs = int(max_jobs)
        self.max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="wikicrop-ask",
        )
        self._shutdown = False

    def _prune_locked(self, now: float) -> None:
        expired = [
            jid
            for jid, job in self._jobs.items()
            if (now - job["updated_at"]) > self.ttl_s
        ]
        for jid in expired:
            self._jobs.pop(jid, None)
        if len(self._jobs) > self.max_jobs:
            finished = sorted(
                (
                    (jid, job["updated_at"])
                    for jid, job in self._jobs.items()
                    if job["status"] not in {"queued", "running"}
                ),
                key=lambda x: x[1],
            )
            excess = len(self._jobs) - self.max_jobs
            for jid, _ in finished[: max(0, excess)]:
                self._jobs.pop(jid, None)

    @staticmethod
    def _set_step_states(steps: list[dict[str, str]], active_step: str | None) -> None:
        if not active_step:
            return
        ids = [s["id"] for s in steps]
        if active_step not in ids:
            return
        active_i = ids.index(active_step)
        for i, step in enumerate(steps):
            if i < active_i:
                step["status"] = "done"
            elif i == active_i:
                step["status"] = "active"
            else:
                step["status"] = "pending"

    def create(self, query: str, use_local_ai: bool, client_id: str = "default") -> dict[str, Any]:
        now = time.monotonic()
        job_id = uuid.uuid4().hex[:16]
        steps: list[dict[str, str]] = [
            {"id": "analyze", "label": "Phân tích & chuẩn hóa câu hỏi", "status": "active"},
            {"id": "retrieve", "label": "Truy vấn đồ thị Neo4j & dẫn chứng", "status": "pending"},
            {"id": "synthesize", "label": "Tổng hợp dữ kiện & bảng thông số", "status": "pending"},
        ]
        if use_local_ai:
            steps.append({"id": "polish", "label": "AI biên tập câu trả lời", "status": "pending"})
        job: dict[str, Any] = {
            "job_id": job_id,
            "client_id": client_id,
            "query": query,
            "use_local_ai": bool(use_local_ai),
            "status": "running",
            "stage": "queued",
            "stage_label": "Đang khởi tạo truy vấn...",
            "steps": steps,
            "partial_ready": False,
            "partial": None,
            "blocks": [],
            "blocks_done": 0,
            "blocks_editable_total": 0,
            "result": None,
            "error": None,
            "started_at": now,
            "updated_at": now,
            "cancel_event": threading.Event(),
        }
        with self._lock:
            self._prune_locked(now)
            active_jobs = [
                existing
                for existing in self._jobs.values()
                if existing["status"] in {"queued", "running"}
            ]
            active_for_client = sum(
                1 for existing in active_jobs if existing.get("client_id") == client_id
            )
            if active_for_client >= 8:
                raise HTTPException(
                    status_code=429,
                    detail="Too many active ask jobs for this client.",
                )
            if len(active_jobs) >= self.max_jobs:
                raise HTTPException(
                    status_code=503,
                    detail="Too many active ask jobs across all clients; please retry later.",
                )
            self._jobs[job_id] = job
            return self._snapshot_locked(job, now)

    def submit(
        self,
        fn_or_job_id: Callable[..., Any] | str,
        *args: Any,
        **kwargs: Any,
    ) -> Future[Any]:
        """Submit a background job callable onto the bounded ThreadPoolExecutor."""
        with self._lock:
            if self._shutdown:
                raise RuntimeError("AskJobStore has been shut down.")
        if isinstance(fn_or_job_id, str):
            if not args or not callable(args[0]):
                raise TypeError("Expected a callable target after job_id in submit().")
            fn = args[0]
            fn_args = args[1:]
            future = self._executor.submit(fn, *fn_args, **kwargs)
            with self._lock:
                job = self._jobs.get(fn_or_job_id)
                if job is not None:
                    job["future"] = future
            return future
        return self._executor.submit(fn_or_job_id, *args, **kwargs)

    def get_cancel_event(self, job_id: str) -> threading.Event | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job["cancel_event"] if job is not None else None

    def set_stage(
        self,
        job_id: str,
        stage: str,
        stage_label: str,
        active_step: str | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] not in {"queued", "running"}:
                return
            cur_rank = _rank_for_stage(str(job.get("stage") or "queued"))
            if job.get("partial_ready"):
                cur_rank = max(cur_rank, _STAGE_RANK["partial_ready"])
            if stage in {"queued", "queued_slm"} and "chờ" in str(stage_label or "").lower():
                if not job.get("partial_ready") and cur_rank < _STAGE_RANK["retrieve"]:
                    job["stage"] = "queued_slm"
                    job["stage_label"] = stage_label
                    job["updated_at"] = now
                    self._set_step_states(job["steps"], active_step)
                return
            new_rank = _rank_for_stage(stage)
            if new_rank < cur_rank:
                return
            if not job.get("use_local_ai"):
                job["status"] = "running"
            job["stage"] = stage
            job["stage_label"] = stage_label
            job["updated_at"] = now
            self._set_step_states(job["steps"], active_step)

    def update_stage(
        self,
        job_id: str,
        stage: str,
        stage_label: str = "",
        active_step: str | None = None,
    ) -> None:
        """Alias for set_stage()."""
        self.set_stage(job_id, stage, stage_label, active_step)

    def set_partial_and_blocks(
        self,
        job_id: str,
        partial: dict[str, Any],
        init_blocks: list[dict[str, Any]],
    ) -> None:
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] not in {"queued", "running"}:
                return
            copied_blocks = [
                {
                    "index": int(b.get("index", i)),
                    "block_id": str(b.get("block_id") or f"B{i + 1}"),
                    "status": str(b.get("status") or ("locked" if b.get("locked") else "pending")),
                    "text": str(b.get("text") or ""),
                    "locked": bool(b.get("locked")),
                    "polished": bool(b.get("polished")),
                    "_counted": False,
                }
                for i, b in enumerate(init_blocks)
            ]
            editable_total = sum(1 for b in copied_blocks if not b["locked"])
            job["status"] = "running"
            job["partial"] = copy.deepcopy(partial)
            job["partial_ready"] = True
            job["blocks"] = copied_blocks
            job["blocks_editable_total"] = editable_total
            job["blocks_done"] = 0
            if _rank_for_stage(str(job.get("stage") or "queued")) <= _rank_for_stage("polish"):
                job["stage"] = "polish"
            job["stage_label"] = (
                f"Đã tải xong đồ thị & dẫn chứng — AI đang biên tập khối 1/{editable_total}..."
                if editable_total > 0
                else "Đang hoàn tất câu trả lời..."
            )
            job["updated_at"] = now
            self._set_step_states(job["steps"], "polish")

    def set_partial(
        self,
        job_id: str,
        partial: dict[str, Any],
        init_blocks: list[dict[str, Any]] | None = None,
    ) -> None:
        """Alias for set_partial_and_blocks()."""
        self.set_partial_and_blocks(job_id, partial, init_blocks or [])

    def mark_block_start(self, job_id: str, idx: int, block_id: str) -> None:
        del block_id
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "running":
                return
            blocks = job["blocks"]
            if 0 <= idx < len(blocks) and not blocks[idx]["locked"]:
                blocks[idx]["status"] = "polishing"
                ordinal = sum(1 for b in blocks[: idx + 1] if not b["locked"])
                total = int(job["blocks_editable_total"] or ordinal)
                if _rank_for_stage(str(job.get("stage") or "queued")) <= _rank_for_stage("polish"):
                    job["stage"] = "polish"
                job["stage_label"] = f"AI đang biên tập khối {ordinal}/{total}..."
                job["updated_at"] = now

    def mark_block_done(
        self,
        job_id: str,
        idx: int,
        block_id: str,
        text: str,
        polished: bool,
    ) -> None:
        del block_id
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "running":
                return
            blocks = job["blocks"]
            if 0 <= idx < len(blocks):
                blk = blocks[idx]
                blk["status"] = "locked" if blk["locked"] else "done"
                blk["text"] = str(text or "")
                blk["polished"] = bool(polished)
                if not blk["locked"] and not blk["_counted"]:
                    blk["_counted"] = True
                    job["blocks_done"] = int(job["blocks_done"]) + 1
                done_n = int(job["blocks_done"])
                total_n = int(job["blocks_editable_total"])
                if total_n > 0:
                    job["stage_label"] = (
                        f"AI đã biên tập xong {done_n}/{total_n} khối..."
                        if done_n < total_n
                        else "Đang hoàn tất câu trả lời..."
                    )
                job["updated_at"] = now

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] not in {"queued", "running"}:
                return
            job["status"] = "done"
            job["stage"] = "done"
            job["stage_label"] = "Hoàn tất"
            for step in job["steps"]:
                step["status"] = "done"
            job["result"] = result
            job["updated_at"] = now
            self._prune_locked(now)

    def fail(self, job_id: str, error_msg: str) -> None:
        now = time.monotonic()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] not in {"queued", "running"}:
                return
            job["status"] = "error"
            job["stage"] = "error"
            job["stage_label"] = "Có lỗi xảy ra"
            job["error"] = str(error_msg or "Lỗi không xác định.")
            job["updated_at"] = now
            self._prune_locked(now)

    def cancel(self, job_id: str, client_id: str | None = None) -> bool:
        now = time.monotonic()
        caller_cid = str(client_id or "").strip()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            owner_cid = str(job.get("client_id") or "").strip()
            if owner_cid and caller_cid and caller_cid != owner_cid:
                return False
            job["cancel_event"].set()
            if job["status"] in {"queued", "running"}:
                job["status"] = "cancelled"
                job["stage"] = "cancelled"
                job["stage_label"] = "Đã hủy yêu cầu"
                job["updated_at"] = now
            return True

    @staticmethod
    def _snapshot_locked(job: dict[str, Any], now: float) -> dict[str, Any]:
        end_ts = now if job["status"] in {"queued", "running"} else job["updated_at"]
        return copy.deepcopy(
            {
                "job_id": job["job_id"],
                "query": job["query"],
                "use_local_ai": job["use_local_ai"],
                "status": job["status"],
                "stage": job["stage"],
                "stage_label": job["stage_label"],
                "steps": [dict(s) for s in job["steps"]],
                "partial_ready": bool(job["partial_ready"]),
                "partial": job["partial"],
                "blocks": [
                    {
                        "index": b["index"],
                        "block_id": b["block_id"],
                        "status": b["status"],
                        "text": b["text"],
                        "locked": b["locked"],
                        "polished": b["polished"],
                    }
                    for b in job["blocks"]
                ],
                "blocks_done": int(job["blocks_done"]),
                "blocks_editable_total": int(job["blocks_editable_total"]),
                "result": job["result"],
                "error": job["error"],
                "elapsed_ms": max(0, int((end_ts - job["started_at"]) * 1000)),
            }
        )

    def get_snapshot(self, job_id: str) -> dict[str, Any] | None:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return self._snapshot_locked(job, now)

    def get(self, job_id: str) -> dict[str, Any] | None:
        """Alias for get_snapshot()."""
        return self.get_snapshot(job_id)

    def shutdown(self, wait: bool = True, cancel_futures: bool = False) -> None:
        """Cancel active jobs and cleanly shut down the bounded worker pool."""
        with self._lock:
            self._shutdown = True
            for job in self._jobs.values():
                if job["status"] in {"queued", "running"}:
                    job["cancel_event"].set()
        self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)


AskJobStore = _AskJobStore

__all__ = [
    "_STAGE_RANK",
    "AskJobCancelled",
    "AskJobStore",
    "_AskJobCancelled",
    "_AskJobStore",
]
