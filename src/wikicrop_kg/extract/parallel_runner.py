"""Trình trích xuất song song v6.0 (AGY CLI, 1..16 workers, adaptive throttle & SQLite WAL 2-tier resume)."""

from __future__ import annotations

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import canonical_json, content_hash
from wikicrop_kg.extract.agy_transport import AgyError, ExtractorPort
from wikicrop_kg.extract.checkpoint_store import CheckpointStore
from wikicrop_kg.extract.prompts_v60 import (
    CRITIQUE_PROMPT_VERSION_V60,
    KNOWLEDGE_PROMPT_VERSION_V60,
    SYSTEM_CRITIQUE_V60,
    SYSTEM_EXTRACT_V60,
    SYSTEM_GLEAN_REVISE_V60,
    SYSTEM_REPAIR_V60,
)
from wikicrop_kg.extract.schemas_v60 import (
    BlockExtractionV60,
    ChunkCoverageV60,
    CritiqueVerdictV60,
    validate_block_extraction_v60,
)


def _is_quota_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return (
        "AGY_QUOTA_EXCEEDED" in msg
        or "AGY_COOLDOWN" in msg
        or "429" in msg
        or "RATE LIMIT" in msg
    )


def _is_auth_error(exc: Exception) -> bool:
    return "AGY_AUTH_REQUIRED" in str(exc).upper()


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return msg.startswith(("AGY_TIMEOUT", "AGY_UNAVAILABLE"))


def _extraction_item_count(ext: BlockExtractionV60) -> int:
    return (
        len(ext.entities)
        + len(ext.trait_observations)
        + len(ext.cultivation_steps)
        + len(ext.pesticide_guidances)
        + len(ext.direct_relations)
    )


def _is_substantive_content_block(block: dict[str, Any]) -> bool:
    chunks = block.get("chunks") or []
    total_chars = sum(len(str(c.get("clean_text") or "").strip()) for c in chunks)
    if total_chars < 200:
        return False
    combined = " ".join(str(c.get("clean_text") or "").lower() for c in chunks)
    return not ("chưa xác định, cần bổ sung nguồn" in combined and total_chars < 300)


def _build_payload_v60(block: dict[str, Any]) -> dict[str, Any]:
    rendered = block.get("rendered_prompt_text")
    if rendered is None:
        rendered = "\n\n".join(
            f'[CHUNK id="{c["chunk_id"]}"]\n{c.get("clean_text", "")}\n[/CHUNK]'
            for c in block.get("chunks", [])
        )
    return {
        "block_id": block["block_id"],
        "page_id": block["page_id"],
        "page_title": block.get("page_title", ""),
        "context_card": block.get("context_card", {}),
        "rendered_text": rendered,
        "chunk_ids": [c["chunk_id"] for c in block.get("chunks", [])],
    }


_EXCLUDED_PAGE_TYPES = frozenset({"main_page", "redirect", "junk"})
_PASSING_MENTION_PAGE_TYPES = frozenset({"variety_list", "non_crop_guide"})


def _filter_passing_mention_crop_stubs(
    result: BlockExtractionV60,
    page_type: str,
) -> tuple[BlockExtractionV60, list[str]]:
    """Avoid minting ungrounded CayTrong stub entities from variety_list / non_crop_guide passing mentions."""
    if page_type not in _PASSING_MENTION_PAGE_TYPES or not result.entities:
        return result, []
    referenced_ids: set[str] = set()
    for obs in result.trait_observations:
        referenced_ids.add(obs.subject_local_id)
    for pg in result.pesticide_guidances:
        referenced_ids.add(pg.subject_local_id)
    for step in result.cultivation_steps:
        referenced_ids.add(step.subject_local_id)
    for rel in result.direct_relations:
        referenced_ids.add(rel.source_local_id)
        referenced_ids.add(rel.target_local_id)

    kept_entities = []
    dropped_names: list[str] = []
    for ent in result.entities:
        if ent.sub_label == "CayTrong" and ent.local_id not in referenced_ids:
            dropped_names.append(ent.ten)
            continue
        kept_entities.append(ent)
    if not dropped_names:
        return result, []
    filtered = result.model_copy(update={"entities": kept_entities})
    return filtered, dropped_names


def _configure_wal_busy_timeout(store: CheckpointStore) -> None:
    lock = getattr(store, "_lock", None)
    conn = getattr(store, "_conn", None)
    if conn is None:
        return
    if lock is not None:
        with lock:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=30000;")
    else:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")


class BlockExtractorV60:
    """Bộ trích xuất 1 ExtractionBlock theo schema v6.0 với checkpoint 2 nấc và repair tự động."""

    def __init__(
        self,
        transport: ExtractorPort | None = None,
        checkpoint_store: CheckpointStore | None = None,
        *,
        run_id: str = "wikicrop-run-v6.0",
        pass1_model: str | None = None,
        pass2_model: str | None = None,
        max_critique_rounds: int = 0,
    ) -> None:
        self.transport = transport
        self.checkpoint_store = checkpoint_store
        self.run_id = run_id
        self.pass1_model = pass1_model or settings.agy_model_pass1
        self.pass2_model = pass2_model or settings.agy_model_pass2
        self.max_critique_rounds = max(0, int(max_critique_rounds))
        self.schema = BlockExtractionV60.model_json_schema()
        self.critique_schema = CritiqueVerdictV60.model_json_schema()
        self.schema_hash = content_hash(self.schema)
        self.prompt_hash = content_hash([
            KNOWLEDGE_PROMPT_VERSION_V60,
            SYSTEM_EXTRACT_V60,
            SYSTEM_REPAIR_V60,
            SYSTEM_GLEAN_REVISE_V60,
            CRITIQUE_PROMPT_VERSION_V60,
            SYSTEM_CRITIQUE_V60,
        ])

    def input_hash(self, block: dict[str, Any]) -> str:
        return content_hash(_build_payload_v60(block))

    def _call_transport(
        self,
        *,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        repair_context: str | None = None,
        max_output_tokens: int = 16384,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
        if self.transport is None:
            raise AgyError("AGY_UNAVAILABLE: transport is None")
        return self.transport.extract_raw(
            prompt=prompt,
            system_prompt=system_prompt,
            schema=schema,
            repair_context=repair_context,
            timeout_s=settings.agy_timeout_s,
            max_output_tokens=max_output_tokens,
            model_override=model_override or self.pass1_model,
        )

    def _run_extract_with_repair(
        self,
        block: dict[str, Any],
        payload_str: str,
        trace: dict[str, Any],
        *,
        model_override: str | None = None,
        initial_system_prompt: str | None = None,
        initial_repair_context: str | None = None,
    ) -> tuple[BlockExtractionV60 | None, list[str]]:
        sys_prompt = initial_system_prompt or SYSTEM_EXTRACT_V60
        repair_context = initial_repair_context
        last_errors: list[str] = []

        for attempt in range(2):
            raw, in_tok, out_tok, actual_model = self._call_transport(
                prompt=payload_str,
                system_prompt=sys_prompt,
                schema=self.schema,
                repair_context=repair_context,
                max_output_tokens=16384,
                model_override=model_override or self.pass1_model,
            )
            trace["calls"].append({
                "attempt": attempt,
                "model": actual_model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "response_hash": content_hash(raw),
            })
            try:
                parsed = BlockExtractionV60.model_validate_json(raw)
                issues = validate_block_extraction_v60(parsed, block)
                if not issues:
                    if not parsed.block_id:
                        parsed.block_id = str(block["block_id"])
                    if not parsed.page_id:
                        parsed.page_id = int(block["page_id"])
                    trace["repairs_used"] += attempt
                    return parsed, []
                last_errors = [f"{i.code}:{i.local_id}:{i.message}" for i in issues]
            except ValidationError as exc:
                last_errors = [f"SCHEMA_VALIDATION_ERROR:{exc.error_count()}:{exc}"]
            except ValueError as exc:
                last_errors = [f"VALUE_ERROR:{exc}"]

            trace["validation_errors"].extend(last_errors)
            repair_payload: dict[str, Any] = {
                "previous_output_excerpt": raw[:120000],
                "validation_issues": last_errors[:25],
            }
            if initial_repair_context:
                repair_payload["prior_glean_context"] = initial_repair_context[:40000]
            repair_context = canonical_json(repair_payload)
            sys_prompt = initial_system_prompt or SYSTEM_REPAIR_V60

        return None, last_errors

    def _run_critique_rounds(
        self,
        block: dict[str, Any],
        current: BlockExtractionV60,
        payload_str: str,
        trace: dict[str, Any],
        *,
        input_hash: str,
        pass_used: str,
        model_used: str,
        t0: float,
    ) -> BlockExtractionV60:
        if self.max_critique_rounds <= 0:
            return current

        trace.setdefault("critique_rounds", [])
        completed = int(trace.get("completed_critique_rounds") or 0)
        best = current

        for round_idx in range(completed + 1, self.max_critique_rounds + 1):
            crit_prompt = json.dumps(
                {
                    "block_id": block["block_id"],
                    "block": json.loads(payload_str),
                    "current_extraction": best.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )
            raw_crit, in_tok, out_tok, crit_model = self._call_transport(
                prompt=crit_prompt,
                system_prompt=SYSTEM_CRITIQUE_V60,
                schema=self.critique_schema,
                max_output_tokens=4096,
                model_override=self.pass1_model,
            )
            trace["calls"].append({
                "attempt": f"critic_{round_idx}",
                "model": crit_model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "response_hash": content_hash(raw_crit),
            })
            try:
                verdict = CritiqueVerdictV60.model_validate_json(raw_crit)
            except (ValidationError, ValueError) as exc:
                trace["critique_rounds"].append({
                    "round": round_idx,
                    "verdict": "CRITIQUE_PARSE_ERROR",
                    "error": str(exc)[:200],
                })
                break

            trace["critique_rounds"].append({
                "round": round_idx,
                "verdict": verdict.verdict,
                "missed_count": len(verdict.missed_facts),
                "issues_count": len(verdict.issues),
                "coverage_gaps": list(verdict.coverage_gaps),
            })

            if verdict.verdict == "PASS" or (
                not verdict.missed_facts and not verdict.issues and not verdict.coverage_gaps
            ):
                trace["completed_critique_rounds"] = round_idx
                break

            revise_ctx = canonical_json({
                "current_extraction": best.model_dump(mode="json"),
                "auditor_critique": verdict.model_dump(mode="json"),
            })
            revised, _errs = self._run_extract_with_repair(
                block,
                payload_str,
                trace,
                model_override=self.pass2_model,
                initial_system_prompt=SYSTEM_GLEAN_REVISE_V60,
                initial_repair_context=revise_ctx,
            )
            if revised is not None:
                best_total = _extraction_item_count(best)
                rev_total = _extraction_item_count(revised)
                allowed_drop = 0 if len(verdict.issues) == 0 else (len(verdict.issues) + 2)
                max_drop = 0 if len(verdict.issues) == 0 else max(allowed_drop, int(best_total * 0.10))
                if best_total > 0 and rev_total < best_total - max_drop:
                    trace["critique_rounds"][-1]["monotonicity_rejected"] = True
                    trace["critique_rounds"][-1]["kept_count"] = best_total
                    trace["critique_rounds"][-1]["dropped_rev_count"] = rev_total
                else:
                    best = revised
            trace["completed_critique_rounds"] = round_idx
            if self.checkpoint_store is not None:
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=int(block["page_id"]),
                    run_id=self.run_id,
                    input_hash=input_hash,
                    prompt_hash=self.prompt_hash,
                    schema_hash=self.schema_hash,
                    pass_used=pass_used,
                    model_used=crit_model or model_used,
                    status="PASS1_OK",
                    result_dict=best.model_dump(mode="json"),
                    trace_dict=trace,
                    error_text=None,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )

        return best

    def _is_deterministic_skip(self, block: dict[str, Any]) -> str | None:
        ctx = block.get("context_card") or {}
        if block.get("reanchor_to_page_id") is not None or ctx.get("reanchor_to_page_id") is not None:
            return "Skipped copy-paste duplicate reanchored to canonical page"
        flags = ctx.get("flags") or ()
        if "source_copy_paste_mismatch" in flags:
            return "Skipped source_copy_paste_mismatch"
        if ctx.get("page_type") in _EXCLUDED_PAGE_TYPES:
            return "Skipped non-domain page_type"
        chunks = block.get("chunks") or []
        if chunks and all(
            bool(c.get("is_reference_section") or c.get("chunk_kind") == "reference_section")
            for c in chunks
        ):
            return "Skipped reference-only block"
        return None

    def extract_block(
        self,
        block: dict[str, Any],
        *,
        resume: bool = True,
    ) -> tuple[BlockExtractionV60, dict[str, Any]]:
        payload = _build_payload_v60(block)
        payload_str = json.dumps(payload, ensure_ascii=False)
        ih = content_hash(payload)

        ctx = block.get("context_card") or {}
        page_type = str(ctx.get("page_type") or block.get("page_type") or "")
        entity_scope = str(ctx.get("entity_scope") or block.get("entity_scope") or "")
        chunks = block.get("chunks") or []
        is_ref_block = bool(
            chunks
            and all(
                bool(c.get("is_reference_section") or c.get("chunk_kind") == "reference_section")
                for c in chunks
            )
        )
        exclude_from_retrieval = bool(
            block.get("exclude_from_retrieval")
            or ctx.get("exclude_from_retrieval")
            or page_type in _EXCLUDED_PAGE_TYPES
            or is_ref_block
        )

        if resume and self.checkpoint_store is not None:
            cached = self.checkpoint_store.get_succeeded(
                block["block_id"],
                ih,
                self.schema_hash,
                prompt_hash=self.prompt_hash,
            )
            if cached is not None:
                res = BlockExtractionV60.model_validate(cached["result"])
                return res, {**cached["trace"], "cache_hit": True}

        t0 = time.monotonic()
        trace: dict[str, Any] = {
            "block_id": block["block_id"],
            "page_id": int(block["page_id"]),
            "run_id": self.run_id,
            "prompt_version": KNOWLEDGE_PROMPT_VERSION_V60,
            "repairs_used": 0,
            "calls": [],
            "validation_errors": [],
            "cache_hit": False,
            "page_type": page_type,
            "entity_scope": entity_scope,
            "is_reference_section": is_ref_block,
            "exclude_from_retrieval": exclude_from_retrieval,
        }

        skip_note = self._is_deterministic_skip(block)
        if skip_note is not None:
            skip_res = BlockExtractionV60(
                block_id=str(block["block_id"]),
                page_id=int(block["page_id"]),
                coverage=[
                    ChunkCoverageV60(chunk_id=c["chunk_id"], status="NO_DOMAIN_FACT", note=skip_note)
                    for c in block.get("chunks", [])
                ],
            )
            trace["skipped_non_domain"] = True
            if self.checkpoint_store is not None:
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=int(block["page_id"]),
                    run_id=self.run_id,
                    input_hash=ih,
                    prompt_hash=self.prompt_hash,
                    schema_hash=self.schema_hash,
                    pass_used="deterministic_skip",
                    model_used="none",
                    status="OK",
                    result_dict=skip_res.model_dump(mode="json"),
                    trace_dict=trace,
                    error_text=None,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
            return skip_res, trace

        result: BlockExtractionV60 | None = None
        pass_used = "pass1"
        actual_model = self.pass1_model
        errs: list[str] = []

        if resume and self.checkpoint_store is not None:
            draft = self.checkpoint_store.get_pass1_draft(
                block["block_id"],
                ih,
                self.schema_hash,
                self.prompt_hash,
            )
            if draft is not None:
                result = BlockExtractionV60.model_validate(draft["result"])
                draft_trace = draft.get("trace") or {}
                trace["calls"].extend(draft_trace.get("calls", []))
                trace["repairs_used"] = int(draft_trace.get("repairs_used", 0))
                trace["completed_critique_rounds"] = int(draft_trace.get("completed_critique_rounds") or 0)
                if isinstance(draft_trace.get("critique_rounds"), list):
                    trace["critique_rounds"] = list(draft_trace["critique_rounds"])
                trace["resumed_from_pass1_draft"] = True
                pass_used = str(draft.get("pass_used") or pass_used)
                actual_model = str(draft.get("model_used") or actual_model)

        if result is None:
            result, errs = self._run_extract_with_repair(
                block,
                payload_str,
                trace,
                model_override=self.pass1_model,
            )
            if result is None and self.pass2_model != self.pass1_model:
                pass_used = "pass2"
                actual_model = self.pass2_model
                res2, errs2 = self._run_extract_with_repair(
                    block,
                    payload_str,
                    trace,
                    model_override=self.pass2_model,
                )
                if res2 is not None:
                    result = res2
                    errs = []
                else:
                    errs = errs2
            elif (
                result is not None
                and self.pass2_model != self.pass1_model
                and _extraction_item_count(result) == 0
                and _is_substantive_content_block(block)
            ):
                pass_used = "pass2_zero_yield"
                actual_model = self.pass2_model
                res2, _errs2 = self._run_extract_with_repair(
                    block,
                    payload_str,
                    trace,
                    model_override=self.pass2_model,
                )
                if res2 is not None and _extraction_item_count(res2) > 0:
                    result = res2

            if result is not None and self.checkpoint_store is not None and self.max_critique_rounds > 0:
                draft_model = trace["calls"][-1]["model"] if trace["calls"] else actual_model
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=int(block["page_id"]),
                    run_id=self.run_id,
                    input_hash=ih,
                    prompt_hash=self.prompt_hash,
                    schema_hash=self.schema_hash,
                    pass_used=pass_used,
                    model_used=draft_model,
                    status="PASS1_OK",
                    result_dict=result.model_dump(mode="json"),
                    trace_dict=trace,
                    error_text=None,
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )

        if result is None:
            if self.checkpoint_store is not None:
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=int(block["page_id"]),
                    run_id=self.run_id,
                    input_hash=ih,
                    prompt_hash=self.prompt_hash,
                    schema_hash=self.schema_hash,
                    pass_used=pass_used,
                    model_used=actual_model,
                    status="FAILED",
                    result_dict=None,
                    trace_dict=trace,
                    error_text="; ".join(errs[:10]),
                    latency_ms=int((time.monotonic() - t0) * 1000),
                )
            raise AgyError(f"EXTRACTION_FAILED:{block['block_id']}:{errs[:3]}")

        result = self._run_critique_rounds(
            block,
            result,
            payload_str,
            trace,
            input_hash=ih,
            pass_used=pass_used,
            model_used=actual_model,
            t0=t0,
        )

        result, filtered_stubs = _filter_passing_mention_crop_stubs(result, page_type)
        if filtered_stubs:
            trace["filtered_stub_entities"] = filtered_stubs

        if trace["calls"]:
            actual_model = str(trace["calls"][-1]["model"])

        if self.checkpoint_store is not None:
            self.checkpoint_store.save_record(
                block_id=block["block_id"],
                page_id=int(block["page_id"]),
                run_id=self.run_id,
                input_hash=ih,
                prompt_hash=self.prompt_hash,
                schema_hash=self.schema_hash,
                pass_used=pass_used,
                model_used=actual_model,
                status="OK",
                result_dict=result.model_dump(mode="json"),
                trace_dict=trace,
                error_text=None,
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
        return result, trace


class ParallelExtractionRunner:
    """Chạy `BlockExtractorV60` song song 1..16 luồng với adaptive throttle và SQLite WAL resume."""

    def __init__(
        self,
        transport: ExtractorPort,
        db_path: Path,
        *,
        workers: int = 12,
        run_id: str = "wikicrop-run-v6.0",
        pass1_model: str | None = None,
        pass2_model: str | None = None,
        max_critique_rounds: int = 0,
        max_transient_retries: int = 2,
        transient_backoff_s: float = 0.5,
        quota_backoff_steps: tuple[float, ...] = (5.0, 15.0, 30.0),
        max_consecutive_quota_errors: int = 4,
    ) -> None:
        if not (1 <= int(workers) <= 16):
            raise ValueError(f"workers must be between 1 and 16, got {workers}")
        self.transport = transport
        self.db_path = Path(db_path)
        self.workers = int(workers)
        self.run_id = run_id
        self.pass1_model = pass1_model or settings.agy_model_pass1
        self.pass2_model = pass2_model or settings.agy_model_pass2
        self.max_critique_rounds = max(0, int(max_critique_rounds))
        self.max_transient_retries = max(0, int(max_transient_retries))
        self.transient_backoff_s = float(transient_backoff_s)
        self.quota_backoff_steps = tuple(float(x) for x in quota_backoff_steps) or (0.05,)
        self.max_consecutive_quota_errors = max(1, int(max_consecutive_quota_errors))

        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._external_cancel: threading.Event | None = None
        self._active = 0
        self._effective_workers = self.workers
        self._consecutive_quota_errors = 0
        self._stopped_reason: str | None = None

    def _acquire_slot(self) -> bool:
        with self._cond:
            while self._active >= self._effective_workers and not self._stop_event.is_set():
                self._cond.wait(timeout=0.05)
            if self._stop_event.is_set():
                return False
            self._active += 1
            return True

    def _release_slot(self) -> None:
        with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()

    def _record_quota_hit(self) -> tuple[bool, float]:
        with self._cond:
            self._consecutive_quota_errors += 1
            prev = self._effective_workers
            if prev > 2:
                self._effective_workers = min(prev - 1, max(2, int(prev * 0.66)))
            elif prev == 2:
                self._effective_workers = 1
            step_idx = min(self._consecutive_quota_errors - 1, len(self.quota_backoff_steps) - 1)
            base_delay = self.quota_backoff_steps[step_idx]
            should_stop = self._consecutive_quota_errors >= self.max_consecutive_quota_errors
            if should_stop and self._stopped_reason is None:
                self._stopped_reason = "AGY_QUOTA_EXCEEDED"
                self._stop_event.set()
            self._cond.notify_all()
        jitter = random.uniform(0.85, 1.15)
        return should_stop, base_delay * jitter

    def _record_auth_failure(self) -> None:
        with self._cond:
            if self._stopped_reason is None:
                self._stopped_reason = "AGY_AUTH_REQUIRED"
            self._stop_event.set()
            self._cond.notify_all()

    def _record_success(self) -> None:
        with self._cond:
            self._consecutive_quota_errors = 0

    def _process_one(
        self,
        extractor: BlockExtractorV60,
        block: dict[str, Any],
        *,
        resume: bool,
    ) -> tuple[str, str | None]:
        bid = str(block["block_id"])
        ih = extractor.input_hash(block)
        if resume and extractor.checkpoint_store is not None:
            cached = extractor.checkpoint_store.get_succeeded(
                bid,
                ih,
                extractor.schema_hash,
                prompt_hash=extractor.prompt_hash,
            )
            if cached is not None:
                return "cache_hit", None

        for attempt in range(self.max_transient_retries + 1):
            if self._stop_event.is_set() or (self._external_cancel is not None and self._external_cancel.is_set()):
                return "stopped", None
            if not self._acquire_slot():
                return "stopped", None
            retry_delay: float | None = None
            retry_err: str | None = None
            try:
                _res, trace = extractor.extract_block(block, resume=resume)
                self._record_success()
                return ("cache_hit" if trace.get("cache_hit") else "ok"), None
            except Exception as exc:  # noqa: BLE001
                if _is_auth_error(exc):
                    self._record_auth_failure()
                    return "stopped", str(exc)
                if _is_quota_error(exc):
                    should_stop, delay = self._record_quota_hit()
                    if should_stop:
                        return "stopped", str(exc)
                    if attempt < self.max_transient_retries:
                        retry_delay = delay
                    else:
                        return "fail", str(exc)
                elif _is_transient_error(exc) and attempt < self.max_transient_retries:
                    retry_delay = self.transient_backoff_s * (2 ** attempt) * random.uniform(0.85, 1.15)
                else:
                    return "fail", str(exc)
                retry_err = str(exc)
            finally:
                self._release_slot()
            if retry_delay is not None:
                if self._external_cancel is not None and self._external_cancel.is_set():
                    return "stopped", retry_err
                self._stop_event.wait(retry_delay)

        return "fail", f"EXHAUSTED_RETRIES:{bid}"

    def run(
        self,
        blocks: list[dict[str, Any]],
        *,
        resume: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Thực thi toàn bộ danh sách `blocks` song song và trả về báo cáo tổng hợp."""
        t0 = time.monotonic()
        self._external_cancel = cancel_event
        with self._cond:
            self._stop_event.clear()
            self._active = 0
            self._effective_workers = self.workers
            self._consecutive_quota_errors = 0
            self._stopped_reason = None

        store = CheckpointStore(self.db_path)
        _configure_wal_busy_timeout(store)
        extractor = BlockExtractorV60(
            transport=self.transport,
            checkpoint_store=store,
            run_id=self.run_id,
            pass1_model=self.pass1_model,
            pass2_model=self.pass2_model,
            max_critique_rounds=self.max_critique_rounds,
        )

        ok_count = 0
        fail_count = 0
        cache_hits = 0
        done_count = 0
        total_count = len(blocks)
        errors: list[str] = []

        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                futures = [
                    pool.submit(self._process_one, extractor, blk, resume=resume)
                    for blk in blocks
                ]
                for fut in as_completed(futures):
                    status, err = fut.result()
                    done_count += 1
                    if status == "cache_hit":
                        ok_count += 1
                        cache_hits += 1
                    elif status == "ok":
                        ok_count += 1
                    elif status == "fail":
                        fail_count += 1
                        if err:
                            errors.append(err[:240])
                    if (
                        status == "ok"
                        or done_count == total_count
                        or done_count % 20 == 0
                        or self._stopped_reason is not None
                    ):
                        print(
                            f"[{done_count}/{total_count}] ok={ok_count} cache={cache_hits} "
                            f"fail={fail_count} eff_w={self._effective_workers} status={status}",
                            flush=True,
                        )
        finally:
            store.close()

        return {
            "total": len(blocks),
            "ok": ok_count,
            "fail": fail_count,
            "cache_hits": cache_hits,
            "stopped_reason": self._stopped_reason,
            "effective_workers": self._effective_workers,
            "errors": errors,
            "elapsed_ms": int((time.monotonic() - t0) * 1000),
        }
