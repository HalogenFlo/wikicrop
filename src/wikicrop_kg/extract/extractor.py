"""Bộ điều phối trích xuất từng ExtractionBlock: Pass-1 + tối đa 1 Repair + Pass-2 Escalation."""

from __future__ import annotations

import inspect
import json
import time
from typing import Any

from pydantic import ValidationError

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import canonical_json, content_hash
from wikicrop_kg.extract.agy_transport import AgyError, AgyTransport, ExtractorPort
from wikicrop_kg.extract.checkpoint_store import CheckpointStore
from wikicrop_kg.extract.prompts import (
    CRITIQUE_PROMPT_VERSION,
    KNOWLEDGE_PROMPT_VERSION,
    SYSTEM_BLOCK_CRITIC,
    SYSTEM_EXTRACT,
    SYSTEM_GLEAN_REVISE,
    SYSTEM_REPAIR,
)
from wikicrop_kg.extract.schemas import (
    BlockCritiqueResult,
    BlockExtractionResult,
    ChunkCoverage,
)
from wikicrop_kg.extract.validation import validate_block_extraction


def _compact_prior_glean_context(initial_repair_context: str, max_chars: int = 120_000) -> str:
    """Giữ nguyên 100% auditor_critique và chỉ rút gọn current_extraction khi tổng vượt max_chars."""
    if len(initial_repair_context) <= max_chars:
        return initial_repair_context

    try:
        parsed = json.loads(initial_repair_context)
    except (ValueError, TypeError):
        return initial_repair_context[:max_chars]

    if not isinstance(parsed, dict) or "auditor_critique" not in parsed:
        return initial_repair_context[:max_chars]

    out: dict[str, Any] = {"auditor_critique": parsed["auditor_critique"]}
    if "current_extraction" not in parsed:
        return canonical_json(out)

    cur = parsed["current_extraction"]
    if isinstance(cur, dict):
        trimmed = dict(cur)
        for drop_key in ("coverage", "unresolved"):
            trimmed.pop(drop_key, None)
            candidate = canonical_json({**out, "current_extraction": trimmed})
            if len(candidate) <= max_chars:
                return candidate

        list_keys = (
            "trait_observations",
            "cultivation_steps",
            "pesticide_guidances",
            "direct_relations",
            "entities",
        )
        while True:
            longest_key = max(
                (k for k in list_keys if isinstance(trimmed.get(k), list) and trimmed[k]),
                key=lambda k: len(trimmed[k]),
                default=None,
            )
            if longest_key is None:
                break
            items = trimmed[longest_key]
            trimmed[longest_key] = items[: len(items) // 2]
            trimmed["_truncated"] = True
            candidate = canonical_json({**out, "current_extraction": trimmed})
            if len(candidate) <= max_chars:
                return candidate

    base_len = len(canonical_json(out))
    remaining = max_chars - base_len - 48
    if remaining > 40:
        cur_str = cur if isinstance(cur, str) else canonical_json(cur)
        return canonical_json({
            **out,
            "current_extraction": {"_truncated": True, "excerpt": cur_str[: remaining - 20]},
        })
    return canonical_json(out)


def _extract_raw(transport: ExtractorPort, *, cancel_event: Any | None = None, **kwargs: Any):
    method = transport.extract_raw
    if cancel_event is not None and "cancel_event" in inspect.signature(method).parameters:
        kwargs["cancel_event"] = cancel_event
    return method(**kwargs)


def build_block_payload(block: dict[str, Any]) -> dict[str, Any]:
    """Tạo payload chuẩn hóa đưa vào LLM và băm input_hash."""
    return {
        "block_id": block["block_id"],
        "page_id": block["page_id"],
        "page_title": block["page_title"],
        "context_card": block["context_card"],
        "rendered_text": block["rendered_prompt_text"],
        "chunk_ids": [c["chunk_id"] for c in block["chunks"]],
    }


def compute_block_input_hash(block: dict[str, Any]) -> str:
    """Tính SHA-256 input_hash thống nhất giữa Stage 1, Stage 2 và Stage 5."""
    return content_hash(build_block_payload(block))


def _yield_count(res: BlockExtractionResult) -> int:
    return (
        len(res.trait_observations)
        + len(res.pesticide_guidances)
        + len(res.cultivation_steps)
        + len(res.direct_relations)
    )


def _should_escalate_zero_yield(block: dict[str, Any], res: BlockExtractionResult) -> bool:
    if block["context_card"].get("page_type") in {"main_page", "redirect", "junk"}:
        return False
    clean_len = sum(len(c["clean_text"]) for c in block["chunks"])
    return clean_len > 300 and _yield_count(res) == 0


def _should_run_block_critique(
    block: dict[str, Any],
    res: BlockExtractionResult,
    *,
    glean_all: bool,
) -> bool:
    if block["context_card"].get("page_type") in {"main_page", "redirect", "junk"}:
        return False
    if glean_all:
        return True
    if any(c.get("chunk_kind") == "table_row_batch" for c in block.get("chunks", [])):
        return True
    if any(c.status == "PARTIAL" for c in res.coverage):
        return True
    clean_len = sum(len(c["clean_text"]) for c in block.get("chunks", []))
    return clean_len >= 1800 and _yield_count(res) < max(2, clean_len // 900)


class BlockExtractor:
    """Thực thi trích xuất Open-Tail phi trạng thái với SQLite checkpoint, Pass-2 escalation và vòng phản biện Gleaning."""

    def __init__(
        self,
        transport: ExtractorPort | None = None,
        checkpoint_store: CheckpointStore | None = None,
        *,
        run_id: str = "run-local",
        pass1_model: str | None = None,
        pass2_model: str | None = None,
        max_critique_rounds: int = 0,
        glean_all_blocks: bool = False,
    ) -> None:
        self.transport: ExtractorPort = transport or AgyTransport()
        self.checkpoint_store = checkpoint_store
        self.run_id = run_id
        self.pass1_model = pass1_model or settings.agy_model_pass1
        self.pass2_model = pass2_model or settings.agy_model_pass2
        self.max_critique_rounds = max(0, int(max_critique_rounds))
        self.glean_all_blocks = bool(glean_all_blocks)
        self.schema = BlockExtractionResult.model_json_schema()
        self.critique_schema = BlockCritiqueResult.model_json_schema()
        self.schema_hash = content_hash(self.schema)
        prompt_parts: list[Any] = [KNOWLEDGE_PROMPT_VERSION, SYSTEM_EXTRACT, SYSTEM_REPAIR]
        if self.max_critique_rounds > 0:
            prompt_parts.extend([
                CRITIQUE_PROMPT_VERSION,
                SYSTEM_BLOCK_CRITIC,
                SYSTEM_GLEAN_REVISE,
                f"critique_rounds={self.max_critique_rounds}",
                f"glean_all={self.glean_all_blocks}",
            ])
        self.prompt_hash = content_hash(prompt_parts)

    def _run_pass(
        self,
        block: dict[str, Any],
        model_override: str,
        payload_str: str,
        trace: dict[str, Any],
        *,
        initial_repair_context: str | None = None,
        initial_system_prompt: str | None = None,
        cancel_event: Any | None = None,
    ) -> tuple[BlockExtractionResult | None, list[str]]:
        repair_context: str | None = initial_repair_context
        last_errors: list[str] = []
        sys_prompt = initial_system_prompt or SYSTEM_EXTRACT

        for attempt in range(2):
            raw, in_tok, out_tok, actual_model = _extract_raw(self.transport, cancel_event=cancel_event,
                prompt=payload_str,
                system_prompt=sys_prompt,
                schema=self.schema,
                repair_context=repair_context,
                timeout_s=settings.agy_timeout_s,
                max_output_tokens=16384,
                model_override=model_override,
            )
            trace["calls"].append({
                "attempt": attempt,
                "model": actual_model,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "response_hash": content_hash(raw),
            })
            try:
                parsed = BlockExtractionResult.model_validate_json(raw)
                errs = validate_block_extraction(parsed, block)
                if not errs:
                    trace["repairs_used"] += attempt
                    return parsed, []
                last_errors = errs
            except ValidationError as exc:
                last_errors = [f"SCHEMA_VALIDATION_ERROR:{exc.error_count()}"]
            except ValueError as exc:
                last_errors = [f"VALUE_ERROR:{exc}"]

            trace["validation_errors"].extend(last_errors)
            repair_data: dict[str, Any] = {
                "previous_output_excerpt": raw[:140000],
                "validation_errors": last_errors[:15],
            }
            if initial_repair_context:
                repair_data["prior_glean_context"] = _compact_prior_glean_context(initial_repair_context)
            repair_context = canonical_json(repair_data)
            sys_prompt = sys_prompt + "\n\n" + SYSTEM_REPAIR

        return None, last_errors

    def _run_critique_glean_loop(
        self,
        block: dict[str, Any],
        current_res: BlockExtractionResult,
        payload_str: str,
        trace: dict[str, Any],
        *,
        input_hash: str = "",
        pass_used: str = "pass1",
        draft_model: str = "",
        start_time: float = 0.0,
        cancel_event: Any | None = None,
    ) -> BlockExtractionResult:
        """Vòng lặp Extractor <-> Adversarial Auditor: phản biện, hỏi vét fact thiếu (Gleaning) và kiểm soát chất lượng đơn điệu."""
        trace.setdefault("critique_rounds", [])
        if self.max_critique_rounds <= 0 or not _should_run_block_critique(
            block,
            current_res,
            glean_all=self.glean_all_blocks,
        ):
            return current_res

        completed_rounds = int(trace.get("completed_critique_rounds") or 0)
        best_res = current_res
        block_obj = json.loads(payload_str)
        for round_idx in range(completed_rounds + 1, self.max_critique_rounds + 1):
            critique_prompt = json.dumps(
                {
                    "block": block_obj,
                    "current_extraction": best_res.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )
            raw_crit, in_tok, out_tok, crit_model = _extract_raw(self.transport, cancel_event=cancel_event,
                prompt=critique_prompt,
                system_prompt=SYSTEM_BLOCK_CRITIC,
                schema=self.critique_schema,
                timeout_s=settings.agy_timeout_s,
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
                critique = BlockCritiqueResult.model_validate_json(raw_crit)
            except (ValidationError, ValueError) as exc:
                trace["critique_rounds"].append({
                    "round": round_idx,
                    "verdict": "CRITIQUE_PARSE_ERROR",
                    "error": str(exc)[:200],
                    "revision_accepted": False,
                })
                break

            round_log: dict[str, Any] = {
                "round": round_idx,
                "verdict": critique.verdict,
                "missed_count": len(critique.missed_facts),
                "issues_count": len(critique.issues),
                "coverage_gaps": list(critique.coverage_gaps),
                "revision_accepted": False,
            }
            trace["critique_rounds"].append(round_log)
            if critique.verdict == "PASS" or (
                not critique.missed_facts and not critique.issues and not critique.coverage_gaps
            ):
                break

            revise_model = (
                self.pass2_model
                if round_idx == self.max_critique_rounds and self.pass2_model != self.pass1_model
                else self.pass1_model
            )
            glean_ctx = canonical_json({
                "current_extraction": best_res.model_dump(mode="json"),
                "auditor_critique": critique.model_dump(mode="json"),
            })
            revised_res, _errs = self._run_pass(
                block,
                revise_model,
                payload_str,
                trace,
                initial_repair_context=glean_ctx,
                initial_system_prompt=SYSTEM_EXTRACT + "\n\n" + SYSTEM_GLEAN_REVISE,
                cancel_event=cancel_event,
            )
            old_yield = _yield_count(best_res)
            new_yield = _yield_count(revised_res) if revised_res is not None else -1
            old_partial = sum(1 for c in best_res.coverage if c.status == "PARTIAL")
            new_partial = sum(1 for c in revised_res.coverage if c.status == "PARTIAL") if revised_res is not None else old_partial
            allow_issue_yield_drop = (
                bool(critique.issues)
                and new_yield >= max(1 if old_yield > 0 else 0, old_yield - len(critique.issues))
            )
            if revised_res is not None and (
                (new_yield >= old_yield and (
                    len(revised_res.entities) >= len(best_res.entities)
                    or bool(critique.issues)
                    or new_partial < old_partial
                ))
                or allow_issue_yield_drop
            ):
                best_res = revised_res
                round_log["revision_accepted"] = True
                trace["completed_critique_rounds"] = round_idx
                if self.checkpoint_store is not None and input_hash:
                    cur_model = trace["calls"][-1]["model"] if trace["calls"] else (draft_model or self.pass1_model)
                    elapsed_ms = int((time.monotonic() - start_time) * 1000) if start_time else 0
                    self.checkpoint_store.save_record(
                        block_id=block["block_id"],
                        page_id=block["page_id"],
                        run_id=self.run_id,
                        input_hash=input_hash,
                        prompt_hash=self.prompt_hash,
                        schema_hash=self.schema_hash,
                        pass_used=pass_used,
                        model_used=cur_model,
                        status="PASS1_OK",
                        result_dict=best_res.model_dump(mode="json"),
                        trace_dict=trace,
                        error_text=None,
                        latency_ms=elapsed_ms,
                    )
            else:
                break
        return best_res

    def extract_block(self, block: dict[str, Any], *, force: bool = False, cancel_event: Any | None = None) -> tuple[BlockExtractionResult, dict[str, Any]]:
        """Trích xuất 1 ExtractionBlock có checkpoint resume 2 nấc, short-circuit main_page và tự động nâng Pass-2."""
        payload = build_block_payload(block)
        payload_str = json.dumps(payload, ensure_ascii=False)
        input_hash = content_hash(payload)

        if not force and self.checkpoint_store is not None:
            cached = self.checkpoint_store.get_succeeded(
                block["block_id"],
                input_hash,
                self.schema_hash,
                prompt_hash=self.prompt_hash,
            )
            if cached is not None:
                res = BlockExtractionResult.model_validate(cached["result"])
                return res, {**cached["trace"], "cache_hit": True}

        t0 = time.monotonic()
        trace: dict[str, Any] = {
            "block_id": block["block_id"],
            "page_id": block["page_id"],
            "run_id": self.run_id,
            "prompt_version": KNOWLEDGE_PROMPT_VERSION,
            "repairs_used": 0,
            "escalated_reason": None,
            "calls": [],
            "validation_errors": [],
            "cache_hit": False,
        }

        # Short-circuit tất định cho các trang không phải nội dung nông học hoặc trang nguồn bị copy-paste nhầm
        flags = block["context_card"].get("flags") or ()
        is_copy_paste = "source_copy_paste_mismatch" in flags
        if is_copy_paste or block["context_card"].get("page_type") in {"main_page", "redirect", "junk"}:
            note = "Skipped source_copy_paste_mismatch" if is_copy_paste else "Skipped non-domain page_type"
            skip_res = BlockExtractionResult(
                block_id=block["block_id"],
                page_id=int(block["page_id"]),
                coverage=[
                    ChunkCoverage(chunk_id=c["chunk_id"], status="NO_DOMAIN_FACT", note=note)
                    for c in block["chunks"]
                ],
            )
            trace["skipped_non_domain"] = True
            if is_copy_paste:
                trace["skipped_copy_paste_mismatch"] = True
            if self.checkpoint_store is not None:
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=block["page_id"],
                    run_id=self.run_id,
                    input_hash=input_hash,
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

        pass_used = "pass1"
        actual_model = self.pass1_model
        result: BlockExtractionResult | None = None
        errs: list[str] = []

        # Checkpoint nấc 1: tái sử dụng bản nháp PASS1_OK nếu vòng Critic/Glean trước đó bị gián đoạn
        if not force and self.checkpoint_store is not None and self.max_critique_rounds > 0:
            draft = self.checkpoint_store.get_pass1_draft(
                block["block_id"], input_hash, self.schema_hash, self.prompt_hash
            )
            if draft is not None:
                result = BlockExtractionResult.model_validate(draft["result"])
                draft_trace = draft.get("trace") or {}
                trace["calls"].extend(draft_trace.get("calls", []))
                trace["repairs_used"] = int(draft_trace.get("repairs_used", 0))
                trace["escalated_reason"] = draft_trace.get("escalated_reason")
                trace["completed_critique_rounds"] = int(draft_trace.get("completed_critique_rounds") or 0)
                if isinstance(draft_trace.get("critique_rounds"), list):
                    trace["critique_rounds"] = list(draft_trace["critique_rounds"])
                trace["resumed_from_pass1_draft"] = True
                pass_used = draft.get("pass_used") or pass_used
                actual_model = draft.get("model_used") or actual_model

        if result is None:
            result, errs = self._run_pass(block, self.pass1_model, payload_str, trace, cancel_event=cancel_event)

            escalate_reason: str | None = None
            if result is None:
                escalate_reason = "pass1_validation_failed"
            elif _should_escalate_zero_yield(block, result):
                escalate_reason = "zero_yield_content_block"

            if escalate_reason is not None and self.pass2_model != self.pass1_model:
                trace["escalated_reason"] = escalate_reason
                pass_used = "pass2"
                actual_model = self.pass2_model
                res2, errs2 = self._run_pass(block, self.pass2_model, payload_str, trace, cancel_event=cancel_event)
                if res2 is not None:
                    result = res2
                    errs = []
                elif result is None:
                    errs = errs2

            # Lưu ngay bản nháp PASS1_OK trước khi vào vòng Critic/Glean để không mất công nếu đứt quota
            if (
                result is not None
                and self.checkpoint_store is not None
                and self.max_critique_rounds > 0
                and _should_run_block_critique(block, result, glean_all=self.glean_all_blocks)
            ):
                draft_model = trace["calls"][-1]["model"] if trace["calls"] else actual_model
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=block["page_id"],
                    run_id=self.run_id,
                    input_hash=input_hash,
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

        if result is not None:
            result = self._run_critique_glean_loop(
                block,
                result,
                payload_str,
                trace,
                input_hash=input_hash,
                pass_used=pass_used,
                draft_model=actual_model,
                start_time=t0,
                cancel_event=cancel_event,
            )

        latency_ms = int((time.monotonic() - t0) * 1000)

        if result is None:
            if self.checkpoint_store is not None:
                self.checkpoint_store.save_record(
                    block_id=block["block_id"],
                    page_id=block["page_id"],
                    run_id=self.run_id,
                    input_hash=input_hash,
                    prompt_hash=self.prompt_hash,
                    schema_hash=self.schema_hash,
                    pass_used=pass_used,
                    model_used=actual_model,
                    status="FAILED",
                    result_dict=None,
                    trace_dict=trace,
                    error_text="; ".join(errs[:10]),
                    latency_ms=latency_ms,
                )
            raise AgyError(f"EXTRACTION_FAILED:{block['block_id']}:{errs[:3]}")

        if trace["calls"]:
            actual_model = trace["calls"][-1]["model"]

        if self.checkpoint_store is not None:
            self.checkpoint_store.save_record(
                block_id=block["block_id"],
                page_id=block["page_id"],
                run_id=self.run_id,
                input_hash=input_hash,
                prompt_hash=self.prompt_hash,
                schema_hash=self.schema_hash,
                pass_used=pass_used,
                model_used=actual_model,
                status="OK",
                result_dict=result.model_dump(mode="json"),
                trace_dict=trace,
                error_text=None,
                latency_ms=latency_ms,
            )

        return result, trace
