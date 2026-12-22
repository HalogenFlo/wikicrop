"""Facade dùng chung cho Web `/api/ask`, CLI `wikicrop-kg ask` và Benchmark (F-53)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.local_ai.planner import SCOPE_TIER_BUDGET, LocalQueryPlanner, PlannedRoute
from wikicrop_kg.local_ai.rewriter import LockedFactRewriter, RewriteResult


@dataclass
class AskPipelineResult:
    """Kết quả chuẩn hóa qua 2 biên AI local + lõi GraphRAG tất định."""

    route: PlannedRoute
    raw_response: dict[str, Any]
    deterministic_answer: str
    final_answer: str
    rewrite: RewriteResult
    extra: dict[str, Any] = field(default_factory=dict)


def run_planned_ask(
    query: str,
    engine: Any,
    *,
    planner: LocalQueryPlanner | None = None,
    rewriter: LockedFactRewriter | None = None,
    requested_mode: str = "auto",
    requested_top_k: int = 0,
    include_context: bool = False,
    retrieval_only: bool = False,
    out_of_scope_checker: Callable[[str], str | None] | None = None,
    rewrite_answer: bool = True,
    banned_warnings: list[str] | None = None,
    required_entities: list[str] | None = None,
    use_premise_verifier: bool = True,
) -> AskPipelineResult:
    """Điều phối thống nhất: Out-of-Scope -> Planner -> GraphRAG -> LockedFactRewriter -> Fidelity Check."""
    raw_q = (query or "").strip()

    # Cổng 1: kiểm tra ngoài phạm vi trên câu gốc TRƯỚC khi gọi AI
    if out_of_scope_checker is not None:
        oos_raw = out_of_scope_checker(raw_q)
        if oos_raw:
            dummy_route = PlannedRoute(
                original_query=raw_q,
                normalized_query=raw_q,
                mode="local",
                scope_tier="narrow",
                top_k=6,
                max_excerpts=16,
                used_slm=False,
                fallback_reason="out_of_scope_raw",
            )
            return AskPipelineResult(
                route=dummy_route,
                raw_response={
                    "mode_used": requested_mode if requested_mode != "auto" else "local",
                    "answer": oos_raw,
                    "refused": True,
                    "citations": [],
                    "entities_used": [],
                    "communities_used": [],
                    "context": {},
                },
                deterministic_answer=oos_raw,
                final_answer=oos_raw,
                rewrite=RewriteResult(text=oos_raw, used_slm=False, accepted=False, fallback_reason="refused"),
            )

    # Định tuyến tự động khi người dùng để mặc định auto / top_k=0
    active_planner = planner or LocalQueryPlanner(None)
    if requested_mode == "auto" and requested_top_k == 0:
        route = active_planner.plan(raw_q)
    else:
        base_route = active_planner.plan(raw_q) if requested_mode == "auto" else PlannedRoute(
            original_query=raw_q,
            normalized_query=raw_q,
            mode=requested_mode if requested_mode in {"local", "global", "hybrid"} else "hybrid",  # type: ignore[arg-type]
            scope_tier="balanced",
            top_k=requested_top_k if requested_top_k > 0 else 8,
            max_excerpts=requested_top_k if requested_top_k > 0 else 30,
            used_slm=False,
            fallback_reason="explicit_override",
        )
        eff_top_k = requested_top_k if requested_top_k > 0 else base_route.top_k
        eff_max_exc = requested_top_k if requested_top_k > 0 else base_route.max_excerpts
        route = PlannedRoute(
            original_query=base_route.original_query,
            normalized_query=base_route.normalized_query,
            mode=base_route.mode,
            scope_tier=base_route.scope_tier,
            top_k=eff_top_k,
            max_excerpts=eff_max_exc,
            used_slm=base_route.used_slm,
            fallback_reason=base_route.fallback_reason,
            latency_ms=base_route.latency_ms,
        )

    # Cổng 2: kiểm tra ngoài phạm vi trên cả câu chuẩn hóa (F-49)
    if out_of_scope_checker is not None and route.normalized_query != raw_q:
        oos_norm = out_of_scope_checker(route.normalized_query)
        if oos_norm:
            return AskPipelineResult(
                route=route,
                raw_response={
                    "mode_used": route.mode,
                    "answer": oos_norm,
                    "refused": True,
                    "citations": [],
                    "entities_used": [],
                    "communities_used": [],
                    "context": {},
                },
                deterministic_answer=oos_norm,
                final_answer=oos_norm,
                rewrite=RewriteResult(text=oos_norm, used_slm=False, accepted=False, fallback_reason="out_of_scope_norm"),
            )

    query_for_engine = route.normalized_query or raw_q
    answer_kwargs: dict[str, Any] = {
        "mode": route.mode,
        "top_k": route.top_k,
        "retrieval_only": retrieval_only,
        "include_context": include_context,
    }
    try:
        ans_params = inspect.signature(engine.answer).parameters
    except (TypeError, ValueError):
        ans_params = {}
    if "use_premise_verifier" in ans_params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in ans_params.values()
    ):
        answer_kwargs["use_premise_verifier"] = use_premise_verifier
    res = engine.answer(query_for_engine, **answer_kwargs)

    # Cổng 2.5: chặn tiền đề sai sinh học/nông học hoặc cây ngoại lai ngay trên câu gốc KHÔNG DẤU trước khi cho SLM biến âm lách cổng
    if (
        not retrieval_only
        and not res.get("refused")
        and route.normalized_query != raw_q
    ):
        ctx_check = res.get("context") or {}
        raw_false_premise = bool(
            hasattr(engine, "_has_agronomic_false_premise")
            and engine._has_agronomic_false_premise(raw_q, ctx_check)
        )
        raw_ood_plant = bool(
            hasattr(engine, "_has_unaccented_ood_plant")
            and engine._has_unaccented_ood_plant(raw_q, ctx_check)
        )
        if raw_false_premise or raw_ood_plant:
            ref_msg = "Không tìm thấy dữ kiện có căn cứ trong WikiCrop để trả lời câu hỏi này."
            res = {
                **res,
                "answer": ref_msg,
                "refused": True,
                "citations": [],
                "entities_used": [],
                "communities_used": [],
            }

    det_answer = str(res.get("answer") or "").strip()
    if retrieval_only or res.get("refused") or not rewrite_answer or rewriter is None:
        rw = RewriteResult(
            text=det_answer,
            used_slm=False,
            accepted=False,
            fallback_reason="refused" if res.get("refused") else "rewrite_skipped",
        )
        return AskPipelineResult(
            route=route,
            raw_response=res,
            deterministic_answer=det_answer,
            final_answer=det_answer,
            rewrite=rw,
        )

    rw = rewriter.rewrite(
        det_answer,
        query=query_for_engine,
        required_entities=required_entities,
        extra_warnings=banned_warnings,
        separator=" | ",
        select_relevant=True,
    )
    final_ans = rw.text if rw.accepted else det_answer
    return AskPipelineResult(
        route=route,
        raw_response=res,
        deterministic_answer=det_answer,
        final_answer=final_ans,
        rewrite=rw,
    )


def clamp_scope_budget(scope_tier: str) -> tuple[int, int]:
    return SCOPE_TIER_BUDGET.get(scope_tier, SCOPE_TIER_BUDGET["balanced"])
