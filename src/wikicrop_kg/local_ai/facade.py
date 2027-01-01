"""Facade dùng chung cho Web `/api/ask`, CLI `wikicrop-kg ask` và Benchmark (F-53)."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from wikicrop_kg.core.contracts_v7 import (
    DeterministicTieBreaker,
    TieBreakerProtocol,
    TieChoice,
)
from wikicrop_kg.core.json_utils import strip_json_fences
from wikicrop_kg.local_ai.gguf_runner import LocalSLMBackend, strip_thinking_tags
from wikicrop_kg.local_ai.planner import SCOPE_TIER_BUDGET, LocalQueryPlanner, PlannedRoute
from wikicrop_kg.local_ai.rewriter import LockedFactRewriter, RewriteResult
from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

_VALID_SLM_TIE_CHOICES: frozenset[str] = frozenset({"A", "B", "BOTH", "U"})
_TIE_JSON_RE = re.compile(r"\{[\s\S]*\}")
SYSTEM_TIE_BREAKER = (
    "[TASK: INTENT_TIE_BREAKER]\n"
    "Chọn ý định phù hợp nhất cho câu hỏi nông học giữa phương án A và B.\n"
    "- Trả `A` nếu chỉ phương án A khớp.\n"
    "- Trả `B` nếu chỉ phương án B khớp.\n"
    "- Trả `BOTH` nếu câu hỏi hỏi đồng thời cả hai khía cạnh bổ trợ A và B.\n"
    "- Trả `U` nếu không chắc chắn.\n"
    "TUYỆT ĐỐI KHÔNG trả `OOD` hay giá trị khác.\n"
    'Chỉ xuất DUY NHẤT JSON: {"choice":"A|B|BOTH|U"}.'
)


def parse_tie_choice_json(raw: str | None) -> TieChoice | None:
    """Validate strict JSON tie-breaker output. Accepts ONLY A | B | BOTH | U (never OOD)."""
    if not raw:
        return None
    cleaned = strip_json_fences(strip_thinking_tags(raw))
    m = _TIE_JSON_RE.search(cleaned)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    choice = str(obj.get("choice") or "").strip().upper()
    if choice in _VALID_SLM_TIE_CHOICES:
        return choice  # type: ignore[return-value]
    return None


class QwenTieBreaker(TieBreakerProtocol):
    """Symmetric AI=1 tie-breaker backed by local Qwen3-1.7B, never returning OOD."""

    def __init__(
        self,
        backend: LocalSLMBackend | None = None,
        *,
        timeout_s: float = 8.0,
        fallback: TieBreakerProtocol | None = None,
    ) -> None:
        self.backend = backend
        self.timeout_s = float(timeout_s)
        self._fallback: TieBreakerProtocol = fallback or DeterministicTieBreaker()

    def _safe_fallback(
        self,
        query: str,
        intent_a: str,
        intent_b: str,
        score_a: float,
        score_b: float,
        description_a: str,
        description_b: str,
    ) -> TieChoice:
        return self._fallback.resolve_tie(
            query,
            intent_a,
            intent_b,
            score_a,
            score_b,
            description_a=description_a,
            description_b=description_b,
        )

    def resolve_tie(
        self,
        query: str,
        intent_a: str,
        intent_b: str,
        score_a: float,
        score_b: float,
        *,
        description_a: str = "",
        description_b: str = "",
    ) -> TieChoice:
        if self.backend is None or not self.backend.is_available():
            return self._safe_fallback(query, intent_a, intent_b, score_a, score_b, description_a, description_b)
        desc_a = description_a or intent_a
        desc_b = description_b or intent_b
        user_prompt = (
            f"Câu hỏi: {(query or '').strip()}\n"
            f"A ({intent_a}): {desc_a}\n"
            f"B ({intent_b}): {desc_b}"
        )
        gen_kwargs: dict[str, Any] = {
            "max_tokens": 24,
            "temperature": 0.0,
            "json_mode": True,
            "timeout_s": self.timeout_s,
        }
        try:
            sig = inspect.signature(self.backend.generate).parameters
            if "enable_thinking" in sig:
                gen_kwargs["enable_thinking"] = False
        except (TypeError, ValueError):
            pass
        try:
            raw, status, _lat = self.backend.generate(SYSTEM_TIE_BREAKER, user_prompt, **gen_kwargs)
        except (OSError, RuntimeError, ValueError, TypeError, TimeoutError):
            return self._safe_fallback(query, intent_a, intent_b, score_a, score_b, description_a, description_b)
        if not raw or status != "ok":
            return self._safe_fallback(query, intent_a, intent_b, score_a, score_b, description_a, description_b)
        parsed = parse_tie_choice_json(raw)
        if parsed is None:
            return self._safe_fallback(query, intent_a, intent_b, score_a, score_b, description_a, description_b)
        return parsed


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
    prelinked_entities: list[dict[str, Any]] | None = None,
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
        norm_explicit = normalize_vietnamese_input(raw_q) or raw_q
        base_route = active_planner.plan(raw_q) if requested_mode == "auto" else PlannedRoute(
            original_query=raw_q,
            normalized_query=norm_explicit,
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
    if prelinked_entities and (
        "prelinked_entities" in ans_params
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in ans_params.values())
    ):
        answer_kwargs["prelinked_entities"] = prelinked_entities
    res = engine.answer(query_for_engine, **answer_kwargs)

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
