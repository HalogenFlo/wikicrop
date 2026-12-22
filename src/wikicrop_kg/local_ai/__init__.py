"""Module AI Local (SLM GGUF) chuyên biệt 2 tác vụ hẹp với khóa bảo toàn sự thật và fallback 3 tầng."""

from wikicrop_kg.local_ai.facade import (
    AskPipelineResult,
    PlannedRoute,
    run_planned_ask,
)
from wikicrop_kg.local_ai.fidelity_verifier import (
    FidelityCheckResult,
    verify_rewrite_fidelity,
)
from wikicrop_kg.local_ai.gguf_runner import (
    LocalGGUFRunner,
    LocalSLMBackend,
    detect_model_family,
    strip_thinking_tags,
    verify_gguf_file,
)
from wikicrop_kg.local_ai.planner import (
    SCOPE_TIER_BUDGET,
    LocalQueryPlanner,
    deterministic_plan_query,
    preserve_query_anchors,
)
from wikicrop_kg.local_ai.premise_verifier import (
    SYSTEM_VERIFY_PREMISE,
    LocalPremiseVerifier,
    PremiseCheckResult,
    build_plant_profile_text,
    format_premise_user_prompt,
    parse_premise_verdict_json,
)
from wikicrop_kg.local_ai.rewriter import (
    SYSTEM_FILTER_IRRELEVANT_FACTS,
    SYSTEM_SELECT_AND_REWRITE,
    LockedFactRewriter,
    RewriteResult,
    parse_keep_ids_json,
    parse_select_rewrite_json,
    split_banned_warnings,
)

__all__ = [
    "SCOPE_TIER_BUDGET",
    "SYSTEM_FILTER_IRRELEVANT_FACTS",
    "SYSTEM_SELECT_AND_REWRITE",
    "SYSTEM_VERIFY_PREMISE",
    "AskPipelineResult",
    "FidelityCheckResult",
    "LocalGGUFRunner",
    "LocalPremiseVerifier",
    "LocalQueryPlanner",
    "LocalSLMBackend",
    "LockedFactRewriter",
    "PlannedRoute",
    "PremiseCheckResult",
    "RewriteResult",
    "build_plant_profile_text",
    "detect_model_family",
    "deterministic_plan_query",
    "format_premise_user_prompt",
    "parse_keep_ids_json",
    "parse_premise_verdict_json",
    "parse_select_rewrite_json",
    "preserve_query_anchors",
    "run_planned_ask",
    "split_banned_warnings",
    "strip_thinking_tags",
    "verify_gguf_file",
    "verify_rewrite_fidelity",
]
