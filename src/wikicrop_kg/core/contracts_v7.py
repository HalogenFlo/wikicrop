"""WikiCrop-KG v7 frozen contracts: 8-state ResponseStatus, RouteDecision & multi-intent TieBreaker."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Protocol, runtime_checkable


class ResponseStatus(str, Enum):
    """Canonical 8-state response status contract (Q1=A)."""

    ANSWERED = "answered"
    PARTIAL = "partial"
    MENTION_ONLY = "mention_only"
    STUB_EMPTY = "stub_empty"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"
    OUT_OF_DOMAIN = "out_of_domain"
    UNAVAILABLE = "unavailable"


# Strict Q2=A tie-breaker output domain: NO OOD veto allowed by SLM tie-breaker.
# User refinement: BOTH activates both complementary intents so synthesis surfaces both aspects together.
TieChoice = Literal["A", "B", "BOTH", "U", "none"]
ALLOWED_TIE_CHOICES: frozenset[str] = frozenset({"A", "B", "BOTH", "U", "none"})

# Complementary intent pairs aligned with actual query_intents / relation_groups keys in semantic_router_config.json.
# When top-2 intents fall inside the gray zone and form one of these pairs, BOTH can be activated cleanly.
COMPLEMENTARY_INTENT_PAIRS: frozenset[frozenset[str]] = frozenset({
    # Pest / disease + treatment / legality
    frozenset({"pest_damage", "pesticide_treatment"}),
    frozenset({"pest_damage", "bvtv_legality"}),
    frozenset({"pest_damage", "bvtv_ask_permitted"}),
    frozenset({"pest_damage", "bvtv_ask_if_banned"}),
    frozenset({"pest_damage", "vector_transmission"}),
    frozenset({"pesticide_treatment", "bvtv_legality"}),
    frozenset({"pesticide_treatment", "bvtv_ask_permitted"}),
    frozenset({"pesticide_treatment", "bvtv_ask_if_banned"}),
    frozenset({"pest_resistance", "pest_treatment"}),
    # Crop traits / quality / comparison / overview / varieties
    frozenset({"comparison", "variety_list"}),
    frozenset({"comparison", "broad_overview"}),
    frozenset({"quality_trait", "variety_catalog"}),
    frozenset({"quality_trait", "pest_resistance"}),
    frozenset({"quality_trait", "season_cultivation"}),
    frozenset({"quality_trait", "composition_metrics"}),
    frozenset({"taxonomy_query", "broad_overview"}),
    frozenset({"taxonomy_query", "pedigree_origin"}),
    frozenset({"taxonomy", "origin_author"}),
    frozenset({"taxonomy", "variety_catalog"}),
    frozenset({"ecology_adaptation", "season_cultivation"}),
    frozenset({"cropping_system", "season_cultivation"}),
    frozenset({"material_composition", "pest_treatment"}),
    # Aliases used in user-facing specs
    frozenset({"pest_disease", "treatment_control"}),
    frozenset({"pest_disease", "bvtv_legality"}),
    frozenset({"traits", "cultivation"}),
    frozenset({"traits", "quality_comparison"}),
    frozenset({"taxonomy", "traits"}),
    frozenset({"cultivation", "nutrition_fertilizer"}),
})


def is_complementary_intent_pair(intent_a: str, intent_b: str) -> bool:
    """Return True when two distinct intents complement each other and should both be surfaced."""
    a = (intent_a or "").strip()
    b = (intent_b or "").strip()
    if not a or not b or a == b:
        return False
    return frozenset({a, b}) in COMPLEMENTARY_INTENT_PAIRS


def resolve_tie_intents(
    intent_a: str,
    intent_b: str,
    choice: TieChoice,
) -> tuple[str, tuple[str, ...]]:
    """Convert a TieChoice into (primary_intent, secondary_intents) without ever returning OOD."""
    a = (intent_a or "").strip()
    b = (intent_b or "").strip()
    if not b or a == b:
        return a, ()
    norm = choice if choice in ALLOWED_TIE_CHOICES else "U"
    if norm == "B":
        return b, ()
    if norm == "BOTH":
        return a, (b,)
    if norm == "U" and is_complementary_intent_pair(a, b):
        # Complementary gray-zone pair: keep both so we never arbitrarily drop a needed aspect.
        return a, (b,)
    return a, ()


@dataclass(frozen=True)
class RouteDecision:
    """Frozen output schema of the v7 E5-small semantic router + symmetric TieBreaker."""

    primary_intent: str
    secondary_intents: tuple[str, ...] = ()
    all_intents: tuple[str, ...] = ()
    tie_choice: TieChoice = "none"
    used_dense: bool = False
    top_scores: dict[str, float] = field(default_factory=dict)
    entropy_h: float = 0.0
    status_hint: ResponseStatus | None = None

    def __post_init__(self) -> None:
        if not self.all_intents:
            ordered: list[str] = []
            if self.primary_intent:
                ordered.append(self.primary_intent)
            for s in self.secondary_intents:
                if s and s not in ordered:
                    ordered.append(s)
            object.__setattr__(self, "all_intents", tuple(ordered))


@dataclass(frozen=True)
class CoverageMetadata:
    """Entity coverage metadata emitted by build_v60 / Neo4j loader (v7)."""

    has_dedicated_page: bool = False
    dedicated_page_id: int | None = None
    dedicated_page_type: str = ""
    fact_count: int = 0
    degree: int = 0
    coverage_status: Literal["full", "mention_only", "stub_empty"] = "stub_empty"


def classify_coverage_status(
    *,
    has_dedicated_page: bool,
    fact_count: int,
    degree: int,
) -> Literal["full", "mention_only", "stub_empty"]:
    """Classify a KG entity's coverage deterministically from grounded counts."""
    if fact_count > 0 or (has_dedicated_page and degree > 0):
        return "full"
    if degree > 0:
        return "mention_only"
    return "stub_empty"


@runtime_checkable
class TieBreakerProtocol(Protocol):
    """Shared tie-breaker interface for AI=0 (deterministic) and AI=1 (Qwen3-1.7B GBNF).

    Invariant (Q2=A): Implementations MUST return one of {"A", "B", "BOTH", "U", "none"}
    and MUST NEVER veto a query as out_of_domain.
    """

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
    ) -> TieChoice: ...


class DeterministicTieBreaker:
    """Default AI=0 tie-breaker: returns BOTH for complementary pairs, else A."""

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
        del query, description_a, description_b
        if is_complementary_intent_pair(intent_a, intent_b):
            return "BOTH"
        if score_b > score_a:
            return "B"
        return "A"
