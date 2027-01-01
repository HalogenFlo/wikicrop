"""Comprehensive fast deterministic tests for WikiCrop-KG v7.11 local AI, multi-hop, and pipeline fixes."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import pytest

from wikicrop_kg.core.contracts_v711 import (
    JSON_SCHEMAS_V711,
    SCHEMA_VERSION,
    SYSTEM_PROMPTS_V711,
    schema_hash_v711,
    validate_task_payload,
)
from wikicrop_kg.graph import global_analytics
from wikicrop_kg.graph.global_analytics import (
    GlobalAnalyticalIntent,
    execute_global_analytics_local,
    execute_global_analytics_neo4j,
)
from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine
from wikicrop_kg.local_ai import gguf_runner
from wikicrop_kg.local_ai.chunk_processor import MicroSection, SequentialChunkProcessor
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.gguf_runner import resolve_active_slm_config
from wikicrop_kg.local_ai.planner import SYSTEM_NORMALIZE_AND_ROUTE, LocalQueryPlanner
from wikicrop_kg.local_ai.premise_verifier import (
    SYSTEM_VERIFY_PREMISE,
    LocalPremiseVerifier,
    build_plant_profile_text,
)
from wikicrop_kg.local_ai.query_decomposer import (
    SYSTEM_QUERY_DECOMPOSER,
    QueryDecomposer,
    StructuredQueryPlan,
    SubQueryAsk,
    _split_clauses_protecting_entities,
)
from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer
from wikicrop_kg.web.v711_pipeline_fixes import (
    backfill_single_cultivar_missing_specs,
    build_pure_active_composition_answer,
    build_regulatory_fallback_citation,
    build_symptom_only_summary,
    compute_shared_crop_management_intersection,
    extract_cultivation_step_facts,
    filter_conflicting_region_facts,
    filter_unasked_postharvest_facts,
    format_dual_stress_varieties_summary,
    is_protected_caveat_paragraph,
    is_symptom_only_query,
    normalize_salinity_and_numeric_bound,
)

# ---------------------------------------------------------------------------
# Shared deterministic mocks (zero network, zero GPU, zero Neo4j server)
# ---------------------------------------------------------------------------


class _FakeSLMBackend:
    """Deterministic fake LocalSLMBackend recording every invocation."""

    def __init__(
        self,
        responses: list[tuple[str | None, str, float]] | Any,
        *,
        status_dict: dict[str, Any] | None = None,
        model_name: str = "fake-slm",
        available: bool = True,
        n_ctx: int = 4096,
        support_json_schema: bool = True,
    ) -> None:
        self._responses = responses
        self._status = dict(status_dict or {})
        self.model_name = model_name
        self._available = available
        self.n_ctx = n_ctx
        self.calls: list[dict[str, Any]] = []
        if not support_json_schema:
            self.generate = self._generate_no_schema  # type: ignore[method-assign]

    def is_available(self) -> bool:
        return self._available

    def status(self) -> dict[str, Any]:
        return dict(self._status)

    def _next_response(self, system_prompt: str, user_prompt: str, kwargs: dict[str, Any]) -> tuple[str | None, str, float]:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt, "kwargs": dict(kwargs)})
        if callable(self._responses):
            out = self._responses(system_prompt, user_prompt, kwargs)
            if isinstance(out, Exception):
                raise out
            return out
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        item = self._responses[idx]
        if isinstance(item, Exception):
            raise item
        return item

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float | None = None,
        json_schema: dict[str, Any] | None = None,
    ) -> tuple[str | None, str, float]:
        return self._next_response(
            system_prompt,
            user_prompt,
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "json_mode": json_mode,
                "timeout_s": timeout_s,
                "json_schema": json_schema,
            },
        )

    def _generate_no_schema(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        json_mode: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[str | None, str, float]:
        return self._next_response(
            system_prompt,
            user_prompt,
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "json_mode": json_mode,
                "timeout_s": timeout_s,
            },
        )


def _v711_status() -> dict[str, Any]:
    return {
        "is_v711_model": True,
        "schema_version": SCHEMA_VERSION,
        "contract_version": f"v{SCHEMA_VERSION}",
        "model_name": "qwen3-1.7b-v711",
    }


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def __iter__(self):
        return iter(self._rows)


class _FakeSession:
    def __init__(self, handler: Any, recorded: list[tuple[str, dict[str, Any]]]) -> None:
        self._handler = handler
        self._recorded = recorded

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, query: str, **params: Any) -> _FakeResult:
        self._recorded.append((query, dict(params)))
        rows = self._handler(query, params)
        return _FakeResult(rows)


class _FakeDriver:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.queries: list[tuple[str, dict[str, Any]]] = []

    def session(self, database: str | None = None) -> _FakeSession:
        _ = database
        return _FakeSession(self._handler, self.queries)


# ---------------------------------------------------------------------------
# 1. F-01: All 5 roles of "và" / multi-"và" + COMPARATIVE
# ---------------------------------------------------------------------------


def test_f01_role1_entity_internal_va_never_split() -> None:
    entity = "Viện Cây lương thực và Cây thực phẩm"
    query = f"{entity} chọn tạo giống lúa nào?"
    clauses = _split_clauses_protecting_entities(query, [entity])
    assert clauses == [query.rstrip("?")]

    det_plan = QueryDecomposer(backend=None).decompose(query, linked_entities=[entity], use_slm=False)
    assert det_plan.query_type == "SINGLE"
    assert det_plan.logic == "AND"
    assert entity in det_plan.shared["entities"]
    assert len(det_plan.asks) == 1
    assert det_plan.asks[0].subject == entity
    assert entity in det_plan.asks[0].requirement
    assert "__ENT_" not in det_plan.asks[0].requirement

    slm_payload = json.dumps(
        {
            "query_type": "SINGLE",
            "logic": "AND",
            "shared_entities": [entity],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": entity,
                    "aspect": "origin_author",
                    "requirement": "chọn tạo giống lúa nào",
                    "span": query,
                    "negative_constraint": False,
                }
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 3.0)], status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(query, linked_entities=[entity])

    assert plan.query_type == "SINGLE"
    assert plan.logic == "AND"
    assert entity in plan.shared["entities"]
    assert len(plan.asks) == 1
    assert plan.asks[0].subject == entity


def test_f01_role2_filter_intersection_single_conjunctive_and() -> None:
    decomposer = QueryDecomposer(backend=None)
    plan = decomposer.decompose("Tìm giống lúa chịu phèn và mặn", linked_entities=["Lúa"], use_slm=False)
    assert plan.query_type == "SINGLE_CONJUNCTIVE"
    assert plan.logic == "AND"

    # Also verify SLM returning MULTI_INTENT on single-chunk conjunctive query collapses to SINGLE_CONJUNCTIVE AND
    slm_payload = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "OR",
            "shared_entities": ["Lúa"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "Lúa",
                    "aspect": "quality",
                    "requirement": "vừa thơm dẻo",
                    "span": "vừa thơm dẻo",
                    "negative_constraint": False,
                },
                {
                    "ask_id": "A2",
                    "subject": "Lúa",
                    "aspect": "environment",
                    "requirement": "vừa chịu phèn và mặn",
                    "span": "vừa chịu phèn và mặn",
                    "negative_constraint": False,
                },
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 5.0)], status_dict=_v711_status())
    plan_slm = QueryDecomposer(backend=backend).decompose(
        "Giống lúa nào vừa thơm dẻo vừa chịu phèn và mặn?",
        linked_entities=["Lúa"],
    )
    assert plan_slm.query_type == "SINGLE_CONJUNCTIVE"
    assert plan_slm.logic == "AND"


def test_f01_role3_multi_ask_without_commas_multi_intent_and() -> None:
    # Deterministic path without commas using strong punctuation
    det = QueryDecomposer(backend=None).decompose(
        "Lúa ST25 có năng suất bao nhiêu? Thời gian sinh trưởng và cách bón phân thế nào?",
        linked_entities=["Lúa ST25"],
        use_slm=False,
    )
    assert det.query_type == "MULTI_INTENT"
    assert det.logic == "AND"
    assert len(det.asks) == 2

    # SLM path on comma-free "và" joining two distinct aspects
    slm_payload = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "AND",
            "shared_entities": ["Lúa ST25"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "Lúa ST25",
                    "aspect": "yield",
                    "requirement": "năng suất bao nhiêu",
                    "span": "năng suất bao nhiêu",
                    "negative_constraint": False,
                },
                {
                    "ask_id": "A2",
                    "subject": "Lúa ST25",
                    "aspect": "cultivation",
                    "requirement": "cách bón phân như thế nào",
                    "span": "cách bón phân như thế nào",
                    "negative_constraint": False,
                },
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 4.0)], status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(
        "Lúa ST25 có năng suất bao nhiêu và cách bón phân như thế nào?",
        linked_entities=["Lúa ST25"],
    )
    assert plan.query_type == "MULTI_INTENT"
    assert plan.logic == "AND"
    assert len(plan.asks) == 2


def test_f01_role4_set_union_three_branches_multi_intent_or() -> None:
    query = "Cho biết giống chịu hạn và giống chịu mặn và giống kháng đạo ôn"
    plan = QueryDecomposer(backend=None).decompose(query, linked_entities=[], use_slm=False)

    assert plan.query_type == "MULTI_INTENT"
    assert plan.logic == "OR"
    assert len(plan.asks) == 3
    assert "chịu hạn" in plan.asks[0].requirement
    assert "chịu mặn" in plan.asks[1].requirement
    assert "đạo ôn" in plan.asks[2].requirement

    entity = "Viện Cây lương thực và Cây thực phẩm"
    ent_or_query = f"{entity} có giống ST25 và giống OM5451 không?"
    ent_or_plan = QueryDecomposer(backend=None).decompose(
        ent_or_query,
        linked_entities=[entity, "ST25", "OM5451"],
        use_slm=False,
    )
    assert ent_or_plan.query_type == "MULTI_INTENT"
    assert ent_or_plan.logic == "OR"
    assert len(ent_or_plan.asks) == 2
    assert entity in ent_or_plan.asks[0].requirement
    assert "ST25" in ent_or_plan.asks[0].requirement
    assert "OM5451" in ent_or_plan.asks[1].requirement
    assert all("__ENT_" not in a.requirement and "__ENT_" not in a.span for a in ent_or_plan.asks)


def test_f01_role5_hybrid_keeps_a1_conjunctive_and_a2_a3_independent() -> None:
    query = (
        "Giống lúa nào vừa thơm dẻo vừa chịu phèn và mặn; "
        "kỹ thuật bón phân cho giống đó; "
        "thời gian cách ly khi phun thuốc là bao lâu?"
    )
    slm_payload = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "AND",
            "shared_entities": ["Lúa"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "Lúa",
                    "aspect": "quality,environment",
                    "requirement": "giống lúa vừa thơm dẻo vừa chịu phèn và mặn",
                    "span": "Giống lúa nào vừa thơm dẻo vừa chịu phèn và mặn",
                    "negative_constraint": False,
                },
                {
                    "ask_id": "A2",
                    "subject": "Lúa",
                    "aspect": "cultivation",
                    "requirement": "kỹ thuật bón phân",
                    "span": "kỹ thuật bón phân cho giống đó",
                    "negative_constraint": False,
                },
                {
                    "ask_id": "A3",
                    "subject": "Lúa",
                    "aspect": "pesticide",
                    "requirement": "thời gian cách ly khi phun thuốc",
                    "span": "thời gian cách ly khi phun thuốc là bao lâu",
                    "negative_constraint": False,
                },
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 5.0)], status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(query, linked_entities=["Lúa"])

    assert plan.query_type == "MULTI_INTENT"
    assert plan.logic == "AND"
    assert len(plan.asks) == 3
    assert "phèn" in plan.asks[0].requirement and "mặn" in plan.asks[0].requirement
    assert "bón phân" in plan.asks[1].requirement
    assert "cách ly" in plan.asks[2].requirement


def test_f01_comparative_query() -> None:
    plan = QueryDecomposer(backend=None).decompose(
        "So sánh năng suất giữa ST25 và OM5451",
        linked_entities=["ST25", "OM5451"],
        use_slm=False,
    )
    assert plan.query_type == "COMPARATIVE"
    assert plan.logic == "AND"
    assert set(plan.shared["entities"]) == {"ST25", "OM5451"}


# ---------------------------------------------------------------------------
# 2. F-02..F-05: compound aliases, inheritance, negation, 8-clause, logic/type guards
# ---------------------------------------------------------------------------


def test_f02_compound_alias_locking_vang_lun_and_lun_xoan_la() -> None:
    query = "Bệnh vàng lùn, lùn xoắn lá truyền bởi rầy nâu có triệu chứng gì và dùng thuốc gì?"
    plan = QueryDecomposer(backend=None).decompose(
        query,
        linked_entities=["vàng lùn", "lùn xoắn lá", "rầy nâu"],
        use_slm=False,
    )
    assert "vàng lùn" in plan.shared["entities"]
    assert "lùn xoắn lá" in plan.shared["entities"]
    assert plan.query_type == "MULTIHOP_CHAIN"
    assert plan.logic == "AND"


def test_f03_shared_entities_inheritance_into_empty_subject() -> None:
    slm_payload = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "AND",
            "shared_entities": ["Lúa ST25"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "",
                    "aspect": "yield",
                    "requirement": "năng suất đạt bao nhiêu tấn/ha",
                    "span": "năng suất",
                    "negative_constraint": False,
                },
                {
                    "ask_id": "A2",
                    "subject": "",
                    "aspect": "growth_duration",
                    "requirement": "thời gian sinh trưởng bao nhiêu ngày",
                    "span": "thời gian sinh trưởng",
                    "negative_constraint": False,
                },
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 5.0)], status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(
        "Lúa ST25 có năng suất bao nhiêu; thời gian sinh trưởng mấy ngày?",
        linked_entities=["Lúa ST25"],
    )
    assert plan.used_slm is True
    assert all(ask.subject == "Lúa ST25" for ask in plan.asks)


@pytest.mark.parametrize(
    "query_text",
    [
        unicodedata.normalize("NFC", "Giống lúa nào không nhiễm bệnh đạo ôn và có năng suất cao?"),
        unicodedata.normalize("NFD", "Giống lúa nào không nhiễm bệnh đạo ôn và có năng suất cao?"),
        "Giong lua nao khong nhiem benh dao on va co nang suat cao?",
    ],
)
def test_f04_negative_constraint_and_nfc_nfd_unaccented_negation_coverage(query_text: str) -> None:
    # Deterministic flag check on NFC & NFD & unaccented
    det = QueryDecomposer(backend=None).decompose(query_text, linked_entities=["Lúa"], use_slm=False)
    assert any(ask.negative_constraint is True for ask in det.asks)

    # Coverage rejects if SLM drops negation across NFC/NFD/unaccented
    dropped_neg_payload = json.dumps(
        {
            "query_type": "SINGLE_CONJUNCTIVE",
            "logic": "AND",
            "shared_entities": ["Lúa"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "Lúa",
                    "aspect": "resistance,yield",
                    "requirement": "kháng đạo ôn và năng suất cao",
                    "span": "đạo ôn và năng suất cao",
                    "negative_constraint": False,
                }
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    bad_backend = _FakeSLMBackend([(dropped_neg_payload, "ok", 4.0)], status_dict=_v711_status())
    rejected = QueryDecomposer(backend=bad_backend).decompose(query_text, linked_entities=["Lúa"])
    assert rejected.fallback_reason == "slm_coverage_rejected:dropped_negation"

    # Coverage passes when negation is preserved
    kept_neg_payload = json.dumps(
        {
            "query_type": "SINGLE_CONJUNCTIVE",
            "logic": "AND",
            "shared_entities": ["Lúa"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "Lúa",
                    "aspect": "resistance,yield",
                    "requirement": "không nhiễm bệnh đạo ôn và năng suất cao",
                    "span": "không nhiễm bệnh đạo ôn và năng suất cao",
                    "negative_constraint": True,
                }
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    good_backend = _FakeSLMBackend([(kept_neg_payload, "ok", 4.0)], status_dict=_v711_status())
    accepted = QueryDecomposer(backend=good_backend).decompose(query_text, linked_entities=["Lúa"])
    assert accepted.fallback_reason == ""
    assert accepted.asks[0].negative_constraint is True


def test_f05_eight_clause_query_makes_multiple_sequential_slm_calls() -> None:
    clauses = [
        "năng suất lúa ST25 bao nhiêu",
        "thời gian sinh trưởng mấy ngày",
        "hương vị hạt gạo thế nào",
        "khả năng kháng đạo ôn",
        "chịu phèn mặn ra sao",
        "kỹ thuật bón phân cân đối",
        "nguồn gốc tác giả chọn tạo",
        "cách bảo quản sau thu hoạch",
    ]
    long_query = "; ".join(clauses)

    def _chunk_responder(_sys: str, usr: str, _kw: dict[str, Any]) -> tuple[str, str, float]:
        payload_in = json.loads(usr)
        parts = [p.strip() for p in payload_in["query"].split(";") if p.strip()]
        asks_out = [
            {
                "ask_id": f"A{i}",
                "subject": "ST25",
                "aspect": "general",
                "requirement": part,
                "span": part,
                "negative_constraint": False,
            }
            for i, part in enumerate(parts, start=1)
        ]
        return (
            json.dumps(
                {
                    "query_type": "MULTI_INTENT",
                    "logic": "AND",
                    "shared_entities": ["ST25"],
                    "asks": asks_out,
                    "target_hops": [],
                },
                ensure_ascii=False,
            ),
            "ok",
            3.0,
        )

    backend = _FakeSLMBackend(_chunk_responder, status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(long_query, linked_entities=["ST25"])

    assert len(backend.calls) >= 2
    assert plan.used_slm is True
    assert plan.fallback_reason == ""
    assert len(plan.asks) == 8
    assert [a.ask_id for a in plan.asks] == [f"A{i}" for i in range(1, 9)]


@pytest.mark.parametrize("non_multi_type", ["SINGLE", "SINGLE_CONJUNCTIVE", "COMPARATIVE", "MULTIHOP_CHAIN"])
def test_f05_logic_or_enforced_to_and_on_non_multi_intent(non_multi_type: str) -> None:
    query = "So sánh năng suất giữa ST25 và OM5451 khi chịu hạn?"
    slm_payload = json.dumps(
        {
            "query_type": non_multi_type,
            "logic": "OR",
            "shared_entities": ["ST25", "OM5451"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "ST25, OM5451",
                    "aspect": "yield",
                    "requirement": "so sánh năng suất khi chịu hạn",
                    "span": query,
                    "negative_constraint": False,
                }
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 4.0)], status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(query, linked_entities=["ST25", "OM5451"])
    assert plan.logic == "AND"


def test_f05_bad_json_types_rejected() -> None:
    # String "false" instead of boolean for negative_constraint must be rejected
    bad_slm = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "AND",
            "shared_entities": ["ST25"],
            "asks": [
                {
                    "ask_id": "A1",
                    "subject": "ST25",
                    "aspect": "yield",
                    "requirement": "năng suất ST25",
                    "span": "năng suất ST25",
                    "negative_constraint": "false",
                }
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(bad_slm, "ok", 4.0)], status_dict=_v711_status())
    plan = QueryDecomposer(backend=backend).decompose(
        "Lúa ST25 năng suất bao nhiêu và thời gian sinh trưởng mấy ngày?",
        linked_entities=["ST25"],
    )
    assert plan.used_slm is False

    # Contract validator also rejects string bool("false") and boolean top_k
    ok_dec, reason_dec = validate_task_payload(
        "decompose_query",
        json.dumps({"query": "test", "linked_entities": []}, ensure_ascii=False),
        bad_slm,
    )
    assert not ok_dec
    assert "neg_not_bool" in reason_dec

    ok_norm, reason_norm = validate_task_payload(
        "normalize_and_route",
        json.dumps({"query": "test"}, ensure_ascii=False),
        json.dumps({"normalized_query": "test", "mode": "local", "scope_tier": "narrow", "top_k": True}),
    )
    assert not ok_norm
    assert "bad_top_k" in reason_norm


def test_f05_unversioned_decomposer_uses_legacy_prompt() -> None:
    legacy_resp = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "AND",
            "shared_entities": ["Lúa ST25"],
            "asks": [
                {
                    "subject": "Lúa ST25",
                    "aspect": "yield",
                    "requirement": "năng suất ST25",
                    "span": "năng suất ST25",
                    "negative_constraint": False,
                }
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(legacy_resp, "ok", 3.0)], status_dict={}, model_name="legacy-1.7b")
    plan = QueryDecomposer(backend=backend).decompose(
        "Lúa ST25 có năng suất bao nhiêu và trồng vụ nào?",
        linked_entities=["Lúa ST25"],
    )
    assert plan.used_slm is True
    assert backend.calls[0]["system_prompt"] == SYSTEM_QUERY_DECOMPOSER
    assert backend.calls[0]["kwargs"].get("json_schema") is None


# ---------------------------------------------------------------------------
# 3. T02.1 Planner (LocalQueryPlanner)
# ---------------------------------------------------------------------------


def test_t021_unversioned_backend_uses_legacy_prompt() -> None:
    legacy_resp = json.dumps(
        {"normalized_query": "Lúa ST25 có năng suất bao nhiêu?", "mode": "local", "scope_tier": "narrow", "top_k": 5},
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(legacy_resp, "ok", 5.0)], status_dict={}, model_name="qwen3-1.7b-legacy")
    route = LocalQueryPlanner(backend=backend).plan("Lúa ST25 có năng suất bao nhiêu?")

    assert route.used_slm is True
    assert len(backend.calls) == 1
    call = backend.calls[0]
    assert call["system_prompt"] == SYSTEM_NORMALIZE_AND_ROUTE
    assert call["user_prompt"] == "Lúa ST25 có năng suất bao nhiêu?"
    assert call["kwargs"].get("json_schema") is None


def test_t021_explicit_v711_backend_uses_v711_prompt_and_json_schema() -> None:
    v711_resp = json.dumps(
        {"normalized_query": "Lúa ST25 có năng suất bao nhiêu?", "mode": "local", "scope_tier": "narrow", "top_k": 6},
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(v711_resp, "ok", 5.0)], status_dict=_v711_status())
    route = LocalQueryPlanner(backend=backend).plan("Lúa ST25 có năng suất bao nhiêu?")

    assert route.used_slm is True
    call = backend.calls[0]
    assert call["system_prompt"] == SYSTEM_PROMPTS_V711["normalize_and_route"]
    assert json.loads(call["user_prompt"]) == {"query": "Lúa ST25 có năng suất bao nhiêu?"}
    assert call["kwargs"]["json_schema"] == JSON_SCHEMAS_V711["normalize_and_route"]


def test_t021_accented_typo_fix_preserved_dai_thom_and_nang_xuat() -> None:
    fixed_resp = json.dumps(
        {"normalized_query": "Lúa Đài Thơm 8 có năng suất bao nhiêu?", "mode": "local", "scope_tier": "narrow", "top_k": 6},
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(fixed_resp, "ok", 4.0)], status_dict=_v711_status())
    route = LocalQueryPlanner(backend=backend).plan("Lúa đai thơm 8 có năng xuất bao nhiêu?")

    assert route.used_slm is True
    assert "Đài Thơm 8" in route.normalized_query
    assert "năng suất" in route.normalized_query
    assert "năng xuất" not in route.normalized_query


def test_t021_dynamic_max_tokens_on_long_query() -> None:
    long_q = "Cho tôi biết chi tiết về năng suất, thời gian sinh trưởng, " + ("khả năng chống chịu sâu bệnh, " * 12) + "của lúa ST25?"
    assert len(long_q) > 300
    resp = json.dumps(
        {"normalized_query": long_q, "mode": "hybrid", "scope_tier": "broad", "top_k": 18},
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(resp, "ok", 7.0)], status_dict=_v711_status())
    route = LocalQueryPlanner(backend=backend).plan(long_q)

    assert route.used_slm is True
    expected_min = int(len(long_q) * 1.2) + 128
    assert backend.calls[0]["kwargs"]["max_tokens"] >= expected_min


def test_t021_backend_exception_fallback() -> None:
    backend = _FakeSLMBackend([RuntimeError("slm crashed")], status_dict=_v711_status())
    route = LocalQueryPlanner(backend=backend).plan("Năng suất lúa ST25?")
    assert route.used_slm is False
    assert route.fallback_reason == "backend_generate_error:RuntimeError"
    assert "ST25" in route.normalized_query
    assert "năng suất" in route.normalized_query.lower()


# ---------------------------------------------------------------------------
# 4. T03 Premise verifier (LocalPremiseVerifier)
# ---------------------------------------------------------------------------


def test_t03_javel_stays_false_premise() -> None:
    resp = json.dumps({"verdict": "FALSE_PREMISE", "reason": "Không phun Javel lên cây trồng."}, ensure_ascii=False)
    backend = _FakeSLMBackend([(resp, "ok", 3.0)], status_dict=_v711_status())
    res = LocalPremiseVerifier(backend).verify("Phun nước Javel lên cây lúa có bị cấm không?")
    assert res.verdict == "FALSE_PREMISE"
    assert res.is_false_premise is True


def test_t03_pure_paraquat_legal_query_becomes_valid() -> None:
    # Even if SLM mistakenly returns FALSE_PREMISE, pure regulatory query is rescued to VALID
    resp = json.dumps({"verdict": "FALSE_PREMISE", "reason": "Hoạt chất cấm"}, ensure_ascii=False)
    backend = _FakeSLMBackend([(resp, "ok", 3.0)], status_dict=_v711_status())
    res = LocalPremiseVerifier(backend).verify("Hoạt chất Paraquat có bị cấm sử dụng tại Việt Nam không?")
    assert res.verdict == "VALID"
    assert res.is_false_premise is False


def test_t03_five_plant_comparison_valid() -> None:
    resp = json.dumps({"verdict": "FALSE_PREMISE", "reason": "Quá nhiều cây"}, ensure_ascii=False)
    backend = _FakeSLMBackend([(resp, "ok", 3.0)], status_dict=_v711_status())
    profile = build_plant_profile_text(
        [
            {"ten": "Lúa", "sub_label": "CayTrong"},
            {"ten": "Ngô", "sub_label": "CayTrong"},
            {"ten": "Khoai lang", "sub_label": "CayTrong"},
            {"ten": "Sắn", "sub_label": "CayTrong"},
            {"ten": "Đậu tương", "sub_label": "CayTrong"},
        ]
    )
    res = LocalPremiseVerifier(backend).verify(
        "So sánh năng suất giữa lúa, ngô, khoai lang, sắn và đậu tương?",
        plant_profile=profile,
    )
    assert res.verdict == "VALID"
    assert res.is_false_premise is False


def test_t03_vector_multihop_vang_lun_ray_nau_valid() -> None:
    resp = json.dumps({"verdict": "FALSE_PREMISE", "reason": "Sai đối tượng"}, ensure_ascii=False)
    backend = _FakeSLMBackend([(resp, "ok", 3.0)], status_dict=_v711_status())
    res = LocalPremiseVerifier(backend).verify("Bệnh vàng lùn do rầy nâu truyền, thuốc gì?")
    assert res.verdict == "VALID"
    assert res.is_false_premise is False


def test_t03_graft_watermelon_on_gourd_empty_families_valid() -> None:
    resp = json.dumps({"verdict": "FALSE_PREMISE", "reason": "Khác loài"}, ensure_ascii=False)
    backend = _FakeSLMBackend([(resp, "ok", 3.0)], status_dict=_v711_status())
    res = LocalPremiseVerifier(backend).verify("Ghép dưa hấu lên gốc bầu được không?", plant_profile="không xác định")
    assert res.verdict == "VALID"
    assert res.is_false_premise is False


def test_t03_graft_pomelo_on_rice_stays_false_premise() -> None:
    resp = json.dumps(
        {"verdict": "FALSE_PREMISE", "reason": "Không thể ghép cây bưởi thân gỗ lên gốc cây lúa nước."},
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(resp, "ok", 3.0)], status_dict=_v711_status())
    res = LocalPremiseVerifier(backend).verify("Ghép bưởi lên gốc cây lúa nước có sống không?")
    assert res.verdict == "FALSE_PREMISE"
    assert res.is_false_premise is True


def test_t03_malformed_hop_unknown_in_plant_profile() -> None:
    profile = build_plant_profile_text(
        [{"ten": "Bưởi", "sub_label": "CayTrong"}],
        taxonomy_rows=[{"taxa": [{"ten": "Rutaceae", "rank": "ho", "hop": "unknown"}]}],
    )
    assert "Rutaceae" in profile
    assert "Bưởi" in profile


def test_t03_backend_exception_returns_skipped() -> None:
    backend = _FakeSLMBackend([RuntimeError("gpu oom")], status_dict=_v711_status())
    res = LocalPremiseVerifier(backend).verify("Cây lúa trồng vụ nào?")
    assert res.verdict == "SKIPPED"
    assert res.is_false_premise is False
    assert res.used_slm is False
    assert res.fallback_reason == "slm_failed:RuntimeError"


def test_t03_contract_version_v711_and_legacy_routing() -> None:
    v711_backend = _FakeSLMBackend(
        [(json.dumps({"verdict": "VALID", "reason": ""}), "ok", 2.0)],
        status_dict={"contract_version": "v7.11.0"},
    )
    res_v711 = LocalPremiseVerifier(v711_backend).verify("Cây lúa có bệnh đạo ôn không?", use_cache=False)
    assert res_v711.verdict == "VALID"
    assert v711_backend.calls[0]["system_prompt"] == SYSTEM_PROMPTS_V711["verify_premise"]
    assert v711_backend.calls[0]["kwargs"]["json_schema"] == JSON_SCHEMAS_V711["verify_premise"]

    legacy_backend = _FakeSLMBackend(
        [(json.dumps({"verdict": "VALID"}), "ok", 2.0)],
        status_dict={},
        model_name="legacy-1.7b",
    )
    res_leg = LocalPremiseVerifier(legacy_backend).verify("Cây lúa có bệnh đạo ôn không?", use_cache=False)
    assert res_leg.verdict == "VALID"
    assert legacy_backend.calls[0]["system_prompt"] == SYSTEM_VERIFY_PREMISE
    assert legacy_backend.calls[0]["kwargs"].get("json_schema") is None


# ---------------------------------------------------------------------------
# 5. F-06..F-10 + T06 Security (resolve_active_slm_config, fidelity_verifier, ShortSummaryPolisher)
# ---------------------------------------------------------------------------


def test_t06_resolve_active_slm_config_security_gates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    default_path = models_dir / "default.gguf"
    default_path.write_bytes(b"GGUF" + b"x" * 64)
    outside_file = tmp_path / "outside.gguf"
    outside_file.write_bytes(b"GGUF" + b"y" * 64)
    inside_file = models_dir / "active.gguf"
    inside_bytes = b"GGUF" + b"z" * 64
    inside_file.write_bytes(inside_bytes)

    outside_sha = hashlib.sha256(outside_file.read_bytes()).hexdigest()
    inside_sha = hashlib.sha256(inside_bytes).hexdigest()

    monkeypatch.setattr(gguf_runner, "settings", dataclasses.replace(gguf_runner.settings, project_root=tmp_path))
    pointer_path = models_dir / "active_slm.json"

    # 1. Path traversal `../` blocked
    pointer_path.write_text(json.dumps({"path": "models/../outside.gguf", "sha256": outside_sha}), encoding="utf-8")
    p1, s1, m1 = resolve_active_slm_config(default_path, "abc123")
    assert p1 == default_path and s1 == "abc123" and m1["is_v711_model"] is False

    # 2. External absolute path blocked
    pointer_path.write_text(json.dumps({"path": str(outside_file.resolve()), "sha256": outside_sha}), encoding="utf-8")
    p2, s2, _ = resolve_active_slm_config(default_path, "abc123")
    assert p2 == default_path and s2 == "abc123"

    # 3. Empty or invalid sha256 blocked
    for bad_sha in ("", "not_a_sha", "0" * 64):
        pointer_path.write_text(json.dumps({"path": "models/active.gguf", "sha256": bad_sha}), encoding="utf-8")
        p_bad, s_bad, _ = resolve_active_slm_config(default_path, "def456")
        assert p_bad == default_path and s_bad == "def456"

    # 4. Valid in-models path + matching sha256 + v7.11 contract accepted
    pointer_path.write_text(
        json.dumps(
            {
                "path": "models/active.gguf",
                "sha256": inside_sha,
                "schema_version": SCHEMA_VERSION,
                "schema_hash": schema_hash_v711(),
            }
        ),
        encoding="utf-8",
    )
    p_ok, s_ok, m_ok = resolve_active_slm_config(default_path, "def456")
    assert p_ok == inside_file.resolve()
    assert s_ok == inside_sha
    assert m_ok["is_v711_model"] is True


def test_fidelity_verifier_rejections_and_f09_f10() -> None:
    # CJK bleed
    r_cjk = verify_rewrite_fidelity("Lúa ST25 đạt 7 tấn/ha.", "Lúa ST25 đạt 7 tấn/ha 水稻.")
    assert not r_cjk.ok and "non_vi_cjk_artifact" in r_cjk.reasons

    # Extra hallucinated code
    r_code = verify_rewrite_fidelity("Lúa ST25 kháng bệnh.", "Lúa ST25 kháng bệnh, phun thuốc 50EC.")
    assert not r_code.ok and any(x.startswith("extra_codes:") for x in r_code.reasons)

    # Counter multiplicity mismatch (two 7s collapsed into one 7)
    r_mult = verify_rewrite_fidelity("Lúa ST25 đạt 7 tấn/ha và OM5451 đạt 7 tấn/ha.", "Lúa ST25 và OM5451 đều đạt 7 tấn/ha.")
    assert not r_mult.ok and "number_multiplicity_changed" in r_mult.reasons

    # Numeric order swap
    r_ord = verify_rewrite_fidelity(
        "Thời gian sinh trưởng 105 ngày, năng suất 7,5 tấn/ha.",
        "Năng suất 7,5 tấn/ha, thời gian sinh trưởng 105 ngày.",
    )
    assert not r_ord.ok and "number_order_changed" in r_ord.reasons

    # Entity-number slot swap (same numbers in same order, entities swapped)
    r_slot = verify_rewrite_fidelity(
        "ST25 đạt 7 tấn/ha, OM5451 đạt 6 tấn/ha.",
        "OM5451 đạt 7 tấn/ha, ST25 đạt 6 tấn/ha.",
        required_entities=["ST25", "OM5451"],
    )
    assert not r_slot.ok and "entity_number_slot_swapped" in r_slot.reasons

    # F-09 uncertainty drop rejected vs valid paraphrase accepted
    r_drop_unc = verify_rewrite_fidelity(
        "Giống ST25 chưa rõ khả năng kháng rầy nâu.",
        "Giống ST25 có khả năng kháng rầy nâu.",
    )
    assert not r_drop_unc.ok and "dropped_epistemic_unknown" in r_drop_unc.reasons

    r_para_unc = verify_rewrite_fidelity(
        "Giống ST25 chưa rõ khả năng kháng rầy nâu.",
        "Khả năng kháng rầy nâu của giống ST25 chưa được xác định.",
    )
    assert r_para_unc.ok

    # F-10 require_material_change
    r_copy = verify_rewrite_fidelity(
        "Lúa ST25 đạt năng suất 7 tấn/ha.",
        "Lúa ST25 đạt năng suất 7 tấn/ha.",
        require_material_change=True,
    )
    assert not r_copy.ok and "unchanged_copy" in r_copy.reasons

    r_changed = verify_rewrite_fidelity(
        "Lúa ST25 đạt năng suất 7 tấn/ha.",
        "Năng suất của lúa ST25 đạt 7 tấn/ha.",
        require_material_change=True,
    )
    assert r_changed.ok


def test_short_summary_polisher_polish_blocks_locks_exceptions_and_deadline() -> None:
    def _block_responder(_sys: str, usr: str, _kw: dict[str, Any]) -> tuple[str, str, float]:
        obj = json.loads(usr)
        bid = obj["block_id"]
        if bid == "B4":
            raise RuntimeError("transient block error")
        return json.dumps({"block_id": bid, "prose": "Giống ST25 có năng suất 7 tấn/ha."}, ensure_ascii=False), "ok", 2.0

    backend = _FakeSLMBackend(_block_responder, status_dict=_v711_status())
    polisher = ShortSummaryPolisher(backend=backend)
    blocks = [
        {"block_id": "B1", "entity": "ST25", "text": "Lưu ý đánh đổi: năng suất cao nhưng cần thau chua."},
        {"block_id": "B2", "entity": "ST25", "text": "Thời gian cách ly PHI là 14 ngày trước thu hoạch."},
        {
            "block_id": "B3",
            "entities": ["ST25", "OM5451"],
            "text": "ST25 đạt 7 tấn/ha còn OM5451 đạt 6 tấn/ha.",
        },
        {"block_id": "B4", "entity": "ST25", "text": "ST25 có thời gian sinh trưởng 105 ngày."},
        {"block_id": "B5", "entity": "ST25", "text": "Năng suất lúa ST25 đạt 7 tấn/ha."},
    ]
    res = polisher.polish_blocks("Đặc điểm ST25?", blocks, deadline_s=5.0)

    # B1, B2, B3 locked without calling SLM; B4 failed -> verbatim; B5 polished -> accepted
    assert len(backend.calls) == 2  # only B4 and B5 reached SLM
    assert "Lưu ý đánh đổi: năng suất cao nhưng cần thau chua." in res.text
    assert "Thời gian cách ly PHI là 14 ngày trước thu hoạch." in res.text
    assert "ST25 đạt 7 tấn/ha còn OM5451 đạt 6 tấn/ha." in res.text
    assert "ST25 có thời gian sinh trưởng 105 ngày." in res.text
    assert "Giống ST25 có năng suất 7 tấn/ha." in res.text
    assert any(r.startswith("B4:block_error:RuntimeError") for r in res.reject_reasons)
    assert res.blocks_polished == 1

    # Deadline timeout propagation
    backend_dl = _FakeSLMBackend(_block_responder, status_dict=_v711_status())
    res_dl = ShortSummaryPolisher(backend=backend_dl).polish_blocks(
        "Năng suất?",
        [{"block_id": "B1", "entity": "ST25", "text": "Năng suất lúa ST25 đạt 7 tấn/ha."}],
        deadline_s=0.0,
    )
    assert len(backend_dl.calls) == 0
    assert "B1:deadline" in res_dl.reject_reasons
    assert "Năng suất lúa ST25 đạt 7 tấn/ha." in res_dl.text


# ---------------------------------------------------------------------------
# 6. F-11..F-13, F-16..F-18 (MultiHopPathEngine + ontology)
# ---------------------------------------------------------------------------


@dataclass
class _DummyIndex:
    nodes: dict[str, dict[str, Any]]
    edges: list[dict[str, Any]]


def test_ontology_multihop_relation_semantics_35_relations_no_corruption() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "ontology" / "multihop_relation_semantics.json"
    raw = path.read_text(encoding="utf-8")
    assert "?" not in raw
    data = json.loads(raw)
    assert isinstance(data, dict) and data
    assert isinstance(data.get("relations"), dict)
    assert len(data["relations"]) == 35


def test_multihop_directional_rendering_and_dir_both_and_epistemic() -> None:
    idx = _DummyIndex(
        nodes={
            "Bầu": {"labels": ["CayTrong"]},
            "Dưa hấu": {"labels": ["CayTrong"]},
            "Vàng lùn": {"labels": ["SauBenh"]},
            "Rầy nâu": {"labels": ["SauBenh"]},
            "Thuốc X": {"labels": ["SanPhamVatTu"], "target_pests": ["Rầy nâu"], "product_names": ["Thuốc X"]},
            "Abamectin": {"labels": ["HoatChatDuongChat"], "target_pests": ["Rầy nâu"], "active_ingredient_names": ["Abamectin"]},
        },
        edges=[
            {"src": "Bầu", "dst": "Dưa hấu", "rel": "LAM_GOC_GHEP_CHO"},
            {"src": "Vàng lùn", "dst": "Rầy nâu", "rel": "TRUYEN_BOI"},
            {"src": "Thuốc X", "dst": "Rầy nâu", "rel": "DAC_TRI_CHO"},
            {"src": "Thuốc X", "dst": "Abamectin", "rel": "CHUA_HOAT_CHAT"},
        ],
    )
    engine = MultiHopPathEngine(idx)

    # Check forward & reverse rendering templates for all 4 directional relations
    rendered = engine.render_multihop_proof_chains(
        [
            {
                "nodes": ["Vàng lùn", "Rầy nâu", "Thuốc X", "Abamectin"],
                "edges": [
                    {"src": "Vàng lùn", "dst": "Rầy nâu", "rel": "TRUYEN_BOI", "reverse": False},
                    {"src": "Rầy nâu", "dst": "Vàng lùn", "rel": "TRUYEN_BOI", "reverse": True},
                    {"src": "Bầu", "dst": "Dưa hấu", "rel": "LAM_GOC_GHEP_CHO", "reverse": False},
                    {"src": "Dưa hấu", "dst": "Bầu", "rel": "LAM_GOC_GHEP_CHO", "reverse": True},
                    {"src": "Thuốc X", "dst": "Rầy nâu", "rel": "DAC_TRI_CHO", "reverse": False},
                    {"src": "Rầy nâu", "dst": "Thuốc X", "rel": "DAC_TRI_CHO", "reverse": True},
                    {"src": "Thuốc X", "dst": "Abamectin", "rel": "CHUA_HOAT_CHAT", "reverse": False},
                    {"src": "Abamectin", "dst": "Thuốc X", "rel": "CHUA_HOAT_CHAT", "reverse": True},
                ],
            }
        ]
    )
    texts = [c["text_vi"] for c in rendered[0]["claims"]]
    assert texts == [
        "R\u1ea7y n\u00e2u truy\u1ec1n b\u1ec7nh V\u00e0ng l\u00f9n",
        "Rầy nâu là môi giới truyền bệnh cho Vàng lùn",
        "Bầu làm gốc ghép cho Dưa hấu",
        "Dưa hấu được ghép trên gốc ghép Bầu",
        "Thuốc X đặc trị cho Rầy nâu",
        "Rầy nâu có vật tư/hoạt chất đặc trị là Thuốc X",
        "Thuốc X chứa hoạt chất Abamectin",
        "Abamectin là hoạt chất trong Thuốc X",
    ]
    assert rendered[0]["epistemic_notes"]  # inherit_traits=False produces epistemic note

    # dir="both" reverse match from Dưa hấu -> Bầu
    both_res = engine.find_chain_paths(
        "Dưa hấu",
        min_hops=1,
        max_hops=1,
        metapaths=[{"steps": [{"rel": "LAM_GOC_GHEP_CHO", "dir": "both"}]}],
    )
    assert len(both_res["paths"]) == 1
    assert both_res["paths"][0]["nodes"] == ["Dưa hấu", "Bầu"]

    out_only_res = engine.find_chain_paths(
        "Dưa hấu",
        min_hops=1,
        max_hops=1,
        metapaths=[{"steps": [{"rel": "LAM_GOC_GHEP_CHO", "dir": "out"}]}],
    )
    assert out_only_res["paths"] == []


def test_multihop_bridge_blocks_nontransit_and_pesticide_safety_gate_scans_all_hops() -> None:
    idx = _DummyIndex(
        nodes={
            "Lúa": {"labels": ["CayTrong"]},
            "Đậu tương": {"labels": ["CayTrong"]},
            "ĐBSCL": {"labels": ["DiaDanh"]},
            "Đạo ôn": {"labels": ["SauBenh"]},
            "Paraquat": {"labels": ["HoatChatDuongChat"], "target_pests": ["Cỏ dại"], "active_ingredient_names": ["Paraquat"]},
            "Kết thúc": {"labels": ["CayTrong"]},
        },
        edges=[
            # Non-transitive edges (THICH_NGHI_TAI has transit=false)
            {"src": "Lúa", "dst": "ĐBSCL", "rel": "THICH_NGHI_TAI"},
            {"src": "Đậu tương", "dst": "ĐBSCL", "rel": "THICH_NGHI_TAI"},
            # Intermediate banned pesticide node inside a chain
            {"src": "Lúa", "dst": "Paraquat", "rel": "CO_NGUON_GOC_TU"},
            {"src": "Paraquat", "dst": "Kết thúc", "rel": "CO_NGUON_GOC_TU"},
        ],
    )
    engine = MultiHopPathEngine(idx)
    bridge = engine.find_bridge_paths(["Lúa", "Đậu tương"], min_hops=2, max_hops=3)
    assert bridge["paths"] == []

    chain = engine.find_chain_paths("Lúa", targets=["Kết thúc"], min_hops=2, max_hops=2)
    assert len(chain["paths"]) == 1
    packet = engine.to_evidence_packet(chain["paths"], truncated=chain["truncated"])
    assert "BANNED_OR_WITHDRAWN_VN_PESTICIDE" in packet.safety_flags


def test_multihop_truncated_propagation_hubcap_exempts_anchors_and_path_id_none() -> None:
    # Hub node "Hub" has degree 5 (> hub_cap=2); anchor "AnchorStart" has degree 4 (> hub_cap=2)
    edges = [
        {"src": "AnchorStart", "dst": "MidA", "rel": "CO_NGUON_GOC_TU"},
        {"src": "MidA", "dst": "Target1", "rel": "CO_NGUON_GOC_TU"},
        {"src": "AnchorStart", "dst": "MidB", "rel": "CO_NGUON_GOC_TU"},
        {"src": "MidB", "dst": "Target2", "rel": "CO_NGUON_GOC_TU"},
        {"src": "AnchorStart", "dst": "Hub", "rel": "CO_NGUON_GOC_TU"},
        {"src": "AnchorStart", "dst": "BranchA", "rel": "LUAN_CANH_VOI"},
        {"src": "BranchA", "dst": "Common", "rel": "LUAN_CANH_VOI"},
        {"src": "BranchB", "dst": "Common", "rel": "LUAN_CANH_VOI"},
        {"src": "Hub", "dst": "Target3", "rel": "CO_NGUON_GOC_TU"},
        {"src": "Hub", "dst": "X1", "rel": "CO_NGUON_GOC_TU"},
        {"src": "Hub", "dst": "X2", "rel": "CO_NGUON_GOC_TU"},
        {"src": "Hub", "dst": "X3", "rel": "CO_NGUON_GOC_TU"},
    ]
    nodes = {n: {} for e in edges for n in (e["src"], e["dst"])}
    engine = MultiHopPathEngine(_DummyIndex(nodes=nodes, edges=edges), hub_cap=2)

    # Mode 1: AnchorStart (degree 4 > cap=2) is NOT blocked; Hub (non-anchor degree 5 > cap=2) IS blocked -> truncated=True
    m1 = engine.find_chain_paths("AnchorStart", targets=["Target1", "Target2", "Target3"], min_hops=2, max_hops=2, beam=1)
    assert m1["truncated"] is True
    assert all("Hub" not in p["nodes"] for p in m1["paths"])
    pkt = engine.to_evidence_packet(m1["paths"], truncated=m1["truncated"])
    assert pkt.truncated is True

    # Mode 2: bridge truncated=True when beam=1 or hub blocked
    m2 = engine.find_bridge_paths(["AnchorStart", "Target3"], min_hops=2, max_hops=2, beam=1)
    assert m2["truncated"] is True

    # Mode 3: intersection truncated=True when beam=1
    m3 = engine.find_branch_intersection(
        [{"anchor": "AnchorStart", "depths": [2]}, {"anchor": "BranchB", "depths": [1]}],
        beam=1,
    )
    assert m3["truncated"] is True

    # path_id="NONE" returns []
    none_backend = _FakeSLMBackend(
        [(json.dumps({"path_id": "NONE", "op": "CHAIN"}), "ok", 2.0)],
        status_dict=_v711_status(),
    )
    engine_sel = MultiHopPathEngine(_DummyIndex(nodes=nodes, edges=edges), slm_backend=none_backend, hub_cap=10)
    res_none = engine_sel.find_chain_paths("AnchorStart", targets=["Target1", "Target2"], min_hops=2, max_hops=2, query="test")
    assert res_none["paths"] == []


# ---------------------------------------------------------------------------
# 7. F-14, F-15, F-19 (SequentialChunkProcessor)
# ---------------------------------------------------------------------------


def test_chunk_processor_dynamic_n_ctx_batching_over_12_sections() -> None:
    sections = [
        MicroSection(sid=f"S{i}", text=f"Dữ kiện ngắn số {i} về giống lúa ST25.", entity_name="ST25", score=0.9)
        for i in range(14)
    ]
    large_ctx_backend = _FakeSLMBackend([], n_ctx=8192)
    proc_large = SequentialChunkProcessor(backend=large_ctx_backend)
    batches_large = proc_large._split_batches(sections, query="ST25?", asks_text=["năng suất"])
    assert len(batches_large) == 1
    assert len(batches_large[0]) == 14

    small_ctx_backend = _FakeSLMBackend([], n_ctx=1024)
    proc_small = SequentialChunkProcessor(backend=small_ctx_backend)
    batches_small = proc_small._split_batches(sections, query="ST25?", asks_text=["năng suất"])
    assert len(batches_small) >= 2


def test_chunk_processor_strict_payload_and_missing_asks_and_dependencies_and_conflicts() -> None:
    # 1. Strict validate_task_payload checks
    ok_extra, err_extra = validate_task_payload(
        "seq_id_filter",
        json.dumps(
            {
                "query": "ST25?",
                "asks": [{"ask_id": "A0", "requirement": "năng suất"}],
                "ledger": {"seen": [], "covered": [], "open": ["A0"]},
                "sections": [{"sid": "S1", "entity": "ST25", "aspect": "yield", "text": "7 tấn/ha"}],
            }
        ),
        json.dumps({"keep_ids": ["S1"], "covered_ask_ids": ["A0"], "missing_ask_ids": [], "unexpected": 1}),
    )
    assert not ok_extra and "extra_keys" in err_extra

    ok_conn, err_conn = validate_task_payload(
        "pick_connectors",
        json.dumps(
            {
                "blocks": [
                    {"block_id": "B0", "ask_id": "A0", "entity": "ST25", "aspect": "yield", "hop_order": 0, "preview": "a"},
                    {"block_id": "B1", "ask_id": "A0", "entity": "ST25", "aspect": "yield", "hop_order": 0, "preview": "b"},
                ]
            }
        ),
        json.dumps({"connectors": ["them", "none"]}),
    )
    assert not ok_conn and err_conn == "first_connector_must_be_none"

    # 2. missing_ask_ids propagated to outline.missing_asks + depends_on drops dosage + pinned warning preserved + KHANG/NHIEM conflict

    plan = StructuredQueryPlan(
        query_type="MULTI_INTENT",
        logic="AND",
        shared={"entities": ["ST25"]},
        asks=[
            SubQueryAsk(subject="ST25", aspect="resistance", requirement="kháng đạo ôn", span="kháng đạo ôn", ask_id="A1"),
            SubQueryAsk(subject="ST25", aspect="pesticide", requirement="cách ly thuốc", span="cách ly thuốc", ask_id="A2"),
        ],
    )
    sections = [
        MicroSection(
            sid="S_pin",
            text="[Cảnh báo pháp lý]: Không dùng hoạt chất cấm.",
            is_safety=True,
            pinned=True,
            entity_name="ST25",
            entity_key="variety:st25",
        ),
        MicroSection(
            sid="S_khang",
            text="Giống ST25 kháng bệnh đạo ôn ở vụ Đông Xuân.",
            entity_name="ST25",
            entity_key="variety:st25",
            aspect="resistance",
            polarity="KHANG",
            ask_idx=0,
            score=0.9,
        ),
        MicroSection(
            sid="S_nhiem",
            text="Giống ST25 nhiễm bệnh đạo ôn trong điều kiện ẩm độ cao.",
            entity_name="ST25",
            entity_key="variety:st25",
            aspect="resistance",
            polarity="NHIEM",
            ask_idx=0,
            score=0.9,
        ),
        MicroSection(
            sid="S_prereq",
            text="Điều kiện nền không thỏa mãn.",
            entity_name="ST25",
            entity_key="variety:st25",
            aspect="pesticide",
            score=0.05,
        ),
        MicroSection(
            sid="S_dose_direct",
            text="Liều lượng phun 20 g/l trên lúa ST25.",
            entity_name="ST25",
            entity_key="variety:st25",
            aspect="pesticide",
            depends_on="S_prereq",
            score=0.9,
        ),
        MicroSection(
            sid="S_dose_transitive",
            text="Liều lượng bổ sung 10 ml/l theo bước trước.",
            entity_name="ST25",
            entity_key="variety:st25",
            aspect="pesticide",
            depends_on="S_dose_direct",
            score=0.9,
        ),
        # Pad total chars > threshold so SLM batch filter runs
        *[
            MicroSection(
                sid=f"S_pad{i}",
                text="Thông tin mô tả chung " + ("chi tiết canh tác " * 12),
                entity_name="ST25",
                entity_key="variety:st25",
                aspect="general",
                score=0.1,
            )
            for i in range(4)
        ],
    ]
    slm_filter_resp = json.dumps(
        {
            "keep_ids": ["S_khang", "S_nhiem", "S_dose_direct", "S_dose_transitive"],
            "covered_ask_ids": ["A1"],
            "missing_ask_ids": ["A2"],
        }
    )
    backend = _FakeSLMBackend([(slm_filter_resp, "ok", 3.0)], status_dict=_v711_status(), n_ctx=8192)
    proc = SequentialChunkProcessor(backend=backend, char_threshold=100, deadline_s=5.0)
    res = proc.process("ST25 kháng đạo ôn và cách ly thuốc?", sections, plan=plan)

    kept_sids = {s.sid for s in res.kept_sections}
    assert "S_pin" in kept_sids
    assert "S_dose_direct" not in kept_sids
    assert "S_dose_transitive" not in kept_sids
    assert res.conflicts_found == 1
    assert res.outline is not None
    assert len(res.outline.conflicts) == 1
    assert "cách ly thuốc" in res.outline.missing_asks
    assert any("trái chiều về khả năng kháng/nhiễm" in p for p in res.paragraphs)


def test_chunk_processor_f19_all_anaphora_carryover_and_guard_scenarios() -> None:
    proc = SequentialChunkProcessor(backend=None, char_threshold=10000)

    # 1. "giống này" + mid-sentence "cái này" carry-over within same page & heading_path
    secs_carry = [
        MicroSection(
            sid="S1",
            text="Lúa ST25 cho gạo thơm dẻo.",
            entity_key="variety:st25",
            entity_name="ST25",
            entity_type="crop",
            page_id=1,
            order_index=1,
            heading_path="Giống > Đặc điểm",
            entity_mentions=("ST25",),
        ),
        MicroSection(
            sid="S2",
            text="Giống này đạt năng suất 7 tấn/ha.",
            page_id=1,
            order_index=2,
            heading_path="Giống > Đặc điểm",
        ),
        MicroSection(
            sid="S3",
            text="Chất lượng của cái này được đánh giá cao.",
            page_id=1,
            order_index=3,
            heading_path="Giống > Đặc điểm",
        ),
    ]
    res_carry = proc.process("ST25", secs_carry, use_slm=False)
    assert res_carry.kept_sections[1].carried_over_entity is True
    assert res_carry.kept_sections[1].entity_name == "ST25"
    assert res_carry.kept_sections[2].carried_over_entity is True
    assert res_carry.kept_sections[2].entity_name == "ST25"
    assert any("ST25 đạt năng suất" in p for p in res_carry.paragraphs)
    assert any("Chất lượng của ST25" in p for p in res_carry.paragraphs)

    # 2. heading_path branch reset
    secs_branch = [
        secs_carry[0],
        MicroSection(
            sid="S_branch",
            text="Giống này kháng rầy nâu.",
            page_id=1,
            order_index=2,
            heading_path="Giống > Sâu bệnh",
        ),
    ]
    res_branch = proc.process("ST25", secs_branch, use_slm=False)
    assert res_branch.kept_sections[1].carried_over_entity is False
    assert res_branch.kept_sections[1].entity_name == ""

    # 3. >=2 same-type ambiguity anti-misattribution
    secs_ambig = [
        MicroSection(
            sid="S_amb1",
            text="ST25 và OM5451 đều trồng phổ biến.",
            page_id=2,
            order_index=1,
            heading_path="Tổng quan",
            entity_mentions=("ST25", "OM5451"),
        ),
        MicroSection(
            sid="S_amb2",
            text="Giống này có năng suất ổn định.",
            page_id=2,
            order_index=2,
            heading_path="Tổng quan",
        ),
    ]
    res_ambig = proc.process("lúa", secs_ambig, use_slm=False)
    assert res_ambig.kept_sections[1].carried_over_entity is False
    assert res_ambig.kept_sections[1].entity_name == ""

    # 4. Duplicate order_index tie-break strictly by input index (not alphabetically by sid)
    secs_tie = [
        MicroSection(
            sid="A_first_alpha",
            text="Giống này chịu mặn tốt.",
            page_id=3,
            order_index=5,
            heading_path="Nhánh",
        ),
        MicroSection(
            sid="Z_second_alpha",
            text="Lúa OM18 có nguồn gốc từ ĐBSCL.",
            entity_key="variety:om18",
            entity_name="OM18",
            entity_type="crop",
            page_id=3,
            order_index=5,
            heading_path="Nhánh",
            entity_mentions=("OM18",),
        ),
    ]
    res_tie = proc.process("OM18", secs_tie, use_slm=False)
    first_out = next(s for s in res_tie.kept_sections if s.sid == "A_first_alpha")
    assert first_out.carried_over_entity is False

    # 5. page_id=-1 no cross-carry
    secs_neg_page = [
        MicroSection(
            sid="P1",
            text="Lúa ST25 thơm ngon.",
            entity_name="ST25",
            entity_type="crop",
            page_id=-1,
            order_index=1,
            heading_path="Nhánh",
            entity_mentions=("ST25",),
        ),
        MicroSection(
            sid="P2",
            text="Giống này ngắn ngày.",
            page_id=-1,
            order_index=2,
            heading_path="Nhánh",
        ),
    ]
    res_neg = proc.process("ST25", secs_neg_page, use_slm=False)
    assert res_neg.kept_sections[1].carried_over_entity is False

    # 6. entity_type mismatch no cross-carry
    secs_mismatch = [
        MicroSection(
            sid="M1",
            text="Lúa ST25 trồng vụ Đông Xuân.",
            entity_name="ST25",
            entity_type="crop",
            page_id=4,
            order_index=1,
            heading_path="Nhánh",
            entity_mentions=("ST25",),
        ),
        MicroSection(
            sid="M2",
            text="Bệnh này gây cháy lá nặng.",
            page_id=4,
            order_index=2,
            heading_path="Nhánh",
        ),
    ]
    res_mm = proc.process("ST25", secs_mismatch, use_slm=False)
    assert res_mm.kept_sections[1].carried_over_entity is False
    assert res_mm.kept_sections[1].entity_name == ""


# ---------------------------------------------------------------------------
# 8. All 15 pipeline fixes (Q02, Q03, Q13, Q18, Q19, Q20, Q38, Q39, Q40, Q41, Q46, Q50, Q51, Q52, Q62)
# ---------------------------------------------------------------------------


def test_q02_q03_backfill_single_cultivar_missing_specs() -> None:
    facts = [
        {"entity_key": "v:st25", "predicate": "TGST", "value": "95 - 105 ngày"},
        {"entity_key": "v:st25", "predicate": "Năng suất", "value": "6,5 - 7,0 tấn/ha"},
        {"entity_key": "v:st25", "predicate": "Hương vị", "value": "thơm lá dứa"},
        {"entity_key": "v:st25", "predicate": "Khối lượng quả", "value": "250 g"},
    ]
    added = backfill_single_cultivar_missing_specs(
        "Cho biết TGST, năng suất và hương vị của giống ST25?",
        ["v:st25"],
        facts,
        ["Năng suất: 6,5 - 7,0 tấn/ha"],
        {},
    )
    assert "TGST: 95 - 105 ngày" in added
    assert "Hương vị: thơm lá dứa" in added
    assert all("6,5 - 7,0" not in line for line in added)
    # Must return empty when >1 cultivar is focused
    assert backfill_single_cultivar_missing_specs("TGST?", ["v:st25", "v:om18"], facts, [], {}) == []


def test_q13_pure_active_composition_and_underscore_normalization() -> None:
    entities = [{"key": "p:tilt", "name": "Tilt Super 300EC", "entity_type": "thuoc_bvtv"}]
    rels = [
        {"predicate": "HOAT_CHAT", "object": "Propiconazole"},
        {"predicate": "CHUA_HOAT_CHAT", "object": "Difenoconazole"},
    ]
    ans = build_pure_active_composition_answer("Tilt Super 300EC chứa hoạt chất gì?", entities, rels, True)
    assert ans == "Tilt Super 300EC chứa hoạt chất Propiconazole, Difenoconazole."
    # Disallowed when dosage/PHI/pest is asked
    assert build_pure_active_composition_answer("Tilt Super 300EC phun liều bao nhiêu?", entities, rels, True) is None


def test_q18_q19_q20_symptom_helpers_and_neo4j_bulk_no_unbound_r() -> None:
    assert is_symptom_only_query("Triệu chứng bệnh đạo ôn là gì?", ["sb:dao_on"]) is True
    assert is_symptom_only_query("Triệu chứng bệnh đạo ôn và thuốc phun trị?", ["sb:dao_on"]) is False

    summary = build_symptom_only_summary(
        ["sb:dao_on"],
        {"sb:dao_on": {"label": "Bệnh đạo ôn"}},
        [{"entity_key": "sb:dao_on", "predicate": "CO_TRIEU_CHUNG", "value": "Vết bệnh hình thoi trên lá"}],
        [{"entity_key": "sb:other", "predicate": "CO_TRIEU_CHUNG", "value": "Không được lọt vào"}],
    )
    assert summary == ["Bệnh đạo ôn: Vết bệnh hình thoi trên lá"]

    driver = _FakeDriver(
        lambda _q, _p: [
            {
                "pest_key": "sb:dao_on",
                "pest_name": "Bệnh đạo ôn",
                "symptoms": [
                    {
                        "symptom_key": "tc:hinh_thoi",
                        "symptom_name": "Vết hình thoi",
                        "description": "Đốm hình thoi xám tro.",
                        "evidence": [{"unit_id": "u:1:1", "page_title": "Lúa", "quote": "Vết hình thoi"}],
                    }
                ],
            }
        ]
    )
    rows = Neo4jExplorer(driver).get_pest_symptoms_bulk(["sb:dao_on"])
    assert len(rows) == 1 and rows[0]["symptoms"][0]["evidence"][0]["unit_id"] == "u:1:1"
    cypher = driver.queries[0][0]
    assert "OPTIONAL MATCH (p)-[r:CO_TRIEU_CHUNG]->(s:TrieuChung)" in cypher
    assert "OPTIONAL MATCH (s)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)" in cypher
    assert "coalesce(ev.source_quarantined, false) = false" in cypher


def test_q38_q39_q40_region_cultivation_and_postharvest_underscore_normalization() -> None:
    # Q38: conflicting region filter for ĐBSCL
    facts_reg = [
        {"region": "ĐBSCL", "value": "Trồng quanh năm"},
        {"region": "Đồng bằng sông Hồng", "value": "Vụ Xuân miền Bắc"},
    ]
    kept_reg = filter_conflicting_region_facts("Kỹ thuật trồng ở ĐBSCL?", facts_reg)
    assert len(kept_reg) == 1 and kept_reg[0]["region"] == "ĐBSCL"

    # Q39: BUOC_CANH_TAC underscore normalization
    cult_facts = [
        {"entity_key": "crop:lua", "predicate": "BUOC_CANH_TAC", "value": "Làm đất kỹ"},
        {"entity_key": "crop:ngo", "predicate": "BUOC_CANH_TAC", "value": "Lên luống"},
        {"entity_key": "crop:lua", "predicate": "CHUA_HOAT_CHAT", "value": "Other"},
    ]
    extracted = extract_cultivation_step_facts(cult_facts, entity_keys=["crop:lua"])
    assert len(extracted) == 1 and extracted[0]["value"] == "Làm đất kỹ"

    # Q40: BAO_QUAN underscore normalization & unasked postharvest filtering
    ph_facts = [
        {"predicate": "BAO_QUAN", "value": "Phơi khô độ ẩm 13%"},
        {"predicate": "CHIEU_CAO", "value": "100 cm"},
    ]
    assert [r["value"] for r in filter_unasked_postharvest_facts("Chiều cao cây lúa?", ph_facts)] == ["100 cm"]
    assert len(filter_unasked_postharvest_facts("Cách bảo quản hạt lúa?", ph_facts)) == 2


def test_q41_shared_crop_management_intersection() -> None:
    safe_facts = [
        {"crop_key": "c:lua", "predicate": "sau_benh", "value": "Sâu cuốn lá"},
        {"crop_key": "c:ngo", "predicate": "sau_benh", "value": "Sâu cuốn lá"},
        {"crop_key": "c:lua", "predicate": "sau_benh", "value": "Rầy nâu"},
    ]
    mat_rows = [
        {"crop_key": "c:lua", "value": "Bacillus thuringiensis"},
        {"crop_key": "c:ngo", "value": "Bacillus thuringiensis"},
        {"crop_key": "c:lua", "value": "Carbofuran"},
        {"crop_key": "c:ngo", "value": "Carbofuran"},
    ]
    shared = compute_shared_crop_management_intersection(
        ["c:lua", "c:ngo"],
        safe_facts,
        mat_rows,
        banned_materials=["Carbofuran"],
    )
    assert shared == {"pests": ["Sâu cuốn lá"], "materials": ["Bacillus thuringiensis"]}


def test_q46_salinity_ocr_percent_to_permille_vs_non_salinity_percent() -> None:
    eff_text, eff_num = normalize_salinity_and_numeric_bound("10% efficacy", canonical_unit="%", context="hiệu lực thuốc")
    assert eff_text == "10% efficacy" and eff_num == 10.0

    sal_text, sal_num = normalize_salinity_and_numeric_bound("độ mặn 4%", canonical_unit="‰")
    assert sal_text == "độ mặn 4‰" and sal_num == 4.0

    rng_text, rng_num = normalize_salinity_and_numeric_bound("2 - 4%", context="chịu độ mặn")
    assert rng_text == "2 - 4‰" and rng_num == 3.0


def test_q50_author_origin_ranking_requires_non_empty_evidence_fields() -> None:
    @dataclass
    class _Idx:
        entities: list[dict[str, Any]]
        relationships: list[dict[str, Any]]
        facts: list[dict[str, Any]]
        text_units: list[dict[str, Any]]

    idx = _Idx(
        entities=[
            {"entity_key": "v:st25", "ten": "Lúa ST25", "label": "GiongCay"},
            {"entity_key": "auth:hqc", "ten": "Hồ Quang Cua", "label": "TacGiaDonVi"},
        ],
        relationships=[
            # Incomplete evidence (empty quote) must be excluded from evidence
            {
                "rel_type": "DUOC_CHON_TAO_BOI",
                "src_key": "v:st25",
                "src_name": "Lúa ST25",
                "dst_key": "auth:hqc",
                "dst_name": "Hồ Quang Cua",
                "unit_id": "u:bad",
                "quote": "",
            },
            # Complete safe evidence must be included
            {
                "rel_type": "DUOC_CHON_TAO_BOI",
                "src_key": "v:st25",
                "src_name": "Lúa ST25",
                "dst_key": "auth:hqc",
                "dst_name": "Hồ Quang Cua",
                "unit_id": "u:good",
                "quote": "Hồ Quang Cua chọn tạo ST25",
            },
        ],
        facts=[],
        text_units=[
            {"unit_id": "u:bad", "page_title": "ST25"},
            {"unit_id": "u:good", "page_title": "Lúa ST25"},
        ],
    )
    intent = GlobalAnalyticalIntent(kind="author_origin_ranking", sub_filter="author")
    local_res = execute_global_analytics_local(idx, intent, "Tác giả chọn tạo?")
    assert local_res is not None
    assert local_res["source_unit_ids"] == ["u:good"]
    assert local_res["citations"][0]["quote"] == "Hồ Quang Cua chọn tạo ST25"

    # Neo4j path verifies non-empty unit_id, quote, and page_title in Cypher and result filtering
    driver = _FakeDriver(
        lambda _q, _p: [
            {
                "entity_key": "auth:hqc",
                "label": "TacGiaDonVi",
                "ten": "Hồ Quang Cua",
                "cnt": 1,
                "samples": ["Lúa ST25"],
                "sample_rels": [],
                "evidence": [
                    {"unit_id": "u:good", "quote": "Hồ Quang Cua chọn tạo ST25", "page_title": "Lúa ST25"},
                    {"unit_id": "u:empty_quote", "quote": "", "page_title": "Lúa ST25"},
                ],
            }
        ]
    )
    neo_res = execute_global_analytics_neo4j(driver, "neo4j", intent, "Tác giả chọn tạo?")
    assert neo_res is not None
    cypher = driver.queries[0][0]
    assert "trim(coalesce(unit.unit_id, '')) <> ''" in cypher
    assert "trim(coalesce(r.quote, '')) <> ''" in cypher
    assert "trim(coalesce(doc.title, '')) <> ''" in cypher
    assert global_analytics._rel_safe_filter("r") in cypher
    assert neo_res["source_unit_ids"] == ["u:good"]


def test_q51_q52_q62_caveat_protection_dual_stress_and_regulatory_citation() -> None:
    # Q51
    assert is_protected_caveat_paragraph("Lưu ý đánh đổi: năng suất tăng nhưng giảm chịu hạn.") is True
    assert is_protected_caveat_paragraph("[Cảnh báo pháp lý]: Cấm lưu hành.") is True
    assert is_protected_caveat_paragraph("Thông tin canh tác thông thường.") is False

    # Q52 local formatter
    lines, ev = format_dual_stress_varieties_summary(
        [
            {"variety": "OM5451", "tolerance": "chịu tốt phèn mặn", "yield": "7 tấn/ha"},
            {"variety": "IR64", "tolerance": "chịu mặn nhẹ", "yield": "5 tấn/ha"},
        ]
    )
    assert len(ev) == 1 and ev[0]["variety"] == "OM5451"
    assert any("OM5451" in ln for ln in lines)

    # Q52 Neo4j mock confirming bound alias ev (no unbound r) and safe CHUNG_MINH_BOI
    driver = _FakeDriver(
        lambda _q, _p: [
            {
                "variety_key": "v:om5451",
                "variety_name": "OM5451",
                "tolerance_vals": ["Độ mặn: 4‰", "Phèn: chịu tốt"],
                "yield_vals": ["7 tấn/ha"],
                "evidence": [{"unit_id": "u:52", "page_title": "OM5451", "quote": "Chịu phèn mặn"}],
            }
        ]
    )
    neo_dual = Neo4jExplorer(driver).get_dual_stress_varieties(["phèn", "mặn"])
    assert len(neo_dual) == 1 and neo_dual[0]["variety_name"] == "OM5451"
    cypher = driver.queries[0][0]
    assert "OPTIONAL MATCH (q)-[ev:CHUNG_MINH_BOI]->(u:DoanVanBan)<-[:CO_DOAN_VAN]-(doc:TaiLieuNguon)" in cypher
    assert "coalesce(ev.source_quarantined, false) = false" in cypher
    assert 'rel_safe_filter("r")' not in cypher

    # Q62 regulatory fallback citation
    cit = build_regulatory_fallback_citation("75/2025/TT-BNNMT", quote="Phụ lục I")
    assert cit == {
        "source_id": "bvtv_registry:75/2025/TT-BNNMT",
        "citation": "Danh mục thuốc bảo vệ thực vật theo Thông tư 75/2025/TT-BNNMT",
        "quote": "Phụ lục I",
        "verified": True,
    }


def test_t13_semantic_polish_q41_q52_q20_m04() -> None:
    from wikicrop_kg.graph.synthesizer import _trim_at_word_boundary
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input

    # Q41: keep accented "hai là gì" intact (never rewrite to "hại lá gì")
    q41 = "Cam và bưởi cùng bị những loại sâu bệnh nào, và cách phòng trừ chung cho cả hai là gì?"
    norm_q41 = normalize_vietnamese_input(q41)
    assert "hại lá" not in norm_q41.lower()
    assert "hai là gì" in norm_q41.lower()

    # Q41: truncation balances unmatched "(" cleanly
    raw_long = (
        "Chlorantraniliprole, Thiamethoxam, Virtako 40WG — Phun 5 lần thuốc BVTV trên vụ trái "
        "(Lần 1: Khi trái được 4 tuần tuổi; Lần 2: Sau phun lần 1 là 2 tuần; Lần 3: Sau phun lần 1 là 4 tuần)."
    )
    trimmed = _trim_at_word_boundary(raw_long, 125)
    assert trimmed.count("(") == trimmed.count(")")
    assert "(Lần 1:" not in trimmed

    # Q52: Cypher filters tolerance_vals strictly to $terms; Jasmine 85 ("nhẹ") -> Chịu nhẹ, yield-first ordering
    driver = _FakeDriver(lambda _q, _p: [])
    Neo4jExplorer(driver).get_dual_stress_varieties(["phèn", "mặn"])
    cypher = driver.queries[0][0]
    assert "any(st IN $terms WHERE toLower(trait_name + ' ' + coalesce(q.raw_value, '')) CONTAINS st)" in cypher

    lines, _ev = format_dual_stress_varieties_summary(
        [
            {"variety": "Lúa Jasmine 85", "tolerance": "Khả năng chịu phèn mặn: nhẹ", "yield": "7-9 tấn/ha"},
            {"variety": "Mận Tam Hoa", "tolerance": "Khả năng chịu phèn: khá tốt; Khả năng chịu mặn: khá tốt", "yield": ""},
            {"variety": "Lúa OM461", "tolerance": "Khả năng chịu phèn mặn: rất tốt", "yield": "5-8 tấn/ha"},
            {"variety": "Lúa ST25", "tolerance": "Khả năng chịu phèn: rất tốt; Khả năng chịu mặn: rất tốt", "yield": ""},
            {"variety": "Lúa Đài Thơm 8", "tolerance": "Khả năng chịu phèn mặn: khá", "yield": "7-9 tấn/ha"},
        ]
    )
    joined_lines = "\n".join(lines)
    assert any(ln.startswith("Chịu nhẹ:") and "Lúa Jasmine 85" in ln for ln in lines)
    assert any(ln.startswith("Chịu khá:") and "Mận Tam Hoa" in ln and "Lúa Đài Thơm 8" in ln for ln in lines)
    fair_line = next(ln for ln in lines if ln.startswith("Chịu khá:"))
    assert fair_line.index("Lúa Đài Thơm 8") < fair_line.index("Mận Tam Hoa")
    strong_line = next(ln for ln in lines if ln.startswith("Chịu tốt:"))
    assert strong_line.index("Lúa OM461") < strong_line.index("Lúa ST25")
    assert "Jasmine 85" not in strong_line
    assert "Chịu nhẹ:" in joined_lines

    # Q52 also keeps unrelated "Năng suất: cao" out when Neo4j filters tolerance_vals
    assert any("Lúa ST25" in ln for ln in lines if ln.startswith("Chịu tốt:"))

    # Verify M04 app.py guard skips CHUA_HOAT_CHAT / DAC_TRI_CHO when not asking chem/control
    app_src = Path("src/wikicrop_kg/web/app.py").read_text(encoding="utf-8")
    assert 'not _asks_chem_or_control and (_rels_in_sec & {"CHUA_HOAT_CHAT", "DAC_TRI_CHO"})' in app_src


def test_resolve_premise_specialist_config_valid_and_security(tmp_path: Path, monkeypatch: Any) -> None:
    import hashlib
    from types import SimpleNamespace

    from wikicrop_kg.local_ai import gguf_runner as gguf_runner_mod
    from wikicrop_kg.local_ai.gguf_runner import resolve_premise_specialist_config

    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)
    gguf_file = models_dir / "premise_v66.gguf"
    payload = b"GGUF" + b"\x00" * 128
    gguf_file.write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()

    monkeypatch.setattr(gguf_runner_mod, "settings", SimpleNamespace(project_root=tmp_path))

    # 1. Valid pointer resolves cleanly with verified SHA-256
    (models_dir / "active_slm.json").write_text(
        json.dumps(
            {
                "path": "models/premise_v66.gguf",
                "sha256": good_sha,
                "premise_specialist": {
                    "path": "models/premise_v66.gguf",
                    "sha256": good_sha,
                    "schema_version": "6.6.0",
                    "is_v711_model": False,
                },
            }
        ),
        encoding="utf-8",
    )
    resolved = resolve_premise_specialist_config()
    assert resolved is not None
    r_path, r_sha, r_meta = resolved
    assert r_path == gguf_file.resolve()
    assert r_sha == good_sha
    assert r_meta["schema_version"] == "6.6.0"
    assert r_meta["is_v711_model"] is False

    # 2. Path traversal rejected (returns None)
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(payload)
    (models_dir / "active_slm.json").write_text(
        json.dumps(
            {
                "premise_specialist": {
                    "path": "../outside.gguf",
                    "sha256": good_sha,
                }
            }
        ),
        encoding="utf-8",
    )
    assert resolve_premise_specialist_config() is None

    # 3. SHA-256 mismatch rejected (returns None)
    (models_dir / "active_slm.json").write_text(
        json.dumps(
            {
                "premise_specialist": {
                    "path": "models/premise_v66.gguf",
                    "sha256": "0" * 64,
                }
            }
        ),
        encoding="utf-8",
    )
    assert resolve_premise_specialist_config() is None


def test_create_app_preserves_injected_mock_on_premise_verifier() -> None:
    from wikicrop_kg.web.app import create_app

    class _DummyBackend:
        def is_available(self) -> bool:
            return False

        def status(self) -> dict[str, Any]:
            return {"is_v711_model": False}

    dummy = _DummyBackend()
    app = create_app(local_ai_backend=dummy)
    assert app.state.local_ai_backend is dummy
    assert app.state.premise_ai_backend is dummy
    assert app.state.premise_verifier.backend is dummy


def test_stage0_f19_carry_over_real_text_unit_schema_and_scope_filter() -> None:
    from wikicrop_kg.web.answer_formatter import filter_excerpts_by_plant_scope
    from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator

    orch = V711AIOrchestrator(backend=None)
    entities = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": ["lúa"]},
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
        {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24", "cach_goi": ["ST24"]},
    ]
    relationships = [
        {"src_key": "caytrong:lua", "src_name": "Lúa", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_st25", "dst_name": "Lúa ST25"},
        {"src_key": "caytrong:lua", "src_name": "Lúa", "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_st24", "dst_name": "Lúa ST24"},
    ]
    raw_units = [
        {
            "unit_id": "u:10:0010",
            "page_id": 10,
            "order_index": 10,
            "page_title": "Cây Lúa",
            "heading_path": "Các giống phổ biến",
            "clean_text": "Lúa ST25 là giống lúa thơm đặc sản Sóc Trăng.",
            "quotes": ["Lúa ST25 là giống lúa thơm đặc sản Sóc Trăng."],
        },
        {
            "unit_id": "u:10:0011",
            "page_id": 10,
            "order_index": 11,
            "page_title": "Cây Lúa",
            "heading_path": "Các giống phổ biến",
            "clean_text": "Giống này chống chịu mặn khá và cho cơm mềm dẻo.",
            "quotes": ["Giống này chống chịu mặn khá và cho cơm mềm dẻo."],
        },
        {
            "unit_id": "u:10:0012",
            "page_id": 10,
            "order_index": 12,
            "page_title": "Cây Lúa",
            "heading_path": "Các giống phổ biến > 2. So sánh",
            "clean_text": "Cả ST24 và ST25 đều có chất lượng gạo ngon.",
            "quotes": ["Cả ST24 và ST25 đều có chất lượng gạo ngon."],
        },
        {
            "unit_id": "u:10:0013",
            "page_id": 10,
            "order_index": 13,
            "page_title": "Cây Lúa",
            "heading_path": "Các giống phổ biến > 2. So sánh",
            "clean_text": "Cái này cần lưu ý điều kiện đất ven biển.",
            "quotes": ["Cái này cần lưu ý điều kiện đất ven biển."],
        },
    ]

    resolved = orch.apply_stage0_anaphora_carry_over("Lúa ST25 chịu mặn như thế nào?", raw_units, entities=entities)
    assert resolved[1].get("carried_over_entity") is True
    assert resolved[1].get("entity_key") == "giongcay:lua_st25"
    assert resolved[1].get("entity_name") == "Lúa ST25"
    assert "Lúa ST25" in resolved[1].get("resolved_clean_text", "")
    # Verbatim source text and quotes must remain untouched for 100% quote_match.
    assert resolved[1]["clean_text"] == "Giống này chống chịu mặn khá và cho cơm mềm dẻo."
    assert resolved[1]["quotes"] == ["Giống này chống chịu mặn khá và cho cơm mềm dẻo."]
    # Ambiguous section following ST24 + ST25 must NOT be attributed to ST25.
    assert not resolved[3].get("carried_over_entity")

    scoped = filter_excerpts_by_plant_scope("Lúa ST25 chịu mặn như thế nào?", resolved, entities, relationships)
    scoped_ids = {u["unit_id"] for u in scoped}
    assert "u:10:0011" in scoped_ids
    assert "u:10:0013" not in scoped_ids


def test_api_ask_wires_stage0_f19_carry_over_and_preserves_quotes() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    entities = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa", "cach_goi": ["lúa"]},
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"], "coverage_status": "full"},
    ]
    raw_units = [
        {
            "unit_id": "u:10:0010",
            "page_id": 10,
            "order_index": 10,
            "page_title": "Cây Lúa",
            "heading_path": "Các giống phổ biến > 1. Lúa ST25",
            "clean_text": "Lúa ST25 có thời gian sinh trưởng 105 ngày.",
            "quotes": ["Lúa ST25 có thời gian sinh trưởng 105 ngày."],
        },
        {
            "unit_id": "u:10:0011",
            "page_id": 10,
            "order_index": 11,
            "page_title": "Cây Lúa",
            "heading_path": "Các giống phổ biến > 1. Lúa ST25",
            "clean_text": "Giống này chống chịu mặn khá và cho cơm mềm dẻo.",
            "quotes": ["Giống này chống chịu mặn khá và cho cơm mềm dẻo."],
        },
    ]

    class _FakeEngine:
        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "mode_used": "local",
                "answer": "Lúa ST25 có thời gian sinh trưởng 105 ngày.",
                "refused": False,
                "citations": [{"source_id": "u:10:0010", "page_title": "Cây Lúa", "quote": "Lúa ST25 có thời gian sinh trưởng 105 ngày."}],
                "context": {
                    "entities": entities,
                    "facts": [
                        {
                            "fact_id": "f_st25_1",
                            "fact_type": "QuanSatTinhTrang",
                            "subject_key": "giongcay:lua_st25",
                            "subject_name": "Lúa ST25",
                            "trait_name": "Thời gian sinh trưởng",
                            "raw_value": "105 ngày",
                            "evidence": [{"unit_id": "u:10:0010", "quote": "Lúa ST25 có thời gian sinh trưởng 105 ngày."}],
                        }
                    ],
                    "relationships": [
                        {"src_key": "caytrong:lua", "src_name": "Lúa", "src_labels": ["CayTrong"], "rel_type": "BAO_GOM", "dst_key": "giongcay:lua_st25", "dst_name": "Lúa ST25", "dst_labels": ["GiongCay"]}
                    ],
                    "text_units": raw_units,
                    "communities": [],
                },
            }

    class _FakeExplorer:
        def get_overview(self) -> dict[str, Any]:
            return {"status": "ok"}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            return [entities[1]]

        def enrich_source_excerpts(self, citations: Any, facts: Any, text_units: Any, *, max_excerpts: int = 12) -> list[dict[str, Any]]:
            return [dict(u) for u in text_units]

        def get_direct_typed_edges(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

    class _NoSLM:
        def is_available(self) -> bool:
            return False

        def status(self) -> dict[str, Any]:
            return {"is_v711_model": False}

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer(), local_ai_backend=_NoSLM())
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "Lúa ST25 chống chịu mặn thế nào?", "mode": "local", "use_local_ai": False})
    assert resp.status_code == 200
    data = resp.json()
    ex_by_id = {ex["unit_id"]: ex for ex in data["source_excerpts"]}
    assert "u:10:0011" in ex_by_id
    assert ex_by_id["u:10:0011"]["carried_over_entity"] is True
    assert ex_by_id["u:10:0011"]["quotes"] == ["Giống này chống chịu mặn khá và cho cơm mềm dẻo."]
    assert "chống chịu mặn khá" in data["answer"]
    assert "Lúa ST25" in data["answer"]


def test_polisher_v711_bypasses_legacy_12_bullets_and_1250_chars() -> None:
    bullets = [
        f"Giống lúa ST25 ở mẫu quan sát số {i} đạt năng suất ổn định khoảng 6,5 tấn/ha và phát triển tốt trên vùng đất phù sa."
        for i in range(1, 15)
    ]
    assert len(bullets) > ShortSummaryPolisher.MAX_BULLETS
    assert sum(len(b) for b in bullets) > ShortSummaryPolisher.MAX_SOURCE_CHARS

    def _responder(sys_prompt: str, user_prompt: str, kwargs: dict[str, Any]) -> tuple[str, str, float]:
        payload = json.loads(user_prompt)
        fact = payload["locked_facts"][0]
        rewritten = fact.replace("đạt năng suất ổn định khoảng", "cho năng suất ổn định tầm")
        return json.dumps({"block_id": payload["block_id"], "prose": rewritten}, ensure_ascii=False), "ok", 1.0

    backend = _FakeSLMBackend(_responder, status_dict=_v711_status(), model_name="qwen3-1.7b-v711")
    res = ShortSummaryPolisher(backend).polish("Năng suất ST25?", bullets, required_entities=["Lúa ST25"])
    assert res.accepted is True
    assert res.blocks_polished == 1
    assert res.fallback_reason == ""
    assert len(backend.calls) == 1
    sent_payload = json.loads(backend.calls[0]["user_prompt"])
    assert "số 1" in sent_payload["locked_facts"][0]
    assert "số 14" in sent_payload["locked_facts"][0]


def test_decomposer_has_no_min_complex_chars_and_calls_slm_on_short_conjunctive() -> None:
    assert not hasattr(QueryDecomposer, "MIN_COMPLEX_CHARS")
    short_q = "ST25 năng suất và TGST?"
    assert len(short_q) < 55
    slm_payload = json.dumps(
        {
            "query_type": "MULTI_INTENT",
            "logic": "AND",
            "shared_entities": ["ST25"],
            "asks": [
                {"ask_id": "A1", "subject": "ST25", "aspect": "yield", "requirement": "năng suất", "span": "năng suất", "negative_constraint": False},
                {"ask_id": "A2", "subject": "ST25", "aspect": "growth_duration", "requirement": "TGST", "span": "TGST", "negative_constraint": False},
            ],
            "target_hops": [],
        },
        ensure_ascii=False,
    )
    backend = _FakeSLMBackend([(slm_payload, "ok", 2.0)], status_dict=_v711_status(), model_name="qwen3-1.7b-v711")
    plan = QueryDecomposer(backend).decompose(short_q, linked_entities=["ST25"])
    assert len(backend.calls) == 1
    assert plan.used_slm is True
    assert plan.query_type == "MULTI_INTENT"
    assert len(plan.asks) == 2


def test_cap_bloated_summary_uncapped_by_default_and_caps_when_explicit() -> None:
    from wikicrop_kg.web.app import _cap_bloated_summary

    long_paras = ["[Cảnh báo pháp lý: giữ nguyên]", "A " * 1200]
    uncapped = _cap_bloated_summary(long_paras)
    assert uncapped == [p.strip() for p in long_paras]

    capped = _cap_bloated_summary(long_paras, max_total_chars=600)
    assert any("Cảnh báo pháp lý" in p for p in capped)
    assert sum(len(p) for p in capped) < 900


def test_chunk_processor_oversized_section_splits_with_1_sentence_overlap_no_dup() -> None:
    sents = [
        f"Đoạn mô tả nông học số {i} về giống lúa ST25 trồng ở vùng đất phù sa ven biển vụ Đông Xuân đạt năng suất ổn định."
        for i in range(1, 20)
    ]
    long_text = " ".join(sents)
    assert len(long_text) > 1500

    captured_prompts: list[dict[str, Any]] = []

    def _responder(sys_prompt: str, user_prompt: str, kwargs: dict[str, Any]) -> tuple[str, str, float]:
        payload = json.loads(user_prompt)
        captured_prompts.append(payload)
        if "sections" in payload:
            sids = [s["sid"] for s in payload["sections"]]
            return json.dumps({"keep_ids": sids, "covered_ask_ids": ["A1"], "missing_ask_ids": []}, ensure_ascii=False), "ok", 1.0
        n = len(payload.get("blocks") or [])
        return json.dumps({"connectors": ["none"] + ["them"] * max(0, n - 1)}, ensure_ascii=False), "ok", 1.0

    backend = _FakeSLMBackend(_responder, status_dict=_v711_status(), model_name="qwen3-1.7b-v711", n_ctx=1024)
    proc = SequentialChunkProcessor(backend=backend, char_threshold=500, deadline_s=10.0)
    sec = MicroSection(
        sid="S1",
        text=long_text,
        entity_key="giongcay:lua_st25",
        entity_name="Lúa ST25",
        entity_type="GiongCay",
        aspect="general",
    )
    res = proc.process("năng suất giống lúa ST25", [sec], use_slm=True)
    # Must split S1 into multiple sub-sections (S1_p1, S1_p2, ...)
    kept_sids = [s.sid for s in res.kept_sections]
    assert len(kept_sids) >= 2
    assert all(sid.startswith("S1_p") for sid in kept_sids)

    # Every later sub-section sent to SLM must carry the previous sentence as read-only overlap context
    sent_sections = [s for p in captured_prompts if "sections" in p for s in p["sections"]]
    by_sid = {s["sid"]: s["text"] for s in sent_sections}
    assert "[Ngữ cảnh câu trước:" not in by_sid["S1_p1"]
    assert "[Ngữ cảnh câu trước:" in by_sid["S1_p2"]
    first_chunk_last_sent = res.kept_sections[0].text.split(".")[-2].strip()
    assert first_chunk_last_sent in by_sid["S1_p2"]

    # Emitted paragraphs must NEVER duplicate any sentence from the overlap context
    joined_out = " ".join(res.paragraphs)
    for sent in sents:
        assert joined_out.count(sent) == 1


def test_polisher_splits_oversized_single_block_within_n_ctx_without_duplicating_sentences() -> None:
    sents = [
        "Lúa ST25 cho hạt gạo thon dài trắng đẹp và cơm mềm dẻo khi nấu ở điều kiện bình thường."
    ] + [
        f"Giống này ở thí nghiệm số {i} đạt năng suất ổn định khoảng 6,8 tấn/ha trên vùng đất phù sa."
        for i in range(1, 14)
    ]
    long_block = " ".join(sents)
    assert len(long_block) > 1000

    seen_calls: list[dict[str, Any]] = []

    def _responder(sys_prompt: str, user_prompt: str, kwargs: dict[str, Any]) -> tuple[str, str, float]:
        payload = json.loads(user_prompt)
        seen_calls.append({"payload": payload, "max_tokens": kwargs.get("max_tokens", 0)})
        fact = payload["locked_facts"][0]
        rewritten = fact.replace("đạt năng suất ổn định khoảng", "ghi nhận năng suất khoảng")
        if rewritten == fact:
            rewritten = fact.replace("cho hạt gạo thon dài", "có hạt gạo thon dài")
        return json.dumps({"block_id": payload["block_id"], "prose": rewritten}, ensure_ascii=False), "ok", 1.0

    backend = _FakeSLMBackend(_responder, status_dict=_v711_status(), model_name="qwen3-1.7b-v711", n_ctx=1024)
    polisher = ShortSummaryPolisher(backend)
    res = polisher.polish_blocks(
        "Đặc điểm Lúa ST25?",
        [{"block_id": "B1", "entity": "Lúa ST25", "entity_count": 1, "text": long_block}],
    )
    assert res.accepted is True
    assert res.blocks_polished == 1
    assert len(seen_calls) >= 2
    # Later sub-chunk starting with "Giống này" must be anchored with explicit entity "Lúa ST25"
    second_fact = seen_calls[1]["payload"]["locked_facts"][0]
    assert second_fact.startswith("Lúa ST25")
    # Every call must stay within n_ctx=1024 token budget
    for call in seen_calls:
        est_prompt_tok = len(json.dumps(call["payload"], ensure_ascii=False)) // 3 + 180
        assert est_prompt_tok + call["max_tokens"] <= 1024 + 128
    # Output stays a single block line with zero duplicated experiment markers
    assert len(res.text.splitlines()) == 1
    for i in range(1, 14):
        assert res.text.count(f"thí nghiệm số {i} ") == 1


def test_crop_varieties_overview_filters_unasked_columns_and_name_only_catalog() -> None:
    from wikicrop_kg.web.answer_formatter import _format_crop_varieties_overview

    varieties = [
        {
            "variety_key": f"giongcay:lua_{i}",
            "variety_name": f"Lúa GI{i}",
            "duration": f"{95 + (i % 15)} ngày",
            "yield_val": f"{6.5 + (i % 5) * 0.2:.1f} tấn/ha",
            "height": f"{95 + (i % 10)} cm",
            "resistance": "Kháng đạo ôn cấp 3",
            "quality": "Gạo thơm dẻo, hạt dài",
            "other_traits": [],
            "evidence": [],
        }
        for i in range(1, 121)
    ]
    overview = {
        "crop_key": "caytrong:lua",
        "crop_name": "Lúa",
        "total_varieties": 120,
        "varieties_with_data": 120,
        "subgroups": [{"name": "Lúa thơm", "count": 40}],
        "varieties": varieties,
        "all_sample_names": [v["variety_name"] for v in varieties],
    }

    # Mode A: specific attribute only ("năng suất") -> drop Cao, Kháng/chịu, Đặc tính
    res_yield = _format_crop_varieties_overview("Các giống lúa có năng suất bao nhiêu?", overview)
    assert res_yield is not None
    paras_y, specs_y = res_yield
    body_y = "\n".join(paras_y)
    assert "Năng suất:" in body_y
    assert "Cao:" not in body_y
    assert "Kháng/chịu:" not in body_y
    assert "Đặc tính:" not in body_y
    assert len(specs_y) == 120
    assert all("Năng suất:" in sp["value"] and "Cao:" not in sp["value"] for sp in specs_y)

    # Mode B: name-only listing -> compact list of names without full metric dump
    res_names = _format_crop_varieties_overview("Liệt kê tên các giống lúa trong hệ thống", overview)
    assert res_names is not None
    paras_n, _specs_n = res_names
    body_n = "\n".join(paras_n)
    assert "Danh sách 120 giống Lúa" in body_n
    assert "Lúa GI1" in body_n and "Lúa GI120" in body_n
    assert "Năng suất:" not in body_n
    assert "Kháng/chịu:" not in body_n

    # Mode C: general comparison -> retains all columns
    res_full = _format_crop_varieties_overview("So sánh các loại lúa trong hệ thống", overview)
    assert res_full is not None
    body_f = "\n".join(res_full[0])
    assert "So sánh chi tiết" in body_f
    assert "TGST:" in body_f and "Năng suất:" in body_f and "Cao:" in body_f and "Kháng/chịu:" in body_f and "Đặc tính:" in body_f


def test_api_ask_skips_slm_polish_on_100_varieties_catalog_and_unpins_numeric_noise() -> None:
    from pathlib import Path

    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    app_src = Path("src/wikicrop_kg/web/app.py").read_text(encoding="utf-8")
    assert 'or re.search(r"\\d", _p_s)' not in app_src

    varieties = [
        {
            "variety_key": f"giongcay:lua_c{i}",
            "variety_name": f"Lúa C{i}",
            "duration": "100 ngày",
            "yield_val": "7 tấn/ha",
            "height": "100 cm",
            "resistance": "Kháng rầy",
            "quality": "Thơm dẻo",
            "other_traits": [],
            "evidence": [],
        }
        for i in range(1, 101)
    ]
    overview = {
        "crop_key": "caytrong:lua",
        "crop_name": "Lúa",
        "total_varieties": 100,
        "varieties_with_data": 100,
        "subgroups": [],
        "varieties": varieties,
        "all_sample_names": [v["variety_name"] for v in varieties],
    }

    class _CountingV711SLM(_FakeSLMBackend):
        pass

    slm = _CountingV711SLM(
        lambda s, u, kw: (json.dumps({"normalized_query": "Liệt kê tên các giống lúa", "mode": "local", "scope_tier": "broad", "top_k": 10}, ensure_ascii=False), "ok", 1.0),
        status_dict=_v711_status(),
        model_name="qwen3-1.7b-v711",
    )

    class _FakeEngine:
        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "mode_used": "local",
                "answer": "Lúa có 100 giống.",
                "refused": False,
                "citations": [],
                "context": {
                    "entities": [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _FakeExplorer:
        def get_overview(self) -> dict[str, Any]:
            return {"status": "ok"}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            return [{"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"}]

        def get_crop_varieties_overview(self, crop_key: str) -> dict[str, Any]:
            return overview

        def enrich_source_excerpts(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

        def get_direct_typed_edges(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

    app = create_app(engine=_FakeEngine(), explorer=_FakeExplorer(), local_ai_backend=slm)
    with TestClient(app) as client:
        resp = client.post("/api/ask", json={"query": "Liệt kê tên các giống lúa", "mode": "local", "use_local_ai": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["slm_fallback_reason"] == "skip_polish"
    assert data["slm_blocks_polished"] == 0
    # Zero polish_block calls must happen on a 100-variety catalog query
    polish_calls = [c for c in slm.calls if "POLISH_BLOCK" in c["system_prompt"] or "locked_facts" in c["user_prompt"]]
    assert len(polish_calls) == 0
    assert "Năng suất:" not in data["answer"]
    assert "Lúa C100" in data["answer"]


def test_soft_trade_name_usability_escalates_banned_but_keeps_legal_product_normal() -> None:
    from fastapi.testclient import TestClient

    from wikicrop_kg.web.app import create_app

    class _OffSLM:
        def is_available(self) -> bool:
            return False

        def status(self) -> dict[str, Any]:
            return {"is_v711_model": False}

    # Case 1: soft usability question with crop name for banned-active trade product
    class _BannedTradeEngine:
        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "mode_used": "hybrid",
                "answer": "Thuốc X dùng phòng trừ sâu hại trên sầu riêng.",
                "citations": [],
                "refused": False,
                "context": {
                    "entities": [
                        {"entity_key": "sanphamvattu:thuoc_x", "label": "SanPhamVatTu", "ten": "Thuốc X"},
                        {"entity_key": "caytrong:sau_rieng", "label": "CayTrong", "ten": "Sầu riêng"},
                    ],
                    "facts": [],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _BannedTradeExplorer:
        driver = object()
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **kw: Any) -> list[dict[str, Any]]:
            return []

        def get_material_active_ingredients(self, keys: list[str]) -> list[dict[str, Any]]:
            return [
                {
                    "material_key": "sanphamvattu:thuoc_x",
                    "material_name": "Thuốc X",
                    "label": "SanPhamVatTu",
                    "active_ingredients": ["Carbofuran"],
                }
            ]

        def get_banned_material_facts(self, banned: list[str], limit: int = 8) -> list[dict[str, Any]]:
            return [
                {
                    "fact_id": "pg:test:banned_1",
                    "fact_type": "HuongDanDacTri",
                    "subject_name": "Sầu riêng",
                    "summary": "Phòng trừ sâu đục thân",
                    "regulatory_status": "banned_or_withdrawn_vn",
                    "banned_materials": ["Carbofuran"],
                    "evidence": [],
                }
            ]

    app_banned = create_app(engine=_BannedTradeEngine(), explorer=_BannedTradeExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app_banned) as client:
        r1 = client.post("/api/ask", json={"query": "Thuốc X xài cho sầu riêng được ko?", "use_local_ai": False})
    assert r1.status_code == 200
    d1 = r1.json()
    joined1 = " ".join(d1["summary_paragraphs"])
    assert "Carbofuran" in joined1
    assert "Cảnh báo pháp lý" in joined1
    assert any("75/2025/TT-BNNMT" in str(c.get("source_id") or "") for c in d1["citations"])

    # Case 2: soft usability question for legal trade product keeps technical answer (no legality boilerplate)
    class _LegalTradeEngine:
        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "mode_used": "hybrid",
                "answer": "Virtako 40WG giúp phòng trừ sâu cuốn lá và sâu đục thân trên lúa.",
                "citations": [],
                "refused": False,
                "context": {
                    "entities": [
                        {"entity_key": "sanphamvattu:virtako_40wg", "label": "SanPhamVatTu", "ten": "Virtako 40WG"},
                        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
                    ],
                    "facts": [
                        {
                            "fact_id": "f_virtako_1",
                            "fact_type": "HuongDanDacTri",
                            "subject_name": "Lúa",
                            "materials": ["Virtako 40WG"],
                            "target_pests": ["Sâu cuốn lá"],
                            "summary": "Phun Virtako 40WG để phòng trừ sâu cuốn lá trên lúa.",
                            "regulatory_status": "standard",
                            "evidence": [],
                        }
                    ],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _LegalTradeExplorer:
        driver = object()
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **kw: Any) -> list[dict[str, Any]]:
            return []

        def get_material_active_ingredients(self, keys: list[str]) -> list[dict[str, Any]]:
            return [
                {
                    "material_key": "sanphamvattu:virtako_40wg",
                    "material_name": "Virtako 40WG",
                    "label": "SanPhamVatTu",
                    "active_ingredients": ["Chlorantraniliprole", "Thiamethoxam"],
                }
            ]

        def get_banned_material_facts(self, banned: list[str], limit: int = 8) -> list[dict[str, Any]]:
            return []

    app_legal = create_app(engine=_LegalTradeEngine(), explorer=_LegalTradeExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app_legal) as client:
        r2 = client.post("/api/ask", json={"query": "Có thể dùng Virtako 40WG phun cho lúa được không?", "use_local_ai": False})
    assert r2.status_code == 200
    d2 = r2.json()
    joined2 = " ".join(d2["summary_paragraphs"])
    assert "không nằm trong danh sách hoạt chất bị cấm" not in joined2
    assert "Cảnh báo pháp lý" not in joined2
    assert "Virtako 40WG" in joined2


def test_multi_variety_compare_scoping_fairness_and_backfill_regression() -> None:
    """Case A/B/C/D: Prevent sibling crowding on explicit comparison, backfill QuanSatTinhTrang, focus aspects, normalize typos."""
    from fastapi.testclient import TestClient
    from scripts.eval_thesis_benchmark import OfflineEvidenceSynthesizer

    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.local_ai.vi_input_norm import (
        load_vi_normalization_lexicon,
        normalize_vietnamese_input,
    )
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    load_vi_normalization_lexicon.cache_clear()
    norm_typo = normalize_vietnamese_input("so sánh năng xuất của st25 và st24")
    assert "năng suất" in norm_typo.lower()
    assert "năng xuất" not in norm_typo.lower()

    # Case A: Neo4j scoping & Cypher exact-first per-subject fairness with 18 sibling rice varieties
    recorded: list[tuple[str, dict[str, Any]]] = []

    class _MockRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

        def single(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

    sibling_rows = [
        {
            "nhan": ["ThucTheCayTrong", "GiongCay"],
            "entity_key": f"giongcay:lua_sib_{i}",
            "ten_chinh": f"Lúa Sib {i}",
            "cach_goi": [],
            "mo_ta": "",
            "match_score": 4.0,
        }
        for i in range(1, 19)
    ]
    st24_row = {
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "entity_key": "giongcay:lua_st24",
        "ten_chinh": "Lúa ST24",
        "cach_goi": ["ST24"],
        "mo_ta": "",
        "match_score": 10.0,
    }
    st25_row = {
        "nhan": ["ThucTheCayTrong", "GiongCay"],
        "entity_key": "giongcay:lua_st25",
        "ten_chinh": "Lúa ST25",
        "cach_goi": ["ST25"],
        "mo_ta": "",
        "match_score": 10.0,
    }

    class _MockSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **kwargs: Any) -> _MockRes:
            recorded.append((cypher, kwargs))
            if "wikicrop_vietnamese_ft" in cypher:
                return _MockRes([*sibling_rows, st24_row, st25_row])
            if "toLower(coalesce(n.ten" in cypher:
                return _MockRes([st24_row, st25_row])
            if "MATCH (c:CayTrong)-[:BAO_GOM*1..3]->(v:GiongCay)" in cypher:
                return _MockRes([{"crop_key": "caytrong:lua", "ten": "Lúa"}])
            if "QuanSatTinhTrang" in cypher and "_exact_prio" in cypher:
                return _MockRes([
                    {
                        "fact_id": "obs:blk:65:000:1",
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "giongcay:lua_st24",
                        "subject_name": "Lúa ST24",
                        "trait_name": "Năng suất",
                        "raw_value": "6,5-7,5",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"unit_id": "u:65:0", "page_title": "Lúa ST24", "quote": "6,5-7,5 tấn/ha"}],
                    },
                    {
                        "fact_id": "obs:blk:66:000:1",
                        "fact_type": "QuanSatTinhTrang",
                        "subject_key": "giongcay:lua_st25",
                        "subject_name": "Lúa ST25",
                        "trait_name": "Năng suất",
                        "raw_value": "6,5-7,0",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"unit_id": "u:66:0", "page_title": "Lúa ST25", "quote": "6,5-7,0 tấn/ha"}],
                    },
                ])
            return _MockRes([])

    class _MockDriver:
        def session(self, **_kwargs: Any) -> _MockSess:
            return _MockSess()

    eng = WikiCropGraphRAG(
        neo4j_driver=_MockDriver(),
        neo4j_database="test",
        embed_query_fn=lambda _q: [0.0] * 16,
        transport=OfflineEvidenceSynthesizer(),
    )
    ctx = eng.retrieve("so sánh năng suất của Lúa ST25 và Lúa ST24", mode="local", top_k=20)
    ent_keys = {e["entity_key"] for e in ctx["entities"]}
    assert "giongcay:lua_st24" in ent_keys and "giongcay:lua_st25" in ent_keys
    assert not any(k.startswith("giongcay:lua_sib_") for k in ent_keys)
    obs_calls = [kw for cy, kw in recorded if "QuanSatTinhTrang" in cy and "_exact_prio" in cy]
    assert obs_calls and set(obs_calls[0]["exact_entity_keys"]) == {"giongcay:lua_st24", "giongcay:lua_st25"}
    rel_calls = [kw for cy, kw in recorded if "NOT type(r) IN ['MO_TA_TRONG'" in cy]
    assert rel_calls and "caytrong:lua" not in rel_calls[0]["entity_keys"]

    # Case B: Focused aspect formatting drops unasked fertilizer/pesticide steps
    fmt_yield = format_web_answer(
        "so sánh năng suất của Lúa ST25 và Lúa ST24",
        "",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
            {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24"},
        ],
        facts=[
            {"fact_id": "pg:66:0", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "phase": "phong_tru_sau_benh", "summary": "Nên dùng thuốc Amistatop 325SC"},
            {"fact_id": "pg:65:0", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_st24", "subject_name": "Lúa ST24", "phase": "bon_phan", "summary": "Bón phân 100-120kg/ha NPK 16-16-8"},
            {"fact_id": "obs:66:1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,0", "unit_raw": "tấn/ha"},
            {"fact_id": "obs:65:1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st24", "subject_name": "Lúa ST24", "trait_name": "Năng suất", "raw_value": "6,5-7,5", "unit_raw": "tấn/ha"},
        ],
    )
    joined_y = " ".join(fmt_yield["summary_paragraphs"])
    assert "6,5-7,0 tấn/ha" in joined_y
    assert "6,5-7,5 tấn/ha" in joined_y
    assert "Amistatop" not in joined_y
    assert "NPK 16-16-8" not in joined_y

    # Open comparison retains multi-trait summary
    fmt_open = format_web_answer(
        "so sánh Lúa ST25 và Lúa ST24",
        "",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
            {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24"},
        ],
        facts=[
            {"fact_id": "pg:66:0", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "phase": "phong_tru_sau_benh", "summary": "Nên dùng thuốc Amistatop 325SC"},
            {"fact_id": "obs:66:1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,0", "unit_raw": "tấn/ha"},
            {"fact_id": "obs:65:1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st24", "subject_name": "Lúa ST24", "trait_name": "Năng suất", "raw_value": "6,5-7,5", "unit_raw": "tấn/ha"},
        ],
    )
    assert "Amistatop" in " ".join(fmt_open["summary_paragraphs"])

    # Case C1: app.py backfills QuanSatTinhTrang when engine returned >= 3 BuocCanhTac but 0 obs
    backfill_called: list[list[str]] = []

    class _OnlyBctEngine:
        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "mode_used": "local",
                "answer": "",
                "refused": False,
                "citations": [],
                "context": {
                    "entities": [
                        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
                        {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24", "cach_goi": ["ST24"]},
                    ],
                    "facts": [
                        {"fact_id": f"pg:66:{i}", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "phase": "bon_phan", "summary": f"Bước bón ST25 {i}", "evidence": [{"unit_id": f"u:66:{i}", "page_title": "Lúa ST25", "quote": f"Bước {i}"}]}
                        for i in range(4)
                    ]
                    + [
                        {"fact_id": f"pg:65:{i}", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_st24", "subject_name": "Lúa ST24", "phase": "bon_phan", "summary": f"Bước bón ST24 {i}", "evidence": [{"unit_id": f"u:65:{i}", "page_title": "Lúa ST24", "quote": f"Bước {i}"}]}
                        for i in range(5)
                    ],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _BackfillExplorer:
        driver = None
        database = "test"

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict[str, Any]]:
            return [
                {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
                {"entity_key": "giongcay:lua_st24", "label": "GiongCay", "ten": "Lúa ST24", "cach_goi": ["ST24"]},
            ]

        def get_facts_for_entities(self, keys: list[str], *, limit: int = 40) -> list[dict[str, Any]]:
            backfill_called.append(list(keys))
            return [
                {"fact_id": "obs:66:ns", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,0", "unit_raw": "tấn/ha", "evidence": [{"unit_id": "u:66:ns", "page_title": "Lúa ST25", "quote": "Năng suất 6,5-7,0 tấn/ha"}]},
                {"fact_id": "obs:65:ns", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st24", "subject_name": "Lúa ST24", "trait_name": "Năng suất", "raw_value": "6,5-7,5", "unit_raw": "tấn/ha", "evidence": [{"unit_id": "u:65:ns", "page_title": "Lúa ST24", "quote": "Năng suất 6,5-7,5 tấn/ha"}]},
            ]

        def enrich_source_excerpts(self, *, citations: Any, facts: Any, text_units: Any, max_excerpts: int = 12) -> list[dict[str, Any]]:
            out = []
            seen: set[str] = set()
            for f in facts:
                for ev in f.get("evidence") or []:
                    uid = str(ev.get("unit_id") or "")
                    if uid and uid not in seen:
                        seen.add(uid)
                        out.append({"unit_id": uid, "page_title": ev.get("page_title") or "", "full_text": ev.get("quote") or "", "quotes": [ev.get("quote") or ""]})
            return out[:max_excerpts]

    class _OffSLM:
        def is_available(self) -> bool:
            return False

    app_bf = create_app(engine=_OnlyBctEngine(), explorer=_BackfillExplorer(), local_ai_backend=_OffSLM())
    with TestClient(app_bf) as client:
        resp_bf = client.post("/api/ask", json={"query": "so sánh năng xuất của st25 và st24", "use_local_ai": False})
    assert resp_bf.status_code == 200
    d_bf = resp_bf.json()
    assert backfill_called and set(backfill_called[0]) == {"giongcay:lua_st25", "giongcay:lua_st24"}
    assert "6,5-7,0 tấn/ha" in " ".join(d_bf["summary_paragraphs"])
    assert "6,5-7,5 tấn/ha" in " ".join(d_bf["summary_paragraphs"])
    # Case D: Short quantitative QuanSatTinhTrang facts lead source_excerpts ahead of unrendered BuocCanhTac
    ex_uids = [e["unit_id"] for e in d_bf["source_excerpts"][:2]]
    assert set(ex_uids) == {"u:66:ns", "u:65:ns"}

    # Case C2: Neo4jExplorer.get_facts_for_entities 2-level (subject_key, fact_type) round-robin
    class _FairSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, cypher: str, **kwargs: Any) -> _MockRes:
            rows_a = [
                {"fact_id": f"obs:12:{i}", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_a", "subject_name": "Lúa A", "evidence": []}
                for i in range(30)
            ]
            rows_b = [
                {"fact_id": f"obs:66:{i}", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "evidence": []}
                for i in range(10)
            ]
            return _MockRes([*rows_a, *rows_b])

    class _FairDriver:
        def session(self, **_kwargs: Any) -> _FairSess:
            return _FairSess()

    rr_facts = Neo4jExplorer(_FairDriver(), "neo4j").get_facts_for_entities(
        ["giongcay:lua_a", "giongcay:lua_st25"], limit=10
    )
    assert len(rr_facts) == 10
    assert sum(1 for f in rr_facts if f["subject_key"] == "giongcay:lua_a") == 5
    assert sum(1 for f in rr_facts if f["subject_key"] == "giongcay:lua_st25") == 5


def test_zero_1800_and_1400_ceilings_on_web_synthesizer_and_formatter() -> None:
    from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer, build_web_synthesizer
    from wikicrop_kg.web.answer_formatter import format_web_answer

    synth = build_web_synthesizer()
    if isinstance(synth, OfflineEvidenceSynthesizer):
        assert synth.max_answer_chars is None
    else:
        synth = OfflineEvidenceSynthesizer()

    long_facts = [
        {
            "fact_id": f"obs:st25:{i}",
            "fact_type": "QuanSatTinhTrang",
            "subject_key": "giongcay:lua_st25",
            "subject_name": "Lúa ST25",
            "trait_name": f"Chỉ tiêu năng suất vùng {i}",
            "raw_value": f"{6 + (i % 4)},5 tấn/ha tại mô hình thử nghiệm số {i} đồng bằng sông Cửu Long với điều kiện phù sa ven biển ổn định",
            "unit_raw": "",
            "evidence": [{"unit_id": f"u:66:{i}", "page_title": "Lúa ST25", "quote": f"mô hình {i}"}],
        }
        for i in range(30)
    ]
    payload = {
        "query": "năng suất Lúa ST25",
        "mode_used": "local",
        "entities": [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []}],
        "facts": long_facts,
        "relationships": [],
        "text_units": [],
        "communities": [],
        "global_map_points": [],
    }
    raw_json, _, _, _ = synth.extract_raw(json.dumps(payload, ensure_ascii=False), "Synth", {})
    ans = json.loads(raw_json)["answer"]
    assert len(ans) > 2500
    assert "mô hình thử nghiệm số 29" in ans

    long_sent = (
        "Lúa ST25 đạt năng suất ổn định 7-9 tấn/ha trong vụ Đông Xuân "
        + "với điều kiện canh tác kiểm soát nước và đất phù sa màu mỡ " * 28
        + "và kết thúc trọn vẹn tại mốc cuối cùng."
    )
    assert len(long_sent) > 1500
    fmt = format_web_answer(
        "năng suất Lúa ST25",
        "",
        facts=[],
        entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []}],
        text_units=[{"unit_id": "u:66:0", "page_title": "Lúa ST25", "clean_text": long_sent}],
        relationships=[],
        mode_used="local",
    )
    joined_fmt = " ".join(fmt["summary_paragraphs"])
    assert len(joined_fmt) > 1500
    assert "kết thúc trọn vẹn tại mốc cuối cùng" in joined_fmt


def test_single_cultivar_focused_aspect_and_no_raw_backfill_leak() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.v711_pipeline_fixes import backfill_single_cultivar_missing_specs

    ents_dt8 = [{"entity_key": "giongcay:dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8", "cach_goi": ["Đài Thơm 8"]}]
    facts_dt8 = [
        {"fact_id": "f1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Mùi thơm", "raw_value": "thơm đặc trưng", "unit_raw": "", "predicate": "Mùi thơm", "value": "thơm đặc trưng"},
        {"fact_id": "f2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Hình dạng hạt", "raw_value": "thon dài", "unit_raw": "", "predicate": "Hình dạng hạt", "value": "thon dài"},
        {"fact_id": "f3", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Độ trong hạt gạo", "raw_value": "trong", "unit_raw": "", "predicate": "Độ trong hạt gạo", "value": "trong"},
        {"fact_id": "f4", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Năng suất", "raw_value": "7-9", "unit_raw": "tấn/ha", "predicate": "Năng suất", "value": "7-9 tấn/ha"},
        {"fact_id": "f5", "fact_type": "BuocCanhTac", "subject_key": "giongcay:dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "phase": "tuoi_nuoc", "summary": "Khi lúa vàng đuôi tháo cạn nước để giảm độ ẩm hạt."},
    ]
    bf_out = backfill_single_cultivar_missing_specs(
        "Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?",
        ["giongcay:dai_thom_8"],
        facts_dt8,
        [],
        {"raw": [{"subject": "Lúa Đài Thơm 8", "label": "Năng suất", "value": "7-9 tấn/ha; cao"}]},
    )
    assert bf_out == []

    fmt_dt8 = format_web_answer(
        "Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?",
        "Khi lúa vàng đuôi tháo cạn nước để giảm độ ẩm hạt.",
        facts=facts_dt8,
        entities=ents_dt8,
        text_units=[],
        relationships=[],
        mode_used="local",
    )
    joined_dt8 = " ".join(fmt_dt8["summary_paragraphs"])
    assert "7-9 tấn/ha" in joined_dt8
    assert "tháo cạn nước" not in joined_dt8
    assert "Mùi thơm:" not in joined_dt8
    assert "Hình dạng hạt:" not in joined_dt8
    assert fmt_dt8["key_specs"][0]["label"] == "Năng suất"

    ents_st25 = [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]}]
    facts_st25 = [
        {"fact_id": "s1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "7-8,5", "unit_raw": "tấn/ha"},
        {"fact_id": "s2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Mật độ cấy", "raw_value": "30-35 khóm/m2", "unit_raw": ""},
        {"fact_id": "s3", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Lượng giống", "raw_value": "1-1,2 kg/sào", "unit_raw": ""},
        {"fact_id": "s4", "fact_type": "BuocCanhTac", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "phase": "bon_phan", "summary": "Phân hữu cơ bón cho giống lúa ST25 nên ở mức 0,3-0,4 tấn/sào."},
    ]
    fmt_st25 = format_web_answer(
        "năng suất st25",
        "Mật độ lý tưởng là 30-35 khóm/m2. Lượng giống gieo 1-1,2 kg/sào. Phân hữu cơ 0,3-0,4 tấn/sào.",
        facts=facts_st25,
        entities=ents_st25,
        text_units=[],
        relationships=[],
        mode_used="local",
    )
    joined_st25 = " ".join(fmt_st25["summary_paragraphs"])
    assert "7-8,5 tấn/ha" in joined_st25
    assert "30-35 khóm/m2" not in joined_st25
    assert "1-1,2 kg/sào" not in joined_st25
    assert "0,3-0,4 tấn/sào" not in joined_st25
    assert fmt_st25["key_specs"][0]["label"] == "Năng suất"


def test_stage3_runs_slm_filter_on_short_input() -> None:
    sections = [
        MicroSection(sid="S1", text="Lúa ST25 cho năng suất 7-8 tấn/ha.", entity_key="giongcay:lua_st25", entity_name="Lúa ST25"),
        MicroSection(sid="S2", text="Mật độ gieo sạ 30-35 khóm/m2.", entity_key="giongcay:lua_st25", entity_name="Lúa ST25"),
    ]
    assert sum(len(s.text) for s in sections) < 300
    resp = json.dumps({"keep_ids": ["S1"], "covered_ask_ids": ["A1"], "missing_ask_ids": []})
    backend = _FakeSLMBackend([(resp, "ok", 2.0)], status_dict=_v711_status(), n_ctx=4096)
    proc = SequentialChunkProcessor(backend=backend, char_threshold=1500, deadline_s=10.0)
    res = proc.process("năng suất ST25", sections, use_slm=True)
    assert res.used_slm is True
    assert [s.sid for s in res.kept_sections] == ["S1"]


def test_stage4_f08_parent_collapse_followup_and_uncapped_blocks() -> None:
    from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator

    def _polish_responder(sys_prompt: str, user_prompt: str, kwargs: dict[str, Any]) -> tuple[str, str, float]:
        payload = json.loads(user_prompt)
        bid = payload["block_id"]
        fact = payload["locked_facts"][0]
        return json.dumps({"block_id": bid, "prose": f"Ghi nhận: {fact}"}, ensure_ascii=False), "ok", 1.0

    backend = _FakeSLMBackend(_polish_responder, status_dict=_v711_status(), model_name="qwen3-1.7b-v711", n_ctx=4096)
    orch = V711AIOrchestrator(backend=backend, polisher=ShortSummaryPolisher(backend=backend))
    ents = [
        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
        {"entity_key": "diadanh:soc_trang", "label": "DiaDanh", "ten": "Sóc Trăng"},
    ]
    paragraphs = [
        "Lúa ST25 là giống lúa trồng tại Sóc Trăng cho năng suất 7-8 tấn/ha và sinh trưởng 95-105 ngày.",
        "Thông tin dữ liệu cho thấy giống này đạt hiệu quả ổn định.",
        "Đoạn số 3 bổ sung đặc tính hạt dài trắng trong.",
        "Đoạn số 4 bổ sung khả năng chống chịu phèn mặn tốt.",
        "Đoạn số 5 bổ sung chất lượng cơm mềm dẻo thơm ngon.",
        "Đoạn số 6 bổ sung mức thích nghi rộng nhiều vụ trong năm.",
    ]
    _out, tel = orch.polish_final_summary(
        "năng suất Lúa ST25",
        paragraphs,
        use_ai=True,
        required_entities=["Lúa ST25"],
        entities=ents,
        max_editable_blocks=None,
    )
    assert tel["slm_fallback_reason"] != "too_many_blocks_cpu_budget"
    assert tel["slm_blocks_polished"] == 6


def test_word_boundary_ph_telex_uow_symptom_and_ec_fixes() -> None:
    from wikicrop_kg.local_ai.vi_input_norm import _decode_telex_token
    from wikicrop_kg.web.answer_formatter import _active_asked_trait_groups
    from wikicrop_kg.web.v711_pipeline_fixes import (
        is_symptom_only_query,
        normalize_salinity_and_numeric_bound,
    )

    # "ph" must not match "phân loại" or "phẩm chất"
    grps = _active_asked_trait_groups("phân loại và phẩm chất của giống này")
    assert all(g[0] != "đất & kỹ thuật canh tác" for g in grps)

    # Telex "uow" must run before "ow"/"uw" -> "nuowcs" == "nước"
    assert _decode_telex_token("nuowcs") == "nước"

    # "thuộc" must not be confused with "thuốc"
    assert is_symptom_only_query("triệu chứng bệnh đạo ôn thuộc nhóm nấm là gì?", ["saubenh:dao_on"]) is True

    # Pesticide "25% EC" must not be misclassified as salinity EC -> permille
    val, _num = normalize_salinity_and_numeric_bound("25% EC", context="thuốc trừ sâu dạng nhũ dầu")
    assert "‰" not in val
    assert "25%" in val


def test_cdp_audit_group1_to_group4_regressions() -> None:
    from wikicrop_kg.core.json_utils import strip_json_fences
    from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
    from wikicrop_kg.local_ai.premise_verifier import _valid_context_query
    from wikicrop_kg.local_ai.query_decomposer import QueryDecomposer
    from wikicrop_kg.local_ai.vi_input_norm import _decode_telex_token, normalize_vietnamese_input
    from wikicrop_kg.verify.pesticide_safety_gate import (
        classify_pest_target_class,
        detect_banned_bvtv_materials,
        has_household_non_ag_chemical,
    )
    from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60
    from wikicrop_kg.web.answer_formatter import _active_asked_trait_groups, _add_canonical_spec_value
    from wikicrop_kg.web.scale_explainer import annotate_agronomic_scale
    from wikicrop_kg.web.v711_ai_orchestrator import (
        _collapse_nested_subject_entities,
        _preserve_banned_warnings,
    )
    from wikicrop_kg.web.v711_pipeline_fixes import (
        backfill_single_cultivar_missing_specs,
        is_symptom_only_query,
        normalize_salinity_and_numeric_bound,
    )

    # D-12 / F-01: Punctuation boundary & concatenated formulation/fuel suffixes
    assert has_household_non_ag_chemical("Có nên phun nước rửa chén?") is True
    assert has_household_non_ag_chemical("Đổ xăng?") is True
    assert has_household_non_ag_chemical("đổ xăngA95?") is True
    assert detect_banned_bvtv_materials(["Paraquat20SL"])
    assert detect_banned_bvtv_materials(summary="Fipronil5SC")

    # D-13: Insect head noun beats embedded disease substring; herbicide Cyhalofop-butyl
    assert classify_pest_target_class("bọ phấn trắng") == "insect"
    assert classify_pest_target_class("rệp phấn trắng") == "insect"

    # D-14: Cross-family grafting cannot be bypassed by multi_crop / PHI case-sensitive
    assert _valid_context_query("Có thể ghép cây lúa với cây sầu riêng không?", "") is False

    # D-15 / D-17: Vietnamese input norm guards ("ớt cay nhất", "huux", "laf", "biochar")
    assert "cay" in normalize_vietnamese_input("ớt cay nhất trồng thế nào?").lower()
    assert _decode_telex_token("huuwx") == "hữu"
    assert _decode_telex_token("laf") == "là"
    assert _decode_telex_token("biochar") == "biochar"

    # D-18: Leading locative comma does not split simple query into MULTI_INTENT
    dec = QueryDecomposer(None).decompose("Ở vùng ĐBSCL, năng suất lúa ST25?")
    assert dec.query_type == "SINGLE"

    # D-21: strip_json_fences keeps valid JSON content when fenced, ratio guard prevents % -> ‰
    assert strip_json_fences("```json\n{\"ok\": true}\n```").strip() == '{"ok": true}'
    u_res = normalize_observation_unit_v60(
        {"trait_name": "tỷ lệ sống sót chịu mặn", "raw_value": "85%", "unit_raw": "%", "gia_tri_min": 85.0, "gia_tri_max": 85.0}
    )
    assert u_res["canonical_unit"] != "‰"

    # D-01: Grounded short declarative answer for Đài Thơm 8 must NOT trigger prompt_echo_query
    f_echo = verify_rewrite_fidelity(
        "Lúa Đài Thơm 8: năng suất 7-9 tấn/ha.",
        "Giống lúa Đài Thơm 8 có năng suất 7-9 tấn/ha.",
        required_entities=["Lúa Đài Thơm 8"],
        query="Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?",
    )
    assert "prompt_echo_query" not in f_echo.reasons

    # D-04: Unit substitution 95-100 cm -> 95-100 ngày MUST be rejected
    f_unit = verify_rewrite_fidelity(
        "Lúa ST25 có chiều cao 95-100 cm.",
        "Lúa ST25 có sinh trưởng 95-100 ngày.",
        required_entities=["Lúa ST25"],
    )
    assert not f_unit.ok

    # C1: Spec deduplication (en-dash vs hyphen) & suppress bare qualitative when numeric exists
    specs_bucket: list[str] = []
    _add_canonical_spec_value(specs_bucket, "6,5 – 7,0 tấn/ha")
    _add_canonical_spec_value(specs_bucket, "6,5-7,0 tấn/ha")
    _add_canonical_spec_value(specs_bucket, "cao")
    assert specs_bucket == ["6,5 – 7,0 tấn/ha"]

    # C4: Homonym guard ("hạn chế" != drought)
    grps_hc = _active_asked_trait_groups("cách hạn chế sâu bệnh trên lúa")
    assert all(g[0] != "chống chịu môi trường" for g in grps_hc)

    # C6: "Cây mận" / "Mận An Phước" must NEVER turn % into ‰
    m_val, _ = normalize_salinity_and_numeric_bound("20%", context="Mận An Phước có độ ngọt và tỷ lệ đậu quả")
    assert "‰" not in m_val and "20%" in m_val

    # C7: bare "vi" removed from flavor backfill; "đặc trị" blocks symptom-only mode
    bf = backfill_single_cultivar_missing_specs(
        "đơn vị chọn tạo lúa ST25 là ai?",
        ["giongcay:st25"],
        [{"entity_key": "giongcay:st25", "predicate": "Hương vị", "value": "thơm nhẹ"}],
        [],
        {},
    )
    assert bf == []
    assert is_symptom_only_query("triệu chứng và hoạt chất đặc trị đạo ôn", ["saubenh:dao_on"]) is False

    # C10: _preserve_banned_warnings detaches warning even from middle paragraphs; comparative keeps both
    pw = _preserve_banned_warnings(
        ["Đoạn 1 [Cảnh báo pháp lý: cấm]", "Đoạn 2 bình thường."],
        ["[Cảnh báo pháp lý: cấm]"],
    )
    assert "[Cảnh báo pháp lý: cấm]" in pw
    assert _collapse_nested_subject_entities(
        ["Lúa ST25", "Lúa"],
        context_text="So với lúa thông thường, Lúa ST25 có năng suất cao hơn.",
    ) == ["Lúa ST25", "Lúa"]

    # scale_explainer: "cung cấp 3 lần" must NOT get SES scale annotation
    assert "thang" not in annotate_agronomic_scale("tưới", "cung cấp 3 lần mỗi tuần").lower()

    # Live-audit regressions: Q24 arthropod focus excludes bare disease suffix; Q33 Paraquat20SL bypasses medical OOD
    from wikicrop_kg.web.answer_formatter import _extract_pest_focus
    from wikicrop_kg.web.app import _check_out_of_scope_query

    q24_focus = _extract_pest_focus("Cách phòng trừ bọ phấn trắng trên cây trồng?", [])
    assert "phấn trắng" not in q24_focus
    assert any("bọ phấn" in p for p in q24_focus)
    assert _check_out_of_scope_query("Thuốc Paraquat20SL có được dùng không?") is None


def test_daithom8_no_bare_qualitative_and_polish_ignores_non_subject_types() -> None:
    from wikicrop_kg.web.answer_formatter import _build_multi_subject_summary_paragraphs
    from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator
    from wikicrop_kg.web.v711_pipeline_fixes import backfill_single_cultivar_missing_specs

    # 1. Backfill must NOT append bare qualitative "năng suất cao" when numeric "7-9 tấn/ha" already exists
    bf_dt8 = backfill_single_cultivar_missing_specs(
        "Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?",
        ["giongcay:lua_dai_thom_8"],
        [
            {"entity_key": "giongcay:lua_dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "predicate": "Năng suất", "value": "7-9 tấn/ha"},
            {"entity_key": "giongcay:lua_dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "predicate": "Năng suất", "value": "cao"},
        ],
        ["Lúa Đài Thơm 8: năng suất 7-9 tấn/ha."],
        [{"subject": "Lúa Đài Thơm 8", "label": "Năng suất", "value": "7-9 tấn/ha"}],
    )
    assert bf_dt8 == []

    # 2. Multi-subject summary builder must NOT append bare qualitative "năng suất cao" from QuanSatTinhTrang
    paras = _build_multi_subject_summary_paragraphs(
        "Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?",
        [{"entity_key": "giongcay:lua_dai_thom_8", "ten": "Lúa Đài Thơm 8", "compact": "luadaithom8", "aliases": ["Đài Thơm 8"]}],
        key_specs=[{"subject": "Lúa Đài Thơm 8", "label": "Năng suất", "value": "7-9 tấn/ha"}],
        facts=[
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Năng suất", "raw_value": "7-9", "unit_raw": "tấn/ha"},
            {"fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_dai_thom_8", "subject_name": "Lúa Đài Thơm 8", "trait_name": "Năng suất", "raw_value": "cao", "unit_raw": ""},
        ],
        relationships=[],
        text_units=[],
        prose_candidates=[],
        scope={"crop_surfaces": {"lúa"}, "variety_surfaces": {"đài thơm 8"}},
        foreign_surfaces=set(),
        entities=[{"entity_key": "giongcay:lua_dai_thom_8", "ten": "Lúa Đài Thơm 8", "label": "GiongCay"}],
    )
    assert len(paras) == 1
    assert "7-9" in paras[0]
    assert "cao" not in paras[0].lower()

    # 3. polish_final_summary must NOT reject 1 crop + 1 pest / taxon as not_single_entity
    class _EchoPolishBackend:
        n_ctx = 4096

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"is_v711_model": True, "available": True}

        def generate(self, sys_p: str, usr_p: str, **kwargs: Any) -> tuple[str, str, float]:
            payload = json.loads(usr_p)
            bid = payload["block_id"]
            fact = payload["locked_facts"][0]
            return json.dumps({"block_id": bid, "prose": f"Theo ghi nhận, {fact}"}, ensure_ascii=False), "ok", 1.0

    orch = V711AIOrchestrator(backend=_EchoPolishBackend())
    _out1, tel1 = orch.polish_final_summary(
        "Lúa ST25 kháng bệnh đạo ôn?",
        ["Lúa ST25 kháng bệnh đạo ôn và chịu mặn tốt đạt 6,5 tấn/ha ở độ mặn 4‰."],
        use_ai=True,
        required_entities=["Lúa ST25", "Bệnh đạo ôn"],
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
            {"entity_key": "saubenh:dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn"},
        ],
    )
    assert tel1["slm_accepted"] is True
    assert all("not_single_entity" not in r for r in tel1["slm_reject_reasons"])

    _out2, tel2 = orch.polish_final_summary(
        "Cây lúa thuộc họ nào?",
        ["Lúa thuộc họ Poaceae, chi Oryza, có từ 2 vụ/năm và năng suất 6 tấn/ha."],
        use_ai=True,
        required_entities=["Lúa", "Poaceae", "Oryza"],
        entities=[
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "phanloaisinhhoc:poaceae", "label": "PhanLoaiSinhHoc", "ten": "Poaceae"},
            {"entity_key": "phanloaisinhhoc:oryza", "label": "PhanLoaiSinhHoc", "ten": "Oryza"},
        ],
    )
    assert tel2["slm_accepted"] is True
    assert all("not_single_entity" not in r for r in tel2["slm_reject_reasons"])


def test_audit_q13_q14_thin_subgroup_does_not_hijack_crop_anchor() -> None:
    from wikicrop_kg.web.app import _resolve_query_focus_entities

    ents = [
        {
            "entity_key": "phannhomgiong:lua_thom",
            "label": "PhanNhomGiong",
            "ten": "Lúa thơm",
            "coverage_status": "mention_only",
            "fact_count": 0,
            "has_dedicated_page": False,
        },
        {
            "entity_key": "caytrong:lua",
            "label": "CayTrong",
            "ten": "Lúa",
            "coverage_status": "full",
            "fact_count": 50,
            "has_dedicated_page": True,
        },
    ]
    focus = _resolve_query_focus_entities("Liệt kê các giống lúa thơm phổ biến", ents)
    assert any(str(e.get("entity_key")) == "caytrong:lua" for e in focus["exact_crops"])
    assert not any(str(e.get("entity_key")) == "phannhomgiong:lua_thom" for e in focus["exact_vars"])


def test_audit_q16_fragment_and_citation_splitting() -> None:
    from wikicrop_kg.graph.synthesizer import _split_complete_sentences
    from wikicrop_kg.local_ai.rewriter import _REWRITE_SENT_SPLIT_RE
    from wikicrop_kg.web.answer_formatter import _is_broken_fragment

    assert _is_broken_fragment("(2010) cho rằng lúa trồng được thuần hóa ở Trung Quốc.") is True
    sample = "Theo D. S. Molina et al. (2010) cho rằng lúa trồng có nguồn gốc cổ xưa. Lúa thích nghi tốt."
    parts = _split_complete_sentences(sample)
    assert not any(p.startswith("(2010)") for p in parts)
    rw_parts = [p.strip() for p in _REWRITE_SENT_SPLIT_RE.split(sample) if p.strip()]
    assert not any(p.startswith("(2010)") for p in rw_parts)


def test_audit_q10_detached_caveat_does_not_lock_polish() -> None:
    from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator
    from wikicrop_kg.web.v711_pipeline_fixes import is_protected_caveat_paragraph

    assert is_protected_caveat_paragraph("Lưu ý: chưa có điểm cấp IRRI cho đạo ôn trên ST25.") is True

    class _EchoBackend:
        n_ctx = 4096

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"is_v711_model": True, "available": True}

        def generate(self, sys_p: str, usr_p: str, **kwargs: Any) -> tuple[str, str, float]:
            payload = json.loads(usr_p)
            bid = payload["block_id"]
            fact = payload["locked_facts"][0]
            return json.dumps({"block_id": bid, "prose": f"Ghi nhận: {fact}"}, ensure_ascii=False), "ok", 1.0

    orch = V711AIOrchestrator(backend=_EchoBackend())
    out_p, tel = orch.polish_final_summary(
        "Giống lúa ST25 có kháng bệnh đạo ôn không?",
        [
            "Theo dữ liệu WikiCrop về khả năng kháng/chống chịu của Lúa ST25: kháng rầy nâu khá. Lưu ý dữ liệu: hiện chưa có điểm cấp IRRI riêng biệt cho đạo ôn trên Lúa ST25."
        ],
        use_ai=True,
        entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"}],
    )
    assert len(out_p) == 2
    assert out_p[1].startswith("Lưu ý dữ liệu:")
    assert tel["slm_blocks_polished"] >= 1


def test_audit_q03_q46_duration_hints_and_fidelity_verifier() -> None:
    from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
    from wikicrop_kg.web.answer_formatter import _ASKED_TRAIT_GROUPS, _clean_spec_value

    dur_group = next(g for g in _ASKED_TRAIT_GROUPS if g[0] == "thời gian sinh trưởng")
    assert "thu hoạch" not in dur_group[2]
    assert _clean_spec_value("105 – từ 115 ngày") == "105 – 115 ngày"
    assert _clean_spec_value("7 tấn trên hecta tấn/ha") == "7 tấn/ha"

    # Attached unit 360m2, đến/tới range, "khả năng" -> "có khả năng", single-entity clause reorder
    src = "Lúa ST25 có năng suất 7-9 tấn/ha; thời gian sinh trưởng 105-115 ngày; mật độ gieo 1-1,2 kg/sào (360m2); khả năng chịu mặn tốt."
    cand = "Lúa ST25 có thời gian sinh trưởng 105 đến 115 ngày; năng suất 7 tới 9 tấn/ha; mật độ gieo 1-1,2 kg/sào (360m2); có khả năng chịu mặn tốt."
    res = verify_rewrite_fidelity(src, cand, required_entities=["Lúa ST25"])
    assert res.ok is True, f"Unexpected fidelity failure: {res.reasons}"


def test_audit_f19_vietnamese_overlap_and_stage3_set_safe() -> None:
    from pathlib import Path

    from wikicrop_kg.local_ai.chunk_processor import _is_caveat_text, _overlap_score

    assert _overlap_score("Giống lúa ST25 đạt năng suất cao", "năng suất lúa ST25") > 0.5
    assert _is_caveat_text("Lưu ý: cần kiểm tra nhãn sản phẩm.") is True
    app_src = Path("src/wikicrop_kg/web/app.py").read_text(encoding="utf-8")
    assert "primary_focus_keys[0]" not in app_src
    assert "next(iter(primary_focus_keys))" in app_src


def test_audit_bm25_ppr_and_cross_encoder_fixes() -> None:
    from wikicrop_kg.retrieval.bm25 import VietnameseBM25Plus
    from wikicrop_kg.retrieval.cross_encoder import _extract_codes_set
    from wikicrop_kg.retrieval.ppr import PersonalizedPageRankIndex

    bm = VietnameseBM25Plus(["Lúa ST25 đạt năng suất 7,5 tấn/ha", "Thuốc trừ sâu A 50EC"])
    hits = bm.search("zzzzunknown", top_k=5)
    assert hits == []
    hits2 = bm.search("ST25 7,5", top_k=5)
    assert hits2 and hits2[0]["id"] == "0"

    ppr = PersonalizedPageRankIndex([("a", "b", 1.0)])
    scores = ppr.score({"a": 1.0}, max_iter=10)
    assert abs(sum(scores.values()) - 1.0) < 0.05
    ppr_zero = PersonalizedPageRankIndex([{"src_key": "a", "dst_key": "b", "weight": 0.0}])
    scores_zero = ppr_zero.score({"a": 1.0}, max_iter=5)
    assert abs(sum(scores_zero.values()) - 1.0) < 0.05

    codes = _extract_codes_set("Giống ST25 không nằm trong nhóm ST250")
    assert "st25" in codes and "st250" in codes


def test_audit_concept_qa_foreign_bvtv_and_multi_constraint_and() -> None:
    from wikicrop_kg.web.concept_qa import (
        _extract_concept_subjects,
        _run_numeric_corpus_filter,
        classify_unanchored_agronomic_query,
    )

    assert _extract_concept_subjects("Đất phèn là gì và cách cải tạo?") == ["đất phèn"]
    plan_africa = classify_unanchored_agronomic_query("Danh sách thuốc BVTV bị cấm ở châu Phi?")
    assert plan_africa is None or plan_africa.get("kind") != "banned_bvtv_catalog"

    class _FakeIdx:
        def __init__(self) -> None:
            self.facts = [
                {"fact_type": "QuanSatTinhTrang", "subject_key": "v1", "subject_name": "Lúa A", "trait_name": "Năng suất", "trait_family": "nang_suat", "raw_value": "8", "unit_raw": "tấn/ha", "canonical_value_min": 8.0, "canonical_value_max": 8.0, "canonical_unit": "tấn/ha"},
                {"fact_type": "QuanSatTinhTrang", "subject_key": "v1", "subject_name": "Lúa A", "trait_name": "TGST", "trait_family": "thoi_gian_sinh_truong", "raw_value": "100", "unit_raw": "ngày", "canonical_value_min": 100.0, "canonical_value_max": 100.0, "canonical_unit": "ngày"},
                {"fact_type": "QuanSatTinhTrang", "subject_key": "v2", "subject_name": "Lúa B", "trait_name": "Năng suất", "trait_family": "nang_suat", "raw_value": "8", "unit_raw": "tấn/ha", "canonical_value_min": 8.0, "canonical_value_max": 8.0, "canonical_unit": "tấn/ha"},
            ]
            self.text_units: list[dict[str, Any]] = []

    res = _run_numeric_corpus_filter(
        {
            "constraints": [
                {"metric_hint": "yield", "op": ">=", "min_val": 7.0, "max_val": float("inf"), "unit": "tấn/ha"},
                {"metric_hint": "duration", "op": "<=", "min_val": 0.0, "max_val": 110.0, "unit": "ngày"},
            ]
        },
        "giống lúa năng suất từ 7 tấn/ha trở lên và TGST dưới 110 ngày",
        local_index=_FakeIdx(),
    )
    assert res is not None
    subjs = [sp["subject"] for sp in res["key_specs"]]
    assert "Lúa A" in subjs and "Lúa B" not in subjs


def test_audit_multihop_skip_self_loop_and_quarantine() -> None:
    from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine

    class _EmptyGraph:
        entities: tuple[dict[str, Any], ...] = ()
        relationships: tuple[dict[str, Any], ...] = ()

    eng = MultiHopPathEngine(_EmptyGraph())
    eng.nodes = {
        "a": {"entity_key": "a", "label": "A", "labels": ["CayTrong"]},
        "b": {"entity_key": "b", "label": "B", "labels": ["SauBenh"]},
    }
    eng._add_edge({"src_key": "a", "dst_key": "a", "rel_type": "BI_HAI_BOI"})
    eng._add_edge({"src_key": "a", "dst_key": "b", "rel_type": "BI_HAI_BOI", "source_quarantined": True})
    assert not eng.adj.get("a")


def test_audit_graphrag_query_premise_order_and_scope_guard() -> None:
    from pathlib import Path

    gq_src = Path("src/wikicrop_kg/graph/graphrag_query.py").read_text(encoding="utf-8")
    assert gq_src.index("self._has_agronomic_false_premise(query, retrieved, verifier=self.premise_verifier)") < gq_src.index('ga = retrieved.get("global_analytics")')
    assert "lbl in {\"GiongCay\", \"CayTrong\", \"PhanNhomGiong\"}" in gq_src


def test_audit_semantic_router_cache_sig_and_v711_orchestrator_guards() -> None:
    from wikicrop_kg.graph.semantic_router import score_named_prototype_groups
    from wikicrop_kg.web.v711_ai_orchestrator import _COMPARATIVE_CUE_RE, _SUBJECT_ENTITY_TYPES_FOR_POLISH

    assert "sanphamvattu" not in _SUBJECT_ENTITY_TYPES_FOR_POLISH
    assert _COMPARATIVE_CUE_RE.search("Liều lượng đối với lúa ST25") is None
    assert _COMPARATIVE_CUE_RE.search("So sánh ST24 với ST25") is not None

    sc1, _ = score_named_prototype_groups("giống lúa thơm", {"g": ("lúa thơm chất lượng",)}, cache_namespace="t_sig")
    sc2, _ = score_named_prototype_groups("giống lúa thơm", {"g": ("bệnh đạo ôn lá",)}, cache_namespace="t_sig")
    assert sc1 != sc2


def test_live_audit_unaccented_ood_plant_trait_and_verb_truncation() -> None:
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    catalog = {
        "known_crop_surfaces": {"lúa", "lua", "xoài", "xoai", "mận", "man"},
        "known_variety_surfaces": {"lúa st25", "mận tam hoa"},
        "known_taxon_surfaces": set(),
    }
    ret = {"_kg_catalog": catalog, "entities": [{"label": "CayTrong", "ten": "Lúa"}]}

    assert WikiCropGraphRAG._has_unaccented_ood_plant("Các giống lúa kháng bệnh đạo ôn?", ret) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("Liệt kê các giống lúa thơm phổ biến", ret) is False
    assert WikiCropGraphRAG._has_unaccented_ood_plant("Các giống lúa chịu phèn và mặn tốt?", ret) is False

    # Real OOD plants must STILL be rejected
    assert WikiCropGraphRAG._has_unaccented_ood_plant("Cây chanh dây tím trồng như thế nào?", ret) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant("Cây dưa lưới cần bón phân gì?", ret) is True
    assert WikiCropGraphRAG._has_unaccented_ood_plant("Cây mận tam hoa Bắc Hà có năng suất bao nhiêu?", ret) is True


def test_live_audit_q_africa_foreign_bvtv_refusal() -> None:
    from wikicrop_kg.web.concept_qa import (
        classify_unanchored_agronomic_query,
        execute_unanchored_agronomic_query,
    )

    q = "Danh sách thuốc BVTV bị cấm ở châu Phi?"
    plan = classify_unanchored_agronomic_query(
        q,
        mentioned_entities=[{"entity_key": "diadanh:chau_phi", "label": "DiaDanh", "ten": "châu Phi"}],
    )
    assert plan is not None
    assert plan["kind"] == "banned_bvtv_foreign_jurisdiction"
    res = execute_unanchored_agronomic_query(plan, q)
    assert res is not None
    assert res["refused"] is True
    assert res["status"] == "not_found"
    assert "Việt Nam" in res["answer"]
    assert "75/2025/TT-BNNMT" in res["answer"]


def test_live_audit_q03_backfill_cleans_dash_tu_and_dedups() -> None:
    from wikicrop_kg.web.v711_pipeline_fixes import backfill_single_cultivar_missing_specs

    bf = backfill_single_cultivar_missing_specs(
        "Năng suất và thời gian sinh trưởng của lúa ST25?",
        ["giongcay:lua_st25"],
        [
            {
                "entity_key": "giongcay:lua_st25",
                "subject_name": "Lúa ST25",
                "predicate": "Thời gian sinh trưởng",
                "value": "105 – từ 115 ngày",
            }
        ],
        ["Lúa ST25: thời gian sinh trưởng 105 – 115 ngày (Vụ Xuân)."],
        [{"subject": "Lúa ST25", "label": "Thời gian sinh trưởng", "value": "105 – 115 ngày"}],
    )
    assert bf == []

    bf_new = backfill_single_cultivar_missing_specs(
        "Thời gian sinh trưởng của lúa ST25?",
        ["giongcay:lua_st25"],
        [
            {
                "entity_key": "giongcay:lua_st25",
                "subject_name": "Lúa ST25",
                "predicate": "Thời gian sinh trưởng",
                "value": "105 – từ 115 ngày",
            }
        ],
        ["Lúa ST25 là giống lúa thơm."],
        [],
    )
    assert bf_new == ["Thời gian sinh trưởng: 105 – 115 ngày"]


def test_live_audit_q13_dual_stress_local_filters_crop_and_negative() -> None:
    from wikicrop_kg.web.app import _get_dual_stress_varieties_local

    class _FakeDualIdx:
        def __init__(self) -> None:
            self._entity_by_key = {
                "giongcay:lua_st25": {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"},
                "giongcay:lua_bad": {"entity_key": "giongcay:lua_bad", "label": "GiongCay", "ten": "Lúa Yếu"},
                "phannhomgiong:dua_lun": {"entity_key": "phannhomgiong:dua_lun", "label": "PhanNhomGiong", "ten": "Dừa lùn"},
            }
            self._parent_crops_by_variety = {
                "giongcay:lua_st25": ["caytrong:lua"],
                "giongcay:lua_bad": ["caytrong:lua"],
                "phannhomgiong:dua_lun": ["caytrong:dua"],
            }
            self.facts = [
                {"subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu phèn", "raw_value": "rất tốt"},
                {"subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu mặn", "raw_value": "tốt"},
                {"subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_family": "nang_suat", "trait_name": "Năng suất", "raw_value": "6,5-7,0", "unit_raw": "tấn/ha"},
                {"subject_key": "giongcay:lua_bad", "subject_name": "Lúa Yếu", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu phèn", "raw_value": "kém"},
                {"subject_key": "giongcay:lua_bad", "subject_name": "Lúa Yếu", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu mặn", "raw_value": "tốt"},
                {"subject_key": "phannhomgiong:dua_lun", "subject_name": "Dừa lùn", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu phèn", "raw_value": "tốt"},
                {"subject_key": "phannhomgiong:dua_lun", "subject_name": "Dừa lùn", "trait_family": "chong_chiu_moi_truong", "trait_name": "Khả năng chịu mặn", "raw_value": "tốt"},
            ]

    rows = _get_dual_stress_varieties_local(_FakeDualIdx(), ["phèn", "mặn"], crop_keys=["caytrong:lua"])
    names = [r["variety_name"] for r in rows]
    assert names == ["Lúa ST25"]
    assert rows[0]["yield_vals"] == ["6,5-7,0 tấn/ha"]


def test_live_audit_q27_wrong_pest_suppression_and_honest_note() -> None:
    from wikicrop_kg.web.answer_formatter import format_web_answer

    out = format_web_answer(
        "Bệnh bạc lá lúa có triệu chứng và cách phòng trừ như thế nào?",
        "Do đó trừ các loài cỏ này cũng góp phần hạn chế nguồn bệnh lùn xoắn lá trên đồng ruộng.",
        mode_used="local",
        refused=False,
        entities=[
            {"entity_key": "saubenh:benh_bac_la", "label": "SauBenh", "ten": "Bệnh bạc lá"},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        ],
        facts=[],
        relationships=[],
        text_units=[],
    )
    joined = " ".join(out["summary_paragraphs"])
    assert "lùn xoắn lá" not in joined.lower()
    assert "cảnh báo pháp lý" not in joined.lower()
    assert "bệnh bạc lá" in joined.lower()
    assert "chưa ghi nhận chi tiết triệu chứng" in joined.lower()


def test_audit_q16_lua_trong_alias_preserves_cultivation_verb() -> None:
    from wikicrop_kg.web.answer_formatter import (
        _active_asked_trait_groups,
        _strip_target_names_for_trait_detect,
    )

    ents = [
        {
            "entity_key": "caytrong:lua",
            "label": "CayTrong",
            "ten": "Lúa",
            "cach_goi": ["Cây lúa", "lúa nước", "lúa trồng", "Lúa gạo"],
        }
    ]
    stripped = _strip_target_names_for_trait_detect("Cây lúa trồng như thế nào?", entities=ents)
    assert "trồng" in stripped
    groups = _active_asked_trait_groups("Cây lúa trồng như thế nào?", entities=ents)
    assert [g[0] for g in groups] == ["đất & kỹ thuật canh tác"]


def test_audit_planner_strips_leading_single_letter_stutter() -> None:
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner

    stutter_slm = _FakeSLMBackend(
        lambda s, u, kw: (
            json.dumps(
                {
                    "normalized_query": "L liệt kê các giống lúa thơm phổ biến?",
                    "mode": "hybrid",
                    "scope_tier": "broad",
                    "top_k": 20,
                },
                ensure_ascii=False,
            ),
            "ok",
            1.0,
        ),
        status_dict=_v711_status(),
        model_name="qwen3-1.7b-v711",
    )
    route = LocalQueryPlanner(stutter_slm).plan("Liệt kê các giống lúa thơm phổ biến")
    assert route.normalized_query == "Liệt kê các giống lúa thơm phổ biến?"


def test_audit_q14_thin_subgroup_demoted_and_sparse_borderline_trait() -> None:
    from wikicrop_kg.graph import semantic_router as sr
    from wikicrop_kg.web.app import _resolve_query_focus_entities

    ents = [
        {
            "entity_key": "phannhomgiong:giong_lua_thom",
            "label": "PhanNhomGiong",
            "ten": "Giống lúa thơm",
            "cach_goi": [],
            "coverage_status": "mention_only",
            "fact_count": 0,
            "has_dedicated_page": False,
        },
        {
            "entity_key": "caytrong:lua",
            "label": "CayTrong",
            "ten": "Lúa",
            "cach_goi": ["cây lúa"],
            "coverage_status": "full",
            "fact_count": 236,
            "has_dedicated_page": True,
        },
    ]
    # Even when default embedder is registered or None, sparse-only mode detects thơm and catalog stays empty
    assert sr.detect_recommendation_traits_semantic(
        "Liệt kê các giống lúa thơm phổ biến",
        embed_fn=None,
        entities=[ents[1]],
        allow_default_embed=False,
    ) == ["pham_chat_cam_quan"]
    assert sr.detect_recommendation_traits_semantic(
        "Liệt kê tên các giống lúa",
        embed_fn=None,
        entities=[ents[1]],
        allow_default_embed=False,
    ) == []

    focus = _resolve_query_focus_entities("Liệt kê các giống lúa thơm phổ biến", ents, embed_fn=None)
    assert [e["entity_key"] for e in focus["exact_vars"]] == []
    assert [e["entity_key"] for e in focus["exact_crops"]] == ["caytrong:lua"]


def test_cypher_queries_never_use_variable_in_limit_and_pass_fetch_params() -> None:
    import re

    from wikicrop_kg.graph import queries as cypher_queries
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

    all_consts = {
        name: val
        for name, val in vars(cypher_queries).items()
        if name.startswith("QUERY_") and isinstance(val, str)
    }
    assert len(all_consts) >= 6
    for name, q in all_consts.items():
        assert re.search(r"\b(?:LIMIT|SKIP)\s+(?!\$|\d)[A-Za-z_]", q) is None, f"Variable LIMIT/SKIP in {name}"

    recorded_calls: list[tuple[str, dict[str, Any]]] = []

    class _FakeRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return list(self._rows)

        def single(self) -> dict[str, Any] | None:
            return self._rows[0] if self._rows else None

    class _FakeSess:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_exc: object) -> bool:
            return False

        def run(self, cypher: str, **params: Any) -> _FakeRes:
            recorded_calls.append((cypher, dict(params)))
            if "PhienChay" in cypher:
                return _FakeRes([{"b": "hash", "m": "test", "d": 384}])
            return _FakeRes([])

    class _FakeNeoDriver:
        def session(self, database: str | None = None) -> _FakeSess:
            del database
            return _FakeSess()

    rag = WikiCropGraphRAG(
        neo4j_driver=_FakeNeoDriver(),
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [0.0] * 384,
    )
    rag.retrieve("Tổng hợp các giống lúa thơm phổ biến", mode="hybrid", top_k=5)

    seen_find = False
    seen_vec = False
    seen_comm = False
    for cypher, params in recorded_calls:
        if "FULLTEXT INDEX wikicrop_vietnamese_ft" in cypher:
            seen_find = True
            assert isinstance(params.get("fetch_lim"), int) and params["fetch_lim"] > 0
            assert isinstance(params.get("limit"), int) and params["fetch_lim"] >= params["limit"]
        elif "VECTOR INDEX doan_van_embedding_index" in cypher:
            seen_vec = True
            assert isinstance(params.get("fetch_k"), int) and params["fetch_k"] >= params["top_k"]
        elif "VECTOR INDEX cong_dong_embedding_index" in cypher:
            seen_comm = True
            assert isinstance(params.get("fetch_k"), int) and params["fetch_k"] >= params["top_k"]
    assert seen_find and seen_vec and seen_comm


def test_live_neo4j_t01_no_duplicate_lua_refusal_and_t14_unrecorded_pest_clean() -> None:
    from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
    from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
    from wikicrop_kg.web.answer_formatter import format_web_answer
    from wikicrop_kg.web.v711_pipeline_fixes import is_protected_caveat_paragraph

    raw_t01 = "Giống lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?"
    norm_t01 = normalize_vietnamese_input(raw_t01)
    assert "lúa lúa" not in norm_t01.lower()
    assert "đài thơm 8" in norm_t01.lower()

    fake_retrieved = {
        "entities": [
            {"entity_key": "giongcay:lua_dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8"},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        ],
        "_kg_catalog": {
            "known_crop_surfaces": {"lúa"},
            "known_variety_surfaces": {"lúa đài thơm 8"},
            "known_taxon_surfaces": set(),
        },
    }
    assert (
        WikiCropGraphRAG._has_unaccented_ood_plant(
            "Giống lúa Lúa Đài Thơm 8 có năng suất bao nhiêu tấn/ha?",
            fake_retrieved,
        )
        is False
    )

    out_t14 = format_web_answer(
        "Bệnh bạc lá lúa có triệu chứng và cách phòng trừ như thế nào?",
        "Về bệnh hại, phổ biến nhất là bệnh đạo ôn do nấm Magnaporthe grisea gây ra, bệnh cháy bìa lá và bạc lá do vi khuẩn, cũng như bệnh vàng lùn và lùn xoắn lá do virus truyền bởi rầy nâu.",
        mode_used="local",
        refused=False,
        entities=[
            {"entity_key": "saubenh:benh_bac_la", "label": "SauBenh", "ten": "Bệnh bạc lá"},
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
        ],
        facts=[
            {
                "fact_id": "obs:leaf_count",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "caytrong:lua",
                "subject_name": "Lúa",
                "trait_name": "Số lá",
                "raw_value": "12 - 15 lá",
            }
        ],
        relationships=[],
        text_units=[],
    )
    joined_t14 = " ".join(out_t14["summary_paragraphs"])
    assert "lùn xoắn lá" not in joined_t14.lower()
    assert "đạo ôn" not in joined_t14.lower()
    assert "chưa ghi nhận chi tiết triệu chứng" in joined_t14.lower()
    assert out_t14["key_specs"] == []
    assert is_protected_caveat_paragraph(out_t14["summary_paragraphs"][0]) is True


def test_wikicrop_urls_and_five_live_polish_fixes() -> None:
    from wikicrop_kg.local_ai.planner import LocalQueryPlanner
    from wikicrop_kg.local_ai.vi_input_norm import load_vi_normalization_lexicon
    from wikicrop_kg.web.answer_formatter import _clean_display_text, format_web_answer
    from wikicrop_kg.web.app import _attach_wiki_links
    from wikicrop_kg.web.neo4j_explorer import build_wikicrop_url

    # 1. MediaWiki URL builder matches verified wikicrop.lab.io.vn patterns
    u_st25 = build_wikicrop_url("Lúa ST25", page_id=66)
    assert u_st25 == "https://wikicrop.lab.io.vn/wikicrop/index.php/L%C3%BAa_ST25"
    u_sec = build_wikicrop_url("Lúa Đài Thơm 8", page_id=67, section_path="Giới thiệu > Đặc điểm")
    assert u_sec == "https://wikicrop.lab.io.vn/wikicrop/index.php/L%C3%BAa_%C4%90%C3%A0i_Th%C6%A1m_8#.C4.90.E1.BA.B7c_.C4.91i.E1.BB.83m"
    u_curid = build_wikicrop_url("", unit_id="u:62:0005")
    assert u_curid == "https://wikicrop.lab.io.vn/wikicrop/index.php?curid=62"
    assert build_wikicrop_url("Main Page", page_id=1) == ""

    ents_l = [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "has_dedicated_page": True, "dedicated_page_id": 66}]
    exs_l = [{"unit_id": "u:66:0001", "page_id": 66, "page_title": "Lúa ST25", "section_path": "Đặc điểm"}]
    cits_l = [{"source_id": "u:66:0001", "page_title": "Lúa ST25", "quote": "test"}]
    wlinks = _attach_wiki_links(ents_l, exs_l, cits_l)
    assert ents_l[0]["wiki_url"] == u_st25
    assert exs_l[0]["wiki_url"].startswith(u_st25 + "#")
    assert cits_l[0]["wiki_url"] == u_st25
    assert len(wlinks) == 2

    # 2. Lexicon phase labels include nuoc / nhan_giong / ra_hoa
    load_vi_normalization_lexicon.cache_clear()
    phases_vi = load_vi_normalization_lexicon().get("phase_labels_vi") or {}
    assert phases_vi.get("nuoc") == "Tưới & quản lý nước"
    assert phases_vi.get("nhan_giong") == "Nhân giống"
    assert phases_vi.get("ra_hoa") == "Ra hoa & đậu quả"

    # 3. Planner restores leading "Liệt kê" corrupted by SLM to "Lịch sự"
    bad_lead_slm = _FakeSLMBackend(
        lambda s, u, kw: (
            json.dumps(
                {
                    "normalized_query": "Lịch sự các giống lúa thơm phổ biến?",
                    "mode": "hybrid",
                    "scope_tier": "broad",
                    "top_k": 20,
                },
                ensure_ascii=False,
            ),
            "ok",
            1.0,
        ),
        status_dict=_v711_status(),
        model_name="qwen3-1.7b-v711",
    )
    route_t06 = LocalQueryPlanner(bad_lead_slm).plan("Liệt kê các giống lúa thơm phổ biến")
    assert route_t06.normalized_query.startswith("Liệt kê ")

    # 4. Formatter strips "105 – từ 115 ngày" OCR glitch
    assert _clean_display_text("105 – từ 115 ngày") == "105 – 115 ngày"

    # 5. Focused comparison drops unasked soaking instructions and caps redundant prose
    out_t05 = format_web_answer(
        "So sánh năng suất và thời gian sinh trưởng của lúa ST25 và OM5451",
        "Ngâm ủ giống là công đoạn quan trọng nhất của lúa ST25, cần ủ ngâm từ 36 - 48 tiếng.",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": ["ST25"]},
            {"entity_key": "giongcay:lua_om5451", "label": "GiongCay", "ten": "Lúa OM5451", "cach_goi": ["OM5451"]},
        ],
        facts=[
            {"fact_id": "o1", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Năng suất", "raw_value": "6,5-7,0", "unit_raw": "tấn/ha"},
            {"fact_id": "o2", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Năng suất", "raw_value": "6-8", "unit_raw": "tấn/ha"},
            {"fact_id": "o3", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_st25", "subject_name": "Lúa ST25", "trait_name": "Thời gian sinh trưởng", "raw_value": "95-115", "unit_raw": "ngày"},
            {"fact_id": "o4", "fact_type": "QuanSatTinhTrang", "subject_key": "giongcay:lua_om5451", "subject_name": "Lúa OM5451", "trait_name": "Thời gian sinh trưởng", "raw_value": "90-105", "unit_raw": "ngày"},
        ],
        relationships=[],
        text_units=[],
    )
    joined_t05 = " ".join(out_t05["summary_paragraphs"])
    assert "6,5-7,0 tấn/ha" in joined_t05 and "6-8 tấn/ha" in joined_t05
    assert "ngâm ủ" not in joined_t05.lower()


def test_attach_wiki_links_uses_neo4j_catalog_and_fallbacks() -> None:
    from wikicrop_kg.web.app import _attach_wiki_links

    class _FakeWikiCatalogExplorer:
        def __init__(self) -> None:
            self.mota_calls: list[list[str]] = []

        def get_wiki_page_catalog(self) -> dict[str, object]:
            return {
                "page_title_by_id": {
                    30: "Dừa",
                    377: "Ổi",
                    12: "Lạc",
                    15: "Mía",
                    90: "Ngô Bắp",
                    384: "Khóm / Dứa",
                    62: "Lúa",
                },
                "page_by_norm_title": {
                    "dua": (30, "Dừa"),
                    "oi": (377, "Ổi"),
                    "lac": (12, "Lạc"),
                    "mia": (15, "Mía"),
                    "ngo bap": (90, "Ngô Bắp"),
                    "khom / dua": (384, "Khóm / Dứa"),
                    "lua": (62, "Lúa"),
                },
                "dedicated_by_key": {
                    "caytrong:dua": (30, "Dừa"),
                    "caytrong:oi": (377, "Ổi"),
                    "caytrong:lac": (12, "Lạc"),
                    "caytrong:mia": (15, "Mía"),
                    "caytrong:ngo": (90, "Ngô Bắp"),
                    "caytrong:khom_dua": (384, "Khóm / Dứa"),
                    "caytrong:chuoi": (9, ""),  # doc_title missing -> ?curid=9 fallback
                    "caytrong:lua": (62, "Lúa"),
                },
            }

        def resolve_entity_describing_pages(self, entity_keys: list[str]) -> dict[str, tuple[int | None, str]]:
            self.mota_calls.append(list(entity_keys))
            return {
                "phannhomgiong:nhom_indica": (62, "Lúa"),
            }

    exp = _FakeWikiCatalogExplorer()
    ents = [
        {"entity_key": "dieukienmoitruong:nhiet_doi", "label": "DieuKienMoiTruong", "ten": "Nhiệt đới"},
        {"entity_key": "caytrong:chuoi", "label": "CayTrong", "ten": "Chuối"},
        {"entity_key": "caytrong:dua", "label": "CayTrong", "ten": "Dừa"},
        {"entity_key": "caytrong:oi", "label": "CayTrong", "ten": "Ổi"},
        {"entity_key": "caytrong:lac", "label": "CayTrong", "ten": "Lạc"},
        {"entity_key": "caytrong:mia", "label": "CayTrong", "ten": "Mía"},
        {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô"},
        {"entity_key": "caytrong:khom_dua", "label": "CayTrong", "ten": "Dứa"},
        {"entity_key": "phannhomgiong:nhom_indica", "label": "PhanNhomGiong", "ten": "Nhóm Indica"},
        {"entity_key": "giongcay:sau_rieng_chuong_bo", "label": "GiongCay", "ten": "Sầu riêng Chuồng bò"},
    ]
    rels = [
        {"src_key": "caytrong:lua", "dst_key": "giongcay:sau_rieng_chuong_bo", "rel_type": "BAO_GOM"},
    ]

    wlinks = _attach_wiki_links(ents, [], [], explorer=exp, relationships=rels)
    by_key = {e["entity_key"]: e for e in ents}

    # Non-article descriptor gets NO invented link
    assert not by_key["dieukienmoitruong:nhiet_doi"].get("wiki_url")

    # Minimal entity dicts get exact Neo4j catalog URLs (including mismatched MediaWiki titles)
    assert by_key["caytrong:dua"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/D%E1%BB%ABa"
    assert by_key["caytrong:oi"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/%E1%BB%94i"
    assert by_key["caytrong:lac"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/L%E1%BA%A1c"
    assert by_key["caytrong:mia"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/M%C3%ADa"
    assert by_key["caytrong:ngo"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/Ng%C3%B4_B%E1%BA%AFp"
    assert by_key["caytrong:ngo"].get("wiki_is_parent_page") is True
    assert by_key["caytrong:khom_dua"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/Kh%C3%B3m_/_D%E1%BB%A9a"

    # Empty doc_title with dedicated page_id falls back cleanly to ?curid=
    assert by_key["caytrong:chuoi"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php?curid=9"

    # Entity without dedicated page resolves via MO_TA_TRONG and BAO_GOM parent crop
    assert by_key["phannhomgiong:nhom_indica"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/L%C3%BAa"
    assert by_key["phannhomgiong:nhom_indica"]["wiki_page_title"] == "Lúa"
    assert by_key["phannhomgiong:nhom_indica"]["wiki_is_parent_page"] is True
    assert exp.mota_calls == [["dieukienmoitruong:nhiet_doi", "phannhomgiong:nhom_indica"]]

    assert by_key["giongcay:sau_rieng_chuong_bo"]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/L%C3%BAa"
    assert by_key["giongcay:sau_rieng_chuong_bo"]["wiki_is_parent_page"] is True

    # wiki_links includes exact/dedicated entities and deduplicated parent-page fallbacks (SD-04)
    wlink_keys = {item.get("entity_key") for item in wlinks}
    wlink_urls = {item.get("url") for item in wlinks}
    assert "caytrong:ngo" in wlink_keys
    assert "caytrong:dua" in wlink_keys
    assert "giongcay:sau_rieng_chuong_bo" in wlink_keys
    assert "https://wikicrop.lab.io.vn/wikicrop/index.php/L%C3%BAa" in wlink_urls
    assert "phannhomgiong:nhom_indica" not in wlink_keys
    assert "dieukienmoitruong:nhiet_doi" not in wlink_keys


def test_resolve_active_slm_and_premise_server_parent_models_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wikicrop_kg.local_ai.gguf_runner import resolve_premise_specialist_config

    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True)
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    v711_file = models_dir / "v711.gguf"
    v711_bytes = b"GGUF" + b"a" * 128
    v711_file.write_bytes(v711_bytes)
    v711_sha = hashlib.sha256(v711_bytes).hexdigest()

    premise_file = models_dir / "wikicrop_slm_active.gguf"
    premise_bytes = b"GGUF" + b"b" * 128
    premise_file.write_bytes(premise_bytes)
    premise_sha = hashlib.sha256(premise_bytes).hexdigest()

    outside_file = tmp_path / "outside.gguf"
    outside_file.write_bytes(v711_bytes)

    pointer_path = models_dir / "active_slm.json"
    pointer_path.write_text(
        json.dumps(
            {
                "path": "models/v711.gguf",
                "sha256": v711_sha,
                "schema_version": SCHEMA_VERSION,
                "schema_hash": schema_hash_v711(),
                "premise_specialist": {
                    "path": "models/wikicrop_slm_active.gguf",
                    "sha256": premise_sha,
                    "schema_version": "6.6.0",
                    "is_v711_model": False,
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        gguf_runner,
        "settings",
        dataclasses.replace(
            gguf_runner.settings,
            project_root=src_dir,
            local_ai_gguf_path=premise_file,
        ),
    )

    p_main, s_main, m_main = resolve_active_slm_config(premise_file)
    assert p_main == v711_file.resolve()
    assert s_main == v711_sha
    assert m_main["schema_version"] == SCHEMA_VERSION
    assert m_main["schema_hash"] == schema_hash_v711()
    assert m_main["is_v711_model"] is True

    premise_res = resolve_premise_specialist_config()
    assert premise_res is not None
    p_prem, s_prem, m_prem = premise_res
    assert p_prem == premise_file.resolve()
    assert s_prem == premise_sha
    assert m_prem["schema_version"] == "6.6.0"
    assert m_prem["is_v711_model"] is False

    # Anti-traversal still blocks ../outside.gguf in server layout
    pointer_path.write_text(
        json.dumps(
            {
                "path": "models/../outside.gguf",
                "sha256": v711_sha,
                "premise_specialist": {
                    "path": "models/../outside.gguf",
                    "sha256": v711_sha,
                },
            }
        ),
        encoding="utf-8",
    )
    p_fb, _, m_fb = resolve_active_slm_config(premise_file, "fallback_sha")
    assert p_fb == premise_file and m_fb["is_v711_model"] is False
    assert resolve_premise_specialist_config() is None


def test_live_audit_fixes_d03_d04_d06_d09_and_lock_wait(tmp_path: Path) -> None:
    import threading

    from fastapi.testclient import TestClient

    from wikicrop_kg.graph.graphrag_index import is_span_inside_pest_phrase
    from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner
    from wikicrop_kg.web.answer_formatter import _canon_cult_phase, format_web_answer
    from wikicrop_kg.web.app import create_app

    # 1. D03 (generalized, zero hardcode): PhanNhomGiong modifiers inside contiguous "bệnh/sâu ..." phrases
    # are blocked syntactically, while legitimate variety-group mentions are preserved.

    for q_in, span_in in [
        ("triệu chứng và cách phòng trừ bệnh vàng lá chín sớm trên lúa", "chín sớm"),
        ("cách phòng trừ bệnh đốm nâu chín muộn trên ngô", "chín muộn"),
        ("bệnh thối rễ ngắn ngày trên đậu", "ngắn ngày"),
    ]:
        st_in = q_in.index(span_in)
        assert is_span_inside_pest_phrase(q_in, st_in, st_in + len(span_in)) is True

    for q_ok, span_ok in [
        ("phòng trừ bệnh trên giống lúa chín sớm", "chín sớm"),
        ("giống ngô chín muộn có kháng bệnh đốm lá không", "chín muộn"),
    ]:
        st_ok = q_ok.index(span_ok)
        assert is_span_inside_pest_phrase(q_ok, st_ok, st_ok + len(span_ok)) is False

    out_d03 = format_web_answer(
        "Triệu chứng và cách phòng trừ bệnh vàng lá chín sớm trên lúa",
        "Bệnh được ghi nhận sớm nhất (1958) còn gọi là bệnh vàng lá di động. Một số trường hợp trước khi chuyển màu vàng lá có màu xanh đậm.",
        mode_used="hybrid",
        entities=[
            {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "saubenh:vang_la", "label": "SauBenh", "ten": "vàng lá"},
        ],
        facts=[],
        relationships=[],
        text_units=[],
    )
    joined_d03 = " ".join(out_d03["summary_paragraphs"])
    assert "bệnh vàng lá chín sớm" in joined_d03.lower()
    assert "vàng lá di động" not in joined_d03.lower()
    assert "màu xanh đậm" not in joined_d03.lower()

    # Unseen compound disease ("bệnh đốm nâu giả trên ngô") generalizes identically with zero hardcode
    out_unseen = format_web_answer(
        "Triệu chứng bệnh đốm nâu giả trên ngô",
        "Bệnh đốm nâu thường gây hại lá dưới với các vết chấm nâu nhỏ.",
        mode_used="hybrid",
        entities=[
            {"entity_key": "caytrong:ngo", "label": "CayTrong", "ten": "Ngô"},
            {"entity_key": "saubenh:dom_nau", "label": "SauBenh", "ten": "đốm nâu"},
        ],
        facts=[],
        relationships=[],
        text_units=[],
    )
    joined_unseen = " ".join(out_unseen["summary_paragraphs"])
    assert "bệnh đốm nâu giả" in joined_unseen.lower()
    assert "gây hại lá dưới" not in joined_unseen.lower()

    # Neo4jExplorer: blocks PhanNhomGiong inside contiguous disease phrases, keeps it when describing a variety
    from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

    class _FakeRes:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def data(self) -> list[dict[str, Any]]:
            return self._rows

    class _FakeSess:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

        def run(self, cypher: str, **params: Any) -> _FakeRes:
            return _FakeRes(self._rows)

    class _FakeDrv:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self._rows = rows

        def session(self, database: str = "neo4j") -> _FakeSess:
            return _FakeSess(self._rows)

    _d03_rows = [
        {"nhan": ["ThucTheCayTrong", "CayTrong"], "entity_key": "caytrong:lua", "ten_chinh": "Lúa", "cach_goi": [], "match_score": 10.0},
        {"nhan": ["KhaiNiemMien", "SauBenh"], "entity_key": "saubenh:vang_la", "ten_chinh": "vàng lá", "cach_goi": [], "match_score": 9.0},
        {"nhan": ["ThucTheCayTrong", "PhanNhomGiong"], "entity_key": "phannhomgiong:chin_som", "ten_chinh": "Chín sớm", "cach_goi": [], "match_score": 8.0},
        {"nhan": ["ThucTheCayTrong", "PhanNhomGiong"], "entity_key": "phannhomgiong:chin_muon", "ten_chinh": "Chín muộn", "cach_goi": [], "match_score": 8.0},
        {"nhan": ["ThucTheCayTrong", "CayTrong"], "entity_key": "caytrong:ngo", "ten_chinh": "Ngô", "cach_goi": [], "match_score": 10.0},
    ]
    found_d03 = Neo4jExplorer(_FakeDrv(_d03_rows)).find_query_entities("Triệu chứng và cách phòng trừ bệnh vàng lá chín sớm trên lúa")
    found_keys_d03 = {e["entity_key"] for e in found_d03}
    assert "phannhomgiong:chin_som" not in found_keys_d03
    assert "caytrong:lua" in found_keys_d03 and "saubenh:vang_la" in found_keys_d03

    found_unseen = Neo4jExplorer(_FakeDrv(_d03_rows)).find_query_entities("Cách phòng trừ bệnh đốm nâu chín muộn trên ngô")
    assert "phannhomgiong:chin_muon" not in {e["entity_key"] for e in found_unseen}

    found_pos = Neo4jExplorer(_FakeDrv(_d03_rows)).find_query_entities("Cách phòng trừ bệnh trên giống lúa chín sớm")
    assert "phannhomgiong:chin_som" in {e["entity_key"] for e in found_pos}

    # 2. D09: canonical phase mapping tuoi_tieu/tuoi_nuoc -> nuoc puts irrigation steps first in paragraph 1
    assert _canon_cult_phase("tuoi_tieu") == "nuoc"
    assert _canon_cult_phase("tuoi_nuoc") == "nuoc"
    assert _canon_cult_phase("chon_giong") == "nhan_giong"

    out_d09 = format_web_answer(
        "Kỹ thuật tưới nước cho giống lúa Đài Thơm 8",
        "Lúa Đài Thơm 8 là giống lúa được Vinaseed Group nghiên cứu và lai tạo giữa OM 4900.",
        mode_used="local",
        entities=[
            {"entity_key": "giongcay:lua_dai_thom_8", "label": "GiongCay", "ten": "Lúa Đài Thơm 8", "cach_goi": ["Đài Thơm 8"]},
        ],
        facts=[
            {
                "fact_id": "step:67:1",
                "fact_type": "BuocCanhTac",
                "subject_key": "giongcay:lua_dai_thom_8",
                "subject_name": "Lúa Đài Thơm 8",
                "phase": "nuoc",
                "summary": "Từ 10-15 ngày sau sạ giữ nước trong ruộng 1-3cm; tưới ngập – khô xen kẽ.",
            },
            {
                "fact_id": "step:67:2",
                "fact_type": "BuocCanhTac",
                "subject_key": "giongcay:lua_dai_thom_8",
                "subject_name": "Lúa Đài Thơm 8",
                "phase": "nuoc",
                "summary": "Khi bắt đầu trổ bông giữ nước trong ruộng 3 – 5 cm trong vòng 7 – 10 ngày.",
            },
            {
                "fact_id": "step:67:3",
                "fact_type": "BuocCanhTac",
                "subject_key": "giongcay:lua_dai_thom_8",
                "subject_name": "Lúa Đài Thơm 8",
                "phase": "nuoc",
                "summary": "Khi lúa vàng đuôi tháo cạn nước để giảm độ ẩm của hạt.",
            },
        ],
        relationships=[],
        text_units=[],
    )
    first_para_d09 = out_d09["summary_paragraphs"][0]
    assert "tưới & quản lý nước" in first_para_d09.lower()
    assert "1-3cm" in first_para_d09 and "3 – 5 cm" in first_para_d09 and "tháo cạn nước" in first_para_d09

    # 3. D06: kg_taxonomy_yesno returns wiki_url on Lúa ST25 entity and non-empty wiki_links
    class _FakeTaxExplorer:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True, "database": "test", "stats": {}}

        def get_wiki_page_catalog(self) -> dict[str, Any]:
            return {
                "page_title_by_id": {66: "Lúa ST25"},
                "page_by_norm_title": {"lua st25": (66, "Lúa ST25")},
                "dedicated_by_key": {"giongcay:lua_st25": (66, "Lúa ST25")},
            }

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict[str, Any]]:
            ql = q.lower()
            out: list[dict[str, Any]] = []
            if "st25" in ql:
                out.append({"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"})
            if "fabaceae" in ql or "đậu" in ql:
                out.append({"entity_key": "ho:fabaceae", "label": "PhanLoaiSinhHoc", "ten": "Fabaceae", "rank": "ho"})
            return out

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            return [
                {
                    "subject_key": "giongcay:lua_st25",
                    "subject_name": "Lúa ST25",
                    "taxa": [{"taxon_key": "ho:poaceae", "ten": "Poaceae", "rank": "ho"}],
                }
            ]

    class _FakeTaxEngine:
        def get_entity_accent_map(self) -> dict[str, str]:
            return {}

        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            raise AssertionError("kg_taxonomy_yesno should answer directly without calling engine.answer")

    _off_slm = _FakeSLMBackend(
        lambda s, u, kw: ("", "disabled", 0.0),
        status_dict={"enabled": False, "available": False, "loaded": False},
        model_name="off",
    )
    app_d06 = create_app(engine=_FakeTaxEngine(), explorer=_FakeTaxExplorer(), local_ai_backend=_off_slm)
    with TestClient(app_d06) as client:
        res_d06 = client.post("/api/ask", json={"query": "Lúa ST25 có thuộc họ Đậu (Fabaceae) không?", "use_local_ai": False})
    assert res_d06.status_code == 200
    body_d06 = res_d06.json()
    assert body_d06["slm_fallback_reason"] == "kg_taxonomy_yesno"
    assert "Poaceae" in body_d06["answer"]
    assert body_d06["entities"][0]["wiki_url"] == "https://wikicrop.lab.io.vn/wikicrop/index.php/L%C3%BAa_ST25"
    assert len(body_d06["wiki_links"]) >= 1

    # 4. D04: when query mentions banned BVTV (Fipronil), [Cảnh báo pháp lý: ...] is hoisted to paragraph 0
    class _FakeBannedEngine:
        def get_entity_accent_map(self) -> dict[str, str]:
            return {}

        def answer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "answer": "Hoạt chất Fipronil có trong Regent dùng phòng trừ sâu hại trên lúa.",
                "mode_used": "hybrid",
                "citations": [],
                "retrieved": {
                    "entities": [
                        {"entity_key": "hoatchat:fipronil", "label": "HoatChatDuongChat", "ten": "Fipronil"},
                        {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
                    ],
                    "facts": [
                        {
                            "fact_id": "hd:fip:1",
                            "fact_type": "HuongDanDacTri",
                            "subject_key": "hoatchat:fipronil",
                            "subject_name": "Lúa",
                            "materials": ["Fipronil"],
                            "target_pests": ["rầy nâu"],
                            "regulatory_status": "banned_or_withdrawn_vn",
                            "banned_materials": ["Fipronil (Regent)"],
                        }
                    ],
                    "relationships": [],
                    "text_units": [],
                    "communities": [],
                },
            }

    class _FakeBannedExplorer:
        def health_and_stats(self) -> dict[str, Any]:
            return {"status": "ok", "neo4j_connected": True, "database": "test", "stats": {}}

        def get_wiki_page_catalog(self) -> dict[str, Any]:
            return {"page_title_by_id": {}, "page_by_norm_title": {}, "dedicated_by_key": {}}

        def find_query_entities(self, q: str, limit: int = 10) -> list[dict[str, Any]]:
            return [
                {"entity_key": "hoatchat:fipronil", "label": "HoatChatDuongChat", "ten": "Fipronil"},
                {"entity_key": "caytrong:lua", "label": "CayTrong", "ten": "Lúa"},
            ]

        def get_banned_material_facts(self, names: list[str], limit: int = 8) -> list[dict[str, Any]]:
            return []

        def enrich_source_excerpts(self, **kwargs: Any) -> list[dict[str, Any]]:
            return []

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_varieties(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

    app_d04 = create_app(engine=_FakeBannedEngine(), explorer=_FakeBannedExplorer(), local_ai_backend=_off_slm)
    with TestClient(app_d04) as client:
        res_d04 = client.post(
            "/api/ask",
            json={"query": "Có thể dùng thuốc chứa hoạt chất Fipronil để phun lúa không?", "use_local_ai": False},
        )
    assert res_d04.status_code == 200
    body_d04 = res_d04.json()
    assert body_d04["summary_paragraphs"][0].startswith("[Cảnh báo pháp lý:")

    # 5. Lock wait override allows polish_blocks to wait briefly for an in-flight lock without busy_lock_fallback
    runner = LocalGGUFRunner(tmp_path / "missing.gguf", enabled=True, lock_wait_s=0.05)
    runner._llm = lambda *a, **kw: {"choices": [{"text": "ok"}]}  # type: ignore[assignment]
    runner._lock.acquire()
    t_rel = threading.Timer(0.15, runner._lock.release)
    t_rel.start()
    try:
        out_ok, st_ok, _ = runner.generate("sys", "user", lock_wait_s=0.6)
    finally:
        t_rel.join(timeout=1.0)
    assert st_ok == "ok" and out_ok == "ok"

    runner._lock.acquire()
    try:
        out_busy, st_busy, _ = runner.generate("sys", "user", lock_wait_s=0.05)
    finally:
        runner._lock.release()
    assert out_busy is None and st_busy == "busy_lock_fallback"


def test_async_ask_job_progress_skeleton_and_cancel() -> None:
    import threading
    import time

    from fastapi.testclient import TestClient

    from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
    from wikicrop_kg.web.app import create_app
    from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator

    # 1. ShortSummaryPolisher.polish_blocks emits start/done callbacks & obeys cancel_event
    events: list[tuple[str, int, str, bool]] = []
    seen_deadlines: list[float] = []

    class _CallbackBackend:
        is_v711_model = True
        schema_version = SCHEMA_VERSION
        schema_hash = schema_hash_v711()
        n_ctx = 4096

        def __init__(self, gate: threading.Event | None = None, started: threading.Event | None = None) -> None:
            self.gate = gate
            self.started = started

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "is_v711_model": True, "schema_version": SCHEMA_VERSION}

        def generate(
            self,
            system_prompt: str,
            user_prompt: str,
            *,
            max_tokens: int = 256,
            temperature: float = 0.0,
            json_mode: bool = False,
            timeout_s: float | None = None,
            json_schema: dict[str, Any] | None = None,
            lock_wait_s: float | None = None,
            cancel_event: threading.Event | None = None,
        ) -> tuple[str | None, str, float]:
            if timeout_s is not None:
                seen_deadlines.append(float(timeout_s))
            try:
                payload = json.loads(user_prompt)
            except (json.JSONDecodeError, TypeError):
                return json.dumps({"mode": "local", "normalized_query": ""}), "ok", 1.0
            if "block_id" in payload:
                if self.started is not None:
                    self.started.set()
                if self.gate is not None:
                    while not self.gate.wait(timeout=0.02):
                        if cancel_event is not None and cancel_event.is_set():
                            return None, "cancelled", 5.0
                bid = payload["block_id"]
                src = (payload.get("locked_facts") or [""])[0]
                if "ST25" in src:
                    prose = "Lúa ST25 cho năng suất đạt mức 7-9 tấn/ha."
                else:
                    prose = f"Ghi nhận: {src}"
                return json.dumps({"block_id": bid, "prose": prose}, ensure_ascii=False), "ok", 2.0
            return "{}", "ok", 1.0

    pol = ShortSummaryPolisher(_CallbackBackend())
    blks = [
        {"block_id": "B1", "entity": "Lúa ST25", "entities": ["Lúa ST25"], "entity_count": 1, "text": "[Cảnh báo pháp lý: ví dụ khóa]", "locked_verbatim": True, "is_safety": True},
        {"block_id": "B2", "entity": "Lúa ST25", "entities": ["Lúa ST25"], "entity_count": 1, "text": "Lúa ST25: năng suất 7-9 tấn/ha.", "locked_verbatim": False},
    ]
    res_p = pol.polish_blocks(
        "Năng suất lúa ST25?",
        blks,
        on_block_start=lambda i, bid: events.append(("start", i, bid, False)),
        on_block_done=lambda i, bid, txt, ok: events.append(("done", i, bid, ok)),
    )
    assert res_p.accepted is True
    assert ("done", 0, "B1", False) in events
    assert ("start", 1, "B2", False) in events
    assert any(ev[0] == "done" and ev[1] == 1 and ev[2] == "B2" for ev in events)

    # Cancel before starting polish_blocks stops immediately
    cancel_now = threading.Event()
    cancel_now.set()
    res_cancel = pol.polish_blocks("Năng suất lúa ST25?", blks, cancel_event=cancel_now)
    assert res_cancel.fallback_reason == "cancelled"

    # 2. Orchestrator fires on_blocks_init (locked has text, editable empty "") and enforces 300s ceiling
    init_snapshots: list[list[dict[str, Any]]] = []
    seen_deadlines.clear()
    orch = V711AIOrchestrator(backend=_CallbackBackend(), polisher=pol)
    orch.polish_final_summary(
        "Năng suất lúa ST25?",
        ["[Cảnh báo pháp lý: kiểm tra]", "Lúa ST25: năng suất 7-9 tấn/ha."],
        use_ai=True,
        entities=[{"ten": "Lúa ST25", "label": "GiongCay"}],
        deadline_s=999.0,
        lock_wait_cap_s=300.0,
        on_blocks_init=lambda bs: init_snapshots.append(bs),
    )
    assert len(init_snapshots) == 1
    assert init_snapshots[0][0]["status"] == "locked" and init_snapshots[0][0]["text"] != ""
    assert init_snapshots[0][1]["status"] == "pending" and init_snapshots[0][1]["text"] == ""
    assert seen_deadlines and all(d <= 300.05 for d in seen_deadlines)

    # 3. FastAPI /api/ask/start -> partial_ready -> progressive reveal -> done, plus cancel & 404 & asset versions
    class _AsyncTestEngine:
        _backend_name = "mock"

        def answer(self, query: str, **kwargs: Any) -> dict[str, Any]:
            return {
                "query": query,
                "mode_used": "local",
                "answer": "Lúa ST25: năng suất 7-9 tấn/ha. Lúa ST25 sinh trưởng tốt tại ĐBSCL.",
                "refused": False,
                "citations": [{"source_id": "u1", "page_title": "Lúa ST25", "quote": "năng suất 7-9 tấn/ha"}],
                "context": {
                    "entities": [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"}],
                    "facts": [
                        {
                            "fact_id": "f1",
                            "subject_key": "giongcay:lua_st25",
                            "subject_name": "Lúa ST25",
                            "fact_type": "QuanSatTinhTrang",
                            "trait_name": "Năng suất",
                            "raw_value": "7-9",
                            "unit_raw": "tấn/ha",
                        }
                    ],
                    "relationships": [
                        {
                            "src_key": "giongcay:lua_st25",
                            "src_name": "Lúa ST25",
                            "rel_type": "THUOC_CAY",
                            "dst_key": "caytrong:lua",
                            "dst_name": "Lúa",
                        }
                    ],
                    "text_units": [{"unit_id": "u1", "page_id": 10, "page_title": "Lúa ST25", "text": "Lúa ST25 có năng suất 7-9 tấn/ha."}],
                },
            }

    class _AsyncTestExplorer:
        driver = None

        def health_and_stats(self) -> dict[str, Any]:
            return {"ok": True}

        def find_query_entities(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
            return [{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"}]

        def enrich_source_excerpts(self, **kwargs: Any) -> list[dict[str, Any]]:
            return [{"unit_id": "u1", "page_id": 10, "page_title": "Lúa ST25", "quotes": ["năng suất 7-9 tấn/ha"], "clean_text": "Lúa ST25 có năng suất 7-9 tấn/ha."}]

        def get_wiki_page_catalog(self) -> dict[str, Any]:
            return {"by_id": {10: "Lúa ST25"}, "by_norm": {"lua st25": (10, "Lúa ST25")}, "by_ekey": {"giongcay:lua_st25": (10, "Lúa ST25")}}

        def get_taxonomy_for_entities(self, keys: list[str]) -> list[dict[str, Any]]:
            return []

        def get_crop_varieties(self, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

    gate = threading.Event()
    started = threading.Event()
    gated_backend = _CallbackBackend(gate=gate, started=started)
    app_async = create_app(engine=_AsyncTestEngine(), explorer=_AsyncTestExplorer(), local_ai_backend=gated_backend)

    with TestClient(app_async) as client:
        # Static cache-bust versions updated
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "/static/styles.css?v=17" in r_idx.text
        assert "/static/app.js?v=26" in r_idx.text

        # Missing job returns 404
        assert client.get("/api/ask/status/nonexistent").status_code == 404
        assert client.post("/api/ask/cancel/nonexistent").status_code == 404

        # Start async job
        r_start = client.post("/api/ask/start", json={"query": "Năng suất lúa ST25?", "use_local_ai": True})
        assert r_start.status_code == 200
        snap0 = r_start.json()
        job_id = snap0["job_id"]
        assert snap0["status"] == "running"
        assert len(snap0["steps"]) == 4
        assert snap0["stage_label"]

        # Wait until polisher hits gate (partial should be ready with pending empty skeleton block)
        assert started.wait(timeout=5.0), "Polisher did not start within 5s"
        snap_mid = client.get(f"/api/ask/status/{job_id}").json()
        assert snap_mid["partial_ready"] is True
        assert snap_mid["partial"]["entities"][0]["ten"] == "Lúa ST25"
        assert snap_mid["partial"]["wiki_links"]
        assert snap_mid["partial"]["relationships"]
        assert snap_mid["blocks"]
        assert any(b["text"] == "" and b["status"] in {"pending", "polishing"} for b in snap_mid["blocks"])
        assert "biên tập khối" in snap_mid["stage_label"]

        # Release gate -> wait for completion
        gate.set()
        snap_done: dict[str, Any] = {}
        for _ in range(100):
            snap_done = client.get(f"/api/ask/status/{job_id}").json()
            if snap_done["status"] == "done":
                break
            time.sleep(0.05)
        assert snap_done["status"] == "done"
        assert snap_done["result"]["answer"]
        assert snap_done["result"]["wiki_links"]
        assert all(b["status"] in {"done", "locked"} and b["text"] for b in snap_done["blocks"])

        # Cancel flow on a gated job
        gate2 = threading.Event()
        started2 = threading.Event()
        gated_pol2 = ShortSummaryPolisher(_CallbackBackend(gate=gate2, started=started2))
        app_async.state.local_polisher = gated_pol2
        app_async.state.v711_orchestrator.polisher = gated_pol2
        r_start2 = client.post("/api/ask/start", json={"query": "Năng suất lúa ST25?", "use_local_ai": True})
        job_id2 = r_start2.json()["job_id"]
        assert started2.wait(timeout=5.0)
        r_cancel = client.post(f"/api/ask/cancel/{job_id2}")
        assert r_cancel.status_code == 200 and r_cancel.json()["cancelled"] is True
        snap_c = client.get(f"/api/ask/status/{job_id2}").json()
        assert snap_c["status"] == "cancelled"
        gate2.set()
