"""Shared pytest configuration and test isolation guards for WikiCrop-KG v7."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TESTS_DIR = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    from tests.fakes_v715 import (
        CanonicalFakeEngine,
        CanonicalFakeExplorer,
        CanonicalFakeSLM,
    )
except ModuleNotFoundError:
    import tests as _tests_pkg

    if hasattr(_tests_pkg, "__path__") and str(_TESTS_DIR) not in _tests_pkg.__path__:
        _tests_pkg.__path__.insert(0, str(_TESTS_DIR))
    from tests.fakes_v715 import (
        CanonicalFakeEngine,
        CanonicalFakeExplorer,
        CanonicalFakeSLM,
    )


@pytest.fixture
def canonical_fake_explorer() -> CanonicalFakeExplorer:
    """Provide a canonical v7.15 fake Neo4jExplorer double."""
    return CanonicalFakeExplorer()


@pytest.fixture
def canonical_fake_engine() -> CanonicalFakeEngine:
    """Provide a canonical v7.15 fake WikiCropGraphRAG engine double."""
    return CanonicalFakeEngine()


@pytest.fixture
def canonical_fake_slm() -> CanonicalFakeSLM:
    """Provide a canonical v7.15 fake local SLM double."""
    return CanonicalFakeSLM()


@pytest.fixture(autouse=True)
def _isolate_semantic_router_default_embedder() -> Iterator[None]:
    """Prevent any test from leaking a mock/hash/transformers embedder into subsequent tests."""
    from wikicrop_kg.graph.semantic_router import (
        clear_default_embed_fn,
        clear_proto_cache,
        get_default_embed_fn,
        register_default_embed_fn,
    )

    prev = get_default_embed_fn()
    clear_default_embed_fn()
    try:
        yield
    finally:
        cur = get_default_embed_fn()
        if cur is not prev:
            clear_proto_cache()
        register_default_embed_fn(prev)
