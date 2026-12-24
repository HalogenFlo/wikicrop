"""Regression tests for live Neo4j session lifecycle & nullable coverage fields."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Self

from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.queries import QUERY_FIND_CROP_BY_ANY_NAME


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _StrictSession:
    """Raises RuntimeError('Session closed') if run() is called after __exit__."""

    def __init__(self, seen_queries: list[str]) -> None:
        self.closed = False
        self._seen = seen_queries

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.closed = True

    def run(self, cypher: str, **_params: Any) -> _FakeResult:
        if self.closed:
            raise RuntimeError("Session closed")
        self._seen.append(cypher)
        if "PhienChay" in cypher:
            return _FakeResult([{"b": "hash", "m": "test", "d": 384}])
        if "n:CayTrong OR n:GiongCay" in cypher:
            return _FakeResult([
                {"labels": ["CayTrong"], "ten": "Lúa", "aliases": ["lúa"]},
            ])
        return _FakeResult([])


class _StrictDriver:
    def __init__(self) -> None:
        self.seen_queries: list[str] = []

    def session(self, database: str | None = None) -> _StrictSession:
        del database
        return _StrictSession(self.seen_queries)


def test_neo4j_catalog_runs_inside_open_session() -> None:
    driver = _StrictDriver()
    rag = WikiCropGraphRAG(
        neo4j_driver=driver,
        neo4j_database="neo4j",
        embed_query_fn=lambda _q: [0.0] * 384,
    )
    ctx = rag.retrieve("kỹ thuật trồng cây lúa", mode="local", top_k=5)
    assert ctx["source"] == "neo4j"
    assert isinstance(ctx.get("_kg_catalog"), dict)
    assert "lúa" in (ctx["_kg_catalog"].get("known_crop_surfaces") or set())
    assert any("n:CayTrong OR n:GiongCay" in q for q in driver.seen_queries)


def test_neo4j_entity_queries_include_nullable_coverage_fields() -> None:
    for field in ("coverage_status", "has_dedicated_page", "fact_count", "degree"):
        assert f"n.{field} AS {field}" in QUERY_FIND_CROP_BY_ANY_NAME

    src = Path("src/wikicrop_kg/graph/graphrag_query.py").read_text(encoding="utf-8")
    idx = src.index("exact_surface_rows = sess.run(")
    snippet = src[idx : idx + 1500]
    for field in ("coverage_status", "has_dedicated_page", "fact_count", "degree"):
        assert f"n.{field} AS {field}" in snippet
        assert f"coalesce(n.{field}" not in snippet
