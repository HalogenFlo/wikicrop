"""Personalized PageRank (HippoRAG 2 style) using networkx.DiGraph with bidirectional weighted edges."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx
import numpy as np
from scipy import sparse


class PersonalizedPageRankIndex:
    """Reusable sparse CSR Personalized PageRank index with Hub Dampening (HippoRAG 2 style)."""

    def __init__(self, edges: Iterable[Any], *, hub_alpha: float = 0.5) -> None:
        node_to_idx: dict[str, int] = {}
        edge_weights: dict[tuple[int, int], float] = {}

        def _get_idx(name: str) -> int:
            idx = node_to_idx.get(name)
            if idx is None:
                idx = len(node_to_idx)
                node_to_idx[name] = idx
            return idx

        for raw_edge in edges:
            parsed = _unpack_edge(raw_edge)
            if parsed is None:
                continue
            src, dst, w = parsed
            si = _get_idx(src)
            di = _get_idx(dst)
            edge_weights[(si, di)] = edge_weights.get((si, di), 0.0) + w
            if si != di:
                edge_weights[(di, si)] = edge_weights.get((di, si), 0.0) + w

        self.nodes: list[str] = [""] * len(node_to_idx)
        for name, idx in node_to_idx.items():
            self.nodes[idx] = name
        self.node_to_idx = node_to_idx
        self.n_nodes = len(self.nodes)

        if edge_weights and self.n_nodes > 0:
            # Hub dampening: penalize transitions into ultra-high-degree hubs so specific paths remain visible
            deg = np.zeros(self.n_nodes, dtype=np.float64)
            for si, di in edge_weights:
                if si != di:
                    deg[di] += 1.0
            ha = max(0.0, float(hub_alpha))
            rows = np.fromiter((si for si, _ in edge_weights), dtype=np.int32, count=len(edge_weights))
            cols = np.fromiter((di for _, di in edge_weights), dtype=np.int32, count=len(edge_weights))
            raw_vals = np.fromiter(edge_weights.values(), dtype=np.float64, count=len(edge_weights))
            if ha > 0.0:
                damp = np.fromiter(
                    (math.log1p(deg[di]) ** ha if deg[di] > 0.0 else 1.0 for _, di in edge_weights),
                    dtype=np.float64,
                    count=len(edge_weights),
                )
                vals = raw_vals / np.maximum(damp, 1.0)
            else:
                vals = raw_vals
            # Transition matrix M^T where column j sums to 1 (out-degree normalized from j -> i)
            out_sum = np.zeros(self.n_nodes, dtype=np.float64)
            np.add.at(out_sum, rows, vals)
            norm_vals = vals / np.maximum(out_sum[rows], 1e-12)
            # Store transposed so power iteration is M^T @ x
            self._mat_t = sparse.csr_matrix((norm_vals, (cols, rows)), shape=(self.n_nodes, self.n_nodes))
            self._dangling_mask = out_sum == 0.0
            self._has_dangling = bool(np.any(self._dangling_mask))
        else:
            self._mat_t = None
            self._dangling_mask = np.zeros(0, dtype=bool)
            self._has_dangling = False

    def score(
        self,
        seeds: Mapping[str, float],
        alpha: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> dict[str, float]:
        """Compute PPR scores in milliseconds using prebuilt CSR transition matrix."""
        valid_seeds = {str(k): float(v) for k, v in (seeds or {}).items() if k and float(v) > 0.0}
        if not valid_seeds:
            return {node: 0.0 for node in self.nodes}

        total_seed = sum(valid_seeds.values())
        if self._mat_t is None or self.n_nodes == 0:
            return {k: v / total_seed for k, v in valid_seeds.items()}

        p = np.zeros(self.n_nodes, dtype=np.float64)
        extra_seeds: dict[str, float] = {}
        for k, v in valid_seeds.items():
            idx = self.node_to_idx.get(k)
            if idx is not None:
                p[idx] += v / total_seed
            else:
                extra_seeds[k] = v / total_seed

        if float(p.sum()) <= 0.0:
            return extra_seeds

        x = p.copy()
        a = float(alpha)
        one_minus_a = 1.0 - a
        eff_tol = float(tol) * max(1, self.n_nodes)
        dangling_scale = p if self._has_dangling else None
        for _ in range(int(max_iter)):
            x_next = a * (self._mat_t @ x) + one_minus_a * p
            if dangling_scale is not None:
                dangling_sum = float(x[self._dangling_mask].sum())
                if dangling_sum > 0.0:
                    x_next += (a * dangling_sum) * dangling_scale
            if float(np.abs(x_next - x).sum()) < eff_tol:
                x = x_next
                break
            x = x_next

        nz = np.flatnonzero(x > 0.0)
        out = {self.nodes[int(i)]: float(x[int(i)]) for i in nz}
        for k, v in extra_seeds.items():
            out[k] = v
        return out


def _unpack_edge(edge: Any) -> tuple[str, str, float] | None:
    if isinstance(edge, dict):
        src = str(edge.get("src_key") or edge.get("src") or "").strip()
        dst = str(edge.get("dst_key") or edge.get("dst") or "").strip()
        weight = float(edge.get("weight", 1.0) or 1.0)
    elif isinstance(edge, (tuple, list)) and len(edge) >= 2:
        src = str(edge[0] or "").strip()
        dst = str(edge[1] or "").strip()
        weight = float(edge[2]) if len(edge) >= 3 and edge[2] is not None else 1.0
    else:
        return None
    if not src or not dst or weight <= 0.0:
        return None
    return src, dst, weight


def personalized_pagerank_scores(
    edges: Iterable[Any],
    seeds: Mapping[str, float],
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> dict[str, float]:
    """Tính điểm Personalized PageRank hai chiều trên `networkx.DiGraph`."""
    graph = nx.DiGraph()
    for raw_edge in edges:
        parsed = _unpack_edge(raw_edge)
        if parsed is None:
            continue
        src, dst, w = parsed
        if graph.has_edge(src, dst):
            graph[src][dst]["weight"] += w
        else:
            graph.add_edge(src, dst, weight=w)
        if src != dst:
            if graph.has_edge(dst, src):
                graph[dst][src]["weight"] += w
            else:
                graph.add_edge(dst, src, weight=w)

    valid_seeds = {str(k): float(v) for k, v in (seeds or {}).items() if k and float(v) > 0.0}
    if not valid_seeds:
        return {node: 0.0 for node in graph.nodes}

    for node in valid_seeds:
        if node not in graph:
            graph.add_node(node)

    total_seed = sum(valid_seeds.values())
    personalization = {node: valid_seeds.get(node, 0.0) / total_seed for node in graph.nodes}

    if graph.number_of_edges() == 0:
        return personalization

    try:
        scores = nx.pagerank(
            graph,
            alpha=float(alpha),
            personalization=personalization,
            max_iter=int(max_iter),
            tol=float(tol),
            weight="weight",
        )
        return {str(k): float(v) for k, v in scores.items()}
    except nx.PowerIterationFailedConvergence:
        try:
            scores = nx.pagerank(
                graph,
                alpha=float(alpha),
                personalization=personalization,
                max_iter=max(500, int(max_iter) * 5),
                tol=max(1e-4, float(tol) * 100.0),
                weight="weight",
            )
            return {str(k): float(v) for k, v in scores.items()}
        except nx.PowerIterationFailedConvergence:
            return personalization
