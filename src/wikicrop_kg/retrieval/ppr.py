"""Personalized PageRank (HippoRAG 2 style) using networkx.DiGraph with bidirectional weighted edges."""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx
import numpy as np
from scipy import sparse

_MEGA_HUB_KEYS: frozenset[str] = frozenset({"taxon:plantae", "phanloaisinhhoc:plantae"})


class PersonalizedPageRankIndex:
    """Reusable sparse CSR Personalized PageRank index with degree damping, P99 hub cap & intent edge masking."""

    def __init__(
        self,
        edges: Iterable[Any],
        *,
        hub_alpha: float = 0.0,
        degree_beta: float = 0.25,
        hub_cap_percentile: float | None = 99.0,
        exclude_keys: Iterable[str] | None = None,
    ) -> None:
        excluded = set(_MEGA_HUB_KEYS)
        if exclude_keys:
            excluded.update(str(k).strip() for k in exclude_keys if str(k).strip())

        node_to_idx: dict[str, int] = {}
        edge_weights: dict[tuple[int, int], float] = {}
        edge_weights_by_rel: dict[str, dict[tuple[int, int], float]] = {}

        def _get_idx(name: str) -> int:
            idx = node_to_idx.get(name)
            if idx is None:
                idx = len(node_to_idx)
                node_to_idx[name] = idx
            return idx

        for raw_edge in edges:
            parsed = _unpack_edge_with_meta(raw_edge)
            if parsed is None:
                continue
            src, dst, w, rel_type, inferred = parsed
            if inferred or src in excluded or dst in excluded:
                continue
            si = _get_idx(src)
            di = _get_idx(dst)
            edge_weights[(si, di)] = edge_weights.get((si, di), 0.0) + w
            if si != di:
                edge_weights[(di, si)] = edge_weights.get((di, si), 0.0) + w
            rt_key = rel_type or ""
            rel_bucket = edge_weights_by_rel.setdefault(rt_key, {})
            rel_bucket[(si, di)] = rel_bucket.get((si, di), 0.0) + w
            if si != di:
                rel_bucket[(di, si)] = rel_bucket.get((di, si), 0.0) + w

        self.nodes: list[str] = [""] * len(node_to_idx)
        for name, idx in node_to_idx.items():
            self.nodes[idx] = name
        self.node_to_idx = node_to_idx
        self.n_nodes = len(self.nodes)
        self._edge_weights_by_rel = edge_weights_by_rel
        self._hub_alpha = max(0.0, float(hub_alpha))
        self._degree_beta = max(0.0, float(degree_beta))
        self._hub_cap_percentile = hub_cap_percentile
        self._excluded_keys = frozenset(excluded)
        self._masked_cache: OrderedDict[tuple[tuple[str, float], ...], tuple[sparse.csr_matrix | None, np.ndarray, bool]] = OrderedDict()
        self._masked_cache_lock = threading.RLock()
        self._deg = np.zeros(self.n_nodes, dtype=np.float64)
        for si, di in edge_weights:
            if si != di:
                self._deg[di] += 1.0
        self._hub_cap_mult = self._compute_hub_cap(self._deg, hub_cap_percentile)

        if edge_weights and self.n_nodes > 0:
            self._mat_t, self._dangling_mask = self._build_transition(edge_weights)
            self._has_dangling = bool(np.any(self._dangling_mask))
        else:
            self._mat_t = None
            self._dangling_mask = np.zeros(0, dtype=bool)
            self._has_dangling = False

    @staticmethod
    def _compute_hub_cap(deg: np.ndarray, percentile: float | None) -> np.ndarray:
        if deg.size == 0 or percentile is None or deg.size < 20:
            return np.ones_like(deg, dtype=np.float64)
        nz = deg[deg > 0.0]
        if nz.size < 20:
            return np.ones_like(deg, dtype=np.float64)
        cap = float(np.percentile(nz, float(percentile)))
        if cap <= 0.0:
            return np.ones_like(deg, dtype=np.float64)
        return np.where(deg > cap, cap / np.maximum(deg, 1.0), 1.0)

    def _build_transition(
        self,
        edge_weights: dict[tuple[int, int], float],
    ) -> tuple[sparse.csr_matrix, np.ndarray]:
        rows = np.fromiter((si for si, _ in edge_weights), dtype=np.int32, count=len(edge_weights))
        cols = np.fromiter((di for _, di in edge_weights), dtype=np.int32, count=len(edge_weights))
        raw_vals = np.fromiter(edge_weights.values(), dtype=np.float64, count=len(edge_weights))
        target_deg = self._deg[cols]
        # Target-degree damping: w'(u,v) = w(u,v) * mask(intent, rel) / (deg(v) ** beta)
        # Optional P99 hub cap softly clamps extreme hubs.
        denom = np.ones_like(raw_vals, dtype=np.float64)
        if self._degree_beta > 0.0:
            denom = denom * np.power(np.maximum(target_deg, 1.0), self._degree_beta)
        if self._hub_alpha > 0.0:
            log_damp = np.where(target_deg > 0.0, np.power(np.log1p(target_deg), self._hub_alpha), 1.0)
            denom = denom * np.maximum(log_damp, 1.0)
        vals = (raw_vals * self._hub_cap_mult[cols]) / np.maximum(denom, 1.0)
        out_sum = np.zeros(self.n_nodes, dtype=np.float64)
        np.add.at(out_sum, rows, vals)
        norm_vals = vals / np.maximum(out_sum[rows], 1e-12)
        mat_t = sparse.csr_matrix((norm_vals, (cols, rows)), shape=(self.n_nodes, self.n_nodes))
        dangling_mask = out_sum == 0.0
        return mat_t, dangling_mask

    def score(
        self,
        seeds: Mapping[str, float],
        alpha: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        *,
        intent_mask: Mapping[str, float] | None = None,
        normalize_mode: str = "raw",
    ) -> dict[str, float]:
        """Compute PPR scores in milliseconds with optional intent edge masking and lift normalization."""
        valid_seeds = {
            str(k): float(v)
            for k, v in (seeds or {}).items()
            if k and str(k) not in self._excluded_keys and math.isfinite(float(v)) and float(v) > 0.0
        }
        if not valid_seeds:
            return {node: 0.0 for node in self.nodes}

        total_seed = sum(valid_seeds.values())
        mat_t = self._mat_t
        dangling_mask = self._dangling_mask
        has_dangling = self._has_dangling
        if intent_mask and self.n_nodes > 0:
            cache_key = tuple(sorted((str(k), float(v)) for k, v in intent_mask.items()))
            with self._masked_cache_lock:
                cached = self._masked_cache.get(cache_key)
                if cached is not None:
                    self._masked_cache.move_to_end(cache_key)
                    mat_t, dangling_mask, has_dangling = cached
                else:
                    masked_weights: dict[tuple[int, int], float] = {}
                    for rt_key, bucket in self._edge_weights_by_rel.items():
                        mult = float(intent_mask.get(rt_key, intent_mask.get("*", 1.0)))
                        if mult <= 0.0:
                            continue
                        for pair, w in bucket.items():
                            masked_weights[pair] = masked_weights.get(pair, 0.0) + w * mult
                    if masked_weights:
                        mat_t, dangling_mask = self._build_transition(masked_weights)
                        has_dangling = bool(np.any(dangling_mask))
                    else:
                        mat_t = None
                        dangling_mask = np.zeros(0, dtype=bool)
                        has_dangling = False
                    self._masked_cache[cache_key] = (mat_t, dangling_mask, has_dangling)
                    while len(self._masked_cache) > 16:
                        self._masked_cache.popitem(last=False)

        if mat_t is None or self.n_nodes == 0:
            return {k: v / total_seed for k, v in valid_seeds.items()}

        p = np.zeros(self.n_nodes, dtype=np.float64)
        extra_seeds: dict[str, float] = {}
        for k, v in valid_seeds.items():
            idx = self.node_to_idx.get(k)
            if idx is not None:
                p[idx] += v / total_seed
            else:
                extra_seeds[k] = v / total_seed

        p_sum = float(p.sum())
        if p_sum <= 0.0:
            return extra_seeds

        p_in = p / p_sum
        x = p_in.copy()
        a = float(alpha)
        one_minus_a = 1.0 - a
        eff_tol = float(tol)
        dangling_scale = p_in if has_dangling else None
        for _ in range(int(max_iter)):
            x_next = a * (mat_t @ x) + one_minus_a * p_in
            if dangling_scale is not None:
                dangling_sum = float(x[dangling_mask].sum())
                if dangling_sum > 0.0:
                    x_next += (a * dangling_sum) * dangling_scale
            if float(np.abs(x_next - x).sum()) < eff_tol:
                x = x_next
                break
            x = x_next

        # Re-apply in-graph seed mass share so total (in-graph + extra_seeds) == 1.0
        x = x * p_sum

        if normalize_mode == "lift":
            total_deg = float(np.maximum(self._deg, 1.0).sum())
            prior = np.maximum(self._deg, 1.0) / max(total_deg, 1e-12)
            x = np.where(x > 0.0, x / np.maximum(prior, 1e-12), 0.0)
            extra_prior = 1.0 / max(total_deg, 1e-12)
            extra_seeds = {k: v / extra_prior for k, v in extra_seeds.items()}
        elif normalize_mode == "max":
            max_v = max(float(x.max()), max(extra_seeds.values(), default=0.0))
            if max_v > 0.0:
                x = x / max_v
                extra_seeds = {k: v / max_v for k, v in extra_seeds.items()}

        nz = np.flatnonzero(x > 0.0)
        out = {self.nodes[int(i)]: float(x[int(i)]) for i in nz}
        for k, v in extra_seeds.items():
            out[k] = v
        return out


def _unpack_edge_with_meta(edge: Any) -> tuple[str, str, float, str, bool] | None:
    rel_type = ""
    inferred = False
    if isinstance(edge, dict):
        src = str(edge.get("src_key") or edge.get("src") or "").strip()
        dst = str(edge.get("dst_key") or edge.get("dst") or "").strip()
        raw_w = edge.get("weight")
        weight = 1.0 if raw_w is None else float(raw_w)
        rel_type = str(edge.get("rel_type") or "").strip()
        inferred = bool(edge.get("inferred_page_context", False))
    elif isinstance(edge, (tuple, list)) and len(edge) >= 2:
        src = str(edge[0] or "").strip()
        dst = str(edge[1] or "").strip()
        weight = float(edge[2]) if len(edge) >= 3 and edge[2] is not None else 1.0
        if len(edge) >= 4 and edge[3] is not None:
            rel_type = str(edge[3]).strip()
        if len(edge) >= 5 and edge[4] is not None:
            inferred = bool(edge[4])
    else:
        return None
    if not src or not dst or not math.isfinite(weight) or weight <= 0.0:
        return None
    return src, dst, weight, rel_type, inferred


def _unpack_edge(edge: Any) -> tuple[str, str, float] | None:
    parsed = _unpack_edge_with_meta(edge)
    if parsed is None or parsed[4]:
        return None
    return parsed[0], parsed[1], parsed[2]


def personalized_pagerank_scores(
    edges: Iterable[Any],
    seeds: Mapping[str, float],
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
    *,
    degree_beta: float = 0.0,
) -> dict[str, float]:
    """Tính điểm Personalized PageRank hai chiều trên `networkx.DiGraph` (loại bỏ mega-hub & inferred edges)."""
    graph = nx.DiGraph()
    for raw_edge in edges:
        parsed = _unpack_edge_with_meta(raw_edge)
        if parsed is None:
            continue
        src, dst, w, _rt, inferred = parsed
        if inferred or src in _MEGA_HUB_KEYS or dst in _MEGA_HUB_KEYS:
            continue
        if graph.has_edge(src, dst):
            graph[src][dst]["weight"] += w
        else:
            graph.add_edge(src, dst, weight=w)
        if src != dst:
            if graph.has_edge(dst, src):
                graph[dst][src]["weight"] += w
            else:
                graph.add_edge(dst, src, weight=w)

    if degree_beta > 0.0 and graph.number_of_edges() > 0:
        for u, v, data in graph.edges(data=True):
            deg_v = max(1.0, float(graph.in_degree(v)))
            data["weight"] = float(data["weight"]) / (deg_v ** float(degree_beta))

    valid_seeds = {
        str(k): float(v)
        for k, v in (seeds or {}).items()
        if k and str(k) not in _MEGA_HUB_KEYS and float(v) > 0.0
    }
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
