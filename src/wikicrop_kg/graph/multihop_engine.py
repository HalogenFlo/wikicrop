"""Relation-aware multi-hop path search over a local crop knowledge graph."""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from wikicrop_kg.core.contracts_v711 import (
    JSON_SCHEMAS_V711,
    SYSTEM_PROMPTS_V711,
    EvidencePacket,
    validate_task_payload,
)
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    check_pesticide_safety,
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
)

_DEFAULT_SEMANTICS = Path(__file__).resolve().parents[3] / "data" / "ontology" / "multihop_relation_semantics.json"
_MEGA_HUB_KEYS: frozenset[str] = frozenset({"taxon:plantae", "phanloaisinhhoc:plantae"})


class MultiHopPathEngine:
    """Search a LocalGraphRAGIndex without requiring a graph database round trip."""

    def __init__(self, index: Any, *, neo4j_driver: Any = None, semantics_path: str | Path | None = None,
                 slm_backend: Any = None, hub_cap: int | None = None) -> None:
        self.index = index
        self.neo4j_driver = neo4j_driver
        self.slm_backend = slm_backend
        with Path(semantics_path or _DEFAULT_SEMANTICS).open(encoding="utf-8") as stream:
            self.semantics = json.load(stream)
        if not isinstance(self.semantics, dict) or not isinstance(self.semantics.get("relations"), dict):
            raise TypeError("relation semantics must be a JSON object with relations")
        self.relations: dict[str, dict[str, Any]] = self.semantics["relations"]
        self.hub_cap = hub_cap
        self.nodes: dict[str, dict[str, Any]] = {}
        self.adj: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._load_graph()

    @staticmethod
    def _ident(value: Any) -> str:
        if isinstance(value, dict):
            for key in ("entity_key", "id", "node_id", "key", "name", "local_id"):
                if value.get(key) is not None:
                    return str(value[key])
        return str(value)

    def _load_graph(self) -> None:
        source_nodes = getattr(self.index, "nodes", None)
        if source_nodes is None:
            source_nodes = getattr(self.index, "entities", None)
        if callable(source_nodes):
            source_nodes = source_nodes()
        if isinstance(source_nodes, dict):
            pairs = source_nodes.items()
        elif source_nodes is not None:
            pairs = ((self._ident(node), node) for node in source_nodes)
        else:
            pairs = ()
        for key, data in pairs:
            sk = str(key)
            if sk.lower() in _MEGA_HUB_KEYS:
                continue
            self.nodes[sk] = dict(data) if isinstance(data, dict) else {"value": data}
        source_edges = getattr(self.index, "edges", None)
        if source_edges is None:
            source_edges = getattr(self.index, "relationships", None)
        if callable(source_edges):
            source_edges = source_edges()
        if isinstance(source_edges, dict):
            source_edges = source_edges.values()
        if source_edges is not None:
            for edge in source_edges:
                self._add_edge(edge)
        if not self.adj:
            adjacency = getattr(self.index, "adjacency", None) or getattr(self.index, "adj", None)
            if isinstance(adjacency, dict):
                for src, neighbors in adjacency.items():
                    if isinstance(neighbors, dict):
                        iterator = neighbors.items()
                    else:
                        iterator = ((self._ident(item), item) for item in neighbors)
                    for dst, edge in iterator:
                        if isinstance(edge, dict) and any(k in edge for k in ("rel", "rel_type", "relation", "type")):
                            record = dict(edge)
                            record.setdefault("src", src)
                            record.setdefault("dst", dst)
                        else:
                            record = {"src": src, "dst": dst, "rel": "", "properties": {}}
                        self._add_edge(record)

    def _add_edge(self, edge: Any) -> None:
        if isinstance(edge, dict):
            if edge.get("inferred_page_context") or edge.get("source_quarantined"):
                return
            src = edge.get("src_key", edge.get("src", edge.get("source", edge.get("from"))))
            dst = edge.get("dst_key", edge.get("dst", edge.get("target", edge.get("to"))))
            rel = edge.get("rel_type", edge.get("rel", edge.get("relation", edge.get("type", ""))))
            props = edge.get("props", edge.get("properties", edge))
            if isinstance(props, dict) and (props.get("inferred_page_context") or props.get("source_quarantined")):
                return
        else:
            try:
                src, dst, rel = edge[:3]
            except (TypeError, ValueError):
                return
            props = edge[3] if len(edge) > 3 and isinstance(edge[3], dict) else {}
            if props.get("inferred_page_context") or props.get("source_quarantined"):
                return
        if src is None or dst is None:
            return
        a, b = self._ident(src), self._ident(dst)
        if a == b or a.lower() in _MEGA_HUB_KEYS or b.lower() in _MEGA_HUB_KEYS:
            return
        self.nodes.setdefault(a, {})
        self.nodes.setdefault(b, {})
        relation = str(rel)
        edge_sig = (a, b, relation)
        if not hasattr(self, "_seen_edges"):
            self._seen_edges: set[tuple[str, str, str]] = set()
        if edge_sig in self._seen_edges:
            return
        self._seen_edges.add(edge_sig)
        edge_data = {"src": a, "dst": b, "rel": relation, "properties": dict(props) if isinstance(props, dict) else {}}
        self.adj[a].append(edge_data)
        self.adj[b].append({**edge_data, "reverse": True})

    def _neighbors(self, node: str, *, allow_nontransit: bool = True) -> Iterable[tuple[str, dict[str, Any], bool]]:
        for edge in self.adj.get(node, ()):
            relation = self.relations.get(edge["rel"], {})
            if not allow_nontransit and not relation.get("transit", False):
                continue
            reverse = bool(edge.get("reverse"))
            yield (edge["src"] if reverse else edge["dst"], edge, reverse)

    def _degree_limit(self, anchors: set[str]) -> int:
        if self.hub_cap is not None:
            return max(1, int(self.hub_cap))
        degrees = sorted(
            deg
            for n in self.nodes
            if n not in anchors and (deg := len(self.adj.get(n, ()))) > 0
        )
        if not degrees:
            return max(1, int(self.semantics.get("default_hub_cap", 140)))
        at = min(len(degrees) - 1, math.ceil(float(self.semantics.get("hub_degree_percentile", .99)) * len(degrees)) - 1)
        return max(1, degrees[max(0, at)])

    def _path_cost(self, path: dict[str, Any], degree_max: int, coattr: float | None = None) -> float:
        degrees = [len(self.adj.get(node, ())) for node in path["nodes"][1:-1]]
        norm = math.log1p(max(1, degree_max))
        dcost = sum(math.log1p(deg) / norm for deg in degrees)
        deg_lambda = float(self.semantics.get("degree_penalty_lambda", 1.2))
        weak_rels = set(self.semantics.get("weak_coattr_relations") or ())
        coattr_w = float(self.semantics.get("coattr_penalty", 2.5)) if coattr is None else float(coattr)
        weak_count = sum(1 for edge in path["edges"] if edge["rel"] in weak_rels)
        return (
            sum(float(self.relations.get(edge["rel"], {}).get("weight", 1.0)) for edge in path["edges"])
            + deg_lambda * dcost
            + coattr_w * weak_count
        )

    def _node_has_role(self, node: str, role: str) -> bool:
        prefixes = {
            "chemical": ("sanphamvattu:", "hoatchatduongchat:"),
            "active": ("hoatchatduongchat:",),
            "product": ("sanphamvattu:",),
            "pest": ("saubenh:",),
        }
        key = str(node).lower()
        if key.startswith(prefixes.get(role, ())):
            return True
        data = self.nodes.get(node, {})
        labels = data.get("labels") or data.get("label") or data.get("sub_label") or []
        if isinstance(labels, str):
            labels = [labels]
        role_labels = {
            "chemical": {"SanPhamVatTu", "HoatChatDuongChat"},
            "active": {"HoatChatDuongChat"},
            "product": {"SanPhamVatTu"},
            "pest": {"SauBenh"},
        }
        return bool(set(labels).intersection(role_labels.get(role, set())))

    def _chemical_role_is_terminal(self, path: dict[str, Any]) -> bool:
        nodes = path.get("nodes") or []
        edges = path.get("edges") or []
        prior_pest = False
        for index, node in enumerate(nodes):
            if self._node_has_role(node, "chemical"):
                incoming_rel = str(edges[index - 1].get("rel") or "") if index else ""
                if prior_pest or incoming_rel in {"DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CHUA_HOAT_CHAT"}:
                    return True
            if self._node_has_role(node, "pest"):
                prior_pest = True
        return False

    def _search(self, starts: Iterable[str], *, targets: set[str] | None, min_hops: int, max_hops: int,
                beam: int, transit_only: bool, blocked_hubs: bool = False,
                step_constraints: list[set[tuple[str, str]]] | None = None,
                coattr_penalty: float | None = None) -> tuple[list[dict[str, Any]], bool]:
        starts = [self._ident(s) for s in starts]
        anchor_set = set(starts) | (targets or set())
        cap = self._degree_limit(anchor_set)
        degree_max = max((len(v) for v in self.adj.values()), default=1)
        frontier = [{"nodes": [s], "edges": []} for s in starts if s in self.nodes]
        found: list[dict[str, Any]] = []
        seen_paths: set[tuple[tuple[str, ...], tuple[tuple[str, bool], ...]]] = set()
        truncated = False
        for depth in range(1, max_hops + 1):
            allowed_at_depth = (
                step_constraints[depth - 1]
                if step_constraints is not None and depth - 1 < len(step_constraints)
                else None
            )
            candidates: list[dict[str, Any]] = []
            for path in frontier:
                here = path["nodes"][-1]
                has_prior_chua_hoat_chat = any(
                    str(e.get("rel") or "") == "CHUA_HOAT_CHAT" for e in path["edges"]
                )
                chemical_terminal = self._chemical_role_is_terminal(path)
                for nxt, edge, reverse in self._neighbors(here, allow_nontransit=True):
                    if allowed_at_depth is not None:
                        dir_tok = "in" if reverse else "out"
                        if (edge["rel"], dir_tok) not in allowed_at_depth and (edge["rel"], "both") not in allowed_at_depth:
                            continue
                    if transit_only and not self.relations.get(edge["rel"], {}).get("transit", False):
                        continue
                    if edge["rel"] == "CHUA_HOAT_CHAT" and reverse and (
                        has_prior_chua_hoat_chat or chemical_terminal or self._node_has_role(here, "active")
                    ):
                        continue
                    if chemical_terminal and (
                        has_prior_chua_hoat_chat
                        or edge["rel"] != "CHUA_HOAT_CHAT"
                        or reverse
                    ):
                        continue
                    if nxt in path["nodes"]:
                        continue
                    if (
                        blocked_hubs
                        and nxt not in anchor_set
                        and edge["rel"] not in {"TRUYEN_BOI", "DAC_TRI_CHO"}
                        and len(self.adj.get(nxt, ())) > cap
                    ):
                        truncated = True
                        continue
                    step = {"rel": edge["rel"], "src": here, "dst": nxt, "reverse": reverse,
                            "properties": edge.get("properties", {})}
                    new = {"nodes": [*path["nodes"], nxt], "edges": [*path["edges"], step]}
                    if depth >= min_hops and (targets is None or nxt in targets):
                        sig = (tuple(new["nodes"]), tuple((e["rel"], bool(e["reverse"])) for e in new["edges"]))
                        if sig not in seen_paths:
                            seen_paths.add(sig)
                            new["cost"] = self._path_cost(new, degree_max, coattr_penalty)
                            found.append(new)
                    if depth < max_hops:
                        candidates.append(new)
            candidates.sort(
                key=lambda item: self._path_cost(item, degree_max, coattr_penalty)
                + (4.0 * sum(1 for edge in item["edges"] if edge["rel"] in {"BAO_GOM", "THUOC_PHAN_LOAI"}) if transit_only else 0.0)
            )
            if len(candidates) > beam:
                truncated = True
                frontier = candidates[:beam]
            else:
                frontier = candidates
            if not frontier:
                break
        found.sort(key=lambda item: item["cost"])
        return found, truncated

    @staticmethod
    def _format_path_chain(path: dict[str, Any]) -> str:
        nodes = path.get("nodes") or []
        edges = path.get("edges") or []
        if not nodes or not edges or len(nodes) != len(edges) + 1:
            return " -> ".join(str(n) for n in nodes)
        parts = [str(nodes[0])]
        for edge, nxt in zip(edges, nodes[1:]):
            rel = str(edge.get("rel") or "")
            arrow = f"<-[{rel}]-" if edge.get("reverse") else f"-[{rel}]->"
            parts.append(f" {arrow} {nxt}")
        return "".join(parts)

    def _select(self, query: str, anchors: list[str], paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(paths) <= 1 or self.slm_backend is None or not (query or "").strip():
            return paths
        candidates = [{"path_id": f"P{i}", "chain": self._format_path_chain(p)} for i, p in enumerate(paths, 1)]
        payload = {"query": query, "anchors": anchors, "candidates": candidates}
        backend = self.slm_backend
        try:
            if hasattr(backend, "generate"):
                raw, status, _ = backend.generate(SYSTEM_PROMPTS_V711["select_metapath"], json.dumps(payload, ensure_ascii=False),
                                                   json_mode=True, json_schema=JSON_SCHEMAS_V711["select_metapath"])
                if status != "ok" or not raw:
                    return paths
                choice = json.loads(raw)
            elif callable(backend):
                choice = backend(SYSTEM_PROMPTS_V711["select_metapath"], JSON_SCHEMAS_V711["select_metapath"], payload)
            else:
                return paths
            if isinstance(choice, str):
                choice = json.loads(choice)
            if not isinstance(choice, dict):
                return paths
            path_id = choice.get("path_id")
            valid, _ = validate_task_payload(
                "select_metapath", json.dumps(payload, ensure_ascii=False), json.dumps(choice, ensure_ascii=False)
            )
            if not valid or choice.get("op") not in {"CHAIN", "BRIDGE", "INTERSECTION"}:
                return paths
            if path_id == "NONE":
                return []
            if not isinstance(path_id, str) or not path_id.startswith("P"):
                return paths
            idx = int(path_id[1:]) - 1
            return [paths[idx]] if 0 <= idx < len(paths) else paths
        except Exception:  # noqa: BLE001 - backend failures must fail closed to deterministic paths
            return paths

    def find_chain_paths(self, anchor: str, *, targets: Iterable[str] | None = None, query: str = "",
                         min_hops: int = 2, max_hops: int = 5, beam: int = 64,
                         metapaths: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        if not 1 <= min_hops <= max_hops <= 5:
            raise ValueError("chain hop bounds must satisfy 1 <= min_hops <= max_hops <= 5")
        target_set = {self._ident(t) for t in targets} if targets is not None else None
        if metapaths:
            paths: list[dict[str, Any]] = []
            truncated = False
            seen_sigs: set[tuple[tuple[str, ...], tuple[tuple[str, bool], ...]]] = set()
            for meta in metapaths:
                steps = meta.get("steps") or []
                if not steps or not (min_hops <= len(steps) <= max_hops):
                    continue
                constraints = [{(str(st.get("rel") or ""), str(st.get("dir") or "both"))} for st in steps]
                m_paths, m_trunc = self._search(
                    [anchor], targets=target_set, min_hops=len(steps), max_hops=len(steps),
                    beam=max(1, beam), transit_only=False, blocked_hubs=True,
                    step_constraints=constraints,
                )
                truncated |= m_trunc
                m_note = str(meta.get("epistemic_note_vi") or "").strip()
                for p in m_paths:
                    sig = (tuple(p["nodes"]), tuple((e["rel"], bool(e["reverse"])) for e in p["edges"]))
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)
                    if m_note:
                        p["epistemic_note_vi"] = m_note
                    paths.append(p)
            paths.sort(key=lambda item: float(item.get("cost") or 0.0))
        else:
            paths, truncated = self._search([anchor], targets=target_set, min_hops=min_hops, max_hops=max_hops,
                                            beam=max(1, beam), transit_only=False, blocked_hubs=True)
        return {"paths": self._select(query, [self._ident(anchor)], paths), "truncated": truncated}

    def _filter_metapaths(self, paths: list[dict[str, Any]], metapaths: list[dict[str, Any]]) -> list[dict[str, Any]]:
        valid = []
        seen_sigs: set[tuple[tuple[str, ...], tuple[tuple[str, bool], ...]]] = set()
        for meta in metapaths:
            steps = meta.get("steps", [])
            m_note = str(meta.get("epistemic_note_vi") or "").strip()
            for path in paths:
                if len(path["edges"]) != len(steps):
                    continue
                if all(s.get("rel") == e["rel"] and (e["dir"] == "both" or bool(s.get("reverse")) == (e["dir"] == "in"))
                       for s, e in zip(path["edges"], steps)):
                    sig = (tuple(path["nodes"]), tuple((e["rel"], bool(e["reverse"])) for e in path["edges"]))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        if m_note:
                            path["epistemic_note_vi"] = m_note
                        valid.append(path)
        return valid

    def find_bridge_paths(self, anchors: Iterable[str], *, min_hops: int = 2, max_hops: int = 5,
                          beam: int = 64, coattr_penalty: float | None = None) -> dict[str, Any]:
        anchor_list = list(dict.fromkeys(self._ident(a) for a in anchors))
        if len(anchor_list) < 2:
            raise ValueError("bridge search requires at least two anchors")
        if not 2 <= min_hops <= max_hops <= 5:
            raise ValueError("bridge hop bounds must satisfy 2 <= min_hops <= max_hops <= 5")
        all_paths: list[dict[str, Any]] = []
        truncated = False
        for left, right in itertools.combinations(anchor_list, 2):
            paths, was_truncated = self._search([left], targets={right}, min_hops=min_hops,
                                                max_hops=max_hops, beam=max(1, beam), transit_only=True,
                                                blocked_hubs=False, coattr_penalty=coattr_penalty)
            truncated |= was_truncated
            all_paths.extend(paths)
        degree_max = max((len(v) for v in self.adj.values()), default=1)
        grouping_relations = {"BAO_GOM", "THUOC_PHAN_LOAI"}
        for path in all_paths:
            path["cost"] = self._path_cost(path, degree_max, coattr_penalty) + 4.0 * sum(
                1 for edge in path["edges"] if edge["rel"] in grouping_relations
            )
        all_paths.sort(key=lambda p: p["cost"])
        return {"paths": all_paths, "truncated": truncated, "hub_cap": self._degree_limit(set(anchor_list))}

    def find_branch_intersection(self, branches: Iterable[dict[str, Any] | Iterable[str]], *, beam: int = 64) -> dict[str, Any]:
        branch_paths: list[list[dict[str, Any]]] = []
        truncated = False
        anchors = set()
        for branch in branches:
            if isinstance(branch, dict):
                anchor = branch.get("anchor")
                depths = branch.get("depths") or [branch.get("depth", 2)]
            else:
                values = list(branch)
                anchor, depths = values[0], values[1:]
            depth_ints = sorted({int(d) for d in depths})
            if not depth_ints or any(not (1 <= d <= 5) for d in depth_ints):
                raise ValueError("branch intersection depths must satisfy 1 <= depth <= 5")
            anchor = self._ident(anchor)
            anchors.add(anchor)
            depth_set = set(depth_ints)
            result, was_truncated = self._search([anchor], targets=None, min_hops=depth_ints[0],
                                                 max_hops=depth_ints[-1], beam=max(1, beam),
                                                 transit_only=False, blocked_hubs=True)
            truncated |= was_truncated
            paths = sorted(
                [p for p in result if len(p.get("edges") or []) in depth_set],
                key=lambda p: float(p.get("cost") or 0.0),
            )
            branch_paths.append(paths)
        if len(branch_paths) < 2:
            return {"targets": [], "truncated": truncated, "hub_cap": self._degree_limit(anchors)}
        target_sets = [{p["nodes"][-1] for p in group} for group in branch_paths]
        common = set.intersection(*target_sets) if target_sets else set()
        witnesses = {target: [next(p for p in group if p["nodes"][-1] == target) for group in branch_paths]
                     for target in sorted(common)}
        return {"targets": sorted(common), "witness_paths": witnesses, "truncated": truncated,
                "hub_cap": self._degree_limit(anchors)}

    def _display_name(self, node_key: str) -> str:
        data = self.nodes.get(node_key, {})
        for field in ("ten", "name", "name_vi", "title"):
            value = str(data.get(field) or "").strip()
            if value:
                return value
        return node_key.rsplit(":", 1)[-1].replace("_", " ")

    def render_multihop_proof_chains(self, paths: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
        rendered = []
        for path in paths:
            claims = []
            notes = []
            mp_note = str(path.get("epistemic_note_vi") or "").strip()
            if mp_note:
                notes.append(mp_note)
            for edge in path.get("edges", []):
                rel = self.relations.get(edge["rel"], {})
                template = rel.get("reverse_vi" if edge.get("reverse") else "forward_vi", "{src} —{rel}→ {dst}")
                claim = template.format(
                    src=self._display_name(edge["src"]),
                    dst=self._display_name(edge["dst"]),
                    rel=edge["rel"],
                )
                claims.append({"startNode": edge["src"], "endNode": edge["dst"], "relation": edge["rel"], "text_vi": claim})
                if not rel.get("inherit_traits", False):
                    note = str(rel.get("epistemic_note_vi") or "Quan hệ này không cho phép suy diễn kế thừa đặc tính giữa hai nút.")
                    if note not in notes:
                        notes.append(note)
            rendered.append({"nodes": list(path.get("nodes", [])), "claims": claims, "cost": path.get("cost"),
                             "epistemic_notes": notes})
        return rendered

    def to_evidence_packet(self, paths: Iterable[dict[str, Any]], *, mode: str = "multihop", truncated: bool = False) -> EvidencePacket:
        path_list = list(paths)
        rendered = self.render_multihop_proof_chains(path_list)
        notes = list(dict.fromkeys(note for path in rendered for note in path["epistemic_notes"]))
        flags: list[str] = []
        host_crops = sorted({str(self.nodes.get(node, {}).get("host_crop")) for path in path_list for node in path["nodes"]
                             if self.nodes.get(node, {}).get("host_crop")})
        sections = [{"section_id": f"MH{i}", "startNode": p["nodes"][0] if p["nodes"] else "",
                     "endNode": p["nodes"][-1] if p["nodes"] else "", "claims": p["claims"],
                     "epistemic_note_vi": " ".join(p["epistemic_notes"])} for i, p in enumerate(rendered, 1)]
        if host_crops:
            sections.append({"section_id": "host_crop_tracking", "host_crops": host_crops})
        for path in path_list:
            for node in path.get("nodes", []):
                data = self.nodes.get(node, {})
                labels = data.get("labels") or data.get("label") or data.get("sub_label") or []
                if isinstance(labels, str):
                    labels = [labels]
                if not any(label in {"SanPhamVatTu", "HoatChatDuongChat"} for label in labels):
                    continue
                cand_names = [
                    str(v).strip()
                    for v in (data.get("ten"), data.get("name"), data.get("name_vi"), data.get("entity_key"), node)
                    if v and str(v).strip()
                ]
                has_guidance = bool(
                    data.get("target_pests")
                    or data.get("target_pest_names")
                    or data.get("target_pest_keys")
                    or data.get("generic_untargeted")
                    or data.get("fact_type") == "HuongDanDacTri"
                )
                if has_guidance:
                    safe, findings = check_pesticide_safety(data)
                    if not safe or findings:
                        flags.extend(str(f.get("code", "pesticide_safety_review")) for f in findings)
                else:
                    enriched_data = dict(data)
                    if not enriched_data.get("materials") and not enriched_data.get("product_names") and not enriched_data.get("active_ingredient_names"):
                        enriched_data["materials"] = cand_names
                    reg = assess_pesticide_regulatory_status(enriched_data)
                    banned = list(reg.get("banned_materials") or ()) or detect_banned_bvtv_materials(cand_names)
                    if banned:
                        flags.append("BANNED_OR_WITHDRAWN_VN_PESTICIDE")
                        warn = format_banned_bvtv_warning({**enriched_data, "regulatory_status": "banned_or_withdrawn_vn", "banned_materials": banned})
                        if warn and warn not in notes:
                            notes.append(warn)
        return EvidencePacket(mode=mode, truncated=bool(truncated), paths=rendered, sections=sections,
                              safety_flags=list(dict.fromkeys(flags)), epistemic_notes=notes)

    def enrich_neo4j(self, node_ids: Iterable[str], *, database: str | None = None) -> list[dict[str, Any]]:
        """Optional parameterized relationship enrichment; no user values enter query text."""
        if self.neo4j_driver is None:
            return []
        ids_list = [str(x) for x in node_ids if x]
        if not ids_list:
            return []
        query = (
            "MATCH (a)-[r]->(b) "
            "WHERE (coalesce(a.entity_key, a.crop_key, a.variety_key, a.concept_key, a.taxon_key, a.key, a.id) IN $ids "
            "OR coalesce(b.entity_key, b.crop_key, b.variety_key, b.concept_key, b.taxon_key, b.key, b.id) IN $ids) "
            "AND coalesce(r.inferred_page_context, false) = false "
            "AND coalesce(r.source_quarantined, false) = false "
            "RETURN coalesce(a.entity_key, a.crop_key, a.variety_key, a.concept_key, a.taxon_key, a.key, a.id) AS src, "
            "type(r) AS rel, "
            "coalesce(b.entity_key, b.crop_key, b.variety_key, b.concept_key, b.taxon_key, b.key, b.id) AS dst "
            "LIMIT $limit"
        )
        sess_kwargs = {"database": database} if database else {}
        with self.neo4j_driver.session(**sess_kwargs) as session:
            result = session.run(query, ids=ids_list, limit=max(1, len(self.nodes)))
            return [dict(record) for record in result]

