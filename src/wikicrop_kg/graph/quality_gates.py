"""Stage 5: 5 Cổng kiểm chứng Cypher & Kết nối đồ thị (Global + Domain-Only LCC + Coverage + Grounding + Pesticide Safety)."""

from __future__ import annotations

from collections import deque
from typing import Any

from neo4j import Driver


def _domain_lcc_metrics(driver: Driver, database: str) -> dict[str, Any]:
    """Tính số node domain cô lập và tỷ lệ Largest Connected Component (có cả bản loại trừ hub taxon:plantae)."""
    with driver.session(database=database) as sess:
        nodes = sess.run(
            """
            MATCH (n)
            WHERE any(l IN labels(n) WHERE l IN ['ThucTheCayTrong', 'KhaiNiemMien', 'DuKienNongHoc'])
            RETURN elementId(n) AS id, coalesce(n.taxon_key, '') AS taxon_key
            """
        ).data()
        node_ids = [r["id"] for r in nodes]
        if not node_ids:
            return {
                "domain_isolated_nodes": 0,
                "domain_lcc_ratio": 1.0,
                "domain_node_count": 0,
                "domain_isolated_nodes_excl_plantae": 0,
                "domain_lcc_ratio_excl_plantae": 1.0,
            }

        plantae_ids = {r["id"] for r in nodes if r.get("taxon_key") == "taxon:plantae"}
        node_ids_excl = [nid for nid in node_ids if nid not in plantae_ids]

        adj: dict[str, set[str]] = {nid: set() for nid in node_ids}
        adj_excl: dict[str, set[str]] = {nid: set() for nid in node_ids_excl}
        edges = sess.run(
            """
            MATCH (a)-[r]->(b)
            WHERE any(l IN labels(a) WHERE l IN ['ThucTheCayTrong', 'KhaiNiemMien', 'DuKienNongHoc'])
              AND any(l IN labels(b) WHERE l IN ['ThucTheCayTrong', 'KhaiNiemMien', 'DuKienNongHoc'])
            RETURN elementId(a) AS u, elementId(b) AS v
            """
        ).data()
        for e in edges:
            u, v = e["u"], e["v"]
            if u in adj and v in adj:
                adj[u].add(v)
                adj[v].add(u)
            if u in adj_excl and v in adj_excl:
                adj_excl[u].add(v)
                adj_excl[v].add(u)

        def _compute_lcc(nids: list[str], graph_adj: dict[str, set[str]]) -> tuple[int, float]:
            if not nids:
                return 0, 1.0
            isolated_cnt = sum(1 for nid in nids if len(graph_adj[nid]) == 0)
            visited: set[str] = set()
            max_comp = 0
            for nid in nids:
                if nid in visited:
                    continue
                comp = 0
                q = deque([nid])
                visited.add(nid)
                while q:
                    cur = q.popleft()
                    comp += 1
                    for nxt in graph_adj[cur]:
                        if nxt not in visited:
                            visited.add(nxt)
                            q.append(nxt)
                max_comp = max(max_comp, comp)
            return isolated_cnt, round(max_comp / len(nids), 4)

        isolated, ratio = _compute_lcc(node_ids, adj)
        isolated_excl, ratio_excl = _compute_lcc(node_ids_excl, adj_excl)
        return {
            "domain_isolated_nodes": isolated,
            "domain_lcc_ratio": ratio,
            "domain_node_count": len(node_ids),
            "domain_isolated_nodes_excl_plantae": isolated_excl,
            "domain_lcc_ratio_excl_plantae": ratio_excl,
        }


def run_cypher_quality_gates(
    driver: Driver,
    database: str,
    *,
    expected_page_ids: list[int] | None = None,
    expected_plantdb_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Chạy 5 Cổng kiểm chứng Cypher bắt buộc trên Neo4j."""
    with driver.session(database=database) as sess:
        global_isolated = sess.run(
            "MATCH (n) WHERE COUNT { (n)--() } = 0 RETURN count(n) AS c"
        ).single()["c"]

        ungrounded_facts = sess.run(
            """
            MATCH (f:DuKienNongHoc)
            WHERE NOT (f)-[:CHUNG_MINH_BOI]->(:DoanVanBan)
               OR NOT (f)-[:TAO_BOI]->(:PhienChay)
            RETURN count(f) AS c
            """
        ).single()["c"]

        unsafe_pesticides = sess.run(
            """
            MATCH (p:HuongDanDacTri {generic_untargeted: false})
            WHERE NOT (p)-[:DAC_TRI_CHO]->(:SauBenh)
               OR NOT (p)-[:SU_DUNG_VAT_TU]->(:HoatChatDuongChat|SanPhamVatTu)
            RETURN count(p) AS c
            """
        ).single()["c"]

        missing_pages = 0
        if expected_page_ids:
            missing_pages = sess.run(
                """
                UNWIND $pids AS pid
                OPTIONAL MATCH (t:TaiLieuNguon {page_id: pid})-[:CO_DOAN_VAN]->(u:DoanVanBan)
                WITH pid, count(u) AS uc
                WHERE uc = 0
                RETURN count(pid) AS c
                """,
                pids=expected_page_ids,
            ).single()["c"]

        missing_plantdb = 0
        if expected_plantdb_ids:
            missing_plantdb = sess.run(
                """
                UNWIND $pmids AS pmid
                OPTIONAL MATCH (v:GiongCay {plantdb_id: pmid})
                WITH pmid, count(v) AS vc
                WHERE vc = 0
                RETURN count(pmid) AS c
                """,
                pmids=expected_plantdb_ids,
            ).single()["c"]

    lcc_metrics = _domain_lcc_metrics(driver, database)

    report = {
        "global_isolated_nodes": int(global_isolated),
        "domain_isolated_nodes": int(lcc_metrics["domain_isolated_nodes"]),
        "domain_node_count": int(lcc_metrics["domain_node_count"]),
        "domain_lcc_ratio": float(lcc_metrics["domain_lcc_ratio"]),
        "domain_isolated_nodes_excl_plantae": int(lcc_metrics["domain_isolated_nodes_excl_plantae"]),
        "domain_lcc_ratio_excl_plantae": float(lcc_metrics["domain_lcc_ratio_excl_plantae"]),
        "coverage_missing_pages": int(missing_pages),
        "missing_plantdb_varieties": int(missing_plantdb),
        "ungrounded_facts": int(ungrounded_facts),
        "unsafe_pesticide_guidances": int(unsafe_pesticides),
    }
    report["all_passed"] = (
        report["global_isolated_nodes"] == 0
        and report["domain_isolated_nodes"] == 0
        and report["domain_lcc_ratio"] >= 0.98
        and report["coverage_missing_pages"] == 0
        and report["missing_plantdb_varieties"] == 0
        and report["ungrounded_facts"] == 0
        and report["unsafe_pesticide_guidances"] == 0
    )
    return report
