"""Stage 5: 5 Cổng kiểm chứng Cypher & Kết nối đồ thị (Global + Domain-Only LCC + Coverage + Grounding + Pesticide Safety)."""

from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from neo4j import Driver

from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed
from wikicrop_kg.graph.v53_remediation import _RANK_ORDER, _taxon_rank_from_key_or_node


def _domain_lcc_metrics(driver: Driver, database: str) -> dict[str, Any]:
    """Tính số node domain cô lập và tỷ lệ Largest Connected Component (có cả bản loại trừ hub taxon:plantae)."""
    with driver.session(database=database) as sess:
        nodes = sess.run(
            """
            MATCH (n)
            WHERE any(l IN labels(n) WHERE l IN ['ThucTheCayTrong', 'KhaiNiemMien', 'DuKienNongHoc'])
            RETURN elementId(n) AS id, coalesce(n.entity_key, n.taxon_key, '') AS taxon_key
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

        plantae_ids = {
            r["id"]
            for r in nodes
            if r.get("taxon_key") in {"taxon:plantae", "phanloaisinhhoc:plantae"}
        }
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

        missing_evidence_offsets = sess.run(
            """
            MATCH (:DuKienNongHoc)-[r:CHUNG_MINH_BOI]->(:DoanVanBan)
            WHERE r.char_start IS NULL OR r.char_end IS NULL OR r.char_end <= r.char_start
            RETURN count(r) AS c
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
        "missing_evidence_offsets": int(missing_evidence_offsets),
        "unsafe_pesticide_guidances": int(unsafe_pesticides),
    }
    report["all_passed"] = (
        report["global_isolated_nodes"] == 0
        and report["domain_isolated_nodes"] == 0
        and report["domain_lcc_ratio"] >= 0.98
        and report["domain_isolated_nodes_excl_plantae"] == 0
        and report["domain_lcc_ratio_excl_plantae"] >= 0.98
        and report["coverage_missing_pages"] == 0
        and report["missing_plantdb_varieties"] == 0
        and report["ungrounded_facts"] == 0
        and report["missing_evidence_offsets"] == 0
        and report["unsafe_pesticide_guidances"] == 0
    )
    return report


def evaluate_bundle_quality_gates(
    bundle: Any,
    *,
    expected_page_ids: list[int] | None = None,
    expected_plantdb_ids: list[str] | None = None,
    waivers_path: Path | None = None,
) -> dict[str, Any]:
    """Đánh giá đầy đủ cổng chất lượng v5.3 trực tiếp trên GraphBundle offline (dùng chung cho index & load-neo4j)."""
    entity_nodes_excl: set[tuple[str, str]] = (
        {("CayTrong", c["crop_key"]) for c in bundle.crops}
        | {("GiongCay", v["variety_key"]) for v in bundle.varieties}
        | {("NhomCay", g["key"]) for g in bundle.crop_groups}
        | {("PhanNhomGiong", s["key"]) for s in bundle.variety_subgroups}
        | {("PhanLoaiSinhHoc", t["taxon_key"]) for t in bundle.taxa if t["taxon_key"] != "taxon:plantae"}
        | {(c["sub_label"], c["concept_key"]) for c in bundle.concepts}
    )
    fact_nodes: set[tuple[str, str]] = (
        {("QuanSatTinhTrang", o["fact_id"]) for o in bundle.observations}
        | {("HuongDanDacTri", p["fact_id"]) for p in bundle.pesticide_guidances}
        | {("BuocCanhTac", s["fact_id"]) for s in bundle.cultivation_steps}
    )
    domain_nodes_excl = entity_nodes_excl | fact_nodes

    all_nodes: set[tuple[str, str]] = (
        domain_nodes_excl
        | ({("PhanLoaiSinhHoc", "taxon:plantae")} if any(t["taxon_key"] == "taxon:plantae" for t in bundle.taxa) else set())
        | {("TaiLieuNguon", str(p["page_id"])) for p in bundle.pages}
        | {("DoanVanBan", u["unit_id"]) for u in bundle.text_units}
        | {("TheLoaiWiki", c["name"]) for c in bundle.categories}
        | {("PhienChay", r["run_id"]) for r in bundle.runs}
        | {("CongDong", cm["community_key"]) for cm in bundle.communities}
    )

    adj_global: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in all_nodes}
    adj_dom_excl: dict[tuple[str, str], set[tuple[str, str]]] = {n: set() for n in domain_nodes_excl}

    evidenced_facts: set[str] = set()
    prov_facts: set[str] = set()
    pest_with_target: set[str] = set()
    pest_with_material: set[str] = set()
    taxon_parents: dict[str, set[str]] = defaultdict(set)
    taxon_rank_violations = 0
    schema_violations = 0
    edges_without_quote_or_provenance = 0
    missing_evidence_offsets = 0
    non_rel_labels = {
        "TaiLieuNguon",
        "DoanVanBan",
        "TheLoaiWiki",
        "PhienChay",
        "QuanSatTinhTrang",
        "HuongDanDacTri",
        "BuocCanhTac",
        "CongDong",
    }
    taxa_by_key = {t["taxon_key"]: t for t in bundle.taxa}

    for e in bundle.edges:
        u = (str(e["src_label"]), str(e["src_key"]))
        v = (str(e["dst_label"]), str(e["dst_key"]))
        rt = str(e["rel_type"])
        props = e.get("props") or {}

        if u in adj_global and v in adj_global:
            adj_global[u].add(v)
            adj_global[v].add(u)
        if u in adj_dom_excl and v in adj_dom_excl:
            adj_dom_excl[u].add(v)
            adj_dom_excl[v].add(u)

        if rt == "CHUNG_MINH_BOI" and e["dst_label"] == "DoanVanBan":
            evidenced_facts.add(str(e["src_key"]))
            cs_off, ce_off = props.get("char_start"), props.get("char_end")
            if cs_off is None or ce_off is None or int(ce_off) <= int(cs_off):
                missing_evidence_offsets += 1
        elif rt == "TAO_BOI" and e["dst_label"] == "PhienChay":
            prov_facts.add(str(e["src_key"]))
        elif rt == "DAC_TRI_CHO" and e["src_label"] == "HuongDanDacTri":
            pest_with_target.add(str(e["src_key"]))
        elif rt == "SU_DUNG_VAT_TU" and e["src_label"] == "HuongDanDacTri":
            pest_with_material.add(str(e["src_key"]))
        elif rt == "BAO_GOM" and e["src_label"] == "PhanLoaiSinhHoc" and e["dst_label"] == "PhanLoaiSinhHoc":
            sk, dk = str(e["src_key"]), str(e["dst_key"])
            taxon_parents[dk].add(sk)
            sr = _taxon_rank_from_key_or_node(sk, taxa_by_key.get(sk))
            dr = _taxon_rank_from_key_or_node(dk, taxa_by_key.get(dk))
            if sr in _RANK_ORDER and dr in _RANK_ORDER and _RANK_ORDER[sr] >= _RANK_ORDER[dr]:
                taxon_rank_violations += 1

        if e["src_label"] not in non_rel_labels and e["dst_label"] not in non_rel_labels and rt != "CHUNG_MINH_BOI":
            if not is_domain_rel_allowed(rt, str(e["src_label"]), str(e["dst_label"])):
                schema_violations += 1
            if not str(props.get("quote") or "").strip() and not str(props.get("provenance") or "").strip():
                edges_without_quote_or_provenance += 1

    # Kiểm tra node PhanLoaiSinhHoc clade / sai bậc
    clade_names = {
        "plantae", "angiospermae", "angiosperms", "magnoliophyta", "eudicots",
        "monocots", "commelinids", "rosids", "fabids", "malvids", "asterids",
        "lamiids", "campanulids", "tracheophyta", "spermatophyta",
    }
    for t in bundle.taxa:
        tk = str(t["taxon_key"])
        if tk == "taxon:plantae":
            continue
        nm = str(t.get("ten") or "").strip().lower()
        rk = _taxon_rank_from_key_or_node(tk, t)
        if nm in clade_names or (nm.endswith("ales") and rk != "bo") or (nm.endswith("aceae") and rk != "ho") or (rk == "loai" and len(nm.split()) < 2):
            taxon_rank_violations += 1

    taxa_with_multiple_parents = sum(1 for ps in taxon_parents.values() if len(ps) > 1)

    global_isolated = sum(1 for deg in adj_global.values() if len(deg) == 0)
    dom_isolated_excl = sum(1 for deg in adj_dom_excl.values() if len(deg) == 0)
    max_comp = 0
    visited: set[tuple[str, str]] = set()
    for n in domain_nodes_excl:
        if n in visited:
            continue
        comp_sz = 0
        q = deque([n])
        visited.add(n)
        while q:
            cur = q.popleft()
            comp_sz += 1
            for nxt in adj_dom_excl[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        max_comp = max(max_comp, comp_sz)
    dom_lcc_ratio_excl = round(max_comp / len(domain_nodes_excl), 4) if domain_nodes_excl else 1.0

    all_fact_ids = {k for _, k in fact_nodes}
    ungrounded_facts = sum(1 for fid in all_fact_ids if fid not in evidenced_facts or fid not in prov_facts)
    unsafe_active_pesticides = sum(
        1
        for pg in bundle.pesticide_guidances
        if not pg.get("generic_untargeted")
        and (pg["fact_id"] not in pest_with_target or pg["fact_id"] not in pest_with_material)
    )

    page_units_cnt: dict[int, int] = defaultdict(int)
    for u in bundle.text_units:
        page_units_cnt[int(u["page_id"])] += 1
    missing_pages = sum(1 for pid in (expected_page_ids or []) if page_units_cnt.get(int(pid), 0) == 0)

    present_plantdb = {str(v.get("plantdb_id") or "") for v in bundle.varieties if v.get("plantdb_id")}
    missing_plantdb = sum(1 for pm in (expected_plantdb_ids or []) if str(pm) not in present_plantdb)

    waived_t3: dict[tuple[str, int | None, str], str] = {}
    if waivers_path and waivers_path.exists():
        wdata = json.loads(waivers_path.read_text(encoding="utf-8"))
        for item in wdata.get("tier3_waivers") or []:
            key_w = (
                str(item.get("code") or ""),
                int(item["page_id"]) if item.get("page_id") is not None else None,
                str(item.get("fact_id") or ""),
            )
            waived_t3[key_w] = str(item.get("resolution") or "")

    facts_by_pid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    facts_by_id: dict[str, dict[str, Any]] = {}
    for row in (*bundle.observations, *bundle.pesticide_guidances, *bundle.cultivation_steps):
        fid_r = str(row.get("fact_id") or "")
        facts_by_id[fid_r] = row
        m_pid = re.match(r"^(?:obs|pest|step):blk:(\d+):", fid_r)
        if m_pid:
            facts_by_pid[int(m_pid.group(1))].append(row)

    quarantined_fact_ids = {
        *(o["fact_id"] for o in bundle.observations if o.get("source_quarantined")),
        *(p["fact_id"] for p in bundle.pesticide_guidances if p.get("source_quarantined")),
        *(s["fact_id"] for s in bundle.cultivation_steps if s.get("source_quarantined")),
    }
    unwaived_tier3 = 0
    for item in bundle.triage_queue.tier3_blocking:
        code = str(item.get("code") or "")
        pid_i = int(item["page_id"]) if item.get("page_id") is not None else None
        fid = str(item.get("fact_id") or "")
        w_res = waived_t3.get((code, pid_i, fid))
        if w_res is None:
            w_res = waived_t3.get((code, pid_i, ""))
        if w_res is not None:
            if code == "OCR_TEMPERATURE_ARTIFACT":
                fact_row = facts_by_id.get(fid, {}) if fid else {}
                if fid and fact_row.get("ocr_temp_suspect"):
                    continue
                if fid and w_res.startswith("repaired_numeric_value") and fact_row and not fact_row.get("ocr_temp_suspect"):
                    continue
                if not fid and pid_i is not None and any(f.get("ocr_temp_suspect") for f in facts_by_pid.get(pid_i, [])):
                    continue
            elif pid_i is not None:
                p_facts = facts_by_pid.get(pid_i, [])
                if all(f.get("source_quarantined") for f in p_facts):
                    continue
        if fid and fid in quarantined_fact_ids:
            continue
        unwaived_tier3 += 1

    report = {
        "global_isolated_nodes": int(global_isolated),
        "domain_entity_count_excl_plantae": len(entity_nodes_excl),
        "domain_total_nodes_incl_facts_excl_plantae": len(domain_nodes_excl),
        "domain_isolated_nodes_excl_plantae": int(dom_isolated_excl),
        "domain_lcc_ratio_excl_plantae": float(dom_lcc_ratio_excl),
        "coverage_missing_pages": int(missing_pages),
        "missing_plantdb_varieties": int(missing_plantdb),
        "ungrounded_facts": int(ungrounded_facts),
        "unsafe_active_pesticide_guidances": int(unsafe_active_pesticides),
        "taxon_rank_violations": int(taxon_rank_violations),
        "taxa_with_multiple_parents": int(taxa_with_multiple_parents),
        "schema_violations": int(schema_violations),
        "edges_without_quote_or_provenance": int(edges_without_quote_or_provenance),
        "missing_evidence_offsets": int(missing_evidence_offsets),
        "unwaived_tier3_blocking": int(unwaived_tier3),
    }
    report["all_passed"] = (
        report["global_isolated_nodes"] == 0
        and report["domain_isolated_nodes_excl_plantae"] == 0
        and report["domain_lcc_ratio_excl_plantae"] >= 0.98
        and report["coverage_missing_pages"] == 0
        and report["missing_plantdb_varieties"] == 0
        and report["ungrounded_facts"] == 0
        and report["missing_evidence_offsets"] == 0
        and report["unsafe_active_pesticide_guidances"] == 0
        and report["taxon_rank_violations"] == 0
        and report["taxa_with_multiple_parents"] == 0
        and report["schema_violations"] == 0
        and report["edges_without_quote_or_provenance"] == 0
        and report["unwaived_tier3_blocking"] == 0
    )
    return report
