"""Kiểm tra toàn vẹn Benchmark-300 v2 (100% từ dữ liệu thô Stage-1, 2/3-hop xuyên trang thực sự, 0 query-echo, tách hoàn toàn dev/held_out_test)."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.eval_benchmark_300 import _compact_match_key, _unit_matches_text

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex

_ALLOWED_SOURCES = frozenset({
    "raw_text_single_page",
    "raw_text_cross_page_2hop",
    "raw_text_cross_page_3hop",
    "raw_text_multi_page_global",
    "real_domain_adversarial",
})


def test_benchmark_300_v2_source_grounding_coverage_and_split():
    v2_path = Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl")
    assert v2_path.exists()
    items = [json.loads(ln) for ln in v2_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(items) == 300
    assert len({it["id"] for it in items}) == 300
    assert len({norm_vi_key(it["query"]) for it in items}) == 300

    idx = LocalGraphRAGIndex(Path("data/graphrag_index_v53"))
    tu_by_id = {u["unit_id"]: u for u in idx.text_units}

    distinct_pages: set[int] = set()
    dev_all_pages: set[int] = set()
    test_all_pages: set[int] = set()
    split_counts = Counter()
    held_hop_counts = Counter()
    tmpl_counts = Counter()

    for it in items:
        q = it["query"]
        qn = norm_vi_key(q)
        assert "wikicrop" not in q.lower(), f"System name leak in query {it['id']}: {q}"
        assert "LIMIT" not in (it.get("cypher_v5") or "").upper(), f"Arbitrary LIMIT in {it['id']}"
        assert it.get("split") in {"dev", "held_out_test"}
        assert it.get("construction_source") in _ALLOWED_SOURCES, f"Unexpected source in {it['id']}: {it.get('construction_source')}"
        assert it.get("construction_source") != "kg_fact_grounded"
        assert len(str(it.get("ground_truth") or "").strip()) >= 25

        tmpl = re.sub(r'"[^"]+"', "X", q)[:70]
        tmpl_counts[tmpl] += 1

        split_counts[it["split"]] += 1
        if it["split"] == "held_out_test":
            held_hop_counts[it["hop"]] += 1

        ledger = it.get("review_ledger") or {}
        assert ledger.get("source_stage1_only") is True
        assert "automated_checks_passed" in ledger

        pids = [int(p) for p in (it.get("page_ids") or [])]
        distinct_pages.update(pids)
        if it["split"] == "dev":
            dev_all_pages.update(pids)
        else:
            test_all_pages.update(pids)

        if it["expected_behavior"] != "answer":
            assert "lúa|củ|trái" not in " ".join(it.get("required_answer_units") or [])
            continue

        uids = it.get("unit_ids") or []
        quotes = it.get("evidence_quotes") or []
        req_units = it.get("required_answer_units") or []
        assert uids and quotes
        assert len(req_units) >= 2
        assert all(not str(u).startswith("comm:") for u in uids), f"Fake comm unit in {it['id']}"
        assert all(u in tu_by_id for u in uids), f"Unknown unit_id in {it['id']}"

        if it["hop"] == "1-hop":
            assert len(set(pids)) == 1
        elif it["hop"] == "2-hop":
            assert len(set(pids)) == 2, f"2-hop item must span 2 distinct pages: {it['id']}"
        elif it["hop"] == "3-hop":
            assert len(set(pids)) == 3, f"3-hop item must span 3 distinct pages: {it['id']}"
            assert len(req_units) >= 3
        elif it["hop"] == "global":
            assert len(set(pids)) >= 4, f"global item must span >=4 distinct pages: {it['id']}"
            assert len(req_units) >= 6

        joined_unit_text = " ".join(tu_by_id[u]["clean_text"] for u in uids)
        joined_norm = norm_vi_key(joined_unit_text)
        joined_quotes_norm = norm_vi_key(" ".join(quotes))
        joined_quotes_comp = _compact_match_key(joined_quotes_norm)

        # Mỗi quote phải là chuỗi con nguyên văn của unit_ids; kiểm tra ánh xạ từng trang
        pid_by_quote: list[tuple[int, str]] = []
        for qt in quotes:
            qt_n = norm_vi_key(qt)
            assert qt_n in joined_norm, f"Non-verbatim quote in {it['id']}: {qt}"
            matched_u = next((u for u in uids if qt_n in norm_vi_key(tu_by_id[u]["clean_text"])), uids[0])
            pid_by_quote.append((int(tu_by_id[matched_u]["page_id"]), qt))

        for req in req_units:
            # 0 query-echo
            for alt in str(req).split("|"):
                an = norm_vi_key(alt.strip())
                assert an and len(an) >= 3 and an not in qn, f"Query-echo or trivial unit '{req}' in {it['id']}: {q}"
            # 100% đáp án khớp ngay trong evidence_quotes (không cần alias KG)
            assert _unit_matches_text(req, joined_quotes_norm, text_compact=joined_quotes_comp), (
                f"Answer unit '{req}' missing from evidence_quotes in {it['id']}"
            )

        # Kiểm tra không dư trang với 2-hop và 3-hop trên cả full cited text_units lẫn evidence_quotes
        if it["hop"] in {"2-hop", "3-hop"}:
            for omit_pid in set(pids):
                rem_u = norm_vi_key(" ".join(tu_by_id[u]["clean_text"] for u in uids if int(tu_by_id[u]["page_id"]) != omit_pid))
                rem_u_c = _compact_match_key(rem_u)
                assert not all(_unit_matches_text(req, rem_u, text_compact=rem_u_c) for req in req_units), (
                    f"Redundant page {omit_pid} in {it['id']}: remaining cited text_units already cover all required_answer_units"
                )

    assert split_counts["dev"] == 195
    assert split_counts["held_out_test"] == 105
    assert held_hop_counts["3-hop"] >= 20
    assert held_hop_counts["2-hop"] >= 25
    assert held_hop_counts["1-hop"] >= 30
    assert held_hop_counts["global"] == 5
    assert held_hop_counts["adversarial"] >= 8
    assert len(dev_all_pages & test_all_pages) == 0
    assert max(tmpl_counts.values()) <= 20

    spotcheck_p = Path("data/benchmark/benchmark_v2_human_spotcheck_45.jsonl")
    assert spotcheck_p.exists()
    spot_rows = [json.loads(ln) for ln in spotcheck_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(spot_rows) == 45
