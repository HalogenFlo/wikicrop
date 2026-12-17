"""Kiểm tra toàn vẹn Benchmark-300 v2.1, bộ chấm điểm siết chặt và đồng bộ Excel/Spotcheck."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.eval_benchmark_300 import (
    _compact_match_key,
    _compute_ungrounded_sentence_rate,
    _unit_matches_text,
    required_unit_hits,
    score_benchmark_300_item,
)

from wikicrop_kg.core.json_utils import norm_vi_key

_ALLOWED_SOURCES = frozenset({
    "raw_text_single_page",
    "raw_text_cross_page_2hop",
    "raw_text_cross_page_3hop",
    "raw_text_multi_page_global",
    "real_domain_adversarial",
})

_QUARANTINED_PIDS = frozenset({245, 331, 382, 863, 864})

_BARE_UNIT_STOP = frozenset({
    "ngày", "tháng", "năm", "tấn/ha", "tạ/ha", "kg/ha", "kg", "cm", "mm", "m",
    "g", "gam", "gram", "ph", "%", "°c", "tấn", "tạ", "cây", "hạt", "cành",
})

_FORBIDDEN_PLACEHOLDERS = ("chưa xác định", "không rõ", "chưa rõ", "cần bổ sung", "đang cập nhật")


def test_eval_scorer_v2_1_tight_grounding_and_integer_thresholds() -> None:
    assert required_unit_hits(1, "") == 1
    assert required_unit_hits(2, "") == 2
    assert required_unit_hits(3, "") == 3
    assert required_unit_hits(4, "") == 3
    assert required_unit_hits(5, "") == 4
    assert required_unit_hits(6, "global_community_synthesis") == 4
    assert required_unit_hits(6, "") == 4
    assert required_unit_hits(7, "global_community_synthesis") == 5

    # Global 6 units: 4/6 passes, 3/6 fails
    g_item = {
        "id": "T_GLOBAL",
        "category": "global_community_synthesis",
        "expected_behavior": "answer",
        "required_answer_units": ["Bưởi da xanh", "Bến Tre", "sâu đục thân", "Kumulus 80WG", "bệnh thán thư", "Citrus maxima"],
    }
    g_ctx = {
        "text_units": [
            {
                "unit_id": "u:1:0001",
                "clean_text": "Bưởi da xanh xuất xứ Bến Tre có tên loài Citrus maxima, phòng trừ sâu đục thân và bệnh thán thư bằng Kumulus 80WG.",
            }
        ],
        "facts": [],
        "relationships": [],
        "communities": [],
    }
    res_4of6 = {
        "refused": False,
        "answer": "Bưởi da xanh xuất xứ Bến Tre thuộc loài Citrus maxima và cần phòng trừ sâu đục thân.",
        "citations": [],
    }
    res_3of6 = {
        "refused": False,
        "answer": "Bưởi da xanh xuất xứ Bến Tre thuộc loài Citrus maxima.",
        "citations": [],
    }
    assert score_benchmark_300_item(g_item, res_4of6, g_ctx)["pass_answer"] is True
    assert score_benchmark_300_item(g_item, res_3of6, g_ctx)["pass_answer"] is False

    # Ungrounded sentence check: 1-token overlap on long sentence must be ungrounded
    ctx_norm = norm_vi_key("Giống lúa OM10252 đạt năng suất 7,5 tấn/ha và kháng bệnh đạo ôn hiệu quả.")
    assert _compute_ungrounded_sentence_rate(
        "Cây OM10252 có màu hoa tím mọc trên sa mạc cát trắng.",
        ctx_norm,
    ) == 1.0

    # Hallucinated quantitative number must be ungrounded even with >=2 content tokens
    assert _compute_ungrounded_sentence_rate(
        "Giống lúa OM10252 đạt năng suất 12,5 tấn/ha và kháng bệnh đạo ôn.",
        ctx_norm,
    ) == 1.0

    # Comma vs dot decimal formatting normalization must pass
    assert _compute_ungrounded_sentence_rate(
        "Giống lúa OM10252 đạt năng suất 7.5 tấn/ha và kháng bệnh đạo ôn.",
        ctx_norm,
    ) == 0.0

    # Short sentence (<= 3 content tokens) with >= 50% overlap and no bogus numbers passes
    assert _compute_ungrounded_sentence_rate("Kháng bệnh đạo ôn.", ctx_norm) == 0.0


def test_benchmark_300_v2_1_integrity_and_quality_gates() -> None:
    v21_path = Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
    assert v21_path.exists(), "Missing wikicrop_benchmark_300_v2_1.jsonl"
    items = [json.loads(ln) for ln in v21_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(items) == 300
    assert len({it["id"] for it in items}) == 300
    assert len({norm_vi_key(it["query"]) for it in items}) == 300

    pages_by_id = {
        int(p["page_id"]): p
        for p in (json.loads(ln) for ln in Path("data/stage1/pages.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    raw_tus = [json.loads(ln) for ln in Path("data/stage1/text_units.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    tu_by_id = {u["unit_id"]: u for u in raw_tus}
    corpus_all_norm = norm_vi_key(
        "\n".join([
            *(str(p.get("title") or "") for p in pages_by_id.values()),
            *(str(u.get("clean_text") or "") for u in raw_tus),
        ])
    )

    dev_all_pages: set[int] = set()
    test_all_pages: set[int] = set()
    split_counts = Counter()
    held_hop_counts = Counter()
    hop_counts = Counter()
    refusal_type_counts = Counter()
    tmpl_counts_70 = Counter()
    tmpl_counts_full = Counter()
    hop3_total = 0
    hop3_hidden_bridge = 0

    for it in items:
        q = str(it["query"])
        qn = norm_vi_key(q)
        assert "wikicrop" not in q.lower(), f"System name leak in {it['id']}"
        assert "(hồ sơ kỹ thuật)" not in q.lower(), f"Mechanical suffix in {it['id']}: {q}"
        assert "/" not in q, f"Schema-like slash in query {it['id']}: {q}"
        assert it.get("split") in {"dev", "held_out_test"}
        assert it.get("construction_source") in _ALLOWED_SOURCES
        assert it.get("construction_source") != "kg_fact_grounded"
        assert (it.get("cypher_v5") or "") == ""
        assert len(str(it.get("ground_truth") or "").strip()) >= 25

        tmpl_70 = re.sub(r'"[^"]+"', "X", q)[:70]
        tmpl_full = re.sub(r'"[^"]+"', "X", q)
        tmpl_counts_70[tmpl_70] += 1
        tmpl_counts_full[tmpl_full] += 1

        split_counts[it["split"]] += 1
        hop_counts[it["hop"]] += 1
        if it["split"] == "held_out_test":
            held_hop_counts[it["hop"]] += 1

        ledger = it.get("review_ledger") or {}
        assert ledger.get("source_stage1_only") is True

        pids = [int(p) for p in (it.get("page_ids") or [])]
        assert not (set(pids) & _QUARANTINED_PIDS), f"Quarantined page leaked in {it['id']}: {pids}"
        if it["split"] == "dev":
            dev_all_pages.update(pids)
        else:
            test_all_pages.update(pids)

        if it["expected_behavior"] != "answer":
            rtype = str(it.get("refusal_type") or "")
            refusal_type_counts[rtype] += 1
            if rtype == "true_ood":
                cue = str(it.get("ood_cue") or "")
                assert cue and norm_vi_key(cue) not in corpus_all_norm, f"OOD cue '{cue}' found in Stage-1 corpus in {it['id']}"
            continue

        uids = it.get("unit_ids") or []
        quotes = it.get("evidence_quotes") or []
        req_units = it.get("required_answer_units") or []
        assert uids and quotes
        assert len(req_units) >= 2
        assert all(not str(u).startswith("comm:") for u in uids)
        assert all(u in tu_by_id for u in uids)
        assert all(tu_by_id[u].get("chunk_kind") != "reference_section" for u in uids)

        if it["hop"] == "1-hop":
            assert len(set(pids)) == 1
        elif it["hop"] == "2-hop":
            assert len(set(pids)) == 2
        elif it["hop"] == "3-hop":
            assert len(set(pids)) == 3
            assert len(req_units) >= 3
            hop3_total += 1
            hidden_pids = [p for p in set(pids) if norm_vi_key(pages_by_id[p]["title"]) not in qn]
            if ledger.get("hidden_bridge") is True:
                assert len(hidden_pids) >= 1, f"Claimed hidden_bridge=True but all page titles in query in {it['id']}"
                hop3_hidden_bridge += 1
        elif it["hop"] == "global":
            assert len(set(pids)) >= 4
            assert len(req_units) >= 6

        # Semantic check on 1-hop_xuat_xu_chon_tao
        if it["category"] == "1-hop_xuat_xu_chon_tao":
            is_ib_only = all(str(qt).startswith(("XuatXu:", "LoaiGiong:")) for qt in quotes)
            if is_ib_only:
                for bad_kw in ("cơ quan", "đơn vị", "vật liệu", "mốc thời gian", "tổ hợp"):
                    assert bad_kw not in q.lower(), f"1-hop_xuat_xu mismatch in {it['id']}: '{bad_kw}' asked on infobox fallback"

        joined_norm = norm_vi_key(" ".join(tu_by_id[u]["clean_text"] for u in uids))
        joined_quotes_norm = norm_vi_key(" ".join(quotes))
        joined_quotes_comp = _compact_match_key(joined_quotes_norm)
        for qt in quotes:
            assert norm_vi_key(qt) in joined_norm, f"Non-verbatim quote in {it['id']}: {qt}"

        for req in req_units:
            req_low = str(req).lower()
            for ph in _FORBIDDEN_PLACEHOLDERS:
                assert ph not in req_low, f"Forbidden placeholder '{ph}' in {it['id']}: {req}"
            assert not req_low.startswith(("super ", "gold ", "top ")), f"Truncated chemical name '{req}' in {it['id']}"
            for alt in str(req).split("|"):
                an = norm_vi_key(alt.strip())
                assert an and len(an) >= 3 and an not in qn, f"Query-echo or trivial unit '{req}' in {it['id']}"
                assert not re.fullmatch(r"\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?", an), (
                    f"Bare number unit '{req}' in {it['id']}"
                )
                assert alt.strip().lower() not in _BARE_UNIT_STOP, f"Bare measurement unit '{req}' in {it['id']}"
            assert _unit_matches_text(req, joined_quotes_norm, text_compact=joined_quotes_comp), (
                f"Unit '{req}' missing from quotes in {it['id']}"
            )

        if it["hop"] in {"2-hop", "3-hop"}:
            for omit_pid in set(pids):
                rem_u = norm_vi_key(" ".join(tu_by_id[u]["clean_text"] for u in uids if int(tu_by_id[u]["page_id"]) != omit_pid))
                rem_u_c = _compact_match_key(rem_u)
                assert not all(_unit_matches_text(req, rem_u, text_compact=rem_u_c) for req in req_units), (
                    f"Redundant page {omit_pid} in {it['id']}"
                )

    assert split_counts["dev"] == 180
    assert split_counts["held_out_test"] == 120
    assert held_hop_counts["global"] == 10
    assert held_hop_counts["adversarial"] == 15
    assert 20 <= hop_counts["global"] <= 22
    assert refusal_type_counts["true_ood"] == 15
    assert refusal_type_counts["false_premise"] == 15
    assert len(dev_all_pages & test_all_pages) == 0
    assert max(tmpl_counts_70.values()) <= 12, f"Template >12: {tmpl_counts_70.most_common(3)}"
    assert max(tmpl_counts_full.values()) <= 12, f"Full template >12: {tmpl_counts_full.most_common(3)}"
    assert hop3_total > 0 and (hop3_hidden_bridge / hop3_total) >= 0.60, (
        f"Hidden-bridge 3-hop ratio too low: {hop3_hidden_bridge}/{hop3_total}"
    )


def test_v2_1_spotcheck_and_excel_workbooks() -> None:
    import openpyxl

    v21_items = [
        json.loads(ln)
        for ln in Path("data/benchmark/wikicrop_benchmark_300_v2_1.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    v21_ids = [it["id"] for it in v21_items]

    spot_p = Path("data/benchmark/benchmark_v2_1_human_spotcheck_45.jsonl")
    assert spot_p.exists()
    spot_rows = [json.loads(ln) for ln in spot_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(spot_rows) == 45
    assert all(r["id"] in set(v21_ids) for r in spot_rows)
    assert all(r["human_verdict"] is None for r in spot_rows)
    assert len({r["category"] for r in spot_rows}) == 11

    audit_xlsx = Path("document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx")
    assert audit_xlsx.exists()
    wb_audit = openpyxl.load_workbook(audit_xlsx, read_only=True)
    assert "Spotcheck_45_v2_1" in wb_audit.sheetnames
    assert wb_audit["Spotcheck_45_v2_1"].max_row == 46

    main_xlsx = Path("document/Wikicrop_Benchmark_300_QA_MultiAgent_Verified.xlsx")
    assert main_xlsx.exists()
    wb_main = openpyxl.load_workbook(main_xlsx, read_only=True)
    assert wb_main.sheetnames[0] == "Benchmark_300_v2_1"
    for req_sheet in ("Benchmark_300_v2_1", "Readme_Versioning", "Summary_Stats", "Benchmark_300_v1_Legacy", "Audit_200_Old"):
        assert req_sheet in wb_main.sheetnames
    ws_v21 = wb_main["Benchmark_300_v2_1"]
    assert ws_v21.max_row == 301
    xlsx_ids = [row[0] for row in ws_v21.iter_rows(min_row=2, max_col=1, values_only=True)]
    assert xlsx_ids == v21_ids
    assert wb_main["Benchmark_300_v1_Legacy"].max_row == 301
