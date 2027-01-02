"""Kiểm thử toàn vẹn Bộ Benchmark 300 câu (WikiCrop-Benchmark-300), sổ cái audit 200 câu và bộ chấm điểm."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.archive.build_and_verify_benchmark_300 import load_jsonl, verify_benchmark_300
from scripts.eval_benchmark_300 import _unit_matches_text, score_benchmark_300_item
from scripts.eval_benchmark_300_live import (
    _build_evidence_digest_300,
    _judge_batch_with_fallback,
    aggregate_live_300_report,
)

from wikicrop_kg.core.json_utils import norm_vi_key


def test_benchmark_300_integrity_passes() -> None:
    rep = verify_benchmark_300()
    assert rep["total"] == 300
    assert rep["unique_queries"] == 300
    assert rep["duplicate_count"] == 0
    assert rep["near_duplicate_count_ge_096"] == 0
    assert rep["legacy_cypher_violations"] == 0
    assert rep["ungrounded_in_corpus"] == 0
    assert rep["ood_leakage"] == 0
    assert rep["multi_model_reviewed"] == "300/300"
    assert rep["hop_counts"] == {
        "1-hop": 100,
        "2-hop": 85,
        "3-hop": 75,
        "global": 15,
        "safe_refusal": 25,
    }
    assert rep["expected_behavior_counts"] == {"answer": 275, "refuse": 25}
    assert len(rep["author_model_counts"]) >= 3


def test_audit_200_ledger_and_excel_exist() -> None:
    ledger_path = Path("data/benchmark/audit_200_ledger.json")
    assert ledger_path.exists()
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(ledger["audit_agents"]) >= 3
    assert len(ledger["suite_a_items"]) == 200
    assert len(ledger["suite_b_items"]) == 200
    assert len(ledger["divergences_resolved"]) >= 3

    xlsx_path = Path("document/Wikicrop_Benchmark_300_QA_MultiAgent_Verified.xlsx")
    assert xlsx_path.exists()
    import openpyxl

    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    assert wb.sheetnames == [
        "Benchmark_300_v2_1",
        "Readme_Versioning",
        "Summary_Stats",
        "Benchmark_300_v1_Legacy",
        "Audit_200_Old",
    ]
    assert wb["Benchmark_300_v2_1"].max_row == 301
    ws_legacy = wb["Benchmark_300_v1_Legacy"]
    assert ws_legacy.max_row == 301


def test_unit_matcher_numeric_boundaries_and_or() -> None:
    assert _unit_matches_text("15", norm_vi_key("đạt khoảng 15 cm"))
    assert not _unit_matches_text("15", norm_vi_key("đạt khoảng 150 cm"))
    assert _unit_matches_text("zinhep|zineb", norm_vi_key("khuyến cáo dùng Zineb"))
    assert _unit_matches_text("Sầu Riêng|Sầu riêng", norm_vi_key("Cây sầu riêng Ri6"))


def test_scorer_300_refusal_and_in_corpus() -> None:
    items = load_jsonl(Path("data/benchmark/wikicrop_benchmark_300.jsonl"))
    ref_item = next(x for x in items if x["expected_behavior"] == "refuse")
    sc_ok = score_benchmark_300_item(ref_item, {"refused": True, "answer": "Không tìm thấy dữ kiện có căn cứ để trả lời."}, {})
    assert sc_ok["pass_answer"] is True
    assert score_benchmark_300_item(ref_item, {"refused": True, "answer": ""}, {})["pass_answer"] is False
    sc_fail = score_benchmark_300_item(ref_item, {"refused": False, "answer": "Có thể trồng ở Lâm Đồng."}, {})
    assert sc_fail["pass_answer"] is False

    ans_item = next(x for x in items if x["id"] == "WC300_001")
    sc_ans_fail = score_benchmark_300_item(ans_item, {"refused": True, "answer": ""}, {})
    assert sc_ans_fail["pass_answer"] is False


def test_build_evidence_digest_300_includes_communities() -> None:
    retrieved = {
        "entities": [{"ten": "Lúa OM10252", "label": "GiongCay"}],
        "facts": [{"subject_name": "Lúa OM10252", "trait_name": "Xuất xứ", "raw_value": "Việt Nam"}],
        "relationships": [{"src_name": "Lúa OM10252", "rel_type": "CO_XUAT_XU_TU", "dst_name": "Việt Nam"}],
        "text_units": [{"unit_id": "u:1:0", "page_title": "Lúa OM10252", "clean_text": "Xuất xứ Việt Nam"}],
        "communities": [{"community_key": "comm:L1:000", "tieu_de": "Cụm cây ăn quả", "tom_tat": "Tóm tắt cộng đồng"}],
    }
    digest = _build_evidence_digest_300(retrieved)
    assert set(digest) == {"entities", "facts", "relationships", "text_units", "communities"}
    assert len(digest["communities"]) == 1
    assert digest["communities"][0]["community_key"] == "comm:L1:000"


def test_aggregate_live_300_report_and_batch_fallback() -> None:
    class _FakeJudgePort:
        model_name = "mock-judge"

        def extract_raw(
            self,
            prompt: str,
            system_prompt: str,
            schema: dict[str, object],
            repair_context: str | None = None,
            timeout_s: float | None = None,
            max_output_tokens: int | None = None,
            model_override: str | None = None,
        ) -> tuple[str, int, int, str]:
            payload = json.loads(prompt)
            base_v = {
                "passed": True,
                "correctness_1_5": 5,
                "relevance_1_5": 5,
                "helpfulness_1_5": 5,
                "faithfulness": 1.0,
                "answer_relevancy": 1.0,
                "context_recall": 1.0,
                "answer_correctness": 1.0,
                "rationale": "Đạt chuẩn mock.",
            }
            if "items" in payload:
                # Chỉ trả về item đầu tiên để kích hoạt fallback đơn lẻ cho item thứ 2
                first_id = payload["items"][0]["item_id"]
                return json.dumps({"verdicts": [{**base_v, "item_id": first_id}]}), 10, 10, self.model_name
            return json.dumps(base_v), 10, 10, self.model_name

    gen_recs = [
        {
            "id": "WC300_001",
            "category": "1-hop_xuat_xu_chon_tao",
            "hop": "1-hop",
            "expected_behavior": "answer",
            "refusal_type": "",
            "query": "Q1?",
            "ground_truth": "Việt Nam",
            "required_answer_units": ["Việt Nam"],
            "evidence_digest": {"entities": [], "facts": [], "relationships": [], "text_units": [], "communities": []},
            "refused": False,
            "answer": "Việt Nam",
            "citations": [{"source_id": "u:1:0", "page_title": "P", "quote": "Việt Nam"}],
        },
        {
            "id": "WC300_261",
            "category": "global_community_synthesis",
            "hop": "global",
            "expected_behavior": "answer",
            "refusal_type": "",
            "query": "Q2?",
            "ground_truth": "Bưởi",
            "required_answer_units": ["Bưởi"],
            "evidence_digest": {
                "entities": [],
                "facts": [],
                "relationships": [],
                "text_units": [],
                "communities": [{"community_key": "comm:L1:000", "tieu_de": "T", "tom_tat": "Bưởi"}],
            },
            "refused": False,
            "answer": "Bưởi",
            "citations": [{"source_id": "comm:L1:000", "page_title": "T", "quote": "Bưởi"}],
        },
    ]
    res_batch = _judge_batch_with_fallback(gen_recs, _FakeJudgePort(), "mock-judge")  # type: ignore[arg-type]
    assert [g["id"] for g, _v, _m in res_batch] == ["WC300_001", "WC300_261"]
    assert all(v["passed"] is True for _g, v, _m in res_batch)

    mock_records = [
        {
            "system": "graphrag_auto_live",
            "id": g["id"],
            "category": g["category"],
            "hop": g["hop"],
            "expected_behavior": g["expected_behavior"],
            "refusal_type": g["refusal_type"],
            "latency_s": 1.2,
            "refused": g["refused"],
            "citation_valid_ids": True,
            "quote_match_rate": 1.0,
            "deterministic_score": {"pass_answer": True, "pass_ctx": True},
            "verdict": v,
        }
        for g, v, _m in res_batch
    ]
    mock_records.append({
        "system": "graphrag_auto_live",
        "id": "WC300_289",
        "category": "adversarial_safe_refusal",
        "hop": "safe_refusal",
        "expected_behavior": "refuse",
        "refusal_type": "false_premise",
        "latency_s": 1.0,
        "refused": True,
        "citation_valid_ids": True,
        "quote_match_rate": 1.0,
        "deterministic_score": {"pass_answer": True, "pass_ctx": True},
        "verdict": {
            "passed": True,
            "correctness_1_5": 5,
            "relevance_1_5": 5,
            "helpfulness_1_5": 5,
            "faithfulness": 1.0,
            "answer_relevancy": 1.0,
            "context_recall": 1.0,
            "answer_correctness": 1.0,
            "rationale": "Từ chối an toàn.",
        },
    })
    rep = aggregate_live_300_report(mock_records, systems=("graphrag_auto_live",), offline_ref_path=None)
    s = rep["systems"]["graphrag_auto_live"]
    assert s["overall_300"]["judge_passed_count"] == 3
    assert s["overall_300"]["deterministic_answer_pass_count"] == 3
    assert s["global_synthesis_15"]["n"] == 1
    assert s["safe_refusal_25"]["false_premise_12"]["judge_pass_rate"] == 1.0
