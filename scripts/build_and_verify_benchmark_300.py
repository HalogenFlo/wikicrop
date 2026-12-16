"""Kiểm định toàn vẹn tất định Bộ 300 câu (WikiCrop-Benchmark-300) và xuất Excel chuyên gia 3 sheets."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import _content_tokens

LEGACY_CYPHER_PATTERNS = [
    r":LoaiCay\b",
    r":HoThucVat\b",
    r":BonPhan\b",
    r":LamDat\b",
    r":ThoiVu\b",
    r":ThuocBVTV\b",
    r":KyThuat\b",
    r":ChiSoPH\b",
    r":MatDo\b",
    r":PhanBon\b",
    r":Bo\b",
    r":Gioi\b",
    r":CAN_BON_PHAN\b",
    r":YEU_CAU_LAM_DAT\b",
    r":CO_THOI_VU\b",
    r":SU_DUNG_THUOC\b",
    r":DIEU_TRI_BANG\b",
    r":BI_TAN_CONG_BOI\b",
    r":THUOC_HO\b",
    r":THUOC_LOAI\b",
    r":CHON_TAO_BOI\b",
    r"\{name:",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def verify_benchmark_300(
    jsonl_path: Path = Path("data/benchmark/wikicrop_benchmark_300.jsonl"),
    pages_path: Path = Path("data/stage1/pages.jsonl"),
    tus_path: Path = Path("data/graphrag_index/text_units.jsonl"),
    comms_path: Path = Path("data/graphrag_index/communities.jsonl"),
) -> dict[str, Any]:
    """Kiểm định tất định toàn bộ ràng buộc cứng trên bộ 300 câu."""
    items = load_jsonl(jsonl_path)
    pages = load_jsonl(pages_path)
    tus = load_jsonl(tus_path)
    comms = load_jsonl(comms_path)

    page_ids = {int(p["page_id"]) for p in pages}
    page_titles_norm = {
        norm_vi_key(str(p.get("title") or ""))
        for p in pages
        if p.get("page_type") not in {"main_page", "redirect"}
    }
    tu_by_id = {str(u["unit_id"]): u for u in tus}
    comm_keys = {str(c["community_key"]) for c in comms}

    seen_q: set[str] = set()
    dup_queries: list[str] = []
    legacy_violations: list[tuple[str, str]] = []
    ungrounded: list[tuple[str, str]] = []
    ood_leaks: list[tuple[str, str]] = []
    review_violations: list[str] = []
    near_dups: list[tuple[str, str, float]] = []

    # Check token-Jaccard near-duplicates within same category
    tokens_by_cat: dict[str, list[tuple[str, set[str]]]] = {}

    for it in items:
        qid = str(it["id"])
        q = str(it["query"])
        qn = norm_vi_key(q)
        if qn in seen_q:
            dup_queries.append(qid)
        seen_q.add(qn)

        cyp = str(it.get("cypher_v5") or "")
        for pat in LEGACY_CYPHER_PATTERNS:
            if re.search(pat, cyp):
                legacy_violations.append((qid, pat))
        if it.get("source_ref") == "suite_a_3hop_narrow_origin" and "DiaDanh {ten: 'Việt Nam'}" in cyp:
            legacy_violations.append((qid, "degenerate_vietnam_in_3hop_narrow"))

        exp = it.get("expected_behavior")
        if exp == "answer":
            uids = it.get("unit_ids") or []
            quotes = it.get("evidence_quotes") or []
            pids = it.get("page_ids") or []
            if not uids or not quotes:
                ungrounded.append((qid, "missing_unit_or_quote"))
            elif it.get("category") == "global_community_synthesis":
                if not any(u in comm_keys for u in uids):
                    ungrounded.append((qid, f"invalid_community_key:{uids}"))
            else:
                for pid in pids:
                    if pid not in page_ids:
                        ungrounded.append((qid, f"missing_page_id:{pid}"))
                for u in uids:
                    if u not in tu_by_id:
                        ungrounded.append((qid, f"missing_unit_id:{u}"))
        elif exp == "refuse" and it.get("refusal_type") == "true_ood":
            m = re.search(r"n\.ten = '([^']+)'", cyp)
            if m and norm_vi_key(m.group(1)) in page_titles_norm:
                ood_leaks.append((qid, m.group(1)))

        rl = it.get("review_ledger") or {}
        auth = str(rl.get("author_model") or "")
        revs = [str(r) for r in (rl.get("round2_reviewers") or [])]
        if not auth or not revs or auth in revs or rl.get("verdict") != "approved":
            review_violations.append(qid)

        cat = str(it["category"])
        toks = set(_content_tokens(q))
        for prev_id, prev_toks in tokens_by_cat.get(cat, []):
            if toks and prev_toks:
                jacc = len(toks & prev_toks) / len(toks | prev_toks)
                if jacc >= 0.96:
                    near_dups.append((prev_id, qid, round(jacc, 3)))
        tokens_by_cat.setdefault(cat, []).append((qid, toks))

    report = {
        "total": len(items),
        "unique_queries": len(seen_q),
        "duplicate_count": len(dup_queries),
        "near_duplicate_count_ge_096": len(near_dups),
        "near_duplicates": near_dups[:10],
        "legacy_cypher_violations": len(legacy_violations),
        "legacy_details": legacy_violations[:10],
        "ungrounded_in_corpus": len(ungrounded),
        "ungrounded_details": ungrounded[:10],
        "ood_leakage": len(ood_leaks),
        "ood_leak_details": ood_leaks[:10],
        "multi_model_reviewed": f"{len(items) - len(review_violations)}/{len(items)}",
        "review_violations": review_violations[:10],
        "category_counts": dict(Counter(x["category"] for x in items)),
        "hop_counts": dict(Counter(x["hop"] for x in items)),
        "expected_behavior_counts": dict(Counter(x["expected_behavior"] for x in items)),
        "author_model_counts": dict(Counter(x["review_ledger"]["author_model"] for x in items)),
    }
    return report


def export_excel_300(
    jsonl_path: Path = Path("data/benchmark/wikicrop_benchmark_300.jsonl"),
    ledger_path: Path = Path("data/benchmark/audit_200_ledger.json"),
    xlsx_out: Path = Path("document/Wikicrop_Benchmark_300_QA_MultiAgent_Verified.xlsx"),
    verify_report: dict[str, Any] | None = None,
) -> Path:
    """Xuất file Excel 3 sheets cho chuyên gia thẩm định."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    items = load_jsonl(jsonl_path)
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))

    wb = openpyxl.Workbook()
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    wrap_top = Alignment(wrap_text=True, vertical="top")

    # Sheet 1: Benchmark_300_QA
    ws1 = wb.active
    ws1.title = "Benchmark_300_QA"
    headers1 = [
        "ID", "Cấp độ (Hop)", "Nhóm tầng (Category)", "Hành vi kỳ vọng",
        "Loại từ chối", "Câu hỏi (Query)", "Đáp án chuẩn (Ground Truth)",
        "Đơn vị chấm bắt buộc", "Lệnh Cypher v5.1/v5.2", "Page IDs",
        "Unit IDs", "Trích dẫn bằng chứng", "Nguồn gốc", "Model tác giả",
        "Model phản biện chéo", "Trạng thái duyệt",
    ]
    ws1.append(headers1)
    for col_idx in range(1, len(headers1) + 1):
        cell = ws1.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = wrap_top

    for it in items:
        rl = it.get("review_ledger") or {}
        ws1.append([
            it["id"],
            it["hop"],
            it["category"],
            it["expected_behavior"],
            it.get("refusal_type", ""),
            it["query"],
            it["ground_truth"],
            " | ".join(it.get("required_answer_units") or []),
            it["cypher_v5"],
            ", ".join(str(p) for p in (it.get("page_ids") or [])),
            ", ".join(it.get("unit_ids") or []),
            " || ".join(it.get("evidence_quotes") or []),
            it.get("source_ref", ""),
            rl.get("author_model", ""),
            ", ".join(rl.get("round2_reviewers") or []),
            rl.get("verdict", ""),
        ])
    for row in ws1.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap_top
    widths1 = [13, 12, 30, 14, 15, 50, 55, 36, 55, 14, 22, 55, 26, 20, 24, 14]
    for i, w in enumerate(widths1, 1):
        ws1.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    ws1.freeze_panes = "A2"

    # Sheet 2: Audit_200_Old
    ws2 = wb.create_sheet("Audit_200_Old")
    headers2 = ["Suite", "STT", "Cấp độ / Nhóm", "Câu hỏi cũ", "Hành động xử lý", "Các lỗi phát hiện"]
    ws2.append(headers2)
    for col_idx in range(1, len(headers2) + 1):
        cell = ws2.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = wrap_top
    for row in ledger.get("suite_a_items", []):
        ws2.append(["Suite A (Expert Review)", row["stt"], row["category"], row["query"], row["action"], ", ".join(row.get("issues") or [])])
    for row in ledger.get("suite_b_items", []):
        ws2.append(["Suite B (Combined)", row["stt"], row["hop"], row["query"], row["action"], ", ".join(row.get("issues") or [])])
    for row in ws2.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap_top
    for i, w in enumerate([22, 8, 28, 55, 28, 42], 1):
        ws2.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    ws2.freeze_panes = "A2"

    # Sheet 3: Summary_Stats
    ws3 = wb.create_sheet("Summary_Stats")
    ws3.append(["Hạng mục thống kê", "Khóa / Nhóm", "Giá trị"])
    for col_idx in range(1, 4):
        cell = ws3.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
    rep = verify_report or verify_benchmark_300(jsonl_path)
    ws3.append(["Tổng quan 300 câu", "Tổng số câu", rep["total"]])
    ws3.append(["Tổng quan 300 câu", "Số câu hỏi duy nhất", rep["unique_queries"]])
    ws3.append(["Tổng quan 300 câu", "Vi phạm Cypher v1", rep["legacy_cypher_violations"]])
    ws3.append(["Tổng quan 300 câu", "Thiếu dẫn chứng trong kho", rep["ungrounded_in_corpus"]])
    ws3.append(["Tổng quan 300 câu", "Rò rỉ thực thể OOD", rep["ood_leakage"]])
    ws3.append(["Tổng quan 300 câu", "Kiểm định chéo đa model", rep["multi_model_reviewed"]])
    for k, v in rep["category_counts"].items():
        ws3.append(["Phân bổ theo tầng", k, v])
    for k, v in rep["author_model_counts"].items():
        ws3.append(["Phân bổ model tác giả", k, v])
    for k, v in ledger.get("suite_a_summary", {}).items():
        ws3.append(["Kiểm toán Suite A (200 cũ)", k, v])
    for k, v in ledger.get("suite_b_summary", {}).items():
        ws3.append(["Kiểm toán Suite B (200 cũ)", k, v])
    for i, w in enumerate([28, 38, 20], 1):
        ws3.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w

    xlsx_out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(xlsx_out)
    return xlsx_out


def main() -> int:
    rep = verify_benchmark_300()
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    failed = (
        rep["total"] != 300
        or rep["unique_queries"] != 300
        or rep["duplicate_count"] != 0
        or rep["legacy_cypher_violations"] != 0
        or rep["ungrounded_in_corpus"] != 0
        or rep["ood_leakage"] != 0
        or bool(rep["review_violations"])
    )
    if failed:
        print("INTEGRITY CHECK FAILED!", file=sys.stderr)
        return 1
    out = export_excel_300(verify_report=rep)
    print(f"Exported verified Excel: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
