"""Đánh giá KC-1 (Precision / Recall / F1 + Positive Specific Agreement F1 + Xuất Excel duyệt người)."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.archive.eval_thesis_benchmark import _extract_item_signatures, evaluate_extraction_prf1

from wikicrop_kg.core.json_utils import norm_vi_key


def build_alias_canonical_map(entities_jsonl: Path | None) -> dict[str, str]:
    """Xây bảng ánh xạ tên/alias chuẩn hóa về tên chính để so khớp đồng nghĩa công bằng."""
    alias_map: dict[str, str] = {}
    if not entities_jsonl or not entities_jsonl.exists():
        return alias_map
    for ln in entities_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        ent = json.loads(ln)
        canon = norm_vi_key(str(ent.get("ten") or ""))
        if not canon:
            continue
        alias_map.setdefault(canon, canon)
        for al in ent.get("cach_goi") or []:
            ank = norm_vi_key(str(al))
            if ank:
                alias_map.setdefault(ank, canon)
    return alias_map


def _canonicalize_sig_record(rec: dict[str, Any], alias_map: dict[str, str]) -> dict[str, Any]:
    """Chuẩn hóa nhẹ tên thực thể trong bản ghi theo alias_map trước khi tính PRF1."""
    if not alias_map:
        return rec
    src = rec.get("result") if isinstance(rec.get("result"), dict) else rec
    res = json.loads(json.dumps(src, ensure_ascii=False))

    def _m(val: str | None) -> str:
        s = str(val or "")
        nk = norm_vi_key(s)
        return alias_map.get(nk, s)

    for e in res.get("entities") or []:
        e["ten"] = _m(e.get("ten"))
    for o in res.get("trait_observations") or []:
        if o.get("subject_name"):
            o["subject_name"] = _m(o["subject_name"])
    for p in res.get("pesticide_guidances") or []:
        if p.get("subject_name"):
            p["subject_name"] = _m(p["subject_name"])
        p["target_pest_names"] = [_m(x) for x in (p.get("target_pest_names") or [])]
        p["product_names"] = [_m(x) for x in (p.get("product_names") or [])]
        p["active_ingredient_names"] = [_m(x) for x in (p.get("active_ingredient_names") or [])]
    for s in res.get("cultivation_steps") or []:
        if s.get("subject_name"):
            s["subject_name"] = _m(s["subject_name"])
    for r in res.get("direct_relations") or []:
        if r.get("source_name"):
            r["source_name"] = _m(r["source_name"])
        if r.get("target_name"):
            r["target_name"] = _m(r["target_name"])
    return {"block_id": rec.get("block_id", res.get("block_id")), "page_id": rec.get("page_id", res.get("page_id")), "result": res}


def compute_cohens_kappa_from_annotations(
    annotator1_records: list[dict[str, Any]],
    annotator2_records: list[dict[str, Any]],
    *,
    alias_map: dict[str, str] | None = None,
    candidate_pool_size: int | None = None,
) -> dict[str, Any]:
    """Tính đồng thuận giữa 2 người gán nhãn trên trích xuất mở (Positive Specific Agreement F1 là chỉ số chính)."""
    amap = alias_map or {}
    m1 = {str(r.get("block_id") or i): _canonicalize_sig_record(r, amap) for i, r in enumerate(annotator1_records)}
    m2 = {str(r.get("block_id") or i): _canonicalize_sig_record(r, amap) for i, r in enumerate(annotator2_records)}
    keys = sorted(set(m1) & set(m2))
    if not keys:
        return {
            "paired_blocks": 0,
            "primary_metric": "positive_specific_agreement_f1",
            "positive_specific_agreement_f1": None,
            "both_no": None,
            "kappa": None,
            "status": "NO_PAIRED_ANNOTATIONS",
        }

    both_yes = only_1 = only_2 = 0
    for k in keys:
        s1 = _extract_item_signatures(m1[k])
        s2 = _extract_item_signatures(m2[k])
        for cat in s1:
            a, b = s1[cat], s2[cat]
            both_yes += len(a & b)
            only_1 += len(a - b)
            only_2 += len(b - a)

    union_n = both_yes + only_1 + only_2
    if union_n == 0:
        return {
            "paired_blocks": len(keys),
            "both_yes": 0,
            "only_annotator_1": 0,
            "only_annotator_2": 0,
            "both_no": None,
            "primary_metric": "positive_specific_agreement_f1",
            "positive_specific_agreement_f1": 1.0,
            "positive_agreement_f1": 1.0,
            "kappa": None,
            "kappa_note": "Cả hai người đều không trích xuất mục nào (không có tập âm tính cố định để tính kappa).",
            "status": "OK",
        }

    pos_f1 = round((2.0 * both_yes) / max(1, 2 * both_yes + only_1 + only_2), 4)
    both_no: int | None = None
    kappa_val: float | None = None
    kappa_note = (
        "Trích xuất mở không có mẫu âm tính cố định (true negative pool); "
        "dùng positive_specific_agreement_f1 làm chỉ số chính thay vì bịa both_no."
    )
    if candidate_pool_size is not None and candidate_pool_size > union_n:
        both_no = int(candidate_pool_size - union_n)
        n = union_n + both_no
        p_o = (both_yes + both_no) / n
        p_1_yes = (both_yes + only_1) / n
        p_2_yes = (both_yes + only_2) / n
        p_e = (p_1_yes * p_2_yes) + ((1.0 - p_1_yes) * (1.0 - p_2_yes))
        kappa_val = round((p_o - p_e) / max(1e-9, 1.0 - p_e) if p_e < 1.0 else 1.0, 4)
        kappa_note = f"Cohen's kappa được tính trên candidate_pool_size={candidate_pool_size} xác định."

    return {
        "paired_blocks": len(keys),
        "both_yes": both_yes,
        "only_annotator_1": only_1,
        "only_annotator_2": only_2,
        "both_no": both_no,
        "primary_metric": "positive_specific_agreement_f1",
        "positive_specific_agreement_f1": pos_f1,
        "positive_agreement_f1": pos_f1,
        "kappa": kappa_val,
        "kappa_note": kappa_note,
        "status": "OK",
    }


def evaluate_kc1(
    *,
    gold_path: Path,
    pred_records: list[dict[str, Any]] | None = None,
    checkpoints_path: Path | None = Path("data/checkpoints.sqlite"),
    entities_path: Path | None = Path("data/graphrag_index_v54/entities.jsonl"),
    iaa_path: Path | None = Path("data/gold_set/iaa_5pages_template.jsonl"),
    candidate_pool_size: int | None = None,
) -> dict[str, Any]:
    """Đánh giá KC-1: kiểm tra nghiêm ngặt trạng thái HUMAN_VERIFIED trước khi kết luận KC-1."""
    gold_rows = [json.loads(ln) for ln in gold_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    total_gold = len(gold_rows)
    verified_count = sum(1 for r in gold_rows if r.get("annotation_status") == "HUMAN_VERIFIED")
    unverified_count = total_gold - verified_count

    if pred_records is None:
        pred_records = []
        gold_bids = {str(r["block_id"]) for r in gold_rows}
        if checkpoints_path and checkpoints_path.exists():
            conn = sqlite3.connect(str(checkpoints_path))
            try:
                for bid, pid, res_json in conn.execute(
                    "SELECT block_id, page_id, result_json FROM block_extractions WHERE status = 'OK' AND result_json IS NOT NULL"
                ).fetchall():
                    if str(bid) in gold_bids:
                        pred_records.append({"block_id": str(bid), "page_id": int(pid), "result": json.loads(res_json)})
            finally:
                conn.close()

    alias_map = build_alias_canonical_map(entities_path)
    gold_norm = [_canonicalize_sig_record(r, alias_map) for r in gold_rows]
    pred_norm = [_canonicalize_sig_record(r, alias_map) for r in pred_records]
    prf1 = evaluate_extraction_prf1(gold_norm, pred_norm)

    iaa_report: dict[str, Any] = {
        "status": "PENDING_HUMAN_IAA",
        "primary_metric": "positive_specific_agreement_f1",
        "positive_specific_agreement_f1": None,
        "kappa": None,
        "kappa_note": "Chưa có dữ liệu gán nhãn kép từ 2 người chấm; khi có sẽ dùng positive_specific_agreement_f1 làm chỉ số chính.",
    }
    if iaa_path and iaa_path.exists():
        iaa_rows = [json.loads(ln) for ln in iaa_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        a1 = [
            {"block_id": r["block_id"], "result": r["annotator_1_verified_result"]}
            for r in iaa_rows
            if isinstance(r.get("annotator_1_verified_result"), dict) and isinstance(r.get("annotator_2_verified_result"), dict)
        ]
        a2 = [
            {"block_id": r["block_id"], "result": r["annotator_2_verified_result"]}
            for r in iaa_rows
            if isinstance(r.get("annotator_1_verified_result"), dict) and isinstance(r.get("annotator_2_verified_result"), dict)
        ]
        if a1 and a2:
            iaa_report = compute_cohens_kappa_from_annotations(
                a1, a2, alias_map=alias_map, candidate_pool_size=candidate_pool_size
            )

    if unverified_count > 0 or total_gold == 0:
        verdict = "UNVERIFIED_DRAFT_ONLY"
        kc1_passed = False
    else:
        micro_p = float(prf1["micro"]["precision"])
        micro_r = float(prf1["micro"]["recall"])
        kc1_passed = micro_p >= 0.85 and micro_r >= 0.80
        verdict = "KC1_PASSED" if kc1_passed else "KC1_FAILED"

    return {
        "gold_path": str(gold_path),
        "total_gold_blocks": total_gold,
        "human_verified_blocks": verified_count,
        "unverified_blocks": unverified_count,
        "official_kc1_verdict": verdict,
        "kc1_passed": kc1_passed,
        "kc1_thresholds": {"min_precision": 0.85, "min_recall": 0.80},
        "iaa": iaa_report,
        "metrics_note": (
            "Cảnh báo: Chưa đủ HUMAN_VERIFIED, số liệu chỉ là kiểm tra tự khớp với candidate draft."
            if verdict == "UNVERIFIED_DRAFT_ONLY"
            else "Đo trên Gold Set đã được người kiểm duyệt."
        ),
        "prf1": prf1,
    }


def _format_candidate_summary(cand: dict[str, Any]) -> str:
    ents = cand.get("entities") or []
    obs = cand.get("trait_observations") or []
    pests = cand.get("pesticide_guidances") or []
    steps = cand.get("cultivation_steps") or []
    rels = cand.get("direct_relations") or []
    lines: list[str] = [
        f"Entities ({len(ents)}): " + ", ".join(f"{e.get('sub_label')}:{e.get('ten')}" for e in ents[:12]),
        f"Traits ({len(obs)}): " + "; ".join(f"{o.get('trait_name')}={o.get('raw_value')} {o.get('unit_raw', '')}".strip() for o in obs[:10]),
        f"Pesticides ({len(pests)}), Steps ({len(steps)}), Relations ({len(rels)})",
    ]
    return "\n".join(lines)


def export_kc1_human_review_excel(
    *,
    draft_path: Path = Path("data/gold_set/gold_triples_draft.jsonl"),
    iaa_path: Path = Path("data/gold_set/iaa_5pages_template.jsonl"),
    out_xlsx: Path = Path("document/Wikicrop_KC1_Gold_Human_Review.xlsx"),
) -> dict[str, Any]:
    """Xuất workbook Excel phục vụ 2 chuyên gia người thật hiệu đính Gold Set KC-1 (108 blocks) & IAA (43 blocks)."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    draft_rows = [json.loads(ln) for ln in draft_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    iaa_rows = [json.loads(ln) for ln in iaa_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    cand_by_bid = {
        str(r.get("block_id")): (r.get("candidate_result") or r.get("result") or {})
        for r in draft_rows
    }

    wb = Workbook()
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    wrap_top = Alignment(vertical="top", wrap_text=True)

    # Sheet 1: KC1_Gold_108_Blocks
    ws1 = wb.active
    ws1.title = "KC1_Gold_108_Blocks"
    cols1 = [
        "block_id",
        "page_id",
        "page_title",
        "page_type",
        "unit_ids",
        "source_text",
        "candidate_summary",
        "candidate_entities_json",
        "candidate_traits_json",
        "candidate_pesticides_json",
        "candidate_steps_json",
        "candidate_relations_json",
        "annotation_status",
        "annotator_1_verdict",
        "annotator_1_notes",
        "annotator_2_verdict",
        "annotator_2_notes",
        "adjudicated_status",
    ]
    ws1.append(cols1)
    for cell in ws1[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for r in draft_rows:
        cand = r.get("candidate_result") or r.get("result") or {}
        ws1.append([
            r.get("block_id", ""),
            r.get("page_id", ""),
            r.get("page_title", ""),
            r.get("page_type", ""),
            ", ".join(r.get("unit_ids") or []),
            r.get("source_text", ""),
            _format_candidate_summary(cand),
            json.dumps(cand.get("entities") or [], ensure_ascii=False),
            json.dumps(cand.get("trait_observations") or [], ensure_ascii=False),
            json.dumps(cand.get("pesticide_guidances") or [], ensure_ascii=False),
            json.dumps(cand.get("cultivation_steps") or [], ensure_ascii=False),
            json.dumps(cand.get("direct_relations") or [], ensure_ascii=False),
            r.get("annotation_status", "DRAFT_NEEDS_HUMAN_REVIEW"),
            "",
            "",
            "",
            "",
            "",
        ])

    widths1 = {
        "A": 18, "B": 10, "C": 24, "D": 16, "E": 20, "F": 60, "G": 48,
        "H": 36, "I": 36, "J": 28, "K": 28, "L": 36, "M": 24, "N": 20,
        "O": 28, "P": 20, "Q": 28, "R": 22,
    }
    for col_l, w in widths1.items():
        ws1.column_dimensions[col_l].width = w
    for row in ws1.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap_top
    ws1.freeze_panes = "D2"

    # Sheet 2: KC1_IAA_43_Blocks
    ws2 = wb.create_sheet("KC1_IAA_43_Blocks")
    cols2 = [
        "block_id",
        "page_id",
        "page_title",
        "unit_ids",
        "source_text",
        "candidate_summary",
        "annotator_1_entities_json",
        "annotator_1_traits_json",
        "annotator_1_relations_json",
        "annotator_2_entities_json",
        "annotator_2_traits_json",
        "annotator_2_relations_json",
        "annotation_status",
        "iaa_notes",
    ]
    ws2.append(cols2)
    for cell in ws2[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(vertical="center", wrap_text=True)

    for r in iaa_rows:
        bid = str(r.get("block_id") or "")
        cand = cand_by_bid.get(bid, {})
        ws2.append([
            bid,
            r.get("page_id", ""),
            r.get("page_title", ""),
            ", ".join(r.get("unit_ids") or []),
            r.get("source_text", ""),
            _format_candidate_summary(cand),
            "",
            "",
            "",
            "",
            "",
            "",
            r.get("annotation_status", "PENDING_DUAL_HUMAN_ANNOTATION"),
            "",
        ])

    widths2 = {
        "A": 18, "B": 10, "C": 24, "D": 20, "E": 60, "F": 48,
        "G": 34, "H": 34, "I": 34, "J": 34, "K": 34, "L": 34, "M": 26, "N": 30,
    }
    for col_l, w in widths2.items():
        ws2.column_dimensions[col_l].width = w
    for row in ws2.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = wrap_top
    ws2.freeze_panes = "D2"

    out_xlsx.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_xlsx)
    return {
        "out_xlsx": str(out_xlsx),
        "gold_rows": len(draft_rows),
        "iaa_rows": len(iaa_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chấm KC-1 Extraction PRF1 + Positive Agreement + Xuất Excel")
    parser.add_argument("--gold", default="data/gold_set/gold_triples_draft.jsonl")
    parser.add_argument("--checkpoints", default="data/checkpoints.sqlite")
    parser.add_argument("--alias-index", default="data/graphrag_index_v54/entities.jsonl")
    parser.add_argument("--iaa-file", default="data/gold_set/iaa_5pages_template.jsonl")
    parser.add_argument("--out", default="data/runs/kc1_extraction_eval_status_v54.json")
    parser.add_argument("--export-xlsx", default="document/Wikicrop_KC1_Gold_Human_Review.xlsx")
    args = parser.parse_args(argv)

    rep = evaluate_kc1(
        gold_path=Path(args.gold),
        checkpoints_path=Path(args.checkpoints),
        entities_path=Path(args.alias_index),
        iaa_path=Path(args.iaa_file),
    )
    if args.export_xlsx:
        xlsx_info = export_kc1_human_review_excel(
            draft_path=Path(args.gold),
            iaa_path=Path(args.iaa_file),
            out_xlsx=Path(args.export_xlsx),
        )
        rep["human_review_workbook"] = xlsx_info

    txt = json.dumps(rep, ensure_ascii=False, indent=2)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
