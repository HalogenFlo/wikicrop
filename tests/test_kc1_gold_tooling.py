"""Kiểm thử tooling KC-1 (Gold draft builder, alias-aware PRF1, Cohen's kappa và honesty guard)."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.build_gold_triples import build_gold_triples_draft
from scripts.eval_extraction_kc1 import compute_cohens_kappa_from_annotations, evaluate_kc1


def test_kc1_draft_honesty_guard_alias_matching_and_kappa(tmp_path: Path):
    manifest_p = tmp_path / "manifest.json"
    blocks_p = tmp_path / "blocks.jsonl"
    entities_p = tmp_path / "entities.jsonl"
    draft_p = tmp_path / "draft.jsonl"
    iaa_p = tmp_path / "iaa.jsonl"

    manifest_p.write_text(
        json.dumps({
            "version": "test",
            "total_pages": 1,
            "pages": [{"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "page_hash": "h62"}],
        }),
        encoding="utf-8",
    )
    blocks_p.write_text(
        json.dumps({
            "block_id": "blk:62:000",
            "page_id": 62,
            "unit_ids": ["u:62:0000"],
            "rendered_prompt_text": "Lúa đạt năng suất 7 tấn/ha.",
        }) + "\n",
        encoding="utf-8",
    )
    entities_p.write_text(
        json.dumps({
            "entity_key": "crop:lua:oryza_sativa",
            "label": "CayTrong",
            "ten": "Lúa",
            "cach_goi": ["Lúa gạo", "Oryza sativa"],
        }) + "\n",
        encoding="utf-8",
    )

    summary = build_gold_triples_draft(
        manifest_path=manifest_p,
        blocks_path=blocks_p,
        checkpoints_path=tmp_path / "missing.sqlite",
        out_draft_path=draft_p,
        out_iaa_path=iaa_p,
    )
    assert summary["total_draft_blocks"] == 1
    assert summary["iaa_blocks"] == 1

    # 1) Honesty guard: bản nháp DRAFT_NEEDS_HUMAN_REVIEW tuyệt đối không được báo KC1_PASSED
    rep_draft = evaluate_kc1(
        gold_path=draft_p,
        pred_records=[],
        checkpoints_path=None,
        entities_path=entities_p,
        iaa_path=iaa_p,
    )
    assert rep_draft["official_kc1_verdict"] == "UNVERIFIED_DRAFT_ONLY"
    assert rep_draft["kc1_passed"] is False

    # 2) Khi HUMAN_VERIFIED + khớp alias ('Lúa gạo' == 'Lúa'), tính PRF1 đạt 1.0
    verified_p = tmp_path / "verified.jsonl"
    verified_p.write_text(
        json.dumps({
            "block_id": "blk:62:000",
            "page_id": 62,
            "annotation_status": "HUMAN_VERIFIED",
            "result": {
                "entities": [{"local_id": "e1", "sub_label": "CayTrong", "ten": "Lúa"}],
                "trait_observations": [
                    {"local_id": "o1", "subject_local_id": "e1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"},
                ],
            },
        }) + "\n",
        encoding="utf-8",
    )
    pred = [{
        "block_id": "blk:62:000",
        "page_id": 62,
        "result": {
            "entities": [{"local_id": "p1", "sub_label": "CayTrong", "ten": "Lúa gạo"}],
            "trait_observations": [
                {"local_id": "o1", "subject_local_id": "p1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"},
            ],
        },
    }]
    rep_ok = evaluate_kc1(
        gold_path=verified_p,
        pred_records=pred,
        checkpoints_path=None,
        entities_path=entities_p,
        iaa_path=None,
    )
    assert rep_ok["official_kc1_verdict"] == "KC1_PASSED"
    assert rep_ok["kc1_passed"] is True
    assert rep_ok["prf1"]["micro"]["precision"] == 1.0
    assert rep_ok["prf1"]["micro"]["recall"] == 1.0

    # 3) Positive specific agreement F1 (chính cho trích xuất mở; không bịa both_no)
    k_same = compute_cohens_kappa_from_annotations(pred, pred)
    assert k_same["positive_specific_agreement_f1"] == 1.0
    assert k_same["both_no"] is None
    assert k_same["kappa"] is None
    k_diff = compute_cohens_kappa_from_annotations(
        pred,
        [{"block_id": "blk:62:000", "result": {"entities": [], "trait_observations": []}}],
    )
    assert k_diff["positive_specific_agreement_f1"] < 0.5
    assert k_diff["kappa"] is None

    # Khi có candidate pool xác định mới tính Cohen's kappa
    k_pooled = compute_cohens_kappa_from_annotations(
        pred,
        [{"block_id": "blk:62:000", "result": {"entities": [], "trait_observations": []}}],
        candidate_pool_size=20,
    )
    assert k_pooled["kappa"] is not None
    assert k_pooled["kappa"] < 0.5


def test_kc1_export_human_review_excel(tmp_path: Path):
    from openpyxl import load_workbook

    from scripts.eval_extraction_kc1 import export_kc1_human_review_excel

    draft_p = tmp_path / "draft.jsonl"
    iaa_p = tmp_path / "iaa.jsonl"
    xlsx_p = tmp_path / "Wikicrop_KC1_Gold_Human_Review.xlsx"

    draft_p.write_text(
        json.dumps({
            "block_id": "blk:62:000",
            "page_id": 62,
            "page_title": "Lúa",
            "page_type": "taxon_or_crop",
            "unit_ids": ["u:62:0000"],
            "source_text": "Lúa đạt năng suất 7 tấn/ha.",
            "annotation_status": "DRAFT_NEEDS_HUMAN_REVIEW",
            "candidate_result": {
                "entities": [{"local_id": "e1", "sub_label": "CayTrong", "ten": "Lúa"}],
                "trait_observations": [{"local_id": "o1", "trait_name": "Năng suất", "raw_value": "7", "unit_raw": "tấn/ha"}],
            },
        }) + "\n",
        encoding="utf-8",
    )
    iaa_p.write_text(
        json.dumps({
            "block_id": "blk:62:000",
            "page_id": 62,
            "page_title": "Lúa",
            "unit_ids": ["u:62:0000"],
            "source_text": "Lúa đạt năng suất 7 tấn/ha.",
            "annotation_status": "PENDING_DUAL_HUMAN_ANNOTATION",
        }) + "\n",
        encoding="utf-8",
    )

    out_info = export_kc1_human_review_excel(draft_path=draft_p, iaa_path=iaa_p, out_xlsx=xlsx_p)
    assert out_info["gold_rows"] == 1
    assert out_info["iaa_rows"] == 1
    assert xlsx_p.exists()

    wb = load_workbook(xlsx_p)
    assert wb.sheetnames == ["KC1_Gold_108_Blocks", "KC1_IAA_43_Blocks"]
    ws1 = wb["KC1_Gold_108_Blocks"]
    headers1 = [c.value for c in ws1[1]]
    assert "source_text" in headers1
    assert "annotator_1_verdict" in headers1
    assert "annotator_2_verdict" in headers1
    ws2 = wb["KC1_IAA_43_Blocks"]
    headers2 = [c.value for c in ws2[1]]
    assert "annotator_1_entities_json" in headers2
    assert "annotator_2_entities_json" in headers2
