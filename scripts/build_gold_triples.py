"""Sinh bản nháp Gold Extraction Set cho 20 trang khóa SHA-256 (chờ người kiểm duyệt, không tự coi là gold)."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from typing import Any


def build_gold_triples_draft(
    *,
    manifest_path: Path = Path("data/gold_set/manifest.json"),
    blocks_path: Path = Path("data/stage1/extraction_blocks.jsonl"),
    checkpoints_path: Path = Path("data/checkpoints.sqlite"),
    out_draft_path: Path = Path("data/gold_set/gold_triples_draft.jsonl"),
    out_iaa_path: Path = Path("data/gold_set/iaa_5pages_template.jsonl"),
) -> dict[str, Any]:
    """Tạo worksheet bản nháp gán nhãn 20 trang Gold Set và mẫu IAA 5 trang."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gold_pages = {int(p["page_id"]): p for p in manifest.get("pages") or []}

    blocks_by_pid: dict[int, list[dict[str, Any]]] = {}
    for ln in blocks_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        blk = json.loads(ln)
        pid = int(blk["page_id"])
        if pid in gold_pages:
            blocks_by_pid.setdefault(pid, []).append(blk)

    ckpt_by_bid: dict[str, dict[str, Any]] = {}
    if checkpoints_path.exists():
        conn = sqlite3.connect(str(checkpoints_path))
        try:
            for bid, res_json in conn.execute(
                "SELECT block_id, result_json FROM block_extractions WHERE status = 'OK' AND result_json IS NOT NULL"
            ).fetchall():
                ckpt_by_bid[str(bid)] = json.loads(res_json)
        finally:
            conn.close()

    draft_rows: list[dict[str, Any]] = []
    for pid in sorted(gold_pages):
        pinfo = gold_pages[pid]
        for blk in sorted(blocks_by_pid.get(pid, []), key=lambda b: str(b["block_id"])):
            bid = str(blk["block_id"])
            cand = ckpt_by_bid.get(bid) or {
                "block_id": bid,
                "page_id": pid,
                "entities": [],
                "trait_observations": [],
                "pesticide_guidances": [],
                "cultivation_steps": [],
                "direct_relations": [],
            }
            draft_rows.append({
                "block_id": bid,
                "page_id": pid,
                "page_title": pinfo["title"],
                "page_type": pinfo.get("page_type", ""),
                "page_hash": pinfo.get("page_hash", ""),
                "unit_ids": blk.get("unit_ids", []),
                "source_text": blk.get("rendered_prompt_text", ""),
                "annotation_status": "DRAFT_NEEDS_HUMAN_REVIEW",
                "annotator_1": None,
                "annotator_2": None,
                "candidate_result": cand,
                "result": cand,
            })

    out_draft_path.parent.mkdir(parents=True, exist_ok=True)
    out_draft_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in draft_rows) + ("\n" if draft_rows else ""),
        encoding="utf-8",
    )

    # Chọn 5 trang đa dạng cho đo đồng thuận liên người gán (IAA Cohen's kappa)
    iaa_pids: list[int] = []
    seen_types: set[str] = set()
    for p in manifest.get("pages") or []:
        pid = int(p["page_id"])
        pt = str(p.get("page_type") or "")
        if pt not in seen_types:
            seen_types.add(pt)
            iaa_pids.append(pid)
    for p in manifest.get("pages") or []:
        if len(iaa_pids) >= 5:
            break
        pid = int(p["page_id"])
        if pid not in iaa_pids:
            iaa_pids.append(pid)
    iaa_pid_set = set(iaa_pids[:5])
    iaa_rows = [
        {
            "block_id": r["block_id"],
            "page_id": r["page_id"],
            "page_title": r["page_title"],
            "unit_ids": r["unit_ids"],
            "source_text": r["source_text"],
            "annotator_1_verified_result": None,
            "annotator_2_verified_result": None,
            "annotation_status": "PENDING_DUAL_HUMAN_ANNOTATION",
        }
        for r in draft_rows
        if r["page_id"] in iaa_pid_set
    ]
    out_iaa_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in iaa_rows) + ("\n" if iaa_rows else ""),
        encoding="utf-8",
    )
    return {
        "total_gold_pages": len(gold_pages),
        "total_draft_blocks": len(draft_rows),
        "iaa_pages": sorted(iaa_pid_set),
        "iaa_blocks": len(iaa_rows),
        "draft_path": str(out_draft_path),
        "iaa_path": str(out_iaa_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tạo bản nháp gán nhãn 20 trang Gold Set KC-1")
    parser.add_argument("--manifest", default="data/gold_set/manifest.json")
    parser.add_argument("--blocks", default="data/stage1/extraction_blocks.jsonl")
    parser.add_argument("--checkpoints", default="data/checkpoints.sqlite")
    parser.add_argument("--out-draft", default="data/gold_set/gold_triples_draft.jsonl")
    parser.add_argument("--out-iaa", default="data/gold_set/iaa_5pages_template.jsonl")
    args = parser.parse_args(argv)

    summary = build_gold_triples_draft(
        manifest_path=Path(args.manifest),
        blocks_path=Path(args.blocks),
        checkpoints_path=Path(args.checkpoints),
        out_draft_path=Path(args.out_draft),
        out_iaa_path=Path(args.out_iaa),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
