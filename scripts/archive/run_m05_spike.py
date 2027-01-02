"""M0.5: Chạy thử nghiệm 5 ExtractionBlock thực tế qua agy.exe headless để đo latency, schema pass và Gate 1."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from wikicrop_kg.config import settings
from wikicrop_kg.extract.agy_transport import AgyError, AgyTransport
from wikicrop_kg.extract.checkpoint_store import CheckpointStore
from wikicrop_kg.extract.extractor import BlockExtractor


def pick_spike_blocks(blocks_jsonl: Path, pages_jsonl: Path) -> list[dict[str, Any]]:
    blocks = [json.loads(ln) for ln in blocks_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    pages = [json.loads(ln) for ln in pages_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_title = {p["title"]: p["page_id"] for p in pages}

    selected: list[dict[str, Any]] = []
    seen_bids: set[str] = set()

    def _pick(cond, label: str) -> None:
        for b in blocks:
            if b["block_id"] in seen_bids:
                continue
            if cond(b):
                seen_bids.add(b["block_id"])
                selected.append({"spike_role": label, **b})
                return

    lua_pid = by_title.get("Lúa")
    man_pid = by_title.get("Mận")
    duahau_guide_pid = by_title.get("Kỹ thuật trồng và chăm sóc dưa hấu")
    luami_pid = by_title.get("Lúa mì")

    _pick(
        lambda b: b["page_id"] == lua_pid and any(c["chunk_kind"] == "table_row_batch" for c in b["chunks"]),
        "lua_84row_table_batch",
    )
    _pick(lambda b: b["page_id"] == man_pid, "man_homonym_conflict")
    _pick(lambda b: b["page_id"] == duahau_guide_pid, "duahau_fertilizer_cultivation")
    _pick(lambda b: b["page_id"] == luami_pid, "luami_gen_data")
    _pick(
        lambda b: b["context_card"].get("plantdb_id") is not None,
        "plantdb_variety",
    )
    return selected


def main() -> None:
    stage1_dir = settings.data_dir / "stage1"
    spike_blocks = pick_spike_blocks(stage1_dir / "extraction_blocks.jsonl", stage1_dir / "pages.jsonl")

    # Verify zero external API keys in sanitized subprocess env
    sanitized_env = AgyTransport.build_sanitized_env()
    leaked_api_keys = [k for k in sanitized_env if "API_KEY" in k.upper() or "SECRET" in k.upper()]

    transport = AgyTransport()
    ckpt_path = settings.data_dir / "checkpoints.sqlite"
    store = CheckpointStore(ckpt_path)
    extractor = BlockExtractor(transport=transport, checkpoint_store=store, run_id="m05-spike")

    records: list[dict[str, Any]] = []
    total_start = time.monotonic()
    for blk in spike_blocks:
        role = blk.pop("spike_role")
        t0 = time.monotonic()
        try:
            res, trace = extractor.extract_block(blk, force=False)
            elapsed = round(time.monotonic() - t0, 2)
            records.append({
                "spike_role": role,
                "block_id": blk["block_id"],
                "page_id": blk["page_id"],
                "page_title": blk["page_title"],
                "status": "OK",
                "elapsed_s": elapsed,
                "model_used": trace["calls"][-1]["model"] if trace["calls"] else "",
                "repairs_used": trace["repairs_used"],
                "escalated_reason": trace["escalated_reason"],
                "counts": {
                    "entities": len(res.entities),
                    "trait_observations": len(res.trait_observations),
                    "pesticide_guidances": len(res.pesticide_guidances),
                    "cultivation_steps": len(res.cultivation_steps),
                    "direct_relations": len(res.direct_relations),
                },
            })
        except AgyError as exc:
            elapsed = round(time.monotonic() - t0, 2)
            records.append({
                "spike_role": role,
                "block_id": blk["block_id"],
                "page_id": blk["page_id"],
                "page_title": blk["page_title"],
                "status": "ERROR",
                "elapsed_s": elapsed,
                "error": str(exc),
            })
            if "AGY_AUTH_REQUIRED" in str(exc):
                break

    store.close()
    total_elapsed = round(time.monotonic() - total_start, 2)
    ok_count = sum(1 for r in records if r["status"] == "OK")
    report = {
        "total_attempted": len(records),
        "succeeded": ok_count,
        "pass_rate": round(ok_count / max(1, len(records)), 3),
        "total_elapsed_s": total_elapsed,
        "avg_elapsed_s": round(total_elapsed / max(1, len(records)), 2),
        "leaked_api_keys_in_agy_env": leaked_api_keys,
        "records": records,
    }
    out_dir = settings.data_dir / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "m05_spike_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
