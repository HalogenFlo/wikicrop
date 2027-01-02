"""WikiCrop-KG v6.0 — Content-hash CDC incremental sync with atomic state persistence."""

from __future__ import annotations

import copy
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import content_hash


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"pages": {}}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("pages"), dict):
        return {"pages": {}}
    return data


def _save_state_atomic(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


def plan_cdc_sync_v60(
    pages: list[dict[str, Any]],
    state_path: Path | str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute incremental CDC diff & next state in memory without persisting to disk."""
    path = Path(state_path)
    state = copy.deepcopy(_load_state(path))
    state_pages: dict[str, dict[str, Any]] = state["pages"]

    skipped_pages: list[Any] = []
    updated_pages: list[Any] = []
    inserted_pages: list[Any] = []
    superseded_fact_ids: list[str] = []

    for page in pages:
        page_id = page.get("page_id")
        pid_key = str(page_id)
        facts = list(page.get("facts") or [])
        new_hash = str(page.get("content_hash") or content_hash(facts))
        new_fact_ids = [str(f["fact_id"]) for f in facts if isinstance(f, dict) and f.get("fact_id")]

        existing = state_pages.get(pid_key)
        if existing is None:
            inserted_pages.append(page_id)
            state_pages[pid_key] = {
                "content_hash": new_hash,
                "fact_ids": new_fact_ids,
            }
        elif str(existing.get("content_hash") or "") == new_hash:
            skipped_pages.append(page_id)
        else:
            old_fact_ids = [str(fid) for fid in (existing.get("fact_ids") or [])]
            new_set = set(new_fact_ids)
            for old_fid in old_fact_ids:
                if old_fid not in new_set:
                    superseded_fact_ids.append(old_fid)
            updated_pages.append(page_id)
            state_pages[pid_key] = {
                "content_hash": new_hash,
                "fact_ids": new_fact_ids,
            }

    active_fact_ids: list[str] = []
    for entry in state_pages.values():
        active_fact_ids.extend(str(fid) for fid in (entry.get("fact_ids") or []))

    summary = {
        "skipped_pages": skipped_pages,
        "updated_pages": updated_pages,
        "inserted_pages": inserted_pages,
        "superseded_fact_ids": superseded_fact_ids,
        "active_fact_ids": active_fact_ids,
    }
    return summary, state


def commit_cdc_state_v60(state_path: Path | str, state: dict[str, Any]) -> None:
    """Persist computed CDC state atomically after DB mutations commit."""
    _save_state_atomic(Path(state_path), state)


def apply_cdc_sync_v60(
    pages: list[dict[str, Any]],
    state_path: Path | str,
    *,
    commit_fn: Callable[[dict[str, Any]], Any] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Incrementally sync pages by content_hash, persisting state ONLY after commit_fn succeeds."""
    summary, next_state = plan_cdc_sync_v60(pages, state_path)
    if commit_fn is not None:
        commit_fn(summary)
    if persist:
        commit_cdc_state_v60(state_path, next_state)
    return summary
