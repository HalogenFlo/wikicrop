"""Bổ sung tăng trưởng 13 bài viết mới từ `wikicrop.lab.io.vn` api.php vào `data/stage1_v60/` (idempotent)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from wikicrop_kg.ingest.block_builder import build_stage1_artifacts
from wikicrop_kg.ingest.sql_mcr_reader import RawWikiPage, WikiCorpus
from wikicrop_kg.ingest.stage1_v60 import (
    _render_block_prompt,
    build_stage1_v60_unit_text,
)

LIVE_API_BASE = "https://wikicrop.lab.io.vn/wikicrop/api.php"
NEW_TITLES = [
    "Bông vải L18",
    "Bông vải VN01-2",
    "Bông vải VN02-2",
    "Bông vải VN15",
    "Bông vải VN20",
    "Bông vải VN35",
    "Mù tạt đen",
    "Mù tạt nâu",
    "Cam mật không hạt",
    "Danh sách giống cam",
    "Kỹ thuật trồng và chăm sóc cam",
    "Danh sách giống sầu riêng",
    "Kỹ thuật trồng và chăm sóc sầu riêng",
]


def _atomic_write_text(target: Path, content: str) -> None:
    """Write text atomically via a same-directory temp file and os.replace."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=str(target.parent),
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_append_jsonl(target: Path, new_rows: list[dict[str, Any]]) -> None:
    existing = target.read_text(encoding="utf-8") if target.is_file() else ""
    if existing and not existing.endswith("\n"):
        existing += "\n"
    addition = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in new_rows)
    _atomic_write_text(target, existing + addition)


def fetch_delta(out_path: Path) -> int:
    """Tải đúng 13 bài viết mới qua HTTPS api.php chính thức của WikiCrop."""
    records: list[dict[str, Any]] = []
    # Chia batch 5 tiêu đề để response gọn và ổn định
    for start in range(0, len(NEW_TITLES), 5):
        batch = NEW_TITLES[start : start + 5]
        cont_params: dict[str, str] = {}
        seen_cont: set[tuple[tuple[str, str], ...]] = set()
        merged_pages: dict[int, dict[str, Any]] = {}
        missing_warned: set[str] = set()
        while True:
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "titles": "|".join(batch),
                    "prop": "revisions|categories|links",
                    "rvprop": "ids|timestamp|content",
                    "rvslots": "main",
                    "plnamespace": "0",
                    "pllimit": "max",
                    "cllimit": "max",
                    "format": "json",
                    "formatversion": "2",
                    **cont_params,
                }
            )
            url = f"{LIVE_API_BASE}?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "WikiCrop-DeltaSync/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            for page in payload.get("query", {}).get("pages", []):
                if page.get("missing"):
                    mtitle = str(page.get("title") or "")
                    if mtitle not in missing_warned:
                        missing_warned.add(mtitle)
                        print(f"[WARN] Missing on live wiki: {page.get('title')}", file=sys.stderr)
                    continue
                pid = int(page["pageid"])
                entry = merged_pages.setdefault(
                    pid,
                    {
                        "pageid": pid,
                        "title": str(page.get("title") or ""),
                        "revisions": [],
                        "categories": [],
                        "links": [],
                    },
                )
                if page.get("revisions") and not entry["revisions"]:
                    entry["revisions"] = list(page["revisions"])
                entry["categories"].extend(page.get("categories") or [])
                entry["links"].extend(page.get("links") or [])

            cont = payload.get("continue")
            if not isinstance(cont, dict) or not cont:
                break
            cont_items = tuple(sorted((str(k), str(v)) for k, v in cont.items()))
            if cont_items in seen_cont:
                break
            seen_cont.add(cont_items)
            cont_params = dict(cont_items)

        for page in merged_pages.values():
            revs = page.get("revisions") or []
            if not revs:
                print(f"[WARN] No revisions: {page.get('title')}", file=sys.stderr)
                continue
            rev = revs[0]
            slot_main = (rev.get("slots") or {}).get("main") or {}
            wikitext = str(slot_main.get("content") or "")
            cats = list(
                dict.fromkeys(
                    str(c.get("title") or "").replace("Thể loại:", "").replace("Category:", "").strip()
                    for c in (page.get("categories") or [])
                    if c.get("title")
                )
            )
            links = list(
                dict.fromkeys(
                    str(lk.get("title") or "").strip()
                    for lk in (page.get("links") or [])
                    if lk.get("title")
                )
            )
            records.append(
                {
                    "page_id": int(page["pageid"]),
                    "title": str(page["title"]),
                    "title_db": str(page["title"]).replace(" ", "_"),
                    "page_latest": int(rev.get("revid") or 0),
                    "timestamp": str(rev.get("timestamp") or ""),
                    "wikitext": wikitext,
                    "categories": cats,
                    "links": links,
                }
            )
    records.sort(key=lambda r: r["page_id"])
    _atomic_write_text(out_path, json.dumps(records, ensure_ascii=False, indent=2))
    print(f"FETCHED {len(records)}/{len(NEW_TITLES)} pages -> {out_path}")
    for r in records:
        print(f"  + pid={r['page_id']} title={r['title']!r} rev={r['page_latest']} chars={len(r['wikitext'])}")
    return 0 if len(records) == len(NEW_TITLES) else 2


def apply_stage1(delta_path: Path, stage1_dir: Path) -> int:
    """Chạy Stage 1 + làm sạch v6.0 cho các trang chưa có trong `data/stage1_v60/` (không sửa trang cũ)."""
    records = json.loads(delta_path.read_text(encoding="utf-8"))
    pages_p = stage1_dir / "pages.jsonl"
    units_p = stage1_dir / "text_units.jsonl"
    blocks_p = stage1_dir / "extraction_blocks.jsonl"
    uid_map_p = stage1_dir / "unit_id_map.json"

    existing_pages = [json.loads(ln) for ln in pages_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    existing_pids = {int(p["page_id"]) for p in existing_pages}
    existing_titles = {str(p["title"]).strip().lower() for p in existing_pages}
    all_titles = existing_titles | {str(r.get("title") or "").strip().lower() for r in records if r.get("title")}

    new_raw_pages: list[RawWikiPage] = []
    for r in records:
        pid = int(r["page_id"])
        title = str(r["title"]).strip()
        if pid in existing_pids or title.lower() in existing_titles:
            print(f"[SKIP] Already in stage1_v60: pid={pid} {title!r}")
            continue
        resolved = [lk for lk in (r.get("links") or []) if lk.strip().lower() in all_titles]
        unresolved = [lk for lk in (r.get("links") or []) if lk.strip().lower() not in all_titles]
        new_raw_pages.append(
            RawWikiPage(
                page_id=pid,
                title_db=str(r["title_db"]),
                title=title,
                is_redirect_flag=False,
                page_latest=int(r.get("page_latest") or 0),
                wikitext=str(r.get("wikitext") or ""),
                wiki_approval_status="pending",
                resolved_links=resolved,
                unresolved_redlinks=unresolved,
                categories=list(r.get("categories") or []),
                plantdb_id=None,
            )
        )

    if not new_raw_pages:
        print("NO_NEW_PAGES: stage1_v60 already up to date.")
        return 0

    corpus = WikiCorpus(
        pages=new_raw_pages,
        plantdb_map={},
        non_empty_categories={},
        stats={"delta_source": str(delta_path), "delta_pages": len(new_raw_pages)},
    )
    out = build_stage1_artifacts(corpus, output_dir=None)

    from wikicrop_kg.ingest.stage1_v60 import fix_broken_order_from_family

    # Check copy-paste similarity against ALL existing page prose snippets
    existing_units_all = [json.loads(ln) for ln in units_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    existing_fingerprints: dict[str, int] = {}
    for eu in existing_units_all:
        txt = str(eu.get("clean_text") or "").strip()
        if len(txt) >= 180 and eu.get("chunk_kind") == "prose_section":
            existing_fingerprints.setdefault(txt[:180].lower(), int(eu["page_id"]))
    for pm in out.pages_meta:
        ibox, bo_fixed = fix_broken_order_from_family(pm.get("infobox") or {})
        if bo_fixed:
            pm["infobox"] = ibox
            pm["source_fixed_flag"] = True

    infobox_by_pid = {int(p["page_id"]): dict(p.get("infobox") or {}) for p in out.pages_meta}
    new_units_v60: list[dict[str, Any]] = []
    units_by_id: dict[str, dict[str, Any]] = {}
    for u in out.text_units:
        ud = asdict(u)
        pid = int(ud["page_id"])
        uv60 = build_stage1_v60_unit_text(ud, infobox=infobox_by_pid.get(pid))
        txt_fp = str(uv60.get("clean_text") or "").strip()[:180].lower()
        if len(txt_fp) >= 180 and uv60.get("chunk_kind") == "prose_section":
            match_pid = existing_fingerprints.get(txt_fp)
            if match_pid is not None and match_pid != pid:
                for pm in out.pages_meta:
                    if int(pm["page_id"]) == pid:
                        fl = list(pm.get("flags") or [])
                        if "source_copy_paste_mismatch" not in fl:
                            fl.append("source_copy_paste_mismatch")
                        pm["flags"] = fl
        new_units_v60.append(uv60)
        units_by_id[str(uv60["unit_id"])] = uv60

    new_blocks_v60: list[dict[str, Any]] = []
    for b in out.extraction_blocks:
        bd = asdict(b)
        chunks_out: list[dict[str, Any]] = []
        has_zero = False
        has_temp = False
        for ch in bd.get("chunks") or []:
            cid = str(ch["chunk_id"])
            u_src = units_by_id.get(cid)
            if u_src is not None:
                c_out = {
                    **ch,
                    "clean_text": u_src["clean_text"],
                    "chunk_kind": u_src["chunk_kind"],
                    "heading_path": u_src["heading_path"],
                }
                has_zero = has_zero or bool(u_src.get("ocr_zero_c_flag"))
                has_temp = has_temp or bool(u_src.get("ocr_temp_suspect_flag"))
            else:
                c_out = dict(ch)
            chunks_out.append(c_out)
        bd["chunks"] = chunks_out
        bd["rendered_prompt_text"] = _render_block_prompt(chunks_out)
        bd["total_chars"] = len(bd["rendered_prompt_text"])
        bd["ocr_zero_c_flag"] = has_zero
        bd["ocr_temp_suspect_flag"] = has_temp
        new_blocks_v60.append(bd)

    _atomic_append_jsonl(pages_p, out.pages_meta)
    _atomic_append_jsonl(units_p, new_units_v60)
    _atomic_append_jsonl(blocks_p, new_blocks_v60)

    if uid_map_p.is_file():
        uid_map = json.loads(uid_map_p.read_text(encoding="utf-8"))
        for u in new_units_v60:
            uid_map[str(u["unit_id"])] = {
                "page_id": int(u["page_id"]),
                "content_hash": u["content_hash"],
                "ocr_zero_c_flag": bool(u.get("ocr_zero_c_flag")),
                "ocr_temp_suspect_flag": bool(u.get("ocr_temp_suspect_flag")),
                "source_fixed_flag": bool(u.get("source_fixed_flag", False)),
                "reanchor_to_page_id": u.get("reanchor_to_page_id"),
                "reanchor_to_title": u.get("reanchor_to_title"),
            }
        _atomic_write_text(uid_map_p, json.dumps(uid_map, ensure_ascii=False, indent=2))

    # Sync stage1_v60_report.json with accurate post-delta totals
    report_p = stage1_dir / "stage1_v60_report.json"
    all_pages_now = [json.loads(ln) for ln in pages_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_units_now = [json.loads(ln) for ln in units_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    all_blocks_now = [json.loads(ln) for ln in blocks_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    report_data = json.loads(report_p.read_text(encoding="utf-8")) if report_p.is_file() else {}
    report_data.update(
        {
            "schema_version": "wikicrop-v6.0-stage1",
            "page_count": len(all_pages_now),
            "unit_count": len(all_units_now),
            "block_count": len(all_blocks_now),
            "ocr_zero_c_flagged": sum(1 for u in all_units_now if u.get("ocr_zero_c_flag")),
            "ocr_temp_suspect_flagged": sum(1 for u in all_units_now if u.get("ocr_temp_suspect_flag")),
            "source_fixed_count": sum(1 for u in all_units_now if u.get("source_fixed_flag")),
            "reanchored_unit_count": sum(1 for u in all_units_now if u.get("reanchor_to_page_id") is not None),
        }
    )
    _atomic_write_text(report_p, json.dumps(report_data, ensure_ascii=False, indent=2))

    print(
        f"APPENDED_STAGE1_V60: new_pages={len(out.pages_meta)} "
        f"new_units={len(new_units_v60)} new_blocks={len(new_blocks_v60)}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and append new live WikiCrop articles into stage1_v60.")
    parser.add_argument("--delta-file", default="data/live_wiki_delta_20261123.json")
    parser.add_argument("--stage1-dir", default="data/stage1_v60")
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--apply-stage1", action="store_true")
    args = parser.parse_args()
    if args.fetch_only:
        return fetch_delta(Path(args.delta_file))
    if args.apply_stage1:
        return apply_stage1(Path(args.delta_file), Path(args.stage1_dir))
    parser.error("Specify --fetch-only or --apply-stage1")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
