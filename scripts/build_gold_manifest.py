"""M0: Khóa bộ Gold Extraction Set (20 trang đại diện đa cây trồng) với mã băm SHA-256."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import content_hash


def select_gold_pages(pages_jsonl: Path, units_jsonl: Path) -> dict[str, Any]:
    """Chọn 20 trang tiêu biểu phủ đủ bảng, đồng âm, lỗi phân loại, dữ liệu Gen, plantdb_map và trang trùng."""
    pages = [json.loads(ln) for ln in pages_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    units = [json.loads(ln) for ln in units_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_title = {p["title"]: p for p in pages}
    units_by_pid: dict[int, list[dict[str, Any]]] = {}
    for u in units:
        units_by_pid.setdefault(u["page_id"], []).append(u)

    # Named priority pages from empirical corpus audit
    priority_titles = [
        "Lúa",
        "Kỹ thuật trồng và chăm sóc lúa",
        "Kỹ thuật trồng và chăm sóc dưa hấu",
        "Mận",
        "Mận Tam Hoa",
        "Chuối Sứ",
        "Chuối tá quạ",
        "Chuối tạ quạ",
        "Mía",
        "Bông vải",
        "Lúa mì",
        "Ổi sẻ",
        "Hoa kiểng",
        "Lạc",
        "Lạc/Đậu phộng",
    ]
    selected: list[dict[str, Any]] = []
    seen_pids: set[int] = set()

    def _add_page(p: dict[str, Any], role: str) -> None:
        if p["page_id"] in seen_pids or p["page_type"] in {"redirect", "junk"}:
            return
        seen_pids.add(p["page_id"])
        p_units = units_by_pid.get(p["page_id"], [])
        selected.append({
            "page_id": p["page_id"],
            "title": p["title"],
            "page_type": p["page_type"],
            "role": role,
            "page_hash": p["page_hash"],
            "unit_count": len(p_units),
            "unit_hashes": {u["unit_id"]: u["span_hash"] for u in p_units},
        })

    for t in priority_titles:
        if t in by_title:
            _add_page(by_title[t], "priority_benchmark")

    # Add 1 plantdb_map Japanese edamame variety, 1 InfoCropPlant rice variety with Bo=Poaceae bug,
    # 1 variety_list, 1 InfoPlant1 with Gen section, and fill up to 20 pages.
    for p in pages:
        if len(selected) >= 20:
            break
        if p.get("plantdb_id") and "đậu" in p["title"].lower():
            _add_page(p, "plantdb_edamame_variety")
            break

    for p in pages:
        if len(selected) >= 20:
            break
        if "bo_poaceae_taxonomy_bug" in p.get("flags", []):
            _add_page(p, "bo_poaceae_bug_variety")
            break

    for p in pages:
        if len(selected) >= 20:
            break
        if p["page_type"] == "variety_list":
            _add_page(p, "variety_list_page")
            break

    for p in pages:
        if len(selected) >= 20:
            break
        if p.get("has_gen_section"):
            _add_page(p, "gen_section_page")

    for p in pages:
        if len(selected) >= 20:
            break
        if "ocr_temp_suspect" in p.get("flags", []):
            _add_page(p, "ocr_temp_artifact_page")
            break

    # Fill remainder deterministically from active pages with substantial units
    for p in sorted(pages, key=lambda x: x["page_id"]):
        if len(selected) >= 20:
            break
        if len(units_by_pid.get(p["page_id"], [])) >= 4:
            _add_page(p, "diverse_coverage")

    manifest_body = {
        "version": "wikicrop-gold-20-v1",
        "total_pages": len(selected),
        "pages": selected,
    }
    manifest_body["manifest_sha256"] = content_hash(manifest_body)
    return manifest_body


def main() -> None:
    stage1_dir = settings.data_dir / "stage1"
    out_path = settings.data_dir / "gold_set" / "manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = select_gold_pages(stage1_dir / "pages.jsonl", stage1_dir / "text_units.jsonl")
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Locked Gold Set: {manifest['total_pages']} pages | sha256={manifest['manifest_sha256']}")


if __name__ == "__main__":
    main()
