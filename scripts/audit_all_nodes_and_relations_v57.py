"""Kiểm toán toàn diện 100% nút (17 nhãn miền), dữ kiện N-ary (3 loại) và quan hệ (29 loại) của WikiCrop-KG v5.7."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.schema_contract import is_domain_rel_allowed


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_full_graph_audit(index_dir: Path, out_json: Path, out_md: Path) -> dict[str, Any]:
    ents = _load_jsonl(index_dir / "entities.jsonl")
    rels = _load_jsonl(index_dir / "relationships.jsonl")
    facts = _load_jsonl(index_dir / "facts.jsonl")
    units = _load_jsonl(index_dir / "text_units.jsonl")
    comms = _load_jsonl(index_dir / "communities.jsonl")

    ent_map = {str(e["entity_key"]): e for e in ents}
    label_counts = Counter(str(e["label"]) for e in ents)
    rel_counts = Counter(str(r["rel_type"]) for r in rels)
    fact_counts = Counter(str(f.get("fact_type") or "") for f in facts)
    sig_counts = Counter((str(r["src_label"]), str(r["rel_type"]), str(r["dst_label"])) for r in rels)

    # 1. Nút cô lập (degree = 0 trên cả quan hệ lẫn dữ kiện N-ary)
    connected: set[str] = set()
    for r in rels:
        connected.add(str(r["src_key"]))
        connected.add(str(r["dst_key"]))
    for f in facts:
        if f.get("subject_key"):
            connected.add(str(f["subject_key"]))
        for ck in f.get("concept_keys") or []:
            connected.add(str(ck))
    isolated_nodes = [
        {"entity_key": e["entity_key"], "label": e["label"], "ten": e["ten"]}
        for e in ents
        if str(e["entity_key"]) not in connected
    ]

    # 2. Lỗi schema & tự vòng
    invalid_sigs = [
        {"src_label": s[0], "rel_type": s[1], "dst_label": s[2], "count": c}
        for s, c in sorted(sig_counts.items())
        if not is_domain_rel_allowed(s[1], s[0], s[2])
    ]
    self_loops = [
        {"rel_type": r["rel_type"], "key": r["src_key"]}
        for r in rels
        if str(r["src_key"]) == str(r["dst_key"])
    ]
    orphan_rel_ends = sum(
        1 for r in rels if str(r["src_key"]) not in ent_map or str(r["dst_key"]) not in ent_map
    )

    # 3. Quét OCR nhiệt độ, tuổi cây trong DieuKienMoiTruong, và thực thể cạnh tranh ranh giới
    ocr_deg_leaks = [
        {"entity_key": e["entity_key"], "label": e["label"], "ten": e["ten"]}
        for e in ents
        if re.search(r"\d+\s*o\s*C\b", str(e.get("ten") or ""))
    ]
    plant_age_in_dkmt = [
        {"entity_key": e["entity_key"], "ten": e["ten"]}
        for e in ents
        if str(e["label"]) == "DieuKienMoiTruong"
        and re.search(r"\b(?:năm\s+tuổi|tháng\s+tuổi)\b", str(e.get("ten") or ""), re.IGNORECASE)
    ]
    dkmt_practice_verbs = [
        {"entity_key": e["entity_key"], "ten": e["ten"]}
        for e in ents
        if str(e["label"]) == "DieuKienMoiTruong"
        and re.search(
            r"^(?:bón|tưới|trồng|gieo|phun|cắt|tỉa|làm\s+cỏ|thu\s+hoạch|vườn\s+trồng|không\s+chủ\s+động)\b",
            str(e.get("ten") or ""),
            re.IGNORECASE,
        )
    ]

    # 4. Kiểm toán SauBenh -> SauBenh và NHIEM
    nhiem_count = rel_counts.get("NHIEM", 0)
    sb_self_origin = [
        {"src": r["src_name"], "dst": r["dst_name"]}
        for r in rels
        if r["rel_type"] == "CO_NGUON_GOC_TU"
        and r["src_label"] == "SauBenh"
        and r["dst_label"] == "SauBenh"
        and any(k in norm_vi_key(str(r.get("dst_name") or "")) for k in ("bệnh khô vằn", "bệnh đốm lá"))
    ]

    # 5. Kiểm toán LIEN_QUAN_DEN & quote fallback `TenCayTrong:`
    lqd_rels = [r for r in rels if r["rel_type"] == "LIEN_QUAN_DEN"]
    lqd_by_sig = Counter((str(r["src_label"]), str(r["dst_label"])) for r in lqd_rels)
    lqd_subtypes = Counter(str((r.get("props") or {}).get("relation_subtype") or "untyped") for r in lqd_rels)
    header_fallback_quotes = Counter(
        str(r["rel_type"])
        for r in rels
        if str((r.get("props") or {}).get("quote") or "").startswith("TenCayTrong:")
    )
    page_bridge_rels = [r for r in rels if (r.get("props") or {}).get("provenance") == "page_context_bridge"]
    page_bridge_header_quotes = sum(
        1 for r in page_bridge_rels if str((r.get("props") or {}).get("quote") or "").startswith("TenCayTrong:")
    )

    # 6. Kiểm tra trùng tên chuẩn hóa theo từng nhãn
    dups_by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_lbl_norm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in ents:
        nk = norm_vi_key(str(e.get("ten") or ""))
        if nk:
            by_lbl_norm[(str(e["label"]), nk)].append(e)
    for (lbl, nk), items in sorted(by_lbl_norm.items()):
        if len(items) > 1:
            dups_by_label[lbl].append(
                {"norm": nk, "items": [{"key": x["entity_key"], "ten": x["ten"]} for x in items]}
            )

    # 7. Kiểm tra provenance & DOI_CHUNG_VOI scope
    prov_counts = Counter(str((r.get("props") or {}).get("provenance") or "unspecified") for r in rels)
    doi_chung_scopes = Counter(
        str((r.get("props") or {}).get("relation_scope") or "unspecified")
        for r in rels
        if r["rel_type"] == "DOI_CHUNG_VOI"
    )

    # 8. Tổng hợp số lượng node trong đồ thị Neo4j tương ứng
    total_graph_nodes = len(ents) + len(facts) + len(units) + len(comms)

    report = {
        "index_dir": str(index_dir),
        "totals": {
            "domain_entities": len(ents),
            "n_ary_facts": len(facts),
            "text_units": len(units),
            "communities": len(comms),
            "total_graph_nodes_excl_docs_runs": total_graph_nodes,
            "domain_relationships": len(rels),
            "entity_label_types": len(label_counts),
            "fact_types": len(fact_counts),
            "relationship_types": len(rel_counts),
        },
        "entity_labels": dict(sorted(label_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "fact_types": dict(sorted(fact_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "relationship_types": dict(sorted(rel_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "provenance_counts": dict(sorted(prov_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "anomalies": {
            "isolated_nodes_count": len(isolated_nodes),
            "isolated_nodes_sample": isolated_nodes[:10],
            "invalid_schema_sigs_count": len(invalid_sigs),
            "invalid_schema_sigs": invalid_sigs,
            "self_loops_count": len(self_loops),
            "orphan_rel_ends_count": orphan_rel_ends,
            "ocr_deg_leaks_count": len(ocr_deg_leaks),
            "ocr_deg_leaks": ocr_deg_leaks,
            "plant_age_in_dkmt_count": len(plant_age_in_dkmt),
            "plant_age_in_dkmt": plant_age_in_dkmt,
            "dkmt_practice_verbs_count": len(dkmt_practice_verbs),
            "dkmt_practice_verbs_sample": dkmt_practice_verbs[:15],
            "nhiem_count": nhiem_count,
            "sb_self_disease_origin_count": len(sb_self_origin),
            "exact_dups_by_label_count": sum(len(v) for v in dups_by_label.values()),
            "exact_dups_by_label": dict(dups_by_label),
        },
        "lien_quan_den_audit": {
            "total": len(lqd_rels),
            "by_signature": {f"{s[0]}->{s[1]}": c for s, c in sorted(lqd_by_sig.items(), key=lambda kv: (-kv[1], kv[0]))},
            "by_subtype": dict(sorted(lqd_subtypes.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "quote_grounding_audit": {
            "header_fallback_quotes_total": sum(header_fallback_quotes.values()),
            "header_fallback_quotes_by_rel": dict(header_fallback_quotes),
            "page_context_bridge_total": len(page_bridge_rels),
            "page_context_bridge_header_quotes": page_bridge_header_quotes,
        },
        "doi_chung_voi_scopes": dict(doi_chung_scopes),
        "signature_matrix": [
            {"src_label": s[0], "rel_type": s[1], "dst_label": s[2], "count": c}
            for s, c in sorted(sig_counts.items(), key=lambda kv: (-kv[1], kv[0][1], kv[0][0]))
        ],
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Ma trận Kiểm toán Toàn diện WikiCrop-KG v5.7 (100% Nút & Quan hệ)",
        "",
        f"- **Index:** `{index_dir}`",
        f"- **Thực thể miền:** `{len(ents):,}` nút thuộc `{len(label_counts)}` nhãn miền",
        f"- **Dữ kiện N-ary:** `{len(facts):,}` nút thuộc `{len(fact_counts)}` loại dữ kiện",
        f"- **Đoạn văn bản (`DoanVanBan`):** `{len(units):,}` nút | **Cộng đồng (`CongDong`):** `{len(comms)}` nút",
        f"- **Tổng nút đồ thị (chưa tính `TaiLieuNguon`/`PhienChay`):** `{total_graph_nodes:,}`",
        f"- **Quan hệ miền:** `{len(rels):,}` cạnh thuộc `{len(rel_counts)}` loại quan hệ",
        "",
        "## 1. Kiểm tra Lỗi & Bất thường Toàn đồ thị",
        "",
        "| Hạng mục kiểm toán | Số lượng | Trạng thái |",
        "|---|---:|---|",
        f"| Nút cô lập (degree = 0 trên cả cạnh & fact) | {len(isolated_nodes)} | {'PASS' if len(isolated_nodes) == 0 else 'WARN'} |",
        f"| Chữ ký cạnh sai schema | {len(invalid_sigs)} | {'PASS' if len(invalid_sigs) == 0 else 'FAIL'} |",
        f"| Cạnh tự vòng (`src == dst`) | {len(self_loops)} | {'PASS' if len(self_loops) == 0 else 'FAIL'} |",
        f"| Đầu mút cạnh mồ côi | {orphan_rel_ends} | {'PASS' if orphan_rel_ends == 0 else 'FAIL'} |",
        f"| Lỗi OCR nhiệt độ (`0oC`) | {len(ocr_deg_leaks)} | {'PASS' if len(ocr_deg_leaks) == 0 else 'FAIL'} |",
        f"| Tuổi cây nằm nhầm trong `DieuKienMoiTruong` | {len(plant_age_in_dkmt)} | {'PASS' if len(plant_age_in_dkmt) == 0 else 'WARN'} |",
        f"| Cạnh `NHIEM` còn sót | {nhiem_count} | {'PASS' if nhiem_count == 0 else 'FAIL'} |",
        f"| Cạnh `SauBenh -[CO_NGUON_GOC_TU]-> SauBenh` sai | {len(sb_self_origin)} | {'PASS' if len(sb_self_origin) == 0 else 'FAIL'} |",
        f"| Trùng tên chính xác trong cùng nhãn | {sum(len(v) for v in dups_by_label.values())} | {'PASS' if not dups_by_label else 'WARN'} |",
        f"| Cạnh `LIEN_QUAN_DEN` còn lại (đã phân loại `relation_subtype`) | {len(lqd_rels)} | INFO |",
        f"| Cạnh dùng trích dẫn tiêu đề `TenCayTrong:` | {sum(header_fallback_quotes.values())} | INFO |",
        f"| Cụm động từ canh tác trong `DieuKienMoiTruong` (ghi nhận bảo toàn schema 17 nhãn) | {len(dkmt_practice_verbs)} | INFO |",
        "",
        "## 2. Phân bố Toàn bộ 17 Nhãn Thực thể Miền",
        "",
        "| Nhãn thực thể | Số nút |",
        "|---|---:|",
        *[f"| `{k}` | {v:,} |" for k, v in report["entity_labels"].items()],
        "",
        "## 3. Phân bố Toàn bộ 3 Loại Dữ kiện N-ary",
        "",
        "| Loại dữ kiện | Số nút |",
        "|---|---:|",
        *[f"| `{k}` | {v:,} |" for k, v in report["fact_types"].items()],
        "",
        "## 4. Phân bố Toàn bộ Loại Quan hệ Miền",
        "",
        "| Loại quan hệ | Số cạnh |",
        "|---|---:|",
        *[f"| `{k}` | {v:,} |" for k, v in report["relationship_types"].items()],
        "",
        "## 5. Chi tiết `LIEN_QUAN_DEN` sau Chuẩn hóa v5.7",
        "",
        f"- **Theo chữ ký:** `{report['lien_quan_den_audit']['by_signature']}`",
        f"- **Theo `relation_subtype`:** `{report['lien_quan_den_audit']['by_subtype']}`",
        "",
        "## 6. Top 25 Chữ ký Quan hệ `(src_label, rel_type, dst_label)`",
        "",
        "| Nguồn | Quan hệ | Đích | Số cạnh |",
        "|---|---|---|---:|",
        *[
            f"| `{s['src_label']}` | `{s['rel_type']}` | `{s['dst_label']}` | {s['count']:,} |"
            for s in report["signature_matrix"][:25]
        ],
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Exhaustive full-graph audit of WikiCrop-KG v5.7.")
    parser.add_argument("--index-dir", default="data/graphrag_index_v57")
    parser.add_argument("--out-json", default="data/runs/full_graph_audit_v57_matrix.json")
    parser.add_argument("--out-md", default="data/runs/full_graph_audit_v57_matrix.md")
    args = parser.parse_args()
    rep = run_full_graph_audit(Path(args.index_dir), Path(args.out_json), Path(args.out_md))
    print(json.dumps({"totals": rep["totals"], "anomalies": {k: v for k, v in rep["anomalies"].items() if k.endswith("_count")}, "lqd_total": rep["lien_quan_den_audit"]["total"], "lqd_subtypes": rep["lien_quan_den_audit"]["by_subtype"], "header_quotes": rep["quote_grounding_audit"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
