"""Xuất hồ sơ kiểm toán toàn diện WikiCrop-KG v5.6 (JSONL cục bộ + READ-ONLY Live Neo4j) cho CDP Research Orchestrator."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader
from wikicrop_kg.graph.schema_contract import ALLOWED_DOMAIN_REL_SIGNATURES, is_domain_rel_allowed


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _inspect_local_index(index_dir: Path) -> dict[str, Any]:
    ents = _load_jsonl(index_dir / "entities.jsonl")
    rels = _load_jsonl(index_dir / "relationships.jsonl")
    facts = _load_jsonl(index_dir / "facts.jsonl")
    comms = _load_jsonl(index_dir / "communities.jsonl")
    units = _load_jsonl(index_dir / "text_units.jsonl")
    unit_map = {u["unit_id"]: u for u in units}
    ent_map = {e["entity_key"]: e for e in ents}

    label_counts = Counter(e["label"] for e in ents)
    rel_counts = Counter(r["rel_type"] for r in rels)
    fact_counts = Counter(f.get("fact_type") for f in facts)
    sig_counts = Counter((r["src_label"], r["rel_type"], r["dst_label"]) for r in rels)
    invalid_sigs = [
        {"sig": list(s), "count": c}
        for s, c in sig_counts.items()
        if not is_domain_rel_allowed(s[1], s[0], s[2])
    ]

    # Đối chiếu các ca nghi vấn ngữ nghĩa
    nhiem_rels = [
        {
            "src_key": r["src_key"],
            "src_name": r["src_name"],
            "dst_key": r["dst_key"],
            "dst_name": r["dst_name"],
            "unit_id": (r.get("props") or {}).get("unit_id", ""),
            "quote": (r.get("props") or {}).get("quote", ""),
            "qualifier": (r.get("props") or {}).get("qualifier_text", ""),
        }
        for r in rels
        if r["rel_type"] == "NHIEM"
    ]

    # Trùng tên gần đúng cùng nhãn (bỏ dấu câu & khoảng trắng)
    by_lbl_alnum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in ents:
        k = re.sub(r"[^0-9a-zà-ỹđ]+", "", norm_vi_key(e.get("ten", "")))
        if len(k) >= 4:
            by_lbl_alnum[(e["label"], k)].append(e)
    alnum_dups = [
        {
            "label": lbl,
            "norm": nk,
            "items": [{"key": x["entity_key"], "ten": x["ten"]} for x in xs],
        }
        for (lbl, nk), xs in by_lbl_alnum.items()
        if len(xs) > 1
    ]

    # Trùng tên khác nhãn (cross-label homonyms)
    by_ten_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in ents:
        nk = norm_vi_key(e.get("ten", ""))
        if nk:
            by_ten_norm[nk].append(e)
    cross_label_names = [
        {"ten_norm": nk, "items": [{"label": x["label"], "key": x["entity_key"], "ten": x["ten"]} for x in xs]}
        for nk, xs in by_ten_norm.items()
        if len({x["label"] for x in xs}) > 1
    ]

    # Các nút TacGiaDonVi dài / nghi chưa gộp
    tacgia_dau_do = [
        {"key": e["entity_key"], "ten": e["ten"]}
        for e in ents
        if e["label"] == "TacGiaDonVi" and "đậu đỗ" in e.get("ten", "").lower()
    ]
    tacgia_vien_lua = [
        {"key": e["entity_key"], "ten": e["ten"]}
        for e in ents
        if e["label"] == "TacGiaDonVi" and "viện lúa" in e.get("ten", "").lower()
    ]

    # Kiểm tra LIEN_QUAN_DEN breakdown + sample
    lqd = [r for r in rels if r["rel_type"] == "LIEN_QUAN_DEN"]
    lqd_breakdown = Counter((r["src_label"], r["dst_label"]) for r in lqd)
    lqd_samples = [
        {
            "src": f"{r['src_label']}:{r['src_name']}",
            "dst": f"{r['dst_label']}:{r['dst_name']}",
            "quote": ((r.get("props") or {}).get("quote") or "")[:160],
        }
        for r in lqd[:35]
    ]

    # Kiểm tra DOI_CHUNG_VOI vs baseline_subject_name
    doi_chung_rels = [r for r in rels if r["rel_type"] == "DOI_CHUNG_VOI"]
    rel_obs = [f for f in facts if f.get("value_nature") in ("relative_delta", "relative_ratio")]
    rel_obs_with_baseline = [f for f in rel_obs if f.get("baseline_subject_name")]

    # Kiểm tra cặp GiaiDoanSinhTruong 12 năm tuổi vs 1-2 năm tuổi
    stage_12_facts = []
    for f in facts:
        ph = str(f.get("phase") or f.get("growth_stage") or "")
        if "12 năm" in ph or "1-2 năm" in ph:
            ev = (f.get("evidence") or [{}])[0]
            stage_12_facts.append({
                "fact_id": f["fact_id"],
                "subject": f.get("subject_name"),
                "stage": ph,
                "quote": (ev.get("quote") or "")[:180],
                "unit_id": ev.get("unit_id"),
            })

    # Kiểm tra đơn vị/tính trạng đáng ngờ & cấm BVTV
    banned_facts = [f for f in facts if f.get("regulatory_status") == "banned_or_withdrawn_vn"]
    ocr_temp = [f for f in facts if f.get("ocr_temp_suspect")]
    quarantined = [f for f in facts if f.get("source_quarantined")]

    # Kiểm tra thực thể ngắn <=2 ký tự
    short_ents = [
        {"label": e["label"], "key": e["entity_key"], "ten": e["ten"], "cach_goi": e.get("cach_goi", [])}
        for e in ents
        if len((e.get("ten") or "").strip()) <= 2
    ]

    # Kiểm tra đối xứng / đảo cực nghi vấn trên cùng cặp node
    pair_rels: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rels:
        pair_rels[(r["src_key"], r["dst_key"])].add(r["rel_type"])
    opposing_pairs = []
    for (s, d), rset in pair_rels.items():
        if ("KHANG" in rset and ("BI_HAI_BOI" in rset or "NHIEM" in rset)) or (
            "THICH_HOP_VOI" in rset and "NHAY_CAM_VOI" in rset
        ):
            opposing_pairs.append({
                "src": ent_map.get(s, {}).get("ten", s),
                "dst": ent_map.get(d, {}).get("ten", d),
                "rels": sorted(rset),
            })

    # Kiểm tra cạnh CHUNG_MINH_BOI bị rỗng quote hoặc không phải structural
    rels_missing_quote = [
        {
            "rel_type": r["rel_type"],
            "src": f"{r['src_label']}:{r['src_name']}",
            "dst": f"{r['dst_label']}:{r['dst_name']}",
            "provenance": (r.get("props") or {}).get("provenance_kind", ""),
        }
        for r in rels
        if not ((r.get("props") or {}).get("quote") or "").strip()
    ]
    missing_quote_by_prov = Counter(x["provenance"] or "NONE" for x in rels_missing_quote)

    # Kiểm tra mẫu phân tầng 17 nhãn & 29 quan hệ
    rng = random.Random(42)
    label_samples: dict[str, list[str]] = {}
    by_lbl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in ents:
        by_lbl[e["label"]].append(e)
    for lbl in sorted(by_lbl):
        items = by_lbl[lbl]
        picked = rng.sample(items, min(8, len(items)))
        label_samples[lbl] = [f"{p['ten']} ({p['entity_key']})" for p in picked]

    rel_samples: dict[str, list[str]] = {}
    by_rt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rels:
        by_rt[r["rel_type"]].append(r)
    for rt in sorted(by_rt):
        items = by_rt[rt]
        picked = rng.sample(items, min(4, len(items)))
        rel_samples[rt] = [
            f"{p['src_label']}:{p['src_name']} -[{rt}]-> {p['dst_label']}:{p['dst_name']}"
            for p in picked
        ]

    # Kiểm tra CO_NGUON_GOC_TU từ SauBenh
    saubenh_origin = [
        {
            "src": r["src_name"],
            "dst_label": r["dst_label"],
            "dst": r["dst_name"],
            "quote": ((r.get("props") or {}).get("quote") or "")[:140],
        }
        for r in rels
        if r["rel_type"] == "CO_NGUON_GOC_TU" and r["src_label"] == "SauBenh"
    ]

    # Kiểm tra các cạnh THUOC_PHAN_LOAI từ SauBenh (Animalia/Fungi/Bacteria)
    saubenh_tax = [
        f"{r['src_name']} -> {r['dst_name']}"
        for r in rels
        if r["rel_type"] == "THUOC_PHAN_LOAI" and r["src_label"] == "SauBenh"
    ]

    return {
        "counts": {
            "entities": len(ents),
            "relationships": len(rels),
            "facts": len(facts),
            "communities": len(comms),
            "text_units": len(units),
        },
        "label_counts": dict(label_counts.most_common()),
        "rel_counts": dict(rel_counts.most_common()),
        "fact_counts": dict(fact_counts.most_common()),
        "invalid_signatures": invalid_sigs,
        "nhiem_rels": nhiem_rels,
        "alnum_dups": alnum_dups,
        "cross_label_homonyms_count": len(cross_label_names),
        "cross_label_homonyms_sample": cross_label_names[:25],
        "tacgia_dau_do": tacgia_dau_do,
        "tacgia_vien_lua": tacgia_vien_lua,
        "lqd_total": len(lqd),
        "lqd_breakdown": {f"{a}->{b}": c for (a, b), c in lqd_breakdown.most_common()},
        "lqd_samples": lqd_samples,
        "doi_chung_voi_rel_count": len(doi_chung_rels),
        "relative_obs_total": len(rel_obs),
        "relative_obs_with_baseline": len(rel_obs_with_baseline),
        "stage_12_facts": stage_12_facts[:10],
        "banned_bvtv_facts": len(banned_facts),
        "ocr_temp_suspect_facts": len(ocr_temp),
        "source_quarantined_facts": len(quarantined),
        "short_ents_count": len(short_ents),
        "short_ents": short_ents[:45],
        "opposing_pairs": opposing_pairs,
        "missing_quote_by_prov": dict(missing_quote_by_prov.most_common()),
        "label_samples": label_samples,
        "rel_samples": rel_samples,
        "saubenh_origin_count": len(saubenh_origin),
        "saubenh_origin_sample": saubenh_origin[:10],
        "saubenh_tax_count": len(saubenh_tax),
        "saubenh_tax_sample": saubenh_tax[:10],
        "unit_check_sample": len(unit_map),
        "allowed_domain_sig_count": len(ALLOWED_DOMAIN_REL_SIGNATURES),
        # Check entities in facts with non-matching label or suspicious types
        "orphan_rel_entities": sum(
            1 for r in rels if r["src_key"] not in ent_map or r["dst_key"] not in ent_map
        ),
    }


def _inspect_live_neo4j_readonly() -> dict[str, Any]:
    """Đọc đối chiếu CHỈ-ĐỌC (READ-ONLY) từ Neo4j AuraDB."""
    try:
        loader = Neo4jV51Loader()
    except (OSError, RuntimeError, ValueError) as exc:
        return {"connected": False, "error": str(exc)}
    try:
        with loader.driver.session(database=loader.database) as sess:
            runs = sess.run(
                "MATCH (r:PhienChay) RETURN r.run_id AS run_id, r.schema_version AS schema_version, r.status AS status"
            ).data()
            label_rows = sess.run(
                """
                MATCH (n)
                UNWIND labels(n) AS lbl
                RETURN lbl, count(*) AS cnt
                ORDER BY cnt DESC
                """
            ).data()
            rel_rows = sess.run(
                """
                MATCH ()-[r]->()
                RETURN type(r) AS rel_type, count(*) AS cnt
                ORDER BY cnt DESC
                """
            ).data()
            doi_chung_sigs = sess.run(
                """
                MATCH (a)-[r:DOI_CHUNG_VOI]->(b)
                RETURN labels(a) AS src_labels, labels(b) AS dst_labels, count(*) AS cnt
                ORDER BY cnt DESC
                """
            ).data()
            bad_domain_sigs = sess.run(
                """
                MATCH (a:ThucTheCayTrong|KhaiNiemMien)-[r]->(b:ThucTheCayTrong|KhaiNiemMien)
                RETURN [x IN labels(a) WHERE NOT x IN ['ThucTheCayTrong','KhaiNiemMien']][0] AS sl,
                       type(r) AS rt,
                       [x IN labels(b) WHERE NOT x IN ['ThucTheCayTrong','KhaiNiemMien']][0] AS dl,
                       count(*) AS cnt
                ORDER BY cnt DESC
                """
            ).data()
            invalid_live = [
                r
                for r in bad_domain_sigs
                if r["sl"] and r["dl"] and not is_domain_rel_allowed(r["rt"], r["sl"], r["dl"])
            ]
            quarantined_comm = sess.run(
                """
                MATCH (c:CongDong)-[:TOM_TAT]->(e)
                WHERE coalesce(e.source_quarantined, false) = true
                   OR coalesce(e.ten, '') CONTAINS 'Mù tạt trắng'
                RETURN c.community_key AS ck, e.ten AS ten
                """
            ).data()
            banned_live = sess.run(
                """
                MATCH (f:DuKienNongHoc)
                WHERE f.regulatory_status = 'banned_or_withdrawn_vn'
                RETURN labels(f) AS lbls, count(*) AS cnt
                """
            ).data()
            return {
                "connected": True,
                "database": loader.database,
                "runs": runs,
                "label_counts": {r["lbl"]: r["cnt"] for r in label_rows},
                "rel_counts": {r["rel_type"]: r["cnt"] for r in rel_rows},
                "doi_chung_voi_signatures": doi_chung_sigs,
                "invalid_domain_signatures": invalid_live,
                "quarantined_community_hits": quarantined_comm,
                "banned_bvtv_live": banned_live,
                "domain_rel_total_live": sum(r["cnt"] for r in bad_domain_sigs),
            }
    except (OSError, RuntimeError, ValueError) as exc:
        return {"connected": False, "error": str(exc)}
    finally:
        loader.close()


def _write_seed_markdowns(
    out_dir: Path,
    local_stats: dict[str, Any],
    live_stats: dict[str, Any],
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    # File 1: Tổng quan Schema, Counts & Đối khớp Local v5.6 vs Live Neo4j
    lines_1 = [
        "# WikiCrop-KG v5.6 — Hồ sơ Kiểm toán Schema, Node & Quan hệ (Local + Live Neo4j)",
        "",
        "## 1. Quy mô Local Index (`data/graphrag_index_v56`)",
        f"- Entities (17 nhãn miền): **{local_stats['counts']['entities']}**",
        f"- Relationships (quan hệ miền trong JSONL): **{local_stats['counts']['relationships']}**",
        f"- Facts (3 nhãn N-ary): **{local_stats['counts']['facts']}** ({local_stats['fact_counts']})",
        f"- Communities (`CongDong`): **{local_stats['counts']['communities']}**",
        f"- Text units (`DoanVanBan`): **{local_stats['counts']['text_units']}**",
        f"- Invalid domain signatures (JSONL): **{len(local_stats['invalid_signatures'])}**",
        f"- Orphan relationship endpoints: **{local_stats['orphan_rel_entities']}**",
        f"- Opposing polarity pairs (`KHANG` vs `BI_HAI_BOI/NHIEM` hoặc `THICH_HOP_VOI` vs `NHAY_CAM_VOI`): **{len(local_stats['opposing_pairs'])}**",
        f"- Facts gắn `banned_or_withdrawn_vn`: **{local_stats['banned_bvtv_facts']}**",
        f"- Facts gắn `ocr_temp_suspect`: **{local_stats['ocr_temp_suspect_facts']}**",
        f"- Facts gắn `source_quarantined`: **{local_stats['source_quarantined_facts']}**",
        f"- Quan hệ `DOI_CHUNG_VOI` (JSONL): **{local_stats['doi_chung_voi_rel_count']}**",
        f"- Quan sát so sánh (`relative_delta`/`relative_ratio`): **{local_stats['relative_obs_with_baseline']} / {local_stats['relative_obs_total']}** có `baseline_subject_name`",
        "",
        "## 2. Phân bố 17 Nhãn Thực thể Miền (kèm mẫu ngẫu nhiên phân tầng)",
    ]
    for lbl, cnt in local_stats["label_counts"].items():
        samples = "; ".join(local_stats["label_samples"].get(lbl, [])[:6])
        lines_1.append(f"- `{lbl}`: **{cnt}** — Mẫu: {samples}")

    lines_1.extend([
        "",
        "## 3. Phân bố 29 Loại Quan hệ Miền (kèm mẫu ngẫu nhiên)",
    ])
    for rt, cnt in local_stats["rel_counts"].items():
        samples = "; ".join(local_stats["rel_samples"].get(rt, [])[:3])
        lines_1.append(f"- `{rt}`: **{cnt}** — Mẫu: {samples}")

    lines_1.extend([
        "",
        "## 4. Đối khớp Live Neo4j AuraDB (READ-ONLY)",
        f"- Connected: **{live_stats.get('connected')}**",
    ])
    if live_stats.get("connected"):
        lines_1.append(f"- `:PhienChay`: `{json.dumps(live_stats.get('runs'), ensure_ascii=False)}`")
        lines_1.append(f"- Invalid domain signatures trên Live Neo4j: **{len(live_stats.get('invalid_domain_signatures') or [])}**")
        if live_stats.get("invalid_domain_signatures"):
            lines_1.append(f"  - Chi tiết: `{json.dumps(live_stats['invalid_domain_signatures'][:15], ensure_ascii=False)}`")
        lines_1.append(f"- `DOI_CHUNG_VOI` trên Live Neo4j (theo nhãn nguồn -> đích): `{json.dumps(live_stats.get('doi_chung_voi_signatures'), ensure_ascii=False)}`")
        lines_1.append(f"- Tổng cạnh domain trên Live Neo4j: **{live_stats.get('domain_rel_total_live')}**")
        lines_1.append(f"- Cộng đồng rò rỉ trang cách ly: `{json.dumps(live_stats.get('quarantined_community_hits'), ensure_ascii=False)}`")
        lines_1.append(f"- Thuốc BVTV cấm gắn nhãn trên Live: `{json.dumps(live_stats.get('banned_bvtv_live'), ensure_ascii=False)}`")
        # So sánh số node/rel quan trọng giữa JSONL và Live Neo4j
        live_labels = live_stats.get("label_counts") or {}
        live_rels = live_stats.get("rel_counts") or {}
        diffs_lbl = {
            lbl: (cnt, live_labels.get(lbl, 0))
            for lbl, cnt in local_stats["label_counts"].items()
            if live_labels.get(lbl, 0) != cnt
        }
        diffs_rel = {
            rt: (cnt, live_rels.get(rt, 0))
            for rt, cnt in local_stats["rel_counts"].items()
            if live_rels.get(rt, 0) != cnt
        }
        lines_1.append(f"- Lệch số node theo nhãn (JSONL vs Live): `{json.dumps(diffs_lbl, ensure_ascii=False)}`")
        lines_1.append(f"- Lệch số cạnh theo loại (JSONL vs Live): `{json.dumps(diffs_rel, ensure_ascii=False)}`")
    else:
        lines_1.append(f"- Lỗi kết nối READ-ONLY: `{live_stats.get('error')}`")

    f1 = out_dir / "01_wikicrop_v56_schema_and_parity.md"
    f1.write_text("\n".join(lines_1) + "\n", encoding="utf-8")
    written.append(f1)

    # File 2: Danh sách các ca nghi vấn ngữ nghĩa & khoảng trống Cypher
    lines_2 = [
        "# WikiCrop-KG v5.6 — Các Ca Nghi vấn Ngữ nghĩa, Trùng lặp & Khoảng trống Truy vấn",
        "",
        "## 1. Cạnh `NHIEM` còn sót (theo spec v5.6 phải chuyển hết sang `BI_HAI_BOI`)",
        f"- Tổng số: **{len(local_stats['nhiem_rels'])}**",
    ]
    for item in local_stats["nhiem_rels"]:
        lines_2.append(
            f"  - `{item['src_name']}` (`{item['src_key']}`) -[NHIEM]-> `{item['dst_name']}` (`{item['dst_key']}`) | unit `{item['unit_id']}` | quote: \"{item['quote']}\""
        )

    lines_2.extend([
        "",
        "## 2. Trùng tên gần đúng cùng nhãn (bỏ dấu câu & khoảng trắng)",
        f"- Tổng số nhóm: **{len(local_stats['alnum_dups'])}**",
    ])
    for d in local_stats["alnum_dups"]:
        lines_2.append(f"  - `{d['label']}` (`{d['norm']}`): {json.dumps(d['items'], ensure_ascii=False)}")

    lines_2.extend([
        "",
        "## 3. Các nút `TacGiaDonVi` nghi chưa gộp hết",
        f"- Nhóm Đậu đỗ ({len(local_stats['tacgia_dau_do'])}): {json.dumps(local_stats['tacgia_dau_do'], ensure_ascii=False)}",
        f"- Nhóm Viện Lúa ({len(local_stats['tacgia_vien_lua'])}): {json.dumps(local_stats['tacgia_vien_lua'], ensure_ascii=False)}",
        "",
        "## 4. Phân rã 138 cạnh chung `LIEN_QUAN_DEN`",
        f"- Breakdown: `{json.dumps(local_stats['lqd_breakdown'], ensure_ascii=False)}`",
        "- Mẫu tiêu biểu:",
    ])
    for s in local_stats["lqd_samples"][:25]:
        lines_2.append(f"  - `{s['src']}` -> `{s['dst']}` | \"{s['quote']}\"")

    lines_2.extend([
        "",
        "## 5. Quan hệ `CO_NGUON_GOC_TU` từ `SauBenh` & `THUOC_PHAN_LOAI` từ `SauBenh`",
        f"- `SauBenh -[CO_NGUON_GOC_TU]-> *`: **{local_stats['saubenh_origin_count']}** — Mẫu: {json.dumps(local_stats['saubenh_origin_sample'][:6], ensure_ascii=False)}",
        f"- `SauBenh -[THUOC_PHAN_LOAI]-> PhanLoaiSinhHoc`: **{local_stats['saubenh_tax_count']}** — Mẫu: {json.dumps(local_stats['saubenh_tax_sample'][:8], ensure_ascii=False)}",
        "",
        "## 6. Cạnh không có `quote` theo loại provenance",
        f"- Breakdown: `{json.dumps(local_stats['missing_quote_by_prov'], ensure_ascii=False)}`",
        "",
        "## 7. Giai đoạn sinh trưởng `12 năm tuổi` vs `1-2 năm tuổi` & Thực thể ngắn (<=2 ký tự)",
        f"- Facts chứa `12 năm`/`1-2 năm`: `{json.dumps(local_stats['stage_12_facts'], ensure_ascii=False)}`",
        f"- Thực thể <=2 ký tự: **{local_stats['short_ents_count']}** — Mẫu: {json.dumps(local_stats['short_ents'][:25], ensure_ascii=False)}",
        "",
        "## 8. Khoảng trống Đồng bộ Cypher 2-hop (`graphrag_query.py:2316,2323`)",
        "- Truy vấn Cypher 2-hop của Neo4j hiện chỉ liệt kê 10 loại cạnh: `BAO_GOM`, `THUOC_PHAN_LOAI`, `BI_HAI_BOI`, `KHANG`, `NHIEM`, `CHONG_CHIU`, `CHUA_HOAT_CHAT`, `LUAN_CANH_VOI`, `CO_XUAT_XU_TU`, `DUOC_CHON_TAO_BOI`.",
        "- Thiếu các cạnh quan trọng đang có trong đồ thị: `DOI_CHUNG_VOI`, `CO_NGUON_GOC_TU`, `THICH_NGHI_TAI`, `PHAT_SINH_TAI`, `CHIU_DUOC`, `NHAY_CAM_VOI`, `CUNG_CAP_DUONG_CHAT`, `CO_GIAI_DOAN`, `CO_TRIEU_CHUNG`, `XEN_CANH_VOI`, `LAM_GOC_GHEP_CHO`, `KE_NHIEM`, `TRUYEN_BOI`, `THICH_HOP_VOI`, `DUNG_DE`, `CO_TAI_NGUYEN_GEN`.",
    ])

    f2 = out_dir / "02_wikicrop_v56_semantic_anomalies.md"
    f2.write_text("\n".join(lines_2) + "\n", encoding="utf-8")
    written.append(f2)

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Export WikiCrop-KG v5.6 audit dossier (read-only).")
    parser.add_argument("--index-dir", default="data/graphrag_index_v56")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json-out", default="data/runs/audit_v56_live_parity.json")
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()

    local_stats = _inspect_local_index(Path(args.index_dir))
    live_stats = {"connected": False, "skipped": True} if args.skip_live else _inspect_live_neo4j_readonly()
    seed_files = _write_seed_markdowns(Path(args.out_dir), local_stats, live_stats)

    report = {
        "local": local_stats,
        "live_neo4j_readonly": live_stats,
        "seed_files": [str(p) for p in seed_files],
    }
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "json_out": str(json_out), "seed_files": [str(p) for p in seed_files]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
