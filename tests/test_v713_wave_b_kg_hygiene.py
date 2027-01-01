"""Regression tests for Wave B KG data, build hygiene, schema, SHACL, loader, and quality gates."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from wikicrop_kg.graph.neo4j_loader_v60 import build_neo4j_load_plan_v60
from wikicrop_kg.graph.projection_v60 import materialize_binary_edges_v60
from wikicrop_kg.graph.quality_gates import _domain_lcc_metrics
from wikicrop_kg.graph.schema_contract import ALLOWED_DOMAIN_REL_SIGNATURES
from wikicrop_kg.graph.soil_amendment import classify_material_role
from wikicrop_kg.verify.shacl_gate import validate_graph_shacl_v60
from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "graphrag_index_v60"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# B1: soil_amendment vai_tro & projection_v60 role-aware DAC_TRI_CHO gate
# ---------------------------------------------------------------------------


def test_b1_classify_material_role_does_not_mislabel_fertilizers_or_supplies() -> None:
    assert classify_material_role("sanphamvattu:rom_ra_kho", "rơm rạ khô", existing_vai_tro="thuoc_bvtv") == "vat_tu_nong_nghiep"
    assert classify_material_role("sanphamvattu:xo_dua", "xơ dừa", existing_vai_tro="thuoc_bvtv") == "vat_tu_nong_nghiep"
    assert classify_material_role("sanphamvattu:tui_bao_trai_chuyen_dung", "Túi bao trái chuyên dùng") == "vat_tu_nong_nghiep"
    assert classify_material_role("sanphamvattu:phan_bon_la", "Phân bón lá", existing_vai_tro="thuoc_bvtv") == "phan_bon"
    assert classify_material_role("sanphamvattu:phan_tom", "phân tôm") == "phan_bon"
    assert classify_material_role("sanphamvattu:trichoderma", "Trichoderma", existing_vai_tro="thuoc_bvtv") == "che_pham_sinh_hoc"
    assert classify_material_role("sanphamvattu:beam_75wp", "Beam 75WP") == "thuoc_bvtv"
    assert classify_material_role("sanphamvattu:kien_vang", "Kiến vàng", existing_vai_tro="thiên địch") == "thiên địch"
    assert classify_material_role("sanphamvattu:phan_huu_co", "Phân hữu cơ") == "cai_tao_dat"


def test_b1_projection_blocks_non_pesticide_dac_tri_cho() -> None:
    entities = [
        {"entity_key": "sanphamvattu:phan_bon_la_giau_lan", "sub_label": "SanPhamVatTu", "ten": "Phân bón lá giàu lân"},
        {"entity_key": "sanphamvattu:voi_bot", "sub_label": "SanPhamVatTu", "ten": "Vôi bột"},
        {"entity_key": "sanphamvattu:rom_ra_kho", "sub_label": "SanPhamVatTu", "ten": "rơm rạ khô"},
        {"entity_key": "sanphamvattu:beam_75wp", "sub_label": "SanPhamVatTu", "ten": "Beam 75WP"},
        {"entity_key": "saubenh:dao_on", "sub_label": "SauBenh", "ten": "Bệnh đạo ôn"},
        {"entity_key": "saubenh:bi_trang_an", "sub_label": "SauBenh", "ten": "Bị trăng ăn"},
    ]
    existing = [
        {"rel_type": "DAC_TRI_CHO", "src_key": "sanphamvattu:phan_bon_la_giau_lan", "dst_key": "saubenh:dao_on", "unit_id": "u:1:1", "quote": "q"},
        {"rel_type": "DAC_TRI_CHO", "src_key": "sanphamvattu:voi_bot", "dst_key": "saubenh:dao_on", "unit_id": "u:1:2", "quote": "q"},
        {"rel_type": "DAC_TRI_CHO", "src_key": "sanphamvattu:rom_ra_kho", "dst_key": "saubenh:dao_on", "unit_id": "u:1:3", "quote": "q"},
        {"rel_type": "DAC_TRI_CHO", "src_key": "sanphamvattu:beam_75wp", "dst_key": "saubenh:bi_trang_an", "unit_id": "u:1:4", "quote": "q"},
        {"rel_type": "DAC_TRI_CHO", "src_key": "sanphamvattu:beam_75wp", "dst_key": "saubenh:dao_on", "unit_id": "u:1:5", "quote": "q"},
    ]
    out = materialize_binary_edges_v60([], existing, entities=entities)
    dac = [(r["src_key"], r["dst_key"]) for r in out if r["rel_type"] == "DAC_TRI_CHO"]
    assert dac == [("sanphamvattu:beam_75wp", "saubenh:dao_on")]


# ---------------------------------------------------------------------------
# B2: Rebuilt graphrag_index_v60 hygiene invariants
# ---------------------------------------------------------------------------


def test_b2_unit_norm_repairs_stale_10x_ocr_and_standardizes_unit_casing() -> None:
    fixed = normalize_observation_unit_v60({
        "attribute_canonical": "Nhiệt độ tối thích",
        "raw_value": "22-30°C",
        "unit_raw": "C",
        "gia_tri_min": 22.0,
        "gia_tri_max": 300.0,
    })
    assert fixed["ocr_temp_suspect"] is False
    assert fixed["unit_anomaly"] is False
    assert fixed["unit_raw"] == "°C"
    assert fixed["canonical_unit"] == "°C"
    assert fixed["gia_tri_min"] == 22.0 and fixed["gia_tri_max"] == 30.0
    assert fixed["canonical_value_min"] == 22.0 and fixed["canonical_value_max"] == 30.0

    for raw_u, exp_u in (("Kcal", "kcal"), ("Loài", "loài"), ("bông/m2", "bông/m²"), ("m3/ha", "m³/ha")):
        res = normalize_observation_unit_v60({
            "attribute_canonical": "Chỉ tiêu",
            "raw_value": "10",
            "unit_raw": raw_u,
            "gia_tri_min": 10.0,
            "gia_tri_max": 10.0,
        })
        assert res["canonical_unit"] == exp_u


def test_b2_rebuilt_v60_index_quarantine_dedup_roles_ocr_units_and_summaries() -> None:
    units = _read_jsonl(INDEX_DIR / "text_units.jsonl")
    ents = _read_jsonl(INDEX_DIR / "entities.jsonl")
    rels = _read_jsonl(INDEX_DIR / "relationships.jsonl")
    facts = _read_jsonl(INDEX_DIR / "facts.jsonl")
    comms = _read_jsonl(INDEX_DIR / "communities.jsonl")
    manifest = json.loads((INDEX_DIR / "manifest.json").read_text(encoding="utf-8"))

    u_by_id = {u["unit_id"]: u for u in units}
    e_by_k = {e["entity_key"]: e for e in ents}

    # 0 edges from source_quarantined units
    q_rels = [r for r in rels if u_by_id.get(r.get("unit_id", ""), {}).get("source_quarantined")]
    assert not q_rels, f"Quarantined provenance edges leaked: {q_rels[:5]}"

    # 0 non-pesticide DAC_TRI_CHO edges
    non_pest_roles = {"phan_bon", "cai_tao_dat", "vat_tu_nong_nghiep", "phụ phẩm", "sản phẩm chính"}
    bad_dac = [
        (r["src_key"], e_by_k.get(r["src_key"], {}).get("vai_tro"), r["dst_key"])
        for r in rels
        if r.get("rel_type") == "DAC_TRI_CHO"
        and e_by_k.get(r["src_key"], {}).get("vai_tro") in non_pest_roles
    ]
    assert not bad_dac, f"Non-pesticide DAC_TRI_CHO edges remain: {bad_dac[:10]}"

    # Deduplicated material/crop keys
    for merged_away in (
        "sanphamvattu:phan_super_lan",
        "sanphamvattu:lan_super",
        "sanphamvattu:phan_lan_super",
        "sanphamvattu:kali_clorua",
        "sanphamvattu:clorua_kali",
        "sanphamvattu:kalicorua",
        "sanphamvattu:kali_clorua_60_k20",
        "sanphamvattu:kali_kcl",
        "sanphamvattu:phan_dam_ure_9fb1",
        "sanphamvattu:voi_xam_dolomite",
        "hoatchatduongchat:ka_li",
        "caytrong:lua_mi_thong_thuong",
        "saubenh:bi_trang_an",
        "saubenh:dinh_la_chet",
    ):
        assert merged_away not in e_by_k, f"Duplicate/mislabeled key still present: {merged_away}"

    # No Borax CHUA_HOAT_CHAT Bo
    assert not any(
        r.get("rel_type") == "CHUA_HOAT_CHAT"
        and r.get("src_key") == "hoatchatduongchat:borax"
        and r.get("dst_key") == "hoatchatduongchat:bo"
        for r in rels
    )

    # No unquarantined OCR temperature suspect facts and no empty HuongDanDacTri.summary
    bad_ocr_temp = [
        f["fact_id"]
        for f in facts
        if not f.get("exclude_from_retrieval")
        and f.get("ocr_temp_suspect") is True
        and (f.get("canonical_value_min") is not None or f.get("canonical_value_max") is not None)
    ]
    assert not bad_ocr_temp, f"Active unquarantined ocr_temp_suspect facts remain: {bad_ocr_temp[:10]}"

    empty_hd = [
        f["fact_id"]
        for f in facts
        if f.get("fact_type") == "HuongDanDacTri" and not str(f.get("summary") or "").strip()
    ]
    assert not empty_hd, f"Empty HuongDanDacTri.summary remains: {len(empty_hd)}"

    # No canonical_unit casing/superscript duplicates
    unit_c = Counter(f.get("canonical_unit", "") for f in facts if f.get("canonical_unit"))
    ci_map: dict[str, list[str]] = {}
    for u in unit_c:
        ci_map.setdefault(u.lower().replace("2", "²").replace("3", "³"), []).append(u)
    dups = {k: v for k, v in ci_map.items() if len(v) > 1}
    assert not dups, f"Unit casing duplicates remain: {dups}"

    # Manifest counts match final post-remediation files
    assert manifest["counts"]["entities"] == len(ents)
    assert manifest["counts"]["facts"] == len(facts)
    assert manifest["counts"]["relationships"] == len(rels)
    assert manifest["counts"]["conflicts"] == sum(1 for f in facts if f.get("conflict_flag"))

    # Full SHACL passes with 0 violations
    shacl = validate_graph_shacl_v60(ents, facts, rels, comms)
    assert shacl["passed"], f"SHACL failed: {shacl['violations'][:10]}"
    assert len(shacl["violations"]) == 0


# ---------------------------------------------------------------------------
# B3: rules_v60.json, shacl_gate OCR scans, neo4j_loader_v60 stage_keys, quality_gates
# ---------------------------------------------------------------------------


def test_b3_rules_v60_exact_match_schema_contract() -> None:
    rules = json.loads((ROOT / "src" / "wikicrop_kg" / "verify" / "rules_v60.json").read_text(encoding="utf-8"))
    rule_sigs = {tuple(sig) for sig in rules["allowed_edge_signatures"]}
    assert rule_sigs == ALLOWED_DOMAIN_REL_SIGNATURES


def test_b3_shacl_gate_catches_injected_entity_and_fact_ocr_leaks() -> None:
    ents = [{"entity_key": "dieukienmoitruong:bad", "label": "DieuKienMoiTruong", "sub_label": "DieuKienMoiTruong", "ten": "Nhiệt độ 350C"}]
    facts = [{
        "fact_id": "obs:bad",
        "fact_type": "QuanSatTinhTrang",
        "subject_key": "dieukienmoitruong:bad",
        "raw_value": "25 oC",
        "unit_raw": "oC",
        "ocr_temp_suspect": True,
        "quote": "25 oC",
        "char_start": 0,
        "char_end": 5,
    }]
    res = validate_graph_shacl_v60(ents, facts, [], [])
    codes = {v["code"] for v in res["violations"]}
    assert "OCR_LEAK_IN_ENTITY" in codes
    assert "OCR_LEAK_IN_FACT" in codes


def test_b3_neo4j_loader_handles_plural_stage_keys(tmp_path: Path) -> None:
    ents = [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "label": "CayTrong", "ten": "Lúa"},
        {"entity_key": "giaidoansinhtruong:de_nhanh", "sub_label": "GiaiDoanSinhTruong", "label": "GiaiDoanSinhTruong", "ten": "Đẻ nhánh"},
        {"entity_key": "giaidoansinhtruong:lam_dong", "sub_label": "GiaiDoanSinhTruong", "label": "GiaiDoanSinhTruong", "ten": "Làm đòng"},
    ]
    facts = [{
        "fact_id": "step:1",
        "fact_type": "BuocCanhTac",
        "subject_key": "caytrong:lua",
        "stage_key": "",
        "stage_keys": ["giaidoansinhtruong:de_nhanh", "giaidoansinhtruong:lam_dong"],
        "summary": "Bón thúc",
        "quote": "Bón thúc",
        "char_start": 0,
        "char_end": 8,
    }]
    for fname, rows in (
        ("entities.jsonl", ents),
        ("facts.jsonl", facts),
        ("relationships.jsonl", []),
        ("communities.jsonl", []),
        ("text_units.jsonl", []),
    ):
        (tmp_path / fname).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(json.dumps({"run_id": "test-run"}), encoding="utf-8")
    plan = build_neo4j_load_plan_v60(tmp_path, run_id="test-run")
    o_edges = [
        item["d"]
        for (rtype, *_), items in plan["grouped_edges"].items()
        if rtype == "O_GIAI_DOAN"
        for item in items
    ]
    assert set(o_edges) == {"giaidoansinhtruong:de_nhanh", "giaidoansinhtruong:lam_dong"}


def test_b3_quality_gates_excludes_phanloaisinhhoc_plantae() -> None:
    class _FakeResult:
        def __init__(self, rows):
            self._rows = rows

        def data(self):
            return self._rows

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, cypher, **kwargs):
            if "elementId(n) AS id" in cypher:
                return _FakeResult([
                    {"id": "1", "taxon_key": "phanloaisinhhoc:plantae"},
                    {"id": "2", "taxon_key": "caytrong:lua"},
                    {"id": "3", "taxon_key": "caytrong:ngo"},
                ])
            return _FakeResult([])

    class _FakeDriver:
        def session(self, **kwargs):
            return _FakeSession()

    metrics = _domain_lcc_metrics(_FakeDriver(), "neo4j")
    assert metrics["domain_node_count"] == 3
    assert metrics["domain_isolated_nodes_excl_plantae"] == 2
    assert re.match(r"^\d+\.\d+$", str(metrics["domain_lcc_ratio_excl_plantae"]))
