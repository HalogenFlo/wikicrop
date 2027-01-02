"""Unit tests for Neo4j v6.0 loader (mocked driver, compatible with `Neo4jExplorer` & Web App)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Self

import numpy as np

from wikicrop_kg.graph.neo4j_loader_v60 import (
    build_neo4j_load_plan_v60,
    load_v60_index_to_neo4j,
    resolve_node_spec,
)


class _FakeResult:
    def consume(self) -> None:
        return None


class _FakeSession:
    def __init__(self, log: list[tuple[str, dict[str, Any]]]) -> None:
        self.log = log

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def run(self, query: str, **params: Any) -> _FakeResult:
        self.log.append((query, params))
        return _FakeResult()


class _FakeDriver:
    def __init__(self) -> None:
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def session(self, database: str | None = None) -> _FakeSession:
        return _FakeSession(self.log)

    def close(self) -> None:
        self.closed = True


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _make_sample_index(tmp_path: Path) -> tuple[Path, Path]:
    idx = tmp_path / "idx_v60"
    idx.mkdir()
    s1 = tmp_path / "stage1_v60"
    s1.mkdir()
    _write_jsonl(s1 / "pages.jsonl", [
        {"page_id": 10, "title": "Lúa", "title_db": "Lúa", "page_type": "taxon_or_crop", "infobox_type": "InfoPlant1", "entity_scope": "species_taxon", "categories": ["Cây lương thực"]},
    ])
    (idx / "manifest.json").write_text(
        json.dumps({
            "schema_version": "wikicrop-v6.0-graphrag",
            "run_id": "test-run-v60",
            "PhienChay": {"block_count": 1},
            "embeddings": {"backend": "transformers:intfloat/multilingual-e5-small", "dim": 4},
        }),
        encoding="utf-8",
    )
    _write_jsonl(idx / "entities.jsonl", [
        {"entity_key": "caytrong:lua", "sub_label": "CayTrong", "label": "CayTrong", "ten": "Lúa", "aliases": [], "cach_goi": []},
        {"entity_key": "saubenh:dao_on", "sub_label": "SauBenh", "label": "SauBenh", "ten": "Đạo ôn", "aliases": [], "cach_goi": []},
        {"entity_key": "tinhtrang:nang_suat", "sub_label": "TinhTrang", "label": "TinhTrang", "ten": "Năng suất", "aliases": [], "cach_goi": []},
        {"entity_key": "sanphamvattu:regent", "sub_label": "SanPhamVatTu", "label": "SanPhamVatTu", "ten": "Regent", "aliases": [], "cach_goi": []},
    ])
    _write_jsonl(idx / "facts.jsonl", [
        {"fact_id": "obs:1", "fact_type": "QuanSatTinhTrang", "page_id": 10, "subject_key": "caytrong:lua", "trait_key": "tinhtrang:nang_suat", "unit_id": "u:10:0000", "trait_name": "Năng suất", "gia_tri_min": 6.0, "gia_tri_max": 7.0, "quote": "6-7 tấn/ha"},
        {"fact_id": "pg:1", "fact_type": "HuongDanDacTri", "page_id": 10, "subject_key": "caytrong:lua", "target_pest_keys": ["saubenh:dao_on"], "product_keys": ["sanphamvattu:regent"], "unit_id": "u:10:0001"},
        {"fact_id": "step:1", "fact_type": "BuocCanhTac", "page_id": 10, "subject_key": "caytrong:lua", "unit_id": "u:10:0001", "summary": "Làm đất kỹ"},
    ])
    _write_jsonl(idx / "relationships.jsonl", [
        {"rel_type": "BI_HAI_BOI", "src_key": "caytrong:lua", "dst_key": "saubenh:dao_on", "src_label": "CayTrong", "dst_label": "SauBenh", "unit_id": "u:10:0000"},
    ])
    _write_jsonl(idx / "text_units.jsonl", [
        {"unit_id": "u:10:0000", "page_id": 10, "order_index": 0, "heading_path": "Tổng quan", "clean_text": "Lúa bị đạo ôn."},
        {"unit_id": "u:10:0001", "page_id": 10, "order_index": 1, "heading_path": "Kỹ thuật", "clean_text": "Làm đất kỹ."},
    ])
    _write_jsonl(idx / "communities.jsonl", [
        {"community_key": "comm:L1:000", "level": 1, "tieu_de": "Lúa", "tom_tat": "Tóm tắt lúa", "member_keys": ["caytrong:lua", "saubenh:dao_on"]},
    ])
    np.savez_compressed(
        idx / "embeddings.npz",
        unit_embeddings=np.ones((2, 4), dtype=np.float32),
        unit_ids=np.asarray(["u:10:0000", "u:10:0001"]),
        community_embeddings=np.full((1, 4), 2.0, dtype=np.float32),
        community_keys=np.asarray(["comm:L1:000"]),
    )
    return idx, s1


def test_resolve_node_spec_matches_v5_constraints() -> None:
    assert resolve_node_spec("CayTrong") == ("ThucTheCayTrong:CayTrong", "crop_key")
    assert resolve_node_spec("GiongCay") == ("ThucTheCayTrong:GiongCay", "variety_key")
    assert resolve_node_spec("PhanLoaiSinhHoc") == ("ThucTheCayTrong:PhanLoaiSinhHoc", "taxon_key")
    assert resolve_node_spec("SauBenh") == ("KhaiNiemMien:SauBenh", "concept_key")
    assert resolve_node_spec("QuanSatTinhTrang") == ("DuKienNongHoc:QuanSatTinhTrang", "fact_id")
    assert resolve_node_spec("DoanVanBan") == ("DoanVanBan", "unit_id")
    assert resolve_node_spec("CongDong") == ("CongDong", "community_key")


def test_build_plan_attaches_embeddings_and_web_structural_edges(tmp_path: Path) -> None:
    idx, s1 = _make_sample_index(tmp_path)
    plan = build_neo4j_load_plan_v60(idx, stage1_dir=s1)
    assert plan["embedding_dim"] == 4
    assert plan["pages"][0]["title"] == "Lúa"
    assert plan["runs"][0]["embedding_backend"] == "transformers:intfloat/multilingual-e5-small"
    assert "loaded_at" in plan["runs"][0]
    assert plan["text_units"][0]["section_path"] == "Tổng quan"
    assert plan["text_units"][0]["embedding"] == [1.0, 1.0, 1.0, 1.0]
    assert plan["communities"][0]["embedding"] == [2.0, 2.0, 2.0, 2.0]
    rel_types = {sig[0] for sig in plan["grouped_edges"]}
    assert {
        "BI_HAI_BOI",
        "CO_DOAN_VAN",
        "DOAN_TIEP_THEO",
        "MO_TA_TRONG",
        "CO_QUAN_SAT",
        "DO_TINH_TRANG",
        "CO_HUONG_DAN_DAC_TRI",
        "DAC_TRI_CHO",
        "SU_DUNG_VAT_TU",
        "CO_BUOC_CANH_TAC",
        "CHUNG_MINH_BOI",
        "TAO_BOI",
        "TOM_TAT",
    }.issubset(rel_types)


def test_load_v60_mock_driver_never_resets_by_default_and_persists_cdc(tmp_path: Path) -> None:
    idx, s1 = _make_sample_index(tmp_path)
    cdc_state = tmp_path / "cdc_state.json"
    drv = _FakeDriver()

    summary = load_v60_index_to_neo4j(idx, stage1_dir=s1, driver=drv, database="neo4j", cdc_state_path=cdc_state)
    assert summary["reset"] is False
    assert summary["cdc"]["inserted_pages"] == [10]
    assert cdc_state.is_file()
    assert not drv.closed
    queries = [q for q, _ in drv.log]
    assert not any("DETACH DELETE n" in q for q in queries)
    assert any(
        "MERGE (n:CayTrong {crop_key: r.crop_key})" in q
        and "REMOVE n:" in q
        and "SET n:ThucTheCayTrong" in q
        for q in queries
    )
    assert any(
        "MERGE (n:KhaiNiemMien {concept_key: r.concept_key})" in q
        and "REMOVE n:" in q
        and "SET n:SauBenh" in q
        for q in queries
    )
    assert any("MERGE (a)-[rel:CO_DOAN_VAN]->(b)" in q for q in queries)
    assert any("MERGE (a)-[rel:CO_QUAN_SAT]->(b)" in q for q in queries)
    assert any("vector.dimensions`: 4" in q for q in queries)


def test_v63_loader_wires_nary_context_edges_and_skips_empty_pages(tmp_path: Path) -> None:
    idx, s1 = _make_sample_index(tmp_path)
    # Add an empty copy-paste page (page_id=245, 0 units, 0 facts) -> must NOT emit orphan TaiLieuNguon
    with (s1 / "pages.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"page_id": 245, "title": "Trang trùng rỗng", "title_db": "Trang trùng rỗng"}) + "\n")
    with (idx / "entities.jsonl").open("a", encoding="utf-8") as fh:
        for row in [
            {"entity_key": "giaidoansinhtruong:de_nhanh", "sub_label": "GiaiDoanSinhTruong", "ten": "đẻ nhánh"},
            {"entity_key": "bophancay:la", "sub_label": "BoPhanCay", "ten": "lá"},
            {"entity_key": "dieukienmoitruong:dat_phu_sa", "sub_label": "DieuKienMoiTruong", "ten": "đất phù sa"},
            {"entity_key": "diadanh:soc_trang", "sub_label": "DiaDanh", "ten": "Sóc Trăng"},
            {"entity_key": "sanphamvattu:paraquat", "sub_label": "SanPhamVatTu", "ten": "Paraquat"},
        ]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (idx / "facts.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "fact_id": "step:ctx",
            "fact_type": "BuocCanhTac",
            "page_id": 10,
            "subject_key": "caytrong:lua",
            "stage_key": "giaidoansinhtruong:de_nhanh",
            "part_key": "bophancay:la",
            "condition_keys": ["dieukienmoitruong:dat_phu_sa"],
            "location_keys": ["diadanh:soc_trang"],
            "product_keys": ["sanphamvattu:regent"],
            "avoid_material_keys": ["sanphamvattu:paraquat"],
            "unit_id": "u:10:0001",
            "summary": "Bón thúc đẻ nhánh trên đất phù sa tại Sóc Trăng",
        }, ensure_ascii=False) + "\n")

    plan = build_neo4j_load_plan_v60(idx, stage1_dir=s1)
    assert [p["page_id"] for p in plan["pages"]] == [10]
    rel_types = {sig[0] for sig in plan["grouped_edges"]}
    assert {
        "O_GIAI_DOAN",
        "TREN_BO_PHAN",
        "TRONG_DIEU_KIEN",
        "AP_DUNG_TAI",
        "SU_DUNG_VAT_TU",
        "TRANH_VAT_TU",
    }.issubset(rel_types)


def test_v7_loader_skips_main_page_mo_ta_trong_and_writes_coverage_and_unit_flags(tmp_path: Path) -> None:
    idx = tmp_path / "idx_v7"
    idx.mkdir()
    s1 = tmp_path / "stage1_v7"
    s1.mkdir()
    _write_jsonl(s1 / "pages.jsonl", [
        {"page_id": 1, "title": "Main Page", "title_db": "Main_Page", "page_type": "main_page", "entity_scope": "non_entity"},
        {"page_id": 62, "title": "Lúa", "title_db": "Lúa", "page_type": "taxon_or_crop", "entity_scope": "species_taxon"},
    ])
    _write_jsonl(idx / "entities.jsonl", [
        {"entity_key": "nhomcay:cay_an_qua_nhiet_doi", "sub_label": "NhomCay", "label": "NhomCay", "ten": "Cây ăn quả nhiệt đới"},
        {
            "entity_key": "caytrong:vu_sua",
            "sub_label": "CayTrong",
            "label": "CayTrong",
            "ten": "Vú sữa",
            "has_dedicated_page": False,
            "dedicated_page_id": None,
            "dedicated_page_type": "",
            "fact_count": 0,
            "degree": 1,
            "coverage_status": "mention_only",
        },
        {
            "entity_key": "caytrong:lua",
            "sub_label": "CayTrong",
            "label": "CayTrong",
            "ten": "Lúa",
            "has_dedicated_page": True,
            "dedicated_page_id": 62,
            "dedicated_page_type": "taxon_or_crop",
            "fact_count": 1,
            "degree": 0,
            "coverage_status": "full",
        },
    ])
    _write_jsonl(idx / "facts.jsonl", [
        {"fact_id": "obs:lua:1", "fact_type": "QuanSatTinhTrang", "page_id": 62, "subject_key": "caytrong:lua", "unit_id": "u:62:0000"},
    ])
    _write_jsonl(idx / "relationships.jsonl", [
        {
            "rel_type": "BAO_GOM",
            "src_key": "nhomcay:cay_an_qua_nhiet_doi",
            "dst_key": "caytrong:vu_sua",
            "src_label": "NhomCay",
            "dst_label": "CayTrong",
            "unit_id": "u:1:0014",
        },
    ])
    _write_jsonl(idx / "text_units.jsonl", [
        {"unit_id": "u:1:0014", "page_id": 1, "order_index": 14, "chunk_kind": "prose_section", "clean_text": "* Vú sữa"},
        {"unit_id": "u:62:0000", "page_id": 62, "order_index": 0, "chunk_kind": "prose_section", "clean_text": "Lúa"},
    ])
    _write_jsonl(idx / "communities.jsonl", [])

    plan = build_neo4j_load_plan_v60(idx, stage1_dir=s1)
    crops = plan["entities_by_spec"][("ThucTheCayTrong:CayTrong", "crop_key")]
    vu = next(c for c in crops if c["entity_key"] == "caytrong:vu_sua")
    assert vu["ten"] == "Vú sữa"
    assert vu["has_dedicated_page"] is False
    assert vu["fact_count"] == 0
    assert vu["degree"] == 1
    assert vu["coverage_status"] == "mention_only"

    units_by_id = {u["unit_id"]: u for u in plan["text_units"]}
    assert units_by_id["u:1:0014"]["page_type"] == "main_page"
    assert units_by_id["u:1:0014"]["is_reference_section"] is False
    assert units_by_id["u:1:0014"]["exclude_from_retrieval"] is True
    assert units_by_id["u:62:0000"]["page_type"] == "taxon_or_crop"
    assert units_by_id["u:62:0000"]["exclude_from_retrieval"] is False

    # Zero MO_TA_TRONG -> Main Page (page_id=1)
    mo_ta_edges = [
        row
        for sig, rows in plan["grouped_edges"].items()
        if sig[0] == "MO_TA_TRONG"
        for row in rows
    ]
    assert not any(e["d"] == 1 for e in mo_ta_edges)
    assert any(e["s"] == "caytrong:lua" and e["d"] == 62 for e in mo_ta_edges)


def test_v712_loader_links_buoccanhtac_trieuchung_concept_keys(tmp_path: Path) -> None:
    idx, s1 = _make_sample_index(tmp_path)
    with (idx / "entities.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "entity_key": "saubenh:nut_trai",
            "sub_label": "TrieuChung",
            "label": "TrieuChung",
            "ten": "nứt trái",
        }, ensure_ascii=False) + "\n")
    with (idx / "facts.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "fact_id": "pg:nut_trai:1",
            "fact_type": "BuocCanhTac",
            "page_id": 10,
            "subject_key": "caytrong:lua",
            "concept_keys": ["saubenh:nut_trai"],
            "unit_id": "u:10:0001",
            "summary": "Bón canxi giảm nứt trái.",
        }, ensure_ascii=False) + "\n")

    plan = build_neo4j_load_plan_v60(idx, stage1_dir=s1)
    tc_edges = [
        row
        for sig, rows in plan["grouped_edges"].items()
        if sig[0] == "CO_TRIEU_CHUNG"
        for row in rows
    ]
    assert any(e["s"] == "pg:nut_trai:1" and e["d"] == "saubenh:nut_trai" for e in tc_edges)
