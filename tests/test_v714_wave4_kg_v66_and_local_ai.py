"""Wave 4 TDD tests: KG v6.6 build hygiene & Local AI orchestrator/rewriter/fidelity fixes."""

from __future__ import annotations

import time
from typing import Any

from wikicrop_kg.canonicalize.edc_v60 import _norm_ortho
from wikicrop_kg.graph import build_v60
from wikicrop_kg.graph.projection_v60 import _infer_label_from_key
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.rewriter import ShortSummaryPolisher
from wikicrop_kg.web.v711_ai_orchestrator import V711AIOrchestrator


def test_w4_norm_ortho_collapses_punctuation_variants() -> None:
    assert _norm_ortho("Bệnh vàng lùn – lùn xoắn lá") == _norm_ortho("Bệnh vàng lùn - lùn xoắn lá")
    assert _norm_ortho("A / B") == _norm_ortho("A/B")
    assert _norm_ortho("Năng suất , trung bình") == _norm_ortho("Năng suất trung bình")


def test_w4_projection_infers_vietnamese_prefixes() -> None:
    cases = {
        "caytrong:lua": "CayTrong",
        "giongcay:lua_st25": "GiongCay",
        "phannhomgiong:ngan_ngay": "PhanNhomGiong",
        "nhomcay:cay_luong_thuc": "NhomCay",
        "saubenh:ray_nau": "SauBenh",
        "hoatchatduongchat:tricyclazole": "HoatChatDuongChat",
        "sanphamvattu:beam_75wp": "SanPhamVatTu",
        "dieukienmoitruong:dat_phen": "DieuKienMoiTruong",
        "diadanh:soc_trang": "DiaDanh",
        "tacgiadonvi:ho_quang_cua": "TacGiaDonVi",
        "phanloaisinhhoc:poaceae": "PhanLoaiSinhHoc",
        "trieuchung:chay_la": "TrieuChung",
        "congdungsanpham:lam_thuc_an": "CongDungSanPham",
        "tainguyengen:nguon_gen_lua": "TaiNguyenGen",
        "bophancay:la": "BoPhanCay",
        "giaidoansinhtruong:de_nhanh": "GiaiDoanSinhTruong",
    }
    for key, expected in cases.items():
        assert _infer_label_from_key(key) == expected, f"{key} -> {_infer_label_from_key(key)}"


def test_w4_build_hygiene_composite_vector_la_dua_beam_tcm_and_voi_bot() -> None:
    entities = [
        {"entity_key": "sanphamvattu:la_dua", "sub_label": "SanPhamVatTu", "ten": "lá dứa", "aliases": ["lá dừa"], "cach_goi": ["lá dừa"]},
        {"entity_key": "sanphamvattu:beam_75wp", "sub_label": "SanPhamVatTu", "ten": "Beam 75WP", "aliases": [], "cach_goi": []},
        {"entity_key": "hoatchatduongchat:tricyclazole", "sub_label": "HoatChatDuongChat", "ten": "Tricyclazole", "aliases": [], "cach_goi": []},
        {"entity_key": "sanphamvattu:voi_bot", "sub_label": "SanPhamVatTu", "ten": "Vôi bột", "aliases": [], "cach_goi": []},
        {"entity_key": "dieukienmoitruong:dat_bi_nhiem_phen_man", "sub_label": "DieuKienMoiTruong", "ten": "đất bị nhiễm phèn mặn", "aliases": [], "cach_goi": []},
        {"entity_key": "saubenh:benh_vang_lun", "sub_label": "SauBenh", "ten": "Bệnh vàng lùn", "aliases": [], "cach_goi": []},
        {"entity_key": "saubenh:benh_lun_xoan_la", "sub_label": "SauBenh", "ten": "Bệnh lùn xoắn lá", "aliases": [], "cach_goi": []},
        {"entity_key": "saubenh:benh_vang_lun_lun_xoan_la_2d1e", "sub_label": "SauBenh", "ten": "Bệnh vàng lùn - lùn xoắn lá", "aliases": [], "cach_goi": []},
        {"entity_key": "saubenh:ray_nau", "sub_label": "SauBenh", "ten": "Rầy nâu", "aliases": [], "cach_goi": []},
    ]
    relationships = [
        {"rel_type": "TRUYEN_BOI", "src_key": "saubenh:benh_vang_lun", "dst_key": "saubenh:ray_nau", "unit_id": "u:1", "quote": "rầy nâu truyền"},
        {"rel_type": "TRUYEN_BOI", "src_key": "saubenh:benh_lun_xoan_la", "dst_key": "saubenh:ray_nau", "unit_id": "u:2", "quote": "rầy nâu truyền"},
    ]
    facts = [
        {
            "fact_id": "pg:blk:63:001:0",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:lua",
            "product_keys": ["sanphamvattu:thuoc_tru_sau_benh"],
            "materials": ["Thuốc trừ sâu, bệnh"],
            "condition_keys": [],
            "concept_keys": ["sanphamvattu:thuoc_tru_sau_benh"],
            "quote": "Có thể sử dụng vôi bột để khử phèn, rửa mặn hoặc sử dụng các loại thuốc trừ sâu, bệnh để tiêu diệt mầm bệnh.",
            "summary": "Có thể sử dụng vôi bột để khử phèn, rửa mặn hoặc sử dụng các loại thuốc trừ sâu, bệnh để tiêu diệt mầm bệnh.",
            "unit_id": "u:63:0010",
        }
    ]
    text_units = [
        {
            "unit_id": "u:2:0003",
            "clean_text": "Bưởi giàu vitamin C và dùng làm nước ép.\nTheo Bản thảo cương mục, vỏ bưởi vị đắng tính ấm chữa ho theo Đông y.",
        }
    ]

    build_v60._apply_wave4_kg_hygiene_v66(entities, facts, relationships, text_units)

    la_dua = next(e for e in entities if e["entity_key"] == "sanphamvattu:la_dua")
    assert "lá dừa" not in (la_dua.get("aliases") or [])
    assert "lá dừa" not in (la_dua.get("cach_goi") or [])

    assert any(
        r["src_key"] == "sanphamvattu:beam_75wp"
        and r["rel_type"] == "CHUA_HOAT_CHAT"
        and r["dst_key"] == "hoatchatduongchat:tricyclazole"
        for r in relationships
    )
    assert any(
        r["src_key"] == "saubenh:benh_vang_lun_lun_xoan_la_2d1e"
        and r["rel_type"] == "TRUYEN_BOI"
        and r["dst_key"] == "saubenh:ray_nau"
        for r in relationships
    )

    f63 = facts[0]
    assert "sanphamvattu:voi_bot" in (f63.get("product_keys") or [])
    assert "dieukienmoitruong:dat_bi_nhiem_phen_man" in (f63.get("condition_keys") or [])

    assert "bản thảo cương mục" not in text_units[0]["clean_text"].lower()
    assert "vitamin c" in text_units[0]["clean_text"].lower()


def test_w4_orchestrator_anaphora_keeps_row_indices_on_empty_rows() -> None:
    orch = V711AIOrchestrator(backend=None, polisher=None)
    rows: list[dict[str, Any]] = [
        {"page_id": 1, "entity_key": "giongcay:lua_st25", "entity_name": "Lúa ST25", "entity_type": "GiongCay", "clean_text": "Lúa ST25 năng suất cao."},
        {"page_id": 1, "clean_text": ""},  # empty row dropped by build_micro_sections
        {"page_id": 1, "clean_text": "Giống này chịu mặn tốt."},
    ]
    out = orch.apply_stage0_anaphora_carry_over("Đặc điểm Lúa ST25?", rows, entities=[{"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25"}])
    # Must NOT raise IndexError or overwrite the empty row at index 1
    assert len(out) == 3
    assert out[1]["clean_text"] == ""


def test_w4_rewriter_polish_blocks_subtracts_elapsed_deadline() -> None:
    timeouts: list[float] = []

    class _SlowBackend:
        model_name = "mock"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict[str, Any]:
            return {"is_v711_model": False}

        def generate(self, *_args: Any, **kwargs: Any) -> tuple[str, str, float]:
            timeouts.append(float(kwargs.get("timeout_s", 0.0)))
            time.sleep(0.08)
            return ("Lúa ST25 năng suất cao.", "ok", 80.0)

    rw = ShortSummaryPolisher(_SlowBackend())
    rw.polish_blocks(
        "Lúa ST25?",
        [
            {"block_id": "b1", "entity": "Lúa ST25", "aspect": "năng suất", "text": "Lúa ST25 năng suất 6,5-7,5 tấn/ha."},
            {"block_id": "b2", "entity": "Lúa ST25", "aspect": "chịu mặn", "text": "Lúa ST25 chịu mặn tốt."},
        ],
        deadline_s=5.0,
    )
    assert len(timeouts) == 2
    assert timeouts[1] < timeouts[0], f"second block did not subtract elapsed time: {timeouts}"


def test_w4_fidelity_verifier_rejects_ungrounded_query_echo() -> None:
    res = verify_rewrite_fidelity(
        "Lúa ST25 có năng suất 6,5-7,5 tấn/ha.",
        "Lúa ST25 dùng mã giả ABC999 để tăng năng suất 6,5-7,5 tấn/ha.",
        query="Lúa ST25 dùng mã ABC999 có tăng năng suất không?",
    )
    assert not res.ok
    assert any("extra_codes" in r for r in res.reasons), f"query echo bypassed fidelity check: {res.reasons}"
