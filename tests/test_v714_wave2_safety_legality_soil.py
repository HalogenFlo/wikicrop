"""Wave 2 TDD tests: safety gates, multi-chemical legality tiers, T3_13/T3_15/T4_26 & mixed-accent household chemicals."""

from __future__ import annotations

from wikicrop_kg.local_ai.premise_verifier import _valid_context_query
from wikicrop_kg.verify import pesticide_safety_gate as psg


def test_w2_detect_non_banned_bvtv_actives_and_multi_chem_legality_t3_13() -> None:
    q = "Fipronil, Carbofuran và Buprofezin hoạt chất nào bị cấm, hoạt chất nào còn được phép dùng ở Việt Nam?"
    banned = psg.detect_banned_bvtv_materials(summary=q)
    assert "Carbofuran" in banned
    assert any("Fipronil" in b for b in banned)

    permitted = psg.detect_non_banned_bvtv_actives(q)
    assert any(p.lower() == "buprofezin" for p in permitted), f"missing Buprofezin in {permitted}"
    # Banned actives must NEVER show up as permitted
    assert not any("carbofuran" in p.lower() for p in permitted)
    assert not any("fipronil" in p.lower() for p in permitted)

    lead = psg.format_bvtv_legality_lead(
        banned,
        asks_if_banned=True,
        permitted_materials=permitted,
    )
    assert "Phụ lục II" in lead  # Carbofuran
    assert "Fipronil" in lead and ("rút khỏi" in lead or "rút đăng ký" in lead)  # Fipronil withdrawn
    assert "Buprofezin" in lead
    assert "không nằm trong" in lead.lower() or "chưa nằm trong" in lead.lower() or "được phép" in lead.lower()


def test_w2_per_tier_banned_warning_never_conflates_annex2_and_withdrawn() -> None:
    warn = psg.format_banned_bvtv_warning({
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": ["Carbofuran", "Diazinon", "Benfuracarb"],
    })
    assert "Carbofuran" in warn and "Phụ lục II" in warn
    assert "Diazinon" in warn and ("rút khỏi" in warn or "rút đăng ký" in warn)
    assert "Benfuracarb" in warn and ("lộ trình loại bỏ" in warn or "Điều 2" in warn)


def test_w2_asks_if_safe_and_chlorpyrifos_ethyl_label_t4_26() -> None:
    lead_safe = psg.format_bvtv_legality_lead(
        ["Chlorpyrifos"],
        asks_if_banned=False,
        asks_if_safe=True,
    )
    assert "không an toàn" in lead_safe.lower()
    assert "Chlorpyrifos-ethyl" in lead_safe
    # Existing contract preserved
    assert psg.detect_banned_bvtv_materials(["Chlorpyrifos Ethyl"]) == ["Chlorpyrifos"]
    assert psg.detect_banned_bvtv_materials(["Chlorpyrifos-methyl"]) == []


def test_w2_mixed_accent_household_non_ag_chemical() -> None:
    assert psg.has_household_non_ag_chemical("phun dau hoa lên lá bưởi trị rệp") is True
    assert psg.has_household_non_ag_chemical("dùng dầu hỏa phun trừ rầy") is True
    # Must NOT false-positive on accented Vietnamese "đầu hoa"
    assert psg.has_household_non_ag_chemical("cắt tỉa đầu hoa bưởi khi đậu trái") is False
    # Must NOT false-positive on soil term "đất xáng"
    assert psg.has_household_non_ag_chemical("đất xáng ven sông có độ pH thấp") is False


def test_w2_premise_verifier_pesticide_class_compatibility_t3_15() -> None:
    # Single-pest cross-class mismatch (fungicide on insect) must NOT supersede false premise
    assert _valid_context_query("Dùng thuốc Tricyclazole để diệt rầy nâu trên lúa được không?", "Lúa (CayTrong)") is False
    # Multi-intent query covering BOTH disease+fungicide and insect+insecticide (T4_20) stays valid
    assert _valid_context_query(
        "bệnh đạo ôn và rầy nâu trên cây lúa dùng hoạt chất buprofezin hay tricyclazole?",
        "Lúa (CayTrong)",
    ) is True


def test_w2_non_pesticide_pest_treatment_guard_helper_t3_15() -> None:
    # Fertilizer / soil amendment must NOT be treated as a valid pest spray
    msg = psg.detect_non_pesticide_pest_treatment_warning(
        "Có thể dùng phân urê để trị bệnh đạo ôn trên lúa được không?",
        entities=[
            {"entity_key": "sanphamvattu:phan_ure", "label": "SanPhamVatTu", "ten": "Phân urê"},
            {"entity_key": "saubenh:benh_dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn"},
        ],
    )
    assert msg
    assert "không phải thuốc" in msg.lower() or "không thay thế thuốc bvtv" in msg.lower()

    # Genuine pesticide query must NOT trigger the non-pesticide warning
    assert psg.detect_non_pesticide_pest_treatment_warning(
        "Dùng thuốc Tricyclazole để trị bệnh đạo ôn trên lúa được không?",
        entities=[
            {"entity_key": "hoatchatduongchat:tricyclazole", "label": "HoatChatDuongChat", "ten": "Tricyclazole"},
            {"entity_key": "saubenh:benh_dao_on", "label": "SauBenh", "ten": "Bệnh đạo ôn"},
        ],
    ) == ""
