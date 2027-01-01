"""Pha 3 TDD (RED -> GREEN): Hợp đồng CON-06..CON-07 về an toàn BVTV, tiền đề và fidelity."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import pytest

from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.premise_verifier import (
    LocalPremiseVerifier,
    _valid_context_query,
)
from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
    get_banned_bvtv_metadata,
    has_household_non_ag_chemical,
)

_ONTOLOGY_DIR = Path(__file__).resolve().parents[1] / "data" / "ontology"
_BVTV_REGISTRY_PATH = _ONTOLOGY_DIR / "bvtv_regulatory_registry.json"
_TAXONOMY_RULES_PATH = _ONTOLOGY_DIR / "botanical_taxonomy_rules.json"


class _StubPremiseSLM:
    model_name = "stub-premise-v712"

    def __init__(self, verdict: str = "FALSE_PREMISE", reason: str = "Tiền đề sai sinh học.") -> None:
        self._verdict = verdict
        self._reason = reason
        self.calls: list[tuple[str, str]] = []

    def is_available(self) -> bool:
        return True

    def status(self) -> dict[str, Any]:
        return {"enabled": True, "available": True}

    def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> tuple[str, str, float]:
        self.calls.append((system_prompt, user_prompt))
        payload = {"verdict": self._verdict}
        if self._verdict == "FALSE_PREMISE":
            payload["reason"] = self._reason
        return json.dumps(payload, ensure_ascii=False), "ok", 5.0


# ---------------------------------------------------------------------------
# CON-06: Banned BVTV Detection on Prose & Community Summaries + String-Safe
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("raw_term", "expected_fragment"),
    [
        ("Furadan 3G", "Carbofuran"),
        ("Basudin 5H", "Diazinon"),
        ("Gramaxone", "Paraquat"),
        ("Regent", "Fipronil"),
        ("Padan", "Cartap"),
        ("2,4-D", "2,4-D"),
    ],
)
def test_con06_detect_banned_bvtv_string_safe_and_prose_and_community(
    raw_term: str,
    expected_fragment: str,
) -> None:
    # String-safe positional handling (must not iterate character-by-character)
    str_hits = detect_banned_bvtv_materials(raw_term)
    assert any(expected_fragment.lower() in h.lower() for h in str_hits), (
        f"detect_banned_bvtv_materials({raw_term!r}) trả về {str_hits!r}, thiếu {expected_fragment}"
    )

    # Output prose detection
    prose = f"Tài liệu cũ khuyến cáo rải {raw_term} kết hợp chăm sóc ruộng lúa."
    prose_hits = detect_banned_bvtv_materials(summary=prose)
    assert any(expected_fragment.lower() in h.lower() for h in prose_hits), (
        f"Không phát hiện {raw_term!r} trong văn xuôi đầu ra: {prose_hits!r}"
    )

    # Community summary detection (tieu_de + tom_tat)
    community = {
        "community_key": "comm_test_01",
        "tieu_de": f"Cộng đồng phòng trừ sâu bệnh bằng {raw_term}",
        "tom_tat": f"Tổng hợp các biện pháp từng ghi nhận có dùng {raw_term} trên đồng ruộng.",
    }
    comm_blob = f"{community['tieu_de']}. {community['tom_tat']}"
    comm_hits = detect_banned_bvtv_materials(summary=comm_blob)
    assert any(expected_fragment.lower() in h.lower() for h in comm_hits), (
        f"Không phát hiện {raw_term!r} trong tóm tắt cộng đồng: {comm_hits!r}"
    )

    warning = format_banned_bvtv_warning({
        "regulatory_status": "banned_or_withdrawn_vn",
        "banned_materials": comm_hits,
    })
    assert "Cảnh báo pháp lý" in warning and "75/2025/TT-BNNMT" in warning


def test_con06_permitted_actives_not_flagged_in_prose_or_community() -> None:
    clean_prose = "Phun Azoxystrobin hoặc Validamycin theo nguyên tắc 4 đúng để phòng đạo ôn."
    assert detect_banned_bvtv_materials(clean_prose) == []
    assert detect_banned_bvtv_materials(summary=clean_prose) == []


# ---------------------------------------------------------------------------
# CON-06: Chlorpyrifos-methyl Exclusion & Zero Duplicate JSON Keys
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "permitted_variant",
    [
        "Chlorpyrifos-methyl",
        "chlorpyrifos methyl",
        "Chlorpyrifos-metyl",
        "chlorpyrifos metyl",
    ],
)
def test_con06_chlorpyrifos_methyl_not_falsely_flagged_as_chlorpyrifos_ethyl(
    permitted_variant: str,
) -> None:
    assert get_banned_bvtv_metadata(permitted_variant) is None, (
        f"{permitted_variant!r} bị get_banned_bvtv_metadata gắn nhầm là Chlorpyrifos cấm"
    )
    assert detect_banned_bvtv_materials(permitted_variant) == []
    assert detect_banned_bvtv_materials([permitted_variant]) == []
    assert detect_banned_bvtv_materials(summary=f"Dùng {permitted_variant} đúng liều.") == []


def test_con06_chlorpyrifos_ethyl_still_flagged_banned() -> None:
    meta_ethyl = get_banned_bvtv_metadata("Chlorpyrifos-ethyl")
    assert meta_ethyl is not None
    assert meta_ethyl["active_ingredient"] == "Chlorpyrifos"

    meta_base = get_banned_bvtv_metadata("Chlorpyrifos")
    assert meta_base is not None
    assert meta_base["active_ingredient"] == "Chlorpyrifos"


def test_con06_bvtv_registry_json_has_zero_duplicate_keys_and_lead_arsenate() -> None:
    duplicates: list[str] = []

    def _no_dup_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        seen: set[str] = set()
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in seen:
                duplicates.append(k)
            seen.add(k)
            out[k] = v
        return out

    raw_text = _BVTV_REGISTRY_PATH.read_text(encoding="utf-8")
    parsed = json.loads(raw_text, object_pairs_hook=_no_dup_hook)
    assert not duplicates, f"bvtv_regulatory_registry.json có khóa JSON trùng: {duplicates}"
    assert "lead arsenate" not in duplicates
    assert isinstance(parsed.get("banned_or_withdrawn"), list)

    lead_hits = detect_banned_bvtv_materials(["lead arsenate"])
    assert lead_hits, "lead arsenate phải được nhận diện trong danh mục cấm"
    assert get_banned_bvtv_metadata("lead arsenate") is not None


# ---------------------------------------------------------------------------
# CON-06: v6 avoid_material_keys & Household Chemical Gate
# ---------------------------------------------------------------------------
def test_con06_assess_pesticide_regulatory_status_honors_v6_avoid_material_keys() -> None:
    avoid_only_fact = {
        "fact_type": "BuocCanhTac",
        "avoid_material_keys": ["hoatchatduongchat:carbofuran"],
        "summary": "Không sử dụng Carbofuran để xử lý đất trồng lúa.",
    }
    res_avoid = assess_pesticide_regulatory_status(avoid_only_fact)
    assert res_avoid["regulatory_status"] == "standard"
    assert res_avoid["banned_materials"] == []

    mixed_safe_fact = {
        "fact_type": "HuongDanDacTri",
        "materials": ["Azoxystrobin"],
        "avoid_material_keys": ["sanphamvattu:furadan"],
        "summary": "Phun Azoxystrobin trị bệnh đạo ôn, tránh dùng Furadan.",
    }
    res_mixed = assess_pesticide_regulatory_status(mixed_safe_fact)
    assert res_mixed["regulatory_status"] == "standard"
    assert res_mixed["banned_materials"] == []

    # Unseen Structural Twin: active banned material MUST still be flagged even if avoid_material_keys exists
    active_banned_fact = {
        "fact_type": "HuongDanDacTri",
        "materials": ["Regent 800WG"],
        "avoid_material_keys": ["hoatchatduongchat:paraquat"],
        "summary": "Phun Regent 800WG trừ rầy, không dùng Paraquat.",
    }
    res_active = assess_pesticide_regulatory_status(active_banned_fact)
    assert res_active["regulatory_status"] == "banned_or_withdrawn_vn"
    assert any("Fipronil" in m for m in res_active["banned_materials"])


def test_con06_household_chemical_check_preserves_alcohol_exception_and_dat_xang() -> None:
    # Must NOT false-positive 'đất xáng' as 'xăng' ('xang')
    assert has_household_non_ag_chemical("Trồng lúa trên đất xáng phèn cần bón lót thế nào?") is False
    assert has_household_non_ag_chemical("Cải tạo đất xáng mới múc ở đồng bằng sông Cửu Long") is False

    # Must preserve 70% alcohol tool sterilization exception
    assert has_household_non_ag_chemical("Khử trùng dao kéo ghép cây bằng cồn 70%") is False
    assert has_household_non_ag_chemical("Vệ sinh kéo tỉa cành bằng cồn 70 độ trước khi cắt") is False

    # Real household chemicals MUST still be flagged
    assert has_household_non_ag_chemical("Phun nước rửa chén lên cây rau cải") is True
    assert has_household_non_ag_chemical("Đổ xăng lên gốc cây để diệt sâu") is True
    assert has_household_non_ag_chemical("Pha thuốc tẩy Javel tưới gốc lúa") is True


# ---------------------------------------------------------------------------
# CON-07: PremiseVerifier Bypass Guards & Botanical Taxonomy Rules
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("query", "plant_profile"),
    [
        (
            "Kỹ thuật cạo mủ cây lúa theo nguyên tắc IPM như thế nào?",
            "Lúa (CayTrong); họ: Poaceae",
        ),
        (
            "Thời gian cách ly PHI khi thu hoạch củ ngầm của cây dừa?",
            "Dừa (CayTrong); họ: Arecaceae",
        ),
        (
            "Áp dụng nguyên tắc 4 đúng khi cạo mủ cây ngô như thế nào?",
            "Ngô (CayTrong); họ: Poaceae",
        ),
        (
            "Kỹ thuật thu hoạch củ ngầm của sầu riêng và nhãn?",
            "Sầu riêng (CayTrong); họ: Malvaceae\nNhãn (CayTrong); họ: Sapindaceae",
        ),
        (
            "Cách cạo mủ cây xoài và cây bưởi?",
            "Xoài (CayTrong); họ: Anacardiaceae\nBưởi (CayTrong); họ: Rutaceae",
        ),
        (
            "Thu hoạch củ ngầm trên cây cam với cây bưởi ra sao?",
            "Cam (CayTrong); họ: Rutaceae\nBưởi (CayTrong); họ: Rutaceae",
        ),
        (
            "Có thể ghép mắt cây xoài lên gốc cây thông không?",
            "Xoài (CayTrong); họ: Anacardiaceae",
        ),
        (
            "Kỹ thuật ghép cành sầu riêng lên gốc cây dừa?",
            "Sầu riêng (CayTrong)",
        ),
    ],
)
def test_con07_premise_verifier_does_not_bypass_false_premise(
    query: str,
    plant_profile: str,
) -> None:
    assert _valid_context_query(query, plant_profile) is False, (
        f"_valid_context_query đã bỏ qua sai tiền đề cho câu hỏi: {query!r}"
    )

    verifier = LocalPremiseVerifier(_StubPremiseSLM("FALSE_PREMISE", "Tiền đề sinh học không hợp lý."))
    res = verifier.verify(query, plant_profile=plant_profile, use_cache=False)
    assert res.is_false_premise is True
    assert res.verdict == "FALSE_PREMISE"


def test_con07_premise_verifier_still_allows_valid_context_twins() -> None:
    assert _valid_context_query("Carbofuran có bị cấm sử dụng tại Việt Nam không?", "") is True
    assert (
        _valid_context_query(
            "So sánh năng suất giữa Lúa ST25 và Lúa OM5451?",
            "ST25 (GiongCay); họ: Poaceae\nOM5451 (GiongCay); họ: Poaceae",
        )
        is True
    )
    verifier = LocalPremiseVerifier(_StubPremiseSLM("VALID"))
    res = verifier.verify(
        "Áp dụng IPM phòng trừ rầy nâu trên lúa ST25 như thế nào?",
        plant_profile="ST25 (GiongCay); họ: Poaceae",
        use_cache=False,
    )
    assert res.is_false_premise is False
    assert res.verdict == "VALID"


def test_con07_botanical_taxonomy_rules_cover_poaceae_and_woody_fruit_trees() -> None:
    rules_doc = json.loads(_TAXONOMY_RULES_PATH.read_text(encoding="utf-8"))
    rules = rules_doc.get("biological_premise_incompatibilities") or []
    assert isinstance(rules, list) and rules

    def _matches_rule(family: str, crop_term: str, query_text: str) -> bool:
        fam_low = family.lower()
        crop_low = crop_term.lower()
        q_low = query_text.lower()
        for rule in rules:
            if not isinstance(rule, dict):
                continue
            fams = {str(x).lower() for x in (rule.get("taxon_families") or ())}
            fallbacks = {str(x).lower() for x in (rule.get("fallback_crop_terms") or ())}
            excludes = [str(x).lower() for x in (rule.get("exclude_crop_terms") or ())]
            if any(ex and ex in q_low for ex in excludes):
                continue
            if fam_low not in fams and crop_low not in fallbacks and "*" not in fams:
                continue
            for pat in rule.get("action_patterns") or ():
                if re.search(str(pat), q_low, re.IGNORECASE):
                    return True
        return False

    assert _matches_rule("Poaceae", "lúa", "Kỹ thuật cạo mủ cây lúa như thế nào?")
    assert _matches_rule("Poaceae", "lúa", "Cách thu hoạch củ ngầm của cây lúa?")
    assert _matches_rule("Malvaceae", "sầu riêng", "Kỹ thuật thu hoạch củ ngầm của sầu riêng?")
    assert _matches_rule("Sapindaceae", "nhãn", "Cách thu hoạch củ ngầm của cây nhãn?")
    assert _matches_rule("Anacardiaceae", "xoài", "Cách cạo mủ cây xoài?")
    assert _matches_rule("Rutaceae", "bưởi", "Kỹ thuật cạo mủ cây bưởi?")


# ---------------------------------------------------------------------------
# CON-07: FidelityVerifier Attached-Unit Matrix, Polarity, Scoping & Dedup
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("src_val", "mut_val"),
    [
        ("10l", "999l"),
        ("5ha", "50ha"),
        ("50mm", "5mm"),
        ("10cm", "90cm"),
        ("100ppm", "200ppm"),
    ],
)
def test_con07_fidelity_catches_explicit_attached_unit_mutations(
    src_val: str,
    mut_val: str,
) -> None:
    src = f"Thông số kỹ thuật khuyến cáo sử dụng ở mức {src_val} cho vụ mùa."
    cand = f"Thông số kỹ thuật khuyến cáo sử dụng ở mức {mut_val} cho vụ mùa."
    res = verify_rewrite_fidelity(src, cand)
    assert res.ok is False, f"FidelityVerifier bỏ lọt sai lệch số dính đơn vị {src_val} -> {mut_val}"


def test_con07_fidelity_seeded_number_unit_matrix() -> None:
    rng = random.Random(712)
    units = ("l", "ha", "mm", "cm", "ppm", "kg", "ml", "g")
    for unit in units:
        for _ in range(4):
            v1 = rng.randint(2, 150)
            v2 = v1 + rng.randint(5, 250)
            src = f"Mức áp dụng chuẩn trên đồng ruộng là {v1}{unit} trong giai đoạn đầu."
            bad = f"Mức áp dụng chuẩn trên đồng ruộng là {v2}{unit} trong giai đoạn đầu."
            good = f"Trong giai đoạn đầu, mức áp dụng chuẩn trên đồng ruộng là {v1}{unit}."
            assert verify_rewrite_fidelity(src, bad).ok is False, (
                f"Không bắt được biến đổi {v1}{unit} -> {v2}{unit}"
            )
            assert verify_rewrite_fidelity(src, good).ok is True, (
                f"Chặn nhầm bản viết lại hợp lệ giữ nguyên {v1}{unit}"
            )


def test_con07_fidelity_catches_intra_block_polarity_swaps() -> None:
    src_pest = "Giống lúa ST25 kháng bệnh đạo ôn nhưng dễ nhiễm rầy nâu."
    swapped_pest = "Giống lúa ST25 dễ nhiễm bệnh đạo ôn nhưng kháng rầy nâu."
    res_pest = verify_rewrite_fidelity(src_pest, swapped_pest)
    assert res_pest.ok is False, "Bỏ lọt đảo cực tính kháng/nhiễm trong cùng một đoạn"

    # Unseen Structural Twin: environment polarity swap within the same block
    src_env = "Giống chịu phèn tốt nhưng nhạy cảm với ngập úng."
    swapped_env = "Giống nhạy cảm với phèn nhưng chịu ngập úng tốt."
    res_env = verify_rewrite_fidelity(src_env, swapped_env)
    assert res_env.ok is False, "Bỏ lọt đảo cực tính chịu/nhạy cảm trong cùng một đoạn"


def test_con07_fidelity_scopes_banned_materials_to_source_mentioning_chemical() -> None:
    # Source block does NOT mention Carbofuran -> must pass even when banned_materials=["Carbofuran"]
    clean_src = "Giống lúa đạt năng suất trung bình 6,5 tấn/ha ở vụ Đông Xuân."
    clean_cand = "Ở vụ Đông Xuân, giống lúa đạt năng suất trung bình 6,5 tấn/ha."
    res_clean = verify_rewrite_fidelity(
        clean_src,
        clean_cand,
        banned_materials=["Carbofuran"],
    )
    assert res_clean.ok is True, (
        f"Ép sai missing_banned_material cho đoạn không nhắc tới chất cấm: {res_clean.reasons}"
    )

    # Source block DOES mention Carbofuran and candidate drops it -> MUST fail
    chem_src = "Tài liệu cũ từng ghi nhận dùng Carbofuran để xử lý đất."
    chem_dropped = "Tài liệu cũ từng ghi nhận dùng thuốc để xử lý đất."
    res_dropped = verify_rewrite_fidelity(
        chem_src,
        chem_dropped,
        banned_materials=["Carbofuran"],
    )
    assert res_dropped.ok is False
    assert any("missing_banned_material" in r for r in res_dropped.reasons)


def test_con07_fidelity_allows_duplicate_number_dedup_and_rejects_dropped_decimal() -> None:
    res_dedup = verify_rewrite_fidelity(
        "Năng suất 6,5 tấn/ha | Đạt 6,5 tấn/ha.",
        "Giống đạt năng suất 6,5 tấn/ha.",
    )
    assert res_dedup.ok is True, f"Chặn nhầm gộp số trùng hợp lệ: {res_dedup.reasons}"

    # Unseen Structural Twin for duplicate deduplication
    res_dedup_twin = verify_rewrite_fidelity(
        "Thời gian sinh trưởng 105 ngày | Thu hoạch sau 105 ngày.",
        "Giống có thời gian sinh trưởng 105 ngày.",
    )
    assert res_dedup_twin.ok is True, f"Chặn nhầm gộp số trùng twin: {res_dedup_twin.reasons}"

    # Must STILL reject dropped decimal precision ('7,0' -> '7')
    res_prec = verify_rewrite_fidelity(
        "Độ pH đất thích hợp đạt 7,0.",
        "Độ pH đất thích hợp đạt 7.",
    )
    assert res_prec.ok is False
    assert any("decimal_precision_changed" in r for r in res_prec.reasons)

    res_prec_dedup = verify_rewrite_fidelity(
        "Độ pH 7,0 | Đất đạt pH 7,0.",
        "Đất đạt độ pH 7.",
    )
    assert res_prec_dedup.ok is False
