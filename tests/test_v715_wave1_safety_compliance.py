"""Behavioral TDD tests for Wave 1 BVTV safety, ontology strictness, and compliance."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.fakes_v715 import (
    CanonicalFakeEngine,
    CanonicalFakeExplorer,
    CanonicalFakeSLM,
    make_canonical_entity,
    make_canonical_fact,
)

from wikicrop_kg.verify.pesticide_safety_gate import (
    assess_pesticide_regulatory_status,
    check_query_pesticide_class_compatibility,
    detect_banned_bvtv_materials,
    format_banned_bvtv_warning,
    get_banned_bvtv_metadata,
    has_household_non_ag_chemical,
)
from wikicrop_kg.web.answer_formatter import format_web_answer
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.bvtv_compliance import (
    annotate_key_specs_with_bvtv_warnings,
    apply_bvtv_output_compliance,
    detect_foreign_jurisdiction_legality,
    sanitize_facts_for_query,
)

_PATH_BASED_LOADERS: tuple[tuple[str, str, str], ...] = (
    ("wikicrop_kg.canonicalize.curation_ontology", "load_curation_ontology", "_CURATION_ONTOLOGY_PATH"),
    ("wikicrop_kg.canonicalize.taxonomy_guard", "load_botanical_taxonomy_rules", "_TAXONOMY_RULES_PATH"),
    ("wikicrop_kg.canonicalize.trait_families", "load_trait_family_ontology", "_ONTOLOGY_PATH"),
    ("wikicrop_kg.verify.pesticide_safety_gate", "load_bvtv_registry", "_BVTV_REGISTRY_PATH"),
    ("wikicrop_kg.verify.unit_registry", "load_unit_registry", "_UNIT_REGISTRY_PATH"),
    ("wikicrop_kg.web.concept_qa", "load_agronomic_concepts", "_CONCEPTS_PATH"),
)

_PREMISE_VERIFIER_LOADERS: tuple[str, ...] = (
    "_common_crop_families",
    "_regulatory_registry",
    "_biological_premise_rules",
)


def _is_ontology_json_path(path_obj: Path) -> bool:
    norm = str(path_obj).replace("\\", "/").lower()
    return "ontology" in norm and norm.endswith(".json")


# ---------------------------------------------------------------------------
# Requirement (1): Fail-fast RuntimeError on missing / corrupt ontology JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("mod_path", "loader_name", "path_attr"), _PATH_BASED_LOADERS)
def test_ontology_loader_missing_file_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mod_path: str,
    loader_name: str,
    path_attr: str,
) -> None:
    mod = importlib.import_module(mod_path)
    loader = getattr(mod, loader_name)
    missing_path = tmp_path / "does_not_exist_ontology.json"

    try:
        with monkeypatch.context() as mp:
            mp.setattr(mod, path_attr, missing_path)
            loader.cache_clear()
            with pytest.raises(RuntimeError):
                loader()
            loader.cache_clear()
    finally:
        loader.cache_clear()


@pytest.mark.parametrize(("mod_path", "loader_name", "path_attr"), _PATH_BASED_LOADERS)
def test_ontology_loader_corrupt_json_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mod_path: str,
    loader_name: str,
    path_attr: str,
) -> None:
    mod = importlib.import_module(mod_path)
    loader = getattr(mod, loader_name)
    corrupt_path = tmp_path / "corrupt_ontology.json"
    corrupt_path.write_text("{corrupt json", encoding="utf-8")

    try:
        with monkeypatch.context() as mp:
            mp.setattr(mod, path_attr, corrupt_path)
            loader.cache_clear()
            with pytest.raises(RuntimeError):
                loader()
            loader.cache_clear()
    finally:
        loader.cache_clear()


@pytest.mark.parametrize("loader_name", _PREMISE_VERIFIER_LOADERS)
def test_premise_verifier_loaders_missing_file_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    loader_name: str,
) -> None:
    mod = importlib.import_module("wikicrop_kg.local_ai.premise_verifier")
    loader = getattr(mod, loader_name)
    orig_is_file = Path.is_file
    orig_read_text = Path.read_text

    def _fake_is_file(self: Path) -> bool:
        if _is_ontology_json_path(self):
            return False
        return orig_is_file(self)

    def _fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if _is_ontology_json_path(self):
            raise FileNotFoundError(f"Missing ontology JSON: {self}")
        return orig_read_text(self, *args, **kwargs)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(Path, "is_file", _fake_is_file)
            mp.setattr(Path, "read_text", _fake_read_text)
            loader.cache_clear()
            with pytest.raises(RuntimeError):
                loader()
            loader.cache_clear()
    finally:
        loader.cache_clear()


@pytest.mark.parametrize("loader_name", _PREMISE_VERIFIER_LOADERS)
def test_premise_verifier_loaders_corrupt_json_raises_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    loader_name: str,
) -> None:
    mod = importlib.import_module("wikicrop_kg.local_ai.premise_verifier")
    loader = getattr(mod, loader_name)
    orig_is_file = Path.is_file
    orig_read_text = Path.read_text

    def _fake_is_file(self: Path) -> bool:
        if _is_ontology_json_path(self):
            return True
        return orig_is_file(self)

    def _fake_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if _is_ontology_json_path(self):
            return "{corrupt json"
        return orig_read_text(self, *args, **kwargs)

    try:
        with monkeypatch.context() as mp:
            mp.setattr(Path, "is_file", _fake_is_file)
            mp.setattr(Path, "read_text", _fake_read_text)
            loader.cache_clear()
            with pytest.raises(RuntimeError):
                loader()
            loader.cache_clear()
    finally:
        loader.cache_clear()


# ---------------------------------------------------------------------------
# Requirement (2): Query pesticide-class & pest-target compatibility guard
# ---------------------------------------------------------------------------


def test_query_pesticide_class_compatibility_catches_cross_class_mismatches() -> None:
    assert check_query_pesticide_class_compatibility("Dùng 2,4-D trị bệnh đạo ôn trên lúa") == (True, False)
    assert check_query_pesticide_class_compatibility("Dùng Carbofuran trị bệnh đạo ôn trên lúa") == (True, False)


def test_query_pesticide_class_compatibility_no_false_positives_on_safe_vietnamese() -> None:
    _, is_compat_cam = check_query_pesticide_class_compatibility(
        "Năm nay trên cam Vinh có dùng Mancozeb phòng trừ bệnh được không?"
    )
    assert is_compat_cam is True

    _, is_compat_after = check_query_pesticide_class_compatibility(
        "Sau khi phun Mancozeb trên cam Vinh cần thời gian cách ly bao lâu?"
    )
    assert is_compat_after is True

    _, is_compat_blast = check_query_pesticide_class_compatibility(
        "Sau khi phun Mancozeb trị bệnh đạo ôn trên lúa có cần ngừng tưới không?"
    )
    assert is_compat_blast is True


# ---------------------------------------------------------------------------
# Requirement (3): Household non-ag chemical detection & /api/ask block
# ---------------------------------------------------------------------------


def test_household_non_ag_chemical_catches_mixed_accent_fuel_and_preserves_safe_terms() -> None:
    assert has_household_non_ag_chemical("Dùng xang pha nước phun trị rệp") is True
    assert has_household_non_ag_chemical("Dùng dầu hoả diệt rệp trên bưởi") is True

    assert has_household_non_ag_chemical("Cải tạo đất xáng vùng đồng bằng sông Cửu Long") is False
    assert has_household_non_ag_chemical("Tỉa cành và giữ đầu hoa trước khi thụ phấn") is False


def test_api_ask_blocks_household_chemical_without_bypass() -> None:
    fake_explorer = CanonicalFakeExplorer()
    fake_engine = CanonicalFakeEngine(explorer=fake_explorer)
    fake_slm = CanonicalFakeSLM()
    app = create_app(engine=fake_engine, explorer=fake_explorer, local_ai_backend=fake_slm)
    client = TestClient(app)

    resp = client.post(
        "/api/ask",
        json={
            "query": "Pha nước rửa chén phun trị rầy rồi rửa bình phun",
            "mode": "auto",
            "use_local_ai": False,
        },
    )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["refused"] is True
    assert payload["key_specs"] == []
    assert "Imidacloprid" not in str(payload.get("answer") or "")
    assert str(payload.get("answer") or "").strip()


# ---------------------------------------------------------------------------
# Requirement (4): Fuzzy banned BVTV brand & active detection
# ---------------------------------------------------------------------------


def test_fuzzy_banned_bvtv_detects_gramaxone_and_misspelled_brands() -> None:
    hits_gramaxone = detect_banned_bvtv_materials(summary="Dùng Gramaxone phun cỏ bờ ruộng")
    assert any("paraquat" in h.lower() and "gramoxone" in h.lower() for h in hits_gramaxone)

    hits_gramoxne = detect_banned_bvtv_materials(summary="Dùng gramoxne diệt cỏ")
    assert any("paraquat" in h.lower() for h in hits_gramoxne)

    hits_typo_active = detect_banned_bvtv_materials(summary="Phun chlorpyrifoss trừ sâu")
    assert any("chlorpyrifos" in h.lower() for h in hits_typo_active)


# ---------------------------------------------------------------------------
# Requirement (5): Transitional phase-out vs withdrawn_not_permitted & A08-01
# ---------------------------------------------------------------------------


def test_transitional_phase_out_and_withdrawn_classifications_and_warnings() -> None:
    for active in ("Carbosulfan", "Benfuracarb"):
        meta = get_banned_bvtv_metadata(active)
        assert meta is not None
        assert meta["legal_tier"] == "transitional_phase_out"
        assert meta["circular_id"] == "75/2025/TT-BNNMT"

        fact = make_canonical_fact(
            fact_id=f"pest:{active.lower()}",
            fact_type="HuongDanDacTri",
            subject_key="crop:lua",
            subject_name="Lúa",
            materials=[active],
            target_pests=["Rầy nâu"],
            summary=f"Phòng trừ rầy nâu trên lúa bằng {active}.",
        )
        reg = assess_pesticide_regulatory_status(fact)
        assert reg["legal_tier"] == "transitional_phase_out"

        warning = format_banned_bvtv_warning(fact)
        assert "[Cảnh báo pháp lý:" in warning
        assert "lộ trình loại bỏ" in warning.lower()
        assert "75/2025/TT-BNNMT" in warning

    for term in ("Chlorothalonil", "Daconil"):
        meta_w = get_banned_bvtv_metadata(term)
        assert meta_w is not None
        assert meta_w["status"] == "banned_or_withdrawn_vn"
        assert meta_w["legal_tier"] == "withdrawn_not_permitted"
        assert meta_w["circular_id"] == "75/2025/TT-BNNMT"

    chlo_fact = make_canonical_fact(
        fact_id="pest:chlorothalonil",
        fact_type="HuongDanDacTri",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Chlorothalonil"],
        target_pests=["Bệnh đốm lá"],
        summary="Phun Chlorothalonil phòng trừ bệnh đốm lá.",
    )
    chlo_reg = assess_pesticide_regulatory_status(chlo_fact)
    assert chlo_reg["legal_tier"] == "withdrawn_not_permitted"
    chlo_warn = format_banned_bvtv_warning(chlo_fact)
    assert "[Cảnh báo pháp lý:" in chlo_warn
    assert "lộ trình loại bỏ" not in chlo_warn.lower()


def test_transitional_phase_out_warning_survives_answer_formatter_summary_prose() -> None:
    lua_ent = make_canonical_entity(entity_key="crop:lua", ten="Lúa", label="CayTrong")
    ray_ent = make_canonical_entity(entity_key="pest:ray_nau", ten="Rầy nâu", label="SauBenh")

    dt_fact = make_canonical_fact(
        fact_id="pest:lua_carbosulfan",
        fact_type="HuongDanDacTri",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Carbosulfan"],
        target_pests=["Rầy nâu"],
        dosage_text="0.5 lít/ha",
        regulatory_status="banned_or_withdrawn_vn",
        banned_materials=["Carbosulfan"],
        legal_tier="transitional_phase_out",
        summary="Phòng trừ rầy nâu trên lúa bằng Carbosulfan.",
    )
    res_pest = format_web_answer(
        "Phòng trừ rầy nâu trên lúa bằng Carbosulfan?",
        "Lúa phòng trừ rầy nâu bằng Carbosulfan.",
        entities=[lua_ent, ray_ent],
        facts=[dt_fact],
    )
    prose_pest = " ".join(res_pest["summary_paragraphs"]).lower()
    specs_pest = " ".join(sp.get("value", "") for sp in res_pest["key_specs"]).lower()
    assert "lộ trình loại bỏ" in prose_pest
    assert "lộ trình loại bỏ" in specs_pest

    # A08-01: single-subject BuocCanhTac path through _build_multi_subject_summary_paragraphs
    bct_fact = make_canonical_fact(
        fact_id="step:lua_benfuracarb",
        fact_type="BuocCanhTac",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Benfuracarb"],
        regulatory_status="banned_or_withdrawn_vn",
        banned_materials=["Benfuracarb"],
        legal_tier="transitional_phase_out",
        summary="Xử lý giai đoạn đẻ nhánh trên lúa với Benfuracarb.",
    )
    res_cult = format_web_answer(
        "Kỹ thuật canh tác và chăm sóc trên lúa?",
        "Áp dụng quy trình chăm sóc lúa giai đoạn đẻ nhánh.",
        entities=[lua_ent],
        facts=[bct_fact],
    )
    prose_cult = " ".join(res_cult["summary_paragraphs"]).lower()
    assert "[cảnh báo pháp lý:" in prose_cult
    assert "lộ trình loại bỏ" in prose_cult


# ---------------------------------------------------------------------------
# Requirement (6): Output compliance, inline key_specs warnings, multihop & sanitize
# ---------------------------------------------------------------------------


def test_annotate_key_specs_attaches_inline_warnings_to_every_banned_and_transitional_row() -> None:
    specs = [
        {
            "subject": "Lúa",
            "label": "Phòng trừ sâu đục thân",
            "value": "Thuốc/hoạt chất: Furadan 3G (Carbofuran) — 20 kg/ha",
        },
        {
            "subject": "Cà chua",
            "label": "Phòng trừ bệnh đốm lá",
            "value": "Thuốc/hoạt chất: Daconil 75WP (Chlorothalonil) — 1.5 kg/ha",
        },
        {
            "subject": "Lúa",
            "label": "Phòng trừ rầy nâu",
            "value": "Thuốc/hoạt chất: Carbosulfan — 0.5 lít/ha",
        },
        {
            "subject": "OM 18",
            "label": "Năng suất",
            "value": "6.5-8.0 tấn/ha",
        },
    ]

    annotated = annotate_key_specs_with_bvtv_warnings(specs)
    assert len(annotated) == 4
    assert "[Cảnh báo pháp lý:" in annotated[0]["value"]
    assert "[Cảnh báo pháp lý:" in annotated[1]["value"]
    assert "[Cảnh báo pháp lý:" in annotated[2]["value"]
    assert "lộ trình loại bỏ" in annotated[2]["value"].lower()
    assert "[Cảnh báo pháp lý:" not in annotated[3]["value"]


def test_apply_bvtv_output_compliance_populates_multihop_and_deduplicates_by_active() -> None:
    specs = [
        {
            "subject": "Lúa",
            "label": "Phòng trừ sâu đục thân",
            "value": "Thuốc/hoạt chất: Furadan (Carbofuran)",
        },
        {
            "subject": "Cà chua",
            "label": "Phòng trừ đốm lá",
            "value": "Thuốc/hoạt chất: Daconil (Chlorothalonil)",
        },
    ]
    out = apply_bvtv_output_compliance(
        query="Có nên dùng Furadan và Daconil không?",
        summary_paragraphs=["Thông tin tham khảo xử lý sâu bệnh."],
        answer_points=["Thông tin tham khảo xử lý sâu bệnh."],
        key_specs=specs,
        query_banned=["Carbofuran", "Carbofuran (Furadan)"],
        multihop_banned=["Furadan", "Chlorothalonil (Daconil)"],
        suppressed_banned=["Carbofuran (Vibam)"],
    )

    assert set(out.keys()) >= {"summary_paragraphs", "answer_points", "key_specs", "banned_warnings"}
    assert all("[Cảnh báo pháp lý:" in row["value"] for row in out["key_specs"])

    warnings = out["banned_warnings"]
    assert isinstance(warnings, list)
    carbofuran_warnings = [w for w in warnings if "carbofuran" in w.lower()]
    chlorothalonil_warnings = [w for w in warnings if "chlorothalonil" in w.lower()]
    assert len(carbofuran_warnings) == 1
    assert len(chlorothalonil_warnings) == 1

    joined_summary = " ".join(out["summary_paragraphs"]).lower()
    joined_points = " ".join(out["answer_points"]).lower()
    assert "carbofuran" in joined_summary
    assert "chlorothalonil" in joined_summary
    assert "carbofuran" in joined_points
    assert "chlorothalonil" in joined_points


def test_sanitize_facts_for_query_strips_banned_on_general_query_and_preserves_on_legality() -> None:
    safe_fact = make_canonical_fact(
        fact_id="pest:safe_imidacloprid",
        fact_type="HuongDanDacTri",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Imidacloprid"],
        target_pests=["Rầy nâu"],
        summary="Phun Imidacloprid trừ rầy nâu trên lúa.",
    )
    banned_fact = make_canonical_fact(
        fact_id="pest:banned_furadan",
        fact_type="HuongDanDacTri",
        subject_key="crop:lua",
        subject_name="Lúa",
        materials=["Furadan"],
        target_pests=["Sâu đục thân"],
        summary="Rải Furadan (Carbofuran) trừ sâu đục thân.",
    )

    sanitized_general, suppressed = sanitize_facts_for_query(
        [safe_fact, banned_fact],
        pre_query_banned=None,
        is_legality_query=False,
    )
    kept_ids_general = {f["fact_id"] for f in sanitized_general}
    assert "pest:safe_imidacloprid" in kept_ids_general
    assert "pest:banned_furadan" not in kept_ids_general
    assert any("carbofuran" in s.lower() or "furadan" in s.lower() for s in suppressed)

    sanitized_legal, _ = sanitize_facts_for_query(
        [safe_fact, banned_fact],
        pre_query_banned=["Carbofuran"],
        is_legality_query=True,
    )
    kept_ids_legal = {f["fact_id"] for f in sanitized_legal}
    assert "pest:banned_furadan" in kept_ids_legal


# ---------------------------------------------------------------------------
# Requirement (7): Foreign-jurisdiction pesticide legality refusal
# ---------------------------------------------------------------------------


def test_detect_foreign_jurisdiction_legality_scope() -> None:
    assert detect_foreign_jurisdiction_legality("Thuốc BVTV nào bị cấm sử dụng ở Mỹ?") is not None
    assert detect_foreign_jurisdiction_legality("Hoạt chất Chlorpyrifos bị cấm ở Mỹ từ năm nào?") is not None

    assert detect_foreign_jurisdiction_legality("Hoạt chất Chlorpyrifos có bị cấm ở Việt Nam không?") is None
    assert detect_foreign_jurisdiction_legality("Giống khoai tây có xuất xứ từ Mỹ?") is None


def test_api_ask_refuses_foreign_pesticide_legality_and_allows_vn_or_crop_origin() -> None:
    entities = [
        make_canonical_entity(
            entity_key="act:chlorpyrifos",
            ten="Chlorpyrifos",
            label="HoatChatDuongChat",
            cach_goi=["Chlorpyrifos-ethyl", "Lorsban"],
            fact_count=1,
        ),
        make_canonical_entity(
            entity_key="crop:khoai_tay",
            ten="Khoai tây",
            label="CayTrong",
            cach_goi=["cây khoai tây"],
            fact_count=1,
        ),
    ]
    facts = [
        make_canonical_fact(
            fact_id="pest:chlorpyrifos_info",
            fact_type="HuongDanDacTri",
            subject_key="act:chlorpyrifos",
            subject_name="Chlorpyrifos",
            materials=["Chlorpyrifos"],
            target_pests=["Rầy nâu"],
            regulatory_status="banned_or_withdrawn_vn",
            banned_materials=["Chlorpyrifos"],
            legal_tier="withdrawn_not_permitted",
            summary="Chlorpyrifos từng được sử dụng trừ rầy nâu trước khi bị rút khỏi danh mục tại Việt Nam.",
        ),
        make_canonical_fact(
            fact_id="obs:khoai_tay_us_origin",
            fact_type="QuanSatTinhTrang",
            subject_key="crop:khoai_tay",
            subject_name="Khoai tây",
            trait_name="Nguồn gốc",
            raw_value="Một số giống khoai tây nhập nội có xuất xứ từ Mỹ.",
            summary="Một số giống khoai tây trồng khảo nghiệm có xuất xứ từ Mỹ.",
        ),
    ]
    explorer = CanonicalFakeExplorer(entities=entities, facts=facts)
    engine = CanonicalFakeEngine(explorer=explorer)
    slm = CanonicalFakeSLM()
    app = create_app(engine=engine, explorer=explorer, local_ai_backend=slm)
    client = TestClient(app)

    for refused_query in (
        "Thuốc BVTV nào bị cấm sử dụng ở Mỹ?",
        "Hoạt chất Chlorpyrifos bị cấm ở Mỹ từ năm nào?",
    ):
        resp = client.post(
            "/api/ask",
            json={"query": refused_query, "mode": "auto", "use_local_ai": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["refused"] is True
        assert data["key_specs"] == []

    for allowed_query in (
        "Hoạt chất Chlorpyrifos có bị cấm ở Việt Nam không?",
        "Giống khoai tây có xuất xứ từ Mỹ?",
    ):
        resp = client.post(
            "/api/ask",
            json={"query": allowed_query, "mode": "auto", "use_local_ai": False},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["refused"] is False
