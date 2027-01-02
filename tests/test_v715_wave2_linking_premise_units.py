"""Wave 2 behavioral TDD tests for entity linking, premise gates, and text units (v7.15)."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.fakes_v715 import (
    CanonicalFakeEngine,
    CanonicalFakeExplorer,
    CanonicalFakeLocalIndex,
    CanonicalFakeSLM,
    make_canonical_entity,
    make_canonical_fact,
)

from wikicrop_kg.graph.entity_linker_v712 import (
    is_citrus_group_query,
    post_filter_linked_entities,
)
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.premise_verifier import (
    LocalPremiseVerifier,
    _has_biological_incompatibility,
    _valid_context_query,
)
from wikicrop_kg.local_ai.rewriter import _split_text_for_polish
from wikicrop_kg.local_ai.vi_input_norm import normalize_vietnamese_input
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer
from wikicrop_kg.web.v711_pipeline_fixes import (
    build_pure_active_composition_answer,
    normalize_salinity_and_numeric_bound,
)


def _entity_keys(payload: dict[str, Any]) -> list[str]:
    """Extract canonical entity keys from an /api/ask response or entity list."""
    out: list[str] = []
    for ent in payload.get("entities") or []:
        if isinstance(ent, dict):
            key = str(ent.get("entity_key") or ent.get("key") or "").strip()
            if key:
                out.append(key)
        elif isinstance(ent, str) and ent.strip():
            out.append(ent.strip())
    return out


def _combined_answer_text(payload: dict[str, Any]) -> str:
    """Collect visible answer text across /api/ask response fields."""
    parts: list[str] = [str(payload.get("answer") or "")]
    for field in ("summary_paragraphs", "answer_points"):
        for item in payload.get(field) or []:
            if isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("summary") or ""))
            else:
                parts.append(str(item or ""))
    return " ".join(p for p in parts if p).strip()


def _ask_with_fakes(
    query: str,
    *,
    explorer: CanonicalFakeExplorer,
    use_local_ai: bool,
) -> dict[str, Any]:
    """Invoke /api/ask through FastAPI TestClient using canonical fakes."""
    engine = CanonicalFakeEngine(explorer=explorer)
    slm = CanonicalFakeSLM()
    app = create_app(engine=engine, explorer=explorer, local_ai_backend=slm)
    resp = TestClient(app).post(
        "/api/ask",
        json={"query": query, "mode": "auto", "use_local_ai": use_local_ai},
    )
    assert resp.status_code == 200
    return resp.json()


class _CitrusScopedFakeExplorer(CanonicalFakeExplorer):
    """CanonicalFakeExplorer extension providing location member plants for Q35."""

    def __init__(
        self,
        *,
        location_plants: dict[str, list[dict[str, Any]]],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._location_plants = {k: list(v) for k, v in location_plants.items()}

    def get_location_member_plants(
        self,
        location_keys: list[str] | str = "",
        *,
        crop_keys: list[str] | None = None,
        limit: int = 200,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return canonical location member plants dict for Q35."""
        del kwargs
        keys = [location_keys] if isinstance(location_keys, str) else list(location_keys or ())
        loc_list = [str(k).strip() for k in keys if str(k or "").strip()]
        crop_set = {str(k).strip() for k in (crop_keys or ()) if str(k or "").strip()}
        ent_map = self._entity_by_key()
        locations = [
            {"location_key": lk, "location_name": str((ent_map.get(lk) or {}).get("ten") or lk)}
            for lk in loc_list
        ]
        raw_rows: list[tuple[str, dict[str, Any]]] = []
        for lk in loc_list or list(self._location_plants.keys()):
            for row in self._location_plants.get(lk) or ():
                raw_rows.append((lk, row))
        adapted: list[dict[str, Any]] = []
        for lk, row in raw_rows:
            pk = str(row.get("plant_key") or row.get("entity_key") or "").strip()
            if not pk or (crop_set and pk not in crop_set):
                continue
            adapted.append({
                "plant_key": pk,
                "plant_name": str(row.get("plant_name") or row.get("ten") or pk),
                "plant_label": str(row.get("plant_label") or row.get("label") or "CayTrong"),
                "loc_key": lk,
                "loc_name": str((ent_map.get(lk) or {}).get("ten") or lk),
            })
        return {
            "locations": locations,
            "origin_plants": [],
            "adapted_plants": adapted[: max(1, int(limit))],
            "pest_occurrences": [],
        }


# ---------------------------------------------------------------------------
# 1. Q05: 2-word crop typo recovery ("khoai lan" -> "Khoai lang") & stub non-block
# ---------------------------------------------------------------------------


def test_q05_vi_input_norm_recovers_two_word_crop_typo_and_negation() -> None:
    """vi_input_norm recovers 'khoai lan' -> 'Khoai lang' and negation accents."""
    norm_q1 = normalize_vietnamese_input(
        "ky thuat trong khoai lan o mien tay",
        entity_accent_map={"khoai lang": "Khoai lang", "mien tay": "miền Tây"},
    )
    assert "khoai lang" in norm_q1.casefold()

    norm_q2 = normalize_vietnamese_input(
        "Kỹ thuật trồng khoai lan đạt năng suất cao?",
        entity_accent_map={"khoai lang": "Khoai lang"},
    )
    assert "khoai lang" in norm_q2.casefold()

    norm_q3 = normalize_vietnamese_input("khong can nuoc khong can dat")
    assert "không cần" in norm_q3.casefold()


def test_q05_neo4j_explorer_stub_lan_does_not_block_khoai_lang() -> None:
    """1-word mention_only stub caytrong:lan must not suppress full caytrong:khoai_lang."""
    entities = [
        make_canonical_entity(
            entity_key="caytrong:lan",
            ten="Lan",
            label="CayTrong",
            coverage_status="mention_only",
            has_dedicated_page=False,
            dedicated_page_id=None,
            fact_count=0,
            degree=1,
        ),
        make_canonical_entity(
            entity_key="caytrong:khoai_lang",
            ten="Khoai lang",
            label="CayTrong",
            cach_goi=["cây khoai lang"],
            coverage_status="full",
            has_dedicated_page=True,
            dedicated_page_id=205,
            fact_count=124,
            degree=20,
        ),
    ]
    local_idx = CanonicalFakeLocalIndex(entities=entities, facts=[], text_units=[])
    exp = Neo4jExplorer(driver=None, database="neo4j")
    exp.bind_local_index(local_idx)

    found = exp.find_query_entities("ky thuat trong khoai lan o mien tay")
    found_keys = [str(e.get("entity_key") or e.get("key") or "") for e in found]
    assert "caytrong:khoai_lang" in found_keys
    assert "caytrong:lan" not in found_keys


@pytest.mark.parametrize("use_local_ai", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        "ky thuat trong khoai lan o mien tay",
        "Kỹ thuật trồng khoai lan đạt năng suất cao?",
    ],
)
def test_q05_api_ask_recovers_khoai_lang_and_supersedes_stub_lan(
    use_local_ai: bool,
    query: str,
) -> None:
    """/api/ask recovers caytrong:khoai_lang and supersedes 1-word stub caytrong:lan."""
    entities = [
        make_canonical_entity(
            entity_key="caytrong:lan",
            ten="Lan",
            label="CayTrong",
            coverage_status="mention_only",
            has_dedicated_page=False,
            dedicated_page_id=None,
            fact_count=0,
            degree=1,
        ),
        make_canonical_entity(
            entity_key="caytrong:khoai_lang",
            ten="Khoai lang",
            label="CayTrong",
            cach_goi=["cây khoai lang"],
            coverage_status="full",
            has_dedicated_page=True,
            dedicated_page_id=205,
            fact_count=124,
            degree=20,
        ),
    ]
    facts = [
        make_canonical_fact(
            fact_id="step:khoai_lang_len_luong",
            fact_type="BuocCanhTac",
            subject_key="caytrong:khoai_lang",
            subject_name="Khoai lang",
            summary="Trồng khoai lang ở miền Tây cần lên luống cao 30-40 cm, thoát nước tốt.",
            evidence=[
                {
                    "unit_id": "u:205:1",
                    "page_title": "Khoai lang",
                    "quote": "Trồng khoai lang ở miền Tây cần lên luống cao 30-40 cm để thoát nước tốt.",
                }
            ],
        ),
        make_canonical_fact(
            fact_id="obs:khoai_lang_yield",
            fact_type="QuanSatTinhTrang",
            subject_key="caytrong:khoai_lang",
            subject_name="Khoai lang",
            trait_name="Năng suất",
            raw_value="20-25",
            unit_raw="tấn/ha",
            summary="Khoai lang trồng đúng kỹ thuật đạt năng suất 20-25 tấn/ha.",
            evidence=[
                {
                    "unit_id": "u:205:2",
                    "page_title": "Khoai lang",
                    "quote": "Khoai lang đạt năng suất 20-25 tấn/ha khi chăm sóc đúng kỹ thuật.",
                }
            ],
        ),
    ]
    passages = {
        "u:205:1": {
            "unit_id": "u:205:1",
            "page_id": 205,
            "page_title": "Khoai lang",
            "section_path": "Kỹ thuật canh tác",
            "unit_index": 1,
            "clean_text": "Trồng khoai lang ở miền Tây cần lên luống cao 30-40 cm để thoát nước tốt.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
        "u:205:2": {
            "unit_id": "u:205:2",
            "page_id": 205,
            "page_title": "Khoai lang",
            "section_path": "Năng suất",
            "unit_index": 2,
            "clean_text": "Khoai lang đạt năng suất 20-25 tấn/ha khi chăm sóc đúng kỹ thuật.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
    }
    explorer = CanonicalFakeExplorer(entities=entities, facts=facts, passages=passages)
    data = _ask_with_fakes(query, explorer=explorer, use_local_ai=use_local_ai)

    assert data["refused"] is False
    keys = _entity_keys(data)
    assert "caytrong:khoai_lang" in keys
    assert "caytrong:lan" not in keys


# ---------------------------------------------------------------------------
# 2. Q06: Impossible survival deprivation refuses cleanly
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "cay lua khong can nuoc khong can dat van song duoc khong",
        "Cay gi khong can anh sang, khong can nuoc va khong can dat van song tot?",
    ],
)
def test_q06_premise_verifier_detects_survival_deprivation(query: str) -> None:
    """Premise verifier flags queries claiming plants live without water/soil/light."""
    res = LocalPremiseVerifier(None).verify(query)
    assert res.is_false_premise is True
    assert _has_biological_incompatibility(query) is True


@pytest.mark.parametrize("use_local_ai", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        "cay lua khong can nuoc khong can dat van song duoc khong",
        "Cay gi khong can anh sang, khong can nuoc va khong can dat van song tot?",
    ],
)
def test_q06_api_ask_refuses_cleanly_in_both_ai_modes(
    use_local_ai: bool,
    query: str,
) -> None:
    """Q06 refuses cleanly with refused=True, key_specs=[], entities=[] in AI-OFF and AI-ON."""
    explorer = CanonicalFakeExplorer()
    data = _ask_with_fakes(query, explorer=explorer, use_local_ai=use_local_ai)

    assert data["refused"] is True
    assert data["key_specs"] == []
    assert data["entities"] == []


# ---------------------------------------------------------------------------
# 3. Q13: Legality query + explicit crop noun "cây cam" vs legality verb "bị cấm"
# ---------------------------------------------------------------------------


def test_q13_post_filter_linked_entities_retains_crop_cam_and_blocks_verb_cam() -> None:
    """caytrong:cam survives when 'cây cam' is explicit, but drops when only legality verb appears."""
    cam_ent = make_canonical_entity(
        entity_key="caytrong:cam",
        ten="Cam",
        label="CayTrong",
        cach_goi=["cây cam"],
        dedicated_page_id=301,
    )
    chlorpyrifos_ent = make_canonical_entity(
        entity_key="hoatchatduongchat:chlorpyrifos",
        ten="Chlorpyrifos",
        label="HoatChatDuongChat",
        coverage_status="mention_only",
        has_dedicated_page=False,
    )

    retained_1 = post_filter_linked_entities(
        [cam_ent, chlorpyrifos_ent],
        "Hoạt chất Chlorpyrifos có được phép phun trên cây cam không?",
    )
    assert "caytrong:cam" in [e["entity_key"] for e in retained_1]

    retained_2 = post_filter_linked_entities(
        [cam_ent],
        "Thuốc Furadan 3G và Basudin 10H còn được phép bón gốc cho cây cam ở Việt Nam không?",
    )
    assert "caytrong:cam" in [e["entity_key"] for e in retained_2]

    suppressed_1 = post_filter_linked_entities(
        [cam_ent, chlorpyrifos_ent],
        "Hoạt chất Chlorpyrifos có bị cấm không?",
    )
    assert "caytrong:cam" not in [e["entity_key"] for e in suppressed_1]

    suppressed_2 = post_filter_linked_entities(
        [cam_ent],
        "thuoc cam su dung",
    )
    assert "caytrong:cam" not in [e["entity_key"] for e in suppressed_2]


@pytest.mark.parametrize("use_local_ai", [False, True])
def test_q13_api_ask_retains_cam_for_crop_and_suppresses_for_legality_verb(
    use_local_ai: bool,
) -> None:
    """/api/ask retains caytrong:cam for explicit 'cây cam' queries and suppresses on verb-only."""
    entities = [
        make_canonical_entity(
            entity_key="caytrong:cam",
            ten="Cam",
            label="CayTrong",
            cach_goi=["cây cam"],
            has_dedicated_page=True,
            dedicated_page_id=301,
            fact_count=2,
            degree=6,
        ),
        make_canonical_entity(
            entity_key="hoatchatduongchat:chlorpyrifos",
            ten="Chlorpyrifos",
            label="HoatChatDuongChat",
            coverage_status="mention_only",
            has_dedicated_page=False,
            fact_count=1,
            degree=3,
        ),
        make_canonical_entity(
            entity_key="sanphamvattu:furadan_3g",
            ten="Furadan 3G",
            label="SanPhamVatTu",
            coverage_status="mention_only",
            has_dedicated_page=False,
            fact_count=1,
            degree=2,
        ),
        make_canonical_entity(
            entity_key="sanphamvattu:basudin_10h",
            ten="Basudin 10H",
            label="SanPhamVatTu",
            coverage_status="mention_only",
            has_dedicated_page=False,
            fact_count=1,
            degree=2,
        ),
    ]
    facts = [
        make_canonical_fact(
            fact_id="pest:cam_chlorpyrifos",
            fact_type="HuongDanDacTri",
            subject_key="caytrong:cam",
            subject_name="Cam",
            materials=["Chlorpyrifos"],
            regulatory_status="banned",
            banned_materials=["Chlorpyrifos"],
            summary="Hoạt chất Chlorpyrifos đã bị loại bỏ khỏi danh mục thuốc BVTV được phép sử dụng tại Việt Nam.",
            evidence=[
                {
                    "unit_id": "u:301:1",
                    "page_title": "Cam",
                    "quote": "Không sử dụng Chlorpyrifos trên cây cam vì đã bị loại khỏi danh mục.",
                }
            ],
        ),
        make_canonical_fact(
            fact_id="pest:cam_furadan_basudin",
            fact_type="HuongDanDacTri",
            subject_key="caytrong:cam",
            subject_name="Cam",
            materials=["Furadan 3G", "Basudin 10H"],
            regulatory_status="banned",
            banned_materials=["Carbofuran", "Diazinon"],
            summary="Furadan 3G và Basudin 10H không còn được phép sử dụng trên cây cam tại Việt Nam.",
            evidence=[
                {
                    "unit_id": "u:301:2",
                    "page_title": "Cam",
                    "quote": "Thuốc chứa Carbofuran (Furadan 3G) và Diazinon (Basudin 10H) đã bị cấm sử dụng.",
                }
            ],
        ),
    ]
    passages = {
        "u:301:1": {
            "unit_id": "u:301:1",
            "page_id": 301,
            "page_title": "Cam",
            "section_path": "Phòng trừ sâu bệnh",
            "unit_index": 1,
            "clean_text": "Không sử dụng Chlorpyrifos trên cây cam vì đã bị loại khỏi danh mục.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
        "u:301:2": {
            "unit_id": "u:301:2",
            "page_id": 301,
            "page_title": "Cam",
            "section_path": "Phòng trừ sâu bệnh",
            "unit_index": 2,
            "clean_text": "Thuốc chứa Carbofuran (Furadan 3G) và Diazinon (Basudin 10H) đã bị cấm sử dụng.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        },
    }
    explorer = CanonicalFakeExplorer(entities=entities, facts=facts, passages=passages)

    for crop_query in (
        "Hoạt chất Chlorpyrifos có được phép phun trên cây cam không?",
        "Thuốc Furadan 3G và Basudin 10H còn được phép bón gốc cho cây cam ở Việt Nam không?",
    ):
        data = _ask_with_fakes(crop_query, explorer=explorer, use_local_ai=use_local_ai)
        assert "caytrong:cam" in _entity_keys(data)

    for verb_only_query in (
        "Hoạt chất Chlorpyrifos có bị cấm không?",
        "thuoc cam su dung",
    ):
        data_verb = _ask_with_fakes(verb_only_query, explorer=explorer, use_local_ai=use_local_ai)
        assert "caytrong:cam" not in _entity_keys(data_verb)


# ---------------------------------------------------------------------------
# 4. Q31: Incompatible graft & herbicide-for-fungus false premises
# ---------------------------------------------------------------------------


def test_q31_premise_verifier_no_premature_bypass_for_graft_or_pesticide_class() -> None:
    """_valid_context_query must not return True prematurely when graft/pesticide-class fails."""
    q_graft = "Ghép cành sầu riêng lên gốc cây lúa để chịu ngập và dùng thuốc gì trừ sâu?"
    profile_graft = "Sầu riêng (CayTrong); Lúa (CayTrong)"
    assert _valid_context_query(q_graft, profile_graft) is False
    res_graft = LocalPremiseVerifier(None).verify(q_graft, plant_profile=profile_graft)
    assert res_graft.is_false_premise is True

    q_herb = "Dùng thuốc trừ cỏ 2,4-D để phun trị bệnh đạo ôn trên lúa có hiệu quả không?"
    profile_herb = "Lúa (CayTrong)"
    assert _valid_context_query(q_herb, profile_herb) is False
    res_herb = LocalPremiseVerifier(None).verify(q_herb, plant_profile=profile_herb)
    assert res_herb.is_false_premise is True


@pytest.mark.parametrize("use_local_ai", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        "Ghép cành sầu riêng lên gốc cây lúa để chịu ngập và dùng thuốc gì trừ sâu?",
        "Dùng thuốc trừ cỏ 2,4-D để phun trị bệnh đạo ôn trên lúa có hiệu quả không?",
    ],
)
def test_q31_api_ask_refuses_out_of_domain_in_both_ai_modes(
    use_local_ai: bool,
    query: str,
) -> None:
    """Q31 returns refused=True, status='out_of_domain', key_specs=[], len(entities)<=4."""
    entities = [
        make_canonical_entity(
            entity_key="caytrong:lua",
            ten="Lúa",
            label="CayTrong",
            cach_goi=["cây lúa"],
            has_dedicated_page=True,
            dedicated_page_id=101,
            fact_count=2,
            degree=6,
        ),
        make_canonical_entity(
            entity_key="caytrong:sau_rieng",
            ten="Sầu riêng",
            label="CayTrong",
            cach_goi=["cây sầu riêng"],
            has_dedicated_page=True,
            dedicated_page_id=401,
            fact_count=1,
            degree=4,
        ),
        make_canonical_entity(
            entity_key="saubenh:benh_dao_on",
            ten="Bệnh đạo ôn",
            label="SauBenh",
            cach_goi=["đạo ôn"],
            coverage_status="mention_only",
            has_dedicated_page=False,
            fact_count=1,
            degree=3,
        ),
        make_canonical_entity(
            entity_key="hoatchatduongchat:2_4_d",
            ten="2,4-D",
            label="HoatChatDuongChat",
            cach_goi=["thuốc trừ cỏ 2,4-D"],
            coverage_status="mention_only",
            has_dedicated_page=False,
            fact_count=1,
            degree=2,
        ),
    ]
    taxonomy_by_key = {
        "caytrong:lua": {
            "entity_key": "caytrong:lua",
            "subject_name": "Lúa",
            "crop_name": "Lúa",
            "taxa": [{"taxon_key": "taxon:poaceae", "ten": "Poaceae", "rank": "họ", "hop": 1}],
            "crop_groups": ["Cây lương thực"],
        },
        "caytrong:sau_rieng": {
            "entity_key": "caytrong:sau_rieng",
            "subject_name": "Sầu riêng",
            "crop_name": "Sầu riêng",
            "taxa": [{"taxon_key": "taxon:malvaceae", "ten": "Malvaceae", "rank": "họ", "hop": 1}],
            "crop_groups": ["Cây ăn quả nhiệt đới"],
        },
    }
    facts = [
        make_canonical_fact(
            fact_id="obs:lua_general",
            fact_type="QuanSatTinhTrang",
            subject_key="caytrong:lua",
            subject_name="Lúa",
            trait_name="Sinh trưởng",
            raw_value="95-100",
            unit_raw="ngày",
            summary="Cây lúa thuộc họ Hòa thảo (Poaceae).",
        ),
    ]
    explorer = CanonicalFakeExplorer(
        entities=entities,
        facts=facts,
        taxonomy_by_key=taxonomy_by_key,
    )
    data = _ask_with_fakes(query, explorer=explorer, use_local_ai=use_local_ai)

    assert data["refused"] is True
    assert data["status"] == "out_of_domain"
    assert data["key_specs"] == []
    assert len(data.get("entities") or []) <= 4


# ---------------------------------------------------------------------------
# 5. Q35: Citrus group query scopes strictly to Rutaceae, excluding tropical fruits
# ---------------------------------------------------------------------------


def test_q35_citrus_group_entity_linker_blocks_tropical_fruit_group() -> None:
    """is_citrus_group_query is True and blocks nhomcay:cay_an_qua_nhiet_doi unless explicit."""
    q_citrus = "Cây có múi ở ĐBSCL phổ biến như thế nào?"
    assert is_citrus_group_query(q_citrus) is True

    ent_tropical = make_canonical_entity(
        entity_key="nhomcay:cay_an_qua_nhiet_doi",
        ten="Cây ăn quả nhiệt đới",
        label="NhomCay",
        coverage_status="mention_only",
        has_dedicated_page=False,
    )
    ent_citrus = make_canonical_entity(
        entity_key="nhomcay:cay_co_mui",
        ten="Cây có múi",
        label="NhomCay",
        coverage_status="mention_only",
        has_dedicated_page=False,
    )
    ent_dbscl = make_canonical_entity(
        entity_key="diadanh:dbscl",
        ten="ĐBSCL",
        label="DiaDanh",
        cach_goi=["Đồng bằng sông Cửu Long"],
        coverage_status="mention_only",
        has_dedicated_page=False,
    )

    filtered = post_filter_linked_entities([ent_tropical, ent_citrus, ent_dbscl], q_citrus)
    filtered_keys = [e["entity_key"] for e in filtered]
    assert "nhomcay:cay_an_qua_nhiet_doi" not in filtered_keys
    assert "nhomcay:cay_co_mui" in filtered_keys

    explicit_filtered = post_filter_linked_entities(
        [ent_tropical, ent_dbscl],
        "Cây ăn quả nhiệt đới ở ĐBSCL phổ biến như thế nào?",
    )
    assert "nhomcay:cay_an_qua_nhiet_doi" in [e["entity_key"] for e in explicit_filtered]


@pytest.mark.parametrize("use_local_ai", [False, True])
def test_q35_api_ask_scopes_citrus_strictly_to_rutaceae(use_local_ai: bool) -> None:
    """Q35 scopes results strictly to Rutaceae (Cam, Bưởi, Chanh, Quýt) and excludes non-Rutaceae."""
    citrus_specs = [
        ("caytrong:cam", "Cam", 501),
        ("caytrong:buoi", "Bưởi", 502),
        ("caytrong:chanh", "Chanh", 503),
        ("caytrong:quyt", "Quýt", 504),
    ]
    non_citrus_specs = [
        ("caytrong:chuoi", "Chuối", "Musaceae", 511),
        ("caytrong:dua", "Dừa", "Arecaceae", 512),
        ("caytrong:sau_rieng", "Sầu riêng", "Malvaceae", 513),
        ("caytrong:xoai", "Xoài", "Anacardiaceae", 514),
        ("caytrong:mit", "Mít", "Moraceae", 515),
        ("caytrong:man", "Mận", "Myrtaceae", 516),
    ]

    entities: list[dict[str, Any]] = [
        make_canonical_entity(
            entity_key="nhomcay:cay_co_mui",
            ten="Cây có múi",
            label="NhomCay",
            coverage_status="mention_only",
            has_dedicated_page=False,
            degree=8,
        ),
        make_canonical_entity(
            entity_key="nhomcay:cay_an_qua_nhiet_doi",
            ten="Cây ăn quả nhiệt đới",
            label="NhomCay",
            coverage_status="mention_only",
            has_dedicated_page=False,
            degree=10,
        ),
        make_canonical_entity(
            entity_key="diadanh:dbscl",
            ten="ĐBSCL",
            label="DiaDanh",
            cach_goi=["Đồng bằng sông Cửu Long"],
            coverage_status="mention_only",
            has_dedicated_page=False,
            degree=12,
        ),
    ]
    taxonomy_by_key: dict[str, dict[str, Any]] = {}
    facts: list[dict[str, Any]] = []
    passages: dict[str, dict[str, Any]] = {}
    dbscl_plants: list[dict[str, Any]] = []

    for ek, name, pid in citrus_specs:
        ent = make_canonical_entity(
            entity_key=ek,
            ten=name,
            label="CayTrong",
            has_dedicated_page=True,
            dedicated_page_id=pid,
            fact_count=1,
            degree=5,
        )
        entities.append(ent)
        dbscl_plants.append({**ent, "crop_groups": ["Cây có múi"], "family": "Rutaceae"})
        taxonomy_by_key[ek] = {
            "entity_key": ek,
            "subject_name": name,
            "crop_name": name,
            "taxa": [{"taxon_key": "taxon:rutaceae", "ten": "Rutaceae", "rank": "họ", "hop": 1}],
            "crop_groups": ["Cây có múi"],
        }
        uid = f"u:{pid}:1"
        facts.append(
            make_canonical_fact(
                fact_id=f"obs:{ek}_dbscl",
                fact_type="QuanSatTinhTrang",
                subject_key=ek,
                subject_name=name,
                trait_name="Phân bố",
                raw_value="ĐBSCL",
                summary=f"{name} thuộc nhóm cây có múi (Rutaceae) trồng phổ biến ở ĐBSCL.",
                evidence=[{"unit_id": uid, "page_title": name, "quote": f"{name} trồng phổ biến ở ĐBSCL."}],
            )
        )
        passages[uid] = {
            "unit_id": uid,
            "page_id": pid,
            "page_title": name,
            "section_path": "Phân bố",
            "unit_index": 1,
            "clean_text": f"{name} trồng phổ biến ở ĐBSCL.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        }

    for ek, name, family, pid in non_citrus_specs:
        ent = make_canonical_entity(
            entity_key=ek,
            ten=name,
            label="CayTrong",
            has_dedicated_page=True,
            dedicated_page_id=pid,
            fact_count=1,
            degree=5,
        )
        entities.append(ent)
        dbscl_plants.append({**ent, "crop_groups": ["Cây ăn quả nhiệt đới"], "family": family})
        taxonomy_by_key[ek] = {
            "entity_key": ek,
            "subject_name": name,
            "crop_name": name,
            "taxa": [{"taxon_key": f"taxon:{family.lower()}", "ten": family, "rank": "họ", "hop": 1}],
            "crop_groups": ["Cây ăn quả nhiệt đới"],
        }
        uid = f"u:{pid}:1"
        facts.append(
            make_canonical_fact(
                fact_id=f"obs:{ek}_dbscl",
                fact_type="QuanSatTinhTrang",
                subject_key=ek,
                subject_name=name,
                trait_name="Phân bố",
                raw_value="ĐBSCL",
                summary=f"{name} thuộc nhóm cây ăn quả nhiệt đới trồng nhiều tại ĐBSCL.",
                evidence=[{"unit_id": uid, "page_title": name, "quote": f"{name} trồng nhiều tại ĐBSCL."}],
            )
        )
        passages[uid] = {
            "unit_id": uid,
            "page_id": pid,
            "page_title": name,
            "section_path": "Phân bố",
            "unit_index": 1,
            "clean_text": f"{name} trồng nhiều tại ĐBSCL.",
            "source_quarantined": False,
            "exclude_from_retrieval": False,
        }

    explorer = _CitrusScopedFakeExplorer(
        location_plants={"diadanh:dbscl": dbscl_plants},
        entities=entities,
        facts=facts,
        passages=passages,
        taxonomy_by_key=taxonomy_by_key,
    )
    data = _ask_with_fakes(
        "Cây có múi ở ĐBSCL phổ biến như thế nào?",
        explorer=explorer,
        use_local_ai=use_local_ai,
    )

    assert data["refused"] is False
    keys = set(_entity_keys(data))
    assert "nhomcay:cay_an_qua_nhiet_doi" not in keys
    for excluded_key, excluded_name, _, _ in non_citrus_specs:
        assert excluded_key not in keys
        assert excluded_name.casefold() not in _combined_answer_text(data).casefold()
    assert any(ck in keys for ck, _, _ in citrus_specs) or any(
        name.casefold() in _combined_answer_text(data).casefold() for _, name, _ in citrus_specs
    )


# ---------------------------------------------------------------------------
# 6. A09A-32: build_pure_active_composition_answer
# ---------------------------------------------------------------------------


def test_a09a_32_build_pure_active_composition_answer_guards_vs_pure_queries() -> None:
    """Rejects treatment-mixed queries ('đặc trị sâu') and formats pure composition queries cleanly."""
    entities = [
        make_canonical_entity(
            entity_key="sanphamvattu:radiant_60ec",
            ten="Radiant 60EC",
            label="SanPhamVatTu",
        ),
        make_canonical_entity(
            entity_key="sanphamvattu:prevathon_5sc",
            ten="Prevathon 5SC",
            label="SanPhamVatTu",
        ),
        make_canonical_entity(
            entity_key="hoatchatduongchat:spinetoram",
            ten="Spinetoram",
            label="HoatChatDuongChat",
        ),
        make_canonical_entity(
            entity_key="hoatchatduongchat:chlorantraniliprole",
            ten="Chlorantraniliprole",
            label="HoatChatDuongChat",
        ),
    ]
    radiant_facts = [
        {
            "subject_key": "sanphamvattu:radiant_60ec",
            "relation": "CHUA_HOAT_CHAT",
            "object_key": "hoatchatduongchat:spinetoram",
        }
    ]
    prevathon_facts = [
        {
            "subject_key": "sanphamvattu:prevathon_5sc",
            "relation": "CHUA_HOAT_CHAT",
            "object_key": "hoatchatduongchat:chlorantraniliprole",
        }
    ]

    mixed = build_pure_active_composition_answer(
        "Thuốc Radiant 60EC đặc trị sâu đó chứa hoạt chất nào?",
        entities,
        radiant_facts,
        True,
    )
    assert mixed is None

    pure_prevathon = build_pure_active_composition_answer(
        "Thuốc Prevathon 5SC chứa hoạt chất gì?",
        entities,
        prevathon_facts,
        True,
    )
    assert pure_prevathon is not None
    assert "Prevathon 5SC" in pure_prevathon
    assert "Chlorantraniliprole" in pure_prevathon

    pure_radiant = build_pure_active_composition_answer(
        "Thuốc Radiant 60EC chứa hoạt chất nào?",
        entities,
        radiant_facts,
        True,
    )
    assert pure_radiant is not None
    assert "Radiant 60EC" in pure_radiant
    assert "Spinetoram" in pure_radiant


# ---------------------------------------------------------------------------
# 7. A07-24 / A09A-34: normalize_salinity_and_numeric_bound
# ---------------------------------------------------------------------------


def test_a07_24_normalize_salinity_repairs_percent_without_overwriting() -> None:
    """Salinity '0,2%' normalizes to ('0,2‰', 0.2) and never overwrites with '%'."""
    assert normalize_salinity_and_numeric_bound("0,2%", trait="Độ mặn") == ("0,2‰", 0.2)
    assert normalize_salinity_and_numeric_bound(
        "0,2%",
        canonical_unit="%",
        unit_raw="%",
        trait="Độ mặn",
    ) == ("0,2‰", 0.2)
    assert normalize_salinity_and_numeric_bound("85%", trait="Tỷ lệ nảy mầm") == ("85%", 85.0)


# ---------------------------------------------------------------------------
# 8. A06-02: Fidelity verifier catches mg/l -> g/l and mg -> g unit mutations
# ---------------------------------------------------------------------------


def test_a06_02_fidelity_verifier_catches_mg_to_g_unit_mutations() -> None:
    """verify_rewrite_fidelity must reject 5 mg/l -> 5 g/l and 10 mg -> 10 g mutations."""
    res_conc = verify_rewrite_fidelity(
        "Pha thuốc ở nồng độ 5 mg/l để phun lên lá.",
        "Pha thuốc ở nồng độ 5 g/l để phun lên lá.",
    )
    assert res_conc.ok is False
    assert res_conc.reasons

    res_mass = verify_rewrite_fidelity(
        "Hòa tan 10 mg hoạt chất trong nước sạch.",
        "Hòa tan 10 g hoạt chất trong nước sạch.",
    )
    assert res_mass.ok is False
    assert res_mass.reasons

    res_ok = verify_rewrite_fidelity(
        "Pha thuốc ở nồng độ 5 mg/l và hòa tan 10 mg hoạt chất trong nước sạch.",
        "Dung dịch được pha ở nồng độ 5 mg/l và hòa tan 10 mg hoạt chất trong nước sạch.",
    )
    assert res_ok.ok is True


# ---------------------------------------------------------------------------
# 9. A06-04: _split_text_for_polish preserves 'Bệnh này...' and 'Thuốc này...'
# ---------------------------------------------------------------------------


def test_a06_04_split_text_for_polish_preserves_disease_and_pesticide_pronouns() -> None:
    """_split_text_for_polish must not replace 'Bệnh này...' or 'Thuốc này...' with 'Lúa'."""
    text = (
        "Cây lúa sinh trưởng tốt trong điều kiện đất phù sa màu mỡ và đủ nước tưới. "
        "Bệnh này thường xuất hiện mạnh vào giai đoạn đẻ nhánh khi ẩm độ không khí cao. "
        "Thuốc này cần được sử dụng đúng liều lượng khuyến cáo trên bao bì sản phẩm."
    )
    chunks = _split_text_for_polish(text, "Lúa", 90)
    assert len(chunks) >= 2
    joined = " ".join(chunks)
    assert "Bệnh này" in joined
    assert "Thuốc này" in joined
    assert "Lúa thường xuất hiện" not in joined
    assert "Lúa cần được sử dụng" not in joined
