"""Regression & architectural guard tests for v6.8-zero-domain-regex (Package 1 + Package 2)."""

from __future__ import annotations

import json
import pathlib

import pytest

from wikicrop_kg.core.contracts_v7 import ALLOWED_TIE_CHOICES, DeterministicTieBreaker
from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.semantic_router import (
    classify_out_of_scope_semantic,
    classify_query_intents_semantic,
    clear_default_embed_fn,
    get_default_embed_fn,
    get_premise_cues,
    get_router_hint_group,
    is_asking_if_banned_semantic,
    match_clauses_to_query_semantic,
    register_default_embed_fn,
    route_query_v7,
)
from wikicrop_kg.verify.pesticide_safety_gate import (
    get_banned_brand_mappings,
    has_household_non_ag_chemical,
)
from wikicrop_kg.verify.physics_unit_gate import has_ocr_degree_artifact
from wikicrop_kg.verify.unit_norm_v60 import normalize_observation_unit_v60, scrub_ocr_temp_label
from wikicrop_kg.verify.unit_registry import detect_attribute_contexts
from wikicrop_kg.web.answer_formatter import detect_variety_recommendation_traits
from wikicrop_kg.web.app import _check_out_of_scope_query, _is_asking_if_banned


class TestAllOntologyJsonValid:
    def test_all_ontology_files_parse(self) -> None:
        ont_dir = pathlib.Path(__file__).resolve().parents[1] / "data" / "ontology"
        expected = {
            "agronomic_concepts.json",
            "agronomic_scales.json",
            "botanical_taxonomy_rules.json",
            "bvtv_regulatory_registry.json",
            "kg_curation_ontology.json",
            "semantic_router_config.json",
            "trait_families.json",
            "unit_registry.json",
            "vi_normalization_lexicon.json",
        }
        actual = {p.name for p in ont_dir.glob("*.json")}
        assert expected.issubset(actual)
        for p in sorted(ont_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            assert isinstance(data, dict) and data


class TestOODSemanticRouter:
    @pytest.mark.parametrize(
        "query,expected_kind",
        [
            ("Giá lúa ST25 hôm nay bao nhiêu tiền 1kg?", "market_price"),
            ("Hôm nay thị trường thu mua gạo ST25 mức giá tầm bao nhiêu?", "market_price"),
            ("Dự báo thời tiết Cần Thơ ngày mai", "realtime_weather"),
            ("Mai Cần Thơ có đổ mưa dông không?", "realtime_weather"),
            ("Cách nấu chè bưởi ngon tại nhà", "household_cooking"),
            ("Chỉ tôi công thức hầm súp khoai tây ăn tối", "household_cooking"),
        ],
    )
    def test_blocks_out_of_scope_including_paraphrases(self, query: str, expected_kind: str) -> None:
        assert classify_out_of_scope_semantic(query) == expected_kind
        assert _check_out_of_scope_query(query) is not None

    @pytest.mark.parametrize(
        "query",
        [
            "Giá trị kinh tế của cây lúa ở Đồng bằng sông Cửu Long",
            "Giá thể trồng dưa lưới phù hợp nhất",
            "Nhiệt độ và lượng mưa tối ưu cho cây cà phê",
            "Đun sôi làm giảm độc tố trong hạt đậu nành",
            "Kỹ thuật trồng bưởi da xanh",
        ],
    )
    def test_never_blocks_in_domain_agronomy(self, query: str) -> None:
        assert classify_out_of_scope_semantic(query) is None
        assert _check_out_of_scope_query(query) is None


class TestBVTVAndIntentsSemantic:
    def test_banned_vs_permitted_polarity(self) -> None:
        assert is_asking_if_banned_semantic("Paraquat có bị cấm ở Việt Nam không?") is True
        assert _is_asking_if_banned("hoạt chất chlorpyrifos có bị rút khỏi danh mục không?") is True
        assert is_asking_if_banned_semantic("Paraquat có hợp pháp để phun lúa không?") is False
        assert _is_asking_if_banned("paraquat có được phép dùng không?") is False
        assert is_asking_if_banned_semantic("hoạt chất này không bị cấm đúng không?") is False

    def test_household_non_ag_chemical_fuzzy_and_exact(self) -> None:
        assert has_household_non_ag_chemical("phun nước rửa chén lên cây lúa") is True
        assert has_household_non_ag_chemical("pha thuốc tẩy javel diệt rầy") is True
        assert has_household_non_ag_chemical("phun azoxystrobin trị đạo ôn") is False

    def test_banned_brand_mappings_loaded_from_json(self) -> None:
        rules = get_banned_brand_mappings()
        assert len(rules) >= 16
        assert any(label == "Viben C" and "Benomyl" in actives for _p, actives, label in rules)

    def test_variety_recommendation_traits_without_bare_disease_whitelist(self) -> None:
        traits = detect_variety_recommendation_traits("giống lúa nào kháng đạo ôn", entities=[])
        assert "khang_sau_benh" in traits

    def test_rewriter_semantic_facet_rescue(self) -> None:
        clauses = [
            "Giống lúa ST25 cho năng suất trung bình 6,5 - 7,0 tấn/ha.",
            "Hạt gạo ST25 có hương thơm dứa, cơm dẻo ngọt.",
            "Giá bán tham khảo ngoài chợ thay đổi theo mùa.",
        ]
        hit_idxs = match_clauses_to_query_semantic("so sánh chất lượng hạt gạo cơm ngon dẻo", clauses)
        assert 1 in hit_idxs
        assert "comparison" in classify_query_intents_semantic("so sánh chất lượng các giống lúa")

    def test_trailing_punctuation_does_not_break_intent_matching(self) -> None:
        assert "bvtv_legality" in classify_query_intents_semantic(
            "Phun Clopyrifos 48EC trị sâu cuốn lá lúa có được không?"
        )
        assert is_asking_if_banned_semantic("Paraquat có bị cấm?") is True
        assert is_asking_if_banned_semantic("Paraquat dùng được không?") is False


class TestUnitAttributeContextsDataDriven:
    def test_detect_attribute_contexts(self) -> None:
        assert "rainfall" in detect_attribute_contexts("lượng nước mưa trung bình")
        assert "brix" in detect_attribute_contexts("hàm lượng đường brix")
        assert "salinity" in detect_attribute_contexts("khả năng chịu mặn")
        assert "ph" in detect_attribute_contexts("độ pH đất")
        assert "yield" in detect_attribute_contexts("năng suất trung bình")
        assert "calendar_year" in detect_attribute_contexts("năm công nhận giống")

    def test_unit_norm_v60_contexts(self) -> None:
        r_rain = normalize_observation_unit_v60(
            {"attribute_canonical": "Lượng mưa trung bình", "raw_value": "1500 mm", "unit_raw": "mm", "gia_tri_min": 1500, "gia_tri_max": 1500}
        )
        assert r_rain["canonical_unit"] == "mm"

        r_sal = normalize_observation_unit_v60(
            {"attribute_canonical": "Độ mặn tối đa", "raw_value": "4%", "unit_raw": "%", "gia_tri_min": 4, "gia_tri_max": 4}
        )
        assert r_sal["canonical_unit"] == "‰"

        r_brix = normalize_observation_unit_v60(
            {"attribute_canonical": "Hàm lượng đường Brix", "raw_value": "14%", "unit_raw": "%", "gia_tri_min": 14, "gia_tri_max": 14}
        )
        assert r_brix["canonical_unit"] == "°Brix"

        r_yield = normalize_observation_unit_v60(
            {"attribute_canonical": "Năng suất hạt", "raw_value": "6500 kg/ha", "unit_raw": "kg/ha", "gia_tri_min": 6500, "gia_tri_max": 6500}
        )
        assert r_yield["canonical_unit"] == "tấn/ha"
        assert r_yield["canonical_value_min"] == 6.5

        r_year = normalize_observation_unit_v60(
            {"attribute_canonical": "Năm công nhận", "raw_value": "2019", "unit_raw": "năm", "gia_tri_min": 2019, "gia_tri_max": 2019}
        )
        assert r_year["canonical_unit"] == "calendar_year"

        assert scrub_ocr_temp_label("bảo quản 150C") == "bảo quản 15°C"
        assert scrub_ocr_temp_label("đun sôi 100C trong 5 phút") == "đun sôi 100C trong 5 phút"
        assert has_ocr_degree_artifact("bảo quản kho lạnh 150C", canonical_unit="°C", vmax=150.0) is True
        assert has_ocr_degree_artifact("nấu nước sôi 100°C", canonical_unit="°C", vmax=100.0) is False


class TestZeroDomainRegexStaticGuard:
    @pytest.mark.parametrize(
        "rel_path,forbidden_defs",
        [
            (
                "src/wikicrop_kg/web/app.py",
                [
                    "_OUT_OF_SCOPE_MARKET_RE =",
                    "_OUT_OF_SCOPE_COOKING_RE =",
                    "_WEATHER_METEO_RE =",
                    "_WEATHER_REALTIME_RE =",
                    "_BVTV_LEGALITY_Q_RE = re.compile",
                    "_VECTOR_TRANSMISSION_Q_RE = re.compile",
                    "_HOUSEHOLD_CHEM_RE =",
                    "_GRAFT_ACTION_RE =",
                    "_BROAD_QUERY_CUES =",
                    "_COMPARISON_CUES =",
                ],
            ),
            (
                "src/wikicrop_kg/web/answer_formatter.py",
                [
                    "_CANON_BARE_DISEASE_TERMS =",
                    "_VARIETY_REC_CUE_RE =",
                    "_NEGATIVE_RESIST_VAL_RE =",
                    "_PURE_ABIOTIC_VAL_RE =",
                ],
            ),
            (
                "src/wikicrop_kg/local_ai/rewriter.py",
                [
                    "_FACET_RULES:",
                    "_BROAD_KEEP_RE =",
                    "_TAXONOMY_QUERY_RE =",
                    "_OBVIOUS_NOISE_RE =",
                ],
            ),
            (
                "src/wikicrop_kg/graph/graphrag_query.py",
                [
                    "_GLOBAL_HINTS =",
                    "_LOCAL_HINTS =",
                    "_SPECIFIC_LOCAL_HINTS =",
                    "_BRIDGE_INTENT_HINTS =",
                ],
            ),
            (
                "src/wikicrop_kg/verify/unit_norm_v60.py",
                [
                    "_RAINFALL_ATTR_RE =",
                    "_SALINITY_ATTR_RE =",
                    "_BRIX_ATTR_RE =",
                    "_YIELD_ATTR_RE =",
                    "_PH_ATTR_RE =",
                    "_TEMP_ATTR_RE =",
                    "_CALENDAR_YEAR_ATTR_RE =",
                    "_DIMLESS_PCT_RE =",
                ],
            ),
            (
                "src/wikicrop_kg/retrieval/engine.py",
                [
                    "_PESTICIDE_INTENT_RE =",
                    "_PEST_INTENT_RE =",
                    "_COMPARISON_INTENT_RE =",
                    "_TAXONOMY_INTENT_RE =",
                    "_GLOBAL_MULTI_PAGE_RE =",
                ],
            ),
            (
                "src/wikicrop_kg/graph/build_v60.py",
                [
                    "_EXTRA_BANNED_BRAND_RULES: tuple",
                    "    \"sub_spherical\": \"gần cầu\",",
                    "    \"aeschynomeneae\":",
                ],
            ),
            (
                "src/wikicrop_kg/web/concept_qa.py",
                [
                    "_RELATION_SPECS: dict",
                    "_METRIC_DEFINITIONS: tuple",
                    "_PRACTICE_CONCEPTS: dict",
                    "_SEASON_DEFS: tuple",
                    "_DEF_TRIGGER_RE = re.compile",
                    "_OPEN_ENTITY_Q_RE = re.compile",
                    "_BANNED_CATALOG_RE = re.compile",
                    "{\"cây\", \"giống\", \"bệnh\", \"sâu\"",
                ],
            ),
            (
                "src/wikicrop_kg/graph/graphrag_index.py",
                [
                    "\"canh\", \"xen\", \"luân\", \"thường\", \"tổng\", \"hợp\", \"gieo\",",
                    "\"tấn/ha\": (\"yield\", 1000.0)",
                    "_PHASE_ACCENTED_TRIGGERS: dict[str, tuple[str, ...]] = {",
                    "_VI_COMPOUND_MASK_RE = re.compile(",
                    "_TAX_COMPOUND_MASK_RE = re.compile(",
                    "GENERIC_SINGLE_WORD_ALIAS_NOISE = frozenset({",
                    "pest_intent_tokens = {\"thuốc\",",
                    "cultivation_intent_tokens = {",
                    "soil_env_intent_tokens = {",
                    "{\"thuốc\", \"bệnh\", \"sâu\", \"rầy\", \"nấm\", \"hoạt chất\", \"bvtv\"}",
                    "{\"không\", \"tránh\", \"cấm\", \"hạn\", \"chế\"}",
                ],
            ),
            (
                "src/wikicrop_kg/retrieval/cross_encoder.py",
                [
                    "_REMEDY_QUERY_TOKENS = frozenset",
                    "_REMEDY_DOC_TOKENS = frozenset",
                    "_STOP_TOKENS = frozenset({",
                ],
            ),
            (
                "src/wikicrop_kg/graph/synthesizer.py",
                [
                    "_QUANT_QUERY_HINTS = (",
                    "_SYNTH_SCAFFOLD_TOKS = frozenset({",
                    "(\"xuất xứ\", \"nguồn gốc\", \"chọn tạo\"",
                    "(\"sâu\", \"bệnh\", \"kháng\", \"chống chịu\")",
                ],
            ),
            (
                "src/wikicrop_kg/web/app.py",
                [
                    "any(k in qn for k in (\"thuốc\", \"hoạt chất\", \"phân bón\", \"vật tư\"",
                    "any(k in qn for k in (\"thích hợp\", \"nhạy cảm\", \"chịu được\", \"dùng để\"",
                    "any(kw in qn_fb for kw in (\"sâu\", \"bệnh\", \"phòng trừ\", \"thuốc\"))",
                ],
            ),
            (
                "src/wikicrop_kg/web/answer_formatter.py",
                [
                    "_ask_sens = any(k in qn for k in (\"nhạy cảm\",",
                    "_ask_nutr = any(k in qn for k in (\"dưỡng chất\",",
                    "_ask_gen = any(k in qn for k in (\"tài nguyên gen\",",
                ],
            ),
        ],
    )
    def test_deleted_domain_hardcodes_do_not_return(self, rel_path: str, forbidden_defs: list[str]) -> None:
        src = (pathlib.Path(__file__).resolve().parents[1] / rel_path).read_text(encoding="utf-8")
        for token in forbidden_defs:
            assert token not in src, f"Forbidden hardcoded definition {token!r} still in {rel_path}"


class TestV7ZeroWhitelistRouterGuards:
    def test_semantic_router_config_purged_bucket_a_markers(self) -> None:
        cfg_path = pathlib.Path(__file__).resolve().parents[1] / "data" / "ontology" / "semantic_router_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert "intent_markers" not in cfg
        assert "ood_metadata" not in cfg
        assert "query_hint_groups" not in cfg
        premise_cues = cfg.get("premise_cues") or {}
        assert "assert_markers" not in premise_cues
        assert "open_tax_question_markers" not in premise_cues
        assert isinstance(premise_cues.get("rank_map"), dict) and "họ" in premise_cues["rank_map"]
        # v7 calibration fields present
        cal = cfg.get("calibration") or {}
        for k in ("tau_lo", "tau_hi", "temperature_T", "gray_margin", "entropy_gray_hi"):
            assert k in cal
        # Backward compat stubs do not crash
        assert get_router_hint_group("taxonomy_only") == ()
        assert "rank_map" in get_premise_cues()

    def test_trait_families_and_unit_registry_purged_bucket_a(self) -> None:
        ont_dir = pathlib.Path(__file__).resolve().parents[1] / "data" / "ontology"
        tf = json.loads((ont_dir / "trait_families.json").read_text(encoding="utf-8"))
        assert all("pattern" not in f for f in (tf.get("families") or []))
        assert all(f.get("prototypes_vi") for f in (tf.get("families") or []))

        ur = json.loads((ont_dir / "unit_registry.json").read_text(encoding="utf-8"))
        for ctx_name, entry in (ur.get("attribute_contexts") or {}).items():
            assert "terms" not in entry, f"Bucket A 'terms' still present in unit_registry.attribute_contexts.{ctx_name}"
            assert entry.get("prototypes_vi"), f"Missing prototypes_vi for {ctx_name}"
        # QUDT Bucket B tables remain intact
        for k in ("simple_unit_map", "unit_conversions", "si_unit_canonical", "physics_bounds", "ortho_replacements"):
            assert ur.get(k), f"Bucket B QUDT table {k} missing"

    def test_bvtv_circular_75_2025_and_fuzzy_policy_intact(self) -> None:
        ont_dir = pathlib.Path(__file__).resolve().parents[1] / "data" / "ontology"
        reg = json.loads((ont_dir / "bvtv_regulatory_registry.json").read_text(encoding="utf-8"))
        banned = reg.get("banned_or_withdrawn") or []
        assert len(banned) >= 23
        assert reg.get("default_circular") == "75/2025/TT-BNNMT"
        assert isinstance(reg.get("fuzzy_typo_policy"), dict) and reg["fuzzy_typo_policy"].get("min_ratio")

    def test_source_guards_for_v7_files(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[1]
        sr_src = (root / "src" / "wikicrop_kg" / "graph" / "semantic_router.py").read_text(encoding="utf-8")
        assert 'cfg.get("intent_markers")' not in sr_src
        assert 'cfg.get("ood_metadata")' not in sr_src
        assert 'cfg.get("query_hint_groups")' not in sr_src
        assert "query: {" not in sr_src, "semantic_router must never double-prefix 'query: '"

        tf_src = (root / "src" / "wikicrop_kg" / "canonicalize" / "trait_families.py").read_text(encoding="utf-8")
        assert "re.compile" not in tf_src
        assert "re.search" not in tf_src

        ga_src = (root / "src" / "wikicrop_kg" / "graph" / "global_analytics.py").read_text(encoding="utf-8")
        assert "422 trang WikiCrop" not in ga_src

    def test_singleton_embed_fn_and_no_double_prefix(self) -> None:
        seen_inputs: list[str] = []

        class _DummyTorch:
            pass

        class _FakeEmbedder(LocalTransformersEmbedder):
            def __init__(self) -> None:
                self.model_name = "intfloat/multilingual-e5-small"
                self.is_e5 = True
                self.dim = 4
                self._torch = _DummyTorch()

            def _encode(self, texts: list[str], *, batch_size: int = 64) -> list[list[float]]:
                del batch_size
                seen_inputs.extend(texts)
                return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

        emb = _FakeEmbedder()
        emb.embed_query("lúa ST25 bị đạo ôn")
        emb.embed_query("query: lúa ST25 bị đạo ôn")
        emb.embed_passages(["năng suất cao", "passage: năng suất cao"])
        assert seen_inputs == [
            "query: lúa ST25 bị đạo ôn",
            "query: lúa ST25 bị đạo ôn",
            "passage: năng suất cao",
            "passage: năng suất cao",
        ]

        def _dummy_fn(_text: str) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

        try:
            register_default_embed_fn(_dummy_fn)
            assert get_default_embed_fn() is _dummy_fn
        finally:
            clear_default_embed_fn()
        assert get_default_embed_fn() is None

    def test_route_query_v7_complementary_both_and_no_ood_veto(self) -> None:
        # Synthetic embedder mapped from actual config prototypes so `pest_damage` and
        # `pesticide_treatment` are strictly the top-2 intents inside the gray zone.
        cfg_path = pathlib.Path(__file__).resolve().parents[1] / "data" / "ontology" / "semantic_router_config.json"
        intents_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))["query_intents"]
        pest_protos = {str(p).strip().casefold() for p in intents_cfg["pest_damage"]}
        treat_protos = {str(p).strip().casefold() for p in intents_cfg["pesticide_treatment"]}

        def _gray_zone_embed(text: str) -> list[float]:
            t_cf = text.casefold()
            if t_cf == "lúa st25 bị đạo ôn":
                return [0.7071, 0.7071, 0.0, 0.0]
            if t_cf in pest_protos:
                return [0.835, 0.55, 0.0, 0.0]
            if t_cf in treat_protos:
                return [0.55, 0.835, 0.0, 0.0]
            return [0.0, 0.0, 1.0, 0.0]

        dec = route_query_v7(
            "lúa ST25 bị đạo ôn",
            embed_fn=_gray_zone_embed,
            tie_breaker=DeterministicTieBreaker(),
        )
        assert dec.used_dense is True
        assert dec.tie_choice == "BOTH"
        assert "pest_damage" in dec.all_intents
        assert "pesticide_treatment" in dec.all_intents

        class _RogueOODTieBreaker:
            def resolve_tie(self, *_args: object, **_kwargs: object) -> str:
                return "OOD"

        dec_safe = route_query_v7(
            "lúa ST25 bị đạo ôn",
            embed_fn=_gray_zone_embed,
            tie_breaker=_RogueOODTieBreaker(),  # type: ignore[arg-type]
        )
        assert dec_safe.tie_choice in ALLOWED_TIE_CHOICES
        assert dec_safe.tie_choice == "U"
        assert "OOD" not in dec_safe.all_intents
        assert "out_of_domain" not in dec_safe.all_intents
        assert "pest_damage" in dec_safe.all_intents
        assert "pesticide_treatment" in dec_safe.all_intents

