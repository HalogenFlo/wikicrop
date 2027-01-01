"""Pha 2 TDD (RED -> GREEN): Hợp đồng CON-04..CON-05 cho Unified Retrieval, Digit-Lock & Multi-Hop."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from wikicrop_kg.graph import global_analytics
from wikicrop_kg.graph.global_analytics import (
    GlobalAnalyticalIntent,
    execute_global_analytics_local,
)
from wikicrop_kg.graph.graphrag_query import _has_unmatched_cultivar_code
from wikicrop_kg.graph.multihop_engine import MultiHopPathEngine
from wikicrop_kg.retrieval.engine import UnifiedRetrievalEngine
from wikicrop_kg.web.answer_formatter import (
    format_web_answer,
    fuzzy_match_entity_in_query,
    humanize_relationship_line,
)
from wikicrop_kg.web.app import _should_run_location_inverse, create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SEMANTICS_PATH = _REPO_ROOT / "data" / "ontology" / "multihop_relation_semantics.json"
_GRAPHRAG_QUERY_PATH = _REPO_ROOT / "src" / "wikicrop_kg" / "graph" / "graphrag_query.py"

_CANONICAL_NHOMCAY_KEYS = frozenset({
    "nhomcay:cay_an_qua_nhiet_doi",
    "nhomcay:cay_ho_dau",
    "nhomcay:cay_cu",
    "nhomcay:ngu_coc",
    "nhomcay:rau_mau",
    "nhomcay:cay_thuc_an_chan_nuoi",
    "nhomcay:cay_dau_an",
    "nhomcay:cac_loai_ke",
    "nhomcay:cay_dau_khong_an_duoc",
    "nhomcay:cay_lay_soi",
    "nhomcay:cay_lay_duong",
    "nhomcay:cay_kich_thich",
    "nhomcay:cay_huong_lieu",
})


class _OfflineSLM:
    def is_available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {"enabled": False, "available": False}


class _EmptyDriver:
    class _Sess:
        def __enter__(self) -> _EmptyDriver._Sess:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def run(self, *_args: object, **_kwargs: object) -> Any:
            class _Res:
                def data(self) -> list[dict[str, Any]]:
                    return []

                def single(self) -> None:
                    return None

            return _Res()

    def session(self, **_kwargs: object) -> _EmptyDriver._Sess:
        return self._Sess()


class _FakeGraphIndex:
    def __init__(
        self,
        nodes: dict[str, dict[str, Any]],
        edges: list[dict[str, Any]],
        *,
        facts: list[dict[str, Any]] | None = None,
        relationships: list[dict[str, Any]] | None = None,
        entities: list[dict[str, Any]] | None = None,
        text_units: list[dict[str, Any]] | None = None,
    ) -> None:
        self.nodes = nodes
        self.edges = edges
        self.facts = facts or []
        self.relationships = relationships or []
        self.entities = entities or []
        self.text_units = text_units or []


# ---------------------------------------------------------------------------
# (1) Spaced cultivar codes & trademark symbols
# ---------------------------------------------------------------------------
def test_con04_spaced_cultivar_codes_and_trademark_symbols() -> None:
    entities = [
        {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": []},
        {"entity_key": "giongcay:lua_st24", "sub_label": "GiongCay", "ten": "Lúa ST24", "aliases": []},
        {"entity_key": "giongcay:lua_om5451", "sub_label": "GiongCay", "ten": "Lúa OM5451", "aliases": []},
        {"entity_key": "giongcay:lua_om18", "sub_label": "GiongCay", "ten": "Lúa OM18", "aliases": []},
        {
            "entity_key": "sanphamvattu:duponttm_prevathon_5sc",
            "sub_label": "SanPhamVatTu",
            "ten": "DuPontTM Prevathon® 5SC",
            "aliases": [],
        },
        {
            "entity_key": "sanphamvattu:syngentatm_actara_25wg",
            "sub_label": "SanPhamVatTu",
            "ten": "SyngentaTM Actara® 25WG",
            "aliases": [],
        },
    ]
    engine = UnifiedRetrievalEngine(entities=entities, use_dense=False)

    st_keys = {e["entity_key"] for e in engine.link_entities("st25 và st 24")}
    assert {"giongcay:lua_st25", "giongcay:lua_st24"} <= st_keys
    assert not _has_unmatched_cultivar_code("So sánh st25 và st 24", entities[:2])

    # Unseen structural twin
    om_keys = {e["entity_key"] for e in engine.link_entities("om 5451 và om 18")}
    assert {"giongcay:lua_om5451", "giongcay:lua_om18"} <= om_keys
    assert not _has_unmatched_cultivar_code("So sánh om 5451 và om 18", entities[2:4])

    # Trademark symbol stripping
    prev_keys = {e["entity_key"] for e in engine.link_entities("Dùng thuốc prevathon 5sc")}
    assert "sanphamvattu:duponttm_prevathon_5sc" in prev_keys

    act_keys = {e["entity_key"] for e in engine.link_entities("Phun thuốc actara 25wg")}
    assert "sanphamvattu:syngentatm_actara_25wg" in act_keys


# ---------------------------------------------------------------------------
# (2) 3-tier fuzzy matching (generic-prefix 2-word fix) & unaccented 'du du'
# ---------------------------------------------------------------------------
def test_con04_three_tier_fuzzy_and_unaccented_du_du() -> None:
    # 2-word generic-prefix entities previously hit dead `continue`
    m_var = fuzzy_match_entity_in_query(
        "giống jasmin cho năng suất cao",
        {"ten": "Giống Jasmine", "cach_goi": []},
    )
    assert m_var is not None and m_var[2] == "giống jasmine"

    m_dis = fuzzy_match_entity_in_query(
        "cách phòng bệnh grening trên cam",
        {"ten": "Bệnh greening", "cach_goi": []},
    )
    assert m_dis is not None and m_dis[2] == "bệnh greening"

    # Unseen structural twin for 2-word generic-prefix entity
    m_twin = fuzzy_match_entity_in_query(
        "kỹ thuật trồng cây macadama ở tây nguyên",
        {"ten": "Cây macadamia", "cach_goi": []},
    )
    assert m_twin is not None and m_twin[2] == "cây macadamia"

    # 3-word fuzzy match baseline
    m_3w = fuzzy_match_entity_in_query(
        "trồng bước da xanh thế nào",
        {"ten": "Bưởi da xanh", "cach_goi": []},
    )
    assert m_3w is not None and m_3w[2] == "bưởi da xanh"

    # Preserve unaccented 'du du' (papaya) & unseen twin in UnifiedRetrievalEngine
    entities = [
        {"entity_key": "caytrong:du_du", "sub_label": "CayTrong", "ten": "Đu đủ", "aliases": []},
        {
            "entity_key": "caytrong:thanh_long",
            "sub_label": "CayTrong",
            "ten": "Thanh long",
            "aliases": [],
        },
    ]
    units = [
        {
            "unit_id": "u:100:0000",
            "page_id": 100,
            "page_title": "Đu đủ",
            "clean_text": "Kỹ thuật trồng cây Đu đủ cần đất thịt nhẹ thoát nước tốt.",
        },
        {
            "unit_id": "u:101:0000",
            "page_id": 101,
            "page_title": "Thanh long",
            "clean_text": "Kỹ thuật trồng cây Thanh long cho trái quanh năm.",
        },
    ]
    facts = [
        {
            "fact_id": "f:du_du:1",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:du_du",
            "subject_name": "Đu đủ",
            "summary": "Trồng Đu đủ trên đất cao thoát nước tốt.",
            "evidence": [{"unit_id": "u:100:0000", "quote": "Đu đủ cần đất thịt nhẹ"}],
        },
        {
            "fact_id": "f:thanh_long:1",
            "fact_type": "BuocCanhTac",
            "subject_key": "caytrong:thanh_long",
            "subject_name": "Thanh long",
            "summary": "Trồng Thanh long trụ bê tông.",
            "evidence": [{"unit_id": "u:101:0000", "quote": "Thanh long cho trái quanh năm"}],
        },
    ]
    engine = UnifiedRetrievalEngine(entities=entities, facts=facts, text_units=units, use_dense=False)

    res_dd = engine.ask("ky thuat trong du du", raw_query="ky thuat trong du du")
    assert res_dd["refused"] is False
    assert "caytrong:du_du" in {e["entity_key"] for e in res_dd["linked_entities"]}

    res_tl = engine.ask("ky thuat trong thanh long", raw_query="ky thuat trong thanh long")
    assert res_tl["refused"] is False
    assert "caytrong:thanh_long" in {e["entity_key"] for e in res_tl["linked_entities"]}


# ---------------------------------------------------------------------------
# (3) 100% Digit-Lock invariant & _has_unmatched_cultivar_code
# ---------------------------------------------------------------------------
def test_con04_digit_lock_seeded_property_matrix_and_unmatched_cultivar_guard() -> None:
    anchor_entities = [
        {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": ["ST25"]},
        {
            "entity_key": "sanphamvattu:radiant_60ec",
            "sub_label": "SanPhamVatTu",
            "ten": "Radiant 60EC",
            "aliases": [],
        },
        {"entity_key": "giongcay:lac_l27", "sub_label": "GiongCay", "ten": "Lạc L27", "aliases": ["L27"]},
    ]
    rng = random.Random(712)
    prefixes = ("OM", "LD", "DT", "KM", "IR", "TL")
    seeded_pairs: list[tuple[str, str, str]] = [
        ("Giống lúa ST24", "Lúa ST25", "giongcay:lua_st25"),
        ("Thuốc Radiant 50EC", "Radiant 60EC", "sanphamvattu:radiant_60ec"),
        ("Giống lạc L29", "Lạc L27", "giongcay:lac_l27"),
    ]
    generated_entities: list[dict[str, Any]] = list(anchor_entities)
    for idx in range(18):
        pfx = prefixes[idx % len(prefixes)]
        n1 = rng.randint(10, 89)
        n2 = n1 + rng.choice([1, 2, 3, 5, 10])
        ek = f"giongcay:var_{pfx.lower()}_{n1}"
        ent_name = f"Giống {pfx}{n1}"
        generated_entities.append({
            "entity_key": ek,
            "sub_label": "GiongCay",
            "ten": ent_name,
            "aliases": [f"{pfx}{n1}"],
        })
        seeded_pairs.append((f"Đặc điểm giống {pfx}{n2}", ent_name, ek))

    engine = UnifiedRetrievalEngine(entities=generated_entities, use_dense=False)
    for q_text, target_name, target_key in seeded_pairs:
        assert fuzzy_match_entity_in_query(q_text, {"ten": target_name, "cach_goi": []}) is None
        linked_keys = {e["entity_key"] for e in engine.link_entities(q_text)}
        assert target_key not in linked_keys, f"Digit-Lock vi phạm: {q_text!r} -> {target_key}"

    matched_st25 = [
        {"entity_key": "giongcay:lua_st25", "label": "GiongCay", "ten": "Lúa ST25", "cach_goi": []}
    ]
    # Unmatched spaced cultivar codes MUST be blocked
    assert _has_unmatched_cultivar_code("Giống lúa ST 99 có năng suất bao nhiêu?", matched_st25) is True
    assert _has_unmatched_cultivar_code("Đặc điểm giống OM 9999 là gì?", matched_st25) is True

    # Fertilizer & metric tokens MUST NOT be falsely blocked
    safe_chem_q = "Bón K2SO4 và MgSO4, đo EC2 và khối lượng P1000 của Lúa ST25"
    assert _has_unmatched_cultivar_code(safe_chem_q, matched_st25) is False


# ---------------------------------------------------------------------------
# (4) 'cao' != CaO, Chlorpyrifos-methyl no location inverse, saubenh:ray prune
# ---------------------------------------------------------------------------
def test_con04_cao_guard_chemical_legality_and_umbrella_saubenh_pruning() -> None:
    entities = [
        {
            "entity_key": "hoatchatduongchat:cao",
            "sub_label": "HoatChatDuongChat",
            "ten": "CaO",
            "aliases": [],
        },
        {"entity_key": "giongcay:lua_st25", "sub_label": "GiongCay", "ten": "Lúa ST25", "aliases": ["ST25"]},
        {"entity_key": "diadanh:viet_nam", "sub_label": "DiaDanh", "ten": "Việt Nam", "aliases": []},
        {
            "entity_key": "saubenh:benh_lun_xoan_la",
            "sub_label": "SauBenh",
            "ten": "Bệnh lùn xoắn lá",
            "aliases": ["lùn xoắn lá"],
        },
        {"entity_key": "saubenh:ray", "sub_label": "SauBenh", "ten": "rầy", "aliases": []},
        {"entity_key": "saubenh:ray_nau", "sub_label": "SauBenh", "ten": "Rầy nâu", "aliases": []},
        {
            "entity_key": "saubenh:benh_kham_la_san",
            "sub_label": "SauBenh",
            "ten": "Bệnh khảm lá sắn",
            "aliases": [],
        },
        {"entity_key": "saubenh:bo", "sub_label": "SauBenh", "ten": "bọ", "aliases": []},
    ]
    rels = [
        {
            "src_key": "saubenh:benh_lun_xoan_la",
            "dst_key": "saubenh:ray_nau",
            "rel_type": "TRUYEN_BOI",
            "weight": 1.0,
        },
    ]
    engine = UnifiedRetrievalEngine(entities=entities, relationships=rels, use_dense=False)

    # Common word 'cao' in superlative yield/height query never links to CaO
    assert "hoatchatduongchat:cao" not in {
        e["entity_key"] for e in engine.link_entities("Giống lúa nào có năng suất cao nhất?")
    }
    assert "hoatchatduongchat:cao" not in {
        e["entity_key"] for e in engine.link_entities("Cây trồng nào có chiều cao cao nhất?")
    }
    # Explicit CaO chemical token still links
    assert "hoatchatduongchat:cao" in {
        e["entity_key"] for e in engine.link_entities("Hàm lượng CaO bón cải tạo đất phèn")
    }

    # Chemical legality query must NEVER trigger location inverse
    assert _should_run_location_inverse("Chlorpyrifos-methyl có bị cấm ở Việt Nam không?") is False
    assert _should_run_location_inverse("Endosulfan có bị cấm ở Việt Nam không?") is False

    # Umbrella SauBenh ('saubenh:ray' / 'saubenh:bo') pruned when specific disease anchored
    linked_lun = {e["entity_key"] for e in engine.link_entities("Bệnh lùn xoắn lá do rầy nào truyền?")}
    assert "saubenh:benh_lun_xoan_la" in linked_lun
    assert "saubenh:ray" not in linked_lun

    linked_kham = {e["entity_key"] for e in engine.link_entities("Bệnh khảm lá sắn do bọ nào truyền?")}
    assert "saubenh:benh_kham_la_san" in linked_kham
    assert "saubenh:bo" not in linked_kham


# ---------------------------------------------------------------------------
# (5) Scoped symptom reverse-lookup & active-ingredient edge preservation
# ---------------------------------------------------------------------------
def test_con04_scoped_symptom_reverse_lookup_and_active_edge_preservation() -> None:
    class _MockSymptomExplorer(Neo4jExplorer):
        def __init__(self) -> None:
            super().__init__(_EmptyDriver(), "test")

        def find_inverse_concept_entities(self, query: str, *, limit: int = 4) -> list[dict[str, Any]]:
            ql = query.lower()
            if "xì mủ" in ql:
                return [
                    {
                        "entity_key": "trieuchung:trai_bi_xi_mu",
                        "label": "TrieuChung",
                        "ten": "Trái bị xì mủ",
                    }
                ]
            if "nâu đen" in ql or "trơ cọng đọt" in ql:
                return [
                    {
                        "entity_key": "trieuchung:la_non_nau_den_rung",
                        "label": "TrieuChung",
                        "ten": "Lá non bị nâu đen và rụng chỉ còn trơ cọng đọt",
                    }
                ]
            if "đốm đen" in ql:
                return [
                    {
                        "entity_key": "trieuchung:qua_non_dom_den",
                        "label": "TrieuChung",
                        "ten": "Quả non bị đốm đen",
                    }
                ]
            return []

        def get_symptom_linked_entities(
            self,
            symptom_keys: list[str],
            *,
            crop_keys: list[str] | None = None,
            limit: int = 100,
        ) -> dict[str, Any] | None:
            if "trieuchung:trai_bi_xi_mu" in symptom_keys:
                return {
                    "symptoms": [
                        {"symptom_key": "trieuchung:trai_bi_xi_mu", "symptom_name": "Trái bị xì mủ"}
                    ],
                    "linked_pests": [
                        {
                            "entity_key": "saubenh:sau_duc_trai_buoi",
                            "entity_name": "Sâu đục trái bưởi",
                            "entity_label": "SauBenh",
                            "symptom_key": "trieuchung:trai_bi_xi_mu",
                            "symptom_name": "Trái bị xì mủ",
                            "host_crops": ["Bưởi"],
                        }
                    ],
                    "linked_plants": [],
                }
            if "trieuchung:la_non_nau_den_rung" in symptom_keys:
                sym_name = "Lá non bị nâu đen và rụng chỉ còn trơ cọng đọt"
                return {
                    "symptoms": [{"symptom_key": "trieuchung:la_non_nau_den_rung", "symptom_name": sym_name}],
                    "linked_pests": [
                        {
                            "entity_key": "saubenh:muoi_duc_la",
                            "entity_name": "Muỗi đục lá",
                            "entity_label": "SauBenh",
                            "symptom_key": "trieuchung:la_non_nau_den_rung",
                            "symptom_name": sym_name,
                            "host_crops": ["Bưởi"],
                        }
                    ],
                    "linked_plants": [],
                }
            if "trieuchung:qua_non_dom_den" in symptom_keys:
                return {
                    "symptoms": [
                        {"symptom_key": "trieuchung:qua_non_dom_den", "symptom_name": "Quả non bị đốm đen"}
                    ],
                    "linked_pests": [
                        {
                            "entity_key": "saubenh:benh_than_thu_xoai",
                            "entity_name": "Bệnh thán thư xoài",
                            "entity_label": "SauBenh",
                            "symptom_key": "trieuchung:qua_non_dom_den",
                            "symptom_name": "Quả non bị đốm đen",
                            "host_crops": ["Xoài"],
                        }
                    ],
                    "linked_plants": [],
                }
            return None

    def _run_case(
        query: str,
        entities: list[dict[str, Any]],
        rels: list[dict[str, Any]],
        facts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        mock_res = {
            "mode_used": "hybrid",
            "answer": " ".join(str(f.get("summary") or "") for f in facts),
            "refused": False,
            "citations": [{"source_id": "u:500:0000", "page_title": "Bưởi", "quote": "triệu chứng"}],
            "entities_used": [e["ten"] for e in entities],
            "communities_used": [],
            "context": {
                "mode_used": "hybrid",
                "entities": entities,
                "relationships": rels,
                "facts": facts,
                "text_units": [],
                "communities": [],
            },
        }

        class _MockEng:
            def answer(self, *_args: object, **_kwargs: object) -> dict[str, Any]:
                return mock_res

        app = create_app(
            engine=_MockEng(),
            explorer=_MockSymptomExplorer(),
            local_ai_backend=_OfflineSLM(),
        )
        resp = TestClient(app).post("/api/ask", json={"query": query, "mode": "hybrid", "top_k": 10})
        assert resp.status_code == 200
        return resp.json()

    # Case A: Pomelo gummosis -> Sâu đục trái bưởi -> Virtako 40WG / Rholam super 50WSG -> actives
    body_gummosis = _run_case(
        "Trái bưởi bị xì mủ là triệu chứng của sâu bệnh nào và dùng thuốc gì?",
        entities=[
            {
                "entity_key": "caytrong:buoi",
                "label": "CayTrong",
                "ten": "Bưởi",
                "cach_goi": [],
                "exact_match": True,
            },
            {
                "entity_key": "saubenh:sau_duc_trai_buoi",
                "label": "SauBenh",
                "ten": "Sâu đục trái bưởi",
                "cach_goi": [],
            },
            {
                "entity_key": "sanphamvattu:virtako_40wg",
                "label": "SanPhamVatTu",
                "ten": "Virtako 40WG",
                "cach_goi": [],
            },
            {
                "entity_key": "sanphamvattu:rholam_super_50wsg",
                "label": "SanPhamVatTu",
                "ten": "Rholam super 50WSG",
                "cach_goi": [],
            },
            {
                "entity_key": "hoatchatduongchat:chlorantraniliprole",
                "label": "HoatChatDuongChat",
                "ten": "Chlorantraniliprole",
                "cach_goi": [],
            },
        ],
        rels=[
            {
                "src_key": "sanphamvattu:virtako_40wg",
                "src_name": "Virtako 40WG",
                "src_labels": ["SanPhamVatTu"],
                "rel_type": "DAC_TRI_CHO",
                "dst_key": "saubenh:sau_duc_trai_buoi",
                "dst_name": "Sâu đục trái bưởi",
                "dst_labels": ["SauBenh"],
            },
            {
                "src_key": "sanphamvattu:virtako_40wg",
                "src_name": "Virtako 40WG",
                "src_labels": ["SanPhamVatTu"],
                "rel_type": "CHUA_HOAT_CHAT",
                "dst_key": "hoatchatduongchat:chlorantraniliprole",
                "dst_name": "Chlorantraniliprole",
                "dst_labels": ["HoatChatDuongChat"],
            },
            {
                "src_key": "sanphamvattu:rholam_super_50wsg",
                "src_name": "Rholam super 50WSG",
                "src_labels": ["SanPhamVatTu"],
                "rel_type": "DAC_TRI_CHO",
                "dst_key": "saubenh:sau_duc_trai_buoi",
                "dst_name": "Sâu đục trái bưởi",
                "dst_labels": ["SauBenh"],
            },
        ],
        facts=[
            {
                "fact_id": "f:pomelo:1",
                "fact_type": "HuongDanDacTri",
                "subject_key": "caytrong:buoi",
                "subject_name": "Bưởi",
                "target_pests": ["Sâu đục trái bưởi"],
                "materials": ["Virtako 40WG", "Rholam super 50WSG", "Chlorantraniliprole"],
                "summary": (
                    "Sâu đục trái bưởi gây xì mủ trái bưởi, "
                    "dùng Virtako 40WG hoặc Rholam super 50WSG."
                ),
            }
        ],
    )
    txt_gummosis = " ".join(body_gummosis["summary_paragraphs"])
    assert "Sâu đục trái bưởi" in txt_gummosis
    assert "Virtako 40WG" in txt_gummosis and "Rholam super 50WSG" in txt_gummosis

    # Case B: Leaf midge + Radiant 60EC + Bưởi -> NOT blocked by _already_claimed
    body_midge = _run_case(
        "Lá non bưởi bị nâu đen và rụng chỉ còn trơ cọng đọt thì dùng Radiant 60EC có đúng không?",
        entities=[
            {
                "entity_key": "caytrong:buoi",
                "label": "CayTrong",
                "ten": "Bưởi",
                "cach_goi": [],
                "exact_match": True,
            },
            {
                "entity_key": "sanphamvattu:radiant_60ec",
                "label": "SanPhamVatTu",
                "ten": "Radiant 60EC",
                "cach_goi": [],
                "exact_match": True,
            },
            {
                "entity_key": "hoatchatduongchat:spinetoram",
                "label": "HoatChatDuongChat",
                "ten": "Spinetoram",
                "cach_goi": [],
            },
        ],
        rels=[
            {
                "src_key": "sanphamvattu:radiant_60ec",
                "src_name": "Radiant 60EC",
                "src_labels": ["SanPhamVatTu"],
                "rel_type": "CHUA_HOAT_CHAT",
                "dst_key": "hoatchatduongchat:spinetoram",
                "dst_name": "Spinetoram",
                "dst_labels": ["HoatChatDuongChat"],
            },
        ],
        facts=[],
    )
    ent_keys_midge = {e["entity_key"] for e in body_midge["entities"]}
    midge_txt = " ".join(body_midge["summary_paragraphs"])
    assert "saubenh:muoi_duc_la" in ent_keys_midge or "Muỗi đục lá" in midge_txt
    assert any(
        r.get("rel_type") == "CHUA_HOAT_CHAT"
        and r.get("src_key") == "sanphamvattu:radiant_60ec"
        and r.get("dst_key") == "hoatchatduongchat:spinetoram"
        for r in body_midge["relationships"]
    )

    # Case C: Unseen crop/pest/product twin
    body_twin = _run_case(
        "Quả xoài non bị đốm đen thì phun Amistar Top 325SC chứa hoạt chất gì?",
        entities=[
            {
                "entity_key": "caytrong:xoai",
                "label": "CayTrong",
                "ten": "Xoài",
                "cach_goi": [],
                "exact_match": True,
            },
            {
                "entity_key": "sanphamvattu:amistar_top_325sc",
                "label": "SanPhamVatTu",
                "ten": "Amistar Top 325SC",
                "cach_goi": [],
                "exact_match": True,
            },
            {
                "entity_key": "hoatchatduongchat:azoxystrobin",
                "label": "HoatChatDuongChat",
                "ten": "Azoxystrobin",
                "cach_goi": [],
            },
        ],
        rels=[
            {
                "src_key": "sanphamvattu:amistar_top_325sc",
                "src_name": "Amistar Top 325SC",
                "src_labels": ["SanPhamVatTu"],
                "rel_type": "CHUA_HOAT_CHAT",
                "dst_key": "hoatchatduongchat:azoxystrobin",
                "dst_name": "Azoxystrobin",
                "dst_labels": ["HoatChatDuongChat"],
            },
        ],
        facts=[],
    )
    ent_keys_twin = {e["entity_key"] for e in body_twin["entities"]}
    twin_txt = " ".join(body_twin["summary_paragraphs"])
    assert "saubenh:benh_than_thu_xoai" in ent_keys_twin or "Bệnh thán thư xoài" in twin_txt
    assert any(
        r.get("rel_type") == "CHUA_HOAT_CHAT"
        and r.get("src_key") == "sanphamvattu:amistar_top_325sc"
        and r.get("dst_key") == "hoatchatduongchat:azoxystrobin"
        for r in body_twin["relationships"]
    )


# ---------------------------------------------------------------------------
# (6) Pre-synthesis 2-3 hop traversal (bridge_rows Cypher & MultiHopPathEngine)
# ---------------------------------------------------------------------------
def test_con05_multihop_bridge_cypher_contract_and_disease_vector_pesticide_paths() -> None:
    src_text = _GRAPHRAG_QUERY_PATH.read_text(encoding="utf-8")
    m_bridge = re.search(
        r'bridge_rows\s*=\s*sess\.run\(\s*"""(.*?)"""',
        src_text,
        flags=re.DOTALL,
    )
    assert m_bridge is not None, "Không tìm thấy truy vấn Cypher bridge_rows trong graphrag_query.py"
    bridge_cypher = m_bridge.group(1)

    for rel_name in ("DAC_TRI_CHO", "SU_DUNG_VAT_TU", "CO_KY_CHU_PHU"):
        assert rel_name in bridge_cypher, f"bridge_rows thiếu quan hệ {rel_name}"
    assert "COUNT { (b)--() } <= 35" not in bridge_cypher
    assert "COUNT { (b)--() } <= 20" not in bridge_cypher
    for blocked_lbl in ("'SauBenh'", "'SanPhamVatTu'", "'TrieuChung'"):
        assert blocked_lbl not in bridge_cypher, f"bridge_rows chặn nút trung gian {blocked_lbl}"
    assert "endNode(r2).crop_key" in bridge_cypher and "endNode(r2).variety_key" in bridge_cypher

    # Local MultiHopPathEngine 3-hop Disease -> Vector -> Pesticide/Active (high-degree hub > 35)
    nodes: dict[str, dict[str, Any]] = {
        "saubenh:benh_chun_dot_chuoi": {"ten": "Bệnh chùn đọt chuối", "labels": ["SauBenh"]},
        "saubenh:ray_mem": {"ten": "Rầy mềm", "labels": ["SauBenh"]},
        "hoatchatduongchat:buprofezin": {"ten": "Buprofezin", "labels": ["HoatChatDuongChat"]},
        "saubenh:benh_vang_la_gan_xanh": {"ten": "Bệnh vàng lá gân xanh", "labels": ["SauBenh"]},
        "saubenh:ray_chong_canh": {"ten": "Rầy chổng cánh", "labels": ["SauBenh"]},
        "hoatchatduongchat:dau_khoang": {"ten": "Dầu khoáng", "labels": ["HoatChatDuongChat"]},
        "saubenh:benh_xoan_la_khoai_tay": {"ten": "Bệnh xoăn lá khoai tây", "labels": ["SauBenh"]},
        "saubenh:bo_phan": {"ten": "Bọ phấn", "labels": ["SauBenh"]},
        "saubenh:rep": {"ten": "Rệp", "labels": ["SauBenh"]},
        "hoatchatduongchat:imidacloprid": {"ten": "Imidacloprid", "labels": ["HoatChatDuongChat"]},
        # Unseen structural twin
        "saubenh:benh_xoan_vang_la_ca_chua": {"ten": "Bệnh xoăn vàng lá cà chua", "labels": ["SauBenh"]},
        "hoatchatduongchat:acetamiprid": {"ten": "Acetamiprid", "labels": ["HoatChatDuongChat"]},
    }
    edges: list[dict[str, Any]] = [
        {"src": "saubenh:benh_chun_dot_chuoi", "dst": "saubenh:ray_mem", "rel": "TRUYEN_BOI", "props": {}},
        {"src": "hoatchatduongchat:buprofezin", "dst": "saubenh:ray_mem", "rel": "DAC_TRI_CHO", "props": {}},
        {
            "src": "saubenh:benh_vang_la_gan_xanh",
            "dst": "saubenh:ray_chong_canh",
            "rel": "TRUYEN_BOI",
            "props": {},
        },
        {
            "src": "hoatchatduongchat:dau_khoang",
            "dst": "saubenh:ray_chong_canh",
            "rel": "DAC_TRI_CHO",
            "props": {},
        },
        {
            "src": "saubenh:benh_xoan_la_khoai_tay",
            "dst": "saubenh:bo_phan",
            "rel": "TRUYEN_BOI",
            "props": {},
        },
        {
            "src": "saubenh:benh_xoan_la_khoai_tay",
            "dst": "saubenh:rep",
            "rel": "TRUYEN_BOI",
            "props": {},
        },
        {
            "src": "hoatchatduongchat:imidacloprid",
            "dst": "saubenh:bo_phan",
            "rel": "DAC_TRI_CHO",
            "props": {},
        },
        {"src": "hoatchatduongchat:imidacloprid", "dst": "saubenh:rep", "rel": "DAC_TRI_CHO", "props": {}},
        {
            "src": "saubenh:benh_xoan_vang_la_ca_chua",
            "dst": "saubenh:bo_phan",
            "rel": "TRUYEN_BOI",
            "props": {},
        },
        {
            "src": "hoatchatduongchat:acetamiprid",
            "dst": "saubenh:bo_phan",
            "rel": "DAC_TRI_CHO",
            "props": {},
        },
    ]
    # Add > 40 dummy edges on Rầy mềm to verify high-degree intermediates are NOT pruned
    for i in range(42):
        hk = f"caytrong:host_{i}"
        nodes[hk] = {"ten": f"Cây {i}", "labels": ["CayTrong"]}
        edges.append({"src": hk, "dst": "saubenh:ray_mem", "rel": "BI_HAI_BOI", "props": {}})

    mh = MultiHopPathEngine(_FakeGraphIndex(nodes, edges), semantics_path=_SEMANTICS_PATH)
    for dis_key, vec_key, chem_key in (
        ("saubenh:benh_chun_dot_chuoi", "saubenh:ray_mem", "hoatchatduongchat:buprofezin"),
        ("saubenh:benh_vang_la_gan_xanh", "saubenh:ray_chong_canh", "hoatchatduongchat:dau_khoang"),
        ("saubenh:benh_xoan_la_khoai_tay", "saubenh:bo_phan", "hoatchatduongchat:imidacloprid"),
        ("saubenh:benh_xoan_la_khoai_tay", "saubenh:rep", "hoatchatduongchat:imidacloprid"),
        ("saubenh:benh_xoan_vang_la_ca_chua", "saubenh:bo_phan", "hoatchatduongchat:acetamiprid"),
    ):
        res = mh.find_chain_paths(dis_key, targets=[chem_key], min_hops=2, max_hops=3)
        assert any(vec_key in p["nodes"] and chem_key in p["nodes"] for p in res["paths"]), (
            f"Thiếu chuỗi 2-3 hop {dis_key} -> {vec_key} -> {chem_key}"
        )


# ---------------------------------------------------------------------------
# (7) Incoming LAM_GOC_GHEP_CHO + KHANG intersection
# ---------------------------------------------------------------------------
def test_con05_incoming_graft_rootstock_and_khang_intersection() -> None:
    nodes = {
        "giongcay:cam_sanh": {"ten": "Cam Sành", "labels": ["GiongCay"]},
        "giongcay:volkameriana": {"ten": "Volkameriana", "labels": ["GiongCay"]},
        "caytrong:cam_ba_la": {"ten": "Cam ba lá", "labels": ["CayTrong"]},
        "caytrong:cam_chum": {"ten": "Cam chùm", "labels": ["CayTrong"]},
        "saubenh:benh_greening": {"ten": "Bệnh greening", "labels": ["SauBenh"]},
        # Unseen structural twin
        "giongcay:dua_hau_thanh_long": {"ten": "Dưa hấu Thành Long", "labels": ["GiongCay"]},
        "caytrong:bau_sao": {"ten": "Bầu sao", "labels": ["CayTrong"]},
        "caytrong:bi_do": {"ten": "Bí đỏ", "labels": ["CayTrong"]},
        "saubenh:benh_heo_ru_fusarium": {"ten": "Bệnh héo rũ Fusarium", "labels": ["SauBenh"]},
    }
    edges = [
        {"src": "giongcay:volkameriana", "dst": "giongcay:cam_sanh", "rel": "LAM_GOC_GHEP_CHO", "props": {}},
        {"src": "caytrong:cam_ba_la", "dst": "giongcay:cam_sanh", "rel": "LAM_GOC_GHEP_CHO", "props": {}},
        {"src": "caytrong:cam_chum", "dst": "giongcay:cam_sanh", "rel": "LAM_GOC_GHEP_CHO", "props": {}},
        {"src": "giongcay:volkameriana", "dst": "saubenh:benh_greening", "rel": "KHANG", "props": {}},
        {
            "src": "caytrong:bau_sao",
            "dst": "giongcay:dua_hau_thanh_long",
            "rel": "LAM_GOC_GHEP_CHO",
            "props": {},
        },
        {
            "src": "caytrong:bi_do",
            "dst": "giongcay:dua_hau_thanh_long",
            "rel": "LAM_GOC_GHEP_CHO",
            "props": {},
        },
        {"src": "caytrong:bau_sao", "dst": "saubenh:benh_heo_ru_fusarium", "rel": "KHANG", "props": {}},
    ]
    mh = MultiHopPathEngine(_FakeGraphIndex(nodes, edges), semantics_path=_SEMANTICS_PATH)

    inter_cam = mh.find_branch_intersection([
        {"anchor": "giongcay:cam_sanh", "depths": [1]},
        {"anchor": "saubenh:benh_greening", "depths": [1]},
    ])
    assert inter_cam["targets"] == ["giongcay:volkameriana"]

    inter_twin = mh.find_branch_intersection([
        {"anchor": "giongcay:dua_hau_thanh_long", "depths": [1]},
        {"anchor": "saubenh:benh_heo_ru_fusarium", "depths": [1]},
    ])
    assert inter_twin["targets"] == ["caytrong:bau_sao"]

    fmt = format_web_answer(
        "Cam Sành ghép trên gốc ghép nào và gốc nào kháng bệnh greening?",
        "",
        entities=[
            {"entity_key": "giongcay:cam_sanh", "label": "GiongCay", "ten": "Cam Sành", "cach_goi": []},
            {
                "entity_key": "saubenh:benh_greening",
                "label": "SauBenh",
                "ten": "Bệnh greening",
                "cach_goi": [],
            },
        ],
        relationships=[
            {
                "src_key": "giongcay:volkameriana",
                "src_name": "Volkameriana",
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": "giongcay:cam_sanh",
                "dst_name": "Cam Sành",
            },
            {
                "src_key": "caytrong:cam_ba_la",
                "src_name": "Cam ba lá",
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": "giongcay:cam_sanh",
                "dst_name": "Cam Sành",
            },
            {
                "src_key": "caytrong:cam_chum",
                "src_name": "Cam chùm",
                "rel_type": "LAM_GOC_GHEP_CHO",
                "dst_key": "giongcay:cam_sanh",
                "dst_name": "Cam Sành",
            },
            {
                "src_key": "giongcay:volkameriana",
                "src_name": "Volkameriana",
                "rel_type": "KHANG",
                "dst_key": "saubenh:benh_greening",
                "dst_name": "Bệnh greening",
            },
        ],
    )
    joined = " ".join(fmt["summary_paragraphs"])
    for rootstock in ("Volkameriana", "Cam ba lá", "Cam chùm"):
        assert rootstock in joined


# ---------------------------------------------------------------------------
# (8) Correct Vietnamese relation directionality & no raw slugs
# ---------------------------------------------------------------------------
def test_con05_vietnamese_relation_directionality_and_multihop_rendering() -> None:
    semantics = json.loads(_SEMANTICS_PATH.read_text(encoding="utf-8"))
    truyen = semantics["relations"]["TRUYEN_BOI"]
    assert truyen["forward_vi"] != "{src} truyền bệnh cho {dst}"
    assert "truyền" in truyen["forward_vi"].lower()
    assert "môi giới" in truyen["reverse_vi"].lower()

    chan_gio = semantics["relations"]["HO_TRO_CHAN_GIO"]
    assert "chắn gió" in chan_gio["forward_vi"].lower()
    assert "nhờ" in chan_gio["reverse_vi"].lower() or "được chắn gió" in chan_gio["reverse_vi"].lower()

    # MultiHopPathEngine reads 'props' (not only 'properties') and avoids raw slugs
    nodes = {
        "saubenh:benh_vang_la_gan_xanh": {"ten": "Bệnh vàng lá gân xanh", "labels": ["SauBenh"]},
        "saubenh:ray_chong_canh": {"ten": "Rầy chổng cánh", "labels": ["SauBenh"]},
        "hoatchatduongchat:dau_khoang": {"ten": "Dầu khoáng", "labels": ["HoatChatDuongChat"]},
    }
    edges = [
        {
            "src_key": "saubenh:benh_vang_la_gan_xanh",
            "dst_key": "saubenh:ray_chong_canh",
            "rel_type": "TRUYEN_BOI",
            "props": {"quote": "Rầy chổng cánh truyền bệnh vàng lá gân xanh", "unit_id": "u:9:0001"},
        },
        {
            "src_key": "hoatchatduongchat:dau_khoang",
            "dst_key": "saubenh:ray_chong_canh",
            "rel_type": "DAC_TRI_CHO",
            "props": {"quote": "Dầu khoáng trừ rầy chổng cánh", "unit_id": "u:9:0002"},
        },
    ]
    mh = MultiHopPathEngine(_FakeGraphIndex(nodes, edges), semantics_path=_SEMANTICS_PATH)
    res = mh.find_chain_paths(
        "saubenh:benh_vang_la_gan_xanh",
        targets=["hoatchatduongchat:dau_khoang"],
        min_hops=2,
    )
    assert res["paths"]
    assert res["paths"][0]["edges"][0]["properties"].get("unit_id") == "u:9:0001"

    rendered = mh.render_multihop_proof_chains(res["paths"])
    claims_txt = " ".join(c["text_vi"] for c in rendered[0]["claims"])
    assert "Bệnh vàng lá gân xanh" in claims_txt
    assert "Rầy chổng cánh" in claims_txt
    assert "Dầu khoáng" in claims_txt
    for raw_slug in ("saubenh:", "hoatchatduongchat:", "giongcay:", "caytrong:"):
        assert raw_slug not in claims_txt

    # answer_formatter: TRUYEN_BOI direction
    line_tb = humanize_relationship_line({
        "rel_type": "TRUYEN_BOI",
        "src_key": "saubenh:benh_vang_la_gan_xanh",
        "src_name": "Bệnh vàng lá gân xanh",
        "src_label": "SauBenh",
        "dst_key": "saubenh:ray_chong_canh",
        "dst_name": "Rầy chổng cánh",
        "dst_label": "SauBenh",
    })
    assert "Bệnh vàng lá gân xanh truyền bệnh cho Rầy chổng cánh" not in line_tb
    assert "Rầy chổng cánh" in line_tb and "Bệnh vàng lá gân xanh" in line_tb

    # answer_formatter: HO_TRO_CHAN_GIO for Chôm chôm & unseen twin Hồ tiêu
    fmt_cc = format_web_answer(
        "Cây nào hỗ trợ chắn gió cho Chôm chôm?",
        "",
        entities=[
            {"entity_key": "caytrong:chom_chom", "label": "CayTrong", "ten": "Chôm chôm", "cach_goi": []}
        ],
        relationships=[
            {
                "src_key": "caytrong:bach_dan",
                "src_name": "Bạch đàn",
                "rel_type": "HO_TRO_CHAN_GIO",
                "dst_key": "caytrong:chom_chom",
                "dst_name": "Chôm chôm",
            },
            {
                "src_key": "caytrong:cay_keo_dau",
                "src_name": "Keo đậu",
                "rel_type": "HO_TRO_CHAN_GIO",
                "dst_key": "caytrong:chom_chom",
                "dst_name": "Chôm chôm",
            },
        ],
    )
    txt_cc = " ".join(fmt_cc["summary_paragraphs"])
    assert "Chôm chôm có quan hệ hỗ trợ chắn gió cho" not in txt_cc
    assert any(p in txt_cc for p in ("được chắn gió nhờ", "hỗ trợ chắn gió cho Chôm chôm"))
    assert "Bạch đàn" in txt_cc and "Keo đậu" in txt_cc

    fmt_ht = format_web_answer(
        "Cây nào hỗ trợ chắn gió cho Hồ tiêu?",
        "",
        entities=[
            {"entity_key": "caytrong:ho_tieu", "label": "CayTrong", "ten": "Hồ tiêu", "cach_goi": []}
        ],
        relationships=[
            {
                "src_key": "caytrong:phi_lao",
                "src_name": "Phi lao",
                "rel_type": "HO_TRO_CHAN_GIO",
                "dst_key": "caytrong:ho_tieu",
                "dst_name": "Hồ tiêu",
            },
        ],
    )
    txt_ht = " ".join(fmt_ht["summary_paragraphs"])
    assert "Hồ tiêu có quan hệ hỗ trợ chắn gió cho" not in txt_ht
    assert "Phi lao" in txt_ht


# ---------------------------------------------------------------------------
# (9) 2-hop common ancestor pedigree (Lạc L27 & L29 -> L18 -> Tập đoàn / Số 7)
# ---------------------------------------------------------------------------
def test_con05_two_hop_common_ancestor_pedigree() -> None:
    nodes = {
        "giongcay:lac_l27": {"ten": "Lạc L27", "labels": ["GiongCay"]},
        "giongcay:lac_l29": {"ten": "Lạc L29", "labels": ["GiongCay"]},
        "giongcay:lac_l18": {"ten": "Lạc L18", "labels": ["GiongCay"]},
        "tainguyengen:tap_doan_lac_nhap_noi": {"ten": "Tập đoàn lạc nhập nội", "labels": ["TaiNguyenGen"]},
        "giongcay:dong_lac_so_7": {"ten": "Dòng lạc Số 7", "labels": ["GiongCay"]},
        "diadanh:viet_nam": {"ten": "Việt Nam", "labels": ["DiaDanh"]},
        "tacgiadonvi:vien_cltp": {"ten": "Viện Cây lương thực và Cây thực phẩm", "labels": ["TacGiaDonVi"]},
        # Unseen structural twin
        "giongcay:ngo_lvn10": {"ten": "Ngô LVN10", "labels": ["GiongCay"]},
        "giongcay:ngo_lvn99": {"ten": "Ngô LVN99", "labels": ["GiongCay"]},
        "giongcay:dong_thuan_df1": {"ten": "Dòng thuần DF1", "labels": ["GiongCay"]},
        "tainguyengen:tap_doan_ngo_cimmyt": {"ten": "Tập đoàn ngô CIMMYT", "labels": ["TaiNguyenGen"]},
    }
    edges = [
        {"src": "giongcay:lac_l27", "dst": "giongcay:lac_l18", "rel": "CO_NGUON_GOC_TU", "props": {}},
        {"src": "giongcay:lac_l29", "dst": "giongcay:lac_l18", "rel": "CO_NGUON_GOC_TU", "props": {}},
        {
            "src": "giongcay:lac_l18",
            "dst": "tainguyengen:tap_doan_lac_nhap_noi",
            "rel": "CO_NGUON_GOC_TU",
            "props": {},
        },
        {"src": "giongcay:lac_l18", "dst": "giongcay:dong_lac_so_7", "rel": "CO_NGUON_GOC_TU", "props": {}},
        {"src": "giongcay:lac_l18", "dst": "diadanh:viet_nam", "rel": "CO_XUAT_XU_TU", "props": {}},
        {
            "src": "giongcay:lac_l18",
            "dst": "tacgiadonvi:vien_cltp",
            "rel": "DUOC_CHON_TAO_BOI",
            "props": {},
        },
        {
            "src": "giongcay:ngo_lvn10",
            "dst": "giongcay:dong_thuan_df1",
            "rel": "CO_NGUON_GOC_TU",
            "props": {},
        },
        {
            "src": "giongcay:ngo_lvn99",
            "dst": "giongcay:dong_thuan_df1",
            "rel": "CO_NGUON_GOC_TU",
            "props": {},
        },
        {
            "src": "giongcay:dong_thuan_df1",
            "dst": "tainguyengen:tap_doan_ngo_cimmyt",
            "rel": "CO_NGUON_GOC_TU",
            "props": {},
        },
    ]
    mh = MultiHopPathEngine(_FakeGraphIndex(nodes, edges), semantics_path=_SEMANTICS_PATH)
    inter = mh.find_branch_intersection([
        {"anchor": "giongcay:lac_l27", "depths": [1, 2]},
        {"anchor": "giongcay:lac_l29", "depths": [1, 2]},
    ])
    targets = set(inter["targets"])
    assert "giongcay:lac_l18" in targets
    assert {"tainguyengen:tap_doan_lac_nhap_noi", "giongcay:dong_lac_so_7"} <= targets

    pedigree_meta = mh.find_chain_paths(
        "giongcay:lac_l27",
        targets=["tacgiadonvi:vien_cltp", "diadanh:viet_nam"],
        min_hops=2,
        max_hops=2,
    )
    assert any("giongcay:lac_l18" in p["nodes"] for p in pedigree_meta["paths"])

    inter_twin = mh.find_branch_intersection([
        {"anchor": "giongcay:ngo_lvn10", "depths": [1, 2]},
        {"anchor": "giongcay:ngo_lvn99", "depths": [1, 2]},
    ])
    assert {"giongcay:dong_thuan_df1", "tainguyengen:tap_doan_ngo_cimmyt"} <= set(inter_twin["targets"])


# ---------------------------------------------------------------------------
# (10) Pairwise subgraph scoping on multi-crop relation query (<35 nodes)
# ---------------------------------------------------------------------------
def test_con05_pairwise_subgraph_scoping_under_35_nodes() -> None:
    entities: list[dict[str, Any]] = [
        {
            "entity_key": "caytrong:cam",
            "label": "CayTrong",
            "ten": "Cam",
            "cach_goi": [],
            "exact_match": True,
        },
        {
            "entity_key": "caytrong:buoi",
            "label": "CayTrong",
            "ten": "Bưởi",
            "cach_goi": [],
            "exact_match": True,
        },
        {
            "entity_key": "saubenh:benh_vang_la_gan_xanh",
            "label": "SauBenh",
            "ten": "Bệnh vàng lá gân xanh",
            "cach_goi": [],
        },
    ]
    rels: list[dict[str, Any]] = [
        {
            "src_key": "caytrong:cam",
            "src_name": "Cam",
            "src_labels": ["CayTrong"],
            "rel_type": "BI_HAI_BOI",
            "dst_key": "saubenh:benh_vang_la_gan_xanh",
            "dst_name": "Bệnh vàng lá gân xanh",
            "dst_labels": ["SauBenh"],
        },
        {
            "src_key": "caytrong:buoi",
            "src_name": "Bưởi",
            "src_labels": ["CayTrong"],
            "rel_type": "BI_HAI_BOI",
            "dst_key": "saubenh:benh_vang_la_gan_xanh",
            "dst_name": "Bệnh vàng lá gân xanh",
            "dst_labels": ["SauBenh"],
        },
    ]
    # Add 50 hub bloat nodes (25 varieties/traits on Cam + 25 on Bưởi)
    for idx in range(25):
        vk_c = f"giongcay:cam_var_{idx}"
        vk_b = f"giongcay:buoi_var_{idx}"
        entities.append({"entity_key": vk_c, "label": "GiongCay", "ten": f"Cam V{idx}", "cach_goi": []})
        entities.append({"entity_key": vk_b, "label": "GiongCay", "ten": f"Bưởi V{idx}", "cach_goi": []})
        rels.append({
            "src_key": "caytrong:cam",
            "src_name": "Cam",
            "src_labels": ["CayTrong"],
            "rel_type": "BAO_GOM",
            "dst_key": vk_c,
            "dst_name": f"Cam V{idx}",
            "dst_labels": ["GiongCay"],
        })
        rels.append({
            "src_key": "caytrong:buoi",
            "src_name": "Bưởi",
            "src_labels": ["CayTrong"],
            "rel_type": "BAO_GOM",
            "dst_key": vk_b,
            "dst_name": f"Bưởi V{idx}",
            "dst_labels": ["GiongCay"],
        })

    # 1) UnifiedRetrievalEngine UI subgraph cap (< 35 nodes)
    eng = UnifiedRetrievalEngine(entities=entities, relationships=rels, use_dense=False)
    ret_eng = eng.ask("Cam và Bưởi có bệnh hại chung nào?", top_k=10)
    assert len(ret_eng["graph"]["nodes"]) < 35

    # 2) App comparison endpoint pairwise scoping (< 35 nodes)
    mock_res = {
        "mode_used": "hybrid",
        "answer": "Cam và Bưởi đều bị hại bởi Bệnh vàng lá gân xanh.",
        "refused": False,
        "citations": [{"source_id": "u:1:0000", "page_title": "Cam", "quote": "Bệnh vàng lá gân xanh"}],
        "entities_used": ["Cam", "Bưởi"],
        "communities_used": [],
        "context": {
            "mode_used": "hybrid",
            "entities": entities,
            "relationships": rels,
            "facts": [
                {
                    "fact_id": "f:cmp:1",
                    "fact_type": "QuanSatTinhTrang",
                    "subject_key": "caytrong:cam",
                    "subject_name": "Cam",
                    "trait_name": "Sâu bệnh",
                    "raw_value": "Bệnh vàng lá gân xanh",
                }
            ],
            "text_units": [],
            "communities": [],
        },
    }

    class _MockEng:
        def answer(self, *_args: object, **_kwargs: object) -> dict[str, Any]:
            return mock_res

    app = create_app(
        engine=_MockEng(),
        explorer=Neo4jExplorer(_EmptyDriver(), "test"),
        local_ai_backend=_OfflineSLM(),
    )
    resp = TestClient(app).post(
        "/api/ask",
        json={"query": "Cam và Bưởi có quan hệ hay bệnh chung nào?", "mode": "hybrid"},
    )
    assert resp.status_code == 200
    body = resp.json()
    rel_nodes = {r["src_key"] for r in body["relationships"]} | {
        r["dst_key"] for r in body["relationships"]
    }
    assert len(body["entities"]) < 35
    assert len(rel_nodes) < 35
    assert {"caytrong:cam", "caytrong:buoi"} <= {e["entity_key"] for e in body["entities"]}


# ---------------------------------------------------------------------------
# (11) BAO_GOM*1..3, 4 valid NhomCay keys, 2-level Chuối -> 5 -> 30 grouping
# ---------------------------------------------------------------------------
def test_con05_bao_gom_1_3_nhomcay_keys_and_two_level_chuoi_hierarchy() -> None:
    # 1) All NhomCay keys in global_analytics._CROP_GROUP_HINTS must be valid KG keys
    hint_keys = {gk for gk, _phrase in global_analytics._CROP_GROUP_HINTS}
    invalid_keys = hint_keys - _CANONICAL_NHOMCAY_KEYS
    assert not invalid_keys, f"_CROP_GROUP_HINTS có khóa NhomCay sai: {sorted(invalid_keys)}"

    # 2) BAO_GOM*1..3 3-hop support in execute_global_analytics_local
    entities: list[dict[str, Any]] = [
        {"entity_key": "nhomcay:cay_an_qua_nhiet_doi", "sub_label": "NhomCay", "ten": "Cây ăn quả nhiệt đới"},
        {"entity_key": "caytrong:chuoi", "sub_label": "CayTrong", "ten": "Chuối"},
    ]
    rels: list[dict[str, Any]] = [
        {
            "src_key": "nhomcay:cay_an_qua_nhiet_doi",
            "src_label": "NhomCay",
            "rel_type": "BAO_GOM",
            "dst_key": "caytrong:chuoi",
            "dst_label": "CayTrong",
        }
    ]
    subgroups_spec: list[dict[str, Any]] = []
    for sg_idx in range(1, 6):
        sg_key = f"phannhomgiong:chuoi_nhom_{sg_idx}"
        sg_name = f"Nhóm chuối {sg_idx}"
        entities.append({"entity_key": sg_key, "sub_label": "PhanNhomGiong", "ten": sg_name})
        rels.append({
            "src_key": "caytrong:chuoi",
            "src_label": "CayTrong",
            "rel_type": "BAO_GOM",
            "dst_key": sg_key,
            "dst_label": "PhanNhomGiong",
        })
        sg_vars: list[str] = []
        for v_idx in range(1, 7):
            num = (sg_idx - 1) * 6 + v_idx
            vk = f"giongcay:chuoi_{num:02d}"
            vn = f"Chuối giống {num:02d}"
            sg_vars.append(vn)
            entities.append({"entity_key": vk, "sub_label": "GiongCay", "ten": vn})
            rels.append({
                "src_key": sg_key,
                "src_label": "PhanNhomGiong",
                "rel_type": "BAO_GOM",
                "dst_key": vk,
                "dst_label": "GiongCay",
            })
        subgroups_spec.append({"name": sg_name, "count": 6, "varieties": sg_vars})

    idx_3hop = _FakeGraphIndex({}, [], entities=entities, relationships=rels)
    ga_overview = execute_global_analytics_local(
        idx_3hop,
        GlobalAnalyticalIntent(kind="crop_groups_overview"),
        "Các nhóm cây trồng chính",
    )
    assert ga_overview is not None
    assert "30 lượt giống" in " ".join(ga_overview["summary_paragraphs"])

    ga_cv = execute_global_analytics_local(
        idx_3hop,
        GlobalAnalyticalIntent(
            kind="crop_variety_ranking",
            crop_group_hint="nhomcay:cay_an_qua_nhiet_doi",
        ),
        "Cây ăn quả nào có nhiều giống nhất?",
    )
    assert ga_cv is not None and ga_cv["ranked_items"][0]["count"] == 30

    # 3) 2-level hierarchy grouping (Chuối -> 5 PhanNhomGiong -> 30 GiongCay)
    all_v_names = [vn for sg in subgroups_spec for vn in sg["varieties"]]

    class _ChuoiMockDriver:
        class _Sess:
            def __enter__(self) -> _ChuoiMockDriver._Sess:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def run(self, cypher: str, **_kwargs: object) -> Any:
                class _Res:
                    def __init__(self, rows: list[dict[str, Any]]) -> None:
                        self._rows = rows

                    def data(self) -> list[dict[str, Any]]:
                        return self._rows

                    def single(self) -> dict[str, Any] | None:
                        return self._rows[0] if self._rows else None

                if "total_varieties" in cypher:
                    return _Res([{
                        "crop_key": "caytrong:chuoi",
                        "crop_name": "Chuối",
                        "total_varieties": 30,
                        "all_sample_names": all_v_names,
                    }])
                if "PhanNhomGiong" in cypher:
                    return _Res([
                        {"name": sg["name"], "cnt": sg["count"], "varieties": sg["varieties"]}
                        for sg in subgroups_spec
                    ])
                if "count(DISTINCT v) AS cnt" in cypher:
                    return _Res([{"cnt": 0}])
                if "obs_cnt" in cypher:
                    return _Res([])
                return _Res([])

        def session(self, **_kwargs: object) -> _ChuoiMockDriver._Sess:
            return self._Sess()

    explorer = Neo4jExplorer(_ChuoiMockDriver(), "test")
    overview = explorer.get_crop_varieties_overview("caytrong:chuoi")
    assert overview is not None
    assert overview["total_varieties"] == 30
    assert len(overview["subgroups"]) == 5
    assert sum(len(sg.get("varieties") or []) for sg in overview["subgroups"]) == 30

    fmt_chuoi = format_web_answer(
        "Liệt kê các giống chuối theo phân nhóm",
        "",
        crop_varieties_overview=overview,
    )
    joined_chuoi = " ".join(fmt_chuoi["summary_paragraphs"])
    for sg in subgroups_spec:
        assert sg["name"] in joined_chuoi
        for vn in sg["varieties"]:
            assert vn in joined_chuoi
