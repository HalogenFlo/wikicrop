"""Pha 1 TDD (RED -> GREEN): Hợp đồng CON-01..CON-03 về vệ sinh KG, đơn vị, trait_family, OCR và schema."""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any, Self

from wikicrop_kg.canonicalize.trait_families import assign_trait_family
from wikicrop_kg.extract.schemas import EvidenceRef
from wikicrop_kg.extract.schemas_v60 import (
    BlockExtractionV60,
    ChunkCoverageV60,
    ExtractedDirectRelationV60,
    ExtractedEntityV60,
    validate_block_extraction_v60,
)
from wikicrop_kg.graph.neo4j_loader_v60 import (
    build_neo4j_load_plan_v60,
    load_v60_index_to_neo4j,
)
from wikicrop_kg.ingest import block_builder
from wikicrop_kg.ingest.sql_mcr_reader import RawWikiPage, WikiCorpus
from wikicrop_kg.ingest.table_grid_normalizer import NormalizedTableResult, TableBatch
from wikicrop_kg.verify.unit_norm_v60 import (
    normalize_observation_unit_v60,
    scrub_ocr_angle_and_punct,
    scrub_ocr_temp_label,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_INDEX_DIR = _REPO_ROOT / "data" / "graphrag_index_v60"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


# ---------------------------------------------------------------------------
# CON-01: Quarantine, Variety Dedup, Stub Isolation & Unit Anomaly Exclusion
# ---------------------------------------------------------------------------
def test_con01_quarantined_pages_have_all_units_excluded_and_no_dedicated_link() -> None:
    units = _read_jsonl(_INDEX_DIR / "text_units.jsonl")
    entities = _read_jsonl(_INDEX_DIR / "entities.jsonl")
    quarantined_pids = {245, 331, 382}

    bad_units = [
        u["unit_id"]
        for u in units
        if u.get("page_id") in quarantined_pids
        and (not u.get("source_quarantined") or not u.get("exclude_from_retrieval"))
    ]
    assert not bad_units, f"Các chunk thuộc trang cách ly vẫn chưa bị khóa: {bad_units[:10]}"

    bad_ents = [
        e["entity_key"]
        for e in entities
        if e.get("dedicated_page_id") in quarantined_pids
    ]
    assert not bad_ents, f"Thực thể vẫn trỏ dedicated_page_id vào trang cách ly: {bad_ents}"


def test_con01_duplicate_variety_pages_284_733_merged_cleanly() -> None:
    entities = _read_jsonl(_INDEX_DIR / "entities.jsonl")
    agpps_varieties: list[dict[str, Any]] = []
    for ent in entities:
        sub_lbl = str(ent.get("sub_label") or ent.get("label") or "")
        if sub_lbl != "GiongCay":
            continue
        names = [
            str(ent.get("ten") or ""),
            *[str(a) for a in (ent.get("aliases") or [])],
            *[str(c) for c in (ent.get("cach_goi") or [])],
        ]
        normed = [_norm_alnum(n) for n in names if n]
        if any("agpps103" in n or "lt103" in n for n in normed):
            agpps_varieties.append(ent)

    assert len(agpps_varieties) == 1, (
        "Giống lúa AGPPS103 / AGPPS 103 (LT103) (trang 284 vs 733) chưa được hợp nhất thành 1 GiongCay: "
        f"{[e.get('entity_key') for e in agpps_varieties]}"
    )

    dedicated_284_733 = [
        e["entity_key"]
        for e in entities
        if e.get("dedicated_page_id") in {284, 733}
    ]
    assert len(dedicated_284_733) <= 1, (
        f"Nhiều thực thể cùng giữ dedicated_page_id trong {{284, 733}}: {dedicated_284_733}"
    )


def test_con01_placeholder_stub_units_are_excluded_from_retrieval() -> None:
    units = _read_jsonl(_INDEX_DIR / "text_units.jsonl")
    active_stubs = []
    for u in units:
        if u.get("exclude_from_retrieval"):
            continue
        txt = (u.get("clean_text") or "").strip().lower()
        if txt in {
            "chưa xác định, cần bổ sung nguồn.",
            "chưa xác định, cần bổ sung nguồn",
            "không có thông tin.",
            "không có thông tin",
        } or (len(txt) <= 80 and "chưa xác định, cần bổ sung nguồn" in txt):
            active_stubs.append(u["unit_id"])
    assert not active_stubs, f"Còn {len(active_stubs)} stub chunk đang active: {active_stubs[:10]}"


def test_con01_active_facts_do_not_rest_solely_on_excluded_units() -> None:
    units = _read_jsonl(_INDEX_DIR / "text_units.jsonl")
    excl_uids = {
        str(u["unit_id"])
        for u in units
        if u.get("exclude_from_retrieval") or u.get("source_quarantined")
    }
    facts = _read_jsonl(_INDEX_DIR / "facts.jsonl")
    leaked = []
    for f in facts:
        if f.get("exclude_from_retrieval") or f.get("source_quarantined"):
            continue
        ev_uids = [str(f.get("unit_id") or "")] + [
            str(ev.get("unit_id") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)
        ]
        ev_uids = [x for x in ev_uids if x]
        if ev_uids and all(uid in excl_uids for uid in ev_uids):
            leaked.append(f.get("fact_id"))
    assert not leaked, f"Còn {len(leaked)} fact chỉ dựa vào chunk bị loại trừ: {leaked[:10]}"

    active_unit_anomaly_quant = [
        f.get("fact_id")
        for f in facts
        if f.get("unit_anomaly")
        and not f.get("exclude_from_retrieval")
        and (f.get("canonical_value_min") is not None or f.get("canonical_value_max") is not None)
    ]
    assert not active_unit_anomaly_quant, (
        "Còn fact unit_anomaly=True chưa bị loại khỏi ứng viên truy vấn định lượng: "
        f"{active_unit_anomaly_quant[:10]}"
    )


# ---------------------------------------------------------------------------
# CON-02: Unit Canonicalization (Salinity 10x / OCR ‰ / Relative Deltas) & Trait Family
# ---------------------------------------------------------------------------
def test_con02_salinity_percent_conversion_and_ocr_permille_property_matrix() -> None:
    # Real percent salinity (<= 1.2% or explicit g/lít gloss) MUST multiply by 10 -> ‰
    pomelo = normalize_observation_unit_v60({
        "attribute_canonical": "Độ mặn nước tưới tối đa",
        "raw_value": "không quá 0,2% (2g/lít nước)",
        "unit_raw": "%",
        "gia_tri_min": None,
        "gia_tri_max": 0.2,
    })
    assert pomelo["canonical_unit"] == "‰"
    assert pomelo["canonical_value_max"] == 2.0

    cotton = normalize_observation_unit_v60({
        "attribute_canonical": "Độ mặn đất tối đa",
        "raw_value": "dưới 0,4%",
        "unit_raw": "%",
        "gia_tri_min": None,
        "gia_tri_max": 0.4,
    })
    assert cotton["canonical_unit"] == "‰"
    assert cotton["canonical_value_max"] == 4.0

    glit_gloss = normalize_observation_unit_v60({
        "attribute_canonical": "Độ mặn tối đa",
        "raw_value": "1,5% (15 g/lít)",
        "unit_raw": "%",
        "gia_tri_min": None,
        "gia_tri_max": 1.5,
    })
    assert glit_gloss["canonical_unit"] == "‰"
    assert glit_gloss["canonical_value_max"] == 15.0

    # OCR permille misprint (e.g. rice 3-4% meaning 3-4‰) MUST NOT become 30-40‰
    rice_ocr = normalize_observation_unit_v60({
        "attribute_canonical": "Khả năng chịu mặn",
        "raw_value": "khá (3-4%)",
        "unit_raw": "%",
        "gia_tri_min": 3.0,
        "gia_tri_max": 4.0,
    })
    assert rice_ocr["canonical_unit"] == "‰"
    assert (rice_ocr["canonical_value_min"], rice_ocr["canonical_value_max"]) == (3.0, 4.0)
    assert rice_ocr["unit_conversion_status"] == "ocr_permille_symbol"

    already_permille = normalize_observation_unit_v60({
        "attribute_canonical": "Khả năng chịu mặn",
        "raw_value": "4‰",
        "unit_raw": "‰",
        "gia_tri_min": 4.0,
        "gia_tri_max": 4.0,
    })
    assert already_permille["canonical_unit"] == "‰"
    assert already_permille["canonical_value_max"] == 4.0
    assert already_permille["unit_conversion_status"] == "canonical"

    # Seeded boundary property matrix
    rng = random.Random(712)
    for _ in range(25):
        v = round(rng.uniform(0.05, 1.15), 2)
        res = normalize_observation_unit_v60({
            "attribute_canonical": "Độ mặn nước tưới",
            "raw_value": f"dưới {v}%",
            "unit_raw": "%",
            "gia_tri_min": None,
            "gia_tri_max": v,
        })
        assert res["canonical_unit"] == "‰"
        assert abs(float(res["canonical_value_max"]) - v * 10.0) < 1e-4

    for _ in range(15):
        lo = round(rng.uniform(2.0, 5.0), 1)
        hi = round(lo + rng.uniform(0.5, 3.0), 1)
        res_ocr = normalize_observation_unit_v60({
            "attribute_canonical": "Khả năng chịu mặn",
            "raw_value": f"{lo}-{hi}%",
            "unit_raw": "%",
            "gia_tri_min": lo,
            "gia_tri_max": hi,
        })
        assert res_ocr["canonical_unit"] == "‰"
        assert res_ocr["canonical_value_min"] == lo
        assert res_ocr["canonical_value_max"] == hi
        assert res_ocr["unit_conversion_status"] == "ocr_permille_symbol"


def test_con02_relative_deltas_never_produce_negative_absolute_extrema() -> None:
    for attr, raw_val, unit_raw, val in (
        ("Thời gian thu hoạch", "sớm hơn 3 tháng", "tháng", -3.0),
        ("Năng suất giảm", "giảm 49%", "%", -49.0),
        ("Tỷ lệ sâu bệnh", "giảm 25%", "%", -25.0),
    ):
        res = normalize_observation_unit_v60({
            "attribute_canonical": attr,
            "raw_value": raw_val,
            "unit_raw": unit_raw,
            "gia_tri_min": val,
            "gia_tri_max": val,
        })
        assert res.get("comparison_type") == "relative_delta", f"Thiếu relative_delta cho {raw_val!r}"
        cmin = res.get("canonical_value_min")
        cmax = res.get("canonical_value_max")
        assert cmin is None or float(cmin) >= 0.0, f"Giá trị âm ở {raw_val!r}: {cmin}"
        assert cmax is None or float(cmax) >= 0.0, f"Giá trị âm ở {raw_val!r}: {cmax}"

    facts = _read_jsonl(_INDEX_DIR / "facts.jsonl")
    neg_rel = [
        f["fact_id"]
        for f in facts
        if f.get("comparison_type") == "relative_delta"
        and (
            (f.get("canonical_value_min") is not None and float(f["canonical_value_min"]) < 0.0)
            or (f.get("canonical_value_max") is not None and float(f["canonical_value_max"]) < 0.0)
        )
    ]
    assert not neg_rel, f"Fact relative_delta phát sinh giá trị âm: {neg_rel[:10]}"


def test_con02_trait_family_unit_compatibility_invariants() -> None:
    assert assign_trait_family("Sản lượng", "tấn") != "nang_suat"
    assert assign_trait_family("Diện tích gieo trồng", "ha") not in {"kich_thuoc_hinh_thai", "nang_suat"}
    assert assign_trait_family("Năng suất", "°C") != "nang_suat"
    assert assign_trait_family("Năng suất", "ngày") != "nang_suat"
    assert assign_trait_family("Cao độ trồng", "cm") not in {"thoi_gian_sinh_truong", "dat_ph_do_man"}
    assert assign_trait_family("Độ ẩm thích hợp", "%") != "nhiet_do"
    assert assign_trait_family("Phẩm chất cảm quan", "°C") != "pham_chat_cam_quan"
    assert assign_trait_family("Nhiệt độ sinh trưởng", "°C") == "nhiet_do"
    assert assign_trait_family("Nhiệt độ chịu đựng", "°C") == "nhiet_do"
    assert assign_trait_family("Năng suất trung bình", "tấn/ha") == "nang_suat"

    facts = _read_jsonl(_INDEX_DIR / "facts.jsonl")
    temp_in_sensory = [
        f["fact_id"]
        for f in facts
        if f.get("trait_family") == "pham_chat_cam_quan" and f.get("canonical_unit") == "°C"
    ]
    assert not temp_in_sensory, f"Dữ kiện °C rơi nhầm vào pham_chat_cam_quan: {temp_in_sensory[:10]}"

    area_or_output_in_yield = [
        f["fact_id"]
        for f in facts
        if f.get("trait_family") == "nang_suat"
        and str(f.get("canonical_unit") or "").lower() in {"tấn", "ha", "°c", "ngày", "kj/100g"}
    ]
    assert not area_or_output_in_yield, f"Đơn vị sai lọt vào nang_suat: {area_or_output_in_yield[:10]}"

    cm_in_time_or_soil = [
        f["fact_id"]
        for f in facts
        if f.get("trait_family") in {"thoi_gian_sinh_truong", "dat_ph_do_man"}
        and str(f.get("canonical_unit") or "").lower() == "cm"
    ]
    assert not cm_in_time_or_soil, (
        f"Đơn vị cm lọt vào thoi_gian_sinh_truong/dat_ph_do_man: {cm_in_time_or_soil[:10]}"
    )

    pct_in_temp = [
        f["fact_id"]
        for f in facts
        if f.get("trait_family") == "nhiet_do"
        and str(f.get("canonical_unit") or "").lower() in {"%", "rh"}
    ]
    assert not pct_in_temp, f"Đơn vị % độ ẩm lọt vào nhiet_do: {pct_in_temp[:10]}"


# ---------------------------------------------------------------------------
# CON-03: Entity Dedup, Pesticide Decimals, OCR Scrub, Loader & Schema Integrity
# ---------------------------------------------------------------------------
def test_con03_ocr_angle_temp_punctuation_wikitext_and_pesticide_decimals_clean() -> None:
    assert scrub_ocr_temp_label("Nhiệt độ thích hợp 16-200C") == "Nhiệt độ thích hợp 16-20°C"
    assert scrub_ocr_temp_label("Nhiệt độ bình thường 20 C") == "Nhiệt độ bình thường 20 C"
    assert scrub_ocr_temp_label("Đun sôi ở 100 C") == "Đun sôi ở 100 C"
    assert scrub_ocr_angle_and_punct("lệch góc 300") == "lệch góc 30°"
    assert scrub_ocr_angle_and_punct("góc khoảng 450") == "góc khoảng 45°"
    assert scrub_ocr_angle_and_punct("góc 30-350") == "góc 30-35°"
    assert scrub_ocr_angle_and_punct("góc độ lá: lớn > 600") == "góc độ lá: lớn > 60°"
    assert (
        scrub_ocr_angle_and_punct("có góc cạnh, mọc thẳng, cao tới 40 cm")
        == "có góc cạnh, mọc thẳng, cao tới 40 cm"
    )
    assert scrub_ocr_angle_and_punct("góc 150 cm") == "góc 150 cm"

    units = _read_jsonl(_INDEX_DIR / "text_units.jsonl")
    bad_angles = [
        u["unit_id"]
        for u in units
        if any(p in (u.get("clean_text") or "") for p in ("lệch góc 300", "góc khoảng 450", "góc 30-350"))
    ]
    assert not bad_angles, f"Còn lỗi OCR góc độ trong text_units: {bad_angles}"

    bad_temps = [
        u["unit_id"]
        for u in units
        if "16-200c" in (u.get("clean_text") or "").lower()
    ]
    assert not bad_temps, f"Còn lỗi OCR nhiệt độ '16-200C' trong text_units: {bad_temps[:10]}"

    bad_punct = [u["unit_id"] for u in units if ",." in (u.get("clean_text") or "")]
    assert not bad_punct, f"Còn dấu ',.' rác trong text_units: {bad_punct[:10]}"

    bad_wikitext_hdr = [
        u["unit_id"]
        for u in units
        if re.search(r"(?:^|\s)!\s*H", u.get("clean_text") or "")
    ]
    assert not bad_wikitext_hdr, f"Còn rác wikitext '! H' trong text_units: {bad_wikitext_hdr[:10]}"

    entities = _read_jsonl(_INDEX_DIR / "entities.jsonl")
    ent_names = {str(e.get("ten") or "").strip().lower() for e in entities}
    all_ent_labels = {
        *(str(e.get("ten") or "").strip().lower() for e in entities),
        *(str(a).strip().lower() for e in entities for a in (e.get("aliases") or [])),
    }
    for wrong, right in (
        ("karate 25ec", "karate 2.5ec"),
        ("bulldock 25ec", "bulldock 2.5ec"),
        ("dipel 32wp", "dipel 3.2wp"),
    ):
        assert not (wrong in ent_names and right in ent_names), (
            f"Thực thể thuốc BVTV bị nhân 10× do mất dấu thập phân: {wrong} song song {right}"
        )
        assert wrong not in all_ent_labels, f"Còn nhãn thuốc BVTV sai dấu thập phân: {wrong}"
        assert any(right in n for n in ent_names), f"Thiếu thực thể thuốc BVTV đúng dấu thập phân: {right}"


def test_con03_no_sentence_growth_stages_no_plant_chua_hoat_chat_and_no_subjectless_steps() -> None:
    entities = _read_jsonl(_INDEX_DIR / "entities.jsonl")
    bad_stages = [
        e["entity_key"]
        for e in entities
        if (e.get("sub_label") or e.get("label")) == "GiaiDoanSinhTruong"
        and (
            len(str(e.get("ten") or "")) > 80
            or "trộn đều với đất" in str(e.get("ten") or "").lower()
            or ". " in str(e.get("ten") or "")
        )
    ]
    assert not bad_stages, f"Còn câu hướng dẫn biến thành GiaiDoanSinhTruong: {bad_stages[:10]}"

    ent_lbl = {
        str(e["entity_key"]): str(e.get("sub_label") or e.get("label") or "")
        for e in entities
    }
    rels = _read_jsonl(_INDEX_DIR / "relationships.jsonl")
    bad_chua = []
    for r in rels:
        if r.get("rel_type") != "CHUA_HOAT_CHAT":
            continue
        src_k = str(r.get("src_key") or r.get("src") or "")
        dst_k = str(r.get("dst_key") or r.get("dst") or "")
        if ent_lbl.get(src_k) in {"CayTrong", "GiongCay", "PhanNhomGiong"}:
            bad_chua.append((src_k, dst_k))
    assert not bad_chua, (
        f"Còn {len(bad_chua)} cạnh CayTrong/GiongCay/PhanNhomGiong -[:CHUA_HOAT_CHAT]-> "
        f"(phải dùng CUNG_CAP_DUONG_CHAT): {bad_chua[:10]}"
    )

    facts = _read_jsonl(_INDEX_DIR / "facts.jsonl")
    subjectless_steps = [
        f.get("fact_id")
        for f in facts
        if f.get("fact_type") == "BuocCanhTac" and not str(f.get("subject_key") or "").strip()
    ]
    assert not subjectless_steps, (
        f"Còn {len(subjectless_steps)} BuocCanhTac thiếu subject_key: {subjectless_steps[:10]}"
    )


def test_con03_neo4j_loader_v60_quarantine_community_hierarchy_and_single_key_merge(
    tmp_path: Path,
) -> None:
    idx_dir = tmp_path / "graphrag_index_v60"
    idx_dir.mkdir(parents=True)
    (idx_dir / "manifest.json").write_text(
        json.dumps({"run_id": "test-run-v712", "schema_version": "wikicrop-v6.0-graphrag"}),
        encoding="utf-8",
    )
    _write_jsonl(
        idx_dir / "entities.jsonl",
        [
            {"entity_key": "cay:lua", "sub_label": "CayTrong", "ten": "Lúa"},
            {"entity_key": "hc:nito", "sub_label": "HoatChatDuongChat", "ten": "Nitơ"},
        ],
    )
    _write_jsonl(
        idx_dir / "facts.jsonl",
        [
            {
                "fact_id": "f:1",
                "fact_type": "QuanSatTinhTrang",
                "subject_key": "cay:lua",
                "page_id": 10,
                "unit_id": "u:10:0000",
            }
        ],
    )
    _write_jsonl(idx_dir / "relationships.jsonl", [])
    _write_jsonl(
        idx_dir / "text_units.jsonl",
        [
            {
                "unit_id": "u:245:0000",
                "page_id": 245,
                "order_index": 0,
                "clean_text": "Nội dung cách ly",
                "source_quarantined": True,
                "exclude_from_retrieval": False,
            },
            {
                "unit_id": "u:10:0000",
                "page_id": 10,
                "order_index": 0,
                "clean_text": "Lúa cần đạm.",
            },
        ],
    )
    _write_jsonl(
        idx_dir / "communities.jsonl",
        [
            {
                "community_key": "comm:L0:001",
                "level": 0,
                "parent_community_key": None,
                "tieu_de": "Cây lương thực",
                "do_quan_trong": 0.9,
                "taxonomy_only": True,
                "member_keys": ["cay:lua"],
            },
            {
                "community_key": "comm:L1:001",
                "level": 1,
                "parent_community_key": "comm:L0:001",
                "tieu_de": "Nhóm Lúa",
                "do_quan_trong": 0.7,
                "taxonomy_only": False,
                "member_keys": ["cay:lua"],
            },
        ],
    )

    plan = build_neo4j_load_plan_v60(idx_dir, stage1_dir=None)
    units_by_id = {u["unit_id"]: u for u in plan["text_units"]}
    assert units_by_id["u:245:0000"].get("source_quarantined") is True
    assert units_by_id["u:245:0000"].get("exclude_from_retrieval") is True
    assert units_by_id["u:10:0000"].get("source_quarantined") is False

    comm_by_key = {c["community_key"]: c for c in plan["communities"]}
    assert comm_by_key["comm:L0:001"].get("ten") == "Cây lương thực"
    assert comm_by_key["comm:L0:001"].get("do_quan_trong") == 0.9
    assert comm_by_key["comm:L0:001"].get("taxonomy_only") is True
    assert comm_by_key["comm:L1:001"].get("ten") == "Nhóm Lúa"
    assert comm_by_key["comm:L1:001"].get("taxonomy_only") is False

    bao_gom_sig = ("BAO_GOM", "CongDong", "community_key", "CongDong", "community_key")
    bao_gom_edges = plan["grouped_edges"].get(bao_gom_sig, [])
    assert any(
        e["s"] == "comm:L0:001" and e["d"] == "comm:L1:001" for e in bao_gom_edges
    ), "Thiếu cạnh CongDong -[:BAO_GOM]-> CongDong trong build_neo4j_load_plan_v60"

    recorded_queries: list[str] = []

    class _FakeSession:
        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def run(self, query: str, **_kwargs: Any) -> Any:
            recorded_queries.append(query)
            return None

    class _FakeDriver:
        def session(self, **_kwargs: Any) -> _FakeSession:
            return _FakeSession()

        def close(self) -> None:
            return None

    load_v60_index_to_neo4j(idx_dir, stage1_dir=None, driver=_FakeDriver())
    merge_queries = [
        q
        for q in recorded_queries
        if "MERGE" in q and ("KhaiNiemMien" in q or "DuKienNongHoc" in q)
    ]
    assert merge_queries, "Không ghi nhận truy vấn MERGE cho KhaiNiemMien / DuKienNongHoc"
    for q in merge_queries:
        assert not re.search(r"MERGE\s*\(\s*\w+\s*:[A-Za-z0-9_]+\s*:", q), (
            f"MERGE đa nhãn không an toàn khi đổi sub-label: {q}"
        )


def test_con03_block_builder_trailing_table_no_heading_path_attribute_error(
    monkeypatch: Any,
) -> None:
    trailing_table = NormalizedTableResult(
        table_index=0,
        is_empty_shell=False,
        has_bang_header=True,
        has_rowspan=False,
        has_colspan=False,
        raw_row_count=2,
        data_row_count=1,
        headers=["Chỉ tiêu", "Giá trị"],
        batches=[
            TableBatch(
                table_index=0,
                batch_index=0,
                heading_path="Đặc điểm nông học",
                headers=["Chỉ tiêu", "Giá trị"],
                row_count=1,
                raw_wikitext="{| class='wikitable'\n|-\n! Chỉ tiêu !! Giá trị\n|-\n| Chiều cao || 100 cm\n|}",
                clean_text="Chỉ tiêu: Chiều cao | Giá trị: 100 cm",
            )
        ],
    )
    t_stats = {
        "tables_total": 1,
        "empty_tables_skipped": 0,
        "no_bang_header_tables": 0,
        "rowspan_tables": 0,
        "colspan_tables": 0,
        "total_data_rows": 1,
        "total_batches": 1,
    }
    monkeypatch.setattr(
        block_builder,
        "normalize_page_tables",
        lambda *_a, **_kw: ([trailing_table], t_stats),
    )

    page = RawWikiPage(
        page_id=9001,
        title_db="Lúa_thử_nghiệm",
        title="Lúa thử nghiệm",
        is_redirect_flag=False,
        page_latest=1,
        wikitext="== Giới thiệu ==\nCây lúa thử nghiệm.",
        wiki_approval_status="approved",
        resolved_links=[],
        unresolved_redlinks=[],
        categories=[],
        plantdb_id=None,
    )
    corpus = WikiCorpus(pages=[page], plantdb_map={}, non_empty_categories=[], stats={})

    stage1 = block_builder.build_stage1_artifacts(corpus)
    table_units = [u for u in stage1.text_units if u.chunk_kind == "table_row_batch"]
    assert len(table_units) == 1
    assert table_units[0].heading_path == "Đặc điểm nông học"


def test_con03_schemas_v60_catches_khong_khang_polarity_and_empty_coverage() -> None:
    chunk_id = "u:999:0000"
    chunk_text = "Giống lúa A không kháng bệnh đạo ôn trên đồng ruộng."
    block = {
        "chunks": [
            {
                "chunk_id": chunk_id,
                "clean_text": chunk_text,
            }
        ]
    }
    entities = [
        ExtractedEntityV60(
            local_id="e1",
            sub_label="GiongCay",
            ten="Giống lúa A",
            evidence=[EvidenceRef(chunk_id=chunk_id, quote="Giống lúa A")],
        ),
        ExtractedEntityV60(
            local_id="e2",
            sub_label="SauBenh",
            ten="bệnh đạo ôn",
            evidence=[EvidenceRef(chunk_id=chunk_id, quote="bệnh đạo ôn")],
        ),
    ]
    bad_rel = ExtractedDirectRelationV60(
        local_id="r1",
        source_local_id="e1",
        rel_type="KHANG",
        target_local_id="e2",
        qualifier_text="không kháng",
        evidence=[EvidenceRef(chunk_id=chunk_id, quote=chunk_text)],
    )

    ext_with_cov = BlockExtractionV60(
        block_id="blk:999:000",
        page_id=999,
        entities=entities,
        direct_relations=[bad_rel],
        coverage=[ChunkCoverageV60(chunk_id=chunk_id, status="EXTRACTED", extracted_ids=["r1"])],
    )
    issues_pol = validate_block_extraction_v60(ext_with_cov, block)
    assert any(i.code == "POLARITY_INVERSION" for i in issues_pol), (
        f"Không bắt được đảo cực 'không kháng' cho quan hệ KHANG: {issues_pol}"
    )

    ext_empty_cov = BlockExtractionV60(
        block_id="blk:999:000",
        page_id=999,
        entities=entities,
        direct_relations=[],
        coverage=[],
    )
    issues_cov = validate_block_extraction_v60(ext_empty_cov, block)
    assert any(i.code == "MISSING_COVERAGE_CHUNKS" for i in issues_cov), (
        f"Không bắt được coverage rỗng khi block có chunks: {issues_cov}"
    )


def test_con03_graph_embeddings_never_calls_np_load_allow_pickle() -> None:
    emb_path = _REPO_ROOT / "src" / "wikicrop_kg" / "graph" / "embeddings.py"
    source = emb_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(emb_path))

    bad_calls: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = ""
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id
        if func_name != "load":
            continue
        for kw in node.keywords:
            if kw.arg == "allow_pickle" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                bad_calls.append(node.lineno)

    assert not bad_calls, f"graph/embeddings.py gọi load(..., allow_pickle=True) tại dòng: {bad_calls}"
