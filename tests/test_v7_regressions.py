"""WikiCrop-KG v7 Gate G0 contract & regression tests.

Covers:
1. Frozen contracts_v7.py (8-state ResponseStatus, multi-intent BOTH, Q2=A no OOD veto).
2. Hash-locked stratified eval splits (tests/eval_v7/manifest.sha256, >=299 ID & >=299 OOD).
3. Regression expectations for: cây vú sữa, CK92-D11 độ bền gel, so sánh chất lượng các giống lúa,
   lúa ST25 bị đạo ôn (multi-intent BOTH), Clopyrifos 48EC, OOD AI=0/AI=1 symmetry.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wikicrop_kg.core.contracts_v7 import (
    ALLOWED_TIE_CHOICES,
    DeterministicTieBreaker,
    ResponseStatus,
    RouteDecision,
    TieBreakerProtocol,
    classify_coverage_status,
    is_complementary_intent_pair,
    resolve_tie_intents,
)
from wikicrop_kg.core.json_utils import norm_vi_key

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "tests" / "eval_v7"


def test_response_status_8_states() -> None:
    expected = {
        "answered",
        "partial",
        "mention_only",
        "stub_empty",
        "ambiguous",
        "not_found",
        "out_of_domain",
        "unavailable",
    }
    assert {s.value for s in ResponseStatus} == expected


def test_tie_breaker_forbids_ood_and_supports_both() -> None:
    assert "OOD" not in ALLOWED_TIE_CHOICES
    assert "ood" not in ALLOWED_TIE_CHOICES
    assert "BOTH" in ALLOWED_TIE_CHOICES

    tb = DeterministicTieBreaker()
    assert isinstance(tb, TieBreakerProtocol)

    # Complementary pair: "lúa ST25 bị đạo ôn" spans pest_damage + pesticide_treatment -> BOTH
    assert is_complementary_intent_pair("pest_damage", "pesticide_treatment")
    choice = tb.resolve_tie("lúa ST25 bị đạo ôn", "pest_damage", "pesticide_treatment", 0.84, 0.83)
    assert choice == "BOTH"
    prim, secs = resolve_tie_intents("pest_damage", "pesticide_treatment", choice)
    assert prim == "pest_damage"
    assert secs == ("pesticide_treatment",)

    # U on complementary pair still surfaces both
    prim_u, secs_u = resolve_tie_intents("pest_damage", "pesticide_treatment", "U")
    assert (prim_u, secs_u) == ("pest_damage", ("pesticide_treatment",))

    # Non-complementary pair picks higher score or A
    prim_nc, secs_nc = resolve_tie_intents("variety_list", "origin_author", "B")
    assert (prim_nc, secs_nc) == ("origin_author", ())

    rd = RouteDecision(primary_intent=prim, secondary_intents=secs, tie_choice=choice, used_dense=True)
    assert rd.all_intents == ("pest_damage", "pesticide_treatment")


def test_classify_coverage_status_vu_sua() -> None:
    # caytrong:vu_sua: no dedicated page, 0 facts, 1 BAO_GOM edge -> mention_only
    assert classify_coverage_status(has_dedicated_page=False, fact_count=0, degree=1) == "mention_only"
    # Completely isolated empty node -> stub_empty
    assert classify_coverage_status(has_dedicated_page=False, fact_count=0, degree=0) == "stub_empty"
    # Grounded crop with facts -> full
    assert classify_coverage_status(has_dedicated_page=True, fact_count=12, degree=5) == "full"


def test_eval_v7_manifest_integrity_and_disjoint_splits() -> None:
    manifest_path = EVAL_DIR / "manifest.sha256"
    assert manifest_path.is_file(), "Run scripts/build_eval_v7_splits.py first"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    splits: dict[str, list[dict]] = {}
    for fname, expected_sha in manifest["sha256"].items():
        fpath = EVAL_DIR / fname
        assert fpath.is_file(), f"Missing split file {fname}"
        raw = fpath.read_text(encoding="utf-8")
        actual_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        assert actual_sha == expected_sha, f"SHA-256 mismatch for {fname}"
        splits[fname] = [json.loads(line) for line in raw.splitlines() if line.strip()]

    sealed = splits["sealed_test.jsonl"]
    assert sum(r["label"] == "id" for r in sealed) >= 299
    assert sum(r["label"] == "ood" for r in sealed) >= 299

    q_dev = {norm_vi_key(r["query"]) for r in splits["dev.jsonl"]}
    q_cal = {norm_vi_key(r["query"]) for r in splits["calibration.jsonl"]}
    q_sealed = {norm_vi_key(r["query"]) for r in sealed}
    assert q_dev.isdisjoint(q_cal)
    assert q_dev.isdisjoint(q_sealed)
    assert q_cal.isdisjoint(q_sealed)


def test_eval_v7_dev_contains_required_anchors() -> None:
    dev_rows = [json.loads(line) for line in (EVAL_DIR / "dev.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    ids = {r["id"] for r in dev_rows}
    for req_id in (
        "V7_REG_VU_SUA",
        "V7_REG_CK92_GEL",
        "V7_REG_RICE_QUALITY",
        "V7_REG_ST25_BLAST_BOTH",
        "V7_REG_CLOPYRIFOS",
        "V7_REG_OOD_BTC",
        "V7_REG_OOD_PYTHON",
        "V7_REG_OOD_CATRA",
    ):
        assert req_id in ids
