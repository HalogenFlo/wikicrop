"""Regression tests for Wave A critical fixes (security, concurrency, safety, verifiers, deploy)."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from wikicrop_kg.local_ai import gguf_runner, planner, premise_verifier, rewriter, vi_input_norm
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.verify.pesticide_safety_gate import (
    detect_banned_bvtv_materials,
    format_bvtv_legality_lead,
    has_household_non_ag_chemical,
)
from wikicrop_kg.web import app as web_app
from wikicrop_kg.web import neo4j_explorer, v711_ai_orchestrator

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# A1: neo4j_explorer.py Cypher formatting & exception safety
# ---------------------------------------------------------------------------


def test_a1_neo4j_explorer_cypher_interpolation_and_where_scope() -> None:
    captured: list[str] = []

    class _FakeResult:
        def data(self):
            return []

        def single(self):
            return None

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, cypher, **kwargs):
            captured.append(cypher)
            return _FakeResult()

    class _FakeDriver:
        def session(self, **kwargs):
            return _FakeSession()

    exp = neo4j_explorer.Neo4jExplorer.__new__(neo4j_explorer.Neo4jExplorer)
    exp.driver = _FakeDriver()
    exp.database = "neo4j"
    exp.local_index = None
    exp._wiki_catalog_cache = None
    exp._lock = threading.RLock()

    exp.get_wiki_page_catalog()
    assert captured and all("{_REL_SAFE_FILTER}" not in q and "{_DOC_SAFE_FILTER}" not in q for q in captured)

    captured.clear()
    exp.get_nutrient_member_plants("đạm")
    assert captured and "EXISTS {{" not in captured[-1] and "EXISTS {" in captured[-1]

    captured.clear()
    exp.get_crop_varieties_overview("lúa")
    assert captured
    q_var = captured[-1]
    assert "OPTIONAL MATCH" in q_var
    assert q_var.index("WHERE") < q_var.index("OPTIONAL MATCH")
    assert "[0..50]" not in q_var

    captured.clear()
    exp.get_season_member_plants("Đông Xuân")
    assert captured
    q_sea = captured[-1]
    assert "OPTIONAL MATCH" in q_sea
    assert q_sea.index("WHERE") < q_sea.index("OPTIONAL MATCH")


def test_a1_neo4j_explorer_methods_catch_driver_errors() -> None:
    class _BoomDriver:
        def session(self, **kwargs):
            raise RuntimeError("boom")

    exp = neo4j_explorer.Neo4jExplorer.__new__(neo4j_explorer.Neo4jExplorer)
    exp.driver = _BoomDriver()
    exp.database = "neo4j"
    exp.local_index = None

    assert exp.get_document_passage("u:1:0") is None
    assert exp.search_entities("lúa") == []
    assert exp.get_entity_detail("caytrong:lua") is None


# ---------------------------------------------------------------------------
# A2: app.py & cli.py hardening
# ---------------------------------------------------------------------------


def test_a2_resolve_client_id_proxy_hardening(monkeypatch) -> None:
    monkeypatch.delenv("WIKICROP_TRUSTED_PROXY_IPS", raising=False)
    monkeypatch.delenv("WIKICROP_TRUST_CF_HEADER", raising=False)

    def _req(host: str, headers: dict[str, str]):
        return SimpleNamespace(client=SimpleNamespace(host=host), headers=headers)

    # Spoofed headers ignored when peer is not trusted
    assert web_app._resolve_client_id(
        _req("203.0.113.5", {"CF-Connecting-IP": "1.2.3.4", "X-Forwarded-For": "5.6.7.8"})
    ) == "203.0.113.5"

    # Trusted proxy picks rightmost untrusted XFF hop
    monkeypatch.setenv("WIKICROP_TRUSTED_PROXY_IPS", "127.0.0.1,10.0.0.1")
    assert web_app._resolve_client_id(
        _req("127.0.0.1", {"X-Forwarded-For": "9.9.9.9, 198.51.100.7, 10.0.0.1"})
    ) == "198.51.100.7"

    # CF-Connecting-IP respected only when explicitly opted in AND peer trusted
    assert web_app._resolve_client_id(
        _req("127.0.0.1", {"CF-Connecting-IP": "1.2.3.4"})
    ) == "127.0.0.1"
    monkeypatch.setenv("WIKICROP_TRUST_CF_HEADER", "1")
    assert web_app._resolve_client_id(
        _req("127.0.0.1", {"CF-Connecting-IP": "1.2.3.4"})
    ) == "1.2.3.4"


def test_a2_ask_job_store_deep_copies_partial() -> None:
    store = web_app._AskJobStore()
    rec = store.create("lúa ST25?", False, client_id="client-a")
    job_id = rec["job_id"]
    payload = {"summary_paragraphs": ["a"], "nested": {"k": 1}}
    store.set_partial_and_blocks(job_id, payload, [])
    payload["summary_paragraphs"].append("mutated")
    payload["nested"]["k"] = 999
    snap = store.get_snapshot(job_id)
    assert snap is not None
    assert snap["partial"]["summary_paragraphs"] == ["a"]
    assert snap["partial"]["nested"]["k"] == 1


def test_a2_household_helper_and_cli_proxy_flags() -> None:
    assert web_app._check_household_chemical_misuse_block("Có nên phun nước rửa chén trị rệp?")
    assert web_app._check_household_chemical_misuse_block("phun nuoc rua chen tri rep")
    assert web_app._check_household_chemical_misuse_block("Dùng máy cắt cỏ chạy xăng?") is None

    app_src = (ROOT / "src" / "wikicrop_kg" / "web" / "app.py").read_text(encoding="utf-8")
    assert "cancel_event=_cancel_ev" in app_src
    assert '"rút đăng ký"' in app_src or "'rút đăng ký'" in app_src

    cli_src = (ROOT / "src" / "wikicrop_kg" / "cli.py").read_text(encoding="utf-8")
    assert "--proxy-headers" in cli_src
    assert "--forwarded-allow-ips" in cli_src


# ---------------------------------------------------------------------------
# A3: regulatory registry, pesticide safety gate, fidelity verifier, rewriter
# ---------------------------------------------------------------------------


def test_a3_registry_and_pesticide_safety_gate() -> None:
    hits_vib = detect_banned_bvtv_materials("Phun Vibenc trừ nấm")
    assert any("benomyl" in h.lower() for h in hits_vib)

    hits_top = detect_banned_bvtv_materials("Thuốc Topan 70 WP trị đạo ôn")
    assert any("thiophanate" in h.lower() for h in hits_top)

    hits_ben = detect_banned_bvtv_materials("Thuốc Oncol và Benfuracard")
    assert any("benfuracarb" in h.lower() for h in hits_ben)

    hits_la = detect_banned_bvtv_materials("Dùng Lead arsenate trừ sâu")
    joined_la = " ".join(hits_la).lower()
    assert "lead" in joined_la and "arsenic" in joined_la

    assert not has_household_non_ag_chemical("Bón phân khi cây bắt đầu hoa")
    assert has_household_non_ag_chemical("Phun xang len la cay")

    lead = format_bvtv_legality_lead(
        ["Carbofuran (Furadan)", "Benomyl (Viben C)"],
        asks_if_banned=True,
    )
    assert "Carbofuran" in lead and "Benomyl" in lead


def test_a3_fidelity_verifier_units_dates_citations_and_polarity() -> None:
    # Missing citation
    res_cite = verify_rewrite_fidelity("Lúa năng suất 7 tấn/ha [1].", "Lúa năng suất 7 tấn/ha.")
    assert not res_cite.ok

    # Changed date
    res_date = verify_rewrite_fidelity("Áp dụng từ ngày 01/03/2025.", "Áp dụng từ ngày 02/03/2025.")
    assert not res_date.ok

    # Dropped legal-ban polarity
    res_ban = verify_rewrite_fidelity(
        "Carbofuran bị cấm sử dụng tại Việt Nam.",
        "Carbofuran được dùng tại Việt Nam.",
    )
    assert not res_ban.ok

    # Range reversal with unit
    res_rng = verify_rewrite_fidelity("Nhiệt độ 20 m3 - 30 m3.", "Nhiệt độ 30 m3 - 20 m3.")
    assert not res_rng.ok

    # Valid preserved rewrite with newly tracked units (order, terms & modality preserved)
    res_ok = verify_rewrite_fidelity(
        "Tưới 15 m3/sào, độ ngọt 18 brix [1].",
        "Tưới 15 m3/sào và độ ngọt đạt 18 brix [1].",
    )
    assert res_ok.ok, res_ok.reasons


def test_a3_rewriter_banned_regex_and_legacy_backend_signature() -> None:
    assert rewriter._BANNED_WARN_RE.search("Hoạt chất đã bị cấm sử dụng.")
    assert rewriter._BANNED_WARN_RE.search("Thuốc đang trong lộ trình loại bỏ khỏi danh mục.")

    class _LegacyBackend:
        model_name = "mock"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict:
            return {"enabled": True, "available": True}

        def generate(self, system_prompt, user_prompt, max_tokens=256, temperature=0.0, json_mode=False):
            return ("Lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha.", "ok", 1.0)

    polisher = rewriter.ShortSummaryPolisher(_LegacyBackend())
    ev = threading.Event()
    res = polisher.polish("Năng suất lúa ST25?", ["Lúa ST25 đạt năng suất 6,5 - 7,0 tấn/ha."], cancel_event=ev)
    assert res.used_slm or res.fallback_reason != "backend_exception:TypeError"


# ---------------------------------------------------------------------------
# A4: planner, vi_input_norm, premise_verifier, gguf_runner, orchestrator
# ---------------------------------------------------------------------------


def test_a4_planner_cache_lock_and_token_diff_protection() -> None:
    assert hasattr(planner, "_DEFAULT_CACHE_LOCK")
    protected = planner._protect_accented_vi_words(
        "Lá cây bị đốm nâu nặng",
        "Lá cây rất bị đốm nghiêng nặng",
    )
    assert "nâu" in protected and "nghiêng" not in protected

    class _LegacyPlanBackend:
        model_name = "mock"

        def is_available(self) -> bool:
            return True

        def status(self) -> dict:
            return {"enabled": True, "available": True}

        def generate(self, system_prompt, user_prompt, max_tokens=128, temperature=0.0, json_mode=True):
            return ('{"normalized_query":"Năng suất lúa ST25?","mode":"local","scope_tier":"T1","top_k":6}', "ok", 1.0)

    qp = planner.LocalQueryPlanner(_LegacyPlanBackend())
    out = qp.plan("năng suất lúa st25", cancel_event=threading.Event())
    assert out.fallback_reason != "backend_generate_error:TypeError"


def test_a4_vi_input_norm_protects_english_from_telex() -> None:
    for word in ("neem", "root", "seed", "weed", "feed", "cool", "pool", "tool", "bloom", "shoot", "green", "sweet"):
        assert vi_input_norm._decode_telex_token(word) == word


def test_a4_premise_verifier_and_taxonomy_rules() -> None:
    rules = json.loads((ROOT / "data" / "ontology" / "botanical_taxonomy_rules.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rules["biological_premise_incompatibilities"]}
    assert "nho" in by_id["non_laticifer_crop_tapping"]["fallback_crop_terms"]
    assert "nhô" not in by_id["non_laticifer_crop_tapping"]["fallback_crop_terms"]
    assert "musaceae" in by_id["non_laticifer_crop_tapping"]["taxon_families"]
    assert "convolvulaceae" not in by_id["non_tuber_crop_underground_harvest"]["taxon_families"]

    # Unaccented impossible biological premise detected
    assert premise_verifier._has_biological_incompatibility("cao mu cay lua nhu the nao", "")
    assert premise_verifier._has_biological_incompatibility("thu hoach cu ngam cua cay sau rieng", "")

    # Per-line family annotations in build_plant_profile_text
    prof = premise_verifier.build_plant_profile_text(
        [
            {"ten": "Cam Sành", "sub_label": "CayTrong"},
            {"ten": "Xoài", "sub_label": "CayTrong"},
        ],
        taxonomy_rows=[
            {"subject_name": "Cam Sành", "taxa": [{"rank": "họ", "ten": "Rutaceae"}]},
            {"subject_name": "Xoài", "taxa": [{"rank": "họ", "ten": "Anacardiaceae"}]},
        ],
    )
    assert "Cam Sành (CayTrong); họ: Rutaceae" in prof
    assert "Xoài (CayTrong); họ: Anacardiaceae" in prof

    # Grafting same_family must NOT overclaim when 3 crops present and only 2 share a family
    partial_prof = (
        "Cam Sành (CayTrong); họ: Rutaceae\n"
        "Chanh (CayTrong); họ: Rutaceae\n"
        "Cây lạ (CayTrong)"
    )
    assert not premise_verifier._valid_context_query("Ghép Cam Sành, Chanh và Cây lạ", partial_prof)


def test_a4_gguf_runner_close_wakes_waiters_and_keeps_ok_on_jitter() -> None:
    runner = gguf_runner.LocalGGUFRunner.__new__(gguf_runner.LocalGGUFRunner)
    runner.enabled = True
    runner.model_path = Path("fake.gguf")
    runner.expected_sha256 = ""
    runner.n_threads = 1
    runner.timeout_s = 0.05
    runner.lock_wait_s = 0.05
    runner.family = "qwen3"
    runner._backend_kind = "llama_cpp"
    runner._server_proc = None
    runner._server_url = ""
    runner._server_api_key = ""
    runner._llm = MagicMock()
    runner._unavailable_reason = ""
    runner._atexit_registered = False
    runner._lock = threading.Lock()
    runner._exec_lock = threading.Lock()
    runner._init_lock = threading.Lock()
    runner._queue_condition = threading.Condition()
    runner._queue = []
    runner._queue_sequence = 0
    runner._queue_thread = None
    runner._closed = False

    done = threading.Event()
    started = threading.Event()
    job = {"done": done, "started": started, "abandoned": False, "cancel_event": None}
    with runner._queue_condition:
        runner._queue.append((10, 1, job))
    runner.close()
    assert done.is_set()
    assert job["result"][1] == "unavailable"


def test_a4_gguf_runner_keeps_ok_on_jitter_and_honors_llama_server_cancel(monkeypatch) -> None:
    runner = gguf_runner.LocalGGUFRunner.__new__(gguf_runner.LocalGGUFRunner)
    runner.enabled = True
    runner.model_path = Path("fake.gguf")
    runner.expected_sha256 = ""
    runner.n_threads = 1
    runner.timeout_s = 0.01
    runner.lock_wait_s = 0.01
    runner.family = "qwen3"
    runner._backend_kind = "llama_server"
    runner._server_proc = SimpleNamespace(poll=lambda: None)
    runner._server_url = "http://127.0.0.1:1"
    runner._server_api_key = "k"
    runner._llm = None
    runner._unavailable_reason = ""
    runner._atexit_registered = False
    runner._lock = threading.Lock()
    runner._exec_lock = threading.Lock()
    runner._init_lock = threading.Lock()
    runner._queue_condition = threading.Condition()
    runner._queue = []
    runner._queue_sequence = 0
    runner._queue_thread = None
    runner._closed = False

    monkeypatch.setattr(runner, "_ensure_loaded", lambda: True)

    def _slow_ok(*args, **kwargs):
        # Sleep past runner default timeouts (0.01s + 0.01s) to exercise real async worker overlap
        time.sleep(0.05)
        return "valid answer"

    monkeypatch.setattr(runner, "_call_llama_server", _slow_ok)
    txt, status, _ = runner.generate("sys", "usr", timeout_s=0.2, lock_wait_s=0.2)
    assert status == "ok" and txt == "valid answer"

    # When cancel_event is set during llama_server execution, worker returns "cancelled"
    ev = threading.Event()

    def _cancel_midway(*args, **kwargs):
        ev.set()
        return "should drop"

    monkeypatch.setattr(runner, "_call_llama_server", _cancel_midway)
    txt2, status2, _ = runner.generate("sys", "usr", timeout_s=0.5, lock_wait_s=0.5, cancel_event=ev)
    assert status2 == "cancelled" and txt2 is None


def test_a4_orchestrator_codes_subject_types_and_anaphora_page_boundary() -> None:
    assert "sanphamvattu" not in v711_ai_orchestrator._SUBJECT_ENTITY_TYPES_FOR_POLISH
    assert "giongcay" in v711_ai_orchestrator._SUBJECT_ENTITY_TYPES_FOR_POLISH
    assert v711_ai_orchestrator._CODE_ENTITY_RE.search("TCVN1234") is None
    assert v711_ai_orchestrator._CODE_ENTITY_RE.search("EC50") is None
    assert v711_ai_orchestrator._CODE_ENTITY_RE.search("OM5451") is not None

    orch = v711_ai_orchestrator.V711AIOrchestrator(backend=None)
    rows = [
        {"page_id": "10", "entity_key": "giongcay:lua_st25", "entity_name": "Lúa ST25", "entity_type": "GiongCay", "text": "Lúa ST25 thơm ngon."},
        {"page_id": "10", "text": "Giống này năng suất cao và giống này chịu mặn tốt."},
        {"page_id": "11", "text": "Giống này trồng ở vùng khác."},
    ]
    out = orch.apply_stage0_anaphora_carry_over("Đặc điểm giống?", rows, entities=[])
    assert out[1].get("resolved_clean_text", "").count("Lúa ST25") == 1
    assert out[2].get("entity_name") != "Lúa ST25"


# ---------------------------------------------------------------------------
# A5: deploy hardening
# ---------------------------------------------------------------------------


def test_a5_deploy_scripts_hardened() -> None:
    svc = (ROOT / "deploy" / "wikicrop-web.service").read_text(encoding="utf-8")
    assert "User=sv" in svc and "Group=sv" in svc
    assert "TimeoutStopSec=30" in svc and "KillMode=mixed" in svc
    assert "--proxy-headers" in svc

    stop_sh = (ROOT / "deploy" / "stop.sh").read_text(encoding="utf-8")
    assert "systemctl stop" in stop_sh

    uninstall_sh = (ROOT / "deploy" / "uninstall.sh").read_text(encoding="utf-8")
    assert "WIKICROP_CONFIRM_UNINSTALL" in uninstall_sh and "--yes" in uninstall_sh

    install_sh = (ROOT / "deploy" / "install_linux.sh").read_text(encoding="utf-8")
    assert "sync_server.sh" in install_sh and "wikicrop-web.service" in install_sh

    sync_path = ROOT / "deploy" / "sync_server.sh"
    assert sync_path.is_file()
    assert not (ROOT / "deploy" / "sync_v711_server.sh").exists()

    import hashlib
    import re

    sync_sh = sync_path.read_text(encoding="utf-8")
    gguf_m = re.search(r"WIKICROP_SLM_GGUF_SHA256:-([0-9a-f]+)", sync_sh)
    ptr_m = re.search(r"WIKICROP_SLM_PTR_SHA256:-([0-9a-f]+)", sync_sh)
    assert gguf_m is not None and re.fullmatch(r"[0-9a-f]{64}", gguf_m.group(1))
    assert ptr_m is not None and re.fullmatch(r"[0-9a-f]{64}", ptr_m.group(1))
    assert gguf_m.group(1) == "5c9d704dbf51951b6ba60e5b5975f1d7b528c1e82c092f65cd75ed7f771dc3a3"
    active_ptr = ROOT / "models" / "active_slm.json"
    if active_ptr.is_file():
        assert hashlib.sha256(active_ptr.read_bytes()).hexdigest() == ptr_m.group(1)
    assert "systemctl list-unit-files" in sync_sh
