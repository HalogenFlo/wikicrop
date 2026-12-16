"""Kiểm thử AgyTransport (0 API key, tool deny, isolation) và BlockExtractor (repair, Pass-2, checkpoint)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from wikicrop_kg.extract import agy_transport
from wikicrop_kg.extract.agy_transport import AgyError, AgyTransport
from wikicrop_kg.extract.checkpoint_store import CheckpointStore
from wikicrop_kg.extract.extractor import BlockExtractor
from wikicrop_kg.extract.prompts import KNOWLEDGE_PROMPT_VERSION


def _sample_block() -> dict:
    return {
        "block_id": "blk:62:000",
        "page_id": 62,
        "page_title": "Lúa",
        "context_card": {"page_id": 62, "title": "Lúa", "page_type": "taxon_or_crop", "infobox": {}},
        "unit_ids": ["u:62:0000", "u:62:0001"],
        "chunks": [
            {
                "chunk_id": "u:62:0000",
                "chunk_kind": "prose_section",
                "heading_path": "Giới thiệu",
                "clean_text": "Giống lúa ST25 kế nhiệm ST24, cho năng suất 7-8 tấn/ha ở vụ Đông Xuân.",
            },
            {
                "chunk_id": "u:62:0001",
                "chunk_kind": "prose_section",
                "heading_path": "Sâu bệnh",
                "clean_text": "Bệnh đạo ôn hại lá lúa được phòng trừ bằng thuốc Beam 75WP (hoạt chất Tricyclazole).",
            },
        ],
        "rendered_prompt_text": "...",
    }


def test_agy_transport_strips_api_keys_enforces_strict_settings_and_uses_stdin(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "must-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")

    valid_payload = {
        "block_id": "blk:62:000",
        "page_id": 62,
        "schema_version": "wikicrop-v5.1",
        "entities": [],
        "trait_observations": [],
        "pesticide_guidances": [],
        "cultivation_steps": [],
        "direct_relations": [],
        "coverage": [],
        "unresolved": [],
    }

    def fake_run(argv, *, input, cwd, env, **kwargs):
        assert "--sandbox" in argv
        assert "--disable-slash-commands" in argv
        assert argv[argv.index("--model") + 1] == "gemini-4-hydrogen-medium"
        assert argv[argv.index("--input-format") + 1] == "stream-json"
        settings_obj = json.loads(argv[argv.index("--settings") + 1])
        assert "command(*)" in settings_obj["permissions"]["deny"]
        assert "read_file(*)" in settings_obj["permissions"]["deny"]
        assert "GEMINI_API_KEY" not in env
        assert "OPENAI_API_KEY" not in env
        assert "wikicrop-agy-" in str(cwd)
        wire_msg = json.loads(input.decode("utf-8"))
        assert "ST25" in wire_msg["message"]["content"]
        assert "ST25" not in " ".join(argv)
        res = {"event": "result", "result": {"status": "SUCCESS", "response": json.dumps(valid_payload)}}
        return subprocess.CompletedProcess(argv, 0, json.dumps(res).encode("utf-8"), b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", fake_run)
    transport = AgyTransport("fake-agy.exe", timeout_s=30, model_name="gemini-4-hydrogen-medium")
    raw, in_tok, out_tok, actual_model = transport.extract_raw("ST25 text", "Extract", {})
    assert json.loads(raw)["block_id"] == "blk:62:000"
    assert actual_model == "gemini-4-hydrogen-medium"
    assert in_tok > 0 and out_tok > 0


def test_agy_transport_rejects_tool_attempts_and_handles_auth_cooldown(monkeypatch):
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")

    def tool_run(argv, **kwargs):
        ev1 = {"event": "step_update", "step_update": {"step_type": "tool", "tool_name": "read_file"}}
        ev2 = {"event": "result", "result": {"status": "SUCCESS", "response": "{}"}}
        out = "\n".join(json.dumps(e) for e in (ev1, ev2)).encode("utf-8")
        return subprocess.CompletedProcess(argv, 0, out, b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", tool_run)
    t = AgyTransport("fake-agy.exe", timeout_s=15)
    with pytest.raises(AgyError, match="^AGY_TOOL_ATTEMPT$"):
        t.extract_raw("prompt", "sys", {})

    def auth_fail(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 1, b"", b"Not logged into Antigravity")

    monkeypatch.setattr(agy_transport.subprocess, "run", auth_fail)
    with pytest.raises(AgyError, match="^AGY_AUTH_REQUIRED$"):
        t.extract_raw("prompt", "sys", {})
    with pytest.raises(AgyError, match="^AGY_COOLDOWN$"):
        t.extract_raw("prompt", "sys", {})


def test_block_extractor_repair_pass2_escalation_unique_rebind_and_checkpoint(tmp_path: Path):
    block = _sample_block()
    calls: list[tuple[str | None, str | None]] = []

    class FakePort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(
            self,
            prompt,
            system_prompt,
            schema,
            repair_context=None,
            timeout_s=None,
            max_output_tokens=None,
            model_override=None,
        ):
            calls.append((model_override, repair_context))
            if model_override == "gemini-4-hydrogen-medium":
                # Simulate Pass-1 failing both initial and 1 repair (e.g. missing quote)
                bad = {
                    "block_id": "blk:62:000",
                    "page_id": 62,
                    "schema_version": "wikicrop-v5.1",
                    "entities": [
                        {
                            "local_id": "e1",
                            "sub_label": "GiongCay",
                            "ten": "ST25",
                            "evidence": [{"chunk_id": "u:62:0000", "quote": "KHONG_TON_TAI"}],
                        }
                    ],
                    "coverage": [
                        {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1"]},
                        {"chunk_id": "u:62:0001", "status": "NO_DOMAIN_FACT"},
                    ],
                }
                return json.dumps(bad, ensure_ascii=False), 100, 50, model_override

            # Pass-2 returns valid data, intentionally putting wrong chunk_id u:62:0000 on a quote
            # that exists uniquely in u:62:0001 to verify F-13 unique-chunk rebind!
            good = {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {
                        "local_id": "e1",
                        "sub_label": "GiongCay",
                        "ten": "ST25",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}],
                    },
                    {
                        "local_id": "e2",
                        "sub_label": "GiongCay",
                        "ten": "ST24",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "kế nhiệm ST24"}],
                    },
                    {
                        "local_id": "e3",
                        "sub_label": "SauBenh",
                        "ten": "Bệnh đạo ôn",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Bệnh đạo ôn hại lá lúa"}],
                    },
                ],
                "trait_observations": [
                    {
                        "local_id": "o1",
                        "subject_local_id": "e1",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 7.0,
                        "gia_tri_max": 8.0,
                        "raw_value": "7-8",
                        "unit_raw": "tấn/ha",
                        "season": "Đông Xuân",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7-8 tấn/ha ở vụ Đông Xuân"}],
                    }
                ],
                "pesticide_guidances": [
                    {
                        "local_id": "p1",
                        "subject_local_id": "e1",
                        "target_pest_names": ["Bệnh đạo ôn"],
                        "product_names": ["Beam 75WP"],
                        "active_ingredient_names": ["Tricyclazole"],
                        "evidence": [{"chunk_id": "u:62:0001", "quote": "Beam 75WP (hoạt chất Tricyclazole)"}],
                    }
                ],
                "direct_relations": [
                    {
                        "local_id": "r1",
                        "source_local_id": "e1",
                        "rel_type": "KE_NHIEM",
                        "target_local_id": "e2",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "ST25 kế nhiệm ST24"}],
                    }
                ],
                "coverage": [
                    {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "e2", "o1", "r1"]},
                    {"chunk_id": "u:62:0001", "status": "COVERED", "extracted_ids": ["e3", "p1"]},
                ],
            }
            return json.dumps(good, ensure_ascii=False), 120, 80, model_override

    store = CheckpointStore(tmp_path / "ckpt.sqlite")
    extractor = BlockExtractor(
        transport=FakePort(),
        checkpoint_store=store,
        run_id="test-run",
        pass1_model="gemini-4-hydrogen-medium",
        pass2_model="gemini-4-hydrogen-high",
    )
    res, trace = extractor.extract_block(block)
    assert trace["escalated_reason"] == "pass1_validation_failed"
    assert trace["prompt_version"] == KNOWLEDGE_PROMPT_VERSION
    assert len(calls) == 3  # 2 pass1 attempts + 1 pass2 success
    assert res.entities[2].evidence[0].chunk_id == "u:62:0001"  # rebound cleanly!

    # Resume check: second call must hit SQLite checkpoint with 0 transport calls
    calls.clear()
    res_cached, trace_cached = extractor.extract_block(block)
    assert trace_cached["cache_hit"] is True
    assert len(calls) == 0
    assert res_cached.pesticide_guidances[0].active_ingredient_names == ["Tricyclazole"]
    store.close()


def test_agy_transport_detects_quota_and_rate_limit(monkeypatch):
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")

    def rc_quota(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 1, b"", b"Error: Quota exceeded (429)")

    monkeypatch.setattr(agy_transport.subprocess, "run", rc_quota)
    t = AgyTransport("fake-agy.exe", timeout_s=15)
    with pytest.raises(AgyError, match="^AGY_QUOTA_EXCEEDED:"):
        t.extract_raw("prompt", "sys", {})

    monkeypatch.setattr(agy_transport, "_unavailable_until", {})

    def terminal_quota(argv, **kwargs):
        ev = {
            "event": "result",
            "result": {"status": "ERROR", "error": "Resource exhausted: usage limit reached"},
        }
        return subprocess.CompletedProcess(argv, 0, json.dumps(ev).encode("utf-8"), b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", terminal_quota)
    with pytest.raises(AgyError, match="^AGY_QUOTA_EXCEEDED:"):
        t.extract_raw("prompt", "sys", {})


def test_checkpoint_preserves_progress_on_quota_and_resumes_cleanly(tmp_path: Path):
    base = _sample_block()
    blocks = []
    for idx in range(3):
        blk = json.loads(json.dumps(base))
        blk["block_id"] = f"blk:62:{idx:03d}"
        blk["chunks"] = [blk["chunks"][0]]
        blk["unit_ids"] = [blk["chunks"][0]["chunk_id"]]
        blocks.append(blk)

    calls: list[str] = []

    class QuotaOnSecondPort:
        model_name = "gemini-4-hydrogen-medium"
        fail_second = True

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            payload = json.loads(prompt)
            bid = payload["block_id"]
            calls.append(bid)
            if self.fail_second and bid == "blk:62:001":
                raise AgyError("AGY_QUOTA_EXCEEDED: 429 rate limit")
            out = {
                "block_id": bid,
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {
                        "local_id": "e1",
                        "sub_label": "GiongCay",
                        "ten": "ST25",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}],
                    }
                ],
                "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1"]}],
            }
            return json.dumps(out, ensure_ascii=False), 50, 40, self.model_name

    store = CheckpointStore(tmp_path / "ckpt.sqlite")
    port = QuotaOnSecondPort()
    extractor = BlockExtractor(transport=port, checkpoint_store=store, run_id="quota-test")

    res0, _ = extractor.extract_block(blocks[0])
    assert res0.block_id == "blk:62:000"
    with pytest.raises(AgyError, match="^AGY_QUOTA_EXCEEDED:"):
        extractor.extract_block(blocks[1])

    rows = store._conn.execute("SELECT block_id, status FROM block_extractions").fetchall()
    assert rows == [("blk:62:000", "OK")]

    # Giả lập đổi acc / hồi quota và chạy lại với resume
    port.fail_second = False
    calls.clear()
    for blk in blocks:
        extractor.extract_block(blk, force=False)
    assert calls == ["blk:62:001", "blk:62:002"]
    assert len(store.load_all_succeeded()) == 3
    store.close()


def test_cli_extract_stops_early_on_quota_exceeded(tmp_path: Path, monkeypatch, capsys):
    from types import SimpleNamespace

    from wikicrop_kg import cli

    stage1_dir = tmp_path / "stage1"
    stage1_dir.mkdir(parents=True)
    base = _sample_block()
    blocks = []
    for idx in range(3):
        blk = json.loads(json.dumps(base))
        blk["block_id"] = f"blk:62:{idx:03d}"
        blk["chunks"] = [blk["chunks"][0]]
        blk["unit_ids"] = [blk["chunks"][0]["chunk_id"]]
        blocks.append(blk)
    (stage1_dir / "extraction_blocks.jsonl").write_text(
        "\n".join(json.dumps(b, ensure_ascii=False) for b in blocks) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "settings", SimpleNamespace(data_dir=tmp_path))

    seen: list[str] = []

    class FakeExtractor:
        def __init__(self, **kwargs):
            pass

        def extract_block(self, blk, *, force=False):
            seen.append(blk["block_id"])
            if blk["block_id"] == "blk:62:001":
                raise AgyError("AGY_QUOTA_EXCEEDED: quota exhausted")
            return None, {"cache_hit": False}

    monkeypatch.setattr(cli, "AgyTransport", lambda: object())
    monkeypatch.setattr(cli, "BlockExtractor", FakeExtractor)

    rc = cli.main(["extract", "--run-id", "test-quota"])
    assert rc == 2
    assert seen == ["blk:62:000", "blk:62:001"]
    captured = capsys.readouterr()
    summary = json.loads(captured.out.strip().splitlines()[-1])
    assert summary["ok"] == 1
    assert summary["fail"] == 1
    assert summary["remaining"] == 2
    assert summary["stopped_reason"] == "AGY_QUOTA_EXCEEDED"
    assert "checkpoints.sqlite" in captured.err


def test_prompt_hash_invalidation_non_cascading_cooldown_and_replaces_validation(tmp_path: Path, monkeypatch):
    from wikicrop_kg.extract.schemas import BlockExtractionResult
    from wikicrop_kg.extract.validation import validate_block_extraction

    # 1) REQ-09: CheckpointStore phải cache-miss nếu prompt_hash đổi
    store = CheckpointStore(tmp_path / "ckpt_prompt.sqlite")
    store.save_record(
        block_id="blk:1:000",
        page_id=1,
        run_id="r1",
        input_hash="ih1",
        prompt_hash="ph_old",
        schema_hash="sh1",
        pass_used="pass1",
        model_used="m1",
        status="OK",
        result_dict={"block_id": "blk:1:000", "page_id": 1},
        trace_dict={},
        error_text=None,
        latency_ms=10,
    )
    assert store.get_succeeded("blk:1:000", "ih1", "sh1", prompt_hash="ph_old") is not None
    assert store.get_succeeded("blk:1:000", "ih1", "sh1", prompt_hash="ph_new") is None
    store.close()

    # 2) REQ-09: AGY_UNAVAILABLE đơn lẻ không đặt cooldown 60s chặn block kế tiếp
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")
    calls = 0

    def transient_then_ok(argv, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return subprocess.CompletedProcess(argv, 1, b"", b"Temporary backend error")
        res = {"event": "result", "result": {"status": "SUCCESS", "response": '{"ok": true}'}}
        return subprocess.CompletedProcess(argv, 0, json.dumps(res).encode("utf-8"), b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", transient_then_ok)
    monkeypatch.setattr(agy_transport.time, "sleep", lambda _: None)
    t = AgyTransport("fake-agy.exe", timeout_s=15)
    raw, *_ = t.extract_raw("p", "s", {})
    assert raw == '{"ok": true}'
    assert calls == 2

    always_calls = 0

    def always_unavailable(argv, **kwargs):
        nonlocal always_calls
        always_calls += 1
        return subprocess.CompletedProcess(argv, 1, b"", b"Temporary backend error")

    monkeypatch.setattr(agy_transport.subprocess, "run", always_unavailable)
    with pytest.raises(AgyError, match="^AGY_UNAVAILABLE:"):
        t.extract_raw("p", "s", {})
    assert always_calls == 3
    # Đặt lại đồng hồ cooldown giả lập hết 2s (chứng minh không phải 60s)
    assert t.retry_after_monotonic - agy_transport.time.monotonic() <= 2.5

    # 3) REQ-11: replaces_local_id chỉ hợp lệ khi trỏ tới BuocCanhTac
    blk = _sample_block()
    blk["chunks"] = [blk["chunks"][0]]
    res_bad_rep = BlockExtractionResult.model_validate({
        "block_id": "blk:62:000",
        "page_id": 62,
        "entities": [{"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]}],
        "cultivation_steps": [{
            "local_id": "s1",
            "subject_local_id": "e1",
            "phase": "cham_soc",
            "summary": "Thay thế",
            "replaces_local_id": "e1",
            "evidence": [{"chunk_id": "u:62:0000", "quote": "ST25"}],
        }],
        "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "s1"]}],
    })
    errs = validate_block_extraction(res_bad_rep, blk)
    assert any("UNKNOWN_REPLACES_REF:s1->e1" in e for e in errs)


def test_block_extractor_gleaning_critic_revise_loop_and_monotonic_ratchet(tmp_path: Path):
    block = _sample_block()
    block["chunks"][1]["chunk_kind"] = "table_row_batch"  # Trigger selective gleaning

    class CritiquePort:
        model_name = "gemini-4-hydrogen-medium"

        def __init__(self) -> None:
            self.critique_calls = 0
            self.extract_calls = 0
            self.break_revision_span = False

        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, **kwargs):
            if "Adversarial Extraction Auditor" in system_prompt:
                self.critique_calls += 1
                if self.critique_calls == 1:
                    return json.dumps({
                        "verdict": "NEEDS_REVISION",
                        "missed_facts": [{
                            "chunk_id": "u:62:0001",
                            "fact_kind": "pesticide_guidance",
                            "description": "Thiếu hướng dẫn trừ bệnh đạo ôn bằng Beam 75WP",
                            "excerpt": "Beam 75WP (hoạt chất Tricyclazole)",
                        }],
                        "issues": [],
                        "coverage_gaps": [],
                    }, ensure_ascii=False), 50, 40, self.model_name
                return json.dumps({"verdict": "PASS"}, ensure_ascii=False), 30, 15, self.model_name

            self.extract_calls += 1
            if repair_context and ("auditor_critique" in repair_context or "QUOTE_AO" in repair_context):
                if self.break_revision_span:
                    # Simulate hallucinated quote -> must be rejected by monotonic ratchet!
                    bad_rev = {
                        "block_id": "blk:62:000",
                        "page_id": 62,
                        "schema_version": "wikicrop-v5.1",
                        "entities": [
                            {"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "QUOTE_AO"}]}
                        ],
                        "coverage": [
                            {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1"]},
                            {"chunk_id": "u:62:0001", "status": "NO_DOMAIN_FACT"},
                        ],
                    }
                    return json.dumps(bad_rev, ensure_ascii=False), 60, 40, kwargs.get("model_override") or self.model_name

                gleaned = {
                    "block_id": "blk:62:000",
                    "page_id": 62,
                    "schema_version": "wikicrop-v5.1",
                    "entities": [
                        {"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]},
                    ],
                    "trait_observations": [
                        {
                            "local_id": "o1",
                            "subject_local_id": "e1",
                            "trait_name": "Năng suất",
                            "trait_category": "yield_quality",
                            "gia_tri_min": 7.0,
                            "gia_tri_max": 8.0,
                            "raw_value": "7-8",
                            "unit_raw": "tấn/ha",
                            "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7-8 tấn/ha"}],
                        }
                    ],
                    "pesticide_guidances": [
                        {
                            "local_id": "p1",
                            "subject_local_id": "e1",
                            "target_pest_names": ["Bệnh đạo ôn"],
                            "product_names": ["Beam 75WP"],
                            "active_ingredient_names": ["Tricyclazole"],
                            "evidence": [{"chunk_id": "u:62:0001", "quote": "Beam 75WP (hoạt chất Tricyclazole)"}],
                        }
                    ],
                    "coverage": [
                        {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "o1"]},
                        {"chunk_id": "u:62:0001", "status": "COVERED", "extracted_ids": ["p1"]},
                    ],
                }
                return json.dumps(gleaned, ensure_ascii=False), 90, 80, kwargs.get("model_override") or self.model_name

            # Initial extraction intentionally misses p1
            initial = {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o1",
                        "subject_local_id": "e1",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 7.0,
                        "gia_tri_max": 8.0,
                        "raw_value": "7-8",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7-8 tấn/ha"}],
                    }
                ],
                "coverage": [
                    {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "o1"]},
                    {"chunk_id": "u:62:0001", "status": "PARTIAL"},
                ],
            }
            return json.dumps(initial, ensure_ascii=False), 70, 50, self.model_name

    # 1) Loop stops early once round 2 passes & preserves gleaned pesticide guidance
    port = CritiquePort()
    store = CheckpointStore(tmp_path / "glean_ckpt.sqlite")
    ext = BlockExtractor(transport=port, checkpoint_store=store, run_id="glean-test", max_critique_rounds=2)
    res, trace = ext.extract_block(block)
    assert len(res.pesticide_guidances) == 1
    assert len(trace["critique_rounds"]) == 2
    assert trace["critique_rounds"][0]["verdict"] == "NEEDS_REVISION"
    assert trace["critique_rounds"][0]["revision_accepted"] is True
    assert trace["critique_rounds"][1]["verdict"] == "PASS"

    # 2) Monotonic quality ratchet: invalid revised extraction keeps original valid o1 safely
    port2 = CritiquePort()
    port2.break_revision_span = True
    ext2 = BlockExtractor(transport=port2, run_id="ratchet-test", max_critique_rounds=1)
    res2, trace2 = ext2.extract_block(block)
    assert len(res2.trait_observations) == 1
    assert trace2["critique_rounds"][0]["revision_accepted"] is False
    store.close()


def test_stale_checkpoint_filtering_main_page_skip_and_two_stage_pass1_draft(tmp_path: Path):
    from wikicrop_kg.extract.extractor import compute_block_input_hash

    blk = _sample_block()
    blk["chunks"][1]["chunk_kind"] = "table_row_batch"
    ih_valid = compute_block_input_hash(blk)

    # 1) F-18: load_all_succeeded(valid_input_hashes=...) loại bỏ checkpoint cũ bị lệch input_hash
    store = CheckpointStore(tmp_path / "stale_ckpt.sqlite")
    store.save_record(
        block_id=blk["block_id"],
        page_id=blk["page_id"],
        run_id="old",
        input_hash="old_stale_hash",
        prompt_hash="ph",
        schema_hash="sh",
        pass_used="pass1",
        model_used="m",
        status="OK",
        result_dict={"block_id": blk["block_id"], "page_id": blk["page_id"]},
        trace_dict={},
        error_text=None,
        latency_ms=10,
    )
    assert len(store.load_all_succeeded()) == 1
    assert store.load_all_succeeded(valid_input_hashes={blk["block_id"]: ih_valid}) == []

    # 2) F-19: main_page short-circuit không gọi LLM (0 transport call)
    class NoCallPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, *args, **kwargs):
            raise AssertionError("main_page không được phép gọi LLM")

    main_blk = json.loads(json.dumps(blk))
    main_blk["block_id"] = "blk:1:000"
    main_blk["page_id"] = 1
    main_blk["context_card"]["page_type"] = "main_page"
    ext_skip = BlockExtractor(transport=NoCallPort(), checkpoint_store=store, run_id="skip-test", max_critique_rounds=1)
    res_skip, trace_skip = ext_skip.extract_block(main_blk)
    assert trace_skip.get("skipped_non_domain") is True
    assert len(res_skip.coverage) == len(main_blk["chunks"])

    # 3) F-19: checkpoint 2 nấc lưu PASS1_OK trước Critic -> đứt quota vẫn giữ được Pass 1 khi resume
    class QuotaOnCriticPort:
        model_name = "gemini-4-hydrogen-medium"
        pass1_calls = 0
        fail_critic = True

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            if "Adversarial Extraction Auditor" in system_prompt:
                if self.fail_critic:
                    raise AgyError("AGY_QUOTA_EXCEEDED: limit reached at critic")
                return json.dumps({"verdict": "PASS"}, ensure_ascii=False), 10, 10, self.model_name
            self.pass1_calls += 1
            out = {
                "block_id": blk["block_id"],
                "page_id": blk["page_id"],
                "schema_version": "wikicrop-v5.1",
                "entities": [{"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]}],
                "coverage": [
                    {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1"]},
                    {"chunk_id": "u:62:0001", "status": "NO_DOMAIN_FACT"},
                ],
            }
            return json.dumps(out, ensure_ascii=False), 50, 40, self.model_name

    qport = QuotaOnCriticPort()
    ext_draft = BlockExtractor(transport=qport, checkpoint_store=store, run_id="draft-test", max_critique_rounds=1)
    try:
        ext_draft.extract_block(blk)
        raise AssertionError("Expected AGY_QUOTA_EXCEEDED")
    except AgyError as exc:
        assert "AGY_QUOTA_EXCEEDED" in str(exc)

    assert qport.pass1_calls == 1
    assert store.get_pass1_draft(blk["block_id"], ih_valid, ext_draft.schema_hash, ext_draft.prompt_hash) is not None

    # Resume sau khi hết lỗi quota: dùng thẳng PASS1_OK, KHÔNG gọi lại Pass 1!
    qport.fail_critic = False
    _res_ok, trace_ok = ext_draft.extract_block(blk)
    assert qport.pass1_calls == 1
    assert trace_ok.get("resumed_from_pass1_draft") is True
    store.close()


def test_json_prose_extraction_and_error_classification():
    from wikicrop_kg.core.json_utils import strip_json_fences

    fenced = 'Here is the result: ```json\n{"x": [1, 2]}\n``` Thanks.'
    assert strip_json_fences(fenced) == '{"x": [1, 2]}'
    assert strip_json_fences('Answer follows: [1, {"x": "}"}] done') == '[1, {"x": "}"}]'
    assert not agy_transport._is_auth_error("The page includes login links for users")
    assert not agy_transport._is_quota_or_rate_limit("The server has capacity for more")
    assert agy_transport._is_auth_error("Authentication required")
    assert agy_transport._is_quota_or_rate_limit("HTTP 429 Too Many Requests")


def test_checkpoint_never_downgrades_ok_and_pass1_requires_prompt_hash(tmp_path: Path):
    store = CheckpointStore(tmp_path / "preserve.sqlite")
    common = {
        "block_id": "blk:1:0", "page_id": 1, "run_id": "r", "input_hash": "i",
        "prompt_hash": "p1", "schema_hash": "s", "pass_used": "pass1", "model_used": "m",
        "trace_dict": {}, "error_text": None, "latency_ms": 1,
    }
    store.save_record(**common, status="OK", result_dict={"good": True})
    # Cùng bộ 3 hash: tuyệt đối không hạ cấp OK sang FAILED hoặc PASS1_OK
    store.save_record(**common, status="FAILED", result_dict=None)
    assert store.get_succeeded("blk:1:0", "i", "s", prompt_hash="p1")["result"] == {"good": True}
    assert store._conn.execute("SELECT status FROM block_extractions WHERE block_id = 'blk:1:0'").fetchone()[0] == "OK"
    store.save_record(**common, status="PASS1_OK", result_dict={"draft": True})
    assert store._conn.execute("SELECT status FROM block_extractions WHERE block_id = 'blk:1:0'").fetchone()[0] == "OK"
    # Khi đổi prompt_hash: kết quả mới được phép ghi đè sạch bản OK cũ lỗi thời
    store.save_record(**{**common, "prompt_hash": "p2"}, status="FAILED", result_dict=None)
    assert store.get_succeeded("blk:1:0", "i", "s", prompt_hash="p1") is None
    assert store._conn.execute("SELECT status FROM block_extractions WHERE block_id = 'blk:1:0'").fetchone()[0] == "FAILED"
    assert store.get_pass1_draft("blk:1:0", "i", "s", "wrong") is None
    draft_common = {**common, "block_id": "blk:1:1"}
    store.save_record(**draft_common, status="PASS1_OK", result_dict={"draft": True})
    assert store.get_pass1_draft("blk:1:1", "i", "s", "wrong") is None
    assert store.get_pass1_draft("blk:1:1", "i", "s", "p1")["result"] == {"draft": True}

def test_transport_retries_timeout_without_global_cooldown_or_response_scanning(monkeypatch):
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")
    calls = 0

    def transient_timeout_then_success(argv, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise subprocess.TimeoutExpired(argv, 1)
        event = {"event": "result", "result": {"status": "SUCCESS", "response": '{"ok": true}'}}
        return subprocess.CompletedProcess(argv, 0, json.dumps(event).encode(), b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", transient_timeout_then_success)
    monkeypatch.setattr(agy_transport.time, "sleep", lambda _: None)
    raw, *_ = AgyTransport("fake-agy.exe", timeout_s=15).extract_raw("p", "s", {})
    assert raw == '{"ok": true}'
    assert calls == 2
    assert not agy_transport._unavailable_until


def test_real_repeated_table_values_are_not_treated_as_colspan():
    from wikicrop_kg.ingest.table_grid_normalizer import normalize_page_tables

    table = "{| class=wikitable\n! Item !! Status\n|-\n| A || C\u00f3 || C\u00f3\n|}"
    results, _stats = normalize_page_tables(table)
    assert results and any("C\u00f3" in batch.clean_text for batch in results[0].batches)


def test_inverted_trait_range_is_validation_error():
    from wikicrop_kg.extract.schemas import BlockExtractionResult
    from wikicrop_kg.extract.validation import validate_block_extraction

    block = _sample_block()
    result = BlockExtractionResult.model_validate({
        "block_id": block["block_id"], "page_id": block["page_id"],
        "entities": [{"local_id": "e1", "sub_label": "GiongCay", "ten": "ST25",
                      "evidence": [{"chunk_id": "u:62:0000", "quote": "ST25"}]}],
        "trait_observations": [{"local_id": "o1", "subject_local_id": "e1", "trait_name": "Yield",
                                "gia_tri_min": 9, "gia_tri_max": 4, "raw_value": "4-9",
                                "evidence": [{"chunk_id": "u:62:0000", "quote": "ST25"}]}],
        "coverage": [{"chunk_id": c["chunk_id"], "status": "COVERED"} for c in block["chunks"]],
    })
    assert any(err.startswith("INVERTED_VALUE_RANGE:o1") for err in validate_block_extraction(result, block))

def test_cancel_event_interrupts_backoff_retry(monkeypatch):
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")
    monkeypatch.setattr(agy_transport.time, "sleep", lambda _: None)

    class CancellingEvent:
        def __init__(self):
            self.checks = 0
            self.waited = []

        def is_set(self):
            self.checks += 1
            return self.checks > 1

        def wait(self, delay):
            self.waited.append(delay)
            return True

    def timeout_once(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 1)

    monkeypatch.setattr(agy_transport.subprocess, "run", timeout_once)
    with pytest.raises(AgyError, match="AGY_CANCELLED"):
        AgyTransport("fake-agy.exe", timeout_s=15).extract_raw(
            "p", "s", {}, cancel_event=CancellingEvent()
        )


def test_glean_repair_attempt_keeps_system_and_prior_context():
    from wikicrop_kg.extract.prompts import SYSTEM_GLEAN_REVISE

    class RecordingPort:
        provider_name = "recording"
        model_name = "test-model"

        def __init__(self):
            self.calls = []

        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, **kwargs):
            self.calls.append((system_prompt, repair_context))
            return "not valid json", 1, 1, self.model_name

    port = RecordingPort()
    extractor = BlockExtractor(transport=port, max_critique_rounds=0)
    trace = {"calls": [], "validation_errors": [], "repairs_used": 0}
    extractor._run_pass(
        _sample_block(), "test-model", "{}", trace,
        initial_repair_context='{"glean":"prior"}',
        initial_system_prompt="base system\n\n" + SYSTEM_GLEAN_REVISE,
    )

    assert len(port.calls) == 2
    repair_system, repair_context = port.calls[1]
    assert SYSTEM_GLEAN_REVISE in repair_system
    assert "prior_glean_context" in repair_context


def test_cli_extract_workers_parallel_cancels_on_quota(tmp_path: Path, monkeypatch):
    import threading

    from wikicrop_kg import cli

    stage1 = tmp_path / "stage1"
    stage1.mkdir()
    blocks_path = stage1 / "extraction_blocks.jsonl"
    blocks_path.write_text(
        "\n".join(
            json.dumps({**_sample_block(), "block_id": f"blk:{page_id}:000", "page_id": page_id,
                        "page_title": f"Page {page_id}"})
            for page_id in (62, 63)
        ) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "settings", type("Settings", (), {
        "data_dir": tmp_path, "checkpoint_db": tmp_path / "checkpoints.sqlite",
        "runs_dir": tmp_path / "runs",
    })())
    monkeypatch.setattr(cli, "AgyTransport", lambda **_kwargs: object())
    second_started = threading.Event()
    cancel_was_signalled = False

    def extract_block(_self, block, *, force=True, cancel_event=None):
        nonlocal cancel_was_signalled
        if block["page_id"] == 62:
            assert second_started.wait(2)
            raise AgyError("AGY_QUOTA_EXCEEDED: hit limit")
        second_started.set()
        cancel_was_signalled = cancel_event is not None and cancel_event.wait(5)
        raise AgyError("AGY_CANCELLED")

    monkeypatch.setattr(cli, "BlockExtractor", BlockExtractor)
    monkeypatch.setattr(cli.BlockExtractor, "extract_block", extract_block)
    exit_code = cli.main([
        "extract", "--workers", "2", "--run-id", "w2-cancel",
        "--critique-rounds", "0",
    ])

    assert exit_code != 0
    assert cancel_was_signalled is True


def test_cli_defaults_critique_rounds_3_and_glean_all_true(monkeypatch):
    from wikicrop_kg import cli

    captured: list[tuple[str, object]] = []

    def _rec_extract(args):
        captured.append(("extract", args))
        return 0

    def _rec_index(args):
        captured.append(("index", args))
        return 0

    def _rec_load(args):
        captured.append(("load-neo4j", args))
        return 0

    monkeypatch.setattr(cli, "_cmd_extract", _rec_extract)
    monkeypatch.setattr(cli, "_cmd_index", _rec_index)
    monkeypatch.setattr(cli, "_cmd_load_neo4j", _rec_load)

    assert cli.main(["extract"]) == 0
    assert captured[-1][1].critique_rounds == 3
    assert captured[-1][1].glean_all is True

    assert cli.main(["extract", "--selective-glean"]) == 0
    assert captured[-1][1].glean_all is False

    assert cli.main(["index"]) == 0
    assert captured[-1][1].critique_rounds == 3

    assert cli.main(["load-neo4j"]) == 0
    assert captured[-1][1].critique_rounds == 3


def test_critique_loop_accepts_entity_cleanup_and_partial_repair_without_dropping_yield():
    from wikicrop_kg.extract.extractor import BlockExtractor

    block = _sample_block()

    class CleanupCriticPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, **kwargs):
            if "auditor_critique" in (repair_context or ""):
                revised = {
                    "block_id": "blk:62:000",
                    "page_id": 62,
                    "schema_version": "wikicrop-v5.1",
                    "entities": [
                        {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]}
                    ],
                    "trait_observations": [
                        {
                            "local_id": "o1",
                            "subject_local_id": "e1",
                            "trait_name": "Năng suất",
                            "trait_category": "yield_quality",
                            "gia_tri_min": 7.0,
                            "gia_tri_max": 8.0,
                            "raw_value": "7-8",
                            "unit_raw": "tấn/ha",
                            "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7-8 tấn/ha"}],
                        }
                    ],
                    "coverage": [
                        {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "o1"]},
                        {"chunk_id": "u:62:0001", "status": "COVERED", "extracted_ids": ["e1"]},
                    ],
                }
                return json.dumps(revised, ensure_ascii=False), 40, 40, self.model_name
            if "current_extraction" in prompt:
                crit = {
                    "verdict": "NEEDS_REVISION",
                    "missed_facts": [],
                    "issues": [
                        {
                            "item_local_id": "e_junk",
                            "chunk_id": "u:62:0000",
                            "severity": "high",
                            "reason": "Xóa thực thể thừa 'vụ Đông Xuân' khỏi nhãn CayTrong.",
                        }
                    ],
                    "coverage_gaps": ["u:62:0001 đang để PARTIAL"],
                }
                return json.dumps(crit, ensure_ascii=False), 30, 30, self.model_name
            initial = {
                "block_id": "blk:62:000",
                "page_id": 62,
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]},
                    {"local_id": "e_junk", "sub_label": "CayTrong", "ten": "vụ Đông Xuân", "evidence": [{"chunk_id": "u:62:0000", "quote": "vụ Đông Xuân"}]},
                ],
                "trait_observations": [
                    {
                        "local_id": "o1",
                        "subject_local_id": "e1",
                        "trait_name": "Năng suất",
                        "trait_category": "yield_quality",
                        "gia_tri_min": 7.0,
                        "gia_tri_max": 8.0,
                        "raw_value": "7-8",
                        "unit_raw": "tấn/ha",
                        "evidence": [{"chunk_id": "u:62:0000", "quote": "năng suất 7-8 tấn/ha"}],
                    }
                ],
                "coverage": [
                    {"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1", "o1"]},
                    {"chunk_id": "u:62:0001", "status": "PARTIAL"},
                ],
            }
            return json.dumps(initial, ensure_ascii=False), 50, 40, self.model_name

    ext = BlockExtractor(transport=CleanupCriticPort(), run_id="cleanup-ratchet", max_critique_rounds=1)
    res, trace = ext.extract_block(block)
    assert [e.local_id for e in res.entities] == ["e1"]
    assert all(c.status == "COVERED" for c in res.coverage)
    assert trace["critique_rounds"][0]["revision_accepted"] is True


def test_locate_quote_punct_tolerance_and_multi_occurrence(tmp_path: Path):
    from wikicrop_kg.extract.checkpoint_store import CheckpointStore
    from wikicrop_kg.extract.extractor import BlockExtractor
    from wikicrop_kg.extract.validation import locate_quote_in_clean_text

    clean = "Nhiệt độ 20 - 30°C & cây “tốt”. Lúa A 5 tấn/ha. Lúa A 6 tấn/ha."
    m_dash = locate_quote_in_clean_text(clean, "20 – 30°C", occurrence_index=0)
    assert m_dash is not None and clean[m_dash[0] : m_dash[1]] == "20 - 30°C"

    m_quote = locate_quote_in_clean_text(clean, 'cây "tốt"', occurrence_index=0)
    assert m_quote is not None and clean[m_quote[0] : m_quote[1]] == "cây “tốt”"

    # Substring xuất hiện 2 lần: occurrence_index=1 trỏ đúng lần thứ 2; fallback an toàn khi unique
    m_occ0 = locate_quote_in_clean_text(clean, "Lúa A", occurrence_index=0)
    m_occ1 = locate_quote_in_clean_text(clean, "Lúa A", occurrence_index=1)
    assert m_occ0 is not None and m_occ1 is not None
    assert m_occ1[0] > m_occ0[0]
    assert locate_quote_in_clean_text(clean, "5 tấn/ha", occurrence_index=1) is None

    # CheckpointStore.save_record: giữ OK khi cùng bộ 3 hash, nhưng cho phép PASS1_OK ghi đè OK cũ khi đổi hash
    db_path = tmp_path / "ckpt_keep_ok.sqlite"
    store = CheckpointStore(db_path)
    blk = _sample_block()
    ok_payload = {
        "block_id": blk["block_id"],
        "page_id": 62,
        "schema_version": "wikicrop-v5.1",
        "entities": [{"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": "u:62:0000", "quote": "Giống lúa ST25"}]}],
        "coverage": [{"chunk_id": "u:62:0000", "status": "COVERED", "extracted_ids": ["e1"]}],
    }
    store.save_record(
        block_id=blk["block_id"],
        page_id=62,
        run_id="r1",
        input_hash="h_in",
        prompt_hash="p_old",
        schema_hash="s_old",
        pass_used="pass1",
        model_used="m",
        status="OK",
        result_dict=ok_payload,
        trace_dict={},
        error_text=None,
        latency_ms=10,
    )
    store.save_record(
        block_id=blk["block_id"],
        page_id=62,
        run_id="r2",
        input_hash="h_in",
        prompt_hash="p_old",
        schema_hash="s_old",
        pass_used="pass1",
        model_used="m",
        status="PASS1_OK",
        result_dict={"block_id": blk["block_id"], "page_id": 62},
        trace_dict={},
        error_text=None,
        latency_ms=10,
    )
    row_same = store._conn.execute(
        "SELECT status, prompt_hash FROM block_extractions WHERE block_id = ?",
        (blk["block_id"],),
    ).fetchone()
    assert row_same is not None and row_same[0] == "OK" and row_same[1] == "p_old"

    store.save_record(
        block_id=blk["block_id"],
        page_id=62,
        run_id="r3",
        input_hash="h_in",
        prompt_hash="p_new",
        schema_hash="s_new",
        pass_used="pass1",
        model_used="m",
        status="PASS1_OK",
        result_dict={"block_id": blk["block_id"], "page_id": 62},
        trace_dict={},
        error_text=None,
        latency_ms=10,
    )
    row = store._conn.execute(
        "SELECT status, prompt_hash FROM block_extractions WHERE block_id = ?",
        (blk["block_id"],),
    ).fetchone()
    assert row is not None and row[0] == "PASS1_OK" and row[1] == "p_new"
    store.close()

    # Critic ratchet: chấp nhận bản sửa khi giảm đúng trong phạm vi len(critique.issues) mà vẫn > 0
    blk_r = {
        "block_id": "blk:62:ratchet",
        "page_id": 62,
        "page_title": "Lúa ST25",
        "context_card": {"page_id": 62, "title": "Lúa ST25", "page_type": "taxon_or_crop", "infobox": {}},
        "rendered_prompt_text": "[CHUNK u:62:9000]\nGiống lúa ST25 trồng vụ Đông Xuân tại Sóc Trăng cho năng suất 7 tấn/ha, chiều cao 110 cm.",
        "chunks": [
            {
                "chunk_id": "u:62:9000",
                "order_index": 0,
                "chunk_kind": "prose_section",
                "heading_path": "KT",
                "clean_text": "Giống lúa ST25 trồng vụ Đông Xuân tại Sóc Trăng cho năng suất 7 tấn/ha, chiều cao 110 cm.",
            }
        ],
    }

    class DropWithinIssuesPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            import json as _json

            repair_ctx = str(kwargs.get("repair_context") or "")
            if "auditor_critique" in repair_ctx:
                return _json.dumps(
                    {
                        "block_id": "blk:62:ratchet",
                        "page_id": 62,
                        "schema_version": "wikicrop-v5.1",
                        "entities": [
                            {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": "u:62:9000", "quote": "Giống lúa ST25"}]},
                            {"local_id": "e2", "sub_label": "DiaDanh", "ten": "Sóc Trăng", "evidence": [{"chunk_id": "u:62:9000", "quote": "Sóc Trăng"}]},
                        ],
                        "trait_observations": [
                            {"local_id": "o1", "subject_local_id": "e1", "trait_name": "Năng suất", "trait_category": "yield_quality", "gia_tri_min": 7.0, "gia_tri_max": 7.0, "raw_value": "7", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:62:9000", "quote": "năng suất 7 tấn/ha"}]},
                        ],
                        "coverage": [{"chunk_id": "u:62:9000", "status": "COVERED", "extracted_ids": ["e1", "e2", "o1"]}],
                    },
                    ensure_ascii=False,
                ), 20, 20, self.model_name
            if "current_extraction" in prompt:
                return _json.dumps(
                    {
                        "verdict": "NEEDS_REVISION",
                        "missed_facts": [],
                        "issues": [
                            {"item_local_id": "e_j1", "chunk_id": "u:62:9000", "severity": "high", "reason": "e_j1 là mùa vụ"},
                            {"item_local_id": "o2", "chunk_id": "u:62:9000", "severity": "high", "reason": "o2 trùng/rác"},
                        ],
                        "coverage_gaps": [],
                    },
                    ensure_ascii=False,
                ), 10, 10, self.model_name
            return _json.dumps(
                {
                    "block_id": "blk:62:ratchet",
                    "page_id": 62,
                    "schema_version": "wikicrop-v5.1",
                    "entities": [
                        {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": "u:62:9000", "quote": "Giống lúa ST25"}]},
                        {"local_id": "e_j1", "sub_label": "CayTrong", "ten": "vụ Đông Xuân", "evidence": [{"chunk_id": "u:62:9000", "quote": "vụ Đông Xuân"}]},
                        {"local_id": "e_j2", "sub_label": "CayTrong", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": "u:62:9000", "quote": "Giống lúa ST25"}]},
                    ],
                    "trait_observations": [
                        {"local_id": "o1", "subject_local_id": "e1", "trait_name": "Năng suất", "trait_category": "yield_quality", "gia_tri_min": 7.0, "gia_tri_max": 7.0, "raw_value": "7", "unit_raw": "tấn/ha", "evidence": [{"chunk_id": "u:62:9000", "quote": "năng suất 7 tấn/ha"}]},
                        {"local_id": "o2", "subject_local_id": "e1", "trait_name": "Chiều cao cây", "trait_category": "agronomic_morphology", "gia_tri_min": 110.0, "gia_tri_max": 110.0, "raw_value": "110", "unit_raw": "cm", "evidence": [{"chunk_id": "u:62:9000", "quote": "chiều cao 110 cm"}]},
                    ],
                    "coverage": [{"chunk_id": "u:62:9000", "status": "COVERED", "extracted_ids": ["e1", "e_j1", "e_j2", "o1", "o2"]}],
                },
                ensure_ascii=False,
            ), 20, 20, self.model_name

    ext = BlockExtractor(transport=DropWithinIssuesPort(), run_id="ratchet-drop-v52", max_critique_rounds=1, glean_all_blocks=True)
    res, trace = ext.extract_block(blk_r)
    assert [e.local_id for e in res.entities] == ["e1", "e2"]
    assert trace["critique_rounds"][0]["revision_accepted"] is True


def test_v52_schemas_new_fields_and_legacy_backward_compat():
    from typing import get_args

    from wikicrop_kg.extract.schemas import BlockExtractionResult, DirectRelationType

    assert len(get_args(DirectRelationType)) == 22

    # Legacy checkpoint JSON without new v5.2 fields must still validate cleanly
    legacy = BlockExtractionResult.model_validate({
        "block_id": "blk:10:000",
        "page_id": 10,
        "entities": [
            {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giong A", "evidence": [{"chunk_id": "c1", "quote": "Giong A"}]}
        ],
        "trait_observations": [
            {
                "local_id": "o1",
                "subject_local_id": "e1",
                "trait_name": "Năng suất",
                "raw_value": "6",
                "evidence": [{"chunk_id": "c1", "quote": "Giong A"}],
            }
        ],
        "pesticide_guidances": [
            {"local_id": "p1", "subject_local_id": "e1", "evidence": [{"chunk_id": "c1", "quote": "Giong A"}]}
        ],
        "cultivation_steps": [
            {
                "local_id": "s1",
                "subject_local_id": "e1",
                "phase": "bon_phan",
                "summary": "Bón lót",
                "evidence": [{"chunk_id": "c1", "quote": "Giong A"}],
            }
        ],
    })
    assert legacy.trait_observations[0].comparison_type == "absolute"
    assert legacy.trait_observations[0].baseline_subject_name is None
    assert legacy.pesticide_guidances[0].contraindication_text is None
    assert legacy.cultivation_steps[0].avoid_input_names == []

    # New v5.2 fields populate accurately
    v52 = BlockExtractionResult.model_validate({
        "block_id": "blk:10:001",
        "page_id": 10,
        "entities": [
            {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giong B", "evidence": [{"chunk_id": "c1", "quote": "Giong B"}]}
        ],
        "trait_observations": [
            {
                "local_id": "o1",
                "subject_local_id": "e1",
                "trait_name": "Năng suất",
                "gia_tri_min": 20.0,
                "gia_tri_max": 20.0,
                "raw_value": "20%",
                "unit_raw": "%",
                "comparison_type": "relative_delta",
                "baseline_subject_name": "Giong Đối Chứng X",
                "evidence": [{"chunk_id": "c1", "quote": "vượt đối chứng X 20%"}],
            }
        ],
        "pesticide_guidances": [
            {
                "local_id": "p1",
                "subject_local_id": "e1",
                "contraindication_text": "Ngưng phun trước thu hoạch 14 ngày",
                "evidence": [{"chunk_id": "c1", "quote": "ngưng phun"}],
            }
        ],
        "cultivation_steps": [
            {
                "local_id": "s1",
                "subject_local_id": "e1",
                "phase": "bon_phan",
                "summary": "Không bón đạm giai đoạn chín",
                "avoid_input_names": ["Phân đạm", "Ure"],
                "evidence": [{"chunk_id": "c1", "quote": "không bón đạm"}],
            }
        ],
    })
    assert v52.trait_observations[0].comparison_type == "relative_delta"
    assert v52.trait_observations[0].baseline_subject_name == "Giong Đối Chứng X"
    assert v52.pesticide_guidances[0].contraindication_text == "Ngưng phun trước thu hoạch 14 ngày"
    assert v52.cultivation_steps[0].avoid_input_names == ["Phân đạm", "Ure"]


def test_gate1_coverage_duplicates_unknown_and_semantic_guards():
    from wikicrop_kg.extract.schemas import BlockExtractionResult
    from wikicrop_kg.extract.validation import validate_block_extraction

    block = {
        "block_id": "blk:99:000",
        "page_id": 99,
        "page_title": "Cây mẫu",
        "context_card": {"page_id": 99, "title": "Cây mẫu", "page_type": "taxon_or_crop", "infobox": {}},
        "chunks": [
            {
                "chunk_id": "u:99:0000",
                "chunk_kind": "prose_section",
                "heading_path": "Sinh thái",
                "clean_text": (
                    "Cây mẫu không chịu được ngập úng. "
                    "Giống không thích hợp đất phèn, nhưng rất thích hợp đất phù sa. "
                    "Nhiễm nhẹ bệnh A. Kháng bệnh B, hơi nhiễm bệnh C."
                ),
            }
        ],
    }

    bad = BlockExtractionResult.model_validate({
        "block_id": "blk:99:000",
        "page_id": 99,
        "entities": [
            {"local_id": "e_crop", "sub_label": "CayTrong", "ten": "Cây mẫu", "evidence": [{"chunk_id": "u:99:0000", "quote": "Cây mẫu"}]},
            {"local_id": "e_env", "sub_label": "DieuKienMoiTruong", "ten": "ngập úng", "evidence": [{"chunk_id": "u:99:0000", "quote": "ngập úng"}]},
            {"local_id": "e_pest_a", "sub_label": "SauBenh", "ten": "bệnh A", "evidence": [{"chunk_id": "u:99:0000", "quote": "bệnh A"}]},
        ],
        "direct_relations": [
            {
                "local_id": "r_tax",
                "source_local_id": "e_crop",
                "rel_type": "THUOC_PHAN_LOAI",
                "target_local_id": "e_env",
                "evidence": [{"chunk_id": "u:99:0000", "quote": "Cây mẫu"}],
            },
            {
                "local_id": "r_orig",
                "source_local_id": "e_crop",
                "rel_type": "CO_XUAT_XU_TU",
                "target_local_id": "e_env",
                "evidence": [{"chunk_id": "u:99:0000", "quote": "Cây mẫu"}],
            },
            {
                "local_id": "r_suit_bad",
                "source_local_id": "e_crop",
                "rel_type": "THICH_HOP_VOI",
                "target_local_id": "e_env",
                "evidence": [{"chunk_id": "u:99:0000", "quote": "Cây mẫu không chịu được ngập úng"}],
            },
            {
                "local_id": "r_khang_bad",
                "source_local_id": "e_crop",
                "rel_type": "KHANG",
                "target_local_id": "e_pest_a",
                "qualifier_text": "nhiễm nhẹ",
                "evidence": [{"chunk_id": "u:99:0000", "quote": "Nhiễm nhẹ bệnh A"}],
            },
        ],
        "coverage": [
            {"chunk_id": "u:99:0000", "status": "COVERED"},
            {"chunk_id": "u:99:0000", "status": "COVERED"},
            {"chunk_id": "u:99:9999", "status": "NO_DOMAIN_FACT"},
        ],
    })
    errs = validate_block_extraction(bad, block)
    assert any(e.startswith("INVALID_TAXONOMY_TARGET:r_tax->DieuKienMoiTruong") for e in errs)
    assert any(e.startswith("INVALID_ORIGIN_TARGET:r_orig->DieuKienMoiTruong") for e in errs)
    assert any(e.startswith("INVERTED_SUITABILITY_POLARITY:r_suit_bad") for e in errs)
    assert any(e.startswith("MILD_INFECTION_NOT_KHANG:r_khang_bad") for e in errs)
    assert any(e.startswith("DUPLICATE_COVERAGE_CHUNKS:['u:99:0000']") for e in errs)
    assert any(e.startswith("UNKNOWN_COVERAGE_CHUNKS:['u:99:9999']") for e in errs)

    # Contrast marker ("nhưng") on THICH_HOP_VOI and explicit resistance ("Kháng") on KHANG must pass
    good = BlockExtractionResult.model_validate({
        "block_id": "blk:99:000",
        "page_id": 99,
        "entities": [
            {"local_id": "e_crop", "sub_label": "CayTrong", "ten": "Cây mẫu", "evidence": [{"chunk_id": "u:99:0000", "quote": "Cây mẫu"}]},
            {"local_id": "e_env", "sub_label": "DieuKienMoiTruong", "ten": "đất phù sa", "evidence": [{"chunk_id": "u:99:0000", "quote": "đất phù sa"}]},
            {"local_id": "e_pest_b", "sub_label": "SauBenh", "ten": "bệnh B", "evidence": [{"chunk_id": "u:99:0000", "quote": "bệnh B"}]},
        ],
        "direct_relations": [
            {
                "local_id": "r_suit_ok",
                "source_local_id": "e_crop",
                "rel_type": "THICH_HOP_VOI",
                "target_local_id": "e_env",
                "qualifier_text": "thích hợp đất phù sa",
                "evidence": [{"chunk_id": "u:99:0000", "quote": "Giống không thích hợp đất phèn, nhưng rất thích hợp đất phù sa"}],
            },
            {
                "local_id": "r_khang_ok",
                "source_local_id": "e_crop",
                "rel_type": "KHANG",
                "target_local_id": "e_pest_b",
                "qualifier_text": "kháng bệnh B",
                "evidence": [{"chunk_id": "u:99:0000", "quote": "Kháng bệnh B, hơi nhiễm bệnh C"}],
            },
        ],
        "coverage": [{"chunk_id": "u:99:0000", "status": "COVERED"}],
    })
    assert validate_block_extraction(good, block) == []


def test_repair_preserves_full_auditor_critique_and_large_excerpt():
    from wikicrop_kg.extract.prompts import SYSTEM_GLEAN_REVISE

    long_raw = '{"bad": "' + ("x" * 60000) + '"}'
    critique_marker = "CRITICAL_AUDITOR_MARKER_END_" + ("z" * 1500)
    critique_obj = {
        "verdict": "NEEDS_REVISION",
        "missed_facts": [
            {
                "chunk_id": "u:62:0000",
                "fact_kind": "trait_observation",
                "description": critique_marker,
                "excerpt": "Giống lúa ST25",
            }
        ],
        "issues": [],
        "coverage_gaps": [],
    }

    # Case 1: >24KB raw output and <120KB initial_repair_context: nothing truncated
    big_current = {
        "block_id": "blk:62:000",
        "entities": [{"local_id": f"e{i}", "ten": "A" * 500} for i in range(60)],
    }
    glean_ctx_medium = json.dumps({"current_extraction": big_current, "auditor_critique": critique_obj}, ensure_ascii=False)
    assert len(glean_ctx_medium) > 24000

    class RecordingPort:
        model_name = "test-model"

        def __init__(self, first_raw: str):
            self.first_raw = first_raw
            self.calls: list[str | None] = []

        def extract_raw(self, prompt, system_prompt, schema, repair_context=None, **kwargs):
            self.calls.append(repair_context)
            return self.first_raw, 1, 1, self.model_name

    port1 = RecordingPort(long_raw)
    ext1 = BlockExtractor(transport=port1, max_critique_rounds=0)
    trace1 = {"calls": [], "validation_errors": [], "repairs_used": 0}
    ext1._run_pass(
        _sample_block(),
        "test-model",
        "{}",
        trace1,
        initial_repair_context=glean_ctx_medium,
        initial_system_prompt="base\n\n" + SYSTEM_GLEAN_REVISE,
    )
    repair_payload1 = json.loads(port1.calls[1])
    assert len(repair_payload1["previous_output_excerpt"]) == len(long_raw)
    parsed_pgc1 = json.loads(repair_payload1["prior_glean_context"])
    assert parsed_pgc1["auditor_critique"] == critique_obj

    # Case 2: >120KB initial_repair_context: auditor_critique stays 100% intact, only current_extraction is trimmed
    huge_current = {
        "block_id": "blk:62:000",
        "entities": [{"local_id": f"e{i}", "ten": "B" * 2000} for i in range(90)],
        "coverage": [{"chunk_id": f"c{i}", "status": "COVERED"} for i in range(50)],
    }
    glean_ctx_huge = json.dumps({"current_extraction": huge_current, "auditor_critique": critique_obj}, ensure_ascii=False)
    assert len(glean_ctx_huge) > 120000

    port2 = RecordingPort("invalid json")
    ext2 = BlockExtractor(transport=port2, max_critique_rounds=0)
    trace2 = {"calls": [], "validation_errors": [], "repairs_used": 0}
    ext2._run_pass(
        _sample_block(),
        "test-model",
        "{}",
        trace2,
        initial_repair_context=glean_ctx_huge,
        initial_system_prompt="base\n\n" + SYSTEM_GLEAN_REVISE,
    )
    repair_payload2 = json.loads(port2.calls[1])
    pgc2_str = repair_payload2["prior_glean_context"]
    assert len(pgc2_str) <= 120000
    parsed_pgc2 = json.loads(pgc2_str)
    assert parsed_pgc2["auditor_critique"] == critique_obj
    assert critique_marker in pgc2_str


def test_checkpoint_hash_overwrite_and_load_all_succeeded_prompt_hash(tmp_path: Path):
    store = CheckpointStore(tmp_path / "hash_overwrite.sqlite")
    base = {
        "block_id": "blk:1:0",
        "page_id": 1,
        "run_id": "r1",
        "input_hash": "ih1",
        "prompt_hash": "ph1",
        "schema_hash": "sh1",
        "pass_used": "pass1",
        "model_used": "m1",
        "trace_dict": {},
        "error_text": None,
        "latency_ms": 5,
    }
    store.save_record(**base, status="OK", result_dict={"v": 1})
    # Same 3 hashes: PASS1_OK and FAILED do not downgrade OK
    store.save_record(**base, status="PASS1_OK", result_dict={"v": "draft"})
    store.save_record(**base, status="FAILED", result_dict=None)
    assert store.get_succeeded("blk:1:0", "ih1", "sh1", prompt_hash="ph1")["result"] == {"v": 1}

    # Changing any of input_hash / schema_hash / prompt_hash lets PASS1_OK or FAILED overwrite stale OK
    store.save_record(**{**base, "input_hash": "ih2"}, status="PASS1_OK", result_dict={"v": "draft2"})
    assert store.get_pass1_draft("blk:1:0", "ih2", "sh1", "ph1")["result"] == {"v": "draft2"}
    # Same 3 hashes on PASS1_OK: FAILED does not downgrade PASS1_OK
    store.save_record(**{**base, "input_hash": "ih2"}, status="FAILED", result_dict=None)
    assert store.get_pass1_draft("blk:1:0", "ih2", "sh1", "ph1")["result"] == {"v": "draft2"}

    # Changing schema_hash lets FAILED overwrite stale OK
    store.save_record(**{**base, "block_id": "blk:1:1"}, status="OK", result_dict={"v": 2})
    store.save_record(**{**base, "block_id": "blk:1:1", "schema_hash": "sh2"}, status="FAILED", result_dict=None)
    assert store.get_succeeded("blk:1:1", "ih1", "sh1", prompt_hash="ph1") is None

    # load_all_succeeded filters by prompt_hash when passed, preserves compat when None
    store.save_record(**{**base, "block_id": "blk:2:0", "prompt_hash": "ph_a"}, status="OK", result_dict={"a": 1})
    store.save_record(**{**base, "block_id": "blk:2:1", "prompt_hash": "ph_b"}, status="OK", result_dict={"b": 2})
    all_ok = store.load_all_succeeded()
    assert {r["block_id"] for r in all_ok} == {"blk:2:0", "blk:2:1"}
    filtered_ok = store.load_all_succeeded(prompt_hash="ph_a")
    assert [r["block_id"] for r in filtered_ok] == ["blk:2:0"]
    store.close()


def test_agy_transport_retries_unavailable_3x_with_backoff_and_never_retries_fatal(monkeypatch):
    monkeypatch.setattr(agy_transport, "_unavailable_until", {})
    monkeypatch.setattr(agy_transport.shutil, "which", lambda _: "fake-agy.exe")
    sleeps: list[float] = []
    monkeypatch.setattr(agy_transport.time, "sleep", lambda s: sleeps.append(s))

    # 1) Retries AGY_UNAVAILABLE up to 3 attempts (backoffs 0.4s, 1.0s) and succeeds on 3rd attempt
    calls = 0

    def fail_twice_then_ok(argv, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= 2:
            return subprocess.CompletedProcess(argv, 1, b"", b"Transient 503 unavailable")
        res = {"event": "result", "result": {"status": "SUCCESS", "response": '{"ok": 3}'}}
        return subprocess.CompletedProcess(argv, 0, json.dumps(res).encode("utf-8"), b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", fail_twice_then_ok)
    t = AgyTransport("fake-agy.exe", timeout_s=15)
    raw, *_ = t.extract_raw("p", "s", {})
    assert raw == '{"ok": 3}'
    assert calls == 3
    assert sleeps == [0.4, 1.0]

    # 2) Respects cancel_event during AGY_UNAVAILABLE backoff
    class CancelDuringBackoff:
        def __init__(self) -> None:
            self.waits: list[float] = []

        def is_set(self) -> bool:
            return False

        def wait(self, delay: float) -> bool:
            self.waits.append(delay)
            return True

    cancel_calls = 0

    def always_unavail(argv, **kwargs):
        nonlocal cancel_calls
        cancel_calls += 1
        return subprocess.CompletedProcess(argv, 1, b"", b"Backend unavailable")

    monkeypatch.setattr(agy_transport.subprocess, "run", always_unavail)
    ev = CancelDuringBackoff()
    with pytest.raises(AgyError, match="^AGY_CANCELLED$"):
        t.extract_raw("p", "s", {}, cancel_event=ev)
    assert cancel_calls == 1
    assert ev.waits == [0.4]

    # 3) Never retries AGY_AUTH_REQUIRED, AGY_QUOTA_EXCEEDED, AGY_TOOL_ATTEMPT, AGY_CANCELLED
    for mode, expected_err in (
        ("auth", "^AGY_AUTH_REQUIRED$"),
        ("quota", "^AGY_QUOTA_EXCEEDED:"),
        ("tool", "^AGY_TOOL_ATTEMPT$"),
    ):
        monkeypatch.setattr(agy_transport, "_unavailable_until", {})
        fatal_calls = 0

        def fatal_run(argv, *, _mode=mode, **kwargs):
            nonlocal fatal_calls
            fatal_calls += 1
            if _mode == "auth":
                return subprocess.CompletedProcess(argv, 1, b"", b"Authentication required")
            if _mode == "quota":
                return subprocess.CompletedProcess(argv, 1, b"", b"HTTP 429 Too Many Requests")
            ev_tool = {"event": "step_update", "step_update": {"step_type": "tool"}}
            ev_res = {"event": "result", "result": {"status": "SUCCESS", "response": "{}"}}
            out = "\n".join(json.dumps(x) for x in (ev_tool, ev_res)).encode("utf-8")
            return subprocess.CompletedProcess(argv, 0, out, b"")

        monkeypatch.setattr(agy_transport.subprocess, "run", fatal_run)
        with pytest.raises(AgyError, match=expected_err):
            t.extract_raw("p", "s", {})
        assert fatal_calls == 1

    class PresetCancel:
        def is_set(self) -> bool:
            return True

        def wait(self, delay: float) -> bool:
            return True

    preset_calls = 0

    def should_not_run(argv, **kwargs):
        nonlocal preset_calls
        preset_calls += 1
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    monkeypatch.setattr(agy_transport.subprocess, "run", should_not_run)
    with pytest.raises(AgyError, match="^AGY_CANCELLED$"):
        t.extract_raw("p", "s", {}, cancel_event=PresetCancel())
    assert preset_calls == 0


def test_cli_schema_hash_matches_extractor_and_loads_glean_modes(tmp_path: Path):
    from wikicrop_kg import cli
    from wikicrop_kg.core.json_utils import content_hash
    from wikicrop_kg.extract.checkpoint_store import CheckpointStore
    from wikicrop_kg.extract.extractor import BlockExtractor, build_block_payload

    cli_sh, cli_ph = cli._current_schema_and_prompt_hashes()
    assert cli_ph is None
    assert cli_sh and len(cli_sh) == 64

    store = CheckpointStore(tmp_path / "ckpt_cli_sync.sqlite")
    blk1 = {**_sample_block(), "block_id": "blk:62:g1"}
    blk2 = {**_sample_block(), "block_id": "blk:62:g2"}

    class MinimalOkPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            if "current_extraction" in prompt:
                return json.dumps({"verdict": "PASS", "missed_facts": [], "issues": [], "coverage_gaps": []}), 5, 5, self.model_name
            obj = json.loads(prompt)
            cids = obj["chunk_ids"]
            return json.dumps({
                "block_id": obj["block_id"],
                "page_id": obj["page_id"],
                "schema_version": "wikicrop-v5.1",
                "coverage": [{"chunk_id": cid, "status": "NO_DOMAIN_FACT"} for cid in cids],
            }), 10, 10, self.model_name

    ext_all = BlockExtractor(transport=MinimalOkPort(), checkpoint_store=store, max_critique_rounds=3, glean_all_blocks=True)
    ext_sel = BlockExtractor(transport=MinimalOkPort(), checkpoint_store=store, max_critique_rounds=0, glean_all_blocks=False)
    assert ext_all.schema_hash == cli_sh
    assert ext_sel.schema_hash == cli_sh
    ext_all.extract_block(blk1)
    ext_sel.extract_block(blk2)

    valid_ih = {
        blk1["block_id"]: content_hash(build_block_payload(blk1)),
        blk2["block_id"]: content_hash(build_block_payload(blk2)),
    }
    loaded = store.load_all_succeeded(valid_input_hashes=valid_ih, schema_hash=cli_sh, prompt_hash=cli_ph)
    assert [r["block_id"] for r in loaded] == ["blk:62:g1", "blk:62:g2"]
    assert store.load_all_succeeded(valid_input_hashes=valid_ih, schema_hash="0" * 64, prompt_hash=cli_ph) == []
    store.close()


def test_extract_copy_paste_shortcircuit_midglean_resume_bidi_and_critic_prompt(tmp_path: Path):
    from wikicrop_kg.extract.agy_transport import AgyError
    from wikicrop_kg.extract.checkpoint_store import CheckpointStore
    from wikicrop_kg.extract.extractor import BlockExtractor, compute_block_input_hash
    from wikicrop_kg.extract.prompts import SYSTEM_BLOCK_CRITIC, SYSTEM_EXTRACT
    from wikicrop_kg.extract.validation import locate_quote_in_clean_text

    # 1) Bidi invisible chars (\u200e/\u200f) stripped symmetrically in Gate 1 & prompts include new rules
    loc_bidi = locate_quote_in_clean_text("Cây lúa\u200e đạt 7 tấn/ha.", "Cây lúa\u200f đạt 7 tấn/ha")
    assert loc_bidi is not None
    assert "variety_subgroup" in SYSTEM_EXTRACT and "PhanNhomGiong" in SYSTEM_EXTRACT
    assert "avoid_input_names" in SYSTEM_BLOCK_CRITIC and "NHAY_CAM_VOI" in SYSTEM_BLOCK_CRITIC and "comparison_type" in SYSTEM_BLOCK_CRITIC

    # 2) Short-circuit deterministic for source_copy_paste_mismatch without calling LLM
    class ShouldNotCallPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, *args, **kwargs):
            raise AssertionError("source_copy_paste_mismatch must skip LLM calls")

    store = CheckpointStore(tmp_path / "ckpt_midglean.sqlite")
    cp_blk = {
        **_sample_block(),
        "block_id": "blk:245:000",
        "page_id": 245,
        "page_title": "Mía VN08-270",
        "context_card": {
            "page_id": 245,
            "title": "Mía VN08-270",
            "page_type": "taxon_or_crop",
            "flags": ["source_copy_paste_mismatch"],
            "infobox": {},
        },
    }
    ext_cp = BlockExtractor(transport=ShouldNotCallPort(), checkpoint_store=store, max_critique_rounds=3, glean_all_blocks=True)
    res_cp, trace_cp = ext_cp.extract_block(cp_blk)
    assert trace_cp.get("skipped_copy_paste_mismatch") is True
    assert all(c.status == "NO_DOMAIN_FACT" for c in res_cp.coverage)

    # 3) Save progress after accepted Glean round 1 and resume from round 2 after quota interruption
    blk = _sample_block()
    cids = [c["chunk_id"] for c in blk["chunks"]]
    base_clean = blk["chunks"][0]["clean_text"]
    first_word = base_clean.split()[0]

    class MidGleanFailPort:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            repair_ctx = str(kwargs.get("repair_context") or "")
            if "auditor_critique" in repair_ctx:
                return json.dumps({
                    "block_id": blk["block_id"],
                    "page_id": blk["page_id"],
                    "schema_version": "wikicrop-v5.1",
                    "entities": [
                        {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": cids[0], "quote": first_word}]},
                        {"local_id": "e2", "sub_label": "TinhTrang", "ten": "Năng suất", "evidence": [{"chunk_id": cids[0], "quote": first_word}]},
                    ],
                    "coverage": [{"chunk_id": cid, "status": "COVERED"} for cid in cids],
                }), 20, 20, self.model_name
            if "current_extraction" in prompt:
                cur_obj = json.loads(prompt)
                if len(cur_obj["current_extraction"]["entities"]) >= 2:
                    raise AgyError("AGY_QUOTA_EXCEEDED: limit during round 2")
                return json.dumps({
                    "verdict": "NEEDS_REVISION",
                    "missed_facts": [{"chunk_id": cids[0], "fact_kind": "entity", "description": "Bổ sung thực thể e2", "excerpt": first_word}],
                    "issues": [],
                    "coverage_gaps": [],
                }), 10, 10, self.model_name
            return json.dumps({
                "block_id": blk["block_id"],
                "page_id": blk["page_id"],
                "schema_version": "wikicrop-v5.1",
                "entities": [
                    {"local_id": "e1", "sub_label": "GiongCay", "ten": "Giống lúa ST25", "evidence": [{"chunk_id": cids[0], "quote": first_word}]},
                ],
                "coverage": [{"chunk_id": cid, "status": "COVERED"} for cid in cids],
            }), 15, 15, self.model_name

    ext_fail = BlockExtractor(transport=MidGleanFailPort(), checkpoint_store=store, max_critique_rounds=2, glean_all_blocks=True)
    with pytest.raises(AgyError, match="AGY_QUOTA_EXCEEDED"):
        ext_fail.extract_block(blk)

    draft = store.get_pass1_draft(blk["block_id"], compute_block_input_hash(blk), ext_fail.schema_hash, ext_fail.prompt_hash)
    assert draft is not None and draft["trace"]["completed_critique_rounds"] == 1
    assert len(draft["result"]["entities"]) == 2

    resumed_calls: list[str] = []

    class ResumeRound2Port:
        model_name = "gemini-4-hydrogen-medium"

        def extract_raw(self, prompt, system_prompt, schema, **kwargs):
            resumed_calls.append(prompt[:40])
            assert "current_extraction" in prompt
            cur_obj = json.loads(prompt)
            assert len(cur_obj["current_extraction"]["entities"]) == 2
            return json.dumps({"verdict": "PASS", "missed_facts": [], "issues": [], "coverage_gaps": []}), 10, 10, self.model_name

    ext_res = BlockExtractor(transport=ResumeRound2Port(), checkpoint_store=store, max_critique_rounds=2, glean_all_blocks=True)
    final_res, final_trace = ext_res.extract_block(blk)
    assert len(resumed_calls) == 1
    assert final_trace["resumed_from_pass1_draft"] is True
    assert final_trace["completed_critique_rounds"] == 1
    assert len(final_res.entities) == 2
    assert store.count_ok_records(valid_input_hashes={blk["block_id"]: compute_block_input_hash(blk)}, schema_hash=ext_res.schema_hash) == 1
    store.close()


def test_validate_block_extraction_rejects_untargeted_pesticide_flag_false():
    from wikicrop_kg.extract.schemas import BlockExtractionResult
    from wikicrop_kg.extract.validation import validate_block_extraction

    blk = {
        "block_id": "blk:999:000",
        "page_id": 999,
        "page_title": "Bưởi",
        "chunks": [
            {"chunk_id": "u:999:0000", "clean_text": "Phun thuốc phòng trừ bệnh virut hoặc chống rụng trái bằng NAA."},
        ],
    }
    base_entities = [
        {"local_id": "e1", "sub_label": "CayTrong", "ten": "Bưởi", "evidence": [{"chunk_id": "u:999:0000", "quote": "Phun thuốc"}]},
    ]
    res_no_pest = BlockExtractionResult.model_validate({
        "block_id": "blk:999:000",
        "page_id": 999,
        "entities": base_entities,
        "pesticide_guidances": [
            {
                "local_id": "p1",
                "subject_local_id": "e1",
                "target_pest_names": [],
                "active_ingredient_names": ["NAA"],
                "generic_untargeted": False,
                "evidence": [{"chunk_id": "u:999:0000", "quote": "chống rụng trái bằng NAA"}],
            },
        ],
        "coverage": [{"chunk_id": "u:999:0000", "status": "COVERED", "extracted_ids": ["e1", "p1"]}],
    })
    errs1 = validate_block_extraction(res_no_pest, blk)
    assert "UNTARGETED_PESTICIDE_FLAG_FALSE:p1" in errs1

    res_no_mat = BlockExtractionResult.model_validate({
        "block_id": "blk:999:000",
        "page_id": 999,
        "entities": base_entities,
        "pesticide_guidances": [
            {
                "local_id": "p2",
                "subject_local_id": "e1",
                "target_pest_names": ["bệnh virut"],
                "product_names": [],
                "active_ingredient_names": [],
                "generic_untargeted": False,
                "evidence": [{"chunk_id": "u:999:0000", "quote": "phòng trừ bệnh virut"}],
            },
        ],
        "coverage": [{"chunk_id": "u:999:0000", "status": "COVERED", "extracted_ids": ["e1", "p2"]}],
    })
    errs2 = validate_block_extraction(res_no_mat, blk)
    assert "UNTARGETED_PESTICIDE_FLAG_FALSE:p2" in errs2

    res_ok = BlockExtractionResult.model_validate({
        "block_id": "blk:999:000",
        "page_id": 999,
        "entities": base_entities,
        "pesticide_guidances": [
            {
                "local_id": "p3",
                "subject_local_id": "e1",
                "target_pest_names": ["bệnh virut"],
                "product_names": [],
                "active_ingredient_names": [],
                "generic_untargeted": True,
                "evidence": [{"chunk_id": "u:999:0000", "quote": "phòng trừ bệnh virut"}],
            },
        ],
        "coverage": [{"chunk_id": "u:999:0000", "status": "COVERED", "extracted_ids": ["e1", "p3"]}],
    })
    assert validate_block_extraction(res_ok, blk) == []
