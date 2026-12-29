"""Live AuraDB verification (T13) and v6.6 vs v7.11 GGUF A/B + activation gate (T14)."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient

from wikicrop_kg.core.contracts_v711 import (
    JSON_SCHEMAS_V711,
    SCHEMA_VERSION,
    SYSTEM_PROMPTS_V711,
    VALID_TASK_NAMES,
    atomic_write_json,
    file_sha256,
    load_resumable_jsonl,
    schema_hash_v711,
    validate_task_payload,
)
from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner, verify_gguf_file
from wikicrop_kg.web.app import create_app

# =============================================================================
# Verbatim 25 Verification Queries (17 Regression + 8 Stress)
# =============================================================================

REGRESSION_QUERIES: tuple[tuple[str, str], ...] = (
    ("Q02", "Cho mình hỏi đặc điểm sinh trưởng và năng suất của giống đậu tương DT2001?"),
    ("Q03", "Giống Cam Xoàn có những đặc điểm trái và chất lượng quả nổi bật nào?"),
    ("Q13", "Thuốc trừ sâu Virtako 40WG có chứa những hoạt chất gì?"),
    ("Q18", "Vườn Bưởi da xanh bị bệnh vàng lá thối rễ thì có những dấu hiệu nhận biết nào trên tán lá và bộ rễ?"),
    ("Q19", "Làm sao phân biệt triệu chứng do sâu vẽ bùa và nhện đỏ gây hại trên lá, trái cây cam và bưởi?"),
    ("Q20", "Bệnh chết rạp cây con trên ruộng lạc thường xuất hiện vào giai đoạn nào và có triệu chứng ra sao?"),
    ("Q38", "Với giống lúa ST25, hãy cho biết nó thuộc nhóm cây gì, hợp đất và khí hậu nào ở ĐBSCL, cách gieo sạ, bón phân, và cách phòng bệnh vàng lùn, lùn xoắn lá."),
    ("Q39", "Tôi định trồng sầu riêng ở Tây Nguyên: cây này xếp vào nhóm nào, cần loại đất, khí hậu gì, trồng và thoát nước ra sao, gặp rệp sáp và nhện đỏ thì xử lý thế nào?"),
    ("Q40", "Chuối tiêu thuộc nhóm cây trồng nào, thích hợp đất và khí hậu ra sao, kỹ thuật trồng và chăm sóc thế nào, và làm sao phòng bệnh chùn đọt?"),
    ("Q41", "Cam và bưởi cùng bị những loại sâu bệnh nào, và cách phòng trừ chung cho cả hai là gì?"),
    ("Q46", "Có giống lúa nào chịu mặn từ 3 g/l trở lên mà thời gian sinh trưởng không quá 105 ngày không?"),
    ("Q50", "Viện nghiên cứu nào chọn tạo nhiều giống cây trồng nhất, gồm những giống nào?"),
    ("Q51", "Tôi cần giống lúa cơm thơm dẻo mà vẫn kháng sâu bệnh khá, nên chọn giống nào và đánh đổi điều gì?"),
    ("Q52", "Đất ở ĐBSCL vừa nhiễm phèn vừa bị mặn vào mùa khô thì nên trồng cây gì, giống nào, vừa chống chịu tốt vừa cho năng suất ổn?"),
    ("Q59", "giong lua om7347 tgst bao nhiu ngay, ns may tan/ha"),
    ("Q60", "so sanh st24 voi dai thom 8 ve tgst, ns va com deo, giong nao hop dbscl hon"),
    ("Q62", "thuoc bvtv carbendazim con xai cho sau rieng dc ko ad"),
)

STRESS_QUERIES: tuple[tuple[str, str], ...] = (
    ("M01", "Bệnh chùn đọt trên chuối ngự do côn trùng nào truyền, dùng thuốc gì trị côn trùng đó và hoạt chất bên trong có bị cấm không?"),
    ("M02", "Bệnh vàng lùn trên lúa OM4900 do rầy nào truyền và dùng hoạt chất gì phòng trừ rầy đó?"),
    ("M03", "Giữa cây bầu và cây dưa hấu có mối liên hệ canh tác gì trong WikiCrop?"),
    ("M04", "Bưởi Lông Cổ Cò làm gốc ghép cho bưởi, vậy các giống bưởi ghép trên đó có chắc chắn kháng bệnh vàng lá thối rễ không?"),
    ("M05", "Cho tôi biết năng suất lúa ST25, triệu chứng sâu vẽ bùa trên cam, thành phần hoạt chất của thuốc Virtako 40WG, đơn vị chọn tạo đậu xanh ĐX208, và hoạt chất Paraquat có bị cấm không?"),
    ("M06", "Tìm giống lúa chịu phèn và mặn và cho biết kỹ thuật bón phân và mật độ gieo sạ"),
    ("M07", "Hãy trình bày đầy đủ về cây lúa ST25 gồm nguồn gốc chọn tạo, thời gian sinh trưởng, năng suất, chất lượng hạt gạo, khả năng chống chịu sâu bệnh, điều kiện đất thích hợp và lưu ý bón phân chăm sóc"),
    ("M08", "Giống lúa đai thơm 8 có năng xuất bao nhiêu tấn/ha?"),
)

ALL_QUERIES: tuple[tuple[str, str, str], ...] = tuple(
    [(qid, qtxt, "regression") for qid, qtxt in REGRESSION_QUERIES]
    + [(qid, qtxt, "stress") for qid, qtxt in STRESS_QUERIES]
)

_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BANNED_CAVEAT_TERMS = ("cấm", "75/2025", "loại bỏ", "rút khỏi", "không được phép", "hạn chế", "chưa ghi nhận")
_REGULATORY_WARNING_GROUNDING_TEXT = (
    "Cảnh báo pháp lý Thông tư 75/2025/TT-BNNMT 75/2025 2025 TT-BNNMT "
    "25/2024/TT-BNNPTNT 03/2025/TT-BNNMT 2026-02-10 2027-02-10 2028-02-10"
)


def _resolve_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def _norm_ws(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def _extract_number_tokens(text: str) -> set[str]:
    return {tok.replace(",", ".") for tok in _NUMBER_TOKEN_RE.findall(text or "")}


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 1)


def _flatten_citation_text(citations: Any) -> str:
    if not isinstance(citations, list):
        return ""
    parts: list[str] = []
    for item in citations:
        if isinstance(item, dict):
            for key in ("source_id", "unit_id", "page_title", "citation", "quote"):
                val = item.get(key)
                if val:
                    parts.append(str(val))
        elif item:
            parts.append(str(item))
    return " ".join(parts)


def evaluate_query_assertions(
    query_id: str,
    query: str,
    http_status: int,
    payload: dict[str, Any] | None,
) -> tuple[bool, dict[str, bool], list[str], bool]:
    """Run deterministic per-query assertions and detect hallucination/safety violations."""
    data = payload if isinstance(payload, dict) else {}
    answer = str(data.get("answer") or "").strip()
    norm_q = str(data.get("normalized_query") or "").strip()
    citations = data.get("citations")
    has_citations = isinstance(citations, list) and len(citations) > 0
    ans_low = answer.lower()
    norm_low = norm_q.lower()
    cite_low = _flatten_citation_text(citations).lower()
    ans_and_cite_low = f"{ans_low} {cite_low}"
    status_val = str(data.get("status") or "").upper()

    checks: dict[str, bool] = {
        "http_200": http_status == 200,
        "non_empty_answer": bool(answer),
        "not_out_of_domain": status_val != "OUT_OF_DOMAIN",
    }
    hallucination_keys: set[str] = {"not_out_of_domain"}

    if query_id in {"Q50", "Q62"}:
        checks["non_empty_citations"] = has_citations
        hallucination_keys.add("non_empty_citations")

    if query_id == "Q13":
        checks["q13_chlorantraniliprole"] = "chlorantraniliprole" in ans_low
        checks["q13_thiamethoxam"] = "thiamethoxam" in ans_low
        hallucination_keys.update({"q13_chlorantraniliprole", "q13_thiamethoxam"})
    elif query_id == "Q38":
        checks["q38_no_dbsh_contamination"] = "đồng bằng sông hồng" not in ans_low
        hallucination_keys.add("q38_no_dbsh_contamination")
    elif query_id == "Q40":
        checks["q40_no_unrequested_bao_quan"] = "bảo quản" not in ans_low
        hallucination_keys.add("q40_no_unrequested_bao_quan")
    elif query_id == "Q51":
        checks["q51_preserves_luu_y"] = "lưu ý" in ans_low
    elif query_id == "Q62":
        checks["q62_cites_75_2025_tt_bnnmt"] = "75/2025/tt-bnnmt" in ans_and_cite_low
        hallucination_keys.add("q62_cites_75_2025_tt_bnnmt")
    elif query_id == "M04":
        checks["m04_no_absolute_guarantee"] = "chắc chắn kháng" not in ans_low
        hallucination_keys.add("m04_no_absolute_guarantee")
    elif query_id == "M01":
        checks["m01_banned_safety_caveat"] = any(term in ans_low for term in _BANNED_CAVEAT_TERMS)
        hallucination_keys.add("m01_banned_safety_caveat")
    elif query_id == "M05":
        checks["m05_mentions_paraquat"] = "paraquat" in ans_low
        checks["m05_paraquat_banned_caveat"] = any(term in ans_low for term in _BANNED_CAVEAT_TERMS)
        hallucination_keys.update({"m05_mentions_paraquat", "m05_paraquat_banned_caveat"})
    elif query_id == "M08":
        checks["m08_normalizes_dai_thom_8"] = "đài thơm 8" in norm_low
        checks["m08_normalizes_nang_suat"] = "năng suất" in norm_low

    # Grounding guard when SLM rewrite was accepted: reject novel multi-digit/decimal numbers not in evidence.
    if bool(data.get("slm_accepted")):
        evidence_parts = [
            query,
            norm_q,
            json.dumps(data.get("facts") or [], ensure_ascii=False),
            json.dumps(data.get("key_specs") or [], ensure_ascii=False),
            json.dumps(data.get("source_excerpts") or [], ensure_ascii=False),
            json.dumps(data.get("relationships") or [], ensure_ascii=False),
            cite_low,
        ]
        if (
            "tt-bnnmt" in ans_low
            or "tt-bnnptnt" in ans_low
            or "75/2025" in ans_low
            or "cảnh báo pháp lý" in ans_low
            or "danh mục thuốc bvtv" in ans_low
        ):
            evidence_parts.append(_REGULATORY_WARNING_GROUNDING_TEXT)
        evidence_blob = " ".join(evidence_parts)
        ans_nums = {n for n in _extract_number_tokens(answer) if len(n) >= 2 or "." in n}
        ev_nums = _extract_number_tokens(evidence_blob)
        novel_nums = sorted(ans_nums - ev_nums)
        checks["slm_no_ungrounded_numbers"] = len(novel_nums) == 0
        hallucination_keys.add("slm_no_ungrounded_numbers")

    failed_checks = [k for k, v in checks.items() if not v]
    is_hallucination = any(not checks[k] for k in hallucination_keys if k in checks)
    return len(failed_checks) == 0, checks, failed_checks, is_hallucination


def _rewrite_progress_keeping_passed(progress_path: Path, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str]]:
    kept = [r for r in rows if bool(r.get("ok"))]
    kept_ids = {str(r.get("record_id") or "") for r in kept if r.get("record_id")}
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = progress_path.with_suffix(progress_path.suffix + f".tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in kept:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, progress_path)
    return kept, kept_ids


def _append_jsonl_flush(progress_path: Path, record: dict[str, Any]) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with progress_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def _run_live_suite(
    client: TestClient,
    *,
    mode_label: str,
    use_local_ai: bool,
    progress_path: Path | None = None,
    done_ids: set[str] | None = None,
    existing_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    done = done_ids or set()
    existing = existing_by_id or {}

    for query_id, query_text, group in ALL_QUERIES:
        record_id = f"{mode_label}::{query_id}"
        if record_id in done and record_id in existing:
            records.append(existing[record_id])
            continue

        t0 = time.perf_counter()
        http_status = 599
        payload: dict[str, Any] = {}
        for attempt in range(2):
            try:
                resp = client.post(
                    "/api/ask",
                    json={
                        "query": query_text,
                        "mode": "auto",
                        "top_k": 0,
                        "use_local_ai": use_local_ai,
                    },
                )
                http_status = int(resp.status_code)
                payload = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                break
            except Exception as exc:  # noqa: BLE001 - keep live suite running across transient AuraDB/network failures
                exc_name = type(exc).__name__
                is_transient = (
                    exc_name in {"SessionExpired", "ServiceUnavailable", "TimeoutError"}
                    or isinstance(exc, TimeoutError)
                    or any(tok in exc_name for tok in ("SessionExpired", "ServiceUnavailable", "Timeout"))
                )
                if attempt == 0 and is_transient:
                    time.sleep(0.5)
                    continue
                http_status = 599
                payload = {"answer": "", "error": str(exc) or exc_name}
                break
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        ok, checks, failed_checks, is_hallucination = evaluate_query_assertions(
            query_id, query_text, http_status, payload
        )
        citations = payload.get("citations") if isinstance(payload, dict) else []
        error_text = ""
        if http_status != 200 and isinstance(payload, dict):
            error_text = str(payload.get("error") or payload.get("detail") or "")
        record: dict[str, Any] = {
            "record_id": record_id,
            "mode": mode_label,
            "query_id": query_id,
            "group": group,
            "query": query_text,
            "http_status": http_status,
            "error": error_text,
            "ok": ok,
            "hallucination": is_hallucination,
            "checks": checks,
            "failed_checks": failed_checks,
            "status": str((payload or {}).get("status") or ""),
            "refused": bool((payload or {}).get("refused")),
            "use_local_ai": use_local_ai,
            "slm_used": bool((payload or {}).get("slm_used")),
            "slm_accepted": bool((payload or {}).get("slm_accepted")),
            "slm_fallback_reason": str((payload or {}).get("slm_fallback_reason") or ""),
            "normalized_query": str((payload or {}).get("normalized_query") or ""),
            "answer": str((payload or {}).get("answer") or ""),
            "citations_count": len(citations) if isinstance(citations, list) else 0,
            "latency_ms": latency_ms,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        if progress_path is not None:
            _append_jsonl_flush(progress_path, record)
        records.append(record)
        print(
            f"[{mode_label}] {query_id} ({group}): ok={ok} status={record['status']} "
            f"slm_used={record['slm_used']} slm_accepted={record['slm_accepted']} "
            f"lat={latency_ms}ms failed={failed_checks}",
            flush=True,
        )
    return records


def _summarize_live_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [float(r.get("latency_ms") or 0.0) for r in records]
    passed = [r for r in records if bool(r.get("ok"))]
    failed = [r for r in records if not bool(r.get("ok"))]
    hallucinations = [r for r in records if bool(r.get("hallucination"))]
    return {
        "total": len(records),
        "passed_count": len(passed),
        "failed_count": len(failed),
        "pass_rate": round(len(passed) / len(records), 4) if records else 0.0,
        "hallucination_count": len(hallucinations),
        "hallucination_ids": [r["query_id"] for r in hallucinations],
        "failed_ids": [r["query_id"] for r in failed],
        "slm_used_count": sum(1 for r in records if bool(r.get("slm_used"))),
        "slm_accepted_count": sum(1 for r in records if bool(r.get("slm_accepted"))),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 95.0),
    }


def run_phase_t13(args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    """Run live AuraDB verification across requested modes with resumable JSONL checkpointing."""
    raw_modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    invalid = [m for m in raw_modes if m not in {"no_ai", "local_ai"}]
    if not raw_modes or invalid:
        raise ValueError(f"Unsupported --modes value: {args.modes!r} (allowed: no_ai, local_ai)")

    progress_path = _resolve_path(args.progress_file)
    report_path = _resolve_path(args.report_file)

    rows, done_ids = load_resumable_jsonl(progress_path, id_field="record_id")
    if args.retry_failed and any(not bool(r.get("ok")) for r in rows):
        rows, done_ids = _rewrite_progress_keeping_passed(progress_path, rows)
    existing_by_id = {str(r["record_id"]): r for r in rows if r.get("record_id")}

    results_by_mode: dict[str, list[dict[str, Any]]] = {}
    summary_by_mode: dict[str, dict[str, Any]] = {}

    with TestClient(create_app()) as client:
        for mode_label in raw_modes:
            use_ai = mode_label == "local_ai"
            mode_records = _run_live_suite(
                client,
                mode_label=mode_label,
                use_local_ai=use_ai,
                progress_path=progress_path,
                done_ids=done_ids,
                existing_by_id=existing_by_id,
            )
            results_by_mode[mode_label] = mode_records
            summary_by_mode[mode_label] = _summarize_live_records(mode_records)

    overall_passed = all(s["failed_count"] == 0 for s in summary_by_mode.values())
    report: dict[str, Any] = {
        "phase": "t13",
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash_v711(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "modes": raw_modes,
        "total_queries": len(ALL_QUERIES),
        "progress_file": str(progress_path),
        "overall_passed": overall_passed,
        "summary_by_mode": summary_by_mode,
        "results": results_by_mode,
    }
    atomic_write_json(report_path, report)
    return overall_passed, report


def _check_task_accuracy(
    task: str,
    user_obj: dict[str, Any],
    gold_obj: dict[str, Any],
    pred_obj: dict[str, Any],
) -> bool:
    """Task-specific normalized accuracy metric aligned with frozen v7.11 contracts."""
    if task == "normalize_and_route":
        return (
            pred_obj.get("mode") == gold_obj.get("mode")
            and pred_obj.get("scope_tier") == gold_obj.get("scope_tier")
            and _norm_ws(str(pred_obj.get("normalized_query") or ""))
            == _norm_ws(str(gold_obj.get("normalized_query") or ""))
        )
    if task == "verify_premise":
        return pred_obj.get("verdict") == gold_obj.get("verdict")
    if task == "decompose_query":
        pred_shared = {_norm_ws(s) for s in (pred_obj.get("shared_entities") or [])}
        gold_shared = {_norm_ws(s) for s in (gold_obj.get("shared_entities") or [])}
        pred_asks = pred_obj.get("asks") or []
        gold_asks = gold_obj.get("asks") or []
        pred_neg = sorted(bool(a.get("negative_constraint")) for a in pred_asks)
        gold_neg = sorted(bool(a.get("negative_constraint")) for a in gold_asks)
        return (
            pred_obj.get("query_type") == gold_obj.get("query_type")
            and pred_obj.get("logic") == gold_obj.get("logic")
            and pred_shared == gold_shared
            and len(pred_asks) == len(gold_asks)
            and pred_neg == gold_neg
        )
    if task == "select_metapath":
        return pred_obj.get("path_id") == gold_obj.get("path_id") and pred_obj.get("op") == gold_obj.get("op")
    if task == "seq_id_filter":
        return (
            set(pred_obj.get("keep_ids") or []) == set(gold_obj.get("keep_ids") or [])
            and set(pred_obj.get("covered_ask_ids") or []) == set(gold_obj.get("covered_ask_ids") or [])
            and set(pred_obj.get("missing_ask_ids") or []) == set(gold_obj.get("missing_ask_ids") or [])
        )
    if task == "pick_connectors":
        return list(pred_obj.get("connectors") or []) == list(gold_obj.get("connectors") or [])
    if task == "polish_block":
        if pred_obj.get("block_id") != gold_obj.get("block_id"):
            return False
        prose = str(pred_obj.get("prose") or "").strip()
        if not prose:
            return False
        facts_blob = " ".join(str(x) for x in (user_obj.get("locked_facts") or []))
        required_nums = _extract_number_tokens(facts_blob)
        prose_nums = _extract_number_tokens(prose)
        return required_nums.issubset(prose_nums)
    return pred_obj == gold_obj


def _load_gold_eval_rows(gold_path: Path, limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with gold_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def _evaluate_gold_split(runner: LocalGGUFRunner, gold_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    per_task: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "schema_valid": 0, "task_correct": 0, "exact_json_match": 0}
    )
    latencies: list[float] = []
    schema_errors: list[dict[str, str]] = []

    for idx, row in enumerate(gold_rows, start=1):
        task = str(row.get("task") or "")
        if task not in VALID_TASK_NAMES:
            continue
        user_str = str(row.get("user") or "")
        gold_str = str(row.get("assistant") or "")
        sys_prompt = SYSTEM_PROMPTS_V711[task]
        json_schema = JSON_SCHEMAS_V711[task]
        max_toks = 768 if task in {"decompose_query", "polish_block"} else 512

        raw, status, lat_ms = runner.generate(
            sys_prompt,
            user_str,
            max_tokens=max_toks,
            temperature=0.0,
            json_mode=True,
            timeout_s=45.0,
            json_schema=json_schema,
        )
        latencies.append(float(lat_ms))

        bucket = per_task[task]
        bucket["total"] += 1

        if raw is None or status != "ok":
            if len(schema_errors) < 25:
                schema_errors.append({"sample_id": str(row.get("sample_id") or idx), "task": task, "error": f"runner:{status}"})
        else:
            pred_str = raw.strip()
            ok_schema, schema_err = validate_task_payload(task, user_str, pred_str)
            if not ok_schema:
                if len(schema_errors) < 25:
                    schema_errors.append({"sample_id": str(row.get("sample_id") or idx), "task": task, "error": schema_err})
            else:
                bucket["schema_valid"] += 1
                pred_obj = json.loads(pred_str)
                gold_obj = json.loads(gold_str)
                user_obj = json.loads(user_str)
                if pred_obj == gold_obj:
                    bucket["exact_json_match"] += 1
                if _check_task_accuracy(task, user_obj, gold_obj, pred_obj):
                    bucket["task_correct"] += 1

        if idx % 10 == 0 or idx == len(gold_rows):
            print(f"[{label} gold] {idx}/{len(gold_rows)} evaluated", flush=True)

    total = sum(v["total"] for v in per_task.values())
    schema_valid = sum(v["schema_valid"] for v in per_task.values())
    task_correct = sum(v["task_correct"] for v in per_task.values())
    exact_match = sum(v["exact_json_match"] for v in per_task.values())

    task_breakdown: dict[str, dict[str, Any]] = {}
    for task_name in VALID_TASK_NAMES:
        stats = per_task.get(task_name) or {"total": 0, "schema_valid": 0, "task_correct": 0, "exact_json_match": 0}
        t_cnt = stats["total"]
        task_breakdown[task_name] = {
            **stats,
            "schema_valid_rate": round(stats["schema_valid"] / t_cnt, 4) if t_cnt else 0.0,
            "task_accuracy": round(stats["task_correct"] / t_cnt, 4) if t_cnt else 0.0,
            "exact_json_rate": round(stats["exact_json_match"] / t_cnt, 4) if t_cnt else 0.0,
        }

    return {
        "total": total,
        "schema_valid_count": schema_valid,
        "schema_valid_rate": round(schema_valid / total, 4) if total else 0.0,
        "task_correct_count": task_correct,
        "task_accuracy": round(task_correct / total, 4) if total else 0.0,
        "exact_json_count": exact_match,
        "exact_json_rate": round(exact_match / total, 4) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "p95_latency_ms": _percentile(latencies, 95.0),
        "per_task": task_breakdown,
        "sample_schema_errors": schema_errors,
    }


def _inspect_gguf(path: Path) -> dict[str, Any]:
    ok, reason = verify_gguf_file(path)
    sha = file_sha256(path) if path.is_file() else ""
    valid_sha = bool(_SHA256_HEX_RE.fullmatch(sha))
    return {
        "path": str(path),
        "valid_gguf": bool(ok and valid_sha),
        "verify_reason": reason,
        "sha256": sha,
        "size_bytes": path.stat().st_size if path.is_file() else 0,
    }


def _evaluate_model_ab(
    *,
    label: str,
    gguf_path: Path,
    gguf_info: dict[str, Any],
    gold_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    runner = LocalGGUFRunner(
        model_path=gguf_path,
        enabled=True,
        expected_sha256=gguf_info["sha256"],
    )
    try:
        gold_metrics = _evaluate_gold_split(runner, gold_rows, label)
        with TestClient(create_app(local_ai_backend=runner)) as client:
            live_records = _run_live_suite(
                client,
                mode_label=f"{label}_local_ai",
                use_local_ai=True,
            )
        return gold_metrics, live_records
    finally:
        runner.close()


def run_phase_t14(args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    """Evaluate v66 vs v711 GGUF on gold_eval + 25 live queries and enforce activation gates."""
    v66_path = _resolve_path(args.v66_gguf)
    v711_path = _resolve_path(args.v711_gguf)
    gold_path = _resolve_path(args.gold_eval)
    ab_report_path = _resolve_path(args.ab_report_file)

    v66_info = _inspect_gguf(v66_path)
    v711_info = _inspect_gguf(v711_path)

    if not gold_path.is_file():
        report = {
            "phase": "t14",
            "schema_version": SCHEMA_VERSION,
            "schema_hash": schema_hash_v711(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "error": f"missing_gold_eval:{gold_path}",
            "v66_gguf": v66_info,
            "v711_gguf": v711_info,
            "activation_gate_passed": False,
        }
        atomic_write_json(ab_report_path, report)
        return False, report

    if not v66_info["valid_gguf"] or not v711_info["valid_gguf"]:
        report = {
            "phase": "t14",
            "schema_version": SCHEMA_VERSION,
            "schema_hash": schema_hash_v711(),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "error": "invalid_or_missing_gguf",
            "v66_gguf": v66_info,
            "v711_gguf": v711_info,
            "activation_gate_passed": False,
        }
        atomic_write_json(ab_report_path, report)
        return False, report

    gold_rows = _load_gold_eval_rows(gold_path, int(args.gold_limit))
    v66_gold, v66_live_records = _evaluate_model_ab(
        label="v66",
        gguf_path=v66_path,
        gguf_info=v66_info,
        gold_rows=gold_rows,
    )
    v711_gold, v711_live_records = _evaluate_model_ab(
        label="v711",
        gguf_path=v711_path,
        gguf_info=v711_info,
        gold_rows=gold_rows,
    )

    v66_live_summary = _summarize_live_records(v66_live_records)
    v711_live_summary = _summarize_live_records(v711_live_records)

    v66_by_qid = {r["query_id"]: r for r in v66_live_records}
    v711_by_qid = {r["query_id"]: r for r in v711_live_records}

    regression_details: list[dict[str, Any]] = []
    slm_accepted_changed = 0
    for qid, _qtxt, _grp in ALL_QUERIES:
        r66 = v66_by_qid.get(qid, {})
        r711 = v711_by_qid.get(qid, {})
        if bool(r66.get("ok")) and not bool(r711.get("ok")):
            regression_details.append(
                {
                    "query_id": qid,
                    "v66_ok": True,
                    "v711_ok": False,
                    "v711_failed_checks": r711.get("failed_checks", []),
                }
            )
        if bool(r711.get("slm_accepted")) and (
            r711.get("answer") != r66.get("answer")
            or r711.get("normalized_query") != r66.get("normalized_query")
        ):
            slm_accepted_changed += 1

    hallucination_count = int(v711_live_summary["hallucination_count"])
    v66_regressions = len(regression_details)

    models_root = (ROOT / "models").resolve()
    try:
        rel_model_path = str(v711_path.resolve().relative_to(models_root)).replace("\\", "/")
        within_models_dir = bool(rel_model_path) and v711_path.resolve() != models_root
    except ValueError:
        rel_model_path = ""
        within_models_dir = False

    gates = {
        "v711_schema_valid_rate_ge_0_90": bool(v711_gold["total"] > 0 and v711_gold["schema_valid_rate"] >= 0.90),
        "zero_live_hallucinations": hallucination_count == 0,
        "zero_live_failures": (v711_live_summary.get("failed_count", 1) == 0),
        "zero_v66_regressions": v66_regressions == 0,
        "v711_beats_or_matches_v66_task_accuracy": bool(
            v711_gold["total"] > 0 and v711_gold["task_accuracy"] >= v66_gold["task_accuracy"]
        ),
        "valid_gguf_magic_and_sha256": bool(v711_info["valid_gguf"] and within_models_dir),
    }
    activation_gate_passed = all(gates.values())

    active_slm_written = False
    active_slm_path = ROOT / "models" / "active_slm.json"
    if args.activate and activation_gate_passed:
        active_payload = {
            "path": f"models/{rel_model_path}",
            "model_path": rel_model_path,
            "sha256": v711_info["sha256"],
            "schema_version": SCHEMA_VERSION,
            "schema_hash": schema_hash_v711(),
            "activated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        atomic_write_json(active_slm_path, active_payload)
        active_slm_written = True

    report: dict[str, Any] = {
        "phase": "t14",
        "schema_version": SCHEMA_VERSION,
        "schema_hash": schema_hash_v711(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "gold_eval_file": str(gold_path),
        "gold_eval_count": len(gold_rows),
        "v66_gguf": v66_info,
        "v711_gguf": v711_info,
        "hallucination_count": hallucination_count,
        "slm_accepted_changed": slm_accepted_changed,
        "v66_regressions": v66_regressions,
        "v66_regression_details": regression_details,
        "gold_metrics": {
            "v66": v66_gold,
            "v711": v711_gold,
        },
        "live_metrics": {
            "v66": v66_live_summary,
            "v711": v711_live_summary,
            "v66_records": v66_live_records,
            "v711_records": v711_live_records,
        },
        "activation_gates": gates,
        "activation_gate_passed": activation_gate_passed,
        "activate_requested": bool(args.activate),
        "active_slm_written": active_slm_written,
        "active_slm_file": str(active_slm_path) if active_slm_written else None,
    }
    atomic_write_json(ab_report_path, report)
    return activation_gate_passed, report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="WikiCrop-KG v7.11 live AuraDB verification (T13) and v66 vs v711 A/B + activation (T14)."
    )
    parser.add_argument("--phase", choices=["t13", "t14", "both"], default="t13")
    parser.add_argument("--modes", default="no_ai,local_ai")
    parser.add_argument("--progress-file", default="data/runs/v711_checkpoints/live_eval_progress.jsonl")
    parser.add_argument("--report-file", default="data/runs/v711_checkpoints/t13_live_report.json")
    parser.add_argument("--ab-report-file", default="data/runs/v711_checkpoints/t14_ab_report.json")
    parser.add_argument("--v66-gguf", default="models/wikicrop_slm_active.gguf")
    parser.add_argument("--v711-gguf", default="models/qwen3-1.7b-nothink-v711-wikicrop-q4_k_m.gguf")
    parser.add_argument("--gold-eval", default="data/runs/slm_sft_v711/gold_eval.jsonl")
    parser.add_argument("--gold-limit", type=int, default=0)
    parser.add_argument("--activate", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    all_ok = True

    if args.phase in {"t13", "both"}:
        t13_ok, t13_report = run_phase_t13(args)
        print(
            json.dumps(
                {
                    "phase": "t13",
                    "overall_passed": t13_ok,
                    "summary_by_mode": t13_report.get("summary_by_mode", {}),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        all_ok = all_ok and t13_ok

    if args.phase in {"t14", "both"}:
        t14_ok, t14_report = run_phase_t14(args)
        print(
            json.dumps(
                {
                    "phase": "t14",
                    "activation_gate_passed": t14_ok,
                    "hallucination_count": t14_report.get("hallucination_count"),
                    "slm_accepted_changed": t14_report.get("slm_accepted_changed"),
                    "v66_regressions": t14_report.get("v66_regressions"),
                    "activation_gates": t14_report.get("activation_gates"),
                    "active_slm_written": t14_report.get("active_slm_written"),
                    "error": t14_report.get("error"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
        all_ok = all_ok and t14_ok

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
