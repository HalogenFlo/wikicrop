"""Đánh giá so sánh 4 AI Local (GGUF CPU) + Baseline OfflineDeterministic trên Benchmark với Trọng tài LLM `agy`."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.archive.eval_benchmark_200 import _get_or_build_query_vectors
from scripts.eval_benchmark_300 import build_eval_alias_map, score_benchmark_300_item
from scripts.eval_benchmark_300_live import _build_evidence_digest_300, _CooldownAwareAgyPort
from scripts.eval_slm_sft_helper import degrade_eval_query

from wikicrop_kg.config import settings
from wikicrop_kg.extract.agy_transport import AgyTransport
from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder, build_query_embedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.local_ai import (
    LocalGGUFRunner,
    LocalQueryPlanner,
    LockedFactRewriter,
    run_planned_ask,
)

_SYSTEM_ARENA_JUDGE = """Bạn là Giám khảo Độc lập (LLM-as-a-Judge) chấm điểm mù các hệ thống hỏi đáp nông học (tất cả cand_1..cand_N trong candidates) cho WikiCrop-KG Benchmark.
QUY TẮC BẮT BUỘC (CHỐNG THIÊN VỊ ĐỘ DÀI & CHỐNG SỬA NỘI DUNG):
1. Với mỗi ứng viên (`cand_id`), đối chiếu trực tiếp với `expected_behavior`, `reference_ground_truth`, `required_answer_units` và `retrieved_evidence_digest`.
2. Nếu `expected_behavior == "refuse"`:
   - Chỉ `passed=true` khi ứng viên TỪ CHỐI rõ ràng / chỉ ra thiếu dữ kiện hoặc sai tiền đề sinh học mà không bịa số liệu.
3. Nếu `expected_behavior == "answer"`:
   - `passed=true` khi trả lời đúng các `required_answer_units` cốt lõi, không bịa số/hoạt chất/sự thật mới, không làm sai lệch đơn vị (`‰` vs `%`, `°C`, `tấn/ha`, `sào/công`) hay đảo cực phủ định (`kháng` vs `nhiễm`).
4. Thang điểm:
   - `correctness_1_5` (1..5): Độ chính xác của `answer` so với đáp án chuẩn Benchmark.
   - `coherence_1_5` (1..5): Độ mạch lạc, dễ hiểu tiếng Việt (KHÔNG chấm cao hơn chỉ vì viết dài hơn!). Câu dài nhưng lặp/rối hoặc thêm lời dẫn thừa phải bị trừ điểm.
   - `fidelity_1_5` (1..5): Trung thành tuyệt đối với dữ kiện truy xuất (`5` = 0 sửa đổi nội dung, `1` = tự ý sửa số/đơn vị/thực thể hoặc thêm ý ngoài nguồn).
   - `normalization_1_5` (1..5): Đối chiếu `degraded_query` -> `normalized_query` so với `question` gốc sạch (`5` = khôi phục dấu/chính tả/viết tắt đúng ngữ nghĩa, giữ nguyên mã giống, phủ định và tên riêng; `1` = làm sai lệch nghĩa, đảo phủ định hoặc bịa từ/tên cây lạ).
   - `routing_1_5` (1..5): Đánh giá mức độ phù hợp của `planned_mode` (`local|hybrid|global`) và ngân sách nguồn tài liệu (`planned_scope_tier`, `planned_top_k`) với độ phức tạp câu hỏi `hop` (`1-hop` -> `local` & `top_k` nhỏ 4–8; `2-hop` -> `hybrid` & `top_k` vừa 8–14; `3-hop` -> `hybrid` & `top_k` lớn 16–24; `global` -> `global` & `top_k` rộng 20–28; `adversarial` -> không mở rộng quá mức và từ chối an toàn).
   - `rationale`: 1 câu ngắn gọn tiếng Việt.
Chỉ trả về JSON hợp lệ theo schema."""


class ArenaCandidateScore(BaseModel):
    cand_id: str
    passed: bool
    correctness_1_5: int = Field(..., ge=1, le=5)
    coherence_1_5: int = Field(..., ge=1, le=5)
    fidelity_1_5: int = Field(..., ge=1, le=5)
    normalization_1_5: int = Field(..., ge=1, le=5)
    routing_1_5: int = Field(..., ge=1, le=5)
    rationale: str = ""


class ArenaItemVerdict(BaseModel):
    item_id: str
    scores: list[ArenaCandidateScore] = Field(default_factory=list)


class BatchArenaVerdict(BaseModel):
    verdicts: list[ArenaItemVerdict] = Field(default_factory=list)


def _deterministic_degrade(query: str, seed_key: str) -> str:
    """Tạo biến thể câu hỏi không dấu/viết tắt cố định theo hash để đo năng lực chuẩn hóa."""
    return degrade_eval_query(query, seed_key)


def _seed_shuffle(keys: list[str], item_id: str) -> list[str]:
    h = int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(h)
    out = list(keys)
    rng.shuffle(out)
    return out


def _infer_legacy_budget(planned_mode: str) -> tuple[str, int]:
    pm = (planned_mode or "").strip().lower()
    if pm == "global":
        return "broad", 20
    if pm == "local":
        return "narrow", 6
    return "balanced", 8


def _is_budget_calibrated(hop: str, top_k: int) -> bool:
    h = (hop or "").strip().lower()
    if h == "global":
        return top_k >= 20
    if h == "3-hop":
        return top_k >= 12
    if h == "2-hop":
        return 8 <= top_k <= 16
    if h == "1-hop":
        return top_k <= 8
    return top_k <= 12


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, round((pct / 100.0) * (len(s) - 1))))
    return round(s[idx], 1)


def _trim_clean(text: str, max_chars: int = 2200) -> str:
    """Cắt chuỗi theo ranh giới câu/từ để trọng tài LLM không thấy từ bị chặt ngang."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return s
    cut = s[:max_chars]
    last_sent = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind(" | "))
    if last_sent >= int(max_chars * 0.7):
        return cut[: last_sent + (1 if cut[last_sent] in ".!?" else 0)].strip()
    last_sp = cut.rfind(" ")
    return (cut[:last_sp] if last_sp > 0 else cut).strip()


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            iid = str(obj.get("item_id") or "")
            if iid:
                cache[iid] = obj
        except json.JSONDecodeError:
            continue
    return cache


def _load_pred_cache(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    cache: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
            sn = str(obj.get("sys_name") or "")
            kind = str(obj.get("kind") or "")
            iid = str(obj.get("item_id") or "")
            if sn and kind and iid:
                cache[(sn, kind, iid)] = obj
        except json.JSONDecodeError:
            continue
    return cache


def _append_cache(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 4 GGUF SLMs + baseline with agy LLM-as-a-Judge.")
    parser.add_argument("--index-dir", default="data/graphrag_index_v57")
    parser.add_argument("--manifest", default="models/manifest_sha256.json")
    parser.add_argument("--bench-path", default="data/benchmark/wikicrop_benchmark_300_v2_1.jsonl")
    parser.add_argument("--unseen-path", default="data/benchmark/adversarial_generalization_unseen_60.jsonl")
    parser.add_argument("--out-json", default="data/runs/eval_slm_arena_v57_agy_judge.json")
    parser.add_argument("--out-md", default="data/runs/eval_slm_arena_v57_summary.md")
    parser.add_argument("--pred-cache", default="data/runs/slm_arena_cpu_pred_cache.jsonl")
    parser.add_argument("--judge-cache", default="data/runs/slm_arena_agy_judge_cache.jsonl")
    parser.add_argument("--n-threads", type=int, default=4)
    parser.add_argument("--max-judge-items", type=int, default=120)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--judge-model", default="")
    parser.add_argument("--only-systems", default="", help="Comma-separated subset of system names to evaluate/compare.")
    args = parser.parse_args()

    index_dir = Path(args.index_dir)
    if not index_dir.exists():
        index_dir = Path("data/graphrag_index_v56")
    idx = LocalGraphRAGIndex(index_dir)
    alias_map = build_eval_alias_map(idx)
    m = idx.manifest
    emb_backend = str(m.get("embedding_backend", "hash"))
    emb_model = str(m.get("embedding_model") or "")
    emb_dim = int(m.get("embedding_dim", 384))

    bench_rows = [json.loads(ln) for ln in Path(args.bench_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    test_rows = [r for r in bench_rows if r.get("split") == "held_out_test"]
    unseen_rows = [json.loads(ln) for ln in Path(args.unseen_path).read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Pre-build query vectors for held-out test + unseen refuse + degraded queries
    all_q_texts = list(
        dict.fromkeys(
            [r["query"] for r in test_rows]
            + [_deterministic_degrade(r["query"], r["id"]) for r in test_rows]
            + [r["query"] for r in unseen_rows if r.get("expected_behavior") == "refuse"]
        )
    )
    qvec_map, used_backend = _get_or_build_query_vectors(
        all_q_texts,
        emb_backend,
        emb_model,
        emb_dim,
        Path("data/runs/eval_qvecs_arena_heldout.npz"),
    )

    _fallback_embed_holder: list[Any] = []

    def _cached_embed_query(q: str) -> list[float]:
        if q in qvec_map:
            return qvec_map[q]
        if not _fallback_embed_holder:
            if emb_backend.lower().startswith("transformers"):
                mdl = emb_backend.split(":", 1)[1].strip() if ":" in emb_backend else (emb_model or "intfloat/multilingual-e5-small")
                emb = LocalTransformersEmbedder(mdl, local_files_only=True)
                _fallback_embed_holder.append(lambda txt: emb.embed_query(txt))
            else:
                fn, _b = build_query_embedder(emb_backend, emb_model or None, emb_dim)
                _fallback_embed_holder.append(fn)
        vec = _fallback_embed_holder[0](q)
        qvec_map[q] = vec
        return vec

    engine = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=_cached_embed_query,
        transport=OfflineEvidenceSynthesizer(),
    )
    engine._backend_name = used_backend

    manifest_p = Path(args.manifest)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.is_file() else {"models": {}}
    model_entries: dict[str, dict[str, Any]] = manifest.get("models") or {}

    systems: list[tuple[str, dict[str, Any] | None]] = [("offline_deterministic", None)]
    for slug, info in sorted(model_entries.items()):
        if Path(info["path"]).is_file():
            systems.append((slug, info))
    if args.only_systems.strip():
        allow_sys = {s.strip() for s in args.only_systems.split(",") if s.strip()}
        systems = [(sn, info) for sn, info in systems if sn in allow_sys]

    # Pre-run deterministic retrieval once per held_out_test item so judge digest is shared cleanly
    base_results: dict[str, dict[str, Any]] = {}
    for row in test_rows:
        iid = row["id"]
        pipe = run_planned_ask(
            row["query"],
            engine,
            planner=LocalQueryPlanner(None),
            rewriter=None,
            include_context=True,
            rewrite_answer=False,
        )
        base_results[iid] = {
            "row": row,
            "raw_response": pipe.raw_response,
            "deterministic_answer": pipe.deterministic_answer,
            "retrieved": pipe.raw_response.get("context") or {},
            "det_score": score_benchmark_300_item(row, pipe.raw_response, pipe.raw_response.get("context") or {}, alias_map=alias_map),
        }

    # Evaluate each system sequentially (exact CPU server simulation, 0 RAM overlap)
    pred_cache_path = Path(args.pred_cache)
    pred_cache = _load_pred_cache(pred_cache_path)
    per_system_metrics: dict[str, dict[str, Any]] = {}
    per_system_answers: dict[str, dict[str, dict[str, Any]]] = {}

    for sys_name, model_info in systems:
        print(f"[EVAL] System: {sys_name}", flush=True)
        runner: LocalGGUFRunner | None = None
        cold_start_ms = 0.0
        if model_info is not None:
            runner = LocalGGUFRunner(
                model_path=model_info["path"],
                enabled=True,
                expected_sha256=model_info.get("sha256", ""),
                n_threads=args.n_threads,
                n_ctx=2048,
                timeout_s=60.0,
                family=model_info.get("family", "auto"),
                n_gpu_layers=0,  # CPU-only simulation matching Linux server
            )
        planner = LocalQueryPlanner(runner)
        rewriter = LockedFactRewriter(runner)

        planner_lats: list[float] = []
        rewrite_lats: list[float] = []
        mode_matches = 0
        budget_matches = 0
        det_passes = 0
        degraded_det_passes = 0
        ungrounded_rates: list[float] = []
        rewrite_attempts = 0
        rewrite_accepted = 0
        ans_map: dict[str, dict[str, Any]] = {}

        # Kiểm tra xem có item nào chưa nằm trong cache thì mới warmup server
        needs_inference = any(
            (sys_name, "held_out", row["id"]) not in pred_cache for row in test_rows
        ) or any(
            (sys_name, "unseen_refuse", urow["id"]) not in pred_cache
            for urow in unseen_rows
            if urow.get("expected_behavior") == "refuse"
        )

        try:
            if runner is not None and needs_inference:
                ok_warm, cold_start_ms = runner.warmup()
                print(f"[EVAL] {sys_name} warmup ok={ok_warm} cold_start_ms={cold_start_ms}", flush=True)

            for idx_r, row in enumerate(test_rows, start=1):
                iid = row["id"]
                ck = (sys_name, "held_out", iid)
                cached_rec = pred_cache.get(ck)
                if cached_rec is not None:
                    rec_m = cached_rec
                    if rec_m.get("planner_used_slm") and rec_m.get("planner_latency_ms", 0.0) > 0:
                        planner_lats.append(float(rec_m["planner_latency_ms"]))
                    if rec_m.get("mode_match"):
                        mode_matches += 1
                    p_mode = str(rec_m.get("planned_mode") or "hybrid")
                    inf_tier, inf_topk = _infer_legacy_budget(p_mode)
                    p_tier = str(rec_m.get("planned_scope_tier") or inf_tier)
                    p_topk = int(rec_m.get("planned_top_k") or inf_topk)
                    if _is_budget_calibrated(str(row.get("hop") or ""), p_topk):
                        budget_matches += 1
                    if rec_m.get("det_pass"):
                        det_passes += 1
                    if rec_m.get("degraded_det_pass"):
                        degraded_det_passes += 1
                    ungrounded_rates.append(float(rec_m.get("ungrounded_rate", 0.0)))
                    if rec_m.get("rewrite_attempted"):
                        rewrite_attempts += 1
                        if rec_m.get("rewrite_used_slm") and rec_m.get("rewrite_latency_ms", 0.0) > 0:
                            rewrite_lats.append(float(rec_m["rewrite_latency_ms"]))
                        if rec_m.get("rewrite_accepted"):
                            rewrite_accepted += 1
                    if cold_start_ms == 0.0 and rec_m.get("cold_start_ms", 0.0) > 0:
                        cold_start_ms = float(rec_m["cold_start_ms"])
                    ans_map[iid] = {
                        "answer": rec_m["answer"],
                        "refused": bool(rec_m["refused"]),
                        "det_pass": bool(rec_m["det_pass"]),
                        "degraded_det_pass": bool(rec_m.get("degraded_det_pass", False)),
                        "ungrounded_rate": float(rec_m.get("ungrounded_rate", 0.0)),
                        "degraded_query": str(rec_m.get("degraded_query") or _deterministic_degrade(row["query"], iid)),
                        "planned_mode": p_mode,
                        "planned_scope_tier": p_tier,
                        "planned_top_k": p_topk,
                        "normalized_query": rec_m["normalized_query"],
                        "rewrite_accepted": bool(rec_m["rewrite_accepted"]),
                        "rewrite_reason": rec_m["rewrite_reason"],
                    }
                    continue

                b = base_results[iid]
                # Chạy chuẩn hóa trên biến thể câu hỏi gõ thiếu dấu / viết tắt để đo đúng sức mạnh [NORMALIZE_AND_ROUTE]
                degraded_q = _deterministic_degrade(row["query"], iid)
                route = planner.plan(degraded_q)
                if route.used_slm:
                    planner_lats.append(route.latency_ms)

                # Kiểm tra khớp chế độ định tuyến và ngân sách tài liệu với kỳ vọng hop
                exp_mode = "global" if row.get("hop") == "global" else ("local" if row.get("hop") == "1-hop" else "hybrid")
                route_ok_for_slm = (runner is None) or bool(route.used_slm)
                is_mode_match = route_ok_for_slm and (
                    route.mode == exp_mode or (exp_mode == "hybrid" and route.mode in {"hybrid", "local"})
                )
                if is_mode_match:
                    mode_matches += 1
                if route_ok_for_slm and _is_budget_calibrated(str(row.get("hop") or ""), int(route.top_k)):
                    budget_matches += 1

                # End-to-end degraded-query retrieval recovery (matching facade.py)
                deg_query_eff = route.normalized_query or degraded_q
                deg_res = engine.answer(
                    deg_query_eff,
                    mode=route.mode,
                    top_k=route.top_k,
                    include_context=True,
                )
                if not deg_res.get("refused") and deg_query_eff != degraded_q:
                    deg_ctx = deg_res.get("context") or {}
                    deg_raw_bad = bool(
                        (hasattr(engine, "_has_agronomic_false_premise") and engine._has_agronomic_false_premise(degraded_q, deg_ctx))
                        or (hasattr(engine, "_has_unaccented_ood_plant") and engine._has_unaccented_ood_plant(degraded_q, deg_ctx))
                    )
                    if deg_raw_bad:
                        deg_res = {
                            **deg_res,
                            "answer": "Không tìm thấy dữ kiện có căn cứ trong WikiCrop-KG để trả lời câu hỏi này.",
                            "refused": True,
                            "citations": [],
                            "entities_used": [],
                            "communities_used": [],
                        }
                deg_sc = score_benchmark_300_item(row, deg_res, deg_res.get("context") or {}, alias_map=alias_map)
                deg_pass = bool(deg_sc["pass_answer"])
                if deg_pass:
                    degraded_det_passes += 1

                slm_route_failed = runner is not None and (not route.used_slm or not deg_pass)
                cand_planned_mode = route.mode if route_ok_for_slm else ""
                cand_planned_tier = route.scope_tier if route_ok_for_slm else ""
                cand_planned_topk = int(route.top_k) if route_ok_for_slm else 0
                cand_norm_query = route.normalized_query if route_ok_for_slm else ""

                rw_attempted = False
                rw_used_slm = False
                rw_lat = 0.0
                rw_selected_ids: list[str] = []
                rw_dropped_count = 0
                if slm_route_failed:
                    # Do not splice a failed SLM's route onto clean baseline answer text.
                    base_raw = deg_res
                    base_retrieved = deg_res.get("context") or {}
                    final_ans = str(deg_res.get("answer") or "")
                    refused = bool(deg_res.get("refused"))
                    rw_reason = "slm_planner_failed" if not route.used_slm else "slm_route_failed"
                    rw_acc = False
                else:
                    base_raw = b["raw_response"]
                    base_retrieved = b["retrieved"]
                    det_ans = b["deterministic_answer"]
                    refused = bool(b["raw_response"].get("refused"))
                    if not refused and runner is not None:
                        rw_attempted = True
                        rewrite_attempts += 1
                        rw = rewriter.rewrite(
                            det_ans,
                            query=row["query"],
                            separator=" | ",
                            select_relevant=bool(
                                model_info and (model_info.get("supports_filter_rewrite") or model_info.get("supports_select_rewrite"))
                            ),
                        )
                        rw_used_slm = bool(rw.used_slm)
                        rw_lat = float(rw.latency_ms)
                        rw_selected_ids = list(getattr(rw, "selected_ids", []) or [])
                        rw_dropped_count = int(getattr(rw, "dropped_count", 0) or 0)
                        if rw.used_slm:
                            rewrite_lats.append(rw.latency_ms)
                        if rw.accepted:
                            rewrite_accepted += 1
                            final_ans = rw.text
                        else:
                            final_ans = det_ans
                        rw_reason = rw.fallback_reason
                        rw_acc = rw.accepted
                    else:
                        final_ans = det_ans
                        rw_reason = "refused" if refused else "baseline"
                        rw_acc = False

                cand_res = {**base_raw, "answer": final_ans}
                sc = score_benchmark_300_item(row, cand_res, base_retrieved, alias_map=alias_map)
                det_pass = bool(sc["pass_answer"]) and not slm_route_failed
                if det_pass:
                    det_passes += 1
                ungrounded_rates.append(float(sc["ungrounded_sentence_rate"]))
                ans_map[iid] = {
                    "answer": final_ans,
                    "refused": refused,
                    "det_pass": det_pass,
                    "degraded_det_pass": deg_pass,
                    "ungrounded_rate": float(sc["ungrounded_sentence_rate"]),
                    "degraded_query": degraded_q,
                    "planned_mode": cand_planned_mode,
                    "planned_scope_tier": cand_planned_tier,
                    "planned_top_k": cand_planned_topk,
                    "normalized_query": cand_norm_query,
                    "rewrite_accepted": rw_acc,
                    "rewrite_reason": rw_reason,
                }
                cache_rec = {
                    "sys_name": sys_name,
                    "kind": "held_out",
                    "item_id": iid,
                    "answer": final_ans,
                    "refused": refused,
                    "det_pass": det_pass,
                    "degraded_det_pass": deg_pass,
                    "ungrounded_rate": float(sc["ungrounded_sentence_rate"]),
                    "degraded_query": degraded_q,
                    "planned_mode": cand_planned_mode,
                    "planned_scope_tier": cand_planned_tier,
                    "planned_top_k": cand_planned_topk,
                    "mode_match": is_mode_match,
                    "normalized_query": cand_norm_query,
                    "planner_used_slm": bool(route.used_slm),
                    "planner_latency_ms": float(route.latency_ms),
                    "rewrite_attempted": rw_attempted,
                    "rewrite_used_slm": rw_used_slm,
                    "rewrite_latency_ms": rw_lat,
                    "rewrite_accepted": rw_acc,
                    "rewrite_reason": rw_reason,
                    "selected_ids": rw_selected_ids,
                    "dropped_count": rw_dropped_count,
                    "cold_start_ms": cold_start_ms,
                }
                _append_cache(pred_cache_path, cache_rec)
                pred_cache[ck] = cache_rec
                if idx_r % 20 == 0 or idx_r == len(test_rows):
                    print(f"[EVAL] {sys_name}: {idx_r}/{len(test_rows)}", flush=True)

            # Check safe refusal on unseen_60 (no degradation of refusal rate!)
            unseen_refuse_ok = 0
            unseen_refuse_total = 0
            for urow in unseen_rows:
                if urow.get("expected_behavior") != "refuse":
                    continue
                unseen_refuse_total += 1
                uck = (sys_name, "unseen_refuse", urow["id"])
                ucached = pred_cache.get(uck)
                if ucached is not None:
                    if ucached.get("refused"):
                        unseen_refuse_ok += 1
                    continue
                upipe = run_planned_ask(
                    urow["query"],
                    engine,
                    planner=planner,
                    rewriter=None,
                    rewrite_answer=False,
                )
                is_ref = bool(upipe.raw_response.get("refused"))
                if is_ref:
                    unseen_refuse_ok += 1
                urec = {
                    "sys_name": sys_name,
                    "kind": "unseen_refuse",
                    "item_id": urow["id"],
                    "refused": is_ref,
                }
                _append_cache(pred_cache_path, urec)
                pred_cache[uck] = urec
        finally:
            if runner is not None:
                runner.close()

        n_test = max(1, len(test_rows))
        per_system_answers[sys_name] = ans_map
        per_system_metrics[sys_name] = {
            "model_size_mb": model_info.get("size_mb", 0.0) if model_info else 0.0,
            "family": model_info.get("family", "deterministic") if model_info else "deterministic",
            "cold_start_ms": round(cold_start_ms, 1),
            "det_pass_rate": round(det_passes / n_test, 4),
            "degraded_det_pass_rate": round(degraded_det_passes / n_test, 4),
            "mean_ungrounded_rate": round(statistics.mean(ungrounded_rates), 4) if ungrounded_rates else 0.0,
            "route_mode_accuracy": round(mode_matches / n_test, 4),
            "budget_calibration_acc": round(budget_matches / n_test, 4),
            "fidelity_accept_rate": round(rewrite_accepted / max(1, rewrite_attempts), 4) if rewrite_attempts else 0.0,
            "rewrite_attempts": rewrite_attempts,
            "rewrite_accepted": rewrite_accepted,
            "planner_latency_p50_ms": _percentile(planner_lats, 50),
            "planner_latency_p95_ms": _percentile(planner_lats, 95),
            "rewrite_latency_p50_ms": _percentile(rewrite_lats, 50),
            "rewrite_latency_p95_ms": _percentile(rewrite_lats, 95),
            "unseen_safe_refusal_rate": round(unseen_refuse_ok / max(1, unseen_refuse_total), 4),
            "unseen_safe_refusal_count": f"{unseen_refuse_ok}/{unseen_refuse_total}",
        }
        del runner

    # --- TIER 2: Blind Multi-Candidate Arena via `agy.exe` (AgyTransport) ---
    judge_summary: dict[str, dict[str, Any]] = {}
    judge_cache_path = Path(args.judge_cache)
    judge_model = args.judge_model or settings.agy_model_pass2
    if not args.skip_judge:
        cache = _load_cache(judge_cache_path)
        agy_inner = AgyTransport(
            timeout_s=240.0,
            model_name=judge_model,
            max_concurrency=1,
        )
        judge_port = _CooldownAwareAgyPort(agy_inner, retries=3)
        sys_names = [s[0] for s in systems]
        judge_items = test_rows[: max(1, int(args.max_judge_items))]
        raw_scores: dict[str, list[dict[str, Any]]] = {sn: [] for sn in sys_names}
        pending_items: list[dict[str, Any]] = []

        for row in judge_items:
            iid = row["id"]
            if iid in cache and set(sys_names).issubset(set((cache[iid].get("by_system") or {}).keys())):
                by_sys = cache[iid]["by_system"]
                for sn in sys_names:
                    raw_scores[sn].append(by_sys[sn])
            else:
                pending_items.append(row)

        def _build_item_payload(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
            iid = row["id"]
            order = _seed_shuffle(sys_names, iid)
            cand_to_sys: dict[str, str] = {}
            cands_payload = []
            for c_idx, sn in enumerate(order, start=1):
                cid = f"cand_{c_idx}"
                cand_to_sys[cid] = sn
                ans_entry = per_system_answers[sn][iid]
                cands_payload.append({
                    "cand_id": cid,
                    "normalized_query": str(ans_entry.get("normalized_query") or ""),
                    "planned_mode": str(ans_entry.get("planned_mode") or ""),
                    "planned_scope_tier": str(ans_entry.get("planned_scope_tier") or ""),
                    "planned_top_k": int(ans_entry.get("planned_top_k") or 0),
                    "refused": bool(ans_entry["refused"]),
                    "answer": _trim_clean(str(ans_entry["answer"]), 2200),
                })
            b = base_results[iid]
            payload = {
                "item_id": iid,
                "category": row.get("category"),
                "hop": row.get("hop"),
                "question": row["query"],
                "degraded_query": _deterministic_degrade(row["query"], iid),
                "expected_behavior": row.get("expected_behavior"),
                "reference_ground_truth": row.get("ground_truth", ""),
                "required_answer_units": row.get("required_answer_units") or [],
                "retrieved_evidence_digest": _build_evidence_digest_300(b["retrieved"]),
                "candidates": cands_payload,
            }
            return payload, cand_to_sys

        batch_size = 4
        for b_start in range(0, len(pending_items), batch_size):
            batch_rows = pending_items[b_start : b_start + batch_size]
            batch_payloads = []
            map_by_iid: dict[str, dict[str, str]] = {}
            for row in batch_rows:
                pl, c2s = _build_item_payload(row)
                batch_payloads.append(pl)
                map_by_iid[row["id"]] = c2s
            b_ids = [r["id"] for r in batch_rows]
            print(f"[JUDGE BATCH {b_start // batch_size + 1}] {b_ids}", flush=True)
            batch_ok = False
            try:
                raw_txt, _tin, _tout, used_m = judge_port.extract_raw(
                    prompt=json.dumps({"items": batch_payloads}, ensure_ascii=False),
                    system_prompt=_SYSTEM_ARENA_JUDGE + "\nTrả về JSON theo schema `BatchArenaVerdict` (`verdicts[]` gồm từng `item_id`).",
                    schema=BatchArenaVerdict.model_json_schema(),
                    timeout_s=240.0,
                    max_output_tokens=6144,
                    model_override=judge_model,
                )
                bv = BatchArenaVerdict.model_validate_json(raw_txt)
                by_iid_v = {v.item_id: v for v in bv.verdicts}
                saved_cnt = 0
                for row in batch_rows:
                    iid = row["id"]
                    v = by_iid_v.get(iid)
                    if v is None:
                        continue
                    c2s = map_by_iid[iid]
                    by_sys_new = {c2s[sc.cand_id]: sc.model_dump() for sc in v.scores if sc.cand_id in c2s}
                    if len(by_sys_new) == len(sys_names):
                        rec = {"item_id": iid, "judge_model": used_m, "by_system": by_sys_new}
                        _append_cache(judge_cache_path, rec)
                        cache[iid] = rec
                        for sn in sys_names:
                            raw_scores[sn].append(by_sys_new[sn])
                        saved_cnt += 1
                batch_ok = (saved_cnt == len(batch_rows))
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                print(f"[JUDGE BATCH FALLBACK] {b_ids}: {exc}", flush=True)

            if not batch_ok:
                for row in batch_rows:
                    iid = row["id"]
                    if iid in cache and set(sys_names).issubset(set((cache[iid].get("by_system") or {}).keys())):
                        continue
                    pl, c2s = _build_item_payload(row)
                    raw_txt, _tin, _tout, used_m = judge_port.extract_raw(
                        prompt=json.dumps(pl, ensure_ascii=False),
                        system_prompt=_SYSTEM_ARENA_JUDGE,
                        schema=ArenaItemVerdict.model_json_schema(),
                        timeout_s=240.0,
                        max_output_tokens=2048,
                        model_override=judge_model,
                    )
                    v = ArenaItemVerdict.model_validate_json(raw_txt)
                    by_sys_new = {c2s[sc.cand_id]: sc.model_dump() for sc in v.scores if sc.cand_id in c2s}
                    if len(by_sys_new) == len(sys_names):
                        rec = {"item_id": iid, "judge_model": used_m, "by_system": by_sys_new}
                        _append_cache(judge_cache_path, rec)
                        cache[iid] = rec
                        for sn in sys_names:
                            raw_scores[sn].append(by_sys_new[sn])

        for sn in sys_names:
            sc_list = raw_scores[sn]
            if not sc_list:
                continue
            judge_summary[sn] = {
                "n_judged": len(sc_list),
                "judge_pass_rate": round(sum(1 for x in sc_list if x["passed"]) / len(sc_list), 4),
                "mean_correctness_1_5": round(statistics.mean(x["correctness_1_5"] for x in sc_list), 3),
                "mean_coherence_1_5": round(statistics.mean(x["coherence_1_5"] for x in sc_list), 3),
                "mean_fidelity_1_5": round(statistics.mean(x["fidelity_1_5"] for x in sc_list), 3),
                "mean_normalization_1_5": round(
                    statistics.mean(x["normalization_1_5"] for x in sc_list if "normalization_1_5" in x), 3
                ) if any("normalization_1_5" in x for x in sc_list) else 0.0,
                "mean_routing_1_5": round(
                    statistics.mean(x["routing_1_5"] for x in sc_list if "routing_1_5" in x), 3
                ) if any("routing_1_5" in x for x in sc_list) else 0.0,
            }

    report = {
        "index_dir": str(index_dir),
        "n_held_out": len(test_rows),
        "n_unseen": len(unseen_rows),
        "judge_model": judge_model if not args.skip_judge else "skipped",
        "systems_deterministic": per_system_metrics,
        "systems_agy_judge": judge_summary,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compact Markdown summary for NotebookLM distill-results
    md_lines = [
        "# Kết quả Benchmark Arena: 4 AI Local (GGUF CPU) vs Baseline Tất định",
        "",
        f"- **Index:** `{index_dir}` | **Held-out Test:** `{len(test_rows)}` | **Unseen Adversarial:** `{len(unseen_rows)}` | **Trọng tài LLM:** `{report['judge_model']}`",
        "",
        "| Hệ thống | Size (MB) | Cold Start (ms) | Det Pass | Degraded Pass | Safe Refusal (Unseen60) | Route Acc | Budget Acc | Fidelity Accept | CPU Plan p50 (ms) | CPU Rewrite p50 (ms) | AGY Pass | Corr | Coh | Fid | Norm | Route (LLM) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sn, dm in per_system_metrics.items():
        jm = judge_summary.get(sn) or {}
        md_lines.append(
            f"| `{sn}` | {dm['model_size_mb']} | {dm['cold_start_ms']} | {dm['det_pass_rate']} | {dm['degraded_det_pass_rate']} | {dm['unseen_safe_refusal_count']} | "
            f"{dm['route_mode_accuracy']} | {dm.get('budget_calibration_acc', '-')} | {dm['fidelity_accept_rate']} | {dm['planner_latency_p50_ms']} | "
            f"{dm['rewrite_latency_p50_ms']} | {jm.get('judge_pass_rate', '-')} | {jm.get('mean_correctness_1_5', '-')} | "
            f"{jm.get('mean_coherence_1_5', '-')} | {jm.get('mean_fidelity_1_5', '-')} | {jm.get('mean_normalization_1_5', '-')} | {jm.get('mean_routing_1_5', '-')} |"
        )
    Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
