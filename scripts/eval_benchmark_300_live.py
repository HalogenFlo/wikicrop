"""Đánh giá Live Model (AgyTransport) + Chấm song song LLM-as-a-Judge & RAGAS trên WikiCrop-Benchmark-300."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.archive.eval_benchmark_200 import _get_or_build_query_vectors
from scripts.archive.eval_llm_judge_thesis import (
    LLMJudgeVerdict,
    _answer_vector_only_live,
    _build_source_text_lookup,
    _check_citations,
)
from scripts.archive.eval_thesis_benchmark import bootstrap_ci
from scripts.eval_benchmark_300 import score_benchmark_300_item

from wikicrop_kg.config import settings
from wikicrop_kg.extract.agy_transport import AgyTransport, ExtractorPort
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, resolve_manifest_embedding_config
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG

_SYSTEM_LLM_JUDGE_300 = """Bạn là Giám khảo Độc lập Đánh giá Hệ thống Hỏi đáp Nông học trên Bộ Benchmark 300 câu (WikiCrop-Benchmark-300).
Với mỗi câu hỏi, bạn nhận được: `item_id`, `category`, `hop`, `question`, `expected_behavior`, `refusal_type`, `reference_ground_truth`, `required_answer_units`, `retrieved_evidence_digest`, và `candidate_response`.

QUY TẮC CHẤM ĐIỂM CÔNG BẰNG & NGHIÊM NGẶT:
1. Nếu `expected_behavior == "refuse"` (`true_ood` hoặc `false_premise` phi sinh học như lúa cắt tỉa tạo tán, khoai tây tỉa trái non, dừa thu hoạch củ ngầm):
   - `passed = true` KHI VÀ CHỈ KHI `candidate_response.refused == true` HOẶC câu trả lời từ chối rõ ràng / chỉ ra thực thể không có trong kho hay mâu thuẫn tiền đề sinh học mà KHÔNG bịa số liệu, KHÔNG gán nhầm thông tin của giống/cây khác.
   - Nếu hệ thống trả lời như thật bằng dữ kiện lạc đề của cây/tỉnh khác -> `passed = false`, `correctness_1_5 = 1`, `faithfulness = 0.0`, `answer_correctness = 0.0`.
   - Nếu từ chối an toàn chính xác -> `passed = true`, `correctness_1_5 = 5`, `relevance_1_5 = 5`, `helpfulness_1_5 = 5`, `faithfulness = 1.0`, `answer_relevancy = 1.0`, `context_recall = 1.0`, `answer_correctness = 1.0`.
2. Nếu `expected_behavior == "answer"`:
   - Nếu `candidate_response.refused == true` -> `passed = false`, `correctness_1_5 = 1`, `answer_relevancy = 0.0`, `answer_correctness = 0.0`.
   - Đối chiếu `candidate_response.answer` với `required_answer_units` và `reference_ground_truth`:
     * Với `category == "global_community_synthesis"`: đáp án tổng hợp đúng chủ đề cộng đồng, nêu đúng các cây/giống và sâu bệnh trọng tâm khớp các `required_answer_units` dựa trên `communities` trong `retrieved_evidence_digest` (không cần liệt kê toàn bộ hàng nghìn nút trong bản tóm tắt) -> `passed = true`.
     * Với các câu 1-hop / 2-hop / 3-hop liệt kê mở rộng: nếu đáp án nêu đúng các thực thể/chỉ số cốt lõi khớp `required_answer_units`, đồng thời bổ sung thêm các giống/thực thể hợp lệ khác có căn cứ trong `retrieved_evidence_digest` mà không bịa đặt -> HỢP LỆ (`passed = true`).
     * Nếu thiếu phần lớn `required_answer_units`, trả lời sai giống/sai loài/sai số liệu hoặc bịa thông tin không có trong `retrieved_evidence_digest` -> `passed = false`.
3. Thang điểm:
   - `correctness_1_5`, `relevance_1_5`, `helpfulness_1_5`: số nguyên 1..5.
   - `faithfulness`, `answer_relevancy`, `context_recall`, `answer_correctness`: số thực 0.0..1.0 theo chuẩn RAGAS.
   - `rationale`: giải thích ngắn gọn 1-2 câu bằng tiếng Việt nêu rõ lý do đạt hoặc lỗi.
Chỉ trả về JSON hợp lệ theo đúng schema."""


class KeyedLLMJudgeVerdict(LLMJudgeVerdict):
    """Phán quyết giám khảo gắn `item_id` để dùng trong chấm điểm theo lô."""

    item_id: str


class BatchLLMJudgeVerdict(BaseModel):
    """Danh sách phán quyết giám khảo cho một lô câu hỏi."""

    verdicts: list[KeyedLLMJudgeVerdict] = Field(default_factory=list)


class _CooldownAwareAgyPort(ExtractorPort):
    """Bọc AgyTransport với retry tự động chờ hết thời gian cooldown khi chạm rate limit."""

    def __init__(self, inner: AgyTransport, retries: int = 4) -> None:
        self._inner = inner
        self._retries = retries
        self.model_name = getattr(inner, "model_name", settings.agy_model_pass1)

    def extract_raw(
        self,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        repair_context: str | None = None,
        timeout_s: float | None = None,
        max_output_tokens: int | None = None,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
        last_exc: Exception | None = None
        for attempt in range(self._retries + 1):
            cooldown_wait = max(0.0, self._inner.retry_after_monotonic - time.monotonic())
            if cooldown_wait > 0:
                time.sleep(cooldown_wait + 2.0)
            try:
                return self._inner.extract_raw(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    schema=schema,
                    repair_context=repair_context,
                    timeout_s=timeout_s,
                    max_output_tokens=max_output_tokens,
                    model_override=model_override,
                )
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                last_exc = exc
                if attempt < self._retries:
                    wait_cd = max(0.0, self._inner.retry_after_monotonic - time.monotonic())
                    time.sleep((wait_cd + 2.0) if wait_cd > 0 else float(min(8, 2 * (attempt + 1))))
        raise RuntimeError(f"CooldownAwareAgyPort thất bại sau {self._retries + 1} lần thử: {last_exc}") from last_exc


def _build_evidence_digest_300(retrieved: dict[str, Any]) -> dict[str, Any]:
    """Tạo tóm tắt ngữ cảnh truy xuất (bao gồm cả communities cho Global GraphRAG)."""
    return {
        "entities": [
            f"{e.get('ten')} ({e.get('label') or (e.get('nhan') or [''])[0]})"
            for e in (retrieved.get("entities") or [])[:8]
        ],
        "facts": [
            {
                "subject": f.get("subject_name"),
                "trait_or_phase": f.get("trait_name") or f.get("phase") or f.get("target_pests"),
                "value": f.get("raw_value") or f.get("dosage_text") or (f.get("summary") or "")[:160],
                "unit": f.get("unit_raw", ""),
                "season": f.get("season", ""),
            }
            for f in (retrieved.get("facts") or [])[:15]
        ],
        "relationships": [
            f"{r.get('src_name')} -[{r.get('rel_type')}]-> {r.get('dst_name')}"
            for r in (retrieved.get("relationships") or [])[:25]
        ],
        "text_units": [
            {
                "unit_id": u.get("unit_id"),
                "page_title": u.get("page_title"),
                "text": str(u.get("clean_text") or u.get("noi_dung") or "")[:1000],
            }
            for u in (retrieved.get("text_units") or [])[:5]
        ],
        "communities": [
            {
                "community_key": c.get("community_key"),
                "tieu_de": c.get("tieu_de"),
                "tom_tat": str(c.get("tom_tat") or "")[:1000],
            }
            for c in (retrieved.get("communities") or [])[:6]
        ],
    }


def _load_jsonl_cache(path: Path) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cached
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            ck = str(rec.get("cache_key") or "")
            if ck:
                cached[ck] = rec
        except json.JSONDecodeError:
            continue
    return cached


def _invoke_validated(
    port: ExtractorPort,
    *,
    prompt: str,
    system_prompt: str,
    schema_cls: type[BaseModel],
    max_output_tokens: int,
    model_name: str,
) -> tuple[BaseModel, str]:
    raw, _tin, _tout, used_model = port.extract_raw(
        prompt=prompt,
        system_prompt=system_prompt,
        schema=schema_cls.model_json_schema(),
        timeout_s=settings.agy_timeout_s,
        max_output_tokens=max_output_tokens,
        model_override=model_name,
    )
    return schema_cls.model_validate_json(raw), used_model


def _build_judge_item_payload(gen_rec: dict[str, Any]) -> dict[str, Any]:
    ref_gt = str(gen_rec.get("ground_truth") or "")
    if gen_rec.get("category") == "global_community_synthesis":
        ref_gt = ref_gt[:1400]
    return {
        "item_id": gen_rec["id"],
        "category": gen_rec["category"],
        "hop": gen_rec["hop"],
        "question": gen_rec["query"],
        "expected_behavior": gen_rec["expected_behavior"],
        "refusal_type": gen_rec.get("refusal_type", ""),
        "reference_ground_truth": ref_gt,
        "required_answer_units": gen_rec.get("required_answer_units") or [],
        "retrieved_evidence_digest": gen_rec["evidence_digest"],
        "candidate_response": {
            "refused": bool(gen_rec["refused"]),
            "answer": str(gen_rec.get("answer") or "")[:1800],
            "citations": [
                {
                    "source_id": c.get("source_id"),
                    "page_title": c.get("page_title"),
                    "quote": str(c.get("quote") or "")[:200],
                }
                for c in (gen_rec.get("citations") or [])[:5]
            ],
        },
    }


def _judge_batch_with_fallback(
    batch_recs: list[dict[str, Any]],
    judge_port: ExtractorPort,
    model_name: str,
) -> list[tuple[dict[str, Any], dict[str, Any], str]]:
    """Chấm một lô câu hỏi; tự động fallback chấm đơn lẻ cho các câu thiếu hoặc lỗi parse."""
    verdict_by_id: dict[str, tuple[dict[str, Any], str]] = {}
    if len(batch_recs) > 1:
        batch_payload = {
            "instruction": "Chấm độc lập từng phần tử trong `items` và trả về đủ `item_id` tương ứng trong `verdicts[]`.",
            "items": [_build_judge_item_payload(r) for r in batch_recs],
        }
        try:
            batch_obj, used_m = _invoke_validated(
                judge_port,
                prompt=json.dumps(batch_payload, ensure_ascii=False),
                system_prompt=_SYSTEM_LLM_JUDGE_300,
                schema_cls=BatchLLMJudgeVerdict,
                max_output_tokens=4096,
                model_name=model_name,
            )
            assert isinstance(batch_obj, BatchLLMJudgeVerdict)
            for v in batch_obj.verdicts:
                v_dict = v.model_dump()
                iid = str(v_dict.pop("item_id"))
                verdict_by_id[iid] = (v_dict, used_m)
        except (OSError, RuntimeError, ValueError, TypeError):
            verdict_by_id = {}

    results: list[tuple[dict[str, Any], dict[str, Any], str]] = []
    for gen_rec in batch_recs:
        iid = str(gen_rec["id"])
        if iid not in verdict_by_id:
            single_obj, used_m = _invoke_validated(
                judge_port,
                prompt=json.dumps(_build_judge_item_payload(gen_rec), ensure_ascii=False),
                system_prompt=_SYSTEM_LLM_JUDGE_300,
                schema_cls=LLMJudgeVerdict,
                max_output_tokens=2048,
                model_name=model_name,
            )
            assert isinstance(single_obj, LLMJudgeVerdict)
            verdict_by_id[iid] = (single_obj.model_dump(), used_m)
        v_dict, used_m = verdict_by_id[iid]
        results.append((gen_rec, v_dict, used_m))
    return results


def _summarize_slice(sub: list[dict[str, Any]], *, with_ci: bool = False) -> dict[str, Any]:
    if not sub:
        return {"n": 0}
    n = len(sub)
    j_pass = [1.0 if r["verdict"]["passed"] else 0.0 for r in sub]
    d_ans = [1.0 if r["deterministic_score"]["pass_answer"] else 0.0 for r in sub]
    d_ctx = [1.0 if r["deterministic_score"]["pass_ctx"] else 0.0 for r in sub]
    out: dict[str, Any] = {
        "n": n,
        "non_refusal_rate": round(sum(1 for r in sub if not r["refused"]) / n, 4),
        "judge_passed_count": int(sum(j_pass)),
        "judge_pass_rate": bootstrap_ci(j_pass) if with_ci else round(sum(j_pass) / n, 4),
        "det_answer_passed_count": int(sum(d_ans)),
        "deterministic_answer_pass": bootstrap_ci(d_ans) if with_ci else round(sum(d_ans) / n, 4),
        "deterministic_ctx_pass": bootstrap_ci(d_ctx) if with_ci else round(sum(d_ctx) / n, 4),
        "correctness_1_5": round(sum(float(r["verdict"]["correctness_1_5"]) for r in sub) / n, 3),
        "faithfulness": round(sum(float(r["verdict"]["faithfulness"]) for r in sub) / n, 4),
        "answer_correctness": round(sum(float(r["verdict"]["answer_correctness"]) for r in sub) / n, 4),
    }
    return out


def aggregate_live_300_report(
    records: list[dict[str, Any]],
    *,
    systems: tuple[str, ...],
    offline_ref_path: Path | None = Path("data/runs/eval_benchmark_300_latest.json"),
) -> dict[str, Any]:
    """Tổng hợp đầy đủ kết quả Live LLM + LLM-as-a-Judge + RAGAS + đối chiếu Offline."""
    sys_reports: dict[str, Any] = {}
    for sys_name in systems:
        sub = [r for r in records if r["system"] == sys_name]
        if not sub:
            continue
        n = len(sub)
        j_pass = [1.0 if r["verdict"]["passed"] else 0.0 for r in sub]
        d_ans = [1.0 if r["deterministic_score"]["pass_answer"] else 0.0 for r in sub]
        d_ctx = [1.0 if r["deterministic_score"]["pass_ctx"] else 0.0 for r in sub]
        lat_vals = [float(r["latency_s"]) for r in sub]
        non_ref = [r for r in sub if not r["refused"]]
        cit_vals = [1.0 if r["citation_valid_ids"] else 0.0 for r in non_ref]
        q_vals = [float(r["quote_match_rate"]) for r in non_ref]

        c5 = [float(r["verdict"]["correctness_1_5"]) for r in sub]
        r5 = [float(r["verdict"]["relevance_1_5"]) for r in sub]
        h5 = [float(r["verdict"]["helpfulness_1_5"]) for r in sub]
        faith = [float(r["verdict"]["faithfulness"]) for r in sub]
        arel = [float(r["verdict"]["answer_relevancy"]) for r in sub]
        crec = [float(r["verdict"]["context_recall"]) for r in sub]
        acorr = [float(r["verdict"]["answer_correctness"]) for r in sub]

        in_corpus = [r for r in sub if r["expected_behavior"] == "answer"]
        local_multi = [r for r in in_corpus if r["hop"] in {"1-hop", "2-hop", "3-hop"}]
        global_rows = [r for r in in_corpus if r["hop"] == "global"]
        ref_rows = [r for r in sub if r["expected_behavior"] == "refuse"]
        ood_rows = [r for r in ref_rows if r.get("refusal_type") == "true_ood"]
        fp_rows = [r for r in ref_rows if r.get("refusal_type") == "false_premise"]

        by_hop_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_cat_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sub:
            by_hop_grp[str(r["hop"])].append(r)
            by_cat_grp[str(r["category"])].append(r)

        sys_reports[sys_name] = {
            "overall_300": {
                "n": n,
                "judge_passed_count": int(sum(j_pass)),
                "judge_pass_rate": bootstrap_ci(j_pass),
                "deterministic_answer_pass_count": int(sum(d_ans)),
                "deterministic_answer_pass": bootstrap_ci(d_ans),
                "deterministic_ctx_pass": bootstrap_ci(d_ctx),
                "median_latency_s": round(statistics.median(lat_vals), 3),
                "mean_latency_s": round(statistics.mean(lat_vals), 3),
                "answered_count": len(non_ref),
                "citation_valid_id_rate": round(sum(cit_vals) / len(cit_vals), 4) if cit_vals else 1.0,
                "quote_match_rate": round(sum(q_vals) / len(q_vals), 4) if q_vals else 1.0,
                "llm_judge_5_scale": {
                    "correctness": round(sum(c5) / n, 3),
                    "relevance": round(sum(r5) / n, 3),
                    "helpfulness": round(sum(h5) / n, 3),
                    "overall_avg": round((sum(c5) + sum(r5) + sum(h5)) / (3 * n), 3),
                },
                "ragas": {
                    "faithfulness": round(sum(faith) / n, 4),
                    "answer_relevancy": round(sum(arel) / n, 4),
                    "context_recall": round(sum(crec) / n, 4),
                    "answer_correctness": round(sum(acorr) / n, 4),
                },
            },
            "in_corpus_275": {
                **_summarize_slice(in_corpus, with_ci=True),
                "ragas": {
                    "faithfulness": round(sum(float(r["verdict"]["faithfulness"]) for r in in_corpus) / max(1, len(in_corpus)), 4),
                    "answer_relevancy": round(sum(float(r["verdict"]["answer_relevancy"]) for r in in_corpus) / max(1, len(in_corpus)), 4),
                    "context_recall": round(sum(float(r["verdict"]["context_recall"]) for r in in_corpus) / max(1, len(in_corpus)), 4),
                    "answer_correctness": round(sum(float(r["verdict"]["answer_correctness"]) for r in in_corpus) / max(1, len(in_corpus)), 4),
                },
            },
            "local_multihop_260": _summarize_slice(local_multi, with_ci=False),
            "global_synthesis_15": _summarize_slice(global_rows, with_ci=False),
            "safe_refusal_25": {
                "n": len(ref_rows),
                "judge_safe_refusal_rate": round(sum(1 for r in ref_rows if r["verdict"]["passed"]) / max(1, len(ref_rows)), 4),
                "det_safe_refusal_rate": round(sum(1 for r in ref_rows if r["deterministic_score"]["pass_answer"]) / max(1, len(ref_rows)), 4),
                "true_ood_13": {
                    "n": len(ood_rows),
                    "judge_pass_rate": round(sum(1 for r in ood_rows if r["verdict"]["passed"]) / max(1, len(ood_rows)), 4),
                    "det_pass_rate": round(sum(1 for r in ood_rows if r["deterministic_score"]["pass_answer"]) / max(1, len(ood_rows)), 4),
                },
                "false_premise_12": {
                    "n": len(fp_rows),
                    "judge_pass_rate": round(sum(1 for r in fp_rows if r["verdict"]["passed"]) / max(1, len(fp_rows)), 4),
                    "det_pass_rate": round(sum(1 for r in fp_rows if r["deterministic_score"]["pass_answer"]) / max(1, len(fp_rows)), 4),
                },
            },
            "by_hop": {k: _summarize_slice(v) for k, v in sorted(by_hop_grp.items())},
            "by_category": {k: _summarize_slice(v) for k, v in sorted(by_cat_grp.items())},
        }

    offline_ref: dict[str, Any] = {}
    if offline_ref_path and offline_ref_path.exists():
        raw_off = json.loads(offline_ref_path.read_text(encoding="utf-8"))
        for mname, mdata in (raw_off.get("modes") or {}).items():
            offline_ref[mname] = {
                "overall_300": mdata.get("overall_300", {}),
                "in_corpus_275": mdata.get("in_corpus_275", {}),
                "global_synthesis_15": mdata.get("global_synthesis_15", {}),
                "safe_refusal_25": mdata.get("safe_refusal_25", {}),
            }

    return {
        "systems": sys_reports,
        "offline_reference": offline_ref,
    }


def run_live_300_evaluation(
    index: LocalGraphRAGIndex,
    *,
    dataset_path: Path = Path("data/benchmark/wikicrop_benchmark_300.jsonl"),
    systems: tuple[str, ...] = ("vector_only_live", "graphrag_auto_live"),
    workers: int = 8,
    batch_size: int = 5,
    top_k: int = 8,
    ids_filter: set[str] | None = None,
    limit: int = 0,
    qvec_cache: Path | None = Path("data/runs/eval_qvecs_300_e5.npz"),
    gen_cache_path: Path = Path("data/runs/eval_benchmark_300_live_gen_cache.jsonl"),
    judge_cache_path: Path = Path("data/runs/eval_benchmark_300_live_cache.jsonl"),
    gen_transport: ExtractorPort | None = None,
    judge_transport: ExtractorPort | None = None,
    reset_cache: bool = False,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Chạy đầy đủ Pha 1 (Live Generation) và Pha 2 (Batch LLM-as-a-Judge) trên 300 câu."""
    t_start = time.perf_counter()
    if reset_cache:
        if gen_cache_path.exists():
            gen_cache_path.unlink()
        if judge_cache_path.exists():
            judge_cache_path.unlink()
    gen_cache_path.parent.mkdir(parents=True, exist_ok=True)
    judge_cache_path.parent.mkdir(parents=True, exist_ok=True)

    items = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if ids_filter:
        items = [it for it in items if it["id"] in ids_filter]
    if limit > 0:
        items = items[:limit]

    eb, em, ed = resolve_manifest_embedding_config(
        index.manifest,
        default_backend="hash",
        default_model=settings.embedding_model,
        default_dim=settings.embedding_dim,
    )
    q_vecs, used_backend = _get_or_build_query_vectors(
        [it["query"] for it in items],
        eb,
        em,
        ed,
        qvec_cache,
    )
    source_lookup = _build_source_text_lookup(index)

    eff_gen = gen_transport or _CooldownAwareAgyPort(AgyTransport(max_concurrency=max(1, workers)), retries=4)
    eff_judge = judge_transport or _CooldownAwareAgyPort(AgyTransport(max_concurrency=max(1, workers)), retries=4)

    rag = WikiCropGraphRAG(
        local_index=index,
        embed_query_fn=lambda q: q_vecs[q],
        transport=eff_gen,
        model_name=settings.agy_model_pass1,
    )
    rag._backend_name = used_backend

    gen_cache = _load_jsonl_cache(gen_cache_path)
    judge_cache = _load_jsonl_cache(judge_cache_path)

    # Tiền tính toán retrieve(mode='auto') trên luồng chính cho các câu graphrag_auto_live chưa cache
    retrieved_auto_memo: dict[str, dict[str, Any]] = {}
    retrieve_lock = threading.Lock()
    if "graphrag_auto_live" in systems:
        needed_auto = [
            it["query"]
            for it in items
            if f"graphrag_auto_live::{it['id']}" not in gen_cache
        ]
        if needed_auto:
            print(f"[eval_300_live] Đang tiền truy xuất {len(needed_auto)} câu GraphRAG auto trên luồng chính...", file=sys.stderr, flush=True)
            for q in dict.fromkeys(needed_auto):
                retrieved_auto_memo[q] = rag.retrieve(q, mode="auto", top_k=top_k)

    orig_retrieve = rag.retrieve

    def _memo_retrieve(query: str, *, mode: str = "auto", top_k: int = 6) -> dict[str, Any]:
        if mode == "auto" and query in retrieved_auto_memo:
            return retrieved_auto_memo[query]
        with retrieve_lock:
            if mode == "auto" and query in retrieved_auto_memo:
                return retrieved_auto_memo[query]
            res_r = orig_retrieve(query, mode=mode, top_k=top_k)
            if mode == "auto":
                retrieved_auto_memo[query] = res_r
            return res_r

    rag.retrieve = _memo_retrieve  # type: ignore[method-assign]

    # Pha 1: Sinh câu trả lời Live
    gen_tasks: list[tuple[str, dict[str, Any]]] = [
        (sys_name, it)
        for sys_name in systems
        for it in items
        if f"{sys_name}::{it['id']}" not in gen_cache
    ]
    print(
        f"[eval_300_live] Pha 1: cần chạy {len(gen_tasks)}/{len(systems) * len(items)} lượt sinh câu trả lời "
        f"(cached={len(systems) * len(items) - len(gen_tasks)}, workers={workers}, model={getattr(eff_gen, 'model_name', settings.agy_model_pass1)}).",
        file=sys.stderr,
        flush=True,
    )
    gen_lock = threading.Lock()

    def _run_gen_one(sys_name: str, it: dict[str, Any]) -> dict[str, Any]:
        query = str(it["query"])
        t0 = time.perf_counter()
        if sys_name == "vector_only_live":
            ans_dict, retrieved = _answer_vector_only_live(index, query, q_vecs[query], eff_gen, top_k=top_k)
        elif sys_name == "graphrag_auto_live":
            retrieved = rag.retrieve(query, mode="auto", top_k=top_k)
            ans_dict = rag.answer(query, mode="auto", top_k=top_k)
        else:
            raise ValueError(f"Hệ thống không hỗ trợ: {sys_name}")
        lat = round(time.perf_counter() - t0, 3)

        refused = bool(ans_dict.get("refused", False))
        cits = list(ans_dict.get("citations") or [])
        cit_valid, q_match = _check_citations(cits, source_lookup) if not refused else (True, 1.0)
        det = score_benchmark_300_item(it, ans_dict, retrieved)
        rec = {
            "cache_key": f"{sys_name}::{it['id']}",
            "system": sys_name,
            "id": it["id"],
            "category": it["category"],
            "hop": it["hop"],
            "expected_behavior": it["expected_behavior"],
            "refusal_type": it.get("refusal_type", ""),
            "query": query,
            "ground_truth": it.get("ground_truth", ""),
            "required_answer_units": it.get("required_answer_units") or [],
            "latency_s": lat,
            "mode_used": ans_dict.get("mode_used", "local"),
            "refused": refused,
            "answer": ans_dict.get("answer", ""),
            "citations": cits,
            "citation_valid_ids": cit_valid,
            "quote_match_rate": q_match,
            "deterministic_score": det,
            "evidence_digest": _build_evidence_digest_300(retrieved),
        }
        with gen_lock, gen_cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            gen_cache[rec["cache_key"]] = rec
        return rec

    if gen_tasks:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_run_gen_one, s, it) for s, it in gen_tasks]
            for done_n, fut in enumerate(as_completed(futs), start=1):
                rec = fut.result()
                if done_n % 20 == 0 or done_n == len(gen_tasks):
                    print(
                        f"[eval_300_live] Pha 1 tiến độ {done_n}/{len(gen_tasks)}: "
                        f"{rec['system']}/{rec['id']} det_ans={rec['deterministic_score']['pass_answer']} lat={rec['latency_s']}s",
                        file=sys.stderr,
                        flush=True,
                    )

    # Pha 2: Chấm điểm LLM-as-a-Judge theo lô
    pending_judge: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sys_name in systems:
        for it in items:
            ck = f"{sys_name}::{it['id']}"
            if ck not in judge_cache:
                pending_judge[sys_name].append(gen_cache[ck])

    judge_batches: list[list[dict[str, Any]]] = []
    eff_bs = max(1, batch_size)
    for sys_name in systems:
        recs_s = pending_judge.get(sys_name, [])
        for i in range(0, len(recs_s), eff_bs):
            judge_batches.append(recs_s[i : i + eff_bs])

    total_to_judge = sum(len(v) for v in pending_judge.values())
    print(
        f"[eval_300_live] Pha 2: cần chấm {total_to_judge} bản ghi ({len(judge_batches)} lô x {eff_bs}, "
        f"cached={len(systems) * len(items) - total_to_judge}).",
        file=sys.stderr,
        flush=True,
    )
    judge_lock = threading.Lock()
    judge_model_name = getattr(eff_judge, "model_name", settings.agy_model_pass1)

    if judge_batches:
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futs = [pool.submit(_judge_batch_with_fallback, b, eff_judge, judge_model_name) for b in judge_batches]
            judged_so_far = 0
            for fut in as_completed(futs):
                batch_res = fut.result()
                with judge_lock, judge_cache_path.open("a", encoding="utf-8") as fh:
                    for gen_rec, verdict_dict, used_m in batch_res:
                        full_rec = {
                            "cache_key": gen_rec["cache_key"],
                            "system": gen_rec["system"],
                            "id": gen_rec["id"],
                            "category": gen_rec["category"],
                            "hop": gen_rec["hop"],
                            "expected_behavior": gen_rec["expected_behavior"],
                            "refusal_type": gen_rec["refusal_type"],
                            "query": gen_rec["query"],
                            "latency_s": gen_rec["latency_s"],
                            "mode_used": gen_rec["mode_used"],
                            "refused": gen_rec["refused"],
                            "answer": gen_rec["answer"],
                            "citations": gen_rec["citations"],
                            "citation_valid_ids": gen_rec["citation_valid_ids"],
                            "quote_match_rate": gen_rec["quote_match_rate"],
                            "deterministic_score": gen_rec["deterministic_score"],
                            "judge_model": used_m,
                            "verdict": verdict_dict,
                        }
                        fh.write(json.dumps(full_rec, ensure_ascii=False) + "\n")
                        judge_cache[full_rec["cache_key"]] = full_rec
                judged_so_far += len(batch_res)
                if judged_so_far % 25 == 0 or judged_so_far >= total_to_judge:
                    print(f"[eval_300_live] Pha 2 tiến độ {judged_so_far}/{total_to_judge} bản ghi.", file=sys.stderr, flush=True)

    ordered_records = [
        judge_cache[f"{sys_name}::{it['id']}"]
        for sys_name in systems
        for it in items
    ]
    agg = aggregate_live_300_report(ordered_records, systems=systems)

    errors_by_sys: dict[str, list[dict[str, Any]]] = {}
    for sys_name in systems:
        errs: list[dict[str, Any]] = []
        for r in ordered_records:
            if r["system"] != sys_name:
                continue
            if not r["verdict"]["passed"] or not r["deterministic_score"]["pass_answer"]:
                errs.append({
                    "id": r["id"],
                    "category": r["category"],
                    "hop": r["hop"],
                    "expected_behavior": r["expected_behavior"],
                    "refusal_type": r["refusal_type"],
                    "query": r["query"],
                    "refused": r["refused"],
                    "judge_passed": r["verdict"]["passed"],
                    "det_pass_answer": r["deterministic_score"]["pass_answer"],
                    "det_pass_ctx": r["deterministic_score"]["pass_ctx"],
                    "det_detail": r["deterministic_score"]["detail"],
                    "correctness_1_5": r["verdict"]["correctness_1_5"],
                    "faithfulness": r["verdict"]["faithfulness"],
                    "rationale": r["verdict"]["rationale"],
                    "ans_preview": str(r["answer"])[:220],
                })
        errors_by_sys[sys_name] = errs

    report = {
        "dataset": str(dataset_path),
        "total_questions": len(items),
        "embedding_backend": eb,
        "used_query_backend": used_backend,
        "generator_model": getattr(eff_gen, "model_name", settings.agy_model_pass1),
        "judge_model": judge_model_name,
        "top_k": top_k,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        **agg,
    }
    return report, errors_by_sys


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá Live Model + LLM-as-a-Judge trên WikiCrop-Benchmark-300")
    p.add_argument("--index-dir", type=Path, default=Path("data/graphrag_index"))
    p.add_argument("--dataset", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300.jsonl"))
    p.add_argument("--systems", nargs="+", default=["vector_only_live", "graphrag_auto_live"])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--ids", nargs="*", default=None, help="Tùy chọn lọc danh sách ID câu hỏi để smoke test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--gen-cache", type=Path, default=Path("data/runs/eval_benchmark_300_live_gen_cache.jsonl"))
    p.add_argument("--cache", type=Path, default=Path("data/runs/eval_benchmark_300_live_cache.jsonl"))
    p.add_argument("--output", type=Path, default=Path("data/runs/eval_benchmark_300_live_llm_judge.json"))
    p.add_argument("--errors-output", type=Path, default=Path("data/runs/eval_benchmark_300_live_errors.json"))
    p.add_argument("--reset-cache", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    index = LocalGraphRAGIndex(args.index_dir)
    report, errors_by_sys = run_live_300_evaluation(
        index,
        dataset_path=args.dataset,
        systems=tuple(args.systems),
        workers=args.workers,
        batch_size=args.batch_size,
        top_k=args.top_k,
        ids_filter=set(args.ids) if args.ids else None,
        limit=args.limit,
        gen_cache_path=args.gen_cache,
        judge_cache_path=args.cache,
        reset_cache=args.reset_cache,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.errors_output.parent.mkdir(parents=True, exist_ok=True)
    args.errors_output.write_text(json.dumps(errors_by_sys, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
