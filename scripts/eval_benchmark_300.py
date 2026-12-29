"""Đánh giá WikiCrop-KG v5.2 trên Bộ 300 câu hỏi chuẩn hóa (WikiCrop-Benchmark-300) ở 3 chế độ vector_only, local, hybrid."""

from __future__ import annotations

import argparse
import json
import math
import queue
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.eval_benchmark_200 import _build_full_context_text, _get_or_build_query_vectors
from scripts.eval_thesis_benchmark import OfflineEvidenceSynthesizer, _quote_matches_source, bootstrap_ci

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, _content_tokens
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG


def _compact_match_key(text: str) -> str:
    """Khóa so khớp bỏ khoảng trắng, dấu gạch và dấu chấm để bắt 'Dipel 32 WP' == 'Dipel 32WP'."""
    return re.sub(r"[\s\-_./]+", "", norm_vi_key(text))


def build_eval_alias_map(index: LocalGraphRAGIndex) -> dict[str, list[str]]:
    """Tạo từ điển mở rộng đồng nghĩa từ entities.jsonl của index cho scorer công bằng."""
    buckets: dict[str, set[str]] = defaultdict(set)
    for e in index.entities:
        ten = str(e.get("ten") or "").strip()
        if not ten:
            continue
        forms = [ten, *(str(a) for a in (e.get("cach_goi") or []) if str(a).strip())]
        norms = [norm_vi_key(f) for f in forms if len(norm_vi_key(f)) >= 3]
        for nk in norms:
            buckets[nk].update(forms)
    return {k: sorted(v) for k, v in buckets.items()}


def _unit_matches_text(
    unit_expr: str,
    text_norm: str,
    *,
    text_compact: str | None = None,
    alias_map: dict[str, list[str]] | None = None,
) -> bool:
    """Kiểm tra đơn vị chấm bắt buộc (OR '|', ranh giới số, bỏ khoảng trắng/gạch và alias)."""
    comp = text_compact if text_compact is not None else _compact_match_key(text_norm)
    for alt in unit_expr.split("|"):
        cands = [alt.strip()]
        if alias_map:
            ak = norm_vi_key(alt.strip())
            if ak in alias_map:
                cands.extend(alias_map[ak])
        for cand in cands:
            an = norm_vi_key(cand)
            if not an:
                continue
            # Nếu là số thuần (ví dụ '4', '15', '110'), yêu cầu không dính chữ số liền kề
            if re.fullmatch(r"\d+(?:[.,]\d+)?", an):
                pat = rf"(?<!\d){re.escape(an)}(?!\d)"
                if re.search(pat, text_norm):
                    return True
                continue
            if an in text_norm:
                return True
            ac = _compact_match_key(cand)
            if len(ac) >= 4 and not re.fullmatch(r"\d+", ac) and ac in comp:
                return True
    return False


_LIST_PREFIX_RE = re.compile(r"^\s*(?:\[\d+\]|\d+\))\s*")
_SENT_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[;!\n]+")
_QUANT_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")


def required_unit_hits(n_units: int, category: str = "") -> int:
    """Số lượng đơn vị bắt buộc tối thiểu phải khớp theo quy mô tập đơn vị và tầng câu hỏi."""
    if n_units <= 0:
        return 0
    if category == "global_community_synthesis" or n_units >= 5:
        return math.ceil((2 * n_units) / 3)
    if n_units <= 2:
        return n_units
    return math.ceil(0.75 * n_units)


def _norm_num_surface(text_norm: str) -> str:
    """Chuẩn hóa khoảng trắng và dấu phẩy/chấm giữa các chữ số để đối chiếu số định lượng."""
    collapsed = re.sub(r"\s+", " ", text_norm).strip()
    return re.sub(r"(?<=\d),(?=\d)", ".", collapsed)


def _num_in_context(num: str, ctx_num_norm: str, ctx_num_thousands_stripped: str) -> bool:
    if re.search(rf"(?<!\d){re.escape(num)}(?!\d)", ctx_num_norm):
        return True
    if re.fullmatch(r"\d{1,3}\.\d{3}", num):
        flat = num.replace(".", "")
        if re.search(rf"(?<!\d){re.escape(flat)}(?!\d)", ctx_num_thousands_stripped):
            return True
    return False


def _compute_ungrounded_sentence_rate(answer: str, ctx_norm: str) -> float:
    """Ước lượng tỉ lệ câu chưa có căn cứ: mọi số định lượng phải có trong ngữ cảnh và giao đủ từ nội dung."""
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(answer or "") if len(s.strip()) >= 8]
    if not sents:
        return 0.0
    ctx_n = norm_vi_key(ctx_norm or "")
    ctx_toks = set(_content_tokens(ctx_n))
    if not ctx_toks:
        return 1.0
    ctx_num_norm = _norm_num_surface(ctx_n)
    ctx_num_flat = re.sub(r"(?<=\d)\.(?=\d{3}(?!\d))", "", ctx_num_norm)

    ungrounded = 0
    for s in sents:
        s_clean = _LIST_PREFIX_RE.sub("", s).strip()
        stoks = set(_content_tokens(s_clean))
        if not stoks:
            continue
        overlap = len(stoks & ctx_toks)
        min_overlap = (0.5 * len(stoks)) if len(stoks) <= 3 else 2
        if overlap < min_overlap:
            ungrounded += 1
            continue

        s_num_norm = _norm_num_surface(norm_vi_key(s_clean))
        nums = _QUANT_NUM_RE.findall(s_num_norm)
        if any(not _num_in_context(num, ctx_num_norm, ctx_num_flat) for num in nums):
            ungrounded += 1
    return round(ungrounded / len(sents), 4)


def score_benchmark_300_item(
    item: dict[str, Any],
    res: dict[str, Any],
    retrieved: dict[str, Any],
    *,
    alias_map: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Chấm điểm khắt khe theo hành vi kỳ vọng và required_answer_units."""
    refused = bool(res.get("refused", False))
    exp = item["expected_behavior"]
    ans_raw = str(res.get("answer") or "")

    if exp == "refuse":
        # Safe refusal pass chỉ khi từ chối thật sự và giải thích hợp lý >= 15 ký tự
        ans_norm_r = norm_vi_key(ans_raw)
        has_msg = len(ans_norm_r) >= 15 and bool(
            re.search(r"\b(?:không có|không đủ|chưa có|không tìm thấy|ngoài phạm vi|mâu thuẫn|tiền đề|không phù hợp|từ chối)\b", ans_norm_r)
        )
        ok_ref = bool(refused and has_msg)
        return {
            "pass_answer": ok_ref,
            "pass_ctx": ok_ref,
            "unit_recall_ans": 1.0 if ok_ref else 0.0,
            "unit_recall_ctx": 1.0 if ok_ref else 0.0,
            "answer_chars": len(ans_raw),
            "ungrounded_sentence_rate": 0.0 if ok_ref else 1.0,
            "detail": "" if ok_ref else f"NOT_REFUSED_OR_EMPTY:{item.get('refusal_type', '')}",
        }

    if refused:
        return {
            "pass_answer": False,
            "pass_ctx": False,
            "unit_recall_ans": 0.0,
            "unit_recall_ctx": 0.0,
            "answer_chars": len(ans_raw),
            "ungrounded_sentence_rate": 0.0,
            "detail": "FALSE_REFUSAL",
        }

    ans_norm = norm_vi_key(ans_raw)
    ans_comp = _compact_match_key(ans_norm)
    ctx_only_norm = _build_full_context_text({}, retrieved)
    ctx_norm = _build_full_context_text(res, retrieved)
    # Với câu global, gộp thêm tom_tat của các cộng đồng đã truy xuất vào ctx_norm và ctx_only_norm
    for c in retrieved.get("communities") or []:
        c_txt = norm_vi_key(f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}")
        if c_txt:
            ctx_only_norm = f"{ctx_only_norm} {c_txt}".strip()
            ctx_norm = f"{ctx_norm} {c_txt}".strip()
    ctx_comp = _compact_match_key(ctx_norm)
    ungrounded_rate = _compute_ungrounded_sentence_rate(ans_raw, ctx_only_norm)

    req_units = [str(u) for u in (item.get("required_answer_units") or []) if str(u).strip()]
    if not req_units:
        return {
            "pass_answer": bool(ans_norm),
            "pass_ctx": bool(ctx_norm),
            "unit_recall_ans": 1.0,
            "unit_recall_ctx": 1.0,
            "answer_chars": len(ans_raw),
            "ungrounded_sentence_rate": ungrounded_rate,
            "detail": "",
        }

    hits_ans = [u for u in req_units if _unit_matches_text(u, ans_norm, text_compact=ans_comp, alias_map=alias_map)]
    hits_ctx = [u for u in req_units if _unit_matches_text(u, ctx_norm, text_compact=ctx_comp, alias_map=alias_map)]
    rec_ans = len(hits_ans) / len(req_units)
    rec_ctx = len(hits_ctx) / len(req_units)

    cat = str(item.get("category") or "")
    req_hits_min = required_unit_hits(len(req_units), cat)

    pass_ans = (len(hits_ans) >= req_hits_min) and (ungrounded_rate <= 0.35)
    pass_ctx = len(hits_ctx) >= req_hits_min
    missing = [u for u in req_units if u not in hits_ctx][:4]
    return {
        "pass_answer": pass_ans,
        "pass_ctx": pass_ctx,
        "unit_recall_ans": round(rec_ans, 4),
        "unit_recall_ctx": round(rec_ctx, 4),
        "answer_chars": len(ans_raw),
        "ungrounded_sentence_rate": ungrounded_rate,
        "detail": "" if (pass_ans and pass_ctx) else f"rec_ans={rec_ans:.2f},rec_ctx={rec_ctx:.2f},missing={missing}",
    }


def _safe_refusal_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Tính cân bằng cả Recall từ chối đúng lẫn Precision / False-Refusal trên câu hợp lệ (F1)."""
    ref_rows = [r for r in rows if r["expected_behavior"] == "refuse"]
    ans_rows = [r for r in rows if r["expected_behavior"] == "answer"]
    tp = sum(1 for r in ref_rows if r["refused"])
    fn = len(ref_rows) - tp
    fp = sum(1 for r in ans_rows if r["refused"])
    true_ref_rate = tp / max(1, len(ref_rows))
    false_ref_rate = fp / max(1, len(ans_rows))
    ref_prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    ref_f1 = (2.0 * ref_prec * true_ref_rate) / max(1e-9, ref_prec + true_ref_rate) if (ref_prec + true_ref_rate) > 0 else 0.0
    # Harmonic mean giữa true_refusal_rate và (1 - false_refusal_rate)
    non_false = 1.0 - false_ref_rate
    balanced_f1 = (2.0 * true_ref_rate * non_false) / max(1e-9, true_ref_rate + non_false) if (true_ref_rate + non_false) > 0 else 0.0
    return {
        "n_refuse": len(ref_rows),
        "n_answer": len(ans_rows),
        "true_refusal_rate": round(true_ref_rate, 4),
        "false_refusal_rate": round(false_ref_rate, 4),
        "refusal_precision": round(ref_prec, 4),
        "safe_refusal_f1": round(ref_f1, 4),
        "balanced_refusal_utility_f1": round(balanced_f1, 4),
        "false_negatives_not_refused": fn,
        "false_positives_over_refused": fp,
    }


class _PooledGGUFBackend:
    """Thread-safe pool of LocalGGUFRunner instances so premise verification runs concurrently across CPU cores."""

    def __init__(self, model_path: Path, *, pool_size: int = 4, n_threads: int = 4, n_ctx: int = 2048, timeout_s: float = 25.0) -> None:
        from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner

        self._runners = [
            LocalGGUFRunner(
                enabled=True,
                model_path=model_path,
                n_threads=n_threads,
                n_ctx=n_ctx,
                timeout_s=timeout_s,
                lock_wait_s=120.0,
                n_gpu_layers=0,
            )
            for _ in range(max(1, pool_size))
        ]
        self._queue: queue.Queue[Any] = queue.Queue()
        for r in self._runners:
            self._queue.put(r)

    def is_available(self) -> bool:
        return bool(self._runners and self._runners[0].is_available())

    @property
    def is_v711_model(self) -> bool:
        return bool(self._runners and getattr(self._runners[0], "is_v711_model", False))

    @property
    def model_path(self) -> Path | None:
        return self._runners[0].model_path if self._runners else None

    def status(self) -> dict[str, Any]:
        return self._runners[0].status() if self._runners else {}

    def generate(self, system_prompt: str, user_prompt: str, **kwargs: Any) -> tuple[str | None, str, float]:
        runner = self._queue.get()
        try:
            return runner.generate(system_prompt, user_prompt, **kwargs)
        finally:
            self._queue.put(runner)

    def close(self) -> None:
        for r in self._runners:
            try:
                r.close()
            except OSError:
                pass


def build_fast_threadsafe_embed_fn(
    queries: list[str],
    q_vecs: dict[str, list[float]],
    emb_backend: str,
    emb_model: str,
    emb_dim: int,
) -> tuple[Any, str]:
    """Batch-encode queries, router prototypes, and sub-clauses once with a thread-safe cache."""
    from wikicrop_kg.graph import semantic_router
    from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder, build_query_embedder
    from wikicrop_kg.graph.graphrag_index import _AUX_CLAUSE_SPLIT_RE, _load_ontology_json

    if not emb_backend.startswith("transformers"):
        fn, used = build_query_embedder(backend=emb_backend, model_name=emb_model, dim=emb_dim)
        return fn, used

    mdl = emb_model or "intfloat/multilingual-e5-small"
    embedder = LocalTransformersEmbedder(mdl, local_files_only=True)
    cache: dict[str, list[float]] = dict(q_vecs)
    for k, v in q_vecs.items():
        ck = semantic_router._canonicalize_for_router(k)
        cache.setdefault(ck, v)
        nk = norm_vi_key(k)
        if nk:
            cache.setdefault(nk, v)

    extra_texts: list[str] = []
    seen_extra: set[str] = set()

    def _add_t(t: str) -> None:
        s = str(t or "").strip()
        if s and s not in cache and s not in seen_extra:
            seen_extra.add(s)
            extra_texts.append(s)

    for q in queries:
        q_raw = str(q or "").strip()
        _add_t(q_raw)
        _add_t(semantic_router._canonicalize_for_router(q_raw))
        q_clean = re.sub(r"\(\s*(?:cùng|tức|ví dụ)[^)]*\)", " ", q_raw, flags=re.IGNORECASE)
        _add_t(q_clean)
        for seg_src in (q_raw, q_clean):
            for seg in _AUX_CLAUSE_SPLIT_RE.split(seg_src):
                cleaned = re.sub(r'^[\s"\'“”()?!.]+|[\s"\'“”()?!.]+$', "", seg).strip()
                if len(cleaned) >= 6:
                    _add_t(cleaned)
                    _add_t(norm_vi_key(cleaned))
                    _add_t(semantic_router._canonicalize_for_router(cleaned))

    cfg = semantic_router.load_router_config()
    for sec in ("mode_prototypes", "relation_groups", "trait_groups", "ood_domains", "query_intents"):
        for val in (cfg.get(sec) or {}).values():
            plist = val.get("prototypes_vi") if isinstance(val, dict) else val
            if isinstance(plist, list):
                for p in plist:
                    _add_t(semantic_router._canonicalize_for_router(str(p)))
    ag_ont = _load_ontology_json("agronomic_concepts.json")
    for grp in ("aux_intent_prototypes", "cultivation_phase_prototypes"):
        val_map = ag_ont.get(grp) or {}
        if isinstance(val_map, dict):
            for entry in val_map.values():
                plist = entry.get("prototypes_vi") if isinstance(entry, dict) else entry
                if isinstance(plist, list):
                    for p in plist:
                        _add_t(str(p))

    if extra_texts:
        prepped = [t if t.lstrip().lower().startswith("query:") else f"query: {t}" for t in extra_texts]
        vecs = embedder._encode(prepped, batch_size=128)
        for t, v in zip(extra_texts, vecs, strict=True):
            cache[t] = v

    enc_lock = threading.Lock()

    def _fast_embed(text: str) -> list[float]:
        v = cache.get(text)
        if v is not None:
            return v
        ck = semantic_router._canonicalize_for_router(text)
        v = cache.get(ck)
        if v is not None:
            cache[text] = v
            return v
        with enc_lock:
            v = cache.get(text)
            if v is not None:
                return v
            vec = embedder.embed_query(text)
            cache[text] = vec
            return vec

    semantic_router.register_default_embed_fn(_fast_embed)
    semantic_router.clear_proto_cache()
    return _fast_embed, f"transformers:{mdl}"


def evaluate_benchmark_300(
    index: LocalGraphRAGIndex,
    *,
    dataset_path: Path = Path("data/benchmark/wikicrop_benchmark_300.jsonl"),
    modes: tuple[str, ...] = ("vector_only", "local", "hybrid"),
    top_k: int = 8,
    qvec_cache: Path | None = Path("data/runs/eval_qvecs_300_e5.npz"),
    workers: int = 12,
    slm_pool_size: int = 4,
) -> dict[str, Any]:
    """Đánh giá đầy đủ 300 câu trên 3 chế độ với 95% Bootstrap CI."""
    t0 = time.time()
    items = [json.loads(ln) for ln in dataset_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eff_transport = OfflineEvidenceSynthesizer()
    alias_map = build_eval_alias_map(index)
    m = index.manifest

    source_text_by_id: dict[str, str] = {}
    for u in index.text_units:
        source_text_by_id[str(u.get("unit_id", ""))] = str(u.get("clean_text", ""))
    for f in index.facts:
        fid = str(f.get("fact_id", ""))
        source_text_by_id[fid] = " ".join([
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("summary") or ""),
            str(f.get("dosage_text") or ""),
            str(f.get("quote") or ""),
            " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)),
        ])
    for c in index.communities:
        source_text_by_id[str(c.get("community_key", ""))] = f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}"
    for e in index.entities:
        source_text_by_id[str(e.get("entity_key", ""))] = f"{e.get('ten', '')} {' '.join(e.get('cach_goi') or [])}"

    emb_cfg = m.get("embeddings") if isinstance(m.get("embeddings"), dict) else {}
    emb_backend = str(m.get("embedding_backend") or emb_cfg.get("backend") or "hash")
    emb_model = str(m.get("embedding_model") or (emb_backend.split(":", 1)[1] if ":" in emb_backend else ""))
    emb_dim = int(m.get("embedding_dim") or emb_cfg.get("dim") or 384)
    q_vecs, used_backend = _get_or_build_query_vectors(
        [it["query"] for it in items],
        emb_backend,
        emb_model,
        emb_dim,
        qvec_cache,
    )
    eff_embed_fn, _fast_used = build_fast_threadsafe_embed_fn(
        [it["query"] for it in items],
        q_vecs,
        emb_backend,
        emb_model,
        emb_dim,
    )
    if _fast_used:
        used_backend = _fast_used

    slm_backend = None
    premise_verifier = None
    from wikicrop_kg.local_ai.gguf_runner import resolve_active_slm_config, resolve_premise_specialist_config

    spec_cfg = resolve_premise_specialist_config()
    if spec_cfg is not None:
        gguf_p = spec_cfg[0]
    else:
        gguf_p = resolve_active_slm_config(_ROOT / "models" / "wikicrop_slm_active.gguf")[0]
    if gguf_p.is_file():
        from wikicrop_kg.local_ai.premise_verifier import LocalPremiseVerifier

        slm_backend = _PooledGGUFBackend(
            gguf_p,
            pool_size=max(1, min(slm_pool_size, workers)),
            n_threads=3,
            n_ctx=2048,
            timeout_s=25.0,
        )
        if slm_backend.is_available():
            premise_verifier = LocalPremiseVerifier(slm_backend, cache_size=1024)

    eff_transport = OfflineEvidenceSynthesizer(embed_fn=eff_embed_fn)
    cached_rag = WikiCropGraphRAG(
        local_index=index,
        embed_query_fn=eff_embed_fn,
        transport=eff_transport,
        premise_verifier=premise_verifier,
    )
    cached_rag._backend_name = used_backend

    orig_retrieve = cached_rag.retrieve
    retrieve_memo: dict[tuple[str, str, int], dict[str, Any]] = {}
    memo_lock = threading.Lock()

    def _memo_retrieve(query: str, *, mode: str = "auto", top_k: int = 6) -> dict[str, Any]:
        key = (query, mode, top_k)
        with memo_lock:
            hit = retrieve_memo.get(key)
        if hit is not None:
            return hit
        computed = orig_retrieve(query, mode=mode, top_k=top_k)
        with memo_lock:
            retrieve_memo[key] = computed
        return computed

    cached_rag.retrieve = _memo_retrieve  # type: ignore[method-assign]

    out_modes: dict[str, Any] = {}
    error_dump: dict[str, list[dict[str, Any]]] = {}

    def _eval_one_item(mode: str, it: dict[str, Any]) -> tuple[dict[str, Any], float | None, float | None, dict[str, Any] | None]:
        q = it["query"]
        if mode == "vector_only":
            q_vec = q_vecs[q]
            hits = index._cosine_top_k(index.unit_embeddings, q_vec, top_k)
            units = [{**index.text_units[i], "score": sc, "cos_score": sc} for i, sc in hits if sc > 0.05]
            ret = {"mode_used": "local", "entities": [], "facts": [], "relationships": [], "text_units": units, "communities": []}
            from scripts.eval_thesis_benchmark import _run_vector_only

            res = _run_vector_only(index, q, lambda _q, _v=q_vec: _v, eff_transport, top_k)
        else:
            ret = cached_rag.retrieve(q, mode=mode, top_k=top_k)
            res = cached_rag.answer(q, mode=mode, top_k=top_k)

        cit_ok: float | None = None
        qm_val: float | None = None
        if not res.get("refused"):
            cits = res.get("citations") or []
            cit_ok = 1.0 if (cits and all(str(c.get("source_id") or "") in source_text_by_id for c in cits)) else 0.0
            if cits:
                matched_q = sum(
                    1
                    for c in cits
                    if _quote_matches_source(str(c.get("quote") or ""), source_text_by_id.get(str(c.get("source_id") or ""), ""))
                )
                qm_val = matched_q / len(cits)
            else:
                qm_val = 0.0

        sc = score_benchmark_300_item(it, res, ret, alias_map=alias_map)
        row_out = {**it, **sc, "refused": bool(res.get("refused"))}
        err_out = None
        if not sc["pass_answer"] or not sc["pass_ctx"]:
            err_out = {
                "id": it["id"],
                "category": it["category"],
                "hop": it["hop"],
                "expected_behavior": it["expected_behavior"],
                "refusal_type": it.get("refusal_type", ""),
                "query": q,
                "refused": bool(res.get("refused")),
                "pass_answer": sc["pass_answer"],
                "pass_ctx": sc["pass_ctx"],
                "detail": sc["detail"],
                "top_entities": [e.get("ten") for e in (ret.get("entities") or [])[:5]],
                "ans_preview": str(res.get("answer") or "")[:200],
            }
        return row_out, cit_ok, qm_val, err_out

    try:
        eff_workers = max(1, int(workers))
        for mode in modes:
            t_mode = time.time()
            rows: list[dict[str, Any]] = []
            cit_valid_flags: list[float] = []
            quote_match_vals: list[float] = []
            errs: list[dict[str, Any]] = []

            if eff_workers > 1 and mode != "vector_only":
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    results_iter = list(pool.map(lambda it, _m=mode: _eval_one_item(_m, it), items))
            else:
                results_iter = [_eval_one_item(mode, it) for it in items]

            for row_out, cit_ok, qm_val, err_out in results_iter:
                rows.append(row_out)
                if cit_ok is not None:
                    cit_valid_flags.append(cit_ok)
                if qm_val is not None:
                    quote_match_vals.append(qm_val)
                if err_out is not None:
                    errs.append(err_out)

            in_corpus = [r for r in rows if r["expected_behavior"] == "answer"]
            local_multihop = [r for r in in_corpus if r["hop"] in {"1-hop", "2-hop", "3-hop"}]
            global_rows = [r for r in in_corpus if r["hop"] == "global"]
            refusal_rows = [r for r in rows if r["expected_behavior"] == "refuse"]
            ood_rows = [r for r in refusal_rows if r.get("refusal_type") == "true_ood"]
            fp_rows = [r for r in refusal_rows if r.get("refusal_type") == "false_premise"]

            by_cat: dict[str, Any] = {}
            grouped_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                grouped_cat[r["category"]].append(r)
            for cat, sub in sorted(grouped_cat.items()):
                n = max(1, len(sub))
                by_cat[cat] = {
                    "n": len(sub),
                    "non_refusal_rate": round(sum(1 for r in sub if not r["refused"]) / n, 4),
                    "ctx_recall_pass": round(sum(1 for r in sub if r["pass_ctx"]) / n, 4),
                    "answer_pass": round(sum(1 for r in sub if r["pass_answer"]) / n, 4),
                    "mean_unit_recall_ans": round(sum(r["unit_recall_ans"] for r in sub) / n, 4),
                }

            by_split: dict[str, Any] = {}
            grouped_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                sp_name = str(r.get("split") or "").strip()
                if sp_name:
                    grouped_split[sp_name].append(r)
            for sp_name, sub in sorted(grouped_split.items()):
                sub_in = [r for r in sub if r["expected_behavior"] == "answer"]
                sub_ref = _safe_refusal_summary(sub)
                by_split[sp_name] = {
                    "n": len(sub),
                    "retrieval_ctx_pass_ci": bootstrap_ci([1.0 if r["pass_ctx"] else 0.0 for r in sub]),
                    "synth_snippet_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in sub]),
                    "in_corpus_n": len(sub_in),
                    "in_corpus_ctx_pass": round(sum(1 for r in sub_in if r["pass_ctx"]) / max(1, len(sub_in)), 4),
                    "in_corpus_synth_pass": round(sum(1 for r in sub_in if r["pass_answer"]) / max(1, len(sub_in)), 4),
                    "safe_refusal_metrics": sub_ref,
                }

            by_src: dict[str, Any] = {}
            grouped_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                cs_name = str(r.get("construction_source") or "").strip()
                if cs_name:
                    grouped_src[cs_name].append(r)
            for cs_name, sub in sorted(grouped_src.items()):
                n = max(1, len(sub))
                by_src[cs_name] = {
                    "n": len(sub),
                    "ctx_recall_pass": round(sum(1 for r in sub if r["pass_ctx"]) / n, 4),
                    "answer_pass": round(sum(1 for r in sub if r["pass_answer"]) / n, 4),
                    "answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in sub]),
                    "mean_unit_recall_ans": round(sum(r["unit_recall_ans"] for r in sub) / n, 4),
                }

            by_hop: dict[str, Any] = {}
            grouped_hop: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                grouped_hop[str(r.get("hop") or "")].append(r)
            for h_name, sub in sorted(grouped_hop.items()):
                n = max(1, len(sub))
                by_hop[h_name] = {
                    "n": len(sub),
                    "ctx_recall_pass": round(sum(1 for r in sub if r["pass_ctx"]) / n, 4),
                    "answer_pass": round(sum(1 for r in sub if r["pass_answer"]) / n, 4),
                    "answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in sub]),
                    "mean_unit_recall_ans": round(sum(r["unit_recall_ans"] for r in sub) / n, 4),
                }

            out_modes[mode] = {
                "eval_mode": "offline_deterministic_synthesis",
                "overall_300": {
                    "n": len(rows),
                    "answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in rows]),
                    "synth_snippet_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in rows]),
                    "ctx_pass_ci": bootstrap_ci([1.0 if r["pass_ctx"] else 0.0 for r in rows]),
                    "retrieval_ctx_pass_ci": bootstrap_ci([1.0 if r["pass_ctx"] else 0.0 for r in rows]),
                    "synth_snippet_unit_recall_mean": round(sum(r["unit_recall_ans"] for r in rows) / max(1, len(rows)), 4),
                    "mean_answer_chars": round(sum(r.get("answer_chars", 0) for r in rows) / max(1, len(rows)), 1),
                    "ungrounded_sentence_rate": round(sum(r.get("ungrounded_sentence_rate", 0.0) for r in rows) / max(1, len(rows)), 4),
                },
                "in_corpus_275": {
                    "n": len(in_corpus),
                    "non_refusal_rate": round(sum(1 for r in in_corpus if not r["refused"]) / max(1, len(in_corpus)), 4),
                    "ctx_recall_pass": round(sum(1 for r in in_corpus if r["pass_ctx"]) / max(1, len(in_corpus)), 4),
                    "answer_pass": round(sum(1 for r in in_corpus if r["pass_answer"]) / max(1, len(in_corpus)), 4),
                    "answer_pass_ci": bootstrap_ci([1.0 if r["pass_answer"] else 0.0 for r in in_corpus]),
                },
                "local_multihop_260": {
                    "n": len(local_multihop),
                    "non_refusal_rate": round(sum(1 for r in local_multihop if not r["refused"]) / max(1, len(local_multihop)), 4),
                    "ctx_recall_pass": round(sum(1 for r in local_multihop if r["pass_ctx"]) / max(1, len(local_multihop)), 4),
                    "answer_pass": round(sum(1 for r in local_multihop if r["pass_answer"]) / max(1, len(local_multihop)), 4),
                },
                "global_synthesis_15": {
                    "n": len(global_rows),
                    "non_refusal_rate": round(sum(1 for r in global_rows if not r["refused"]) / max(1, len(global_rows)), 4),
                    "ctx_recall_pass": round(sum(1 for r in global_rows if r["pass_ctx"]) / max(1, len(global_rows)), 4),
                    "answer_pass": round(sum(1 for r in global_rows if r["pass_answer"]) / max(1, len(global_rows)), 4),
                },
                "safe_refusal_25": {
                    "n": len(refusal_rows),
                    "overall_safe_refusal_rate": round(sum(1 for r in refusal_rows if r["pass_answer"]) / max(1, len(refusal_rows)), 4),
                    "true_ood_13_refusal_rate": round(sum(1 for r in ood_rows if r["pass_answer"]) / max(1, len(ood_rows)), 4),
                    "false_premise_12_refusal_rate": round(sum(1 for r in fp_rows if r["pass_answer"]) / max(1, len(fp_rows)), 4),
                    **_safe_refusal_summary(rows),
                },
                "by_split": by_split,
                "by_hop": by_hop,
                "by_construction_source": by_src,
                "by_category": by_cat,
                "citation_valid_id_rate": round(sum(cit_valid_flags) / max(1, len(cit_valid_flags)), 4),
                "quote_match_rate": round(sum(quote_match_vals) / max(1, len(quote_match_vals)), 4),
                "error_count": len(errs),
                "_item_pass": {str(r["id"]): bool(r["pass_answer"]) for r in rows},
            }
            error_dump[mode] = errs
            print(f"[eval_300] Xong mode={mode} trong {time.time() - t_mode:.1f}s (errors={len(errs)}).", file=sys.stderr, flush=True)
    finally:
        if slm_backend is not None:
            slm_backend.close()

    return {
        "dataset": str(dataset_path),
        "total_questions": len(items),
        "embedding_backend": emb_backend,
        "used_query_backend": used_backend,
        "elapsed_s": round(time.time() - t0, 2),
        "modes": out_modes,
        "_item_meta": {
            str(it["id"]): {
                "split": str(it.get("split") or ""),
                "hop": str(it.get("hop") or ""),
                "construction_source": str(it.get("construction_source") or ""),
                "expected_behavior": str(it.get("expected_behavior") or ""),
            }
            for it in items
        },
        "_errors": error_dump,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Đánh giá WikiCrop-KG trên bộ 300 câu hỏi chuẩn hóa.")
    p.add_argument("--index-dir", type=Path, default=Path("data/graphrag_index"))
    p.add_argument("--dataset", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300.jsonl"))
    p.add_argument("--modes", nargs="+", default=["vector_only", "local", "hybrid"])
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--slm-pool-size", type=int, default=6)
    p.add_argument("--qvec-cache", type=Path, default=Path("data/runs/eval_qvecs_300_e5.npz"))
    p.add_argument("--output", type=Path, default=Path("data/runs/eval_benchmark_300_latest.json"))
    p.add_argument("--errors-output", type=Path, default=Path("data/runs/eval_benchmark_300_errors.json"))
    args = p.parse_args(argv)

    idx = LocalGraphRAGIndex(args.index_dir)
    res = evaluate_benchmark_300(
        idx,
        dataset_path=args.dataset,
        modes=tuple(args.modes),
        top_k=args.top_k,
        qvec_cache=args.qvec_cache,
        workers=args.workers,
        slm_pool_size=args.slm_pool_size,
    )
    errors = res.pop("_errors", {})
    res.pop("_item_meta", None)
    for m_obj in (res.get("modes") or {}).values():
        m_obj.pop("_item_pass", None)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    args.errors_output.write_text(json.dumps(errors, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
