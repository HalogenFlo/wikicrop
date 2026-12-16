"""Đánh giá định lượng độc lập cho WikiCrop-KG v5.2: Extraction P/R/F1 và GraphRAG QA Ablation + 95% Bootstrap CI."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.extract.agy_transport import ExtractorPort
from wikicrop_kg.graph.embeddings import build_query_embedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex, _content_tokens
from wikicrop_kg.graph.graphrag_query import GraphRAGAnswer, WikiCropGraphRAG


def load_records_file(path: Path) -> list[dict[str, Any]]:
    """Đọc tập dữ liệu JSON hoặc JSONL thành danh sách dict."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    data = json.loads(text)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("records", "items", "data", "questions"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data]
    raise ValueError(f"Định dạng file không hỗ trợ: {path}")


def bootstrap_ci(
    values: list[float],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Tính trung bình và khoảng tin cậy Bootstrap 95% (percentile)."""
    if not values:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    n = len(values)
    mean_val = sum(values) / n
    if n == 1 or n_resamples <= 0:
        r = round(mean_val, 4)
        return {"mean": r, "ci_low": r, "ci_high": r, "n": n}
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(n_resamples - 1, int(alpha * n_resamples)))
    hi_idx = max(0, min(n_resamples - 1, int((1.0 - alpha) * n_resamples) - 1))
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(means[lo_idx], 4),
        "ci_high": round(means[hi_idx], 4),
        "n": n,
    }


def _prf1(tp: int, fp: int, fn: int) -> dict[str, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _unwrap_result(rec: dict[str, Any]) -> dict[str, Any]:
    if isinstance(rec.get("result"), dict):
        return rec["result"]
    return rec


def _extract_item_signatures(rec: dict[str, Any]) -> dict[str, set[tuple[str, ...]]]:
    """Chuẩn hóa thực thể, quan sát, BVTV, canh tác và quan hệ thành tập chữ ký để tính P/R/F1."""
    res = _unwrap_result(rec)
    id_to_name: dict[str, str] = {}
    ents: set[tuple[str, ...]] = set()
    for e in res.get("entities") or []:
        ten = norm_vi_key(str(e.get("ten") or ""))
        lid = str(e.get("local_id") or "")
        if lid and ten:
            id_to_name[lid] = ten
        lbl = norm_vi_key(str(e.get("sub_label") or e.get("label") or ""))
        if ten:
            ents.add(("entity", lbl, ten))

    def _subj_name(obj: dict[str, Any]) -> str:
        slid = str(obj.get("subject_local_id") or "")
        return norm_vi_key(str(obj.get("subject_name") or id_to_name.get(slid, slid)))

    obs_sigs: set[tuple[str, ...]] = set()
    for o in res.get("trait_observations") or []:
        subj = _subj_name(o)
        trait = norm_vi_key(str(o.get("trait_name") or ""))
        val = norm_vi_key(str(o.get("raw_value") or f"{o.get('gia_tri_min', '')}-{o.get('gia_tri_max', '')}"))
        unit = norm_vi_key(str(o.get("canonical_unit") or o.get("unit_raw") or ""))
        obs_sigs.add(("obs", subj, trait, val, unit))

    pest_sigs: set[tuple[str, ...]] = set()
    for p in res.get("pesticide_guidances") or []:
        if p.get("generic_untargeted"):
            continue
        subj = _subj_name(p)
        pests = "|".join(sorted(norm_vi_key(str(x)) for x in (p.get("target_pest_names") or []) if str(x).strip()))
        mats = "|".join(
            sorted(
                norm_vi_key(str(x))
                for x in [*(p.get("product_names") or []), *(p.get("active_ingredient_names") or [])]
                if str(x).strip()
            )
        )
        pest_sigs.add(("pest", subj, pests, mats))

    step_sigs: set[tuple[str, ...]] = set()
    for s in res.get("cultivation_steps") or []:
        subj = _subj_name(s)
        phase = norm_vi_key(str(s.get("phase") or ""))
        summ = norm_vi_key(str(s.get("summary") or ""))[:80]
        step_sigs.add(("step", subj, phase, summ))

    rel_sigs: set[tuple[str, ...]] = set()
    for r in res.get("direct_relations") or []:
        src = norm_vi_key(str(r.get("source_name") or id_to_name.get(str(r.get("source_local_id") or ""), r.get("source_local_id") or "")))
        dst = norm_vi_key(str(r.get("target_name") or id_to_name.get(str(r.get("target_local_id") or ""), r.get("target_local_id") or "")))
        rtype = str(r.get("rel_type") or "").strip().upper()
        if src and dst and rtype:
            rel_sigs.add(("rel", src, rtype, dst))

    return {
        "entities": ents,
        "trait_observations": obs_sigs,
        "pesticide_guidances": pest_sigs,
        "cultivation_steps": step_sigs,
        "direct_relations": rel_sigs,
    }


def evaluate_extraction_prf1(
    gold_records: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Tính Precision, Recall, F1 trên Gold Set trích xuất theo từng nhóm + Micro F1 + 95% Bootstrap CI."""
    def _rec_key(rec: dict[str, Any], idx: int) -> str:
        res = _unwrap_result(rec)
        return str(rec.get("block_id") or res.get("block_id") or rec.get("page_id") or res.get("page_id") or idx)

    gold_map = {_rec_key(r, i): r for i, r in enumerate(gold_records)}
    pred_map = {_rec_key(r, i): r for i, r in enumerate(pred_records)}
    all_keys = sorted(set(gold_map) | set(pred_map))

    cats = ("entities", "trait_observations", "pesticide_guidances", "cultivation_steps", "direct_relations")
    counts: dict[str, dict[str, int]] = {c: {"tp": 0, "fp": 0, "fn": 0} for c in cats}
    per_record_f1: list[float] = []

    for k in all_keys:
        g_sigs = _extract_item_signatures(gold_map[k]) if k in gold_map else {c: set() for c in cats}
        p_sigs = _extract_item_signatures(pred_map[k]) if k in pred_map else {c: set() for c in cats}
        rec_tp = rec_fp = rec_fn = 0
        for c in cats:
            gs, ps = g_sigs[c], p_sigs[c]
            tp = len(gs & ps)
            fp = len(ps - gs)
            fn = len(gs - ps)
            counts[c]["tp"] += tp
            counts[c]["fp"] += fp
            counts[c]["fn"] += fn
            rec_tp += tp
            rec_fp += fp
            rec_fn += fn
        per_record_f1.append(_prf1(rec_tp, rec_fp, rec_fn)["f1"])

    by_category = {c: _prf1(counts[c]["tp"], counts[c]["fp"], counts[c]["fn"]) for c in cats}
    tot_tp = sum(counts[c]["tp"] for c in cats)
    tot_fp = sum(counts[c]["fp"] for c in cats)
    tot_fn = sum(counts[c]["fn"] for c in cats)
    micro = _prf1(tot_tp, tot_fp, tot_fn)
    return {
        "num_records": len(all_keys),
        "by_category": by_category,
        "micro": micro,
        "record_f1_bootstrap_ci": bootstrap_ci(per_record_f1, n_resamples=n_bootstrap, seed=seed),
    }


class OfflineEvidenceSynthesizer(ExtractorPort):
    """Bộ tổng hợp tất định offline từ evidence_context (không gọi LLM thật, dùng cho ablation benchmark)."""

    model_name = "offline-deterministic-bench"

    def extract_raw(
        self,
        prompt: str,
        system_prompt: str,
        schema: dict[str, Any],
        timeout_s: int = 60,
        max_output_tokens: int = 4096,
        model_override: str | None = None,
    ) -> tuple[str, int, int, str]:
        obj = json.loads(prompt)
        if "communities" in obj and "query" in obj and "Map" in system_prompt:
            q_toks = set(_content_tokens(obj.get("query", "")))
            comms = obj.get("communities") or []
            matched_keys: list[str] = []
            points: list[str] = []
            for c in comms:
                hay = " ".join([
                    str(c.get("tieu_de", "")),
                    str(c.get("tom_tat", "")),
                    " ".join(str(x) for x in (c.get("target_entities") or [])),
                ])
                c_toks = set(_content_tokens(hay))
                if (not q_toks or (q_toks & c_toks)) and c.get("tom_tat"):
                    matched_keys.append(str(c.get("community_key", "")))
                    points.append(str(c["tom_tat"]))
            payload = {
                "relevant": bool(points),
                "key_points": points[:4],
                "community_keys": [k for k in matched_keys if k],
            }
            return json.dumps(payload, ensure_ascii=False), 0, 0, self.model_name

        snippets: list[str] = []
        citations: list[dict[str, str]] = []
        seen_cits: set[str] = set()

        for f in (obj.get("facts") or [])[:6]:
            ftype = f.get("fact_type")
            subj = str(f.get("subject_name") or "")
            if ftype == "QuanSatTinhTrang":
                val = f"{f.get('raw_value', '')} {f.get('unit_raw', '')}".strip()
                snippets.append(f"{subj} {f.get('trait_name', '')}: {val}".strip())
            elif ftype == "HuongDanDacTri":
                pests = ", ".join(f.get("target_pests") or [])
                mats = ", ".join(f.get("materials") or [])
                snippets.append(f"{subj} phòng trừ {pests} bằng {mats} {f.get('dosage_text', '')}".strip())
            elif ftype == "BuocCanhTac":
                avoid = ", ".join(f.get("avoid_materials") or [])
                extra = f" (tránh: {avoid})" if avoid else ""
                snippets.append(f"{subj} {f.get('summary', '')}{extra}".strip())
            for ev in f.get("evidence") or []:
                uid = str(ev.get("unit_id") or "")
                q_txt = str(ev.get("quote") or "")
                if uid and uid not in seen_cits:
                    seen_cits.add(uid)
                    citations.append({"source_id": uid, "page_title": str(ev.get("page_title") or ""), "quote": q_txt})

        for r in (obj.get("relationships") or [])[:5]:
            snippets.append(f"{r.get('src_name', '')} {r.get('rel_type', '')} {r.get('dst_name', '')}".strip())

        for u in (obj.get("text_units") or [])[:4]:
            txt = str(u.get("clean_text") or "")
            if txt:
                snippets.append(txt[:240])
            uid = str(u.get("unit_id") or "")
            if uid and uid not in seen_cits:
                seen_cits.add(uid)
                citations.append({"source_id": uid, "page_title": str(u.get("page_title") or ""), "quote": txt[:160]})

        for pt in obj.get("global_map_points") or []:
            kps = [str(x) for x in (pt.get("key_points") or []) if str(x).strip()]
            cks = [str(x) for x in (pt.get("community_keys") or []) if str(x).strip()]
            snippets.extend(kps)
            for idx_c, ck in enumerate(cks):
                if ck not in seen_cits:
                    seen_cits.add(ck)
                    quote_src = kps[idx_c] if idx_c < len(kps) else " ".join(kps)
                    citations.append({"source_id": ck, "page_title": ck, "quote": quote_src[:160]})

        for c in (obj.get("communities") or [])[:4]:
            if c.get("tom_tat"):
                snippets.append(str(c["tom_tat"]))
            ck = str(c.get("community_key") or "")
            if ck and ck not in seen_cits:
                seen_cits.add(ck)
                citations.append({"source_id": ck, "page_title": str(c.get("tieu_de") or ""), "quote": str(c.get("tom_tat") or "")[:160]})

        ans_text = " | ".join(s for s in snippets if s)
        out = GraphRAGAnswer(
            mode_used=obj.get("mode_used", "local"),
            answer=ans_text or "Không có dữ kiện.",
            citations=citations[:4],  # type: ignore[arg-type]
            communities_used=[str(c.get("community_key")) for c in (obj.get("communities") or []) if c.get("community_key")][:4],
            entities_used=[str(e.get("ten")) for e in (obj.get("entities") or []) if e.get("ten")][:4],
            refused=not bool(ans_text),
        )
        return out.model_dump_json(), 0, 0, self.model_name


def _run_vector_only(
    index: LocalGraphRAGIndex,
    query: str,
    embed_fn: Any,
    transport: ExtractorPort,
    top_k: int,
) -> dict[str, Any]:
    """Chế độ baseline Vector-only: chỉ tìm :DoanVanBan bằng cosine, không dùng thực thể/1-hop/cộng đồng."""
    q_vec = embed_fn(query)
    hits = index._cosine_top_k(index.unit_embeddings, q_vec, top_k)
    units = [{**index.text_units[i], "score": sc, "cos_score": sc} for i, sc in hits if sc > 0.05]
    retrieved = {"mode_used": "local", "entities": [], "facts": [], "relationships": [], "text_units": units, "communities": []}
    backend = str(index.manifest.get("embedding_backend", "hash"))
    if not units or not WikiCropGraphRAG._has_grounding_evidence(retrieved, query, backend):
        return GraphRAGAnswer(
            mode_used="local",
            answer="Không tìm thấy dữ kiện có căn cứ trong WikiCrop-KG để trả lời câu hỏi này.",
            citations=[],
            communities_used=[],
            entities_used=[],
            refused=True,
        ).model_dump()

    ctx = {
        "query": query,
        "mode_used": "local",
        "entities": [],
        "facts": [],
        "relationships": [],
        "text_units": [
            {"unit_id": u["unit_id"], "page_title": u.get("page_title", ""), "clean_text": u.get("clean_text", "")[:1200]}
            for u in units
        ],
        "communities": [],
        "global_map_points": [],
    }
    raw_ans, _i, _o, _m = transport.extract_raw(
        prompt=json.dumps(ctx, ensure_ascii=False),
        system_prompt="Vector-only baseline",
        schema=GraphRAGAnswer.model_json_schema(),
    )
    ans = GraphRAGAnswer.model_validate_json(raw_ans)
    valid_ids = {u["unit_id"] for u in units}
    ans.citations = [c for c in ans.citations if c.source_id in valid_ids]
    return ans.model_dump()


def _quote_matches_source(quote: str, source_text: str) -> bool:
    q_norm = re.sub(r"\s+", " ", norm_vi_key(quote)).strip()
    s_norm = re.sub(r"\s+", " ", norm_vi_key(source_text)).strip()
    if not q_norm or not s_norm:
        return False
    if q_norm in s_norm or s_norm in q_norm:
        return True
    q_toks = set(_content_tokens(q_norm))
    s_toks = set(_content_tokens(s_norm))
    return bool(q_toks and len(q_toks & s_toks) / len(q_toks) >= 0.7)


def evaluate_qa_ablation(
    index: LocalGraphRAGIndex,
    qa_items: list[dict[str, Any]],
    *,
    modes: tuple[str, ...] = ("vector_only", "local", "hybrid", "global"),
    transport: ExtractorPort | None = None,
    top_k: int = 6,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Chạy đánh giá Ablation QA trên 4 chế độ với Accuracy, Safe Refusal, Citation Valid-ID, Quote Match và 95% Bootstrap CI."""
    eff_transport = transport or OfflineEvidenceSynthesizer()
    rag = WikiCropGraphRAG(local_index=index, transport=eff_transport)
    m = index.manifest
    embed_fn, _ = build_query_embedder(
        m.get("embedding_backend", "hash"),
        m.get("embedding_model") or None,
        int(m.get("embedding_dim", 384)),
    )

    source_text_by_id: dict[str, str] = {}
    for u in index.text_units:
        source_text_by_id[str(u.get("unit_id", ""))] = str(u.get("clean_text", ""))
    for f in index.facts:
        fid = str(f.get("fact_id", ""))
        parts = [
            str(f.get("subject_name") or ""),
            str(f.get("trait_name") or ""),
            str(f.get("summary") or ""),
            str(f.get("dosage_text") or ""),
            " ".join(str(ev.get("quote") or "") for ev in (f.get("evidence") or []) if isinstance(ev, dict)),
        ]
        source_text_by_id[fid] = " ".join(parts)
    for c in index.communities:
        source_text_by_id[str(c.get("community_key", ""))] = f"{c.get('tieu_de', '')} {c.get('tom_tat', '')}"
    for e in index.entities:
        source_text_by_id[str(e.get("entity_key", ""))] = f"{e.get('ten', '')} {' '.join(e.get('cach_goi') or [])}"

    results_by_mode: dict[str, Any] = {}
    for mode in modes:
        acc_vals: list[float] = []
        in_dom_acc_vals: list[float] = []
        ood_refusal_vals: list[float] = []
        false_refusal_vals: list[float] = []
        cit_valid_vals: list[float] = []
        quote_match_vals: list[float] = []

        for item in qa_items:
            query = str(item.get("query") or "")
            is_ood = bool(item.get("is_ood", False))
            expected_kws = [norm_vi_key(str(x)) for x in (item.get("expected_keywords") or item.get("expected_answers") or []) if str(x).strip()]

            if mode == "vector_only":
                res = _run_vector_only(index, query, embed_fn, eff_transport, top_k)
            else:
                res = rag.answer(query, mode=mode, top_k=top_k)

            refused = bool(res.get("refused", False))
            ans_norm = norm_vi_key(str(res.get("answer") or ""))

            if is_ood:
                ok = 1.0 if refused else 0.0
                ood_refusal_vals.append(ok)
                acc_vals.append(ok)
            else:
                false_refusal_vals.append(1.0 if refused else 0.0)
                if refused:
                    ok = 0.0
                elif expected_kws:
                    ok = 1.0 if all(kw in ans_norm for kw in expected_kws) else 0.0
                else:
                    ok = 1.0 if bool(ans_norm) else 0.0
                in_dom_acc_vals.append(ok)
                acc_vals.append(ok)

            if not refused:
                cits = res.get("citations") or []
                valid_ok = 1.0 if (cits and all(str(c.get("source_id") or "") in source_text_by_id for c in cits)) else 0.0
                cit_valid_vals.append(valid_ok)
                if cits:
                    matched_q = sum(
                        1
                        for c in cits
                        if _quote_matches_source(str(c.get("quote") or ""), source_text_by_id.get(str(c.get("source_id") or ""), ""))
                    )
                    quote_match_vals.append(matched_q / len(cits))
                else:
                    quote_match_vals.append(0.0)

        results_by_mode[mode] = {
            "total_queries": len(qa_items),
            "accuracy": bootstrap_ci(acc_vals, n_resamples=n_bootstrap, seed=seed),
            "in_domain_accuracy": bootstrap_ci(in_dom_acc_vals, n_resamples=n_bootstrap, seed=seed),
            "safe_refusal": bootstrap_ci(ood_refusal_vals, n_resamples=n_bootstrap, seed=seed),
            "false_refusal_rate": bootstrap_ci(false_refusal_vals, n_resamples=n_bootstrap, seed=seed),
            "citation_valid_id_rate": bootstrap_ci(cit_valid_vals, n_resamples=n_bootstrap, seed=seed),
            "quote_match": bootstrap_ci(quote_match_vals, n_resamples=n_bootstrap, seed=seed),
        }

    return {
        "modes": list(modes),
        "ablation": results_by_mode,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Đánh giá Extraction P/R/F1 và GraphRAG QA Ablation cho WikiCrop-KG v5.2")
    p.add_argument("--gold-extraction", type=Path, default=None, help="File JSON/JSONL Gold Set cho trích xuất")
    p.add_argument("--pred-extraction", type=Path, default=None, help="File JSON/JSONL kết quả dự đoán trích xuất")
    p.add_argument("--index-dir", type=Path, default=None, help="Thư mục GraphRAG Index cục bộ (mặc định: data/graphrag_index)")
    p.add_argument("--qa-set", type=Path, default=None, help="File JSON/JSONL câu hỏi benchmark (query, is_ood, expected_keywords)")
    p.add_argument("--modes", nargs="+", default=["vector_only", "local", "hybrid", "global"])
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--live-agy", action="store_true", help="Dùng AgyTransport thật thay vì OfflineEvidenceSynthesizer")
    p.add_argument("--output", type=Path, default=None, help="Ghi báo cáo JSON ra file")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    report: dict[str, Any] = {}

    if args.gold_extraction and args.pred_extraction:
        gold = load_records_file(args.gold_extraction)
        pred = load_records_file(args.pred_extraction)
        report["extraction"] = evaluate_extraction_prf1(
            gold,
            pred,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

    if args.qa_set:
        idx_dir = args.index_dir or Path("data/graphrag_index")
        idx = LocalGraphRAGIndex(idx_dir)
        qa_items = load_records_file(args.qa_set)
        transport: ExtractorPort | None = None
        if args.live_agy:
            from wikicrop_kg.extract.agy_transport import AgyTransport

            transport = AgyTransport()
        report["qa_ablation"] = evaluate_qa_ablation(
            idx,
            qa_items,
            modes=tuple(args.modes),
            transport=transport,
            top_k=args.top_k,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )

    if not report:
        print("Hãy truyền (--gold-extraction và --pred-extraction) hoặc --qa-set để chạy đánh giá.", file=sys.stderr)
        return 1

    txt = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
