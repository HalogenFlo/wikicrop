"""Công cụ chuẩn bị, tổng hợp chấm điểm độc lập khác họ model (GPT-6.2-Sol qua codex_gpt) và tính Cohen's kappa."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.archive.eval_benchmark_200 import _get_or_build_query_vectors
from scripts.archive.eval_thesis_benchmark import OfflineEvidenceSynthesizer, _run_vector_only, bootstrap_ci
from scripts.archive.run_v54_eval_matrix import paired_comparison
from scripts.eval_benchmark_300 import (
    _PooledGGUFBackend,
    _safe_refusal_summary,
    build_fast_threadsafe_embed_fn,
)

from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG


def cohens_kappa_binary(y1: list[bool], y2: list[bool]) -> float | None:
    if not y1 or len(y1) != len(y2):
        return None
    n = len(y1)
    tp = sum(1 for a, b in zip(y1, y2, strict=True) if a and b)
    tn = sum(1 for a, b in zip(y1, y2, strict=True) if not a and not b)
    fp = sum(1 for a, b in zip(y1, y2, strict=True) if a and not b)
    fn = sum(1 for a, b in zip(y1, y2, strict=True) if not a and b)
    po = (tp + tn) / n
    p1 = (tp + fp) / n
    p2 = (tp + fn) / n
    pe = p1 * p2 + (1.0 - p1) * (1.0 - p2)
    if pe >= 1.0 - 1e-12:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def gwets_ac1_binary(y1: list[bool], y2: list[bool]) -> float | None:
    """Tính Gwet's AC1 nhị phân (ổn định khi tỷ lệ đồng thuận/pass lệch cao)."""
    if not y1 or len(y1) != len(y2):
        return None
    n = len(y1)
    agree = sum(1 for a, b in zip(y1, y2, strict=True) if a == b)
    po = agree / n
    pi = (sum(1 for a in y1 if a) + sum(1 for b in y2 if b)) / (2.0 * n)
    pe = 2.0 * pi * (1.0 - pi)
    if pe >= 1.0 - 1e-12:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def binary_confusion_counts(y1: list[bool], y2: list[bool]) -> dict[str, int]:
    return {
        "both_pass": sum(1 for a, b in zip(y1, y2, strict=True) if a and b),
        "y1_only_pass": sum(1 for a, b in zip(y1, y2, strict=True) if a and not b),
        "y2_only_pass": sum(1 for a, b in zip(y1, y2, strict=True) if not a and b),
        "both_fail": sum(1 for a, b in zip(y1, y2, strict=True) if not a and not b),
    }


def _compact_digest(retrieved: dict[str, Any]) -> dict[str, Any]:
    return {
        "entities": [
            f"{e.get('ten')} ({e.get('label') or ''})"
            for e in (retrieved.get("entities") or [])[:6]
        ],
        "facts": [
            {
                "subj": f.get("subject_name"),
                "trait_or_phase": f.get("trait_name") or f.get("phase") or f.get("target_pests"),
                "val": f.get("raw_value") or f.get("dosage_text") or (f.get("summary") or "")[:140],
                "unit": f.get("canonical_unit") or f.get("unit_raw") or "",
            }
            for f in (retrieved.get("facts") or [])[:10]
        ],
        "relationships": [
            f"{r.get('src_name')} -[{r.get('rel_type')}]-> {r.get('dst_name')}"
            for r in (retrieved.get("relationships") or [])[:12]
        ],
        "text_units": [
            {
                "unit_id": u.get("unit_id"),
                "page": u.get("page_title"),
                "text": str(u.get("clean_text") or "")[:450],
            }
            for u in (retrieved.get("text_units") or [])[:4]
        ],
    }


def prepare_codex_judge_batches(
    *,
    batch_dir: Path = Path("data/runs/codex_judge_batches"),
    v1_gen_cache: Path = Path("data/runs/eval_benchmark_300_live_gen_cache.jsonl"),
    v1_judge_cache: Path = Path("data/runs/eval_benchmark_300_live_cache.jsonl"),
    v2_path: Path | None = None,
    v53_index_dir: Path | None = None,
    v2_qvec_cache: Path | None = None,
    benchmark_path: Path = Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"),
    index_dir: Path = Path("data/graphrag_index_v53"),
    qvec_cache: Path = Path("data/runs/eval_qvecs_300_v2_e5.npz"),
    version_tag: str = "v53",
    reuse_existing_v53: bool = False,
    skip_bias: bool = False,
    workers: int = 12,
    slm_pool_size: int = 4,
) -> dict[str, Any]:
    """Chuẩn bị các lô JSON gọn nhẹ cho GPT-6.2-Sol chấm độc lập (hỗ trợ cả v5.3/v2 và v5.4/v2.1)."""
    batch_dir.mkdir(parents=True, exist_ok=True)
    eff_bench_path = v2_path if v2_path is not None else benchmark_path
    eff_index_dir = v53_index_dir if v53_index_dir is not None else index_dir
    eff_qvec_cache = v2_qvec_cache if v2_qvec_cache is not None else qvec_cache

    # 1) Tập A: Self-Preference Audit (100 mẫu phân tầng từ live cache v1)
    selected_bias: list[dict[str, Any]] = []
    gemini_ref_map: dict[str, Any] = {}
    bias_batches: list[str] = []
    if not skip_bias and v1_gen_cache.exists() and v1_judge_cache.exists():
        gen_rows = [json.loads(ln) for ln in v1_gen_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
        judge_rows = [json.loads(ln) for ln in v1_judge_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gemini_by_key = {}
        for r in judge_rows:
            iid_r = str(r.get("id") or r.get("item_id") or "")
            sys_r = str(r.get("system") or "")
            if iid_r and sys_r:
                gemini_by_key[f"{sys_r}::{iid_r}"] = r

        bias_items_by_sys: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for g in gen_rows:
            sys_name = str(g.get("system") or "")
            iid = str(g.get("id") or "")
            ck = f"{sys_name}::{iid}"
            if ck not in gemini_by_key:
                continue
            bias_items_by_sys[sys_name].append({
                "gen": g,
                "gem": gemini_by_key[ck],
            })

        for sys_name in ("graphrag_auto_live", "vector_only_live"):
            by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for pair in bias_items_by_sys[sys_name]:
                by_cat[pair["gen"]["category"]].append(pair)
            picked: list[dict[str, Any]] = []
            while len(picked) < 50:
                added = False
                for cat in sorted(by_cat):
                    if by_cat[cat] and len(picked) < 50:
                        picked.append(by_cat[cat].pop(0))
                        added = True
                if not added:
                    break
            for pair in picked:
                g = pair["gen"]
                gem_row = pair["gem"]
                gem = gem_row.get("verdict") if isinstance(gem_row.get("verdict"), dict) else gem_row
                uid_key = f"{sys_name}::{g['id']}"
                raw_ans_a = str(g.get("answer") or "")
                ans_for_judge_a = raw_ans_a[:900]
                gemini_ref_map[uid_key] = {
                    "system": sys_name,
                    "item_id": g["id"],
                    "category": g["category"],
                    "expected_behavior": g["expected_behavior"],
                    "gemini_passed": bool(gem.get("passed")),
                    "gemini_correctness": gem.get("correctness_1_5"),
                    "gemini_faithfulness": gem.get("faithfulness"),
                    "gemini_rationale": gem.get("rationale", ""),
                }
                selected_bias.append({
                    "uid_key": uid_key,
                    "system": sys_name,
                    "item_id": g["id"],
                    "category": g["category"],
                    "expected_behavior": g["expected_behavior"],
                    "refusal_type": g.get("refusal_type", ""),
                    "query": g["query"],
                    "reference_ground_truth": str(g.get("ground_truth") or "")[:350],
                    "required_answer_units": g.get("required_answer_units") or [],
                    "candidate_refused": bool(g.get("refused")),
                    "candidate_answer": ans_for_judge_a,
                    "answer_chars": len(raw_ans_a),
                    "judge_prompt_truncated": len(ans_for_judge_a) < len(raw_ans_a),
                    "at_offline_char_cap": len(raw_ans_a) >= 1795,
                })

        for i in range(0, len(selected_bias), 25):
            b_path = batch_dir / f"bias_batch_{i // 25 + 1:02d}.json"
            b_path.write_text(json.dumps(selected_bias[i : i + 25], ensure_ascii=False, indent=1), encoding="utf-8")
            bias_batches.append(str(b_path))

    # 2) Tập B: Held-Out Test Benchmark (vector_only vs hybrid)
    manifest_p = batch_dir / "manifest.json"
    if reuse_existing_v53 and manifest_p.exists():
        old_m = json.loads(manifest_p.read_text(encoding="utf-8"))
        eval_records = old_m.get("eval_records") or old_m.get("v53_records")
        eval_meta_map = old_m.get("eval_meta_map") or old_m.get("v53_meta_map")
        eval_batches = old_m.get("eval_batches") or old_m.get("v53_batches")
        if eval_records and eval_meta_map and eval_batches:
            manifest = {
                **old_m,
                "version_tag": old_m.get("version_tag", version_tag),
                "bias_count": len(selected_bias),
                "bias_batches": bias_batches,
                "gemini_ref_map": gemini_ref_map,
                "bias_records": selected_bias,
            }
            manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            return {
                "version_tag": manifest["version_tag"],
                "bias_count": len(selected_bias),
                "bias_batches": len(bias_batches),
                "held_out_count": len(eval_records),
                "held_out_batches": len(eval_batches),
            }

    bench_items = [json.loads(ln) for ln in eff_bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    held_out = [it for it in bench_items if it.get("split") == "held_out_test"]
    idx = LocalGraphRAGIndex(eff_index_dir)
    emb_cfg = idx.manifest.get("embeddings") if isinstance(idx.manifest.get("embeddings"), dict) else {}
    emb_backend = str(idx.manifest.get("embedding_backend") or emb_cfg.get("backend") or "hash")
    emb_model = str(idx.manifest.get("embedding_model") or (emb_backend.split(":", 1)[1] if ":" in emb_backend else ""))
    emb_dim = int(idx.manifest.get("embedding_dim") or emb_cfg.get("dim") or 384)
    q_vecs, used_backend = _get_or_build_query_vectors(
        [it["query"] for it in bench_items],
        emb_backend,
        emb_model,
        emb_dim,
        eff_qvec_cache,
    )
    eff_embed_fn, _fast_used = build_fast_threadsafe_embed_fn(
        [it["query"] for it in bench_items],
        q_vecs,
        emb_backend,
        emb_model,
        emb_dim,
    )
    if _fast_used:
        used_backend = _fast_used

    slm_backend = None
    premise_verifier = None
    gguf_p = _ROOT / "models" / "wikicrop_slm_active.gguf"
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
    rag = WikiCropGraphRAG(
        local_index=idx,
        embed_query_fn=eff_embed_fn,
        transport=eff_transport,
        premise_verifier=premise_verifier,
    )
    rag._backend_name = used_backend

    from concurrent.futures import ThreadPoolExecutor

    def _run_one_blind(sys_name: str, it: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
        q = it["query"]
        if sys_name == "vector_only":
            q_vec = q_vecs[q]
            res = _run_vector_only(idx, q, lambda _q, _v=q_vec: _v, eff_transport, 8)
        else:
            res = rag.answer(q, mode="hybrid", top_k=8, include_context=True)
        uid_key = f"{sys_name}::{it['id']}"
        raw_ans = str(res.get("answer") or "")
        ans_for_judge = raw_ans
        digest = res.get("retrieved_evidence_digest")
        if digest is None and isinstance(res.get("context"), dict):
            digest = _compact_digest(res["context"])
        meta_row = {
            "system": sys_name,
            "item_id": it["id"],
            "category": it["category"],
            "hop": it["hop"],
            "expected_behavior": it["expected_behavior"],
            "refusal_type": it.get("refusal_type", ""),
            "candidate_refused": bool(res.get("refused")),
            "generator_backend": f"offline-evidence-synthesizer-{version_tag}",
            "answer_chars": len(raw_ans),
            "judge_prompt_truncated": len(ans_for_judge) < len(raw_ans),
            "at_offline_char_cap": len(raw_ans) >= 1795,
        }
        rec_row: dict[str, Any] = {
            "uid_key": uid_key,
            "system": sys_name,
            "item_id": it["id"],
            "category": it["category"],
            "hop": it["hop"],
            "expected_behavior": it["expected_behavior"],
            "refusal_type": it.get("refusal_type", ""),
            "query": q,
            "reference_ground_truth": str(it.get("ground_truth") or "")[:1200],
            "required_answer_units": it.get("required_answer_units") or [],
            "reference_evidence_quotes": [str(qt)[:320] for qt in (it.get("evidence_quotes") or [])[:6]],
            "candidate_refused": bool(res.get("refused")),
            "candidate_answer": ans_for_judge,
        }
        if digest:
            rec_row["retrieved_evidence_digest"] = digest
        return uid_key, meta_row, rec_row

    eval_records: list[dict[str, Any]] = []
    eval_meta_map: dict[str, Any] = {}
    try:
        eff_workers = max(1, int(workers))
        for sys_name in ("vector_only", "hybrid"):
            if eff_workers > 1 and sys_name != "vector_only":
                with ThreadPoolExecutor(max_workers=eff_workers) as pool:
                    out_rows = list(pool.map(lambda it, _sn=sys_name: _run_one_blind(_sn, it), held_out))
            else:
                out_rows = [_run_one_blind(sys_name, it) for it in held_out]
            for uid_key, meta_row, rec_row in out_rows:
                eval_meta_map[uid_key] = meta_row
                eval_records.append(rec_row)
    finally:
        if slm_backend is not None:
            slm_backend.close()

    # Xáo trộn ngẫu nhiên cố định seed và gắn blind_id ẩn danh hoàn toàn hệ thống/uid_key
    rng_blind = random.Random(42)
    shuffled_indices = list(range(len(eval_records)))
    rng_blind.shuffle(shuffled_indices)
    blind_records: list[dict[str, Any]] = []
    blind_id_to_uid_key: dict[str, str] = {}
    for b_idx, rec_pos in enumerate(shuffled_indices, start=1):
        rec = eval_records[rec_pos]
        bid = f"CAND_{b_idx:04d}"
        blind_id_to_uid_key[bid] = rec["uid_key"]
        blind_item: dict[str, Any] = {
            "blind_id": bid,
            "category": rec["category"],
            "hop": rec["hop"],
            "expected_behavior": rec["expected_behavior"],
            "refusal_type": rec["refusal_type"],
            "query": rec["query"],
            "reference_ground_truth": rec["reference_ground_truth"],
            "required_answer_units": rec["required_answer_units"],
            "reference_evidence_quotes": rec["reference_evidence_quotes"],
            "candidate_refused": rec["candidate_refused"],
            "candidate_answer": rec["candidate_answer"],
        }
        if rec.get("retrieved_evidence_digest"):
            blind_item["retrieved_evidence_digest"] = rec["retrieved_evidence_digest"]
        blind_records.append(blind_item)

    eval_batches: list[str] = []
    for i in range(0, len(blind_records), 30):
        b_path = batch_dir / f"{version_tag}_test_batch_{i // 30 + 1:02d}.json"
        b_path.write_text(json.dumps(blind_records[i : i + 30], ensure_ascii=False, indent=1), encoding="utf-8")
        eval_batches.append(str(b_path))

    manifest = {
        "version_tag": version_tag,
        "benchmark_path": str(eff_bench_path),
        "index_dir": str(eff_index_dir),
        "bias_count": len(selected_bias),
        "bias_batches": bias_batches,
        "held_out_count": len(blind_records),
        "held_out_batches": eval_batches,
        "v53_held_out_count": len(blind_records),
        "v53_batches": eval_batches,
        "blind_id_to_uid_key": blind_id_to_uid_key,
        "gemini_ref_map": gemini_ref_map,
        "eval_meta_map": eval_meta_map,
        "eval_records": eval_records,
        "v53_meta_map": eval_meta_map,
        "v53_records": eval_records,
        "bias_records": selected_bias,
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return {
        "version_tag": version_tag,
        "bias_count": len(selected_bias),
        "bias_batches": len(bias_batches),
        "held_out_count": len(eval_records),
        "held_out_batches": len(eval_batches),
    }


def build_balanced_blind_human_audit(
    records: list[dict[str, Any]],
    verdicts_by_uid: dict[str, dict[str, Any]],
    meta_map: dict[str, dict[str, Any]],
    *,
    normalize_fn: Any,
    n_per_system: int = 25,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, bool], dict[str, str]]:
    """Lấy mẫu mù cân bằng 25 hybrid + 25 vector_only (ẩn hoàn toàn nhãn hệ thống và điểm judge)."""
    rng = random.Random(seed)
    chosen_entries: list[tuple[dict[str, Any], bool]] = []

    for sys_name in ("hybrid", "vector_only"):
        by_cat: dict[str, list[tuple[dict[str, Any], bool]]] = defaultdict(list)
        for rec in records:
            uk = str(rec.get("uid_key") or "")
            if meta_map.get(uk, {}).get("system") != sys_name or uk not in verdicts_by_uid:
                continue
            norm_p, _ = normalize_fn(meta_map[uk], verdicts_by_uid[uk])
            by_cat[str(rec.get("category") or "other")].append((rec, bool(norm_p)))
        for cat_list in by_cat.values():
            rng.shuffle(cat_list)
        picked_sys: list[tuple[dict[str, Any], bool]] = []
        cat_keys = sorted(by_cat.keys())
        while len(picked_sys) < n_per_system:
            progressed = False
            for cat in cat_keys:
                if by_cat[cat] and len(picked_sys) < n_per_system:
                    picked_sys.append(by_cat[cat].pop(0))
                    progressed = True
            if not progressed:
                break
        chosen_entries.extend(picked_sys)

    rng.shuffle(chosen_entries)
    blind_rows: list[dict[str, Any]] = []
    gpt_ref_by_audit_id: dict[str, bool] = {}
    blind_audit_id_to_uid_key: dict[str, str] = {}

    for idx_b, (rec, gpt_p) in enumerate(chosen_entries, start=1):
        aid = f"BLIND_{idx_b:02d}"
        uk = str(rec["uid_key"])
        gpt_ref_by_audit_id[aid] = gpt_p
        blind_audit_id_to_uid_key[aid] = uk
        blind_rows.append({
            "audit_id": aid,
            "item_id": rec["item_id"],
            "category": rec["category"],
            "hop": rec.get("hop", ""),
            "expected_behavior": rec["expected_behavior"],
            "refusal_type": rec.get("refusal_type", ""),
            "query": rec["query"],
            "reference_ground_truth": rec["reference_ground_truth"],
            "required_answer_units": rec.get("required_answer_units") or [],
            "candidate_refused": bool(rec["candidate_refused"]),
            "candidate_answer": rec["candidate_answer"],
            "human_passed": None,
            "human_note": "",
        })

    return blind_rows, gpt_ref_by_audit_id, blind_audit_id_to_uid_key


def export_blind_human_audit_sheet(
    audit_rows: list[dict[str, Any]],
    xlsx_path: Path,
    *,
    sheet_name: str = "Human_Judge_Audit_50_Blind",
) -> Path:
    """Thêm hoặc cập nhật sheet Human_Judge_Audit_50_Blind vào file Excel audit (giữ nguyên các sheet khác)."""
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    if xlsx_path.exists():
        wb = openpyxl.load_workbook(xlsx_path)
        if sheet_name in wb.sheetnames:
            del wb[sheet_name]
        ws = wb.create_sheet(title=sheet_name)
    else:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = sheet_name

    headers = [
        "audit_id",
        "item_id",
        "category",
        "hop",
        "expected_behavior",
        "refusal_type",
        "query",
        "reference_ground_truth",
        "required_answer_units",
        "candidate_refused",
        "candidate_answer",
        "human_passed",
        "human_note",
    ]
    ws.append(headers)
    header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF")
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in audit_rows:
        ws.append([
            row.get("audit_id", ""),
            row.get("item_id", ""),
            row.get("category", ""),
            row.get("hop", ""),
            row.get("expected_behavior", ""),
            row.get("refusal_type", ""),
            row.get("query", ""),
            row.get("reference_ground_truth", ""),
            ", ".join(str(x) for x in (row.get("required_answer_units") or [])),
            bool(row.get("candidate_refused", False)),
            row.get("candidate_answer", ""),
            "" if row.get("human_passed") is None else bool(row.get("human_passed")),
            row.get("human_note", ""),
        ])

    widths = {
        "A": 12, "B": 15, "C": 26, "D": 10, "E": 16, "F": 16,
        "G": 45, "H": 45, "I": 32, "J": 16, "K": 65, "L": 15, "M": 30,
    }
    for col_letter, width in widths.items():
        ws.column_dimensions[col_letter].width = width
    for r_idx in range(2, len(audit_rows) + 2):
        ws.row_dimensions[r_idx].height = 60
        for c_idx in range(1, len(headers) + 1):
            ws.cell(row=r_idx, column=c_idx).alignment = Alignment(vertical="top", wrap_text=True)

    ws.freeze_panes = "A2"
    wb.save(xlsx_path)
    return xlsx_path


def aggregate_codex_verdicts(
    *,
    batch_dir: Path = Path("data/runs/codex_judge_batches"),
    out_path: Path = Path("data/runs/eval_v53_benchmark_v2_codex_judge.json"),
    human_audit_out: Path = Path("data/benchmark/human_judge_audit_50.jsonl"),
    version_tag: str | None = None,
    balanced_blind_audit: bool = True,
    audit_xlsx_path: Path | None = None,
    audit_sheet_name: str = "Human_Judge_Audit_50_Blind",
) -> dict[str, Any]:
    """Tổng hợp phán quyết GPT-6.2-Sol/GPT-6-Luna, đo bias và xuất 50 mẫu blind human audit cân bằng."""
    manifest = json.loads((batch_dir / "manifest.json").read_text(encoding="utf-8"))
    eff_tag = version_tag or str(manifest.get("version_tag") or "v53")
    gemini_ref = manifest.get("gemini_ref_map") or {}
    eval_meta = manifest.get("eval_meta_map") or manifest.get("v53_meta_map") or {}
    eval_records = manifest.get("eval_records") or manifest.get("v53_records") or []

    bias_verdicts: dict[str, dict[str, Any]] = {}
    for vp in sorted(batch_dir.glob("verdicts_bias_*.json")):
        for row in json.loads(vp.read_text(encoding="utf-8")):
            bias_verdicts[str(row["uid_key"])] = row

    blind_map = {str(k): str(v) for k, v in (manifest.get("blind_id_to_uid_key") or {}).items()}

    verdict_files = sorted(batch_dir.glob(f"verdicts_{eff_tag}_*.json"))
    if not verdict_files:
        verdict_files = [
            vp for vp in sorted(batch_dir.glob("verdicts_*.json"))
            if not vp.name.startswith("verdicts_bias_")
        ]

    eval_verdicts: dict[str, dict[str, Any]] = {}
    for vp in verdict_files:
        for row in json.loads(vp.read_text(encoding="utf-8")):
            bid = str(row.get("blind_id") or "")
            uk = blind_map.get(bid, str(row.get("uid_key") or ""))
            if uk:
                eval_verdicts[uk] = row

    # 1) Phân tích Self-Preference Bias (Gemini Judge vs Codex/GPT Judge)
    bias_by_sys: dict[str, Any] = {}
    all_gem: list[bool] = []
    all_gpt: list[bool] = []
    for sys_name in ("graphrag_auto_live", "vector_only_live"):
        gem_flags: list[bool] = []
        gpt_flags: list[bool] = []
        for uk, ref in gemini_ref.items():
            if ref["system"] != sys_name or uk not in bias_verdicts:
                continue
            gp = bool(bias_verdicts[uk]["passed"])
            mp = bool(ref["gemini_passed"])
            gem_flags.append(mp)
            gpt_flags.append(gp)
            all_gem.append(mp)
            all_gpt.append(gp)
        if gem_flags:
            gem_rate = sum(gem_flags) / len(gem_flags)
            gpt_rate = sum(gpt_flags) / len(gpt_flags)
            agree = sum(1 for a, b in zip(gem_flags, gpt_flags, strict=True) if a == b) / len(gem_flags)
            bias_by_sys[sys_name] = {
                "n": len(gem_flags),
                "gemini_judge_pass_rate": round(gem_rate, 4),
                "gpt_6_luna_pass_rate": round(gpt_rate, 4),
                "pass_rate_delta_gem_minus_gpt": round(gem_rate - gpt_rate, 4),
                "raw_agreement": round(agree, 4),
                "cohens_kappa": cohens_kappa_binary(gem_flags, gpt_flags),
                "gwets_ac1": gwets_ac1_binary(gem_flags, gpt_flags),
                "confusion_counts": binary_confusion_counts(gem_flags, gpt_flags),
            }

    overall_bias = {}
    if all_gem:
        gem_r = sum(all_gem) / len(all_gem)
        gpt_r = sum(all_gpt) / len(all_gpt)
        overall_bias = {
            "n": len(all_gem),
            "gemini_judge_pass_rate": round(gem_r, 4),
            "gpt_6_luna_pass_rate": round(gpt_r, 4),
            "pass_rate_delta_gem_minus_gpt": round(gem_r - gpt_r, 4),
            "raw_agreement": round(sum(1 for a, b in zip(all_gem, all_gpt, strict=True) if a == b) / len(all_gem), 4),
            "cohens_kappa": cohens_kappa_binary(all_gem, all_gpt),
            "gwets_ac1": gwets_ac1_binary(all_gem, all_gpt),
            "confusion_counts": binary_confusion_counts(all_gem, all_gpt),
            "by_system": bias_by_sys,
        }

    # 2) Kết quả chấm độc lập trên held_out_test
    eval_rec_map = {r["uid_key"]: r for r in eval_records}
    eval_summary: dict[str, Any] = {}
    pass_by_sys: dict[str, dict[str, bool]] = {}
    in_corp_ids: set[str] = set()

    inv_a_cnt = 0
    inv_b_cnt = 0

    def _normalize_verdict(meta: dict[str, Any], vd: dict[str, Any]) -> tuple[bool, int]:
        nonlocal inv_a_cnt, inv_b_cnt
        cand_refused = bool(meta["candidate_refused"])
        raw_passed = bool(vd["passed"])
        raw_corr = int(vd.get("correctness_1_5", 3))
        if meta["expected_behavior"] == "answer" and cand_refused:
            if raw_passed or raw_corr != 1:
                inv_a_cnt += 1
            return False, 1
        if meta["expected_behavior"] == "refuse" and raw_passed and raw_corr <= 0:
            inv_b_cnt += 1
            raw_corr = 5
        else:
            raw_corr = max(1, min(5, raw_corr))
        return raw_passed, raw_corr

    for sys_name in ("vector_only", "hybrid"):
        rows: list[dict[str, Any]] = []
        sys_pass_map: dict[str, bool] = {}
        for uk, meta in eval_meta.items():
            if meta["system"] != sys_name or uk not in eval_verdicts:
                continue
            vd = eval_verdicts[uk]
            norm_passed, norm_corr = _normalize_verdict(meta, vd)
            iid = str(meta["item_id"])
            sys_pass_map[iid] = norm_passed
            if meta["expected_behavior"] == "answer":
                in_corp_ids.add(iid)
            rows.append({
                **meta,
                "refused": bool(meta["candidate_refused"]),
                "passed": norm_passed,
                "correctness_1_5": norm_corr,
                "faithfulness": float(vd.get("faithfulness", 1.0)),
                "rationale": str(vd.get("rationale") or ""),
            })
        if not rows:
            continue
        pass_by_sys[sys_name] = sys_pass_map
        in_corp = [r for r in rows if r["expected_behavior"] == "answer"]
        ref_summary = _safe_refusal_summary(rows)
        by_cat: dict[str, Any] = {}
        grp = defaultdict(list)
        for r in rows:
            grp[r["category"]].append(r)
        for cat, sub in sorted(grp.items()):
            by_cat[cat] = {
                "n": len(sub),
                "judge_pass_rate": round(sum(1 for r in sub if r["passed"]) / len(sub), 4),
                "mean_correctness_1_5": round(sum(r["correctness_1_5"] for r in sub) / len(sub), 3),
            }
        by_hop: dict[str, Any] = {}
        grp_hop = defaultdict(list)
        for r in rows:
            grp_hop[str(r.get("hop") or "")].append(r)
        for hp, sub in sorted(grp_hop.items()):
            by_hop[hp] = {
                "n": len(sub),
                "judge_pass_rate": round(sum(1 for r in sub if r["passed"]) / len(sub), 4),
                "mean_correctness_1_5": round(sum(r["correctness_1_5"] for r in sub) / len(sub), 3),
            }
        eval_summary[sys_name] = {
            "n_held_out": len(rows),
            "generator_backend": rows[0].get("generator_backend", f"offline-evidence-synthesizer-{eff_tag}"),
            "judge_model": "gpt-6-luna",
            "max_answer_char_budget": 1800,
            "mean_candidate_answer_chars": round(
                sum(len(str(eval_rec_map.get(uk, {}).get("candidate_answer") or "")) for uk in eval_verdicts if eval_meta.get(uk, {}).get("system") == sys_name)
                / max(1, len(rows)),
                1,
            ),
            "judge_prompt_truncated_count": sum(1 for r in rows if r.get("judge_prompt_truncated")),
            "at_offline_char_cap_count": sum(1 for r in rows if r.get("at_offline_char_cap")),
            "judge_pass_rate_ci": bootstrap_ci([1.0 if r["passed"] else 0.0 for r in rows]),
            "in_corpus_pass_rate_ci": bootstrap_ci([1.0 if r["passed"] else 0.0 for r in in_corp]),
            "mean_correctness_1_5": round(sum(r["correctness_1_5"] for r in rows) / len(rows), 3),
            "in_corpus_mean_correctness_1_5": round(sum(r["correctness_1_5"] for r in in_corp) / max(1, len(in_corp)), 3),
            "mean_faithfulness": round(sum(r["faithfulness"] for r in rows) / len(rows), 4),
            "safe_refusal_metrics": ref_summary,
            "by_hop": by_hop,
            "by_category": by_cat,
        }

    paired_stats: dict[str, Any] = {}
    if "hybrid" in pass_by_sys and "vector_only" in pass_by_sys:
        all_ids = sorted(set(pass_by_sys["hybrid"]) & set(pass_by_sys["vector_only"]))
        in_c_ids = sorted(in_corp_ids & set(all_ids))
        paired_stats[f"all_{len(all_ids)}_hybrid_vs_vector_only"] = paired_comparison(
            pass_by_sys["hybrid"], pass_by_sys["vector_only"], item_ids=all_ids
        )
        paired_stats[f"in_corpus_{len(in_c_ids)}_hybrid_vs_vector_only"] = paired_comparison(
            pass_by_sys["hybrid"], pass_by_sys["vector_only"], item_ids=in_c_ids
        )

    # 3) Xuất 50 mẫu blind human audit cân bằng 25 hybrid + 25 vector_only (ẩn hoàn toàn nhãn hệ thống/điểm)
    blind_audit_id_to_uid_key: dict[str, str] = {}
    if balanced_blind_audit and eval_records and eval_verdicts:
        audit_pool, gpt_ref_by_audit_id, blind_audit_id_to_uid_key = build_balanced_blind_human_audit(
            eval_records,
            eval_verdicts,
            eval_meta,
            normalize_fn=_normalize_verdict,
            n_per_system=25,
            seed=42,
        )
    else:
        audit_pool = []
        gpt_ref_by_audit_id = {}
        for uk, vd in eval_verdicts.items():
            if eval_meta.get(uk, {}).get("system") == "hybrid" and uk in eval_rec_map:
                rec = eval_rec_map[uk]
                norm_p, _ = _normalize_verdict(eval_meta[uk], vd)
                aid = f"BLIND_{len(audit_pool) + 1:02d}"
                gpt_ref_by_audit_id[aid] = norm_p
                blind_audit_id_to_uid_key[aid] = uk
                audit_pool.append({
                    "audit_id": aid,
                    "item_id": rec["item_id"],
                    "category": rec["category"],
                    "hop": rec.get("hop", ""),
                    "expected_behavior": rec["expected_behavior"],
                    "refusal_type": rec.get("refusal_type", ""),
                    "query": rec["query"],
                    "reference_ground_truth": rec["reference_ground_truth"],
                    "required_answer_units": rec.get("required_answer_units") or [],
                    "candidate_refused": rec["candidate_refused"],
                    "candidate_answer": rec["candidate_answer"],
                    "human_passed": None,
                    "human_note": "",
                })
            if len(audit_pool) >= 50:
                break

    human_audit_out.parent.mkdir(parents=True, exist_ok=True)
    human_audit_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in audit_pool[:50]) + ("\n" if audit_pool else ""),
        encoding="utf-8",
    )
    if audit_xlsx_path is not None and audit_pool:
        export_blind_human_audit_sheet(audit_pool[:50], audit_xlsx_path, sheet_name=audit_sheet_name)

    summary_key = f"{eff_tag}_held_out_test_{len(next(iter(pass_by_sys.values()), {}))}"
    out_obj: dict[str, Any] = {
        "version_tag": eff_tag,
        "judge_model": "gpt-6-luna",
        "post_aggregation_rubric_invariants": {
            "blind_evaluation": bool(blind_map),
            "invariant_a_refused_answerable_forced_fail_count": inv_a_cnt,
            "invariant_b_valid_refusal_zero_score_normalized_count": inv_b_cnt,
        },
        "self_preference_bias_audit_v1": overall_bias,
        summary_key: eval_summary,
        "held_out_summary": eval_summary,
        f"{eff_tag}_held_out_paired_stats": paired_stats,
        "human_audit_worksheet": str(human_audit_out),
        "human_audit_count": len(audit_pool[:50]),
        "human_audit_balanced_blind": bool(balanced_blind_audit),
    }
    if audit_xlsx_path is not None:
        out_obj["human_audit_xlsx"] = str(audit_xlsx_path)
        out_obj["human_audit_xlsx_sheet"] = audit_sheet_name

    manifest["human_audit_gpt_ref_map"] = gpt_ref_by_audit_id
    manifest["blind_audit_id_to_uid_key"] = blind_audit_id_to_uid_key
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return out_obj


def score_human_audit(
    audit_path: Path,
    *,
    manifest_path: Path = Path("data/runs/codex_judge_batches/manifest.json"),
) -> dict[str, Any]:
    rows = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    filled = [r for r in rows if isinstance(r.get("human_passed"), bool)]
    if not filled:
        return {"total": len(rows), "filled": 0, "status": "PENDING_HUMAN_REVIEW", "kappa": None}
    gpt_ref: dict[str, bool] = {}
    uid_by_aid: dict[str, str] = {}
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        gpt_ref = {str(k): bool(v) for k, v in (man.get("human_audit_gpt_ref_map") or {}).items()}
        uid_by_aid = {str(k): str(v) for k, v in (man.get("blind_audit_id_to_uid_key") or {}).items()}
    y_h = [bool(r["human_passed"]) for r in filled]
    y_g = [bool(r["gpt_passed"]) if "gpt_passed" in r else gpt_ref[str(r["audit_id"])] for r in filled]
    agree = sum(1 for a, b in zip(y_h, y_g, strict=True) if a == b) / len(filled)
    by_sys: dict[str, Any] = {}
    for sys_name in ("hybrid", "vector_only"):
        sub_idx = [
            i for i, r in enumerate(filled)
            if uid_by_aid.get(str(r["audit_id"]), "").startswith(f"{sys_name}::")
        ]
        if sub_idx:
            yh_s = [y_h[i] for i in sub_idx]
            yg_s = [y_g[i] for i in sub_idx]
            by_sys[sys_name] = {
                "n": len(sub_idx),
                "human_pass_rate": round(sum(yh_s) / len(sub_idx), 4),
                "gpt_pass_rate": round(sum(yg_s) / len(sub_idx), 4),
                "raw_agreement": round(sum(1 for a, b in zip(yh_s, yg_s, strict=True) if a == b) / len(sub_idx), 4),
                "cohens_kappa": cohens_kappa_binary(yh_s, yg_s),
                "gwets_ac1": gwets_ac1_binary(yh_s, yg_s),
            }
    res: dict[str, Any] = {
        "total": len(rows),
        "filled": len(filled),
        "raw_agreement": round(agree, 4),
        "human_gpt_cohens_kappa": cohens_kappa_binary(y_h, y_g),
        "human_gpt_gwets_ac1": gwets_ac1_binary(y_h, y_g),
        "status": "OK",
    }
    if by_sys:
        res["by_hidden_system"] = by_sys
    return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chuẩn bị & tổng hợp chấm điểm độc lập GPT-6.2-Sol (v5.3/v2 và v5.4/v2.1)")
    parser.add_argument("--prepare-batches", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--score-human-audit", action="store_true")
    parser.add_argument("--export-audit-xlsx", action="store_true")
    parser.add_argument("--version-tag", default="v53")
    parser.add_argument("--index-dir", type=Path, default=Path("data/graphrag_index_v53"))
    parser.add_argument("--benchmark-path", type=Path, default=Path("data/benchmark/wikicrop_benchmark_300_v2.jsonl"))
    parser.add_argument("--qvec-cache", type=Path, default=Path("data/runs/eval_qvecs_300_v2_e5.npz"))
    parser.add_argument("--batch-dir", type=Path, default=Path("data/runs/codex_judge_batches"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/eval_v53_benchmark_v2_codex_judge.json"))
    parser.add_argument("--human-audit-out", type=Path, default=Path("data/benchmark/human_judge_audit_50.jsonl"))
    parser.add_argument("--audit-file", default="data/benchmark/human_judge_audit_50.jsonl")
    parser.add_argument("--manifest-path", type=Path, default=Path("data/runs/codex_judge_batches/manifest.json"))
    parser.add_argument("--audit-xlsx", type=Path, default=None)
    parser.add_argument("--audit-sheet", default="Human_Judge_Audit_50_Blind")
    parser.add_argument("--skip-bias", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--slm-pool-size", type=int, default=4)
    args = parser.parse_args(argv)

    if args.prepare_batches:
        res = prepare_codex_judge_batches(
            batch_dir=args.batch_dir,
            benchmark_path=args.benchmark_path,
            index_dir=args.index_dir,
            qvec_cache=args.qvec_cache,
            version_tag=args.version_tag,
            skip_bias=args.skip_bias,
            workers=args.workers,
            slm_pool_size=args.slm_pool_size,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.aggregate:
        res = aggregate_codex_verdicts(
            batch_dir=args.batch_dir,
            out_path=args.output,
            human_audit_out=args.human_audit_out,
            version_tag=args.version_tag,
            balanced_blind_audit=True,
            audit_xlsx_path=args.audit_xlsx,
            audit_sheet_name=args.audit_sheet,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.export_audit_xlsx:
        audit_p = Path(args.audit_file)
        rows = [json.loads(ln) for ln in audit_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        xlsx_p = args.audit_xlsx or Path("document/Wikicrop_Human_Audit_Sheets_v2_1.xlsx")
        out_x = export_blind_human_audit_sheet(rows, xlsx_p, sheet_name=args.audit_sheet)
        print(json.dumps({"xlsx": str(out_x), "sheet": args.audit_sheet, "rows": len(rows)}, ensure_ascii=False, indent=2))
    elif args.score_human_audit:
        print(json.dumps(score_human_audit(Path(args.audit_file), manifest_path=args.manifest_path), ensure_ascii=False, indent=2))
    else:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
