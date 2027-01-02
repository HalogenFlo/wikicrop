"""Giao diện dòng lệnh chính cho pipeline WikiCrop-KG v5.1."""

from __future__ import annotations

import argparse
import concurrent.futures
import inspect
import json
import os
import re
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

import networkx as nx

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import content_hash
from wikicrop_kg.extract.agy_transport import AgyError, AgyTransport
from wikicrop_kg.extract.checkpoint_store import CheckpointStore
from wikicrop_kg.extract.extractor import BlockExtractor, compute_block_input_hash
from wikicrop_kg.graph.community_builder import build_and_attach_communities
from wikicrop_kg.graph.embeddings import build_passage_embedder
from wikicrop_kg.graph.graphrag_index import (
    LocalGraphRAGIndex,
    export_graphrag_index,
    resolve_manifest_embedding_config,
)
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.neo4j_loader import (
    Neo4jV51Loader,
    assemble_graph_bundle,
    enrich_communities_v54,
    run_ai_canonicalization_pass,
)
from wikicrop_kg.graph.quality_gates import run_cypher_quality_gates
from wikicrop_kg.ingest.block_builder import build_stage1_artifacts
from wikicrop_kg.ingest.sql_mcr_reader import read_sql_mcr_corpus


def _cmd_stage1(_args: argparse.Namespace) -> int:
    corpus = read_sql_mcr_corpus(settings.sql_path)
    out = build_stage1_artifacts(corpus, output_dir=settings.data_dir / "stage1")
    print(json.dumps(out.stats, ensure_ascii=False, indent=2))
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    blocks_path = settings.data_dir / "stage1" / "extraction_blocks.jsonl"
    if not blocks_path.exists():
        print("Chưa có data/stage1/extraction_blocks.jsonl. Hãy chạy `wikicrop-kg stage1` trước.", file=sys.stderr)
        return 1

    blocks = [json.loads(ln) for ln in blocks_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit and args.limit > 0:
        blocks = blocks[: args.limit]

    workers = max(1, int(args.workers or getattr(settings, "agy_max_concurrency", 1)))
    store = CheckpointStore(settings.data_dir / "checkpoints.sqlite")
    transport = AgyTransport(max_concurrency=workers) if workers > 1 else AgyTransport()
    extractor = BlockExtractor(
        transport=transport,
        checkpoint_store=store,
        run_id=args.run_id,
        max_critique_rounds=args.critique_rounds,
        glean_all_blocks=args.glean_all,
    )
    try:
        ok, cache_hits, fail = 0, 0, 0
        stopped_reason: str | None = None
        stop_event = threading.Event()

        def _classify_stop(msg: str) -> str | None:
            if "AGY_AUTH_REQUIRED" in msg:
                return "AGY_AUTH_REQUIRED"
            if "AGY_QUOTA_EXCEEDED" in msg:
                return "AGY_QUOTA_EXCEEDED"
            return None

        try:
            if workers <= 1:
                for idx, blk in enumerate(blocks, 1):
                    try:
                        _res, trace = extractor.extract_block(blk, force=not args.resume)
                        ok += 1
                        is_hit = bool(trace.get("cache_hit"))
                        if is_hit:
                            cache_hits += 1
                        mode = "CACHE" if is_hit else "OK"
                        print(f"[{idx}/{len(blocks)}] {blk['block_id']} ({blk['page_title']}) -> {mode}", flush=True)
                    except AgyError as exc:
                        fail += 1
                        msg = str(exc)
                        print(f"[{idx}/{len(blocks)}] {blk['block_id']} ERROR: {msg}", file=sys.stderr, flush=True)
                        reason = _classify_stop(msg)
                        if reason is not None:
                            stopped_reason = reason
                            print(
                                "Đã dừng sớm để bảo toàn tiến độ. Toàn bộ block đã hoàn tất đã được lưu trong "
                                "data/checkpoints.sqlite. Hãy đổi tài khoản (`agy logout` rồi `agy login`) hoặc "
                                "đợi hồi quota rồi chạy lại `wikicrop-kg extract --resume`.",
                                file=sys.stderr,
                            )
                            break
            else:
                print_lock = threading.Lock()
                total_blks = len(blocks)

                def _worker(idx_blk: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any], dict[str, Any] | None, str | None]:
                    idx, blk = idx_blk
                    if stop_event.is_set():
                        return idx, blk, None, "STOPPED"
                    try:
                        extract_method = extractor.extract_block
                        if "cancel_event" in inspect.signature(extract_method).parameters:
                            _res, trace = extract_method(blk, force=not args.resume, cancel_event=stop_event)
                        else:
                            _res, trace = extract_method(blk, force=not args.resume)
                        return idx, blk, trace, None
                    except AgyError as exc:
                        msg = str(exc)
                        if ("AGY_CANCELLED" in msg or "AGY_COOLDOWN" in msg) and stop_event.is_set():
                            return idx, blk, None, "STOPPED"
                        if _classify_stop(msg) is not None:
                            stop_event.set()
                        return idx, blk, None, msg

                pool = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
                futures: list[concurrent.futures.Future[tuple[int, dict[str, Any], dict[str, Any] | None, str | None]]] = []
                try:
                    futures = [pool.submit(_worker, item) for item in enumerate(blocks, 1)]
                    for fut in concurrent.futures.as_completed(futures):
                        idx, blk, trace, err_msg = fut.result()
                        if err_msg == "STOPPED":
                            continue
                        if err_msg is not None:
                            fail += 1
                            with print_lock:
                                print(f"[{idx}/{total_blks}] {blk['block_id']} ERROR: {err_msg}", file=sys.stderr, flush=True)
                            reason = _classify_stop(err_msg)
                            if reason is not None and stopped_reason is None:
                                stopped_reason = reason
                            if stop_event.is_set():
                                for pending in futures:
                                    pending.cancel()
                        else:
                            assert trace is not None
                            ok += 1
                            is_hit = bool(trace.get("cache_hit"))
                            if is_hit:
                                cache_hits += 1
                            mode = "CACHE" if is_hit else "OK"
                            with print_lock:
                                print(f"[{idx}/{total_blks}] {blk['block_id']} ({blk['page_title']}) -> {mode}", flush=True)
                except KeyboardInterrupt:
                    stop_event.set()
                    for pending in futures:
                        pending.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                else:
                    pool.shutdown(wait=True, cancel_futures=False)
                if stopped_reason is not None:
                    print(
                        "Đã dừng sớm để bảo toàn tiến độ. Toàn bộ block đã hoàn tất đã được lưu trong "
                        "data/checkpoints.sqlite. Hãy đổi tài khoản (`agy logout` rồi `agy login`) hoặc "
                        "đợi hồi quota rồi chạy lại `wikicrop-kg extract --resume`.",
                        file=sys.stderr,
                    )
        except KeyboardInterrupt:
            stop_event.set()
            stopped_reason = stopped_reason or "INTERRUPTED"
            print(
                "\nĐã nhận tín hiệu dừng Ctrl+C; các block đã xong đã được lưu an toàn trong data/checkpoints.sqlite. "
                "Chạy lại `wikicrop-kg extract --resume` để tiếp tục.",
                file=sys.stderr,
            )

    finally:
        store.close()
    remaining = len(blocks) - ok
    print(
        json.dumps(
            {
                "total": len(blocks),
                "ok": ok,
                "cache_hits": cache_hits,
                "fail": fail,
                "remaining": remaining,
                "stopped_reason": stopped_reason,
            },
            ensure_ascii=False,
        )
    )
    return 0 if fail == 0 else 2


def _current_schema_and_prompt_hashes() -> tuple[str | None, str | None]:
    """Lấy schema_hash 64 ký tự chuẩn khớp 100% với BlockExtractor.schema_hash (không khóa cứng prompt_hash của extract flags)."""
    from wikicrop_kg.core.json_utils import content_hash
    from wikicrop_kg.extract.schemas import BlockExtractionResult

    return content_hash(BlockExtractionResult.model_json_schema()), None


def _build_indexed_bundle(
    args: argparse.Namespace,
    *,
    export_index: bool,
) -> tuple[Any, list[dict[str, Any]], set[int] | None, dict[str, Any]]:
    """Tải dữ liệu Stage 1 + checkpoint, chạy Stage 3/6 và xuất GraphRAG Index cục bộ nếu bật."""
    stage1_dir = settings.data_dir / "stage1"
    pages_meta = [
        json.loads(ln)
        for ln in (stage1_dir / "pages.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    text_units = [
        json.loads(ln)
        for ln in (stage1_dir / "text_units.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    blocks_path = stage1_dir / "extraction_blocks.jsonl"
    valid_input_hashes: dict[str, str] | None = None
    if blocks_path.exists():
        valid_input_hashes = {
            b["block_id"]: compute_block_input_hash(b)
            for b in (json.loads(ln) for ln in blocks_path.read_text(encoding="utf-8").splitlines() if ln.strip())
        }

    schema_hash, prompt_hash = _current_schema_and_prompt_hashes()
    ckpt_path = settings.data_dir / "checkpoints.sqlite"
    if ckpt_path.exists():
        store = CheckpointStore(ckpt_path)
        try:
            total_ok_in_db = store.count_ok_records()
            sig_params = inspect.signature(store.load_all_succeeded).parameters
            count_params = inspect.signature(store.count_ok_records).parameters
            load_kwargs: dict[str, Any] = {"valid_input_hashes": valid_input_hashes}
            count_kwargs: dict[str, Any] = {}
            if "valid_input_hashes" in count_params:
                count_kwargs["valid_input_hashes"] = valid_input_hashes
            if "schema_hash" in sig_params and schema_hash:
                load_kwargs["schema_hash"] = schema_hash
                if "schema_hash" in count_params:
                    count_kwargs["schema_hash"] = schema_hash
            if "prompt_hash" in sig_params and prompt_hash:
                load_kwargs["prompt_hash"] = prompt_hash
                if "prompt_hash" in count_params:
                    count_kwargs["prompt_hash"] = prompt_hash
            valid_ok_in_db = store.count_ok_records(**count_kwargs) if count_kwargs else total_ok_in_db
            extracted = store.load_all_succeeded(**load_kwargs)
        finally:
            store.close()
        stale_skipped = total_ok_in_db - len(extracted)
        if stale_skipped > 0:
            print(
                f"[CẢNH BÁO] Hợp lệ hiện hành: {valid_ok_in_db}; đã bỏ qua {stale_skipped}/{total_ok_in_db} bản ghi cũ trong checkpoints.sqlite "
                "do lệch input_hash/schema_hash với cấu hình hiện hành (cần chạy `wikicrop-kg extract --resume` để cập nhật).",
                file=sys.stderr,
            )
        from wikicrop_kg.extract.prompts import KNOWLEDGE_PROMPT_VERSION

        old_prompt_ver = sum(
            1
            for rec in extracted
            if (rec.get("trace") or {}).get("prompt_version")
            and (rec.get("trace") or {}).get("prompt_version") != KNOWLEDGE_PROMPT_VERSION
        )
        if old_prompt_ver > 0:
            print(
                f"[CẢNH BÁO] Có {old_prompt_ver}/{len(extracted)} bản ghi dùng prompt_version cũ "
                f"(khác '{KNOWLEDGE_PROMPT_VERSION}').",
                file=sys.stderr,
            )
    else:
        extracted = []

    if args.extracted_pages_only and valid_input_hashes is not None:
        expected_by_page: dict[int, int] = {}
        for line in blocks_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                block = json.loads(line)
                pid = int(block["page_id"])
                expected_by_page[pid] = expected_by_page.get(pid, 0) + 1
        ok_by_page: dict[int, int] = {}
        for record in extracted:
            pid = int(record["page_id"])
            ok_by_page[pid] = ok_by_page.get(pid, 0) + 1
        for pid in sorted(ok_by_page):
            expected = expected_by_page.get(pid, 0)
            if ok_by_page[pid] < expected:
                print(
                    f"[WARNING] Extracted page {pid} has {ok_by_page[pid]}/{expected} OK blocks from Stage 1.",
                    file=sys.stderr,
                )

    filter_pids = {int(r["page_id"]) for r in extracted} if args.extracted_pages_only else None
    ai_clusters = None
    ai_concepts = None
    ai_findings = None
    if args.use_ai_canonicalize:
        ai_clusters, ai_concepts, ai_findings = run_ai_canonicalization_pass(
            pages_meta,
            text_units,
            extracted,
            filter_page_ids=filter_pids,
            max_critique_rounds=args.critique_rounds,
        )

    embed_backend = args.embed_backend or getattr(settings, "embedding_backend", "auto")
    embed_model = args.embed_model or getattr(settings, "embedding_model", "intfloat/multilingual-e5-small")
    embed_dim = getattr(settings, "embedding_dim", 384)
    v56_default_dir = settings.data_dir / "graphrag_index_v56"
    v55_default_dir = settings.data_dir / "graphrag_index_v55"
    v54_default_dir = settings.data_dir / "graphrag_index_v54"
    req_v56 = (
        "v5.6" in str(args.run_id or "").lower()
        or "v56" in str(args.run_id or "").lower()
        or str(getattr(args, "schema_version", "") or "") == "wikicrop-v5.6-graphrag"
    )
    req_v55 = (
        "v5.5" in str(args.run_id or "").lower()
        or "v55" in str(args.run_id or "").lower()
        or str(getattr(args, "schema_version", "") or "") == "wikicrop-v5.5-graphrag"
    )
    index_dir = Path(args.index_dir) if getattr(args, "index_dir", None) else (
        v56_default_dir if (req_v56 or (not req_v55 and v56_default_dir.exists())) else (
            v55_default_dir if (req_v55 or v55_default_dir.exists()) else (v54_default_dir if v54_default_dir.exists() else (settings.data_dir / "graphrag_index"))
        )
    )

    cached_by_text_hash: dict[str, list[float]] = {}
    v60_default_dir = settings.data_dir / "graphrag_index_v60"
    fallback_index_dir = settings.data_dir / "graphrag_index"
    fallback_v53_dir = settings.data_dir / "graphrag_index_v53"
    cache_dirs = [
        p for p in (index_dir, v60_default_dir, v54_default_dir, fallback_v53_dir, fallback_index_dir)
        if p == index_dir or p.resolve() != index_dir.resolve()
    ]
    for cand_dir in cache_dirs:
        cached_manifest_path = cand_dir / "manifest.json"
        cached_units_path = cand_dir / "text_units.jsonl"
        cached_emb_path = cand_dir / "embeddings.npz"
        if not (cached_manifest_path.exists() and cached_units_path.exists() and cached_emb_path.exists()):
            continue
        try:
            prev_manifest = json.loads(cached_manifest_path.read_text(encoding="utf-8"))
            prev_backend, _, prev_dim = resolve_manifest_embedding_config(prev_manifest, default_dim=0)
            target_backend = f"transformers:{embed_model}" if embed_backend in {"auto", "transformers"} else str(embed_backend)
            if prev_backend == target_backend:
                if int(prev_dim) != int(embed_dim):
                    raise RuntimeError(
                        f"Embedding dimension mismatch in {cand_dir}: manifest dim={prev_dim}, expected dim={embed_dim}."
                    )
                import numpy as np

                npz = np.load(cached_emb_path, allow_pickle=False)
                prev_u_ids = [str(x) for x in npz["unit_ids"].tolist()]
                prev_u_vecs = npz["unit_embeddings"]
                if prev_u_vecs.ndim != 2 or int(prev_u_vecs.shape[1]) != int(embed_dim):
                    raise RuntimeError(
                        f"Embedding matrix dimension mismatch in {cand_dir}: shape={prev_u_vecs.shape}, expected dim={embed_dim}."
                    )
                vec_by_uid = {
                    uid: prev_u_vecs[i].astype(float).tolist()
                    for i, uid in enumerate(prev_u_ids)
                }
                for ln in cached_units_path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    uid = str(row.get("unit_id") or "")
                    txt = str(row.get("clean_text") or "")
                    if uid in vec_by_uid and txt:
                        cached_by_text_hash[content_hash(txt)] = vec_by_uid[uid]
                if cached_by_text_hash:
                    break
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"[INFO] Bỏ qua cache vector cũ tại {cand_dir} ({exc}); thử nguồn tiếp theo.", file=sys.stderr)
            cached_by_text_hash.clear()

    if cached_by_text_hash:
        embed_backend_used = f"transformers:{embed_model}" if embed_backend in {"auto", "transformers"} else str(embed_backend)
        embed_dim_used = int(embed_dim)
        _real_embedder: dict[str, Any] = {"fn": None, "backend": embed_backend_used, "dim": embed_dim_used}

        def embed_batch_fn(texts: list[str]) -> list[list[float]]:
            out: list[list[float] | None] = [None] * len(texts)
            miss_idxs: list[int] = []
            miss_texts: list[str] = []
            for idx_t, txt in enumerate(texts):
                hit = cached_by_text_hash.get(content_hash(txt))
                if hit is not None:
                    if len(hit) != embed_dim_used:
                        raise RuntimeError(
                            f"Cached embedding dimension mismatch: expected {embed_dim_used}, got {len(hit)}."
                        )
                    out[idx_t] = hit
                else:
                    miss_idxs.append(idx_t)
                    miss_texts.append(txt)
            if miss_texts:
                if _real_embedder["fn"] is None:
                    fn, b_used, d_used = build_passage_embedder(embed_backend, embed_model, embed_dim)
                    if b_used != embed_backend_used or int(d_used) != embed_dim_used:
                        raise RuntimeError(
                            f"Embedding backend/dimension mismatch: cached={embed_backend_used} (dim={embed_dim_used}), "
                            f"computed={b_used} (dim={d_used}). Refusing to mix incompatible embeddings."
                        )
                    _real_embedder["fn"] = fn
                    _real_embedder["backend"] = b_used
                    _real_embedder["dim"] = int(d_used)
                computed = _real_embedder["fn"](miss_texts)
                for idx_m, vec in zip(miss_idxs, computed, strict=True):
                    if len(vec) != embed_dim_used:
                        raise RuntimeError(
                            f"Computed embedding dimension mismatch: expected {embed_dim_used}, got {len(vec)}."
                        )
                    out[idx_m] = vec
            if any(v is None for v in out):
                raise RuntimeError("Missing embedding vector in batch output.")
            return [v for v in out if v is not None]
    else:
        embed_batch_fn, embed_backend_used, embed_dim_used = build_passage_embedder(
            embed_backend,
            embed_model,
            embed_dim,
        )
        if embed_backend == "transformers" and not str(embed_backend_used).startswith("transformers"):
            raise RuntimeError(
                f"Embedding backend mismatch: requested 'transformers', got '{embed_backend_used}'."
            )
        if int(embed_dim_used) != int(embed_dim):
            raise RuntimeError(
                f"Embedding dimension mismatch: expected {embed_dim}, got {embed_dim_used}."
            )
    eff_embed_model = embed_model if embed_backend_used.startswith("transformers") else embed_backend_used

    bundle = assemble_graph_bundle(
        pages_meta,
        text_units,
        extracted,
        run_id=args.run_id,
        schema_version=getattr(args, "schema_version", None),
        embed_batch_fn=embed_batch_fn,
        embedding_dim=embed_dim_used,
        embedding_backend=embed_backend_used,
        embedding_model=eff_embed_model,
        filter_page_ids=filter_pids,
        ai_crop_clusters=ai_clusters,
        ai_concept_map=ai_concepts,
        extra_triage_findings=ai_findings,
    )
    if args.build_communities:
        build_and_attach_communities(
            bundle,
            embed_batch_fn=embed_batch_fn,
            embedding_dim=embed_dim_used,
            use_ai_summary=bool(getattr(args, "ai_communities", False)),
            max_critique_rounds=args.critique_rounds,
        )
        enrich_communities_v54(
            bundle,
            embed_batch_fn=embed_batch_fn,
            embedding_dim=embed_dim_used,
        )

    runs_dir = settings.data_dir / "runs"
    triage_path = bundle.triage_queue.export(runs_dir)
    if getattr(bundle, "schema_version", "") == "wikicrop-v5.5-graphrag":
        triage_v55_path = runs_dir / "triage_report_v55.json"
        triage_v55_path.write_text(triage_path.read_text(encoding="utf-8"), encoding="utf-8")
        triage_path = triage_v55_path
    index_manifest: dict[str, Any] | None = None
    if export_index:
        index_manifest = export_graphrag_index(
            bundle,
            index_dir,
            embedding_backend=embed_backend_used,
            embedding_model=eff_embed_model,
            embedding_dim=embed_dim_used,
        )

    metrics = _compute_bundle_metrics(
        bundle,
        run_id=args.run_id,
        embed_backend_used=embed_backend_used,
        embed_model_used=eff_embed_model,
        embed_dim_used=embed_dim_used,
        triage_path=triage_path,
    )
    safe_run = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(args.run_id or "run"))
    metrics_path = runs_dir / f"{safe_run}_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_text = json.dumps(metrics, ensure_ascii=False, indent=2)
    metrics_path.write_text(metrics_text, encoding="utf-8")
    (runs_dir / "latest_metrics.json").write_text(metrics_text, encoding="utf-8")

    meta_out: dict[str, Any] = {
        "embedding": {"backend": embed_backend_used, "model": eff_embed_model, "dim": embed_dim_used},
        "triage_report": str(triage_path),
        "metrics_report": str(metrics_path),
    }
    if index_manifest is not None:
        meta_out["graphrag_index"] = index_manifest
    return bundle, pages_meta, filter_pids, meta_out


def _compute_bundle_metrics(
    bundle: Any,
    *,
    run_id: str,
    embed_backend_used: str,
    embed_model_used: str,
    embed_dim_used: int,
    triage_path: Path,
) -> dict[str, Any]:
    """Tính đầy đủ các chỉ số đồ thị & chất lượng để đối chiếu luận văn."""
    label_counts: dict[str, int] = {
        "CayTrong": len(bundle.crops),
        "GiongCay": len(bundle.varieties),
        "NhomCay": len(bundle.crop_groups),
        "PhanNhomGiong": len(bundle.variety_subgroups),
        "PhanLoaiSinhHoc": len(bundle.taxa),
        "QuanSatTinhTrang": len(bundle.observations),
        "HuongDanDacTri": len(bundle.pesticide_guidances),
        "BuocCanhTac": len(bundle.cultivation_steps),
    }
    for c in bundle.concepts:
        sl = str(c.get("sub_label") or "KhaiNiemMien")
        label_counts[sl] = label_counts.get(sl, 0) + 1

    rel_counts = dict(Counter(e["rel_type"] for e in bundle.edges))
    evidenced_fids = {
        e["src_key"]
        for e in bundle.edges
        if e["rel_type"] == "CHUNG_MINH_BOI" and e["src_label"] in {"QuanSatTinhTrang", "HuongDanDacTri", "BuocCanhTac"}
    }
    total_facts = len(bundle.observations) + len(bundle.pesticide_guidances) + len(bundle.cultivation_steps)

    # Domain LCC (excluding meta nodes & Plantae super-hub)
    dom_nodes: set[tuple[str, str]] = (
        {("CayTrong", c["crop_key"]) for c in bundle.crops}
        | {("GiongCay", v["variety_key"]) for v in bundle.varieties}
        | {("NhomCay", g["key"]) for g in bundle.crop_groups}
        | {("PhanNhomGiong", s["key"]) for s in bundle.variety_subgroups}
        | {("PhanLoaiSinhHoc", t["taxon_key"]) for t in bundle.taxa if t["taxon_key"] != "taxon:plantae"}
        | {(c["sub_label"], c["concept_key"]) for c in bundle.concepts}
    )
    fact_keys = {o["fact_id"] for o in bundle.observations} | {p["fact_id"] for p in bundle.pesticide_guidances} | {s["fact_id"] for s in bundle.cultivation_steps}
    g = nx.Graph()
    for nk in dom_nodes:
        g.add_node(nk)
    fact_members: dict[str, list[tuple[str, str]]] = {}
    for e in bundle.edges:
        u = (e["src_label"], e["src_key"])
        v = (e["dst_label"], e["dst_key"])
        if "taxon:plantae" in {u[1], v[1]}:
            continue
        if u in dom_nodes and v in dom_nodes:
            g.add_edge(u, v)
        elif u in dom_nodes and v[1] in fact_keys:
            fact_members.setdefault(v[1], []).append(u)
        elif v in dom_nodes and u[1] in fact_keys:
            fact_members.setdefault(u[1], []).append(v)
    for linked in fact_members.values():
        for i in range(1, len(linked)):
            g.add_edge(linked[0], linked[i])
    lcc_nodes = len(max(nx.connected_components(g), key=len)) if g.number_of_nodes() else 0
    isolated_dom = sum(1 for _, deg in g.degree() if deg == 0)

    unit_status = dict(Counter(o.get("unit_conversion_status", "unknown") for o in bundle.observations))
    triage_summary = json.loads(triage_path.read_text(encoding="utf-8")).get("summary", {}) if triage_path.exists() else {}
    approval_breakdown = dict(Counter(str(p.get("wiki_approval_status") or "untracked") for p in bundle.pages))

    from wikicrop_kg.graph.quality_gates import evaluate_bundle_quality_gates

    is_v57_bundle = (
        getattr(bundle, "schema_version", "") == "wikicrop-v5.7-graphrag"
        or "v5.7" in str(run_id).lower()
        or "v57" in str(run_id).lower()
    )
    is_v56_bundle = (
        getattr(bundle, "schema_version", "") == "wikicrop-v5.6-graphrag"
        or "v5.6" in str(run_id).lower()
        or "v56" in str(run_id).lower()
    )
    is_v55_bundle = (
        getattr(bundle, "schema_version", "") == "wikicrop-v5.5-graphrag"
        or "v5.5" in str(run_id).lower()
        or "v55" in str(run_id).lower()
    )
    waivers_v57 = settings.data_dir / "curation" / "triage_waivers_v57.json"
    waivers_v56 = settings.data_dir / "curation" / "triage_waivers_v56.json"
    waivers_v55 = settings.data_dir / "curation" / "triage_waivers_v55.json"
    waivers_v54 = settings.data_dir / "curation" / "triage_waivers_v54.json"
    if is_v57_bundle and waivers_v57.exists():
        waivers_path = waivers_v57
    elif is_v56_bundle and waivers_v56.exists():
        waivers_path = waivers_v56
    elif is_v55_bundle and waivers_v55.exists():
        waivers_path = waivers_v55
    elif waivers_v54.exists():
        waivers_path = waivers_v54
    else:
        waivers_path = settings.data_dir / "curation" / "triage_waivers.json"
    gates_report = evaluate_bundle_quality_gates(
        bundle,
        expected_page_ids=[int(p["page_id"]) for p in bundle.pages],
        expected_plantdb_ids=[],
        waivers_path=waivers_path if waivers_path.exists() else None,
    )

    return {
        "run_id": run_id,
        "schema_version": getattr(bundle, "schema_version", "wikicrop-v5.4-graphrag"),
        "embedding": {"backend": embed_backend_used, "model": embed_model_used, "dim": embed_dim_used},
        "counts": {
            "pages": len(bundle.pages),
            "text_units": len(bundle.text_units),
            "entities_domain": len(dom_nodes) + sum(1 for t in bundle.taxa if t["taxon_key"] == "taxon:plantae"),
            "domain_entity_count_excl_plantae": gates_report["domain_entity_count_excl_plantae"],
            "domain_total_nodes_incl_facts_excl_plantae": gates_report["domain_total_nodes_incl_facts_excl_plantae"],
            "facts_total": total_facts,
            "communities": len(bundle.communities),
            "edges": len(bundle.edges),
        },
        "labels": label_counts,
        "relationships_by_type": rel_counts,
        "domain_lcc": {
            "domain_entity_count_excl_plantae": g.number_of_nodes(),
            "domain_nodes_excl_plantae": g.number_of_nodes(),
            "lcc_nodes": lcc_nodes,
            "lcc_pct": round(100.0 * lcc_nodes / max(1, g.number_of_nodes()), 2),
            "isolated_domain_nodes": isolated_dom,
        },
        "domain_lcc_excl_plantae": {
            "domain_entity_count_excl_plantae": g.number_of_nodes(),
            "domain_nodes_excl_plantae": g.number_of_nodes(),
            "lcc_nodes": lcc_nodes,
            "lcc_pct": round(100.0 * lcc_nodes / max(1, g.number_of_nodes()), 2),
            "isolated_domain_nodes": isolated_dom,
        },
        "gate1_citation_coverage": {
            "facts_with_evidence": len(evidenced_fids),
            "facts_total": total_facts,
            "coverage_pct": round(100.0 * len(evidenced_fids) / max(1, total_facts), 2),
        },
        "unit_conversion_breakdown": unit_status,
        "quality_signals": {
            "conflict_flag_count": sum(1 for o in bundle.observations if o.get("conflict_flag")),
            "non_numeric_conflict_count": sum(1 for o in bundle.observations if o.get("unit_conversion_status") == "non_numeric" and o.get("conflict_flag")),
            "ocr_temp_suspect_count": sum(
                1 for row in (*bundle.observations, *bundle.cultivation_steps) if row.get("ocr_temp_suspect")
            ),
            "source_quarantined_count": sum(
                1 for row in (*bundle.observations, *bundle.pesticide_guidances, *bundle.cultivation_steps) if row.get("source_quarantined")
            ),
            "generic_untargeted_count": sum(1 for p in bundle.pesticide_guidances if p.get("generic_untargeted")),
        },
        "data_governance": {
            "page_approval_breakdown": approval_breakdown,
        },
        "triage_summary": triage_summary,
        "quality_gates": gates_report,
    }


def _cmd_index(args: argparse.Namespace) -> int:
    try:
        _bundle, _pages, _fpids, meta_out = _build_indexed_bundle(args, export_index=True)
    except (AgyError, RuntimeError) as exc:
        print(
            f"Lệnh `wikicrop-kg index` tạm dừng do lỗi ({exc}). "
            "Các bước đã hoàn tất trước đó vẫn được lưu an toàn trong data/checkpoints.sqlite.",
            file=sys.stderr,
        )
        return 2
    print(json.dumps(meta_out, ensure_ascii=False, indent=2))
    return 0


def _cmd_load_neo4j(args: argparse.Namespace) -> int:
    try:
        bundle, pages_meta, filter_pids, meta_out = _build_indexed_bundle(
            args,
            export_index=not args.no_export_index,
        )
    except (AgyError, RuntimeError) as exc:
        print(
            f"Stage 3/6 hoặc Embedding tạm dừng do lỗi ({exc}). "
            "Các lô đã xử lý xong đã được lưu trong data/checkpoints.sqlite; "
            "hãy kiểm tra lại hoặc chạy lại `wikicrop-kg load-neo4j`.",
            file=sys.stderr,
        )
        return 2

    loader = Neo4jV51Loader()
    try:
        if getattr(args, "reset", False):
            loader.clear_database()
        load_stats = loader.load_bundle(bundle)

        expected_pages = [
            p
            for p in pages_meta
            if p.get("page_type") not in {"redirect", "junk"}
            and (filter_pids is None or p["page_id"] in filter_pids)
        ]
        expected_pids = [p["page_id"] for p in expected_pages]
        expected_pmids = [p["plantdb_id"] for p in expected_pages if p.get("plantdb_id")]
        gates = run_cypher_quality_gates(
            loader.driver,
            loader.database,
            expected_page_ids=expected_pids,
            expected_plantdb_ids=expected_pmids or None,
        )
    finally:
        loader.close()
    metrics_path_str = meta_out.get("metrics_report")
    if metrics_path_str and Path(metrics_path_str).exists():
        m_obj = json.loads(Path(metrics_path_str).read_text(encoding="utf-8"))
        m_obj["loaded"] = load_stats
        m_obj["quality_gates"] = gates
        m_txt = json.dumps(m_obj, ensure_ascii=False, indent=2)
        Path(metrics_path_str).write_text(m_txt, encoding="utf-8")
        (settings.data_dir / "runs" / "latest_metrics.json").write_text(m_txt, encoding="utf-8")
    print(
        json.dumps(
            {
                "loaded": load_stats,
                **meta_out,
                "quality_gates": gates,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if gates["all_passed"] else 3


def _cmd_ask(args: argparse.Namespace) -> int:
    from wikicrop_kg.local_ai import LocalGGUFRunner, LocalQueryPlanner, LockedFactRewriter, run_planned_ask

    v60_default_dir = settings.data_dir / "graphrag_index_v60"
    v57_default_dir = settings.data_dir / "graphrag_index_v57"
    v56_default_dir = settings.data_dir / "graphrag_index_v56"
    v55_default_dir = settings.data_dir / "graphrag_index_v55"
    v54_default_dir = settings.data_dir / "graphrag_index_v54"

    slm_backend = LocalGGUFRunner()
    planner = LocalQueryPlanner(slm_backend)
    rewriter = LockedFactRewriter(slm_backend)

    if args.source == "local-index":
        index_dir = Path(args.index_dir) if args.index_dir else (
            v60_default_dir if v60_default_dir.exists() else (
                v57_default_dir if v57_default_dir.exists() else (
                    v56_default_dir if v56_default_dir.exists() else (
                        v55_default_dir if v55_default_dir.exists() else (
                            v54_default_dir if v54_default_dir.exists() else (settings.data_dir / "graphrag_index")
                        )
                    )
                )
            )
        )
        try:
            idx = LocalGraphRAGIndex(index_dir)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        engine = WikiCropGraphRAG(local_index=idx)
        pipe = run_planned_ask(
            args.query,
            engine,
            planner=planner,
            rewriter=rewriter,
            requested_mode=args.mode,
            requested_top_k=args.top_k if args.top_k is not None else 0,
            retrieval_only=args.retrieval_only,
            include_context=False,
            rewrite_answer=not args.retrieval_only,
        )
    else:
        loader = Neo4jV51Loader()
        try:
            engine = WikiCropGraphRAG(neo4j_driver=loader.driver, neo4j_database=loader.database)
            pipe = run_planned_ask(
                args.query,
                engine,
                planner=planner,
                rewriter=rewriter,
                requested_mode=args.mode,
                requested_top_k=args.top_k if args.top_k is not None else 0,
                retrieval_only=args.retrieval_only,
                include_context=False,
                rewrite_answer=not args.retrieval_only,
            )
        finally:
            loader.close()
    res = dict(pipe.raw_response)
    if not args.retrieval_only:
        res["deterministic_answer"] = pipe.deterministic_answer
        res["final_answer"] = pipe.final_answer
        res["answer"] = pipe.final_answer
        res["normalized_query"] = pipe.route.normalized_query
        res["planned_mode"] = pipe.route.mode
        res["scope_tier"] = pipe.route.scope_tier
        res["slm_used"] = pipe.route.used_slm or pipe.rewrite.used_slm
        res["slm_accepted"] = pipe.rewrite.accepted
        res["slm_fallback_reason"] = pipe.rewrite.fallback_reason or pipe.route.fallback_reason
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from wikicrop_kg.web.app import create_app

    proxy_headers = bool(getattr(args, "proxy_headers", True))
    forwarded_allow_ips = str(
        getattr(args, "forwarded_allow_ips", None)
        or os.getenv("WIKICROP_TRUSTED_PROXY_IPS", "127.0.0.1")
    )
    uvicorn.run(
        create_app(),
        host=args.host,
        port=int(args.port),
        log_level=args.log_level,
        proxy_headers=proxy_headers,
        forwarded_allow_ips=forwarded_allow_ips,
    )
    return 0


def _select_v60_pilot_blocks(blocks: list[dict[str, Any]], pilot_count: int) -> list[dict[str, Any]]:
    """Chọn deterministically `pilot_count` block khó nhất cho cổng Pilot v6.0."""
    from wikicrop_kg.ingest.stage1_v60 import detect_extended_ocr_temp

    fixed_pids = {863, 864, 323, 324, 374, 391, 351}
    priority_terms = ("st25", "om5451", "bưởi da xanh", "azoxystrobin", "imidacloprid", "paraquat", "chuối")

    def _score(blk: dict[str, Any]) -> tuple[int, int, str]:
        txt = str(blk.get("rendered_prompt_text") or "").lower()
        title = str(blk.get("page_title") or "").lower()
        pid = int(blk.get("page_id") or 0)
        sc = 0
        if pid in fixed_pids:
            sc += 50
        if detect_extended_ocr_temp(txt):
            sc += 40
        if "|" in txt:
            sc += 25
        for term in priority_terms:
            if term in title or term in txt:
                sc += 15
        if any(c.get("chunk_kind") == "table_rows" for c in (blk.get("chunks") or [])):
            sc += 20
        sc += min(len(txt) // 500, 10)
        return (-sc, -len(txt), str(blk.get("block_id") or ""))

    ranked = sorted(blocks, key=_score)
    return ranked[: max(1, int(pilot_count))]


def _cmd_stage1_v60(args: argparse.Namespace) -> int:
    from wikicrop_kg.ingest.stage1_v60 import export_stage1_v60

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    summary = export_stage1_v60(src_dir, dst_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_extract_v60(args: argparse.Namespace) -> int:
    from wikicrop_kg.extract.agy_transport import AgyTransport
    from wikicrop_kg.extract.parallel_runner import ParallelExtractionRunner

    stage1_dir = Path(args.stage1_dir)
    blocks_path = stage1_dir / "extraction_blocks.jsonl"
    if not blocks_path.exists():
        print(f"Thiếu {blocks_path}. Hãy chạy `wikicrop-kg stage1-v60` trước.", file=sys.stderr)
        return 1
    blocks = [
        json.loads(ln)
        for ln in blocks_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.pilot and int(args.pilot) > 0:
        blocks = _select_v60_pilot_blocks(blocks, int(args.pilot))
    elif args.limit and int(args.limit) > 0:
        blocks = blocks[: int(args.limit)]

    transport = AgyTransport(max_concurrency=int(args.workers))
    runner = ParallelExtractionRunner(
        transport=transport,
        db_path=Path(args.db_path),
        workers=int(args.workers),
        run_id=str(args.run_id),
        max_critique_rounds=int(args.critique_rounds),
    )
    summary = runner.run(blocks, resume=bool(args.resume))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if int(summary.get("fail", 0)) == 0 and summary.get("stopped_reason") is None else 2


def _cmd_build_v60(args: argparse.Namespace) -> int:
    from wikicrop_kg.graph.build_v60 import build_v60_index, export_embeddings_v60

    block_ids: set[str] | None = None
    if args.pilot_ids_file:
        p = Path(args.pilot_ids_file)
        block_ids = {ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    out = build_v60_index(
        stage1_dir=Path(args.stage1_dir),
        checkpoint_db=Path(args.db_path),
        out_dir=Path(args.index_dir),
        block_ids=block_ids,
        run_id=str(args.run_id),
    )
    if not bool(getattr(args, "skip_embeddings", False)):
        out["embeddings"] = export_embeddings_v60(
            Path(args.index_dir),
            model_name=str(getattr(args, "embed_model", None) or "intfloat/multilingual-e5-small"),
        )
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if out["shacl"]["passed"] else 2


def _cmd_load_neo4j_v60(args: argparse.Namespace) -> int:
    from wikicrop_kg.graph.neo4j_loader_v60 import load_v60_index_to_neo4j

    summary = load_v60_index_to_neo4j(
        index_dir=Path(args.index_dir),
        stage1_dir=Path(args.stage1_dir) if args.stage1_dir else None,
        reset=bool(getattr(args, "reset", False)),
        batch_size=int(args.batch_size),
        cdc_state_path=Path(args.cdc_state) if args.cdc_state else None,
        run_id=args.run_id,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _add_bundle_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--extracted-pages-only", action="store_true")
    p.add_argument("--use-ai-canonicalize", action="store_true", help="Dùng AiCanonicalizer (agy.exe) hợp nhất tên gọi & kiểm toán phân loại")
    p.add_argument(
        "--embed-backend",
        choices=["auto", "transformers", "hash"],
        default=None,
        help="Backend tạo vector ngữ nghĩa cho :DoanVanBan & :CongDong (mặc định: auto ưu tiên transformers local)",
    )
    p.add_argument("--embed-model", default=None, help="Tên/đường dẫn model embedding HuggingFace local")
    p.add_argument("--critique-rounds", type=int, default=3, help="Số vòng phản biện Resolver <-> Auditor & Community Grounding Critic")
    p.add_argument("--build-communities", action="store_true", default=True, help="Phân cụm cộng đồng Louvain Tầng 6 (:CongDong) cho Global GraphRAG")
    p.add_argument("--no-communities", dest="build_communities", action="store_false", help="Bỏ qua bước sinh cộng đồng Tầng 6 (:CongDong)")
    p.add_argument("--ai-communities", action="store_true", default=False, help="Dùng LLM + Grounding Critic để tóm tắt các :CongDong (mặc định dùng tóm tắt tất định 0 tốn quota)")
    p.add_argument("--index-dir", default=None, help="Thư mục lưu GraphRAG Index cục bộ (mặc định ưu tiên data/graphrag_index_v56)")
    p.add_argument("--run-id", default="wikicrop-run-v5.6")
    p.add_argument("--schema-version", default=None, help="Phiên bản schema bundle (ví dụ wikicrop-v5.6-graphrag, wikicrop-v5.5-graphrag hoặc wikicrop-v5.4-graphrag)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wikicrop-kg")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stage1", help="Đọc SQL MCR và sinh DoanVanBan + ExtractionBlock")

    p_ext = sub.add_parser("extract", help="Chạy trích xuất Open-Tail qua headless AGY")
    p_ext.add_argument("--limit", type=int, default=0)
    p_ext.add_argument("--resume", action="store_true", default=True)
    p_ext.add_argument("--no-resume", dest="resume", action="store_false")
    p_ext.add_argument("--critique-rounds", type=int, default=3, help="Số vòng phản biện & Gleaning (Extractor <-> Auditor)")
    p_ext.add_argument("--glean-all", dest="glean_all", action="store_true", default=True, help="Chạy vòng phản biện cho mọi block (mặc định bật)")
    p_ext.add_argument("--selective-glean", dest="glean_all", action="store_false", help="Chỉ chạy phản biện chọn lọc ở block bảng/PARTIAL/dài")
    p_ext.add_argument("--workers", type=int, default=None, help="Số luồng agy.exe chạy song song (mặc định theo WIKICROP_AGY_CONCURRENCY)")
    p_ext.add_argument("--run-id", default="wikicrop-run-v5.4")

    p_idx = sub.add_parser("index", help="Lắp ráp KG + Cộng đồng + Xuất GraphRAG Index cục bộ (không cần Neo4j)")
    _add_bundle_flags(p_idx)

    p_load = sub.add_parser("load-neo4j", help="Nạp đồ thị v5.1 vào wikicrop-neo4j và chạy 5 Cổng Cypher")
    p_load.add_argument("--reset", action="store_true", default=False, help="Xóa dữ liệu cũ trước khi nạp (mặc định: tắt)")
    p_load.add_argument("--no-export-index", action="store_true", help="Không tự xuất GraphRAG Index cục bộ")
    _add_bundle_flags(p_load)

    p_ask = sub.add_parser("ask", help="Truy vấn GraphRAG (Local / Global Map-Reduce / Hybrid)")
    p_ask.add_argument("query", help="Câu hỏi tiếng Việt cần truy xuất/tổng hợp")
    p_ask.add_argument("--mode", choices=["auto", "local", "global", "hybrid"], default="auto")
    p_ask.add_argument("--source", choices=["local-index", "neo4j"], default="local-index")
    p_ask.add_argument("--top-k", type=int, default=0)
    p_ask.add_argument("--retrieval-only", action="store_true", help="Chỉ trả kết quả truy xuất ngữ cảnh + trích dẫn, không gọi LLM tổng hợp")
    p_ask.add_argument("--index-dir", default=None)

    p_srv = sub.add_parser("serve", help="Khởi chạy Web App hỏi đáp & dẫn chứng tài liệu gốc nối Neo4j")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--proxy-headers", dest="proxy_headers", action="store_true", default=True)
    p_srv.add_argument("--no-proxy-headers", dest="proxy_headers", action="store_false")
    p_srv.add_argument("--forwarded-allow-ips", default=None)
    p_srv.add_argument("--log-level", default="info")

    p_s1v6 = sub.add_parser("stage1-v60", help="Xuất Stage 1 sạch v6.0 giữ 100% unit_id parity")
    p_s1v6.add_argument("--src-dir", default="data/stage1")
    p_s1v6.add_argument("--dst-dir", default="data/stage1_v60")

    p_ev6 = sub.add_parser("extract-v60", help="Trích xuất song song v6.0 qua AGY (10-15 luồng, WAL resume)")
    p_ev6.add_argument("--stage1-dir", default="data/stage1_v60")
    p_ev6.add_argument("--db-path", default="data/checkpoints_v60.sqlite")
    p_ev6.add_argument("--workers", type=int, default=12)
    p_ev6.add_argument("--pilot", type=int, default=0)
    p_ev6.add_argument("--limit", type=int, default=0)
    p_ev6.add_argument("--critique-rounds", type=int, default=1)
    p_ev6.add_argument("--resume", action="store_true", default=True)
    p_ev6.add_argument("--no-resume", dest="resume", action="store_false")
    p_ev6.add_argument("--run-id", default="wikicrop-run-v6.0")

    p_bv6 = sub.add_parser("build-v60", help="Lắp ráp GraphRAG Index v6.0 + cổng SHACL (0 waiver)")
    p_bv6.add_argument("--stage1-dir", default="data/stage1_v60")
    p_bv6.add_argument("--db-path", default="data/checkpoints_v60.sqlite")
    p_bv6.add_argument("--index-dir", default="data/graphrag_index_v60")
    p_bv6.add_argument("--pilot-ids-file", default=None)
    p_bv6.add_argument("--run-id", default="wikicrop-run-v6.0")
    p_bv6.add_argument("--skip-embeddings", action="store_true", help="Bỏ qua bước xuất embeddings cho index v6.0")
    p_bv6.add_argument("--embed-model", default=None, help="Tên model embedding local")

    p_nv6 = sub.add_parser("load-neo4j-v60", help="Nạp data/graphrag_index_v60 vào Neo4j 5 (chỉ chạy khi được duyệt)")
    p_nv6.add_argument("--index-dir", default="data/graphrag_index_v60")
    p_nv6.add_argument("--stage1-dir", default="data/stage1_v60")
    p_nv6.add_argument("--reset", action="store_true", default=False, help="Xóa dữ liệu cũ trước khi nạp (mặc định: tắt)")
    p_nv6.add_argument("--batch-size", type=int, default=200)
    p_nv6.add_argument("--cdc-state", default=None, help="Đường dẫn file trạng thái CDC content_hash")
    p_nv6.add_argument("--run-id", default=None)

    args = parser.parse_args(argv)
    if args.cmd == "stage1":
        return _cmd_stage1(args)
    if args.cmd == "extract":
        return _cmd_extract(args)
    if args.cmd == "index":
        return _cmd_index(args)
    if args.cmd == "load-neo4j":
        return _cmd_load_neo4j(args)
    if args.cmd == "ask":
        return _cmd_ask(args)
    if args.cmd == "serve":
        return _cmd_serve(args)
    if args.cmd == "stage1-v60":
        return _cmd_stage1_v60(args)
    if args.cmd == "extract-v60":
        return _cmd_extract_v60(args)
    if args.cmd == "build-v60":
        return _cmd_build_v60(args)
    if args.cmd == "load-neo4j-v60":
        return _cmd_load_neo4j_v60(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
