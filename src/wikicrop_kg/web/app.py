"""Ứng dụng FastAPI cho Web Hỏi đáp & Dẫn chứng Tài liệu gốc WikiCrop-KG trên Neo4j."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from wikicrop_kg.config import settings
from wikicrop_kg.core.json_utils import norm_vi_key
from wikicrop_kg.graph.graphrag_index import mask_vi_compound_homonyms
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.neo4j_loader import Neo4jV51Loader
from wikicrop_kg.graph.synthesizer import build_web_synthesizer
from wikicrop_kg.local_ai import (
    LocalGGUFRunner,
    LocalQueryPlanner,
    LockedFactRewriter,
    run_planned_ask,
)
from wikicrop_kg.verify.pesticide_safety_gate import format_banned_bvtv_warning
from wikicrop_kg.web.answer_formatter import (
    _TAXONOMY_ONLY_HINTS,
    detect_variety_recommendation_traits,
    filter_excerpts_by_plant_scope,
    format_web_answer,
    split_answer_points,  # noqa: F401
)
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer, format_fact_summary

STATIC_DIR = Path(__file__).resolve().parent / "static"

_SUGGESTED_QUERIES: list[dict[str, str]] = [
    {
        "category": "1 bước · Giống cây",
        "label": "Năng suất & thời gian sinh trưởng lúa ST25",
        "query": "Giống lúa ST25 có năng suất và thời gian sinh trưởng bao nhiêu?",
        "mode": "local",
    },
    {
        "category": "2 bước · Sâu bệnh & BVTV",
        "label": "Hoạt chất phòng trừ đạo ôn trên lúa",
        "query": "Bệnh đạo ôn trên cây lúa phòng trừ bằng thuốc hoặc hoạt chất nào?",
        "mode": "hybrid",
    },
    {
        "category": "3 bước · Phân loại & Canh tác",
        "label": "Họ thực vật & kỹ thuật trồng bưởi da xanh",
        "query": "Bưởi da xanh thuộc họ thực vật nào và cần điều kiện đất, kỹ thuật trồng ra sao?",
        "mode": "hybrid",
    },
    {
        "category": "Tổng quan · Toàn kho",
        "label": "Các nhóm cây trồng chính trong WikiCrop",
        "query": "Tổng hợp các nhóm cây trồng chính và đặc điểm nổi bật trong WikiCrop?",
        "mode": "global",
    },
]


_BROAD_QUERY_CUES = (
    "tổng quan", "tổng hợp", "toàn bộ", "liệt kê", "tất cả",
    "các giống", "những giống", "những cây", "các loại", "các nhóm",
    "so sánh", "những bệnh", "các bệnh", "phổ biến", "xu hướng",
)


_TRANSIENT_NEO4J_ERR_NAMES = frozenset({
    "ServiceUnavailable", "SessionExpired", "TransientError", "IncompleteCommit",
})
_SAFE_GIA_MASK_RE = re.compile(
    r"\b(?:giá\s+trị\s+(?:kinh\s+tế|dinh\s+dưỡng|sử\s+dụng|xuất\s+khẩu|dược\s+liệu|thương\s+phẩm)|giá\s+thể)\b"
)
_OUT_OF_SCOPE_MARKET_RE = re.compile(
    r"\b(?:"
    r"giá\s+(?:bán|mua|thu\s+mua|hôm\s+nay|hiện\s+nay|thị\s+trường|cả|tại\s+vườn|tại\s+chợ)"
    r"|bao\s+nhiêu\s+tiền|tiền\s+1\s*kg|vnđ|đồng/kg|mua\s+ở\s+đâu|bán\s+ở\s+đâu"
    r"|dự\s+báo\s+thời\s+tiết\s+hôm\s+nay"
    r")\b"
)


def _call_with_neo4j_retry[T](fn: Callable[[], T]) -> T:
    """Thử lại 1 lần nếu kết nối Neo4j AuraDB rảnh bị ngắt tạm thời."""
    try:
        return fn()
    except Exception as exc:
        if isinstance(exc, OSError) or type(exc).__name__ in _TRANSIENT_NEO4J_ERR_NAMES:
            time.sleep(0.25)
            return fn()
        raise


def _check_out_of_scope_query(query: str) -> str | None:
    """Từ chối an toàn các câu hỏi giá cả thị trường, mua bán hoặc thời tiết thời gian thực."""
    qn = norm_vi_key(query or "")
    if not qn:
        return None
    masked = _SAFE_GIA_MASK_RE.sub(" ", qn)
    has_price_phrase = bool(_OUT_OF_SCOPE_MARKET_RE.search(masked))
    has_price_with_unit = bool(
        re.search(r"\bgiá\b", masked)
        and re.search(r"\b(?:bao\s+nhiêu|hôm\s+nay|thị\s+trường|bán|mua|kg|tấn|tạ)\b", masked)
    )
    if has_price_phrase or has_price_with_unit:
        return (
            "Kho tri thức nông học WikiCrop-KG chỉ lưu trữ dữ liệu kỹ thuật canh tác, giống cây, "
            "phân loại và sâu bệnh; không chứa dữ liệu giá cả thị trường hoặc giao dịch theo thời gian thực."
        )
    return None


def _resolve_retrieval_budget(query: str, mode: str, requested_top_k: int) -> tuple[int, int]:
    """Tính ngân sách truy xuất vector và số đoạn dẫn chứng (requested_top_k=0 -> tự động co giãn)."""
    if requested_top_k > 0:
        return requested_top_k, requested_top_k
    qn = norm_vi_key(query or "")
    is_broad = (
        mode == "global"
        or len((query or "").split()) >= 18
        or any(cue in qn for cue in _BROAD_QUERY_CUES)
    )
    if is_broad:
        return 20, 50
    return 8, 30


class AskRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    mode: Literal["auto", "local", "global", "hybrid"] = "auto"
    top_k: int = Field(default=0, ge=0, le=100)

    @field_validator("query")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Câu hỏi không được để trống.")
        return cleaned


def create_app(
    engine: Any = None,
    explorer: Neo4jExplorer | None = None,
    *,
    neo4j_driver: Any = None,
    neo4j_database: str | None = None,
    local_ai_backend: Any = None,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI gắn WikiCropGraphRAG, Neo4jExplorer và AI Local GGUF tùy chọn."""

    def _init_local_ai_components() -> tuple[Any, LocalQueryPlanner, LockedFactRewriter]:
        backend = local_ai_backend if local_ai_backend is not None else LocalGGUFRunner()
        return backend, LocalQueryPlanner(backend), LockedFactRewriter(backend)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_loader: Neo4jV51Loader | None = None
        slm_backend, slm_planner, slm_rewriter = _init_local_ai_components()
        app.state.local_ai_backend = slm_backend
        app.state.local_planner = slm_planner
        app.state.local_rewriter = slm_rewriter
        # Khởi động ấm llama-server ở nền khi chạy server thật để tránh Cold Start 7.2s ở request đầu
        if local_ai_backend is None and hasattr(slm_backend, "warmup") and slm_backend.is_available():
            threading.Thread(target=slm_backend.warmup, name="wikicrop-slm-warmup", daemon=True).start()
        if engine is not None and explorer is not None:
            app.state.engine = engine
            app.state.explorer = explorer
            app.state.init_error = None
            try:
                yield
            finally:
                close_fn = getattr(slm_backend, "close", None)
                if callable(close_fn):
                    close_fn()
            return

        active_driver = neo4j_driver
        active_db = neo4j_database or settings.neo4j_database
        init_error: str | None = None
        if active_driver is None:
            try:
                owned_loader = Neo4jV51Loader()
                active_driver = owned_loader.driver
                active_db = owned_loader.database
            except (OSError, RuntimeError, ValueError) as exc:
                init_error = str(exc)
                active_driver = None

        app.state.explorer = explorer or Neo4jExplorer(active_driver, active_db)
        if engine is not None:
            app.state.engine = engine
        elif active_driver is not None:
            try:
                app.state.engine = WikiCropGraphRAG(
                    neo4j_driver=active_driver,
                    neo4j_database=active_db,
                    transport=build_web_synthesizer(),
                )
            except (OSError, RuntimeError, ValueError) as exc:
                init_error = str(exc)
                app.state.engine = None
        else:
            app.state.engine = None
        app.state.init_error = init_error
        try:
            yield
        finally:
            if owned_loader is not None:
                owned_loader.close()
            slm_b = getattr(app.state, "local_ai_backend", None)
            close_fn = getattr(slm_b, "close", None)
            if callable(close_fn):
                close_fn()

    app = FastAPI(
        title="WikiCrop-KG Web Q&A",
        description="Hệ thống hỏi đáp nông học tiếng Việt nối trực tiếp Neo4j kèm dẫn chứng tài liệu gốc.",
        version="0.1.0",
        lifespan=lifespan,
    )
    if engine is not None:
        app.state.engine = engine
    if explorer is not None:
        app.state.explorer = explorer
    app.state.init_error = None
    _slm_b, _slm_p, _slm_r = _init_local_ai_components()
    app.state.local_ai_backend = _slm_b
    app.state.local_planner = _slm_p
    app.state.local_rewriter = _slm_r
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    def api_health() -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        info = exp.health_and_stats()
        eng = getattr(app.state, "engine", None)
        info["synthesizer"] = getattr(getattr(eng, "transport", None), "model_name", None)
        info["embedding_backend"] = getattr(eng, "_backend_name", None) or (info.get("run_info") or {}).get("embedding_backend")
        slm_backend = getattr(app.state, "local_ai_backend", None)
        info["local_ai"] = slm_backend.status() if slm_backend is not None else {"enabled": False, "available": False, "fallback_reason": "not_configured"}
        if getattr(app.state, "init_error", None) and not info.get("error"):
            info["error"] = app.state.init_error
        return info

    @app.get("/api/suggestions")
    def api_suggestions() -> dict[str, list[dict[str, str]]]:
        return {"suggestions": _SUGGESTED_QUERIES}

    @app.post("/api/ask")
    def api_ask(req: AskRequest) -> dict[str, Any]:
        eng = getattr(app.state, "engine", None)
        if eng is None:
            detail = getattr(app.state, "init_error", None) or "Chưa kết nối được cơ sở dữ liệu Neo4j."
            raise HTTPException(status_code=503, detail=detail)
        exp: Neo4jExplorer = app.state.explorer
        slm_planner: LocalQueryPlanner = getattr(app.state, "local_planner", LocalQueryPlanner(None))
        slm_rewriter: LockedFactRewriter = getattr(app.state, "local_rewriter", LockedFactRewriter(None))

        # Cổng 1: kiểm tra ngoài phạm vi trên câu gốc trước khi gọi AI local
        oos_reason = _check_out_of_scope_query(req.query)
        if oos_reason:
            fallback_k, _ = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            return {
                "query": req.query,
                "normalized_query": req.query,
                "mode_used": req.mode,
                "planned_mode": req.mode,
                "scope_tier": "narrow",
                "slm_used": False,
                "slm_accepted": False,
                "slm_fallback_reason": "out_of_scope_raw",
                "answer": oos_reason,
                "summary_paragraphs": [oos_reason],
                "key_specs": [],
                "answer_points": [oos_reason],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": fallback_k,
                "entities": [],
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        # Chuẩn hóa & định tuyến tự động qua AI local (tự fallback tất định nếu thiếu/lỗi)
        pre_route = slm_planner.plan(req.query) if (req.mode == "auto" and req.top_k == 0) else None
        if pre_route is not None:
            effective_query = pre_route.normalized_query or req.query
            # Cổng 2: kiểm tra ngoài phạm vi trên câu đã chuẩn hóa (F-49)
            oos_norm = _check_out_of_scope_query(effective_query) if effective_query != req.query else None
            if oos_norm:
                return {
                    "query": req.query,
                    "normalized_query": effective_query,
                    "mode_used": pre_route.mode,
                    "planned_mode": pre_route.mode,
                    "scope_tier": pre_route.scope_tier,
                    "slm_used": pre_route.used_slm,
                    "slm_accepted": False,
                    "slm_fallback_reason": "out_of_scope_norm",
                    "answer": oos_norm,
                    "summary_paragraphs": [oos_norm],
                    "key_specs": [],
                    "answer_points": [oos_norm],
                    "refused": True,
                    "citations": [],
                    "source_excerpts": [],
                    "total_excerpts": 0,
                    "effective_top_k": pre_route.top_k,
                    "entities": [],
                    "facts": [],
                    "relationships": [],
                    "communities": [],
                    "entities_used": [],
                    "communities_used": [],
                }
            retrieval_top_k = pre_route.top_k
            max_excerpts = pre_route.max_excerpts
            planned_mode = pre_route.mode
            scope_tier = pre_route.scope_tier
            planner_used_slm = pre_route.used_slm
            planner_fallback_reason = pre_route.fallback_reason
        else:
            effective_query = req.query
            retrieval_top_k, max_excerpts = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
            planned_mode = req.mode
            scope_tier = "broad" if retrieval_top_k >= 16 else "balanced"
            planner_used_slm = False
            planner_fallback_reason = "explicit_override"

        # Union thực thể giữa câu gốc & câu chuẩn hóa (F-53)
        mentioned_raw = _call_with_neo4j_retry(lambda: exp.find_query_entities(req.query, limit=6))
        if effective_query != req.query:
            mentioned_norm = _call_with_neo4j_retry(lambda: exp.find_query_entities(effective_query, limit=6))
            seen_m = {str(e.get("entity_key") or "") for e in mentioned_raw if e.get("entity_key")}
            mentioned_entities = [
                *mentioned_raw,
                *(e for e in mentioned_norm if str(e.get("entity_key") or "") not in seen_m),
            ][:8]
        else:
            mentioned_entities = mentioned_raw

        engine_mode = (
            "hybrid"
            if (planned_mode in {"auto", "global"} and mentioned_entities and req.mode in {"auto", "global"})
            else (req.mode if req.mode != "auto" else planned_mode)
        )
        try:
            pipe = _call_with_neo4j_retry(
                lambda: run_planned_ask(
                    effective_query,
                    eng,
                    planner=LocalQueryPlanner(None),  # Đã định tuyến ở trên để tránh gọi SLM 2 lần
                    rewriter=None,
                    requested_mode=engine_mode,
                    requested_top_k=retrieval_top_k,
                    include_context=True,
                    rewrite_answer=False,
                )
            )
            res = pipe.raw_response
            # Kiểm tra thêm bẫy sai tiền đề/OOD trên cả câu gốc không dấu lẫn câu chuẩn hóa
            if not res.get("refused") and effective_query != req.query:
                ctx_chk = res.get("context") or {}
                bad_norm = bool(
                    hasattr(eng, "_has_agronomic_false_premise")
                    and eng._has_agronomic_false_premise(effective_query, ctx_chk)
                )
                bad_raw = bool(
                    (hasattr(eng, "_has_agronomic_false_premise") and eng._has_agronomic_false_premise(req.query, ctx_chk))
                    or (hasattr(eng, "_has_unaccented_ood_plant") and eng._has_unaccented_ood_plant(req.query, ctx_chk))
                )
                if bad_norm or bad_raw:
                    res = {
                        **res,
                        "answer": "Không tìm thấy dữ kiện có căn cứ trong WikiCrop-KG để trả lời câu hỏi này.",
                        "refused": True,
                        "citations": [],
                        "entities_used": [],
                        "communities_used": [],
                    }
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi truy vấn Neo4j/GraphRAG: {exc}") from exc

        refused = bool(res.get("refused"))
        answer_text = str(res.get("answer") or "").strip()
        ctx = res.get("context") or {}
        if refused:
            return {
                "query": req.query,
                "normalized_query": effective_query,
                "mode_used": res.get("mode_used", planned_mode),
                "planned_mode": planned_mode,
                "scope_tier": scope_tier,
                "slm_used": planner_used_slm,
                "slm_accepted": False,
                "slm_fallback_reason": "refused",
                "answer": answer_text,
                "summary_paragraphs": [answer_text] if answer_text else [],
                "key_specs": [],
                "answer_points": [answer_text] if answer_text else [],
                "refused": True,
                "citations": [],
                "source_excerpts": [],
                "total_excerpts": 0,
                "effective_top_k": retrieval_top_k,
                "entities": [],
                "facts": [],
                "relationships": [],
                "communities": [],
                "entities_used": [],
                "communities_used": [],
            }

        safe_facts = [f for f in (ctx.get("facts") or []) if not f.get("source_quarantined")]
        formatted_facts = []
        for f in safe_facts:
            fmt = format_fact_summary(f)
            if not fmt:
                continue
            formatted_facts.append(
                {
                    "fact_id": f.get("fact_id"),
                    "fact_type": f.get("fact_type"),
                    "subject_name": f.get("subject_name") or "",
                    "regulatory_status": f.get("regulatory_status", "standard"),
                    "banned_materials": f.get("banned_materials") or [],
                    "formatted": fmt,
                    "evidence": f.get("evidence") or [],
                }
            )
        safe_units = [u for u in (ctx.get("text_units") or []) if not u.get("source_quarantined")]

        qn = norm_vi_key(effective_query or "")
        q_masked = mask_vi_compound_homonyms(qn)
        noisy_chip_labels = {
            "CongDungSanPham",
            "TinhTrang",
            "DieuKienMoiTruong",
            "GiaiDoanSinhTruong",
            "BoPhanCay",
            "TacGiaDonVi",
            "DiaDanh",
        }
        entities_raw = [
            {
                "entity_key": e.get("entity_key"),
                "label": e.get("label") or ((e.get("nhan") or [""])[0]),
                "ten": e.get("ten") or e.get("ten_chinh") or "",
                "cach_goi": e.get("cach_goi") or [],
            }
            for e in (ctx.get("entities") or [])
        ]
        seen_ekeys: set[str] = set()
        entities: list[dict[str, Any]] = []
        for e in [*mentioned_entities, *entities_raw]:
            ek = str(e.get("entity_key") or "").strip()
            if ek and ek in seen_ekeys:
                continue
            lbl_e = str(e.get("label") or ((e.get("nhan") or [""])[0]))
            ten_e = str(e.get("ten") or e.get("ten_chinh") or "")
            aliases_e = list(e.get("cach_goi") or [])
            if lbl_e in noisy_chip_labels:
                matched_in_q = any(
                    len(norm_vi_key(nm)) >= 2
                    and re.search(
                        rf"(?<!\w){re.escape(norm_vi_key(nm))}(?!\w)",
                        q_masked if len(norm_vi_key(nm).split()) == 1 else qn,
                    )
                    for nm in [ten_e, *(str(a) for a in aliases_e)]
                )
                if not matched_in_q:
                    continue
            if ek:
                seen_ekeys.add(ek)
            entities.append({
                "entity_key": e.get("entity_key"),
                "label": lbl_e,
                "ten": ten_e,
                "cach_goi": aliases_e,
            })

        relationships = [
            {
                "src_key": r.get("src_key"),
                "src_name": r.get("src_name"),
                "src_labels": r.get("src_labels") or [],
                "rel_type": r.get("rel_type"),
                "dst_key": r.get("dst_key"),
                "dst_name": r.get("dst_name"),
                "dst_labels": r.get("dst_labels") or [],
            }
            for r in (ctx.get("relationships") or [])[:25]
        ]

        raw_plant_keys = [
            str(e.get("entity_key") or "")
            for e in entities
            if (
                str(e.get("label") or "") in {"CayTrong", "GiongCay", "PhanNhomGiong"}
                or str(e.get("entity_key") or "").startswith(("crop:", "variety:"))
            )
            and any(
                len(norm_vi_key(nm)) >= 2
                and re.search(
                    rf"(?<!\w){re.escape(norm_vi_key(nm))}(?!\w)",
                    q_masked if len(norm_vi_key(nm).split()) == 1 else qn,
                )
                for nm in [str(e.get("ten") or ""), *(str(a) for a in (e.get("cach_goi") or []))]
            )
        ]
        # Ưu tiên variety:* trước crop:*, và bỏ crop:<slug> nếu đã có variety:<slug>:* cùng cây
        variety_slugs = {
            k.split(":")[1] for k in raw_plant_keys if k.startswith("variety:") and len(k.split(":")) >= 2
        }
        plant_keys = [
            k for k in raw_plant_keys
            if k.startswith("variety:")
        ] + [
            k for k in raw_plant_keys
            if not k.startswith("variety:")
            and not (k.startswith("crop:") and len(k.split(":")) >= 2 and k.split(":")[1] in variety_slugs)
        ]
        mat_keys = [
            str(e.get("entity_key") or "")
            for e in mentioned_entities
            if str(e.get("label") or "") in {"HoatChatDuongChat", "SanPhamVatTu"}
            and str(e.get("entity_key") or "")
        ]
        taxonomy_rows: list[dict[str, Any]] = []
        if plant_keys and any(h in qn for h in _TAXONOMY_ONLY_HINTS):
            taxonomy_rows = _call_with_neo4j_retry(lambda: exp.get_taxonomy_for_entities(plant_keys))

        material_rows: list[dict[str, Any]] = []
        if mat_keys and not plant_keys:
            material_rows = _call_with_neo4j_retry(lambda: exp.get_material_usage(mat_keys))

        crop_only_keys = [k for k in plant_keys if k.startswith("crop:")]
        has_var_key = any(k.startswith("variety:") for k in plant_keys)
        wanted_rec_traits = (
            detect_variety_recommendation_traits(effective_query)
            if (crop_only_keys and not has_var_key)
            else []
        )
        variety_trait_facts: list[dict[str, Any]] = []
        if wanted_rec_traits:
            variety_trait_facts = _call_with_neo4j_retry(
                lambda: exp.get_crop_varieties_by_traits(crop_only_keys, wanted_rec_traits, limit=200)
            )

        mat_fact_proxies = [
            {
                "fact_id": m.get("fact_id") or f"mat:{idx}",
                "fact_type": "HuongDanDacTri",
                "subject_name": m.get("subject_name") or "",
                "target_pests": m.get("target_pests") or [],
                "materials": m.get("linked_products") or [m.get("material_name") or ""],
                "dosage_text": m.get("dosage_text") or "",
                "timing_text": m.get("timing_text") or "",
                "evidence": m.get("evidence") or [],
            }
            for idx, m in enumerate(material_rows)
            if m.get("evidence")
        ]
        communities = [
            {
                "community_key": c.get("community_key"),
                "tieu_de": c.get("tieu_de") or "",
                "tom_tat": c.get("tom_tat") or "",
                "diem_noi_bat": c.get("diem_noi_bat") or [],
                "sau_benh_chinh": c.get("sau_benh_chinh") or [],
                "ky_thuat_chinh": c.get("ky_thuat_chinh") or [],
                "target_entities": c.get("target_entities") or [],
            }
            for c in (ctx.get("communities") or [])[:max(retrieval_top_k, 8)]
        ]
        resolved_mode = str(res.get("mode_used") or req.mode)
        crop_groups: list[dict[str, Any]] = []
        if resolved_mode == "global":
            crop_groups = _call_with_neo4j_retry(lambda: exp.get_crop_groups_overview(limit=max(retrieval_top_k, 16)))

        formatted_web = format_web_answer(
            effective_query,
            answer_text,
            mode_used=resolved_mode,
            refused=False,
            entities=entities,
            facts=safe_facts,
            relationships=relationships,
            text_units=safe_units,
            communities=communities,
            crop_groups=crop_groups,
            taxonomy=taxonomy_rows,
            material_usage=material_rows,
            variety_trait_facts=variety_trait_facts,
            wanted_rec_traits=wanted_rec_traits,
        )

        rec_subject_norms = {norm_vi_key(sp["subject"]) for sp in formatted_web["key_specs"] if sp.get("subject")}
        prioritized_rec_facts = (
            [
                f for f in variety_trait_facts
                if norm_vi_key(str(f.get("subject_name") or "")) in rec_subject_norms
            ]
            if (variety_trait_facts and rec_subject_norms)
            else []
        )
        prioritized_rec_ev_facts = [f for f in prioritized_rec_facts if f.get("evidence")]
        rec_mode_active = bool(wanted_rec_traits and prioritized_rec_facts and rec_subject_norms)
        if rec_mode_active:
            # Căn chỉnh chip thực thể, bảng dữ kiện đa ngôi và sơ đồ quan hệ theo đúng các giống được đề xuất
            primary_crop_ent = next(
                (e for e in entities if str(e.get("entity_key") or "") in crop_only_keys),
                None,
            )
            rec_var_entities: list[dict[str, Any]] = []
            seen_rec_ek: set[str] = set()
            for rf in prioritized_rec_facts:
                r_ek = str(rf.get("subject_key") or "").strip()
                r_nm = str(rf.get("subject_name") or "").strip()
                if r_ek and r_ek not in seen_rec_ek:
                    seen_rec_ek.add(r_ek)
                    rec_var_entities.append({
                        "entity_key": r_ek,
                        "label": "GiongCay",
                        "ten": r_nm,
                        "cach_goi": [],
                    })
            if rec_var_entities:
                entities = ([primary_crop_ent] if primary_crop_ent else []) + rec_var_entities
                if primary_crop_ent:
                    c_key = str(primary_crop_ent.get("entity_key") or "")
                    c_name = str(primary_crop_ent.get("ten") or "")
                    existing_pairs = {(r.get("src_key"), r.get("dst_key")) for r in relationships}
                    rec_edges = [
                        {
                            "src_key": c_key,
                            "src_name": c_name,
                            "src_labels": ["CayTrong"],
                            "rel_type": "BAO_GOM",
                            "dst_key": ve["entity_key"],
                            "dst_name": ve["ten"],
                            "dst_labels": ["GiongCay"],
                        }
                        for ve in rec_var_entities
                        if (c_key, ve["entity_key"]) not in existing_pairs
                    ]
                    if len(relationships) < 2 or rec_edges:
                        relationships = [*rec_edges, *relationships][:25]
            rec_formatted_facts = []
            for rf in prioritized_rec_facts:
                fmt_r = format_fact_summary(rf)
                if not fmt_r:
                    continue
                rec_formatted_facts.append({
                    "fact_id": rf.get("fact_id"),
                    "fact_type": rf.get("fact_type"),
                    "subject_name": rf.get("subject_name") or "",
                    "regulatory_status": rf.get("regulatory_status", "standard"),
                    "banned_materials": rf.get("banned_materials") or [],
                    "formatted": fmt_r,
                    "evidence": rf.get("evidence") or [],
                })
            if rec_formatted_facts:
                formatted_facts = rec_formatted_facts

        excerpt_facts = (
            [*mat_fact_proxies, *safe_facts]
            if mat_fact_proxies
            else (prioritized_rec_ev_facts if rec_mode_active and prioritized_rec_ev_facts else safe_facts)
        )
        excerpt_units = [] if (mat_fact_proxies or (rec_mode_active and prioritized_rec_ev_facts)) else safe_units
        excerpts = _call_with_neo4j_retry(
            lambda: exp.enrich_source_excerpts(
                citations=[] if (mat_fact_proxies or (rec_mode_active and prioritized_rec_ev_facts)) else (res.get("citations") or []),
                facts=excerpt_facts,
                text_units=excerpt_units,
                max_excerpts=max_excerpts,
            )
        )
        if resolved_mode == "global" and not excerpts:
            focus_keys = [str(e.get("entity_key") or "") for e in entities if e.get("entity_key")]
            global_limit = req.top_k if req.top_k > 0 else min(max_excerpts, 24)
            excerpts = _call_with_neo4j_retry(
                lambda: exp.get_global_source_excerpts(
                    communities,
                    crop_groups,
                    focus_entity_keys=focus_keys or None,
                    limit=global_limit,
                )
            )
        excerpts = filter_excerpts_by_plant_scope(effective_query, excerpts, entities, relationships)

        # Lọc bỏ dòng thông số/dữ kiện lạc đề trong bảng `key_specs` bằng AI Local (High-Recall)
        filtered_key_specs = list(formatted_web["key_specs"])
        if len(filtered_key_specs) >= 2 and slm_rewriter.backend is not None and slm_rewriter.backend.is_available():
            spec_clauses = [
                f"{sp.get('subject', '')}: {sp.get('label', '')} {sp.get('value', '')}".strip()
                for sp in filtered_key_specs
            ]
            _, kept_spec_ids, dropped_specs, _, _ = slm_rewriter.filter_relevant(effective_query, spec_clauses)
            if dropped_specs > 0 and kept_spec_ids:
                kept_idxs = {int(fid[1:]) - 1 for fid in kept_spec_ids if fid.startswith("F") and fid[1:].isdigit()}
                if kept_idxs:
                    filtered_key_specs = [sp for idx, sp in enumerate(filtered_key_specs) if idx in kept_idxs]

        # Biên tập lại `summary_paragraphs` bằng AI Local (nếu có), bảo toàn 100% số liệu/đơn vị/cảnh báo BVTV cấm
        banned_warns = list(dict.fromkeys(w for f in safe_facts if (w := format_banned_bvtv_warning(f))))
        det_summary = list(formatted_web["summary_paragraphs"])
        final_summary = det_summary
        rw_used = False
        rw_accepted = False
        rw_reason = planner_fallback_reason
        if det_summary and slm_rewriter.backend is not None and slm_rewriter.backend.is_available():
            locked_prose = " ".join(det_summary)
            req_ents = [str(e.get("ten") or "") for e in entities if e.get("ten")][:4]
            rw = slm_rewriter.rewrite(
                locked_prose,
                query=effective_query,
                required_entities=req_ents,
                extra_warnings=banned_warns,
                separator="\n",
                select_relevant=False,
            )
            rw_used = rw.used_slm
            rw_accepted = rw.accepted
            rw_reason = rw.fallback_reason or planner_fallback_reason
            if rw.accepted and rw.text:
                final_summary = [rw.text]

        return {
            "query": req.query,
            "normalized_query": effective_query,
            "mode_used": res.get("mode_used", planned_mode),
            "planned_mode": planned_mode,
            "scope_tier": scope_tier,
            "slm_used": planner_used_slm or rw_used,
            "slm_accepted": rw_accepted,
            "slm_fallback_reason": rw_reason,
            "answer": answer_text,
            "summary_paragraphs": final_summary,
            "key_specs": filtered_key_specs,
            "answer_points": formatted_web["answer_points"],
            "refused": False,
            "citations": res.get("citations") or [],
            "source_excerpts": excerpts,
            "total_excerpts": len(excerpts),
            "effective_top_k": retrieval_top_k,
            "entities": entities,
            "facts": formatted_facts,
            "relationships": relationships,
            "communities": communities,
            "entities_used": res.get("entities_used") or [],
            "communities_used": res.get("communities_used") or [],
        }

    @app.get("/api/document/passage/{unit_id:path}")
    def api_document_passage(unit_id: str) -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        try:
            doc = _call_with_neo4j_retry(lambda: exp.get_document_passage(unit_id))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi đọc đoạn văn từ Neo4j: {exc}") from exc
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy đoạn văn gốc `{unit_id}`.")
        return doc

    @app.get("/api/explore/search")
    def api_explore_search(
        q: str = Query(..., min_length=1, max_length=200),
        limit: int = Query(default=12, ge=1, le=30),
    ) -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        try:
            items = _call_with_neo4j_retry(lambda: exp.search_entities(q, limit=limit))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi tìm kiếm thực thể Neo4j: {exc}") from exc
        return {"query": q, "items": items}

    @app.get("/api/explore/entity/{entity_key:path}")
    def api_explore_entity(entity_key: str) -> dict[str, Any]:
        exp: Neo4jExplorer = app.state.explorer
        try:
            detail = _call_with_neo4j_retry(lambda: exp.get_entity_detail(entity_key))
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi truy vấn thực thể Neo4j: {exc}") from exc
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Không tìm thấy thực thể `{entity_key}`.")
        return detail

    return app
