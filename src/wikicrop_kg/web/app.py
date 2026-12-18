"""Ứng dụng FastAPI cho Web Hỏi đáp & Dẫn chứng Tài liệu gốc WikiCrop-KG trên Neo4j."""

from __future__ import annotations

import re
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
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI gắn WikiCropGraphRAG và Neo4jExplorer."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_loader: Neo4jV51Loader | None = None
        if engine is not None and explorer is not None:
            app.state.engine = engine
            app.state.explorer = explorer
            app.state.init_error = None
            yield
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
        retrieval_top_k, max_excerpts = _resolve_retrieval_budget(req.query, req.mode, req.top_k)
        oos_reason = _check_out_of_scope_query(req.query)
        if oos_reason:
            return {
                "query": req.query,
                "mode_used": req.mode,
                "answer": oos_reason,
                "summary_paragraphs": [oos_reason],
                "key_specs": [],
                "answer_points": [oos_reason],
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

        exp: Neo4jExplorer = app.state.explorer
        mentioned_entities = _call_with_neo4j_retry(lambda: exp.find_query_entities(req.query, limit=6))
        engine_mode = "hybrid" if (req.mode in {"auto", "global"} and mentioned_entities) else req.mode
        try:
            res = _call_with_neo4j_retry(
                lambda: eng.answer(
                    req.query,
                    mode=engine_mode,
                    top_k=retrieval_top_k,
                    include_context=True,
                )
            )
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Lỗi truy vấn Neo4j/GraphRAG: {exc}") from exc

        refused = bool(res.get("refused"))
        answer_text = str(res.get("answer") or "").strip()
        ctx = res.get("context") or {}
        if refused:
            return {
                "query": req.query,
                "mode_used": res.get("mode_used", req.mode),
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
                    "formatted": fmt,
                    "evidence": f.get("evidence") or [],
                }
            )
        safe_units = [u for u in (ctx.get("text_units") or []) if not u.get("source_quarantined")]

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
            if ek:
                seen_ekeys.add(ek)
            entities.append({
                "entity_key": e.get("entity_key"),
                "label": e.get("label") or ((e.get("nhan") or [""])[0]),
                "ten": e.get("ten") or e.get("ten_chinh") or "",
                "cach_goi": e.get("cach_goi") or [],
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

        qn = norm_vi_key(req.query or "")
        q_masked = mask_vi_compound_homonyms(qn)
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
            detect_variety_recommendation_traits(req.query)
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
            req.query,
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
                if norm_vi_key(str(f.get("subject_name") or "")) in rec_subject_norms and f.get("evidence")
            ]
            if (variety_trait_facts and rec_subject_norms)
            else []
        )
        excerpt_facts = (
            [*mat_fact_proxies, *safe_facts]
            if mat_fact_proxies
            else ([*prioritized_rec_facts, *safe_facts] if prioritized_rec_facts else safe_facts)
        )
        excerpt_units = [] if mat_fact_proxies else safe_units
        excerpts = _call_with_neo4j_retry(
            lambda: exp.enrich_source_excerpts(
                citations=[] if mat_fact_proxies else (res.get("citations") or []),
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
        excerpts = filter_excerpts_by_plant_scope(req.query, excerpts, entities, relationships)
        return {
            "query": req.query,
            "mode_used": res.get("mode_used", req.mode),
            "answer": answer_text,
            "summary_paragraphs": formatted_web["summary_paragraphs"],
            "key_specs": formatted_web["key_specs"],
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
