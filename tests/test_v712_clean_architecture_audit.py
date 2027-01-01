"""RED contracts for the v7.12 rev-14 clean architecture audit."""
from __future__ import annotations

import ast
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.graph.embeddings import LocalTransformersEmbedder
from wikicrop_kg.graph.graphrag_index import LocalGraphRAGIndex
from wikicrop_kg.graph.graphrag_query import WikiCropGraphRAG
from wikicrop_kg.graph.semantic_router import (
    _canonicalize_for_router,
    clear_proto_cache,
    get_default_embed_fn,
    load_router_config,
    register_default_embed_fn,
)
from wikicrop_kg.graph.synthesizer import OfflineEvidenceSynthesizer
from wikicrop_kg.local_ai.fidelity_verifier import verify_rewrite_fidelity
from wikicrop_kg.local_ai.premise_verifier import _valid_context_query
from wikicrop_kg.verify.pesticide_safety_gate import (
    format_permitted_bvtv_legality_lead,
    is_pesticide_class_compatible,
)
from wikicrop_kg.web.app import create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = Path("data/graphrag_index_v60")
MANIFEST = INDEX_DIR / "manifest.json"


@pytest.fixture(scope="module")
def _e2e_runtime() -> Iterator[tuple[TestClient, Callable[[str], list[float]]]]:
    if not MANIFEST.is_file():
        pytest.skip(f"Real GraphRAG index manifest missing: {MANIFEST}")
    embedder = LocalTransformersEmbedder("intfloat/multilingual-e5-small", local_files_only=True)
    cfg = load_router_config()
    protos: list[str] = []
    for sec in ("mode_prototypes", "relation_groups", "trait_groups", "ood_domains", "query_intents"):
        for val in (cfg.get(sec) or {}).values():
            items = val.get("prototypes_vi") if isinstance(val, dict) else val
            if isinstance(items, list):
                protos.extend(str(p).strip() for p in items if str(p).strip())
    cache: dict[str, list[float]] = {}
    unique = list(dict.fromkeys(_canonicalize_for_router(p) for p in protos if p.strip()))
    if unique:
        for text, vec in zip(unique, embedder._encode([f"query: {p}" for p in unique], batch_size=128), strict=True):
            cache[text] = vec
    def embed(text: str) -> list[float]:
        key = _canonicalize_for_router(text)
        if key not in cache:
            cache[key] = embedder.embed_query(key)
        return cache[key]
    prev = get_default_embed_fn()
    register_default_embed_fn(embed)
    clear_proto_cache()
    idx = LocalGraphRAGIndex(INDEX_DIR)
    engine = WikiCropGraphRAG(local_index=idx, embed_query_fn=embed,
        transport=OfflineEvidenceSynthesizer(embed_fn=embed), min_cosine=0.80)
    client = TestClient(create_app(engine=engine, explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=None))
    try:
        yield client, embed
    finally:
        clear_proto_cache()
        register_default_embed_fn(prev)


def _ask(client: TestClient, query: str, use_local_ai: bool = False) -> tuple[dict[str, Any], str]:
    resp = client.post("/api/ask", json={"query": query, "use_local_ai": use_local_ai})
    assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
    data = resp.json()
    return data, str(data.get("answer") or "").casefold()


def _extract_js_function(src: str, name: str) -> str:
    match = re.search(r"\bfunction\s+" + re.escape(name) + r"\s*\([^)]*\)\s*\{", src)
    assert match, f"production function {name} not found"
    brace = src.find("{", match.start())
    depth, quote, escaped = 0, None, False
    for i in range(brace, len(src)):
        ch = src[i]
        if quote:
            if escaped: escaped = False
            elif ch == "\\": escaped = True
            elif ch == quote: quote = None
        elif ch in "'\"`": quote = ch
        elif ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0: return src[match.start():i + 1]
    raise AssertionError(f"unclosed function {name}")


def test_app_js_poll_transient_errors_initialized_and_bounded() -> None:
    src = (ROOT / "src/wikicrop_kg/web/static/app.js").read_text(encoding="utf-8")
    assert re.search(r"let\s+transientErrors\s*=\s*0\s*;", src)
    assert not re.search(r"let\s+transientErrors\s*;", src)
    poll = src[src.index("} catch (pollErr)"):src.index("};", src.index("} catch (pollErr)"))]
    expr = re.search(r"const\s+isFatal\s*=\s*([\s\S]*?);", poll)
    assert expr
    js = "const pollErr={message:'transient'}; const isFatal=(transientErrors)=> (" + expr.group(1) + "); let count=0, fatalAt=0; for(let attempt=1;attempt<=6;attempt++){if(isFatal(count)){fatalAt=attempt;break;}count+=1;} if(fatalAt!==6) process.exit(2);"
    subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True)


def test_app_js_render_paragraph_with_cites_handles_object_and_safety() -> None:
    src = (ROOT / "src/wikicrop_kg/web/static/app.js").read_text(encoding="utf-8")
    funcs = "\n".join(_extract_js_function(src, name) for name in ("escapeHtml", "buildCitationUnitMap", "renderParagraphWithCites"))
    js = funcs + "\n" + r'''const excerpts=[{unit_id:'u:100:0001'},{unit_id:'u:100:0002'},{unit_id:'u:100:0003'}];
const citations=[{source_id:'u:100:0001'},{source_id:'u:100:0002'},{source_id:'u:100:0003'}];
const pc=[{paragraph_index:0,unit_ids:['u:100:0002'],is_safety:false},{paragraph_index:1,unit_ids:[],is_safety:true},{paragraph_index:2,unit_ids:[],is_safety:false}];
const a=renderParagraphWithCites('Data',0,excerpts,citations,pc);
const b=renderParagraphWithCites('\u0054h\u00f4ng b\u00e1o an to\u00e0n chung.',1,excerpts,citations,pc);
const c=renderParagraphWithCites('Other',2,excerpts,citations,pc);
if(!a.includes('data-unit-id="u:100:0002"')||!a.includes('[2]'))process.exit(2);
if(b.includes('cite-sup')||c.includes('cite-sup'))process.exit(3);'''
    subprocess.run(["node", "-e", js], check=True, capture_output=True, text=True)


def test_app_js_explore_controls_no_inline_flex_row_override() -> None:
    src = (ROOT / "src/wikicrop_kg/web/static/app.js").read_text(encoding="utf-8")
    assert not re.search(r"graph-controls[^\n]{0,180}style\s*=\s*['\"]display\s*:\s*flex", src, re.IGNORECASE)


def test_app_js_chip_respects_server_ai_available() -> None:
    src = (ROOT / "src/wikicrop_kg/web/static/app.js").read_text(encoding="utf-8")
    assert re.search(r"!serverAiAvailable[\s\S]{0,180}useAiToggle\.disabled", src)
    assert not re.search(r"useAiToggle\.disabled\s*=\s*false", src)


def test_comparison_response_emits_focus_keys_for_both_compared_entities(_e2e_runtime) -> None:
    client, _ = _e2e_runtime
    data, _ = _ask(client, "So s\u00e1nh n\u0103ng su\u1ea5t c\u1ee7a ST25 v\u00e0 ST24")
    keys = set(data.get("focus_keys") or [])
    assert {"giongcay:lua_st25", "giongcay:lua_st24"} <= keys
    entities = data.get("entities") or []
    exact = {e.get("entity_key"): e.get("exact_match") for e in entities if isinstance(e, dict)}
    assert exact.get("giongcay:lua_st25") is True
    assert exact.get("giongcay:lua_st24") is True
    js = (ROOT / "src/wikicrop_kg/web/static/app.js").read_text(encoding="utf-8")
    assert "data.focus_keys" in js


def test_gguf_runner_skips_abandoned_queue_jobs_and_honors_cancel_event() -> None:
    from wikicrop_kg.local_ai.gguf_runner import LocalGGUFRunner
    runner = LocalGGUFRunner.__new__(LocalGGUFRunner)
    # Use the actual constructor for queue machinery, while replacing model setup.
    runner.__init__(model_path=Path("unused.gguf"), lock_wait_s=0.05)
    runner._loaded = True
    runner._backend_kind = "llama_cpp"
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []
    class LLM:
        def __call__(self, prompt, **kwargs):
            calls.append("first" if "first" in prompt else "other")
            if "first" in prompt:
                entered.set(); release.wait(2)
            return {"choices": [{"text": "ok"}]}
    runner._llm = LLM()
    first_result: list[tuple[Any, str, float]] = []
    one = threading.Thread(target=lambda: first_result.append(runner.generate("sys", "first", lock_wait_s=1)))
    one.start(); assert entered.wait(2)
    _, queued_status, _ = runner.generate("sys", "second", lock_wait_s=0.05)
    assert queued_status == "busy_queue"
    cancelled = threading.Event(); cancelled.set()
    _, cancel_status, _ = runner.generate("sys", "third", cancel_event=cancelled)
    assert cancel_status == "cancelled"
    release.set(); one.join(3)
    assert not one.is_alive()
    assert calls == ["first"]


def test_report_queue_wait_preserves_active_polish_step() -> None:
    from wikicrop_kg.web.app import _AskJobStore
    store = _AskJobStore()
    jid = store.create("q", True)["job_id"]
    store.set_stage(jid, "polishing", "Polishing", "polish")
    store.set_stage(jid, "queued", "Waiting", None)
    queued = store.get_snapshot(jid)
    assert next(step for step in queued["steps"] if step["id"] == "polish")["status"] == "active"
    src = (ROOT / "src/wikicrop_kg/web/app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    hook = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_execute_ask_with_queue_hook")
    report = next(n for n in ast.walk(hook) if isinstance(n, ast.FunctionDef) and n.name == "_report_queue_wait")
    call = next(n for n in ast.walk(report) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "on_stage")
    assert len(call.args) == 3 and isinstance(call.args[2], ast.Constant) and call.args[2].value is None


def test_api_ask_start_resolves_proxy_client_ip_per_user() -> None:
    class Engine:
        def retrieve(self, query, **kwargs):
            time.sleep(.25)
            return {"mode_used": "local", "entities": [], "text_units": [], "facts": [], "relationships": [], "communities": []}
    client = TestClient(create_app(engine=Engine(), explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=None))
    statuses: list[int] = []
    def send(i: int) -> None:
        r = client.post("/api/ask/start", json={"query": f"q{i}"}, headers={"X-Forwarded-For": f"10.0.0.{i}"})
        statuses.append(r.status_code)
    threads = [threading.Thread(target=send, args=(i,)) for i in range(1, 10)]
    for t in threads: t.start()
    for t in threads: t.join(5)
    assert len(statuses) == 9
    assert statuses.count(429) == 0


@pytest.mark.parametrize("query", [
    "K\u1ef9 thu\u1eadt c\u1ea1o m\u1ee7 c\u00e2y l\u00faa theo nguy\u00ean t\u1eafc IPM nh\u01b0 th\u1ebf n\u00e0o?",
    "Th\u1eddi gian c\u00e1ch ly (PHI) khi thu ho\u1ea1ch c\u1ee7 l\u00faa l\u00e0 bao nhi\u00eau ng\u00e0y?",
])
def test_premise_verifier_does_not_bypass_false_premise_with_ipm_phi_or_va(query: str) -> None:
    assert _valid_context_query(query, "") is False


def test_fidelity_verifier_blocks_attached_unit_number_mutations() -> None:
    result = verify_rewrite_fidelity(
        "M\u1ef1c n\u01b0\u1edbc ru\u1ed9ng duy tr\u00ec 15cm trong 10ng\u00e0y v\u1edbi 5l\u00edt dung d\u1ecbch.",
        "M\u1ef1c n\u01b0\u1edbc ru\u1ed9ng duy tr\u00ec 99cm trong 25ng\u00e0y v\u1edbi 2l\u00edt dung d\u1ecbch.")
    assert result.ok is False


def test_entity_linker_cao_chemical_vs_vietnamese_adjective_and_unified_guards(_e2e_runtime) -> None:
    from wikicrop_kg.web.app import _find_query_entities_local
    client, embed = _e2e_runtime
    idx = client.app.state.engine.local_index
    query = "Gi\u1ed1ng l\u00faa n\u00e0o c\u00f3 n\u0103ng su\u1ea5t cao nh\u1ea5t?"
    link_sets = [
        {e.get("entity_key") for e in idx.search_local(query, embed(query)).get("entities", []) if isinstance(e, dict)},
        {e.get("entity_key") for e in Neo4jExplorer(None, "neo4j", local_index=idx).find_query_entities(query) if isinstance(e, dict)},
        {e.get("entity_key") for e in _find_query_entities_local(idx, query)},
    ]
    assert all("hoatchatduongchat:cao" not in keys for keys in link_sets)
    chem = "H\u00e0m l\u01b0\u1ee3ng CaO b\u00f3n kh\u1eed chua cho \u0111\u1ea5t ph\u00e8n l\u00e0 bao nhi\u00eau?"
    assert any(e.get("entity_key") == "hoatchatduongchat:cao" for e in idx.search_local(chem, embed(chem)).get("entities", []))
    ask = "B\u1ec7nh l\u00f9n xo\u1eafn l\u00e1 tr\u00ean l\u00faa do r\u1ea7y n\u00e0o truy\u1ec1n, c\u00f3 k\u00fd ch\u1ee7 ph\u1ee5 l\u00e0 c\u1ecf g\u00ec v\u00e0 d\u00f9ng ho\u1ea1t ch\u1ea5t n\u00e0o tr\u1eeb m\u00f4i gi\u1edbi?"
    data, _ = _ask(client, ask)
    assert "saubenh:ray" not in {e.get("entity_key") for e in data.get("entities") or [] if isinstance(e, dict)}
    assert "[C\u1ea3nh b\u00e1o ph\u00e1p l\u00fd: ho\u1ea1t ch\u1ea5t thu\u1ed9c danh m\u1ee5c c\u1ea5m" not in str(data.get("answer") or "")


def test_chlorpyrifos_methyl_cites_chlorpyrifos_ethyl_and_mipcin_class() -> None:
    lead = format_permitted_bvtv_legality_lead([{
        "variant_label": "Chlorpyrifos-methyl", "distinct_banned_active": "chlorpyrifos-ethyl"
    }])
    assert "chlorpyrifos-ethyl" in lead.casefold()
    assert is_pesticide_class_compatible("Mipcin", "b\u1ec7nh \u0111\u1ea1o \u00f4n") is False
    assert is_pesticide_class_compatible("Isoprocarb", "b\u1ec7nh \u0111\u1ea1o \u00f4n") is False


def test_ho_tro_chan_gio_reverse_vi_semantics() -> None:
    data = json.loads((ROOT / "data/ontology/multihop_relation_semantics.json").read_text(encoding="utf-8"))
    rel = data.get("relations", data).get("HO_TRO_CHAN_GIO")
    assert rel is not None
    assert rel["reverse_vi"].format(src="Ch\u00f4m ch\u00f4m", dst="B\u1ea1ch \u0111\u00e0n") == "Ch\u00f4m ch\u00f4m \u0111\u01b0\u1ee3c ch\u1eafn gi\u00f3 b\u1edfi B\u1ea1ch \u0111\u00e0n"


def test_no_locals_get_or_hardcoded_greening_filter_in_codebase() -> None:
    app_path = ROOT / "src/wikicrop_kg/web/app.py"
    explorer_path = ROOT / "src/wikicrop_kg/web/neo4j_explorer.py"
    if not app_path.is_file() or not explorer_path.is_file():
        pytest.skip("Architecture source modules are not present in this isolated workspace")
    app = ast.parse(app_path.read_text(encoding="utf-8"))
    assert not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "locals" for n in ast.walk(app))
    text = app_path.read_text(encoding="utf-8")
    assert "in locals()" not in text
    assert not re.search(r"(?i)\b\w*_?m0[56]\w*\b", text)
    assert not re.search(r"#\s*M0[56]\b", text)
    explorer = explorer_path.read_text(encoding="utf-8")
    method = explorer.split("def get_pest_symptoms_bulk", 1)[1].split("\n    def ", 1)[0]
    assert "greening" not in method.casefold()
    assert "r\u1ec5 th\u1ed1i nhi\u1ec1u" not in method.casefold()


def test_rebuilt_v60_index_zero_ocr_stubs_and_clean_merges() -> None:
    if not MANIFEST.is_file(): pytest.skip(f"Real GraphRAG index manifest missing: {MANIFEST}")
    def read(name: str) -> list[dict[str, Any]]:
        path = INDEX_DIR / name
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    units, facts, entities = read("text_units.jsonl"), read("facts.jsonl"), read("entities.jsonl")
    def active(row: dict[str, Any]) -> bool:
        return not row.get("source_quarantined") and not row.get("exclude_from_retrieval")
    for page in ("863", "864"):
        assert any(active(x) and page in str(x.get("unit_id", "")) for x in units)
        assert any(active(x) and page in json.dumps(x, ensure_ascii=False) for x in facts)
    target = next((x for x in units if x.get("unit_id") == "u:871:0003"), None)
    assert target and target.get("exclude_from_retrieval") is True
    stubs = ("Ch\u01b0a x\u00e1c \u0111\u1ecbnh, c\u1ea7n b\u1ed5 sung ngu\u1ed3n", "Kh\u00f4ng c\u00f3 th\u00f4ng tin.")
    assert not any(active(x) and any(t in str(x.get("clean_text") or "") for t in stubs) for x in units)
    patterns = (r"\b\d+\s*[oO]\s*[Cc]\b", "l\u1ec7ch g\u00f3c 300", "g\u00f3c 450", r"30\s*[-\u2013]\s*350")
    contents = [str(x.get("summary") or x.get("raw_value") or "") for x in facts if active(x)]
    contents += [str(x.get("clean_text") or "") for x in units if active(x)]
    for pattern in patterns:
        assert not any(re.search(pattern, text, re.IGNORECASE) for text in contents)
    keys = [str(x.get("entity_key") or "") for x in entities]
    assert len({"saubenh:vi_rut_cuon_la", "saubenh:virut_cuon_la"} & set(keys)) <= 1
    assert "giongcay:l18" not in keys and "giongcay:bong_vai_l18" in keys
    assert "saubenh:rung_trai_non" not in keys and "trieuchung:rung_trai_non" in keys
    pattern = r"(?i)\b(?:c\u1ea7n|t\u1eadp trung|k\u1ebft h\u1ee3p|ng\u00e2m|t\u01b0\u1edbi|phun|b\u00f3n|c\u1ea1o)\s"
    assert not any((x.get("sub_label") or x.get("label")) == "GiaiDoanSinhTruong" and len(str(x.get("ten") or "")) > 40 and re.search(pattern, str(x.get("ten") or "")) for x in entities)


@pytest.mark.parametrize("query,required,forbidden", [
    ("L\u00e1 non b\u01b0\u1edfi b\u1ecb n\u00e2u \u0111en v\u00e0 r\u1ee5ng ch\u1ec9 c\u00f2n tr\u01a1 c\u1ecdng \u0111\u1ecdt l\u00e0 do s\u00e2u g\u00ec, thu\u1ed1c Radiant 60EC \u0111\u1eb7c tr\u1ecb s\u00e2u \u0111\u00f3 ch\u1ee9a ho\u1ea1t ch\u1ea5t n\u00e0o?", ("mu\u1ed7i \u0111\u1ee5c l\u00e1", "radiant", "spinetoram"), ("s\u00e2u v\u1ebd b\u00f9a", "nh\u1ec7n \u0111\u1ecf", "v\u00e0ng l\u00e1 th\u1ed1i r\u1ec5")),
    ("B\u01b0\u1edfi L\u00f4ng C\u1ed5 c\u00f2 l\u00e0m g\u1ed1c gh\u00e9p cho c\u00e2y g\u00ec, th\u00edch h\u1ee3p lo\u1ea1i \u0111\u1ea5t n\u00e0o v\u00e0 c\u00f3 \u0111\u1eb7c \u0111i\u1ec3m g\u00ec v\u1edbi b\u1ec7nh v\u00e0ng l\u00e1 th\u1ed1i r\u1ec5?", ("b\u01b0\u1edfi", "ph\u00f9 sa", "v\u00e0ng l\u00e1 th\u1ed1i r\u1ec5"), ("greening", "v\u00e0ng l\u00e1 g\u00e2n xanh")),
    ("M\u1ed1i li\u00ean h\u1ec7 canh t\u00e1c gi\u1eefa c\u00e2y b\u00ecnh linh, d\u1eeba n\u01b0\u1edbc v\u1edbi c\u00e2y b\u01b0\u1edfi l\u00e0 g\u00ec?", ("b\u00ecnh linh", "d\u1eeba n\u01b0\u1edbc", "ch\u1eafn gi\u00f3"), ("b\u01b0\u1edfi \u0111\u1ecf", "b\u01b0\u1edfi l\u00f4ng c\u1ed5 c\u00f2", "brix")),
])
def test_real_index_synthesis_contracts(_e2e_runtime, query: str, required: tuple[str, ...], forbidden: tuple[str, ...]) -> None:
    client, _ = _e2e_runtime
    _, answer = _ask(client, query)
    for phrase in required: assert phrase in answer
    for phrase in forbidden: assert phrase not in answer


def test_dao_on_lua_pesticide_query_has_no_broken_half_parenthesis_or_grain_prose(_e2e_runtime) -> None:
    client, _ = _e2e_runtime
    data, answer = _ask(client, "B\u1ec7nh \u0111\u1ea1o \u00f4n tr\u00ean c\u00e2y l\u00faa ph\u00f2ng tr\u1eeb b\u1eb1ng thu\u1ed1c ho\u1eb7c ho\u1ea1t ch\u1ea5t n\u00e0o?")
    for para in data.get("summary_paragraphs") or []:
        text = para.get("text", "") if isinstance(para, dict) else str(para)
        assert text.count("(") == text.count(")")
    assert "\u0111\u1eb7c t\u00ednh g\u1ea1o" not in answer and "c\u01a1m m\u1ec1m" not in answer


def test_synthesized_graph_answers_preserved_under_use_local_ai_true(_e2e_runtime) -> None:
    _, embed = _e2e_runtime
    class Corruptor:
        def status(self):
            return {"enabled": True, "available": True, "model_name": "mock-corruptor", "fallback_reason": None}
        def generate(self, *args, **kwargs):
            return ("BAD REWRITE", "ok", 1.0)
    idx = LocalGraphRAGIndex(INDEX_DIR)
    engine = WikiCropGraphRAG(local_index=idx, embed_query_fn=embed, transport=OfflineEvidenceSynthesizer(embed_fn=embed), min_cosine=0.80)
    client = TestClient(create_app(engine=engine, explorer=Neo4jExplorer(None, "neo4j"), local_ai_backend=Corruptor()))
    _, cam = _ask(client, "Nh\u1eefng gi\u1ed1ng n\u00e0o l\u00e0m g\u1ed1c gh\u00e9p cho Cam S\u00e0nh v\u00e0 g\u1ed1c gh\u00e9p n\u00e0o li\u00ean quan \u0111\u1ebfn kh\u1ea3 n\u0103ng ch\u1ed1ng b\u1ec7nh greening?", True)
    assert "bad rewrite" not in cam
    assert all(x in cam for x in ("volkameriana", "cam ba l\u00e1", "cam ch\u00f9m", "greening"))
    _, peanut = _ask(client, "L\u1ea1c L27 v\u00e0 L29 c\u00f3 chung ngu\u1ed3n g\u1ed1c t\u1eeb gi\u1ed1ng n\u00e0o, gi\u1ed1ng g\u1ed1c \u0111\u00f3 xu\u1ea5t ph\u00e1t t\u1eeb \u0111\u00e2u v\u00e0 do \u0111\u01a1n v\u1ecb n\u00e0o ch\u1ecdn t\u1ea1o?", True)
    assert "bad rewrite" not in peanut
    assert all(x in peanut for x in ("l\u1ea1c l18", "t\u1eadp \u0111o\u00e0n l\u1ea1c nh\u1eadp n\u1ed9i", "d\u00f2ng l\u1ea1c s\u1ed1 7", "vi\u1ec7t nam", "trung t\u00e2m nghi\u00ean c\u1ee9u v\u00e0 ph\u00e1t tri\u1ec3n \u0111\u1eadu \u0111\u1ed7"))
