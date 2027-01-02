"""Contract & behavioral RED tests for v7.1.2 Phase 6: deep-links, Explore, UI & Ops (REQ-07)."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest
from fastapi.testclient import TestClient

from wikicrop_kg.web.app import _attach_wiki_links, create_app
from wikicrop_kg.web.neo4j_explorer import Neo4jExplorer, build_wikicrop_url

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
APP_JS_PATH = WORKSPACE_ROOT / "src" / "wikicrop_kg" / "web" / "static" / "app.js"
STYLES_CSS_PATH = WORKSPACE_ROOT / "src" / "wikicrop_kg" / "web" / "static" / "styles.css"
CONFIG_PY_PATH = WORKSPACE_ROOT / "src" / "wikicrop_kg" / "config.py"
EXPLORER_PY_PATH = WORKSPACE_ROOT / "src" / "wikicrop_kg" / "web" / "neo4j_explorer.py"
DEPLOY_SERVICE_PATH = WORKSPACE_ROOT / "deploy" / "wikicrop-web.service"
DEPLOY_START_PATH = WORKSPACE_ROOT / "deploy" / "start.sh"


class _FakeResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def data(self) -> list[dict[str, Any]]:
        return list(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _FakeSession:
    def __init__(self, handler: Any, recorded: list[tuple[str, dict[str, Any]]]) -> None:
        self._handler = handler
        self._recorded = recorded

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def run(self, query: str, **params: Any) -> _FakeResult:
        self._recorded.append((query, dict(params)))
        rows = self._handler(query, params)
        return _FakeResult(rows)


class _FakeDriver:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def session(self, database: str = "neo4j") -> _FakeSession:
        del database
        return _FakeSession(self._handler, self.calls)


def _node_harness_prefix() -> str:
    """Build a self-contained Node.js DOM + fetch + timer mock for app.js behavioral tests."""
    return r"""
const fs = require('fs');
const vm = require('vm');
const appCode = fs.readFileSync(process.env.WIKICROP_APP_JS, 'utf8');

function createHarness(fetchImpl) {
  const byId = new Map();
  const winListeners = new Map();
  const bodyListeners = new Map();
  const timeouts = new Map();
  const intervals = new Map();
  const clearedTimeouts = [];
  const clearedIntervals = [];
  let nextTimerId = 1;

  function makeClassList(initial = []) {
    const set = new Set(initial);
    return {
      add(...cls) { cls.forEach((c) => set.add(c)); },
      remove(...cls) { cls.forEach((c) => set.delete(c)); },
      toggle(c, force) {
        if (force === undefined) {
          if (set.has(c)) { set.delete(c); return false; }
          set.add(c); return true;
        }
        if (force) set.add(c); else set.delete(c);
        return Boolean(force);
      },
      contains(c) { return set.has(c); },
      toArray() { return Array.from(set); },
    };
  }

  function makeEl(id = '', opts = {}) {
    const listeners = new Map();
    const el = {
      id,
      value: opts.value || '',
      checked: Boolean(opts.checked),
      disabled: Boolean(opts.disabled),
      innerHTML: opts.innerHTML || '',
      textContent: opts.textContent || '',
      title: '',
      style: {},
      dataset: Object.assign({}, opts.dataset || {}),
      classList: makeClassList(opts.classes || []),
      _listeners: listeners,
      addEventListener(type, fn) {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      dispatch(type, ev = {}) {
        const eventObj = Object.assign({
          type,
          target: el,
          preventDefault() {},
          stopPropagation() {},
        }, ev);
        for (const fn of listeners.get(type) || []) fn(eventObj);
      },
      requestSubmit() {
        el.dispatch('submit', { target: el });
      },
      closest(sel) {
        if (sel.startsWith('#') && el.id === sel.slice(1)) return el;
        if (sel.startsWith('.') && el.classList.contains(sel.slice(1))) return el;
        const m = sel.match(/^\[([^=\]]+)="([^"]*)"\]$/);
        if (m && el.getAttribute(m[1]) === m[2]) return el;
        if (sel.startsWith('[') && sel.endsWith(']')) {
          const attr = sel.slice(1, -1);
          if (attr.startsWith('data-')) {
            const camel = attr.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
            if (el.dataset[camel] !== undefined) return el;
          }
        }
        return null;
      },
      getAttribute(name) {
        if (name.startsWith('data-')) {
          const camel = name.slice(5).replace(/-([a-z])/g, (_, c) => c.toUpperCase());
          return el.dataset[camel];
        }
        return el[name];
      },
      setAttribute(name, val) { el[name] = val; },
      querySelector(sel) {
        if (sel === '#qa-elapsed-val') return getOrCreate('qa-elapsed-val');
        if (sel === '#answer-blocks-live') {
          if (el.innerHTML.includes('id="answer-blocks-live"')) {
            return getOrCreate('answer-blocks-live');
          }
          return null;
        }
        if (sel.startsWith('.answer-block-slot[data-block-idx="')) {
          const idx = sel.match(/data-block-idx="(\d+)"/)[1];
          const slotId = '__slot_' + idx;
          if (!byId.has(slotId)) byId.set(slotId, makeEl(slotId));
          return byId.get(slotId);
        }
        return null;
      },
      querySelectorAll() { return []; },
      scrollIntoView() {},
    };
    return el;
  }

  function getOrCreate(id) {
    if (!byId.has(id)) byId.set(id, makeEl(id));
    return byId.get(id);
  }

  const bodyEl = makeEl('body');
  const documentMock = {
    body: Object.assign(bodyEl, {
      contains: () => true,
      addEventListener(type, fn) {
        if (!bodyListeners.has(type)) bodyListeners.set(type, []);
        bodyListeners.get(type).push(fn);
      },
    }),
    getElementById(id) { return getOrCreate(id); },
    querySelector(sel) {
      if (sel === '.subtab[data-subtab="graph"]') return getOrCreate('__subtab_graph');
      if (sel === '.subtab[data-subtab="facts"]') return getOrCreate('__subtab_facts');
      return null;
    },
    querySelectorAll() { return []; },
  };

  const storage = new Map();
  const windowMock = {
    addEventListener(type, fn) {
      if (!winListeners.has(type)) winListeners.set(type, []);
      winListeners.get(type).push(fn);
    },
    setTimeout(fn, ms) {
      const id = nextTimerId++;
      timeouts.set(id, { fn, ms });
      return id;
    },
    clearTimeout(id) {
      clearedTimeouts.push(id);
      timeouts.delete(id);
    },
    setInterval(fn, ms) {
      const id = nextTimerId++;
      intervals.set(id, { fn, ms });
      return id;
    },
    clearInterval(id) {
      clearedIntervals.push(id);
      intervals.delete(id);
    },
    requestAnimationFrame() { return 0; },
    cancelAnimationFrame() {},
    localStorage: {
      getItem: (k) => (storage.has(k) ? storage.get(k) : null),
      setItem: (k, v) => { storage.set(k, String(v)); },
    },
  };

  const ctx = {
    window: windowMock,
    document: documentMock,
    fetch: fetchImpl,
    console,
    Date,
    Math,
    JSON,
    Map,
    Set,
    Array,
    Object,
    String,
    Number,
    Boolean,
    RegExp,
    Error,
    SyntaxError,
    Promise,
    encodeURIComponent,
    decodeURIComponent,
    setTimeout: windowMock.setTimeout,
    clearTimeout: windowMock.clearTimeout,
    setInterval: windowMock.setInterval,
    clearInterval: windowMock.clearInterval,
  };
  ctx.globalThis = ctx;
  vm.runInNewContext(appCode, ctx);

  async function flushMicrotasks(n = 8) {
    for (let i = 0; i < n; i += 1) await Promise.resolve();
  }

  async function runNextTimeout() {
    const first = timeouts.entries().next();
    if (first.done) return false;
    const [id, item] = first.value;
    timeouts.delete(id);
    await item.fn();
    await flushMicrotasks();
    return true;
  }

  return {
    byId,
    getOrCreate,
    makeEl,
    timeouts,
    intervals,
    clearedTimeouts,
    clearedIntervals,
    flushMicrotasks,
    runNextTimeout,
  };
}
"""


def _run_node_script(script_body: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node.exe is not available in PATH for app.js behavioral tests")
    runner = (
        "(async () => {\n"
        f"{script_body}\n"
        "})().catch((e) => { console.error(e); process.exit(1); });\n"
    )
    full_script = f"{_node_harness_prefix()}\n{runner}"
    env = {**os.environ, "WIKICROP_APP_JS": str(APP_JS_PATH)}
    proc = subprocess.run(
        [node_bin, "-e", full_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
    return json.loads(lines[-1]) if lines else {}


# ---------------------------------------------------------------------------
# (1) MediaWiki deep-links
# ---------------------------------------------------------------------------


def test_build_wikicrop_url_uses_mediawiki_anchor_conventions() -> None:
    url = build_wikicrop_url(
        "Lúa ST25",
        section_path="Kỹ thuật > Đặc điểm & sinh trưởng",
        base_url="https://wikicrop.lab.io.vn/wikicrop/index.php",
    )
    assert "#" in url, f"Expected #anchor fragment in {url!r}"
    base_part, frag = url.split("#", 1)
    assert "L%C3%BAa_ST25" in base_part or "Lúa_ST25" in base_part
    assert " " not in frag, "MediaWiki anchor must convert spaces to '_'"
    assert "%20" not in frag and "%" not in frag, (
        f"MediaWiki anchor must encode UTF-8/special chars as '.XX' not '%XX', got #{frag}"
    )
    assert "_" in frag
    assert ".C4.90" in frag, f"Expected MediaWiki '.C4.90' for 'Đ' in #{frag}"
    assert ".E1.BA.B7" in frag, f"Expected MediaWiki '.E1.BA.B7' for 'ặ' in #{frag}"
    assert ".26" in frag, f"Expected MediaWiki '.26' for '&' in #{frag}"

    intro_url = build_wikicrop_url("Cây lúa", section_path="Giới thiệu")
    assert "#" not in intro_url
    assert build_wikicrop_url("Main Page") == ""


def test_attach_wiki_links_mota_allows_all_labels_and_includes_is_parent() -> None:
    target_labels = [
        "SauBenh",
        "SanPhamVatTu",
        "HoatChatDuongChat",
        "NhomCay",
        "PhanLoaiSinhHoc",
        "TacGiaDonVi",
        "DiaDanh",
    ]
    entities: list[dict[str, Any]] = [
        {"entity_key": f"{lbl.lower()}:item_{i}", "label": lbl, "ten": f"Thực thể {lbl}"}
        for i, lbl in enumerate(target_labels)
    ]
    entities.append({"entity_key": "giongcay:om5451", "label": "GiongCay", "ten": "OM5451"})

    called_keys: list[str] = []

    class _MockExplorer:
        def get_wiki_page_catalog(self) -> dict[str, Any]:
            return {"page_title_by_id": {}, "page_by_norm_title": {}, "dedicated_by_key": {}}

        def resolve_entity_describing_pages(
            self, entity_keys: list[str]
        ) -> dict[str, tuple[int | None, str]]:
            called_keys.extend(entity_keys)
            return {ek: (100 + idx, f"Trang chứa {ek}") for idx, ek in enumerate(entity_keys)}

    wiki_links = _attach_wiki_links(entities, excerpts=[], citations=[], explorer=_MockExplorer())

    eligible_labels = {"SauBenh", "SanPhamVatTu", "HoatChatDuongChat", "NhomCay", "GiongCay"}
    expected_keys = {e["entity_key"] for e in entities if e["label"] in eligible_labels}
    assert expected_keys == set(called_keys), (
        f"MO_TA_TRONG fallback mismatch: expected={expected_keys}, got={set(called_keys)}"
    )
    for ent in entities:
        if ent["label"] in eligible_labels:
            assert ent.get("wiki_url"), f"Expected wiki_url for {ent['label']} via MO_TA_TRONG fallback"
            assert ent.get("wiki_is_parent_page") is True
        else:
            assert not ent.get("wiki_url"), f"Unexpected MO_TA_TRONG wiki_url for excluded label {ent['label']}"

    link_keys = {lk.get("entity_key") for lk in wiki_links if lk.get("entity_key")}
    assert expected_keys.issubset(link_keys), (
        f"wiki_links dropped eligible is_parent=True entities: {expected_keys - link_keys}"
    )


def test_resolve_entity_describing_pages_does_not_truncate_beyond_80() -> None:
    keys = [f"giongcay:v_{i:03d}" for i in range(95)]

    def _handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del query
        return [
            {"entity_key": k, "page_id": 1000 + idx, "doc_title": f"Trang {k}"}
            for idx, k in enumerate(params.get("keys") or [])
        ]

    driver = _FakeDriver(_handler)
    exp = Neo4jExplorer(driver, "neo4j")
    res = exp.resolve_entity_describing_pages(keys)
    assert len(res) == 95, f"Expected all 95 keys resolved without [:80] truncation, got {len(res)}"
    assert set(res.keys()) == set(keys)


# ---------------------------------------------------------------------------
# (2) Neo4jExplorer Explore tab & safety filters
# ---------------------------------------------------------------------------


def test_get_nutrient_member_plants_keeps_giongcay_across_bao_gom() -> None:
    def _handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del params
        if "CUNG_CAP_DUONG_CHAT" in query:
            return [
                {
                    "plant_key": "giongcay:st25",
                    "plant_name": "Lúa ST25",
                    "plant_label": "GiongCay",
                    "nutrient_key": "hoatchat:kali",
                    "nutrient_name": "Kali",
                    "value_text": "",
                }
            ]
        return []

    driver = _FakeDriver(_handler)
    exp = Neo4jExplorer(driver, "neo4j")
    out = exp.get_nutrient_member_plants(
        ["hoatchat:kali"],
        nutrient_names=["Kali"],
        crop_keys=["caytrong:lua"],
    )
    assert out is not None
    assert any(
        p["plant_key"] == "giongcay:st25" and p["plant_label"] == "GiongCay"
        for p in out["plants"]
    )
    assert len(driver.calls) >= 2
    for cypher, _p in driver.calls:
        assert re.search(r"BAO_GOM\*1\.\.3", cypher), (
            f"Expected BAO_GOM*1..3 traversal for :GiongCay under crop_keys in Cypher:\n{cypher}"
        )


def test_get_season_member_plants_keeps_giongcay_across_bao_gom() -> None:
    def _handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del query, params
        return [
            {
                "plant_key": "giongcay:om5451",
                "plant_name": "OM5451",
                "plant_label": "GiongCay",
                "detail": "Vụ Đông Xuân đạt 7-8 tấn/ha",
                "unit_id": "u:12:0",
            }
        ]

    driver = _FakeDriver(_handler)
    exp = Neo4jExplorer(driver, "neo4j")
    out = exp.get_season_member_plants(["đông xuân"], crop_keys=["caytrong:lua"])
    assert out is not None
    assert any(p["plant_key"] == "giongcay:om5451" for p in out["plants"])
    cypher = driver.calls[0][0]
    assert re.search(r"BAO_GOM\*1\.\.3", cypher), (
        f"get_season_member_plants must traverse BAO_GOM*1..3 when crop_keys is passed:\n{cypher}"
    )


def test_get_concept_linked_entities_keeps_giongcay_and_applies_safety_filters() -> None:
    def _handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del params
        if "BuocCanhTac" in query:
            return []
        if "BAO_GOM*1..3" in query and "CO_TAI_NGUYEN_GEN" not in query:
            return [{"variety_key": "giongcay:st25", "key": "giongcay:st25", "plant_key": "giongcay:st25"}]
        return [
            {
                "concept_key": "giaidoan:de_nhanh",
                "concept_label": "GiaiDoanSinhTruong",
                "concept_name": "Đẻ nhánh",
                "rel_type": "CO_GIAI_DOAN",
                "linked_key": "giongcay:st25",
                "linked_name": "ST25",
                "linked_label": "GiongCay",
            }
        ]

    driver = _FakeDriver(_handler)
    exp = Neo4jExplorer(driver, "neo4j")
    out = exp.get_concept_linked_entities(["giaidoan:de_nhanh"], crop_keys=["caytrong:lua"])
    assert out is not None, "Expected :GiongCay linked to concept to survive crop_keys filter"
    assert any(le["linked_key"] == "giongcay:st25" for le in out["linked_entities"])

    all_cyphers = [q for q, _ in driver.calls]
    assert any(re.search(r"BAO_GOM\*1\.\.3", q) for q in all_cyphers), (
        f"get_concept_linked_entities must traverse BAO_GOM*1..3 with crop_keys:\n{all_cyphers}"
    )
    main_cypher = next(q for q in all_cyphers if "CO_TAI_NGUYEN_GEN" in q)
    assert "source_quarantined" in main_cypher and "inferred_page_context" in main_cypher, (
        "get_concept_linked_entities must apply _REL_SAFE_FILTER"
    )
    stage_queries = [q for q in all_cyphers if "BuocCanhTac" in q]
    assert stage_queries and all("source_quarantined" in q for q in stage_queries), (
        "stage_facts query on BuocCanhTac must filter source_quarantined = false"
    )


def test_get_wiki_page_catalog_and_builders_apply_quarantine_and_rel_filters() -> None:
    def _handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del params
        if "MATCH (doc:TaiLieuNguon)" in query:
            return [{"page_id": 10, "title": "Cây lúa"}]
        if "dedicated_page_id IS NOT NULL" in query:
            return [
                {
                    "entity_key": "caytrong:quarantined",
                    "ten": "Cây cách ly",
                    "page_id": 999,
                    "doc_title": None,
                }
            ]
        return []

    driver = _FakeDriver(_handler)
    exp = Neo4jExplorer(driver, "neo4j")
    cat = exp.get_wiki_page_catalog()
    assert "caytrong:quarantined" not in cat["dedicated_by_key"], (
        "Quarantined/missing TaiLieuNguon must NOT leak into dedicated_by_key"
    )
    ded_queries = [q for q, _ in driver.calls if "dedicated_page_id" in q]
    assert ded_queries and all("source_quarantined" in q for q in ded_queries)

    src = EXPLORER_PY_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    methods: dict[str, str] = {}
    target_names = {
        "resolve_entity_describing_pages",
        "get_pest_transmission_info",
        "get_author_member_plants",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in target_names:
            methods[node.name] = ast.get_source_segment(src, node) or ""

    mota_src = methods["resolve_entity_describing_pages"]
    assert "source_quarantined" in mota_src
    assert "inferred_page_context" in mota_src or "_rel_safe_filter" in mota_src

    tx_src = methods["get_pest_transmission_info"]
    assert "source_quarantined" in tx_src
    assert "_rel_safe_filter" in tx_src or "_REL_SAFE_FILTER" in tx_src

    auth_src = methods["get_author_member_plants"]
    assert auth_src.count("source_quarantined") >= 2


# ---------------------------------------------------------------------------
# (3) app.js static & behavioral contracts
# ---------------------------------------------------------------------------


def test_app_js_error_status_stops_polling_and_clears_skeletons() -> None:
    src = APP_JS_PATH.read_text(encoding="utf-8")
    err_m = re.search(r"""snap\.status\s*===\s*['"]error['"]""", src)
    reset_idx = src.find("transientErrors = 0;")
    assert err_m is not None
    assert reset_idx == -1 or err_m.start() < reset_idx, (
        "snap.status === 'error' must be handled before resetting transientErrors = 0"
    )

    out = _run_node_script(
        """
        let statusCalls = 0;
        const okJson = (obj) => ({
          ok: true, status: 200,
          headers: { get: () => 'application/json' },
          text: async () => JSON.stringify(obj),
          json: async () => obj,
        });
        const h = createHarness(async (url) => {
          if (url === '/api/health') return okJson({ neo4j_connected: true, stats: {} });
          if (url === '/api/suggestions') return okJson({ suggestions: [] });
          if (url === '/api/ask/start') return okJson({ job_id: 'j_err', steps: [] });
          if (url.startsWith('/api/ask/status/')) {
            statusCalls += 1;
            return okJson({ status: 'error', error: 'Upstream Neo4j timeout' });
          }
          throw new Error('Unexpected fetch ' + url);
        });
        await h.flushMicrotasks();
        const askForm = h.getOrCreate('ask-form');
        h.getOrCreate('query-input').value = 'Lúa ST25';
        askForm.requestSubmit();
        await h.flushMicrotasks();
        await h.runNextTimeout();
        await h.runNextTimeout();
        const qaResults = h.getOrCreate('qa-results');
        const qaStatus = h.getOrCreate('qa-status');
        const ansHtml = h.getOrCreate('answer-body').innerHTML;
        console.log(JSON.stringify({
          statusCalls,
          pendingTimeouts: h.timeouts.size,
          resultsHidden: qaResults.classList.contains('hidden'),
          hasSkeleton: /skeleton-line|block-skeleton|graph-skeleton/.test(ansHtml),
          statusErrorClass: qaStatus.classList.contains('is-error'),
          statusText: qaStatus.textContent,
        }));
        """
    )
    assert out["statusCalls"] == 1, (
        f"Polling must stop immediately on status==='error', got {out['statusCalls']}"
    )
    assert out["pendingTimeouts"] == 0
    assert out["statusErrorClass"] is True
    assert out["resultsHidden"] or not out["hasSkeleton"]


def test_app_js_cancel_and_post_partial_error_clear_skeletons() -> None:
    out = _run_node_script(
        """
        let pollStep = 0;
        const okJson = (obj) => ({
          ok: true, status: 200,
          headers: { get: () => 'application/json' },
          text: async () => JSON.stringify(obj),
          json: async () => obj,
        });
        const h = createHarness(async (url) => {
          if (url === '/api/health') return okJson({ neo4j_connected: true, stats: {} });
          if (url === '/api/suggestions') return okJson({ suggestions: [] });
          if (url === '/api/ask/start') return okJson({ job_id: 'j_part', steps: [] });
          if (url.startsWith('/api/ask/cancel/')) return okJson({ cancelled: true });
          if (url.startsWith('/api/ask/status/')) {
            pollStep += 1;
            if (pollStep === 1) {
              return okJson({
                status: 'running',
                partial_ready: true,
                partial: {
                  entities: [], source_excerpts: [], relationships: [],
                  facts: [], citations: [], key_specs: [],
                },
                blocks: [{ index: 0, status: 'polishing', text: '', locked: false }],
              });
            }
            return okJson({ status: 'error', error: 'SLM timeout' });
          }
          throw new Error('Unexpected fetch ' + url);
        });
        await h.flushMicrotasks();
        const skRe = /skeleton-line|block-skeleton|graph-skeleton/;
        h.getOrCreate('query-input').value = 'Hỏi lần 1';
        h.getOrCreate('ask-form').requestSubmit();
        await h.flushMicrotasks();
        h.getOrCreate('qa-status').dispatch('click', { target: h.makeEl('qa-cancel-btn') });
        await h.flushMicrotasks();
        const cancelHasSk = (
          !h.getOrCreate('qa-results').classList.contains('hidden') &&
          skRe.test(h.getOrCreate('answer-body').innerHTML)
        );

        h.getOrCreate('query-input').value = 'Hỏi lần 2';
        h.getOrCreate('ask-form').requestSubmit();
        await h.flushMicrotasks();
        await h.runNextTimeout();
        await h.runNextTimeout();
        const errHasSk = (
          !h.getOrCreate('qa-results').classList.contains('hidden') &&
          skRe.test(h.getOrCreate('answer-body').innerHTML)
        );
        console.log(JSON.stringify({ cancelHasSk, errHasSk }));
        """
    )
    assert out["cancelHasSk"] is False, "Cancel must clear/hide shimmering skeleton state"
    assert out["errHasSk"] is False, "Error after partial must clear shimmering skeleton state"


def test_app_js_suggestion_chip_preserves_use_local_ai_and_cancels_active_job() -> None:
    out = _run_node_script(
        """
        const startPayloads = [];
        let resolveFirstStart = null;
        const okJson = (obj) => ({
          ok: true, status: 200,
          headers: { get: () => 'application/json' },
          text: async () => JSON.stringify(obj),
          json: async () => obj,
        });
        const h = createHarness(async (url, init) => {
          if (url === '/api/health') {
            return okJson({ neo4j_connected: true, local_ai: { available: true }, stats: {} });
          }
          if (url === '/api/suggestions') {
            return okJson({ suggestions: [{ label: 'S1', query: 'Câu gợi ý A' }] });
          }
          if (url === '/api/ask/start') {
            startPayloads.push(JSON.parse(init.body));
            if (startPayloads.length === 1) {
              return new Promise((res) => { resolveFirstStart = res; });
            }
            return okJson({ job_id: 'j_2', steps: [] });
          }
          if (url.startsWith('/api/ask/status/')) {
            return okJson({
              status: 'done',
              result: {
                answer: 'ok', summary_paragraphs: ['ok'],
                source_excerpts: [], entities: [], relationships: [], facts: [],
              },
            });
          }
          return okJson({});
        });
        await h.flushMicrotasks();
        const toggle = h.getOrCreate('use-ai-toggle');
        toggle.checked = true;
        toggle.disabled = false;
        h.getOrCreate('query-input').value = 'Câu đang chạy';
        h.getOrCreate('ask-form').requestSubmit();
        await h.flushMicrotasks();
        const intervalsBefore = h.intervals.size;

        const chip = h.makeEl('', {
          classes: ['suggestion-chip'],
          dataset: { query: 'Câu gợi ý A' },
        });
        h.getOrCreate('suggestions-list').dispatch('click', { target: chip });
        await h.flushMicrotasks();
        if (resolveFirstStart) resolveFirstStart(okJson({ job_id: 'j_1', steps: [] }));
        await h.flushMicrotasks();
        console.log(JSON.stringify({
          startPayloads,
          intervalsBefore,
          clearedIntervalsCount: h.clearedIntervals.length,
        }));
        """
    )
    assert out["intervalsBefore"] >= 1
    assert out["clearedIntervalsCount"] >= 1, (
        "Clicking .suggestion-chip must cancel active tick interval"
    )
    assert len(out["startPayloads"]) == 2
    assert out["startPayloads"][1]["query"] == "Câu gợi ý A"
    assert out["startPayloads"][1]["use_local_ai"] is True, (
        ".suggestion-chip must preserve user's useLocalAi toggle across in-flight cancellation"
    )


def test_app_js_graph_no_top16_forced_focus_and_distinct_legend_dots() -> None:
    src = APP_JS_PATH.read_text(encoding="utf-8")
    assert not re.search(r"hubs\.forEach\([\s\S]{0,250}h\.isFocus\s*=\s*true", src), (
        "Graph layout must NEVER force h.isFocus = true on top-16 degree leftNodes"
    )

    out = _run_node_script(
        """
        const okJson = (obj) => ({
          ok: true, status: 200,
          headers: { get: () => 'application/json' },
          text: async () => JSON.stringify(obj),
          json: async () => obj,
        });
        const edges = [];
        const ents = [{
          entity_key: 'caytrong:lua', ten: 'Lúa',
          exact_match: true, labels: ['CayTrong'],
        }];
        for (let i = 0; i < 22; i += 1) {
          const sk = i === 0 ? 'caytrong:lua' : 'caytrong:other_' + i;
          const sn = i === 0 ? 'Lúa' : 'Cây ' + i;
          if (i > 0) {
            ents.push({ entity_key: sk, ten: sn, exact_match: false, labels: ['CayTrong'] });
          }
          edges.push({
            src_key: sk, src_name: sn, src_labels: ['CayTrong'],
            rel_type: 'BI_HAI_BOI',
            dst_key: 'saubenh:p_' + i, dst_name: 'Sâu ' + i, dst_labels: ['SauBenh'],
          });
          edges.push({
            src_key: sk, src_name: sn, src_labels: ['CayTrong'],
            rel_type: 'THUOC_PHAN_LOAI',
            dst_key: 'taxon:t_' + i, dst_name: 'Họ ' + i, dst_labels: ['PhanLoaiSinhHoc'],
          });
        }
        const h = createHarness(async (url) => {
          if (url === '/api/health') return okJson({ neo4j_connected: true, stats: {} });
          if (url === '/api/suggestions') return okJson({ suggestions: [] });
          if (url === '/api/ask/start') return okJson({ job_id: 'j_g', steps: [] });
          if (url.startsWith('/api/ask/status/')) {
            return okJson({
              status: 'done',
              result: {
                answer: 'ok', summary_paragraphs: ['ok'],
                entities: ents,
                primary_entity_key: 'caytrong:lua',
                graph_mode: 'analytical_ranking',
                relationships: edges,
                source_excerpts: [], facts: [],
              },
            });
          }
          throw new Error('Unexpected ' + url);
        });
        await h.flushMicrotasks();
        h.getOrCreate('query-input').value = 'Phân tích';
        h.getOrCreate('ask-form').requestSubmit();
        await h.flushMicrotasks();
        await h.runNextTimeout();
        const canvasHtml = h.getOrCreate('qa-graph-canvas').innerHTML;
        const legendHtml = h.getOrCreate('qa-graph-legend').innerHTML;
        const focusRects = (canvasHtml.match(/fill="#0f6b58"/gi) || []).length;
        const dotMatches = Array.from(legendHtml.matchAll(/background:\\s*([^;"]+)/gi));
        const dotColors = dotMatches.map((m) => m[1].trim().toLowerCase());
        console.log(JSON.stringify({ focusRects, dotColors }));
        """
    )
    assert out["focusRects"] <= 1, (
        f"Only true focus_keys may use center/focus dark-green fill, got {out['focusRects']}"
    )
    assert len(out["dotColors"]) == len(set(out["dotColors"])) and len(out["dotColors"]) >= 2, (
        f"Legend dots for center and default categories must be distinct: {out['dotColors']}"
    )


def test_app_js_safe_json_and_paragraph_citations() -> None:
    src = APP_JS_PATH.read_text(encoding="utf-8")
    assert re.search(r"\bfunction\s+safeJson\b", src), "app.js must define safeJson wrapper"
    assert len(re.findall(r"\bsafeJson\s*\(", src)) >= 6, (
        "app.js fetch callers must route responses through safeJson(...)"
    )
    assert not re.search(r"\b(?:stRes|startRes)\.json\(", src), (
        "app.js polling/start fetch callers must use safeJson(...) instead of bare .json()"
    )
    assert "paragraph_citations" in src, "app.js must render citations using paragraph_citations"

    out = _run_node_script(
        """
        const okJson = (obj) => ({
          ok: true, status: 200,
          headers: { get: () => 'application/json' },
          text: async () => JSON.stringify(obj),
          json: async () => obj,
        });
        const h = createHarness(async (url) => {
          if (url === '/api/health') {
            return {
              ok: false, status: 502,
              headers: { get: () => 'text/html; charset=utf-8' },
              text: async () => '<html><body><h1>502 Bad Gateway</h1></body></html>',
              json: async () => { throw new SyntaxError('Unexpected token <'); },
            };
          }
          if (url === '/api/suggestions') return okJson({ suggestions: [] });
          if (url === '/api/ask/start') return okJson({ job_id: 'j_c', steps: [] });
          if (url.startsWith('/api/ask/status/')) {
            return okJson({
              status: 'done',
              result: {
                answer: 'Đoạn A. Đoạn B.',
                summary_paragraphs: ['Đoạn A về đạo ôn.', 'Đoạn B về năng suất.'],
                source_excerpts: [
                  { unit_id: 'u:100:0', page_title: 'Trang 100', quotes: ['q1'] },
                  { unit_id: 'u:200:0', page_title: 'Trang 200', quotes: ['q2'] },
                ],
                citations: [{ source_id: 'u:100:0' }, { source_id: 'u:200:0' }],
                paragraph_citations: [['u:200:0'], ['u:100:0']],
                entities: [], relationships: [], facts: [],
              },
            });
          }
          throw new Error('Unexpected ' + url);
        });
        await h.flushMicrotasks();
        const healthDegraded = h.getOrCreate('health-pill').classList.contains('is-degraded');
        const healthText = h.getOrCreate('health-text').textContent;
        h.getOrCreate('query-input').value = 'Hỏi trích dẫn';
        h.getOrCreate('ask-form').requestSubmit();
        await h.flushMicrotasks();
        await h.runNextTimeout();
        const ansHtml = h.getOrCreate('answer-body').innerHTML;
        const paras = ansHtml.match(/<p class="answer-para[^>]*>[\\s\\S]*?<\\/p>/g) || [];
        console.log(JSON.stringify({ healthDegraded, healthText, paras }));
        """
    )
    assert out["healthDegraded"] is True
    assert "Unexpected token" not in out["healthText"]
    assert len(out["paras"]) == 2
    assert 'data-unit-id="u:200:0"' in out["paras"][0], (
        f"Paragraph 0 must cite u:200:0: {out['paras'][0]}"
    )
    assert 'data-unit-id="u:100:0"' in out["paras"][1], (
        f"Paragraph 1 must cite u:100:0: {out['paras'][1]}"
    )


# ---------------------------------------------------------------------------
# (4) styles.css separation
# ---------------------------------------------------------------------------


def _extract_css_rule(css: str, selector: str) -> str:
    m = re.search(rf"{re.escape(selector)}\s*\{{([^}}]*)\}}", css)
    return m.group(1) if m else ""


def _max_right_clearance_px(rule_body: str) -> float:
    best = 0.0
    for prop in ("padding-right", "margin-right"):
        m = re.search(rf"{prop}\s*:\s*([0-9.]+)px", rule_body)
        if m:
            best = max(best, float(m.group(1)))
    for prop in ("padding", "margin"):
        m = re.search(rf"{prop}\s*:\s*([^\n;]+)", rule_body)
        if m:
            parts = [float(x) for x in re.findall(r"([0-9.]+)px", m.group(1))]
            if len(parts) >= 2:
                best = max(best, parts[1])
    return best


def test_styles_css_separates_graph_controls_from_search_and_deselect() -> None:
    css = STYLES_CSS_PATH.read_text(encoding="utf-8")
    controls_rule = _extract_css_rule(css, ".graph-controls")
    search_rule = _extract_css_rule(css, ".graph-search-bar")
    sel_rule = _extract_css_rule(css, ".graph-selection-bar")
    assert controls_rule, "Expected .graph-controls rule in styles.css"

    is_abs_top_right = (
        bool(re.search(r"position\s*:\s*absolute", controls_rule))
        and bool(re.search(r"top\s*:", controls_rule))
        and not bool(re.search(r"bottom\s*:", controls_rule))
    )
    if is_abs_top_right:
        assert _max_right_clearance_px(search_rule) >= 44.0, (
            ".graph-search-bar must reserve right clearance away from .graph-controls"
        )
        assert _max_right_clearance_px(sel_rule) >= 44.0, (
            ".graph-selection-bar must reserve right clearance away from .graph-controls"
        )


# ---------------------------------------------------------------------------
# (5) Neo4j driver AuraDB keep-alive / liveness / max_connection_lifetime
# ---------------------------------------------------------------------------


def test_neo4j_driver_configures_auradb_keepalive_liveness_and_lifetime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import wikicrop_kg.graph.neo4j_loader as nl
    import wikicrop_kg.graph.neo4j_loader_v60 as nlv60

    captured: list[dict[str, Any]] = []

    def _fake_driver(uri: str, **kwargs: Any) -> SimpleNamespace:
        captured.append({"uri": uri, **kwargs})
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(nl.GraphDatabase, "driver", _fake_driver)
    loader = nl.Neo4jV51Loader(
        uri="neo4j+s://aura.example.io",
        user="neo4j",
        password="secret",
        database="neo4j",
    )
    loader.close()
    assert len(captured) == 1
    call = captured[0]
    assert call.get("keep_alive") is True
    assert isinstance(call.get("liveness_check_timeout"), (int, float))
    assert call["liveness_check_timeout"] > 0
    assert isinstance(call.get("max_connection_lifetime"), (int, float))
    assert call["max_connection_lifetime"] > 0

    v60_src = Path(nlv60.__file__).read_text(encoding="utf-8")
    assert "liveness_check_timeout" in v60_src
    assert "keep_alive=True" in v60_src
    assert "max_connection_lifetime" in v60_src


# ---------------------------------------------------------------------------
# (6) /api/health degraded non-200 when Neo4j ping fails
# ---------------------------------------------------------------------------


def test_api_health_returns_non_200_degraded_when_neo4j_ping_fails() -> None:
    dummy_engine = SimpleNamespace(transport=SimpleNamespace(model_name="det"), _backend_name="e5")
    dummy_ai = SimpleNamespace(status=lambda: {"enabled": False, "available": False})

    app_none = create_app(
        engine=dummy_engine,
        explorer=Neo4jExplorer(None),
        local_ai_backend=dummy_ai,
    )
    r_none = TestClient(app_none).get("/api/health")
    assert r_none.status_code != 200 and r_none.status_code >= 500
    assert r_none.json()["status"] == "degraded"
    assert r_none.json()["neo4j_connected"] is False

    def _fail_handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del query, params
        raise OSError("AuraDB ping failed")

    app_err = create_app(
        engine=dummy_engine,
        explorer=Neo4jExplorer(_FakeDriver(_fail_handler)),
        local_ai_backend=dummy_ai,
    )
    r_err = TestClient(app_err).get("/api/health")
    assert r_err.status_code != 200 and r_err.status_code >= 500
    body_err = r_err.json()
    assert body_err["status"] == "degraded"
    assert body_err["neo4j_connected"] is False
    assert "AuraDB ping failed" in str(body_err.get("error") or "")

    def _ok_handler(query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        del params
        if "RETURN 1" in query:
            return [{"ok": 1}]
        return [{}]

    app_ok = create_app(
        engine=dummy_engine,
        explorer=Neo4jExplorer(_FakeDriver(_ok_handler)),
        local_ai_backend=dummy_ai,
    )
    r_ok = TestClient(app_ok).get("/api/health")
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "ok"


# ---------------------------------------------------------------------------
# (7) config.py defaults
# ---------------------------------------------------------------------------


def test_config_defaults_match_v60_manifest_and_forbid_hardcoded_secrets_or_admin_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    src = CONFIG_PY_PATH.read_text(encoding="utf-8")
    assert not re.search(r"Users[\\/]+Admin", src, re.IGNORECASE), (
        "config.py must not hardcode C:\\Users\\Admin paths"
    )
    assert "wikicrop_local_dev" not in src, "config.py must not contain hardcoded fallback password"

    for k in list(os.environ):
        if k.startswith(("WIKICROP_", "NEO4J_")):
            monkeypatch.delenv(k, raising=False)
    orig_is_file = Path.is_file
    monkeypatch.setattr(
        Path,
        "is_file",
        lambda self: False if self.name == ".env" else orig_is_file(self),
    )

    spec = importlib.util.spec_from_file_location("_wikicrop_cfg_isolated_test", CONFIG_PY_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_wikicrop_cfg_isolated_test"] = mod
    try:
        spec.loader.exec_module(mod)
        s = mod.Settings()
    finally:
        sys.modules.pop("_wikicrop_cfg_isolated_test", None)

    assert s.embedding_dim == 384
    assert s.embedding_model == "intfloat/multilingual-e5-small"
    assert s.neo4j_password == ""
    assert "users" not in s.agy_executable.lower() or "admin" not in s.agy_executable.lower()


# ---------------------------------------------------------------------------
# (8) deploy/wikicrop-web.service & deploy/start.sh
# ---------------------------------------------------------------------------


def test_deploy_systemd_service_and_start_sh_hardening() -> None:
    assert DEPLOY_SERVICE_PATH.is_file(), "deploy/wikicrop-web.service must exist"
    svc = DEPLOY_SERVICE_PATH.read_text(encoding="utf-8")
    assert "[Unit]" in svc and "[Service]" in svc and "[Install]" in svc
    assert re.search(r"(?m)^\s*Restart\s*=\s*always\s*$", svc), (
        "deploy/wikicrop-web.service must set Restart=always"
    )
    assert re.search(r"(?m)^\s*ExecStart\s*=", svc)

    assert DEPLOY_START_PATH.is_file()
    start_sh = DEPLOY_START_PATH.read_text(encoding="utf-8")
    assert "systemctl" in start_sh, "deploy/start.sh must prefer systemd when available"
    assert "WIKICROP_START_MODE" in start_sh or "PID" in start_sh or "pid" in start_sh.lower(), (
        "deploy/start.sh must manage fallback process lifecycle safely via PID tracking"
    )
