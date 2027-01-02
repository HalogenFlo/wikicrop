"""Wave 5 TDD behavioral tests for KG pipeline, UI graph/panel logic, and deploy scripts."""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = REPO_ROOT / "deploy"
APP_JS_PATH = REPO_ROOT / "src" / "wikicrop_kg" / "web" / "static" / "app.js"


def _model_field_names(cls: Any) -> set[str]:
    """Return field names for a Pydantic v2/v1 model or dataclass."""
    if hasattr(cls, "model_fields"):
        return set(cls.model_fields.keys())
    if hasattr(cls, "__fields__"):
        return set(cls.__fields__.keys())
    if dataclasses.is_dataclass(cls):
        return {f.name for f in dataclasses.fields(cls)}
    return set(inspect.signature(cls).parameters.keys())


def _pick_field(available: set[str], candidates: tuple[str, ...]) -> str | None:
    for cand in candidates:
        if cand in available:
            return cand
    return None


def _build_by_candidates(cls: Any, mapping: list[tuple[tuple[str, ...], Any]]) -> Any:
    """Instantiate model/dataclass using first matching field alias for each value."""
    fields = _model_field_names(cls)
    kwargs: dict[str, Any] = {}
    for candidates, value in mapping:
        name = _pick_field(fields, candidates)
        if name is not None and name not in kwargs:
            kwargs[name] = value
    return cls(**kwargs)


class _BlockShim(dict):
    """Dual dict/attribute view for passing a text block into schema validators."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


# ---------------------------------------------------------------------------
# (a) wikitext_cleaner OCR leaf-angle normalization
# ---------------------------------------------------------------------------
def test_wikitext_cleaner_ocr_leaf_angle_normalization() -> None:
    """Normalize OCR trailing-zero degree typos in leaf-angle context without altering doses/lengths."""
    from wikicrop_kg.ingest.wikitext_cleaner import clean_wikitext_fragment

    leaf_text = "Góc lá: > 600; 30 – 590; lá đòng lệch góc 300 so với thân."
    cleaned = clean_wikitext_fragment(leaf_text)
    assert "> 60°" in cleaned
    assert "30 – 59°" in cleaned
    assert "lệch góc 30°" in cleaned

    untouched_text = "Bón 300 kg/ha phân lân và lượng mưa 300 mm."
    cleaned_untouched = clean_wikitext_fragment(untouched_text)
    assert "300 kg/ha" in cleaned_untouched
    assert "300 mm" in cleaned_untouched


# ---------------------------------------------------------------------------
# (b) schemas_v60 occurrence_index=0 preservation & HO_TRO_CHAN_GIO direction
# ---------------------------------------------------------------------------
def test_schemas_v60_occurrence_index_zero_and_ho_tro_chan_gio_direction() -> None:
    """Preserve occurrence_index=0 on EvidenceRef and flag reversed HO_TRO_CHAN_GIO edges."""
    from wikicrop_kg.extract.schemas import EvidenceRef
    from wikicrop_kg.extract.schemas_v60 import (
        BlockExtractionV60,
        ExtractedDirectRelationV60,
        ExtractedEntityV60,
        ExtractedTraitObservationV60,
        ValidationIssueV60,
        validate_block_extraction_v60,
    )

    quote = "Bạch đàn được trồng làm cây chắn gió bảo vệ cho vườn Chôm chôm."
    ev = EvidenceRef(chunk_id="u:1:0", quote=quote, occurrence_index=0)
    assert ev.occurrence_index == 0
    assert ev.model_dump()["occurrence_index"] == 0

    ent_crop = ExtractedEntityV60(
        local_id="e1",
        sub_label="CayTrong",
        ten="Chôm chôm",
        evidence=[ev],
    )
    ent_windbreak = ExtractedEntityV60(
        local_id="e2",
        sub_label="CayTrong",
        ten="Bạch đàn",
        evidence=[ev],
    )
    trait_obs = ExtractedTraitObservationV60(
        local_id="o1",
        subject_local_id="e1",
        attribute_canonical="Vai trò",
        raw_value="Cây ăn quả cần che chắn gió",
        evidence=[ev],
    )
    reversed_rel = ExtractedDirectRelationV60(
        local_id="r1",
        source_local_id="e1",
        rel_type="HO_TRO_CHAN_GIO",
        target_local_id="e2",
        evidence=[ev],
    )
    extraction = BlockExtractionV60(
        block_id="u:1:0",
        page_id=1,
        entities=[ent_crop, ent_windbreak],
        trait_observations=[trait_obs],
        direct_relations=[reversed_rel],
    )
    block = {
        "block_id": "u:1:0",
        "page_id": 1,
        "page_title": "Chôm chôm",
        "text_units": [{"unit_id": "u:1:0", "clean_text": quote}],
    }

    issues = validate_block_extraction_v60(extraction, block)
    issue_codes = {
        str(getattr(iss, "code", None) or (iss.get("code") if isinstance(iss, dict) else iss))
        for iss in (issues or [])
    }
    assert all(
        not isinstance(iss, ValidationIssueV60) or "OCCURRENCE" not in str(getattr(iss, "code", "")).upper()
        for iss in (issues or [])
    )
    assert any("REVERSED_EDGE_DIRECTION" in code for code in issue_codes)


# ---------------------------------------------------------------------------
# (c) ai_canonicalizer P2O5 / K2O nutrient merge barrier
# ---------------------------------------------------------------------------
def test_ai_canonicalizer_blocks_p2o5_k2o_merge() -> None:
    """Prevent ConceptCluster from merging contradictory nutrients P2O5 (lân) and K2O (kali)."""
    from wikicrop_kg.canonicalize.ai_canonicalizer import (
        ConceptCluster,
        _enforce_concept_merge_barriers,
    )

    cluster = ConceptCluster(
        ten_chuan="P2O5",
        member_names=["P2O5", "lân", "K2O", "kali"],
    )

    result = _enforce_concept_merge_barriers("HoatChatDuongChat", [cluster])
    serialized = repr(result)
    assert "AI_MERGE_BLOCKED_NUTRIENT_CONFLICT" in serialized


# ---------------------------------------------------------------------------
# (d) curation_rules defensive copy / cache isolation
# ---------------------------------------------------------------------------
def test_curation_rules_returned_dicts_safe_to_mutate() -> None:
    """Mutating dicts returned by load_curation_v56/v57 must not pollute cached reads."""
    from wikicrop_kg.canonicalize.curation_rules import load_curation_v56, load_curation_v57

    for loader in (load_curation_v56, load_curation_v57):
        first = loader()
        assert isinstance(first, dict)
        first["__wave5_sentinel__"] = {"mutated": True}
        for val in first.values():
            if isinstance(val, dict):
                val["__nested_sentinel__"] = 123
                break
            if isinstance(val, list):
                val.append("__list_sentinel__")
                break

        second = loader()
        assert "__wave5_sentinel__" not in second
        for val in second.values():
            if isinstance(val, dict):
                assert "__nested_sentinel__" not in val
            elif isinstance(val, list):
                assert "__list_sentinel__" not in val


# ---------------------------------------------------------------------------
# (e) neo4j_loader_v60 default reset=False
# ---------------------------------------------------------------------------
def test_neo4j_loader_v60_default_reset_is_false() -> None:
    """Ensure load_v60_index_to_neo4j defaults reset to False to prevent accidental wipes."""
    from wikicrop_kg.graph.neo4j_loader_v60 import load_v60_index_to_neo4j

    sig = inspect.signature(load_v60_index_to_neo4j)
    assert "reset" in sig.parameters
    assert sig.parameters["reset"].default is False


# ---------------------------------------------------------------------------
# (f) cdc_sync does NOT save state when Neo4j session raises RuntimeError
# ---------------------------------------------------------------------------
def test_cdc_sync_does_not_save_state_on_neo4j_error(tmp_path: Path) -> None:
    """Verify CDC state file remains untouched when Neo4j session raises RuntimeError."""
    from wikicrop_kg.graph.cdc_sync import apply_cdc_sync_v60
    from wikicrop_kg.graph.neo4j_loader_v60 import load_v60_index_to_neo4j

    index_dir = tmp_path / "index_v60"
    index_dir.mkdir()
    (index_dir / "manifest.json").write_text(
        json.dumps({"schema_version": "v6.0", "run_id": "test-wave5"}),
        encoding="utf-8",
    )
    for fname in (
        "facts.jsonl",
        "text_units.jsonl",
        "relationships.jsonl",
        "communities.jsonl",
        "pages.jsonl",
    ):
        (index_dir / fname).write_text("", encoding="utf-8")
    (index_dir / "entities.jsonl").write_text(
        json.dumps({"entity_key": "caytrong:lua", "ten": "Lúa", "label": "CayTrong"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    state_path = tmp_path / "cdc_state.json"
    sentinel_state = json.dumps({"last_run_id": "prev-good-run", "hashes": {"u:1": "abc"}})
    state_path.write_text(sentinel_state, encoding="utf-8")

    class _FailingSession:
        def __enter__(self) -> Any:
            return self

        def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
            return False

        def run(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated Neo4j session failure")

        def execute_write(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated Neo4j write failure")

        def begin_transaction(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Simulated Neo4j transaction failure")

    class _FailingDriver:
        def session(self, **_kwargs: Any) -> _FailingSession:
            return _FailingSession()

        def verify_connectivity(self) -> None:
            return None

        def close(self) -> None:
            return None

    sig = inspect.signature(load_v60_index_to_neo4j)
    call_kwargs: dict[str, Any] = {
        "cdc_state_path": state_path,
        "driver": _FailingDriver(),
    }
    first_param = next(iter(sig.parameters.keys()))
    if first_param not in call_kwargs:
        call_kwargs[first_param] = index_dir
    if "reset" in sig.parameters:
        call_kwargs["reset"] = False

    with pytest.raises(RuntimeError):
        load_v60_index_to_neo4j(**call_kwargs)

    assert state_path.read_text(encoding="utf-8") == sentinel_state
    assert callable(apply_cdc_sync_v60)


# ---------------------------------------------------------------------------
# (g) deploy/*.sh LF byte invariant & balanced shell syntax
# ---------------------------------------------------------------------------
def _strip_heredocs_and_comments(text: str) -> list[str]:
    """Return shell lines with heredoc bodies removed for quote/keyword scanning."""
    lines = text.splitlines()
    out: list[str] = []
    heredoc_delim: str | None = None
    heredoc_re = re.compile(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?")
    for line in lines:
        if heredoc_delim is not None:
            if line.strip() == heredoc_delim:
                heredoc_delim = None
            continue
        m = heredoc_re.search(line)
        if m:
            heredoc_delim = m.group(1)
        out.append(line)
    assert heredoc_delim is None, f"Unclosed heredoc delimiter: {heredoc_delim}"
    return out


def _scan_shell_structure(text: str) -> tuple[str | None, int, int]:
    """Check quote balance, if/fi depth, and case/esac depth across shell lines."""
    shell_lines = _strip_heredocs_and_comments(text)
    quote: str | None = None
    if_depth = 0
    case_depth = 0
    cmd_subst_depth = 0

    for lineno, line in enumerate(shell_lines, start=1):
        i = 0
        n = len(line)
        tokens: list[str] = []
        buf: list[str] = []
        at_token_start = True

        def _flush(cur_tokens: list[str] = tokens, cur_buf: list[str] = buf) -> None:
            nonlocal at_token_start
            if cur_buf:
                cur_tokens.append("".join(cur_buf))
                cur_buf.clear()
            at_token_start = True

        while i < n:
            ch = line[i]
            if quote is None:
                if ch == "#" and at_token_start:
                    break
                if ch == "\\" and i + 1 < n:
                    buf.append(ch)
                    buf.append(line[i + 1])
                    at_token_start = False
                    i += 2
                    continue
                if ch in ("'", '"'):
                    quote = ch
                    buf.append(ch)
                    at_token_start = False
                    i += 1
                    continue
                if ch == "$" and i + 1 < n and line[i + 1] == "(":
                    cmd_subst_depth += 1
                    _flush()
                    i += 2
                    continue
                if ch == ")" and cmd_subst_depth > 0:
                    cmd_subst_depth -= 1
                    _flush()
                    i += 1
                    continue
                if ch.isspace() or ch in (";", "&", "|"):
                    _flush()
                    i += 1
                    continue
                buf.append(ch)
                at_token_start = False
                i += 1
            elif quote == "'":
                buf.append(ch)
                if ch == "'":
                    quote = None
                i += 1
            else:
                if ch == "\\" and i + 1 < n:
                    buf.append(ch)
                    buf.append(line[i + 1])
                    i += 2
                    continue
                buf.append(ch)
                if ch == '"':
                    quote = None
                i += 1
        _flush()

        for tok in tokens:
            if tok == "if":
                if_depth += 1
            elif tok == "fi":
                if_depth -= 1
                assert if_depth >= 0, f"Unexpected 'fi' at line {lineno}"
            elif tok == "case":
                case_depth += 1
            elif tok == "esac":
                case_depth -= 1
                assert case_depth >= 0, f"Unexpected 'esac' at line {lineno}"

    return quote, if_depth, case_depth


def test_deploy_scripts_lf_and_balanced_shell_syntax() -> None:
    """Verify deploy/*.sh and *.service use strict LF bytes and balanced shell syntax."""
    sh_files = sorted(DEPLOY_DIR.glob("*.sh"))
    svc_files = sorted(DEPLOY_DIR.glob("*.service"))
    assert sh_files, "Expected deploy/*.sh scripts to exist"
    assert svc_files, "Expected deploy/*.service unit files to exist"

    for path in [*sh_files, *svc_files]:
        raw = path.read_bytes()
        assert b"\r\n" not in raw, f"CRLF detected in {path.name}"
        assert b"\r" not in raw, f"CR byte detected in {path.name}"
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {path.name}"

    for sh_path in sh_files:
        content = sh_path.read_text(encoding="utf-8")
        first_line = content.splitlines()[0]
        assert first_line == "#!/usr/bin/env bash", f"Bad shebang in {sh_path.name}: {first_line}"
        assert "set -euo pipefail" in content.splitlines()[:5], f"Missing strict mode in {sh_path.name}"
        unclosed_quote, if_depth, case_depth = _scan_shell_structure(content)
        assert unclosed_quote is None, f"Unclosed quote {unclosed_quote} in {sh_path.name}"
        assert if_depth == 0, f"Unbalanced if/fi (depth={if_depth}) in {sh_path.name}"
        assert case_depth == 0, f"Unbalanced case/esac (depth={case_depth}) in {sh_path.name}"


# ---------------------------------------------------------------------------
# (h) app.js behavioral contract via Node.js
# ---------------------------------------------------------------------------
def test_app_js_node_categories_and_panel_refresh_via_node() -> None:
    """Execute app.js in Node.js to verify nodeCategoryFor and renderSharedPanels behavior."""
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("Node.js is not available in PATH")

    assert APP_JS_PATH.is_file(), f"Missing {APP_JS_PATH}"
    harness = r"""
const fs = require("fs");
const vm = require("vm");

const appPath = process.argv[1];
let code = fs.readFileSync(appPath, "utf8");
const marker = "  loadHealth();";
const hookSnippet = `
  globalThis.__wikicropTestHooks = {
    nodeCategoryFor,
    renderSharedPanels,
    renderFinalAnswer,
  };
`;
if (!code.includes(marker)) {
  throw new Error("Unable to locate hook anchor in app.js");
}
code = code.replace(marker, `${hookSnippet}\n${marker}`);

function makeEl(id = "") {
  const classes = new Set();
  const children = new Map();
  return {
    id,
    textContent: "",
    innerHTML: "",
    value: "",
    checked: false,
    disabled: false,
    title: "",
    style: {},
    dataset: {},
    classList: {
      add: (...xs) => xs.forEach((x) => classes.add(x)),
      remove: (...xs) => xs.forEach((x) => classes.delete(x)),
      toggle: (x, force) => {
        if (force === undefined) {
          if (classes.has(x)) classes.delete(x);
          else classes.add(x);
        } else if (force) {
          classes.add(x);
        } else {
          classes.delete(x);
        }
      },
      contains: (x) => classes.has(x),
    },
    addEventListener: () => {},
    querySelector: (sel) => {
      if (!children.has(sel)) children.set(sel, makeEl(sel));
      return children.get(sel);
    },
    querySelectorAll: () => [],
    closest: () => null,
    getBoundingClientRect: () => ({ width: 620, height: 410, left: 0, top: 0 }),
  };
}

const byId = new Map();
const getEl = (id) => {
  if (!byId.has(id)) byId.set(id, makeEl(id));
  return byId.get(id);
};

const selectorMap = new Map([
  ['.subtab[data-subtab="graph"]', makeEl("subtab-graph-btn")],
  ['.subtab[data-subtab="facts"]', makeEl("subtab-facts-btn")],
]);

const documentStub = {
  body: makeEl("body"),
  getElementById: getEl,
  querySelector: (sel) => selectorMap.get(sel) || null,
  querySelectorAll: () => [],
  addEventListener: () => {},
};

const windowStub = {
  addEventListener: () => {},
  setTimeout: () => 0,
  clearTimeout: () => {},
  setInterval: () => 0,
  clearInterval: () => {},
  requestAnimationFrame: () => 0,
  cancelAnimationFrame: () => {},
  localStorage: { getItem: () => null, setItem: () => {} },
};

const context = {
  window: windowStub,
  document: documentStub,
  fetch: async () => ({ ok: true, status: 200, text: async () => "{}", json: async () => ({}) }),
  console,
  Map,
  Set,
  Array,
  Object,
  Number,
  String,
  Boolean,
  Math,
  JSON,
  Date,
  RegExp,
  encodeURIComponent,
  decodeURIComponent,
};
context.globalThis = context;
vm.runInNewContext(code, context, { filename: appPath });

const hooks = context.__wikicropTestHooks;
if (!hooks || typeof hooks.nodeCategoryFor !== "function") {
  throw new Error("nodeCategoryFor hook missing");
}

const centerPlant = hooks.nodeCategoryFor(["GiongCay"], "giongcay:lua_st25", true);
const nonCenterPlant = hooks.nodeCategoryFor(["GiongCay"], "giongcay:lua_st25", false);
const groupCat = hooks.nodeCategoryFor([], "phannhomgiong:lua_thom", false);
const activeCat = hooks.nodeCategoryFor([], "hoatchatduongchat:imidacloprid", false);
const authorCat = hooks.nodeCategoryFor([], "tacgiadonvi:vien_lua_dbscl", false);

const phase1Data = {
  entities: [{ entity_key: "var:st25", ten: "ST25", exact_match: true }],
  facts: [{ fact_id: "f1", subject_name: "ST25", formatted: "ST25: Thời gian sinh trưởng 95 ngày" }],
  relationships: [],
  source_excerpts: [{ unit_id: "u:1", page_title: "ST25", full_text: "Đoạn ban đầu" }],
  wiki_links: [],
  summary_paragraphs: ["Đoạn 1"],
};

const finalDataSameEntityCount = {
  entities: [{ entity_key: "var:st25", ten: "ST25", exact_match: true }],
  facts: [
    { fact_id: "f1", subject_name: "ST25", formatted: "ST25: Thời gian sinh trưởng 95 ngày" },
    { fact_id: "f2", subject_name: "ST25", formatted: "ST25: Năng suất 6.5-7.5 tấn/ha" },
  ],
  relationships: [],
  source_excerpts: [
    { unit_id: "u:1", page_title: "ST25", full_text: "Đoạn ban đầu" },
    { unit_id: "u:2", page_title: "ST25", full_text: "Đoạn cập nhật mới" },
  ],
  wiki_links: [],
  summary_paragraphs: ["Đoạn 1 cập nhật"],
};

hooks.renderSharedPanels(phase1Data);
const factsHtmlBefore = getEl("qa-facts-list").innerHTML;
const excerptsHtmlBefore = getEl("excerpts-list").innerHTML;

hooks.renderFinalAnswer(finalDataSameEntityCount, "ST25", { alreadyRenderedPanels: true });
const factsHtmlAfter = getEl("qa-facts-list").innerHTML;
const excerptsHtmlAfter = getEl("excerpts-list").innerHTML;

process.stdout.write(JSON.stringify({
  centerPlant,
  nonCenterPlant,
  groupCat,
  activeCat,
  authorCat,
  factsHtmlBefore,
  factsHtmlAfter,
  excerptsHtmlBefore,
  excerptsHtmlAfter,
}));
"""

    proc = subprocess.run(
        [node_bin, "-e", harness, str(APP_JS_PATH)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    res = json.loads(proc.stdout)
    assert res["centerPlant"] == "plant"
    assert res["nonCenterPlant"] == "plant"
    assert res["groupCat"] == "taxon"
    assert res["activeCat"] == "material"
    assert res["authorCat"] == "author"
    assert res["factsHtmlAfter"] != res["factsHtmlBefore"]
    assert "6.5-7.5" in res["factsHtmlAfter"]
    assert res["excerptsHtmlAfter"] != res["excerptsHtmlBefore"]
    assert "Đoạn cập nhật mới" in res["excerptsHtmlAfter"]
