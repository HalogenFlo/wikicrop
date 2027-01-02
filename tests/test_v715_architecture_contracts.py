"""Cổng kiểm tra tĩnh AST & kiến trúc cho các bất biến toàn cục v7.15 (Waves 0-6)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src" / "wikicrop_kg"

_ONTOLOGY_LOADER_FILES = (
    "canonicalize/curation_ontology.py",
    "canonicalize/taxonomy_guard.py",
    "canonicalize/trait_families.py",
    "verify/pesticide_safety_gate.py",
    "verify/unit_registry.py",
    "local_ai/premise_verifier.py",
    "web/concept_qa.py",
)

_ELEMENT_ID_CALL_RE = re.compile(r"\belementId\s*\(", re.IGNORECASE)
_ELEMENT_ID_INLINE_SUFFIX_RE = re.compile(
    r"elementId\s*\([^)]*\)\s*(?:ENDS\s+WITH|=~)"
    r"|(?:split|right)\s*\(\s*elementId\s*\(",
    re.IGNORECASE,
)
_SUFFIX_OP_RE = re.compile(
    r"\bENDS\s+WITH\b|\.endswith\s*\(|\.rsplit\s*\(|\[-1\]",
    re.IGNORECASE,
)
_JS_IS_CENTER_OVERRIDE_RE = re.compile(
    r"\bif\s*\(\s*isCenter\s*\)\s*(?:\{\s*)?return\s+(['\"])center\1\s*;?(?:\s*\})?"
)
_JS_EXPLORE_CTRL_QSA_RE = re.compile(
    r"querySelectorAll\s*\(\s*(['\"])[^'\"]*\.explore-graph-ctrl[^'\"]*\1\s*\)"
)


def _fail_open_return_kind(node: ast.Return) -> str | None:
    """Return a label if ``node`` returns an empty dict, empty list, or None."""
    val = node.value
    if val is None:
        return "None"
    if isinstance(val, ast.Constant) and val.value is None:
        return "None"
    if isinstance(val, ast.Dict) and not val.keys:
        return "{}"
    if isinstance(val, ast.List) and not val.elts:
        return "[]"
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Name)
        and val.func.id in {"dict", "list"}
        and not val.args
        and not val.keywords
    ):
        return f"{val.func.id}()"
    return None


def _iter_handler_returns(handler: ast.ExceptHandler) -> list[ast.Return]:
    """Walk all Return nodes inside an ExceptHandler without crossing nested defs."""
    returns: list[ast.Return] = []
    stack: list[ast.AST] = list(handler.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(cur, ast.Return):
            returns.append(cur)
        stack.extend(ast.iter_child_nodes(cur))
    returns.sort(key=lambda n: (n.lineno, n.col_offset))
    return returns


def find_ontology_fail_open_violations(src_root: Path = _SRC_ROOT) -> list[str]:
    """Wave 1 gate: forbid return {} / [] / None inside ExceptHandler of ontology loaders."""
    violations: list[str] = []
    for rel_str in _ONTOLOGY_LOADER_FILES:
        path = src_root / rel_str
        if not path.is_file():
            violations.append(f"{rel_str}: missing ontology loader file")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ExceptHandler):
                continue
            for ret in _iter_handler_returns(node):
                kind = _fail_open_return_kind(ret)
                if kind is not None:
                    violations.append(
                        f"{rel_str}:{ret.lineno} ExceptHandler (line {node.lineno}) "
                        f"fails open by returning {kind}"
                    )
    return violations


def _extract_string_value(node: ast.AST) -> str | None:
    """Extract text from ast.Constant(str) or ast.JoinedStr (with placeholders)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            else:
                parts.append("{_}")
        return "".join(parts)
    return None


def _iter_scope_nodes(root: ast.AST) -> list[tuple[str, list[ast.AST]]]:
    """Group AST nodes by function scope (plus module scope) without double-counting."""
    scopes: list[tuple[str, list[ast.AST]]] = []
    module_nodes: list[ast.AST] = []

    def _collect(node: ast.AST, bucket: list[ast.AST]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_nodes: list[ast.AST] = []
                _collect(child, fn_nodes)
                scopes.append((child.name, fn_nodes))
            else:
                bucket.append(child)
                _collect(child, bucket)

    _collect(root, module_nodes)
    scopes.insert(0, ("<module>", module_nodes))
    return scopes


def find_element_id_suffix_violations(repo_root: Path = _REPO_ROOT) -> list[str]:
    """Wave 2 gate: forbid elementId( suffix matching in active scripts/*.py."""
    scripts_dir = repo_root / "scripts"
    if not scripts_dir.is_dir():
        return []
    violations: list[str] = []
    for path in sorted(scripts_dir.rglob("*.py")):
        rel_parts = path.relative_to(scripts_dir).parts
        if any(part.lower() == "archive" for part in rel_parts):
            continue
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        tree = ast.parse(source, filename=str(path))
        rel_str = path.relative_to(repo_root).as_posix()

        for scope_name, nodes in _iter_scope_nodes(tree):
            element_id_lines: list[int] = []
            has_inline_violation = False
            for node in nodes:
                text = _extract_string_value(node)
                if text is None or not _ELEMENT_ID_CALL_RE.search(text):
                    continue
                lineno = getattr(node, "lineno", 1)
                if _ELEMENT_ID_INLINE_SUFFIX_RE.search(text) or _SUFFIX_OP_RE.search(text):
                    violations.append(
                        f"{rel_str}:{lineno} ({scope_name}) uses elementId( suffix matching"
                    )
                    has_inline_violation = True
                else:
                    element_id_lines.append(lineno)

            if element_id_lines and not has_inline_violation:
                scope_linenos = {getattr(n, "lineno", 0) for n in nodes if getattr(n, "lineno", 0) > 0}
                scope_src = "\n".join(lines[ln - 1] for ln in sorted(scope_linenos) if ln <= len(lines))
                if _SUFFIX_OP_RE.search(scope_src):
                    violations.append(
                        f"{rel_str}:{element_id_lines[0]} ({scope_name}) pairs elementId( with suffix matching"
                    )
    return violations


def find_reset_true_default_violations(repo_root: Path = _REPO_ROOT) -> list[str]:
    """Wave 2/3 gate: forbid reset: bool = True defaults in neo4j_loader_v60.py and active scripts/sync_*.py."""
    targets: list[Path] = []
    src_kg = repo_root / "src" / "wikicrop_kg"
    if src_kg.is_dir():
        targets.extend(sorted(src_kg.rglob("neo4j_loader_v60.py")))
    scripts_dir = repo_root / "scripts"
    if scripts_dir.is_dir():
        for path in sorted(scripts_dir.rglob("sync_*.py")):
            rel_parts = path.relative_to(scripts_dir).parts
            if any(part.lower() == "archive" for part in rel_parts):
                continue
            targets.append(path)

    violations: list[str] = []
    for path in targets:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel_str = path.relative_to(repo_root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            pos_args = list(node.args.posonlyargs) + list(node.args.args)
            defaults = list(node.args.defaults)
            offset = len(pos_args) - len(defaults)
            paired: list[tuple[ast.arg, ast.expr | None]] = [
                (pos_args[offset + idx], default) for idx, default in enumerate(defaults)
            ]
            paired.extend(zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True))
            for arg, default in paired:
                if (
                    arg.arg == "reset"
                    and isinstance(default, ast.Constant)
                    and default.value is True
                ):
                    violations.append(
                        f"{rel_str}:{arg.lineno} function '{node.name}' defaults reset=True"
                    )
    return violations


def find_direct_driver_session_violations(repo_root: Path = _REPO_ROOT) -> list[str]:
    """Wave 4 gate: forbid direct .driver.session( calls inside src/wikicrop_kg/web/app.py."""
    app_path = repo_root / "src" / "wikicrop_kg" / "web" / "app.py"
    if not app_path.is_file():
        return []
    tree = ast.parse(app_path.read_text(encoding="utf-8"), filename=str(app_path))
    rel_str = app_path.relative_to(repo_root).as_posix()
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "session"
            and isinstance(func.value, ast.Attribute)
            and func.value.attr == "driver"
        ):
            violations.append(f"{rel_str}:{node.lineno} calls .driver.session(...) directly")
    violations.sort()
    return violations


def _strip_js_comments_preserving_lines(source: str) -> str:
    """Strip JS // and /* */ comments while preserving string literals and newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    quote: str | None = None
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if quote is not None:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in {"'", '"', "`"}:
            quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and nxt == "/":
            out.extend("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
            continue
        if ch == "/" and nxt == "*":
            out.extend("  ")
            i += 2
            while i < n and not (source[i] == "*" and i + 1 < n and source[i + 1] == "/"):
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.extend("  ")
                i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def find_web_static_graph_violations(repo_root: Path = _REPO_ROOT) -> list[str]:
    """Wave 5 gate: forbid if (isCenter) return 'center' and duplicate .explore-graph-ctrl binding loops."""
    js_path = repo_root / "src" / "wikicrop_kg" / "web" / "static" / "app.js"
    if not js_path.is_file():
        return []
    raw = js_path.read_text(encoding="utf-8")
    cleaned = _strip_js_comments_preserving_lines(raw)
    rel_str = js_path.relative_to(repo_root).as_posix()
    violations: list[str] = []

    for m in _JS_IS_CENTER_OVERRIDE_RE.finditer(cleaned):
        lineno = cleaned.count("\n", 0, m.start()) + 1
        violations.append(f"{rel_str}:{lineno} contains 'if (isCenter) return \"center\"' fill override")

    binding_loop_lines: list[int] = []
    for m in _JS_EXPLORE_CTRL_QSA_RE.finditer(cleaned):
        after = cleaned[m.end() : m.end() + 300]
        before = cleaned[max(0, m.start() - 120) : m.start()]
        if (
            re.search(r"^\s*\.\s*forEach\b", after)
            or re.search(r"\bforEach\s*\(", after)
            or re.search(r"\baddEventListener\s*\(", after)
            or re.search(r"\bfor\s*\([^)]*$", before)
        ):
            lineno = cleaned.count("\n", 0, m.start()) + 1
            binding_loop_lines.append(lineno)

    if len(binding_loop_lines) > 1:
        for dup_line in binding_loop_lines[1:]:
            violations.append(
                f"{rel_str}:{dup_line} duplicate .explore-graph-ctrl binding loop "
                f"(first bound at line {binding_loop_lines[0]})"
            )

    return violations


# Wave 1 target
def test_zero_ontology_fail_open_returns() -> None:
    violations = find_ontology_fail_open_violations()
    assert not violations, "Ontology loaders must fail-closed instead of returning empty/None:\n" + "\n".join(violations)


# Wave 2 target
def test_zero_element_id_suffix_matching_in_active_scripts() -> None:
    violations = find_element_id_suffix_violations()
    assert not violations, "Active scripts must not match Neo4j elementId() by suffix:\n" + "\n".join(violations)


# Wave 2/3 target
def test_zero_reset_true_defaults_in_loader_and_sync_scripts() -> None:
    violations = find_reset_true_default_violations()
    assert not violations, "Loader/sync entrypoints must not default reset=True:\n" + "\n".join(violations)


# Wave 4 target
def test_zero_direct_driver_session_calls_in_web_app() -> None:
    violations = find_direct_driver_session_violations()
    assert not violations, "web/app.py must not call .driver.session(...) directly:\n" + "\n".join(violations)


# Wave 5 target
def test_zero_web_static_center_override_and_duplicate_explore_ctrl_loops() -> None:
    violations = find_web_static_graph_violations()
    assert not violations, "web/static/app.js graph/control contract violations:\n" + "\n".join(violations)
