"""Cổng kiểm tra tĩnh AST chống hardcode mã bài test, nuốt lỗi nạp ontology và lách cổng kiểu."""

from __future__ import annotations

import ast
import re
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "wikicrop_kg"
_RUNTIME_DIRS = ("web", "graph", "retrieval", "local_ai", "verify", "canonicalize")
_BENCH_ID_RE = re.compile(r"^[qmw]\d{2}$", re.IGNORECASE)
_FORBIDDEN_QUESTION_SNIPPETS = (
    "kỹ thuật cạo mủ cây lúa theo nguyên tắc ipm",
    "thu hoạch củ ngầm của sầu riêng và nhãn",
    "lá non bưởi bị nâu đen và rụng chỉ còn trơ cọng đọt",
    "trái bưởi bị xì mủ là triệu chứng của sâu bệnh nào",
    "lạc l27 và lạc l29 có chung nguồn gốc từ giống nào",
)
_ONTOLOGY_LOADER_FILES = (
    "canonicalize/curation_ontology.py",
    "canonicalize/taxonomy_guard.py",
    "canonicalize/trait_families.py",
    "verify/pesticide_safety_gate.py",
    "verify/unit_registry.py",
    "local_ai/premise_verifier.py",
    "web/concept_qa.py",
)


def test_no_hardcoded_benchmark_ids_in_runtime_source() -> None:
    violations: list[str] = []
    for subdir in _RUNTIME_DIRS:
        for path in sorted((_SRC_ROOT / subdir).rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    val = node.value.strip()
                    if _BENCH_ID_RE.fullmatch(val):
                        rel = path.relative_to(_SRC_ROOT)
                        violations.append(f"{rel}:{node.lineno} contains benchmark id literal {val!r}")
    assert not violations, "Phát hiện hardcode mã bài test trong runtime:\n" + "\n".join(violations)


def test_no_verbatim_user_test_questions_embedded_in_runtime() -> None:
    violations: list[str] = []
    for subdir in _RUNTIME_DIRS:
        for path in sorted((_SRC_ROOT / subdir).rglob("*.py")):
            low = path.read_text(encoding="utf-8").lower()
            for snippet in _FORBIDDEN_QUESTION_SNIPPETS:
                if snippet in low:
                    rel = path.relative_to(_SRC_ROOT)
                    violations.append(f"{rel} contains verbatim test question {snippet!r}")
    assert not violations, "Phát hiện câu hỏi test bị nhúng cứng vào runtime:\n" + "\n".join(violations)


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
    """Walk all Return nodes inside an ExceptHandler without crossing into nested defs."""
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


def test_ontology_loaders_log_instead_of_silently_returning_empty_dict() -> None:
    violations: list[str] = []
    for rel_str in _ONTOLOGY_LOADER_FILES:
        path = _SRC_ROOT / rel_str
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
    assert not violations, "Phát hiện hàm nạp JSON/ontology fail-open trong ExceptHandler:\n" + "\n".join(violations)
