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


def test_ontology_loaders_log_instead_of_silently_returning_empty_dict() -> None:
    violations: list[str] = []
    for rel_str in _ONTOLOGY_LOADER_FILES:
        path = _SRC_ROOT / rel_str
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                body = node.body
                if (
                    len(body) == 1
                    and isinstance(body[0], ast.Return)
                    and isinstance(body[0].value, ast.Dict)
                    and not body[0].value.keys
                ):
                    violations.append(f"{rel_str}:{node.lineno} silently swallows exception returning {{}}")
    assert not violations, "Phát hiện hàm nạp JSON/ontology nuốt lỗi âm thầm:\n" + "\n".join(violations)
