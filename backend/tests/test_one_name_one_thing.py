"""A name that a module imports or defines means one thing in it.

In phase 566 `main.py` imported a second `place`. It took the place of the function
that refuses a path outside the filesystem, without a word from Python, and a path
with `..` in it was taken. The file routes have tests, and one of them found it, two
phases later."""

import ast
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
MODULES = sorted(APP.rglob("*.py"))


def given(node: ast.stmt) -> list[tuple[str, str]]:
    """(name, what it is) for each name that this line of a module gives."""
    if isinstance(node, ast.Import):
        return [(a.asname, a.name) if a.asname else (a.name.split(".")[0],) * 2
                for a in node.names]
    if isinstance(node, ast.ImportFrom):
        where = "." * node.level + (node.module or "")
        return [(a.asname or a.name, f"{where}:{a.name}") for a in node.names]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [(node.name, f"line {node.lineno}")]
    return []


def given_twice(source: str) -> list[str]:
    known: dict[str, str] = {}
    return [f"{name}: {known[name]}, then {what}"
            for node in ast.parse(source).body for name, what in given(node)
            if known.setdefault(name, what) != what]


@pytest.mark.parametrize("module", MODULES, ids=lambda m: str(m.relative_to(APP)))
def test_no_name_gets_a_second_meaning(module):
    assert given_twice(module.read_text(encoding="utf-8")) == []


def test_the_one_of_phase_566_would_have_been_seen():
    assert given_twice("from .job_files import place\nfrom .places import PLACES, place\n") == [
        "place: .job_files:place, then .places:place"]
    assert given_twice("import logging\nimport logging.handlers\n") == []
