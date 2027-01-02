"""Phase 665: a message says "1 file" and "2 files", never "1 file(s)"."""

import ast
import re
from pathlib import Path

from app.counted import counted

APP = Path(__file__).parents[1] / "app"
# What only a log or an expert's check of a cluster's network says.
LEFT = {"cluster_mesh.py", "risk.py", "workspace.py"}


def test_a_number_with_its_word():
    assert [counted(n, "file") for n in (0, 1, 2, 12_000)] == [
        "0 files", "1 file", "2 files", "12,000 files"]
    assert counted(2, "copy", "copies") == "2 copies" and counted(1, "copy", "copies") == "1 copy"


def test_no_message_leaves_it_to_its_reader():
    found = []
    for path in APP.rglob("*.py"):
        if path.name in LEFT:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        logged = {id(part) for call in ast.walk(tree) if isinstance(call, ast.Call)
                  and ast.unparse(call.func).startswith("logger.") for part in ast.walk(call)}
        for text in ast.walk(tree):
            if isinstance(text, ast.JoinedStr) and id(text) not in logged:
                for number, words in zip(text.values, text.values[1:]):
                    if (isinstance(number, ast.FormattedValue) and isinstance(words, ast.Constant)
                            and re.match(r" ([\w-]+ )*\w+\(s\)", words.value)):
                        found.append(f"{path.name}:{words.lineno} {words.value[:40]}")
    assert found == []
