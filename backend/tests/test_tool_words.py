"""Phase 483: the Workbench says in words what an agent did. A tool without words would
stand there with its name and its raw arguments."""

import re
from pathlib import Path

from app.harness.tools import ToolRegistry
from app.harness.tools.manifold_ops import OPS

SOURCE = (Path(__file__).resolve().parents[2] / "dashboard/lib/toolWords.ts").read_text(encoding="utf-8")


def _words(table: str) -> dict[str, str]:
    """Each name in a table of toolWords.ts, with the argument its line shows."""
    block = SOURCE.split(f"const {table}")[1].split("\n};\n")[0]
    return dict(re.findall(r'^  (\w+): \["[^"]+"(?:, "(\w+)")?\]', block, re.M))


def _holds(words: dict[str, str], arguments: dict[str, set]) -> None:
    assert words and sorted(words) == sorted(arguments)
    assert {n: a for n, a in words.items() if a and a not in arguments[n]} == {}


def test_every_tool_of_a_session_has_words():
    tools = ToolRegistry.for_session(
        workspace_kind="local", manifold_ops=True, mcp_specs=[],
        checkpoints_available=True, swarm_tools=True, escalation_tool=True).declared()
    del tools["manifold_ops"]
    _holds(_words("TOOLS"), {name: set(schema["properties"]) for name, schema in tools.items()})


def test_every_operation_on_machines_and_jobs_has_words():
    _holds(_words("OPERATIONS"), {op: {*needs, *may} for op, (needs, may, _) in OPS.items()})
