"""A template's values count as what stands there (Phase 261). YAML and Python
turn a wrong one into something else without a word, and the job then ran with
it on a machine that costs money."""

import re
from pathlib import Path

import pytest

from app.dispatcher import ParameterError, coerce_parameters
from app.strict_yaml import as_written
from app.templates import TemplateError, load_templates, parse_template

REPO = Path(__file__).parents[2]
HEAD = "name: t\ndescription: d\nimage: python:3.12-slim\n"
COMMAND = "command: python x.py {{p}}\n"
VOLUME = 'volumes:\n  - {host: "{persistent}/outputs", container: /out, %s}\n'
PARAMETER = "parameters:\n  - {name: p, description: d, %s}\n"

WRONG = {
    # Docker Compose's own form. The shell was given the text ['python', 'x.py'].
    "command: [python, x.py]\n": "command must be one text",
    VOLUME % 'read_only: "false"': "read_only of volume 1 must be true or false, got 'false'",
    VOLUME % "read_only: ro": "read_only of volume 1",
    VOLUME % 'fallback_ephemeral: "no"': "fallback_ephemeral of volume 1",
    "env:\n  K:\n": 'env K has no value and would arrive as "None"',
    "env:\n  K: true\n": "env K would arrive as 'True': put true in quotes",
    "env:\n  K: 012\n": "env K would arrive as '10': put 012 in quotes",
    "env:\n  K: 1.10\n": "env K would arrive as '1.1'",
    "env:\n  K: 12:30:00\n": "env K would arrive as '45000'",
    "env:\n  K: [a, b]\n": "env K must be one text",
    "env:\n  ON: x\n": "env has a name that YAML reads as True",
    "gpu: {min_vram_gib: 24GB}\n": "min_vram_gib must be a number of GB like 24, got '24GB'",
    'gpu: {min_vram_gib: "24"}\n': "min_vram_gib",
    "gpu: {min_vram_gib: true}\n": "min_vram_gib",
    "gpu: {min_vram_gib: .nan}\n": "min_vram_gib",
    "gpu: {min_vram_gib: -3}\n": "min_vram_gib",
    "gpu: {recommended_types: gpu_1x_a10}\n": "recommended_types must be a list",
    PARAMETER % "type: integer, default: abc": "default of parameter 'p' must be integer",
    PARAMETER % "type: integer, default: 1.5": "default of parameter 'p' must be integer",
    PARAMETER % "type: number, default: .inf": "default of parameter 'p' must be number",
    PARAMETER % "type: boolean, default: maybe": "default of parameter 'p' must be boolean",
    PARAMETER % "default: 012": "default of parameter 'p' would arrive as '10'",
    PARAMETER % "default: [a]": "default of parameter 'p' must be string",
    # Every letter of the text was an allowed flag, and "--max-len" was not.
    PARAMETER % 'arg_allowlist: "--max-len"': "arg_allowlist of parameter 'p' must be a list",
}


def whole(part: str) -> str:
    command = "" if part.startswith("command") else COMMAND
    parameter = "" if part.startswith("parameters") else PARAMETER % "default: a"
    return HEAD + command + parameter + part


@pytest.mark.parametrize("part", WRONG)
def test_what_would_count_as_something_else_is_not_saved(part):
    with pytest.raises(TemplateError) as refused:
        parse_template(whole(part), author_role="admin")
    assert WRONG[part] in str(refused.value)
    assert "not saved" in str(refused.value)


def test_from_a_file_it_loads_as_before_and_says_so(tmp_path):
    """It ran until now, so it still does."""
    (tmp_path / "t.yaml").write_text(whole("env:\n  K: true\n"), encoding="utf-8")
    templates, errors = load_templates(tmp_path)
    assert errors == {} and templates["t"].env == {"K": "True"}
    assert any("env K would arrive as 'True'" in w for w in templates["t"].warnings)


@pytest.mark.parametrize("part", [
    'env:\n  A: "true"\n  B: 8\n  C: 0.5\n  D: 1e3\n  E: ""\n  F: 2026-01-02\n  G: |\n    x: yes\n',
    VOLUME % "read_only: false", VOLUME % "read_only: yes",
    "gpu: {min_vram_gib: 24.5, recommended_types: [gpu_1x_a10]}\n",
    "gpu: {min_vram_gib: 0}\n",
    PARAMETER % 'type: integer, default: "3"', PARAMETER % "type: integer, default: 9000.0",
    PARAMETER % 'type: boolean, default: "false"', PARAMETER % "type: number, default: 2",
    PARAMETER % "default: 8000", PARAMETER % "arg_allowlist: [--max-len]",
])
def test_what_counts_as_it_stands_is_saved(part):
    assert parse_template(whole(part), author_role="admin").warnings == []


def test_everything_that_people_start_from_can_be_saved():
    texts = [p.read_text(encoding="utf-8") for p in (REPO / "templates").glob("*.yaml")]
    guide = (REPO / "docs/custom-templates.md").read_text(encoding="utf-8")
    editor = (REPO / "dashboard/components/TemplateEditor.tsx").read_text(encoding="utf-8")
    texts += [block for block in re.findall(r"```yaml\n(.*?)```", guide, re.S)
              if block.startswith("name:")]
    texts += re.findall(r"const STARTER = `(.*?)`;", editor, re.S)
    assert len(texts) >= 23
    for text in texts:
        parse_template(text, author_role="admin")


def coerced(parameter: str, **values):
    return coerce_parameters(parse_template(HEAD + COMMAND + PARAMETER % parameter), values)


def test_a_default_is_read_like_a_value_that_somebody_gave():
    """It went into the command unread: `abc` for a number of epochs."""
    with pytest.raises(ParameterError, match="'p' must be integer, got 'abc'"):
        coerced("type: integer, default: abc")
    assert coerced("type: integer, default: abc", p=3) == {"p": 3}
    assert coerced('type: boolean, default: "false"') == {"p": False}
    # Which flags the template itself passes is for its author to say.
    assert coerced('default: "--b 1", arg_allowlist: [--a]') == {"p": "--b 1"}


@pytest.mark.parametrize("kind, value", [
    ("integer", 1.5), ("integer", True), ("integer", "1.5"), ("number", False),
    ("number", "nan"), ("boolean", "maybe"), ("string", ["a", "b"]), ("string", {"a": 1}),
])
def test_a_value_is_not_bent_until_it_fits(kind, value):
    """1.5 epochs were 1, and a list was the text "['a', 'b']"."""
    with pytest.raises(ParameterError, match=f"'p' must be {kind}"):
        coerced(f"type: {kind}", p=value)


def test_as_written_makes_nothing_of_what_it_reads():
    assert as_written("a: 012\nb: yes\nc:\nd: [1.10]\ne: !!python/name:os.system x\n") == {
        "a": "012", "b": "yes", "c": "", "d": ["1.10"], "e": "x"}
