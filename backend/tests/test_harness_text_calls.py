"""Tool calls a model writes as plain text (Phase 130).

A real session (Qwen2.5-Coder 7B, 2026-12-16) answered "write_file {...}" as
text. Manifold took that for the final answer: the session ended "completed"
and no file was written. A model run locally (Qwen2.5-Coder 1.5B) did the
same in both tool modes, in three more forms. Now the model is told that
nothing ran, a call it sends again runs, and a run that gets nowhere pauses
with the reason.
"""

import json
import random
import time

import pytest

from app.harness.stray_calls import TEXT_AFTER, TEXT_BETWEEN, find_stray_calls
from tests.harness_support import Reply, ScriptedModel, call, wait_run_end, wait_until
from tests.test_harness_r10_core import (  # noqa: F401 - fixtures and helpers
    ADMIN,
    local,
    repair_turns,
    repo,
    runtimes,
    start,
    tool_turns,
    turns,
)

# == the recognizer ===============================================================

TEXT = {"type": "string"}


def params(required, **properties):
    return {"type": "object", "properties": properties, "required": required}


DECLARED = {
    "write_file": params(["path", "content"], path=TEXT, content=TEXT),
    "read_file": params(["path"], path=TEXT, start_line={"type": "integer"}),
    "git_status": params([]),
}
READ = ("read_file", {"path": "a.py"})
STATUS = ("git_status", {})
READ_JSON = '{"name": "read_file", "arguments": {"path": "a.py"}}'
STATUS_JSON = '{"name": "git_status", "arguments": {}}'


def write(content):
    return "write_file", {"path": "a.py", "content": content}


GREET = "def greet(name):\n    return f'Hello, {name}!'"
SEEN_7B = 'write_file {\n  "path": "a.py",\n  "content": ' + json.dumps(GREET) + "\n}"
SEEN_DOUBLED = '{{"name": "write_file", "arguments": {"content": "x", "path": "a.py"}}}'
SEEN_FENCED = ('```json\n{\n  "arguments": {\n    "content": "x",\n    "path": "a.py"\n  },\n'
               '  "name": "write_file"\n}\n```')


@pytest.mark.parametrize("text, calls", [
    # written by real models in Manifold sessions
    (SEEN_7B, [write(GREET)]),
    (SEEN_DOUBLED, [write("x")]),
    (SEEN_FENCED, [write("x")]),
    (READ_JSON, [READ]),
    # the formats other open models are trained on
    (f"<tools>\n{READ_JSON}\n</tools>", [READ]),
    ('<|python_tag|>{"name": "read_file", "parameters": {"path": "a.py"}}<|eom_id|>', [READ]),
    ('<function=read_file>{"path": "a.py"}</function>', [READ]),
    ("<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
     "<parameter=start_line>\n3\n</parameter>\n</function>\n</tool_call>",
     [("read_file", {"path": "a.py", "start_line": 3})]),
    (f"[TOOL_CALLS] [{READ_JSON}]", [READ]),
    ('[TOOL_CALLS]read_file[ARGS]{"path": "a.py"}', [READ]),
    ('read_file(path="a.py")', [READ]),
    ('```tool_code\nwrite_file(path="a.py", content="""a\nb)\n""")\n```', [write("a\nb)\n")]),
    ('Thought: look first\nAction: read_file\nAction Input: {"path": "a.py"}', [READ]),
    # around the call
    (f"I will read it.\n\n```json\n{READ_JSON}\n```", [READ]),
    ('**read_file**\n```json\n{"path": "a.py"}\n```', [READ]),
    ('read_file {"arguments": {"path": "a.py"}}', [READ]),
    ('{"tool_calls": [{"type": "function", "function": {"name": "read_file", '
     '"arguments": "{\\"path\\": \\"a.py\\"}"}}]}', [READ]),
    # several
    (f"[{READ_JSON}, {STATUS_JSON}]", [READ, STATUS]),
    (f"{READ_JSON}\n{STATUS_JSON}", [READ, STATUS]),
    (f"```json\n{READ_JSON}\n```\n\n```json\n{STATUS_JSON}\n```", [READ, STATUS]),
    # not quite JSON, and still only one way to read it
    ('write_file {"path": "a.py", "content": "one\ntwo"}', [write("one\ntwo")]),
    ('{"name": "read_file", "arguments": {"path": "a.py",},}', [READ]),
    # a call all the same: the tool layer says what is wrong with it
    ('{"name": "write_file", "arguments": {"path": "a.py"}}', [("write_file", {"path": "a.py"})]),
    ('{"name": "write_file", "arguments": {"file": "a.py"}}', [("write_file", {"file": "a.py"})]),
    ('{"name": "create_file", "arguments": {"path": "a.py"}}',
     [("create_file", {"path": "a.py"})]),
])
def test_calls_written_as_text_are_read(text, calls):
    found = find_stray_calls(text, DECLARED)
    assert found is not None and found.problem is None, found
    assert found.calls == calls
    assert found.tools == [name for name, _ in calls]


CODE = 'def f(a):\n    return {"k": [a, 1]}  # <b>&amp; ü\n'
LINE = ("read_file", {"path": "a.py", "start_line": 3})


@pytest.mark.parametrize("text, calls", [
    # GLM 4.5 and 5, Hunyuan 3 and 4
    ("<tool_call>read_file\n<arg_key>path</arg_key>\n<arg_value>a.py</arg_value>\n"
     "<arg_key>start_line</arg_key>\n<arg_value>3</arg_value>\n</tool_call>", [LINE]),
    ("<tool_call>write_file<arg_key>path</arg_key><arg_value>a.py</arg_value><arg_key>content"
     f"</arg_key><arg_value>{CODE}</arg_value></tool_call><tool_call>git_status</tool_call>",
     [write(CODE), STATUS]),
    ("<tool_calls:opensource>\n<tool_call:opensource>read_file<tool_sep:opensource>\n"
     "<arg_key:opensource>path</arg_key:opensource>\n<arg_value:opensource>a.py"
     "</arg_value:opensource>\n</tool_call:opensource>\n</tool_calls:opensource>", [READ]),
    ("<tool_calls>\n<tool_call>git_status<tool_sep>\n</tool_call>\n</tool_calls>", [STATUS]),
    # Gemma 4
    ('<|tool_call>call:read_file{path:<|"|>a.py<|"|>,start_line:3}<tool_call|>', [LINE]),
    (f'<|tool_call>call:write_file{{content:<|"|>{CODE}<|"|>,path:<|"|>a.py<|"|>}}<tool_call|>'
     "<|tool_call>call:git_status{}<tool_call|>", [write(CODE), STATUS]),
    # LFM2, Llama 4 (which puts every value into quotes), Olmo 3
    ("<|tool_call_start|>[read_file(path='a.py', start_line=3), git_status()]<|tool_call_end|>",
     [LINE, STATUS]),
    ('[read_file(path="a.py", start_line="3")]', [LINE]),
    ("<function_calls>git_status()</function_calls>", [STATUS]),
    # Kimi K2
    ('<|tool_calls_section_begin|><|tool_call_begin|>functions.read_file:0'
     '<|tool_call_argument_begin|>{"path": "a.py"}<|tool_call_end|><|tool_call_begin|>'
     "functions.git_status:1<|tool_call_argument_begin|>{}<|tool_call_end|>"
     "<|tool_calls_section_end|>", [READ, STATUS]),
    # MiniCPM 5
    ('<function name="write_file"><param name="path">a.py</param><param name="content">'
     f"<![CDATA[{CODE}</param></function>]]></param></function>",
     [write(CODE + "</param></function>")]),
    ('<function name="write_file"><param name="path">a.py</param><param name="content">1 &lt; 2'
     "</param></function>", [write("1 < 2")]),
    # Nemotron Nano, for which no engine has a parser
    (f"<TOOLCALL>[{READ_JSON}, {STATUS_JSON}]</TOOLCALL>", [READ, STATUS]),
    # DeepSeek V3, V3.1 and V4
    ('<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>read_file\n```json\n'
     '{"path": "a.py"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>', [READ]),
    ('<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>read_file<｜tool▁sep｜>{"path": "a.py"}'
     "<｜tool▁call▁end｜><｜tool▁calls▁end｜>", [READ]),
    ('<｜DSML｜tool_calls>\n<｜DSML｜invoke name="write_file">\n<｜DSML｜parameter name="path" '
     f'string="true">a.py</｜DSML｜parameter>\n<｜DSML｜parameter name="content" string="true">{CODE}'
     "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>", [write(CODE)]),
    # MiniMax M2, Seed-OSS, Intern-S1, two of Mistral's
    ('<minimax:tool_call>\n<invoke name="read_file">\n<parameter name="path">a.py</parameter>\n'
     "</invoke>\n</minimax:tool_call>", [READ]),
    ("<seed:tool_call>\n<function=read_file>\n<parameter=path>a.py</parameter>\n</function>\n"
     "</seed:tool_call>\n<seed:tool_call>\n<function=git_status>\n</function>\n</seed:tool_call>",
     [READ, STATUS]),
    (f"<|action_start|><|plugin|>\n{READ_JSON}\n<|action_end|>", [READ]),
    ('[TOOL_CALLS]read_file[ARGS]{"path": "a.py"}[TOOL_CALLS]git_status[ARGS]{}', [READ, STATUS]),
])
def test_calls_as_the_templates_of_the_families_write_them(text, calls):
    """What arrives from a server that was started without the parser for its
    model (Phase 392). The forms are from the chat templates on HuggingFace."""
    for before in ("", "I will look.\n\n"):
        found = find_stray_calls(before + text, DECLARED)
        assert found is not None and found.problem is None, found
        assert (found.calls, found.before) == (calls, before.strip())


@pytest.mark.parametrize("written, value", [
    ("True", True), ("true", True), ("[{'old': 'a'}]", [{"old": "a"}]), ("\n3\n", 3),
    ("three", "three")])
def test_a_value_that_is_no_string_is_read_as_json_or_python(written, value):
    declared = {"f": params(["x"], x={"type": "array"})}
    found = find_stray_calls(f"<function=f><parameter=x>{written}</parameter></function>", declared)
    assert found.calls == [("f", {"x": value})]


@pytest.mark.parametrize("written, content", [
    ("\nx = 1\n", "x = 1"), ("x = 1\ny = 2\n", "x = 1\ny = 2\n"), ("x = 1\n", "x = 1"),
    ("\nx = 1\n\n", "x = 1\n")])
def test_the_line_break_at_the_end_of_a_file_stays(written, content):
    """MiMo and DeepSeek write a value without line breaks around it. The one
    that a file ends with was taken for one of those."""
    text = f"<function=write_file><parameter=path>a.py</parameter><parameter=content>{written}"
    assert find_stray_calls(text + "</parameter></function>", DECLARED).calls == [write(content)]


def test_the_text_before_the_call_is_kept_without_its_fence():
    found = find_stray_calls(f"I will read it.\n\n```json\n{READ_JSON}\n```", DECLARED)
    assert found.before == "I will read it."


@pytest.mark.parametrize("text, problem", [
    (f"{READ_JSON}\n\nThe file defines add.", TEXT_AFTER),
    (f"{READ_JSON}\nThen:\n{STATUS_JSON}", TEXT_BETWEEN),
    ('{"name": "write_file", "arguments": {"path": "a.py", "content": "print(\\"a" + "b")"}}',
     "its JSON is not valid (Expecting ',' delimiter after"),
    ('{"arguments": {"path": "a.py", "content": "print(\\"a" + "b")"}, "name": "write_file"}',
     "its JSON is not valid (Expecting ',' delimiter after"),
    ('write_file {"path": "a.py", "content": "one', "its JSON is not valid (Unterminated string"),
    ('write_file(path="a.py", content="print("hi")")', "its arguments could not be read"),
    ('[write_file(path="a.py", content="print("hi")")]', "its arguments could not be read"),
    ("<|tool_call>call:read_file{path:a.py}<tool_call|>", "its arguments could not be read"),
    ('<|tool_call>call:read_file{path:<|"|>a.py', "its arguments could not be read"),
    ("<tool_call>read_file<arg_key>path</arg_key><arg_value>a.p", "its arguments could not be read"),
    ("<tool_call>write_file<arg_key>path</arg_key><arg_value>a.py</arg_value><arg_key>content"
     "</arg_key><arg_value>a </arg_value> b</arg_value></tool_call>", TEXT_AFTER),
    ("<tool_call>git_status</tool_call> shows what changed.", TEXT_AFTER),
])
def test_calls_that_cannot_run_as_written_say_why(text, problem):
    assert find_stray_calls(text, DECLARED).problem.startswith(problem)


@pytest.mark.parametrize("text", [
    "", None, "All tests pass now.",
    "I used read_file to look at a.py and write_file to fix it.",
    "read_file showed the bug.\nwrite_file: done.",
    'You could call read_file {"path": "a.py"} here.',
    "def read_file(path):\n    return open(path).read()",
    'data = read_file(path="a.py")', "read_file(path)", "read_file(path=path)",
    "read_file.cache_clear()",
    '```json\n{"name": "my-app", "version": "1.0", "read_file": 1}\n```',
    '[{"name": "read_file"}, {"name": "write_file"}]',
    # a tool's declaration, quoted
    '{"name": "git_status", "description": "x", "parameters": {"type": "object", "properties": {}}}',
    '{"name": "read_file", "parameters": {"type": "object", "properties": {"path": {}}}}',
    "{ name: read_file }",
    "<tool_call>read_file</tool_call>", "<function_calls>read_file()</function_calls>",
    'read_file(path="a.py", **{"start_line": 3})', "git_status() lists the changes.", "- git_status(): what changed", "[git_status](docs.md)",
    "[read_file(path)]", "[read_file(path=p), 1]", "[1, read_file(path='a.py')]",
    "call: read_file", "<arg_key>path</arg_key>",
])
def test_other_text_is_not_a_call(text):
    assert find_stray_calls(text, DECLARED) is None


def test_an_mcp_tool_schema_can_be_anything():
    for schema in ({}, {"properties": None}, {"properties": {"path": True}},
                   {"properties": {"path": {"type": ["string", "null"]}}}):
        text = "<function=read_file><parameter=path>12</parameter></function>"
        assert find_stray_calls(text, {"read_file": schema}).calls == [("read_file", {"path": "12"})]


@pytest.mark.parametrize("text", [
    "{\n" * 20_000 + "}", '{"a":\n' * 20_000, 'read_file {"x": \n' * 5_000 + "}",
    '{"name": "read_file", \n' * 5_000 + "}", '{"arguments": {\n' * 5_000 + "}",
    "read_file(path=" + "(" * 20_000, "read_file(path=p)\n" * 5_000,
    "read_file" + "`" * 50_000, STATUS_JSON + "`" * 50_000 + "x",
    "read_file\n" + " " * 50_000 + "x", STATUS_JSON + " \n" * 30_000 + "x",
    "<function=read_file>" + "<parameter=path>" * 5_000, "read_file " + "{{" * 20_000,
    "read_file\n" + "[" * 50_000,
    "<tool_call>read_file" + "<arg_key>path</arg_key><arg_value>" * 5_000,
    "<tool_call>read_file" + "<arg_key>p</arg_key><arg_value>a</arg_value>" * 5_000 + "x",
    "<tool_call>git_status</tool_call>" * 5_000 + "x", "call:read_file{" + '<|"|>' * 20_001,
    "call:read_file{" + "a:{" * 20_000, "[read_file(path='a')]\n" * 5_000 + "x",
    "[read_file(" * 10_000, "[read_file(path=p)]\n" * 5_000,
    '<function name="read_file"><param name="path">' + "<![CDATA[" * 10_000 + "</function>",
    '<function name="read_file">' + "<![CDATA[]]>" * 10_000 + "</function>",
    "<a_" * 20_000 + "read_file", "<tool_call>" * 10_000 + "read_file",
])
def test_hostile_text_costs_little(text):
    """Each takes a few hundredths of a second; an open repeat in a pattern
    once took minutes. The limit leaves room for a busy computer."""
    started = time.process_time()
    find_stray_calls(text, DECLARED)
    assert time.process_time() - started < 10


def test_mangled_calls_never_raise():
    rng = random.Random(130)
    pieces = [SEEN_7B, SEEN_DOUBLED, SEEN_FENCED, READ_JSON, STATUS_JSON, 'read_file(path="a.py")',
              "<function=read_file>", "<parameter=path>", "</parameter>", "</function>",
              "<tool_call>", "</tool_call>", "git_status", "<arg_key>path</arg_key>", "<arg_value>",
              "</arg_value>", "call:read_file{", '<|"|>', "path:", "<![CDATA[", "]]>",
              '<param name="path">', "</param>", "[read_file(path='a')", "[TOOL_CALLS]",
              "\ud800", "\0", "\u2028", "```", '"', "\\", "{", "}", "[", "]", "(", ")", "\n", " "]
    for _ in range(12_000):
        text = "".join(rng.choices(pieces, k=rng.randint(1, 8)))
        cut = sorted(rng.choices(range(len(text) + 1), k=2))
        find_stray_calls(text[:cut[0]] + text[cut[1]:], DECLARED)


# == in a session =================================================================

HELLO = 'write_file {"path": "hello.py", "content": ' + json.dumps(GREET) + "}"
WRITE_JSON = ('```json\n{"name": "write_file", "arguments": {"path": "made.txt", "content": "b"}}'
              "\n```")


async def run(tmp_path, repo, runtimes, replies, **fields):  # noqa: F811
    model = ScriptedModel(replies)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "create hello.py", **local(repo), **fields)
    return runtime, sid, model, await wait_run_end(runtime, sid)


@pytest.mark.parametrize("mode", ["native", "fallback"])
async def test_a_call_sent_again_runs(tmp_path, repo, runtimes, mode):  # noqa: F811
    runtime, sid, model, row = await run(
        tmp_path, repo, runtimes,
        [Reply(content=HELLO), Reply(content="Creating it.\n\n" + HELLO), Reply(content="Created.")],
        tool_mode=mode)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert (repo / "hello.py").read_text() == GREET
    # The first reply ran nothing, and the model was told.
    (note,) = repair_turns(runtime, sid)
    assert note["meta"]["synthetic"] == "text_call"
    assert note["content"].startswith("Nothing in your last reply was run. It holds a call to "
                                      "write_file written as text.")
    assert ("<tool_call>" in note["content"]) == (mode == "fallback")
    # The second is stored as the call it was, with the text before it.
    taken = next(t for t in turns(runtime, sid) if t["tool_calls"])
    assert taken["content"] == "Creating it." and taken["meta"]["text_calls"] == 1
    # From then on the model reads its call in the form that works.
    (sent,) = [m for m in model.payloads[-1]["messages"]
               if m["role"] == "assistant" and "Creating it." in (m["content"] or "")]
    if mode == "native":
        assert sent["tool_calls"][0]["function"]["name"] == "write_file"
    else:
        assert "<tool_call>{" in sent["content"]


@pytest.mark.parametrize("mode", ["native", "fallback"])
@pytest.mark.parametrize("text", [
    f"<tool_call>write_file<arg_key>path</arg_key><arg_value>hello.py</arg_value><arg_key>content"
    f"</arg_key><arg_value>{GREET}</arg_value></tool_call>",
    f'<|tool_call>call:write_file{{content:<|"|>{GREET}<|"|>,path:<|"|>hello.py<|"|>}}<tool_call|>',
    "<TOOLCALL>[" + json.dumps({"name": "write_file", "arguments": {
        "path": "hello.py", "content": GREET}}) + "]</TOOLCALL>"], ids=["glm", "gemma", "nemotron"])
async def test_a_model_whose_server_has_no_parser_gets_its_work_done(  # noqa: F811
        tmp_path, repo, runtimes, mode, text):
    """Such a session ended "completed" after its first reply, or paused after the
    third (GLM, whose <tool_call> was seen), and nothing was done."""
    runtime, sid, model, row = await run(
        tmp_path, repo, runtimes,
        [Reply(content=text), Reply(content=text), Reply(content="Created.")], tool_mode=mode)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert (repo / "hello.py").read_text() == GREET and len(model.payloads) == 3
    (note,) = repair_turns(runtime, sid)
    assert "nothing in" in note["content"].lower() or "None of the tool calls" in note["content"]


async def test_an_example_is_never_run(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [
        Reply(content="You would write:\n" + WRITE_JSON), Reply(content="It was only an example.")])
    assert row["status"] == "completed"
    assert not (repo / "made.txt").exists() and tool_turns(runtime, sid) == []


async def test_later_calls_of_that_session_run_at_once(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model, _ = await run(tmp_path, repo, runtimes, [
        Reply(content=HELLO), Reply(content=HELLO), Reply(content=WRITE_JSON), Reply(content="Done."),
        Reply(content='write_file {"path": "c.txt", "content": "c"}'), Reply(content="Done.")])
    assert (repo / "made.txt").read_text() == "b"
    await runtime.send_message(sid, "one more", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed" and (repo / "c.txt").read_text() == "c"
    assert len(repair_turns(runtime, sid)) == 1


async def test_text_after_a_call_keeps_it_from_running(tmp_path, repo, runtimes):  # noqa: F811
    claims = HELLO + "\n\nI created hello.py."
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [Reply(content=claims)] * 3)
    assert not (repo / "hello.py").exists()
    assert "there is other text after it" in repair_turns(runtime, sid)[0]["content"]
    # Asked twice, then stopped: "completed" would say the work was done.
    assert len(model.payloads) == 3
    assert (row["status"], row["status_reason"]) == ("paused", "tool_call_not_run")
    assert row["last_error"] == (
        "The model's last 3 replies seem to hold a tool call, and none of them could be run. "
        "The last one: there is other text after it.")


@pytest.mark.parametrize("mode", ["native", "fallback"])
@pytest.mark.parametrize("considered", [
    HELLO, '<tool_call>\n{"name": "write_file", "arguments": {"path": "hello.py", "content": "x"}}\n</tool_call>'])
async def test_a_call_that_was_only_considered_is_none(  # noqa: F811
        tmp_path, repo, runtimes, considered, mode):
    """A server without the model's reasoning parser, and a model whose prompt
    opens the thought: only the closing tag comes. The session told the model
    that its call was not run, and paused after the third right answer."""
    thought = f"I could send\n{considered}\nbut they only ask."
    runtime, sid, model, row = await run(
        tmp_path, repo, runtimes, [Reply(content=thought + "\n</think>\n\nThere is no hello.py.")] * 3,
        tool_mode=mode)
    assert (row["status"], len(model.payloads)) == ("completed", 1), row["last_error"]
    assert not (repo / "hello.py").exists()
    answer = turns(runtime, sid)[-1]
    assert (answer["content"], answer["reasoning_content"]) == ("There is no hello.py.", thought)


async def test_a_call_after_such_a_thought_runs(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, _model, row = await run(tmp_path, repo, runtimes, [
        Reply(content="They want a file.\n</think>\n\n",
              tool_calls=[call("write_file", {"path": "hello.py", "content": GREET})]),
        Reply(content="It is there now.\n</think>\n\nCreated.")])
    assert row["status"] == "completed" and (repo / "hello.py").read_text() == GREET
    first = next(t for t in turns(runtime, sid) if t["tool_calls"])
    assert (first["content"], first["reasoning_content"]) == (None, "They want a file.")


async def test_a_call_that_is_not_json_is_told_where_it_breaks(tmp_path, repo, runtimes):  # noqa: F811
    broken = 'write_file {"path": "a.py", "content": "print(\\"a" + "b")"}'
    runtime, sid, _, _ = await run(tmp_path, repo, runtimes,
                                   [Reply(content=broken), Reply(content="I cannot.")])
    note = repair_turns(runtime, sid)[0]["content"]
    assert "its JSON is not valid (Expecting ',' delimiter" in note
    # and shown a form that needs no JSON, which is read when it comes
    form = note.split("without escaping anything:\n")[1]
    assert form == ("<function=write_file>\n<parameter=path>\n(the path)\n</parameter>\n"
                    "<parameter=content>\n(the content)\n</parameter>\n</function>")
    assert find_stray_calls(form, DECLARED).calls == [
        ("write_file", {"path": "(the path)", "content": "(the content)"})]


async def test_a_call_cut_at_the_token_limit_never_runs(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, _, _ = await run(tmp_path, repo, runtimes, [
        Reply(content=HELLO[:60], finish="length"), Reply(content=HELLO, finish="length"),
        Reply(content="I cannot.")])
    assert not (repo / "hello.py").exists()
    for note in repair_turns(runtime, sid):
        assert note["content"].startswith("Your reply was cut off at a token limit")


async def test_approvals_apply_to_a_call_taken_from_text(tmp_path, repo, runtimes):  # noqa: F811
    text = 'run_shell {"command": "touch made.txt"}'
    model = ScriptedModel([Reply(content=text), Reply(content=text), Reply(content="Denied.")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "make it", **local(repo))
    await wait_until(lambda: runtime.db.pending_approvals())
    (card,) = runtime.db.pending_approvals()
    runtime.db.decide_approval(card["id"], "denied")
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed" and not (repo / "made.txt").exists()
    assert tool_turns(runtime, sid)[0]["content"].startswith("DENIED")


async def test_a_report_of_calls_already_made_is_an_answer(tmp_path, repo, runtimes):  # noqa: F811
    """A real closing summary quoted the edit it had made; asking about it
    turned the answer into nonsense."""
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [
        Reply(tool_calls=[call("write_file", {"path": "made.txt", "content": "b"})]),
        Reply(content=f"I wrote the file:\n{WRITE_JSON}\nNothing else changed.")])
    assert row["status"] == "completed"
    assert repair_turns(runtime, sid) == [] and len(model.payloads) == 2


@pytest.mark.parametrize("first,text", [
    # Nothing but the call: it is no report, whatever was called before.
    (("read_file", {"path": "a.txt"}), 'read_file {"path": "a.txt"}'),
    (("write_file", {"path": "made.txt", "content": "b"}), WRITE_JSON),
    # A read or a command is worth repeating, and an edit that failed worked for nobody.
    (("read_file", {"path": "a.txt"}), 'Once more:\nread_file {"path": "a.txt"}'),
    (("edit_file", {"path": "a.txt", "old_text": "not there", "new_text": "x"}),
     'Fixed:\nedit_file {"path": "a.txt", "old_text": "not there", "new_text": "x"}'),
])
async def test_a_call_made_before_can_be_meant_again(tmp_path, repo, runtimes, first, text):  # noqa: F811
    """The browser test caught the first version of the rule above ending
    such a run "completed"."""
    runtime, sid, _, row = await run(tmp_path, repo, runtimes, [
        Reply(tool_calls=[call(*first)]), Reply(content=text), Reply(content=text),
        Reply(content="Done.")])
    assert row["status"] == "completed"
    (note,) = repair_turns(runtime, sid)
    assert note["meta"]["synthetic"] == "text_call"
    assert len(tool_turns(runtime, sid)) == 2


async def test_an_edit_told_of_at_the_end_is_not_made_again(tmp_path, repo, runtimes):  # noqa: F811
    """In a session whose calls arrive as text, a closing summary that shows
    the first version of a file must not bring that version back."""
    fix = "edit_file " + json.dumps({"path": "hello.py", "old_text": "Hello", "new_text": "Hi"})
    runtime, sid, _, row = await run(tmp_path, repo, runtimes, [
        Reply(content=HELLO), Reply(content=HELLO), Reply(content=fix),
        Reply(content="I created the file:\n\n" + HELLO)])
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert (repo / "hello.py").read_text() == GREET.replace("Hello", "Hi")
    assert len(tool_turns(runtime, sid)) == 2 and len(repair_turns(runtime, sid)) == 1


async def test_a_tool_that_does_not_exist_is_answered(tmp_path, repo, runtimes):  # noqa: F811
    text = '{"name": "create_file", "arguments": {"path": "a.py"}}'
    runtime, sid, _, _ = await run(tmp_path, repo, runtimes, [
        Reply(content=text), Reply(content=text), Reply(content="I see.")])
    assert "unknown tool" in tool_turns(runtime, sid)[0]["content"]


# == a reply that holds nothing ===================================================


async def test_an_empty_reply_is_not_an_answer(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [
        Reply(tool_calls=[call("write_file", {"path": "made.txt", "content": "b"})]),
        Reply(content=""), Reply(content="I wrote made.txt.")])
    assert row["status"] == "completed"
    (note,) = repair_turns(runtime, sid)
    assert note["meta"]["synthetic"] == "empty_reply"
    assert note["content"].startswith("Your last reply was empty.")
    # Ministral 3 refuses a request with an empty reply in it (Phase 387).
    assert model.payloads[-1]["messages"][-2] == {
        "role": "assistant", "content": "(no answer)"}
    assert turns(runtime, sid)[-1]["content"] == "I wrote made.txt."


async def test_thinking_that_takes_the_whole_limit_pauses(tmp_path, repo, runtimes):  # noqa: F811
    thinking = Reply(reasoning="Let me think about this", content="", finish="length")
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [thinking] * 3,
                                         max_output_tokens=512)
    assert "reached its limit of 512 output tokens" in repair_turns(runtime, sid)[0]["content"]
    assert len(model.payloads) == 3
    assert (row["status"], row["status_reason"]) == ("paused", "no_answer")
    assert row["last_error"] == (
        "The model's last 3 replies held no answer and no tool call. "
        "The last one: it reached its limit of 512 output tokens first.")


# == an answer that was cut off (Phase 334) =======================================


async def test_half_an_answer_does_not_end_the_run(tmp_path, repo, runtimes):  # noqa: F811
    """It ended "completed" there, often one word before the next tool call."""
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [
        Reply(content="First I will write the file, with", finish="length"),
        Reply(tool_calls=[call("write_file", {"path": "made.txt", "content": "b"})]),
        Reply(content="I wrote made.txt.")], max_output_tokens=512)
    assert row["status"] == "completed" and (repo / "made.txt").exists()
    (note,) = repair_turns(runtime, sid)
    assert note["meta"]["synthetic"] == "cut_answer"
    assert "at most 512 output tokens" in note["content"]
    assert turns(runtime, sid)[-1]["content"] == "I wrote made.txt."


async def test_answers_that_are_always_cut_pause_the_run(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model, row = await run(
        tmp_path, repo, runtimes, [Reply(content="Once upon a", finish="length")] * 3,
        max_output_tokens=512)
    assert len(model.payloads) == 3
    assert (row["status"], row["status_reason"]) == ("paused", "no_answer")
    assert row["last_error"] == (
        "The model's last 3 replies were not finished. The last one: it was cut off at a "
        "token limit (512 output tokens at most).")
