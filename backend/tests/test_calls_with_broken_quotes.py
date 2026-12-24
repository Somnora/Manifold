"""Calls whose JSON is broken only by its quotes, and a copied status block
after a call (Phase 187). The replies marked "real" were written by
Qwen2.5-Coder 3B, asked for small edits through Manifold's own requests."""

import json
import random
import time

import pytest

from app.harness.context_engine import without_reminders
from app.harness.loose_json import MAX_TRIES, read_call
from app.harness.prompts import text_call_message
from app.harness.stray_calls import find_stray_calls
from tests.harness_support import Reply, call
from tests.test_harness_r10_core import repair_turns, repo, runtimes  # noqa: F401 - fixtures
from tests.test_harness_text_calls import TEXT, params, run

DECLARED = {
    "write_file": params(["path", "content"], path=TEXT, content=TEXT),
    "edit_file": params(["path", "old_text", "new_text"], path=TEXT, old_text=TEXT, new_text=TEXT,
                        replace_all={"type": "boolean"}),
    "run_shell": params(["command"], command=TEXT, cwd=TEXT),
    "git_status": params([]),
}


def edit(path, old, new, **more):
    return "edit_file", {"path": path, "old_text": old, "new_text": new, **more}


@pytest.mark.parametrize("text, expected", [
    # real: quotes not escaped, line breaks written as \n
    (r'{"name": "edit_file", "arguments": {"path": "package.json", "old_text": "    "version": '
     r'"1.0.0",\n", "new_text": "    "version": "2.0.0",\n", "replace_all": false}}',
     edit("package.json", '    "version": "1.0.0",\n', '    "version": "2.0.0",\n',
          replace_all=False)),
    (r'{"name": "edit_file", "arguments": {"new_text": "    "scripts": {\n    "test": "node '
     r'test.js"\n  }\n}", "old_text": "    "scripts": {\n    "start": "node index.js"\n  }\n}", '
     r'"path": "package.json"}}',
     edit("package.json", '    "scripts": {\n    "start": "node index.js"\n  }\n}',
          '    "scripts": {\n    "test": "node test.js"\n  }\n}')),
    # real: one text is right, the other is not
    (r'{"name": "edit_file", "arguments": {"path": "greet.py", "old_text": "    return "Hello, " '
     r'+ name\n", "new_text": "    return \"Welcome, \" + name\n", "replace_all": false}}',
     edit("greet.py", '    return "Hello, " + name\n', '    return "Welcome, " + name\n',
          replace_all=False)),
    # real: single quotes around the text
    ('```json\n{"name": "write_file", "arguments": {\n  "path": "config.json",\n  "content": '
     '\'{"name": "demo", "port": 8080, "tags": ["a", "b"]}\'\n}}\n```',
     ("write_file", {"path": "config.json",
                     "content": '{"name": "demo", "port": 8080, "tags": ["a", "b"]}'})),
    # the other ways to write a call
    ('edit_file {"path": "a.html", "old_text": "<a href="/">Home</a>", "new_text": "<a href="/x">X</a>"}',
     edit("a.html", '<a href="/">Home</a>', '<a href="/x">X</a>')),
    ('{"arguments": {"command": "echo "hi""}, "name": "run_shell"}',
     ("run_shell", {"command": 'echo "hi"'})),
    ('{"name": "write_file", "arguments": {"path": "a.py", "content": """"Doc."""\\n"}}',
     ("write_file", {"path": "a.py", "content": '"""Doc."""\n'})),
    # written as it is, with real line breaks
    ('{"name": "write_file", "arguments": {"path": "a.py", "content": "def f():\n    return "x"\n"}}',
     ("write_file", {"path": "a.py", "content": 'def f():\n    return "x"\n'})),
])
def test_a_call_with_broken_quotes_is_read_when_there_is_one_way(text, expected):
    found = find_stray_calls(text, DECLARED)
    assert (found.calls, found.problem) == ([expected], None)


def test_the_call_after_it_is_read_too():
    """Real: one closing brace too many, then the next call."""
    text = (r'{"name": "edit_file", "arguments": {"path": "p.json", "old_text": "  "a": {\n", '
            r'"new_text": "  "a": {\n    "b": "c",\n", "replace_all": false}}}'
            '\n{"name": "git_status", "arguments": {}}')
    found = find_stray_calls(text, DECLARED)
    assert found.problem is None and found.calls == [
        edit("p.json", '  "a": {\n', '  "a": {\n    "b": "c",\n', replace_all=False),
        ("git_status", {})]


@pytest.mark.parametrize("text", [
    # The second parameter, or part of the text? This one has no "mode".
    '{"name": "write_file", "arguments": {"path": "a", "content": "say "hi"", "mode": "w"}}',
    # Two parameters, or one command?
    '{"name": "run_shell", "arguments": {"command": "echo "a"", "cwd": "sub"}}',
    # Is \" a quote like the plain ones, or a backslash and a quote?
    r'{"name": "write_file", "arguments": {"path": "a", "content": "print("say \"hi\"")"}}',
    # Is \n a line break like the real one, or part of the code?
    '{"name": "write_file", "arguments": {"path": "a", "content": "x = 1\nprint("a\\n")"}}',
    # One quote is missing, or Python's way to write a long text.
    '{"name": "write_file", "arguments": {"path": "a", "content": """Doc."""}}',
    '{"name": "write_file", "arguments": {"path": "a", "content": """\nx = 1\n"""}}',
    # The call could end at the first }} or at the last.
    '{"name": "write_file", "arguments": {"path": "a", "content": "{"b": {"c": "d"}}\n"}}',
    # a second call, or a text that holds one
    '{"name": "run_shell", "arguments": {"command": "echo "a""}}\n'
    '{"name": "run_shell", "arguments": {"command": "ls"}}',
    # Broken in another way as well: a quote is missing (real).
    r'{"name": "edit_file", "arguments": {"path": "p", "old_text": "    "s": {"a": "b"}, '
    r'"new_text": "    "s": {"a": "c"}, "replace_all": false}}',
    '{"name": "edit_file", "arguments": {"path": "p", "old_text": "a "b"", "new_text": "c", '
    '"replace_all": True}}',
    r'{"name": "write_file", "arguments": {"path": "a", "content": "re.match("\d")"}}',
])
def test_a_call_that_could_mean_two_things_is_not_read(text):
    found = find_stray_calls(text, DECLARED)
    assert found.problem.startswith("its JSON is not valid"), found


def test_a_wrong_reading_is_never_taken():
    """Random texts full of what separates one parameter from the next. Their
    quotes are broken in the ways models do it: the call is read as it was
    meant, or not at all."""
    pieces = ['"', "'", '"""', "\\", "\n", "\\n", '", "new_text": "', '"}}', "}", "{", ",", ": ",
              ' "path": ', '"content"', "a", "b c", "é", '", "mode": "w"', '"}}\n{"name": "x"',
              "''", ' = "', '")', '": "']
    names = {tool: list(DECLARED[tool]["properties"]) for tool in ("write_file", "edit_file")}
    rnd, read = random.Random(187), 0

    def written(value):
        if not isinstance(value, str):
            return json.dumps(value)
        good = json.dumps(value, ensure_ascii=False)
        unescaped = good[1:-1].replace('\\"', '"')
        return rnd.choice([good, f'"{unescaped}"', f"'{unescaped}'",
                           good if "\\" in value else f'"{value}"'])

    for _ in range(30_000):
        tool = rnd.choice(list(names))
        meant = {key: "".join(rnd.choices(pieces, k=rnd.randrange(5))) for key in names[tool]
                 if key != "replace_all"}
        if rnd.random() < 0.3:
            meant[rnd.choice(["replace_all", "mode", "content"])] = rnd.choice([True, 'x "y"'])
        inner = ", ".join(f'"{key}": {written(value)}'
                          for key, value in rnd.sample(list(meant.items()), len(meant)))
        text = f'{{"name": "{tool}", "arguments": {{{inner}}}}}'
        after = text + rnd.choice(["", " and more", '\n{"name": "git_status", "arguments": {}}'])
        got = read_call(after, 0, tool, DECLARED[tool], name_keys=("name",),
                        argument_keys=("arguments",),
                        ends=lambda i, a=after: a[i:] == "" or a[i:].startswith('\n{"name"'))
        assert got is None or got == (meant, len(text)), after
        read += got is not None
    assert read > 5_000             # and it is not silent about all of them


@pytest.mark.parametrize("text", [
    '{"name": "write_file", "arguments": {"path": "a", "content": "' + '" ' * 60_000 + '"}}',
    '{"name": "write_file", "arguments": {"path": "a", "content": "' + '", "x": "' * 20_000,
    '{"name": "write_file", "arguments": {"path": "a", "content": "' + '"}' * 40_000,
    '{"name": "write_file", "arguments": {"path": "a", "content": "b"c"' + " " * 100_000,
    '{"name": "write_file", "arguments": {"path": "a", "content": "b"c' + "\\" * 60_000 + '"}}',
    '{"name": "edit_file", "arguments": {' + '"old_text": "a"b", "new_text": "' * 5_000,
])
def test_hostile_text_costs_little(text):
    started = time.process_time()
    find_stray_calls(text, DECLARED)
    assert time.process_time() - started < 2
    assert MAX_TRIES <= 20_000


def test_a_schema_can_be_anything():
    for schema in (None, [], {}, {"properties": []}, {"properties": {"a": 1}, "required": [[], 3]}):
        assert read_call('{"a": "b "c""}', 0, "t", schema, ends=lambda i: True) in (
            None, ({"a": 'b "c"'}, 14))


# == a copied status block =========================================================

STATUS = "<harness_status>\nStep 2 of at most 100 in this run.\n</harness_status>"


@pytest.mark.parametrize("text, left", [
    (f"{STATUS}\n\nDone.", "Done."),
    (f"Done.\n\n{STATUS}\n", "Done."),
    (f"{STATUS}\n{STATUS}\nDone.\n{STATUS}\n\n{STATUS}", "Done."),
    (STATUS, ""),
    (f"It looks like this:\n```\n{STATUS}\n```", f"It looks like this:\n```\n{STATUS}\n```"),
    ("Done. </harness_status>", "Done. </harness_status>"),
    ("<harness_status>\nStep 2", "<harness_status>\nStep 2"),
    ("  plain, kept as it is \n", "  plain, kept as it is \n"),
])
def test_status_blocks_at_both_ends_are_dropped(text, left):
    assert without_reminders(text) == left


# == in a session ===================================================================

BROKEN = '{"name": "write_file", "arguments": {"path": "a.py", "content": "print("hi")\\n"}}'


async def test_a_call_with_broken_quotes_runs_when_it_is_sent_again(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model, row = await run(tmp_path, repo, runtimes, [
        Reply(content=BROKEN), Reply(content=f"{BROKEN}\n\n{STATUS}"), Reply(content="Done.")])
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    assert (repo / "a.py").read_text() == 'print("hi")\n'
    assert len(repair_turns(runtime, sid)) == 1
    # The model reads its call in the form that works, without its own status.
    sent = [m for m in model.payloads[-1]["messages"] if m["role"] == "assistant"][-1]
    assert json.loads(sent["tool_calls"][0]["function"]["arguments"]) == {
        "path": "a.py", "content": 'print("hi")\n'}
    assert "<harness_status>" not in (sent["content"] or "")


async def test_a_real_call_with_a_copied_status_stays_a_call(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, _, row = await run(tmp_path, repo, runtimes, [
        Reply(tool_calls=[call("write_file", {"path": "a.txt", "content": "a"})], content=STATUS),
        Reply(content=f"Done.\n\n{STATUS}")])
    assert row["status"] == "completed" and (repo / "a.txt").read_text() == "a"
    view = runtime.db.list_harness_turns(sid)
    assert [t["content"] for t in view if t["role"] == "assistant"] == [None, "Done."]


async def test_the_form_without_json_runs(tmp_path, repo, runtimes):  # noqa: F811
    unclear = '{"name": "write_file", "arguments": {"path": "a.py", "content": "say(\\"a" + "b")"}}'
    form = ('<function=write_file>\n<parameter=path>\na.py\n</parameter>\n<parameter=content>\n'
            'print("a\\n")\n</parameter>\n</function>')
    runtime, sid, _, row = await run(tmp_path, repo, runtimes, [
        Reply(content=unclear), Reply(content=form), Reply(content="Done.")])
    assert row["status"] == "completed"
    assert (repo / "a.py").read_text() == 'print("a\\n")'
    assert "<function=write_file>" in repair_turns(runtime, sid)[0]["content"]


@pytest.mark.parametrize("schema, shown", [
    (params(["a", "b-c"], a=TEXT), True), (params([]), False), (None, False), ({}, False),
    ({"required": "a"}, False), ({"required": [1]}, False), ({"required": ["a>b"]}, False),
    ({"required": [f"p{i}" for i in range(9)]}, False),
])
def test_the_form_is_shown_when_it_can_be_read_back(schema, shown):
    note = text_call_message(["t"], "its JSON is not valid", native=True, unreadable={"t": schema})
    assert ("<function=t>" in note) == shown
