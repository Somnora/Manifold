"""Phase 119, review round 6: the file tools (app/harness/tools/files.py)
and the diff they show (app/harness/approvals.py).

- conf8: CPU-heavy work on the event loop. A failed edit_file on a large
  file ran difflib over every line on the loop (tens of seconds with the
  whole backend frozen); the line numbers of many matches were counted in
  quadratic time. The work now runs in a worker thread, and the hint has
  a time budget after which it says no hint was computed.
- conf9: file names printed raw. A name holding a newline forged a listing
  entry (glob_files) or a match in another file (grep_search, Python
  engine). Every name the file tools print now uses display_name, git's
  quoting; the structured data keeps the real name.
- conf10: a refusal that told the model to do something that cannot
  succeed. On a case-insensitive disk, a write through "readme.md" to
  README.md was refused at run time with "Call edit_file again; it will
  ask for approval first", and the retry was refused the same way, with
  no card, forever. The refusal now says what is true and what works.

No network, no Docker, no real model.
"""

from __future__ import annotations

import asyncio
import os
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db import Database
from app.harness import checkpoints as ck
from app.harness.approvals import unified_diff
from app.harness.persistence import HarnessStore
from app.harness.tools import ToolRegistry
from app.harness.tools import files as files_mod
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
)
from tests.speed import slowdown

FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False, mcp_specs=[],
                                checkpoints_available=True)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


@pytest.fixture
def store(tmp_path):
    db = Database(str(tmp_path / "harness.db"))
    yield HarnessStore(db)
    db.close()


async def _host(tmp_path: Path, store, files: dict, *, rg_bin="auto") -> SimpleNamespace:
    root = Path(os.path.realpath(make_git_repo(tmp_path / "repo", files)))
    adapter = LocalWorkspaceAdapter(root, rg_bin=rg_bin)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                       store=store)
    return SimpleNamespace(root=root, adapter=adapter, ctx=ctx, rec=rec, store=store)


async def run_tool(ctx, name, args, *, step=1):
    prepared = await FULL.prepare(tool_call(name, args, step_index=step), ctx)
    return prepared, await FULL.execute(prepared, ctx)


async def add_checkpoint(env, step: int) -> dict:
    """Take a real checkpoint and record its row, as the runtime does."""
    session_id = env.ctx.session["id"]
    made = await ck.create_checkpoint(env.adapter, session_id, step)
    row = {"id": f"ckpt_{step:012d}", "session_id": session_id, "step_index": step,
           "git_ref": made["git_ref"], "base_commit": made["base_commit"],
           "commit_sha": made["commit_sha"], "files_changed": made["files_changed"],
           "kind": "auto", "created_at": "2026-12-13T00:00:00Z"}
    env.store.db.add_harness_checkpoint(row)
    return row


class Ticker:
    """A task on the same loop that wakes every 10 ms and records the
    longest stretch it could not run: how long the loop was blocked."""

    def __init__(self):
        self.longest = 0.0
        self._task = None

    async def _tick(self):
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.01)
            now = time.monotonic()
            self.longest = max(self.longest, now - last)
            last = now

    async def __aenter__(self):
        self._task = asyncio.create_task(self._tick())
        await asyncio.sleep(0.02)
        return self

    async def __aexit__(self, *exc):
        # Let the ticker run once more: a block that ended just now is
        # only measured when the ticker wakes after it.
        await asyncio.sleep(0.05)
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass


def _threads_of(monkeypatch, name: str) -> list[int]:
    """The threads that run this function of the file tools, as they come.
    Heavy work belongs in another one than the event loop's, and that can be
    said without a clock."""
    threads, real = [], getattr(files_mod, name)

    def watched(*args, **options):
        threads.append(threading.get_ident())
        return real(*args, **options)
    monkeypatch.setattr(files_mod, name, watched)
    return threads


def _two_letter_lines(count: int, width: int = 198, seed: int = 6) -> list[str]:
    """Random lines over {a, b}: quick_ratio filters none of them, so every
    line costs difflib a full comparison (about 2 ms each)."""
    rng = random.Random(seed)
    return ["".join(rng.choice("ab") for _ in range(width)) for _ in range(count)]


# =============================================================================
# conf8: CPU-heavy work stays off the event loop
# =============================================================================


async def test_a_failed_edit_on_a_large_file_does_not_stall_the_event_loop(
        tmp_path, store, monkeypatch):
    """2,000 two-letter lines took difflib about 4.6 s on the loop before;
    the ticker must keep ticking (no gap over 0.2 s) while it fails."""
    lines = _two_letter_lines(2000)
    env = await _host(tmp_path, store, {"data/seq.txt": "\n".join(lines) + "\n"})
    missing = _two_letter_lines(1, seed=99)[0]
    threads = _threads_of(monkeypatch, "plan_edit")
    async with Ticker() as ticker:
        _, out = await run_tool(env.ctx, "edit_file", {
            "path": "data/seq.txt", "old_text": missing, "new_text": "x"})
    assert out.ok is False
    assert out.text.startswith("Error: old_text was not found in data/seq.txt."), out.text
    assert threads and threading.get_ident() not in threads
    assert ticker.longest < 0.2 * slowdown(), f"the event loop was blocked for {ticker.longest:.2f}s"


def test_the_closest_line_hint_has_a_time_budget_and_says_when_it_ran_out(monkeypatch):
    """Past the budget there is no hint, and the message says so. It never
    says "No line in the file is close to it" for lines it did not compare:
    that would be a stand-in for "we cannot tell"."""
    monkeypatch.setattr(files_mod, "HINT_SECONDS", 0.0)
    content = "\n".join(_two_letter_lines(300)) + "\n"
    started = time.process_time()
    with pytest.raises(files_mod.ToolProblem) as caught:
        files_mod.plan_edit(content, "abba" * 40, "x", replace_all=False, path="seq.txt")
    message = str(caught.value)
    assert "No line in the file is close to it" not in message
    assert "no closest-line hint was computed" in message, message
    assert time.process_time() - started < 0.5


def test_the_hint_still_finds_the_closest_lines_on_ordinary_input():
    """On ordinary input an indentation slip finds
    the line, and an unrelated text says nothing is close."""
    content = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"
    with pytest.raises(files_mod.ToolProblem) as caught:
        files_mod.plan_edit(content, "def sub(a,b):", "x", replace_all=False, path="app.py")
    assert "Lines 4 to 6 of the file are:\n\ndef sub(a, b):\n" in str(caught.value)
    with pytest.raises(files_mod.ToolProblem) as nothing:
        files_mod.plan_edit(content, "zzzzzzzzzzzz", "x", replace_all=False, path="app.py")
    assert "No line in the file is close to it." in str(nothing.value)


def test_match_line_numbers_are_counted_in_one_pass():
    """Each match's line number was counted from the start of the file:
    30,000 matches took 0.8 s and 2 million (a 4 MB file, old_text "a",
    replace_all) would take hours. One pass now."""
    content = "a\n" * 200_000
    started = time.process_time()
    lines = files_mod._match_lines(content, "a", 10**9)
    assert time.process_time() - started < 1.0
    assert lines[:3] == [1, 2, 3] and lines[-1] == 200_000 and len(lines) == 200_000
    # The caller asks only for as many as it reports.
    assert files_mod._match_lines(content, "a", 3) == [1, 2, 3]
    # Same numbers as the plain definition, multi-line needles included.
    sample = "xa\nbxa\nxa\nb\n\nxa\nb"
    for needle in ("xa", "xa\nb", "\n", "b"):
        expected, pos = [], sample.find(needle)
        while pos != -1:
            expected.append(sample.count("\n", 0, pos) + 1)
            pos = sample.find(needle, pos + len(needle))
        assert files_mod._match_lines(sample, needle, 100) == expected, needle


async def test_an_ambiguous_edit_with_many_matches_does_not_stall_the_loop(tmp_path, store):
    env = await _host(tmp_path, store, {"many.txt": "a\n" * 100_000})
    async with Ticker() as ticker:
        _, out = await run_tool(env.ctx, "edit_file", {
            "path": "many.txt", "old_text": "a", "new_text": "b"})
    assert out.text.startswith("Error: old_text matches 100000 places in many.txt "
                               "(lines 1, 2, 3,"), out.text[:200]
    assert ticker.longest < 0.2 * slowdown(), f"the event loop was blocked for {ticker.longest:.2f}s"


def _apply(diff: str, old: str) -> str:
    """Apply a one-file unified diff to `old` (enough of `patch` for these
    tests): every context and removed line is checked against `old`, and
    git's "No newline at end of file" marker is honoured."""
    from app.harness.approvals import _diff_lines

    old_lines = _diff_lines(old)
    rows = diff.split("\n")
    out: list[str] = []
    at, index = 0, 2                            # past the --- and +++ lines
    while index < len(rows) and rows[index]:
        header = rows[index]
        assert header.startswith("@@ -"), header
        first = header[4:].split(" ")[0].split(",")
        empty = len(first) == 2 and first[1] == "0"
        start = int(first[0]) - (0 if empty else 1)
        out += old_lines[at:start]
        at = start
        index += 1
        while index < len(rows) and rows[index] and not rows[index].startswith("@@"):
            mark, text = rows[index][0], rows[index][1:] + "\n"
            index += 1
            if index < len(rows) and rows[index] == "\\ No newline at end of file":
                text = text[:-1]
                index += 1
            if mark in " -":
                assert old_lines[at] == text, (at, old_lines[at], text)
                at += 1
            if mark in " +":
                out.append(text)
    out += old_lines[at:]
    return "".join(out)


def _repeated_tokens(count: int, seed: int) -> str:
    """Short lines from 110 tokens, each repeated just under difflib's
    "popular" cut (1%): the slowest kind of input for its matcher."""
    rng = random.Random(seed)
    tokens = [f"t{n:03d}" for n in range(110)]
    return "".join(rng.choice(tokens) + "\n" for _ in range(count))


def test_a_diff_of_large_texts_takes_linear_time_and_is_exact():
    """100,000 such lines on each side took difflib 15 s (a 4 MB file: far
    longer), in prepare and again in run. Above DIFF_MATCH_MAX_LINES the
    diff is built in one pass; it still turns the old text into the new."""
    old, new = _repeated_tokens(100_000, 1), _repeated_tokens(100_000, 2)
    started = time.process_time()
    diff = unified_diff("big.txt", old, new)
    assert time.process_time() - started < 2.0
    assert _apply(diff, old) == new


def test_the_linear_diff_matches_difflib_where_both_apply(monkeypatch):
    """One changed line, one inserted block, a deletion at the start, a
    change at the very end without a final newline, a new file: the same
    text as difflib's, so the switch changes nothing a reader sees for a
    plain edit."""
    from app.harness import approvals

    base = "".join(f"line {n}\n" for n in range(1, 31))
    cases = [
        (base, base.replace("line 10\n", "line ten\n")),
        (base, base.replace("line 20\n", "line 20\nnew a\nnew b\n")),
        (base, base.replace("line 1\nline 2\n", "")),
        (base + "last", base + "final"),
        (None, "a\nb\n"),
        (base, base),
    ]
    expected = [unified_diff("f.txt", old, new) for old, new in cases]
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    for (old, new), want in zip(cases, expected):
        got = unified_diff("f.txt", old, new)
        assert got == want, (old, new, got, want)
        if old is not None and got:
            assert _apply(got, old) == new


def test_the_linear_diff_is_exact_on_random_edits(monkeypatch):
    from app.harness import approvals

    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    rng = random.Random(7)
    for _ in range(300):
        old_lines = [rng.choice("abc") for _ in range(rng.randrange(0, 12))]
        new_lines = [rng.choice("abcd") for _ in range(rng.randrange(0, 12))]
        old = "\n".join(old_lines) + rng.choice(["", "\n"])
        new = "\n".join(new_lines) + rng.choice(["", "\n"])
        diff = unified_diff("f.txt", old, new)
        if old == new:
            assert diff == ""
            continue
        assert _apply(diff, old) == new, (old, new, diff)


async def test_rewriting_a_large_file_does_not_stall_the_event_loop(
        tmp_path, store, monkeypatch):
    """write_file's diff, in prepare and again in run, took difflib 15 s
    on the loop for 100,000 short repeated lines."""
    env = await _host(tmp_path, store, {"big.txt": _repeated_tokens(100_000, 1)})
    new = _repeated_tokens(100_000, 2)
    threads = _threads_of(monkeypatch, "file_diff")
    async with Ticker() as ticker:
        _, out = await run_tool(env.ctx, "write_file", {"path": "big.txt", "content": new})
    assert out.ok is True, out.text[:300]
    assert (env.root / "big.txt").read_text() == new
    assert len(threads) == 2 and threading.get_ident() not in threads
    assert ticker.longest < 0.2 * slowdown(), f"the event loop was blocked for {ticker.longest:.2f}s"


async def test_a_write_works_out_its_diff_before_it_writes(tmp_path, store, monkeypatch):
    """After the write there is no await left in write_file or edit_file,
    so an interrupt cannot land between a write that happened and the
    result that says so. Every diff is made while the old bytes are still
    on disk."""
    env = await _host(tmp_path, store, {"a.txt": "one\ntwo\n"})
    seen: list[str] = []
    real_diff = files_mod.file_diff

    def watching(path, old, new, **options):
        seen.append((env.root / "a.txt").read_text())
        return real_diff(path, old, new, **options)

    monkeypatch.setattr(files_mod, "file_diff", watching)
    _, wrote = await run_tool(env.ctx, "write_file", {"path": "a.txt",
                                                      "content": "one\nTWO\n"})
    assert wrote.ok is True and "+TWO" in wrote.text
    assert seen == ["one\ntwo\n", "one\ntwo\n"]       # prepare, then run
    seen.clear()
    _, edited = await run_tool(env.ctx, "edit_file", {"path": "a.txt", "old_text": "one",
                                                      "new_text": "ONE"})
    assert edited.ok is True and "+ONE" in edited.text
    assert seen == ["one\nTWO\n", "one\nTWO\n"]


# =============================================================================
# conf9: every printed file name uses display_name
# =============================================================================


async def _newline_names(tmp_path, store, *, rg_bin="auto"):
    """src/app.py holds x = 1; `zz\\nsrc/secrets.py` and `yy\\nsrc/app.py`
    hold the needle. Read as raw text, they forge src/secrets.py (which
    does not exist) and a needle in src/app.py (which holds none)."""
    env = await _host(tmp_path, store, {"src/app.py": "x = 1\n"}, rg_bin=rg_bin)
    for folder, name, text in (("zz\nsrc", "secrets.py", "NEEDLE = 1\n"),
                               ("yy\nsrc", "app.py", "NEEDLE = 2\n")):
        (env.root / folder).mkdir()
        (env.root / folder / name).write_text(text)
    return env


def _forged(text: str) -> list[str]:
    """Lines of a tool's text that name src/app.py or src/secrets.py as if
    they were files: the forgery a newline in a name makes."""
    return [line for line in text.split("\n")
            if line.startswith(("src/secrets.py", "src/app.py:1: NEEDLE"))]


async def test_glob_files_lists_a_name_with_a_newline_quoted(tmp_path, store):
    env = await _newline_names(tmp_path, store)
    _, out = await run_tool(env.ctx, "glob_files", {"pattern": "**/*.py"})
    assert out.ok is True
    # Sorted by the real names; each odd one listed as git lists it.
    assert out.text.split("\n") == ["src/app.py", '"yy\\nsrc/app.py"',
                                    '"zz\\nsrc/secrets.py"'], out.text
    assert _forged(out.text) == [], out.text
    assert out.data["count"] == 3


async def test_grep_search_with_the_python_engine_quotes_the_file_part(tmp_path, store):
    env = await _newline_names(tmp_path, store, rg_bin=None)
    _, out = await run_tool(env.ctx, "grep_search", {"pattern": "NEEDLE"})
    assert out.ok is True and out.data["engine"] == "python", out.data
    assert _forged(out.text) == [], out.text
    assert '"yy\\nsrc/app.py":1: NEEDLE = 2' in out.text.split("\n"), out.text
    assert '"zz\\nsrc/secrets.py":1: NEEDLE = 1' in out.text.split("\n"), out.text


async def test_write_and_edit_results_and_the_card_quote_the_name(tmp_path, store):
    env = await _host(tmp_path, store, {"README.md": "hi\n"})
    name = "zz\nsrc/secrets.py"
    _, created = await run_tool(env.ctx, "write_file", {"path": name, "content": "A\n"})
    assert created.ok is True, created.text
    assert created.text == 'Created "zz\\nsrc/secrets.py" (1 line)'
    assert created.data["path"] == name           # the data keeps the real name
    _, wrote = await run_tool(env.ctx, "write_file", {"path": name, "content": "B\n"})
    assert wrote.text.startswith('Wrote "zz\\nsrc/secrets.py":\n'), wrote.text
    assert _forged(wrote.text) == [] and "\n+++ src/secrets.py" not in wrote.text
    assert '+++ "b/zz\\nsrc/secrets.py"' in wrote.text, wrote.text
    _, same = await run_tool(env.ctx, "write_file", {"path": name, "content": "B\n"})
    assert same.text == ('"zz\\nsrc/secrets.py" already had exactly this content; '
                         'nothing changed')
    _, edited = await run_tool(env.ctx, "edit_file", {
        "path": name, "old_text": "B", "new_text": "C"})
    assert edited.text.startswith('Edited "zz\\nsrc/secrets.py": replaced 1 occurrence'), \
        edited.text
    assert edited.data["path"] == name
    _, missed = await run_tool(env.ctx, "edit_file", {
        "path": name, "old_text": "nothing like it", "new_text": "D"})
    assert missed.text.startswith('Error: old_text was not found in "zz\\nsrc/secrets.py".')
    # The approval card lists the name the same way.
    env.ctx.session["gated_classes"] = ["file_write"]
    prepared = await FULL.prepare(tool_call("write_file", {"path": name, "content": "E\n"}),
                                  env.ctx)
    assert prepared.preview["path"] == '"zz\\nsrc/secrets.py"', prepared.preview
    assert '--- "a/zz\\nsrc/secrets.py"' in prepared.preview["diff"]


async def test_read_file_errors_quote_the_name(tmp_path, store):
    env = await _host(tmp_path, store, {"README.md": "hi\n"})
    _, out = await run_tool(env.ctx, "read_file", {"path": "zz\nsrc/secrets.py"})
    assert out.text == 'Error: "zz\\nsrc/secrets.py" does not exist', out.text
    (env.root / "empty\nfile").write_text("")
    _, empty = await run_tool(env.ctx, "read_file", {"path": "empty\nfile"})
    assert empty.text == '"empty\\nfile" is empty.', empty.text
    assert empty.data["path"] == "empty\nfile"


def test_a_diff_splits_lines_at_newlines_only():
    """splitlines() also breaks at U+2028, a form feed or a lone CR, which
    are ordinary characters inside a line: the diff then claimed "No
    newline at end of file" in the middle of a file. git splits at \\n."""
    diff = unified_diff("f.txt", "a\u2028b\nc\rd\nkeep\n", "a\u2028b\nc\rd\nchanged\n")
    assert "No newline at end of file" not in diff, diff
    assert "-keep\n+changed\n" in diff
    assert " a\u2028b\n c\rd\n" in diff
    # A real missing final newline still gets git's marker.
    assert "\\ No newline at end of file" in unified_diff("f.txt", "a\n", "a\nb")


# =============================================================================
# conf10: a refusal never promises what the next call will not do
# =============================================================================


def _case_insensitive(folder: Path) -> bool:
    probe = folder / "CaseProbe.tmp"
    probe.write_text("")
    try:
        return (folder / "caseprobe.tmp").exists()
    finally:
        probe.unlink()


async def test_a_write_through_another_letter_case_is_refused_with_advice_that_works(
        tmp_path, store):
    """macOS's default disk: readme.md opens README.md, but the step's
    checkpoint holds the file as README.md only. The refusal names the
    spelling the checkpoint holds, and using it works. (Round 7: the
    refusal used to say "use the disk's spelling"; after a case-only
    rename git did not notice, the disk's spelling is the one refused, so
    the advice now names the checkpoint's spelling instead.)"""
    if not _case_insensitive(tmp_path):
        pytest.skip("this file system tells letter case apart")
    env = await _host(tmp_path, store, {"README.md": "hello\n"})
    prepared = await FULL.prepare(tool_call("edit_file", {
        "path": "readme.md", "old_text": "hello", "new_text": "hello world"}), env.ctx)
    assert prepared.error is None and prepared.approval_class is None
    await add_checkpoint(env, 1)            # the runtime takes it after prepare
    out = await FULL.execute(prepared, env.ctx)
    assert out.ok is False
    assert "letter case" in out.text, out.text
    assert "holds this file as README.md" in out.text and "Use the name README.md" in out.text, out.text
    # It never promises a card the next call would not show.
    assert "it will ask for approval first" not in out.text, out.text
    assert (env.root / "README.md").read_text() == "hello\n"
    # The advice works: the name the checkpoint holds, in the next step.
    retry = await FULL.prepare(tool_call("edit_file", {
        "path": "README.md", "old_text": "hello", "new_text": "hello world"},
        step_index=2), env.ctx)
    await add_checkpoint(env, 2)
    done = await FULL.execute(retry, env.ctx)
    assert done.ok is True, done.text
    assert (env.root / "README.md").read_text() == "hello world\n"


async def test_the_refusal_says_what_the_next_call_really_does(tmp_path, store):
    """conf11's case: .env was ignored when the step's checkpoint was
    taken, and an earlier call un-ignored it. Called again in the next
    step, the write is judged again and RUNS without a card, because that
    step's checkpoint holds .env: the old "it will ask for approval first"
    was false. The new sentence says it asks only if a rollback still
    could not undo it."""
    env = await _host(tmp_path, store, {"README.md": "hi\n", ".gitignore": "\n"})
    (env.root / ".env").write_text("SECRET=1\n")
    prepared = await FULL.prepare(tool_call("write_file", {
        "path": ".env", "content": "SECRET=2\n"}), env.ctx)
    assert prepared.approval_class is None
    (env.root / ".gitignore").write_text(".env\n")
    await add_checkpoint(env, 1)
    (env.root / ".gitignore").write_text("\n")
    out = await FULL.execute(prepared, env.ctx)
    assert out.ok is False and "was not written" in out.text
    promise = "will ask for approval first if a rollback still could not undo it"
    assert promise in out.text, out.text
    again = await FULL.prepare(tool_call("write_file", {
        "path": ".env", "content": "SECRET=2\n"}, step_index=2), env.ctx)
    assert again.approval_class is None          # no card: it is undoable now
    await add_checkpoint(env, 2)
    done = await FULL.execute(again, env.ctx)
    assert done.ok is True, done.text
    assert (env.root / ".env").read_text() == "SECRET=2\n"


async def test_grep_never_tells_the_model_to_raise_max_results_past_its_maximum(
        tmp_path, store):
    env = await _host(tmp_path, store, {"many.txt": "needle\n" * 600})
    _, top = await run_tool(env.ctx, "grep_search", {"pattern": "needle",
                                                     "max_results": 500})
    assert top.data["truncated"] is True
    assert "raise max_results" not in top.text, top.text[-200:]
    assert top.text.endswith("[stopped at 500 matches; narrow the pattern, path or glob]")
    _, low = await run_tool(env.ctx, "grep_search", {"pattern": "needle",
                                                     "max_results": 10})
    assert low.text.endswith("[stopped at 10 matches; narrow the pattern, path or glob, "
                             "or raise max_results]")
