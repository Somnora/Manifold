"""Phase 119, review round 16: regression tests for the runtime fixer's findings.

- confirmed[1]: a free `type NAME` printed the whole body of a shell
  function. On a GPU box and in Docker the command runs in a login shell,
  so every function the box's profile defines (a wrapper holding a token,
  say) was printed with no approval card, while `cat ~/.bash_profile` and
  `declare -f` ask. Class: a read-only builtin that prints shell state
  defined outside the workspace. `type` is now read-only only as
  `type -t NAME` (prints a kind) or `type -P NAME` (prints a path).
- contested[1] (decision): the reply-size bound had no ceiling. At the
  highest max_output_tokens the routes accept it was 134,217,728
  characters, and storing a cut reply that size blocked the event loop for
  seconds and used about 1 GB. The bound now has an absolute ceiling.
- contested[2] (decision): a fork copied its parent's gated_classes, so a
  fork made after the admin re-gated a class (gpu_spend) ran without that
  card. A fork now gates the union of its parent's classes and the
  current config's.

No network, no Docker, no real cloud, no real model. The "remote" side is
LocalBashConnection: local bash against a temp dir with a fake HOME.
"""

from __future__ import annotations

import asyncio
import subprocess
import time

import pytest

from app.harness import runtime as runtime_module
from app.harness.risk import classify
from tests.harness_support import (
    Reply,
    ScriptedModel,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_session,
    wait_run_end,
)
from tests.test_harness_r1_runtime import ADMIN, OPERATOR, runtimes  # noqa: F401  (fixture)
from tests.test_harness_r2_workspace import remote_adapter
from tests.test_harness_r5_workspace import REMOTE_REGISTRY, _shell, assert_asks, assert_free, real
from tests.test_harness_r15_runtime import FloodModel, assistant_turns

SID = "hs_r16rt"


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


# == confirmed[1]: `type` never prints a definition without asking ===============================

CANARY = "hf_PROFILECANARY123"
PROFILE = f'hf() {{ HF_TOKEN={CANARY} huggingface-cli "$@"; }}\n'


@pytest.mark.parametrize("command", [
    "type hf",            # the finding: prints the function's body
    "type",               # no name: nothing to say, and no reason to allow it
    "type -p hf",         # path only, but not on the list: kept small
    "type -a hf",         # every definition
    "type -f hf",         # skips functions, still prints an alias
    "type -ta hf",        # a letter off the list in a cluster
    "type -type hf",      # bash reads -type as -t; not spelled that way here
    "type --help",
    "type hf -t",         # bash reads options only before the first name
    "type -- -t",         # -- ends the options: -t is a name
    "type - hf",          # a lone - is a name, not an option
    "type '' -t hf",
    "type -P ~/bin/x",    # the tilde rule still applies
])
def test_conf1_type_that_can_print_a_definition_is_not_read_only(command):
    result = classify(command)
    assert result.level != "read_only", (command, result)


@pytest.mark.parametrize("command", [
    "type -t hf",
    "type -P python3",
    "type -tP python3",
    "type -t -P python3 hf",
    "type -t -- hf",
    "type -t hf ls cd",
])
def test_conf1_type_that_prints_only_a_kind_or_a_path_stays_read_only(command):
    result = classify(command)
    assert result.level == "read_only", (command, result)
    assert result.path_operands == []


def test_conf1_every_read_only_type_form_prints_no_definition_in_real_bash(tmp_path):
    """Checked against bash itself, not against what we think bash does:
    with a function and an alias defined, every `type` form the classifier
    lets run unasked prints neither body."""
    forms = ["type hf", "type -t hf", "type -P hf", "type -tP hf", "type -Pt hf",
             "type -t -P hf", "type -P -t hf", "type -t -- hf", "type -t hf hf",
             "type -t hf -a", "type -P hf -f", "type hf -t", "type -- hf", "type -p hf",
             "type -a hf", "type -ta hf", "type -at hf", "type -t pushit", "type pushit"]
    setup = (f"shopt -s expand_aliases; {PROFILE.strip()}\n"
             "alias pushit='echo ALIASCANARY456'\n")
    free = [form for form in forms if classify(form).level == "read_only"]
    assert "type -t hf" in free and "type hf" not in free   # the test is not vacuous
    for form in free:
        out = subprocess.run(["bash", "-c", setup + form], capture_output=True, text=True,
                             timeout=20)
        assert CANARY not in out.stdout + out.stderr, form
        assert "ALIASCANARY456" not in out.stdout + out.stderr, form


async def _run_remote(tmp_path, command: str):
    root = real(make_git_repo(tmp_path / "remote-root", {"README.md": "hello\n"}))
    adapter, conn = remote_adapter(root, tmp_path)
    (conn.home / ".bash_profile").write_text(PROFILE)
    session = tool_session(session_id=SID, sandbox="remote", workspace_kind="remote_gpu")
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "scratch", session=session)
    prepared = await _shell(REMOTE_REGISTRY, ctx, command)
    return prepared, ctx


async def test_conf1_type_of_a_profile_function_asks_on_a_gpu_box(tmp_path):
    prepared, _ = await _run_remote(tmp_path, "type hf")
    # Before the fix: read_only, no card, and the body (token included) came back.
    assert_asks(prepared)


async def test_conf1_type_t_runs_free_on_a_gpu_box_and_prints_only_the_kind(tmp_path):
    prepared, ctx = await _run_remote(tmp_path, "type -t hf")
    assert_free(prepared)
    output = await REMOTE_REGISTRY.execute(prepared, ctx)
    assert "function" in output.text, output.text
    assert CANARY not in output.text, output.text


# == contested[1]: the reply-size bound has an absolute ceiling ===================================


def test_cont1_the_bound_has_a_ceiling():
    ceiling = runtime_module.REPLY_STREAM_MAX_CHARS
    assert ceiling == 32768 * runtime_module.REPLY_STREAM_CHARS_PER_TOKEN
    # Unchanged up to max_tokens 32768 ...
    for max_tokens in (1, 2048, 16384, 32768):
        assert runtime_module.reply_stream_limit(max_tokens) == max(
            runtime_module.REPLY_STREAM_MIN_CHARS,
            max_tokens * runtime_module.REPLY_STREAM_CHARS_PER_TOKEN)
    # ... and never more than the ceiling above it (the routes accept 262144).
    for max_tokens in (32769, 65536, 262144, 10**9):
        assert runtime_module.reply_stream_limit(max_tokens) == ceiling


class BigWindowFlood(FloodModel):
    """A server that reports a window large enough for max_tokens 262144
    to be sent unchanged, and then ignores it."""

    async def model_info(self, port):
        return {"object": "list", "data": [{"id": "flood", "object": "model",
                                            "max_model_len": 1_000_000}]}


# The longest the event loop may be held by one big reply, in seconds of CPU
# time. A reply at the ceiling takes 0.3 to 0.9 on a laptop, idle and busy;
# without the ceiling a flood takes 2.3 there, and more on a CI runner.
MAX_GAP = 2.0


async def _flood_gap(tmp_path, runtimes, model):  # noqa: F811
    """Run one reply of `model` and measure the longest gap between two
    turns of a ticker on the event loop.

    The gap is the CPU time this process used, not the time that passed. On
    a busy machine much of a gap is waiting for a turn on the CPU, which
    says nothing about the code: measured by the clock, the same reply took
    0.3 s alone and 1.7 s with four test runs side by side."""
    runtime = runtimes(tmp_path, model)
    gaps: list[float] = []
    stop = False

    async def ticker():
        last = time.process_time()
        while not stop:
            await asyncio.sleep(0.02)
            now = time.process_time()
            gaps.append(now - last)
            last = now

    task = asyncio.ensure_future(ticker())
    view = await runtime.create_session({"model": "flood", "workspace_kind": "none",
                                         "max_output_tokens": 262144}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "hi", **ADMIN)
    row = await wait_run_end(runtime, sid)
    stop = True
    await task
    return runtime, sid, row, max(gaps)


async def test_cont1_a_flood_at_the_highest_max_tokens_is_cut_at_the_ceiling(tmp_path, runtimes):  # noqa: F811
    model = BigWindowFlood(chunks=2000, size=100_000)
    runtime, sid, row, gap = await _flood_gap(tmp_path, runtimes, model)
    ceiling = runtime_module.REPLY_STREAM_MAX_CHARS
    assert row["status"] == "failed"
    assert f"bound of {ceiling} characters" in row["last_error"]
    (turn,) = assistant_turns(runtime, sid)
    # Before the fix: 134,000,000 characters kept and a 2.5 s gap.
    assert len(turn["content"]) <= ceiling
    assert model.sent <= ceiling // 100_000 + 2
    assert gap < MAX_GAP, gap


async def test_cont1_a_reply_that_finishes_under_the_ceiling_is_kept_whole(tmp_path, runtimes):  # noqa: F811
    """The other path a big reply takes: it finishes before the bound, so
    it is stored as an ordinary reply. The ceiling bounds that one too."""
    model = BigWindowFlood(chunks=150, size=100_000)       # 15 MB, then a finish
    runtime, sid, row, gap = await _flood_gap(tmp_path, runtimes, model)
    assert (row["status"], row["status_reason"]) == ("completed", None)
    (turn,) = assistant_turns(runtime, sid)
    assert len(turn["content"]) == 150 * 100_000
    assert "reply_size_limit" not in turn["meta"]
    assert gap < MAX_GAP, gap


# == contested[2]: a fork gates at least what its parent and the current config gate =============

OLD_GATES = ("shell_mutating", "shell_destructive", "external_mcp_write")
NEW_GATES = ("gpu_spend", "shell_mutating", "shell_destructive", "external_mcp_write")


async def _parent_then_restart(tmp_path, runtimes, *, old, new, request=None):  # noqa: F811
    first = runtimes(tmp_path, ScriptedModel([Reply(content="hello")]), gated_classes=old)
    body = {"model": "scripted", "workspace_kind": "none"}
    if request is not None:
        body["gated_classes"] = request
    view = await first.create_session(body, **OPERATOR)
    sid = view["id"]
    await first.send_message(sid, "hi", **OPERATOR)
    await wait_run_end(first, sid)
    await first.stop()
    # The admin changes harness.gated_classes and restarts the backend.
    second = runtimes(tmp_path, ScriptedModel([]), db=first.db, gated_classes=new)
    return second, sid


async def test_cont2_a_fork_takes_a_gate_the_config_added_since_the_parent(tmp_path, runtimes):  # noqa: F811
    runtime, sid = await _parent_then_restart(tmp_path, runtimes, old=OLD_GATES, new=NEW_GATES)
    assert "gpu_spend" not in runtime.db.get_harness_session(sid)["gated_classes"]
    forked = await runtime.fork(sid, 1, **OPERATOR)
    gated = runtime.db.get_harness_session(forked["session"]["id"])["gated_classes"]
    # Before the fix: the parent's set, with no gpu_spend.
    assert gated == list(NEW_GATES)
    assert forked["session"]["gated_classes"] == list(NEW_GATES)
    # The parent keeps its own set for its life.
    assert runtime.db.get_harness_session(sid)["gated_classes"] == list(OLD_GATES)


async def test_cont2_a_fork_keeps_every_gate_its_parent_had(tmp_path, runtimes):  # noqa: F811
    # The config now gates only shell_destructive. The parent's set (the
    # old config's, plus gpu_spend it asked for) all stays on the fork,
    # with the new config's class added: the union, never less.
    runtime, sid = await _parent_then_restart(
        tmp_path, runtimes, old=NEW_GATES, new=("shell_destructive",), request=["gpu_spend"])
    parent = runtime.db.get_harness_session(sid)["gated_classes"]
    forked = await runtime.fork(sid, 1, **OPERATOR)
    gated = runtime.db.get_harness_session(forked["session"]["id"])["gated_classes"]
    assert set(gated) == set(parent) | {"shell_destructive"}
    assert set(parent) <= set(gated)


async def test_cont2_an_unchanged_config_gives_the_fork_its_parents_set(tmp_path, runtimes):  # noqa: F811
    runtime, sid = await _parent_then_restart(tmp_path, runtimes, old=OLD_GATES, new=OLD_GATES)
    forked = await runtime.fork(sid, 1, **OPERATOR)
    assert runtime.db.get_harness_session(forked["session"]["id"])["gated_classes"] == list(
        OLD_GATES)
