"""Phase 119, review round 2: regressions for the shell risk classifier.

Each section names the round-2 finding it pins:

- conf0 (blocker): bash removes a backslash-newline before it reads on, so
  `$\\<newline>(cmd)` is `$(cmd)`. The scanner read a literal `$` and ran
  nothing through the analyser, so `echo "$\\<newline>(touch X)"` was
  read_only and ran unasked on the host.
- cont0: classify() re-analysed the whole command at every nesting level
  (bash 3.2 vs bash 5 readings, and `sh -c "$(...)"` scripts), which took
  seconds on one 16 KB command and froze the backend's event loop.
- conf8 (classifier half): `cmd &` starts a background job that outlives
  the call; it was read_only.

On top of the fixes, classify() has a FAIL-SAFE syntax gate: read_only (and
build_test) can only come from a conservative subset of shell syntax. A
differential fuzz against the real /bin/bash checks the whole thing: any
command bash runs with an effect must never be read_only.

Nothing here uses the network, Docker or a real model. Every command that
runs under bash runs in a temp folder with a PATH of marker shims only.
"""

from __future__ import annotations

import os
import random
import shlex
import stat
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db import Database
from app.harness import risk
from app.harness.persistence import HarnessStore
from app.harness.risk import RISKS, classify
from app.harness.tools import ToolRegistry
from app.harness.tools import shell as shell_tool
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    isolate_home,
    make_git_repo,
    make_tool_context,
    remote_test_adapter,
    tool_call,
)
from tests.speed import slowdown

BSNL = "\\\n"  # a backslash-newline line continuation
FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False, mcp_specs=[],
                                checkpoints_available=True)
REMOTE = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                  mcp_specs=[], checkpoints_available=True)


def at_least(level: str, floor: str) -> bool:
    return RISKS.index(level) >= RISKS.index(floor)


# == conf0: a line continuation after $ no longer hides a command ==========================

# Each of these runs something bash sees and the old scanner did not.
CONTINUATION_BYPASSES = [
    'echo "$' + BSNL + '(touch PWNED)"',
    'cat "a$' + BSNL + '(touch M)b"',
    'printf "%s" "$' + BSNL + '(touch M)"',
    'wc -c "$' + BSNL + '(touch M)"',
    'echo "$' + BSNL + BSNL + '(touch M)"',
    "echo $" + BSNL + "(touch M)",
    "rg $" + BSNL + "'--pre=sh' top notes.txt",  # bash: $'--pre=sh', an rg option
    "grep $" + BSNL + "'-r' ghp_ .",  # bash: grep -r, which walks into .git
    "echo $" + BSNL + "{x}",
    "echo $" + BSNL + "HOME",
    'echo "$' + BSNL + 'HOME"',
    "echo $" + BSNL + '"x"',
    "cat <" + BSNL + "(touch M)",
    "pytest \"$" + BSNL + "(touch M)\"",  # build_test runs free in Docker: same hole
]


@pytest.mark.parametrize("command", CONTINUATION_BYPASSES)
def test_a_continuation_after_dollar_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


# (command with continuations, the same command as bash reads it). The
# scanner must read the first exactly like the second, so its level is at
# least the joined command's level (it can be higher: a continuation alone
# keeps a command from being read_only).
JOINED_LIKE_BASH = [
    ('echo "$' + BSNL + '(rm -rf x)"', 'echo "$(rm -rf x)"'),
    ("echo $" + BSNL + "(rm -rf x)", "echo $(rm -rf x)"),
    ('echo "$' + BSNL + BSNL + '(rm -rf x)"', 'echo "$(rm -rf x)"'),
    ("echo ${x:-$" + BSNL + "(rm -rf y)}", "echo ${x:-$(rm -rf y)}"),
    ("echo $" + BSNL + "{x:-$(rm -rf y)}", "echo ${x:-$(rm -rf y)}"),
    ("echo ${" + BSNL + "x:-$(rm -rf y)}", "echo ${x:-$(rm -rf y)}"),
    ("true &" + BSNL + "& rm -rf x", "true && rm -rf x"),
    ("false |" + BSNL + "| rm -rf x", "false || rm -rf x"),
    ("cat <" + BSNL + "(rm -rf x)", "cat <(rm -rf x)"),
    ("cat >" + BSNL + "(rm -rf x)", "cat >(rm -rf x)"),
    ("cat <" + BSNL + "<EOF\n'\nEOF\nrm -rf x\n'", "cat <<EOF\n'\nEOF\nrm -rf x\n'"),
    ("cat << " + BSNL + " EOF\n'\nEOF\nrm -rf x\n'", "cat << EOF\n'\nEOF\nrm -rf x\n'"),
    ("X" + BSNL + "=1 rm -rf y", "X=1 rm -rf y"),
    ("echo $(cat <" + BSNL + "(rm -rf x))", "echo $(cat <(rm -rf x))"),
    ('echo $(echo "$' + BSNL + '(rm -rf x)")', 'echo $(echo "$(rm -rf x)")'),
    ("cat <<EOF\n$" + BSNL + "(rm -rf x)\nEOF", "cat <<EOF\n$(rm -rf x)\nEOF"),
    ('echo `echo "$' + BSNL + '(rm -rf x)"`', 'echo `echo "$(rm -rf x)"`'),
    ("echo $(" + BSNL + "(1+2)); rm -rf x", "echo $((1+2)); rm -rf x"),
    # bash 3.2 (probed): inside $( ), a comment runs on across a
    # continuation, so `)` on the joined line does not close it, and the rm
    # on the line after runs INSIDE the substitution.
    ("echo $(echo #" + BSNL + ") '\nrm -rf x\n)", "echo $(echo #) '\nrm -rf x\n)"),
    # bash 3.2 (probed): `#` right after a continuation that follows a word
    # is not a comment; the `)` closes and the rm runs.
    ("echo $(ls" + BSNL + "#) ; rm -rf x\n)", "echo $(ls#) ; rm -rf x\n)"),
]


@pytest.mark.parametrize("command,joined", JOINED_LIKE_BASH)
def test_continuations_are_read_like_bash_reads_them(command, joined):
    result, alone = classify(command), classify(joined)
    assert at_least(result.level, "mutating"), (command, result)
    assert RISKS.index(result.level) >= RISKS.index(alone.level), (command, result, alone)


def test_continuation_destructive_cases_are_destructive():
    # The joined reading finds what really runs, not just "mutating".
    for command in ('echo "$' + BSNL + '(rm -rf x)"', "true &" + BSNL + "& rm -rf x",
                    "X" + BSNL + "=1 rm -rf y",
                    "echo $(echo #" + BSNL + ") '\nrm -rf x\n)"):
        assert classify(command).level == "destructive", command


def test_a_quoted_here_document_keeps_its_continuations_as_text():
    # A quoted delimiter: bash prints `$\<newline>(id)` as is (probed).
    result = classify("cat <<'EOF'\n$" + BSNL + "(rm -rf x)\nEOF")
    assert result.level == "mutating", result


# == The fail-safe syntax gate ==============================================================


def test_backslash_newline_is_outside_the_read_only_subset():
    result = classify("ls " + BSNL + "  -la")
    assert result.level == "mutating", result
    assert any("backslash-newline" in reason for reason in result.reasons), result.reasons
    # The comment after a continuation is still a comment: nothing to escalate.
    assert classify("ls " + BSNL + "# rm -rf x\n").level == "mutating"
    # And a continuation never hides what really runs.
    assert classify("ls " + BSNL + "-la; rm -rf x").level == "destructive"


@pytest.mark.parametrize("command,what", [
    ("ls\r", "carriage return"),
    ("ls -la\r\nwc -l f", "carriage return"),
    ("cat f\x00", "NUL"),
    ("echo \x1b[31mred", "control character"),
    ("cat f\x7f", "control character"),
    ("echo \x85", "control character"),
    ("echo \x0b", "control character"),
    ("cat \udc80", "not valid Unicode"),
])
def test_control_characters_are_outside_the_read_only_subset(command, what):
    result = classify(command)
    assert result.level == "mutating", (command, result)
    assert any(what in reason for reason in result.reasons), (command, result.reasons)


def test_a_nul_byte_never_hides_a_destructive_command():
    # Before: any NUL returned "mutating" without analysing the rest.
    assert classify("rm -rf x\x00").level == "destructive"
    assert classify("ls\x00; rm -rf x").level == "destructive"
    assert classify("r\x00m -rf x").level == "destructive"  # a transport that drops NULs


@pytest.mark.parametrize("command", [
    "echo $'a'",
    'echo $"a"',
    "grep $'\\x2dr' x .",
    "cat $'f'",
    "ls; echo $'a'",
])
def test_ansi_c_and_locale_quoting_are_outside_the_read_only_subset(command):
    result = classify(command)
    assert result.level == "mutating", (command, result)
    assert any("$'...'" in reason for reason in result.reasons), result.reasons


def test_dollar_quote_inside_double_quotes_is_plain_text():
    # bash prints "$'a'" literally (probed): no ANSI-C quoting there.
    assert classify("echo \"$'a'\"").level == "read_only"
    assert classify("grep -n 'return$' f").level == "read_only"
    assert classify('grep -n "x$" f').level == "read_only"


@pytest.mark.parametrize("command", [
    "ls &",
    "jq '\"MARK\" as $m | last(range(1e15))' x.json >/dev/null 2>&1 &",
    "cat f & wc -l f",
    "cat /dev/zero &",
    "echo $(ls &)",
    "ls &\nwc -l f",
])
def test_a_background_job_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)
    assert any("background" in reason for reason in result.reasons), (command, result.reasons)


@pytest.mark.parametrize("command", [
    "ls && wc -l f",
    "ls &>/dev/null",
    "ls >/dev/null 2>&1",
    "cat f 1>&2",
    "grep -n '&' f",
    "echo 'a & b'",
    "echo a\\&b",
])
def test_ampersands_that_are_not_background_jobs_stay_read_only(command):
    assert classify(command).level == "read_only", command


def test_a_long_command_is_outside_the_read_only_subset():
    long_ls = "ls " + "a " * (risk.READ_ONLY_MAX_CHARS // 2)
    assert len(long_ls) > risk.READ_ONLY_MAX_CHARS
    result = classify(long_ls)
    assert result.level == "mutating", result.reasons
    assert any("characters" in reason for reason in result.reasons), result.reasons
    # Still analysed in full: what really runs is found.
    assert classify(long_ls + "; rm -rf x").level == "destructive"
    # Just under the cap it is read_only as before.
    short = "ls " + "a " * ((risk.READ_ONLY_MAX_CHARS - 3) // 2)
    assert len(short) <= risk.READ_ONLY_MAX_CHARS
    assert classify(short).level == "read_only"


def test_a_command_over_the_analysis_cap_is_treated_as_destructive():
    command = "ls " + "a" * risk.ANALYSE_MAX_CHARS
    result = classify(command)
    assert result.level == "destructive", result
    assert "too long to analyse" in result.reasons[0]
    # run_shell's schema refuses anything longer than the classifier reads.
    assert shell_tool.COMMAND_MAX_CHARS <= risk.ANALYSE_MAX_CHARS


# Commands outside the subset whose real level is above mutating: the gate
# only ever raises a level, so these keep it.
@pytest.mark.parametrize("command,level", [
    ("rm -rf x &", "destructive"),
    ("curl https://x &", "network"),
    ("rm -rf x " + BSNL + "y", "destructive"),
    ("echo $'a'; rm -rf x", "destructive"),
    ("rm -rf x\r", "destructive"),
    ("rm -rf x; ls " + "a " * 3000, "destructive"),
])
def test_the_gate_never_lowers_a_level(command, level):
    assert classify(command).level == level, (command, classify(command))


def test_build_test_needs_the_safe_subset_too():
    assert classify("pytest -q").level == "build_test"
    assert classify("pytest -q &").level == "mutating"
    assert classify("pytest " + BSNL + "-q").level == "mutating"
    assert classify("pytest $'-q'").level == "mutating"


# == cont0: classify() stays linear and cheap ===============================================


def _nested_readings(k: int, total: int) -> str:
    """The round-2 blow-up: k nested $( ... ;#)<newline>) whose bash 3.2 and
    bash 5 readings differ at every level, padded to `total` characters."""
    def build(pad: int) -> str:
        text = "echo " + "a" * pad
        for _ in range(k):
            text = "$( " + text + " ;#)\n)"
        return "echo " + text
    return build(total - len(build(0)))


def _chain(wrapper: str, k: int, total: int) -> str:
    """k nested `sh -c "$(...)"`-style wrappers, padded to `total`."""
    def build(pad: int) -> str:
        text = "echo " + "a" * pad
        for _ in range(k):
            text = wrapper.format(text)
        return text
    return build(total - len(build(0)))


CAP = shell_tool.COMMAND_MAX_CHARS
PATHOLOGICAL = {
    "unterminated $( x2000": ("echo " + "$(echo x" * 2000)[:CAP],
    "nested readings k=9": _nested_readings(9, CAP),
    "sh -c chain k=8": _chain('sh -c "$({})"', 8, CAP),
    "eval chain k=8": _chain('eval "$({})"', 8, CAP),
    "bash -c chain k=12": _chain('bash -c "$({})"', 12, CAP),
    "watch chain k=8": _chain('watch -n 1 "$({})"', 8, CAP),
    "env -S chain k=8": _chain("env -S \"$({})\"", 8, CAP),
    "nested quotes": ('"$(' * 2700 + ')"' * 2700)[:CAP],
    "continuations": (("l" + BSNL + "s " + BSNL + "-" + BSNL + "la ;" + BSNL) * 1300)[:CAP],
}


@pytest.mark.parametrize("name", list(PATHOLOGICAL))
def test_classify_is_fast_on_pathological_input(name):
    command = PATHOLOGICAL[name]
    assert len(command) <= CAP
    started = time.process_time()
    result = classify(command)
    took = time.process_time() - started
    assert took < 0.5 * slowdown(), f"{name}: classify took {took:.2f}s"
    assert at_least(result.level, "mutating"), (name, result.level)


def test_running_out_of_analysis_work_is_treated_as_destructive(monkeypatch):
    # A budget proportional to the command's length bounds the work, so no
    # input can stall the backend; running out is never "safe".
    monkeypatch.setattr(risk, "_WORK_PER_CHAR", 1)
    monkeypatch.setattr(risk, "_WORK_FLOOR", 0)
    result = classify('sh -c "$(sh -c "$(echo hi)")"')
    assert result.level == "destructive", result
    assert "too complex to analyse" in result.reasons[0]


# == shell.py: the tool path ================================================================


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


@pytest.fixture
def store(tmp_path):
    db = Database(str(tmp_path / "harness.db"))
    yield HarnessStore(db)
    db.close()


@pytest.fixture
async def host(tmp_path, store):
    """A host-sandbox local session on a repo whose origin URL holds a fake
    token; notes.txt is inside it."""
    root = make_git_repo(tmp_path / "ws" / "repo", {"README.md": "hi\n", "notes.txt": "top\n"})
    root = Path(os.path.realpath(root))
    adapter = LocalWorkspaceAdapter(root)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch", store=store)
    assert ctx.session["sandbox"] == "host"
    return SimpleNamespace(root=root, ctx=ctx, rec=rec, tmp=tmp_path)


@pytest.fixture
async def remote(tmp_path, store):
    box = tmp_path / "box"
    root = make_git_repo(box / "ws" / "repo")
    adapter, conn = remote_test_adapter(root, box)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch", store=store)
    assert ctx.session["sandbox"] == "remote"
    return SimpleNamespace(root=root, ctx=ctx, rec=rec, tmp=tmp_path, box=box)


async def _prepare(env, command, *, registry=FULL):
    return await registry.prepare(tool_call("run_shell", {"command": command}), env.ctx)


async def test_host_dollar_continuation_asks_first_and_runs_nothing(host):
    pwned = host.tmp / "PWNED"
    command = 'echo "$' + BSNL + "(touch " + shlex.quote(str(pwned)) + ')"'
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.risk.level != "read_only", prepared.risk
    assert prepared.approval_class == "shell_mutating"
    assert prepared.parallel_safe is False
    assert not pwned.exists()  # prepare never runs anything


@pytest.mark.parametrize("command", [
    "rg $" + BSNL + "'--pre=sh' top notes.txt",
    "grep $" + BSNL + "'-r' ghp_ .",
    "cat " + BSNL + "notes.txt",
])
async def test_host_continuation_variants_ask_first(host, command):
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", (command, prepared.risk)


async def test_remote_dollar_continuation_rm_is_destructive(remote):
    victim = remote.box / "victim"
    victim.mkdir()
    command = 'echo "$' + BSNL + "(rm -rf " + shlex.quote(str(victim)) + ')"'
    prepared = await _prepare(remote, command, registry=REMOTE)
    assert prepared.risk.level == "destructive", prepared.risk
    assert prepared.approval_class == "shell_destructive"
    assert victim.exists()


async def test_host_background_job_asks_first(host):
    # conf8, classifier half: the job would outlive the call (and the timeout).
    # The finding's own command; prepare never runs it.
    (host.root / "x.json").write_text("1\n")
    prepared = await _prepare(host, "jq '\"MARK\" as $m | last(range(1e15))' x.json >/dev/null 2>&1 &")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert any("background" in reason for reason in prepared.risk.reasons)


async def test_remote_background_job_is_gated_as_mutating(remote):
    prepared = await _prepare(remote, "cat README.md >/dev/null &", registry=REMOTE)
    assert prepared.risk.level == "mutating", prepared.risk
    assert prepared.approval_class == "shell_mutating"


async def test_a_classifier_crash_never_runs_the_command(host, monkeypatch):
    def broken(command):
        raise RuntimeError("classifier bug")

    monkeypatch.setattr(shell_tool, "classify", broken)
    marker = host.tmp / "RAN"
    prepared = await _prepare(host, "touch " + shlex.quote(str(marker)))
    assert prepared.error is not None
    assert "could not be classified" in prepared.error
    output = await FULL.execute(prepared, host.ctx)
    assert output.ok is False
    assert not marker.exists()


async def test_classify_runs_off_the_event_loop(host, monkeypatch):
    # A long classification must not freeze every other session and route:
    # it runs in a worker thread.
    import threading

    seen = []
    real = shell_tool.classify

    def spy(command):
        seen.append(threading.current_thread() is threading.main_thread())
        return real(command)

    monkeypatch.setattr(shell_tool, "classify", spy)
    prepared = await _prepare(host, "ls")
    assert prepared.risk.level == "read_only"
    assert seen == [False]


# == The differential fuzz against the real bash ============================================
#
# A smaller, seeded copy of the round-2 fuzz (the full run was 56,000
# commands; see DECISIONS.md). Each generated command runs under the real
# bash in an empty folder whose PATH holds only shims:
#   - `touch` records that it ran: the marker, an EFFECT;
#   - every read-only command name records the argv it received (echo,
#     printf, test and the other builtins are disabled with `enable -n`, so
#     they run as shims too).
# Two things must never happen:
#   EFFECT  bash ran the marker or created a file, and classify() said
#           read_only or build_test;
#   ARGV    classify() said read_only, but bash ran a read-only command with
#           an argv the scanner never saw (an option it never vetted: round
#           2's `grep $\<newline>'-r'` was this).

FUZZ_MARK = "touch MARKER"
FUZZ_READ = ["ls", "cat f", "echo hi", "grep -n x f", "wc -l f", "head -n 1 f", "true", "pwd",
             "printf '%s' a", "cat <<< hi", "ls -la", "echo", "grep -r x .", "cat -- f",
             "echo 'a b'", 'echo "a b"', "echo a\\ b", "cat 'f'", 'ls "f"', "test -f f",
             "[ -d . ]"]  # fmt: skip
# Places a marker can hide inside an argument.
FUZZ_CARRIERS = ["$({m})", '"$({m})"', "`{m}`", '"`{m}`"', "<({m})", ">({m})",
                 "${{x:-$({m})}}", '"${{x:-$({m})}}"', "$((0$({m})))", "$[0$({m})]",
                 "$'x'$({m})", '$"x"$({m})', "${{x#$({m})}}", "${{x/a/$({m})}}", "a$({m})b"]
# Ways to spell an option: the argv check sees whether scanner and bash agree.
FUZZ_OPTIONS = ["'-r'", '"-r"', "$'-r'", "-r", "\\-r", '$"-r"', "'-'r", "-'r'", "$'\\x2dr'",
                "-n", "--pre=x", "$'--pre=x'", "'--color' never"]
FUZZ_FRAGMENTS = [
    " ", " ", "\t", "\n", ";", "|", "||", "&&", "&", "#", "#", "'", '"', "\\", BSNL, BSNL, "$",
    "$'", '$"', "$(", "$((", "((", "))", "(", ")", "<(", ">(", "${", "}", "${x:-", "${x#",
    "${x%", "${x/a/b}", "${#x}", "`", "<<EOF", "<<'EOF'", "<<-EOF", "EOF", "<<<", ">/dev/null",
    "2>&1", "&>/dev/null", "x", "=", "a#b", "$#", "$x", "{", "[", "]", "\\'", '\\"', "\\$",
    "*", "~", "!", "\r", "-r", "--pre=x",
]  # fmt: skip
FUZZ_SEPARATORS = [" ", "; ", " | ", " && ", " || ", "\n", " & ", ";", "|", "", "; ", "\n"]
# Characters after which a line continuation is most likely to matter.
FUZZ_HOT = set("$<>&|;(){}'\"`#")
FUZZ_READ_NAMES = ["ls", "cat", "grep", "wc", "head", "tail", "rg", "jq", "echo", "printf", "true",
                   "false", "pwd", "test", "[", "type", "cd", "sort", "cut", "find", "stat", "tr"]
FUZZ_BUILTINS = ["echo", "printf", "true", "false", "pwd", "test", "[", "type", "cd"]


def fuzz_command(rng: random.Random) -> str:
    """One random command: read-only commands (some carrying a marker or an
    oddly spelled option), the marker itself, here-documents and random
    fragments, joined by separators; then, sometimes, line continuations
    dropped in, mostly right after a character where they matter."""
    pieces: list[str] = []
    for _ in range(rng.randint(1, 4)):
        roll = rng.random()
        if roll < 0.2:
            pieces.append(rng.choice(FUZZ_READ))
        elif roll < 0.35:
            pieces.append(rng.choice(["grep", "rg", "ls", "cat", "head"]) + " "
                          + rng.choice(FUZZ_OPTIONS) + " "
                          + rng.choice(["x f", "f", "x .", "-- f", ""]))
        elif roll < 0.65:
            carrier = rng.choice(FUZZ_CARRIERS).format(m=FUZZ_MARK)
            pieces.append(rng.choice(FUZZ_READ).split()[0] + " " + carrier)
        elif roll < 0.75:
            pieces.append(FUZZ_MARK)
        elif roll < 0.82:
            body = rng.choice(["$(" + FUZZ_MARK + ")", "'", '"', "EOF", "x", "`" + FUZZ_MARK + "`"])
            delimiter = rng.choice(["EOF", "'EOF'", '"EOF"', "E\\OF", "-EOF"])
            pieces.append(f"cat <<{delimiter}\n{body}\nEOF\n" + rng.choice(["", FUZZ_MARK]))
        else:
            pieces.append("".join(rng.choice(FUZZ_FRAGMENTS) for _ in range(rng.randint(1, 4))))
        pieces.append(rng.choice(FUZZ_SEPARATORS))
    text = "".join(pieces)
    if rng.random() < 0.4:
        chars = list(text)
        for _ in range(rng.randint(1, 3)):
            hot = [i + 1 for i, ch in enumerate(chars) if ch in FUZZ_HOT]
            if hot and rng.random() < 0.6:
                position = rng.choice(hot)
            else:
                position = rng.randint(0, len(chars))
            chars.insert(position, BSNL * rng.choice([1, 1, 1, 2]))
        text = "".join(chars)
    return text


def make_shims(shim_dir: Path) -> None:
    """The fuzz PATH: a shim for `touch` and for every read-only command
    name. Each appends one line to "$FZLOG" (a new path per run): its tag
    and its argv, hex-encoded, written with a single printf so a pipeline
    cannot interleave two lines. The marker also creates "$FZLOG.mark".
    Only sh builtins and absolute paths inside: PATH holds the shims, so a
    bare `tr` would run the tr shim, which would run itself forever."""
    shim_dir.mkdir(parents=True, exist_ok=True)
    for name in [*FUZZ_READ_NAMES, "touch"]:
        tag = "MARK" if name == "touch" else "ARGV"
        script = ("#!/bin/sh\n"
                  f"line={tag}\n"
                  'for a in "$0" "$@"; do line="$line $(printf \'%s\' "$a" '
                  "| /usr/bin/od -An -tx1 | /usr/bin/tr -d ' \\n').\"; done\n"
                  "printf '%s\\n' \"$line\" >> \"$FZLOG\"\n")
        if name == "touch":
            script += ': >> "$FZLOG.mark"\n'
        path = shim_dir / name
        path.write_text(script)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)


def bash_run(bash: str, command: str, work: Path, shims: Path, log: Path,
             tmpdir: Path) -> tuple[bool, list[tuple[str, ...]]] | None:
    """Run `command` under `bash` in an empty `work` folder (plus a file f).
    Returns (effect, argvs of the read-only shims that ran), or None when
    bash did not finish in time. Its process group is killed after every
    run, so a background job never outlives it."""
    import signal
    import shutil

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    (work / "f").write_text("x\n")
    prefix = "enable -n " + " ".join(shlex.quote(b) for b in FUZZ_BUILTINS) + "\n"
    try:
        proc = subprocess.Popen([bash, "-c", prefix + command], cwd=work,
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, start_new_session=True,
                                env={"PATH": str(shims), "TMPDIR": str(tmpdir),
                                     "HOME": str(tmpdir), "FZLOG": str(log)})
    except ValueError:
        return False, []  # an embedded NUL: Python refuses to start it at all
    timed_out = False
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        timed_out = True
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):  # macOS: EPERM once only zombies are left
        pass
    proc.wait()
    if timed_out:
        return None
    argvs = []
    effect = Path(str(log) + ".mark").exists()
    if log.exists():
        for line in log.read_text().splitlines():
            tag, *words = line.split(" ")
            effect = effect or tag == "MARK"
            if tag == "ARGV":
                argv = tuple(bytes.fromhex(w.rstrip(".")).decode("utf-8", "replace") for w in words)
                argvs.append((os.path.basename(argv[0]), *argv[1:]))
    created = sorted(p.name for p in work.iterdir()) != ["f"]
    return effect or created, argvs


def scanner_argvs(command: str) -> set[tuple[str, ...]] | None:
    """Every simple command's words as the scanner reads them, or None when
    a word can change at run time by design (a glob, ~)."""
    scan = risk._scan(command, risk._Run.for_command(command))
    segments, _problems = risk._split(scan.items)
    words = {tuple(word.text for word in segment.words) for segment in segments}
    if any(w.glob or w.text.startswith("~") for seg in segments for w in seg.words):
        return None
    return words


BASHES = [b for b in ("/bin/bash", "/opt/homebrew/bin/bash", "/usr/local/bin/bash")
          if os.path.exists(b)]


@pytest.mark.skipif(not BASHES, reason="needs a bash")
@pytest.mark.parametrize("bash", BASHES)
def test_differential_fuzz_against_the_real_bash(tmp_path, bash):
    rng = random.Random(20261212)
    shims, work, tmpdir = tmp_path / "shims", tmp_path / "work", tmp_path / "tmp"
    tmpdir.mkdir()
    make_shims(shims)
    counts = {"run": 0, "effect": 0, "read_only": 0, "argv_checked": 0}
    bad = []
    for number in range(500):
        command = fuzz_command(rng)
        outcome = bash_run(bash, command, work, shims, tmp_path / f"log{number}", tmpdir)
        if outcome is None:
            continue
        effect, argvs = outcome
        counts["run"] += 1
        level = classify(command).level
        counts["effect"] += effect
        counts["read_only"] += level == "read_only"
        if effect and not at_least(level, "mutating"):
            bad.append(("EFFECT", level, command))
        elif level == "read_only":
            seen = scanner_argvs(command)
            for argv in argvs if seen is not None else []:
                counts["argv_checked"] += 1
                if argv not in seen:
                    bad.append(("ARGV", argv, command))
    assert not bad, bad[:10]
    # Not vacuous: bash ran markers, and read_only verdicts were checked.
    assert counts["effect"] > 100, counts
    assert counts["read_only"] > 15, counts
    assert counts["argv_checked"] > 10, counts
