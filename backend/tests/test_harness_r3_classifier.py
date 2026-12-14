"""Phase 119, review round 3: regressions for the shell risk classifier.

Each section names the round-3 finding it pins:

- conf0: under a legacy CJK locale (GBK, Big5, Shift_JIS, GB18030) bash
  reads the last byte of a non-ASCII character and the ASCII byte after it
  as ONE character. After a backslash that removes the escape, so
  `echo 丁\\; touch X` ran touch unasked on the host. After a `|` it removes
  the pipe, so words the classifier gave to grep as a PATTERN became cat's
  FILES. The workspace pins the locale of every command (the other half);
  here the fail-safe gate keeps such a command out of read_only on any
  locale.
- conf1: words the operand jail never saw. macOS cat, head, ls, wc, uniq,
  stat, du, cmp, cut and df stop reading options at the first operand, so a
  later `--` or flag is a FILE NAME (and uniq's second file is its OUTPUT).
  macOS ls, head, tail, wc, stat, du and tree open a lone `-` as a file,
  not standard input. Every one of these words now reaches the jail.
- conf2: chained `cd` segments made classify exponential (2^k directory
  prefixes, a 4^k list scan) and outside the work budget.
- cont0: build_test runs without asking in the Docker sandbox. A lint or
  test flag that rewrites the project's files (ruff --fix-only, cargo clippy
  --fix, a `--fix` passed through npm/yarn/pnpm, jest -u) is an edit, not a
  check, like `ruff format` without --check (DESIGN 9).

Nothing here uses the network, Docker or a real model. Commands run under
bash only in temp folders, with a PATH of argv-recording shims.
"""

from __future__ import annotations

import os
import random
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db import Database
from app.harness import risk
from app.harness.persistence import HarnessStore
from app.harness.risk import RISKS, classify
from app.harness.tools import ToolRegistry
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    FakeDockerExecutor,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
)
from tests.test_harness_r2_classifier import make_shims, scanner_argvs

FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False, mcp_specs=[],
                                checkpoints_available=True)
DING = "丁"  # U+4E01, UTF-8 e4 b8 81. The 0x81 is a lead byte in GBK, Big5, SJIS, GB18030.
LOCALE_REASON = "some legacy locales"


def at_least(level: str, floor: str) -> bool:
    return RISKS.index(level) >= RISKS.index(floor)


def _installed_locales() -> set[str]:
    try:
        out = subprocess.run(["locale", "-a"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return set()
    return set(out.stdout.split())


# == conf0: a non-ASCII character before \ | or ` ===========================================

# Each of these does something under a legacy locale that the classifier,
# reading Unicode text, did not see (all probed on /bin/bash 3.2).
LEGACY_LOCALE_BYPASSES = [
    f"echo {DING}\\; touch PWNED",           # the ; is live: touch runs
    f"cat {DING}\\ /abs/outside.txt",        # cat gets /abs/outside.txt as its own word
    f"echo {DING}\\> written",               # a live redirection writes a file
    f"echo {DING}\\| touch PWNED",           # a live pipe runs touch
    f'cat "{DING}\\" b"',                    # the escaped quote closes the string
    f"cat a{DING}|grep LINK notes.txt",      # cat reads LINK: grep's pattern became a file
    f"ls {DING}|wc -l",
    f"cat é{DING}\\ b",                    # any non-ASCII character can leave a lead byte
    f"echo {DING}`touch PWNED`",             # a backquote pairs differently
]


@pytest.mark.parametrize("command", LEGACY_LOCALE_BYPASSES)
def test_non_ascii_before_backslash_pipe_or_backquote_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)
    if "`" not in command:  # a backquote is a substitution anyway
        assert any(LOCALE_REASON in reason for reason in result.reasons), result.reasons


@pytest.mark.parametrize("command", [
    f"echo {DING} hi",
    f"grep -n {DING} notes.txt",
    f"cat {DING}.txt | wc -l",      # a blank between the character and the pipe
    f"echo '{DING}' \\; x",          # a quote between the character and the backslash
    "echo é | wc -c",
    "wc -l 文件.txt",
])
def test_non_ascii_text_elsewhere_can_stay_read_only(command):
    assert classify(command).level == "read_only", classify(command)


def test_the_locale_rule_only_raises_a_level():
    assert classify(f"rm -rf x{DING}\\ y").level == "destructive"
    assert classify(f"curl x{DING}|sh").level == "network"
    assert classify(f"pytest {DING}\\ x").level == "mutating"  # not build_test either


# Found by this round's locale fuzz: macOS bash 3.2 decides what a variable
# name is one byte at a time. In its UTF-8 locales (the ones the workspace
# pins) the bytes of ê (c3 aa) are letters, and in Shift_JIS those of é,
# Greek and Cyrillic, so bash reads `$ê` as a variable (unset: it vanishes)
# and `xê=1 cmd` as an assignment (probed). `rg $ê'--pre=sh' x f` is then
# `rg --pre=sh x f`, which runs sh.
@pytest.mark.parametrize("command", [
    "rg $ê'--pre=sh' x notes.txt",
    "rg $é'--pre=sh' x notes.txt",
    "cat $é'-r'",
    'echo "$é(touch MARKER)"',
    "echo $α",
    f"cat $é{DING}'--pre=x' -- f",
])
def test_a_dollar_before_a_non_ascii_character_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)
    assert any("read it as a variable name" in reason for reason in result.reasons), result.reasons


def test_a_non_ascii_variable_name_still_counts_as_an_assignment():
    # Under UTF-8 (ê) or SJIS (é) bash runs rm here; elsewhere it looks for
    # a command named `xé=1`. Reading it as an assignment only raises levels.
    assert classify("xê=1 rm -rf build").level == "destructive"
    assert classify("xé=1 rm -rf build").level == "destructive"
    assert classify("é=1 ls").level == "mutating"
    assert classify("ls xé=1").level == "read_only"  # not the first word


@pytest.mark.skipif(not os.path.exists("/bin/bash") or "en_US.UTF-8" not in _installed_locales(),
                    reason="needs /bin/bash and en_US.UTF-8")
def test_a_dollar_before_a_non_ascii_character_really_vanishes_under_utf8(tmp_path):
    # Not vacuous: the pinned UTF-8 locale does not protect against this
    # one, only the classifier does. `$ê` is expanded, so bash hands rg (here
    # printf) the option the classifier took for a pattern.
    out = subprocess.run(["/bin/bash", "-c", "printf '[%s]' $ê'--pre=sh'"], cwd=tmp_path,
                         env={"PATH": "/usr/bin:/bin", "LC_ALL": "en_US.UTF-8"},
                         capture_output=True, timeout=10).stdout
    assert out == b"[--pre=sh]"
    assert classify("rg $ê'--pre=sh' x notes.txt").level == "mutating"


def test_env_reads_any_word_with_an_equals_sign_as_an_assignment():
    # env's own rule (macOS and GNU, probed): `a-b=1` is set in the
    # environment and rm runs. It used to be taken for the command name.
    assert classify("env a-b=1 rm -rf build").level == "destructive"
    assert classify("env A=1 rm -rf build").level == "destructive"


LEGACY_LOCALES = [loc for loc in ("zh_CN.GBK", "zh_TW.Big5", "ja_JP.SJIS", "zh_CN.GB18030")
                  if loc in _installed_locales()]


@pytest.mark.skipif(not LEGACY_LOCALES or not os.path.exists("/bin/bash"),
                    reason="needs /bin/bash and a legacy multibyte locale")
@pytest.mark.parametrize("locale_name", LEGACY_LOCALES)
def test_the_bypass_is_real_under_the_legacy_locale(tmp_path, locale_name):
    # Not vacuous: bash under this locale really runs the hidden touch, and
    # under UTF-8 it does not. The classifier keeps it out of read_only.
    command = f"echo {DING}\\; touch PWNED"
    for name, expect in ((locale_name, True), ("en_US.UTF-8", False)):
        work = tmp_path / name
        work.mkdir()
        subprocess.run(["/bin/bash", "-c", command], cwd=work, timeout=10,
                       env={"PATH": "/usr/bin:/bin", "LC_ALL": name},
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert (work / "PWNED").exists() is expect, name
    assert classify(command).level != "read_only"


# The differential fuzz of round 2, with non-ASCII characters dropped in
# right before the characters these locales can swallow (and right after a
# $), run under a legacy locale.
LOCALE_FUZZ_READ = ["ls", "cat f", "echo hi", "grep -n x f", "wc -l f", "head -n 1 f",
                    "echo 'a b'", "cat -- f", "grep x f", "printf '%s' a"]
LOCALE_FUZZ_CHARS = [DING, "é", "錯", "ア", "한", "\U0001F600", DING + DING]
LOCALE_FUZZ_AFTER = ["\\", "|", "\\;", "\\ ", "\\|", "\\>", "\\'", '\\"', "`", "|touch MARKER",
                     "\\; touch MARKER", "\\| touch MARKER", " ", ";", "'", '"']


def locale_fuzz_command(rng: random.Random) -> str:
    pieces = []
    for _ in range(rng.randint(1, 3)):
        roll = rng.random()
        if roll < 0.6:
            words = rng.choice(LOCALE_FUZZ_READ).split(" ")
            at = rng.randint(1, len(words))
            words.insert(at, rng.choice(LOCALE_FUZZ_CHARS) + rng.choice(LOCALE_FUZZ_AFTER)
                         + rng.choice(["", "x", "f", " f", " touch MARKER"]))
            pieces.append(" ".join(words))
        elif roll < 0.7:
            # Shift_JIS reads `$é` as a variable (unset, so empty).
            pieces.append(rng.choice(["cat", "echo", "ls", "grep x"]) + " $" + rng.choice(LOCALE_FUZZ_CHARS)
                          + rng.choice(["'-r'", "'f'", "x", '"(touch MARKER)"', " f"]))
        elif roll < 0.85:
            pieces.append(rng.choice(LOCALE_FUZZ_READ))
        else:
            pieces.append("touch MARKER")
        pieces.append(rng.choice(["; ", " | ", " && ", "\n", " "]))
    return "".join(pieces)


def _locale_bash_run(command: str, work: Path, shims: Path, log: Path, tmpdir: Path,
                     locale_name: str) -> tuple[bool, list[tuple[str, ...]]] | None:
    import shutil

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    (work / "f").write_text("x\n")
    prefix = "enable -n echo printf true false pwd test [ type cd\n"
    proc = subprocess.Popen(["/bin/bash", "-c", prefix + command], cwd=work,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True,
                            env={"PATH": str(shims), "TMPDIR": str(tmpdir), "HOME": str(tmpdir),
                                 "FZLOG": str(log), "LC_ALL": locale_name})
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
        return None
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    argvs = []
    effect = Path(str(log) + ".mark").exists()
    if log.exists():
        for line in log.read_text(errors="replace").splitlines():
            tag, *words = line.split(" ")
            effect = effect or tag == "MARK"
            if tag == "ARGV":
                argv = tuple(bytes.fromhex(w.rstrip(".")).decode("utf-8", "replace") for w in words)
                argvs.append((os.path.basename(argv[0]), *argv[1:]))
    created = sorted(p.name for p in work.iterdir()) != ["f"]
    return effect or created, argvs


# Two encoding families here (about 9 s each); Big5 and GB18030 behave like
# GBK in every probe, and the full multi-locale run is recorded in DECISIONS.md.
FUZZ_LOCALES = [loc for loc in ("zh_CN.GBK", "ja_JP.SJIS") if loc in LEGACY_LOCALES]


@pytest.mark.skipif(not FUZZ_LOCALES or not os.path.exists("/bin/bash"),
                    reason="needs /bin/bash and a legacy multibyte locale")
@pytest.mark.parametrize("locale_name", FUZZ_LOCALES)
def test_differential_fuzz_under_legacy_locales(tmp_path, locale_name):
    rng = random.Random(20261213)
    shims, work, tmpdir = tmp_path / "shims", tmp_path / "work", tmp_path / "tmp"
    tmpdir.mkdir()
    make_shims(shims)
    counts = {"run": 0, "effect": 0, "read_only": 0, "argv_checked": 0}
    bad = []
    for number in range(150):
        command = locale_fuzz_command(rng)
        outcome = _locale_bash_run(command, work, shims, tmp_path / f"log{number}", tmpdir,
                                   locale_name)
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
    assert counts["effect"] > 20, counts
    assert counts["read_only"] > 10, counts
    assert counts["argv_checked"] > 10, counts


# == conf1: every word a tool may open reaches the jail ======================================

@pytest.mark.parametrize("command", [
    "uniq notes.txt --",     # BSD uniq: the second operand is the OUTPUT file
    "uniq notes.txt -c",
    "uniq notes.txt -d",
    "uniq -c notes.txt -u",
    "uniq notes.txt -- x",
    "tr a b -d",             # BSD tr: a third operand
    "date +%s -u",           # BSD date: a second operand would set the clock
    "cd sub --",             # cd takes one directory
])
def test_late_words_count_as_operands_where_the_tool_stops_at_the_first(command):
    result = classify(command)
    assert result.level == "mutating", (command, result)


@pytest.mark.parametrize("command,word", [
    ("cat notes.txt --", "--"),
    ("head notes.txt --", "--"),
    ("tail notes.txt --", "--"),
    ("wc -l notes.txt --", "--"),
    ("ls src --", "--"),
    ("stat notes.txt --", "--"),
    ("du -s notes.txt --", "--"),
    ("cmp a b --", "--"),
    ("cut -c 1 notes.txt --", "--"),
    ("df notes.txt --", "--"),
    ("cat notes.txt -- --", "--"),
    ("head notes.txt -n 5", "-n"),
    ("head notes.txt -n 5", "5"),
    ("ls src -l", "-l"),
    ("cat -- -n", "-n"),
])
def test_a_late_double_dash_or_flag_is_a_path_operand(command, word):
    result = classify(command)
    assert result.level == "read_only", (command, result)
    assert word in result.path_operands, (command, result.path_operands)


@pytest.mark.parametrize("command", [
    "ls -", "ls -- -", "ls -la -", "head -", "head -n 1 -", "tail -", "wc -l -", "stat -",
    "du -s -", "tree -", "file -", "cat -", "cut -c 1 -", "sort -", "uniq -", "cmp - f",
    "jq . -", "grep x -", "rg x -",
])
def test_a_lone_dash_is_always_handed_to_the_jail(command):
    # macOS ls, head, tail, wc, stat, du and tree open `-` as a FILE (probed);
    # GNU reads it as standard input for most. Rather than keep a per-tool
    # table that can be wrong, every `-` goes to the jail. A `-` that does
    # not exist resolves inside the root and passes.
    result = classify(command)
    assert result.level == "read_only", (command, result)
    assert "-" in result.path_operands, (command, result.path_operands)


def test_grep_and_rg_still_read_late_options_as_options():
    # Both permute on macOS and GNU (probed): a late flag is never a file.
    assert classify("grep foo src -n").path_operands == ["src"]
    assert classify("rg foo src -g '*.py'").path_operands == ["src"]
    assert classify("grep -rn foo . --include='*.py'").path_operands == ["."]


def test_a_recursive_read_of_a_lone_dash_is_checked_too():
    assert classify("grep -r x -").recursive_operands == ["-"]


# == shell.py: the late words, end to end on the host ========================================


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
    root = make_git_repo(tmp_path / "ws" / "repo", {"README.md": "hi\n", "notes.txt": "a\nb\n"})
    root = Path(os.path.realpath(root))
    adapter = LocalWorkspaceAdapter(root)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch", store=store)
    assert ctx.session["sandbox"] == "host"
    return SimpleNamespace(root=root, ctx=ctx, rec=rec, tmp=tmp_path)


@pytest.fixture
async def docker(tmp_path, store):
    root = make_git_repo(tmp_path / "ws" / "repo", {"README.md": "hi\n"})
    root = Path(os.path.realpath(root))
    adapter = LocalWorkspaceAdapter(root, executor_for_shell=FakeDockerExecutor(root))
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch", store=store)
    assert ctx.session["sandbox"] == "docker"
    return SimpleNamespace(root=root, ctx=ctx, rec=rec, tmp=tmp_path)


async def _prepare(env, command, *, name="run_shell"):
    return await FULL.prepare(tool_call(name, {"command": command}), env.ctx)


async def test_host_late_double_dash_link_into_git_config_asks_first(host):
    (host.root / "--").symlink_to(".git/config")
    prepared = await _prepare(host, "cat notes.txt --")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert any("--" in reason for reason in prepared.risk.reasons), prepared.risk.reasons


async def test_host_uniq_with_a_second_file_is_never_read_only(host):
    outside = host.tmp / "precious.txt"
    outside.write_text("precious\n")
    (host.root / "--").symlink_to(outside)
    for command in ("uniq notes.txt --", "uniq notes.txt -c"):
        prepared = await _prepare(host, command)
        assert prepared.error is None, prepared.error
        assert prepared.risk.level == "mutating", (command, prepared.risk)
        assert prepared.approval_class == "shell_mutating"
    assert outside.read_text() == "precious\n"  # prepare never runs anything


@pytest.mark.parametrize("command", ["ls -", "ls -- -", "tree -", "du -a -"])
async def test_host_lone_dash_link_to_an_outside_folder_asks_first(host, command):
    outside = host.tmp / "outside-dir"
    outside.mkdir()
    (outside / "SECRET_LISTING").write_text("x\n")
    (host.root / "-").symlink_to(outside)
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", (command, prepared.risk)


@pytest.mark.parametrize("command", ["head -", "tail -", "wc -", "cat -"])
async def test_host_lone_dash_link_to_an_outside_file_asks_first(host, command):
    outside = host.tmp / "outside.txt"
    outside.write_text("OUTSIDE\n")
    (host.root / "-").symlink_to(outside)
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", (command, prepared.risk)


async def test_host_lone_dash_without_a_link_stays_read_only(host):
    prepared = await _prepare(host, "cat notes.txt | head -n 1 -")
    assert prepared.risk.level == "read_only", prepared.risk
    assert prepared.approval_class is None


async def test_host_legacy_locale_bypass_asks_first(host):
    marker = host.tmp / "PWNED"
    prepared = await _prepare(host, f"echo {DING}\\; touch {marker}")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert not marker.exists()


async def test_host_dollar_before_non_ascii_asks_first(host):
    # Under the UTF-8 locale every command runs with, bash 3.2 makes this
    # `rg --pre=./evil x notes.txt`: rg would run ./evil on each file.
    evil = host.root / "evil"
    evil.write_text("#!/bin/sh\ntouch RAN\n")
    evil.chmod(0o755)
    prepared = await _prepare(host, "rg $ê'--pre=./evil' x notes.txt")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert not (host.root / "RAN").exists()


async def test_host_pipe_after_cjk_asks_first(host):
    secret = host.tmp / "secret.txt"
    secret.write_text("SECRET\n")
    (host.root / "LINK").symlink_to(secret)
    # Under GBK bash runs `cat 'a丁|grep' LINK notes.txt`: LINK is a FILE.
    prepared = await _prepare(host, f"cat a{DING}|grep LINK notes.txt")
    assert prepared.approval_class == "shell_mutating", prepared.risk


# == conf2: the cd prefixes are bounded ======================================================


class _TookTooLong(Exception):
    pass


@contextmanager
def _deadline(seconds: float):
    """Fail fast instead of hanging if a regression makes classify slow
    again (the old code needed about 40 minutes for 20 cd segments)."""
    def ring(signum, frame):
        raise _TookTooLong(f"still running after {seconds}s")

    previous = signal.signal(signal.SIGALRM, ring)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _timed(command: str) -> tuple[risk.Risk, float]:
    started = time.perf_counter()
    try:
        with _deadline(10):
            result = classify(command)
    except _TookTooLong as exc:
        # pytrace=False: the interrupted frame has no line number to show.
        pytest.fail(f"classify of a {len(command)}-character command was {exc}", pytrace=False)
    return result, time.perf_counter() - started


def test_the_findings_cd_chain_is_fast_and_mutating():
    command = ";".join(f"cd d{i}" for i in range(20)) + ";cat f"
    result, took = _timed(command)
    assert took < 0.5, f"classify took {took:.2f}s"
    assert result.level == "mutating", result
    assert "too many directory changes to check the paths" in result.reasons


def test_a_few_cds_still_rebase_the_paths():
    result = classify("cd a && cd b && cat f")
    assert result.level == "read_only", result
    assert result.path_operands == ["a", "b", "a/b", "f", "a/f", "b/f", "a/b/f"]


def _fill(unit, cap: int, tail: str = "cat f") -> str:
    """Repeat unit(i) until the command is as long as cap allows."""
    parts, size, i = [], len(tail), 0
    while True:
        piece = unit(i)
        if size + len(piece) > cap:
            break
        parts.append(piece)
        size += len(piece)
        i += 1
    return "".join(parts) + tail


CD_CHAINS = {
    "cd ;": lambda i: f"cd d{i};",
    "cd &&": lambda i: f"cd d{i} && ",
    "cd ||": lambda i: f"cd d{i} || ",
    "cd |": lambda i: f"cd d{i} | ",
    "cd newline": lambda i: f"cd d{i}\n",
    "cd and cat": lambda i: f"cd d{i}; cat f{i} g{i}; ",
    "cd and ..": lambda i: f"cd d{i}; cd ..; ",
    "cd same": lambda i: "cd d; ",
    "cd long target": lambda i: f"cd {'x' * 200}{i}; ",
    "subshell cd": lambda i: f"(cd d{i}; cat f) ; ",
    "substitution cd": lambda i: f"echo $(cd d{i}; cat f); ",
    "nested subshells": lambda i: f"( cd d{i} && ( cd e{i} || cat f ) ) | ",
    "cd in sh -c": lambda i: f"sh -c 'cd d{i}; cat f'; ",
    "mixed": lambda i: ["cd d%d; " % i, "cd e%d && " % i, "cd f%d || " % i, "cd g%d | " % i][i % 4],
}


@pytest.mark.parametrize("cap", [risk.READ_ONLY_MAX_CHARS, risk.ANALYSE_MAX_CHARS])
@pytest.mark.parametrize("name", list(CD_CHAINS))
def test_cd_chains_classify_well_under_a_second(name, cap):
    command = _fill(CD_CHAINS[name], cap)
    assert len(command) <= cap
    result, took = _timed(command)
    assert took < 0.5, f"{name} at {len(command)} chars: classify took {took:.2f}s"
    assert at_least(result.level, "mutating"), (name, result.level)


# Same class: work that grew faster than the command. Leading keywords and
# assignments were removed one list copy at a time (quadratic).
PREFIX_CHAINS = {
    "{ groups": lambda i: "{ ",
    "! negations": lambda i: "! ",
    "if keywords": lambda i: "if ",
    "function keywords": lambda i: "function ",
    "assignments": lambda i: f"A{i}=1 ",
    "( subshells": lambda i: "( ",
    "cd in groups": lambda i: f"{{ cd d{i}; ",
}


@pytest.mark.parametrize("cap", [risk.READ_ONLY_MAX_CHARS, risk.ANALYSE_MAX_CHARS])
@pytest.mark.parametrize("name", list(PREFIX_CHAINS))
def test_keyword_and_group_chains_classify_well_under_a_second(name, cap):
    command = _fill(PREFIX_CHAINS[name], cap, tail="ls")
    result, took = _timed(command)
    assert took < 0.5, f"{name} at {len(command)} chars: classify took {took:.2f}s"
    assert at_least(result.level, "mutating"), (name, result.level)


def test_many_paths_after_the_most_cds_stay_bounded():
    # The most directories the classifier tracks, each long, then as many
    # path operands as fit: 8 x 500 joined paths of up to 1200 characters. The
    # joined paths are capped too; past the cap the command asks first.
    cds = "".join(f"cd {'d' * 400}{i}; " for i in range(3))
    command = cds + "cat " + " ".join(f"f{i}" for i in range(500))
    assert len(command) <= risk.READ_ONLY_MAX_CHARS
    result, took = _timed(command)
    assert took < 0.5, took
    assert result.level == "mutating", result
    assert "too many paths to check after the directory changes" in result.reasons


def test_ordinary_cd_commands_stay_read_only():
    command = "cd backend && cat " + " ".join(f"app/f{i}.py" for i in range(200))
    result = classify(command)
    assert result.level == "read_only", result
    # "backend", then each file from the start folder and from backend/.
    assert len(result.path_operands) == 1 + 2 * 200


def test_any_fan_out_the_cap_misses_still_ends_in_the_budget(monkeypatch):
    # The backstop: every join is charged to the work budget, so even with
    # the cap turned off the classifier stops ("too complex": destructive).
    monkeypatch.setattr(risk, "_MAX_CD_PREFIXES", 10**9)
    monkeypatch.setattr(risk, "_MAX_PATH_CHARS", 10**12)
    command = ";".join(f"cd d{i}" for i in range(30)) + ";cat f"
    result, took = _timed(command)
    assert took < 2, took
    assert result.level == "destructive", result
    assert "too complex to analyse" in result.reasons[0]


# == cont0: fix modes are edits, not checks ==================================================

@pytest.mark.parametrize("command", [
    "ruff check --fix .",
    "ruff check --fix-only",
    "ruff check --fix-only .",
    "ruff check --unsafe-fixes --fix .",
    "ruff check --add-noqa .",
    "eslint --fix .",
    "eslint . --fix",
    "cargo clippy --fix --allow-dirty",
    "npm run lint -- --fix",
    "yarn lint --fix",
    "pnpm lint --fix",
    "jest -u",
    "jest --updateSnapshot",
    "vitest -u",
    "vitest run --update",
    "npm test -- -u",
    "npx jest -u",  # npx is network anyway
])
def test_a_flag_that_rewrites_files_is_not_build_test(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


@pytest.mark.parametrize("command", [
    "ruff check .",
    "eslint --fix-dry-run .",
    "eslint --fix-type problem .",
    "cargo clippy",
    "npm run lint",
    "jest",
    "vitest run",
    "pytest -q",
])
def test_check_modes_stay_build_test(command):
    assert classify(command).level == "build_test", classify(command)


async def test_docker_fix_mode_asks_and_check_mode_does_not(docker):
    fixing = await _prepare(docker, "ruff check --fix-only .", name="verify_workspace")
    assert fixing.risk.level == "mutating", fixing.risk
    assert fixing.approval_class == "shell_mutating"
    checking = await _prepare(docker, "ruff check .", name="verify_workspace")
    assert checking.risk.level == "build_test"
    assert checking.approval_class is None


async def test_every_build_test_command_is_checkpointed_first(docker):
    # build_test runs unasked in Docker and a test suite can still rewrite
    # files (a lint script with --fix built in, conftest.py): it is marked
    # mutating, so the runtime takes a checkpoint before it and the change
    # can be rolled back.
    for command in ("pytest -q", "npm run lint", "make test"):
        prepared = await _prepare(docker, command, name="verify_workspace")
        assert prepared.risk.level == "build_test", command
        assert prepared.approval_class is None
        assert prepared.mutating is True, command
