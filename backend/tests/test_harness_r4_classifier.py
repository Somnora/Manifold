"""Phase 119, review round 4: regressions for the shell risk classifier.

Each section names the round-4 finding it pins:

- conf0 / conf1: Python's `\\d` and str.isdigit() accept every Unicode
  digit (\u00b2, \u0663, \uff12, \U0001d7d9), bash accepts only ASCII 0-9. So `echo x >&\u0663` looked
  like a descriptor copy while bash WRITES a file named \u0663, and in
  `grep -v \u00b2<notes.txt /outside` the \u00b2 looked like a descriptor number
  while bash passes it to grep as the pattern, so /outside (never jailed)
  is the file grep reads. Also bash 4/5: digits too large for an int
  before `<`/`>` are an ordinary argument. The same class was swept
  through the whole module (option values, make -j, python3.x, jq, URLs).
- conf2: bash expands a glob in ANY word before the command runs, so
  `echo ~/.ssh/*` and `printf '%s\\n' .git/*` list folders outside the
  workspace or inside .git. Such a word now goes to the operand jail.
- conf3: `tail +1f FILE` is the obsolete spelling of follow (BSD and GNU),
  which DESIGN 9 keeps out of read_only: it never ends on its own.
- cont0: other spellings of the snapshot-update and fix modes
  (`vitest --u`, `jest -iu`, `ruff check --config 'fix = true'`).

Nothing here uses the network, Docker or a real model. Commands run under
/bin/bash only in temp folders.
"""

from __future__ import annotations

import os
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
from app.harness.workspace import LocalWorkspaceAdapter
from tests.harness_support import (
    FakeDockerExecutor,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
)

FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False, mcp_specs=[],
                                checkpoints_available=True)
BASH = "/bin/bash"
HAS_BASH = os.path.exists(BASH)

# Unicode decimal digits (category Nd, what `\d` matches) and other
# characters str.isdigit() accepts (superscripts, circled). bash reads none
# of them as a digit.
UNICODE_DIGITS = ["\u00b2", "\u00b9", "\u0661", "\u0663", "\uff11", "\uff19", "\u0967",
                  "\u2460", "\U0001d7d9", "\u0660"]


def at_least(level: str, floor: str) -> bool:
    return RISKS.index(level) >= RISKS.index(floor)


def _pinned_locale() -> str:
    """The locale the workspace pins for every command (or C)."""
    try:
        out = subprocess.run(["locale", "-a"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return "C"
    names = set(out.split())
    for name in ("C.UTF-8", "en_US.UTF-8"):
        if name in names:
            return name
    return "C"


LOCALE = _pinned_locale()


def _bash(command: str, cwd: Path, *, timeout: float = 10,
          merge: bool = False) -> subprocess.CompletedProcess:
    """Run command under /bin/bash in the pinned locale. merge=True reads
    stderr together with stdout."""
    env = {"PATH": "/usr/bin:/bin", "HOME": str(cwd), "LC_ALL": LOCALE, "LANG": LOCALE}
    return subprocess.run([BASH, "-c", command], cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT if merge else subprocess.PIPE,
                          timeout=timeout, stdin=subprocess.DEVNULL)


# == conf0: the word after >& or <& =========================================================


@pytest.mark.parametrize("command", [
    "echo x >&\u0663",
    "echo x >&\uff11",
    "echo x >&\U0001d7d9",
    "echo x >&\u00b2",
    "echo x 1>&\u0663",
    "echo x >& \u0663",
    "echo x >&\u0663-",
    'echo x >&"\u0663"',
    "cat notes.txt <&\u0663",
    "cat notes.txt <&\u0661-",
    # Same class, found in this round: a QUOTED trailing - is no move.
    # bash strips the - only when it is unquoted, then writes a file "2-".
    'echo x >&"2-"',
    "echo x 1>&'2-'",
])
def test_a_non_ascii_digit_after_a_dup_operator_is_a_file(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


@pytest.mark.parametrize("command", [
    "echo x >&2",
    "ls 2>&1",
    "ls 2>&-",
    "ls >&-",
    "cat notes.txt 1>&2",
    "cat notes.txt 2>&1-",
    "echo x >&'2'",  # bash expands the word first: still fd 2
    'echo x >&"1"',
    "echo x >&'-'",  # closes stdout (probed)
    "echo x >&02",
])
def test_ascii_descriptor_copies_stay_read_only(command):
    result = classify(command)
    assert result.level == "read_only", (command, result)


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
@pytest.mark.parametrize("command,created", [
    ("echo hi >&\u0663", "\u0663"),
    ("echo hi >&\uff11", "\uff11"),
    ('echo hi >&"2-"', "2-"),
])
def test_bash_really_writes_a_file_for_these(tmp_path, command, created):
    # Not vacuous: under the pinned locale bash opens the word as a file.
    _bash(command, tmp_path)
    assert (tmp_path / created).read_text() == "hi\n"


# == conf1: a digit word before < or > ======================================================


@pytest.mark.parametrize("digit", UNICODE_DIGITS + ["1\u00b2", "\uff112"])
def test_a_non_ascii_digit_word_before_a_redirect_is_an_argument(digit):
    # bash: grep -v DIGIT /outside < notes.txt. /outside is the file.
    result = classify(f"grep -v {digit}<notes.txt /outside/secret")
    assert "/outside/secret" in result.path_operands, result


def test_uniq_with_a_non_ascii_digit_word_has_two_operands():
    # bash: uniq notes.txt ² >&1, and uniq WRITES its second operand.
    result = classify("uniq notes.txt \u00b2>&1")
    assert at_least(result.level, "mutating"), result


def test_cat_reads_a_non_ascii_digit_word_as_a_file():
    assert "1\u00b2" in classify("cat 1\u00b2<notes.txt").path_operands


@pytest.mark.parametrize("word", ["2147483648", "4294967297", "99999999999999999999",
                                  "0" * 5000 + "99999999999"],
                         ids=["int-max-plus-1", "uint-max-plus-2", "20-digits", "5000-zeros"])
def test_digits_too_large_for_an_int_are_an_argument(word):
    # bash 4 and 5 (a GPU box, Docker) pass them to the command as an
    # argument, so the jail must see the word.
    result = classify(f"cat {word}<notes.txt")
    assert word in result.path_operands, result


@pytest.mark.parametrize("op", [">&-", "<&-", "<f", ">&1"])
@pytest.mark.parametrize("word", ["2147483648", "99999999999999999999"])
def test_digits_too_large_for_an_int_are_never_read_only(word, op):
    # The two bash versions disagree: bash 5 passes the word as an
    # argument, bash 3.2 (this Mac's /bin/bash) reads it as descriptor -1,
    # and for a close (>&-, <&-) it then runs the command WITHOUT the word
    # (probed). Found by this round's fuzz while fixing conf1: reading only
    # the bash 5 way let `printf BIG>&- -v PATH ./evil; cat f` run ./evil/cat.
    result = classify(f"printf {word}{op} -v PATH ./evil; cat f")
    assert at_least(result.level, "mutating"), result


def _bash_major() -> int:
    if not HAS_BASH:
        return 0
    out = subprocess.run([BASH, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
                         capture_output=True, text=True, timeout=5).stdout.strip()
    return int(out) if out.isdigit() else 0


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_bash_32_drops_a_too_large_number_before_a_close(tmp_path):
    # Not vacuous: on bash 3.2 (macOS) the word vanishes and the command still
    # runs; bash 4+/5+ rejects the out-of-range fd (which is why the classifier
    # treats it conservatively across both versions).
    proc = _bash("printf '[%s]' a 2147483648>&- b", tmp_path)
    if _bash_major() < 4:
        assert proc.stdout.decode() == "[a][b]"
    else:
        assert proc.returncode != 0 or proc.stdout.decode() == "[a][2147483648][b]"


@pytest.mark.parametrize("command", ["cat 2<notes.txt", "cat 0002<notes.txt",
                                     "cat notes.txt 2147483647>/dev/null"])
def test_ascii_descriptor_numbers_are_still_dropped(command):
    result = classify(command)
    assert result.level == "read_only", result
    assert all(word not in result.path_operands for word in ("2", "0002", "2147483647"))


PARITY_WORDS = UNICODE_DIGITS + [
    "0", "1", "2", "9", "10", "07", "0002", "255", "2147483646", "1\u00b2", "\uff112",
    "\u0663\u0663", "2\u00a0", "\u00a02", "2\u3000", "a1", "1a", "+1", "-1", "1.0", "\u00bd",
]
PARITY_OPS = ["<f", "<&0", "<<<x", ">&1", ">&2", ">/dev/null", "<\"f\"", "<>f"]


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_the_scanner_splits_digit_words_like_bash(tmp_path):
    """Property, against the real bash: for every word before a redirect,
    the classifier's words are exactly the arguments bash passes. The
    arguments are logged by a shim to a file, so redirecting the shim's
    own stdout or stderr cannot hide them."""
    (tmp_path / "f").write_text("x\n")
    log = tmp_path / "argv.log"
    shim = tmp_path / "argv"
    shim.write_text('#!/bin/sh\nfor a in "$@"; do printf \'[%s]\' "$a"; done >> "$ARGV_LOG"\n')
    shim.chmod(0o755)
    checked = 0
    mismatches = []
    for word in PARITY_WORDS:
        for op in PARITY_OPS:
            command = f"./argv x {word}{op}"
            scan = risk._scan(command, risk._Run.for_command(command))
            segments, _ = risk._split(scan.items)
            seen = [w.text for w in segments[0].words[1:]]
            log.write_text("")
            env = {"PATH": "/usr/bin:/bin", "LC_ALL": LOCALE, "LANG": LOCALE,
                   "ARGV_LOG": str(log)}
            proc = subprocess.run([BASH, "-c", command], cwd=tmp_path, env=env,
                                  capture_output=True, stdin=subprocess.DEVNULL, timeout=10)
            logged = log.read_text()
            if proc.returncode != 0 and not logged:
                continue  # bash refused the redirect: nothing ran
            ran = logged[1:-1].split("][") if logged else []
            checked += 1
            if seen != ran:
                mismatches.append((command, seen, ran))
    assert checked > 100
    assert not mismatches, mismatches


# == conf2: globs in the arguments of echo, printf, true and false ==========================


@pytest.mark.parametrize("command,glob_word", [
    ("echo ~/.ssh/*", "~/.ssh/*"),
    ("echo ../*", "../*"),
    ("echo */*", "*/*"),
    ("echo .git/refs/heads/*", ".git/refs/heads/*"),
    ("echo x .[g]it/*", ".[g]it/*"),
    ("echo ~*", "~*"),
    ("printf '%s\\n' .git/*", ".git/*"),
    ("printf '%s\\n' ~/.aws/* ~/.config/*/*", "~/.config/*/*"),
    ("printf -- '%s' ../*", "../*"),
    ("true /etc/*", "/etc/*"),
    ("false ~/.ssh/id_*", "~/.ssh/id_*"),
])
def test_a_glob_in_a_text_argument_goes_to_the_jail(command, glob_word):
    result = classify(command)
    assert glob_word in result.path_operands, (command, result)


@pytest.mark.parametrize("command", [
    "echo '*'",
    'echo "a?b"',
    "echo \\*",
    "printf '%s\\n' x",
    "echo hello world",
    "echo ../../etc/passwd",  # text, not a glob: bash reads nothing
    "true",
    # A glob with no / reads only the working directory, which the jail
    # already checks (and a cd target is itself a path operand).
    "echo *",
    "echo [INFO] starting",
    "printf '%s\\n' *.py",
    "true .*",
])
def test_text_and_working_directory_globs_are_not_paths(command):
    result = classify(command)
    assert result.level == "read_only", result
    assert result.path_operands == [], result


@pytest.mark.parametrize("command", [
    "grep -r foo --include=sub/*.py .",
    "grep -r foo --exclude-dir=a/* .",
    "rg -gsub/* x",
    "rg --glob=../* x",
])
def test_an_option_glob_with_a_slash_is_not_read_only(command):
    # Same class: bash expands `--include=sub/*.py` too, reading a folder
    # literally named `--include=sub` (a symlink can lead anywhere).
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


@pytest.mark.parametrize("command", [
    "grep -r foo --include=*.py .",
    "rg -g'sub/*' x",
    "rg --glob='../*' x",
])
def test_an_option_glob_without_a_slash_or_quoted_stays_read_only(command):
    assert classify(command).level == "read_only", classify(command)


# == conf3: tail's obsolete +N form =========================================================


@pytest.mark.parametrize("command", [
    "tail +1f notes.txt",
    "tail +1F notes.txt",
    "tail +f notes.txt",  # GNU reads +f FILE as follow too
    "tail +1f -- notes.txt",
    "tail -- +1f notes.txt",
    "tail +5lf notes.txt",
    "tail +1cf notes.txt",
    "tail +1bf notes.txt",
    "tail +1r notes.txt",
    "tail +1f",
    "tail -n 1 +1f notes.txt",
    "cat notes.txt | tail +1f",
])
def test_tails_obsolete_plus_form_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


@pytest.mark.parametrize("command", [
    "tail -n +5 notes.txt",  # the value of -n, not an operand
    "tail -n+5 notes.txt",
    "tail -5 notes.txt",
    "tail -n 5 notes.txt",
    "tail -c 1k notes.txt",
    "tail notes.txt",
    "head -n +1 notes.txt",
])
def test_tails_documented_forms_stay_read_only(command):
    assert classify(command).level == "read_only", classify(command)


@pytest.mark.skipif(not os.path.exists("/usr/bin/tail"), reason="needs a tail")
def test_tail_plus_1f_really_follows(tmp_path):
    # Not vacuous: the real tail (BSD here, GNU on a GPU box) keeps running.
    (tmp_path / "n.txt").write_text("a\n")
    proc = subprocess.Popen(["/usr/bin/tail", "+1f", "n.txt"], cwd=tmp_path,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    try:
        time.sleep(1.0)
        assert proc.poll() is None, "tail +1f ended on its own"
    finally:
        proc.kill()
        proc.wait()


# == cont0: other spellings of the fix and snapshot-update modes ===========================


@pytest.mark.parametrize("command", [
    "vitest --u",
    "vitest run --u",
    "vitest run --u=true",
    "vitest --update.x",
    "vitest run -cu",
    "vitest -ru x",
    "npm test -- --u",
    "yarn test --u",
    "pnpm test -- --u",
    "jest --u",
    "jest -iu",
    "jest -ui",
    "npm test -- -iu",
    "npm run test -- -ciu",
    "ruff check --config 'fix = true' .",
    "ruff check --config=fix=true .",
    "ruff check --config fix=true",
    "ruff check --config 'lint.unsafe-fixes = true' .",
    "pytest --snapshot-update",
    "pytest --force-regen",
    "python -m pytest --inline-snapshot=fix",
    "uv run pytest --regen-all",
    "go test ./... -update",
    "go test -run TestX -args -update",
])
def test_other_spellings_of_a_rewriting_flag_are_not_build_test(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


@pytest.mark.parametrize("command", [
    "jest -i",
    "jest --ci",
    "vitest run -c vite.config.ts",
    "vitest run --reporter=verbose",
    "ruff check --config ruff.toml .",
    "ruff check --config=pyproject.toml",
    "pytest -q --inline-snapshot=disable",
    "go test ./...",
    "go test -run TestUpdate ./...",
])
def test_their_check_forms_stay_build_test(command):
    assert classify(command).level == "build_test", classify(command)


# == same class (conf0/conf1): every number check is ASCII ==================================


@pytest.mark.parametrize("command", [
    "head -n \u0663 notes.txt",
    "head -n\u0663 notes.txt",
    "head -\u0663 notes.txt",
    "tail -c \uff11 notes.txt",
    "grep -m \u0663 x notes.txt",
    "grep -A \u00b2 x notes.txt",
    "rg -m \u0663 x",
    "tree -L \u0663",
    "du -d \u0663 .",
    "find . -maxdepth \u0663",
    "find . -size \u0663k",
    "find . -mtime -\u0663",
])
def test_a_non_ascii_number_in_an_option_value_is_not_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), (command, result)


def test_make_jobs_and_python_versions_are_ascii():
    assert classify("make -j4 test").level == "build_test"
    assert classify("make -j\u0663 test").level == "mutating"
    assert classify("python3.11 -m pytest").level == "build_test"
    assert classify("python\u0663 -m pytest").level == "mutating"
    # The escalation rules stay as wide as they were: only a LOWER level
    # must match bash exactly.
    assert classify("python\u0663 -m pip install x").level == "network"


def test_a_url_after_a_non_ascii_letter_is_still_a_network_address():
    assert classify("frobnicate \u00e9https://example.invalid/x").level == "network"


@pytest.mark.parametrize("program", [
    "'$ ENV'",  # jq 1.6 (GPU boxes) reads `$ ENV` as `$ENV`
    "'$ ENV.HF_TOKEN'",
    "'$#x\nENV'",  # a comment between the two tokens
    "'\u00e9env'",
    "'env\u00e9'",
    "'\u00e9import \"x\" as $y; .'",
    # modulemeta loads a module file like import does, from jq's search
    # path outside the workspace (probed: it printed ~/.jq/m.jq's metadata).
    "'\"m\" | modulemeta'",
])
def test_jq_env_spellings_are_never_read_only(program):
    result = classify(f"jq {program} f.json")
    assert at_least(result.level, "mutating"), (program, result)


@pytest.mark.parametrize("program", ["'.ENV'", "'.a.ENV'", "'.environment'", "'.a'"])
def test_jq_field_names_stay_read_only(program):
    assert classify(f"jq {program} f.json").level == "read_only"


@pytest.mark.parametrize("blank", ["\u00a0", "\u2003", "\u3000", "\u2028", "\u1680"])
def test_unicode_spaces_are_not_blanks(blank):
    # bash splits words on space, tab and newline only.
    result = classify(f"cat{blank}notes.txt")
    assert result.level == "mutating", result
    assert "not on the read-only" in result.reasons[0], result.reasons
    only = classify(blank)
    assert only.level == "mutating"
    assert only.reasons != ["empty command"], only.reasons


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
@pytest.mark.parametrize("blank", ["\u00a0", "\u2003", "\u3000", "\u2028", "\u0085"])
def test_bash_really_keeps_unicode_spaces_inside_a_word(tmp_path, blank):
    proc = _bash(f"printf '[%s]' a{blank}b", tmp_path)
    assert proc.stdout.decode() == f"[a{blank}b]"


# == end to end on the host and in Docker ===================================================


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


@pytest.mark.parametrize("command", ["echo payload >&\u0663", "echo payload 1>&\uff11",
                                     'echo payload >&"2-"'])
async def test_host_write_through_a_digit_named_link_asks_first(host, command):
    outside = host.tmp / "outside.txt"
    outside.write_text("ORIGINAL\n")
    for name in ("\u0663", "\uff11", "2-"):
        (host.root / name).symlink_to(outside)
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert outside.read_text() == "ORIGINAL\n"


@pytest.mark.parametrize("digit", ["\u00b2", "\uff11", "\U0001d7d9", "1\u00b2"])
async def test_host_grep_of_an_outside_file_behind_a_digit_word_asks_first(host, digit):
    secret = host.tmp / "outside-secret.txt"
    secret.write_text("OUTSIDE_SECRET\n")
    prepared = await _prepare(host, f"grep -v {digit}<notes.txt {secret}")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert any(str(secret) in reason for reason in prepared.risk.reasons), prepared.risk.reasons


async def test_host_path_change_behind_a_too_large_number_asks_first(host):
    evil = host.root / "evil"
    evil.mkdir()
    (evil / "cat").write_text("#!/bin/sh\ntouch RAN\n")
    (evil / "cat").chmod(0o755)
    prepared = await _prepare(host, "printf 2147483648>&- -v PATH ./evil; cat notes.txt")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert not (host.root / "RAN").exists()


@pytest.mark.parametrize("command", ["echo ~/.ssh/*", "echo ../*", "echo */*",
                                     "printf '%s\\n' .git/*", "true ~/*", "cd ..; echo *",
                                     "cd lnk; echo *"])
async def test_host_echo_of_a_glob_asks_first(host, command):
    outside = host.tmp / "outside-dir"
    outside.mkdir()
    (outside / "SECRET_NAME").write_text("x\n")
    (host.root / "lnk").symlink_to(outside)
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", (command, prepared.risk)


@pytest.mark.parametrize("command", ["echo hello; printf '%s\\n' '*'", "echo *",
                                     "echo [INFO] starting", "printf '%s\\n' *.md"])
async def test_host_echo_in_the_working_directory_stays_free(host, command):
    prepared = await _prepare(host, command)
    assert prepared.risk.level == "read_only", prepared.risk
    assert prepared.approval_class is None


async def test_docker_echo_of_a_glob_is_free_unless_it_reaches_git(docker):
    free = await _prepare(docker, "echo *")
    assert free.risk.level == "read_only", free.risk
    assert free.approval_class is None
    for command in ("echo .git/*", "printf '%s\\n' .*/*"):
        gated = await _prepare(docker, command)
        assert gated.approval_class == "shell_mutating", (command, gated.risk)


async def test_host_tail_plus_1f_asks_first(host):
    prepared = await _prepare(host, "tail +1f notes.txt")
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert prepared.parallel_safe is False


async def test_docker_snapshot_update_spellings_ask(docker):
    for command in ("jest -iu", "vitest run --u", "ruff check --config 'fix = true' ."):
        prepared = await _prepare(docker, command, name="verify_workspace")
        assert prepared.risk.level == "mutating", (command, prepared.risk)
        assert prepared.approval_class == "shell_mutating"
    checking = await _prepare(docker, "jest -i", name="verify_workspace")
    assert checking.risk.level == "build_test"
    assert checking.approval_class is None


# == the round-3 timing bound still holds ===================================================


def test_long_digit_words_classify_fast():
    # int() of a long digit string is refused by Python (and slow); the fd
    # check must never call it on unbounded text.
    command = "cat " + "9" * 4000 + "<notes.txt"
    start = time.perf_counter()
    result = classify(command)
    assert time.perf_counter() - start < 0.5
    assert result.level == "mutating"  # too large for a descriptor: two readings
    assert "9" * 4000 in result.path_operands
