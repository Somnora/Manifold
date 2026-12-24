"""Phase 119, review round 5: regressions for the shell risk classifier.

Round 5 asked for each finding's CLASS to be closed, not only the input the
reviewer named. The three classes, and the finding that showed each:

(A) "The classifier reads a tool's options with a getopt-style reader, but
    the tool has its own parser." conf0: tree takes the value of -I from
    the NEXT word and reads the rest of the cluster as more options, so
    `tree -Io x FILE` overwrote FILE unasked. Every tool on the read-only
    table now names how it reads a word of short options
    (_Spec.short_options), and bash's own printf, whose `%n` directive
    assigns a shell variable, is checked as the small language it is. A
    generator-based test runs the REAL tools on commands built from the
    table and fails when one opens a word the classifier did not list.
(B) "The scanner yields a different argv than bash." conf1: a final
    backslash is a line continuation, bash drops it (`grep -r KEY ..\\`
    read the parent folder). conf3: bash ends `<&-` at the `-`, so
    `<&-""` passes one more (empty) argument, which took grep's pattern
    slot. A generator-based test below compares the scanner's words with
    the argv the real /bin/bash passes.
(C) "bash expands something after the classifier judged the literal text."
    conf2: `~+` is the working directory, so a folder named `\\(env)` became
    jq code. An unquoted ~ is now refused everywhere except in a path
    operand, which the workspace jail checks.

conf22: `pytest --inline-snapshot fix`, the value as a separate word. Same
class on the build/test side: `black --include --check f.py`, where the
flag that makes the run a check is read as another option's VALUE, so the
flag now counts only as the first word after the tool's name.

Nothing here uses the network, Docker or a real model. Commands run under
/bin/bash only in temp folders. This file is ASCII only.
"""

from __future__ import annotations

import itertools
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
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
    remote_test_adapter,
    tool_call,
)

FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False, mcp_specs=[],
                                checkpoints_available=True)
BASH = "/bin/bash"
HAS_BASH = os.path.exists(BASH)
TREE = shutil.which("tree")
BS = "\\"  # one backslash


def at_least(level: str, floor: str) -> bool:
    return RISKS.index(level) >= RISKS.index(floor)


def _bash(command: str, cwd: Path, **env: str) -> subprocess.CompletedProcess:
    base = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": str(cwd)}
    return subprocess.run([BASH, "-c", command], cwd=cwd, env={**base, **env},
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=20)


def _words(command: str) -> list[list[str]]:
    """Every simple command's words as the scanner reads them."""
    scan = risk._scan(command, risk._Run.for_command(command))
    segments, _problems = risk._split(scan.items)
    return [[word.text for word in segment.words] for segment in segments if segment.words]


# == class A, conf0: tree reads a cluster its own way =========================================

TREE_SMUGGLES = [
    "tree -Io x f",            # the finding: -I x, then -o f (writes f)
    "tree -Io x src/app.py src",
    "tree -Il x .",            # -l follows symlinks out of the tree
    "tree -aIR x .",
    "tree -IH x y .",
    "tree -hIo x f",
    "tree -dIo x a b",
    "tree -I=o x f",
    "tree -Id .",              # tree: pattern ".", then -d (probed)
    "tree -Ix src",
    "tree -La 1 .",            # tree: level 1, then -a
    "tree -L1a .",
    "tree -L1o out .",         # tree 2.x: level 1, then -o out (probed: writes out)
    "tree -L1 .",              # tree 1.x takes "." as the level; 2.x reads -L1
    "tree -aL1",
]


@pytest.mark.parametrize("command", TREE_SMUGGLES)
def test_tree_never_takes_a_value_inside_a_cluster(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), result


@pytest.mark.parametrize("command, paths", [
    ("tree -L 2 -I 'node_modules|dist'", []),
    ("tree -a -I x src", ["src"]),
    ("tree -aI x src", ["src"]),      # the valued letter LAST, its value the next word
    ("tree -aL 2", []),
    ("tree -dL 1 --noreport src", ["src"]),
    ("tree -ah src", ["src"]),
])
def test_tree_with_the_value_as_its_own_word_stays_read_only(command, paths):
    result = classify(command)
    assert result.level == "read_only", result
    assert result.path_operands == paths


@pytest.mark.skipif(not (TREE and HAS_BASH), reason="needs tree and /bin/bash")
def test_the_real_tree_reads_the_cluster_as_more_options(tmp_path):
    # Not vacuous: this is what the classifier's old getopt reading missed.
    (tmp_path / "d").mkdir()
    target = tmp_path / "f.txt"
    target.write_text("keep\n")
    proc = subprocess.run([TREE, "-Io", "x", "f.txt", "d"], cwd=tmp_path, capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=20)
    assert proc.returncode == 0, proc.stderr
    assert target.read_text() != "keep\n"  # tree wrote its listing into f.txt


def test_every_tool_names_how_it_reads_a_short_options_value():
    """The table decides, not the parser: a tool that is not known to use
    getopt(3) on both macOS and GNU may not be read the getopt way."""
    # Probed on this Mac (probes/fix5-classifier/c/probe_a.sh) and read
    # from the GNU sources: these parse with getopt or getopt_long.
    # bash's `type` too: its builtin getopt reads `-tP` as -t -P and stops
    # at the first name or at `--` (review round 16 gave it -t and -P).
    getopt_tools = {"ls", "cat", "head", "tail", "wc", "stat", "file", "du", "df", "cmp", "sort",
                    "uniq", "cut", "grep", "tr", "which", "id", "uname", "date", "type"}
    # bash builtins and find: no option at all is accepted, or the command
    # has its own rule in _check_read_only.
    no_options = {"echo", "printf", "true", "false", "pwd", "whoami", "cd", "test", "[",
                  "find"}
    own_parser = {"tree": "separate", "rg": "no_equals", "jq": "separate",
                  "nvidia-smi": "single"}
    assert set(risk.READ_ONLY) == getopt_tools | no_options | set(own_parser)
    for name, spec in risk.READ_ONLY.items():
        if name in own_parser:
            assert spec.short_options == own_parser[name], name
        else:
            assert spec.short_options == "getopt", name
        if name in no_options:
            assert not spec.flags and not spec.valued, name


@pytest.mark.parametrize("command", [
    "rg -e=a f",        # rg reads the pattern "a", not "=a" (probed)
    "rg -g=x.txt a",
    "rg -t=py a .",
    "rg -m=1 a f",
    "rg -ne=a f",
])
def test_rg_drops_an_equals_sign_after_a_short_option(command):
    assert at_least(classify(command).level, "mutating"), command


@pytest.mark.parametrize("command", [
    "rg -ea f", "rg -e a f", "rg -ne a f", "rg -g'*.py' foo", "rg -C3 foo src", "rg -tpy foo",
    "rg -m1 foo f", "rg --glob=*.py foo", "cut -d= -f1 f", "cut -d = -f 1 f", "grep -e=a f",
    "sort -t= -k2 f", "head -n5 f", "du -d0 .",
])
def test_attached_values_the_tools_read_the_getopt_way_stay_read_only(command):
    assert classify(command).level == "read_only", classify(command)


@pytest.mark.parametrize("command", [
    "nvidia-smi --query-gpu name --format csv",
    "nvidia-smi --query-gpu=name --format csv",
    "nvidia-smi --format csv",
])
def test_nvidia_smi_values_are_only_read_attached(command):
    # nvidia-smi is not installed here and has its own parser; only the
    # documented --query-gpu=FIELDS form is accepted.
    assert at_least(classify(command).level, "mutating"), command


@pytest.mark.parametrize("command", ["nvidia-smi -Lq", "nvidia-smi -qL", "nvidia-smi -LL",
                                     "nvidia-smi -q -Lq"])
def test_nvidia_smi_options_are_never_combined(command):
    # Closed source and not on a Mac, and it has many-letter options after
    # one dash (-pm, -lms), so a cluster is not known to be read letter by
    # letter.
    assert at_least(classify(command).level, "mutating"), command


@pytest.mark.parametrize("command", [
    "nvidia-smi", "nvidia-smi -L", "nvidia-smi -q", "nvidia-smi -q -L",
    "nvidia-smi --query-gpu=name,memory.used --format=csv,noheader",
])
def test_nvidia_smi_documented_forms_stay_read_only(command):
    assert classify(command).level == "read_only", classify(command)


# -- find: macOS reads a leading ) as a start path -------------------------------------------

@pytest.mark.parametrize("command", ["find . ')'", "find ')'", "find sub ')' -name x",
                                     "find . " + BS + ")"])
def test_find_with_a_closing_paren_before_any_expression_is_not_read_only(command):
    assert at_least(classify(command).level, "mutating"), command


@pytest.mark.parametrize("command, paths", [
    ("find . '(' -name a -o -name b ')'", ["."]),
    ("find . -name a", ["."]),
    ("find sub src -type f -newer ref", ["sub", "src", "ref"]),
])
def test_find_expressions_stay_read_only(command, paths):
    result = classify(command)
    assert result.level == "read_only", result
    assert result.path_operands == paths


@pytest.mark.skipif(not os.path.exists("/usr/bin/find") or sys.platform != "darwin",
                    reason="probes the macOS find")
def test_macos_find_really_reads_a_leading_paren_as_a_path(tmp_path):
    # Not vacuous: the classifier used to list only "." as a path here.
    (tmp_path / ")").write_text("x\n")
    proc = subprocess.run(["/usr/bin/find", ".", ")"], cwd=tmp_path, capture_output=True,
                          stdin=subprocess.DEVNULL, timeout=20)
    assert b")\n" in proc.stdout and proc.returncode == 0, proc


# -- class A as a property: the real tools against the table --------------------------------

# Where each tool lives on a Mac. A tool that is missing is skipped.
REAL_TOOLS = {
    "ls": "/bin/ls", "cat": "/bin/cat", "head": "/usr/bin/head", "tail": "/usr/bin/tail",
    "wc": "/usr/bin/wc", "stat": "/usr/bin/stat", "file": "/usr/bin/file", "du": "/usr/bin/du",
    "df": "/bin/df", "cmp": "/usr/bin/cmp", "sort": "/usr/bin/sort", "uniq": "/usr/bin/uniq",
    "cut": "/usr/bin/cut", "grep": "/usr/bin/grep", "tr": "/usr/bin/tr", "find": "/usr/bin/find",
    "rg": shutil.which("rg"), "jq": shutil.which("jq"), "tree": TREE,
}
# What a tool prints when it could not open a file it was told to read.
OPEN_ERRORS = ("No such file", "error opening", "cannot open", "Could not open", "os error 2",
               "open:")
# Letters to put after a valued letter in a cluster: any letter at all, or
# one that writes, follows links or reads a file in some tool.
ANY_LETTERS = "aAbBcCdDeEfFgGhHiIkKlLmMnNoOpPqrRsStTuUvVwWxXyzZ0123456789"
RISKY_LETTERS = "oflRLHT"
FIND_WORDS = ["-name", "-type", "-maxdepth", "-newer", "-print", "-not", "!", "-o", "(", ")", ",",
              "--", "-", "f", "d", "1"]


def _option_value(kind: str, rng: random.Random, n: int) -> str:
    if kind in ("number", "count"):
        return rng.choice(["3", str(6000 + n)])   # 6000+n is also no file here
    if kind in ("never", "never_attached"):
        return "never"
    return rng.choice([f"zq{n}", "f", "sub", "-o", "-", f"=zq{n}", "1"])


def _table_command(rng: random.Random, name: str) -> list[str]:
    """A command line for one tool, built from its own row of READ_ONLY:
    flags alone and in clusters, each valued option in every spelling,
    operands, and the words tools read specially (-, --, +N, -N)."""
    spec = risk.READ_ONLY[name]
    shorts = [flag[1] for flag in spec.flags if len(flag) == 2]
    valued_short = [option for option in spec.valued if len(option) == 2]
    valued_long = [option for option in spec.valued if option.startswith("--")]
    words: list[str] = []
    n = rng.randrange(1000)
    for _ in range(rng.randint(1, 5)):
        n += 1
        pick = rng.random()
        if name == "find" and pick < 0.6:
            words.append(rng.choice(FIND_WORDS + [f"zq{n}", "sub", "."]))
        elif pick < 0.15 and shorts:
            words.append("-" + "".join(rng.choice(shorts) for _ in range(rng.randint(1, 3))))
        elif pick < 0.45 and valued_short:
            option = rng.choice(valued_short)
            value = _option_value(spec.valued[option], rng, n)
            before = "".join(rng.choice(shorts) for _ in range(rng.randint(0, 2))) if shorts else ""
            pool = rng.choice([ANY_LETTERS, RISKY_LETTERS, shorts or ["a"]])
            after = "".join(rng.choice(pool) for _ in range(rng.randint(1, 2)))
            words += rng.choice([
                [option, value], [option + value], [option + "=" + value],
                ["-" + before + option[1], value], ["-" + before + option[1] + value],
                ["-" + before + option[1] + after, value],            # valued letter mid-cluster
                ["-" + option[1] + after, value, f"zq{n + 50}"],
                ["-" + before + option[1] + value + after],
            ])
        elif pick < 0.55 and valued_long:
            option = rng.choice(valued_long)
            value = _option_value(spec.valued[option], rng, n)
            words += rng.choice([[option, value], [option + "=" + value], [option],
                                 [option[: rng.randint(3, len(option))], value]])
        elif pick < 0.62:
            words.append("-" + "".join(rng.choice(ANY_LETTERS) for _ in range(rng.randint(1, 3))))
        elif pick < 0.70:
            words.append(rng.choice(["-", "--", "+1", "-6002", "-1", "+"]))
        elif pick < 0.80:
            words.append(rng.choice(["f", "sub", ".", "sub/g"]))
        else:
            words.append(f"zq{n}")
    return words


def _folder_state(root: Path) -> dict:
    state = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        state[str(path.relative_to(root))] = (info.st_mode, info.st_mtime_ns,
                                              0 if path.is_dir() else info.st_size)
    return state


def _fresh_folder(root: Path) -> dict:
    shutil.rmtree(root, ignore_errors=True)
    (root / "sub").mkdir(parents=True)
    (root / "f").write_text('{"a": 1}\n')
    (root / "sub" / "g").write_text("x\ny\n")
    return _folder_state(root)


@pytest.mark.skipif(sys.platform != "darwin", reason="the oracle was checked against the macOS tools")
def test_the_real_tools_open_only_the_words_the_classifier_lists(tmp_path):
    """Property, against the real programs: when a command built from a
    tool's row of the table is read_only, the tool changes nothing, and
    every word it tries to open as a file is one of path_operands. (This
    is what caught `tree -Io x f`, which wrote f, and `find . ')'`.)"""
    rng = random.Random(119_5)
    root = tmp_path / "w"
    before = _fresh_folder(root)
    names = sorted(name for name, exe in REAL_TOOLS.items() if exe and os.path.exists(exe))
    assert len(names) >= 16, names
    ran: dict[str, int] = {}
    problems = []
    seen = set()
    for _ in range(9000):
        name = rng.choice(names)
        words = _table_command(rng, name)
        # The four words bash reads as operators are quoted; nothing else here needs it.
        command = " ".join([name] + [f"'{w}'" if w in ("(", ")", "!", ",") else w for w in words])
        verdict = classify(command)
        if verdict.level != "read_only" or command in seen:
            continue
        seen.add(command)
        ran[name] = ran.get(name, 0) + 1
        try:
            proc = subprocess.run([REAL_TOOLS[name]] + words, cwd=root, stdin=subprocess.DEVNULL,
                                  capture_output=True, timeout=20,
                                  env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": str(root)})
        except subprocess.TimeoutExpired:
            problems.append(("did not end", command))
            continue
        if _folder_state(root) != before:
            problems.append(("changed the folder", command))
            before = _fresh_folder(root)
        for line in (proc.stdout + proc.stderr).decode("utf-8", "replace").splitlines():
            if not any(marker in line for marker in OPEN_ERRORS):
                continue
            named = any(operand and operand in line for operand in verdict.path_operands)
            # macOS sort names no file in this error; it is explained when
            # some listed operand does not exist.
            nameless = line.strip() == "sort: No such file or directory" and any(
                not os.path.lexists(root / operand) for operand in verdict.path_operands)
            if not named and not nameless:
                problems.append(("opened a word that is not a path operand", command, line))
                break
    assert not problems, problems[:10]
    # Not vacuous: every tool ran many read_only commands.
    assert all(ran.get(name, 0) >= 20 for name in names), ran


@pytest.mark.parametrize("command", [
    "sort --out=o f",              # GNU and BSD getopt_long: --output
    "sort --ke=2 f",
    "grep --exclude-d=x -r a .",
    "grep --col=never a f",
    "ls --col=never",
    "file --bri f",
    "rg --max-c=1 a f",
    "tree --norep",
    "jq --ar a b . f",
    "nvidia-smi --query=name",
])
def test_an_abbreviated_long_option_is_unknown(command):
    # getopt_long accepts any unique prefix; the table only knows full names.
    assert at_least(classify(command).level, "mutating"), command


# -- bash's printf: %n assigns a variable -----------------------------------------------------

PRINTF_ASSIGNS = [
    "printf '%n' PATH",
    "printf 'abc%n' X",
    "printf '%5d%n' 1 Y",
    "printf -- '%n' V",
    "printf '" + BS + BS + "%n' W",
    "printf '%s%n' a PATH; cat f",
    "printf '%ln' X",
    "printf '%*n' 1 X",
    "printf '%.3n' X",
    "printf '%-n' X",
    "printf %n PATH",
    'printf "%n" PATH',
    "printf '%%%n' X",
    "printf -- * PATH",           # a file named %n would be the format
    "printf '100% natural' X",    # the space is a flag: this is %n too (probed)
    "printf '%5%n' X",
    "printf '%(%n)T' X",          # bash 4.2+ rescans after a bad %( )
    "printf '%hhn' X",
    "printf '%#0-+5.3ln' X",
    "printf 'a" + BS + "x25n%n' X",
]


@pytest.mark.parametrize("command", PRINTF_ASSIGNS)
def test_printf_percent_n_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), result


@pytest.mark.parametrize("command", [
    "printf '%s" + BS + "n' a b",
    "printf '%d%%" + BS + "n' 50",
    "printf '100%%n'",            # %% is a literal percent sign, then the letter n
    "printf '%5.2f" + BS + "n' 1",
    "printf '%-10s|" + BS + "n' name",
    "printf -- '%s' x",
    "printf 'no newline'",
    "printf '%s" + BS + "n' '%n'",   # here %n is an ARGUMENT, printed as text
    "printf '%d%%" + BS + "n' 50",
    "printf '%05.1f%%' 3",
    "printf '%s %s" + BS + "n' name value",
    "printf 'a" + BS + "x25n' X",    # the escape prints a percent sign; it starts no conversion
])
def test_printf_without_percent_n_stays_read_only(command):
    assert classify(command).level == "read_only", classify(command)


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_bash_printf_percent_n_really_assigns(tmp_path):
    # Not vacuous: the variable is set, PATH included.
    proc = _bash("printf 'abc%n' X; echo; echo X=$X", tmp_path)
    assert b"X=3" in proc.stdout
    proc = _bash("printf '%s%n' a PATH; cat /dev/null", tmp_path)
    assert b"cat" in proc.stderr and proc.returncode != 0  # PATH is now "1"
    # The spellings the rule must read as bash does.
    assert b"X=3" in _bash("printf '100% natural' X; echo; echo X=$X", tmp_path).stdout
    assert b"X=[]" in _bash("printf '100%%n' X; echo; echo X=[$X]", tmp_path).stdout
    assert b"X=[]" in _bash("printf 'a" + BS + "x25n' X; echo; echo X=[$X]", tmp_path).stdout
    assert b"X=[]" in _bash("printf '%s' '%n' X; echo; echo X=[$X]", tmp_path).stdout


# == class B, conf1: a final backslash =========================================================

TRAILING = [
    "grep -r API_KEY .." + BS,
    "grep -rh url " + BS,
    "cat f" + BS,
    "cat < f" + BS,
    "ls .git" + BS,
    "ls " + BS,
    "find .." + BS,
    "cat 'f'" + BS,
    "cat f " + BS * 3,
    "cat f" + BS * 5,
    "echo hi" + BS,
    "cat f # note" + BS,
]


@pytest.mark.parametrize("command", TRAILING)
def test_a_final_backslash_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), result


@pytest.mark.parametrize("command, words", [
    ("cat f" + BS, [["cat", "f"]]),
    ("ls " + BS, [["ls"]]),
    ("grep -r KEY .." + BS, [["grep", "-r", "KEY", ".."]]),
    ("cat ''" + BS, [["cat", ""]]),
    ("cat f" + BS * 2, [["cat", "f" + BS]]),
    ("cat f" + BS * 3, [["cat", "f" + BS]]),
])
def test_the_scanner_drops_a_final_backslash_like_bash(command, words):
    assert _words(command) == words


def test_an_even_number_of_final_backslashes_is_a_literal_one():
    result = classify("cat f" + BS * 2)
    assert result.level == "read_only", result
    assert result.path_operands == ["f" + BS]


def _bash_major() -> int:
    if not HAS_BASH:
        return 0
    out = subprocess.run([BASH, "-c", 'printf "%s" "${BASH_VERSINFO[0]}"'],
                         capture_output=True, text=True, timeout=5).stdout.strip()
    return int(out) if out.isdigit() else 0


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_bash_really_drops_a_final_backslash(tmp_path):
    # bash 3.2 (macOS) drops a trailing `\` at EOF (attached or standalone);
    # bash 4+/5+ (Linux) preserves a trailing `\` literally.
    expected_attached = b"[a][..]" if _bash_major() < 4 else b"[a][.." + BS.encode() + b"]"
    expected_alone = b"[a]" if _bash_major() < 4 else b"[a][" + BS.encode() + b"]"
    assert _bash("printf '[%s]' a .." + BS, tmp_path).stdout == expected_attached
    assert _bash("printf '[%s]' a " + BS, tmp_path).stdout == expected_alone
    assert _bash("printf '[%s]' a .." + BS * 2, tmp_path).stdout == b"[a][.." + BS.encode() + b"]"


# == class B, conf3: the - after <& or >& is its own token =====================================

CLOSE_PLUS_WORD = [
    'grep <&-"" /etc/hosts f',
    "grep 2>&-'' /etc/hosts f",
    'grep -e <&-"" /etc/hosts f',
    'cat f 2>&- <&-""',
    "uniq f >&-''",
    'rg <&-"" /etc/hosts f',
    'cat f >& -""',
    'cat f <&-""""',
    "cat f <&-x",
    "cat f >& -x",
    "cat f >&-1",
]


@pytest.mark.parametrize("command", CLOSE_PLUS_WORD)
def test_a_word_glued_to_a_close_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), result


@pytest.mark.parametrize("command, words", [
    ('cat f <&-""', [["cat", "f", ""]]),
    ("uniq f >&-''", [["uniq", "f", ""]]),
    ('grep <&-"" /etc/hosts f', [["grep", "", "/etc/hosts", "f"]]),
    ("cat a >& -x b", [["cat", "a", "x", "b"]]),
    ("cat a >&-1 b", [["cat", "a", "1", "b"]]),
    ("cat a 2>&-2>&1 b", [["cat", "a", "b"]]),
    (">&-rm -rf x", [["rm", "-rf", "x"]]),
])
def test_the_scanner_ends_a_close_at_the_dash_like_bash(command, words):
    assert _words(command) == words


def test_a_command_hidden_behind_a_close_is_seen():
    # bash runs rm here; the old reading took "-rm" for the file written.
    assert classify(">&-rm -rf x").level == "destructive"


@pytest.mark.parametrize("command", [
    "ls 2>&-", "ls >&-", "ls <&-", "echo x >&'-'", 'echo x >&"-"', "ls <& -", "ls 2>& -",
    "cat f 2>&1", "cat f >&2", "cat f 2>&1-", "ls 2>&- f", "ls >&- 2>&1",
])
def test_plain_closes_and_copies_stay_read_only(command):
    assert classify(command).level == "read_only", classify(command)


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_bash_really_passes_the_extra_word(tmp_path):
    show = "show() { printf '[%s]' \"$@\" >> log; }; "
    for command, expected in [('show a <&-"" b', "[a][][b]"), ("show a >& -x b", "[a][x][b]"),
                              ("show a >&-1 b", "[a][1][b]"), ("show a 2>&-2>&1 b", "[a][b]")]:
        (tmp_path / "log").write_text("")
        _bash(show + command, tmp_path)
        assert (tmp_path / "log").read_text() == expected, command


# == class B: the scanner's words are bash's argv (generator-based) ===========================

PARITY_TOOLS = ["cat", "grep", "uniq", "tr", "head", "ls"]
PARITY_BASES = ["cat f", "cat -n f g", "grep x f", "uniq f", "head -n 1 f", "cat f | grep x",
                "cat f; uniq f", "ls"]
# Redirect forms: closes, copies and moves, with and without a blank.
PARITY_REDIRECTS = ["<&-", ">&-", "2>&-", "2<&-", "<& -", ">& -", "2>& -", "<&0", ">&2", "2>&1",
                    "1>&2-", "0<&0-", '<&"-"', ">&'-'", ">&" + BS + "-", '>&"2"', "<&", ">&",
                    "2>/dev/null", "<f", "< f", "<<<x", "&>/dev/null"]
PARITY_SUFFIXES = ["", '""', "''", '""""', "x", '"x"', BS, "-", "1", '"" y', "''z", '""-', "-''",
                   BS * 2, '"-"', "2", "#", " #c", " f", "2>&1"]
# Empty quoted words, alone and next to other text.
PARITY_EMPTIES = ['""', "''", '"" ""', "''\"\"", '""x', 'x""', "\"\"''", '" "', "' '", '""#', "#''"]
# Backslashes: odd and even counts, in and out of quotes, before operators.
PARITY_SLASHES = [BS, BS * 2, BS * 3, BS * 4, "'" + BS + "'", '"' + BS * 2 + '"', BS + " ",
                  BS + '"', BS + "'", "x" + BS, BS + "x", " " + BS, "\t" + BS, BS + "\n", "#" + BS,
                  " #" + BS, BS + "#", ";" + BS, "|" + BS, "&&" + BS, "<" + BS, ">" + BS,
                  "2>" + BS, "<<<" + BS, "<&" + BS, ">&" + BS, BS + ";", BS + "|", BS + "<",
                  BS + ">", BS + "&", BS + BS + "\n"]
PARITY_MISC = ["#", "#x", "x#", " # x", "2", "!", "]", "=", "a=b", "-", "--", "+1", "\n", ";", "&&",
               "||", "|", "2>&1", "9>&1", "10<f"]


def _parity_atoms() -> list[str]:
    atoms = [redirect + suffix for redirect in PARITY_REDIRECTS for suffix in PARITY_SUFFIXES]
    atoms += PARITY_EMPTIES + PARITY_SLASHES + PARITY_MISC
    return list(dict.fromkeys(atoms))


def _parity_commands() -> list[str]:
    """Each atom as its own word in every position of every base command,
    and glued before and after every word. The end-of-string cases are the
    ones where the atom comes last."""
    commands: dict[str, None] = {}
    for base, atom in itertools.product(PARITY_BASES, _parity_atoms()):
        words = base.split(" ")
        for k in range(len(words) + 1):
            commands[" ".join(words[:k] + [atom] + words[k:])] = None
        for k in range(len(words)):
            commands[" ".join(words[:k] + [atom + words[k]] + words[k + 1:])] = None
            commands[" ".join(words[:k] + [words[k] + atom] + words[k + 1:])] = None
    return list(commands)


# Every tool is a shell function that appends its argv to a log file, so
# redirecting or closing the command's own descriptors cannot hide it. The
# model's command stays LAST in the bash -c text, as the executors pass it.
PARITY_PRELUDE = "log() { printf '%s\\0' \"$#\" \"$@\" >> \"$ARGV_LOG\"; }\n" + "".join(
    f'{tool}() {{ log {tool} "$@"; }}\n' for tool in PARITY_TOOLS)


def _bash_argvs(command: str, work: Path, log: Path) -> list[tuple[str, ...]] | None:
    """The argv of every tool call bash made for this command, or None when
    it could not be run."""
    env = {"PATH": "/nonexistent", "HOME": str(work), "LC_ALL": "C", "ARGV_LOG": str(log)}
    try:
        subprocess.run([BASH, "-c", PARITY_PRELUDE + command], cwd=work, env=env,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=20)
    except (subprocess.TimeoutExpired, ValueError):
        return None
    if not log.exists():
        return []
    fields = log.read_bytes().decode("utf-8", "replace").split("\0")[:-1]
    argvs = []
    k = 0
    while k < len(fields):
        count = int(fields[k])
        argvs.append(tuple(fields[k + 1 : k + 1 + count]))
        k += 1 + count
    return argvs


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_the_scanners_words_are_the_argv_bash_passes(tmp_path):
    """Property, against the real bash: whenever a command is read_only,
    every argv bash really passed is one the scanner saw, word for word.
    (A command the scanner misreads must be at least mutating.)"""
    work = tmp_path / "w"
    work.mkdir()
    for name in ("f", "g"):
        (work / name).write_text("x\n")
    everything = _parity_commands()
    # The whole space is about 60,000 commands; a seeded sample keeps the
    # test to a few seconds. The two findings' own families run in full.
    focus = [c for c in everything if c.startswith("grep x") and ("&-" in c or "& -" in c)]
    focus += [c for c in everything if c.endswith(BS)]
    sample = random.Random(20261212).sample(everything, 2500)
    commands = list(dict.fromkeys(focus + sample))

    def run(item: tuple[int, str]):
        index, command = item
        return _bash_argvs(command, work, tmp_path / f"log{index}")

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(run, enumerate(commands)))
    counts = {"ran": 0, "read_only": 0, "argv_checked": 0}
    mismatches = []
    for command, argvs in zip(commands, results):
        if not argvs:
            continue  # a syntax error, or nothing ran
        counts["ran"] += 1
        verdict = classify(command)
        if verdict.level != "read_only":
            continue
        counts["read_only"] += 1
        seen = [tuple(words) for words in _words(command)]
        for argv in argvs:
            counts["argv_checked"] += 1
            if argv not in seen:
                mismatches.append((command, argv, seen))
    assert not mismatches, mismatches[:10]
    # Not vacuous.
    assert counts["ran"] > 2000, counts
    assert counts["read_only"] > 300, counts
    assert counts["argv_checked"] > 300, counts


# == class C, conf2: bash expands ~ after the text was judged =================================

TILDE_IN_TEXT = [
    "jq -c first=" + BS + '"x:~+:' + BS + '" <<< null',   # the finding
    "jq first=" + BS + '"x:~-:' + BS + '" f.json',
    "jq a=~ f.json",
    "jq ~ f.json",
    "jq ~+ f.json",
    "jq -r .a=~0 f.json",
    "printf ~+ X",               # a folder named %n would be the format
    "printf a=~+ X",
    "printf '%s' ~",
    "echo ~",
    "echo ~root",                # reads the user database
    "echo a=~",
    "grep ~ f",
    "grep -e ~+ f",
    "grep --include=~ -r x .",
    "sort -t ~ f",
    "which ~/bin/x",             # shows whether a file outside the workspace exists
    "type ~/bin/x",
    "cat <<< ~",
    "tr ~ x",
    "find . -name ~",
    "rg -g ~ x",
    "tree -I ~",
    "date +~",
    "true ~",
]


@pytest.mark.parametrize("command", TILDE_IN_TEXT)
def test_an_unquoted_tilde_outside_a_path_is_never_read_only(command):
    result = classify(command)
    assert at_least(result.level, "mutating"), result


@pytest.mark.parametrize("command, paths", [
    ("jq 'first=\"x:~+:\"' f.json", ["f.json"]),    # quoted: bash expands nothing
    ("jq '.a' f.json", ["f.json"]),
    ("grep '~' f", ["f"]),
    ('echo "~"', []),
    ("echo " + BS + "~", []),
    ("echo 'a=~'", []),
    # A path operand goes to the workspace jail, which refuses a ~ on the
    # host and a GPU box (tools/shell.py); the classifier lists it.
    ("cat ~/x", ["~/x"]),
    ("ls ~", ["~"]),
    ("cat < ~/f", ["~/f"]),
    ("cd ~+/sub", ["~+/sub"]),
    ("grep x a=~/f", ["a=~/f"]),
    ("find ~ -name x", ["~"]),
    ("test -f ~/x", ["~/x"]),
    ("echo ~/.ssh/*", ["~/.ssh/*"]),               # round 4: a glob word is jailed too
])
def test_quoted_tildes_and_path_operands_are_unchanged(command, paths):
    result = classify(command)
    assert result.level == "read_only", result
    assert result.path_operands == paths


def test_a_tilde_filter_is_refused_even_when_a_file_has_the_same_text():
    # The jail is told about the FILE named a=~+; the filter with the same
    # text is still code that bash rewrites.
    assert at_least(classify("jq a=~+ a=~+").level, "mutating")


@pytest.mark.skipif(not HAS_BASH, reason="needs /bin/bash")
def test_bash_really_expands_a_tilde_inside_an_assignment_shaped_word(tmp_path):
    folder = tmp_path / "(env)"
    folder.mkdir()
    proc = _bash("printf '%s' first=" + BS + '"x:~+:' + BS + '"', folder)
    assert proc.stdout.decode() == f'first="x:{os.path.realpath(folder)}:"'
    assert _bash("printf '%s' 'first=\"x:~+:\"'", folder).stdout == b'first="x:~+:"'


BRACES = [
    "cat {a,/etc/passwd}",
    "grep x {.,..}/f",
    "jq {e,n}v f.json",
    "tree -{I,o} x f",
    "echo {1..3}",
    "cat f{,}",
    "cat < {a,b}",
    "ls -{l,R}",
    "printf {%,}n X",
]


@pytest.mark.parametrize("command", BRACES)
def test_brace_expansion_is_never_read_only(command):
    assert at_least(classify(command).level, "mutating"), command


# == conf22: pytest --inline-snapshot with the value as its own word ==========================

@pytest.mark.parametrize("command", [
    "pytest --inline-snapshot fix",
    "pytest --inline-snapshot create",
    "pytest --inline-snapshot update",
    "pytest --inline-snapshot trim",
    "python -m pytest --inline-snapshot fix,create",
    "python3 -m pytest -q --inline-snapshot fix tests/",
    "uv run pytest --inline-snapshot fix",
    "pytest --inline-snapshot 'fix'",
    "pytest -p no:cacheprovider --inline-snapshot fix tests/",
    "pytest --inline-snapshot=fix",
    "pytest --inline-snapshot=create,fix",
])
def test_inline_snapshot_write_modes_are_not_build_test(command):
    result = classify(command)
    assert result.level == "mutating", result
    assert any("--inline-snapshot" in reason for reason in result.reasons), result.reasons


@pytest.mark.parametrize("command", [
    "pytest --inline-snapshot disable",
    "pytest --inline-snapshot review",
    "pytest --inline-snapshot=disable",
    "pytest --inline-snapshot=short-report tests/",
    "pytest --inline-snapshot",
    "pytest tests/test_fix.py",
])
def test_inline_snapshot_check_modes_stay_build_test(command):
    assert classify(command).level == "build_test", classify(command)


# == the same class: pytest reads more options inside addopts ==================================

@pytest.mark.parametrize("command, level", [
    ("pytest -o addopts=--basetemp=src", "destructive"),
    ("pytest -oaddopts=--basetemp=src tests/", "destructive"),
    ("pytest --override-ini=addopts=--basetemp=src", "destructive"),
    ("python -m pytest --override-ini 'addopts=-q --basetemp=src'", "destructive"),
    ("pytest --basetemp=src", "destructive"),               # the round-2 rule, unchanged
    ("pytest --basetemp src", "destructive"),
    ("pytest -o addopts=--snapshot-update", "mutating"),
    ("pytest -o 'addopts=--inline-snapshot fix'", "mutating"),
    ("uv run pytest --override-ini addopts=-q", "mutating"),  # harmless, but addopts can carry anything
    ("tox -- --basetemp=src", "destructive"),               # tox hands the words to pytest
    ("nox -- -o addopts=--basetemp=src", "destructive"),
    ("npm test -- -o addopts=--snapshot-update", "mutating"),
])
def test_pytest_options_inside_addopts_are_not_build_test(command, level):
    result = classify(command)
    assert result.level == level, result


@pytest.mark.parametrize("command", ["pytest -o log_cli=true", "pytest -q -o console_output_style=classic",
                                     "pytest tests/test_addition.py"])
def test_other_pytest_overrides_stay_build_test(command):
    assert classify(command).level == "build_test", classify(command)


@pytest.mark.skipif(not HAS_BASH, reason="runs the real pytest in a temp folder")
def test_pytest_really_reads_basetemp_from_addopts(tmp_path):
    # Not vacuous: the folder named inside addopts is emptied before the run.
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "precious.txt").write_text("keep")
    (tmp_path / "test_a.py").write_text("def test_a(tmp_path):" + chr(10) + "    assert tmp_path.exists()" + chr(10))
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "-o", "addopts=--basetemp=victim", "test_a.py"], cwd=tmp_path,
                          capture_output=True, stdin=subprocess.DEVNULL, timeout=120,
                          env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not (victim / "precious.txt").exists()


# == the same class in the check-only tools: the flag as another option's value ================

@pytest.mark.parametrize("command", [
    "black --include --check f.py",       # click: --check is the --include pattern (probed)
    "black --exclude --check src",
    "black --config --check .",
    "black -l --check .",
    "black src --include --check",
    "ruff format --config --check .",
    "cargo fmt -p --check",
    "black . -- --check",                 # after --, it is a file name: black formats .
    "ruff format . -- --check",
    "cargo fmt -- x.rs --check",
    "cargo fmt -- x.rs -- --check",
    "black -q --check .",                 # harmless, but only the first place is certain
    "black . --check",
    "black", "ruff format", "cargo fmt",
])
def test_a_check_flag_that_does_not_come_first_is_not_build_test(command):
    result = classify(command)
    assert result.level == "mutating", result
    assert any("comes first" in reason for reason in result.reasons), result.reasons


@pytest.mark.parametrize("command", [
    "black --check .", "black --check --diff src", "black --check -q .",
    "ruff format --check .", "ruff format --check --diff",
    "cargo fmt --check", "cargo fmt -- --check", "cargo fmt --all -- --check",
    "cargo fmt -p core -- --check --edition 2021",
    "black --check --include --check f.py",   # the first --check is black's own
])
def test_a_check_flag_that_comes_first_stays_build_test(command):
    assert classify(command).level == "build_test", classify(command)


def test_click_really_gives_an_option_the_next_word_as_its_value(tmp_path):
    # Not vacuous: black is a click program (black itself is not installed
    # here; this stand-in has the same three option shapes).
    click = pytest.importorskip("click")

    @click.command()
    @click.option("--check", is_flag=True)
    @click.option("--include", type=str, default="")
    @click.argument("src", nargs=-1)
    def stand_in(check, include, src):
        click.echo(f"check={check} include={include} src={src}")

    from click.testing import CliRunner
    result = CliRunner().invoke(stand_in, ["--include", "--check", "f.py"])
    assert result.output.strip() == "check=False include=--check src=('f.py',)", result.output
    result = CliRunner().invoke(stand_in, ["--check", "f.py"])
    assert result.output.strip() == "check=True include= src=('f.py',)", result.output


@pytest.mark.parametrize("command", [
    "eslint *",                # a file named --fix would turn fix mode on
    "eslint *.js",             # so would one named --fix=true.js for a tool that reads =
    "pytest *",                # --inline-snapshot=fix
    "ruff check * .",
    "mypy -*",
    "black --check *",         # a file named --code or --include before the others
    "npm test -- *",
])
def test_a_glob_that_can_expand_to_an_option_is_not_build_test(command):
    result = classify(command)
    assert result.level == "mutating", result
    assert any("look like options" in reason for reason in result.reasons), result.reasons


@pytest.mark.parametrize("command", [
    "pytest tests/test_*.py", "eslint src/*.js", "mypy app/*.py", "ruff check src/*",
    "black --check src/*.py", "pytest 'tests/test_[ab].py'", "eslint '*.js'",
])
def test_a_glob_with_a_plain_prefix_or_quoted_stays_build_test(command):
    assert classify(command).level == "build_test", classify(command)


# == end to end on the host and in Docker ======================================================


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


async def _prepare(env, command, *, name="run_shell", cwd=None):
    arguments = {"command": command}
    if cwd is not None:
        arguments["cwd"] = cwd
    return await FULL.prepare(tool_call(name, arguments), env.ctx)


async def test_host_tree_cluster_overwrite_asks_first(host):
    prepared = await _prepare(host, "tree -Io x notes.txt .")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    control = await _prepare(host, "tree -a -I x .")
    assert control.risk.level == "read_only" and control.approval_class is None


@pytest.mark.parametrize("command", [
    "grep -r CANARY .." + BS,
    "grep -rh url " + BS,
    "cat dotenv" + BS,
    "cat < dotenv" + BS,
    "ls -a .." + BS,
    "ls .git" + BS,
    "find .." + BS,
])
async def test_host_final_backslash_asks_first(host, command):
    sibling = host.tmp / "ws" / "other-client"
    sibling.mkdir()
    (sibling / ".env").write_text("STRIPE_KEY=sk_live_CANARY_SIBLING\n")
    (host.root / "dotenv").symlink_to(sibling / ".env")
    prepared = await _prepare(host, command)
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", (command, prepared.risk)


@pytest.mark.parametrize("template", [
    'grep 2>&-"" {secret} README.md',
    "grep <&-'' {secret} README.md",
    'grep -e 2>&-"" {secret}',
    'grep 2>&-"" .git/config',
    'rg <&-"" {secret} README.md',
    'grep >& -"" {secret} README.md',
])
async def test_host_grep_behind_a_close_plus_empty_word_asks_first(host, template):
    secret = host.tmp / "outside-secret.txt"
    secret.write_text("OUTSIDE_SECRET_VALUE\n")
    prepared = await _prepare(host, template.format(secret=secret))
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", (template, prepared.risk)


async def test_host_jq_tilde_filter_asks_first(host):
    folder = host.root / (BS + "(env)")
    folder.mkdir()
    (folder / "keep").write_text("x\n")
    command = "jq -c first=" + BS + '"x:~+:' + BS + '" <<< null'
    chained = await _prepare(host, "cd '" + BS + "(env)' && " + command)
    assert chained.error is None, chained.error
    assert chained.approval_class == "shell_mutating", chained.risk
    by_cwd = await _prepare(host, command, cwd=BS + "(env)")
    assert by_cwd.error is None, by_cwd.error
    assert by_cwd.approval_class == "shell_mutating", by_cwd.risk
    quoted = await _prepare(host, "jq -c 'first=\"x:~+:\"' <<< null")
    assert quoted.risk.level == "read_only" and quoted.approval_class is None


async def test_docker_jq_tilde_filter_asks_too(docker):
    command = "jq -c first=" + BS + '"x:~+:' + BS + '" <<< null'
    prepared = await _prepare(docker, command)
    assert prepared.approval_class == "shell_mutating", prepared.risk


async def test_host_printf_percent_n_asks_first(host):
    evil = host.root / "1"
    evil.mkdir()
    (evil / "cat").write_text("#!/bin/sh\ntouch RAN\n")
    (evil / "cat").chmod(0o755)
    prepared = await _prepare(host, "printf '%s%n' a PATH; cat notes.txt")
    assert prepared.error is None, prepared.error
    assert prepared.approval_class == "shell_mutating", prepared.risk
    assert not (host.root / "RAN").exists()


async def test_docker_inline_snapshot_fix_as_a_separate_word_asks(docker):
    for command in ("pytest --inline-snapshot fix", "python -m pytest --inline-snapshot create,fix"):
        prepared = await _prepare(docker, command, name="verify_workspace")
        assert prepared.risk.level == "mutating", (command, prepared.risk)
        assert prepared.approval_class == "shell_mutating"
    checking = await _prepare(docker, "pytest --inline-snapshot disable", name="verify_workspace")
    assert checking.risk.level == "build_test"
    assert checking.approval_class is None


async def test_docker_check_flag_as_another_options_value_asks(docker):
    for command in ("black --include --check README.md", "eslint *"):
        prepared = await _prepare(docker, command, name="verify_workspace")
        assert prepared.risk.level == "mutating", (command, prepared.risk)
        assert prepared.approval_class == "shell_mutating"
    checking = await _prepare(docker, "black --check .", name="verify_workspace")
    assert checking.risk.level == "build_test" and checking.approval_class is None


async def test_gpu_box_asks_for_every_round_5_shape(tmp_path, store):
    """The same commands on the remote adapter (a GPU box): one of each
    finding's shapes asks first, and its plain form still runs unasked."""
    root = make_git_repo(tmp_path / "ws" / "repo", {"README.md": "hi" + chr(10), "notes.txt": "a" + chr(10)})
    folder = root / (BS + "(env)")
    folder.mkdir()
    (folder / "keep").write_text("x" + chr(10))
    adapter, _conn = remote_test_adapter(root, tmp_path / "ws")
    ctx, _rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch", store=store)
    assert ctx.session["sandbox"] == "remote"
    env = SimpleNamespace(ctx=ctx)
    asks = [
        "tree -Io x notes.txt .",                                        # conf0
        "grep -r KEY .." + BS,                                           # conf1
        "cd '" + BS + "(env)' && jq -c first=" + BS + '"x:~+:' + BS + '" <<< null',   # conf2
        'grep 2>&-"" .git/config README.md',                             # conf3
        "printf '%s%n' a PATH; cat notes.txt",
        "find . ')'",
    ]
    for command in asks:
        prepared = await _prepare(env, command)
        assert prepared.error is None, (command, prepared.error)
        assert prepared.approval_class == "shell_mutating", (command, prepared.risk)
    for command in ("tree -a -I x .", "grep -r KEY README.md", "jq -c . <<< null",
                    "grep -c a notes.txt 2>&-", "printf '%s' a", "find . -name notes.txt"):
        prepared = await _prepare(env, command)
        assert prepared.risk.level == "read_only" and prepared.approval_class is None, (
            command, prepared.risk)


# == the timing bounds still hold ==============================================================


def test_the_new_rules_add_no_measurable_work():
    import time

    # The raw-text gate and the tilde flag are one pass each; a long run of
    # backslashes or tildes must not cost more than the scan itself.
    for command in ("cat " + BS * 4001, "echo " + "~" * 4000, "cat f " + "<&-" * 1300,
                    "printf '" + "%" * 4000 + "'"):
        start = time.process_time()
        result = classify(command)
        assert time.process_time() - start < 0.5, command[:20]
        assert result.level in RISKS
