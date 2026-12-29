"""Shell command risk classifier for the agent harness (Phase 119). PURE.

What this module is for
-----------------------
Before run_shell or verify_workspace runs a command, the harness asks
``classify(command)`` how risky it is. The answer is one of ``RISKS``:

    read_only < build_test < mutating < network < destructive

and the approval policy (approvals.py, DESIGN section 8.2 and 20.5) maps the
level to an approval class. On a host sandbox (no Docker) every level except
``read_only`` asks a human first, so ``read_only`` is the one verdict that
lets a model-written command run on the user's machine unasked. That is why
this module is built around one rule:

    read_only is an ALLOWLIST. A command is read_only only when every
    segment is a command on the READ_ONLY table, every option it carries is
    on that command's allowed list, and nothing in it can expand into
    something we did not see (variables, command substitution, braces,
    risky globs). Anything unknown is ``mutating``.

``build_test`` is a second, smaller allowlist (BUILD_TEST). ``network`` and
``destructive`` are found by rules that look for known dangerous commands
(DESTRUCTIVE_COMMANDS, NETWORK_COMMANDS, the git/docker/rm rules, ...).

``Risk.path_operands`` lists every argument of the read_only segments that
names a file or directory (cat's files, find's start paths, cd's directory,
``< input`` redirects). The classifier cannot check them, because it does
no I/O; the run_shell tool checks each one against the workspace jail
(DESIGN 20.3) and re-classifies the command as ``mutating`` when one points
outside it. Patterns (grep's PATTERN, find -name's value) are not paths.

Guarantees and limits (read this before changing the approval policy)
--------------------------------------------------------------------
- GUARANTEED: nothing off the READ_ONLY table is ever ``read_only``;
  nothing off the BUILD_TEST table is ever ``build_test``; everything else
  is at least ``mutating``.
- GUARANTEED (the fail-safe syntax gate): ``read_only`` and ``build_test``
  only come from a conservative subset of shell syntax. A command is at
  least ``mutating`` when it has a backslash-newline line continuation, a
  backslash as its last character (bash drops it; round 5), a
  NUL, a carriage return or another control character, text that is not
  valid Unicode, ``$'...'`` or ``$"..."`` quoting, a background job
  (``cmd &``), a non-ASCII character directly before ``\\``, ``|`` or a
  backquote (legacy CJK locales read the two as one character), or a
  ``$`` directly before a non-ASCII character (bash 3.2 can read it as a
  variable name, even in UTF-8; round 3, see _LEGACY_DOLLAR_RE), or
  more than READ_ONLY_MAX_CHARS characters. Twice a scanner bug let a
  command run unasked (comments and here-documents in review round 1,
  ``$\\<newline>(cmd)`` in round 2); the gate does not depend on the
  scanner being right about any of these.
- GUARANTEED: every word a read_only command may open as a file is in
  ``path_operands``, under both the GNU reading (options anywhere, ``--``
  ends them) and the BSD one (macOS: every word from the first operand on
  is a file, ``-n`` and ``--`` included). A lone ``-`` is always there too.
  So is every word whose unquoted glob makes bash read a folder other than
  the working directory (one with a ``/`` or a leading ``~``), echo's and
  printf's included; a glob anywhere else in a read_only command is
  refused or, with no ``/``, reads only the working directory, which the
  jail already checks.
- GUARANTEED: every word a read_only command receives is the word this
  module read, or a path operand handed to the jail as written. Two rules
  make that so (review round 5). (1) The scanner's words are bash's argv:
  a test compares them with the argv the real /bin/bash passes, over
  generated redirect forms, empty quoted words and trailing backslashes.
  (2) Nothing bash expands later is left in a word: a variable, a
  substitution, a brace or ``$'...'`` anywhere makes the command
  ``mutating``; an unquoted ``~`` is allowed only in a path operand (the
  jail refuses every ``~``); a glob only as the item above says.
- GUARANTEED: options are read the way the TOOL reads them, not only the
  way getopt does. Each row of READ_ONLY says how its tool reads a word of
  short options (_Spec.short_options): tree and jq have parsers of their
  own, rg drops an ``=``, nvidia-smi could not be probed. bash's printf is
  checked as the small language it is (``-v`` and ``%n`` assign variables).
- NOT GUARANTEED: that a read_only command ends soon or stays small.
  Follow modes are refused (tail -f, tail +1f), but a huge count or width
  (macOS ``tail -n 99999999999`` on a pipe, ``cut -c 99999999999``,
  ``grep -B 999999999``, ``printf '%500000000d'``; all probed) or a jq
  loop uses memory or time until the shell timeout stops it.
- GUARANTEED: a word is a number (a descriptor in ``2>``, ``>&2``, an option
  value) only when it is ASCII 0-9, as bash and the tools read it. Never
  ``\\d`` or ``str.isdigit()`` on shell text: both accept ², ٣ and ２
  (review round 4). The rules that only RAISE a level may match more.
- GUARANTEED: the work is bounded. At most ANALYSE_MAX_CHARS characters
  are read, with a budget for re-reading nested parts and for rebasing
  paths across ``cd``; a command over either limit is ``destructive`` (the
  most cautious answer).
- BEST EFFORT: telling ``network`` and ``destructive`` apart from plain
  ``mutating``. An obfuscated command (``x=rm; $x -rf /``) can only be seen
  as ``mutating``. So un-gating ``shell_mutating`` while gating
  ``shell_destructive`` is a convenience, not a security boundary.

What this module must never do
------------------------------
- Never do I/O: no filesystem, no subprocess, no environment reads. It sees
  only the command text.
- Never look through a wrapper (env, timeout, xargs, sh -c, ...) to grant a
  LOWER level. Looking through wrappers is only ever used to find a HIGHER
  one (so ``timeout 5 rm -rf x`` is destructive, but ``timeout 5 ls`` is
  mutating, never read_only).
- Never put the value of an environment assignment, a URL or a variable
  expansion into a reason. Reasons are shown to people and stored; values
  can be secrets.

Why a hand-written scanner instead of shlex
-------------------------------------------
``shlex.shlex(..., punctuation_chars=True)`` removes quotes, after which
``echo ';'`` and ``echo ;`` look identical, and the split would be wrong.
The scanner below follows bash's own quoting rules and records, for every
word, which characters were quoted and what bash will still do to it
(variable expansion, command substitution, globbing, brace expansion).
"""

from __future__ import annotations

import posixpath
import re
import string
from dataclasses import dataclass, field

__all__ = ["RISKS", "Risk", "classify", "max_level"]

# Ordered by severity, lowest first. Code compares levels by their position.
RISKS = ("read_only", "build_test", "mutating", "network", "destructive")
_RANK = {level: rank for rank, level in enumerate(RISKS)}


@dataclass(frozen=True)
class Risk:
    """The classifier's verdict for one command string."""

    level: str
    reasons: list[str] = field(default_factory=list)
    # Arguments of the read_only segments that name files or directories,
    # exactly as bash will see them after quote removal. The run_shell tool
    # resolves each against the workspace root (DESIGN 20.3).
    path_operands: list[str] = field(default_factory=list)
    # The subset that a read_only segment reads RECURSIVELY, file contents
    # included (grep -r); "." means the directory the command starts in.
    # grep -r walks into .git, and .git/config can hold a token in a remote
    # URL (probed), so the run_shell tool should refuse any of these whose
    # real path contains the session's git dir.
    recursive_operands: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.level not in _RANK:
            raise ValueError(f"unknown risk level {self.level!r}; expected one of {RISKS}")


def max_level(a: str, b: str) -> str:
    """Return the more severe of two risk levels."""
    for level in (a, b):
        if level not in _RANK:
            raise ValueError(f"unknown risk level {level!r}; expected one of {RISKS}")
    return a if _RANK[a] >= _RANK[b] else b


# ===========================================================================
# TABLES. These are the policy. Each one is meant to be read and audited.
# ===========================================================================


@dataclass(frozen=True)
class _Spec:
    """How one read_only command may be called."""

    flags: frozenset[str]  # options that take no value
    valued: dict[str, str]  # option -> kind of value it takes (see _VALUE_CHECKS)
    operands: str  # how to read non-option words (see _check_read_only)
    max_operands: int | None = None
    numeric_shorthand: bool = False  # head -50 means head -n 50
    # True when the tool reads options after operands as options on every
    # platform we run on (probed: macOS grep and rg do; macOS cat, head,
    # tail, wc, ls, stat, du, df, cmp, cut and uniq do NOT, they read
    # `cat f -n` and `cat f --` as files named -n and --). False is always
    # safe: the late words are then also checked as paths. macOS sort,
    # file, jq and tree permute too (probed), but stay False here: it only
    # costs a few extra path checks.
    permutes: bool = False
    # How the tool reads a word of short options (`-abc`, `-n5`).
    # _parse_options reads one the way getopt(3) does, and that is only
    # right for a tool that really uses getopt (review round 5, conf0):
    #   getopt     `-n5` or `-n 5`; in a cluster, everything after the valued
    #              letter is its value (`-rk2` is -r -k 2). Probed on macOS
    #              and read from the GNU sources for every tool that has it.
    #   no_equals  the same, except that `-e=x` means the value `x`, not
    #              `=x` (rg: its lexopt parser, and clap before it, drop the
    #              `=`; probed). A value written that way is refused.
    #   separate   the tool has its own parser. A valued letter is accepted
    #              only as the LAST letter of its cluster, with the value as
    #              the next word (`tree -aL 2`): the one form every parser
    #              reads the same way. tree takes the value from the next
    #              word and reads the rest of the cluster as MORE options,
    #              so `tree -Io x f` is -I x -o f and overwrote f (probed).
    #   single     the parser could not be probed or read. Every option is
    #              a word of its own; letters are never combined.
    # A new tool must say which (test_every_tool_names_how_it_reads...).
    short_options: str = "getopt"


def _spec(
    flags: str = "",
    valued: dict[str, str] | None = None,
    operands: str = "paths",
    max_operands: int | None = None,
    numeric_shorthand: bool = False,
    permutes: bool = False,
    short_options: str = "getopt",
) -> _Spec:
    return _Spec(
        frozenset(flags.split()), dict(valued or {}), operands, max_operands, numeric_shorthand, permutes, short_options
    )


# The read_only allowlist (DESIGN 9 as revised). Operand modes:
#   paths     every operand is a file or directory (goes to path_operands)
#   pattern   first operand is a search PATTERN, the rest are paths; when -e
#             (or rg --files) is given, every operand is a path
#   jq        first operand is the jq filter, the rest are paths
#   text      operands are plain words (names, sets), never paths
#   anything  no option parsing at all; every word is text (echo, true)
#   none      no operands allowed
#   cd / date / test / find / printf   special rules, see _check_read_only
# Short flags may be combined (ls -la) when every letter is allowed.
READ_ONLY: dict[str, _Spec] = {
    # Listing and reading files.
    # --color's value is OPTIONAL in ls and grep, so it is only ever taken
    # attached (--color=never): `ls --color never f` lists a file named never.
    "ls": _spec("-a -A -l -h -R -t -S -r -1 -d -F -G", {"--color": "never_attached"}),
    "cat": _spec("-n -b -A -e -t -v"),
    # No -f/-F/--follow: following a file never ends on its own. Nor tail's
    # obsolete `+1f FILE`, which follows too (see _check_read_only).
    "head": _spec("", {"-n": "count", "-c": "count"}, numeric_shorthand=True),
    "tail": _spec("", {"-n": "count", "-c": "count"}, numeric_shorthand=True),
    "wc": _spec("-l -w -c -m"),
    "stat": _spec(""),
    "file": _spec("-b"),
    "du": _spec("-s -h -a -c", {"-d": "number"}),
    "df": _spec("-h -k"),
    # No -o (writes a file) and no -l (follows symlinks out of the tree).
    # tree does not use getopt: `-L 2` and `-I PATTERN` only as separate
    # words (see _Spec.short_options). Its long options match exactly.
    "tree": _spec("-a -d -h --noreport", {"-L": "number", "-I": "text"}, short_options="separate"),
    # diff is NOT here although DESIGN 9 lists it: diff follows symlinks when
    # it compares directories (probed on this Mac: `diff a b` and `diff -r a b`
    # printed the contents of a file outside the workspace through a symlink
    # inside it), so its path operands cannot be jailed. cmp refuses directories.
    "cmp": _spec("-s"),
    # No -o/--output (writes), --compress-program (runs a program), -T.
    "sort": _spec("-n -r -u -h -V", {"-k": "text", "-t": "text"}),
    # uniq IN OUT writes OUT, so at most one operand.
    "uniq": _spec("-c -d -u", max_operands=1),
    "cut": _spec("", {"-d": "text", "-f": "text", "-c": "text"}),
    # Searching. No -R/--dereference-recursive (follows symlinks out of the
    # tree) and no -f (reads patterns from a file).
    "grep": _spec(
        "-n -i -v -c -l -L -E -F -w -x -o -h -H -r",
        {
            "-e": "pattern",
            "-m": "number",
            "--include": "glob",
            "--exclude": "glob",
            "--exclude-dir": "glob",
            "--color": "never_attached",  # `grep --color never f` searches f for "never"
            "-A": "number",
            "-B": "number",
            "-C": "number",
        },
        operands="pattern",
        permutes=True,
    ),
    # No --pre/--pre-glob (runs a program per file), -L/--follow, -z/--search-zip.
    # No -u/--hidden either, although DESIGN 9 lists them: with them rg reads
    # .git/config (probed). Without them rg STILL reads it when a -g glob or a
    # `!.git/` line in an ignore file whitelists it, or when it runs inside
    # .git (all probed), so every rg reports its start directories as
    # recursive operands, like grep -r. rg's --color requires its value, so
    # the separate word really is the value.
    "rg": _spec(
        "-n -i -v -c -l -F -w -S --no-heading --files",
        {
            "-g": "glob",
            "--glob": "glob",
            "-t": "text",
            "-e": "pattern",
            "-m": "number",
            "--max-count": "number",
            "-A": "number",
            "-B": "number",
            "-C": "number",
            "--color": "never",
        },
        operands="pattern",
        permutes=True,
        short_options="no_equals",
    ),
    "find": _spec(operands="find"),  # predicates: see FIND_NO_VALUE / FIND_ONE_VALUE
    # No -f (program file), --rawfile/--slurpfile (read other files), -L.
    # jq has its own parser too. Flag letters may be combined (-rc; probed
    # on jq 1.8, and jq 1.6 looks for each letter anywhere in the word), and
    # it has no valued short option on this list.
    "jq": _spec("-r -c -S -e", {"--arg": "name_value"}, operands="jq", short_options="separate"),
    # Text only.
    "echo": _spec(operands="anything"),
    "printf": _spec(operands="printf"),
    "true": _spec(operands="anything"),
    "false": _spec(operands="anything"),
    "tr": _spec("-c -C -d -s", operands="text", max_operands=2),
    "which": _spec(operands="text"),
    # Only `type -t NAME` (prints a kind: function, file, ...) and
    # `type -P NAME` (prints a path from PATH). A plain `type NAME` prints
    # the whole body of a shell function, and on a GPU box or in Docker
    # the login profile defines functions from files outside the
    # workspace (review round 16). See _read_only_operands.
    "type": _spec("-t -P", operands="text"),
    "id": _spec(operands="text"),
    # System facts.
    "pwd": _spec(operands="none"),
    "whoami": _spec(operands="none"),
    "uname": _spec("-a -m -r -s", operands="none"),
    "date": _spec("-u", operands="date"),  # only +FORMAT operands: others can set the clock
    # No -f/--filename (writes), -r (resets a GPU), -pm or any other setter.
    # Not installed on a Mac and closed source, so never probed or read,
    # and it has options of several letters after one dash (-pm, -lms).
    # Only the documented spellings are accepted: `-L` and `-q` each as a
    # word of its own, and `--query-gpu=FIELDS --format=FORMAT` (the values
    # are attached-only kinds, see _ATTACHED_ONLY_KINDS).
    "nvidia-smi": _spec(
        "-L -q", {"--query-gpu": "gpu_fields", "--format": "gpu_format"}, operands="none", short_options="single"
    ),
    # Shell builtins.
    "cd": _spec(operands="cd"),
    "test": _spec(operands="test"),
    "[": _spec(operands="test"),
}

# find: the only predicates allowed in a read_only find. Anything else
# (-exec*, -ok*, -delete, -fprint*, -fls, -printf, -L, -H, -follow, ...) is not.
FIND_NO_VALUE = frozenset({"-empty", "-print", "-print0", "-not", "!", "-o", "-a", "-or", "-and", "(", ")"})
FIND_ONE_VALUE = {
    "-name": "text",
    "-iname": "text",
    "-path": "text",
    "-ipath": "text",
    "-type": "find_type",
    "-maxdepth": "number",
    "-mindepth": "number",
    "-size": "find_size",
    "-mtime": "find_time",
    "-mmin": "find_time",
    "-newer": "path",
}

# test / [ : one file test on one path, optionally negated with !.
FILE_TESTS = frozenset({"-e", "-f", "-d", "-s", "-r", "-w", "-x", "-L", "-h"})

# Commands that run another command. Never read_only; looked through only to
# find something WORSE (timeout 5 rm -rf x is destructive). Value: the
# options that take a separate value, so the wrapped command can be found.
WRAPPERS: dict[str, frozenset[str]] = {
    "env": frozenset({"-u", "--unset", "-C", "--chdir", "-P"}),
    "time": frozenset({"-f", "--format", "-o", "--output"}),
    "nice": frozenset({"-n", "--adjustment"}),
    "nohup": frozenset(),
    "timeout": frozenset({"-s", "--signal", "-k", "--kill-after"}),
    "command": frozenset(),
    "builtin": frozenset(),
    "xargs": frozenset(
        {"-I", "-n", "-P", "-L", "-d", "-E", "-s", "-a", "--arg-file", "--delimiter", "--max-args", "--max-procs"}
    ),
    "watch": frozenset({"-n", "--interval"}),
    "stdbuf": frozenset({"-i", "-o", "-e", "--input", "--output", "--error"}),
    "exec": frozenset({"-a"}),
    "setsid": frozenset(),
    "ionice": frozenset({"-c", "--class", "-n", "--classdata", "-p", "--pid", "-P", "--pgid", "-u", "--uid"}),
    "taskset": frozenset(),
}
# Wrappers whose first non-option word is not the command (timeout's duration,
# taskset's CPU mask).
_WRAPPER_LEADING_OPERANDS = {"timeout": 1, "taskset": 1}

# Shells: `sh -c 'script'` is classified by also analysing the script.
SHELLS = frozenset({"bash", "sh", "zsh", "dash", "ksh", "mksh", "ash", "fish", "csh", "tcsh"})

# Interpreters, pagers and editors can run code (awk's system(), less's !cmd,
# vim's :!cmd). Never read_only; used here only to word the reason.
_INTERPRETER_RE = re.compile(
    r"(?:sed|g?awk|mawk|nawk|perl\d*|python[\d.]*|pypy\d*|node(?:js)?|deno|bun|ruby|irb|php|lua\w*"
    r"|Rscript|julia|tclsh|osascript|bash|sh|zsh|dash|ksh|mksh|fish|csh|tcsh"
    r"|less|more|most|man|vi\w*|nvim|nano|pico|emacs|ed|ex)",
    re.ASCII,  # program names are matched byte for byte; see _ASCII_DIGITS
)

# Always destructive, whatever the arguments.
DESTRUCTIVE_COMMANDS: dict[str, str] = {
    "sudo": "'sudo' runs a command with elevated privileges",
    "su": "'su' runs a command as another user",
    "doas": "'doas' runs a command with elevated privileges",
    "dd": "'dd' writes raw bytes to files or disks",
    "shred": "'shred' overwrites files so they cannot be recovered",
    "wipefs": "'wipefs' erases filesystem signatures",
    "fdisk": "'fdisk' rewrites disk partition tables",
    "sfdisk": "'sfdisk' rewrites disk partition tables",
    "gdisk": "'gdisk' rewrites disk partition tables",
    "sgdisk": "'sgdisk' rewrites disk partition tables",
    "parted": "'parted' rewrites disk partition tables",
    "blkdiscard": "'blkdiscard' discards every block of a device",
    "mkswap": "'mkswap' formats a device",
    "mke2fs": "'mke2fs' formats a device",
    "truncate": "'truncate' cuts files to a size, losing their contents",
    "pkill": "'pkill' kills processes by name",
    "killall": "'killall' kills processes by name",
    "killall5": "'killall5' kills every process",
    "shutdown": "'shutdown' stops the machine",
    "reboot": "'reboot' restarts the machine",
    "halt": "'halt' stops the machine",
    "poweroff": "'poweroff' stops the machine",
}

# Always network, whatever the arguments.
NETWORK_COMMANDS = frozenset(
    {
        "curl", "wget", "ssh", "scp", "sftp", "nc", "ncat", "netcat", "socat", "telnet", "ftp",
        "npx", "bunx", "pnpx", "uvx", "apt", "apt-get", "brew",
        "aria2c", "lftp", "mosh", "aws", "gsutil", "gcloud", "az", "rclone", "s3cmd",
        "http", "https", "dig", "nslookup",
    }
)  # fmt: skip

# Network when the first positional words (options skipped) match.
NETWORK_SUBCOMMANDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "pip": (("install",), ("download",)),  # also pip3, pip3.11 (see _network_subcommand_findings)
    "uv": (
        ("pip", "install"), ("pip", "sync"), ("add",), ("sync",), ("lock",),
        ("tool", "install"), ("tool", "run"), ("python", "install"),
    ),
    "pipx": (("install",), ("run",)),
    "poetry": (("add",), ("install",), ("lock",), ("update",)),
    "npm": (("install",), ("i",), ("ci",), ("add",), ("update",), ("publish",), ("exec",)),
    "pnpm": (("install",), ("i",), ("add",), ("dlx",), ("update",)),
    "yarn": (("add",), ("install",), ("dlx",)),
    "bun": (("install",), ("i",), ("add",), ("x",)),
    "cargo": (("install",), ("add",), ("update",), ("fetch",), ("publish",)),
    "go": (("get",), ("install",), ("mod", "download"), ("mod", "tidy")),
    "gem": (("install",),),
    "conda": (("install",), ("create",), ("update",)),
    "mamba": (("install",), ("create",), ("update",)),
    "micromamba": (("install",), ("create",), ("update",)),
    "huggingface-cli": (("download",), ("upload",), ("login",)),
    "hf": (("download",), ("upload",), ("auth",)),
}  # fmt: skip

# The build_test allowlist: these exact leading words, then anything.
BUILD_TEST: tuple[tuple[str, ...], ...] = (
    ("pytest",), ("py.test",),
    ("python", "-m", "pytest"), ("python", "-m", "unittest"),  # python3, python3.11 too
    ("uv", "run", "pytest"), ("uv", "run", "python", "-m", "pytest"),
    ("tox",), ("nox",),
    ("npm", "test"), ("npm", "run", "test"), ("npm", "run", "build"), ("npm", "run", "lint"),
    ("npm", "run", "typecheck"), ("npm", "run", "check"),
    ("pnpm", "test"), ("pnpm", "build"), ("pnpm", "lint"),
    ("yarn", "test"), ("yarn", "build"), ("yarn", "lint"),
    ("tsc",), ("jest",), ("vitest",), ("eslint",),
    ("ruff", "check"), ("mypy",), ("pyright",),
    ("cargo", "build"), ("cargo", "test"), ("cargo", "check"), ("cargo", "clippy"),
    ("go", "build"), ("go", "test"), ("go", "vet"),
    ("ctest",), ("mvn", "test"), ("mvn", "verify"),
    ("gradle", "test"), ("gradle", "build"), ("./gradlew", "test"), ("./gradlew", "build"),
    ("bazel", "test"), ("bazel", "build"),
    ("swift", "build"), ("swift", "test"),
    ("dotnet", "build"), ("dotnet", "test"),
)  # fmt: skip
# build_test only with a flag (without it these tools rewrite files). The
# flag must be the FIRST word after the leading words: `black --check .`.
# There it is the tool's own option for certain. Anywhere later it may be
# another option's VALUE, or come after a `--` that ends the options, and
# the tool then rewrites files after all: `black --include --check f.py`
# reads `--check` as the --include pattern (black is a click program, and
# click gives an option that needs a value the next word whatever it looks
# like; probed with a stand-in, black is not installed here). Same class as
# review round 5, conf22. The third field: the flag may instead be the
# first word after the first `--`, because cargo hands those words to
# rustfmt (`cargo fmt --all -- --check`, the usual spelling in CI).
BUILD_TEST_NEEDS_FLAG: tuple[tuple[tuple[str, ...], str, bool], ...] = (
    (("ruff", "format"), "--check", False),
    (("black",), "--check", False),
    (("cargo", "fmt"), "--check", True),
)
# Flags that turn a lint or test run into an EDIT of the project's files.
# build_test runs without asking in the Docker sandbox (owner decision 1:
# "build/test"), and DESIGN 9 already draws this line for formatters: they
# are build_test only in their --check mode (BUILD_TEST_NEEDS_FLAG). A fix
# mode is the same kind of edit, so it is mutating, whatever tool it is
# passed to (`npm run lint -- --fix` reaches eslint). Matched on the name
# before any "=". eslint's --fix-dry-run and --fix-type write nothing.
# Review round 3, cont0. Best effort only: a project's own lint script or
# test suite can still rewrite files with no flag at all; the checkpoint
# taken before every build_test command is what makes that undoable.
_FIX_FLAGS = frozenset({
    "--fix", "--fix-only", "--unsafe-fixes", "--add-noqa",
    # pytest plugins that rewrite their stored snapshots or expected files:
    # syrupy, pytest-regressions (review round 4, cont0, same class).
    "--snapshot-update", "--force-regen", "--regen-all",
})  # fmt: skip
# jest and vitest rewrite their committed snapshot files with these.
_SNAPSHOT_RUNNERS = frozenset({
    ("jest",), ("vitest",), ("npm", "test"), ("npm", "run", "test"), ("pnpm", "test"), ("yarn", "test"),
})  # fmt: skip
# Also `--u`: jest's yargs and vitest's cac both read a long option named
# like a short alias as that alias (`--u` is `-u`; vitest 5 probed).
_SNAPSHOT_FLAGS = frozenset({"-u", "--u", "--updateSnapshot", "--update-snapshot", "--update"})
# A cluster of short flags: yargs and cac read `-iu` as `-i -u`.
_SHORT_FLAGS_RE = re.compile(r"-[A-Za-z]+")
# pytest-inline-snapshot's modes that write: --inline-snapshot=fix,create,...
_INLINE_SNAPSHOT_WRITES = ("fix", "create", "update", "trim")
# `go test -update` is the usual flag for a Go test's golden files (a
# convention the test itself defines, so best effort).
_GO_GOLDEN_FLAGS = frozenset({"-update", "--update"})
# make: bare, or ONE of these targets, plus only these harmless flags.
# A variable override (make CC=x test) changes what runs, so it is not allowed.
MAKE_TARGETS = frozenset({"test", "check", "build", "lint", "all"})
_MAKE_FLAG_RE = re.compile(r"-j[0-9]*|-k|-s|--keep-going|--silent")

# Any argument like this makes a non-read_only segment at least `network`.
# The start is "not after an ASCII letter, digit or _", not \b: a Unicode
# \b sees no boundary after é, so `éhttps://x` was missed. This rule only
# raises a level, so matching more is the safe side.
_URL_RE = re.compile(r"(?<![A-Za-z0-9_])(?i:https?|ftps?|sftp|ssh|rsync|git|s3|gs|wss?)://|git@")
# Raw disk devices: writing to one destroys data. (\d here matches more
# than bash's digits; this rule only raises a level, so that is safe.)
_DEVICE_RE = re.compile(r"(?:^|[=:])/dev/(?:sd[a-z]|hd[a-z]|vd[a-z]|xvd[a-z]|nvme\d|r?disk\d|mmcblk\d)")
_FORK_BOMB_RE = re.compile(r":\s*\(\s*\)\s*\{")

# jq: `import`/`include` and `modulemeta` load module files (modulemeta from
# jq's search path, ~/.jq included: outside the workspace), `env`/`$ENV`
# print the environment.
# jq's identifiers are ASCII, so the word edges are ASCII too (re.ASCII):
# with Unicode \w, `éenv` hid env from the rule. `ENV` is refused anywhere
# but after a `.` (a field name): jq 1.6, still common on GPU boxes, reads
# `$ ENV` and `$#comment<newline>ENV` as `$ENV` (its `$` is its own token;
# from the jq 1.6 grammar, not run here: this Mac has jq 1.7).
_JQ_UNSAFE_RE = re.compile(
    r"\b(?:import|include|modulemeta)\b|(?<![\w.$])env\b|(?<![\w.])ENV\b", re.ASCII
)

# Kinds of long options whose value is only ever read attached with `=`,
# never from the next word. never_attached: the value is OPTIONAL (getopt's
# `::`), so the tool reads the next word as an operand. gpu_fields and
# gpu_format: nvidia-smi documents only `--query-gpu=...` and `--format=...`,
# and how it reads a separate word was never probed (it is not on a Mac).
_ATTACHED_ONLY_KINDS = frozenset({"never_attached", "gpu_fields", "gpu_format"})

# Value kinds for options with a value.
# Every number is ASCII 0-9: these decide that a command is read_only, and
# \d would also accept ٣ or ２, which no tool here reads as a number.
_VALUE_CHECKS = {
    "number": re.compile(r"[0-9]+").fullmatch,
    "count": re.compile(r"[+-]?[0-9]+[A-Za-z]{0,3}").fullmatch,
    "never": re.compile(r"never").fullmatch,
    # An option whose value is OPTIONAL: only --opt=never is read as a value.
    "never_attached": re.compile(r"never").fullmatch,
    "gpu_fields": re.compile(r"[A-Za-z0-9_.,]+").fullmatch,
    "gpu_format": re.compile(r"[a-z,]+").fullmatch,
    "find_type": re.compile(r"[bcdpflsD](?:,[bcdpflsD])*").fullmatch,
    "find_size": re.compile(r"[+-]?[0-9]+[bcwkMG]?").fullmatch,
    "find_time": re.compile(r"[+-]?[0-9]+").fullmatch,
    "text": lambda value: True,
    "pattern": lambda value: True,
    "glob": lambda value: True,
    "path": lambda value: True,
}

# A leading NAME=value word, as bash reads one. NAME is ASCII letters,
# digits and _, except that macOS bash 3.2 also counts some non-ASCII bytes
# as letters (see _LEGACY_DOLLAR_RE; probed: under en_US.UTF-8 and C.UTF-8
# `xê=1 printf ok` is an assignment, under Shift_JIS `xé=1 ...` too). Any
# non-ASCII character is allowed in NAME here: reading a word as an
# assignment never lowers a level (it is mutating, like the unknown command
# it would otherwise be) and lets the command after it be seen.
_ASSIGNMENT_RE = re.compile(r"(?:[A-Za-z_]|[^\x00-\x7f])(?:[A-Za-z0-9_]|[^\x00-\x7f])*(?:\[[^\]]*\])?\+?=")
# python, python3, python3.11 (ASCII digits only: these let a command be
# build_test, and `python٣` is some other program).
_PYTHON_RE = re.compile(r"python(?:[0-9]+(?:\.[0-9]+)*)?")
# The same names for the network rules, which only RAISE a level: there
# matching more than bash would run is the safe side, so \d stays.
_PYTHON_ANY_RE = re.compile(r"python(?:\d+(?:\.\d+)*)?")
_PIP_RE = re.compile(r"pip(?:\d+(?:\.\d+)*)?")
_SHORT_CLUSTER_RE = re.compile(r"-[A-Za-z0-9]+")

# Shell words that start or end a compound command. A segment that begins
# with one is analysed for what it runs, but is never read_only.
_KEYWORD_PREFIXES = frozenset(
    {"if", "then", "else", "elif", "do", "while", "until", "!", "{", "}", "coproc", "function"}
)
_KEYWORD_NO_COMMAND = frozenset({"for", "select", "case", "esac", "fi", "done", "in"})

_MAX_DEPTH = 8  # nested substitutions / sh -c / wrappers
_MAX_CD_PREFIXES = 8  # directory candidates tracked across cd segments
# The characters of path operands, rebased across cd segments, that one
# command text may hand the jail. Without a cd the paths are never longer
# than the command, so this only binds after cds (see _PathCollector).
_MAX_PATH_CHARS = 65536


# ===========================================================================
# LIMITS AND THE READ-ONLY SYNTAX SUBSET
# ===========================================================================

# The longest command read at all. run_shell's schema allows no more (its
# COMMAND_MAX_CHARS is this number). Anything longer is not read, so it is
# treated as the most dangerous level.
ANALYSE_MAX_CHARS = 16384
# The longest command that can be read_only. read_only runs unasked on the
# user's machine, so it must stay short enough for a person to read in the
# transcript, and for the scanner to stay cheap.
READ_ONLY_MAX_CHARS = 4096
# Work budget, in characters scanned: nested substitutions and `sh -c`
# scripts are read more than once, so allow this many per character of the
# command, plus a floor. Running out is treated as destructive: a command
# too complex to read in full is never given a lower level than the worst.
_WORK_PER_CHAR = 64
_WORK_FLOOR = 100_000

# The read_only verdict may only come from a conservative subset of shell
# syntax that this scanner provably handles. Outside it a command is at
# least mutating. The scanner itself flags two things wherever it meets
# them (backgrounding with &, and $'...' / $"..." quoting); the rest is
# checked on the raw text, independently of the scanner, by
# _outside_safe_subset(). Each reason below is what the person approving
# the command reads.
_BACKGROUND = "runs a command in the background with &, which can keep running after the call ends"
_EXOTIC_QUOTING = "$'...' and $\"...\" quoting are never read-only"
_READINGS_DIFFER = ("mutating", "bash 3.2 and bash 5 read a comment or here-document inside $( ... ) differently")
_FINAL_BACKSLASH = (
    "the command ends in a backslash, which bash drops as a line continuation; such a command is never read-only"
)
_GLUED_CLOSE = (
    "mutating",
    "text directly after the - of <&- or >&- is a separate argument to bash; write a space before it",
)
_OVERSIZED_FD = (
    "mutating",
    "a number too large for a file descriptor before < or >; bash 3.2 and bash 5 read it differently",
)
# C0 controls except tab, newline and carriage return (reported on its own),
# plus DEL and the C1 controls. bash reads them as ordinary characters, but
# \x01 and \x7f are bash's own internal quoting marks, and any of them can
# make a command look different on screen from what runs.
_CONTROL_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")

# A backslash-newline: a line continuation. bash removes it before it reads
# on, everywhere except inside single quotes, comments and quoted
# here-document bodies (all probed on bash 3.2).
_CONTINUATION = "\\\n"

# A non-ASCII character directly before a backslash, a pipe or a backquote.
# Under a legacy multibyte locale (GBK, Big5, Shift_JIS, GB18030; all four
# probed on /bin/bash 3.2) bash reads the last byte of the character's UTF-8
# encoding and the ASCII byte after it as ONE character, so that byte stops
# being syntax. After a backslash the escape is gone: `echo 丁\; touch X`
# runs touch. After a pipe the next command's words join this one's: under
# GBK `cat a丁|grep LINK notes.txt` is cat reading LINK, which the
# classifier took for grep's pattern. After a backquote the substitutions
# pair up differently. Other bytes these encodings swallow ({ [ ] } ~ ^ @,
# letters) only ever make bash see LESS syntax than the classifier did, so
# they are not listed. Review round 3, conf0.
# The real fix is the other half: the workspace pins a UTF-8 locale for
# every command. This rule is defence in depth for the four encodings
# above, and it has a known limit: under EUC-JP, EUC-KR, GB2312 and CP949,
# macOS bash 3.2 swallows ANY ASCII byte after some characters (ア, 錯, €;
# probed), blanks, quotes and newlines included. No rule short of refusing
# every non-ASCII command could follow that, so those locales rely on the pin.
_LEGACY_LOCALE_RE = re.compile(r"[^\x00-\x7f][\\|`]")
_LEGACY_LOCALE = (
    "a non-ASCII character directly before \\, | or a backquote; some legacy locales "
    "(GBK, Big5, Shift_JIS) read the two as one character"
)
# A $ directly before a non-ASCII character. macOS bash 3.2 decides what a
# variable name is one BYTE at a time, and in its UTF-8 locales (C.UTF-8,
# en_US.UTF-8: the ones the workspace pins) bytes like 0xC3 and 0xAA count
# as letters, so `$ê` (UTF-8 c3 aa) is a variable, unset and so empty, where
# the classifier reads a plain `$`. `rg $ê'--pre=./x' a f` then runs
# `rg --pre=./x a f`, which runs ./x (probed with the real rg, under both
# UTF-8 locales; Shift_JIS does the same with é, Greek and Cyrillic). Only
# the C locale reads it literally. Found by this round's locale fuzz.
_LEGACY_DOLLAR_RE = re.compile(r"\$[^\x00-\x7f]")
_LEGACY_DOLLAR = "a $ directly before a non-ASCII character; bash 3.2 can read it as a variable name"


class _TooComplex(Exception):
    """The command needs more analysis work than its budget allows."""


@dataclass
class _Run:
    """What every analysis inside one classify() call shares."""

    budget: int  # characters left to scan; see _WORK_PER_CHAR
    # Read where each $( ) ends the way bash 3.2 does (see _find_closing).
    bash32: bool = False
    # Some $( ) ends at a different place under the other bash's reading.
    readings_differ: bool = False
    # (text, bash32) -> (depth it was analysed at, result). In
    # `sh -c "$(...)"` the substitution is reached twice per level (as a
    # substitution, and again inside the script); without this the work
    # doubled with every level (review round 2, cont0).
    memo: dict = field(default_factory=dict)

    @classmethod
    def for_command(cls, command: str) -> _Run:
        return cls(budget=_WORK_FLOOR + _WORK_PER_CHAR * len(command))

    def charge(self, chars: int) -> None:
        self.budget -= chars
        if self.budget < 0:
            raise _TooComplex()


def _skip_continuations(s: str, i: int) -> int:
    """The index of the first character at or after s[i] that is not part of
    a line continuation. bash reads past them, so `$\\<newline>(` is `$(`,
    `&\\<newline>&` is `&&` and `<\\<newline><` is `<<` (all probed)."""
    while s.startswith(_CONTINUATION, i):
        i += 2
    return i


def _spells(s: str, i: int, text: str) -> int:
    """If s from s[i] spells `text`, with any line continuations between its
    characters, the index just after it; otherwise -1."""
    if s.startswith(text, i):
        # The usual case, and the same answer: `text` never holds a
        # backslash, so there is no continuation inside it to skip.
        return i + len(text)
    for k, ch in enumerate(text):
        if k:
            i = _skip_continuations(s, i)
        if i >= len(s) or s[i] != ch:
            return -1
        i += 1
    return i


def _match_operator(s: str, i: int) -> tuple[str, int]:
    """The longest operator at s[i] (a metacharacter) and the index after it."""
    # Only the operators that start with this character (longest first):
    # trying all of them for every metacharacter made `( ( ( ...` slow.
    for candidate in _OPERATORS_BY_FIRST.get(s[i], ()):
        end = _spells(s, i, candidate)
        if end >= 0:
            return candidate, end
    return s[i], i + 1  # not reached: every metacharacter is an operator


def _drop_continuations(text: str) -> str:
    """text without its line continuations. A backslash before any other
    character still escapes it, so `\\\\<newline>` keeps its newline."""
    if _CONTINUATION not in text:
        return text
    out: list[str] = []
    i = 0
    while i < len(text):
        if text.startswith(_CONTINUATION, i):
            i += 2
        elif text[i] == "\\":
            out.append(text[i : i + 2])
            i += 2
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def _outside_safe_subset(command: str) -> list[tuple[str, str]]:
    """The fail-safe syntax gate, on the raw text. Each finding is mutating,
    so the gate can only raise a level, never lower one."""
    found: list[tuple[str, str]] = []
    if len(command) > READ_ONLY_MAX_CHARS:
        too_long = f"the command is longer than {READ_ONLY_MAX_CHARS} characters; only shorter ones can be read-only"
        found.append(("mutating", too_long))
    if _CONTINUATION in command:
        # Round 2 found `$\<newline>(cmd)` running cmd unasked. The scanner
        # now reads continuations as bash does, but none is ever read_only.
        found.append(("mutating", "a backslash-newline joins lines; a command with one is never read-only"))
    if _ends_in_line_continuation(command):
        # The same thing at the very end: bash reads a final backslash as a
        # line continuation and DROPS it (`cat f\` runs `cat f`; probed on
        # bash 3.2, and the model's command is the last text of the bash -c
        # string in every executor). The scanner used to keep it in the
        # word, so the jail checked `..\` while grep read `..` (review
        # round 5, conf1). An even count is a literal backslash and is fine.
        found.append(("mutating", _FINAL_BACKSLASH))
    if "\x00" in command:
        found.append(("mutating", "the command contains a NUL byte"))
    if "\r" in command:
        found.append(("mutating", "the command contains a carriage return"))
    control = _CONTROL_RE.search(command)
    if control:
        code = ord(control.group())
        found.append(("mutating", f"the command contains a control character (U+{code:04X})"))
    try:
        command.encode("utf-8")
    except UnicodeEncodeError:  # a lone surrogate, e.g. from JSON "\udc80"
        found.append(("mutating", "the command contains text that is not valid Unicode"))
    if _LEGACY_LOCALE_RE.search(command):
        found.append(("mutating", _LEGACY_LOCALE))
    if _LEGACY_DOLLAR_RE.search(command):
        found.append(("mutating", _LEGACY_DOLLAR))
    return found


# ===========================================================================
# SCANNER: bash words and operators, with what bash will still do to each word
# ===========================================================================

_NAME_START = frozenset(string.ascii_letters + "_")
_NAME_CHARS = _NAME_START | frozenset(string.digits)
_SPECIAL_PARAMS = frozenset("@*#?$!-0123456789")
_GLOB_CHARS = frozenset("*?[")
_METACHARS = frozenset("|&;<>()")
# Longest first, so "&&" wins over "&".
_OPERATORS = (
    "&>>", "<<<", "<<-", ";;&", "&&", "||", "|&", ";;", ";&", ">>", ">|", "<<", "<>", "<&", ">&", "&>",
    "|", "&", ";", "<", ">", "(", ")",
)  # fmt: skip
_OPERATORS_BY_FIRST: dict[str, tuple[str, ...]] = {
    first: tuple(op for op in _OPERATORS if op[0] == first) for first in {op[0] for op in _OPERATORS}
}
_REDIRECTS = frozenset({"<", ">", ">>", ">|", "<>", "<&", ">&", "&>", "&>>", "<<", "<<-", "<<<"})


class _Word:
    """One shell word after quote removal, plus what bash will still do to it."""

    def __init__(self, start: int) -> None:
        self.start = start
        self.parts: list[str] = []
        self.length = 0
        self.text = ""  # set when the word ends
        self.raw = ""  # the source text of the word, quotes included
        self.quoted = False  # some part was quoted or backslash-escaped
        self.glob_at = -1  # index in text of the first UNQUOTED * ? or [
        self.expansion = False  # $name, ${...}, $1, $[...]: value unknown until run time
        self.substitution = False  # $(...), `...`, <(...), >(...): runs a command
        self.brace = False  # unquoted { : brace expansion can add words
        self.exotic = False  # $'...' or $"..." quoting
        # An unquoted ~ anywhere in the word. bash replaces a tilde-prefix
        # with a directory: ~ and ~user (a home), ~+ (the working
        # directory), ~- (the previous one), ~N (the directory stack). It
        # does so at the start of a word and, in a word shaped like
        # NAME=value, after the = and after each : (probed on bash 3.2).
        # The flag is wider than that on purpose (any unquoted ~): the rule
        # is easy to state and never reads less than bash does. See
        # _tilde_problem for what it decides.
        self.tilde = False

    def add(self, chars: str, *, quoted: bool) -> None:
        self.parts.append(chars)
        self.length += len(chars)
        if quoted:
            self.quoted = True

    def add_unquoted(self, ch: str) -> None:
        if ch in _GLOB_CHARS and self.glob_at < 0:
            self.glob_at = self.length
        if ch == "{":
            self.brace = True
        if ch == "~":
            self.tilde = True
        self.add(ch, quoted=False)

    @property
    def glob(self) -> bool:
        return self.glob_at >= 0

    def dynamic(self) -> bool:
        return self.expansion or self.substitution or self.brace or self.exotic

    def _plain_digits(self) -> str | None:
        """The word's text when it is unquoted ASCII digits 0-9 and nothing
        else, else None. bash's rule for a descriptor number (parse.y,
        read_token_word). Python's str.isdigit() also accepts ², ٣, ２ and
        𝟙, and taking one of those for a descriptor dropped a word the
        program really receives: `grep -v ²<notes.txt /outside` reads
        /outside, with ² as the pattern (review round 4, conf1)."""
        text = "".join(self.parts)
        if self.quoted or self.dynamic() or self.glob or not _ASCII_DIGITS.fullmatch(text):
            return None
        return text

    def is_fd_number(self) -> bool:
        """Is this word, written directly before < or >, a file descriptor
        number (the 2 in `2>err`) rather than an argument? Both bash 3.2 and
        bash 5 agree when the digits fit in an int."""
        digits = self._plain_digits()
        return digits is not None and _fits_an_int(digits)

    def is_oversized_fd_number(self) -> bool:
        """Digits before < or > that do NOT fit in an int, which the two
        bash versions read differently. bash 4 and 5 (a GPU box, Docker)
        pass the word to the command as an argument. bash 3.2 (this Mac's
        /bin/bash) reads it as descriptor -1: most redirects then fail, but
        a close (`>&-`, `<&-`) succeeds and the command runs WITHOUT the
        word (all probed). The scanner keeps the word, and the command is
        never read_only: with only the argument reading,
        `printf 2147483648>&- -v PATH ./evil; cat f` changed PATH and ran
        ./evil/cat on bash 3.2 (found by this round's fuzz)."""
        digits = self._plain_digits()
        return digits is not None and not _fits_an_int(digits)


# ASCII digits. Never \d or str.isdigit() on shell text: both accept every
# Unicode digit, and bash counts only 0-9 (review round 4, conf0/conf1).
_ASCII_DIGITS = re.compile(r"[0-9]+")
_INT_MAX = 2**31 - 1


def _fits_an_int(digits: str) -> bool:
    """Does this string of ASCII digits fit in a C int (bash's limit for a
    descriptor number)? Checked by length first: int() of a very long digit
    string is slow, and Python refuses one over 4300 digits."""
    significant = digits.lstrip("0") or "0"
    return len(significant) <= 10 and int(significant) <= _INT_MAX


@dataclass
class _Op:
    op: str


@dataclass
class _ScanResult:
    run: _Run  # shared by every scan of one classify() call
    items: list = field(default_factory=list)  # _Word and _Op, in order
    nested: list[tuple[str, str]] = field(default_factory=list)  # (what, inner command text)
    problems: list[tuple[str, str]] = field(default_factory=list)  # (level, reason)


def _find_backquote_end(s: str, i: int) -> int:
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == "`":
            return i
        i += 1
    return -1


def _find_single_quote_end(s: str, i: int, *, backslash_escapes: bool) -> int:
    while i < len(s):
        if backslash_escapes and s[i] == "\\":
            i += 2
            continue
        if s[i] == "'":
            return i
        i += 1
    return -1


_PAIRS = {"(": ")", "{": "}", "[": "]"}
# Characters after which bash starts a new word: a # there begins a comment.
_WORD_BREAKS = frozenset(" \t\n;&|<>()")


def _find_closing(s: str, open_index: int, close_ch: str, *, bash32: bool = False) -> int:
    """Index of the bracket closing s[open_index], or -1 if it never closes.

    Iterative, with an explicit stack of what we are inside, so deeply nested
    input cannot exhaust Python's recursion limit. Quoted text is skipped,
    except that $( and backquotes inside double quotes still nest (bash runs
    them there too).

    Inside commands ($( ), <( ), >( ) and ( ) groups in them) a # can start
    a comment, and a comment can hide the closing paren. bash 5 parses the
    inside as commands: a # at the start of any word is a comment, and
    here-document bodies are skipped. bash 3.2 (the /bin/bash of macOS)
    finds the end with a plain scan that honours a # only after a blank and
    knows no here-documents (both probed). bash32=True gives that second
    reading; _scan_bracketed compares the two.

    Line continuations are skipped wherever bash removes them, so every
    two-character lookahead ($(, ${, $', <(, <<) sees what bash sees. Two
    more bash 3.2 details (probed): the "blank before #" test looks at the
    character before the continuation, and a continuation inside a comment
    carries the comment on to the next line.
    """
    # Each entry: (closing text, kind, is part of a word). Kinds: "cmd"
    # (commands), "text" (${ } and $[ ]), '"' and "`".
    stack = [(close_ch, "cmd" if close_ch == ")" else "text", True)]
    word_start = True  # bash 5: the next character begins a new word
    prev = s[open_index]  # bash 3.2: the character read last, continuations removed
    heredocs: list[tuple[str, bool, bool]] = []  # bodies due at the next newline (bash 5)
    i = open_index + 1
    n = len(s)
    while i < n:
        if s.startswith(_CONTINUATION, i):
            i += 2  # removed before bash reads on: it changes nothing
            continue
        c = s[i]
        closer, kind, part = stack[-1]
        if c == "\\":
            word_start = False
            prev = s[i + 1] if i + 1 < n else c
            i += 2
            continue
        if kind == '"':  # inside double quotes
            if c == '"':
                stack.pop()
                word_start = False
            elif c == "`":
                stack.append(("`", "`", True))
            elif c == "$" and _spells(s, i, "$(") >= 0:
                stack.append((")", "cmd", True))
                i, word_start, prev = _spells(s, i, "$("), True, "("
                continue
            prev = c
            i += 1
            continue
        if kind == "`":  # inside backquotes: bash finds the end without parsing
            if c == "`":
                stack.pop()
                word_start = False
            prev = c
            i += 1
            continue
        if kind == "cmd":
            comment = prev in " \t\n" if bash32 else word_start
            if c == "#" and comment:
                end = _comment_end(s, i, bash32=bash32)
                if end < 0:
                    return -1  # the comment runs to the end: nothing closes
                i = end  # the newline is handled next
                continue
            if c == "\n" and heredocs and not bash32:
                i = _skip_heredoc_bodies(s, i + 1, heredocs)[0]
                heredocs = []
                word_start, prev = True, "\n"
                continue
            if c == "<":
                after = _spells(s, i, "<<<")
                if after >= 0:
                    i, word_start, prev = after, True, "<"
                    continue
                after = _spells(s, i, "<<")
                if after >= 0 and not bash32:
                    dash = _spells(s, i, "<<-")
                    delimiter = _read_heredoc_word(s, dash if dash >= 0 else after)
                    if delimiter is not None:
                        heredocs.append((*delimiter, dash >= 0))
                    i, word_start, prev = (dash if dash >= 0 else after), True, "<"
                    continue
            if c in "<>":  # <( ) and >( ) run commands
                after = _spells(s, i, c + "(")
                if after >= 0:
                    stack.append((")", "cmd", True))
                    i, word_start, prev = after, True, "("
                    continue
        # Inside commands or inside ${ } / $[ ].
        if c == "'":
            end = s.find("'", i + 1)
            if end < 0:
                return -1
            i, word_start, prev = end + 1, False, "'"
            continue
        if c == "$":
            j = _skip_continuations(s, i + 1)
            nxt = s[j] if j < n else ""
            if nxt == "'":  # ANSI-C quoting: \' does not end it
                end = _find_single_quote_end(s, j + 1, backslash_escapes=True)
                if end < 0:
                    return -1
                i, word_start, prev = end + 1, False, "'"
                continue
            if nxt == "(":
                stack.append((")", "cmd", True))
                i, word_start, prev = j + 1, True, "("
                continue
            if nxt in ("{", "["):
                stack.append((_PAIRS[nxt], "text", True))
                i, word_start, prev = j + 1, False, nxt
                continue
        if c in ('"', "`"):
            stack.append((c, c, True))
            word_start = False
        elif c == closer:
            stack.pop()
            if not stack:
                return i
            # After a ( ) group a new word starts; after $( ) the word goes on.
            word_start = not part
        elif _PAIRS.get(c) == closer:
            stack.append((closer, kind, False))  # a nested bracket of the same kind
            word_start = True
        else:
            word_start = c in _WORD_BREAKS
        prev = c
        i += 1
    return -1


def _comment_end(s: str, i: int, *, bash32: bool) -> int:
    """Where a comment starting at s[i] inside $( ) ends: the index of its
    newline, or -1 when it runs to the end. bash 5 stops at the first
    newline. bash 3.2 reads a backslash right before a newline as a line
    continuation even there (with no pairing of backslashes), so its
    comment runs on to the next line (probed)."""
    end = s.find("\n", i)
    while bash32 and end > 0 and s[end - 1] == "\\":
        end = s.find("\n", end + 1)
    return end


def _read_heredoc_word(s: str, i: int) -> tuple[str, bool] | None:
    """The delimiter of a here-document whose << or <<- ends just before s[i].

    Returns (delimiter after quote removal, whether any of it was quoted),
    or None when no word follows (bash then reports a syntax error). bash
    never expands a delimiter, and a quoted one makes the body plain text.
    Blanks and line continuations before the word are skipped (probed:
    `<< \\<newline> EOF` has the delimiter EOF).
    """
    while i < len(s):
        if s[i] in " \t":
            i += 1
        elif s.startswith(_CONTINUATION, i):
            i += 2
        else:
            break
    if i >= len(s) or s[i] == "#":
        return None  # `<< #...` is a comment: there is no delimiter
    parts: list[str] = []
    quoted = False
    while i < len(s) and s[i] not in " \t\n" and s[i] not in _METACHARS:
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            if s[i + 1] != "\n":  # a line continuation adds nothing
                parts.append(s[i + 1])
                quoted = True
            i += 2
        elif c in "'\"":
            end = s.find(c, i + 1)
            if end < 0:
                return None
            parts.append(s[i + 1 : end])
            quoted = True
            i = end + 1
        else:
            parts.append(c)
            i += 1
    if not parts and not quoted:
        return None
    return "".join(parts), quoted


def _ends_in_line_continuation(line: str) -> bool:
    """True when the line ends in an odd number of backslashes."""
    return (len(line) - len(line.rstrip("\\"))) % 2 == 1


def _skip_heredoc_bodies(
    s: str, i: int, heredocs: list[tuple[str, bool, bool]]
) -> tuple[int, list[tuple[str, bool]]]:
    """Read the bodies of here-documents, which start at s[i] (just after the
    newline that ended their command line), in the order they were given.

    heredocs holds (delimiter, quoted, strip_tabs) for each. Returns (index
    after the last body, [(body text, whether bash expands it)]). A body
    ends at the first line that equals its delimiter exactly; <<- first
    strips leading tabs, and an unquoted body first joins a line that ends
    in a backslash with the next one (all probed on bash 3.2). With no such
    line the body runs to the end, as bash does (with a warning).
    """
    bodies: list[tuple[str, bool]] = []
    for delimiter, quoted, strip_tabs in heredocs:
        start = i
        while True:
            if i >= len(s):
                bodies.append((s[start:], not quoted))
                break
            line_start = i
            line = ""
            while True:
                end = s.find("\n", i)
                if end < 0:
                    end = len(s)
                piece = s[i:end]
                if strip_tabs:
                    piece = piece.lstrip("\t")
                i = min(end + 1, len(s))
                if not quoted and end < len(s) and _ends_in_line_continuation(piece):
                    line += piece[:-1]
                    continue
                line += piece
                break
            if line == delimiter:
                bodies.append((s[start:line_start], not quoted))
                break
    return i, bodies


def _scan_heredoc_body(body: str, scan: _ScanResult) -> None:
    """An unquoted here-document body is expanded like a double-quoted
    string (though a " in it is plain text): $( ), ${ } and backquotes in it
    run. Record them for analysis."""
    holder = _Word(0)  # collects nothing anyone reads; the scan records the runs
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body) and body[i + 1] in "$`\\\n":
            i += 2
        elif c == "`":
            i = _scan_backquote(body, i, holder, scan)
        elif c == "$":
            i = _scan_dollar(body, i, holder, scan, in_double_quotes=True)
        else:
            i += 1


def _scan_bracketed(
    s: str, start: int, open_index: int, word: _Word, scan: _ScanResult, *, close_ch: str, what: str
) -> tuple[int, str]:
    """Consume a bracketed construct: s[start] is its `$`, `<` or `>`, and
    s[open_index] its opening bracket (line continuations may sit between
    them). Return (next index, inner text)."""
    run = scan.run
    end = _find_closing(s, open_index, close_ch, bash32=run.bash32)
    walked = s[open_index : end + 1 if end >= 0 else len(s)]
    run.charge(len(walked))
    # The two readings can only differ at a # (comment rules) or a <
    # (here-documents). Without either, the second walk would be the same.
    if not run.bash32 and ("#" in walked or "<" in walked):
        other = _find_closing(s, open_index, close_ch, bash32=True)
        run.charge((other if other >= 0 else len(s)) - open_index)
        if other != end:
            run.readings_differ = True
    inner = s[open_index + 1 : end if end >= 0 else len(s)]
    if run.bash32:
        # bash 3.2 removes the line continuations while it reads the
        # brackets, even inside a comment, and then re-reads the text
        # (probed). It keeps them inside single quotes; dropping those too
        # changes only quoted text, never where a command starts.
        inner = _drop_continuations(inner)
    if end < 0:
        scan.problems.append(("mutating", f"unterminated {what}; the command cannot be parsed reliably"))
        word.add(s[start:], quoted=True)
        return len(s), inner
    word.add(s[start : end + 1], quoted=True)
    return end + 1, inner


def _scan_backquote(s: str, i: int, word: _Word, scan: _ScanResult) -> int:
    word.substitution = True
    end = _find_backquote_end(s, i + 1)
    if end < 0:
        scan.problems.append(("mutating", "unterminated backquote; the command cannot be parsed reliably"))
        inner, next_index = s[i + 1 :], len(s)
    else:
        inner, next_index = s[i + 1 : end], end + 1
    word.add(s[i:next_index], quoted=True)
    # Inside backquotes bash removes the backslash before ` $ and \ first.
    scan.nested.append(("backquote substitution `...`", re.sub(r"\\([`$\\])", r"\1", inner)))
    return next_index


def _scan_dollar(s: str, i: int, word: _Word, scan: _ScanResult, *, in_double_quotes: bool) -> int:
    """Handle a $ at s[i]: substitution, expansion, exotic quoting, or a literal $.

    What follows the $ is read past any line continuations, as bash reads
    it: `$\\<newline>(cmd)` is `$(cmd)` and `$\\<newline>'-r'` is `$'-r'`.
    Reading the $ as literal there let a command run unasked (round 2, conf0).
    """
    j = _skip_continuations(s, i + 1)  # the character bash reads after the $
    nxt = s[j] if j < len(s) else ""
    if nxt == "(":
        # $( ... ) and $(( ... )) both run through the analyser recursively.
        word.substitution = True
        next_index, inner = _scan_bracketed(s, i, j, word, scan, close_ch=")", what="$( ... )")
        scan.nested.append(("command substitution $(...)", inner))
        return next_index
    if nxt in ("{", "["):
        # ${...} parameter expansion, or old-style $[...] arithmetic. The value
        # is unknown; a substitution hidden inside still gets analysed.
        word.expansion = True
        close_ch = "}" if nxt == "{" else "]"
        next_index, inner = _scan_bracketed(
            s, i, j, word, scan, close_ch=close_ch, what=f"${nxt} ... {close_ch}"
        )
        if any(token in _drop_continuations(inner) for token in ("$(", "`", "<(", ">(")):
            word.substitution = True
            scan.nested.append(("substitution inside ${...}", inner))
        return next_index
    if nxt in ("'", '"') and not in_double_quotes:
        # ANSI-C $'...' turns escapes like \x2d into any character, so what
        # the program receives is not what the text shows. Never read_only.
        word.exotic = True
        scan.problems.append(("mutating", _EXOTIC_QUOTING))
        if nxt == '"':
            return _scan_double_quoted(s, j + 1, word, scan)
        end = _find_single_quote_end(s, j + 1, backslash_escapes=True)
        if end < 0:
            scan.problems.append(("mutating", "unterminated $'...' quote; the command cannot be parsed reliably"))
            word.add(s[j + 1 :], quoted=True)
            return len(s)
        word.add(s[j + 1 : end], quoted=True)
        return end + 1
    if nxt in _NAME_START:
        end = j
        while end < len(s) and (s[end] in _NAME_CHARS or s.startswith(_CONTINUATION, end)):
            end += 2 if s[end] == "\\" else 1
        word.expansion = True
        word.add(s[i:end].replace(_CONTINUATION, ""), quoted=True)
        return end
    if nxt and nxt in _SPECIAL_PARAMS:
        word.expansion = True
        word.add("$" + nxt, quoted=True)
        return j + 1
    word.add("$", quoted=in_double_quotes)  # a lone $ is literal
    return i + 1


def _scan_double_quoted(s: str, i: int, word: _Word, scan: _ScanResult) -> int:
    """Consume a double-quoted string whose opening quote is just before s[i]."""
    word.quoted = True
    while i < len(s):
        c = s[i]
        if c == '"':
            return i + 1
        if c == "\\" and i + 1 < len(s):
            nxt = s[i + 1]
            if nxt == "\n":
                i += 2
                continue
            if nxt in '$`"\\':
                word.add(nxt, quoted=True)
                i += 2
                continue
            word.add("\\", quoted=True)
            i += 1
            continue
        if c == "`":
            i = _scan_backquote(s, i, word, scan)
            continue
        if c == "$":
            i = _scan_dollar(s, i, word, scan, in_double_quotes=True)
            continue
        word.add(c, quoted=True)
        i += 1
    scan.problems.append(("mutating", "unterminated double quote; the command cannot be parsed reliably"))
    return len(s)


def _scan(s: str, run: _Run) -> _ScanResult:
    """Split a command into words and operators the way bash would.

    When quoting is broken, the problem is recorded and the scan carries on
    as if the quote closed at the end, so the parts that bash WOULD run
    (earlier lines, for example) are still analysed.

    Comments and here-document bodies are skipped exactly as bash skips
    them. Reading MORE than bash does is not safe: a quote inside a comment
    or a body would open a string that swallows the real commands after it.

    Line continuations are removed wherever bash removes them, including
    between the two characters of an operator (`&\\<newline>&` is `&&`).
    """
    run.charge(len(s))
    scan = _ScanResult(run=run)
    word: _Word | None = None
    heredocs: list[tuple[str, bool, bool]] = []  # bodies due after the next newline
    arith_parens = 0  # > 0 inside (( )), where << is a shift, not a here-document
    i = 0
    n = len(s)

    def current(at: int) -> _Word:
        nonlocal word
        if word is None:
            word = _Word(at)
        return word

    def finish(end: int) -> None:
        nonlocal word
        if word is not None:
            word.text = "".join(word.parts)
            # As bash reads it: `X\\<newline>=1 cmd` is the assignment X=1.
            word.raw = _drop_continuations(s[word.start : end])
            scan.items.append(word)
            word = None

    while i < n:
        c = s[i]
        if c in " \t":
            finish(i)
            i += 1
        elif c == "\n":
            finish(i)
            scan.items.append(_Op("\n"))
            i += 1
            if heredocs:
                i, bodies = _skip_heredoc_bodies(s, i, heredocs)
                heredocs = []
                for body, expands in bodies:
                    if expands:
                        _scan_heredoc_body(body, scan)
        elif c == "#" and word is None:
            # A # that starts a word starts a comment, up to the newline.
            end = s.find("\n", i)
            i = n if end < 0 else end
        elif c == "\\":
            if s.startswith("\\\n", i):
                i += 2  # line continuation: bash joins the two lines
            elif i + 1 < n:
                current(i).add(s[i + 1], quoted=True)
                i += 2
            else:
                # The last character of the text: a line continuation with
                # nothing after it. bash drops it and starts no word for it
                # (`ls \` runs `ls`; see _FINAL_BACKSLASH).
                i += 1
        elif c == "'":
            w = current(i)
            end = s.find("'", i + 1)
            if end < 0:
                scan.problems.append(("mutating", "unterminated single quote; the command cannot be parsed reliably"))
                w.add(s[i + 1 :], quoted=True)
                i = n
            else:
                w.add(s[i + 1 : end], quoted=True)
                i = end + 1
        elif c == '"':
            i = _scan_double_quoted(s, i + 1, current(i), scan)
        elif c == "`":
            i = _scan_backquote(s, i, current(i), scan)
        elif c == "$":
            i = _scan_dollar(s, i, current(i), scan, in_double_quotes=False)
        elif c in "<>" and _spells(s, i, c + "(") >= 0:
            w = current(i)
            w.substitution = True
            what = "process substitution <(...)" if c == "<" else "process substitution >(...)"
            open_index = _skip_continuations(s, i + 1)
            i, inner = _scan_bracketed(s, i, open_index, w, scan, close_ch=")", what=what)
            scan.nested.append((what, inner))
        elif c in _METACHARS:
            op, after = _match_operator(s, i)
            if op == "(" and (arith_parens or (word is None and _spells(s, i, "((") >= 0)):
                arith_parens += 1
            elif op == ")" and arith_parens:
                arith_parens -= 1
            elif op in ("<<", "<<-") and not arith_parens:
                delimiter = _read_heredoc_word(s, after)
                if delimiter is not None:
                    heredocs.append((*delimiter, op == "<<-"))
            if word is not None and op[0] in "<>" and word.is_fd_number():
                word = None  # `2>` : the digits name a file descriptor, not an argument
            else:
                if word is not None and op[0] in "<>" and word.is_oversized_fd_number():
                    scan.problems.append(_OVERSIZED_FD)  # kept as a word: see is_oversized_fd_number
                finish(i)
            scan.items.append(_Op(op))
            i = after
            if op in ("<&", ">&"):
                i = _scan_close_dash(s, i, scan)
        else:
            current(i).add_unquoted(c)
            i += 1
    finish(n)
    return scan


def _scan_close_dash(s: str, i: int, scan: _ScanResult) -> int:
    """Called just after a `<&` or `>&`. When the next character bash reads
    is a `-`, add it as the redirect's whole target and return the index
    after it; otherwise return i unchanged.

    bash's lexer (parse.y, "Hack <&- (close stdin) case") returns that `-`
    as a token of its own, blanks before it skipped. So the close ENDS at
    the `-`, and whatever is written directly after it is a separate word
    the command receives: `cat f <&-""` runs cat with the arguments f and
    an empty string, and `grep <&-"" /outside f` greps /outside with the
    empty pattern (all probed on bash 3.2). The scanner used to read `-""`
    as one target word whose text is `-`, so the program got an argument
    the classifier never saw (review round 5, conf3).

    Text glued to the `-` is also reported as a problem: it is never what
    the author meant, and no command with it is read_only.
    """
    j = i
    while j < len(s) and (s[j] in " \t" or s.startswith(_CONTINUATION, j)):
        j += 2 if s[j] == "\\" else 1
    if j >= len(s) or s[j] != "-":
        return i
    dash = _Word(j)
    dash.add("-", quoted=False)
    dash.text = dash.raw = "-"
    scan.items.append(dash)
    j += 1
    if j < len(s) and s[j] not in " \t\n" and s[j] not in _METACHARS:
        scan.problems.append(_GLUED_CLOSE)
    return j


@dataclass
class _Segment:
    """One simple command: its words and its redirections."""

    words: list[_Word] = field(default_factory=list)
    redirects: list[tuple[str, _Word | None]] = field(default_factory=list)


def _split(items: list) -> tuple[list[_Segment], list[tuple[str, str]]]:
    """Group scanned items into simple commands at ; & && || | newline ( )."""
    segments = [_Segment()]
    problems: list[tuple[str, str]] = []
    pending: str | None = None
    for item in items:
        segment = segments[-1]
        if isinstance(item, _Word):
            if pending is not None:
                segment.redirects.append((pending, item))
                pending = None
            else:
                segment.words.append(item)
            continue
        if pending is not None:
            segment.redirects.append((pending, None))
            pending = None
        if item.op in _REDIRECTS:
            pending = item.op
            continue
        # Every other operator (newline ; & && || | |& ;; ( )) ends a command.
        if item.op in ("(", ")"):
            problems.append(("mutating", "subshells, functions and ( ) grouping are not analysed as read-only"))
        if item.op == "&":
            # A background job outlives the call, its timeout and the session
            # (round 2, conf8), so it is never read_only.
            problems.append(("mutating", _BACKGROUND))
        segments.append(_Segment())
    if pending is not None:
        segments[-1].redirects.append((pending, None))
    return [seg for seg in segments if seg.words or seg.redirects], problems


# ===========================================================================
# ANALYSIS
# ===========================================================================


@dataclass
class _SegmentResult:
    level: str
    found: list[tuple[str, str]]
    paths: list[str] = field(default_factory=list)
    cd_target: str | None = None
    recursive: list[str] = field(default_factory=list)


def classify(command: str) -> Risk:
    """Classify a shell command string. Pure: looks at the text only.

    The work is bounded: at most ANALYSE_MAX_CHARS characters are read,
    with a budget for re-reading nested parts. A command over either limit
    is treated as destructive, the most cautious answer, never a lower one.
    """
    if not isinstance(command, str):
        raise TypeError("command must be a string")
    # bash's blanks are space and tab (and newline ends a command); str.strip()
    # would also remove U+00A0 or U+3000, which bash reads as part of a word.
    if not command.strip(" \t\n"):
        return Risk("mutating", ["empty command"], [])
    if len(command) > ANALYSE_MAX_CHARS:
        return Risk(
            "destructive",
            [
                f"the command is too long to analyse ({len(command)} characters, at most "
                f"{ANALYSE_MAX_CHARS} are read), so it is treated as destructive"
            ],
        )
    try:
        found, paths, recursive = _analyse_readings(command)
    except _TooComplex:
        return Risk("destructive", ["the command is too complex to analyse in full, so it is treated as destructive"])
    # The fail-safe gate: outside the read-only syntax subset, at least mutating.
    found.extend(_outside_safe_subset(command))
    level = _worst(found)
    if level == "read_only":
        names = _dedupe(reason for found_level, reason in found if found_level == "read_only")
        return Risk("read_only", ["read-only: " + ", ".join(names)], paths, recursive)
    ordered = sorted(found, key=lambda item: -_RANK[item[0]])  # stable: keeps text order within a level
    reasons = _dedupe(reason for found_level, reason in ordered if found_level != "read_only")
    return Risk(level, reasons, paths, recursive)


def _analyse_readings(command: str) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Findings, path operands and recursive operands under every way bash
    may read the command. Raises _TooComplex when the budget runs out."""
    run = _Run.for_command(command)
    # A NUL byte: Python will not start a program whose argument holds one,
    # a remote shell gets only the text before it, and a transport might
    # drop it. Read both texts (the gate makes either at least mutating).
    texts = [command]
    if "\x00" in command:
        texts = [command.split("\x00", 1)[0], command.replace("\x00", "")]
    found: list[tuple[str, str]] = []
    paths: list[str] = []
    recursive: list[str] = []
    for index, text in enumerate(texts):
        run.bash32 = False
        text_found, text_paths, text_recursive = _analyse(text, 0, run)
        found.extend(text_found)
        if index == 0:
            paths, recursive = list(text_paths), list(text_recursive)
        if run.readings_differ:
            # bash 3.2 and bash 5 end some $( ) at different places (a
            # comment or a here-document inside it). A real bash reads the
            # whole command one way, so analyse it once more, all of it the
            # bash 3.2 way: neither reading can hide a command. (This used to
            # be re-done at every nesting level, which doubled the work per
            # level: review round 2, cont0.)
            found.append(_READINGS_DIFFER)
            run.bash32 = True
            found.extend(_analyse(text, 0, run)[0])
    return found, paths, recursive


def _analyse(command: str, depth: int, run: _Run) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    """Return (findings, path operands, recursive operands). A finding is (level, reason).

    The same text met again at the same or a deeper level reuses its first
    result: reading it from shallower down finds at least as much.
    """
    if depth > _MAX_DEPTH:
        return [("mutating", "commands are nested too deeply to analyse")], [], []
    key = (command, run.bash32)
    cached = run.memo.get(key)
    if cached is not None and cached[0] <= depth:
        return cached[1]
    result = _analyse_text(command, depth, run)
    run.memo[key] = (depth, result)
    return result


def _analyse_text(command: str, depth: int, run: _Run) -> tuple[list[tuple[str, str]], list[str], list[str]]:
    found: list[tuple[str, str]] = []
    if _FORK_BOMB_RE.search(_drop_continuations(command)):
        found.append(("destructive", "looks like a fork bomb"))
    scan = _scan(command, run)
    found.extend(scan.problems)
    for what, inner in scan.nested:
        found.append(("mutating", f"runs a {what} while building the command"))
        found.extend(_analyse(inner, depth + 1, run)[0])
    segments, problems = _split(scan.items)
    found.extend(problems)

    collector = _PathCollector(run)
    for segment in segments:
        result = _segment(segment, depth, run)
        found.extend(result.found)
        if result.level == "read_only":
            problem = collector.add(result)
            if problem is not None:
                found.append(("mutating", problem))
    if not segments and not found:
        found.append(("mutating", "no command found"))
    return found, _dedupe(collector.paths), _dedupe(collector.recursive)


@dataclass
class _PathCollector:
    """The path operands of one command text, rebased across its cd segments.

    cd changes the directory later segments run in, so a relative path in
    them is checked both from the starting directory (cd may fail, or run in
    a pipeline subshell) and from every directory a cd may have reached.
    That multiplies: each new cd can double the directories, so k cds gave
    2^k of them and 20 cds took about 40 minutes (review round 3, conf2).
    Two caps keep it small. Past either one the command is mutating, and the
    paths stop mattering (the jail only ever checks read_only commands), so
    collecting stops there. Every join is also charged to the work budget,
    so a fan-out these caps miss still ends in _TooComplex.
    """

    run: _Run
    prefixes: list[str] = field(default_factory=lambda: [""])  # at most _MAX_CD_PREFIXES
    paths: list[str] = field(default_factory=list)
    recursive: list[str] = field(default_factory=list)
    chars: int = 0  # characters of joined paths so far
    stopped: bool = False

    def add(self, result: _SegmentResult) -> str | None:
        """Take one read_only segment's paths and cd target. Returns a
        reason (the command is now mutating) the first time a cap is
        passed, else None."""
        if self.stopped:
            return None
        for path in result.paths:
            self.paths.extend(self._rebased(path))
            if self.chars > _MAX_PATH_CHARS:
                return self._stop("too many paths to check after the directory changes")
        for path in result.recursive:
            self.recursive.extend(self._rebased(path))
            if self.chars > _MAX_PATH_CHARS:
                return self._stop("too many paths to check after the directory changes")
        if result.cd_target is not None:
            # At most _MAX_CD_PREFIXES entries, so the `not in` scans are short.
            new = [c for c in dict.fromkeys(self._rebased(result.cd_target)) if c not in self.prefixes]
            if len(self.prefixes) + len(new) > _MAX_CD_PREFIXES:
                return self._stop("too many directory changes to check the paths")
            self.prefixes.extend(new)
        return None

    def _rebased(self, path: str) -> list[str]:
        """path as seen from every directory tracked so far."""
        joined = [_join(prefix, path) for prefix in self.prefixes]
        size = sum(len(item) for item in joined)
        self.chars += size
        self.run.charge(size)
        return joined

    def _stop(self, reason: str) -> str:
        self.stopped = True
        return reason


def _segment(segment: _Segment, depth: int, run: _Run) -> _SegmentResult:
    found: list[tuple[str, str]] = []
    input_words: list[_Word] = []  # `< file`: read, so its target is a path operand
    text_words: list[_Word] = []  # `<<< text`
    for op, target in segment.redirects:
        found.extend(_redirect_findings(op, target, input_words, text_words))

    words = _strip_prefixes(segment.words, found)
    if not words:
        if not found:
            found.append(("mutating", "a redirection without a command"))
        return _SegmentResult(_worst(found), found)

    cmd, args = words[0], words[1:]
    if not _is_static_command(cmd):
        found.append(("mutating", "the command name is only known at run time"))
        found.extend(_argument_findings(args))
        return _SegmentResult(_worst(found), found)

    name = cmd.text
    base = posixpath.basename(name) or name  # /bin/rm still counts as rm for the danger rules
    found.extend(_escalate(base, args, depth, run))
    if not found:
        if name in READ_ONLY:
            problem, paths, cd_target, recursive = _check_read_only(name, args, input_words, text_words)
            if problem is None:
                return _SegmentResult("read_only", [("read_only", name)], paths, cd_target, recursive)
            found.append(("mutating", problem))
        else:
            verdict = _build_test(name, args)
            found.append(verdict if verdict is not None else ("mutating", _unknown_reason(name, base)))
    found.extend(_handed_on(name, args, depth, run))
    found.extend(_argument_findings(args))
    return _SegmentResult(_worst(found), found)


def _redirect_findings(
    op: str, target: _Word | None, input_words: list[_Word], text_words: list[_Word]
) -> list[tuple[str, str]]:
    if target is None:
        return [("mutating", f"redirection '{op}' has no target")]
    if op in ("<<", "<<-"):
        return [("mutating", "here-documents are not analysed as read-only")]
    if op == "<>":
        return [("mutating", f"'<>' opens {_short(target.text)} for writing")]
    if op == "<<<":
        text_words.append(target)
        return []
    if op == "<":
        input_words.append(target)
        return []
    if op in ("<&", ">&") and _is_fd_target(target):
        return []  # 2>&1, >&2, 2>&-, 2>&1- : duplicate, close or move a descriptor
    if op == "<&":
        return [("mutating", f"unusual input redirection '<&{_short(target.text)}'")]
    # Output: >, >>, >|, &>, &>>, and >&FILE.
    if target.text == "/dev/null" and not target.dynamic() and not target.glob:
        return []
    if _DEVICE_RE.search(target.text):
        return [("destructive", f"writes to a disk device ({_short(target.text)})")]
    return [("mutating", f"writes a file ({op} {_short(target.text)})")]


def _is_fd_target(target: _Word) -> bool:
    """Does bash read the word after >& or <& as a descriptor (copy, close
    or move) rather than a file name?

    bash (redir.c) expands the word first, so quoting does not matter for
    plain ASCII digits (`>&"2"` copies fd 2) or a lone `-` (`>&'-'`
    closes). Anything else after a plain `>&` is a FILE that bash opens for
    writing: `echo x >&٣` writes a file named ٣, because only 0-9 are
    digits to bash (review round 4, conf0). A trailing `-` (move a
    descriptor) counts only when it is unquoted: bash strips it from the
    raw word, so `>&"2-"` writes a file named 2- (probed on bash 3.2).
    Out-of-range digits (`>&2147483648`) are an error in bash, not a file.
    """
    if target.dynamic() or target.glob:
        return False
    text = target.text
    if text == "-" or _ASCII_DIGITS.fullmatch(text):
        return True
    return not target.quoted and text.endswith("-") and bool(_ASCII_DIGITS.fullmatch(text[:-1]))


def _strip_prefixes(words: list[_Word], found: list[tuple[str, str]]) -> list[_Word]:
    """Remove leading NAME=value assignments and shell keywords, noting each.

    Walks with an index and copies the rest once: copying the list for every
    word removed made `{ { { ... ls` (8000 words) take most of a second
    (review round 3, same class as conf2)."""
    i = 0
    while i < len(words):
        first = words[i]
        if _ASSIGNMENT_RE.match(first.raw):
            variable = first.raw.split("=", 1)[0].rstrip("+")
            # Name only: the value may be a secret.
            found.append(("mutating", f"sets the environment variable {variable} for the command"))
            i += 1
            continue
        if _is_keyword(first, _KEYWORD_PREFIXES):
            found.append(("mutating", f"shell syntax '{first.text}' is not analysed as read-only"))
            i += 2 if first.text == "function" else 1
            continue
        if _is_keyword(first, _KEYWORD_NO_COMMAND):
            found.append(("mutating", f"shell syntax '{first.text}' is not analysed as read-only"))
            return []
        break
    return words[i:]


def _is_keyword(word: _Word, table: frozenset[str]) -> bool:
    # Keywords must be unquoted to count. `{` carries the brace flag, which is
    # fine here: as a whole word it opens a command group.
    unknown = word.expansion or word.substitution or word.exotic
    return not word.quoted and not unknown and word.text in table


def _is_static_command(word: _Word) -> bool:
    if word.dynamic():
        return False
    return not word.glob or word.text in ("[", "[[")


def _argument_findings(args: list[_Word]) -> list[tuple[str, str]]:
    """Rules that apply to the arguments of any segment that is not read_only."""
    found = []
    for word in args:
        if _URL_RE.search(word.text):
            found.append(("network", "an argument is a network address"))
        if _DEVICE_RE.search(word.text):
            found.append(("destructive", f"names a disk device ({_short(word.text)})"))
    return found


def _unknown_reason(name: str, base: str) -> str:
    if _INTERPRETER_RE.fullmatch(base):
        return f"'{_short(base)}' can run arbitrary code; interpreters, editors and pagers are never read-only"
    if "/" in name:
        return f"'{_short(name)}' is a program run by path; only listed commands are read-only"
    return f"'{_short(name)}' is not on the read-only or build/test lists"


# ---------------------------------------------------------------------------
# read_only checks
# ---------------------------------------------------------------------------


@dataclass
class _ParsedOptions:
    # The operands as GNU tools read them: GNU getopt permutes, so an option
    # after an operand is still an option, and `--` ends the options.
    operands: list[_Word] = field(default_factory=list)
    # The operands as BSD tools read them. macOS cat, head, tail, ls, wc,
    # stat, du, df, cmp, cut and uniq stop reading options at the first
    # operand (probed), so EVERY word from there on is a file name: a later
    # `-n` or `--` too (`cat f --` opens a file named --), and uniq's second
    # word is the file it WRITES. Unless the spec says the tool permutes on
    # every platform we run on, this is every word from the first operand
    # on; for a tool that permutes it is the same list as `operands`. The
    # checks use whichever reading names more (review round 3, conf1).
    bsd_operands: list[_Word] = field(default_factory=list)
    pattern_given: bool = False  # grep/rg -e PATTERN
    files_mode: bool = False  # rg --files
    seen: set[str] = field(default_factory=set)  # every option letter or long name used
    problem: str | None = None


def _check_read_only(
    name: str, args: list[_Word], input_words: list[_Word], text_words: list[_Word]
) -> tuple[str | None, list[str], str | None, list[str]]:
    """Return (problem, path operands, cd target, recursive operands).

    problem None means read_only.
    """
    problem, path_words, cd_target, recursive = _read_only_operands(name, args, input_words, text_words)
    if problem is None:
        problem = _tilde_problem((*args, *text_words), path_words)
    if problem is not None:
        return problem, [], None, []
    return None, [word.text for word in path_words], cd_target, recursive


def _tilde_problem(words, path_words: list[_Word]) -> str | None:
    """The one rule for tilde expansion in a read_only command: a word with
    an unquoted ~ must be a path operand, or the command is not read_only.

    bash expands a tilde AFTER this module judged the literal text, so the
    text of such a word is not what the program receives. For a path
    operand that is fine: it goes to the workspace jail as written, and the
    jail refuses every operand with a ~ in it. For any other word nothing
    checks the expanded text, and two kinds of word are code: jq's filter
    and printf's format. `jq first=\\"x:~+:\\"` became `first="x:/root/DIR:"`
    with the working directory's name inside it, so a folder named
    `\\(env)` made jq print the environment (review round 5, conf2). In a
    folder named `%n`, `printf ~+ VAR` assigns VAR (probed). Patterns,
    separators and echo's words are refused too rather than listed one by
    one: `echo ~root` reads the user database, and one rule is easier to
    keep than a table of which words are code.

    path_words are the words handed to the jail (by identity: in
    `jq a=~ a=~` the first word is the filter and the second a file).
    """
    with_tilde = [word for word in words if word.tilde]
    if not with_tilde:
        return None  # the usual case
    is_path = {id(word) for word in path_words}
    if any(id(word) not in is_path for word in with_tilde):
        return (
            "an unquoted ~ outside a file path: bash replaces it with a folder name "
            "before the command sees it; quote it"
        )
    return None


def _read_only_operands(
    name: str, args: list[_Word], input_words: list[_Word], text_words: list[_Word]
) -> tuple[str | None, list[_Word], str | None, list[str]]:
    """Check one command against its row of READ_ONLY. Returns (problem,
    the words that are path operands, cd target, recursive operands)."""
    spec = READ_ONLY[name]
    for word in (*args, *input_words, *text_words):
        problem = _dynamic_problem(word)
        if problem:
            return problem, [], None, []
    paths: list[_Word] = []
    for word in input_words:
        problem = _path_glob_problem(word)
        if problem:
            return problem, [], None, []
        paths.append(word)

    mode = spec.operands
    # echo, printf, true and false print (or ignore) their words, but bash
    # expands a glob in any of them first, and expanding one READS a
    # folder: `echo ~/.ssh/*` lists ~/.ssh, `printf '%s\n' .git/*` lists
    # the git dir, `echo */*` follows a symlink out of the workspace. So a
    # word with an unquoted glob goes to the jail like a path (on the host
    # and a GPU box the jail refuses any glob, so these ask; in Docker only
    # one that can reach .git does). Review round 4, conf2.
    # A glob with no / and no leading ~ (`echo *`, `echo [INFO] ok`) reads
    # only the working directory, by name, without following links
    # (probed). The jail already checks that directory, and every cd
    # target is itself a path operand, so such a word needs no check.
    globbed = [word for word in args if word.glob and ("/" in word.text or word.text.startswith("~"))]
    if mode == "anything":
        return None, paths + globbed, None, []
    if mode == "printf":
        problem = _printf_problem(args)
        if problem:
            return problem, [], None, []
        return None, paths + globbed, None, []
    if mode == "test":
        problem, more = _check_test(name, args)
        return problem, (paths + more if problem is None else []), None, []
    if mode == "find":
        problem, more = _check_find(args)
        return problem, (paths + more if problem is None else []), None, []

    parsed = _parse_options(name, spec, args)
    if parsed.problem:
        return parsed.problem, [], None, []
    # Every check below uses the BSD reading: it names every operand the GNU
    # reading names, plus the late words a BSD tool opens as files. (For a
    # tool that permutes everywhere, like grep and rg, the two are the same.)
    operands = parsed.bsd_operands
    if name == "tail" and any(word.text.startswith("+") for word in operands):
        # The obsolete form: macOS and GNU tail read `tail +1f FILE` (also
        # +1F, +5lf, +1cf, GNU's +f) as "start at line 1 and FOLLOW", which
        # never ends on its own (probed on macOS; GNU from its source). It
        # is the -f that DESIGN 9 keeps out. `tail -n +5` says the same
        # without it. Review round 4, conf3.
        return "tail's obsolete +N form can follow the file forever; use tail -n +N", [], None, []
    if spec.max_operands is not None:
        if len(operands) > spec.max_operands:
            return f"{name} takes at most {spec.max_operands} operand(s) here (more can name an output)", [], None, []
        if any(word.glob for word in operands):
            return f"an unquoted glob could give {name} more operands than allowed", [], None, []

    if mode == "none":
        if operands:
            return f"{name} takes no operands here", [], None, []
        return None, paths, None, []
    if mode == "text":
        if name == "type" and not _starts_with_option(args):
            # bash's type stops printing definitions once it has read -t or
            # -P, and a builtin reads options only before the first name
            # (`type hf -t` prints hf's body, then fails on a name "-t").
            # The parser above refused every option but -t and -P, so a
            # first word that is an option means one of them is in effect.
            return (
                "type without -t or -P first prints the whole definition of a shell "
                "function, which a login profile may define; use type -t NAME or type -P NAME",
                [], None, [],
            )
        for word in operands:
            if word.glob:
                return f"unquoted glob '{_short(word.text)}' would expand to file names", [], None, []
        return None, paths, None, []
    if mode == "date":
        if len(operands) > 1 or any(not word.text.startswith("+") or word.glob for word in operands):
            return "date only takes a +FORMAT operand here (other operands can set the clock)", [], None, []
        return None, paths, None, []
    if mode == "cd":
        if not operands:
            return "cd without a directory goes to the home folder", [], None, []
        if len(operands) > 1:
            return "cd takes one directory", [], None, []
        target = operands[0]
        if target.text == "-":
            return "cd - goes to the previous directory, which is unknown here", [], None, []
        if target.glob:
            return f"unquoted glob '{_short(target.text)}' in cd", [], None, []
        return None, paths + [target], target.text, []

    path_words = operands
    if mode == "pattern" and not (parsed.pattern_given or parsed.files_mode) and operands:
        pattern = operands[0]
        if pattern.glob:
            return f"unquoted glob in the {name} pattern; quote it", [], None, []
        path_words = operands[1:]
    if mode == "jq" and operands:
        program = operands[0]
        if program.glob:
            return "unquoted glob in the jq filter; quote it", [], None, []
        if _JQ_UNSAFE_RE.search(program.text):
            return "the jq filter loads modules or reads the environment", [], None, []
        path_words = operands[1:]
    for word in path_words:
        problem = _path_glob_problem(word)
        if problem:
            return problem, [], None, []
        # A lone "-" is a path too. GNU tools read it as standard input, but
        # macOS ls, head, tail, wc, stat, du and tree open a FILE named "-"
        # (probed; a symlink of that name led outside the workspace). The
        # jail checks it: a "-" that does not exist resolves inside the root.
        paths.append(word)
    recursive: list[str] = []
    # rg --files prints file names and never reads a file, so it cannot
    # print .git/config's contents.
    if (name == "rg" and not parsed.files_mode) or (name == "grep" and "-r" in parsed.seen):
        # With no path operand both walk the current directory.
        if path_words:
            recursive = [word.text for word in path_words]
        else:
            recursive = ["."]
    return None, paths, None, recursive


# One conversion in a printf format, as bash's printf builtin reads it: a %,
# then flags, a width and a precision (no letters among them), then length
# letters, then ONE character that says what to do. `%%` is a plain percent
# sign. The pattern reads at least as much as any bash does (it allows any
# non-letter where bash allows only `#'-+ 0`, digits, `*` and `.`), so it
# never misses a conversion bash would run. Group 1 is the conversion.
_PRINTF_CONVERSION_RE = re.compile(r"%(?:%|[^A-Za-z%]*[hjlLtzq]*([^%]?))")


def _printf_problem(args: list[_Word]) -> str | None:
    """Why `printf ARGS` is not read_only, or None.

    printf here is bash's builtin, and it is not only a printer:
    - `printf -v NAME ...` assigns a shell variable. No option is allowed.
    - `%n` in the format assigns too: it stores the number of characters
      written so far in the variable named by the next argument.
      `printf '%s%n' a PATH; cat f` set PATH to "1" and ran ./1/cat
      (probed on bash 3.2; found in review round 5 while checking every
      tool for a parser of its own, class A). Any conversion that ends in
      `n` is refused, whatever sits between the % and the n.
    The format is the first word, or the one after a leading `--`. A glob
    there could expand to a file named like either of the two.
    """
    if args and args[0].text.startswith("-") and args[0].text != "--":
        return f"printf option {_short(args[0].text)} is not on the read-only list"
    format_words = args[1:2] if args and args[0].text == "--" else args[:1]
    for word in format_words:
        if word.glob:
            return "unquoted glob in the printf format"
        for conversion in _PRINTF_CONVERSION_RE.finditer(word.text):
            if conversion.group(1) == "n":
                return "printf %n stores a number in a shell variable"
    return None


def _dynamic_problem(word: _Word) -> str | None:
    if word.substitution:
        return "an argument runs a command substitution"
    if word.expansion:
        # Never echo the expansion itself: ${TOKEN:-default} may hold a secret.
        return "an argument uses a variable or parameter expansion ($...), unknown until it runs"
    if word.brace:
        return "an argument uses brace expansion { }, which can add arguments"
    if word.exotic:
        return "an argument uses $'...' or $\"...\" quoting"
    return None


def _path_glob_problem(word: _Word) -> str | None:
    """A glob in a path is allowed only when it cannot expand to an option.

    `src/*.py` always expands to words starting with `src/`. `*.py` can
    expand to a file named `--pre=x.py`, which a tool would read as an
    option. The run_shell tool refuses globs in path operands on host and
    remote sandboxes anyway (DESIGN 20.3); this rule keeps Docker honest.
    """
    if not word.glob:
        return None
    prefix = word.text[: word.glob_at]
    if not prefix or prefix.startswith("-"):
        return f"unquoted glob '{_short(word.text)}' could expand to names that look like options"
    return None


def _value_problem(name: str, option: str, kind: str, value: str, word: _Word, attached_at: int | None) -> str | None:
    """Check one option value. attached_at is where it starts inside word (None: separate word)."""
    if word.glob:
        # A separate value word with a glob can expand to several words and
        # shift everything after it. An attached glob is fine only for glob
        # options (--include=*.py keeps every expansion an --include).
        if attached_at is None or kind != "glob" or word.glob_at < attached_at:
            return f"unquoted glob in the value of {name} {option}"
        # bash expands the whole word, and with a / in it, it reads a folder
        # literally named like `--include=sub` (a symlink can lead anywhere).
        # Without one it reads only the working directory. Review round 4.
        if "/" in word.text:
            return f"unquoted glob with a / in the value of {name} {option}; quote it"
    if not _VALUE_CHECKS[kind](value):
        return f"{name} {option} value '{_short(value)}' is not allowed here"
    return None


def _parse_options(name: str, spec: _Spec, args: list[_Word]) -> _ParsedOptions:
    """getopt-style parsing against the spec, the GNU way: options may come
    after operands, and every one of them must be on the allowlist. Also
    fills in how a BSD tool reads the same words (see _ParsedOptions)."""
    parsed = _ParsedOptions()
    first_operand: int | None = None  # where a BSD getopt stops reading options
    i = 0
    end_of_options = False
    while i < len(args):
        word = args[i]
        text = word.text
        if end_of_options or text == "-" or not text.startswith("-"):
            if first_operand is None:
                first_operand = i
            parsed.operands.append(word)
            i += 1
            continue
        if text == "--":
            end_of_options = True
            i += 1
            continue
        if text.startswith("--"):
            option, has_value, value = text.partition("=")
            parsed.seen.add(option)
            if option in spec.flags:
                if has_value or word.glob:
                    parsed.problem = f"{name} option {_short(option)} takes no value"
                    return parsed
                if option == "--files":
                    parsed.files_mode = True
            elif option in spec.valued:
                kind = spec.valued[option]
                if kind == "name_value":  # jq --arg NAME VALUE
                    if has_value or i + 2 >= len(args):
                        parsed.problem = f"{name} {option} needs a name and a value"
                        return parsed
                    for extra in args[i + 1 : i + 3]:
                        if extra.glob:
                            parsed.problem = f"unquoted glob in the value of {name} {option}"
                            return parsed
                    i += 2
                elif has_value:
                    parsed.problem = _value_problem(name, option, kind, value, word, len(option) + 1)
                elif kind in _ATTACHED_ONLY_KINDS:
                    # The tool reads (or may read) the next word as an operand,
                    # not as this option's value: refuse rather than guess.
                    parsed.problem = f"{name} {option} takes its value only attached ({option}=VALUE)"
                else:
                    if i + 1 >= len(args):
                        parsed.problem = f"{name} option {option} needs a value"
                        return parsed
                    value_word = args[i + 1]
                    parsed.problem = _value_problem(name, option, kind, value_word.text, value_word, None)
                    i += 1
                if parsed.problem:
                    return parsed
                if kind == "pattern":
                    parsed.pattern_given = True
            else:
                parsed.problem = f"{name} option {_short(option)} is not on the read-only list"
                return parsed
        elif spec.numeric_shorthand and _ASCII_DIGITS.fullmatch(text[1:]) and not word.glob:
            pass  # head -50
        else:
            letters = text[1:]
            if len(letters) > 1 and spec.short_options == "single":
                parsed.problem = f"{name} options are read one per word here, not combined ({_short(text)})"
                return parsed
            j = 0
            while j < len(letters):
                option = "-" + letters[j]
                parsed.seen.add(option)
                if option in spec.flags:
                    j += 1
                    continue
                if option in spec.valued:
                    kind = spec.valued[option]
                    rest = letters[j + 1 :]
                    if rest and spec.short_options == "separate":
                        # Not a getopt tool: it may read `rest` as more
                        # options (tree does), so never as the value.
                        parsed.problem = (
                            f"{name} {option} takes its value as a separate word, "
                            f"and only as the last letter of a group of options"
                        )
                        return parsed
                    if rest.startswith("=") and spec.short_options == "no_equals":
                        parsed.problem = f"{name} reads {option}=VALUE as the value without the =; write {option} VALUE"
                        return parsed
                    if rest:  # -n50, -d, , -g*.py
                        parsed.problem = _value_problem(name, option, kind, rest, word, j + 2)
                    else:
                        if i + 1 >= len(args):
                            parsed.problem = f"{name} option {option} needs a value"
                            return parsed
                        value_word = args[i + 1]
                        parsed.problem = _value_problem(name, option, kind, value_word.text, value_word, None)
                        i += 1
                    if parsed.problem:
                        return parsed
                    if kind == "pattern":
                        parsed.pattern_given = True
                    break
                parsed.problem = f"{name} option {_short(option)} is not on the read-only list"
                return parsed
            else:
                # Only flags in this cluster: a glob in it could expand to anything.
                if word.glob:
                    parsed.problem = f"unquoted glob in {name} option {_short(text)}"
                    return parsed
        i += 1
    if spec.permutes or first_operand is None:
        parsed.bsd_operands = list(parsed.operands)
    else:
        parsed.bsd_operands = list(args[first_operand:])
    return parsed


def _check_test(name: str, args: list[_Word]) -> tuple[str | None, list[_Word]]:
    """test -f PATH, [ -d PATH ], with an optional leading !. Returns
    (problem, the path operand words)."""
    words = list(args)
    if name == "[":
        if not words or words[-1].text != "]":
            return "[ without a closing ]", []
        words = words[:-1]
    if words and words[0].text == "!":
        words = words[1:]
    if len(words) == 2 and words[0].text in FILE_TESTS and not words[1].glob:
        return None, [words[1]]
    return "only a single file test (for example test -f PATH) is read-only", []


def _check_find(args: list[_Word]) -> tuple[str | None, list[_Word]]:
    """find START... EXPRESSION, with only the predicates on the allowlist.
    Returns (problem, the path operand words)."""
    paths: list[_Word] = []
    i = 0
    while i < len(args) and not _starts_find_expression(args[i].text):
        problem = _path_glob_problem(args[i])
        if problem:
            return problem, []
        paths.append(args[i])
        i += 1
    if i < len(args) and args[i].text == ")":
        # GNU find reads a ) here as the start of the expression (and then
        # fails). macOS find reads it as one more START PATH: `find . ')'`
        # walks a file named ")" (probed). Neither reading is useful.
        return "find: a ) with no ( before it (macOS find reads it as a path)", []
    while i < len(args):
        word = args[i]
        text = word.text
        if word.glob:
            return "unquoted glob in a find expression; quote the pattern", []
        if text in FIND_NO_VALUE:
            i += 1
            continue
        if text in FIND_ONE_VALUE:
            if i + 1 >= len(args):
                return f"find {text} needs a value", []
            value = args[i + 1]
            kind = FIND_ONE_VALUE[text]
            if value.glob:
                return "unquoted glob in a find expression; quote the pattern", []
            if not _VALUE_CHECKS[kind](value.text):
                return f"find {text} value '{_short(value.text)}' is not allowed here", []
            if kind == "path":
                paths.append(value)
            i += 2
            continue
        return f"find {_short(text)} is not on the read-only list", []
    return None, paths


def _starts_with_option(args: list[_Word]) -> bool:
    """True when the first word is one bash's getopt reads as options: it
    starts with "-" and is neither a lone "-" (a name) nor "--" (the end
    of the options)."""
    if not args:
        return False
    first = args[0].text
    return first.startswith("-") and first not in ("-", "--")


def _starts_find_expression(text: str) -> bool:
    return text.startswith("-") or text in ("(", ")", "!", ",")


# ---------------------------------------------------------------------------
# build_test
# ---------------------------------------------------------------------------


def _build_test(name: str, args: list[_Word]) -> tuple[str, str] | None:
    """Return a finding when the segment is on the build/test allowlist, else None."""
    if any(word.dynamic() for word in args):
        return None  # npm run $X could be any script
    words = [_python_alias(name)] + [_python_alias(word.text) for word in args]
    for prefix in BUILD_TEST:
        size = len(prefix)
        if tuple(words[:size]) != prefix or any(word.glob for word in args[: size - 1]):
            continue
        rest = words[size:]
        # pytest's --basetemp deletes the folder it names before the run.
        # Looked for anywhere in a word and under every prefix, not only
        # at the start of a word after `pytest`: pytest also takes options
        # INSIDE an option's value (`-o addopts=--basetemp=src`, or
        # --override-ini, deleted src exactly as `--basetemp=src` does;
        # probed on pytest 9), and tox, nox and `npm test --` hand their
        # words on to it. Same class as review round 5, conf22: the flag
        # was not where the rule looked.
        if any("--basetemp" in t for t in rest):
            return ("destructive", "pytest --basetemp deletes that directory before the run")
        if any("addopts" in t for t in rest):
            return ("mutating", "pytest addopts can carry any other option, so this is not a plain test run")
        rewriting = _rewriting_flag(prefix, rest)
        if rewriting is not None:
            return ("mutating", f"{' '.join(prefix)} {rewriting} rewrites the project's files")
        option_glob = _option_glob_problem(args[size - 1 :])
        if option_glob is not None:
            return ("mutating", option_glob)
        if prefix == ("mypy",) and "--install-types" in rest:
            return ("network", "mypy --install-types downloads packages")
        return ("build_test", "build/test: " + " ".join(prefix))
    for prefix, flag, after_dashes in BUILD_TEST_NEEDS_FLAG:
        size = len(prefix)
        if tuple(words[:size]) != prefix or any(w.glob for w in args[: size - 1]):
            continue
        if not _leads_with(words[size:], flag, after_dashes):
            tool = " ".join(prefix)
            return ("mutating", f"{tool} rewrites files unless {flag} comes first ({tool} {flag} ...)")
        option_glob = _option_glob_problem(args[size - 1 :])
        if option_glob is not None:
            return ("mutating", option_glob)
        return ("build_test", "build/test: " + " ".join(prefix) + " " + flag)
    if name == "make":
        targets = [word for word in args if not _MAKE_FLAG_RE.fullmatch(word.text)]
        if not targets or (len(targets) == 1 and targets[0].text in MAKE_TARGETS and not targets[0].glob):
            return ("build_test", ("build/test: make " + " ".join(word.text for word in targets)).rstrip())
    return None


def _leads_with(rest: list[str], flag: str, after_dashes: bool) -> bool:
    """Is `flag` the first word of rest, or (when after_dashes) the first
    word after the first `--`? See BUILD_TEST_NEEDS_FLAG for why only
    these two places count."""
    if rest[:1] == [flag]:
        return True
    if after_dashes and "--" in rest:
        at = rest.index("--")
        return rest[at + 1 : at + 2] == [flag]
    return False


def _option_glob_problem(args: list[_Word]) -> str | None:
    """A reason when a glob among a build/test command's arguments could
    expand to a word the tool reads as an OPTION. `eslint *` in a folder
    that holds a file named `--fix` runs eslint's fix mode, and no rule
    here sees that flag, because bash writes it after this check. A glob
    with a plain prefix (`tests/*.py`, `src/**`) only ever expands to
    words with that prefix."""
    for word in args:
        problem = _path_glob_problem(word)
        if problem:
            return problem
    return None


def _rewriting_flag(prefix: tuple[str, ...], rest: list[str]) -> str | None:
    """The first flag in rest that makes this build/test tool rewrite the
    project's files (without any "=value"), or None.

    Best effort (see _FIX_FLAGS): it knows the documented flags and the
    other spellings the tools' own parsers accept (review round 4, cont0).
    """
    for index, word in enumerate(rest):
        flag, has_value, value = word.partition("=")
        # The option's value: after the "=", or else the next word. Only the
        # two rules below that judge a VALUE use it; a flag that rewrites by
        # its presence is matched by name wherever it stands.
        setting = value if has_value else (rest[index + 1] if index + 1 < len(rest) else "")
        if flag in _FIX_FLAGS:
            return flag
        if flag == "--inline-snapshot" and any(mode in setting for mode in _INLINE_SNAPSHOT_WRITES):
            # `--inline-snapshot fix` means the same as `--inline-snapshot=fix`
            # (review round 5, conf22). A test path after a bare
            # --inline-snapshot that happens to contain "fix" asks too.
            return flag
        if prefix in _SNAPSHOT_RUNNERS:
            if flag in _SNAPSHOT_FLAGS or flag.startswith("--update."):  # vitest --update.x
                return flag
            if _SHORT_FLAGS_RE.fullmatch(flag) and "u" in flag[1:]:
                return flag
        if prefix == ("go", "test") and flag in _GO_GOLDEN_FLAGS:
            return flag
        if prefix == ("ruff", "check") and flag == "--config":
            # --config takes a file OR an inline `KEY = VALUE` override, and
            # `--config 'fix = true'` turns fix mode on. Any value with an
            # "=" counts: a config file named like that only makes it ask.
            if "=" in setting:
                return "--config"
    return None


def _python_alias(text: str) -> str:
    return "python" if _PYTHON_RE.fullmatch(text) else text


# ---------------------------------------------------------------------------
# Escalation rules: network and destructive (and wrappers, which are mutating)
# ---------------------------------------------------------------------------


def _escalate(base: str, args: list[_Word], depth: int, run: _Run) -> list[tuple[str, str]]:
    """Findings for a command name and its arguments. Empty means 'no rule matched'."""
    if depth > _MAX_DEPTH:
        return [("mutating", "commands are nested too deeply to analyse")]
    texts = [word.text for word in args]
    if base in DESTRUCTIVE_COMMANDS:
        return [("destructive", DESTRUCTIVE_COMMANDS[base])]
    if base.startswith("mkfs"):
        return [("destructive", f"'{_short(base)}' formats a disk, erasing it")]
    if base == "printenv" or (base == "env" and not args):
        return [("mutating", "prints environment variables, which can hold secrets (for example on a GPU box)")]
    if base in WRAPPERS:
        return _wrapper_findings(base, args, depth, run)
    if base in SHELLS:
        found = [("mutating", f"'{base}' is a shell: it can run anything")]
        for script in _shell_scripts(args):
            found.extend(_analyse(script, depth + 1, run)[0])
        return found
    if base == "eval":
        found = [("mutating", "'eval' runs its arguments as a command")]
        found.extend(_analyse(" ".join(texts), depth + 1, run)[0])
        return found
    if base in ("source", "."):
        return [("mutating", f"'{base}' runs a script file in the shell")]
    if base == "git":
        return _git_findings(texts)
    if base in ("docker", "podman"):
        return _docker_findings(base, texts)
    if base == "rm":
        return _rm_findings(args)
    if base == "find":
        return _find_findings(args, depth, run)
    if base in ("chmod", "chown", "chgrp"):
        if any(t == "--recursive" or (_SHORT_CLUSTER_RE.fullmatch(t) and "R" in t) for t in texts):
            return [("destructive", f"{base} -R changes a whole directory tree")]
        return []
    if base == "kill":
        return _kill_findings(texts)
    if base == "crontab":
        if any(_SHORT_CLUSTER_RE.fullmatch(t) and "r" in t for t in texts):
            return [("destructive", "crontab -r deletes the whole crontab")]
        return []
    if base == "diskutil":
        verbs = [t.lower() for t in texts if not t.startswith("-")]
        wiping = ("erase", "zero", "random", "secureerase", "partition", "reformat", "delete")
        if any(verb.startswith(wiping) for verb in verbs):
            return [("destructive", "diskutil erases or repartitions a disk")]
        return []
    if base == "systemctl":
        positionals = [t for t in texts if not t.startswith("-")]
        if positionals[:1] and positionals[0] in ("poweroff", "reboot", "halt", "kexec", "suspend", "hibernate"):
            return [("destructive", "systemctl stops or restarts the machine")]
        return []
    if base in ("init", "telinit") and texts[:1] in (["0"], ["6"]):
        return [("destructive", f"{base} {texts[0]} stops or restarts the machine")]
    if base == "rsync":
        return _rsync_findings(texts)
    if base == "ssh":
        found = [("network", "'ssh' connects to another host")]
        rest = _after_options(args, _SSH_VALUED)
        if len(rest) > 1:
            found.extend(_analyse(" ".join(word.text for word in rest[1:]), depth + 1, run)[0])
        return found
    if base in NETWORK_COMMANDS:
        return [("network", f"'{base}' uses the network")]
    return _network_subcommand_findings(base, texts)


_SSH_VALUED = frozenset("-b -c -D -E -e -F -I -i -J -L -l -m -O -o -p -Q -R -S -W -w -B".split())


def _after_options(args: list[_Word], valued: frozenset[str], *, skip_assignments: bool = False) -> list[_Word]:
    """The words after a wrapper's own options (its wrapped command line)."""
    i = 0
    while i < len(args):
        text = args[i].text
        if text == "--":
            i += 1
            break
        if text.startswith("-") and len(text) > 1:
            i += 2 if text in valued else 1
            continue
        if skip_assignments and _is_env_assignment(args[i]):
            i += 1
            continue
        break
    return args[i:]


def _is_env_assignment(word: _Word) -> bool:
    """env's own rule, not bash's: any word with an = after its first
    character is an assignment (macOS and GNU env both look for the =), so
    `env a-b=1 rm -rf x` runs rm."""
    return "=" in word.text[1:]


def _wrapper_findings(base: str, args: list[_Word], depth: int, run: _Run) -> list[tuple[str, str]]:
    found = [("mutating", f"'{base}' runs another command; wrappers are never read-only")]
    if base == "watch":  # watch joins its arguments and runs them with sh -c
        rest = _after_options(args, WRAPPERS["watch"])
        if rest:
            found.extend(_analyse(" ".join(word.text for word in rest), depth + 1, run)[0])
        return found
    if base == "env":
        script = _env_split_string(args)
        if script is not None:  # env -S 'cmd args' splits a string into a command
            found.extend(_analyse(script, depth + 1, run)[0])
            return found
    inner = _after_options(args, WRAPPERS[base], skip_assignments=(base == "env"))
    inner = inner[_WRAPPER_LEADING_OPERANDS.get(base, 0) :]
    if inner:
        found.extend(_escalate_words(inner, depth + 1, run))
    return found


def _env_split_string(args: list[_Word]) -> str | None:
    """The string of env -S STRING, looking only at env's own options."""
    i = 0
    while i < len(args):
        text = args[i].text
        if text in ("-S", "--split-string"):
            return args[i + 1].text if i + 1 < len(args) else None
        if text.startswith("--split-string="):
            return text.split("=", 1)[1]
        if text.startswith("-S") and len(text) > 2:
            return text[2:]
        if text == "--":
            return None
        if text.startswith("-") and len(text) > 1:
            i += 2 if text in WRAPPERS["env"] else 1
            continue
        if _is_env_assignment(args[i]):
            i += 1
            continue
        return None
    return None


def _escalate_words(words: list[_Word], depth: int, run: _Run) -> list[tuple[str, str]]:
    """Escalation rules for a wrapped command line (assignments and keywords allowed)."""
    found: list[tuple[str, str]] = []
    words = _strip_prefixes(words, found)
    if not words:
        return found
    cmd = words[0]
    if not _is_static_command(cmd):
        found.append(("mutating", "the wrapped command's name is only known at run time"))
        return found
    found.extend(_escalate(posixpath.basename(cmd.text) or cmd.text, words[1:], depth, run))
    found.extend(_handed_on(cmd.text, words[1:], depth, run))
    return found


def _shell_scripts(args: list[_Word]) -> list[str]:
    """The script of `sh -c SCRIPT` (any shell, -c possibly combined: -lc, -ec).

    An `o` takes the next word, also when it is combined: `bash -euo pipefail
    -c SCRIPT`. In zsh its value can be attached (-opipefail), and then the
    next word is the script. So a word that was taken for a value and is more
    than a name is given back as well."""
    saw_c = False
    values: list[str] = []
    i = 0
    while i < len(args):
        text = args[i].text
        if text == "--":
            i += 1
            break
        if text in ("--rcfile", "--init-file"):
            i += 2
            continue
        if text.startswith("--"):
            i += 1
            continue
        if text[:1] in ("-", "+") and len(text) > 1:
            saw_c = saw_c or "c" in text[1:]
            i += 1
            for _ in range(text.lower().count("o")):
                if i < len(args) and args[i].text[:1] not in ("-", "+"):
                    values.append(args[i].text)
                    i += 1
            continue
        break
    if not saw_c:
        return []
    return [v for v in values if not v.isidentifier()] + [word.text for word in args[i : i + 1]]


# These read the commands they are given themselves.
_READS_ITS_COMMAND = frozenset({"eval", "ssh", "find", *WRAPPERS, *SHELLS})


def _handed_on(name: str, args: list[_Word], depth: int, run: _Run) -> list[tuple[str, str]]:
    """What a program is told to run, when it is worse than changing files:
    `docker exec box rm -rf /data`, `caffeinate bash -c '...'`. Which words of
    an unknown program are a command nobody can tell, so an `rm` or a shell
    among them is read as one."""
    base = posixpath.basename(name) or name
    if name in READ_ONLY or base in _READS_ITS_COMMAND:
        return []
    texts = [word.text for word in args]
    start = 0
    if base == "git":  # `git rm` is git's own, and what it removes is in the history
        start = next((i for i, t in enumerate(texts) if t in ("foreach", "run")), len(texts))
    found: list[tuple[str, str]] = []
    for i in range(start, len(args)):
        inner = posixpath.basename(texts[i])
        if inner == "rm" or inner in SHELLS:
            found.extend(_escalate(inner, args[i + 1 :], depth + 1, run))
        elif base in ("flock", "script") and texts[i] in ("-c", "--command") and i + 1 < len(args):
            found.extend(_analyse(texts[i + 1], depth + 1, run)[0])
    return [finding for finding in found if _RANK[finding[0]] > _RANK["mutating"]]


def _short_letters(texts: list[str]) -> set[str]:
    """Letters of every short option cluster (-fdx gives f, d, x)."""
    letters: set[str] = set()
    for text in texts:
        if _SHORT_CLUSTER_RE.fullmatch(text):
            letters.update(text[1:])
    return letters


def _rm_findings(args: list[_Word]) -> list[tuple[str, str]]:
    recursive = force = False
    operands: list[_Word] = []
    end_of_options = False
    for word in args:
        text = word.text
        if not end_of_options and text == "--":
            end_of_options = True
        elif not end_of_options and text.startswith("--"):
            if text == "--no-preserve-root":
                return [("destructive", "rm --no-preserve-root can delete the whole filesystem")]
            recursive = recursive or text == "--recursive"
            force = force or text == "--force"
        elif not end_of_options and text.startswith("-") and len(text) > 1:
            recursive = recursive or "r" in text or "R" in text
            force = force or "f" in text
        else:
            operands.append(word)
    if recursive:
        return [("destructive", "rm -r deletes whole directory trees")]
    if force and any(word.expansion or re.fullmatch(r"[~./*?]+", word.text) for word in operands):
        return [("destructive", "rm -f on a sweeping target (/, ~, *, ., or a variable)")]
    return [("mutating", "rm deletes files")]


def _find_findings(args: list[_Word], depth: int, run: _Run) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    i = 0
    while i < len(args):
        text = args[i].text
        if text == "-delete":
            found.append(("destructive", "find -delete removes every match"))
        elif text in ("-exec", "-execdir", "-ok", "-okdir"):
            found.append(("mutating", f"find {text} runs a command for each match"))
            j = i + 1
            while j < len(args) and args[j].text not in (";", "+"):
                j += 1
            found.extend(_escalate_words(args[i + 1 : j], depth + 1, run))
            i = j
        elif text in ("-fprint", "-fprint0", "-fprintf", "-fls"):
            found.append(("mutating", f"find {text} writes a file"))
        i += 1
    return found


def _kill_findings(texts: list[str]) -> list[tuple[str, str]]:
    """kill -9 -1 (or kill -- -1) signals every process the user owns."""
    i = 0
    if texts[:1] in (["-s"], ["-n"]):
        i = 2
    elif texts and texts[0].startswith("-") and texts[0] not in ("--", "-l", "-L"):
        i = 1  # the signal: -9, -KILL, -SIGTERM
    if i < len(texts) and texts[i] == "--":
        i += 1
    if "-1" in texts[i:]:
        return [("destructive", "kill -1 signals every process you own")]
    return []


def _rsync_findings(texts: list[str]) -> list[tuple[str, str]]:
    found = []
    for text in texts:
        if text.startswith("--delete") or text == "--remove-source-files":
            found.append(("destructive", f"rsync {text.split('=')[0]} deletes files"))
        elif text in ("-e", "--rsh") or text.startswith("--rsh="):
            found.append(("network", "rsync with a remote shell uses the network"))
        elif not text.startswith("-") and (text.startswith("rsync://") or re.match(r"[^/]*:", text)):
            found.append(("network", "rsync to or from another host uses the network"))
    return found


_GIT_GLOBAL_WITH_VALUE = frozenset(
    {"-c", "-C", "--git-dir", "--work-tree", "--namespace", "--config-env", "--super-prefix", "--attr-source"}
)


def _git_findings(texts: list[str]) -> list[tuple[str, str]]:
    found = [
        (
            "mutating",
            "git is never read-only in run_shell: a repository's config can make git run programs "
            "(use the git_status and git_diff tools)",
        )
    ]
    i = 0
    while i < len(texts) and texts[i].startswith("-"):
        option = texts[i].split("=", 1)[0]
        found.append(("mutating", f"git option {_short(option)} changes what git runs"))
        i += 2 if texts[i] in _GIT_GLOBAL_WITH_VALUE else 1
    if i >= len(texts):
        return found
    sub, rest = texts[i], texts[i + 1 :]
    positionals = [t for t in rest if not t.startswith("-")]
    letters = _short_letters(rest)

    if (
        sub in ("clone", "fetch", "pull", "push", "ls-remote", "send-email")
        or (sub == "remote" and positionals[:1] in (["update"], ["prune"]))
        or (sub == "submodule" and positionals[:1] in (["update"], ["add"]))
        or (sub == "lfs" and positionals[:1] in (["pull"], ["fetch"], ["push"], ["clone"]))
    ):
        found.append(("network", f"git {sub} talks to a remote"))

    destructive = None
    if sub == "push":
        if (
            any(t in ("--force", "--mirror", "--delete", "--prune", "--force-if-includes") for t in rest)
            or any(t.startswith("--force-with-lease") for t in rest)
            or letters & {"f", "d"}
        ):
            destructive = "git push --force/--delete rewrites or deletes remote branches"
        elif any(p.startswith("+") or (p.startswith(":") and len(p) > 1) for p in positionals):
            destructive = "git push +refspec forces and :branch deletes a remote branch"
    elif sub == "reset" and "--hard" in rest:
        destructive = "git reset --hard discards uncommitted changes"
    elif sub == "clean" and ("--force" in rest or "f" in letters):
        destructive = "git clean -f deletes untracked files"
    elif sub == "checkout" and ("--" in rest or "." in positionals or "--force" in rest or "f" in letters):
        destructive = "git checkout of paths (or -f) overwrites uncommitted changes"
    elif sub == "switch" and ("--discard-changes" in rest or "--force" in rest or "f" in letters):
        destructive = "git switch --discard-changes/-f overwrites uncommitted changes"
    elif sub == "restore" and positionals:
        destructive = "git restore overwrites files with a committed version"
    elif sub == "branch" and (
        "D" in letters or (("--delete" in rest or "d" in letters) and ("--force" in rest or "f" in letters))
    ):
        destructive = "git branch -D deletes a branch even if it is not merged"
    elif sub == "stash" and positionals[:1] in (["drop"], ["clear"]):
        destructive = "git stash drop/clear deletes stashed work"
    elif sub == "update-ref" and ("-d" in rest or "d" in letters):
        destructive = "git update-ref -d deletes a ref"
    elif sub == "reflog" and positionals[:1] in (["expire"], ["delete"]):
        destructive = "git reflog expire/delete removes recovery points"
    elif sub == "gc" and any(t.startswith("--prune") and t != "--prune=never" for t in rest):
        destructive = "git gc --prune deletes unreachable commits"
    elif sub == "prune":
        destructive = "git prune deletes unreachable objects"
    elif sub in ("filter-branch", "filter-repo"):
        destructive = f"git {sub} rewrites history"
    elif sub == "rm" and ("--force" in rest or "f" in letters):
        destructive = "git rm -f discards uncommitted changes"
    elif sub == "worktree" and "remove" in positionals and ("--force" in rest or "f" in letters):
        destructive = "git worktree remove -f discards uncommitted changes"
    if destructive:
        found.append(("destructive", destructive))
    return found


_DOCKER_GLOBAL_WITH_VALUE = frozenset(
    {"-H", "--host", "--context", "-c", "--config", "-l", "--log-level", "--tlscacert", "--tlscert", "--tlskey"}
)


def _docker_findings(base: str, texts: list[str]) -> list[tuple[str, str]]:
    i = 0
    while i < len(texts) and texts[i].startswith("-"):
        i += 2 if texts[i] in _DOCKER_GLOBAL_WITH_VALUE else 1
    if i >= len(texts):
        return []
    sub, rest = texts[i], texts[i + 1 :]
    positionals = [t for t in rest if not t.startswith("-")]
    action = positionals[0] if positionals else None
    if sub in ("rm", "rmi"):
        return [("destructive", f"{base} {sub} deletes containers or images")]
    if sub in ("container", "image", "volume", "network", "builder", "system") and action in ("rm", "remove", "prune"):
        return [("destructive", f"{base} {sub} {action} deletes {sub} data")]
    removes_data = any(t in ("-v", "--volumes") or t.startswith("--rmi") for t in rest)
    if sub == "compose" and "down" in positionals and removes_data:
        return [("destructive", f"{base} compose down -v deletes volumes")]
    if sub in ("pull", "push", "login", "build", "buildx", "search"):
        return [("network", f"{base} {sub} uses the network")]
    if sub == "image" and action in ("pull", "push"):
        return [("network", f"{base} image {action} uses the network")]
    if sub == "compose" and any(p in ("pull", "push", "build") for p in positionals):
        return [("network", f"{base} compose pull/push/build uses the network")]
    return []


def _network_subcommand_findings(base: str, texts: list[str]) -> list[tuple[str, str]]:
    tool = "python" if _PYTHON_ANY_RE.fullmatch(base) else "pip" if _PIP_RE.fullmatch(base) else base
    positionals = [t for t in texts if not t.startswith("-")]
    runs_pip = texts[:2] in (["-m", "pip"], ["-m", "pip3"])
    if tool == "python" and runs_pip and positionals[1:2] in (["install"], ["download"]):
        return [("network", "python -m pip install downloads packages")]
    if tool == "yarn" and not positionals:
        return [("network", "bare 'yarn' installs dependencies")]
    for sub in NETWORK_SUBCOMMANDS.get(tool, ()):
        if tuple(positionals[: len(sub)]) == sub:
            return [("network", f"{tool} {' '.join(sub)} downloads or uploads packages")]
    return []


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _worst(found: list[tuple[str, str]]) -> str:
    level = "read_only"
    for found_level, _reason in found:
        level = max_level(level, found_level)
    return level


def _join(prefix: str, path: str) -> str:
    # Absolute and ~ paths do not depend on the current directory.
    if not prefix or path.startswith(("/", "~")):
        return path
    return posixpath.join(prefix, path)


def _dedupe(items) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _short(text: str, limit: int = 60) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."
