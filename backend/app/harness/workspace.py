"""Where the agent harness touches files and runs commands (Phase 119).

A harness session works inside ONE workspace: a folder on this machine
(`local`), a folder on a GPU instance (`remote_gpu`), or nothing (`none`).
This module is the only door into it. Every file tool, the shell tools, the
git tools and the checkpoint code go through an adapter defined here, and
the adapter enforces the jail:

- A path is resolved to its real path (symlinks followed) and must land at
  or under the workspace root.
- A write never goes through a symlink, never into a directory, and never
  anywhere inside a `.git` directory, in any letter case (APFS is
  case-insensitive, so `.GIT/config` IS `.git/config` on a Mac), nor inside
  the repository's real git dir reached through another name, nor inside
  any folder git would take for a git directory (GIT_DIR_RULES_SOURCE);
  and no write may give a folder that shape. Nothing in such a folder is
  listed, searched or read either.
- Every git call Manifold makes carries a hardened prefix and environment,
  so a repository's own config cannot make Manifold run a program (hooks,
  fsmonitor, external diff; filters are avoided by the callers), and names
  the repository the adapter found first outright (GitPin), so a rewritten
  gitfile or core.worktree can never move it elsewhere.
- Every child process gets a scrubbed environment. The backend loads its
  `.env` secrets into its own environment (load_dotenv), and a model-run
  command must never see them. Its locale is pinned too (PIN_LOCALE), so
  bash splits a command into words exactly as the classifier read it.

Executors are the I/O seam that tests replace: LocalExecutor (a subprocess
here), DockerExecutor (the same, inside a no-network container that mounts
only the root, every git directory and gitfile in it read-only),
SshExecutor (over the instance's managed SSH connection). What a command
leaves behind: on the host and on a GPU box, everything still in its
SESSION is stopped when it ends (or times out, or is interrupted), in
whatever process group (GNU timeout and `set -m` jobs move to their own);
a process that left the session (setsid, a daemon) is not, and is
reported only when it still held the command's output (ExecResult.escaped,
ProcessInfo.escaped). In Docker, nothing outlives the container, which
ends with the command.

The small filesystem primitives the checkpoint code needs (stat without
following the final component, exact writes, unlink without following,
removing emptied directories) are written ONCE, as the FS_OPS_PROGRAM
source below. A local workspace runs it in-process; a remote workspace
ships the same text to the instance as `python3 -I -c`, run from "/" (never
from the workspace, where a model-written json.py would be imported in
place of the real one). One implementation, so the local and remote jails
cannot drift apart.

What this module must never do:
- run a command or touch a path outside the jail on the model's behalf;
- hand a child process the backend's own environment;
- report a stopped process as stopped unless the stop was confirmed, or a
  command as timed out unless the clock says it was;
- read, log or return `.env` values.
"""

from __future__ import annotations

import asyncio
import base64
import codecs
import collections
import dataclasses
import errno
import functools
import json
import logging
import math
import os
import posixpath
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Awaitable, Callable, Iterable

import asyncssh

try:  # not on Windows, where local workspaces are refused anyway
    import fcntl
except ImportError:  # pragma: no cover - Windows
    fcntl = None

from app import volumes
from app.brains import which_with_fallback
from app.config import search_path
from app.connections import when_there_is_room
from app.detached import ended_for_memory
from app.harness.context_engine import display_name
from app.uploads import NOT_YOURS

logger = logging.getLogger("manifold.harness.workspace")


# -- errors ---------------------------------------------------------------------


class WorkspaceError(Exception):
    """A workspace operation failed; the tools turn it into "Error: ..."."""


class PathEscape(WorkspaceError):
    """The jail refused a path: outside the root, or a forbidden write."""


# What a refusal of the git directory tells the model to use instead. Only
# tools that exist, and conditionally: git_status and git_diff are offered
# only in a session whose root is a repository's top level.
GIT_TOOLS_HINT = ("for repository facts use git_status or git_diff when this "
                  "session offers them")


class SearchIncomplete(WorkspaceError):
    """A search stopped before it finished: the time limit cut it short, or
    the engine reported a failure. `matches` holds what it found before it
    stopped (possibly nothing). Never read as "no matches": the files it
    did not reach were not searched."""

    def __init__(self, message: str, *, matches: list[tuple[str, int, str]],
                 engine: str) -> None:
        super().__init__(message)
        self.matches = matches
        self.engine = engine


class WorkspaceUnavailable(WorkspaceError):
    """The workspace cannot be used right now: no workspace, the instance
    is not connected, or a persistent volume is not mounted."""


class OutcomeUnknown(WorkspaceUnavailable):
    """A request reached the workspace, then the link to it failed before
    the answer came back, so it may have been carried out. The tool
    registry reports such a call with ok=None (unknown, never "failed")
    and writes the audit row the tool could not write."""

    outcome_unknown = True


def _refused_before_running(exc: BaseException) -> bool:
    """True when create_process failed in a way that proves the command
    never ran: the box refused the channel or the exec request
    (asyncssh.ChannelOpenError). Any other failure may come after the box
    accepted the exec request."""
    try:
        import asyncssh
    except ImportError:          # pragma: no cover - asyncssh is a dependency
        return False
    return isinstance(exc, asyncssh.ChannelOpenError)


class PartialChange(WorkspaceError):
    """A file change (a write, an unlink) failed AFTER it had started
    changing the file: the old content was already truncated or unlinked
    when the disk filled up, or the program doing it died without
    answering. The file may now be
    missing, empty or partly written. Like OutcomeUnknown, the tool
    registry reports it with ok=None and writes the audit row; unlike it,
    nothing is wrong with the link, so it is not WorkspaceUnavailable.
    `after_text` is the registry's follow-up sentence for the model."""

    outcome_unknown = True
    after_text = ("The file may already have been changed: it may now be missing, "
                  "empty or partly written. Read it before repeating the change; "
                  "a rollback to this step's checkpoint restores it when "
                  "checkpoints cover the file.")


def _cause_of(exc: BaseException) -> BaseException:
    """The error underneath a wrapper (what actually broke the link)."""
    return exc.__cause__ if exc.__cause__ is not None else exc


class RootRefused(WorkspaceError):
    """A workspace root refused at session creation.

    `status` is the HTTP status the route maps it to: 409 for a refusal
    (the request is well formed but this root may not be used), 422 for a
    request that names no root at all.
    """

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# -- git hardening (DESIGN 20.1) ---------------------------------------------------

# Every git call the harness makes starts with these. A repository's own
# config is attacker-controlled once a model can write files: without them
# `git status` can run core.fsmonitor, a ref update can run a
# reference-transaction hook, and `git diff` can run diff.external.
GIT_HARDENING_ARGS: tuple[str, ...] = (
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "core.untrackedCache=false",
    "-c", "safe.bareRepository=explicit",
    "-c", "diff.external=",
    "-c", "core.quotePath=false",
    "-c", "color.ui=never",
    "-c", "commit.gpgSign=false",
)

# The environment every harness git call adds on top of the scrubbed one.
# GIT_OPTIONAL_LOCKS=0 keeps `git status` from rewriting the user's real
# .git/index (and taking index.lock under their IDE).
GIT_ENV: dict[str, str] = {
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
    "GIT_PAGER": "cat",
    "GIT_CONFIG_NOSYSTEM": "1",
}

# Put before a subcommand that takes pathspecs (ls-files, ls-tree, diff,
# status) so a path argument means that path, never a glob. Per command,
# not in GIT_ENV: `git check-ignore` refuses literal pathspec magic.
LITERAL_PATHSPECS = "--literal-pathspecs"

# The identity on checkpoint commits. Never the user's: a checkpoint is
# Manifold's record, and borrowing the user's name would put words in
# their mouth.
MANIFOLD_GIT_IDENTITY: dict[str, str] = {
    "GIT_AUTHOR_NAME": "Manifold",
    "GIT_AUTHOR_EMAIL": "harness@manifold.invalid",
    "GIT_COMMITTER_NAME": "Manifold",
    "GIT_COMMITTER_EMAIL": "harness@manifold.invalid",
}


def git_argv(args: Iterable[str], *, git: str = "git") -> list[str]:
    """The full argv of one hardened harness git call."""
    return [git, *GIT_HARDENING_ARGS, *args]


# -- the pinned repository (review round 4, conf4) ----------------------------------
#
# Git finds its repository again on every call: through <root>/.git (a
# directory, a symlink, or a gitfile saying `gitdir: <path>`), and then its
# config's core.worktree says where the files are. Both can be rewritten
# after a session starts (container code can rewrite a gitfile in the root;
# a probe pointed it at a git dir it built whose core.worktree was the
# user's home, and Manifold's git_diff printed ~/.ssh/id_rsa). So the
# adapter finds the repository ONCE (GitPin) and every later harness git
# call names it outright with GIT_DIR, GIT_COMMON_DIR and GIT_WORK_TREE,
# which override both the `.git` lookup and core.worktree. Before each call
# it also checks that <work tree>/.git still leads to the pinned git dir,
# and refuses (GitPinBroken) when it does not: something changed it, and
# the user's own git there would now follow it.


@dataclass(frozen=True)
class GitPin:
    """The repository a session's harness git works on. `work_tree` None:
    Manifold's git does not run (no repository, or one with no work tree
    here); `reason` says why, for checkpoint_support."""

    git_dir: str | None             # real path of `rev-parse --absolute-git-dir`
    common_dir: str | None          # real path of `rev-parse --git-common-dir`
    work_tree: str | None           # real path of `rev-parse --show-toplevel`
    reason: str | None = None

    def dirs(self) -> tuple[str, ...]:
        """The git dir and the common dir (once each), for the jail."""
        return tuple(dict.fromkeys(d for d in (self.git_dir, self.common_dir) if d))

    def env(self) -> dict[str, str]:
        """What names the repository outright on every git call."""
        if self.work_tree is None:
            return {}
        return {"GIT_DIR": self.git_dir, "GIT_COMMON_DIR": self.common_dir,
                "GIT_WORK_TREE": self.work_tree}


class GitPinBroken(WorkspaceError):
    """<work tree>/.git no longer leads to the git dir the session started
    with. Manifold's git refuses to run until someone looks."""


def git_pin_broken(pin: GitPin) -> GitPinBroken:
    return GitPinBroken(
        f"the workspace's .git ({display_name(posixpath.join(pin.work_tree, '.git'))}) "
        f"no longer leads to the repository this session started with "
        f"({display_name(pin.git_dir)}), so "
        f"Manifold's git refuses to run. Something changed or replaced .git during "
        f"the session; check it (and do not run git there yourself) before going on")


def no_repository_result(pin: GitPin) -> "ExecResult":
    """What a harness git call answers when the session has no repository
    to work on: git's own "fatal" exit, with the reason; nothing runs."""
    reason = pin.reason or "not a git repository"
    return ExecResult(exit_code=128, stdout="", stderr=f"fatal: {reason}\n",
                      stderr_bytes=f"fatal: {reason}\n".encode())


# How git itself reads the two one-line pointer files (setup.c). They are
# read HERE, once, so no other parser of them can drift from git's (review
# round 5, conf6: a second, looser reading called a sound repository
# "changed"):
# - a gitfile (`.git` as a file) is at most 1 MiB, starts with exactly
#   "gitdir: ", and everything after that, minus every trailing CR and LF,
#   is the path (git cuts it at a NUL byte, being C). Not `str.strip()`:
#   a leading or trailing space is part of the path.
# - a `commondir` file is the path, minus every trailing CR and LF.
# Both are read through a symlink, as git reads them (it stats the path).
GITFILE_MAX_BYTES = 1 << 20
GITFILE_PREFIX = "gitdir: "

# Two readings of "where does this `.git` entry lead?" (the `strict`
# argument of the four functions below):
# - The pin check asks "does it still lead to the pinned git dir?". There
#   None, whatever the cause, is "no", and "no" refuses (GitPinBroken), so
#   a lookup that failed may read as None. That is the default.
# - The docker mount scan asks "what must be mounted read-only?". There
#   None means "nothing to protect", so a lookup that FAILED must never
#   read as None: a nested `.git` whose path was one character past
#   PATH_MAX was neither mounted read-only nor refused (review round 26,
#   confirmed[5]). With `strict`, only "nothing has that name" (ENOENT,
#   ENOTDIR) and "it is there and is not that kind of file" are None; any
#   other failure raises _CouldNotLook.
_NOT_THERE = (errno.ENOENT, errno.ENOTDIR)


class _CouldNotLook(Exception):
    """A lookup could not be made (which is not "nothing is there"). Its
    text is the reason, in the system's words."""


def _read_pointer_file(path: str, *, strict: bool = False) -> str | None:
    """The text of a gitfile or commondir file as git would take it (see
    above), or None when it is not a readable regular file of at most
    GITFILE_MAX_BYTES. `strict`: a file that could not be opened or read,
    other than because nothing has that name, raises _CouldNotLook."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError as exc:
        if strict and exc.errno not in _NOT_THERE:
            raise _CouldNotLook(exc.strerror or "it could not be opened") from exc
        return None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > GITFILE_MAX_BYTES:
            return None
        chunks = []
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
    except OSError as exc:
        if strict:
            raise _CouldNotLook(exc.strerror or "it could not be read") from exc
        return None
    finally:
        os.close(fd)
    data = b"".join(chunks).rstrip(b"\r\n")
    return data.split(b"\0", 1)[0].decode("utf-8", "surrogateescape")


def _real_dir(target: str, *, strict: bool) -> str | None:
    """The real path of `target` when it is a directory (through symlinks
    too), else None. `strict`: "could not tell" raises _CouldNotLook. The
    real path then comes from the shared walk (PATH_LOOKUP_SOURCE), because
    os.path.realpath carries on past a lookup that failed as if nothing
    were wrong."""
    if not strict:
        return os.path.realpath(target) if os.path.isdir(target) else None
    try:
        is_dir = stat.S_ISDIR(os.stat(target).st_mode)
    except OSError as exc:
        if exc.errno in _NOT_THERE:
            return None
        raise _CouldNotLook(exc.strerror or "the lookup failed") from exc
    if not is_dir:
        return None
    real, why = _LOCAL_PATH_LOOKUP["real_path"](target)
    if why is not None:
        raise _CouldNotLook(why)
    return real


def gitfile_target(entry: str, *, strict: bool = False) -> str | None:
    """The real path of the directory the gitfile `entry` names (a
    relative path is relative to the folder `entry` is in, as spelled), or
    None when `entry` is not a gitfile naming a directory."""
    text = _read_pointer_file(entry, strict=strict)
    if text is None or not text.startswith(GITFILE_PREFIX) or len(text) == len(GITFILE_PREFIX):
        return None
    target = os.path.join(os.path.dirname(entry), text[len(GITFILE_PREFIX):])
    return _real_dir(target, strict=strict)


def commondir_target(git_dir: str, *, strict: bool = False) -> str | None:
    """The real path of the common dir a worktree's git dir points at
    through its `commondir` file, or None when it has none."""
    text = _read_pointer_file(os.path.join(git_dir, "commondir"), strict=strict)
    if not text:
        return None
    return _real_dir(os.path.join(git_dir, text), strict=strict)


def where_git_entry_leads(entry: str, *, strict: bool = False) -> str | None:
    """The real path of the git dir a `.git` entry leads to, as git reads
    it: a directory (or a symlink to one) is itself; anything else is read
    as a gitfile (gitfile_target). None when it leads to no directory."""
    real = _real_dir(entry, strict=strict)
    return real if real is not None else gitfile_target(entry, strict=strict)


# The same check in POSIX shell, for a GPU box: `$_hx_w` is the pinned work
# tree, `$_hx_g` the pinned git dir. Exits GIT_PIN_EXIT, saying
# GIT_PIN_MARKER on stderr, when <work tree>/.git leads elsewhere. Builtins
# only (cd -P / pwd -P resolve symlinks), so it costs no round trip.
# The gitfile is read as gitfile_target reads it: the WHOLE file (the loop
# keeps every line; a plain `read` would take only the first), then every
# trailing CR and LF is cut. A relative path gets "./" in front, so cd
# reads it as a path whatever it starts with. (A NUL byte in a gitfile is
# the one difference left: the shell drops it where git stops at it. The
# check then fails closed, and a check that fails when the session starts
# is reported as "could not follow", never as a change; see git_pin.)
GIT_PIN_EXIT = 86
GIT_PIN_MARKER = "manifold-git-pin-mismatch"
GIT_PIN_CHECK_SHELL = (
    '_hx_e="$_hx_w/.git"; _hx_t=\n'
    'if [ -d "$_hx_e" ]; then _hx_t=$(cd -P "$_hx_e" 2>/dev/null && pwd -P)\n'
    'elif [ -f "$_hx_e" ]; then\n'
    "  _hx_nl='\n'; _hx_cr=$(printf '\\r'); _hx_l=; _hx_x=\n"
    '  while IFS= read -r _hx_x || [ -n "$_hx_x" ]; do _hx_l=$_hx_l$_hx_x$_hx_nl; _hx_x=; '
    'done < "$_hx_e"\n'
    '  while :; do case $_hx_l in\n'
    '    *"$_hx_nl") _hx_l=${_hx_l%"$_hx_nl"};; *"$_hx_cr") _hx_l=${_hx_l%"$_hx_cr"};;\n'
    '    *) break;; esac; done\n'
    '  case $_hx_l in "gitdir: "?*)\n'
    '    _hx_d=${_hx_l#gitdir: }; case $_hx_d in /*) ;; *) _hx_d=./$_hx_d;; esac\n'
    '    _hx_t=$(cd -P "$_hx_w" 2>/dev/null && cd -P "$_hx_d" 2>/dev/null && pwd -P);;\n'
    '  esac\n'
    'fi\n'
    f'if [ "$_hx_t" != "$_hx_g" ]; then echo "{GIT_PIN_MARKER}" >&2; '
    f'exit {GIT_PIN_EXIT}; fi\n')


def git_pin_refused(result: "ExecResult") -> bool:
    """Did the box's pin check refuse the call (GIT_PIN_CHECK_SHELL)?"""
    return (result.exit_code == GIT_PIN_EXIT
            and GIT_PIN_MARKER in (result.stderr or ""))


# -- the scrubbed environment (DESIGN 5.4 + 20.1) ----------------------------------

# The only variables a child process inherits from the backend. Everything
# else, including every .env secret load_dotenv put into os.environ, stays
# behind.
# LANG and LC_* are NOT kept: the locale is pinned instead (below).
SCRUBBED_KEEP: tuple[str, ...] = (
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR",
)

DEFAULT_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"


# -- the pinned locale (review round 3, conf0) ---------------------------------------
#
# The shell classifier (risk.py) reads a command as Unicode text, where `\`
# always escapes the next character. Bash reads it as bytes in its locale's
# character set, and in the legacy CJK sets (GBK, GB18030, Big5, Shift_JIS)
# 0x5C (`\`) can be the second byte of a two-byte character: `丁\; touch x`
# then loses its backslash and the `;` becomes live syntax. A backend
# started from a terminal with LANG=zh_CN.GBK ran commands it had read as
# plain `echo`. So no command a model runs ever inherits the backend's
# locale: it gets a UTF-8 locale (where bytes >= 0x80 never pair with an
# ASCII byte), or the plain C locale (one byte, one character) when the
# machine has no UTF-8 locale. Either way bash splits words exactly as the
# classifier did. A side benefit: messages are in English, which the tools
# parse (`command not found`).

# The UTF-8 locales tried, best first. glibc lists them as "C.utf8" and
# "en_US.utf8"; macOS as "C.UTF-8" and "en_US.UTF-8".
UTF8_LOCALE_CANDIDATES: tuple[str, ...] = ("C.UTF-8", "C.utf8", "en_US.UTF-8",
                                           "en_US.utf8")


@functools.lru_cache(maxsize=1)
def host_locale() -> str:
    """The locale every command on THIS machine runs in: the first UTF-8
    candidate `locale -a` lists, else "C". Asked once per backend."""
    try:
        listed = subprocess.run(["locale", "-a"], capture_output=True, timeout=5.0,
                                env={"PATH": DEFAULT_PATH}, check=False)
        available = set(listed.stdout.decode("utf-8", "replace").split())
    except (OSError, subprocess.TimeoutExpired):
        available = set()
    for name in UTF8_LOCALE_CANDIDATES:
        if name in available:
            return name
    return "C"


# The same choice made by a remote or container shell, with builtins only
# (no process on every command). `${#e}` counts characters in the current
# locale: the two bytes C3 A9 are ONE character only when a UTF-8 locale
# is in effect. The locale is reset to C before each try because a failed
# `export LC_ALL=...` leaves the previous locale in force, which could be a
# legacy multi-byte one where those two bytes are also one character. A
# shell without $'...' (dash) never sees length 1 and ends in C, which is
# safe. ONE line, so a script can put it on its own first line: bash parses
# each line only after running the one before, so the lines after it are
# read in the pinned locale (on the SAME line they would not be).
PIN_LOCALE = (
    "export LC_ALL=C; _hx_e=$'\\xc3\\xa9'; "
    "for _hx_l in " + " ".join(UTF8_LOCALE_CANDIDATES) + "; do "
    "{ export LC_ALL=$_hx_l; } 2>/dev/null; "
    "if [ \"${#_hx_e}\" = 1 ]; then break; fi; export LC_ALL=C; done; "
    "export LANG=\"$LC_ALL\"; unset _hx_e _hx_l LC_CTYPE LANGUAGE")

# Variables that change what an allowlisted command DOES: ripgrep reads
# extra flags (e.g. --pre, which runs a program) from RIPGREP_CONFIG_PATH,
# grep from GREP_OPTIONS, a non-interactive bash sources BASH_ENV/ENV, and
# CDPATH/POSIXLY_CORRECT change how cd and option parsing behave.
# GIT_CONFIG_PARAMETERS is git's `git -c` channel: git reads it AFTER the
# GIT_CONFIG_COUNT keys of SANDBOX_GIT_CONFIG_ENV, and the last value of a
# key wins, so a profile or image that set it replaced all three forced
# keys (review round 21). (The config FILES a profile can name,
# GIT_CONFIG_GLOBAL and GIT_CONFIG_SYSTEM, are read before the command
# scope and cannot replace them, so they are left alone.) The local env is
# built from an allowlist so none of these arrive; a remote or container
# shell (whose login profile may set them) unsets them first, and does not
# run the command when the profile made one read-only (REFUSE_READONLY).
ENV_INJECTION_VARS: tuple[str, ...] = (
    "RIPGREP_CONFIG_PATH", "GREP_OPTIONS", "BASH_ENV", "ENV", "CDPATH",
    "POSIXLY_CORRECT", "GIT_CONFIG_PARAMETERS",
)
UNSET_INJECTION = "unset " + " ".join(ENV_INJECTION_VARS)

# Shell options that change what an allowlisted command MEANS, turned back
# off after a login profile (review round 15, conf2). The jail judges a
# command as a plain non-interactive bash runs it, where all of these are
# off; a profile can turn them on:
#   cdable_vars  `cd HOME` changes into $HOME when no folder HOME exists
#                (the jail judged it as a folder inside the workspace)
#   autocd, cdspell                    more ways for cd to go elsewhere
#   dotglob extglob failglob globstar nocaseglob nullglob nocasematch
#                how globs and patterns match (extglob also how bash parses)
#   expand_aliases  a profile's aliases replace command names
#   set -f (noglob)  globs not expanded
#   set -k (keyword) `cmd NAME=value` puts NAME in cmd's environment
#                instead of passing the word as an argument
#   set -P (physical) `cd link/..` follows the link out of the workspace
#   set -o posix   posix mode (unset POSIXLY_CORRECT also ends it)
# One `shopt -u` for all: bash skips a name it does not have (bash 3.2 has
# no autocd or globstar) and still turns the others off. Its complaint is
# hidden, and `|| :` keeps a profile's `set -e` from ending the shell on
# that failure. It must run on line 1 (see without_injection), first.
_RESET_OPTIONS = (
    "builtin shopt -u cdable_vars autocd cdspell dotglob extglob failglob globstar "
    "nocaseglob nocasematch nullglob expand_aliases 2>/dev/null || :; "
    "builtin set +f +k +P +o posix")


# The wrapper's exit code when the login profile left the command's folder
# unenterable, or a variable it must reset read-only: the command did not
# run (see without_injection). The same number as NO_NONCE_EXIT, the
# wrapper's other "did not run" refusal; a command may also exit 125
# itself, so the stderr line says which.
CWD_LOST_EXIT = 125

# The variable that carries the Docker image's own PATH past the image's
# login profile (see DockerExecutor.container_argv and without_injection).
IMAGE_PATH_VAR = "_hx_image_path"

# Every variable the lines after the profile set or unset (without_injection
# lines 1 and 2: the injection variables, the locale, the search paths and
# the helper names those lines use). A test keeps this in step with them.
RESET_VARIABLES: tuple[str, ...] = ENV_INJECTION_VARS + (
    "PATH", "LD_LIBRARY_PATH", "LC_ALL", "LANG", "LC_CTYPE", "LANGUAGE",
    "IFS", "_hx_e", "_hx_l", "_mp", "_ml", "d",
    # Exported again on line 2 (round 20): a profile's own GIT_CONFIG_COUNT
    # replaced Manifold's git hardening for every git the model ran.
    "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0",
    "GIT_CONFIG_KEY_1", "GIT_CONFIG_VALUE_1", "GIT_CONFIG_KEY_2",
    "GIT_CONFIG_VALUE_2", "GIT_OPTIONAL_LOCKS",
    # Docker only (round 21): the image's PATH, recorded before the profile.
    IMAGE_PATH_VAR,
)

# Refuse when the profile made any of them read-only (review round 19,
# conf4). bash cannot unset or assign a read-only variable: it complains
# and carries on, so a `readonly CDPATH=/x` survived the unset and a
# read-only `cd etc && cat f` left the workspace (cd follows CDPATH); with
# the profile's `set -e` the failed unset ended the shell instead, and the
# command that never ran was reported as `exit 1`. One test covers every
# way: `unset -v` fails exactly when a variable is read-only, and running
# it in a subshell `( )` leaves this shell's variables as they were.
REFUSE_READONLY = (
    f"( builtin unset -v {' '.join(RESET_VARIABLES)} ) 2>/dev/null || "
    "{ echo 'manifold: the login profile made one of these variables read-only, so "
    f"Manifold cannot reset it before the command: {' '.join(RESET_VARIABLES)}; "
    f"nothing was run' >&2; exit {CWD_LOST_EXIT}; }}")

# The start of line 1 (see without_injection): the option reset, then the
# read-only check, both before any variable is touched. (The name is from
# round 15, when it held only the options.)
RESET_SHELL_OPTIONS = f"{_RESET_OPTIONS}; {REFUSE_READONLY}"


def without_injection(script: str, *, cwd: str, image_path: bool = False) -> str:
    """`script` for a login shell (remote, container), whose profile runs
    before it and may undo what the jail judged the command against
    (review round 8, conf0). After the profile, before the script:

    line 1: turn off the shell options a profile may have turned on
            (RESET_SHELL_OPTIONS, review round 15: `cdable_vars` made
            `cd HOME` leave the workspace), refuse (CWD_LOST_EXIT) when the
            profile made a variable these lines reset read-only
            (REFUSE_READONLY, review round 19), unset ENV_INJECTION_VARS and
            pin the locale again (a profile may set LC_ALL itself). Its own
            line, so the rest is parsed in the pinned locale and without
            the profile's extglob or aliases. The option reset comes first:
            a profile's `set -k` would otherwise turn this line's own
            `export LC_ALL=C` into a bare `export`.
    line 2: keep only the absolute entries of PATH and LD_LIBRARY_PATH (a
            profile's `export PATH="$X:$PATH"` with X unset adds an empty
            entry, which means the current folder: a workspace file named
            `cat` would run, or a workspace .so be loaded); then go back to
            `cwd`, the folder the jail judged every relative operand
            against (a profile may `cd "$HOME"`). `builtin`: a profile's
            own `cd` function (one that activates a folder's venv, say)
            must not run in the workspace. If that fails the command does
            NOT run (CWD_LOST_EXIT): running it anywhere else would read
            what nobody judged.

    `image_path` (Docker only, review round 21): line 2 first puts the
    image's own PATH, recorded before the profile ran (IMAGE_PATH_VAR),
    back in front of the profile's. In a container the image's `ENV PATH`
    is what its author meant the command to see, and Debian's /etc/profile
    (the base of most official images) sets PATH outright, which hid
    /usr/local/go/bin, /usr/local/cargo/bin, /opt/conda/bin or a venv. The
    profile's own folders stay reachable after the image's. The result goes
    through the same absolute-only filter. On a GPU box the profile's PATH
    is the one the user sees in a terminal, so it is left as it is.

    The script starts on line 3."""
    refuse = ("{ echo 'manifold: could not return to the command folder after "
              "the login profile; nothing was run' >&2; "
              f"exit {CWD_LOST_EXIT}; }}")
    # The git hardening (SANDBOX_GIT_CONFIG_ENV) is exported again here:
    # a profile that sets its own GIT_CONFIG_COUNT replaced it (round 20).
    git_again = "export " + " ".join(
        f"{key}={shlex.quote(value)}" for key, value in SANDBOX_GIT_CONFIG_ENV.items())
    # `${X-}`: a variable the profile unset expands to nothing even under
    # its `set -u` (which would otherwise end the shell here); the empty
    # entry that leaves is dropped by the filter right after.
    restore_image = (f'PATH="${{{IMAGE_PATH_VAR}-}}:${{PATH-}}"; unset {IMAGE_PATH_VAR}; '
                     if image_path else "")
    return (f"{RESET_SHELL_OPTIONS}; {UNSET_INJECTION}; {PIN_LOCALE}\n"
            f"{restore_image}"
            f"{SANITIZE_REMOTE_PATH}; {SANITIZE_REMOTE_LIBRARY_PATH}; {git_again}; "
            f"builtin cd -- {shlex.quote(cwd)} || {refuse}\n"
            f"{script}")

# Fixed values every command gets: no pager can block, no prompt can hang,
# and the command can tell it runs under the harness.
COMMAND_ENV: dict[str, str] = {
    "TERM": "dumb",
    "PAGER": "cat",
    "GIT_PAGER": "cat",
    "GIT_TERMINAL_PROMPT": "0",
    "MANIFOLD_HARNESS": "1",
}

# Git config forced on ANY git a model-run command starts, through git's
# own GIT_CONFIG_COUNT mechanism. safe.bareRepository=explicit refuses a
# fake git dir a model wrote into the tree (a probe ran fsmonitor through
# one); the other two neutralise the two config keys that run programs on
# a plain `git status`. Outside this machine they are exported again after
# the login profile, and the profile's GIT_CONFIG_PARAMETERS is unset
# (ENV_INJECTION_VARS), so neither git env channel can replace them. A
# profile can still put its own `git` program or function in front: that
# is the profile owner's choice (review round 8), not something these
# variables can stop.
SANDBOX_GIT_CONFIG_ENV: dict[str, str] = {
    "GIT_CONFIG_COUNT": "3",
    "GIT_CONFIG_KEY_0": "safe.bareRepository",
    "GIT_CONFIG_VALUE_0": "explicit",
    "GIT_CONFIG_KEY_1": "core.fsmonitor",
    "GIT_CONFIG_VALUE_1": "false",
    "GIT_CONFIG_KEY_2": "core.hooksPath",
    "GIT_CONFIG_VALUE_2": "/dev/null",
    "GIT_OPTIONAL_LOCKS": "0",
}

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def scrubbed_env(environ: dict[str, str] | None = None) -> dict[str, str]:
    """The environment a harness child process runs with.

    Built from an allowlist, never by deleting known secrets from a copy:
    a denylist misses the secret nobody thought of.
    """
    source = os.environ if environ is None else environ
    env = {key: source[key] for key in SCRUBBED_KEEP if source.get(key)}
    # Only absolute entries: an empty, "." or relative PATH entry would let
    # a file in the workspace named `ls` run in place of the real one.
    parts = [p for p in env.get("PATH", DEFAULT_PATH).split(os.pathsep)
             if p and os.path.isabs(p)]
    # With the folders that a backend started from Finder does not have, so
    # `uv`, `npm` and friends resolve the way they do in the user's terminal.
    env["PATH"] = search_path(os.pathsep.join(parts))
    # Never the backend's own LANG/LC_ALL (see PIN_LOCALE): a pinned one.
    env["LC_ALL"] = env["LANG"] = host_locale()
    env.update(COMMAND_ENV)
    env.update(SANDBOX_GIT_CONFIG_ENV)
    return env


# Shell that keeps only the absolute entries of $PATH, as scrubbed_env()
# does locally. An empty, "." or relative entry means "the current
# directory", and Manifold's own remote commands run from the workspace
# root: a program named `git` or `setsid` the model put there would run in
# place of the real one. The loop runs in a subshell so IFS and noglob
# changes stay there; the trailing ":" printf leaves is cut off. The case
# pattern is written `(/*)`: bash 3.2 misparses a bare `/*)` inside $( ).
SANITIZE_REMOTE_PATH = (
    "_mp=$(IFS=:; set -f; for d in $PATH; do case $d in (/*) printf '%s:' \"$d\";; "
    "esac; done); _mp=${_mp%:}; export PATH=\"${_mp:-" + DEFAULT_PATH + "}\"; unset _mp")

# The same for LD_LIBRARY_PATH (review round 8, conf0): an empty or
# relative entry makes the dynamic loader look in the current folder, so a
# workspace `libc.so.6` or `libz.so.1` would be loaded into every program,
# a read-only `cat` included. The common profile line
# `export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH` leaves
# such an entry when the variable was unset. No entries left: unset it.
# The loader splits this variable on ";" as well as ":" (ld.so(8)), so the
# loop does too (review round 9, conf0): `/usr/local/cuda/lib64;` is an
# absolute entry and an empty one to the loader. The kept entries are
# joined with ":". PATH above is split on ":" only, as bash and execvp do:
# there a ";" is part of a folder's name.
SANITIZE_REMOTE_LIBRARY_PATH = (
    "_ml=$(IFS=':;'; set -f; for d in ${LD_LIBRARY_PATH-}; do case $d in (/*) printf '%s:' \"$d\";; "
    "esac; done); _ml=${_ml%:}; if [ -n \"$_ml\" ]; then export LD_LIBRARY_PATH=\"$_ml\"; "
    "else unset LD_LIBRARY_PATH; fi; unset _ml")


def remote_env_exports(extra: dict[str, str] | None = None) -> str:
    """`export K=V` lines for a remote or container shell: the same fixed
    values scrubbed_env() adds locally, plus `extra` (shell-quoted), with
    $PATH and $LD_LIBRARY_PATH cut down to their absolute entries."""
    values = {**COMMAND_ENV, **SANDBOX_GIT_CONFIG_ENV, **(extra or {})}
    lines = []
    for key, value in values.items():
        if not _ENV_NAME.fullmatch(key):
            raise ValueError(f"not an environment variable name: {key!r}")
        lines.append(f"export {key}={shlex.quote(str(value))}")
    lines.append(SANITIZE_REMOTE_PATH)
    lines.append(SANITIZE_REMOTE_LIBRARY_PATH)
    lines.append(UNSET_INJECTION)
    lines.append(PIN_LOCALE)
    return "\n".join(lines)


# -- results and process records ----------------------------------------------------

DEFAULT_MAX_OUTPUT_BYTES = 8_000_000
GIT_MAX_OUTPUT_BYTES = 128 * 1024 * 1024
READ_CHUNK = 65536


@dataclass
class ExecResult:
    """What one command did.

    `exit_code` is None when it is not known (the command was abandoned,
    or a remote process ended by signal). `timed_out` is True only when the
    clock says so: a command that itself exits 124 is not a timeout.
    `stop_confirmed` is None when no stop was attempted; after a stop it is
    True only if the process (group) was seen to be gone.
    `cancelled` is never True on a returned result: a cancel re-raises
    CancelledError, and the ProcessInfo handed to `on_start` carries the
    stop outcome instead.
    `leftover_stopped` is about processes the command left running in its
    OWN PROCESS GROUP after it ended (`cmd &`): they are stopped then.
    None: none were found (in Docker the container's processes all die
    with its main process, so none can be left). True: some were, and
    they are confirmed gone. False: some were, and they could not be
    confirmed gone. On a GPU box the session also holds what the login
    profile put in the background before the command started, and the
    two cannot be told apart (review round 19): so does `escaped`.
    `escaped` is about a process that LEFT the group (it started its own
    session: setsid, start_new_session, a daemon's double fork). Only the
    group is ever stopped, so such a process is not, and it may keep
    running after the call. True: when the command and its group were
    gone, one still held the command's output open; the call stopped
    waiting for that output (what it writes later is not captured). None:
    none was seen. One that also closed or redirected its output cannot
    be seen at all, so None never means "nothing escaped". Never set in
    Docker, where the container's end stops every process in it.
    `start_unseen` is set when Manifold saw no record that the command
    started (a GPU box: its start mark was still set when it ended, see
    SshExecutor.wrap). The sentence says so: whether the command ran is
    not known. A login profile that never handed control back looks like
    this (review round 12), and so does a command that wrote into its own
    start mark (round 14), so it is never "did not run". `exit_code` is
    then None: the status the shell ended with may be the profile's.
    `memory_full` is a sentence when the command was killed (137) and Linux
    did it for lack of memory, None otherwise. `kill -9` leaves the same code.
    """

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = False
    truncated: bool = False
    duration_ms: int = 0
    stdout_bytes: bytes = b""
    stderr_bytes: bytes = b""
    stop_confirmed: bool | None = None
    leftover_stopped: bool | None = None
    escaped: bool | None = None
    start_unseen: str | None = None
    memory_full: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.start_unseen is None


@dataclass
class ProcessInfo:
    """A running command, handed to `on_start` as soon as it exists.

    The runtime puts `event_fields()` into the tool_started event so a
    restart can find (and, if its start time still matches, kill) what was
    left running. The executor updates `stop_requested`/`stop_confirmed` on
    the same object when it stops the command, which is how a caller that
    caught CancelledError learns whether the stop was confirmed.
    """

    kind: str                       # local | docker | remote
    pid: int | None = None
    pgid: int | None = None         # also the session id (each command starts one)
    start_time: str | None = None   # `ps -o lstart=` text; None = unknown
    container_name: str | None = None
    pidfile: str | None = None      # remote: "$HOME/..." as the remote shell expands it
    stop_requested: bool = False
    # After an interrupt's stop: True only when no process of the command's
    # session is left AND nothing still holds its output; False when that
    # could not be confirmed; None while unknown.
    stop_confirmed: bool | None = None
    # True when, after the stop, a process outside the session (setsid, a
    # daemon) still held the command's output: it was NOT stopped and may
    # still be running. stop_confirmed is then False.
    escaped: bool | None = None
    # The command's own process had already exited, by itself, when the
    # interrupt's stop reached it: the stop only stopped what it left
    # running. `exit_code_before_stop` is the exit code it ended with
    # (negative: the signal that killed it), when known. Both stay unset
    # when that was not seen (never guessed). run_shell words an
    # interrupted call from them (tools/shell.py).
    ended_before_stop: bool = False
    exit_code_before_stop: int | None = None
    # Known never to have started. No executor sets it any more (round 14
    # removed the last setter): the `.refused` mark and the start mark can
    # both be written by a command that ran, so a stop that finds either
    # claims nothing. It stays False; run_shell still reads it. The one
    # GPU-box interrupt that IS reported as never started is the one that
    # came before the command got its nonce, and that is told by on_start
    # never having fired (no ProcessInfo at all), not by this field.
    never_started: bool = False

    def event_fields(self) -> dict:
        fields = {
            "pid": self.pid, "pgid": self.pgid, "start_time": self.start_time,
            "container_name": self.container_name, "pidfile": self.pidfile,
        }
        out = {key: value for key, value in fields.items() if value is not None}
        out["process_kind"] = self.kind
        return out


def _call_quietly(callback, *args) -> None:
    """Run an observer callback; its failure must not fail the command."""
    if callback is None:
        return
    try:
        callback(*args)
    except Exception:
        logger.exception("harness executor callback failed")


def _looks_like_timeout(exit_code: int | None, duration_ms: int,
                        timeout: float) -> bool:
    """`timeout` exits 124 (or 137 after -k); a command can exit 124 on its
    own, so the clock has to agree before we call it a timeout."""
    return exit_code in (124, 137) and duration_ms >= timeout * 1000 - 500


def _fmt_seconds(seconds: float) -> str:
    """A duration GNU timeout accepts, without exponent notation."""
    text = f"{max(float(seconds), 0.1):.3f}".rstrip("0").rstrip(".")
    return text or "1"


class _Capture:
    """Buffered output with a byte cap that keeps the head AND the tail.

    A failing build's useful lines are usually at the end, so a plain
    head cut would throw away the part the model needs.
    """

    def __init__(self, cap: int):
        self.cap = max(int(cap), 2)
        self.total = 0
        self.truncated = False
        self._head = bytearray()
        self._tail: collections.deque[bytes] = collections.deque()
        self._tail_size = 0

    def feed(self, chunk: bytes) -> None:
        self.total += len(chunk)
        if not self.truncated:
            self._head += chunk
            if len(self._head) <= self.cap:
                return
            half = self.cap // 2
            overflow = bytes(self._head[half:])
            del self._head[half:]
            self.truncated = True
            self._push_tail(overflow)
            return
        self._push_tail(chunk)

    def _push_tail(self, chunk: bytes) -> None:
        self._tail.append(chunk)
        self._tail_size += len(chunk)
        keep = self.cap - len(self._head)
        while self._tail and self._tail_size - len(self._tail[0]) >= keep:
            self._tail_size -= len(self._tail.popleft())

    def value(self) -> bytes:
        if not self.truncated:
            return bytes(self._head)
        tail = b"".join(self._tail)
        keep = self.cap - len(self._head)
        if len(tail) > keep:
            tail = tail[len(tail) - keep:]
        omitted = self.total - len(self._head) - len(tail)
        marker = f"\n[... {omitted} bytes omitted ...]\n".encode()
        return bytes(self._head) + marker + tail


class _LineSink:
    """Turns raw output chunks into whole lines for an on_output callback."""

    MAX_PENDING = 65536

    def __init__(self, callback: Callable[[str], None] | None):
        self._callback = callback
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending = ""

    def feed(self, chunk: bytes) -> None:
        if self._callback is None:
            return
        self._pending += self._decoder.decode(chunk)
        # One split per chunk (not one per line: that copies the rest of a
        # big chunk once for every line in it).
        whole, newline, rest = self._pending.rpartition("\n")
        if newline:
            for line in whole.split("\n"):
                _call_quietly(self._callback, line + "\n")
            self._pending = rest
        if len(self._pending) > self.MAX_PENDING:
            # One endless line (a progress bar): pass it on in pieces.
            _call_quietly(self._callback, self._pending)
            self._pending = ""

    def close(self) -> None:
        if self._callback is None:
            return
        self._pending += self._decoder.decode(b"", final=True)
        if self._pending:
            _call_quietly(self._callback, self._pending)
            self._pending = ""


async def _pump(stream, capture: _Capture, sink: _LineSink) -> None:
    """Read a stream to EOF. Works for asyncio StreamReaders (bytes) and
    SSH process streams (bytes, or str from the text-mode mocks)."""
    try:
        while True:
            chunk = await stream.read(READ_CHUNK)
            if not chunk:
                break
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8", "surrogateescape")
            capture.feed(chunk)
            sink.feed(chunk)
    finally:
        sink.close()


def _retrieve(future: asyncio.Future) -> None:
    """Done-callback that marks a background future's exception as seen,
    so abandoning it after a kill does not log a spurious error."""
    if not future.cancelled():
        future.exception()


def _split_z(data: bytes) -> list[str]:
    """NUL-separated records (git -z output) as str. Bytes that are not
    UTF-8 survive the round trip through surrogateescape."""
    if not data:
        return []
    parts = data.split(b"\0")
    if parts and parts[-1] == b"":
        parts.pop()
    return [p.decode("utf-8", "surrogateescape") for p in parts]


# -- executors (DESIGN 5.1 + 20.11) -------------------------------------------------


class Executor(ABC):
    """Runs a command somewhere. The seam the tests replace."""

    @abstractmethod
    async def run(self, argv_or_script: list[str] | str, *, cwd: str,
                  timeout: float, env: dict[str, str] | None = None,
                  stdin: bytes | None = None,
                  on_output: Callable[[str], None] | None = None,
                  on_start: Callable[[ProcessInfo], None] | None = None,
                  max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
                  ) -> ExecResult:
        """Run a shell script (str) or an argv (list, no shell).

        `env` is added on top of the scrubbed environment. `stdin` bytes
        are written then closed; None means no input at all. A cancel stops
        the command (killing it where the executor can) and re-raises
        CancelledError.

        `on_start` receives the command's ProcessInfo. An executor for a
        GPU box must call it BEFORE the command can begin to run
        (SshExecutor does: before it sends the nonce the wrapper waits
        for): run_shell reports an interrupted remote command that has no
        record as never started.
        """

    @abstractmethod
    async def read_bytes(self, path: str, max_bytes: int) -> tuple[bytes, int]:
        """(up to max_bytes of the file, its total size). `path` is already
        jail-checked by the adapter."""


def _pgid_of(pid: int) -> int:
    try:
        return os.getpgid(pid)
    except OSError:
        return pid


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _signal_group(pgid: int, sig: int) -> None:
    try:
        os.killpg(pgid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# -- stopping by session (review round 4, conf6) ------------------------------------
#
# Every command starts a new SESSION (start_new_session on the host, setsid
# on a GPU box), so its first process's id is both its process group id and
# its session id. A child can move to a process group of its own: GNU
# `timeout` does (setpgid(0, 0)), and so does every job of a `set -m`
# shell. It stays in the session, though, and only an explicit setsid can
# take it out. So stops signal, and confirm, the whole session: "stopped"
# means no process of the session is left. A process that started a session
# of its own (setsid, a daemon) is outside it, and is reported only when it
# still holds the command's output (ExecResult.escaped).


@functools.lru_cache(maxsize=1)
def _libproc_listallpids():
    """macOS's proc_listallpids(buffer, size), or None elsewhere."""
    try:
        import ctypes
        library = ctypes.CDLL("/usr/lib/libproc.dylib")
        function = library.proc_listallpids
    except (OSError, AttributeError):
        return None
    function.restype = ctypes.c_int
    function.argtypes = [ctypes.c_void_p, ctypes.c_int]
    return function


def _listed_pids() -> list[int] | None:
    """Every process id on this machine, or None when they cannot be listed:
    /proc on Linux, libproc on macOS (a tenth of a millisecond), else ps."""
    try:
        return [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        pass
    listall = _libproc_listallpids()
    if listall is not None:
        import ctypes
        count = listall(None, 0)
        if count > 0:
            buffer = (ctypes.c_int * (count + 256))()
            filled = listall(buffer, ctypes.sizeof(buffer))
            if filled > 0:
                return [buffer[i] for i in range(filled) if buffer[i] > 0]
    try:
        done = subprocess.run(["ps", "-A", "-o", "pid="], capture_output=True,
                              timeout=5.0, env={"PATH": DEFAULT_PATH}, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return [int(word) for word in done.stdout.split() if word.isdigit()]


def _is_zombie(pid: int) -> bool:
    """Linux keeps a dead, unreaped process's session; it runs nothing.
    (macOS getsid fails on a zombie, so it is never listed there.)"""
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            data = handle.read()
    except OSError:
        return False
    # "pid (comm) state ...": the name may hold spaces and parentheses.
    fields = data[data.rfind(b")") + 2:].split()
    return bool(fields) and fields[0] == b"Z"


def session_members(sid: int) -> set[int] | None:
    """The live processes of session `sid`; None when that cannot be told
    (the machine's processes could not be listed)."""
    pids = _listed_pids()
    if pids is None:
        return None
    found = set()
    for pid in pids:
        try:
            if os.getsid(pid) != sid:
                continue
        except OSError:             # gone, or a zombie on macOS
            continue
        if not _is_zombie(pid):
            found.add(pid)
    return found


def _session_alive(sid: int) -> bool:
    """True while the command's own group or any process of its session is
    still there, or when that cannot be told (never confirmed gone)."""
    if _group_alive(sid):
        return True
    members = session_members(sid)
    return members is None or bool(members)


def _signal_session(sid: int, sig: int) -> None:
    """Send `sig` to the command's group and to every process of its
    session, wherever their own process groups are."""
    _signal_group(sid, sig)
    for pid in session_members(sid) or ():
        try:
            os.kill(pid, sig)
        except (ProcessLookupError, PermissionError):
            pass


async def _within(waited: "asyncio.Future", seconds: float) -> None:
    """Wait up to `seconds` for the task or future `waited` to finish,
    leaving it running when the time runs out (TimeoutError) or when this
    wait is cancelled. Its own error, if it failed, is raised.

    Not asyncio.wait_for: on Python 3.11 that returns normally, and drops
    the CancelledError, when the caller is cancelled in the loop step just
    after `waited` finished. On a run's path that lost a user's interrupt:
    the run carried on (review round 25, confirmed[2] and [4]).
    asyncio.timeout does the waiting in the caller's own task, so a cancel
    always reaches it.

    Two things wait_for did are kept: `seconds` of 0 or less still returns
    at once when `waited` is already done, and a `waited` that finished in
    the very loop step the time ran out counts as finished, not timed out
    (asyncio.timeout raises TimeoutError only when nobody else cancelled
    this task, so returning then cannot hide a cancel)."""
    try:
        async with asyncio.timeout(seconds):
            await asyncio.shield(waited)
    except TimeoutError:
        if not waited.done():
            raise
        waited.result()             # its own TimeoutError, if that is what it was


async def _start_time_async(pid: int) -> str | None:
    """The process start time `ps` reports, used as a pid-reuse guard."""
    try:
        proc = await asyncio.create_subprocess_exec(
            "ps", "-o", "lstart=", "-p", str(pid),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            stdin=asyncio.subprocess.DEVNULL, env=scrubbed_env())
    except OSError:
        return None
    try:
        # asyncio.timeout, never asyncio.wait_for, on a run's path: see
        # _within.
        async with asyncio.timeout(3.0):
            out, _ = await proc.communicate()
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass                    # it exited just as the time ran out
        return None
    text = out.decode("utf-8", "replace").strip()
    return text or None


def read_process_start_time(pid: int) -> str | None:
    """Synchronous twin of the start-time probe, for restart recovery."""
    try:
        done = subprocess.run(["ps", "-o", "lstart=", "-p", str(int(pid))],
                              capture_output=True, timeout=3.0,
                              env=scrubbed_env(), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = done.stdout.decode("utf-8", "replace").strip()
    return text or None


def reap_leftover_group(*, pid: int, pgid: int, start_time: str | None,
                        read_start_time: Callable[[int], str | None] = read_process_start_time,
                        sleep: Callable[[float], None] = time.sleep,
                        kill_grace_seconds: float = 3.0) -> str:
    """Kill a local process group a crashed backend left running.

    For restart recovery (DESIGN 20.11). Returns one of:
      "not_running"   - the group is gone; nothing to do
      "unknown"       - no start time was recorded, so a reused pid cannot
                        be told apart from ours: nothing was killed
      "pid_reused"    - the pid now belongs to another process: nothing was killed
      "leader_gone"   - something still runs under the recorded id, but its
                        first process (the one whose start time was
                        recorded) is gone or could not be read, so nothing
                        shows it is ours: nothing was killed
      "killed"        - ours, and it is now gone
      "still_running" - ours, signalled, and still alive afterwards

    A signal is sent ONLY when the recorded process is still there with
    the recorded start time. After a restart the id may belong to someone
    else, and killing a stranger is worse than leaving ours. An earlier
    version also killed when the leader was gone, reasoning that an id is
    never handed out while its group or session exists. That only shows
    OUR session still has the id if it never ended; if it ended while the
    backend was down, the id is free again, and a stranger that took it
    and whose own leader then exited (a daemon's first fork, a shell
    pipeline) looks exactly the same (review round 5, conf8). The cost: a
    real leftover whose shell has exited (`server & sleep 5`, then the
    crash) is left running, and the result says so.

    The command's whole session is stopped (its id is `pgid`): a child
    that moved to a process group of its own is still part of it.
    """
    if not _session_alive(pgid):
        return "not_running"
    if start_time is None:
        return "unknown"
    current = read_start_time(pid)
    if current is None:
        return "leader_gone"
    if current != start_time:
        return "pid_reused"
    _signal_session(pgid, signal.SIGTERM)
    deadline = time.monotonic() + kill_grace_seconds
    while _session_alive(pgid) and time.monotonic() < deadline:
        sleep(0.1)
    if _session_alive(pgid):
        _signal_session(pgid, signal.SIGKILL)
        deadline = time.monotonic() + 2.0
        while _session_alive(pgid) and time.monotonic() < deadline:
            sleep(0.1)
    return "still_running" if _session_alive(pgid) else "killed"


def _read_regular_file(path: str, max_bytes: int) -> tuple[bytes, int]:
    """Read a regular file without following a final symlink and without
    blocking on a FIFO (O_NONBLOCK; the type is checked before reading)."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    return _read_open_file(fd, path, max_bytes)


def _read_open_file(fd: int, path: str, max_bytes: int) -> tuple[bytes, int]:
    """Read up to `max_bytes` from the open `fd`, which must be a regular
    file (`path` only names it in the error); closes `fd`."""
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise WorkspaceError(f"{display_name(path)} is not a regular file")
        chunks = []
        remaining = max(int(max_bytes), 0)
        while remaining > 0:
            chunk = os.read(fd, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), info.st_size
    finally:
        os.close(fd)


async def _feed_local_stdin(writer, data: bytes) -> None:
    try:
        if data:
            writer.write(data)
            await writer.drain()
    except (BrokenPipeError, ConnectionResetError):
        pass  # the command stopped reading; its exit code says the rest
    finally:
        try:
            writer.close()
        except Exception:
            pass


# How long a finished command's output may take to drain once its group is
# gone (see LocalExecutor._settle and SshExecutor's end line).
OUTPUT_SETTLE_SECONDS = 2.0
# After a GPU-box stop confirmed the session gone, how long the wrapper's
# end line may take to arrive (it then exits, closing the channel unless an
# escaped process holds it). Past this the channel cannot be watched.
STOP_END_LINE_SECONDS = 5.0

# Stops still running after the caller that started them was cancelled. Held
# here so the loop cannot drop them half way (it keeps only weak references).
_BACKGROUND_STOPS: set[asyncio.Future] = set()


def _stop_task(stop: Awaitable) -> asyncio.Future:
    """Run a stop (SIGTERM, grace, SIGKILL; `docker kill`; the remote kill)
    as a task of its own. Await it through asyncio.shield: a cancel of the
    caller then ends only the wait, never the stop. A stop cut off between
    SIGTERM and SIGKILL would leave a command that ignores SIGTERM running
    with nobody left to kill it."""
    task = asyncio.ensure_future(stop)
    _BACKGROUND_STOPS.add(task)
    task.add_done_callback(_BACKGROUND_STOPS.discard)
    return task


def _record_stop(stop: asyncio.Future, infos: Iterable[ProcessInfo]) -> None:
    """When the stop ends, put its outcome on each ProcessInfo, which is how
    a caller that was cancelled meanwhile still learns it."""
    infos = list(infos)

    def record(task: asyncio.Future) -> None:
        if not task.cancelled() and task.exception() is None:
            for info in infos:
                info.stop_confirmed = task.result()

    for info in infos:
        info.stop_requested = True
    stop.add_done_callback(record)


def _note_ended_by_itself(proc, info: ProcessInfo) -> None:
    """Call only while nothing of ours has signalled the command: a command
    whose own process has exited by then ended by itself, so its exit code
    is its own (negative: a signal from someone else), and an interrupt is
    not "stopped while running" (review round 5, cont1; round 6: also when
    the exit came between two of the polls that notice it)."""
    if proc.returncode is not None:
        info.ended_before_stop = True
        info.exit_code_before_stop = proc.returncode


class LocalExecutor(Executor):
    """A subprocess on this machine.

    Each command runs in its own session (start_new_session), so a timeout
    or a cancel can stop the whole session, including anything the command
    started that stayed in it, even in a process group of its own (GNU
    timeout, `set -m` jobs). The clock runs on the command itself (the
    session's leader), not on its output: when it exits, anything still
    left in its session is stopped (ExecResult.leftover_stopped), which
    closes the output pipes those processes held, and the output is then
    read to its end. A process that left the session and still holds the
    pipes is not waited for (ExecResult.escaped). stdin is /dev/null
    unless bytes are given.
    """

    def __init__(self, *, kill_grace_seconds: float = 3.0,
                 env_factory: Callable[[], dict[str, str]] = scrubbed_env,
                 bash: str = "/bin/bash"):
        self._kill_grace = kill_grace_seconds
        self._env_factory = env_factory
        self._bash = bash

    async def run(self, argv_or_script, *, cwd, timeout, env=None, stdin=None,
                  on_output=None, on_start=None,
                  max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES) -> ExecResult:
        if isinstance(argv_or_script, str):
            argv = [self._bash, "-c", argv_or_script]
        else:
            argv = [str(a) for a in argv_or_script]
        if not argv:
            raise ValueError("empty command")
        full_env = self._env_factory()
        if env:
            full_env.update(env)
        started = time.monotonic()
        # The process exists from the fork, a moment before this call
        # returns. So the call runs as a task of its own: a cancel in that
        # moment ends only our wait, and the command is then stopped like
        # any other (asyncio's own cleanup would kill only its first
        # process, and no one would learn it ever ran; review round 5).
        creating = asyncio.ensure_future(asyncio.create_subprocess_exec(
            *argv, cwd=cwd, env=full_env,
            stdin=(asyncio.subprocess.PIPE if stdin is not None
                   else asyncio.subprocess.DEVNULL),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            start_new_session=True))
        try:
            proc = await asyncio.shield(creating)
        except asyncio.CancelledError:
            # Creating a local process takes a few turns of the loop, so
            # wait for the stop: the caller then knows how it ended. A
            # second cancel ends only this wait; the stop carries on.
            await asyncio.shield(_stop_task(self._stop_late_start(creating, on_start)))
            raise
        info = ProcessInfo(kind="local", pid=proc.pid, pgid=_pgid_of(proc.pid))
        if on_start is not None:
            # Only when someone records it: `ps` costs a process per call,
            # and Manifold's own git plumbing has no use for it.
            try:
                info.start_time = await _start_time_async(proc.pid)
            except asyncio.CancelledError:
                # The command is already running, or a very short one has
                # already ended by itself. Hand it to the caller (so a
                # restart could still find it), then stop it before the
                # cancel goes on.
                _note_ended_by_itself(proc, info)
                _call_quietly(on_start, info)
                await self._stop(proc, info)
                raise
            _call_quietly(on_start, info)
        out, err = _Capture(max_output_bytes), _Capture(max_output_bytes)
        parts = [
            asyncio.create_task(_pump(proc.stdout, out, _LineSink(on_output))),
            asyncio.create_task(_pump(proc.stderr, err, _LineSink(on_output))),
        ]
        if stdin is not None:
            parts.append(asyncio.create_task(_feed_local_stdin(proc.stdin, stdin)))
        readers = asyncio.gather(*parts)
        readers.add_done_callback(_retrieve)
        leader = asyncio.ensure_future(proc.wait())
        leader.add_done_callback(_retrieve)

        timed_out = False
        stop_confirmed = None
        leftover_stopped = None
        held_open = False
        try:
            # The clock is on the command itself, never on its output: a
            # plain `cmd &` hands the pipes to the background job, which
            # keeps them open long after the command has exited.
            await self._until_leader_exits(proc, leader, readers, timeout)
        except asyncio.TimeoutError:
            timed_out = True
            try:
                # Not recorded on `info`, which holds what an INTERRUPT's
                # stop found (see the clean-up below).
                stop = _stop_task(self._stop_session(proc, info.pgid))
                stop_confirmed = await asyncio.shield(stop)
                try:
                    held_open = not await self._settle(readers, parts)
                except Exception:
                    pass   # it timed out anyway; what the readers got is kept
            except asyncio.CancelledError:
                # Interrupted during the timeout's stop or settle. The
                # timeout's stop signalled the command, so it did not end
                # by itself: no exit code is kept. The interrupt's stop
                # watches the output as everywhere else (review round 6:
                # a cut settle left a "confirmed" stop that had not looked).
                await self._stop_for_interrupt(proc, info, readers, parts)
                raise
        except asyncio.CancelledError:
            # Nothing of ours has signalled the command yet.
            _note_ended_by_itself(proc, info)
            await self._stop_for_interrupt(proc, info, readers, parts)
            raise
        except Exception:
            # A reader or the stdin feeder failed: never leave the command
            # running behind an error.
            try:
                await self._stop(proc, info)
            finally:
                self._drop(proc, parts)
            raise
        else:
            try:
                if _session_alive(info.pgid):
                    # The command ended, but something it started is still
                    # running in its session (`cmd &`, a `set -m` job). No
                    # timeout or interrupt would ever reach it again, so it
                    # is stopped now, the way a timeout stops; that also
                    # closes the pipes it held. Not recorded on `info`,
                    # which holds what an INTERRUPT's stop found: one that
                    # lands now makes its own (below), and a second writer
                    # could overwrite its answer.
                    leftover = _stop_task(self._stop_session(proc, info.pgid))
                    leftover_stopped = await asyncio.shield(leftover)
                # Then read what is left of the output. With nothing of
                # the session left, only a process that escaped it can
                # still hold the pipes; it is not waited for.
                held_open = not await self._settle(readers, parts)
            except asyncio.CancelledError:
                # Interrupted during the clean-up after the command's own
                # exit. The interrupt's stop is the same as anywhere else:
                # it also watches the output, so a detached process still
                # holding it is reported (escaped), never "everything was
                # stopped" (review round 6: a cut settle used to leave the
                # leftover stop's "confirmed" standing). The command's own
                # process had exited by itself before this clean-up began,
                # so its exit code is its own (review round 5, cont1).
                _note_ended_by_itself(proc, info)
                await self._stop_for_interrupt(proc, info, readers, parts)
                raise
        duration_ms = int((time.monotonic() - started) * 1000)
        if held_open:
            self._drop(proc, parts)
        stdout_bytes, stderr_bytes = out.value(), err.value()
        # "Escaped" only when the session is confirmed gone: then whatever
        # still holds the pipes is outside it. A session that could not be
        # confirmed gone is already reported (stop_confirmed /
        # leftover_stopped False) and may be what holds them.
        group_gone = (stop_confirmed is not False and leftover_stopped is not False
                      and not _session_alive(info.pgid))
        return ExecResult(
            exit_code=proc.returncode,
            stdout=stdout_bytes.decode("utf-8", "replace"),
            stderr=stderr_bytes.decode("utf-8", "replace"),
            timed_out=timed_out,
            truncated=out.truncated or err.truncated,
            duration_ms=duration_ms,
            stdout_bytes=stdout_bytes,
            stderr_bytes=stderr_bytes,
            stop_confirmed=stop_confirmed,
            leftover_stopped=leftover_stopped,
            escaped=True if (held_open and group_gone) else None,
        )

    @staticmethod
    async def _until_leader_exits(proc, leader, readers, timeout: float) -> None:
        """Wait (at most `timeout`) for the command's own process to exit.

        `leader` is proc.wait(), which in older Pythons only finishes once
        the process has exited AND its pipes are closed. That is the usual
        case and costs no delay. A background job can hold the pipes open
        long after the exit, so `proc.returncode` (set at the exit itself) is
        also checked, at intervals that grow to half a second. A reader or
        the stdin feeder that fails first raises its error; the clock
        running out raises TimeoutError."""
        deadline = time.monotonic() + timeout
        pause = 0.01
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            done, _ = await asyncio.wait({leader, readers},
                                         timeout=min(pause, remaining),
                                         return_when=asyncio.FIRST_COMPLETED)
            if leader in done or proc.returncode is not None:
                return
            if readers in done:
                readers.result()        # raises the reader's error, if any
                # Both pipes reached EOF while the process runs on (it
                # closed them itself): its exit now ends the wait at once.
                await _within(leader, max(deadline - time.monotonic(), 0))
                return
            pause = min(pause * 2, 0.5)

    async def _stop_for_interrupt(self, proc, info: ProcessInfo, readers,
                                  parts) -> None:
        """An interrupt's stop: the session, then the output (see
        _stop_then_settle), recorded on `info` and run as a task of its own
        (a second cancel ends only the wait). Every interrupt of a running
        command ends here, so what `info` says is always what this stop
        saw. A caller that knows nothing of ours has signalled the command
        yet calls _note_ended_by_itself first."""
        stop = _stop_task(self._stop_then_settle(proc, info, readers, parts))
        _record_stop(stop, [info])
        try:
            await asyncio.shield(stop)
        finally:
            self._drop(proc, parts)

    async def _stop_late_start(self, creating: asyncio.Future, on_start) -> None:
        """The caller was cancelled while its process was being created.
        Once it exists: hand its record to the caller (so the result, or a
        restart, can name it), then stop its session. A process that never
        came to exist needs nothing."""
        try:
            proc = await creating
        except Exception:
            return
        info = ProcessInfo(kind="local", pid=proc.pid, pgid=_pgid_of(proc.pid))
        info.stop_requested = True
        _note_ended_by_itself(proc, info)
        _call_quietly(on_start, info)
        info.stop_confirmed = await self._stop_session(proc, info.pgid)
        self._drop(proc, [])

    async def _stop(self, proc, info: ProcessInfo) -> bool:
        """Stop the command's session (see _stop_task: a cancel cannot cut
        it off) and record the outcome on `info`."""
        stop = _stop_task(self._stop_session(proc, info.pgid))
        _record_stop(stop, [info])
        confirmed = await asyncio.shield(stop)
        info.stop_confirmed = confirmed
        return confirmed

    async def _stop_then_settle(self, proc, info: ProcessInfo, readers,
                                parts) -> bool | None:
        """An interrupt's stop: the session, then the output. True only when
        every process of the session is gone AND the output reached its
        end. False when the session could not be confirmed gone, or when a
        process outside it still holds the output (`info.escaped`): that
        process was not stopped and may still be running. None when a
        second cancel cut the wait for the output short (unknown)."""
        if not await self._stop_session(proc, info.pgid):
            return False
        try:
            settled = await self._settle(readers, parts)
        except asyncio.CancelledError:
            return None
        if not settled:
            info.escaped = True
            return False
        return True

    async def _stop_session(self, proc, sid: int) -> bool:
        """SIGTERM the session (see _signal_session), SIGKILL after the
        grace period; True only if no process of it was then seen.

        A session already gone (its first process exited and reaped, and
        no process of it left) is not signalled: its id may by now belong
        to an unrelated process."""
        if proc.returncode is not None and not _session_alive(sid):
            return True
        _signal_session(sid, signal.SIGTERM)
        if await self._wait_gone(proc, sid, self._kill_grace):
            return True
        _signal_session(sid, signal.SIGKILL)
        return await self._wait_gone(proc, sid, 2.0)

    @staticmethod
    async def _wait_gone(proc, sid: int, seconds: float) -> bool:
        deadline = time.monotonic() + seconds
        while True:
            if proc.returncode is not None and not _session_alive(sid):
                return True
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.05)

    @staticmethod
    async def _settle(readers, parts) -> bool:
        """Once the command and its group are gone, give the readers a
        moment to read what is left in the pipes (a few KB at most: a
        writer blocks on a full pipe, so it cannot get far ahead). A
        process that escaped the group can hold a pipe open forever, so
        the wait is bounded. True when the readers reached EOF in time;
        False when they were abandoned (the pipes are still held)."""
        try:
            await _within(readers, OUTPUT_SETTLE_SECONDS)
        except asyncio.TimeoutError:
            for task in parts:
                task.cancel()
            return False
        return True

    @staticmethod
    def _drop(proc, parts) -> None:
        """Abandon the readers. Once the command has exited, also close our
        end of its pipes now, rather than whenever the garbage collector
        gets to them (possibly after the event loop is gone); a process
        still writing to them then gets EPIPE. While it may still run, the
        transport is left alone: closing it would kill the command
        outright, cutting short a stop still under way."""
        for task in parts:
            task.cancel()
        transport = getattr(proc, "_transport", None)
        if transport is not None and proc.returncode is not None:
            transport.close()

    async def read_bytes(self, path: str, max_bytes: int) -> tuple[bytes, int]:
        return await asyncio.to_thread(_read_regular_file, path, max_bytes)


# -- Docker -----------------------------------------------------------------------------

DOCKER_CLIENT_GRACE_SECONDS = 15.0


@dataclass(frozen=True)
class DockerProbe:
    usable: bool
    path: str | None      # the docker binary, when found
    reason: str | None    # why it is not usable; None when it is


async def _probe_exit_code(argv: list[str], timeout: float) -> int | None:
    result = await LocalExecutor().run(argv, cwd="/", timeout=timeout,
                                       max_output_bytes=65536)
    return None if result.timed_out else result.exit_code


async def docker_usable(*, which: Callable[[str], str | None] | None = None,
                        run: Callable[[list[str], float], Awaitable[int | None]] | None = None,
                        timeout: float = 5.0) -> DockerProbe:
    """Is Docker installed AND answering? (`docker info` exits 0 in time.)

    Both seams are injectable so tests never touch a real Docker.
    """
    find = which or which_with_fallback
    path = find("docker")
    if not path:
        return DockerProbe(False, None, "docker is not installed")
    runner = run or _probe_exit_code
    try:
        code = await runner([path, "info"], timeout)
    except Exception as exc:
        return DockerProbe(False, path, f"docker info could not run: {exc}")
    if code is None:
        return DockerProbe(False, path,
                           f"docker info did not answer within {timeout:g}s")
    if code != 0:
        return DockerProbe(False, path, f"docker info exited {code} "
                                        f"(is the Docker daemon running?)")
    return DockerProbe(True, path, None)


def sandbox_problem(wanted: str, local_sandbox: str,
                    probe: DockerProbe | None) -> str | None:
    """Why a new local session may not run its commands in `wanted`
    ("docker" or "host") here, or None when it may. config.yaml's
    harness.local_sandbox is the limit, a person's choice moves within it:
    "docker" there allows no host session, "host" no Docker one."""
    if wanted == "host":
        if local_sandbox == "docker":
            return ("config.yaml allows local sessions only in Docker "
                    "(harness.local_sandbox: docker)")
        return None
    if local_sandbox == "host":
        return ("config.yaml turns Docker off for local sessions "
                "(harness.local_sandbox: host)")
    if probe is None or not probe.usable:
        return probe.reason if probe is not None else "it was not checked"
    return None


def choose_local_sandbox(local_sandbox: str, probe: DockerProbe | None,
                         wanted: str = "auto") -> str:
    """Where a new local session runs its commands: "docker" or "host".

    `wanted` is what the person starting the session picked (Phase 129);
    it is refused, never swapped for the other one, when it cannot be had.
    "auto" is owner decision 1: Docker when it is usable, else the host
    (where every command that is not plainly read-only asks first).

    config.yaml's "docker" demands a container and refuses without one;
    "host" forces the host even when Docker is there.
    """
    if wanted != "auto":
        problem = sandbox_problem(wanted, local_sandbox, probe)
        if problem is None:
            return wanted
        if wanted == "docker" and local_sandbox != "host":
            problem = (f"Docker is not usable: {problem}. Start Docker, or start the "
                       f"session with commands running directly on this computer")
        raise RootRefused(409, f"{problem}.")
    if local_sandbox == "host":
        return "host"
    usable = probe is not None and probe.usable
    if local_sandbox == "docker" and not usable:
        reason = probe.reason if probe is not None else "it was not checked"
        raise RootRefused(409, f"harness.local_sandbox is 'docker' but Docker "
                               f"is not usable: {reason}. Start Docker, or set "
                               f"harness.local_sandbox to 'auto' or 'host'.")
    return "docker" if usable else "host"


# A shell's own line for a program it could not find, as a whole stderr
# line. bash: `<name>: command not found`, usually after a prefix that
# ends in ": " (`bash: line 1: `, `/bin/bash: `, `./t.sh: line 3: `);
# dash and busybox, /bin/sh in Debian and Alpine images: `<prefix>: <line>:
# <name>: not found`, with "line" and "exec" around the number or not; and
# `env`, for a script whose first line names a program the image lacks
# (node_modules/.bin/eslint without node). A name holds no space or colon.
_NOT_FOUND = re.compile(
    r"^(?:[^\n]*: )?([^\s:]+): command not found$"
    r"|^[^\n]*: (?:exec: )?(?:line )?\d+: (?:exec: )?([^\s:]+): not found$"
    r"|^(?:/usr/bin/)?env: ['\u2018]?([^\s:'\u2019]+)['\u2019]?: No such file or directory$",
    re.M)
# Docker's own line when the image lacks the very first program it is told
# to start, which is always `timeout` (DockerExecutor.container_argv).
_DOCKER_NOT_FOUND = re.compile(r'exec: "([^"\s]+)": executable file not found')
# What an image must have before Manifold can run anything in it.
SANDBOX_NEEDS = ("timeout", "sh", "bash")


def docker_missing_command_text(image: str, stderr: str) -> str | None:
    """The sentence for an exit 127 inside the sandbox (DESIGN 20.2) when
    the image lacks a program, or None.

    Said only when the shell's own "not found" line names the program
    (the last such line: the one nearest the exit). Exit 127 alone is not
    enough: a program that ran can exit 127 itself, and the first word of
    the command is often not the program that was missing (a script, `npm
    test`). Review round 14: such commands were told the first word was
    missing, and their output was dropped. The caller puts this in front
    of the usual result, never in its place.

    It is written for the model, which cannot change the image: it says
    what the model can do, and what to ask the user for (Phase 129)."""
    found = _NOT_FOUND.findall(stderr or "")
    if found:
        name = next(part for part in found[-1] if part)
    else:
        by_docker = _DOCKER_NOT_FOUND.search(stderr or "")
        if by_docker is None:
            return None
        name = by_docker.group(1)
    start = f"Error: '{display_name(name)}' is not available in sandbox image {image}"
    if name in SANDBOX_NEEDS:
        return (f"{start}, and Manifold needs it to run any command there. Ask the "
                f"user to start a new session with an image that has "
                f"{', '.join(SANDBOX_NEEDS[:-1])} and {SANDBOX_NEEDS[-1]}, or with "
                f"commands running directly on this computer.")
    return (f"{start}, and nothing can be downloaded there (no network). Work with "
            f"what the image has, or ask the user to start a new session with another "
            f"image, or with commands running directly on this computer.")


# Bounds on the walk that finds every git directory under a docker root
# (git_dirs_to_protect). Past them the command is refused, never run with
# a git directory left writable.
GIT_DIR_SCAN_MAX_DIRS = 300_000
GIT_DIR_SCAN_SECONDS = 20.0


def _unmountable(path: str) -> bool:
    """`--mount` is a comma-separated list: a comma (or a control
    character) in a path would end the field early."""
    return any(ch in path for ch in (",", "\n", "\r", "\0"))


def _git_dir_targets(entry_path: str) -> list[str]:
    """The real git directories a `.git` entry stands for: the directory
    itself (through a symlink too), or the `gitdir:` a gitfile names; plus
    the common dir (`commondir`) a worktree's git dir points at, which
    holds the hooks and config that worktree's git runs. Both files are
    read exactly as git reads them (gitfile_target, commondir_target).

    Always the strict reading: an empty answer means the entry leads to no
    directory, never that it could not be looked at (_CouldNotLook)."""
    found: list[str] = []
    target = where_git_entry_leads(entry_path, strict=True)
    if target is not None:
        found.append(target)
        common = commondir_target(target, strict=True)
        if common is not None:
            found.append(common)
    return found


def _cannot_look_inside(path: str, why: str) -> WorkspaceUnavailable:
    """The docker mount scan's refusal for anything it could not look at."""
    return WorkspaceUnavailable(
        f"the docker sandbox cannot look inside {display_name(path)} "
        f"({why}), so it cannot keep any git directory there read-only; "
        f"nothing was run")


def git_dirs_to_protect(root: str) -> list[str]:
    """The git directories under `root` the docker sandbox mounts read-only
    (see git_metadata_to_protect)."""
    return git_metadata_to_protect(root)[0]


def git_metadata_to_protect(root: str) -> tuple[list[str], list[str]]:
    """(git directories, gitfiles) inside `root`, as real paths, for the
    docker sandbox to mount read-only.

    Git directories: each `.git` directory at any depth (nested
    repositories, vendored clones), the in-root target of every gitfile
    (`--separate-git-dir`, the `.bare` layout) and its common dir, and any
    folder shaped like a git dir (the shared rule, GIT_DIR_RULES_SOURCE).
    Gitfiles: every `.git` that is a FILE (a worktree, a submodule, a
    separate git dir): protecting only its target is not enough, because
    container code could rewrite the gitfile itself to point at a git dir
    it built (review round 4, conf5). A bind mount of the file keeps it in
    place (writing fails with EROFS, unlinking or renaming it with EBUSY).
    Git dirs outside the root are not listed: the container cannot see them.

    Refused with WorkspaceUnavailable (nothing is run), never run with
    something left writable: a root that is itself, or lies inside, a git
    directory (git_dir_at_or_above), a `.git` that is a SYMLINK (a bind
    mount follows it, so the link itself stays replaceable), a walk too big
    to finish, or anything the scan could not look at ("cannot look
    inside"): a folder that cannot be listed, a folder whose entries
    cannot be looked up, a `.git` entry (or the gitfile or commondir behind
    it) that cannot be read. "Could not look" is never "nothing there"
    (review rounds 25 and 26).

    Skipped, on purpose:
    - a folder owned by ANOTHER user that this user may not list: the
      container runs as this user with no capabilities, so it cannot read
      or write there either;
    - a folder, or a `.git` FILE, that is gone by the time it is looked at;
    - a `.git` file that is not a gitfile naming a directory that exists
      (an empty file, a FIFO, `gitdir:` to a missing folder): it leads
      nowhere, for git too. The file itself is still mounted read-only
      when it is a regular file;
    - symlinked directories, which are not followed (their targets inside
      the root are reached by their own path), and git directories outside
      the root, which the container cannot see."""
    root = os.path.realpath(root)
    uid = os.getuid()
    has_shape = _LOCAL_GIT_RULES["has_git_dir_shape"]
    markers = _LOCAL_GIT_RULES["GIT_DIR_MARKERS"]
    is_git_name = _LOCAL_GIT_RULES["is_git_dir_name"]
    root_git = _LOCAL_GIT_RULES["git_dir_at_or_above"](root)
    if root_git is not None:
        # The root is mounted read-write, and a read-only mount on top of
        # the whole root would leave nothing to work in (review round 5,
        # conf5: a bare repository opened as the root kept its config and
        # hooks writable to unasked build and test code).
        raise WorkspaceUnavailable(
            f"the docker sandbox cannot run in {display_name(root)}: it is, or lies "
            f"inside, a git directory ({display_name(root_git)}), whose config and "
            f"hooks it could not keep "
            f"read-only; nothing was run")
    found: list[str] = []
    gitfiles: list[str] = []
    deadline = time.monotonic() + GIT_DIR_SCAN_SECONDS
    stack = [root]
    visited = 0
    while stack:
        current = stack.pop()
        visited += 1
        if visited > GIT_DIR_SCAN_MAX_DIRS or time.monotonic() > deadline:
            raise WorkspaceUnavailable(
                f"the docker sandbox could not check every folder under "
                f"{display_name(root)} for "
                f"git directories (more than {GIT_DIR_SCAN_MAX_DIRS} folders, or "
                f"over {GIT_DIR_SCAN_SECONDS:g}s), so it cannot keep them read-only; "
                f"nothing was run")
        try:
            with os.scandir(current) as listing:
                entries = list(listing)
        except PermissionError:
            # The container runs as this uid with no capabilities: a folder
            # it cannot read is closed to it too, unless it is ours (then
            # it can chmod it open and write a git dir inside).
            try:
                ours = os.lstat(current).st_uid == uid
            except OSError:
                ours = True
            if ours:
                raise _cannot_look_inside(current, "permission denied") from None
            continue
        except OSError as exc:
            if exc.errno in _NOT_THERE:
                continue                 # gone meanwhile: nothing to protect
            # Any other failure is "could not look", never "nothing there"
            # (review round 25, the class of confirmed[1]): a folder whose
            # absolute path is too long to list here is still reached, and
            # written, from inside the container by a relative path.
            raise _cannot_look_inside(
                current, exc.strerror or "the lookup failed") from None
        shaped = has_shape(current)
        if not shaped:
            # "Not shaped like a git dir" is believed only when the lookup
            # of every marker answered: the shared rule reads a marker it
            # could not look up as absent (a folder that can be listed but
            # whose entries cannot be named: a path within a few characters
            # of PATH_MAX, or a folder with no search permission).
            for marker in markers:
                try:
                    os.lstat(os.path.join(current, marker))
                except OSError as exc:
                    if exc.errno not in _NOT_THERE:
                        raise _cannot_look_inside(
                            current, exc.strerror or "the lookup failed") from None
        if current != root and shaped:
            found.append(current)
            continue
        for entry in entries:
            if is_git_name(entry.name):
                try:
                    is_link = entry.is_symlink()
                    is_file = entry.is_file(follow_symlinks=False)
                    is_dir = entry.is_dir(follow_symlinks=False)
                    targets = [] if is_link else _git_dir_targets(entry.path)
                except _CouldNotLook as exc:
                    raise _cannot_look_inside(entry.path, str(exc)) from None
                except OSError as exc:
                    if exc.errno in _NOT_THERE:
                        continue         # gone meanwhile
                    raise _cannot_look_inside(
                        entry.path, exc.strerror or "the lookup failed") from None
                if is_link:
                    raise WorkspaceUnavailable(
                        f"the docker sandbox cannot keep {display_name(entry.path)} in "
                        f"place: it is a "
                        f"symlink, which a read-only mount cannot pin (container code "
                        f"could point it at a git dir of its own, which git, the user's "
                        f"own included, would then use); nothing was run")
                if is_dir and not targets:
                    # A `.git` the listing called a directory always stands
                    # for a git directory. One that then leads nowhere was
                    # removed or replaced meanwhile: what is there now is
                    # not known, and is not guessed.
                    raise _cannot_look_inside(
                        entry.path, "it was listed as a directory, and looking "
                                    "it up then found none")
                if is_file:
                    gitfiles.append(entry.path)
                found.extend(targets)
                continue                 # never walk into a git dir
            try:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry.path)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                    continue             # gone meanwhile
                raise WorkspaceUnavailable(
                    f"the docker sandbox cannot tell what {display_name(entry.path)} "
                    f"is ({exc.strerror or 'the lookup failed'}), so it cannot keep "
                    f"any git directory there read-only; nothing was run") from None
    inside = sorted({d for d in found if is_within(d, root) and d != root})
    # A git dir inside another one is covered by the outer mount.
    dirs = [d for d in inside
            if not any(other != d and is_within(d, other) for other in inside)]
    files = sorted(f for f in gitfiles if not any(is_within(f, d) for d in dirs))
    return dirs, files


def docker_sandbox_git(root: str) -> str | None:
    """What git inside the docker sandbox can do with the root's own
    repository, for the system prompt: "read_only" when the root's `.git`
    (a directory, or a gitfile, which is itself mounted read-only) leads to
    a git dir inside the root, which is mounted read-only; "unavailable"
    when it leads outside the root (a worktree, a separate git dir
    elsewhere), which the container cannot see; None when the root has no
    `.git`, or when it is a symlink or could not be looked at (the sandbox
    then refuses every command, which says why)."""
    root = os.path.realpath(root)
    entry = os.path.join(root, ".git")
    if not os.path.lexists(entry) or os.path.islink(entry):
        return None
    try:
        targets = _git_dir_targets(entry)
    except _CouldNotLook:
        return None                      # not "leads outside the root"
    if targets and all(is_within(t, root) for t in targets):
        return "read_only"
    return "unavailable"


# `timeout -k` inside the container: seconds from the TERM at the time
# limit to the KILL.
SANDBOX_KILL_AFTER_SECONDS = 5

# How often a docker run waiting for another sandbox container on an
# overlapping root looks again (_SandboxRoots).
SANDBOX_WAIT_POLL_SECONDS = 0.05

# docker run's exit code for a failure of its own (the daemon, the attach),
# as opposed to the container's exit code: its container may still run.
DOCKER_RUN_FAILED_EXIT = 125

# How long one download of the sandbox image may take. It has a limit of
# its own, because it is not the command: images can be several GB.
IMAGE_PULL_TIMEOUT_SECONDS = 1800.0


# `docker kill` on a container that was made but is not running any more. The
# container's id is part of the match: "Docker Desktop is not running" says
# nothing about the container.
_CONTAINER_NOT_RUNNING = re.compile(r"container [0-9a-z_.-]+ is not running")


def _file_has_content(path: str) -> bool:
    try:
        return os.path.getsize(path) > 0
    except OSError:
        return False


def _docker_says(result: ExecResult) -> str:
    """The docker CLI's reason for a failure, on one line. Its last
    "Run 'docker run --help'" hint and blank lines are left out."""
    lines = [line.strip() for line in (result.stderr or "").splitlines()]
    lines = [line for line in lines
             if line and not line.startswith(("Run 'docker", "See 'docker"))]
    said = lines[-1] if lines else f"docker exited {result.exit_code}"
    said = said.removeprefix("docker: ").rstrip(".")
    return display_name(said[:400])


class _HeldRoot:
    """A root whose sandbox container may be alive: until `until` on the
    monotonic clock (infinity while its run is in progress)."""

    __slots__ = ("root", "until")

    def __init__(self, root: str):
        self.root = root
        self.until = float("inf")


class _SandboxRoots:
    """At most one sandbox container alive at a time per workspace: a root,
    and every root at or inside it or around it (the same rule as
    runtime.workspaces_overlap).

    Why (review round 22, confirmed[1]): docker is handed every path BY
    NAME (`--mount src=<path>`) and follows a symlink in a bind source when
    it mounts it. Container code can replace any folder in a root it can
    write with a symlink. So a container of another session on that root,
    alive between one run's walk (git_metadata_to_protect) and docker's
    mount, could make docker mount a host folder outside the workspace.
    Checking again after the walk only moves that race: docker resolves the
    name later still, and cannot be given an open folder instead of a name.
    So a run waits, BEFORE its walk, until no container that could write
    its root is alive, and holds the root until its own container is known
    to be gone. Nothing that can swap a folder then runs between the walk
    and the mount.

    The cost: sandbox commands on one workspace run one at a time, across
    sessions and within one (parallel read-only calls queue). Only this
    backend's containers are known here."""

    def __init__(self):
        self._held: list[_HeldRoot] = []

    def _busy(self, root: str) -> bool:
        now = time.monotonic()
        self._held = [held for held in self._held if held.until > now]
        here = Path(root)
        return any(same_or_inside(here, Path(held.root))
                   or same_or_inside(Path(held.root), here)
                   for held in self._held)

    async def enter(self, root: str) -> _HeldRoot:
        """Wait until no container on an overlapping root may be alive, then
        hold `root`. Cancelling the wait holds nothing."""
        while self._busy(root):
            await asyncio.sleep(SANDBOX_WAIT_POLL_SECONDS)
        # No await since the check: no other run got in between.
        held = _HeldRoot(root)
        self._held.append(held)
        return held

    def leave(self, held: _HeldRoot, keep_seconds: float) -> None:
        """Give the root back now, or after `keep_seconds` (a container that
        may still be running holds it until it must have ended)."""
        if keep_seconds > 0:
            held.until = time.monotonic() + keep_seconds
        else:
            self._held = [other for other in self._held if other is not held]


_SANDBOX_ROOTS = _SandboxRoots()


class DockerExecutor(Executor):
    """run_shell / verify_workspace inside a container that sees only the root.

    `--network none`, every capability dropped, no new privileges, a pids
    and memory cap, and the root mounted at the same path so paths in the
    output mean the same thing on the host. EVERY git directory under the
    root (`<root>/.git`, nested repositories, a gitfile's in-root target,
    bare repositories) and EVERY gitfile (`.git` as a file: a worktree, a
    submodule) is mounted READ-ONLY on top, found afresh before each run
    (git_metadata_to_protect); a `.git` symlink refuses the run. A writable
    git dir, or a gitfile container code could point elsewhere, lets it
    plant a filter, hook or core.fsmonitor that the user's own next git
    command there would run outside the sandbox. (Manifold's own git is
    pinned to the repository it found first, so it follows neither.)
    Container code can still create a NEW `.git` in a writable folder:
    a read-write mount cannot forbid a name (an owner decision).

    The command also runs under `timeout` INSIDE the container, so a
    crashed backend cannot leave a container running forever. `timeout` is
    given as the entrypoint, so an image's own ENTRYPOINT is never used: an
    image built to start an app would otherwise start that app instead.

    A missing image is downloaded before the first command, outside its
    time limit and its output (_prepare_image); `docker run` itself never
    downloads one.

    Manifold's own git and file I/O never run here; they stay on the host
    (the adapter uses its host executor for them).
    """

    def __init__(self, image: str, root: str, *, docker: str = "docker",
                 host: LocalExecutor | None = None, uid: int | None = None,
                 gid: int | None = None, memory: str = "4g",
                 pids_limit: int = 512, root_pin: RootPin | None = None):
        self.image = image
        # Kept exactly as given: the validated real path the session stores.
        # Resolving it again here kept a symlink's target if the root was
        # one at that moment (review round 23, confirmed[2]).
        self.root = str(root)
        # A fork is given its parent's pin, so both check the same folder.
        self.root_pin = _own_pin(root_pin, self.root)
        self._docker = docker
        self._host = host or LocalExecutor()
        self._uid = os.getuid() if uid is None else uid
        self._gid = os.getgid() if gid is None else gid
        self._memory = memory
        self._pids_limit = pids_limit
        self._image_ready = False      # docker was seen to have the image

    def container_argv(self, script: str, *, cwd: str, timeout: float,
                       name: str, env: dict[str, str] | None = None,
                       cidfile: str | None = None) -> list[str]:
        """The exact `docker run` argv. Not pure: it walks the root for the
        git directories to mount read-only (git_dirs_to_protect), so run()
        calls it in a worker thread, while it holds the root
        (_SandboxRoots): every path here is handed to docker by name."""
        # The root is mounted by name too, read-write. Refuse when its name
        # no longer leads to the folder this session was opened on (its
        # pinned identity): gone, a folder on its path replaced by a
        # symlink, or another folder renamed into its place (container code
        # of a session on an enclosing root can do that between runs;
        # review rounds 22 and 23). Sound here: run() holds the root, so no
        # container that could change it is alive until the mount.
        problem = self.root_pin.problem()
        if problem is not None:
            raise WorkspaceUnavailable(
                f"the docker sandbox cannot mount {display_name(self.root)}: "
                f"{problem}; nothing was run")
        protect, gitfiles = git_metadata_to_protect(self.root)
        for path in (self.root, cwd, *protect, *gitfiles):
            if _unmountable(path):
                raise WorkspaceUnavailable(
                    f"the docker sandbox cannot mount {path!r} (a comma or "
                    f"control character in the path breaks --mount); nothing "
                    f"was run")
        argv = [
            self._docker, "run", "--rm", "-i", "--name", name,
            "--pull", "never",
            "--network", "none",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--pids-limit", str(self._pids_limit),
            "--memory", self._memory,
            "--mount", f"type=bind,src={self.root},dst={self.root}",
        ]
        for path in (*protect, *gitfiles):      # a file can be bind-mounted too
            argv += ["--mount", f"type=bind,src={path},dst={path},readonly"]
        argv += ["-w", cwd, "--user", f"{self._uid}:{self._gid}",
                 "-e", "HOME=/tmp"]
        for key, value in {**COMMAND_ENV, **SANDBOX_GIT_CONFIG_ENV,
                           **(env or {})}.items():
            if not _ENV_NAME.fullmatch(key):
                raise ValueError(f"not an environment variable name: {key!r}")
            argv += ["-e", f"{key}={value}"]
        if cidfile is not None:
            argv += ["--cidfile", cidfile]
        # `sh -c` records the image's PATH (its ENV PATH) before the login
        # bash runs the image's profile, which may replace it (review round
        # 21); without_injection puts it back. Sanitize PATH before `exec`
        # too so the image's /etc/profile (which runs before without_injection
        # on Linux) can never execute a planted binary in cwd. `sh`, not bash:
        # a non-interactive bash would source the image's BASH_ENV here and
        # then again in the login bash. `exec` keeps one process under timeout.
        argv += ["--entrypoint", "timeout", self.image,
                 "-k", str(SANDBOX_KILL_AFTER_SECONDS), _fmt_seconds(timeout),
                 "sh", "-c",
                 f'export {IMAGE_PATH_VAR}="$PATH"; {SANITIZE_REMOTE_PATH}; exec "$@"',
                 "manifold-hx",
                 "bash", "-lc", without_injection(script, cwd=cwd, image_path=True)]
        return argv

    async def _prepare_image(self, on_output) -> None:
        """Make sure docker has the image: download it when it does not.

        `docker run` would do that by itself, but inside the command's time
        limit and with the progress in the command's output: a first
        command on a slow connection then "timed out" without ever having
        started, and the model read layer names as test output."""
        if self._image_ready:
            return
        found = await self._host.run(
            [self._docker, "image", "inspect", "--format", "{{.Id}}", self.image],
            cwd="/", timeout=30.0, max_output_bytes=65536)
        if not found.ok:
            _call_quietly(on_output,
                          f"Downloading the sandbox image {self.image}. This is "
                          f"needed once and can take a few minutes.\n")
            pulled = await self._host.run([self._docker, "pull", self.image], cwd="/",
                                          timeout=IMAGE_PULL_TIMEOUT_SECONDS,
                                          max_output_bytes=65536)
            if not pulled.ok:
                why = (f"the download took longer than "
                       f"{IMAGE_PULL_TIMEOUT_SECONDS / 60:g} minutes"
                       if pulled.timed_out else _docker_says(pulled))
                raise WorkspaceUnavailable(
                    f"Docker could not get the sandbox image {self.image}: {why}; "
                    f"nothing was run")
            _call_quietly(on_output, "The sandbox image is ready.\n")
        self._image_ready = True

    async def run(self, argv_or_script, *, cwd, timeout, env=None, stdin=None,
                  on_output=None, on_start=None,
                  max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES) -> ExecResult:
        script = (argv_or_script if isinstance(argv_or_script, str)
                  else shlex.join(argv_or_script))
        # Before the root is held: a download touches nothing in it, so
        # other sessions' commands there need not wait for it.
        await self._prepare_image(on_output)
        name = f"manifold-hx-{secrets.token_hex(4)}"
        # One container at a time per workspace (_SandboxRoots): wait, before
        # the walk, until no container that could swap a folder in this root
        # is alive, and keep the root until this run's container is gone.
        held = await _SANDBOX_ROOTS.enter(self.root)
        # Whether this run's container is KNOWN to be gone when run() ends.
        # When it is not, the root stays held until the container's own
        # in-container timeout must have ended it.
        gone = False
        # docker writes the container's id here once it has made one, and
        # removes the file when it could not: how a failure of docker's own
        # is told apart from one that may have left a container running.
        id_folder = tempfile.mkdtemp(prefix="manifold-hx-")
        cidfile = os.path.join(id_folder, "id")
        try:
            try:
                # In a thread: finding the git dirs walks the whole root.
                argv = await asyncio.to_thread(self.container_argv, script, cwd=cwd,
                                               timeout=timeout, name=name, env=env,
                                               cidfile=cidfile)
            except BaseException:
                gone = True                # refused or cancelled: nothing started
                raise
            recorded: list[ProcessInfo] = []

            def started(info: ProcessInfo) -> None:
                info.kind = "docker"
                info.container_name = name
                recorded.append(info)
                _call_quietly(on_start, info)

            try:
                # The docker CLI itself runs from "/", never from the
                # workspace: nothing the model wrote there may be read as the
                # CLI's own files. The container still starts in the root
                # (`-w`). `started` is passed always: whether the CLI ever
                # existed tells whether a container may be left behind.
                result = await self._host.run(
                    argv, cwd="/",
                    timeout=timeout + DOCKER_CLIENT_GRACE_SECONDS,
                    stdin=stdin, on_output=on_output, on_start=started,
                    max_output_bytes=max_output_bytes)
            except asyncio.CancelledError:
                # Killing the docker CLI does not stop the container.
                stop = _stop_task(self._kill(name))
                _record_stop(stop, recorded)
                # The container's end stops every process in it: what the
                # host executor noted about the CLI's pipes says nothing here.
                for info in recorded:
                    info.escaped = None
                await asyncio.shield(stop)
                gone = stop.result() is True
                raise
            except Exception:
                # No CLI process ever existed (no docker binary): no
                # container. One that did may have left its container running.
                gone = not recorded
                raise
            code = result.exit_code
            if ((result.timed_out or code == DOCKER_RUN_FAILED_EXIT)
                    and not _file_has_content(cidfile)):
                # docker never made the container (no daemon, the image gone
                # meanwhile, a mount it refused), so the command never ran,
                # and 125 is docker's exit code, not the command's.
                gone = True
                self._image_ready = False       # look again next time
                why = (f"it did not answer within {_fmt_seconds(timeout)} seconds"
                       if result.timed_out else _docker_says(result))
                raise WorkspaceUnavailable(
                    f"Docker did not start the sandbox container: {why}; nothing was run")
            if result.timed_out:
                # The client outlived the in-container timeout by the whole
                # grace period: the daemon or the client is stuck.
                stop = _stop_task(self._kill(name))
                _record_stop(stop, recorded)
                result.stop_confirmed = await asyncio.shield(stop)
                gone = result.stop_confirmed is True
                return result
            # docker run in the foreground ends when its container has
            # exited, with the container's exit code; except for a failure of
            # its own (125), or when the CLI was killed by a signal (a
            # negative code): the container may then still be running, with
            # nobody watching what it does, so it is stopped.
            gone = code is not None and code >= 0 and code != DOCKER_RUN_FAILED_EXIT
            if not gone:
                gone = await asyncio.shield(_stop_task(self._kill(name))) is True
            result.timed_out = _looks_like_timeout(code, result.duration_ms, timeout)
            if code == 137 and not result.timed_out:
                result.memory_full = await self._memory_was_full(name)
            return result
        finally:
            shutil.rmtree(id_folder, ignore_errors=True)
            _SANDBOX_ROOTS.leave(held, 0.0 if gone else (
                timeout + SANDBOX_KILL_AFTER_SECONDS + DOCKER_CLIENT_GRACE_SECONDS))

    async def _memory_was_full(self, name: str) -> str | None:
        """Docker keeps what happened to a container for a while after it is
        gone. It leaves out the second that has begun, hence the + 1."""
        try:
            seen = await self._host.run(
                [self._docker, "events", "--since", "1",
                 "--until", str(int(time.time()) + 1), "--filter", f"container={name}",
                 "--filter", "event=oom", "--format", "{{.Action}}"],
                cwd="/", timeout=10.0, max_output_bytes=65536)
        except Exception:
            logger.exception("docker events for %s failed", name)
            return None
        if "oom" not in seen.stdout:
            return None
        return (f"The sandbox was out of memory (it gets "
                f"{self._memory.upper().replace('G', ' GB')} at most), and "
                "Linux ended the command. Try it with less: fewer workers at "
                "once, or a smaller part of the work.")

    async def _kill(self, name: str) -> bool:
        """`docker kill`; True when the container is confirmed gone (killed
        now, already removed by --rm, or never started)."""
        try:
            result = await self._host.run([self._docker, "kill", name],
                                          cwd="/", timeout=15.0,
                                          max_output_bytes=65536)
        except Exception:
            logger.exception("docker kill %s failed", name)
            return False
        if result.exit_code == 0:
            return True
        said = result.stderr.lower()
        return ("no such container" in said
                or _CONTAINER_NOT_RUNNING.search(said) is not None)

    async def read_bytes(self, path: str, max_bytes: int) -> tuple[bytes, int]:
        return await self._host.read_bytes(path, max_bytes)


# -- SSH ----------------------------------------------------------------------------------

_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
# A process or session id as a box prints it: ASCII digits only.
_PLAIN_ID = re.compile(r"[0-9]{1,10}")


def _output_lines(out: str | None) -> list[str]:
    """The lines of a remote script's stdout, split at "\n" only (never
    str.splitlines, which also breaks at U+2028, form feed and others),
    without the empty piece after a final newline."""
    lines = (out or "").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


# The wrapper's exit code when the command never ran: it was started
# without its nonce, or a stop was already waiting for it (see
# SshExecutor.wrap).
NO_NONCE_EXIT = 125


# The wrapper's last line on stderr: `<nonce>:<status>:<exit code>`, where
# status says what the command left in its process group (none, or the
# leftovers were stopped, or they could not be confirmed gone), or that
# its session left the refusal mark it writes when a stop's cancel file
# was already there (`cancelled`, see SshExecutor.wrap; the exit code is
# then taken as the wrapper's own refusal, NO_NONCE_EXIT, never as the
# command's). A command that ran can write that mark too, so the result
# does not claim from it that the command never started (round 14).
# `notrun-<none|stopped|alive>`: the model's login-shell command's start
# mark was still set when it ended (see SshExecutor.wrap), so Manifold saw
# no record that it started after the login profile; whether it ran is not
# known. The second half is what was left in the session, as above (a
# profile may start background processes before it `exec`s).
_END_STATUSES = {b"none": None, b"stopped": True, b"alive": False, b"cancelled": None,
                 b"notrun-none": None, b"notrun-stopped": True, b"notrun-alive": False}
_START_UNSEEN_STATUSES = frozenset({b"notrun-none", b"notrun-stopped", b"notrun-alive"})
_END_REST = re.compile(
    rb"(none|stopped|alive|cancelled|notrun-none|notrun-stopped|notrun-alive):(\d{1,3})\n?")

# What a GPU-box command reports when its start mark was still set at the
# end (the end line's notrun status). Only what is known: no record of the
# start was seen. The usual cause is a login profile that ran exec or exit,
# never finished, or left the mark unwritable (then the line after it
# refused, and its stderr says so); but a command that ran and wrote into
# its own start mark looks the same (review round 14), so this never says
# the command did not run.
TEXT_START_UNSEEN = (
    "whether the command ran is not known: Manifold saw no record that it started "
    "after the instance's login profile, so no exit code is reported (the shell's "
    "status may be the profile's). A ~/.bash_profile, ~/.profile or /etc/profile "
    "that runs exec (another shell) or exit, or does not finish, never hands "
    "control back; a command that writes into Manifold's start mark under "
    "~/.manifold looks the same.")


def _read_end_line(stderr: bytes, nonce: str, *, at_end_only: bool = False
                   ) -> tuple[bytes, bytes, int] | None:
    """(stderr without the end line, its status, its exit code), or None
    when there is no exact end line (see _take_leftover_report)."""
    key = f"{nonce}:".encode()
    at = stderr.rfind(key)
    if at == -1:
        return None
    match = _END_REST.match(stderr, at + len(key))
    if match is None or (at_end_only and match.end() != len(stderr)):
        return None
    return stderr[:at] + stderr[match.end():], match.group(1), int(match.group(2))


def _take_leftover_report(stderr: bytes, nonce: str, *, at_end_only: bool = False
                          ) -> tuple[bytes, bool | None, int | None, bool]:
    """(stderr without the wrapper's end line, ExecResult.leftover_stopped,
    the exit code the wrapper reported, whether the end line was there).

    Only an exact `<nonce>:<status>:<code>` line counts, and only that line
    is cut: stderr before it and after it (a process that escaped the group
    may write after it) is kept byte for byte. Anything else that merely
    looks like a report is the command's own output and is left alone. The
    nonce is random per run and never on any command line (see wrap), so
    the command cannot write a report of its own. The line may share a line
    with the command's last unterminated output, so it is found by its
    nonce, not at a line start. `at_end_only`: accept it only as the very
    last thing on stderr (for a nonce a command could have read)."""
    found = _read_end_line(stderr, nonce, at_end_only=at_end_only)
    if found is None:
        return stderr, None, None, False
    rest, status, code = found
    return rest, _END_STATUSES[status], code, True


def _end_says_start_unseen(stderr: bytes, nonce: str, *,
                           at_end_only: bool = False) -> bool:
    """True only when the exact end line (as _take_leftover_report reads
    it) says the command's start mark was still set: no record that it
    started (whether it ran is not known)."""
    found = _read_end_line(stderr, nonce, at_end_only=at_end_only)
    return found is not None and found[1] in _START_UNSEEN_STATUSES


class _EndLine:
    """Watches the streamed stderr lines for the wrapper's end line: keeps
    it out of the live output, and notes when it arrived (the command and
    its group are then finished, whatever still holds the channel)."""

    def __init__(self, nonce: str, callback: Callable[[str], None] | None):
        self._key = f"{nonce}:"
        self._callback = callback
        self.seen = asyncio.Event()

    def forward(self, line: str) -> None:
        at = line.find(self._key)
        if at != -1 and _END_REST.fullmatch(
                line[at + len(self._key):].encode("utf-8", "replace")):
            self.seen.set()
            line = line[:at]       # output it shares a line with is kept
        if line and self._callback is not None:
            self._callback(line)


# Lists the live processes of one session (argv[1]) on a box whose pgrep
# has no -s (macOS has none; procps on Linux does): every pid whose
# getsid() matches, zombies left out. Exit 0 with pids, 1 with none, 3 when
# the processes could not be listed. Run as `python3 -I`, like FS_OPS.
_SESSION_SCAN_PROGRAM = r"""
import os, subprocess, sys
try:
    sid = int(sys.argv[1])
    try:
        pids = [int(n) for n in os.listdir("/proc") if n.isdigit()]
    except OSError:
        out = subprocess.run(["ps", "-A", "-o", "pid="], stdout=subprocess.PIPE,
                             check=True).stdout
        pids = [int(w) for w in out.split()]
    found = []
    for pid in pids:
        try:
            if os.getsid(pid) != sid:
                continue
        except OSError:
            continue
        try:
            with open("/proc/%d/stat" % pid, "rb") as handle:
                data = handle.read()
            if data[data.rfind(b")") + 2:].split()[0] == b"Z":
                continue
        except (OSError, IndexError):
            pass
        found.append(pid)
except Exception:
    sys.exit(3)
sys.stdout.write("".join("%d\n" % p for p in found))
sys.exit(0 if found else 1)
"""

# Shell functions for stopping a command's whole SESSION on a box (see
# "stopping by session" above): the wrapper's setsid makes the pidfile's id
# both the group id and the session id, and a child in a process group of
# its own (GNU timeout, a `set -m` job) is still in that session.
#   _hx_sess S   prints the session's pids; returns 0 (some), 1 (none) or
#                more (cannot tell): pgrep -s, else the python3 scan.
#   _hx_live S   true while the group or any process of the session is
#                there, or when that cannot be told (never confirmed gone).
#   _hx_sig G S  sends signal G to the group and to each process of the
#                session, wherever its own group is.
#   _hx_stop S T TERM, wait up to T tenths of a second, KILL, wait up to 2s;
#                true only when nothing of the session is left.
REMOTE_SESSION_FUNCS = (
    "_hx_sess() { pgrep -s \"$1\" 2>/dev/null; _hx_c=$?; "
    "if [ \"$_hx_c\" -le 1 ]; then return \"$_hx_c\"; fi; "
    "python3 -I -c " + shlex.quote(_SESSION_SCAN_PROGRAM) + " \"$1\" 2>/dev/null; }\n"
    "_hx_live() { kill -0 -- \"-$1\" 2>/dev/null && return 0; "
    "_hx_sess \"$1\" >/dev/null; [ \"$?\" -ne 1 ]; }\n"
    "_hx_sig() { kill -\"$1\" -- \"-$2\" 2>/dev/null; "
    "for _hx_q in $(_hx_sess \"$2\"); do kill -\"$1\" -- \"$_hx_q\" 2>/dev/null; done; }\n"
    "_hx_stop() { _hx_sig TERM \"$1\"; _hx_i=0; "
    "while [ \"$_hx_i\" -lt \"$2\" ] && _hx_live \"$1\"; do sleep 0.1; _hx_i=$((_hx_i+1)); done; "
    "if _hx_live \"$1\"; then _hx_sig KILL \"$1\"; _hx_i=0; "
    "while [ \"$_hx_i\" -lt 20 ] && _hx_live \"$1\"; do sleep 0.1; _hx_i=$((_hx_i+1)); done; fi; "
    "! _hx_live \"$1\"; }"
)


class SshExecutor(Executor):
    """Commands on a GPU instance over its managed SSH connection.

    Each command runs as
        setsid -w bash -c 'echo $$ > PIDFILE; exec timeout -k 5 T ...'
    so it has its own session (and process group) whose id is written to a
    pidfile under `$HOME/.manifold/harness/<session>/`. Closing an SSH
    channel does not signal a non-PTY command (sshd sends no SIGHUP without
    a terminal), so a cancel instead runs a SECOND command that stops that
    whole session (REMOTE_SESSION_FUNCS) and then checks it is gone, and
    then watches the channel the way the end of a command does.
    `stop_confirmed` is True only after both checks. When the command ends
    normally, the same wrapper stops anything it left running in that
    session (ExecResult.leftover_stopped), then writes ONE end line to
    stderr: `<nonce>:<status>:<exit code>` (statuses: _END_STATUSES).
    The model's command runs in a login shell and must prove it started
    after the box's profile (a start mark, see wrap); when no proof is
    seen, the result says whether it ran is not known
    (ExecResult.start_unseen), never the profile's exit status as the
    command's.
    The nonce is random per run and reaches the box only on the wrapper's
    stdin (never in any command line `ps` can show, nor in a file name or
    the environment), so the command cannot fake that line. Once it has
    arrived the command and its group are finished: a process that left
    the group and still holds the channel open is not waited for
    (ExecResult.escaped), exactly as on the host.

    `$HOME` is expanded by the remote shell, never passed in an env dict
    (where it would stay a literal `$HOME`).
    """

    def __init__(self, conn_getter: Callable[[], object | None], *,
                 instance_id: str, session_id: str = "adhoc", called: str = "",
                 kill_grace_seconds: float = 3.0,
                 client_grace_seconds: float = 15.0,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep):
        if not _SAFE_TOKEN.fullmatch(session_id):
            raise ValueError(f"unsafe session id for a remote path: {session_id!r}")
        self._conn_getter = conn_getter
        self.instance_id = instance_id
        self.called = called or instance_id     # what a person calls the machine
        self.session_id = session_id
        self._kill_grace = kill_grace_seconds
        self._client_grace = client_grace_seconds
        self._sleep = sleep

    def _conn(self):
        conn = self._conn_getter()
        if conn is None or conn.ssh_connection() is None:
            raise WorkspaceUnavailable(f"{self.called} is not connected")
        return conn

    def pidfile_for(self, handle: str) -> str:
        """The pidfile path as the remote shell writes it ($HOME unexpanded)."""
        return f"$HOME/.manifold/harness/{self.session_id}/{handle}.pid"

    def _end_of_command(self, pidfile: str, *, start_mark: bool = False) -> str:
        """Shell run after the command ends: stop whatever it left running
        in its session (`cmd &`, a `set -m` job, a forked GNU timeout),
        then write the end line.

        The pidfile holds the setsid'd shell's pid, which is the group id
        and the session id. Anything still in that session after the
        command ended is ours (a session id is never reused while the
        session exists). TERM, wait the grace period, KILL, then check, as
        a timeout does (_hx_stop). `$_hx_n` is the nonce (an unexported
        shell variable: the command, a child, never had it) and `$rc` the
        command's exit code.

        `start_mark` (the model's login-shell command, see wrap): a start
        mark still holding its byte means there is no record that the line
        after the login profile ran: the status becomes `notrun-<status>`
        and $rc may be the profile's, not the command's. It does not prove
        the command never ran (one that writes into its own mark looks the
        same), so the result says "not known"."""
        ticks = max(int(self._kill_grace * 10), 1)
        unseen = (f'if [ "$s" != cancelled ] && [ -s {pidfile}.start ]; '
                  f'then s="notrun-$s"; fi\n') if start_mark else ""
        return (
            f's=none; p=; {{ read -r p < {pidfile}; }} 2>/dev/null\n'
            f'case "$p" in ""|*[!0-9]*) ;; *)\n'
            f'  if _hx_live "$p"; then\n'
            f'    if _hx_stop "$p" {ticks}; then s=stopped; else s=alive; fi\n'
            f'  fi;;\n'
            f'esac\n'
            # The session's refusal mark (wrap): $rc is taken as the
            # refusal's, not the command's. A command that ran can write the
            # mark too, so nothing above claims it never ran (round 14).
            f'if [ "$s" = none ] && [ -e {pidfile}.refused ]; then s=cancelled; fi\n'
            + unseen
            + 'if [ -n "$_hx_n" ]; then printf \'%s:%s:%s\\n\' "$_hx_n" "$s" "$rc" >&2; fi'
        )

    def wrap(self, argv_or_script: list[str] | str, *, cwd: str, timeout: float,
             env: dict[str, str] | None, handle: str,
             nonce: str | None = None) -> str:
        """The full remote command line for one run.

        `nonce` None: the wrapper reads the nonce from the first line of its
        stdin (the streaming path, run()), before anything else can read
        stdin; the command gets the rest. A nonce given here is written into
        the command line instead, where `ps` shows it: only the buffered
        fallback for connections that cannot send stdin does that."""
        pid_dir = f'"$HOME/.manifold/harness/{self.session_id}"'
        pidfile = f'"{self.pidfile_for(handle)}"'
        seconds = _fmt_seconds(timeout)
        # The first thing the new session does is write its id to the
        # pidfile; the second is to look for the stop's cancel file
        # (_stop_remote writes it BEFORE it reads the pidfile). One of the
        # two always sees the other: a stop that came too early to find
        # the pidfile has left the cancel file, and the command never
        # starts (review round 5, conf7: such a command used to run on,
        # with nobody left to stop it).
        # A session that refuses leaves `<pidfile>.refused` first, so the
        # end line can tell its 125 from a command that exits 125 itself
        # (review round 6). It does not prove the command never started (a
        # command that ran can write the mark too), so since round 14 the
        # result claims nothing from it.
        start = (f'echo $$ > "$1"; '
                 f'if [ -e "$1.cancel" ]; then : > "$1.refused"; exit {NO_NONCE_EXIT}; fi; ')
        start_mark = isinstance(argv_or_script, str)
        if start_mark:
            # The model's shell: a login shell, so the box's PATH (conda,
            # CUDA) is what the user would see in a terminal. Its profile
            # runs first; without_injection puts back the folder and the
            # absolute-only search paths the jail judged against.
            #
            # A profile that never hands control back (`exec zsh`, `exit`,
            # one that never finishes) means the script never runs, and the
            # shell's status is the profile's (review round 12, conf5). So
            # the script must prove it started: before the profile, the
            # session writes one byte to `<pidfile>.start`; the script's
            # first act, right after the profile, empties it. The end line
            # says `notrun` while the byte is still there, and the result
            # then says whether the command ran is not known (a command
            # that writes into its own mark looks the same; round 14).
            # - "Still holding its byte", not "a file exists": a command
            #   that deletes ~/.manifold ran, and is reported as having run.
            # - The empty-out is a bare redirection (`>|`, which a
            #   profile's noclobber does not stop): no command name, so no
            #   profile function or PATH entry can stand in for it.
            # - Its path is baked into the script here, already expanded
            #   (printf %q), so a profile that changes $HOME cannot move it.
            # - If it cannot be emptied, nothing runs (the mark would hide
            #   the command's own exit code, so the command must not run).
            refuse_mark = ('{ echo "manifold: could not record the start of the '
                           'command after the login profile; nothing was run" >&2; '
                           f'exit {CWD_LOST_EXIT}; }}; ')
            inner = (start
                     + 'echo x > "$1.start" || { echo "manifold: could not prepare '
                       'the start mark; nothing was run" >&2; '
                       f'exit {NO_NONCE_EXIT}; }}; '
                     + '_hx_go=$(printf \'%s%q%s\' \'>| \' "$1.start" '
                     + shlex.quote(" || " + refuse_mark) + '); '
                     # Without that line the command could run with the
                     # mark still set, and its exit code would be hidden.
                     + f'[ -n "$_hx_go" ] || exit {NO_NONCE_EXIT}; '
                     + 'shift; '
                     + f'exec timeout -k 5 {seconds} bash -lc "$_hx_go$1"')
            tail = [without_injection(argv_or_script, cwd=cwd)]
        else:
            # Manifold's own argv (git plumbing): no login shell, whose
            # profile output could corrupt NUL-separated git output.
            inner = start + f'shift; exec timeout -k 5 {seconds} "$@"'
            tail = [str(a) for a in argv_or_script]
        args = " ".join(shlex.quote(a) for a in tail)
        if nonce is None:
            # The client always writes the nonce first. End of input, or an
            # empty line, in its place means the client is gone (its wait
            # for the exec reply was cancelled, or the link dropped): exit
            # before anything runs. Without this the wrapper sat on `read`
            # until the connection closed, and THEN ran the command, with
            # nobody watching (review round 5, conf7).
            # `read` must SUCCEED (a whole line, ended by its newline) and
            # the line must not be empty: a first line cut off by a dropped
            # link is not a nonce either.
            take_nonce = ('_hx_n=; IFS= read -r _hx_n && [ -n "$_hx_n" ] '
                          f'|| exit {NO_NONCE_EXIT}')
        else:
            if not _SAFE_TOKEN.fullmatch(nonce):
                raise ValueError("unsafe nonce")
            take_nonce = f"_hx_n={nonce}"
        return (
            f"{take_nonce}\n"
            f"{remote_env_exports(env)}\n"
            f"{REMOTE_SESSION_FUNCS}\n"
            f"mkdir -p {pid_dir} && cd {shlex.quote(cwd)} || exit $?\n"
            f"setsid -w bash -c {shlex.quote(inner)} manifold-hx {pidfile} {args}\n"
            f"rc=$?\n"
            f"{self._end_of_command(pidfile, start_mark=start_mark)}\n"
            f"rm -f {pidfile} {pidfile}.cancel {pidfile}.refused {pidfile}.start\n"
            f"exit $rc"
        )

    async def run(self, argv_or_script, *, cwd, timeout, env=None, stdin=None,
                  on_output=None, on_start=None,
                  max_output_bytes=DEFAULT_MAX_OUTPUT_BYTES) -> ExecResult:
        conn = self._conn()
        handle = secrets.token_hex(6)
        nonce = secrets.token_hex(16)
        pidfile = self.pidfile_for(handle)
        info = ProcessInfo(kind="remote", pidfile=pidfile)
        ssh = conn.ssh_connection()
        create_process = getattr(ssh, "create_process", None)
        if create_process is None:
            command = self.wrap(argv_or_script, cwd=cwd, timeout=timeout, env=env,
                                handle=handle, nonce=nonce)
            return await self._run_buffered(conn, command, pidfile, info,
                                            timeout=timeout, stdin=stdin,
                                            on_start=on_start, nonce=nonce)
        command = self.wrap(argv_or_script, cwd=cwd, timeout=timeout, env=env,
                            handle=handle)
        started = time.monotonic()
        # sshd starts the wrapper when it gets the exec request, before it
        # answers. So the request runs as a task of its own: a cancel
        # while the answer is awaited ends only our wait, and the channel
        # is closed as soon as it arrives. The wrapper, which is waiting
        # for its nonce, then reads end of input and exits without running
        # anything (NO_NONCE_EXIT). on_start has not fired: to the caller
        # the command never started, which is true.
        creating = asyncio.ensure_future(when_there_is_room(
            lambda: create_process(command, encoding=None)))
        try:
            process = await asyncio.shield(creating)
        except asyncio.CancelledError:
            _BACKGROUND_STOPS.add(creating)      # kept until it has answered
            creating.add_done_callback(_BACKGROUND_STOPS.discard)
            creating.add_done_callback(self._close_unused_channel)
            raise
        except Exception as exc:
            if _refused_before_running(exc):
                raise WorkspaceUnavailable(
                    f"could not start a command on {self.instance_id}: {exc}") from exc
            # The link failed while the exec request may already have been
            # accepted, so the command may be running (review round 3).
            # _exec turns this back into a plain failure for a lookup.
            raise OutcomeUnknown(
                f"lost the connection to {self.instance_id} while starting a "
                f"command ({exc}); it may have started") from exc
        _call_quietly(on_start, info)
        end = _EndLine(nonce, on_output)
        out, err = _Capture(max_output_bytes), _Capture(max_output_bytes)
        readers = [
            asyncio.create_task(_pump(process.stdout, out, _LineSink(on_output))),
            asyncio.create_task(_pump(process.stderr, err, _LineSink(end.forward))),
            # The nonce goes first, as the line the wrapper reads.
            asyncio.create_task(self._feed(process, stdin, first=f"{nonce}\n".encode())),
        ]

        async def finish() -> None:
            await asyncio.gather(*readers)
            # Only after the readers hit EOF: asyncssh's wait() runs
            # communicate(), which takes any output still buffered for
            # itself, so calling it alongside the readers could drop the
            # last chunk of the command's output.
            await process.wait()

        work = asyncio.ensure_future(finish())
        work.add_done_callback(_retrieve)
        parts = [*readers, work]     # everything to cancel if we give up
        timed_out = False
        stop_confirmed = None
        held_open = False
        stop_escaped = None
        try:
            held_open = await self._until_finished(work, end,
                                                   timeout + self._client_grace)
        except asyncio.TimeoutError:
            # The remote `timeout` should have ended it a grace period ago:
            # the link or the box is stuck. Stop it and say so.
            timed_out = True
            stop = _stop_task(self._stop_remote(conn, pidfile))
            _record_stop(stop, [info])
            try:
                stop_confirmed = await asyncio.shield(stop)
                info.stop_confirmed = stop_confirmed
                if stop_confirmed:
                    # As at the end of a command: is the output still held
                    # by something outside the (now gone) session?
                    watch = _stop_task(self._channel_after_stop(work, end))
                    if await asyncio.shield(watch):
                        stop_escaped = True
            finally:
                self._abandon(process, parts)
        except asyncio.CancelledError:
            # Stop the whole session, then watch the channel as the end of
            # a command does (review round 4, conf6): a stop is never
            # reported confirmed while a process still holds the output.
            stop = _stop_task(self._interrupt_stop(conn, pidfile, work, end, info,
                                                   err, nonce))
            _record_stop(stop, [info])
            try:
                await asyncio.shield(stop)
            finally:
                self._abandon(process, parts)
            raise
        except Exception as exc:
            self._abandon(process, parts)
            raise OutcomeUnknown(
                f"lost the connection to {self.instance_id} while a command "
                f"was running; whether it finished is unknown ({exc})") from exc
        if held_open:
            # The command and its group are finished (the end line came),
            # but something that escaped the group holds the channel open.
            self._abandon(process, parts)
        duration_ms = int((time.monotonic() - started) * 1000)
        stdout_bytes = out.value()
        raw_err = err.value()
        stderr_bytes, leftover_stopped, reported_code, ended = _take_leftover_report(
            raw_err, nonce)
        if timed_out:
            exit_code = None
        elif held_open:
            exit_code = reported_code        # the channel's own status may never come
        else:
            exit_code = getattr(process, "exit_status", None)
        if not timed_out:
            timed_out = _looks_like_timeout(exit_code, duration_ms, timeout)
        start_unseen = None
        if _end_says_start_unseen(raw_err, nonce):
            # No record that the command started after the login profile:
            # the status may be the profile's, so it is not reported
            # (review round 12, conf5); whether it ran is not known (round 14).
            start_unseen, exit_code = TEXT_START_UNSEEN, None
        memory_full = None
        if exit_code == 137 and not timed_out:
            memory_full = await self._memory_was_full(conn, duration_ms / 1000)
        return ExecResult(
            exit_code=exit_code,
            stdout=stdout_bytes.decode("utf-8", "replace"),
            stderr=stderr_bytes.decode("utf-8", "replace"),
            timed_out=timed_out,
            truncated=out.truncated or err.truncated,
            duration_ms=duration_ms,
            stdout_bytes=stdout_bytes,
            stderr_bytes=stderr_bytes,
            stop_confirmed=stop_confirmed,
            leftover_stopped=leftover_stopped,
            # The end line said the session is gone (stopped or none left);
            # whatever still held the channel is outside it. After a
            # timeout's stop, the same watch says so (stop_escaped).
            escaped=True if (stop_escaped or (held_open and ended
                                              and leftover_stopped is not False))
            else None,
            start_unseen=start_unseen,
            memory_full=memory_full,
        )

    async def _memory_was_full(self, conn, seconds: float) -> str | None:
        """Asked of the kernel's log there, for as long as the command ran."""
        since = f"$(($(date +%s) - {math.ceil(seconds) + 1}))"
        try:
            _code, names, _err = await conn.run(ended_for_memory(since), timeout=10.0)
        except Exception:
            logger.warning("why a command was killed is not known", exc_info=True)
            return None
        if not names.strip():
            return None
        return ("While this ran, the main memory of the machine (not of the GPU) was "
                f"full, and Linux ended: {names.strip()}")

    @staticmethod
    async def _until_finished(work, end: _EndLine, total: float) -> bool:
        """Wait for the channel to finish (all output read, exit status in).
        Once the wrapper's end line has arrived, the command and its group
        are done, so the channel gets only OUTPUT_SETTLE_SECONDS more; if it
        is still open then, a process outside the group holds it. True in
        that case (the caller stops waiting); False when the channel
        finished. TimeoutError when `total` runs out first."""
        ended = asyncio.ensure_future(end.seen.wait())
        try:
            done, _ = await asyncio.wait({work, ended}, timeout=total,
                                         return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                work.result()           # raises a reader's error, if any
                return False
            if ended not in done:
                raise asyncio.TimeoutError
            try:
                await _within(work, OUTPUT_SETTLE_SECONDS)
            except asyncio.TimeoutError:
                return True
            return False
        finally:
            ended.cancel()

    async def _run_buffered(self, conn, command, pidfile, info, *, timeout,
                            stdin, on_start, nonce) -> ExecResult:
        """The fallback for connections with no streaming exec (simple
        mocks): one buffered conn.run, no stdin. The nonce is in the
        command line here, so the end line is trusted only as the exact
        last line of stderr."""
        if stdin is not None:
            raise WorkspaceUnavailable(
                f"the connection to {self.called} cannot send input to a command")
        _call_quietly(on_start, info)
        started = time.monotonic()
        try:
            code, out, err = await conn.run(command,
                                            timeout=timeout + self._client_grace)
        except asyncio.CancelledError:
            stop = _stop_task(self._stop_remote(conn, pidfile))
            _record_stop(stop, [info])
            await asyncio.shield(stop)
            raise
        except ConnectionError as exc:
            # on_start already fired and conn.run was sent: it may have run.
            raise OutcomeUnknown(str(exc)) from exc
        duration_ms = int((time.monotonic() - started) * 1000)
        out_b = (out or "").encode("utf-8", "surrogateescape")
        raw_err = (err or "").encode("utf-8", "surrogateescape")
        err_b, leftover_stopped, _, _ = _take_leftover_report(raw_err, nonce,
                                                              at_end_only=True)
        timed_out = _looks_like_timeout(code, duration_ms, timeout)
        start_unseen = None
        if _end_says_start_unseen(raw_err, nonce, at_end_only=True):
            start_unseen, code = TEXT_START_UNSEEN, None          # as in run()
        return ExecResult(
            exit_code=code, stdout=out or "",
            stderr=err_b.decode("utf-8", "surrogateescape"),
            timed_out=timed_out,
            duration_ms=duration_ms, stdout_bytes=out_b, stderr_bytes=err_b,
            leftover_stopped=leftover_stopped, start_unseen=start_unseen)

    @staticmethod
    async def _feed(process, data: bytes | None, *, first: bytes = b"") -> None:
        writer = process.stdin
        try:
            if first or data:
                writer.write(first + (data or b""))
                drain = getattr(writer, "drain", None)
                if drain is not None:
                    await drain()
            writer.write_eof()
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    @staticmethod
    def _abandon(process, parts) -> None:
        for task in parts:
            task.cancel()
        try:
            process.close()
        except Exception:
            pass

    @staticmethod
    def _close_unused_channel(creating: asyncio.Future) -> None:
        """Done-callback for an exec request whose caller was cancelled:
        close the channel it opened without ever sending the nonce. (A
        request that failed opened none; its error is marked as seen.)"""
        if creating.cancelled() or creating.exception() is not None:
            return
        try:
            creating.result().close()
        except Exception:
            pass

    async def _stop_remote(self, conn, pidfile: str,
                           info: ProcessInfo | None = None) -> bool:
        """Stop the command's whole session on the box; True only when a
        final check finds no process of it left.

        Two round trips with the grace period between them, as DESIGN 20.11
        lays out: TERM the group and every process of the session named by
        the pidfile; then KILL them, wait up to 2s for them to go (a
        killed process lingers until it is reaped), and check. No pidfile
        (the command had not started yet, it had already finished, or the
        box is gone) means the stop cannot be confirmed. A command that had
        not started yet will not start: the first round trip leaves a
        cancel file, which the wrapper looks for right after it writes its
        pidfile (see wrap). That file is removed by the wrapper when it
        ends, or here; one left behind by a stop that found nothing is an
        empty file under a name no later command uses. The `.refused` mark
        a refusing session leaves is removed only by the wrapper, after it
        has read it for the end line.

        The first round trip also looks, BEFORE it signals anything,
        whether the command's own process (the session's first) is still
        there. When it is not, the command had already ended by itself and
        only what it left running is being stopped: noted on `info`
        (ended_before_stop), so the caller can keep its real exit code.

        Both answers are read strictly: the id is the last line and must be
        plain ASCII digits (int() would also take fullwidth digits, signs
        and spaces), and "gone" is the exact last line. Anything else is
        "not confirmed", and nothing is signalled by an id not read that way.
        """
        quoted = f'"{pidfile}"'
        cancel = f'"{pidfile}.cancel"'
        folder = f'"{posixpath.dirname(pidfile)}"'
        # The stop's own commands run from $HOME, with $PATH and
        # $LD_LIBRARY_PATH cut to their absolute entries as the wrapper's
        # are (they run pgrep, python3).
        prelude = (f"{SANITIZE_REMOTE_PATH}\n{SANITIZE_REMOTE_LIBRARY_PATH}\n"
                   f"{REMOTE_SESSION_FUNCS}\n")
        try:
            code, out, _ = await conn.run(
                prelude
                # The cancel file first, the pidfile second (see wrap): a
                # command that has not written its pidfile yet will find
                # the cancel file and not start.
                + f'mkdir -p {folder} 2>/dev/null; : > {cancel} 2>/dev/null; '
                  f'p=$(cat {quoted} 2>/dev/null); '
                  f'case "$p" in ""|*[!0-9]*) exit 3;; esac; '
                  f'if kill -0 "$p" 2>/dev/null; then echo RUNNING; else echo ENDED; fi; '
                  f'_hx_sig TERM "$p"; echo "$p"; exit 0',
                timeout=15.0)
            if code != 0:
                return False
            lines = _output_lines(out)
            if not lines or _PLAIN_ID.fullmatch(lines[-1]) is None:
                return False
            sid = int(lines[-1])
            if info is not None and lines[-2:-1] == ["ENDED"]:
                info.ended_before_stop = True
            await self._sleep(self._kill_grace)
            code, out, _ = await conn.run(
                prelude
                + f'_hx_sig KILL {sid}; n=0; '
                  f'while [ $n -lt 20 ] && _hx_live {sid}; do sleep 0.1; n=$((n+1)); done; '
                  f'if _hx_live {sid}; then echo ALIVE; else echo GONE; fi; '
                  f'rm -f {quoted} {cancel}',
                timeout=15.0)
            return _output_lines(out)[-1:] == ["GONE"]
        except Exception:
            logger.warning("could not stop a harness command on %s",
                           self.instance_id, exc_info=True)
            return False

    async def _channel_after_stop(self, work, end: "_EndLine") -> bool | None:
        """After a stop that left no process of the session, is the channel
        still held? Watched the way the end of a command is: the wrapper
        writes its end line once the session is gone, and then the channel
        closes unless a process outside the session still holds it.

        False: it closed (nothing holds the output). True: the end line
        came but the channel stayed open (an escaped process holds it).
        None: neither happened in time (a slow or stuck link), or the wait
        was cut short: unknown."""
        def closed() -> bool | None:
            # A `work` cancelled by a second interrupt never saw the end.
            return None if work.cancelled() else False

        if work.done():
            return closed()
        ended = asyncio.ensure_future(end.seen.wait())
        try:
            done, _ = await asyncio.wait({work, ended}, timeout=STOP_END_LINE_SECONDS,
                                         return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                return closed()
            if ended not in done:
                return None
            done, _ = await asyncio.wait({work}, timeout=OUTPUT_SETTLE_SECONDS)
            return closed() if work in done else True
        finally:
            ended.cancel()

    async def _interrupt_stop(self, conn, pidfile: str, work, end: "_EndLine",
                              info: ProcessInfo, err: _Capture,
                              nonce: str) -> bool | None:
        """An interrupt's stop (its result becomes info.stop_confirmed):
        True only when no process of the session is left AND the channel
        closed. False when the session could not be confirmed gone, or a
        process outside it still holds the channel (info.escaped: it was
        not stopped and may still be running). None when that could not be
        watched (unknown).

        The wrapper's end line then says how the command ended:
        - `cancelled`: the `.refused` mark the session leaves when it finds
          this stop's cancel file was there. A command that ran can write
          that file too, so, as for the start mark, nothing is claimed
          (round 14): whether it ran is not known, and the 125 is never
          kept as its exit code (review round 6);
        - `notrun-*`: the start mark was still set. The stop may have come
          while the login profile still ran, but a command that wrote into
          its own mark looks the same, so nothing is claimed: whether it
          ran is not known (round 14), and its code is not kept (it may be
          the profile's);
        - otherwise, when the stop found the command's own process already
          gone (info.ended_before_stop), the exit code it ended with by
          itself, kept on `info` (review round 5, cont1: that command was
          reported as "stopped, may have partly run" although it had
          finished)."""
        if not await self._stop_remote(conn, pidfile, info):
            return False
        held = await self._channel_after_stop(work, end)
        found = _read_end_line(err.value(), nonce) if end.seen.is_set() else None
        if found is not None:
            _, status, code = found
            if status == b"cancelled" or status in _START_UNSEEN_STATUSES:
                # Read from marks the command itself could write: whether
                # it ran is not known, and the code is the wrapper's or the
                # profile's, never kept as the command's.
                pass
            elif info.ended_before_stop:
                info.exit_code_before_stop = code
        if held:
            info.escaped = True
            return False
        return None if held is None else True

    async def read_bytes(self, path: str, max_bytes: int) -> tuple[bytes, int]:
        conn = self._conn()
        try:
            total = await conn.sftp_size(path)
            chunks = []
            if max_bytes > 0:
                async for chunk in conn.sftp_read(path, max_bytes=max_bytes):
                    chunks.append(chunk)
        except ConnectionError as exc:
            raise WorkspaceUnavailable(str(exc)) from exc
        return b"".join(chunks)[:max(max_bytes, 0)], total


# -- the in-root git directories (review round 4) -------------------------------------
#
# ONE notion of "a git directory inside the root", used by every jail check:
# a directory named `.git` in any letter case, or any directory git itself
# would take for a git directory (its is_git_directory test: a HEAD, plus
# objects/ and refs/, or a commondir file saying where those are). The
# repository's own git dir under another name (`--separate-git-dir
# <root>/.gitdata`, the `.bare` layout, a `.git` symlink to `.realgit`), a
# bare mirror inside the root, and a git dir a model assembles file by file
# all have that shape. Nothing under one is listed, searched, read,
# written, removed, checkpointed or rolled back, and no write may give a
# folder that shape (the user's own git would run its config: hooks,
# core.fsmonitor). Written once as source: the local adapter runs it
# in-process, and the programs shipped to a GPU box carry the same text.
GIT_DIR_RULES_SOURCE = r'''
import collections
import errno
import os
import stat
import time

# What git's is_git_directory() looks for (setup.c).
GIT_DIR_MARKERS = ("HEAD", "objects", "refs", "commondir")
_FOLDED_MARKERS = frozenset(name.casefold() for name in GIT_DIR_MARKERS)
# Names that steer git when they sit in a git directory: writing one
# straight into a root that already has git's shape plants it there.
GIT_CONTROL_NAMES = frozenset(("head", "objects", "refs", "commondir", "config",
                               "config.worktree", "hooks", "info", "packed-refs",
                               "index", "gitdir", "worktrees", "modules"))


def is_git_dir_name(name):
    return name.casefold() == ".git"


def has_git_dir_shape(path, adding=None):
    # Would git take the directory `path` for a git directory, once the
    # name `adding` (about to be created in it) exists too? lexists: a
    # symlink counts (git's own check follows it, and a dangling one can be
    # filled in later). On a case-insensitive disk "head" IS "HEAD", which
    # lexists sees; `adding` is compared case-blind for the same reason.
    added = adding.casefold() if adding else None

    def has(name):
        return added == name.casefold() or os.path.lexists(os.path.join(path, name))

    return has("HEAD") and ((has("objects") and has("refs")) or has("commondir"))


def git_dir_ancestor(root, parts, cache=None):
    # The root-relative path of the first directory on the way to
    # root/<parts>, strictly below the root (the last part included when
    # it is a directory), that is a git directory by name or by shape;
    # None when there is none. Symlinks are not followed: the callers walk
    # real paths, or refuse a symlinked parent. `cache` maps a relative
    # directory to (is a directory?, git-shaped?), so a long listing costs
    # a few lstats per directory, not per file.
    current = root
    for depth, part in enumerate(parts):
        rel = "/".join(parts[:depth + 1])
        if is_git_dir_name(part):
            return rel
        current = os.path.join(current, part)
        answer = None if cache is None else cache.get(rel)
        if answer is None:
            try:
                is_dir = stat.S_ISDIR(os.lstat(current).st_mode)
            except OSError:
                is_dir = False
            answer = (is_dir, is_dir and has_git_dir_shape(current))
            if cache is not None:
                cache[rel] = answer
        if answer[1]:
            return rel
        if not answer[0]:
            return None          # not a directory: nothing exists below it
    return None


def git_dir_planted_by(root, parts):
    # Would creating root/<parts> (and any missing parent folders) give a
    # directory on the way, the root included, git's shape? Returns that
    # directory's root-relative path ("." for the root), or None. Only a
    # marker name can complete the shape, so only those are looked at;
    # straight into a root that already has the shape, any name that
    # steers git counts too.
    current = root
    for depth, part in enumerate(parts):
        folded = part.casefold()
        if folded in _FOLDED_MARKERS or (depth == 0 and folded in GIT_CONTROL_NAMES):
            try:
                is_dir = stat.S_ISDIR(os.lstat(current).st_mode)
            except OSError:
                is_dir = False       # created by this write: holds only `part`
            if is_dir and folded in _FOLDED_MARKERS and has_git_dir_shape(current, part):
                return "/".join(parts[:depth]) or "."
            if is_dir and depth == 0 and has_git_dir_shape(current):
                return "."
        current = os.path.join(current, part)
    return None


def git_dir_at_or_above(path):
    # The nearest directory, from `path` itself up to the filesystem root,
    # that is a git directory by name or by shape; None when there is none.
    # Asked of a workspace root: a root that is, or lies inside, a git
    # directory (a bare repository, `<repo>/.git/hooks`) is no workspace,
    # because everything in it is git's own data (review round 5, conf5).
    current = path
    while True:
        if is_git_dir_name(os.path.basename(current)) or has_git_dir_shape(current):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def holds_git_dirs(starts, max_dirs, seconds):
    # For each of `starts` (the recursive operands of ONE command): is it
    # a git directory, or does it hold one anywhere below it? True / False
    # / None, as _walk_for_git_dir answers. ONE budget for them all:
    # `max_dirs` folders and `seconds` in total, not each (review round 8,
    # conf6: twenty operands took twenty budgets, minutes on the host and
    # past the resolver's timeout on a GPU box). A start reached after the
    # budget ran out gets None, as a walk that gave up does, so it asks. A
    # start already answered is not walked again (one folder spelled twice).
    deadline = time.monotonic() + seconds
    folders_left = [max_dirs]                # shared by every walk below
    answers = {}
    for start in starts:
        if start not in answers:
            answers[start] = _walk_for_git_dir(start, folders_left, deadline)
    return [answers[start] for start in starts]


def _walk_for_git_dir(start, folders_left, deadline):
    # Is the directory `start` a git directory, or is there one (by name or
    # by shape) anywhere below it? For a command that reads a whole tree
    # (grep -r, rg): a nested clone's `.git` or a bare mirror holds a
    # config that may carry a token (review round 5, cont3).
    # Breadth first, so a git directory near the top is found at once.
    # True: found one. False: looked everywhere, none. None: the walk is
    # bounded, and once `folders_left[0]` folders are used up or the clock
    # passes `deadline` it stops without an answer. "Could not look
    # everywhere" is never "holds none", and never "found one" either: the
    # caller asks, and says which (review round 7).
    # Symlinked folders are not followed (grep -r and rg do not follow them
    # either). A `.git` that is a regular FILE (a worktree's or submodule's
    # gitfile) is one line naming a path, not a git directory.
    # A folder that cannot be listed is skipped only when the command
    # cannot read it either: it is gone, or this user may not look in it.
    # Any other failure is "could not look", so None: a folder whose
    # ABSOLUTE path is too long to list here (ENAMETOOLONG) is read by
    # `grep -r` all the same, which names it relative to its start (review
    # round 25, the class of confirmed[1]).
    shared = (errno.ENOENT, errno.ENOTDIR, errno.EACCES, errno.EPERM)
    if has_git_dir_shape(start):
        return True
    queue = collections.deque([start])
    while queue:
        current = queue.popleft()
        folders_left[0] -= 1
        if folders_left[0] < 0 or time.monotonic() >= deadline:
            return None
        try:
            with os.scandir(current) as listing:
                entries = list(listing)
        except OSError as exc:
            if exc.errno not in shared:
                return None
            continue
        for entry in entries:
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                is_link = entry.is_symlink()
            except OSError as exc:
                if exc.errno not in shared:
                    return None
                continue
            if is_git_dir_name(entry.name):
                if is_dir or is_link:
                    return True
                continue
            if is_dir:
                if has_git_dir_shape(entry.path):
                    return True
                queue.append(entry.path)
    return False
'''

_LOCAL_GIT_RULES: dict = {"__name__": "manifold_harness_git_rules"}
exec(compile(GIT_DIR_RULES_SOURCE, "<manifold harness git rules>", "exec"), _LOCAL_GIT_RULES)


# -- the shared filesystem primitives -----------------------------------------------

# Plain Python 3.6+ source, run in-process for local workspaces and shipped
# to an instance as `python3 -c` for remote ones (request JSON on stdin,
# result JSON on stdout). Every path is RELATIVE to the root and walked one
# folder at a time, each opened relative to the one before with O_NOFOLLOW,
# so a symlink planted anywhere in a parent chain is refused instead of
# followed. The last step (stat, readlink, open, unlink, symlink, rmdir) is
# done relative to that open folder, never by name from the root, so a
# folder swapped for a symlink after the walk is not followed either (review
# round 21), and the final component is never followed (O_NOFOLLOW, unlink
# of the link itself, a no-follow stat). The git
# directory rules above come first: nothing is written or removed inside a
# git directory, and no write may make one.
FS_OPS_PROGRAM = GIT_DIR_RULES_SOURCE + r'''
import base64
import errno
import json
import os
import stat
import sys

# How every folder below the root is opened. O_NOFOLLOW: a symlink in its
# place makes open() fail (ELOOP, or ENOTDIR on macOS) instead of being
# followed. O_DIRECTORY: so does a file (ENOTDIR).
# getattr: this program is also run at import (the local copy), and Windows
# has neither flag; the .msi build could not import the backend (review
# round 22). Local workspaces are refused on Windows, so nothing there ever
# walks with these flags; on Linux and macOS both exist.
_DIR_FLAGS = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
              | getattr(os, "O_NOFOLLOW", 0))


def _parts(rel):
    # A normalised, root-relative path; anything else is refused outright.
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\x00" in rel:
        raise ValueError("not a workspace-relative path: %r" % (rel,))
    parts = rel.split("/")
    for part in parts:
        if part in ("", ".", ".."):
            raise ValueError("not a normalised workspace-relative path: %r" % (rel,))
    return parts


def _has_git_part(parts):
    # The name half of the shared rule (is_git_dir_name), for a path that
    # does not exist yet; _git_refusal applies the whole rule.
    for part in parts:
        if is_git_dir_name(part):
            return True
    return False


class RootMoved(OSError):
    # The root no longer names the folder the session was opened on. An
    # OSError, so every op's existing handling reports it as a failure that
    # changed nothing (os_error / nothing removed / the read refused).
    pass


# Why, said once for both places that refuse (this program's RootMoved and
# the adapter's name check, ROOT_MOVED_CLAUSE). It names only what the pin
# can see (the folder at this path is not the pinned one) and the two ways
# back, never one guessed cause: a symlink, a re-created folder and a
# folder moved into place all look alike here (review round 24).
ROOT_MOVED_WHY = ("is no longer the folder this session was opened on (it, or a "
                  "folder on its path, was removed, replaced or re-created); it "
                  "works again once that folder is back, and a backend restart "
                  "records afresh the folder then at this path")
ROOT_MOVED_TEXT = "the workspace root " + ROOT_MOVED_WHY


def _open_root(root, root_id):
    # The root, opened by its name. With root_id (st_dev, st_ino), the folder
    # opened must BE that folder: compared on the open descriptor itself, so
    # what is checked is what every later step uses. A local root is pinned
    # (review round 23: a container of a session on an enclosing root can
    # replace the root, or a folder above it, with a symlink, and opening by
    # name followed it). A box root is not (root_id None): it may be spelled
    # through a link, and on a box nothing crosses a boundary.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    if root_id is None:
        return fd
    try:
        info = os.fstat(fd)
    except OSError:
        os.close(fd)
        raise
    if (info.st_dev, info.st_ino) != tuple(root_id):
        os.close(fd)
        raise RootMoved(ROOT_MOVED_TEXT)
    return fd


def _parent_dir(root, parts, create, root_id=None):
    # Open the folder that holds parts[-1]. Returns (descriptor, None), or
    # (None, "missing" / "blocked"); the CALLER closes the descriptor.
    # Each folder is opened relative to the one before it, so a file or a
    # symlink where a folder should be is "blocked": never followed, never
    # written through. Every later step acts relative to the returned
    # descriptor, never by name from the root, so a folder swapped for a
    # symlink after this walk changes nothing: the descriptor still names
    # the folder that was checked (review round 21: a walk with lstat
    # followed by an act on the full name followed such a swap).
    # The root itself is opened by its name and checked by identity when
    # root_id is given (_open_root).
    fd = _open_root(root, root_id)
    for part in parts[:-1]:
        try:
            next_fd = _open_folder(fd, part, create)
        finally:
            os.close(fd)
        if next_fd in ("missing", "blocked"):
            return None, next_fd
        fd = next_fd
    return fd, None


def _blocked(exc):
    return exc.errno in (errno.ENOTDIR, errno.ELOOP)


def _open_folder(fd, part, create):
    # The folder `part` inside the open folder `fd`: a new descriptor, or
    # "missing" / "blocked".
    try:
        return os.open(part, _DIR_FLAGS, dir_fd=fd)
    except FileNotFoundError:
        if not create:
            return "missing"
    except OSError as exc:
        if _blocked(exc):
            return "blocked"
        raise
    os.mkdir(part, 0o755, dir_fd=fd)
    # Opened like any other: a symlink put in its place since the mkdir is
    # refused, not followed. Gone again: the error says so (os_error).
    try:
        return os.open(part, _DIR_FLAGS, dir_fd=fd)
    except OSError as exc:
        if _blocked(exc):
            return "blocked"
        raise


def _git_refusal(root, parts, writing):
    # Why this path must not be touched, or None: it is inside a git
    # directory, or (for a write) creating it would make one.
    inside = git_dir_ancestor(root, parts)
    # The folders are not named: this program also runs on the box, where
    # no display form exists, and a name read from disk could hold a line
    # break. The caller names the path it asked about (review round 7).
    if inside is not None:
        return "the path is inside a git directory"
    if writing:
        planted = git_dir_planted_by(root, parts)
        if planted is not None:
            return ("writing it would make a folder on its way a git directory "
                    "(HEAD with objects/ and refs/), which git would then use")
    return None


def _stat_at(parent, name):
    # What `name` in the open folder `parent` is, never following it.
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        return {"t": "missing"}
    mode = info.st_mode
    if stat.S_ISLNK(mode):
        try:
            return {"t": "link", "target": os.readlink(os.fsencode(name), dir_fd=parent)}
        except FileNotFoundError:
            return {"t": "missing"}      # removed since the look above
        except OSError as exc:
            if exc.errno != errno.EINVAL:
                raise
            # No longer a symlink, but something IS there now: "other",
            # never "missing", which callers read as "nothing to lose".
            return {"t": "other"}
    if stat.S_ISREG(mode):
        found = {"t": "file", "size": info.st_size, "x": bool(mode & 0o111)}
        if not os.access(name, os.R_OK, dir_fd=parent):
            found["closed"] = True
        return found
    if stat.S_ISDIR(mode):
        return {"t": "dir", "has_git": _has_git_entry(parent, name)}
    return {"t": "other"}


def _has_git_entry(parent, name):
    # Does the folder `name` hold a ".git" of any kind (a folder, a gitfile,
    # a symlink)? The folder is opened with O_NOFOLLOW like every other.
    # Any error answers False, as the os.path.lexists used here before did.
    try:
        fd = os.open(name, _DIR_FLAGS, dir_fd=parent)
    except OSError:
        return False
    try:
        os.stat(".git", dir_fd=fd, follow_symlinks=False)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def op_stat(root, paths, root_id=None):
    # Each answer also carries "git_dir": the root-relative git directory
    # the path is in (or is), when there is one.
    # The folder of one path stays open for the next one: a long list comes
    # folder by folder, and walking to it again took most of the time.
    out = []
    cache = {}
    folder, parent = None, None
    try:
        for rel in paths:
            try:
                parts = _parts(rel)
            except ValueError as exc:
                out.append({"t": "invalid", "detail": str(exc)})
                continue
            try:
                if parent is None or parts[:-1] != folder:
                    if parent is not None:
                        os.close(parent)
                        parent = None
                    folder = parts[:-1]
                    parent, why = _parent_dir(root, parts, False, root_id)
                item = {"t": why} if parent is None else _stat_at(parent, parts[-1])
            except PermissionError:
                item = {"t": "closed"}      # a folder on the way may not be entered
            inside = git_dir_ancestor(root, parts, cache)
            if inside is not None:
                item["git_dir"] = inside
            out.append(item)
    finally:
        if parent is not None:
            os.close(parent)
    return out


def _write_one(root, rel, data, mode, replace, touched, root_id=None):
    # touched[0] turns True right AFTER the first step that changed the
    # target succeeded, so a failure can say whether the file may have
    # changed. unlink, symlink and open each change all or nothing: one
    # that fails (EACCES, EPERM, EROFS) changed nothing, and the result is
    # then a plain failure (review round 4, conf7/conf17).
    parts = _parts(rel)
    if _has_git_part(parts):
        return {"ok": False, "error": "refused", "detail": "the path has a .git component"}
    why_not = _git_refusal(root, parts, True)
    if why_not is not None:
        return {"ok": False, "error": "refused", "detail": why_not}
    parent, why = _parent_dir(root, parts, True, root_id)
    if parent is None:
        return {"ok": False, "error": "blocked",
                "detail": "a parent path component is a file or a symlink"}
    try:
        return _write_at(parent, parts[-1], data, mode, replace, touched)
    finally:
        os.close(parent)


def _write_at(parent, name, data, mode, replace, touched):
    # Every step is relative to the open folder `parent` (see _parent_dir).
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        info = None
    if info is not None:
        if stat.S_ISDIR(info.st_mode):
            return {"ok": False, "error": "is_directory", "detail": "the path is a directory"}
        if replace:
            os.unlink(name, dir_fd=parent)  # a file or a symlink itself; never its target
            touched[0] = True        # the old file is gone from here on
            info = None
        elif stat.S_ISLNK(info.st_mode):
            return {"ok": False, "error": "symlink", "detail": "the path is a symlink"}
        elif not stat.S_ISREG(info.st_mode):
            return {"ok": False, "error": "not_regular", "detail": "the path is not a regular file"}
    if mode == "120000":
        os.symlink(data, os.fsencode(name), dir_fd=parent)
        return {"ok": True}
    if info is None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    else:
        flags = os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW
    fd = os.open(name, flags, 0o644, dir_fd=parent)
    # The open created the file or truncated it: a failure from here on
    # (a full disk, a failed chmod) may have left it changed.
    touched[0] = True
    try:
        view = memoryview(data)
        while len(view):
            written = os.write(fd, view)
            view = view[written:]
        if mode == "100755":
            os.fchmod(fd, 0o755)
        elif mode == "100644":
            os.fchmod(fd, 0o644)
    finally:
        os.close(fd)
    return {"ok": True}


def op_write(root, entries, replace, root_id=None):
    results = []
    for entry in entries:
        touched = [False]
        try:
            results.append(_write_one(root, entry["path"], entry["data"],
                                      entry.get("mode"), replace, touched, root_id))
        except (OSError, ValueError) as exc:
            # changed False: the error came before any step that changed the
            # file had succeeded (a refused open or unlink changes nothing).
            results.append({"ok": False, "error": "os_error", "detail": str(exc),
                            "changed": touched[0]})
    return results


def op_unlink(root, paths, root_id=None):
    results = []
    for rel in paths:
        try:
            parts = _parts(rel)
            if _has_git_part(parts):
                results.append({"ok": False, "error": "refused",
                                "detail": "the path has a .git component"})
                continue
            why_not = _git_refusal(root, parts, False)
            if why_not is not None:
                results.append({"ok": False, "error": "refused", "detail": why_not})
                continue
            parent, why = _parent_dir(root, parts, False, root_id)
            if parent is None:
                if why == "missing":
                    results.append({"ok": True, "already_gone": True})
                else:
                    results.append({"ok": False, "error": "blocked",
                                    "detail": "a parent path component is a file or a symlink"})
                continue
            try:
                results.append(_unlink_at(parent, parts[-1]))
            finally:
                os.close(parent)
        except (OSError, ValueError) as exc:
            results.append({"ok": False, "error": "os_error", "detail": str(exc)})
    return results


def _unlink_at(parent, name):
    # Relative to the open folder `parent` (see _parent_dir).
    try:
        info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return {"ok": True, "already_gone": True}
    if stat.S_ISDIR(info.st_mode):
        return {"ok": False, "error": "is_directory", "detail": "the path is a directory"}
    os.unlink(name, dir_fd=parent)   # a file or a symlink itself; never its target
    return {"ok": True}


def op_rmdirs(root, dirs, root_id=None):
    # Remove directories left empty, deepest first, walking up to (never
    # including) the root. A non-empty directory simply stops the walk.
    removed = []
    for rel in sorted(set(dirs), key=lambda r: -r.count("/")):
        try:
            parts = _parts(rel)
        except ValueError:
            continue
        while parts:
            if git_dir_ancestor(root, parts) is not None:
                break            # never anything inside a git directory
            try:
                parent, why = _parent_dir(root, parts, False, root_id)
            except OSError:
                break
            if parent is None:
                break            # a folder on the way is missing, a file or a symlink
            try:
                # rmdir never follows a symlink in the last place (ENOTDIR),
                # and refuses a file or a folder that is not empty.
                os.rmdir(parts[-1], dir_fd=parent)
            except OSError:
                break
            finally:
                os.close(parent)
            removed.append("/".join(parts))
            parts = parts[:-1]
    return removed


def main():
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    op = request["op"]
    root = request["root"]
    if op == "stat":
        results = op_stat(root, request["paths"])
        for item in results:
            if "target" in item:
                item["target"] = item["target"].hex()
    elif op == "write":
        entries = [{"path": e["path"], "data": base64.b64decode(e["data"]),
                    "mode": e.get("mode")} for e in request["entries"]]
        results = op_write(root, entries, bool(request["replace"]))
    elif op == "unlink":
        results = op_unlink(root, request["paths"])
    elif op == "rmdirs":
        results = op_rmdirs(root, request["dirs"])
    else:
        sys.stderr.write("unknown op %r\n" % (op,))
        sys.exit(2)
    sys.stdout.write(json.dumps({"results": results}))


if __name__ == "__main__":
    main()
'''

# The same program, compiled once for in-process use by local workspaces.
# exec of a constant string we wrote, not of anything a model supplied.
_LOCAL_FS_OPS: dict = {"__name__": "manifold_harness_fs_ops"}
exec(compile(FS_OPS_PROGRAM, "<manifold harness fs ops>", "exec"), _LOCAL_FS_OPS)


# -- the local root, pinned by identity (review round 23) -------------------------------

# Why a local root may not be used, as a clause after its name: the file
# program's own wording, so every tool says the same thing.
ROOT_MOVED_CLAUSE = "it " + _LOCAL_FS_OPS["ROOT_MOVED_WHY"]


def _identity_without_links(root: str) -> tuple[tuple[int, int] | None, str | None]:
    """((st_dev, st_ino), None) of the folder `root` names, reached from "/"
    one folder at a time with O_NOFOLLOW, or (None, why) as a clause.

    A symlink anywhere on the path refuses (ELOOP, or ENOTDIR on macOS)
    instead of being followed, so the folder found is the one at the
    validated real path itself, not wherever a link pointed at that
    moment. Resolving the path instead (os.path.realpath) followed such a
    link and kept its target (review round 23, confirmed[2])."""
    parts = root.split("/")[1:]
    if (not root.startswith("/") or "\x00" in root
            or any(p in ("", ".", "..") for p in parts)):
        return None, "it is not the absolute real path of a folder"
    flags = _LOCAL_FS_OPS["_DIR_FLAGS"]
    try:
        fd = os.open("/", flags)
        try:
            for part in parts:
                next_fd = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = next_fd
            info = os.fstat(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return None, ROOT_MOVED_CLAUSE
        return None, (f"it could not be opened to check that it is the folder this "
                      f"session was opened on ({exc.strerror or exc})")
    return (info.st_dev, info.st_ino), None


class RootPin:
    """The identity (st_dev, st_ino) of a LOCAL workspace root, taken once and
    then fixed for the life of the adapter (review round 23).

    A container of a Docker session on an enclosing root can replace this
    root, or a folder above it, with a symlink, or rename another folder
    into its place. So the root is never trusted by its name: every
    host-side use compares with this identity. The file program compares
    the descriptor it opened (_open_root), so what it checks is what it
    uses; a use that can only pass a name on (a command's cwd, docker's
    --mount, git) checks the name just before (`problem`).

    Taken on first use, never by resolving the path (_identity_without_links).
    The runtime asks right after it opens a new session's workspace; after
    a restart, the first use takes it. A failed attempt records nothing and
    is tried again next time, so a root put back works again.

    One change is accepted after that (review round 24): the same folder on
    a volume that was mounted again. macOS numbers a volume's device when
    it is mounted, so an external drive, a disk image or a network share
    that comes back gets a new st_dev while its folders keep their inodes;
    the pin refused such a root for the life of the process. So when the
    name no longer matches, the stored path is walked again from "/"
    without following any link, and a real folder with the SAME inode on
    ANOTHER device is taken as the pinned folder remounted (_after_remount).
    Everything else stays refused: a folder moved or re-created on the same
    volume has another inode, and a symlink is never walked through."""

    def __init__(self, root: str):
        self.root = root
        self._identity: tuple[int, int] | None = None
        # container_argv asks from a worker thread, the adapter from the loop.
        self._lock = threading.Lock()

    def _pinned(self) -> tuple[tuple[int, int] | None, str | None]:
        with self._lock:
            if self._identity is None:
                identity, why = _identity_without_links(self.root)
                if identity is None:
                    return None, why
                self._identity = identity
            return self._identity, None

    def _after_remount(self, identity: tuple[int, int]) -> tuple[int, int]:
        """The pin to use now: `identity`, or the identity of the same folder
        on its volume's new mount (taken as the pin from then on).

        Only a mismatch costs a walk: a plain stat that agrees with the pin
        returns at once. That stat follows links, so it decides nothing on
        its own: every use still compares with the pin returned here (the
        file program on its open descriptor). A pin that cannot be
        re-taken is returned unchanged, and the use refuses as before.

        Why a new device with the same inode is safe to accept: a different
        device at this path means another volume is mounted on it or above
        it. A container cannot mount anything on the host, and a folder it
        renames stays on its own volume (rename never crosses one), so it
        keeps that volume's device and has another inode. A host process
        that can mount a volume here already acts as this user on the host.
        The one way left for a container is to rename a folder that holds
        some OTHER volume's mount point into place, when that volume's
        folder there happens to have the pinned inode number (a volume's
        own top folder has the same number on every volume). What the
        session then uses is still inside that container's enclosing
        folder, and no link is ever followed out of it."""
        try:
            info = os.stat(self.root)
        except OSError:
            return identity              # gone: the use refuses
        if (info.st_dev, info.st_ino) == identity:
            return identity
        with self._lock:
            if self._identity != identity:
                return self._identity    # another thread re-took it meanwhile
            now, _why = _identity_without_links(self.root)
            if now is not None and now[1] == identity[1] and now[0] != identity[0]:
                self._identity = now
            return self._identity

    def identity(self) -> tuple[int, int]:
        """The pinned identity (WorkspaceUnavailable when it cannot be taken),
        re-taken after a remount (_after_remount)."""
        identity, why = self._pinned()
        if identity is None:
            raise WorkspaceUnavailable(f"{display_name(self.root)}: {why}; nothing was done")
        return self._after_remount(identity)

    def problem(self) -> str | None:
        """Why the root's NAME does not lead to the pinned folder right now
        (a clause), or None. A check by name, then a use by name: it narrows
        the window for the uses that cannot be given a descriptor; Docker
        mounts make it sound by holding the root (_SandboxRoots)."""
        identity, why = self._pinned()
        if identity is None:
            return why
        identity = self._after_remount(identity)
        try:
            real = os.path.realpath(self.root, strict=True)
            info = os.stat(self.root)
        except OSError:
            return ROOT_MOVED_CLAUSE
        if real != self.root or (info.st_dev, info.st_ino) != identity:
            return ROOT_MOVED_CLAUSE
        return None


def _own_pin(given: RootPin | None, root: str) -> RootPin:
    """`given` (a fork's parent's pin), or a new pin for `root`. A pin of
    another folder would check the wrong folder, so it is refused."""
    if given is None:
        return RootPin(root)
    if given.root != root:
        raise ValueError(f"a RootPin of {given.root!r} cannot pin {root!r}")
    return given


def open_local_root(root: str, root_id: tuple[int, int]) -> int:
    """A descriptor of the local root `root`, which must BE the folder whose
    identity is `root_id` (RootMoved, an OSError, otherwise): for code that
    walks from the root itself, as the checkpoint snapshot copy does. The
    caller closes it."""
    return _LOCAL_FS_OPS["_open_root"](root, root_id)


def _read_in_root(root: str, real: str, max_bytes: int,
                  root_id: tuple[int, int] | None = None) -> tuple[bytes, int]:
    """Read the regular file at `real` (a resolved path inside `root`),
    reaching it from the root one folder at a time with O_NOFOLLOW, the
    program's own walk. Opening `real` by name would follow a folder
    swapped for a symlink after it was resolved (review round 21); `real`
    has no symlink in it, so the walk finds the same file unless something
    changed it since. With `root_id`, the root opened must be that folder
    (RootMoved otherwise; review round 23)."""
    parts = _LOCAL_FS_OPS["_parts"](posixpath.relpath(real, root))
    parent, why = _LOCAL_FS_OPS["_parent_dir"](root, parts, False, root_id)
    if why == "missing":
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
    if parent is None:
        raise OSError(errno.ELOOP, "a folder on its path is now a symlink or a "
                                   "file, which is not followed")
    try:
        fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=parent)
    finally:
        os.close(parent)
    return _read_open_file(fd, real, max_bytes)


# -- the remote path resolver (DESIGN 5.2 + 20.14) ------------------------------------

# ONE lookup of "where does this path lead, and what is there?", for this
# machine and for a GPU box (plain Python 3.6+ source, like the git rules
# above: os.path.realpath has no strict mode before 3.10).
#
# Why not os.path.realpath: it treats every lookup that FAILS as "not a
# symlink" and carries on. An absolute path longer than PATH_MAX fails that
# way (ENAMETOOLONG), so a symlink 1,000 characters deep came back
# "inside the workspace, not a link", while the command, which runs in the
# root and names the same file by a shorter RELATIVE path, followed the
# link out of the workspace unasked (review round 25, confirmed[1]). A
# folder that cannot be searched (EACCES) fails the same way.
#
# So the walk here keeps the two answers apart. "Nothing has that name"
# (ENOENT, or ENOTDIR below a plain file) is an answer: nothing below a
# missing name exists, so nothing below it can be a symlink. Any other
# failure is "could not look": the path is then UNRESOLVED, and the reason
# is the system's own words for the first failure. Nobody may treat an
# unresolved path as inside the workspace (PathFacts.unresolved).
#
# Two more ways a path is unresolved though no lookup failed (review round
# 26; both are explained at real_path): it follows a symlink and passes
# through /proc or /dev, or its batch of lookups ran out of budget.
PATH_LOOKUP_SOURCE = r'''
import errno
import os
import stat

# The most symlinks one path may pass through. The kernel gives up (ELOOP)
# after 40 on Linux and 32 on macOS, so nothing can be read through a
# longer chain; a loop ends here too.
LOOKUP_MAX_LINKS = 40
# The most names ONE batch of lookups (new_lookups: one command's operands)
# may pass through in all: every name between the slashes of every path,
# and the names of a symlink's target every time the link is passed,
# because the kernel walks the target every time. Past it the batch
# answers nothing more: the rest of its paths are unresolved, so the
# command asks. An ordinary command is nowhere near it (300 operands
# twelve folders deep pass about 6,000 names), and no single path the
# kernel would accept can reach it (the path and at most 40 symlink
# targets, each at most PATH_MAX = 4,096 characters: under 170,000 names
# even if every character were a slash). A hard cap, so that no
# arrangement of long symlinks can keep one batch busy for long (review
# round 26, confirmed[3]).
LOOKUP_MAX_STEPS = 200000
_NOT_THERE = (errno.ENOENT, errno.ENOTDIR)
# Why a path is unresolved when nothing failed (see real_path).
LOOKUP_PROC_OR_DEV = ("it follows a symlink and passes through /proc or /dev, "
                      "whose names lead somewhere different for each process")
LOOKUP_OVER_BUDGET = ("looking it up passed the limit of %d names, symlink "
                      "targets included, that Manifold follows for one "
                      "request" % LOOKUP_MAX_STEPS)


def new_lookups():
    # What one batch of lookups shares: where each symlink it has walked
    # leads ("links": the link's real location -> (where it leads, the
    # links that passed through, the names that passed through)), and the
    # names it may still pass through ("left").
    return {"links": {}, "left": LOOKUP_MAX_STEPS}


def real_path(path, shared=None):
    # (real, why): `path` with every symlink followed, one name at a time
    # from "/", as the kernel resolves it. `why` is None when every lookup
    # on the way answered; otherwise the reason the path is not known, and
    # `real` is then only as far as could be told (never to be trusted).
    # A missing name is kept as text and the walk goes on, as
    # os.path.realpath does, so a path to a file not yet created resolves.
    #
    # A symlink's target is walked once in one batch (`shared`). Met again,
    # the link costs one lstat and leads where it led before; it still
    # counts, toward the link limit and the batch's budget, everything its
    # target counted, so "too many links" means what it means to the
    # kernel. Nothing is remembered from a walk in which anything failed.
    #
    # /proc and /dev (review round 26, confirmed[1]): names there mean
    # something different to each process that opens them
    # (/proc/self/cwd is the working folder of whoever asks). This walk
    # never runs in the command's process, so a symlink followed there
    # shows where the name leads for the WRONG process. The dangerous case
    # is a link INSIDE the workspace whose target goes through one
    # (`a -> /proc/self/cwd/<the root's own path>/b`): the walk lands on
    # an ordinary file and the command somewhere else. So a path whose
    # resolution both follows a symlink and passes through /proc or /dev,
    # in either order, is unresolved. With no symlink followed the path is
    # plain names, the same for every process.
    if shared is None:
        shared = new_lookups()
    known = shared["links"]
    if not path.startswith("/"):
        path = os.path.join(os.getcwd(), path)
    todo = path.split("/")
    todo.reverse()                  # the next name to look up is the last item
    done = "/"                      # the real path so far: no symlink in it
    links = 0
    special = False                 # has `done` been in /proc or /dev?
    why = None
    while True:
        # Every value `done` takes is seen here once, before anything
        # below remembers a link.
        if done.startswith(("/proc/", "/dev/")) or done in ("/proc", "/dev"):
            special = True
        if special and links and why is None:
            why = LOOKUP_PROC_OR_DEV
        if not todo:
            break
        name = todo.pop()
        if isinstance(name, tuple):
            # Every name of a link's target has been walked: `done` is
            # where that link leads.
            link, links_before, left_before = name
            if why is None:
                known[link] = (done, links - links_before, left_before - shared["left"])
            continue
        # Every name counts toward the budget, "." and ".." too: the cap
        # is on the work, whatever the names are.
        if shared["left"] <= 0:
            if why is None:
                why = LOOKUP_OVER_BUDGET
            break
        shared["left"] -= 1
        if name in ("", "."):
            continue
        if name == "..":
            done = os.path.dirname(done)
            continue
        step = os.path.join(done, name)
        target = None
        led = None                  # where a link already walked leads
        links_before = links
        try:
            if stat.S_ISLNK(os.lstat(step).st_mode):
                seen = known.get(step)
                links += 1 if seen is None else seen[1]
                if links > LOOKUP_MAX_LINKS:
                    raise OSError(errno.ELOOP, os.strerror(errno.ELOOP))
                if seen is None:
                    target = os.readlink(step) or None      # "" names nothing
                else:
                    led = seen[0]
                    shared["left"] -= seen[2]
        except OSError as exc:
            if exc.errno not in _NOT_THERE and why is None:
                why = exc.strerror or "the lookup failed"
        if led is not None:
            done = led
            continue
        if target is None:
            done = step             # a plain name, a missing one, or unknown
            continue
        todo.append((step, links_before, shared["left"]))
        if target.startswith("/"):
            done = "/"
        todo.extend(reversed(target.split("/")))
    return done, why


def path_lookup(path, shared=None):
    # [real, exists, is_link, is_dir, is_file, unresolved] for one absolute
    # path. `unresolved` is None, or why the path is not known (real_path,
    # or the kernel's own answer for the path as written: a path can be
    # too long as text though every step of it is short). `shared`: the
    # batch this lookup belongs to (new_lookups); None for one of its own.
    if shared is None:
        shared = new_lookups()
    real, why = real_path(path, shared)
    found = [None, None]
    if shared["left"] <= 0:
        # The budget ended with this path: nothing more is looked up, and
        # nothing about it is claimed.
        if why is None:
            why = LOOKUP_OVER_BUDGET
    else:
        for place, look in enumerate((os.lstat, os.stat)):
            try:
                found[place] = look(path).st_mode
            except OSError as exc:
                if exc.errno not in _NOT_THERE and why is None:
                    why = exc.strerror or "the lookup failed"
    lst, st = found
    return [real, lst is not None,
            bool(lst is not None and stat.S_ISLNK(lst)),
            bool(st is not None and stat.S_ISDIR(st)),
            bool(st is not None and stat.S_ISREG(st)),
            why]
'''

_LOCAL_PATH_LOOKUP: dict = {"__name__": "manifold_harness_path_lookup"}
exec(compile(PATH_LOOKUP_SOURCE, "<manifold harness path lookup>", "exec"),
     _LOCAL_PATH_LOOKUP)
# PathFacts.unresolved for a path that follows a symlink and passes through
# /proc or /dev (the same words from this machine and from a GPU box, which
# runs the same source): judge_operands gives it the /proc-or-/dev card.
LOOKUP_PROC_OR_DEV: str = _LOCAL_PATH_LOOKUP["LOOKUP_PROC_OR_DEV"]

_RESOLVE_PROGRAM_HEAD = "import json, os, stat, sys\n"
_RESOLVE_PROGRAM_BODY = """out = []
CACHE = {}
TO_WALK = []                    # (index, folder): walked after the loop
ROOT_GIT = None if ROOT is None else git_dir_at_or_above(ROOT)
SHARED = new_lookups()          # one batch: one budget, each link walked once
for index, p in enumerate(P):
    real, exists, is_link, is_dir, is_file, unresolved = path_lookup(p, SHARED)
    git_dir = plants = holds = None
    if ROOT is not None and (real == ROOT or real.startswith(ROOT.rstrip("/") + "/")):
        rel = os.path.relpath(real, ROOT)
        parts = [] if rel == "." else rel.split("/")
        inside = git_dir_ancestor(ROOT, parts, CACHE)
        planted = git_dir_planted_by(ROOT, parts) if parts else None
        git_dir = "" if inside is None else os.path.join(ROOT, inside)
        if ROOT_GIT is not None:
            git_dir = ROOT_GIT
        plants = "" if planted is None else os.path.normpath(os.path.join(ROOT, planted))
        if index in WALK:
            if git_dir:
                holds = True
            elif not is_dir:
                holds = False
            else:
                TO_WALK.append((index, real))
    out.append([real, exists, is_link, is_dir, is_file,
                git_dir, plants, holds, unresolved])
# Every walk shares ONE budget (holds_git_dirs): a few seconds in all,
# far inside the resolver's own timeout.
ANSWERS = holds_git_dirs([real for _, real in TO_WALK], WALK_MAX, WALK_SECONDS)
for (index, _), answer in zip(TO_WALK, ANSWERS):
    out[index][7] = answer
sys.stdout.write("J" + json.dumps(out))
"""

# The shell fallback's git-dir check (no python3 on the box): for a real
# path `$r` at or below the root `$R`, walks from the FILESYSTEM root to
# `$r`, one folder at a time, and sets `$g` to the first folder named .git
# (any case) or shaped like a git dir. Starting above the workspace root
# covers a root that is, or lies inside, a git directory
# (git_dir_at_or_above). Whether a write would plant one is not worked out
# here (the box cannot write files without python3 anyway): PLANT_UNKNOWN.
# Nor is the walk for a recursive read (holds_git_dirs): that answer is
# WALK_UNAVAILABLE, which asks.
_RESOLVE_FALLBACK_GIT = (
    '  g=\n'
    '  case $r in "$R"|"$R"/*)\n'
    '    rest=${r#/}; c=\n'
    '    while [ -n "$rest" ]; do\n'
    '      n=${rest%%/*}; if [ "$n" = "$rest" ]; then rest=; else rest=${rest#*/}; fi\n'
    '      c=$c/$n\n'
    '      case $n in [.][gG][iI][tT]) g=$c; break;; esac\n'
    '      if [ ! -d "$c" ] || [ -L "$c" ]; then break; fi\n'
    '      if { [ -e "$c/HEAD" ] || [ -L "$c/HEAD" ]; } && '
    '{ { { [ -e "$c/objects" ] || [ -L "$c/objects" ]; } && '
    '{ [ -e "$c/refs" ] || [ -L "$c/refs" ]; }; } || '
    '[ -e "$c/commondir" ] || [ -L "$c/commondir" ]; }; then g=$c; break; fi\n'
    '    done;;\n'
    '  esac\n'
)


def remote_resolve_script(paths: list[str], *, python: str = "python3",
                          root: str | None = None,
                          walk: Iterable[int] = ()) -> str:
    """One bash script that prints the real path and type of each path,
    and, when `root` is given, the git-dir facts of PathFacts. `walk`
    holds the indexes of the paths that start a recursive read: for those
    it also answers PathFacts.holds_git_dir, in the same round trip.

    The paths reach the Python program only as ONE json.dumps literal
    (`P = json.loads(<literal>)`), never raw inside program text or a
    heredoc, so a name containing quotes, newlines or `PY` cannot end the
    program early. Without python3 it falls back to `realpath -m`, each
    path shlex-quoted.
    """
    literal = json.dumps(json.dumps(list(paths)))
    program = (_RESOLVE_PROGRAM_HEAD + GIT_DIR_RULES_SOURCE + PATH_LOOKUP_SOURCE
               + "P = json.loads(" + literal + ")\n"
               + "ROOT = json.loads(" + json.dumps(json.dumps(root)) + ")\n"
               + f"WALK = frozenset({sorted(int(i) for i in walk)!r})\n"
               + f"WALK_MAX = {int(HOLDS_GIT_DIR_MAX_DIRS)}\n"
               + f"WALK_SECONDS = {float(HOLDS_GIT_DIR_SECONDS)!r}\n"
               + _RESOLVE_PROGRAM_BODY)
    quoted = " ".join(shlex.quote(p) for p in paths)
    fallback = (
        "printf N\n"
        # No trailing "/": the root "/" (validate_remote_root asks about
        # every folder above the wanted root) is then the empty prefix.
        f"R={shlex.quote((root or '').rstrip('/'))}\n"
        f"for p in {quoted}; do\n"
        '  r=$(realpath -m -- "$p") || exit 3\n'
        # `realpath -m` skips a name it could not look up (too long, no
        # permission) as if it were no symlink. `-ef` asks the kernel: do
        # the path as asked and the answer name the SAME file? Only then is
        # the answer believed (u=0). A path the kernel cannot reach gets
        # u=1: missing or failed, the shell cannot tell which.
        "  e=0; l=0; d=0; f=0; u=1\n"
        '  if [ -e "$p" ] && [ "$p" -ef "$r" ]; then u=0; fi\n'
        # A path that follows ANY symlink gets u=2 (review round 26,
        # confirmed[1]). The shell cannot read where a link's target leads
        # one name at a time, so it cannot tell a link through
        # /proc/self/cwd, which means this shell's folder here and the
        # command's folder there, from any other link (real_path can, with
        # python3). The kernel follows a symlink on the way to `$p` only
        # if some leading part of `$p`, exactly as written, IS one: each
        # such part is tested, the whole path last. (`-L` on a part ending
        # in ".." is false, which is right: ".." is never a link.)
        '  s=0; rest=$p; c=\n'
        '  case $p in /*) ;; *) s=1;; esac\n'
        '  while [ -n "$rest" ]; do\n'
        '    n=${rest%%/*}; if [ "$n" = "$rest" ]; then rest=; else rest=${rest#*/}; fi\n'
        '    if [ -z "$n" ]; then continue; fi\n'
        '    c=$c/$n\n'
        '    if [ -L "$c" ]; then s=1; break; fi\n'
        '  done\n'
        '  if [ "$s" = 1 ]; then u=2; fi\n'
        '  if [ -e "$p" ] || [ -L "$p" ]; then e=1; fi\n'
        '  if [ -L "$p" ]; then l=1; fi\n'
        '  if [ -d "$p" ]; then d=1; fi\n'
        '  if [ -f "$p" ]; then f=1; fi\n'
        + (_RESOLVE_FALLBACK_GIT if root else "  g=\n")
        + "  printf '%s\\0%s%s%s%s%s\\0%s\\0' \"$r\" \"$e\" \"$l\" \"$d\" \"$f\" \"$u\" \"$g\"\n"
        "done\n"
    )
    py = shlex.quote(python)
    # -I (isolated): no current directory or script directory on sys.path,
    # and every PYTHON* variable and the user site-packages ignored, so
    # nothing a model wrote can be imported in place of json or os.
    return (f"if command -v {py} >/dev/null 2>&1; then\n"
            f"  exec {py} -I -c {shlex.quote(program)}\n"
            f"fi\n" + fallback)


# -- jail rules (DESIGN 5.2 + 20.2) ----------------------------------------------------


@dataclass(frozen=True)
class PathFacts:
    """What the target host says about one path."""

    requested: str     # the absolute path as asked for (joined, not normalised)
    real: str          # its real path (symlinks followed)
    exists: bool       # anything at the path itself (a dangling link counts)
    is_link: bool      # the final component is a symlink
    is_dir: bool       # it is (or points at) a directory
    is_file: bool      # it is (or points at) a regular file
    # The in-root git directory `real` is in (or is): the real path of the
    # first folder below the root on the way that is named .git (any case)
    # or shaped like a git dir. None: none (or `real` is outside the root).
    git_dir: str | None = None
    # A write creating `real` would give this folder (a real path, the root
    # included) git's shape. None: it would not. PLANT_UNKNOWN: the box
    # could not check (no python3), which a write treats as a refusal.
    plants: str | None = None
    # Only when the caller asked for the walk (a recursive read starts
    # here, inside the root): True when `real` is in a git directory or
    # holds one anywhere below it (holds_git_dirs). False: it holds none.
    # None: not asked, or the bounded walk stopped before it could tell.
    # WALK_UNAVAILABLE: the box cannot walk (no python3). judge_operands
    # keeps the three "not False" answers apart so the card says which.
    holds_git_dir: bool | str | None = None
    # None: every lookup behind these facts answered. Otherwise WHY the
    # path could not be looked up (the system's words: "File name too
    # long", "Permission denied", ...; LOOKUP_UNCHECKED from a box without
    # python3). `real` and the flags above are then NOT known, and "could
    # not look" is never read as "not a link" or "inside the workspace":
    # the jail refuses the path and a shell command naming it asks (review
    # round 25, confirmed[1]).
    unresolved: str | None = None

    def inside_git_dir(self) -> str | None:
        """THE answer to "is this path in a git directory?", for every jail
        check (review round 5, class A: each round had added its own test
        and some checks kept the old one). The git directory's path, or
        None.

        Two parts, both the shared rule (GIT_DIR_RULES_SOURCE):
        - `git_dir`: worked out where the files are, along the REAL path: a
          folder named `.git` in any letter case, or shaped like a git
          directory, the workspace root and the folders above it included.
          The repository's own git dir always has that shape, whatever its
          name or spelling, so no separate list of "the repository's git
          dirs" is consulted.
        - the name rule on the path AS ASKED FOR: `x/.git/y` where `.git`
          is a symlink to an ordinary folder is still refused.
        """
        if self.git_dir is not None:
            return self.git_dir
        parts = self.requested.split("/")
        for depth, part in enumerate(parts):
            if _LOCAL_GIT_RULES["is_git_dir_name"](part):
                return "/".join(parts[:depth + 1])
        return None


PLANT_UNKNOWN = "?"
# PathFacts.unresolved from a box without python3. Its shell fallback can
# only say whether the kernel reaches the same file by the path as asked
# and by the answer `realpath -m` gave; when it does not (the path is
# missing, or a lookup failed) it cannot tell which.
LOOKUP_UNCHECKED = ("it does not exist or could not be looked up, and the "
                    "instance has no python3 to tell which")
# PathFacts.unresolved from a box without python3 for a path that follows a
# symlink: its shell fallback cannot check where the link's own path leads
# (through /proc or /dev, say), so it believes no path through one.
LOOKUP_LINK_UNCHECKED = ("it passes through a symlink, and the instance has no "
                         "python3 to check where the link leads")
# PathFacts.holds_git_dir from a box without python3: the shell fallback
# cannot walk a tree, so whether a recursive read meets a git dir is unknown.
WALK_UNAVAILABLE = "walk_unavailable"

# Bounds on the walk that looks for a git directory below the start of a
# recursive read (holds_git_dirs). Measured on this project (2026-12, an
# SSD): about 30 microseconds a folder, so a 2,400-folder node_modules
# takes 70 ms and the cap is reached in roughly 0.6 s. Past either bound
# the command asks. A `grep -r` over that many folders takes far longer
# than the walk.
HOLDS_GIT_DIR_MAX_DIRS = 20_000
HOLDS_GIT_DIR_SECONDS = 2.0
# Both bounds are for ONE command: all its recursive operands share them
# (review round 8).

# The GPU box's path resolver: one round trip that resolves every operand
# of a command and runs its walks (whose budget above is far inside this).
RESOLVE_TIMEOUT_SECONDS = 60.0


def _git_facts(root: str, real: str, cache: dict | None = None,
               root_git: str | None = None) -> tuple[str | None, str | None]:
    """(git_dir, plants) for PathFacts, on this machine. `root_git` is
    git_dir_at_or_above(root): when the root itself is in a git directory,
    so is every path in it."""
    if not is_within(real, root):
        return None, None
    rel = posixpath.relpath(real, root)
    parts = [] if rel == "." else rel.split("/")
    inside = _LOCAL_GIT_RULES["git_dir_ancestor"](root, parts, cache)
    planted = _LOCAL_GIT_RULES["git_dir_planted_by"](root, parts) if parts else None
    git_dir = None if inside is None else posixpath.join(root, inside)
    return (root_git or git_dir,
            None if planted is None else posixpath.normpath(posixpath.join(root, planted)))


def has_git_component(path: str) -> bool:
    """Any component equal to `.git` in any letter case (the name half of
    the shared rule; jail checks use PathFacts.inside_git_dir)."""
    return any(_LOCAL_GIT_RULES["is_git_dir_name"](part) for part in path.split("/"))


def dotdot_after(joined: str) -> list[str]:
    """For an absolute path, the folders a `..` in it steps back out of:
    each is the path, with `.` and `..` already removed as text, that
    stands right before one `..`. Empty when the path has no `..`.

    Why they matter (two_readings): `link/..` is the folder holding `link`
    to bash's cd, which moves by text, and the parent of link's TARGET to
    the kernel, which a program opening the path asks."""
    stack: list[str] = []
    before: list[str] = []
    for part in joined.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if stack:
                before.append("/" + "/".join(stack))
                stack.pop()
            continue
        stack.append(part)
    return before


def is_within(path: str, root: str) -> bool:
    """`path` is `root` or below it (both absolute and normalised)."""
    if path == root:
        return True
    prefix = root if root.endswith("/") else root + "/"
    return path.startswith(prefix)


def root_allowed(path: str, allowed_roots: Iterable[str]) -> bool:
    """An allowed root ending in "/" admits only paths strictly below it
    (`/lambda/nfs/` admits `/lambda/nfs/<fs>`, never `/lambda/nfs`); one
    without admits itself and everything below."""
    for allowed in allowed_roots:
        if allowed.endswith("/"):
            if path.startswith(allowed) and len(path) > len(allowed):
                return True
        elif is_within(path, allowed):
            return True
    return False


def _join(base: str, path: str) -> str:
    if not isinstance(path, str):
        raise PathEscape("a path must be a string")
    if "\x00" in path:
        raise PathEscape("a path may not contain a NUL byte")
    return path if posixpath.isabs(path) else posixpath.join(base, path)


# Characters that make a shell operand mean something other than one
# literal path: expansion ($, ~, backtick) and globbing (a glob can expand
# to a symlink that leads out of the root).
_OPERAND_SPECIALS = ("$", "~", "`", "*", "?", "[")

# judge_operands' verdicts on one shell operand (None: fine).
OPERAND_UNCLEAR = "unclear"                 # an expansion or glob character
OPERAND_TWO_READINGS = "two_readings"       # a `..` right after a symlinked folder
OPERAND_PROC_OR_DEV = "proc_or_dev"         # a /proc or /dev name (see below)
OPERAND_UNRESOLVED = "unresolved"           # a lookup failed (PathFacts.unresolved)
OPERAND_OUTSIDE = "outside"
OPERAND_GIT_DIR = "git_dir"
# For a recursive start only (holds_git_dirs): found one below it; the
# bounded walk stopped before it could tell; the box cannot walk at all.
OPERAND_HOLDS_GIT_DIR = "holds_git_dir"
OPERAND_HOLDS_GIT_DIR_UNKNOWN = "holds_git_dir_unknown"
OPERAND_HOLDS_GIT_DIR_UNCHECKED = "holds_git_dir_unchecked"


def passes_through_proc_or_dev(joined: str) -> bool:
    """Does the absolute path `joined`, read step by step as typed, pass
    through /proc or /dev?

    Those folders hold names the kernel makes up for the process that
    opens them: /proc/self/cwd is THAT process's working folder, /dev/fd/3
    its open file. The resolver that judges an operand is never the
    command's process (it is the backend, a python3 on the box, or this
    machine for a Docker container), so its answer for such a name is
    about some other folder (review round 7). A path through them is
    outside the workspace in every ordinary case, so treating every one as
    "cannot tell" costs nothing for ordinary commands.

    `..` is taken by text here; where the kernel would read it differently
    (a `..` right after a symlink) the operand asks anyway (dotdot_after).
    `/..` is `/`, and `//proc` and `/./proc` are `/proc`.

    This test sees only the text. A path that reaches /proc or /dev
    through a SYMLINK (`a -> /proc/self/cwd/...`) is caught by the lookup
    itself (real_path, review round 26), for the same reason."""
    folders: list[str] = []
    for part in joined.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if folders:
                folders.pop()
            continue
        folders.append(part)
        if folders[0] in ("proc", "dev"):
            return True
    return False


def _walk_verdict(holds) -> str | None:
    """A recursive start's verdict from PathFacts.holds_git_dir. Only a
    walk that looked everywhere and found nothing is free."""
    if holds is False:
        return None
    if holds is True:
        return OPERAND_HOLDS_GIT_DIR
    if holds == WALK_UNAVAILABLE:
        return OPERAND_HOLDS_GIT_DIR_UNCHECKED
    return OPERAND_HOLDS_GIT_DIR_UNKNOWN


# -- glob matching for list_files ---------------------------------------------------------


# The longest glob glob_files and grep_search accept (their schemas say
# the same). Matching is bounded for any pattern, but a longer one only
# costs more time and means nothing a real search needs.
GLOB_MAX_CHARS = 1000
# The most time one listing may spend matching names against a glob.
# Generous for any real pattern over a huge repository; past it the call
# fails with an error rather than holding a worker thread for minutes.
GLOB_TIME_LIMIT_SECONDS = 20.0


# The glob rules and the "is it a plain regular file?" check, written ONCE
# as source: the local adapter runs it in-process, and the remote search
# ships the same text to the box (SEARCH_FILTER_PROGRAM), so glob_files and
# grep_search pick files by the same rules on the host and on a GPU box.
# The git directory rules come first: neither tool ever lists or searches
# anything inside a git directory, under any name (review round 4, conf15).
GLOB_RULES_SOURCE = GIT_DIR_RULES_SOURCE + r'''
import fnmatch
import os
import stat


def glob_segments(pattern):
    # (matches the file name only?, the pattern's "/"-separated segments)
    pattern = pattern.strip() or "*"
    if pattern.startswith("./"):
        pattern = pattern[2:]
    if "/" not in pattern:
        return True, (pattern,)
    segments = []
    for segment in pattern.lstrip("/").split("/"):
        if segment == "**" and segments and segments[-1] == "**":
            continue    # `**/**` means no more than `**`
        segments.append(segment)
    return False, tuple(segments)


def segments_match(patterns, parts):
    # A `**` segment stands for any number of whole directories: zero or
    # more in the middle, at least one name at the end (`src/**` is
    # everything under src). Every other segment matches exactly one name
    # with fnmatch rules. reach[j] says the segments seen so far can match
    # the first j names; each (segment, name) pair is tried at most once,
    # so the time is bounded by their product whatever the pattern holds.
    count = len(parts)
    reach = [True] + [False] * count
    for index, segment in enumerate(patterns):
        following = [False] * (count + 1)
        if segment == "**":
            first = reach.index(True)
            at_end = index == len(patterns) - 1
            for j in range(first + 1 if at_end else first, count + 1):
                following[j] = True
        else:
            for j in range(count):
                if reach[j] and fnmatch.fnmatchcase(parts[j], segment):
                    following[j + 1] = True
        if not any(following):
            return False
        reach = following
    return reach[count]


def compiled_glob_match(compiled, rel_path):
    name_only, segments = compiled
    if name_only:
        return fnmatch.fnmatchcase(rel_path.rsplit("/", 1)[-1], segments[0])
    return segments_match(segments, rel_path.split("/"))


def outside_git_dirs(root, rel_paths):
    # The paths that are not inside a git directory: no component named
    # .git in any letter case, and no folder on the way shaped like a git
    # directory. Folder answers are remembered (git_dir_ancestor's cache).
    cache = {}
    out = []
    for rel in rel_paths:
        parts = rel.split("/")
        if not rel or any(is_git_dir_name(p) for p in parts):
            continue
        if git_dir_ancestor(root, parts[:-1], cache) is None:
            out.append(rel)
    return out


def regular_files(root, rel_paths):
    # The paths that are plain regular files reached through real
    # directories only: no symlink anywhere on the way (a searcher given a
    # path opens it, following any link, possibly out of the root), and
    # nothing inside a git directory (outside_git_dirs). Directory answers
    # are remembered, so a big listing costs about one lstat per entry.
    dirs = {}
    out = []
    for rel in outside_git_dirs(root, rel_paths):
        parts = rel.split("/")
        if any(p in ("", ".", "..") for p in parts):
            continue
        ok = True
        for depth in range(1, len(parts)):
            key = "/".join(parts[:depth])
            if key not in dirs:
                try:
                    dirs[key] = stat.S_ISDIR(os.lstat(os.path.join(root, key)).st_mode)
                except OSError:
                    dirs[key] = False
            if not dirs[key]:
                ok = False
                break
        if not ok:
            continue
        try:
            if stat.S_ISREG(os.lstat(os.path.join(root, rel)).st_mode):
                out.append(rel)
        except OSError:
            continue
    return out
'''

_LOCAL_GLOB_RULES: dict = {"__name__": "manifold_harness_glob_rules"}
exec(compile(GLOB_RULES_SOURCE, "<manifold harness glob rules>", "exec"), _LOCAL_GLOB_RULES)


@functools.lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> tuple[bool, tuple[str, ...]]:
    """(matches the file name only?, the pattern's "/"-separated segments)."""
    if len(pattern) > GLOB_MAX_CHARS:
        raise WorkspaceError(f"the glob pattern is too long ({len(pattern)} "
                             f"characters; at most {GLOB_MAX_CHARS})")
    return _LOCAL_GLOB_RULES["glob_segments"](pattern)


def _segments_match(patterns: tuple[str, ...], parts: list[str]) -> bool:
    """Does a path (split on "/") match a pattern (split on "/")? See
    segments_match in GLOB_RULES_SOURCE."""
    return _LOCAL_GLOB_RULES["segments_match"](patterns, parts)


def glob_match(pattern: str, rel_path: str) -> bool:
    """gitignore-flavoured globbing: a pattern without "/" matches the file
    name anywhere; one with "/" matches the whole relative path, where a
    `**` segment crosses directories and `*`, `?` and `[...]` never do.
    (`**` inside a segment, as in `**.py`, is a plain `*`, as in gitignore.)

    Never a backtracking regex over the whole path: a model's pattern
    like `****...Z` once took hours per file name and held the GIL, which
    froze the backend. One name is matched by fnmatch, whose regex uses
    atomic groups (Python 3.11+), so it cannot backtrack across stars;
    `**` segments go through segments_match. Raises WorkspaceError for a
    pattern longer than GLOB_MAX_CHARS.
    """
    return _LOCAL_GLOB_RULES["compiled_glob_match"](_compile_glob(pattern), rel_path)


def filter_by_glob(pattern: str, files: Iterable[str], prefix: str = "") -> list[str]:
    """The `files` that match `pattern`, sorted; a file's leading `prefix`
    (the searched folder) is ignored when matching.

    The listings call this in a worker thread: even bounded matching over
    a very large repository takes a while, and the event loop must keep
    serving every other session meanwhile. The time limit stops a pattern
    that is merely very expensive from holding that thread for minutes."""
    _compile_glob(pattern)              # a too-long pattern fails up front
    deadline = time.monotonic() + GLOB_TIME_LIMIT_SECONDS
    matched = []
    for name in files:
        if time.monotonic() > deadline:
            raise WorkspaceError(f"matching the glob took longer than "
                                 f"{GLOB_TIME_LIMIT_SECONDS:g}s; use a simpler "
                                 f"pattern or a narrower path")
        relative = name[len(prefix):] if prefix and name.startswith(prefix) else name
        if glob_match(pattern, relative):
            matched.append(name)
    return sorted(matched)


def looks_binary(data: bytes) -> bool:
    """A NUL in the first 8 KB, or text that is mostly not UTF-8."""
    if b"\x00" in data[:8192]:
        return True
    text = data.decode("utf-8", errors="replace")
    if not text:
        return False
    return text.count("�") / len(text) > 0.30


# The most time one grep_search may take, whichever engine runs it.
GREP_TIME_LIMIT_SECONDS = 60.0

# Directories a plain walk skips when the root is not a git repository.
WALK_SKIP_DIRS = frozenset({".git", "node_modules", ".venv", "__pycache__"})


# -- adapters (DESIGN 5.2) ----------------------------------------------------------------


class WorkspaceAdapter(ABC):
    """One session's workspace. Every path a tool names goes through here."""

    kind: str = ""
    sandbox: str = ""
    root: str | None = None

    # -- pieces each adapter provides
    @abstractmethod
    async def _facts(self, paths: list[str], *, base: str,
                     walk: Iterable[int] = ()) -> list[PathFacts]:
        """Facts for each path, joined to `base` when relative. `walk`: the
        indexes of the paths that start a recursive read; those also get
        PathFacts.holds_git_dir."""

    @abstractmethod
    async def realpath(self, path: str) -> str:
        """The real path of an absolute path, with no jail check."""

    @abstractmethod
    async def read_bytes(self, path: str, *, max_bytes: int) -> tuple[bytes, int]:
        """(up to max_bytes, total size) of a jailed regular file."""

    @abstractmethod
    async def write_text(self, path: str, text: str) -> None:
        """Write UTF-8 text to a jailed path, creating parents inside the jail."""

    @abstractmethod
    async def list_files(self, pattern: str, path: str | None = None,
                         limit: int = 500) -> tuple[list[str], bool]:
        """(root-relative paths matching `pattern`, sorted, at most `limit`;
        truncated?). gitignore-aware when the root is a git repository."""

    @abstractmethod
    async def grep(self, pattern: str, path: str | None = None,
                   glob: str | None = None, max_results: int = 100,
                   ) -> tuple[list[tuple[str, int, str]], bool, str]:
        """(matches as (root-relative file, line number, text), truncated?, engine)."""

    @abstractmethod
    async def shell(self, command: str, *, cwd: str | None = None,
                    timeout: float,
                    on_output: Callable[[str], None] | None = None,
                    on_start: Callable[[ProcessInfo], None] | None = None,
                    ) -> ExecResult:
        """Run the model's command in the sandbox executor."""

    @abstractmethod
    async def git(self, args: list[str], *, env: dict[str, str] | None = None,
                  timeout: float = 60.0, stdin: bytes | None = None,
                  max_output_bytes: int = GIT_MAX_OUTPUT_BYTES,
                  acting: bool = True) -> ExecResult:
        """One hardened git call, cwd = root, on the HOST side (never in
        the sandbox container).

        `acting=False` marks a call that only reads (rev-parse, ls-files):
        on a remote workspace a link that drops during it is then plain
        WorkspaceUnavailable, never OutcomeUnknown. The default is True,
        the cautious side: a caller that does not say is treated as one
        whose call may have changed something."""

    @abstractmethod
    async def stat_paths(self, rel_paths: list[str]) -> list[dict]:
        """lstat facts for root-relative paths: {"t": missing|blocked|closed|
        file|link|dir|other|invalid, ...}. `link` carries "target" (bytes);
        `file` carries "size" and "x", and "closed": True when this user may
        not read it; `dir` carries "has_git". `blocked` means a parent
        component is a file or symlink, `closed` that this user may not enter
        one, so nobody knows what is there."""

    @abstractmethod
    async def write_entries(self, entries: list[dict], *, replace: bool) -> list[dict]:
        """Exact writes of {"path", "data": bytes, "mode": "100644"|"100755"|
        "120000"|None}. With replace, an existing file or symlink at the
        path is unlinked first (never followed). Per-entry {"ok", "error"?}."""

    @abstractmethod
    async def remove_entries(self, rel_paths: list[str]) -> list[dict]:
        """Unlink files or symlinks without following them."""

    @abstractmethod
    async def remove_empty_dirs(self, rel_dirs: list[str]) -> list[str]:
        """Remove directories left empty, walking up to the root."""

    @abstractmethod
    async def remove_git_temp(self, path: str) -> None:
        """Delete a checkpoint temp index (and its lock) in the git dir."""

    @abstractmethod
    def describe(self) -> dict:
        """kind, sandbox, root (and image/instance where relevant)."""

    def sibling(self, root: str) -> "WorkspaceAdapter":
        """An adapter for another folder on the same machine: a private copy
        of this workspace (worktree.py). It finds that folder's repository
        on first use, and is for Manifold's own git and file work only: a
        local one has no sandbox for a model's command."""
        raise WorkspaceUnavailable("this workspace cannot have private copies")

    # -- shared behaviour
    def _rel(self, real: str) -> str:
        rel = posixpath.relpath(real, self.root)
        return "." if rel == "." else rel

    def _check(self, requested: str, facts: PathFacts, *, for_write: bool,
               deny_git: bool) -> str:
        if facts.unresolved is not None:
            # Before anything is read from `facts.real`: it is not known.
            raise PathEscape(
                f"{display_name(requested)} could not be resolved "
                f"({facts.unresolved}), so Manifold cannot tell whether it is "
                f"inside the workspace; it was refused")
        if not is_within(facts.real, self.root):
            raise PathEscape(f"{display_name(requested)} resolves outside the workspace")
        if deny_git:
            git_dir = facts.inside_git_dir()        # the one test (PathFacts)
            if git_dir is not None:
                if has_git_component(facts.requested) or has_git_component(facts.real):
                    raise PathEscape(f"{display_name(requested)} is inside a .git "
                                     f"directory; the harness never writes there")
                # A git directory under another name (`.gitdata`, a bare
                # mirror, the `.bare` layout): git reads its config just
                # the same.
                raise PathEscape(f"{display_name(requested)} is inside a git "
                                 f"directory ({display_name(self._rel(git_dir))}); "
                                 f"the harness never writes there")
        if for_write and facts.plants:
            if facts.plants == PLANT_UNKNOWN:
                raise PathEscape(f"{display_name(requested)}: the instance cannot "
                                 f"check that this write would not create a git "
                                 f"directory (it has no python3), so it was refused")
            raise PathEscape(
                f"{display_name(requested)}: writing it would make "
                f"{display_name(self._rel(facts.plants))} a git "
                f"directory (HEAD with objects/ and refs/), whose config git, the "
                f"user's own included, would then run; the harness never creates one")
        if for_write:
            if facts.is_link:
                raise PathEscape(f"{display_name(requested)} is a symlink; the harness does "
                                 f"not write through symlinks")
            if facts.is_dir:
                raise PathEscape(f"{display_name(requested)} is a directory")
        return facts.real

    async def _base(self, cwd: str | None) -> str:
        if cwd is None or cwd in ("", "."):
            return self.root
        facts = (await self._facts([cwd], base=self.root))[0]
        real = self._check(cwd, facts, for_write=False, deny_git=False)
        if not facts.is_dir:
            raise PathEscape(f"{display_name(cwd)} is not a directory")
        return real

    async def resolve_facts(self, path: str, *, for_write: bool = False,
                            cwd: str | None = None) -> PathFacts:
        """Like resolve(), but returns the facts (type, existence) too."""
        base = await self._base(cwd)
        facts = (await self._facts([path], base=base))[0]
        self._check(path, facts, for_write=for_write, deny_git=for_write)
        return facts

    async def resolve(self, path: str, *, for_write: bool = False,
                      cwd: str | None = None) -> str:
        """The absolute real path inside the root, or PathEscape."""
        return (await self.resolve_facts(path, for_write=for_write, cwd=cwd)).real

    async def exists(self, path: str) -> bool:
        return (await self.resolve_facts(path)).exists

    async def read_text(self, path: str, *, max_bytes: int) -> tuple[str, int, bool]:
        """(text, total bytes, looks binary). Undecodable bytes become U+FFFD."""
        data, total = await self.read_bytes(path, max_bytes=max_bytes)
        return data.decode("utf-8", errors="replace"), total, looks_binary(data)

    async def judge_operands(self, paths: list[str], *, recursive: Iterable[str] = (),
                             cwd: str | None = None
                             ) -> tuple[list[str | None], list[str | None]]:
        """Where a read-only shell command would read (DESIGN 20.3): one
        verdict for each path operand in `paths`, and one for each start of
        a recursive content read (`grep -r`, `rg`) in `recursive`. All of
        it costs one lookup (one round trip on a GPU box).

        A verdict is None (inside the workspace, in no git directory) or:
        - OPERAND_UNCLEAR: where it reads cannot be told: it holds an
          expansion or glob character.
        - OPERAND_TWO_READINGS: where it reads cannot be told: a `..`
          comes right after a symlinked folder (see below).
        - OPERAND_PROC_OR_DEV: where it reads cannot be told: it passes
          through /proc or /dev, whose names mean the folders of the
          process that opens them: as typed (passes_through_proc_or_dev),
          or through a symlink on the way (real_path, LOOKUP_PROC_OR_DEV).
        - OPERAND_UNRESOLVED: where it reads cannot be told: the path, or
          a folder a `..` in it steps out of, could not be looked up (too
          long as an absolute path, a folder that cannot be searched, too
          many symlinks, or the command's paths together past the lookup
          budget, LOOKUP_MAX_STEPS). The command names it by a relative
          path, which the kernel may resolve where the lookup could not.
        - OPERAND_OUTSIDE: it resolves outside the root (as this machine
          resolves it: in Docker the container may resolve it otherwise,
          which is why it asks there too).
        - OPERAND_GIT_DIR: it is in a git directory (PathFacts.inside_git_dir).
        - For a recursive start only (PathFacts.holds_git_dir):
          OPERAND_HOLDS_GIT_DIR, the folder holds a git directory somewhere
          below it; OPERAND_HOLDS_GIT_DIR_UNKNOWN, the bounded walk stopped
          before it could tell; OPERAND_HOLDS_GIT_DIR_UNCHECKED, the box
          cannot walk (no python3). All three ask; the card says which.

        Two readings. The classifier joins a `cd` target onto the operands
        after it. bash's cd moves by TEXT (`cd link/..` ends in the folder
        holding `link`), but a program opening a path asks the kernel,
        which follows the link first (`link/..` is the parent of link's
        target). Checking the all-kernel reading and the all-text reading
        still missed the mix that really happens (`cd a/link/.. && cat
        out/../x`: text for the cd, kernel for the rest), which read
        outside the root unasked (review round 5). So an operand where the
        two can differ at all is not judged: it asks. They can differ only
        at a `..` that steps out of a symlink, which one lstat per `..`
        tells; every other operand has ONE reading, and that one is
        checked.
        """
        items = [(arg, False) for arg in paths] + [(arg, True) for arg in recursive]
        if not items:
            return [], []                     # nothing to judge: no lookup
        base = await self._base(cwd)
        verdicts: list[str | None] = [None] * len(items)
        asked: list[str] = []                 # every path looked up, in one call
        places: dict[str, int] = {}           # a path -> its place in `asked`
        where: dict[int, int] = {}            # item index -> its place in `asked`
        steps: dict[int, list[int]] = {}      # item index -> places of its `..` folders
        walk: set[int] = set()

        def ask(path: str) -> int:
            # Each distinct path is looked up ONCE. The operands after one
            # `cd` share every `..` step folder of its target; asking for
            # each again made 285 operands cost 9,120 lookups (review
            # round 26, confirmed[3]).
            if path not in places:
                places[path] = len(asked)
                asked.append(path)
            return places[path]

        for index, (arg, is_recursive) in enumerate(items):
            if not isinstance(arg, str) or "\x00" in arg \
                    or any(ch in arg for ch in _OPERAND_SPECIALS):
                verdicts[index] = OPERAND_UNCLEAR
                continue
            joined = _join(base, arg)
            if passes_through_proc_or_dev(joined):
                verdicts[index] = OPERAND_PROC_OR_DEV
                continue
            where[index] = ask(joined)
            if is_recursive:
                walk.add(where[index])
            steps[index] = [ask(folder) for folder in dotdot_after(joined)]
        facts = await self._facts(asked, base=base, walk=sorted(walk)) if asked else []
        for index, place in where.items():
            fact = facts[place]
            unknown = [facts[at].unresolved for at in (place, *steps[index])
                       if facts[at].unresolved is not None]
            if unknown:
                # First: nothing else these facts say is known. A path that
                # reaches /proc or /dev through a symlink gets the same
                # card as one typed that way (the first reason decides).
                verdicts[index] = (OPERAND_PROC_OR_DEV if unknown[0] == LOOKUP_PROC_OR_DEV
                                   else OPERAND_UNRESOLVED)
            elif any(facts[step].is_link for step in steps[index]):
                verdicts[index] = OPERAND_TWO_READINGS
            elif not is_within(fact.real, self.root):
                verdicts[index] = OPERAND_OUTSIDE
            elif fact.inside_git_dir() is not None:
                verdicts[index] = OPERAND_GIT_DIR
            elif items[index][1]:
                verdicts[index] = _walk_verdict(fact.holds_git_dir)
        return verdicts[:len(paths)], verdicts[len(paths):]

    async def operand_check(self, paths: list[str], *,
                            cwd: str | None = None) -> list[str]:
        """The shell operands a read-only command on the host or on a GPU
        box may not read unasked: every one judge_operands gives a verdict
        (outside the root, in a git directory, or not clear)."""
        verdicts, _ = await self.judge_operands(paths, cwd=cwd)
        return [arg for arg, verdict in zip(paths, verdicts) if verdict is not None]

    async def _list_base(self, path: str | None, *, file_ok: bool = False
                         ) -> tuple[str, str, bool]:
        """Where glob_files or grep_search starts: (its real path, the same
        from the root, whether it is one file). Only grep_search takes a
        file."""
        facts = await self.resolve_facts(path or ".")
        self._refuse_git_dir(path or ".", facts)
        if not facts.is_dir and not (file_ok and facts.is_file):
            shown = display_name(path or ".")
            raise PathEscape(f"{shown} is not a directory" if facts.exists
                             else f"{shown} does not exist")
        return facts.real, self._rel(facts.real), facts.is_file

    @staticmethod
    def _glob_folder(rel_base: str, is_file: bool) -> str:
        """The folder a glob is matched from, "" or ending in "/": the one
        searched, or the one the searched file is in."""
        folder = posixpath.dirname(rel_base) if is_file else rel_base
        return "" if folder in ("", ".") else folder + "/"

    def _refuse_git_dir(self, requested: str, facts: PathFacts) -> None:
        """Search and listing never start inside a git directory: its
        config can hold a token. Any letter case, any name, and through a
        symlink too (PathFacts.inside_git_dir)."""
        if facts.inside_git_dir() is not None:
            raise PathEscape(f"{display_name(requested)} is inside a git directory, "
                             f"which the harness never searches; {GIT_TOOLS_HINT}")

    async def is_git_repo(self) -> bool:
        """Is the root inside the pinned repository's work tree?"""
        pin = await self.git_pin()
        return pin.work_tree is not None and is_within(self.root, pin.work_tree)

    async def git_dirs(self) -> tuple[str, ...]:
        """Real paths of the repository's git dir and common dir (the
        pinned ones; empty when the root is not in a repository)."""
        return (await self.git_pin()).dirs()

    async def git_pin(self) -> GitPin:
        """The repository this adapter's git works on, found on first use
        and then fixed for the adapter's life (see GitPin), or the one
        the caller gave the constructor (`git_pin=`: a pin recorded when
        the session was created, so a restarted backend never finds the
        repository afresh). A workspace that cannot be reached raises, and
        is asked again next time.

        A pin found here is checked once, at once, with the same check
        every later git call makes (_pin_leads). If Manifold's reading of
        `<work tree>/.git` does not arrive at the repository git itself
        just reported, nothing has "changed": the two readers differ on
        this repository. The pin then has no work tree (git tools and
        checkpoints are off, with a reason that says only that), so the
        later check can never call a sound repository "changed or
        replaced" (review round 5, conf6)."""
        cached = getattr(self, "_pin", None)
        if cached is None:
            cached = await self._discover_git()
            if cached.work_tree is not None and not await self._pin_leads(cached):
                cached = GitPin(
                    cached.git_dir, cached.common_dir, None,
                    f"Manifold could not follow {posixpath.join(cached.work_tree, '.git')} "
                    f"to the repository git reports ({cached.git_dir}), so its git "
                    f"tools and checkpoints are off for this workspace")
            self._pin = cached
        return cached

    async def _git_says(self, flag: str) -> tuple[str | None, ExecResult]:
        """One `git rev-parse <flag>` answer, unpinned: (the path, the
        result). ONE value per call, so the answer is git's whole output
        minus its final newline. A path may hold any character but NUL,
        a line break included, so several answers in one output cannot be
        split apart safely, and str.splitlines() also cuts at U+2028, form
        feed and others (review round 5, conf6). None when git failed."""
        result = await self._raw_git(["rev-parse", flag])
        raw = result.stdout_bytes
        if result.exit_code != 0 or not raw.endswith(b"\n") or len(raw) < 2:
            return None, result
        return raw[:-1].decode("utf-8", "surrogateescape"), result

    async def _discover_git(self) -> GitPin:
        """Ask git, unpinned, where the repository is (the only calls that
        let git find it by itself)."""
        try:
            git_dir, found = await self._git_says("--absolute-git-dir")
        except OSError:
            return GitPin(None, None, None, "git is not installed on this machine")
        if found.exit_code == 127:
            return GitPin(None, None, None, "git is not installed in the workspace")
        if git_dir is None:
            if "dubious ownership" in found.stderr:
                return GitPin(None, None, None, "git refuses this repository (dubious "
                                                "ownership; see git config safe.directory)")
            if "bare repository" in found.stderr:
                # git's own words ("cannot use bare repository ...
                # safe.bareRepository is 'explicit'"), not "not a git
                # repository", which would be false (conf5).
                return GitPin(None, None, None,
                              "the folder is inside a bare repository, which Manifold's "
                              "git is told never to use (safe.bareRepository=explicit)")
            return GitPin(None, None, None, "not a git repository")
        common, _ = await self._git_says("--git-common-dir")
        if common is None:
            return GitPin(None, None, None, "git could not say where the repository's "
                                            "common directory is")
        top, _ = await self._git_says("--show-toplevel")
        if top is None:
            # A git dir with no work tree here (the `.bare` layout): git
            # does not run, and checkpoints need the dirs' names.
            git_dir, common = await self._real_paths([git_dir, common])
            return GitPin(git_dir, common, None,
                          "the repository has no work tree at the workspace root")
        git_dir, common, top = await self._real_paths([git_dir, common, top])
        return GitPin(git_dir, common, top)

    async def _real_paths(self, paths: list[str]) -> list[str]:
        """Real paths of git's answers (relative ones are relative to the root)."""
        absolute = [p if posixpath.isabs(p) else posixpath.join(self.root, p)
                    for p in paths]
        found = await self._facts(absolute, base=self.root)
        for asked, facts in zip(absolute, found):
            if facts.unresolved is not None:
                # A pin on a path that could not be resolved would name
                # nobody knows which folder: no pin, asked again next time.
                raise WorkspaceUnavailable(
                    f"could not resolve {display_name(asked)}, where git says the "
                    f"repository is ({facts.unresolved}), so Manifold's git cannot "
                    f"be pinned to it")
        return [facts.real for facts in found]

    @abstractmethod
    async def _raw_git(self, args: list[str]) -> ExecResult:
        """One hardened git call that finds the repository by itself (no
        pin): discovery only."""

    @abstractmethod
    async def _pin_leads(self, pin: GitPin) -> bool:
        """Does <work tree>/.git lead to the pinned git dir right now? The
        ONE check behind git_pin (at discovery) and verify_git_pin."""

    async def verify_git_pin(self) -> GitPin:
        """The pin, after checking that <work tree>/.git still leads to it
        (GitPinBroken when it does not)."""
        pin = await self.git_pin()
        if pin.work_tree is not None and not await self._pin_leads(pin):
            raise git_pin_broken(pin)
        return pin

    def _temp_index_ok(self, path: str, git_dirs: tuple[str, ...]) -> bool:
        name = posixpath.basename(path)
        return (posixpath.dirname(path) in git_dirs
                and re.fullmatch(r"manifold-index-[0-9a-f]{8}(\.lock)?", name) is not None)

    @staticmethod
    def _results_error(result: dict, path: str) -> WorkspaceError:
        code = result.get("error")
        detail = result.get("detail") or code or "failed"
        path = display_name(path)       # the model's name, quoted if unusual
        if code in ("refused", "blocked", "symlink", "is_directory", "not_regular"):
            return PathEscape(f"{path}: {detail}")
        if code == "os_error" and result.get("changed") is not False:
            # The write had already truncated or unlinked the file when it
            # failed (a full disk): "failed" would tell the model the file
            # is as it was. Only `changed: False` proves it untouched.
            return PartialChange(f"{path}: the write failed part way ({detail})")
        return WorkspaceError(f"{path}: {detail}")


class LocalWorkspaceAdapter(WorkspaceAdapter):
    """A folder on this machine. `root` was validated by validate_local_root.

    File I/O and Manifold's git always run on the host; only the model's
    shell commands go to `executor_for_shell` (a DockerExecutor when the
    sandbox is docker, the host executor otherwise).
    """

    kind = "local"

    def __init__(self, root: str | os.PathLike, *,
                 executor_for_shell: Executor | None = None,
                 host_executor: LocalExecutor | None = None,
                 git_bin: str | None = None, rg_bin: str | None = "auto",
                 git_pin: GitPin | None = None, root_pin: RootPin | None = None):
        # Kept exactly as given (the validated real path the session
        # stores), never resolved again (review round 23, confirmed[2]).
        self.root = str(root)
        self._pin = git_pin
        self._host = host_executor or LocalExecutor()
        self._shell_executor = executor_for_shell or self._host
        # ONE identity for the file tools, git and the sandbox mount: a
        # Docker executor for this same root shares its pin. `root_pin` is
        # a fork's parent's (review round 24); the runtime gives the same
        # one to the fork's Docker executor.
        if root_pin is not None:
            self._root_pin = _own_pin(root_pin, self.root)
        elif (isinstance(executor_for_shell, DockerExecutor)
                and executor_for_shell.root == self.root):
            self._root_pin = executor_for_shell.root_pin
        else:
            self._root_pin = RootPin(self.root)
        self.sandbox = ("docker" if isinstance(self._shell_executor, DockerExecutor)
                        else "host")
        self._git_bin = git_bin or which_with_fallback("git") or "git"
        self._rg_bin = which_with_fallback("rg") if rg_bin == "auto" else rg_bin

    def sibling(self, root):
        return LocalWorkspaceAdapter(root, host_executor=self._host,
                                     git_bin=self._git_bin, rg_bin=self._rg_bin)

    def describe(self) -> dict:
        out = {"kind": self.kind, "sandbox": self.sandbox, "root": self.root}
        if isinstance(self._shell_executor, DockerExecutor):
            out["image"] = self._shell_executor.image
        return out

    async def _facts(self, paths, *, base, walk=()):
        # All of it in ONE worker thread, never on the event loop, which
        # serves every other session, stream and route meanwhile: the
        # lookups are synchronous filesystem calls, and a command naming
        # long symlinks many times kept the loop busy for most of a minute
        # (review round 26, confirmed[3]). They are bounded as well
        # (LOOKUP_MAX_STEPS), so the thread is not held for long either.
        joined = [_join(base, path) for path in paths]      # PathEscape is raised here
        return await asyncio.to_thread(self._facts_now, joined, frozenset(walk))

    def _facts_now(self, paths: list[str], walk: frozenset) -> list[PathFacts]:
        """_facts for absolute paths, synchronously (run in a worker thread)."""
        out = []
        cache: dict = {}
        to_walk: list[tuple[int, str]] = []   # (place in `out`, folder to walk)
        root_git = _LOCAL_GIT_RULES["git_dir_at_or_above"](self.root)
        # One batch: one budget, and each symlink's target walked once.
        shared = _LOCAL_PATH_LOOKUP["new_lookups"]()
        for index, joined in enumerate(paths):
            # The shared lookup (PATH_LOOKUP_SOURCE): a lookup that failed
            # is `unresolved`, never "missing" or "not a link".
            real, exists, is_link, is_dir, is_file, unresolved = \
                _LOCAL_PATH_LOOKUP["path_lookup"](joined, shared)
            git_dir, plants = _git_facts(self.root, real, cache, root_git)
            holds = None
            if index in walk and is_within(real, self.root):
                if git_dir is not None:
                    holds = True
                elif not is_dir:
                    holds = False
                else:
                    to_walk.append((len(out), real))   # walked below, with the others
            out.append(PathFacts(joined, real, exists, is_link, is_dir, is_file,
                                 git_dir=git_dir, plants=plants, holds_git_dir=holds,
                                 unresolved=unresolved))
        if to_walk:
            # Every walk of this call shares ONE budget (holds_git_dirs), so
            # it takes up to HOLDS_GIT_DIR_SECONDS in all.
            answers = _LOCAL_GIT_RULES["holds_git_dirs"](
                [real for _, real in to_walk],
                HOLDS_GIT_DIR_MAX_DIRS, HOLDS_GIT_DIR_SECONDS)
            for (place, _), answer in zip(to_walk, answers):
                out[place] = dataclasses.replace(out[place], holds_git_dir=answer)
        return out

    async def realpath(self, path: str) -> str:
        return os.path.realpath(path)

    @property
    def root_pin(self) -> RootPin:
        """The root's RootPin: a fork of this session is given the same one."""
        return self._root_pin

    def root_identity(self) -> tuple[int, int]:
        """The root's pinned (st_dev, st_ino) (RootPin; WorkspaceUnavailable
        when it cannot be taken)."""
        return self._root_pin.identity()

    def _require_root(self, consequence: str = "nothing was done") -> None:
        """Refuse (WorkspaceUnavailable) a use that passes the root on by
        NAME (a command's cwd, git) unless the name leads to the pinned
        folder right now."""
        problem = self._root_pin.problem()
        if problem is not None:
            raise WorkspaceUnavailable(f"{display_name(self.root)}: {problem}; "
                                       f"{consequence}")

    async def resolve_facts(self, path, *, for_write=False, cwd=None):
        # Every answer below ("resolves outside the workspace", "does not
        # exist", "is a directory") is read from the root by NAME. When the
        # root, or a folder above it, is no longer the pinned folder, those
        # answers describe some other folder and blame the model's path; the
        # refusal names the moved root instead (review round 24,
        # confirmed[3]). The file program still checks its own descriptor.
        self._require_root()
        return await super().resolve_facts(path, for_write=for_write, cwd=cwd)

    async def read_bytes(self, path, *, max_bytes):
        facts = await self.resolve_facts(path)
        if not facts.exists:
            raise FileNotFoundError(f"{display_name(path)} does not exist")
        if facts.is_dir:
            raise WorkspaceError(f"{display_name(path)} is a directory")
        root_id = self.root_identity()
        try:
            return await asyncio.to_thread(_read_in_root, self.root, facts.real, max_bytes,
                                           root_id)
        except (OSError, ValueError) as exc:
            # A ValueError (no strerror) would mean a resolved path that is
            # not below the root: refused, never read.
            why = getattr(exc, "strerror", None) or exc
            raise WorkspaceError(f"{display_name(path)}: {why}") from exc

    async def write_text(self, path, text):
        real = await self.resolve(path, for_write=True)
        rel = self._rel(real)
        entry = {"path": rel, "data": text.encode("utf-8"), "mode": None}
        result = (await self.write_entries([entry], replace=False))[0]
        if not result.get("ok"):
            raise self._results_error(result, path)

    async def verify_git_pin(self):
        # The check reads <work tree>/.git by NAME. When the root is no
        # longer the pinned folder, that `.git` belongs to whatever folder
        # is at the path now, and "something changed or replaced .git"
        # would blame the repository for a root that was moved or
        # re-created (review round 25, confirmed[7]). So the root pin is
        # checked first, here, for every caller: git(), checkpoints,
        # rollback. A session that never had a repository is not affected:
        # its git_pin() has no work tree and nothing is read by name.
        pin = await self.git_pin()
        if pin.work_tree is None:
            return pin
        self._require_root("git was not run")
        return await super().verify_git_pin()

    async def git(self, args, *, env=None, timeout=60.0, stdin=None,
                  max_output_bytes=GIT_MAX_OUTPUT_BYTES, acting=True):
        # `acting` matters only where a link can drop; a local call cannot.
        # verify_git_pin checks the root pin before it reads `.git` by name.
        pin = await self.verify_git_pin()
        if pin.work_tree is None:
            return no_repository_result(pin)
        self._require_root("git was not run")       # git runs in the root by name
        # The pin last: no caller's env can point git elsewhere.
        return await self._host.run(git_argv(args, git=self._git_bin),
                                    cwd=self.root, timeout=timeout,
                                    env={**GIT_ENV, **(env or {}), **pin.env()},
                                    stdin=stdin, max_output_bytes=max_output_bytes)

    async def _raw_git(self, args):
        self._require_root("git was not run")
        return await self._host.run(git_argv(args, git=self._git_bin), cwd=self.root,
                                    timeout=30.0, env=GIT_ENV,
                                    max_output_bytes=1_000_000)

    async def _pin_leads(self, pin: GitPin) -> bool:
        return where_git_entry_leads(os.path.join(pin.work_tree, ".git")) == pin.git_dir

    async def shell(self, command, *, cwd=None, timeout, on_output=None,
                    on_start=None):
        # The command runs in the root by name. Refuse when the name no
        # longer leads to the folder this session was opened on: a container
        # of a session on an enclosing root can replace it with a symlink, or
        # rename another folder into its place, between runs (review rounds
        # 22 and 23).
        self._require_root("nothing was run")
        base = await self._base(cwd)
        return await self._shell_executor.run(command, cwd=base, timeout=timeout,
                                              on_output=on_output,
                                              on_start=on_start)

    # The file program opens the root by name and compares the descriptor
    # with the pinned identity (_open_root): a root swapped at any moment is
    # refused (RootMoved), never followed (review round 23, confirmed[1]).
    async def stat_paths(self, rel_paths):
        if not rel_paths:
            return []
        root_id = self.root_identity()
        try:
            return await asyncio.to_thread(_LOCAL_FS_OPS["op_stat"], self.root,
                                           list(rel_paths), root_id)
        except _LOCAL_FS_OPS["RootMoved"] as exc:
            raise WorkspaceUnavailable(f"{display_name(self.root)}: {ROOT_MOVED_CLAUSE}; "
                                       f"nothing was done") from exc

    async def write_entries(self, entries, *, replace):
        if not entries:
            return []
        root_id = self.root_identity()
        return await asyncio.to_thread(_LOCAL_FS_OPS["op_write"], self.root,
                                       list(entries), bool(replace), root_id)

    async def remove_entries(self, rel_paths):
        if not rel_paths:
            return []
        root_id = self.root_identity()
        return await asyncio.to_thread(_LOCAL_FS_OPS["op_unlink"], self.root,
                                       list(rel_paths), root_id)

    async def remove_empty_dirs(self, rel_dirs):
        if not rel_dirs:
            return []
        root_id = self.root_identity()
        return await asyncio.to_thread(_LOCAL_FS_OPS["op_rmdirs"], self.root,
                                       list(rel_dirs), root_id)

    async def remove_git_temp(self, path):
        git_dirs = await self.git_dirs()
        if not self._temp_index_ok(path, git_dirs):
            raise PathEscape(f"refusing to delete {display_name(path)}: not a "
                             f"harness temp index")
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass

    # -- discovery
    async def _list_base(self, path, *, file_ok=False):
        # glob_files and grep_search read the root by name (rg takes names).
        self._require_root()
        return await super()._list_base(path, file_ok=file_ok)

    async def _git_listing(self, rel_base: str) -> list[str] | None:
        if not await self.is_git_repo():
            return None
        spec = ["--", rel_base]
        listed = await self.git([LITERAL_PATHSPECS, "ls-files", "-z", "-co",
                                 "--exclude-standard", *spec], acting=False)
        deleted = await self.git([LITERAL_PATHSPECS, "ls-files", "-z", "-d", *spec],
                                 acting=False)
        if listed.exit_code != 0 or listed.truncated:
            return None
        gone = set(_split_z(deleted.stdout_bytes)) if deleted.exit_code == 0 else set()
        return [p for p in dict.fromkeys(_split_z(listed.stdout_bytes))
                if p not in gone and not p.endswith("/")]

    def _walk_listing(self, base_real: str) -> list[str]:
        is_git_name = _LOCAL_GIT_RULES["is_git_dir_name"]
        has_shape = _LOCAL_GIT_RULES["has_git_dir_shape"]
        out = []
        for current, dirnames, filenames in os.walk(base_real, followlinks=False):
            # Never into a git directory, by name in any letter case or by
            # shape (a bare repository, the `.bare` layout).
            dirnames[:] = sorted(
                d for d in dirnames if d not in WALK_SKIP_DIRS and not is_git_name(d)
                and not os.path.islink(os.path.join(current, d))
                and not has_shape(os.path.join(current, d)))
            for name in filenames:
                out.append(self._rel(os.path.join(current, name)))
        return out

    async def list_files(self, pattern, path=None, limit=500):
        base_real, rel_base, _ = await self._list_base(path)
        files = await self._git_listing(rel_base)
        if files is None:
            files = await asyncio.to_thread(self._walk_listing, base_real)
        # git lists a git dir with another name (`.gitdata`, a bare mirror)
        # as untracked files: never shown (review round 4, conf15).
        files = await asyncio.to_thread(_LOCAL_GLOB_RULES["outside_git_dirs"],
                                        self.root, files)
        prefix = self._glob_folder(rel_base, False)
        matched = await asyncio.to_thread(filter_by_glob, pattern, files, prefix)
        return matched[:limit], len(matched) > limit

    async def grep(self, pattern, path=None, glob=None, max_results=100):
        """Search exactly the files glob_files lists (review round 3,
        conf15): the same listing, the glob matched relative to `path` as
        glob_files matches it, minus anything that is not a plain regular
        file. The engine is given those files by name, so its own ignore
        rules (.gitignore, .ignore, .rgignore) never drop one of them.

        `path` can also name one file: that file is searched, listed or not
        (someone asked for it by name, so "No matches" because git ignores
        it would be a false answer)."""
        base_real, rel_base, is_file = await self._list_base(path, file_ok=True)
        files = await self._search_files(base_real, rel_base, is_file, glob)
        if self._rg_bin:
            return await self._rg_files(pattern, files, max_results)
        return (*await self._python_grep(pattern, files, max_results), "python")

    async def _search_files(self, base_real: str, rel_base: str, is_file: bool,
                            glob: str | None) -> list[str]:
        """glob_files' listing of the folder, or the one file (filtered by
        `glob`), keeping only plain regular files reached through real
        directories: a searcher given a symlink by name would follow it out
        of the root."""
        files = [rel_base] if is_file else await self._git_listing(rel_base)
        if files is None:
            files = await asyncio.to_thread(self._walk_listing, base_real)
        if glob:
            prefix = self._glob_folder(rel_base, is_file)
            files = await asyncio.to_thread(filter_by_glob, glob, files, prefix)
        regular = await asyncio.to_thread(_LOCAL_GLOB_RULES["regular_files"],
                                          self.root, files)
        return sorted(regular)

    async def _rg_files(self, pattern: str, files: list[str], max_results: int
                        ) -> tuple[list[tuple[str, int, str]], bool, str]:
        """rg over `files`, named on its command line in batches that stay
        well under the argument limit, all within one time limit."""
        deadline = time.monotonic() + GREP_TIME_LIMIT_SECONDS
        matches: list[tuple[str, int, str]] = []
        # rg prints `name NUL line:text NEWLINE`: a name holding a line
        # break would read as a match in the file named after the break
        # (review round 5, class D). Such a file is not searched, and the
        # answer says so (as SEARCH_FILTER_PROGRAM does on a GPU box).
        odd = [rel for rel in files if "\n" in rel]
        files = [rel for rel in files if "\n" not in rel]
        for batch in _argv_batches([searcher_name(rel) for rel in files]):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SearchIncomplete("rg did not finish within the time limit; "
                                       "narrow the path or glob",
                                       matches=matches, engine="rg")
            argv = [*rg_head(self._rg_bin, None, max_results), *rg_tail(pattern),
                    "--", *batch]
            result = await self._host.run(argv, cwd=self.root, timeout=remaining,
                                          max_output_bytes=4_000_000)
            try:
                found, truncated, _ = _grep_outcome(result, result.stdout_bytes, "rg",
                                                    max_results - len(matches))
            except SearchIncomplete as exc:
                raise SearchIncomplete(str(exc), matches=matches + exc.matches,
                                       engine="rg") from None
            matches += found
            if truncated:
                return matches, True, "rg"
        if odd:
            raise SearchIncomplete(
                f"rg was not given every file: {len(odd)} file(s) whose names hold "
                f"a line break were not searched", matches=matches, engine="rg")
        return matches, False, "rg"

    async def _python_grep(self, pattern, files, max_results):
        try:
            regex = re.compile(pattern)
        except re.error as exc:
            raise WorkspaceError(f"invalid regular expression: {exc}") from exc

        # The same time limit rg gets as a subprocess. A thread cannot be
        # killed, so the scan checks the clock itself, between lines.
        deadline = time.monotonic() + GREP_TIME_LIMIT_SECONDS
        stopped = False
        partly: list[str] = []      # files with a line too long to search
        unread: list[str] = []      # listed files that could not be read

        def scan() -> tuple[list[tuple[str, int, str]], bool]:
            nonlocal stopped
            matches: list[tuple[str, int, str]] = []
            for rel in files:
                if time.monotonic() > deadline:
                    stopped = True
                    return matches, False
                full = posixpath.join(self.root, rel)
                try:
                    outcome = _python_grep_file(full, rel, regex, matches,
                                                max_results, deadline)
                except OSError as exc:
                    # Gone since it was listed, or turned into a symlink
                    # (never followed): nothing of it to search. Anything
                    # else (permission denied) leaves it unsearched, which
                    # the answer must say, as rg's exit 2 does.
                    if exc.errno not in (errno.ENOENT, errno.ELOOP):
                        unread.append(rel)
                    continue
                if outcome == "full":
                    return matches, True
                if outcome == "stopped":
                    stopped = True
                    return matches, False
                if outcome == "cut":
                    partly.append(rel)
            return matches, False

        matches, truncated = await asyncio.to_thread(scan)
        if stopped:
            raise SearchIncomplete("python search did not finish within the time "
                                   "limit; narrow the path or glob",
                                   matches=matches, engine="python")
        if (partly or unread) and not truncated:
            # Something listed was not searched: "No matches" (or a list
            # missing its matches) would be a false answer (review round 4,
            # conf19).
            limit_mb = PYTHON_GREP_MAX_LINE_BYTES // (1024 * 1024)
            problems = []
            if partly:
                problems.append(f"skipped lines longer than {limit_mb} MB in "
                                f"{_some(partly)}")
            if unread:
                problems.append(f"could not read {_some(unread)}")
            raise SearchIncomplete("python search " + "; ".join(problems),
                                   matches=matches, engine="python")
        return matches, truncated


# The Python fallback reads every file whole, one line at a time, so a
# regex never sees part of a line (an old 2 MB cut made the tail of a
# longer line a "line" of its own, and missed every match after it). A
# single line is held in memory to be searched; one longer than this is
# skipped, and the search reports itself incomplete.
PYTHON_GREP_MAX_LINE_BYTES = 16 * 1024 * 1024
# How much of a file looks_binary judges (a NUL there, or mostly not UTF-8).
PYTHON_GREP_SNIFF_BYTES = 1 << 20


def _some(names: list[str], shown: int = 5) -> str:
    """The first few names (in display form: a name holding a line break or
    a quote is quoted, so it cannot read as two), and how many more."""
    text = ", ".join(display_name(name) for name in names[:shown])
    return text + (f" and {len(names) - shown} more" if len(names) > shown else "")


def _python_grep_file(full: str, rel: str, regex: re.Pattern,
                      matches: list[tuple[str, int, str]], max_results: int,
                      deadline: float) -> str:
    """Search one file line by line, appending to `matches`. Returns
    "done", "full" (max_results reached), "stopped" (the deadline passed)
    or "cut" (done, but a line too long to hold was not searched). A file
    that is binary, not regular, or a symlink is skipped ("done").

    Lines end at "\\n" only, as rg counts them, so the line numbers agree
    with rg's; a trailing "\\r" is dropped from the text matched."""
    fd = os.open(full, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            return "done"
        if looks_binary(handle.read(PYTHON_GREP_SNIFF_BYTES)):
            return "done"
        handle.seek(0)
        limit = PYTHON_GREP_MAX_LINE_BYTES
        cut = False
        number = 0
        while True:
            if time.monotonic() > deadline:
                return "stopped"
            raw = handle.readline(limit + 1)
            if not raw:
                return "cut" if cut else "done"
            number += 1
            if len(raw) > limit and not raw.endswith(b"\n"):
                # Too long to hold: skip to the end of this line unsearched.
                cut = True
                while raw and not raw.endswith(b"\n"):
                    if time.monotonic() > deadline:
                        return "stopped"
                    raw = handle.readline(limit + 1)
                continue
            line = raw.decode("utf-8", "replace")
            if line.endswith("\n"):
                line = line[:-1]
            if line.endswith("\r"):
                line = line[:-1]
            if regex.search(line):
                if len(matches) >= max_results:
                    return "full"
                matches.append((rel, number, line))


# The most bytes of file names one rg command line carries (the system's
# argument limit is far higher; this leaves room for the environment).
RG_ARGV_BATCH_BYTES = 128 * 1024


def searcher_name(rel: str) -> str:
    """The name rg or grep is given for the root-relative file `rel`:
    `./<rel>`. Both read a bare `-` as standard input even after `--`
    (review round 4, conf8), so a top-level file named `-` would be
    searched as an empty stdin. _parse_grep_output strips the `./` again.
    SEARCH_FILTER_PROGRAM does the same on a GPU box."""
    return "./" + rel


def _argv_batches(files: list[str], limit: int = RG_ARGV_BATCH_BYTES):
    """`files` cut into consecutive lists whose names add up to at most
    `limit` bytes (a single longer name gets a list of its own)."""
    batch: list[str] = []
    size = 0
    for name in files:
        cost = len(name.encode("utf-8", "surrogateescape")) + 1
        if batch and size + cost > limit:
            yield batch
            batch, size = [], 0
        batch.append(name)
        size += cost
    if batch:
        yield batch


# The middle of a remote glob_files / grep_search pipeline: reads the
# listing (the `git\0...` / `find\0...` records the listing script prints)
# on stdin and writes, NUL-separated:
# - mode "list" (glob_files): every listed path outside the git directories;
# - mode "search" (grep_search): the files to search, as "./<path>": those
#   the glob matches (relative to the searched folder) that are plain
#   regular files outside the git directories.
# argv: mode, root, the searched folder's prefix ("" or "dir/"), the glob
# ("" = none). Run as `python3 -I`, like FS_OPS_PROGRAM.
#
# In a repository the listing is two lists: the files, then the tracked
# files deleted from disk. They are separated by ONE EMPTY RECORD (two NULs
# in a row), which no path can be: `git ls-files -z` never prints an empty
# name. It used to be a record spelling `--manifold-deleted--`, which is a
# legal file name: a top-level file called that made every file after it
# read as deleted, and glob_files and grep_search answered "nothing" for a
# full repository (review round 5, conf20). A git listing without the
# separator was cut short and is a failure, never a shorter answer.
#
# A file whose name holds a line break is not handed to rg or grep: both
# print `name NUL line:text NEWLINE`, so such a name reads as a match in
# the file named after the break. The search then exits
# SEARCH_SKIPPED_EXIT and says so on stderr, after writing every other
# name: an answer that leaves a file out says which, never "No matches".
SEARCH_SKIPPED_EXIT = 6
SEARCH_FILTER_PROGRAM = GLOB_RULES_SOURCE + r'''
import posixpath
import sys


def main():
    mode, root, prefix, glob = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    skipped_exit = int(sys.argv[5])
    records = sys.stdin.buffer.read().split(b"\0")
    if records and records[-1] == b"":
        records.pop()
    names = [r.decode("utf-8", "surrogateescape") for r in records]
    engine, rest = (names[0], names[1:]) if names else ("find", [])
    if engine == "git":
        cut = rest.index("")          # ValueError: the listing was cut short
        listed, gone = rest[:cut], set(rest[cut + 1:])
        files = [p for p in dict.fromkeys(listed)
                 if p and p not in gone and not p.endswith("/")]
    else:
        files = [posixpath.normpath(p) for p in rest if p]
    out = sys.stdout.buffer
    if mode == "list":
        for rel in outside_git_dirs(root, files):
            out.write(rel.encode("utf-8", "surrogateescape") + b"\0")
        return
    if glob:
        compiled = glob_segments(glob)
        files = [f for f in files if compiled_glob_match(
            compiled, f[len(prefix):] if prefix and f.startswith(prefix) else f)]
    skipped = 0
    for rel in sorted(regular_files(root, files)):
        if "\n" in rel:
            skipped += 1
            continue
        # "./" first: rg and grep read a bare "-" as stdin, even after "--".
        out.write(b"./" + rel.encode("utf-8", "surrogateescape") + b"\0")
    if skipped:
        out.flush()
        sys.stderr.write("%d file(s) whose names hold a line break were not "
                         "searched\n" % skipped)
        sys.exit(skipped_exit)


main()
'''


# rg is now always given the files to search by name (see the adapters'
# grep), which no glob or ignore file can widen. This stays as a second
# lock: in rg a later glob wins over earlier globs and over ignore files,
# so `-g .git`, `-g '*'` or a `!.git/` line in a .ignore file the model
# wrote cannot whitelist .git back in (all probed).
RG_NEVER_GIT = ["--glob", "!.git"]


def rg_head(rg: str, glob: str | None, max_results: int) -> list[str]:
    """The start of an rg search argv, up to and including the caller's glob.

    --hidden: no dotfile is ever left out. --with-filename: rg leaves the
    name out when it is given a single file, and the parser needs it.
    --max-count is per file; one more than wanted is how a single file
    with too many matches still reads as truncated."""
    argv = [rg, "--no-config", "--hidden", "--with-filename", "--null", "--line-number",
            "--no-heading", "--color", "never", "--max-count", str(max_results + 1)]
    if glob:
        argv += ["--glob", glob]
    return argv


def rg_tail(pattern: str) -> list[str]:
    """The end of an rg search argv: .git excluded last (so it wins over
    every earlier glob), then the pattern."""
    return [*RG_NEVER_GIT, "-e", pattern]


def _rg_searched_no_file(result: ExecResult, body: bytes) -> bool:
    """rg exits 2 with "No files were searched" when the globs left no file
    to search at all. That is an answer (no file matched, so no line did),
    not a failure. Any other rg complaint keeps it a failure."""
    if result.exit_code != 2 or body.strip():
        return False
    complaints = [line for line in result.stderr.splitlines() if line.startswith("rg: ")]
    return (len(complaints) == 1
            and complaints[0].startswith("rg: No files were searched"))


def _grep_outcome(result: ExecResult, body: bytes, engine: str, max_results: int,
                  ) -> tuple[list[tuple[str, int, str]], bool, str]:
    """(matches, truncated?, engine) for a search that finished. A search the
    time limit cut short, or whose engine failed (rg and grep exit 2 when
    some file could not be read), raises SearchIncomplete instead."""
    matches, truncated = _parse_grep_output(body, max_results)
    if result.timed_out:
        why = "did not finish within the time limit; narrow the path or glob"
    elif engine == "rg" and _rg_searched_no_file(result, body):
        return [], False, engine
    elif result.exit_code not in (0, 1):
        detail = result.stderr.strip()[:300]
        why = f"failed (exit {result.exit_code})" + (f": {detail}" if detail else "")
    else:
        return matches, truncated or result.truncated, engine
    raise SearchIncomplete(f"{engine} {why}", matches=matches, engine=engine)


def _parse_grep_output(data: bytes, max_results: int) -> tuple[list[tuple[str, int, str]], bool]:
    """Parse `path\\0LINE:TEXT` lines (rg --null / grep -Z) into matches."""
    matches: list[tuple[str, int, str]] = []
    for raw in data.split(b"\n"):
        if not raw:
            continue
        name, sep, rest = raw.partition(b"\0")
        if not sep:
            continue
        number, colon, text = rest.partition(b":")
        if not colon or not number.isdigit():
            continue
        if len(matches) >= max_results:
            return matches, True
        rel = name.decode("utf-8", "surrogateescape")
        if rel.startswith("./"):
            rel = rel[2:]
        matches.append((rel, int(number), text.decode("utf-8", "replace")))
    return matches, False


DEFAULT_REMOTE_ALLOWED_ROOTS: tuple[str, ...] = ("/workspace/ephemeral", "/lambda/nfs/")


class RemoteGpuWorkspaceAdapter(WorkspaceAdapter):
    """A folder on a GPU instance, reached through `executor` (an SshExecutor).

    The jail rules are the local ones, evaluated on facts the box reports
    (remote_resolve_script). When the root lives on a persistent volume
    (/lambda/nfs/<fs>), every remote action is preceded by the volume's
    mount guard and refuses when it fails: an unmounted path there is the
    instance's boot disk, which dies with the box. Every remote action also
    calls `touch_activity(instance_id)` so the idle reaper sees the use.
    """

    kind = "remote_gpu"
    sandbox = "remote"

    def __init__(self, instance_id: str, root: str, executor: Executor, *,
                 allowed_roots: Iterable[str] = DEFAULT_REMOTE_ALLOWED_ROOTS,
                 touch_activity: Callable[[str], None] | None = None,
                 volume_for: Callable[[str], str | None] = volumes.name_for_path,
                 mount_guard: Callable[[str], str] = volumes.mount_guard,
                 git_bin: str = "git", python_bin: str = "python3",
                 op_timeout: float = 120.0, git_pin: GitPin | None = None):
        if not posixpath.isabs(root):
            raise PathEscape(f"remote root must be absolute: {root!r}")
        self._pin = git_pin          # see WorkspaceAdapter.git_pin
        self.instance_id = instance_id
        self.root = posixpath.normpath(root)
        self.allowed_roots = tuple(allowed_roots)
        if not root_allowed(self.root, self.allowed_roots):
            raise PathEscape(f"{display_name(self.root)} is not under an allowed remote root "
                             f"({', '.join(self.allowed_roots)})")
        self._executor = executor
        self._touch = touch_activity
        self._volume_for = volume_for
        self._mount_guard = mount_guard
        self._git_bin = git_bin
        self._python = python_bin
        self._op_timeout = op_timeout

    def sibling(self, root):
        return RemoteGpuWorkspaceAdapter(
            self.instance_id, root, self._executor, allowed_roots=self.allowed_roots,
            touch_activity=self._touch, volume_for=self._volume_for,
            mount_guard=self._mount_guard, git_bin=self._git_bin,
            python_bin=self._python, op_timeout=self._op_timeout)

    def describe(self) -> dict:
        return {"kind": self.kind, "sandbox": self.sandbox, "root": self.root,
                "instance_id": self.instance_id}

    async def _assert_mounted(self) -> None:
        name = self._volume_for(self.root)
        if name is None:
            return
        try:
            result = await self._executor.run(["bash", "-c", self._mount_guard(name)],
                                              cwd="/", timeout=30.0,
                                              max_output_bytes=65536)
        except OutcomeUnknown as exc:
            # The guard only looks. A link that drops while it runs leaves
            # the request it guards unsent: never "may have run".
            raise WorkspaceUnavailable(
                f"could not check that {volumes.mount_path(name)} is mounted "
                f"({_cause_of(exc)}); the request it guards was never sent") from exc
        except WorkspaceUnavailable:
            raise
        except Exception as exc:
            raise WorkspaceUnavailable(
                f"could not check that {volumes.mount_path(name)} is mounted "
                f"({exc}); nothing was run or written") from exc
        if result.exit_code != 0:
            detail = result.stderr.strip()[:300]
            raise WorkspaceUnavailable(
                f"{volumes.mount_path(name)} is not mounted (or could not be "
                f"checked), so nothing was run or written there. {detail}".strip())

    async def _exec(self, argv_or_script, *, acting: bool, cwd: str | None = None,
                    timeout: float | None = None, env=None, stdin=None,
                    on_output=None, on_start=None,
                    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES) -> ExecResult:
        """Every remote action: touch activity, check the mount (fail
        closed), then run.

        `acting` says whether this command is a request that changes
        something: the model's command, a file write, a ref update. Only
        such a request can end with an unknown outcome (OutcomeUnknown)
        when the link drops. A lookup changes nothing, and whatever request
        was to follow it has not been sent, so a drop during a lookup is a
        plain WorkspaceUnavailable: the tool did not act."""
        if self._touch is not None:
            _call_quietly(self._touch, self.instance_id)
        await self._assert_mounted()
        try:
            return await self._executor.run(
                argv_or_script, cwd=cwd or self.root,
                timeout=self._op_timeout if timeout is None else timeout,
                env=env, stdin=stdin, on_output=on_output, on_start=on_start,
                max_output_bytes=max_output_bytes)
        except OutcomeUnknown as exc:
            if acting:
                raise
            raise WorkspaceUnavailable(
                f"lost the connection to {self.instance_id} during a read-only "
                f"check ({_cause_of(exc)}); the request that was to follow it "
                f"was never sent") from exc

    async def _facts(self, paths, *, base, walk=()):
        joined = [_join(base, p) for p in paths]
        if not joined:
            return []
        result = await self._exec(["bash", "-c",
                                   remote_resolve_script(joined, python=self._python,
                                                         root=self.root, walk=walk)],
                                  acting=False, cwd="/", timeout=RESOLVE_TIMEOUT_SECONDS,
                                  max_output_bytes=GIT_MAX_OUTPUT_BYTES)
        if result.timed_out or result.exit_code != 0:
            # A killed resolver leaves no stderr: say why, never an empty cause.
            detail = (f"the path check timed out after {RESOLVE_TIMEOUT_SECONDS:g} s"
                      if result.timed_out else result.stderr.strip()[:300])
            raise WorkspaceUnavailable(
                f"could not resolve paths on {self.instance_id}: {detail}")
        return _parse_resolve_output(result.stdout_bytes, joined, root=self.root)

    async def realpath(self, path):
        return (await self._facts([path], base=self.root))[0].real

    async def read_bytes(self, path, *, max_bytes):
        facts = await self.resolve_facts(path)
        if not facts.exists:
            raise FileNotFoundError(f"{display_name(path)} does not exist")
        if not facts.is_file:
            raise WorkspaceError(f"{display_name(path)} is not a regular file")
        if self._touch is not None:
            _call_quietly(self._touch, self.instance_id)
        await self._assert_mounted()
        try:
            return await self._executor.read_bytes(facts.real, max_bytes)
        except asyncssh.SFTPError as exc:
            hint = NOT_YOURS if isinstance(exc, asyncssh.SFTPPermissionDenied) else ""
            raise WorkspaceError(f"{display_name(path)}: {exc.reason}{hint}") from exc

    async def write_text(self, path, text):
        real = await self.resolve(path, for_write=True)
        entry = {"path": self._rel(real), "data": text.encode("utf-8"), "mode": None}
        result = (await self.write_entries([entry], replace=False))[0]
        if not result.get("ok"):
            if "Permission denied" in (result.get("detail") or ""):
                result["detail"] += NOT_YOURS
            raise self._results_error(result, path)

    async def git(self, args, *, env=None, timeout=60.0, stdin=None,
                  max_output_bytes=GIT_MAX_OUTPUT_BYTES, acting=True):
        pin = await self.git_pin()
        if pin.work_tree is None:
            return no_repository_result(pin)
        # The pin check runs on the box, in the same command, just before
        # git (GIT_PIN_CHECK_SHELL): no extra round trip.
        result = await self._exec(self._pinned_argv(pin, git_argv(args, git=self._git_bin)),
                                  acting=acting, cwd=self.root, timeout=timeout,
                                  env={**GIT_ENV, **(env or {}), **pin.env()},
                                  stdin=stdin, max_output_bytes=max_output_bytes)
        if git_pin_refused(result):
            raise git_pin_broken(pin)
        return result

    @staticmethod
    def _pinned_argv(pin: GitPin, argv: list[str]) -> list[str]:
        """`argv`, run only after the box's pin check passes."""
        script = ('_hx_w=$1; _hx_g=$2; shift 2\n' + GIT_PIN_CHECK_SHELL
                  + 'exec "$@"\n')
        return ["sh", "-c", script, "manifold-git", pin.work_tree, pin.git_dir, *argv]

    async def _raw_git(self, args):
        return await self._exec(git_argv(args, git=self._git_bin), acting=False,
                                cwd=self.root, timeout=30.0, env=GIT_ENV,
                                max_output_bytes=1_000_000)

    async def _pin_leads(self, pin: GitPin) -> bool:
        result = await self._exec(self._pinned_argv(pin, ["true"]), acting=False,
                                  cwd=self.root, timeout=30.0, max_output_bytes=65536)
        if git_pin_refused(result):
            return False
        if result.exit_code != 0:
            raise WorkspaceUnavailable(
                f"could not check the repository on {self.instance_id}: "
                f"{result.stderr.strip()[:300]}")
        return True

    async def shell(self, command, *, cwd=None, timeout, on_output=None,
                    on_start=None):
        base = await self._base(cwd)
        return await self._exec(command, acting=True, cwd=base, timeout=timeout,
                                on_output=on_output, on_start=on_start)

    async def _fs(self, op: str, payload: dict):
        request = json.dumps({"op": op, "root": self.root, **payload}).encode()
        # -I (isolated) and cwd "/": with plain `python3 -c` the current
        # directory comes first on sys.path, so a json.py the model wrote
        # into the root would run as Manifold's own code on the box (and
        # an honest one would break every file operation). The program
        # joins every path onto the absolute root itself; it needs no cwd.
        # Only "stat" just looks; the others change files.
        result = await self._exec([self._python, "-I", "-c", FS_OPS_PROGRAM],
                                  acting=op != "stat", cwd="/", stdin=request,
                                  max_output_bytes=GIT_MAX_OUTPUT_BYTES)
        if result.exit_code == 127:
            raise WorkspaceUnavailable(
                f"{self._python} is not available on {self.instance_id}; the "
                f"harness needs it for file operations")
        answer = None
        if result.exit_code == 0 and not result.truncated:
            try:
                answer = json.loads(result.stdout)["results"]
            except (ValueError, KeyError, TypeError):
                answer = None
        if answer is not None:
            return answer
        why = (f"timed out after {self._op_timeout:g}s" if result.timed_out
               else f"exit {result.exit_code}")
        detail = f"file operation {op} failed on {self.instance_id} ({why}): " \
                 f"{result.stderr.strip()[-500:]}"
        if op != "stat":
            # The program died (killed, out of memory, the clock) without
            # saying what it did: it may have written or removed some of
            # the files before that, so this is never a plain "failed".
            raise PartialChange(detail.rstrip(": ") + "; it may have changed "
                                "some of the files before it stopped")
        raise WorkspaceError(detail.rstrip(": "))

    async def stat_paths(self, rel_paths):
        if not rel_paths:
            return []
        results = await self._fs("stat", {"paths": list(rel_paths)})
        for item in results:
            if "target" in item:
                item["target"] = bytes.fromhex(item["target"])
        return results

    async def write_entries(self, entries, *, replace):
        if not entries:
            return []
        wire = [{"path": e["path"], "mode": e.get("mode"),
                 "data": base64.b64encode(e["data"]).decode("ascii")}
                for e in entries]
        return await self._fs("write", {"entries": wire, "replace": bool(replace)})

    async def remove_entries(self, rel_paths):
        if not rel_paths:
            return []
        return await self._fs("unlink", {"paths": list(rel_paths)})

    async def remove_empty_dirs(self, rel_dirs):
        if not rel_dirs:
            return []
        return await self._fs("rmdirs", {"dirs": list(rel_dirs)})

    async def remove_git_temp(self, path):
        git_dirs = await self.git_dirs()
        if not self._temp_index_ok(path, git_dirs):
            raise PathEscape(f"refusing to delete {display_name(path)}: not a "
                             f"harness temp index")
        await self._exec(["rm", "-f", "--", path], acting=True, cwd=self.root,
                         timeout=30.0)

    # -- discovery
    def _listing_script(self, rel_base: str, pin: GitPin) -> str:
        """Shell (run from the root) that prints glob_files' listing of
        `rel_base`: `git\\0` and `git ls-files` records (then one empty
        record and the deleted ones; see SEARCH_FILTER_PROGRAM) in a
        repository, else `find\\0` and a plain walk's records. Exits 4 when git fails, and
        GIT_PIN_EXIT when <work tree>/.git no longer leads to the pinned
        repository (git runs with the pin in its environment)."""
        if pin.work_tree is None or not is_within(self.root, pin.work_tree):
            prune = " -o ".join(f"-name {shlex.quote(d)}" for d in sorted(WALK_SKIP_DIRS))
            # "./" first: find reads a starting point named "-x" as an option.
            start = rel_base if rel_base == "." else "./" + rel_base
            return (f"printf 'find\\0'\n"
                    f"find {shlex.quote(start)} \\( {prune} \\) -prune -o "
                    f"\\( -type f -o -type l \\) -print0\n")
        git = shlex.join(git_argv([], git=self._git_bin))
        lit = LITERAL_PATHSPECS
        return (
            f"_hx_w={shlex.quote(pin.work_tree)}; _hx_g={shlex.quote(pin.git_dir)}\n"
            + GIT_PIN_CHECK_SHELL
            + f"printf 'git\\0'\n"
              f"{git} {lit} ls-files -z -co --exclude-standard -- {shlex.quote(rel_base)} || exit 4\n"
              f"printf '\\0'\n"
              f"{git} {lit} ls-files -z -d -- {shlex.quote(rel_base)}\n")

    def _filter_program(self, mode: str, prefix: str = "", glob: str | None = None) -> str:
        return shlex.join([self._python, "-I", "-c", SEARCH_FILTER_PROGRAM, mode,
                           self.root, prefix, glob or "", str(SEARCH_SKIPPED_EXIT)])

    async def list_files(self, pattern, path=None, limit=500):
        """glob_files' listing, filtered on the box (SEARCH_FILTER_PROGRAM,
        mode "list") so nothing inside a git directory, under any name,
        comes back; the glob is then matched here."""
        _, rel_base, _ = await self._list_base(path)
        pin = await self.git_pin()
        script = (
            f"cd {shlex.quote(self.root)} || exit 3\n"
            f"{{\n{self._listing_script(rel_base, pin)}}} | {self._filter_program('list')}\n"
            f"set -- \"${{PIPESTATUS[@]}}\"\n"
            f"if [ \"$1\" -ne 0 ]; then exit \"$1\"; fi\n"
            f"if [ \"$2\" -ne 0 ]; then echo \"choosing the files to list failed "
            f"(exit $2)\" >&2; exit 5; fi\n")
        result = await self._exec(["bash", "-c", script], acting=False, cwd=self.root,
                                  timeout=60.0, env={**GIT_ENV, **pin.env()},
                                  max_output_bytes=GIT_MAX_OUTPUT_BYTES)
        if git_pin_refused(result):
            raise git_pin_broken(pin)
        if result.exit_code != 0:
            raise WorkspaceError(f"listing files failed on {self.instance_id}: "
                                 f"{result.stderr.strip()[:300]}")
        files = _split_z(result.stdout_bytes)
        prefix = self._glob_folder(rel_base, False)
        matched = await asyncio.to_thread(filter_by_glob, pattern, files, prefix)
        return matched[:limit], len(matched) > limit

    async def grep(self, pattern, path=None, glob=None, max_results=100):
        """Search exactly the files glob_files lists, as on the host (see
        LocalWorkspaceAdapter.grep), in ONE round trip: the listing script,
        then SEARCH_FILTER_PROGRAM (the glob, relative to `path`, and the
        regular-file check, by the same rules as on the host), then rg, or
        `grep -E` on a box without rg, given those files by name through
        xargs. A batch with no match (exit 1) is not a failure."""
        _, rel_base, is_file = await self._list_base(path, file_ok=True)
        pin = await self.git_pin()
        prefix = self._glob_folder(rel_base, is_file)
        # One file is a listing of its own, in the words of a plain walk.
        listing = (f"printf 'find\\0%s\\0' {shlex.quote('./' + rel_base)}\n" if is_file
                   else self._listing_script(rel_base, pin))
        rg = [*rg_head("rg", None, max_results), *rg_tail(pattern), "--"]
        grep = ["grep", "-HnIE", "--null", "--color=never", "-m", str(max_results + 1),
                "-e", pattern, "--"]
        each_batch = ('"$@"; c=$?; if [ "$c" -eq 1 ]; then exit 0; fi; exit "$c"')
        script = (
            f"cd {shlex.quote(self.root)} || exit 3\n"
            f"{{\n{listing}}} | "
            f"{self._filter_program('search', prefix, glob)} | {{\n"
            f"  if command -v rg >/dev/null 2>&1; then printf 'rg\\0'; set -- {shlex.join(rg)}\n"
            f"  else printf 'grep\\0'; set -- {shlex.join(grep)}\n"
            f"  fi\n"
            f"  exec xargs -0 -r sh -c {shlex.quote(each_batch)} sh \"$@\"\n"
            f"}}\n"
            # Which part failed: the listing and the filter never mean
            # "no match" (their exit 1 must not read as grep's).
            f"set -- \"${{PIPESTATUS[@]}}\"\n"
            f"if [ \"$1\" -eq {GIT_PIN_EXIT} ]; then exit {GIT_PIN_EXIT}; fi\n"
            f"if [ \"$1\" -ne 0 ]; then echo \"listing files failed (exit $1)\" >&2; exit 4; fi\n"
            # Some names could not be given to the searcher (stderr says
            # which kind); the matches in the other files are still printed.
            f"if [ \"$2\" -eq {SEARCH_SKIPPED_EXIT} ]; then exit {SEARCH_SKIPPED_EXIT}; fi\n"
            f"if [ \"$2\" -ne 0 ]; then echo \"choosing the files to search failed "
            f"(exit $2)\" >&2; exit 5; fi\n"
            f"exit \"$3\"\n")
        result = await self._exec(["bash", "-c", script], acting=False, cwd=self.root,
                                  timeout=GREP_TIME_LIMIT_SECONDS,
                                  env={**GIT_ENV, **pin.env()},
                                  max_output_bytes=4_000_000)
        if git_pin_refused(result):
            raise git_pin_broken(pin)
        data = result.stdout_bytes
        engine, _, body = data.partition(b"\0")
        engine_name = engine.decode("ascii", "replace") or "grep"
        if result.exit_code == SEARCH_SKIPPED_EXIT and not result.timed_out:
            matches, _ = _parse_grep_output(body, max_results)
            raise SearchIncomplete(
                f"{engine_name} was not given every file: "
                f"{result.stderr.strip(chr(10))[-300:]}",
                matches=matches, engine=engine_name)
        return _grep_outcome(result, body, engine_name, max_results)


def _unresolved_reason(value) -> str | None:
    """PathFacts.unresolved from the resolver's answer: None only for an
    explicit "nothing failed" (null). Anything else is a failed lookup,
    even one with no words for it."""
    if value is None:
        return None
    return str(value)[:200] or "the lookup failed"


def _fallback_unresolved(flag: str) -> str | None:
    """PathFacts.unresolved from the shell fallback's fifth flag
    (remote_resolve_script: `u`). None only for "0", and for "" (a row from
    before the flag existed); anything unexpected is unresolved."""
    if flag in ("0", ""):
        return None
    return LOOKUP_LINK_UNCHECKED if flag == "2" else LOOKUP_UNCHECKED


def _parse_resolve_output(raw: bytes, joined: list[str], *,
                          root: str | None = None) -> list[PathFacts]:
    if raw.startswith(b"J"):
        rows = json.loads(raw[1:].decode("utf-8"))
        if len(rows) != len(joined):
            raise WorkspaceUnavailable("the remote resolver answered for the wrong number of paths")
        # "" means "checked: none"; null means "not checked" (no root given).
        # row[8], when the path could not be looked up, says why (the
        # program above always sends it).
        return [PathFacts(asked, row[0], bool(row[1]), bool(row[2]), bool(row[3]),
                          bool(row[4]), git_dir=row[5] or None, plants=row[6] or None,
                          holds_git_dir=row[7] if isinstance(row[7], bool) else None,
                          unresolved=_unresolved_reason(row[8]) if len(row) > 8 else None)
                for asked, row in zip(joined, rows)]
    if raw.startswith(b"N"):
        records = raw[1:].split(b"\0")
        if records and records[-1] == b"":
            records.pop()
        if len(records) != 3 * len(joined):
            raise WorkspaceUnavailable("the remote resolver answered for the wrong number of paths")
        out = []
        for i, asked in enumerate(joined):
            real = records[3 * i].decode("utf-8", "surrogateescape")
            flags = records[3 * i + 1].decode("ascii")
            git_dir = records[3 * i + 2].decode("utf-8", "surrogateescape") or None
            out.append(PathFacts(asked, real, flags[0] == "1", flags[1] == "1",
                                 flags[2] == "1", flags[3] == "1", git_dir=git_dir,
                                 plants=PLANT_UNKNOWN if root else None,
                                 holds_git_dir=WALK_UNAVAILABLE if root else None,
                                 unresolved=_fallback_unresolved(flags[4:5])))
        return out
    raise WorkspaceUnavailable("the remote path resolver gave no usable answer")


class NullWorkspace(WorkspaceAdapter):
    """A session with no workspace: every file, shell or git call refuses.
    The runtime does not offer those tools to the model at all."""

    kind = "none"
    sandbox = "none"
    root = None

    def _refuse(self):
        raise WorkspaceUnavailable("this session has no workspace")

    def describe(self):
        return {"kind": "none", "sandbox": "none", "root": None}

    async def _facts(self, paths, *, base, walk=()):
        self._refuse()

    async def realpath(self, path):
        self._refuse()

    async def resolve_facts(self, path, *, for_write=False, cwd=None):
        self._refuse()

    async def read_bytes(self, path, *, max_bytes):
        self._refuse()

    async def write_text(self, path, text):
        self._refuse()

    async def list_files(self, pattern, path=None, limit=500):
        self._refuse()

    async def grep(self, pattern, path=None, glob=None, max_results=100):
        self._refuse()

    async def shell(self, command, *, cwd=None, timeout, on_output=None, on_start=None):
        self._refuse()

    async def git(self, args, *, env=None, timeout=60.0, stdin=None,
                  max_output_bytes=GIT_MAX_OUTPUT_BYTES, acting=True):
        self._refuse()

    async def is_git_repo(self):
        return False

    async def git_dirs(self):
        return ()

    async def git_pin(self):
        return GitPin(None, None, None, "this session has no workspace")

    async def _raw_git(self, args):
        self._refuse()

    async def _pin_leads(self, pin):
        self._refuse()

    async def judge_operands(self, paths, *, recursive=(), cwd=None):
        self._refuse()

    async def operand_check(self, paths, *, cwd=None):
        self._refuse()

    async def stat_paths(self, rel_paths):
        self._refuse()

    async def write_entries(self, entries, *, replace):
        self._refuse()

    async def remove_entries(self, rel_paths):
        self._refuse()

    async def remove_empty_dirs(self, rel_dirs):
        self._refuse()

    async def remove_git_temp(self, path):
        self._refuse()


# -- root validation (DESIGN 5.3 as superseded by 20.4) -----------------------------------

LOCAL_ROOTS_OFF_MESSAGE = ("Local workspaces are off: allow a folder in Settings, or "
                           "list folders under harness.local_roots in config.yaml")


def _identity(path: Path) -> tuple[int, int] | None:
    """(device, inode) of an existing path, None when it cannot be read."""
    try:
        info = os.stat(path)
    except OSError:
        return None
    return info.st_dev, info.st_ino


def _lineage_ids(path: Path) -> set[tuple[int, int]]:
    """Identities of path and every existing folder above it."""
    found = (_identity(p) for p in (path, *path.parents))
    return {i for i in found if i is not None}


def _inside(path: Path, folder: Path) -> bool:
    """`path` is `folder` or below it.

    By text, and by device and inode: on a case-insensitive disk (the macOS
    default) `~/PROJECTS/DATA` IS `~/projects/data`, though no string
    comparison says so, and resolve() keeps the letter case it was given."""
    if path == folder or folder in path.parents:
        return True
    folder_id = _identity(folder)
    return folder_id is not None and folder_id in _lineage_ids(path)


# The public name the runtime uses to decide whether two local sessions
# share a workspace (one root at or inside the other).
same_or_inside = _inside


def _on_disk_spelling(path: Path) -> Path:
    """The path as the disk spells it, when only the letter case differs.

    macOS keeps whatever case was typed in a resolved path; git and getcwd
    report the disk's spelling, and every later comparison is simpler when
    the root agrees with them. F_GETPATH asks the kernel (probed: it gives
    /Users/x/Desktop for /users/X/desktop). Elsewhere, or if it fails, the
    path unchanged."""
    get_path = getattr(fcntl, "F_GETPATH", None) if fcntl is not None else None
    if get_path is None:
        return path
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return path
    try:
        raw = fcntl.fcntl(fd, get_path, bytes(1024))
    except OSError:
        return path
    finally:
        os.close(fd)
    spelled = os.fsdecode(raw.split(b"\0", 1)[0])
    if spelled.casefold() != str(path).casefold() or _identity(Path(spelled)) != _identity(path):
        return path
    return Path(spelled)


def local_workspaces_off(*, is_windows: bool = False, mock_mode: bool = False,
                         has_api_token: bool = True) -> str | None:
    """Why this backend opens no local workspace, whatever folders are
    allowed, or None when it can."""
    if is_windows:
        return "Local workspaces are not supported on Windows."
    if mock_mode:
        return ("Local workspaces are off in mock mode: mock mode "
                "runs with no API token, so nothing would guard "
                "host execution.")
    if not has_api_token:
        return ("Local workspaces need an API token "
                "(MANIFOLD_API_TOKEN): without one the backend "
                "has no auth, and any web page could reach it and "
                "drive commands on this machine.")
    return None


def resolve_local_folder(path: str) -> Path:
    """The real folder a path names, spelled as the disk spells it, or
    RootRefused when there is none."""
    try:
        root = Path(path).expanduser().resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError):
        raise RootRefused(409, f"{display_name(str(path))} does not exist")
    # ValueError: a null byte in the path.
    except (OSError, RuntimeError, ValueError) as exc:
        raise RootRefused(409, f"{display_name(str(path))} cannot be resolved: {exc}")
    if not root.is_dir():
        raise RootRefused(409, f"{display_name(str(path))} is not a directory")
    return _on_disk_spelling(root)


def refuse_protected_folder(root: Path, *, data_dirs: Iterable[str | os.PathLike],
                            backend_dir: str | os.PathLike, home: str | os.PathLike,
                            secret_files: Iterable[str | os.PathLike] = ()) -> None:
    """RootRefused for a resolved folder no session may ever open, whoever
    allowed it: the last four refusals listed in validate_local_root."""
    home_resolved = Path(home).expanduser().resolve()
    if root == Path(root.anchor) or _identity(root) == _identity(Path(root.anchor)):
        raise RootRefused(409, "The filesystem root can never be a workspace.")
    if _inside(home_resolved, root):
        raise RootRefused(409, f"{display_name(str(root))} is (or contains) your home "
                               f"folder, which "
                               f"can never be a workspace; pick a project folder.")
    protected = [(Path(d).expanduser().resolve(), "Manifold's data folder")
                 for d in data_dirs]
    protected.append((Path(backend_dir).expanduser().resolve(),
                      "Manifold's own backend"))
    for directory, label in protected:
        if _inside(root, directory) or _inside(directory, root):
            raise RootRefused(409, f"{display_name(str(root))} overlaps {label} "
                                   f"({display_name(str(directory))}); a "
                                   f"workspace may not contain it, sit inside it, "
                                   f"or be it.")
    for secret in secret_files:
        # Where the file really is: realpath follows the link, and a missing
        # target is still a path (it may be created there later). Only a
        # root that HOLDS it matters: the path jail keeps a root beside or
        # below it from reaching it. The message names paths, never contents.
        target = Path(os.path.realpath(Path(secret).expanduser()))
        if _inside(target, root):
            raise RootRefused(409, f"{display_name(str(root))} holds "
                                   f"{display_name(str(target))}, which is where "
                                   f"{display_name(str(secret))} really is: a file "
                                   f"Manifold keeps its secrets, its database or "
                                   f"its MCP server settings in; a workspace may "
                                   f"not contain it.")
    root_git = _LOCAL_GIT_RULES["git_dir_at_or_above"](str(root))
    if root_git is not None:
        raise RootRefused(409, git_dir_root_message(str(root), root_git))


def validate_local_root(path: str | None, *, local_roots: Iterable[str],
                        data_dirs: Iterable[str | os.PathLike],
                        backend_dir: str | os.PathLike,
                        home: str | os.PathLike,
                        is_windows: bool = False, mock_mode: bool = False,
                        has_api_token: bool = True,
                        secret_files: Iterable[str | os.PathLike] = ()) -> Path:
    """The resolved local root a session may use, or RootRefused.

    Refused (DESIGN 20.4, owner decisions 2 and 3):
    - everything on Windows, in mock mode, or with no API token (an open
      backend has no auth, so any web page could reach it through DNS
      rebinding and drive host execution);
    - everything when `local_roots` (every allowed folder, from config.yaml
      and from the app: local_folders.LocalFolders.roots) is empty;
    - a root that is not a directory under one of local_roots;
    - `/`, the home folder itself, and any folder that CONTAINS home;
    - a root that is equal to, contains, or is inside a data dir (the
      backend's secrets and database) or the backend package dir (a model
      editing the backend under --reload would run as the backend);
    - a root that holds the file one of `secret_files` really is (the
      .env, the research-key vault, the database): each may be a symlink
      to a file outside the data dir, which the backend keeps and writes
      through (review round 24, contested[0]);
    - a root that is itself, or lies inside, a git directory by the shared
      rule (a bare repository, a mirror, `<repo>/.git/...`).
    """
    off = local_workspaces_off(is_windows=is_windows, mock_mode=mock_mode,
                               has_api_token=has_api_token)
    if off is not None:
        raise RootRefused(409, off)
    allowed = [Path(r).expanduser().resolve() for r in local_roots if str(r).strip()]
    if not allowed:
        raise RootRefused(409, LOCAL_ROOTS_OFF_MESSAGE)
    if path is None or not str(path).strip():
        raise RootRefused(422, "workspace_root is required for a local workspace")
    root = resolve_local_folder(path)
    # Every comparison below is by text AND by device/inode (_inside), so a
    # letter-case variant of a protected folder is still that folder.
    if not any(_inside(root, a) for a in allowed):
        raise RootRefused(409, f"{display_name(str(root))} is not under harness.local_roots "
                               f"or a folder allowed in Settings "
                               f"({', '.join(str(a) for a in allowed)})")
    refuse_protected_folder(root, data_dirs=data_dirs, backend_dir=backend_dir,
                            home=home, secret_files=secret_files)
    return root


def git_dir_root_message(root: str, git_dir: str) -> str:
    """Why a root that is, or lies inside, a git directory is refused
    (review round 5, conf5). Everything in such a folder is git's own data:
    its config can hold a token and its hooks run in the user's own git,
    and none of the rules that keep the harness out of git directories
    could leave anything to work on.

    A root inside one may itself be a work tree (a worktree kept inside a
    bare repository), so "open a work tree instead" is advice only for a
    root that IS the git directory; for the other the advice says where a
    work tree must be (review round 6)."""
    kind = "a git directory (a bare repository, or a folder named .git)"
    shown_root, shown_git_dir = display_name(root), display_name(git_dir)
    if git_dir == root:
        return (f"{shown_root} is itself {kind}, which can never be a workspace; open "
                f"a work tree of the repository instead.")
    return (f"{shown_root} lies inside {shown_git_dir}, which is {kind}; a workspace "
            f"must be outside it. Open a work tree of the repository that lies "
            f"outside {shown_git_dir} (`git worktree add` with a path outside it "
            f"makes one).")


async def validate_remote_root(executor: Executor, root: str | None, *,
                               allowed_roots: Iterable[str] = DEFAULT_REMOTE_ALLOWED_ROOTS,
                               mount_check: Callable[[str], Awaitable[None]] | None = None,
                               python: str = "python3") -> str:
    """The remote real path a remote_gpu session may use, or RootRefused.

    Its real path (as the box reports it) must be under an allowed root; a
    /lambda/nfs/<fs> root must pass `mount_check` (the runtime passes
    orchestrator.assert_mounted_path with refusal=...); it must be a
    directory; and it must not be, or lie inside, a git directory (the
    shared rule, asked of the box in the same round trip).
    """
    asked = root or "/workspace/ephemeral"
    if not posixpath.isabs(asked):
        raise RootRefused(422, "workspace_root must be an absolute path on the instance")
    allowed = tuple(allowed_roots)
    # root="/": the git-dir fact then covers every folder from the
    # filesystem root down to the wanted root itself.
    result = await executor.run(["bash", "-c", remote_resolve_script([asked], python=python,
                                                                     root="/")],
                                cwd="/", timeout=60.0, max_output_bytes=1_000_000)
    if result.exit_code != 0:
        raise RootRefused(409, f"could not resolve {display_name(asked)} on the instance: "
                               f"{result.stderr.strip()[:300]}")
    try:
        facts = _parse_resolve_output(result.stdout_bytes, [asked])[0]
    except WorkspaceUnavailable as exc:
        raise RootRefused(409, str(exc)) from exc
    if facts.unresolved is not None:
        raise RootRefused(409, f"{display_name(asked)} could not be resolved on the "
                               f"instance ({facts.unresolved})")
    if not root_allowed(facts.real, allowed):
        raise RootRefused(409, f"{display_name(asked)} resolves to "
                               f"{display_name(facts.real)}, which is not "
                               f"under {', '.join(allowed)}")
    if mount_check is not None:
        try:
            await mount_check(facts.real)
        except RootRefused:
            raise
        except Exception as exc:
            raise RootRefused(409, getattr(exc, "detail", None) or str(exc)) from exc
    if not facts.is_dir:
        raise RootRefused(409, f"{display_name(asked)} does not exist on the instance "
                               f"(or is not a directory)")
    if facts.git_dir is not None:
        raise RootRefused(409, git_dir_root_message(facts.real, facts.git_dir))
    return facts.real


# -- session scratch (DESIGN 7) ------------------------------------------------------------

SCRATCH_PREFIX = "@scratch/"
SCRATCH_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_TOOL = re.compile(r"[^A-Za-z0-9_-]")


def scratch_dir_for(scratch_root: str | os.PathLike, session_id: str) -> Path:
    """`<scratch_root>/<session_id>`. The id is checked so it can never
    name a different directory."""
    if not _SAFE_TOKEN.fullmatch(session_id or ""):
        raise PathEscape(f"not a session id: {session_id!r}")
    return Path(scratch_root) / session_id


def write_spill(directory: str | os.PathLike, step: int, tool: str, text: str) -> str:
    """Save one spilled tool output; returns its name (`@scratch/<name>`).

    Written once and never modified: O_EXCL with a random suffix, so a
    name can never point at different bytes later.
    """
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    safe_tool = _SAFE_TOOL.sub("_", tool or "tool")[:64] or "tool"
    data = text.encode("utf-8")
    # On Windows there is no O_NOFOLLOW, and without O_BINARY a line end
    # becomes two bytes.
    flags = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
             | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
    for _ in range(10):
        name = f"{int(step):04d}-{safe_tool}-{secrets.token_hex(3)}.txt"
        try:
            fd = os.open(folder / name, flags, 0o600)
        except FileExistsError:
            continue
        try:
            try:
                view = memoryview(data)
                while len(view):
                    view = view[os.write(fd, view):]
            finally:
                os.close(fd)
        except BaseException:
            # A write cut short (a full disk) leaves a file no pointer will
            # ever name: take it away rather than hold the space (round 4).
            try:
                os.unlink(folder / name)
            except OSError:
                pass
            raise
        return name
    raise WorkspaceError("could not pick a free scratch file name")


def resolve_scratch(scratch_root: str | os.PathLike, session_chain: list[str],
                    name: str) -> Path:
    """The file `@scratch/<name>` names for this session.

    `session_chain` is [this session, its parent, the parent's parent, ...]:
    a fork reads its ancestors' spills. The name must be a plain file name
    (no "/", no "..") and must resolve inside that session's directory;
    a symlink there is refused rather than followed.
    """
    if name.startswith(SCRATCH_PREFIX):
        name = name[len(SCRATCH_PREFIX):]
    if not SCRATCH_NAME.fullmatch(name or "") or name in (".", ".."):
        raise PathEscape(f"{display_name(SCRATCH_PREFIX + str(name))} is not a "
                         f"scratch file name")
    # From here on `name` passed SCRATCH_NAME: letters, digits, `._-` only.
    for session_id in session_chain:
        directory = scratch_dir_for(scratch_root, session_id)
        candidate = directory / name
        if os.path.islink(candidate):
            raise PathEscape(f"@scratch/{name} is a symlink; refused")
        if not candidate.is_file():
            continue
        real_dir = os.path.realpath(directory)
        if os.path.dirname(os.path.realpath(candidate)) != real_dir:
            raise PathEscape(f"@scratch/{name} resolves outside the scratch folder")
        return candidate
    raise FileNotFoundError(f"@scratch/{name} does not exist")
