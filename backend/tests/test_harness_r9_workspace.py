"""Phase 119 review round 9: the workspace fixes.

conf0  SANITIZE_REMOTE_LIBRARY_PATH split LD_LIBRARY_PATH on ":" only, but
       the glibc loader splits it on ":" AND ";" (ld.so(8); dl-load.c
       fillin_rpath(..., ":;")). So `/usr/local/cuda/lib64;` kept a piece
       that starts with "/", and the loader still read an empty entry (the
       current folder, which is the workspace) after the ";". The
       sanitizer now splits on both separators and rejoins with ":".
       PATH is split on ":" only (by bash and execvp), so it is unchanged.
conf6  One command's recursive operands share one walk budget (round 8).
       An operand reached after the budget ran out was never walked, yet
       its card said it held "more than 20,000" folders. The card now
       states the command's budget, which is true for every operand.

Nothing here runs Docker, opens SSH or touches the network. The "remote"
side is LocalBashConnection: local bash against the same temp dir.
"""

from __future__ import annotations

import shlex
import subprocess

import pytest

from app.harness import workspace as ws
from tests.harness_support import isolate_home
from tests.test_harness_r5_workspace import (
    _ctx_for,
    _shell,
    assert_asks,
    real,
)
from tests.test_harness_r8_workspace import _box_with_profile

# The shells a sanitizer line runs in: the login bash on a box and in
# Docker, and plain sh (on macOS, bash in POSIX mode).
SHELLS = ["/bin/bash", "/bin/sh"]


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def _run(shell: str, script: str) -> str:
    """`script` in `shell` with a known environment (nothing inherited
    from the test runner's LD_LIBRARY_PATH or PATH)."""
    done = subprocess.run([shell, "-c", script], capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin"}, timeout=20)
    assert done.returncode == 0, done.stderr
    assert done.stderr == "", done.stderr
    return done.stdout


# =============================================================================
# conf0: LD_LIBRARY_PATH is split on both of the loader's separators
# =============================================================================

# (value before, value after). None: the variable is unset.
LIBRARY_CASES = [
    # The finding's cases: a ";" inside a piece that starts with "/".
    ("/usr/local/cuda/lib64;", "/usr/local/cuda/lib64"),
    ("/opt/a;lib:/opt/b", "/opt/a:/opt/b"),
    ("/x;;/y", "/x:/y"),
    (";/x", "/x"),
    ("/x;.", "/x"),
    # Round 8's ":" cases, unchanged.
    (":/x", "/x"),
    ("/usr/local/cuda/lib64:", "/usr/local/cuda/lib64"),
    ("lib::.", None),
    # Nothing absolute left, or nothing at all: unset, never "".
    (";", None),
    ("lib;.", None),
    ("", None),
    (None, None),
    # Ordinary values pass through as they are; a space or a glob
    # character inside an entry is not a separator.
    ("/usr/local/cuda/lib64", "/usr/local/cuda/lib64"),
    ("/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu",
     "/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu"),
    ("/opt/my libs:/opt/*", "/opt/my libs:/opt/*"),
]


def _set(value: str | None) -> str:
    if value is None:
        return "unset LD_LIBRARY_PATH"
    return "export LD_LIBRARY_PATH=" + shlex.quote(value)


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("before,after", LIBRARY_CASES)
def test_the_library_path_keeps_only_absolute_entries_split_on_colon_and_semicolon(
        shell, before, after):
    out = _run(shell, f'{_set(before)}; {ws.SANITIZE_REMOTE_LIBRARY_PATH}; '
                      'printf "%s" "${LD_LIBRARY_PATH-UNSET}"')
    assert out == ("UNSET" if after is None else after), (before, out)
    # What the loader would see: every piece, split on BOTH separators, is
    # absolute. An empty piece is the current folder (the workspace).
    if after is not None:
        assert all(piece.startswith("/") for piece in out.replace(";", ":").split(":")), out


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("before", ["/usr/local/cuda/lib64;", None, ""])
def test_the_library_path_line_survives_nounset(shell, before):
    """A profile's `set -u` stays on after it: the line must not fail on an
    unset LD_LIBRARY_PATH, nor leave its helper variable behind."""
    out = _run(shell, f'{_set(before)}; set -u; {ws.SANITIZE_REMOTE_LIBRARY_PATH}; '
                      'printf "%s|%s" "${LD_LIBRARY_PATH-UNSET}" "${_ml-GONE}"')
    expected = "/usr/local/cuda/lib64" if before else "UNSET"
    assert out == f"{expected}|GONE", out


@pytest.mark.parametrize("shell", SHELLS)
def test_path_is_still_split_on_colon_only(shell):
    """bash and execvp split PATH on ":" only: a ";" there is part of a
    folder's name, and the PATH sanitizer leaves it alone."""
    out = _run(shell, f"PATH='/usr/bin;x:/bin:'; {ws.SANITIZE_REMOTE_PATH}; "
                      'printf "%s" "$PATH"')
    assert out == "/usr/bin;x:/bin", out


@pytest.mark.parametrize("shell", SHELLS)
def test_manifold_own_remote_commands_get_the_same_library_path(shell):
    """remote_env_exports (Manifold's own git and helpers, run from the
    workspace root) uses the same line."""
    out = _run(shell, "export LD_LIBRARY_PATH='/usr/local/cuda/lib64;'\n"
                      + ws.remote_env_exports()
                      + '\nprintf "%s" "${LD_LIBRARY_PATH-UNSET}"')
    assert out == "/usr/local/cuda/lib64", out


async def test_a_box_profile_with_a_semicolon_leaves_no_empty_library_entry(tmp_path):
    """The finding's profile line: CUDA's prepend written with ";" to a
    variable that was unset. After the profile the command sees only the
    absolute entry."""
    _, adapter, _, _ = _box_with_profile(
        tmp_path, 'export LD_LIBRARY_PATH="/usr/local/cuda/lib64;$LD_LIBRARY_PATH"\n')
    result = await adapter.shell('printf "%s" "${LD_LIBRARY_PATH-UNSET}"', timeout=20)
    assert result.stdout == "/usr/local/cuda/lib64", result.stdout


# =============================================================================
# conf6: the card states the command's walk budget, not a size for the folder
# =============================================================================

def _big_and_small(tmp_path):
    """`big` holds 9 folders, `small` is one empty folder. No git dir."""
    root = real(tmp_path) / "plain"
    for i in range(8):
        (root / "big" / f"d{i}").mkdir(parents=True)
    (root / "small").mkdir(parents=True)
    return root


@pytest.mark.parametrize("side", ["local", "remote", "docker"])
async def test_a_folder_never_walked_is_not_said_to_hold_too_many(tmp_path, monkeypatch,
                                                                  side):
    root = _big_and_small(tmp_path)
    ctx, registry, _ = await _ctx_for(side, root, tmp_path)
    monkeypatch.setattr(ws, "HOLDS_GIT_DIR_MAX_DIRS", 5)
    # Round 25: the same verdict now also covers a folder that could not
    # be listed, and the card names both causes.
    budget = ("could not check every folder: one could not be listed, or this "
              "command's check passed its limit of 5 folders or 2 seconds in all")
    # big ran the budget out; small, one empty folder, was never walked.
    command = "rg a big small"
    prepared = await _shell(registry, ctx, command)
    assert_asks(prepared, command)                      # gating is unchanged
    assert prepared.risk.reasons == [
        f"may read a git directory recursively: big ({budget})",
        f"may read a git directory recursively: small ({budget})",
    ], prepared.risk.reasons
    assert not any("more than" in reason for reason in prepared.risk.reasons)
    # Alone, small is checked and free; so is the order the other way round.
    prepared = await _shell(registry, ctx, "rg a small big")
    assert prepared.risk.reasons == [
        f"may read a git directory recursively: big ({budget})"], prepared.risk.reasons
