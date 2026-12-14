"""Phase 119, review round 9: the file tools' diff (app/harness/approvals.py).

- conf1 (class: a diff in a shape git and patch do not write): round 8
  writes a large write_file change as old line, new line, in turn
  (_paired), and put git's "\\ No newline at end of file" marker right
  after the line that lacks its newline. When the new side was shorter and
  ended without a newline, the marker landed mid-hunk with more removed
  lines after it. git apply took it; macOS /usr/bin/patch rejected it as
  malformed. A marker must end its side: after a marker on a removed line
  only added lines may follow, and after one on an added (or context)
  line nothing may follow. A line that lacks its newline now ends its own
  side: the old one comes after every other old line, the new one last of
  all (round 10: not "after every other line of the change"; the old one
  can have added lines after it).

At 20,000 lines or fewer (both versions together) the diff is difflib's,
byte for byte, as before.

No network, no Docker, no real model.
"""

from __future__ import annotations

import difflib
import random
import shutil
import subprocess

import pytest

from app.harness import approvals
from app.harness.approvals import DIFF_MATCH_MAX_LINES, _diff_lines, cap_diff, file_diff
from tests.test_harness_r7_files import _strict_apply

MARKER = "\\ No newline at end of file"
PATCH = shutil.which("patch")

# The finder's hand-picked shapes, every way a final newline can be
# missing, with the old side longer, shorter or as long as the new one.
HAND_PICKED = [
    ("a\nb\nc\nd\n", "X"),                   # new shorter, new no final newline
    ("a", "X\nY\nZ\n"),                      # old shorter, old no final newline
    ("a\nb\nc", "X"),                        # both without, old longer
    ("a", "X\nY\nZ"),                        # both without, new longer
    ("a\nb", "X\nY"),                        # both without, same length
    ("a\nb\n", "X\nY"),                      # new without, same length
    ("a\nb", "X\nY\n"),                      # old without, same length
    ("a", "X"),                              # one line each, both without
    ("a\n", "X"),                            # one line each, new without
    ("a", "X\n"),                            # one line each, old without
    ("k\na\nb\nc\nz", "k\nX\nz"),            # the same last line, both without
    ("a\nb", "a\nb\n"),                      # only the final newline added
    ("a\nb\n", "a\nb"),                      # only the final newline removed
    ("1\n2\n3\n4\na\nb\nc\n", "1\n2\n3\n4\nX"),  # context, then new shorter
    ("", "a\nb"),
    ("a\nb\n", ""),
    ("a\nb\nc", ""),
]


def _random_cases(seed: int, count: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    alpha = ["a\n", "b\n", "c\n", "-\n", "+\n", " \n", "\\ x\n", "---\n", "\n"]
    cases = []
    for _ in range(count):
        old = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 12)))
        new = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 12)))
        if old and rng.random() < 0.5:
            old = old.rstrip("\n") or "q"
        if new and rng.random() < 0.5:
            new = new.rstrip("\n") or "r"
        cases.append((old, new))
    return cases


def _apply_with(tool: list[str], tmp_dir, old: str, diff: str) -> tuple[int, str, str]:
    """Write `old` as f.txt, apply `diff` with `tool`, and return (exit
    code, its output, the file's text after)."""
    tmp_dir.mkdir()
    target = tmp_dir / "f.txt"
    target.write_bytes(old.encode())
    (tmp_dir / "x.diff").write_bytes(diff.encode())
    done = subprocess.run(tool + ["x.diff"] if tool[0] == "git" else tool + ["-i", "x.diff"],
                          cwd=tmp_dir, capture_output=True, text=True)
    text = target.read_bytes().decode() if target.exists() else ""
    return done.returncode, done.stdout + done.stderr, text


# =============================================================================
# conf1: a "No newline at end of file" marker ends its side
# =============================================================================


def test_the_smallest_case_puts_the_marker_last(monkeypatch):
    """The finder's smallest case: the new side ("X", no newline) is
    shorter. Its line comes after the removed lines, as git writes it."""
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    made = file_diff("f.txt", "a\nb\nc\nd\n", "X")
    assert made.text == ("--- a/f.txt\n+++ b/f.txt\n@@ -1,4 +1 @@\n"
                         "-a\n-b\n-c\n-d\n+X\n" + MARKER + "\n")


def test_both_sides_without_a_final_newline_end_old_then_new(monkeypatch):
    """Both last lines lack a newline: the old one and its marker, then
    the new one and its marker, as difflib and git write them."""
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    made = file_diff("f.txt", "a\nb\nc", "X\nY")
    assert made.text == ("--- a/f.txt\n+++ b/f.txt\n@@ -1,3 +1,2 @@\n"
                         "-a\n+X\n-b\n-c\n" + MARKER + "\n+Y\n" + MARKER + "\n")


def test_lines_with_newlines_are_still_paired(monkeypatch):
    """Only the line that lacks its newline moves to the end: the others
    still come old, new, old, new (round 8's pairing)."""
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    made = file_diff("f.txt", "a\nb\nc\nd\n", "X\nY\nZ")
    assert made.text == ("--- a/f.txt\n+++ b/f.txt\n@@ -1,4 +1,3 @@\n"
                         "-a\n+X\n-b\n+Y\n-c\n-d\n+Z\n" + MARKER + "\n")
    made = file_diff("f.txt", "a\nb\nc\nd\n", "X\nY\nZ\n")
    assert made.text == ("--- a/f.txt\n+++ b/f.txt\n@@ -1,4 +1,3 @@\n"
                         "-a\n+X\n-b\n+Y\n-c\n+Z\n-d\n")


@pytest.mark.parametrize("old,new", HAND_PICKED + _random_cases(9, 300))
def test_every_paired_diff_has_git_shape_and_is_exact(monkeypatch, old, new):
    """Threshold 0, so every diff is the paired one. The strict applier
    (test_harness_r7_files._strict_apply) checks that a marker ends its
    side, as git and patch require, and that the diff is exact."""
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    made = file_diff("f.txt", old, new)
    if old == new:
        assert made.text == ""
        return
    assert _strict_apply(made.text, old) == new


@pytest.mark.parametrize("old,new", HAND_PICKED + _random_cases(10, 60))
def test_every_paired_diff_applies_with_git_and_patch(tmp_path, monkeypatch, old, new):
    """git apply and the system's patch (macOS /usr/bin/patch is BSD
    patch, the strict one) both apply each diff and give the new text."""
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    made = file_diff("f.txt", old, new)
    if old == new:
        return
    code, said, text = _apply_with(["git", "apply", "-p1"], tmp_path / "git", old, made.text)
    assert (code, text) == (0, new), (said, made.text)
    if PATCH is None:
        return
    code, said, text = _apply_with([PATCH, "-s", "-p1"], tmp_path / "patch", old, made.text)
    assert (code, text) == (0, new), (said, made.text)


def _random_edits(seed: int, count: int) -> list[tuple[str, str, str, int]]:
    rng = random.Random(seed)
    cases = []
    while len(cases) < count:
        old = "".join(rng.choice(["a\n", "b\n", "ab\n", "\n"]) for _ in range(rng.randint(1, 10)))
        if rng.random() < 0.5:
            old = old.rstrip("\n") or "a"
        needle = rng.choice(["a", "b\n", "\n", "a\nb"])
        if needle in old:
            cases.append((old, needle, rng.choice(["", "X", "X\n", "Y\nZ"]),
                          rng.randint(1, old.count(needle))))
    return cases


@pytest.mark.parametrize("old,needle,replacement,count", _random_edits(12, 60))
def test_every_edit_diff_applies_with_git_and_patch(tmp_path, monkeypatch, old, needle,
                                                    replacement, count):
    """The same class on edit_file's path above the threshold (one block
    per replacement, removed lines before added ones): every diff has
    git's shape and both tools apply it."""
    monkeypatch.setattr(approvals, "DIFF_MATCH_MAX_LINES", 0)
    new = old.replace(needle, replacement, count)
    made = file_diff("f.txt", old, new, replaced=(needle, replacement, count))
    if old == new:
        return
    assert _strict_apply(made.text, old) == new
    code, said, text = _apply_with(["git", "apply", "-p1"], tmp_path / "git", old, made.text)
    assert (code, text) == (0, new), (said, made.text)
    if PATCH is not None:
        code, said, text = _apply_with([PATCH, "-s", "-p1"], tmp_path / "patch", old,
                                       made.text)
        assert (code, text) == (0, new), (said, made.text)


@pytest.mark.skipif(PATCH is None, reason="no patch tool on this machine")
def test_the_finders_large_case_applies_with_patch(tmp_path):
    """The finder's realistic case, default threshold: 25,000 lines become
    the first 100, then 14,899 new lines, then one without a newline."""
    old_lines = [f"line {n}\n" for n in range(25_000)]
    new = "".join(old_lines[:100] + [f"new {n}\n" for n in range(14_899)]) + "new end"
    old = "".join(old_lines)
    made = file_diff("f.txt", old, new)
    assert made.text.endswith("+new end\n" + MARKER + "\n")
    assert made.text.count(MARKER) == 1
    code, said, text = _apply_with([PATCH, "-s", "-p1"], tmp_path / "patch", old, made.text)
    assert (code, text) == (0, new), said
    # The card still shows the new text from the start of the change.
    assert "-line 100\n+new 0\n-line 101\n+new 1\n" in cap_diff(made.text)


# =============================================================================
# Ordinary files: difflib's diff, byte for byte, with or without newlines
# =============================================================================


def _difflib_with_markers(old: str, new: str) -> str:
    out = []
    for line in difflib.unified_diff(_diff_lines(old), _diff_lines(new),
                                     fromfile="a/f.txt", tofile="b/f.txt", n=3):
        out.append(line if line.endswith("\n") else line + "\n" + MARKER + "\n")
    return "".join(out)


@pytest.mark.parametrize("old,new", HAND_PICKED + _random_cases(11, 200))
def test_an_ordinary_diff_is_still_difflibs(old, new):
    """Under the threshold nothing changed: difflib's diff, plus git's
    marker after a line that lacks its newline."""
    assert len(_diff_lines(old)) + len(_diff_lines(new)) <= DIFF_MATCH_MAX_LINES
    made = file_diff("f.txt", old, new)
    assert made.text == _difflib_with_markers(old, new)
    if old != new:
        assert _strict_apply(made.text, old) == new     # git's shape, too


def test_a_large_ordinary_file_with_no_final_newline_is_still_difflibs():
    old_lines = [f"line {n}\n" for n in range(9_000)]
    new_lines = list(old_lines)
    new_lines[10] = "changed\n"
    old = "".join(old_lines) + "tail"
    new = "".join(new_lines) + "other tail"
    assert file_diff("f.txt", old, new).text == _difflib_with_markers(old, new)
