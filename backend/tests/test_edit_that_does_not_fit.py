"""An edit whose old_text is not in the file as written (Phase 186).

Real small models copied text wrongly, were shown three single lines, and
failed again: by indenting the block as in another place, by leaving out a
comment, by guessing.
"""

import textwrap

import pytest

from app.harness.tools.files import EXCERPT_LINES, ToolProblem, plan_edit

WORDS = '''\
def count_words(text):
    """How often each word occurs."""
    counts = {}
    for word in text.split():
        word = word.lower()
        if word in counts:
            counts[word] += 1
        else:
            counts[word] = 0
    return counts


def longest(words):
    best = ""
    for word in words:
        if len(word) > len(best):
            best = word
    return best
'''
OLD = "if word in counts:\n    counts[word] += 1\nelse:\n    counts[word] = 0"
NEW = "if word in counts:\n    counts[word] += 1\nelse:\n    counts[word] = 1"


def plan(old, new="x", content=WORDS, **more):
    return plan_edit(content, old, new, replace_all=more.get("replace_all", False), path="words.py")


def refusal(old, new="x", content=WORDS):
    with pytest.raises(ToolProblem) as caught:
        plan(old, new, content)
    return str(caught.value)


@pytest.mark.parametrize("by", [0, 2, 4, 12, 16])
@pytest.mark.parametrize("end", ["", "\n"])
def test_a_block_indented_as_a_whole_differently_fits(by, end):
    old, new = (textwrap.indent(text, " " * by) + end for text in (OLD, NEW))
    done = plan(old, new)
    assert done.updated == WORDS.replace("counts[word] = 0", "counts[word] = 1")
    assert (done.moved, done.count, done.lines) == (True, 1, [6])
    # What the card and the diff show is the text as it is written.
    assert done.old in WORDS and done.new in done.updated


def test_text_that_is_there_is_taken_as_it_is():
    done = plan("best = word", "best = word  # longer")
    assert done.moved is False and "            best = word  # longer\n" in done.updated


def test_blank_lines_and_new_ones_are_kept():
    content = "class A:\n    def f(self):\n        a = 1\n\n        return a\n"
    done = plan("def f(self):\n    a = 1\n\n    return a", "def f(self):\n    a = 2\n\n\n    return a",
                content)
    assert done.updated == "class A:\n    def f(self):\n        a = 2\n\n\n        return a\n"


@pytest.mark.parametrize("old, new, content", [
    # two places: which one is not known
    ("  x = 1\n  y = 2", "  x = 3", "if a:\n    x = 1\n    y = 2\nelse:\n    x = 1\n    y = 2\n"),
    # the lines are not indented towards each other as in the file
    ("if word in counts:\n  counts[word] += 1", "pass", WORDS),
    # one of the new lines is further left than all the old ones
    ("    if word in counts:\n        counts[word] += 1", "pass", WORDS),
    # as text it is inside other lines, too, and each of them would change
    ("    }", "    };", "a = {}\nb = {\n}\n"),
    ("   \n  ", "x", "a\n\n\nb\n"),
])
def test_what_is_not_certain_is_not_guessed(old, new, content):
    assert "was not found in words.py" in refusal(old, new, content)


def test_a_refusal_shows_the_files_own_lines_there():
    said = refusal("for word in text.split():\n    if word in counts:")
    assert said == (
        "old_text was not found in words.py. The closest place is line 4. (Line 15 is similar, "
        "too.) Lines 3 to 7 of the file are:\n"
        "    counts = {}\n    for word in text.split():\n        word = word.lower()\n"
        "        if word in counts:\n            counts[word] += 1\n[end of the lines]\n"
        "Copy old_text from these lines exactly, whitespace included, and send the edit again.")


def test_the_place_is_where_the_following_lines_are():
    content = "a = load()\nsave(a)\n\na = load()\ncheck(a)\nsave(a)\n"
    assert "The closest place is line 4." in refusal("a = load()\ncheck(a)\nstore(a)", content=content)


def test_a_long_text_shows_the_lines_around_the_difference():
    lines = [f"value_{i} = {i}" for i in range(300)]
    content = "\n".join(lines) + "\n"
    said = refusal("\n".join(lines[10:200]).replace("value_150 = 150", "value_150 = 15"),
                   content=content)
    shown = said.split("are:\n")[1].split("\n[end")[0].split("\n")
    assert "value_150 = 150" in shown and len(shown) <= EXCERPT_LINES
    wide = refusal("start = 1", content="start = 2\n" + "x" * 1900 + "\n" + "y" * 1900 + "\n")
    assert len(wide) < 4600


def test_files_with_windows_line_ends_show_lines_too():
    said = refusal("b = 1\nd = 1", content="a = 1\r\nb = 1\r\nc = 1\r\n")
    assert "Lines 1 to 3 of the file are:\na = 1\nb = 1\nc = 1\n[end" in said
