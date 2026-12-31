"""Whoever is told "Settings, Keys for models" has to find that there.

The Settings page got tabs in Phase 461, and one text went on naming a part that
was gone. Name a card this way, "Settings, <its title>", and it is looked for
here (Phase 472).
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAGE = [ROOT / "dashboard/app/settings/page.tsx",
        ROOT / "dashboard/lib/settingsTabs.ts",
        *(ROOT / "dashboard/components").glob("*.tsx")]
TEXTS = [ROOT / "README.md", ROOT / "config.yaml",
         *(ROOT / "docs").glob("*.md"),
         *(ROOT / "backend/app").rglob("*.py"),
         *(ROOT / "dashboard/app").rglob("*.tsx"),
         *(ROOT / "dashboard/components").glob("*.tsx")]
# "Settings, Keys for models", "Settings -> API access": a name begins with a
# capital letter and goes on to the next mark.
NAMED = re.compile(r"""Settings(?:,| ->| →)\s["*“]*([A-Z][A-Za-z0-9&\- ]+)""")
# Python that has a class of this name first in a list.
CODE = re.compile(r"^(?:Callable|None|Any)\b")


def one_line(text: str) -> str:
    """Without the line breaks in it: of a text in Python, in a comment, in JSX."""
    text = re.sub(r'"\s*\n\s*f?"', "", text)
    text = re.sub(r"\s*\n\s*(?://|#)?\s*", " ", text)
    return text.replace("&amp;", "&").replace("&ldquo;", "").replace("{\" \"}", " ")


def titles() -> set[str]:
    """What stands in a heading or a tab of the Settings page."""
    found: set[str] = set()
    for path in PAGE:
        text = path.read_text(encoding="utf-8")
        found.update(re.findall(r'(?:title=|label: )"([^"]+)"', text))
        found.update(one_line(h).strip()
                     for h in re.findall(r"<h[23][^>]*>([^<{]+)", text))
    return {title.lower() for title in found if title}


def test_every_place_that_is_named_is_there():
    known = titles()
    assert {"keys for models", "api access", "limits & team"} <= known
    named = {}
    for path in TEXTS:
        for name in NAMED.findall(one_line(path.read_text(encoding="utf-8"))):
            if not CODE.match(name):
                named.setdefault(name.strip().lower(), path.name)
    assert len(named) >= 8, named
    # A sentence can go on behind the name, and a title can say more.
    lost = {name: where for name, where in named.items()
            if not any(name.startswith(title) or title.startswith(name)
                       for title in known)}
    assert not lost


@pytest.mark.parametrize("text, name", [
    ("save a key under Settings, Keys for models", "Keys for models"),
    ("Settings -> API access)", "API access"),
    ("**Settings → Connect an agent**", "Connect an agent"),
])
def test_what_counts_as_a_name(text, name):
    assert NAMED.findall(text) == [name]


def test_a_card_that_a_message_names_can_be_clicked():
    """The refusal of a launch said "Settings -> Spending guardrails", and whoever
    read it looked for that in six tabs (Phase 590)."""
    listed = (ROOT / "dashboard/lib/settingsTabs.ts").read_text(encoding="utf-8")
    listed = listed.partition("SETTINGS_CARDS")[2].partition("};")[0]
    cards = dict(re.findall(r'"([^"]+)": "([^"]+)"', listed))
    assert set(name.lower() for name in cards) <= titles()
    named = {name.strip() for path in (ROOT / "backend/app").rglob("*.py")
             for name in NAMED.findall(one_line(path.read_text(encoding="utf-8")))
             if not CODE.match(name)}
    lost = {name for name in named if not any(name.startswith(card) for card in cards)}
    assert named and not lost
