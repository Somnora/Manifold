"""Whoever reads "click **Terminal**" in a guide has to find that on a page.

Pages got plainer words in many phases, and the guides went on naming "Boost
Next Turn to Deep Model" (Phase 523). Name a button, tab or part this way, in
bold behind press, click, choose, tick, open, under or an arrow, and it is
looked for here.
"""

import re

from tests.test_settings_places import ROOT, one_line

NAMED = re.compile(
    r"(?:\b(?:press|click|choose|tick|open|under|behind the)|->|→)\s+\*\*([^*]+)\*\*",
    re.IGNORECASE)
NOT_OURS = {"open anyway"}             # macOS's own


def pages() -> str:
    """What the pages can show: their code without the remarks in it."""
    files = [path for folder in ("app", "components", "lib")
             for path in (ROOT / "dashboard" / folder).rglob("*.ts*")]
    code = "\n".join(re.sub(r"(?m)^\s*//.*$", "", path.read_text(encoding="utf-8"))
                     for path in files)
    return one_line(code).lower()


def test_what_a_guide_says_to_press_is_there():
    shown = pages()
    jobs = {path.stem for path in (ROOT / "templates").glob("*.yaml")}
    named = {}
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for name in NAMED.findall(path.read_text(encoding="utf-8")):
            named.setdefault(" ".join(name.split()).lower().rstrip("."), path.name)
    assert len(named) >= 15, named
    lost = {name: where for name, where in named.items()
            if name not in shown and name not in jobs | NOT_OURS}
    assert not lost
