"""The check of the Mac app's window presses buttons and fills fields by their names.

Only the build of a release runs it. The pages got plainer words in many phases, and
nobody saw that it still looked for "Create Session": the release would have failed
after all its tests had passed (Phase 670)."""

import re

from tests.test_guides_name_buttons import pages
from tests.test_settings_places import ROOT

CHECK = ROOT / "desktop" / "window-check" / "check_window.py"
NAMED = re.compile(r"\b(?:button|enabled|labelled)\('([^']+)'")
OURS = {"manifold-data/"}               # a folder of the made-up machine


def test_what_the_check_presses_is_on_the_pages():
    shown = pages()
    named = set(NAMED.findall(CHECK.read_text(encoding="utf-8"))) - OURS
    assert len(named) >= 12, named
    assert not {name for name in named if name.lower() not in shown}


def test_it_opens_the_part_of_the_settings_that_has_the_keys():
    page = (ROOT / "dashboard/app/settings/page.tsx").read_text(encoding="utf-8")
    assert '{show("models") && <ResearchKeysPanel />}' in page
    assert '"/settings?tab=models"' in CHECK.read_text(encoding="utf-8")
