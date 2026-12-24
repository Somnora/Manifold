"""The app ships with the Python these tests run on.

v0.3.2 did not: Apple Silicon got 3.15, Intel 3.14 and Windows 3.12, whatever
GitHub's machines had, and the tests ran here on 3.11 (Phase 156)."""

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]


def test_the_tests_run_on_the_python_the_app_ships_with():
    pinned = (BACKEND / ".python-version").read_text().strip()
    assert "%d.%d" % sys.version_info[:2] == pinned
