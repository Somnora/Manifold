"""Every browser check in dashboard/e2e is run on GitHub.

One was written in phase 143, passed here, and was never started there."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_every_browser_check_is_in_the_workflow():
    workflow = (REPO / ".github/workflows/test.yml").read_text()
    checks = sorted(p.name for p in (REPO / "dashboard/e2e").glob("*.mjs"))
    assert checks
    assert [name for name in checks if f"node e2e/{name}\n" not in workflow] == []


def test_the_mac_apps_own_window_is_checked_before_a_release():
    workflow = (REPO / ".github/workflows/desktop.yml").read_text()
    build, release = workflow.split("\n  release:\n")
    assert (REPO / "desktop/window-check/check_window.py").is_file()
    assert "../desktop/window-check/check_window.py" in build
    assert "needs: build" in release
