"""Every browser check in dashboard/e2e is run on GitHub.

One was written in phase 143, passed here, and was never started there."""

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def test_every_browser_check_is_run():
    workflow = (REPO / ".github/workflows/test.yml").read_text()
    script = (REPO / "dashboard/e2e/mock-checks.sh").read_text()
    assert "\n          dashboard/e2e/mock-checks.sh\n" in workflow
    listed = script.split("checks=(\n")[1].split("\n)")[0].split()
    checks = sorted(p.stem for p in (REPO / "dashboard/e2e").glob("*.mjs"))
    assert checks and set(listed) <= set(checks)
    assert [name for name in checks if name not in listed
            and f"node e2e/{name}.mjs\n" not in workflow] == []


def test_a_check_that_fails_does_not_hide_the_others():
    """0.3.4 waited: the first failure skipped twelve checks, and whether they
    pass was not known."""
    workflow = yaml.safe_load((REPO / ".github/workflows/test.yml").read_text())
    steps = workflow["jobs"]["modal"]["steps"]
    browser = next(i for i, step in enumerate(steps) if step.get("id") == "browser")
    after = steps[browser + 1:]
    assert len(after) > 8
    assert {step.get("if") for step in after} == {
        "${{ !cancelled() && steps.browser.outcome == 'success' }}"}


def test_the_mac_apps_own_window_is_checked_before_a_release():
    workflow = (REPO / ".github/workflows/desktop.yml").read_text()
    build, release = workflow.split("\n  release:\n")
    assert (REPO / "desktop/window-check/check_window.py").is_file()
    assert "../desktop/window-check/check_window.py" in build
    assert "needs: build" in release
