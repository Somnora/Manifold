"""Every browser check in dashboard/e2e is run on GitHub.

One was written in phase 143, passed here, and was never started there."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def test_every_browser_check_is_in_the_workflow():
    workflow = (REPO / ".github/workflows/test.yml").read_text()
    checks = sorted(p.name for p in (REPO / "dashboard/e2e").glob("*.mjs"))
    assert checks
    assert [name for name in checks if f"node e2e/{name}\n" not in workflow] == []
