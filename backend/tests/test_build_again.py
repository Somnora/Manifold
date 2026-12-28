"""scripts/build-again.sh against a stand-in for `gh` (Phase 341).

The release 0.3.5 was not published because GitHub had no Mac free for one of
its three installers."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("jq"), reason="needs bash and jq")

# As GitHub answered for v0.3.5 on 2026-12-27.
BUILT = {"name": "build (windows-2022, msi)", "conclusion": "success",
         "runner_id": 1000004681, "steps": [{}] * 19}
NO_MACHINE = {"name": "build (macos-15, dmg)", "conclusion": "cancelled",
              "runner_id": 0, "steps": []}
BROKEN = {"name": "build (macos-15, dmg)", "conclusion": "failure",
          "runner_id": 1000004690, "steps": [{}] * 7}
NOT_YET = {"name": "release", "conclusion": "skipped", "runner_id": None, "steps": []}

GH = """#!{python}
import json, pathlib, subprocess, sys
here = pathlib.Path({folder!r})
attempts = json.loads((here / "attempts.json").read_text())
calls = here / "reruns"
done = len(calls.read_text().splitlines()) if calls.exists() else 0
if sys.argv[1:3] == ["run", "rerun"]:
    assert sys.argv[3:5] == ["77", "--failed"], sys.argv
    with calls.open("a") as f:
        f.write("again\\n")
    sys.exit(0)
assert sys.argv[1] == "api" and "/actions/runs/77" in sys.argv[2], sys.argv
now = attempts[done]
answer = {{"jobs": now["jobs"]}} if "/jobs" in sys.argv[2] else {{
    "conclusion": now["conclusion"], "status": "completed"}}
sys.exit(subprocess.run(["jq", "-r", sys.argv[4]], input=json.dumps(answer),
                        text=True).returncode)
"""


@pytest.fixture
def again(tmp_path):
    gh = tmp_path / "gh"
    gh.write_text(GH.format(python=sys.executable, folder=str(tmp_path)))
    gh.chmod(0o755)

    def run(*attempts):
        (tmp_path / "attempts.json").write_text(json.dumps(
            [{"conclusion": conclusion, "jobs": jobs} for conclusion, *jobs in attempts]))
        result = subprocess.run(
            ["bash", str(REPO / "scripts/build-again.sh"), "77"],
            capture_output=True, text=True, timeout=30,
            env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
                 "GITHUB_REPOSITORY": "someone/manifold", "WAIT_SECONDS": "0"})
        calls = tmp_path / "reruns"
        return result, len(calls.read_text().splitlines()) if calls.exists() else 0
    return run


WAITED = ("failure", BUILT, NO_MACHINE, NOT_YET)


def test_a_build_that_got_no_machine_is_started_again(again):
    result, reruns = again(WAITED, WAITED, ("success", BUILT))
    assert result.returncode == 0, result.stderr
    assert reruns == 2
    assert "No machine was free for: build (macos-15, dmg)." in result.stdout


def test_it_gives_up_after_three_times_and_says_what_to_do(again):
    result, reruns = again(WAITED, WAITED, WAITED, WAITED)
    assert (result.returncode, reruns) == (1, 3)
    assert "gh run rerun 77 --failed" in result.stdout


@pytest.mark.parametrize("ended", [
    ("failure", BUILT, BROKEN, NOT_YET),
    ("failure", BROKEN, NO_MACHINE, NOT_YET),       # one of each: a person looks
    ("cancelled", BUILT, NO_MACHINE, NOT_YET),      # somebody stopped it
    ("success", BUILT)])
def test_nothing_else_is_started_again(again, ended):
    result, reruns = again(ended)
    assert (result.returncode, reruns) == (0, 0), result.stderr


def test_a_real_failure_ends_the_asking(again):
    result, reruns = again(WAITED, ("failure", BUILT, BROKEN, NOT_YET))
    assert (result.returncode, reruns) == (0, 1)


def test_the_workflow_starts_it_after_a_release_build_only():
    flow = yaml.safe_load((REPO / ".github/workflows/again.yml").read_text(encoding="utf-8"))
    desktop = yaml.safe_load((REPO / ".github/workflows/desktop.yml").read_text(encoding="utf-8"))
    assert flow[True]["workflow_run"]["workflows"] == [desktop["name"]]     # `on` is a yes
    job = flow["jobs"]["again"]
    assert job["permissions"] == {"contents": "read", "actions": "write"}
    assert "run_attempt == 1" in job["if"] and "event == 'push'" in job["if"]
    assert job["steps"][-1]["run"] == './scripts/build-again.sh "$RUN"'
    assert os.access(REPO / "scripts/build-again.sh", os.X_OK)
