"""script-run installed only the requirements.txt of scripts/ itself: a project in
a folder of its own had its packages missing (Phase 504). The template's own
script runs here in a real shell, with a stand-in for pip."""

import subprocess
import sys
from pathlib import Path

import pytest

from app.templates import load_templates

TEMPLATES, _ = load_templates(Path(__file__).resolve().parents[2] / "templates")


@pytest.fixture
def run(tmp_path):
    """Runs a script as the job does; the lines it printed."""
    data = tmp_path / "data"
    programs = tmp_path / "bin"
    programs.mkdir()
    (programs / "pip").write_text('#!/bin/sh\nfor last; do :; done\necho "pip $last"\n')
    (programs / "pip").chmod(0o755)
    (programs / "python").symlink_to(sys.executable)
    runner = TEMPLATES["script-run"].env["RUNNER"].replace("/data", str(data))

    def _run(script: str, *requirements: str) -> list[str]:
        file = data / "scripts" / script
        file.parent.mkdir(parents=True, exist_ok=True)
        (file.parent / "helper.py").write_text("WORD = 'helped'\n")
        file.write_text("import helper, os\nprint(helper.WORD, os.getcwd())\n")
        for folder in requirements:
            (data / "scripts" / folder / "requirements.txt").write_text("x\n")
        done = subprocess.run(["bash", "-c", runner, "manifold", script, "", ""],
                              env={"PATH": f"{programs}:/usr/bin:/bin"}, text=True,
                              capture_output=True, timeout=30)
        assert done.returncode == 0, done.stderr
        return done.stdout.replace(str(data.resolve()), "/data").replace(
            str(data), "/data").splitlines()
    return _run


def test_as_before(run):
    assert run("a.py") == ["helped /data"]
    assert run("a.py", ".") == [
        "manifold: installing /data/scripts/requirements.txt",
        "pip /data/scripts/requirements.txt", "helped /data"]


def test_a_projects_own_come_last(run):
    said = run("my project/src/train.py", ".", "my project", "my project/src")
    assert [line for line in said if line.startswith("pip ")] == [
        "pip /data/scripts/requirements.txt",
        "pip /data/scripts/my project/requirements.txt",
        "pip /data/scripts/my project/src/requirements.txt"]
    assert said[-1] == "helped /data"               # what lies beside it is found
    assert [line for line in run("other/a.py") if line.startswith("pip ")] == [
        "pip /data/scripts/requirements.txt"]       # not those of another project
