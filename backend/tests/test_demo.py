"""`manifold-backend --demo`: a look around beside the running app (Phase 204).

A real process, as a person starts it in a terminal."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

import desktop
from app import breadcrumb, config, demo as demo_module, main
from app.demo import Demo
from harness_support import PATIENCE_SECONDS


def _get(url: str) -> dict:
    return httpx.get(url, timeout=PATIENCE_SECONDS).raise_for_status().json()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_the_demo_runs_beside_the_app_and_leaves_nothing(tmp_path):
    home, own, temporary = (tmp_path / name for name in ("home", "own", "tmp"))
    for folder in (home, own, temporary):
        folder.mkdir()
    # The person's own Manifold, with a token and a key.
    (own / ".env").write_text("LAMBDA_API_KEY=k\n")
    opened = tmp_path / "opened"
    browser = tmp_path / "browser"
    browser.write_text(f'#!/bin/sh\necho "$1" > "{opened}.new" && mv "{opened}.new" "{opened}"\n')
    browser.chmod(0o755)
    demo = subprocess.Popen(
        [sys.executable, "-u", "desktop.py", "--demo"],
        cwd=Path(desktop.__file__).parent, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "HOME": str(home), "TMPDIR": str(temporary),
             "MANIFOLD_DATA_DIR": str(own), "MANIFOLD_API_TOKEN": "of-the-app",
             "BROWSER": f"{browser} %s"})
    try:
        url = re.search(r"http://127\.0\.0\.1:\d+", demo.stdout.readline())[0]
        assert not url.endswith(":8000")
        status = _get(f"{url}/settings/status")
        assert status["mock"] and status["demo"] and not status["auth_required"]
        assert str(temporary) in status["env_path"]
        assert len(_get(f"{url}/launches")["launches"]) > 5
        # Something to talk to from the start, on a port that is not the usual one.
        end = time.monotonic() + PATIENCE_SECONDS
        while not any(b["model"] == "support-8b" and b["ready"]
                      for b in _get(f"{url}/brains")["brains"]):
            assert time.monotonic() < end, _get(f"{url}/tasks")
            time.sleep(0.1)
        # An agent session to read. Nothing continues it: that would run commands
        # on this computer, and the demo has no token to guard them.
        (session,) = _get(f"{url}/harness/sessions")["sessions"]
        assert session["title"].startswith("Invented example")
        for action, body in (("messages", {"content": "Go on."}), ("resume", {}),
                             ("fork", {"from_step": 5}),
                             ("rollback", {"checkpoint_id": "seed-checkpoint-5"})):
            refused = httpx.post(f"{url}/harness/sessions/{session['id']}/{action}",
                                 timeout=PATIENCE_SECONDS, json=body)
            assert refused.status_code == 409, (action, refused.text)
            assert "Local workspaces are off" in refused.json()["detail"]
        # Nor does one start on the invented machine, and it says why.
        (machine,) = _get(f"{url}/instances")["instances"]
        refused = httpx.post(f"{url}/harness/sessions", timeout=PATIENCE_SECONDS, json={
            "model": "support-8b", "workspace_kind": "remote_gpu",
            "instance_id": machine["id"], "workspace_root": "/lambda/nfs/manifold-data"})
        assert refused.status_code == 409 and "invented" in refused.json()["detail"]
        # A first job runs on the machine from the invented history, and that
        # leaves room for a first launch.
        assert len(_get(f"{url}/instances")["instances"]) == 1
        queued = httpx.post(f"{url}/tasks", timeout=PATIENCE_SECONDS, json={
            "template": "gpu-smoke", "parameters": {}}).raise_for_status()
        end = time.monotonic() + PATIENCE_SECONDS
        while (task := _get(f"{url}/tasks/{queued.json()['task']['id']}"))[
                "status"] in ("queued", "running", "starting"):
            assert time.monotonic() < end, task
            time.sleep(0.1)
        assert task["status"] == "succeeded", task
        # A session in the Workbench shows a tool that works. The mock model
        # called the first one with an argument it does not have.
        httpx.post(f"{url}/tasks", timeout=PATIENCE_SECONDS, json={
            "template": "vllm-serve", "parameters": {"model_id": "org/model"},
        }).raise_for_status()
        while not any(b["model"] == "org/model" and b["ready"]
                      for b in _get(f"{url}/brains")["brains"]):
            assert time.monotonic() < end
            time.sleep(0.1)
        session = httpx.post(f"{url}/harness/sessions", timeout=PATIENCE_SECONDS, json={
            "model": "org/model", "workspace_kind": "none",
            "message": "Which machines are running?"}).raise_for_status().json()
        while (seen := _get(f"{url}/harness/sessions/{session['id']}"))[
                "status"] not in ("completed", "failed", "paused"):
            assert time.monotonic() < end, seen["status"]
            time.sleep(0.1)
        said = json.dumps(seen["turns"])
        assert "manifold-seed" in said and "Mock mode: no model is running" in said, said
        assert "invalid arguments" not in said
        launched = httpx.post(f"{url}/instances", timeout=PATIENCE_SECONDS, json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": _get(f"{url}/filesystems")["filesystems"][0]["name"],
            "ssh_key_name": _get(f"{url}/ssh-keys")["ssh_keys"][0]})
        assert launched.status_code == 202, launched.text
        demo.send_signal(signal.SIGINT)
        said, _ = demo.communicate(timeout=PATIENCE_SECONDS)
    finally:
        demo.kill()
    assert demo.returncode == 0, said
    assert "Traceback" not in said and said.endswith("The demo has ended.\n")
    assert opened.read_text().strip() == url
    assert list(temporary.iterdir()) == []
    assert [p.name for p in own.iterdir()] == [".env"]
    assert not (home / ".config").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("how", ["SIGTERM", "SIGHUP"])
def test_a_demo_that_is_killed_or_loses_its_window_leaves_nothing(tmp_path, how):
    """Only Ctrl+C deleted the files. `kill`, and closing the terminal window,
    left the folder there each time."""
    demo = subprocess.Popen(
        [sys.executable, "-u", "desktop.py", "--demo"],
        cwd=Path(desktop.__file__).parent, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, "HOME": str(tmp_path), "TMPDIR": str(tmp_path), "BROWSER": "true %s"})
    try:
        assert "The Manifold demo is at" in demo.stdout.readline()
        assert len(list(tmp_path.glob("manifold-demo-*"))) == 1
        demo.send_signal(getattr(signal, how))
        said, _ = demo.communicate(timeout=PATIENCE_SECONDS)
    finally:
        demo.kill()
    assert list(tmp_path.glob("manifold-demo-*")) == [], said
    assert demo.returncode == 0 and "Traceback" not in said, said


def test_the_app_names_the_command_and_a_checkout_does_not(monkeypatch):
    assert breadcrumb.demo_command() is None
    monkeypatch.setattr(breadcrumb, "_FROZEN", True)
    monkeypatch.setattr(sys, "executable", "/Applications/My Apps/manifold-backend")
    assert breadcrumb.demo_command() == '"/Applications/My Apps/manifold-backend" --demo'


def test_the_terminal_agent_is_named_as_this_install_starts_it(client, monkeypatch):
    # In a checkout it works in the folder where it is started, not in backend/.
    said = client.get("/settings/status").json()["agent_command"]
    assert said.startswith('uv run --project "') and said.endswith('backend" manifold-agent')
    monkeypatch.setattr(breadcrumb, "_FROZEN", True)
    monkeypatch.setattr(sys, "executable", "/Applications/My Apps/manifold-backend")
    app = '"/Applications/My Apps/manifold-backend" --agent'
    assert client.get("/settings/status").json()["agent_command"] == app
    monkeypatch.setenv("MANIFOLD_PORT", "8123")
    assert client.get("/settings/status").json()["agent_command"] == (
        f"{app} --api-url http://127.0.0.1:8123")
    # So are the two for Claude Code. The page made one up from the folder of
    # the .env, where a source checkout has backend/ and no app has anything.
    status = client.get("/settings/status").json()
    assert status["connect_command"].endswith(
        '-- "/Applications/My Apps/manifold-backend" --mcp')
    assert status["doctor_command"] == '"/Applications/My Apps/manifold-backend" --doctor'


def test_nothing_else_calls_itself_the_demo(client, monkeypatch):
    monkeypatch.setenv("MANIFOLD_DEMO", "1")       # and not in mock mode
    status = client.get("/settings/status").json()
    assert status["mock"] is False and status["demo"] is False and status["demo_command"] is None


# ---- the button (Phase 211) ----

THE_DEMO = [sys.executable, "-u", "desktop.py", "--demo"]
BACKEND = str(Path(desktop.__file__).parent)
# Stands in for the demo where only its first line and its end matter.
SAYS_WHERE = "import sys; print('The Manifold demo is at http://127.0.0.1:1', flush=True); "


@pytest.fixture
def button(client, monkeypatch):
    """The app as its own window reaches it, on this machine."""
    monkeypatch.setattr(main, "from_this_machine", lambda scope: True)
    shown = []
    monkeypatch.setattr(demo_module.webbrowser, "open", shown.append)
    client.shown = shown
    return client


def _outside(tmp_path, monkeypatch) -> tuple[Path, Path]:
    """What the demo is started with. Returns its folder for temporary files,
    and the file that gets the address it opened."""
    temporary, opened = tmp_path / "tmp", tmp_path / "opened"
    temporary.mkdir()
    browser = tmp_path / "browser"
    browser.write_text(f'#!/bin/sh\necho "$1" > "{opened}"\n')
    browser.chmod(0o755)
    monkeypatch.setattr(config, "STARTED_WITH", {
        "PATH": os.environ["PATH"], "HOME": str(tmp_path),
        "TMPDIR": str(temporary), "BROWSER": f"{browser} %s"})
    return temporary, opened


def _until(what) -> None:
    end = time.monotonic() + PATIENCE_SECONDS
    while not what():
        assert time.monotonic() < end
        time.sleep(0.05)


def _gone(url: str) -> bool:
    try:
        httpx.get(f"{url}/health", timeout=2)
    except httpx.HTTPError:
        return True
    return False


@pytest.mark.skipif(sys.platform == "win32", reason="a shell script as browser")
def test_the_app_starts_the_demo_and_ends_it(button, tmp_path, monkeypatch):
    temporary, opened = _outside(tmp_path, monkeypatch)
    # As the app has them from its .env, in its own environment.
    monkeypatch.setenv("LAMBDA_API_KEY", "of-the-person")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "of-the-person")
    button.app.state.demo = Demo(THE_DEMO, cwd=BACKEND)
    assert button.get("/settings/status").json()["demo_url"] is None

    url = button.post("/demo").raise_for_status().json()["demo_url"]
    assert button.get("/settings/status").json()["demo_url"] == url
    status = _get(f"{url}/settings/status")
    assert status["demo"] and status["demo_of_the_app"]
    assert not status["lambda_configured"]
    paid = [b["ref"] for b in _get(f"{url}/brains")["brains"]
            if b["kind"] == "api" and b["ready"]]
    assert paid == []
    _until(opened.exists)

    # Once more shows the one that runs.
    assert button.post("/demo").json()["demo_url"] == url and button.shown == [url]

    assert button.delete("/demo").json() == {"demo_url": None}
    assert button.get("/settings/status").json()["demo_url"] is None
    assert _gone(url) and list(temporary.iterdir()) == []
    assert button.delete("/demo").status_code == 200       # nothing runs: fine


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_the_demo_ends_when_the_app_is_killed(tmp_path, monkeypatch):
    temporary, _ = _outside(tmp_path, monkeypatch)
    app = subprocess.Popen(
        [sys.executable, "-u", "-c",
         "import asyncio, sys\nfrom app.demo import Demo\n"
         "async def main():\n"
         "    print(await Demo(sys.argv[1:]).start())\n"
         "    await asyncio.sleep(600)\n"
         "asyncio.run(main())", *THE_DEMO],
        cwd=BACKEND, text=True, stdout=subprocess.PIPE,
        env=config.STARTED_WITH)
    try:
        url = app.stdout.readline().strip()
        assert _get(f"{url}/health")
    finally:
        app.kill()
        app.wait()
    _until(lambda: _gone(url) and list(temporary.iterdir()) == [])


@pytest.fixture
def ended(tmp_path):
    """Written by the demo when it ends; looked for after the app has stopped."""
    yield tmp_path / "ended"
    _until((tmp_path / "ended").exists)


def test_the_demo_ends_when_the_app_is_quit(ended, button):
    button.app.state.demo = Demo([sys.executable, "-c", SAYS_WHERE +
        "sys.stdin.read(); open(sys.argv[1], 'w').close()", str(ended)])
    button.post("/demo").raise_for_status()
    assert not ended.exists()


def test_the_demo_is_refused_where_it_cannot_run(client, monkeypatch):
    elsewhere = client.post("/demo")
    assert elsewhere.status_code == 403 and "computer Manifold runs on" in elsewhere.text
    monkeypatch.setattr(main, "from_this_machine", lambda scope: True)
    checkout = client.post("/demo")
    assert checkout.status_code == 409 and "mock mode" in checkout.json()["detail"]


def test_a_demo_that_does_not_start_says_why(button, monkeypatch):
    button.app.state.demo = Demo(
        [sys.executable, "-c", "print('one'); print('no room on the disk')"])
    refused = button.post("/demo")
    assert refused.status_code == 409
    assert refused.json()["detail"] == "The demo did not start. no room on the disk"
    # One that says nothing and hangs.
    monkeypatch.setattr(demo_module, "START_SECONDS", 0.2)
    button.app.state.demo = Demo([sys.executable, "-c", "import sys; sys.stdin.read()"])
    assert "did not start within" in button.post("/demo").json()["detail"]
    assert button.get("/settings/status").json()["demo_url"] is None


def test_a_demo_that_died_is_not_shown_as_running(button):
    button.app.state.demo = Demo([sys.executable, "-c", SAYS_WHERE])
    button.post("/demo").raise_for_status()
    _until(lambda: button.get("/settings/status").json()["demo_url"] is None)
    button.post("/demo").raise_for_status()                 # and starts again
    assert button.shown == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sleep")
def test_ending_the_demo_waits_for_nobody_else(button, monkeypatch):
    """A browser that the demo opened lives on, and holds the demo's output."""
    button.app.state.demo = Demo([sys.executable, "-c", SAYS_WHERE +
        "import subprocess; subprocess.Popen(['sleep', '20']); sys.stdin.read()"])
    button.post("/demo").raise_for_status()
    begin = time.monotonic()
    button.delete("/demo").raise_for_status()
    # One that does not listen is ended by force.
    monkeypatch.setattr(demo_module, "STOP_SECONDS", 0.2)
    button.app.state.demo = Demo([sys.executable, "-c", SAYS_WHERE +
                                  "import time; time.sleep(20)"])
    button.post("/demo").raise_for_status()
    button.delete("/demo").raise_for_status()
    assert time.monotonic() - begin < 15
