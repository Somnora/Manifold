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
from app import breadcrumb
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


def test_nothing_else_calls_itself_the_demo(client, monkeypatch):
    monkeypatch.setenv("MANIFOLD_DEMO", "1")       # and not in mock mode
    status = client.get("/settings/status").json()
    assert status["mock"] is False and status["demo"] is False and status["demo_command"] is None
