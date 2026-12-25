"""What a program that Manifold starts finds in its environment (Phase 212).

load_settings puts everything from .env into the backend's own environment, and
a program inherits that unless it is told otherwise."""

import ast
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

from app import config
from app.brains import CliBrainClient
from app.config import for_programs, load_settings
from app.local_runners import LocalRunnerManager
from app.notifications import os_notify

APP = Path(config.__file__).parent
KEYS = ("ANTHROPIC_API_KEY", "LAMBDA_API_KEY", "MANIFOLD_API_TOKEN", "HF_TOKEN",
        "A_KEY_FOR_AN_MCP_SERVER", "https_proxy")


@pytest.fixture
def keys(tmp_path, monkeypatch):
    """A backend that has read a .env with these names, each worth `made-up`."""
    for name in KEYS:
        monkeypatch.setenv(name, "")        # so that it is put back afterwards
        monkeypatch.delenv(name)
    monkeypatch.setattr(config, "STARTED_WITH", dict(os.environ))
    env_file = tmp_path / ".env"
    env_file.write_text("".join(f"{name}=made-up\n" for name in KEYS))
    load_settings(config_path=APP.parents[1] / "config.yaml", env_path=env_file)
    assert all(os.environ[name] == "made-up" for name in KEYS)


def _names_seen(path: Path) -> set[str]:
    return set(json.loads(path.read_text())) & set(KEYS)


def _program(tmp_path, name="claude", say="{}") -> tuple[str, Path]:
    """A program that writes down its environment."""
    program, seen = tmp_path / name, tmp_path / f"{name}.seen"
    program.write_text(
        f"#!{sys.executable}\nimport json, os\n"
        f"open({str(seen)!r}, 'w').write(json.dumps(dict(os.environ)))\n"
        f"print({say!r})\n")
    program.chmod(0o755)
    return str(program), seen


@pytest.mark.skipif(sys.platform == "win32", reason="a script as program")
def test_a_signed_in_program_uses_its_login_and_not_our_key(keys, tmp_path):
    """`claude -p` takes ANTHROPIC_API_KEY whenever it is there, and the API is
    billed, for somebody who chose "your Claude login"."""
    program, seen = _program(tmp_path, say=json.dumps({"result": "pong"}))
    answer = asyncio.run(CliBrainClient("claude", program).chat_completion(
        0, {"messages": [{"role": "user", "content": "ping"}]}))
    assert answer["choices"][0]["message"]["content"] == "pong"
    assert _names_seen(seen) == {"https_proxy"}


@pytest.mark.skipif(sys.platform == "win32", reason="a script as program")
def test_a_model_server_gets_the_token_for_gated_models_alone(keys, tmp_path):
    program, seen = _program(tmp_path, "llama-server")

    async def run():
        await (await LocalRunnerManager._default_spawn([program])).wait()

    asyncio.run(run())
    assert _names_seen(seen) == {"HF_TOKEN", "https_proxy"}


@pytest.mark.skipif(sys.platform == "win32", reason="pty is POSIX-only")
@pytest.mark.parametrize("model", ["", "?model=org/model"])
def test_the_terminal_is_the_persons_own(client, keys, tmp_path, monkeypatch, model):
    program, seen = _program(tmp_path, "shell")
    monkeypatch.setenv("SHELL", program)
    with client.websocket_connect(f"/local/terminal{model}", headers={
            "origin": "http://localhost:3000"}) as ws:
        end = time.monotonic() + 20
        while not (seen.exists() and seen.read_text()):
            assert time.monotonic() < end
            ws.receive_text()
    assert _names_seen(seen) == {"https_proxy"}
    # What a chosen model needs is still there.
    assert ("ANTHROPIC_AUTH_TOKEN" in json.loads(seen.read_text())) is bool(model)


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no such helper")
def test_the_helper_that_shows_a_notification_gets_none(keys, tmp_path, monkeypatch):
    _, seen = _program(tmp_path, "osascript" if sys.platform == "darwin" else "notify-send")
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setitem(config.STARTED_WITH, "PATH", os.environ["PATH"])
    os_notify("a title", "a body")
    assert _names_seen(seen) == {"https_proxy"}


def test_what_the_person_exported_themselves_stays(keys, monkeypatch):
    monkeypatch.setitem(config.STARTED_WITH, "ANTHROPIC_API_KEY", "exported")
    assert for_programs()["ANTHROPIC_API_KEY"] == "exported"


STARTS = {"create_subprocess_exec", "create_subprocess_shell", "Popen", "run",
          "call", "check_call", "check_output"}
WITHOUT_ENV = {"execv", "execvp", "execl", "execlp", "system", "spawnv", "spawnvp",
               "posix_spawn"}


def test_every_place_that_starts_a_program_says_what_it_gets():
    """Leaving `env` out hands over every key."""
    left_out = []
    for path in APP.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            on, name = ast.unparse(node.func.value), node.func.attr
            if on in ("subprocess", "asyncio") and name in STARTS:
                if name == "run" and on == "asyncio":
                    continue
                if any(k.arg == "env" for k in node.keywords):
                    continue
            elif not (on == "os" and name in WITHOUT_ENV):
                continue
            left_out.append(f"{path.relative_to(APP)}:{node.lineno}")
    assert left_out == []
