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
from app.brains import CliBrainClient, which_with_fallback
from app.config import for_programs, load_settings
from app.harness import mcp_client
from app.harness.workspace import host_locale
from app.local_runners import LocalRunnerManager
from app.notifications import os_notify
from tests.conftest import local_terminal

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
    with local_terminal(client, model) as ws:
        end = time.monotonic() + 20
        while not (seen.exists() and seen.read_text()):
            assert time.monotonic() < end
            ws.receive_text()
    assert _names_seen(seen) == {"https_proxy"}
    # What a chosen model needs is still there.
    assert ("ANTHROPIC_AUTH_TOKEN" in json.loads(seen.read_text())) is bool(model)


@pytest.mark.skipif(sys.platform == "win32", reason="pty is POSIX-only")
@pytest.mark.parametrize("started_from, language", [
    ({}, None),         # Finder
    ({"TERM": "dumb", "TERM_PROGRAM": "vscode", "LANG": "de_DE.UTF-8"}, "de_DE.UTF-8")])
def test_the_terminal_says_what_it_is(client, keys, tmp_path, monkeypatch,
                                      started_from, language):
    program, seen = _program(tmp_path, "shell")
    monkeypatch.setenv("SHELL", program)
    monkeypatch.setattr(config, "STARTED_WITH", {
        **{name: value for name, value in os.environ.items()
           if not name.startswith(("TERM", "LANG", "LC_", "COLORTERM"))}, **started_from})
    with local_terminal(client) as ws:
        end = time.monotonic() + 20
        while not (seen.exists() and seen.read_text()):
            assert time.monotonic() < end
            ws.receive_text()
    env = json.loads(seen.read_text())
    assert (env["TERM"], env["COLORTERM"]) == ("xterm-256color", "truecolor")
    assert "TERM_PROGRAM" not in env
    assert env["LANG"] == (language or host_locale())


@pytest.mark.skipif(sys.platform == "win32", reason="pty is POSIX-only")
@pytest.mark.parametrize("started_in, opens_in", [("/", "home"), ("work", "work")])
def test_the_terminal_opens_where_a_person_works(client, tmp_path, monkeypatch,
                                                 started_in, opens_in):
    for name in ("home", "work"):
        (tmp_path / name).mkdir()
    program, seen = tmp_path / "shell", tmp_path / "seen"
    program.write_text(f"#!/bin/sh\npwd -P > '{seen}'\n")
    program.chmod(0o755)
    monkeypatch.setenv("SHELL", str(program))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / started_in)            # "/" stays "/"
    with local_terminal(client) as ws:
        end = time.monotonic() + 20
        while not (seen.exists() and seen.read_text()):
            assert time.monotonic() < end
            ws.receive_text()
    assert seen.read_text().strip() == str((tmp_path / opens_in).resolve())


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


@pytest.fixture
def from_finder(tmp_path, monkeypatch):
    """A backend with the PATH that a Mac app gets, and the folder where this
    person's programs are. One of them is `node`, here a Python by that name."""
    folder = tmp_path / "npm-global"
    folder.mkdir()
    (folder / "node").symlink_to(sys.executable)
    bare = "/usr/bin:/bin:/usr/sbin:/sbin"
    monkeypatch.setattr(config, "WELL_KNOWN_BIN_DIRS", (str(folder),))
    monkeypatch.setattr(config, "NVM_FOLDERS", ())
    monkeypatch.setattr(config, "STARTED_WITH", {**os.environ, "PATH": bare})
    monkeypatch.setenv("PATH", bare)

    def install(name: str, text: str) -> str:
        (folder / name).write_text(f"#!/usr/bin/env node\n{text}")
        (folder / name).chmod(0o755)
        return str(folder / name)

    return install


@pytest.mark.skipif(sys.platform == "win32", reason="a script as program")
def test_a_program_from_npm_finds_its_node(from_finder):
    """It said "env: node: No such file or directory" (Phase 353)."""
    gemini = from_finder("gemini", "import sys; print('pong to', sys.stdin.read()[-4:])")
    answer = asyncio.run(CliBrainClient("gemini", gemini).chat_completion(
        0, {"messages": [{"role": "user", "content": "ping"}]}))
    assert answer["choices"][0]["message"]["content"].startswith("pong to")


@pytest.mark.skipif(sys.platform == "win32", reason="a script as program")
@pytest.mark.parametrize("started_in, works_in", [("/", "home"), ("work", "work")])
async def test_an_mcp_server_is_found_by_its_name_alone(
        from_finder, tmp_path, monkeypatch, started_in, works_in):
    """As in {"command": "npx"}, which is how most of them are described. It does
    not work in `/`, where the app does: "." would be the whole disk."""
    for name in ("home", "work"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path / started_in)            # "/" stays "/"
    # The real Python and its packages, which a link to it does not know.
    from_finder("npx", (
        "import sys\n"
        f"sys.path[:0] = {[p for p in sys.path if p]!r}\n"
        "from mcp.server.fastmcp import FastMCP\n"
        "server = FastMCP('tiny')\n"
        "import os\ndef where() -> str:\n    return os.getcwd()\n"
        "server.tool()(where)\nserver.run()\n"))
    (entry,) = mcp_client.load_mcp_config(
        json.dumps({"mcpServers": {"tiny": {"command": "npx"}}}), environ={}).servers
    async with mcp_client.default_connector(entry) as session:
        tools, _ = await mcp_client.list_all_tools(session)
        there = await session.call_tool("where", {})
    assert [tool.name for tool in tools] == ["where"]
    assert there.content[0].text == str((tmp_path / works_in).resolve())


@pytest.mark.parametrize("aliases, version", [
    ({}, "v24.11.0"),                                       # none was chosen: the newest
    ({"default": "22"}, "v22.9.0"),
    ({"default": "v9.1.0"}, "v9.1.0"),
    ({"default": "lts/*", "lts/*": "lts/jod", "lts/jod": "v22.3.0"}, "v22.3.0"),
    ({"default": "2"}, "v24.11.0"),                         # "2" is no beginning of "22"
    ({"default": "node"}, "v24.11.0"),
    ({"default": "default"}, "v24.11.0")])
@pytest.mark.skipif(sys.platform == "win32", reason="nvm for Windows is another program")
def test_a_program_that_was_installed_with_nvm_is_found(
        tmp_path, monkeypatch, aliases, version):
    for one in ("v9.1.0", "v22.3.0", "v22.9.0", "v24.11.0"):
        folder = tmp_path / "versions/node" / one / "bin"
        folder.mkdir(parents=True)
        (folder / "codex").write_text("#!/bin/sh\n")
        (folder / "codex").chmod(0o755)
    (tmp_path / "alias/lts").mkdir(parents=True)
    for name, of in aliases.items():
        (tmp_path / "alias" / name).write_text(of + "\n")
    monkeypatch.setattr(config, "WELL_KNOWN_BIN_DIRS", ())
    monkeypatch.setattr(config, "NVM_FOLDERS", (str(tmp_path / "none"), str(tmp_path)))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    chosen = str(tmp_path / "versions/node" / version / "bin")
    assert which_with_fallback("codex") == chosen + "/codex"
    assert config.search_path("/usr/bin:/bin") == f"/usr/bin:/bin:{chosen}"


def test_the_persons_own_order_stays(monkeypatch):
    monkeypatch.setattr(config, "NVM_FOLDERS", ())
    monkeypatch.setattr(config, "WELL_KNOWN_BIN_DIRS", ("/a", "/b"))
    assert config.search_path(os.pathsep.join(["/b", "", "/c"])) == os.pathsep.join(
        ["/b", "/c", "/a"])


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
