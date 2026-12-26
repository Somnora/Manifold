"""What Windows does differently, tried on whatever runs the tests (Phase 218).

Nothing of ours runs its tests on Windows. The release build there starts the
packaged program once (scripts/check-packaged-backend.py).
"""

import ast
import io
import ntpath
import os
import sys
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from app import agent_cli, config, data_safety, mcp_server
from app.brains import BrainRegistry
from app.config import load_settings
from app.harness.workspace import write_spill
from app.policy import PolicyError, load_policy

APP = Path(config.__file__).parent


def _names_no_encoding(call: ast.Call) -> bool:
    name = getattr(call.func, "attr", getattr(call.func, "id", ""))
    given = {k.arg: k.value for k in call.keywords}
    if "encoding" in given:
        return False
    if name in ("read_text", "write_text", "RotatingFileHandler", "FileHandler"):
        return True
    if ast.unparse(call.func).startswith("subprocess."):
        return ast.unparse(given.get("text", ast.Constant(False))) == "True"
    if name not in ("open", "fdopen") or ast.unparse(call.func) in (
            "os.open", "tarfile.open", "webbrowser.open"):
        return False
    # The mode is the first argument that can be one, or it is left out.
    modes = [c.value for a in [*call.args, *given.values()] for c in ast.walk(a)
             if isinstance(c, ast.Constant) and isinstance(c.value, str)
             and c.value and set(c.value) <= set("rwxab+t")]
    return not any("b" in mode for mode in modes)


def test_every_text_file_says_its_encoding():
    """Without one Windows takes cp1252. The app's first start there wrote a
    config.yaml that its second line of code could not read any more."""
    left_out = []
    for path in [*APP.rglob("*.py"), APP.parent / "desktop.py"]:
        nodes = list(ast.walk(ast.parse(path.read_text(encoding="utf-8"))))
        # What is awaited is a workspace's own read_text, always UTF-8.
        awaited = {id(n.value) for n in nodes if isinstance(n, ast.Await)}
        left_out += [f"{path.name}:{n.lineno}" for n in nodes
                     if isinstance(n, ast.Call) and id(n) not in awaited
                     and _names_no_encoding(n)]
    assert left_out == []


def test_a_config_from_notepad_is_read(tmp_path):
    file = tmp_path / "config.yaml"
    file.write_bytes(b"\xef\xbb\xbfguardrails:\r\n  max_hourly_spend_usd: 7\r\n")
    settings = load_settings(config_path=file, env_path=tmp_path / ".env")
    assert settings.guardrails.max_hourly_spend_usd == 7


def test_a_file_in_another_encoding_is_named_and_not_guessed_at(tmp_path):
    file = tmp_path / "config.yaml"
    file.write_bytes("# Größe\nguardrails: {}\n".encode("cp1252"))
    with pytest.raises(SystemExit, match="config.yaml is not saved as UTF-8"):
        load_settings(config_path=file, env_path=tmp_path / ".env")
    with pytest.raises(PolicyError, match="is not saved as UTF-8"):
        load_policy(file)


class _WindowsPath(PureWindowsPath):
    def expanduser(self):
        return self

    def resolve(self):
        return type(self)(ntpath.normpath(str(self)))


@pytest.fixture
def windows(monkeypatch):
    """The modules that work with names see the rules of Windows for them."""
    if not hasattr(ntpath, "isreserved"):
        pytest.skip("needs Python 3.13")
    path = SimpleNamespace(**{**vars(os.path), "isreserved": ntpath.isreserved})
    there = SimpleNamespace(**{**vars(os), "path": path, "sep": "\\"})
    monkeypatch.setattr(mcp_server, "os", there)
    monkeypatch.setattr(data_safety, "os", there)
    monkeypatch.setattr(data_safety, "Path", _WindowsPath)


def test_a_rescued_file_lands_in_its_folder_on_windows(windows):
    where = data_safety.local_path(r"C:\rescue", "i-1", "runs/a/model.pt")
    assert str(where) == r"C:\rescue\i-1\runs\a\model.pt"


@pytest.mark.parametrize("name", [
    "../../x", "a/10:30.log", r"..\..\x", "what?.txt", "nul", "C:/Windows/x"])
def test_a_name_that_windows_cannot_have_is_refused(windows, name):
    with pytest.raises(ValueError):
        data_safety.local_path(r"C:\rescue", "i-1", name)


def test_of_a_downloaded_folder_such_a_file_is_left_out(windows):
    fits = mcp_server._FolderDownload._is_name
    assert fits("runs/a/model.pt")
    assert not any(map(fits, ("runs/10:30.log", r"runs\model.pt", "runs/aux.txt")))


def test_a_folder_from_windows_arrives_as_folders(windows, tmp_path):
    """Its names have backslashes there, and Linux would make one file of it
    that is called `src\\train.py`."""
    (tmp_path / "src\\train.py").write_text("x", encoding="utf-8")
    header, _file, _size = mcp_server._Folder(str(tmp_path)).parts[0]
    assert header.startswith(b"src/train.py\0")


def test_a_long_output_is_kept_as_it_was(monkeypatch, tmp_path):
    monkeypatch.delattr(os, "O_NOFOLLOW")
    name = write_spill(tmp_path, 1, "shell", "one\ntwo\n")
    assert (tmp_path / name).read_bytes() == b"one\ntwo\n"


def test_an_agent_that_is_a_batch_file_gets_no_prompt(tmp_path):
    settings = load_settings(config_path=tmp_path / "none", env_path=tmp_path / ".env")
    registry = BrainRegistry(settings, None, None, None, which=lambda name: {
        "claude": r"C:\bin\claude.EXE", "codex": r"C:\npm\codex.CMD"}.get(name))
    assert [brain.model for brain in registry._cli_brains()] == ["claude"]
    registry.resolve("cli:claude")
    with pytest.raises(ValueError, match="is a batch file"):
        registry.resolve("cli:codex")


def test_what_a_model_says_can_go_into_a_file(monkeypatch):
    async def says(_args):
        print("done \u2192 \u2500")
        return 0

    pipe = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(pipe, encoding="cp1252"))
    monkeypatch.setattr(agent_cli, "_async_main", says)
    with pytest.raises(SystemExit) as ended:
        agent_cli.main([])
    sys.stdout.flush()
    assert ended.value.code == 0
    assert pipe.getvalue().decode("utf-8").strip() == "done \u2192 \u2500"
