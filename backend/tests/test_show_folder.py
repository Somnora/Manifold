"""A folder that Manifold copied files to is shown in this computer's file
manager (Phase 495). The program is a stand-in that writes down what it got."""

import sys

import pytest

from app import main, show_folder
from tests.harness_support import install_executable

SHOW = show_folder.show             # before conftest takes it away from the tests


@pytest.fixture
def here(client, monkeypatch, tmp_path, settings):
    """A person at the computer, with a results folder on it."""
    monkeypatch.setattr(main, "from_this_machine", lambda scope: True)
    client.shown = []

    async def show(path):
        client.shown.append(path)
    monkeypatch.setattr(show_folder, "show", show)
    client.results = tmp_path / "results" / "2026-12-30-script-run-ab"
    client.results.mkdir(parents=True)
    return client


def ask(client, path):
    return client.post("/this-computer/show", json={"path": str(path)})


def test_a_results_folder_is_shown(here, monkeypatch):
    assert ask(here, here.results).status_code == 200
    assert here.shown == [here.results.resolve()]
    monkeypatch.setattr(show_folder, "file_manager", lambda: "Finder")
    assert here.get("/this-computer").json() == {"shows_folders_in": "Finder"}


def test_what_was_saved_from_a_machine_is_shown(here, tmp_path):
    saved = tmp_path / "elsewhere" / "i-1"
    saved.mkdir(parents=True)
    assert ask(here, saved).status_code == 409
    here.put("/preferences", json={"data_safety": {"local_dir": str(saved.parent)}}
             ).raise_for_status()
    assert ask(here, saved).status_code == 200 and here.shown == [saved.resolve()]


def test_nothing_else_is(here, tmp_path):
    (here.results / "out").symlink_to(tmp_path)
    (here.results / "model.bin").write_text("x")
    for path, says in ((tmp_path, "not a folder that Manifold copies files to"),
                       (here.results / ".." / "..", "not a folder that Manifold copies"),
                       (here.results / "out", "not a folder that Manifold copies files to"),
                       (here.results / "gone", "is not there any more"),
                       (here.results / "model.bin", "is not a folder"),
                       ("a\0b", "is not there any more")):
        answer = ask(here, path)
        assert answer.status_code == 409 and says in answer.json()["detail"], answer.text
    assert here.shown == []


def test_somebody_at_another_computer(here, monkeypatch):
    monkeypatch.setattr(main, "from_this_machine", lambda scope: False)
    assert here.get("/this-computer").json() == {"shows_folders_in": None}
    answer = ask(here, here.results)
    assert answer.status_code == 403 and "opens there only" in answer.json()["detail"]
    assert here.shown == []


@pytest.mark.parametrize("platform, screen, there, name", [
    ("darwin", "", False, "Finder"),
    ("win32", "", False, "File Explorer"),
    ("linux", ":0", True, "the file manager"),
    ("linux", ":0", False, None),
    ("linux", "", True, None),                  # a server
])
def test_what_a_computer_has(monkeypatch, tmp_path, platform, screen, there, name):
    if there:
        install_executable(tmp_path / "xdg-open", "#!/bin/sh\n")
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(show_folder, "for_programs", lambda: {
        "PATH": str(tmp_path), "DISPLAY": screen})
    assert show_folder.file_manager() == name


@pytest.fixture
def xdg(monkeypatch, tmp_path):
    """A Linux desktop whose xdg-open does what the test says."""
    def make(does):
        install_executable(tmp_path / "bin" / "xdg-open",
                           f'#!/bin/sh\necho "$@" >> "{tmp_path}/got"\n{does}\n')
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(show_folder, "for_programs", lambda: {
            "PATH": f"{tmp_path}/bin:/bin:/usr/bin", "DISPLAY": ":0"})
        return tmp_path / "got"
    (tmp_path / "bin").mkdir()
    return make


async def test_the_program_gets_the_folder(xdg, tmp_path):
    folder = tmp_path / "with a space"
    got = xdg("exit 0")
    await SHOW(folder)
    assert got.read_text() == f"{folder}\n"


async def test_one_that_goes_on_running_has_opened(xdg, tmp_path, monkeypatch):
    monkeypatch.setattr(show_folder, "STARTED_SECONDS", 0.3)
    xdg("exec sleep 3")
    await SHOW(tmp_path)


async def test_one_that_fails_says_so(xdg, tmp_path):
    xdg("exit 3")
    with pytest.raises(show_folder.NotShown, match="did not open"):
        await SHOW(tmp_path)


@pytest.mark.skipif(sys.platform != "darwin", reason="a Mac's own program")
async def test_finder_is_only_pointed_at_it(monkeypatch, tmp_path):
    """`open x.app` would start it."""
    asked = []

    async def start(*command, **_more):
        asked.append(command)
        raise OSError("not in a test")
    monkeypatch.setattr(show_folder.asyncio, "create_subprocess_exec", start)
    with pytest.raises(OSError):
        await SHOW(tmp_path / "x.app")
    assert asked == [("/usr/bin/open", "-R", str(tmp_path / "x.app"))]


async def test_windows_opens_the_folder(monkeypatch, tmp_path):
    opened = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(show_folder.os, "startfile", opened.append, raising=False)
    await SHOW(tmp_path)
    assert opened == [tmp_path]
