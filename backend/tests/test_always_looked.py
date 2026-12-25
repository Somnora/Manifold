"""Nothing is deleted without a look, or it is said (Phase 149).

On every gpu_1x_rtx6000 of December 2026 the sidecar never answered. Nine
times a termination went ahead with "files_found": 0 although nobody had
looked at the scratch disk.
"""

import json
import os
import subprocess

import pytest

from app import data_safety
from app.sidecar_client import SidecarError
from tests.conftest import cannot_rescue
from tests.ssh_box import rsync_script
from tests.test_safety_hook import launch_and_wait, wait_connected


def answer(*files, others=(0, 0), unread=()) -> str:
    return json.dumps({
        "count": len(files), "size_bytes": 7 * len(files), "unread": list(unread),
        "files": [{"path": f, "size_bytes": 7, "modified": "x"} for f in files],
        "others": {"count": others[0], "size_bytes": others[1]}})


FILES = answer("out/a.pt")


# -- the command, run for real --------------------------------------------------


def look(root) -> tuple[dict, list[str]]:
    done = subprocess.run(["bash", "-c", data_safety.look_for_files_command(str(root))],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return data_safety.what_was_found(done.stdout)


def copy(root, there, tools, **options) -> None:
    """The copy of a rescue, with this machine's rsync."""
    tools.mkdir(exist_ok=True)
    (tools / "rsync").write_text("#!/bin/bash\n" + rsync_script())
    (tools / "rsync").chmod(0o755)
    command = data_safety.copy_command(str(there), root=str(root), **options)
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}"})
    assert done.returncode == 0, done.stderr


def test_it_finds_every_type_and_every_name(tmp_path):
    (tmp_path / "out" / "it's a \"run\"").mkdir(parents=True)
    (tmp_path / "folder.pt").mkdir()
    for number, pattern in enumerate(data_safety.VALUABLE_PATTERNS):
        (tmp_path / "out" / f"n{pattern[1:]}").write_bytes(b"x" * (number + 1))
    (tmp_path / "out" / "it's a \"run\"" / "größe $HOME.bin").write_bytes(b"y" * 50)
    (tmp_path / "notes.txt").write_text("not on the list")
    (tmp_path / "UPPER.PT").write_text("nor is this")
    (tmp_path / "link.csv").symlink_to(tmp_path / "out" / "n.pt")
    (tmp_path / "broken.csv").symlink_to(tmp_path / "gone")
    found, unread = look(tmp_path)
    sizes = {f["path"]: f["size_bytes"] for f in found["files"]}
    assert unread == [] and sizes == {
        **{f"out/n{p[1:]}": i + 1 for i, p in enumerate(data_safety.VALUABLE_PATTERNS)},
        "out/it's a \"run\"/größe $HOME.bin": 50, "link.csv": sizes["out/n.pt"]}
    assert [f["size_bytes"] for f in found["files"]] == sorted(sizes.values(), reverse=True)


def test_no_scratch_disk_has_no_files(tmp_path):
    assert look(tmp_path / "nothing here") == (
        {"count": 0, "size_bytes": 0, "files": [],
         "others": {"count": 0, "size_bytes": 0, "newest": []}}, [])


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_folder_it_may_not_read_is_named(tmp_path):
    shut = tmp_path / "shut"
    shut.mkdir()
    (tmp_path / "a.pt").write_text("x")
    shut.chmod(0)
    try:
        found, unread = look(tmp_path)
    finally:
        shut.chmod(0o700)
    assert [f["path"] for f in found["files"]] == ["a.pt"] and unread == ["shut/"]


@pytest.mark.parametrize("said", ["", "bash: python3: command not found", "[]", "{}", "3"])
def test_anything_else_is_no_answer(said):
    with pytest.raises(ValueError):
        data_safety.what_was_found(said)


# -- a termination without the sidecar --------------------------------------------


class Machine:
    """An instance whose sidecar is silent. `says` is what it answers over SSH
    when it is asked for the files; None: the link is down."""

    def __init__(self, client, monkeypatch, says):
        self.id = launch_and_wait(client)
        wait_connected(client, self.id)
        self.says = says
        self.client = client
        orchestrator = client.app.state.orchestrator
        conn = orchestrator.connections[self.id]
        run = conn.run

        async def run_there(command, **options):
            if command != data_safety.look_for_files_command():
                return await run(command, **options)
            if self.says is None:
                raise ConnectionError("no SSH connection")
            return (0, self.says, "") if self.says else (127, "", "python3: not found")

        async def silent():
            raise SidecarError("Server disconnected")

        monkeypatch.setattr(conn, "run", run_there)
        monkeypatch.setattr(orchestrator.sidecar_for(self.id), "unpersisted_files", silent)

    def end(self, **params):
        return self.client.delete(f"/instances/{self.id}", params=params)

    def rows(self, action):
        return [r["detail"] for r in self.client.get("/audit").json()["entries"]
                if r["action"] == action]


def test_files_are_found_and_saved_without_the_sidecar(client, mock_client, monkeypatch):
    machine = Machine(client, monkeypatch, FILES)
    rescue = machine.end().json()["rescue"]
    assert rescue["files_found"] == 1 and rescue["check_error"] == ""
    assert rescue["synced_to"] and rescue["unsaved"] == []
    assert mock_client.instances[machine.id].status == "terminated"


def test_files_that_cannot_be_saved_stop_it_without_the_sidecar(
        client, mock_client, monkeypatch):
    machine = Machine(client, monkeypatch, FILES)
    cannot_rescue(client)
    answer = machine.end()
    assert answer.status_code == 409
    assert [f["path"] for f in answer.json()["unpersisted_files"]] == ["out/a.pt"]
    assert mock_client.instances[machine.id].status == "active"


def test_folders_that_could_not_be_read_are_named(client, monkeypatch):
    """The copy of the whole disk went through, so they are in it."""
    machine = Machine(client, monkeypatch, answer("out/a.pt", unread=["b/", "c/", "d/", "e/"]))
    rescue = machine.end().json()["rescue"]
    assert rescue["files_found"] == 1 and rescue["unsaved"] == []
    assert rescue["check_error"] == "4 place(s) could not be read: b/, c/, d/ and 1 more"
    assert "could not look everywhere" in machine.rows("data_rescue")[0]


@pytest.mark.parametrize("says, why", [(None, "no SSH connection"),
                                       ("", "python3: not found")])
def test_when_nobody_could_look_it_says_so(client, mock_client, os_pings, monkeypatch,
                                           says, why):
    """It still ends: a machine nobody can reach would bill for ever."""
    machine = Machine(client, monkeypatch, says)
    os_pings.clear()
    rescue = machine.end().json()["rescue"]
    assert rescue["files_found"] is None and rescue["check_error"] == why
    assert mock_client.instances[machine.id].status == "terminated"
    assert "could NOT look for unsaved files" in machine.rows("terminate_unchecked")[0]
    [(title, body)] = os_pings
    assert "was not checked for unsaved files" in title and why in body


def test_files_known_to_be_unsaved_are_not_forgotten_when_the_link_breaks(
        client, mock_client, monkeypatch):
    """The first try was refused. The second came while the link was down,
    found "nothing to save" and deleted the files."""
    machine = Machine(client, monkeypatch, FILES)
    cannot_rescue(client)
    assert machine.end().status_code == 409
    machine.says = None
    again = machine.end()
    assert again.status_code == 409
    assert [f["path"] for f in again.json()["unpersisted_files"]] == ["out/a.pt"]
    assert again.json()["rescue"]["files_found"] is None
    assert mock_client.instances[machine.id].status == "active"
    machine.says = answer()                             # somebody saved them
    rescue = client.post(f"/instances/{machine.id}/rescue").json()["rescue"]
    assert rescue["files_found"] == 0 and rescue["unsaved"] == []
    machine.says = None                                 # the newest look counts
    assert machine.end().status_code == 200
    assert mock_client.instances[machine.id].status == "terminated"


def test_a_copy_of_the_whole_disk_settles_it(client, monkeypatch):
    machine = Machine(client, monkeypatch, FILES)
    cannot_rescue(client)
    assert machine.end().status_code == 409
    assert client.post(f"/instances/{machine.id}/sync").status_code == 200
    machine.says = None
    assert machine.end().status_code == 200


def test_force_still_ends_it(client, mock_client, monkeypatch):
    machine = Machine(client, monkeypatch, FILES)
    cannot_rescue(client)
    assert machine.end().status_code == 409
    machine.says = None
    assert machine.end(force="true").status_code == 200
    assert mock_client.instances[machine.id].status == "terminated"


def test_an_instance_that_never_got_ready_does_not_ring(client, os_pings, monkeypatch):
    machine = Machine(client, monkeypatch, None)
    db = client.app.state.orchestrator.db
    db.update_launch(db.find_launch_by_instance(machine.id)["id"], status="booting")
    os_pings.clear()
    assert machine.end().status_code == 200
    assert os_pings == [] and machine.rows("terminate_unchecked")
