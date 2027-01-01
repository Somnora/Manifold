"""The program that answers questions about a GPU machine (Phase 154).

First its answers, called as a function on folders made here. Then the same
over a real SSH connection, the way Manifold asks: nvidia-smi and ps are
stand-ins there, Python and the files are real.
"""

import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import pytest

from app import sidecar_client
from app.connections import ManagedConnection
from app.sidecar_client import (
    RealSidecarClient,
    SidecarError,
    SidecarRefused,
    question,
)
from tests.conftest import make_settings
from tests.ssh_box import GpuBox
from tests.test_reconcile import launch_connected
from tests.test_uploads import until

PROGRAM = Path(__file__).resolve().parents[2] / "sidecar" / "manifold_sidecar.py"
spec = importlib.util.spec_from_file_location("manifold_sidecar", PROGRAM)
sidecar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sidecar)


class Disks:
    """The two disks of a machine, and what the program says about them."""

    def __init__(self, folder):
        self.scratch, self.volume = folder / "ephemeral", folder / "nfs"
        self.scratch.mkdir()
        self.volume.mkdir()

    def put(self, path: str, size: int = 1) -> Path:
        file = self.volume / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"x" * size)
        return file

    def ask(self, what: str, path: str = "", root_name="persistent", **more) -> dict:
        return sidecar.reply({"ask": what, "root_name": root_name, "path": path, **more},
                             {"ephemeral": self.scratch, "persistent": self.volume})


@pytest.fixture
def disks(tmp_path):
    return Disks(tmp_path)


# -- the files ---------------------------------------------------------------------


def test_a_folder_is_listed_folders_first(disks):
    disks.put("data/raw/day1.wav", 100)
    disks.put("data/Zebra.txt", 42)
    disks.put("data/apple.txt")
    (disks.volume / "data" / "link").symlink_to(disks.volume / "data" / "raw")
    said = disks.ask("list", "/data")["answer"]
    assert [(e["name"], e["is_dir"]) for e in said["entries"]] == [
        ("raw", True), ("apple.txt", False), ("link", False), ("Zebra.txt", False)]
    assert said["entries"][3]["size_bytes"] == 42 and said["entries"][0]["size_bytes"] is None
    assert said["entries"][3]["modified"].endswith("+00:00")


def test_a_name_that_is_not_utf8_can_be_sent():
    assert sidecar.readable(os.fsdecode(b"gr\xf6sse.pt")) == "gr\ufffdsse.pt"


@pytest.mark.parametrize("what", ["list", "usage", "delete"])
def test_what_is_outside_or_not_there_is_refused(disks, what):
    disks.put("a.txt")
    assert "escapes" in disks.ask(what, "../../etc")["refused"]
    assert "escapes" in disks.ask(what, "../ephemeral")["refused"]
    assert "unknown root" in disks.ask(what, "", root_name="home")["refused"]
    assert "not found" in disks.ask(what, "nope")["refused"]


def test_a_link_out_of_the_disk_is_not_followed(disks, tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "key").write_text("x")
    (disks.volume / "way-out").symlink_to(tmp_path / "private")
    assert "escapes" in disks.ask("list", "way-out")["refused"]
    assert "escapes" in disks.ask("delete", "way-out/key")["refused"]
    assert (tmp_path / "private" / "key").exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_folder_that_may_not_be_read_says_so(disks):
    disks.put("shut/a.txt")
    (disks.volume / "shut").chmod(0)
    try:
        assert "Permission denied" in disks.ask("list", "shut")["refused"]
    finally:
        (disks.volume / "shut").chmod(0o700)


def test_usage_counts_all_that_is_inside_heaviest_first(disks):
    disks.put("fs/research/scrapes/dump.jsonl", 5000)
    disks.put("fs/research/notes.txt", 100)
    disks.put("fs/small/tiny.txt", 10)
    disks.put("fs/loose.bin", 300)
    (disks.volume / "fs" / "again").symlink_to(disks.volume / "fs" / "research")
    said = disks.ask("usage", "fs")["answer"]
    assert [(c["name"], c["is_dir"], c["total_bytes"], c["file_count"])
            for c in said["children"]] == [
        ("research", True, 5100, 2), ("loose.bin", False, 300, 1),
        ("small", True, 10, 1), ("again", False, 0, 0)]
    assert said["truncated"] is False


def test_a_walk_that_was_cut_short_says_so(disks, monkeypatch):
    for number in range(20):
        disks.put(f"fs/{number}/a.txt")
    monkeypatch.setattr(sidecar, "MAX_SCAN_ENTRIES", 5)
    said = disks.ask("usage", "fs")["answer"]
    assert said["truncated"] is True and sum(c["file_count"] for c in said["children"]) < 5
    assert sidecar.recent({"persistent": disks.volume}, 24, 50)["truncated"] is True


def test_recent_files_of_both_disks_newest_first(disks):
    old = disks.put("outputs/old.bin")
    os.utime(old, (time.time() - 90_000,) * 2)
    hour = disks.put("outputs/result.srt", 20)
    os.utime(hour, (time.time() - 3600,) * 2)
    (disks.scratch / "scratch.pt").write_bytes(b"y" * 10)

    def recent(hours=24, limit=50):
        said = sidecar.reply({"ask": "recent", "hours": hours, "limit": limit}, {
            "ephemeral": disks.scratch, "persistent": disks.volume})["answer"]
        assert said["truncated"] is False and said["hours"] == hours
        return [(f["root"], f["path"], f["size_bytes"]) for f in said["files"]]
    assert recent() == [("ephemeral", "scratch.pt", 10),
                        ("persistent", "outputs/result.srt", 20)]
    assert recent(limit=1) == [("ephemeral", "scratch.pt", 10)]
    assert recent(hours=48)[2] == ("persistent", "outputs/old.bin", 1)


def ask_recent(disks) -> dict:
    return sidecar.reply({"ask": "recent", "hours": 24, "limit": 50}, {
        "ephemeral": disks.scratch, "persistent": disks.volume})


def test_a_cache_on_one_disk_does_not_hide_the_other(disks, monkeypatch):
    """The first disk used up the whole walk, and "Nothing written yet" stood
    where a job's results were."""
    for number in range(60):
        folder = disks.scratch / "cache" / "blobs" / str(number)
        folder.mkdir(parents=True)
        (folder / "x").write_text("x")
    disks.put("outputs/result.srt")
    (disks.scratch / "zz-model.pt").write_text("x")
    monkeypatch.setattr(sidecar, "MAX_SCAN_ENTRIES", 40)
    said = ask_recent(disks)["answer"]
    assert said["truncated"] is True
    # What lies near the top is seen before the depths of the cache.
    assert {"outputs/result.srt", "zz-model.pt"} <= {f["path"] for f in said["files"]}


def test_a_disk_that_needs_little_leaves_the_rest_to_the_other(disks, monkeypatch):
    for number in range(30):
        disks.put(f"fs/{number}.txt")
    monkeypatch.setattr(sidecar, "MAX_SCAN_ENTRIES", 40)
    said = ask_recent(disks)["answer"]
    assert (len(said["files"]), said["truncated"]) == (30, False)


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_shut_folder_is_counted_and_root_is_asked(disks):
    disks.put("fs/job/model.safetensors")
    disks.put("fs/seen.txt")
    (disks.scratch / "lost+found").mkdir()          # every ext4 disk has one
    shut = [disks.volume / "fs" / "job", disks.scratch / "lost+found"]
    for folder in shut:
        folder.chmod(0)
    try:
        said = ask_recent(disks)
    finally:
        for folder in shut:
            folder.chmod(0o700)
    assert said["closed"] is True
    assert said["answer"]["unreadable_folders"] == 1
    assert [f["path"] for f in said["answer"]["files"]] == ["fs/seen.txt"]
    said = ask_recent(disks)
    assert "closed" not in said and said["answer"]["unreadable_folders"] == 0


def test_a_link_counts_only_when_it_stays_on_the_disks(disks, tmp_path):
    disks.put("fs/blobs/a1b2")
    (tmp_path / "key").write_text("x")
    for name, leads_to in (("model.pt", disks.volume / "fs/blobs/a1b2"),
                           ("key", tmp_path / "key"), ("gone", tmp_path / "gone")):
        (disks.scratch / name).symlink_to(leads_to)
    said = ask_recent(disks)["answer"]
    assert {f["path"] for f in said["files"]} == {"fs/blobs/a1b2", "model.pt"}


class Twice(RealSidecarClient):
    """The login user's answer, then root's."""

    def __init__(self, *said):
        self.said = list(said)

    async def _run(self, command, seconds):
        said = self.said.pop(0)
        if isinstance(said, Exception):
            raise said
        return said


@pytest.mark.parametrize("root, counts", [
    ({"answer": {"by": "root"}}, "root"),
    # A network disk that gives root nothing, and a machine without sudo.
    ({"answer": {"by": "root"}, "closed": True}, "user"),
    ({"refused": "Permission denied", "closed": True}, "user"),
    (SidecarError("sudo: a password is required"), "user")])
async def test_root_is_asked_but_does_not_take_an_answer_away(root, counts):
    client = Twice({"answer": {"by": "user"}, "closed": True}, root)
    assert await client.recent_files() == {"by": counts}
    assert client.said == []


# -- deleting -----------------------------------------------------------------------


def test_a_folder_goes_only_when_that_is_said(disks):
    disks.put("fs/old/dump.jsonl")
    keep = disks.put("fs/keep.txt")
    assert "recursive=true" in disks.ask("delete", "fs/old")["refused"]
    assert (disks.volume / "fs/old/dump.jsonl").exists()
    assert disks.ask("delete", "fs/old/", recursive=True) == {
        "answer": {"deleted": "persistent:fs/old/"}}
    assert not (disks.volume / "fs/old").exists() and keep.exists()
    disks.ask("delete", "fs/keep.txt")
    assert not keep.exists()


@pytest.mark.parametrize("path", ["", "/", ".", "fs/.."])
def test_a_whole_disk_is_not_deleted(disks, path):
    disks.put("fs/a.txt")
    assert "filesystem root" in disks.ask("delete", path, recursive=True)["refused"]
    assert (disks.volume / "fs/a.txt").exists()


def test_deleting_a_link_leaves_what_it_points_to(disks, tmp_path):
    """A Hugging Face cache is full of them."""
    disks.put("blobs/abc", 9)
    for name, target in (("file", disks.volume / "blobs/abc"), ("folder", disks.volume / "blobs"),
                         ("outside", tmp_path), ("broken", tmp_path / "gone")):
        (disks.volume / name).symlink_to(target)
        assert "answer" in disks.ask("delete", name), name
        assert not (disks.volume / name).is_symlink()
    assert (disks.volume / "blobs/abc").stat().st_size == 9


class Sudo:
    """The plain delete is denied; this is what `sudo rm` does instead."""

    def __init__(self, monkeypatch, says: str | None):
        def denied(*_args):
            raise PermissionError("Operation not permitted")

        def run(argv, **_kwargs):
            self.argv = argv
            return subprocess.CompletedProcess(argv, 1 if says else 0, "", says or "")
        monkeypatch.setattr(sidecar.shutil, "rmtree", denied)
        monkeypatch.setattr(sidecar.subprocess, "run", run)


def test_what_a_job_wrote_as_root_goes_with_sudo(disks, monkeypatch):
    disks.put("outputs/job; rm x/model.bin")
    sudo = Sudo(monkeypatch, None)
    assert "answer" in disks.ask("delete", "outputs/job; rm x", recursive=True)
    assert sudo.argv == ["sudo", "-n", "rm", "-rf", "--",
                         str((disks.volume / "outputs/job; rm x").resolve())]


def test_it_says_when_not_even_sudo_can(disks, monkeypatch):
    disks.put("outputs/stuck/a")
    Sudo(monkeypatch, "rm: cannot remove\n")
    refused = disks.ask("delete", "outputs/stuck", recursive=True)["refused"]
    assert refused == ("could not delete stuck: even with elevated privileges: "
                       "rm: cannot remove")


@pytest.mark.parametrize("with_sudo", [True, False])
def test_a_file_that_a_job_has_open_is_explained(disks, monkeypatch, with_sudo):
    """A real case: a running job had the model cache open, and all it said
    was "Directory not empty"."""
    disks.put("cache/a")
    Sudo(monkeypatch, "rm: cannot remove 'xet/logs': Directory not empty")
    if not with_sudo:
        def busy(*_args):
            raise OSError(39, "Directory not empty")
        monkeypatch.setattr(sidecar.shutil, "rmtree", busy)
    refused = disks.ask("delete", "cache", recursive=True)["refused"]
    assert "still has these files open" in refused and "Stop the job" in refused


# -- who is there ---------------------------------------------------------------------


@pytest.mark.parametrize("line,who", [
    ("/home/ubuntu/.vscode-server/cli/servers/Stable-1/server/node /home/ubuntu/x.js", ["vscode"]),
    ("sh /home/ubuntu/.vscode-server/bin/code-server --start-server", ["vscode"]),
    ("/home/ubuntu/.cursor-server/node a b", ["cursor"]),
    ("sshd: ubuntu@pts/0", ["ssh"]),
    ("sshd-session: ubuntu@pts/1", ["ssh"]),
    ("sshd: ubuntu@notty", []),
    ("sshd: /usr/sbin/sshd -D [listener] 0 of 10-100 startups", []),
    ("python3 train.py --note vscode-server", []),
    ("", []),
])
def test_who_is_at_the_machine(line, who):
    assert sidecar.who_is_there(f"ARGS\n{line}\n{line}\n") == who


def test_it_does_not_take_itself_for_an_editor():
    """The question itself is in the list of processes while it is answered,
    with this whole program in it. Taken for an editor, it would keep every
    machine from ever counting as idle, and running up its bill."""
    asked = question("metrics", seconds=20)
    program = " ".join(shlex.split(asked))
    # As `ps` shows it: line ends as they are, or escaped, or as spaces.
    for shown in (program, program.replace("\n", "\\n"), program.replace("\n", " ")):
        assert sidecar.who_is_there(f"{shown}\nbash -c {shown}\nsh -c {asked}\n") == []


# -- over SSH ------------------------------------------------------------------------------


@pytest.fixture
async def machine(tmp_path):
    async with GpuBox(tmp_path / "box") as machine:
        machine.tool("ps", 'echo "sshd: ubuntu@pts/0"')
        machine.tool("nvidia-smi", 'echo "0, NVIDIA A10, 8192, 24576, 87, 71"')
        link = ManagedConnection(
            "10.0.0.9", make_settings(tmp_path).ssh, connect_fn=machine.connect)
        link.start()
        await until(lambda: link.state.value == "connected")
        machine.link = link
        machine.client = RealSidecarClient(link)
        yield machine
        await link.close()


async def test_the_gpus_are_read_over_ssh(machine):
    said = await machine.client.metrics()
    assert said.pop("at").startswith("20")
    assert said == {"available": True, "active_ide_processes": ["ssh"], "gpus": [{
        "index": 0, "name": "NVIDIA A10", "vram_used_mib": 8192, "vram_total_mib": 24576,
        "utilization_pct": 87, "temperature_c": 71}]}


async def test_what_the_driver_does_not_know_stays_unknown(machine):
    machine.tool("nvidia-smi", 'echo "0, NVIDIA GH200, 512, 97871, [N/A], [N/A]"')
    [gpu] = (await machine.client.metrics())["gpus"]
    assert gpu["utilization_pct"] is None and gpu["temperature_c"] is None
    assert gpu["vram_used_mib"] == 512


@pytest.mark.parametrize("script", [None, 'echo "No devices were found"; exit 6'])
async def test_a_machine_without_a_gpu_says_who_is_there(machine, script):
    if script is None:
        (machine.tools / "nvidia-smi").unlink()
    else:
        machine.tool("nvidia-smi", script)
    said = await machine.client.metrics()
    assert (said["available"], said["gpus"], said["active_ide_processes"]) == (False, [], ["ssh"])


async def test_the_files_are_read_and_deleted_over_ssh(machine):
    strange = "it's \"größe\" $HOME; ls"
    for path in ("/lambda/nfs/fs/" + strange, "/workspace/ephemeral/a.pt"):
        machine.path(path).parent.mkdir(parents=True, exist_ok=True)
        machine.path(path).write_bytes(b"12345")
    client = machine.client
    [entry] = (await client.list_dir("persistent", "fs"))["entries"]
    assert (entry["name"], entry["size_bytes"]) == (strange, 5)
    [child] = (await client.usage("ephemeral", ""))["children"]
    assert (child["name"], child["total_bytes"]) == ("a.pt", 5)
    assert {f["path"] for f in (await client.recent_files())["files"]} == {f"fs/{strange}", "a.pt"}
    with pytest.raises(SidecarRefused, match="recursive=true"):
        await client.delete_path("persistent", "fs", False)
    await client.delete_path("persistent", f"fs/{strange}", False)
    assert not machine.path("/lambda/nfs/fs/" + strange).exists()


async def test_a_machine_without_python_did_not_answer(machine):
    machine.tool("python3", "echo python3: command not found >&2; exit 127")
    with pytest.raises(SidecarError, match="10.0.0.9 gave no usable answer: .*not found") as no:
        await machine.client.metrics()
    assert not isinstance(no.value, SidecarRefused)


async def test_no_connection_is_no_answer(machine):
    await machine.link.close()
    with pytest.raises(SidecarError, match="no SSH connection"):
        await machine.client.metrics()


async def test_the_program_does_not_outlive_the_question(machine, monkeypatch):
    """sshd does not stop a command that nobody waits for any more."""
    machine.tool("nvidia-smi", "sleep 30")
    monkeypatch.setattr(sidecar_client, "GRACE", 1)
    with pytest.raises(SidecarError, match="timed out after 1s"):
        await machine.client._ask("metrics", seconds=1)
    await until(lambda: machine.ended is not None)
    assert machine.ended in (-14, 142)                           # SIGALRM


async def test_the_chart_asks_again_and_again(machine, monkeypatch):
    monkeypatch.setattr(sidecar_client, "EVERY", 0.01)
    seen = []
    async for said in machine.client.metrics_stream():
        seen.append(said["available"])
        if len(seen) == 3:
            break
    assert seen == [True] * 3 and len(machine.asked) == 3


def test_the_program_has_a_time_limit_but_not_for_deleting(tmp_path):
    """A large folder that is half deleted helps nobody."""
    def limit(ask: str) -> str:
        program = PROGRAM.read_text().replace(
            "signal.alarm(seconds)", "print('limit', seconds)")
        done = subprocess.run(
            [sys.executable, "-c", program, json.dumps({
                "ask": ask, "seconds": 9, "root_name": "persistent", "path": "../x"})],
            capture_output=True, text=True, check=True)
        return done.stdout.splitlines()[0]
    assert limit("usage") == "limit 9" and limit("delete").startswith("{")


def test_a_question_fits_into_one_command():
    """Linux takes no argument over 128 KB, and sshd passes one on as one."""
    assert len(question("usage", seconds=120, root_name="persistent", path="x" * 4096)) < 60_000


# -- the routes ----------------------------------------------------------------------------


@pytest.mark.parametrize("route", [
    "metrics", "files/recent", "files/list?root_name=ephemeral",
    "files/usage?root_name=ephemeral"])
def test_a_silent_machine_is_told_from_a_refusal(client, monkeypatch, route):
    """502: nobody answered. A file that is not there is a 404."""
    _, instance_id = launch_connected(client)
    orch = client.app.state.orchestrator
    monkeypatch.setattr(orch, "_sidecar_factory", RealSidecarClient)
    link = orch.connections[instance_id]

    async def silent(*_args, **_kwargs):
        return 127, "", "bash: python3: command not found\n"
    monkeypatch.setattr(link, "run", silent)
    resp = client.get(f"/instances/{instance_id}/{route}")
    assert resp.status_code == 502
    assert "gave no usable answer: bash: python3: command not found" in resp.json()["detail"]

    async def refuses(*_args, **_kwargs):
        return 0, '{"refused": "ephemeral:x not found"}\n', ""
    monkeypatch.setattr(link, "run", refuses)
    assert client.get(f"/instances/{instance_id}/{route}").status_code == 404
