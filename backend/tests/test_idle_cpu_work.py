"""Work without the GPU is work (Phase 170).

A compile, a download, data being prepared: started over the user's own SSH or
with nohup, nothing showed it. The GPU was at 0%, no traffic came through
Manifold, and the machine was ended after its idle time in the middle of it.

First what the program on the machine says, from a made-up /proc, because a
Mac has none (the last test reads a real one, on GitHub). Then what the idle
check makes of it.
"""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import sidecar_client
from app.sidecar_client import SidecarError
from tests.test_idle_gpu_busy import sample
from tests.test_idle_matrix import NOW, TIMEOUT, Harness
from tests.test_sidecar import machine, sidecar   # noqa: F401 - a fixture

SESSION = "0::/user.slice/user-1000.slice/session-3.scope"
CONTAINER = "0::/system.slice/docker-0123456789ab.scope"
DOCKER = "0::/system.slice/docker.service"
OLD_UBUNTU = "2:cpu,cpuacct:/system.slice/{0}\n1:name=systemd:/system.slice/{0}\n0::/x"


class Proc:
    """A /proc in which a second passes when the program waits."""

    def __init__(self, folder, monkeypatch):
        self.folder, self.programs, self.on_gpu = folder, {}, set()
        self.tick = sidecar.os.sysconf("SC_CLK_TCK")
        monkeypatch.setattr(sidecar.os, "getpid", lambda: 900)
        # Its own clock. The one of this process belongs to other threads too.
        monkeypatch.setattr(sidecar, "time", SimpleNamespace(**{
            **vars(sidecar.time), "monotonic": lambda: self.now,
            "sleep": self.a_second_passes}))
        monkeypatch.setattr(sidecar, "on_the_gpus", lambda: set(self.on_gpu))
        self.now = 0.0
        self.runs(1, "systemd", parent=0, group="0::/init.scope")
        self.runs(800, "sshd", group=SESSION)
        self.runs(900, "python3", parent=800, cores=1.0)        # this program

    def runs(self, pid, name, *, parent=1, cores=0.0, children=0.0, writes=0,
             group=SESSION):
        self.programs[pid] = [name, parent, cores, children, writes, group]
        self.write(pid, 0)

    def write(self, pid, seconds):
        name, parent, cores, children, writes, group = self.programs[pid]
        place = self.folder / str(pid)
        place.mkdir(exist_ok=True)
        used, theirs = (int(n * seconds * self.tick) + 7 for n in (cores, children))
        place.joinpath("stat").write_text(
            f"{pid} ({name}) S {parent} 1 1 0 -1 4194304 0 0 0 0 {used} 0 {theirs} 0 20 0 1")
        place.joinpath("cgroup").write_text(group + "\n")
        io = place / "io"
        if writes is None:                  # another user's
            io.unlink(missing_ok=True)
        else:
            io.write_text(f"rchar: 5\nwchar: {int(writes * seconds) + 11}\nsyscr: 1\n")

    def a_second_passes(self, seconds):
        self.now += seconds
        for pid in self.programs:
            self.write(pid, self.now)

    def busy(self):
        said = sidecar.programs({}, self.folder)
        assert said["count"] == len(said["programs"])
        return [p["name"] for p in said["programs"]]


@pytest.fixture
def proc(tmp_path, monkeypatch):
    folder = tmp_path / "proc"
    folder.mkdir()
    return Proc(folder, monkeypatch)


# -- on the machine ----------------------------------------------------------------


def test_a_quiet_machine_says_nothing_and_not_itself(proc):
    proc.runs(50, "jupyter-lab", cores=0.02)
    assert proc.busy() == []


def test_a_compile_and_a_download_are_named_busiest_first(proc):
    proc.runs(50, "wget", cores=0.1, writes=40_000_000)
    proc.runs(51, "cc1plus", cores=1.0, writes=None)
    assert sidecar.programs({}, proc.folder) == {"count": 2, "programs": [
        {"name": "cc1plus", "cpu_cores": 1.0, "written_per_second": None},
        {"name": "wget", "cpu_cores": 0.1, "written_per_second": 40_000_000}]}


def test_many_short_programs_count_for_the_one_that_starts_them(proc):
    proc.runs(50, "make", children=0.9)
    assert proc.busy() == ["make"]


def test_a_name_with_a_bracket_and_spaces_is_read(proc):
    proc.runs(50, "my (odd) name", cores=1.0)
    assert proc.busy() == ["my (odd) name"]


def test_what_runs_in_a_container_counts_and_docker_itself_does_not(proc):
    proc.runs(50, "dockerd", cores=1.0, group=DOCKER)
    proc.runs(51, "python", cores=1.0, group=CONTAINER)
    proc.runs(52, "apt", cores=1.0, group=OLD_UBUNTU.format("apt-daily.service"))
    proc.runs(53, "ffmpeg", cores=1.0, group="1:name=systemd:/docker/0123456789ab")
    assert sorted(proc.busy()) == ["ffmpeg", "python"]


def test_the_kernel_and_a_screen_that_looks_on_do_not_count(proc):
    proc.runs(2, "kthreadd", parent=0, group="0::/")
    proc.runs(60, "kworker/u8:1", parent=2, cores=1.0, group="0::/")
    proc.runs(61, "watch", children=0.8)
    proc.runs(62, "nvitop", cores=0.7)
    assert proc.busy() == []


def test_a_model_server_that_nobody_uses_is_not_at_work(proc):
    """It can keep a core busy while it waits. The machine would never be
    ended: the case the idle check was made for."""
    proc.runs(50, "sglang", cores=0.6, group=CONTAINER)             # what started it
    proc.runs(51, "sglang::schedul", parent=50, cores=1.0, group=CONTAINER)
    proc.on_gpu = {51}
    assert proc.busy() == []


def test_a_download_beside_a_model_server_counts(proc):
    proc.runs(51, "vllm", cores=1.0)
    proc.runs(52, "hf", cores=0.9)
    proc.on_gpu = {51}
    assert proc.busy() == ["hf"]


def test_a_program_that_ends_or_begins_meanwhile_is_passed_over(proc):
    proc.runs(50, "gone", cores=1.0)

    def ends(_seconds):
        proc.now = 1.0
        for file in (proc.folder / "50").iterdir():
            file.unlink()
        del proc.programs[50]
        proc.runs(51, "new", cores=1.0)
    sidecar.time.sleep = ends
    assert proc.busy() == []


def test_a_machine_without_proc_cannot_say(tmp_path):
    said = sidecar.reply({"ask": "programs"}, {})
    if sys.platform != "linux":
        assert said == {"refused": "this machine does not say what is running"}


@pytest.mark.parametrize("pids, used, exit_code, held", [
    ("4711\n4712\n", 8192, 0, {4711, 4712}),
    ("", 3, 0, set()),
    ("", 8192, 0, None),                    # in use, and nobody is named
    ("[Insufficient Permissions]\n", 8192, 0, None),
    ("", 0, 9, None),
])
def test_who_holds_a_gpu(monkeypatch, pids, used, exit_code, held):
    def nvidia_smi(argv, **_):
        if "--query-compute-apps=pid" in argv:
            return subprocess.CompletedProcess(argv, exit_code, pids, "")
        return subprocess.CompletedProcess(argv, 0, f"0, A10, {used}, 24576, 0, 40\n", "")
    monkeypatch.setattr(sidecar.subprocess, "run", nvidia_smi)
    if held is None:
        with pytest.raises(sidecar.Refused):
            sidecar.on_the_gpus()
    else:
        assert sidecar.on_the_gpus() == held


async def test_it_is_asked_over_ssh(machine):   # noqa: F811
    if sys.platform == "linux":
        # The driver says that memory is in use, and does not name by whom.
        with pytest.raises(SidecarError, match="which programs use the GPUs"):
            await machine.client.programs()
        machine.tool("nvidia-smi", '[[ $* == *compute-apps* ]] && echo 4711 || '
                                   'echo "0, NVIDIA A10, 8192, 24576, 87, 71"')
        assert set(await machine.client.programs()) == {"programs", "count"}
    else:
        with pytest.raises(SidecarError, match="does not say what is running"):
            await machine.client.programs()


@pytest.mark.skipif(sys.platform != "linux", reason="needs a real /proc")
def test_on_a_real_machine(tmp_path, monkeypatch):
    # GitHub's machines run all of this as a part of one of their services.
    monkeypatch.setattr(sidecar, "is_a_service", lambda *_: False)
    work = [subprocess.Popen([sys.executable, "-c", code], cwd=tmp_path) for code in (
        "while True: pass",
        "import time\nwhile True:\n open('x', 'wb').write(b'x' * 4_000_000); time.sleep(.2)",
        "import time; time.sleep(60)")]
    try:
        names = {p.pid: Path(f"/proc/{p.pid}/comm").read_text().strip() for p in work}
        said = sidecar.programs({}, seconds=2.0)
        assert said["count"] >= 2
        assert any(p["cpu_cores"] > 0.5 for p in said["programs"])
        assert any((p["written_per_second"] or 0) > 1_000_000 for p in said["programs"])
        assert set(names.values()) & {p["name"] for p in said["programs"]}
    finally:
        for program in work:
            program.kill()
            program.wait()


# -- the idle check ----------------------------------------------------------------


class Box:
    """The machine's answers, one for each look; the last one stays."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), 0

    async def metrics(self):
        return {"available": True, "active_ide_processes": [], "gpus": [
            {"name": "A10", "vram_used_mib": 0, "vram_total_mib": 24576,
             "utilization_pct": 0}]}

    async def programs(self):
        self.asked += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return {"programs": answer, "count": len(answer)}


COMPILE = [{"name": "cc1plus", "cpu_cores": 7.9, "written_per_second": None}]
DOWNLOAD = [{"name": "wget", "cpu_cores": 0.1, "written_per_second": 40_000_000}]


@pytest.fixture
def harness(tmp_path, db, monkeypatch):
    harness = Harness(tmp_path, db)
    harness.now = NOW
    harness.dispatcher._clock = lambda: harness.now

    async def nothing(*_args):
        return None
    monkeypatch.setattr(harness.orch, "sweep_provisioning", nothing)
    monkeypatch.setattr(harness.orch, "sweep_volume_mount", nothing)
    return harness


async def looks(harness, box, times, *, apart=30.0):
    harness.orch.sidecar_for = lambda _id: box
    for _ in range(times):
        harness.now += apart
        await harness.dispatcher._sample_telemetry_once()


async def test_a_machine_that_compiles_is_not_ended(harness):
    harness.add_instance("i-1")
    await looks(harness, Box(COMPILE), 2)
    await harness.dispatcher._check_idle()
    assert harness.terminated == []
    status = harness.dispatcher.activity_status("i-1")
    assert (status["state"], status["busy"]) == ("cpu_busy", True)
    assert "cc1plus (7.9 CPU cores)" in status["reason"]


async def test_the_reason_says_how_much_a_download_writes(harness):
    harness.add_instance("i-1", idle_for=30)
    await looks(harness, Box(DOWNLOAD + COMPILE * 3), 2)
    await harness.dispatcher._check_idle()
    reason = harness.dispatcher.activity_status("i-1")["reason"]
    assert "wget (0.1 CPU cores, writes 40 MB/s)" in reason and "and 1 more" in reason


async def test_a_quiet_machine_is_ended_as_before(harness):
    harness.add_instance("i-1")
    await looks(harness, Box([]), 3)
    await harness.dispatcher._check_idle()
    assert [i for i, _ in harness.terminated] == ["i-1"]


@pytest.mark.parametrize("answers", [
    [COMPILE, []],                          # a moment's work, once
    [COMPILE, [], COMPILE, []],
    [SidecarError("no answer")],            # nobody can tell: as before
])
async def test_once_is_not_enough_and_no_answer_is_no_evidence(harness, answers):
    harness.add_instance("i-1")
    await looks(harness, Box(*answers), len(answers))
    await harness.dispatcher._check_idle()
    assert [i for i, _ in harness.terminated] == ["i-1"]


async def test_two_looks_that_lie_far_apart_are_not_in_a_row(harness):
    harness.add_instance("i-1")
    await looks(harness, Box(COMPILE), 2, apart=600.0)
    await harness.dispatcher._check_idle()
    assert [i for i, _ in harness.terminated] == ["i-1"]


async def test_the_idle_time_begins_when_the_work_ends(harness):
    harness.add_instance("i-1")
    await looks(harness, Box(COMPILE), 2)
    await looks(harness, Box([]), 1)
    await harness.dispatcher._check_idle()
    assert harness.terminated == []
    assert harness.dispatcher.activity_status("i-1")["state"] == "idle_countdown"
    harness.now += TIMEOUT
    await harness.dispatcher._check_idle()
    assert [i for i, _ in harness.terminated] == ["i-1"]


async def test_what_was_seen_goes_stale(harness):
    """A machine that stopped answering is not busy forever."""
    harness.add_instance("i-1")
    await looks(harness, Box(COMPILE), 2)
    await looks(harness, Box(SidecarError("no answer")), 1, apart=TIMEOUT + 1)
    await harness.dispatcher._check_idle()
    assert [i for i, _ in harness.terminated] == ["i-1"]


async def test_the_switch_for_the_gpu_check_is_for_this_too(harness):
    harness.dispatcher.settings = replace(
        harness.dispatcher.settings,
        idle=replace(harness.dispatcher.settings.idle, busy_util_pct=0))
    harness.add_instance("i-1")
    box = Box(COMPILE)
    await looks(harness, box, 2)
    await harness.dispatcher._check_idle()
    assert box.asked == 0 and [i for i, _ in harness.terminated] == ["i-1"]


async def test_the_gpu_is_read_all_the_same(harness):
    harness.add_instance("i-1")
    await looks(harness, Box(SidecarError("no answer")), 1)
    assert harness.db.peak_util_since("i-1", "2000")["samples"] == 1


async def test_a_busy_gpu_still_says_so(harness):
    harness.add_instance("i-1", idle_for=30)
    sample(harness, "i-1", 100)
    await looks(harness, Box([]), 1)
    await harness.dispatcher._check_idle()
    assert harness.dispatcher.activity_status("i-1")["state"] == "gpu_busy"


async def test_the_demo_has_nothing_of_the_kind():
    assert await sidecar_client.MockSidecarClient().programs() == {
        "programs": [], "count": 0}
