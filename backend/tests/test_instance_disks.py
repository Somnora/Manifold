"""A disk of a GPU machine that is nearly full is said (Phase 173).

A job that cannot write fails, often after hours, when it saves a checkpoint.
"""

import shutil
from collections import namedtuple
from pathlib import Path

import pytest

from app import dispatcher as dispatcher_module, instance_disks
from app.notifications import NotificationCenter
from app.preferences import PreferenceStore
from app.sidecar_client import MockSidecarClient, SidecarError
from tests.test_idle_cpu_work import Box, harness, looks   # noqa: F401 - a fixture
from tests.test_sidecar import machine, sidecar   # noqa: F401 - a fixture

GB = instance_disks.GB


def disk(free, total=1400, path="/workspace/ephemeral"):
    return {"path": path, "total_bytes": total * GB, "free_bytes": int(free * GB)}


@pytest.mark.parametrize("free, total, low", [
    (71, 1400, False), (69, 1400, True),    # one twentieth of a large disk
    (11, 200, False), (9.9, 200, True),     # at least 10 GB
    (9.9, 100, True),
    (3, 50, False), (2, 50, True),          # a small volume: one twentieth
    (0, 1400, True),
])
def test_when_a_disk_is_nearly_full(free, total, low):
    assert instance_disks.is_nearly_full(disk(free, total)) is low


# -- on the machine ----------------------------------------------------------------


def test_each_disk_is_named_once(tmp_path, monkeypatch):
    scratch, home, docker, nfs = (tmp_path / n for n in ("ephemeral", "home", "docker", "nfs"))
    for folder in (scratch, home, docker, nfs / "vol", nfs / "not-mounted"):
        folder.mkdir(parents=True)
    device = {scratch: 1, home: 1, docker: 2, nfs / "vol": 3}
    real_stat = Path.stat

    def stat(self, **how):
        if self in device:
            return namedtuple("Stat", "st_dev")(device[self])
        return real_stat(self, **how)
    monkeypatch.setattr(sidecar.Path, "stat", stat)
    monkeypatch.setattr(sidecar.Path, "is_mount", lambda self: self.name == "vol")
    monkeypatch.setattr(sidecar.shutil, "disk_usage", lambda place: namedtuple(
        "Usage", "total used free")(100, 90, device[place]))
    said = sidecar.disks({"ephemeral": scratch, "persistent": nfs},
                         others=(str(home), str(docker), str(tmp_path / "missing")))
    assert [(Path(d["path"]).name, d["free_bytes"]) for d in said["disks"]] == [
        ("ephemeral", 1), ("docker", 2), ("vol", 3)]


async def test_it_is_asked_over_ssh(machine):   # noqa: F811
    said = (await machine.client.disks())["disks"]
    total = shutil.disk_usage(Path.home()).total
    assert total in [d["total_bytes"] for d in said]
    assert all(0 <= d["free_bytes"] <= d["total_bytes"] for d in said)


# -- what Manifold makes of it -------------------------------------------------------


class Machine(Box):
    """Its answers about its disks, one for each time it is asked."""

    def __init__(self, *answers):
        super().__init__([])
        self.disk_answers, self.looked = list(answers), 0

    async def disks(self):
        self.looked += 1
        answer = (self.disk_answers.pop(0) if len(self.disk_answers) > 1
                  else self.disk_answers[0])
        if isinstance(answer, Exception):
            raise answer
        return {"disks": answer}


@pytest.fixture
def bell(harness):   # noqa: F811
    harness.dispatcher.notifier = NotificationCenter(
        harness.db, PreferenceStore(harness.db),
        sender=lambda title, body: None)
    harness.add_instance("i-1", idle_for=0)
    return lambda: [n for n in harness.db.list_notifications()
                    if n["kind"] == "disk_nearly_full"]


async def test_it_is_said_in_the_bell_and_in_the_log_of_the_job(harness, bell):   # noqa: F811
    here = harness.pin_task("i-1", "axolotl-finetune")
    elsewhere = harness.pin_task("i-2", "axolotl-finetune")
    await looks(harness, Machine([disk(8.1, 200), disk(500, path="/lambda/nfs/v")]), 1)
    [said] = bell()
    assert said["title"] == "A disk of gpu_1x_a10 is nearly full"
    assert said["body"].startswith(
        "8.1 GB of 200 GB are free on the disk of /workspace/ephemeral.")
    [line] = [r["line"] for r in harness.queue.get_logs(here)]
    assert line == ("[manifold] nearly full: 8.1 GB of 200 GB are free on the "
                    "disk of /workspace/ephemeral")
    assert harness.queue.get_logs(elsewhere) == []
    assert harness.dispatcher.low_disks("i-1") == [disk(8.1, 200)]


async def test_it_is_said_once_and_asked_every_two_minutes(harness, bell):   # noqa: F811
    task = harness.pin_task("i-1", "axolotl-finetune")
    box = Machine([disk(8, 200)], [disk(5, 200)], [disk(1, 200)])
    await looks(harness, box, 9, apart=30.0)
    assert box.looked == 3
    assert len(bell()) == 1 and len(harness.queue.get_logs(task)) == 1
    assert harness.dispatcher.low_disks("i-1") == [disk(1, 200)]


async def test_a_disk_with_room_again_is_not_named(harness, bell):   # noqa: F811
    box = Machine([disk(8, 200)], [disk(150, 200)])
    await looks(harness, box, 2, apart=dispatcher_module.DISK_LOOK_SECONDS)
    assert harness.dispatcher.low_disks("i-1") == []


async def test_a_second_disk_is_said_too(harness, bell):   # noqa: F811
    volume = disk(1, 50, "/lambda/nfs/v")
    box = Machine([disk(8, 200)], [disk(8, 200), volume])
    await looks(harness, box, 2, apart=dispatcher_module.DISK_LOOK_SECONDS)
    assert sorted(n["ref"].split(":")[2] for n in bell()) == [
        "/lambda/nfs/v", "/workspace/ephemeral"]


async def test_no_answer_says_nothing_and_loses_no_gpu_reading(harness, bell):   # noqa: F811
    box = Machine(SidecarError("no answer"), [disk(8, 200)])
    await looks(harness, box, 1)
    assert bell() == [] and harness.dispatcher.low_disks("i-1") == []
    assert harness.db.peak_util_since("i-1", "2000")["samples"] == 1
    await looks(harness, box, 1)            # asked again on the next round
    assert len(bell()) == 1


async def test_an_old_answer_is_none(harness, bell):   # noqa: F811
    await looks(harness, Machine([disk(8, 200)]), 1)
    harness.now += 3 * dispatcher_module.DISK_LOOK_SECONDS
    assert harness.dispatcher.low_disks("i-1") == []


async def test_it_can_be_switched_off(harness, bell):   # noqa: F811
    harness.dispatcher.notifier._prefs.update({"notifications": {"disk_nearly_full": False}})
    await looks(harness, Machine([disk(8, 200)]), 1)
    assert bell() == [] and harness.dispatcher.low_disks("i-1") != []


def test_the_page_is_told_only_when_a_disk_is_nearly_full(client):
    from tests.test_reconcile import launch_connected
    _, instance_id = launch_connected(client)

    def shown():
        [box] = client.get("/instances").json()["instances"]
        return box.get("low_disks", "absent")
    assert shown() == "absent"
    dispatcher = client.app.state.dispatcher
    dispatcher._low_disks[instance_id] = (dispatcher._clock(), [disk(8, 200)])
    assert shown() == [disk(8, 200)]


async def test_the_demo_has_room():
    [scratch] = (await MockSidecarClient().disks())["disks"]
    assert not instance_disks.is_nearly_full(scratch)
