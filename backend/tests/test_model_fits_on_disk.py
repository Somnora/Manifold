"""A model that is larger than what is free on its disk is not downloaded (Phase
316). The server ended when the disk was full, after an hour of download on a
machine that costs money."""

import os

import pytest

from app import needs_files
from app.hf_lookup import least_download_gb
from app.templates import load_templates
from tests import test_premerge_dispatcher as whole
from tests.test_cancel import LocalNode, needs_a_shell
from tests.test_model_refused import API, Hub
from tests.test_template_values import REPO

BUNDLED = load_templates(REPO / "templates")[0]
GGUF = [{"quant": "Q4_K_M", "files": ["m-Q4_K_M.gguf"], "size_gb": 5.0},
        {"quant": "Q8_0", "files": ["m-Q8_0.gguf"], "size_gb": 9.0}]


@pytest.mark.parametrize("meta, ref, least", [
    ({"weights_gb": 16.4, "gguf_files": []}, "org/m", 16.4),
    ({"weights_gb": None, "gguf_files": []}, "org/m", None),
    ({}, "org/m", None),
    ({"weights_gb": None, "is_gguf": True, "gguf_files": GGUF}, "org/m:q8_0", 9.0),
    ({"weights_gb": None, "is_gguf": True, "gguf_files": GGUF}, "org/m", 5.0),
    ({"weights_gb": None, "is_gguf": True, "gguf_files": GGUF}, "org/m:Q2_K", None),
    ({"weights_gb": 16.4, "gguf_files": GGUF}, "org/m", 5.0),
    ({"weights_gb": None, "is_gguf": True,
      "gguf_files": [{**GGUF[0], "size_gb": None}, GGUF[1]]}, "org/m", None),
])
def test_what_is_downloaded_at_least(meta, ref, least):
    assert least_download_gb(meta, ref) == least


DISK = "/dev/vda1 100000000 60000000 35000000 64% /\n"       # 1024-byte blocks


@pytest.mark.parametrize("said, room", [
    (DISK, (40.96, 0)),                         # the part kept for root counts
    (DISK + "10000000\t/x/hub/models--org--m\n4\t/x/hub/.locks/models--org--m\n",
     (40.96, 10.240004096)),
    (DISK + "find: '/x': No such file or directory\n", (40.96, 0)),
    (DISK + "du: cannot read directory '/x/blobs': Permission denied\n", None),
    ("", None),                                 # the filesystem is not mounted
    ("df: /x: Stale file handle\n", None),
    ("nas:/share - - - - /x\n", None),
])
def test_how_much_room_there_is(said, room):
    assert needs_files.room_gb(said) == (room and pytest.approx(room))


@needs_a_shell
@pytest.mark.parametrize("folder", ["there", "not/there/yet"])
async def test_a_real_machine_is_asked(tmp_path, folder):
    blobs = tmp_path / "there" / "hub" / "models--Org--M" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "a").write_bytes(b"x" * 3_000_000)
    (tmp_path / "there" / "hub" / "models--org--other").mkdir()
    _, said, _ = await LocalNode({**os.environ}).run(
        needs_files.room_command("org/m", str(tmp_path / folder), None))
    free, there = needs_files.room_gb(said)
    assert free > 0 and there == pytest.approx(0.003 if folder == "there" else 0, abs=0.0005)


@needs_a_shell
async def test_nothing_is_said_of_a_disk_that_is_not_mounted():
    _, said, _ = await LocalNode({**os.environ}).run(needs_files.room_command("org/m", "/x", "no-such-fs"))
    assert said == ""


@pytest.fixture
def machine(tmp_path, db, monkeypatch):
    rig = whole.Rig(tmp_path, db, BUNDLED)
    rig.sent, rig.disk = [], DISK

    async def stream(conn, command, task_id):
        rig.sent.append(command)
        return 0, "", ""
    monkeypatch.setattr(rig.dispatcher, "_stream_run", stream)
    rig.dispatcher._gpu_ready.add("i-1")
    rig.dispatcher._model_lookup = Hub(200).inspect             # 16.0 GB

    async def run_job(template="vllm-serve", filesystem="fs", **values):
        rig.launch("i-1", filesystem=filesystem)
        conn = rig.connect("i-1")
        rig.asked = []

        async def run(command, **_):
            rig.asked.append(command)
            return 0, rig.disk if " df -Pk " in command else "", ""
        conn.run = run
        values = values or {"model_id": "org/m"}
        job = rig.queue.enqueue(template=template, parameters=values)
        await rig.dispatcher._run_task(rig.queue.get(job), "i-1", conn)
        return rig.queue.get(job)["error"] or ""
    rig.run_job = run_job
    return rig


FULL = "/dev/vda1 100000000 90000000 9000000 91% /\n"


async def test_a_model_that_does_not_fit_is_not_downloaded(machine):
    machine.disk = FULL
    assert await machine.run_job() == (
        "The job did not run: org/m is 16.0 GB to download and 10.2 GB are free on fs")
    assert not machine.sent


async def test_on_a_machine_without_a_filesystem(machine):
    machine.disk = FULL
    error = await machine.run_job(filesystem="")
    assert error.endswith("10.2 GB are free on the machine's own disk") and not machine.sent
    assert "d=/workspace/ephemeral/cache/huggingface;" in machine.asked[-1]


async def test_what_is_there_already_counts(machine):
    machine.disk = FULL + "4000000\t/x/hub/models--org--m\n"
    assert "16.0 GB to download, 4.1 GB of it are there, and 10.2 GB" in await machine.run_job()
    machine.disk = FULL + "7000000\t/x/hub/models--org--m\n"
    assert "did not run" not in await machine.run_job()
    assert len(machine.sent) == 1


async def test_another_revision_can_be_smaller(machine):
    machine.disk = FULL
    assert "did not run" not in await machine.run_job(model_id="org/m", revision="4bit")
    assert "did not run" in await machine.run_job(model_id="org/m", revision=API["sha"])


@pytest.mark.parametrize("disk", [DISK, "", "df: cannot"])
async def test_a_server_is_sent(machine, disk):
    machine.disk = disk
    assert "did not run" not in await machine.run_job()
    assert len(machine.sent) == 1


async def test_the_base_model_of_a_merge_is_looked_for(machine):
    merge = {"adapter_dir": "a", "output_name": "b"}
    machine.disk = FULL
    assert "org/m is 16.0 GB" in await machine.run_job(
        "lora-merge", base_model="org/m", **merge)
    machine.dispatcher._model_lookup = Hub(401).inspect
    assert "org/x cannot be downloaded" in await machine.run_job(
        "lora-merge", base_model="org/x", **merge)
    assert not machine.sent
    assert "did not run" not in await machine.run_job("lora-merge", **merge)
