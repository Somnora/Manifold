"""What a job wrote comes to this computer (Phase 492). Most of it over a real
SSH connection, and the program that looks for the files really runs."""

import asyncio
import dataclasses
import os
import sys

import pytest
from fastapi.testclient import TestClient

from app import job_results
from app.job_results import JobResults, summary, what_fits
from app.sidecar_client import MockSidecarClient
from tests.ssh_box import VOLUME
from tests.test_auto_manage import _app, _fast, _wait_lifecycle
from tests.test_downloads import connected
from tests.test_folder_download import FolderBox
from tests.test_uploads import MIB, until


@pytest.fixture
async def box(tmp_path, monkeypatch):
    """A machine whose jobs write what the test puts into `writes`."""
    monkeypatch.setattr(job_results, "TRY_AGAIN_SECONDS", 0.05)
    monkeypatch.setattr(job_results, "CLOCKS_DIFFER_SECONDS", 0)
    async with connected(FolderBox(tmp_path / "box"), tmp_path, monkeypatch) as box:
        box.dispatcher = box.app.state.dispatcher
        box.dispatcher._gpu_ready.add(box.id)
        box.writes, box.exit = {}, 0
        box.here = tmp_path / "results"

        async def stream(conn, command, task_id):
            put(box, box.writes)
            return box.exit, "", ""
        box.dispatcher._stream_run = stream
        yield box


def put(box, files: dict) -> None:
    for name, data in files.items():
        place = box.path(f"{VOLUME}/{name}")
        place.parent.mkdir(parents=True, exist_ok=True)
        place.write_bytes(data)


def limits(box, **limits) -> None:
    results = box.dispatcher.results
    results.settings = dataclasses.replace(results.settings, **limits)


async def queue(box) -> str:
    """Its script comes with it, which makes that no result."""
    kept = await box.client.post("/job-files", params={"total": 7}, content=b"print()")
    answer = await box.client.post("/tasks", json={
        "template": "script-run", "parameters": {"script": "a.py"}, "copy_results": True,
        "files": [{"id": kept.json()["id"], "path": "scripts/a.py"}]})
    assert answer.status_code == 202, answer.text
    assert answer.json()["task"]["results"] == {"state": "wanted"}
    return answer.json()["task"]["id"]


def row(box, task_id) -> dict:
    return box.app.state.queue.get(task_id)


async def settled(box, task_id) -> dict:
    await until(lambda: row(box, task_id)["results"]["state"] not in job_results.GOES_ON)
    return row(box, task_id)["results"]


def arrived(box) -> dict[str, bytes]:
    """name -> content, below the folder of the one job that there was."""
    folders = list(box.here.iterdir()) if box.here.exists() else []
    assert len(folders) <= 1
    return {str(file.relative_to(folder)): file.read_bytes()
            for folder in folders for file in folder.rglob("*") if file.is_file()}


# -- what comes --------------------------------------------------------------------


async def test_what_the_job_wrote_comes_and_nothing_else(box):
    put(box, {"outputs/earlier/model.bin": b"old", "datasets/rows.jsonl": b"{}"})
    await asyncio.sleep(2.5)            # a job's start is kept in whole seconds
    box.writes = {
        "outputs/run/model.bin": os.urandom(3 * MIB), "outputs/run/a/log.txt": b"done",
        "report.md": "größer".encode(), "outputs/run/empty": b"",
        # What nobody would call a result.
        "cache/huggingface/blob": b"x", "task-logs/1.log": b"x",
        "scripts/__pycache__/a.pyc": b"x", ".manifold/detached/x": b"x",
        "outputs/run-before-20261230-020304/model.bin": b"x"}
    task_id = await queue(box)
    results = await settled(box, task_id)
    wrote = {name: data for name, data in list(box.writes.items())[:4]}
    assert arrived(box) == wrote
    folder = next(box.here.iterdir())
    assert folder.name.endswith(f"-script-run-{task_id[:8]}")
    assert results == {"state": "here", "files": 4, "folder": str(folder),
                       "bytes": sum(map(len, wrote.values()))}
    db = box.app.state.orchestrator.db
    said = next(r for r in db.list_audit() if r["action"] == "job_results")["detail"]
    assert said == f"job {task_id}: 4 files (3.1 MB) copied to {folder}"
    assert "The results of script-run are on this computer" in [
        n["title"] for n in db.list_notifications()]


async def test_a_file_with_the_time_it_had_elsewhere(box):
    """`wget` and `tar` set the time of what they write."""
    put(box, {"old.bin": b"old"})
    await asyncio.sleep(2.5)
    task_id = await queue(box)
    write = box.dispatcher._stream_run

    async def stream(*args):
        ended = await write(*args)
        put(box, {"fetched.bin": b"new"})
        os.utime(box.path(f"{VOLUME}/fetched.bin"), (1, 1))
        return ended
    box.dispatcher._stream_run = stream
    await settled(box, task_id)
    assert arrived(box) == {"fetched.bin": b"new"}


async def test_what_a_container_wrote_for_root_alone(box):
    box.sudo(True)
    box.writes = {"outputs/run/model.bin": b"weights"}
    write = box.dispatcher._stream_run

    async def stream(*args):
        ended = await write(*args)
        box.for_root_alone(f"{VOLUME}/outputs/run")
        return ended
    box.dispatcher._stream_run = stream
    assert (await settled(box, await queue(box)))["state"] == "here"
    assert arrived(box) == {"outputs/run/model.bin": b"weights"}


async def test_a_machine_that_is_slow(box):
    """Counted back from the moment when the machine looked, a job that had just
    begun had written nothing."""
    box.writes = {"model.bin": b"weights"}
    box.tool("python3", f"sleep 1.5; exec {sys.executable} \"$@\"")
    assert (await settled(box, await queue(box)))["state"] == "here"
    assert arrived(box) == box.writes


async def test_a_job_that_wrote_nothing(box):
    results = await settled(box, await queue(box))
    assert results == {"state": "none", "files": 0, "bytes": 0}
    assert summary(results) == "it changed no files on its filesystem"
    assert not box.here.exists()


async def test_a_job_that_failed(box):
    box.exit, box.writes = 1, {"outputs/half.bin": b"x"}
    results = await settled(box, await queue(box))
    assert results["state"] == "none" and "did not succeed" in results["error"]
    assert arrived(box) == {}


async def test_a_file_that_is_deleted_meanwhile(box):
    box.writes = {"model.bin": b"weights"}
    results = box.dispatcher.results
    look = results._look

    async def with_another(*args):
        found = await look(*args)
        return {**found, "files": [["tmp/lock", 0], *found["files"]],
                "count": found["count"] + 1}
    results._look = with_another
    assert (await settled(box, await queue(box)))["state"] == "here"
    assert arrived(box) == box.writes


# -- what bounds it ----------------------------------------------------------------


async def test_what_is_too_much_stays_and_is_named(box):
    limits(box, results_max_gb=0.002)
    box.writes = {"outputs/big.bin": bytes(3 * MIB), "outputs/small.bin": b"abc"}
    results = await settled(box, await queue(box))
    assert set(arrived(box)) == {"outputs/small.bin"}
    assert results["state"] == "partly" and results["left"] == {
        "files": 1, "bytes": 3 * MIB, "named": ["outputs/big.bin"],
        "why": "together they are more than 0.002 GB"}


async def test_the_time_for_it(box):
    """The machine costs money meanwhile. A half file is not left here."""
    box.writes = {"a.bin": b"abc", "b.bin": bytes(8 * MIB), "c.bin": bytes(9 * MIB)}
    results = box.dispatcher.results
    now = [0.0]
    results._clock = lambda: now[0]
    box.on_read = lambda offset: offset and now.__setitem__(0, 3600.0)
    said = await settled(box, await queue(box))
    assert arrived(box) == {"a.bin": b"abc"}
    assert said["left"]["files"] == 2 and said["left"]["named"] == ["b.bin", "c.bin"]
    assert said["left"]["why"] == "the time for it was over after 15 minutes"


async def test_no_room_on_this_computer(box, monkeypatch):
    box.writes = {"a.bin": b"abc", "b.bin": b"abcd"}
    write = box.dispatcher._stream_run

    async def stream(*args):
        monkeypatch.setattr("app.disk.KEEP_FREE_BYTES", 1 << 60)
        return await write(*args)
    box.dispatcher._stream_run = stream
    results = await settled(box, await queue(box))
    assert results["state"] == "failed" and results["left"]["files"] == 2
    assert "folder" not in results and arrived(box) == {}


def test_the_smallest_first():
    files = [("a", 1), ("b", 5), ("c", 10)]
    assert what_fits(files, 6) == (files[:2], files[2:])
    assert what_fits(files, 0) == ([], files)
    assert what_fits([("empty", 0)], 0) == ([("empty", 0)], [])


def test_a_mistake_in_here_keeps_no_machine(tmp_path):
    now = [0.0]
    settings = _fast(tmp_path).tasks
    results = JobResults(None, settings, None, touch=lambda _id: None, clock=lambda: now[0])
    task = {"id": "t", "results": {"state": "copying"}}
    assert results.goes_on(task)
    now[0] = settings.results_max_minutes * 60 + 61
    assert not results.goes_on(task)
    assert not results.goes_on({"id": "u"})
    assert not results.goes_on({"id": "v", "results": {"state": "here"}})


# -- what can happen meanwhile -----------------------------------------------------


async def test_a_line_that_breaks(box):
    box.writes = {"a.bin": b"abc", "model.bin": os.urandom(12 * MIB)}
    box.break_at = 5 * MIB
    results = await settled(box, await queue(box))
    assert box.break_at is None                 # it did break
    assert results["state"] == "here" and arrived(box) == box.writes


async def test_the_machine_is_ended_by_somebody(box):
    box.writes = {"model.bin": bytes(3 * MIB)}
    box.may_read.clear()
    task_id = await queue(box)
    await until(lambda: row(box, task_id)["results"]["state"] == "copying")
    assert (await box.client.delete(f"/tasks/{task_id}")).status_code == 409
    assert (await box.client.delete("/tasks/finished")).json() == {"cleared": 0}
    db = box.app.state.orchestrator.db
    db._execute("UPDATE launches SET status = 'terminated' WHERE lambda_instance_id = ?",
                (box.id,))
    box.server.close()
    box.break_links()
    results = await settled(box, task_id)
    box.may_read.set()
    assert results["state"] == "failed"
    assert results["error"] == "its machine was ended before everything was copied"
    assert (await box.client.delete(f"/tasks/{task_id}")).status_code == 200


async def test_manifold_was_closed_meanwhile(box):
    """What the last run of it left behind goes on."""
    box.writes = {"model.bin": os.urandom(6 * MIB)}
    box.may_read.clear()
    task_id = await queue(box)
    await until(lambda: row(box, task_id)["results"]["state"] == "copying")
    results = box.dispatcher.results
    look, results.look = results.look, lambda: None
    await results.stop()
    assert row(box, task_id)["results"]["state"] == "copying"
    assert not results._going
    box.may_read.set()
    results.look = look
    assert (await settled(box, task_id))["state"] == "here"
    assert arrived(box) == box.writes


# -- a machine of its own ----------------------------------------------------------


def test_its_machine_is_ended_after_that(tmp_path):
    app, _clouds = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    app.state.dispatcher.results.settings = dataclasses.replace(
        app.state.dispatcher.results.settings, results_dir=str(tmp_path / "results"))
    order = []
    copy_here, terminate = (app.state.orchestrator.copy_here,
                            app.state.orchestrator.terminate)

    async def copy(*args):
        await asyncio.sleep(0.3)
        written = await copy_here(*args)
        order.append("copied")
        return written

    async def end(*args, **kwargs):
        order.append("ended")
        return await terminate(*args, **kwargs)
    app.state.orchestrator.copy_here, app.state.orchestrator.terminate = copy, end
    with TestClient(app) as client:
        task = client.post("/tasks", json={
            "template": "whisper-batch", "parameters": {}, "auto_manage": True,
            "gpu_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": "manifold-data", "copy_results": True}).json()["task"]
        done = _wait_lifecycle(client, task["id"], ("done",))
    assert order == ["copied", "ended"]
    assert done["results"]["state"] == "here"
    (file,) = [f for f in (tmp_path / "results").rglob("*") if f.is_file()]
    assert file.read_text().startswith("This is the demo")


async def test_a_server_has_no_end(box):
    answer = await box.client.post("/tasks", json={
        "template": "vllm-serve", "parameters": {"model_id": "org/m"}, "copy_results": True})
    assert answer.status_code == 422
    assert "runs until it is stopped" in answer.json()["detail"]


async def test_the_form_is_told_where_they_go(box):
    assert (await box.client.get("/templates")).json()["results"] == {
        "folder": str(box.here), "max_gb": 5.0, "max_minutes": 15.0}


async def test_a_repeated_run_copies_its_results_too(box):
    box.writes = {"outputs/model.bin": b"weights"}
    first = await queue(box)
    await settled(box, first)
    answer = await box.client.post(f"/run-capsules/{row(box, first)['capsule_id']}/replay")
    second = answer.json()["task"]["id"]
    assert (await settled(box, second))["state"] == "here"
    assert len(list(box.here.iterdir())) == 2
