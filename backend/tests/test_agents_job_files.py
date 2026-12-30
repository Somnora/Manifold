"""An agent's run_job brings files along, and what the job wrote comes back
(Phase 493): the agents' tools, a real web server and a real SSH connection."""

import asyncio

import httpx
import pytest

from app import job_results, mcp_server
from tests.ssh_box import VOLUME
from tests.test_downloads import connected
from tests.test_folder_download import FolderBox
from tests.test_uploads import until


@pytest.fixture
async def box(tmp_path, monkeypatch):
    monkeypatch.setattr(job_results, "TRY_AGAIN_SECONDS", 0.05)
    monkeypatch.setattr(mcp_server._Kept, "known", {})
    async with connected(FolderBox(tmp_path / "box"), tmp_path, monkeypatch) as box:
        dispatcher = box.app.state.dispatcher
        dispatcher._gpu_ready.add(box.id)
        box.may_end = asyncio.Event()
        box.may_end.set()
        box.kept = []                           # what was sent to be kept
        keep = dispatcher.job_files.keep

        async def counted(chunks, total):
            box.kept.append(total)
            return await keep(chunks, total)
        monkeypatch.setattr(dispatcher.job_files, "keep", counted)

        async def stream(conn, command, task_id):
            place = box.path(f"{VOLUME}/outputs/model.bin")
            place.parent.mkdir(exist_ok=True)
            place.write_bytes(b"weights")
            await box.may_end.wait()
            return 0, "", ""
        dispatcher._stream_run = stream
        box.here = tmp_path / "mine"
        box.here.mkdir()
        (box.here / "a.py").write_text("print()")
        yield box
        box.may_end.set()


def run(box, files, **more):
    return mcp_server.run_job("script-run", {"script": "a.py"}, files=files, **more)


async def ended(answer) -> dict:
    assert "error" not in answer, answer
    task_id = answer["task"]["id"]
    while True:
        task = await mcp_server.get_job_status(task_id)
        if task["status"] not in ("queued", "running") and (
                task.get("results", {}).get("state") not in job_results.GOES_ON):
            return task
        await asyncio.sleep(0.02)


def there(box, name) -> str:
    return box.path(f"{VOLUME}/{name}").read_text()


async def test_there_and_back(box, tmp_path):
    (box.here / "data" / "day 1").mkdir(parents=True)
    (box.here / "data" / "day 1" / "x.txt").write_text("x")
    (box.here / "data" / ".env").write_text("KEY=1")
    answer = await run(box, {"scripts/": str(box.here / "a.py"),
                             "datasets/mine": str(box.here / "data")}, copy_results=True)
    assert answer["left_out"] == ["datasets/mine/.env"]
    task = await ended(answer)
    assert task["status"] == "succeeded", task
    assert there(box, "scripts/a.py") == "print()"
    assert there(box, "datasets/mine/day 1/x.txt") == "x"
    results = task["results"]
    assert results["state"] == "here" and results["files"] == 1
    (model,) = [f for f in (tmp_path / "results").rglob("*") if f.is_file()]
    assert model.read_bytes() == b"weights" and str(model).startswith(results["folder"])
    said = next(row for row in box.app.state.orchestrator.db.list_audit()
                if row["action"] == "run_job")["detail"]
    assert "scripts/" in said and "copy_results" in said


async def test_a_file_is_sent_once_while_it_is_kept(box):
    """Two trainings on the same data, and an agent that asks a second time."""
    box.may_end.clear()
    files = {"scripts/a.py": str(box.here / "a.py")}
    first, second = await run(box, files), await run(box, files)
    assert "task" in first and "task" in second and box.kept == [7]
    box.may_end.set()
    await ended(first)
    await ended(second)
    # It went with its jobs. The next one gets it all the same.
    box.app.state.dispatcher._clear_job_files()
    assert (await ended(await run(box, files)))["status"] == "succeeded"
    assert box.kept == [7, 7]
    (box.here / "a.py").write_text("print(1)")
    await ended(await run(box, files))
    assert box.kept == [7, 7, 8] and there(box, "scripts/a.py") == "print(1)"


async def test_one_that_takes_long(box, monkeypatch):
    """An agent's client gives up on a call after a minute. Nothing is queued by
    a call that says so, and the next one waits for the same file."""
    monkeypatch.setattr(mcp_server, "FILE_MARGIN_SECONDS", mcp_server.CALL_SECONDS - 0.2)
    keep, may_arrive = box.app.state.dispatcher.job_files.keep, asyncio.Event()

    async def slow(chunks, total):
        await may_arrive.wait()
        return await keep(chunks, total)
    monkeypatch.setattr(box.app.state.dispatcher.job_files, "keep", slow)
    files = {"scripts/a.py": str(box.here / "a.py")}
    answer = await run(box, files)
    assert answer["queued"] is False and answer["total_bytes"] == 7
    assert "NOTHING IS QUEUED YET" in answer["detail"]
    assert "Call run_job again with the same arguments" in answer["detail"]
    assert box.app.state.orchestrator.db.list_tasks() == []
    may_arrive.set()
    await until(lambda: box.kept == [7])
    assert (await ended(await run(box, files)))["status"] == "succeeded"
    assert box.kept == [7]


@pytest.mark.parametrize("files, says", [
    ({"scripts/a.py": "{here}/none.py"}, "none.py"),
    ({"scripts/a.py": "{here}/a.py", "scripts/": "{here}/a.py"}, "two files are for scripts/a.py"),
    ({"datasets/x": "{here}/empty"}, "there is nothing to send"),
    ({"../a.py": "{here}/a.py"}, "has no place on the filesystem"),
])
async def test_what_is_refused(box, files, says):
    (box.here / "empty").mkdir()
    answer = await run(box, {place: path.format(here=box.here)
                             for place, path in files.items()})
    assert says in answer["error"] and "Nothing was queued" in answer["error"]
    assert box.app.state.orchestrator.db.list_tasks() == []


async def test_no_room_for_it(box, monkeypatch):
    monkeypatch.setattr("app.disk.KEEP_FREE_BYTES", 1 << 60)
    files = {"scripts/a.py": str(box.here / "a.py")}
    assert "has no room to keep the file" in (await run(box, files))["error"]
    monkeypatch.undo()                          # there is room again
    monkeypatch.setattr(mcp_server, "_client", box.client)
    assert (await ended(await run(box, files)))["status"] == "succeeded"


async def test_manifold_is_not_there(box, monkeypatch):
    async def nobody(*_args, **_kwargs):
        raise httpx.ConnectError("refused")
    monkeypatch.setattr(box.client, "request", nobody)
    answer = await run(box, {"scripts/a.py": str(box.here / "a.py")})
    assert "Nothing was queued" in answer["error"] and "was not sent" in answer["error"]
