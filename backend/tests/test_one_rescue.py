"""An instance is saved once and ended once, however often that is asked for
(Phase 163)."""

import asyncio
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from app import data_safety
from app.connections import CommandTimeout
from app.orchestrator import ARRIVING
from tests.conftest import set_data_safety
from tests.test_full_disk import wait_until
from tests.test_reconcile import launch_connected

MODEL = bytes(range(256)) * 400
PIECES = 10


@pytest.fixture
def saving(client, mock_client, monkeypatch, tmp_path):
    """An instance with one file, which comes to this computer in pieces, each
    when it is let go."""
    _, instance_id = launch_connected(client)
    set_data_safety(client, to_filesystem=False, to_local=True, local_dir=str(tmp_path / "here"))
    conn = client.app.state.orchestrator.connections[instance_id]
    run, end_there = conn.run, mock_client.terminate_instance
    go, pool = threading.Semaphore(0), ThreadPoolExecutor(4)
    this = SimpleNamespace(id=instance_id, copies=0, sent=0, comes=MODEL, ended=0,
                           began=[], sums=True, more=[], broken=False)

    async def answers(command, **options):
        if command == data_safety.look_for_files_command():
            return 0, json.dumps({
                "count": 1, "size_bytes": len(MODEL), "unread": [],
                "files": [{"path": name, "size_bytes": len(MODEL), "modified": "x"}
                          for name in ["model.pt", *this.more]],
                "others": {"count": 0, "size_bytes": 0}}), ""
        if command.endswith("| sha256sum"):
            if not this.sums:
                raise CommandTimeout("no answer")
            first = int(command.split()[2])
            return 0, hashlib.sha256(this.comes[:first]).hexdigest() + "  -", ""
        return await run(command, **options)

    async def sftp_size(path, **options):
        return len(MODEL)

    async def sftp_read(path, *, offset=0, **options):
        if not path.endswith("/model.pt"):
            raise PermissionError(path)
        this.copies += 1
        this.began.append(offset)
        size = len(MODEL) // PIECES
        for at in range(offset, len(this.comes), size):
            while not go.acquire(blocking=False):
                if this.broken:
                    this.broken = False
                    raise ConnectionError("the link broke")
                if client.app.state.orchestrator.connections.get(instance_id) is not conn:
                    raise ConnectionError("the connection is closed")
                await asyncio.sleep(0.002)
            yield this.comes[at:at + size]
            this.sent += 1

    async def terminate_instance(asked):
        this.ended += 1
        await asyncio.sleep(0.05)
        return await end_there(asked)

    monkeypatch.setattr(conn, "run", answers)
    monkeypatch.setattr(conn, "sftp_size", sftp_size)
    monkeypatch.setattr(conn, "sftp_read", sftp_read)
    monkeypatch.setattr(mock_client, "terminate_instance", terminate_instance)

    def let(pieces):
        want = this.sent + pieces
        go.release(pieces)
        wait_until(lambda: this.sent >= want)

    this.let = let
    this.go = go
    this.link_breaks = lambda: setattr(this, "broken", True)
    this.end = lambda **params: pool.submit(
        client.delete, f"/instances/{instance_id}", params=params)
    this.rescue = lambda: pool.submit(client.post, f"/instances/{instance_id}/rescue")
    this.status = lambda: mock_client.instances[instance_id].status
    this.here = lambda: {p.name: p.read_bytes() for p in (tmp_path / "here").rglob("*") if p.is_file()}
    this.bell = lambda: [n["title"] for n in client.get("/notifications").json()["notifications"]]
    yield this
    go.release(100)
    pool.shutdown()


def waits(client, saving, others: int) -> None:
    """Until so many more requests wait for the rescue that runs."""
    rescues = client.app.state.orchestrator._rescues
    # Its own callback, and one for each that waits.
    wait_until(lambda: len(rescues[saving.id]._callbacks or ()) >= 2 + others)


def test_ended_twice_it_is_saved_once(client, saving):
    """The second emptied the file that the first was writing. The first went
    on behind the hole, said "saved", and the machine was gone. An agent's
    call gives up after a minute: it asks again."""
    def says():
        return client.get("/instances").json()["instances"][0]["saving_files"]

    assert says() is False
    first = saving.end()
    saving.let(7)                       # past the middle: the hole stayed
    assert says() is True
    second = saving.end()
    waits(client, saving, 1)
    saving.go.release(100)
    answers = [first.result(), second.result()]
    assert [a.status_code for a in answers] == [200, 200]
    assert answers[0].json() == answers[1].json()
    assert answers[0].json()["rescue"]["unsaved"] == []
    assert saving.here() == {"model.pt": MODEL}
    assert (saving.copies, saving.ended, saving.status()) == (1, 1, "terminated")
    assert len(saving.bell()) == 1 and saving.bell()[0].startswith("Saved data")


def test_saved_and_ended_at_once(client, saving):
    rescue = saving.rescue()
    saving.let(7)
    ended = saving.end()
    waits(client, saving, 1)
    saving.go.release(100)
    assert rescue.result().json()["rescue"] == ended.result().json()["rescue"]
    assert saving.here() == {"model.pt": MODEL} and saving.copies == 1


def test_force_while_it_is_saved(saving):
    """The one that was saving said "left running to protect data", of a
    machine that was gone."""
    first = saving.end()
    saving.let(3)
    forced = saving.end(force=True)
    for answer in (forced.result(), first.result()):
        assert answer.status_code == 200 and answer.json()["terminated"] is True
        assert answer.json()["rescue"] is None              # nothing was saved
    assert (saving.ended, saving.status(), saving.bell(), saving.here()) == (
        1, "terminated", [], {})


def test_a_file_that_comes_short_is_not_saved(saving):
    saving.comes = MODEL[:-1]
    saving.go.release(100)
    refused = saving.end().result()
    assert refused.status_code == 409 and saving.status() == "active"
    assert refused.json()["rescue"]["skipped"][0]["reason"] == (
        f"download failed: only {len(MODEL) - 1} of {len(MODEL)} bytes arrived")
    assert saving.here() == {"model.pt" + ARRIVING: MODEL[:-1]}

    saving.comes = MODEL                                    # and the next try
    assert saving.end().result().status_code == 200
    assert saving.here() == {"model.pt": MODEL}
    assert saving.began == [0, len(MODEL) - 1]


@pytest.mark.parametrize("why", ["the same file", "made again", "cannot tell"])
def test_it_goes_on_where_it_broke_off(saving, why):
    """It began anew each time. Over a link that breaks now and then a large
    file never came, and its instance was never ended."""
    first = saving.rescue()
    saving.let(6)
    saving.link_breaks()
    assert first.result().json()["rescue"]["unsaved"]
    if why == "made again":
        saving.comes = bytes(reversed(MODEL))
    saving.sums = why != "cannot tell"
    saving.go.release(100)
    assert saving.end().result().status_code == 200
    assert saving.here() == {"model.pt": saving.comes}
    assert saving.began == [0, 6 * len(MODEL) // PIECES if why == "the same file" else 0]


def test_what_is_here_is_not_copied_again(saving):
    """An instance that is not ended because of one file is tried again up to
    every 15 minutes, and each time all its other files came once more."""
    saving.more = ["secret.pt"]
    saving.go.release(100)
    for _ in range(3):
        refused = saving.end().result()
        assert refused.status_code == 409
        assert [f["path"] for f in refused.json()["rescue"]["unsaved"]] == ["secret.pt"]
        assert [f["path"] for f in refused.json()["rescue"]["downloaded"]] == ["model.pt"]
    assert saving.copies == 1

    saving.comes = bytes(reversed(MODEL))                   # trained on, same size
    saving.end().result()
    assert saving.copies == 2 and saving.here()["model.pt"] == saving.comes


async def test_who_stops_waiting_stops_nothing(orchestrator):
    go, begun = asyncio.Event(), []

    async def work():
        begun.append(1)
        await go.wait()
        return {"done": True}

    running = {}
    first, second = (asyncio.create_task(orchestrator._once(running, "i", work))
                     for _ in range(2))
    await asyncio.sleep(0)
    first.cancel()
    await asyncio.gather(first, return_exceptions=True)
    go.set()
    assert await second == {"done": True} and begun == [1] and running == {}
    assert await orchestrator._once(running, "i", work) == {"done": True}
    assert begun == [1, 1]                                  # a later one is a new one
