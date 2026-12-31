"""This computer's disk is full (Phase 161).

The database is truly full here: SQLite has a limit for a database's size, and
its error is the one it gives on a full disk. For files, "no room" is made up.
"""

import asyncio
import errno
import json
import sqlite3
import time
from contextlib import contextmanager

import pytest

from app import disk, ide_attach
from app import localmodels as lm
from app.config import IdleSettings, TelemetrySettings
from app.db import Database
from app.harness.persistence import HarnessStore
from app.main import create_app
from app.sidecar_client import MockSidecarClient
from fastapi.testclient import TestClient
from tests.conftest import make_settings, mock_connect_fn, set_data_safety
from tests.harness_support import PATIENCE_SECONDS
from tests.test_always_looked import answer
from tests.test_harness_store import make_session
from tests.test_job_log_after_break import rig, until  # noqa: F401 - a fixture
from tests.test_reconcile import launch_connected
from tests.test_scratch_saved import box  # noqa: F401 - a fixture


@contextmanager
def full(db):
    """Nothing can be written to `db` meanwhile."""
    def run(*statements):
        with db._lock:
            for statement in statements:
                db._conn.execute(statement)
            db._conn.commit()

    # A small change can fit into a page that is there already, which on a
    # full disk is not enough: here each of these needs room of its own.
    needs = ("INSERT ON main.task_logs", *(f"UPDATE ON main.{table}" for table in (
        "launches", "tasks", "agent_runs", "harness_sessions")))
    pages = db._execute("PRAGMA page_count").fetchone()[0] + 2
    run("CREATE TABLE IF NOT EXISTS filler (x)",
        *(f"CREATE TEMP TRIGGER no_room_{n} AFTER {change} BEGIN "
          f"INSERT INTO filler VALUES (zeroblob(1000000)); END"
          for n, change in enumerate(needs)),
        f"PRAGMA max_page_count = {pages}")
    with pytest.raises(sqlite3.OperationalError) as said:
        while True:
            db.record_audit("test", "filler", "x" * 40)
    assert disk.disk_is_full(said.value)
    try:
        yield
    finally:
        run("PRAGMA max_page_count = 1000000",
            *(f"DROP TRIGGER no_room_{n}" for n in range(len(needs))))


def wait_until(true) -> None:
    deadline = time.monotonic() + PATIENCE_SECONDS
    while not true():
        assert time.monotonic() < deadline, "it did not happen"
        time.sleep(0.02)


def test_machines_are_shown_and_ended(client, mock_client):
    """The Fleet page said "Internal Server Error", because looking also
    writes down when a machine was last seen. Ending one said so too, after
    the machine was gone."""
    launch_id, instance_id = launch_connected(client)
    db = client.app.state.orchestrator.db
    with full(db):
        listed = client.get("/instances")
        assert [i["id"] for i in listed.json()["instances"]] == [instance_id]

        refused = client.post(f"/instances/{instance_id}/name", json={"name": "x"})
        assert (refused.status_code, refused.json()["detail"]) == (507, disk.DISK_FULL)

        before = db.get_launch(launch_id)
        ended = client.delete(f"/instances/{instance_id}")
        assert ended.status_code == 200 and ended.json()["terminated"] is True
        assert mock_client.instances[instance_id].status == "terminated"
        assert client.get("/instances").json()["instances"] == []
        assert db.get_launch(launch_id) == before

    client.get("/instances")
    row = db.get_launch(launch_id)
    # Manifold's own termination, not one that a sweep found out about.
    assert (row["status"], row["resolved_at"]) == ("terminated", None)
    assert not [a for a in db.list_audit() if a["action"] == "external_termination_detected"]


def test_another_error_is_still_an_error(client, monkeypatch):
    def broken(*args, **kwargs):
        raise FileNotFoundError("something else")

    monkeypatch.setattr(client.app.state.orchestrator.db, "list_launches", broken)
    with pytest.raises(FileNotFoundError):
        client.get("/launches")


def test_an_idle_machine_is_ended(tmp_path, mock_client, mock_storage):
    """The sweep wrote its note first, and that error kept the machine. How
    it ended is written once there is room, though nobody looks."""
    app = create_app(
        make_settings(tmp_path, idle=IdleSettings(timeout_seconds=1.0, poll_seconds=0.05)),
        lambda_client=mock_client, storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(unpersisted=[]))
    with TestClient(app) as client:
        launch_id, instance_id = launch_connected(client)
        db = app.state.orchestrator.db
        with full(db):
            wait_until(lambda: mock_client.instances[instance_id].status == "terminated")
        wait_until(lambda: db.get_launch(launch_id)["status"] == "terminated")


def test_manifold_starts(tmp_path, mock_client, mock_storage, monkeypatch):
    """It did not, and a machine ran on. What the backend before left open is
    closed as soon as there is room."""
    monkeypatch.setattr("app.main.LEFT_OPEN_SECONDS", 0.05)

    # It is the telemetry's look that goes on with a launch in mid-boot.
    settings = make_settings(tmp_path, telemetry=TelemetrySettings(sample_seconds=0.1))

    def backend():
        app = create_app(
            settings, lambda_client=mock_client,
            storage_factory=lambda fs: mock_storage, connect_fn=mock_connect_fn,
            sidecar_factory=lambda conn: MockSidecarClient(unpersisted=[]))
        return app, app.state.orchestrator.db

    app, db = backend()
    with TestClient(app) as client:
        launch_id, instance_id = launch_connected(client)
        run = db.create_agent_run(goal="g", brain_instance_id="i-1", brain_model="m",
                                  max_steps=5)
        session = make_session(db, status="running")["id"]
        db.update_launch(launch_id, status="booting")       # stopped in mid-boot

    def left():
        return [db.get_launch(launch_id)["status"], db.get_agent_run(run)["status"],
                db.get_harness_session(session)["status"]]

    app, db = backend()
    with full(db):
        client = TestClient(app).__enter__()
        assert [i["id"] for i in client.get("/instances").json()["instances"]] == [instance_id]
        time.sleep(0.3)
        assert left() == ["booting", "running", "running"]
    try:
        wait_until(lambda: left() == ["active", "failed", "paused"])
        assert client.delete(f"/instances/{instance_id}").status_code == 200
    finally:
        client.__exit__(None, None, None)


def test_closing_late_leaves_alone_what_runs_now(tmp_path):
    """Between the start and the room, new work may have begun."""
    db = Database(str(tmp_path / "t.db"))
    old = db.create_agent_run(goal="g", brain_instance_id="i", brain_model="m", max_steps=5)
    db._execute("UPDATE agent_runs SET created_at = '2026-01-01T00:00:00+00:00'")
    new = db.create_agent_run(goal="g", brain_instance_id="i", brain_model="m", max_steps=5)
    again = db.create_agent_run(goal="g", brain_instance_id="i", brain_model="m", max_steps=5)
    db._execute("UPDATE agent_runs SET created_at = '2026-01-01T00:00:00+00:00', "
                "resumed_at = '2026-03-01T00:00:00+00:00' WHERE id = ?", (again,))
    assert db.agent_runs_left_running("2026-02-01T00:00:00+00:00") == [old]

    old, new = (make_session(db, status="running")["id"] for _ in range(2))
    assert HarnessStore(db).recover_after_restart(alive={new}) == [old]
    assert db.get_harness_session(new)["status"] == "running"
    db.close()


async def test_a_job_that_ends_meanwhile_has_its_result(rig, monkeypatch):  # noqa: F811
    """It stayed "running" for good, and with it its machine."""
    lost, append_log = [], rig.queue.append_log

    def append(task_id, line, *args):
        try:
            append_log(task_id, line, *args)
        except sqlite3.OperationalError:
            lost.append(line)
            raise

    monkeypatch.setattr(rig.queue, "append_log", append)
    rig.box.pull()
    d = await rig.backend()
    run = asyncio.create_task(d._run_task_guarded(rig.task(), "i-1", rig.conn))
    rig.box.say("before\n")
    await until(lambda: rig.printed() == ["before"])
    with full(rig.db):
        rig.box.say("meanwhile\nthe end\n")
        rig.box.end(3)
        await until(lambda: lost or run.done())
        await asyncio.sleep(0.3)
        assert rig.task()["status"] == "running" and not run.done()
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert (rig.task()["status"], rig.task()["exit_code"]) == ("failed", 3)
    assert rig.printed() == ["before", "meanwhile", "the end"]


def test_a_rescue_stops_before_the_disk_is_full(client, box, tmp_path, monkeypatch):  # noqa: F811
    """What fits is saved, nothing half is left, and the machine stays."""
    small, big = b"s" * 10, b"b" * 1000
    files = client.app.state.orchestrator.connections[box.id].ssh_connection().sftp_files
    files["/workspace/ephemeral/a.pt"] = small
    files["/workspace/ephemeral/b.pt"] = files["/workspace/ephemeral/c.pt"] = big
    says = json.loads(answer("a.pt", "b.pt", "c.pt"))
    for file, size in zip(says["files"], (10, 1000, 1000)):
        file["size_bytes"] = size
    box.says = json.dumps(says)
    set_data_safety(client, to_filesystem=False, to_local=True, local_dir=str(tmp_path / "here"))
    asked = []

    def room(folder, coming=0):
        if coming:
            asked.append(coming)
        if coming > 500:
            raise OSError(errno.ENOSPC, "1000 bytes more would have to fit")

    monkeypatch.setattr("app.orchestrator.keep_room", room)
    refused = box.end()
    assert refused.status_code == 409 and box.status() == "active"
    rescue = refused.json()["rescue"]
    assert [f["path"] for f in rescue["downloaded"]] == ["a.pt"]
    assert [f["path"] for f in rescue["unsaved"]] == ["b.pt", "c.pt"]
    assert {f["reason"] for f in rescue["skipped"]} == {
        "no room for it: 1000 bytes more would have to fit"}
    assert asked == [10, 1000]                  # c.pt was not begun
    here = [p.name for p in (tmp_path / "here").rglob("*") if p.is_file()]
    assert here == ["a.pt"]


def test_a_model_pull_stops_before_the_disk_is_full(client, tmp_path, monkeypatch):
    library = client.app.state.model_library = tmp_path / "models"
    library.mkdir()
    _, instance_id = launch_connected(client)
    client.app.state.orchestrator.connections[instance_id].ssh_connection().sftp_files[
        "/lambda/nfs/manifold-data/models/m.gguf"] = b"GGUF" * 1000
    pull = {"instance_id": instance_id, "name": "m.gguf"}
    with monkeypatch.context() as m:
        m.setattr(disk, "KEEP_FREE_BYTES", 2 ** 62)
        client.post("/models/pull", json=pull)
        job = client.get("/models/pulls").json()["pulls"][0]
        assert job["status"] == "failed"
        assert job["error"].startswith("not started: less than 0.5 GB is free on this computer")
        assert not (library / "m.gguf").exists()
    assert client.post("/models/pull", json=pull).status_code == 200
    assert (library / "m.gguf").read_bytes() == b"GGUF" * 1000


@pytest.mark.parametrize("change", ["add", "remove"])
def test_the_users_ssh_config_survives(tmp_path, monkeypatch, change):
    """It was emptied and then written again. On a full HFS+ disk nothing was
    left of it, and every termination may write it."""
    config = tmp_path / "config"
    monkeypatch.setattr(ide_attach, "SSH_CONFIG_PATH", str(config))
    config.write_text("Host mine\n  HostName example.org\n")
    ide_attach.write_ssh_config_block("i-1", "192.0.2.1", "/key", "/hosts")
    before = config.read_text()

    def no_room(fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(disk.os, "fsync", no_room)
    with pytest.raises(OSError):
        if change == "add":
            ide_attach.write_ssh_config_block("i-2", "192.0.2.2", "/key", "/hosts")
        else:
            ide_attach.remove_ssh_config_block("i-1")
    assert config.read_text() == before
    assert [p.name for p in tmp_path.iterdir()] == ["config"]
