"""Sending an OS notification. What gets one is tested where it happens."""

import asyncio
import sqlite3
import subprocess
import threading

from app import notifications
from app.db import Database
from app.notifications import NotificationCenter
from app.preferences import Preferences, PreferenceStore
from tests.test_safety_hook import launch_and_wait, wait_connected


def test_a_helper_that_never_ends_is_not_waited_for(monkeypatch):
    """After a restart macOS kept every osascript in the state "exiting" for
    many minutes, killed or not. The thread that waited for one kept the app
    from quitting."""
    waits, killed = [], []

    class Stuck:
        def __init__(self, argv, **_kwargs):
            pass

        def wait(self, timeout=None):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("osascript", timeout)

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(notifications.sys, "platform", "darwin")
    monkeypatch.setattr(notifications.subprocess, "Popen", Stuck)
    notifications.os_notify("title", "body")
    assert killed and waits == [notifications.OS_NOTIFY_TIMEOUT_SECONDS]


async def test_a_notification_is_sent_from_a_thread(tmp_path):
    """The helper may take seconds, and the event loop has other work."""
    sent = asyncio.get_running_loop().create_future()
    loop = asyncio.get_running_loop()

    def sender(title, body):
        loop.call_soon_threadsafe(sent.set_result, threading.current_thread())

    db = Database(str(tmp_path / "m.db"))
    center = NotificationCenter(db, PreferenceStore(db, Preferences()), sender=sender)
    assert center.notify("instance_idle", "title")
    assert await asyncio.wait_for(sent, 120) is not threading.current_thread()


def test_a_full_disk_does_not_keep_a_warning_quiet(tmp_path, monkeypatch):
    """The GPU that was left running to protect files goes on billing, and the
    database could not write that down. Nobody was told."""
    rang: list[str] = []
    db = Database(str(tmp_path / "m.db"))
    center = NotificationCenter(db, PreferenceStore(db, Preferences()),
                                sender=lambda title, body: rang.append(title))
    written = db.create_notification

    def full(**_row):
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr(db, "create_notification", full)
    for _ in range(3):              # the loops come back every few seconds
        assert center.notify("data_transferred", "left running", ref="i-1") is None
        assert center.notify_once("instance_idle", "idle", ref="i-1") is None
    assert rang == ["left running", "idle"]
    assert center.notify("data_transferred", "left running", ref="i-2") is None
    assert rang == ["left running", "idle", "left running"]

    # With room again it is in the bell too.
    monkeypatch.setattr(db, "create_notification", written)
    assert center.notify_once("instance_idle", "idle", ref="i-1")
    assert [row["title"] for row in center.list()] == ["idle"]


def test_a_kind_that_is_switched_off_stays_quiet_on_a_full_disk(tmp_path, monkeypatch):
    rang: list[str] = []
    db = Database(str(tmp_path / "m.db"))
    prefs = PreferenceStore(db, Preferences())
    prefs.update({"notifications": {"instance_idle": False}})
    center = NotificationCenter(db, prefs, sender=lambda title, body: rang.append(title))
    monkeypatch.setattr(db, "create_notification", lambda **_row: 1 / 0)
    assert center.notify("instance_idle", "idle", ref="i-1") is None and rang == []


def test_a_notification_says_what_can_be_opened(client):
    """16 of the 36 in a bell in daily use were about a job, and none led to it (Phase 642)."""
    db = client.app.state.orchestrator.db
    launches = {}
    for iid, status in (("i-on", "active"), ("i-over", "terminated")):
        launches[iid] = db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
            connection_mode="direct-ssh", hourly_rate_cents=129)
        db.update_launch(launches[iid], lambda_instance_id=iid, status=status)
    job, removed = (db.create_task(template="gpu-smoke", parameters={}) for _ in range(2))
    db.update_task(removed, status="succeeded")
    run = db.create_agent_run(goal="g", brain_instance_id="", brain_model="m", max_steps=3)
    watches = {}
    for name, launch in (("looks", None), ("got", "i-on"), ("had", "i-over"), ("removed", None)):
        watches[name] = db.create_watch(instance_type="gpu_1x_a10", region="us-east-1",
                                        filesystem=None, auto_launch=False)
        db.update_watch(watches[name], status="cancelled" if name == "removed" else "launched",
                        launch_id=launches.get(launch))
    db.create_harness_eval({"id": "ev_1", "name": "n", "workspace_root": "/w"})
    expected = {
        "ev_1": {"comparison": "ev_1"},
        f"watch:{watches['looks']}": {"watch": watches["looks"]},
        f"watch-unanswerable:{watches['looks']}": {"watch": watches["looks"]},
        f"watch:{watches['got']}": {"machine": "i-on"},
        f"watch:{watches['had']}": {"watch": watches["had"]},
        f"watch:{watches['removed']}": None,
        job: {"job": job}, f"{job}:cloud": {"job": job}, removed: None, run: {"run": run},
        "i-on": {"machine": "i-on"}, "idle:i-on": {"machine": "i-on"},
        f"bootstrap:{launches['i-on']}": {"machine": "i-on"},
        f"disk:i-on:/data:2027-01-01": {"machine": "i-on"},
        "i-over": None, launches["i-over"]: None, "hs_gone": None,
        "budget:2027-01:80:50": None, None: None}
    for ref in expected:
        db.create_notification(kind="job_failed", title="t", ref=ref)
    assert client.delete(f"/tasks/{removed}").status_code == 200
    listed = client.get("/notifications").json()["notifications"]
    assert {n["ref"]: n["about"] for n in listed} == expected


def test_files_that_were_saved_are_found_after_their_machine_has_ended(client):
    """Phase 652: it named a path, and led nowhere once the machine was gone."""
    instance_id = launch_and_wait(client)
    wait_connected(client, instance_id)
    assert client.delete(f"/instances/{instance_id}").status_code == 200

    def saved():
        return [n for n in client.get("/notifications").json()["notifications"]
                if n["title"].startswith("Saved data from")]
    (notice,) = saved()
    place = notice["about"]["files"]
    assert place.startswith("/lambda/nfs/manifold-data/ephemeral-backup/") and place.endswith("/")
    assert f"its scratch disk was copied to {place}" in notice["body"]
    assert "files" not in notice
    # Another one about the same machine is not about these files.
    db = client.app.state.orchestrator.db
    db.create_notification(kind="instance_idle", title="idle", ref=instance_id)
    assert client.get("/notifications").json()["notifications"][0]["about"] is None
    # Cleared, the row keeps nothing of what it said.
    client.delete("/notifications")
    assert not saved() and db._execute(
        "SELECT COUNT(*) FROM notifications WHERE files IS NOT NULL").fetchone()[0] == 0
