"""Sending an OS notification. What gets one is tested where it happens."""

import asyncio
import subprocess
import threading

from app import notifications
from app.db import Database
from app.notifications import NotificationCenter
from app.preferences import Preferences, PreferenceStore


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
