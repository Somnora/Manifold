"""Phase 427: what is said once stays said. The warning about the budget came
again after every start of the app, and "Clear" in the bell brought back every
warning whose reason was still there. Also: the last words of a closed
terminal, which were codes for colors."""

import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest

from app.db import Database
from app.terminal_sessions import TerminalSession


def spend(client, usd):
    """A machine that ran just now and cost `usd`: the minute that counts for a second."""
    db, now = client.app.state.orchestrator.db, datetime.now(timezone.utc)
    launch = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        connection_mode="direct-ssh", hourly_rate_cents=round(usd * 100 * 60))
    second_ago = (now - timedelta(seconds=1)).isoformat()
    db.update_launch(launch, status="terminated", launched_type="gpu_1x_a10",
                     lambda_instance_id=f"i-{launch}", launched_at=second_ago,
                     terminated_at=now.isoformat())


def bell(client):
    return client.get("/notifications").json()["notifications"]


@pytest.fixture
def look(client, os_pings):
    """Looks at the budget as the loop does, and says what rang."""
    from app.dispatcher import Dispatcher
    dispatcher = client.app.state.dispatcher
    assert isinstance(dispatcher, Dispatcher)

    def now() -> list[str]:
        os_pings.clear()
        dispatcher._check_budget_once()
        return [title for title, _ in os_pings]
    return now


def budget(client, usd):
    client.put("/preferences", json={"guardrails": {"monthly_budget_usd": usd}})


def test_each_share_of_the_budget_is_said_once(client, look):
    budget(client, 10.0)
    assert look() == []
    spend(client, 5.5)
    [half] = look()
    assert half.startswith("50% of the monthly budget: $5.") and half.endswith("of $10.00")
    assert look() == []
    assert client.delete("/notifications").status_code == 200
    assert look() == [] and bell(client) == []
    spend(client, 6)
    [all_of_it] = look()
    assert all_of_it.startswith("Monthly budget spent: $11.")
    assert look() == []
    # Another budget is another question.
    budget(client, 12.0)
    assert [title[:3] for title in look()] == ["80%"]


def test_a_new_start_does_not_say_it_again(client, look):
    """It was kept in memory. What a new process knows is the database."""
    budget(client, 10.0)
    spend(client, 9)
    assert len(look()) == 1
    names = {name for name in vars(client.app.state.dispatcher) if "budget" in name}
    assert names == set()
    assert client.app.state.orchestrator.db.notification_exists(
        "budget_threshold", f"budget:{datetime.now():%Y-%m}:0.8:10")


def test_the_month_is_that_of_this_computer(client, look, monkeypatch):
    """Phase 635: it was that of UTC. In New York the last evening of a month was the next
    one, and what the page called 90% of the budget was nothing to the bell."""
    db = client.app.state.orchestrator.db
    launch = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
        connection_mode="direct-ssh", hourly_rate_cents=900)
    db.update_launch(launch, status="terminated", lambda_instance_id="i-december",
                     launched_at="2026-12-20T10:00:00+00:00",
                     terminated_at="2026-12-20T11:00:00+00:00")
    budget(client, 10.0)
    monkeypatch.setattr("app.dispatcher.utcnow", lambda: "2027-01-01T03:00:00+00:00")
    try:
        monkeypatch.setenv("TZ", "UTC")
        time.tzset()
        assert look() == []
        monkeypatch.setenv("TZ", "America/New_York")
        time.tzset()
        assert look() == ["80% of the monthly budget: $9.00 of $10.00"]
        assert db.notification_exists("budget_threshold", "budget:2026-12:0.8:10")
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


def test_a_cleared_bell_is_empty_and_remembers(tmp_path):
    db = Database(str(tmp_path / "m.db"))
    db.create_notification(kind="instance_idle", title="idle", body="$3", ref="idle:i-1")
    db.create_notification(kind="other_port", title="port")
    assert db.clear_notifications() == 2 and db.clear_notifications() == 0
    assert db.list_notifications() == [] and db.unread_notification_count() == 0
    assert db.notification_exists("instance_idle", "idle:i-1")
    assert not db.notification_exists("instance_idle", "idle:i-2")
    # Nothing of what it said is left.
    rows = db._execute("SELECT title, body FROM notifications").fetchall()
    assert [tuple(row) for row in rows] == [("", "")]
    db._execute("UPDATE notifications SET at = '2026-01-01T00:00:00+00:00'")
    db.clear_notifications()
    assert not db.notification_exists("instance_idle", "idle:i-1")


def test_a_bell_from_before_is_taken_over(tmp_path):
    path = str(tmp_path / "m.db")
    old = sqlite3.connect(path)
    old.execute("CREATE TABLE notifications (id TEXT PRIMARY KEY, at TEXT NOT NULL, kind TEXT "
                "NOT NULL, title TEXT NOT NULL, body TEXT NOT NULL DEFAULT '', ref TEXT, "
                "read INTEGER NOT NULL DEFAULT 0)")
    old.execute("INSERT INTO notifications VALUES ('a', '2026-12-01', 'job_failed', 't', '', 'x', 0)")
    old.commit()
    old.close()
    db = Database(path)
    assert [row["title"] for row in db.list_notifications()] == ["t"]
    assert "cleared" not in db.list_notifications()[0] and db.clear_notifications() == 1


# -- the last words of a terminal ------------------------------------------------------

ZSH = ("\x1b[1m\x1b[7m%\x1b[27m\x1b[1m\x1b[0m" + " " * 79 + "\r \r"
       "\r\x1b[0m\x1b[27m\x1b[24m\x1b[Jann@mac tmp % \x1b[K\x1b[?2004h")


def last_words(*output, chars=160):
    session = TerminalSession("local:t", write_input=lambda d: None,
                              resize=lambda c, r: None, close=lambda: None)
    session._scrollback.extend(output)
    return session.tail_text(chars)


def test_the_last_words_of_a_terminal_can_be_read():
    said = last_words("\x1b]0;ann@mac: train\x07", ZSH, "p\bpython train.py\x1b[?2004l\r\r\n",
                      "\x1b[32mepoch 1\x1b[0m\r\n", "  5%|#   |\r 50%|##  |\r 99%|####|\r\n", ZSH)
    assert said == "ann@mac tmp % python train.py epoch 1 99%|####| ann@mac tmp %"
    assert last_words("a" * 500, chars=20) == "a" * 20 and last_words() == ""


def test_a_key_does_not_get_into_the_audit_log():
    key = "hf_" + "Ab1" * 12
    assert key not in (said := last_words(ZSH, f"export HF_TOKEN={key}\r\r\n", ZSH))
    assert "export HF_TOKEN=" in said
    assert key[-20:] not in last_words(f"echo {key}\r\n", chars=25)


def test_the_notice_about_a_closed_shell(client):
    """The function that writes it had never run in a test."""
    session = TerminalSession("local:abcdef123", write_input=lambda d: None,
                              resize=lambda c, r: None, close=lambda: None)
    session._scrollback.append(ZSH + "\x1b[31mloss 0.2\x1b[0m\r\n")
    client.app.state.terminal_sessions._on_reap(session, 5400.0)
    [said] = [n for n in bell(client) if n["kind"] == "terminal_reaped"]
    assert "had no viewer for 90 minutes" in said["body"]
    assert said["body"].endswith("Last output: ann@mac tmp % loss 0.2")
    [row] = [r for r in client.get("/audit").json()["entries"] if r["action"] == "terminal_reaped"]
    assert row["detail"].endswith("shell killed after 90m detached; "
                                  "last output: ann@mac tmp % loss 0.2")
