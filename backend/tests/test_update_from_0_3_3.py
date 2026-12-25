"""The database of the version before, opened by this one (Phase 194).

CREATE TABLE IF NOT EXISTS leaves a table as it is, so a new column also needs
its _ensure_column. Every other test starts with an empty database and cannot
see that one is missing; on a user's computer the app then fails."""

import sqlite3
from pathlib import Path

import pytest

from app.db import Database

BEFORE = (Path(__file__).parent / "schema_0_3_3.sql").read_text()


def columns(path) -> dict[str, dict[str, tuple]]:
    """{table: {column: (type, not null, default, part of the key)}}"""
    with sqlite3.connect(path) as db:
        tables = [name for name, in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return {table: {row[1]: row[2:] for row in db.execute(f"PRAGMA table_info('{table}')")}
                for table in tables}


@pytest.fixture
def updated(tmp_path):
    path = tmp_path / "before.db"
    with sqlite3.connect(path) as db:
        db.executescript(BEFORE)
        db.execute("INSERT INTO audit_log (at, actor, action, detail) "
                   "VALUES ('2026-12-01T00:00:00+00:00', 'api', 'launch', 'kept')")
    Database(str(path))
    return path


def test_it_has_every_table_and_column_of_a_new_one(updated, tmp_path):
    Database(str(tmp_path / "new.db"))
    new, old = columns(tmp_path / "new.db"), columns(updated)
    missing = [f"{table}.{column}" for table in new for column in new[table]
               if column not in old.get(table, {})]
    assert missing == [], "a new column needs its _ensure_column in db.py"


def test_nothing_of_the_old_one_is_gone(updated, tmp_path):
    with sqlite3.connect(tmp_path / "as_it_was.db") as db:
        db.executescript(BEFORE)
    was, is_now = columns(tmp_path / "as_it_was.db"), columns(updated)
    assert all(is_now[table].items() >= was[table].items() for table in was)
    with sqlite3.connect(updated) as db:
        assert db.execute("SELECT detail FROM audit_log").fetchall() == [("kept",)]
