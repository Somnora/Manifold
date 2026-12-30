"""The database of a version before, opened by this one (Phase 194).

CREATE TABLE IF NOT EXISTS leaves a table as it is, so a new column also needs
its _ensure_column. Every other test starts with an empty database and cannot
see that one is missing; on a user's computer the app then fails.

Each release leaves its schema here (Phase 522). A table that came with one and
gets a column after it is right in an update from the release before, because
there the whole table is new."""

import sqlite3
from pathlib import Path

import pytest

from app.db import Database
from tests.write_schema import schema_file

RELEASES = sorted(Path(__file__).parent.glob("schema_*.sql"))


def columns(path) -> dict[str, dict[str, tuple]]:
    """{table: {column: (type, not null, default, part of the key)}}"""
    with sqlite3.connect(path) as db:
        tables = [name for name, in db.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
        return {table: {row[1]: row[2:] for row in db.execute(f"PRAGMA table_info('{table}')")}
                for table in tables}


@pytest.fixture(params=RELEASES, ids=lambda release: release.stem)
def before(request) -> str:
    return request.param.read_text(encoding="utf-8")


@pytest.fixture
def updated(tmp_path, before):
    path = tmp_path / "before.db"
    with sqlite3.connect(path) as db:
        db.executescript(before)
        db.execute("INSERT INTO audit_log (at, actor, action, detail) "
                   "VALUES ('2026-12-01T00:00:00+00:00', 'api', 'launch', 'kept')")
    Database(str(path))
    return path


def test_this_version_left_its_schema():
    assert schema_file() in RELEASES, "run: uv run python -m tests.write_schema"


def test_it_has_every_table_and_column_of_a_new_one(updated, tmp_path):
    Database(str(tmp_path / "new.db"))
    new, old = columns(tmp_path / "new.db"), columns(updated)
    missing = [f"{table}.{column}" for table in new for column in new[table]
               if column not in old.get(table, {})]
    assert missing == [], "a new column needs its _ensure_column in db.py"


def test_nothing_of_the_old_one_is_gone(updated, before, tmp_path):
    with sqlite3.connect(tmp_path / "as_it_was.db") as db:
        db.executescript(before)
    was, is_now = columns(tmp_path / "as_it_was.db"), columns(updated)
    assert all(is_now[table].items() >= was[table].items() for table in was)
    with sqlite3.connect(updated) as db:
        assert db.execute("SELECT detail FROM audit_log").fetchall() == [("kept",)]
