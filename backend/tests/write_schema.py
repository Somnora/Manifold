"""Writes the tables of this version's database into tests/schema_<version>.sql.
Once for each release, right after its version number is set (from backend/):

    uv run python -m tests.write_schema
"""

import sqlite3
import tempfile
import tomllib
from pathlib import Path

from app.db import Database

HERE = Path(__file__).parent


def schema_file() -> Path:
    project = tomllib.loads((HERE.parent / "pyproject.toml").read_text(encoding="utf-8"))
    return HERE / f"schema_{project['project']['version'].replace('.', '_')}.sql"


def tables() -> str:
    with tempfile.TemporaryDirectory() as folder:
        Database(f"{folder}/new.db")
        with sqlite3.connect(f"{folder}/new.db") as db:
            made = db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL "
                              "AND name NOT LIKE 'sqlite_%' ORDER BY type DESC, name").fetchall()
    return "".join(f"{sql.strip()};\n" for sql, in made)


if __name__ == "__main__":
    file = schema_file()
    file.write_text(f"-- The tables of a database that Manifold {file.stem[7:].replace('_', '.')} "
                    "makes.\n-- Never changed; tests/test_update_from_before.py reads it.\n"
                    + tables(), encoding="utf-8")
    print(f"written: {file.name}")
