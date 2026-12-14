"""Review round 6, coordinator fixes (outside the three fixers' files).

- One rule for what a .env value may hold (config.env_line_problem): no
  character str.splitlines() or dotenv could read as a line end, and no
  other control character. The settings routes and the writer both use it,
  so a real path holding a no-break space, a joiner or a new emoji is saved
  (round 5 refused it with a sentence that was not true), and a value
  holding U+2028 or a form feed can no longer become a second setting.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from app.config import update_env_file
from tests.harness_support import build_harness_app, isolate_home
from tests.test_harness_r5_http import OWNER, db_file, model, no_network  # noqa: F401  (fixtures)

# Characters that are ordinary text in a file name or a project id.
ORDINARY = {
    "zwnj": "‌",            # Persian words use it
    "narrow_nbsp": " ",
    "nbsp": "\xa0",
    "ideographic_space": "　",
    "zwj_emoji": "\U0001F469‍\U0001F4BB",
    "unicode15_emoji": "\U0001FAE8",
    "soft_hyphen": "\xad",
    "accent": "\xe9",
    "tab": None,                 # placeholder, see LINE_ENDS
}
del ORDINARY["tab"]

# Every character str.splitlines() splits on, plus NUL and a plain control.
LINE_ENDS = ["\n", "\r", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85",
             " ", " ", "\0", "\x01"]


@pytest.mark.parametrize("sep", LINE_ENDS, ids=[hex(ord(c)) for c in LINE_ENDS])
def test_the_env_writer_refuses_every_line_end_its_own_reader_splits_on(tmp_path, sep):
    env = tmp_path / ".env"
    env.write_text("MANIFOLD_API_TOKEN=real\n")
    with pytest.raises(ValueError):
        update_env_file(env, {"GCP_PROJECT_ID": f"proj{sep}MANIFOLD_API_TOKEN=other"})
    assert env.read_text() == "MANIFOLD_API_TOKEN=real\n"


@pytest.mark.parametrize("name", list(ORDINARY))
def test_the_env_writer_keeps_ordinary_unicode_exactly(tmp_path, name):
    env = tmp_path / ".env"
    value = f"/data/a{ORDINARY[name]}b/sa.json"
    update_env_file(env, {"GOOGLE_APPLICATION_CREDENTIALS": value})
    update_env_file(env, {"OTHER": "1"})             # a second save keeps it
    assert dotenv_values(env)["GOOGLE_APPLICATION_CREDENTIALS"] == value


@pytest.mark.parametrize("name", list(ORDINARY))
def test_gcp_config_saves_a_real_credentials_path_with_ordinary_unicode(
        tmp_path, monkeypatch, model, no_network, name):  # noqa: F811
    isolate_home(monkeypatch, tmp_path)
    folder = tmp_path / f"a{ORDINARY[name]}b"
    folder.mkdir()
    sa = folder / "sa.json"
    sa.write_text("{}")
    application = build_harness_app(tmp_path, model, api_token=OWNER, mock=True)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"},
                    raise_server_exceptions=False) as client:
        env = Path(db_file(client)).parent / ".env"
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-123", "default_zone": "us-central1-a",
            "credentials_file": str(sa)})
        assert resp.status_code == 200, (resp.status_code, resp.text[:300])
        assert dotenv_values(env)["GOOGLE_APPLICATION_CREDENTIALS"] == str(sa)


@pytest.mark.parametrize("sep", [" ", "\x0c", "\x85"], ids=["ls", "ff", "nel"])
def test_gcp_config_refuses_a_unicode_line_end_and_writes_nothing(
        tmp_path, monkeypatch, model, no_network, sep):  # noqa: F811
    isolate_home(monkeypatch, tmp_path)
    application = build_harness_app(tmp_path, model, api_token=OWNER, mock=True)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"},
                    raise_server_exceptions=False) as client:
        env = Path(db_file(client)).parent / ".env"
        before = env.read_bytes() if env.exists() else None
        resp = client.post("/settings/gcp-config", json={
            "project_id": f"proj{sep}MANIFOLD_API_TOKEN=x"})
        assert resp.status_code == 422, (resp.status_code, resp.text[:300])
        assert "line break" in resp.json()["detail"]
        assert (env.read_bytes() if env.exists() else None) == before


# == Workspace messages name a file in display form ========================
# A name holding a line break printed raw reads as two lines of the tool
# result (round 6, the files fixer's class sweep). Every workspace message
# that names the model's path now uses context_engine.display_name.


async def test_workspace_messages_quote_a_name_holding_a_line_break(tmp_path):
    import os

    from app.harness.workspace import LocalWorkspaceAdapter, _some

    (tmp_path / "dir\nx").mkdir()
    ws = LocalWorkspaceAdapter(os.path.realpath(tmp_path))
    with pytest.raises(FileNotFoundError) as missing:
        await ws.read_bytes("no\nsuch.txt", max_bytes=10)
    assert str(missing.value) == '"no\\nsuch.txt" does not exist'
    with pytest.raises(Exception) as folder:
        await ws.read_bytes("dir\nx", max_bytes=10)
    assert str(folder.value) == '"dir\\nx" is a directory'
    assert _some(["a\nb", "c"]) == '"a\\nb", c'
    assert _some(["plain.txt"]) == "plain.txt"          # ordinary names unchanged


# == Round 7: a .env value must read back exactly ==========================
# dotenv reads " #" as a comment, replaces ${...}, and treats a leading quote
# as a quoted value. The settings routes answered valid=true and the next
# start read another value. The writer now reads every value back with
# dotenv's own parser and refuses one that does not come back identical.

CHANGED_ON_READ = ["/Users/me/GCP #2/creds.json", "/Users/${HOME}x/c.json",
                   '"/q/creds.json', "'/q/creds.json", "trailing "]


@pytest.mark.parametrize("value", CHANGED_ON_READ)
def test_the_env_writer_refuses_a_value_dotenv_reads_back_differently(tmp_path, value):
    env = tmp_path / ".env"
    env.write_text("KEEP=1\n")
    with pytest.raises(ValueError):
        update_env_file(env, {"GOOGLE_APPLICATION_CREDENTIALS": value})
    assert env.read_text() == "KEEP=1\n"


@pytest.mark.parametrize("value", ["/a#b/c.json", "x y=z", "a\\b", "", "it's", "$HOME"])
def test_values_dotenv_reads_back_exactly_are_still_written(tmp_path, value):
    env = tmp_path / ".env"
    update_env_file(env, {"K": value})
    assert dotenv_values(env)["K"] == value


def test_gcp_config_refuses_a_path_that_would_read_back_as_another(
        tmp_path, monkeypatch, model, no_network):  # noqa: F811
    isolate_home(monkeypatch, tmp_path)
    folder = tmp_path / "GCP #2"
    folder.mkdir()
    sa = folder / "sa.json"
    sa.write_text("{}")
    application = build_harness_app(tmp_path, model, api_token=OWNER, mock=True)
    with TestClient(application, headers={"Authorization": f"Bearer {OWNER}"},
                    raise_server_exceptions=False) as client:
        env = Path(db_file(client)).parent / ".env"
        before = env.read_bytes() if env.exists() else None
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-123", "credentials_file": str(sa)})
        assert resp.status_code == 422, (resp.status_code, resp.text[:300])
        assert "read back differently" in resp.json()["detail"]
        assert (env.read_bytes() if env.exists() else None) == before
