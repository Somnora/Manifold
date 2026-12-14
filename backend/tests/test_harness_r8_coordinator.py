"""Review round 8, coordinator fixes: the settings routes and the .env writer.

- A Lambda key is stripped like the Shadeform key, and no key route puts the
  validation call's exception text in its answer (an HTTP library's error
  can quote the Authorization header, which holds the key).
- Both key routes apply the .env read-back rule before they validate, so a
  key .env would read back differently is a 422, not a 500 after the call.
- A GCP credentials path is saved as the absolute path that was checked.
- .env is read and written as UTF-8 whatever the locale, and replaced in
  one step, so a failed write never empties it.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from app.config import update_env_file
from app.lambda_api import MockLambdaClient
from tests.test_settings import make_unconfigured_app

KEY = "secret_demo_SECRETVALUE123"


def _quoting_factory(api_key):
    """A client whose validation call fails the way h11 does for a header
    value ending in whitespace: its message quotes the header."""
    client = MockLambdaClient()

    async def fail():
        raise RuntimeError(f"Illegal header value b'Bearer {api_key}'")
    client.list_instance_types = fail
    return client


def test_a_failed_lambda_validation_never_returns_the_key(tmp_path):
    app = make_unconfigured_app(tmp_path, lambda_client_factory=_quoting_factory)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/lambda-key", json={"api_key": KEY})
        assert resp.status_code == 502
        assert KEY not in resp.text
        assert "RuntimeError" in resp.json()["detail"]


def test_a_lambda_key_is_stripped_before_it_is_used(tmp_path):
    seen = []

    def factory(api_key):
        seen.append(api_key)
        return MockLambdaClient()
    app = make_unconfigured_app(tmp_path, lambda_client_factory=factory)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/lambda-key", json={"api_key": f" {KEY} \t"})
        assert resp.status_code == 200, resp.text
    assert seen == [KEY]
    assert dotenv_values(tmp_path / ".env")["LAMBDA_API_KEY"] == KEY


@pytest.mark.parametrize("key", ["abcd1234 #tail", "abcd${HOME}x", "'abcd1234"])
def test_a_lambda_key_env_would_read_back_differently_is_422_before_validation(tmp_path, key):
    seen = []

    def factory(api_key):
        seen.append(api_key)
        return MockLambdaClient()
    app = make_unconfigured_app(tmp_path, lambda_client_factory=factory)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/lambda-key", json={"api_key": key})
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])
        assert key not in resp.text
    assert seen == []                        # never sent anywhere
    env = tmp_path / ".env"
    assert not env.exists() or "LAMBDA_API_KEY" not in env.read_text()


def test_the_shadeform_route_never_returns_the_validation_error_text(tmp_path):
    from app.providers.base import ProviderUnreachable
    from app.main import create_app
    from app.lambda_api import SwappableLambdaClient, UnconfiguredLambdaClient
    from tests.conftest import make_settings, mock_connect_fn

    class Quoting:
        def __init__(self, api_key):
            self.api_key = api_key

        async def list_instances(self, fresh=False):
            raise ProviderUnreachable(f"Illegal header value b'Bearer {self.api_key}'")

    app = create_app(
        make_settings(tmp_path, lambda_api_key=""),
        lambda_client=SwappableLambdaClient(UnconfiguredLambdaClient()),
        storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: None, shadeform_provider_factory=Quoting,
        env_path=tmp_path / ".env")
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/shadeform-key", json={"api_key": KEY})
        assert resp.status_code == 502, resp.text
        assert KEY not in resp.text


def test_a_gcp_credentials_path_is_saved_as_the_absolute_path_checked(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "sa.json").write_text("{}")
    monkeypatch.setenv("HOME", str(home))
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-1", "credentials_file": "~/sa.json"})
        assert resp.status_code == 200, resp.text
    saved = dotenv_values(tmp_path / ".env")["GOOGLE_APPLICATION_CREDENTIALS"]
    assert saved == str(home / "sa.json")


def test_the_env_writer_names_utf8_for_every_text_open(tmp_path, monkeypatch):
    """On Windows the locale encoding is cp1252, and load_dotenv reads UTF-8.
    This Mac's locale is UTF-8, so the test checks the writer never leaves
    the encoding to the locale: every text-mode open must name UTF-8."""
    import builtins
    import io

    real_open = io.open
    unnamed = []

    def strict_open(file, mode="r", *args, **kwargs):
        encoding = kwargs.get("encoding", args[1] if len(args) > 1 else None)
        if "b" not in mode and str(file).startswith(str(tmp_path)) and encoding in (None, "locale"):
            unnamed.append((str(file), mode))
        return real_open(file, mode, *args, **kwargs)
    monkeypatch.setattr(io, "open", strict_open)
    monkeypatch.setattr(builtins, "open", strict_open)
    env = tmp_path / ".env"
    env.write_bytes(b"MANIFOLD_API_TOKEN=keep\n")
    value = "C:\\Users\\Jos\xe9\\a\u200cb\\sa.json"
    update_env_file(env, {"GOOGLE_APPLICATION_CREDENTIALS": value})
    assert unnamed == []
    values = dotenv_values(env)
    assert values["GOOGLE_APPLICATION_CREDENTIALS"] == value
    assert values["MANIFOLD_API_TOKEN"] == "keep"


def test_a_failed_env_write_leaves_the_old_file_whole(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("MANIFOLD_API_TOKEN=keep\n", encoding="utf-8")

    def boom(*args, **kwargs):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        update_env_file(env, {"OTHER": "1"})
    assert env.read_text(encoding="utf-8") == "MANIFOLD_API_TOKEN=keep\n"
    assert [p.name for p in tmp_path.iterdir()] == [".env"]   # no temp file left


# == Round 9 ===============================================================
# The writer's temporary file is created with the old file's permissions
# (or 0600) from the start, never readable by others for a moment; a
# symlinked .env keeps its link (the target is replaced); a folder Manifold
# cannot create files in falls back to writing in place, as before round 8;
# a GCP path is saved absolute with ~ expanded but symlinks kept (a key
# rotated by repointing its link keeps working, and a symlink loop is a 422).


def test_the_temporary_env_file_is_never_readable_by_others(tmp_path, monkeypatch):
    import stat as stat_mod

    env = tmp_path / ".env"
    env.write_text("MANIFOLD_API_TOKEN=keep\n", encoding="utf-8")
    env.chmod(0o600)
    seen = []
    real_fsync = os.fsync

    def spy(fd):
        # Called once the secrets are in the temporary file, before any
        # chmod: its mode here is what another user could have read.
        seen.append(stat_mod.S_IMODE(os.fstat(fd).st_mode))
        return real_fsync(fd)
    monkeypatch.setattr(os, "fsync", spy)
    old_umask = os.umask(0o022)
    try:
        update_env_file(env, {"OTHER": "1"})
    finally:
        os.umask(old_umask)
    assert seen == [0o600]
    assert stat_mod.S_IMODE(env.stat().st_mode) == 0o600


def test_a_new_env_file_is_created_owner_only(tmp_path):
    import stat as stat_mod

    env = tmp_path / ".env"
    update_env_file(env, {"K": "v"})
    assert stat_mod.S_IMODE(env.stat().st_mode) == 0o600


def test_a_symlinked_env_keeps_its_link_and_updates_the_target(tmp_path):
    real = tmp_path / "secrets" / "manifold.env"
    real.parent.mkdir()
    real.write_text("KEEP=1\n", encoding="utf-8")
    env = tmp_path / ".env"
    env.symlink_to(real)
    update_env_file(env, {"NEW": "2"})
    assert env.is_symlink()
    assert dotenv_values(real) == {"KEEP": "1", "NEW": "2"}


def test_a_folder_without_write_access_falls_back_to_writing_in_place(tmp_path):
    folder = tmp_path / "ro"
    folder.mkdir()
    env = folder / ".env"
    env.write_text("KEEP=1\n", encoding="utf-8")
    folder.chmod(0o500)
    try:
        update_env_file(env, {"NEW": "2"})
        assert dotenv_values(env) == {"KEEP": "1", "NEW": "2"}
    finally:
        folder.chmod(0o700)


def test_a_gcp_path_keeps_its_symlink_and_a_loop_is_422(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "key-v2.json").write_text("{}")
    (home / "sa.json").symlink_to(home / "key-v2.json")
    (home / "loop.json").symlink_to(home / "loop.json")
    monkeypatch.setenv("HOME", str(home))
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-1", "credentials_file": "~/sa.json"})
        assert resp.status_code == 200, resp.text
        saved = dotenv_values(tmp_path / ".env")["GOOGLE_APPLICATION_CREDENTIALS"]
        assert saved == str(home / "sa.json")              # the link, not its target
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-1", "credentials_file": "~/loop.json"})
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])


# == Round 10 ==============================================================
# The GCP path is made absolute without removing ".." as text: after a
# symlinked folder, ".." means the link target's parent, as the SDK's open()
# reads it. An is_file() that fails for another reason (no permission, a
# name too long) is a 422, not a 500.


def test_a_gcp_path_through_a_symlinked_folder_and_dotdot_is_saved_as_written(
        tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "real" / "keys").mkdir(parents=True)
    (home / "real" / "sa.json").write_text("{}")
    (home / "link").symlink_to(home / "real" / "keys")
    monkeypatch.setenv("HOME", str(home))
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        # ~/link/../sa.json is real/sa.json to open(); as text it is ~/sa.json.
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-1", "credentials_file": "~/link/../sa.json"})
        assert resp.status_code == 200, resp.text
    saved = dotenv_values(tmp_path / ".env")["GOOGLE_APPLICATION_CREDENTIALS"]
    assert saved == str(home / "link" / ".." / "sa.json")
    assert os.path.isfile(saved)


def test_a_gcp_path_that_cannot_be_checked_is_422(tmp_path):
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-1", "credentials_file": "/" + "x" * 5000})
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])


# == Round 11 ==============================================================


def test_every_copy_of_a_key_is_rewritten(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LAMBDA_API_KEY=old1\n# note\nexport LAMBDA_API_KEY=old2\nKEEP=1\n",
                   encoding="utf-8")
    update_env_file(env, {"LAMBDA_API_KEY": "new"})
    values = dotenv_values(env)
    assert values["LAMBDA_API_KEY"] == "new"
    assert values["KEEP"] == "1"
    assert "old1" not in env.read_text() and "old2" not in env.read_text()
    assert "# note" in env.read_text()


def test_a_gcp_path_for_another_users_home_is_422(tmp_path):
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/gcp-config", json={
            "project_id": "my-proj-1",
            "credentials_file": "~no_such_user_zz9/sa.json"})
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])


def test_an_unreadable_gcp_credentials_file_is_422(tmp_path):
    sa = tmp_path / "sa.json"
    sa.write_text("{}")
    sa.chmod(0o000)
    app = make_unconfigured_app(tmp_path)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post("/settings/gcp-config", json={
                "project_id": "my-proj-1", "credentials_file": str(sa)})
            assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    finally:
        sa.chmod(0o600)


def test_a_blank_gcp_project_id_never_overwrites_a_saved_one(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GCP_PROJECT_ID=working-proj\n", encoding="utf-8")
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/gcp-config", json={"project_id": "      "})
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])
    assert dotenv_values(env)["GCP_PROJECT_ID"] == "working-proj"


@pytest.mark.parametrize("url,body", [
    ("/settings/lambda-key", {"api_keyy": KEY}),
    ("/settings/lambda-key", {"api_key": [KEY]}),
    ("/settings/shadeform-key", {"key": KEY}),
    ("/settings/s3-keys", {"access_key_id": KEY}),
])
def test_a_settings_validation_error_never_echoes_the_body(tmp_path, url, body):
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(url, json=body)
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])
        assert KEY not in resp.text
        assert resp.json()["detail"]          # still says what was wrong


# == Round 12 ==============================================================
# The writer reads .env with dotenv's own parser, so it sees exactly the
# bindings a start reads: every spelling of a key (export<TAB>, a quoted
# key), lines split only where dotenv splits them, and a multi-line quoted
# value kept whole. The research-key vault's 422 never repeats the value.


def test_every_spelling_of_a_key_is_rewritten(tmp_path):
    env = tmp_path / ".env"
    env.write_text("K=old0\nexport\tK=old1\n'K'=old2\nKEEP=1\n", encoding="utf-8")
    update_env_file(env, {"K": "new"})
    assert dotenv_values(env) == {"K": "new", "KEEP": "1"}
    assert "old" not in env.read_text(encoding="utf-8")


def test_the_writer_splits_lines_only_where_dotenv_does(tmp_path):
    env = tmp_path / ".env"
    original = ("# note\x0cEVIL=1\nA=x\x85y\n"
                'PEM="line1\nK=inside\nline3"\n')
    env.write_text(original, encoding="utf-8")
    before = dotenv_values(env)
    update_env_file(env, {"K": "new"})
    after = dotenv_values(env)
    assert "EVIL" not in after
    assert after["A"] == before["A"] == "x\x85y"
    assert after["PEM"] == before["PEM"] == "line1\nK=inside\nline3"
    assert after["K"] == "new"
    assert env.read_text(encoding="utf-8").startswith(original)   # untouched, then appended


def test_a_file_without_a_final_newline_gets_the_new_key_on_its_own_line(tmp_path):
    env = tmp_path / ".env"
    env.write_text("A=1", encoding="utf-8")
    update_env_file(env, {"B": "2"})
    assert dotenv_values(env) == {"A": "1", "B": "2"}


@pytest.mark.parametrize("body", [{"valu": KEY}, {"value": [KEY]}, {"value": KEY * 300}])
def test_a_research_key_validation_error_never_echoes_the_value(tmp_path, body):
    app = make_unconfigured_app(tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.put("/research-keys/HF_TOKEN", json=body)
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])
        assert KEY not in resp.text


# == Round 13 ==============================================================


def test_a_new_value_that_would_close_an_earlier_unclosed_quote_is_refused(tmp_path):
    env = tmp_path / ".env"
    original = "A='unterminated\nMANIFOLD_API_TOKEN=tok\n"
    env.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError):
        update_env_file(env, {"LAMBDA_API_KEY": "it's"})
    assert env.read_text(encoding="utf-8") == original           # nothing written


def test_blank_lines_and_crlf_around_a_rewritten_key_are_kept(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"A=1\r\n\r\n\r\nK=old\r\nB=2\r\n")
    update_env_file(env, {"K": "new"})
    assert env.read_bytes() == b"A=1\r\n\r\n\r\nK=new\r\nB=2\r\n"


def test_a_lambda_key_that_cannot_be_saved_is_422_not_500(tmp_path):
    (tmp_path / ".env").write_text("A='unterminated\n", encoding="utf-8")
    app = make_unconfigured_app(tmp_path, lambda_client_factory=lambda key: MockLambdaClient())
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post("/settings/lambda-key", json={"api_key": "abc'def123"})
        assert resp.status_code == 422, (resp.status_code, resp.text[:200])
        assert "abc'def123" not in resp.text


@pytest.mark.parametrize("sep", [" ", " ", "\x85"])
def test_a_research_key_holding_a_unicode_line_break_is_refused(sep):
    from app.research_keys import validate_value
    assert validate_value(f"secret{sep}other_key=planted") is not None


# == Round 14 ==============================================================


def test_a_file_with_cr_only_line_endings_can_still_be_saved(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"A=1\rK=old\rB=2\r")
    update_env_file(env, {"K": "new"})
    assert dotenv_values(env) == {"A": "1", "K": "new", "B": "2"}
    assert env.read_bytes().startswith(b"A=1\rK=new\rB=2\r")


def test_a_research_key_rotation_replaces_every_copy(tmp_path):
    from app.research_keys import ResearchKeyStore
    path = tmp_path / "research-keys.env"
    path.write_text("# hand edited\nhf_token=OLD1\nwandb=x\nhf_token=OLD2\n", encoding="utf-8")
    store = ResearchKeyStore(path)
    assert store.set("hf_token", "NEW_rotated") is True
    assert store.get("hf_token") == "NEW_rotated"
    assert store.names() == {"hf_token": len("NEW_rotated"), "wandb": 1}
    text = path.read_text(encoding="utf-8")
    assert text.count("hf_token=") == 1 and "# hand edited" in text and "wandb=x" in text


def test_a_research_key_line_break_refusal_says_line_break():
    from app.research_keys import validate_value
    assert "line break" in validate_value("secret x")


# == Round 15 ==============================================================


def test_a_vault_file_saved_with_a_bom_reads_its_first_key(tmp_path):
    from app.research_keys import ResearchKeyStore
    path = tmp_path / "research-keys.env"
    path.write_bytes("﻿hf_token=OLD\nwandb=x\n".encode("utf-8"))
    store = ResearchKeyStore(path)
    assert store.names() == {"hf_token": 3, "wandb": 1}
    assert store.get("hf_token") == "OLD"
    assert store.set("hf_token", "NEW") is True
    assert store.get("hf_token") == "NEW"
    text = path.read_text(encoding="utf-8")
    assert "OLD" not in text and text.count("hf_token=") == 1


# == Round 18 ==============================================================
# A .env saved with a UTF-8 byte-order mark (Notepad's "UTF-8 with BOM",
# PowerShell 5.1) is read as utf-8-sig everywhere, so its first setting is
# not hidden, and the writer rewrites it in place (the BOM is dropped).


def test_a_bom_env_keeps_its_first_setting_at_start(tmp_path, monkeypatch):
    from app.config import load_settings
    monkeypatch.delenv("MANIFOLD_API_TOKEN", raising=False)
    monkeypatch.delenv("LAMBDA_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_bytes(b"\xef\xbb\xbfMANIFOLD_API_TOKEN=original-token\r\nLAMBDA_API_KEY=secret_x\r\n")
    settings = load_settings(env_path=env)
    assert settings.api_token == "original-token"
    monkeypatch.delenv("MANIFOLD_API_TOKEN", raising=False)
    monkeypatch.delenv("LAMBDA_API_KEY", raising=False)


def test_the_writer_rewrites_a_bom_first_key_in_place(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"\xef\xbb\xbfMANIFOLD_API_TOKEN=old\r\nB=2\r\n")
    update_env_file(env, {"MANIFOLD_API_TOKEN": "new"})
    assert env.read_bytes() == b"MANIFOLD_API_TOKEN=new\r\nB=2\r\n"


def test_doctor_and_desktop_read_a_bom_env(tmp_path):
    import inspect

    import app.doctor as doctor
    src = inspect.getsource(doctor)
    assert 'encoding="utf-8-sig"' in src
    desktop_src = (Path(__file__).resolve().parents[1] / "desktop.py").read_text(encoding="utf-8")
    assert 'encoding="utf-8-sig"' in desktop_src


# == Round 19 ==============================================================


def test_a_research_key_name_ending_in_a_newline_is_refused():
    from app.research_keys import validate_name
    assert validate_name("hf_token\n") is not None
    assert validate_name("hf_token") is None


def test_a_vault_file_that_is_not_utf8_is_a_409_not_a_500(tmp_path):
    from app.main import create_app
    from app.lambda_api import SwappableLambdaClient, UnconfiguredLambdaClient
    from tests.conftest import make_settings, mock_connect_fn

    vault = tmp_path / "research-keys.env"
    vault.write_bytes(b"# caf\xe9 (an ANSI comment)\nhf_token=abc\n")
    app = create_app(
        make_settings(tmp_path, lambda_api_key=""),
        lambda_client=SwappableLambdaClient(UnconfiguredLambdaClient()),
        storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: None, env_path=tmp_path / ".env",
        research_keys_path=vault)
    with TestClient(app, raise_server_exceptions=False) as client:
        for method, url, body in [("get", "/research-keys", None),
                                  ("put", "/research-keys/hf_token", {"value": "new"}),
                                  ("post", "/research-keys/hf_token/value", {"purpose": "test"}),
                                  ("delete", "/research-keys/hf_token", None)]:
            resp = getattr(client, method)(url, **({"json": body} if body is not None else {}))
            assert resp.status_code == 409, (url, resp.status_code, resp.text[:200])
            assert "UTF-8" in resp.json()["detail"]
    assert vault.read_bytes() == b"# caf\xe9 (an ANSI comment)\nhf_token=abc\n"   # untouched
