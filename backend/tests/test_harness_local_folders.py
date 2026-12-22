"""Phase 127: allowing agents into a folder from the app.

harness.local_roots in config.yaml used to be the only way to let a local
session open a folder. An admin can now allow one from Settings or the
Workbench (app/harness/local_folders.py). This file checks, through the real
app, that:

- it counts at once, for that folder and what is under it, and nothing else;
- it can only be added by an admin on the backend's own machine, and what no
  session may ever open cannot be added;
- taking it back reaches sessions that already exist, a running one too;
- a folder swapped for a symlink stops counting;
- its path never shows up where a viewer can read.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from app.auth import from_this_machine
from app.db import Database
from app.harness import HarnessError
from app.harness.local_folders import LocalFolders
from app.harness.workspace import RootRefused
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    isolate_home,
    make_git_repo,
)
from tests.test_harness_routes import OWNER, mint, settled

HERE = ("127.0.0.1", 50000)
ELSEWHERE = ("100.64.0.9", 50000)
FOLDERS = "/harness/local-folders"


def client_for(application, *, client=HERE, token=OWNER):
    return TestClient(application, base_url="http://127.0.0.1:8000", client=client,
                      headers={"Authorization": f"Bearer {token}"})


@pytest.fixture
def model():
    return ScriptedModel()


@pytest.fixture
def owner(tmp_path, monkeypatch, model):
    """The admin, on the backend's machine, with no folder in config.yaml."""
    isolate_home(monkeypatch, tmp_path)
    with client_for(build_harness_app(tmp_path, model, api_token=OWNER,
                                      local_roots=())) as client:
        yield client


def folder(tmp_path, name="proj") -> Path:
    path = Path(os.path.realpath(tmp_path)) / "code" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def allow(client, path) -> dict:
    resp = client.post(FOLDERS, json={"path": str(path)})
    assert resp.status_code == 201, resp.text
    return resp.json()["folder"]


def listed(client) -> list[dict]:
    return client.get(FOLDERS).json()["folders"]


def open_session(client, path, **more):
    return client.post("/harness/sessions", json={
        "model": "m", "workspace_kind": "local", "workspace_root": str(path), **more})


# == allowing ======================================================================


def test_a_folder_allowed_in_the_app_counts_at_once(owner, tmp_path):
    proj = folder(tmp_path)
    (proj / "sub").mkdir()
    refused = open_session(owner, proj)
    assert refused.status_code == 409
    assert "allow a folder in Settings" in refused.json()["detail"]

    added = allow(owner, proj)
    assert added["path"] == str(proj)
    assert listed(owner) == [{**added, "source": "added", "problem": None}]

    assert open_session(owner, proj).status_code == 201
    assert open_session(owner, proj / "sub").status_code == 201
    # Beside it, above it, and a name that only starts the same: no.
    for other in (folder(tmp_path, "other"), proj.parent, folder(tmp_path, "proj-2")):
        resp = open_session(owner, other)
        assert resp.status_code == 409
        assert "is not under harness.local_roots or a folder allowed in Settings" \
            in resp.json()["detail"]


def test_a_path_is_stored_as_the_real_folder(owner, tmp_path):
    proj = folder(tmp_path)
    link = tmp_path / "link"
    link.symlink_to(proj)
    assert allow(owner, link)["path"] == str(proj)
    assert allow(owner, f"{proj}/../proj/")["path"] == str(proj)
    assert len(listed(owner)) == 1                  # the same folder three times
    shouted = Path(str(proj).replace("/proj", "/PROJ"))
    if shouted.exists():                            # a disk that ignores letter case
        assert allow(owner, shouted)["path"] == str(proj)
        assert len(listed(owner)) == 1


def test_a_path_under_the_home_folder_may_use_a_tilde(owner, tmp_path):
    (Path.home() / "code" / "app").mkdir(parents=True)
    added = allow(owner, "~/code/app")
    assert added["path"] == os.path.realpath(Path.home() / "code" / "app")


@pytest.mark.parametrize("make, status, words", [
    (lambda t: Path.home(), 409, "your home folder"),
    (lambda t: Path.home().parent, 409, "your home folder"),
    (lambda t: "/", 409, "filesystem root"),
    (lambda t: t / "data", 409, "Manifold's data folder"),
    (lambda t: Path(__file__).resolve().parents[1] / "app", 409, "overlaps Manifold's"),
    (lambda t: make_git_repo(folder(t, "repo"), {"a": "a"}) / ".git", 409, "git directory"),
    (lambda t: folder(t) / "missing", 409, "does not exist"),
    (lambda t: t / "file", 409, "is not a directory"),
    (lambda t: f"{folder(t)}/a\0b", 409, "cannot be resolved"),
    (lambda t: "code/proj", 422, "full path"),
    (lambda t: "~nobody-here/proj", 422, "full path"),
    (lambda t: "   ", 422, "full path"),
    (lambda t: "", 422, ""),
], ids=["home", "above home", "root", "data", "backend", "git dir", "missing", "file",
        "null byte", "relative", "unknown user", "blank", "empty"])
def test_a_folder_no_session_may_open_cannot_be_allowed(owner, tmp_path, make, status, words):
    (tmp_path / "file").write_text("x")
    resp = owner.post(FOLDERS, json={"path": str(make(tmp_path))})
    assert resp.status_code == status, resp.text
    assert words in str(resp.json()["detail"])
    assert listed(owner) == []


def test_a_null_byte_in_a_sessions_folder_is_a_refusal_not_a_crash(owner, tmp_path):
    allow(owner, folder(tmp_path))
    resp = open_session(owner, f"{folder(tmp_path)}/a\0b")
    assert resp.status_code == 409
    assert "cannot be resolved" in resp.json()["detail"]


async def test_a_name_that_is_not_utf8_is_refused(tmp_path):
    """Possible on Linux, never on a Mac's own disk: a folder name holding a
    byte that is not UTF-8 could not be answered as JSON afterwards."""
    db = Database(tmp_path / "t.db")
    folders = LocalFolders(db, configured=lambda: (), off_reason=lambda: None,
                           check=lambda path: Path("/srv/caf\udce9"))
    with pytest.raises(RootRefused) as refused:
        await folders.allow("/srv/link", principal="a")
    assert (refused.value.status, folders.roots()) == (409, [])
    refused.value.message.encode()              # and the refusal itself can be sent


async def test_two_folders_allowed_at_once_are_both_kept(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    runtime = build_harness_app(tmp_path, api_token=OWNER, local_roots=()).state.harness
    names = [f"p{n}" for n in range(8)]
    await asyncio.gather(*(runtime.allow_local_folder(str(folder(tmp_path, n)), principal="a")
                           for n in names))
    view = await runtime.local_folders_view()
    assert sorted(Path(f["path"]).name for f in view["folders"]) == names
    with pytest.raises(HarnessError) as refused:
        runtime.remove_local_folder("folder_nope", principal="a")
    assert refused.value.status == 404


def test_an_allowed_folder_survives_a_restart(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    proj = folder(tmp_path)
    with client_for(build_harness_app(tmp_path, api_token=OWNER, local_roots=())) as first:
        added = allow(first, proj)
    with client_for(build_harness_app(tmp_path, api_token=OWNER, local_roots=())) as second:
        assert [f["id"] for f in listed(second)] == [added["id"]]
        assert open_session(second, proj).status_code == 201


# == who, and from where ============================================================


def test_only_an_admin_may_read_add_or_remove(owner, tmp_path):
    added = allow(owner, folder(tmp_path))
    for role in ("viewer", "operator"):
        caller = mint(owner, f"a-{role}", role)
        assert caller.get(FOLDERS).status_code == 403
        assert caller.post(FOLDERS, json={"path": str(tmp_path)}).status_code == 403
        assert caller.call("DELETE", f"{FOLDERS}/{added['id']}").status_code == 403
    assert [f["id"] for f in listed(owner)] == [added["id"]]


def test_an_admin_elsewhere_can_remove_a_folder_but_not_add_one(owner, tmp_path):
    proj, other = folder(tmp_path), folder(tmp_path, "other")
    added = allow(owner, proj)
    remote = client_for(owner.app, client=ELSEWHERE)
    assert owner.get(FOLDERS).json()["can_add"] is True
    assert remote.get(FOLDERS).json()["can_add"] is False

    refused = remote.post(FOLDERS, json={"path": str(other)})
    assert refused.status_code == 403
    assert "from the computer Manifold runs on" in refused.json()["detail"]
    assert [f["path"] for f in listed(owner)] == [str(proj)]

    removed = remote.delete(f"{FOLDERS}/{added['id']}")
    assert removed.status_code == 200
    assert removed.json() == {"removed": added["id"], "folders": [], "off_reason": None,
                              "can_add": False}


@pytest.mark.parametrize("server, client, here", [
    (("127.0.0.1", 8000), ("127.0.0.1", 51000), True),
    (("::1", 8000), ("::1", 51000), True),
    (("127.0.0.1", 8000), ("192.168.1.20", 51000), False),   # a proxy here, a caller elsewhere
    (("192.168.1.10", 8000), ("127.0.0.1", 51000), False),
    (("100.64.0.1", 8000), ("100.64.0.9", 51000), False),
    (("127.0.0.1", 8000), None, False),
    (None, ("127.0.0.1", 51000), False),
    (("127.0.0.1", 8000), ("unknown", 0), False),            # not an address: cannot tell
    (("/tmp/manifold.sock", None), None, False),
])
def test_from_this_machine_needs_both_ends_on_loopback(server, client, here):
    assert from_this_machine({"server": server, "client": client}) is here


def test_a_caller_behind_a_proxy_on_this_machine_is_still_elsewhere(owner, tmp_path):
    """`tailscale serve` and nginx connect over loopback and name the real
    caller in X-Forwarded-For. uvicorn, started the way Manifold starts it,
    reads that header from a proxy on this machine and from no one else."""
    config = uvicorn.Config(owner.app, log_config=None)
    config.load()
    through_proxy = client_for(config.loaded_app)
    assert through_proxy.get(FOLDERS).json()["can_add"] is True     # nobody forwarded this
    for forwarded in ("100.64.0.9", "127.0.0.1, 100.64.0.9"):       # the second one lies
        headers = {"X-Forwarded-For": forwarded}
        assert through_proxy.get(FOLDERS, headers=headers).json()["can_add"] is False
        refused = through_proxy.post(FOLDERS, json={"path": str(folder(tmp_path))},
                                     headers=headers)
        assert refused.status_code == 403
    # A caller on the network cannot claim to be here with the same header.
    network = client_for(config.loaded_app, client=ELSEWHERE)
    assert network.get(FOLDERS, headers={"X-Forwarded-For": "127.0.0.1"}
                       ).json()["can_add"] is False
    assert listed(owner) == []


@pytest.mark.parametrize("build, words", [
    ({"api_token": ""}, "need an API token"),
    ({"mock": True}, "off in mock mode"),
], ids=["no token", "mock mode"])
def test_the_list_says_why_no_local_session_can_start(tmp_path, monkeypatch, build, words):
    isolate_home(monkeypatch, tmp_path)
    with client_for(build_harness_app(tmp_path, **build)) as client:
        view = client.get(FOLDERS).json()
        assert words in view["off_reason"]
        refused = client.post(FOLDERS, json={"path": str(folder(tmp_path))})
        assert (refused.status_code, words in refused.json()["detail"]) == (409, True)


# == taking it back =================================================================


def test_removing_a_folder_closes_it_to_a_session_that_was_using_it(owner, model, tmp_path):
    proj = folder(tmp_path)
    added = allow(owner, proj)
    sid = open_session(owner, proj).json()["id"]
    assert owner.delete(f"{FOLDERS}/{added['id']}").json()["folders"] == []
    refused = owner.post(f"/harness/sessions/{sid}/messages", json={"content": "go"})
    assert refused.status_code == 409
    assert "cannot continue" in refused.json()["detail"]
    assert model.payloads == []
    assert open_session(owner, proj).status_code == 409
    # Allowed again, the same session goes on.
    model.push(Reply(content="hello"))
    allow(owner, proj)
    assert owner.post(f"/harness/sessions/{sid}/messages",
                      json={"content": "go"}).status_code == 202
    assert settled(owner, sid)["status"] == "completed"


def test_removing_a_folder_stops_a_running_session_before_its_next_call(
        owner, model, tmp_path):
    proj = make_git_repo(folder(tmp_path), {"a.txt": "a\n"})
    added = allow(owner, proj)

    def removed_meanwhile(_payload):
        owner.app.state.harness.remove_local_folder(added["id"], principal="someone")
        return Reply(tool_calls=[call("write_file", {"path": "late.txt", "content": "x"})])

    model.push(Reply(tool_calls=[call("write_file", {"path": "early.txt", "content": "x"})]),
               removed_meanwhile, Reply(content="should never be asked"))
    sid = open_session(owner, proj, message="go").json()["id"]
    view = settled(owner, sid, statuses=("paused",))
    assert view["status_reason"] == "access_revoked"
    assert (proj / "early.txt").exists() and not (proj / "late.txt").exists()
    assert len(model.payloads) == 2


def test_a_folder_swapped_for_a_symlink_stops_counting(owner, tmp_path):
    proj, private = folder(tmp_path), folder(tmp_path, "private")
    allow(owner, proj)
    proj.rename(proj.with_name("proj-moved"))
    proj.symlink_to(private)
    assert open_session(owner, proj).status_code == 409
    assert open_session(owner, private).status_code == 409
    (entry,) = listed(owner)
    assert f"now leads to {private}" in entry["problem"]
    # Put back, it counts again.
    proj.unlink()
    proj.with_name("proj-moved").rename(proj)
    assert open_session(owner, proj).status_code == 201
    assert listed(owner)[0]["problem"] is None


def test_a_folder_that_is_gone_is_listed_with_the_reason(owner, tmp_path):
    proj = folder(tmp_path)
    allow(owner, proj)
    proj.rmdir()
    assert listed(owner)[0]["problem"] == "Manifold finds no folder here now."


# == config.yaml's folders ===========================================================


def test_config_folders_are_listed_and_removed_only_in_config(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    proj, link = folder(tmp_path), tmp_path / "link"
    link.symlink_to(proj)               # config.yaml may name a symlink: a person wrote it
    with client_for(build_harness_app(tmp_path, api_token=OWNER, local_roots=(
            str(link), str(tmp_path / "gone")))) as client:
        assert listed(client) == [
            {"id": None, "path": str(proj), "source": "config", "added_by": None,
             "added_at": None, "problem": None},
            {"id": None, "path": str(proj.parents[1] / "gone"), "source": "config",
             "added_by": None, "added_at": None,
             "problem": "Manifold finds no folder here now."}]
        for guess in ("None", "null", "config"):
            missing = client.delete(f"{FOLDERS}/{guess}")
            assert missing.status_code == 404
            assert "config.yaml" in missing.json()["detail"]
        # Both lists count together.
        other = folder(tmp_path, "other")
        allow(client, other)
        assert open_session(client, proj).status_code == 201
        assert open_session(client, other).status_code == 201


# == what a viewer can read ==========================================================


def test_no_path_reaches_what_a_viewer_can_read(owner, tmp_path):
    secret_name = "client-acme-merger"
    added = allow(owner, folder(tmp_path, secret_name))
    owner.delete(f"{FOLDERS}/{added['id']}")
    allow(owner, folder(tmp_path, secret_name))
    viewer = mint(owner, "watcher", "viewer")
    rows = viewer.get("/audit", params={"limit": 500}).json()["entries"]
    ours = [r for r in rows if r["action"].startswith("harness_local_folder")]
    assert [r["action"] for r in ours] == ["harness_local_folder_allowed",
                                           "harness_local_folder_removed",
                                           "harness_local_folder_allowed"]
    assert json.loads(ours[-1]["detail"]) == {"folder_id": added["id"]}
    for url in ("/audit?limit=500", "/preferences", "/notifications", "/worklog"):
        resp = viewer.get(url)
        assert secret_name not in resp.text, url
    assert viewer.get("/preferences").status_code == 200
