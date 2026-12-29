"""The home folder is deleted with an instance, and that is said before
(Phase 151).

23 of the owner's 25 start-up scripts work in the home folder, and Manifold
saves /workspace/ephemeral. Agents ended 55 of about 60 instances, each with
one call whose answer never mentioned the rest.
"""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from app import data_safety, mcp_server
from app.agent import Autopilot
from app.harness.tools import manifold_ops
from app.orchestrator import HomeFilesAtRisk
from tests.conftest import cannot_rescue
from tests.test_clusters_multinode import (bring_up, held_cluster, make_orch,
                                           rescue_with)
from tests.test_safety_hook import launch_and_wait, wait_connected

RESULTS = {"~/results/model.pth": 4_100_000_000, "~/results/scores.json": 2_000}


# -- the command, run for real --------------------------------------------------


def look(home, **environment) -> tuple[dict, int]:
    done = subprocess.run(["bash", "-c", data_safety.look_in_home_command()],
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "HOME": str(home), **environment})
    assert done.returncode == 0, done.stderr
    found, unread = data_safety.what_was_found(done.stdout)
    return {key: found[key] for key in ("count", "size_bytes", "files")}, unread


def put(path, size=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


def test_results_are_found_and_the_rest_is_left_out(tmp_path):
    put(tmp_path / "scores.json", 5)
    put(tmp_path / "it's a \"run\"" / "größe $HOME.pth", 70)
    put(tmp_path / "run" / "a.csv", 6)
    for not_work in (
            ".cache/huggingface/model.safetensors", ".local/share/x.json", ".settings.json",
            "app/node_modules/left/package.json", "tools/lib/site-packages/numpy/a.npy",
            "conda/pkgs/x.json", "conda/conda-meta/history", "venv/pyvenv.cfg",
            "venv/share/kernel.json", "notes.txt", "train.py", "run/train.log"):
        put(tmp_path / not_work)
    (tmp_path / "volume").symlink_to(tmp_path / "run")      # another place's folder
    (tmp_path / "link.json").symlink_to(tmp_path / "scores.json")
    (tmp_path / "folder.pt").mkdir()
    found, unread = look(tmp_path)
    assert [(f["path"], f["size_bytes"]) for f in found["files"]] == [
        ("~/it's a \"run\"/größe $HOME.pth", 70), ("~/run/a.csv", 6), ("~/scores.json", 5)]
    assert (found["count"], found["size_bytes"], unread) == (3, 81, [])


def test_a_disk_mounted_below_it_is_not_the_home_folder(tmp_path):
    """Lambda's persistent filesystem can sit there, and it survives."""
    put(tmp_path / "home" / "manifold-data" / "kept.pt")
    put(tmp_path / "home" / "lost.pt")
    script = data_safety._LOOK.replace(
        "home, root =", "os.path.ismount = lambda p: p.endswith('/manifold-data')\nhome, root =", 1)
    done = subprocess.run(["python3", "-c", script, "~", "20", "5", "*.pt"], capture_output=True,
                          text=True, timeout=60, env={**os.environ, "HOME": str(tmp_path / "home")})
    assert [f["path"] for f in json.loads(done.stdout)["files"]] == ["~/lost.pt"]


def test_the_biggest_are_named_and_all_are_counted(tmp_path):
    for number in range(30):
        put(tmp_path / f"{number:02}.png", number + 1)
    found, _ = look(tmp_path)
    assert found["count"] == 30 and found["size_bytes"] == sum(range(1, 31))
    assert len(found["files"]) == data_safety.HOME_FILES_NAMED
    assert found["files"][0]["path"] == "~/29.png"


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_folder_it_may_not_read_is_counted(tmp_path):
    shut = tmp_path / "shut"
    shut.mkdir()
    shut.chmod(0)
    try:
        assert look(tmp_path) == ({"count": 0, "size_bytes": 0, "files": []}, ["~/shut/"])
    finally:
        shut.chmod(0o700)


def test_what_counts_on_the_scratch_disk_counts_here_too():
    assert set(data_safety.VALUABLE_PATTERNS) < set(data_safety.HOME_PATTERNS)


@pytest.mark.parametrize("size, text", [(0, "0 bytes"), (1023, "1023 bytes"), (2_000, "2.0 KB"),
                                        (4_100_000_000, "3.8 GB"), (2 ** 52, "4096.0 TB")])
def test_a_size_is_readable(size, text):
    said = data_safety.describe_home({"count": 2, "size_bytes": size})
    assert said == f"2 file(s), {text}, in the home folder"


# -- one instance ------------------------------------------------------------------


@pytest.fixture
def box(client, mock_client, os_pings):
    """A connected instance with results in its home folder."""
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    orchestrator = client.app.state.orchestrator
    conn = orchestrator.connections[iid]
    home = conn.ssh_connection().home_files
    home.update(RESULTS)
    os_pings.clear()
    return SimpleNamespace(
        id=iid, conn=conn, home=home, orchestrator=orchestrator,
        end=lambda **params: client.delete(f"/instances/{iid}", params=params),
        status=lambda: mock_client.instances[iid].status,
        rows=lambda action: [r["detail"] for r in client.get("/audit").json()["entries"]
                             if r["action"] == action])


def test_a_request_is_asked_first_and_nothing_was_done(box, os_pings):
    answer = box.end()
    assert answer.status_code == 409 and box.status() == "active"
    body = answer.json()
    assert body["blocked"] is True and body["instance_id"] == box.id
    assert body["home_files"]["count"] == 2
    assert [f["path"] for f in body["unpersisted_files"]] == list(RESULTS)
    assert "2 file(s), 3.8 GB, in the home folder" in body["detail"]
    assert "/workspace/ephemeral" in body["detail"] and "lose_home_files=true" in body["detail"]
    assert not box.rows("data_rescue") and not box.rows("sync_ephemeral")
    assert "not terminated, 2 file(s)" in box.rows("terminate_home_files")[0]
    assert os_pings == []


def test_yes_ends_it_and_the_scratch_disk_is_still_saved(box, mock_sidecar, os_pings):
    mock_sidecar.unpersisted = [{"path": "out/a.pt", "size_bytes": 7, "modified": "x"}]
    answer = box.end(lose_home_files="true").json()
    assert box.status() == "terminated"
    assert answer["home_files"]["count"] == 2
    assert answer["rescue"]["files_found"] == 1 and answer["rescue"]["synced_to"]
    assert "~/results/model.pth, ~/results/scores.json" in box.rows("terminate_home_lost")[0]
    assert not [title for title, _ in os_pings if "home folder" in title]


def test_yes_is_no_yes_to_losing_the_scratch_disk(client, box, mock_sidecar):
    mock_sidecar.unpersisted = [{"path": "out/a.pt", "size_bytes": 7, "modified": "x"}]
    cannot_rescue(client)
    answer = box.end(lose_home_files="true")
    assert answer.status_code == 409 and box.status() == "active"
    assert "home_files" not in answer.json()
    assert [f["path"] for f in answer.json()["unpersisted_files"]] == ["out/a.pt"]


def test_an_empty_home_folder_asks_nothing(box):
    box.home.clear()
    answer = box.end()
    assert answer.status_code == 200 and box.status() == "terminated"
    assert answer.json()["home_files"] == {
        "count": 0, "size_bytes": 0, "files": [], "check_error": "",
        "others": {"count": 0, "size_bytes": 0, "newest": []}}
    assert not box.rows("terminate_home_lost") and not box.rows("terminate_unchecked")


def test_force_does_not_look(box):
    commands = box.conn.ssh_connection().commands
    answer = box.end(force="true")
    assert answer.status_code == 200 and answer.json()["home_files"] is None
    assert data_safety.look_in_home_command() not in commands


def test_a_look_that_fails_stops_nothing_and_is_said(box, monkeypatch):
    run = box.conn.run

    async def answer(command, **options):
        if command == data_safety.look_in_home_command():
            return 127, "", "python3: not found"
        return await run(command, **options)

    monkeypatch.setattr(box.conn, "run", answer)
    home = box.end().json()["home_files"]
    assert home["count"] is None and home["check_error"] == "python3: not found"
    assert box.status() == "terminated"
    assert "could NOT look in the home folder" in box.rows("terminate_unchecked")[0]


def test_what_is_known_is_said_when_the_scratch_disk_is_not(box, monkeypatch):
    async def nobody(instance_id):
        return None, None, "no answer"

    monkeypatch.setattr(box.orchestrator, "_look_for_files", nobody)
    assert box.end(lose_home_files="true").status_code == 200
    assert "~/results/model.pth" in box.rows("terminate_home_lost")[0]
    [row] = box.rows("terminate_unchecked")
    assert "could NOT look for unsaved files: no answer" in row


def test_nobody_to_ask_ends_it_and_rings(client, box, os_pings):
    """The idle sweep: an instance nobody uses must not bill for ever."""
    client.portal.call(lambda: box.orchestrator.terminate(box.id, reason="idle"))
    assert box.status() == "terminated"
    [(title, body)] = [ping for ping in os_pings if "home folder" in ping[0]]
    assert "were deleted" in title and "~/results/model.pth" in body


# Logs, scripts and notes: nobody is asked about them alone, and nobody finds
# "0 files" where some were (Phase 194).
SCRIPTS = {"~/train.py": 900, "~/notes.md": 124}


def test_scripts_alone_ask_nothing_and_are_said(box):
    box.home.clear()
    box.home.update(SCRIPTS)
    answer = box.end()
    assert answer.status_code == 200 and box.status() == "terminated"
    home = answer.json()["home_files"]
    assert home["count"] == 0
    assert home["others"] == {"count": 2, "size_bytes": 1024, "newest": list(SCRIPTS)}
    [row] = box.rows("terminate_home_lost")
    assert row.endswith(": 2 other file(s) (logs, scripts and the like), 1.0 KB (the "
                        "newest: ~/train.py, ~/notes.md), in the home folder, went with it")


def test_the_question_names_them_too(box):
    box.home.update(SCRIPTS)
    answer = box.end()
    assert answer.status_code == 409 and box.status() == "active"
    assert "2 file(s), 3.8 GB, and 2 other file(s)" in answer.json()["detail"]
    assert answer.json()["home_files"]["others"]["newest"] == list(SCRIPTS)


def test_the_bell_names_scripts_when_nobody_was_there(client, box, os_pings):
    box.home.clear()
    box.home.update(SCRIPTS)
    client.portal.call(lambda: box.orchestrator.terminate(box.id, reason="idle"))
    [(_, body)] = [ping for ping in os_pings if "home folder" in ping[0]]
    assert "~/train.py" in body


def test_a_home_folder_nobody_could_look_into_has_no_number(box, monkeypatch):
    monkeypatch.setattr(box.orchestrator, "_ask_over_ssh", lambda *_: _nothing())
    assert box.end().json()["home_files"]["others"] is None


async def _nothing():
    return None, "no answer"


# -- a cluster is asked about once, before anything on it is touched -----------------


async def cluster_with_results(tmp_path):
    orch, db, client = make_orch(tmp_path)
    cluster = await held_cluster(orch, 2)
    ids = await bring_up(orch, client, cluster)
    orch.rescue = rescue_with({})
    for rank, iid in ids.items():
        async def run(command, rank=rank, **options):
            assert command == data_safety.look_in_home_command()
            files = [{"path": "~/a.pt", "size_bytes": rank + 1, "modified": "x"}]
            return 0, json.dumps({"count": 1, "size_bytes": rank + 1, "files": files,
                                  "others": {"count": 0, "size_bytes": 0}, "unread": []}), ""
        orch.connections[iid].run = run
    return orch, db, client, cluster["id"], ids


async def test_a_cluster_is_whole_after_the_question(tmp_path):
    orch, db, client, cid, ids = await cluster_with_results(tmp_path)
    stopped = []

    async def stop_mesh(cluster_id):
        stopped.append(cluster_id)

    orch._stop_mesh = stop_mesh
    with pytest.raises(HomeFilesAtRisk) as asked:
        await orch.terminate_cluster(cid, lose_home_files=False)
    assert [f["path"] for f in asked.value.files] == ["n1:~/a.pt", "n0:~/a.pt"]
    assert asked.value.home["count"] == 2 and asked.value.kind == "Cluster"
    assert stopped == [] and not db.get_cluster(cid)["teardown_requested_at"]
    assert all(client.instances[iid].status == "active" for iid in ids.values())

    done = await orch.terminate_cluster(cid, lose_home_files=True)
    assert done["terminated"] is True and stopped == [cid]
    assert [r["home_files"]["count"] for r in done["reports"]] == [1, 1]


async def test_a_cluster_is_not_asked_about_again_half_way(tmp_path):
    """A file that appears after the question. Its node would be left behind,
    in a cluster whose mesh is gone."""
    orch, _, _, cid, _ = await cluster_with_results(tmp_path)
    look, nothing = orch._look_in_home, {"count": 0, "size_bytes": 0, "files": [],
                                         "check_error": ""}
    seen = set()

    async def nothing_at_first(instance_id):
        if instance_id in seen:
            return await look(instance_id)
        seen.add(instance_id)
        return nothing

    orch._look_in_home = nothing_at_first
    done = await orch.terminate_cluster(cid, lose_home_files=False)
    assert done["terminated"] is True
    assert [r["home_files"]["count"] for r in done["reports"]] == [1, 1]


async def test_the_idle_sweep_ends_a_cluster_without_asking(tmp_path):
    orch, _, _, cid, _ = await cluster_with_results(tmp_path)
    assert (await orch.terminate_cluster(cid))["terminated"] is True


def test_the_clusters_answer_names_the_cluster(client, monkeypatch):
    async def ask(cluster_id, **options):
        assert options["lose_home_files"] is False
        raise HomeFilesAtRisk(cluster_id, {"count": 1, "size_bytes": 1, "files": []},
                              kind="Cluster")

    monkeypatch.setattr(client.app.state.orchestrator, "terminate_cluster", ask)
    answer = client.post("/clusters/c1/terminate")
    assert answer.status_code == 409 and answer.json()["cluster_id"] == "c1"
    assert "instance_id" not in answer.json() and answer.json()["home_files"]["count"] == 1


# -- agents ----------------------------------------------------------------------------


@pytest.mark.parametrize("tool, path", [("terminate_instance", "/instances/i1"),
                                        ("terminate_cluster", "/clusters/i1/terminate")])
async def test_the_bridge_passes_the_answer_on(monkeypatch, tool, path):
    asked = []

    async def call(name, method, to, **options):
        asked.append((to, options["params"], options["args"]["lose_home_files"]))
        return {}

    monkeypatch.setattr(mcp_server, "_call", call)
    await getattr(mcp_server, tool)("i1")
    await getattr(mcp_server, tool)("i1", lose_home_files=True)
    assert asked == [(path, {"force": "false"}, False),
                     (path, {"force": "false", "lose_home_files": "true"}, True)]


async def test_an_agent_reads_which_files_and_how_many_more(monkeypatch):
    import httpx
    files = [{"path": f"~/{n}.png", "size_bytes": 1} for n in range(20)]

    def backend(request):
        if request.method != "DELETE":
            return httpx.Response(200, json={})
        return httpx.Response(409, json={
            "detail": "nothing was terminated", "blocked": True, "instance_id": "i1",
            "unpersisted_files": files, "rescue": {}, "home_files": {"count": 31}})

    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        transport=httpx.MockTransport(backend), base_url="http://test"))
    answer = await mcp_server.terminate_instance("i1")
    assert answer["blocked"] is True and answer["error"] == "nothing was terminated"
    assert len(answer["unpersisted_files"]) == 20
    assert answer["unpersisted_files_left_out"] == 11


async def test_autopilot_is_asked_too():
    asked = []

    async def terminate(instance_id, **options):
        asked.append(options)
        return {}

    pilot = SimpleNamespace(orchestrator=SimpleNamespace(terminate=terminate))
    act = Autopilot._act_terminate_instance
    await act(pilot, {"instance_id": "i"})
    await act(pilot, {"instance_id": "i", "lose_home_files": True})
    await act(pilot, {"instance_id": "i", "force": "false", "lose_home_files": "false"})
    await act(pilot, {"instance_id": "i", "force": True})
    # "api" is who asks where nobody has a token (Phase 253: it was not said).
    assert [options.pop("caller") for options in asked] == ["api"] * 4
    assert [options.pop("save_here") for options in asked] == [False] * 4
    assert asked == [{"force": False, "lose_home_files": False},
                     {"force": False, "lose_home_files": True},
                     {"force": False, "lose_home_files": False},
                     {"force": True, "lose_home_files": False}]


async def test_the_harness_passes_the_answer_on_and_words_the_question():
    asked = []

    async def terminate(instance_id, **options):
        asked.append(options["lose_home_files"])
        return {}

    ctx = SimpleNamespace(services=SimpleNamespace(
        orchestrator=SimpleNamespace(terminate=terminate)))
    await manifold_ops._terminate_instance(ctx, {"instance_id": "i"}, "me")
    await manifold_ops._terminate_instance(
        ctx, {"instance_id": "i", "lose_home_files": True}, "me")
    assert asked == [False, True]
    assert manifold_ops.check_args({"op": "terminate_instance", "args": {
        "instance_id": "i", "lose_home_files": True}}) == []
    said = manifold_ops._guard_message(HomeFilesAtRisk("i", {
        "count": 1, "size_bytes": 7, "files": [{"path": "~/a.pt", "size_bytes": 7}]}))
    assert "could not be saved" not in said and said.endswith("The biggest: ~/a.pt")


async def test_every_agent_can_have_the_files_copied_here(monkeypatch):
    """The way out for an instance without a filesystem (Phase 438)."""
    asked = []

    async def terminate(instance_id, **options):
        asked.append(options["save_here"])
        return {}

    async def call(name, method, to, **options):
        asked.append(options["params"])
        return {}

    orchestrator = SimpleNamespace(terminate=terminate)
    args = {"instance_id": "i", "save_here": True}
    await Autopilot._act_terminate_instance(SimpleNamespace(orchestrator=orchestrator), args)
    ctx = SimpleNamespace(services=SimpleNamespace(orchestrator=orchestrator))
    await manifold_ops._terminate_instance(ctx, args, "me")
    monkeypatch.setattr(mcp_server, "_call", call)
    await mcp_server.terminate_instance("i", save_here=True)
    assert asked == [True, True, {"force": "false", "save_here": "true"}]
    assert manifold_ops.check_args({"op": "terminate_instance", "args": args}) == []


def test_the_route_takes_it_too(client, monkeypatch):
    asked = []

    async def terminate(instance_id, **options):
        asked.append(options["save_here"])
        return {}

    monkeypatch.setattr(client.app.state.orchestrator, "terminate", terminate)
    client.delete("/instances/i")
    client.delete("/instances/i", params={"save_here": "true"})
    assert asked == [False, True]
