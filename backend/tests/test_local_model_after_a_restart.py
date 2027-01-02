"""A model on this computer after Manifold was closed or crashed (Phase 583).

Shown with a real backend first: after a crash its server lived on with its
memory, on no page, and starting the model again loaded it a second time. And
each start gave the model another name, so an agent session that used it could
never go on, not even after an ordinary quit."""

import asyncio
import os
import subprocess
import sys

import pytest

from app.db import Database
from app.gateway_router import RouteError, resolve
from app.local_runners import (Download, LocalRunnerError, LocalRunnerManager, model_in, named_now,
                               stable_id, started_at)

SLEEPS = [sys.executable, "-c", "import time; time.sleep(60)"]
no_ps = pytest.mark.skipif(sys.platform == "win32", reason="there is no ps on Windows")


@pytest.fixture
def db(tmp_path):
    database = Database(str(tmp_path / "m.db"))
    yield database
    database.close()


def manager(tmp_path, db, argv=SLEEPS) -> LocalRunnerManager:
    async def spawn(_argv):
        return await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    (tmp_path / "m.gguf").write_bytes(b"x")
    return LocalRunnerManager(library_dir_fn=lambda: tmp_path, apple_silicon=True,
                              which=lambda name: f"/bin/{name}", spawn_fn=spawn, db=db)


def brief(runners: LocalRunnerManager) -> list[tuple]:
    return [(r["model"], r["status"]) for r in runners.list_runners()]


async def test_a_model_has_the_same_name_after_each_start(tmp_path, db):
    first = manager(tmp_path, db)
    one = await first.start_runner(engine="llamacpp", model="m.gguf", ctx_size=8192)
    two = await first.start_runner(engine="llamacpp", model="m.gguf")
    other = await first.start_runner(engine="mlx", model="org/m")
    assert len({one["brain_ref"], two["brain_ref"], other["brain_ref"]}) == 3
    assert two["id"] == one["id"] + "-2"
    await first.stop_all()

    later = manager(tmp_path, db)
    later.recall()
    assert brief(later) == [("m.gguf", "stopped"), ("m.gguf", "stopped"), ("org/m", "stopped")]
    assert later.list_runners()[0]["context_length"] == 8192
    assert later.running_endpoints() == []
    again = await later.start_runner(engine="llamacpp", model="m.gguf")
    assert again["brain_ref"] == one["brain_ref"]
    assert brief(later) == [("org/m", "stopped"), ("m.gguf", "running")]
    await later.stop_all()


async def test_what_somebody_stopped_or_removed_is_not_listed_again(tmp_path, db):
    first = manager(tmp_path, db)
    one = await first.start_runner(engine="llamacpp", model="m.gguf")
    await first.start_runner(engine="mlx", model="org/m")
    await first.stop_runner(one["id"])
    assert brief(first) == [("m.gguf", "stopped"), ("org/m", "running")]
    await first.stop_all()

    later = manager(tmp_path, db)
    later.recall()
    [kept] = later.list_runners()
    assert kept["model"] == "org/m"
    later.remove(kept["id"])
    assert later.list_runners() == db.list_local_runners() == []
    with pytest.raises(LocalRunnerError):
        later.remove(kept["id"])
    running = await later.start_runner(engine="mlx", model="org/m")
    with pytest.raises(LocalRunnerError, match="is running. Stop it first."):
        later.remove(running["id"])
    await later.stop_all()


@pytest.mark.parametrize("program, listed", [
    ("raise SystemExit(1)", False),
    pytest.param("import os, signal; os.kill(os.getpid(), signal.SIGTERM)", True,
                 marks=no_ps),
])
async def test_one_that_only_fails_is_not_offered_after_a_restart(tmp_path, db, program,
                                                                  listed):
    """One that a signal ended is: the computer was shut down, or out of memory."""
    runners = manager(tmp_path, db, [sys.executable, "-c",
                                     f"import time; time.sleep(0.5); {program}"])
    await runners.start_runner(engine="llamacpp", model="m.gguf")
    assert len(db.list_local_runners()) == 1
    for _ in range(500):
        if runners.list_runners()[0]["status"] == "failed":
            break
        await asyncio.sleep(0.02)
    assert brief(runners) == [("m.gguf", "failed")]
    assert len(db.list_local_runners()) == listed


async def test_one_that_fails_at_once_leaves_nothing(tmp_path, db):
    runners = manager(tmp_path, db, [sys.executable, "-c", "raise SystemExit(1)"])
    await runners.start_runner(engine="llamacpp", model="m.gguf")
    for _ in range(500):
        if runners.list_runners()[0]["status"] == "failed":
            break
        await asyncio.sleep(0.02)
    await asyncio.sleep(0.2)
    assert db.list_local_runners() == []


async def crash(runners: LocalRunnerManager) -> None:
    """The backend is gone, and its servers are not."""
    for runner in runners._runners.values():
        runner._reader_task.cancel()


@no_ps
async def test_after_a_crash_the_server_is_ended_before_the_model_starts_again(tmp_path, db):
    first = manager(tmp_path, db)
    old = await first.start_runner(engine="llamacpp", model="m.gguf")
    await crash(first)
    process = first._runners[old["id"]].proc
    assert process.returncode is None

    later = manager(tmp_path, db)
    later.recall()
    new = await later.start_runner(engine="llamacpp", model="m.gguf")
    assert await asyncio.wait_for(process.wait(), 5) == -15
    assert new["port"] == old["port"] and new["pid"] != old["pid"]
    await later.stop_all()
    assert [row["pid"] for row in db.list_local_runners()] == [None]


@no_ps
async def test_one_that_does_not_listen_is_killed(tmp_path, db, monkeypatch):
    monkeypatch.setattr("app.local_runners.STOP_GRACE_SECONDS", 0.5)
    first = manager(tmp_path, db, [sys.executable, "-c", "import signal, time; "
                                   "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                                   "print('deaf', flush=True); time.sleep(60)"])
    old = await first.start_runner(engine="llamacpp", model="m.gguf")
    while "deaf" not in first.list_runners()[0]["log_tail"]:
        await asyncio.sleep(0.02)
    await crash(first)
    later = manager(tmp_path, db)
    later.recall()
    assert await asyncio.wait_for(first._runners[old["id"]].proc.wait(), 10) == -9
    await asyncio.wait({later._ending})


@no_ps
async def test_a_process_that_only_has_the_same_number_is_left_alone(tmp_path, db):
    """Numbers are given to others after a while, and this one is a stranger's."""
    first = manager(tmp_path, db)
    one = await first.start_runner(engine="llamacpp", model="m.gguf")
    await first.stop_all()
    stranger = subprocess.Popen(SLEEPS)
    try:
        for began in ("Mon Dec 28 10:00:00 2026", None):
            db.local_runner_process(one["id"], stranger.pid, began)
            later = manager(tmp_path, db)
            later.recall()
            await asyncio.wait({later._ending})
            assert stranger.poll() is None
            assert db.list_local_runners()[0]["pid"] is None
    finally:
        stranger.kill()
        stranger.wait()


@no_ps
async def test_only_our_own_child_is_written_down(tmp_path, db):
    assert started_at(os.getpid())[0] == os.getppid()
    assert started_at(2 ** 22 + 1) is None

    class Fake:
        pid, returncode, stdout = os.getppid(), None, None      # there, and not our child

        async def wait(self):
            await asyncio.sleep(60)

    async def spawn(_argv):
        return Fake()
    runners = manager(tmp_path, db)
    runners._spawn = spawn
    await runners.start_runner(engine="llamacpp", model="m.gguf")
    [row] = db.list_local_runners()
    assert row["pid"] is None and row["process_began"] is None
    await crash(runners)


def test_a_name_from_before_leads_to_the_one_it_has_now():
    now = f"local:llamacpp-{stable_id('llamacpp', 'org/m:Q4')}/org/m:Q4"
    old = "local:llamacpp-lr_0a1b2c3d/org/m:Q4"
    assert named_now(old) == named_now(now) == now and model_in(old) == "org/m:Q4"
    for other in ("local:ollama/qwen3:8b", "org/m", "local:mlx-lr_x/org/m"):
        assert named_now(other) == other and model_in(other) is None

    config = {"aliases": {"mine": {"targets": [old]}}}
    for asked in (old, now, "mine"):
        assert [r.brain_ref for r in resolve(asked, [], config, local_refs=[now])] == [now]
    # What answers under the name that was asked for is not exchanged.
    assert resolve(old, [], {}, local_refs=[now, old])[0].brain_ref == old
    with pytest.raises(RouteError, match="org/m:Q4 is not running on this computer now"):
        resolve(old, [], {}, local_refs=["local:ollama/x"])


def test_the_routes(client, tmp_path):
    app = client.app
    runners, library = app.state.local_runners, tmp_path / "library"
    library.mkdir()
    (library / "m.gguf").write_bytes(b"x")
    app.state.model_library = library
    runners._which = lambda name: f"/bin/{name}"

    async def spawn(_argv):
        return await asyncio.create_subprocess_exec(
            *SLEEPS, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    runners._spawn = spawn
    answers = []

    async def listed(_url):
        return answers or None
    app.state.brains._http_get = listed

    body = {"engine": "llamacpp", "model": "m.gguf", "ctx_size": 8192}
    runner = client.post("/local-runners/start", json=body).json()["runner"]
    ask = {"model": runner["brain_ref"], "messages": [{"role": "user", "content": "hi"}]}
    loading = client.post("/v1/chat/completions", json=ask)
    assert loading.status_code == 503 and loading.headers["retry-after"] == "5"
    assert "m.gguf is still loading on this computer" in loading.text
    # One that its program brings from Hugging Face says how far it is.
    runners._runners[runner["id"]].download = Download(
        tmp_path / "hub", "org/m", {"m.gguf"}, 6 * 2 ** 30)
    part = tmp_path / "hub" / "models--org--m" / "blobs" / "ab.downloadInProgress"
    part.parent.mkdir(parents=True)
    with open(part, "wb") as handle:
        handle.truncate(3 * 2 ** 29)
    coming = client.post("/v1/chat/completions", json=ask)
    assert coming.status_code == 503 and "1.5 GB of 6.0 GB so far" in coming.text
    runners._runners[runner["id"]].download = None
    assert client.put("/gateway/aliases", json={"aliases": {
        "mine": {"targets": [runner["brain_ref"]]}}}).status_code == 200
    by_alias = client.post("/v1/chat/completions", json={**ask, "model": "mine"})
    assert by_alias.status_code == 503 and "is still loading" in by_alias.text

    answers.append("m.gguf")
    # A session learns the window that the model has this time.
    plan = client.portal.call(app.state.gateway.plan, runner["brain_ref"])
    said = client.portal.call(plan.attempts[0].client.loaded_window, "m.gguf")
    assert said.tokens == 8192 and said.raise_it.startswith("Manifold started it")

    there = f"/local-runners/{runner['id']}"
    assert client.delete(there).status_code == 409
    assert client.post(f"{there}/stop").json()["runner"]["status"] == "stopped"
    gone = client.post("/v1/chat/completions", json=ask)
    assert gone.status_code == 404 and "Start it in Manifold, under Models." in gone.text
    assert client.delete(there).json() == {"removed": runner["id"]}
    assert client.get("/local-runners").json()["runners"] == []
    assert client.delete(there).status_code == 404
