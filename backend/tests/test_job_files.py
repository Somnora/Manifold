"""The files that a job brings along (Phase 491). Most of it over a real SSH
connection (tests/ssh_box.py)."""

import io
import os
import tarfile
import time

import httpx
import pytest

from app.job_files import JobFiles, NotComplete, WAITS_SECONDS, earlier_name, place
from tests.ssh_box import VOLUME
from tests.test_needs_files import BUNDLED
from tests.test_terminal import launch_connected
from tests.test_uploads import (  # noqa: F401 - fixtures
    MIB, audit, backend, box, pieces, sha256, until)


# -- keeping them ----------------------------------------------------------------


async def test_a_file_is_kept_until_its_job_is_over(tmp_path):
    kept = JobFiles.beside(str(tmp_path / "manifold.db"))
    assert not kept.any()
    data = os.urandom(3 * MIB + 5)
    file = await kept.keep(pieces(data), len(data))
    assert file == {"id": file["id"], "bytes": len(data), "sha256": sha256(data)}
    assert kept.facts(file["id"]) == file
    assert kept.find(file["id"]).read_bytes() == data
    assert kept.find(file["id"]).stat().st_mode & 0o777 == 0o600
    assert kept.folder.stat().st_mode & 0o777 == 0o700

    kept.clear_away(needed=[], over=[])                 # no job took it yet
    kept.clear_away(needed=[file["id"]], over=[file["id"]])     # two jobs, one is over
    assert kept.any()
    kept.clear_away(needed=[], over=[file["id"]])
    assert not kept.any() and kept.facts(file["id"]) is None


async def test_what_no_job_took_goes_after_a_day(tmp_path):
    kept = JobFiles(tmp_path)
    file = kept.find((await kept.keep(pieces(b"x"), 1))["id"])
    (tmp_path / "notes.txt").write_text("somebody else's")
    long_ago = time.time() - WAITS_SECONDS - 1
    for one in tmp_path.iterdir():
        os.utime(one, (long_ago, long_ago))
    kept.clear_away(needed=[file.name], over=[])
    assert file.exists()
    kept.clear_away(needed=[], over=[])
    assert [one.name for one in tmp_path.iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("sent, said", [(b"abc", "3 of its 4 bytes"),
                                        (b"abcde", "more than 4 of its 4 bytes")])
async def test_half_a_file_is_not_kept(tmp_path, sent, said):
    kept = JobFiles(tmp_path)
    with pytest.raises(NotComplete, match=said):
        await kept.keep(pieces(sent), 4)
    assert not kept.any()


async def test_a_full_disk_is_said_before_anything_comes(tmp_path, monkeypatch):
    monkeypatch.setattr("app.disk.KEEP_FREE_BYTES", 1 << 60)
    with pytest.raises(OSError):
        await JobFiles(tmp_path).keep(pieces(b"abcd"), 4)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["", "x", "../manifold.db", "0" * 16 + "-" + "g" * 64])
def test_only_a_kept_file_can_be_named(tmp_path, name):
    (tmp_path / "manifold.db").touch()
    (tmp_path / "files").mkdir()
    (tmp_path / "files" / "x").touch()
    assert JobFiles(tmp_path / "files").find(name) is None


@pytest.mark.parametrize("path", ["/etc/passwd", "../x", "a/../../x", "", "a\nb"])
def test_a_place_below_the_root_of_the_filesystem(path):
    with pytest.raises(ValueError):
        place(path)


def test_the_name_of_the_one_before():
    assert place("datasets//./a.jsonl") == "datasets/a.jsonl"
    assert earlier_name("/x/a.tar.gz").startswith("/x/a.tar-before-20")
    assert earlier_name("/x/a.b/run").startswith("/x/a.b/run-before-20")


# -- what a job can bring --------------------------------------------------------


def test_a_field_says_what_it_names():
    named = {(name, p["name"]): p["names_file"] for name, template in BUNDLED.items()
             for p in template.to_api()["parameters"] if "names_file" in p}
    assert named == {
        ("axolotl-finetune", "config_path"): {"below": "configs/", "folder": False},
        ("gguf-quantize", "model_dir"): {"below": "models/", "folder": True},
        ("lerobot-act", "dataset"): {"below": "datasets/", "folder": True},
        ("llm-eval", "env_file"): {"below": "", "folder": False},
        ("llm-eval", "eval_name"): {"below": "synthesized/", "folder": False},
        ("llm-eval", "student_path"): {"below": "models/", "folder": True},
        ("llm-judge", "env_file"): {"below": "", "folder": False},
        ("llm-judge", "input_name"): {"below": "synthesized/", "folder": False},
        ("llm-synthesize", "env_file"): {"below": "", "folder": False},
        ("llm-synthesize", "input_path"): {"below": "", "folder": False},
        ("lora-merge", "adapter_dir"): {"below": "outputs/", "folder": True},
        ("script-run", "env_file"): {"below": "", "folder": False},
        ("script-run", "script"): {"below": "scripts/", "folder": False},
        ("smolvla-finetune", "dataset"): {"below": "datasets/", "folder": True},
        ("tao-train", "spec_file"): {"below": "specs/", "folder": False},
        ("whisper-batch", "input_dir"): {"below": "", "folder": True},
    }


# -- with a job --------------------------------------------------------------------


@pytest.fixture
def api(backend):                                                    # noqa: F811
    """The app, whose machine is the box, and what was started there."""
    dispatcher = backend.state.dispatcher
    dispatcher._gpu_ready.add(backend.state.instance_id)
    backend.state.started = []

    async def stream(conn, command, task_id):
        backend.state.started.append(command)
        return 0, "", ""
    dispatcher._stream_run = stream
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=backend),
                               base_url="http://manifold.test")
    client.app = backend
    return client


async def bring(api, data: bytes, path: str, **more) -> dict:
    answer = await api.post("/job-files", params={"total": len(data)}, content=data)
    assert answer.status_code == 201, answer.text
    return {"id": answer.json()["id"], "path": path, **more}


async def run(api, *files, status="succeeded", **parameters) -> dict:
    answer = await api.post("/tasks", json={
        "template": "script-run", "parameters": {"script": "a.py", **parameters},
        "files": list(files)})
    assert answer.status_code == 202, answer.text
    return await ended(api, answer.json()["task"]["id"], status)


async def ended(api, task_id: str, status="succeeded") -> dict:
    queue = api.app.state.queue
    await until(lambda: queue.get(task_id)["status"] in ("succeeded", "failed", "skipped"))
    task = queue.get(task_id)
    assert task["status"] == status, task["error"]
    return task


def log(api, task: dict) -> str:
    return "\n".join(row["line"] for row in api.app.state.queue.get_logs(task["id"]))


async def test_a_job_brings_its_script(box, api):                    # noqa: F811
    script = b"print('hi')\n"
    task = await run(api, await bring(api, script, "scripts/a.py"))
    assert box.path(f"{VOLUME}/scripts/a.py").read_bytes() == script
    assert len(api.app.state.started) == 1
    assert "sending scripts/a.py (12 bytes) from this computer to manifold-data" in log(api, task)
    assert "scripts/a.py is on manifold-data\n" in log(api, task)
    assert audit(api.app, "file_upload") == [
        f"scripts/a.py -> {api.app.state.instance_id}:{VOLUME}/scripts/a.py "
        f"(12 bytes), for job {task['id']}"]
    # The list and the run record name it.
    listed = (await api.get("/tasks")).json()["tasks"][0]["files"]
    assert [(f["path"], f["bytes"], f["sha256"]) for f in listed] == [
        ("scripts/a.py", 12, sha256(script))]
    capsule = (await api.get(f"/run-capsules/{task['capsule_id']}")).json()["capsule"]
    assert capsule["snapshot"]["input_artifacts"] == [
        {"path": "scripts/a.py", "sha256": sha256(script), "bytes": 12}]
    # And nothing of it stays on this computer.
    api.app.state.dispatcher._clear_job_files()
    assert not api.app.state.dispatcher.job_files.any()


async def test_the_one_that_was_there_keeps_its_content(box, api):   # noqa: F811
    box.path(f"{VOLUME}/scripts").mkdir()
    box.path(f"{VOLUME}/scripts/a.py").write_bytes(b"the older one")
    task = await run(api, await bring(api, b"the newer one", "scripts/a.py"))
    there = {p.name: p.read_bytes() for p in box.path(f"{VOLUME}/scripts").iterdir()}
    earlier = next(name for name in there if name.startswith("a-before-"))
    assert there == {"a.py": b"the newer one", earlier: b"the older one"}
    assert f"What had that name before is called {earlier} now" in log(api, task)


async def test_the_same_file_is_not_sent_again(box, api):            # noqa: F811
    box.path(f"{VOLUME}/scripts").mkdir()
    box.path(f"{VOLUME}/scripts/a.py").write_bytes(b"the same")
    task = await run(api, await bring(api, b"the same", "scripts/a.py"))
    assert "scripts/a.py is on manifold-data already" in log(api, task)
    assert box.written == 0
    assert os.listdir(box.path(f"{VOLUME}/scripts")) == ["a.py"]


def archive(**files: bytes) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name.replace("__", "/"))
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return out.getvalue()


async def test_a_folder_comes_as_it_was_chosen(box, api):            # noqa: F811
    """Not mixed with what a folder of that name had in it."""
    old = box.path(f"{VOLUME}/datasets/pusht")
    old.mkdir(parents=True)
    (old / "stale.parquet").write_bytes(b"old")
    folder = await bring(api, archive(meta__info=b"{}", data=b"rows"),
                         "datasets/pusht", folder=True)
    task = await run(api, folder)
    assert sorted(str(p.relative_to(old)) for p in old.rglob("*") if p.is_file()) == [
        "data", "meta/info"]
    beside = sorted(p.name for p in old.parent.iterdir())
    assert len(beside) == 2 and beside[1].startswith("pusht-before-")
    assert (old.parent / beside[1] / "stale.parquet").read_bytes() == b"old"
    assert "datasets/pusht is on manifold-data. What had that name before" in log(api, task)


async def test_it_goes_on_where_the_line_broke(box, api):            # noqa: F811
    data = os.urandom(40 * MIB)
    box.break_at = 20 * MIB
    box_writes = []
    task_file = await bring(api, data, "scripts/a.py")
    dispatcher = api.app.state.dispatcher
    conn = api.app.state.orchestrator.connections[api.app.state.instance_id]

    # The box breaks its links where a read passes a byte. Here it is a write.
    real = conn.writes.send

    async def send(write):
        box_writes.append(1)
        if len(box_writes) == 200:
            box.break_links()
        return await real(write)
    conn.writes.send = send
    task = await run(api, task_file)
    said = log(api, task)
    assert "did not take the job" in said and "it is queued again" in said
    assert "of it are there already" in said
    assert box.path(f"{VOLUME}/scripts/a.py").read_bytes() == data
    assert box.written < 2 * len(data)
    assert len(api.app.state.started) == 1
    assert dispatcher.queue.get(task["id"])["files"][0]["placed_on"] == "manifold-data"


async def test_a_job_that_is_cancelled_meanwhile(box, api):          # noqa: F811
    box.may_write.clear()
    file = await bring(api, os.urandom(20 * MIB), "scripts/a.py")
    answer = await api.post("/tasks", json={
        "template": "script-run", "parameters": {"script": "a.py"}, "files": [file]})
    task_id = answer.json()["task"]["id"]
    part = box.path(f"{VOLUME}/scripts/a.py.part")
    await until(part.exists)
    assert (await api.post(f"/tasks/{task_id}/cancel")).status_code in (200, 202)
    box.may_write.set()
    task = await ended(api, task_id, "failed")
    assert task["error"] == "cancelled by user"
    assert os.listdir(part.parent) == [] and api.app.state.started == []


async def test_a_machine_that_cannot_take_it(box, api):              # noqa: F811
    box.path(f"{VOLUME}/scripts/a.py").mkdir(parents=True)
    task = await run(api, await bring(api, b"x", "scripts/a.py"), status="failed")
    assert task["error"].startswith(
        f"The job did not run: {VOLUME}/scripts/a.py is a folder on the instance.")
    assert api.app.state.started == []


async def test_a_file_that_is_not_kept_any_more(box, api):           # noqa: F811
    file = await bring(api, b"x", "scripts/a.py")
    kept = api.app.state.dispatcher.job_files
    real = kept.facts
    facts = real(file["id"])
    kept.find(file["id"]).unlink()
    kept.facts = lambda file_id: facts                  # it went after the job was queued
    task = await run(api, file, status="failed")
    assert task["error"] == (
        "The job did not run: scripts/a.py came with it and is not kept on this "
        "computer any more. Queue it again with the file.")


# -- what is refused ---------------------------------------------------------------


async def test_what_is_refused_before_it_is_queued(box, api):        # noqa: F811
    async def refused(*files, **more) -> tuple:
        answer = await api.post("/tasks", json={
            "template": "script-run", "parameters": {"script": "a.py"},
            "files": list(files), **more})
        return answer.status_code, answer.json()["detail"]
    good = await bring(api, b"x", "scripts/a.py")
    code, said = await refused({**good, "path": "../a.py"})
    assert code == 422 and "must be a path below the root of the filesystem" in said
    code, said = await refused({**good, "id": "0" * 16 + "-" + "0" * 64})
    assert code == 409 and "It waits for its job for a day" in said
    code, said = await refused(good, {**good, "path": "scripts//a.py"})
    assert code == 422 and said.endswith("two of its files are for scripts/a.py.")
    api.app.state.orchestrator.db.filesystem_of = lambda instance_id: ""
    code, said = await refused(good, target_instance_id=api.app.state.instance_id)
    assert code == 409, said
    assert (await api.get("/tasks")).json()["tasks"] == []


async def test_half_a_file_is_refused(api):
    answer = await api.post("/job-files", params={"total": 9}, content=b"abc")
    assert (answer.status_code, answer.json()["detail"]) == (
        400, "Nothing was kept: 3 of its 9 bytes arrived.")


async def test_no_room_on_this_computer(api, monkeypatch):
    monkeypatch.setattr("app.disk.KEEP_FREE_BYTES", 1 << 60)
    answer = await api.post("/job-files", params={"total": 3}, content=b"abc")
    assert answer.status_code == 507
    assert "has no room to keep the file until its job starts" in answer.json()["detail"]


# -- a run that is repeated (Phase 496) -----------------------------------------------


async def again(api, task: dict, status="succeeded") -> dict:
    answer = await api.post(f"/run-capsules/{task['capsule_id']}/replay")
    assert answer.status_code < 300, answer.text
    return await ended(api, answer.json()["task"]["id"], status)


async def test_a_repeated_run_has_the_same_script(box, api):         # noqa: F811
    task = await run(api, await bring(api, b"the first", "scripts/a.py"))
    api.app.state.dispatcher._clear_job_files()
    snapshot = (await api.get(f"/run-capsules/{task['capsule_id']}")
                ).json()["capsule"]["snapshot"]
    assert snapshot["files"] == [
        {"path": "scripts/a.py", "sha256": sha256(b"the first"), "bytes": 9}]
    assert "copy_results" not in snapshot
    second = await again(api, task)
    assert "scripts/a.py is on manifold-data already" in log(api, second)
    api.app.state.dispatcher._clear_job_files()         # which has no id to go by
    assert len(api.app.state.started) == 2

    # Another job brought another script of that name.
    await run(api, await bring(api, b"the other", "scripts/a.py"))
    third = await again(api, second, "failed")
    assert third["error"] == (
        "The job did not run: it is a run that is repeated, and scripts/a.py, which came "
        "with it then, is not on manifold-data any more or has changed. Queue it from "
        "the form, with the file.")
    box.path(f"{VOLUME}/scripts/a.py").unlink()
    await again(api, task, "failed")
    assert len(api.app.state.started) == 3


async def test_a_repeated_run_and_its_folder(box, api):              # noqa: F811
    """What is in a folder cannot be compared, and the log says so."""
    task = await run(api, await bring(api, archive(x=b"x"), "inbox/talks", folder=True))
    second = await again(api, task)
    assert "the folder inbox/talks came with the run that is repeated. It is used as " \
           "it is on manifold-data now" in log(api, second)
    box.path(f"{VOLUME}/inbox/talks").rename(box.path(f"{VOLUME}/inbox/elsewhere"))
    third = await again(api, task, "failed")
    assert "the folder inbox/talks that came with it then is not on manifold-data" in third["error"]


async def test_a_run_without_files_has_none_in_its_record(box, api):  # noqa: F811
    task = await run(api)
    capsule = (await api.get(f"/run-capsules/{task['capsule_id']}")).json()["capsule"]
    assert not {"files", "copy_results"} & set(capsule["snapshot"])
    assert (await again(api, task)).get("files") is None


# -- the demo ----------------------------------------------------------------------


def test_it_works_in_the_demo_as_well(client):
    """Its machine is a dict of files: nothing there has a folder to rename."""
    launch_connected(client)
    tar = archive(day1__x=b"x")
    kept = [client.post("/job-files", params={"total": len(data)}, content=data).json()["id"]
            for data in (b"print()", tar)]
    task = client.post("/tasks", json={
        "template": "script-run", "parameters": {"script": "a.py"},
        "files": [{"id": kept[0], "path": "scripts/a.py"},
                  {"id": kept[1], "path": "inbox/talks", "folder": True}]}).json()["task"]
    for _ in range(200):
        task = client.get(f"/tasks/{task['id']}").json()
        task = task.get("task", task)
        if task["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.05)
    assert task["status"] == "succeeded", task["error"]
    assert all(file["placed_on"] for file in task["files"])
