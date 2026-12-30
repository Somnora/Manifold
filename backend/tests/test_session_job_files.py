"""An agent session works in a folder, and a job reads from the filesystem of its
machine. It had no way to get the script it had just written over there (Phase 499).
Over a real SSH connection (tests/ssh_box.py)."""

import json

import pytest

from app.agent_cli import describe_approval
from app.harness.approvals import gpu_spend_preview
from app.harness.tools import manifold_ops
from app.harness.workspace import LocalWorkspaceAdapter, NullWorkspace
from tests.harness_support import make_manifold_services, make_tool_context, tool_call
from tests.ssh_box import VOLUME
from tests.test_harness_tools import FULL
from tests.test_job_files import api, ended, log  # noqa: F401 - fixture
from tests.test_job_results import box as machine, settled  # noqa: F401 - fixture
from tests.test_uploads import backend, box, sha256  # noqa: F401 - fixtures

SCRIPT = b"print('trained')\n"
JOB = {"template": "script-run", "parameters": {"script": "train.py"}}
OWN = {"auto_manage": True, "instance_type": "gpu_1x_a10", "region": "us-east-1",
       "filesystem": "manifold-data"}


@pytest.fixture
async def session(api, tmp_path):                                    # noqa: F811
    """What a session in a folder of this computer calls its tools with."""
    return await in_a_folder(api.app.state, tmp_path)


async def in_a_folder(state, tmp_path):
    folder = tmp_path / "project"
    (folder / "src").mkdir(parents=True)
    (folder / "train.py").write_bytes(SCRIPT)
    services = make_manifold_services(orchestrator=state.orchestrator,
                                      db=state.orchestrator.db, queue=state.queue)
    services.dispatcher = state.dispatcher
    ctx, _ = await make_tool_context(LocalWorkspaceAdapter(folder),
                                     scratch_root=tmp_path / "s", services=services)
    ctx.folder = folder
    return ctx


async def ask(session, **args):
    return await FULL.prepare(tool_call("manifold_ops", {"op": "run_job", "args": args}),
                              session)


async def test_the_script_it_wrote_goes_with_the_job(box, api, session):  # noqa: F811
    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"},
                      copy_results=True)
    assert asked.error is None and asked.approval_class == "gpu_spend"
    assert asked.preview["brings"] == ["train.py (17 bytes) as scripts/train.py"]
    assert asked.preview["copy_results"] is True
    # Nothing leaves the folder before the person has said yes.
    assert not session.services.dispatcher.job_files.any()
    said = await FULL.execute(asked, session)
    assert said.ok is True, said.text
    answer = json.loads(said.text)
    assert "copied to the user's computer" in answer["results"]
    task = await ended(api, answer["task"]["id"])
    assert box.path(f"{VOLUME}/scripts/train.py").read_bytes() == SCRIPT
    assert "scripts/train.py is on manifold-data" in log(api, task)
    capsule = session.services.db.get_run_capsule(task["capsule_id"])["snapshot"]
    assert capsule["copy_results"] is True and capsule["input_artifacts"] == [
        {"path": "scripts/train.py", "sha256": sha256(SCRIPT), "bytes": len(SCRIPT)}]


async def test_with_a_machine_of_its_own(session, monkeypatch):
    async def later():
        """No machine is launched in this test."""
    monkeypatch.setattr(session.services.dispatcher, "_auto_manage_once", later)
    asked = await ask(session, **JOB, **OWN, files={"scripts/": "train.py"},
                      copy_results=True)
    assert asked.error is None, asked.error
    assert asked.preview["hourly_rate_usd"] == 1.29
    assert asked.preview["brings"] == ["train.py (17 bytes) as scripts/train.py"]
    task = session.services.queue.get(json.loads(
        (await FULL.execute(asked, session)).text)["task"]["id"])
    assert [(f["path"], f["sha256"]) for f in task["files"]] == [
        ("scripts/train.py", sha256(SCRIPT))]
    assert task["results"] == {"state": "wanted"}


@pytest.mark.parametrize("files, why", [
    ({"scripts/train.py": "trian.py"}, "trian.py does not exist"),
    ({"scripts/train.py": "../secret.txt"}, "outside"),
    ({"scripts/train.py": "/etc/hosts"}, "outside"),
    ({"scripts/src": "src"}, "nothing of src would be sent"),
    ({"scripts/train.py": ".git/config"}, "never reads"),
    ({"../train.py": "train.py"}, "is no place on the filesystem"),
    ({"/data/train.py": "train.py"}, "is no place on the filesystem"),
    ({"scripts/train.py": "train.py", "scripts//train.py": "train.py"}, "two files are for"),
    ({"scripts/train.py": 5}, "needs the path of a file"),
    ({f"scripts/{n}.py": "train.py" for n in range(51)}, "at most 50"),
])
async def test_what_cannot_come_is_refused_before_a_person_is_asked(session, files, why):
    (session.folder / ".git").mkdir()
    (session.folder / ".git/config").write_text("token = x")
    (session.folder.parent / "secret.txt").write_text("not of this folder")
    asked = await ask(session, **JOB, files=files)
    assert why in (asked.error or ""), asked.error
    assert not session.services.dispatcher.job_files.any()


async def test_a_large_file_is_known_before_it_is_read(session, monkeypatch):
    monkeypatch.setattr(manifold_ops, "FILE_MAX_BYTES", 10)
    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"})
    assert "Let the job download it" in asked.error


async def test_a_file_of_that_name_that_would_stay_behind(session):
    """The job would have said so on a machine that costs money."""
    asked = await ask(session, **JOB)
    assert asked.error == (
        'nothing was queued: script-run reads scripts/train.py from the filesystem of its '
        'machine, not from this session\'s folder. To send train.py with the job, add '
        'files: {"scripts/train.py": "train.py"}. If the one that is already on the '
        'filesystem is meant, add files: {}')
    assert (await ask(session, **JOB, files={})).error is None
    # One that is not in the folder is not mentioned: it may well be over there.
    assert (await ask(session, **{**JOB, "parameters": {"script": "other.py"}})).error is None


async def test_the_file_is_sent_as_it_is_when_the_person_says_yes(session):
    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"})
    (session.folder / "train.py").write_bytes(b"newer")
    said = json.loads((await FULL.execute(asked, session)).text)
    assert session.services.queue.get(said["task"]["id"])["files"][0]["sha256"] == (
        sha256(b"newer"))

    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"})
    (session.folder / "train.py").unlink()
    queued = len(session.services.queue.list())
    said = await FULL.execute(asked, session)
    assert said.ok is False and "train.py does not exist" in said.text
    assert len(session.services.queue.list()) == queued


async def test_a_full_disk_here_queues_nothing(session, monkeypatch):
    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"})
    monkeypatch.setattr("app.disk.KEEP_FREE_BYTES", 1 << 60)
    said = await FULL.execute(asked, session)
    assert said.ok is False and "no room to keep train.py" in said.text
    assert session.services.queue.list() == []


async def test_a_session_without_a_folder_brings_nothing(session):
    session.adapter = NullWorkspace()
    assert "has no folder" in (await ask(session, **JOB, files={"scripts/a.py": "a.py"})).error
    assert (await ask(session, **JOB)).error is None


async def test_a_machine_without_a_filesystem_takes_none(session, monkeypatch):
    monkeypatch.setattr(session.services.db, "filesystem_of", lambda instance_id: "")
    instance = next(row["lambda_instance_id"] for row in session.services.db.list_launches())
    asked = await ask(session, **JOB, instance_id=instance,
                      files={"scripts/train.py": "train.py"})
    assert "was launched without a filesystem" in asked.error


async def test_a_server_has_no_end_at_which_results_could_come(session):
    asked = await ask(session, template="vllm-serve", parameters={"model_id": "a/b"},
                      copy_results=True)
    assert "runs until it is stopped" in asked.error


async def test_the_list_of_templates_says_which_setting_names_a_file(session):
    said = await FULL.execute(await FULL.prepare(
        tool_call("manifold_ops", {"op": "list_templates"}), session), session)
    script = next(t for t in json.loads(said.text)["templates"] if t["name"] == "script-run")
    assert {p["name"]: p.get("names_file") for p in script["parameters"]} == {
        "script": {"below": "scripts/", "folder": False}, "args": None,
        "env_file": {"below": "", "folder": False}}


def test_the_terminal_names_every_file_that_leaves_the_folder():
    brings = [f"src/module_{n}.py (1.0 KB) as scripts/module_{n}.py" for n in range(50)]
    preview = gpu_spend_preview(op="run_job", template="script-run", brings=brings)
    _, details, _ = describe_approval({"args": {"tool": "manifold_ops", "preview": preview}})
    assert [d for d in details if d.startswith("brings: ")] == [f"brings: {b}" for b in brings]


# -- what the job wrote (Phase 500) --------------------------------------------------


async def read(session, task_id: str, **args) -> str:
    """The answer, as the model reads it. Nobody is asked for it."""
    asked = await FULL.prepare(tool_call("manifold_ops", {
        "op": "get_job_results", "args": {"task_id": task_id, **args}}), session)
    assert asked.error is None and asked.approval_class is None, asked.error
    return (await FULL.execute(asked, session)).text


@pytest.fixture
def done(session, tmp_path):
    """A job of this session that ended, and whose results were copied."""
    folder = tmp_path / "results/2026-12-30-script-run-1"
    (folder / "outputs").mkdir(parents=True)
    (folder / "outputs/metrics.json").write_text('{"loss": 0.12}')
    (folder / "outputs/model.bin").write_bytes(bytes(100))
    (folder / "outputs/empty.txt").touch()
    (tmp_path / "secret.txt").write_text("not a result")
    (folder / "outputs/link.txt").symlink_to(tmp_path / "secret.txt")
    services = session.services
    task_id = services.queue.enqueue(template="script-run", parameters=JOB["parameters"],
                                     created_by="tester", copy_results=True)
    services.db.update_task(task_id, status="succeeded", results={
        "state": "here", "files": 3, "bytes": 114, "folder": str(folder)})
    return task_id


async def test_it_reads_the_numbers_and_goes_on(session, done):
    said = json.loads(await read(session, done))
    assert said["status"] == "succeeded" and said["results"]["state"] == "here"
    assert said["files"] == [{"file": "outputs/empty.txt", "bytes": 0},
                             {"file": "outputs/metrics.json", "bytes": 14},
                             {"file": "outputs/model.bin", "bytes": 100}]
    assert await read(session, done, file="outputs/metrics.json") == (
        'outputs/metrics.json:\n{"loss": 0.12}')
    assert await read(session, done, file="outputs/empty.txt") == "outputs/empty.txt is empty"


@pytest.mark.parametrize("file, why", [
    ("outputs/link.txt", "is not one of the results"), ("../../secret.txt", "is not one of"),
    ("/etc/hosts", "is not one of the results"), (".", "is not one of the results"),
    ("outputs/none.txt", "without file they are listed"), ("outputs", "is a folder"),
    ("outputs/metrics.json/x", "is not one of"), ("outputs/model.bin", "looks binary")])
async def test_only_text_and_only_of_this_job(session, done, file, why):
    said = await read(session, done, file=file)
    assert said.startswith("Error: ") and why in said, said
    assert "not a result" not in said


async def test_a_long_list_says_what_is_missing(session, done, monkeypatch):
    monkeypatch.setattr(manifold_ops, "RESULTS_LISTED", 2)
    said = json.loads(await read(session, done))
    assert len(said["files"]) == 2 and said["not_listed"] == 1


async def test_the_start_of_a_very_large_one(session, done, monkeypatch):
    monkeypatch.setattr(manifold_ops, "READ_CAP_BYTES", 7)
    assert await read(session, done, file="outputs/metrics.json") == (
        'outputs/metrics.json, its first 7 bytes:\n{"loss"')


async def test_results_that_are_not_here(session):
    services = session.services

    def job(results, **more):
        task_id = services.queue.enqueue(template="script-run", parameters=JOB["parameters"],
                                         created_by="tester", **more)
        services.db.update_task(task_id, status="succeeded",
                                **({"results": results} if results else {}))
        return task_id

    coming = job({"state": "copying", "files": 0, "bytes": 0}, copy_results=True)
    assert json.loads(await read(session, coming))["results"]["state"] == "copying"
    assert "nothing can be read yet" in await read(session, coming, file="a.txt")
    none = job({"state": "none", "files": 0, "bytes": 0}, copy_results=True)
    assert "it changed no files" in await read(session, none, file="a.txt")
    assert json.loads(await read(session, none)) == {
        "status": "succeeded", "results": {"state": "none", "files": 0, "bytes": 0}}
    assert "queued without copy_results" in await read(session, job(None))
    assert "not found" in await read(session, "nope")


async def test_the_results_of_somebody_else(session, done):
    session.session["created_by"] = "alice"
    said = await read(session, done, file="outputs/metrics.json")
    assert "queued by somebody else" in said and "loss" not in said


async def test_from_the_script_to_the_numbers(machine, tmp_path):    # noqa: F811
    """All of it over one real SSH connection."""
    session = await in_a_folder(machine.app.state, tmp_path)
    machine.writes = {"outputs/run/metrics.json": b'{"loss": 0.12}'}
    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"},
                      copy_results=True)
    task_id = json.loads((await FULL.execute(asked, session)).text)["task"]["id"]
    assert (await settled(machine, task_id))["state"] == "here"
    assert machine.path(f"{VOLUME}/scripts/train.py").read_bytes() == SCRIPT
    # What it brought itself is no result.
    assert [f["file"] for f in json.loads(await read(session, task_id))["files"]] == [
        "outputs/run/metrics.json"]
    assert '{"loss": 0.12}' in await read(session, task_id, file="outputs/run/metrics.json")
