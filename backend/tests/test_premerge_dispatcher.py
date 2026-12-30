"""Pre-merge review, dispatcher group: one regression test per defect.

Phases 113b-115 were reviewed before merging and these are the dispatcher,
serving-registry and rescue defects that review confirmed. Each section
names the finding it pins. Everything runs against mocks: no network, no
cloud calls, no spend.
"""

import asyncio
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import asyncssh
import pytest
from fastapi.testclient import TestClient

from app import serving
from app.connections import ConnectionState
from app.data_safety import split_declared_cache, summarize
from app.dispatcher import Dispatcher, coerce_parameters
from app.lambda_api import InstanceInfo, MockLambdaClient
from app.model_client import MockModelClient, ModelClientError
from app.orchestrator import Orchestrator, TerminationBlocked
from app.providers.gcp_provider import MockGCPProvider
from app.providers.lambda_provider import LambdaProvider
from app.sidecar_client import MockSidecarClient
from app.task_queue import SQLiteTaskQueue
from app.templates import load_templates
from tests.conftest import make_settings, mock_connect_fn
from tests.test_model_deploy import connected, deploy_client
from tests.test_parallel_dispatch import wait_task

BUNDLED = Path(__file__).resolve().parents[2] / "templates"


@pytest.fixture(scope="module")
def templates():
    loaded, errors = load_templates(BUNDLED)
    assert not errors, errors
    return loaded


class ScriptedConn:
    """A connected box that answers run() from a script (the last entry
    repeats) and records every command it was sent."""

    host = "203.0.113.9"

    def __init__(self, script=((0, "", ""),)):
        self.state = ConnectionState.CONNECTED
        self.script = list(script)
        self.commands: list[str] = []

    async def run(self, command, **kwargs):
        self.commands.append(command)
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]

    def ssh_connection(self):
        return object()

    async def close(self):
        return None


class Rig:
    """A real Dispatcher over a real Orchestrator, with no loops running."""

    def __init__(self, tmp_path, db, templates, *, sidecar=None, model=None):
        self.db = db
        self.settings = make_settings(tmp_path)
        self.client = MockLambdaClient()
        self.orch = Orchestrator(
            self.settings, self.client, db,
            connect_fn=mock_connect_fn,
            sidecar_factory=(lambda conn: sidecar) if sidecar else None,
            model_client_factory=(lambda conn: model) if model else None)
        self.queue = SQLiteTaskQueue(db)
        self.dispatcher = Dispatcher(self.settings, self.orch, self.queue,
                                     templates, db, MockLambdaClient())

    def launch(self, instance_id, *, filesystem):
        launch_id = self.db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1",
            filesystem=filesystem, connection_mode="direct-ssh",
            hourly_rate_cents=129)
        self.db.update_launch(launch_id, status="active",
                              lambda_instance_id=instance_id)
        # The cloud knows the box too, so a termination has one to stop.
        self.client.instances[instance_id] = InstanceInfo(
            id=instance_id, name=f"manifold-{instance_id}", status="active",
            ip="192.0.2.10", region="us-east-1", instance_type="gpu_1x_a10",
            hourly_rate_cents=129)
        return launch_id

    def connect(self, instance_id, script=((0, "", ""),)) -> ScriptedConn:
        conn = ScriptedConn(script)
        self.orch.connections[instance_id] = conn
        return conn


@pytest.fixture
def rig(tmp_path, db, templates):
    return Rig(tmp_path, db, templates)


@pytest.fixture
def no_sleep(monkeypatch):
    """The exit-file poller sleeps 5s between looks; tests do not."""
    import app.dispatcher as dispatcher_module
    real_sleep = asyncio.sleep

    async def instant(_seconds):
        await real_sleep(0)
    monkeypatch.setattr(dispatcher_module.asyncio, "sleep", instant)


def quiet_dispatch(rig, monkeypatch, stream_error):
    """Dispatch with no image check and no CUDA probe, and a streaming
    session that dies with `stream_error`."""
    async def no_preflight(template):
        return None
    monkeypatch.setattr(rig.dispatcher, "_image_preflight", no_preflight)

    async def dead_stream(conn, command, task_id):
        raise stream_error
    monkeypatch.setattr(rig.dispatcher, "_stream_run", dead_stream)


# =============================================================================
# dispatcher-state#0 / #9: re-adopting a task after a restart or a dropped
# connection
# =============================================================================


async def test_a_scratch_server_on_an_adopted_box_is_readopted_after_a_restart(
        rig, no_sleep):
    """An adopted box has no launch row. A scratch-mode server on it was
    failed on every backend restart without one look at the box, leaving
    the container running and billing behind a task that read 'failed'."""
    task_id = rig.queue.enqueue(template="vllm-serve",
                                parameters={"model_id": "org/model"})
    rig.queue.mark_running(task_id, "i-adopted")
    rig.db.set_task_storage_mode(task_id, "ephemeral_cache")
    # Still running on the first look, then its exit file says 0.
    conn = rig.connect("i-adopted", [(0, "running\n", ""), (0, "0\n", "")])

    await rig.dispatcher._readopt_running_tasks()

    task = rig.queue.get(task_id)
    assert task["status"] == "succeeded", task["error"]
    assert "/workspace/ephemeral/task-logs/" in conn.commands[0]
    assert f"{task_id}.exit" in conn.commands[0]


async def test_a_readopted_task_on_a_vanished_adopted_box_fails_with_the_reason(
        rig, no_sleep, monkeypatch):
    """No launch row means no row to flip to 'terminated'. The cloud sweep
    is the witness instead, so the poller does not wait forever."""
    monkeypatch.setattr("app.dispatcher.NOT_LISTED_SECONDS", 0.0)
    task_id = rig.queue.enqueue(template="vllm-serve",
                                parameters={"model_id": "org/model"})
    rig.queue.mark_running(task_id, "i-vanished")
    rig.db.set_task_storage_mode(task_id, "ephemeral_cache")
    # No connection, and a completed sweep that did not list the box.
    await rig.orch.instances_with_state()

    await rig.dispatcher._readopt_running_tasks()

    task = rig.queue.get(task_id)
    assert task["status"] == "failed"
    assert "no longer running at its provider" in task["error"]


def test_no_sweep_yet_is_not_evidence_that_an_instance_is_gone(rig):
    assert rig.orch.instance_known_gone("i-anything") is False


async def test_a_persistent_task_without_a_launch_row_still_cannot_be_readopted(
        rig, no_sleep):
    """Unchanged: a task whose files were on a filesystem nobody can name
    anymore has no exit file to look for."""
    task_id = rig.queue.enqueue(template="gpu-smoke", parameters={})
    rig.queue.mark_running(task_id, "i-norow")
    rig.db.set_task_storage_mode(task_id, "persistent")
    conn = rig.connect("i-norow")

    await rig.dispatcher._readopt_running_tasks()

    assert rig.queue.get(task_id)["status"] == "failed"
    assert conn.commands == []


async def test_connection_loss_on_a_scratch_box_polls_instead_of_failing(
        rig, monkeypatch, no_sleep):
    """The hand-off used the dict the pick read while the task was queued:
    no instance_id, no storage_mode. On a box launched without a filesystem
    that failed the task as 'filesystem is gone' although the database row
    said exactly where its exit file was."""
    rig.launch("i-scratch", filesystem=None)
    conn = rig.connect("i-scratch", [(0, "running\n", ""), (0, "0\n", "")])
    task_id = rig.queue.enqueue(template="vllm-serve",
                                parameters={"model_id": "org/model"},
                                target_instance_id="i-scratch")
    picks = rig.dispatcher._pick_dispatchable()
    assert [t["id"] for t, _, _ in picks] == [task_id]
    task = picks[0][0]
    assert task.get("instance_id") is None       # the real pick-time dict
    rig.dispatcher._gpu_ready.add("i-scratch")
    quiet_dispatch(rig, monkeypatch, ConnectionError("session dropped"))

    await rig.dispatcher._run_task(task, "i-scratch", conn)

    settled = rig.queue.get(task_id)
    assert settled["status"] == "succeeded", settled["error"]
    assert settled["storage_mode"] == "ephemeral_cache"
    assert any("/workspace/ephemeral/task-logs/" in c and ".exit" in c
               for c in conn.commands)


async def test_connection_loss_with_the_real_pick_dict_polls_a_persistent_box(
        rig, monkeypatch, no_sleep):
    """Same hand-off, box WITH a filesystem. The older regression test
    read the task after mark_running, so it never saw the blank
    instance_id the dispatcher really passes."""
    rig.launch("i-persist", filesystem="manifold-data")
    conn = rig.connect("i-persist", [(0, "running\n", ""), (0, "0\n", "")])
    task_id = rig.queue.enqueue(template="gpu-smoke", parameters={},
                                target_instance_id="i-persist")
    task = rig.dispatcher._pick_dispatchable()[0][0]
    rig.dispatcher._gpu_ready.add("i-persist")
    quiet_dispatch(rig, monkeypatch, ConnectionError("session dropped"))

    await rig.dispatcher._run_task(task, "i-persist", conn)

    settled = rig.queue.get(task_id)
    assert settled["status"] == "succeeded", settled["error"]
    assert any("/lambda/nfs/manifold-data/task-logs/" in c and ".exit" in c
               for c in conn.commands)


async def test_an_asyncssh_drop_mid_stream_is_handed_off_too(
        rig, monkeypatch, no_sleep):
    """asyncssh.ConnectionLost is not a builtin ConnectionError, so a real
    mid-stream drop skipped the hand-off and ended as 'internal dispatch
    error' with the container still running."""
    assert not issubclass(asyncssh.ConnectionLost, ConnectionError)
    rig.launch("i-drop", filesystem="manifold-data")
    conn = rig.connect("i-drop", [(0, "0\n", "")])
    task_id = rig.queue.enqueue(template="gpu-smoke", parameters={},
                                target_instance_id="i-drop")
    task = rig.dispatcher._pick_dispatchable()[0][0]
    rig.dispatcher._gpu_ready.add("i-drop")
    quiet_dispatch(rig, monkeypatch,
                   asyncssh.ConnectionLost("Connection lost"))

    await rig.dispatcher._run_task_guarded(task, "i-drop", conn)

    settled = rig.queue.get(task_id)
    assert settled["status"] == "succeeded", settled["error"]
    log = " ".join(r["line"] for r in rig.queue.get_logs(task_id))
    assert "connection lost; reattached" in log


# =============================================================================
# dispatcher-state#1: a scratch serving box must stay reapable, and a real
# output file must stay protected
# =============================================================================

HF_WEIGHTS = {"path": "cache/huggingface/hub/models--org--m/snapshots/abc123/"
                      "model.safetensors",
              "size_bytes": 16 * 1024 ** 3,
              "modified": "2026-08-20T10:00:00+00:00"}
REAL_OUTPUT = {"path": "outputs/run-1/adapter.safetensors",
               "size_bytes": 4096, "modified": "2026-08-20T10:05:00+00:00"}


def test_only_a_declared_cache_directory_is_split_off():
    cache_dir = "/workspace/ephemeral/cache/huggingface"
    lookalike = {"path": "cache/huggingface-old/model.safetensors"}
    elsewhere = {"path": "cache/other/model.gguf"}
    escaping = {"path": "cache/huggingface/../../outputs/x.safetensors"}
    keep, cache = split_declared_cache(
        [HF_WEIGHTS, REAL_OUTPUT, lookalike, elsewhere, escaping],
        [cache_dir])
    assert cache == [HF_WEIGHTS]
    assert keep == [REAL_OUTPUT, lookalike, elsewhere, escaping]


@pytest.mark.parametrize("not_a_cache", [
    "/workspace/ephemeral",                  # scratch as a whole
    "/workspace/ephemeral/outputs",          # deliverables
    "/workspace/ephemeral/cache",            # the cache root itself
    "/workspace/ephemeral/cache/../outputs", # normalizes out of cache/
    "/lambda/nfs/fs/cache/huggingface",      # not on scratch at all
    "cache/huggingface",                     # not absolute
])
def test_a_directory_outside_the_scratch_cache_root_exempts_nothing(
        not_a_cache):
    files = [HF_WEIGHTS, REAL_OUTPUT]
    assert split_declared_cache(files, [not_a_cache]) == (files, [])


def test_with_no_declared_cache_every_flagged_file_is_data():
    files = [HF_WEIGHTS, REAL_OUTPUT]
    assert split_declared_cache(files, []) == (files, [])


def scratch_server_rig(tmp_path, db, templates, flagged):
    """A box launched WITHOUT a filesystem that ran vllm-serve in
    ephemeral_cache mode, whose sidecar flags `flagged`.

    Left the way a dispatch leaves it: the task's row, and the cache
    declaration recorded against the instance. (The dispatch itself is
    exercised by the tests below that call dispatch_and_exit.)"""
    rig = Rig(tmp_path, db, templates,
              sidecar=MockSidecarClient(unpersisted=list(flagged)))
    rig.launch("i-serve", filesystem=None)
    rig.connect("i-serve")
    task_id = rig.queue.enqueue(template="vllm-serve",
                                parameters={"model_id": "org/m"})
    rig.queue.mark_running(task_id, "i-serve")
    rig.db.set_task_storage_mode(task_id, "ephemeral_cache")
    rig.dispatcher._declare_scratch_caches(
        task_id, templates["vllm-serve"], "i-serve")
    return rig


async def dispatch_and_exit(rig, monkeypatch, instance_id, *, exit_code=0,
                            template="vllm-serve", parameters=None):
    """Really dispatch one task to a connected box (pick, then _run_task),
    with no image check, and a container that exits at once with
    `exit_code`. Returns the task id."""
    async def no_preflight(template):
        return None
    monkeypatch.setattr(rig.dispatcher, "_image_preflight", no_preflight)

    async def exited(conn, command, task_id):
        return exit_code, "", ""
    monkeypatch.setattr(rig.dispatcher, "_stream_run", exited)
    rig.dispatcher._gpu_ready.add(instance_id)
    task_id = rig.queue.enqueue(
        template=template,
        parameters=parameters or {"model_id": "org/m"},
        target_instance_id=instance_id)
    task = next(t for t, _, _ in rig.dispatcher._pick_dispatchable()
                if t["id"] == task_id)
    await rig.dispatcher._run_task(task, instance_id,
                                   rig.orch.connections[instance_id])
    return task_id


async def test_the_dispatcher_names_only_caches_that_really_landed_on_scratch(
        rig, monkeypatch):
    hf_cache = "/workspace/ephemeral/cache/huggingface"
    rig.launch("i-scratch", filesystem=None)
    rig.connect("i-scratch")
    task_id = await dispatch_and_exit(rig, monkeypatch, "i-scratch")
    assert rig.queue.get(task_id)["storage_mode"] == "ephemeral_cache"
    assert rig.dispatcher.declared_cache_dirs("i-scratch") == [hf_cache]
    # A second server on the same box declares the same directory once.
    await dispatch_and_exit(rig, monkeypatch, "i-scratch")
    assert rig.dispatcher.declared_cache_dirs("i-scratch") == [hf_cache]

    # Same template on a box WITH a filesystem: its cache is on the
    # filesystem, so nothing on that box's scratch is a declared cache.
    rig.launch("i-persistent", filesystem="manifold-data")
    rig.connect("i-persistent")
    other = await dispatch_and_exit(rig, monkeypatch, "i-persistent")
    assert rig.queue.get(other)["storage_mode"] == "persistent"
    assert rig.dispatcher.declared_cache_dirs("i-persistent") == []
    assert rig.dispatcher.declared_cache_dirs("i-unknown") == []


@pytest.mark.parametrize("template, parameters, cache_dir", [
    ("vllm-serve", {"model_id": "org/m"},
     "/workspace/ephemeral/cache/huggingface"),
    ("llamacpp-serve", {"model": "bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M"},
     "/workspace/ephemeral/cache/llama.cpp"),
])
async def test_a_dispatch_to_an_adopted_box_declares_its_cache(
        rig, monkeypatch, template, parameters, cache_dir):
    """An adopted box has no launch row, so nothing but the dispatch can
    say what was put on its scratch disk."""
    rig.connect("i-adopted")
    await dispatch_and_exit(rig, monkeypatch, "i-adopted",
                            template=template, parameters=parameters)
    assert rig.dispatcher.declared_cache_dirs("i-adopted") == [cache_dir]


@pytest.mark.parametrize("clear", ["clear finished", "remove the job"])
async def test_clearing_job_history_does_not_make_a_scratch_box_unreapable(
        tmp_path, db, templates, monkeypatch, clear):
    """The cache declaration used to be read off the serve task's row, and
    that row is the user's to delete. "Stop the server, clear finished
    jobs, walk away" removed the only record: the weights counted as
    unsaved data again and the idle sweep was refused forever, on a box
    with no filesystem to save them to. The declaration now belongs to
    the instance."""
    rig = Rig(tmp_path, db, templates,
              sidecar=MockSidecarClient(unpersisted=[HF_WEIGHTS]))
    rig.launch("i-serve", filesystem=None)
    rig.connect("i-serve")
    # A real dispatch, then the server is stopped (docker kill: 137).
    task_id = await dispatch_and_exit(rig, monkeypatch, "i-serve",
                                      exit_code=137)
    assert rig.queue.get(task_id)["status"] == "failed"

    if clear == "clear finished":       # Jobs page: DELETE /tasks/finished
        assert rig.queue.clear_finished() == 1
    else:                               # Jobs page: DELETE /tasks/{id}
        rig.queue.delete(task_id)
    assert rig.queue.list() == []

    result = await rig.orch.terminate("i-serve", force=False,
                                      reason="idle: test")

    assert result["terminated"] is True
    assert result["rescue"]["unsaved"] == []
    assert result["rescue"]["cache_not_saved"] == [HF_WEIGHTS]


async def test_cleared_history_still_protects_a_real_output(
        tmp_path, db, templates, monkeypatch):
    """The other direction of the same change: what outlives the task row
    is the declared directory and nothing wider."""
    rig = Rig(tmp_path, db, templates,
              sidecar=MockSidecarClient(
                  unpersisted=[HF_WEIGHTS, REAL_OUTPUT]))
    rig.launch("i-serve", filesystem=None)
    rig.connect("i-serve")
    await dispatch_and_exit(rig, monkeypatch, "i-serve", exit_code=137)
    assert rig.queue.clear_finished() == 1

    with pytest.raises(TerminationBlocked) as blocked:
        await rig.orch.terminate("i-serve", force=False, reason="idle: test")

    assert blocked.value.files == [REAL_OUTPUT]


async def test_a_readopted_scratch_server_restates_its_cache_declaration(
        rig, no_sleep):
    """A server that was already running when the declaration moved off
    the task row has none recorded. Re-adoption writes it, so that box
    does not become the one that can never be reaped."""
    task_id = rig.queue.enqueue(template="vllm-serve",
                                parameters={"model_id": "org/m"})
    rig.queue.mark_running(task_id, "i-old")
    rig.db.set_task_storage_mode(task_id, "ephemeral_cache")
    rig.connect("i-old", [(0, "0\n", "")])
    assert rig.dispatcher.declared_cache_dirs("i-old") == []

    await rig.dispatcher._readopt_running_tasks()

    assert rig.dispatcher.declared_cache_dirs("i-old") == [
        "/workspace/ephemeral/cache/huggingface"]


async def test_a_terminated_box_takes_its_cache_declarations_with_it(
        tmp_path, db, templates):
    """An instance id can come back (a GCP instance is known by its name).
    A declaration left over from the old box would exempt files on the
    new one, which never declared anything."""
    rig = scratch_server_rig(tmp_path, db, templates, [HF_WEIGHTS])
    assert db.scratch_caches("i-serve") != []

    await rig.orch.terminate("i-serve", force=False, reason="idle: test")

    assert db.scratch_caches("i-serve") == []


async def test_a_box_terminated_outside_manifold_loses_its_declarations_too(
        tmp_path, db, templates):
    rig = scratch_server_rig(tmp_path, db, templates, [HF_WEIGHTS])
    # Terminated from the provider's console: its cloud stops listing it.
    del rig.client.instances["i-serve"]

    await rig.orch.instances_with_state()

    assert db.find_launch_by_instance("i-serve")["status"] == "terminated"
    assert db.scratch_caches("i-serve") == []


async def test_an_adopted_box_that_vanishes_loses_its_declarations_too(
        rig, monkeypatch):
    """An adopted box has no launch row, so the launch reconcile never
    sees it go. The sweep that reaps its connection is the only place its
    declarations can be dropped; before, they outlived the box."""
    hf_cache = "/workspace/ephemeral/cache/huggingface"
    rig.connect("i-adopted")
    await dispatch_and_exit(rig, monkeypatch, "i-adopted")
    assert rig.db.scratch_caches("i-adopted") == [hf_cache]
    assert rig.db.find_launch_by_instance("i-adopted") is None

    # Its cloud answers, and does not list it.
    await rig.orch.instances_with_state()

    assert "i-adopted" not in rig.orch.connections
    assert rig.db.scratch_caches("i-adopted") == []


async def test_a_sweep_that_cannot_conclude_keeps_the_declarations(
        rig, monkeypatch):
    """The other direction: a cloud that did not answer is not evidence
    that the box is gone, so nothing about it is forgotten."""
    hf_cache = "/workspace/ephemeral/cache/huggingface"
    rig.connect("i-adopted")
    await dispatch_and_exit(rig, monkeypatch, "i-adopted")

    async def outage():
        raise RuntimeError("provider is down")
    monkeypatch.setattr(rig.client, "list_instances", outage)

    await rig.orch.instances_with_state()

    # Still connected: that is the sweep declining to conclude.
    assert "i-adopted" in rig.orch.connections
    assert rig.db.scratch_caches("i-adopted") == [hf_cache]


async def test_a_scratch_serving_box_is_terminated_despite_its_model_cache(
        tmp_path, db, templates):
    """THE bug: the HF cache a serve template puts on scratch was counted
    as unsaveable data, so the idle sweep and the ceiling were refused
    forever on the default no-filesystem deploy path."""
    rig = scratch_server_rig(tmp_path, db, templates, [HF_WEIGHTS])

    result = await rig.orch.terminate("i-serve", force=False,
                                      reason="idle: test")

    assert result["terminated"] is True
    report = result["rescue"]
    assert report["unsaved"] == []
    # Said, not hidden: the weights were there and were left on purpose.
    assert report["cache_not_saved"] == [HF_WEIGHTS]
    assert report["files_found"] == 1
    assert "model-cache file(s) left behind" in summarize(report)
    audits = [r["detail"] for r in db.list_audit(limit=50)
              if r["action"] == "data_rescue"]
    assert any("model-cache file(s) left behind" in d for d in audits)


async def test_a_real_output_on_a_scratch_serving_box_still_blocks(
        tmp_path, db, templates):
    """Termination saves before it destroys. A file outside the declared
    cache is still unsaveable on a box with no filesystem, and still
    refuses the termination."""
    rig = scratch_server_rig(tmp_path, db, templates,
                             [HF_WEIGHTS, REAL_OUTPUT])

    with pytest.raises(TerminationBlocked) as blocked:
        await rig.orch.terminate("i-serve", force=False, reason="idle: test")

    assert blocked.value.files == [REAL_OUTPUT]
    assert "i-serve" in rig.orch.connections      # left running


async def test_a_bare_orchestrator_treats_no_directory_as_a_cache(
        tmp_path, db):
    """Without a Dispatcher to say what a template declared, every flagged
    file is data: the rescue blocks exactly as it did before."""
    orch = Orchestrator(make_settings(tmp_path), MockLambdaClient(), db,
                        connect_fn=mock_connect_fn,
                        sidecar_factory=lambda conn: MockSidecarClient(
                            unpersisted=[HF_WEIGHTS]))
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem=None,
        connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch_id, status="active", lambda_instance_id="i-bare")
    orch.connections["i-bare"] = ScriptedConn()

    with pytest.raises(TerminationBlocked):
        await orch.terminate("i-bare", force=False)


# =============================================================================
# dispatcher-state#2: two deploys to one box must not be promised one port
# =============================================================================


def test_occupied_ports_counts_a_queued_task_bound_to_the_instance(
        db, templates):
    queue = SQLiteTaskQueue(db)
    bound = queue.enqueue(template="vllm-serve", target_instance_id="i-1",
                          parameters={"model_id": "m", "port": 8100})
    queue.enqueue(template="vllm-serve",              # may land anywhere
                  parameters={"model_id": "m", "port": 8200})

    taken = serving.occupied_ports(templates, db, "i-1")
    assert set(taken) == {8100}
    assert bound in taken[8100] and "reserved by queued task" in taken[8100]
    assert serving.occupied_ports(templates, db, "i-2") == {}
    # The dispatcher's own last check must not see the task it is running.
    assert serving.occupied_ports(templates, db, "i-1",
                                  include_queued=False) == {}

    vllm = templates["vllm-serve"]
    problems = serving.port_collisions(
        vllm, coerce_parameters(vllm, {"model_id": "x", "port": 8100}),
        templates, db, "i-1")
    assert len(problems) == 1
    assert "is already reserved by queued task" in problems[0]


def test_a_queued_launch_bound_task_holds_its_port_on_the_launched_box(
        db, templates):
    queue = SQLiteTaskQueue(db)
    launch_id = db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem=None,
        connection_mode="direct-ssh", hourly_rate_cents=129)
    queue.enqueue(template="vllm-serve", target_launch_id=launch_id,
                  parameters={"model_id": "m", "port": 8080})
    # No instance yet: the promise is not on any box.
    assert serving.occupied_ports(templates, db, "i-new") == {}
    db.update_launch(launch_id, status="booting", lambda_instance_id="i-new")
    assert set(serving.occupied_ports(templates, db, "i-new")) == {8080}


def test_back_to_back_deploys_to_one_box_get_different_ports(tmp_path):
    """THE bug: the port pick counted running servers only, so a second
    deploy issued before the first was dispatched was handed the same port
    and then sat queued forever behind a server that never exits."""
    model = MockModelClient("Qwen/Qwen3-8B")
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        # Hold the queue so the first deploy is still QUEUED for the second.
        client.app.state.dispatcher._pick_dispatchable = lambda: []
        first = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "a",
            "target_instance_id": iid})
        second = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "b",
            "target_instance_id": iid})
        assert first.status_code == 202, first.text
        assert second.status_code == 202, second.text
        t1, t2 = first.json()["task"], second.json()["task"]
        assert t1["status"] == "queued"
        assert t1["parameters"]["port"] != t2["parameters"]["port"]

        # Released, both servers run: neither waits on the other's port,
        # and neither trips over its own reservation at dispatch.
        del client.app.state.dispatcher._pick_dispatchable
        wait_task(client, t1["id"], ("running",))
        wait_task(client, t2["id"], ("running",))


def test_a_targeted_task_on_a_port_a_queued_task_holds_is_refused(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        client.app.state.dispatcher._pick_dispatchable = lambda: []
        body = {"template": "vllm-serve", "target_instance_id": iid,
                "parameters": {"model_id": "org/a", "port": 8100}}
        first = client.post("/tasks", json=body)
        assert first.status_code == 202, first.text
        again = client.post("/tasks", json=body)
        assert again.status_code == 409, again.text
        assert "reserved by queued task" in again.json()["detail"]
        assert first.json()["task"]["id"] in again.json()["detail"]


# =============================================================================
# dispatcher-state#3 / guards-rbac#3 / truthfulness#5: "sold in this zone" is
# not "has capacity in this zone"
# =============================================================================


async def test_only_a_cloud_that_reports_capacity_answers_from_its_catalog():
    gcp = {s.name: s for s in await MockGCPProvider().list_instance_types()}
    l4 = gcp["g2-standard-4"]
    assert "us-central1-a" in l4.regions_available
    assert l4.capacity_in("us-central1-a") is None      # sold there: unknown
    assert l4.capacity_in("nowhere-1-z") is None        # not "no": unknown
    assert l4.regions_with_capacity is None

    lam = {s.name: s for s in await LambdaProvider(
        MockLambdaClient()).list_instance_types()}
    a10 = lam["gpu_1x_a10"]
    assert a10.capacity_in("us-east-1") is True
    assert a10.capacity_in("nowhere-1") is False
    assert a10.regions_with_capacity == a10.regions_available


async def test_the_capacity_precheck_is_unknown_for_gcp(rig):
    rig.orch.providers.register("gcp", MockGCPProvider())
    check = rig.dispatcher._capacity_status
    # Was False (-> park forever) for any string not in the zone list.
    assert await check("g2-standard-4", "us-central1", "gcp") is None
    assert await check("g2-standard-4", "us-central1-a", "gcp") is None
    # Lambda's catalog is a capacity reading and still answers.
    assert await check("gpu_1x_a10", "us-east-1", "lambda") is True
    assert await check("gpu_1x_a10", "nowhere-1", "lambda") is False
    # A launch GCE itself turned away for capacity is evidence.
    rig.dispatcher._capacity_denied.add(
        ("gcp", "g2-standard-4", "us-central1-a"))
    assert await check("g2-standard-4", "us-central1-a", "gcp") is False


def test_a_gcp_auto_managed_job_is_not_parked_on_a_capacity_guess(tmp_path):
    """THE bug (a): region 'us-central1' is not one of GCP's zone strings,
    so the job parked in 'waiting' forever with 'no g2-standard-4 capacity
    in us-central1' - a reading nobody had made. It is refused with the
    real reason when it is queued (Phase 328), and one that is queued
    already reaches the guarded launch path, which says the same."""
    from tests.test_auto_manage import _app, _fast
    from tests.test_provider_toggle import use_mock_gcp

    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(app) as client:
        gcp = use_mock_gcp(client)
        resp = client.post("/tasks", json={
            "template": "whisper-batch", "parameters": {},
            "auto_manage": True, "gpu_type": "g2-standard-4",
            "region": "us-central1", "filesystem": "manifold-vol-demo",
            "provider": "gcp"})
        assert resp.status_code == 400, resp.text
        assert "lives in us-central1-a" in resp.json()["detail"]
        task = wait_task(client, app.state.dispatcher.queue.enqueue(
            template="whisper-batch", parameters={}, auto_manage=True,
            gpu_type="g2-standard-4", region="us-central1",
            filesystem="manifold-vol-demo", provider="gcp"),
            ("failed", "succeeded"))
        assert task["lifecycle"] == "failed", task
        assert "capacity" not in (task["lifecycle_detail"] or "")
        assert "us-central1" in task["error"]
        assert gcp.instances == {}


def test_a_gcp_watch_does_not_report_capacity_nobody_observed(
        tmp_path, mock_storage, mock_sidecar):
    """THE bug (b): GCP's catalog lists where a type is sold, so a GCP
    watch matched on its first poll: status 'available', a
    capacity_available audit row, an 'available' notification, and with
    auto-launch on, a launch."""
    from tests.test_provider_toggle import stored_gcp_watch, use_mock_gcp
    from tests.test_watches import make_watch_app, wait_until

    app = make_watch_app(tmp_path, MockLambdaClient(), mock_storage,
                         mock_sidecar, auto_launch_enabled=True)
    with TestClient(app) as client:
        gcp = use_mock_gcp(client)
        watch_id = stored_gcp_watch(client, auto_launch=True,
                                    filesystem="manifold-vol-demo")

        def actions():
            return [e["action"] for e in
                    client.get("/audit").json()["entries"]]
        wait_until(lambda: "capacity_watch_unanswerable" in actions(),
                   message="the watch to be reported as unanswerable")
        time.sleep(0.3)                        # several more polls
        watch = next(w for w in client.get("/watches").json()["watches"]
                     if w["id"] == watch_id)
        # Not 'available' (nobody saw capacity) and not 'watching' either:
        # a watch that can never fire must not read as a live one.
        assert watch["status"] == "unanswerable"
        assert watch["triggered_at"] is None
        assert watch["last_checked"] is None   # nothing was checked
        assert "capacity_available" not in actions()
        assert "watch_auto_launch" not in actions()
        assert actions().count("capacity_watch_unanswerable") == 1
        assert gcp.instances == {}
        titles = [n["title"] for n in
                  client.get("/notifications").json()["notifications"]]
        assert titles.count("Watch cannot see Google Cloud capacity") == 1
        assert not any("available in" in t for t in titles)
        # The owner can still clear it away like any other watch.
        cancelled = client.delete(f"/watches/{watch_id}").json()["watch"]
        assert cancelled["status"] == "cancelled"


def test_an_unanswerable_watch_says_so_with_notifications_switched_off(
        tmp_path, mock_storage, mock_sidecar):
    """The notification is only an announcement, and the user can switch
    it off. The watch's own row has to carry the answer: with the toggle
    off it used to read 'watching' on every GET /watches, forever, with
    nothing anywhere a client could see saying it would never fire."""
    from tests.test_provider_toggle import stored_gcp_watch, use_mock_gcp
    from tests.test_watches import make_watch_app, wait_until

    app = make_watch_app(tmp_path, MockLambdaClient(), mock_storage,
                         mock_sidecar, auto_launch_enabled=False)
    with TestClient(app) as client:
        use_mock_gcp(client)
        resp = client.put("/preferences", json={
            "notifications": {"capacity_available": False}})
        assert resp.status_code == 200, resp.text
        watch_id = stored_gcp_watch(client)

        def status():
            return next(w for w in client.get("/watches").json()["watches"]
                        if w["id"] == watch_id)["status"]
        wait_until(lambda: status() == "unanswerable",
                   message="the watch to leave 'watching'")
        assert client.get("/notifications").json()["notifications"] == []
        # A Lambda watch for a region with no capacity is a real, live
        # watch and stays one.
        lambda_id = client.post("/watches", json={
            "instance_type": "gpu_1x_a10", "region": "nowhere-1",
            "provider": "lambda"}).json()["watch"]["id"]
        wait_until(lambda: next(
            w for w in client.get("/watches").json()["watches"]
            if w["id"] == lambda_id)["last_checked"] is not None,
            message="the lambda watch to be checked")
        assert next(w for w in client.get("/watches").json()["watches"]
                    if w["id"] == lambda_id)["status"] == "watching"


def test_a_gcp_launch_that_finds_no_capacity_fails_with_a_true_reason(client):
    """regions_with_capacity is None for GCP, and the last step of a launch
    that ran out of attempts reads it to suggest another region. Only the
    None branch in _capacity_hint stands between that and a TypeError in
    the launch pipeline. The failure must also not claim to know where the
    type is, or is not, in stock."""
    from app.providers.base import ProviderCapacityError
    from tests.conftest import wait_for_launch_status
    from tests.test_provider_toggle import GCP_TARGET, use_mock_gcp

    gcp = use_mock_gcp(client)

    async def sold_out(*args, **kwargs):
        raise ProviderCapacityError("us-central1 has no L4 right now")
    gcp.launch_instance = sold_out

    resp = client.post("/instances", json={**GCP_TARGET, "provider": "gcp"})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])

    assert launch["status"] == "failed"
    error = launch["error"]
    assert "No capacity after 5 attempts across g2-standard-4" in error
    assert "try again later" in error
    assert "Available right now" not in error
    assert "have capacity in any region" not in error
    # Where else it is offered is known, and said as that (Phase 447).
    zones = gcp._types["g2-standard-4"].regions_available
    assert launch["region"] == "us-central1-a" and len(zones) > 1
    said = error.partition("does not say what is free. It also offers g2-standard-4 in ")[2]
    assert said.startswith("us-central1-b") and "us-central1-a" not in said
    assert gcp.instances == {}


@pytest.mark.parametrize("volume, zones, said", [
    ("", ["z-a", "y-b", "x-a", "x-c", "x-b", "w-a", "w-b", "v-a"],
     "It also offers t in x-b, x-c, v-a, w-a, w-b and 2 more: one of them"),
    ("", ["x-a"], ""),
    ("", ["x-1-a", "w-1-b"], "It also offers t in w-1-b, x-1-a: one"),
    ("crops", ["x-a", "x-b"], "'crops' can only be attached in x-a")])
def test_where_else_a_type_is_offered(volume, zones, said):
    plan = SimpleNamespace(types_to_try=["t"], region="x-a", filesystem=volume)
    hint = Orchestrator._offered_elsewhere(
        plan, {"t": SimpleNamespace(regions_available=zones)})
    assert said in hint and bool(hint) == bool(said)


def test_autopilot_is_not_told_gcp_has_capacity_nobody_checked(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    """truthfulness#5, the Autopilot half: GCP's offered zones went to the
    brain as "regions_with_capacity". They now go out under their own
    name with capacity "unknown"; Lambda's reading is unchanged."""
    from app.config import Guardrails
    from tests.test_autopilot import (
        ScriptedBrain, build_app, make_brain_instance, wait_run)
    from tests.test_provider_toggle import use_mock_gcp

    brain = ScriptedBrain([
        '{"action": "list_instance_types", "args": {"provider": "gcp"}}',
        '{"action": "list_instance_types", "args": {"provider": "lambda"}}',
        '{"action": "done", "args": {"summary": "Looked at both clouds."}}',
    ])
    app = build_app(
        tmp_path, mock_client, mock_storage, mock_sidecar, brain,
        guardrails=Guardrails(max_concurrent_instances=2,
                              max_hourly_spend_usd=4.00))
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        use_mock_gcp(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Compare the two clouds.",
            "brain_instance_id": brain_id,
            "approve_actions": [],
        }).json()["run"]["id"]
        run = wait_run(client, run_id)
        assert run["status"] == "succeeded", run
        steps = client.get(f"/autopilot/runs/{run_id}").json()["steps"]
        gcp_seen, lambda_seen = [
            st["result"] for st in steps
            if st["action"] == "list_instance_types"]

        l4 = gcp_seen["instance_types"]["g2-standard-4"]
        assert "regions_with_capacity" not in l4
        assert l4["capacity"] == "unknown"
        assert "us-central1-a" in l4["regions_offered"]

        a10 = lambda_seen["instance_types"]["gpu_1x_a10"]
        assert "us-east-1" in a10["regions_with_capacity"]
        assert "capacity" not in a10 and "regions_offered" not in a10


# =============================================================================
# dispatcher-state#4: not probed yet is null, never false
# =============================================================================


class GatedModel(MockModelClient):
    """A mock model whose tool-call answer waits for the test."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.release = asyncio.Event()
        self.down = False

    async def model_info(self, port):
        if self.down:
            raise ModelClientError("connection refused")
        return await super().model_info(port)

    async def _tool_reply(self, payload):
        await self.release.wait()
        return await super()._tool_reply(payload)


async def test_agent_ready_is_null_until_a_probe_has_finished(
        tmp_path, db, templates):
    model = GatedModel("org/m")
    rig = Rig(tmp_path, db, templates, model=model)
    rig.connect("i-m")
    ready = rig.dispatcher.model_ready

    model.down = True
    view = await ready("i-m", "t1", 8080, agent_probe=True)
    assert view["agent_probe"] == "waiting_for_ready"
    assert view["agent_ready"] is None

    model.down = False
    rig.dispatcher._readiness.clear()
    view = await ready("i-m", "t1", 8080)            # nobody asked to probe
    assert view["agent_probe"] == "not_started"
    assert view["agent_ready"] is None

    view = await ready("i-m", "t1", 8080, agent_probe=True)
    assert view["agent_probe"] == "running"
    assert view["agent_ready"] is None
    assert view["probe_error"] is None

    model.release.set()
    await rig.dispatcher.agent_probe_settled("t1")
    view = await ready("i-m", "t1", 8080, agent_probe=True)
    assert view["agent_probe"] == "done"
    assert view["agent_ready"] is True


# =============================================================================
# dispatcher-state#5: a dead registration is not "loaded and answering"
# =============================================================================


def answers(harness, ready_ports):
    """Pin the readiness probe per PORT: only these ports answer."""
    async def probe(instance_id, task_id, port):
        up = port in ready_ports
        return {"ready": up, "error": "" if up else "connection refused"}
    harness.dispatcher.model_ready = probe


def expire_registrations(db):
    old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    db._execute("UPDATE registered_endpoints SET created_at = ?", (old,))


async def test_a_dead_registration_past_its_grace_is_not_reported_as_serving(
        tmp_path, db):
    from tests.test_idle_matrix import TIMEOUT, Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-dead", idle_for=TIMEOUT - 600)   # inside the window
    db.register_endpoint(instance_id="i-dead", port=8000, model_id="crashed",
                         note="", created_by=None)
    expire_registrations(db)
    answers(h, ready_ports=set())

    await h.dispatcher._check_idle()

    status = h.dispatcher.activity_status("i-dead")
    assert status["state"] == "idle_countdown", status
    assert status["busy"] is False
    assert "loaded and answering" not in status["reason"]
    assert "registered endpoint 'crashed' (port 8000) is not answering" \
        in status["reason"]
    assert h.terminated == []


async def test_serving_names_only_the_endpoints_that_answered(tmp_path, db):
    from tests.test_idle_matrix import TIMEOUT, Harness
    h = Harness(tmp_path, db)
    h.add_instance("i-mixed", idle_for=TIMEOUT - 600)
    db.register_endpoint(instance_id="i-mixed", port=8000, model_id="alive",
                         note="", created_by=None)
    db.register_endpoint(instance_id="i-mixed", port=9000, model_id="crashed",
                         note="", created_by=None)
    expire_registrations(db)
    answers(h, ready_ports={8000})

    await h.dispatcher._check_idle()

    status = h.dispatcher.activity_status("i-mixed")
    assert status["state"] == "serving" and status["busy"] is True
    answering, _, rest = status["reason"].partition("loaded and answering")
    assert "'alive'" in answering and "'crashed'" not in answering
    assert "registered endpoint 'crashed' (port 9000) is not answering" \
        in rest


# =============================================================================
# dispatcher-state#6: a re-registered port does not inherit the old verdict
# =============================================================================


def model_status(client, iid, timeout=5.0):
    """GET the model status until its agent probe has finished."""
    deadline = time.monotonic() + timeout
    status = {}
    while time.monotonic() < deadline:
        status = client.get(f"/instances/{iid}/model").json()
        if status.get("agent_probe") == "done":
            return status
        time.sleep(0.02)
    raise AssertionError(f"probe never finished: {status}")


def test_reregistering_a_port_probes_the_new_server(tmp_path):
    """THE bug: the verdict is keyed by instance and port, and neither
    route cleared it. Server B, registered on A's port, was reported with
    A's `agent_ready: true` and was never probed."""
    model = MockModelClient("model-a")
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        register = {"port": 8000, "model_id": "model-a"}
        assert client.post(f"/instances/{iid}/endpoints",
                           json=register).status_code == 201
        assert model_status(client, iid)["agent_ready"] is True
        assert len(model.tool_requests) == 1

        # A different server on the same port: it answers /v1/models, but
        # it does not call tools.
        model.model_id, model.tool_behavior = "model-b", "text"
        assert client.post(f"/instances/{iid}/endpoints", json={
            "port": 8000, "model_id": "model-b"}).status_code == 201

        first = client.get(f"/instances/{iid}/model").json()
        assert first["model_id"] == "model-b"
        assert first["agent_ready"] is not True        # not A's verdict
        status = model_status(client, iid)
        assert status["agent_ready"] is False
        assert "answered in text" in status["probe_error"]
        assert len(model.tool_requests) == 2           # B was really probed


def test_deregistering_a_port_drops_its_verdict(tmp_path):
    """Nobody polls a deregistered port, so the 'server went away' moment
    that would have dropped the verdict is never observed."""
    model = MockModelClient("model-a")
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        client.post(f"/instances/{iid}/endpoints",
                    json={"port": 8000, "model_id": "model-a"})
        assert model_status(client, iid)["agent_ready"] is True
        dispatcher = client.app.state.dispatcher
        key = serving.registered_task_id(iid, 8000)
        assert key in dispatcher._agent_probe

        assert client.delete(
            f"/instances/{iid}/endpoints/8000").status_code == 200

        assert key not in dispatcher._agent_probe
        assert key not in dispatcher._readiness


# =============================================================================
# dispatcher-state#8 / templates-argv#2 / truthfulness#3: an endpoint is
# named by what the server answers to
# =============================================================================


def named(template, **parameters):
    return serving.task_model_id({"template": template,
                                  "parameters": parameters})


def test_an_endpoint_is_named_by_what_its_server_answers_to():
    # No name set: vLLM and SGLang answer to the model id.
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 served_model_name="") == "Qwen/Qwen3-8B"
    # served_model_name: vLLM answers ONLY to this.
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 served_model_name="qwen") == "qwen"
    assert named("sglang-serve", model_id="Qwen/Qwen3-8B",
                 served_model_name=" qwen ") == "qwen"
    # The flag in extra_args comes last on the command line, so it wins.
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 extra_args="--max-num-seqs 8 --served-model-name qwen"
                 ) == "qwen"
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 served_model_name="from-param",
                 extra_args="--served-model-name=from-flag --seed 1"
                 ) == "from-flag"
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 extra_args="--served-model-name first second") == "first"
    # A flag with no value, or an unbalanced quote, names nothing.
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 extra_args="--served-model-name --seed 1") == "Qwen/Qwen3-8B"
    assert named("vllm-serve", model_id="Qwen/Qwen3-8B",
                 extra_args="--served-model-name 'oops") == "Qwen/Qwen3-8B"
    # llama.cpp has no model_id parameter: the alias, else what it loaded.
    gguf = "bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M"
    assert named("llamacpp-serve", model=gguf, alias="") == gguf
    assert named("llamacpp-serve", model=gguf, alias="qwen-gguf") \
        == "qwen-gguf"
    # A server template that names no model keeps the template name.
    assert named("ray-cluster") == "ray-cluster"


def test_a_served_name_is_what_manifold_sends_upstream(tmp_path):
    """THE bug: with served_model_name set, vLLM answers only to that
    name, and every Manifold route sent the HuggingFace id instead."""
    model = MockModelClient("qwen")
    with deploy_client(tmp_path, model=model) as client:
        iid = connected(client)
        task = client.post("/tasks", json={
            "template": "vllm-serve", "target_instance_id": iid,
            "parameters": {"model_id": "Qwen/Qwen3-8B",
                           "served_model_name": "qwen"}}).json()["task"]
        wait_task(client, task["id"], ("running",))

        status = client.get(f"/instances/{iid}/model").json()
        assert status["serving"] is True and status["model_id"] == "qwen"
        assert status["endpoints"][0]["source_model"] == "Qwen/Qwen3-8B"
        # Asked for by the model it was loaded from: the same server.
        by_source = client.get(f"/instances/{iid}/model",
                               params={"model_id": "Qwen/Qwen3-8B"}).json()
        assert by_source["serving"] is True
        assert by_source["model_id"] == "qwen"

        listed = client.get("/v1/models").json()["data"]
        assert [m["id"] for m in listed] == ["qwen"]
        resp = client.post("/v1/chat/completions", json={
            "model": "qwen",
            "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200, resp.text
        assert model.requests[-1]["payload"]["model"] == "qwen"


def test_a_llamacpp_server_is_found_by_the_model_it_serves(tmp_path):
    """THE bug: llamacpp-serve has no model_id parameter, so every such
    endpoint was named 'llamacpp-serve' and asking for the model's status
    by its id said serving: false while it served."""
    gguf = "bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M"
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        task = client.post("/tasks", json={
            "template": "llamacpp-serve", "target_instance_id": iid,
            "parameters": {"model": gguf}}).json()["task"]
        wait_task(client, task["id"], ("running",))

        status = client.get(f"/instances/{iid}/model",
                            params={"model_id": gguf}).json()
        assert status["serving"] is True
        assert status["model_id"] == gguf
        assert status["template"] == "llamacpp-serve"
        # A deploy of the bare repo lets the compiler pick the quant, so
        # the caller asks by the repo: still the same server.
        by_repo = client.get(
            f"/instances/{iid}/model",
            params={"model_id": "bartowski/Qwen_Qwen3-8B-GGUF"}).json()
        assert by_repo["serving"] is True
        assert by_repo["model_id"] == gguf
        # A different repo is not this server, and neither is another
        # quant of the same repo: those are different weights.
        for not_this in ("bartowski/Other-GGUF",
                         "bartowski/Qwen_Qwen3-8B-GGUF:Q8_0",
                         "bartowski/Qwen_Qwen3-8B"):
            other = client.get(f"/instances/{iid}/model",
                               params={"model_id": not_this}).json()
            assert other["serving"] is False, not_this


def test_a_deploy_of_a_bare_gguf_repo_is_found_by_the_id_it_was_given(
        tmp_path):
    """The same bug, through the front door. /models/deploy with a bare
    GGUF repo lets the compiler pick the quant, so the server loads
    "repo:QUANT" while the caller only ever named "repo". Asking for the
    status by the id that was deployed must find the server, and the
    answer names what is really loaded, quant included."""
    repo = "bartowski/Qwen_Qwen3-8B-GGUF"
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        resp = client.post("/models/deploy", json={
            "model_id": repo, "purpose": "bare repo",
            "target_instance_id": iid})
        assert resp.status_code == 202, resp.text
        task = resp.json()["task"]
        assert task["template"] == "llamacpp-serve"
        loaded = task["parameters"]["model"]
        assert loaded.startswith(repo + ":") and loaded != repo
        wait_task(client, task["id"], ("running",))

        status = client.get(f"/instances/{iid}/model",
                            params={"model_id": repo}).json()
        assert status["serving"] is True
        assert status["model_id"] == loaded


# =============================================================================
# dispatcher-state#10 / #11: a task that is picked but not yet marked running
# =============================================================================


def hold_in_preflight(rig, monkeypatch):
    """Dispatch stops inside the image preflight (which is awaited BEFORE
    mark_running) until the returned event is set."""
    gate = asyncio.Event()

    async def slow_preflight(template):
        await gate.wait()
        return None
    monkeypatch.setattr(rig.dispatcher, "_image_preflight", slow_preflight)

    async def quiet_stream(conn, command, task_id):
        return 0, "", ""
    monkeypatch.setattr(rig.dispatcher, "_stream_run", quiet_stream)
    return gate


async def finish_dispatches(rig, gate):
    gate.set()
    await asyncio.gather(*rig.dispatcher._dispatching.values())


@pytest.mark.parametrize("template,parameters", [
    ("gpu-smoke", {}),                          # two batch jobs, one GPU
    ("vllm-serve", {"model_id": "org/m"}),      # two servers, one port
])
async def test_a_picked_task_holds_its_slot_before_it_is_marked_running(
        rig, monkeypatch, template, parameters):
    """The busy map is built from RUNNING tasks, and a picked task stays
    'queued' through its image preflight. The next tick saw the box as
    free and dispatched a second task onto the same slot."""
    rig.launch("i-x", filesystem="manifold-data")
    rig.connect("i-x")
    rig.dispatcher._gpu_ready.add("i-x")
    both = {rig.queue.enqueue(template=template, parameters=dict(parameters),
                              target_instance_id="i-x") for _ in range(2)}
    gate = hold_in_preflight(rig, monkeypatch)

    rig.dispatcher._dispatch_once()
    await asyncio.sleep(0)                      # reaches the preflight await
    picked = set(rig.dispatcher._dispatching)
    assert len(picked) == 1
    (first,) = picked
    assert rig.queue.get(first)["status"] == "queued"   # the gap itself
    rig.dispatcher._dispatch_once()             # the next tick

    assert set(rig.dispatcher._dispatching) == {first}
    (second,) = both - picked
    assert rig.queue.get(second)["status"] == "queued"
    await finish_dispatches(rig, gate)


async def test_a_task_mid_dispatch_is_not_settled_by_the_launch_bound_sweep(
        rig, monkeypatch):
    """A launch-bound task whose launch ended while it was in its image
    preflight was failed by the sweep and then ran anyway: settled twice,
    with a 'failed' capsule result under a task that went on to run."""
    launch_id = rig.launch("i-b", filesystem="manifold-data")
    rig.connect("i-b")
    rig.dispatcher._gpu_ready.add("i-b")
    task_id = rig.queue.enqueue(template="gpu-smoke", parameters={},
                                target_launch_id=launch_id)
    gate = hold_in_preflight(rig, monkeypatch)

    rig.dispatcher._dispatch_once()
    await asyncio.sleep(0)
    rig.db.update_launch(launch_id, status="terminated")
    rig.dispatcher._dispatch_once()             # the sweep runs here

    assert rig.queue.get(task_id)["status"] == "queued"   # not failed twice
    await finish_dispatches(rig, gate)
    assert rig.queue.get(task_id)["status"] == "succeeded"

    # A task that is NOT mid-dispatch is still settled by the sweep.
    waiting = rig.queue.enqueue(template="gpu-smoke", parameters={},
                                target_launch_id=launch_id)
    rig.dispatcher._settle_without_machine()
    assert rig.queue.get(waiting)["status"] == "failed"
    assert "ended as 'terminated'" in rig.queue.get(waiting)["error"]
