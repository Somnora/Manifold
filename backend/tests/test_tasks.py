"""Task queue, parameter validation, and docker-command rendering."""

import shlex

import pytest

from app.dispatcher import (
    ParameterError,
    coerce_parameters,
    output_paths_for,
    render_docker_command,
)
from app.templates import load_templates, parse_template
from pathlib import Path

REPO_TEMPLATES = Path(__file__).resolve().parent.parent.parent / "templates"
TEMPLATES, _ = load_templates(REPO_TEMPLATES)


def test_coerce_applies_defaults_and_types():
    vllm = TEMPLATES["vllm-serve"]
    params = coerce_parameters(vllm, {"model_id": "meta-llama/Llama-3.1-8B"})
    assert params["model_id"] == "meta-llama/Llama-3.1-8B"
    assert params["max_context"] == 32768     # Phase 115 agent default
    assert params["port"] == 8080
    assert params["tensor_parallel"] == 1
    assert params["tool_call_parser"] == "hermes"
    assert params["enable_lora"] is False
    assert params["max_loras"] == 4
    # String numbers are coerced to their declared type.
    params = coerce_parameters(
        vllm, {"model_id": "m", "max_context": "4096"}
    )
    assert params["max_context"] == 4096


def test_coerce_reports_all_problems_at_once():
    vllm = TEMPLATES["vllm-serve"]
    with pytest.raises(ParameterError) as exc:
        coerce_parameters(vllm, {"max_context": "lots", "bogus": 1})
    message = str(exc.value)
    assert "missing required parameter 'model_id'" in message
    assert "must be integer" in message
    assert "unknown parameter 'bogus'" in message


def test_render_docker_command_quotes_and_substitutes():
    vllm = TEMPLATES["vllm-serve"]
    # (This probe used to read `rm -rf /`. vllm-serve now refuses any value
    # with a part starting with "-" at enqueue - a value must never be read
    # as an engine flag - so the shell-quoting check uses one without.)
    params = coerce_parameters(
        vllm, {"model_id": "org/model; rm /etc/passwd", "port": 9000}
    )
    cmd = render_docker_command(
        vllm, params, filesystem="manifold-data", task_id="t1"
    )
    # Injection attempt arrives shell-quoted, inert.
    assert "'org/model; rm /etc/passwd'" in cmd
    # {persistent} resolved to the filesystem mount.
    assert "-v /lambda/nfs/manifold-data/cache/huggingface:/root/.cache/huggingface" in cmd
    # Ports always published on loopback only - and on the port the task
    # ASKED for (Phase 114). This used to assert 8080 here: the template's
    # static mapping published 8080 while vLLM listened on 9000, so a
    # non-default port was unreachable.
    assert "-p 127.0.0.1:9000:9000" in cmd
    assert "8080" not in cmd
    assert "--gpus all" in cmd
    assert "--name manifold-task-t1" in cmd
    assert "hermes" in cmd


def test_every_job_has_shared_memory_and_prints_at_once():
    """Docker gives a container 64 MB of shared memory. vLLM on two GPUs asks for
    240 and does not start, and a data loader with pictures is killed. Only the
    jobs of a cluster had more (Phase 283)."""
    for template in TEMPLATES.values():
        given = {p.name: p.default if p.default is not None else
                 {"integer": 1, "boolean": False}.get(p.type, "x")
                 for p in template.parameters}
        argv = shlex.split(render_docker_command(
            template, given, filesystem="fs", task_id="t1"))
        docker = argv[:argv.index(template.image)]
        assert docker[docker.index("--shm-size") + 1] == "32g", template.name
        assert docker.count("--shm-size") == 1
        assert "PYTHONUNBUFFERED=1" in docker, template.name
        assert "DO_NOT_TRACK=1" in docker, template.name


def test_a_template_may_hold_its_output_back():
    template = parse_template(
        "name: held\ndescription: d\nimage: i:1\ncommand: c\n"
        "env:\n  PYTHONUNBUFFERED: ''\n")
    command = render_docker_command(template, {}, filesystem="fs", task_id="t1")
    # Docker keeps the last one.
    assert command.index("PYTHONUNBUFFERED=1") < command.rindex("PYTHONUNBUFFERED=")


def test_render_substitutes_parameters_in_mounts():
    whisper = TEMPLATES["whisper-batch"]
    params = coerce_parameters(whisper, {"input_dir": "interviews/day2"})
    cmd = render_docker_command(
        whisper, params, filesystem="manifold-data", task_id="t2"
    )
    assert "-v /lambda/nfs/manifold-data/interviews/day2:/data/input:ro" in cmd


def test_output_paths_are_writable_persistent_mounts():
    whisper = TEMPLATES["whisper-batch"]
    params = coerce_parameters(whisper, {})
    paths = output_paths_for(whisper, params, "manifold-data")
    # Input is read-only, so outputs are transcripts + HF cache.
    assert "/lambda/nfs/manifold-data/transcripts" in paths
    assert all(not p.endswith("/inbox") for p in paths)


# -- queue endpoints ---------------------------------------------------------------


def test_enqueue_validates_at_the_door(client):
    resp = client.post("/tasks", json={
        "template": "vllm-serve",
        "parameters": {"max_context": "not-a-number"},
    })
    assert resp.status_code == 422
    assert "model_id" in resp.json()["detail"]

    resp = client.post("/tasks", json={"template": "no-such-template"})
    assert resp.status_code == 404


def test_enqueue_and_read_back(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"},
    })
    assert resp.status_code == 202
    task = resp.json()["task"]
    assert task["status"] == "queued"
    assert task["parameters"] == {"input_dir": "inbox", "model_size": "small"}

    listed = client.get("/tasks").json()["tasks"]
    assert any(t["id"] == task["id"] for t in listed)

    logs = client.get(f"/tasks/{task['id']}/logs").json()
    assert logs["lines"] == []          # nothing dispatched yet


def test_task_logs_tail(db):
    from app.task_queue import SQLiteTaskQueue
    queue = SQLiteTaskQueue(db)
    task_id = queue.enqueue(template="whisper-batch", parameters={})
    for i in range(10):
        queue.append_log(task_id, f"line {i}")
    tail = queue.get_logs(task_id, tail=3)
    assert [l["line"] for l in tail] == ["line 7", "line 8", "line 9"]
    assert [l["seq"] for l in tail] == [7, 8, 9]


def test_task_logs_tail_over_http(client):
    """The failed-job card fetches GET /tasks/{id}/logs?tail=10 to show WHY a
    job failed inline. The endpoint must return exactly the LAST N lines."""
    db = client.app.state.orchestrator.db
    task_id = db.create_task(template="gpu-smoke", parameters={"note": "x"})
    for i in range(1, 26):
        db.append_task_log(task_id, f"line {i}")
    db.update_task(task_id, status="failed", exit_code=126,
                   error="container exited 126")
    lines = [l["line"] for l in
             client.get(f"/tasks/{task_id}/logs?tail=10").json()["lines"]]
    assert lines == [f"line {i}" for i in range(16, 26)]


# -- Phase 108: reads are atomic across threads -------------------------------


def test_cross_thread_reads_never_lose_the_row(client):
    """The CI flake that failed two green trees in one day: _execute's
    lock covered execute+commit, but the cursor was consumed OUTSIDE the
    lock, and a statement from another thread resets it - a just-written
    task row read back as None. Tests drive the queue from the pytest
    thread while the app loop runs its own queries, so this hammers that
    exact interleaving; with materialized rows it must never lose."""
    import threading

    db = client.app.state.orchestrator.db
    stop = threading.Event()

    def noise():
        while not stop.is_set():
            db.list_tasks()
            db.list_audit(limit=5)

    t = threading.Thread(target=noise, daemon=True)
    t.start()
    try:
        queue = client.app.state.queue
        for i in range(300):
            task_id = queue.enqueue(template=f"ghost-{i}", parameters={"n": i})
            task = queue.get(task_id)
            assert task is not None, f"row {i} vanished between write and read"
            assert task["parameters"] == {"n": i}, f"row {i} garbled"
    finally:
        stop.set()
        t.join(timeout=5)


def test_a_job_names_its_machine(client):
    """Its card did not say which one, and the graph showed ten letters of an id (Phase 641)."""
    db = client.app.state.orchestrator.db
    jobs = {}
    for iid, named in (("i-card", True), ("i-launch", False), ("i-old", False)):
        launch = db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
            connection_mode="direct-ssh", hourly_rate_cents=129)
        db.update_launch(launch, lambda_instance_id=iid, status="terminated")
        jobs[iid] = db.create_task(template="gpu-smoke", parameters={})
        db.update_task(jobs[iid], status="succeeded", instance_id=iid)
        if iid != "i-old":
            db._execute("UPDATE launches SET name = ? WHERE id = ?", (f"{iid}-first", launch))
        if named:
            db.set_instance_name(iid, "my trainer")
    jobs[None] = db.create_task(template="gpu-smoke", parameters={})
    db.update_task(jobs[None], status="skipped")
    listed = {t["id"]: t["machine"] for t in client.get("/tasks").json()["tasks"]}
    # Machines have had names of their own for a short time only (Phase 644).
    expected = {"i-card": "my trainer", "i-launch": "i-launch-first", "i-old": "gpu_1x_a10", None: None}
    assert {iid: listed[job] for iid, job in jobs.items()} == expected
    assert {iid: client.get(f"/tasks/{job}").json()["machine"]
            for iid, job in jobs.items()} == expected


def test_a_machine_names_its_jobs(client):
    """Its card did not, and ending it ended a training without a word (Phase 646)."""
    from tests.test_reconcile import launch_connected

    db = client.app.state.orchestrator.db
    _, iid = launch_connected(client)
    only = client.get("/instances").json()["instances"][0]
    assert only["id"] == iid and "jobs" not in only
    client.app.state.dispatcher._pick_dispatchable = lambda *_, **__: []    # they stay as they are
    runs = db.create_task(template="axolotl-finetune", parameters={})
    db.update_task(runs, status="running", instance_id=iid)
    waits = db.create_task(template="lora-merge", parameters={}, target_instance_id=iid)
    over = db.create_task(template="gpu-smoke", parameters={})
    db.update_task(over, status="succeeded", instance_id=iid)
    db.create_task(template="gpu-smoke", parameters={})     # for no machine yet
    elsewhere = db.create_task(template="gpu-smoke", parameters={})
    db.update_task(elsewhere, status="running", instance_id="i-other")
    assert db.jobs_by_machine() == {
        iid: [{"id": runs, "template": "axolotl-finetune", "status": "running"},
              {"id": waits, "template": "lora-merge", "status": "queued"}],
        "i-other": [{"id": elsewhere, "template": "gpu-smoke", "status": "running"}]}
    assert client.get("/instances").json()["instances"][0]["jobs"] == db.jobs_by_machine()[iid]
