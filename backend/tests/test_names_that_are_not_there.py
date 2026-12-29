"""Phase 414: a name that does not exist is only noticed when its line runs, and
such lines stand where something else has gone wrong already."""
import builtins
import dis
import importlib
import pkgutil
import types

import app
from app.model_client import ModelClientError
from tests.harness_support import Reply, ScriptedModel, build_runtime, wait_run_end
from tests.test_openai_proxy import serve_model

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _code_objects(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from _code_objects(const)


def test_every_global_name_exists():
    missing, looked_at = [], 0
    for found in pkgutil.walk_packages(app.__path__, "app."):
        module = importlib.import_module(found.name)
        with open(module.__file__, encoding="utf-8") as file:
            source = compile(file.read(), module.__file__, "exec")
        for code in _code_objects(source):
            for step in dis.get_instructions(code):
                if step.opname != "LOAD_GLOBAL":
                    continue
                looked_at += 1
                if not hasattr(module, step.argval) and not hasattr(builtins, step.argval):
                    missing.append(f"{found.name}: {step.argval} in {code.co_name}")
    assert missing == []
    assert looked_at > 10_000           # it did look


def _load(client) -> list[dict]:
    return client.get("/subagents/swarm/status").json()["gateway_load"]


def test_the_swarm_status_says_how_busy_each_server_is(client, mock_model):
    assert _load(client) == []          # nothing is served, and that is known
    iid = serve_model(client)
    mock_model.load.update(running=3, waiting=2, kv_usage=0.4567)
    (server,) = _load(client)
    assert server["endpoint"].startswith(f"{iid}:")
    assert server == {
        "endpoint": server["endpoint"], "model_id": MODEL, "served_ids": [MODEL],
        "ready": True, "kv_cache_usage_pct": 45.7,
        "running_requests": 3.0, "waiting_requests": 2.0}


def test_a_reading_from_long_ago_is_asked_again(client, mock_model):
    """An agent that looks once a minute must not be told "not known"."""
    serve_model(client)
    gateway = client.app.state.gateway
    now = [1000.0]
    gateway._monotonic = lambda: now[0]
    mock_model.load.update(running=1)
    assert _load(client)[0]["running_requests"] == 1.0
    mock_model.load.update(running=7)
    assert _load(client)[0]["running_requests"] == 1.0      # a moment later
    now[0] += 60
    assert _load(client)[0]["running_requests"] == 7.0


def test_a_server_that_does_not_say_is_listed_without_numbers(client, mock_model):
    serve_model(client)
    mock_model.metrics_error = ModelClientError("501", status=501)
    (server,) = _load(client)
    assert server["ready"] is True
    assert server["kv_cache_usage_pct"] is None
    assert server["running_requests"] is server["waiting_requests"] is None


async def test_a_session_whose_record_cannot_be_written_has_still_finished(
        tmp_path, monkeypatch, caplog):
    """Its last error was "internal error: NameError"."""
    def no_room(*_args, **_kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("app.agent_capsules.seal_session_capsule", no_room)
    runtime = build_runtime(tmp_path, ScriptedModel([Reply("Done.")]))
    try:
        view = await runtime.create_session(
            {"workspace_kind": "none", "model": "scripted"},
            principal="owner-admin", role="admin")
        await runtime.send_message(view["id"], "Say done.",
                                   principal="owner-admin", role="admin")
        row = await wait_run_end(runtime, view["id"])
        assert row["status"] == "completed"
        assert not row["last_error"]
        kinds = [e["kind"] for e in runtime.db.harness_events_after(view["id"], 0, limit=500)]
        assert "session_status" in kinds and "error" not in kinds
        assert "no agent run capsule was written" in caplog.text
    finally:
        await runtime.stop()
        runtime.db.close()
