"""Phase 119 review round 5: the coordinator's cross-file fixes.

What the round-5 http fixer asked of files it did not own:

- policy.yaml: a NaN `max_hourly_rate_usd` is refused (a NaN cap caps
  nothing, and `rate < 0` alone lets it through);
- the .env writer refuses a value holding a line break or a NUL, so no
  caller can write a second setting by accident;
- the /v1 gateway writes every answer with the writer that cannot fail:
  a model server's reply holding NaN is relayed without that value, not
  turned into a 500.
"""

from __future__ import annotations

import json

import pytest

from app.config import update_env_file
from app.policy import PolicyError, load_policy
from tests.test_gateway_api import MODEL, serve_model


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf"])
def test_a_policy_rate_cap_that_is_not_finite_refuses_to_load(tmp_path, value):
    f = tmp_path / "policy.yaml"
    f.write_text(f"launch:\n  max_hourly_rate_usd: {value}\n")
    with pytest.raises(PolicyError) as caught:
        load_policy(f)
    assert "non-negative number" in str(caught.value)


def test_a_finite_policy_rate_cap_still_loads(tmp_path):
    f = tmp_path / "policy.yaml"
    f.write_text("launch:\n  max_hourly_rate_usd: 3.5\n")
    assert load_policy(f).launch.max_hourly_rate_usd == 3.5


@pytest.mark.parametrize("bad", ["a\nOTHER_KEY=1", "a\rb", "a\0b"])
def test_the_env_writer_refuses_a_value_that_would_become_another_line(tmp_path, bad):
    env = tmp_path / ".env"
    env.write_text("KEEP=1\n")
    with pytest.raises(ValueError):
        update_env_file(env, {"SETTING": bad})
    assert env.read_text() == "KEEP=1\n"           # nothing was written


def test_the_env_writer_still_writes_ordinary_values(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# note\nKEEP=1\n")
    update_env_file(env, {"KEEP": "2", "NEW": "x y=z"})
    assert env.read_text() == "# note\nKEEP=2\nNEW=x y=z\n"


def test_a_model_reply_holding_nan_is_relayed_without_it_not_a_500(client, mock_model):
    """Some model servers write NaN into embeddings or logprobs. Strict
    JSON cannot carry it; the rest of the answer still can."""
    serve_model(client)

    async def nan_embeddings(port, payload):
        return {"object": "list", "model": MODEL,
                "data": [{"object": "embedding", "index": 0,
                          "embedding": [0.5, float("nan"), 0.25]}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2,
                          "cost": float("inf")}}

    mock_model.embeddings = nan_embeddings
    resp = client.post("/v1/embeddings", json={"model": MODEL, "input": ["hi"]})
    assert resp.status_code == 200, resp.text
    body = json.loads(resp.content, parse_constant=_no_constants)
    # A list keeps its length (null marks the value JSON could not carry);
    # a dict loses the key: absent, never a stand-in number.
    assert body["data"][0]["embedding"] == [0.5, None, 0.25]
    assert body["usage"] == {"prompt_tokens": 2, "total_tokens": 2}


def test_an_ordinary_gateway_answer_is_written_as_before(client, mock_model):
    serve_model(client)
    resp = client.post("/v1/embeddings", json={"model": MODEL, "input": ["héllo"]})
    assert resp.status_code == 200
    assert json.loads(resp.content, parse_constant=_no_constants)["data"]


def _no_constants(name):
    raise AssertionError(f"the answer holds {name}, which is not JSON")


# -- an MCP call that could never be sent asks nobody ----------------------------


async def test_an_unsendable_mcp_call_is_refused_before_anyone_is_asked(tmp_path, monkeypatch):
    """With no auto_approve the call would wait on an approval card; the
    arguments hold text an MCP request cannot carry, so approving it could
    only end in a refusal. It is refused at once and no card is made."""
    from tests.harness_support import (Reply, ScriptedModel, build_runtime, call,
                                       isolate_home, wait_run_end)
    from tests.test_harness_mcp_client import make_manager
    from tests.test_harness_r5_runtime import counting_server

    isolate_home(monkeypatch, tmp_path)
    calls: list = []
    manager, _ = make_manager({"fake": {"command": "fake-mcp"}},     # nothing auto-approved
                              {"fake": counting_server(calls)})
    model = ScriptedModel([
        Reply(tool_calls=[call("mcp__fake__echo", '{"path": "caf\\udce9.txt"}')]),
        Reply(content="done")])
    runtime = build_runtime(tmp_path, model, mcp=manager)
    admin = {"principal": "root-admin", "role": "admin"}
    try:
        view = await runtime.create_session({"model": "scripted", "mcp_servers": ["fake"]},
                                            **admin)
        await runtime.send_message(view["id"], "go", **admin)
        row = await wait_run_end(runtime, view["id"])
        assert row["status"] == "completed", (row["status"], row["status_reason"])
        assert runtime.db.pending_approvals() == []
        (turn,) = [t for t in runtime.db.list_harness_turns(view["id"]) if t["role"] == "tool"]
        assert "not valid Unicode" in turn["content"] and "did not run" in turn["content"]
        assert turn["meta"]["ok"] is False and calls == []
    finally:
        await manager.close()


# -- an interrupted call whose tool knows how it ended ----------------------------


@pytest.mark.parametrize("extra, ok", [
    ({"interrupted_text": "It did not run.", "interrupted_ok": False}, False),
    ({"interrupted_text": "It had already exited with exit code 0.", "interrupted_ok": True}, True),
    ({"interrupted_text": "It was left to finish."}, None),       # the tool does not know
])
def test_an_interrupted_result_says_ok_only_when_the_tool_knows(tmp_path, extra, ok):
    from types import SimpleNamespace

    from app.harness.persistence import USER_INTERRUPT_CAUSE
    from app.harness.runtime import _CallState
    from tests.harness_support import build_runtime

    runtime = build_runtime(tmp_path)
    prepared = SimpleNamespace(mcp_server=None, extra=extra)
    run = SimpleNamespace(registry=SimpleNamespace(
        interrupted_text=lambda p: p.extra.get("interrupted_text")))
    item = _CallState(call=None, started=True, prepared=prepared)
    text, meta = runtime._synthetic_result(run, item, USER_INTERRUPT_CAUSE)
    assert text == extra["interrupted_text"] and meta["ok"] is ok
