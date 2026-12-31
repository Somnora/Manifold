"""Phase 374: a model server that was queued without a parser of its model's
family says so. Before, its thoughts stood in every answer and its tool calls
arrived as plain text, and nothing named the cause."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.dispatcher import agent_readiness_probe, coerce_parameters
from app.model_client import MockModelClient
from app.engine_options import unknown_parser
from app.model_compiler import FALLBACK_RECIPE, RECIPES, parser_advice
from app.templates import load_templates
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run
from tests.test_chat_tools import chat, tooled_client
from tests.test_harness_tools import op, ops   # noqa: F401 (ops is a fixture)
from tests.test_model_deploy import connected, deploy_client, serving_status
from tests.test_parallel_dispatch import wait_task

TEMPLATES, _ = load_templates(Path(__file__).resolve().parents[2] / "templates")
QWEN = {"model_id": "Qwen/Qwen3-8B"}


def advice(template, **parameters):
    template = TEMPLATES[template]
    said = parser_advice(template, parameters)
    # The parameters as they were given, or with the template's own filled in.
    assert said == parser_advice(template, coerce_parameters(template, parameters))
    return said.get("advice")


def test_what_a_server_lacks_is_named():
    assert advice("vllm-serve", **QWEN) == (
        "Going by its name, Qwen/Qwen3-8B needs reasoning_parser=qwen3, and this job "
        "was queued without: its thoughts can stand in its answers. To change that, "
        "end the job and queue it again with this parser.")
    both = advice("vllm-serve", model_id="Qwen/Qwen3.6-27B-FP8")
    assert "needs reasoning_parser=qwen3 and tool_call_parser=qwen3_coder" in both
    assert "queue it again with both" in both
    # SGLang has its own names, and no parser at all by default.
    assert "tool_call_parser=qwen," in advice("sglang-serve", **QWEN)


def test_a_server_that_needs_the_code_from_the_repo_is_named():
    """Phase 384: it stops while it starts."""
    qwen4 = {"model_id": "Qwen/Qwen4-35B-A3B-FP8", "tool_call_parser": "qwen4",
             "reasoning_parser": "qwen4"}
    said = advice("vllm-serve", **qwen4)
    assert "needs allow_remote_code=true" in said and "policy.yaml" in said
    assert "tool_call_parser" not in said
    assert advice("vllm-serve", **qwen4, allow_remote_code=True) is None
    kimi = {"tool_call_parser": "kimi_k2", "reasoning_parser": "kimi_k2"}
    assert advice("vllm-serve", model_id="moonshotai/Kimi-K2.7-Code", **kimi) is None
    assert "allow_remote_code" in advice(
        "vllm-serve", model_id="moonshotai/Kimi-K2-Thinking", **kimi)


@pytest.mark.parametrize("template, name, given, right", [
    ("vllm-serve", "reasoning_parser", "deepseek-r1", "deepseek_r1"),       # as SGLang does
    ("sglang-serve", "reasoning_parser", "deepseek_r1", "deepseek-r1"),     # as vLLM does
    ("vllm-serve", "tool_call_parser", "Qwen3-Coder", "qwen3_coder"),
])
def test_a_parser_in_the_spelling_of_the_other_engine_is_named(template, name, given, right):
    """Phase 554. The engine takes only its own spelling and stops, on a machine
    that is paid for by then."""
    said = advice(template, model_id="somebody/something-7b", **{name: given})
    assert f"writes {name}={given} as {right}, and" in said
    assert advice(template, model_id="somebody/something-7b", **{name: right}) is None


@pytest.mark.parametrize("template, model, name, given, told", [
    # SGLang's name for Llama's calls, and one that no engine has.
    ("vllm-serve", "somebody/something-7b", "tool_call_parser", "llama3",
     "Names like it are llama3_json"),
    ("vllm-serve", "meta-llama/Llama-3.1-8B-Instruct", "tool_call_parser", "llama3",
     "needs tool_call_parser=llama3_json. Unless"),
    ("sglang-serve", "somebody/something-7b", "tool_call_parser", "llama3_json",
     "Names like it are llama3"),
    ("vllm-serve", "Qwen/Qwen3-8B", "reasoning_parser", "qwen9",
     "needs reasoning_parser=qwen3. Unless"),
    ("vllm-serve", "somebody/something-7b", "tool_call_parser", "xxxxxxxx",
     "stops while it starts. Unless you know that the image has it"),
])
def test_a_parser_that_the_engine_does_not_have_is_named(template, model, name, given, told):
    """Phase 616. It is not refused: a newer image can have it."""
    said = advice(template, model_id=model, **{name: given})
    assert f" has no {name} called {given}, and a server" in said and told in said


def test_every_parser_that_we_give_is_known_there():
    """Otherwise a deployment would be told that its own parser is wrong."""
    for recipe in (*RECIPES, FALLBACK_RECIPE):
        for engine in ("vllm", "sglang"):
            for name in ("tool", "reasoning"):
                ours = getattr(recipe, f"{engine}_{name}_parser")
                kind = "tool_call_parser" if name == "tool" else "reasoning_parser"
                assert not ours or not unknown_parser(engine, kind, ours), (engine, ours)
    for renamed in ("qwen25", "glm45", "auto"):
        assert unknown_parser("sglang", "tool_call_parser", renamed) is None


@pytest.mark.parametrize("template, parameters", [
    ("vllm-serve", {**QWEN, "reasoning_parser": "qwen3"}),
    ("vllm-serve", {**QWEN, "reasoning_parser": "deepseek_r1"}),    # a choice
    ("vllm-serve", {**QWEN, "extra_args": "--reasoning-parser qwen3"}),
    ("vllm-serve", {"model_id": "Qwen/Qwen3-4B-Instruct-2507"}),    # does not think
    ("vllm-serve", {"model_id": "somebody/something-7b"}),          # no family we know
    ("vllm-serve", {"model_id": "/data/models/qwen3-tagger"}),      # somebody's own
    ("gpu-smoke", {}),
])
def test_nothing_is_said_without_a_reason(template, parameters):
    assert advice(template, **parameters) is None


def test_who_queues_a_server_and_who_looks_at_it_are_told(tmp_path):
    with deploy_client(tmp_path, model=MockModelClient("Qwen/Qwen3-8B")) as client:
        iid = connected(client)
        queued = client.post("/tasks", json={
            "template": "vllm-serve", "parameters": QWEN, "target_instance_id": iid}).json()
        assert "reasoning_parser=qwen3" in queued["advice"]
        wait_task(client, queued["task"]["id"], ("running",))
        assert serving_status(client, iid)["advice"] == queued["advice"]


def test_a_deployment_has_its_parsers_and_no_advice(tmp_path):
    with deploy_client(tmp_path, model=MockModelClient("Qwen/Qwen3-8B")) as client:
        iid = connected(client)
        task = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p"}).json()["task"]
        wait_task(client, task["id"], ("running",))
        status = serving_status(client, iid)
        assert status["serving"] is True and "advice" not in status


RUN = json.dumps({"action": "run_job", "args": {
    "template": "vllm-serve", "parameters": {**QWEN, "port": 8090}}})


def test_the_chat_is_told(tmp_path):
    client, model = tooled_client(tmp_path, [RUN, "It is queued."])
    with client:
        assert chat(client, "i", "serve it")[0]["tool"]["ok"] is True
    assert "reasoning_parser=qwen3" in model.requests[-1]["payload"]["messages"][-1]["content"]


def test_autopilot_is_told(tmp_path, mock_client, mock_storage, mock_sidecar):
    brain = ScriptedBrain([RUN, '{"action": "done", "args": {"summary": "queued"}}'])
    with TestClient(build_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                              brain)) as client:
        iid = make_brain_instance(client)
        run = client.post("/autopilot/runs", json={
            "goal": "serve it", "brain_instance_id": iid, "approve_actions": []}).json()
        result = wait_run(client, run["run"]["id"])["steps"][0]["result"]
        assert result["task"]["status"] == "queued"
        assert "reasoning_parser=qwen3" in result["advice"]


async def test_an_agent_session_is_told(ops):   # noqa: F811
    _, out = await op(ops, "run_job", {"template": "vllm-serve", "parameters": QWEN})
    assert "reasoning_parser=qwen3" in json.loads(out.text)["advice"]


async def test_a_thought_with_only_its_closing_tag_is_seen():
    """What a model writes that gets the opening tag in its prompt."""
    class Model:
        async def chat_completion(self, port, payload):
            return {"choices": [{"message": {"content": "The tool, then.</think>It is noon."}}]}

    seen = await agent_readiness_probe(Model(), 8000, {"data": [{"id": "m"}]},
                                       timeout=5, max_tokens=64)
    assert seen["reasoning_inline"] is True
