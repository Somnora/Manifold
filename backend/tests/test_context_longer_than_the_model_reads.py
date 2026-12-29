"""A server is not started with more context than its model reads (Phase 403). vLLM
and SGLang end at their start then, and the templates ask for 32,768 tokens: Phi-4
reads 16,384 and Gemma 2 reads 8,192."""

import pytest

from app.hf_lookup import parse_model_metadata
from app.model_compiler import PlanRequest, compile_serving_plan, has_to_start_with
from tests.test_model_compiler import meta, option
from tests.test_model_refused import CONFIG, Hub, machine  # noqa: F401


def reads(config: dict, **api) -> int | None:
    return parse_model_metadata("org/m", api, config)["reads_at_most"]


@pytest.mark.parametrize("config, longest", [
    ({"max_position_embeddings": 16384}, 16384),
    ({"max_position_embeddings": 131072, "seq_length": 8192}, 8192),
    ({"max_position_embeddings": 8192, "model_max_length": 131072}, 131072),    # Command R
    ({"max_target_positions": 448, "max_source_positions": 1500}, 448),         # Whisper
    ({"text_config": {"max_position_embeddings": 40960}, "seq_length": 577}, 40960),
    ({"max_position_embeddings": 16384,
      "rope_scaling": {"type": "linear", "factor": 4.0}}, 65536),               # DeepSeek Coder
    ({"max_position_embeddings": 131072,
      "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, 131072),
    ({"max_position_embeddings": 131072, "model_type": "gemma3_text",
      "rope_scaling": {"rope_type": "linear", "factor": 8.0}}, 131072),
    ({"max_position_embeddings": 4096, "rope_parameters": {
        "full_attention": {"rope_type": "linear", "factor": 2.0},
        "sliding_attention": {"rope_type": "default"}}}, 8192),
    ({"max_position_embeddings": 4096, "rope_scaling": {"type": "linear", "factor": None}},
     4096),
    ({"model_type": "falcon"}, None)])
def test_how_much_a_model_reads(config, longest):
    assert reads(config) == longest


def start(gives="text", longest=8192, engine="vllm", **values):
    return has_to_start_with({"gives": gives, "reads_at_most": longest}, engine,
                             {"max_context": 32768, "enable_prefix_caching": True, **values})


def test_what_a_server_starts_with_instead():
    assert start() == {"max_context": 8192}
    assert start(engine="sglang") == {"max_context": 8192}
    assert start(longest=32768) == start(longest=None) == start(max_context=4096) == {}
    assert start(max_context=-1) == {}
    vectors = {"max_context": -1, "enable_prefix_caching": False}
    assert start("embeddings") == start("scores", None) == vectors
    assert start("embeddings", max_context=512, enable_prefix_caching=False) == {}
    assert start("embeddings", engine="sglang") == {"max_context": 8192}


def config(**values) -> Hub:
    return Hub(200, (200, {**CONFIG, **values}))


async def test_the_job_starts_with_what_the_model_reads(machine):  # noqa: F811
    await machine.serve(config(max_position_embeddings=16384))
    task = machine.db.list_tasks()[0]
    assert " 16384 8080 " in machine.sent[0] and "32768" not in machine.sent[0]
    assert task["parameters"] == {"model_id": "org/m", "max_context": 16384}
    assert ("org/m reads at most 16384 tokens: started with max_context=16384 instead "
            "of 32768") in str(machine.db.get_task_logs(task["id"]))


@pytest.mark.parametrize("hub, values", [
    (config(max_position_embeddings=131072), {}), (config(), {}), (Hub(503), {}), (None, {}),
    (config(max_position_embeddings=16384), {"max_context": 8192})])
async def test_everything_else_is_left_alone(machine, hub, values):  # noqa: F811
    await machine.serve(hub, **values)
    task = machine.db.list_tasks()[0]
    assert task["parameters"] == {"model_id": "org/m", **values}
    assert f" {values.get('max_context', 32768)} 8080 " in machine.sent[0]


def test_a_plan_goes_by_the_same_length():
    """Command R: 8,192 positions, and a `model_max_length` that vLLM goes by."""
    model = {**meta("Qwen/Qwen3-8B"), "max_position_embeddings": 8192}
    asked = PlanRequest(model_id="Qwen/Qwen3-8B", workload="chat", target_context=32768)

    def context(**said):
        return compile_serving_plan({**model, **said}, asked, [option()])[
            "parameters"]["max_context"]
    assert context(reads_at_most=131072) == 32768
    assert context(reads_at_most=4096) == 4096
