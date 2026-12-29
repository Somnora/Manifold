"""A vLLM server whose context does not fit beside its model takes as much as fits
(Phase 404). vLLM ends at its start then: a 9B model with the 32,768 tokens of the template
on a card with 24 GB, or an 8B model that was asked to read 131,072."""

import pytest

from app.model_compiler import too_much_context
from tests.test_model_larger_than_its_gpus import A10, H100, Sized, cards
from tests.test_model_refused import Hub, machine  # noqa: F401

QWEN3_8B = {"num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "hidden_size": 4096, "max_position_embeddings": 40960}


def nine(**config) -> Sized:
    return Sized(9, **{**QWEN3_8B, **config})


def started_with(machine) -> str:  # noqa: F811
    words = machine.sent[0].split()
    return words[words.index("org/m") + 1]


@pytest.mark.parametrize("values", [{}, {"max_context": 30000}])
async def test_as_much_as_fits(machine, values):  # noqa: F811
    await machine.serve(nine(), cards(A10), **values)
    task, asked = machine.db.list_tasks()[0], values.get("max_context", 32768)
    assert started_with(machine) == "-1"
    assert task["parameters"] == {"model_id": "org/m", "max_context": -1}
    assert (f"org/m leaves too little GPU memory for {asked} tokens by our arithmetic, so "
            f"vLLM takes as many as fit: started with max_context=-1 instead of {asked}"
            ) in str(machine.db.get_task_logs(task["id"]))


@pytest.mark.parametrize("hub, gpus, values, tokens", [
    (nine(), cards(H100), {}, "32768"),
    (nine(), cards(A10), {"max_context": 8192}, "8192"),
    (nine(max_position_embeddings=8192), cards(A10), {}, "8192"),       # what it reads fits
    (nine(max_position_embeddings=30000), cards(A10), {}, "-1"),        # and here it does not
    (nine(), cards(A10, 2), {"tensor_parallel": 2}, "32768"),
    (nine(), cards(A10), {"kv_cache_dtype": "fp8"}, "32768"),
    (nine(), cards(H100), {"extra_args": "--gpu-memory-utilization 0.25"}, "-1"),
    (nine(), cards(A10), {"extra_args": "--quantization fp8"}, "32768"),    # nobody can tell
    (nine(), cards("[N/A]"), {}, "32768"),
    (nine(), (127, "", "nvidia-smi: not found"), {}, "32768"),
    (Sized(9), cards(A10), {}, "-1"),                                   # estimated from its size
    (Sized(8, **QWEN3_8B), cards(A10), {}, "32768"),
    (Sized(8, **{**QWEN3_8B, "max_position_embeddings": 131072}), cards(A10),
     {"max_context": 131072}, "-1"),
    (Hub(503), cards(A10), {}, "32768"), (None, cards(A10), {}, "32768")])
async def test_when_it_is_changed(machine, hub, gpus, values, tokens):  # noqa: F811
    error, _ = await machine.serve(hub, gpus, **values)
    assert machine.sent, error
    assert started_with(machine) == tokens


async def test_sglang_keeps_the_number(machine):  # noqa: F811
    """It starts with less room than one conversation takes and shortens requests."""
    from tests.test_model_refused import BUNDLED
    machine.dispatcher._model_lookup = nine().inspect
    conn = machine.connect("i-1", [cards(A10)])
    asked = {"model_id": "org/m"}
    assert await machine.dispatcher._as_the_model_needs(
        conn, {"id": "t", "parameters": asked}, BUNDLED["sglang-serve"], asked) == asked
    assert conn.commands == []


def test_the_tables_that_stay_in_ordinary_memory_are_not_counted():
    model = {"weights_gb": 60.0, "ngram_tables_gb": 41.0, "num_hidden_layers": 36,
             "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128}
    assert not too_much_context(model, {"max_context": 32768}, 40.0)
    assert too_much_context({**model, "ngram_tables_gb": None}, {"max_context": 32768}, 40.0)
