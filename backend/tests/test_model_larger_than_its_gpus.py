"""A server whose model is larger than the GPUs it uses is not sent (Phase 402). It
ended while it loaded, after the whole model had been downloaded."""

import pytest

from app.model_compiler import least_on_gpu_gb
from tests.test_model_refused import API, BUNDLED, CONFIG, Hub, machine  # noqa: F401

A10, H100 = "23028", "81559"


class Sized(Hub):
    """A repo with so many billion parameters, stored as this type."""

    def __init__(self, billions, dtype="BF16", **config):
        super().__init__(200, (200, {**CONFIG, **config}), gated=False)
        self.counted = {"total": billions * 10**9, "parameters": {dtype: billions * 10**9}}

    async def fetch(self, url, headers):
        status, found = await super().fetch(url, headers)
        return status, ({**API, "gated": False, "safetensors": self.counted}
                        if not url.endswith("config.json") else found)


def cards(kind, count=1):
    return 0, f"{kind}\n" * count, ""


@pytest.mark.parametrize("billions, gpus, values, hint", [
    (32, cards(A10), {}, "a machine with more GPU memory"),
    (14, cards(A10), {}, "a machine with more GPU memory"),
    (70, cards(H100, 8), {}, "This machine has 8 of them: queue it again with "
                             "tensor_parallel=2"),
    (85, cards(H100, 8), {}, "tensor_parallel=4"),              # on 2 no room to answer
    (85, cards(H100, 2), {}, "a machine with more GPU memory"),
    (85, cards(H100, 4), {"data_parallel": 2}, "a machine with more GPU memory")])
async def test_it_is_not_sent(machine, billions, gpus, values, hint):  # noqa: F811
    error, _ = await machine.serve(Sized(billions), gpus, **values)
    assert error.startswith("The job did not run: the weights of org/m take at least")
    assert hint in error and not machine.sent


@pytest.mark.parametrize("hub, gpus, values", [
    (Sized(8), cards(A10), {}),
    (Sized(12), cards(A10), {}),                                # tight, and vLLM decides
    (Sized(70), cards(H100, 4), {"tensor_parallel": 4}),
    (Sized(14, "F32"), cards(H100), {}),                        # loaded as 16 bit
    (Sized(40, "F32"), cards(H100), {}),
    (Sized(32), cards(A10), {"extra_args": "--quantization fp8"}),
    (Sized(32), cards(A10), {"extra_args": "--cpu-offload-gb 60"}),
    (Sized(32), cards("[N/A]"), {}),                            # nobody can tell
    (Sized(32), (0, "", ""), {}),
    (Sized(32), (127, "", "nvidia-smi: not found"), {}),
    (Sized(32, architectures=["Qwen3OmniMoeForConditionalGeneration"]), cards(A10), {}),
    (None, cards(A10), {})])
async def test_it_is_sent_when_it_can_fit(machine, hub, gpus, values):  # noqa: F811
    error, _ = await machine.serve(hub, gpus, **values)
    assert machine.sent, error


@pytest.mark.parametrize("name", ["llamacpp-serve", "vllm-cluster", "my-vllm"])
async def test_which_servers_are_not_judged(machine, name):  # noqa: F811
    """llama.cpp leaves in ordinary memory what does not fit, a cluster has the GPUs
    of its other machines, and a template of one's own can do anything."""
    from dataclasses import replace
    machine.dispatcher._model_lookup = Sized(70).inspect
    conn = machine.connect("i-1", [cards(A10)])
    template = replace(BUNDLED["vllm-serve"], name=name)
    assert await machine.dispatcher._larger_than_its_gpus(
        conn, template, {"model_id": "org/m"}) is None
    assert conn.commands == []


@pytest.mark.parametrize("model, least", [
    ({"weights_gb": 100.0, "params_b": 50.0}, 95.0),
    ({"weights_gb": 200.0, "params_b": 50.0}, 95.0),
    ({"weights_gb": 25.0, "params_b": 50.0}, 23.75),
    ({"weights_gb": 100.0, "params_b": 50.0, "ngram_tables_gb": 40.0}, 57.0),
    ({"weights_gb": 100.0, "params_b": None}, None),            # it could be 32 bit
    ({"weights_gb": None, "params_b": 50.0}, None),
    ({"weights_gb": 5.0, "params_b": 8.0, "is_gguf": True}, None), ({}, None)])
def test_what_the_weights_take_at_least(model, least):
    assert least_on_gpu_gb(model, "vllm") == (least and pytest.approx(least))
