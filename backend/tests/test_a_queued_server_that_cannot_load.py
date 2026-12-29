"""A server that somebody queued by hand does not download its image for a model
that it cannot load (Phase 401)."""

from dataclasses import replace

import pytest

from tests.test_model_refused import BUNDLED, Hub, machine  # noqa: F401 - a fixture

DETR = {"model_type": "detr", "architectures": ["DetrForObjectDetection"]}
DRAFT = {"model_type": "qwen3", "architectures": ["DFlashDraftModel"]}


async def test_it_is_not_sent(machine):  # noqa: F811
    error, _ = await machine.serve(Hub(200, (200, DETR)))
    assert error.startswith("The job did not run: org/m cannot be served here")
    assert "DetrForObjectDetection" in error and not machine.sent


async def test_a_language_model_is(machine):  # noqa: F811
    await machine.serve(Hub(200), answer=(0, "", ""))
    assert machine.sent


async def test_the_model_it_speculates_with_is_no_server(machine):  # noqa: F811
    class Two(Hub):
        async def fetch(self, url, headers):
            if "draft" in url and url.endswith("config.json"):
                return 200, DRAFT
            return await super().fetch(url, headers)
    await machine.serve(Two(200), speculative_model="org/draft")
    assert machine.sent
    error, _ = await machine.serve(Hub(200, (200, DRAFT)))
    assert "speculative_model" in error


@pytest.mark.parametrize("hub", [Hub(503), None])
async def test_nor_without_an_answer_from_huggingface(machine, hub):  # noqa: F811
    await machine.serve(hub)
    assert machine.sent


@pytest.mark.parametrize("name, values, judged", [
    ("vllm-serve", {}, True),
    ("sglang-cluster", {}, True),
    ("my-vllm", {}, False),                                 # it can have another image
    ("vllm-serve", {"allow_remote_code": True}, False),     # the repo can bring the code
    ("vllm-serve", {"model_id": "/data/models/mine"}, False)])
async def test_which_servers_are_judged(machine, name, values, judged):  # noqa: F811
    machine.dispatcher._model_lookup = Hub(200, (200, DETR)).inspect
    said = await machine.dispatcher._no_model_for_it(
        replace(BUNDLED["vllm-serve"], name=name), {"model_id": "org/m", **values})
    assert bool(said) is judged
