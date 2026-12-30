"""v0.3.1: a local model that is answering is named, not hidden.

An Ollama or LM Studio model is listed on /v1/models only when
`include_local_engines` is on (docs/openai-proxy.md), and is routed by its
local: ref either way. That stays as it is. What changed is what the
gateway and the doctor SAY when a model is running locally and the request,
or the reader, does not know its ref.
"""

from __future__ import annotations

import httpx
import pytest

from app import doctor
from app.gateway_router import RouteError, no_model_served_message
from tests.test_gateway_router import FakeBrains, Fleet

QWEN = "local:ollama/qwen3:8b"


class CountingBrains(FakeBrains):
    def __init__(self, local=()):
        super().__init__(local=local)
        self.asked = 0

    async def local_brains(self):
        self.asked += 1
        return await super().local_brains()


def empty_fleet(brains) -> Fleet:
    return Fleet(brains=brains)          # no instance serves anything


@pytest.mark.asyncio
async def test_an_unknown_name_is_told_which_local_models_answer():
    """It used to read "Start a vllm-serve job on a connected instance
    first" while the model the caller wanted was running on this machine."""
    fleet = empty_fleet(CountingBrains(local=[QWEN]))
    with pytest.raises(RouteError) as refused:
        await fleet.gateway.plan("claude-sonnet-4-5")
    error = refused.value
    assert (error.status, error.code, error.kind) == (503, "no_model_served", "api_error")
    assert error.message == (
        "No model named 'claude-sonnet-4-5' is being served, and no GPU "
        "instance is serving one. Local models answering on this machine: "
        f"{QWEN}. Ask for one by that exact name, or start a vllm-serve job "
        "on a connected instance.")
    # Still a refusal: the local model is not guessed at (rule 5 is for
    # instances), and its own ref routes as before.
    plan = await fleet.gateway.plan(QWEN)
    assert [a.kind for a in plan.attempts] == ["local"]


@pytest.mark.asyncio
async def test_with_no_local_model_the_refusal_is_unchanged():
    fleet = empty_fleet(CountingBrains())
    with pytest.raises(RouteError) as refused:
        await fleet.gateway.plan("anything")
    assert refused.value.message == (
        "No model is being served. Start a vllm-serve job on a connected "
        "instance first.")
    assert refused.value.code == "no_model_served"


@pytest.mark.asyncio
async def test_a_request_that_routes_never_asks_the_local_engines():
    """The local engines are read only to word the refusal. A request an
    instance serves must not wait on an Ollama that is slow to answer."""
    brains = CountingBrains(local=[QWEN])
    fleet = Fleet({}, brains=brains)
    plan = await fleet.gateway.plan("claude-sonnet-4-5")     # rule 5: the only model
    assert [a.instance_id for a in plan.attempts] == ["i-a"]
    assert brains.asked == 0


def test_a_long_list_of_local_models_is_cut_and_says_so():
    refs = [f"local:ollama/m{i}" for i in range(8)]
    message = no_model_served_message("gpt-4o", refs)
    assert "local:ollama/m4 and 3 more." in message
    assert "local:ollama/m5" not in message


# -- the doctor ---------------------------------------------------------------------


def doctor_rows(*, listed: list[str], brains) -> list[str]:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={
                "object": "list", "data": [{"id": i, "object": "model"} for i in listed]})
        if request.url.path == "/brains":
            if brains is None:
                return httpx.Response(500, json={"detail": "boom"})
            return httpx.Response(200, json={"brains": brains})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test") as http:
        return doctor.check_gateway_and_harness(http, {})


def test_the_doctor_names_local_models_the_gateway_does_not_list():
    """It read "0 model(s) ready (start a GPU or local runner)" beside a
    local model an agent could already use."""
    rows = doctor_rows(listed=[], brains=[
        {"ref": QWEN, "ready": True},
        {"ref": "local:ollama/loading:1b", "ready": False},
        {"ref": "cli:claude", "ready": True},
    ])
    report = "\n".join(rows)
    assert "0 model(s) listed" in report
    assert f"1 local model(s) answering but not listed on /v1/models: {QWEN}" in report
    assert '"Show models on this computer to other programs"' in report
    assert "loading:1b" not in report and "cli:claude" not in report


def test_the_doctor_does_not_repeat_a_local_model_that_is_listed():
    rows = doctor_rows(listed=[QWEN], brains=[{"ref": QWEN, "ready": True}])
    assert len(rows) == 1 and f"1 model(s) listed ({QWEN})" in rows[0]


def test_the_doctor_says_nothing_about_local_models_it_could_not_read():
    """/brains failing is "unknown", which is not "no model is being served"."""
    rows = doctor_rows(listed=[], brains=None)
    assert len(rows) == 1 and "0 model(s) listed" in rows[0]
    assert "no model" not in "\n".join(rows)


def test_the_doctor_says_so_when_nothing_is_served_anywhere():
    rows = doctor_rows(listed=[], brains=[{"ref": "cli:claude", "ready": True}])
    assert rows[1] == ("  --    no model is being served: start a local model, "
                       "or serve one on a GPU")
