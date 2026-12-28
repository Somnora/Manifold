"""A model that HuggingFace does not give to our token is not paid for (Phase
314). Llama and Gemma are gated: without their license a machine was launched,
the image was downloaded, and the server ended at its start."""

import pytest

from app import volumes
from app.hf_lookup import ModelInspector
from app.templates import load_templates
from tests import test_premerge_dispatcher as whole
from tests.test_cancel import LocalNode, needs_a_shell
from tests.test_model_deploy import deploy_client
from tests.test_template_values import REPO

BUNDLED = load_templates(REPO / "templates")[0]
API = {"sha": "a" * 40, "gated": "manual", "siblings": [], "safetensors": {
    "total": 8_000_000_000, "parameters": {"BF16": 8_000_000_000}}}
CONFIG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}


class Hub:
    """HuggingFace with one answer for the repo and one for its config.json."""

    def __init__(self, api, config=(200, CONFIG), gated="manual"):
        self.api, self.config, self.gated, self.asked = api, config, gated, 0
        self.now = 0.0
        self.inspect = ModelInspector(fetch=self.fetch, clock=lambda: self.now).inspect

    async def fetch(self, url, headers):
        self.asked += 1
        if url.endswith("config.json"):
            return self.config
        return (self.api, {**API, "gated": self.gated} if self.api == 200 else None)


@pytest.mark.parametrize("hub, token, said", [
    (Hub(200, (401, None)), "", "is gated, and no HF_TOKEN is configured: accept its license at "
                                "https://huggingface.co/org/m"),
    (Hub(200, (403, None)), "hf_x", "is gated, and HF_TOKEN has no access to it"),
    (Hub(200, (403, None), gated=False), "", "HuggingFace refuses the files of org/m"),
    (Hub(401), "", "there is no such repo, or it is private"),
    (Hub(404), "hf_x", "no such model on HuggingFace"),
    # Nobody said no.
    (Hub(200), "hf_x", None),
    (Hub(200, (404, None)), "", None),          # a GGUF repo has none
    (Hub(200, (500, None)), "", None),
    (Hub(429), "", None),
    (Hub(503), "", None),
])
async def test_who_is_refused(hub, token, said):
    refused = (await hub.inspect("org/m", token))["refused"]
    assert refused is None if said is None else said in refused


async def test_an_accepted_license_counts_soon():
    hub = Hub(200, (403, None))
    assert (await hub.inspect("org/m", "hf_x"))["refused"]
    hub.config = (200, CONFIG)
    hub.now = 11.0
    assert (await hub.inspect("org/m", "hf_x"))["refused"] is None


@pytest.mark.parametrize("named", [{}, {"instance_type": "gpu_1x_a100_sxm4",
                                        "region": "us-east-1"}])
@pytest.mark.parametrize("hub", [Hub(200, (401, None)), Hub(401)])
def test_no_machine_is_launched_for_it(tmp_path, hub, named):
    """Also on a machine that the caller names, which counts as their choice
    when only the size is unknown."""
    ask = {"model_id": "org/Some-8B", "auto_launch": True, "purpose": "x", **named}
    with deploy_client(tmp_path, inspector=hub.inspect) as client:
        said = client.post("/models/deploy", json=ask)
        assert said.status_code == 409 and "not deployable" in said.json()["detail"], said.text
        assert "HF_TOKEN" in said.json()["detail"]
        assert client.get("/launches").json()["launches"] == []


def test_nor_for_a_plan_that_was_made_before(tmp_path):
    hub = Hub(200)
    with deploy_client(tmp_path, inspector=hub.inspect) as client:
        plan = client.post("/models/plan", json={"model_id": "org/Some-8B"}).json()
        assert plan["deployable"], plan["warnings"]
        hub.config, hub.now = (403, None), 1000.0
        said = client.post("/models/deploy", json={
            "plan": plan, "auto_launch": True, "purpose": "x"})
        assert said.status_code == 409 and "org/Some-8B is gated" in said.json()["detail"]
        assert client.get("/launches").json()["launches"] == []


@pytest.fixture
def machine(tmp_path, db, monkeypatch):
    rig = whole.Rig(tmp_path, db, BUNDLED)
    rig.sent = []

    async def stream(conn, command, task_id):
        rig.sent.append(command)
        return 0, "", ""
    monkeypatch.setattr(rig.dispatcher, "_stream_run", stream)
    rig.dispatcher._gpu_ready.add("i-1")

    async def serve(hub, answer=(0, "", ""), **values):
        rig.dispatcher._model_lookup = hub and hub.inspect
        rig.launch("i-1", filesystem="fs")
        conn = rig.connect("i-1", [answer])
        job = rig.queue.enqueue(template="vllm-serve", parameters={"model_id": "org/m", **values})
        await rig.dispatcher._run_task(rig.queue.get(job), "i-1", conn)
        return rig.queue.get(job)["error"] or "", conn.commands
    rig.serve = serve
    return rig


async def test_a_server_is_not_sent_for_it(machine):
    error, asked = await machine.serve(Hub(200, (401, None)))
    assert error.startswith("The job did not run: org/m is gated") and not machine.sent
    assert "/lambda/nfs/fs/cache/huggingface" in asked[-1]


async def test_the_model_it_speculates_with_counts_too(machine):
    class Two(Hub):
        async def fetch(self, url, headers):
            return (401, None) if "draft" in url else await super().fetch(url, headers)
    error, _ = await machine.serve(Two(200), speculative_model="org/draft")
    assert "org/draft cannot be downloaded" in error and not machine.sent


@pytest.mark.parametrize("named, sent", [("org/m", False), ("large-v3", True)])
async def test_a_model_beside_the_choices_counts_too(machine, named, sent):
    """Whisper has names of its own, which are no repos (Phase 323)."""
    hub = Hub(404)
    machine.dispatcher._model_lookup = hub.inspect
    machine.launch("i-1", filesystem="fs")
    conn = machine.connect("i-1", [(0, "", "")])
    job = machine.queue.enqueue(template="whisper-batch", parameters={
        "input_dir": "inbox", "model_size": named, "language": "auto"})
    await machine.dispatcher._run_task(machine.queue.get(job), "i-1", conn)
    said = machine.queue.get(job)["error"] or ""
    assert ("no such model on HuggingFace" in said) is not sent
    assert bool(machine.sent) is sent and bool(hub.asked) is not sent


@pytest.mark.parametrize("hub, answer", [
    (Hub(200, (401, None)), (0, "/lambda/nfs/fs/cache/huggingface/hub/models--org--m\n", "")),
    (Hub(200), (0, "", "")),
    (Hub(503), (0, "", "")),
    (None, (0, "", "")),
], ids=["it has the files already", "it may", "nobody can tell", "nobody to ask"])
async def test_a_server_is_sent(machine, hub, answer):
    error, _ = await machine.serve(hub, answer)
    assert "did not run" not in error and len(machine.sent) == 1


@needs_a_shell
@pytest.mark.parametrize("there, found", [
    (None, False), ("hub/models--org--other", False), ("hub/models--Org--M", True),
    ("org_m-Q4.gguf", True), ("token/of its own", True)])
async def test_the_cache_is_looked_through(tmp_path, monkeypatch, there, found):
    import os

    from app.needs_files import cached_command
    monkeypatch.setattr(volumes, "MOUNT_ROOT", str(tmp_path))
    if there:
        (tmp_path / "it's" / there).mkdir(parents=True)
    node = LocalNode(dict(os.environ))
    _, out, _ = await node.run(cached_command("org/m", [str(tmp_path / "it's"), "/not/there"]))
    assert bool(out.strip()) is found
