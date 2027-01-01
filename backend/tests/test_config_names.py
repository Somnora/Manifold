"""What a training's config names is looked for as well (Phase 315): its dataset
on the filesystem, and its base model on HuggingFace. Both were found missing
after the largest of our images had been downloaded."""

import dataclasses

import pytest

from app import needs_files, volumes
from app.templates import load_templates
from tests import test_premerge_dispatcher as whole
from tests.test_model_refused import Hub
from tests.test_template_values import REPO

BUNDLED = load_templates(REPO / "templates")[0]
AXOLOTL, TAO = BUNDLED["axolotl-finetune"], BUNDLED["tao-train"]
CONFIG = """base_model: org/m
datasets:
  - path: /data/synthesized/kept-a.jsonl
    type: chat_template
  # - path: /data/synthesized/an-old-one.jsonl
output_dir: /data/output/x
"""


@pytest.mark.parametrize("template, text, named", [
    (AXOLOTL, CONFIG, (["synthesized/kept-a.jsonl"], "org/m")),
    (TAO, "dataset: {train: {images_dir: /data/datasets/coco/train}}\nresults_dir: /data/output/x",
     (["datasets/coco/train"], "")),
    (AXOLOTL, "a: &x [/data/datasets/d]\nb: [*x, *x]\nc: *x", (["datasets/d"], "")),
    # The program finds these itself.
    (AXOLOTL, "a: /data/datasets/*.jsonl\nb: '/data/datasets/{x}'\nc: /data/datasets/${x}",
     ([], "")),
    (AXOLOTL, "a: /data/datasets/../../x", ([], "")),
    (AXOLOTL, "base_model: [a]\n", ([], "")),
    (AXOLOTL, "a: [", ([], "")),
    (AXOLOTL, "just text", ([], "")),
    (AXOLOTL, "", ([], "")),
])
def test_what_a_config_names(template, text, named):
    assert needs_files.named_in(text, template) == named


def test_an_anchor_in_itself_ends():
    assert needs_files.named_in("&x [*x, /data/datasets/d]", AXOLOTL) == (["datasets/d"], "")


@pytest.fixture
def machine(tmp_path, db, monkeypatch):
    monkeypatch.setattr(needs_files, "LOOK_AGAIN", ())
    rig = whole.Rig(tmp_path, db, BUNDLED)
    rig.sent, rig.missing, rig.cached, rig.config = [], "", "", CONFIG

    async def stream(conn, command, task_id):
        rig.sent.append(command)
        return 0, "", ""
    monkeypatch.setattr(rig.dispatcher, "_stream_run", stream)
    rig.dispatcher._gpu_ready.add("i-1")
    rig.launch("i-1", filesystem="fs")
    conn = rig.connect("i-1")

    async def run(command, **_):
        if command.startswith("head "):
            return 0, rig.config, ""
        if "LC_ALL=C ls -d" in command and rig.missing and rig.missing in command:
            return 66, f"{volumes.mount_path('fs')}/{rig.missing}\nkept-b.jsonl\n", ""
        return 0, rig.cached if command.startswith("for d in") else "", ""
    conn.run = run

    async def train(hub=None, token=""):
        rig.dispatcher._model_lookup = hub and hub.inspect
        rig.dispatcher.settings = dataclasses.replace(rig.settings, hf_token=token)
        job = rig.queue.enqueue(template="axolotl-finetune", parameters={
            "config_path": "a.yaml", "output_dir": "x"})
        await rig.dispatcher._run_task(rig.queue.get(job), "i-1", conn)
        return rig.queue.get(job)["error"] or ""
    rig.train = train
    return rig


async def test_a_training_without_its_dataset_is_not_sent(machine):
    machine.missing = "synthesized/kept-a.jsonl"
    assert await machine.train() == (
        "The job did not run: synthesized/kept-a.jsonl is not on fs. What is in "
        "synthesized: kept-b.jsonl. It is named in configs/a.yaml.")
    assert not machine.sent


class ForOurToken(Hub):
    """Gated, and our token has access."""
    async def fetch(self, url, headers):
        self.config = (200, {"model_type": "llama"}) if headers else (401, None)
        return await super().fetch(url, headers)


@pytest.mark.parametrize("hub, token, said", [
    (Hub(200, (401, None)), "", "org/m is gated, and no HF_TOKEN is configured"),
    (Hub(200, (401, None)), "hf_x", "org/m is gated, and HF_TOKEN has no access to it"),
    (ForOurToken(200), "hf_x", "did not run: org/m needs a HuggingFace token. axolotl-finetune"),
])
async def test_a_training_is_not_given_the_token(machine, hub, token, said):
    error = await machine.train(hub, token)
    assert said in error and not machine.sent
    assert error.endswith("axolotl-finetune is not given your token; a copy of it with "
                          "secret_env: [HF_TOKEN] is. It is named in configs/a.yaml.")


async def test_a_base_model_that_does_not_exist(machine):
    error = await machine.train(Hub(401), "hf_x")
    assert "org/m cannot be downloaded" in error and "secret_env" not in error


@pytest.mark.parametrize("link, write", [
    ("https://huggingface.co/org/m", "Write org/m"),
    ("hf.co/org/m/tree/main", "Write org/m"),
    ("https://example.com/org/m", "owner/name")])
async def test_a_link_is_not_the_name_of_a_model(machine, link, write):
    """Phase 612: HuggingFace was asked about a model of that name, which nobody could
    answer, and Axolotl ended with it after its image was there."""
    machine.config = CONFIG.replace("org/m", link, 1)
    error = await machine.train(Hub(200))
    assert error.startswith("The job did not run: base_model is a link, and ")
    assert write in error and error.endswith("It is named in configs/a.yaml.")
    assert not machine.sent


async def test_a_training_is_sent(machine):
    assert "did not run" not in await machine.train(Hub(200))
    machine.cached = "token\n"          # someone logged in there
    assert "did not run" not in await machine.train(Hub(200, (401, None)))
    assert len(machine.sent) == 2
