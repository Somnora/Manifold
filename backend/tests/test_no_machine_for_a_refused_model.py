"""No machine is rented only for a job whose model HuggingFace does not give it (Phase
655). Llama and Gemma are gated, and no training job gets our token: the machine booted
for a quarter of an hour before anybody said so."""

from types import SimpleNamespace

import pytest

from app import needs_models, own_machine
from app.connections import ConnectionState
from app.job_files import JobFiles
from app.orchestrator import LaunchRejected
from app.own_models import NoKeys
from tests.test_model_refused import Hub
from tests.test_no_machine_without_the_files import (FS, OWN, TEMPLATES, TRAIN, had, looks,
                                                     stored)

CONFIG = b"base_model: org/m\ndatasets:\n  - path: /data/datasets/rows.jsonl\n"
LINK = CONFIG.replace(b"org/m", b"https://huggingface.co/org/m")
ROWS = {"datasets__rows.jsonl": ""}
TRAINING = TEMPLATES["axolotl-finetune"]
GATED = ("org/m is gated, and no HF_TOKEN is configured: accept its license at "
         "https://huggingface.co/org/m")


def gated():
    return Hub(200, (401, None))


async def why(files, parameters=TRAIN, *, template="axolotl-finetune", brings=()):
    return await files.not_there(TEMPLATES[template], parameters, FS, list(brings))


async def test_the_model_that_a_config_names(orchestrator):
    said = await why(looks(orchestrator, stored(CONFIG, **ROWS), model_lookup=gated().inspect))
    assert said.startswith(GATED)
    assert "axolotl-finetune is not given your token; a copy of it" in said
    assert said.endswith(". It is named in configs/support.yaml.")
    free = looks(orchestrator, stored(CONFIG, **ROWS), model_lookup=Hub(200).inspect)
    assert await why(free) is None


@pytest.mark.parametrize("template, parameters", [
    ("lora-merge", {"adapter_dir": "lora", "base_model": "org/m", "output_name": "x"}),
    ("whisper-batch", {"input_dir": "inbox", "model_size": "org/m"}),
])
async def test_the_model_that_a_field_names(orchestrator, template, parameters):
    storage = stored(inbox__a="", outputs__lora__a="")
    files = looks(orchestrator, storage, model_lookup=Hub(404).inspect)
    said = await why(files, parameters, template=template)
    assert "no such model on HuggingFace" in said and "It is named in" not in said
    assert await why(files, {**parameters, "base_model": "", "model_size": "large-v3"},
                     template=template) is None


@pytest.mark.parametrize("kept, said", [
    ("hub__models--org--m__blobs__1", False), ("hub__models--Org--M__refs__main", False),
    ("token", False), ("hub__models--org--other__blobs__1", True),
    ("hub__models--a--b__snapshots__org-m__x", True),       # a machine looks as deep
])
async def test_a_model_that_is_there_already_is_loaded(orchestrator, kept, said):
    storage = stored(CONFIG, **ROWS, **{f"cache__huggingface__{kept}": ""})
    files = looks(orchestrator, storage, model_lookup=gated().inspect)
    assert bool(await why(files)) is said


async def test_a_cache_that_is_too_large_to_look_through(orchestrator, monkeypatch):
    from app import stored_files
    monkeypatch.setattr(stored_files, "LIST_LIMIT", 1)
    storage = stored(CONFIG, **ROWS, cache__huggingface__a="", cache__huggingface__b="")
    assert await why(looks(orchestrator, storage, model_lookup=gated().inspect)) is None


async def test_nobody_says_no_without_having_looked(orchestrator, db):
    brings = [{"path": "configs/support.yaml", "id": "kept"}]

    def files(storage, **more):
        return looks(orchestrator, storage, model_lookup=gated().inspect, **more)
    assert await why(files(NoKeys()), brings=brings) is None
    assert await why(files(stored(CONFIG, **ROWS), in_use=True)) is None
    assert await why(looks(orchestrator, stored(CONFIG, **ROWS))) is None   # nobody to ask

    async def silent(ref, token):
        raise OSError("no network")
    assert await why(looks(orchestrator, stored(CONFIG, **ROWS), model_lookup=silent)) is None


@pytest.mark.parametrize("there, said", [("", True), ("/x/models--org--m\n", False)])
async def test_a_connected_machine_looks_into_its_cache(orchestrator, db, there, said):
    had(db, status="active")
    asked = []

    async def run(command, timeout=None):
        asked.append(command)
        if "head -c" in command:
            return 0, CONFIG.decode(), ""
        return 0, there if "-iname" in command else "", ""
    orchestrator.connections["i-1"] = SimpleNamespace(state=ConnectionState.CONNECTED, run=run)
    files = looks(orchestrator, NoKeys(), model_lookup=gated().inspect)
    assert bool(await why(files)) is said
    assert f"/lambda/nfs/{FS}/cache/huggingface" in next(c for c in asked if "-iname" in c)


async def keep(tmp_path, data: bytes):
    async def pieces():
        yield data
    kept = JobFiles(tmp_path / "job-files")
    return kept, await kept.keep(pieces(), len(data))


async def test_a_config_that_comes_with_the_job_is_read_here(tmp_path, orchestrator):
    kept, file = await keep(tmp_path, CONFIG)
    brings = [{"path": "configs/support.yaml", **file}]
    files = looks(orchestrator, stored(None), model_lookup=gated().inspect, kept=kept.find)
    said = await why(files, brings=brings)
    assert said.startswith(f"datasets/rows.jsonl is not on {FS}.")
    rows = {"path": "datasets/rows.jsonl", "id": "not read"}
    assert (await why(files, brings=[*brings, rows])).startswith(GATED)
    # As an archive, or before a person has said yes, nobody has its text.
    assert await why(files, brings=[{**brings[0], "folder": True}]) is None
    assert await why(files, brings=[{"path": "configs/support.yaml"}]) is None


async def test_a_link_in_it_is_wrong_on_every_filesystem(tmp_path, orchestrator):
    kept, file = await keep(tmp_path, LINK)
    files = looks(orchestrator, NoKeys(), kept=kept.find)
    said = await why(files, brings=[{"path": "configs/support.yaml", **file}])
    assert said == ("base_model is a link, and this takes the model's name. Write org/m. "
                    "It is named in configs/support.yaml.")


async def test_nothing_is_queued_for_it(orchestrator):
    orchestrator.stored_files = looks(orchestrator, stored(CONFIG, **ROWS),
                                      model_lookup=gated().inspect)
    with pytest.raises(LaunchRejected) as said:
        await own_machine.check(orchestrator, TRAINING, TRAIN, provider=None,
                                created_by="me", **{k: v for k, v in OWN.items()
                                                    if k != "auto_manage"})
    assert said.value.status_code == 422
    assert said.value.detail.startswith(f"Nothing was queued: {GATED}")


def test_the_route_reads_what_was_sent(client, mock_storage):
    """The whole way: the file is kept first, and the job names it."""
    mock_storage.put("datasets/rows.jsonl", b"{}")
    data = LINK
    file = client.post(f"/job-files?total={len(data)}", content=data)
    assert file.status_code in (200, 201), file.text
    job = {"template": "axolotl-finetune", "parameters": TRAIN, **OWN,
           "files": [{"id": file.json()["id"], "path": "configs/support.yaml"}]}
    said = client.post("/tasks", json=job)
    assert said.status_code == 422 and "Write org/m. It is named in" in said.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []


def test_which_fields_name_a_model():
    def named(template, **parameters):
        return needs_models.named(TEMPLATES[template], parameters)
    assert named("vllm-serve", model_id="a/b", speculative_model="c/d") == ["a/b", "c/d"]
    assert named("lora-merge", base_model="a/b") == ["a/b"] and named("lora-merge") == []
    assert named("whisper-batch", model_size="large-v3") == []
    assert named("script-run", script="a/b.py") == []
