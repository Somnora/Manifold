"""How large a model of one's own is, read from its filesystem (Phase 625). Before, it
was guessed from the name of its folder, and a person had to choose the machine."""

import json
import struct
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app import own_models
from app.hf_fixtures import FIXTURES
from app.lambda_api import FilesystemInfo, MockLambdaClient
from app.main import create_app
from app.storage import MockStorage, StorageError
from tests.conftest import make_settings

MINE = "/data/models/mails"
CONFIG = FIXTURES["Qwen/Qwen3-8B"]["config"]
TEMPLATE = "{% for tool in tools %}{{ tool }}{% endfor %}<tool_call>{\"name\": 1}</tool_call>"


def merged(folder="models/mails", config=CONFIG, **more):
    """What lora-merge leaves there: 8.2 GB of weights in two files."""
    storage = MockStorage({f"{folder}/model-0000{n}-of-00002.safetensors": size
                           for n, size in ((1, 4_900_000_000), (2, 3_300_000_000))})
    storage.put(f"{folder}/config.json", json.dumps(config).encode())
    for name, text in more.items():
        storage.put(f"{folder}/{name.replace('__', '.')}", text.encode())
    return storage


def header(**facts):
    """The beginning of a GGUF file, up to its tokenizer."""
    def text(value):
        return struct.pack("<Q", len(value)) + value.encode()
    pairs = [text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str)
                          else struct.pack("<II", 4, value)) for key, value in facts.items()]
    pairs.append(text("tokenizer.ggml.tokens") + struct.pack("<I", 9))
    return b"GGUF" + struct.pack("<IQQ", 3, 200, len(pairs)) + b"".join(pairs) + b"\0" * 5000


QWEN = {"general.architecture": "qwen3", "qwen3.block_count": 36,
        "qwen3.context_length": 40960, "qwen3.embedding_length": 4096,
        "qwen3.attention.head_count": 32, "qwen3.attention.head_count_kv": 8,
        "qwen3.attention.key_length": 128}


def small(facts, size=5_000_000_000):
    storage = MockStorage({})
    storage.put("models/mails.gguf", header(**facts))
    storage.files["models/mails.gguf"] = size
    return storage


async def test_a_merged_model_is_read_like_a_repo():
    meta = await own_models.look(merged(chat_template__jinja=TEMPLATE), MINE)
    assert (meta["source"], meta["weights_gb"]) == ("local", 8.2)
    assert meta["weights_basis"].startswith("exact")
    assert (meta["num_hidden_layers"], meta["num_key_value_heads"]) == (36, 8)
    assert meta["template_shows_tools"] is True
    assert not any("repo" in note for note in meta["notes"])


async def test_a_chat_template_in_the_config_of_the_tokenizer_counts_too():
    meta = await own_models.look(
        merged(tokenizer_config__json=json.dumps({"chat_template": TEMPLATE})), MINE)
    assert meta["template_shows_tools"] is True
    broken = await own_models.look(merged(tokenizer_config__json="{"), MINE)
    assert broken["weights_gb"] == 8.2 and broken["template_shows_tools"] is None


async def test_a_folder_whose_name_begins_the_same_is_another_model():
    assert await own_models.look(merged("models/mails-2"), MINE) is None


async def test_the_sizes_count_when_the_config_cannot_be_read():
    storage = merged()
    del storage.contents["models/mails/config.json"]        # refuses to be read
    meta = await own_models.look(storage, MINE)
    assert meta["weights_gb"] == 8.2 and meta["num_hidden_layers"] is None


async def test_a_gguf_file_says_its_layers_itself():
    meta = await own_models.look(small(QWEN), f"{MINE}.gguf")
    assert meta["is_gguf"] and meta["gguf_files"][0]["size_gb"] == 5.0
    assert (meta["num_hidden_layers"], meta["num_attention_heads"],
            meta["num_key_value_heads"], meta["head_dim"], meta["hidden_size"]) == (
        36, 32, 8, 128, 4096)
    assert meta["gguf_architecture"] == "qwen3" and meta["max_position_embeddings"] == 40960


async def test_of_a_kind_that_keeps_less_the_layers_stay_unknown():
    other = {key.replace("qwen3", "qwen35"): value for key, value in QWEN.items()}
    other["general.architecture"] = "qwen35"
    meta = await own_models.look(small(other), f"{MINE}.gguf")
    assert meta["gguf_files"][0]["size_gb"] == 5.0 and meta["num_hidden_layers"] is None


async def test_a_file_that_is_no_gguf_has_a_size_only():
    storage = MockStorage({})
    storage.put("models/mails.gguf", b"<html>")
    meta = await own_models.look(storage, f"{MINE}.gguf")
    assert meta["is_gguf"] and meta["num_hidden_layers"] is None
    assert await own_models.look(storage, "/data/models/other.gguf") is None


# -- where it is ----------------------------------------------------------


class Silent(MockStorage):
    def list_files(self, prefix="", limit=None):
        raise StorageError("silent", "Lambda did not answer.")


def finder(disks, clock=lambda: 0.0, **more):
    async def names():
        return list(disks)

    async def storage_for(name):
        if disks[name] is None:
            raise own_models.NoKeys
        return disks[name]
    return own_models.OwnModels(names, storage_for, clock=clock, **more)


async def test_it_is_found_without_being_told_where():
    meta = await finder({"a": MockStorage({}), "b": merged()}).find(MINE)
    assert (meta["filesystem"], meta["weights_gb"]) == ("b", 8.2)


async def test_on_two_of_them_somebody_has_to_say_which():
    both = finder({"a": merged(), "b": merged()})
    meta = await both.find(MINE)
    assert "is on a and on b" in meta["unread"] and not meta.get("filesystem")
    assert (await both.find(MINE, "b"))["filesystem"] == "b"


async def test_where_it_is_not_no_machine_is_rented_for_it():
    meta = await finder({"a": MockStorage({}), "b": merged()}).find(MINE, "a")
    assert meta["refused"] == "Lambda's storage shows no models/mails on a."


@pytest.mark.parametrize("disks, filesystem, why", [
    ({"a": None}, None, own_models.NO_KEYS),
    ({"a": Silent()}, "a", "Lambda did not answer."),
    ({"a": MockStorage({})}, None, "Lambda's storage shows no models/mails on a."),
    ({"a": merged()}, "a-volume-of-google", None),
    ({}, None, None),
])
async def test_what_nobody_can_tell_refuses_nothing(disks, filesystem, why):
    meta = await finder(disks).find(MINE, filesystem)
    assert meta["unread"] == why and not meta["refused"]
    assert meta["source"] == "local" and meta["weights_gb"] is None


async def test_in_the_demo_a_missing_model_says_nothing():
    meta = await finder({"a": MockStorage({})}, made_up=True).find(MINE, "a")
    assert not meta["refused"]


async def test_a_storage_that_hangs_is_not_waited_for(monkeypatch):
    monkeypatch.setattr(own_models, "LOOK_SECONDS", 0.05)
    answers = threading.Event()

    class Hangs(MockStorage):
        def list_files(self, prefix="", limit=None):
            answers.wait(5)
            return []
    began = time.monotonic()
    meta = await finder({"a": Hangs()}).find(MINE)
    took = time.monotonic() - began
    answers.set()
    assert "did not answer in time" in meta["unread"] and took < 3


async def test_the_answer_is_kept_for_a_minute_and_a_failure_is_not():
    now, disks = [0.0], {"a": None}
    models = finder(disks, clock=lambda: now[0])
    assert (await models.find(MINE))["unread"]
    disks["a"] = merged()                       # somebody saved the keys
    (await models.find(MINE))["notes"].append("mine")
    disks["a"] = MockStorage({})
    kept = await models.find(MINE)
    assert kept["weights_gb"] == 8.2 and "mine" not in kept["notes"]
    now[0] = 61.0
    assert (await models.find(MINE))["unread"]
    assert (await models.find(MINE, "a"))["refused"]
    disks["a"] = merged()                       # the job that writes it is done
    assert (await models.find(MINE, "a"))["weights_gb"] == 8.2


# -- through the routes ---------------------------------------------------


class TwoDisks(MockLambdaClient):
    async def list_filesystems(self):
        [one] = await super().list_filesystems()
        return [one, FilesystemInfo(**{**one.__dict__, "id": "fs-2", "name": "west",
                                       "region": "us-west-3"})]


@pytest.fixture
def on_west(tmp_path):
    disks = {"manifold-data": MockStorage({}), "west": merged()}
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env",
                     lambda_client=TwoDisks(), storage_factory=lambda fs: disks[fs.name])
    with TestClient(app) as client:
        yield client


def test_the_plan_knows_the_size_and_goes_where_the_model_is(on_west):
    made = on_west.post("/models/plan", json={"model_id": MINE, "provider": "all"}).json()
    assert made["deployable"] and not made["choose_machine"], made["warnings"]
    assert made["weights_gb"] == 8.2 and made["model"]["filesystem"] == "west"
    assert made["memory"]["kv_basis"] == "exact"
    assert {r for c in made["candidates"] if not c["blocked"]
            for r in c["regions_offered"]} == {"us-west-3"}


@pytest.mark.parametrize("name", ["other", "other-8b", "other-8b.gguf"])
def test_of_a_model_that_nobody_could_read_nothing_is_claimed(tmp_path, monkeypatch, name):
    """Phase 628: "this repo has no GGUF file, the server will not start"."""
    from tests.test_model_deploy import deploy_client

    async def no_keys(storage, path):
        raise own_models.NoKeys
    asked = {"model_id": f"/data/models/{name}", "filesystem": "manifold-data"}
    with deploy_client(tmp_path) as client:
        said = client.post("/models/plan", json=asked).json()
        # With the keys it is seen that it is not there, and nothing else matters.
        assert said["warnings"] == [
            f"Lambda's storage shows no models/{name} on manifold-data."]
        assert not said["deployable"] and not said["choose_machine"]
        monkeypatch.setattr(own_models, "look", no_keys)
        said = client.post("/models/plan", json=asked).json()
    assert own_models.NO_KEYS in said["warnings"] and said["choose_machine"]
    assert not any("repo" in w and "GGUF" in w for w in said["warnings"])
    assert "has no GGUF" not in said["weights_basis"]


def test_a_deploy_takes_the_filesystem_that_it_is_on(on_west):
    said = on_west.post("/models/deploy", json={
        "model_id": MINE, "purpose": "try it", "auto_launch": True, "provider": "lambda"})
    assert said.status_code == 202, said.text
    launch = said.json()["launch"]
    assert (launch["filesystem"], launch["region"]) == ("west", "us-west-3")


@pytest.mark.parametrize("machine", [{}, {"instance_type": "gpu_1x_a100_sxm4"}])
def test_a_model_that_is_not_there_costs_no_machine(tmp_path, machine):
    from tests.test_model_deploy import counts, deploy_client
    with deploy_client(tmp_path) as client:
        before = counts(client)
        said = client.post("/models/deploy", json={
            "model_id": "/data/models/typo", "purpose": "try it", "auto_launch": True,
            "provider": "lambda", "filesystem": "manifold-data", **machine})
        assert said.status_code == 409 and said.json()["detail"] == (
            "not deployable: Lambda's storage shows no models/typo on manifold-data.")
        assert counts(client) == before


def test_for_a_machine_that_runs_its_own_filesystem_counts(tmp_path):
    """Phase 629: the same name was on two of them, and somebody had to say which."""
    from tests.test_reconcile import launch_connected
    disks = {"manifold-data": merged(), "west": small(QWEN)}
    disks["west"].files.update(merged().files)
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env",
                     lambda_client=TwoDisks(), storage_factory=lambda fs: disks[fs.name])
    with TestClient(app) as client:
        _launch, box = launch_connected(client)
        said = client.post("/models/plan", json={"model_id": MINE}).json()
        assert any("say which one is meant" in w for w in said["warnings"])
        said = client.post("/models/plan", json={"model_id": MINE, "instance_id": box}).json()
        assert said["model"]["filesystem"] == "manifold-data" and said["weights_gb"] == 8.2
        assert said["deployable"] and said["hardware"]["instance_id"] == box


def test_a_machine_that_runs_is_asked_itself_what_it_has(tmp_path):
    from tests.test_model_deploy import deploy_client
    from tests.test_reconcile import launch_connected
    asked = {"model_id": "/data/models/a-link"}
    with deploy_client(tmp_path) as client:
        _launch, box = launch_connected(client)
        said = client.post("/models/plan", json={**asked, "instance_id": box}).json()
        assert "Lambda's storage shows no models/a-link on manifold-data." in said["warnings"]
        assert said["deployable"]
        said = client.post("/models/deploy", json={
            **asked, "purpose": "try it", "target_instance_id": box})
        assert said.status_code == 202, said.text


def test_its_download_is_not_held_against_a_small_disk(on_west):
    made = on_west.post("/models/plan", json={"model_id": MINE, "provider": "all"}).json()
    assert not any("download" in str(c["notes"]) + c["blocked"] for c in made["candidates"])


# -- the Jobs page (Phase 626) --------------------------------------------


def fit(client, model, machine="gpu_1x_a10", **more):
    said = client.get("/estimate/model-fit", params={
        "model": model, "instance_type": machine, "provider": "lambda", **more})
    assert said.status_code == 200, said.text
    return said.json()


def test_the_jobs_page_judges_it_by_its_files(on_west):
    said = fit(on_west, MINE)
    assert (said["est_weights_gb"], said["verdict"]) == (8.2, "fits")
    assert said["basis"] == "exact, from the files on its filesystem"
    assert said["parsers"]["vllm"]["tool_call_parser"] == "hermes"
    assert said["parsers"]["vllm"]["reasoning_parser"] == "qwen3"


def test_on_the_disk_of_another_machine_it_is_not(on_west):
    said = fit(on_west, MINE, filesystem="manifold-data")
    assert (said["verdict"], said["est_weights_gb"], said["parsers"]) == ("unknown", None, None)


@pytest.mark.parametrize("model", ["/", "/data", "/data/models/", "/data/models/../x", "/etc/passwd"])
def test_a_path_that_somebody_is_still_typing_is_no_fault(on_west, model):
    assert fit(on_west, model)["verdict"] == "unknown"


def test_a_gguf_file_of_ones_own_is_judged_as_llama_cpp_loads_it(tmp_path):
    for size, verdict in ((5_000_000_000, "fits"), (40_000_000_000, "no")):
        folder = tmp_path / verdict
        folder.mkdir()
        app = create_app(make_settings(folder), mock=True, env_path=folder / ".env",
                         storage_factory=lambda fs, size=size: small(QWEN, size))
        with TestClient(app) as client:
            said = fit(client, f"{MINE}.gguf")
        assert (said["est_weights_gb"], said["verdict"]) == (size / 1e9, verdict)


async def test_a_student_that_never_thinks_gets_no_parser_for_thoughts():
    """SGLang looked for one in every answer, and the reply was empty (Phase 668)."""
    from app.model_compiler import PlanRequest, compile_serving_plan, parsers_of
    fixed = ("{#- Manifold: trained on answers without a thought, and asked for them in "
             "the same way. -#}\n{%- set enable_thinking = false -%}\n" + TEMPLATE)
    for template, parser in ((TEMPLATE, "qwen3"), (fixed, None)):
        meta = await own_models.look(merged(chat_template__jinja=template), MINE)
        said = parsers_of(meta)
        for engine in ("vllm", "sglang"):
            assert said[engine].get("reasoning_parser") == parser, engine
            plan = compile_serving_plan(
                meta, PlanRequest(model_id=MINE, engine_preference=engine), [], require_fit=False)
            assert any("thinks before it answers" in w for w in plan["warnings"]) == bool(parser)


@pytest.mark.parametrize("kind, template, tools", [
    ("llama", "", {"vllm": "llama3_json", "sglang": "llama3"}),
    # A fine-tune that writes its calls as Hermes does.
    ("llama", TEMPLATE, {"vllm": "hermes", "sglang": "hermes"}),
    ("somebodys-own", "", None),
    ("somebodys-own", TEMPLATE, {"vllm": "hermes", "sglang": "hermes"}),
])
async def test_the_parsers_go_by_the_files(kind, template, tools):
    from app.model_compiler import parsers_of
    more = {"chat_template__jinja": template} if template else {}
    meta = await own_models.look(merged(config={**CONFIG, "model_type": kind}, **more), MINE)
    said = parsers_of(meta)
    assert (said and {e: said[e]["tool_call_parser"] for e in said}) == tools


async def test_an_embedding_model_of_ones_own_needs_no_parser():
    from app.model_compiler import parsers_of
    meta = await own_models.look(merged(), MINE)
    assert parsers_of({**meta, "gives": "embeddings"}) is None
    assert parsers_of(own_models._unread(MINE, "")) is None
