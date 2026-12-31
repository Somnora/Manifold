"""Phase 511: a link to a model, where its name is asked for. The engines end at their
start with one, so it is refused before a machine is launched, with the name to write;
the pages write the name themselves."""
import re
from pathlib import Path

import pytest

from app.dispatcher import ParameterError, coerce_parameters
from app.hub_links import not_a_name
from app.local_runners import LocalRunnerError, validate_model_spec
from app.templates import load_templates, parse_template

ROOT = Path(__file__).parents[2]
BUNDLED, _ = load_templates(ROOT / "templates")
HUB = "https://huggingface.co/"


@pytest.mark.parametrize("link, says", [
    (f"{HUB}Qwen/Qwen3-8B", "Write Qwen/Qwen3-8B"),
    (f" {HUB}Qwen/Qwen3-8B/ ", "Write Qwen/Qwen3-8B"),
    ("huggingface.co/Qwen/Qwen3-8B?library=vllm", "Write Qwen/Qwen3-8B"),
    (f"{HUB}Qwen/Qwen3-8B/tree/main", "Write Qwen/Qwen3-8B"),
    # What the Hub's button for Ollama copies.
    ("hf.co/bartowski/Some-GGUF:Q4_K_M", "Write bartowski/Some-GGUF:Q4_K_M"),
    (f"{HUB}bartowski/Some-GGUF/blob/main/Some-Q4_K_M.gguf",
     "bartowski/Some-GGUF:Q4_K_M"),
    (f"{HUB}Qwen/Qwen3-8B/tree/dev", "Write its name, Qwen/Qwen3-8B: that loads the "
                                      "branch main"),
    (f"{HUB}datasets/openai/gsm8k", "not one to a model"),
    (f"{HUB}Qwen", "not one to a model"),
    ("https://ollama.com/library/qwen3", "not one to a model"),
])
def test_a_link_is_answered_with_the_name(link, says):
    assert says in not_a_name(link)


@pytest.mark.parametrize("name", [
    "", None, "Qwen/Qwen3-8B", "bartowski/Some-GGUF:Q4_K_M", "/data/models/mine",
    "hf.co/x", "gpt2", "s3://bucket/model"])
def test_a_name_is_no_link(name):
    assert not_a_name(name) is None


@pytest.mark.parametrize("template, parameter, more", [
    ("vllm-serve", "model_id", {}), ("sglang-serve", "model_id", {}),
    ("vllm-cluster", "model_id", {}), ("sglang-cluster", "model_id", {}),
    ("vllm-serve", "speculative_model", {"model_id": "Qwen/Qwen3-8B"}),
    ("llamacpp-serve", "model", {}),
    ("lora-merge", "base_model", {"adapter_dir": "mine", "output_name": "merged"}),
    ("whisper-batch", "model_size", {}),
])
def test_a_job_with_a_link_for_its_model_is_not_queued(template, parameter, more):
    job = BUNDLED[template]
    with pytest.raises(ParameterError, match=f"'{parameter}' is a link.*Write Qwen/Qwen3-8B"):
        coerce_parameters(job, {**more, parameter: f"{HUB}Qwen/Qwen3-8B"})
    shown = {p["name"]: p.get("names_model") for p in job.to_api()["parameters"]}
    assert shown[parameter] is True


def test_a_template_of_your_own_may_want_a_link():
    mine = parse_template("""
name: mine
description: x
image: alpine:3.20
command: git clone {{model}} {{model_id}}
parameters:
  - {name: model, type: string, description: what to clone}
  - {name: model_id, type: string, default: "", description: a model}
""")
    link = f"{HUB}Qwen/Qwen3-8B"
    assert coerce_parameters(mine, {"model": link})["model"] == link
    with pytest.raises(ParameterError, match="'model_id' is a link"):
        coerce_parameters(mine, {"model": link, "model_id": link})


@pytest.mark.parametrize("path, more", [
    ("/models/plan", {}),
    ("/models/deploy", {"purpose": "a try", "auto_launch": True, "instance_type": "gpu_1x_a10",
                        "region": "us-east-1", "provider": "lambda"}),
])
def test_nothing_is_planned_or_launched_for_a_link(client, path, more):
    said = client.post(path, json={"model_id": f"{HUB}Qwen/Qwen3-8B", **more})
    assert said.status_code == 422
    assert said.json()["detail"] == ("model_id is a link, and this takes the model's name. "
                                     "Write Qwen/Qwen3-8B")
    assert client.app.state.orchestrator.db.list_launches() == []


def test_a_model_for_this_computer_is_no_link_either():
    """It said only that the identifier was invalid (Phase 608)."""
    with pytest.raises(LocalRunnerError) as refused:
        validate_model_spec(f"{HUB}mlx-community/Qwen3.5-9B-MLX-4bit")
    assert refused.value.status == 422
    assert str(refused.value.message).endswith("Write mlx-community/Qwen3.5-9B-MLX-4bit")
    for name in ("mlx-community/Qwen3.5-9B-MLX-4bit", "org/some-GGUF:Q4_K_M", "mine.gguf"):
        assert validate_model_spec(name) == name


def test_the_pages_know_the_same_links():
    """dashboard/lib/modelName.ts turns a link into the name: for these hosts, and not
    for what is no model."""
    from app.hub_links import HOSTS, NOT_MODELS
    code = (ROOT / "dashboard/lib/modelName.ts").read_text(encoding="utf-8")
    link = re.search(r"const LINK =\s*/(.+)/i;", code)[1].replace("\\/", "/")
    for host in HOSTS:
        assert re.match(link, f"https://{host}/a/b", re.I)[1] == "a/b"
    assert not re.match(link, "https://huggingface.co.example.com/a/b", re.I)
    assert re.search(r"NO_MODEL = /\^\((.+?)\)", code)[1].split("|") == list(NOT_MODELS)
