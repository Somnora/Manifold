"""A model that none of our servers can load is not put on a machine (Phase 396)."""

from __future__ import annotations

import pytest

from app.hf_lookup import parse_model_metadata
from app.model_compiler import (LLAMACPP_HAS, PlanRequest, cannot_load,
                                compile_serving_plan)
from tests.test_model_compiler import meta, option

A10 = option("gpu_1x_a10", vram=24.0, arch="ampere", price=1.29)
WEIGHTS = {"rfilename": "model.safetensors", "size": 8_000_000_000}
GGUF = {"rfilename": "m-Q4_K_M.gguf", "size": 3_000_000_000}


def repo(*files, task=None, config=None, **api) -> dict:
    siblings = [f if isinstance(f, dict) else {"rfilename": f, "size": 900} for f in files]
    return parse_model_metadata("org/m", {
        "siblings": siblings, "pipeline_tag": task, "tags": [],
        "safetensors": {"parameters": {"BF16": 4_000_000_000}, "total": 4_000_000_000},
        **api}, config)


def gguf(kind, task, **counted) -> dict:
    found = {"total": 4_000_000_000, **({"architecture": kind} if kind else {})}
    return repo(GGUF, task=task, gguf=counted.get("gguf", found))


def plan(model: dict, **asked) -> dict:
    return compile_serving_plan(
        model, PlanRequest(model_id="org/m", workload="chat", **asked), [A10])


@pytest.mark.parametrize("kind, task", [
    ("wan", "image-to-video"), ("flux", "image-to-image"), ("qwen_image", "text-to-image"),
    ("whisper", "automatic-speech-recognition"), ("higgs_tts", "text-to-speech")])
def test_a_gguf_file_that_llamacpp_has_no_code_for(kind, task):
    made = plan(gguf(kind, task))
    assert made["engine"] == "llamacpp"
    assert made["deployable"] is False
    first = made["warnings"][0]
    assert first.startswith("org/m cannot be served here") and f"'{kind}'" in first
    assert task in first


def test_a_file_that_names_no_kind():
    made = plan(gguf(None, "text-to-image"))
    assert made["deployable"] is False
    assert "does not name a kind of model" in made["warnings"][0]
    assert "image-generate" in made["warnings"][0]


def test_nothing_is_refused_when_huggingface_read_no_file():
    model = gguf(None, "text-to-image", gguf={})
    assert cannot_load(model, "llamacpp") is None
    made = plan(model)
    assert any("lists this repo under text-to-image" in w for w in made["warnings"])


def test_a_new_kind_of_language_model_is_only_named():
    """llama.cpp learns one every week, and an app is older than that."""
    made = plan(gguf("brand-new", "text-generation"))
    assert made["deployable"] is True
    assert any("'brand-new'" in w and "may refuse" in w for w in made["warnings"])
    unread = plan(gguf(None, "text-generation"))
    assert unread["deployable"] is True
    assert not any("kind of model" in w for w in unread["warnings"])


@pytest.mark.parametrize("task", ["text-generation", "image-text-to-text", None])
def test_a_kind_that_llamacpp_has_says_nothing(task):
    assert "qwen35" in LLAMACPP_HAS
    made = plan(gguf("qwen35", task))
    assert made["deployable"] is True
    assert not any("lists this repo" in w or "kind of model" in w for w in made["warnings"])


def test_a_speech_model_that_llamacpp_loads_is_not_refused():
    made = plan(gguf("kokoro", "text-to-speech"))
    assert made["deployable"] is True
    assert any("lists this repo under text-to-speech" in w for w in made["warnings"])


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_a_diffusers_pipeline(engine):
    model = repo("model_index.json", "transformer/config.json", WEIGHTS, task="text-to-image")
    assert model["repo_form"] == "diffusers"
    made = plan(model, engine_preference=engine)
    assert made["engine"] == engine and made["deployable"] is False
    assert "no" in made["warnings"][0] and "diffusers" in made["warnings"][0]


def test_an_adapter_names_what_to_do_with_it():
    made = plan(repo("adapter_config.json", {**WEIGHTS, "rfilename": "adapter_model.safetensors"}))
    assert made["deployable"] is False
    assert "LoRA adapter" in made["warnings"][0] and "lora-merge" in made["warnings"][0]


def test_weights_without_any_config():
    made = plan(repo(WEIGHTS))
    assert made["deployable"] is False
    assert "starts from a config.json" in made["warnings"][0]


@pytest.mark.parametrize("files", [("config.json",), ("params.json",)])
def test_a_repo_with_a_config_that_could_not_be_read(files):
    """A gated one lists its files and keeps the config."""
    model = repo(*files, WEIGHTS)
    assert model["repo_form"] == "model"
    assert cannot_load(model, "vllm") is None


def test_nobody_can_tell_without_a_list_of_files():
    model = parse_model_metadata("org/m", {"tags": []}, None)
    assert model["repo_form"] is None
    assert cannot_load(model, "vllm") is None


def test_a_helper_beside_a_model_with_a_config():
    """A LoRA or a pipeline file in the folder of a whole model changes nothing."""
    assert repo("config.json", "adapter_config.json", WEIGHTS)["repo_form"] == "model"


@pytest.mark.parametrize("name", ["Qwen/Qwen3-8B", "bartowski/Qwen_Qwen3-8B-GGUF"])
def test_the_models_of_the_demo_are_served(name):
    model = meta(name)
    assert cannot_load(model, "llamacpp" if model["is_gguf"] else "vllm") is None
