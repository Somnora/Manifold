"""LoRA name and path rules (Phase 116). Pure."""

import pytest

from app.loras import (
    LoraError,
    confine_lora_path,
    engine_for_template,
    takes_loras,
    upstream_model_name,
    validate_lora_name,
)


@pytest.mark.parametrize("name", ["coder", "coder-v1.2", "a", "A_b-9.x",
                                  "x" * 64])
def test_good_names(name):
    assert validate_lora_name(name) == name


@pytest.mark.parametrize("name", ["", "x" * 65, "has space", "a/b", "a:b",
                                  "../x", "naïve", "a\nb", None, 7, "a;b", "coder\n", "coder\r",
                                  "$(id)"])
def test_bad_names(name):
    with pytest.raises(LoraError):
        validate_lora_name(name)


@pytest.mark.parametrize("path,expected", [
    ("/data/outputs/distill-v1", "/data/outputs/distill-v1"),
    ("/data/outputs/run/checkpoint-200/", "/data/outputs/run/checkpoint-200"),
    ("/data/models/merged", "/data/models/merged"),
    ("/data/outputs//a/./b", "/data/outputs/a/b"),
])
def test_paths_inside_the_jail(path, expected):
    assert confine_lora_path(path) == expected


@pytest.mark.parametrize("path", [
    "", None, 5,
    "relative/adapter", "data/outputs/x", "~/adapter",
    "/data/outputs", "/data/outputs/", "/data/models", "/data",
    "/data/outputs/../../etc/passwd",
    "/data/outputs/../outputs/x",          # normalises inside; still refused
    "/data/outputs/a/..",
    "/etc/passwd", "/root/.ssh/id_rsa", "/home/ubuntu/adapter",
    "/data/outputs-evil/x", "/data/modelsx/y", "/data/cache/hf",
    "/lambda/nfs/fs/outputs/x",
    "/data/outputs/x\x00/y", "/data/outputs/x\n--flag",
    "/data/outputs/\t\x1b[31mx", "/data/outputs/x\x7f",
    "org/adapter-repo",                    # an HF repo id is not a path
    "https://example.com/adapter",
])
def test_paths_outside_the_jail(path):
    with pytest.raises(LoraError):
        confine_lora_path(path)


def test_engine_per_template():
    assert engine_for_template("vllm-serve") == "vllm"
    assert engine_for_template("sglang-serve") == "sglang"
    assert engine_for_template("llamacpp-serve") is None
    assert engine_for_template("registered") is None
    assert engine_for_template(None) is None


def test_upstream_model_name_per_engine():
    assert upstream_model_name("vllm", "Qwen/Qwen3-8B", "coder") == "coder"
    assert upstream_model_name(None, "Qwen/Qwen3-8B", "coder") == "coder"
    assert upstream_model_name("sglang", "Qwen/Qwen3-8B", "coder") == \
        "Qwen/Qwen3-8B:coder"


@pytest.mark.parametrize("template,parameters,takes", [
    ("vllm-serve", {"enable_lora": True}, True),
    ("sglang-serve", {"enable_lora": "True"}, True),
    ("vllm-serve", {"enable_lora": False}, False),
    ("vllm-serve", {}, False),                  # the template's default
    ("llamacpp-serve", {"enable_lora": True}, False),
    ("my-own-server", {"enable_lora": True}, None),
    (None, None, None),                         # registered by hand
])
def test_whether_a_server_takes_adapters_while_it_runs(template, parameters, takes):
    assert takes_loras(template, parameters) is takes
