"""Phase 308: a value that vLLM or SGLang cannot take is refused before a
machine is launched for it. The server ended with it on the machine."""

import argparse
from dataclasses import replace
from pathlib import Path

import pytest

from app.dispatcher import ParameterError, coerce_parameters
from app.engine_options import OPTIONS, pairs, wrong
from app.templates import load_templates

TEMPLATES, _ = load_templates(Path(__file__).resolve().parents[2] / "templates")


def given(template: str, **values) -> str:
    """What is said about these values; "" when the job is accepted."""
    try:
        coerce_parameters(TEMPLATES[template], {"model_id": "org/m", **values})
    except ParameterError as exc:
        return str(exc)
    return ""


@pytest.mark.parametrize("template", OPTIONS)
def test_every_option_that_a_job_may_add_is_known(template):
    [allowed] = [p.arg_allowlist for p in TEMPLATES[template].parameters if p.arg_allowlist]
    assert set(OPTIONS[template]) == set(allowed)


@pytest.mark.parametrize("template, options", [
    ("vllm-serve", "--max-num-seqs 8 --gpu-memory-utilization 0.90 --enforce-eager"),
    ("vllm-serve", "--gpu-memory-utilization=1 --max-num-batched-tokens 16k --seed=-1"),
    ("vllm-serve", "--dtype bfloat16 --cpu-offload-gb 4.5 --kv-cache-dtype a_new_one"),
    ("sglang-serve", "--chunked-prefill-size=-1 --disable-radix-cache --dp-size 2"),
    ("sglang-serve", "--schedule-policy a-new-one --schedule-conservativeness 1.3"),
])
def test_what_the_engines_take_is_accepted(template, options):
    assert given(template, extra_args=options) == ""


@pytest.mark.parametrize("template, options, says", [
    ("vllm-serve", "--gpu-memory-utilization 90", "at most 1 (0.9 for 90 percent), not '90'"),
    ("vllm-serve", "--gpu-memory-utilization 0", "above 0"),
    ("vllm-serve", "--gpu-memory-utilization nan", "above 0"),
    ("vllm-serve", "--enforce-eager true", "--enforce-eager takes no value, and got 'true'"),
    ("vllm-serve", "--enforce-eager=True --seed 1", "takes no value"),
    ("vllm-serve", "--max-num-seqs 8k", "takes a whole number, not '8k'"),
    ("vllm-serve", "--max-num-seqs", "takes a whole number, and got none"),
    ("vllm-serve", "--dtype fp16", "takes one of auto, half, float16"),
    ("vllm-serve", "--served-model-name --enforce-eager", "takes a value, and got none"),
    ("sglang-serve", "--max-running-requests 1.5", "takes a whole number, not '1.5'"),
    ("sglang-serve", "--schedule-conservativeness high", "takes a number, not 'high'"),
])
def test_what_ends_the_server_is_refused(template, options, says):
    assert says in given(template, extra_args=options)


def test_every_wrong_value_is_named_at_once():
    said = given("vllm-serve", extra_args="--dtype fp16 --max-num-seqs many")
    assert "--dtype" in said and "--max-num-seqs" in said


@pytest.mark.parametrize("template, others", [
    ("sglang-serve", {}),
    ("sglang-cluster", {"node_rank": 0, "nnodes": 2, "mesh_ip": "10.99.0.1",
                        "head_mesh_ip": "10.99.0.1"})])
def test_a_share_in_a_parameter_of_our_own(template, others):
    assert "mem_fraction_static" in given(template, mem_fraction_static=88, **others)
    assert "mem_fraction_static" not in given(template, mem_fraction_static=0.8, **others)


def test_a_template_of_somebody_else_is_left_alone():
    """Its program may give the same name another meaning."""
    mine = replace(TEMPLATES["vllm-serve"], name="mine")
    given = coerce_parameters(mine, {"model_id": "org/m", "extra_args": "--dtype fp16"})
    assert given["extra_args"] == "--dtype fp16"


@pytest.mark.parametrize("words", [
    "--enforce-eager", "--enforce-eager=true", "--max-num-seqs=8", "--max-num-seqs=x",
    "--max-num-seqs", "--max-num-seqs=1.0", "--max-num-seqs=-3", "--dtype=fp16", "--dtype=half",
    "--cpu-offload-gb=4", "--cpu-offload-gb=four"])
def test_argparse_says_the_same(words):
    """With the types that vLLM 0.36 gives these options (arg_utils.py)."""
    parser = argparse.ArgumentParser(exit_on_error=False)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--cpu-offload-gb", type=float)
    parser.add_argument("--dtype", choices=[
        "auto", "half", "float16", "bfloat16", "float", "float32"])
    try:
        parser.parse_args([words])
        taken = True
    except (argparse.ArgumentError, SystemExit):
        taken = False
    [(name, value)] = pairs(words)
    assert (wrong(OPTIONS["vllm-serve"][name], value) is None) == taken
