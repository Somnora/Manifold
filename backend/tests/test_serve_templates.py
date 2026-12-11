"""The serve templates' embedded bootstrap scripts, EXECUTED.

Two bugs lived in vllm-serve/sglang-serve because nothing ever ran their
`python3 -c` bootstrap code: a stray leading token (introduced by commit
8c34a79) shifted every argv slot by one, binding model_id to the literal
string "manifold" - and the current serve images' opinionated ENTRYPOINTs
consumed the whole command as their own arguments before the script could
even start (found at the 2026-08-14 real gate; the argv bug hid behind
the entrypoint bug). Rendered-string assertions can never catch either
class: these tests extract the script from the loaded template and run it
with a stubbed os.execvp, asserting the FINAL argv the container would
exec.
"""

import json
import os
import re
import sys
from pathlib import Path

import pytest

from app.dispatcher import coerce_parameters, render_docker_command
from app.templates import load_templates, parse_template

BUNDLED = Path(__file__).resolve().parents[2] / "templates"


@pytest.fixture(scope="module")
def templates():
    loaded, errors = load_templates(BUNDLED)
    assert not errors, errors
    return loaded


def run_bootstrap(template, argv_values):
    """Execute the template's embedded `-c` script exactly as the
    container would: sys.argv[0] is '-c', the values follow, and
    os.execvp is stubbed to capture the final command."""
    m = re.match(r"-c '(.*)' \{\{", template.command, re.DOTALL)
    assert m, f"{template.name}: command is not `-c '<script>' {{{{args}}}}`"
    script = m.group(1)

    captured = {}
    real_argv, real_execvp = sys.argv, os.execvp
    # The script runs IN this process, and vllm-serve sets an environment
    # variable when LoRA is on. Without the restore it leaked into every
    # later test (test_model_compiler failed when run after this file).
    saved_env = dict(os.environ)
    sys.argv = ["-c"] + [str(v) for v in argv_values]
    os.execvp = lambda file, args: captured.update(file=file, args=list(args))
    try:
        exec(compile(script, f"<{template.name} bootstrap>", "exec"), {})
    finally:
        sys.argv, os.execvp = real_argv, real_execvp
        os.environ.clear()
        os.environ.update(saved_env)
    assert captured, f"{template.name}: bootstrap never reached execvp"
    return captured


def vllm_args(**overrides):
    """The template's parameter order, with defaults coerced the same way
    the dispatcher does."""
    base = {"model_id": "Qwen/Qwen2.5-7B-Instruct"}
    base.update(overrides)
    return base


def ordered_values(template, params):
    coerced = coerce_parameters(template, params)
    return [coerced[p.name] for p in template.parameters]


# -- vllm-serve ---------------------------------------------------------------


def test_vllm_bootstrap_serves_the_requested_model(templates):
    t = templates["vllm-serve"]
    got = run_bootstrap(t, ordered_values(t, vllm_args()))
    assert got["file"] == "vllm"
    # The argv-shift bug made this "manifold"; it must be the model.
    assert got["args"][:3] == ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct"]
    # Phase 115: 32768 is the agent-work default.
    assert got["args"][3:5] == ["--max-model-len", "32768"]
    assert "--port" in got["args"] and "8080" in got["args"]
    assert "--enable-auto-tool-choice" in got["args"]
    # No lora/speculative flags unless asked.
    assert "--enable-lora" not in got["args"]
    assert "--speculative-config" not in got["args"]
    # Prefix caching is explicit; no remote code unless asked.
    assert "--enable-prefix-caching" in got["args"]
    assert "--trust-remote-code" not in got["args"]


def test_vllm_bootstrap_lora_and_speculative_branches(templates):
    t = templates["vllm-serve"]
    got = run_bootstrap(t, ordered_values(t, vllm_args(
        enable_lora=True, max_loras=4, lora_modules="p1=/a,p2=/b",
        speculative_model="Qwen/Qwen2.5-0.5B", num_speculative_tokens=5)))
    a = got["args"]
    assert "--enable-lora" in a
    assert a[a.index("--max-loras") + 1] == "4"
    assert a.count("--lora-modules") == 2
    # vLLM removed --speculative-model/--num-speculative-tokens; the
    # template speaks --speculative-config JSON (Phase 115).
    assert "--speculative-model" not in a
    assert json.loads(a[a.index("--speculative-config") + 1]) == {
        "model": "Qwen/Qwen2.5-0.5B", "num_speculative_tokens": 5}


# -- sglang-serve -------------------------------------------------------------


def test_sglang_bootstrap_serves_the_requested_model(templates):
    t = templates["sglang-serve"]
    got = run_bootstrap(t, ordered_values(
        t, {"model_id": "meta-llama/Llama-3.1-8B-Instruct"}))
    assert got["file"] == "python3"
    a = got["args"]
    assert a[:3] == ["python3", "-m", "sglang.launch_server"]
    assert a[a.index("--model-path") + 1] == "meta-llama/Llama-3.1-8B-Instruct"
    assert "--port" in a


# -- the entrypoint override --------------------------------------------------


def test_serve_templates_override_the_image_entrypoint(templates):
    """Both serve images ship ENTRYPOINTs that would consume the command
    as their own arguments; the renderer must force python3."""
    for name in ("vllm-serve", "sglang-serve"):
        t = templates[name]
        assert t.entrypoint == "python3", name
        cmd = render_docker_command(
            t, coerce_parameters(t, {"model_id": "m"}),
            filesystem="fs", task_id="tX")
        assert "--entrypoint python3" in cmd, name
        # The command payload begins at -c: python3 receives the script.
        assert " vllm/vllm-openai" in cmd or " lmsysorg/sglang" in cmd
        assert re.search(r"--entrypoint python3 .*-c '", cmd, re.DOTALL), name
        # The poisoned token stays dead.
        assert "' manifold " not in cmd, name


def test_entrypoint_must_be_a_single_token():
    with pytest.raises(Exception) as exc:
        parse_template(
            "name: x\ndescription: d\nimage: i\n"
            "entrypoint: python3 -u\ncommand: c\n",
            source="x.yaml")
    assert "single binary" in str(exc.value)


# -- Phase 114: the RENDERED command, executed --------------------------------
#
# run_bootstrap above feeds values in declaration order, which proves the
# script but not the template's ` {{a}} {{b}} ...` tail: a stray token there
# (the `manifold` that shifted vllm-cluster, ray-cluster and
# deepspeed-cluster by one slot) is invisible to it. These tests take the
# docker command the dispatcher would actually send, split it the way the
# remote shell will, and run the script on exactly those tokens.


def run_rendered(template, params, *, filesystem="manifold-data"):
    import shlex
    coerced = coerce_parameters(template, params)
    cmd = render_docker_command(template, coerced, filesystem=filesystem,
                                task_id="t114")
    tokens = shlex.split(cmd)
    rest = tokens[tokens.index(template.image) + 1:]
    if template.entrypoint:
        at = tokens.index("--entrypoint")
        assert tokens[at + 1] == "python3", template.name
    else:
        assert rest[0] == "python3", f"{template.name}: {rest[:2]}"
        rest = rest[1:]
    assert rest[0] == "-c", f"{template.name}: {rest[:2]}"
    script, argv = rest[1], rest[2:]
    # One shell word per declared {{parameter}} in the tail - an extra
    # token is exactly the shift bug.
    assert len(argv) == len(re.findall(r"\{\{\w+\}\}",
                                       template.command.rsplit("'", 1)[1]))

    captured = {}
    real_argv, real_execvp = sys.argv, os.execvp
    saved_env = dict(os.environ)      # see run_bootstrap
    sys.argv = ["-c"] + argv
    os.execvp = lambda file, args: captured.update(file=file, args=list(args))
    try:
        exec(compile(script, f"<{template.name} rendered>", "exec"), {})
    finally:
        sys.argv, os.execvp = real_argv, real_execvp
        os.environ.clear()
        os.environ.update(saved_env)
    assert captured, f"{template.name}: bootstrap never reached execvp"
    return captured


def test_vllm_cluster_rendered_argv_serves_the_model(templates):
    """The Phase 114 bug: `' manifold {{model_id}} ...` made sys.argv[1]
    the literal "manifold" (vLLM asked to serve a model of that name) and
    there was no entrypoint override, so the image's `vllm serve` would
    have swallowed `python3 -c` first anyway."""
    t = templates["vllm-cluster"]
    assert t.entrypoint == "python3"
    got = run_rendered(t, {"model_id": "meta-llama/Llama-3.3-70B-Instruct",
                           "port": 9001, "tensor_parallel": 4})
    args = got["args"]
    assert args[:3] == ["vllm", "serve", "meta-llama/Llama-3.3-70B-Instruct"]
    assert args[args.index("--port") + 1] == "9001"
    assert args[args.index("--tensor-parallel-size") + 1] == "4"
    assert args[args.index("--pipeline-parallel-size") + 1] == "1"
    assert args[args.index("--max-model-len") + 1] == "16384"
    assert args[args.index("--tool-call-parser") + 1] == "hermes"


def test_vllm_cluster_publishes_the_port_it_serves_on(templates):
    import shlex
    t = templates["vllm-cluster"]
    coerced = coerce_parameters(t, {"model_id": "m", "port": 9001})
    tokens = shlex.split(render_docker_command(
        t, coerced, filesystem="manifold-data", task_id="t"))
    assert tokens[tokens.index("-p") + 1] == "127.0.0.1:9001:9001"


def test_vllm_serve_and_sglang_rendered_argv(templates):
    got = run_rendered(templates["vllm-serve"],
                       {"model_id": "Qwen/Qwen3-8B", "port": 8123})
    assert got["args"][:3] == ["vllm", "serve", "Qwen/Qwen3-8B"]
    assert got["args"][got["args"].index("--port") + 1] == "8123"
    got = run_rendered(templates["sglang-serve"],
                       {"model_id": "Qwen/Qwen3-8B", "port": 8124})
    assert "Qwen/Qwen3-8B" in got["args"]
    assert got["args"][got["args"].index("--port") + 1] == "8124"


def test_ray_cluster_rendered_argv_starts_a_head(templates, monkeypatch):
    """With the stray token, role was "manifold" and the script refused
    every launch as an unsupported worker join.

    Phase 118 changed this test on purpose: Ray 2.61 will not start a head
    without an auth token, so the dispatcher now delivers one through the
    env-file and the script refuses to start without it. The env-file is
    simulated here; on one machine Ray now binds loopback only."""
    monkeypatch.setenv("RAY_AUTH_TOKEN", "t" * 64)
    got = run_rendered(templates["ray-cluster"], {})
    assert got["args"][:3] == ["ray", "start", "--head"]
    assert "--dashboard-host=127.0.0.1" in got["args"]
    assert "--node-ip-address=127.0.0.1" in got["args"]


def test_deepspeed_cluster_rendered_argv_trains(templates):
    """Same shift: nnodes was "manifold", so every run exited with the
    multi-node refusal before torchrun."""
    got = run_rendered(templates["deepspeed-cluster"],
                       {"config_path": "/data/cfg.yaml",
                        "nproc_per_node": 2})
    args = got["args"]
    assert args[0] == "torchrun"
    assert "--nnodes=1" in args and "--nproc_per_node=2" in args
    assert args[-1] == "/data/cfg.yaml"


# -- Phase 116: what the /v1 gateway needs each server to expose -----------------


def test_serve_templates_expose_what_the_gateway_reads(templates):
    """Replica balancing reads each server's /metrics, and the request log
    reports cached prompt tokens only when the server reports them. vLLM
    serves /metrics always but needs a flag for the cache detail; SGLang
    needs a flag for both; llama.cpp needs one for /metrics."""
    vllm = run_bootstrap(templates["vllm-serve"], ordered_values(
        templates["vllm-serve"], vllm_args()))["args"]
    assert "--enable-prompt-tokens-details" in vllm
    sglang = run_bootstrap(templates["sglang-serve"], ordered_values(
        templates["sglang-serve"],
        {"model_id": "meta-llama/Llama-3.1-8B-Instruct"}))["args"]
    assert "--enable-metrics" in sglang and "--enable-cache-report" in sglang
    assert "--metrics" in templates["llamacpp-serve"].command


def test_sglang_lora_server_takes_the_loopback_admin_key(templates):
    """SGLang 1.0 serves its LoRA endpoints only to a caller holding the
    server's admin key. The template and the client must agree on it, and
    it is passed only when LoRA is on."""
    from app.model_client import SGLANG_ADMIN_KEY
    t = templates["sglang-serve"]
    plain = run_bootstrap(t, ordered_values(
        t, {"model_id": "meta-llama/Llama-3.1-8B-Instruct"}))["args"]
    assert "--admin-api-key" not in plain
    lora = run_bootstrap(t, ordered_values(
        t, {"model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "enable_lora": True, "max_lora_rank": 16}))["args"]
    assert lora[lora.index("--admin-api-key") + 1] == SGLANG_ADMIN_KEY
