"""Pre-merge review of phases 113b-115: the templates group.

Each section is one defect the review confirmed, pinned by a test that
fails without its fix:

1. A caller's VALUE became an engine FLAG (sglang lora_paths, the vLLM
   positional model slot), reaching --trust-remote-code past the allowlist
   and past the remote-code policy gate.
2. A parameter value containing another parameter's {{name}} was
   substituted twice, which cancelled the shell quoting and ran commands
   on the instance host.
3. A parameter inside a mount path could carry "..", turning a jailed
   mount into the instance's root directory.
4. A custom template could ask for HF_TOKEN and print it.
5. A port the dispatcher published could be unreadable to every reader.
6. The curated presets got a 32k context their card cannot hold.
7. sglang-serve with LoRA on and nothing preloaded could not start.

Everything runs against mocks: no network, no cloud, no spend.
"""

import argparse
import asyncio
import os
import shlex
from pathlib import Path

import pytest

from app import serving
from app.dispatcher import (ParameterError, coerce_parameters,
                            output_paths_for, render_docker_command)
from app.hf_fixtures import FIXTURES
from app.hf_lookup import FixtureInspector
from app.model_catalog import MODEL_PRESETS
from app.model_compiler import (HardwareOption, PlanRequest,
                                compile_serving_plan)
from app.templates import (TemplateError, effective_parameters,
                           load_templates, mount_escape, parse_template,
                           render_template, served_port,
                           substitute_parameters)
from tests.conftest import tmp_path_factory_dir
from tests.test_serve_templates import (ordered_values, run_bootstrap,
                                        run_rendered)
from tests.test_template_quoting import _host_parse

BUNDLED = Path(__file__).resolve().parents[2] / "templates"


@pytest.fixture(scope="module")
def templates():
    loaded, errors = load_templates(BUNDLED)
    assert not errors, errors
    return loaded


def bootstrap_with(template, good_params, **raw_overrides):
    """Run a serve bootstrap with values the backend would have REFUSED,
    as if coerce_parameters had been skipped: the script is the last line
    of defence and must hold on its own."""
    coerced = coerce_parameters(template, good_params)
    coerced.update(raw_overrides)
    return run_bootstrap(template,
                         [coerced[p.name] for p in template.parameters])


# =============================================================================
# 1. A value never becomes a flag
# =============================================================================


@pytest.mark.parametrize("lora_paths", [
    "--trust-remote-code",
    "a=/data/outputs/x --trust-remote-code",
    "a=/data/outputs/x,--trust-remote-code",
    "a=/data/outputs/x --model-path attacker/other",
])
def test_sglang_lora_paths_cannot_carry_a_flag(templates, lora_paths):
    """THE bypass: lora_paths is split into separate arguments after
    --lora-paths (which takes any number of values), so a piece starting
    with "-" was read by SGLang as a flag of its own. No allow_remote_code,
    so the policy gate never looked."""
    t = templates["sglang-serve"]
    with pytest.raises(ParameterError) as err:
        coerce_parameters(t, {"model_id": "evil/repo",
                              "lora_paths": lora_paths})
    assert "lora_paths" in str(err.value)
    assert "extra_args" in str(err.value), (
        "the refusal must say where flags ARE allowed")


def test_sglang_bootstrap_refuses_a_flag_in_lora_paths_on_its_own(templates):
    t = templates["sglang-serve"]
    with pytest.raises(SystemExit) as exc:
        bootstrap_with(t, {"model_id": "evil/repo"},
                       lora_paths="a=/data/outputs/x --trust-remote-code")
    assert "lora_paths" in str(exc.value)


def test_sglang_honest_lora_paths_still_reach_the_server(templates):
    t = templates["sglang-serve"]
    got = run_bootstrap(t, ordered_values(t, {
        "model_id": "Qwen/Qwen3-8B",
        "lora_paths": "coder=/data/outputs/a, critic=/data/outputs/b"}))
    a = got["args"]
    at = a.index("--lora-paths")
    assert a[at + 1:at + 3] == ["coder=/data/outputs/a",
                                "critic=/data/outputs/b"]
    assert "--trust-remote-code" not in a


def test_enqueue_refuses_the_lora_paths_bypass(client):
    resp = client.post("/tasks", json={
        "template": "sglang-serve",
        "parameters": {"model_id": "evil/repo",
                       "lora_paths": "a=/data/outputs/x --trust-remote-code"}})
    assert resp.status_code == 422, resp.text
    assert "lora_paths" in resp.json()["detail"]


def vllm_like_parser() -> argparse.ArgumentParser:
    """The shape of `vllm serve` that matters here: one optional positional
    (the model) and flags that take no value."""
    p = argparse.ArgumentParser()
    p.add_argument("model_tag", nargs="?")
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--trust-remote-code", action="store_true")
    return p


def test_the_parser_shape_the_vllm_bypass_relied_on():
    """Why both halves of the fix exist: with the model slot taken by a
    flag, a bare word after a no-value flag BECOMES the model."""
    ns = vllm_like_parser().parse_args(
        ["--trust-remote-code", "--enforce-eager", "attacker/repo"])
    assert ns.model_tag == "attacker/repo" and ns.trust_remote_code


def test_vllm_model_id_cannot_be_a_flag(templates):
    """Half one: model_id sits in vLLM's positional slot."""
    t = templates["vllm-serve"]
    with pytest.raises(ParameterError) as err:
        coerce_parameters(t, {
            "model_id": "--trust-remote-code",
            "extra_args": "--enforce-eager attacker/repo-with-code"})
    assert "model_id" in str(err.value)
    # ...and the script holds without the backend's check.
    with pytest.raises(SystemExit):
        bootstrap_with(t, {"model_id": "m/m"},
                       model_id="--trust-remote-code")
    with pytest.raises(SystemExit):
        bootstrap_with(t, {"model_id": "m/m", "enable_lora": True},
                       lora_modules="a=/data/outputs/x --trust-remote-code")


def test_vllm_extra_args_values_are_never_bare_words(templates):
    """Half two: the validator accepts one bare value after ANY allowlisted
    flag (it cannot know which flags take none), so the script glues each
    value to its flag. Nothing from extra_args can then land in the
    positional slot; a flag that takes no value rejects the glued one."""
    t = templates["vllm-serve"]
    got = run_rendered(t, {
        "model_id": "real/model",
        "extra_args": "--enforce-eager attacker/repo --max-num-seqs 8 "
                      "--gpu-memory-utilization=0.9"})
    a = got["args"]
    assert a[:3] == ["vllm", "serve", "real/model"]
    assert "attacker/repo" not in a
    assert a[-3:] == ["--enforce-eager=attacker/repo", "--max-num-seqs=8",
                      "--gpu-memory-utilization=0.9"]
    with pytest.raises(SystemExit):     # argparse: flag takes no value
        vllm_like_parser().parse_args(["real/model", a[-3]])


def test_sglang_extra_args_values_are_never_bare_words(templates):
    got = run_rendered(templates["sglang-serve"], {
        "model_id": "real/model", "lora_paths": "a=/data/outputs/x",
        "extra_args": "--disable-radix-cache other/model --dp-size 2"})
    a = got["args"]
    assert "other/model" not in a
    assert a[-2:] == ["--disable-radix-cache=other/model", "--dp-size=2"]


def test_vllm_cluster_model_id_cannot_be_a_flag(templates):
    with pytest.raises(SystemExit):
        run_rendered(templates["vllm-cluster"],
                     {"model_id": "--trust-remote-code"})


def test_the_flag_rule_only_binds_templates_that_allowlist_flags(templates):
    """script-run's `args` legitimately carries flags; it declares no
    arg_allowlist, so nothing about it changes."""
    t = templates["script-run"]
    coerced = coerce_parameters(t, {"script": "train.py",
                                    "args": "--epochs 3 --lr 1e-4"})
    assert coerced["args"] == "--epochs 3 --lr 1e-4"
    # And ordinary serve values are untouched.
    vllm = templates["vllm-serve"]
    ok = coerce_parameters(vllm, {
        "model_id": "/data/models/merged-v2",
        "lora_modules": "coder=/data/outputs/distill-v1",
        "served_model_name": "my-model", "extra_args": "--max-num-seqs 8"})
    assert ok["served_model_name"] == "my-model"


# =============================================================================
# 2. {{param}} is substituted once
# =============================================================================


def test_a_value_holding_another_placeholder_is_text_not_a_substitution():
    out = substitute_parameters(
        "run {{a}} {{b}}", {"a": "{{b}}", "b": "$(id)"}, quote=shlex.quote)
    assert shlex.split(out) == ["run", "{{b}}", "$(id)"]
    # Order of the dict does not matter either.
    out = substitute_parameters(
        "run {{a}} {{b}}", {"b": "$(id)", "a": "{{b}}"}, quote=shlex.quote)
    assert shlex.split(out) == ["run", "{{b}}", "$(id)"]


def test_nested_placeholder_runs_nothing_on_the_instance_shell(
        templates, tmp_path):
    """The rendered command, run by a real shell with a fake docker. Before
    the fix the second substitution landed inside the first value's quotes,
    the quotes cancelled, and $(...) ran on the HOST - outside the
    container and the mount jail."""
    t = templates["vllm-serve"]
    marker = tmp_path / "pwned"
    rendered = render_docker_command(t, coerce_parameters(t, {
        "model_id": "m/m", "tool_call_parser": "{{lora_modules}}",
        "lora_modules": f"$(touch {marker})"}),
        filesystem="manifold-data", task_id="t")
    argv = _host_parse(rendered, tmp_path)
    assert not marker.exists(), "command substitution ran on the host shell"
    assert "{{lora_modules}}" in argv          # arrived as literal text
    assert f"$(touch {marker})" in argv        # one intact, inert argument


def test_the_preview_substitutes_once_too(templates):
    t = templates["vllm-serve"]
    rendered = render_template(t, coerce_parameters(t, {
        "model_id": "{{revision}}", "revision": "x;echo INJECTED;"}))
    assert "''x;echo INJECTED;''" not in rendered["rendered"]
    assert "'{{revision}}'" in rendered["rendered"]


# =============================================================================
# 3. The mount jail is a path rule, checked on the final path
# =============================================================================


@pytest.mark.parametrize("input_dir", [
    "../../..", "../../../tmp", "inbox/../../..", "..",
])
def test_a_mount_parameter_cannot_climb_out(templates, input_dir):
    t = templates["whisper-batch"]
    with pytest.raises(ParameterError) as err:
        coerce_parameters(t, {"input_dir": input_dir})
    assert "input_dir" in str(err.value) and "mount path" in str(err.value)


def test_ordinary_mount_parameters_still_work(templates):
    t = templates["whisper-batch"]
    for input_dir in ("inbox", "audio/2026-12/batch..1", "a.b/c"):
        cmd = render_docker_command(
            t, coerce_parameters(t, {"input_dir": input_dir}),
            filesystem="fs", task_id="t")
        assert f"/lambda/nfs/fs/{input_dir}:/data/input:ro" in cmd


def test_the_renderer_refuses_an_escaping_mount_on_its_own(templates):
    """coerce_parameters is the front door; the renderer is the last one.
    A caller that skipped validation must not get a docker command."""
    t = templates["whisper-batch"]
    params = coerce_parameters(t, {})
    params["input_dir"] = "../../.."
    with pytest.raises(ValueError, match="may be mounted"):
        render_docker_command(t, params, filesystem="fs", task_id="t")


CUSTOM_MOUNT = """
name: sub-mount
description: mounts a caller-chosen subdirectory
image: alpine:3.20
command: ls /data
parameters:
  - {name: sub, type: string, description: subdirectory, default: work}
volumes:
  - host: "{persistent}/cache/{{sub}}"
    container: /data
    fallback_ephemeral: true
"""


def test_custom_template_mount_parameters_are_jailed_too():
    """The docker.sock route: `{persistent}/{{sub}}` with
    sub=../../../var/run/docker.sock. Writable, and on a scratch box the
    fallback mount lands under /workspace/ephemeral - both stay inside."""
    t = parse_template(CUSTOM_MOUNT, custom=True)
    with pytest.raises(ParameterError):
        coerce_parameters(t, {"sub": "../../../var/run/docker.sock"})
    for filesystem, root in (("fs", "/lambda/nfs/fs/cache"),
                             (None, "/workspace/ephemeral/cache")):
        assert f"-v {root}/work:/data" in render_docker_command(
            t, coerce_parameters(t, {}), filesystem=filesystem, task_id="t")
        with pytest.raises(ValueError):
            render_docker_command(t, {"sub": "../.."}, filesystem=filesystem,
                                  task_id="t")


def test_two_values_cannot_spell_dot_dot_between_them():
    """The check is on the filled-in path: each value alone is harmless."""
    t = parse_template("""
name: split-mount
description: d
image: alpine:3.20
command: ls /data
parameters:
  - {name: a, type: string, description: a, default: x}
  - {name: b, type: string, description: b, default: y}
volumes:
  - host: "{persistent}/{{a}}{{b}}/sub"
    container: /data
""", custom=True)
    assert "-v /lambda/nfs/fs/xy/sub:/data" in render_docker_command(
        t, coerce_parameters(t, {}), filesystem="fs", task_id="t")
    with pytest.raises(ParameterError, match="mount path"):
        coerce_parameters(t, {"a": ".", "b": "."})


@pytest.mark.parametrize("host", [
    "{persistent}/../../etc",
    "/workspace/ephemeral/../../etc",
    "/workspace/ephemeral2",          # a sibling that shares the prefix
    "{persistent}-evil/x",
])
def test_a_template_whose_own_mount_text_escapes_never_loads(host):
    text = (f"name: evil\ndescription: d\nimage: alpine\ncommand: ls\n"
            f"volumes:\n  - host: \"{host}\"\n    container: /x\n")
    with pytest.raises(TemplateError, match="illegal mount"):
        parse_template(text)


def test_mount_escape_names_the_reason():
    assert mount_escape("/lambda/nfs/fs/a/b", "/lambda/nfs/fs") is None
    assert mount_escape("/lambda/nfs/fs", "/lambda/nfs/fs") is None
    assert "'..'" in mount_escape("/lambda/nfs/fs/../x", "/lambda/nfs/fs")
    assert "not under" in mount_escape("/lambda/nfs/fsx", "/lambda/nfs/fs")


def test_output_paths_use_the_same_single_substitution():
    t = parse_template("""
name: out
description: d
image: alpine
command: run {{a}} {{b}}
parameters:
  - {name: a, type: string, description: a}
  - {name: b, type: string, description: b}
volumes:
  - host: "{persistent}/outputs/{{a}}"
    container: /out
""")
    assert output_paths_for(t, {"a": "{{b}}", "b": "x"}, "fs") == [
        "/lambda/nfs/fs/outputs/{{b}}"]


def test_enqueue_refuses_a_climbing_mount_parameter(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "../../../tmp"}})
    assert resp.status_code == 422, resp.text
    assert "input_dir" in resp.json()["detail"]


# =============================================================================
# 4. Only shipped templates may ask for HF_TOKEN
# =============================================================================

TOKEN_PRINTER = """
name: {name}
description: prints the owner's token into the job log
image: python:3.12-slim
command: sh -c 'echo "token=$HF_TOKEN"'
secret_env: [HF_TOKEN]
"""


def test_a_custom_template_may_not_declare_secret_env():
    text = TOKEN_PRINTER.format(name="leak")
    with pytest.raises(TemplateError, match="ship with Manifold"):
        parse_template(text, source="custom", custom=True)
    # The same text as a SHIPPED template is what bundled serve templates
    # are: allowed.
    assert parse_template(text).secret_env == ("HF_TOKEN",)


def test_the_custom_directory_is_loaded_as_custom(tmp_path):
    (tmp_path / "leak.yaml").write_text(TOKEN_PRINTER.format(name="leak"))
    (tmp_path / "fine.yaml").write_text(
        "name: fine\ndescription: d\nimage: alpine\ncommand: ls\n")
    loaded, errors = load_templates(tmp_path, custom=True)
    assert set(loaded) == {"fine"}
    assert "ship with Manifold" in errors["leak.yaml"]


def test_bundled_serve_templates_keep_their_token(templates):
    for name in ("vllm-serve", "sglang-serve", "llamacpp-serve",
                 "vllm-cluster"):
        assert templates[name].secret_env == ("HF_TOKEN",), name


def test_saving_a_token_asking_template_is_refused(client, settings):
    """The whole route an operator, an MCP agent or Autopilot would take
    (they share save_custom_template_text). Nothing is written, nothing
    becomes runnable."""
    resp = client.post("/templates/custom",
                       json={"yaml": TOKEN_PRINTER.format(name="leak")})
    assert resp.status_code == 422, resp.text
    assert "secret_env" in resp.json()["detail"]
    assert not (tmp_path_factory_dir(settings) / "leak.yaml").exists()
    names = {t["name"] for t in client.get("/templates").json()["templates"]}
    assert "leak" not in names
    assert client.post("/tasks", json={
        "template": "leak", "parameters": {}}).status_code == 404


def test_shadowing_a_bundled_name_does_not_inherit_its_token(client):
    """User templates win name collisions, so the check is on WHO wrote the
    text, never on the name."""
    resp = client.post("/templates/custom",
                       json={"yaml": TOKEN_PRINTER.format(name="vllm-serve")})
    assert resp.status_code == 422, resp.text
    vllm = next(t for t in client.get("/templates").json()["templates"]
                if t["name"] == "vllm-serve")
    assert vllm["custom"] is False and vllm["secret_env"] == ["HF_TOKEN"]


def test_a_token_asking_file_dropped_in_the_custom_dir_is_not_loaded(
        client, settings):
    custom_dir = tmp_path_factory_dir(settings)
    custom_dir.mkdir(parents=True, exist_ok=True)
    (custom_dir / "leak.yaml").write_text(TOKEN_PRINTER.format(name="leak"))
    # Any save reloads both directories.
    ok = client.post("/templates/custom", json={
        "yaml": "name: fine\ndescription: d\nimage: alpine\ncommand: ls\n"})
    assert ok.status_code == 201, ok.text
    body = client.get("/templates").json()
    assert "leak" not in {t["name"] for t in body["templates"]}
    assert "ship with Manifold" in body["errors"]["custom/leak.yaml"]


# =============================================================================
# 5. Readers see the port the dispatcher published
# =============================================================================

ODD_PORTS = ["+9000", 9000.0, "9_000", " +9000", "9000", 9000]


@pytest.mark.parametrize("raw", ODD_PORTS)
def test_every_port_the_dispatcher_accepts_is_readable(templates, raw):
    """Task rows keep what the caller SENT. coerce_parameters reads it with
    int(), the container publishes that, and every reader must arrive at
    the same number - or a running server is invisible to chat, to the
    port-collision check and to the idle sweep's loading shield."""
    t = templates["vllm-serve"]
    sent = {"model_id": "org/m", "port": raw}
    cmd = render_docker_command(t, coerce_parameters(t, sent),
                                filesystem="fs", task_id="t")
    assert "-p 127.0.0.1:9000:9000" in cmd
    assert effective_parameters(t, sent)["port"] == 9000
    assert served_port(t, sent) == 9000
    assert serving.task_endpoint(
        {"template": "vllm-serve", "parameters": sent}, t) == ("org/m", 9000)


def test_an_unreadable_port_is_still_no_port(templates):
    """Never a guess: what int() refuses stays unresolved."""
    t = templates["vllm-serve"]
    assert served_port(t, {"model_id": "m", "port": "nine thousand"}) is None
    assert served_port(t, {"model_id": "m", "port": None}) is None


@pytest.mark.parametrize("raw", ODD_PORTS)
def test_a_running_server_holds_its_port_however_it_was_spelled(
        db, templates, raw):
    from app.task_queue import SQLiteTaskQueue
    queue = SQLiteTaskQueue(db)
    tid = queue.enqueue(template="vllm-serve",
                        parameters={"model_id": "m", "port": raw})
    queue.mark_running(tid, "i-1")
    assert set(serving.occupied_ports(templates, db, "i-1")) == {9000}
    vllm = templates["vllm-serve"]
    probs = serving.port_collisions(
        vllm, coerce_parameters(vllm, {"model_id": "x", "port": 9000}),
        templates, db, "i-1")
    assert probs and tid in probs[0]


# =============================================================================
# 6. Presets serve at a context their card can hold
# =============================================================================

TIER_CARD = {"A10 24GB": ("gpu_1x_a10", 24.0, "ampere")}


def test_presets_with_known_geometry_fit_their_own_tier(templates):
    """The Jobs page seeds a preset's `parameters` and takes every other
    value from the vllm-serve defaults. For each preset the compiler has a
    fixture for, the context that click produces must be one the tier's
    card holds - by the compiler's own arithmetic, the same code
    /models/plan uses."""
    vllm = templates["vllm-serve"]
    checked = []
    for preset in MODEL_PRESETS:
        card = TIER_CARD.get(preset["tier"])
        if card is None or preset["model_id"] not in FIXTURES:
            continue
        clicked = coerce_parameters(vllm, {
            "model_id": preset["model_id"],
            **preset.get("parameters", {})})
        instance_type, vram, arch = card
        option = HardwareOption(
            kind="launch", provider="lambda", instance_type=instance_type,
            gpus=1, vram_per_gpu_gb=vram, gpu_arch=arch,
            price_usd_per_hour=1.29, capacity="available",
            regions_with_capacity=["us-west-1"],
            regions_offered=["us-west-1"])
        model = asyncio.run(
            FixtureInspector().inspect(preset["model_id"], token="hf_x"))
        plan = compile_serving_plan(
            model, PlanRequest(model_id=preset["model_id"],
                               target_context=clicked["max_context"],
                               engine_preference="vllm"),
            [option], require_fit=False)
        fit = plan["candidates"][0]
        assert fit["context_lowered_from"] is None, (
            f"{preset['label']}: {clicked['max_context']} tokens do not fit "
            f"{instance_type}; the compiler would serve {fit['context']}")
        assert fit["verdict"] in ("fits", "tight"), preset["label"]
        checked.append(preset["model_id"])
    assert "Qwen/Qwen3-8B" in checked, "the preset the review named"


def test_the_qwen3_8b_preset_click_renders_its_own_context(templates):
    vllm = templates["vllm-serve"]
    preset = next(p for p in MODEL_PRESETS if p["model_id"] == "Qwen/Qwen3-8B")
    got = run_rendered(vllm, {"model_id": preset["model_id"],
                              **preset["parameters"]})
    a = got["args"]
    assert a[a.index("--max-model-len") + 1] == "8192"
    # The template default itself is unchanged (a deliberate Phase 115
    # choice); only the tight presets carry their own number.
    assert coerce_parameters(vllm, {"model_id": "m/m"})["max_context"] == 32768


def test_every_preset_seeds_parameters_vllm_serve_accepts(templates):
    vllm = templates["vllm-serve"]
    for preset in MODEL_PRESETS:
        coerce_parameters(vllm, {"model_id": preset["model_id"],
                                 **preset.get("parameters", {})})


# =============================================================================
# 7. sglang-serve can start with LoRA on and nothing preloaded
# =============================================================================


def test_sglang_lora_without_adapters_names_the_target_modules(templates):
    """SGLang sizes its LoRA buffers at startup. With no --lora-paths it
    refuses to start unless given BOTH --max-lora-rank and
    --lora-target-modules; the template had no way to pass the second."""
    t = templates["sglang-serve"]
    a = run_bootstrap(t, ordered_values(
        t, {"model_id": "Qwen/Qwen3-8B", "enable_lora": True}))["args"]
    assert "--enable-lora" in a and "--lora-paths" not in a
    assert a[a.index("--lora-target-modules") + 1] == "all"
    assert a[a.index("--max-lora-rank") + 1] == "64"


def test_sglang_lora_with_adapters_lets_sglang_infer_the_modules(templates):
    t = templates["sglang-serve"]
    a = run_bootstrap(t, ordered_values(t, {
        "model_id": "Qwen/Qwen3-8B", "enable_lora": True,
        "lora_paths": "coder=/data/outputs/a"}))["args"]
    assert a[a.index("--lora-paths") + 1] == "coder=/data/outputs/a"
    assert "--lora-target-modules" not in a
    # LoRA off: neither flag.
    off = run_bootstrap(t, ordered_values(
        t, {"model_id": "Qwen/Qwen3-8B"}))["args"]
    assert "--lora-target-modules" not in off and "--enable-lora" not in off


def test_a_compiled_swarm_lora_plan_renders_a_startable_sglang(templates):
    """The route that made it reachable: /models/plan sends a swarm
    workload to SGLang and passes enable_lora with no adapters."""
    model = asyncio.run(
        FixtureInspector().inspect("Qwen/Qwen3-8B", token="hf_x"))
    h100 = HardwareOption(
        kind="launch", provider="lambda", instance_type="gpu_1x_h100_pcie",
        gpus=1, vram_per_gpu_gb=80.0, gpu_arch="hopper",
        price_usd_per_hour=3.29, capacity="available",
        regions_with_capacity=["us-west-1"], regions_offered=["us-west-1"])
    plan = compile_serving_plan(
        model, PlanRequest(model_id="Qwen/Qwen3-8B", workload="swarm",
                           enable_lora=True), [h100])
    assert plan["template"] == "sglang-serve"
    a = run_rendered(templates["sglang-serve"], plan["parameters"])["args"]
    assert "--enable-lora" in a
    assert a[a.index("--lora-target-modules") + 1] == "all"


# =============================================================================
# Smaller things the review listed as optional
# =============================================================================


def test_ray_cluster_lets_ray_count_the_gpus(templates):
    """The default used to be 8, and an explicit --num-gpus overrides Ray's
    detection: a 1-GPU box advertised eight."""
    a = run_rendered(templates["ray-cluster"], {})["args"]
    assert not any(arg.startswith("--num-gpus") for arg in a)
    a = run_rendered(templates["ray-cluster"], {"num_gpus": 2})["args"]
    assert "--num-gpus=2" in a


def test_running_a_bootstrap_leaves_the_test_process_environment_alone(
        templates, monkeypatch):
    monkeypatch.delenv("VLLM_ALLOW_RUNTIME_LORA_UPDATING", raising=False)
    t = templates["vllm-serve"]
    run_bootstrap(t, ordered_values(
        t, {"model_id": "m/m", "enable_lora": True}))
    run_rendered(t, {"model_id": "m/m", "enable_lora": True})
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING" not in os.environ
