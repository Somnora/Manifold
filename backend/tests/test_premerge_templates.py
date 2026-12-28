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
4. An operator or an Autopilot brain could save a template that asks for
   HF_TOKEN and prints it. (Saving one is the admin's; the owner still can.)
5. A port the dispatcher published could be unreadable to every reader.
6. The curated presets got a 32k context their card cannot hold.
7. sglang-serve with LoRA on and nothing preloaded could not start.
8. A {{placeholder}} written INSIDE a quoted string cannot be shell-quoted,
   so a value there was run by the instance's own shell (gpu-smoke,
   nanogpt-pretrain, and any custom template written the same way).

Everything runs against mocks: no network, no cloud, no spend.
"""

import argparse
import asyncio
import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import serving
from app.dispatcher import (ParameterError, coerce_parameters,
                            output_paths_for, render_docker_command)
from app.hf_fixtures import FIXTURES
from app.hf_lookup import FixtureInspector
from app.model_catalog import MODEL_PRESETS, presets
from app.model_compiler import (HardwareOption, PlanRequest,
                                compile_serving_plan)
from app.main import create_app
from app.templates import (AUTOPILOT_AUTHOR, TemplateError,
                           effective_parameters, is_plain_value,
                           load_templates, mount_escape, parse_template,
                           quoted_placeholders, render_template, served_port,
                           substitute_parameters)
from tests.conftest import (make_settings, mock_connect_fn,
                            tmp_path_factory_dir)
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
    """Half two: the backend refuses a bare value after a flag that takes
    none (engine_options.py), and the script holds on its own: it glues each
    value to its flag. Nothing from extra_args can then land in the
    positional slot; a flag that takes no value rejects the glued one."""
    t = templates["vllm-serve"]
    extra = ("--enforce-eager attacker/repo --max-num-seqs 8 "
             "--gpu-memory-utilization=0.9")
    with pytest.raises(ParameterError, match="takes no value"):
        coerce_parameters(t, {"model_id": "real/model", "extra_args": extra})
    got = bootstrap_with(t, {"model_id": "real/model"}, extra_args=extra)
    a = got["args"]
    assert a[:3] == ["vllm", "serve", "real/model"]
    assert "attacker/repo" not in a
    assert a[-3:] == ["--enforce-eager=attacker/repo", "--max-num-seqs=8",
                      "--gpu-memory-utilization=0.9"]
    with pytest.raises(SystemExit):     # argparse: flag takes no value
        vllm_like_parser().parse_args(["real/model", a[-3]])


def test_sglang_extra_args_values_are_never_bare_words(templates):
    t = templates["sglang-serve"]
    good = {"model_id": "real/model", "lora_paths": "a=/data/outputs/x"}
    extra = "--disable-radix-cache other/model --dp-size 2"
    with pytest.raises(ParameterError, match="takes no value"):
        coerce_parameters(t, {**good, "extra_args": extra})
    got = bootstrap_with(t, good, extra_args=extra)
    a = got["args"]
    assert "other/model" not in a
    assert a[-2:] == ["--disable-radix-cache=other/model", "--dp-size=2"]


@pytest.mark.parametrize("model_id", [
    "--trust-remote-code", " --trust-remote-code", "-x"])
def test_vllm_cluster_model_id_cannot_be_a_flag(templates, model_id):
    """vllm-cluster declares no arg_allowlist, so the rule that covers
    vllm-serve did not bind it: the flag was accepted, queued, and refused
    only by the script on a booted multi-GPU box. A model id is never a
    flag, in any template, and the BACKEND says so."""
    t = templates["vllm-cluster"]
    with pytest.raises(ParameterError, match="not a model"):
        coerce_parameters(t, {"model_id": model_id})
    # The script still holds on its own, for a caller that skipped the
    # backend check.
    with pytest.raises(SystemExit):
        bootstrap_with(t, {"model_id": "org/model"}, model_id=model_id)


def test_enqueue_refuses_a_flag_as_the_cluster_model(client):
    resp = client.post("/tasks", json={
        "template": "vllm-cluster",
        "parameters": {"model_id": "--trust-remote-code"}})
    assert resp.status_code == 422, resp.text
    assert "model_id" in resp.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []


def test_honest_cluster_models_are_untouched(templates):
    t = templates["vllm-cluster"]
    for model_id in ("deepseek-ai/DeepSeek-R1", "/data/models/merged-v2",
                     "org/some-model-v2"):
        assert coerce_parameters(t, {"model_id": model_id})[
            "model_id"] == model_id


def test_the_model_rule_binds_a_custom_template_too():
    t = parse_template("""
name: my-server
description: d
image: alpine
command: serve {{model_id}} {{args}}
parameters:
  - {name: model_id, type: string, description: the model}
  - {name: args, type: string, description: flags for serve, default: ""}
""")
    with pytest.raises(ParameterError, match="not a model"):
        coerce_parameters(t, {"model_id": "--trust-remote-code"})
    # Only model_id: another parameter of a template with no allowlist may
    # still carry flags (that is what script-run's `args` is for).
    assert coerce_parameters(t, {"model_id": "a/b", "args": "--fast"})[
        "args"] == "--fast"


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
    t = parse_template(CUSTOM_MOUNT)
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
""")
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
# 4. Saving a template that asks for HF_TOKEN takes the admin role
# =============================================================================

TOKEN_PRINTER = """
name: {name}
description: prints the owner's token into the job log
image: python:3.12-slim
command: sh -c 'echo "token=$HF_TOKEN"'
secret_env: [HF_TOKEN]
"""

GATED_DOWNLOAD = """
name: gated-download
description: download a gated model with the owner's token
image: python:3.12-slim
command: python3 -c 'print(1)'
secret_env: [HF_TOKEN]
"""

OWNER_TOKEN = "owner-token-for-tests"


@pytest.mark.parametrize("author", ["operator", "viewer", AUTOPILOT_AUTHOR,
                                    "", "no-such-role"])
def test_only_an_admin_may_save_a_template_that_declares_secret_env(author):
    with pytest.raises(TemplateError, match="only an admin"):
        parse_template(TOKEN_PRINTER.format(name="leak"), source="custom",
                       author_role=author)


def test_an_admin_and_a_file_on_disk_may_declare_secret_env():
    text = GATED_DOWNLOAD
    assert parse_template(text, author_role="admin").secret_env == (
        "HF_TOKEN",)
    # No author: a file read from disk, or a spec frozen in a run capsule.
    assert parse_template(text).secret_env == ("HF_TOKEN",)


def test_any_author_may_save_a_template_that_asks_for_no_secret():
    text = "name: fine\ndescription: d\nimage: alpine\ncommand: ls\n"
    for author in ("operator", AUTOPILOT_AUTHOR, "admin"):
        assert parse_template(text, author_role=author).secret_env == ()


def test_bundled_serve_templates_keep_their_token(templates):
    for name in ("vllm-serve", "sglang-serve", "llamacpp-serve",
                 "vllm-cluster"):
        assert templates[name].secret_env == ("HF_TOKEN",), name


def test_the_owner_in_open_mode_can_still_save_a_token_template(
        client, settings):
    """Single-user mode (no API token configured): the one user is the
    owner. The first fix refused secret_env to every custom template, which
    took the documented Phase 114 feature away from the owner too - no
    batch job could download a gated model any more."""
    resp = client.post("/templates/custom", json={"yaml": GATED_DOWNLOAD})
    assert resp.status_code == 201, resp.text
    assert resp.json()["template"]["secret_env"] == ["HF_TOKEN"]
    assert (tmp_path_factory_dir(settings) / "gated-download.yaml").exists()
    listed = client.get("/templates").json()
    assert listed["errors"] == {}
    mine = next(t for t in listed["templates"]
                if t["name"] == "gated-download")
    assert mine["custom"] is True and mine["secret_env"] == ["HF_TOKEN"]


def test_a_token_template_already_on_disk_still_loads(tmp_path):
    """Files in the custom-templates directory are not re-judged at load:
    only a save knows who is asking."""
    (tmp_path / "gated-download.yaml").write_text(GATED_DOWNLOAD)
    loaded, errors = load_templates(tmp_path)
    assert errors == {}
    assert loaded["gated-download"].secret_env == ("HF_TOKEN",)


@pytest.fixture
def team(tmp_path, mock_client, mock_storage, mock_sidecar):
    """Team mode: an owner token is configured, so every request has a
    role. Yields (owner client, mint(name, role) -> client, custom dir)."""
    custom_dir = tmp_path / "custom-templates"
    app = create_app(
        make_settings(tmp_path, api_token=OWNER_TOKEN),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        custom_templates_dir=custom_dir,
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env",
    )
    with TestClient(app, headers={
            "Authorization": f"Bearer {OWNER_TOKEN}"}) as owner:

        def mint(name, role):
            resp = owner.post("/principals", json={"name": name,
                                                   "role": role})
            assert resp.status_code == 201, resp.text
            c = TestClient(app)
            c.headers.update(
                {"Authorization": f"Bearer {resp.json()['token']}"})
            return c

        yield owner, mint, custom_dir


def test_an_operator_cannot_save_a_token_asking_template(team):
    """The reviewed hole: saving a template takes only the operator role,
    and the template's command is the operator's own."""
    owner, mint, custom_dir = team
    operator = mint("worker", "operator")
    resp = operator.post("/templates/custom",
                         json={"yaml": TOKEN_PRINTER.format(name="leak")})
    assert resp.status_code == 422, resp.text
    assert "only an admin" in resp.json()["detail"]
    assert "operator" in resp.json()["detail"]
    assert not (custom_dir / "leak.yaml").exists()
    names = {t["name"] for t in owner.get("/templates").json()["templates"]}
    assert "leak" not in names
    assert operator.post("/tasks", json={
        "template": "leak", "parameters": {}}).status_code == 404
    # The operator's ordinary templates are untouched.
    ok = operator.post("/templates/custom", json={
        "yaml": "name: fine\ndescription: d\nimage: alpine\ncommand: ls\n"})
    assert ok.status_code == 201, ok.text


def test_the_owner_and_a_minted_admin_can_save_one_in_team_mode(team):
    owner, mint, custom_dir = team
    resp = owner.post("/templates/custom", json={"yaml": GATED_DOWNLOAD})
    assert resp.status_code == 201, resp.text
    admin = mint("second-admin", "admin")
    resp = admin.post("/templates/custom",
                      json={"yaml": GATED_DOWNLOAD.replace(
                          "gated-download", "gated-two")})
    assert resp.status_code == 201, resp.text


def test_an_operator_cannot_rewrite_an_admins_token_template(team):
    """Keeping the admin's secret_env line and swapping the command is the
    same request as writing a new token-asking template."""
    owner, mint, custom_dir = team
    assert owner.post("/templates/custom",
                      json={"yaml": GATED_DOWNLOAD}).status_code == 201
    operator = mint("worker", "operator")
    resp = operator.post("/templates/custom", json={
        "yaml": TOKEN_PRINTER.format(name="gated-download")})
    assert resp.status_code == 422, resp.text
    on_disk = (custom_dir / "gated-download.yaml").read_text()
    assert on_disk == GATED_DOWNLOAD            # the admin's file, unchanged
    assert "echo" not in on_disk


def test_an_operator_shadowing_a_bundled_name_inherits_no_token(team):
    """User templates win name collisions, so the check is on WHO is
    saving, never on the name."""
    owner, mint, custom_dir = team
    operator = mint("worker", "operator")
    resp = operator.post("/templates/custom", json={
        "yaml": TOKEN_PRINTER.format(name="vllm-serve")})
    assert resp.status_code == 422, resp.text
    vllm = next(t for t in owner.get("/templates").json()["templates"]
                if t["name"] == "vllm-serve")
    assert vllm["custom"] is False and vllm["secret_env"] == ["HF_TOKEN"]


def test_autopilot_cannot_save_a_token_asking_template(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    """Autopilot's save_template has no approval gate, and a brain acts on
    text it reads. Its saves are never an admin's - here in OPEN mode,
    where the person who started the run is the owner."""
    from app.model_client import MockModelClient
    from tests.test_auto_manage import _fast
    from tests.test_local_hub import DONE, wait_run

    class ScriptedBrain(MockModelClient):
        def __init__(self, lines):
            super().__init__()
            self.lines = list(lines)

        async def chat_stream(self, port, payload):
            chunk = {"choices": [{"delta": {"content": self.lines.pop(0)}}]}
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

    def save_line(yaml_text):
        return json.dumps({"thought": "save it", "action": "save_template",
                           "args": {"yaml": yaml_text}})

    plain = "name: fine\ndescription: d\nimage: alpine\ncommand: ls\n"
    brain = ScriptedBrain([save_line(TOKEN_PRINTER.format(name="leak")),
                           save_line(plain), DONE])
    custom_dir = tmp_path / "custom-templates"
    app = create_app(
        _fast(tmp_path), lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: MockModelClient(),
        notification_sender=lambda title, body: None,
        custom_templates_dir=custom_dir,
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env",
    )
    app.state.brains.resolve = lambda ref: (brain, "scripted", 0)
    with TestClient(app) as client:
        run = client.post("/autopilot/runs", json={
            "goal": "Make a template.", "brain": "local:x/scripted",
            "approve_actions": [],
        }).json()["run"]
        done = wait_run(client, run["id"])
        saves = [step["result"] for step in done["steps"]
                 if step["action"] == "save_template"]
        assert "only an admin" in saves[0]["error"]
        assert AUTOPILOT_AUTHOR in saves[0]["error"]
        assert not (custom_dir / "leak.yaml").exists()
        # Positive control: the same run saves an ordinary template.
        assert saves[1] == {
            "saved": "fine", "parameters": [],
            "hint": "run it with run_job now if the goal needs it"}
        names = {t["name"]
                 for t in client.get("/templates").json()["templates"]}
        assert "fine" in names and "leak" not in names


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
    for preset in presets():
        coerce_parameters(vllm, {"model_id": preset["model_id"],
                                 **preset["parameters"]})


@pytest.mark.parametrize("model, tool, reasoning", [
    ("Qwen/Qwen3-8B", "hermes", "qwen3"),
    ("Qwen/Qwen3-4B-Instruct-2507", "hermes", None),
    ("openai/gpt-oss-20b", "openai", "openai_gptoss"),
    ("Qwen/Qwen3.6-27B-FP8", "qwen3_coder", "qwen3"),
    ("HuggingFaceBio/Carbon-3B", "hermes", None),       # no family that we know
])
def test_a_preset_is_served_with_the_parsers_of_its_family(templates, model, tool, reasoning):
    """Phase 373: with vllm-serve's own values the thoughts of a model stand in
    its answers, and its tool calls arrive as plain text."""
    preset = next(p for p in presets() if p["model_id"] == model)
    a = run_rendered(templates["vllm-serve"],
                     {"model_id": model, **preset["parameters"]})["args"]
    assert a[a.index("--tool-call-parser") + 1] == tool
    assert (a[a.index("--reasoning-parser") + 1] if "--reasoning-parser" in a else None) == reasoning


def test_the_jobs_page_is_told_the_parsers_of_a_typed_model(client):
    def said(model):
        return client.get("/estimate/model-fit", params={
            "model": model, "instance_type": "gpu_1x_a10"}).json()["parsers"]

    assert said("Qwen/Qwen3-32B") == {
        "vllm": {"tool_call_parser": "hermes", "reasoning_parser": "qwen3"},
        "sglang": {"tool_call_parser": "qwen", "reasoning_parser": "qwen3"}}
    # Neither an unknown family nor somebody's own model is guessed.
    assert said("somebody/something-7b") is None
    assert said("/data/models/qwen3-tagger") is None


def test_the_shelf_keeps_what_a_preset_names_itself():
    by_id = {p["model_id"]: p["parameters"] for p in presets()}
    for preset in MODEL_PRESETS:
        assert by_id[preset["model_id"]].items() >= preset.get("parameters", {}).items()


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
# 8. A placeholder inside a quoted string cannot be shell-quoted
# =============================================================================

# Each {m} becomes a marker file path. If the file exists after the rendered
# command ran, the instance's shell executed part of a parameter VALUE.
HOST_PAYLOADS = [
    "$(touch {m})",
    "`touch {m}`",
    "x; touch {m};",
    'x"; touch {m}; "',
    "x' ; touch {m} ; '",
    "x\n touch {m}",
]

# Stands in for docker on the "instance": records nothing, runs nothing.
_INERT_DOCKER = "#!/bin/sh\nexit 0\n"


def _run_on_fake_instance(rendered: str, workdir: Path) -> None:
    """Run a rendered docker command the way the instance does - through a
    real shell - with a docker that does nothing."""
    bindir = workdir / "bin"
    bindir.mkdir(exist_ok=True)
    docker = bindir / "docker"
    docker.write_text(_INERT_DOCKER)
    docker.chmod(0o755)
    subprocess.run(["/bin/bash", "-c", rendered], cwd=workdir,
                   env={"PATH": f"{bindir}:{os.environ['PATH']}"},
                   capture_output=True)


def _string_parameter_cases():
    loaded, _ = load_templates(BUNDLED)
    return [(name, p.name) for name, t in sorted(loaded.items())
            for p in t.parameters if p.type == "string"]


@pytest.mark.parametrize("quoted_in,expected", [
    ("bash -c \"echo 'smoke {{note}}' > /out/x\"", {"note"}),
    ("bash -c 'echo {{note}}' argv0", {"note"}),
    ("bash -c 'echo \"$1\"' manifold {{note}}", set()),
    ("python train.py --out /data/{{run}} --n={{n}}", set()),
    ("bash -c 'it'\\''s {{a}}' x {{b}}", {"a"}),
    ("echo \\\"{{a}}\\\" \"{{b}}\"", {"b"}),
    ("bash -c \"a \\\" {{a}}\" {{b}}", {"a"}),
])
def test_quoted_placeholders_reads_the_command_like_a_shell(
        quoted_in, expected):
    assert quoted_placeholders(quoted_in) == expected


def test_plain_values_are_the_ones_shlex_leaves_alone():
    for value in ("ok", "models/roster", "run-2_final.v1", "a=b,c:d@e%f+g",
                  "", 15000, 0.5, True):
        assert is_plain_value(value), value
        assert shlex.quote(str(value)) in (str(value), "''")
    for value in ("two words", "$(id)", "`id`", "a;b", 'a"b', "a'b", "a\nb",
                  "a&b", "a|b", "a>b", "~", "*", "café"):
        assert not is_plain_value(value), value


def test_no_bundled_template_writes_a_placeholder_inside_quotes(templates):
    """gpu-smoke and nanogpt-pretrain did. Every bundled template now
    passes its parameters as arguments, where quoting works."""
    inside = {name: sorted(quoted_placeholders(t.command))
              for name, t in templates.items()
              if quoted_placeholders(t.command)}
    assert inside == {}


@pytest.mark.parametrize("template_name,param",
                         _string_parameter_cases())
def test_no_bundled_string_parameter_reaches_the_instance_shell(
        templates, tmp_path, template_name, param):
    """Every bundled template, every string parameter, every payload shape:
    whatever the backend accepts and renders, a real shell runs none of
    it. (A value the backend refuses is equally fine - nothing renders.)"""
    t = templates[template_name]
    for n, shape in enumerate(HOST_PAYLOADS):
        workdir = tmp_path / str(n)
        workdir.mkdir()
        marker = workdir / "MARK"
        values = {q.name: "x/y" for q in t.parameters
                  if q.required and q.type == "string"}
        if template_name == "llamacpp-serve":
            values["model"] = "a/b:Q4"
        values[param] = shape.format(m=marker)
        try:
            rendered = render_docker_command(
                t, coerce_parameters(t, values), filesystem="fs",
                task_id="t")
        except (ParameterError, ValueError):
            continue
        _run_on_fake_instance(rendered, workdir)
        assert not marker.exists(), (
            f"{template_name}.{param}: the instance shell ran {shape!r}")


def test_the_payloads_do_run_when_a_placeholder_is_inside_quotes(tmp_path):
    """The harness above can see the hole: gpu-smoke's OLD command, rendered
    the old way (quote the value, paste it in), runs the payload."""
    marker = tmp_path / "MARK"
    old_command = ("bash -c \"nvidia-smi && echo 'smoke {{note}}' "
                   "> /out/smoke-test.txt\"")
    rendered = "docker run --rm img " + substitute_parameters(
        old_command, {"note": f"$(touch {marker})"}, quote=shlex.quote)
    _run_on_fake_instance(rendered, tmp_path)
    assert marker.exists()


def _container_argv(template, values, tmp_path) -> list[str]:
    """What docker is asked to run inside the container: the argv after the
    image, as the instance's real shell parsed it."""
    rendered = render_docker_command(
        template, coerce_parameters(template, values), filesystem="fs",
        task_id="t")
    argv = _host_parse(rendered, tmp_path)
    return argv[argv.index(template.image) + 1:]


NASTY_TEXT = "it's \"quoted\" $(touch {m}) `touch {m}` ; touch {m} && two  words"


def test_gpu_smoke_writes_any_note_as_text(templates, tmp_path):
    """The note arrives as ONE argument and the container's script writes
    it as text: nothing in it runs on the instance or in the container."""
    marker = tmp_path / "MARK"
    note = NASTY_TEXT.format(m=marker)
    argv = _container_argv(templates["gpu-smoke"], {"note": note}, tmp_path)
    assert argv[0:2] == ["bash", "-c"] and argv[3:] == ["manifold", note]
    assert not marker.exists()

    # Run the container's script for real, with a stand-in nvidia-smi and
    # /out pointed at a temp directory.
    out = tmp_path / "out"
    out.mkdir()
    bindir = tmp_path / "cbin"
    bindir.mkdir()
    (bindir / "nvidia-smi").write_text("#!/bin/sh\nexit 0\n")
    (bindir / "nvidia-smi").chmod(0o755)
    script = argv[2].replace("/out/", f"{out}/")
    done = subprocess.run(
        ["/bin/bash", "-c", script, *argv[3:]], capture_output=True,
        text=True, env={"PATH": f"{bindir}:{os.environ['PATH']}"})
    assert done.returncode == 0, done.stderr
    assert (out / "smoke-test.txt").read_text() == f"smoke {note}\n"
    assert done.stdout == f"smoke {note}\n"
    assert not marker.exists()


def test_gpu_smoke_default_note_is_unchanged(templates, tmp_path):
    argv = _container_argv(templates["gpu-smoke"], {}, tmp_path)
    assert argv[3:] == ["manifold", "ok"]


def test_nanogpt_passes_its_parameters_as_arguments(templates, tmp_path):
    """Same repair, three parameters. The container's script is run for
    real with every program replaced by a recorder, to show train.py and
    sample.py get the values the old command gave them - and that a
    run_name with shell text in it stays one piece of a path."""
    marker = tmp_path / "MARK"
    run_name = f"my run $(touch {marker})"
    argv = _container_argv(
        templates["nanogpt-pretrain"],
        {"run_name": run_name, "max_iters": 200}, tmp_path)
    assert argv[0:2] == ["bash", "-c"]
    assert argv[3:] == ["manifold", run_name, "200", "500"]
    assert not marker.exists()

    log = tmp_path / "calls.log"
    recorders = "\n".join(
        f'{name}() {{ printf "%s\\n" "{name}" "$@" "--end--" >> "$LOG"; }}'
        for name in ("apt-get", "git", "pip", "python")) + "\ncd() { :; }\n"
    done = subprocess.run(
        ["/bin/bash", "-c", recorders + argv[2], *argv[3:]],
        capture_output=True, text=True,
        env={"PATH": os.environ["PATH"], "LOG": str(log)})
    assert done.returncode == 0, done.stderr
    assert not marker.exists()
    calls = [chunk.strip().split("\n")
             for chunk in log.read_text().split("--end--\n") if chunk.strip()]
    python_calls = [c[1:] for c in calls if c[0] == "python"]
    assert python_calls == [
        ["data/shakespeare_char/prepare.py"],
        ["train.py", "config/train_shakespeare_char.py", "--max_iters=200",
         "--eval_interval=200", f"--out_dir=/data/output/{run_name}",
         "--compile=False"],
        ["sample.py", f"--out_dir=/data/output/{run_name}",
         "--num_samples=2", "--max_new_tokens=300"],
    ]
    assert [c[0] for c in calls] == ["apt-get", "apt-get", "git", "pip",
                                     "python", "python", "python"]


# The shape real custom templates are written in (and the one an agent
# asked to "save this pipeline as a template" tends to write).
QUOTED_CUSTOM = """
name: mesh-batch
description: d
image: python:3.11-slim
command: >-
  bash -c "pip install -q bpy && python /data/scripts/batch.py
  /data/{{input_dir}} /data/{{output_dir}} {{target_tris}}" argv0
parameters:
  - {name: input_dir, type: string, description: in}
  - {name: output_dir, type: string, description: out, default: models_clean}
  - {name: target_tris, type: integer, description: budget, default: 15000}
volumes:
  - host: "{persistent}"
    container: /data
"""


def test_a_quoted_placeholder_accepts_only_plain_values(tmp_path):
    """Such a template keeps working for the values that ever worked in it
    (a value needing quotes arrived broken even when it was honest) and
    refuses the rest at enqueue, naming the fix."""
    t = parse_template(QUOTED_CUSTOM, author_role="operator")   # still loads
    assert quoted_placeholders(t.command) == {
        "input_dir", "output_dir", "target_tris"}
    ok = coerce_parameters(t, {"input_dir": "models/roster-v2"})
    rendered = render_docker_command(t, ok, filesystem="fs", task_id="t")
    assert ("python /data/scripts/batch.py /data/models/roster-v2 "
            "/data/models_clean 15000\" argv0") in rendered

    for n, shape in enumerate(HOST_PAYLOADS + ["two words"]):
        marker = tmp_path / f"MARK{n}"
        with pytest.raises(ParameterError) as refused:
            coerce_parameters(t, {"input_dir": shape.format(m=marker)})
        assert "inside a quoted string" in str(refused.value)
        assert "input_dir" in str(refused.value)


def test_the_renderer_refuses_a_quoted_placeholder_value_on_its_own(tmp_path):
    """As with mounts: a caller that skipped coerce_parameters gets an
    error, never a command the instance's shell would act on."""
    t = parse_template(QUOTED_CUSTOM)
    marker = tmp_path / "MARK"
    with pytest.raises(ValueError, match="inside a quoted string"):
        render_docker_command(
            t, {"input_dir": f"$(touch {marker})",
                "output_dir": "models_clean", "target_tris": 15000},
            filesystem="fs", task_id="t")


def test_a_number_inside_quotes_is_fine():
    """docs/custom-templates.md's own example puts an integer inside the
    quoted script. A number needs no quoting, so nothing changes for it."""
    t = parse_template("""
name: sketch
description: d
image: alpine
command: >-
  bash -c 'python /work/render.py --resolution {{resolution}}
  --scale {{scale}} --fast {{fast}}' argv0
parameters:
  - {name: resolution, type: integer, description: r, default: 512}
  - {name: scale, type: number, description: s, default: 0.5}
  - {name: fast, type: boolean, description: f, default: false}
""")
    coerced = coerce_parameters(t, {"resolution": "-1", "scale": "1e-5",
                                    "fast": "yes"})
    rendered = render_docker_command(t, coerced, filesystem="fs",
                                     task_id="t")
    assert "--resolution -1 --scale 1e-05 --fast True' argv0" in rendered


def test_enqueue_refuses_shell_text_for_a_quoted_placeholder(client):
    """The whole route, for the two callers the review named (chat tools
    and Autopilot share coerce_parameters with POST /tasks)."""
    assert client.post("/templates/custom",
                       json={"yaml": QUOTED_CUSTOM}).status_code == 201
    resp = client.post("/tasks", json={
        "template": "mesh-batch",
        "parameters": {"input_dir": "$(cat /tmp/manifold-secret-x.env)"}})
    assert resp.status_code == 422, resp.text
    assert "inside a quoted string" in resp.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []
    # Positive control: an ordinary directory name is queued.
    ok = client.post("/tasks", json={
        "template": "mesh-batch", "parameters": {"input_dir": "models/a"}})
    assert ok.status_code == 202, ok.text


# =============================================================================
# Smaller things the review listed as optional
# =============================================================================


def test_ray_cluster_lets_ray_count_the_gpus(templates, monkeypatch):
    """The default used to be 8, and an explicit --num-gpus overrides Ray's
    detection: a 1-GPU box advertised eight. (Phase 118: the delivered Ray
    token is simulated; the script refuses to start without one.)"""
    monkeypatch.setenv("RAY_AUTH_TOKEN", "t" * 64)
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
