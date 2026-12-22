"""Phase 129: whoever starts a local session picks where its commands run.

Before, only config.yaml could say: with Docker installed every session ran
in a python:3.12-slim container with no network, so an agent working on,
say, a Node project could not run anything, and nothing in the app offered
another way. Now the session says "docker" (with an image of its choice) or
"host", within what config.yaml allows. The choice is kept with the
session, and its helpers and forks inherit it.
"""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import agent_cli, mcp_server
from app.harness import HarnessError, SwarmOrchestrator
from app.harness import workspace as ws
from app.harness.workspace import DockerExecutor, DockerProbe, RootRefused
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_harness_app,
    build_runtime,
    isolate_home,
    make_git_repo,
    wait_run_end,
)

ADMIN = {"principal": "root-admin", "role": "admin"}
USABLE = DockerProbe(True, "/usr/local/bin/docker", None)
MISSING = DockerProbe(False, None, "docker is not installed")
DEFAULT_IMAGE = "python:3.12-slim"


def probing(answer: DockerProbe):
    async def probe():
        probe.calls += 1
        return answer
    probe.calls = 0
    return probe


@pytest.fixture
def repo(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    return make_git_repo(tmp_path / "repo", {"README.md": "hello\n"})


@pytest.fixture
async def make(tmp_path):
    made = []

    def build(probe=USABLE, *, model=None, **settings):
        runtime = build_runtime(tmp_path, model or ScriptedModel(),
                                **{"local_sandbox": "auto", "docker_probe": probing(probe),
                                   **settings})
        made.append(runtime)
        return runtime
    yield build
    for runtime in made:
        await runtime.stop()
    for db in {id(r.db): r.db for r in made}.values():
        db.close()


async def start(runtime, repo, **req) -> dict:
    return await runtime.create_session(
        {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo), **req},
        **ADMIN)


def image_used(runtime, session_id: str) -> str | None:
    """The image the session's commands really go to (None: this machine)."""
    adapter = runtime._adapter(runtime.db.get_harness_session(session_id))
    executor = adapter._shell_executor
    return executor.image if isinstance(executor, DockerExecutor) else None


# == the rule ================================================================================


@pytest.mark.parametrize("config, probe, wanted, answer", [
    ("auto", USABLE, "auto", "docker"),
    ("auto", MISSING, "auto", "host"),
    ("auto", USABLE, "host", "host"),
    ("auto", USABLE, "docker", "docker"),
    ("docker", USABLE, "docker", "docker"),
    ("host", None, "host", "host"),
    # Refused, never quietly swapped for the other one.
    ("auto", MISSING, "docker", "Docker is not usable: docker is not installed. Start "
                                "Docker, or start the session with commands running "
                                "directly on this computer."),
    ("docker", USABLE, "host", "config.yaml allows local sessions only in Docker "
                               "(harness.local_sandbox: docker)."),
    ("host", USABLE, "docker", "config.yaml turns Docker off for local sessions "
                               "(harness.local_sandbox: host)."),
])
def test_a_choice_is_given_or_refused_within_what_config_allows(config, probe, wanted, answer):
    if answer in ("docker", "host"):
        assert ws.choose_local_sandbox(config, probe, wanted) == answer
        return
    with pytest.raises(RootRefused) as refused:
        ws.choose_local_sandbox(config, probe, wanted)
    assert (refused.value.status, refused.value.message) == (409, answer)


# == a session ===============================================================================


async def test_picking_this_computer_runs_commands_here_although_docker_is_there(make, repo):
    runtime = make()
    view = await start(runtime, repo, sandbox="host")
    assert (view["sandbox"], view["sandbox_image"]) == ("host", None)
    assert "run directly on the user's computer" in view["system_prompt"]
    assert image_used(runtime, view["id"]) is None
    assert runtime._docker_probe.calls == 0            # no reason to ask docker


async def test_the_image_is_the_sessions_own_and_survives_a_restart(make, repo):
    runtime = make()
    plain = await start(runtime, repo)
    assert (plain["sandbox"], plain["sandbox_image"]) == ("docker", DEFAULT_IMAGE)
    # Naming an image is asking for Docker.
    node = await start(runtime, repo, sandbox_image=" node:22 ")
    assert (node["sandbox"], node["sandbox_image"]) == ("docker", "node:22")
    assert "a container (image node:22)" in node["system_prompt"]
    assert image_used(runtime, node["id"]) == "node:22"

    # A new backend, after config.yaml was changed: both keep their image,
    # which is the one their system prompt names.
    later = make(db=runtime.db, sandbox_image="python:3.13")
    assert image_used(later, node["id"]) == "node:22"
    assert image_used(later, plain["id"]) == DEFAULT_IMAGE
    # A session from before the image was recorded uses config.yaml's.
    runtime.db._conn.execute("UPDATE harness_sessions SET sandbox_image = NULL "
                             "WHERE id = ?", (plain["id"],))
    old = make(db=runtime.db, sandbox_image="python:3.13")
    assert image_used(old, plain["id"]) == "python:3.13"
    assert old.get(plain["id"], role="admin")["sandbox_image"] == "python:3.13"
    assert {row["id"]: row["sandbox_image"] for row in old.list_sessions(role="admin")} == {
        plain["id"]: "python:3.13", node["id"]: "node:22"}


@pytest.mark.parametrize("req, sandbox, image", [
    ({"sandbox": "host"}, "host", None),
    ({"sandbox_image": "node:22"}, "docker", "node:22"),
])
async def test_forks_and_helpers_run_where_their_parent_does(make, repo, req, sandbox, image):
    runtime = make(model=ScriptedModel([Reply(content="Hello."), Reply(content="Done."),
                                        Reply(content="Done.")]))
    runtime.swarm = SwarmOrchestrator(runtime=runtime, db=runtime.db, settings=runtime.settings)
    parent = await start(runtime, repo, **req)
    await runtime.send_message(parent["id"], "hi", **ADMIN)
    await wait_run_end(runtime, parent["id"])
    forked = await runtime.fork(parent["id"], 1, **ADMIN)
    related = {"fork": forked["session"]["id"]}
    # In a worktree of its own, and in the parent's folder.
    for role, mode in (("coder", "worktree"), ("reviewer", "read_only")):
        helper = await runtime.swarm.spawn_subagent(
            parent["id"], role=role, goal="look around", workspace_mode=mode,
            principal="root-admin", role_level="admin")
        related[role] = helper["subagent_id"]
        await wait_run_end(runtime, helper["subagent_id"])
    for kind, session_id in related.items():
        row = runtime.db.get_harness_session(session_id)
        assert (row["sandbox"], row["sandbox_image"]) == (sandbox, image), kind
        assert image_used(runtime, session_id) == image, kind


async def test_a_helper_is_refused_rather_than_moved_out_of_docker(make, repo):
    """Docker stopped after the parent started: before, its helpers quietly
    ran on this computer instead."""
    runtime = make()
    runtime.swarm = SwarmOrchestrator(runtime=runtime, db=runtime.db, settings=runtime.settings)
    parent = await start(runtime, repo)
    runtime._docker_probe = probing(DockerProbe(False, None, "docker does not answer"))
    with pytest.raises(HarnessError) as refused:
        await runtime.swarm.spawn_subagent(
            parent["id"], role="coder", goal="write a file", principal="root-admin",
            role_level="admin")
    assert refused.value.status == 409 and "docker does not answer" in refused.value.message
    assert [row["id"] for row in runtime.db.list_harness_sessions()] == [parent["id"]]


@pytest.mark.parametrize("req, status, said", [
    ({"sandbox": "podman"}, 422, "sandbox must be one of auto, docker, host"),
    ({"sandbox": "host", "sandbox_image": "node:22"}, 422, "sandbox_image needs Docker"),
    ({"sandbox_image": "-v=/:/host"}, 422, "is not a Docker image name"),
    ({"sandbox_image": "node:22 --privileged"}, 422, "is not a Docker image name"),
    ({"sandbox_image": "x" * 300}, 422, "is not a Docker image name"),
    ({"workspace_kind": "none", "workspace_root": None, "sandbox": "docker"}, 422,
     "are for a local workspace"),
])
async def test_a_request_that_makes_no_sense_is_refused(make, repo, req, status, said):
    runtime = make()
    with pytest.raises(HarnessError) as refused:
        await start(runtime, repo, **req)
    assert refused.value.status == status and said in refused.value.message
    assert runtime.db.list_harness_sessions() == []


async def test_config_still_decides_what_can_be_picked(make, repo):
    strict = make(local_sandbox="docker")
    with pytest.raises(HarnessError) as refused:
        await start(strict, repo, sandbox="host")
    assert refused.value.status == 409 and "only in Docker" in refused.value.message
    never = make(local_sandbox="host")
    with pytest.raises(HarnessError) as refused:
        await start(never, repo, sandbox="docker")
    assert refused.value.status == 409 and "turns Docker off" in refused.value.message
    assert never._docker_probe.calls == 0


# == what the form shows =====================================================================


@pytest.mark.parametrize("config, probe, default, docker, host", [
    ("auto", USABLE, "docker", None, None),
    ("auto", MISSING, "host", "docker is not installed", None),
    ("docker", USABLE, "docker", None, "config.yaml allows local sessions only in Docker "
                                       "(harness.local_sandbox: docker)"),
    ("docker", MISSING, None, "docker is not installed",
     "config.yaml allows local sessions only in Docker (harness.local_sandbox: docker)"),
    ("host", USABLE, "host", "config.yaml turns Docker off for local sessions "
                             "(harness.local_sandbox: host)", None),
])
async def test_the_options_say_what_can_be_picked_and_why_not(make, config, probe, default,
                                                              docker, host):
    options = await make(probe, local_sandbox=config).sandbox_options()
    assert options == {
        "default": default, "image": DEFAULT_IMAGE,
        "options": [{"id": "docker", "available": docker is None, "reason": docker},
                    {"id": "host", "available": host is None, "reason": host}]}


def test_the_route_answers_an_admin_and_mock_mode_offers_nothing(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    app = build_harness_app(tmp_path, api_token="t" * 32, local_sandbox="host")
    with TestClient(app) as client:
        assert client.get("/harness/sandbox").status_code == 401
        got = client.get("/harness/sandbox", headers={"Authorization": "Bearer " + "t" * 32})
        assert got.status_code == 200 and got.json()["default"] == "host"
        refused = client.post(
            "/harness/sessions", headers={"Authorization": "Bearer " + "t" * 32},
            json={"model": "m", "workspace_kind": "local", "sandbox": "docker",
                  "workspace_root": str(tmp_path / "work")})
        assert refused.status_code == 409 and "turns Docker off" in refused.json()["detail"]
    mock = build_harness_app(tmp_path / "mock", mock=True, local_sandbox="auto")
    with TestClient(mock) as client:
        got = client.get("/harness/sandbox").json()
        assert got["default"] is None
        assert [o["available"] for o in got["options"]] == [False, False]
        assert all(o["reason"] for o in got["options"])


# == the other front ends ====================================================================


@pytest.mark.parametrize("argv, sent, shown", [
    ([], {}, "sandbox=python:3.12-slim"),
    (["--sandbox", "host"], {"sandbox": "host"}, "sandbox=host"),
    (["--sandbox", "docker", "--sandbox-image", "node:22"],
     {"sandbox": "docker", "sandbox_image": "node:22"}, "sandbox=node:22"),
    (["--sandbox-image", "node:22"], {"sandbox_image": "node:22"}, "sandbox=node:22"),
])
async def test_the_terminal_agent_passes_the_choice_on_and_says_what_it_got(
        monkeypatch, argv, sent, shown):
    asked, printed = [], []

    def backend(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/harness/sessions":
            asked.append(json.loads(request.content))
            image = asked[0].get("sandbox_image") or (
                None if asked[0].get("sandbox") == "host" else DEFAULT_IMAGE)
            return httpx.Response(201, json={
                "id": "hs_1", "status": "idle", "model_ref": "m", "workspace_kind": "local",
                "sandbox": "docker" if image else "host", "sandbox_image": image})
        return httpx.Response(200, json={"approvals": [], "events": [], "next_after": 0})

    def end_of_input(prompt=""):
        raise EOFError

    real = agent_cli.AgentCLI
    monkeypatch.setattr(agent_cli, "AgentCLI", lambda **kw: real(
        **{**kw, "client": httpx.AsyncClient(transport=httpx.MockTransport(backend),
                                             base_url="http://test"),
           "input_fn": end_of_input, "output_fn": printed.append, "use_color": False}))
    args = agent_cli.build_parser().parse_args(["-m", "m", *argv])
    assert await agent_cli._async_main(args) == 0
    assert {k: v for k, v in asked[0].items() if k.startswith("sandbox")} == sent
    assert shown in "\n".join(printed)


def test_the_terminal_agent_refuses_a_sandbox_there_is_not(capsys):
    with pytest.raises(SystemExit):
        agent_cli.build_parser().parse_args(["--sandbox", "podman"])
    assert "invalid choice: 'podman'" in capsys.readouterr().err


async def test_the_mcp_tool_passes_the_choice_on(monkeypatch):
    bodies = []

    async def call(tool, method, path, *, body, **kw):
        bodies.append({k: v for k, v in body.items() if k.startswith("sandbox")})
        return {}
    monkeypatch.setattr(mcp_server, "_call", call)
    start_session = mcp_server.harness_start_session
    await start_session(model="m", workspace_kind="local")
    await start_session(model="m", workspace_kind="local", sandbox="host")
    await start_session(model="m", workspace_kind="local", sandbox_image="node:22")
    assert bodies == [{}, {"sandbox": "host"}, {"sandbox_image": "node:22"}]
