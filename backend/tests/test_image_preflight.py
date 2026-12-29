"""Image preflight (Phase 25): a template whose image does not exist in its
registry must fail the job from the backend — with ZERO instances launched on
the auto-manage path, and zero docker commands on the manual path. Anything
undetermined fails OPEN (the check must never wall off launches).

Motivated by a live failure: whisper-batch's third-party image had vanished
from ghcr, and the job burned a GPU boot just to die at `docker pull`.
"""

import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import image_checker
from app.image_checker import MockImageChecker, RealImageChecker, parse_image_ref
from app.sidecar_client import MockSidecarClient
from tests.test_auto_manage import _app, _fast, _queue_auto, _wait_lifecycle

GPU_SMOKE_IMAGE = "nvidia/cuda:12.4.1-base-ubuntu22.04"
WHISPER_IMAGE = "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-runtime"


# -- ref parsing (the part every registry call depends on) -----------------------


def test_parse_image_ref_covers_the_template_registries():
    # docker.io official image -> library/ prefix + registry-1 API host.
    assert parse_image_ref("python:3.11-slim") == (
        "registry-1.docker.io", "library/python", "3.11-slim")
    # docker.io user repo.
    assert parse_image_ref("vllm/vllm-openai:latest") == (
        "registry-1.docker.io", "vllm/vllm-openai", "latest")
    # Explicit registries pass through (ghcr, nvcr with nested path).
    assert parse_image_ref("ghcr.io/org/app:cuda") == (
        "ghcr.io", "org/app", "cuda")
    assert parse_image_ref("nvcr.io/nvidia/tao/tao-toolkit:5.5.0") == (
        "nvcr.io", "nvidia/tao/tao-toolkit", "5.5.0")
    # No tag -> latest; digest refs split on @.
    assert parse_image_ref("nvidia/cuda")[2] == "latest"
    assert parse_image_ref("python@sha256:abc")[2] == "sha256:abc"
    # Tag and digest together, as the tools that pin images write it.
    assert parse_image_ref("vllm/vllm-openai:v1@sha256:abc") == (
        "registry-1.docker.io", "vllm/vllm-openai", "sha256:abc")
    assert parse_image_ref("localhost:5000/a/b@sha256:abc") == (
        "localhost:5000", "a/b", "sha256:abc")


# -- the real checker, against answers as the registries gave them on 2026-12-29 --

DIGEST = "sha256:" + "4" * 64


@pytest.fixture
def registry(monkeypatch):
    """A registry that hands out tokens. `has`: repository -> tags; `token`:
    how it answers whoever asks for one; `requests`: what it was asked."""
    class Registry:
        has = {"library/python": {"3.11-slim", DIGEST}, "org/app": {"v1"}}
        token = 200
        requests: list[str] = []

        def __call__(self, request):
            path = request.url.path
            self.requests.append(path)
            if path == "/token":
                return httpx.Response(self.token, json={"token": "t"} if self.token == 200
                                      else {"errors": [{"code": "DENIED"}]})
            repo, _, tag = path.removeprefix("/v2/").partition("/manifests/")
            if repo not in self.has or "Authorization" not in request.headers:
                return httpx.Response(401, headers={"WWW-Authenticate":
                    f'Bearer realm="https://{request.url.host}/token",service="r",'
                    f'scope="repository:{repo}:pull"'})
            if tag not in self.has[repo]:
                return httpx.Response(404, json={"errors": [{"code": "MANIFEST_UNKNOWN"}]})
            return httpx.Response(200, headers={"Docker-Content-Digest": DIGEST})

    answers, real = Registry(), httpx.AsyncClient
    answers.requests = []
    monkeypatch.setattr(image_checker.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(answers), **kw))
    return answers


async def test_an_image_that_is_there(registry):
    checker = RealImageChecker()
    found = await checker.image_exists("python:3.11-slim")
    assert (found.exists, found.digest, found.needs_login) == (True, DIGEST, False)
    asked = len(registry.requests)
    assert await checker.image_exists("python:3.11-slim") is found
    assert len(registry.requests) == asked
    assert (await checker.image_exists(f"python:3.11-slim@{DIGEST}")).exists is True


async def test_a_tag_that_is_not_there(registry):
    checker = RealImageChecker()
    missing = await checker.image_exists("python:3.11-slin")
    assert missing.definitely_missing and "Docker Hub" in missing.detail
    # Pushed a moment later: found at once, not after five minutes.
    registry.has = {"library/python": {"3.11-slin"}}
    assert (await checker.image_exists("python:3.11-slin")).exists is True


@pytest.mark.parametrize("image,token", [
    ("pyhton:3.11-slim", 200),              # Docker Hub: a token that opens nothing
    ("ghcr.io/org/ap:v1", 403),             # ghcr.io: no token
    ("registry.example.com/org/ap:v1", 401),
])
async def test_a_misspelled_repository_asks_for_a_login(registry, image, token):
    registry.token = token
    check = await RealImageChecker().image_exists(image)
    assert check.exists is None and check.needs_login
    assert "misspelled" in check.detail


@pytest.mark.parametrize("token", [429, 503])
async def test_a_registry_that_is_busy_says_nothing_about_the_image(registry, token):
    registry.token = token
    check = await RealImageChecker().image_exists("python:3.11-slim")
    assert check.exists is None and not check.needs_login


async def test_a_registry_with_a_password(monkeypatch):
    real = httpx.AsyncClient
    monkeypatch.setattr(image_checker.httpx, "AsyncClient", lambda **kw: real(
        transport=httpx.MockTransport(lambda r: httpx.Response(
            401, headers={"WWW-Authenticate": 'Basic realm="ours"'})), **kw))
    assert (await RealImageChecker().image_exists("reg.example.com/a:1")).needs_login


async def test_no_network_says_nothing_about_the_image(monkeypatch):
    def gone(request):
        raise httpx.ConnectError("no network")
    real = httpx.AsyncClient
    monkeypatch.setattr(image_checker.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(gone), **kw))
    check = await RealImageChecker().image_exists("python:3.11-slim")
    assert check.exists is None and not check.needs_login


# -- auto-manage path: missing image -> failed, ZERO launches --------------------


def test_auto_managed_job_with_missing_image_never_launches(tmp_path):
    checker = MockImageChecker(missing={WHISPER_IMAGE})
    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]),
                     image_checker=checker)
    with TestClient(app) as client:
        r = _queue_auto(client)   # whisper-batch
        task_id = r.json()["task"]["id"]
        failed = _wait_lifecycle(client, task_id, ("failed",))
        assert "image not found" in (failed["lifecycle_detail"] or "")
        assert failed["status"] == "failed"

        # The whole point: no launch attempt, no instance, no spend.
        assert mock.launch_calls == []
        assert mock.instances == {}
        assert WHISPER_IMAGE in checker.checked


def test_no_machine_is_launched_for_an_image_that_needs_a_login(tmp_path):
    checker = MockImageChecker(private={WHISPER_IMAGE})
    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]),
                     image_checker=checker)
    with TestClient(app) as client:
        failed = _wait_lifecycle(client, _queue_auto(client).json()["task"]["id"],
                                 ("failed",))
        assert "image cannot be pulled" in failed["lifecycle_detail"]
        assert "No machine was launched" in failed["lifecycle_detail"]
        assert mock.launch_calls == []


def test_on_a_machine_that_runs_such_an_image_is_tried(tmp_path):
    """Somebody may have logged in there, or built it there."""
    from tests.test_reconcile import launch_connected

    checker = MockImageChecker(private={GPU_SMOKE_IMAGE})
    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]),
                     image_checker=checker)
    with TestClient(app) as client:
        launch_connected(client)
        task_id = client.post("/tasks", json={"template": "gpu-smoke", "parameters": {}}
                              ).json()["task"]["id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            task = client.get(f"/tasks/{task_id}").json()
            if task["status"] in ("failed", "succeeded"):
                break
            time.sleep(0.02)
        assert task["status"] == "succeeded", task["error"]
        assert GPU_SMOKE_IMAGE in checker.checked


# -- manual dispatch path: missing image -> failed before any docker run ---------


def test_manual_task_with_missing_image_fails_before_dispatch(tmp_path):
    from tests.test_reconcile import launch_connected

    checker = MockImageChecker(missing={GPU_SMOKE_IMAGE})
    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]),
                     image_checker=checker)
    with TestClient(app) as client:
        _, instance_id = launch_connected(client)
        r = client.post("/tasks", json={"template": "gpu-smoke",
                                        "parameters": {}})
        task_id = r.json()["task"]["id"]

        deadline = time.monotonic() + 5
        task = r.json()["task"]
        while time.monotonic() < deadline:
            task = client.get(f"/tasks/{task_id}").json()
            if task["status"] in ("failed", "succeeded"):
                break
            time.sleep(0.02)
        assert task["status"] == "failed"
        assert "image not found" in (task["error"] or "")
        assert task["started_at"] is None      # never marked running

        # No docker command ever reached the instance for this task.
        conn = client.app.state.orchestrator.connections[instance_id]
        ssh = conn.ssh_connection()
        assert not any(task_id in c for c in ssh.commands)

        # And it is audited.
        actions = [e["action"] for e in client.get("/audit").json()["entries"]]
        assert "task_image_missing" in actions


# -- fail-open: undetermined must not block ---------------------------------------


def test_undetermined_image_fails_open_and_job_completes(tmp_path):
    checker = MockImageChecker(undetermined={WHISPER_IMAGE})
    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]),
                     image_checker=checker)
    with TestClient(app) as client:
        r = _queue_auto(client)
        task_id = r.json()["task"]["id"]
        done = _wait_lifecycle(client, task_id, ("done", "failed"))
        assert done["lifecycle"] == "done", done["lifecycle_detail"]


# -- teardown still happens when dispatch-time failure hits at 'ready' -----------


def test_auto_job_torn_down_after_dispatch_time_failure(tmp_path):
    # Image passes at launch-time, then goes missing before dispatch (checker
    # flips). The task fails at dispatch while the job sits at 'ready' — the
    # lifecycle must STILL sync and terminate the box, not leave it billing
    # (the idle loop deliberately skips auto-owned instances).
    checker = MockImageChecker()
    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]),
                     image_checker=checker)
    with TestClient(app) as client:
        # Make dispatch fail: mark the image missing as soon as it is queued.
        # Launch preflight and dispatch preflight both consult the checker,
        # so flip it after the first (launch-time) check.
        orig = checker.image_exists

        async def flip_after_first(image):
            result = await orig(image)
            checker.missing.add(WHISPER_IMAGE)   # subsequent checks fail
            return result

        checker.image_exists = flip_after_first

        r = _queue_auto(client)
        task_id = r.json()["task"]["id"]
        done = _wait_lifecycle(client, task_id, ("done", "failed"))

        task = client.get(f"/tasks/{task_id}").json()
        assert task["status"] == "failed"
        assert "image not found" in (task["error"] or "")
        # The box was launched (preflight passed then), but it is NOT left
        # running: the lifecycle tore it down after the dispatch failure.
        assert len(mock.launch_calls) == 1
        assert [i for i in mock.instances.values() if i.is_running] == []
