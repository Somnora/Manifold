"""An agent that uses a machine before it is ready (Phase 568).

On 2026-12-30 a real one listed the instances eleven times and sent it two commands
while it booted, and was told "no connected instance". The answer now says how far the
machine is, and the one call that waits for it."""

import httpx
import pytest

import app.mcp_server as mcp_server
from app import main
from app.lambda_api import MockLambdaClient
from tests.conftest import make_settings, mock_connect_fn
from tests.test_auto_managed_ends import until

LAUNCH = {"instance_type": "gpu_1x_a10", "region": "us-east-1",
          "filesystem": "manifold-data", "purpose": "a test", "name": "the-box"}


@pytest.fixture
async def cloud(tmp_path, monkeypatch):
    """The agents' tools in front of the app, and a cloud whose machine boots for
    as long as the test wants."""
    cloud = MockLambdaClient(polls_until_active=10**9)
    app = main.create_app(
        make_settings(tmp_path), lambda_client=cloud, storage_factory=lambda fs: None,
        connect_fn=mock_connect_fn, env_path=tmp_path / ".env")
    async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        monkeypatch.setattr(mcp_server, "_client", client)
        yield cloud


async def one_that_starts() -> tuple[str, str]:
    launch = (await mcp_server.launch_gpu(**LAUNCH))["launch"]["id"]
    async def there():
        return (await mcp_server.list_instances())["instances"]
    for _ in range(200):
        if rows := await there():
            return launch, rows[0]["id"]
    raise AssertionError("no machine")


async def test_every_answer_about_it_names_the_call_that_waits(cloud, tmp_path):
    launch, box = await one_that_starts()
    wait = f'wait_for_launch(launch_id="{launch}")'
    listed = await mcp_server.list_instances()
    assert listed["instances"][0]["starting"].startswith("The machine starts: ")
    assert f"the-box is still starting: {wait}" in listed["hint"]

    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    for answer in (
            await mcp_server.run_command(box, "nvidia-smi"),
            await mcp_server.run_detached(box, "sleep 1"),
            await mcp_server.upload_file(str(tmp_path / "a.txt"), "/workspace/a.txt", box),
            await mcp_server.upload_file(str(tmp_path / "a.txt"), "/workspace/a.txt"),
            await mcp_server.download_file("/workspace/a.txt", str(tmp_path / "b"), box)):
        assert "error" in answer and wait in answer["hint"], answer
    said = (await mcp_server.run_command(box, "nvidia-smi"))["error"]
    assert "the-box is not connected yet: The machine starts: " in said


async def test_nothing_is_added_once_it_is_ready_or_gone(cloud):
    launch, box = await one_that_starts()
    cloud.polls_until_active = 0
    await until(lambda: cloud.instances[box].status == "active", "its boot")
    for _ in range(300):
        if (await mcp_server.wait_for_launch(launch, timeout=1))["settled"]:
            break
    listed = await mcp_server.list_instances()
    assert listed["instances"][0]["starting"] is None and "hint" not in listed
    assert "hint" not in await mcp_server.run_command(box, "true")

    await mcp_server.terminate_instance(box, force=True)
    refused = await mcp_server.run_command(box, "true")
    assert "has ended" in refused["error"] and "hint" not in refused


async def test_without_the_list_the_refusal_stays_as_it_is(cloud, monkeypatch):
    _, box = await one_that_starts()
    asked = mcp_server._ask

    async def no_list(method, path, **options):
        if path == "/instances":
            raise httpx.ReadTimeout("no")
        return await asked(method, path, **options)
    monkeypatch.setattr(mcp_server, "_ask", no_list)
    refused = await mcp_server.run_command(box, "true")
    assert "not connected yet" in refused["error"] and "hint" not in refused
