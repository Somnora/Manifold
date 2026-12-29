"""Phase 423: what an agent hears from a backend that hangs.

Most clients give up on a call after about 60 seconds, and the bridge had its
answer after 65. "The request may have landed, look before you launch again"
was written for nobody. The servers here are real ones.
Phase 424: a connection that broke after a launch was sent, as when the app is
updated just then, was "not running, start it and make this call again"."""
import asyncio
import json

import httpx
import pytest

from app import mcp_server
from app.agent_cli import AgentCLI, CliHttpError, Renderer

HEALTH = json.dumps({"status": "ok", "mock": False}).encode()


@pytest.fixture
async def hangs(monkeypatch):
    """`await hangs(health=...)`: the address of a server that takes every
    question and answers none, or only the one who it is. With `hang_up` it
    does not hang there, but ends the connection."""
    servers, asked = [], []

    async def start(health: bool, hang_up: bool = False) -> str:
        async def one(reader, writer):
            try:
                while line := await reader.readline():
                    path = line.split()[1].decode()
                    while (await reader.readline()).strip():
                        pass
                    asked.append(path)
                    if path != "/health" or not health:
                        if hang_up:
                            break
                        await asyncio.sleep(30)
                    writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n%s"
                                 % (len(HEALTH), HEALTH))
            except (ConnectionError, asyncio.CancelledError):
                pass
            finally:
                writer.close()
        server = await asyncio.start_server(one, "127.0.0.1", 0)
        servers.append(server)
        url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        monkeypatch.setattr(mcp_server, "the_app", None)
        monkeypatch.setattr(mcp_server, "API_URL", url)
        monkeypatch.setattr(mcp_server, "_client", None)
        return url

    start.asked = asked
    yield start
    if mcp_server._client is not None:
        await mcp_server._client.aclose()
    for task in list(mcp_server._late_rows):
        task.cancel()
    for server in servers:
        server.close()


@pytest.fixture(autouse=True)
def quickly(monkeypatch):
    monkeypatch.setattr(mcp_server._TokenForManifold, "ANSWER_SECONDS", 0.3)


async def test_nothing_was_sent_and_it_says_so(hangs):
    await hangs(health=False)
    answer = await asyncio.wait_for(mcp_server.launch_gpu("gpu_1x_a10", "us-east-1", "disk", "a test"), 5)
    assert "launch_gpu was NOT sent" in answer["error"] and "MAY HAVE" not in answer["error"]
    assert answer["unreachable"] is True and "timed_out" not in answer
    assert "not running" not in answer["error"]         # nobody starts a second one
    assert set(hangs.asked) == {"/health"}


async def test_what_may_have_landed_is_said_before_the_client_leaves(hangs, monkeypatch):
    await hangs(health=True)
    monkeypatch.setattr(mcp_server, "_in_time", lambda seconds: 0.5)
    began = asyncio.get_running_loop().time()
    answer = await mcp_server.launch_gpu("gpu_1x_a10", "us-east-1", "disk", "a test")
    assert "MAY HAVE LANDED" in answer["error"] and answer["timed_out"] is True
    # The row for the audit log hangs as well, and is not waited for.
    assert asyncio.get_running_loop().time() - began < 3


@pytest.mark.parametrize("client, longest", [(50.0, 58.0), (1500.0, 1510.0), (20.0, 28.0)])
@pytest.mark.parametrize("call", [
    lambda: mcp_server.list_instances(),
    lambda: mcp_server.run_command("i-1", "sleep 99", timeout=50),
    lambda: mcp_server.wait_for_launch("abc"),
    lambda: mcp_server.get_skill()])
async def test_no_call_waits_longer_than_its_client(monkeypatch, client, longest, call):
    limits = []

    def answer(request):
        if request.url.path == "/health":
            return httpx.Response(200, content=HEALTH)
        limits.append(request.extensions["timeout"]["read"])
        raise httpx.ReadTimeout("", request=request)
    monkeypatch.setattr(mcp_server, "the_app", None)
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        base_url="http://127.0.0.1", transport=httpx.MockTransport(answer),
        auth=mcp_server._TokenForManifold("http://127.0.0.1", "")))
    monkeypatch.setattr(mcp_server, "_app_answered", False)
    monkeypatch.setattr(mcp_server, "_call_seconds", lambda: client)
    await call()
    assert limits and limits[0] + 1 < longest           # and the last second for the row


@pytest.mark.parametrize("health, says", [(False, "Nothing was sent"), (True, "may still happen")])
async def test_the_terminal_agent_says_it_too(hangs, health, says):
    cli = AgentCLI(api_url=await hangs(health=health),
                   client=None, output_fn=lambda line: None)
    cli._client.timeout = httpx.Timeout(0.3)
    get = cli._client.get
    cli._client.get = lambda path, **options: get(path)      # its ten seconds
    with pytest.raises(CliHttpError) as refused:
        await cli._req("GET", "/harness/sessions")
    await cli.aclose()
    assert says in str(refused.value) and "Do not start a second one" in str(refused.value)


async def test_a_launch_that_was_sent_when_the_connection_broke(hangs):
    await hangs(health=True, hang_up=True)
    answer = await mcp_server.launch_gpu("gpu_1x_a10", "us-east-1", "disk", "a test")
    assert "/instances" in hangs.asked
    assert "MAY HAVE LANDED" in answer["error"] and "make this call again" not in answer["error"]
    assert answer["unreachable"] is True and "timed_out" not in answer


@pytest.mark.parametrize("health", [True, False])
async def test_what_changed_nothing_can_be_asked_again(hangs, health):
    """A question, and a launch that broke off before it was sent."""
    await hangs(health=health, hang_up=True)
    answer = await (mcp_server.list_instances() if health else
                    mcp_server.launch_gpu("gpu_1x_a10", "us-east-1", "disk", "a test"))
    assert "make this call again" in answer["error"] and "MAY HAVE" not in answer["error"]


async def test_the_terminal_agent_tells_a_broken_message_from_a_broken_question(hangs):
    cli = AgentCLI(api_url=await hangs(health=True, hang_up=True), output_fn=lambda line: None)
    with pytest.raises(CliHttpError, match="gone before it answered.*may still happen"):
        await cli._req("POST", "/harness/sessions/s/messages", json_body={"content": "x"})
    with pytest.raises(CliHttpError, match="cannot reach"):
        await cli._req("GET", "/harness/sessions/s")
    await cli.aclose()


def test_a_notice_begins_on_a_line_of_its_own():
    shown: list[str] = []
    ui = Renderer(output_fn=shown.append, use_color=False)
    ui.text_delta("I begin and")
    ui.warn("The connection broke.")
    ui.warn("Trying again.")
    assert "".join(shown) == "I begin and\nNote: The connection broke.\nNote: Trying again.\n"
