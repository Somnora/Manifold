"""What Manifold says and does while Lambda gives no usable answer (Phase 159).

RealLambdaClient against a made-up Lambda (httpx.MockTransport): nothing
leaves this machine.
"""

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from app import lambda_api
from app.db import Database
from app.lambda_api import (LambdaAPIError, MockLambdaClient,
                            RealLambdaClient, SwappableLambdaClient)
from app.main import create_app
from app.orchestrator import LaunchPlan, Orchestrator
from app.providers import LambdaProvider
from app.providers.base import ProviderUnreachable
from tests.conftest import make_settings, mock_connect_fn

KEY = "made-up-key"


class Lambda:
    """Answers each request with the next of `answers`, the last one for good."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), []

    def __call__(self, request):
        self.asked.append(f"{request.method} {request.url.path}")
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, type):
            # As httpx does it: with the request, whose headers hold the key.
            raise answer(f"Authorization: Bearer {KEY}", request=request)
        return answer

    def client(self):
        return RealLambdaClient(KEY, transport=httpx.MockTransport(self))


def error_page():
    return httpx.Response(502, text="<html>Bad gateway</html>")


def error(status, code="global/internal-error"):
    return httpx.Response(status, json={"error": {"code": code, "message": "no"}})


def app_client(tmp_path, client, **options):
    return TestClient(create_app(
        make_settings(tmp_path), lambda_client=client,
        storage_factory=lambda fs: None, connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: None, env_path=tmp_path / ".env",
        **options), raise_server_exceptions=False)


# -- what is said --------------------------------------------------------------


@pytest.mark.parametrize("answer", [httpx.ReadTimeout, httpx.ConnectError,
                                    error_page()], ids=["silent", "offline", "page"])
@pytest.mark.parametrize("method, path, body", [
    ("GET", "/instance-types", None),
    ("GET", "/gpu-guide", None),
    ("GET", "/ssh-keys", None),
    ("GET", "/filesystems", None),
    ("GET", "/launch-options", None),
    ("GET", "/storage/files?filesystem=x", None),
    ("POST", "/filesystems", {"name": "abc", "region": "us-east-1"}),
    ("DELETE", "/filesystems/abc", None),
    ("POST", "/instances", {"instance_type": "gpu_1x_a10",
                            "region": "us-east-1", "filesystem": "x"}),
])
def test_a_route_says_that_lambda_did_not_answer(tmp_path, answer, method, path, body):
    client = app_client(tmp_path, SwappableLambdaClient(Lambda(answer).client()))
    said = client.request(method, path, json=body)
    assert said.status_code == 503, said.text
    assert "Lambda" in said.json()["detail"]
    assert KEY not in said.text


def test_the_regions_are_known_without_lambda(tmp_path):
    client = app_client(tmp_path, SwappableLambdaClient(
        Lambda(httpx.ReadTimeout).client()))
    assert len(client.get("/regions").json()["regions"]) > 5


def test_a_lost_answer_to_a_change_leaves_the_doubt(tmp_path):
    async def ask(answer, change):
        cloud = Lambda(answer)
        with pytest.raises(ProviderUnreachable) as said:
            await change(cloud.client())
        assert len(cloud.asked) == 1        # a change is never sent twice
        return str(said.value)

    def end(client):
        return client.terminate_instance("i-1")

    assert "still be running and billing" in asyncio.run(ask(httpx.ReadTimeout, end))
    # Never connected: there is no doubt, and none is claimed.
    offline = asyncio.run(ask(httpx.ConnectError, end))
    assert "nothing was sent" in offline and "not known" not in offline
    assert "not known" in asyncio.run(ask(
        error_page(), lambda c: c.create_filesystem(name="a", region="us-east-1")))
    assert "not known" in asyncio.run(ask(
        httpx.ReadTimeout, lambda c: c.delete_filesystem("a")))


def test_a_launch_still_gets_the_error_itself():
    # The launch loop tells "never sent" from "may have started a machine" by it.
    for kind in (httpx.ReadTimeout, httpx.ConnectError):
        with pytest.raises(kind):
            asyncio.run(Lambda(kind).client().launch_instance(
                instance_type="gpu_1x_a10", region="us-east-1",
                ssh_key_names=["k"], filesystem_names=[]))


def test_a_key_that_could_not_be_checked_is_not_called_rejected(tmp_path):
    client = app_client(
        tmp_path, SwappableLambdaClient(MockLambdaClient()),
        lambda_client_factory=lambda key: Lambda(httpx.ReadTimeout).client())
    said = client.post("/settings/lambda-key", json={"api_key": "another-key"})
    assert said.status_code == 502, said.text
    assert "did not answer" in said.json()["detail"]
    assert "not saved" in said.json()["detail"]
    assert "rejected" not in said.text
    assert not (tmp_path / ".env").exists()


# -- how long it is waited -----------------------------------------------------


def test_a_dead_connection_costs_one_short_wait():
    # After the Mac slept, the first request goes to nobody.
    keys = httpx.Response(200, json={"data": [{"id": "1", "name": "mine"}]})
    for lost in (httpx.ReadTimeout, httpx.RemoteProtocolError, error_page()):
        cloud = Lambda(lost, keys)
        assert [k.name for k in asyncio.run(cloud.client().list_ssh_keys())] == ["mine"]
        assert len(cloud.asked) == 2


def test_offline_is_not_waited_for_twice():
    cloud = Lambda(httpx.ConnectError)
    with pytest.raises(ProviderUnreachable):
        asyncio.run(cloud.client().list_ssh_keys())
    assert len(cloud.asked) == 1


def test_lambda_has_less_time_than_the_dashboard():
    # lib/api.ts gives up on its own backend after 30 seconds, and would then
    # blame Manifold.
    assert lambda_api.ASK_SECONDS + lambda_api.ASK_AGAIN_SECONDS + 5 < 30


# -- a machine that is starting ------------------------------------------------


def test_an_error_of_any_kind_does_not_end_the_wait(tmp_path):
    """Google's library has errors of its own (a 503, a lost connection)."""
    class Provider:
        answers = [RuntimeError("503 GET https://compute"), None]

        async def get_instance(self, instance_id):
            answer = self.answers.pop(0)
            if answer:
                raise answer

    async def wait():
        db = Database(tmp_path / "x.db")
        orch = Orchestrator(make_settings(tmp_path), MockLambdaClient(), db,
                            connect_fn=mock_connect_fn)
        provider = Provider()
        orch.providers = type("P", (), {"get_provider": lambda self, name: provider})()
        plan = LaunchPlan(launch_id="none", region="r", filesystem="",
                          connection_mode="direct-ssh", ssh_key_name="",
                          types_to_try=[], prices={}, name="n")
        assert await orch._wait_until_active(plan, "i-1") is None
        return provider.answers

    assert asyncio.run(wait()) == []        # it asked again after the error


@pytest.mark.parametrize("answer", [httpx.ReadTimeout, error_page(), error(500),
                                    error(429), error(403),
                                    httpx.Response(200, json={"data": {}})],
                         ids=["silent", "page", "500", "429", "403", "empty"])
def test_no_answer_is_not_no_machine(answer):
    with pytest.raises(ProviderUnreachable):
        asyncio.run(LambdaProvider(Lambda(answer).client()).get_instance("i-1"))


def test_lambda_says_that_there_is_no_such_machine():
    gone = error(404, "global/object-does-not-exist")
    assert asyncio.run(LambdaProvider(Lambda(gone).client()).get_instance("i-1")) is None


@pytest.mark.parametrize("lost", [
    ProviderUnreachable("Lambda did not answer."),
    LambdaAPIError(code="global/internal-error", message="no", status=500),
    KeyError("region"),
], ids=["silent", "500", "unexpected"])
def test_one_lost_answer_does_not_end_a_launch(tmp_path, lost):
    """It used to: "no longer exists", closed as ended, and nobody waited for
    the machine that was starting, and billing, all the same."""
    class Cloud(MockLambdaClient):
        reads = 0

        async def get_instance(self, instance_id):
            self.reads += 1
            if self.reads == 1:
                raise lost
            return await super().get_instance(instance_id)

    cloud = Cloud()
    with app_client(tmp_path, cloud) as client:
        launch = client.post("/instances", json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": "manifold-data"}).json()["launch"]
        until = time.monotonic() + 20
        while time.monotonic() < until:
            row = client.app.state.orchestrator.db.get_launch(launch["id"])
            if row["status"] in ("active", "failed"):
                break
            time.sleep(0.05)
        assert cloud.reads > 1
        assert (row["status"], row["terminated_at"]) == ("active", None), row["error"]


# -- too many requests (Phase 225) -----------------------------------------------


@pytest.fixture
def no_waiting(monkeypatch):
    """The waits, written down instead of waited for."""
    waits, sleep = [], asyncio.sleep

    async def quickly(seconds, *rest):
        waits.append(seconds)
        await sleep(0)

    monkeypatch.setattr(asyncio, "sleep", quickly)
    return waits


def turned_away():
    # From whoever stands in front of Lambda it is a page.
    return httpx.Response(429, text="<html>Too many requests</html>")


def test_a_request_that_was_turned_away_is_sent_again(no_waiting):
    ended = httpx.Response(200, json={"data": {"terminated_instances": []}})
    cloud = Lambda(turned_away(), error(429, "global/rate-limited"), ended)
    asyncio.run(cloud.client().terminate_instance("i-1"))
    assert len(cloud.asked) == 3 and len(no_waiting) == 2

    cloud = Lambda(turned_away(), httpx.Response(200, json={"data": []}))
    assert asyncio.run(cloud.client().list_instances()) == []


@pytest.mark.parametrize("ask, times", [
    (lambda c: c.list_instances(), lambda_api.READ_TRIES),
    (lambda c: c.terminate_instance("i-1"), lambda_api.CHANGE_TRIES),
])
def test_it_is_not_sent_for_ever(no_waiting, ask, times):
    cloud = Lambda(turned_away())
    with pytest.raises(LambdaAPIError) as said:
        asyncio.run(ask(cloud.client()))
    assert said.value.status == 429 and "too many requests" in str(said.value)
    assert len(cloud.asked) == times


def test_every_address_is_one_that_lambda_still_wants(no_waiting):
    cloud = Lambda(httpx.Response(200, json={"data": []}))
    client = cloud.client()
    asyncio.run(client.list_filesystems())
    assert cloud.asked == ["GET /api/v1/filesystems"]
    assert client._http.base_url.host == "cloud.lambda.com"
