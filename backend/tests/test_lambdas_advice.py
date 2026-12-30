"""Lambda says what to do with most of its refusals, in a field of its own. Nobody
ever saw it (Phase 551): a new account without a payment method was only told that
it is inactive. The answers here are those of Lambda's published description."""
import httpx
import pytest

from app.db import Database
from app.lambda_api import (LambdaAPIError, MockLambdaClient, RealLambdaClient,
                            UnconfiguredLambdaClient)
from app.orchestrator import Orchestrator, nothing_came_of
from tests.conftest import make_settings, mock_connect_fn
from tests.test_lambda_silent import Lambda, app_client

ADVICE = ("Make sure you have verified your email address and have a valid payment "
          "method. Contact Support if problems continue.")


def inactive():
    return httpx.Response(403, json={"error": {
        "code": "global/account-inactive", "message": "Your account is inactive.",
        "suggestion": ADVICE}})


@pytest.mark.parametrize("message, advice, said", [
    ("Quota exceeded.", "Contact Support.", "Quota exceeded. Contact Support."),
    ("Quota exceeded", " Contact Support. ", "Quota exceeded. Contact Support."),
    ("No. Try later.", "Try later.", "No. Try later."), ("No", "", "No")])
def test_what_is_wrong_and_then_the_advice(message, advice, said):
    assert LambdaAPIError("x", message, advice).said == said


async def test_a_launch_that_lambda_refuses_says_what_to_do(tmp_path):
    lambdas = Lambda(inactive())
    real = RealLambdaClient("made-up-key", transport=httpx.MockTransport(lambdas))
    mock = MockLambdaClient()
    mock.launch_instance = real.launch_instance
    orch = Orchestrator(make_settings(tmp_path), mock, Database(tmp_path / "x.db"),
                        connect_fn=mock_connect_fn)
    launch = await orch.request_launch(instance_type="gpu_1x_a10", region="us-east-1",
                                       filesystem="manifold-data")
    ended = await orch.wait_for_launch(launch["id"])
    assert ended["status"] == "failed" and len(lambdas.asked) == 1
    assert ended["error"] == (f"Lambda refused the launch: Your account is inactive. {ADVICE} "
                              f"(global/account-inactive)")
    assert nothing_came_of(ended) is None
    await real.close()


@pytest.mark.parametrize("answer, status, said", [
    (inactive(), 400, f"Lambda knows this key, but refuses its account: Your account is "
                      f"inactive. {ADVICE} Nothing was saved."),
    (httpx.Response(401, json={"error": {"code": "global/invalid-api-key",
                                         "message": "API key was invalid."}}),
     400, "Lambda rejected this key: API key was invalid."),
    (httpx.Response(500, json={"error": {"code": "global/internal-error",
                                         "message": "An unexpected error occurred."}}),
     502, "The key could not be checked, so it was not saved. Lambda answered: An unexpected"),
])
def test_only_a_key_that_lambda_does_not_know_is_called_rejected(tmp_path, answer, status, said):
    """Phase 555. Somebody with a new account made one key after the other."""
    with app_client(tmp_path, UnconfiguredLambdaClient(),
                    lambda_client_factory=lambda key: Lambda(answer).client()) as client:
        told = client.post("/settings/lambda-key", json={"api_key": "a-key"})
    assert told.status_code == status and told.json()["detail"].startswith(said)
    assert not (tmp_path / ".env").exists()


def test_what_runs_there_is_not_known_and_why(tmp_path):
    with app_client(tmp_path, Lambda(inactive()).client()) as client:
        silent = client.get("/instances").json()["clouds_not_answering"]
    assert [cloud["problem"] for cloud in silent] == [f"Your account is inactive. {ADVICE}"]


def test_the_pages_are_told_as_well(tmp_path):
    with app_client(tmp_path, Lambda(inactive()).client()) as client:
        answer = client.get("/instance-types")
        assert answer.status_code == 403
        assert answer.json()["detail"] == f"Lambda API: Your account is inactive. {ADVICE}"
