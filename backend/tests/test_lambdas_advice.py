"""Lambda says what to do with most of its refusals, in a field of its own. Nobody
ever saw it (Phase 551): a new account without a payment method was only told that
it is inactive. The answers here are those of Lambda's published description."""
import httpx
import pytest

from app.db import Database
from app.lambda_api import LambdaAPIError, MockLambdaClient, RealLambdaClient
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


def test_the_pages_are_told_as_well(tmp_path):
    with app_client(tmp_path, Lambda(inactive()).client()) as client:
        answer = client.get("/instance-types")
        assert answer.status_code == 403
        assert answer.json()["detail"] == f"Lambda API: Your account is inactive. {ADVICE}"
