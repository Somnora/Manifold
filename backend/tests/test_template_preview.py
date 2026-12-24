"""POST /templates/{name}/render: the preview beside the job form.

The form asks for it after every pause in typing. It names a filesystem of
the account in its paths, and asked Lambda for the list each time: up to 30
seconds for each letter while Lambda was silent.
"""

import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app.lambda_api import MockLambdaClient, SwappableLambdaClient
from app.main import create_app
from tests.conftest import make_settings, mock_connect_fn


class Lambda(MockLambdaClient):
    """Counts the questions, and can be silent or broken."""

    def __init__(self, seconds: float = 0, error: Exception | None = None):
        super().__init__()
        self.seconds, self.error, self.asked = seconds, error, 0

    async def list_filesystems(self):
        self.asked += 1
        await asyncio.sleep(self.seconds)
        if self.error:
            raise self.error
        return await super().list_filesystems()


@pytest.fixture
def preview(tmp_path):
    def start(cloud):
        # Not mock mode, but with a made-up Lambda: nothing real is asked.
        client = TestClient(create_app(
            make_settings(tmp_path),
            lambda_client=SwappableLambdaClient(cloud),
            storage_factory=lambda fs: None,
            connect_fn=mock_connect_fn,
            sidecar_factory=lambda conn: None,
            env_path=tmp_path / ".env",
        ))

        def ask(model="org/model"):
            answer = client.post("/templates/vllm-serve/render",
                                 json={"model_id": model})
            assert answer.status_code == 200, answer.text
            return answer.json()["rendered"]
        return ask
    return start


def test_lambda_is_not_asked_for_every_letter(preview):
    cloud = Lambda()
    ask = preview(cloud)
    shown = [ask(model) for model in ("o", "or", "org")]
    assert cloud.asked == 1
    assert all("/lambda/nfs/manifold-data" in text for text in shown)


def test_a_silent_lambda_does_not_hold_the_preview_up(preview):
    cloud = Lambda(seconds=30)
    ask = preview(cloud)
    started = time.monotonic()
    shown = [ask(), ask()]
    assert time.monotonic() - started < 15
    assert cloud.asked == 1
    # The name is not known, and the preview does not make one up.
    assert all("<filesystem>" in text for text in shown)


def test_a_lambda_that_refuses_does_not_either(preview):
    shown = preview(Lambda(error=RuntimeError("no")))()
    assert "<filesystem>" in shown
