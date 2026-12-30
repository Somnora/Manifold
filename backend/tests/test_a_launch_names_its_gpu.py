"""The cards of launches said "gpu_1x_a10 in us-east-1", and a failed one had to
be put together again by hand (Phase 561)."""
from fastapi.testclient import TestClient

from app.db import Database
from app.lambda_api import MockLambdaClient
from app.main import create_app
from tests.conftest import make_settings, mock_connect_fn

A10 = MockLambdaClient().instance_types["gpu_1x_a10"].description


def start(tmp_path):
    return create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                      connect_fn=mock_connect_fn, env_path=tmp_path / ".env")


def an_old_launch(db):
    db.create_launch(launch_id="l-old", requested_type="gpu_1x_a10", region="us-east-1",
                     filesystem="", connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch("l-old", status="failed", error="No capacity.")


def test_a_launch_says_what_its_cloud_calls_the_gpu(tmp_path):
    with TestClient(start(tmp_path)) as client:
        an_old_launch(client.app.state.orchestrator.db)
        [launch] = client.get("/launches").json()["launches"]
        # Its catalog was never read: absent, not a guess from the code.
        assert "requested_gpu" not in launch and launch["requested_type"] == "gpu_1x_a10"

        client.get("/instance-types")       # the launch form does this
        for shown in (client.get("/launches").json()["launches"][0],
                      client.get("/launches/l-old").json()):
            assert shown["requested_gpu"] == A10
            assert "launched_gpu" not in shown      # nothing was launched

    with TestClient(start(tmp_path)) as client:     # and it is known after a restart
        assert client.get("/launches/l-old").json()["requested_gpu"] == A10


def test_only_news_is_written(tmp_path):
    db = Database(tmp_path / "x.db")
    db.note_machine_types("lambda", {"a": "GPU A", "b": ""})
    assert db.gpu_words("lambda", "a") == "GPU A" == db.gpu_words(None, "a")
    assert db.gpu_words("lambda", "b") == "b" and db.gpu_words("gcp", "a") == "a"
    before = db._conn.total_changes
    db.note_machine_types("lambda", {"a": "GPU A"})
    assert db._conn.total_changes == before
    db.note_machine_types("lambda", {"a": "GPU A, 48 GB"})
    assert db.gpu_words("lambda", "a") == "GPU A, 48 GB"
