"""Pages, the bell and a waiting job said "gpu_1x_a10" where they mean "1x A10 (24
GB PCIe)" (Phases 560 to 562)."""
from fastapi.testclient import TestClient

from app.db import Database
from app.lambda_api import MockLambdaClient
from app.main import create_app
from tests.conftest import make_settings, mock_connect_fn

A10 = MockLambdaClient().instance_types["gpu_1x_a10"].description


def start(tmp_path):
    return create_app(make_settings(tmp_path), lambda_client=MockLambdaClient(),
                      connect_fn=mock_connect_fn, env_path=tmp_path / ".env")


def test_the_words_of_a_catalog_stay(tmp_path):
    with TestClient(start(tmp_path)) as client:
        # No catalog was read: nothing is known, and nothing guessed from the code.
        assert client.get("/machine-types").json() == {"machine_types": {}}
        client.get("/instance-types")       # the launch form does this
        known = client.get("/machine-types").json()["machine_types"]
        assert set(known) == {"lambda"} and known["lambda"]["gpu_1x_a10"] == A10

    with TestClient(start(tmp_path)) as client:     # and they are there after a restart
        assert client.get("/machine-types").json()["machine_types"] == known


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
