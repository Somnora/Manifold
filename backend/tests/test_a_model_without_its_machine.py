"""A trained model comes to this computer when its machine has ended (Phase 623).

A job on a GPU of its own ends that machine, and the .gguf that it wrote stays on
the filesystem. Bringing it here took another machine.
"""

import time

import pytest

from app.storage import MockReading, MockStorage, StorageError

MODEL = bytes(range(256)) * 12_000          # three pieces of a download
WHERE = {"filesystem": "manifold-data", "name": "mails.gguf"}


class BreaksOff(MockStorage):
    """The line is gone after `whole` pieces, for good."""

    whole = 99

    def read(self, key, offset=0):
        self.asked = [*getattr(self, "asked", []), offset]
        storage, reading = self, super().read(key, offset)

        class Reading(MockReading):
            def read(self, size):
                if not storage.whole:
                    raise StorageError("refused", "Lambda's file access is gone.")
                storage.whole -= 1
                return super().read(size)

        return Reading(self.contents[key], reading.mark, offset)


@pytest.fixture
def mock_storage():
    storage = BreaksOff({})
    storage.put("models/mails.gguf", MODEL)
    return storage


@pytest.fixture
def library(client, tmp_path):
    client.app.state.model_library = tmp_path / "library"
    return tmp_path / "library"


def test_it_comes_from_the_filesystem(client, library, mock_client):
    got = client.post("/models/pull", json=WHERE)
    assert got.status_code == 200, got.text
    assert (library / "mails.gguf").read_bytes() == MODEL
    assert [p.name for p in library.iterdir()] == ["mails.gguf"]
    assert mock_client.launch_calls == []
    [entry] = [e for e in client.get("/audit").json()["entries"] if e["action"] == "model_pull"]
    assert "manifold-data:models/mails.gguf" in entry["detail"]


def test_it_goes_on_where_it_stopped(client, library, mock_storage):
    mock_storage.whole = 2
    got = client.post("/models/pull", json=WHERE)
    assert (got.status_code, got.json()["detail"]) == (502, "Lambda's file access is gone.")
    [pull] = client.get("/models/pulls").json()["pulls"]
    assert (pull["status"], pull["filesystem"], pull["source"]) == (
        "failed", "manifold-data", "storage")
    assert pull["kept_bytes"] == 2 * 1024 * 1024

    mock_storage.whole = 99
    got = client.post("/models/pull", json=WHERE).json()
    assert got["resumed_from_bytes"] == 2 * 1024 * 1024
    assert mock_storage.asked[-1] == 2 * 1024 * 1024
    assert (library / "mails.gguf").read_bytes() == MODEL


def test_not_with_the_rest_of_another_model(client, library, mock_storage):
    """The job ran again meanwhile, under the same name."""
    mock_storage.whole = 2
    client.post("/models/pull", json=WHERE)
    other = MODEL[::-1]
    mock_storage.put("models/mails.gguf", other)
    mock_storage.whole = 99
    got = client.post("/models/pull", json=WHERE).json()
    assert got["resumed_from_bytes"] == 0
    assert (library / "mails.gguf").read_bytes() == other


def test_what_came_from_elsewhere_is_not_gone_on_with(client, library, mock_storage):
    library.mkdir(exist_ok=True)
    (library / "mails.gguf.partial").write_bytes(b"something else")
    assert client.post("/models/pull", json=WHERE).json()["resumed_from_bytes"] == 0
    assert (library / "mails.gguf").read_bytes() == MODEL


def test_a_model_that_is_not_there(client, library):
    got = client.post("/models/pull", json={**WHERE, "name": "other.gguf"})
    assert got.status_code == 404
    assert got.json()["detail"].startswith("models/other.gguf is not on manifold-data.")
    assert client.get("/models/pulls").json()["pulls"] == []


@pytest.mark.parametrize("asked", [
    {"name": "m.gguf"}, {"filesystem": "manifold-data"},
    {**WHERE, "instance_id": "i-1"}, {**WHERE, "hf_repo": "org/repo", "hf_filename": "m.gguf"},
    {"hf_repo": "org/repo"}, {**WHERE, "name": "../m.gguf"}])
def test_one_source_and_one_name(client, library, asked):
    assert client.post("/models/pull", json=asked).status_code == 422


def test_it_also_comes_in_the_background(client, library):
    got = client.post("/models/pull", json={**WHERE, "background": True})
    assert (got.status_code, got.json()["pull"]["source"]) == (202, "storage")
    for _ in range(200):
        [pull] = client.get("/models/pulls").json()["pulls"]
        if pull["status"] != "running":
            break
        time.sleep(0.02)
    assert pull["status"] == "succeeded", pull
    assert (library / "mails.gguf").read_bytes() == MODEL
