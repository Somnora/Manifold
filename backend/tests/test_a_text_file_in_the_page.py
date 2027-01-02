"""Phase 663: a text file on a filesystem is read and changed without a machine."""

import pytest
from fastapi.testclient import TestClient

from app import stored_text
from app.main import create_app
from app.storage import MockStorage
from app.stored_text import NoText, NotSaved, read, save, what_is_wrong
from tests.conftest import make_settings
from tests.s3_box import S3Box

CONFIG = "configs/mine.yaml"


@pytest.fixture(params=["demo", "s3"])
def storage(request):
    """The demo's own and the real one have to do the same."""
    if request.param == "demo":
        yield MockStorage({})
        return
    box = S3Box()
    yield box.storage()
    box.close()


def text_of(storage, key=CONFIG) -> str:
    return read(storage, key)["text"]


def test_it_is_read_changed_and_read_again(storage):
    storage.put(CONFIG, "micro_batch_size: 4\n# Größe\n".encode())
    there = read(storage, CONFIG)
    assert there["text"] == "micro_batch_size: 4\n# Größe\n"
    assert there["size_bytes"] == 30 and "shown_bytes" not in there
    assert there["last_modified"] == storage.look(CONFIG).last_modified
    saved = save(storage, CONFIG, "micro_batch_size: 2\n", there["mark"])
    assert saved == {"key": CONFIG, "mark": saved["mark"], "size_bytes": 20}
    assert text_of(storage) == "micro_batch_size: 2\n" and saved["mark"] != there["mark"]
    # And once more, without reading it in between.
    save(storage, CONFIG, "", saved["mark"])
    assert text_of(storage) == ""
    with pytest.raises(KeyError):
        read(storage, "configs/not-there.yaml")


def test_nothing_of_somebody_else_is_lost(storage):
    storage.put(CONFIG, b"a: 1\n")
    mark = read(storage, CONFIG)["mark"]
    storage.put(CONFIG, b"a: 2\n")      # a job, an agent or another window
    with pytest.raises(NotSaved, match="has changed since you opened it"):
        save(storage, CONFIG, "a: 3\n", mark)
    with pytest.raises(NotSaved, match="there is a file configs/mine.yaml already"):
        save(storage, CONFIG, "a: 3\n")
    assert text_of(storage) == "a: 2\n"
    storage.delete_file(CONFIG)
    with pytest.raises(NotSaved, match="is not there any more"):
        save(storage, CONFIG, "a: 3\n", mark)
    assert save(storage, "configs/other.yaml", "a: 3\n")["key"] == "configs/other.yaml"
    assert [f.key for f in storage.list_files()] == ["configs/other.yaml"]


def test_of_a_long_file_only_the_beginning(storage, monkeypatch):
    monkeypatch.setattr(stored_text, "SHOWN", 20)
    storage.put("synthesized/rows.jsonl", b'{"a": 1}\n{"b": "' + "ü".encode() * 9 + b'"}\n')
    long = read(storage, "synthesized/rows.jsonl")      # cut inside a letter, and then to whole rows
    assert long["text"] == '{"a": 1}\n' and long["shown_bytes"] == 9 and long["size_bytes"] == 37
    assert "mark" not in long
    storage.put("one-line.txt", "ü".encode() * 11)
    assert text_of(storage, "one-line.txt") == "ü" * 10
    storage.put("fits.txt", b"x" * 20)
    assert read(storage, "fits.txt")["mark"]
    with pytest.raises(NotSaved, match="has 21 bytes, and a file that is changed here has 20 at most"):
        save(storage, "fits.txt", "x" * 21, read(storage, "fits.txt")["mark"])


def test_what_is_no_text(storage):
    for data in (b"\x00\x01GGUF", b"\xff\xfeh\x00i\x00", b"caf\xe9"):
        storage.put("x.txt", data)
        with pytest.raises(NoText, match="x.txt is not a text file"):
            read(storage, "x.txt")


@pytest.mark.parametrize("path, text, why", [
    ("/etc/passwd", "x", "no place on the filesystem"), ("../x", "x", "no place on the filesystem"),
    ("", "x", "no place on the filesystem"), ("x.txt", "\ud800", "a character in it")])
def test_what_is_not_written(storage, path, text, why):
    with pytest.raises(NotSaved, match=why):
        save(storage, path, text)
    assert storage.list_files() == []


@pytest.mark.parametrize("name, text, says", [
    ("a.yaml", "a: 1\nb: [1, 2\nc: 3\n", "it is not valid YAML: line 3"),
    ("a.YML", "lr: 1\nx: 2\nlr: 3\n", "a key stands in it twice, and the later one counts: lr (line 1)"),
    ("a.yaml", "when: 2026-13-45\n", "it cannot be read: month must be in 1..12"),
    ("a.yaml", "[" * 3000, "it cannot be read: "),
    ("a.json", '{"a": 1,\n}', "it is not valid JSON: line "),
    ("a.jsonl", '{"a": 1}\n\n{"a": }\n', "line 3 is not valid JSON: "),
    ("a.yaml", "a: 1\n", ""), ("a.json", "[]", ""), ("a.jsonl", '{"a": 1}\r\n', ""),
    ("a.txt", "a: [", ""), ("a.yaml", "", "")])
def test_a_program_could_not_read_it(name, text, says):
    said = what_is_wrong(name, text)
    assert said.startswith(says) and bool(said) == bool(says)


def test_it_is_saved_all_the_same():
    storage = MockStorage({})
    assert "not valid YAML" in save(storage, CONFIG, "a: [")["wrong"]
    assert text_of(storage) == "a: ["


WHERE = {"filesystem": "manifold-data", "path": CONFIG}


def test_the_routes(client, mock_storage):
    mock_storage.put(CONFIG, b"a: 1\n")
    there = client.get("/storage/text", params=WHERE).json()
    assert there == {"filesystem": "manifold-data", "key": CONFIG, "text": "a: 1\n",
                     "size_bytes": 5, "mark": there["mark"], "last_modified": there["last_modified"]}
    saved = client.put("/storage/text", json={**WHERE, "text": "a: 2\n", "mark": there["mark"]})
    assert saved.status_code == 200 and mock_storage.contents[CONFIG] == b"a: 2\n"
    again = client.put("/storage/text", json={**WHERE, "text": "a: 3\n", "mark": there["mark"]})
    assert again.status_code == 409 and again.json()["detail"] == (
        "Nothing was saved: configs/mine.yaml has changed since you opened it. Open it again, or "
        "give this one another name.")
    mock_storage.put("x.txt", b"\0")
    assert client.get("/storage/text", params={**WHERE, "path": "x.txt"}).status_code == 415
    missing = client.get("/storage/text", params={**WHERE, "path": "no.txt"})
    assert missing.status_code == 404
    assert missing.json() == {"detail": "file 'no.txt' not found", "missing": "no.txt"}
    elsewhere = client.get("/storage/text", params={**WHERE, "filesystem": "no-such"})
    assert elsewhere.status_code == 404 and "missing" not in elsewhere.json()
    new = client.put("/storage/text", json={**WHERE, "path": "scripts/mine.py", "text": "print(1)\n"})
    assert new.status_code == 200 and mock_storage.contents["scripts/mine.py"] == b"print(1)\n"
    done = [(r["action"], r["detail"]) for r in client.app.state.orchestrator.db.list_audit(limit=20)
            if r["action"].startswith("file_")]
    assert done == [("file_upload", "manifold-data:scripts/mine.py (9 bytes, written in the page)"),
                    ("file_upload", f"manifold-data:{CONFIG} (5 bytes, changed in the page)"),
                    ("file_download", f"manifold-data:{CONFIG} (read)")]


def test_a_volume_at_google(client):
    client.app.state.orchestrator.db.create_volume(name="vol", zone="us-central1-a", size_gb=50)
    answer = client.get("/storage/text", params={"filesystem": "vol", "path": CONFIG})
    assert answer.status_code == 404 and "vol is a data volume at Google Cloud" in answer.json()["detail"]


def test_a_visitor_of_the_demo_opens_what_its_jobs_name(tmp_path):
    from app.training_config import wrong
    with TestClient(create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env",
                               mock_seed_days=30)) as demo:
        jobs = [t for t in demo.get("/tasks").json()["tasks"] if t["template"] == "axolotl-finetune"]
        trained = {t["parameters"]["config_path"] for t in jobs}
        assert len(trained) == 2
        listed = {f["key"]: f["size_bytes"] for f in demo.get(
            "/storage/folder", params={"filesystem": "manifold-data", "folder": "configs/"}).json()["files"]}
        template = demo.app.state.autopilot.templates["axolotl-finetune"]
        for name in trained:
            shown = demo.get("/storage/text", params={**WHERE, "path": f"configs/{name}"}).json()
            assert shown["size_bytes"] == listed[f"configs/{name}"] == len(shown["text"].encode())
            assert wrong(name, shown["text"], template) is None
            # The page says it when a file was changed after the job had read it.
            assert all(shown["last_modified"] < t["started_at"] for t in jobs
                       if t["parameters"]["config_path"] == name)
        invented = demo.get("/storage/text", params={**WHERE, "path": "synthesized/support-8b.jsonl"})
        assert invented.status_code == 502 and "the file is invented" in invented.json()["detail"]
