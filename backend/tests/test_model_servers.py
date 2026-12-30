"""A model server of one's own, on another computer or a VM (Phase 567).

It could only be named in config.yaml, nobody had tried it, it took no key, and
Manifold said "this computer" about it. These tests ask a real server over HTTP."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import brains as brains_module
from app import main, model_servers
from app.config import HubSettings, LocalBrainEndpoint
from tests.conftest import make_settings
from tests.test_settings import make_unconfigured_app

KEY = "s3cr3t-0f-the-server"


class Box:
    """A computer with an OpenAI-compatible server on it."""

    def __init__(self):
        self.key, self.rows, self.asked, self.status = "", [{"id": "qwen", "max_model_len": 32768}], [], 200
        box = self

        class Handler(BaseHTTPRequestHandler):
            def _say(self, status, body):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _come_in(self):
                box.asked.append((self.path, self.headers.get("Authorization")))
                if box.key and self.headers.get("Authorization") != f"Bearer {box.key}":
                    self._say(401, {"error": f"not {self.headers.get('Authorization')}"})
                    return False
                return True

            def do_GET(self):
                if self._come_in():
                    ok = self.path == "/v1/models"
                    self._say(box.status if ok else 404, {"data": box.rows} if ok else {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if not self._come_in():
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for delta, why in (({"content": "hello from the box"}, None), ({}, "stop")):
                        said = {"id": "1", "object": "chat.completion.chunk", "model": body["model"],
                                "choices": [{"index": 0, "delta": delta, "finish_reason": why}]}
                        self.wfile.write(f"data: {json.dumps(said)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self._say(200, {"id": "1", "object": "chat.completion", "model": body["model"],
                                    "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                        "role": "assistant", "content": "hello from the box"}}],
                                    "usage": {"prompt_tokens": 3, "completion_tokens": 4}})

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,))
        self.thread.start()

    def off(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@pytest.fixture
def box():
    box = Box()
    yield box
    if box.thread.is_alive():
        box.off()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "STARTED_WITH", {})
    monkeypatch.setenv(model_servers.key_name("my-box"), "")
    with TestClient(make_unconfigured_app(tmp_path)) as client:
        client.env = tmp_path / ".env"
        yield client


def add(client, box, name="my-box", **more):
    return client.post("/model-servers", json={"name": name, "address": box.address, **more})


def ask(client, model="local:my-box/qwen"):
    return client.post("/v1/chat/completions", json={
        "model": model, "messages": [{"role": "user", "content": "hi"}]})


def test_its_models_can_be_used_at_once_and_not_after_it_is_removed(client, box):
    said = add(client, box, name=" My-Box ")
    assert said.status_code == 201
    assert said.json() == {"name": "my-box", "address": f"{box.address}/v1",
                           "models": ["qwen"], "warning": ""}
    [brain] = [b for b in client.get("/brains").json()["brains"] if b["kind"] == "server"]
    assert brain["ref"] == "local:my-box/qwen" and brain["location"] == "own_server"
    assert brain["label"] == "qwen (my-box, your own server)"
    assert brain["context_length"] == 32768 and brain["engine"] is None
    # vLLM said it with its models, so its log is not filled with questions for Ollama.
    assert {path for path, _ in box.asked} == {"/v1/models"}
    assert "local:my-box/qwen" in [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ask(client).json()["choices"][0]["message"]["content"] == "hello from the box"
    [row] = client.get("/model-servers").json()["servers"]
    assert row["models"] == ["qwen"] and row["has_key"] is False

    assert client.delete("/model-servers/my-box").json() == {"removed": "my-box"}
    assert client.get("/model-servers").json() == {"servers": []}
    assert ask(client).status_code == 404
    assert client.delete("/model-servers/my-box").status_code == 404


@pytest.mark.parametrize("row, reads, engine", [
    # As llama-server 1.1.1 says it.
    ({"meta": {"n_ctx": 8192, "n_ctx_train": 262144}, "owned_by": "llamacpp"}, 8192, "llamacpp"),
    ({"max_model_len": 32768, "context_length": 1, "owned_by": "vllm"}, 32768, "vllm"),
    ({"meta": {"n_ctx_train": 262144}, "owned_by": "me"}, None, None),  # what it was made for
    ({"meta": None, "max_model_len": True, "owned_by": ["vllm"]}, None, None),
    ({"max_model_len": 2 ** 70}, None, None)])
def test_a_server_says_how_much_it_reads_and_what_it_is(client, box, row, reads, engine):
    box.rows = [{"id": "qwen", **row}]
    assert add(client, box).status_code == 201
    [brain] = [b for b in client.get("/brains").json()["brains"] if b["kind"] == "server"]
    assert (brain["context_length"], brain["engine"]) == (reads, engine)


def test_its_key_goes_to_it_and_nowhere_else(client, box):
    box.key = KEY
    said = add(client, box)
    assert said.status_code == 502 and "wants a key" in said.json()["detail"]
    said = add(client, box, key="wrong-key")
    assert said.status_code == 502 and "does not accept this key" in said.json()["detail"]
    assert "wrong-key" not in said.text and not client.env.exists()

    assert add(client, box, key=f" {KEY}\n").status_code == 201
    assert client.env.read_text(encoding="utf-8") == f"MODEL_SERVER_KEY_MY_BOX={KEY}\n"
    assert ask(client).status_code == 200
    assert box.asked[-1] == ("/v1/chat/completions", f"Bearer {KEY}")
    told = client.get("/model-servers").text + client.get("/brains").text + client.get("/audit").text
    assert KEY not in told and '"has_key":true' in client.get("/model-servers").text.replace(" ", "")

    client.delete("/model-servers/my-box")
    assert KEY not in client.env.read_text(encoding="utf-8")


def test_an_agent_session_runs_on_it(client, box):
    box.key = KEY
    add(client, box, key=KEY)
    said = client.post("/harness/sessions", json={
        "model": "local:my-box/qwen", "message": "Say hello"})
    assert said.status_code == 201, said.text
    url = f"/harness/sessions/{said.json()['id']}"
    for _ in range(100):
        if client.get(url).json()["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    session = client.get(url).json()
    assert "hello from the box" in json.dumps(session["turns"]), session["status"]
    assert session["context_window"] == 32768


def test_a_body_that_is_refused_does_not_repeat_the_key(client, box):
    said = add(client, box, key=KEY, port=8000)
    assert said.status_code == 422 and KEY not in said.text


def test_one_that_is_off_is_listed_as_silent_and_asked_again_later(client, box, monkeypatch):
    add(client, box)
    box.off()
    client.app.state.brains.look_again()
    assert client.get("/model-servers").json()["servers"][0]["models"] is None
    assert not [b for b in client.get("/brains").json()["brains"] if b["kind"] == "server"]
    said = ask(client)
    assert said.status_code == 404 and "does not answer now" in said.text

    # A computer that is off holds up a question for seconds: not every ten of them.
    asked = []
    monkeypatch.setattr(brains_module.ExternalBrainClient, "model_info",
                        lambda self, port: asked.append(self.base_url))
    client.app.state.brains._local_cache = None
    client.get("/model-servers")
    assert asked == []


@pytest.mark.parametrize("typed, kept", [
    ("10.0.0.5:8000", "http://10.0.0.5:8000/v1"),
    (" http://GPU-Box:8000/ ", "http://gpu-box:8000/v1"),
    ("https://models.example.com/v1/", "https://models.example.com/v1"),
    ("https://example.com/llm/v1/chat/completions", "https://example.com/llm/v1"),
    ("http://localhost:8080/v1/models", "http://localhost:8080/v1"),
    ("[fd00::5]:8000", "http://[fd00::5]:8000/v1"),
])
def test_what_somebody_types_becomes_the_address(typed, kept):
    assert model_servers.address(typed) == kept


@pytest.mark.parametrize("typed, why", [
    ("ftp://box/v1", "no address"), ("my box:8000", "no address"), ("http://", "no address"),
    ("http://[fd00::5", "no address"), ("http://bo\x00x", "no address"),
    ("box:99999", "port"), ("http://me:pw@box:8000", "login"),
    ("http://box:8000/v1?key=abc", "field of its own"),
    ("http://169.254.169.254/v1", "No model server"), ("0.0.0.0:8000", "No model server"),
])
def test_what_is_no_address_is_refused_before_anybody_is_asked(client, typed, why):
    said = client.post("/model-servers", json={"name": "x", "address": typed})
    assert said.status_code == 422 and why in said.json()["detail"]
    assert "pw" not in said.json()["detail"] and "abc" not in said.json()["detail"]


@pytest.mark.parametrize("address, warned", [
    ("http://192.168.1.4:8000/v1", False), ("http://100.101.1.2:8000/v1", False),
    ("http://gpu-box:8000/v1", False), ("http://box.tail1.ts.net/v1", False),
    ("https://models.example.com/v1", False),
    ("http://8.8.4.4:8000/v1", True),
    ("http://models.example.com/v1", True),
])
def test_plain_http_over_the_internet_is_said(address, warned):
    assert bool(model_servers.read_along(address)) is warned


def test_names_and_addresses_that_are_taken(client, box, monkeypatch):
    assert add(client, box, name="ollama").status_code == 409
    assert add(client, box, name="a/b").status_code == 422
    assert add(client, box).status_code == 201
    said = add(client, box)
    assert said.status_code == 409 and "called my-box already" in said.json()["detail"]
    said = add(client, box, name="other")
    assert said.status_code == 409 and "as my-box" in said.json()["detail"]
    said = client.post("/model-servers", json={
        "name": "openai", "address": "https://api.openai.com/v1", "key": "sk-12345678"})
    assert said.status_code == 422 and "Keys for models" in said.json()["detail"]
    monkeypatch.setenv("MANIFOLD_PORT", "8123")
    said = client.post("/model-servers", json={"name": "me", "address": "localhost:8123"})
    assert said.status_code == 422 and "Manifold itself" in said.json()["detail"]


@pytest.mark.parametrize("change, why", [
    ({"status": 404}, "ends in /v1"), ({"rows": "nothing"}, "no list of models")])
def test_what_answers_but_serves_no_models_is_not_added(client, box, change, why):
    for name, value in change.items():
        setattr(box, name, value)
    said = add(client, box)
    assert said.status_code == 502 and why in said.json()["detail"]
    assert client.get("/model-servers").json() == {"servers": []}


def test_nothing_answers_names_the_tunnel(client, box):
    box.off()
    said = add(client, box)
    assert said.status_code == 502 and "ssh -N -L" in said.json()["detail"]


def test_one_in_config_yaml_on_another_computer_is_not_called_this_one(tmp_path):
    settings = make_settings(tmp_path, hub=HubSettings(local_endpoints=(
        LocalBrainEndpoint("here", "http://127.0.0.1:11434/v1"),
        LocalBrainEndpoint("there", "http://192.168.1.4:8000/v1"))))
    registry = brains_module.BrainRegistry(settings, SimpleNamespace(), None, None)
    assert [(e.name, e.elsewhere) for e in registry._engines()] == [
        ("here", False), ("there", True)]
