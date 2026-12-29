"""Phase 121: first-class local workstation engines & explicit hybrid escalation.

All tests run 100% offline against mocks (zero live spend, zero network,
no MLX or llama.cpp installation required).

Covers:
1. LocalRunnerManager: MLX + llama-server detection, strict 127.0.0.1 argv
   construction, GGUF library path confinement, mock subprocess lifecycle,
   log tailing, stop_runner & lifespan stop_all reaping, BrainRegistry + /v1
   Gateway auto-discovery.
2. localmodels: Ollama Modelfile num_ctx / temperature / system_prompt +
   injection refusal; resumable SFTP & HuggingFace Hub pulls surviving drops;
   HTTP 200 restart when Range ignored; SHA-256 verification & mismatch
   discard; HF_TOKEN never logged/stored; background pull + cancel; local
   model deletion + active-pull 409 guard.
3. BrainRegistry + ExternalBrainClient: pooled httpx.AsyncClient reuse &
   aclose(); uncapped (>8) local model listing; dynamic api:<provider>/<model>
   override (registry + Gateway alias); truthful nullable BrainInfo metadata.
4. Explicit hybrid local <-> cloud-GPU escalation: no silent escalation without
   policy; `escalate_turn` tool single-turn deep routing & automatic return to
   fast model; consecutive `verify_workspace` failure auto-escalation;
   `max_escalations` budget refusal; GET/PUT /harness/sessions/{id}/tier-policy
   + RBAC; Phase 121 HTTP-only MCP tools.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.localmodels as lm
import app.mcp_server as mcp_server
from app.brains import BrainRegistry, ExternalBrainClient
from app.sidecar_client import MockSidecarClient
from app.harness.escalation import (
    TierPolicyError,
    commit_escalation,
    peek_turn_tier,
    record_verify_outcome,
    request_manual_escalation,
    validate_tier_policy,
)
from app.local_runners import (
    LocalRunnerError,
    LocalRunnerManager,
    build_llamacpp_argv,
    build_mlx_argv,
    detect_llamacpp_command,
    detect_mlx_command,
)
from tests.harness_support import (
    Reply,
    ScriptedModel,
    build_harness_app,
    call,
    isolate_home,
)
from tests.test_auto_manage import _app, _fast
from tests.test_chat import make_serving_task
from tests.test_reconcile import launch_connected

OWNER = "owner-token-phase-121"


# -- fake subprocess for LocalRunnerManager tests ------------------------------


class FakeStream:
    def __init__(self, lines: list[bytes]):
        self._queue: asyncio.Queue[bytes] = asyncio.Queue()
        for line in lines:
            self._queue.put_nowait(line)

    def push(self, line: bytes) -> None:
        self._queue.put_nowait(line)

    def close(self) -> None:
        self._queue.put_nowait(b"")

    async def readline(self) -> bytes:
        return await self._queue.get()


class FakeProc:
    def __init__(self, argv: list[str], *, pid: int = 4242, lines=None, ignore_term: bool = False):
        self.argv = list(argv)
        self.pid = pid
        self.returncode: int | None = None
        self.stdout = FakeStream(lines or [b"server listening on 127.0.0.1\n"])
        self._done = asyncio.Event()
        self.terminated = False
        self.killed = False
        self._ignore_term = ignore_term

    def terminate(self) -> None:
        self.terminated = True
        if not self._ignore_term and self.returncode is None:
            self.returncode = -15
            self.stdout.close()
            self._done.set()

    def kill(self) -> None:
        self.killed = True
        if self.returncode is None:
            self.returncode = -9
            self.stdout.close()
            self._done.set()

    async def wait(self) -> int:
        await self._done.wait()
        return self.returncode if self.returncode is not None else 0


# ==============================================================================
# 1. LocalRunnerManager: detection, strict 127.0.0.1 argv, lifecycle & routing
# ==============================================================================


def test_detect_mlx_and_llamacpp():
    # Non-Apple Silicon never reports MLX even if binary/module exist.
    assert detect_mlx_command(
        which=lambda n: "/opt/bin/mlx_lm.server",
        apple_silicon=False,
        module_probe=lambda: True,
    ) is None

    # Apple Silicon prefers CLI binary, falls back to python -m mlx_lm.server.
    assert detect_mlx_command(
        which=lambda n: "/opt/homebrew/bin/mlx_lm.server" if n == "mlx_lm.server" else None,
        apple_silicon=True,
        module_probe=lambda: False,
    ) == ["/opt/homebrew/bin/mlx_lm.server"]

    mod_cmd = detect_mlx_command(
        which=lambda n: None,
        apple_silicon=True,
        module_probe=lambda: True,
    )
    assert mod_cmd is not None and mod_cmd[1:] == ["-m", "mlx_lm.server"]

    assert detect_llamacpp_command(
        which=lambda n: "/opt/homebrew/bin/llama-server" if n == "llama-server" else None
    ) == ["/opt/homebrew/bin/llama-server"]
    assert detect_llamacpp_command(which=lambda n: None) is None


def test_argv_strict_loopback_and_gguf_confinement(tmp_path):
    lib = tmp_path / "models"
    lib.mkdir()
    (lib / "coder.gguf").write_bytes(b"GGUF")

    mlx_argv = build_mlx_argv(
        ["/bin/mlx_lm.server"], model="mlx-community/Qwen3-8B-4bit",
        port=18110, max_tokens=4096,
    )
    assert "--host" in mlx_argv
    assert mlx_argv[mlx_argv.index("--host") + 1] == "127.0.0.1"
    assert "--port" in mlx_argv and mlx_argv[mlx_argv.index("--port") + 1] == "18110"
    assert mlx_argv[-2:] == ["--max-tokens", "4096"]
    # Not said is not the server's own 512, which ends an answer half way.
    assert build_mlx_argv(["mlx"], model="a/b", port=18110)[-2:] == [
        "--max-tokens", "16384"]
    # What it keeps of earlier requests may take a quarter of the memory.
    limited = build_mlx_argv(["mlx"], model="a/b", port=18110, memory_gb=16)
    assert limited[limited.index("--prompt-cache-bytes") + 1] == "4000000000"
    assert "--prompt-cache-bytes" not in mlx_argv
    # Its own temperature is 0, and a small model then goes round in circles.
    assert mlx_argv[mlx_argv.index("--temp") + 1] == "0.8"

    # Local GGUF resolves strictly inside library_dir.
    llama_argv, served = build_llamacpp_argv(
        ["/bin/llama-server"], model="coder.gguf", library_dir=lib,
        port=18111, ctx_size=65536, n_gpu_layers=999, parallel=4,
        cache_type_k="q8_0", cache_type_v="q4_0", flash_attn=True,
    )
    assert served == "coder.gguf"
    assert llama_argv[llama_argv.index("--host") + 1] == "127.0.0.1"
    assert llama_argv[llama_argv.index("-m") + 1] == str((lib / "coder.gguf").resolve())
    assert "--jinja" in llama_argv
    assert "--flash-attn" in llama_argv
    assert llama_argv[llama_argv.index("--ctx-size") + 1] == "65536"

    # HuggingFace -hf spec works with quantization tag.
    hf_argv, hf_served = build_llamacpp_argv(
        ["/bin/llama-server"], model="bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M",
        library_dir=lib, port=18112,
    )
    assert hf_served == "bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
    assert hf_argv[hf_argv.index("-hf") + 1] == hf_served

    # Path traversal and arbitrary filesystem paths are refused.
    for bad in ("../secret.gguf", "/etc/passwd.gguf", "--evil-flag", "bad model; rm -rf"):
        with pytest.raises(LocalRunnerError):
            build_llamacpp_argv(["/bin/llama-server"], model=bad, library_dir=lib, port=18113)

    # Missing local GGUF gives 404.
    with pytest.raises(LocalRunnerError) as exc:
        build_llamacpp_argv(["/bin/llama-server"], model="missing.gguf", library_dir=lib, port=18114)
    assert exc.value.status == 404


def test_local_runner_http_lifecycle_brains_and_gateway_discovery(tmp_path):
    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    lib = tmp_path / "models"
    lib.mkdir()
    (lib / "local-coder.gguf").write_bytes(b"GGUF-DATA")
    app.state.model_library = lib

    spawned: list[FakeProc] = []

    async def fake_spawn(argv):
        proc = FakeProc(argv, pid=5000 + len(spawned), lines=[b"ready on 127.0.0.1\n"])
        spawned.append(proc)
        return proc

    runners: LocalRunnerManager = app.state.local_runners
    runners._which = lambda name: f"/fake/{name}" if name in ("llama-server", "mlx_lm.server") else None
    runners._apple_silicon = True
    runners._spawn = fake_spawn

    probe_ready = False

    async def fake_probe(url: str):
        if not probe_ready:
            return None
        for r in runners.running_endpoints():
            if url.startswith(r["base_url"]):
                return [r["model"]]
        return None

    app.state.brains._http_get = fake_probe

    with TestClient(app) as client:
        det = client.get("/local-runners")
        assert det.status_code == 200
        assert det.json()["engines"]["mlx"]["available"] is True
        assert det.json()["engines"]["llamacpp"]["available"] is True

        # Start a managed llama-server on a local GGUF.
        resp = client.post("/local-runners/start", json={
            "engine": "llamacpp",
            "model": "local-coder.gguf",
            "ctx_size": 32768,
            "cache_type_k": "q8_0",
            "cache_type_v": "q8_0",
        })
        assert resp.status_code == 201, resp.text
        runner = resp.json()["runner"]
        assert runner["host"] == "127.0.0.1"
        assert runner["status"] == "running"
        assert runner["context_length"] == 32768
        assert runner["brain_ref"] == f"local:{runner['endpoint_name']}/local-coder.gguf"
        assert len(spawned) == 1
        assert spawned[0].argv[spawned[0].argv.index("--host") + 1] == "127.0.0.1"

        # While /v1/models has not answered yet, /brains shows it truthfully with ready=False.
        brains_loading = client.get("/brains").json()["brains"]
        loading_entry = next(b for b in brains_loading if b["ref"] == runner["brain_ref"])
        assert loading_entry["ready"] is False
        assert loading_entry["engine"] == "llamacpp"
        assert loading_entry["location"] == "local_machine"
        assert loading_entry["context_length"] == 32768

        # Once /v1/models answers, it becomes ready=True and appears in /v1/models too.
        probe_ready = True
        app.state.brains._local_cache = None
        brains_ready = client.get("/brains").json()["brains"]
        ready_entry = next(b for b in brains_ready if b["ref"] == runner["brain_ref"])
        assert ready_entry["ready"] is True

        # BrainRegistry.resolve routes directly to the managed runner's loopback URL.
        chat_client, model_id, port = app.state.brains.resolve(runner["brain_ref"])
        assert isinstance(chat_client, ExternalBrainClient)
        assert chat_client.base_url == runner["base_url"]
        assert model_id == "local-coder.gguf"
        assert port == 0

        # Gateway /v1/models exposes the ready local runner when include_local_engines=true.
        assert client.put("/gateway/aliases", json={
            "aliases": {},
            "include_local_engines": True,
        }).status_code == 200
        v1_models = client.get("/v1/models").json()["data"]
        assert any(
            m["id"] == runner["brain_ref"] and m["owned_by"] == "manifold:local"
            for m in v1_models
        )

        assert "embeddings only" not in ready_entry["label"]

        # Start an MLX runner too so lifespan stop_all() is exercised on exit.
        mlx_resp = client.post("/local-runners/start", json={
            "engine": "mlx",
            "model": "mlx-community/Qwen3-8B-4bit",
        })
        assert mlx_resp.status_code == 201, mlx_resp.text
        mlx_runner = mlx_resp.json()["runner"]
        assert mlx_runner["engine"] == "mlx"

        # Stop the llama-server runner explicitly.
        stop = client.post(f"/local-runners/{runner['id']}/stop")
        assert stop.status_code == 200
        assert stop.json()["runner"]["status"] == "stopped"
        assert spawned[0].terminated is True

        # Audit log recorded start and stop.
        audit_actions = [e["action"] for e in client.get("/audit").json()["entries"]]
        assert "local_runner_start" in audit_actions
        assert "local_runner_stop" in audit_actions

    # Exiting TestClient triggers lifespan shutdown -> stop_all() terminates MLX runner too!
    assert spawned[1].terminated is True


# ==============================================================================
# 2. localmodels: Modelfile tuning, resumable SFTP/HF pulls, SHA-256, delete
# ==============================================================================


def test_modelfile_text_backwards_compat_and_agent_tuning(tmp_path):
    p = tmp_path / "coder.gguf"
    # No kwargs -> byte-identical legacy Modelfile.
    assert lm.modelfile_text(p) == f'FROM "{p}"\n'

    tuned = lm.modelfile_text(
        p, num_ctx=32768, temperature=0.2, system_prompt="You are a concise coder."
    )
    assert f'FROM "{p}"' in tuned
    assert "PARAMETER num_ctx 32768" in tuned
    assert "PARAMETER temperature 0.2" in tuned
    assert 'SYSTEM """You are a concise coder."""' in tuned

    # Rejects triple-quote injection and out-of-range num_ctx.
    with pytest.raises(lm.LocalModelError):
        lm.modelfile_text(p, system_prompt='bad """ injection')
    with pytest.raises(lm.LocalModelError):
        lm.modelfile_text(p, num_ctx=64)


def test_install_passes_num_ctx_into_modelfile(tmp_path, monkeypatch):
    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    lib = tmp_path / "models"
    lib.mkdir()
    (lib / "agent-8b.gguf").write_bytes(b"GGUF")
    app.state.model_library = lib

    log = tmp_path / "ollama.calls"
    fake_bin = tmp_path / "ollama"
    fake_bin.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        f"with open({str(log)!r}, 'a') as fh:\n"
        "    fh.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:2] == ['list']:\n"
        "    print('NAME  ID  SIZE')\n"
    )
    fake_bin.chmod(0o755)
    monkeypatch.setattr("app.brains.which_with_fallback", lambda n: str(fake_bin) if n == "ollama" else None)

    with TestClient(app) as client:
        resp = client.post("/models/install", json={
            "name": "agent-8b.gguf",
            "num_ctx": 32768,
            "temperature": 0.1,
        })
        assert resp.status_code == 200, resp.text
        calls = [json.loads(line) for line in log.read_text().splitlines()]
        create_call = next(c for c in calls if c[:1] == ["create"])
        mf = Path(create_call[3]).read_text()
        assert "PARAMETER num_ctx 32768" in mf
        assert "PARAMETER temperature 0.1" in mf


def test_resumable_sftp_pull_recovers_after_mid_transfer_drop(tmp_path):
    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    lib = tmp_path / "models"
    lib.mkdir()
    app.state.model_library = lib

    payload = b"A" * 5000 + b"B" * 5000
    expected_sha = hashlib.sha256(payload).hexdigest()

    with TestClient(app) as client:
        _, instance_id = launch_connected(client)
        conn = client.app.state.orchestrator.connections[instance_id]
        remote = "/lambda/nfs/manifold-data/models/resumable.gguf"
        conn.ssh_connection().sftp_files[remote] = payload

        # First attempt drops halfway through after writing 5000 bytes.
        real_sftp_read = conn.sftp_read
        drop_once = {"drop": True}
        seen_offsets: list[int] = []

        async def flaky_sftp_read(path: str, *, chunk_size: int = 65536, offset: int = 0,
                                  **options):
            seen_offsets.append(offset)
            if drop_once["drop"]:
                drop_once["drop"] = False
                yield payload[:5000]
                raise ConnectionError("SSH channel dropped mid-pull")
            async for chunk in real_sftp_read(path, chunk_size=chunk_size, offset=offset):
                yield chunk

        conn.sftp_read = flaky_sftp_read

        first = client.post("/models/pull", json={
            "instance_id": instance_id,
            "name": "resumable.gguf",
            "expected_sha256": expected_sha,
        })
        assert first.status_code == 409
        # Partial file is preserved at exact 5000 bytes!
        partial = lm.partial_path(lib / "resumable.gguf")
        assert partial.is_file() and partial.stat().st_size == 5000

        # Second attempt resumes from offset=5000 and verifies SHA-256!
        second = client.post("/models/pull", json={
            "instance_id": instance_id,
            "name": "resumable.gguf",
            "expected_sha256": expected_sha,
        })
        assert second.status_code == 200, second.text
        body = second.json()
        assert body["bytes"] == len(payload)
        assert body["resumed_from_bytes"] == 5000
        assert body["sha256"] == expected_sha
        assert seen_offsets == [0, 5000]
        assert (lib / "resumable.gguf").read_bytes() == payload
        assert not partial.exists()


def test_resumable_huggingface_pull_sha256_and_token_secrecy(tmp_path, monkeypatch):
    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    lib = tmp_path / "models"
    lib.mkdir()
    app.state.model_library = lib

    secret_token = "hf_super_secret_token_never_log_me"
    monkeypatch.setenv("HF_TOKEN", secret_token)

    payload = b"HEAD-BYTES-" * 400 + b"TAIL-BYTES-" * 400
    expected_sha = hashlib.sha256(payload).hexdigest()
    recorded_headers: list[dict] = []

    attempt = {"n": 0}

    def hub(request):
        headers = request.headers
        recorded_headers.append(headers)
        attempt["n"] += 1
        if attempt["n"] == 1:
            async def first_chunks():
                yield payload[:4400]
                raise RuntimeError("transient TLS reset")
            return httpx.Response(200, content=first_chunks(),
                                  headers={"content-length": str(len(payload))})
        if attempt["n"] == 2:
            # Resumed with Range header -> 206 Partial Content.
            assert headers.get("Range") == "bytes=4400-"
            async def rest_chunks():
                yield payload[4400:]
            return httpx.Response(206, content=rest_chunks(), headers={
                "content-range": f"bytes 4400-{len(payload) - 1}/{len(payload)}"})
        # Attempt 3: server ignores Range (returns 200) -> client restarts cleanly.
        return httpx.Response(200, content=payload)

    app.state.pull_manager.http_transport = httpx.MockTransport(hub)

    with TestClient(app) as client:
        # 1) Interrupted pull leaves .partial at 4400 bytes.
        r1 = client.post("/models/pull", json={
            "hf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "hf_filename": "Qwen2.5-7B-Q4_K_M.gguf",
            "expected_sha256": expected_sha,
        })
        assert r1.status_code == 502
        partial = lm.partial_path(lib / "Qwen2.5-7B-Q4_K_M.gguf")
        assert partial.stat().st_size == 4400

        # 2) Retry resumes via Range (206) and verifies SHA-256.
        r2 = client.post("/models/pull", json={
            "hf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "hf_filename": "Qwen2.5-7B-Q4_K_M.gguf",
            "expected_sha256": expected_sha,
        })
        assert r2.status_code == 200, r2.text
        assert r2.json()["resumed_from_bytes"] == 4400
        assert r2.json()["sha256"] == expected_sha
        assert (lib / "Qwen2.5-7B-Q4_K_M.gguf").read_bytes() == payload

        # HF_TOKEN reached Authorization header, NEVER appears in /models/pulls or /audit.
        assert recorded_headers[0].get("Authorization") == f"Bearer {secret_token}"
        pulls_dump = json.dumps(client.get("/models/pulls").json())
        audit_dump = json.dumps(client.get("/audit").json())
        assert secret_token not in pulls_dump
        assert secret_token not in audit_dump

        # 3) SHA-256 mismatch discards .partial and leaves library clean.
        bad_sha = "0" * 64
        r3 = client.post("/models/pull", json={
            "hf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "hf_filename": "bad-hash.gguf",
            "expected_sha256": bad_sha,
        })
        assert r3.status_code == 502
        assert "SHA-256 mismatch" in r3.json()["detail"]
        assert not (lib / "bad-hash.gguf").exists()
        assert not lm.partial_path(lib / "bad-hash.gguf").exists()


def test_background_pull_cancel_and_delete_local_model_guard(tmp_path):
    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    lib = tmp_path / "models"
    lib.mkdir()
    app.state.model_library = lib
    (lib / "old-model.gguf").write_bytes(b"X" * 1024)

    gate = asyncio.Event()

    def slow_hub(request):
        async def chunks():
            yield b"PART" * 25
            await gate.wait()
            yield b"REST" * 25
        return httpx.Response(200, content=chunks(), headers={"content-length": "200"})

    app.state.pull_manager.http_transport = httpx.MockTransport(slow_hub)

    with TestClient(app) as client:
        # Delete an idle local model cleanly.
        del_ok = client.delete("/models/local/old-model.gguf")
        assert del_ok.status_code == 200
        assert del_ok.json() == {"deleted": "old-model.gguf", "freed_bytes": 1024}
        assert not (lib / "old-model.gguf").exists()

        # Deleting a non-existent model -> 404.
        assert client.delete("/models/local/nope.gguf").status_code == 404

        # Start a background pull -> 202.
        bg = client.post("/models/pull", json={
            "hf_repo": "org/repo",
            "hf_filename": "streaming.gguf",
            "background": True,
        })
        assert bg.status_code == 202, bg.text
        pull_id = bg.json()["pull"]["pull_id"]

        # While actively pulling, DELETE refuses with 409!
        busy_del = client.delete("/models/local/streaming.gguf")
        assert busy_del.status_code == 409
        assert "currently being pulled" in busy_del.json()["detail"]

        # Cancel background pull and discard partial.
        cancel = client.post(f"/models/pulls/{pull_id}/cancel", json={"discard_partial": True})
        assert cancel.status_code == 200
        assert cancel.json()["pull"]["status"] == "cancelled"
        assert not lm.partial_path(lib / "streaming.gguf").exists()


# ==============================================================================
# 3. BrainRegistry: pooled client, uncapped locals, api:<provider>/<model>, metadata
# ==============================================================================


@pytest.mark.asyncio
async def test_external_brain_client_reuses_one_pooled_httpx_client(monkeypatch):
    real_async_client = httpx.AsyncClient
    created = 0

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": "m"}]})
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    def factory(*args, **kwargs):
        nonlocal created
        created += 1
        kwargs.pop("transport", None)
        return real_async_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)

    brain = ExternalBrainClient("http://127.0.0.1:11434/v1")
    await brain.model_info(0)
    await brain.chat_completion(0, {"model": "m", "messages": []})
    await brain.chat_completion(0, {"model": "m", "messages": []})
    assert created == 1
    await brain.aclose()


def test_brain_registry_uncapped_locals_dynamic_api_override_and_truthful_metadata(
    tmp_path, monkeypatch
):
    app, _ = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    many_models = [f"qwen-{i:02d}" for i in range(12)]

    async def probe(url):
        return many_models if "11434" in url else None

    app.state.brains._http_get = probe
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")

    with TestClient(app) as client:
        _, iid = launch_connected(client)
        make_serving_task(client, iid)

        # Record one real measured speed in proxy_requests.
        client.app.state.orchestrator.db.record_proxy_request({
            "request_id": "req-1",
            "protocol": "openai_chat",
            "requested_model": "meta-llama/Llama-3.1-8B-Instruct",
            "resolved_model": "meta-llama/Llama-3.1-8B-Instruct",
            "instance_id": iid,
            "principal": "api",
            "status_code": 200,
            "tokens_per_sec": 84.5,
            "stream": 1,
            "created_at": "2026-12-14T00:00:00+00:00",
        })

        app.state.brains._local_cache = None
        brains = client.get("/brains").json()["brains"]

        # All 12 local Ollama models returned (no 8-model truncation cap).
        local_models = [b for b in brains if b["kind"] == "local"]
        assert len(local_models) == 12
        assert local_models[0]["location"] == "local_machine"
        assert local_models[0]["engine"] == "ollama"
        # Unknown metadata stays None (never fabricated).
        assert local_models[0]["supports_vision"] is None
        assert local_models[0]["hourly_cost_usd"] is None
        assert local_models[0]["observed_tok_per_sec"] is None

        # Instance brain carries truthful cloud metadata & measured tok/s.
        inst = next(b for b in brains if b["ref"] == f"instance:{iid}")
        assert inst["location"] == "cloud_gpu"
        assert inst["engine"] == "vllm"
        assert inst["hourly_cost_usd"] is not None and inst["hourly_cost_usd"] > 0
        assert inst["observed_tok_per_sec"] == 84.5
        assert inst["supports_reasoning"] is None   # never guessed from name

        # Dynamic API model selection: api:claude/<model_override>.
        reg: BrainRegistry = app.state.brains
        c_default, default_model, _ = reg.resolve("api:claude")
        c_override, override_model, _ = reg.resolve("api:claude/claude-opus-4-5")
        assert override_model == "claude-opus-4-5"
        assert override_model != default_model
        # Pooled client reused for same (base_url, api_key).
        assert c_default is c_override

        # Malformed trailing slash refused.
        with pytest.raises(ValueError):
            reg.resolve("api:claude/")

        # Paid Gateway alias accepts dynamic api:<provider>/<model>.
        alias_resp = client.put("/gateway/aliases", json={
            "aliases": {
                "opus": {"targets": ["api:claude/claude-opus-4-5"], "allow_paid": True},
            },
        })
        assert alias_resp.status_code == 200, alias_resp.text


# ==============================================================================
# 4. Hybrid local <-> cloud-GPU escalation (manual tool, auto verify, budget, HTTP/MCP)
# ==============================================================================


def test_tier_policy_validation_and_never_silent(tmp_path):
    from app.db import Database

    db = Database(str(tmp_path / "t.db"))
    # No policy -> never escalates.
    model, tier, reason, pol = peek_turn_tier(db, "hs_none", "local:ollama/qwen3")
    assert (model, tier, reason, pol) == ("local:ollama/qwen3", None, None, None)

    with pytest.raises(TierPolicyError):
        validate_tier_policy({"deep_model": ""}, fast_model="fast-8b")
    with pytest.raises(TierPolicyError):
        validate_tier_policy({"deep_model": "fast-8b"}, fast_model="fast-8b")
    with pytest.raises(TierPolicyError):
        validate_tier_policy({"deep_model": "deep-70b", "max_escalations": 0}, fast_model="fast-8b")
    db.close()


def _wait_settled(client: TestClient, sid: str, timeout: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        view = client.get(f"/harness/sessions/{sid}").json()
        if view["status"] in ("completed", "failed", "paused", "cancelled") and not view["running"]:
            return view
        time.sleep(0.02)
    raise AssertionError(f"session {sid} never settled")


def test_manual_escalate_turn_switches_one_turn_and_returns_to_fast(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([
        # Turn 0 (fast): model decides to escalate next turn.
        Reply(tool_calls=[call("escalate_turn", {"reason": "complex race condition"}, id="c1")]),
        # Turn 1 (deep): receives escalated turn, calls escalate_turn again (should hit cap 1/1!).
        Reply(tool_calls=[call("escalate_turn", {"reason": "want another deep turn"}, id="c2")]),
        # Turn 2 (back to fast!): finishes cleanly.
        Reply(content="fixed the race condition on fast model"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        # Session WITHOUT policy does NOT receive escalate_turn.
        plain = client.post("/harness/sessions", json={"model": "fast-8b"}).json()
        assert "escalate_turn" not in plain["tool_names"]

        # Session WITH policy receives escalate_turn and escalates cleanly.
        created = client.post("/harness/sessions", json={
            "model": "fast-8b",
            "message": "Debug the race condition.",
            "model_tier_policy": {
                "deep_model": "cloud-70b",
                "auto_escalate_after_failures": 0,
                "max_escalations": 1,
                "require_approval": False,
            },
        })
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        assert "escalate_turn" in created.json()["tool_names"]

        view = _wait_settled(client, sid)
        assert view["status"] == "completed"

        # Exact model routing sequence via Gateway.plan: fast -> deep -> fast!
        turn_plans = [
            c["requested"]
            for c in application.state.harness.gateway.plan_calls
            if c.get("affinity") is not None
        ]
        assert turn_plans == ["fast-8b", "cloud-70b", "fast-8b"]

        # Assistant turn metadata records fast -> deep -> fast truthfully.
        assistants = [t for t in view["turns"] if t["role"] == "assistant"]
        assert [t["meta"].get("tier") for t in assistants] == ["fast", "deep", "fast"]
        assert assistants[1]["meta"]["escalated_model"] == "cloud-70b"
        assert "race condition" in assistants[1]["meta"]["escalation_reason"]

        # Second escalate_turn hit max_escalations=1 and returned an actionable error.
        tool_turns = [t for t in view["turns"] if t["role"] == "tool"]
        assert tool_turns[0]["meta"]["ok"] is True
        assert tool_turns[1]["meta"]["ok"] is False
        assert "budget exhausted" in tool_turns[1]["content"]

        # Durable events include tier_escalated and audit log has harness_tier_escalate.
        ev_resp = client.get(f"/harness/sessions/{sid}/events",
                             params={"stream": "false", "wait_seconds": "0"})
        kinds = [e["kind"] for e in ev_resp.json()["events"]]
        assert "tier_escalated" in kinds
        assert any(e["action"] == "harness_tier_escalate"
                   for e in client.get("/audit").json()["entries"])


def test_auto_escalate_after_consecutive_verify_workspace_failures(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    proj = tmp_path / "work" / "repo"
    proj.mkdir(parents=True)

    model = ScriptedModel([
        # No command: it never starts, so it is no failed check (Phase 185).
        Reply(tool_calls=[call("verify_workspace", {})]),
        # Turn 0 (fast): first verify_workspace fails (exit 1).
        Reply(tool_calls=[call("verify_workspace", {"command": "false"}, id="v1")]),
        # Turn 1 (fast): second consecutive verify_workspace fails -> arms auto-escalation!
        Reply(tool_calls=[call("verify_workspace", {"command": "false"}, id="v2")]),
        # Turn 2 (deep!): auto-escalated to cloud-70b, runs passing verify.
        Reply(tool_calls=[call("verify_workspace", {"command": "true"}, id="v3")]),
        # Turn 3 (fast!): back to fast-8b to wrap up.
        Reply(content="tests pass now"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        created = client.post("/harness/sessions", json={
            "model": "fast-8b",
            "workspace_kind": "local",
            "workspace_root": str(proj),
            "message": "Fix the failing check.",
            "model_tier_policy": {
                "deep_model": "cloud-70b",
                "auto_escalate_after_failures": 2,
                "max_escalations": 3,
                "require_approval": False,
            },
        })
        assert created.status_code == 201, created.text
        sid = created.json()["id"]

        view = _wait_settled(client, sid)
        assert view["status"] == "completed"
        turn_plans = [
            c["requested"]
            for c in application.state.harness.gateway.plan_calls
            if c.get("affinity") is not None
        ]
        assert turn_plans == ["fast-8b", "fast-8b", "fast-8b", "cloud-70b", "fast-8b"]

        pol = client.get(f"/harness/sessions/{sid}/tier-policy").json()["policy"]
        assert pol["escalations_used"] == 1
        assert pol["consecutive_failures"] == 0
        assert pol["next_turn_escalated"] is False


def test_escalate_turn_with_require_approval_gates_on_gpu_spend(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([
        Reply(tool_calls=[call("escalate_turn", {"reason": "need H100 brain"}, id="a1")]),
        Reply(content="solved after approval"),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        created = client.post("/harness/sessions", json={
            "model": "fast-8b",
            "message": "Solve this hard bug.",
            "model_tier_policy": {
                "deep_model": "cloud-70b",
                "auto_escalate_after_failures": 2,
                "max_escalations": 2,
                "require_approval": True,
            },
        })
        assert created.status_code == 201, created.text
        sid = created.json()["id"]

        # Wait for the gpu_spend approval card to appear.
        deadline = time.monotonic() + 10.0
        card = None
        while time.monotonic() < deadline:
            cards = client.get("/approvals/pending").json()["approvals"]
            match = [c for c in cards if c.get("run_id") == f"harness:{sid}"]
            if match:
                card = match[0]
                break
            time.sleep(0.02)
        assert card is not None
        assert card["action"] == "gpu_spend"

        # Approve -> next turn runs on cloud-70b.
        dec = client.post(f"/approvals/{card['id']}", json={"approve": True})
        assert dec.status_code == 200, dec.text

        view = _wait_settled(client, sid)
        assert view["status"] == "completed"
        turn_plans = [
            c["requested"]
            for c in application.state.harness.gateway.plan_calls
            if c.get("affinity") is not None
        ]
        assert turn_plans == ["fast-8b", "cloud-70b"]


def test_tier_policy_routes_rbac_and_phase_121_mcp_tools(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([Reply(content="done")])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}

    with TestClient(application, headers=headers) as client:
        op = client.post("/principals", json={"name": "alice", "role": "operator"}).json()["token"]
        other = client.post("/principals", json={"name": "bob", "role": "operator"}).json()["token"]
        viewer = client.post("/principals", json={"name": "carol", "role": "viewer"}).json()["token"]

        sid = client.post(
            "/harness/sessions", json={"model": "fast-8b"},
            headers={"Authorization": f"Bearer {op}"},
        ).json()["id"]

        # Viewer reads GET, refused PUT (403).
        assert client.get(
            f"/harness/sessions/{sid}/tier-policy",
            headers={"Authorization": f"Bearer {viewer}"},
        ).status_code == 200
        assert client.put(
            f"/harness/sessions/{sid}/tier-policy",
            json={"deep_model": "cloud-70b"},
            headers={"Authorization": f"Bearer {viewer}"},
        ).status_code == 403

        # Other operator refused PUT (403).
        assert client.put(
            f"/harness/sessions/{sid}/tier-policy",
            json={"deep_model": "cloud-70b"},
            headers={"Authorization": f"Bearer {other}"},
        ).status_code == 403

        # Owner operator configures, arms, and clears policy.
        put_ok = client.put(
            f"/harness/sessions/{sid}/tier-policy",
            json={
                "deep_model": "cloud-70b",
                "max_escalations": 4,
                "escalate_next_turn": True,
                "reason": "manual boost",
            },
            headers={"Authorization": f"Bearer {op}"},
        )
        assert put_ok.status_code == 200, put_ok.text
        assert put_ok.json()["policy"]["next_turn_escalated"] is True

        cleared = client.put(
            f"/harness/sessions/{sid}/tier-policy",
            json={"clear": True},
            headers={"Authorization": f"Bearer {op}"},
        )
        assert cleared.status_code == 200
        assert cleared.json()["policy"] is None

        # Wire MCP server over ASGI transport and verify all 6 Phase 121 tools!
        transport = httpx.ASGITransport(app=application)
        mcp_http = httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": f"Bearer {OWNER}"},
        )
        monkeypatch.setattr(mcp_server, "_http", lambda: mcp_http)

        async def _exercise_mcp():
            try:
                lr = await mcp_server.list_local_runners(note="check engines")
                assert "engines" in lr and "runners" in lr
                pulls = await mcp_server.list_model_pulls(note="check pulls")
                assert "pulls" in pulls
                tp = await mcp_server.set_harness_tier_policy(
                    sid, deep_model="cloud-70b", max_escalations=3, note="enable tier"
                )
                assert tp["policy"]["deep_model"] == "cloud-70b"
            finally:
                await mcp_http.aclose()

        asyncio.run(_exercise_mcp())


def test_managed_runner_auto_exposed_on_v1_models_and_per_slot_ctx(
    tmp_path, monkeypatch
):
    """Field hardening: managed local runners started via /local-runners/start
    appear on /v1/models immediately even when include_local_engines=false, and
    llama-server context_length truthfully reflects ctx_size // parallel."""
    from types import SimpleNamespace
    from app.config import Settings
    from app.harness.runtime import HarnessRuntime
    from app.main import create_app

    isolate_home(monkeypatch, tmp_path)
    application = create_app(
        settings=Settings(db_path=str(tmp_path / "m.db"), api_token=OWNER),
        mock=True,
    )
    headers = {"Authorization": f"Bearer {OWNER}"}
    mgr = application.state.local_runners
    mgr._which = lambda name: f"/opt/homebrew/bin/{name}" if name == "llama-server" else None

    async def _fake_spawn(argv):
        return FakeProc(argv)

    mgr._spawn = _fake_spawn
    monkeypatch.setattr(
        application.state.brains,
        "_http_get",
        lambda url: asyncio.sleep(0, result=["Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M"]),
    )

    with TestClient(application, headers=headers) as client:
        # include_local_engines is false by default.
        assert client.get("/gateway/aliases").json()["include_local_engines"] is False

        started = client.post(
            "/local-runners/start",
            json={
                "engine": "llamacpp",
                "model": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M",
                "ctx_size": 16384,
                "parallel": 2,
            },
        )
        assert started.status_code == 201, started.text
        runner = started.json()["runner"]
        assert runner["context_length"] == 8192  # 16384 // 2 per slot

        # Managed local runner appears on /v1/models without flipping Settings.
        v1_ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
        assert runner["brain_ref"] in v1_ids

        # _server_window extracts llama-server's meta.n_ctx cleanly.
        class _FakeLlamaClient:
            async def model_info(self, port):
                return {
                    "data": [{
                        "id": "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M",
                        "meta": {"n_ctx": 8192, "n_ctx_train": 32768},
                    }]
                }

        attempt = SimpleNamespace(
            client=_FakeLlamaClient(),
            port=runner["port"],
            upstream_model="Qwen/Qwen2.5-Coder-3B-Instruct-GGUF:Q4_K_M",
        )
        assert asyncio.run(HarnessRuntime._server_window(attempt)) == 8192


def test_harness_strips_leading_echoed_harness_status(tmp_path, monkeypatch):
    """Field hardening: small local models occasionally echo <harness_status>
    verbatim at the start of their reply; strip it cleanly before storing."""
    isolate_home(monkeypatch, tmp_path)
    model = ScriptedModel([
        Reply(
            content="<harness_status>\nStep 1 of at most 100.\n</harness_status>\n51 is the answer."
        ),
    ])
    application = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}
    with TestClient(application, headers=headers) as client:
        created = client.post(
            "/harness/sessions",
            json={"model": "fast-8b", "message": "What is 17*3?"},
        )
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        view = _wait_settled(client, sid)
        assert view["status"] == "completed"
        assistant_turns = [t for t in view["turns"] if t["role"] == "assistant"]
        assert assistant_turns[-1]["content"] == "51 is the answer."
