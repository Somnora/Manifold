import asyncio
import httpx
import json
import logging
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger("manifold.subagent_engine")


class NoHealthyEndpoint(Exception):
    """No registered endpoint for the requested model is answering."""


class SubagentDispatchError(Exception):
    """A registered endpoint was reached but failed: a bad status, an invalid
    body, a transport error, or the managed SSH forward could not be set up."""


@dataclass
class SubagentEndpoint:
    """One place a subagent model can be reached, in one of two shapes.

    instance-served (the shape the dispatcher registers): `connection` is the
    instance's ManagedConnection and `remote_port` is the loopback port the
    served model listens on ON THE INSTANCE. Every call rides the managed SSH
    forward (via RealModelClient) - nothing dials the instance directly, per
    the project hard rule that only sshd listens off-loopback on a GPU box.

    local: `url` is a base URL for a brain on the BACKEND host itself
    (Ollama / LM Studio), which is correctly reached over plain loopback.

    `key` is the stable identity used for dedup and deregistration.
    `engine` is the runtime-LoRA dialect the server speaks ("vllm" or
    "sglang") when the registrant knows it; None means "find out by asking".
    `client_for` makes the client for `connection`, as the orchestrator does
    for everything else (mock mode has a made-up model there); None means
    RealModelClient.
    """
    key: str
    connection: Any = None
    remote_port: Optional[int] = None
    url: Optional[str] = None
    engine: Optional[str] = None
    client_for: Any = None

    @property
    def is_local(self) -> bool:
        return self.connection is None

    def describe(self) -> str:
        """A log/UI-safe label. Never exposes the raw connection object."""
        if self.is_local:
            return self.url or "(local)"
        return f"ssh-forward -> 127.0.0.1:{self.remote_port}"


class LocalSubagentEngine:
    """Model registry, health monitoring, and dispatch for local and
    instance-served subagents."""

    def __init__(self):
        # Registry of model name -> list of endpoints serving it.
        self.endpoints: Dict[str, List[SubagentEndpoint]] = {}
        self.queue: asyncio.Queue = asyncio.Queue()
        self._inflight: int = 0
        self.adapters: Dict[str, str] = {}          # model -> lora_name
        self.adapter_paths: Dict[str, str] = {}     # lora_name -> path
        # (endpoint key, lora_name) pairs known to be loaded on that server.
        self.loaded_adapters = set()

    @property
    def inflight_count(self) -> int:
        return self._inflight

    def loaded_adapters_by_endpoint(self) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        for ep_key, name in sorted(self.loaded_adapters):
            grouped.setdefault(ep_key, []).append(name)
        return grouped

    # -- registry ------------------------------------------------------------

    def register_endpoint(self, model: str, connection: Any = None,
                          remote_port: Optional[int] = None,
                          url: Optional[str] = None,
                          key: Optional[str] = None,
                          engine: Optional[str] = None,
                          client_for: Any = None) -> None:
        """Advertise a model endpoint. Pass a ManagedConnection + remote_port
        for an instance-served model (reached over the SSH forward), or a url
        for a local brain. `key` is the stable identity used to deregister
        later (the dispatcher uses "<instance_id>:<port>")."""
        if key is None:
            key = url if url is not None else f"conn:{id(connection)}:{remote_port}"
        endpoints = self.endpoints.setdefault(model, [])
        if any(e.key == key for e in endpoints):
            return
        endpoints.append(SubagentEndpoint(
            key=key, connection=connection, remote_port=remote_port, url=url,
            engine=engine, client_for=client_for))
        logger.info(f"Registered subagent endpoint {model} ({key})")

    def deregister_endpoint(self, model: str, key: str) -> None:
        """Drop one endpoint by its stable key (its server task finished or its
        instance was torn down). The model key disappears with its last
        endpoint, so /subagents/models stops advertising a dead model."""
        endpoints = self.endpoints.get(model)
        if not endpoints:
            return
        remaining = [e for e in endpoints if e.key != key]
        if len(remaining) == len(endpoints):
            return
        # What was loaded on that server says nothing about the next one
        # to answer on the same key.
        self.loaded_adapters = {pair for pair in self.loaded_adapters
                                if pair[0] != key}
        if remaining:
            self.endpoints[model] = remaining
        else:
            self.endpoints.pop(model, None)
        logger.info(f"Deregistered subagent endpoint {model} ({key})")

    def sync_instance_endpoints(self, desired: Dict[str, tuple],
                                client_for: Any = None) -> None:
        """Reconcile every INSTANCE-served endpoint with `desired`:
        {key: (model, connection, remote_port)}.

        Adds what is missing, drops what is no longer served, and replaces
        an entry whose connection object or model changed (a reconnect
        hands the instance a new ManagedConnection; a re-registered port
        may serve a different model). Local (url) endpoints are never
        touched - they are not the dispatcher's to manage.
        """
        current: Dict[str, tuple] = {}
        for model, endpoints in self.endpoints.items():
            for e in endpoints:
                if not e.is_local:
                    current[e.key] = (model, e.connection, e.remote_port)
        for key, (model, conn, port) in current.items():
            want = desired.get(key)
            if want is None or want[0] != model or want[1] is not conn \
                    or want[2] != port:
                self.deregister_endpoint(model, key)
        for key, (model, conn, port) in desired.items():
            have = current.get(key)
            if have is not None and have[0] == model and have[1] is conn \
                    and have[2] == port:
                continue
            self.register_endpoint(model, connection=conn, remote_port=port,
                                   key=key, client_for=client_for)

    def _client(self, endpoint: SubagentEndpoint):
        """The only way to a model on an instance: RealModelClient rides the
        managed connection's pooled tunnel to its loopback port, as the chat
        panel and the /v1 gateway do."""
        from .model_client import RealModelClient
        return (endpoint.client_for or RealModelClient)(endpoint.connection)

    # -- health --------------------------------------------------------------

    async def _check_endpoint(self, endpoint: SubagentEndpoint) -> bool:
        """Is this endpoint answering GET /v1/models right now? Instance-served
        endpoints probe over the managed SSH forward (RealModelClient); local
        ones over plain loopback. Any failure reads as unhealthy."""
        try:
            if endpoint.is_local:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    resp = await client.get(
                        f"{endpoint.url.rstrip('/')}/v1/models")
                    return resp.status_code == 200
            await self._client(endpoint).model_info(
                endpoint.remote_port)
            return True
        except Exception:
            return False

    async def get_healthy_endpoint(
        self, model: str
    ) -> Optional[SubagentEndpoint]:
        for endpoint in self.endpoints.get(model, []):
            if await self._check_endpoint(endpoint):
                return endpoint
        return None

    async def status(self) -> Dict[str, Any]:
        """Health snapshot for the /subagents/* routes: per-model healthy
        endpoint descriptions and a total healthy count. Uses describe() only,
        so the raw connection objects never leak into a response."""
        models: List[dict] = []
        healthy_total = 0
        for model, endpoints in self.endpoints.items():
            healthy = []
            for endpoint in endpoints:
                if await self._check_endpoint(endpoint):
                    healthy.append(endpoint.describe())
                    healthy_total += 1
            models.append({"model": model, "active_endpoints": healthy})
        return {"models": models, "healthy": healthy_total}

    # -- adapters ------------------------------------------------------------

    async def _served_ids(self, endpoint: SubagentEndpoint) -> List[str]:
        """Every model id the endpoint's server answers to right now. As a
        side effect, an endpoint registered without an engine learns it
        from the server's own listing (vLLM and SGLang both sign theirs),
        because the two name adapters differently in a request."""
        from .model_client import engine_hint
        if endpoint.is_local:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(
                    f"{endpoint.url.rstrip('/')}/v1/models")
                resp.raise_for_status()
                body = resp.json()
        else:
            body = await self._client(endpoint).model_info(
                endpoint.remote_port)
        if endpoint.engine is None:
            endpoint.engine = engine_hint(body)
        data = body.get("data") if isinstance(body, dict) else None
        return [m["id"] for m in data or []
                if isinstance(m, dict) and isinstance(m.get("id"), str)]

    async def _load_adapter(self, endpoint: SubagentEndpoint, engine: str,
                            name: str, path: str) -> None:
        """One load attempt in one engine's dialect. Raises on refusal."""
        if not endpoint.is_local:
            await self._client(endpoint).load_lora_adapter(
                endpoint.remote_port, name, path, engine=engine)
            return
        from .loras import path_for_this_load
        from .model_client import ModelClientError, SGLANG_ADMIN_KEY
        base = endpoint.url.rstrip("/")
        body = {"lora_name": name, "lora_path": path}
        async with httpx.AsyncClient(timeout=180.0) as client:
            if engine == "sglang":
                resp = await client.post(
                    f"{base}/load_lora_adapter", json=body,
                    headers={"Authorization": f"Bearer {SGLANG_ADMIN_KEY}"})
            else:
                body["lora_path"] = path_for_this_load(
                    path, time.time_ns() // 1_000_000)
                resp = await client.post(f"{base}/v1/load_lora_adapter",
                                         json=body)
        if resp.status_code >= 400:
            raise ModelClientError(
                f"model returned {resp.status_code}: {resp.text[:300]}",
                status=resp.status_code, body=resp.text)

    async def ensure_adapter_loaded(self, endpoint: SubagentEndpoint,
                                    lora_name: str,
                                    lora_path: Optional[str] = None) -> bool:
        """Make sure `lora_name` is loaded on the endpoint's server; True
        when it is (already, or after loading it here).

        Works the same over a managed SSH forward (instance-served) and
        plain loopback (a local server). The server's own model list is
        asked first: an adapter started with the server, or loaded through
        POST /instances/{id}/loras/load, is already there. Loading needs a
        real path. The name is never passed off as one, and the path must
        be inside the adapter jail (loras.confine_lora_path). vLLM's
        endpoint is tried first, then SGLang's, unless the endpoint says
        which engine it is.

        False is not an error here: the request goes on with the adapter's
        name, and the model server's own "no such model" is the truthful
        answer when the adapter really is missing.
        """
        from .loras import LoraError, confine_lora_path, validate_lora_name
        from .model_client import ModelClientError
        cache_key = (endpoint.key, lora_name)
        if cache_key in self.loaded_adapters:
            return True
        try:
            validate_lora_name(lora_name)
        except LoraError as exc:
            logger.warning(f"Not loading adapter {lora_name!r}: {exc}")
            return False
        try:
            if lora_name in await self._served_ids(endpoint):
                self.loaded_adapters.add(cache_key)
                return True
        except Exception as exc:
            logger.warning(f"Could not list models on {endpoint.describe()} "
                           f"before loading {lora_name}: {exc}")
        path = lora_path or self.adapter_paths.get(lora_name)
        if not path:
            logger.warning(
                f"Adapter {lora_name} is not loaded on {endpoint.describe()} "
                f"and no path is known for it; not loading")
            return False
        try:
            path = confine_lora_path(path)
        except LoraError as exc:
            logger.warning(f"Not loading adapter {lora_name}: {exc}")
            return False
        engines = [endpoint.engine] if endpoint.engine else ["vllm", "sglang"]
        for engine_name in engines:
            try:
                await self._load_adapter(endpoint, engine_name, lora_name, path)
            except ModelClientError as exc:
                if exc.status in (404, 405) and engine_name != engines[-1]:
                    continue        # not this engine's endpoint: try the next
                logger.warning(f"Loading adapter {lora_name} on "
                               f"{endpoint.describe()} failed: {exc}")
                return False
            except Exception as exc:
                logger.warning(f"Loading adapter {lora_name} on "
                               f"{endpoint.describe()} failed: {exc}")
                return False
            self.loaded_adapters.add(cache_key)
            if endpoint.engine is None:
                endpoint.engine = engine_name    # the dialect that answered
            logger.info(f"Loaded adapter {lora_name} on "
                        f"{endpoint.describe()} ({engine_name})")
            return True
        return False

    def set_lora_adapter(self, model: str, adapter_name: str,
                         adapter_path: Optional[str] = None):
        """Multi-LoRA adapter selection: requests for `model` go to
        `adapter_name`. adapter_path (inside /data/outputs/ or
        /data/models/ on the serving box) lets the engine load it on
        demand; without one the adapter must already be loaded."""
        from .loras import confine_lora_path, validate_lora_name
        if not adapter_name or not isinstance(adapter_name, str):
            raise ValueError("Invalid LoRA adapter parameter.")
        validate_lora_name(adapter_name)
        if adapter_path is not None:
            self.adapter_paths[adapter_name] = confine_lora_path(adapter_path)
        self.adapters[model] = adapter_name

    # -- request formatting --------------------------------------------------

    def format_tool_call(self, prompt: str, role: str = "coding",
                         tools: List[Dict[str, Any]] = None) -> dict:
        """Structured JSON output & tool calling formatting for local vLLM/SGLang endpoints"""
        if role not in ["coding", "reasoning", "orchestration"]:
            raise ValueError(f"Invalid role: {role}")

        system_prompt = f"You are a specialized {role} subagent."
        payload = {
            "model": "local",
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "response_format": {"type": "json_object"}
        }
        if tools:
            payload["tools"] = tools
        return payload

    # -- dispatch ------------------------------------------------------------

    def _effective_payload(self, model: str, payload: dict,
                           lora_name: Optional[str],
                           engine: Optional[str] = None
                           ) -> tuple[dict, Optional[str]]:
        """Copy the payload with the real served-model name (or LoRA adapter)
        in its `model` field, and report which adapter (if any) is in play.
        format_tool_call leaves a placeholder "local" there. The adapter is
        named the way the endpoint's engine expects (loras.upstream_model_name)."""
        from .loras import upstream_model_name
        adapter = lora_name or self.adapters.get(model)
        if not adapter:
            return {**payload, "model": model}, None
        return {**payload,
                "model": upstream_model_name(engine, model, adapter)}, adapter

    async def dispatch(self, model: str, payload: dict,
                       lora_name: Optional[str] = None) -> dict:
        token = object()
        self.queue.put_nowait(token)
        try:
            endpoint = await self.get_healthy_endpoint(model)
            if endpoint is None:
                raise NoHealthyEndpoint(f"No healthy endpoint for {model}")
            adapter = lora_name or self.adapters.get(model)
            if adapter:
                # First, so the endpoint's engine is known before the adapter
                # is named in the request (SGLang wants "<base>:<adapter>").
                await self.ensure_adapter_loaded(endpoint, adapter)
            body, adapter = self._effective_payload(model, payload, lora_name,
                                                    endpoint.engine)
        finally:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except asyncio.QueueEmpty:
                pass
        self._inflight += 1
        try:
            if endpoint.is_local:
                return await self._dispatch_local(endpoint, body)
            return await self._dispatch_over_connection(endpoint, body)
        finally:
            self._inflight = max(0, self._inflight - 1)

    async def _dispatch_local(self, endpoint: SubagentEndpoint,
                              body: dict) -> dict:
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{endpoint.url.rstrip('/')}/v1/chat/completions", json=body)
                if resp.status_code >= 400:
                    raise SubagentDispatchError(
                        f"Subagent request failed with {resp.status_code}: {resp.text}")
                try:
                    return resp.json()
                except json.JSONDecodeError:
                    raise SubagentDispatchError(
                        "Invalid JSON schema returned by endpoint.")
        except httpx.TimeoutException:
            # httpx raises its own TimeoutException, not asyncio.TimeoutError.
            raise SubagentDispatchError(
                f"Subagent request to {endpoint.url} timed out.")

    async def _dispatch_over_connection(self, endpoint: SubagentEndpoint,
                                        body: dict) -> dict:
        from .model_client import ModelClientError
        try:
            return await self._client(endpoint).chat_completion(
                endpoint.remote_port, body)
        except ModelClientError as exc:
            raise SubagentDispatchError(str(exc)) from exc

    async def dispatch_stream(self, model: str, payload: dict,
                              lora_name: Optional[str] = None) -> AsyncIterator[str]:
        token = object()
        self.queue.put_nowait(token)
        try:
            endpoint = await self.get_healthy_endpoint(model)
            if endpoint is None:
                raise NoHealthyEndpoint(f"No healthy endpoint for {model}")
            adapter = lora_name or self.adapters.get(model)
            if adapter:
                # First, so the endpoint's engine is known before the adapter
                # is named in the request (SGLang wants "<base>:<adapter>").
                await self.ensure_adapter_loaded(endpoint, adapter)
            body, adapter = self._effective_payload(model, payload, lora_name,
                                                    endpoint.engine)
        finally:
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except asyncio.QueueEmpty:
                pass
        self._inflight += 1
        try:
            if endpoint.is_local:
                async for event in self._stream_local(endpoint, body):
                    yield event
                return
            from .model_client import ModelClientError
            try:
                async for line in self._client(endpoint).chat_stream(
                        endpoint.remote_port, body):
                    yield line
            except ModelClientError as exc:
                raise SubagentDispatchError(str(exc)) from exc
        finally:
            self._inflight = max(0, self._inflight - 1)

    async def _stream_local(self, endpoint: SubagentEndpoint,
                            body: dict) -> AsyncIterator[str]:
        from .model_client import sse_events, sse_lines
        async with httpx.AsyncClient(timeout=30.0) as client:
            async with client.stream(
                "POST", f"{endpoint.url.rstrip('/')}/v1/chat/completions",
                json=body,
            ) as resp:
                if resp.status_code >= 400:
                    raw = (await resp.aread()).decode(errors="replace")
                    raise SubagentDispatchError(
                        f"Subagent stream failed with {resp.status_code}: {raw}")
                # Whole SSE events, each ending in a blank line: the same
                # contract as ModelClient.chat_stream.
                async for event in sse_events(sse_lines(resp)):
                    yield event


# Global instance for shared use
engine = LocalSubagentEngine()
