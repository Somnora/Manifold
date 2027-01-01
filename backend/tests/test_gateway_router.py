"""The /v1 gateway router (Phase 116): model resolution (LoRA names kept,
lenient only on a single-model fleet), aliases with explicit-only paid
fallback, prefix-affinity replica choice with spillover, failover, and
truthful telemetry rows."""

import asyncio
from types import SimpleNamespace

import pytest

from app.gateway_balance import ReplicaLoad, affinity_key, home_replica
from app.gateway_middleware import Usage, estimate_tokens
from app.gateway_router import (
    AliasConfigError,
    Endpoint,
    Gateway,
    GatewayTunables,
    RouteError,
    default_gateway_config,
    distinct_served_names,
    resolve,
    route_error_from_upstream,
    tokens_per_second,
    validate_gateway_config,
)
from app.model_client import MockModelClient, ModelClientError

BASE = "Qwen/Qwen3-8B"


def ep(instance="i-a", port=8000, model_id=BASE, *, served="auto",
       template="vllm-serve", ready=True, registered=False):
    if served == "auto":
        served = ((model_id, None),)
    return Endpoint(instance_id=instance, port=port, task_id=f"t-{instance}",
                    model_id=model_id, template=template, ready=ready,
                    registered=registered, served=served,
                    error=None if ready else "connection refused")


NO_ALIASES = default_gateway_config()


def one(requested, endpoints, config=NO_ALIASES, **kw):
    plans = resolve(requested, endpoints, config, **kw)
    assert len(plans) == 1
    return plans[0]


# -- resolution: rules 1 and 2 ---------------------------------------------------


def test_exact_served_id_keeps_the_requested_name():
    r = one(BASE, [ep()])
    assert (r.kind, r.how) == ("instance", "served_id")
    assert [t.upstream_model for t in r.targets] == [BASE]


def test_a_lora_adapter_is_never_rewritten_to_the_base_model():
    served = ((BASE, None), ("coder", BASE), ("sql", BASE))
    r = one("coder", [ep(served=served)])
    assert r.how == "served_id"
    assert r.targets[0].upstream_model == "coder"          # NOT the base
    assert r.targets[0].adapter == "coder"
    # The base model is still reachable by its own name.
    assert one(BASE, [ep(served=served)]).targets[0].upstream_model == BASE


def test_sglang_adapter_is_named_base_colon_adapter():
    served = ((BASE, None), ("coder", BASE))
    r = one("coder", [ep(served=served, template="sglang-serve")])
    assert r.targets[0].upstream_model == f"{BASE}:coder"
    assert r.targets[0].adapter == "coder"


def test_adapter_on_only_some_replicas_routes_only_to_those():
    with_adapter = ep("i-a", served=((BASE, None), ("coder", BASE)))
    without = ep("i-b")
    r = one("coder", [with_adapter, without])
    assert [t.endpoint.instance_id for t in r.targets] == ["i-a"]
    both = one(BASE, [with_adapter, without])
    assert [t.endpoint.instance_id for t in both.targets] == ["i-a", "i-b"]


def test_registry_model_id_routes_to_the_name_the_server_answers_to():
    # vllm-serve started with --served-model-name qwen: the registry says
    # the HF id, the server answers to "qwen".
    aliased = ep(served=(("qwen", None),))
    by_registry = one(BASE, [aliased])
    assert by_registry.how == "model_id"
    assert by_registry.targets[0].upstream_model == "qwen"
    by_served = one("qwen", [aliased])
    assert by_served.how == "served_id"
    assert by_served.targets[0].upstream_model == "qwen"


def test_a_loading_server_is_routable_by_its_registered_id():
    loading = ep(served=None, ready=False)
    r = one(BASE, [loading])
    assert r.targets[0].upstream_model == BASE and r.how == "model_id"


def test_pin_by_instance_id_and_by_instance_port():
    a8000 = ep("i-a", 8000, served=(("qwen", None),))
    a8001 = ep("i-a", 8001, "other/model")
    b = ep("i-b")
    r = one("i-a", [a8000, a8001, b])
    assert r.how == "instance_id"
    assert (r.targets[0].endpoint.port, r.targets[0].upstream_model) == (
        8000, "qwen")
    r = one("i-a:8001", [a8000, a8001, b])
    assert r.targets[0].endpoint.port == 8001
    assert r.targets[0].upstream_model == "other/model"


# -- resolution: the lenient fallback ------------------------------------------------


def test_single_model_fleet_answers_to_any_name():
    r = one("claude-sonnet-4-5", [ep()])
    assert r.how == "only_model" and r.targets[0].upstream_model == BASE
    # Replicas of one model are still one model.
    r = one("gpt-4o", [ep("i-a"), ep("i-b")])
    assert [t.endpoint.instance_id for t in r.targets] == ["i-a", "i-b"]
    assert one("", [ep()]).how == "only_model"


def test_unknown_name_on_a_multi_model_fleet_is_404_not_a_guess():
    fleet = [ep("i-a"), ep("i-b", model_id="meta/llama-3-8b")]
    with pytest.raises(RouteError) as exc:
        resolve("claude-sonnet-4-5", fleet, NO_ALIASES)
    assert (exc.value.status, exc.value.code) == (404, "model_not_found")
    assert BASE in exc.value.message and "meta/llama-3-8b" in exc.value.message


def test_one_server_with_an_adapter_is_a_multi_model_fleet():
    served = ((BASE, None), ("coder", BASE))
    assert distinct_served_names([ep(served=served)]) == {BASE, "coder"}
    with pytest.raises(RouteError) as exc:
        resolve("some-other-model", [ep(served=served)], NO_ALIASES)
    assert exc.value.status == 404


def test_nothing_served_is_503():
    with pytest.raises(RouteError) as exc:
        resolve("anything", [], NO_ALIASES)
    assert (exc.value.status, exc.value.code) == (503, "no_model_served")


# -- aliases ---------------------------------------------------------------------------


def config(**aliases):
    return validate_gateway_config({"aliases": aliases},
                                   api_names=("claude", "openai"))


def test_alias_resolves_to_its_first_usable_target_then_fallbacks():
    cfg = config(**{"manifold/coder": {
        "targets": ["coder", BASE, "local:ollama/qwen3:8b"]}})
    served = ((BASE, None), ("coder", BASE))
    plans = resolve("manifold/coder", [ep(served=served)], cfg,
                    local_refs=["local:ollama/qwen3:8b"])
    assert [(p.kind, p.alias) for p in plans] == [
        ("instance", "manifold/coder")] * 2 + [("local", "manifold/coder")]
    assert plans[0].targets[0].upstream_model == "coder"
    assert plans[1].targets[0].upstream_model == BASE
    assert plans[2].brain_ref == "local:ollama/qwen3:8b"
    # The adapter is gone and Ollama is down: the base model answers.
    plans = resolve("manifold/coder", [ep()], cfg)
    assert [p.targets[0].upstream_model for p in plans] == [BASE]


def test_a_served_name_wins_over_an_alias_of_the_same_name():
    cfg = config(**{BASE: {"targets": ["local:ollama/x"]}})
    r = one(BASE, [ep()], cfg, local_refs=["local:ollama/x"])
    assert r.how == "served_id" and r.kind == "instance"


def test_alias_beats_the_lenient_fallback():
    cfg = config(**{"claude-sonnet-4-5": {"targets": ["local:ollama/q"]}})
    r = one("claude-sonnet-4-5", [ep()], cfg, local_refs=["local:ollama/q"])
    assert r.kind == "local"


def test_alias_with_no_usable_target_is_503_and_says_why():
    cfg = config(**{"manifold/coder": {
        "targets": ["coder", "local:ollama/qwen3:8b"]}})
    with pytest.raises(RouteError) as exc:
        resolve("manifold/coder", [ep()], cfg)
    assert (exc.value.status, exc.value.code) == (503, "alias_unavailable")
    assert "coder (not being served)" in exc.value.message
    assert "(not answering)" in exc.value.message


def test_paid_api_is_only_ever_reached_through_an_opted_in_alias():
    # Direct request: refused, whatever is configured.
    with pytest.raises(RouteError) as exc:
        resolve("api:claude", [ep()], NO_ALIASES, api_refs=["api:claude"])
    assert (exc.value.status, exc.value.code) == (403, "paid_api_not_allowed")
    # An alias cannot even be SAVED with an api target unless it opts in.
    with pytest.raises(AliasConfigError, match="allow_paid"):
        config(**{"best": {"targets": [BASE, "api:claude"]}})
    with pytest.raises(AliasConfigError, match="no frontier API named"):
        config(**{"best": {"targets": ["api:nope"], "allow_paid": True}})
    opted = config(**{"best": {"targets": [BASE, "api:claude"],
                               "allow_paid": True}})
    plans = resolve("best", [ep()], opted, api_refs=["api:claude"])
    assert [p.kind for p in plans] == ["instance", "api"]
    # No key configured: the paid target is skipped, not attempted.
    plans = resolve("best", [ep()], opted, api_refs=[])
    assert [p.kind for p in plans] == ["instance"]
    # A stored config that lost its opt-in (hand-edited) still never pays.
    tampered = {"aliases": {"best": {"targets": ["api:claude"],
                                     "allow_paid": False}}}
    with pytest.raises(RouteError) as exc:
        resolve("best", [], tampered, api_refs=["api:claude"])
    assert "does not set allow_paid" in exc.value.message
    # And an unknown name never falls back to an API on its own.
    with pytest.raises(RouteError) as exc:
        resolve("gpt-4o", [ep("i-a"), ep("i-b", model_id="x/y")], opted,
                api_refs=["api:claude", "api:openai"])
    assert exc.value.status == 404


def test_local_ref_is_routable_directly_when_it_is_answering():
    r = one("local:ollama/qwen3:8b", [], local_refs=["local:ollama/qwen3:8b"])
    assert (r.kind, r.brain_ref) == ("local", "local:ollama/qwen3:8b")
    with pytest.raises(RouteError) as exc:
        resolve("local:ollama/missing", [ep()], NO_ALIASES, local_refs=[])
    assert exc.value.status == 404
    with pytest.raises(RouteError) as exc:
        resolve("cli:claude", [ep()], NO_ALIASES)
    assert exc.value.status == 400


@pytest.mark.parametrize("raw,needle", [
    ([], "expected an object"),
    ({"aliases": []}, "'aliases' must be an object"),
    ({"alias": {}}, "unknown field"),
    ({"aliases": {"bad name": {"targets": ["x"]}}}, "alias name"),
    ({"aliases": {"local:x/y": {"targets": ["x"]}}}, "may not start with"),
    ({"aliases": {"a": {"targets": []}}}, "'targets' must list"),
    ({"aliases": {"a": {"targets": ["x"] * 9}}}, "'targets' must list"),
    ({"aliases": {"a": {"targets": [""]}}}, "non-empty string"),
    ({"aliases": {"a": {"targets": ["cli:claude"]}}}, "CLI brain"),
    ({"aliases": {"a": {"targets": ["local:ollama"]}}}, "local:<endpoint>/<model>"),
    ({"aliases": {"a": {"targets": ["b"]}, "b": {"targets": ["x"]}}},
     "may not be an alias"),
    ({"aliases": {"a": {"targets": ["a"]}}}, "may not be an alias"),
    ({"aliases": {"a": {"targets": ["x"], "allow_paid": "yes"}}}, "allow_paid"),
    ({"aliases": {"a": {"targets": ["x"], "weight": 2}}}, "unknown field"),
    ({"aliases": {"a": "x"}}, "expected an object"),
    ({"include_local_engines": 1}, "include_local_engines"),
])
def test_alias_config_validation(raw, needle):
    with pytest.raises(AliasConfigError) as exc:
        validate_gateway_config(raw, api_names=("claude",))
    assert needle in str(exc.value)


def test_alias_config_is_normalised():
    assert validate_gateway_config({}) == default_gateway_config()
    out = validate_gateway_config(
        {"aliases": {"manifold/coder": {"targets": " coder "}},
         "include_local_engines": True})
    assert out == {"aliases": {"manifold/coder": {"targets": ["coder"],
                                                  "allow_paid": False}},
                   "include_local_engines": True}


# -- telemetry math -----------------------------------------------------------------


@pytest.mark.parametrize("args,expected", [
    ((100, 200, 2200), 50.0),
    ((100, None, 2200), None),       # not streamed: no first-token time
    ((None, 200, 2200), None),       # the server reported no usage
    ((100, 200, None), None),
    ((100, 500, 500), None),         # empty window
    ((0, 200, 2200), None),          # nothing generated: no rate, not 0.0
])
def test_tokens_per_second_is_null_unless_measured(args, expected):
    assert tokens_per_second(*args) == expected


def test_upstream_failures_map_to_what_the_client_should_see():
    overflow = ModelClientError("model returned 400: ...", status=400, body=(
        '{"error": {"message": "This model\'s maximum context length is '
        '8192 tokens. However, you requested 9000 tokens (8000 in the '
        'messages, 1000 in the completion).", "code": 400}}'))
    e = route_error_from_upstream(overflow)
    assert (e.status, e.code) == (400, "context_length_exceeded")
    assert "maximum context length is 8192" in e.message
    bad = ModelClientError("model returned 400: x", status=400,
                           body='{"error": {"message": "bad top_k"}}')
    assert (route_error_from_upstream(bad).status,
            route_error_from_upstream(bad).message) == (400, "bad top_k")
    # The server's auth problem is not the client's credentials.
    auth = ModelClientError("model returned 401: x", status=401,
                            body='{"error": "Unauthorized"}')
    assert route_error_from_upstream(auth).status == 502
    gone = ModelClientError("no SSH connection to 10.0.0.5")
    e = route_error_from_upstream(gone)
    assert (e.status, e.code, e.message) == (
        502, "upstream_error", "no SSH connection to 10.0.0.5")
    busy = route_error_from_upstream(
        ModelClientError("model returned 503: loading", status=503,
                         body="loading"))
    assert (busy.status, busy.retry_after) == (503, 5)


# -- the Gateway --------------------------------------------------------------------


class FakeDB:
    def __init__(self):
        self.prefs = {}
        self.rows = []
        self.responses = {}
        self.fail_record = False

    def get_preferences(self, key):
        return self.prefs.get(key)

    def set_preferences(self, key, value):
        self.prefs[key] = value

    def record_proxy_request(self, row, keep=None):  # noqa: D401
        if self.fail_record:
            raise RuntimeError("disk full")
        self.rows.append(row)

    def put_gateway_response(self, response_id, *, principal, model,
                             messages, created_at, expires_at,
                             max_total_bytes=None):
        self.responses[response_id] = {
            "principal": principal, "model": model, "messages": messages,
            "created_at": created_at, "expires_at": expires_at}

    def get_gateway_response(self, response_id, *, now):
        row = self.responses.get(response_id)
        if row is None or row["expires_at"] <= now:
            return None
        return row


class FakeBrains:
    def __init__(self, local=(), api=()):
        self.local = list(local)
        self.api = list(api)
        self.clients = {}

    async def local_brains(self):
        return [SimpleNamespace(ref=r) for r in self.local]

    def api_brains(self):
        return [SimpleNamespace(ref=r) for r in self.api]

    def resolve(self, ref):
        if ref not in self.local + self.api:
            raise ValueError(f"brain '{ref}' is not available")
        client = self.clients.setdefault(ref, MockModelClient(ref))
        return client, ref.split("/", 1)[-1], 0


class Fleet:
    """Instances with one MockModelClient each, wired into a Gateway."""

    def __init__(self, *specs, brains=None, tunables=None):
        self.registry = []
        self.mocks = {}
        self.ready = {}
        self.touched = []
        self.clock = [1000.0]
        self.db = FakeDB()
        for spec in specs:
            self.add(**spec)
        self.gateway = Gateway(
            list_endpoints=lambda: list(self.registry),
            readiness=self._readiness,
            model_client_for=lambda instance_id: self.mocks.get(instance_id),
            db=self.db, brains=brains, api_names=("claude",),
            tunables=tunables, touch_activity=self.touched.append,
            monotonic=lambda: self.clock[0],
            now=lambda: "2026-12-10T12:00:00+00:00")

    def add(self, instance="i-a", port=8000, model_id=BASE,
            template="vllm-serve", ready=True):
        self.registry.append(SimpleNamespace(
            instance_id=instance, port=port, task_id=f"t-{instance}-{port}",
            model_id=model_id, template=template, original=template, registered=False,
            since="2026-12-10T11:00:00+00:00"))
        self.mocks.setdefault(instance, MockModelClient(model_id))
        self.ready[(instance, port)] = ready

    async def _readiness(self, instance_id, task_id, port):
        if not self.ready[(instance_id, port)]:
            return {"ready": False, "error": "connection refused",
                    "info": None}
        return {"ready": True, "error": None,
                "info": await self.mocks[instance_id].model_info(port)}


CHAT = {"messages": [{"role": "system", "content": "You are an agent."},
                     {"role": "user", "content": "fix the bug"}]}


@pytest.mark.asyncio
async def test_plan_sends_the_adapter_name_upstream():
    fleet = Fleet({})
    await fleet.mocks["i-a"].load_lora_adapter(8000, "coder",
                                               "/data/outputs/coder")
    plan = await fleet.gateway.plan("coder")
    assert [(a.upstream_model, a.adapter, a.instance_id)
            for a in plan.attempts] == [("coder", "coder", "i-a")]
    log = fleet.gateway.start_log(request_id="r1", protocol="openai_chat",
                                  requested_model="coder", principal="owner",
                                  stream=False)
    await fleet.gateway.chat_completion(plan, {**CHAT, "model": "coder"}, log)
    sent = fleet.mocks["i-a"].requests[-1]["payload"]
    assert sent["model"] == "coder"            # never the base model id
    assert "stream" not in sent and "stream_options" not in sent
    assert (log.resolved_model, log.instance_id) == ("coder", "i-a")
    assert fleet.touched == ["i-a"]


@pytest.mark.asyncio
async def test_a_loading_model_is_503_with_retry_after():
    fleet = Fleet({"ready": False})
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.plan(BASE)
    assert (exc.value.status, exc.value.code, exc.value.retry_after) == (
        503, "model_loading", 5)
    assert "connection refused" in exc.value.message


@pytest.mark.asyncio
async def test_ready_replicas_are_used_and_loading_ones_are_skipped():
    fleet = Fleet({"instance": "i-a", "ready": False}, {"instance": "i-b"})
    plan = await fleet.gateway.plan(BASE, affinity="k")
    assert [a.instance_id for a in plan.attempts] == ["i-b"]


def affinity_homed_on(key_wanted, keys):
    for i in range(2000):
        affinity = affinity_key({"messages": [
            {"role": "user", "content": f"session {i}"}]})
        if home_replica(affinity, keys) == key_wanted:
            return affinity
    raise AssertionError("no affinity found")


@pytest.mark.asyncio
async def test_prefix_affinity_keeps_a_session_on_its_replica():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"},
                  {"instance": "i-c"})
    keys = ["i-a:8000", "i-b:8000", "i-c:8000"]
    affinity = affinity_homed_on("i-b:8000", keys)
    for _ in range(3):
        plan = await fleet.gateway.plan(BASE, affinity=affinity)
        assert plan.attempts[0].instance_id == "i-b"
        assert not plan.balance.spilled
    assert {a.instance_id for a in plan.attempts} == {"i-a", "i-b", "i-c"}
    # Different sessions spread over the replicas.
    homes = set()
    for i in range(40):
        p = await fleet.gateway.plan(BASE, affinity=affinity_key(
            {"messages": [{"role": "user", "content": f"s{i}"}]}))
        homes.add(p.attempts[0].instance_id)
    assert homes == {"i-a", "i-b", "i-c"}


@pytest.mark.asyncio
async def test_kv_pressure_spills_to_a_replica_known_to_be_idle():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"})
    affinity = affinity_homed_on("i-a:8000", ["i-a:8000", "i-b:8000"])
    fleet.mocks["i-a"].load.update(running=4, waiting=0, kv_usage=0.97)
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    assert plan.attempts[0].instance_id == "i-b"
    assert plan.balance.spilled and "KV cache 97% full" in plan.balance.reason
    assert plan.balance.home == "i-a:8000"
    assert fleet.gateway.loads_snapshot() == {
        "i-a:8000": {"load": {"running": 4.0, "waiting": 0.0,
                              "kv_usage": 0.97}, "age_seconds": 0.0},
        "i-b:8000": {"load": {"running": 0.0, "waiting": 0.0,
                              "kv_usage": 0.0}, "age_seconds": 0.0}}
    # A reading says how old it is, and a replica that is gone is dropped.
    fleet.clock[0] += 90
    assert fleet.gateway.loads_snapshot()["i-a:8000"]["age_seconds"] == 90.0
    fleet.registry[:] = [e for e in fleet.registry if e.instance_id == "i-a"]
    assert list(fleet.gateway.loads_snapshot()) == ["i-a:8000"]


@pytest.mark.asyncio
async def test_no_spill_to_a_replica_whose_metrics_cannot_be_read():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"})
    affinity = affinity_homed_on("i-a:8000", ["i-a:8000", "i-b:8000"])
    fleet.mocks["i-a"].load.update(waiting=9)
    fleet.mocks["i-b"].metrics_error = ModelClientError("501", status=501)
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    assert plan.attempts[0].instance_id == "i-a"       # unknown is not idle
    assert not plan.balance.spilled
    assert fleet.gateway.loads_snapshot()["i-b:8000"]["load"] is None


@pytest.mark.asyncio
async def test_metrics_are_cached_for_the_ttl():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"})
    calls = {"n": 0}
    for mock in fleet.mocks.values():
        original = mock.metrics_text

        async def counted(port, _original=original):
            calls["n"] += 1
            return await _original(port)

        mock.metrics_text = counted
    await fleet.gateway.plan(BASE, affinity="k")
    await fleet.gateway.plan(BASE, affinity="k")
    assert calls["n"] == 2                     # one read per replica
    fleet.clock[0] += 5.1
    # Stale readings are refreshed in the background: this request goes on
    # with what it has, and does not wait.
    await fleet.gateway.plan(BASE, affinity="k")
    await asyncio.sleep(0.01)
    assert calls["n"] == 4
    # A single replica needs no metrics at all.
    solo = Fleet({})
    solo.mocks["i-a"].metrics_error = ModelClientError("x")
    assert (await solo.gateway.plan(BASE, affinity="k")).balance is None


@pytest.mark.asyncio
async def test_a_slow_metrics_page_is_an_unread_page():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"},
                  tunables=GatewayTunables(metrics_timeout_seconds=0.01))

    async def slow(port):
        await asyncio.sleep(1)

    fleet.mocks["i-b"].metrics_text = slow
    await fleet.gateway.plan(BASE, affinity="k")
    assert fleet.gateway.loads_snapshot()["i-b:8000"]["load"] is None


@pytest.mark.asyncio
async def test_failover_to_the_next_replica_only_when_nothing_answered():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"})
    affinity = affinity_homed_on("i-a:8000", ["i-a:8000", "i-b:8000"])
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    fleet.mocks["i-a"].queue_error("no SSH connection to 10.0.0.5",
                                   unreachable=True)
    log = fleet.gateway.start_log(request_id="r", protocol="openai_chat",
                                  requested_model=BASE, principal="owner",
                                  stream=False)
    out = await fleet.gateway.chat_completion(plan, dict(CHAT), log)
    assert out["choices"][0]["message"]["content"].startswith("Mock reply")
    assert log.instance_id == "i-b"            # the one that answered
    # A request that WAS sent and then timed out or lost its connection may
    # have run (or be what killed the server): it is never replayed.
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    fleet.mocks["i-a"].queue_error("chat completion failed: ReadTimeout")
    before = len(fleet.mocks["i-b"].requests)
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.chat_completion(plan, dict(CHAT))
    assert exc.value.status == 502
    assert len(fleet.mocks["i-b"].requests) == before
    # A deliberate refusal is final: it is not retried elsewhere.
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    fleet.mocks["i-a"].queue_error(
        "model returned 400: x", status=400,
        body='{"error": {"message": "bad top_k"}}')
    before = len(fleet.mocks["i-b"].requests)
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.chat_completion(plan, dict(CHAT))
    assert (exc.value.status, exc.value.message) == (400, "bad top_k")
    assert len(fleet.mocks["i-b"].requests) == before


@pytest.mark.asyncio
async def test_stream_fails_over_before_the_first_event_and_asks_for_usage():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"})
    affinity = affinity_homed_on("i-a:8000", ["i-a:8000", "i-b:8000"])
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    fleet.mocks["i-a"].queue_error("model returned 503: loading", status=503,
                                   body="loading")
    events = [e async for e in fleet.gateway.chat_stream(plan, dict(CHAT))]
    assert events[-1] == "data: [DONE]\n\n"
    assert '"usage"' in events[-2]
    sent = fleet.mocks["i-b"].requests[-1]["payload"]
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["model"] == BASE and "stream" not in sent
    assert "i-b" in fleet.touched
    # Every replica refusing is the upstream's own error.
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    for mock in fleet.mocks.values():
        mock.queue_error("model returned 503: loading", status=503,
                         body="loading")
    with pytest.raises(RouteError) as exc:
        async for _ in fleet.gateway.chat_stream(plan, dict(CHAT)):
            pass
    assert exc.value.status == 503


@pytest.mark.asyncio
async def test_alias_falls_back_to_a_local_engine_and_never_to_an_unlisted_api():
    brains = FakeBrains(local=["local:ollama/qwen3:8b"], api=["api:claude"])
    fleet = Fleet({}, brains=brains)
    fleet.gateway.save_config({"aliases": {"manifold/coder": {
        "targets": [BASE, "local:ollama/qwen3:8b"]}}})
    plan = await fleet.gateway.plan("manifold/coder")
    assert [(a.kind, a.label) for a in plan.attempts] == [
        ("instance", BASE), ("local", "local:ollama/qwen3:8b")]
    assert plan.alias == "manifold/coder"
    fleet.mocks["i-a"].queue_error("no SSH connection", unreachable=True)
    log = fleet.gateway.start_log(request_id="r", protocol="openai_chat",
                                  requested_model="manifold/coder",
                                  principal="owner", stream=False)
    await fleet.gateway.chat_completion(plan, dict(CHAT), log)
    local = brains.clients["local:ollama/qwen3:8b"]
    assert local.requests[-1]["payload"]["model"] == "qwen3:8b"
    assert (log.resolved_model, log.instance_id) == (
        "local:ollama/qwen3:8b", None)
    assert "api:claude" not in brains.clients          # never touched
    with pytest.raises(AliasConfigError):
        fleet.gateway.save_config({"aliases": {"x": {
            "targets": ["api:claude"]}}})


@pytest.mark.asyncio
async def test_a_stored_alias_that_stops_validating_is_refused_not_guessed():
    """The API brain behind one alias was removed from config.yaml. That
    alias is unusable and SAYS so; the other one keeps working; and a
    request for the broken name is not answered by whatever is running."""
    brains = FakeBrains(local=["local:ollama/qwen3:8b"])
    fleet = Fleet({}, brains=brains)
    fleet.db.prefs["gateway"] = {"aliases": {
        "manifold/smart": {"targets": ["api:gone"], "allow_paid": True},
        "manifold/fast": {"targets": ["local:ollama/qwen3:8b"],
                          "allow_paid": False}}}
    config = fleet.gateway.config()
    assert list(config["aliases"]) == ["manifold/fast"]
    assert "no frontier API named 'gone'" in config["invalid"][
        "manifold/smart"]
    plan = await fleet.gateway.plan("manifold/fast")
    assert plan.attempts[0].label == "local:ollama/qwen3:8b"
    with pytest.raises(RouteError) as exc:      # NOT the lenient fallback
        await fleet.gateway.plan("manifold/smart")
    assert (exc.value.status, exc.value.code) == (503, "alias_misconfigured")
    assert [m["id"] for m in await fleet.gateway.list_models()] == [
        BASE, "manifold/fast"]


@pytest.mark.asyncio
async def test_list_models_shows_only_what_answers_including_adapters():
    brains = FakeBrains(local=["local:ollama/qwen3:8b"])
    fleet = Fleet({"instance": "i-a"},
                  {"instance": "i-b", "model_id": "x/loading", "ready": False},
                  brains=brains)
    await fleet.mocks["i-a"].load_lora_adapter(8000, "coder",
                                               "/data/outputs/coder")
    fleet.gateway.save_config({"aliases": {
        "manifold/coder": {"targets": ["coder"]},
        "manifold/dead": {"targets": ["not-served"]}}})
    models = await fleet.gateway.list_models()
    assert [m["id"] for m in models] == [BASE, "coder", "manifold/coder"]
    assert models[0] == {"id": BASE, "object": "model",
                         "owned_by": "manifold:i-a", "created": 1796900400}
    assert models[1]["parent"] == BASE
    assert models[2]["owned_by"] == "manifold:alias"
    fleet.gateway.save_config({"include_local_engines": True})
    ids = [m["id"] for m in await fleet.gateway.list_models()]
    assert ids == [BASE, "coder", "local:ollama/qwen3:8b"]


async def test_list_models_marks_what_can_use_a_paid_api():
    """Whoever picks a model for somebody has to be able to tell (Phase 454)."""
    fleet = Fleet({}, brains=FakeBrains(api=["api:claude"]))
    fleet.gateway.save_config({"aliases": {
        "smart": {"targets": [BASE, "api:claude"], "allow_paid": True},
        "allowed": {"targets": [BASE], "allow_paid": True}}})
    assert {m["id"]: m.get("paid_api") for m in await fleet.gateway.list_models()} == {
        BASE: None, "smart": True, "allowed": None}


@pytest.mark.asyncio
async def test_count_tokens_uses_the_server_tokenizer_or_says_unknown():
    fleet = Fleet({})
    plan = await fleet.gateway.plan(BASE)
    # The mock counts a prompt like its chat usage (estimate_tokens of the
    # payload the gateway sends; review round 16), so compare with that.
    sent = await fleet.gateway.count_tokens(plan, CHAT)
    assert sent == estimate_tokens(fleet.mocks["i-a"].tokenize_requests[-1]["payload"])
    assert fleet.mocks["i-a"].tokenize_requests[-1]["payload"]["model"] == BASE
    fleet.mocks["i-a"].tokenize_supported = False
    assert await fleet.gateway.count_tokens(plan, CHAT) is None


@pytest.mark.asyncio
async def test_embeddings_route_and_unsupported_upstream():
    fleet = Fleet({})
    plan = await fleet.gateway.plan(BASE)
    out = await fleet.gateway.embeddings(plan, {"model": BASE, "input": "hi"})
    assert out["data"][0]["object"] == "embedding"
    fleet.mocks["i-a"].embeddings_supported = False
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.embeddings(plan, {"model": BASE, "input": "hi"})
    assert exc.value.status == 404


@pytest.mark.asyncio
async def test_request_log_rows_are_truthful():
    fleet = Fleet({})
    gw = fleet.gateway
    # A streamed request whose server reported usage.
    log = gw.start_log(request_id="req_1", protocol="anthropic_messages",
                       requested_model="claude-sonnet-4-5",
                       principal="proxy_key", stream=True)
    log.resolved_model, log.instance_id = BASE, "i-a"
    fleet.clock[0] += 0.25
    gw.mark_first_token(log)
    fleet.clock[0] += 0.10
    gw.mark_first_token(log)                   # only the first one counts
    fleet.clock[0] += 1.90
    log.set_usage(Usage(1000, 100, 900, None))
    log.tool_calls_count, log.tool_repairs_count = 2, 1
    gw.finish_log(log, 200)
    gw.finish_log(log, 500)                    # recorded once
    assert fleet.db.rows == [{
        "request_id": "req_1", "protocol": "anthropic_messages",
        "requested_model": "claude-sonnet-4-5", "resolved_model": BASE,
        "instance_id": "i-a", "principal": "proxy_key", "status_code": 200,
        "prompt_tokens": 1000, "cached_tokens": 900,
        "completion_tokens": 100, "ttft_ms": 250, "total_ms": 2250,
        "tokens_per_sec": 50.0, "tool_calls_count": 2,
        "tool_repairs_count": 1, "stream": True, "error": None,
        "error_code": None,
        "created_at": "2026-12-10T12:00:00+00:00"}]

    # Not streamed, no usage from the server, failed before routing: every
    # unknown is null. Nothing is 0.
    log = gw.start_log(request_id="req_2", protocol="openai_chat",
                       requested_model="nope", principal="owner",
                       stream=False)
    gw.mark_first_token(log)                   # ignored: not a stream
    fleet.clock[0] += 0.5
    gw.finish_log(log, 404, error="Model 'nope' is not being served.")
    row = fleet.db.rows[-1]
    assert row["status_code"] == 404 and row["total_ms"] == 500
    for key in ("resolved_model", "instance_id", "prompt_tokens",
                "cached_tokens", "completion_tokens", "ttft_ms",
                "tokens_per_sec", "tool_calls_count", "tool_repairs_count"):
        assert row[key] is None, key
    assert row["error"] == "Model 'nope' is not being served."


@pytest.mark.asyncio
async def test_a_failing_telemetry_write_never_fails_the_request():
    fleet = Fleet({})
    fleet.db.fail_record = True
    log = fleet.gateway.start_log(request_id="r", protocol="embeddings",
                                  requested_model=BASE, principal="owner",
                                  stream=False)
    fleet.gateway.finish_log(log, 200)         # does not raise
    assert log.finished


@pytest.mark.asyncio
async def test_response_store_is_scoped_to_its_principal_and_expires():
    fleet = Fleet({})
    gw = fleet.gateway
    messages = [{"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"}]
    assert gw.store_conversation("resp_1", "alice", BASE, messages) is True
    assert gw.load_conversation("resp_1", "alice") == messages
    for response_id, principal in (("resp_1", "bob"), ("resp_nope", "alice"),
                                   (None, "alice"), (7, "alice")):
        with pytest.raises(RouteError) as exc:
            gw.load_conversation(response_id, principal)
        assert (exc.value.status, exc.value.code) == (
            404, "previous_response_not_found")
    assert fleet.db.responses["resp_1"]["expires_at"] == \
        "2026-12-11T12:00:00+00:00"
    fleet.db.responses["resp_1"]["expires_at"] = "2026-12-10T11:59:59+00:00"
    with pytest.raises(RouteError):
        gw.load_conversation("resp_1", "alice")
    # Too large to keep: said up front, and not stored.
    big = [{"role": "user", "content": "x" * 3_000_000}]
    assert gw.can_store(big) is False
    assert gw.store_conversation("resp_big", "alice", BASE, big) is False
    assert "resp_big" not in fleet.db.responses


# -- Phase 116 review fixes ----------------------------------------------------------


def test_an_adapter_request_is_never_answered_by_the_base_while_a_list_is_unknown():
    """Two replicas of one base; the adapter lives on the one whose model
    list is not known yet. "coder" must not fall to the lenient rule and
    run on the base model."""
    ready = ep("i-a")
    loading = ep("i-b", served=None, ready=False)
    with pytest.raises(RouteError) as exc:
        resolve("coder", [ready, loading], NO_ALIASES)
    assert (exc.value.status, exc.value.code) == (503, "model_loading")
    assert "i-b:8000" in exc.value.message and exc.value.retry_after == 5
    # The base model's own name still routes (to both; the loading one is
    # skipped when the plan is built).
    assert one(BASE, [ready, loading]).how == "served_id"
    # A single server that is still loading keeps the lenient answer, which
    # becomes "still loading" in the plan.
    assert one("claude-sonnet-4-5", [loading]).how == "only_model"


def test_a_registered_sglang_server_gets_sglang_adapter_names():
    served = ((BASE, None), ("coder", BASE))
    registered = Endpoint(instance_id="i-r", port=30000, task_id="ep:i-r",
                          model_id=BASE, template=None, registered=True,
                          ready=True, served=served, engine_hint="sglang")
    assert one("coder", [registered]).targets[0].upstream_model == \
        f"{BASE}:coder"
    unknown = Endpoint(instance_id="i-r", port=30000, task_id="ep:i-r",
                       model_id=BASE, template=None, registered=True,
                       ready=True, served=served)
    assert one("coder", [unknown]).targets[0].upstream_model == "coder"


@pytest.mark.asyncio
async def test_one_hung_server_does_not_slow_requests_for_the_others():
    fleet = Fleet({"instance": "i-a"},
                  {"instance": "i-b", "model_id": "other/model"},
                  tunables=GatewayTunables(readiness_wait_seconds=0.05))
    hang = asyncio.Event()
    original = fleet._readiness

    async def readiness(instance_id, task_id, port):
        if instance_id == "i-b":
            await hang.wait()
        return await original(instance_id, task_id, port)

    fleet.gateway._readiness = readiness
    loop = asyncio.get_running_loop()
    started = loop.time()
    plan = await fleet.gateway.plan(BASE)            # waits 0.05 s, once
    assert plan.attempts[0].instance_id == "i-a"
    for _ in range(5):                                # then not at all
        await fleet.gateway.plan(BASE)
    assert loop.time() - started < 1.0
    # The hung server is "not known yet", so its model cannot be judged.
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.plan("other/model")
    assert exc.value.status == 503
    hang.set()                                        # it comes back
    await asyncio.sleep(0.01)
    plan = await fleet.gateway.plan("other/model")
    assert plan.attempts[0].instance_id == "i-b"


@pytest.mark.asyncio
async def test_a_failure_after_the_stream_started_is_an_upstream_error():
    fleet = Fleet({})

    async def dies(port, payload):
        yield 'data: {"choices":[{"index":0,"delta":{"content":"par"}}]}\n\n'
        raise ModelClientError("chat stream failed: ReadError")

    fleet.mocks["i-a"].chat_stream = dies
    plan = await fleet.gateway.plan(BASE)
    got = []
    with pytest.raises(RouteError) as exc:
        async for event in fleet.gateway.chat_stream(plan, dict(CHAT)):
            got.append(event)
    assert len(got) == 1                              # what did arrive
    assert (exc.value.status, exc.value.code) == (502, "upstream_error")
    assert "ReadError" in exc.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [1, 2])
async def test_a_reader_that_stops_has_ended_the_model_servers_request(read):
    """Ended when aclose() returns, not some loop turns later, when the
    garbage collector has got to it."""
    fleet = Fleet({})
    ended = []

    async def endless(port, payload):
        try:
            while True:
                yield 'data: {"choices":[{"index":0,"delta":{"content":"x"}}]}\n\n'
        finally:
            ended.append(True)

    fleet.mocks["i-a"].chat_stream = endless
    stream = fleet.gateway.chat_stream(await fleet.gateway.plan(BASE), dict(CHAT))
    for _ in range(read):
        await stream.__anext__()
    await stream.aclose()
    assert ended == [True]


@pytest.mark.asyncio
async def test_lora_on_a_registered_server_keeps_the_servers_own_404():
    fleet = Fleet({"template": None})
    mock = fleet.mocks["i-a"]
    calls = []

    async def load(port, name, path, *, engine="vllm"):
        calls.append(engine)
        if engine == "vllm":       # vLLM's OWN not-found, in its envelope
            body = ('{"error": {"message": "Loading lora coder failed: No '
                    'adapter found for /data/outputs/typo", "code": 404}}')
            raise ModelClientError(f"model returned 404: {body}", status=404,
                                   body=body)
        raise AssertionError("must not fall through to another dialect")

    mock.load_lora_adapter = load
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.lora("load", "i-a", name="coder",
                                 path="/data/outputs/typo")
    assert calls == ["vllm"]
    assert exc.value.status == 404
    assert "No adapter found" in exc.value.message
    # A bare framework 404 IS "no such route": the next dialect is tried.
    calls.clear()

    async def missing_route(port, name, path, *, engine="vllm"):
        calls.append(engine)
        raise ModelClientError('model returned 404: {"detail":"Not Found"}',
                               status=404, body='{"detail":"Not Found"}')

    mock.load_lora_adapter = missing_route
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.lora("load", "i-a", name="coder",
                                 path="/data/outputs/coder")
    assert calls == ["vllm", "sglang"]
    assert (exc.value.status, exc.value.code) == (409, "lora_unsupported")


def test_store_leaves_room_for_the_reply():
    fleet = Fleet({}, tunables=GatewayTunables(response_max_bytes=1000))
    gw = fleet.gateway
    nearly = [{"role": "user", "content": "x" * 800}]
    assert gw.can_store(nearly) is False              # no room for a reply
    assert gw.can_store([{"role": "user", "content": "x" * 600}]) is True
    # After the reply the full limit applies.
    assert gw.store_conversation("resp_1", "a", BASE, nearly) is True


# -- Phase 116 review, second round -------------------------------------------------


def overflow_body(prompt, completion, limit=8192):
    import json
    return json.dumps({"error": {"message": (
        f"This model's maximum context length is {limit} tokens. However, "
        f"you requested {prompt + completion} tokens ({prompt} in the "
        f"messages, {completion} in the completion). Please reduce the "
        f"length of the messages."), "code": 400}})


@pytest.mark.asyncio
async def test_max_tokens_is_cut_to_fit_when_the_prompt_itself_fits():
    """Claude Code asks for max_tokens 32000. Against a 32K model every
    request would be refused although the prompt fits. The server's own
    refusal says how much room there is."""
    fleet = Fleet({})
    mock = fleet.mocks["i-a"]
    body = overflow_body(8000, 32000)
    mock.queue_error(f"model returned 400: {body}", status=400, body=body)
    plan = await fleet.gateway.plan(BASE)
    out = await fleet.gateway.chat_completion(
        plan, {**CHAT, "max_tokens": 32000})
    assert out["choices"][0]["message"]["content"].startswith("Mock reply")
    assert mock.requests[-1]["payload"]["max_tokens"] == 8192 - 8000 - 16
    assert plan.clamped_max_tokens == 176

    # Streamed: the same, before the first event.
    mock.queue_error(f"model returned 400: {body}", status=400, body=body)
    plan = await fleet.gateway.plan(BASE)
    events = [e async for e in fleet.gateway.chat_stream(
        plan, {**CHAT, "max_completion_tokens": 32000})]
    assert events[-1] == "data: [DONE]\n\n"
    sent = mock.requests[-1]["payload"]
    assert sent["max_tokens"] == 176 and "max_completion_tokens" not in sent
    assert plan.clamped_max_tokens == 176


@pytest.mark.asyncio
async def test_a_prompt_that_is_too_long_on_its_own_stays_an_error():
    fleet = Fleet({})
    mock = fleet.mocks["i-a"]
    for prompt, completion in ((9000, 1000),     # prompt over the limit
                               (8185, 1000)):    # no room left for a reply
        body = overflow_body(prompt, completion)
        mock.queue_error(f"model returned 400: {body}", status=400, body=body)
        plan = await fleet.gateway.plan(BASE)
        before = len(mock.requests)
        with pytest.raises(RouteError) as exc:
            await fleet.gateway.chat_completion(
                plan, {**CHAT, "max_tokens": completion})
        assert (exc.value.status, exc.value.code) == (
            400, "context_length_exceeded")
        assert len(mock.requests) == before + 1          # no retry
        assert plan.clamped_max_tokens is None
    # A 400 that is not about the context is never retried either.
    mock.queue_error("model returned 400: x", status=400,
                     body='{"error": {"message": "bad top_k"}}')
    plan = await fleet.gateway.plan(BASE)
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.chat_completion(plan, {**CHAT, "max_tokens": 9})
    assert exc.value.message == "bad top_k"


@pytest.mark.asyncio
async def test_a_refusal_sent_as_the_first_stream_event_is_an_early_error():
    """SGLang answers 200 and puts some refusals in the first event. That
    is still a failure before anything was generated."""
    fleet = Fleet({})

    async def refuses_in_band(port, payload):
        yield ('data: {"error": {"message": "This model\'s maximum context '
               'length is 4096 tokens. However, you requested 9000 tokens '
               '(8900 in the messages, 100 in the completion).", '
               '"code": 400}}\n\n')
        yield "data: [DONE]\n\n"

    fleet.mocks["i-a"].chat_stream = refuses_in_band
    plan = await fleet.gateway.plan(BASE)
    with pytest.raises(RouteError) as exc:
        async for _ in fleet.gateway.chat_stream(plan, dict(CHAT)):
            raise AssertionError("no event may be yielded")
    assert (exc.value.status, exc.value.code) == (
        400, "context_length_exceeded")


# -- Phase 116 review, gap pass --------------------------------------------------------


def test_a_lone_surrogate_in_the_prompt_does_not_crash_the_affinity_key():
    cut = {"messages": [{"role": "system", "content": "sys \ud83d"},
                        {"role": "user", "content": "cut mid-emoji \ud83d"}]}
    key = affinity_key(cut)
    assert key == affinity_key(cut) and len(key) == 64
    assert affinity_key(cut, explicit="conv \ud83d")
    assert home_replica("k \ud83d", ["a", "b"]) in ("a", "b")


def test_a_spill_target_must_report_the_gauge_home_was_shed_for():
    from app.gateway_balance import choose_replica
    replicas = ["i-a:8000", "i-b:8000"]
    key = affinity_homed_on("i-a:8000", replicas)
    kv_full = ReplicaLoad(1.0, 0.0, 0.99)
    # The other replica reports a queue length but no KV usage (llama.cpp):
    # nothing says its cache is any emptier.
    b = choose_replica(replicas, key, {"i-a:8000": kv_full,
                                       "i-b:8000": ReplicaLoad(0.0, 0.0, None)})
    assert not b.spilled and b.order[0] == "i-a:8000"
    b = choose_replica(replicas, key, {"i-a:8000": kv_full,
                                       "i-b:8000": ReplicaLoad(0.0, None, 0.2)})
    assert b.spilled and b.order[0] == "i-b:8000"
    # And the mirror: shed for its queue, the other must report a queue.
    queued = ReplicaLoad(4.0, 6.0, 0.3)
    b = choose_replica(replicas, key, {"i-a:8000": queued,
                                       "i-b:8000": ReplicaLoad(0.0, None, 0.1)})
    assert not b.spilled


@pytest.mark.asyncio
async def test_a_hung_metrics_page_delays_only_the_first_request():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"},
                  tunables=GatewayTunables(metrics_timeout_seconds=0.5))
    hang = asyncio.Event()
    reads = {"n": 0}

    async def hangs(port):
        reads["n"] += 1
        await hang.wait()
        return ""

    fleet.mocks["i-b"].metrics_text = hangs
    loop = asyncio.get_running_loop()
    await fleet.gateway.plan(BASE, affinity="k")     # waits once, briefly
    started = loop.time()
    await asyncio.gather(*(fleet.gateway.plan(BASE, affinity=f"k{i}")
                           for i in range(20)))
    assert loop.time() - started < 0.4               # nobody waits again
    assert reads["n"] == 1                           # and one read, not 21
    assert fleet.gateway.loads_snapshot()["i-b:8000"]["load"] is None
    hang.set()


@pytest.mark.asyncio
async def test_a_replica_that_failed_over_is_asked_again_not_tried_first():
    fleet = Fleet({"instance": "i-a"}, {"instance": "i-b"})
    forgotten = []
    fleet.gateway._invalidate = forgotten.append
    affinity = affinity_homed_on("i-a:8000", ["i-a:8000", "i-b:8000"])
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    fleet.mocks["i-a"].queue_error("no SSH connection", unreachable=True)
    await fleet.gateway.chat_completion(plan, dict(CHAT))
    assert forgotten == ["t-i-a-8000"]
    assert "t-i-a-8000" not in fleet.gateway._views
    # The next plan probes it afresh; now that it is known down, it is
    # skipped instead of tried first for the next 30 seconds.
    fleet.ready[("i-a", 8000)] = False
    plan = await fleet.gateway.plan(BASE, affinity=affinity)
    assert [a.instance_id for a in plan.attempts] == ["i-b"]


@pytest.mark.asyncio
async def test_a_model_servers_own_words_are_not_kept_in_the_request_log():
    """A validation error quotes the request back. It goes to the client
    who sent it; the log, which other people read, keeps only the code."""
    fleet = Fleet({})
    echo = ('{"error": {"message": "1 validation error: messages.0.content '
            'Input should be a valid string [input: \'my secret prompt\']"}}')
    fleet.mocks["i-a"].queue_error(f"model returned 400: {echo}", status=400,
                                   body=echo)
    plan = await fleet.gateway.plan(BASE)
    log = fleet.gateway.start_log(request_id="r", protocol="openai_chat",
                                  requested_model=BASE, principal="owner",
                                  stream=False)
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.chat_completion(plan, dict(CHAT), log)
    assert "my secret prompt" in exc.value.message      # the client gets it
    assert exc.value.upstream is True
    fleet.gateway.finish_log(log, exc.value.status, failure=exc.value)
    row = fleet.db.rows[-1]
    assert row["error_code"] == "upstream_rejected"
    assert "my secret prompt" not in row["error"]
    assert "not kept here" in row["error"]
    # The gateway's own sentences are kept as they are.
    log = fleet.gateway.start_log(request_id="r2", protocol="openai_chat",
                                  requested_model="x" * 5000,
                                  principal="owner", stream=False)
    own = RouteError(404, "Model 'nope' is not being served.",
                     "model_not_found")
    fleet.gateway.finish_log(log, 404, failure=own)
    row = fleet.db.rows[-1]
    assert (row["error"], row["error_code"]) == (
        "Model 'nope' is not being served.", "model_not_found")
    assert len(row["requested_model"]) == 256           # bounded


@pytest.mark.asyncio
async def test_a_lora_name_that_already_means_something_is_refused():
    fleet = Fleet({"instance": "i-a"},
                  {"instance": "i-b", "model_id": "other/model"})
    fleet.gateway.save_config({"aliases": {"manifold/coder": {
        "targets": [BASE]}}})
    path = "/data/outputs/x"
    for name, needle in (("manifold-ok", None),
                         ("i-b", "instance id"),
                         ("other-taken", None)):
        if needle is None:
            continue
    taken = {
        "i-b": "instance id",                       # rule 1 would shadow it
        BASE.replace("/", "-"): None,               # fine: not a served name
    }
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.lora("load", "i-a", name="i-b", path=path)
    assert (exc.value.status, exc.value.code) == (409, "lora_name_taken")
    assert "instance id" in exc.value.message
    # Another server's model name: requests would be split between two
    # different models.
    fleet.registry[1].model_id = "taken"
    fleet.mocks["i-b"].model_id = "taken"
    fleet.gateway._views.clear()
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.lora("load", "i-a", name="taken", path=path)
    assert exc.value.code == "lora_name_taken" and "i-b:8000" in \
        exc.value.message
    # An alias: an operator must not take over a name an admin set.
    fleet.db.prefs["gateway"]["aliases"]["team-coder"] = {
        "targets": [BASE], "allow_paid": False}
    with pytest.raises(RouteError) as exc:
        await fleet.gateway.lora("load", "i-a", name="team-coder", path=path)
    assert "alias" in exc.value.message
    assert fleet.mocks["i-a"].lora_calls == []      # nothing was sent
    # A free name loads.
    out = await fleet.gateway.lora("load", "i-a", name="coder", path=path)
    assert out["lora_name"] == "coder"


@pytest.mark.asyncio
async def test_a_lora_call_with_an_unknown_outcome_still_drops_the_cache():
    fleet = Fleet({})
    forgotten = []
    fleet.gateway._invalidate = forgotten.append

    async def times_out(port, name, path, *, engine="vllm"):
        raise ModelClientError("LoRA load failed: ReadTimeout")

    fleet.mocks["i-a"].load_lora_adapter = times_out
    with pytest.raises(RouteError):
        await fleet.gateway.lora("load", "i-a", name="coder",
                                 path="/data/outputs/coder")
    assert forgotten == ["t-i-a-8000"]      # it may have loaded anyway


def test_a_ttl_of_zero_means_nothing_is_stored_and_says_so():
    fleet = Fleet({}, tunables=GatewayTunables(response_ttl_hours=0))
    messages = [{"role": "user", "content": "hi"}]
    assert fleet.gateway.can_store(messages) is False
    assert fleet.gateway.store_conversation("r", "a", BASE, messages) is False
    assert fleet.db.responses == {}
