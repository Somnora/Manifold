"""Phase 117: scale-from-zero model aliases (autowake.py).

The feature lets an API request cause a launch, so most of this file is
about what it must NOT do: wake while disabled, wake an alias nobody
pinned, get around a launch guard, launch twice, or forget a machine.
Everything runs against mocks (MockLambdaClient, FixtureInspector,
MockModelClient): zero network, zero spend.
"""

import asyncio
import threading
import time
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from app import autowake
from app.autowake import (
    AliasBusy,
    Autowake,
    AutowakeConfigError,
    WakeRefused,
    cooldown_left,
    decide,
    validate_alias,
    wake_purpose,
    wake_stage,
    wake_tag,
)
from app.config import (
    AutopilotSettings,
    GatewaySettings,
    Guardrails,
    LaunchPolicy,
    load_settings,
)
from app.db import Database
from app.gateway_router import Endpoint, RouteError
from app.hf_lookup import FixtureInspector
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.model_client import MockModelClient
from app.orchestrator import Orchestrator
from app.sidecar_client import MockSidecarClient
from app.storage import MockStorage
from tests.conftest import launch_calls, make_settings, mock_connect_fn
from tests.test_auto_manage import _fast
from tests.test_launch import capacity_error
from tests.test_model_deploy import write_policy

MODEL = "Qwen/Qwen3-8B"
NAME = "manifold/coder"
ALIAS = {"name": NAME, "model_id": MODEL, "provider": "lambda",
         "instance_type": "gpu_1x_h100_pcie", "region": "us-west-1",
         "max_active_seconds": 3600, "idle_timeout_seconds": 600}
CHAT = {"model": NAME, "messages": [{"role": "user", "content": "hi"}]}
MESSAGES = {"model": NAME, "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}]}
RESPONSES = {"model": NAME, "input": "hi"}
PROTOCOLS = [("/v1/chat/completions", CHAT), ("/v1/messages", MESSAGES),
             ("/v1/responses", RESPONSES)]

ON = GatewaySettings(autowake_enabled=True, autowake_poll_seconds=0.03)
OWNER = "owner-token-for-tests"


def make_app(tmp_path, *, gateway=ON, lambda_client=None, policy=None,
             guardrails=None, api_token="", **overrides):
    settings = _fast(
        tmp_path, gateway=gateway, api_token=api_token,
        guardrails=guardrails or Guardrails(
            max_concurrent_instances=2, max_hourly_spend_usd=40.0),
        **overrides)
    model = MockModelClient()
    app = create_app(
        settings,
        lambda_client=lambda_client or MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(unpersisted=[]),
        model_client_factory=lambda conn: model,
        notification_sender=lambda title, body: None,
        custom_templates_dir=tmp_path / "custom-templates",
        research_keys_path=tmp_path / "research-keys.env",
        env_path=tmp_path / ".env",
        hf_inspect_fn=FixtureInspector().inspect,
        policy=policy,
    )
    return app


def ungate(client) -> None:
    """Switch off the launch approval gate (Settings). It is ON by
    default, so by default every wake waits for a person."""
    resp = client.put("/preferences", json={"approvals": {
        "launch_gpu": False}})
    assert resp.status_code == 200, resp.text


def save(client, **changes) -> dict:
    resp = client.post("/gateway/autowake-aliases",
                       json={**ALIAS, **changes})
    assert resp.status_code == 200, resp.text
    return resp.json()["alias"]


def alias_row(client, name=NAME) -> dict:
    rows = client.get("/gateway/autowake-aliases").json()["aliases"]
    return next(r for r in rows if r["name"] == name)


def wait_state(client, state, name=NAME, timeout=8.0) -> dict:
    deadline = time.monotonic() + timeout
    row = alias_row(client, name)
    while time.monotonic() < deadline:
        row = alias_row(client, name)
        if row["state"] == state:
            return row
        time.sleep(0.02)
    raise AssertionError(f"alias stuck at {row}")


def db_of(client) -> Database:
    return client.app.state.orchestrator.db


def counts(client) -> tuple[int, int]:
    db = db_of(client)
    return (db._execute("SELECT COUNT(*) AS n FROM launches").fetchone()["n"],
            db._execute("SELECT COUNT(*) AS n FROM tasks").fetchone()["n"])


def audit(client, action) -> list[str]:
    rows = db_of(client)._execute(
        "SELECT detail FROM audit_log WHERE action = ? ORDER BY id",
        (action,)).fetchall()
    return [r["detail"] for r in rows]


def status_of(resp) -> dict:
    """The structured autowake status, from either error envelope."""
    return resp.json()["error"]["autowake"]


# =============================================================================
# configuration (pure)
# =============================================================================

BOUNDS = dict(providers=["lambda", "gcp", "shadeform"],
              idle_bounds=(300.0, 14400.0),
              active_bounds=(300.0, 2_592_000.0))


def test_a_complete_alias_validates_and_stores_only_what_was_given():
    alias = validate_alias(dict(ALIAS), **BOUNDS)
    assert alias == {**ALIAS, "max_active_seconds": 3600.0,
                     "idle_timeout_seconds": 600.0, "filesystem": "",
                     "max_lifetime_seconds": None,
                     "require_approval": False, "options": {}}


@pytest.mark.parametrize("field", autowake.REQUIRED_FIELDS)
def test_every_launch_field_must_be_pinned(field):
    raw = dict(ALIAS)
    del raw[field]
    with pytest.raises(AutowakeConfigError, match=field):
        validate_alias(raw, **BOUNDS)
    with pytest.raises(AutowakeConfigError, match=field):
        validate_alias({**ALIAS, field: None}, **BOUNDS)


@pytest.mark.parametrize("change, says", [
    ({"provider": "all"}, "unknown provider"),
    ({"provider": "nowhere"}, "unknown provider"),
    ({"idle_timeout_seconds": 5}, "idle_timeout_seconds"),      # not clamped
    ({"idle_timeout_seconds": 999_999}, "idle_timeout_seconds"),
    ({"max_active_seconds": 10}, "max_active_seconds"),
    ({"max_active_seconds": "3600"}, "max_active_seconds"),
    ({"max_active_seconds": True}, "max_active_seconds"),
    ({"max_active_seconds": 400, "idle_timeout_seconds": 600}, "never fire"),
    ({"name": "local:thing"}, "may not start with"),
    ({"name": "has space"}, "alias name"),
    ({"name": MODEL}, "different name"),
    ({"require_approval": "no"}, "require_approval"),
    ({"options": {"allow_remote_code": True}}, "unknown option"),
    ({"options": []}, "options"),
    ({"surprise": 1}, "unknown field"),
    ({"model_id": f"https://huggingface.co/{MODEL}"}, f"a link.*Write {MODEL}"),
])
def test_bad_aliases_are_refused_with_the_reason(change, says):
    with pytest.raises(AutowakeConfigError, match=says):
        validate_alias({**ALIAS, **change}, **BOUNDS)


def test_a_name_cannot_be_both_kinds_of_alias():
    with pytest.raises(AutowakeConfigError, match="already a model alias"):
        validate_alias(dict(ALIAS), taken_names=[NAME], **BOUNDS)


def test_the_wake_tag_is_in_the_purpose_and_fits_the_column():
    long_name = "a" * 128
    purpose = wake_purpose({"name": long_name}, "abc123def456")
    assert wake_tag("abc123def456") in purpose and len(purpose) <= 200


# -- config.yaml ---------------------------------------------------------------


def _loaded(tmp_path, text: str):
    config = tmp_path / "config.yaml"
    config.write_text(text)
    return load_settings(config_path=config, env_path=tmp_path / ".env")


def test_autowake_is_off_unless_config_says_true(tmp_path):
    assert GatewaySettings().autowake_enabled is False
    assert _loaded(tmp_path, "gateway: {}\n").gateway.autowake_enabled is False
    # Only a real YAML true switches it on; a string or a number does not.
    for value in ('"true"', '"yes"', "1", "enabled"):
        loaded = _loaded(tmp_path, f"gateway:\n  autowake_enabled: {value}\n")
        assert loaded.gateway.autowake_enabled is False, value
    assert _loaded(
        tmp_path, "gateway:\n  autowake_enabled: true\n"
    ).gateway.autowake_enabled is True


def test_the_shipped_config_ships_it_off():
    from pathlib import Path
    import yaml
    shipped = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "config.yaml").read_text())
    assert shipped["gateway"]["autowake_enabled"] is False


def test_wait_seconds_is_capped_and_the_cooldown_has_a_floor(tmp_path):
    loaded = _loaded(tmp_path, "gateway:\n  autowake_wait_seconds: 600\n"
                               "  autowake_refusal_cooldown_seconds: 0\n")
    assert loaded.gateway.autowake_wait_seconds == 45.0
    assert loaded.gateway.autowake_refusal_cooldown_seconds == 30.0


# =============================================================================
# the state machine (pure)
# =============================================================================

T0 = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)


def row(**changes) -> dict:
    base = {"name": NAME, "model_id": MODEL, "state": "waking",
            "wake_id": "w1", "approval_id": None, "launch_id": "L1",
            "task_id": "T1", "instance_id": None}
    return {**base, **changes}


def judge(r, *, launch=None, task=None, ready=None, approval=None,
          in_flight=False, enabled=True, now=T0, timeout=600.0):
    return decide(r, launch=launch, task=task, ready=ready,
                  approval=approval, in_flight=in_flight, enabled=enabled,
                  now=now, approval_timeout_seconds=timeout)


BOOTING = {"id": "L1", "status": "booting", "lambda_instance_id": "i-1"}
ACTIVE = {"id": "L1", "status": "active", "lambda_instance_id": "i-1"}
GONE = {"id": "L1", "status": "terminated", "lambda_instance_id": "i-1"}
FAILED = {"id": "L1", "status": "failed", "error": "no capacity",
          "lambda_instance_id": None}
RUNNING = {"id": "T1", "status": "running"}
CRASHED = {"id": "T1", "status": "failed", "error": "CUDA out of memory"}


def test_stages():
    assert wake_stage(row(approval_id="a1"), None) == "awaiting_approval"
    assert wake_stage(row(launch_id=None), None) == "provisioning"
    assert wake_stage(row(), BOOTING) == "provisioning"
    assert wake_stage(row(), ACTIVE) == "loading_model"


def test_waking_follows_its_launch_and_task():
    # Booting: learn the instance id, nothing else.
    d = judge(row(), launch=BOOTING, task={"id": "T1", "status": "queued"})
    assert d.fields == {"instance_id": "i-1"}
    # Active but the server is not answering (or was not asked): waking.
    assert judge(row(instance_id="i-1"), launch=ACTIVE, task=RUNNING,
                 ready=False).action == "none"
    assert judge(row(instance_id="i-1"), launch=ACTIVE, task=RUNNING,
                 ready=None).action == "none"
    # Answering: awake.
    d = judge(row(), launch=ACTIVE, task=RUNNING, ready=True)
    assert d.fields["state"] == "awake" and d.fields["instance_id"] == "i-1"
    assert d.audit[0] == "autowake_awake"


def test_a_failed_launch_puts_the_alias_to_sleep_with_the_reason():
    d = judge(row(), launch=FAILED, task={"id": "T1", "status": "queued"})
    assert d.fields["state"] == "sleeping"
    assert d.fields["launch_id"] is None and d.fields["task_id"] is None
    assert "no capacity" in d.fields["last_refusal"]
    assert d.fields["last_refusal_code"] == "launch_failed"


def test_a_dead_server_on_a_live_box_keeps_the_launch_and_blocks_a_rewake():
    for r in (row(), row(state="awake")):
        d = judge(r, launch=ACTIVE, task=CRASHED, ready=False)
        assert d.fields["state"] == "sleeping"
        # launch_id is NOT cleared: while it is set the row cannot be
        # claimed, so a crashing server cannot stack up machines.
        assert "launch_id" not in d.fields
        assert "CUDA out of memory" in d.fields["last_refusal"]
        assert d.fields["last_refusal_code"] == "server_failed"
    # ... and it is released when that machine is gone.
    stranded = row(state="sleeping", task_id=None)
    assert judge(stranded, launch=ACTIVE).action == "none"
    assert judge(stranded, launch=GONE).fields == {
        "launch_id": None, "instance_id": None}


FAILED_UP = {"id": "L1", "status": "failed", "lambda_instance_id": "i-1",
             "error": "instance i-1 did not become active within 2400s; it "
                      "may still be running and billing; check the "
                      "dashboard and terminate it if unwanted.",
             "terminated_at": None, "resolved_at": None}


def test_a_failed_launch_whose_machine_may_be_up_blocks_a_rewake():
    """A boot or provisioning timeout fails the launch WITHOUT stopping the
    box. Clearing the alias's launch then let the next request (after the
    cooldown) launch a second machine on top of the first, and so on up to
    the concurrency limit. The launch id now stays, like a dead server's."""
    for r in (row(), row(state="awake")):
        d = judge(r, launch=FAILED_UP, task={"id": "T1", "status": "queued"})
        assert d.fields["state"] == "sleeping"
        assert "launch_id" not in d.fields            # still blocks a claim
        assert d.fields["instance_id"] == "i-1"
        assert d.fields["last_refusal_code"] == "launch_failed_instance_up"
        assert "may still be running and cost money" in d.fields["last_refusal"]
    held = row(state="sleeping", task_id=None, instance_id="i-1")
    assert judge(held, launch=FAILED_UP).action == "none"
    # Released once the reconcile sweep records the machine gone, whether
    # it watched it stop or found it missing.
    for gone in ({"terminated_at": "2026-12-10T12:05:00+00:00"},
                 {"resolved_at": "2026-12-10T12:05:00+00:00"}):
        assert judge(held, launch={**FAILED_UP, **gone}).fields == {
            "launch_id": None, "instance_id": None}
    # Not transient: retrying cannot help until that machine is gone.
    refusal = autowake.refused_error(
        {"name": NAME, "state": "sleeping", "last_refusal": "x",
         "last_refusal_code": "launch_failed_instance_up"}, retry_in=100)
    assert refusal.retry_after is None


def test_a_launch_whose_create_outcome_is_unknown_blocks_a_rewake():
    """Review, round two. A create that timed out (or that the cloud
    failed in the middle of) fails the launch with NO instance id, and the
    machine may exist all the same. It used to release the alias under
    the transient code launch_failed, so the next request after the
    cooldown launched a second machine while the first booted and
    billed."""
    unknown = {"id": "L1", "status": "failed", "lambda_instance_id": None,
               "error": "the create call ended in ReadTimeout",
               "create_unconfirmed_at": "2026-12-10T12:00:00+00:00",
               "create_unconfirmed_name": "serve-Qwen3-8B"}
    for r in (row(), row(state="awake")):
        d = judge(r, launch=unknown, task={"id": "T1", "status": "failed"})
        assert d.fields["state"] == "sleeping"
        assert "launch_id" not in d.fields            # still blocks a claim
        assert d.fields["instance_id"] is None
        assert d.fields["last_refusal_code"] == "launch_outcome_unknown"
    held = row(state="sleeping", task_id=None, instance_id=None)
    assert judge(held, launch=unknown).action == "none"
    # Released once the sweep has settled it: nothing appeared...
    assert judge(held, launch={
        **unknown, "resolved_at": "2026-12-10T12:05:00+00:00"}).fields == {
        "launch_id": None, "instance_id": None}
    # ...or a machine did, and is now the launch's (the ordinary rule):
    # still held, and the alias now names it.
    found = {**unknown, "lambda_instance_id": "i-9"}
    assert judge(held, launch=found).fields == {"instance_id": "i-9"}
    assert judge({**held, "instance_id": "i-9"},
                 launch=found).action == "none"
    # A failed launch that never reached the cloud still releases at once.
    plain = {**unknown, "create_unconfirmed_at": None}
    assert judge(held, launch=plain).fields["launch_id"] is None
    refusal = autowake.refused_error(
        {"name": NAME, "state": "sleeping", "last_refusal": "x",
         "last_refusal_code": "launch_outcome_unknown"}, retry_in=100)
    assert refusal.retry_after is None


def test_awake_sleeps_when_its_instance_is_gone():
    d = judge(row(state="awake"), launch=GONE, task=RUNNING)
    assert d.fields["state"] == "sleeping" and d.fields["launch_id"] is None
    assert "last_refusal" not in d.fields           # a normal sleep
    assert d.audit[0] == "autowake_sleep"
    assert judge(row(state="awake"), launch=ACTIVE, task=RUNNING,
                 ready=False).action == "none"


def test_approval_decisions():
    waiting = row(approval_id="a1", launch_id=None, task_id=None)
    pending = {"status": "pending", "created_at": T0.isoformat()}
    assert judge(waiting, approval=pending).action == "none"
    assert judge(waiting, approval={"status": "approved"}).action == "launch"
    d = judge(waiting, approval={"status": "denied"})
    assert d.fields["state"] == "sleeping"
    assert d.fields["last_refusal_code"] == "approval_denied"
    late = judge(waiting, approval=pending, now=T0 + timedelta(seconds=601))
    assert late.action == "expire"
    assert late.fields["last_refusal_code"] == "approval_expired"
    # An approval row that vanished is a refusal, never a go-ahead.
    assert judge(waiting, approval=None).fields["state"] == "sleeping"
    # Autowake switched off while waiting: an approval does not launch.
    off = judge(waiting, approval={"status": "approved"}, enabled=False)
    assert off.action == "expire" and off.fields["state"] == "sleeping"


def test_a_wake_in_flight_is_left_alone_and_an_orphaned_one_is_recovered():
    mid = row(launch_id=None, task_id=None)
    assert judge(mid, in_flight=True).action == "none"
    assert judge(mid, in_flight=False).action == "recover"


def test_cooldown():
    refused = {"last_refusal": "no", "last_refusal_at": T0.isoformat()}
    assert cooldown_left(refused, T0 + timedelta(seconds=100), 300) == 200
    assert cooldown_left(refused, T0 + timedelta(seconds=301), 300) == 0
    assert cooldown_left({"last_refusal": None}, T0, 300) == 0
    # A timestamp that cannot be read does not open the gate.
    assert cooldown_left({"last_refusal": "no", "last_refusal_at": "?"},
                         T0, 300) == 300


# =============================================================================
# disabled by default
# =============================================================================


def test_disabled_by_default_wakes_nothing(tmp_path):
    with TestClient(make_app(tmp_path, gateway=GatewaySettings())) as client:
        ungate(client)
        assert client.get("/gateway/autowake-aliases").json()["enabled"] \
            is False
        save(client)                 # configuring is allowed; waking is not
        before = counts(client)
        for path, body in PROTOCOLS:
            resp = client.post(path, json=body)
            assert resp.status_code == 503, resp.text
            error = resp.json()["error"]
            assert "autowake is disabled" in error["message"]
            assert error["autowake"] == {
                "alias": NAME, "state": "sleeping", "enabled": False}
            assert "retry-after" not in resp.headers
        assert counts(client) == before == (0, 0)
        assert client.get("/approvals/pending").json()["approvals"] == []
        assert alias_row(client)["state"] == "sleeping"
        assert audit(client, "autowake_wake") == []
        row = client.get("/gateway/metrics").json()["requests"][0]
        assert row["error_code"] == "autowake_disabled"


# =============================================================================
# the wake: 503 shape, single flight, routing once awake
# =============================================================================


@pytest.mark.parametrize("path, body", PROTOCOLS)
def test_a_sleeping_alias_answers_503_waking_in_the_clients_envelope(
        tmp_path, path, body):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        resp = client.post(path, json=body)
        assert resp.status_code == 503, resp.text
        assert resp.headers["retry-after"] == "30"
        payload = resp.json()
        status = payload["error"]["autowake"]
        assert set(status) == {"alias", "state", "stage", "instance_id",
                               "eta_note"}
        assert status["alias"] == NAME and status["state"] == "waking"
        assert status["stage"] in ("provisioning", "loading_model")
        assert status["eta_note"] and "estimate" in status["eta_note"]
        if path == "/v1/messages":
            assert payload["type"] == "error"
            assert payload["error"]["type"] == "overloaded_error"
            assert payload["request_id"].startswith("req_")
        else:
            assert payload["error"]["code"] == "model_waking"
            assert payload["error"]["type"] == "api_error"
        assert counts(client) == (1, 1)
        # While waking, another request gets the same answer, starts nothing.
        again = client.post(path, json=body)
        if again.status_code == 503:
            assert status_of(again)["state"] == "waking"
        assert counts(client) == (1, 1)
        # Once the server answers, the alias routes like any model.
        awake = wait_state(client, "awake")
        ok = client.post(path, json=body)
        assert ok.status_code == 200, ok.text
        log = client.get("/gateway/metrics").json()["requests"][0]
        assert log["requested_model"] == NAME
        assert log["resolved_model"] == MODEL
        assert log["instance_id"] == awake["instance_id"]
        assert counts(client) == (1, 1)


def test_the_wake_is_the_guarded_deploy_with_everything_pinned(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        row = wait_state(client, "awake")
        launch = client.get(f"/launches/{row['launch_id']}").json()
        assert launch["requested_type"] == launch["launched_type"] \
            == "gpu_1x_h100_pcie"
        assert launch["region"] == "us-west-1"
        assert launch["provider"] == "lambda"
        assert launch["max_active_seconds"] == 3600
        assert launch["idle_timeout_seconds"] == 600
        assert launch["purpose"].startswith(f"autowake alias {NAME} [wake ")
        assert launch["created_by"] == "api"       # whoever saved the alias
        task = client.get(f"/tasks/{row['task_id']}").json()
        assert task["target_launch_id"] == launch["id"]
        assert task["template"] == "vllm-serve"
        # The same audit trail as a deploy made by hand, plus the wake's.
        assert len(audit(client, "model_deploy")) == 1
        assert len(audit(client, "autowake_wake")) == 1
        assert len(audit(client, "autowake_launch")) == 1
        assert len(audit(client, "autowake_awake")) == 1


def test_concurrent_requests_start_exactly_one_launch(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        results: list = []
        barrier = threading.Barrier(12)

        def ask(path, body):
            barrier.wait()
            results.append(client.post(path, json=body))

        threads = [threading.Thread(target=ask, args=PROTOCOLS[i % 3])
                   for i in range(12)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 12
        for resp in results:
            # Either "waking" or, for a straggler, the model's answer.
            assert resp.status_code in (503, 200), resp.text
            if resp.status_code == 503:
                assert status_of(resp)["state"] == "waking"
                assert resp.headers["retry-after"] == "30"
        assert counts(client) == (1, 1)
        assert len(audit(client, "autowake_wake")) == 1
        wait_state(client, "awake")
        assert counts(client) == (1, 1)


def test_only_chat_requests_wake(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        resp = client.post("/v1/embeddings", json={"model": NAME,
                                                   "input": "x"})
        assert resp.status_code == 503, resp.text
        assert "asleep" in resp.json()["error"]["message"]
        assert resp.json()["error"]["autowake"]["state"] == "sleeping"
        # count_tokens falls back to its own estimate when nothing can
        # count for it; either way it starts no machine.
        resp = client.post("/v1/messages/count_tokens", json=MESSAGES)
        assert resp.status_code in (200, 503), resp.text
        assert counts(client) == (0, 0)
        assert audit(client, "autowake_wake") == []
        assert alias_row(client)["state"] == "sleeping"
        # Listing models never wakes one either.
        assert client.get("/v1/models").status_code == 200
        assert counts(client) == (0, 0)


def test_a_model_already_served_is_used_instead_of_waking(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        deploy = client.post("/models/deploy", json={
            "model_id": MODEL, "purpose": "by hand", "auto_launch": True})
        assert deploy.status_code == 202, deploy.text
        by_name = {"model": MODEL, "messages": CHAT["messages"]}
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and client.post(
                "/v1/chat/completions", json=by_name).status_code != 200:
            time.sleep(0.05)
        save(client)
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 200, resp.text
        assert audit(client, "autowake_wake") == []
        assert counts(client) == (1, 1)             # the hand-made one only
        assert alias_row(client)["state"] == "sleeping"


# =============================================================================
# the guards
# =============================================================================


def test_policy_refusal_launches_nothing_and_returns_the_reason(tmp_path):
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_instance_types: [gpu_1x_a10]\n")
    with TestClient(make_app(tmp_path, policy=policy)) as client:
        ungate(client)
        save(client)                       # pins gpu_1x_h100_pcie
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503, resp.text
        error = resp.json()["error"]
        assert error["code"] == "autowake_refused"
        assert "policy" in error["message"]
        assert error["autowake"]["state"] == "sleeping"
        assert "policy" in error["autowake"]["refusal"]
        # A policy denial cannot fix itself: no Retry-After.
        assert "retry-after" not in resp.headers
        assert counts(client) == (0, 0)
        row = alias_row(client)
        assert row["state"] == "sleeping" and row["launch_id"] is None
        assert "policy" in row["last_refusal"]["reason"]
        # Retrying does not ask the guard again inside the cooldown.
        for path, body in PROTOCOLS * 3:
            again = client.post(path, json=body)
            assert again.status_code == 503
            assert status_of(again)["refusal_code"] == \
                row["last_refusal"]["code"]
        assert len(audit(client, "autowake_wake")) == 1
        assert len(audit(client, "autowake_refused")) == 1
        assert counts(client) == (0, 0)


def test_a_wake_is_judged_under_the_savers_role_whoever_asks(tmp_path):
    """A rule for the OPERATOR role, on an alias an operator saved, woken
    by the owner's request. The wake is judged under the operator's role,
    so it is refused and nothing is launched. The planner judges the same
    role as request_launch, so the refusal comes from the planner, before
    any launch row exists (it used to judge the requester and miss it,
    leaving only request_launch to catch it)."""
    policy = write_policy(tmp_path, "roles:\n  operator:\n"
                          "    allowed_instance_types: [gpu_1x_a10]\n")
    app = make_app(tmp_path, policy=policy, api_token=OWNER)
    with TestClient(app, headers={
            "Authorization": f"Bearer {OWNER}"}) as owner:
        ungate(owner)
        token = owner.post("/principals", json={
            "name": "worker", "role": "operator"}).json()["token"]
        resp = owner.post("/gateway/autowake-aliases", json=ALIAS,
                          headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 200, resp.text
        resp = owner.post("/v1/messages", json=MESSAGES)   # the owner asks
        assert resp.status_code == 503, resp.text
        status = status_of(resp)
        assert status["refusal_code"] == "plan"
        assert "role 'operator'" in status["refusal"]
        assert "retry-after" not in resp.headers
        assert counts(owner) == (0, 0)
        assert alias_row(owner)["state"] == "sleeping"


def test_a_wake_the_saver_may_make_is_not_refused_for_the_asker(tmp_path):
    """The other direction (review, round two). The owner saves an alias
    pinned to a type the OPERATOR role may not launch, and an operator's
    request wakes it. The wake is the owner's launch, so it goes ahead.
    The planner used to judge policy for whoever sent the request: it
    refused with code "plan", and the stored refusal then answered every
    caller, the owner included, for the whole cooldown."""
    policy = write_policy(tmp_path, "roles:\n  operator:\n"
                          "    allowed_instance_types: [gpu_1x_a10]\n")
    app = make_app(tmp_path, policy=policy, api_token=OWNER)
    with TestClient(app, headers={
            "Authorization": f"Bearer {OWNER}"}) as owner:
        ungate(owner)
        token = owner.post("/principals", json={
            "name": "worker", "role": "operator"}).json()["token"]
        save(owner)                                    # the owner saves
        resp = owner.post("/v1/chat/completions", json=CHAT,
                          headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 503, resp.text
        assert status_of(resp)["state"] == "waking", status_of(resp)
        row = wait_state(owner, "awake")
        launch = owner.get(f"/launches/{row['launch_id']}").json()
        assert launch["created_by"] == "owner"
        assert launch["requested_type"] == ALIAS["instance_type"]


def test_a_policy_that_requires_a_lifetime_is_met_by_pinning_one(tmp_path):
    policy = write_policy(tmp_path, "launch:\n  require_max_lifetime: true\n")
    with TestClient(make_app(tmp_path, policy=policy)) as client:
        ungate(client)
        save(client)                                 # no lifetime pinned
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["state"] == "sleeping"
        assert counts(client) == (0, 0)
        save(client, max_lifetime_seconds=7200)      # also clears the refusal
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["state"] == "waking"
        row = wait_state(client, "awake")
        launch = client.get(f"/launches/{row['launch_id']}").json()
        assert launch["max_lifetime_seconds"] == 7200


@pytest.mark.parametrize("asks", [False, True])
def test_budget_refusal_launches_nothing_and_returns_the_reason(tmp_path, asks):
    """Nor is a person asked first (Phase 329)."""
    tight = Guardrails(max_concurrent_instances=2, max_hourly_spend_usd=0.5)
    with TestClient(make_app(tmp_path, guardrails=tight)) as client:
        if not asks:
            ungate(client)
        save(client)
        resp = client.post("/v1/responses", json=RESPONSES)
        assert resp.status_code == 503, resp.text
        status = status_of(resp)
        assert status["refusal_code"] == "budget"
        assert "$" in status["refusal"]
        # A budget refusal can clear (something else stops): Retry-After
        # is the cooldown, the earliest another attempt will be made.
        assert 1 <= int(resp.headers["retry-after"]) <= 300
        assert counts(client) == (0, 0)
        assert alias_row(client)["state"] == "sleeping"
        assert len(audit(client, "autowake_refused")) == 1
        assert audit(client, "approval_requested") == []


def test_concurrency_refusal_launches_nothing(tmp_path):
    one = Guardrails(max_concurrent_instances=1, max_hourly_spend_usd=40.0)
    with TestClient(make_app(tmp_path, guardrails=one)) as client:
        ungate(client)
        busy = client.post("/instances", json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": ""})
        assert busy.status_code == 202, busy.text
        save(client)
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503, resp.text
        assert status_of(resp)["refusal_code"] == "concurrency"
        assert counts(client) == (1, 0)             # the box made by hand
        assert alias_row(client)["state"] == "sleeping"


def test_a_refused_alias_may_try_again_after_the_cooldown(tmp_path):
    tight = Guardrails(max_concurrent_instances=2, max_hourly_spend_usd=0.5)
    with TestClient(make_app(tmp_path, guardrails=tight)) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        client.post("/v1/chat/completions", json=CHAT)
        assert len(audit(client, "autowake_wake")) == 1
        # Age the refusal past the cooldown: one more question, no more.
        old = (datetime.now(timezone.utc) - timedelta(seconds=301)).isoformat()
        db_of(client)._execute(
            "UPDATE autowake_aliases SET last_refusal_at = ?", (old,))
        client.post("/v1/chat/completions", json=CHAT)
        client.post("/v1/chat/completions", json=CHAT)
        assert len(audit(client, "autowake_wake")) == 2
        assert counts(client) == (0, 0)


def test_a_failed_boot_that_left_its_machine_up_is_not_woken_around(
        tmp_path):
    """The whole path: the instance never finishes booting, the boot
    timeout fails the launch and leaves the box billing, and the cooldown
    passes. The next request must NOT launch a second machine."""
    from app.config import LaunchPolicy
    never_boots = MockLambdaClient(polls_until_active=10**9)
    gateway = GatewaySettings(autowake_enabled=True,
                              autowake_poll_seconds=0.03,
                              autowake_refusal_cooldown_seconds=0.2)
    app = make_app(
        tmp_path, gateway=gateway, lambda_client=never_boots,
        guardrails=Guardrails(max_concurrent_instances=3,
                              max_hourly_spend_usd=400.0),
        launch=LaunchPolicy(max_attempts=1, backoff_base_seconds=0,
                            backoff_max_seconds=0, boot_timeout_seconds=0.1,
                            boot_poll_seconds=0.02))
    with TestClient(app) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        deadline = time.monotonic() + 8
        row = alias_row(client)
        while time.monotonic() < deadline and "last_refusal" not in row:
            time.sleep(0.02)
            row = alias_row(client)
        assert row["state"] == "sleeping"
        assert row["last_refusal"]["code"] == "launch_failed_instance_up"
        assert row["launch_id"] and row["instance_id"]
        time.sleep(0.3)                          # past the cooldown
        for path, body in PROTOCOLS:
            resp = client.post(path, json=body)
            assert resp.status_code == 503, resp.text
            assert status_of(resp)["refusal_code"] == \
                "launch_failed_instance_up"
            assert "retry-after" not in resp.headers
        assert len(never_boots.launch_calls) == 1
        assert len(never_boots.instances) == 1
        assert len(audit(client, "autowake_wake")) == 1


class CreatesThenLosesTheReply(MockLambdaClient):
    """The real client when Lambda creates the instance and the reply is
    lost: httpx raises ReadTimeout, which LambdaClient._request does not
    catch. Only the first create loses its reply."""

    async def launch_instance(self, **kwargs):
        instance_id = await super().launch_instance(**kwargs)
        if len(self.launch_calls) == 1:
            import httpx
            raise httpx.ReadTimeout("response lost")
        return instance_id


def test_a_create_with_a_lost_reply_does_not_stack_a_second_machine(
        tmp_path):
    """Review, round two, end to end. The first wake's create reaches
    Lambda and the reply is lost, so the launch has no instance id. The
    alias must not launch again after the cooldown: it used to, and two
    machines billed. The next sweep finds the first machine and binds it
    to the launch, which keeps the alias held until that machine is gone."""
    from app.config import LaunchPolicy
    lam = CreatesThenLosesTheReply()
    gateway = GatewaySettings(autowake_enabled=True,
                              autowake_poll_seconds=0.03,
                              autowake_refusal_cooldown_seconds=0.2)
    app = make_app(
        tmp_path, gateway=gateway, lambda_client=lam,
        guardrails=Guardrails(max_concurrent_instances=3,
                              max_hourly_spend_usd=400.0),
        launch=LaunchPolicy(max_attempts=1, backoff_base_seconds=0,
                            backoff_max_seconds=0, boot_timeout_seconds=5,
                            boot_poll_seconds=0.02))
    with TestClient(app) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        deadline = time.monotonic() + 8
        row = alias_row(client)
        while time.monotonic() < deadline and "last_refusal" not in row:
            time.sleep(0.02)
            row = alias_row(client)
        assert row["state"] == "sleeping"
        assert row["last_refusal"]["code"] == "launch_outcome_unknown"
        assert row["launch_id"]
        time.sleep(0.3)                          # past the cooldown
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503, resp.text
        assert status_of(resp)["refusal_code"] == "launch_outcome_unknown"
        assert "retry-after" not in resp.headers
        time.sleep(0.2)
        assert len(lam.launch_calls) == 1
        assert len(audit(client, "autowake_wake")) == 1
        # The sweep (GET /instances runs it) finds the lost machine.
        client.get("/instances")
        (instance_id,) = lam.instances
        launch = client.get(f"/launches/{row['launch_id']}").json()
        assert launch["lambda_instance_id"] == instance_id
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503
        assert status_of(resp)["instance_id"] == instance_id
        assert status_of(resp)["refusal_code"] == "launch_found_late"
        assert len(lam.launch_calls) == 1
        # Its model server was not given up with the launch (Phase 298).
        [task] = client.get("/tasks").json()["tasks"]
        assert task["status"] in ("queued", "running"), task


def test_a_pinned_type_never_falls_back_to_another(tmp_path):
    """config.yaml's fallback types apply to ordinary launches. An alias
    pins one machine; when it has no capacity the wake fails."""
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()] * 10)
    launch = LaunchPolicy(
        max_attempts=2, backoff_base_seconds=0, backoff_max_seconds=0,
        boot_timeout_seconds=5, boot_poll_seconds=0,
        fallback_instance_types=("gpu_1x_a100_sxm4",))
    app = make_app(tmp_path, lambda_client=mock, launch=launch)
    with TestClient(app) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and \
                not alias_row(client).get("last_refusal"):
            time.sleep(0.02)
        row = alias_row(client)
        assert row["state"] == "sleeping"
        assert row["last_refusal"]["code"] == "launch_failed"
        assert {c["instance_type"] for c in mock.launch_calls} == {
            "gpu_1x_h100_pcie"}


async def test_request_launch_still_falls_back_by_default(tmp_path, db):
    settings = make_settings(tmp_path, launch=LaunchPolicy(
        max_attempts=5, backoff_base_seconds=0, backoff_max_seconds=0,
        boot_timeout_seconds=5, boot_poll_seconds=0,
        fallback_instance_types=("gpu_1x_a100_sxm4",)))
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data")
    final = await orch.wait_for_launch(launch["id"])
    assert final["launched_type"] == "gpu_1x_a100_sxm4"
    await orch.shutdown()


def test_an_alias_whose_configurer_was_revoked_does_not_wake(tmp_path):
    app = make_app(tmp_path, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}
    with TestClient(app, headers=headers) as owner:
        ungate(owner)
        minted = owner.post("/principals", json={
            "name": "worker", "role": "operator"}).json()
        worker = {"Authorization": f"Bearer {minted['token']}"}
        resp = owner.post("/gateway/autowake-aliases", json=ALIAS,
                          headers=worker)
        assert resp.status_code == 200, resp.text
        assert resp.json()["alias"]["created_by"] == "worker"
        assert owner.delete("/principals/worker").status_code == 200
        resp = owner.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503, resp.text
        assert status_of(resp)["refusal_code"] == "creator_revoked"
        assert counts(owner) == (0, 0)
        # Saved again by someone current, it wakes under THEIR name.
        save(owner)
        resp = owner.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["state"] == "waking"
        row = wait_state(owner, "awake")
        launch = owner.get(f"/launches/{row['launch_id']}").json()
        assert launch["created_by"] == "owner"


# =============================================================================
# the approval gate
# =============================================================================


def test_the_approval_gate_is_honoured(tmp_path):
    """Settings gates launches by default. A wake then stops at an
    approval card: nothing is launched until a person approves."""
    with TestClient(make_app(tmp_path)) as client:
        save(client)                         # gate left at its default: ON
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503, resp.text
        assert resp.headers["retry-after"] == "30"
        status = status_of(resp)
        assert status["stage"] == "awaiting_approval"
        assert status["instance_id"] is None
        assert "approve" in status["eta_note"]
        assert counts(client) == (0, 0)
        pending = client.get("/approvals/pending").json()["approvals"]
        assert len(pending) == 1
        card = pending[0]
        assert card["action"] == "launch_gpu"
        assert card["args"]["alias"] == NAME
        assert card["args"]["instance_type"] == "gpu_1x_h100_pcie"
        assert card["args"]["hourly_rate_usd"] > 0
        # More requests: the same card, still nothing launched.
        for path, body in PROTOCOLS:
            again = client.post(path, json=body)
            assert status_of(again)["stage"] == "awaiting_approval"
        time.sleep(0.2)                      # several reconciler passes
        assert len(client.get("/approvals/pending").json()["approvals"]) == 1
        assert counts(client) == (0, 0)
        row = alias_row(client)
        assert row["state"] == "waking" and row["stage"] == "awaiting_approval"
        # Approved: the reconciler launches it, once.
        ok = client.post(f"/approvals/{card['id']}", json={"approve": True})
        assert ok.status_code == 200, ok.text
        wait_state(client, "awake")
        assert counts(client) == (1, 1)
        assert client.post("/v1/chat/completions",
                           json=CHAT).status_code == 200


def test_a_denied_wake_launches_nothing(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        card = client.get("/approvals/pending").json()["approvals"][0]
        client.post(f"/approvals/{card['id']}", json={"approve": False})
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503
        status = status_of(resp)
        assert status["state"] == "sleeping"
        assert status["refusal_code"] == "approval_denied"
        assert "retry-after" not in resp.headers
        # ... and the denial is not immediately asked for again.
        client.post("/v1/chat/completions", json=CHAT)
        assert client.get("/approvals/pending").json()["approvals"] == []
        assert counts(client) == (0, 0)


def test_an_unanswered_approval_is_a_denial(tmp_path):
    app = make_app(tmp_path, autopilot=AutopilotSettings(
        approval_timeout_seconds=1.0))
    with TestClient(app) as client:
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        assert len(client.get("/approvals/pending").json()["approvals"]) == 1
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and \
                alias_row(client)["state"] != "sleeping":
            time.sleep(0.05)
        row = alias_row(client)
        assert row["state"] == "sleeping"
        assert row["last_refusal"]["code"] == "approval_expired"
        assert client.get("/approvals/pending").json()["approvals"] == []
        assert counts(client) == (0, 0)


def test_an_alias_can_add_a_gate_settings_does_not_have(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client, require_approval=True)
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["stage"] == "awaiting_approval"
        assert counts(client) == (0, 0)


def test_deleting_an_alias_withdraws_its_pending_approval(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        card = client.get("/approvals/pending").json()["approvals"][0]
        assert client.delete(
            f"/gateway/autowake-aliases/{NAME}").status_code == 200
        assert client.get("/approvals/pending").json()["approvals"] == []
        # Approving the withdrawn card is refused and launches nothing.
        late = client.post(f"/approvals/{card['id']}", json={"approve": True})
        assert late.status_code == 409
        time.sleep(0.15)
        assert counts(client) == (0, 0)


# =============================================================================
# restart mid-wake
# =============================================================================

# A reconciler that never gets round to it: the alias stays exactly as the
# wake left it, which is what a backend stopped mid-wake leaves behind.
SLOW = GatewaySettings(autowake_enabled=True, autowake_poll_seconds=3600)


def test_a_restart_mid_wake_neither_relaunches_nor_forgets(tmp_path):
    mock = MockLambdaClient()
    with TestClient(make_app(tmp_path, lambda_client=mock,
                             gateway=SLOW)) as client:
        ungate(client)
        save(client)
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["state"] == "waking"
        before = alias_row(client)
        assert before["state"] == "waking" and before["launch_id"]
        assert counts(client) == (1, 1)
        assert len(launch_calls(mock)) == 1
    # The backend stops here, mid-wake. A new one starts on the same
    # database and the same cloud.
    assert len(mock.launch_calls) == 1
    with TestClient(make_app(tmp_path, lambda_client=mock)) as client:
        after = alias_row(client)
        assert after["launch_id"] == before["launch_id"]
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code in (503, 200), resp.text
        if resp.status_code == 503:
            assert status_of(resp)["state"] == "waking"
        row = wait_state(client, "awake")
        assert row["launch_id"] == before["launch_id"]
        assert client.post("/v1/chat/completions",
                           json=CHAT).status_code == 200
        assert counts(client) == (1, 1)
    assert len(mock.launch_calls) == 1               # one machine, ever


def test_a_restart_while_awaiting_approval_keeps_the_one_card(tmp_path):
    mock = MockLambdaClient()
    with TestClient(make_app(tmp_path, lambda_client=mock)) as client:
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        card = client.get("/approvals/pending").json()["approvals"][0]
    with TestClient(make_app(tmp_path, lambda_client=mock)) as client:
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["stage"] == "awaiting_approval"
        cards = client.get("/approvals/pending").json()["approvals"]
        assert [c["id"] for c in cards] == [card["id"]]
        client.post(f"/approvals/{card['id']}", json={"approve": True})
        wait_state(client, "awake")
        assert counts(client) == (1, 1)
    assert len(mock.launch_calls) == 1


# -- the narrow windows, with the service on its own -----------------------------


class Harness:
    """Autowake over a real database with a scripted deploy."""

    def __init__(self, tmp_path, *, enabled=True, gated=False,
                 wait_seconds=0.0):
        self.db = Database(str(tmp_path / "autowake.db"))
        self.deploys: list[str] = []
        self.refuse: WakeRefused | None = None
        self.gate: asyncio.Event | None = None     # holds a deploy open
        self.served: list[Endpoint] = []
        self.clock = T0
        self.slept = 0.0
        self.service = self.build(enabled=enabled, gated=gated,
                                  wait_seconds=wait_seconds)

    def build(self, *, enabled=True, gated=False, wait_seconds=0.0):
        return Autowake(
            db=self.db, deploy=self.deploy, endpoints=self.endpoints,
            enabled=enabled, providers=lambda: ["lambda"],
            idle_bounds=(300.0, 14400.0),
            active_bounds=(300.0, 2_592_000.0), gated=lambda: gated,
            wait_seconds=wait_seconds, now=lambda: self.clock,
            sleep=self.sleep)

    async def sleep(self, seconds: float) -> None:
        self.slept += seconds
        await asyncio.sleep(0)

    async def endpoints(self):
        return list(self.served)

    async def deploy(self, alias: dict, wake_id: str) -> dict:
        self.deploys.append(wake_id)
        if self.gate is not None:
            await self.gate.wait()
        if self.refuse is not None:
            raise self.refuse
        launch_id = self.db.create_launch(
            requested_type=alias["instance_type"], region=alias["region"],
            filesystem="", connection_mode="direct-ssh",
            hourly_rate_cents=100, provider=alias["provider"],
            created_by=alias["created_by"],
            purpose=wake_purpose(alias, wake_id))
        task_id = self.db.create_task(
            template="vllm-serve", parameters={"model_id": alias["model_id"]},
            target_launch_id=launch_id)
        return {"launch": self.db.get_launch(launch_id),
                "task": self.db.get_task(task_id)}

    def save(self, **changes) -> None:
        self.service.save(self.service.validate({**ALIAS, **changes}),
                          created_by="owner")

    def row(self) -> dict:
        return self.db.get_autowake_alias(NAME)

    async def ask(self, service=None) -> RouteError | None:
        try:
            await (service or self.service).route(
                NAME, self.served, principal="tester", allow_wake=True)
        except RouteError as err:
            return err
        return None

    def serve(self, *, ready: bool) -> None:
        row = self.row()
        self.db.update_launch(row["launch_id"], status="active",
                              lambda_instance_id="i-1")
        self.db.update_task(row["task_id"], status="running",
                            instance_id="i-1")
        self.served = [Endpoint(
            instance_id="i-1", port=8000, task_id=row["task_id"],
            model_id=MODEL, ready=ready,
            served=((MODEL, None),) if ready else None)]


@pytest.fixture
def harness(tmp_path):
    h = Harness(tmp_path)
    h.save()
    yield h
    h.db.close()


async def test_many_requests_during_the_guard_check_share_one_wake(harness):
    harness.gate = asyncio.Event()
    askers = [asyncio.create_task(harness.ask()) for _ in range(20)]
    await asyncio.sleep(0.05)                # all 20 are now waiting
    assert len(harness.deploys) == 1
    harness.gate.set()
    errors = await asyncio.gather(*askers)
    assert len(harness.deploys) == 1
    assert all(e.status == 503 and e.retry_after == 30 for e in errors)
    assert {e.extra["autowake"]["state"] for e in errors} == {"waking"}
    assert len(harness.db.list_launches()) == 1


async def test_a_refusal_reaches_every_request_that_was_waiting(harness):
    harness.gate = asyncio.Event()
    harness.refuse = WakeRefused("over the hourly spend limit", "budget")
    askers = [asyncio.create_task(harness.ask()) for _ in range(5)]
    await asyncio.sleep(0.05)
    harness.gate.set()
    errors = await asyncio.gather(*askers)
    assert len(harness.deploys) == 1
    for err in errors:
        assert err.code == "autowake_refused"
        assert "over the hourly spend limit" in err.message
        assert err.retry_after == 300
    row = harness.row()
    assert row["state"] == "sleeping" and row["launch_id"] is None
    # Inside the cooldown the guard is not asked again...
    assert (await harness.ask()).code == "autowake_refused"
    assert len(harness.deploys) == 1
    # ... and after it, exactly once more.
    harness.clock = T0 + timedelta(seconds=301)
    harness.refuse = None
    harness.gate = None
    assert (await harness.ask()).code == "model_waking"
    assert len(harness.deploys) == 2


async def test_an_unexpected_error_is_a_refusal_not_a_loop(harness):
    async def boom(alias, wake_id):
        harness.deploys.append(wake_id)
        raise RuntimeError("secret-looking detail that must not be echoed")

    harness.service._deploy = boom
    err = await harness.ask()
    assert err.code == "autowake_refused"
    assert "RuntimeError" in err.message
    assert "secret-looking" not in err.message
    assert "secret-looking" not in harness.row()["last_refusal"]
    await harness.ask()
    assert len(harness.deploys) == 1


async def test_recovery_finds_the_launch_a_restart_left_unrecorded(
        harness, tmp_path):
    """The backend died after the launch was admitted but before its id
    was written on the alias. The wake's tag in the launch's purpose is
    how the next process finds it instead of launching another."""
    assert (await harness.ask()).code == "model_waking"
    row = harness.row()
    launch_id, task_id = row["launch_id"], row["task_id"]
    harness.db.update_autowake_alias(NAME, row["wake_id"], launch_id=None,
                                     task_id=None)
    restarted = harness.build()              # no flights in memory
    err = await harness.ask(restarted)
    assert err.code == "model_waking"
    assert len(harness.deploys) == 1         # NOT launched again
    row = harness.row()
    assert (row["launch_id"], row["task_id"]) == (launch_id, task_id)
    assert len(harness.db.list_launches()) == 1


async def test_recovery_with_nothing_launched_goes_back_to_sleep(harness):
    """The backend died after claiming the wake and before launching.
    Nothing exists to find, so the alias sleeps, and the next request is
    an ordinary first wake."""
    assert harness.db.claim_autowake_wake(NAME, "deadbeef0000", "tester")
    restarted = harness.build()
    assert restarted.reconcile(NAME)["state"] == "sleeping"
    assert harness.deploys == []
    assert (await harness.ask(restarted)).code == "model_waking"
    assert len(harness.deploys) == 1


async def test_the_claim_is_won_by_exactly_one_caller(harness):
    wins = [harness.db.claim_autowake_wake(NAME, f"w{i}", "t")
            for i in range(10)]
    assert wins.count(True) == 1
    assert harness.row()["wake_id"] == "w0"
    # A stale writer (an older wake) cannot move the row.
    assert not harness.db.update_autowake_alias(NAME, "w7", state="awake")
    assert harness.row()["state"] == "waking"


async def test_a_dead_server_on_a_live_box_is_not_woken_around(harness):
    await harness.ask()
    harness.serve(ready=False)
    row = harness.row()
    harness.db.update_task(row["task_id"], status="failed",
                           error="CUDA out of memory")
    harness.served = []                      # a dead server is not listed
    err = await harness.ask()
    assert err.code == "autowake_refused"
    assert "CUDA out of memory" in err.message and "i-1" in err.message
    harness.clock = T0 + timedelta(hours=2)          # long past the cooldown
    assert (await harness.ask()).code == "autowake_refused"
    assert len(harness.deploys) == 1                 # no second machine
    # Once that machine is gone the alias can wake again.
    harness.db.update_launch(row["launch_id"], status="terminated")
    assert (await harness.ask()).code == "model_waking"
    assert len(harness.deploys) == 2


async def test_a_model_that_never_works_does_not_pay_for_ever(harness):
    """The server crashes at every start, the idle timeout ends the machine,
    and the client keeps asking: that was a machine around the clock
    (Phase 273)."""
    told = []
    harness.service._notify = lambda kind, title, body="", ref=None: told.append(
        (kind, title, body))
    for hour in range(0, 48):
        harness.clock = T0 + timedelta(hours=hour)
        err = await harness.ask()
        row = harness.row()
        if row["state"] == "waking":
            harness.serve(ready=False)
            harness.db.update_task(row["task_id"], status="failed",
                                   error="CUDA out of memory")
            harness.served = []
            await harness.ask()
            harness.db.update_launch(row["launch_id"], status="terminated")
    assert len(harness.deploys) == 2
    assert err.code == "autowake_refused" and err.retry_after is None
    assert err.extra["autowake"]["refusal_code"] == "gave_up"
    assert "CUDA out of memory" in err.message and "save the alias again" in err.message
    [(kind, title, body)] = told                    # once, not at every request
    assert (kind, title) == ("setup_incomplete", f"Model alias {NAME} no longer wakes")
    assert body.startswith("The last 2 wakes each") and "gpu_1x_h100_pcie may still run" in body
    [shown] = harness.service.list()
    assert shown["gave_up"] and shown["last_refusal"]["code"] == "gave_up"
    assert harness.row()["launch_id"] is None       # its machine is gone
    details = [e["detail"] for e in harness.db.list_audit()
               if e["action"] == "autowake_sleep"]
    assert ["can wake again" in d for d in details] == [False, True]    # newest first
    # A person saves it again: it wakes, and has both tries again.
    harness.save()
    assert not harness.service.list()[0]["gave_up"]
    assert (await harness.ask()).code == "model_waking"
    assert len(harness.deploys) == 3 and harness.row()["failed_wakes"] == 0


GONE_FAILED = {**FAILED_UP, "terminated_at": "2026-08-20T12:00:00+00:00"}


@pytest.mark.parametrize("launch, task, state, minutes, count", [
    (FAILED_UP, RUNNING, "waking", None, 2),        # it never got ready
    (GONE_FAILED, RUNNING, "waking", None, 2),      # nor this one, and it is gone
    (GONE, RUNNING, "waking", None, 2),             # its limit ended it while it loaded
    (ACTIVE, CRASHED, "waking", None, 2),
    (ACTIVE, CRASHED, "awake", 3, 2),               # it crashed at the first request
    (ACTIVE, CRASHED, "awake", 600, 0),             # it worked for hours before
    (GONE, RUNNING, "awake", 3, 0),                 # it worked, and was not used
    (FAILED, RUNNING, "waking", None, None)])       # no machine, no money
def test_which_wakes_were_in_vain(launch, task, state, minutes, count):
    at = minutes and (T0 - timedelta(minutes=minutes)).isoformat()
    fields = judge(row(state=state, awake_at=at, failed_wakes=1,
                       idle_timeout_seconds=900.0), launch=launch, task=task).fields
    assert fields["state"] == "sleeping"
    assert fields.get("failed_wakes") == count
    assert (fields.get("last_refusal_code") == "gave_up") == (count == 2)


async def test_disabled_at_the_last_step_launches_nothing(harness):
    """The switch is checked again right before the launch, so an
    approval granted to a backend that now runs with autowake off does
    not launch."""
    gated = harness.build(gated=True)
    assert (await harness.ask(gated)).extra["autowake"]["stage"] == \
        "awaiting_approval"
    approval_id = harness.row()["approval_id"]
    harness.db.decide_approval(approval_id, "approved")
    off = harness.build(enabled=False)
    err = await harness.ask(off)
    assert err.code == "autowake_disabled"
    assert harness.deploys == []
    assert harness.row()["state"] == "sleeping"


async def test_the_launch_step_checks_the_switch_itself(harness):
    """Belt and braces: even if something started the launch step on a
    backend with autowake off, the step refuses before it deploys."""
    assert harness.db.claim_autowake_wake(NAME, "w1", "tester")
    off = harness.build(enabled=False)
    await off._launch(NAME, "w1")
    assert harness.deploys == []
    row = harness.row()
    assert row["state"] == "sleeping"
    assert row["last_refusal_code"] == "disabled"


async def test_the_card_of_a_wake_says_what_the_machine_costs(tmp_path):
    """Phase 326."""
    h = Harness(tmp_path, gated=True)
    h.save()

    async def check(alias):
        return 1.29

    h.service._check = check
    try:
        await h.ask()
        assert h.db.get_approval(h.row()["approval_id"])["args"]["hourly_rate_usd"] == 1.29
    finally:
        h.db.close()


async def test_nobody_is_asked_for_a_wake_that_would_be_refused(tmp_path):
    """A person said yes, and only then the budget said no (Phase 329)."""
    h = Harness(tmp_path, gated=True)
    h.save()

    async def check(alias):
        raise WakeRefused("Budget guard: too much", "budget")

    h.service._check = check
    try:
        await h.ask()
        row = h.row()
        assert (row["state"], row["approval_id"]) == ("sleeping", None)
        assert (row["last_refusal_code"], row["last_refusal"]) == (
            "budget", "Budget guard: too much")
        assert h.db.pending_approvals() == [] and h.deploys == []
    finally:
        h.db.close()


async def test_a_creator_revoked_while_the_wake_awaits_approval_launches_nothing(
        tmp_path):
    """The creator is checked when the wake begins AND right before the
    launch. An approval can wait for minutes; a key revoked meanwhile
    must not have a launch made in its name because someone approved."""
    h = Harness(tmp_path, gated=True)
    try:
        h.db.create_principal(name="worker", token_hash="0" * 64,
                              created_by="owner")
        h.service.save(h.service.validate(dict(ALIAS)), created_by="worker")
        err = await h.ask()
        assert err.extra["autowake"]["stage"] == "awaiting_approval"
        approval_id = h.row()["approval_id"]
        h.db.revoke_principal("worker")
        h.db.decide_approval(approval_id, "approved")
        h.service.reconcile(NAME)
        flight = h.service._flights.get(NAME)
        if flight is not None:
            await flight
        assert h.deploys == []
        row = h.row()
        assert row["state"] == "sleeping"
        assert row["last_refusal_code"] == "creator_revoked"
    finally:
        h.db.close()


async def test_hold_open_returns_the_route_when_the_model_is_nearly_ready(
        tmp_path):
    h = Harness(tmp_path, wait_seconds=45.0)
    h.save()
    try:
        await h.ask()
        h.serve(ready=False)                 # instance up, model loading

        async def sleep_then_ready(seconds: float) -> None:
            h.slept += seconds
            if h.slept >= 3:
                h.serve(ready=True)
            await asyncio.sleep(0)

        h.service._sleep = sleep_then_ready
        resolution = await h.service.route(
            NAME, h.served, principal="tester", allow_wake=True)
        assert resolution.how == "autowake"
        assert resolution.targets[0].endpoint.instance_id == "i-1"
        assert 3 <= h.slept < 45
        assert h.row()["state"] == "awake"
    finally:
        h.db.close()


async def test_hold_open_gives_up_at_its_limit_and_never_holds_a_boot(
        tmp_path):
    h = Harness(tmp_path, wait_seconds=45.0)
    h.save()
    try:
        # Provisioning: not "nearly ready", so not held at all.
        assert (await h.ask()).code == "model_waking"
        assert h.slept == 0
        h.serve(ready=False)
        err = await h.ask()
        assert err.code == "model_waking"
        assert err.extra["autowake"]["stage"] == "loading_model"
        assert err.extra["autowake"]["instance_id"] == "i-1"
        assert h.slept == 45.0
    finally:
        h.db.close()


async def test_hold_open_is_bounded_by_the_clock_not_by_its_pauses(
        tmp_path, monkeypatch):
    """Review, round two. Each look at the model servers can take seconds
    (a readiness probe that is not answering waits up to
    readiness_wait_seconds), and the hold counted only its own pauses, so
    a 45-second hold could run past two minutes. Scaled down here: a
    0.3 s hold, 0.05 s pauses, and 0.2 s per look."""
    monkeypatch.setattr(autowake, "HOLD_POLL_SECONDS", 0.05)
    h = Harness(tmp_path, wait_seconds=0.3)
    h.save()
    try:
        await h.ask()
        h.serve(ready=False)                 # instance up, model loading
        plain = h.endpoints

        async def slow_endpoints():
            await asyncio.sleep(0.2)
            return await plain()

        h.service._endpoints = slow_endpoints
        started = time.monotonic()
        err = await h.ask()
        held = time.monotonic() - started
        assert err.code == "model_waking"
        # Counting only its pauses it would take 1.5 s; a busy computer
        # needed 0.6 for what is right.
        assert held < 1.0, held
    finally:
        h.db.close()


async def test_a_pinned_type_whose_catalog_cannot_be_read_is_a_provider_refusal(
        tmp_path):
    """Review, round two. While a cloud's catalog cannot be read, a deploy
    with a pinned type answered 422 "not in the readable catalogs" (a
    client error that reads like a typo) and an alias waking then was
    refused with code "plan": no Retry-After, and the outage's own reason
    dropped. It is a 503 with the reason, and the wake's code is
    "provider", which a client may retry."""
    from tests.test_cross_cloud_placement import three_clouds
    app = make_app(tmp_path)
    with TestClient(app) as client:
        ungate(client)
        _gcp, shadeform = three_clouds(client)
        shadeform.unavailable = "Shadeform did not answer within 30s."
        resp = client.post("/models/deploy", json={
            "model_id": MODEL, "auto_launch": True, "provider": "shadeform",
            "instance_type": "hyperstack:L40",
            "region": "hyperstack:montreal-canada-2", "purpose": "outage"})
        assert resp.status_code == 503, resp.text
        assert "did not answer within 30s" in resp.json()["detail"]
        save(client, provider="shadeform", instance_type="hyperstack:L40",
             region="hyperstack:montreal-canada-2")
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code == 503, resp.text
        status = status_of(resp)
        assert status["refusal_code"] == "provider"
        assert "did not answer within 30s" in status["refusal"]
        assert resp.headers.get("retry-after")
        assert counts(client) == (0, 0)


# =============================================================================
# idle: back to sleep through the standard reaper
# =============================================================================


def test_idle_returns_the_alias_to_sleeping_through_the_standard_reaper(
        tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        row = wait_state(client, "awake")
        instance_id = row["instance_id"]
        assert client.post("/v1/chat/completions",
                           json=CHAT).status_code == 200
        # Nobody asks for it for longer than its idle timeout. Nothing in
        # autowake terminates anything: the dispatcher's idle loop does.
        dispatcher = client.app.state.dispatcher
        dispatcher.awake._since -= 601       # and the app was up all the time
        dispatcher.last_activity[instance_id] = dispatcher._clock() - 601
        asleep = wait_state(client, "sleeping")
        assert asleep["launch_id"] is None and asleep["instance_id"] is None
        assert asleep["last_slept_at"] is not None
        assert "last_refusal" not in asleep          # a normal sleep
        launch = client.get(f"/launches/{row['launch_id']}").json()
        assert launch["status"] == "terminated"
        assert any(d.startswith(instance_id)
                   for d in audit(client, "idle_termination"))
        assert len(audit(client, "autowake_sleep")) == 1
        # ... and the next request wakes it again, as a new launch.
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert status_of(resp)["state"] == "waking"
        again = wait_state(client, "awake")
        assert again["launch_id"] != row["launch_id"]
        assert counts(client) == (2, 2)


def test_idle_inside_its_timeout_is_left_alone(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        row = wait_state(client, "awake")
        dispatcher = client.app.state.dispatcher
        # The alias's own 600s applies, not the account's 1800s default.
        assert dispatcher._effective_timeout(row["instance_id"]) == 600
        dispatcher.last_activity[row["instance_id"]] = \
            dispatcher._clock() - 500
        time.sleep(0.3)
        assert alias_row(client)["state"] == "awake"


# =============================================================================
# the routes: configuration, audit, RBAC
# =============================================================================


def test_saving_and_deleting_are_audited(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        saved = save(client)
        assert saved["state"] == "sleeping" and saved["created_by"] == "api"
        listing = client.get("/gateway/autowake-aliases").json()
        assert listing["enabled"] is True
        assert [a["name"] for a in listing["aliases"]] == [NAME]
        assert audit(client, "autowake_alias_saved") == [
            f"{NAME} -> {MODEL} on gpu_1x_h100_pcie in us-west-1 (lambda), "
            f"max_active 3600s, idle 600s"]
        # Replacing a sleeping alias is a save, audited again.
        save(client, idle_timeout_seconds=900, require_approval=True)
        assert alias_row(client)["idle_timeout_seconds"] == 900
        assert audit(client, "autowake_alias_saved")[-1].endswith(
            "idle 900s, approval required")
        resp = client.delete(f"/gateway/autowake-aliases/{NAME}")
        assert resp.status_code == 200, resp.text
        assert resp.json() == {"deleted": NAME, "left_running": None}
        assert audit(client, "autowake_alias_deleted") == [
            f"{NAME} (was sleeping)"]
        assert client.get("/gateway/autowake-aliases").json()["aliases"] == []
        assert client.delete(
            f"/gateway/autowake-aliases/{NAME}").status_code == 404
        # A deleted alias is just an unknown model again: nothing wakes.
        resp = client.post("/v1/chat/completions", json=CHAT)
        assert resp.status_code in (404, 503)
        assert "autowake" not in resp.json()["error"]
        assert counts(client) == (0, 0)


@pytest.mark.parametrize("change", [
    {"provider": "all"}, {"instance_type": None}, {"region": ""},
    {"max_active_seconds": None}, {"idle_timeout_seconds": 1},
    {"options": {"workload": "nonsense"}},
    {"options": {"target_context": 5}},
    {"options": {"allow_remote_code": True}},
])
def test_the_route_refuses_an_incomplete_or_invalid_alias(tmp_path, change):
    with TestClient(make_app(tmp_path)) as client:
        resp = client.post("/gateway/autowake-aliases",
                           json={**ALIAS, **change})
        assert resp.status_code == 422, resp.text
        assert client.get("/gateway/autowake-aliases").json()["aliases"] == []
        assert audit(client, "autowake_alias_saved") == []


def test_alias_names_cannot_collide_in_either_direction(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        plain = {"aliases": {"team/fast": {"targets": [MODEL]}}}
        assert client.put("/gateway/aliases", json=plain).status_code == 200
        resp = client.post("/gateway/autowake-aliases",
                           json={**ALIAS, "name": "team/fast"})
        assert resp.status_code == 422
        assert "already a model alias" in resp.json()["detail"]
        save(client)
        resp = client.put("/gateway/aliases", json={"aliases": {
            NAME: {"targets": [MODEL]}}})
        assert resp.status_code == 422
        assert "autowake alias" in resp.json()["detail"]


def test_a_live_alias_cannot_be_rewritten_and_delete_leaves_the_box(tmp_path):
    with TestClient(make_app(tmp_path)) as client:
        ungate(client)
        save(client)
        client.post("/v1/chat/completions", json=CHAT)
        row = wait_state(client, "awake")
        resp = client.post("/gateway/autowake-aliases",
                           json={**ALIAS, "instance_type": "gpu_8x_a100"})
        assert resp.status_code == 409, resp.text
        assert alias_row(client)["instance_type"] == "gpu_1x_h100_pcie"
        resp = client.delete(f"/gateway/autowake-aliases/{NAME}")
        assert resp.json()["left_running"] == {
            "launch_id": row["launch_id"], "instance_id": row["instance_id"]}
        # Deleting the alias terminates nothing: the box is an ordinary
        # instance now, still serving and still bound by its idle timeout.
        launch = client.get(f"/launches/{row['launch_id']}").json()
        assert launch["status"] == "active"
        assert launch["idle_timeout_seconds"] == 600


def test_save_refuses_a_busy_alias_at_the_service(tmp_path):
    h = Harness(tmp_path)
    try:
        h.save()
        assert h.db.claim_autowake_wake(NAME, "w1", "t")
        with pytest.raises(AliasBusy):
            h.save(region="us-east-1")
        assert h.row()["region"] == "us-west-1"
    finally:
        h.db.close()


def test_rbac_viewer_reads_operator_configures(tmp_path):
    app = make_app(tmp_path, api_token=OWNER)
    with TestClient(app, headers={
            "Authorization": f"Bearer {OWNER}"}) as owner:
        def minted(name, role):
            token = owner.post("/principals", json={
                "name": name, "role": role}).json()["token"]
            return {"Authorization": f"Bearer {token}"}

        viewer, operator = minted("watcher", "viewer"), minted(
            "worker", "operator")
        anonymous = TestClient(app)
        url = "/gateway/autowake-aliases"
        # No credential: nothing.
        assert anonymous.get(url).status_code == 401
        assert anonymous.post(url, json=ALIAS).status_code == 401
        assert anonymous.delete(f"{url}/{NAME}").status_code == 401
        # A viewer reads, and cannot configure or remove.
        assert owner.get(url, headers=viewer).status_code == 200
        assert owner.post(url, json=ALIAS, headers=viewer).status_code == 403
        assert owner.delete(f"{url}/{NAME}",
                            headers=viewer).status_code == 403
        assert owner.get(url).json()["aliases"] == []
        # An operator does both, and is recorded as the configurer.
        resp = owner.post(url, json=ALIAS, headers=operator)
        assert resp.status_code == 200, resp.text
        assert resp.json()["alias"]["created_by"] == "worker"
        assert owner.post(url, json=ALIAS, headers=viewer).status_code == 403
        # A viewer cannot wake it either: /v1 chat needs operator.
        assert owner.post("/v1/chat/completions", json=CHAT,
                          headers=viewer).status_code == 403
        assert counts(owner) == (0, 0)
        assert owner.delete(f"{url}/{NAME}",
                            headers=operator).status_code == 200
        assert owner.get(url).json()["aliases"] == []


def test_the_routes_are_in_the_role_table():
    from app.auth import ROUTE_ROLES
    assert ROUTE_ROLES[("GET", "/gateway/autowake-aliases")] == "viewer"
    assert ROUTE_ROLES[("POST", "/gateway/autowake-aliases")] == "operator"
    assert ROUTE_ROLES[
        ("DELETE", "/gateway/autowake-aliases/{name:path}")] == "operator"
