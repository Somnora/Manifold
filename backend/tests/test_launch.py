"""The launch pipeline: retry-on-capacity, fallbacks, boot wait, connection."""

import asyncio

import httpx

import pytest

from app.config import LaunchPolicy
from app.connections import ConnectionState
from app.lambda_api import LambdaAPIError, MockLambdaClient, capacity_error
from app.orchestrator import LAUNCH_TURNS, UNREACHED_TURNS, Orchestrator
from app.providers.base import ProviderUnreachable
from tests.conftest import make_settings, mock_connect_fn


async def wait_for_connection(orchestrator, instance_id,
                              state=ConnectionState.CONNECTED, timeout=2.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        conn = orchestrator.connections.get(instance_id)
        if conn is not None and conn.state == state:
            return conn
        await asyncio.sleep(0.01)
    raise AssertionError(f"connection to {instance_id} never reached {state}")


async def test_successful_launch(orchestrator, mock_client):
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10",
        region="us-east-1",
        filesystem="manifold-data",
    )
    assert launch["status"] == "launching"

    final = await orchestrator.wait_for_launch(launch["id"])
    assert final["status"] == "active"
    assert final["launched_type"] == "gpu_1x_a10"
    assert final["hourly_rate_cents"] == 129
    assert final["attempts"] == 1
    assert final["launched_at"] is not None
    assert final["active_at"] is not None

    # The launch call carried the filesystem and the configured SSH key.
    call = mock_client.launch_calls[0]
    assert call["filesystem_names"] == ["manifold-data"]
    assert call["ssh_key_names"] == ["test-ssh-key"]

    # The managed SSH connection came up.
    conn = await wait_for_connection(orchestrator, final["lambda_instance_id"])
    assert conn.state == ConnectionState.CONNECTED


async def test_launch_with_explicit_ssh_key(orchestrator, mock_client):
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10",
        region="us-east-1",
        filesystem="manifold-data",
        ssh_key_name="mock-key",          # overrides config.yaml's test-ssh-key
    )
    await orchestrator.wait_for_launch(launch["id"])
    assert mock_client.launch_calls[0]["ssh_key_names"] == ["mock-key"]


async def test_user_data_installs_nothing_that_listens(orchestrator, mock_client):
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    await orchestrator.wait_for_launch(launch["id"])
    user_data = mock_client.launch_calls[0]["user_data"]
    # What Manifold asks a machine, it asks over SSH: no service, no packages.
    assert "manifold_sidecar" not in user_data and ".service <<" not in user_data
    assert "pip install" not in user_data
    # People's own start-up scripts use pip, and not every image has it.
    assert "apt-get install -y -qq python3-pip python3-venv" in user_data
    assert "tailscale" not in user_data.lower()     # direct-ssh: no tailscale
    # Claude Code CLI is installed for agent-on-box (Phase 5); auth stays
    # manual/interactive — no credentials in user-data.
    assert "claude.ai/install.sh" in user_data
    # Security posture: no web terminal service is ever provisioned.
    assert "ttyd" not in user_data and "gotty" not in user_data


async def test_tailscale_launch_gets_key_in_user_data_and_dials_hostname(tmp_path, db):
    from tests.conftest import make_settings, mock_connect_fn
    from app.orchestrator import Orchestrator

    settings = make_settings(tmp_path, tailscale_authkey="tskey-test-not-real")
    mock = MockLambdaClient()
    dialed = []

    def tracking_connect_fn(host):
        dialed.append(host)
        return mock_connect_fn(host)

    orch = Orchestrator(settings, mock, db, connect_fn=tracking_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", connection_mode="tailscale",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "active"

    user_data = mock.launch_calls[0]["user_data"]
    assert "tailscale up --authkey='tskey-test-not-real'" in user_data
    # The dial target is the tailnet hostname, not the public IP.
    assert dialed == [mock.launch_calls[0]["name"]]
    assert dialed[0].startswith("manifold-")


async def test_capacity_failures_then_success(settings, db):
    mock = MockLambdaClient(
        scripted_launch_errors=[capacity_error(), capacity_error()]
    )
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "active"
    assert final["attempts"] == 3
    assert len(mock.launch_calls) == 3
    # No fallbacks configured: every attempt used the requested type.
    assert {c["instance_type"] for c in mock.launch_calls} == {"gpu_1x_a10"}


def too_many() -> LambdaAPIError:
    return LambdaAPIError("global/rate-limited", "Too many requests.", status=429)


async def test_a_launch_that_lambda_turned_away_waits_for_its_turn(
        settings, db, monkeypatch):
    """Phase 225. It ended as failed, although nothing was wrong with it."""
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0)
    mock = MockLambdaClient(
        scripted_launch_errors=[too_many()] * 7 + [capacity_error(), too_many()])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert (final["status"], final["error"]) == ("active", None)
    assert final["attempts"] == 2                 # being turned away is none
    assert len(mock.launch_calls) == 10
    assert final["create_unconfirmed_at"] is None


@pytest.mark.parametrize("error", [
    httpx.ConnectError("offline"), httpx.ConnectTimeout("offline"),
    ProviderUnreachable("Shadeform did not answer within 30s (GET /instances/types).")])
async def test_a_launch_outlives_a_moment_without_a_network(
        settings, db, monkeypatch, error):
    """Phase 294. A laptop that is opened again has none for some seconds, and
    the launch that waited for its next attempt was over."""
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0)
    mock = MockLambdaClient(
        scripted_launch_errors=[capacity_error()] + [error] * UNREACHED_TURNS)
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert (final["status"], final["error"]) == ("active", None)
    assert final["attempts"] == 2 and final["create_unconfirmed_at"] is None
    assert len(mock.launch_calls) == UNREACHED_TURNS + 2


async def test_a_cloud_that_stays_away_ends_the_launch(settings, db, monkeypatch):
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0)
    mock = MockLambdaClient(
        scripted_launch_errors=[httpx.ConnectError("Bearer secret")] * 99)
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert final["error"] == ("could not reach Lambda AI to create the machine "
                              "(ConnectError); nothing was sent.")
    assert len(mock.launch_calls) == UNREACHED_TURNS + 1


async def test_an_answer_that_was_lost_is_not_asked_for_again(settings, db):
    """The machine may be there: a second launch could be a second bill."""
    mock = MockLambdaClient(scripted_launch_errors=[httpx.ReadTimeout("slow")])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "failed" and final["create_unconfirmed_at"]
    assert len(mock.launch_calls) == 1


async def test_it_does_not_wait_for_ever(settings, db, monkeypatch):
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0)
    mock = MockLambdaClient(scripted_launch_errors=[too_many()] * 99)
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "failed" and "rate-limited" in final["error"]
    assert len(mock.launch_calls) == LAUNCH_TURNS + 1


async def test_a_launch_ended_while_it_waits_starts_no_machine(
        settings, db, monkeypatch):
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0.05)
    mock = MockLambdaClient(scripted_launch_errors=[too_many()])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    while not mock.launch_calls:
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    waiting = db.get_launch(launch["id"])
    assert waiting["status"] == "launching" and "its turn" in waiting["error"]
    db.update_launch(launch["id"], status="terminated")
    await orch.wait_for_launch(launch["id"])
    assert len(mock.launch_calls) == 1


async def test_capacity_exhaustion_fails_loudly(settings, db):
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()] * 10)
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert final["attempts"] == 5                 # max_attempts, one type each
    assert "5 attempts" in final["error"]
    assert "gpu_1x_a10" in final["error"]
    # Actionable, not a dead end: the A10 has capacity in us-west-2 (the mock
    # catalog), so the failure names where to relaunch instead of only saying
    # "edit config.yaml".
    assert "Available right now" in final["error"]
    assert "us-west-2" in final["error"]


async def test_fallback_type_used_when_primary_has_no_capacity(tmp_path, db):
    settings = make_settings(
        tmp_path,
        launch=LaunchPolicy(
            max_attempts=5, backoff_base_seconds=0, backoff_max_seconds=0,
            boot_timeout_seconds=5, boot_poll_seconds=0,
            fallback_instance_types=("gpu_1x_a100_sxm4",),
        ),
    )
    # Primary fails once; the fallback (tried next, same attempt) succeeds.
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "active"
    assert final["requested_type"] == "gpu_1x_a10"
    assert final["launched_type"] == "gpu_1x_a100_sxm4"
    assert final["hourly_rate_cents"] == 199      # rate reflects what launched
    assert [c["instance_type"] for c in mock.launch_calls] == [
        "gpu_1x_a10", "gpu_1x_a100_sxm4",
    ]


async def test_fallback_over_budget_is_skipped(tmp_path, db):
    settings = make_settings(
        tmp_path,
        launch=LaunchPolicy(
            max_attempts=1, backoff_base_seconds=0, backoff_max_seconds=0,
            boot_timeout_seconds=5, boot_poll_seconds=0,
            fallback_instance_types=("gpu_8x_a100",),   # $10.32/hr > $4 budget
        ),
    )
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    # The over-budget fallback was never attempted — guard beats fallback.
    assert final["status"] == "failed"
    assert [c["instance_type"] for c in mock.launch_calls] == ["gpu_1x_a10"]


async def test_non_capacity_error_fails_immediately(settings, db):
    quota = LambdaAPIError(
        code="global/quota-exceeded", message="Quota exceeded.",
        suggestion="Contact Support to increase your quota.", status=400,
    )
    mock = MockLambdaClient(scripted_launch_errors=[quota, capacity_error()])
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert "quota" in final["error"].lower()
    assert len(mock.launch_calls) == 1            # no retry on non-capacity errors


async def test_retry_status_visible_while_retrying(settings, db):
    """The dashboard must be able to see retries as they happen."""
    mock = MockLambdaClient(scripted_launch_errors=[capacity_error()] * 10)
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    # After exhaustion the row still tells the whole story.
    assert final["status"] == "failed"
    assert final["error"] and "capacity" in final["error"].lower()


async def test_terminate_closes_connection_and_records(orchestrator, mock_client):
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="manifold-data",
    )
    final = await orchestrator.wait_for_launch(launch["id"])
    instance_id = final["lambda_instance_id"]
    conn = await wait_for_connection(orchestrator, instance_id)

    result = await orchestrator.terminate(instance_id)
    assert result["terminated"] is True
    assert conn.state == ConnectionState.DISCONNECTED
    assert instance_id not in orchestrator.connections
    assert mock_client.instances[instance_id].status == "terminated"

    row = orchestrator.db.find_launch_by_instance(instance_id)
    assert row["status"] == "terminated"
    assert row["terminated_at"] is not None


# -- what the boot wait may write (Phase 76) ----------------------------------
#
# The pipeline WATCHES the instance while it boots, so a stop it sees there is
# the best evidence in the system. Throwing it away pushed the row into the
# guess-bounded `unresolved` class, where spend.py can only publish a range.


class _VanishingClient(MockLambdaClient):
    """The instance is gone by the first boot poll (deleted out of band)."""

    async def get_instance(self, instance_id: str):
        self.instances.pop(instance_id, None)
        return await super().get_instance(instance_id)      # Lambda's 404


class _DyingClient(MockLambdaClient):
    """The instance reaches a terminal status while booting."""

    def __init__(self, *, status: str, **kwargs):
        super().__init__(**kwargs)
        self.dies_as = status

    async def get_instance(self, instance_id: str):
        instance = self.instances.get(instance_id)
        if instance is not None:
            instance.status = self.dies_as
        return instance


async def _failed_boot(settings, db, client) -> dict:
    orch = Orchestrator(settings, client, db, connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data",
    )
    final = await orch.wait_for_launch(launch["id"])
    await orch.shutdown()
    return final


def _cost_state(row: dict) -> str:
    """How spend.py classifies the finished row: 'billed' is exactly-known,
    'unresolved' is a range bounded by guesswork."""
    from app import spend
    from app.db import utcnow

    return spend.launch_cost(row, now_iso=utcnow())["state"]


async def test_an_instance_that_vanishes_while_booting_is_an_observed_stop(
        settings, db, monkeypatch):
    """We were watching when it disappeared, so the stop is a fact. Recording
    it keeps the row exactly-known instead of a range nobody can close."""
    monkeypatch.setattr("app.orchestrator.BOOTING_NOT_LISTED_SECONDS", 0.0)
    final = await _failed_boot(settings, db, _VanishingClient())

    assert final["status"] == "failed"                  # the launch DID fail
    assert "no longer exists" in final["error"]
    assert final["terminated_at"] is not None           # ...and we saw it stop
    assert final["resolved_at"] is not None
    assert _cost_state(final) == "billed"               # not `unresolved`


async def test_a_terminal_status_while_booting_is_an_observed_stop(settings, db):
    final = await _failed_boot(settings, db, _DyingClient(status="terminated"))

    assert final["status"] == "failed"
    assert "terminated" in final["error"]
    assert final["terminated_at"] is not None
    assert final["resolved_at"] is not None
    assert _cost_state(final) == "billed"


async def test_an_unhealthy_instance_is_not_treated_as_a_stop(settings, db):
    """'unhealthy' aborts the boot but does NOT mean the box went away: it is
    still running and still billing, so claiming a stop time would under-report
    the cost. This one stays a bounded unknown, honestly."""
    final = await _failed_boot(settings, db, _DyingClient(status="unhealthy"))

    assert final["status"] == "failed"
    assert "unhealthy" in final["error"]
    assert final["ssh_unanswered_at"] is not None   # no SSH was ever opened
    assert final["terminated_at"] is None
    assert final["resolved_at"] is None
    assert _cost_state(final) == "unresolved"


# -- a create call whose outcome is unknown (Phase 117 review, round two) ----------


def _lose_the_reply(mock_client, error, *, create=True):
    """The create call reaches the cloud (when `create`, the machine is
    made) and then `error` is raised instead of its answer: what the real
    Lambda client does when the reply is lost (it lets httpx errors and
    5xx answers through)."""
    original = mock_client.launch_instance

    async def lost(**kwargs):
        if create:
            await original(**kwargs)
        else:
            mock_client.launch_calls.append(kwargs)
        raise error

    mock_client.launch_instance = lost


async def test_a_create_whose_reply_was_lost_is_not_nothing_started(
        orchestrator, mock_client):
    """It used to land in the launch's catch-all as "internal error" with
    no instance id, which every reader takes for "nothing was started".
    An autowake alias then launched a second machine on top of the first
    while it booted and billed. Now the launch says the outcome is
    unknown, and the next sweep finds the machine and binds it to the
    launch: counted in spend, idle-stopped, never adopted as a stranger's
    box with keep-alive on."""
    _lose_the_reply(mock_client, httpx.ReadTimeout("response lost"))
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", name="serve-Qwen3-8B")
    final = await orchestrator.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert final["lambda_instance_id"] is None
    assert final["create_unconfirmed_at"] is not None
    assert final["create_unconfirmed_name"] == "serve-Qwen3-8B"
    assert "Whether a machine was started is unknown" in final["error"]
    assert "ReadTimeout" in final["error"]

    await orchestrator.instances_with_state()
    (instance_id,) = mock_client.instances
    bound = orchestrator.db.get_launch(launch["id"])
    assert bound["lambda_instance_id"] == instance_id
    assert bound["launched_at"] == final["create_unconfirmed_at"]
    assert bound["resolved_at"] is None
    assert any(a["action"] == "unconfirmed_create_found"
               for a in orchestrator.db.list_audit(limit=50))

    # The launch goes on, and is active once the machine is ready.
    assert bound["status"] == "booting"
    assert (await orchestrator.wait_for_launch(launch["id"]))["status"] == "active"


async def test_a_machine_of_the_same_name_that_another_launch_holds_is_not_taken(
        tmp_path, mock_client):
    """Every deploy of one model has the same name. A machine another
    launch row already holds is never the one an unconfirmed create
    made."""
    from app.config import Guardrails
    from app.db import Database
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=40.0))
    orchestrator = Orchestrator(settings, mock_client,
                                Database(settings.db_path),
                                connect_fn=mock_connect_fn)
    first = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", name="serve-Qwen3-8B")
    first = await orchestrator.wait_for_launch(first["id"])
    assert first["status"] == "active"
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"), create=False)
    second = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", name="serve-Qwen3-8B")
    await orchestrator.wait_for_launch(second["id"])
    await orchestrator.instances_with_state()
    assert orchestrator.db.get_launch(second["id"])[
        "lambda_instance_id"] is None


async def test_an_unconfirmed_create_that_made_nothing_is_settled_after_a_grace(
        orchestrator, mock_client, monkeypatch):
    import app.orchestrator as orchestrator_module
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"), create=False)
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data")
    await orchestrator.wait_for_launch(launch["id"])
    await orchestrator.instances_with_state()
    # Too soon to say: a machine may not be listed yet.
    assert orchestrator.db.get_launch(launch["id"])["resolved_at"] is None
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orchestrator.instances_with_state()
    settled = orchestrator.db.get_launch(launch["id"])
    assert settled["resolved_at"] is not None
    assert settled["lambda_instance_id"] is None
    assert any(a["action"] == "unconfirmed_create_resolved"
               for a in orchestrator.db.list_audit(limit=50))


@pytest.mark.parametrize("error, unknown", [
    (LambdaAPIError("global/internal", "upstream failed", status=502), True),
    (LambdaAPIError("global/invalid-parameters", "bad", status=400), False),
    (httpx.ConnectError("refused"), False),
    (ValueError("Expecting value: line 1 column 1"), True),
    # Out of capacity on every attempt: each answer is known (nothing was
    # started), so the stamp made before each call is cleared again.
    (capacity_error(), False),
])
async def test_only_a_create_that_may_have_reached_the_cloud_is_unknown(
        orchestrator, mock_client, monkeypatch, error, unknown):
    monkeypatch.setattr("app.orchestrator.LAUNCH_TURN_SECONDS", 0)
    _lose_the_reply(mock_client, error, create=False)
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data")
    final = await orchestrator.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert bool(final["create_unconfirmed_at"]) is unknown
    assert bool(final["create_unconfirmed_name"]) is unknown


# -- review, round three: a create in flight, siblings, a restart mid-call --------


def _roomy_orchestrator(tmp_path, mock_client) -> Orchestrator:
    """Room for three machines at once, so a second launch of the same
    name is admitted while the first one's machine may be up."""
    from app.config import Guardrails
    from app.db import Database
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=40.0))
    return Orchestrator(settings, mock_client, Database(settings.db_path),
                        connect_fn=mock_connect_fn)


async def _first_machine(mock_client):
    for _ in range(300):
        if mock_client.instances:
            return next(iter(mock_client.instances))
        await asyncio.sleep(0.01)
    raise AssertionError("the create never reached the mock cloud")


async def test_a_machine_a_sibling_create_may_have_made_is_never_bound(
        tmp_path, mock_client, monkeypatch):
    """Lambda deploy names repeat (`serve-<model>`). Launch A's create got
    a 502 and started nothing; launch B, a retry of the same deploy, has
    had its machine made while its create's answer is still on the way,
    so B's row has no instance id yet. A dashboard poll lands in that
    window. The sweep used to bind B's machine to A (the only check was
    "no row holds this instance id"): two rows for one machine, doubled
    spend, and later a false "terminated outside Manifold" on A."""
    import app.orchestrator as orchestrator_module
    orch = _roomy_orchestrator(tmp_path, mock_client)
    original = mock_client.launch_instance
    _lose_the_reply(mock_client, LambdaAPIError(
        "global/internal", "upstream failed", status=502), create=False)
    a = await orch.request_launch(instance_type="gpu_1x_a10",
                                  region="us-east-1", filesystem="",
                                  name="serve-Qwen3-8B")
    a = await orch.wait_for_launch(a["id"])
    assert a["create_unconfirmed_at"] and a["lambda_instance_id"] is None

    answer = asyncio.Event()

    async def answer_later(**kwargs):
        instance_id = await original(**kwargs)
        await answer.wait()
        return instance_id

    mock_client.launch_instance = answer_later
    b = await orch.request_launch(instance_type="gpu_1x_a10",
                                  region="us-east-1", filesystem="",
                                  name="serve-Qwen3-8B")
    box = await _first_machine(mock_client)
    in_flight = orch.db.get_launch(b["id"])
    # Stamped before the call: the sweep can see a create is in flight.
    assert in_flight["create_unconfirmed_name"] == "serve-Qwen3-8B"
    assert in_flight["lambda_instance_id"] is None

    await orch.instances_with_state()
    assert orch.db.get_launch(a["id"])["lambda_instance_id"] is None

    answer.set()
    for _ in range(300):
        if orch.db.get_launch(b["id"])["lambda_instance_id"]:
            break
        await asyncio.sleep(0.01)
    b_row = orch.db.get_launch(b["id"])
    assert b_row["lambda_instance_id"] == box
    # The answer arrived, so nothing about B's create is unknown any more.
    assert b_row["create_unconfirmed_at"] is None
    assert b_row["create_unconfirmed_name"] is None

    await orch.instances_with_state()
    holders = [r["id"] for r in orch.db.list_launches()
               if r["lambda_instance_id"] == box]
    assert holders == [b["id"]]
    # A made nothing: once its grace has passed it is settled as such.
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    settled = orch.db.get_launch(a["id"])
    assert settled["resolved_at"] is not None
    assert settled["lambda_instance_id"] is None
    await orch.shutdown()


async def test_two_unconfirmed_creates_of_one_name_leave_the_machine_unbound(
        tmp_path, mock_client, monkeypatch):
    """Two creates of one name, both unconfirmed; only the OLDER one
    (alice's) made a machine. The sweep used to bind it to the newer row
    (bob's, list order is newest first), charge bob's ceiling for alice's
    box, and stamp alice's row "nothing was started" while her machine
    ran. A name cannot say whose it is, so neither row takes it, and
    neither is said to have started nothing while it is listed."""
    import app.orchestrator as orchestrator_module
    from app import autowake
    orch = _roomy_orchestrator(tmp_path, mock_client)
    original = mock_client.launch_instance
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"))
    a = await orch.request_launch(instance_type="gpu_1x_a10",
                                  region="us-east-1", filesystem="",
                                  name="serve-Qwen3-8B", created_by="alice")
    await orch.wait_for_launch(a["id"])
    mock_client.launch_instance = original
    _lose_the_reply(mock_client, LambdaAPIError(
        "global/internal", "upstream failed", status=502), create=False)
    b = await orch.request_launch(instance_type="gpu_1x_a10",
                                  region="us-east-1", filesystem="",
                                  name="serve-Qwen3-8B", created_by="bob")
    await orch.wait_for_launch(b["id"])
    assert len(mock_client.instances) == 1

    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    for launch_id in (a["id"], b["id"]):
        row = orch.db.get_launch(launch_id)
        assert row["lambda_instance_id"] is None, launch_id
        assert row["resolved_at"] is None, launch_id
        assert autowake.machine_may_be_up(row), launch_id
    assert not any(e["action"] == "unconfirmed_create_resolved"
                   for e in orch.db.list_audit(limit=50))
    await orch.shutdown()


async def test_a_restart_during_the_create_call_is_an_unknown_outcome(
        tmp_path, mock_client):
    """The backend restarts (uvicorn --reload on a save, the desktop app
    quitting) while the create call is in flight; the cloud made the
    machine and nobody heard. resume_pending_launches used to close the
    row as "interrupted ... before an instance was created; relaunch it",
    so the machine was adopted as launched outside Manifold and an
    autowake alias read the launch as safe to replace. The stamp made
    before the call says a create was in flight."""
    from app import autowake
    orch = _roomy_orchestrator(tmp_path, mock_client)
    original = mock_client.launch_instance
    never = asyncio.Event()

    async def made_then_silent(**kwargs):
        await original(**kwargs)
        await never.wait()

    mock_client.launch_instance = made_then_silent
    launch = await orch.request_launch(instance_type="gpu_1x_a10",
                                       region="us-east-1", filesystem="",
                                       name="serve-Qwen3-8B")
    box = await _first_machine(mock_client)
    in_flight = orch.db.get_launch(launch["id"])
    assert in_flight["status"] in ("launching", "retrying")
    assert in_flight["create_unconfirmed_at"] is not None
    await orch.shutdown()
    await asyncio.sleep(0)

    mock_client.launch_instance = original
    restarted = Orchestrator(orch.settings, mock_client, orch.db,
                             connect_fn=mock_connect_fn)
    await restarted.resume_pending_launches()
    row = restarted.db.get_launch(launch["id"])
    assert row["status"] == "failed"
    assert row["create_unconfirmed_at"] == in_flight["create_unconfirmed_at"]
    assert row["create_unconfirmed_name"] == "serve-Qwen3-8B"
    assert "Whether a machine was started is unknown" in row["error"]
    assert "before a machine was created" not in row["error"]
    assert autowake.machine_may_be_up(row)

    await restarted.instances_with_state()
    assert restarted.db.get_launch(launch["id"])["lambda_instance_id"] == box
    await restarted.shutdown()


async def test_a_lost_creates_machine_stopped_before_any_sweep_saw_it_is_found(
        orchestrator, mock_client, monkeypatch):
    """The launch's error invites the user to terminate the machine in the
    cloud's console. If they do before any sweep has seen it running,
    the listing shows it only as stopping (Lambda lists such a box for a
    while). That used to settle the row as "nothing was started" with no
    cost. It is bound, with its cost bounded as a range."""
    import app.orchestrator as orchestrator_module
    from app import spend
    from app.orchestrator import utcnow
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"))
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="",
        name="serve-Qwen3-8B")
    final = await orchestrator.wait_for_launch(launch["id"])
    (box,) = mock_client.instances.values()
    box.status = "terminating"
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orchestrator.instances_with_state()
    row = orchestrator.db.get_launch(launch["id"])
    assert row["lambda_instance_id"] == box.id
    assert row["launched_at"] == final["create_unconfirmed_at"]
    assert row["resolved_at"] is not None
    assert row["terminated_at"] is None       # seen stopped, not seen stop
    assert not any(e["action"] == "unconfirmed_create_resolved"
                   for e in orchestrator.db.list_audit(limit=50))
    cost = spend.launch_cost(row, now_iso=utcnow(), live_ids=set())
    assert cost["state"] == "unresolved"
    assert cost["usd_high"] is not None
    # Bounded by when it was found gone, not by a boot window nobody
    # waited through (round four).
    assert cost["bound_basis"] == "resolved_at"
    assert cost["capped"] is False


async def test_reads_that_time_out_count_toward_the_boot_timeout(
        tmp_path, mock_client):
    """Review, round three. While every read of the booting instance
    timed out, the boot wait counted only its own pauses, so with
    Shadeform's 30 s read timeout a launch sat in 'booting' (holding its
    concurrency slot) about four times boot_timeout_seconds. With no
    pause at all, as here, it never timed out."""
    from app.db import Database
    from app.providers.base import ProviderUnreachable
    settings = make_settings(tmp_path, launch=LaunchPolicy(
        max_attempts=1, backoff_base_seconds=0, backoff_max_seconds=0,
        boot_timeout_seconds=0.3, boot_poll_seconds=0))
    orch = Orchestrator(settings, mock_client, Database(settings.db_path),
                        connect_fn=mock_connect_fn)
    reads = []

    async def never_answers(instance_id):
        reads.append(instance_id)
        await asyncio.sleep(0.05)          # the client's own timeout
        raise ProviderUnreachable("Lambda did not answer.")

    orch.providers.get_provider("lambda").get_instance = never_answers
    launch = await orch.request_launch(instance_type="gpu_1x_a10",
                                       region="us-east-1", filesystem="")
    final = await orch.wait_for_launch(launch["id"], timeout=5)
    assert final["status"] == "failed"
    assert "could not be seen to become active" in final["error"]
    assert 3 <= len(reads) <= 12
    await orch.shutdown()


@pytest.mark.parametrize("read_seconds, poll_seconds", [
    (0.1, 0.01),    # a slow answer between short pauses
    (0.0, 0.0),     # no pause configured, and answers that come at once
])
async def test_reads_that_answer_count_toward_the_boot_timeout(
        tmp_path, mock_client, read_seconds, poll_seconds):
    """Review, round four. Round three counted the reads that got NO
    answer; a read that answered "still booting" was never counted. With
    a cloud that takes its time to say so (Shadeform's /info at 20 s
    against a 10 s poll) the launch held 'booting', and its concurrency
    slot, about three times boot_timeout_seconds (here: thirty polls of
    0.1 s for a 0.3 s timeout). With no pause configured the count never
    grew at all and the wait never ended. The timeout is now time on the
    clock since the wait began."""
    from app.db import Database
    settings = make_settings(tmp_path, launch=LaunchPolicy(
        max_attempts=1, backoff_base_seconds=0, backoff_max_seconds=0,
        boot_timeout_seconds=0.3, boot_poll_seconds=poll_seconds))
    orch = Orchestrator(settings, mock_client, Database(settings.db_path),
                        connect_fn=mock_connect_fn)
    cloud = orch.providers.get_provider("lambda")
    real_get = cloud.get_instance

    async def still_booting(instance_id):
        await asyncio.sleep(read_seconds)
        instance = await real_get(instance_id)
        return instance.model_copy(update={"status": "booting", "ip": None})

    cloud.get_instance = still_booting
    loop = asyncio.get_running_loop()
    started = loop.time()
    launch = await orch.request_launch(instance_type="gpu_1x_a10",
                                       region="us-east-1", filesystem="")
    final = await orch.wait_for_launch(launch["id"], timeout=5)
    assert final["status"] == "failed"
    assert "did not become active within" in final["error"]
    assert final["ssh_unanswered_at"] is not None   # no SSH was ever opened
    assert loop.time() - started < 1.5
    await orch.shutdown()


# -- review, round four: a reused instance id, and what the audit row says --------


class _NameIsIdGCP:
    """Mixed into MockGCPProvider below: the REAL GCP adapter's identity
    rule over the mock's fixtures. The instance id is the instance name
    (RealGCPProvider._to_info), and a name is free again once its instance
    is deleted. MockGCPProvider hands out random ids, which is why no
    suite test could see an ended launch hiding a later machine."""

    instance_id_is_name = True
    answer: asyncio.Event | None = None

    async def launch_instance(self, region, instance_type, ssh_key_names,
                              filesystem_names, name="", user_data=""):
        from datetime import datetime, timezone
        from app.providers.base import CloudInstanceInfo
        spec = self._types[instance_type]
        self.instances[name] = CloudInstanceInfo(
            id=name, provider="gcp", name=name, instance_type=instance_type,
            region=region, ip_address="192.168.1.100", status="active",
            created_at=datetime.now(timezone.utc),
            price_cents_per_hour=spec.price_cents_per_hour,
            file_system_names=list(filesystem_names))
        if self.answer is not None:
            # The real adapter waits the insert operation out (up to 180
            # s). The machine exists; the call has not answered.
            await self.answer.wait()
        return name


def _gcp_orchestrator(tmp_path):
    from app.config import Guardrails
    from app.db import Database
    from app.providers import (LambdaProvider, MockGCPProvider,
                               ProviderRegistry)

    class NameIsIdGCP(_NameIsIdGCP, MockGCPProvider):
        pass

    gcp = NameIsIdGCP()
    registry = ProviderRegistry()
    registry.register("lambda", LambdaProvider(MockLambdaClient()))
    registry.register("gcp", gcp)
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=40.0))
    orch = Orchestrator(settings, registry, Database(settings.db_path),
                        connect_fn=mock_connect_fn)
    return orch, gcp, registry


def _resolved_audits(orch) -> list[str]:
    return [a["detail"] for a in orch.db.list_audit(limit=50)
            if a["action"] == "unconfirmed_create_resolved"]


async def _gcp_create_cut_off_by_a_restart(orch, gcp, registry, **launch):
    """Launch on the GCP-shaped provider and restart the backend while
    the insert is in flight: GCE makes the machine and nobody hears. The
    only way a GCP create is recorded as unconfirmed (the adapter wraps
    every other failure in ProviderError). Returns the restarted
    orchestrator, started in main.py's order, and the launch id."""
    gcp.answer = asyncio.Event()                       # never set
    new = await orch.request_launch(**launch)
    name = launch["name"]
    for _ in range(300):
        box = gcp.instances.get(name)
        if box is not None and box.status == "active":
            break
        await asyncio.sleep(0.01)
    assert gcp.instances[name].status == "active"
    await orch.shutdown()
    await asyncio.sleep(0)
    gcp.answer = None

    restarted = Orchestrator(orch.settings, registry, orch.db,
                             connect_fn=mock_connect_fn)
    await restarted.adopt_running_instances()
    await restarted.resume_pending_launches()
    row = restarted.db.get_launch(new["id"])
    assert row["status"] == "failed" and row["create_unconfirmed_at"]
    assert row["create_unconfirmed_name"] == name
    return restarted, new["id"]


async def test_an_ended_launch_of_a_reused_gcp_name_does_not_hide_a_lost_creates_machine(
        tmp_path, monkeypatch):
    """On GCP the instance id is the instance name, and GCE takes a name
    again once its instance is deleted. Launch "manifold-trainbox", terminate it,
    launch "manifold-trainbox" again, and the backend restarts while the insert is
    in flight (the only way a GCP create is recorded as unconfirmed: the
    adapter wraps every other failure in ProviderError). GCE made the
    machine. The sweep looked for a machine of that name "with no launch
    row", found the ENDED first launch holding the id, and never saw it:
    after the grace the new launch was closed as "nothing was started"
    while its machine ran, attributed to the old launch, whose final cost
    was rewritten when the machine was later terminated."""
    import app.orchestrator as orchestrator_module
    from app import spend
    from app.orchestrator import utcnow
    orch, gcp, registry = _gcp_orchestrator(tmp_path)
    gcp_launch = dict(instance_type="g2-standard-4", region="us-central1-a",
                      filesystem="", provider="gcp", name="manifold-trainbox")

    old = await orch.request_launch(**gcp_launch)
    old = await orch.wait_for_launch(old["id"])
    assert old["status"] == "active", old
    assert old["lambda_instance_id"] == "manifold-trainbox"     # the id IS the name
    await orch.terminate("manifold-trainbox", force=True)
    # It ran for an hour, a day ago: a settled, final cost.
    orch.db.update_launch(old["id"],
                          launched_at="2026-12-09T00:00:00+00:00",
                          terminated_at="2026-12-09T01:00:00+00:00")
    old = orch.db.get_launch(old["id"])
    assert old["status"] == "terminated"
    old_cost = spend.launch_cost(old, now_iso=utcnow(), live_ids=set())

    restarted, new_id = await _gcp_create_cut_off_by_a_restart(
        orch, gcp, registry, **gcp_launch)

    view = await restarted.instances_with_state()
    row = restarted.db.get_launch(new_id)
    assert row["lambda_instance_id"] == "manifold-trainbox"
    assert row["launched_at"] == row["create_unconfirmed_at"]
    assert row["resolved_at"] is None
    assert row["status"] == "booting"           # and it goes on (Phase 298)
    assert restarted.db.find_launch_by_instance("manifold-trainbox")["id"] == new_id
    await restarted.wait_for_launch(new_id)

    # Past the grace nothing is concluded away, and the running machine is
    # counted under the launch that made it.
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    view = await restarted.instances_with_state()
    assert [(i["id"], i["launch_id"]) for i in view] == [
        ("manifold-trainbox", new_id)]
    row = restarted.db.get_launch(new_id)
    assert row["status"] == "active"
    assert row["resolved_at"] is None
    assert _resolved_audits(restarted) == []

    # Terminating it closes ITS launch. The old launch's settled cost is
    # not touched (it grew from one hour to days in the review's probe).
    await restarted.terminate("manifold-trainbox", force=True)
    assert restarted.db.get_launch(new_id)["status"] == "terminated"
    after = restarted.db.get_launch(old["id"])
    assert after["terminated_at"] == old["terminated_at"]
    assert spend.launch_cost(after, now_iso=utcnow(),
                             live_ids=set()) == old_cost
    await restarted.shutdown()


async def test_an_older_failed_gcp_launch_neither_hides_the_machine_nor_comes_back(
        tmp_path):
    """The same defect with an older launch that FAILED with a machine (a
    boot timeout) and whose machine a sweep later found gone. It hid the
    lost create's machine too, and worse: the orphan rule ("a failed
    launch whose instance is alive is repaired to active") read the new
    machine as the old launch's and brought that launch back. The new
    launch takes its machine, and only the newest row with an instance id
    is ever repaired from it: one machine, one active launch."""
    orch, gcp, registry = _gcp_orchestrator(tmp_path)
    old_id = orch.db.create_launch(
        requested_type="g2-standard-4", region="us-central1-a",
        filesystem="", connection_mode="direct-ssh", hourly_rate_cents=71,
        provider="gcp", created_at="2026-12-09T00:00:00+00:00")
    orch.db.update_launch(
        old_id, status="failed", lambda_instance_id="manifold-trainbox",
        launched_type="g2-standard-4",
        launched_at="2026-12-09T00:00:05+00:00",
        resolved_at="2026-12-09T02:00:00+00:00",
        error="instance manifold-trainbox did not become active within 2400s")

    restarted, new_id = await _gcp_create_cut_off_by_a_restart(
        orch, gcp, registry, instance_type="g2-standard-4",
        region="us-central1-a", filesystem="", provider="gcp",
        name="manifold-trainbox")
    await restarted.instances_with_state()
    await restarted.wait_for_launch(new_id)
    await restarted.instances_with_state()
    new = restarted.db.get_launch(new_id)
    assert new["lambda_instance_id"] == "manifold-trainbox"
    assert new["status"] == "active"
    old = restarted.db.get_launch(old_id)
    assert old["status"] == "failed"
    assert [r["id"] for r in restarted.db.list_launches()
            if r["lambda_instance_id"] == "manifold-trainbox"
            and r["status"] == "active"] == [new_id]
    repaired = [a["detail"] for a in restarted.db.list_audit(limit=50)
                if a["action"] == "orphan_repaired"]
    assert repaired == []
    await restarted.shutdown()


async def test_a_live_launch_of_the_same_gcp_name_still_holds_its_machine(
        tmp_path, monkeypatch):
    """The other side of the rule above. The launch that holds the name
    has NOT ended, so the machine under that name is its own, and a later
    create of the same name that was lost made nothing (GCE refuses a
    second instance of a live name). It is settled as such, and the audit
    row names the machine that was listed instead of saying none was."""
    import app.orchestrator as orchestrator_module
    orch, gcp, _ = _gcp_orchestrator(tmp_path)
    gcp_launch = dict(instance_type="g2-standard-4", region="us-central1-a",
                      filesystem="", provider="gcp", name="manifold-trainbox")
    first = await orch.request_launch(**gcp_launch)
    first = await orch.wait_for_launch(first["id"])
    assert first["status"] == "active"

    async def lost(**kwargs):
        raise httpx.ReadTimeout("lost")

    gcp.launch_instance = lost
    second = await orch.request_launch(**gcp_launch)
    second = await orch.wait_for_launch(second["id"])
    assert second["create_unconfirmed_at"]
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    row = orch.db.get_launch(second["id"])
    assert row["lambda_instance_id"] is None
    assert row["resolved_at"] is not None
    assert orch.db.find_launch_by_instance("manifold-trainbox")["id"] == first["id"]
    (detail,) = _resolved_audits(orch)
    assert "no machine named" not in detail
    assert "carries the instance id of another launch" in detail
    assert f"manifold-trainbox, running, launch {first['id']}" in detail
    await orch.shutdown()


async def test_a_gcp_launch_that_ended_after_the_create_was_sent_keeps_its_machine(
        tmp_path, monkeypatch):
    """The rule turns on WHEN the older launch ended. Its machine held the
    name while the later create was sent (so GCE refused that create),
    and it was terminated only afterwards. A box still listed under the
    name is then not something the lost create made, and is not bound."""
    import app.orchestrator as orchestrator_module
    orch, gcp, _ = _gcp_orchestrator(tmp_path)
    gcp_launch = dict(instance_type="g2-standard-4", region="us-central1-a",
                      filesystem="", provider="gcp", name="manifold-trainbox")
    first = await orch.request_launch(**gcp_launch)
    first = await orch.wait_for_launch(first["id"])
    created = gcp.launch_instance

    async def lost(**kwargs):
        raise httpx.ReadTimeout("lost")

    gcp.launch_instance = lost
    second = await orch.request_launch(**gcp_launch)
    second = await orch.wait_for_launch(second["id"])
    gcp.launch_instance = created
    await orch.terminate("manifold-trainbox", force=True)
    # Stamps have one-second resolution: make "after the create was sent"
    # unmistakable, and leave the box listed as running.
    orch.db.update_launch(first["id"], terminated_at="2099-01-01T00:00:00+00:00")
    gcp.instances["manifold-trainbox"].status = "active"

    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    row = orch.db.get_launch(second["id"])
    assert row["lambda_instance_id"] is None
    assert row["resolved_at"] is not None
    assert orch.db.find_launch_by_instance("manifold-trainbox")["id"] == first["id"]
    await orch.shutdown()


async def test_a_stopping_machine_under_an_ended_gcp_launchs_name_stays_with_it(
        tmp_path, monkeypatch):
    """The limit of the rule, on purpose. A machine listed as STOPPING
    under the name of a launch that has ended may be that launch's own
    machine on its way out (a row is closed when its machine is seen
    stopping). It is not taken for the machine a later lost create of the
    same name made: only a RUNNING machine is. The audit row names it."""
    import app.orchestrator as orchestrator_module
    orch, gcp, _ = _gcp_orchestrator(tmp_path)
    gcp_launch = dict(instance_type="g2-standard-4", region="us-central1-a",
                      filesystem="", provider="gcp", name="manifold-trainbox")
    first = await orch.request_launch(**gcp_launch)
    first = await orch.wait_for_launch(first["id"])
    await orch.terminate("manifold-trainbox", force=True)
    gcp.instances["manifold-trainbox"].status = "terminating"     # still listed

    async def lost(**kwargs):
        raise httpx.ReadTimeout("lost")

    gcp.launch_instance = lost
    second = await orch.request_launch(**gcp_launch)
    await orch.wait_for_launch(second["id"])
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    row = orch.db.get_launch(second["id"])
    assert row["lambda_instance_id"] is None
    assert row["launched_at"] is None
    (detail,) = _resolved_audits(orch)
    assert f"manifold-trainbox, stopped, launch {first['id']}" in detail
    await orch.shutdown()


async def test_where_the_cloud_issues_ids_an_ended_launch_keeps_its_machine(
        tmp_path, mock_client, monkeypatch):
    """Lambda issues the id and never issues it twice, so a row with that
    id is that machine's launch whatever state the row is in. A box whose
    launch was terminated and which the listing still shows running (a
    listing that has not caught up, a terminate that did not take) is NOT
    what a later lost create of the same name made, and is never bound to
    it. The round-four rule applies only where the id is the name."""
    import app.orchestrator as orchestrator_module
    orch = _roomy_orchestrator(tmp_path, mock_client)
    first = await orch.request_launch(instance_type="gpu_1x_a10",
                                      region="us-east-1", filesystem="",
                                      name="serve-Qwen3-8B")
    first = await orch.wait_for_launch(first["id"])
    box = first["lambda_instance_id"]
    await orch.terminate(box, force=True)
    assert orch.db.get_launch(first["id"])["status"] == "terminated"
    mock_client.instances[box].status = "active"      # still listed running

    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"), create=False)
    second = await orch.request_launch(instance_type="gpu_1x_a10",
                                       region="us-east-1", filesystem="",
                                       name="serve-Qwen3-8B")
    await orch.wait_for_launch(second["id"])
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    row = orch.db.get_launch(second["id"])
    assert row["lambda_instance_id"] is None
    assert row["resolved_at"] is not None
    assert orch.db.find_launch_by_instance(box)["id"] == first["id"]
    await orch.shutdown()


async def test_the_resolved_audit_names_a_listed_machine_another_launch_holds(
        tmp_path, mock_client, monkeypatch):
    """Lambda deploy names repeat. An older launch's `serve-<model>` box
    is running and listed; a newer launch of that name lost its create's
    reply and made nothing. Settling the newer one as "nothing was
    started" is sound, but the audit row said "no machine named ... was
    listed, running or stopped" while one was in that very listing."""
    import app.orchestrator as orchestrator_module
    orch = _roomy_orchestrator(tmp_path, mock_client)
    first = await orch.request_launch(instance_type="gpu_1x_a10",
                                      region="us-east-1", filesystem="",
                                      name="serve-Qwen3-8B")
    first = await orch.wait_for_launch(first["id"])
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"), create=False)
    second = await orch.request_launch(instance_type="gpu_1x_a10",
                                       region="us-east-1", filesystem="",
                                       name="serve-Qwen3-8B")
    await orch.wait_for_launch(second["id"])
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    assert orch.db.get_launch(second["id"])["resolved_at"] is not None
    (detail,) = _resolved_audits(orch)
    assert "no machine named" not in detail
    assert (f"{first['lambda_instance_id']}, running, launch {first['id']}"
            in detail)
    assert "nothing was started" in detail
    await orch.shutdown()


async def test_the_resolved_audit_after_an_unchosen_machine_has_gone(
        tmp_path, mock_client, monkeypatch):
    """Two unconfirmed creates of one name and one machine: neither row
    takes it (round three). Once the machine is gone both rows are closed,
    and each audit row used to say no machine of that name was listed
    within the grace, so "nothing was started". One was listed all along,
    and one of the two creates made it. The row now says what happened:
    one was listed, it was not bound to this launch, and why."""
    import app.orchestrator as orchestrator_module
    orch = _roomy_orchestrator(tmp_path, mock_client)
    original = mock_client.launch_instance
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"))
    a = await orch.request_launch(instance_type="gpu_1x_a10",
                                  region="us-east-1", filesystem="",
                                  name="serve-Qwen3-8B")
    await orch.wait_for_launch(a["id"])
    mock_client.launch_instance = original
    _lose_the_reply(mock_client, httpx.ReadTimeout("lost"), create=False)
    b = await orch.request_launch(instance_type="gpu_1x_a10",
                                  region="us-east-1", filesystem="",
                                  name="serve-Qwen3-8B")
    await orch.wait_for_launch(b["id"])
    monkeypatch.setattr(orchestrator_module,
                        "UNCONFIRMED_CREATE_GRACE_SECONDS", 0.0)
    await orch.instances_with_state()
    assert _resolved_audits(orch) == []           # listed: neither is closed

    mock_client.instances.clear()                 # terminated in the console
    await orch.instances_with_state()
    details = _resolved_audits(orch)
    assert len(details) == 2
    for launch_id, other in ((a["id"], b["id"]), (b["id"], a["id"])):
        assert orch.db.get_launch(launch_id)["resolved_at"] is not None
        (detail,) = [d for d in details if d.startswith(f"launch {launch_id}:")]
        assert "nothing was started" not in detail
        assert "was not bound to this launch" in detail
        assert other in detail
    assert orch._ambiguous_creates == {}
    await orch.shutdown()


@pytest.mark.parametrize("refusal", ["capacity", "quota"])
async def test_a_providers_own_refusal_clears_the_create_stamp(
        orchestrator, refusal):
    """Review, round four: nothing checked these two branches. The stamp
    is written before every create call, and a ProviderCapacityError (GCE
    "resource pool exhausted", Shadeform sold out) or any other
    ProviderError (quota, a Shadeform balance refusal, a catalog miss) is
    a KNOWN answer: nothing was started. Left on the row, the stamp would
    make a refused launch read as an unconfirmed create: autowake would
    answer launch_outcome_unknown, and the sweep would bind any machine
    of the same name to it."""
    from app import autowake
    from app.providers.base import ProviderCapacityError, ProviderError
    error = (ProviderCapacityError("GCE has no L4 capacity in this zone")
             if refusal == "capacity"
             else ProviderError("GPU quota exceeded for L4"))
    stamped = []

    async def refuse(**kwargs):
        # The stamp IS there while the call is in flight.
        stamped.append(orchestrator.db.list_launches()[0][
            "create_unconfirmed_name"])
        raise error

    orchestrator.providers.get_provider("lambda").launch_instance = refuse
    launch = await orchestrator.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data", name="trainbox")
    final = await orchestrator.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert stamped and set(stamped) == {"trainbox"}
    # Capacity is retried, any other refusal is not.
    assert (len(stamped) > 1) is (refusal == "capacity")
    assert final["create_unconfirmed_at"] is None
    assert final["create_unconfirmed_name"] is None
    assert not autowake.create_unconfirmed(final)
    assert not autowake.machine_may_be_up(final)
