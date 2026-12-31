"""Phase 102: the account's default provider, and everything it must NOT move.

The feature is one sentence: say "this project runs on GCP" once, and every
client that does not name a cloud follows - no agent has to learn anything.
Which makes the interesting tests the ones about what a flip may not touch:
a job queued for a Lambda GPU, a watch on the Lambda catalog, an autopilot
run picking from the Lambda ladder, and a cluster.

Everything runs against mocks. The GCP provider that create_app registers in
tests is the REAL one with no project id (main.py registers 'gcp' either way),
which is exactly the unconfigured case one test wants; the others swap the
mock GCP provider in behind the same registered name.
"""

import json

import pytest
from fastapi.testclient import TestClient

import app.mcp_server as mcp_server
from app.config import Guardrails
from app.orchestrator import LaunchRejected
from app.providers.base import ProviderError, ProviderUnavailable
from app.providers.gcp_provider import MockGCPProvider
from tests.conftest import launch_calls, wait_for_launch_status
from tests.test_autopilot import ScriptedBrain, build_app, make_brain_instance, wait_run
from tests.test_uploads import until

# A target the mock GCP catalog can actually satisfy. Nothing about it is
# valid on Lambda, which is the point: a launch that lands on the wrong
# cloud fails on the instance type, loudly.
GCP_TARGET = {"instance_type": "g2-standard-4", "region": "us-central1",
              "filesystem": ""}
LAMBDA_TARGET = {"instance_type": "gpu_1x_a10", "region": "us-east-1",
                 "filesystem": "manifold-data"}


def use_mock_gcp(client) -> MockGCPProvider:
    """Swap the registered-but-unconfigured GCP provider for the mock one.

    create_app already registers 'gcp' (unconfigured in tests), so this
    replaces the object behind a name the resolver will look up either way -
    the same seam tests/test_reconcile.py builds registries with.
    """
    provider = MockGCPProvider()
    orchestrator = client.app.state.orchestrator
    orchestrator.providers.register("gcp", provider)
    for disk in provider.volumes.values():      # as main.py does in mock mode
        if orchestrator.db.get_volume(disk["name"]) is None:
            orchestrator.db.create_volume(
                name=disk["name"], zone=disk["zone"], size_gb=disk["size_gb"])
    return provider


def stored_gcp_watch(client, *, auto_launch: bool = False,
                     filesystem: str | None = None) -> str:
    """A GCP capacity watch as an older build stored it. POST /watches
    refuses one now (GCP's API does not report capacity, so it could never
    fire); the checker still has to deal honestly with rows already in the
    database, which is what the tests using this cover."""
    return client.app.state.orchestrator.db.create_watch(
        instance_type="g2-standard-4", region="us-central1-a",
        filesystem=filesystem, auto_launch=auto_launch, provider="gcp")


def set_default_provider(client, name: str):
    resp = client.put("/preferences", json={"providers":
                                            {"default_provider": name}})
    assert resp.status_code == 200, resp.text
    assert resp.json()["preferences"]["providers"]["default_provider"] == name


def launch_row(client, launch_id: str) -> dict:
    resp = client.get(f"/launches/{launch_id}")
    assert resp.status_code == 200, resp.text
    return resp.json()


# -- the default itself ---------------------------------------------------------


def test_shipped_default_is_lambda_and_an_omitted_provider_still_gets_it(
    client, mock_client
):
    """The pin on today's behaviour: a client that never names a provider
    (every pre-Phase-102 bridge) lands on Lambda exactly as before."""
    assert client.get("/preferences").json()[
        "preferences"]["providers"]["default_provider"] == "lambda"

    resp = client.post("/instances", json=LAMBDA_TARGET)
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active"
    assert launch["provider"] == "lambda"
    assert len(mock_client.launch_calls) == 1


def test_flip_routes_an_omitted_provider_to_the_new_cloud(client, mock_client):
    gcp = use_mock_gcp(client)
    set_default_provider(client, "gcp")

    resp = client.post("/instances", json=GCP_TARGET)
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active", launch.get("error")
    # The ROW carries the resolved name, never null: every later reader (boot
    # poll, reconcile sweep, spend attribution) asks the row which cloud.
    assert launch["provider"] == "gcp"
    assert len(gcp.instances) == 1
    # ...and Lambda was never called.
    assert mock_client.launch_calls == []


@pytest.mark.parametrize("path, body", [
    ("/instances", {**LAMBDA_TARGET, "filesystem": "Manifold-Data"}),
    ("/clusters/launch", {**LAMBDA_TARGET, "node_count": 1}),
    ("/tasks", {"template": "gpu-smoke", "parameters": {}, "auto_manage": True,
                "gpu_type": "gpu_1x_a10", "region": "us-east-1",
                "filesystem": "manifold-data"}),
    ("/watches", {"instance_type": "gpu_1x_a10", "region": "us-east-1"}),
])
def test_a_machine_of_another_cloud_is_named_as_such(client, mock_client, path, body):
    """Phase 571, seen on 2026-12-30: an agent chose from Lambda's list and left
    the cloud out. With Google as the default it read that its filesystem "is
    not a usable volume name"."""
    use_mock_gcp(client)
    set_default_provider(client, "gcp")
    assert client.get("/launch-options?provider=lambda").status_code == 200

    refused = client.post(path, json=body)
    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == (
        "gpu_1x_a10 is a machine type of Lambda AI. No cloud was named, so this would go "
        "to Google Cloud, the default cloud. Name the one you mean: provider 'lambda'.")
    assert mock_client.launch_calls == []
    # What it says to do works.
    named = client.post(path, json={**body, "provider": "lambda",
                                    "filesystem": "manifold-data"})
    assert named.status_code < 300, named.text


@pytest.mark.parametrize("more", [{}, {"template": "gpu-smoke", "parameters": {}, "auto_manage": True}])
def test_autopilot_is_told_the_cloud_it_forgot(tmp_path, mock_client, mock_storage,
                                               mock_sidecar, more):
    action, args = "run_job" if more else "launch_gpu", {**LAMBDA_TARGET, **more}
    brain = ScriptedBrain([json.dumps({"action": action, "args": args}) for action, args in (
        ("list_instance_types", {"provider": "lambda"}), (action, args),
        (action, {**args, "provider": "lambda"}), ("done", {"summary": "ok"}))])
    app = build_app(tmp_path, mock_client, mock_storage, mock_sidecar, brain,
                    guardrails=Guardrails(max_concurrent_instances=4, max_hourly_spend_usd=20))
    with TestClient(app) as client:
        model = make_brain_instance(client)
        use_mock_gcp(client)
        set_default_provider(client, "gcp")
        client.app.state.orchestrator.db._execute("DELETE FROM machine_types")
        run_id = client.post("/autopilot/runs", json={
            "goal": "a GPU", "brain_instance_id": model, "approve_actions": []}).json()["run"]["id"]
        assert wait_run(client, run_id)["status"] == "succeeded"
        _, refused, taken, _ = client.get(f"/autopilot/runs/{run_id}").json()["steps"]
        assert "is a machine type of Lambda AI" in json.dumps(refused["result"])
        assert "error" not in taken["result"], taken["result"]


OTHERS = (" No cloud was named, so this went to Google Cloud, the default. "
          "Also set up: Lambda AI (provider 'lambda').")


@pytest.mark.parametrize("why", ["expired", "not set up"])
def test_a_default_cloud_that_is_out_names_the_others(client, mock_client, monkeypatch, why):
    """Phase 573: an agent read "your Google login has expired" and could not
    know that Lambda was there."""
    gcp = use_mock_gcp(client)
    set_default_provider(client, "gcp")
    said = f"Google Cloud: {why}."
    if why == "expired":
        async def silent():
            raise ProviderUnavailable(said)
        monkeypatch.setattr(gcp, "list_instance_types", silent)
    else:
        monkeypatch.setattr(gcp, "unconfigured_reason", lambda: said)

    def told(answer):
        body = answer.json()
        return body.get("unavailable_reason") or body["detail"]
    assert told(client.get("/launch-options")) == said + OTHERS
    assert told(client.post("/instances", json=GCP_TARGET)) == said + OTHERS
    job = {"template": "whisper-batch", "auto_manage": True, "gpu_type": "g2-standard-4",
           "parameters": {"input_dir": "inbox", "model_size": "small"},
           "region": "us-central1-a", "filesystem": "manifold-data"}
    assert told(client.post("/tasks", json=job)) == said + OTHERS
    assert told(client.post("/tasks", json={**job, "provider": "gcp"})) == said
    # Whoever named it wants to know about that cloud only.
    assert told(client.get("/launch-options?provider=gcp")) == said
    assert told(client.post("/instances", json={**GCP_TARGET, "provider": "gcp"})) == said

    act = client.app.state.autopilot._act_list_instance_types
    with pytest.raises(LaunchRejected) as refused:
        client.portal.call(act, {})
    assert str(refused.value) == said + OTHERS
    # With nothing else set up there is nothing to add.
    monkeypatch.setattr(client.app.state.orchestrator.providers.get_provider("lambda"),
                        "unconfigured_reason", lambda: "no key")
    monkeypatch.setattr(client.app.state.orchestrator.providers.get_provider("shadeform"),
                        "unconfigured_reason", lambda: "no key")
    assert told(client.get("/launch-options")) == said


def test_a_type_that_no_cloud_has_is_still_an_unknown_type(client):
    use_mock_gcp(client)
    set_default_provider(client, "gcp")
    client.get("/launch-options?provider=lambda")
    refused = client.post("/instances", json={**GCP_TARGET, "instance_type": "gpu_9x_none"})
    assert refused.status_code == 400 and "Unknown instance type" in refused.text


def test_an_explicit_provider_always_beats_the_default(client, mock_client):
    """Both directions: the default never overrides a caller who said which
    cloud they meant."""
    gcp = use_mock_gcp(client)
    set_default_provider(client, "gcp")

    resp = client.post("/instances", json={**LAMBDA_TARGET,
                                           "provider": "lambda"})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["provider"] == "lambda"
    assert len(mock_client.launch_calls) == 1
    assert gcp.instances == {}


def test_explicit_gcp_under_a_lambda_default(client, mock_client):
    gcp = use_mock_gcp(client)
    resp = client.post("/instances", json={**GCP_TARGET, "provider": "gcp"})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["provider"] == "gcp"
    assert len(gcp.instances) == 1
    assert mock_client.launch_calls == []


def test_unknown_provider_is_refused_at_the_preferences_route(client):
    """Refused, not clamped: a silently-ignored write reads as saved and
    then sends every default launch to the old cloud."""
    resp = client.put("/preferences",
                      json={"providers": {"default_provider": "azure"}})
    assert resp.status_code == 422, resp.text
    detail = resp.json()["detail"]
    assert "azure" in detail
    # The refusal names what WOULD work.
    assert "gcp" in detail and "lambda" in detail
    # And nothing was stored.
    assert client.get("/preferences").json()[
        "preferences"]["providers"]["default_provider"] == "lambda"


def test_registered_providers_are_published_for_the_settings_control(client):
    """The Settings control renders from this list instead of hardcoding
    names, so it can never offer a cloud the launch path would refuse."""
    assert client.get("/preferences").json()["registered_providers"] == [
        "gcp", "lambda", "shadeform"]


# -- what a flip must not move --------------------------------------------------


def test_auto_managed_job_stays_on_lambda_after_a_flip(tmp_path):
    """A job queued against a Lambda gpu_type, region and filesystem must
    launch on Lambda no matter what the account default says afterwards.

    Phase 114: the cloud is now RESOLVED AT SUBMISSION and frozen on the
    task (tasks.provider) instead of being hardcoded to Lambda - which is
    what lets a GCP job auto-manage at all. The Phase 102 promise is the
    same: a flip after queueing moves nothing."""
    from app.sidecar_client import MockSidecarClient
    from tests.test_auto_manage import _app, _fast, _queue_auto, _wait_lifecycle

    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(app) as client:
        gcp = use_mock_gcp(client)

        task_id = _queue_auto(client).json()["task"]["id"]
        assert client.get(f"/tasks/{task_id}").json()["provider"] == "lambda"
        set_default_provider(client, "gcp")
        task = _wait_lifecycle(
            client, task_id,
            ("launching", "ready", "running", "syncing", "done", "failed"))
        assert task["launch_id"], task
        assert launch_row(client, task["launch_id"])["provider"] == "lambda"
        assert gcp.instances == {}
        assert len(launch_calls(mock)) == 1


def test_an_explicit_lambda_job_under_a_gcp_default_stays_on_lambda(tmp_path):
    from app.sidecar_client import MockSidecarClient
    from tests.test_auto_manage import _app, _fast, _wait_lifecycle

    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(app) as client:
        gcp = use_mock_gcp(client)
        set_default_provider(client, "gcp")
        r = client.post("/tasks", json={
            "template": "whisper-batch", "parameters": {}, "auto_manage": True,
            "gpu_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": "manifold-data", "provider": "lambda"})
        assert r.status_code == 202, r.text
        task = _wait_lifecycle(
            client, r.json()["task"]["id"],
            ("launching", "ready", "running", "syncing", "done", "failed"))
        assert launch_row(client, task["launch_id"])["provider"] == "lambda"
        assert gcp.instances == {}


def test_an_unnamed_auto_managed_job_follows_the_default_at_submission(
        tmp_path):
    """Same rule as POST /instances: no provider named = the account
    default, resolved when the job is SUBMITTED. Under a GCP default a
    Lambda type is refused at enqueue with the cloud named, instead of
    being launched on Lambda behind the user's back."""
    from app.sidecar_client import MockSidecarClient
    from tests.test_auto_manage import _app, _fast, _queue_auto

    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(app) as client:
        use_mock_gcp(client)
        set_default_provider(client, "gcp")
        r = _queue_auto(client)
        assert r.status_code == 400, r.text
        assert "at Google Cloud" in r.json()["detail"]
        assert "gpu_1x_a10" in r.json()["detail"]
        assert mock.launch_calls == []


def test_an_auto_managed_job_can_launch_on_gcp(tmp_path):
    """Phase 114: _auto_launch used to hardcode Lambda, so a GCP job could
    never auto-manage. It now launches on the cloud recorded at submission."""
    from app.sidecar_client import MockSidecarClient
    from tests.test_auto_manage import _app, _fast, _wait_lifecycle

    app, mock = _app(_fast(tmp_path), sidecar=MockSidecarClient(unpersisted=[]))
    with TestClient(app) as client:
        gcp = use_mock_gcp(client)
        r = client.post("/tasks", json={
            "template": "whisper-batch", "parameters": {}, "auto_manage": True,
            "gpu_type": "g2-standard-4", "region": "us-central1-a",
            "filesystem": "manifold-vol-demo", "provider": "gcp"})
        assert r.status_code == 202, r.text
        task_id = r.json()["task"]["id"]
        assert client.get(f"/tasks/{task_id}").json()["provider"] == "gcp"
        task = _wait_lifecycle(
            client, task_id,
            ("launching", "ready", "running", "syncing", "done", "failed"))
        assert task["launch_id"], task
        assert launch_row(client, task["launch_id"])["provider"] == "gcp"
        assert mock.launch_calls == []


def test_capacity_watch_auto_launch_stays_on_lambda_after_a_flip(
    tmp_path, mock_storage, mock_sidecar
):
    """The watch polls the LAMBDA catalog and fires on Lambda capacity;
    spending that evidence on another cloud would be a non-sequitur. Phase
    114 records the watch's cloud at creation (watches.provider), so a flip
    afterwards moves nothing."""
    from copy import deepcopy

    from app.lambda_api import DEFAULT_MOCK_TYPES, MockLambdaClient
    from tests.test_watches import make_watch_app, wait_until

    # The catalog is deep-copied because this test mutates a type's
    # capacity: MockLambdaClient shallow-copies the module-level
    # DEFAULT_MOCK_TYPES, so editing an entry in place would follow the
    # process into every later test file.
    mock_client = MockLambdaClient(
        instance_types=deepcopy(DEFAULT_MOCK_TYPES))
    mock_client.instance_types["gpu_1x_a10"].regions_with_capacity = []
    app = make_watch_app(tmp_path, mock_client, mock_storage, mock_sidecar,
                         auto_launch_enabled=True)
    with TestClient(app) as client:
        gcp = use_mock_gcp(client)

        watch = client.post("/watches", json={
            **LAMBDA_TARGET, "auto_launch": True,
        }).json()["watch"]
        assert watch["provider"] == "lambda"
        set_default_provider(client, "gcp")
        mock_client.instance_types["gpu_1x_a10"].regions_with_capacity = [
            "us-east-1"]

        wait_until(
            lambda: next(w for w in client.get("/watches").json()["watches"]
                         if w["id"] == watch["id"])["status"] == "launched",
            message="watch auto-launch",
        )
        assert len(launch_calls(mock_client)) == 1
        assert gcp.instances == {}


def test_a_gcp_watch_reads_the_gcp_catalog_and_claims_no_capacity(
        tmp_path, mock_storage, mock_sidecar):
    """Phase 114: a watch records its cloud and the checker reads THAT
    cloud's catalog, not Lambda's.

    This test used to assert that the GCP watch turned 'available' on its
    first poll. That was the defect, pinned as a success: GCP's catalog
    lists the zones a type is SOLD in, so the "match" was a capacity
    reading nobody had made. The watch now becomes 'unanswerable' and the
    checker says, once, that this cloud's catalog cannot answer it. That
    audit row is also the proof the GCP catalog was the one read: Lambda's
    has no g2-standard-4, and a type a catalog does not list is silence,
    not this row. (tests/test_premerge_dispatcher.py covers the auto-launch
    and notification side.)"""
    from tests.test_watches import make_watch_app, wait_until
    from app.lambda_api import MockLambdaClient

    app = make_watch_app(tmp_path, MockLambdaClient(), mock_storage,
                         mock_sidecar, auto_launch_enabled=False)
    with TestClient(app) as client:
        use_mock_gcp(client)
        watch_id = stored_gcp_watch(client)

        def audited():
            return [e for e in client.get("/audit").json()["entries"]
                    if e["action"] == "capacity_watch_unanswerable"]
        wait_until(lambda: audited(), message="gcp watch read")
        assert "the gcp catalog" in audited()[0]["detail"]
        watch = next(w for w in client.get("/watches").json()["watches"]
                     if w["id"] == watch_id)
        assert watch["status"] == "unanswerable"


def test_autopilot_launch_names_its_cloud_and_a_flip_cannot_move_it(
    tmp_path, mock_client, mock_storage, mock_sidecar
):
    """The brain picks an instance type from the catalog it was shown and
    passes that catalog's provider back (Phase 114: the observation names
    the cloud). The toggle must not send that choice elsewhere."""
    from tests.test_autopilot import (
        ScriptedBrain, build_app, make_brain_instance, wait_run,
    )

    brain = ScriptedBrain([
        '{"action": "launch_gpu", "args": {"instance_type": "gpu_1x_a10",'
        ' "region": "us-east-1", "filesystem": "manifold-data",'
        ' "provider": "lambda"}}',
        '{"action": "done", "args": {"summary": "Launched an A10."}}',
    ])
    app = build_app(
        tmp_path, mock_client, mock_storage, mock_sidecar, brain,
        guardrails=Guardrails(max_concurrent_instances=2,
                              max_hourly_spend_usd=4.00),
    )
    with TestClient(app) as client:
        # The brain's own box launches BEFORE the flip, as it would in life.
        brain_id = make_brain_instance(client)
        gcp = use_mock_gcp(client)
        set_default_provider(client, "gcp")

        run_id = client.post("/autopilot/runs", json={
            "goal": "Launch an A10 in us-east-1.",
            "brain_instance_id": brain_id,
            "approve_actions": [],
        }).json()["run"]["id"]
        run = wait_run(client, run_id)

        assert run["status"] == "succeeded", run
        assert len(launch_calls(mock_client, 2)) == 2   # brain box + the new one
        assert gcp.instances == {}


def test_autopilot_lists_and_launches_on_gcp(
    tmp_path, mock_client, mock_storage, mock_sidecar
):
    """Phase 114: list_instance_types read Lambda's catalog and launch_gpu
    hardcoded Lambda, so Autopilot could never touch GCP."""
    from tests.test_autopilot import (
        ScriptedBrain, build_app, make_brain_instance, wait_run,
    )

    brain = ScriptedBrain([
        '{"action": "list_instance_types", "args": {"provider": "gcp"}}',
        '{"action": "launch_gpu", "args": {"instance_type": "g2-standard-4",'
        ' "region": "us-central1", "filesystem": "", "provider": "gcp"}}',
        '{"action": "done", "args": {"summary": "Launched an L4."}}',
    ])
    app = build_app(
        tmp_path, mock_client, mock_storage, mock_sidecar, brain,
        guardrails=Guardrails(max_concurrent_instances=2,
                              max_hourly_spend_usd=4.00),
    )
    with TestClient(app) as client:
        brain_id = make_brain_instance(client)
        gcp = use_mock_gcp(client)
        run_id = client.post("/autopilot/runs", json={
            "goal": "Launch an L4 on GCP.",
            "brain_instance_id": brain_id,
            "approve_actions": [],
        }).json()["run"]["id"]
        run = wait_run(client, run_id)
        assert run["status"] == "succeeded", run
        steps = client.get(f"/autopilot/runs/{run_id}").json()["steps"]
        listed = next(st for st in steps
                      if st["action"] == "list_instance_types")
        assert listed["result"]["provider"] == "gcp"
        assert "g2-standard-4" in listed["result"]["instance_types"]
        assert len(gcp.instances) == 1


def test_cluster_launch_with_an_explicit_provider_stays_there(
        client, mock_client):
    """An explicit provider always wins on /clusters/launch."""
    use_mock_gcp(client)
    set_default_provider(client, "gcp")

    resp = client.post("/clusters/launch", json={
        **LAMBDA_TARGET, "node_count": 1, "name": "pinned",
        "provider": "lambda",
    })
    assert resp.status_code == 200, resp.text
    rows = client.get("/launches").json()["launches"]
    assert rows and all(r["provider"] == "lambda" for r in rows)


def test_cluster_launch_follows_the_default_provider(client, mock_client):
    """Phase 114: the route hardcoded 'lambda' (and a dead nested request
    model shadowed it). Omitted now means the account default, exactly like
    POST /instances."""
    gcp = use_mock_gcp(client)
    set_default_provider(client, "gcp")

    resp = client.post("/clusters/launch", json={
        **GCP_TARGET, "node_count": 1, "name": "follows"})
    assert resp.status_code == 200, resp.text
    rows = client.get("/launches").json()["launches"]
    assert rows and all(r["provider"] == "gcp" for r in rows)
    assert mock_client.launch_calls == []
    assert len(gcp.instances) == 1


def test_cluster_launch_refuses_an_unknown_provider(client):
    resp = client.post("/clusters/launch", json={
        **LAMBDA_TARGET, "node_count": 1, "provider": "azure"})
    assert resp.status_code == 400, resp.text
    assert "azure" in resp.json()["detail"]


# -- honest refusals ------------------------------------------------------------


def test_unconfigured_gcp_says_so_instead_of_offering_no_instance_types(client):
    """The empty-catalog trap: an unconfigured provider lists nothing, and
    'Valid types: ' sends the reader hunting a typo that is not there."""
    set_default_provider(client, "gcp")     # the real, project-less provider

    resp = client.post("/instances", json=GCP_TARGET)
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert "not configured yet" in detail
    assert "gcloud auth application-default login" in detail
    assert "Valid types" not in detail


def test_a_default_naming_a_provider_this_backend_lacks_is_refused(client, db):
    """A stored preference outlives the registry that validated it (a
    de-registered provider, a hand-edited file). The refusal names the
    providers that do exist rather than 500ing from inside the registry."""
    db.set_preferences("preferences", {"providers":
                                       {"default_provider": "azure"}})
    client.app.state.orchestrator.prefs._cached = None

    resp = client.post("/instances", json=LAMBDA_TARGET)
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert "azure" in detail and "gcp, lambda" in detail


class _UnreadableCatalog(MockGCPProvider):
    """A provider whose catalog cannot be READ - the expired-ADC case."""

    FIX = ("Your Google login on this computer has expired. "
           "Run `gcloud auth application-default login` to sign in again.")

    async def list_instance_types(self):
        raise ProviderUnavailable(self.FIX)


class _UnreadableFleet(MockGCPProvider):
    """Catalog fine, but the account itself cannot be listed."""

    async def list_instances(self, *, fresh: bool = False):
        raise ProviderUnavailable(_UnreadableCatalog.FIX)


class _RefusingProvider(MockGCPProvider):
    """A provider that answers, with a problem (quota, bad config)."""

    async def list_instance_types(self):
        raise ProviderError("GPU quota in us-central1 is 0. Request an "
                            "increase in the Cloud console.")


def test_a_provider_that_cannot_be_read_is_a_503_carrying_its_own_fix(client):
    client.app.state.orchestrator.providers.register("gcp",
                                                     _UnreadableCatalog())
    set_default_provider(client, "gcp")

    resp = client.post("/instances", json=GCP_TARGET)
    assert resp.status_code == 503, resp.text
    # The one command that fixes it survives the trip intact.
    assert resp.json()["detail"].startswith(_UnreadableCatalog.FIX)


def test_a_guard_that_cannot_see_the_fleet_refuses_rather_than_guessing_zero(
    client
):
    """The guard's baseline is live instances. 'I could not list them' must
    never be rounded down to 'none are running' - that is the reading that
    spends money."""
    client.app.state.orchestrator.providers.register("gcp", _UnreadableFleet())
    set_default_provider(client, "gcp")

    resp = client.post("/instances", json=GCP_TARGET)
    assert resp.status_code == 503, resp.text
    detail = resp.json()["detail"]
    assert "Cannot check what is already running" in detail
    assert "gcloud auth application-default login" in detail


def test_a_provider_error_is_a_502_with_the_providers_message(client):
    client.app.state.orchestrator.providers.register("gcp",
                                                     _RefusingProvider())
    resp = client.post("/instances", json={**GCP_TARGET, "provider": "gcp"})
    assert resp.status_code == 502, resp.text
    assert "GPU quota in us-central1 is 0" in resp.json()["detail"]


# -- launch options follow the flip ---------------------------------------------


def test_launch_options_are_lambda_and_say_so_by_default(client):
    body = client.get("/launch-options").json()
    assert body["provider"] == "lambda"
    assert body["targets"]
    assert {t["provider"] for t in body["targets"]} == {"lambda"}
    assert "unavailable_reason" not in body


def test_launch_options_follow_the_default_provider(client):
    use_mock_gcp(client).volumes.clear()
    set_default_provider(client, "gcp")

    body = client.get("/launch-options").json()
    assert body["provider"] == "gcp"
    assert {t["provider"] for t in body["targets"]} == {"gcp"}
    from app.providers import gcp_catalog
    assert {t["instance_type"] for t in body["targets"]} == set(
        gcp_catalog.BY_NAME)
    # A project without data volumes: every target is honestly scratch-only.
    assert all(t["filesystem"] is None for t in body["targets"])
    # A target copied straight into a launch works, which is the whole
    # reason this route had to follow the toggle.
    top = body["targets"][0]
    resp = client.post("/instances", json={
        "instance_type": top["instance_type"], "region": top["region"],
        "filesystem": ""})
    assert resp.status_code == 202, resp.text


def test_launch_options_can_be_asked_about_another_provider(client):
    use_mock_gcp(client)
    set_default_provider(client, "gcp")

    body = client.get("/launch-options?provider=lambda").json()
    assert body["provider"] == "lambda"
    assert {t["provider"] for t in body["targets"]} == {"lambda"}

    unknown = client.get("/launch-options?provider=azure")
    assert unknown.status_code == 422, unknown.text
    assert "azure" in unknown.json()["detail"]


def test_launch_options_for_an_unconfigured_cloud_say_why_it_is_empty(client):
    """An empty target list is indistinguishable from 'no capacity anywhere'
    unless the reason is present."""
    body = client.get("/launch-options?provider=gcp").json()
    assert body["provider"] == "gcp"
    assert body["targets"] == []
    assert "not configured yet" in body["unavailable_reason"]


# -- every cloud counts (Phase 114) ---------------------------------------------


def test_a_running_box_on_one_cloud_holds_the_slot_against_another(
        client, mock_client):
    """Phase 114 reverses the Phase 102 asymmetry: the concurrency and
    budget limits are the ACCOUNT's. With the default limit of one, a
    running Lambda box refuses a GCP launch, and the refusal says where the
    load is."""
    gcp = use_mock_gcp(client)
    first = client.post("/instances", json=LAMBDA_TARGET)
    wait_for_launch_status(client, first.json()["launch"]["id"])

    refused = client.post("/instances", json={**GCP_TARGET,
                                              "provider": "gcp"})
    assert refused.status_code == 409, refused.text
    detail = refused.json()["detail"]
    assert "Concurrency guard" in detail
    assert "lambda: 1 running" in detail
    assert gcp.instances == {}


def test_other_cloud_spend_counts_toward_the_budget(client, mock_client):
    """The budget half of the same rule: a GCP box's $/hr is part of the
    hourly spend a Lambda launch is judged against."""
    gcp = use_mock_gcp(client)
    client.put("/preferences", json={"guardrails": {
        "max_concurrent_instances": 5, "max_hourly_spend_usd": 4.0}})
    # An A100 40GB on GCP (shelf price $3.67/hr) fits a $4 budget alone;
    # any Lambda GPU on top of it does not.
    big = client.post("/instances", json={
        "instance_type": "a2-highgpu-1g", "region": "us-central1",
        "filesystem": "", "provider": "gcp"})
    wait_for_launch_status(client, big.json()["launch"]["id"])
    assert len(gcp.instances) == 1

    resp = client.post("/instances", json=LAMBDA_TARGET)
    assert resp.status_code == 409, resp.text
    assert "Budget guard" in resp.json()["detail"]


class _UnlistableGCP(MockGCPProvider):
    """A configured GCP whose instance listing cannot be read."""

    async def list_instances(self, *, fresh: bool = False):
        raise ProviderUnavailable("GCP credentials expired; run `gcloud "
                                  "auth application-default login`")


def test_an_unreadable_other_cloud_is_a_floor_not_zero(client, mock_client,
                                                       db):
    """A cloud the guard cannot list neither vetoes the launch (the Phase
    102 worry) nor reads as empty (the hard rule): its floor is the
    launches Manifold still tracks there, and the response says the count
    was a floor."""
    client.app.state.orchestrator.providers.register("gcp", _UnlistableGCP())
    launch_id = db.create_launch(
        requested_type="g2-standard-4", region="us-central1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=71, provider="gcp")
    db.update_launch(launch_id, status="active",
                     lambda_instance_id="gcp-tracked-1")

    resp = client.post("/instances", json=LAMBDA_TARGET)
    # Limit 1, and the tracked GCP box is the one: refused, not admitted
    # on a guessed zero.
    assert resp.status_code == 409, resp.text
    assert "gcp: 1 tracked" in resp.json()["detail"]


def test_an_unreadable_other_cloud_with_nothing_tracked_admits_with_a_warning(
        client, mock_client):
    client.app.state.orchestrator.providers.register("gcp", _UnlistableGCP())
    resp = client.post("/instances", json=LAMBDA_TARGET)
    assert resp.status_code == 202, resp.text
    warning = resp.json()["launch"].get("cross_provider_warning")
    assert warning and "gcp could not be listed" in warning
    assert "may under-count" in warning
    audit = client.get("/audit").json()["entries"]
    assert any(e["action"] == "capacity_cross_provider_unverified"
               for e in audit)


def test_an_unconfigured_other_cloud_adds_nothing_and_says_nothing(
        client, mock_client):
    """The common case - Lambda only, GCP never set up - must not grow a
    warning on every launch: nothing can be running where nothing is
    configured and nothing is tracked."""
    resp = client.post("/instances", json=LAMBDA_TARGET)
    assert resp.status_code == 202, resp.text
    assert "cross_provider_warning" not in resp.json()["launch"]


def test_pending_rows_count_across_every_cloud(client, db):
    """The other half of the asymmetry: a launch already ADMITTED but not
    yet visible on any cloud is Manifold's own commitment to spend, and it
    counts wherever it was made."""
    use_mock_gcp(client)
    db.create_launch(
        requested_type="g2-standard-4", region="us-central1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=70, provider="gcp",
    )

    resp = client.post("/instances", json=LAMBDA_TARGET)
    assert resp.status_code == 409, resp.text
    assert "Concurrency guard" in resp.json()["detail"]


# -- the bridge -----------------------------------------------------------------


@pytest.fixture
async def mcp_wired(tmp_path, mock_client, mock_storage, mock_sidecar):
    """The MCP bridge pointed at a real in-process app (see test_mcp.py)."""
    import httpx
    from asgi_lifespan import LifespanManager
    from app.main import create_app
    from tests.conftest import make_settings, mock_connect_fn

    app = create_app(
        make_settings(tmp_path),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
    )
    async with LifespanManager(app) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test",
        )
        yield app
        await mcp_server._client.aclose()
        mcp_server._client = old


async def test_mcp_launch_omits_provider_unless_asked(mcp_wired, mock_client):
    """The bridge sends no provider by default (so the account default
    decides) and passes one through verbatim when an agent overrides."""
    result = await mcp_server.launch_gpu(
        **LAMBDA_TARGET, purpose="provider-toggle test",
        note="default provider")
    assert "error" not in result, result
    assert result["launch"]["provider"] == "lambda"

    override = await mcp_server.launch_gpu(
        **GCP_TARGET, provider="gcp", purpose="provider-toggle test",
        note="explicit override")
    # GCP is unconfigured in this wiring, so the override is REFUSED - and
    # the refusal proves the name travelled (a dropped provider would have
    # launched on Lambda instead).
    assert "not configured yet" in override["error"], override
    await until(lambda: mock_client.launch_calls)
    assert len(mock_client.launch_calls) == 1


async def test_mcp_launch_options_name_their_cloud(mcp_wired):
    body = await mcp_server.list_launch_options(note="where can I launch")
    assert body["provider"] == "lambda"
    assert {t["provider"] for t in body["targets"]} == {"lambda"}

    gcp = await mcp_server.list_launch_options(provider="gcp",
                                               note="and on Google?")
    assert gcp["provider"] == "gcp"
    assert "not configured yet" in gcp["unavailable_reason"]


# -- the flip reaches a running backend with no restart -------------------------


def test_a_flip_takes_effect_on_the_very_next_launch(client, mock_client):
    """No restart, no re-threading: the preference is read at launch time,
    which is what lets one toggle reach agents already running."""
    gcp = use_mock_gcp(client)
    # Two slots: since Phase 114 the Lambda box below holds one against
    # the GCP launch too (every cloud counts).
    client.put("/preferences", json={"guardrails": {
        "max_concurrent_instances": 2}})

    first = client.post("/instances", json=LAMBDA_TARGET)
    launch = wait_for_launch_status(client, first.json()["launch"]["id"])
    assert launch["provider"] == "lambda"

    set_default_provider(client, "gcp")
    second = client.post("/instances", json=GCP_TARGET)
    assert second.status_code == 202, second.text
    assert second.json()["launch"]["provider"] == "gcp"
    wait_for_launch_status(client, second.json()["launch"]["id"])
    assert len(gcp.instances) == 1


def test_a_catalog_that_cannot_be_read_says_the_fix_not_http_500(client):
    """The launch form's FIRST call is the catalog, so this route decides
    what the whole panel says when Google cannot be reached.

    `_catalog_for` called the provider with no translation, so an expired
    ADC - the ordinary case, refresh tokens age out - left ProviderUnavailable
    to propagate as a bare 500, and the form rendered its entire body as the
    string "HTTP 500". The provider layer had already written the sentence
    that fixes it; the route threw it away. Reported by the owner from the
    front page on 2026-08-19 and reproduced against a credential-less
    backend.
    """
    client.app.state.orchestrator.providers.register("gcp",
                                                     _UnreadableCatalog())

    for route in ("/instance-types?provider=gcp", "/gpu-guide?provider=gcp"):
        resp = client.get(route)
        assert resp.status_code == 503, f"{route}: {resp.text}"
        # The one command that fixes it survives the trip intact.
        assert resp.json()["detail"] == _UnreadableCatalog.FIX

    # Lambda's catalog is untouched: one cloud being unreachable must not
    # take the other one's launch form down with it.
    assert client.get("/instance-types").status_code == 200
