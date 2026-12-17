"""Pre-merge fix pass, second round (the `bridge` group): one regression
test per defect the review confirmed, plus the follow-ups the first round
handed over.

Everything here runs against mocks (MockLambdaClient, MockGCPProvider,
FixtureInspector). Zero network, zero spend. The finding ids in the
section headers are the review's.
"""

import asyncio
import contextlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

import app.mcp_server as mcp_server
from app import serving
from app.db import Database
from tests.test_model_deploy import connected, deploy_client

REPO_ROOT = Path(__file__).resolve().parents[2]


def listed_capsule(client, capsule_id: str) -> dict:
    return next(c for c in client.get("/run-capsules").json()["capsules"]
                if c["id"] == capsule_id)


def capsule_of(client, capsule_id: str) -> dict:
    return client.get(f"/run-capsules/{capsule_id}").json()["capsule"]


def settled_task(client, *, log_lines: int = 3, on_instance: str | None = None,
                 ran_for_seconds: int = 90) -> dict:
    """A whisper job that ran for `ran_for_seconds` and succeeded, settled
    through the queue the way the dispatcher settles one."""
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    assert resp.status_code == 202, resp.text
    task = resp.json()["task"]
    queue = client.app.state.queue
    db = client.app.state.orchestrator.db
    for n in range(log_lines):
        queue.append_log(task["id"], f"line {n}")
    started = datetime.now(timezone.utc) - timedelta(seconds=ran_for_seconds)
    queue.mark_running(task["id"], on_instance or "adopted-instance")
    db.update_task(task["id"], started_at=started.isoformat())
    queue.mark_finished(task["id"], exit_code=0, output_paths=[])
    return task


class Statements:
    """Every SQL statement one Database connection runs while this is open.

    Give it a connection of the test's own (second_connection): the app's
    connection also carries the dispatcher's background queries, which
    would land in the trace."""

    def __init__(self, db):
        self.db = db
        self.seen: list[str] = []

    def __enter__(self):
        self.db._conn.set_trace_callback(self.seen.append)
        return self

    def __exit__(self, *exc):
        self.db._conn.set_trace_callback(None)


@contextlib.contextmanager
def second_connection(client):
    """Another connection to the running app's database file."""
    other = Database(client.app.state.orchestrator.db.open_path())
    try:
        yield other
    finally:
        other.close()


# =============================================================================
# capsule-hot-path-cost#0: GET /run-capsules, polled every 5 s, loaded and
# parsed every capsule's whole log
# =============================================================================


def test_the_capsule_list_never_opens_a_result_record(tmp_path):
    """The list's cost must not grow with the logs behind it. It reads the
    result SUMMARY and never the table that holds result_json."""
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        # Stop the background dispatcher before settled_task drives the queue
        # directly, so the dispatcher never races to finish the task mid-log.
        client.portal.call(client.app.state.dispatcher.stop)
        task = settled_task(client, log_lines=50, on_instance=iid)
        with second_connection(client) as db:
            with Statements(db) as statements:
                rows = db.list_run_capsules()
        ran = " ".join(statements.seen)
        assert "run_capsules" in ran            # the trace saw the list query
        assert not re.search(r"\brun_capsule_results\b", ran), ran
        assert "result_json" not in ran
        # The route serves exactly that query's answer.
        row = listed_capsule(client, task["capsule_id"])
        assert row == next(r for r in rows if r["id"] == task["capsule_id"])

        # What the list shows is the recorded result's own figures.
        result = capsule_of(client, task["capsule_id"])["result"]
        assert result["log_line_count"] == 50
        assert row["status"] == result["status"] == "succeeded"
        assert row["runtime_seconds"] == result["runtime_seconds"]
        assert row["runtime_seconds"] > 80
        # A priced box: the cost is a number, and the same number.
        assert row["actual_cost_cents"] == result["actual_cost_cents"]
        assert isinstance(row["actual_cost_cents"], int)
        assert row["actual_cost_cents"] > 0
        assert row["result_recorded_at"]


def test_a_capsule_with_no_result_lists_no_runtime_or_cost(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    task = resp.json()["task"]
    row = listed_capsule(client, task["capsule_id"])
    assert row["status"] == "queued"
    assert row["result_recorded_at"] is None
    assert row["runtime_seconds"] is None
    assert row["actual_cost_cents"] is None


def test_an_unknown_cost_is_listed_as_null_not_zero(client):
    """No launch row prices this box, so the cost was not known at
    settlement. The summary keeps it NULL."""
    task = settled_task(client)
    row = listed_capsule(client, task["capsule_id"])
    assert row["status"] == "succeeded"
    assert row["runtime_seconds"] > 80
    assert row["actual_cost_cents"] is None


def test_the_list_carries_no_result_integrity_verdict(client):
    """Checking a result against its hash means reading all of it, which
    is what the list must not do. The field is ABSENT from a list row (not
    null, not false), and the detail view carries it."""
    task = settled_task(client)
    assert "result_integrity_verified" not in listed_capsule(
        client, task["capsule_id"])
    detail = capsule_of(client, task["capsule_id"])
    assert detail["result_integrity_verified"] is True
    assert detail["summary_matches_result"] is True


def test_the_detail_view_says_when_the_list_summary_was_edited(client):
    """The summary sits outside the result hash. An edit to it changes
    what the list shows, so the detail view compares the two and says."""
    task = settled_task(client)
    db = client.app.state.orchestrator.db
    db._execute("UPDATE run_capsule_result_summaries "
                "SET actual_cost_cents = 1 WHERE capsule_id = ?",
                (task["capsule_id"],))
    assert listed_capsule(client, task["capsule_id"])[
        "actual_cost_cents"] == 1
    detail = capsule_of(client, task["capsule_id"])
    assert detail["summary_matches_result"] is False
    # The record itself is untouched and still verifies.
    assert detail["result"]["actual_cost_cents"] is None
    assert detail["result_integrity_verified"] is True


def test_no_result_means_no_summary_verdict(client):
    resp = client.post("/tasks", json={
        "template": "whisper-batch",
        "parameters": {"input_dir": "inbox", "model_size": "small"}})
    detail = capsule_of(client, resp.json()["task"]["capsule_id"])
    assert detail["result"] is None
    assert detail["summary_matches_result"] is None


def test_results_recorded_before_the_summary_table_are_listed_after_reopen(
        client, settings):
    """A database written by a build without the summary table has results
    and no summaries. Opening it writes them, so its settled runs do not
    read as never settled."""
    task = settled_task(client)
    db = client.app.state.orchestrator.db
    before = listed_capsule(client, task["capsule_id"])
    assert client.delete("/tasks/finished").status_code == 200
    db._execute("DELETE FROM run_capsule_result_summaries")
    # The state this test is about: a result exists, the list cannot see it.
    assert listed_capsule(client, task["capsule_id"])["status"] == "removed"

    Database(settings.db_path).close()          # what the next start does

    after = listed_capsule(client, task["capsule_id"])
    for field in ("status", "runtime_seconds", "actual_cost_cents",
                  "result_recorded_at"):
        assert after[field] == before[field], field
    assert capsule_of(client, task["capsule_id"])[
        "summary_matches_result"] is True


def test_an_unreadable_old_result_is_listed_as_settled_with_unknown_figures(
        client, settings):
    task = settled_task(client)
    db = client.app.state.orchestrator.db
    db._execute("DELETE FROM run_capsule_result_summaries")
    db._execute("UPDATE run_capsule_results SET result_json = 'not json' "
                "WHERE capsule_id = ?", (task["capsule_id"],))
    Database(settings.db_path).close()
    row = listed_capsule(client, task["capsule_id"])
    assert row["status"] == "succeeded"         # the row's own status column
    assert row["runtime_seconds"] is None
    assert row["actual_cost_cents"] is None


def test_the_dashboard_reads_result_integrity_from_the_capsule_not_the_list():
    """The Jobs page must not read a field the list no longer sends."""
    api = (REPO_ROOT / "dashboard/lib/api.ts").read_text()
    summary_type = api[api.index("export type RunCapsuleSummary"):
                       api.index("export type RunCapsule = ")]
    assert "result_integrity_verified" not in summary_type.replace(
        "RunCapsule.result_integrity_verified", "")
    detail_type = api[api.index("export type RunCapsule = "):]
    assert "result_integrity_verified: boolean | null" in detail_type
    page = (REPO_ROOT / "dashboard/app/jobs/page.tsx").read_text()
    assert "c.result_integrity_verified" not in page
    assert "capsule.result_integrity_verified" in page


# =============================================================================
# mcp-bridge-parity#0: deploy_model could not carry the engine/quant an
# agent planned; "the same arguments" deployed a different server
# =============================================================================


@contextlib.asynccontextmanager
async def bridged(app):
    """Run the app's lifespan and point the MCP module's HTTP client at it
    in-process. Yields that client, for a test that also posts directly."""
    from asgi_lifespan import LifespanManager
    async with LifespanManager(app) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test")
        try:
            yield mcp_server._client
        finally:
            await mcp_server._client.aclose()
            mcp_server._client = old


@pytest.fixture
async def bridge(tmp_path):
    """The deploy app (FixtureInspector, mock model client) behind the MCP
    bridge."""
    app = deploy_client(tmp_path).app
    async with bridged(app):
        yield app


async def connected_box(app, instance_type="gpu_1x_h100_pcie",
                        region="us-west-1") -> str:
    launch = await mcp_server.launch_gpu(
        instance_type=instance_type, region=region, filesystem="",
        purpose="test fixture box")
    assert "error" not in launch, launch
    for _ in range(500):
        status = await mcp_server.get_launch_status(launch["launch"]["id"])
        conn = app.state.orchestrator.connections.get(
            status.get("lambda_instance_id") or "")
        if conn is not None and conn.state.value == "connected":
            return status["lambda_instance_id"]
        await asyncio.sleep(0.02)
    raise AssertionError("never connected")


def what_is_served(plan_or_task: dict) -> tuple:
    """(template, parser, extra_args): what makes two servers different."""
    template = plan_or_task.get("template")
    parameters = plan_or_task.get("parameters") or {}
    return (template, parameters.get("tool_call_parser"),
            parameters.get("extra_args"))


PLANNED_WITH = dict(model_id="Qwen/Qwen3-8B", engine_preference="sglang",
                    quant_preference="fp8")


async def test_deploying_with_the_planned_arguments_serves_the_planned_server(
        bridge):
    iid = await connected_box(bridge)
    plan = await mcp_server.plan_model_deployment(**PLANNED_WITH)
    assert "error" not in plan, plan
    assert plan["template"] == "sglang-serve"
    assert "fp8" in plan["parameters"]["extra_args"]
    # The default plan is a different server: the test would prove nothing
    # if it were not.
    default = await mcp_server.plan_model_deployment("Qwen/Qwen3-8B")
    assert what_is_served(default) != what_is_served(plan)

    deployed = await mcp_server.deploy_model(
        purpose="parity", target_instance_id=iid, **PLANNED_WITH)
    assert "error" not in deployed, deployed
    assert what_is_served(deployed["task"]) == what_is_served(plan)
    assert deployed["plan"]["engine"] == "sglang"


async def test_unknown_arguments_are_not_how_the_choices_travel(bridge):
    """Through the real MCP dispatch an unknown argument is dropped without
    an error, which is how the planned engine used to vanish. The choices
    are declared parameters of the tool now."""
    tools = {t.name: t for t in await mcp_server.mcp.list_tools()}
    deploy = set(tools["deploy_model"].inputSchema["properties"])
    plan = set(tools["plan_model_deployment"].inputSchema["properties"])
    choices = {"engine_preference", "quant_preference", "prefix_caching",
               "max_num_seqs", "workload", "target_context", "enable_lora",
               "allow_remote_code"}
    assert choices <= deploy
    assert choices <= plan
    assert {"max_active_seconds", "max_lifetime_seconds",
            "idle_timeout_seconds"} <= deploy

    iid = await connected_box(bridge)
    result = await mcp_server.mcp.call_tool("deploy_model", {
        "purpose": "parity", "target_instance_id": iid, **PLANNED_WITH})
    content = result[0] if isinstance(result, tuple) else result
    deployed = json.loads(content[0].text)
    assert deployed["task"]["template"] == "sglang-serve"


async def test_a_planned_engine_can_be_put_on_a_new_gpu_while_a_box_is_connected(
        bridge):
    """With a box connected the plan names that box, and plan= plus
    auto_launch is refused. The planning arguments are the way through,
    and the refusal says so."""
    await connected_box(bridge)
    plan = await mcp_server.plan_model_deployment(**PLANNED_WITH)
    assert plan["hardware"]["kind"] == "existing"
    refused = await mcp_server.deploy_model(
        purpose="parity", plan=plan, auto_launch=True)
    assert "send model_id with the arguments" in refused["error"]

    # The same GPU type as the planned box: the compiler applies fp8 by
    # GPU generation, so another type is honestly a different plan.
    deployed = await mcp_server.deploy_model(
        purpose="parity", auto_launch=True,
        instance_type=plan["hardware"]["instance_type"], region="us-west-1",
        max_active_seconds=3600, max_lifetime_seconds=7200,
        idle_timeout_seconds=900, **PLANNED_WITH)
    assert "error" not in deployed, deployed
    assert what_is_served(deployed["task"]) == what_is_served(plan)
    launch = deployed["launch"]
    assert launch["requested_type"] == plan["hardware"]["instance_type"]
    assert deployed["task"]["target_launch_id"] == launch["id"]
    # The bounds an agent could not send before.
    assert launch["max_active_seconds"] == 3600
    assert launch["max_lifetime_seconds"] == 7200
    assert launch["idle_timeout_seconds"] == 900


# =============================================================================
# mcp-bridge-parity#5: a truthy filter dropped max_active_seconds=0 and an
# empty plan, so the backend's refusal became a launch with no bound
# =============================================================================


async def test_a_zero_bound_reaches_the_backend_and_is_refused(bridge):
    def rows() -> tuple[int, int]:
        db = bridge.state.orchestrator.db
        return (db._execute("SELECT COUNT(*) AS n FROM launches"
                            ).fetchone()["n"],
                db._execute("SELECT COUNT(*) AS n FROM tasks"
                            ).fetchone()["n"])

    before = rows()
    refused = await mcp_server.deploy_model(
        purpose="parity", model_id="Qwen/Qwen3-8B", auto_launch=True,
        max_active_seconds=0)
    assert "max_active_seconds" in refused.get("error", ""), refused
    assert rows() == before                     # nothing launched or queued

    # An empty plan is a malformed plan, not "no plan": no silent re-plan.
    refused = await mcp_server.deploy_model(
        purpose="parity", model_id="Qwen/Qwen3-8B", plan={})
    assert "plan.template" in refused.get("error", ""), refused
    assert rows() == before


# =============================================================================
# mcp-bridge-parity#1: export_run_capsule threw away the backend's reason
# =============================================================================


async def test_a_refused_export_carries_the_backends_own_reason(bridge):
    missing = await mcp_server.export_run_capsule("cap_does_not_exist")
    assert missing == {"error": "Run capsule not found"}
    job = await mcp_server.run_job("gpu-smoke", {})
    capsule_id = job["task"]["capsule_id"]
    bad_format = await mcp_server.export_run_capsule(capsule_id, "yaml")
    assert bad_format == {"error": "format must be json or markdown"}
    # The success path still returns the text.
    exported = await mcp_server.export_run_capsule(capsule_id, "markdown")
    assert f"# Manifold Run Capsule {capsule_id}" in exported["content"]


# =============================================================================
# mcp-bridge-parity#2: a request that timed out was reported as "the app is
# probably not running; relaunch Manifold"
# =============================================================================


async def test_a_timed_out_call_says_it_may_have_landed(monkeypatch):
    class _SentThenSilent:
        async def request(self, *a, **k):
            raise httpx.ReadTimeout("no answer in time")

        async def post(self, *a, **k):          # the audit entry
            raise httpx.ReadTimeout("no answer in time")

    monkeypatch.setattr(mcp_server, "_client", _SentThenSilent())
    result = await mcp_server.deploy_model(
        purpose="parity", model_id="Qwen/Qwen3-8B", auto_launch=True)
    assert result["timed_out"] is True
    assert result["unreachable"] is True        # still "no answer was read"
    assert "MAY HAVE LANDED" in result["error"]
    assert "not running" not in result["error"]
    assert "Relaunch" not in result["error"]


async def test_a_refused_connection_is_still_reported_as_unreachable(
        monkeypatch):
    async def _instant(_seconds):
        return None

    class _Down:
        async def request(self, *a, **k):
            raise httpx.ConnectError("connection refused")

        async def post(self, *a, **k):
            raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(mcp_server, "_client", _Down())
    monkeypatch.setattr(mcp_server.asyncio, "sleep", _instant)
    result = await mcp_server.list_instances()
    assert result["unreachable"] is True
    assert "timed_out" not in result
    assert "probably not running" in result["error"]


# =============================================================================
# followup#1: POST /watches accepted a watch that could never fire
# =============================================================================


def test_a_watch_on_a_cloud_that_does_not_report_capacity_is_refused(client):
    from tests.test_provider_toggle import use_mock_gcp
    use_mock_gcp(client)
    resp = client.post("/watches", json={
        "instance_type": "g2-standard-4", "region": "us-central1-a",
        "provider": "gcp"})
    assert resp.status_code == 400, resp.text
    detail = resp.json()["detail"]
    assert "does not report live capacity" in detail
    assert "gcp" in detail and "g2-standard-4" in detail
    # Nothing was stored: there is no watch to sit in the list.
    assert client.get("/watches").json()["watches"] == []
    assert "watch_create" not in [
        e["action"] for e in client.get("/audit").json()["entries"]]
    # An unknown type is still the first thing said.
    unknown = client.post("/watches", json={
        "instance_type": "no-such-type", "region": "us-central1-a",
        "provider": "gcp"})
    assert unknown.status_code == 400
    assert "Unknown gcp instance type" in unknown.json()["detail"]
    # A cloud that does report capacity is watched as before.
    lambda_watch = client.post("/watches", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "provider": "lambda"})
    assert lambda_watch.status_code == 201, lambda_watch.text
    assert lambda_watch.json()["watch"]["status"] == "watching"


# =============================================================================
# followup#2: two parallel /models/deploy calls carrying a plan could both
# pass the port check (closed by the first round; pinned here)
# =============================================================================


async def test_two_parallel_deploys_of_one_plan_cannot_share_a_port(tmp_path):
    """The port check and the enqueue must not have an await between them.
    The model lookup is slowed so the two requests really do interleave:
    both are inside the route at once, and only one may get the port."""
    from app.hf_lookup import FixtureInspector
    fixture = FixtureInspector()

    async def slow_inspect(model_ref, token=""):
        await asyncio.sleep(0.05)
        return await fixture.inspect(model_ref, token)

    app = deploy_client(tmp_path, inspector=slow_inspect).app
    async with bridged(app) as http:
        iid = await connected_box(app)
        plan = (await http.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "instance_id": iid})).json()
        assert plan["hardware"]["instance_id"] == iid
        body = {"plan": plan, "purpose": "p", "target_instance_id": iid}
        answers = await asyncio.gather(
            http.post("/models/deploy", json=body),
            http.post("/models/deploy", json=body))
        assert sorted(a.status_code for a in answers) == [202, 409], [
            a.text for a in answers]
        refused = next(a for a in answers if a.status_code == 409)
        assert str(plan["parameters"]["port"]) in refused.json()["detail"]
        serving_tasks = app.state.orchestrator.db._execute(
            "SELECT COUNT(*) AS n FROM tasks WHERE template = ?",
            (plan["template"],)).fetchone()["n"]
        assert serving_tasks == 1


# =============================================================================
# followup#3: non-Lambda catalogs published the zones a type is OFFERED in
# under the key "regions_with_capacity"
# =============================================================================


def test_a_gcp_catalog_does_not_call_offered_zones_capacity(client):
    from tests.test_provider_toggle import use_mock_gcp
    use_mock_gcp(client)

    entry = client.get("/instance-types?provider=gcp").json()["g2-standard-4"]
    assert entry["regions_with_capacity"] is None       # unknown, not []
    assert "us-central1-a" in entry["regions_offered"]

    # The zone picker still has its zones (it used to read the old key).
    zones = [z["code"] for z in
             client.get("/regions?provider=gcp").json()["regions"]]
    assert "us-central1-a" in zones

    rung = next(r for r in client.get("/gpu-guide?provider=gcp").json()["rungs"]
                if r["instance_type"] == "g2-standard-4")
    assert rung["regions_with_capacity"] is None
    assert rung["available_now"] is None                # not False
    assert "us-central1-a" in rung["regions_offered"]

    options = client.get("/launch-options?provider=gcp").json()
    assert options["targets"]
    assert {t["capacity"] for t in options["targets"]} == {"unknown"}
    assert "does not report live capacity" in options["capacity_note"]


def test_the_lambda_catalog_payload_is_unchanged(client):
    entry = client.get("/instance-types?provider=lambda").json()["gpu_1x_a10"]
    assert set(entry) == {"description", "gpu_description",
                          "price_usd_per_hour", "specs",
                          "regions_with_capacity"}
    assert "us-east-1" in entry["regions_with_capacity"]

    rung = next(r for r in client.get("/gpu-guide").json()["rungs"]
                if r["instance_type"] == "gpu_1x_a10")
    assert rung["available_now"] is True
    assert "regions_offered" not in rung

    options = client.get("/launch-options?provider=lambda").json()
    assert options["targets"]
    assert "capacity_note" not in options
    assert all("capacity" not in t for t in options["targets"])


def test_the_dashboard_reads_launch_regions_through_the_null_safe_helper():
    """regions_with_capacity is null for GCP now. A screen that calls
    .length or .includes on it crashes the launch form, so every reader
    goes through launchRegions() (or guards with ??)."""
    api = (REPO_ROOT / "dashboard/lib/api.ts").read_text()
    assert "regions_with_capacity: string[] | null;" in api
    assert "regions_offered?: string[];" in api
    assert "export function launchRegions(" in api
    assert "available_now: boolean | null;" in api
    unsafe = re.compile(r"regions_with_capacity\s*\.")
    offenders = []
    for folder in ("app", "components"):
        for path in (REPO_ROOT / "dashboard" / folder).rglob("*.tsx"):
            if unsafe.search(path.read_text()):
                offenders.append(path.name)
    assert offenders == []


# =============================================================================
# followup#4: .env.example described HF_TOKEN as a local preflight helper
# =============================================================================


def hf_token_comment() -> str:
    text = (REPO_ROOT / ".env.example").read_text()
    return next(block for block in text.split("\n\n")
                if "\nHF_TOKEN=" in block)


def test_env_example_says_the_hf_token_is_sent_to_the_gpu_instance():
    block = hf_token_comment()
    assert "LEAVES this machine" in block
    assert "secret_env: [HF_TOKEN]" in block
    # A template file: names only, never a value.
    for line in (REPO_ROOT / ".env.example").read_text().splitlines():
        if line and not line.startswith("#"):
            key, _, value = line.partition("=")
            assert value == "", key


def test_env_example_names_every_bundled_template_that_takes_the_token():
    """The comment lists templates by name, so it can go stale. This fails
    when a bundled template starts (or stops) asking for HF_TOKEN."""
    import yaml
    asking = sorted(
        path.stem for path in (REPO_ROOT / "templates").glob("*.yaml")
        if "HF_TOKEN" in (yaml.safe_load(path.read_text()).get("secret_env")
                          or []))
    assert asking
    bundled = {path.stem for path in (REPO_ROOT / "templates").glob("*.yaml")}
    block = hf_token_comment()
    named = sorted(name for name in bundled
                   if re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])",
                                block))
    assert named == asking


# =============================================================================
# capsule-hot-path-cost#2: the frozen-template lookup loaded the whole capsule
# (a settled run's entire log) before it looked in its own cache
# =============================================================================


def test_a_cached_frozen_template_costs_no_database_read(client):
    task = settled_task(client, log_lines=20)
    templates = client.app.state.dispatcher.templates
    with second_connection(client) as db:
        row = db.get_task(task["id"])
        assert row["capsule_id"] == task["capsule_id"]
        serving._FROZEN_CACHE.pop(task["capsule_id"], None)
        first = serving.template_for_task(row, templates, db)   # loads it
        assert first is not None and first.name == "whisper-batch"
        with Statements(db) as statements:
            again = serving.template_for_task(row, templates, db)
        assert again is first
        assert statements.seen == []


# =============================================================================
# mcp-bridge-parity#4: get_run_capsule handed an agent the run's whole log
# =============================================================================


async def test_get_run_capsule_returns_a_log_tail_and_says_what_it_left_out(
        bridge):
    job = await mcp_server.run_job("gpu-smoke", {})
    task = job["task"]
    queue = bridge.state.queue
    for n in range(500):
        queue.append_log(task["id"], f"line {n}")
    queue.mark_running(task["id"], "adopted-instance")
    queue.mark_finished(task["id"], exit_code=0, output_paths=[])

    got = (await mcp_server.get_run_capsule(task["capsule_id"]))["capsule"]
    assert [entry["line"] for entry in got["result"]["logs"]] == [
        f"line {n}" for n in range(300, 500)]
    assert got["logs_omitted"] == 300
    # The record is described whole, and was verified whole.
    assert got["result"]["log_line_count"] == 500
    assert got["result_integrity_verified"] is True
    assert got["summary_matches_result"] is True

    none = (await mcp_server.get_run_capsule(
        task["capsule_id"], log_tail=0))["capsule"]
    assert none["result"]["logs"] == [] and none["logs_omitted"] == 500

    whole = (await mcp_server.get_run_capsule(
        task["capsule_id"], log_tail=None))["capsule"]
    assert len(whole["result"]["logs"]) == 500
    assert "logs_omitted" not in whole          # nothing was left out

    refused = await mcp_server.get_run_capsule(task["capsule_id"],
                                               log_tail=-1)
    assert refused == {"error": "log_tail must be 0 or more"}
