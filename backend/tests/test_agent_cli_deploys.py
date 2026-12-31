"""Phase 416: `manifold-agent --auto-gpu` against the real routes.

Its first test gave it an invented plan with field names that no route has
ever sent, and passed: the program looked for a running machine under
`hardware.source`, never found one, and would have launched and paid for a
second. Here every answer comes from the real app (mock clouds, no spend)."""

import asyncio

import httpx

from app import agent_cli
from app.model_client import MockModelClient
from tests.test_model_deploy import connected, counts, deploy_client
from tests.test_parallel_dispatch import wait_task

MODEL = "Qwen/Qwen3-8B"


def deploy(client, model=MODEL, answer="y", ctrl_c=False, **kwargs):
    """What the program printed, and what the deploy answered or refused."""
    said: list[str] = []

    def type_it(_: str) -> str:
        if answer is None:
            raise EOFError
        return answer

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app),
                                     base_url="http://test") as http:
            cli = agent_cli.AgentCLI(api_url="http://test", client=http,
                                     input_fn=type_it,
                                     output_fn=said.append, use_color=False)
            task = asyncio.current_task()
            if ctrl_c:            # what asyncio makes of the key
                cli._until_it_answers = lambda *_: asyncio.sleep(0, task.cancel())
            try:
                return await cli.auto_gpu_deploy(
                    model, **{"poll_interval": 0.05, "max_wait_seconds": 20, **kwargs})
            except agent_cli.CliHttpError as exc:
                return exc
            except asyncio.CancelledError:
                task.uncancel()
                return None

    answered = asyncio.run(go())
    return "".join(said), answered


def test_a_machine_that_runs_already_is_used_and_no_second_one_is_paid_for(tmp_path):
    with deploy_client(tmp_path) as client:
        iid = connected(client)
        said, body = deploy(client)
        assert counts(client) == (1, 1), said
        assert body["instance_id"] == iid and body["launch"] is None
        assert f"{iid}, a gpu_1x_h100_pcie (lambda) that runs already" in said
        assert "nothing on top of the $" in said and f"ready: {MODEL}" in said


def test_a_new_machine_is_launched_after_a_yes_and_waited_for(tmp_path):
    with deploy_client(tmp_path) as client:
        said, body = deploy(client, answer="n")
        assert "aborted" in body.detail and counts(client) == (0, 0)
        assert "a new gpu_" in said and "/hr" in said and "GB usable (fits)" in said

        _, body = deploy(client, answer=None)       # nobody there: `< /dev/null`
        assert "--yes" in body.detail and counts(client) == (0, 0)

        said, body = deploy(client)
        assert counts(client) == (1, 1) and f"ready: {MODEL}" in said
        assert body["launch"]["requested_type"] in said
        task = client.get(f"/tasks/{body['task']['id']}").json()
        assert task["status"] == "running"


def test_a_plan_that_cannot_be_deployed_says_why(tmp_path):
    """It said "plan is not deployable: fits"."""
    with deploy_client(tmp_path, inspector=None) as client:
        plan = client.post("/models/plan", json={
            "model_id": "org/unheard-of", "workload": "agent"}).json()
        said, refused = deploy(client, "org/unheard-of")
        assert plan["deployable"] is False and plan["warnings"]
        assert refused.detail == "not deployable: " + "; ".join(plan["warnings"])
        assert counts(client) == (0, 0)


def test_another_model_that_is_ready_is_not_taken_for_this_one(tmp_path):
    """With one model in the list, whatever it was, it said "ready"."""
    with deploy_client(tmp_path) as client:
        connected(client)
        first = client.post("/models/deploy", json={
            "model_id": MODEL, "purpose": "the one before"}).json()["task"]["id"]
        wait_task(client, first, ("running",))
        asked = client.app.state.dispatcher.model_ready

        async def loads_all_but_the_first(instance_id, task_id, port, **kwargs):
            answer = await asked(instance_id, task_id, port, **kwargs)
            return answer if task_id == first else {
                **answer, "ready": False, "error": "still loading"}

        client.app.state.dispatcher.model_ready = loads_all_but_the_first
        assert [m["id"] for m in client.get("/v1/models").json()["data"]] == [MODEL]
        said, refused = deploy(client, "Qwen/Qwen3-30B-A3B", max_wait_seconds=2)
        assert "deploy accepted" in said and "ready:" not in said
        assert isinstance(refused, agent_cli.CliHttpError) and refused.status == 504
        assert "does not answer yet" in refused.detail and "goes on loading" in refused.detail


def test_a_model_whose_tool_calls_fail_is_said_to_be_one(tmp_path):
    with deploy_client(tmp_path, model=MockModelClient(MODEL, tool_behavior="text")) as client:
        connected(client)
        said, _ = deploy(client)
        assert f"ready: {MODEL}" in said
        assert "an agent cannot work with it" in said and "answered in text" in said


def test_a_launch_that_failed_ends_the_wait_with_its_reason(tmp_path):
    with deploy_client(tmp_path) as client:
        real = client.app.state.orchestrator.db.get_launch

        def failed(launch_id):
            return {**real(launch_id), "status": "failed", "error": "no capacity"}

        client.app.state.orchestrator.db.get_launch = failed
        _, refused = deploy(client)
        assert refused.status == 502 and refused.detail.endswith("failed: no capacity")


def test_whoever_stops_waiting_hears_what_goes_on_and_what_it_costs(tmp_path):
    with deploy_client(tmp_path) as client:
        said, _ = deploy(client, ctrl_c=True)
        [launch] = client.app.state.orchestrator.db._execute("SELECT id FROM launches").fetchall()
        assert "No longer waiting. It goes on loading, on a machine at $" in said
        assert f"(launch {launch['id']})" in said and "Machines page" in said


def test_a_cloud_can_be_named(tmp_path, monkeypatch):
    """Phase 576: the default cloud was signed out, and the refusal named
    another one that nobody could choose here."""
    from app.providers.base import ProviderUnavailable
    from app.providers.gcp_provider import MockGCPProvider

    async def signed_out():
        raise ProviderUnavailable("Your Google login has expired.")
    with deploy_client(tmp_path) as client:
        gcp = MockGCPProvider()
        client.app.state.orchestrator.providers.register("gcp", gcp)
        client.put("/preferences", json={"providers": {"default_provider": "gcp"}})
        monkeypatch.setattr(gcp, "list_instance_types", signed_out)
        said, refused = deploy(client)
        assert "login has expired" in refused.detail and "Lambda AI" in refused.detail
        assert "--cloud all" in refused.detail and counts(client) == (0, 0)
        for cloud in ("lambda", "all"):
            said, stopped = deploy(client, answer="n", cloud=cloud)
            assert "aborted" in stopped.detail and "(lambda)" in said, said
        _, unknown = deploy(client, cloud="nope")
        assert "unknown provider 'nope'" in unknown.detail
        said, body = deploy(client, cloud="lambda")
        assert body["launch"]["provider"] == "lambda" and f"ready: {MODEL}" in said


def test_a_cloud_without_a_machine_to_look_for_is_refused(capsys):
    args = agent_cli.build_parser().parse_args(["--cloud", "lambda", "-p", "hi"])
    assert asyncio.run(agent_cli._async_main(args)) == 2
    assert "--cloud only counts with --auto-gpu" in "".join(capsys.readouterr())
