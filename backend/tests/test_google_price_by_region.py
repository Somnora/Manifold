"""A Google machine costs what its region asks (Phase 362). Every region was
counted at the price of us-central1. Some ask 1.6 times that, so the budget let
too much through and the spend log said too little."""

import app.mcp_server as mcp_server
from app.config import Guardrails
from app.providers import gcp_catalog
from app.providers.base import CloudInstanceTypeSpec, price_note
from app.providers.gcp_provider import MockGCPProvider, shelf_spec
from tests.conftest import wait_for_launch_status
from tests.test_mcp_short_answers import backend_says  # noqa: F401
from tests.test_premerge_routes import deploy_client

IOWA, NETHERLANDS, SAO_PAULO = "us-central1-a", "europe-west4-a", "southamerica-east1-a"


def with_google(tmp_path, dollars: float = 200.0):
    client = deploy_client(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=dollars))
    google = MockGCPProvider()
    google._types = {e.name: shelf_spec(e, [IOWA, NETHERLANDS, SAO_PAULO])
                     for e in gcp_catalog.SHELF}
    client.app.state.orchestrator.providers.register("gcp", google)
    return client


def launch(client, region: str, kind: str = "g2-standard-4"):
    return client.post("/instances", json={"instance_type": kind, "region": region,
                                           "filesystem": "", "provider": "gcp"})


def test_every_region_has_a_price_for_every_machine():
    assert all(len(row) == len(gcp_catalog.PRICED_BY_REGION)
               for row in gcp_catalog.REGIONAL_CENTS.values())
    assert set(gcp_catalog.PRICED_BY_REGION) <= set(gcp_catalog.BY_NAME)
    assert gcp_catalog.PRICE_BASIS_REGION not in gcp_catalog.REGIONAL_CENTS
    for entry in gcp_catalog.SHELF:
        for region in gcp_catalog.REGIONAL_CENTS:
            cents = gcp_catalog.price_in(entry, region)
            assert cents is None or 0.9 < cents / entry.price_cents_per_hour < 2


def test_a_launch_counts_the_price_of_its_region(tmp_path):
    with with_google(tmp_path) as client:
        for region, usd in ((IOWA, 0.71), (SAO_PAULO, 1.12)):
            answer = launch(client, region)
            assert answer.status_code == 202, answer.text
            row = wait_for_launch_status(client, answer.json()["launch"]["id"], ("active",))
            assert client.app.state.orchestrator.db.get_launch(
                row["id"])["hourly_rate_cents"] == round(usd * 100)
            (box,) = [i for i in client.get("/instances").json()["instances"]
                      if i["region"] == region]
            assert box["hourly_rate_usd"] == usd
            client.post(f"/instances/{box['id']}/terminate", json={"force": True})


def test_the_budget_refuses_what_only_iowa_would_have_allowed(tmp_path):
    with with_google(tmp_path, dollars=1.0) as client:
        refused = launch(client, SAO_PAULO)
        assert refused.status_code in (400, 403, 409, 422) and "1.12" in refused.text
        assert launch(client, IOWA).status_code == 202


def test_a_machine_without_a_regional_price_keeps_the_one_that_is_known(tmp_path):
    with with_google(tmp_path) as client:
        shown = client.get("/instance-types?provider=gcp").json()
        l4, a100 = shown["g2-standard-4"], shown["a2-highgpu-1g"]
        assert l4["price_usd_per_hour"] == 0.71
        assert l4["price_usd_by_region"] == {
            "us-central1": 0.71, "europe-west4": 0.74, "southamerica-east1": 1.12}
        assert a100["price_usd_by_region"] == {"us-central1": 3.67}
        assert a100["price_basis_region"] == "us-central1"
        rows = {(t["instance_type"], t["region"]): t for t in
                client.get("/launch-options?provider=all").json()["targets"]
                if t["provider"] == "gcp"}
        there = rows["g2-standard-4", NETHERLANDS]
        assert (there["price_usd_per_hour"], there["price_basis_region"]) == (0.74, "europe-west4")
        there = rows["a2-highgpu-1g", NETHERLANDS]
        assert (there["price_usd_per_hour"], there["price_basis_region"]) == (3.67, "us-central1")


def test_a_plan_that_is_deployed_elsewhere_says_what_it_costs_there(tmp_path):
    with with_google(tmp_path) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Qwen/Qwen3-8B", "provider": "gcp"}).json()
        assert plan["price_basis_region"] == "us-central1"
        answer = client.post("/models/deploy", json={
            "model_id": "Qwen/Qwen3-8B", "purpose": "p", "auto_launch": True,
            "plan": plan, "region": NETHERLANDS})
        assert answer.status_code == 202, answer.text
        there = client.app.state.orchestrator.db.get_launch(answer.json()["launch"]["id"])
        usd = there["hourly_rate_cents"] / 100
        assert usd > plan["hourly_cost_usd"]
        assert (f"this launch is in europe-west4, where Google's list price is ${usd:.2f}/hr"
                in answer.json()["plan"]["warnings"])


async def test_an_agent_reads_only_where_the_price_is_not_its_own_regions(backend_says):  # noqa: F811
    row = {"provider": "gcp", "instance_type": "g2", "price_basis": "a list price"}
    backend_says({"/launch-options": {"targets": [
        {**row, "region": NETHERLANDS, "price_basis_region": "europe-west4"},
        {**row, "region": NETHERLANDS, "price_basis_region": "us-central1"}]}})
    own, other = (await mcp_server.list_launch_options())["targets"]
    assert "price_basis_region" not in own
    assert other["price_basis_region"] == "us-central1"


def test_a_list_with_one_price_says_that_some_regions_ask_more():
    google = [shelf_spec(e, [IOWA, SAO_PAULO]) for e in gcp_catalog.SHELF]
    assert "up to 1.6 times" in price_note(google)["price_note"]
    assert price_note([CloudInstanceTypeSpec(
        name="a", description="a", vcpus=1, ram_gb=1, gpus=1, gpu_ram_gb=1,
        price_cents_per_hour=100, regions_available=["x"])]) == {}
