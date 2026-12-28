"""Phase 117, stage 2: cross-cloud smart placement.

GET /launch-options?provider=all and POST /models/plan with provider "all"
read every configured cloud at once. What these tests hold them to:

- an outage is NAMED (unavailable_providers), never an empty list, and
  never fails the clouds that did answer;
- the ranking is fit, then persistent storage when asked, then price, and
  the fit verdict is the Phase 115 compiler's own;
- a target policy.yaml or the spend limit refuses is never in `targets`;
- without provider=all both routes answer exactly as before;
- planning launches, queues, audits and stores nothing.

Everything runs against mocks: no network, no spend.
"""
import asyncio
import dataclasses

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app import mcp_server, placement
from app.auth import ROUTE_ROLES
from app.config import Guardrails
from app.lambda_api import LambdaAPIError
from app.model_compiler import (PlanRequest, compile_serving_plan)
from app.providers import MockGCPProvider, MockShadeformProvider
from app.providers.base import ProviderError, ProviderUnavailable
from app.providers.gcp_catalog import zone_to_region
from tests.test_model_compiler import meta, option
from tests.conftest import wait_for_launch_status
from tests.test_model_deploy import deploy_client, write_policy

MODEL = "Qwen/Qwen3-8B"
# The cheapest launchable row in the three mock catalogs together.
CHEAPEST = ("shadeform", "hyperstack:A4000", "hyperstack:oslo-norway-1")


def three_clouds(client):
    """Swap the unconfigured real GCP and Shadeform providers a test app
    starts with for their mocks. Returns (gcp, shadeform)."""
    registry = client.app.state.orchestrator.providers
    gcp, shadeform = MockGCPProvider(), MockShadeformProvider()
    registry.register("gcp", gcp)
    registry.register("shadeform", shadeform)
    return gcp, shadeform


def all_options(client, **params):
    resp = client.get("/launch-options", params={"provider": "all", **params})
    assert resp.status_code == 200, resp.text
    return resp.json()


def providers_in(rows) -> set:
    return {row["provider"] for row in rows}


# =============================================================================
# 1. The pure ranking (placement.py)
# =============================================================================

def _row(provider, price, *, storage="scratch", used=None, blocked="",
         fit=None, itype="t", region="r"):
    row = {"provider": provider, "instance_type": itype, "region": region,
           "price_usd_per_hour": price, "storage": storage,
           "filesystem_bytes_used": used}
    if blocked:
        row["blocked"] = blocked
    if fit is not None:
        row["_fit"] = {"verdict": fit, "context_lowered_from": None}
    return row


def test_price_alone_orders_the_rows_when_nothing_else_was_asked():
    rows = [_row("a", 3.0), _row("b", 1.0), _row("c", 2.0)]
    targets, refused = placement.rank_targets(rows, by_fit=False,
                                              persistent=False)
    assert [t["provider"] for t in targets] == ["b", "c", "a"]
    assert refused == []


def test_a_machine_without_a_gpu_comes_after_all_others():
    cpu = {**_row("lambda", 0.20, storage="persistent", used=5), "gpus": 0}
    gpu = _row("gcp", 0.54)
    for persistent in (False, True):
        targets, _ = placement.rank_targets(
            [cpu, gpu], by_fit=False, persistent=persistent)
        assert [t["price_usd_per_hour"] for t in targets] == [0.54, 0.20]


def test_fit_beats_storage_beats_price():
    rows = [
        _row("cheap-no", 0.1, fit="no", storage="persistent", used=5),
        _row("scratch-fit", 1.0, fit="fits"),
        _row("unknown-fit", 5.0, fit="fits", storage="unknown"),
        _row("empty-fs-fit", 8.0, fit="fits", storage="persistent", used=0),
        _row("data-fit", 9.0, fit="fits", storage="persistent", used=5),
        _row("tight", 0.2, fit="tight", storage="persistent", used=5),
    ]
    targets, _ = placement.rank_targets(rows, by_fit=True, persistent=True)
    assert [t["provider"] for t in targets] == [
        "data-fit", "empty-fs-fit", "unknown-fit", "scratch-fit",
        "tight", "cheap-no"]
    # Storage is a label, not a ranking rule, unless it was asked for.
    targets, _ = placement.rank_targets(rows, by_fit=True, persistent=False)
    assert [t["provider"] for t in targets][:4] == [
        "scratch-fit", "unknown-fit", "empty-fs-fit", "data-fit"]


def test_a_blocked_row_is_never_among_the_targets():
    rows = [_row("refused", 0.01, blocked="policy refuses it: x"),
            _row("ok", 9.0)]
    targets, refused = placement.rank_targets(rows, by_fit=False,
                                              persistent=False)
    assert [t["provider"] for t in targets] == ["ok"]
    assert "blocked" not in targets[0]
    assert refused[0]["blocked"] == "policy refuses it: x"


def test_the_private_fit_key_never_leaves():
    targets, _ = placement.rank_targets([_row("a", 1.0, fit="fits")],
                                        by_fit=True, persistent=False)
    assert "_fit" not in targets[0]


def test_a_machine_the_compiler_did_not_judge_sorts_last():
    rows = [_row("cpu", 0.01), _row("no", 5.0, fit="no")]
    targets, _ = placement.rank_targets(rows, by_fit=True, persistent=False)
    assert [t["provider"] for t in targets] == ["no", "cpu"]


def test_storage_labels():
    label = placement.row_storage
    assert label(filesystem="fs", lists_filesystems=True,
                 filesystem_supported=True) == "persistent"
    # Lambda with no filesystem in that region.
    assert label(filesystem=None, lists_filesystems=True,
                 filesystem_supported=True) == "scratch"
    # Shadeform: no persistent storage at all.
    assert label(filesystem=None, lists_filesystems=False,
                 filesystem_supported=False) == "scratch"
    # GCP, when its volumes could not be read. Not "scratch".
    assert label(filesystem=None, lists_filesystems=False,
                 filesystem_supported=True) == "unknown"


def test_the_ranking_names_only_the_rules_it_used():
    assert placement.ranking_applied(by_fit=False, persistent=False) == [
        "price"]
    assert placement.ranking_applied(by_fit=True, persistent=True) == [
        "model_fit", "persistent_storage", "price"]


# =============================================================================
# 2. The compiler hooks: off by default
# =============================================================================

def test_the_compiler_ranking_is_unchanged_unless_persistence_is_asked():
    model = meta(MODEL)
    cheap_scratch = option("scratch-box", price=1.0, storage="scratch")
    dear_persistent = option("fs-box", price=2.0, storage="persistent")
    opts = [cheap_scratch, dear_persistent]
    plain = compile_serving_plan(model, PlanRequest(model_id=MODEL), opts)
    assert plain["hardware"]["instance_type"] == "scratch-box"
    asked = compile_serving_plan(
        model, PlanRequest(model_id=MODEL, prefer_persistent=True), opts)
    assert asked["hardware"]["instance_type"] == "fs-box"
    assert [c["storage"] for c in asked["candidates"]] == [
        "persistent", "scratch"]


def test_persistence_never_outranks_fit():
    model = meta(MODEL)
    opts = [option("fits-scratch", price=9.0, storage="scratch"),
            option("tiny-persistent", vram=4.0, price=0.1,
                   storage="persistent")]
    plan = compile_serving_plan(
        model, PlanRequest(model_id=MODEL, prefer_persistent=True), opts)
    assert plan["hardware"]["instance_type"] == "fits-scratch"


def test_an_unlabelled_option_has_no_storage_key():
    plan = compile_serving_plan(meta(MODEL), PlanRequest(model_id=MODEL),
                                [option()])
    assert "storage" not in plan["candidates"][0]


def test_max_candidates_none_returns_every_candidate():
    opts = [option(f"box-{i}", price=1.0 + i) for i in range(20)]
    model = meta(MODEL)
    assert len(compile_serving_plan(model, PlanRequest(model_id=MODEL),
                                    opts)["candidates"]) == 12
    assert len(compile_serving_plan(model, PlanRequest(model_id=MODEL),
                                    opts, max_candidates=None)
               ["candidates"]) == 20


# =============================================================================
# 3. GET /launch-options?provider=all: outages are named, never hidden
# =============================================================================

def test_every_cloud_answers(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client)
        assert body["provider"] == "all"
        assert body["providers"] == ["gcp", "lambda", "shadeform"]
        assert body["unavailable_providers"] == {}
        assert providers_in(body["targets"]) == {"gcp", "lambda",
                                                 "shadeform"}
        # Every row says which cloud it is on and what it can attach.
        for row in body["targets"]:
            assert row["provider"] and row["storage"] in (
                "persistent", "scratch", "unknown")


def test_one_provider_down_is_named_and_the_others_still_listed(tmp_path):
    with deploy_client(tmp_path) as client:
        _gcp, shadeform = three_clouds(client)
        shadeform.unavailable = "Shadeform refused the API key (401)."
        body = all_options(client)
        assert body["unavailable_providers"] == {
            "shadeform": "Shadeform refused the API key (401)."}
        assert body["providers"] == ["gcp", "lambda"]
        assert providers_in(body["targets"]) == {"gcp", "lambda"}
        # The outage is not written down as "no capacity" either.
        assert "shadeform" not in providers_in(body["unavailable"])


def test_an_unconfigured_provider_is_named_with_the_fix(tmp_path):
    # A test app starts with real GCP and Shadeform providers and no
    # credentials for either: the ordinary Lambda-only install.
    with deploy_client(tmp_path) as client:
        body = all_options(client)
        assert body["providers"] == ["lambda"]
        assert set(body["unavailable_providers"]) == {"gcp", "shadeform"}
        assert "SHADEFORM_API_KEY" in body["unavailable_providers"][
            "shadeform"]
        assert "project id" in body["unavailable_providers"]["gcp"]
        assert providers_in(body["targets"]) == {"lambda"}


def test_a_lambda_outage_does_not_take_the_other_clouds_down(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)

        async def down():
            raise LambdaAPIError("global/unavailable", "Lambda is down",
                                 status=503)
        client.app.state.orchestrator.providers.get_provider(
            "lambda").client.list_instance_types = down
        body = all_options(client)
        assert body["unavailable_providers"] == {
            "lambda": "Lambda API: Lambda is down"}
        assert providers_in(body["targets"]) == {"gcp", "shadeform"}
        # The one-cloud route still fails loudly, as it always has.
        assert client.get("/launch-options?provider=lambda"
                          ).status_code == 503


def test_a_provider_error_that_is_not_an_outage_is_still_named(tmp_path):
    with deploy_client(tmp_path) as client:
        gcp, _shadeform = three_clouds(client)

        async def broken():
            raise ProviderError("Google returned a catalog Manifold could "
                                "not parse.")
        gcp.list_instance_types = broken
        body = all_options(client)
        assert body["unavailable_providers"] == {
            "gcp": "Google returned a catalog Manifold could not parse."}
        assert providers_in(body["targets"]) == {"lambda", "shadeform"}


def test_a_provider_that_hangs_is_reported_not_waited_for(tmp_path,
                                                         monkeypatch):
    monkeypatch.setattr(main_module, "PLACEMENT_READ_TIMEOUT_SECONDS", 0.05)
    with deploy_client(tmp_path) as client:
        gcp, _shadeform = three_clouds(client)

        async def hang():
            await asyncio.sleep(30)
        gcp.list_instance_types = hang
        body = all_options(client)
        assert "did not answer" in body["unavailable_providers"]["gcp"]
        assert "unknown, not empty" in body["unavailable_providers"]["gcp"]
        assert providers_in(body["targets"]) == {"lambda", "shadeform"}


def test_an_unexpected_exception_is_named_by_type_only(tmp_path):
    with deploy_client(tmp_path) as client:
        _gcp, shadeform = three_clouds(client)

        async def explode():
            raise RuntimeError("Authorization: Bearer sk-not-for-display")
        shadeform.list_instance_types = explode
        body = all_options(client)
        reason = body["unavailable_providers"]["shadeform"]
        assert "RuntimeError" in reason
        assert "sk-not-for-display" not in str(body)


def test_every_provider_down_is_three_named_outages_not_empty_capacity(
        tmp_path):
    with deploy_client(tmp_path) as client:
        gcp, shadeform = three_clouds(client)
        shadeform.unavailable = "Shadeform timed out."

        async def gcp_down():
            raise ProviderUnavailable("Google credentials expired.")
        gcp.list_instance_types = gcp_down

        async def lambda_down():
            raise LambdaAPIError("global/unavailable", "down", status=503)
        client.app.state.orchestrator.providers.get_provider(
            "lambda").client.list_instance_types = lambda_down
        body = all_options(client)
        assert body["targets"] == [] and body["providers"] == []
        assert set(body["unavailable_providers"]) == {
            "gcp", "lambda", "shadeform"}


def test_a_real_gcp_whose_catalog_read_fails_is_named_not_empty(tmp_path):
    """The REAL GCP adapter, configured, whose one live call fails with
    something other than an auth error (a Google 503 here; a network error
    or the Compute API not yet enabled behave the same). It used to return
    an empty catalog, so both all-clouds answers listed GCP as read and
    offering nothing, with unavailable_providers {}: an outage reported as
    empty capacity. No network is touched: the SDK call is replaced."""
    from app.providers.gcp_provider import RealGCPProvider
    gcp = RealGCPProvider("my-project", "us-central1-a")

    async def google_503():
        raise RuntimeError("503 The service is currently unavailable.")
    gcp._accelerator_zones = google_503
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        client.app.state.orchestrator.providers.register("gcp", gcp)

        body = all_options(client)
        assert body["providers"] == ["lambda", "shadeform"]
        assert "unknown, not empty" in body["unavailable_providers"]["gcp"]
        assert "gcp" not in providers_in(body["targets"])

        plan = plan_all(client)
        assert plan["providers"] == ["lambda", "shadeform"]
        assert "503" in plan["unavailable_providers"]["gcp"]
        assert [e["provider"] for e in plan["catalog_errors"]] == ["gcp"]


def test_the_providers_are_read_in_parallel(tmp_path):
    with deploy_client(tmp_path) as client:
        gcp, shadeform = three_clouds(client)
        real_gcp, real_sf = gcp.list_instance_types, \
            shadeform.list_instance_types
        gate = asyncio.Event()
        started: list[str] = []

        # Each read waits for the OTHER to have started. Read one after
        # the other, the first would wait for ever and time out.
        async def gcp_read():
            started.append("gcp")
            if len(started) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), timeout=5)
            return await real_gcp()

        async def sf_read():
            started.append("shadeform")
            if len(started) == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), timeout=5)
            return await real_sf()
        gcp.list_instance_types = gcp_read
        shadeform.list_instance_types = sf_read
        body = all_options(client)
        assert body["unavailable_providers"] == {}
        assert sorted(started) == ["gcp", "shadeform"]


# =============================================================================
# 4. Ranking over HTTP
# =============================================================================

def test_without_a_model_the_cheapest_target_anywhere_is_first(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client)
        top = body["targets"][0]
        assert (top["provider"], top["instance_type"], top["region"]) \
            == CHEAPEST
        prices = [t["price_usd_per_hour"] for t in body["targets"]]
        assert prices == sorted(prices)
        assert body["ranking"] == ["price"]
        assert "model" not in body
        assert all("fit" not in t for t in body["targets"])


def test_persistent_puts_colocated_targets_ahead_of_cheaper_scratch(
        tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client, persistent="true")
        assert body["ranking"] == ["persistent_storage", "price"]
        labels = [t["storage"] for t in body["targets"]]
        rank = {"persistent": 0, "unknown": 1, "scratch": 2}
        assert [rank[x] for x in labels] == sorted(rank[x] for x in labels)
        top = body["targets"][0]
        assert top["provider"] == "lambda" and top["filesystem"]
        assert top["storage"] == "persistent"
        # The cheapest row overall is scratch-only and says so.
        cheapest = next(t for t in body["targets"]
                        if (t["provider"], t["instance_type"],
                            t["region"]) == CHEAPEST)
        assert cheapest["storage"] == "scratch"
        assert cheapest["filesystem"] is None
        # No filesystem means no size: null, not zero.
        assert cheapest["filesystem_bytes_used"] is None
        # A scratch-only cloud says why. Google's volumes were read, and
        # Manifold made none of them (test_volumes.py has the others).
        assert "scratch-only" in body["storage_notes"]["shadeform"]
        assert "lambda" not in body["storage_notes"]
        assert "gcp" not in body["storage_notes"]
        gcp_row = next(t for t in body["targets"] if t["provider"] == "gcp")
        assert gcp_row["storage"] == "scratch"


def test_with_a_model_the_machines_it_fits_on_come_first(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client, model_id=MODEL)
        assert body["ranking"] == ["model_fit", "price"]
        assert body["model"]["model_id"] == MODEL
        assert body["model"]["engine"] in ("vllm", "sglang")
        order = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
        ranks = [order[t["fit"]["verdict"]] if t["fit"] else 9
                 for t in body["targets"]]
        assert ranks == sorted(ranks)
        assert body["targets"][0]["fit"]["verdict"] == "fits"
        # The cheapest row anywhere (a 16 GB A4000) cannot hold the model,
        # so it is no longer first, and it says "no" rather than vanishing.
        cheapest = next(t for t in body["targets"]
                        if (t["provider"], t["instance_type"],
                            t["region"]) == CHEAPEST)
        assert cheapest["fit"]["verdict"] == "no"
        # Among the rows that fit, cheaper first.
        fitting = [t["price_usd_per_hour"] for t in body["targets"]
                   if t["fit"] and t["fit"]["verdict"] == "fits"
                   and not t["fit"]["context_lowered_from"]]
        assert fitting == sorted(fitting)


def test_the_fit_verdict_is_the_serving_compilers_own(tmp_path):
    """The reuse, pinned: for every machine type, the verdict on a
    launch-options row equals the one POST /models/plan gives that type."""
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client, model_id=MODEL)
        plan = client.post("/models/plan", json={"model_id": MODEL}).json()
        planned = {(c["provider"], c["instance_type"]): c["verdict"]
                   for c in plan["candidates"] if c["kind"] == "launch"}
        assert planned
        seen = 0
        for row in body["targets"] + body["blocked_targets"]:
            key = (row["provider"], row["instance_type"])
            if key in planned and row["fit"] is not None:
                assert row["fit"]["verdict"] == planned[key], key
                seen += 1
        assert seen


def test_model_and_persistent_together_rank_fit_then_storage_then_price(
        tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client, model_id=MODEL, persistent="true")
        assert body["ranking"] == ["model_fit", "persistent_storage",
                                   "price"]
        top = body["targets"][0]
        assert top["fit"]["verdict"] == "fits"
        assert top["storage"] == "persistent"
        # A persistent row that does NOT fit never beats a scratch row
        # that does.
        first_no = next(i for i, t in enumerate(body["targets"])
                        if t["fit"] and t["fit"]["verdict"] == "no")
        assert all(t["fit"] and t["fit"]["verdict"] != "no"
                   for t in body["targets"][:first_no])


def test_a_machine_with_no_gpu_has_no_verdict_and_sorts_last(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        lam = client.app.state.orchestrator.providers.get_provider(
            "lambda").client
        cpu = next(n for n, t in lam.instance_types.items()
                   if not t.specs.get("gpus"))
        # A copy: the mock's catalog entries are module-level objects
        # shared by every MockLambdaClient in the test run.
        lam.instance_types[cpu] = dataclasses.replace(
            lam.instance_types[cpu], regions_with_capacity=["us-east-1"])
        body = all_options(client, model_id=MODEL)
        assert body["targets"][-1]["instance_type"] == cpu
        assert body["targets"][-1]["fit"] is None


def test_prices_keep_the_basis_label_their_cloud_attaches(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client)
        for row in body["targets"] + body["blocked_targets"]:
            if row["provider"] == "gcp":
                # A dated list price: labelled, as on /instance-types.
                assert "list price" in row["price_basis"]
                # Its own, or the one that Google names a price for.
                assert row["price_basis_region"] in (
                    zone_to_region(row["region"]), "us-central1")
                assert row["capacity"] == "unknown"
            else:
                assert "price_basis" not in row
                assert row["capacity"] == "available"
        assert "does not report live capacity" in body["capacity_notes"][
            "gcp"]
        assert set(body["capacity_notes"]) == {"gcp"}


def test_types_with_no_capacity_say_which_cloud_they_are_on(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = all_options(client)
        assert {"provider": "lambda", "instance_type": "gpu_1x_gh200"} \
            in body["unavailable"]
        assert "shadeform" in providers_in(body["unavailable"])
        listed = {(t["provider"], t["instance_type"])
                  for t in body["targets"]}
        for entry in body["unavailable"]:
            assert (entry["provider"], entry["instance_type"]) not in listed


# =============================================================================
# 5. policy.yaml and the spend limit: flagged with the reason, never chosen
# =============================================================================

def test_a_type_policy_refuses_is_blocked_with_the_reason(tmp_path):
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_instance_types: [gpu_1x_a10]\n")
    with deploy_client(tmp_path, policy=policy) as client:
        three_clouds(client)
        body = all_options(client)
        assert body["targets"]
        assert {t["instance_type"] for t in body["targets"]} == {
            "gpu_1x_a10"}
        assert body["blocked_targets"]
        for row in body["blocked_targets"]:
            assert "policy refuses it" in row["blocked"]
        # The cheapest row anywhere is refused, so it is not first.
        assert CHEAPEST in {(r["provider"], r["instance_type"], r["region"])
                            for r in body["blocked_targets"]}


def test_policy_is_judged_per_region(tmp_path):
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_regions: [us-east-1]\n")
    with deploy_client(tmp_path, policy=policy) as client:
        three_clouds(client)
        body = all_options(client)
        assert {t["region"] for t in body["targets"]} == {"us-east-1"}
        assert any(r["provider"] == "lambda" and r["region"] != "us-east-1"
                   for r in body["blocked_targets"])


def test_a_target_over_the_spend_limit_is_blocked_with_the_reason(tmp_path):
    with deploy_client(tmp_path, guardrails=Guardrails(
            max_concurrent_instances=2, max_hourly_spend_usd=1.0)) as client:
        three_clouds(client)
        body = all_options(client)
        assert body["targets"]
        assert all(t["price_usd_per_hour"] <= 1.0 for t in body["targets"])
        assert body["blocked_targets"]
        for row in body["blocked_targets"]:
            assert row["price_usd_per_hour"] > 1.0
            assert "over the hourly spend limit" in row["blocked"]
            assert "$1.00" in row["blocked"]
        assert "price alone" in body["budget_note"]


def test_the_spend_limit_set_in_settings_is_the_one_used(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        before = all_options(client)
        assert any(t["price_usd_per_hour"] > 0.5 for t in before["targets"])
        resp = client.put("/preferences", json={
            "guardrails": {"max_hourly_spend_usd": 0.5}})
        assert resp.status_code == 200, resp.text
        after = all_options(client)
        assert after["targets"]
        assert all(t["price_usd_per_hour"] <= 0.5 for t in after["targets"])


def test_a_keys_own_spend_ceiling_blocks_for_that_key_only(tmp_path):
    token = "owner-token-for-placement"
    with deploy_client(tmp_path, api_token=token) as client:
        client.headers.update({"Authorization": f"Bearer {token}"})
        three_clouds(client)
        minted = client.post("/principals", json={
            "name": "capped", "role": "operator",
            "max_hourly_spend_usd": 0.5})
        assert minted.status_code in (200, 201), minted.text
        capped = TestClient(client.app)
        capped.headers.update({
            "Authorization": f"Bearer {minted.json()['token']}"})
        theirs = all_options(capped)
        assert all(t["price_usd_per_hour"] <= 0.5 for t in theirs["targets"])
        assert any("ceiling of the key 'capped'" in r["blocked"]
                   for r in theirs["blocked_targets"])
        mine = all_options(client)
        assert any(t["price_usd_per_hour"] > 0.5 for t in mine["targets"])


def test_the_budget_guard_and_the_advice_read_one_limit(tmp_path):
    with deploy_client(tmp_path, guardrails=Guardrails(
            max_concurrent_instances=2, max_hourly_spend_usd=1.0)) as client:
        orch = client.app.state.orchestrator
        assert orch.hourly_budget_cents() == 100
        assert orch.price_over_budget(100) is None
        assert "over the hourly spend limit" in orch.price_over_budget(101)


# =============================================================================
# 6. Without provider=all, nothing changed
# =============================================================================

def test_an_omitted_provider_answers_as_before(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        body = client.get("/launch-options").json()
        assert set(body) == {"targets", "unavailable", "provider", "mock"}
        assert body["provider"] == "lambda"
        assert providers_in(body["targets"]) == {"lambda"}
        assert all(isinstance(name, str) for name in body["unavailable"])
        # The one-cloud row shape, untouched.
        assert set(body["targets"][0]) == {
            "provider", "instance_type", "gpu", "price_usd_per_hour",
            "region", "filesystem", "filesystem_bytes_used", "colocated"}
        assert body["targets"][0]["filesystem"] == "manifold-data"
        named = client.get("/launch-options?provider=gcp").json()
        assert named["provider"] == "gcp"
        assert "unavailable_providers" not in named


def test_the_default_provider_preference_still_decides(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        resp = client.put("/preferences", json={
            "providers": {"default_provider": "shadeform"}})
        assert resp.status_code == 200, resp.text
        body = client.get("/launch-options").json()
        assert body["provider"] == "shadeform"
        assert providers_in(body["targets"]) == {"shadeform"}
        assert "unavailable_providers" not in body


def test_a_named_provider_that_is_down_still_fails_the_request(tmp_path):
    with deploy_client(tmp_path) as client:
        _gcp, shadeform = three_clouds(client)
        shadeform.unavailable = "Shadeform timed out."
        resp = client.get("/launch-options?provider=shadeform")
        assert resp.status_code == 503
        assert resp.json()["detail"] == "Shadeform timed out."


def test_model_id_and_persistent_are_refused_without_provider_all(tmp_path):
    with deploy_client(tmp_path) as client:
        for query in (f"?model_id={MODEL}", "?persistent=true",
                      f"?provider=lambda&model_id={MODEL}"):
            resp = client.get("/launch-options" + query)
            assert resp.status_code == 422, query
            assert "provider=all" in resp.json()["detail"]
        assert client.get("/launch-options?persistent=false"
                          ).status_code == 200


def test_all_is_not_a_provider_anything_can_launch_on(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/instances", json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": "", "provider": "all", "purpose": "test"})
        assert resp.status_code == 400
        assert "Unknown provider 'all'" in resp.json()["detail"]
        lam = client.app.state.orchestrator.providers.get_provider(
            "lambda").client
        assert lam.launch_calls == []


# =============================================================================
# 7. Planning has no side effects
# =============================================================================

def test_nothing_is_launched_audited_or_stored(tmp_path):
    with deploy_client(tmp_path) as client:
        gcp, shadeform = three_clouds(client)
        orch = client.app.state.orchestrator
        db = orch.db
        audit_before = len(db.list_audit(limit=1000))
        all_options(client)
        all_options(client, model_id=MODEL, persistent="true")
        resp = client.post("/models/plan", json={
            "model_id": MODEL, "provider": "all", "persistent": True})
        assert resp.status_code == 200, resp.text
        assert len(db.list_audit(limit=1000)) == audit_before
        assert db.pending_launch_count() == 0
        assert orch.providers.get_provider("lambda").client.launch_calls \
            == []
        assert gcp.instances == {}
        assert asyncio.run(shadeform.list_instances()) == []
        assert client.get("/instances").json()["instances"] == []


# =============================================================================
# 8. RBAC: the route, its role and its refusals are what they were
# =============================================================================

def test_roles_are_unchanged():
    assert ROUTE_ROLES[("GET", "/launch-options")] == "viewer"
    assert ROUTE_ROLES[("POST", "/models/plan")] == "viewer"


def test_a_viewer_may_ask_across_clouds_and_nobody_may_without_a_token(
        tmp_path):
    token = "owner-token-for-placement"
    with deploy_client(tmp_path, api_token=token) as client:
        three_clouds(client)
        anonymous = TestClient(client.app)
        assert anonymous.get("/launch-options?provider=all"
                             ).status_code == 401
        assert anonymous.post("/models/plan", json={
            "model_id": MODEL, "provider": "all"}).status_code == 401
        client.headers.update({"Authorization": f"Bearer {token}"})
        minted = client.post("/principals", json={
            "name": "watcher", "role": "viewer"}).json()
        viewer = TestClient(client.app)
        viewer.headers.update({"Authorization": f"Bearer {minted['token']}"})
        body = all_options(viewer, model_id=MODEL)
        assert body["targets"]
        assert viewer.post("/models/plan", json={
            "model_id": MODEL, "provider": "all"}).status_code == 200
        # Still a viewer: asking is all it may do.
        assert viewer.post("/instances", json={
            "instance_type": "gpu_1x_a10", "region": "us-east-1",
            "filesystem": "", "purpose": "x"}).status_code == 403


# =============================================================================
# 9. POST /models/plan with provider "all"
# =============================================================================

def plan_all(client, **body):
    resp = client.post("/models/plan", json={
        "model_id": MODEL, "provider": "all", **body})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_plan_all_names_an_outage_beside_the_other_clouds(tmp_path):
    with deploy_client(tmp_path) as client:
        _gcp, shadeform = three_clouds(client)
        shadeform.unavailable = "Shadeform timed out."
        plan = plan_all(client)
        assert plan["unavailable_providers"] == {
            "shadeform": "Shadeform timed out."}
        assert plan["providers"] == ["gcp", "lambda"]
        assert plan["hardware"]["provider"] in ("gcp", "lambda")
        assert "shadeform" not in providers_in(plan["candidates"])
        assert any("not every cloud could be read" in w and "shadeform" in w
                   for w in plan["warnings"])
        # The older field says the same thing.
        assert plan["catalog_errors"] == [
            {"provider": "shadeform", "error": "Shadeform timed out."}]


def test_plan_all_with_every_cloud_up_says_so(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        plan = plan_all(client)
        assert plan["unavailable_providers"] == {}
        assert plan["providers"] == ["gcp", "lambda", "shadeform"]
        assert not any("not every cloud" in w for w in plan["warnings"])


def test_plan_all_picks_the_cheapest_machine_that_fits_on_any_cloud(
        tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        plan = plan_all(client)
        usable = [c for c in plan["candidates"]
                  if c["kind"] == "launch" and c["verdict"] == "fits"
                  and not c["blocked"] and c["capacity"] == "available"
                  and not c["context_lowered_from"]]
        cheapest = min(usable, key=lambda c: c["price_usd_per_hour"])
        assert plan["hardware"]["instance_type"] == cheapest["instance_type"]
        assert plan["hardware"]["provider"] == "shadeform"
        # Every launch candidate says what it can attach.
        for c in plan["candidates"]:
            if c["kind"] == "launch":
                assert c["storage"] in ("persistent", "scratch", "unknown")
        assert "scratch-only" in plan["storage_notes"]["shadeform"]


def test_plan_all_persistent_prefers_a_machine_near_a_filesystem(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        plan = plan_all(client, persistent=True)
        assert plan["hardware"]["provider"] == "lambda"
        chosen = next(c for c in plan["candidates"]
                      if c["instance_type"]
                      == plan["hardware"]["instance_type"])
        assert chosen["storage"] == "persistent"
        assert chosen["verdict"] == "fits"


def test_plan_all_labels_gcp_prices_as_every_plan_does(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        plan = plan_all(client)
        gcp_rows = [c for c in plan["candidates"] if c["provider"] == "gcp"]
        for c in gcp_rows:
            assert "list price" in c["price_basis"]
        for c in plan["candidates"]:
            if c["provider"] != "gcp":
                assert "price_basis" not in c


def test_plan_all_never_chooses_a_machine_over_the_spend_limit(tmp_path):
    # Under $1.20/hr nothing that fits the model is affordable.
    guard = Guardrails(max_concurrent_instances=2, max_hourly_spend_usd=0.5)
    with deploy_client(tmp_path, guardrails=guard) as client:
        three_clouds(client)
        plan = plan_all(client)
        blocked = [c for c in plan["candidates"]
                   if c["price_usd_per_hour"] > 0.5]
        assert blocked
        for c in blocked:
            assert "over the hourly spend limit" in c["blocked"]
        if plan["hardware"] is not None:
            assert plan["hardware"]["price_usd_per_hour"] <= 0.5
        else:
            assert plan["deployable"] is False


def test_plan_all_reports_policy_and_budget_reasons_together(tmp_path):
    policy = write_policy(tmp_path, "launch:\n"
                          "  allowed_instance_types: [gpu_1x_a10]\n")
    guard = Guardrails(max_concurrent_instances=2, max_hourly_spend_usd=2.0)
    with deploy_client(tmp_path, policy=policy, guardrails=guard) as client:
        three_clouds(client)
        plan = plan_all(client)
        h100 = next(c for c in plan["candidates"]
                    if c["instance_type"] == "gpu_1x_h100_sxm5")
        assert "policy refuses it" in h100["blocked"]
        assert "over the hourly spend limit" in h100["blocked"]
        if plan["hardware"] is not None:
            assert plan["hardware"]["instance_type"] == "gpu_1x_a10"


def test_plan_without_all_keeps_its_shape(tmp_path):
    guard = Guardrails(max_concurrent_instances=2, max_hourly_spend_usd=0.5)
    with deploy_client(tmp_path, guardrails=guard) as client:
        three_clouds(client)
        plan = client.post("/models/plan", json={"model_id": MODEL}).json()
        for key in ("unavailable_providers", "providers", "storage_notes"):
            assert key not in plan
        assert all("storage" not in c for c in plan["candidates"])
        # The spend limit is the launch guard's business on this path, as
        # it has been since Phase 115: nothing is blocked for it here.
        assert not any("spend limit" in c["blocked"]
                       for c in plan["candidates"])
        assert plan["catalog_errors"] == []


def test_a_plan_or_deploy_without_a_provider_stays_on_the_default(tmp_path):
    """The brief: an omitted provider "still honors the account's
    default_provider preference". A plan with no provider used to rank
    every registered cloud by price, so once Shadeform was set up a deploy
    with no provider launched there (cheapest), scratch-only and billed to
    another wallet, while the default still said Lambda. Review, round 2."""
    with deploy_client(tmp_path) as client:
        _gcp, shadeform = three_clouds(client)
        plan = client.post("/models/plan", json={"model_id": MODEL}).json()
        assert providers_in(c for c in plan["candidates"]
                            if c["kind"] == "launch") == {"lambda"}
        resp = client.post("/models/deploy", json={
            "model_id": MODEL, "auto_launch": True, "purpose": "default"})
        assert resp.status_code == 202, resp.text
        assert resp.json()["launch"]["provider"] == "lambda"
        assert shadeform.launch_requests == []
        # The default decides, whichever cloud it names.
        resp = client.put("/preferences", json={
            "providers": {"default_provider": "shadeform"}})
        assert resp.status_code == 200, resp.text
        plan = client.post("/models/plan", json={"model_id": MODEL}).json()
        assert providers_in(c for c in plan["candidates"]
                            if c["kind"] == "launch") == {"shadeform"}
        # "all" still asks every cloud.
        plan = client.post("/models/plan", json={
            "model_id": MODEL, "provider": "all"}).json()
        assert providers_in(plan["candidates"]) >= {"lambda", "shadeform"}


def test_a_providers_own_timeout_is_named_on_the_default_plan(tmp_path):
    """The default plan sets no bound of its own. A provider that raised
    its own TimeoutError used to hit the "did not answer within N
    seconds" message with N = None, a TypeError, and a 500 for the whole
    plan. It is named like any other unreadable catalog."""
    with deploy_client(tmp_path) as client:
        gcp, _shadeform = three_clouds(client)

        async def own_deadline():
            raise TimeoutError("GCP's own deadline passed")
        gcp.list_instance_types = own_deadline
        resp = client.post("/models/plan", json={"model_id": MODEL})
        assert resp.status_code == 200, resp.text
        assert resp.json()["catalog_errors"] == [
            {"provider": "gcp", "error": "GCP's own deadline passed"}]


def test_plan_all_bounds_the_lambda_filesystem_read_too(tmp_path,
                                                       monkeypatch):
    """Every read the all-clouds plan makes is bounded, the Lambda
    filesystem list included: a stall there is said in the plan, and the
    clouds that answered are not held up behind it."""
    monkeypatch.setattr(main_module, "PLACEMENT_READ_TIMEOUT_SECONDS", 0.05)
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        lambda_client = client.app.state.orchestrator.providers.get_provider(
            "lambda").client

        async def stall():
            await asyncio.sleep(30)
        lambda_client.list_filesystems = stall
        plan = plan_all(client)
        assert any("filesystems could not be listed" in w
                   and "TimeoutError" in w for w in plan["warnings"])
        assert plan["unavailable_providers"] == {}


def test_persistent_is_refused_on_a_plan_without_provider_all(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/models/plan", json={
            "model_id": MODEL, "persistent": True})
        assert resp.status_code == 422
        assert "all" in resp.json()["detail"]


def test_deploy_does_not_take_all_as_a_provider(tmp_path):
    with deploy_client(tmp_path) as client:
        resp = client.post("/models/deploy", json={
            "model_id": MODEL, "purpose": "test", "provider": "all",
            "auto_launch": True})
        assert resp.status_code == 422
        assert "unknown provider 'all'" in resp.json()["detail"]
        lam = client.app.state.orchestrator.providers.get_provider(
            "lambda").client
        assert lam.launch_calls == []


def test_a_shadeform_type_with_no_capacity_is_not_planned_as_unknown(
        tmp_path):
    """Shadeform reports capacity, so a type with none anywhere is
    capacity "none" and never chosen. The plan used to claim capacity
    knowledge for Lambda alone."""
    with deploy_client(tmp_path) as client:
        _gcp, shadeform = three_clouds(client)
        specs = asyncio.run(shadeform.list_instance_types())
        empty = next(s.name for s in specs
                     if s.gpus and not s.regions_available)
        resp = client.post("/models/plan", json={
            "model_id": MODEL, "provider": "shadeform"})
        plan = resp.json()
        row = next((c for c in plan["candidates"]
                    if c["instance_type"] == empty), None)
        if row is not None:
            assert row["capacity"] == "none"
        assert (plan["hardware"] or {}).get("instance_type") != empty
        for c in plan["candidates"]:
            assert c["capacity"] in ("available", "none")


# =============================================================================
# 10. MCP: thin HTTP calls
# =============================================================================

@pytest.fixture
async def mcp_wired(tmp_path, mock_client, mock_storage, mock_sidecar):
    from asgi_lifespan import LifespanManager
    from app.hf_lookup import FixtureInspector
    from app.main import create_app
    from tests.conftest import make_settings, mock_connect_fn
    app = create_app(
        make_settings(tmp_path),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        hf_inspect_fn=FixtureInspector().inspect,
    )
    async with LifespanManager(app) as manager:
        registry = app.state.orchestrator.providers
        registry.register("gcp", MockGCPProvider())
        registry.register("shadeform", MockShadeformProvider())
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test",
        )
        yield app
        await mcp_server._client.aclose()
        mcp_server._client = old


async def test_mcp_list_launch_options_across_clouds(mcp_wired):
    result = await mcp_server.list_launch_options(
        provider="all", model_id=MODEL, note="where does this model fit")
    assert "error" not in result, result
    assert result["provider"] == "all"
    assert result["unavailable_providers"] == {}
    assert providers_in(result["targets"]) >= {"lambda", "shadeform"}
    assert result["targets"][0]["fit"]["verdict"] == "fits"
    assert result["model"]["model_id"] == MODEL


async def test_mcp_names_an_outage(mcp_wired):
    mcp_wired.state.orchestrator.providers.get_provider(
        "shadeform").unavailable = "Shadeform timed out."
    result = await mcp_server.list_launch_options(
        provider="all", persistent=True, note="outage")
    assert result["unavailable_providers"] == {
        "shadeform": "Shadeform timed out."}
    assert result["targets"][0]["storage"] == "persistent"


async def test_mcp_default_call_is_unchanged(mcp_wired):
    result = await mcp_server.list_launch_options(note="pick a box")
    assert result["provider"] == "lambda"
    assert "unavailable_providers" not in result
    refused = await mcp_server.list_launch_options(model_id=MODEL,
                                                   note="no all")
    assert "provider=all" in refused["error"]


async def test_mcp_plan_across_clouds(mcp_wired):
    plan = await mcp_server.plan_model_deployment(
        MODEL, provider="all", persistent=True, note="cross-cloud plan")
    assert "error" not in plan, plan
    assert plan["unavailable_providers"] == {}
    assert plan["hardware"]["provider"] == "lambda"


def test_a_dotted_model_deploys_on_shadeform(tmp_path):
    """Review, round two. A deploy (and so every autowake wake) names its
    launch serve-<model>, and most model ids have a dot in them. The
    launch was admitted (202), then the Shadeform adapter refused the
    name with "Rename the launch", to a caller who has no name field. The
    adapter now sends a name that fits, and the launch runs."""
    with deploy_client(tmp_path, hf_token="hf_x") as client:    # it is gated
        _gcp, shadeform = three_clouds(client)
        resp = client.post("/models/deploy", json={
            "model_id": "meta-llama/Llama-3.1-8B-Instruct",
            "auto_launch": True, "provider": "shadeform",
            "instance_type": "hyperstack:L40",
            "region": "hyperstack:montreal-canada-2", "purpose": "dotted"})
        assert resp.status_code == 202, resp.text
        launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
        assert launch["status"] == "active", launch["error"]
        sent = shadeform.launch_requests[-1]["name"]
        assert sent.startswith("serve-Llama-3-1-8B-Instruct-")
