"""Phase 200: a launch that finds no capacity says what is free instead."""

import copy

from app.config import Guardrails
from app.estimates import free_instead
from app.lambda_api import DEFAULT_MOCK_TYPES, MockLambdaClient, capacity_error
from app.orchestrator import Orchestrator
from app.policy import Policy, RuleSet
from app.providers.base import CloudInstanceTypeSpec
from tests.conftest import make_settings, mock_connect_fn

H100 = "gpu_1x_h100_pcie"


def spec(name, description, cents, regions, *, gpus=1, reports=True):
    return CloudInstanceTypeSpec(
        name=name, description=description, vcpus=1, ram_gb=1, gpus=gpus,
        gpu_ram_gb=0, price_cents_per_hour=cents, regions_available=regions,
        reports_capacity=reports)


WANTED = spec("wanted", "1x A6000 (48 GB)", 109, [])


def named(specs, region="here", may=lambda spec, region: True, **more):
    return free_instead([WANTED, *specs], "wanted", region, may_launch=may, **more)


# -- which machines ----------------------------------------------------------

def test_a_smaller_machine_is_not_named_and_one_of_the_same_size_is():
    said = named([spec("small", "1x A10 (24 GB)", 50, ["here"]),
                  spec("same", "1x A40 (48 GB)", 120, ["here"])])
    assert said == "same (48 GB, $1.20/hr) in here"


def test_the_number_of_gpus_is_said():
    assert named([spec("two", "2x A10 (24 GB)", 150, ["here"], gpus=2)]) == (
        "two (2 GPUs, 48 GB, $1.50/hr) in here")


def test_an_arm_processor_is_said():
    assert "ARM processor" in named([spec("grace", "1x GH200 (96 GB)", 229, ["here"])])


def test_the_own_region_comes_first_then_the_price_and_three_are_enough():
    specs = [spec(f"m{cents}", "1x H100 (80 GB)", cents, regions) for cents, regions in (
        (100, ["there"]), (400, ["here", "there"]), (300, ["here"]), (200, ["there"]))]
    assert [part.split()[0] for part in named(specs).split("; ")] == ["m300", "m400", "m100"]
    assert [part.split()[0] for part in named(specs, region="").split("; ")] == [
        "m100", "m200", "m300"]
    assert "there" not in named(specs, only_region=True)


def test_nothing_is_guessed():
    """No stated memory, no reported capacity, or a wanted type of unknown size."""
    assert named([spec("unsaid", "1x Something", 10, ["here"]),
                  spec("sold", "1x H100 (80 GB)", 10, ["here"], reports=False),
                  spec("full", "1x H100 (80 GB)", 10, [])]) == ""
    big = spec("big", "1x H100 (80 GB)", 10, ["here"])
    cpu = spec("cpu", "4x CPU General (16 GiB)", 10, [], gpus=0)
    for wanted in ("cpu", "not in the catalog"):
        assert free_instead([cpu, big], wanted, "here", may_launch=lambda *_: True) == ""


# -- the launch that failed --------------------------------------------------

async def failed(tmp_path, db, *, wanted=H100, regions=(), limit=10.0, policy=None,
                 free=None, **launch):
    """The error of a launch that found nothing, in a catalog where only
    `free` (name -> regions) has capacity, and `wanted` in `regions`."""
    types = copy.deepcopy(DEFAULT_MOCK_TYPES)
    free = {"gpu_2x_a6000": ["us-east-1"], "gpu_1x_a10": ["us-east-1"],
            **(free or {}), wanted: list(regions)}
    for name, info in types.items():
        info.regions_with_capacity = free.get(name, [])
    mock = MockLambdaClient(instance_types=types,
                            scripted_launch_errors=[capacity_error()] * 10)
    settings = make_settings(
        tmp_path, guardrails=Guardrails(max_concurrent_instances=2,
                                        max_hourly_spend_usd=limit))
    orch = Orchestrator(settings, mock, db, connect_fn=mock_connect_fn)
    if policy is not None:
        orch.policy = policy
    asked = await orch.request_launch(instance_type=wanted, region="us-east-1", **launch)
    final = await orch.wait_for_launch(asked["id"])
    assert final["status"] == "failed"
    return final["error"]


async def test_a_type_that_is_nowhere_names_what_is_free(tmp_path, db):
    error = await failed(tmp_path, db, filesystem="")
    assert error.startswith("No capacity after 5 attempts")   # the dispatcher reads this
    assert error.endswith(
        "try again later, or take another machine that is free now and has at least as "
        "much GPU memory: gpu_2x_a6000 (2 GPUs, 96 GB, $2.18/hr) in us-east-1.")


async def test_the_region_of_the_files_is_said(tmp_path, db):
    error = await failed(tmp_path, db, filesystem="manifold-data")
    assert error.endswith("Only a machine in us-east-1 can attach 'manifold-data'.")


async def test_a_type_that_is_free_elsewhere_names_one_beside_the_files(tmp_path, db):
    free = {"gpu_1x_h100_sxm5": ["us-west-1"]}
    error = await failed(tmp_path, db, filesystem="manifold-data",
                         regions=["us-west-1"], free=free)
    assert f"Available right now: {H100} in us-west-1" in error
    assert error.endswith("Free in us-east-1, with at least as much GPU memory: "
                          "gpu_2x_a6000 (2 GPUs, 96 GB, $2.18/hr) in us-east-1.")
    # Without files the other region is as good.
    assert "gpu_2x_a6000" not in await failed(
        tmp_path, db, filesystem="", regions=["us-west-1"], free=free)


async def test_a_machine_that_could_not_be_launched_is_not_named(tmp_path, db):
    """Over the spend limit by its price, or refused by policy."""
    free = {"gpu_8x_h100_sxm5": ["us-east-1"]}
    assert "gpu_8x_h100_sxm5" not in await failed(tmp_path, db, filesystem="", free=free)
    assert "gpu_8x_h100_sxm5" in await failed(tmp_path, db, filesystem="", free=free,
                                              limit=100.0)
    only = Policy(source="p", active=True,
                  launch=RuleSet(allowed_instance_types=("gpu_1x_*",)))
    error = await failed(tmp_path, db, filesystem="", policy=only)
    assert error.endswith("in any region right now; try again later.")


async def test_a_cluster_is_not_told_that_enough_are_free(tmp_path, db):
    from app.orchestrator import LaunchPlan
    orch = Orchestrator(make_settings(tmp_path), MockLambdaClient(), db,
                        connect_fn=mock_connect_fn)
    plan = LaunchPlan(launch_id="none", region="us-east-1", filesystem="",
                      connection_mode="direct-ssh", ssh_key_name="k",
                      types_to_try=["gpu_1x_a6000"], prices={}, name="n")
    types = await orch.providers.get_provider("lambda").list_instance_types()
    assert orch._free_instead(plan, types) != ""
    plan.mesh_mode = "wireguard"
    assert orch._free_instead(plan, types) == ""
