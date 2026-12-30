"""Phases 200 and 201: a launch that finds no capacity says what is free
instead, and says it at once when the cloud's own list agrees."""

import copy

from app.config import Guardrails, LaunchPolicy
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
    assert error.startswith("No capacity after 1 attempt: no ")   # the dispatcher reads this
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
    assert error.endswith("in any other region either: try again later.")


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


# -- how often it is tried (Phase 201) ---------------------------------------

class Listing(MockLambdaClient):
    """Every create is refused. `lists` is what the cloud says, one reading
    after the other: the regions where H100 is free, or an error."""

    def __init__(self, lists):
        super().__init__(instance_types=copy.deepcopy(DEFAULT_MOCK_TYPES),
                         scripted_launch_errors=[capacity_error()] * 20)
        self.lists, self.read = lists, 0

    async def list_instance_types(self):
        types = await super().list_instance_types()
        if not self.launch_calls:
            return types                     # the admission of the launch
        said = self.lists[min(self.read, len(self.lists) - 1)]
        self.read += 1
        if isinstance(said, Exception):
            raise said
        types[H100].regions_with_capacity = said
        return types


async def tried(tmp_path, db, lists, **settings):
    mock = Listing(lists)
    orch = Orchestrator(make_settings(tmp_path, **settings), mock, db,
                        connect_fn=mock_connect_fn)
    asked = await orch.request_launch(instance_type=H100, region="us-west-1",
                                      filesystem="")
    final = await orch.wait_for_launch(asked["id"])
    assert final["status"] == "failed"
    assert final["error"].startswith("No capacity after ")
    return final["attempts"], mock


async def test_one_refusal_is_enough_when_the_list_says_the_same(tmp_path, db):
    assert (await tried(tmp_path, db, [[]]))[0] == 1
    assert (await tried(tmp_path, db, [["us-west-2"]]))[0] == 1       # elsewhere


async def test_a_list_that_says_there_is_one_is_worth_all_attempts(tmp_path, db):
    assert (await tried(tmp_path, db, [["us-west-1"]]))[0] == 5


async def test_it_stops_when_the_list_has_caught_up(tmp_path, db):
    assert (await tried(tmp_path, db, [["us-west-1"], ["us-west-1"], []]))[0] == 3


async def test_a_list_that_cannot_be_read_says_nothing(tmp_path, db):
    attempts, mock = await tried(tmp_path, db, [RuntimeError("silent")])
    assert (attempts, mock.read) == (5, 5)
    assert (await tried(tmp_path, db, [RuntimeError("silent"), []]))[0] == 2


async def test_a_cloud_that_does_not_report_capacity_is_asked_once(tmp_path, db):
    """Google lists where a type is sold. Only trying tells, and its list
    takes seconds to read."""
    orch = Orchestrator(make_settings(tmp_path), Listing([[]]), db,
                        connect_fn=mock_connect_fn)
    read = []

    async def sold_here(plan):
        read.append(plan)
        return {H100: spec(H100, "1x H100 (80 GB)", 329, ["us-west-1"], reports=False)}
    orch._cloud_types = sold_here
    asked = await orch.request_launch(instance_type=H100, region="us-west-1",
                                      filesystem="")
    final = await orch.wait_for_launch(asked["id"])
    assert (final["attempts"], len(read)) == (5, 1)
    assert final["error"].endswith("add fallback types in config.yaml.")


async def test_a_fallback_that_is_free_is_worth_all_attempts(tmp_path, db):
    """One round tries both types."""
    policy = LaunchPolicy(max_attempts=3, backoff_base_seconds=0, backoff_max_seconds=0,
                          fallback_instance_types=("gpu_1x_a10",))
    for regions, attempts in ((["us-west-1"], 6), ([], 2)):
        types = copy.deepcopy(DEFAULT_MOCK_TYPES)
        types[H100].regions_with_capacity = []
        types["gpu_1x_a10"].regions_with_capacity = regions
        mock = MockLambdaClient(instance_types=types,
                                scripted_launch_errors=[capacity_error()] * 10)
        orch = Orchestrator(make_settings(tmp_path, launch=policy), mock, db,
                            connect_fn=mock_connect_fn)
        asked = await orch.request_launch(instance_type=H100, region="us-west-1",
                                          filesystem="")
        assert (await orch.wait_for_launch(asked["id"]))["attempts"] == attempts


async def test_a_launch_that_was_ended_meanwhile_stays_ended(tmp_path, db):
    mock = Listing([[]])
    orch = Orchestrator(make_settings(tmp_path), mock, db, connect_fn=mock_connect_fn)
    asked = await orch.request_launch(instance_type=H100, region="us-west-1",
                                      filesystem="")
    read = mock.list_instance_types

    async def ends_it():
        if mock.launch_calls:
            db.update_launch(asked["id"], status="terminated")
        return await read()
    mock.list_instance_types = ends_it
    await orch.wait_for_launch(asked["id"])
    assert db.get_launch(asked["id"])["status"] == "terminated"
