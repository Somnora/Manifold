"""A model of one's own is on one filesystem, and only a machine that is launched with
it can read it (Phase 624). A deploy rented others: the server failed there, and the
machine cost money until somebody noticed."""

import pytest
from fastapi.testclient import TestClient

from app import placement
from app.autowake import AutowakeConfigError, validate_alias
from app.main import create_app
from tests.conftest import make_settings

MINE = "/data/models/support-8b"
A100 = "gpu_1x_a100_sxm4"       # free in us-east-1 and us-west-3; the filesystem is in the first


@pytest.fixture
def three(tmp_path):
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        yield client


def plan(client, **more):
    said = client.post("/models/plan", json={"model_id": MINE, "provider": "all", **more})
    assert said.status_code == 200, said.text
    return said.json()


def deploy(client, **more):
    return client.post("/models/deploy", json={
        "model_id": MINE, "purpose": "try it", "auto_launch": True, **more})


def launches(client):
    return client.app.state.orchestrator.db.list_launches()


@pytest.mark.parametrize("region", ["us-east-1", "us-west-3"])
def test_no_machine_is_rented_that_could_never_read_the_model(three, region):
    said = deploy(three, provider="lambda", instance_type=A100, region=region)
    assert said.status_code == 422
    assert said.json()["detail"] == (
        f"Nothing was launched: {MINE} is on a filesystem, and a machine has only the one "
        f"that it is launched with. Say which one with filesystem: manifold-data (us-east-1).")
    assert launches(three) == []


def test_a_cloud_without_filesystems_says_so(three):
    said = deploy(three, provider="shadeform", instance_type="hyperstack:L40")
    assert said.status_code == 422
    assert "have only their own disk" in said.json()["detail"]
    assert launches(three) == []


def test_a_plan_that_was_handed_in_is_held_to_the_same(three):
    made = plan(three, filesystem="manifold-data")
    said = three.post("/models/deploy", json={
        "plan": {**made, "deployable": True}, "purpose": "try it", "auto_launch": True,
        "provider": "lambda", "instance_type": A100, "region": "us-east-1"})
    assert said.status_code == 422 and "is on a filesystem" in said.json()["detail"]
    assert launches(three) == []


def test_with_its_filesystem_it_goes_where_that_is(three):
    said = deploy(three, provider="lambda", instance_type=A100, filesystem="manifold-data")
    assert said.status_code == 202, said.text
    launch = said.json()["launch"]
    assert (launch["region"], launch["filesystem"]) == ("us-east-1", "manifold-data")


def test_a_model_from_hugging_face_needs_none(three):
    said = deploy(three, model_id="Qwen/Qwen3-8B", provider="lambda", instance_type=A100,
                  region="us-west-3")
    assert said.status_code == 202, said.text


@pytest.mark.parametrize("disk", [None, "manifold-data"])
def test_the_plan_lists_the_machines_that_can_have_it(three, disk):
    rows = plan(three, **({"filesystem": disk} if disk else {}))["candidates"]
    offered = {(r["provider"], where) for r in rows if not r["blocked"]
               for where in r["regions_offered"]}
    lambdas, googles = ("lambda", "us-east-1"), ("gcp", "us-central1-a")
    assert offered == ({lambdas} if disk else {lambdas, googles})   # where each one has one
    assert all("only its own disk" in r["blocked"] for r in rows
               if r["provider"] == "shadeform")


def test_the_plan_of_another_model_is_as_it_was(three):
    rows = plan(three, model_id="Qwen/Qwen3-8B")["candidates"]
    assert any(r["provider"] == "shadeform" and not r["blocked"] for r in rows)
    said = three.post("/models/plan", json={
        "model_id": "Qwen/Qwen3-8B", "filesystem": "manifold-data"})
    assert said.status_code == 422 and "is not a path there" in said.json()["detail"]


def test_a_running_machine_without_it_is_not_offered(client, mock_client):
    from tests.test_reconcile import launch_connected
    _launch, iid = launch_connected(client)
    db = client.app.state.orchestrator.db
    launch = db.find_launch_by_instance(iid)

    def there(disk, **more):
        db._conn.execute("UPDATE launches SET filesystem = ? WHERE id = ?", (disk, launch["id"]))
        said = client.post("/models/plan", json={"model_id": MINE, **more}).json()
        return ([c["instance_id"] for c in said["candidates"] if c["instance_id"]],
                [s["reason"] for s in said["skipped_instances"]])

    assert there("manifold-data") == ([iid], [])
    assert there("manifold-data", filesystem="manifold-data") == ([iid], [])
    assert there("") == ([], ["it was launched without a filesystem, and the model is on one"])
    assert there("other", filesystem="manifold-data") == (
        [], ["it has the filesystem other, not manifold-data"])


FREE = {"name": "a", "region": "r1"}
HELD = {"name": "b", "region": "r2", "in_use_by": "i-1"}


@pytest.mark.parametrize("regions, said, name, answer", [
    (["r1", "r2"], {"filesystems": [FREE, HELD]}, None, (["r1"], "")),
    (["r1", "r2"], {"filesystems": [FREE, HELD]}, "a", (["r1"], "")),
    (["r1", "r2"], {"filesystems": [FREE, HELD]}, "b",
     ([], "b is attached to another machine")),
    (["r3"], {"filesystems": [FREE]}, "a", ([], "a is in r1, and it is not there")),
    (["r3"], {"filesystems": [FREE]}, None, ([], "none of your filesystems is where it is")),
    (["r1"], {"filesystems": [FREE]}, "x", ([], "x is not at this cloud")),
    (["r1"], {"filesystems": []}, None,
     ([], "you have no filesystem at this cloud, and the model is on one")),
    ([], {"filesystems": [FREE]}, None, ([], "")),          # free nowhere just now
    (["r1"], {"filesystems_unknown": "no answer"}, None, (["r1"], "")),
])
def test_where_a_machine_can_have_the_filesystem(regions, said, name, answer):
    assert placement.within_reach(regions, said, name, filesystem_supported=True) == answer


def test_a_cloud_without_any(tmp_path):
    regions, why = placement.within_reach(["r1"], {}, None, filesystem_supported=False)
    assert regions == [] and "only its own disk" in why


def test_a_model_that_wakes_by_itself_is_refused_when_it_is_saved():
    raw = {"name": "mine", "model_id": MINE, "provider": "lambda", "instance_type": A100,
           "region": "us-east-1", "max_active_seconds": 3600, "idle_timeout_seconds": 900}
    bounds = {"providers": ["lambda"], "idle_bounds": (60, 9e4), "active_bounds": (60, 9e4)}
    with pytest.raises(AutowakeConfigError, match="is on a filesystem"):
        validate_alias(raw, **bounds)
    assert validate_alias({**raw, "filesystem": "manifold-data"}, **bounds)[
        "filesystem"] == "manifold-data"



def test_a_person_chooses_the_machine_when_the_size_is_a_guess(three):
    """The form's button stayed grey: the plan counted as not deployable for good."""
    for mine in (MINE, "/data/models/mails"):       # a size in its name, and none at all
        made = plan(three, model_id=mine)
        assert (made["deployable"], made["choose_machine"]) == (False, True), mine
    said = deploy(three, model_id="/data/models/mails", provider="lambda",
                  instance_type=A100, filesystem="manifold-data")
    assert said.status_code == 202, said.text


def test_with_a_size_that_was_read_nobody_is_asked(three):
    made = plan(three, model_id="Qwen/Qwen3-8B")
    assert (made["deployable"], made["choose_machine"]) == (True, False)


def test_a_choice_that_would_be_refused_is_not_offered(three):
    # Its filesystem is at no cloud, so there is no machine to choose.
    made = plan(three, filesystem="gone")
    assert (made["deployable"], made["choose_machine"]) == (False, False)
    assert all("gone is not at this cloud" in r["blocked"] or "only its own disk" in r["blocked"]
               for r in made["candidates"])
