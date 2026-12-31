"""A plan knows how large a machine's own disk is (Phase 317). A Google machine
has 200 GB whatever its GPUs hold, and a cloud of Shadeform's has 100 GB: a
model of 221 GB was planned on eight H100s that could not store it."""

import pytest

from app.config import Guardrails
from app.model_compiler import PlanRequest, compile_serving_plan
from tests.test_cross_cloud_placement import three_clouds
from tests.test_model_compiler import meta, option
from tests.test_model_deploy import counts, deploy_client

LARGE = "zai-org/GLM-4.5-Air"               # 221 GB
SMALL = "Qwen/Qwen3-8B"                     # 16 GB
EIGHT = {"gpus": 8, "instance_type": "eight"}


def planned(model, **about_the_machine):
    plan = compile_serving_plan(meta(model), PlanRequest(model_id=model),
                                [option(**{"instance_type": "one", **about_the_machine})])
    machine = plan["candidates"][0]
    return plan, machine["blocked"], [n for n in machine["notes"] if "disk" in n]


def test_a_cloud_without_filesystems_has_only_that_disk():
    plan, blocked, _ = planned(LARGE, **EIGHT, disk_gb=200, only_its_disk=True)
    assert blocked == "the model is 221 GB to download, more than its own disk of 200 GB"
    assert not plan["deployable"] and blocked in " ".join(plan["warnings"])


def test_elsewhere_a_filesystem_can_have_the_room():
    plan, blocked, notes = planned(LARGE, **EIGHT, disk_gb=200)
    assert plan["deployable"] and not blocked and plan["hardware"]["disk_gb"] == 200
    assert notes == ["the model is 221 GB to download, more than its own disk of 200 GB: "
                     "launch it with a filesystem that has room for it"]
    assert f"on eight: {notes[0]}" in plan["warnings"]


@pytest.mark.parametrize("disk_gb, only, notes", [
    (60, True, ["the model leaves 44 GB of its own disk of 60 GB for the system and the "
                "server's image"]),
    (60, False, ["the model leaves 44 GB of its own disk of 60 GB for the system and the "
                 "server's image, unless a filesystem is attached"]),
    (100, True, []),
    (None, True, []),                       # the cloud does not say
])
def test_what_is_left_beside_the_model(disk_gb, only, notes):
    plan, blocked, said = planned(SMALL, disk_gb=disk_gb, only_its_disk=only)
    assert plan["deployable"] and not blocked and said == notes
    assert "disk" not in " ".join(plan["warnings"])


def test_a_guessed_size_refuses_nothing():
    model = {**meta(SMALL), "weights_gb": None, "weights_basis": None, "params_b": 8.0}
    plan = compile_serving_plan(model, PlanRequest(model_id=SMALL),
                                [option(disk_gb=10, only_its_disk=True)])
    assert not plan["candidates"][0]["blocked"]


def test_each_cloud_says_how_large_its_disks_are(tmp_path):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        disks = {cloud: {name: t["specs"]["storage_gib"] for name, t in client.get(
            "/instance-types", params={"provider": cloud}).json().items()}
            for cloud in ("lambda", "gcp", "shadeform")}
        assert disks["lambda"]["gpu_1x_a10"] == 1434
        assert set(disks["gcp"].values()) == {200}
        assert disks["shadeform"]["hyperstack:A4000"] == 100
        assert 0 not in disks["shadeform"].values()


@pytest.mark.parametrize("supplied", [False, True])
def test_no_machine_is_launched_whose_disk_is_too_small(tmp_path, supplied):
    with deploy_client(tmp_path) as client:
        three_clouds(client)
        ask = {"model_id": LARGE, "provider": "gcp", "instance_type": "a3-highgpu-8g"}
        if supplied:
            plan = client.post("/models/plan", json={
                "model_id": LARGE, "provider": "gcp"}).json()
            assert plan["hardware"]["disk_gb"] == 200, plan["warnings"]
            ask = {"plan": plan}
        ask.update(auto_launch=True, purpose="x")
        said = client.post("/models/deploy", json=ask)
        assert said.status_code == 409 and counts(client) == (0, 0)
        assert (f"{LARGE} is 221 GB to download, and the own disk of" in said.json()["detail"]
                and "has 200 GB: name a filesystem" in said.json()["detail"])
        # With one it goes on to the guards of a launch.
        other = client.post("/models/deploy", json={**ask, "filesystem": "a-volume"})
        assert "to download, and the own disk of" not in other.text


def test_a_volume_has_to_have_the_room_and_brings_its_zone(tmp_path):
    with deploy_client(tmp_path, guardrails=Guardrails(
            max_concurrent_instances=2, max_hourly_spend_usd=100.0)) as client:
        gcp, _ = three_clouds(client)
        for name, size_gb in (("small", 200), ("large", 500)):
            made = client.post("/volumes", json={
                "name": name, "zone": "us-central1-b", "size_gb": size_gb})
            assert made.status_code in (200, 201), made.text
        ask = {"model_id": LARGE, "provider": "gcp", "instance_type": "a2-ultragpu-8g",
               "auto_launch": True, "purpose": "x"}
        said = client.post("/models/deploy", json={**ask, "filesystem": "small"})
        assert said.status_code == 409 and said.json()["detail"] == (
            f"{LARGE} is 221 GB to download, and the volume small has 200 GiB")
        assert counts(client) == (0, 0)
        said = client.post("/models/deploy", json={**ask, "filesystem": "large"})
        assert said.status_code == 202, said.text
        assert said.json()["launch"]["region"] == "us-central1-b"


def test_a_model_that_fits_is_launched_without_a_filesystem(tmp_path):
    with deploy_client(tmp_path) as client:
        said = client.post("/models/deploy", json={
            "model_id": SMALL, "auto_launch": True, "purpose": "x"})
        assert said.status_code == 202, said.text
