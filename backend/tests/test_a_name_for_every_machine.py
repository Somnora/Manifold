"""Phase 539: a machine that nobody named is "a10-1", on its card, in the bell and
in every message. It was "manifold-a9ee8bdacbe7" there and "gpu_1x_a10" here."""
import pytest

from app import machine_names
from app.providers import gcp_catalog, gcp_provider
from tests.conftest import wait_for_launch_status


@pytest.mark.parametrize("description, kind, short", [
    ("A10 (24 GB PCIe)", "gpu_1x_a10", "a10"),
    ("1x A10 (24 GB PCIe)", "gpu_1x_a10", "a10"),
    ("A100 (80 GB SXM4)", "gpu_8x_a100_80gb_sxm4", "8xa100"),
    ("Tesla V100 (16 GB)", "gpu_8x_v100", "8xv100"),
    ("RTX 6000 (24 GB)", "gpu_1x_rtx6000", "rtx6000"),
    ("N/A", "cpu_4x_general", "cpu"),
    ("4x L4", "g2-standard-48", "4xl4"),
    ("2x RTX_A6000 (48 GB)", "hyperstack/A6000x2", "2xrtxa6000"),
    ("", "gpu_8x_h100_sxm5", "8xh100"),         # a plan from before a restart
    ("", "n1-standard-4-t4", "machine"),
])
def test_a_gpu_in_one_word(description, kind, short):
    assert machine_names.short_gpu(description, kind) == short


def test_googles_machines_in_one_word():
    said = {entry.name: machine_names.short_gpu(
        machine_names.gpu_of(gcp_provider.shelf_spec(entry, [])), entry.name)
        for entry in gcp_catalog.SHELF}
    assert said["n1-standard-4-t4"] == "t4" and said["g2-standard-48"] == "4xl4"
    assert said["a3-highgpu-8g"] == "8xh100"


def test_a_number_is_never_used_again():
    assert machine_names.next_name("a10", []) == "a10-1"
    assert machine_names.next_name("a10", ["a10-1", "a10-3", "a100-9", "trainer", None]) == "a10-4"


def launched(client, **more):
    made = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data", **more})
    assert made.status_code == 202, made.text
    return wait_for_launch_status(client, made.json()["launch"]["id"], ("active",))["lambda_instance_id"]


def card(client, machine):
    return next(i for i in client.get("/instances").json()["instances"] if i["id"] == machine)


def test_every_machine_has_a_name(client):
    db = client.app.state.orchestrator.db
    first = launched(client)
    shown = card(client, first)
    assert shown["name"] == "a10-1" == db.machine_name(first)
    # Its cloud goes on calling it by the launch: a lost one is found by that.
    assert shown["cloud_name"] == f"manifold-{shown['launch_id']}"
    assert client.delete(f"/instances/{first}?force=true").status_code == 200

    second = launched(client)
    assert card(client, second)["name"] == "a10-2"
    client.post(f"/instances/{second}/name", json={"name": "trainer"})
    assert card(client, second)["name"] == "trainer" == db.machine_name(second)
    # The list of launches says the same, also of the one that is gone.
    listed = client.get("/launches").json()["launches"]
    assert {launch["lambda_instance_id"]: launch["name"] for launch in listed} == {
        first: "a10-1", second: "trainer"}
    for path in (f"/launches/{shown['launch_id']}", f"/launches/{shown['launch_id']}/wait"):
        assert client.get(path).json()["name"] == "a10-1", path
    assert client.delete(f"/instances/{second}?force=true").status_code == 200

    # One that was named at its launch keeps that name, also when its cloud had
    # to write it another way, as Google does and as a workspace's machines are.
    third = launched(client, name="crops")
    client.app.state.orchestrator.client.instances[third].name = "manifold-c-1f-n0"
    client.app.state.orchestrator.clouds.changed("lambda")
    assert card(client, third)["name"] == "crops" == db.machine_name(third)
    assert card(client, third)["cloud_name"] == "manifold-c-1f-n0"
