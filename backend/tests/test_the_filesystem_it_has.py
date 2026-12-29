"""A machine that Manifold did not launch keeps files on the filesystem it has (Phase 433)."""

import pytest

from app.lambda_api import InstanceInfo, RealLambdaClient
from tests.conftest import set_data_safety
from tests.test_parallel_dispatch import wait_task
from tests.test_power_user import wait_connected

KEEPS_FILES = {"template": "gpu-smoke", "parameters": {}}


@pytest.fixture
def machine(client, mock_client):
    """One that was started in Lambda's console, and that Manifold has found."""
    async def start(filesystem, names=("research",)):
        mock_client.instances["i-theirs"] = InstanceInfo(
            id="i-theirs", name="theirs", status="active", ip="10.0.0.9", region="us-east-1",
            instance_type="gpu_1x_a10", hourly_rate_cents=129, file_system_names=list(names),
            filesystem=filesystem)
        await client.app.state.orchestrator.adopt_running_instances(startup=False)

    def there(*args, **kwargs):
        client.portal.call(lambda: start(*args, **kwargs))
        wait_connected(client, "i-theirs")
        return client.app.state.orchestrator.connections["i-theirs"]
    return there


def test_a_job_keeps_its_files_there(client, machine):
    machine("research")
    task = client.post("/tasks", json={**KEEPS_FILES, "target_instance_id": "i-theirs"})
    done = wait_task(client, task.json()["task"]["id"], ("succeeded",))
    assert done["storage_mode"] == "persistent"
    assert done["output_paths"] == ["/lambda/nfs/research/smoke"]


def test_its_files_are_saved_before_it_ends(client, machine, mock_sidecar):
    conn = machine("research")
    set_data_safety(client, to_filesystem=True, to_local=False)
    saved = client.post("/instances/i-theirs/sync")
    assert saved.status_code == 200, saved.text
    copies = [c for c in conn._conn.commands if "rsync" in c]
    assert "/lambda/nfs/research/ephemeral-backup/undated-i-theirs/" in copies[-1]
    assert "mountpoint -q /lambda/nfs/research" in copies[-1]


def listed(client):
    return next(row for row in client.get("/instances").json()["instances"]
                if row["id"] == "i-theirs")


def test_one_without_any_is_named_as_that(client, machine):
    machine("", names=())
    refused = client.post("/tasks", json={**KEEPS_FILES, "target_instance_id": "i-theirs"})
    assert refused.status_code == 409 and "without a filesystem" in refused.json()["detail"]
    assert listed(client)["has_filesystem"] is False    # what the Jobs page goes by


def test_the_list_says_what_the_refusal_goes_by(client, machine):
    machine("research")
    assert listed(client)["has_filesystem"] is True


def test_one_that_is_mounted_elsewhere_is_not_guessed_at(client, machine):
    machine(None)
    assert client.app.state.orchestrator.db.filesystem_of("i-theirs") is None
    assert listed(client)["has_filesystem"] is None
    assert "has no filesystem" in client.post("/instances/i-theirs/sync").json()["detail"]


@pytest.mark.parametrize("answer, there", [
    ({"file_system_names": []}, ""),
    ({}, ""),
    ({"file_system_names": ["a", "b"]}, "a"),
    ({"file_system_names": ["a"],
      "file_system_mounts": [{"mount_point": "/lambda/nfs/a", "file_system_id": "1"}]}, "a"),
    ({"file_system_names": ["a", "b"],
      "file_system_mounts": [{"mount_point": "/data/a", "file_system_id": "1"},
                             {"mount_point": "/lambda/nfs/b", "file_system_id": "2"}]}, "b"),
    ({"file_system_names": ["a"],
      "file_system_mounts": [{"mount_point": "/data/a", "file_system_id": "1"}]}, None),
])
def test_where_lambda_mounted_it(answer, there):
    machine = RealLambdaClient._instance_from_api({
        "id": "1", "status": "active", "region": {"name": "us-east-1"},
        "instance_type": {"name": "gpu_1x_a10", "price_cents_per_hour": 129}, **answer})
    assert machine.filesystem == there


def test_a_launch_of_ours_goes_by_what_was_asked_for(client, mock_client):
    """The cloud's word counts only where there is no launch to ask."""
    db = client.app.state.orchestrator.db
    launch = db.create_launch(requested_type="gpu_1x_a10", region="us-east-1", filesystem=None,
                              connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch, lambda_instance_id="i-ours", status="active")
    db.note_adopted_filesystem("i-ours", "other")
    assert db.filesystem_of("i-ours") == ""
