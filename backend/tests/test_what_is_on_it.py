"""Before a filesystem or a data volume is deleted, Manifold says what it knows
is on it (Phase 445).

A walk through the pages deleted the volume that held the saved files of a machine
that had just ended. Manifold had put them there, and said that it could not tell.
For a filesystem the page said "deletion of 0 B": Lambda counts every few hours."""

import httpx
import pytest

from app.data_safety import read_copies_size, read_use
from app.lambda_api import FilesystemInfo, RealLambdaClient
from tests.ssh_box import SCRATCH, VOLUME
from tests.test_idle_cpu_work import harness, looks   # noqa: F401 - a fixture
from tests.test_instance_disks import GB, Machine
from tests.test_rescue_over_ssh import box   # noqa: F401 - a fixture
from tests.test_volumes import mock_mode_client


def at(cloud, db, instance_id, filesystem):
    db._execute("UPDATE launches SET provider = ?, filesystem = ? "
                "WHERE lambda_instance_id = ?", (cloud, filesystem, instance_id))


def refusal(client, what):
    answer = client.delete(what)
    assert answer.status_code == 428, answer.text
    return answer.json()["detail"]


@pytest.fixture
def filesystem(client, mock_client):
    def with_count(bytes_used):
        mock_client.filesystems = [FilesystemInfo(
            id="1", name="crops", mount_point="/lambda/nfs/crops", region="us-east-1",
            is_in_use=False, bytes_used=bytes_used)]
        return refusal(client, "/filesystems/crops")
    return with_count


def test_lambdas_count_is_called_lambdas(filesystem, client):
    assert "(0 bytes by Lambda's count, which is updated every few hours, in us-east-1)" \
        in filesystem(0)
    assert "ended" not in filesystem(0)
    assert "Lambda does not say how much that is" in filesystem(None)
    deleted = client.delete("/filesystems/crops?confirm_name=crops")
    assert deleted.json() == {"deleted": "crops", "region": "us-east-1"}


def test_the_copies_that_manifold_put_there_are_named(filesystem, client):
    client.app.state.orchestrator.db.record_saved_copies("crops", 3 * GB)
    assert "Files saved from machines that have ended are on it: 3.0 GB (measured 20" \
        in filesystem(0)


async def test_a_count_that_lambda_leaves_out_is_not_zero():
    row = {"id": "1", "name": "crops", "mount_point": "/lambda/nfs/crops",
           "region": {"name": "us-east-1"}, "is_in_use": False}
    client = RealLambdaClient("k", transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": [row]})))
    [there] = await client.list_filesystems()
    assert there.bytes_used is None


def test_what_is_known_about_a_volume(tmp_path, monkeypatch):
    with mock_mode_client(tmp_path, monkeypatch) as c:
        db = c.app.state.orchestrator.db

        def listed():
            return next(v["last_known_contents"] for v in c.get("/volumes").json()["volumes"]
                        if v["name"] == "crops")
        c.post("/volumes", json={"name": "crops", "zone": "us-central1-a", "size_gb": 200})
        assert listed() == "Manifold never formatted it, and no machine was seen using it."
        # A machine had it, too short to be asked how full it is. It said that
        # none was seen, right above the button that deletes the disk.
        launch = db.create_launch(requested_type="n1-standard-4-t4", region="us-central1-a",
                                  filesystem="crops", connection_mode="direct-ssh",
                                  hourly_rate_cents=54, provider="gcp")
        assert "no machine was seen" in listed(), "a launch that became no machine"
        db.update_launch(launch, status="terminated", active_at="2027-01-02T03:04:05+00:00",
                         terminated_at="2027-01-03T03:04:05+00:00")
        assert listed() == ("A machine had it (2027-01-03), and nobody looked how much "
                            "is on it.")
        db._execute("DELETE FROM launches")
        # Formatted and mounted by hand: a job of ours wrote to it all the same.
        db.record_saved_copies("crops", 5000)
        assert listed().startswith("Files saved from machines that have ended are on it: 4.9 KB")
        db.forget_saved_copies("crops")
        db.mark_volume_formatted("crops", "ext4")
        assert listed() is None
        assert "What is on it is not known." in refusal(c, "/volumes/crops")
        db.record_volume_use("crops", 12 * GB)
        db.record_saved_copies("crops", 5000)
        said = listed()
        assert said.startswith("12.0 GB were in use when a machine last looked (20")
        assert "Files saved from machines that have ended are on it: 4.9 KB" in said
        assert said in refusal(c, "/volumes/crops")
        # One made later under the same name does not inherit it.
        assert c.delete("/volumes/crops?confirm_name=crops").status_code == 200
        c.post("/volumes", json={"name": "crops", "zone": "us-central1-a", "size_gb": 200})
        db.mark_volume_formatted("crops", "ext4")
        assert listed() is None


def test_a_disk_that_manifold_did_not_make(tmp_path, monkeypatch):
    with mock_mode_client(tmp_path, monkeypatch) as c:
        c.app.state.orchestrator.db.delete_volume("manifold-vol-demo")
        demo = next(v for v in c.get("/volumes").json()["volumes"]
                    if v["name"] == "manifold-vol-demo")
        assert demo["known_to_manifold"] is False and demo["last_known_contents"] is None


@pytest.mark.parametrize("cloud, path, kept", [
    ("gcp", "/lambda/nfs/crops", 7 * GB),
    ("gcp", "/workspace/ephemeral", None),          # another disk
    ("lambda", "/lambda/nfs/crops", None)])         # a filesystem of that name
async def test_a_machine_that_has_it_is_asked_as_it_runs(
        harness, cloud, path, kept):   # noqa: F811
    harness.add_instance("i-1", idle_for=0)
    at(cloud, harness.db, "i-1", "crops")
    harness.db.create_volume(name="crops", zone="us-central1-a", size_gb=200)
    await looks(harness, Machine([{"path": path, "total_bytes": 200 * GB,
                                   "used_bytes": 7 * GB, "free_bytes": 183 * GB}]), 1)
    assert harness.db.get_volume("crops")["used_bytes"] == kept


async def test_and_once_more_after_its_files_were_saved(box):   # noqa: F811
    """What the last copy added would be missing otherwise."""
    name = VOLUME.rsplit("/", 1)[1]
    iid = await box.launch()
    db = box.orch.db
    db.create_volume(name=name, zone="us-central1-a", size_gb=200)
    box.put(f"{SCRATCH}/outputs/model.pt")
    box.tool("df", "echo Filesystem; echo /dev/sdb 1000 640 360 64% /there")
    await box.orch.sync_ephemeral(iid)
    at("gcp", db, iid, name)
    assert (await box.orch._measure_copies(iid))["size_bytes"] > 0
    assert db.get_volume(name)["used_bytes"] == 640 * 1024


def test_an_answer_without_it():
    both = "8\t/lambda/nfs/crops/ephemeral-backup\n/dev/sdb 100 24 70 1% /lambda/nfs/crops\n"
    assert (read_copies_size(both), read_use(both)) == (8192, 24 * 1024)
    for out in ("8\t/x\n", "", "8\t/x\ndf: no such file\n"):
        assert read_use(out) is None
