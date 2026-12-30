"""The bell names a machine as a person does (Phase 487). It said "Instance
0920582cabcd left running to protect data", also of one that the user had named."""

import pytest

from tests.conftest import wait_for_launch_status
from tests.test_clusters_multinode import A10, make_orch, stop_launch_tasks
from tests.test_reconcile import launch_connected


@pytest.fixture
def machine(client):
    return launch_connected(client)[1]


def another(db, status="active", kind="gpu_1x_a10"):
    launch = db.create_launch(requested_type=kind, region="us-west-1", filesystem="",
                              connection_mode="direct-ssh", hourly_rate_cents=129)
    db.update_launch(launch, status=status, launched_type=kind,
                     lambda_instance_id=f"other-{status}-{kind}")


def test_a_name_that_the_user_gave_counts_first(client, machine):
    db = client.app.state.orchestrator.db
    assert db.machine_name(machine) == "a10-1"
    client.post(f"/instances/{machine}/name", json={"name": "trainer"})
    another(db)
    assert db.machine_name(machine) == "trainer"


@pytest.mark.parametrize("given, called", [("nightly", "nightly"), (" ", "a10-1")])
def test_a_name_from_the_launch_counts_too(client, given, called):
    """31 of 70 launches had one, and the bell said the type (Phase 489)."""
    db = client.app.state.orchestrator.db
    launch = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data",
        "name": given}).json()["launch"]
    machine = wait_for_launch_status(client, launch["id"], ("active",))["lambda_instance_id"]
    listed = next(l for l in client.get("/launches").json()["launches"] if l["id"] == launch["id"])
    assert db.machine_name(machine) == called
    assert listed.get("name", "nobody gave one") == (given.strip() or "nobody gave one")
    client.post(f"/instances/{machine}/name", json={"name": "trainer"})
    assert db.machine_name(machine) == "trainer"


async def test_the_machines_of_a_cluster_say_which(tmp_path):
    orch, db, _ = make_orch(tmp_path)
    await orch.launch_cluster(**A10, node_count=2, name="nightly")
    await stop_launch_tasks(orch)
    assert sorted(launch["name"] for launch in db.list_launches()) == [
        "nightly (1 of 2)", "nightly (2 of 2)"]


def test_two_of_one_type_are_told_apart(client, machine):
    """Those that ran before every machine got a name (Phase 539)."""
    db = client.app.state.orchestrator.db
    db.set_instance_name(machine, "")
    another(db, status="terminated")
    another(db, kind="gpu_8x_h100")
    assert db.machine_name(machine) == "gpu_1x_a10"
    another(db)
    assert db.machine_name(machine) == f"gpu_1x_a10 (...{machine[-6:]})"


def test_one_that_was_started_elsewhere_has_only_its_id(client):
    db = client.app.state.orchestrator.db
    assert db.machine_name("0920582cabcdef0123") == "machine 0920582cabcd"


@pytest.mark.parametrize("ring", ["warning", "unreachable", "script"])
def test_the_bell_uses_it(client, machine, os_pings, ring):
    from app import bootstrap
    client.post(f"/instances/{machine}/name", json={"name": "trainer"})
    dispatcher = client.app.state.dispatcher
    db = dispatcher.db
    launch = db.find_launch_by_instance(machine)
    if ring == "warning":
        dispatcher._launch_age_seconds = lambda launch: 7200 - 300
        db.update_launch(launch["id"], max_lifetime_seconds=7200)
        dispatcher._maybe_warn_ceiling(machine, db.find_launch_by_instance(machine))
        title, body = os_pings[-1]
        assert title == "trainer reaches its time limit in 5 min"
        assert "1.9 of 2.0 hours, counted from its launch" in body
        assert body.endswith("raise the limit on its card.")
    elif ring == "unreachable":
        dispatcher._note_ceiling_unreachable(machine)
        assert os_pings[-1][0] == "trainer is past its time limit and unreachable"
    else:
        bootstrap.announce_exit(dispatcher.notifier, machine=db.machine_name(machine),
                                handle="det_1", note=bootstrap.NOTE_PREFIX, exit_code=2)
        assert os_pings[-1][0] == "The setup script failed on trainer (exit 2)"
