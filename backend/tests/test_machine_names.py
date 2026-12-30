"""The bell names a machine as a person does (Phase 487). It said "Instance
0920582cabcd left running to protect data", also of one that the user had named."""

import pytest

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
    assert db.machine_name(machine) == "gpu_1x_a10"
    client.post(f"/instances/{machine}/name", json={"name": "trainer"})
    another(db)
    assert db.machine_name(machine) == "trainer"


def test_two_of_one_type_are_told_apart(client, machine):
    db = client.app.state.orchestrator.db
    another(db, status="terminated")
    another(db, kind="gpu_8x_h100")
    assert db.machine_name(machine) == "gpu_1x_a10"
    another(db)
    assert db.machine_name(machine) == f"gpu_1x_a10 (...{machine[-6:]})"


def test_one_that_was_started_elsewhere_has_only_its_id(client):
    db = client.app.state.orchestrator.db
    assert db.machine_name("0920582cabcdef0123") == "instance 0920582cabcd"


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
