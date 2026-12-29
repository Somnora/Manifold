"""The audit log names who launched and who ended a machine (Phase 439).

The README says that every launch lands there. What a person did in the
dashboard did not: only the calls of agents and what Manifold did by itself."""
from tests.conftest import set_data_safety
from tests.test_safety_hook import launch_and_wait, wait_connected


def rows(client, *actions):
    return [(r["actor"], r["action"], r["detail"])
            for r in reversed(client.get("/audit").json()["entries"]) if r["action"] in actions]


def test_a_launch_and_its_end_are_in_the_audit_log(client):
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    [(actor, _, detail)] = rows(client, "launch_requested")
    assert actor == "api" and "gpu_1x_a10 in us-east-1 on lambda at $" in detail
    assert client.delete(f"/instances/{iid}", params={"force": "true"}).status_code == 200
    assert rows(client, "instance_terminated") == [
        ("api", "instance_terminated", f"{iid}; with force=true, nothing was saved")]


def test_a_refused_termination_ended_nothing(client):
    set_data_safety(client, to_filesystem=False, to_local=False)
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    assert client.delete(f"/instances/{iid}").status_code == 409
    assert rows(client, "instance_terminated") == []
    for _ in range(2):      # asked for twice, ended once
        client.delete(f"/instances/{iid}", params={"force": "true"})
    assert len(rows(client, "instance_terminated")) == 1


def test_what_manifold_ends_by_itself_says_why(client):
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    client.portal.call(lambda: client.app.state.orchestrator.terminate(iid, reason="idle for 30 min"))
    [(actor, _, detail)] = rows(client, "instance_terminated")
    assert actor == "backend" and detail.startswith(f"{iid}; idle for 30 min; synced")


def test_a_cancelled_watch_is_there_too(client):
    watch = client.post("/watches", json={"instance_type": "gpu_8x_h100_sxm5",
                                          "region": "us-east-1"}).json()["watch"]
    client.delete(f"/watches/{watch['id']}")
    assert rows(client, "watch_cancelled") == [("api", "watch_cancelled", watch["id"])]
