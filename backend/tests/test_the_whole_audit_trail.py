"""The Activity page showed the newest 200 entries of the audit log and did not
say so. One evening of an agent's work is several hundred (Phase 475)."""


def fill(client):
    """Six rows on top of what the start of the app wrote, the oldest first."""
    db = client.app.state.orchestrator.db
    for actor, action in (("mcp", "launch_gpu"), ("owner", "launch_requested"),
                          ("backend", "task_dispatch"), ("backend", "idle_termination"),
                          ("harness", "harness_access_refused"), ("api", "file_upload")):
        db.record_audit(actor, action, "x")


def ask(client, **params):
    answer = client.get("/audit", params=params)
    assert answer.status_code == 200, answer.text
    return [e["action"] for e in answer.json()["entries"]], answer.json()["older"]


def test_a_list_that_goes_on_says_so(client):
    fill(client)
    assert ask(client, limit=2) == (["file_upload", "harness_access_refused"], True)
    everything = len(client.get("/audit", params={"limit": 1000}).json()["entries"])
    assert ask(client, limit=everything)[1] is False
    assert ask(client, limit=everything - 1)[1] is True


def test_what_agents_did_is_asked_of_the_whole_log(client):
    fill(client)
    assert ask(client, kind="agent", limit=2) == (["harness_access_refused", "task_dispatch"], True)
    assert ask(client, kind="agent", limit=3) == (
        ["harness_access_refused", "task_dispatch", "launch_gpu"], False)


def test_what_manifold_did_by_itself_leaves_out_an_agents_job(client):
    fill(client)
    actions, _older = ask(client, kind="system")
    assert actions[0] == "idle_termination" and "task_dispatch" not in actions
    assert not {"launch_gpu", "launch_requested", "file_upload"} & set(actions)


def test_older_goes_by_what_was_asked_for(client):
    fill(client)
    assert ask(client, actor="mcp", limit=1) == (["launch_gpu"], False)
    assert ask(client, actor="nobody") == ([], False)
    assert ask(client, limit=0) == ([], True)
    assert client.get("/audit", params={"kind": "people"}).status_code == 422
