"""Phase 419: `/undo` twice brought the undone change back: each rollback saves the
state it leaves as the newest checkpoint, and `/undo` went to the newest one."""
import asyncio

import httpx
from fastapi.testclient import TestClient

from app.agent_cli import (AgentCLI, describe_checkpoint, describe_rollback,
                           describe_swarm)
from app.harness.checkpoints import one_step_back
from tests.harness_support import (Reply, ScriptedModel, build_harness_app, call,
                                   make_git_repo, isolate_home)
from tests.test_local_engines import OWNER, _wait_settled


def row(id, kind="auto", to=None):
    return {"id": id, "kind": kind, "rolled_back_to": to}


def undone(id, to):
    return row(id, "pre_rollback", to)


def back(*rows):
    found = one_step_back(list(rows))
    return found and found["id"]


def test_each_step_goes_one_further_back():
    one, two, three = row("1"), row("2"), row("3")
    assert back() is None
    assert back(one, two, three) == "3"
    assert back(one, two, three, undone("a", "3")) == "2"
    assert back(one, two, three, undone("a", "3"), undone("b", "2")) == "1"
    assert back(one, two, undone("a", "2"), undone("b", "1")) is None
    # After new work, that comes first, and then what came before the undone part.
    assert back(one, two, three, undone("a", "2"), row("4")) == "4"
    assert back(one, two, three, undone("a", "2"), row("4"), undone("b", "4")) == "1"


def test_what_a_rollback_saved_and_a_half_done_one():
    one, two = row("1"), row("2")
    # Somebody took the undo back by name: the change is there again, to be undone.
    assert back(one, two, undone("a", "2"), undone("b", "a")) == "2"
    assert back(one, two, undone("a", "2"), undone("b", "a"), undone("c", "2")) == "1"
    # One that got part of the way names no target: the next goes there again.
    assert back(one, two, undone("a", None)) == "2"
    assert back(one, row("m", "pre_integrate")) == "m"


def test_undo_in_the_terminal_and_through_the_route(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    repo = tmp_path / "work" / "repo"
    file = make_git_repo(repo, {"note.txt": "zero\n"}) / "note.txt"

    def write(text):
        return Reply(tool_calls=[call("write_file", {"path": "note.txt", "content": text})])

    model = ScriptedModel([write("one\n"), Reply(content="ok"), write("two\n"),
                           Reply(content="ok"), write("three\n"), Reply(content="ok")])
    app = build_harness_app(tmp_path, model, api_token=OWNER)
    headers = {"Authorization": f"Bearer {OWNER}"}
    said: list[str] = []
    with TestClient(app, headers=headers) as client:
        def say(text):
            client.post(f"/harness/sessions/{sid}/messages", json={"content": text})
            assert _wait_settled(client, sid)["status"] == "completed"

        def undo(arg=""):
            said.clear()

            async def go():
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                             base_url="http://test", headers=headers) as http:
                    cli = AgentCLI(api_url="http://test", client=http,
                                   output_fn=said.append, use_color=False)
                    cli.session_id = sid
                    try:
                        await cli.handle_slash_command(f"/undo {arg}")
                    except Exception as exc:
                        said.append(str(exc))
            asyncio.run(go())
            return file.read_text(), "".join(said)

        created = client.post("/harness/sessions", json={
            "model": "scripted", "workspace_kind": "local", "workspace_root": str(repo)})
        assert created.status_code == 201, created.text
        sid = created.json()["id"]
        say("write one")
        say("write two")
        text, words = undo()
        assert text == "one\n" and "Put back: note.txt" in words and "{" not in words
        assert undo()[0] == "zero\n"
        text, words = undo()
        assert text == "zero\n" and "nothing left to undo" in words
        say("write three")
        assert file.read_text() == "three\n" and undo()[0] == "zero\n"
        # The way back is named, and works.
        way_back = said[-1].split("/undo ")[1].split()[0]
        assert undo(way_back)[0] == "three\n" and undo()[0] == "zero\n"
        # A fork has the same history under its own names.
        last = client.get(f"/harness/sessions/{sid}").json()["turns"][-1]["step_index"]
        fork = client.post(f"/harness/sessions/{sid}/fork", json={"from_step": last})
        assert fork.status_code == 201, fork.text
        rows = client.get(f"/harness/sessions/{fork.json()['session']['id']}").json()["checkpoints"]
        assert {r["rolled_back_to"] for r in rows if r["rolled_back_to"]} <= {
            r["id"] for r in rows}
        assert one_step_back(rows) is None


def test_the_words():
    assert describe_checkpoint({"kind": "auto", "step_index": 4, "files_changed": [
        {"path": f"{n}.py", "status": "M"} for n in range(8)]}) == (
        "before step 4, changed by then: 0.py, 1.py, 2.py, 3.py, 4.py, 5.py and 2 more")
    assert describe_checkpoint({"kind": "auto", "step_index": 4}) == "before step 4"
    failed = describe_rollback({
        "performed": True, "ok": False, "incomplete": True, "checkpoint_id": "c",
        "restored_files": ["a"], "uncertain_files": ["b"], "safety_checkpoint_id": "s",
        "errors": [{"path": None, "error": "the connection broke"},
                   {"path": "x", "error": "no space"}]})
    assert failed[0] == "Only a part went back to checkpoint c."
    assert "  Not known whether changed: b" in failed and "  Failed: x: no space" in failed
    assert "  Failed: the connection broke" in failed
    refused = describe_rollback({
        "performed": False, "ok": False, "incomplete": True, "checkpoint_id": "c",
        "errors": [{"path": None, "error": "the connection broke"}]})
    assert refused[0].startswith("No file was changed"), "nothing went back, not a part"
    assert "Nothing to put back" in describe_rollback(
        {"performed": False, "ok": True, "checkpoint_id": "c"})[0]


def test_the_helpers_are_listed_in_words():
    """`/swarm` printed 40 lines of JSON for a session without any helper."""
    own = {"session_id": "hs_a", "role": "coordinator", "model_ref": "m", "status": "idle",
           "tokens_used": 12, "last_error": "long ago", "children": []}
    assert describe_swarm({"tree": own, "total_subagents": 0}) == [
        "- hs_a  coordinator, m: idle; 12 tokens", "No helpers. /swarm <goal> starts one."]
    helper = {"session_id": "hs_b", "role": "coder", "model_ref": "n", "status": "failed",
              "last_error": "no model", "title": "Fix the parser", "children": []}
    assert describe_swarm({"tree": {**own, "children": [helper]}, "total_subagents": 1})[1:] == [
        "  - hs_b  coder, n: failed; no model", "      Fix the parser"]
