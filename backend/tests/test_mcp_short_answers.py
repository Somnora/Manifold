"""Phase 135: a connected agent reads less, and nothing it needs is cut off.

Every agent session starts by reading the bridge's tool definitions, and
pays for every answer again on each later turn. Before this phase the
definitions were 94,000 characters, a list of templates 139,000, and
following a 27-second harness session took 10 calls and 78,000 characters.
These tests hold the sizes down, and check that what was left out is
counted, can be read another way, and is never something an agent has to
know to act safely.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
from pathlib import Path

import httpx
import pytest

from app import agent_cli, mcp_server
from tests.harness_support import Reply, call, new_text
from tests.test_harness_routes import bridge  # noqa: F401 - a fixture
from tests.test_mcp import mcp_wired, wired_app  # noqa: F401 - fixtures
from tests.test_premerge_bridge import bridge as planner  # noqa: F401 - a fixture
from tests.test_premerge_bridge import connected_box

LONG_ANSWER = new_text(21_000, 0)

PLAYBOOK = (Path(__file__).resolve().parents[2] / "docs" / "manifold-skill.md").read_text()

# The lowest limit any client was found to cut a text at (Claude Code, until
# it raised its own to 4,096 characters).
CUT_AT = 2_048
# About what Codex was reported to show of one answer with some models,
# before it drops the middle.
SHOWN_IN_FULL = 12_000


async def answer_to(name: str, **arguments) -> str:
    """The text a client is sent, through the same path as a real call."""
    blocks = await mcp_server.mcp.call_tool(name, arguments)
    assert [block.type for block in blocks] == ["text"], name
    return blocks[0].text


@pytest.fixture
def backend_says(monkeypatch):
    """backend_says({path: answer}): a backend with only these answers."""
    def install(answers: dict) -> None:
        def handle(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                return httpx.Response(201, json={})         # the audit entry
            answer = answers[request.url.path]
            return (httpx.Response(200, text=answer) if isinstance(answer, str)
                    else httpx.Response(200, json=answer))
        monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
            transport=httpx.MockTransport(handle), base_url="http://manifold.test"))
    return install


@pytest.fixture
def only(monkeypatch):
    """only("everyday"): the bridge started with that MANIFOLD_MCP_TOOLS."""
    server = mcp_server.mcp
    instructions = server.instructions

    def choose(setting: str) -> None:
        monkeypatch.setattr(server, "shown", None)
        server.show_only(setting)
    yield choose
    server._mcp_server.instructions = instructions


# == the definitions, which every session reads ===============================================


async def test_no_text_is_long_enough_for_a_client_to_cut(only):
    """launch_gpu's description was 4,744 characters, and what a client cut
    off its end was that `purpose` is required and why."""
    for setting in ("", "everyday"):
        only(setting)
        assert len(mcp_server.mcp.instructions) <= CUT_AT
        for tool in await mcp_server.mcp.list_tools():
            assert len(tool.description) <= CUT_AT, tool.name


async def test_the_definitions_stay_small(only):
    """A new tool may use the room that is left. Past these numbers, shorten
    something: what only matters once a tool was called belongs in its
    answer, and what one parameter means belongs in its Field."""
    async def size() -> int:
        return sum(len(json.dumps({"name": t.name, "description": t.description,
                                   "inputSchema": t.inputSchema}))
                   for t in await mcp_server.mcp.list_tools())
    assert await size() <= 75_000
    only("everyday")
    assert await size() <= 32_000


def types_of(schema: dict) -> set[str]:
    return {option.get("type") for option in schema.get("anyOf", [schema])}


async def test_the_readme_counts_the_tools(only):
    """It said 46 when there were 85."""
    readme = (Path(__file__).resolve().parents[2] / "README.md").read_text()
    only("")
    tools = await mcp_server.mcp.list_tools()
    assert f"gets {len(tools)}\ntools that flow" in readme


async def test_a_shorter_definition_describes_the_same_call():
    for tool in await mcp_server.mcp.list_tools():
        full = mcp_server.mcp._tool_manager.get_tool(tool.name).parameters
        assert "title" not in tool.inputSchema, tool.name
        assert tool.inputSchema.get("required") == full.get("required"), tool.name
        assert set(tool.inputSchema["properties"]) == set(full["properties"]), tool.name
        for name, schema in tool.inputSchema["properties"].items():
            before = full["properties"][name]
            assert "title" not in schema, (tool.name, name)
            assert types_of(before) - types_of(schema) <= {"null"}, (tool.name, name)
            assert schema.get("description") == before.get("description")
            if before.get("default") not in (None, ""):
                assert schema["default"] == before["default"], (tool.name, name)


async def test_null_stays_where_it_means_something_and_is_accepted_everywhere(
        backend_says):
    tools = {tool.name: tool for tool in await mcp_server.mcp.list_tools()}
    # log_tail=null is "every line", and leaving it out is "the last 200".
    log_tail = tools["get_run_capsule"].inputSchema["properties"]["log_tail"]
    assert {"type": "null"} in log_tail["anyOf"] and log_tail["default"] == 200
    # A parameter that may be left out is shown as its plain type ...
    assert tools["harness_get_session"].inputSchema["properties"]["turns_after"] == {
        "type": "integer"}
    # ... and a client that sends null for it anyway is still understood.
    backend_says({"/harness/sessions/hs_1": {"id": "hs_1", "status": "idle", "turns": []}})
    assert json.loads(await answer_to("harness_get_session", session_id="hs_1",
                                      turns_after=None))["id"] == "hs_1"


def test_a_parameter_called_title_or_default_is_kept():
    schema = {"type": "object", "title": "saveArguments", "required": ["title"],
              "properties": {"title": {"type": "string", "title": "Title"},
                             "default": {"type": "string", "title": "Default",
                                         "default": ""}}}
    assert mcp_server._plain_schema(schema) == {
        "type": "object", "required": ["title"],
        "properties": {"title": {"type": "string"}, "default": {"type": "string"}}}


async def test_every_tool_that_a_text_names_exists():
    """launch_gpu sent agents to list_detached_commands and browse_files.
    Neither exists."""
    tools = await mcp_server.mcp.list_tools()
    names = {tool.name for tool in tools}
    parameters = {name for tool in tools for name in tool.inputSchema["properties"]}
    texts = [PLAYBOOK, mcp_server.mcp.instructions, *mcp_server.HARNESS_NEXT_STEP.values()]
    for tool in tools:
        texts.append(tool.description)
        texts += [schema.get("description", "")
                  for schema in tool.inputSchema["properties"].values()]
    # Words that begin like a tool's name (get_, list_, launch_ ...).
    verbs = {name.split("_")[0] for name in names}
    words = {word for text in texts
             for word in re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", text)
             if word.split("_")[0] in verbs}
    fields = {"agent_probe", "agent_ready", "create_unconfirmed", "detached_running",
              "harness_running", "launch_status", "run_name"}
    assert words - names - parameters - fields == set()


# == the answers ================================================================================


async def test_an_answer_is_one_line_of_json_and_is_sent_once(mcp_wired):  # noqa: F811
    text = await answer_to("list_instances")
    assert "\n" not in text and '": ' not in text
    assert json.loads(text) == await mcp_server.list_instances()
    # A tool with an output schema would send its answer a second time, as
    # structured content next to the text.
    assert [t.name for t in await mcp_server.mcp.list_tools() if t.outputSchema] == []
    # Text that is not JSON arrives as it is.
    assert await answer_to("get_skill", recipe="Fine-tune") == (
        await mcp_server.get_skill(recipe="Fine-tune"))


async def test_the_playbook_is_a_first_part_and_recipes_read_one_by_one(
        backend_says, only):
    backend_says({"/skill": PLAYBOOK})
    titles = re.findall(r"(?m)^### (.+)$", PLAYBOOK)
    assert len(titles) >= 10
    first = await mcp_server.get_skill()
    assert len(first.encode()) < SHOWN_IN_FULL
    for title in titles:
        assert f"- {title}\n" in first
        recipe = await mcp_server.get_skill(recipe=title)
        assert recipe.startswith(f"### {title}\n") and recipe.strip() in PLAYBOOK
        assert len(recipe) < SHOWN_IN_FULL
    # Nothing of the document is unreachable.
    start, recipes = mcp_server._playbook_parts(PLAYBOOK)
    assert len(start) + sum(map(len, recipes.values())) > len(PLAYBOOK) - 100
    # A word of its name is enough; a wrong one gets the names.
    assert "vllm-serve" in await mcp_server.get_skill(recipe="VLLM")
    assert "- Fine-tune / distill" in await mcp_server.get_skill(recipe="cooking")
    assert await mcp_server.get_skill(recipe="  ") == first


async def test_templates_are_listed_in_short_and_shown_whole_by_name(mcp_wired):  # noqa: F811
    text = await answer_to("list_templates")
    assert len(text) < SHOWN_IN_FULL
    listed = {t["name"]: t for t in json.loads(text)["templates"]}
    assert "model_id" in listed["vllm-serve"]["required"] + listed["vllm-serve"]["optional"]

    whole = (await mcp_server.list_templates(name="vllm-serve"))["template"]
    named = {p["name"]: p for p in whole["parameters"]}
    assert sorted(listed["vllm-serve"]["required"] + listed["vllm-serve"]["optional"]) == (
        sorted(named))
    assert all(named[n]["required"] for n in listed["vllm-serve"]["required"])
    assert whole["command"]
    unknown = await mcp_server.list_templates(name="vllm")
    assert "vllm-serve" in unknown["error"]


async def test_a_plan_names_every_machine_and_can_be_deployed_as_it_came(
        planner):  # noqa: F811
    box = await connected_box(planner)
    arguments = {"model_id": "Qwen/Qwen3-8B"}
    text = await answer_to("plan_model_deployment", **arguments)
    assert len(text) < SHOWN_IN_FULL
    plan = json.loads(text)
    backend = (await mcp_server._http().post("/models/plan", json=arguments)).json()
    assert [m["instance_type"] for m in plan["candidates"]] == (
        [m["instance_type"] for m in backend["candidates"]])
    # What the machines are compared by is all there.
    for shown, full in zip(plan["candidates"], backend["candidates"]):
        assert {k: full[k] for k in shown if k != "memory"} == (
            {k: v for k, v in shown.items() if k != "memory"})
        assert {"verdict", "context", "price_usd_per_hour", "capacity", "blocked",
                "notes"} <= set(shown)
        assert shown["memory"]["max_safe_context"] == full["memory"]["max_safe_context"]
    # And everything about the chosen one.
    for key in ("hardware", "memory", "parameters", "warnings"):
        assert plan[key] == backend[key]
    # The backend takes the plan back as the agent got it, and serves it.
    deployed = await mcp_server.deploy_model(purpose="a test", plan=plan)
    assert "error" not in deployed, deployed
    assert deployed["task"]["template"] == plan["template"]
    assert deployed["task"]["target_instance_id"] == box


async def test_launch_options_say_a_repeated_fact_once(backend_says):
    dated = "a list price as recorded 2026-08-14"
    target = {"provider": "gcp", "instance_type": "g2", "gpu": "L4", "region": "a",
              "price_usd_per_hour": 1.0, "price_basis": dated}
    live = {"provider": "lambda", "instance_type": "gpu_1x_a10", "gpu": "A10",
            "region": "us-east-1", "price_usd_per_hour": 1.29}
    big = {**live, "instance_type": "gpu_8x_h100", "blocked": "over the limit of $4.00"}
    backend_says({"/launch-options": {
        "targets": [target, {**target, "region": "b"}, live],
        "blocked_targets": [big, {**big, "region": "us-west-1"},
                            {**big, "instance_type": "gpu_8x_a100"}]}})
    got = await mcp_server.list_launch_options(provider="all")
    assert got["price_basis"] == {"gcp": dated}
    assert [t["region"] for t in got["targets"]] == ["a", "b", "us-east-1"]
    assert all("price_basis" not in t for t in got["targets"])
    assert [(b["instance_type"], b["regions"], b["blocked"])
            for b in got["blocked_targets"]] == [
        ("gpu_8x_h100", ["us-east-1", "us-west-1"], "over the limit of $4.00"),
        ("gpu_8x_a100", ["us-east-1"], "over the limit of $4.00")]


async def test_job_logs_come_without_what_is_said_already(backend_says):
    bar = "".join(f"\r{step:3}% of the epoch" for step in range(101))
    lines = [{"task_id": "t-1", "seq": n, "at": "2026-12-23T00:00:00+00:00", "line": text}
             for n, text in enumerate(["start", bar, "saved the model"])]
    backend_says({"/tasks/t-1/logs": {"task_id": "t-1", "lines": lines}})
    got = await mcp_server.get_job_logs("t-1")
    assert got["task_id"] == "t-1"
    assert [line["seq"] for line in got["lines"]] == [0, 1, 2]
    assert [set(line) for line in got["lines"]] == [{"seq", "at", "line"}] * 3
    assert got["lines"][2]["line"] == "saved the model"
    # The first and the last state of a progress bar say how it went.
    shown = got["lines"][1]["line"]
    assert len(shown) < 1_100 and "  0% of" in shown and "100% of" in shown
    assert f"[... {len(bar) - 1_000:,} characters left out ...]" in shown


async def test_a_run_capsules_log_is_cut_the_same_way_unless_all_is_asked_for(
        backend_says):
    def record():
        return {"capsule": {"id": "rc-1", "result": {"logs": ["a" * 5_000, "done"]}}}
    backend_says({"/run-capsules/rc-1": record()})
    logs = (await mcp_server.get_run_capsule("rc-1"))["capsule"]["result"]["logs"]
    assert len(logs[0]) < 1_100 and "4,000 characters left out" in logs[0]
    assert logs[1] == "done"
    assert await mcp_server.get_run_capsule("rc-1", log_tail=None) == record()
    # A run that has not ended has no result yet.
    backend_says({"/run-capsules/rc-1": {"capsule": {"id": "rc-1", "result": None}}})
    assert (await mcp_server.get_run_capsule("rc-1"))["capsule"]["result"] is None


async def test_a_followed_job_ends_with_its_newest_hundred_lines(backend_says):
    lines = [{"task_id": "t-1", "seq": n, "at": "", "line": f"step {n}"}
             for n in range(4_900, 5_000)]
    backend_says({"/tasks/t-1/logs": {"task_id": "t-1", "settled": True,
                                      "status": "succeeded", "lines": lines}})
    got = await mcp_server.stream_job_logs("t-1")
    assert [line["line"] for line in got["lines"]] == [
        f"step {n}" for n in range(4_900, 5_000)]
    assert (got["count"], got["lines_left_out"], got["next_after"]) == (100, 4_900, 4_999)


async def test_a_long_folder_is_listed_in_part_and_counted(backend_says):
    at = "2027-01-01T00:00:00+00:00"
    files = [{"key": f"set/{n}.png", "size_bytes": n, "last_modified": at} for n in range(3_000)]
    folders = [{"name": "more", "files": 9, "size_bytes": 90, "last_modified": at}]

    def storage(files, **more):
        backend_says({"/instances": {"instances": []}, "/storage/folder": {
            "filesystem": "data", "folder": "set/", "folders": folders, "files": files, **more}})

    storage(files)
    got = await mcp_server.list_persistent_files("set", filesystem="data")
    assert got["entries"][:2] == [
        {"name": "more", "is_dir": True, "files": 9, "size_bytes": 90, "modified": at},
        {"name": "0.png", "is_dir": False, "size_bytes": 0, "modified": at}]
    assert (len(got["entries"]), got["left_out"]) == (200, 2_801)
    storage(files, only_first=5_000)
    assert (await mcp_server.list_persistent_files("set", filesystem="data"))["left_out"] == "more than 2801"
    storage(files[:199])
    got = await mcp_server.list_persistent_files("set", filesystem="data")
    assert len(got["entries"]) == 200 and "left_out" not in got


async def test_filesystems_that_cannot_be_read_are_not_none(monkeypatch):
    """Phase 255: it said "available: (none)" when the cloud had not answered."""
    said = {"/instances": httpx.Response(200, json={"instances": []}),
            "/filesystems": httpx.Response(503, json={
                "detail": "Lambda API: no answer", "code": "manifold/unreachable"})}
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda q: said.get(q.url.path, httpx.Response(201, json={}))),
        base_url="http://manifold.test"))
    got = await mcp_server.list_persistent_files()
    assert "no answer" in got["error"] and "(none)" not in got["error"]
    said["/filesystems"] = httpx.Response(200, json={"filesystems": []})
    assert "(none)" in (await mcp_server.list_persistent_files())["error"]


async def test_a_blocked_termination_names_fifty_files_and_counts_the_rest(
        monkeypatch):
    files = [{"path": f"/workspace/ephemeral/{i}.pt", "size_bytes": i} for i in range(4_000)]
    blocked = httpx.Response(409, json={
        "detail": "4000 files could not be saved", "blocked": True,
        "unpersisted_files": files})
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda r: blocked if r.method == "DELETE" else httpx.Response(201, json={})),
        base_url="http://manifold.test"))
    got = await mcp_server.terminate_instance("i-1")
    assert got["blocked"] is True and got["error"] == "4000 files could not be saved"
    assert got["unpersisted_files"] == files[:50]
    assert got["unpersisted_files_left_out"] == 3_950


async def test_detached_commands_are_listed_without_what_they_run(backend_says):
    """A launch's setup script is where an `export TOKEN=...` line is. And
    without a list, an agent has no handle to read it by."""
    row = {"handle": "det_1", "note": "bootstrap:la_1", "exit_code": 0,
           "started_at": "2026-12-22T10:00:00+00:00", "exited_at": None}
    backend_says({
        "/instances/i-1/detached": {"detached": [{**row, "command": "export HF_TOKEN=x"}]},
        "/instances/i-1/detached/det_1": {
            "handle": "det_1", "state": "running", "command": "export HF_TOKEN=x"}})
    assert await mcp_server.detached_status("i-1") == {"detached": [row]}
    assert await mcp_server.detached_status("i-1", "det_1") == {
        "handle": "det_1", "state": "running"}


# == a harness session ===========================================================================


def looks(number: int) -> list[Reply]:
    """That many steps, each with long thinking and one tool call."""
    return [Reply(content=f"Looking, {i}.", reasoning=f"thought {i} " * 400,
                  tool_calls=[call("manifold_ops", {"op": "list_instances"})])
            for i in range(number)]


async def follow(session_id: str, **arguments) -> list[dict]:
    """Every reply of harness_wait_events until it says `done`."""
    replies = [{"next_after": 0}]
    for _ in range(100):
        replies.append(json.loads(await answer_to(
            "harness_wait_events", session_id=session_id,
            after=replies[-1]["next_after"], wait_seconds=20, **arguments)))
        if replies[-1]["done"]:
            return replies[1:]
    raise AssertionError("never done")


async def test_following_a_run_takes_one_call_and_no_streamed_text(bridge):  # noqa: F811
    bridge.push(*looks(2), Reply(content="There are none."))
    started = await mcp_server.harness_start_session(model="m", message="any GPUs?")
    assert "system_prompt" not in started and started["turns"] == []

    (reply,) = await follow(started["id"])
    kinds = [event["kind"] for event in reply["events"]]
    assert kinds.count("assistant_turn") == 3
    assert not any(kind.endswith("_delta") for kind in kinds)
    assert reply["events"][-2]["data"]["content"] == "There are none."
    assert reply["status"] == "completed" and "assistant_turn" in reply["next_step"]


async def test_live_shows_text_while_it_is_written(bridge):  # noqa: F811
    bridge.push(Reply(content="word " * 50, hang_after_content=True))
    started = await mcp_server.harness_start_session(model="m", message="write")
    seen: list[str] = []
    after = 0
    for _ in range(50):
        got = await mcp_server.harness_wait_events(
            started["id"], after=after, wait_seconds=5, live=True)
        after = got["next_after"]
        seen += [e["data"]["text"] for e in got["events"] if e["kind"] == "text_delta"]
        if seen:
            break
    # Nothing has ended, and the text can already be read.
    assert "".join(seen).startswith("word") and got["done"] is False
    await mcp_server.harness_interrupt(started["id"])


async def test_a_long_session_is_read_in_pages_that_miss_nothing(bridge):  # noqa: F811
    bridge.push(*looks(12), Reply(content=LONG_ANSWER))
    started = await mcp_server.harness_start_session(model="m", message="go")
    await follow(started["id"])

    replies = await follow(started["id"])          # again, from the beginning
    assert len(replies) > 1
    assert [reply["done"] for reply in replies] == [False] * (len(replies) - 1) + [True]
    assert all(reply["more"] for reply in replies[:-1])
    events = [event for reply in replies for event in reply["events"]]
    raw = (await mcp_server._http().get(
        f"/harness/sessions/{started['id']}/events",
        params={"stream": "false", "live": "false"})).json()["events"]
    assert [e["id"] for e in events] == [e["id"] for e in raw]
    # Only the reply that is itself longer than a page is longer than one.
    for reply in replies:
        whole = [e for e in reply["events"] if len(json.dumps(e)) > 10_000]
        assert len(json.dumps(reply["events"])) < 11_000 or len(whole) == 1

    # The answer is whole; the thinking is cut, and says by how much.
    turns = [event["data"] for event in events if event["kind"] == "assistant_turn"]
    assert turns[-1]["content"] == LONG_ANSWER
    thinking = turns[0]["reasoning_content"]
    assert len(thinking) < 1_100 and "characters left out ...]" in thinking


async def test_a_session_shows_its_newest_turns_and_any_other_on_request(bridge):  # noqa: F811
    bridge.push(*looks(6), Reply(content=LONG_ANSWER))
    started = await mcp_server.harness_start_session(model="m", message="go")
    await follow(started["id"])
    sid = started["id"]
    raw = (await mcp_server._http().get(f"/harness/sessions/{sid}")).json()
    steps = [turn["step_index"] for turn in raw["turns"]]
    assert len(steps) == 14                         # the message, 6 x (reply, result), answer

    newest = await mcp_server.harness_get_session(sid)
    assert [t["step_index"] for t in newest["turns"]] == steps[-4:]
    assert newest["turns_left_out"] == 10
    assert newest["turns"][-1]["content"] == LONG_ANSWER
    assert "system_prompt" not in newest

    # Read from the beginning, a few at a time: each turn once, in order.
    seen, after = [], -1
    while True:
        page = await mcp_server.harness_get_session(sid, turns_after=after, max_turns=5)
        seen += [t["step_index"] for t in page["turns"]]
        after = seen[-1]
        if page["turns_left_out"] == 0:
            break
    assert seen == steps

    # One alone is whole, the thinking included.
    one = await mcp_server.harness_get_session(sid, turns_after=steps[0], max_turns=1)
    assert one["turns"] == [raw["turns"][1]]
    assert len(one["turns"][0]["reasoning_content"]) > 3_000
    assert (await mcp_server.harness_get_session(sid, max_turns=0))["turns"] == []


async def test_a_sealed_session_can_be_read_over_the_bridge(bridge):  # noqa: F811
    bridge.push(*looks(4), Reply(content="All done."))
    started = await mcp_server.harness_start_session(model="m", message="go")
    await follow(started["id"])
    sealed = (await mcp_server.seal_agent_capsule(started["id"]))["capsule"]
    assert "trajectory" not in sealed and sealed["trajectory_turns"] == 10
    listed = (await mcp_server.list_agent_capsules())["capsules"]
    assert sealed["id"] in [capsule["id"] for capsule in listed]
    assert all("trajectory" not in capsule for capsule in listed)

    capsule = (await mcp_server.get_run_capsule(sealed["id"]))["capsule"]
    assert capsule["integrity_ok"] is True
    assert len(capsule["trajectory"]) == 4 and capsule["turns_left_out"] == 6
    assert capsule["trajectory"][-1]["content"] == "All done."
    exported = await mcp_server.export_run_capsule(sealed["id"])
    assert len(json.loads(exported["content"])["trajectory"]) == 10


async def test_reading_the_capsules_does_not_stop_the_app(bridge, monkeypatch):  # noqa: F811
    """Each is read and hashed whole. That was done between two requests, so
    with a hundred of them everything else stood still for half a second."""
    from app import agent_capsules
    bridge.push(Reply(content="Done."))
    started = await mcp_server.harness_start_session(model="m", message="go")
    await follow(started["id"])
    checking, app_is_alive, checked = threading.Event(), threading.Event(), []
    real = agent_capsules.attach_integrity

    def slow(capsule):
        checking.set()
        checked.append(app_is_alive.wait(10))
        return real(capsule)
    monkeypatch.setattr(agent_capsules, "attach_integrity", slow)
    listing = asyncio.create_task(mcp_server.list_agent_capsules())
    while not checking.is_set():
        await asyncio.sleep(0.01)
    app_is_alive.set()
    [capsule] = (await listing)["capsules"]
    assert checked == [True] and capsule["integrity_ok"] is True


async def test_a_refused_argument_is_a_sentence(mcp_wired):  # noqa: F811
    """It was FastAPI's list, with braces, types and the input repeated."""
    refused = await mcp_server.launch_gpu(
        instance_type="gpu_1x_a10", region="us-east-1", filesystem="", purpose="t",
        max_lifetime_seconds="two hours")
    assert refused["error"] == ("max_lifetime_seconds: Input should be a valid number, "
                                "unable to parse string as a number")


@pytest.mark.parametrize("refusal", [mcp_server._refusal, agent_cli._refusal])
def test_every_refused_argument_is_named(refusal):
    assert refusal([{"loc": ["body", "tasks", 0, "goal"], "msg": "Field required", "input": {}},
                    {"loc": ["query", "limit"], "msg": "too big"},
                    {"loc": ["body"], "msg": "JSON decode error"}]) == (
        "tasks.0.goal: Field required; limit: too big; JSON decode error")
    for said in ("no such instance", None, [], {"a": 1}, ["x"], [{"file": "a"}]):
        assert refusal(said) == said


def test_the_terminal_says_which_argument_was_refused():
    answer = httpx.Response(422, json={"detail": [
        {"type": "missing", "loc": ["body", "model"], "msg": "Field required", "input": {}}]})
    assert agent_cli._extract_error(answer) == "model: Field required"


def test_every_way_a_session_stops_comes_with_what_to_do():
    """The advice used to be in harness_wait_events's description, read by
    every agent at every start. A reason the runtime adds without words here
    would leave an agent with an identifier."""
    from app.db import HARNESS_SESSION_STATUSES
    source = (Path(mcp_server.__file__).parent / "harness" / "runtime.py").read_text()
    reasons = set(re.findall(r'_pause\([^)]*?"([a-z_]+)"', source))
    assert {"repeated_failure", "step_limit_reached", "context_exhausted"} <= reasons
    for reason in reasons | {"access_revoked", "interrupted_by_restart"}:
        answer = mcp_server._with_next_step({"status": "paused", "status_reason": reason})
        assert answer["next_step"] == mcp_server.HARNESS_NEXT_STEP[reason], reason
    for status in set(HARNESS_SESSION_STATUSES) - {"running", "paused"}:
        assert mcp_server.HARNESS_NEXT_STEP[status], status
    # Running, nothing is to be done; and a refusal is not a session.
    assert "next_step" not in mcp_server._with_next_step(
        {"status": "running", "status_reason": None})
    assert mcp_server._with_next_step({"error": "no"}) == {"error": "no"}
    # A cancelled session keeps the reason it was interrupted for, and must
    # not be told that it can be resumed.
    assert "good" in mcp_server._with_next_step(
        {"status": "cancelled", "status_reason": "interrupted_by_user"})["next_step"]


# == showing only some of the tools ==============================================================


async def test_every_tool_is_in_one_group_and_every_group_names_real_tools():
    names = {tool.name for tool in await mcp_server.mcp.list_tools()}
    grouped = [name for group, tools in mcp_server.TOOL_GROUPS.items()
               if group != "everyday" for name in tools]
    assert sorted(grouped) == sorted(names)
    assert set(mcp_server.TOOL_GROUPS["everyday"]) <= names
    assert not names & set(mcp_server.TOOL_GROUPS)      # a name means one thing


async def test_the_setup_guide_lists_the_groups_as_they_are():
    guide = (Path(__file__).resolve().parents[2] / "docs" / "mcp-setup.md").read_text()
    assert f"All {len(await mcp_server.mcp.list_tools())} are about" in guide
    for group, tools in mcp_server.TOOL_GROUPS.items():
        assert f"| `{group}` | {len(tools)} |" in guide, group


async def test_the_setup_guide_names_every_tool_and_its_arguments():
    """It left out 32 of the 85, deploy_model among them, and called an argument
    `id` that is `instance_id`: a call with it is refused (Phase 241)."""
    guide = (Path(__file__).resolve().parents[2] / "docs" / "mcp-setup.md").read_text(
        encoding="utf-8")
    table = guide.split("## The tools")[1].split("### How long one call waits")[0]
    tools = {tool.name: tool.inputSchema for tool in await mcp_server.mcp.list_tools()}
    said = dict(re.findall(r"`(\w+)\(([^`]*)\)`", table))
    assert {name for name in tools if not name.startswith("harness_")} <= set(said)
    assert set(said) <= set(tools)
    for name, arguments in said.items():
        named = {part.strip().split("=")[0].rstrip("?")
                 for part in arguments.split(",") if part.strip()}
        assert named - {"..."} <= set(tools[name]["properties"]), name
        if "..." not in named:
            assert set(tools[name].get("required", [])) <= named, name


def test_everyday_has_what_the_first_part_of_the_playbook_uses():
    first, _ = mcp_server._playbook_parts(PLAYBOOK)
    every = {name for tools in mcp_server.TOOL_GROUPS.values() for name in tools}
    used = set(re.findall(r"\b[a-z]+(?:_[a-z0-9]+)+\b", first)) & every
    assert len(used) > 15
    assert used - set(mcp_server.TOOL_GROUPS["everyday"]) == set()


async def test_a_selection_shows_those_tools_and_says_what_is_missing(only, backend_says):
    backend_says({"/skill": PLAYBOOK, "/clusters": {"clusters": []}})
    only("jobs, list_clusters")
    names = {tool.name for tool in await mcp_server.mcp.list_tools()}
    assert names == {*mcp_server.TOOL_GROUPS["jobs"], "list_clusters", "get_skill"}
    assert f"shows {len(names)} of Manifold's" in mcp_server.mcp.instructions

    text = await mcp_server.get_skill()
    assert text.startswith("NOT EVERY TOOL IS SHOWN")
    told = text.split("\n")[0]
    assert "launch_gpu" in told and "harness_start_session" in told
    assert "run_job" not in told and "list_clusters" not in told
    # Called anyway, a hidden tool does nothing and says why.
    with pytest.raises(ValueError, match="the user has not turned this tool on"):
        await mcp_server.mcp.call_tool("terminate_instance", {"instance_id": "i-1"})
    assert json.loads(await answer_to("list_clusters")) == {"clusters": []}


def test_a_setting_that_names_nothing_ends_the_start(monkeypatch):
    """Showing other tools than the ones asked for would hide the mistake."""
    monkeypatch.setenv("MANIFOLD_MCP_TOOLS", "everyday,harnes")
    monkeypatch.setattr(mcp_server.mcp, "run", lambda: pytest.fail("it started"))
    with pytest.raises(SystemExit) as ended:
        mcp_server.main()
    assert "no group or tool called harnes." in str(ended.value)
    assert "harness" in str(ended.value)                # the names that exist
    assert mcp_server.mcp.shown is None


async def test_a_real_start_shows_only_what_was_chosen():
    """The process a client starts, spoken to over its pipes."""
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    from app.doctor import bridge_spawn
    (command, *arguments), folder = bridge_spawn()
    server = StdioServerParameters(
        command=command, args=arguments, cwd=folder,
        env={"MANIFOLD_MCP_TOOLS": "everyday", "MANIFOLD_API_URL": "http://127.0.0.1:9"})
    async with asyncio.timeout(60), stdio_client(server) as pipes:
        async with ClientSession(*pipes) as session:
            hello = await session.initialize()
            assert "get_skill names the others" in hello.instructions
            shown = {tool.name for tool in (await session.list_tools()).tools}
            assert shown == set(mcp_server.TOOL_GROUPS["everyday"])
            hidden = await session.call_tool("launch_cluster", {})
            assert hidden.isError
            assert "the user has not turned this tool on" in hidden.content[0].text
