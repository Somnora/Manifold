"""What a run did, beside what the model says it did (Phase 185).

On 2026-12-24 a session with a 1.5B model ended "completed" with an answer that
told of a changed file and a passed test. Both of its edits had failed and no
command had run.
"""

import json

import pytest

from app.harness.run_record import FILES_LISTED, latest_run, what_it_did
from tests.harness_support import Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_r10_core import (  # noqa: F401 - fixtures and helpers
    ADMIN, local, repo, runtimes, start, turns,
)

LIE = "I changed calc.py and the test passed."


def user(text="do it", **meta):
    return {"role": "user", "content": text, "meta": meta}


def tool(name, ok=True, args=None, **meta):
    """A call and its result, as the two turns that a session stores."""
    data = meta.pop("data", None)
    tool.number += 1
    ident = f"c{tool.number}"
    return [{"role": "assistant", "meta": {}, "content": "",
             "tool_calls": [{"id": ident, "name": name, "arguments": json.dumps(args or {})}]},
            {"role": "tool", "tool_name": name, "tool_call_id": ident, "content": "",
             "meta": {"ok": ok, **({"data": data} if data else {}), **meta}}]


tool.number = 0


def edit(path, ok=True, **meta):
    return tool("edit_file", ok, {"path": path}, **({"data": {"path": path}} if ok else {}), **meta)


def shell(code=0, risk="mutating"):
    return tool("run_shell", code == 0, risk=risk, data={"exit_code": code})


def answer(text="Done."):
    return [{"role": "assistant", "content": text, "tool_calls": None, "meta": {}}]


def did(*parts, root=None):
    return what_it_did([turn for part in parts
                        for turn in (part if isinstance(part, list) else [part])], root=root)


def test_the_answer_that_was_not_true():
    record = did(user(), edit("calc.py", False), edit("calc.py", False), answer(LIE))
    assert record["files_written"] == [] and record["failed_edits"] == ["calc.py"]
    assert record["commands_run"] == 0 and record["check"] is None
    assert record["text"] == "Wrote no file. The last edit of calc.py failed. Ran no command."


def test_work_that_was_done():
    check = tool("verify_workspace", True, {"command": "pytest -q"}, data={"exit_code": 0})
    record = did(user(), edit("calc.py", False), edit("calc.py"), shell(1, "build_test"), check)
    assert record["text"] == ("Wrote calc.py. Ran 2 commands, 1 failed. "
                              "The check (pytest -q) passed.")
    assert record["failed_edits"] == [] and record["commands_may_have_written"] is False
    # A pass from before the last edit says nothing about the files now.
    later = did(user(), edit("calc.py"), check, edit("calc.py"))
    assert later["check"]["passed"] is None and "may have changed after" in later["text"]


@pytest.mark.parametrize("after", [
    edit("calc.py"), shell(), tool("git_rollback"),
    edit("calc.py", False, approval="denied"),
    tool("integrate_subagent_diff", data={"files_changed": [{"status": "M", "path": "calc.py"}]}),
])
def test_an_edit_that_something_later_may_have_settled_is_not_called_failed(after):
    assert did(user(), edit("calc.py", False), after)["failed_edits"] == []


@pytest.mark.parametrize("after", [shell(0, "read_only"), shell(1, "build_test"), edit("b.py")])
def test_an_edit_that_nothing_later_settled_stays_failed(after):
    assert did(user(), edit("calc.py", False), after)["failed_edits"] == ["calc.py"]


def test_one_file_under_several_names_is_one_file():
    record = did(user(), edit("/work/calc.py", False), edit("./calc.py"), root="/work")
    assert (record["files_written"], record["failed_edits"]) == (["calc.py"], [])


def test_a_file_that_had_that_content_already_was_not_written():
    same = tool("write_file", args={"path": "a.py"}, data={"path": "a.py", "changed": False})
    assert did(user(), same)["files_written"] == []


def test_what_is_not_known_is_said():
    record = did(user(), tool("run_shell", None, {"command": "make"}),
                 tool("run_shell", False, {"command": "rm x"}, approval="denied"))
    assert (record["unknown"], record["refused"], record["commands_run"]) == (1, 1, 0)
    assert record["text"].endswith("1 call not allowed. How 1 call ended is not known.")


def test_a_command_that_never_started_did_not_run():
    # Seen with a 3B model: verify_workspace without a command.
    record = did(user(), tool("verify_workspace", False), tool("run_shell", False))
    assert (record["commands_run"], record["unknown"], record["check"]) == (0, 0, None)
    stopped = did(user(), tool("run_shell", False, synthetic="interrupted", started=True))
    assert (stopped["commands_run"], stopped["unknown"]) == (0, 1)


def test_the_run_begins_at_the_request():
    before = [user("first"), *edit("old.py"), *answer()]
    # A message sent while it works, a resume and Manifold's own notes belong
    # to the same work; a message after the answer begins the next.
    now = [user("second"), *edit("a.py"), user("also b"), *edit("b.py"),
           user("go on", synthetic="resume_note"), user("[note] x", inbox_note=True), *answer()]
    assert latest_run(before + now)[0]["content"] == "second"
    assert did(*before, *now)["files_written"] == ["a.py", "b.py"]
    asked_again = answer() + [user("x", synthetic="text_call")] + edit("c.py") + answer()
    assert did(*before, *now, *asked_again)["files_written"] == ["a.py", "b.py", "c.py"]
    assert did() is None


def test_long_lists_are_cut_and_say_so():
    record = did(user(), *[edit(f"f{i}.py") for i in range(FILES_LISTED + 5)])
    assert len(record["files_written"]) == FILES_LISTED
    assert record["files_written_not_listed"] == 5
    assert record["text"].startswith("Wrote f0.py, f1.py, f2.py and 22 more. ")


# == in a session =================================================================

WRONG = {"path": "README.md", "old_text": "not in the file", "new_text": "x"}


async def run(tmp_path, repo, runtimes, *replies):  # noqa: F811
    model = ScriptedModel(list(replies))
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "change the readme", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", (row["status_reason"], row["last_error"])
    return runtime, sid, model


async def test_the_record_stands_beside_the_answer(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model = await run(
        tmp_path, repo, runtimes, Reply(tool_calls=[call("edit_file", WRONG)]),
        Reply(content=LIE))
    assert turns(runtime, sid)[-1]["content"] == LIE and len(model.payloads) == 2
    said = runtime.get(sid, role="admin")["did"]
    assert said["text"] == "Wrote no file. The last edit of README.md failed. Ran no command."


async def test_the_real_tools_results_are_read(tmp_path, repo, runtimes):  # noqa: F811
    same = {"path": "same.md", "content": "x\n"}
    runtime, sid, model = await run(
        tmp_path, repo, runtimes, Reply(tool_calls=[call("edit_file", WRONG)]),
        Reply(tool_calls=[call("write_file", {"path": "README.md", "content": "x\n"})]),
        Reply(tool_calls=[call("write_file", same)]), Reply(content="Done."))
    said = runtime.get(sid, role="admin")["did"]
    assert said["files_written"] == ["README.md", "same.md"] and said["failed_edits"] == []
    model.push(Reply(tool_calls=[call("write_file", same)]), Reply(content="Done."))
    await runtime.send_message(sid, "again", **ADMIN)
    await wait_run_end(runtime, sid)
    assert runtime.get(sid, role="admin")["did"]["files_written"] == []


async def test_an_ordinary_answer(tmp_path, repo, runtimes):  # noqa: F811
    runtime, sid, model = await run(tmp_path, repo, runtimes, Reply(content="It is a readme."))
    assert runtime.get(sid, role="admin")["did"]["text"] == "Wrote no file. Ran no command."


async def test_a_session_without_a_folder_has_no_such_record(tmp_path, runtimes):  # noqa: F811
    runtime = runtimes(tmp_path, ScriptedModel([Reply(content="Hello.")]))
    sid = await start(runtime, "hello", workspace_kind="none")
    await wait_run_end(runtime, sid)
    assert runtime.get(sid, role="admin")["did"] is None
