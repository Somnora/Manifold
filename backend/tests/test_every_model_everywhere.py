"""Phase 570: the README says that every model goes with every place.

The model answers from wherever it runs, and what it asks for is done in the
place of the session. So no pair may need a line of its own."""

import os
from pathlib import Path

import pytest

from tests.harness_support import (
    FakeGateway, LocalBashConnection, Reply, ScriptedModel, build_runtime, call,
    make_git_repo, wait_run_end)

ADMIN = {"principal": "me", "role": "admin"}


@pytest.mark.parametrize("place", ["none", "local", "remote_gpu"])
@pytest.mark.parametrize("model_runs", ["instance", "local", "api"])
async def test_a_session_works_in_its_place_whatever_the_model_is(tmp_path, model_runs, place):
    class Dispatcher:
        def touch_activity(self, instance_id):
            pass

        async def model_ready(self, *args, **kwargs):
            return {}
    folder = Path(os.path.realpath(make_git_repo(tmp_path / "work", {"a.txt": "x\n"})))
    machine = LocalBashConnection(tmp_path / "box")
    model = ScriptedModel([
        Reply(tool_calls=[call("write_file", {"path": "b.txt", "content": "hi\n"})]),
        Reply(content="done")] if place != "none" else [Reply(content="done")])
    runtime = build_runtime(
        tmp_path, gateway=FakeGateway(model, kind=model_runs), dispatcher=Dispatcher(),
        connection_for={"i-1": machine}.get, gated_classes=(),
        remote_allowed_roots=(os.path.realpath(tmp_path),))
    try:
        where = {} if place == "none" else {"workspace_root": str(folder)}
        if place == "remote_gpu":
            where["instance_id"] = "i-1"
        session = await runtime.create_session(
            {"model": "scripted", "workspace_kind": place, **where}, **ADMIN)
        await runtime.send_message(session["id"], "go", **ADMIN)
        assert (await wait_run_end(runtime, session["id"]))["status"] == "completed"
        assert len(model.payloads) == (1 if place == "none" else 2)
        if place != "none":
            assert (folder / "b.txt").read_text(encoding="utf-8") == "hi\n"
        assert bool(machine.commands) == (place == "remote_gpu")
    finally:
        await runtime.stop()
        runtime.db.close()
