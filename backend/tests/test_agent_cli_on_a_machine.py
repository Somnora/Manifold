"""Phase 467: `manifold-agent --remote`, `/model <name>` and `/swarm` against the
real routes. No test had run them, and --remote could not work: it named a folder
that no session may use."""

from __future__ import annotations

import httpx
import pytest

from app import agent_cli
from tests.harness_support import LocalBashConnection, Reply, ScriptedModel, build_harness_app
from tests.test_agent_cli_v031 import OWNER, _cli


async def test_a_session_on_a_machine_gets_the_folder_that_it_may_use(tmp_path):
    application = build_harness_app(tmp_path, ScriptedModel([]), api_token=OWNER)
    async with application.router.lifespan_context(application):
        box = LocalBashConnection(tmp_path / "box")
        application.state.harness._connection_for = lambda instance_id: box
        cli, http, _ = _cli(application=application)
        said = ""
        try:
            await cli.open_or_resume_session(model="scripted", remote_instance_id="i-1")
        except agent_cli.CliHttpError as exc:
            said = exc.detail
        await http.aclose()
    # The stand-in has no such folder: it was the right one to ask for.
    assert "/workspace/ephemeral does not exist on the instance" in said, said


async def test_helpers_and_a_deeper_model_from_the_terminal(tmp_path):
    application = build_harness_app(
        tmp_path, ScriptedModel([Reply(content="done")] * 4), api_token=OWNER)
    async with application.router.lifespan_context(application):
        cli, http, out = _cli(application=application)
        for command in ("/swarm", "/diff", "/undo", "/compact", "/cost"):
            assert await cli.handle_slash_command(command) == "continue"
        assert "".join(out).count("no active session") == 5
        await cli.open_or_resume_session(model="scripted", no_workspace=True)
        del out[:]
        for command in ("/help", "/swarm", "/swarm look at the logs", "/swarm", "/model bigger"):
            assert await cli.handle_slash_command(command) == "continue"
        await http.aclose()
    printed = "".join(out)
    assert "No helpers. /swarm <goal> starts one." in printed
    assert "coder, scripted" in printed.split("Started helper hs_")[1]
    assert "The next turn runs on bigger, the ones after it on scripted again." in printed
    assert "None" not in printed


@pytest.mark.parametrize("answer, ended", [("", False), ("n", False), ("y", True)])
async def test_a_machine_that_nobody_named_is_not_ended_without_a_question(answer, ended):
    """The only machine that ran was ended at once, also when it served the model."""
    asked, deleted = [], []

    def handler(request):
        if request.method == "DELETE":
            deleted.append(request.url.path)
            return httpx.Response(200, json={"rescue": {
                "files_found": 2, "synced_to": "/lambda/nfs/data/rescued/box", "downloaded": [], "unsaved": []}})
        return httpx.Response(200, json={"instances": [
            {"id": "i-1", "name": "trainbox", "instance_type": "gpu_1x_a10", "status": "active"}]})

    cli, http, out = _cli(handler)
    cli._decide = lambda question: asked.append(question) or answer
    assert await cli.handle_slash_command("/teardown") == "continue"
    assert len(asked) == 1 and "End trainbox (gpu_1x_a10)" in asked[0]
    assert deleted == (["/instances/i-1"] if ended else [])
    assert ("i-1 has ended. The files of its scratch disk are in /lambda/nfs/data/rescued/box." if ended
            else "Nothing was ended.") in "".join(out)
    # One that is named needs no second question.
    del asked[:]
    await cli.handle_slash_command("/teardown i-1")
    assert not asked and deleted[-1] == "/instances/i-1"
    await http.aclose()


def test_what_became_of_the_files_is_said_as_far_as_it_is_known():
    say = agent_cli.describe_ended
    assert say("i", None) == "i has ended. Nothing was saved from its disk."
    assert say("i", {"files_found": None, "check_error": "no answer"}).endswith("before that: no answer")
    assert say("i", {"files_found": 0, "unsaved": []}).endswith("There were no files to save on its scratch disk.")
    assert say("i", {"files_found": 3, "downloaded": ["a"], "local_dir": "/hub/i", "unsaved": ["b"]}) == (
        "i has ended. The files of its scratch disk are in /hub/i. 1 file(s) were not saved.")
