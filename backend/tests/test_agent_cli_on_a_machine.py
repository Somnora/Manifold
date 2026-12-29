"""Phase 467: `manifold-agent --remote`, `/model <name>` and `/swarm` against the
real routes. No test had run them, and --remote could not work: it named a folder
that no session may use."""

from __future__ import annotations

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
