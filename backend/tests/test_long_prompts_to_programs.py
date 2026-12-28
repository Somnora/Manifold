"""The conversation goes to `claude`, `codex` and `gemini` through their stdin
(Phase 351). As an argument it had an end at 128 KB on Linux, which an Autopilot
run reaches with a few lists and logs."""

import asyncio
import json
import os
import sys
import time

import pytest

from app.brains import WORK_FOLDER, CliBrainClient
from app.config import DATA_ROOT
from app.model_client import ModelClientError

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="a script as program")

# As much as the real one shows of what it was given.
STAND_IN = """#!{python}
import json, sys
said = sys.stdin.buffer.read().decode()
answer = json.dumps({{"arguments": sys.argv[1:], "length": len(said), "end": said[-20:]}})
if "--output-last-message" in sys.argv:
    open(sys.argv[sys.argv.index("--output-last-message") + 1], "w").write(answer)
print(json.dumps({{"result": answer}}) if "json" in sys.argv else answer)
"""


def program(tmp_path, name, text=STAND_IN):
    path = tmp_path / name
    path.write_text(text.format(python=sys.executable), encoding="utf-8")
    path.chmod(0o755)
    client = CliBrainClient(name, str(path))
    client._workdir = tmp_path / "scratch"              # not in the real home folder
    return client


@pytest.mark.parametrize("name", ["claude", "codex", "gemini"])
def test_a_long_conversation_arrives_whole(tmp_path, name):
    long = "a line of a log\n" * 200_000                 # 3.2 MB, more than any system takes
    reply = asyncio.run(program(tmp_path, name).chat_completion(0, {"messages": [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": long + "caf\u00e9 \udce9"}]}))
    got = json.loads(reply["choices"][0]["message"]["content"])
    assert got["length"] == len("[system]\nbe brief\n\n[user]\n") + len(long) + 6
    assert got["end"].endswith("caf\u00e9 ?")            # a name that is not UTF-8
    assert not any("log" in a or "brief" in a for a in got["arguments"])


# What the real ones printed (Claude Code 2.1.358, Codex 0.180.0, Gemini 0.74.1).
NOT_LOGGED_IN = {"subtype": "success", "is_error": True, "total_cost_usd": 0,
                 "result": "Not logged in \u00b7 Please run /login", "session_id": "a8da"}
NO_CREDIT = {**NOT_LOGGED_IN, "result": "Credit balance is too low"}
QUOTA = "Quota exceeded. Check your plan and billing details."
LOGIN_HINT = "(is it logged in? run `{}` once in a terminal)"


@pytest.mark.parametrize("name, stdout, stderr, why, login", [
    ("claude", json.dumps(NOT_LOGGED_IN), "", NOT_LOGGED_IN["result"], True),
    # A warning on stderr hid the reason.
    ("claude", json.dumps(NO_CREDIT), '[claude-code:unrecognized_model] {"model":"x"}\n',
     NO_CREDIT["result"], False),
    ("codex", "", f"OpenAI Codex v0.180.0\n--------\nuser\nhi\nERROR: {QUOTA}\nERROR: {QUOTA}\n",
     f"ERROR: {QUOTA}", False),
    ("codex", "", "Error: Not logged in. Run `codex login` or set CODEX_API_KEY.\n",
     "Error: Not logged in. Run `codex login` or set CODEX_API_KEY.", True),
    ("gemini", "", "    at async main (gemini.js:1:5) {\n  status: 429\n}\n\x1b[31mAn unexpected "
     "critical error occurred: You exceeded your current quota\x1b[0m\n",
     "An unexpected critical error occurred: You exceeded your current quota", False),
    ("gemini", "", "", "it gave no reason", True)])
def test_a_program_that_fails_is_quoted_with_its_own_reason(
        tmp_path, name, stdout, stderr, why, login):
    client = program(tmp_path, name, "#!{python}\nimport sys\n"
                     f"sys.stdout.write({stdout!r}); sys.stderr.write({stderr!r}); sys.exit(1)\n"
                     .replace("{", "{{").replace("}", "}}").replace("{{python}}", "{python}"))
    with pytest.raises(ModelClientError) as failed:
        asyncio.run(client.chat_completion(0, {"messages": []}))
    hint = " " + LOGIN_HINT.format(name) if login else ""
    assert str(failed.value) == f"{name} CLI exited 1: {why}{hint}"


@pytest.mark.parametrize("said", [{"is_error": False, "result": ""}, {"is_error": False}])
def test_an_empty_answer_is_not_the_json_around_it(tmp_path, said):
    client = program(tmp_path, "claude", "#!{python}\nprint("
                     + repr(json.dumps(said)).replace("{", "{{").replace("}", "}}") + ")\n")
    reply = asyncio.run(client.chat_completion(0, {"messages": []}))
    assert reply["choices"][0]["message"]["content"] == ""


def test_gemini_is_told_that_it_may_work_in_our_folder(tmp_path):
    """The real one ended with "Gemini CLI is not running in a trusted directory"."""
    show = "#!{python}\nimport json, os\nprint(json.dumps({{'result': str(" \
           "os.environ.get('GEMINI_CLI_TRUST_WORKSPACE'))}}))\n"
    def answer(name):
        reply = asyncio.run(program(tmp_path, name, show).chat_completion(0, {"messages": []}))
        return reply["choices"][0]["message"]["content"]
    assert json.loads(answer("gemini"))["result"] == "true"
    assert answer("claude") == "None"
    # It takes the first .env above its folder. In the data folder that was Manifold's.
    assert DATA_ROOT not in WORK_FOLDER.parents


def test_a_program_that_cannot_start_is_named(tmp_path):
    client = program(tmp_path, "claude")
    client.executable = str(tmp_path)                   # a folder
    with pytest.raises(ModelClientError, match="claude CLI did not start"):
        asyncio.run(client.chat_completion(0, {"messages": []}))


async def test_a_cancelled_run_ends_its_program(tmp_path):
    client = program(tmp_path, "claude", """#!{python}
import os, sys, time
open(sys.argv[0] + ".pid", "w").write(str(os.getpid()))
time.sleep(60)
""")
    asked = asyncio.create_task(client.chat_completion(0, {"messages": []}))
    pid_file = tmp_path / "claude.pid"
    until = time.monotonic() + 20
    while not (pid_file.exists() and pid_file.read_text()):
        assert time.monotonic() < until, "it did not start"
        await asyncio.sleep(0.05)
    asked.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asked
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)
