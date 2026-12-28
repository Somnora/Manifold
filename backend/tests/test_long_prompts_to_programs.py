"""The conversation goes to `claude`, `codex` and `gemini` through their stdin
(Phase 351). As an argument it had an end at 128 KB on Linux, which an Autopilot
run reaches with a few lists and logs."""

import asyncio
import json
import os
import sys
import time

import pytest

from app.brains import CliBrainClient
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
    client._workdir = tmp_path / "hub-scratch"          # never the real data folder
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
