"""A launch's script that failed left its exit code. The reason was in a log on the
machine and went with it. And the records of launches, which every viewer and every
agent reads, held the script itself, where a token stands (Phase 411)."""

import pytest

from app import bootstrap as boot
from app import detached as det
from app.connections import ConnectionState
from tests.conftest import wait_for_launch_status
from tests.harness_support import LocalBashConnection, install_executable
from tests.test_bootstrap import (SettledSSH, bootstrap_row, instance_of, launch_with_bootstrap,
                                  sweep)
from tests.test_detached import JOURNALCTL, ended, harness  # noqa: F401
from tests.test_rbac import auth_app, owner, viewer  # noqa: F401

TOKEN = "madeUpToken123456"
APT = "E: Unable to locate package definitely-not-a-package"


@pytest.fixture
def ends(harness, tmp_path):
    """Runs a script with a real bash, and has the telemetry loop find its end."""
    async def run(script: str) -> dict:
        conn = LocalBashConnection(tmp_path)
        started = await det.start_detached(
            conn, harness.db, instance_id="i-1", command=script,
            note=boot.note_for("l-1"), created_by="owner")
        await ended(conn, started["handle"])
        await harness.dispatcher._probe_detached("i-1", conn)
        return harness.db.get_detached(started["handle"])
    return run


@pytest.mark.parametrize("script, code, reason", [
    ("set -ex\necho installing\nnvcc-of-nobody --version", 127,
     "Its log says: line 3: nvcc-of-nobody: command not found"),
    (f"echo 'Reading package lists...'; echo '{APT}' >&2; exit 100", 100, f"Its log says: {APT}"),
    ("cat /nowhere/x", 1, "Its log ends with: cat: /nowhere/x: No such file or directory"),
    (f"echo \"fatal: unable to access 'https://me:{TOKEN}@x.y/z/'\"; exit 128", 128,
     "Its log says: fatal: unable to access 'https://me:[REDACTED]@x.y/z/'"),
    ("echo it works", 0, None),
    ("exit 3", 3, None),
])
async def test_the_reason_is_kept(ends, script, code, reason):
    row = await ends(script)
    assert (row["exit_code"], row["reason"]) == (code, reason)


async def test_a_full_memory_is_the_reason(ends, tmp_path):
    install_executable(LocalBashConnection(tmp_path).bin / "journalctl", JOURNALCTL)
    row = await ends('echo "$(date +%s.%N) Out of memory: Killed process 7 (pip) total-vm:1kB" '
                     '>>"$HOME/kernel.log"; echo "ValueError: later"; exit 1')
    assert row["reason"] == det.MEMORY_WAS_FULL.removeprefix("[manifold] ") + " pip"


async def test_an_end_counts_also_when_nobody_can_read_the_log(harness):
    class Leaves:
        async def run(self, command, timeout=None):
            if "MANIFOLD-LOG" in command:
                raise ConnectionError("the network is gone")
            return 0, "d00000000001 EXIT 1", ""
    harness.db.create_detached(handle="d00000000001", instance_id="i-1", command="x", note="n",
                               created_by=None, pid=7)
    await harness.dispatcher._probe_detached("i-1", Leaves())
    row = harness.db.get_detached("d00000000001")
    assert (row["exit_code"], row["reason"]) == (1, None)


def failed_launch(client):
    launch_id, iid = launch_with_bootstrap(client, script=f"git clone https://me:{TOKEN}@x.y/z")
    sweep(client, iid)
    handle = bootstrap_row(client, launch_id)["handle"]
    client.app.state.orchestrator.connections[iid]._conn = SettledSSH(100)
    answer = client.get(f"/instances/{iid}/detached/{handle}").json()
    return launch_id, iid, handle, answer


def test_it_is_on_the_card_and_stays_with_the_launch(client):
    launch_id, iid, handle, answer = failed_launch(client)
    said = {"state": "exited", "exit_code": 100, "handle": handle,
            "reason": f"Its log says: {APT}"}
    assert answer["reason"] == said["reason"]
    assert instance_of(client, iid)["bootstrap"] == said
    client.app.state.orchestrator.db.update_launch(launch_id, status="terminated")
    client.app.state.orchestrator.connections.pop(iid)
    assert client.get(f"/launches/{launch_id}").json()["bootstrap"] == said
    [launch] = client.get("/launches").json()["launches"]
    assert launch["bootstrap"] == said
    # The bell does not quote a log: Phase 233.
    [note] = [n for n in client.get("/notifications").json()["notifications"]
              if n["kind"] == "bootstrap_failed"]
    assert APT not in note["body"]


def test_no_record_of_a_launch_holds_its_script(client):
    body = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data",
            "bootstrap": f"export TOKEN={TOKEN}"}
    first = client.post("/instances", json=body)
    launch_id = first.json()["launch"]["id"]
    assert "bootstrap" not in first.json()["launch"]
    wait_for_launch_status(client, launch_id)
    for path in ("/launches", f"/launches/{launch_id}", f"/launches/{launch_id}/wait?timeout=1"):
        answer = client.get(path)
        assert answer.status_code == 200 and TOKEN not in answer.text
    # Manifold itself still has it, to start it when the machine is ready.
    assert TOKEN in client.app.state.orchestrator.db.get_launch(launch_id)["bootstrap"]


def test_only_who_may_run_commands_reads_the_script(owner, viewer):
    launch_id, iid, handle, _ = failed_launch(owner)
    db = owner.app.state.orchestrator.db
    db.create_detached(handle="d00000000001", instance_id=iid, command="df -h", note="a look",
                       created_by=None, pid=7)
    for path in (f"/instances/{iid}/detached", f"/instances/{iid}/detached/{handle}"):
        assert TOKEN in owner.get(path).text
        seen = viewer.get(path)
        assert seen.status_code == 200 and TOKEN not in seen.text and APT in seen.text
    assert "df -h" in viewer.get(f"/instances/{iid}/detached").text


def test_a_script_that_ended_with_its_machine(client):
    launch_id, iid = launch_with_bootstrap(client)
    sweep(client, iid)
    asked = lambda: client.get(f"/launches/{launch_id}").json()["bootstrap"]["state"]  # noqa: E731
    assert asked() == "running"
    orchestrator = client.app.state.orchestrator
    orchestrator.connections[iid].state = ConnectionState.RECONNECTING
    assert asked() == "unreachable"
    orchestrator.db.update_launch(launch_id, status="terminated")
    assert asked() == "vanished"
