"""The image of a job cannot be downloaded at the moment (Phase 278).

A registry that is busy or a connection that breaks off ended the job, and with it
the machine that an auto-managed job had just waited and paid for. These run the
real shell code against the stand-in for Docker of test_how_a_job_ended.py."""

import asyncio
import time

import pytest

from app import dispatcher as disp
from tests.test_cancel import needs_a_shell, rig  # noqa: F401 - rig is a fixture
from tests.test_how_a_job_ended import machine, run_job  # noqa: F401 - a fixture

pytestmark = needs_a_shell

BUSY = "toomanyrequests: You have reached your unauthenticated pull rate limit."
PAUSE = "[manifold] Docker did not get the image, trying it again in {} s"
BROKEN = 'Get "https://registry-1.docker.io/v2/": net/http: TLS handshake timeout'


@pytest.fixture(autouse=True)
def short_pauses(monkeypatch):
    monkeypatch.setattr(disp, "IMAGE_PAUSES", (1, 1, 1), raising=False)


def trouble(machine, *lines):   # noqa: F811
    (machine.state / "trouble").write_text("".join(f"{line}\n" for line in lines))


def runs(machine):   # noqa: F811
    return len((machine.state / "runs").read_text().splitlines())


async def test_the_download_is_tried_again(rig, machine):   # noqa: F811
    trouble(machine, BUSY, BROKEN)
    row, lines = await run_job(rig, machine, "echo hello")
    assert (row["status"], row["error"]) == ("succeeded", None)
    assert runs(machine) == 3
    # What went wrong stays in the log, and so does what is done about it.
    assert any(BUSY in line for line in lines) and "hello" in lines
    assert sum("trying it again in 1 s" in line for line in lines) == 2


async def test_it_gives_up_and_says_why(rig, machine):   # noqa: F811
    trouble(machine, *[BUSY] * 9)
    row, lines = await run_job(rig, machine, "echo hello")
    assert (row["status"], runs(machine)) == ("failed", 4)
    assert row["error"] == f"container exited 125: {disp.NO_IMAGE}"
    assert any(BUSY in line for line in lines)


@pytest.mark.parametrize("said", [
    "manifest for x/y:z not found: manifest unknown: manifest unknown",
    "pull access denied for x/y, repository does not exist or may require 'docker login'",
    "no matching manifest for linux/arm64/v8 in the manifest list entries",
    "write /var/lib/docker/tmp/GetImageBlob1: no space left on device",
])
async def test_what_does_not_pass_is_asked_for_once(rig, machine, said):   # noqa: F811
    trouble(machine, said, said)
    row, _ = await run_job(rig, machine, "echo hello")
    assert (row["status"], runs(machine)) == ("failed", 1)
    assert disp.NO_IMAGE in row["error"]


async def test_a_job_that_ends_with_125_itself_runs_once(rig, machine):   # noqa: F811
    row, _ = await run_job(rig, machine, "echo hello; exit 125")
    assert (row["error"], runs(machine)) == (
        "container exited 125. Its log ends with: hello", 1)


async def test_it_counts_as_starting_while_it_waits(rig, machine, monkeypatch):   # noqa: F811
    """The link can break in that time, and then this is what is asked."""
    monkeypatch.setattr(disp, "IMAGE_PAUSES", (3,))
    trouble(machine, BUSY)
    seen = []

    def look(task_id):
        machine.says(task_id, PAUSE.format(3))
        seen.append(machine.how(task_id))
    row, _ = await run_job(rig, machine, "echo hello", look)
    assert (seen, row["status"]) == (["starting"], "succeeded")


@pytest.mark.parametrize("secret", [False, True])
async def test_a_stop_ends_the_wait_too(rig, machine, monkeypatch, secret):   # noqa: F811
    monkeypatch.setattr(disp, "IMAGE_PAUSES", (3,))
    trouble(machine, BUSY)
    env_file = machine.state / "secret.env"
    env_file.write_text("A=b")
    if secret:
        wrap = disp.wrap_remote_command
        monkeypatch.setattr(disp, "wrap_remote_command", lambda *args, **more: wrap(
            *args, **more, secret_file=str(env_file)))
    began = []

    def stop(task_id):
        machine.says(task_id, PAUSE.format(3))
        assert machine.how(task_id) == "starting"
        assert env_file.exists()            # the next try reads it
        began.append(time.monotonic())
        machine.on(disp.stop_task_command(task_id))
    row, _ = await run_job(rig, machine, "echo hello", stop)
    assert row["status"] == "failed"
    await asyncio.sleep(max(0, began[0] + 4 - time.monotonic()))
    assert runs(machine) == 1               # and nothing starts after it
    assert env_file.exists() != secret      # what the job needed is gone
