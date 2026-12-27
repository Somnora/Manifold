"""Phase 144: a job's log is whole, whatever happens to the link.

The job runs for real here: the app's own command, on a stand-in for a GPU box
that a real SSH connection goes to (tests/ssh_box.py), with a `docker` that
runs a small script. The script prints what a test tells it to."""

import asyncio
import os
import re
import signal
import subprocess
from dataclasses import replace
from pathlib import Path

import asyncssh
import pytest
from asyncssh.packet import Boolean, String

from app import dispatcher as disp
from app.connections import ManagedConnection
from app.dispatcher import Dispatcher
from app.lambda_api import MockLambdaClient
from app.orchestrator import Orchestrator
from app.task_queue import SQLiteTaskQueue
from app.templates import load_templates
from tests.conftest import make_settings, mock_connect_fn
from tests.harness_support import PATIENCE_SECONDS
from tests.ssh_box import VOLUME, Box
from tests.test_connection import SSH

DOCKER = r"""#!/bin/bash
case $1 in
  run) exec -a "docker $*" bash "$JOB/job.sh" ;;
  inspect) [ -f "$JOB/container" ] && echo running ;;
esac
"""
JOB = r"""
cd "$JOB"
until [ -f pulled ]; do sleep 0.05; done
touch container
i=1
while true; do
  if [ -f "say.$i" ]; then cat "say.$i"; i=$((i + 1))
  elif [ -f exit ]; then rm container; exit "$(cat exit)"
  else sleep 0.05; fi
done
"""


class JobBox(Box):
    """Runs what it is sent, and like sshd it does not end what runs when the
    link breaks."""

    def __init__(self, root):
        super().__init__(root)
        self.job = root / "job"
        self.job.mkdir()
        (self.job / "job.sh").write_text(JOB)
        for name, text in (("docker", DOCKER), ("mountpoint", "#!/bin/sh\n")):
            (root / "bin").mkdir(exist_ok=True)
            (root / "bin" / name).write_text(text)
            (root / "bin" / name).chmod(0o755)
        self.said = 0
        self.groups: list[int] = []
        self.commands: list[str] = []

    async def _run(self, process):
        self.commands.append(process.command)
        command = process.command
        for part in ("/lambda/nfs", "/workspace/ephemeral"):
            command = command.replace(part, f"{self.root}{part}")
        ran = await asyncio.create_subprocess_exec(
            "bash", "-c", command, start_new_session=True,
            env={**os.environ, "JOB": str(self.job),
                 "PATH": f"{self.root}/bin:{os.environ['PATH']}"},
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE)
        self.groups.append(ran.pid)

        async def pass_on(source, target):
            while data := await source.read(65536):
                target.write(data)

        async def stdin():
            try:
                await process.stdin.read()
            finally:                    # the reader has left, or the link broke
                ran.stdin.close()

        async def killed():
            """sshd says at once that a signal ended the command, and keeps
            the stream open for what else still holds it (tried with the real
            one, OpenSSH, on 2026-12-25)."""
            if await ran.wait() < 0:
                process.channel._send_request(
                    b"exit-signal", String(signal.Signals(-ran.returncode).name[3:]),
                    Boolean(False), String(""), String(""))
        asked = asyncio.create_task(stdin())
        await asyncio.gather(pass_on(ran.stdout, process.stdout),
                             pass_on(ran.stderr, process.stderr), killed())
        if ran.returncode < 0:
            process.close()
        else:
            process.exit(ran.returncode)
        asked.cancel()

    def say(self, text: str) -> None:
        self.said += 1
        part = self.job / "part"
        part.write_text(text)
        part.rename(self.job / f"say.{self.said}")

    def pull(self) -> None:
        (self.job / "pulled").touch()

    def end(self, code: int) -> None:
        (self.job / "part").write_text(str(code))
        (self.job / "part").rename(self.job / "exit")

    def pkill(self, words: str, number: int) -> None:
        """`pkill -f`, among the processes of this box only."""
        for line in subprocess.run(["ps", "-axww", "-o", "pid=,pgid=,command="],
                                   capture_output=True, text=True).stdout.splitlines():
            # Some other program's command can have a line separator (U+2028):
            # what follows it is a line without numbers.
            entry = re.match(r"\s*(\d+)\s+(\d+)\s+(.*)", line)
            if entry and int(entry[2]) in self.groups and words in entry[3]:
                os.kill(int(entry[1]), number)

    def clear(self) -> None:
        for group in self.groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass


async def until(true) -> None:
    async with asyncio.timeout(PATIENCE_SECONDS):
        while not true():
            await asyncio.sleep(0.02)


class Rig:
    def __init__(self, tmp_path, db, box):
        self.db, self.box = db, box
        self.settings = make_settings(tmp_path)
        self.queue = SQLiteTaskQueue(db)
        self.ssh = replace(SSH, private_key_path=str(tmp_path / "id"),
                           reconnect_base_seconds=0.05)
        self.task_id = self.queue.enqueue(template="gpu-smoke", parameters={})
        launch = db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1",
            filesystem=VOLUME.rsplit("/", 1)[1], connection_mode="direct-ssh",
            hourly_rate_cents=129)
        db.update_launch(launch, status="active", lambda_instance_id="i-1")
        self.conn = None

    async def backend(self) -> Dispatcher:
        """A backend that has just started, with its connection."""
        orch = Orchestrator(self.settings, MockLambdaClient(), self.db,
                            connect_fn=mock_connect_fn)
        templates, _ = load_templates(
            Path(__file__).resolve().parents[2] / "templates")
        d = Dispatcher(self.settings, orch, self.queue, templates, self.db,
                       MockLambdaClient())
        d._gpu_ready.add("i-1")
        self.conn = orch.connections["i-1"] = ManagedConnection(
            "127.0.0.1", self.ssh, port=self.box.port)
        self.conn.start()
        await until(lambda: self.conn.ssh_connection())
        return d

    def log(self) -> list[str]:
        return [r["line"] for r in self.queue.get_logs(self.task_id)]

    def printed(self) -> list[str]:
        return [x for x in self.log() if not x.startswith("[manifold]")]

    def task(self) -> dict:
        return self.queue.get(self.task_id)

    async def start(self, d: Dispatcher) -> asyncio.Task:
        run = asyncio.create_task(d._run_task(self.task(), "i-1", self.conn))
        await until(lambda: any("docker run" in c for c in self.box.commands)
                    or run.done())
        return run


@pytest.fixture
async def rig(tmp_path, db, monkeypatch):
    monkeypatch.setattr(disp, "LOOK_AGAIN_SECONDS", 0.1)
    asyncssh.generate_private_key("ssh-ed25519").write_private_key(
        str(tmp_path / "id"))
    async with JobBox(tmp_path / "box") as box:
        rig = Rig(tmp_path, db, box)
        yield rig
        if rig.conn is not None:
            await rig.conn.close()
        box.clear()


async def test_the_log_goes_on_after_the_link_broke(rig):
    """It ended with "connection lost". What the job printed from then on was
    only on the box, and what it printed at its end is why it failed."""
    box = rig.box
    box.pull()
    run = await rig.start(await rig.backend())
    box.say("one\ntwo\n")
    await until(lambda: rig.printed() == ["one", "two"])
    box.break_links()
    box.say("three, while nobody was there\n"
            "0123456789ab: Pulling fs layer\n"          # not kept, but counted
            "four\n")
    await until(lambda: rig.printed()[2:] == ["three, while nobody was there", "four"])
    assert rig.task()["status"] == "running"
    box.break_links()                                   # and once more
    box.say("five\n")
    await until(lambda: rig.printed()[4:] == ["five"])
    box.say("six\nout of memory")                       # its last words, no newline
    box.end(3)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert rig.printed() == ["one", "two", "three, while nobody was there",
                             "four", "five", "six", "out of memory"]
    assert (rig.task()["status"], rig.task()["exit_code"]) == ("failed", 3)
    assert sum("; reattached" in x for x in rig.log()) == 1
    assert rig.log()[-1].startswith("[manifold] exited 3; log archived at ")


async def test_the_log_is_whole_after_a_restart(rig):
    """The job ended while the backend was away, with a lot to say."""
    box = rig.box
    box.pull()
    run = await rig.start(await rig.backend())
    box.say("before\n")
    await until(lambda: rig.printed() == ["before"])
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    await rig.conn.close()
    many = [f"line {n}" for n in range(3000)]
    box.say("\n".join(many) + "\n")
    box.end(0)
    await until(lambda: list(box.path(f"{VOLUME}/task-logs").glob("*.exit")))

    d = await rig.backend()
    async with asyncio.timeout(PATIENCE_SECONDS):
        await d._readopt_running_tasks()
    assert rig.printed() == ["before", *many]
    assert rig.task()["status"] == "succeeded"
    assert "[manifold] backend restarted; reattached" in rig.log()


async def test_a_job_whose_image_is_still_downloading_is_not_gone(rig):
    """There is no container yet and no exit code. The job was recorded as
    failed, and then it started, on a box that nobody watched any more."""
    box = rig.box
    run = await rig.start(await rig.backend())
    await until(lambda: "running" == rig.task()["status"])
    box.break_links()
    looks = len(box.commands)
    await until(lambda: len(box.commands) > looks + 6)
    assert rig.task()["status"] == "running", rig.task()["error"]
    box.pull()
    box.say("it started\n")
    box.end(0)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert rig.printed() == ["it started"]
    assert rig.task()["status"] == "succeeded"


async def test_a_job_that_is_nowhere_is_gone(rig):
    """The box was started again: no container, no `docker run`, no code."""
    box = rig.box
    box.pull()
    run = await rig.start(await rig.backend())
    box.say("before\n")
    await until(lambda: rig.printed() == ["before"])
    box.clear()
    (box.job / "container").unlink()
    box.break_links()
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert rig.task()["status"] == "failed"
    assert "the container is gone; result unknown" in rig.task()["error"]


async def test_nothing_stays_on_the_box(rig):
    """Each break leaves a reader behind that has to end by itself."""
    box = rig.box
    box.pull()
    run = await rig.start(await rig.backend())
    for n in range(3):
        box.say(f"{n}\n")
        await until(lambda: rig.printed()[n:] == [str(n)])
        box.break_links()
    box.end(0)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run

    def left() -> bool:
        for group in box.groups:
            try:
                os.killpg(group, 0)
                return True
            except (ProcessLookupError, PermissionError):
                pass
        return False
    await until(lambda: not left())


class Stand_in:
    """A connection whose log cannot be read."""

    def __init__(self):
        from app.connections import ConnectionState
        self.state = ConnectionState.CONNECTED
        self.asked = 0

    async def run(self, command, **kwargs):
        return 0, "0\n", ""

    def ssh_connection(self):
        return self

    async def create_process(self, command):
        self.asked += 1
        raise asyncssh.ChannelOpenError(1, "open failed")


@pytest.mark.parametrize("known", [True, False])
async def test_a_job_has_its_result_without_its_log(rig, known):
    """And the log says what is missing. `known` false: the job was started
    before its lines were counted, so nobody knows where to go on."""
    d = await rig.backend()
    rig.queue.mark_running(rig.task_id, "i-1")
    if known:
        rig.queue.append_log(rig.task_id, "[manifold] $ docker run", 0)
    await rig.conn.close()
    d.orchestrator.connections["i-1"] = conn = Stand_in()
    async with asyncio.timeout(PATIENCE_SECONDS):
        await d._readopt_running_tasks()
    assert rig.task()["status"] == "succeeded"
    text = "\n".join(rig.log())
    assert ("the rest of this log could not be read" in text) is known
    assert ("only in its log on the box" in text) is not known
    assert (conn.asked > 0) is known


async def test_the_end_of_the_output_is_not_a_line(rig):
    """An empty line was added to a log when the end came by itself."""
    rig.box.pull()
    run = await rig.start(await rig.backend())
    rig.box.say("only\n")
    await until(lambda: rig.printed() == ["only"])
    rig.box.end(0)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert rig.printed() == ["only"]


class Printed:
    """A command that has printed `lines`. No exit status: the link broke."""

    def __init__(self, lines, exit_status):
        self.lines, self.exit_status = lines, exit_status

    @property
    async def stdout(self):
        for line in self.lines:
            yield line

    async def wait(self):
        pass

    def close(self):
        pass


async def test_a_line_that_was_cut_comes_again(rig):
    """The link broke once more, while the rest of the log was read."""
    d = await rig.backend()
    rig.queue.mark_running(rig.task_id, "i-1")
    rig.queue.append_log(rig.task_id, "[manifold] $ docker run", 0)
    await rig.conn.close()
    conn = d.orchestrator.connections["i-1"] = Stand_in()
    answers = [Printed(["one\n", "the la"], None),
               Printed(["the last words\n"], 0)]
    asked = []

    async def create_process(command):
        asked.append(command)
        return answers.pop(0)
    conn.create_process = create_process
    async with asyncio.timeout(PATIENCE_SECONDS):
        await d._readopt_running_tasks()
    assert rig.printed() == ["one", "the la", "the last words"]
    assert ["+1 " in asked[0], "+2 " in asked[1]] == [True, True]
    assert rig.task()["status"] == "succeeded"


def test_a_job_that_ends_between_the_questions_has_its_code(tmp_path):
    """Its container is gone already, and its code is written just now."""
    code = tmp_path / "job.exit"
    docker = tmp_path / "docker"
    docker.write_text(f"#!/bin/sh\necho 7 > {code}\nexit 1\n")
    docker.chmod(0o755)
    said = subprocess.run(
        ["bash", "-c", disp.job_state_command("abc", str(code))],
        capture_output=True, text=True,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert said.stdout == "7\n"


@pytest.mark.parametrize("mounted, began_before_the_log, said", [
    (True, True, "gone"), (True, False, "restarted"), (False, False, "unmounted")])
def test_why_a_job_is_nowhere(tmp_path, mounted, began_before_the_log, said):
    """Phase 296: `awk` reads when the machine began, `mountpoint` is Linux's."""
    log = tmp_path / "job.log"
    log.write_text("one\n")
    began = log.stat().st_mtime + (-60 if began_before_the_log else 60)
    for name, does in {"docker": "exit 1", "mountpoint": f"exit {int(not mounted)}",
                       "awk": f"echo {began:.0f}", "pgrep": "exit 1",
                       "sleep": "exit 0"}.items():
        (tmp_path / name).write_text(f"#!/bin/sh\n{does}\n")
        (tmp_path / name).chmod(0o755)
    command = disp.job_state_command("abc", str(tmp_path / "job.exit"), str(log), "crops")
    got = subprocess.run(["bash", "-c", command], capture_output=True, text=True,
                         env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"})
    assert (got.stdout, got.stderr) == (said + "\n", "")


def test_a_second_attempt_is_counted_from_its_own_start(rig):
    q, t = rig.queue, rig.task_id
    assert rig.db.last_box_line(t) is None
    q.append_log(t, "[manifold] $ docker run", 0)
    assert rig.db.last_box_line(t) == 0
    q.append_log(t, "first", 1)
    q.append_log(t, "half a li", 1)
    assert rig.db.last_box_line(t) == 1
    q.append_log(t, "[manifold] retrying once", 0)
    assert rig.db.last_box_line(t) == 0
    assert set(q.get_logs(t)[0]) == {"task_id", "seq", "at", "line"}
    assert set(q.get_logs(t, tail=1)[0]) == {"task_id", "seq", "at", "line"}


@pytest.mark.parametrize("number", [signal.SIGKILL, signal.SIGTERM])
async def test_a_job_whose_shell_was_killed_on_the_box_ends(rig, number):
    """An agent that ends a server with `pkill -9 -f vllm` ends all that has
    the word in its command line: the shell that waits for the job, and docker.
    What follows the log has not, and held the job "running", and its machine
    billed, for good."""
    box = rig.box
    box.pull()
    run = await rig.start(await rig.backend())
    box.say("one\n")
    await until(lambda: rig.printed() == ["one"])
    (box.job / "container").unlink()            # docker's container went too
    box.pkill("docker run", number)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    task = rig.task()
    assert task["status"] == "failed"
    assert "signal" in task["error"] and "result unknown" in task["error"]
    assert "connection lost" not in "\n".join([*rig.log(), task["error"]])


async def test_a_job_goes_on_although_its_shell_was_killed(rig):
    """Only the shell, not the container: it was called "container exited -1"
    while it ran on, and its GPU was given to the next job."""
    box = rig.box
    box.pull()
    run = await rig.start(await rig.backend())
    box.say("one\n")
    await until(lambda: rig.printed() == ["one"])
    os.kill(box.groups[-1], signal.SIGKILL)
    await until(lambda: any("reattached" in x for x in rig.log()))
    assert rig.task()["status"] == "running"
    box.say("two\n")
    await until(lambda: rig.printed() == ["one", "two"])
    box.end(0)
    async with asyncio.timeout(PATIENCE_SECONDS):
        await run
    assert (rig.task()["status"], rig.task()["exit_code"]) == ("succeeded", 0)
