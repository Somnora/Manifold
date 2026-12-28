"""Phase 290: a job whose command never reached its machine is queued again.

The link can break between the pick and the command: the first look at the GPU
alone takes up to some minutes. Such a job failed, with "result unknown" or an
"internal dispatch error", and the jobs that ran after it were skipped. The
connection here is a real one, to the stand-in for a GPU box."""

import asyncio
from dataclasses import replace

import asyncssh
import pytest
from asyncssh.constants import OPEN_CONNECT_FAILED, OPEN_REQUEST_SESSION_FAILED

from app import dispatcher as disp
from app.dispatcher import NothingSent
from tests.harness_support import PATIENCE_SECONDS
from tests.test_cluster_groups import Harness, ready_cluster
from tests.test_job_log_after_break import rig, until   # noqa: F401 - a fixture


@pytest.fixture
async def dispatching(rig, monkeypatch):     # noqa: F811
    """A backend that picks jobs all the time, as its loop does."""
    monkeypatch.setattr(disp, "NOT_TAKEN_SECONDS", 1.0)
    d = await rig.backend()
    rig.box.pull()
    rig.box.end(0)

    async def loop():
        while True:
            d._dispatch_once()
            await asyncio.sleep(0.05)
    picking = []
    d.begin = lambda: picking.append(asyncio.create_task(loop()))
    yield d
    for task in (*picking, *d._dispatching.values()):
        task.cancel()
    await asyncio.gather(*picking, *d._dispatching.values(), return_exceptions=True)


def once_before_the_job(d, happens):
    """`happens` during the look at the GPU, the first time only."""
    left = [happens]

    async def look(*_args):
        if left:
            await left.pop()()
    d._ensure_gpu_ready = look


def started(box) -> int:
    """How often the job was; a look at how it is has these words as well."""
    return sum("docker run" in command and "pgrep -f '^(docker run" not in command
               for command in box.commands)


async def ended(rig) -> dict:   # noqa: F811
    await until(lambda: rig.task()["status"] in ("succeeded", "failed"))
    return rig.task()


@pytest.mark.parametrize("noticed", [False, True])
async def test_a_link_that_broke_before_the_job_was_sent(rig, dispatching, noticed):  # noqa: F811
    async def breaks():
        rig.box.break_links()
        while noticed and rig.conn.ssh_connection() is not None:
            await asyncio.sleep(0)
    once_before_the_job(dispatching, breaks)
    dispatching.begin()
    task = await ended(rig)
    assert (task["status"], task["error"]) == ("succeeded", None), rig.log()
    assert started(rig.box) == 1
    assert sum("so nothing ran; it is queued again" in x for x in rig.log()) == 1


async def test_a_link_that_broke_while_the_secret_was_sent(rig, dispatching):   # noqa: F811
    """One more try, and the token is in no log."""
    d, box = dispatching, rig.box
    d.settings = replace(d.settings, hf_token="hf_not_a_real_one")
    box.path("/tmp").mkdir()
    rig.db.update_task(rig.task_id, status="skipped")
    rig.task_id = rig.queue.enqueue(template="vllm-serve", parameters={"model_id": "org/m"})
    box.may_write.clear()
    d.begin()
    await until(lambda: list(box.path("/tmp").glob("manifold-secret-*")))
    box.break_links()
    box.may_write.set()
    task = await ended(rig)
    assert (task["status"], task["error"]) == ("succeeded", None), rig.log()
    assert started(box) == 1
    assert "hf_not_a_real_one" not in "\n".join(rig.log())


async def test_a_job_that_waits_for_its_machine_can_be_cancelled(rig, dispatching):   # noqa: F811
    """It was "running" on a machine that nobody could reach."""
    async def gone():
        rig.box.server.close()
        rig.box.break_links()
    once_before_the_job(dispatching, gone)
    dispatching.begin()
    await until(lambda: rig.log() and "queued again" in rig.log()[-1])
    await until(lambda: "is reconnecting" in (dispatching.waiting_reason(rig.task()) or ""))
    task = rig.task()
    assert (task["status"], task["instance_id"], task["started_at"]) == ("queued", None, None)
    await dispatching.cancel_task(rig.task_id)
    assert rig.task()["error"] == "cancelled by user" and started(rig.box) == 0


def refuses(rig, monkeypatch, code, *, sent):   # noqa: F811
    """The next command is refused with `code`; `sent`: and runs all the same."""
    real, left = rig.conn.ssh_connection, [code]

    class Link:
        def __getattr__(self, name):
            return getattr(real(), name)

        async def create_process(self, command):
            if not left:
                return await real().create_process(command)
            if sent:
                await real().create_process(command)
            raise asyncssh.ChannelOpenError(left.pop(), "open failed")
    monkeypatch.setattr(rig.conn, "ssh_connection", lambda: real() and Link())


async def test_a_machine_that_takes_no_more_commands_is_asked_later(
        rig, dispatching, monkeypatch):     # noqa: F811
    """sshd lets one connection have ten at a time."""
    refuses(rig, monkeypatch, OPEN_CONNECT_FAILED, sent=False)
    dispatching.begin()
    await until(lambda: "did not take the job (open failed)"
                in (dispatching.waiting_reason(rig.task()) or ""))
    assert (await ended(rig))["status"] == "succeeded"
    assert started(rig.box) == 1


async def test_a_job_that_may_run_is_not_started_again(rig, dispatching, monkeypatch):  # noqa: F811
    """The link broke after the command was sent and before the answer."""
    refuses(rig, monkeypatch, OPEN_REQUEST_SESSION_FAILED, sent=True)
    dispatching.begin()
    assert (await ended(rig))["status"] == "succeeded"
    assert started(rig.box) == 1
    assert any("connection lost" in x for x in rig.log())


async def test_the_gpu_is_looked_at_again_after_a_broken_link(rig):     # noqa: F811
    d = await rig.backend()
    d._gpu_ready.clear()
    await rig.conn.close()
    await d._ensure_gpu_ready(rig.conn, "i-1", rig.task_id)
    assert "i-1" not in d._gpu_ready


async def test_an_auto_managed_job_keeps_its_machine(rig):      # noqa: F811
    d = await rig.backend()
    launch = rig.db.find_launch_by_instance("i-1")["id"]
    job = rig.queue.enqueue(template="gpu-smoke", parameters={}, auto_manage=True,
                            gpu_type="gpu_1x_a10", region="us-east-1", filesystem=None)
    rig.db.set_task_lifecycle(job, "ready", launch_id=launch)
    rig.queue.mark_running(job, "i-1")
    rig.db.set_task_lifecycle(job, "running")
    d._put_back(job, "i-1", rig.conn, NothingSent("no SSH connection"))
    await d._auto_manage_once()
    task = rig.queue.get(job)
    assert (task["status"], task["lifecycle"], task["launch_id"]) == ("queued", "ready", launch)


async def closed(rig, d) -> None:   # noqa: F811
    """Manifold is quit, and the job stays "running" in the database."""
    for run in d._dispatching.values():
        run.cancel()
    await asyncio.gather(*d._dispatching.values(), return_exceptions=True)
    await rig.conn.close()
    assert rig.task()["status"] == "running"


async def picked_up(rig):   # noqa: F811
    """The next start, up to the end of the first look at the job."""
    d = await rig.backend()
    async with asyncio.timeout(PATIENCE_SECONDS):
        await d._readopt_running_tasks()
    return d


async def test_a_job_that_was_not_sent_when_manifold_was_closed(rig):    # noqa: F811
    """Phase 307. It failed at the next start, "result unknown"."""
    rig.box.pull()
    rig.box.end(0)
    d = await rig.backend()
    looking = asyncio.Event()

    async def for_ever():
        looking.set()
        await asyncio.Event().wait()
    once_before_the_job(d, for_ever)
    d._dispatch_once()
    async with asyncio.timeout(PATIENCE_SECONDS):
        await looking.wait()
    await closed(rig, d)

    d = await picked_up(rig)
    task = rig.task()
    assert (task["status"], task["instance_id"], started(rig.box)) == ("queued", None, 0)
    assert any("Manifold was closed before it was sent" in x for x in rig.log())
    assert not any("reattached" in x for x in rig.log())
    d._dispatch_once()                          # at once, not in half a minute
    task = await ended(rig)
    assert (task["status"], task["error"]) == ("succeeded", None), rig.log()
    assert started(rig.box) == 1


async def test_a_job_that_was_sent_when_manifold_was_closed_is_not_sent_again(rig):   # noqa: F811
    """Its machine knows nothing of it any more, and nobody knows what it did."""
    d = await rig.backend()
    rig.queue.mark_running(rig.task_id, "i-1")
    for kind in ("launched", "started"):
        rig.db.record_task_event(rig.task_id, kind)
    await closed(rig, d)
    await picked_up(rig)
    task = rig.task()
    assert task["status"] == "failed" and "result unknown" in task["error"]


async def test_a_job_that_runs_there_is_left_alone_whatever_the_record_says(rig):     # noqa: F811
    """A power cut can lose the last line of the record."""
    d = await rig.backend()
    rig.box.pull()
    run = await rig.start(d)
    rig.db._execute("DELETE FROM task_events WHERE kind = 'started'")
    run.cancel()
    await asyncio.gather(run, return_exceptions=True)
    rig.queue.mark_running(rig.task_id, "i-1")
    rig.box.end(0)
    await closed(rig, d)
    d = await picked_up(rig)
    assert rig.task_id in d._not_sent
    assert rig.task()["status"] == "succeeded", rig.log()
    assert started(rig.box) == 1


async def test_a_cluster_group_ends_as_a_whole(tmp_path):
    """Its other members have started, and only a whole group is started."""
    h = Harness(tmp_path)
    cluster = await ready_cluster(h.orch)
    head, worker = (await h.submit(cluster["id"], template="deepspeed-cluster",
                                   shared={}))["tasks"]
    for task in (head, worker):
        h.queue.mark_running(task["id"], task["target_instance_id"])
    iid = head["target_instance_id"]
    h.dispatcher._put_back(head["id"], iid, h.orch.connections[iid], NothingSent("gone"))
    async with asyncio.timeout(PATIENCE_SECONDS):
        await asyncio.gather(*list(h.dispatcher._background))
    assert h.queue.get(head["id"])["error"].endswith("did not take the job (gone), so nothing ran")
    assert h.queue.get(worker["id"])["status"] != "queued"
    await h.orch.shutdown()
