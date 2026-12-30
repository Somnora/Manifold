"""Phase 110: the provisioning gate - "SSH answers" is not "the box works".

THE COMPLAINT, from a real GCP T4 on 2026-08-17. The launch reported
settled=true, phase="ready", "SSH is up; the instance is ready" 36 seconds
in. The first command against it failed with "no connected instance"; the
launch bootstrap fired minutes before /workspace/ephemeral existed, exited 1
with three "No such file or directory" errors, and its exactly-once marker
then correctly prevented the retry that would have saved it; and no template
job could run at all, because the SSH session had been established before
cloud-init added ubuntu to the docker group and POSIX supplementary groups
are fixed for the life of a session.

On Lambda "the provider says active" and "the machine is provisioned" very
nearly coincide. On a stock-Ubuntu GCE image they are six minutes apart:
RUNNING at ~36s, sshd at ~90s, cloud-init done (NVIDIA driver built, Docker,
the NVIDIA runtime, the sidecar) at ~7 minutes.

So the launch row stays 'booting' until the box says its own setup finished.
These tests are mostly about the four things that are easy to get wrong:
promoting on evidence rather than on a connection existing, never waiting
forever on a machine that bills by the second, never destroying a box to
tidy up a status field, and never overwriting a terminate that landed while
we were asking.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app import bootstrap as boot
from app.cloud_init import BOOT_TIMES_PROBE, SETUP_STEP_PROBE, describe_boot
from app.config import LaunchPolicy
from app.connections import ConnectionState, MockSSHConnection
from app.db import utcnow
from app.dispatcher import Dispatcher
from app.lambda_api import InstanceInfo, MockLambdaClient
from app.orchestrator import (
    CLOUD_INIT_DONE_PROBE,
    DOCKER_ACCESS_PROBE,
    INIT_MARKER_PROBE,
    Orchestrator,
    launch_progress,
)
from app.task_queue import SQLiteTaskQueue
from tests.conftest import make_settings, wait_for_launch_status
from tests.test_idle_matrix import Harness
from tests.test_launch import wait_for_connection

SCRIPT = "pip install -r ~/repo/requirements.txt\n"


# -- the box, and a session that can say no --------------------------------------


class Box:
    """What the instance would answer about itself. Mutable mid-test: a real
    box finishes provisioning while we are watching."""

    def __init__(self, *, init_done=False, cloud_init_done=False,
                 docker_ok=True, boot_times="", python=True, step=""):
        self.python = python                    # it can run our program
        self.step = step                        # the answer to SETUP_STEP_PROBE
        self.boot_times = boot_times            # the answer to BOOT_TIMES_PROBE
        self.init_done = init_done              # /var/lib/manifold/init-done
        self.cloud_init_done = cloud_init_done  # cloud-init's own marker
        self.docker_ok = docker_ok              # this session can use docker


class ScriptedSSH(MockSSHConnection):
    """MockSSHConnection.run returns exit 0 for EVERY command, so a gate that
    asks `test -f /var/lib/manifold/init-done` over it passes instantly and
    proves nothing. This answers the three probes from the Box and leaves
    every other command to the mock."""

    def __init__(self, box: Box):
        super().__init__()
        self.box = box

    def _probe_code(self, command: str) -> int | None:
        if command == INIT_MARKER_PROBE:
            return 0 if self.box.init_done else 1
        if command == CLOUD_INIT_DONE_PROBE:
            return 0 if self.box.cloud_init_done else 1
        if command == DOCKER_ACCESS_PROBE:
            return 0 if self.box.docker_ok else 1
        return None

    async def run(self, command: str):
        code = self._probe_code(command)
        said = ""
        if command == BOOT_TIMES_PROBE:
            if self.box.boot_times is None:
                raise ConnectionError("the link broke")
            code, said = 0, self.box.boot_times
        if command == SETUP_STEP_PROBE:
            code, said = 0, self.box.step
        if command.startswith("python3 -c"):
            code, said = (0, '{"answer": {"gpus": []}}') if self.box.python else (127, "")
        if code is None:
            return await super().run(command)
        self.commands.append(command)

        class _Result:
            exit_status = code
            stdout = said
            stderr = "bash: line 1: python3: command not found\n" if code == 127 else ""

        return _Result()


class Gate:
    """One booting launch, its instance, and a real supervised connection.

    A real ManagedConnection and not a stub: the redial the gate can order
    is only meaningful if the supervisor behind it actually re-dials.
    """

    def __init__(self, tmp_path, db, box, *, provisioning_timeout=600.0,
                 bootstrap=None):
        self.box = box
        self.db = db
        self.sessions: list[ScriptedSSH] = []
        self.settings = make_settings(
            tmp_path,
            launch=LaunchPolicy(boot_timeout_seconds=5, boot_poll_seconds=0,
                                provisioning_timeout_seconds=provisioning_timeout),
        )
        self.client = MockLambdaClient()
        self.instance_id = "i-gce"
        self.instance = InstanceInfo(
            id=self.instance_id, name="manifold-gce", status="active",
            ip="203.0.113.9", region="us-east-1",
            instance_type="gpu_1x_a10", hourly_rate_cents=129,
        )
        self.client.instances[self.instance_id] = self.instance
        self.orch = Orchestrator(self.settings, self.client, db,
                                 connect_fn=self._connect_fn)
        self.launch_id = db.create_launch(
            requested_type="gpu_1x_a10", region="us-east-1",
            filesystem="manifold-data", connection_mode="direct-ssh",
            hourly_rate_cents=129, bootstrap=bootstrap)
        db.update_launch(self.launch_id, status="booting",
                         lambda_instance_id=self.instance_id,
                         launched_type="gpu_1x_a10", launched_at=utcnow())

    def _connect_fn(self, host):
        async def _dial():
            session = ScriptedSSH(self.box)
            self.sessions.append(session)
            return session
        return _dial

    async def connect(self) -> "Gate":
        self.orch._open_connection("direct-ssh", self.instance)
        self.conn = await wait_for_connection(self.orch, self.instance_id)
        return self

    async def sweep(self) -> None:
        """One pass of the gate, exactly as the telemetry tick calls it."""
        await self.orch.sweep_provisioning(self.instance_id, self.conn)

    def launch(self) -> dict:
        return self.db.get_launch(self.launch_id)

    def audits(self, action: str) -> list[dict]:
        return [a for a in self.db.list_audit(limit=200)
                if a["action"] == action]


async def open_gate(tmp_path, db, box, **kwargs) -> Gate:
    return await Gate(tmp_path, db, box, **kwargs).connect()


async def wait_for(predicate, *, timeout=2.0, message="condition") -> None:
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"timed out waiting for {message}")


# -- what the gate waits for ------------------------------------------------------


async def test_ssh_answering_is_not_promoted_to_ready(tmp_path, db):
    """THE defect. conn.start() is asynchronous and the launch used to be
    stamped active on the next line - which on GCE meant "ready" six minutes
    before a single job could run."""
    gate = await open_gate(tmp_path, db, Box(init_done=False))

    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "booting"
    assert launch["active_at"] is None
    # But the moment SSH answered IS recorded: it anchors the budget, and it
    # is the one thing this pass learned.
    assert launch["connected_at"] is not None


async def test_the_init_signal_is_what_promotes_it(tmp_path, db):
    box = Box(init_done=False)
    gate = await open_gate(tmp_path, db, box)
    await gate.sweep()
    assert gate.launch()["status"] == "booting"

    box.init_done = True                    # cloud-init reached its last line
    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "active"
    assert launch["active_at"] is not None
    assert launch["error"] is None


async def test_connected_at_is_stamped_once_not_on_every_pass(tmp_path, db):
    """It is an anchor, not a heartbeat: re-stamping it would hand a stuck
    box a fresh budget on every tick and the deadline would never arrive."""
    gate = await open_gate(tmp_path, db, Box())
    await gate.sweep()
    first = gate.launch()["connected_at"]

    await gate.sweep()

    assert gate.launch()["connected_at"] == first


async def test_an_adopted_box_has_no_row_and_is_never_gated(tmp_path, db):
    """Exempt by construction, not by a special case: the sweep's first
    question finds no launch and stops. (The row is pointed elsewhere
    before the connection opens: since review round six every connect
    stamps the row that names the box, and an adopted box has none.)"""
    gate = Gate(tmp_path, db, Box())
    gate.db.update_launch(gate.launch_id, lambda_instance_id="i-somebody-elses")
    await gate.connect()

    await gate.sweep()

    assert gate.launch()["status"] == "booting"
    assert gate.launch()["connected_at"] is None


# -- never wait forever, never destroy the box ------------------------------------


async def test_the_budget_fails_the_launch_and_leaves_the_box_running(
        tmp_path, db):
    """A zero budget is "the deadline is already past" without a sleep.

    The instance is NOT terminated, and that is the whole point: a box whose
    sidecar never came up is a box a rescue cannot save anything from, so
    destroying it here would destroy data to tidy up a status field. The
    copy says the money is still running, because it is.
    """
    gate = await open_gate(tmp_path, db, Box(), provisioning_timeout=0.0)

    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "failed"
    assert "still be running and cost money" in launch["error"]
    assert gate.client.instances[gate.instance_id].status == "active"
    assert gate.instance_id in gate.orch.connections
    assert len(gate.audits("provisioning_timeout")) == 1


async def test_a_connection_that_drops_after_answering_once_still_ages_out(
        tmp_path, db):
    """THE HOLE the budget had. `_await_provisioning`'s own bound fires only
    while connected_at is NULL, and the gate returned on a non-CONNECTED
    connection BEFORE it looked at the budget at all - so a box that answered
    SSH once and then lost the link had a supervisor retrying forever, a row
    stuck in 'booting' with no provisioning_timeout ever written, and a card
    counting up past its own budget. The idle sweep skips 'booting', so
    nothing else would ever mention the money.

    The budget is anchored in the ROW - hence a connected_at written long
    ago rather than a zero timeout here - so the gate can spend it with no
    session at all, and a backend restart resumes the same deadline instead
    of granting a fresh one.
    """
    gate = await open_gate(tmp_path, db, Box(), provisioning_timeout=600.0)
    gate.db.update_launch(gate.launch_id,
                          connected_at="2020-01-01T00:00:00+00:00")
    gate.conn.state = ConnectionState.RECONNECTING

    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "failed"
    assert "answered SSH and then stopped answering" in launch["error"]
    assert "reconnecting" in launch["error"]
    assert "still be running and cost money" in launch["error"]
    assert len(gate.audits("provisioning_timeout")) >= 1
    # Never destroyed to tidy up a status field.
    assert gate.client.instances[gate.instance_id].status == "active"


async def test_a_dropped_connection_inside_the_budget_keeps_waiting(
        tmp_path, db):
    """A reconnect is normal - sshd restarts, the network blips - so the
    ageing-out only happens once the budget is genuinely spent."""
    gate = await open_gate(tmp_path, db, Box(), provisioning_timeout=600.0)
    await gate.sweep()
    gate.conn.state = ConnectionState.RECONNECTING

    await gate.sweep()

    assert gate.launch()["status"] == "booting"
    assert gate.audits("provisioning_timeout") == []


async def test_a_box_that_stops_answering_mid_question_says_that(tmp_path, db):
    """`signal == "unknown"` is deliberately distinct from "pending" - "we
    could not ask" and "we asked and it said not yet" are different answers -
    and both were closing the launch with the same sentence, which sent the
    reader to an init log that may have nothing to say about it."""
    gate = await open_gate(tmp_path, db, Box(), provisioning_timeout=0.0)

    class Mute(ScriptedSSH):
        async def run(self, command):
            raise ConnectionError("session went away mid-question")

    gate.conn._conn = Mute(gate.box)

    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "failed"
    assert "the connection broke at each question" in launch["error"]
    assert "manifold-init.log" not in launch["error"]


async def test_a_box_that_is_still_installing_says_where_to_look(tmp_path, db):
    """The other half: "pending" is the box answering, and its answer has a
    place to go and read."""
    gate = await open_gate(tmp_path, db, Box(), provisioning_timeout=0.0)

    await gate.sweep()

    assert "was not set up within" in gate.launch()["error"]
    assert "/var/log/manifold-init.log" in gate.launch()["error"]


def test_the_telemetry_tick_gates_a_disconnected_box_too(client, db):
    """The wiring pin for the half above: the tick used to `continue` on any
    non-CONNECTED connection before the gate ran, which is exactly the state
    a launch has to age out in. The gate reads the row, so it needs no
    session - everything BELOW it in the tick still requires one."""
    resp = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"})
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    instance_id = launch["lambda_instance_id"]
    orch = client.app.state.orchestrator
    db.update_launch(launch["id"], status="booting", active_at=None,
                     connected_at="2020-01-01T00:00:00+00:00")
    orch.connections[instance_id].state = ConnectionState.RECONNECTING
    orch.awake._since -= 3600                    # the app was up all the time

    client.portal.call(client.app.state.dispatcher._sample_telemetry_once)

    closed = db.get_launch(launch["id"])
    assert closed["status"] == "failed"
    assert "stopped answering" in closed["error"]


async def test_cloud_init_finished_without_our_marker_promotes_with_a_warning(
        tmp_path, db):
    """The fallback. cloud-init has stopped, so our marker is never going to
    appear - and waiting out the budget on a box that is as done as it will
    ever be costs money for nothing. It goes active carrying the failure."""
    gate = await open_gate(tmp_path, db,
                           Box(init_done=False, cloud_init_done=True))

    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "active"
    assert "did not complete" in launch["error"]
    assert len(gate.audits("provisioning_incomplete")) == 1


class Bell:
    def __init__(self):
        self.rung = []

    def notify(self, kind, title, body="", **_more):
        self.rung.append((kind, title, body))


STOPPED = "at=docker\nsaid=E: Could not get lock /var/lib/apt/lists/lock\n"


async def test_a_setup_that_stopped_is_said_wherever_somebody_looks(tmp_path, db):
    """The machine was announced as "Set up and ready to use", and neither its
    card nor the bell knew better (Phase 267)."""
    box = Box(cloud_init_done=True, step=STOPPED)
    gate = await open_gate(tmp_path, db, box)
    gate.orch.notifier = bell = Bell()
    await gate.sweep()
    problem = gate.launch()["error"]
    assert problem.startswith(
        "Manifold's setup of this machine did not complete. It stopped at: docker "
        "(E: Could not get lock /var/lib/apt/lists/lock). The driver, Docker or ")
    said = launch_progress(gate.launch(), 5.0, utcnow())
    assert (said["phase"], said["settled"]) == ("setup_incomplete", True)
    assert "stopped at: docker" in said["phase_detail"]
    assert gate.orch._fleet_row(gate.instance, {})["setup_problem"] == problem
    [(kind, title, body)] = bell.rung
    assert (kind, title) == ("setup_incomplete", "gpu_1x_a10 is not ready to use")
    assert problem.rstrip(".") in body and "costs money until it is ended" in body
    await gate.sweep()
    assert len(bell.rung) == 1 and gate.launch()["error"] == problem

    box.init_done = True                    # somebody finished it by hand
    await gate.sweep()
    assert gate.launch()["error"] is None and gate.audits("setup_finished_late")
    assert gate.orch._fleet_row(gate.instance, {})["setup_problem"] is None
    assert launch_progress(gate.launch(), 5.0, utcnow())["phase"] == "ready"


async def test_a_machine_that_says_nothing_about_its_setup(tmp_path, db):
    gate = await open_gate(tmp_path, db, Box(cloud_init_done=True))
    await gate.sweep()
    assert gate.launch()["error"].startswith(
        "Manifold's setup of this machine did not complete. The driver, ")


async def test_a_volume_that_was_not_mounted_is_not_forgotten(tmp_path, db):
    """The setup reached its end, which says nothing about the volume."""
    gate = await open_gate(tmp_path, db, Box(init_done=True))
    db._execute("UPDATE launches SET provider = 'gcp' WHERE id = ?", (gate.launch_id,))
    db.update_launch(gate.launch_id, status="active", error="its volume is not mounted")
    await gate.sweep()
    assert gate.launch()["error"] == "its volume is not mounted"


async def test_a_setup_that_takes_too_long_says_where_it_is_and_rings(tmp_path, db):
    gate = await open_gate(tmp_path, db, Box(step="at=driver\nsaid=\n"),
                           provisioning_timeout=0.0)
    gate.orch.notifier = bell = Bell()
    await gate.sweep()
    launch = gate.launch()
    assert launch["status"] == "failed"
    assert ". It got as far as: driver; it may still be running" in launch["error"]
    [(kind, _title, body)] = bell.rung
    assert kind == "setup_incomplete" and body.startswith("The machine answered SSH")
    assert body.endswith("It got as far as: driver. It costs money until it is ended.")


def _on_shadeform(gate: "Gate") -> None:
    """Make the gate's launch a Shadeform one: Manifold's boot script is
    run there by Shadeform's own startup service, not by cloud-init."""
    from app.providers import MockShadeformProvider
    gate.orch.providers.register("shadeform", MockShadeformProvider())
    gate.db._execute("UPDATE launches SET provider = 'shadeform' "
                     "WHERE id = ?", (gate.launch_id,))


async def test_where_cloud_init_does_not_run_the_script_only_the_marker_counts(
        tmp_path, db):
    """Review, round two. On Shadeform the image's own cloud-init writes
    boot-finished on its own schedule, which says nothing about Manifold's
    script (it may still be installing the driver, or may have died at its
    first line). The fallback above promoted every such box to active on
    the first tick SSH answered. There, only the marker counts."""
    box = Box(init_done=False, cloud_init_done=True)
    gate = await open_gate(tmp_path, db, box)
    _on_shadeform(gate)

    await gate.sweep()
    assert gate.launch()["status"] == "booting"
    assert gate.audits("provisioning_incomplete") == []

    box.init_done = True                     # the script reached its end
    await gate.sweep()
    launch = gate.launch()
    assert launch["status"] == "active"
    assert launch["error"] is None


async def test_where_cloud_init_does_not_run_the_script_a_missing_marker_fails(
        tmp_path, db):
    """And a script that never writes the marker (it stopped at a chown
    for the wrong login user, say) runs into the budget and fails the
    launch, leaving the box alone: the safe failure the boot script's
    docstring promises, which the fallback used to turn into "active"."""
    box = Box(init_done=False, cloud_init_done=True)
    gate = await open_gate(tmp_path, db, box)
    _on_shadeform(gate)
    gate.db.update_launch(gate.launch_id,
                          connected_at="2020-01-01T00:00:00+00:00")

    await gate.sweep()
    launch = gate.launch()
    assert launch["status"] == "failed"
    assert "was not set up within" in launch["error"]
    assert gate.client.instances[gate.instance_id].status == "active"


async def test_a_terminate_landing_mid_provision_is_not_resurrected(tmp_path,
                                                                    db):
    """The gate asks the box questions over SSH, which takes time, and a user
    can hit Terminate inside that window. Promoting on a stale read would
    put an 'active' row on a destroyed instance."""
    box = Box(init_done=True)
    gate = await open_gate(tmp_path, db, box)

    terminated_at = utcnow()

    class Racing(ScriptedSSH):
        async def run(self, command):
            if command == DOCKER_ACCESS_PROBE:
                gate.db.update_launch(gate.launch_id, status="terminated",
                                      terminated_at=terminated_at)
            return await super().run(command)

    gate.conn._conn = Racing(box)

    await gate.sweep()

    launch = gate.launch()
    assert launch["status"] == "terminated"
    assert launch["active_at"] is None


# -- the docker socket, and the one redial ----------------------------------------


async def test_a_session_locked_out_of_docker_is_redialled_exactly_once(
        tmp_path, db):
    """Supplementary groups are fixed when a session is established, so a
    connection opened before cloud-init ran `usermod -aG docker ubuntu` can
    never reach the socket. The fix is a new session - not a new connection
    object, which would leak a supervisor that redials forever."""
    gate = await open_gate(tmp_path, db, Box(init_done=True, docker_ok=False))
    first_session = gate.conn._conn
    assert len(gate.sessions) == 1

    await gate.sweep()

    assert gate.launch()["status"] == "active"      # promoted all the same
    assert len(gate.audits("connection_redialled")) == 1
    # The supervisor dialled again on its own...
    await wait_for(lambda: len(gate.sessions) == 2, message="the redial")
    await wait_for_connection(gate.orch, gate.instance_id)
    assert gate.conn._conn is not first_session
    # ...and everything above the session survived: same object, same entry.
    assert gate.orch.connections[gate.instance_id] is gate.conn
    assert gate.conn.state == ConnectionState.CONNECTED

    # And it is ONE redial, not one per tick: the row is active now, so the
    # gate no longer looks at this box at all.
    await gate.sweep()
    assert len(gate.audits("connection_redialled")) == 1


async def test_a_launch_is_active_when_its_new_session_is_there(tmp_path, db):
    """Whoever waited for "active" sends the first command at once. It went
    into the closed session, and the audit log said that the new machine does
    not answer, which was not so (Phase 434)."""
    gate = await open_gate(tmp_path, db, Box(
        init_done=True, docker_ok=False, boot_times=BOOTED))
    states = []
    write = db.update_launch

    def watched(launch_id, **fields):
        if fields.get("status") == "active":
            states.append((len(gate.sessions), gate.conn.state))
        return write(launch_id, **fields)
    db.update_launch = watched

    await gate.sweep()

    assert states == [(2, ConnectionState.CONNECTED)]
    assert gate.audits("sidecar_silent") == []
    assert len(gate.audits("boot_times")) == 1


async def test_a_session_that_does_not_come_back_does_not_hold_the_launch(
        tmp_path, db, monkeypatch):
    monkeypatch.setattr("app.orchestrator.REDIAL_SECONDS", 1)
    gate = await open_gate(tmp_path, db, Box(init_done=True, docker_ok=False))

    async def gone():
        raise OSError("no route to host")
    gate.conn._connect_fn = gone

    await gate.sweep()

    assert gate.launch()["status"] == "active"
    assert gate.conn.state == ConnectionState.RECONNECTING


async def test_a_session_that_can_reach_docker_is_left_alone(tmp_path, db):
    """A redial destroys every channel on the connection - an open terminal,
    a streaming job. It is paid for on evidence only."""
    gate = await open_gate(tmp_path, db, Box(init_done=True, docker_ok=True))

    await gate.sweep()

    assert gate.launch()["status"] == "active"
    assert gate.audits("connection_redialled") == []
    assert len(gate.sessions) == 1


def test_the_probes_ask_the_questions_they_claim_to():
    """These three strings run on someone's paid GPU, and two of them decide
    whether a launch fails or a session is dropped. Pin their shape.

    The docker probe is fail-open by construction - the same rule the GPU
    preflight uses - because there is nothing a fresh session could fix on a
    box that has no docker socket at all. The init marker is the DURABLE
    path: /var/run is tmpfs, and a driver-upgrade reboot would erase a
    marker there while cloud-init's per-instance stage never runs again.
    """
    assert INIT_MARKER_PROBE == "test -f /var/lib/manifold/init-done"
    assert "/var/run/" not in INIT_MARKER_PROBE
    assert DOCKER_ACCESS_PROBE.startswith("test ! -e /var/run/docker.sock ||")


# -- the launch pipeline drives the same gate --------------------------------------


async def test_a_launch_settles_only_when_its_box_is_provisioned(tmp_path, db):
    """End to end through request_launch: the pipeline no longer stamps
    active, so a launch whose box is still installing stays 'booting' - and
    finishes on its own the moment the marker appears."""
    box = Box(init_done=False)
    settings = make_settings(
        tmp_path,
        launch=LaunchPolicy(boot_timeout_seconds=5, boot_poll_seconds=0.01,
                            provisioning_timeout_seconds=600.0),
    )
    sessions: list[ScriptedSSH] = []

    def connect_fn(host):
        async def _dial():
            session = ScriptedSSH(box)
            sessions.append(session)
            return session
        return _dial

    orch = Orchestrator(settings, MockLambdaClient(), db,
                        connect_fn=connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data")

    # Long enough for the boot wait and several gate passes.
    await asyncio.sleep(0.3)
    assert db.get_launch(launch["id"])["status"] == "booting"
    assert db.get_launch(launch["id"])["connected_at"] is not None

    box.init_done = True
    settled = await orch.wait_for_launch(launch["id"], timeout=3.0)
    assert settled["status"] == "active"
    assert settled["active_at"] is not None
    await orch.shutdown()


async def test_a_box_that_never_answers_ssh_does_not_sit_in_booting(tmp_path,
                                                                    db):
    """The gate's budget is anchored at connected_at, and a box whose sshd
    never answers never earns one - so the wait for the FIRST connection is
    bounded on its own. Otherwise the row would sit in 'booting' forever
    while the instance billed, which is the failure the gate was written to
    prevent, wearing a different hat.

    The connection is deliberately NOT torn down: if sshd does turn up
    later, the supervisor is still dialling and the reconcile sweep repairs
    the row from the live instance. Failing a row destroys nothing.
    """
    settings = make_settings(
        tmp_path,
        launch=LaunchPolicy(boot_timeout_seconds=5, boot_poll_seconds=0.01,
                            provisioning_timeout_seconds=0.05),
    )

    def refusing_connect_fn(host):
        async def _dial():
            raise ConnectionError("connection refused")
        return _dial

    orch = Orchestrator(settings, MockLambdaClient(), db,
                        connect_fn=refusing_connect_fn)
    launch = await orch.request_launch(
        instance_type="gpu_1x_a10", region="us-east-1",
        filesystem="manifold-data")

    settled = await orch.wait_for_launch(launch["id"], timeout=5.0)
    assert settled["status"] == "failed"
    assert "did not accept an SSH connection" in settled["error"]
    assert "still be running and cost money" in settled["error"]
    assert settled["connected_at"] is None
    assert settled["ssh_unanswered_at"] is not None
    await orch.shutdown()


def test_the_telemetry_tick_runs_the_gate_too(client):
    """The wiring pin, and the half the launch task cannot cover: a launch
    whose waiter died with the old process (a --reload restart mid-boot)
    still gets promoted, because the same gate rides the telemetry loop
    beside the bootstrap sweep. The row is the state, so there is nothing to
    hand over."""
    resp = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"})
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    db = client.app.state.orchestrator.db
    db.update_launch(launch["id"], status="booting", active_at=None)

    client.portal.call(client.app.state.dispatcher._sample_telemetry_once)

    promoted = db.get_launch(launch["id"])
    assert promoted["status"] == "active"
    assert promoted["active_at"] is not None


# -- the bootstrap asks the same question ------------------------------------------


async def test_the_bootstrap_waits_for_the_init_signal_itself(tmp_path, db):
    """It does NOT rely on the gate having made this true. Orphan repair
    flips a failed row to active whenever the instance is alive, which mints
    an active row that passed no gate - and a bootstrap started on a
    half-provisioned box burns its one exactly-once marker on a machine
    where /workspace/ephemeral does not exist yet."""
    box = Box(init_done=False)
    gate = await open_gate(tmp_path, db, box, bootstrap=SCRIPT)
    gate.db.update_launch(gate.launch_id, status="active", active_at=utcnow())
    dispatcher = Dispatcher(gate.settings, gate.orch, SQLiteTaskQueue(db), {},
                            db, MockLambdaClient())

    await dispatcher._sweep_bootstrap(gate.instance_id, gate.conn)
    assert db.find_detached_by_note(boot.note_for(gate.launch_id)) is None

    box.init_done = True
    await dispatcher._sweep_bootstrap(gate.instance_id, gate.conn)
    assert db.find_detached_by_note(boot.note_for(gate.launch_id)) is not None


# -- the idle sweep keeps its hands off --------------------------------------------


@pytest.fixture
def harness(tmp_path, db):
    return Harness(tmp_path, db)


async def test_the_idle_sweep_leaves_a_provisioning_box_alone(harness):
    """A launch may carry an idle timeout as short as 300s, and a GCE
    provision takes ~7 minutes. The box is CONNECTED and doing nothing
    Manifold can see, so before this it was a textbook reap - of a machine
    mid-setup, with nothing rescuable because its sidecar is not up."""
    launch_id = harness.add_instance("i-prov")       # idle past its window
    harness.db.update_launch(launch_id, status="booting")

    await harness.dispatcher._check_idle()

    assert harness.terminated == []
    status = harness.dispatcher.activity_status("i-prov")
    assert status["state"] == "booting"
    assert status["busy"] is True
    assert "its setup still runs" in status["reason"]

    # Ready, and the sweep has not come round again: up to a minute long the
    # machine went on saying that its setup runs, to agents too (Phase 532).
    harness.db.update_launch(launch_id, status="active")
    status = harness.dispatcher.activity_status("i-prov", harness.db.get_launch(launch_id))
    assert (status["state"], status["busy"], status["age_seconds"]) == ("unknown", None, None)
    assert "its setup is done" in status["reason"]
    harness.dispatcher.touch_activity("i-prov")
    await harness.dispatcher._check_idle()
    assert harness.dispatcher.activity_status(
        "i-prov", harness.db.get_launch(launch_id))["state"] == "idle_countdown"


async def test_two_sweeps_at_once_redial_only_once(tmp_path, db):
    """Two callers drive this gate - the launch tail's fast-path loop and
    the telemetry tick - and it awaits several SSH probes, so they interleave
    at every one of them. Unguarded, both read the row as still booting, both
    find the session locked out of docker, and the SECOND redial drops the
    session the first one just rebuilt.
    """
    gate = await open_gate(tmp_path, db, Box(init_done=True, docker_ok=False))

    await asyncio.gather(gate.sweep(), gate.sweep())

    assert len(gate.audits("connection_redialled")) == 1
    assert gate.launch()["status"] == "active"


# -- where the boot time went (Phase 147) -------------------------------------

BOOTED = ("1000 driver\n1002 docker\n1062 docker test\n1182 workspace\n1212 claude\n"
          "1236 end\n1536 now 660\n")


async def test_the_audit_log_says_where_the_boot_time_went(tmp_path, db):
    gate = await Gate(tmp_path, db, Box(init_done=True, boot_times=BOOTED)).connect()
    db.update_launch(gate.launch_id, launched_at=(
        datetime.now(timezone.utc) - timedelta(minutes=12)).isoformat())
    await gate.sweep()
    await gate.sweep()
    [row] = [r for r in db.list_audit(limit=50) if r["action"] == "boot_times"]
    assert row["detail"] == (
        "i-gce: first connection 12.0 min after the launch. The machine started "
        "after 1.0 min; Manifold's setup ran from 3.1 to 7.0 min (driver 2 s, "
        "docker 60 s, docker test 120 s, workspace 30 s, claude 24 s)")


@pytest.mark.parametrize("said", [None, "", "1000 now 5\n", "what\n"])
async def test_a_launch_does_not_need_to_know_its_boot_times(tmp_path, db, said):
    gate = await Gate(tmp_path, db, Box(init_done=True, boot_times=said)).connect()
    await gate.sweep()
    assert gate.launch()["status"] == "active"
    assert "boot_times" not in [r["action"] for r in db.list_audit(limit=50)]


async def test_and_what_its_cloud_said_of_it_meanwhile(tmp_path, db):
    """Connecting before "active" would win a minute, if the cloud gives the
    address before it (Phase 147 left that open)."""
    gate = Gate(tmp_path, db, Box(init_done=True, boot_times=BOOTED))
    gate.instance.status, gate.instance.ip = "booting", None
    began = datetime.now(timezone.utc) - timedelta(minutes=12)
    db.update_launch(gate.launch_id, launched_at=began.isoformat())
    told = []

    async def as_time_goes_by(instance_id):
        told.append(len(told))
        if len(told) == 2:
            gate.instance.ip = "203.0.113.9"
        if len(told) == 3:
            gate.instance.status = "active"
        return gate.instance

    gate.client.get_instance = as_time_goes_by
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.orchestrator.utcnow", lambda: (
            began + timedelta(minutes=9 if len(told) < 3 else 11)).isoformat())
        found = await gate.orch._wait_until_active(
            SimpleNamespace(launch_id=gate.launch_id), gate.instance_id)
    assert found.ip == "203.0.113.9"
    await gate.connect()
    await gate.sweep()
    await gate.sweep()
    [row] = [r for r in db.list_audit(limit=50) if r["action"] == "boot_times"]
    assert row["detail"].endswith(
        "claude 24 s); its cloud gave its address after 9.0 min; "
        "its cloud called it active after 11.0 min")
    assert not gate.orch._cloud_said


def test_boot_times_that_make_no_sense_are_not_told():
    def told(answer):
        return describe_boot(answer, until_answer=720, until_connected=720)
    assert told(BOOTED).startswith("first connection 12.0 min")
    assert told(BOOTED.replace("1062 docker test", "9000 docker test")) is None
    assert told(BOOTED.replace("1536 now 660", "1100 now 660")) is None
    assert told(BOOTED.replace("now 660", "now")) is None
    stopped = told(BOOTED.replace("1212 claude\n1236 end\n", ""))
    assert stopped.endswith(
        "Manifold's setup began after 3.1 min and did not get past: workspace")


# -- a machine that is ready and does not answer (Phase 149, 154) -------------


async def test_the_audit_log_says_why_a_machine_does_not_answer(tmp_path, db):
    gate = await Gate(tmp_path, db, Box(init_done=True, python=False)).connect()
    await gate.sweep()
    await gate.sweep()
    [detail] = [r["detail"] for r in gate.audits("sidecar_silent")]
    assert detail.startswith("i-gce: the machine is ready and does not answer Manifold's "
                             "questions, so there is no file browser: ")
    assert detail.endswith("bash: line 1: python3: command not found")
    assert gate.launch()["status"] == "active"


async def test_a_machine_that_answers_is_no_news(tmp_path, db):
    gate = await Gate(tmp_path, db, Box(init_done=True)).connect()
    await gate.sweep()
    assert gate.launch()["status"] == "active" and gate.audits("sidecar_silent") == []
