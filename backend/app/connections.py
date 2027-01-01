"""Instance connectivity.

One managed SSH connection per instance carries everything: shell sessions,
port forwards, task push, rsync. The backend is always the SSH client.

Two layers, deliberately separated:

- ConnectionManager: decides WHERE to dial. This is the only thing that
  differs between direct-ssh (public IP) and tailscale (tailnet IP) modes.
  Everything above the dial is byte-identical.
- ManagedConnection: owns one asyncssh connection to one host, supervises it,
  and reconnects with exponential backoff when it drops. Exposes a state
  machine the dashboard renders on the instance card.

For tests, ManagedConnection accepts an injected `connect_fn` (anything that
returns an object with run/close/wait_closed) and an injected `sleep`, so
reconnect behavior is testable without a network or real clock.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import enum
import fnmatch
import json
import logging
import os
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Awaitable, Callable

import asyncssh
import httpx

from .config import SSHSettings
from .data_safety import (
    copied_by,
    HOME_FILES_NAMED,
    HOME_PATTERNS,
    look_in_home_command,
    readable,
    shell_word,
)
from .disk import replace_file
from .lambda_api import InstanceInfo
from .ssh_keys import files_to_try

CONNECTION_MODES = ("direct-ssh", "tailscale")

# Sentinel for ManagedConnection.run(timeout=...): "use the configured
# default". Distinct from None, which means "no timeout, wait forever".
_USE_DEFAULT_TIMEOUT = object()


def link_is_gone(exc: BaseException) -> bool:
    """Whether this is the connection's fault and not the machine's answer."""
    return isinstance(exc, (ConnectionError, asyncssh.DisconnectError,
                            asyncssh.ChannelOpenError, asyncssh.SFTPNoConnection,
                            asyncssh.SFTPConnectionLost))


def _as_sent(path: str) -> str | bytes:
    """asyncssh sends a name as UTF-8, or the bytes that it is given."""
    return path if readable(path) == path else path.encode("utf-8", "surrogateescape")


# Reads a part of a file (to its end when the length is -1), run by sudo for a
# file that the login user may not read. A link in a job's folder can lead
# anywhere, so the system's own files are not among them.
_READ = """
import os, sys
path, offset, left = os.path.realpath(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
if path.split("/")[1] in "bin boot dev etc lib lib64 proc root run sbin sys usr var".split():
    sys.exit(path + " belongs to the system")
with open(path, "rb") as source:
    source.seek(offset)
    while left:
        block = source.read(1048576 if left < 0 else min(left, 1048576))
        if not block:
            break
        sys.stdout.buffer.write(block)
        left -= len(block) if left > 0 else 0
"""


class CommandTimeout(ConnectionError):
    """A command outlived the time its caller gave it. The connection is
    fine as far as anyone knows, and the command may still be running."""


class ConnectionState(str, enum.Enum):
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    DISCONNECTED = "disconnected"   # deliberately closed
    FAILED = "failed"


@dataclass
class NoConnection:
    """Stands in for the connection of a running machine that has none, for
    whoever asks how long it has not answered and why (Phase 271; see
    Orchestrator.without_a_connection)."""
    last_error: str = ""
    state: ConnectionState = ConnectionState.DISCONNECTED
    no_answer_since: float = field(default_factory=time.monotonic)
    restart_asked_at: str | None = None
    was_up: bool = False


class ConnectionManager(abc.ABC):
    """Chooses the address to dial for an instance. The mode swap point —
    no business logic lives here, and nothing else may branch on mode."""

    mode: str

    @abc.abstractmethod
    def dial_target(self, instance: InstanceInfo) -> str:
        """Return the host/IP the managed SSH connection should dial."""

    def dial_login(self, instance: InstanceInfo) -> tuple[str | None, int | None]:
        """(user, port) to dial with, each None when the cloud did not say.

        Part of the dial target, like the host (Phase 117): some clouds
        log in as their own user and put sshd behind a forwarded port, and
        they say so on the instance (ssh_user, ssh_port). None means "use
        the configured default" (ssh.username, port 22); nothing is
        invented here. Lambda's and GCP's instances carry neither field,
        so their dial is exactly what it always was.
        """
        return (getattr(instance, "ssh_user", None) or None,
                getattr(instance, "ssh_port", None) or None)


class DirectSSHConnectionManager(ConnectionManager):
    mode = "direct-ssh"

    def dial_target(self, instance: InstanceInfo) -> str:
        if not instance.ip:
            raise ValueError(f"instance {instance.id} has no public IP yet")
        return instance.ip


class TailscaleConnectionManager(ConnectionManager):
    """Dials the instance's tailnet MagicDNS name instead of its public IP.

    cloud-init joins the instance to the tailnet with hostname = the
    instance's Manifold name, so that name resolves on any tailnet machine
    (including this orchestrator host). Everything above the dial is
    byte-identical to direct-ssh.
    """

    mode = "tailscale"

    def dial_target(self, instance: InstanceInfo) -> str:
        if not instance.name:
            raise ValueError(
                f"instance {instance.id} has no name to resolve on the tailnet"
            )
        return instance.name

    def dial_login(self, instance: InstanceInfo) -> tuple[str | None, int | None]:
        # The login user is the machine's, whichever way it is reached.
        # The port is not: ssh_port describes the PUBLIC address (a cloud's
        # port forward), and the tailnet reaches the box itself, where sshd
        # listens on the default port.
        user, _public_port = super().dial_login(instance)
        return user, None


class HostKeyStore:
    """Trust-on-first-use SSH host key pins: one JSON file, host -> key line.

    A fresh cloud instance has a never-seen host key, so the first connect
    accepts whatever key the server presents and records it (TOFU). Every
    reconnect after that must present the same key or the connect fails —
    that closes the window where a rebooted/hijacked host could silently
    swap identities mid-lifecycle.

    Pins are forgotten when the instance is terminated (the orchestrator
    calls forget): Lambda recycles public IPs, so a stale pin would wrongly
    reject the next instance that gets the same address.
    """

    def __init__(self, path: str):
        self._path = Path(path)

    def _load(self) -> dict[str, str]:
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save(self, pins: dict[str, str]) -> None:
        tmp = self._path.with_name(self._path.name + ".tmp")
        tmp.write_text(json.dumps(pins, indent=2, sort_keys=True),
                       encoding="utf-8")
        tmp.replace(self._path)

    def known_hosts(self) -> Path:
        """The pins once more, as a file that the `ssh` program reads. Written
        when it is asked for: only an IDE or a terminal of the user's needs it."""
        path = self._path.with_name("known_hosts")
        replace_file(path, "".join(
            f"{host} {key}\n" for host, key in sorted(self._load().items())))
        return path

    def get(self, host: str) -> str | None:
        """The pinned public key line for a host, or None if never seen."""
        return self._load().get(host)

    def record(self, host: str, public_key: str) -> None:
        self._save({**self._load(), host: public_key.strip()})

    def forget(self, host: str) -> None:
        pins = self._load()
        if pins.pop(host, None) is not None:
            self._save(pins)


def host_key_name(host: str, port: int | None = None) -> str:
    """The name a host key is pinned under: the host alone on the default
    SSH port, "[host]:port" on any other. That is OpenSSH's own known_hosts
    spelling, which asyncssh matches against, and it keeps two machines
    behind one address on different forwarded ports from sharing a pin."""
    if port in (None, 22):
        return host
    return f"[{host}]:{port}"


def backoff_delay(attempt: int, base: float, cap: float) -> float:
    """Exponential backoff: base * 2^attempt, capped. attempt is 0-indexed.

    The exponent is clamped: after ~1000 retries (an instance offline
    overnight and beyond) `base * 2**attempt` overflows float, and that
    OverflowError - raised inside the supervisor's retry handler - killed
    the supervisor task, so the connection never retried again."""
    return min(base * (2 ** min(attempt, 62)), cap)


logger = logging.getLogger("manifold.connections")


class TunnelUnavailable(Exception):
    """No tunnel could be opened: the SSH session is down, or the instance
    refused the port forward."""


# One pooled HTTP client per tunnel. A model can think for minutes between
# tokens, so the read timeout is generous; a loopback connect that takes
# more than a few seconds is a dead forward, so that one is short.
TUNNEL_CONNECT_SECONDS = 5.0
TUNNEL_READ_SECONDS = 600.0
# Model servers (uvicorn) close an idle keep-alive connection after 5 s.
# Dropping ours first means a request never rides a socket the server has
# already hung up on.
TUNNEL_KEEPALIVE_SECONDS = 3.0


def _default_tunnel_client(base_url: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url=base_url,
        timeout=httpx.Timeout(connect=TUNNEL_CONNECT_SECONDS,
                              read=TUNNEL_READ_SECONDS, write=30.0,
                              pool=10.0),
        limits=httpx.Limits(max_connections=None,
                            max_keepalive_connections=8,
                            keepalive_expiry=TUNNEL_KEEPALIVE_SECONDS),
        # Loopback must never be sent through a proxy from the environment.
        trust_env=False,
    )


async def _aclose_quietly(client) -> None:
    try:
        await client.aclose()
    except Exception:       # closing a dead client must not raise
        pass


class _Tunnel:
    __slots__ = ("session", "listener", "client")

    def __init__(self, session, listener, client):
        self.session = session      # the SSH session this forward lives on
        self.listener = listener
        self.client = client


class TunnelPool:
    """Persistent loopback tunnels to ONE instance's model-server ports.

    The pool belongs to a ManagedConnection, so a tunnel is identified by
    (instance, remote port). The first request for a port opens

        127.0.0.1:<ephemeral>  --SSH forward-->  127.0.0.1:<remote port>

    and one httpx.AsyncClient pointed at it; every later request reuses
    both. Before Phase 116 each model request opened and closed its own
    forward and client, which put an SSH channel request and a TCP
    handshake in front of every token an agent asked for.

    Lifetime: a tunnel is only as good as the SSH session it was opened
    on. The connection tells the pool when a session ends (drop, redial,
    close) and every tunnel on it is closed at once: the listening socket
    synchronously, the HTTP client on the event loop. As a second line of
    defence each tunnel remembers its session, and one from an older
    session is never handed out. Nothing here listens anywhere but
    127.0.0.1 on this machine, and nothing new listens on the instance.
    """

    def __init__(self, connection, *, client_factory=None):
        self._mc = connection
        self._client_factory = client_factory or _default_tunnel_client
        self._tunnels: dict[int, _Tunnel] = {}
        self._locks: dict[int, asyncio.Lock] = {}
        self._closing: set[asyncio.Task] = set()
        # Counters, for tests and for anyone asking "is pooling working".
        self.opened = 0
        self.reused = 0
        self.closed = 0

    @property
    def open_ports(self) -> list[int]:
        return sorted(self._tunnels)

    def _current(self, remote_port: int, session) -> _Tunnel | None:
        tunnel = self._tunnels.get(remote_port)
        if tunnel is not None and tunnel.session is session:
            return tunnel
        return None

    async def client(self, remote_port: int) -> httpx.AsyncClient:
        """The pooled HTTP client for this instance port (base_url is the
        local end of the tunnel). Opens the tunnel on first use."""
        session = self._mc.ssh_connection()
        if session is None:
            raise TunnelUnavailable(
                f"no SSH connection to {self._mc.host} "
                f"(state: {self._mc.state.value})")
        tunnel = self._current(remote_port, session)
        if tunnel is not None:
            self.reused += 1
            return tunnel.client
        lock = self._locks.setdefault(remote_port, asyncio.Lock())
        async with lock:
            # Someone else may have opened it while we waited for the lock,
            # and the session may have changed.
            session = self._mc.ssh_connection()
            if session is None:
                raise TunnelUnavailable(
                    f"no SSH connection to {self._mc.host} "
                    f"(state: {self._mc.state.value})")
            tunnel = self._current(remote_port, session)
            if tunnel is not None:
                self.reused += 1
                return tunnel.client
            self.invalidate(remote_port)     # one from an older session
            try:
                listener = await session.forward_local_port(
                    "127.0.0.1", 0, "127.0.0.1", remote_port)
            except Exception as exc:
                raise TunnelUnavailable(
                    f"could not forward model port {remote_port}: {exc}"
                ) from exc
            if self._mc.ssh_connection() is not session:
                # The session ended while the forward was being set up; its
                # end-of-session sweep ran before this tunnel existed.
                listener.close()
                raise TunnelUnavailable(
                    f"SSH connection to {self._mc.host} dropped while "
                    f"opening the tunnel to port {remote_port}")
            client = self._client_factory(
                f"http://127.0.0.1:{listener.get_port()}")
            self._tunnels[remote_port] = _Tunnel(session, listener, client)
            self.opened += 1
            return client

    def invalidate(self, remote_port: int | None = None) -> int:
        """Close one tunnel, or every tunnel. Safe to call from anywhere:
        the listening socket closes now, the HTTP client is closed on the
        event loop (aclose() waits for that). Returns how many closed."""
        ports = ([remote_port] if remote_port is not None
                 else list(self._tunnels))
        count = 0
        for port in ports:
            tunnel = self._tunnels.pop(port, None)
            if tunnel is None:
                continue
            count += 1
            self.closed += 1
            try:
                tunnel.listener.close()
            except Exception:
                logger.debug("closing tunnel listener failed", exc_info=True)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                continue     # no loop left to close it on (interpreter exit)
            task = loop.create_task(_aclose_quietly(tunnel.client))
            self._closing.add(task)
            task.add_done_callback(self._closing.discard)
        return count

    async def aclose(self) -> None:
        """Close everything and wait until every HTTP client is closed."""
        self.invalidate()
        pending = list(self._closing)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


# What asyncssh raises when the link goes down during a transfer. Which one it
# is depends on what was under way at that moment.
_LINK_LOST = (asyncssh.SFTPConnectionLost, asyncssh.SFTPNoConnection,
              asyncssh.DisconnectError, ConnectionResetError, BrokenPipeError)


# How long a command or a transfer waits for its turn on a full connection.
ROOM_SECONDS = 15.0

# How long an SFTP session waits for the next file. It takes one of the
# machine's places meanwhile, so this is well below ROOM_SECONDS.
KEEP_SFTP_SECONDS = 5.0

FULL = ("the machine has as many commands, transfers and terminals open as it "
        "takes at the same time (usually ten). Try again when one of them has ended")


def _is_full(exc: asyncssh.ChannelOpenError) -> bool:
    """Whether the machine turned a session away because too many are open. Its
    sshd says "open failed" then, and asyncssh uses the same number for a link
    that is gone."""
    return (exc.code == asyncssh.OPEN_CONNECT_FAILED
            and exc.reason == "open failed")


class WriteTurns:
    """How much of all uploads to one machine is on the way at a time. Commands
    and everything else on the connection wait behind that, so it is little on a
    slow line, and enough on a fast one: one more piece while the machine
    confirms them quickly, one less when they pile up."""

    FEWEST, MOST = 2, 32
    # Seconds that a piece may take longer than the quickest one.
    ROOM_LEFT, PILED_UP = 0.2, 0.4

    def __init__(self) -> None:
        self.at_once = 8
        self._free = asyncio.Semaphore(self.at_once)
        self._quickest = float("inf")

    async def send(self, write: Callable[[], Awaitable]) -> asyncio.Future:
        """Starts `write` when it is its turn, and returns its task."""
        await self._free.acquire()
        started = time.monotonic()
        task = asyncio.ensure_future(write())
        task.add_done_callback(lambda task: self._ended(task, time.monotonic() - started))
        return task

    def _ended(self, task: asyncio.Future, seconds: float) -> None:
        if task.cancelled() or task.exception():
            self._free.release()                # it says nothing about the line
            return
        self._quickest = min(self._quickest, seconds)
        late = seconds - self._quickest
        if late > self.PILED_UP and self.at_once > self.FEWEST:
            self.at_once -= 1                   # and its place is not given on
            return
        self._free.release()
        if late < self.ROOM_LEFT and self.at_once < self.MOST:
            self.at_once += 1
            self._free.release()


class SpareSftp:
    """The SFTP session that was used last, kept for the next file. To open one
    takes three round trips, and most files need only a few more: over a line of
    50 ms a small upload took 1.2 seconds and a small download 1.4 (Phase 473).
    Whoever takes it has it alone, so nobody waits for another one's disk."""

    def __init__(self) -> None:
        self._kept: tuple | None = None         # link, session, task that ends it

    async def take(self, link):
        """A session on `link`: the one that was kept, or a new one."""
        if self._kept is not None:
            kept_link, client, ending = self._kept
            self._kept = None
            ending.cancel()
            if kept_link is link:
                return client
            client.exit()
        return await when_there_is_room(link.start_sftp_client)

    def give(self, link, client) -> None:
        """Only one in which nothing went wrong and nothing is on its way."""
        if self._kept is not None:
            client.exit()
            return
        self._kept = (link, client, asyncio.ensure_future(self._end(client)))

    async def _end(self, client) -> None:
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(KEEP_SFTP_SECONDS):
                await client.wait_closed()      # the machine can end it as well
        if self._kept is not None and self._kept[1] is client:
            self._kept = None
            client.exit()


class _SharedSftp:
    """One SFTP session and how many use it now (ManagedConnection.sftp)."""

    def __init__(self, link, spare: SpareSftp):
        self.link = link
        self.users = 0
        self.failed = False             # for one of them, so nobody else gets it
        self._spare = spare
        self.opening = asyncio.ensure_future(spare.take(link))

    def end(self) -> None:
        if not self.opening.done():
            self.opening.cancel()
        elif not self.opening.cancelled() and not self.opening.exception():
            if self.failed:
                self.opening.result().exit()
            else:
                self._spare.give(self.link, self.opening.result())


async def when_there_is_room(start: Callable[[], Awaitable]):
    """What `start` returns, which opens one session on a machine: a command, a
    transfer or a terminal. Ubuntu's sshd takes ten of them at the same time
    over one connection (MaxSessions) and turns the next one away at once: an
    agent lost eleven uploads that way (Phase 471). Nothing ran, so it is safe
    to ask again."""
    give_up = time.monotonic() + ROOM_SECONDS
    pause = 0.05
    while True:
        try:
            return await start()
        except asyncssh.ChannelOpenError as exc:
            if not _is_full(exc):
                raise
            if time.monotonic() >= give_up:
                raise asyncssh.ChannelOpenError(exc.code, FULL) from None
        await asyncio.sleep(pause)
        pause = min(pause * 1.5, 0.5)


def say_that_the_link_is_gone(conn) -> None:
    """Every read on a session raises what the system said when its network
    went: `ConnectionResetError`, but after a silence `TimeoutError`, and
    without a network plain `OSError`. The last two are no ConnectionError, so
    whoever waits for one took them for a fault of their own (Phase 291)."""
    tell = conn.connection_lost

    def connection_lost(exc: Exception | None = None) -> None:
        if isinstance(exc, OSError) and not isinstance(exc, ConnectionError):
            exc = ConnectionAbortedError(exc.errno, exc.strerror or str(exc))
        tell(exc)
    conn.connection_lost = connection_lost


class ManagedConnection:
    """One long-lived SSH connection to one instance, with auto-reconnect.

    Lifecycle: start() begins a supervisor task that connects, waits for the
    connection to drop, and reconnects with exponential backoff (forever,
    with a capped delay — if the instance is truly gone, terminating it
    closes this object). close() shuts everything down deliberately.
    """

    def __init__(
        self,
        host: str,
        ssh: SSHSettings,
        *,
        connect_fn: Callable[[], Awaitable] | None = None,
        sleep: Callable[[float], Awaitable] = asyncio.sleep,
        host_keys: HostKeyStore | None = None,
        tunnel_client_factory: Callable | None = None,
        username: str | None = None,
        port: int | None = None,
        key_file: str | None = None,
    ):
        self.host = host
        self._ssh = ssh
        # Dial-target data from ConnectionManager.dial_login (Phase 117).
        # None = the configured default: ssh.username, and SSH's own port.
        self.username = username or ssh.username
        self.key_file = key_file
        self.port = port
        # The name this host's key is pinned under; the orchestrator
        # forgets the pin by this name when the instance goes away.
        self.host_key_name = host_key_name(host, port)
        self._host_keys = host_keys
        self._connect_fn = connect_fn or self._default_connect
        self._sleep = sleep
        self.state = ConnectionState.CONNECTING
        self.last_error: str = ""
        # Since when nobody answers (time.monotonic), None while connected.
        self.no_answer_since: float | None = None
        self.was_up = False             # it answered at least once
        # When its cloud was asked to restart it. None again once it answers.
        self.restart_asked_at: str | None = None
        self._conn = None
        self._supervisor: asyncio.Task | None = None
        self._closing = False
        self._disconnect_callbacks: list[Callable[[], None]] = []
        self._connect_callbacks: list[Callable[[], None]] = []
        self._session_live = False      # a session is up and not yet ended
        # The files uploads.py is writing on this box right now, the session
        # it does that with, and how much of them is on the way.
        self.uploading: set[str] = set()
        self._shared_sftp: _SharedSftp | None = None
        self._spare_sftp = SpareSftp()
        self.writes = WriteTurns()
        # Pooled tunnels to this instance's model servers (Phase 116). The
        # pool hears about every session end through on_disconnect.
        self.tunnels = TunnelPool(self, client_factory=tunnel_client_factory)
        self.on_disconnect(self.tunnels.invalidate)

    def on_disconnect(self, callback: Callable[[], None]) -> None:
        """Call `callback()` every time an SSH session ends: the link
        dropped, redial() closed it, or close() shut the connection down.
        Anything that lives on a session (a port forward) is dead by the
        time it runs. Callbacks are synchronous and must not raise."""
        self._disconnect_callbacks.append(callback)

    def on_connect(self, callback: Callable[[], None]) -> None:
        """Call `callback()` every time an SSH session comes up, just after
        the state becomes CONNECTED (the first connect and every reconnect).
        Callbacks are synchronous and must not raise; one that does is
        logged and the connection carries on."""
        self._connect_callbacks.append(callback)

    def _session_started(self) -> None:
        logger.info("%s: connected", self.host)
        self.writes = WriteTurns()      # it may be another network now
        for callback in list(self._connect_callbacks):
            try:
                callback()
            except Exception:
                logger.exception("connect callback failed for %s", self.host)

    def _session_ended(self) -> None:
        """Tell subscribers the session is over: exactly once per session,
        and never when there was no session to end (close() before any
        connect, or a second close())."""
        if not self._session_live:
            return
        self._session_live = False
        logger.info("%s: the connection has ended", self.host)
        for callback in list(self._disconnect_callbacks):
            try:
                callback()
            except Exception:
                logger.exception("disconnect callback failed for %s",
                                 self.host)

    def key_files(self) -> list[str]:
        """The private keys to log in with: the one that the launch wrote
        down, or those of this computer in turn (Phase 431)."""
        if self.key_file and os.path.isfile(self.key_file):
            return [self.key_file]
        return files_to_try(self._ssh.private_key_path)

    def _login_keys(self) -> dict:
        files = self.key_files()
        # With the right one known, the ssh-agent's are not tried before it.
        return {"client_keys": files,
                **({"agent_path": None} if files == [self.key_file] else {})}

    async def _default_connect(self):
        # TOFU pinning: the first connect to a host trusts and records the
        # key it presents; every later connect must match that pin.
        pin_name = self.host_key_name
        pinned = self._host_keys.get(pin_name) if self._host_keys else None
        # Only a non-default port is passed: with none, asyncssh dials 22
        # exactly as it did before the port was dial-target data.
        port_args = {"port": self.port} if self.port else {}
        try:
            conn = await asyncssh.connect(
                self.host,
                username=self.username,
                **await asyncio.to_thread(self._login_keys),
                known_hosts=(
                    asyncssh.import_known_hosts(f"{pin_name} {pinned}\n")
                    if pinned else None
                ),
                **port_args,
                connect_timeout=self._ssh.connect_timeout_seconds,
                # Detect a silently-dead link in ~45s (3 x 15s) so the
                # supervisor reconnects, instead of the OS taking ~15 min.
                keepalive_interval=self._ssh.keepalive_interval_seconds,
                keepalive_count_max=self._ssh.keepalive_count_max,
                # For everything a command, a job or a terminal prints. With
                # asyncssh's default, one byte that is not UTF-8 (a binary
                # file, a character cut in half by `tail -c`) ends the whole
                # connection and everything else that runs over it.
                errors="replace",
            )
            say_that_the_link_is_gone(conn)
        except asyncssh.PermissionDenied as exc:
            raise ConnectionError(
                f"{self.host} did not accept an SSH key of this computer ({exc})"
            ) from exc
        except asyncssh.HostKeyNotVerifiable as exc:
            raise ConnectionError(
                f"host key for {self.host} does not match the key pinned on "
                f"first connect. Either somebody is in between, or the address "
                f"now belongs to another machine that Manifold did not launch "
                f"({exc})"
            ) from exc
        if self._host_keys is not None and pinned is None:
            key = conn.get_server_host_key()
            if key is not None:
                self._host_keys.record(
                    pin_name, key.export_public_key().decode()
                )
        return conn

    def start(self) -> None:
        self.no_answer_since = time.monotonic()
        self._supervisor = asyncio.create_task(self._supervise())

    async def _supervise(self) -> None:
        attempt = 0
        logged = None           # why there is no connection, said once
        while not self._closing:
            try:
                self.state = (
                    ConnectionState.RECONNECTING if self.was_up
                    else ConnectionState.CONNECTING
                )
                self._conn = await self._connect_fn()
                attempt = 0
                self.was_up = True
                self.no_answer_since = self.restart_asked_at = None
                logged = None
                self.last_error = ""
                self.state = ConnectionState.CONNECTED
                self._session_live = True
                self._session_started()
                try:
                    await self._conn.wait_closed()
                finally:
                    self.no_answer_since = time.monotonic()
                    # However the session ended (drop, redial, or close()
                    # cancelling this task), what lived on it is gone.
                    self._session_ended()
                if self._closing:
                    break
                self.last_error = "connection dropped"
                self.state = ConnectionState.RECONNECTING
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._closing:
                    break
                # A timeout has no text of its own, so the card said nothing.
                self.last_error = str(exc) or (
                    "no answer" if isinstance(exc, TimeoutError)
                    else type(exc).__name__)
                if self.last_error != logged:
                    logged = self.last_error
                    logger.info("%s: no connection, trying again: %s",
                                self.host, logged)
                self.state = ConnectionState.RECONNECTING
                delay = backoff_delay(
                    attempt,
                    self._ssh.reconnect_base_seconds,
                    self._ssh.reconnect_max_seconds,
                )
                attempt += 1
                await self._sleep(delay)
        self.state = ConnectionState.DISCONNECTED

    def ssh_connection(self):
        """The live asyncssh connection, or None when not connected.
        Used for port forwards; command execution should go through run()."""
        if self.state != ConnectionState.CONNECTED:
            return None
        return self._conn

    async def run(self, command: str, *,
                  timeout: float | None = _USE_DEFAULT_TIMEOUT
                  ) -> tuple[int, str, str]:
        """Run a command over the managed connection.

        Returns (exit_status, stdout, stderr). Raises ConnectionError when
        the connection is not up or goes down meanwhile, and CommandTimeout (one kind of it) when
        the command exceeds `timeout` seconds (default:
        ssh.command_timeout_seconds; pass None to wait indefinitely — job
        dispatch streams for hours and does so). A timeout fails only THIS
        command; the supervised connection stays up, and a genuinely dead
        link is caught separately by keepalive.

        A command that timed out is NOT stopped: sshd does not signal it.
        And it has not ended while anything it left in the background still
        holds its output.
        """
        if self.state != ConnectionState.CONNECTED or self._conn is None:
            raise ConnectionError(
                f"no SSH connection to {self.host} (state: {self.state.value})"
            )
        if timeout is _USE_DEFAULT_TIMEOUT:
            timeout = self._ssh.command_timeout_seconds
        conn = self._conn

        async def once():
            # The time counts from when the machine takes the command.
            # asyncio.timeout, not wait_for: on Python 3.11 wait_for can swallow a
            # cancel that arrives just after the call finished (review round 25).
            async with asyncio.timeout(timeout or None):
                return await conn.run(command)

        try:
            result = await when_there_is_room(once)
        except asyncio.TimeoutError:
            raise CommandTimeout(
                f"command timed out after {timeout:.0f}s on {self.host} "
                f"(the connection or a remote mount may be stalled)"
            )
        except asyncssh.ChannelOpenError as exc:
            # The link went down and the supervisor has not noticed yet, or
            # the box stayed full. No session was opened either way.
            raise ConnectionError(
                f"{self.host} did not take the command, so nothing ran: {exc}")
        if result.exit_status is None:
            # A command that ended has a status, or -1 for a signal. asyncssh
            # does not raise when the link goes down in the middle of one.
            raise ConnectionError(
                f"the connection to {self.host} was lost before the command "
                f"ended, so its result is unknown. It may still be running "
                f"there.")
        return result.exit_status, result.stdout or "", result.stderr or ""

    @contextlib.asynccontextmanager
    async def sftp(self):
        """An SFTP session, which all who use one at the same time share: the
        uploads. Each on its own took one of the machine's ten places for as
        long as it lasted, and could have 2 MB on the way. With eight of them
        on a home line every command waited 13 seconds behind those (Phase
        471). `writes` is how much of theirs is on the way together.

        A link that is down or goes down is a ConnectionError, everything
        else is asyncssh's own error."""
        if self.state != ConnectionState.CONNECTED or self._conn is None:
            raise ConnectionError(
                f"no SSH connection to {self.host} (state: {self.state.value})"
            )
        shared = self._shared_sftp
        if shared is None or shared.link is not self._conn:
            shared = self._shared_sftp = _SharedSftp(self._conn, self._spare_sftp)
        shared.users += 1
        ended_well = False
        try:
            # shield: whoever gives up does not end it for the others.
            yield await asyncio.shield(shared.opening)
            ended_well = True
        except asyncssh.ChannelOpenError as exc:
            self._leave_to_others(shared)
            raise ConnectionError(
                f"{self.host} did not take the transfer: {exc}") from exc
        except _LINK_LOST as exc:
            self._leave_to_others(shared)
            raise ConnectionError(
                f"the connection to {self.host} was lost ({exc})") from exc
        finally:
            shared.users -= 1
            shared.failed |= not ended_well
            if not shared.users:
                self._leave_to_others(shared)
                shared.end()

    def _leave_to_others(self, shared: _SharedSftp) -> None:
        """Who comes next opens a new one."""
        if self._shared_sftp is shared:
            self._shared_sftp = None

    @contextlib.asynccontextmanager
    async def _own_sftp(self):
        """An SFTP session for one caller alone."""
        if self.state != ConnectionState.CONNECTED or self._conn is None:
            raise ConnectionError(
                f"no SSH connection to {self.host} (state: {self.state.value})"
            )
        link = self._conn
        client = await self._spare_sftp.take(link)
        try:
            yield client
        except BaseException:           # an answer may still be on its way in it
            client.exit()
            raise
        self._spare_sftp.give(link, client)

    async def sftp_write(self, remote_path: str, chunks) -> int:
        """Stream chunks (an async iterator of bytes) to a remote file over
        SFTP, creating parent directories. Returns bytes written."""
        import posixpath
        async with self._own_sftp() as sftp:
            parent = posixpath.dirname(remote_path)
            if parent:
                await sftp.makedirs(parent, exist_ok=True)
            written = 0
            f = await sftp.open(remote_path, "wb")
            try:
                async for chunk in chunks:
                    await f.write(chunk)
                    written += len(chunk)
            finally:
                await f.close()
            return written

    async def sftp_write_private(self, remote_path: str, data: bytes) -> None:
        """Write a small secret file readable by its owner only (0600).

        The mode is set AT CREATE (SFTP open attrs) and again explicitly,
        so there is no window in which the file exists world-readable under
        a permissive umask. Any stale file at the path is removed first, and
        the create is EXCLUSIVE ("xb" = O_CREAT|O_EXCL), so neither an
        existing file's looser mode nor a symlink planted in /tmp between
        the remove and the open is ever written through: the open fails
        instead. Phase 114: the only caller is the job dispatcher's
        secret_env injection; the bytes never touch a log.
        """
        async with self._own_sftp() as sftp:
            try:
                await sftp.remove(remote_path)
            except (FileNotFoundError, asyncssh.SFTPNoSuchFile):
                pass
            f = await sftp.open(remote_path, "xb",
                                attrs=asyncssh.SFTPAttrs(permissions=0o600))
            try:
                await f.write(data)
            finally:
                await f.close()
            await sftp.chmod(remote_path, 0o600)

    # 4 MiB, not 64 KiB. asyncssh issues parallel SFTP requests only for a
    # read LARGER than the negotiated block size (261120 against OpenSSH);
    # a 64 KiB read is one request-response round trip, so throughput was
    # bound by latency rather than bandwidth - measured at 0.6-0.7 MB/s
    # against a real Lambda instance, which made a 379 MB model pull take
    # nine minutes and a 7B student impossible. Above that threshold
    # asyncssh pipelines, and the same transfer measures ~9.7 MB/s.
    #
    # Memory is bounded by one chunk per in-flight transfer: every consumer
    # (the pull route, the download stream) writes each chunk out before
    # asking for the next.
    SFTP_CHUNK_BYTES = 4 * 1024 * 1024

    async def sftp_read(self, remote_path: str,
                        chunk_size: int = SFTP_CHUNK_BYTES,
                        *, offset: int = 0, max_bytes: int | None = None,
                        or_root: bool = False):
        """Async iterator over a remote file's bytes. With `or_root`, a file
        that the login user may not read is read by sudo (Phase 190): what a
        container wrote can be for root alone.

        `offset`/`max_bytes` carve out a byte range, which is what lets a
        large download resume across bounded requests instead of holding
        one socket for the whole transfer (see the ranged download route).
        """
        async with self._own_sftp() as sftp:
            try:
                f = await sftp.open(_as_sent(remote_path), "rb")
            except asyncssh.SFTPPermissionDenied:
                if not or_root:
                    raise
                async with contextlib.aclosing(self._read_as_root(
                        remote_path, chunk_size, offset, max_bytes)) as chunks:
                    async for chunk in chunks:
                        yield chunk
                return
            try:
                if offset:
                    await f.seek(offset)
                remaining = max_bytes
                while remaining is None or remaining > 0:
                    want = chunk_size if remaining is None \
                        else min(chunk_size, remaining)
                    chunk = await f.read(want)
                    if not chunk:
                        break
                    if remaining is not None:
                        remaining -= len(chunk)
                    yield chunk
            finally:
                await f.close()

    async def _read_as_root(self, remote_path: str, chunk_size: int,
                            offset: int, max_bytes: int | None):
        line = (f"sudo -n python3 -c {shlex.quote(_READ)} {shell_word(remote_path)} "
                f"{offset} {-1 if max_bytes is None else max_bytes}")
        process = await when_there_is_room(
            lambda: self._conn.create_process(line, encoding=None))
        try:
            while chunk := await process.stdout.read(chunk_size):
                yield chunk
            said = await process.stderr.read()      # one line at most
            await process.wait()
            if process.exit_status is None:
                raise ConnectionError(f"the connection to {self.host} was lost")
            if process.exit_status:
                raise PermissionError(
                    f"the login user may not read {remote_path}, and sudo did "
                    f"not either: {said.decode(errors='replace').strip()[-200:]}")
        except asyncssh.Error as exc:
            raise ConnectionError(
                f"the connection to {self.host} was lost ({exc})") from exc
        finally:
            process.close()

    async def sftp_size(self, remote_path: str, *, or_root: bool = False) -> int:
        """Size of a remote file in bytes (raises FileNotFoundError). `or_root`
        as for sftp_read, for a file in a folder that only root may enter."""
        async with self._own_sftp() as sftp:
            try:
                attrs = await sftp.stat(_as_sent(remote_path))
            except asyncssh.SFTPNoSuchFile:
                raise FileNotFoundError(remote_path)
            except asyncssh.SFTPPermissionDenied:
                if not or_root:
                    raise
                _code, out, _err = await self.run(
                    "sudo -n python3 -c 'import os, sys; print(os.stat(sys.argv[1]).st_size)' "
                    + shell_word(remote_path))
                if not out.strip().isdecimal():
                    raise
                return int(out)
            return int(attrs.size)

    async def sftp_is_folder(self, remote_path: str) -> bool:
        """False also when nothing is there."""
        async with self._own_sftp() as sftp:
            return await sftp.isdir(remote_path)

    def redial(self) -> None:
        """Drop the current SSH session; the supervisor opens a new one.

        NOT close(): close() is terminal (it sets _closing and cancels the
        supervisor, and there is no restart primitive), so a caller that
        wanted a fresh session and reached for it would end the connection
        for good. This only closes the underlying asyncssh connection, which
        is what _supervise is already waiting on: it wakes, reconnects with
        the normal backoff, and this object, its state machine, its entry in
        the orchestrator's connections dict, and its host-key pin all
        survive.

        The one thing a redial DOES destroy is every channel on the old
        session: an open terminal PTY, a running job's stream. So callers
        ask for it only on evidence that the session itself is broken (see
        the provisioning gate's docker-access check), never on a schedule.
        """
        if self._conn is not None:
            # At once, not when the supervisor notices: until then everybody
            # else would send commands into a session that is closed.
            self.state = ConnectionState.RECONNECTING
            self._conn.close()

    async def close(self) -> None:
        self._closing = True
        if self._supervisor:
            self._supervisor.cancel()
            try:
                await self._supervisor
            except asyncio.CancelledError:
                pass
        if self._conn is not None:
            self._conn.close()
        self.state = ConnectionState.DISCONNECTED
        self._session_ended()
        await self.tunnels.aclose()


# -- Test doubles ----------------------------------------------------------------


class _MockStream:
    """Reader side of a MockSSHProcess: read(n) and line iteration."""

    def __init__(self, nothing: str | bytes = ""):
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._nothing = nothing            # b"" for a stream of bytes
        self._buffer = nothing
        self._eof = False

    def _feed(self, data: str) -> None:
        self._queue.put_nowait(data)

    def _feed_eof(self) -> None:
        self._queue.put_nowait(None)

    async def read(self, n: int = -1) -> str:
        if self._buffer:
            if n < 0:      # read-all: slicing [:n] would drop the last char
                data, self._buffer = self._buffer, self._nothing
            else:
                data, self._buffer = self._buffer[:n], self._buffer[n:]
            return data
        if self._eof:
            return self._nothing
        chunk = await self._queue.get()
        if chunk is None:
            self._eof = True
            return self._nothing
        if n == -1 or len(chunk) <= n:
            return chunk
        self._buffer = chunk[n:]
        return chunk[:n]

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        # Line iteration, used by the dispatcher's log streaming.
        while "\n" not in self._buffer:
            if self._eof:
                if self._buffer:
                    line, self._buffer = self._buffer, ""
                    return line
                raise StopAsyncIteration
            chunk = await self._queue.get()
            if chunk is None:
                self._eof = True
                continue
            self._buffer += chunk
        line, self._buffer = self._buffer.split("\n", 1)
        return line + "\n"


class MockSSHProcess:
    """Duck-types asyncssh's SSHClientProcess for two uses:

    - command mode (dispatcher): emits "mock output of: <command>", exits 0.
    - shell mode (terminal): a tiny fake shell with a prompt, echo, and
      canned responses for the commands the docs/demo exercise.
    """

    PROMPT = "ubuntu@mock-gpu:~$ "

    CANNED = {
        "nvidia-smi": (
            "+-----------------------------------------------------------+\n"
            "| NVIDIA-SMI 550.90       Driver: 550.90    CUDA: 12.4      |\n"
            "|  0  Mock A10   24564MiB / 24564MiB   34%   41C   P0  57W  |\n"
            "+-----------------------------------------------------------+"
        ),
        "nvcc --version": "Cuda compilation tools, release 12.4, V12.4.131 (mock)",
        "claude --version": "claude-code (mock install, launch with: claude)",
        "ls": "manifold-data  workspace",
        "pwd": "/home/ubuntu",
    }

    def __init__(self, command: str | None = None, term_size=(80, 24)):
        self.command = command
        self.term_size = term_size
        self.resizes: list[tuple[int, int]] = []
        self.stdin = self
        self.stdout = _MockStream()
        self.stderr = _MockStream()
        self.exit_status: int | None = None
        self.cut_off = False        # its connection closed before it ended
        self._line = ""
        if command is not None:
            self.stdout._feed(f"mock output of: {command}\n")
            if "-p 127.0.0.1:" in command or "MANIFOLD_ROLE=server" in command:
                # A server job (only server templates publish ports; a
                # cluster group's server members publish nothing, run with
                # host networking and say MANIFOLD_ROLE=server): a real
                # vllm/sglang container streams for hours, so the mock stays
                # RUNNING instead of exiting - that is what makes chat,
                # autopilot, and serve+batch concurrency demoable in mock
                # mode. The process ends when the connection closes
                # (termination) - see MockSSHConnection.close().
                self.stdout._feed("mock server listening (stays running)\n")
            else:
                self.stdout._feed_eof()
                self.stderr._feed_eof()
                self.exit_status = 0
        else:
            self.stdout._feed(
                "Welcome to the Manifold mock shell (no GPU was billed).\r\n"
                + self.PROMPT
            )

    # stdin interface -----------------------------------------------------------
    def write(self, data: str) -> None:
        if self.command is not None:
            return
        # A real PTY echoes typed characters; do the same.
        for ch in data:
            if ch in ("\r", "\n"):
                self.stdout._feed("\r\n")
                self._run_line(self._line.strip())
                self._line = ""
            elif ch == "\x7f":  # backspace
                if self._line:
                    self._line = self._line[:-1]
                    self.stdout._feed("\b \b")
            else:
                self._line += ch
                self.stdout._feed(ch)

    def write_eof(self) -> None:
        pass

    def _run_line(self, line: str) -> None:
        if line:
            if line == "exit":
                self.stdout._feed("logout\r\n")
                self.exit_status = 0
                self.stdout._feed_eof()
                return
            output = self.CANNED.get(line, f"mock-shell: ran '{line}'")
            self.stdout._feed(output.replace("\n", "\r\n") + "\r\n")
        self.stdout._feed(self.PROMPT)

    # process interface -----------------------------------------------------------
    def change_terminal_size(self, cols: int, rows: int) -> None:
        self.resizes.append((cols, rows))
        self.term_size = (cols, rows)

    async def wait(self):
        # Command mode finishes instantly; shell mode waits for exit.
        while self.exit_status is None and not self.cut_off:
            await asyncio.sleep(0.01)
        return self

    def close(self) -> None:
        if self.exit_status is None:
            self.exit_status = -1
        self.stdout._feed_eof()
        self.stderr._feed_eof()


class _MockSFTPFile:
    """One open file against the MockSFTP in-memory store."""

    def __init__(self, store: dict, path: str, mode: str):
        self._store = store
        self._path = path
        self._mode = mode
        self._pos = 0
        if "x" in mode:
            # O_EXCL parity: an existing path (file or planted link) fails.
            if path in store:
                raise FileExistsError(f"[mock sftp] already exists: {path}")
            store[path] = b""
        elif "w" in mode:
            store[path] = b""
        elif path not in store:
            raise FileNotFoundError(f"[mock sftp] no such file: {path}")

    async def write(self, data: bytes, offset: int | None = None) -> None:
        at = self._pos if offset is None else offset
        held = self._store[self._path]
        self._store[self._path] = (held[:at].ljust(at, b"\0") + data
                                   + held[at + len(data):])
        self._pos = at + len(data)

    async def read(self, n: int = -1) -> bytes:
        data = self._store[self._path]
        if n == -1:
            chunk, self._pos = data[self._pos:], len(data)
        else:
            chunk = data[self._pos:self._pos + n]
            self._pos += len(chunk)
        return chunk

    async def seek(self, pos: int) -> None:
        self._pos = pos

    async def close(self) -> None:
        pass


class MockSFTP:
    """Duck-types the slice of asyncssh's SFTPClient that Manifold uses."""

    def __init__(self, store: dict, modes: dict | None = None):
        self.store = store
        # Remote path -> permission bits, for files written with explicit
        # attrs/chmod (the secret env-file must be provably 0600).
        self.modes = modes if modes is not None else {}
        self.makedirs_calls: list[str] = []

    async def makedirs(self, path: str, exist_ok: bool = False) -> None:
        self.makedirs_calls.append(path)

    async def open(self, path: str, mode: str, attrs=None) -> _MockSFTPFile:
        perms = getattr(attrs, "permissions", None)
        if perms is not None:
            self.modes[path] = perms
        return _MockSFTPFile(self.store, path, mode)

    async def chmod(self, path: str, mode: int) -> None:
        if path not in self.store:
            raise FileNotFoundError(f"[mock sftp] no such file: {path}")
        self.modes[path] = mode

    async def remove(self, path: str) -> None:
        if path not in self.store:
            raise FileNotFoundError(f"[mock sftp] no such file: {path}")
        del self.store[path]
        self.modes.pop(path, None)

    async def stat(self, path: str):
        if path not in self.store:
            raise FileNotFoundError(f"[mock sftp] no such file: {path}")

        class _Attrs:
            size = len(self.store[path])
            permissions = 0o100000 | self.modes.get(path, 0o644)

        return _Attrs()

    async def isdir(self, path: str) -> bool:
        return False                        # the store knows only files

    async def wait_closed(self) -> None:
        await asyncio.Event().wait()

    async def posix_rename(self, old: str, new: str) -> None:
        if old not in self.store:
            raise FileNotFoundError(f"[mock sftp] no such file: {old}")
        self.store[new] = self.store.pop(old)
        self.modes.pop(new, None)
        if old in self.modes:
            self.modes[new] = self.modes.pop(old)

    def exit(self) -> None:
        pass


class MockSSHConnection:
    """Stands in for an asyncssh connection in tests and mock mode."""

    def __init__(self):
        self._closed = asyncio.Event()
        self.commands: list[str] = []
        self.processes: list[MockSSHProcess] = []
        # In-memory remote filesystem shared by all SFTP sessions on this
        # connection: absolute remote path -> bytes.
        self.sftp_files: dict[str, bytes] = {}
        # What the home folder holds: "~/results/a.pt" -> its size.
        self.home_files: dict[str, int] = {}
        self.sftp_modes: dict[str, int] = {}
        # Is told what was written to a filesystem, so that the demo's Storage
        # page has it too: (path on the machine, its bytes).
        self.on_filesystem: Callable[[str, bytes], None] = lambda path, data: None

    async def start_sftp_client(self) -> MockSFTP:
        return MockSFTP(self.sftp_files, self.sftp_modes)

    async def run(self, command: str):
        self.commands.append(command)

        # Detached-command parity (Phase 95), so mock mode and API-level
        # tests exercise the real routes: a launch line reports a pid, a
        # status probe reports RUNNING with a log tail, and the batch
        # liveness check reports every handle it was asked about as alive.
        # Perpetually-running is the honest mock: nothing in a fixture
        # actually executes, and "still going" keeps the sweep-protection
        # path live in the demo too.
        if "MANIFOLD-RUN" in command:
            # detached.run_line: it has ended, and says what was run.
            import shlex as _shlex
            *_head, asked, _seconds, handle = _shlex.split(command)

            class _RunResult:
                exit_status = 0
                _said = f"mock output of: {asked}"
                stdout = f"MANIFOLD-RUN {handle} EXIT 0 {len(_said)} 0\n{_said}"
                stderr = ""

            return _RunResult()

        if ".manifold/detached" in command:
            if "setsid" in command:
                out = "4242"
            elif "---MANIFOLD-LOG---" in command:
                out = "RUNNING\n---MANIFOLD-LOG---\n(mock detached log)"
            else:
                import re as _re
                out = "\n".join(sorted(
                    set(_re.findall(r"\bd[0-9a-f]{11}\b", command))))

            class _DetachedResult:
                exit_status = 0
                stdout = out
                stderr = ""

            return _DetachedResult()

        if command.startswith("docker rm -f manifold-task-"):
            # The dispatcher's stop (stop_task_command) ends the job's
            # stream, as it does on a real node: `docker rm -f` ends the
            # container, and the pkill's TERM makes the job's wrapper take
            # its log tail with it and exit 143 (wrap_remote_command). On a
            # real node the wrapper exits with the container's own code
            # instead when its runner wrote one first (137 after `docker rm
            # -f`); the mock always says 143. So a
            # cancelled mock server settles instead of streaming forever,
            # and a cluster group's stop is observable end to end in mock
            # mode. The real wrapper and the real stop are run together in
            # a real shell by tests/test_cancel.py; this mock only stands
            # in for that.
            name = command.split()[3]
            for process in self.processes:
                if (process.exit_status is None and process.command
                        and f"--name {name} " in process.command):
                    process.stdout._feed_eof()
                    process.stderr._feed_eof()
                    process.exit_status = 143

        if command == look_in_home_command():
            files = [{"path": path, "size_bytes": size, "modified": "2026-01-01T00:00:00+00:00"}
                     for path, size in self.home_files.items()
                     if any(fnmatch.fnmatch(path, p) for p in HOME_PATTERNS)]
            rest = {path: size for path, size in self.home_files.items()
                    if path not in {f["path"] for f in files}}

            class _Home:
                exit_status = 0
                stdout = json.dumps({
                    "count": len(files), "size_bytes": sum(f["size_bytes"] for f in files),
                    "files": files[:HOME_FILES_NAMED], "unread": [],
                    "others": {"count": len(rest), "size_bytes": sum(rest.values()),
                               "newest": list(rest)[:5]}})
                stderr = ""

            return _Home()

        if command.startswith("nvidia-smi --query-gpu=memory.free"):
            # Asked only beside a server that takes all of it (_look_at_the_gpus).
            class _Free:
                exit_status = 0
                stdout = "1024"
                stderr = ""

            return _Free()

        if command.startswith("du -sk "):       # data_safety.measure_copies_command
            class _Size:
                exit_status = 0
                stdout = "3145728\t" + command.split()[-1]     # 3 GB
                stderr = ""

            return _Size()

        if command.endswith("| sha256sum"):
            # uploads.checksum_line. Its answer decides whether an uploaded
            # file gets its name, in mock mode too.
            import hashlib as _hashlib
            import shlex as _shlex
            _head, _c, size, _dashes, path, *_ = _shlex.split(command)

            class _Checksum:
                exit_status = 0
                stdout = _hashlib.sha256(
                    self.sftp_files.get(path, b"")[:int(size)]).hexdigest() + "  -"
                stderr = ""

            return _Checksum()

        from .job_results import CLOCK, asked_of
        if command == CLOCK:
            class _Clock:
                exit_status = 0
                stdout = str(time.time())
                stderr = ""

            return _Clock()

        if asked := asked_of(command):
            # What a job wrote. Nothing ran in here, and the file says so.
            wrote = asked["places"][0] + "/result-of-the-demo.txt"
            text = b"This is the demo: no job really ran, so this is no real result.\n"
            self.sftp_files[wrote] = text
            self.on_filesystem(wrote, text)

            class _Wrote:
                exit_status = 0
                stdout = json.dumps({
                    "files": [[wrote.removeprefix(asked["root"] + "/"), len(text)]],
                    "count": 1, "bytes": len(text), "unread": 0})
                stderr = ""

            return _Wrote()

        if copied := copied_by(command):
            root, there = (place.rstrip("/") + "/" for place in copied)
            for path, data in self.sftp_files.items():
                if path.startswith(root):
                    self.on_filesystem(there + path.removeprefix(root), data)

        from .needs_files import read_by
        if reads := read_by(command):
            # Only what was put here is known. Any other answer would be taken for
            # what stands in a training's config.
            path, rows = reads
            data = self.sftp_files.get(path)

            class _Text:
                exit_status = 1 if data is None else 0
                stdout = ("" if data is None else "\n" if rows and not data else "".join(
                    data.decode("utf-8", "replace").splitlines(True)[:rows]))
                stderr = "" if data is not None else f"{path}: No such file or directory"

            return _Text()

        if "find \"$real\"" in command:
            # folder_download.look_line: everything here can be read.
            class _Look:
                exit_status = 0 if self._files_in(command) else 44
                stdout = stderr = ""

            return _Look()

        if command.startswith("rm -f /tmp/manifold-secret-"):
            # The dispatcher's secret env-file cleanup, made observable:
            # tests assert the file is GONE, not merely that rm was sent.
            import shlex as _shlex
            for path in _shlex.split(command)[2:]:
                self.sftp_files.pop(path, None)
                self.sftp_modes.pop(path, None)

        class _Result:
            exit_status = 0
            stdout = f"mock output of: {command}"
            stderr = ""

        return _Result()

    async def create_process(self, command: str | None = None, *,
                             term_type: str | None = None,
                             term_size=(80, 24), **kwargs):
        if command is not None:
            self.commands.append(command)
        process = MockSSHProcess(command, term_size=term_size)
        if command and "exec tar -czf -" in command:
            # folder_download.pack_line, with what the demo box really holds.
            process.stdout = _MockStream(b"")
            process.stderr = _MockStream(b"")
            process.stdout._feed(self._tar_gz(command))
            process.stdout._feed_eof()
            process.stderr._feed_eof()
        self.processes.append(process)
        return process

    def _files_in(self, command: str) -> dict[str, bytes]:
        """The files in the folder that a line of folder_download is about, by
        their name in its archive."""
        folder = shlex.split(command.partition(")")[0])[3]
        above = folder.rstrip("/").rpartition("/")[0] + "/"
        return {path.removeprefix(above): data
                for path, data in self.sftp_files.items()
                if path == folder or path.startswith(folder.rstrip("/") + "/")}

    def _tar_gz(self, command: str) -> bytes:
        import io
        import tarfile
        packed = io.BytesIO()
        with tarfile.open(fileobj=packed, mode="w:gz") as archive:
            for name, data in self._files_in(command).items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                archive.addfile(entry, io.BytesIO(data))
        return packed.getvalue()

    def _finish_open_processes(self) -> None:
        """End any still-streaming processes (mock servers): a real SSH
        connection closing ends its channels, so readers must not hang. As
        there, a process that had not ended has no exit status."""
        for process in self.processes:
            if process.exit_status is None:
                process.stdout._feed_eof()
                process.stderr._feed_eof()
                process.cut_off = True

    def close(self) -> None:
        self._finish_open_processes()
        self._closed.set()

    async def wait_closed(self) -> None:
        await self._closed.wait()

    def simulate_drop(self) -> None:
        """Simulate the network dropping the connection."""
        self._finish_open_processes()
        self._closed.set()
