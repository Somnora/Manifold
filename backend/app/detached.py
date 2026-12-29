"""Detached commands: long work on an instance that outlives the request.

WHY THIS EXISTS. run_command is capped at 50 seconds so its response beats
the MCP client's ~60s timeout - and its own docstring then prescribed the
workaround: "start it detached (`nohup ... > log 2>&1 &`) and check the
log with a later run_command." A heavy user called that dance the single
most repeated boilerplate of their session, and twice misread the race
between a timeout and a file write as a dead box. The workaround they
resented was our documented advice. This module makes it a primitive.

THE SHAPE. Starting a command writes it VERBATIM to a script on the box
(over SFTP - the command is file bytes, never interpolated into a shell
line, so quoting is not a hazard and injection is not a category), then
launches it under setsid with a wrapper that records the exit code to a
file when it finishes. All state lives on the box (script, log, pid file,
exit file) plus one SQLite row here; nothing depends on this process
staying alive, so a backend restart changes nothing about a running
command - a property this codebase has now observed twice on the live
account (see DECISIONS.md, restart-invariance).

THE POINT BEYOND CONVENIENCE. A running detached command is EVIDENCE OF
WORK, and the telemetry loop probes it (dispatcher._probe_detached): a
live pid touches the activity clock and names itself in the instance's
activity verdict. That closes the documented idle-sweep gap for CPU/IO
work started through Manifold - the rsync and the cold-cache bootstrap
that read "idle" while doing exactly their job - without the agent
remembering to poll, set keep-alive, or hold anything in its memory. The
box protects itself because the work is visible, not because someone
recalls that it should be.

Four states, honestly distinguished (the truthful-or-absent rule):
  running     the pid is alive right now
  exited      the wrapper recorded an exit code
  vanished    no exit code AND the pid is gone - a reboot or a kill the
              wrapper never saw. NOT reported as exited: we do not know
              how it ended, only that it did.
  unreachable the instance cannot be probed. NOT a state of the command
              at all - "we cannot see" is never reported as "it stopped".
"""

from __future__ import annotations

import asyncio
import math
import re
import shlex
import uuid
from typing import NamedTuple

from .job_errors import what_the_log_says

# Everything lives under this directory on the instance. $HOME because the
# wrapper runs as the login user; ephemeral by design - a terminated box
# takes its detached state with it, and the SQLite row remains as history.
REMOTE_DIR = "$HOME/.manifold/detached"

# Handles are hex and generated here, so interpolating one into a shell
# line is safe by construction; the route re-validates with this anyway.
HANDLE_RE = re.compile(r"^d[0-9a-f]{11}$")

# Open handles per instance. Bounds the per-sample probe command and stops
# a loop from minting handles forever; far above any real use.
MAX_OPEN_PER_INSTANCE = 32

MAX_COMMAND_BYTES = 16 * 1024

# How long to wait for a start to be confirmed, twice at most. It takes one
# round trip: nothing in it waits for the work.
START_TIMEOUT_SECONDS = 10.0

# How much log the status endpoint returns. A tail, deliberately: the full
# log stays on the box and can be fetched with run_command/download_file.
# In characters too: sixty lines of a program can be megabytes.
LOG_TAIL_LINES = 60
LOG_TAIL_CHARS = 8_000
# How much of the log's end is read from the box to find them.
LOG_READ_BYTES = 64 * 1024

# While somebody waits for a command to end, the box is asked this often. One
# short question each time: a box takes ten SSH commands at once, and holding
# one open for every waiting caller would use them up.
WAIT_POLL_SECONDS = 2.0


def new_handle() -> str:
    return "d" + uuid.uuid4().hex[:11]


def upload_sftp_path(handle: str) -> str:
    """Where the script is uploaded, for SFTP: no shell runs there, so $HOME
    would be a literal directory name. SFTP resolves relative paths against
    the login user's home, the same place the shell's $HOME points.

    Not <handle>.sh itself. The start moves it there, so the upload of a
    second try never touches a script that is already running (bash reads
    its script as it goes)."""
    return f".manifold/detached/{handle}.new"


# How work leaves its exit code on the instance. A full disk takes no new byte,
# and the work that filled it is the work whose end matters: a file made at the
# end was there and empty, and a job that had failed was recorded as succeeded
# (Phase 188). So the room is taken before the work starts (ROOM_FOR_CODE) and
# written over at its end, which needs none. The file gets the name that others
# look for when the code is in it, so nobody finds it half written. Whoever
# reads it with $(cat) or strip() loses the newlines that are left.
ROOM_FOR_CODE = r"printf '\n\n\n\n' >"            # and then the .code file


def keep_code(code_file: str, exit_file: str) -> str:
    """Shell for right after the work: $code is its exit code, and is kept in
    `exit_file`. Without the file nobody knows it, and that is not 0."""
    return (f"code=$?; echo $code 1<>{code_file} && "
            f"mv -f {code_file} {exit_file}")


# When the main memory of a machine is full, Linux ends a program, and all that
# is left of the command is the code 137, which `kill -9` leaves too. The
# kernel's log has the name of the program (Phase 231). It may be a program of
# somebody else, so the line says no more than what happened, and when.
MEMORY_WAS_FULL = ("[manifold] While this ran, the main memory of the machine "
                   "(not of the GPU) was full, and Linux ended:")


def ended_for_memory(since: str) -> str:
    """Shell that prints the names of the programs that Linux ended for lack
    of memory since then, in one line. Without single quotes."""
    return (f'journalctl -k -q -o cat --since "@{since}" 2>/dev/null | '
            r'sed -n "s/.*ut of memory: Killed process [0-9]* (\([^)]*\)).*/\1/p" '
            '| sort -u | head -n 5 | paste -sd " " -')


def note_full_memory(to: str = "") -> str:
    """Shell for right after work that began at $began (parts of a second too, or
    the command before this one had its reason here, Phase 293): when it failed
    and memory was full meanwhile, that goes to its output, or `to` a file.
    It stands inside single quotes, so there are none in it. The pause: the
    log is written a moment after the program has ended."""
    return ('code=$?; if [ $code != 0 ]; then [ $code = 137 ] && sleep 0.3; '
            f'ended=$({ended_for_memory("$began")}); '
            f'[ "$ended" ] && echo "{MEMORY_WAS_FULL} $ended"{to}; fi; '
            '(exit $code)')


def launch_line(handle: str) -> str:
    """The one shell line that starts an uploaded script detached, once, and
    prints its pid.

    The user's command is ALREADY on the box (sent as raw bytes over SFTP);
    only the generated handle is interpolated here. setsid detaches from the
    SSH session so the connection closing cannot kill the work; </dev/null so
    nothing blocks on stdin; the wrapper writes the exit code to
    <handle>.exit as its last act, which is the difference between "exited 1"
    and "vanished" later.

    ONLY setsid goes into the background, with all of its output redirected.
    An SSH command ends when nothing holds its output any more. The line used
    to read `mkdir ... && setsid ... &`, which puts the whole list in the
    background: the shell that waited for setsid held the output, so the
    answer came when the work was done, or not at all (Phase 136).

    ONCE: mkdir makes the .started directory or fails, also when two lines
    arrive together. Sent again for the same handle, because the answer to
    the first was lost, the line starts nothing and prints the same pid.
    """
    at = f"{REMOTE_DIR}/{handle}"
    work = (f"began=$(date +%s.%N); bash {at}.sh; {note_full_memory()}; "
            f"{keep_code(f'{at}.code', f'{at}.exit')}")
    return (
        f'if mkdir {at}.started; then mv {at}.new {at}.sh; '
        f'{ROOM_FOR_CODE}{at}.code; '
        f"setsid bash -c '{work}' "
        f'</dev/null >{at}.log 2>&1 & '
        f'echo $! > {at}.pid; fi; '
        f'cat {at}.pid'
    )


def probe_line(handle: str, after: int = 0) -> str:
    """One command that answers: how did/does <handle> stand, plus the end of
    what its log has after byte `after`. Parsed by parse_probe; the sentinel
    keeps state and log apart, and has the log's size and the first byte that
    follows. A log that is shorter than `after` was emptied: it is read from
    its start.

    "Is it alive" is asked BEFORE "has it an exit code". The other way
    round, a command that ends between the two questions has no exit file
    at the first and no process at the second, and is called vanished."""
    at = f"{REMOTE_DIR}/{handle}"
    return (
        f'alive=; kill -0 "$(cat {at}.pid 2>/dev/null)" 2>/dev/null && alive=1; '
        f'if [ -s {at}.exit ]; then echo "EXIT $(cat {at}.exit)"; '
        f'elif [ "$alive" ]; then echo RUNNING; else echo VANISHED; fi; '
        f'[ -s {at}.err ] && echo ---MANIFOLD-ERR--- && tail -c {LOG_TAIL_CHARS} {at}.err; '
        f'size=$(($(wc -c 2>/dev/null <{at}.log || echo 0))); from={int(after)}; '
        f'[ $from -gt $size ] && from=0; '
        f'[ $((size - from)) -gt {LOG_READ_BYTES} ] && from=$((size - {LOG_READ_BYTES})); '
        f'echo "---MANIFOLD-LOG--- $size $from"; '
        f'tail -c +$((from + 1)) {at}.log 2>/dev/null | head -c $((size - from))'
    )


# -- a command somebody waits for (run_command, Phase 141) -------------------

# What is sent back of one stream when it is longer: this much of each end.
# The answer has at most 65,536 characters of it, of up to 4 bytes each.
RUN_END_BYTES = 256 * 1024
# Added to the time a command gets, for the way there and back.
RUN_LINK_SECONDS = 5.0

# $1 is where its files go, $2 the command, $3 how many seconds to wait, $4
# the handle. The command runs as it would without all this (bash -c, in the
# home directory), only that its output goes to files and that it has a
# session of its own. So it goes on when nobody waits any more, and nobody
# has to hold an SSH channel open for it.
#
# Waiting is reading from a pipe (.end) that the command's wrapper writes to
# as its last act: an answer comes at once, not at the next look. Both open
# it for reading and writing (<>), so neither waits for the other to do so.
#
# A box without room for the output runs the command directly. That is when
# somebody has to look what filled the disk.
_RUN_SCRIPT = r"""
at=$1
(umask 077; mkdir -p "${at%/*}" && head -c 65536 /dev/zero >"$at.log" &&
  : >"$at.log" && : >"$at.err" && ROOM"$at.code" &&
  mkfifo "$at.end" && command -v setsid) >/dev/null 2>&1 ||
  { rm -f "$at".* 2>/dev/null; exec bash -c "$2"; }
exec 3<>"$at.end"
setsid bash -c 'began=$(date +%s.%N); bash -c "$2" >>"$1.log" 2>>"$1.err"; NOTE; KEEP
  [ -p "$1.end" ] && echo 1<>"$1.end"' _ "$at" "$2" </dev/null >/dev/null 2>&1 3>&- &
echo $! >"$at.pid"
read -t "$3" -u 3
if [ -s "$at.exit" ]; then state="EXIT $(cat "$at.exit")"; else state="RUNNING $(cat "$at.pid")"; fi
out=$(($(wc -c <"$at.log"))); err=$(($(wc -c <"$at.err")))
echo "MANIFOLD-RUN $4 $state $out $err"
ends() {
  if [ "$2" -eq 0 ]; then return
  elif [ "$2" -le $((2 * END)) ]; then head -c "$2" "$1"
  else head -c END "$1"; head -c "$2" "$1" | tail -c END; fi
}
ends "$at.log" "$out"; ends "$at.err" "$err" >&2
case $state in EXIT*) rm -f "$at".*;; esac
""".replace("END", str(RUN_END_BYTES)).replace("ROOM", ROOM_FOR_CODE).replace(
    "KEEP", keep_code('"$1.code"', '"$1.exit"')).replace(
    "NOTE", note_full_memory(' >>"$1.err"'))


def run_line(handle: str, command: str, seconds: float) -> str:
    """The shell line that runs a command and waits for it, `seconds` at
    most. Then it answers either way; what is still running goes on, and is
    a detached command like the others, with the same files. Of one that
    ended nothing is left. Its answer is for parse_run."""
    args = " ".join(shlex.quote(arg) for arg in (
        command, str(max(1, math.ceil(seconds))), handle))
    return f'bash -c {shlex.quote(_RUN_SCRIPT)} _ {REMOTE_DIR}/{handle} {args}'


class Run(NamedTuple):
    exit_code: int | None           # None: it is still running
    pid: int | None                 # only while it is running
    stdout: str
    stderr: str
    stdout_left_out: int = 0        # bytes in the middle that were not sent
    stderr_left_out: int = 0


def parse_run(handle: str, exit_status: int, stdout: str, stderr: str) -> Run:
    """What run_line's answer says. Without its first line the command was run
    directly, and the answer is its own."""
    first, _, rest = stdout.partition("\n")
    said = first.split()
    if said[:2] != ["MANIFOLD-RUN", handle] or len(said) != 6:
        return Run(exit_status, None, stdout, stderr)
    state, number, out, err = said[2], *map(int, said[3:])
    ended = state == "EXIT"
    return Run(number if ended else None, None if ended else number, rest, stderr,
               max(0, out - 2 * RUN_END_BYTES), max(0, err - 2 * RUN_END_BYTES))


def pids_alive_line(pid_by_handle: dict[str, int]) -> str:
    """One command that echoes the handle of every still-running pid.

    Fed to the telemetry loop's probe: N open handles cost one round trip,
    not N. An exit file decides, so a finished command reports its real code
    even if the pid was recycled by something else. The pid is asked first
    all the same, for the reason in probe_line.
    """
    d = REMOTE_DIR
    checks = [
        f'alive=; kill -0 {int(p)} 2>/dev/null && alive=1; '
        f'if [ -s {d}/{h}.exit ]; then echo "{h} EXIT $(cat {d}/{h}.exit)"; '
        f'elif [ "$alive" ]; then echo {h}; '
        f'else echo "{h} VANISHED"; fi'
        for h, p in pid_by_handle.items()
    ]
    return "; ".join(checks)


class Probe(NamedTuple):
    state: str                      # running | exited | vanished | unknown
    exit_code: int | None
    log: str                        # see log_end
    log_bytes: int | None = None    # the log's size; None: the box did not say
    errors: str = ""                # the end of its stderr, if that is kept apart


def parse_probe(stdout: str, after: int = 0) -> Probe:
    """What probe_line's output says.

    Anything malformed is "unknown" - a parse failure must not be reported
    as any state of the command.
    """
    head, _, rest = stdout.partition("---MANIFOLD-LOG---")
    numbers, _, log = rest.partition("\n")
    size = None
    left_out = 0
    if len(parts := numbers.split()) == 2 and all(p.isdigit() for p in parts):
        size, start = int(parts[0]), int(parts[1])
        left_out = max(0, start - after)
    log = log_end(log, left_out if after else None)
    head, _, errors = head.partition("---MANIFOLD-ERR---\n")
    errors = log_end(errors)
    verdict = head.strip().splitlines()[-1].strip() if head.strip() else ""
    if verdict == "RUNNING":
        return Probe("running", None, log, size, errors)
    if verdict == "VANISHED":
        return Probe("vanished", None, log, size, errors)
    if verdict.startswith("EXIT"):
        try:
            return Probe("exited", int(verdict.split()[1]), log, size, errors)
        except (IndexError, ValueError):
            pass
    return Probe("unknown", None, log, size, errors)


def log_end(text: str, left_out: int | None = None) -> str:
    """The newest lines of a log, as a terminal shows them: a progress bar
    writes its line again and again with a carriage return in between, and
    only its last state is left.

    `left_out` is given when the reader asked for everything since the last
    time: how many bytes before `text` were not read. What is missing then is
    said in the first line."""
    ending = "\n" if text.endswith("\n") else ""
    lines = text.removesuffix("\n").split("\n")
    kept: list[str] = []
    room, cut = LOG_TAIL_CHARS, 0
    for n in range(len(lines) - 1, -1, -1):
        states = [state for state in lines[n].split("\r") if state.strip()]
        line = states[-1] if states else ""
        if len(kept) == LOG_TAIL_LINES or (kept and len(line) >= room):
            cut = sum(len(line.encode()) + 1 for line in lines[:n + 1])
            break
        if len(line) > room:
            cut = len(line) - room
            line = line[-room:]
        kept.append(line)
        room -= len(line) + 1
    shown = "\n".join(reversed(kept)) + ending
    if left_out is not None and left_out + cut:
        shown = (f"[about {left_out + cut:,} bytes of new output before this are "
                 f"left out; the whole log is on the instance]\n{shown}")
    return shown


async def why_it_failed(conn, handle: str, exit_code: int | None) -> str | None:
    """What the end of its log says about a command that ended with this code, as
    one sentence without the secrets in it (Phase 411). None: it did not fail, or
    nobody can tell. Asked once, when it ended: the log goes with the machine."""
    if not exit_code:
        return None
    try:
        _code, stdout, _err = await conn.run(probe_line(handle), timeout=START_TIMEOUT_SECONDS)
    except ConnectionError:
        return None
    probe = parse_probe(stdout)
    lines = [*probe.log.splitlines(), *probe.errors.splitlines()]
    for line in lines:
        if line.startswith(MEMORY_WAS_FULL):
            return line.removeprefix("[manifold] ")
    return what_the_log_says(lines, exit_code).removeprefix(". ") or None


async def wait_until_ended(connection, handle: str, pid: int,
                           seconds: float) -> None:
    """Return when the command has ended, or after `seconds`.

    `connection()` gives the instance's connection as it is now. One that is
    down for a moment is waited for; None means that Manifold has none for
    this instance any more, and there is nothing to wait for."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + seconds
    while (conn := connection()) is not None:
        if conn.ssh_connection() is not None:
            try:
                _code, stdout, _err = await conn.run(
                    pids_alive_line({handle: pid}), timeout=START_TIMEOUT_SECONDS)
                if handle in parse_pids_alive(stdout)[1]:
                    return
            except ConnectionError:
                pass                # asked again while there is time
        left = deadline - loop.time()
        if left <= 0:
            return
        await asyncio.sleep(min(WAIT_POLL_SECONDS, left))


def parse_pids_alive(stdout: str) -> tuple[set[str], dict[str, int | None]]:
    """(handles still running, {handle: exit_code|None for settled ones}).

    A handle absent from BOTH is unknown this pass - reported as neither
    alive nor settled, and probed again next time. None as an exit code
    means "vanished": it ended, and how is not knowable.
    """
    alive: set[str] = set()
    settled: dict[str, int | None] = {}
    for line in stdout.splitlines():
        parts = line.strip().split()
        if not parts or not HANDLE_RE.match(parts[0]):
            continue
        if len(parts) == 1:
            alive.add(parts[0])
        elif parts[1] == "EXIT" and len(parts) >= 3:
            try:
                settled[parts[0]] = int(parts[2])
            except ValueError:
                continue
        elif parts[1] == "VANISHED":
            settled[parts[0]] = None
    return alive, settled


class DetachedStartRejected(Exception):
    """A start that must not proceed, carrying the HTTP status a route maps
    it to (the same shape as the orchestrator's LaunchRejected)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


async def start_detached(conn, db, *, instance_id: str, command: str,
                         note: str, created_by: str | None,
                         handle: str | None = None) -> dict:
    """Write the command to the box, launch it detached, register the row.

    Returns {"handle", "pid"}. Raises ConnectionError if the script could not
    be sent (nothing was started), and DetachedStartRejected when the
    open-handle cap is reached (409) or the box did not say that it started
    (502; it may have).

    SHARED ON PURPOSE (Phase 104). Two callers start detached work: the
    run-detached route, and the launch-bootstrap sweep in the dispatcher.
    The sequence - SFTP the script, setsid it, read the pid, insert the row
    - is the same one either way, and a second copy of it is a second place
    for them to drift. The sweep goes through here rather than through the
    HTTP route: a background loop calling its own app over the network to
    reach logic that lives one import away is a needless dependency on the
    server being reachable from inside itself.

    Deliberately NOT covered here: audit, activity touch, notifications.
    Those differ per caller - the bootstrap's audit line may not carry the
    script's content - so each caller writes its own.

    WHEN THE ANSWER IS LOST. The work can be running although nobody heard
    that it started: the link stalled, or this process died before the row
    was written. A caller that must not start anything twice passes its own
    `handle`, the same one each time (bootstrap.handle_for). The box starts
    a handle once, so trying again registers what is already running.
    """
    if len(db.open_detached(instance_id)) >= MAX_OPEN_PER_INSTANCE:
        raise DetachedStartRejected(
            409, f"{MAX_OPEN_PER_INSTANCE} detached commands are "
                 f"already open on {instance_id}; wait for some to "
                 f"finish or check their status")
    handle = handle or new_handle()

    async def script_bytes():
        yield command.encode()

    await conn.sftp_write(upload_sftp_path(handle), script_bytes())
    pid, problem = None, ""
    for _ in range(2):              # asked again, a lost answer is there
        try:
            _code, stdout, stderr = await conn.run(
                launch_line(handle), timeout=START_TIMEOUT_SECONDS)
            pid = int(stdout.strip().splitlines()[-1])
            break
        except ConnectionError as exc:
            problem = str(exc)
        except (ValueError, IndexError):
            # The first line of stderr is the cause, the rest follows from it.
            problem = (f"it printed no pid (stdout {stdout[-200:]!r}, "
                       f"stderr {stderr[:300]!r})")
    if pid is None:
        files = f"~/.manifold/detached/{handle}"
        raise DetachedStartRejected(
            502, f"{instance_id} did not say whether this started: {problem}. "
                 f"It may be running, so look before you start it again: "
                 f"run_command with `cat {files}.pid {files}.log`. No such "
                 f"file means that it never started.")
    db.create_detached(handle=handle, instance_id=instance_id,
                       command=command, note=note, created_by=created_by,
                       pid=pid)
    return {"handle": handle, "pid": pid}
