"""A whole folder from an instance as one .tar.gz (Phase 166).

`tar` writes straight into the SSH connection and the bytes go on to the
browser as they come. Nothing is put on the instance's disk, so there is no
limit to the size, and two downloads of one folder have nothing in common.

An agent's download asks for the files it lacks, by name (Phase 177).

What a container wrote can be for root alone; sudo packs it then (Phase 190).

Once a download has begun, a browser can only say that it broke off, not why.
So what can be known before is asked first (`look`), and what is found out
later goes to `on_warning` or is raised for the caller to tell.
"""

from __future__ import annotations

import asyncio
import shlex
from typing import AsyncIterator, Callable

import asyncssh

from .connections import CommandTimeout, when_there_is_room

BLOCK_BYTES = 256 * 1024
NOT_THERE = 44                     # what `look` exits with


class CannotPack(Exception):
    """Carries the HTTP status a route maps it to (as uploads.UploadRefused)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def look_line(path: str) -> str:
    """Shell that prints the first thing in the folder that cannot be read. A
    link counts as itself: what it points to is not packed."""
    return (f"{_real(path)}; [ -e \"$real\" ] || exit {NOT_THERE}; "
            f"find \"$real\" ! -type l ! -readable -print -quit 2>/dev/null")


def pack_line(path: str) -> str:
    return (f"{_real(path)}; cd -- \"$(dirname -- \"$real\")\" && "
            f"exec tar -czf - -- \"$(basename -- \"$real\")\"")


# Packs the files whose names come over stdin.
_PACK_SOME = """
import os, subprocess, sys
folder, names = os.path.realpath(sys.argv[1]), sys.stdin.buffer.read()
places = [os.path.join(os.fsencode(folder), name) for name in names.split(bytes(1)) if name]
ours = all(os.path.islink(p) or os.access(p, os.R_OK) for p in places)
data = (folder + "/").startswith(("/workspace/ephemeral/", "/lambda/nfs/"))
sys.exit(subprocess.run([*["sudo", "-n"] * (data and not ours), "tar", "-czf", "-", "-C", folder,
                         "--no-recursion", "--null", "-T", "-"], input=names).returncode)
"""


def pack_some_line(path: str) -> str:
    return shlex.join(["python3", "-c", _PACK_SOME, path])


def by_sudo(path: str, line: str) -> str:
    """`line` as root, for a folder that really is where jobs write: a link can
    lead to the system's own files."""
    return (f"{_real(path)}; case \"$real\" in /workspace/ephemeral/*|/lambda/nfs/*) "
            f"exec sudo -n sh -c {shlex.quote(line)};; esac; exit 1")


def _real(path: str) -> str:
    # Of a link to a folder ("latest") tar would pack the link and nothing
    # else.
    return f"real=$(readlink -f -- {shlex.quote(path)})"


async def look(conn, path: str) -> bool:
    """Whether only root can read all of the folder. Raises CannotPack when it
    is not there, or a part of it cannot be read and would be missing."""
    try:
        code, out, _err = await conn.run(look_line(path))
        if code == NOT_THERE:
            raise CannotPack(404, f"{path} is not on the instance any more")
        if not out.strip():
            return False
        code, still, _err = await conn.run(by_sudo(path, look_line(path)))
    except CommandTimeout:
        return False               # a very large folder: tar finds out
    if code or still.strip():
        raise CannotPack(
            409, f"{out.splitlines()[0]} cannot be read by the login user, so "
                 f"it would be missing from the download. A container that runs "
                 f"as root may have written it. In the instance's terminal, "
                 f"`sudo chown -R $USER {shlex.quote(path)}` makes the folder "
                 f"readable.")
    return True


async def pack(conn, path: str, on_warning: Callable[[str], None],
               names: list[str] | None = None, *, as_root: bool = False
               ) -> AsyncIterator[bytes]:
    """The archive, as it is made; with `names`, of these files in the folder.
    `as_root` is what `look` said. Raises CannotPack or ConnectionError when it
    is not whole, so that what was sent does not look like it."""
    ssh = conn.ssh_connection()
    if ssh is None:
        raise ConnectionError(f"no SSH connection (state: {conn.state.value})")
    line = pack_some_line(path) if names is not None else pack_line(path)
    try:
        process = await when_there_is_room(lambda: ssh.create_process(
            by_sudo(path, line) if as_root else line, encoding=None))
    except asyncssh.ChannelOpenError as exc:
        raise ConnectionError(f"the instance did not take the command: {exc}")
    saying = asyncio.create_task(_last_words(process.stderr))
    try:
        if names is not None:
            # With ./ in front no name is an option.
            process.stdin.write(b"".join(f"./{name}\0".encode() for name in names))
            process.stdin.write_eof()
        while block := await process.stdout.read(BLOCK_BYTES):
            yield block
        said = await saying
        await process.wait()
        if process.exit_status is None:
            raise ConnectionError("the connection was lost before all of it came")
        if process.exit_status == 1:
            # Files changed or went away while tar read them.
            on_warning(said)
        elif process.exit_status:
            raise CannotPack(502, f"tar failed: {said}")
    except asyncssh.Error as exc:
        raise ConnectionError(f"the connection was lost: {exc}")
    finally:
        saying.cancel()
        process.close()            # nobody reads any more: tar ends as well


async def _last_words(stream) -> str:
    """All of it has to be taken, or tar waits. The end of it is kept."""
    said = b""
    while block := await stream.read(4096):
        said = (said + block)[-600:]
    return said.decode(errors="replace").strip()
