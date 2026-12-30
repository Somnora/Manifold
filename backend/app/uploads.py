"""Putting a file on an instance (Phase 138).

A file arrives as `<name>.part` beside its place and gets its name when all of
it is there. So nothing on the instance ever reads half a file, and an upload
that broke off goes on where it stopped.

A folder arrives as one tar archive (Phase 176), in the same way, and is
unpacked where it lies instead of getting a name.

The bytes go on to the instance as they come in; nothing is collected on this
machine first. Which paths are allowed, and that the volume is really mounted,
is checked by the route before it calls in here.
"""

from __future__ import annotations

import asyncio
import contextlib
import posixpath
import shlex
import stat
from typing import AsyncIterator, Callable

import asyncssh

from .data_safety import EPHEMERAL_ROOT, shell_word

PART = ".part"

# What one write over SFTP carries. It is acknowledged before the next one
# starts. So a connection that breaks can leave holes in the last write and
# nowhere before it, and this is how much is sent again.
WRITE_BYTES = 8 * 1024 * 1024

# It goes over the line in pieces of this size, of which only a few are on the
# way at a time, also with many uploads (WriteTurns in connections.py).
WRITE_PIECE = 128 * 1024

# A sender that tried again after a break waits this long for its first
# request to end: that one still finishes the write it was in.
OTHER_WRITER_SECONDS = 20.0

# How long unpacking may take, besides the time for its bytes. Many small files
# on a network volume are slow, and a dead link is noticed without this limit.
UNPACK_SECONDS = 1800.0


# Said where the login user may not touch something, and Manifold does not
# change that by itself.
NOT_YOURS = (". A container that runs as root may have made it: "
             "`sudo chown -R $USER <path>` on the instance makes it yours")


class UploadRefused(Exception):
    """An upload that must not go on, carrying the HTTP status a route maps
    it to (the same shape as detached.DetachedStartRejected)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


async def arrived(conn, path: str, total: int, *, checksums: bool = False) -> dict:
    """What is on the instance already of a file of `total` bytes.

    `arrived_bytes` is how much of it is there for certain, which is where an
    upload goes on. With `checksums`, `arrived_sha256` is of those bytes, and
    `file_sha256` is of a file that has the name and the size already. The
    sender compares both with its own file: what has arrived may be the start
    of an older version.
    """
    async with conn.sftp() as sftp:
        try:
            finished = await _look(sftp, path)
            part = await _look(sftp, path + PART)
        except asyncssh.SFTPPermissionDenied:
            finished = part = None      # nobody could look; see make_ours
        _refuse_folder(path, finished)
    size = part.size if part is not None and part.size <= total else 0
    result = {"path": path, "arrived_bytes": max(0, size - WRITE_BYTES)}
    if checksums:
        if result["arrived_bytes"]:
            result["arrived_sha256"] = await sha256_there(
                conn, path + PART, result["arrived_bytes"])
        if finished is not None and finished.size == total:
            result["file_sha256"] = await sha256_there(conn, path, total)
    return result


async def receive(conn, path: str, chunks: AsyncIterator[bytes], *,
                  offset: int = 0, total: int | None = None,
                  sha256: str | None = None, unpack: bool = False,
                  earlier: str | None = None,
                  on_write: Callable[[], None] = lambda: None,
                  on_made_ours: Callable[[str], None] = lambda folder: None,
                  ) -> dict:
    """Write `chunks` into the file from `offset` on. The last of `total`
    bytes finishes it; without a `total`, the end of `chunks` does.

    `sha256` is of the whole file. It is compared on the instance before the
    file gets its name. With `unpack` the file is a tar archive: it is unpacked
    into the folder it lies in, and removed. What that folder has besides
    stays, and a file of the same name is replaced.

    A file that has the name already is replaced; with `earlier` it is given
    that name first, and the result says so.

    `on_made_ours` is told the folder when it was root's until now (make_ours).
    """
    async with _only_writer(conn, path):
        async with conn.sftp() as sftp:
            if offset:
                file = await _go_on(sftp, path, offset)
            else:
                try:
                    file = await _begin(sftp, path)
                except asyncssh.SFTPPermissionDenied:
                    folder = posixpath.dirname(path)
                    await make_ours(conn, folder)
                    on_made_ours(folder)
                    file = await _begin(sftp, path)
            at = await _write(conn, file, path, chunks, offset, total, on_write)
            if total is not None and at < total:
                return {"path": path, "arrived_bytes": at, "complete": False}
            there = await _look(sftp, path + PART)
        # The checksum and the unpacking are commands. Whoever keeps a transfer
        # open meanwhile takes two places on the machine: ten uploads at the
        # same time would all wait for each other (when_there_is_room).
        wrong = await _wrong(conn, path + PART, there, at, sha256)
        if unpack and not wrong:
            await _unpack(conn, path + PART, at)
        async with conn.sftp() as sftp:
            if wrong:
                if there is not None:
                    await sftp.remove(path + PART)
                raise UploadRefused(
                    409, f"What arrived for {path} is not the file that was sent: "
                         f"{wrong}. It was removed; send the file again.")
            if unpack:
                await sftp.remove(path + PART)
                return {"path": posixpath.dirname(path), "bytes": at,
                        "complete": True, "unpacked": True}
            moved = await _name(sftp, path, earlier)
            return {"path": path, "bytes": at, "complete": True,
                    **({"earlier": earlier} if moved else {})}


async def discard(conn, path: str) -> bool:
    """Remove what has arrived of an upload that nobody goes on with. False
    when nothing of one is there."""
    async with _only_writer(conn, path), conn.sftp() as sftp:
        if await _look(sftp, path + PART) is None:
            return False
        await sftp.remove(path + PART)
        return True


@contextlib.asynccontextmanager
async def _only_writer(conn, path: str):
    part = path + PART
    give_up = asyncio.get_running_loop().time() + OTHER_WRITER_SECONDS
    while part in conn.uploading:
        if asyncio.get_running_loop().time() > give_up:
            raise UploadRefused(
                409, f"Another upload is writing {part} right now. Two at "
                     f"once would mix their contents.")
        await asyncio.sleep(0.1)
    conn.uploading.add(part)
    try:
        yield
    finally:
        conn.uploading.discard(part)


# Every question to the machine takes as long as the line is slow, and a small
# file is mostly questions (Phase 473). So none is asked twice, and those that do
# not depend on each other go together.
async def _begin(sftp, path: str):
    """The `.part` file, new and empty, in a folder that is there."""
    folder = posixpath.dirname(path)
    there, around = await asyncio.gather(_look(sftp, path), _look(sftp, folder))
    _refuse_folder(path, there)
    if around is None:                         # two trips a level
        await sftp.makedirs(folder, exist_ok=True)
    return await sftp.open(path + PART, "wb")


async def _go_on(sftp, path: str, offset: int):
    """The `.part` file of an upload that goes on at `offset`."""
    part = path + PART
    there = await _look(sftp, part)
    if there is None or there.size < offset:
        raise UploadRefused(
            409, f"{part} holds {there.size if there else 0} bytes, so an "
                 f"upload cannot go on at {offset}.")
    return await sftp.open(part, "r+b")


# Docker makes a folder that a job mounts as root's, and what the job makes in
# it is root's as well: after the first job that mounts datasets/, nobody could
# upload into datasets/ (Phase 192). The folder alone is made the login user's.
# What is in it stays as it is, and a job, being root, still writes there.
#
# Only on the two disks that are for files, and by the folder's real place: a
# link there may lead to /etc. $1 is the folder, $2 the user.
_MAKE_OURS = f"""
place=$(realpath -m -- "$1") || exit 1
case $place/ in
  {EPHEMERAL_ROOT}/*|/lambda/nfs/?*/*) ;;
  *) echo "$place belongs to the system" >&2; exit 1;;
esac
mkdir -p -- "$place" && chown -h -- "$2" "$place"
"""


def make_ours_line(folder: str) -> str:
    return (f"sudo -n sh -c {shlex.quote(_MAKE_OURS)} _ {shlex.quote(folder)} "
            f'"$(id -u)"')


async def make_ours(conn, folder: str) -> None:
    """Make `folder` one that the login user may write into, when it was not."""
    code, _out, err = await conn.run(make_ours_line(folder), timeout=60.0)
    if code:
        raise UploadRefused(
            422, f"The login user may not write into {folder}, and that could "
                 f"not be changed: {err.strip()[-200:] or f'exit {code}'}")


async def _write(conn, file, path: str, chunks: AsyncIterator[bytes], offset: int,
                 total: int | None, on_write: Callable[[], None]) -> int:
    """Closes `file`, and returns where it ends now."""
    at = offset
    try:
        async for block in _blocks(chunks):
            if total is not None and at + len(block) > total:
                raise UploadRefused(
                    400, f"More bytes came in than the {total} that were "
                         f"announced for {path}.")
            await _write_block(conn, file, block, at)
            at += len(block)
            on_write()
    finally:
        await file.close()
    return at


async def _write_block(conn, file, block: bytes, at: int) -> None:
    """Returns when all of it is there."""
    pieces = []
    try:
        for start in range(0, len(block), WRITE_PIECE):
            # One place at a time, so that a small file is behind one piece of
            # each large one and not behind all that those have to send.
            pieces.append(await conn.writes.send(
                lambda start=start: file.write(
                    block[start:start + WRITE_PIECE], at + start)))
        await asyncio.gather(*pieces)
    finally:
        for one in pieces:
            one.cancel()
        await asyncio.gather(*pieces, return_exceptions=True)


async def _wrong(conn, part: str, there, total: int, sha256: str | None) -> str:
    """What is wrong with the file that arrived, or nothing."""
    if there is None or there.size != total:
        return f"it has {there.size if there else 0} bytes instead of {total}"
    if sha256 is not None and await sha256_there(conn, part, total) != sha256:
        return "its SHA-256 is another one"
    return ""


async def _name(sftp, path: str, earlier: str | None) -> bool:
    """True when the one that had the name has the name `earlier` now."""
    part = path + PART
    replaced = await _look(sftp, path)
    if replaced is not None and replaced.permissions is not None:
        # A script that was made executable stays executable.
        await sftp.chmod(part, stat.S_IMODE(replaced.permissions))
    if (moved := replaced is not None and earlier is not None):
        await sftp.posix_rename(path, earlier)
    await sftp.posix_rename(part, path)
    return moved


async def name_folder(conn, arrived: str, path: str, earlier: str) -> bool:
    """Give a folder that has arrived under another name its own. One that has
    the name already is called `earlier` from then on; True when there was one.
    So nothing reads half a folder, or one with the files of two."""
    new, old, before = map(shell_word, (arrived, path, earlier))
    line = (f"if [ -e {old} ] || [ -L {old} ]; then mv -- {old} {before} "
            f"&& echo there; fi && mv -- {new} {old}")
    code, out, err = await conn.run(line, timeout=60.0)
    if code and "Permission denied" in err:
        await make_ours(conn, posixpath.dirname(path))
        code, out, err = await conn.run(line, timeout=60.0)
    if code:
        raise UploadRefused(
            422, f"The folder arrived as {arrived} and could not be given its "
                 f"name {path}: {err.strip()[-200:] or f'exit {code}'}")
    return out.strip() == "there"


async def _unpack(conn, part: str, size: int) -> None:
    folder = posixpath.dirname(part)
    code, _out, err = await conn.run(
        unpack_line(part), timeout=UNPACK_SECONDS + size / 10_000_000)
    if code:
        # What is wrong (a full disk, a file that belongs to root) is not
        # wrong with the archive, and it may have taken an hour to come, so
        # it stays: an agent's next call goes on from it. 422: trying again by
        # itself does not help.
        raise UploadRefused(
            422, f"Not everything could be unpacked into {folder}, so some of "
                 f"its files may be old or missing: {err.strip()[-400:]}"
                 + (NOT_YOURS if "Permission denied" in err else ""))


# Runs on the instance with its own Python. Its tar does not do: since its
# security updates of 2026 Ubuntu's writes nothing into a folder that is a link
# to another disk, and code/data -> /workspace/ephemeral/data is common. (With
# -P it does, and then takes names like /etc/x and ../x as well.)
# - A name that leads out of the folder is refused. The archive's own links come
#   last, so that nothing is written through one of them.
# - A file gets its name when all of it is there.
# - What fails is said at the end, and the rest is unpacked. A full disk ends it.
_UNPACK = """
import errno, os, shutil, sys, tarfile

archive, root = sys.argv[1:]
umask = os.umask(0o077)
os.umask(umask)
failed, links = [], []

def leads_out(name):
    return name.startswith("/") or os.path.normpath(name).split("/")[0] == ".."

def put(member):
    if leads_out(member.name) or ".." in member.name.split("/"):
        raise OSError("its name leads out of the folder")
    target = os.path.join(root, member.name)
    if member.isdir():
        return os.makedirs(target, exist_ok=True)
    folder = os.path.dirname(target)
    os.makedirs(folder, exist_ok=True)
    new = os.path.join(folder, ".manifold-%d.part" % os.getpid())
    try:
        if member.issym():
            if leads_out(os.path.join(os.path.dirname(member.name), member.linkname)):
                raise OSError("it is a link that leads out of the folder")
            os.symlink(member.linkname, new)
        elif member.isreg():
            with open(new, "wb") as file:
                shutil.copyfileobj(tar.extractfile(member), file, 1 << 20)
            os.chmod(new, member.mode & 0o777 & ~umask)
            os.utime(new, (member.mtime, member.mtime))
        else:
            raise OSError("it is no file, folder or link")
        os.replace(new, target)
    finally:
        if os.path.lexists(new):
            os.remove(new)

def attempt(member):
    try:
        put(member)
    except OSError as exc:
        failed.append("%s: %s" % (member.name, exc.strerror or exc))
        return exc.errno not in (errno.ENOSPC, errno.EDQUOT)
    return True

with tarfile.open(archive, "r:") as tar:
    while True:
        member = tar.next()
        if member is None:
            break
        tar.members = []                    # it would keep all of them
        if member.issym():
            links.append(member)
        elif not attempt(member):
            links = []
            break
for member in links:
    attempt(member)
if failed:
    more = "; and %d more" % (len(failed) - 3) if len(failed) > 3 else ""
    sys.exit("; ".join(said[-120:] for said in failed[:3]) + more)
"""


def unpack_line(part: str) -> str:
    return shlex.join(["python3", "-c", _UNPACK, part, posixpath.dirname(part)])


async def _blocks(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """The same bytes, WRITE_BYTES at a time."""
    held = bytearray()
    async for chunk in chunks:
        held += chunk
        while len(held) >= WRITE_BYTES:
            yield bytes(held[:WRITE_BYTES])
            del held[:WRITE_BYTES]
    if held:
        yield bytes(held)


async def _look(sftp, path: str):
    """The file's attributes, or None when there is none."""
    try:
        return await sftp.stat(path)
    except (FileNotFoundError, asyncssh.SFTPNoSuchFile):
        return None


def _refuse_folder(path: str, there) -> None:
    if there is not None and stat.S_ISDIR(there.permissions or 0):
        raise UploadRefused(
            400, f"{path} is a folder on the instance. To put the file into "
                 f"it, end the path with a slash.")


def checksum_line(path: str, size: int) -> str:
    """Shell that prints the SHA-256 of the first `size` bytes of a file."""
    return f"head -c {size} -- {shell_word(path)} | sha256sum"


async def sha256_there(conn, path: str, size: int) -> str:
    """The SHA-256 of the first `size` bytes of a file on the instance."""
    # Generous (10 MB/s): a slow disk must not turn a good upload into a
    # failed one, and a dead link is noticed without this limit.
    line, enough = checksum_line(path, size), 60 + size / 10_000_000
    _code, out, err = await conn.run(line, timeout=enough)
    if "Permission denied" in err:      # and `out` is the sum of nothing
        _code, out, err = await conn.run(f"sudo -n sh -c {shlex.quote(line)}",
                                         timeout=enough)
    digest = out.split()[0] if out.split() else ""
    if len(digest) != 64:
        raise UploadRefused(
            502, f"The instance could not work out the SHA-256 of {path}: "
                 f"{(err or out).strip()[:200] or 'it printed nothing'}")
    return digest
