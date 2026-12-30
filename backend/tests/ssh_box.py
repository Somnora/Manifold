"""A stand-in for a GPU box that real SSH and SFTP connections go to.

The rest of the suite talks to MockSSHConnection, which keeps files in a dict
and cannot break off in the middle of one. Here the server is asyncssh's own,
so what a rename, a hole in a file or a lost connection does is real.
"""

import asyncio
import contextlib
import math
import os
import shutil
import subprocess
import sys

import asyncssh

VOLUME = "/lambda/nfs/manifold-data"
SCRATCH = "/workspace/ephemeral"
HOME = "/home/ubuntu"


class Box:
    """A GPU box: an SSH server on 127.0.0.1 with its files in a folder."""

    def __init__(self, root):
        self.root = root                       # where its / is on this machine
        self.path(VOLUME).mkdir(parents=True)
        self.links: list = []                  # connections that are up
        self.mounted = True
        self.written = 0                       # bytes that came in over SFTP
        self.sent = 0                          # and that went out
        self.break_at = None                   # its links break at this byte, once
        self.on_read = None                    # called with where each read begins
        self.may_read = asyncio.Event()
        self.may_read.set()
        self.may_write = asyncio.Event()
        self.may_write.set()
        self.says: dict[str, bytes] = {}       # what a command prints
        self.unpacked: list[str] = []          # the commands that unpacked
        self.unpacking_fails = b""             # what they say when they fail
        self.fail_at = None                    # the write of this byte fails, once
        self.rate = 0                          # bytes a second, 0: no limit
        self.max_sessions = math.inf           # at the same time on one link
        self.turned_away = 0                   # sessions that were too many
        self.transfers: list = []              # each SFTP session there has been
        self._free_at = 0.0
        self.key = asyncssh.generate_private_key("ssh-ed25519")

    async def __aenter__(self):
        box = self

        class Login(asyncssh.SSHServer):
            def connection_made(self, conn):
                box.links.append(conn)
                opened = conn._process_session_open

                def as_sshd_does(packet):       # with its MaxSessions
                    if len(conn._channels) >= box.max_sessions:
                        box.turned_away += 1
                        raise asyncssh.ChannelOpenError(
                            asyncssh.OPEN_CONNECT_FAILED, "open failed")
                    return opened(packet)

                conn._process_session_open = as_sshd_does

            def begin_auth(self, username):
                return False                    # nobody else can reach it

        class Files(asyncssh.SFTPServer):
            def __init__(self, chan):
                super().__init__(chan, chroot=str(box.root).encode())
                box.transfers.append(chan)

            async def read(self, file, offset, size):
                await box.may_read.wait()
                if box.on_read:
                    box.on_read(offset)
                if box.break_at is not None and offset + size > box.break_at:
                    box.break_at = None
                    box.break_links()
                    raise asyncssh.SFTPConnectionLost("the link broke")
                data = super().read(file, offset, size)
                box.sent += len(data)
                return data

            async def write(self, file, offset, data):
                await box.may_write.wait()
                if box.rate:
                    now = asyncio.get_running_loop().time()
                    box._free_at = max(now, box._free_at) + len(data) / box.rate
                    await asyncio.sleep(box._free_at - now)
                if (box.fail_at is not None
                        and offset <= box.fail_at < offset + len(data)):
                    box.fail_at = None
                    raise asyncssh.SFTPFailure("no space left on device")
                box.written += len(data)
                return super().write(file, offset, data)

        self.server = await asyncssh.listen(
            "127.0.0.1", 0, server_factory=Login, server_host_keys=[self.key],
            process_factory=self._run, sftp_factory=Files, encoding=None)
        self.port = self.server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc):
        self.break_links()
        self.server.close()

    async def _run(self, process):
        """Only checksums are worked out and archives unpacked. The app also
        sends lines that are for a GPU box and must not run on this machine."""
        if process.command in (None, "sleep forever"):    # None: a terminal
            await asyncio.Event().wait()
        if process.command in self.says:
            process.stdout.write(self.says[process.command])
            process.exit(0)
            return
        command = process.command
        if command.startswith("python3 -c ") and "tarfile" in command:
            self.unpacked.append(command)
            if self.unpacking_fails:
                process.stderr.write(self.unpacking_fails)
                process.exit(1)
                return
            command = command.replace("python3", sys.executable, 1)
        elif command.startswith("sudo "):
            process.stderr.write(b"sudo: a password is required")
            process.exit(1)
            return
        elif not process.command.startswith(("head -c ", "if [ -e ", "rmdir ", "test -d ")):
            unmounted = (process.command.startswith("mountpoint -q")
                         and not self.mounted)
            process.exit(78 if unmounted else 0)
            return
        done = await asyncio.create_subprocess_shell(
            command.replace("/lambda/nfs", f"{self.root}/lambda/nfs"),
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await done.communicate()
        process.stdout.write(out)
        process.stderr.write(err)
        process.exit(done.returncode)

    async def connect(self, *_args, **_kwargs):
        return await asyncssh.connect(
            "127.0.0.1", self.port, username="ubuntu", known_hosts=None,
            client_keys=None, config=None, agent_path=None)

    def break_links(self) -> None:
        for link in self.links:
            link.abort()
        self.links.clear()

    def path(self, remote: str):
        return self.root / remote.lstrip("/")


def rsync_script(first: str = "", then: str = "") -> str:
    """This machine's own rsync as a script, with something before or after it.
    The one that comes with macOS does not know every option."""
    return f"""real={shutil.which('rsync')}
[[ " $* " == *" --server "* ]] && exec $real "$@"     # started by itself
{first}
if [[ $($real --version) == openrsync* ]]; then
    for said; do
        shift
        case $said in
            --info=*) set -- "$@" --stats ;;
            --ignore-missing-args) ;;
            *) set -- "$@" "$said" ;;
        esac
    done
fi
$real "$@" || exit
{then}"""


class GpuBox(Box):
    """A box where the Python that Manifold sends really runs, with the box's
    folders in place of the machine's. `tools` comes first on its PATH: what a
    test machine lacks, such as nvidia-smi, is a small script there."""

    def __init__(self, root):
        super().__init__(root)
        self.tools = root / "tools"
        self.tools.mkdir()
        for folder in (SCRATCH, HOME):
            self.path(folder).mkdir(parents=True)
        self.tool("python3", f'exec {sys.executable} "$@"')
        self.sudo(False)
        self.closed = root / "closed"
        self.closed.touch()
        self.asked: list[str] = []             # the commands that ran
        self.ended = None                      # the last one's exit code
        self.passed_on = 0                     # bytes that commands have said
        self.break_after = math.inf            # its links break at this one, once

    def tool(self, name: str, script: str) -> None:
        (self.tools / name).write_text(f"#!/bin/bash\n{script}\n")
        (self.tools / name).chmod(0o755)

    async def __aexit__(self, *exc):
        await super().__aexit__(*exc)
        # The closed folders and copies of them: pytest deletes them later.
        subprocess.run(["chmod", "-R", "u+rwX", str(self.root)], capture_output=True)

    def for_root_alone(self, remote: str) -> None:
        """As a file or folder that a container made: root's, and private."""
        with self.closed.open("ab") as names:
            names.write(os.fsencode(self.path(remote)) + b"\n")
        self.path(remote).chmod(0)

    def sudo(self, works: bool) -> None:
        """Whether the login user has sudo without a password. The stand-in
        opens what is for root alone while the command runs."""
        self.tool("sudo", f"""
[ "$1" = -n ] && shift || exit 9
all() {{ while read -r name; do chmod "$1" "$name"; done < {self.root}/closed; }}
all u+rwx; "$@"; code=$?; all 0; exit $code""" if works else
                  "echo 'sudo: a password is required' >&2; exit 1")

    def runs(self, command: str) -> bool:
        return command.startswith(("python3 -c ", "sudo -n "))

    async def _run(self, process):
        command = process.command or ""
        if not self.runs(command):
            return await super()._run(process)
        self.asked.append(command)
        for folder in (SCRATCH, "/lambda/nfs"):
            command = command.replace(folder, str(self.path(folder)))
        done = await asyncio.create_subprocess_shell(
            command, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={"HOME": str(self.path(HOME)), "PATH": f"{self.tools}:/usr/bin:/bin",
                 "COPYFILE_DISABLE": "1"})     # a Mac's tar adds files of its own
        typing = asyncio.create_task(self._type(process.stdin, done.stdin))
        try:
            await asyncio.gather(self._pass_on(done.stdout, process.stdout),
                                 self._pass_on(done.stderr, process.stderr))
            self.ended = await done.wait()
            process.exit(done.returncode)
        except (BrokenPipeError, ConnectionError):
            # Nobody waits for the answer. As under sshd, the next thing it
            # writes ends it.
            done._transport.close()
            self.ended = await done.wait()
        finally:
            typing.cancel()

    async def _type(self, source, to) -> None:
        with contextlib.suppress(OSError, asyncssh.Error):
            while block := await source.read(65536):
                to.write(block)
                await to.drain()
            to.close()

    async def _pass_on(self, source, to) -> None:
        while block := await source.read(65536):
            if self.passed_on + len(block) > self.break_after:
                self.break_after = math.inf
                self.break_links()
            to.write(block)
            await to.drain()
            self.passed_on += len(block)
