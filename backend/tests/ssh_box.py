"""A stand-in for a GPU box that real SSH and SFTP connections go to.

The rest of the suite talks to MockSSHConnection, which keeps files in a dict
and cannot break off in the middle of one. Here the server is asyncssh's own,
so what a rename, a hole in a file or a lost connection does is real.
"""

import asyncio

import asyncssh

VOLUME = "/lambda/nfs/manifold-data"


class Box:
    """A GPU box: an SSH server on 127.0.0.1 with its files in a folder."""

    def __init__(self, root):
        self.root = root                       # where its / is on this machine
        self.path(VOLUME).mkdir(parents=True)
        self.links: list = []                  # connections that are up
        self.mounted = True
        self.written = 0                       # bytes that came in over SFTP
        self.may_write = asyncio.Event()
        self.may_write.set()
        self.says: dict[str, bytes] = {}       # what a command prints
        self.fail_at = None                    # the write of this byte fails, once
        self.rate = 0                          # bytes a second, 0: no limit
        self._free_at = 0.0
        self.key = asyncssh.generate_private_key("ssh-ed25519")

    async def __aenter__(self):
        box = self

        class Login(asyncssh.SSHServer):
            def connection_made(self, conn):
                box.links.append(conn)

            def begin_auth(self, username):
                return False                    # nobody else can reach it

        class Files(asyncssh.SFTPServer):
            def __init__(self, chan):
                super().__init__(chan, chroot=str(box.root).encode())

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
        """Only checksums are worked out. The app also sends lines that are
        for a GPU box and must not run on this machine."""
        if process.command in (None, "sleep forever"):    # None: a terminal
            await asyncio.Event().wait()
        if process.command in self.says:
            process.stdout.write(self.says[process.command])
            process.exit(0)
            return
        if not process.command.startswith("head -c "):
            unmounted = (process.command.startswith("mountpoint -q")
                         and not self.mounted)
            process.exit(78 if unmounted else 0)
            return
        done = await asyncio.create_subprocess_shell(
            process.command.replace("/lambda/nfs", f"{self.root}/lambda/nfs"),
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
