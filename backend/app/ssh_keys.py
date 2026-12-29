"""Which SSH key of this computer opens a machine (Phase 431).

A cloud puts a PUBLIC key on the machine that it starts. Manifold logs in with
the private half, which has to be on this computer: without it the machine
boots, bills, and nobody can use it. So the two are compared before a launch.

A private key is read here, as `ssh` itself does it, to learn its public half.
Nothing of it is kept, logged or returned but the name of its file.
"""

from __future__ import annotations

import base64
import os
import socket
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import asyncssh

FOLDER = "~/.ssh"
OWN_KEY = "manifold_ed25519"        # the one that Manifold makes when there is none
# The order in which `ssh` tries its own.
USUAL = ("id_ed25519", "id_ecdsa", "id_rsa", OWN_KEY)
MOST_BYTES = 64 * 1024
MOST_FILES = 200
# An sshd ends the connection after six keys that do not fit, and the ones of
# the ssh-agent count too.
MOST_TRIED = 4


def key_identity(public_key: Any) -> Optional[Tuple[str, str]]:
    """(key type, base64 blob) of an OpenSSH public key line, or None.

    Keys are matched on this and never on their name or their trailing
    comment: names are not documented as unique, and a same-named stale
    key would launch a paid machine that Manifold's key cannot open.
    """
    if not isinstance(public_key, str):
        return None
    parts = public_key.split()
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


@dataclass(frozen=True)
class LocalKey:
    path: Path
    public_key: str
    locked: bool = False    # by a passphrase, or on a stick that wants a touch


def _public_line(path: Path) -> str:
    try:
        text = path.with_name(path.name + ".pub").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return text if key_identity(text) else ""


def read_key(path: Path) -> LocalKey | None:
    """The key pair in this file. None: it holds none that we can name."""
    try:
        if not path.is_file() or path.stat().st_size > MOST_BYTES:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if b"PRIVATE KEY-----" not in data:
        return None
    try:
        public = asyncssh.import_private_key(data).export_public_key().decode().strip()
    except Exception:   # noqa: BLE001 - a passphrase, or a format it cannot read
        public = _public_line(path)
        return LocalKey(path, public, locked=True) if public else None
    return LocalKey(path, public, locked=public.startswith("sk-"))


def local_keys(configured: str) -> list[LocalKey]:
    """The one of config.yaml first, then those in ~/.ssh as `ssh` tries them."""
    folder = Path(FOLDER).expanduser()
    try:
        others = sorted(p.name for p in folder.iterdir()
                        if p.suffix != ".pub" and p.name not in USUAL)[:MOST_FILES]
    except OSError:
        others = []
    found: dict[Path, LocalKey] = {}
    for path in (Path(configured).expanduser(), *(folder / name for name in (*USUAL, *others))):
        if path not in found and (key := read_key(path)) is not None:
            found[path] = key
    return list(found.values())


def agent_keys() -> set[str] | None:
    """The base64 blobs of what the ssh-agent holds, which asyncssh asks too.
    None: nobody could ask one."""
    where = os.environ.get("SSH_AUTH_SOCK", "")
    if not where:
        return set() if os.name != "nt" else None
    if not hasattr(socket, "AF_UNIX"):
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as agent:
            agent.settimeout(2.0)
            agent.connect(os.path.expanduser(where))
            agent.sendall(struct.pack(">IB", 1, 11))        # "which keys do you have?"
            with agent.makefile("rb") as answer:
                size, kind, count = struct.unpack(">IBI", answer.read(9))
                if kind != 12 or size > 1024 * 1024:
                    return None
                blobs = set()
                for _ in range(count):
                    blob = answer.read(struct.unpack(">I", answer.read(4))[0])
                    answer.read(struct.unpack(">I", answer.read(4))[0])     # its comment
                    blobs.add(base64.b64encode(blob).decode())
                return blobs
    except (OSError, struct.error):
        return None


class LocalKeys:
    """What this computer can log in with, as it is now. Reads files."""

    def __init__(self, configured: str):
        self.keys = local_keys(configured)
        self._agent = agent_keys()

    def _in_agent(self, public_key: str) -> bool | None:
        identity = key_identity(public_key)
        return None if self._agent is None else bool(identity) and identity[1] in self._agent

    def _of(self, public_key: str) -> list[LocalKey]:
        wanted = key_identity(public_key)
        return [key for key in self.keys if wanted and key_identity(key.public_key) == wanted]

    def opens(self, public_key: str | None) -> bool | None:
        """Can Manifold log in to a machine with this public key? None: the
        cloud did not send the key, or nobody can tell."""
        if key_identity(public_key) is None:
            return None
        ours = self._of(public_key)
        if any(not key.locked for key in ours):
            return True
        held = self._in_agent(public_key)
        return None if held is None and ours else bool(held)

    def file_for(self, public_key: str | None) -> str | None:
        """The file to log in with. None also when only the ssh-agent has it."""
        return next((str(key.path) for key in self._of(public_key or "") if not key.locked), None)

    def locked_file(self, public_key: str | None) -> str | None:
        return next((str(key.path) for key in self._of(public_key or "") if key.locked), None)

    def own(self) -> LocalKey | None:
        """The key that a machine gets when the cloud takes any."""
        return next((key for key in self.keys if self.opens(key.public_key)), None)


def files_to_try(configured: str) -> list[str]:
    """For a machine of which nobody wrote down which key it has."""
    return [str(key.path) for key in local_keys(configured) if not key.locked][:MOST_TRIED]


def make_key() -> LocalKey:
    """A new key pair in ~/.ssh, for a computer that has none that works."""
    folder = Path(FOLDER).expanduser()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / OWN_KEY
    pair = asyncssh.generate_private_key("ssh-ed25519", comment="manifold")
    public = pair.export_public_key().decode().strip()
    # "x": a file that is there already is somebody's key.
    with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(pair.export_private_key())
    path.with_name(path.name + ".pub").write_text(public + "\n", encoding="utf-8")
    return LocalKey(path, public)
