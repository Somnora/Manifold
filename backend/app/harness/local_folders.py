"""Which folders on this machine agents may work in (Phase 127).

Two lists make one. `harness.local_roots` in config.yaml is edited by hand
and read when the backend starts. The other is kept in the database, so an
admin can allow a folder from Settings or the Workbench and have it count
at once. A local session's folder must be one of these or inside one, and
must still pass every refusal in workspace.refuse_protected_folder.

A path here describes the owner's file system, so only admins see one: the
list is not part of GET /preferences, and the audit log (readable by any
viewer) names a folder by its id.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path

from app.db import utcnow
from app.harness import context_engine as ce
from app.harness.workspace import RootRefused

# Its own row in the preferences table, not a field of preferences.py: GET
# /preferences is readable by viewers and answers that whole object.
STORE_KEY = "harness_local_folders"


def _moved(path: str) -> bool:
    """An added folder is stored as its real path. If that path is a
    symlink now, or goes through one, it names a folder nobody allowed."""
    return os.path.realpath(path) != path


class LocalFolders:
    """The allowed folders. Called on the event loop; anything that may wait
    for a disk to spin up runs in a thread, except roots(), which the
    runtime reads in the same step as the check that needs it."""

    def __init__(self, db, *, configured: Callable[[], Iterable[str]],
                 check: Callable[[str], Path], off_reason: Callable[[], str | None]):
        self._db = db
        self._configured = configured       # harness.local_roots, current settings
        self._check = check                 # the real folder, or RootRefused
        self._off_reason = off_reason       # why no local session can start at all

    def _added(self) -> list[dict]:
        stored = self._db.get_preferences(STORE_KEY) or {}
        return stored.get("folders") or []

    def roots(self) -> list[str]:
        """Every folder a local session may be in, as of now. Sessions are
        checked against it before each tool call, so removing a folder
        reaches the ones that are already running."""
        return [*self._configured(),
                *(f["path"] for f in self._added() if not _moved(f["path"]))]

    async def view(self) -> dict:
        """Every allowed folder, for an admin. `problem` says why an entry
        does not count now, null when nothing is wrong with it."""
        return await asyncio.to_thread(self._view, self._added())

    def _view(self, added: list[dict]) -> dict:
        folders = []
        for entry in self._configured():
            path = os.path.realpath(os.path.expanduser(entry))
            folders.append({"id": None, "path": path, "source": "config",
                            "added_by": None, "added_at": None,
                            "problem": _missing(path)})
        for f in added:
            problem = _missing(f["path"])
            if _moved(f["path"]):
                problem = (f"This path now leads to {os.path.realpath(f['path'])}, which "
                           f"was not allowed. Remove it, then allow the folder you mean.")
            folders.append({**f, "source": "added", "problem": problem})
        return ce.storable_value({"folders": folders, "off_reason": self._off_reason()})

    async def allow(self, path: str, *, principal: str | None) -> dict:
        """Add a folder and return its entry; RootRefused when no session
        could open it. A folder that was already added keeps its entry."""
        if not os.path.isabs(os.path.expanduser(path)):
            raise RootRefused(422, "Give the folder's full path, such as "
                                   "/Users/you/code/my-project or ~/code/my-project.")
        real = str(await asyncio.to_thread(self._check, path))
        if ce.has_lone_surrogate(real):
            raise RootRefused(409, f"{ce.display_name(real)} cannot be allowed: its name "
                                   f"is not valid UTF-8.")
        # No await from here on: two requests at once must not lose an entry.
        added = self._added()
        for folder in added:
            if folder["path"] == real:
                return folder
        folder = {"id": f"folder_{uuid.uuid4().hex[:12]}", "path": real,
                  "added_by": principal or "api", "added_at": utcnow()}
        self._save([*added, folder])
        self._audit(principal, "harness_local_folder_allowed", folder["id"])
        return folder

    def remove(self, folder_id: str, *, principal: str | None) -> bool:
        """Stop allowing an added folder. False when no entry has that id (a
        folder from config.yaml has none: it is removed there)."""
        added = self._added()
        kept = [f for f in added if f["id"] != folder_id]
        if len(kept) == len(added):
            return False
        self._save(kept)
        self._audit(principal, "harness_local_folder_removed", folder_id)
        return True

    def _save(self, folders: list[dict]) -> None:
        self._db.set_preferences(STORE_KEY, {"folders": folders})

    def _audit(self, principal: str | None, action: str, folder_id: str) -> None:
        self._db.record_audit(principal or "api", action, json.dumps({"folder_id": folder_id}))


def _missing(path: str) -> str | None:
    return None if os.path.isdir(path) else "Manifold finds no folder here now."
