"""Is there a newer Manifold? Asked once a day (Phase 142).

A release repairs faults that cost money or work, and nobody who has the app
installed heard of one. This asks GitHub for the number of the newest release
and says so in the bell and under Settings. It downloads and installs nothing.

The one request says nothing about the person or this computer. It is not
sent at all while the "newer version" notification is switched off.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time

import httpx

logger = logging.getLogger("manifold.updates")

LATEST_URL = "https://api.github.com/repos/Somnora/Manifold/releases/latest"
PAGE_URL = "https://github.com/Somnora/Manifold/releases/latest"

# A backend under --reload starts every few seconds; it should not ask each time.
FIRST_AFTER_SECONDS = 60.0
LOOK_EVERY_SECONDS = 3600.0         # is it time yet, and is it switched on
ASK_EVERY_SECONDS = 24 * 3600.0
TOLD_KEY = "update_told"            # in the database: the version last told


async def latest_release() -> str:
    """The newest release's tag, such as "v0.3.2". Drafts and pre-releases
    are not among them."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(LATEST_URL, headers={
            "Accept": "application/vnd.github+json", "User-Agent": "Manifold"})
        resp.raise_for_status()
        return resp.json()["tag_name"]


def numbers(version: str | None) -> tuple[int, ...] | None:
    """"v0.3.10" as (0, 3, 10); None for anything that is not such a version."""
    found = re.fullmatch(r"v?(\d{1,6})\.(\d{1,6})\.(\d{1,6})", version or "")
    return tuple(map(int, found.groups())) if found else None


class UpdateCheck:
    """`fetch` is latest_release, or None where nothing may be asked: in mock
    mode and in tests."""

    def __init__(self, current: str, fetch, db, notifier, preferences):
        self.current = current
        self._fetch = fetch
        self._db = db
        self._notifier = notifier
        self._preferences = preferences     # PreferenceStore
        self._task: asyncio.Task | None = None
        self._asked_at: float | None = None
        self.latest: str | None = None

    def start(self) -> None:
        if self._fetch is not None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)

    def state(self) -> dict:
        ours, theirs = numbers(self.current), numbers(self.latest)
        return {
            "current": self.current,
            "latest": self.latest,          # null: not known
            "newer": theirs > ours if ours and theirs else None,
            "asks": self._asks(),
            "page": PAGE_URL,
        }

    def _asks(self) -> bool:
        return (self._fetch is not None
                and self._preferences.get().notifications.update_available)

    async def _run(self) -> None:
        await asyncio.sleep(FIRST_AFTER_SECONDS)
        while True:
            try:
                await self.look()
            except Exception:   # noqa: BLE001 - offline, a rate limit, a new format
                # Asked again at the next look. What was known stays known.
                logger.info("could not ask for the newest version", exc_info=True)
            await asyncio.sleep(LOOK_EVERY_SECONDS)

    async def look(self) -> None:
        """Ask if it is time to, and say so if there is a newer version."""
        now = time.monotonic()
        if not self._asks() or (
                self._asked_at is not None and now - self._asked_at < ASK_EVERY_SECONDS):
            return
        found = numbers(await self._fetch())
        if found is None:
            raise ValueError("the newest release has no version number")
        self._asked_at = now
        self.latest = ".".join(map(str, found))
        # Not notify_once: until Phase 427 that forgot when somebody cleared
        # the bell. Which version was told stands in the preferences instead.
        told = (self._db.get_preferences(TOLD_KEY) or {}).get("version")
        if self.state()["newer"] and told != self.latest and self._notifier.notify(
                "update_available", f"Manifold {self.latest} is available",
                f"You have {self.current}. The link to the new one is at the top of "
                f"Settings.",
                ref=self.latest):
            self._db.set_preferences(TOLD_KEY, {"version": self.latest})
