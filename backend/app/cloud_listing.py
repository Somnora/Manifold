"""What each cloud says is running (Phase 137).

The Fleet page asks this every two seconds; the cost chip, agents and two
background loops ask it too. Each of them used to ask one cloud after the
other and wait for every answer. In a real outage that took up to three
minutes, and the silent cloud's instances were simply missing: the page said
"Nothing is billing". So:

- All clouds are asked at the same time, and nobody waits longer than
  ANSWER_SECONDS for one.
- A cloud is asked once at a time. Whoever comes while a question is open
  waits for that one, because each can hold a thread until it ends.
- A cloud that does not answer is said to be silent. What it listed last is
  kept and shown with its time. It is only for showing: a launch is closed on
  an answer that came in time, never on this (orchestrator._may_conclude).
- No answer is from before the last thing Manifold started or ended itself. On
  2026-12-16 Lambda had sent its list, then a launch got its instance, and
  Google was still being waited for: the new instance was declared vanished in
  the second it was made, because that list did not have it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field, replace

from .db import utcnow
from .providers.base import ProviderUnavailable, ProviderUnreachable

logger = logging.getLogger(__name__)

# How long a caller waits for one cloud. Most answer in well under a second;
# Google can take a few on its first call.
ANSWER_SECONDS = 8.0
# And while the cloud is silent. Its question stays open and a late answer is
# still written down, but the answer about the other clouds goes out.
SILENT_ANSWER_SECONDS = 1.0
# When a question is given up and asked again. After the Mac woke up, Lambda's
# list once took 30.4 seconds: the request had gone out on a connection that
# was no longer there, and only the client's own limit ended it.
GIVE_UP_SECONDS = 15.0
# A cloud that stays silent is logged again this often. It used to be once per
# question: 14,136 equal lines in four days, and the log keeps only so much.
LOG_AGAIN_SECONDS = 600.0


@dataclass(frozen=True)
class CloudAnswer:
    provider: str
    # What it listed. From a silent cloud: what it listed last.
    instances: list = field(default_factory=list)
    # When that was (UTC). None: it has not answered since Manifold started.
    listed_at: str | None = None
    # Why there is no answer now. None: it answered.
    error: BaseException | None = None

    @property
    def answered(self) -> bool:
        return self.error is None

    @property
    def set_up(self) -> bool:
        """False when the cloud has no key or no project. Then it is not
        silent: nobody expects an answer from it."""
        if getattr(self.error, "code", "") == "manifold/not-configured":
            return False                 # the Lambda client without a key
        return (not isinstance(self.error, ProviderUnavailable)
                or isinstance(self.error, ProviderUnreachable))

    @property
    def problem(self) -> str:
        """The error in words. A timeout of httpx has no text of its own."""
        said = str(getattr(self.error, "message", "") or self.error).strip()
        return (said or type(self.error).__name__)[:300]


@dataclass
class _Question:
    asked: float
    task: asyncio.Task | None = None


class CloudListing:
    def __init__(self, providers, *, clock=time.monotonic):
        self.providers = providers
        self._clock = clock
        self._open: dict[str, _Question] = {}
        # Also the questions nobody waits for any more: asyncio itself does
        # not keep a task alive.
        self._tasks: set[asyncio.Task] = set()
        self._changes = 0
        self._last: dict[str, CloudAnswer] = {}
        self._listed_on: dict[str, str] = {}            # instance id -> cloud
        self._silent: dict[str, BaseException] = {}     # and what was wrong
        self._logged: dict[str, float] = {}

    async def ask(self) -> list[CloudAnswer]:
        """Every registered cloud's answer, in at most ANSWER_SECONDS, or as
        long again when Manifold started or ended something meanwhile."""
        while True:
            changes = self._changes
            answers = await asyncio.gather(*(
                self._ask(name, cloud) for name, cloud in self.providers.items()))
            if changes == self._changes:
                return list(answers)

    async def _ask(self, name: str, cloud) -> CloudAnswer:
        question = self._open.get(name)
        if question is None:
            question = self._open[name] = _Question(self._clock())
            question.task = asyncio.create_task(
                self._listing(name, cloud, question))
            self._tasks.add(question.task)
            question.task.add_done_callback(self._tasks.discard)
        patience = (SILENT_ANSWER_SECONDS if name in self._silent
                    else ANSWER_SECONDS)
        waited = self._clock() - question.asked
        # Not wait_for: that would cancel the question for everyone else.
        done, _ = await asyncio.wait({question.task},
                                     timeout=max(0.0, patience - waited))
        if done:
            return question.task.result()
        waited = self._clock() - question.asked
        return self._no_answer(name, self._silent.get(name) or ProviderUnreachable(
            f"no answer after {waited:.0f} seconds"))

    def changed(self, name: str, *, ended: str | None = None) -> None:
        """Manifold just started an instance on this cloud, or ended the one
        with the id `ended`. Whatever was asked before that is out of date,
        and so is the answer to a question that is still open."""
        self._changes += 1
        self._open.pop(name, None)
        last = self._last.get(name)
        if last and ended:
            self._last[name] = replace(last, instances=[
                box for box in last.instances if box.id != ended])

    def forget(self, name: str) -> None:
        """This cloud is asked with another login or project from now on: what
        it listed before belongs to the other one."""
        self.changed(name)
        self._last.pop(name, None)
        self._silent.pop(name, None)

    def cloud_of(self, instance_id: str) -> str | None:
        """The cloud that listed this instance, if one did since Manifold
        started. For one that Manifold did not launch, nothing else says."""
        return self._listed_on.get(instance_id)

    async def close(self) -> None:
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    async def _listing(self, name: str, cloud,
                       question: _Question) -> CloudAnswer:
        """One question to one cloud. Its answer is written down here, so it
        counts also when everyone who waited for it has left."""
        try:
            async with asyncio.timeout(GIVE_UP_SECONDS):
                instances = await cloud.list_instances()
        except TimeoutError:
            return self._no_answer(name, ProviderUnreachable(
                f"no answer after {GIVE_UP_SECONDS:.0f} seconds"), failed=True)
        except Exception as exc:   # noqa: BLE001 - one cloud's failure is its
            # own; the others are still shown.
            return self._no_answer(name, exc, failed=True)
        finally:
            overtaken = self._open.get(name) is not question
            if not overtaken:
                del self._open[name]
        self._listed_on.update((box.id, name) for box in instances)
        answer = CloudAnswer(name, instances, utcnow())
        if overtaken:
            return answer
        self._last[name] = answer
        if self._silent.pop(name, None) is not None:
            logger.info("%s says again what is running", name)
        return answer

    def _no_answer(self, name: str, error: BaseException, *,
                   failed: bool = False) -> CloudAnswer:
        last = self._last.get(name)
        answer = CloudAnswer(name, last.instances if last else [],
                             last.listed_at if last else None, error)
        if not answer.set_up:
            # A known state, and this runs on a poll: never a warning.
            self._silent.pop(name, None)
            logger.debug("%s is not set up: %s", name, answer.problem)
            return answer
        if failed or name not in self._silent:
            self._silent[name] = error
        now = self._clock()
        if now - self._logged.get(name, float("-inf")) >= LOG_AGAIN_SECONDS:
            self._logged[name] = now
            logger.warning("%s did not say what is running: %s", name,
                           answer.problem)
        return answer
