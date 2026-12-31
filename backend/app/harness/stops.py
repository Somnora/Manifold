"""What the bell says when an agent session comes to rest (Phase 591). Pure.

Every role reads the bell, and a local session is the admin's: so its id and the
kind of stop, never its title, its folder or the sentence in last_error."""

from __future__ import annotations

from app.harness.approvals import duration_words
from app.harness.persistence import RESTART_CAUSE

# Whoever waits for a shorter answer than this is still looking at it.
WORTH_A_BELL_SECONDS = 120

# Why a session paused without being asked to. The Workbench says more
# (dashboard/lib/sessionStatus.ts); a test holds the two lists together.
PAUSED = {
    RESTART_CAUSE: "Manifold ended while it was working. Resume lets it go on where it "
                   "stopped.",
    "step_limit_reached": "It made as many model calls as one run may make. Resume gives it "
                          "another run.",
    "repeated_failure": "It kept repeating a call that fails. Say what to try instead, or "
                        "resume.",
    "tool_call_not_run": "It kept writing tool calls that cannot be run. Resume lets it try "
                         "again.",
    "no_answer": "It stopped without an answer. Send a message to go on.",
    "token_budget_reached": "Its token limit is used up. Raise it under Limits beside the "
                            "conversation, then resume.",
    "spend_limit_reached": "Its GPU spend limit is reached. Raise it under Limits beside the "
                           "conversation, then resume.",
    "context_exhausted": "The conversation no longer fits what its model reads. Change the "
                         "model, or fork from an earlier step.",
    "access_revoked": "It may no longer use something that it needs. The session says what.",
}


def bell(sid: str, status: str, reason: str | None,
         seconds: float | None = None) -> tuple[str, str] | None:
    """(title, body), or None when nobody has to hear of it: a person stopped it, or
    the answer came at once. `seconds`: how long the run took, None: not known."""
    if status == "completed":
        if seconds is None or seconds < WORTH_A_BELL_SECONDS:
            return None
        return ("An agent session is done",
                f"Session {sid} answered after {duration_words(round(seconds / 60) * 60)}.")
    if status == "failed":
        return ("An agent session failed",
                f"Session {sid} says why. Resume tries again.")
    if status == "paused" and reason in PAUSED:
        cut = reason == RESTART_CAUSE
        return (f"An agent session {'was cut short' if cut else 'stopped'}",
                f"Session {sid}. {PAUSED[reason]}")
    return None
