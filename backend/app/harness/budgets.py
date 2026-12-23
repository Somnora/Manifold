"""What a session and its helpers have used together (Phase 134). Reads only.

A limit on a session covers the helpers it started, and theirs. A token
budget of 1,000 with four helpers means 1,000 in all; it used to mean 1,000
each, and the coordinator's own count never moved. So every check asks two
questions: what has the whole tree below a session used, and whose limits
does this session count towards? Its own, and those of every session above
it.

Helpers are found through harness_subagents only. A fork is not a helper: it
is a new conversation with limits of its own.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

# A chain longer than this cannot be made (swarm.max_nesting_depth is far
# below it); the bound only keeps a damaged table from looping forever.
_CHAIN_MAX = 32


@dataclass(frozen=True)
class Reached:
    """A limit that is used up, and whose it is."""
    reason: str                   # token_budget_reached | spend_limit_reached
    owner: str                    # the session the limit was set on
    used: float
    limit: float

    def sentence(self, session_id: str) -> str:
        """For last_error: why `session_id` stopped."""
        if self.reason == "token_budget_reached":
            what = f"token budget of {int(self.limit):,}"
            used = f"{int(self.used):,} tokens used"
        else:
            what = f"spend limit of ${self.limit:.2f}"
            used = f"up to ${self.used:.2f} spent"
        whose = ("this session" if self.owner == session_id
                 else f"session {self.owner}, which started this helper,")
        return (f"The {what} set on {whose} is used up ({used}, helpers included). "
                f"Raise it there to go on.")


def with_helpers(db, session_id: str) -> list[str]:
    """The session, its helpers, their helpers and so on."""
    found = [session_id]
    for sid in found:                      # grows while it is read
        found += [row["session_id"] for row in db.list_harness_subagents(parent_session_id=sid)
                  if row["session_id"] not in found]
    return found


def with_coordinators(db, session_id: str) -> list[str]:
    """The session, then every session above it, nearest first."""
    chain = [session_id]
    while len(chain) < _CHAIN_MAX:
        row = db.get_harness_subagent(chain[-1])
        if row is None or row["parent_session_id"] in chain:
            break
        chain.append(row["parent_session_id"])
    return chain


def tokens_used(db, session_id: str) -> tuple[int, bool]:
    """(tokens used by the session and its helpers, partly estimated?)."""
    rows = [db.get_harness_session(sid) for sid in with_helpers(db, session_id)]
    rows = [row for row in rows if row is not None]
    return (sum(row["tokens_used"] or 0 for row in rows),
            any(row["tokens_estimated"] for row in rows))


def spend(db, spend_of: Callable[[str], dict | None], session_id: str) -> dict | None:
    """manifold_ops.spend_for_session, summed over the session and its
    helpers. A sum with an unknown part is unknown (None); `known_upper`
    adds up the parts that are known, so a limit they pass on their own is
    still seen. None when no session's spend can be read."""
    parts = [spend_of(sid) for sid in with_helpers(db, session_id)]
    if any(part is None for part in parts):
        return None

    def total(key: str) -> float | None:
        values = [part.get(key) for part in parts]
        return None if any(v is None for v in values) else round(sum(values), 4)

    return {"spend_usd": total("spend_usd"), "spend_usd_upper": total("spend_usd_upper"),
            "known_upper": round(sum(part.get("spend_usd_upper") or 0.0 for part in parts), 4),
            "launches": sum(part.get("launches") or 0 for part in parts)}


def reached(db, spend_of: Callable[[str], dict | None], session_id: str) -> Reached | None:
    """The first limit that is used up among those `session_id` counts
    towards, or None. A spend nobody can bound does not stop a run here;
    launch_gpu refuses instead, and says why."""
    for owner in with_coordinators(db, session_id):
        row = db.get_harness_session(owner)
        if row is None:
            continue
        budget = row.get("token_budget")
        if budget is not None:
            used, _ = tokens_used(db, owner)
            if used >= budget:
                return Reached("token_budget_reached", owner, used, budget)
        limit = row.get("spend_limit_usd")
        if limit is not None:
            spent = spend(db, spend_of, owner)
            if spent and spent["launches"] and spent["known_upper"] >= limit:
                return Reached("spend_limit_reached", owner, spent["known_upper"], limit)
    return None


def left_for_helper(db, spend_of: Callable[[str], dict | None], session_id: str
                    ) -> tuple[int | None, float | None]:
    """(tokens, dollars) a new helper of `session_id` may still use under
    every limit above it; None: no such limit. Neither is below zero."""
    tokens: list[int] = []
    dollars: list[float] = []
    for owner in with_coordinators(db, session_id):
        row = db.get_harness_session(owner)
        if row is None:
            continue
        if row.get("token_budget") is not None:
            tokens.append(max(0, row["token_budget"] - tokens_used(db, owner)[0]))
        if row.get("spend_limit_usd") is not None:
            spent = spend(db, spend_of, owner)
            dollars.append(max(0.0, row["spend_limit_usd"]
                               - (spent["known_upper"] if spent else 0.0)))
    return min(tokens, default=None), min(dollars, default=None)
