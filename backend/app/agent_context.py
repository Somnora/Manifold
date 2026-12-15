"""Durable shared agent & swarm session context (Phase 120).

An agent context holds a live session's workspace/GPU/task-graph state so a
reconnecting agent — or sibling subagents inside a swarm — can share structured
state across restarts without storing secrets.

Backed by SQLite (`agent_contexts` table in db.py) when constructed with a
`Database` instance; falls back to a bounded in-memory store when `db=None`
(for standalone unit tests). Bounded two ways: each context expires after
`ttl_seconds` of inactivity, and at most `max_contexts` are kept (least-
recently-seen evicted to make room).

Security & concurrency invariants:
- No `session_tokens` or secret bucket ever exists on `AgentContext`.
- Every context carries an `owner` principal; non-admin callers cannot read or
  mutate another principal's context (`ContextAccessDenied`).
- Updates carry optimistic version locking (`expected_version` ->
  `ContextVersionConflict` on mismatch), so concurrent swarm workers never
  silently overwrite one another's task graphs.
- `handshake()` reattaches an existing live context owned by the same caller
  instead of wiping it, unless `reset=True` is passed explicitly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

DEFAULT_CONTEXT_TTL_SECONDS = 3600.0
DEFAULT_MAX_CONTEXTS = 128


class ContextAccessDenied(PermissionError):
    """Caller does not own this context and is not an admin."""


class ContextVersionConflict(ValueError):
    """Optimistic-lock version mismatch on update."""

    def __init__(self, expected: int, actual: int):
        self.expected = expected
        self.actual = actual
        super().__init__(
            f"context version conflict: expected {expected}, current is {actual}"
        )


@dataclass
class AgentContext:
    session_id: str
    workspace_environment: Dict[str, Any] = field(default_factory=dict)
    active_gpu_connections: Dict[str, Any] = field(default_factory=dict)
    task_graphs: Dict[str, Any] = field(default_factory=dict)
    protocol: Optional[str] = None
    owner: Optional[str] = None
    version: int = 1
    # NOTE: there is intentionally no `session_tokens` field. Secrets live in
    # .env (see the project hard rules), never in a shared context dict.

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "protocol": self.protocol,
            "owner": self.owner,
            "version": self.version,
            "workspace_environment": dict(self.workspace_environment),
            "active_gpu_connections": dict(self.active_gpu_connections),
            "task_graphs": dict(self.task_graphs),
        }

    def update(self, updates: Dict[str, Any]) -> None:
        # Only the three known, non-secret sections are mergeable; anything
        # else in `updates` (a stray session_tokens, say) is ignored.
        if isinstance(updates.get("workspace_environment"), dict):
            self.workspace_environment.update(updates["workspace_environment"])
        if isinstance(updates.get("active_gpu_connections"), dict):
            self.active_gpu_connections.update(updates["active_gpu_connections"])
        if isinstance(updates.get("task_graphs"), dict):
            self.task_graphs.update(updates["task_graphs"])


def _can_access(owner: Optional[str], principal: Optional[str], role: str) -> bool:
    if role == "admin" or owner is None:
        return True
    return principal is not None and principal == owner


def _from_row(row: dict) -> AgentContext:
    return AgentContext(
        session_id=row["session_id"],
        protocol=row.get("protocol"),
        owner=row.get("owner"),
        version=int(row.get("version", 1)),
        workspace_environment=dict(row.get("workspace_environment") or {}),
        active_gpu_connections=dict(row.get("active_gpu_connections") or {}),
        task_graphs=dict(row.get("task_graphs") or {}),
    )


class AgentContextManager:
    """Registry of live agent-session contexts (SQLite-backed when `db` is
    provided, otherwise bounded in-memory). Holds NO secrets."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_CONTEXT_TTL_SECONDS,
        max_contexts: int = DEFAULT_MAX_CONTEXTS,
        clock: Callable[[], float] | None = None,
        db: Any = None,
    ):
        self._db = db
        self._contexts: Dict[str, AgentContext] = {}
        self._last_seen: Dict[str, float] = {}
        self._ttl = ttl_seconds
        self._max = max_contexts
        # Wall-clock epoch when SQLite-backed so TTL survives restarts cleanly;
        # monotonic when in-memory (preserving exact unit-test clock semantics).
        self._clock = clock or (time.time if db is not None else time.monotonic)

    def _purge_expired(self) -> None:
        now = self._clock()
        if self._db is not None:
            self._db.purge_expired_agent_contexts(now - self._ttl)
            return
        expired = [
            sid for sid, seen in self._last_seen.items()
            if now - seen >= self._ttl
        ]
        for sid in expired:
            self._contexts.pop(sid, None)
            self._last_seen.pop(sid, None)

    def _touch(self, session_id: str) -> None:
        now = self._clock()
        if self._db is not None:
            self._db.touch_agent_context(session_id, now)
        else:
            self._last_seen[session_id] = now

    def _evict_if_full(self) -> None:
        if self._db is not None:
            self._db.evict_oldest_agent_contexts(max(0, self._max - 1))
            return
        while len(self._contexts) >= self._max and self._last_seen:
            oldest = min(self._last_seen, key=self._last_seen.get)
            self._contexts.pop(oldest, None)
            self._last_seen.pop(oldest, None)

    def handshake(
        self,
        session_id: str,
        *,
        protocol: Optional[str] = None,
        principal: Optional[str] = None,
        role: str = "admin",
        reset: bool = False,
    ) -> tuple[AgentContext, bool]:
        """Create or reattach a context without silently wiping an existing
        live session. Returns (context, resumed).

        Raises ContextAccessDenied if another principal owns the live session
        and the caller is not an admin.
        """
        self._purge_expired()
        existing = self._read_raw(session_id)
        if existing is not None:
            if not _can_access(existing.owner, principal, role):
                raise ContextAccessDenied(
                    f"session '{session_id}' belongs to another principal"
                )
            if not reset:
                if protocol and protocol != existing.protocol:
                    existing.protocol = protocol
                    existing.version += 1
                    self._write_raw(existing)
                else:
                    self._touch(session_id)
                return existing, True
        else:
            self._evict_if_full()

        context = AgentContext(
            session_id=session_id,
            protocol=protocol,
            owner=principal,
            version=(existing.version + 1) if existing is not None else 1,
        )
        self._write_raw(context)
        return context, False

    def create_context(
        self,
        session_id: str,
        *,
        protocol: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> AgentContext:
        """Create or replace a context unconditionally (backwards-compatible
        helper for direct callers and unit tests)."""
        self._purge_expired()
        if self._read_raw(session_id) is None:
            self._evict_if_full()
        context = AgentContext(
            session_id=session_id, protocol=protocol, owner=owner, version=1
        )
        self._write_raw(context)
        return context

    def get_context(
        self,
        session_id: str,
        *,
        principal: Optional[str] = None,
        role: str = "admin",
    ) -> Optional[AgentContext]:
        self._purge_expired()
        context = self._read_raw(session_id)
        if context is None:
            return None
        if not _can_access(context.owner, principal, role):
            raise ContextAccessDenied(
                f"session '{session_id}' belongs to another principal"
            )
        self._touch(session_id)
        return context

    def update_context(
        self,
        session_id: str,
        updates: Dict[str, Any],
        *,
        principal: Optional[str] = None,
        role: str = "admin",
        expected_version: Optional[int] = None,
    ) -> Optional[AgentContext]:
        self._purge_expired()
        current = self._read_raw(session_id)
        if current is None:
            return None
        if not _can_access(current.owner, principal, role):
            raise ContextAccessDenied(
                f"session '{session_id}' belongs to another principal"
            )
        if self._db is not None:
            row, conflict = self._db.update_agent_context_cas(
                session_id,
                updates,
                last_seen_epoch=self._clock(),
                expected_version=expected_version,
            )
            if row is None:
                return None
            if conflict:
                raise ContextVersionConflict(expected_version, row["version"])
            return _from_row(row)
        if expected_version is not None and current.version != expected_version:
            raise ContextVersionConflict(expected_version, current.version)
        current.update(updates)
        current.version += 1
        self._touch(session_id)
        return current

    def _read_raw(self, session_id: str) -> Optional[AgentContext]:
        if self._db is not None:
            row = self._db.get_agent_context(session_id)
            return _from_row(row) if row is not None else None
        return self._contexts.get(session_id)

    def _write_raw(self, context: AgentContext) -> None:
        now = self._clock()
        if self._db is not None:
            self._db.upsert_agent_context(
                context.session_id,
                protocol=context.protocol,
                owner=context.owner,
                workspace_environment=context.workspace_environment,
                active_gpu_connections=context.active_gpu_connections,
                task_graphs=context.task_graphs,
                last_seen_epoch=now,
                version=context.version,
            )
        else:
            self._contexts[context.session_id] = context
            self._last_seen[context.session_id] = now


# Backwards-compatible default in-memory singleton; create_app wires its own
# SQLite-backed AgentContextManager(db=db).
agent_contexts = AgentContextManager()
