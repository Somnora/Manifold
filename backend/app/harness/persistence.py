"""The agent harness's domain layer over the database (Phase 119).

What it is for: the session operations that mean more than one SQL
statement. Recovering sessions after a backend restart, writing honest
results for tool calls that never finished, and forking a session at a
point where its history is whole. Plain reads and writes go straight to
app/db.py's harness_* methods (`store.db`); this module adds the rules.

What it must never do:
- Invent an outcome. A tool call whose fate is unknown gets a result that
  SAYS it is unknown. "It was stopped" is written only when the caller
  confirmed the stop, and "not run" only when the event log shows the tool
  never started (CLAUDE.md: every field is truthful or absent).
- Rewrite history. Repairs append turns and forks copy them; no turn is
  ever edited or deleted here.
- Kill a process by itself. Process details recorded in a `tool_started`
  event are handed to the injected `kill_leftover` callback, which the
  runtime supplies (it knows how to check a pid's start time and how to
  reach docker). With no callback, the result says nobody checked.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Callable, Collection

from app.db import Database
from app.harness.approvals import audit_writer
from app.harness.context_engine import display_text

log = logging.getLogger("manifold.harness")

RESTART_CAUSE = "interrupted_by_restart"
USER_INTERRUPT_CAUSE = "interrupted_by_user"

# status_reason of a session at rest (idle, completed, paused, failed) whose
# run was asked for while its workspace was being rolled back: the message
# waits in the inbox and the run starts when the rollback ends. Without it
# the row read "idle, nothing asked yet" while a run was coming, and a
# client that stops following at rest missed it (review round 2, conf1).
# The wait lives in the runtime's memory, so after a restart nothing will
# start that run: recover_after_restart turns the reason into a pause.
WAITING_FOR_ROLLBACK_REASON = "waiting_for_rollback"

# The key, in tool_started and tool_result event data, naming the step of
# the assistant turn that made the call. Call ids alone are not unique
# across steps (some servers number calls "call_0", "call_1" in every
# reply), so a lookup matches on the call id AND this step (DESIGN 20.9).
TOOL_EVENT_STEP_KEY = "assistant_step"

# Process details a tool_started event may carry (DESIGN 20.11): a local
# process's pid, process group and start time (`ps -o lstart=`, the guard
# against a reused pid), a docker container name, or a remote pid file.
PROCESS_KEYS = ("pid", "pgid", "lstart", "container", "pidfile")

# The texts a model sees for a tool call that never produced a result.
# Wording from DESIGN section 2 as revised by 20.11.
TEXT_RESTARTED_WHILE_RUNNING = (
    "The backend restarted while this tool was running. Whether it finished "
    "is unknown: check the workspace before relying on it or retrying it.")
TEXT_INTERRUPTED_STOPPED = (
    "Interrupted by the user while running; it was stopped, with every "
    "process it started except any that detached (setsid, a daemon). It may "
    "have partly run.")
KILLED_AT_STOP_TEXT = (
    "It was stopped when the backend stopped, with every process it started "
    "except any that detached.")
TEXT_INTERRUPTED_STOP_UNKNOWN = (
    "Interrupted by the user while running. A stop was requested but "
    "whether it stopped is unknown.")
TEXT_MCP_ALREADY_SENT = (
    "The request had already been sent to {server}; it may still complete "
    "there.")
TEXT_NOT_STARTED = (
    "Not run: the session was interrupted ({cause}) before this tool "
    "started.")

# What a fork copies from its parent: the frozen prefix (so the model
# server's prefix cache is shared), the workspace and the settings. Not
# copied: status, counters, the last call's numbers and errors, which
# describe the parent's runs, not the fork's.
FORK_COPIED_FIELDS = (
    "workspace_kind", "workspace_root", "instance_id", "sandbox", "sandbox_image",
    "git_pin", "model_ref", "model_since_step", "system_prompt", "tools_json",
    "system_prompt_hash",
    "tool_mode", "tool_mode_reason", "context_window",
    "context_window_source", "max_output_tokens", "temperature",
    "gated_classes", "mcp_servers", "manifold_ops", "token_budget",
    "spend_limit_usd", "prefix_epoch",
)
TITLE_MAX_CHARS = 200

# publish(session_id, kind, data) -> event id. EventHub.publish has this
# shape; so does Database.add_harness_event, the default.
Publish = Callable[[str, str, dict], int]
# kill_leftover(tool_started event data) -> a sentence saying what it found
# and did ("A leftover process group 4242 was still running and was
# killed."), or None when it could not tell.
KillLeftover = Callable[[dict], str | None]


class SessionNotFound(LookupError):
    """No harness session has this id."""


def new_session_id() -> str:
    return f"hs_{uuid.uuid4().hex[:12]}"


def new_checkpoint_id() -> str:
    return f"ckpt_{uuid.uuid4().hex[:12]}"


def system_prompt_hash(system_prompt: str, tools_json: str) -> str:
    """sha256 over exactly what the cached prefix is made of. surrogatepass:
    a hash only measures, and must never raise (review round 4)."""
    return hashlib.sha256(
        (system_prompt + "\n" + tools_json).encode("utf-8", "surrogatepass")).hexdigest()


def coherent_fork_step(turns: list[dict], from_step: int) -> int | None:
    """The largest step <= from_step that a fork may end at, or None.

    A fork must never end inside a group whose parts only make sense
    together:
    - an assistant turn with tool_calls and its tool results, up to the
      last of them (a call with no result yet keeps the group open to the
      end of the history);
    - a compaction turn and the kept turns copied right after it (ending
      between them would drop the newest turns from what the model sees).
    Ending inside a group moves the fork to just before the group starts.
    """
    if from_step < 0 or not turns:
        return None
    ordered = sorted(turns, key=lambda t: t["step_index"])
    spans = _incoherent_spans(ordered)
    candidates = [t["step_index"] for t in ordered if t["step_index"] <= from_step]
    for step in reversed(candidates):
        if not any(start <= step < end for start, end in spans):
            return step
    return None


def _incoherent_spans(ordered: list[dict]) -> list[tuple[int, float]]:
    """[(start, end)]: ending a fork at step s with start <= s < end splits
    a group. end is float('inf') for a group that is still open."""
    spans: list[tuple[int, float]] = []
    for i, turn in enumerate(ordered):
        start = turn["step_index"]
        if turn["role"] == "assistant" and turn.get("tool_calls"):
            wanted = {c.get("id") for c in turn["tool_calls"]}
            answered_at: dict = {}
            for later in ordered[i + 1:]:
                if later["role"] == "assistant":
                    break        # results always precede the next reply
                if (later["role"] == "tool"
                        and later.get("tool_call_id") in wanted
                        and later["tool_call_id"] not in answered_at):
                    answered_at[later["tool_call_id"]] = later["step_index"]
            if set(answered_at) == wanted:
                spans.append((start, max(answered_at.values())))
            else:
                spans.append((start, float("inf")))
        elif turn["role"] == "compaction":
            last_copy = None
            for later in ordered[i + 1:]:
                if "copied_from_step" not in (later.get("meta") or {}):
                    break
                last_copy = later["step_index"]
            if last_copy is not None:
                spans.append((start, last_copy))
    return spans


def _recorded_process(data: dict) -> dict:
    return {k: data[k] for k in PROCESS_KEYS if data.get(k) is not None}


def _describe_process(process: dict) -> str:
    parts = []
    if "pgid" in process:
        parts.append(f"process group {process['pgid']}")
    elif "pid" in process:
        parts.append(f"pid {process['pid']}")
    if "container" in process:
        parts.append(f"container {process['container']}")
    if "pidfile" in process:
        parts.append(f"remote pid file {process['pidfile']}")
    return " and ".join(parts) or "a process"


def _mcp_server(tool_name: str | None) -> str | None:
    """`mcp__<server>__<tool>` -> server (server names have no `__`)."""
    if not tool_name or not tool_name.startswith("mcp__"):
        return None
    parts = tool_name.split("__")
    return parts[1] if len(parts) >= 3 and parts[1] else None


class HarnessStore:
    """Domain helpers over Database's harness_* methods.

    `kill_leftover` is used only after a restart, for tools whose
    tool_started event recorded process details; it may be set after
    construction (`store.kill_leftover = ...`) once the runtime exists.
    """

    def __init__(self, db: Database, *,
                 kill_leftover: KillLeftover | None = None):
        self.db = db
        self.kill_leftover = kill_leftover

    # -- restart recovery --------------------------------------------------------

    def recover_after_restart(self, *, reason: str = RESTART_CAUSE,
                              publish: Publish | None = None,
                              alive: Collection[str] = ()) -> list[str]:
        """Put every session a dead process left running or waiting into
        `paused` with `reason`, so a person can resume it. For each one:
        expire its pending approval cards, each with its audit row (no run
        is left to act on a decision; expire_session_approvals), give every
        unfinished tool call an honest result, and emit the events a
        watching client needs. A session at rest whose run was waiting for
        a rollback (WAITING_FOR_ROLLBACK_REASON) is paused with `reason`
        too. Returns the session ids. `alive`: sessions this process runs,
        which are left alone (it can come late, see close_what_was_left).

        Called once at startup, after fail_orphaned_agent_runs. Never
        raises for one session's bad history: the session is still paused
        and an `error` event says the repair failed.
        """
        publish = publish or self.db.add_harness_event
        recovered: list[str] = []
        stuck = self.db.list_harness_sessions(
            limit=None, statuses=("running", "waiting_approval"))
        for session in stuck:
            sid = session["id"]
            if sid in alive or not self.db.set_harness_status(
                    sid, "paused", reason,
                    only_if=("running", "waiting_approval")):
                continue          # something else moved it meanwhile
            recovered.append(sid)
            self.expire_session_approvals(sid, reason, by=session.get("created_by"),
                                          publish=publish)
            try:
                self.repair_dangling_tool_calls(sid, reason, publish=publish)
            except Exception:
                log.exception("harness session %s: repairing unfinished tool "
                              "calls after a restart failed", sid)
                publish(sid, "error", {
                    "message": "Unfinished tool calls could not be given "
                               "results after the restart; check the "
                               "session history before resuming."})
            publish(sid, "session_status", {"status": "paused", "reason": reason})
        # A run that was waiting for a rollback when the process died: the
        # wait was in memory, so nothing will start it now. Say so with a
        # pause (its message is still in the inbox, so a resume runs it)
        # instead of leaving a reason that promises a run (conf1).
        at_rest = ("idle", "completed", "paused", "failed")
        for session in self.db.list_harness_sessions(limit=None, statuses=at_rest):
            sid = session["id"]
            if session.get("status_reason") != WAITING_FOR_ROLLBACK_REASON or sid in alive:
                continue
            if self.db.set_harness_status(sid, "paused", reason,
                                          only_if=(session["status"],)):
                recovered.append(sid)
                publish(sid, "session_status", {"status": "paused", "reason": reason})
        return recovered

    # -- approval cards ----------------------------------------------------------

    def expire_session_approvals(self, session_id: str, reason: str, *,
                                 by: str | None = None,
                                 publish: Publish | None = None) -> list[str]:
        """Expire every pending approval card of this session when no run is
        left to act on a decision (a restart, an interrupt of a stale row).
        Returns the ids THIS call expired.

        Each card is expired with its own compare-and-set (decide_approval),
        so a card a human decided a moment earlier keeps that decision and
        is not reported as expired. Every card this call expires gets the
        audit row the approval gate writes for its own expiries
        (harness_approval_expired, actor "harness", the same detail shape:
        session, approval_id, class, tool, reason, and `by`, the principal
        the session acts for, when known). Like the gate's, the detail never
        holds the command, path or preview: those are admin-only for local
        sessions (DESIGN 20.6). Without this row the audit log showed a card
        requested and never how it ended (review finding conf20).

        An approval_decided event is published for every card, with the
        status it really has now.
        """
        publish = publish or self.db.add_harness_event
        audit = audit_writer(self.db, by=by)
        run_id = f"harness:{session_id}"
        expired: list[str] = []
        for card in self.db.pending_approvals():
            if card["run_id"] != run_id:
                continue
            approval_id = card["id"]
            if self.db.decide_approval(approval_id, "expired"):
                expired.append(approval_id)
                detail = {"session": session_id, "approval_id": approval_id,
                          "class": card["action"], "reason": reason}
                args = card.get("args")
                tool = args.get("tool") if isinstance(args, dict) else None
                if tool:
                    detail["tool"] = tool       # absent when the card never named one
                audit("harness_approval_expired", detail)
                status = "expired"
            else:
                # Decided between the read and the expiry: that decision
                # stands, and the decide route wrote its audit row.
                current = self.db.get_approval(approval_id)
                status = current.get("status") if current else None
            if status:
                publish(session_id, "approval_decided",
                        {"approval_id": approval_id, "status": status})
        return expired

    # -- dangling tool calls -----------------------------------------------------

    def repair_dangling_tool_calls(self, session_id: str, cause: str, *,
                                   stop_confirmed: dict[str, bool] | None = None,
                                   publish: Publish | None = None) -> int:
        """Give every call of the newest assistant tool_calls turn that has
        no tool turn a synthetic result (meta.synthetic = cause), in call
        order, and emit a `tool_result` event for each. Returns how many.

        The text depends on what the event log proves (matched on call id
        AND the assistant turn's step):
        - no tool_started: it did not run;
        - tool_started, cause is a restart: whether it finished is unknown
          (plus what kill_leftover found, when process details were
          recorded);
        - tool_started, any other cause (an interrupt): stopped when
          `stop_confirmed[call_id]` is True, otherwise a stop was requested
          and the outcome is unknown; an MCP call may still complete on its
          server.
        """
        publish = publish or self.db.add_harness_event
        stop_confirmed = stop_confirmed or {}
        turns = self.db.list_harness_turns(session_id)
        owner = next((t for t in reversed(turns)
                      if t["role"] == "assistant" and t["tool_calls"]), None)
        if owner is None:
            return 0
        owner_step = owner["step_index"]
        # Ids and names in display form, as the runtime's _close_open_calls
        # does: a call an older build stored with a lone surrogate in its id
        # could otherwise never be answered (sqlite refuses the id), and
        # recovery would fail for that session at every start (round 4).
        answered = {display_text(t["tool_call_id"]) for t in turns
                    if t["role"] == "tool" and t["step_index"] > owner_step}
        missing = [c for c in owner["tool_calls"]
                   if display_text(c.get("id")) not in answered]
        if not missing:
            return 0
        started, finished = self.tool_events_for_step(session_id, owner_step)
        for call in missing:
            call_id = display_text(call.get("id"))
            name = display_text(call.get("name"))
            text, meta = self._synthetic_result(
                cause, name=name, started=started.get(call_id),
                finished=finished.get(call_id),
                stop_confirmed=stop_confirmed.get(call_id))
            text = display_text(text)     # it may quote a recorded summary
            turn = self.db.add_harness_turn(
                session_id, "tool", content=text, tool_call_id=call_id,
                tool_name=name, meta=meta)
            publish(session_id, "tool_result", {
                "call_id": call_id, "name": name, "ok": meta["ok"],
                "step_index": turn["step_index"],
                TOOL_EVENT_STEP_KEY: owner_step,
                "summary": text[:200], "synthetic": cause})
        return len(missing)

    def tool_events_for_step(self, session_id: str, owner_step: int
                              ) -> tuple[dict[str, dict], dict[str, dict]]:
        """{call_id: data} of the tool_started and tool_result events that
        belong to the assistant turn at `owner_step`.

        An event that names its step (TOOL_EVENT_STEP_KEY) counts only for
        that step. An event that names none is placed by position: it
        counts when it comes after this step's `assistant_turn` event and
        before the next one. When that position cannot be established it
        still counts, on purpose: the cost is saying "unknown" where "not
        run" was true, never the reverse.
        """
        events = self.db.harness_events_by_kind(
            session_id, ("assistant_turn", "tool_started", "tool_result"))
        turn_event_ids = [e["id"] for e in events if e["kind"] == "assistant_turn"
                          and e["data"].get("step_index") == owner_step]
        window_start = turn_event_ids[-1] if turn_event_ids else None
        window_end = None
        if window_start is not None:
            window_end = next((e["id"] for e in events
                               if e["kind"] == "assistant_turn"
                               and e["id"] > window_start), None)
        started: dict[str, dict] = {}
        finished: dict[str, dict] = {}
        for event in events:
            if event["kind"] == "assistant_turn":
                continue
            data = event["data"]
            if TOOL_EVENT_STEP_KEY in data:
                if data[TOOL_EVENT_STEP_KEY] != owner_step:
                    continue
            elif window_start is not None:
                if event["id"] < window_start:
                    continue
                if window_end is not None and event["id"] > window_end:
                    continue
            target = started if event["kind"] == "tool_started" else finished
            # Keyed in display form, like the ids looked up (an event an older
            # build wrote may hold the raw id; missing it would claim "not run").
            target[display_text(data.get("call_id"))] = data
        return started, finished

    def _synthetic_result(self, cause: str, *, name: str | None,
                          started: dict | None, finished: dict | None,
                          stop_confirmed: bool | None) -> tuple[str, dict]:
        """(text the model sees, meta) for a call with no tool turn."""
        meta: dict = {"synthetic": cause, "started": started is not None}
        if stop_confirmed is not None:
            meta["stop_confirmed"] = stop_confirmed
        if started is None:
            meta["ok"] = False
            return TEXT_NOT_STARTED.format(cause=cause), meta
        if finished is not None:
            # The result event exists but its turn does not: the tool did
            # finish, and only its full output was lost.
            meta["ok"] = finished.get("ok")
            outcome = {True: "succeeded", False: "failed"}.get(
                finished.get("ok"), "finished")
            text = (f"This tool {outcome}, but its full result was not saved "
                    f"before the session was interrupted ({cause}).")
            if finished.get("summary"):
                text += f" Its recorded summary: {finished['summary']}"
            return text, meta

        process = _recorded_process(started)
        if process:
            meta["process"] = process
        server = _mcp_server(name or started.get("name"))
        if cause == RESTART_CAUSE:
            meta["ok"] = None     # it may have finished; nobody saw
            sentences = [TEXT_RESTARTED_WHILE_RUNNING]
            if stop_confirmed:
                sentences.append(KILLED_AT_STOP_TEXT)
            report = self._check_leftover(started)
            if report:
                meta["leftover"] = report
                sentences.append(report)
            elif process and not stop_confirmed:
                sentences.append(f"Its {_describe_process(process)} was "
                                 f"recorded; whether it is still running is "
                                 f"unknown.")
        elif stop_confirmed and server is None:
            meta["ok"] = False    # killed before it could finish
            sentences = [TEXT_INTERRUPTED_STOPPED]
        else:
            meta["ok"] = None
            sentences = [TEXT_INTERRUPTED_STOP_UNKNOWN]
        if server is not None:
            sentences.append(TEXT_MCP_ALREADY_SENT.format(server=server))
        return " ".join(sentences), meta

    def _check_leftover(self, started: dict) -> str | None:
        if self.kill_leftover is None:
            return None
        try:
            return self.kill_leftover(started)
        except Exception:
            # Recovery runs at startup and must not stop the backend; the
            # result then says the process was not checked.
            log.exception("harness: checking a leftover process failed")
            return None

    # -- fork --------------------------------------------------------------------

    def fork(self, src_id: str, from_step: int, *, created_by: str | None,
             title: str | None = None,
             gated_classes: list[str] | None = None) -> tuple[dict, int]:
        """Copy a session's history through a coherent step into a new,
        idle session. Returns (new session, effective step).

        The effective step is coherent_fork_step(turns, from_step). The
        fork keeps the parent's frozen system prompt and tools byte for
        byte (so the model server's prefix cache is shared) and its
        workspace and settings; its own counters start empty.
        `gated_classes`, when given, replaces the parent's set (the runtime
        passes the union of the parent's and the current config's; the
        gates are not part of the prompt, so the prefix cache is the same).
        Raises SessionNotFound, or ValueError when no step at or before
        from_step is a coherent boundary.
        """
        source = self.db.get_harness_session(src_id)
        if source is None:
            raise SessionNotFound(f"harness session {src_id} not found")
        turns = self.db.list_harness_turns(src_id)
        effective = coherent_fork_step(turns, from_step)
        if effective is None:
            raise ValueError(f"session {src_id} has no complete step at or "
                             f"before step {from_step} to fork from")
        new_title = title or f"{source['title']} (fork at step {effective})"
        new_row = {field: source[field] for field in FORK_COPIED_FIELDS}
        if gated_classes is not None:
            new_row["gated_classes"] = list(gated_classes)
        new_row.update({
            "id": new_session_id(),
            "title": new_title[:TITLE_MAX_CHARS],
            "created_by": created_by,
            "status": "idle",
            "parent_session_id": src_id,
            "forked_from_step": effective,
        })
        self.db.fork_harness_session(src_id, new_row, effective)
        return self.db.get_harness_session(new_row["id"]), effective
