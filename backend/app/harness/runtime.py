"""The agent harness runtime (Phase 119): sessions and their run loops.

What it is for: everything a harness session DOES over time. Creating a
session (checking the workspace, asking the gateway about the model,
freezing the system prompt and the tool schemas), running it (one asyncio
task per running session: model call, streamed events, tool calls,
checkpoints, approvals, compaction), and the live controls the routes
expose: send a message or steer, interrupt, resume, fork, roll back, read
the state, stop everything at shutdown.

Collaborators are injected (settings, db, store, events, gateway,
orchestrator, queue, templates, dispatcher, notifier, mcp, scratch root,
docker probe, clock, sleep), so the whole loop runs in tests against a
scripted model with no app, no network and no real GPU.

The rules this module keeps (DESIGN 4, 11 and 20):
- The KV prefix cache. messages[0] and `tools` are the frozen strings on
  the session row; every later message is rendered from stored turn rows
  by context_engine; dynamic facts go only into the reminder stored on the
  newest turn before it is first sent. The one sanctioned rewrite of the
  system prompt is the native-to-fallback switch, and only before the
  first assistant turn exists.
- One owner per session. A run starts only through a compare-and-set
  (db.start_harness_run, which bumps run_seq) and every status the run
  writes is a compare-and-set on that run_seq, so a stale run can never
  overwrite a newer one. Between the final inbox check, the terminal
  status write and the task pop there is no await: a message that arrives
  then is either consumed or starts a new run.
- Truthful results. A tool call that was interrupted gets a result that
  says exactly what is known: not started, stopped (only when the stop was
  confirmed), or unknown. Token counts the server did not report are
  estimates and are flagged as such.

What this module must never do:
- run a tool around the approval gate, or start a tool whose approval was
  denied or expired;
- rewrite a stored turn's content (meta is only ever merged, for the
  reminder, before the turn is first sent);
- leave a session `running` without a live run task: every exit path of
  a run writes a terminal status (paused, completed, failed, cancelled);
- cut a rollback in half: an interrupt, a cancelled request or a shutdown
  waits for it (or leaves it to finish), so its safety checkpoint is
  recorded and the sessions sharing the workspace are told;
- show a session as "at rest, nothing coming" while a run waits for a
  rollback (status_reason waiting_for_rollback);
- store, publish or send text UTF-8 cannot encode (a lone UTF-16
  surrogate): sqlite, the model request and the routes' JSON all refuse
  it, and one such string used to fail a run or wedge a session for good
  (review rounds 3 and 4). Text is made storable where it comes in:
  ce.storable_text for what a model wrote, ce.display_text and
  ce.storable_value for names, tool output, server text and errors;
  EventHub.publish and _view do it once more for everything they carry;
- store, publish or serve a VALUE that sqlite, strict JSON or a response
  cannot hold: NaN or an infinity, a count past 2**63-1, nesting hundreds
  of levels deep (review round 5). One rule, ce.storable_value, covers
  what is only shown (usage, tool data, events, previews, the views); a
  tool call's arguments are never altered, so arguments holding such a
  value are invalid arguments and the call does not run
  (ce.loads_arguments); counts go through ce.reported_count;
- let a failed bookkeeping step (saving a spill file) fail a run whose
  tools finished, or leave a tool call running after its batch ended;
- skip a creation check because a caller forgot one: local-workspace
  admin, MCP server admin, open-backend, mock and Windows refusals are all
  enforced here, not only in the routes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import math
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from app import volumes
from app.agent import machines_on, named, on_now
from app.auth import bind_principal
from app.brains import which_with_fallback
from app.circles import IN_ANSWER, IN_THOUGHT, Circles
from app.config import DATA_ROOT, HARNESS_LOCAL_SANDBOXES, SANDBOX_IMAGE_NAME
from app.frontier import limit_with_thinking, working_window
from app.gateway_balance import affinity_key
from app.gateway_middleware import (
    ChatStreamNormalizer,
    Finish,
    MiddlewareOptions,
    ReasoningDelta,
    StreamError,
    TextDelta,
    ToolCallEvent,
    estimate_tokens,
    split_think,
    sse_data,
    synth_call_id,
)
from app.gateway_middleware import ToolCall as ModelToolCall
from app.gateway_router import RouteError, route_error_from_upstream
from app.agent_capsules import command_ran
from app.harness import budgets
from app.harness import context_engine as ce
from app.harness import prompts
from app.harness import stops
from app.harness import workspace as workspace_module
from app.harness.approvals import (
    ApprovalGate,
    approver_of,
    audit_writer,
    denied_text,
    effective_gated,
    expired_text,
    matching_session_allow,
    may_still_decide,
    ordered_classes,
    principal_problem,
    session_allow_key,
)
from app.harness.checkpoints import (
    RollbackProgress,
    changes_since,
    checkpoint_support,
    create_checkpoint,
    git_diff,
    git_status,
    interrupted_rollback_result,
    one_step_back,
    rollback_outcome,
    rollback_to,
)
from app.harness.events import EventHub
from app.harness.local_folders import LocalFolders
from app.harness.loop_guard import LoopGuard, Outcome
from app.harness.mcp_client import (
    McpServerUnavailable,
    McpToolSpec,
    namespaced_tool_name,
    parse_namespaced,
)
from app.harness.persistence import (
    KILLED_AT_STOP_TEXT,
    RESTART_CAUSE,
    TEXT_INTERRUPTED_STOP_UNKNOWN,
    TEXT_INTERRUPTED_STOPPED,
    TEXT_NOT_STARTED,
    TEXT_RESTARTED_WHILE_RUNNING,
    TOOL_EVENT_STEP_KEY,
    USER_INTERRUPT_CAUSE,
    WAITING_FOR_ROLLBACK_REASON,
    HarnessStore,
    SessionNotFound,
    coherent_fork_step,
    new_checkpoint_id,
    new_session_id,
    system_prompt_hash,
)
from app.harness.run_record import what_it_did
from app.harness.stray_calls import (
    TEXT_AFTER,
    TEXT_BETWEEN,
    StrayCalls,
    find_stray_calls,
)
from app.harness.tools import (
    ManifoldServices,
    Prepared,
    ToolCall,
    ToolContext,
    ToolOutput,
    ToolRegistry,
    describe_exception,
    error_output,
)
from app.harness.tools.manifold_ops import launches_of, over_spend_limit, spend_for_session
from app.harness.workspace import (
    DEFAULT_REMOTE_ALLOWED_ROOTS,
    LocalWorkspaceAdapter,
    NullWorkspace,
    RemoteGpuWorkspaceAdapter,
    RootPin,
    RootRefused,
    SshExecutor,
    DockerExecutor,
    GitPin,
    WorkspaceError,
    WorkspaceUnavailable,
    choose_local_sandbox,
    docker_sandbox_git,
    docker_usable,
    local_workspaces_off,
    reap_leftover_group,
    refuse_protected_folder,
    resolve_local_folder,
    sandbox_problem,
    scrubbed_env,
    scratch_dir_for,
    validate_local_root,
    validate_remote_root,
    write_spill,
)
from app.harness.workspace import same_or_inside as same_or_inside_local
from app.model_client import ModelClientError, window_of
from app.patience import MACHINE_LOOK_SECONDS, PATIENCE_SECONDS, Patience

log = logging.getLogger("manifold.harness.runtime")

# -- constants ------------------------------------------------------------------

WORKSPACE_KINDS = ("local", "remote_gpu", "none")
TOOL_MODES = ("auto", "native", "fallback")
# A run may start from these; a session in BUSY_STATUSES has a live run.
REST_STATUSES = ("idle", "completed", "paused", "failed")
BUSY_STATUSES = ("running", "waiting_approval")

# Attempt kinds whose servers accept `reasoning_content` on replayed
# assistant turns (vLLM, SGLang, llama.cpp, Ollama, LM Studio). Frontier
# APIs (kind "api") may reject the field, so it is not replayed there.
REPLAY_REASONING_KINDS = ("instance", "local")

# The compaction trigger when the server answered context_length_exceeded.
OVERFLOW_CAUSE = "context_length_exceeded"
# Consecutive repair requests (a reply that tried to call a tool and has no
# call that ran, in either tool mode) before the run pauses.
MAX_FALLBACK_REPAIRS = 2
# On an assistant turn: how many of its calls the model had written as plain
# text (stray_calls.py). It also marks a session whose model does that.
TEXT_CALLS_KEY = "text_calls"
# The summarizer's own output cap (DESIGN 20.7).
SUMMARY_MAX_TOKENS = 8192
# How long model_info may take at session creation (DESIGN 11.6).
MODEL_INFO_TIMEOUT_SECONDS = 5.0
# The question that shows whether a model ever reads the tools of a request.
_A_QUESTION = {"messages": [{"role": "user", "content": "Hello."}]}
_A_TOOL = {"tools": [{"type": "function", "function": {
    "name": "read_file", "description": "Reads a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]}
# last_error of a session that paused although its own count said that it fits.
REFUSED_AS_TOO_LONG = ("The model server refused the request as too long, and nothing more "
                       "of the conversation could be summarized.")
# Pinned files are read up to this size; the prompt cuts them to
# harness.pinned_max_bytes and says how big they really were.
PINNED_READ_CAP = 1_048_576
# The reminder's git delta and the per-run MCP listing are best effort.
GIT_DELTA_TIMEOUT_SECONDS = 20.0
MCP_LIST_TIMEOUT_SECONDS = 30.0
# interrupt() waits this long for the run to finish its cleanup.
INTERRUPT_WAIT_SECONDS = 30.0
# stop() waits this long for every run (DESIGN 20.13).
STOP_WAIT_SECONDS = 10.0
# While they wait, interrupt() and stop() look at the run this often and
# cancel it again if it is still going (_wait_cancelled says when not).
RECANCEL_SECONDS = 0.1
TITLE_MAX = 200
SESSION_CHAIN_MAX = 64

# status_reason of a session paused because the CURRENT config no longer
# allows what it uses: its local root left harness.local_roots, the local
# sandbox policy got stricter, or an MCP server it uses was disabled,
# removed, or closed to operators. The owner's decisions hold for the
# whole life of a session, not only at its creation (review round 1,
# conf6 / cont0). last_error carries the sentence.
ACCESS_REVOKED_REASON = "access_revoked"

# Streamed tool output (tool_output_delta rows) per call. The tool's
# RESULT keeps its own capped head and tail; this caps the live copy that
# is written into the database and pushed to every watcher, which nothing
# else bounds (a `cat` of a large log runs without approval). Review
# round 1, conf23.
LIVE_OUTPUT_MAX_CHARS = 1_000_000

# How much of one model reply's stream is read (review round 15,
# contested0). A server that ignores max_tokens, or never finishes, used
# to be read without end: the whole text held in memory, stored as one
# turn and published again, freezing the event loop while it was stored.
# The bound is fixed before reading starts, from the max_tokens the
# request carries: a server that keeps to max_tokens never reaches it, as
# even one chunk per token with its full JSON framing (an id, the model
# name, a usage object) is well under 512 characters. The floor covers a
# small max_tokens. Counted over the raw stream events, so it bounds
# everything a reply can fill: its text, its reasoning, its tool-call
# arguments and the middleware's buffers.
# The ceiling (review round 16, contested1): what was read is stored in
# one synchronous step, so the bound is also the largest reply that can
# hold the event loop and memory. Without it, max_output_tokens 262144
# gave 134,217,728 characters: a 2.5 s stall and about 1 GB. At the
# ceiling a reply of text costs about 0.3 s, but a reply whose bytes are
# one tool call's arguments costs more (several seconds near the ceiling,
# from parsing and storing them; recorded as found and not fixed in
# rounds 18-19). It is the bound of max_tokens 32768, so
# nothing up to that changed; above it, a server that keeps to max_tokens
# is cut only after about 65,000 tokens of an ordinary stream (one chunk
# per token, about 250 characters with its framing and no usage, which
# Manifold asks for only once, at the end), and the run fails saying so.
REPLY_STREAM_CHARS_PER_TOKEN = 512
REPLY_STREAM_MIN_CHARS = 1_000_000
REPLY_STREAM_MAX_CHARS = 32768 * REPLY_STREAM_CHARS_PER_TOKEN


def reply_stream_limit(max_tokens: int) -> int:
    """The characters of stream read for a reply asked for `max_tokens`."""
    return min(REPLY_STREAM_MAX_CHARS,
               max(REPLY_STREAM_MIN_CHARS, max_tokens * REPLY_STREAM_CHARS_PER_TOKEN))

# How many calls of one parallel group (consecutive read-only calls) run
# at once. Without a bound one reply could start hundreds of host
# processes and hold each one's captured output in the backend at the
# same time (review round 2, cont1). Below OpenSSH's default MaxSessions
# (10), so a remote group never asks one connection for more channels
# than a stock sshd allows. Results still keep call order.
MAX_PARALLEL_TOOL_CALLS = 8

# The most tool calls of one reply that run. Real models make a handful of
# calls per reply, a few dozen at most when they read many files at once.
# A call that fails fast (read_file on a missing path) never waits, so a
# reply's calls ran back to back in one step of the event loop: 20,000 of
# them, about 2 MB of stream and well inside the reply bound, froze the
# whole backend for 13 s (review round 17, conf1). 128 such calls take
# about 0.1 s. Every call past the cap is answered "not run" with the
# limit, in call order, and never prepared or started.
MAX_TOOL_CALLS_PER_REPLY = 128


def _tool_call_limit_text(made: int) -> str:
    """The result of every call of one reply past MAX_TOOL_CALLS_PER_REPLY.
    Short: such a reply can have thousands of these, and each one is a
    turn every later request sends."""
    cap = MAX_TOOL_CALLS_PER_REPLY
    return (f"Error: not run: this reply made {made} tool calls, and Manifold runs only "
            f"the first {cap}. Send at most {cap} calls in one reply.")

# stop() waits for every rollback still running, however long it takes: a
# rollback is never cut in half (conf15), and the lifespan closes the SSH
# connections and the database right after stop() returns, so giving up
# would cut it anyway and lose its record (review round 3, conf20). Each
# step of a rollback has its own timeout, so the wait ends. While it waits,
# stop() logs, this often, which sessions' rollbacks it is waiting for.
ROLLBACK_STOP_LOG_SECONDS = 10.0

# A tool call's arguments are replayed to the model in full unless they
# are over the spill threshold (the bound a tool's output gets). Then each
# string value longer than REPLAY_ARGUMENT_STRING_KEEP is cut, with a note,
# in the replayed copy; if that copy is still over the threshold, strings
# are cut to REPLAY_ARGUMENT_STRING_KEEP_SMALL; if even that is too big (or
# the text was not a JSON object), one {"manifold_note": ...} replaces the
# whole thing. The call itself is handled with the full value, which the
# turn row keeps in meta["original_arguments"]. One oversized argument
# used to wedge a session: it sat in the turns the model was about to
# answer, which compaction never shrinks (review round 2, conf11).
REPLAY_ARGUMENT_STRING_KEEP = 2000
REPLAY_ARGUMENT_STRING_KEEP_SMALL = 200

# The tools that write the workspace as a whole, and what one run of them is
# called. Each holds the workspace claim while it runs (_RollbackClaim) and
# is never cut in half by an interrupt (_run_held_tool). Merging a helper's
# work joined git_rollback in phase 134: it writes the same way, through the
# same code (checkpoints.apply_tree).
HELD_TOOLS = {"git_rollback": "rollback", "integrate_subagent_diff": "merge"}


def interrupted_note(action: str) -> str:
    """A held tool was interrupted part way (conf15) and left to finish; its
    real result comes before this line when the run could wait for it."""
    return (f"(The session was interrupted while this {action} ran. A {action} is never "
            f"cut in half, so it was left to finish; the lines above are its full result.)")


def left_to_finish_text(tool: str) -> str:
    """... and when the run could not wait (it was cancelled again).
    Written while the work is still going on, so it claims nothing about how
    it ends (review round 3, conf16): the session is told that in a note
    once it has ended (conf8, _tell_self_after_held_tool)."""
    action = HELD_TOOLS[tool]
    return (
        f"The session was interrupted while {tool} was running, and it stopped "
        f"waiting before the {action} ended. A {action} is never cut in half, so it was "
        f"left to finish on its own; how it ends was not known when this result was "
        f"written. When it ends, its real result (what it changed, or that it was "
        f"refused and changed nothing) is added to this session as a note, unless the "
        f"backend is killed first. Until you have read that note, check git_status "
        f"before relying on the files or repeating the {action}.")


ROLLBACK_INTERRUPTED_NOTE = interrupted_note("rollback")
ROLLBACK_LEFT_TO_FINISH_TEXT = left_to_finish_text("git_rollback")


# A message the database could not store is refused up front (conf10).
LONE_SURROGATE_REFUSAL = (
    "the text holds a lone UTF-16 surrogate (an escape such as \\ud83d without its "
    "other half), which cannot be stored; send it as a whole character")

# A tool-call id longer than this is replaced by one Manifold makes. Real
# servers use ids of a few dozen characters; the id is repeated in every
# later request, twice (the call and its result).
MAX_CALL_ID_CHARS = 256


def _plain_call_id(call_id) -> bool:
    """True for an id that can be stored, shown and sent back as it is:
    printable ASCII of a sane length. Anything else (empty, a lone
    surrogate, a control character, other scripts) is replaced, as an
    empty id always was: one holding a lone surrogate could be stored in
    the call's JSON but not as its result's tool_call_id, so the call was
    never answered and every later run failed (review round 4, conf10)."""
    return (isinstance(call_id, str) and 0 < len(call_id) <= MAX_CALL_ID_CHARS
            and call_id.isascii() and call_id.isprintable())


def _refuse_lone_surrogates(**fields) -> None:
    """422 for user text that holds a lone surrogate, before anything is
    created: sqlite cannot store it (conf10; titles in round 4). Lists are
    checked item by item."""
    for name, value in fields.items():
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, str) and ce.has_lone_surrogate(item):
                raise HarnessError(422, f"{name}: {LONE_SURROGATE_REFUSAL}")


# The largest integer SQLite stores (a signed 64-bit INTEGER).
_SQLITE_MAX_INTEGER = ce.SQLITE_MAX_INTEGER


def _refuse_unstorable_limits(token_budget, spend_limit_usd) -> None:
    """422 for a limit the session row could not hold or serve: a token
    budget past SQLite's INTEGER, or a spend limit that is NaN or infinite
    (JSON cannot write it, so the session list would stop answering).
    The routes refuse both first; this covers every other caller (round 4)."""
    if token_budget is not None and not (0 <= token_budget <= _SQLITE_MAX_INTEGER):
        raise HarnessError(422, "token_budget must be between 0 and 2**63-1")
    if spend_limit_usd is not None and not (math.isfinite(spend_limit_usd)
                                            and spend_limit_usd >= 0):
        raise HarnessError(422, "spend_limit_usd must be a finite number, 0 or more; "
                                "leave it out for no limit")


def workspaces_overlap(a: tuple, b: tuple) -> bool:
    """Whether two workspace keys (kind, instance_id, root) share files: the
    same kind on the same instance, and one root at or inside the other.

    The ONE rule for "sessions sharing the workspace" (DESIGN 20.12): who a
    rollback waits for, who it tells, and which runs wait for it. Exact
    equality missed a session on a subfolder of a repository, so a rollback
    of the repository rewrote that session's files while it waited for an
    approval, and never told it (review round 10, conf5).

    Roots are stored resolved (validate_local_root / validate_remote_root).
    A local root is compared by path and by device and inode
    (workspace._inside, the jail's own rule, so a letter-case variant on a
    case-insensitive disk is the same folder); a remote one by its path
    components on the instance (so /data/repo-other is not inside /data/repo).

    A remote root on a persistent filesystem (under /lambda/nfs) is compared
    by path across instances too: a Lambda filesystem is NFS that several
    instances can mount at the same path, so two boxes there may work on
    the same files (review round 11, contested1, the owner's decision).
    Whether two boxes mount the SAME filesystem is not checked: two that do
    not are treated as sharing, which only makes a rollback wait or ask
    more, never less. A box's own disk (/workspace/ephemeral) stays its own."""
    kind, instance, root = a
    if kind == "none" or kind != b[0]:
        return False
    other = b[2]
    if instance != b[1] and not (kind == "remote_gpu" and on_persistent_filesystem(root)
                                 and on_persistent_filesystem(other)):
        return False
    if not root or not other:
        return root == other
    if kind == "local":
        return (same_or_inside_local(Path(root), Path(other))
                or same_or_inside_local(Path(other), Path(root)))
    one, two = PurePosixPath(root), PurePosixPath(other)
    return one == two or one in two.parents or two in one.parents


def same_folder(a: tuple, b: tuple) -> bool:
    """Whether two workspace keys are one folder, not one inside the other.
    A checkpoint holds a repository without the ones nested in it, so it
    says nothing about work merged into those."""
    if not workspaces_overlap(a, b):
        return False
    if a[0] == "local":
        one, two = Path(a[2]), Path(b[2])
        return same_or_inside_local(one, two) and same_or_inside_local(two, one)
    return PurePosixPath(a[2]) == PurePosixPath(b[2])


# Where persistent filesystems are mounted on a GPU instance (a Lambda
# filesystem, or a GCP volume mounted at the same place: volumes.py).
_PERSISTENT_MOUNT_ROOT = PurePosixPath(volumes.MOUNT_ROOT)


def on_persistent_filesystem(root: str | None) -> bool:
    """Whether a remote root is at or under /lambda/nfs. Roots are stored
    resolved on the instance (validate_remote_root), so a path test is the
    box's own answer, and /lambda/nfs-other is not under it."""
    if not root:
        return False
    path = PurePosixPath(root)
    return path == _PERSISTENT_MOUNT_ROOT or _PERSISTENT_MOUNT_ROOT in path.parents


def _cut_at_token_limit(reply: "_Reply") -> bool:
    """Whether the reply ended at a token limit. The middleware drops a call
    only then (a cut connection is a stream error, never a reply)."""
    return reply.dropped_calls > 0 or (
        reply.finish is not None and reply.finish.finish_reason == "length")


def live_output_truncated_text(cap: int) -> str:
    """The one marker streamed when a call's live output reaches the cap."""
    return (f"\n[live output stopped after {cap} characters; the tool result "
            f"keeps the head and tail of the full output]\n")

# DESIGN 11.3: a 400 that says the server cannot do native tool calling.
_TOOLS_UNSUPPORTED_WORDS = ("support", "not enabled", "auto", "tool_choice")

# kill_leftover sentences, by reap_leftover_group's outcome.
_LEFTOVER_TEXT = {
    "not_running": "Its process group {pgid} was no longer running when the "
                   "backend came back.",
    "unknown": "Its process group {pgid} is still running, but it was not "
               "killed: its start time was not recorded, so it could not be "
               "told apart from an unrelated process reusing the id.",
    "pid_reused": "Its process id {pid} now belongs to a different process, "
                  "so nothing was killed.",
    # Review round 5 (conf8): something still runs under the recorded id,
    # but the one process whose start time was recorded is gone, so the id
    # may have been reused by a stranger. Nothing is signalled, and the
    # result must say that something may still be running.
    "leader_gone": "Processes are still running under its process group id "
                   "{pgid}, but the command's first process (pid {pid}) has "
                   "exited, so they could not be told apart from unrelated "
                   "processes reusing the id: nothing was killed. If they are "
                   "this command's, they are still running.",
    "killed": "A leftover process group {pgid} was still running and was "
              "killed.",
    "still_running": "A leftover process group {pgid} was still running; it "
                     "was signalled but did not exit.",
}


class HarnessError(Exception):
    """A refusal the routes turn into HTTPException(status, message).

    The message often quotes a path, a server's words or an exception, any
    of which can hold a lone surrogate; the route answers in UTF-8 JSON, so
    it is made servable here, once for every refusal (review round 4)."""

    def __init__(self, status: int, message: str):
        message = ce.display_text(message)
        super().__init__(message)
        self.status = status
        self.message = message


# -- small helpers ------------------------------------------------------------------


def _field(req: Any, name: str, default: Any = None) -> Any:
    """A request field from a pydantic model or a plain dict."""
    if isinstance(req, dict):
        value = req.get(name, default)
    else:
        value = getattr(req, name, default)
    return default if value is None else value


def _large_server(session: dict, window: int) -> str:
    """The MCP server whose tools take the most of a full window, if it is much."""
    sizes: dict[str, int] = {}
    for tool in ce.session_tools(session) or []:
        if of := parse_namespaced((tool.get("function") or {}).get("name") or ""):
            sizes[of[0]] = sizes.get(of[0], 0) + ce.estimate_tokens_text(ce.canonical_json(tool))
    server = max(sizes, key=sizes.get, default=None)
    if server is None or sizes[server] * 8 < window:
        return ""
    return (f" About {sizes[server]:,} of them describe the tools of the MCP server "
            f"{server}. A new session without it has that room.")


def tools_unsupported(exc: RouteError) -> bool:
    """Is this the server saying it cannot do native tool calling?"""
    if exc.status != 400 or exc.code == "context_length_exceeded":
        return False
    text = (exc.message or "").lower()
    return "tool" in text and any(word in text for word in _TOOLS_UNSUPPORTED_WORDS)


def process_fields(info: Any) -> dict:
    """A workspace.ProcessInfo as tool_started event data, under the names
    persistence.PROCESS_KEYS reads back after a restart."""
    out: dict = {"process_kind": info.kind}
    if info.pid is not None:
        out["pid"] = info.pid
    if info.pgid is not None:
        out["pgid"] = info.pgid
    if info.start_time:
        out["lstart"] = info.start_time
    if info.container_name:
        out["container"] = info.container_name
    if info.pidfile:
        out["pidfile"] = info.pidfile
    return out


def _loads(text: str):
    """json.loads for a stream chunk a model server wrote (only its text
    fields are read). Deep nesting makes the C decoder raise
    RecursionError, which is not a ValueError; here it counts as invalid
    JSON like any other (review round 2, conf12: one reply of nested
    brackets used to fail the whole run). Raises ValueError.

    Not for a tool call's arguments: those go through ce.loads_arguments,
    which also refuses NaN, infinities and values no later step can hold."""
    from app.safe_json import safe_json_loads

    try:
        return safe_json_loads(text)
    except RecursionError as exc:
        raise ValueError("the JSON is nested too deeply") from exc


def _raw_content(event_text: str) -> str:
    """The `delta.content` text of one SSE chunk, before the middleware
    removes <tool_call> blocks or <think> text. Used only to tell, in
    fallback mode, whether a reply tried to call a tool and failed."""
    return _raw_parts(event_text)[0]


def _raw_parts(event_text: str) -> tuple[str, str]:
    """(content, generated) of one SSE chunk, read before the middleware
    holds anything back. `content` is `delta.content` (see _raw_content).
    `generated` is everything the chunk says the model generated: the
    content, the reasoning and every tool-call argument fragment, read the
    way the middleware reads them. It is what a request is estimated to
    have generated when no usage comes: the middleware hands out a call's
    arguments only once the call is finished, so counting what it handed
    out left an unfinished call's arguments uncounted (review round 17,
    conf0)."""
    data = sse_data(event_text)
    if not data or data.strip() == "[DONE]":
        return "", ""
    try:
        chunk = _loads(data)
    except ValueError:
        return "", ""
    choices = chunk.get("choices") if isinstance(chunk, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return "", ""
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return "", ""
    content = delta.get("content")
    return (content if isinstance(content, str) else ""), _generated_text(delta)


def _generated_text(fields: dict) -> str:
    """Everything one streamed `delta`, or one non-streamed `message`, says
    the model generated: the content, the reasoning (`reasoning_content`,
    else `reasoning`, the middleware's rule) and every tool-call argument.
    The two have the same fields, so one reader serves the main reply's
    stream (_raw_parts) and the summarizer's whole message: an estimate of
    the summary that read only its text left its reasoning out (review
    round 18, conf2)."""
    content = fields.get("content")
    reasoning = fields.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning:
        reasoning = fields.get("reasoning")
    parts = [content if isinstance(content, str) else "",
             reasoning if isinstance(reasoning, str) else ""]
    calls = fields.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        function = call.get("function") if isinstance(call, dict) else None
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str):
            parts.append(arguments)
        elif isinstance(arguments, dict):
            # Some servers send a call's arguments whole, as an object. It
            # is only measured: one that cannot be written back is skipped,
            # never a failed run.
            try:
                parts.append(json.dumps(arguments, ensure_ascii=False))
            except (ValueError, TypeError, RecursionError):
                pass
    return "".join(parts)


async def _within(awaitable, seconds: float):
    """Await `awaitable` for at most `seconds`; TimeoutError past that.

    What asyncio.wait_for does, without its Python 3.11 fault: wait_for
    returns the result and DROPS a CancelledError that arrives just after
    the call it wraps has finished (fixed in 3.12). An interrupt landing
    in that moment was accepted and audited, and the run carried on
    (review round 25). asyncio.timeout runs the call in the caller's own
    task, so a cancel is always raised at the caller's own await."""
    async with asyncio.timeout(seconds):
        return await awaitable


async def _close_stream(stream) -> None:
    """Close a model stream the run stopped reading, so the upstream
    request ends now rather than when the generator is collected. A
    failure to close is logged: the reply is already settled."""
    close = getattr(stream, "aclose", None)
    if close is None:
        return
    try:
        await close()
    except Exception:   # noqa: BLE001 - closing must not turn into a model error
        log.info("closing a model stream the harness stopped reading failed",
                 exc_info=True)


def _feed(normalizer: ChatStreamNormalizer, event_text: str) -> list:
    """normalizer.feed_sse, with a deeply nested chunk skipped like any
    other chunk that is not JSON. feed_sse parses with bare json.loads,
    which raises RecursionError (not ValueError) on deep nesting, before
    it changes any state; one such chunk used to fail the whole run
    (review round 3, conf9; _raw_content got the same fix in round 2)."""
    try:
        return normalizer.feed_sse(event_text)
    except RecursionError:
        return []


def _cut_strings(value: Any, keep: int) -> Any:
    """A copy of a decoded JSON value with every string longer than `keep`
    characters cut, and a note saying so. May raise RecursionError on very
    deep values (the caller falls back to a note).

    The note is written when the reply is stored, BEFORE the call runs, so
    it says only what is known then: the call is given the full value. It
    may still be refused, denied or interrupted; its result says which
    (review round 3, cont2)."""
    if isinstance(value, str):
        if len(value) <= keep:
            return value
        return (value[:keep] + f" [... cut by Manifold in this copy: this value was "
                               f"{len(value)} characters; the call was given the full "
                               f"value, and its result says what happened]")
    if isinstance(value, dict):
        return {key: _cut_strings(item, keep) for key, item in value.items()}
    if isinstance(value, list):
        return [_cut_strings(item, keep) for item in value]
    return value


def replay_arguments(text: str, over: Callable[[str], bool]) -> str | None:
    """The copy of a tool call's arguments that later requests replay, or
    None when the model's own text is replayed as it is (`over(text)` is
    false: it is within the spill bound).

    Decided once, when the reply is stored, and stored in the turn's
    tool_calls, so every later request renders the turn the same bytes
    (the prefix-cache rule). The copy is valid JSON: chat templates parse
    a call's arguments. Long strings are cut first (the path and the other
    short fields stay readable); if that is still too big, or the text was
    not a JSON object, a one-field note replaces the whole thing."""
    if not over(text):
        return None
    try:
        # The strict parser: text the call is refused for (NaN, 1e999, deep
        # nesting) gets the one-field note, never a cut copy holding a
        # value the copy could not be written with.
        value = ce.loads_arguments(text) if text else {}
    except ValueError:
        value = None
    if isinstance(value, dict):
        for keep in (REPLAY_ARGUMENT_STRING_KEEP, REPLAY_ARGUMENT_STRING_KEEP_SMALL):
            try:
                # escape_surrogates: a lone surrogate the cut copy kept stays
                # the escape the model wrote, so the copy can be stored and
                # sent (conf10). Other characters stay unescaped (a CJK
                # character is 3 bytes, its escape 6).
                cut = ce.escape_surrogates(json.dumps(_cut_strings(value, keep),
                                                   ensure_ascii=False))
            except (RecursionError, ValueError):
                break
            if not over(cut):
                return cut
    return json.dumps({"manifold_note": (
        f"The arguments of this call were {len(text)} characters, too large to repeat "
        f"here. The call was handled with the full text (its result says what "
        f"happened), and the session record keeps it.")})


def _int_or_none(value: Any) -> int | None:
    """A positive count somebody reported (a context window, a prompt
    size), or None. One past SQLite's INTEGER is not a count: see
    ce.reported_count (a model server listing max_model_len 2**70 used to
    make session creation fail on the insert)."""
    value = ce.reported_count(value)
    return value if value else None


def _listed_names(items) -> list | None:
    """A list of git's file names as it is stored, published and served:
    plain names, or rows naming a file under "path" ([{status, path}],
    [{path, reason}], [{path, error}]). None stays None.

    Each name is written the way git lists an unusual one
    (ce.display_name), so the list can be stored and two different names
    never look the same (review round 4 conf9, round 5 conf14). These
    lists are only ever shown; nothing finds a file by them."""
    if items is None:
        return None
    out = []
    for item in items:
        if isinstance(item, dict) and "path" in item:
            item = {**item, "path": ce.display_name(item["path"])}
        elif isinstance(item, str):
            item = ce.display_name(item)
        out.append(item)
    return ce.storable_value(out)


def _token_total(used: int, added: int) -> tuple[int, bool]:
    """(tokens_used after adding `added`, whether it was capped).

    Each count is at most SQLite's INTEGER, but a sum of them can pass it,
    and the column cannot hold that. The total then stays at the largest
    number the column holds and the caller flags the session's tokens as
    an estimate: the true total is at least that. A token budget, when one
    is set, has long since paused the session."""
    total = used + added
    if total > _SQLITE_MAX_INTEGER:
        return _SQLITE_MAX_INTEGER, True
    return total, False


def _title_from(message: str | None) -> str | None:
    for line in (message or "").splitlines():
        if line.strip():
            return line.strip()[:80]
    return None


def _stopped_text(kind: str | None) -> str:
    """TEXT_INTERRUPTED_STOPPED, worded for what was actually killed."""
    if kind == "docker":
        return ("Interrupted by the user while running; it was stopped (its "
                "sandbox container was killed). It may have partly run.")
    if kind == "remote":
        # On a box the login profile runs in the command's session first,
        # so what was stopped may include its background jobs (round 19).
        return ("Interrupted by the user while running; it was stopped on the "
                "instance, with every process in its login shell (the "
                "command's, or the login profile's) except any that detached "
                "(setsid, a daemon). It may have partly run.")
    return TEXT_INTERRUPTED_STOPPED


# A stop covers the command's whole process session, not only its group
# (review round 4, conf6); a process that detached is never stopped.
TEXT_INTERRUPTED_ESCAPED = (
    "Interrupted by the user while running; the processes in its session "
    "were stopped (on a GPU box or in Docker these can include the login "
    "profile's), but one that detached (setsid, a daemon) still held its "
    "output and may still be running. It may have partly run.")


# A confirmed stop that found the command's own process already gone, when
# the tool kept no exit code (round 15, conf4). "What the command did"
# rather than "how it ended": with no record that it started, it may not
# have run at all.
TEXT_INTERRUPTED_ENDED_UNKNOWN = (
    "Interrupted by the user as the command was ending: its process had "
    "already exited when the stop reached it, and what the command did is "
    "not known. What was left running in its session (on a GPU box or in "
    "Docker this can include the login profile's processes) was then "
    "stopped, except any process that detached (setsid, a daemon).")


def _killed_at_stop_text(kind: str | None) -> str:
    if kind == "docker":
        return "Its sandbox container was killed when the backend stopped."
    if kind == "remote":
        return ("It was stopped on the instance when the backend stopped, with "
                "every process in its login shell (the command's, or the login "
                "profile's) except any that detached.")
    return KILLED_AT_STOP_TEXT


class _NullNotifier:
    def notify(self, *_args, **_kwargs):
        return None


# -- per-run and per-call state -----------------------------------------------------


@dataclass
class _CallState:
    """One tool call of the batch being executed."""

    call: ToolCall
    prepared: Prepared | None = None
    started: bool = False           # tool_started was published
    done: bool = False              # output is final
    persisted: bool = False         # its tool turn is written
    output: ToolOutput | None = None
    approval: str | None = None     # approved | denied | expired | session_allow
    process: Any = None             # workspace.ProcessInfo, when one started
    latency_ms: int | None = None
    # Set by _settle_output: output.text is already the form the model sees
    # (spilled to scratch when large), and spilled_to names the scratch file.
    settled: bool = False
    spilled_to: str | None = None


def _has_answered(session: dict, turns: list[dict]) -> bool:
    """Whether the model that the session has now wrote any of its replies."""
    since = session.get("model_since_step")
    return any(t["role"] == "assistant" and (since is None or t["step_index"] > since)
               for t in turns)


class _WindowChanged(Exception):
    """Nothing was sent: the model reads another number of tokens than the
    session was measured against."""


@dataclass
class _Run:
    """What one run of one session holds while it is alive."""

    sid: str
    run_seq: int
    adapter: Any
    registry: ToolRegistry
    ctx: ToolContext
    checkpoints_available: bool
    checkpoints_reason: str | None
    # The role of whoever started this run (a message, a resume, a create).
    # MCP access is re-checked against it before every external call.
    role: str = "admin"
    # Set when a tool call was refused because the current config no
    # longer allows it; the run then pauses with ACCESS_REVOKED_REASON.
    # revoked_check: what failed ("principal", "workspace", "mcp_server").
    revoked: str | None = None
    revoked_check: str | None = None
    gate: ApprovalGate | None = None
    began: float | None = None      # by the runtime's clock
    # The model call in flight: text streamed so far (persisted as an
    # interrupted turn if the run is cancelled mid-reply).
    streaming: bool = False
    partial_content: list[str] = field(default_factory=list)
    partial_reasoning: list[str] = field(default_factory=list)
    stream_payload: dict | None = None
    stream_label: str | None = None
    normalizer: ChatStreamNormalizer | None = None
    # UTF-8 bytes of everything the model call in flight has generated so
    # far, read from the raw stream (_raw_parts): what is estimated as
    # generated when the call ends with no usage.
    generated_bytes: int = 0
    checkpointed_steps: set[int] = field(default_factory=set)
    # What this run's snapshots read already (checkpoints._snapshot_tree).
    seen_files: dict = field(default_factory=dict)
    approval_ids: dict[str, str] = field(default_factory=dict)
    repairs_in_row: int = 0
    force_compact: bool = False
    # Its machine did not answer for all of PATIENCE_SECONDS.
    machine_given_up: bool = False
    compact_cause: str | None = None
    # The current model call already compacted once after the server said
    # the request was too long; a second overflow pauses (DESIGN 11.3).
    overflow_retried: bool = False
    # The deeper model that the current model call goes to (None: the session's
    # own), and whether the request got as far as being sent.
    deep_model: str | None = None
    deep_asked: bool = False
    unavailable_noted: bool = False
    # The engine on this computer was asked how much its model reads (once in
    # each run). raise_window: the session's window is what it said, and this
    # is how to raise it.
    window_asked: bool = False
    raise_window: str | None = None
    loop_guard: LoopGuard = field(default_factory=LoopGuard)


@dataclass(eq=False)
class _RollbackClaim:
    """One rollback's hold on a workspace (DESIGN 20.12, conf22), or one
    merge's (phase 134: a helper's work merged into the workspace).

    While it is held no run starts on the workspace (the run is deferred)
    and no second rollback or merge begins. It is released when the TASK
    ends, not when whoever awaited it stops waiting: an interrupt or a
    cancelled request ends only the wait, never the rollback (conf15), so
    the workspace must stay held until the last file is written."""

    key: tuple
    holder: str                         # the session writing the workspace
    task: asyncio.Future | None = None  # the rollback itself, once started
    # Called with the finished task when the rollback ends, BEFORE the
    # claim is released (so before a deferred run starts and reads its
    # inbox). Used to tell a session whose run stopped waiting (conf8).
    on_end: list = field(default_factory=list)
    action: str = "rollback"            # rollback | merge (HELD_TOOLS)

    def in_progress(self) -> str:
        what = "a merge into" if self.action == "merge" else "a rollback of"
        return f"{what} this workspace is in progress (session {self.holder})"


@dataclass
class _Reply:
    """One finished model reply, as the stream delivered it."""

    content: str
    reasoning: str
    calls: list
    finish: Finish | None
    error: str | None
    raw_content: str
    dropped_calls: int
    repairs: int
    latency_ms: int
    payload: dict
    step: int
    label: str | None
    replay_reasoning: bool
    # max_tokens: the limit the model server received for this reply. The
    # gateway lowers what the harness asked for (requested_max_tokens) and
    # resends when the server says prompt + max_tokens does not fit its
    # window (review round 11, conf0).
    max_tokens: int
    requested_max_tokens: int
    # UTF-8 bytes of everything the stream said the model generated
    # (_raw_parts), estimated as the completion when no count came.
    generated_bytes: int
    # Phase 121: hybrid local <-> cloud-GPU tier metadata for this reply.
    tier: str | None = None
    escalated_model: str | None = None
    escalation_reason: str | None = None
    # The stream ended before the reply did, so the same request may bring a whole
    # one. Not true of a reply that Manifold itself stopped reading.
    broke_off: bool = False
    # Manifold stopped it, because the model wrote the same words over and over
    # (circles.py). None of its calls is taken.
    circles: bool = False


# -- the runtime ----------------------------------------------------------------------


class HarnessRuntime:
    """Harness sessions and their run loops. One instance per backend
    (app.state.harness); every public method is called on the event loop.

    Public API (each refusal raises HarnessError(status, message)):
    create_session, send_message, interrupt, resume, fork, rollback, get,
    list_sessions (alias list), mcp_servers_view, recover_after_restart,
    stop, resolve_model_info, is_running, local_folders_view,
    allow_local_folder, remove_local_folder; and for the routes' own checks
    (DESIGN 20.6): visible_session, approval_visible, approval_needs_admin.
    Control methods take the caller's principal AND role: the visibility
    and control rules of DESIGN 11.2 are enforced here, not only in routes.
    """

    def __init__(self, *, settings, db, gateway, scratch_root,
                 store: HarnessStore | None = None, events: EventHub | None = None,
                 orchestrator=None, queue=None, templates=None, dispatcher=None,
                 notifier=None, mcp=None, docker_probe=None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep=asyncio.sleep, model_info=None, mock_mode: bool = False,
                 adapter_factory=None, connection_for=None,
                 remote_allowed_roots=DEFAULT_REMOTE_ALLOWED_ROOTS,
                 spend_of_session=None, docker_kill=None, reap_leftover=None,
                 backend_dir=None, home=None, approval_now=None, secret_files=()):
        self.settings = settings
        self.hs = settings.harness
        self.db = db
        self.store = store or HarnessStore(db)
        self.events = events or EventHub(self.store)
        self.gateway = gateway
        self.scratch_root = Path(scratch_root)
        self._orchestrator = orchestrator
        self._queue = queue
        self._templates = templates
        self._dispatcher = dispatcher
        self._notifier = notifier or _NullNotifier()
        self._mcp = mcp
        self._docker_probe = docker_probe or docker_usable
        self._clock = clock
        self._sleep = sleep
        self._model_info = model_info
        self._mock_mode = mock_mode
        self._adapter_factory = adapter_factory
        self._connection_for = connection_for or self._default_connection
        self._remote_allowed_roots = tuple(remote_allowed_roots)
        if spend_of_session is None and orchestrator is not None:
            spend_of_session = (lambda sid: spend_for_session(db, orchestrator, sid))
        self._spend_fn = spend_of_session
        self._docker_kill = docker_kill or self._default_docker_kill
        self._reap = reap_leftover or reap_leftover_group
        self._backend_dir = (Path(backend_dir) if backend_dir is not None
                             else Path(__file__).resolve().parents[2])
        self._home = Path(home) if home is not None else Path.home()
        # The files a local root may never hold, wherever a symlink puts them
        # (validate_local_root): the .env and research-key vault the app
        # passes, and the database, which may be a link too (review round
        # 24, contested[0]).
        self._secret_files = (Path(settings.db_path), *map(Path, secret_files))
        # Phase 127: config.yaml's folders and the ones allowed from the app.
        self._folders = LocalFolders(
            db, configured=lambda: self.hs.local_roots, check=self._check_local_folder,
            off_reason=lambda: local_workspaces_off(**self._local_workspace_facts()))
        self._approval_now = approval_now
        # Restart recovery asks the runtime to deal with processes a dead
        # backend left running (DESIGN 20.11).
        self.store.kill_leftover = self._kill_leftover

        self._tasks: dict[str, asyncio.Task] = {}
        self._runs: dict[str, _Run] = {}
        self._interrupts: dict[str, str] = {}      # sid -> "user" | "cancel" | restart
        self._adapters: dict[str, Any] = {}
        self._mcp_specs: dict[str, dict[str, McpToolSpec]] = {}
        self._replay_reasoning: dict[str, bool] = {}
        self._stopping = False
        # DESIGN 20.12 + review round 1 (conf22): a rollback and a run start
        # on the same workspace exclude each other. workspace key -> the
        # claim. Taken in the same event-loop step as the busy-sharer check
        # (no await between them), released when the rollback task ends.
        self._rollback_claims: dict[tuple, _RollbackClaim] = {}
        # Rollbacks still running: an interrupt or a cancel left them to
        # finish (conf15). stop() waits for them before the backend closes
        # the database and the connections they write through.
        self._rollback_tasks: set[asyncio.Future] = set()
        # Checkpoints that this backend saved before a rollback or a merge.
        self._under_way: set[str] = set()
        # Runs that could not start because their workspace was being
        # rolled back: sid -> the role that asked. Started on release. The
        # row shows it: status_reason WAITING_FOR_ROLLBACK_REASON (conf1).
        self._deferred_starts: dict[str, str] = {}
        # Messages sent while an interrupt was still stopping the run: sid ->
        # the role that sent one. A new run starts when the interrupted run
        # has stopped (review round 3, cont1).
        self._after_interrupt: dict[str, str] = {}
        # One output is settled (spilled) at a time: the work is Python and
        # C code that holds the GIL, so more threads doing it at once only
        # take the GIL from the event loop more often (conf12).
        self._spill_slot = asyncio.Semaphore(1)
        # Phase 120: SwarmOrchestrator attached by create_app (or tests).
        self.swarm: Any | None = None
        # Phase 123: eval worktree tracking + auto-seal opt-out for eval-owned runs.
        self._skip_auto_seal: set[str] = set()
        self._eval_parent_roots: dict[str, str] = {}
        self._eval_max_steps: dict[str, int] = {}

    # ==================================================================================
    # lifecycle
    # ==================================================================================

    def recover_after_restart(self) -> list[str]:
        """Lifespan startup, after fail_orphaned_agent_runs: pause every
        session a dead backend left running, with honest results for its
        unfinished tool calls. Idempotent."""
        recovered = self.store.recover_after_restart(
            publish=self.events.publish, alive={*self._tasks, *self._deferred_starts})
        self._say_what_was_cut()
        for sid in recovered:
            self._ring(sid, "paused", RESTART_CAUSE)
        return recovered

    async def stop(self, timeout: float = STOP_WAIT_SECONDS) -> None:
        """Lifespan shutdown (DESIGN 20.13): cancel every run and wait for
        each to write paused/interrupted_by_restart, bounded by `timeout`.

        A rollback is never cut in half (conf15): a run cancelled during
        git_rollback waits for it, and so does this, for EVERY rollback
        still running, however long it takes. The lifespan closes the SSH
        connections and the database right after this returns, so giving
        up would cut the rollback anyway and lose its safety checkpoint,
        its notes and its audit row (review round 3, conf20: it used to
        give up after 60 s). Each step of a rollback has its own timeout,
        so the wait ends; it is logged every ROLLBACK_STOP_LOG_SECONDS."""
        self._stopping = True
        tasks = dict(self._tasks)
        for sid, task in tasks.items():
            # A cancel the user already asked for (its run still waiting for
            # a rollback) stays a cancel: the session must end cancelled,
            # not paused and resumable (review round 3, same class as cont1).
            if self._interrupts.get(sid) != "cancel":
                self._interrupts[sid] = RESTART_CAUSE
            task.cancel()
        await self._wait_cancelled(tasks, timeout)
        waited = False
        while True:
            rollbacks = [t for t in self._rollback_tasks if not t.done()]
            if not rollbacks:
                break
            if waited:
                holders = sorted(claim.holder for claim in self._rollback_claims.values())
                log.warning("shutdown is waiting for %d workspace rollback(s) or merge(s) "
                            "to finish "
                            "(sessions %s)", len(rollbacks), ", ".join(holders) or "?")
            waited = True
            await asyncio.wait(rollbacks, timeout=ROLLBACK_STOP_LOG_SECONDS)
        if waited:
            # The runs that waited for those rollbacks now write their own
            # paused/interrupted_by_restart; give them a moment.
            left = [t for t in tasks.values() if not t.done()]
            if left:
                await asyncio.wait(left, timeout=timeout)

    def is_running(self, session_id: str) -> bool:
        return session_id in self._tasks

    # ==================================================================================
    # access control (DESIGN 11.2 + 20.6)
    # ==================================================================================

    @staticmethod
    def _visible(session: dict, role: str) -> bool:
        return session["workspace_kind"] != "local" or role == "admin"

    def _session_or_404(self, session_id: str) -> dict:
        session = self.db.get_harness_session(session_id)
        if session is None:
            raise HarnessError(404, f"harness session {session_id} not found")
        return session

    def _visible_session(self, session_id: str, role: str) -> dict:
        """The session, or 404 when it does not exist OR the caller may not
        see it. A non-admin reading a local session gets 404, but its id
        still appears to them in the audit log and the bell (only ids,
        tool names and timing, never a command, path or diff)."""
        session = self._session_or_404(session_id)
        if not self._visible(session, role):
            raise HarnessError(404, f"harness session {session_id} not found")
        return session

    def visible_session(self, session_id: str, *, role: str) -> dict:
        """The raw session row for a caller who may see it, else 404. For
        routes that serve a session's events (SSE, long-poll): they must
        refuse BEFORE streaming, with the same rule as get()."""
        return self._visible_session(session_id, role)

    def approval_visible(self, approval: dict, *, role: str) -> bool:
        """DESIGN 20.6, GET /approvals/pending: a non-admin does not see the
        cards of local-workspace harness sessions."""
        if role == "admin":
            return True
        session = self._harness_session_of(approval)
        return session is None or session["workspace_kind"] != "local"

    def over_spend_limit(self, session_id: str) -> str | None:
        """Why a machine for a job of this session may not be launched now
        (Dispatcher.over_spend_limit, Phase 325)."""
        return over_spend_limit(self.db, self._spend_fn, session_id)

    def instance_in_use(self, instance_id: str) -> str | None:
        """Why the harness is using GPU instance `instance_id` right now, or
        None (review round 19, conf6). The idle reaper asks this at every
        verdict (Dispatcher.harness_in_use) and never reaps a box while it
        answers: a live run of a remote_gpu session on it (a command, a
        model turn, or a wait for an approval, all inside the run's task),
        or a rollback of such a workspace. In-memory state only, no await:
        a row left "running" with no live task does not keep a box billing."""
        for sid, task in list(self._tasks.items()):
            if task.done():
                continue
            session = self.db.get_harness_session(sid)
            if (session and session.get("workspace_kind") == "remote_gpu"
                    and session.get("instance_id") == instance_id):
                return (f"agent harness session {sid} is running on this instance "
                        f"(status {session.get('status')})")
        for key, claim in list(self._rollback_claims.items()):
            if key[0] == "remote_gpu" and key[1] == instance_id:
                doing = ("merging a helper's work into" if claim.action == "merge"
                         else "rolling back")
                return (f"agent harness session {claim.holder} is {doing} "
                        f"its workspace on this instance")
        return None

    def pending_approvals(self, *, role: str) -> list[dict]:
        """Every pending card `role` may see (Autopilot's included), each
        one made servable. For GET /approvals/pending.

        That list is shared by everyone, so no single card may break it. A
        card's args come from a model (a preview quotes its arguments) and
        are stored as JSON text, which keeps NaN and Infinity; one such
        card made the whole list answer 500 until it was decided (review
        round 5, conf9). New harness cards are made servable when they are
        created (ApprovalGate.request), and the app's JSON writer leaves
        out a value it cannot write. This covers what those two do not: a
        card an older build stored, or one another writer made, is shown
        with NaN as the text "nan" (never as a number, and not silently
        missing) and with nesting cut at ce.MAX_VALUE_DEPTH, before
        FastAPI's own encoder, which recurses, ever sees it."""
        return [ce.storable_value(card) for card in self.db.pending_approvals()
                if self.approval_visible(card, role=role)]

    def approval_needs_admin(self, approval: dict) -> bool:
        """DESIGN 20.6, POST /approvals/{id}: deciding a harness card needs
        admin when the session is local (approving a host command runs it
        on this machine) or when it is an external MCP call to a server
        whose config does not set "operators": true."""
        session = self._harness_session_of(approval)
        if session is None:
            return False
        if session["workspace_kind"] == "local":
            return True
        if approval.get("action") == "external_mcp_write":
            server = (approval.get("args") or {}).get("server")
            cfg = (self._mcp.server_config(server)
                   if self._mcp is not None and server else None)
            return not (cfg is not None and cfg.operators)
        return False

    # -- allow for this session (Phase 126) ---------------------------------------------
    # A person approving a shell card may add "and do not ask again for this
    # exact command in this session". approvals.py holds the rule (which
    # cards may offer it, what counts as the same command); here the allow
    # is written when such an approval is given, shown in the session view,
    # used in _run_sequential, and revoked.

    def check_session_allow(self, approval: dict | None, *, principal: str | None,
                            role: str) -> None:
        """Refuse (HarnessError) to approve this card "for this session".

        For POST /approvals/{id} with allow_for_session. Asked BEFORE the
        card is decided, so a refusal leaves it pending and the person can
        still approve it once. A card that does not exist is the route's
        409, not a refusal made here.

        Approving one card is open to any operator (but for a local
        session's). A standing permission is more: it is control of the
        session, so it needs who may control it, the same people who may
        revoke it (_control_session)."""
        if approval is None:
            return
        session = self._harness_session_of(approval)
        if session is None:
            raise HarnessError(
                422, "allow_for_session is only for an agent-harness shell command, and "
                     "this approval is not one. Send approve without allow_for_session.")
        args = approval.get("args") or {}
        if args.get("session_allow") is not True or session_allow_key(args.get("preview")) is None:
            raise HarnessError(
                422, "this approval cannot be allowed for the session. Only a shell "
                     "command classified build_test or mutating can, and only when the "
                     "card shows it exactly. Send approve without allow_for_session to "
                     "approve it once.")
        self._control_session(session["id"], principal, role)

    def grant_session_allow(self, approval: dict, *, principal: str | None) -> dict:
        """Record the allow of a card that was just approved "for this
        session": the row, one audit row, one session event. Returns the row.

        Only for a card check_session_allow let through. The decide route
        calls it right after the card's status changed, with no await in
        between, so the run cannot reach its next call before the row is
        there. The audit row names no command (viewers read the audit log);
        the event does, and a local session's events are admin-only."""
        sid = self._harness_session_of(approval)["id"]
        command, cwd, sandbox = session_allow_key(approval["args"]["preview"])
        who = principal or "api"
        allow = self.db.add_harness_command_allow(
            sid, command=command, cwd=cwd, sandbox=sandbox,
            approval_id=approval["id"], granted_by=who)
        self.db.record_audit(who, "harness_command_allow_granted", json.dumps(
            {"session": sid, "approval_id": approval["id"], "allow_id": allow["id"]},
            sort_keys=True))
        self.events.publish(sid, "command_allow_granted", dict(allow))
        return allow

    def revoke_command_allow(self, session_id: str, allow_id: str, *,
                             principal: str | None, role: str) -> dict:
        """Take one allow back: the command asks again from its next call.
        Works while the session is running (that is when it matters); a
        command already started is not stopped by it."""
        session = self._control_session(session_id, principal, role)
        _refuse_lone_surrogates(allow_id=allow_id)      # sqlite cannot look it up
        if not self.db.delete_harness_command_allow(session_id, allow_id):
            raise HarnessError(404, f"allow {allow_id} not found in session {session_id}")
        self.db.record_audit(principal or "api", "harness_command_allow_revoked", json.dumps(
            {"session": session_id, "allow_id": allow_id}, sort_keys=True))
        self.events.publish(session_id, "command_allow_revoked", {"allow_id": allow_id})
        return {"session_id": session_id, "revoked": allow_id,
                "command_allows": self._live_command_allows(session)}

    def _live_command_allows(self, session: dict) -> list[dict]:
        """The session's allowed commands that count now, oldest first. One
        whose key was since revoked, or could no longer approve this
        session's cards, is left out: that command asks again."""
        needed = "admin" if session["workspace_kind"] == "local" else "operator"
        return [row for row in self.db.list_harness_command_allows(session["id"])
                if may_still_decide(self.db, row["granted_by"], needed)]

    def _session_allow_for(self, run: _Run, item: _CallState) -> dict | None:
        """The allow that lets this call run without a card, or None."""
        return matching_session_allow(
            self._live_command_allows(run.ctx.session), item.call.name,
            item.prepared.approval_class, item.prepared.preview)

    def _harness_session_of(self, approval: dict) -> dict | None:
        run_id = approval.get("run_id") or ""
        if not run_id.startswith("harness:"):
            return None
        return self.db.get_harness_session(run_id[len("harness:"):])

    def _control_session(self, session_id: str, principal: str | None,
                         role: str) -> dict:
        """The session, if this caller may control it: admin always; the
        creator for a non-local session; nobody else."""
        session = self._session_or_404(session_id)
        if role == "admin":
            return session
        if session["workspace_kind"] == "local":
            raise HarnessError(403, "local-workspace sessions need the admin role")
        creator = session.get("created_by")
        if creator is None:
            raise HarnessError(403, f"session {session_id} has no recorded "
                                    f"creator; only an admin can control it")
        if creator != principal:
            raise HarnessError(403, f"session {session_id} belongs to {creator}")
        return session

    # ==================================================================================
    # create_session
    # ==================================================================================

    async def create_session(self, req, *, principal: str | None, role: str) -> dict:
        """Validate (DESIGN 5.3 / 20.4 / 20.6), resolve the model, freeze
        the system prompt and tools, write the row, audit. With
        `req.message`, queue it and start the run."""
        if self._stopping:
            raise HarnessError(503, "the backend is shutting down")
        # Text the database could not store is refused before anything is
        # opened or written (conf10; the title in round 4 answered 500).
        _refuse_lone_surrogates(
            model=_field(req, "model"), title=_field(req, "title"),
            message=_field(req, "message"), note=_field(req, "note"),
            workspace_root=_field(req, "workspace_root"),
            instance_id=_field(req, "instance_id"),
            mcp_servers=_field(req, "mcp_servers", []))
        _refuse_unstorable_limits(_field(req, "token_budget"),
                                  _field(req, "spend_limit_usd"))
        hs = self.hs
        model_ref = str(_field(req, "model", "")).strip()
        if not model_ref:
            raise HarnessError(422, "model is required")
        kind = _field(req, "workspace_kind", "none")
        if kind not in WORKSPACE_KINDS:
            raise HarnessError(422, f"workspace_kind must be one of {', '.join(WORKSPACE_KINDS)}")
        requested_mode = _field(req, "tool_mode", "auto")
        if requested_mode not in TOOL_MODES:
            raise HarnessError(422, f"tool_mode must be one of {', '.join(TOOL_MODES)}")
        try:
            gated = effective_gated(hs.gated_classes, _field(req, "gated_classes", []))
        except ValueError as exc:
            raise HarnessError(422, str(exc)) from exc
        if kind == "local" and role != "admin":
            raise HarnessError(403, "local workspaces need the admin role: approving a "
                                    "command there runs it on this computer")
        mcp_servers = list(dict.fromkeys(_field(req, "mcp_servers", []) or []))
        self._check_mcp_servers(mcp_servers, role)

        raw_tier_policy = _field(req, "model_tier_policy")
        tier_policy: dict | None = None
        if raw_tier_policy is not None:
            from app.harness.escalation import TierPolicyError, validate_tier_policy
            policy_dict = (
                raw_tier_policy.model_dump()
                if hasattr(raw_tier_policy, "model_dump")
                else raw_tier_policy
            )
            try:
                tier_policy = validate_tier_policy(policy_dict, fast_model=model_ref)
            except TierPolicyError as exc:
                raise HarnessError(422, str(exc)) from exc
            await self._check_deep_model(tier_policy["deep_model"], principal, now=False)

        sid = new_session_id()
        wanted, image = self._sandbox_request(kind, _field(req, "sandbox"),
                                              _field(req, "sandbox_image"))
        root, instance_id, sandbox, adapter = await self._open_workspace(
            sid, kind, _field(req, "workspace_root"), _field(req, "instance_id"),
            wanted=wanted, image=image)
        image = image if sandbox == "docker" else None
        git_pin = None
        if kind == "none":
            checkpoints_ok, _reason = False, "this session has no workspace"
        else:
            try:
                checkpoints_ok, _reason = await checkpoint_support(adapter)
                # Recorded with the session so a restarted backend keeps
                # working on this same repository (review round 4, conf4).
                git_pin = dataclasses.asdict(await adapter.git_pin())
            except WorkspaceError as exc:
                raise HarnessError(409, str(exc)) from exc
        specs = await self._list_mcp_specs(mcp_servers)
        manifold_ops = bool(_field(req, "manifold_ops", True)) and self._orchestrator is not None
        swarm_enabled = bool(_field(req, "swarm", False)) and self.swarm is not None
        registry = ToolRegistry.for_session(
            workspace_kind=kind, manifold_ops=manifold_ops, mcp_specs=specs,
            checkpoints_available=checkpoints_ok, swarm_tools=swarm_enabled,
            escalation_tool=tier_policy is not None)
        info = await self.resolve_model_info(
            model_ref, principal=principal,
            context_window=_field(req, "context_window"), tool_mode=requested_mode)

        # An MCP server's descriptions and schemas are its own JSON text: a
        # lone surrogate in them could not be stored in tools_json, hashed,
        # or sent in a request (review round 4, same class as conf9).
        schemas = registry.schemas()
        # A schema is sent with every request, so it is never altered to
        # make it fit. One holding NaN or an infinity (mcp_client skips
        # such a tool; this is the backstop for any other source) would be
        # frozen into tools_json and fail every later request, for the
        # session's whole life (review round 5, conf12).
        # (Checked against the bound for whole stored values: a schema
        # mcp_client accepted sits a few levels down in this list.)
        problem = ce.unholdable(schemas, max_depth=ce.MAX_VALUE_DEPTH)
        if problem is not None:
            raise HarnessError(409, f"a tool's schema holds {problem}, so it cannot be "
                                    f"sent to a model; the session was not created")
        schemas = ce.storable_value(schemas)
        # tools_json keeps the frozen schemas in BOTH modes: after a restart
        # the registry's MCP tools are rebuilt from it. Fallback requests
        # never send it (context_engine.session_tools).
        tools_json = ce.canonical_json(schemas)
        pinned, skipped = (await self._read_pinned(adapter)) if kind != "none" else ([], [])
        system_prompt = ce.display_text(prompts.build_system_prompt(
            workspace=self._prompt_workspace(kind, root, sandbox, checkpoints_ok, image),
            tool_mode=info["tool_mode"], tool_names=registry.names(),
            pinned=pinned, project_brief=self._project_brief(kind, mcp_servers),
            fallback_tools=schemas if info["tool_mode"] == "fallback" else None,
            pinned_max_bytes=hs.pinned_max_bytes, pinned_skipped=skipped))
        message = _field(req, "message")
        title = (str(_field(req, "title", "")).strip()
                 or _title_from(message) or f"Agent session on {model_ref}")
        row = {
            "id": sid, "title": title[:TITLE_MAX], "created_by": principal,
            "workspace_kind": kind, "workspace_root": root, "instance_id": instance_id,
            "sandbox": sandbox, "sandbox_image": image, "git_pin": git_pin,
            "model_ref": model_ref,
            "status": "idle",
            "system_prompt": system_prompt, "tools_json": tools_json,
            "system_prompt_hash": system_prompt_hash(system_prompt, tools_json),
            "tool_mode": info["tool_mode"], "tool_mode_reason": info["tool_mode_reason"],
            "context_window": info["context_window"],
            "context_window_source": info["context_window_source"],
            "max_output_tokens": _field(req, "max_output_tokens") or hs.max_output_tokens,
            "temperature": _field(req, "temperature"),
            "gated_classes": ordered_classes(gated), "mcp_servers": mcp_servers,
            "manifold_ops": manifold_ops,
            "token_budget": _field(req, "token_budget"),
            "spend_limit_usd": _field(req, "spend_limit_usd"),
        }
        self.db.create_harness_session(row)
        if tier_policy is not None:
            self.db.upsert_harness_tier_policy({"session_id": sid, **tier_policy})
        self._adapters[sid] = adapter
        self._mcp_specs[sid] = {spec.namespaced: spec for spec in specs}
        self._replay_reasoning[sid] = info["attempt_kind"] in REPLAY_REASONING_KINDS

        detail: dict = {"session": sid, "workspace_kind": kind}
        if kind != "local":
            detail.update({"model": model_ref, "instance_id": instance_id,
                           "workspace_root": root, "mcp_servers": mcp_servers})
        note = _field(req, "note")
        if note:
            detail["note"] = str(note)[:200]
        self.db.record_audit(principal or "api", "harness_session_start",
                             json.dumps(detail, sort_keys=True))
        self.events.publish(sid, "session_status", {"status": "idle", "reason": None})
        if message:
            self.db.add_harness_inbox(sid, str(message), kind="user", created_by=principal)
            self._start_run(sid, role=role)
        return self._view(self._session_or_404(sid))

    async def create_child_session(
        self,
        *,
        session_id: str,
        parent_session: dict,
        title: str,
        model: str,
        workspace_kind: str,
        workspace_root: str | None,
        instance_id: str | None,
        message: str,
        allowed_tools: frozenset[str],
        manifold_ops: bool,
        mcp_servers: list[str],
        swarm_tools: bool,
        role_prompt_appendix: str,
        token_budget: int | None,
        spend_limit_usd: float | None,
        principal: str | None,
        role: str,
        is_worktree: bool,
        subagent_record: dict,
    ) -> dict:
        """Create a durable child subagent session for SwarmOrchestrator
        (Phase 120). Reuses the full Phase 119 security, prefix-cache, and
        persistence pipeline while scoping tools and prompt to the role."""
        if self._stopping:
            raise HarnessError(503, "the backend is shutting down")
        if workspace_kind == "local" and role != "admin":
            raise HarnessError(
                403,
                "local workspaces need the admin role: approving a command "
                "there runs it on this computer",
            )
        hs = self.hs
        gated = effective_gated(hs.gated_classes, parent_session.get("gated_classes") or [])
        self._check_mcp_servers(mcp_servers, role)

        # A helper's commands run where its parent's do, in the same image:
        # whoever started the parent chose that (Phase 129).
        wanted, image = "auto", self.hs.sandbox_image
        if parent_session["workspace_kind"] == "local":
            wanted = parent_session["sandbox"]
            image = parent_session.get("sandbox_image") or image

        # Open workspace adapter (worktree roots live inside scratch_root/worktrees
        # locally, or /workspace/ephemeral/manifold-worktrees remotely).
        if workspace_kind == "none":
            root, inst_id, sandbox, adapter = None, None, "none", NullWorkspace()
        elif workspace_kind == "local" and is_worktree:
            wt_base = (self.scratch_root.resolve() / "worktrees").resolve()
            resolved = Path(str(workspace_root)).resolve()
            if wt_base not in resolved.parents or not resolved.is_dir():
                raise HarnessError(
                    409, "subagent worktree path is outside the managed worktrees directory"
                )
            sandbox = await self._local_sandbox(wanted)
            row_tmp = {
                "id": session_id, "workspace_kind": "local",
                "workspace_root": str(resolved), "sandbox": sandbox,
                "sandbox_image": image, "instance_id": None,
            }
            adapter = self._make_adapter(row_tmp)
            if isinstance(adapter, LocalWorkspaceAdapter):
                try:
                    adapter.root_identity()
                except WorkspaceUnavailable as exc:
                    raise HarnessError(409, str(exc)) from exc
            root, inst_id = str(resolved), None
        else:
            root, inst_id, sandbox, adapter = await self._open_workspace(
                session_id, workspace_kind, workspace_root, instance_id,
                wanted=wanted, image=image
            )
        image = image if sandbox == "docker" else None

        git_pin = None
        if workspace_kind == "none":
            checkpoints_ok, _reason = False, "this session has no workspace"
        else:
            try:
                checkpoints_ok, _reason = await checkpoint_support(adapter)
                git_pin = dataclasses.asdict(await adapter.git_pin())
            except WorkspaceError as exc:
                raise HarnessError(409, str(exc)) from exc

        specs = await self._list_mcp_specs(mcp_servers)
        can_manifold = bool(manifold_ops) and self._orchestrator is not None
        registry = ToolRegistry.for_session(
            workspace_kind=workspace_kind,
            manifold_ops=can_manifold,
            mcp_specs=specs,
            checkpoints_available=checkpoints_ok,
            swarm_tools=swarm_tools and self.swarm is not None,
            allowed_tools=allowed_tools,
        )
        info = await self.resolve_model_info(
            model,
            principal=principal,
            context_window=parent_session.get("context_window"),
            # What is right for the parent's model says nothing about another.
            tool_mode=(parent_session.get("tool_mode", "auto")
                       if model == parent_session.get("model_ref") else "auto"),
        )
        schemas = ce.storable_value(registry.schemas())
        tools_json = ce.canonical_json(schemas)
        pinned, skipped = (
            (await self._read_pinned(adapter)) if workspace_kind != "none" else ([], [])
        )
        base_prompt = prompts.build_system_prompt(
            workspace=self._prompt_workspace(
                workspace_kind, root, sandbox, checkpoints_ok, image),
            tool_mode=info["tool_mode"],
            tool_names=registry.names(),
            pinned=pinned,
            project_brief=self._project_brief(workspace_kind, mcp_servers),
            fallback_tools=schemas if info["tool_mode"] == "fallback" else None,
            pinned_max_bytes=hs.pinned_max_bytes,
            pinned_skipped=skipped,
        )
        if role_prompt_appendix:
            base_prompt = base_prompt + "\n\n" + role_prompt_appendix.strip()
        system_prompt = ce.display_text(base_prompt)

        row = {
            "id": session_id,
            "title": title[:TITLE_MAX],
            "created_by": principal,
            "workspace_kind": workspace_kind,
            "workspace_root": root,
            "instance_id": inst_id,
            "sandbox": sandbox,
            "sandbox_image": image,
            "git_pin": git_pin,
            "model_ref": model,
            "status": "idle",
            "system_prompt": system_prompt,
            "tools_json": tools_json,
            "system_prompt_hash": system_prompt_hash(system_prompt, tools_json),
            "tool_mode": info["tool_mode"],
            "tool_mode_reason": info["tool_mode_reason"],
            "context_window": info["context_window"],
            "context_window_source": info["context_window_source"],
            "max_output_tokens": parent_session.get("max_output_tokens") or hs.max_output_tokens,
            "temperature": parent_session.get("temperature"),
            "gated_classes": ordered_classes(gated),
            "mcp_servers": mcp_servers,
            "manifold_ops": can_manifold,
            "parent_session_id": parent_session["id"],
            "token_budget": token_budget,
            "spend_limit_usd": spend_limit_usd,
        }
        self.db.create_harness_session(row)
        self.db.create_harness_subagent(subagent_record)
        self._adapters[session_id] = adapter
        self._mcp_specs[session_id] = {spec.namespaced: spec for spec in specs}
        self._replay_reasoning[session_id] = info["attempt_kind"] in REPLAY_REASONING_KINDS

        self.events.publish(session_id, "session_status", {"status": "idle", "reason": None})
        self.db.add_harness_inbox(session_id, str(message), kind="user", created_by=principal)
        self._start_run(session_id, role=role)
        return self._view(self._session_or_404(session_id))

    def _check_mcp_servers(self, names: list[str], role: str) -> None:
        """DESIGN 20.6: naming MCP servers needs admin unless every one of
        them is configured with "operators": true."""
        for name in names:
            found = self._mcp_problem(name, role, existing=False)
            if found is not None:
                raise HarnessError(*found)

    def _mcp_problem(self, name: str, role: str, *,
                     existing: bool) -> tuple[int, str] | None:
        """(status, reason) when `role` may not give MCP server `name` to a
        session under the CURRENT config, else None. The same rule at
        creation (DESIGN 20.6) and, with existing=True, for every later
        run and call of a session that already holds the server (review
        round 1, cont0): a server that was disabled, removed or closed to
        operators stops being usable in sessions made before the change."""
        if self._mcp is None:
            return 409, "no MCP client is configured in this backend"
        # Read the file once. When it cannot be parsed, no server is listed
        # at all, so "not configured" would name the wrong cause: the
        # server may well be in the file (review round 2, conf3). The
        # config_error never holds a value or the path.
        config = self._mcp.config()
        if config.config_error:
            return 409, f"the MCP servers config cannot be read ({config.config_error})"
        cfg = config.get(name)
        if cfg is None:
            if existing:
                return 409, f"MCP server {name} is no longer configured"
            return 422, f"unknown MCP server {name!r}"
        if not cfg.valid:
            return 409, f"MCP server {name} is misconfigured: {cfg.error}"
        if not cfg.enabled:
            return 409, f"MCP server {name} is disabled"
        if role != "admin" and not cfg.operators:
            return 403, (f"MCP server {name} is admin-only (its config does not set "
                         f"\"operators\": true)")
        return None

    def _local_workspace_facts(self) -> dict:
        """What local_workspaces_off decides from."""
        return {"is_windows": os.name == "nt", "mock_mode": self._mock_mode,
                "has_api_token": bool(getattr(self.settings, "api_token", ""))}

    def _protected_folder_facts(self) -> dict:
        """What refuse_protected_folder decides from."""
        return {"data_dirs": (DATA_ROOT, Path(self.settings.db_path).parent),
                "backend_dir": self._backend_dir, "home": self._home,
                "secret_files": self._secret_files}

    def _validate_local_root(self, root) -> Path:
        """validate_local_root with the CURRENT settings and allowed folders
        (RootRefused when refused)."""
        return validate_local_root(root, local_roots=self._folders.roots(),
                                   **self._protected_folder_facts(),
                                   **self._local_workspace_facts())

    def _check_local_folder(self, path: str) -> Path:
        """The folder an admin asks to allow, as a session would open it: the
        same refusals, less the one it is about to lift. RootRefused when
        no session could."""
        off = local_workspaces_off(**self._local_workspace_facts())
        if off is not None:
            raise RootRefused(409, off)
        root = resolve_local_folder(path)
        refuse_protected_folder(root, **self._protected_folder_facts())
        return root

    async def local_folders_view(self) -> dict:
        """The folders local sessions may work in (admins only)."""
        return await self._folders.view()

    async def allow_local_folder(self, path: str, *, principal: str | None) -> dict:
        """Let local sessions work in a folder and everything under it, from
        now on. For an admin on this machine: the route checks both."""
        try:
            return await self._folders.allow(path, principal=principal)
        except RootRefused as exc:
            raise HarnessError(exc.status, exc.message) from exc

    def remove_local_folder(self, folder_id: str, *, principal: str | None) -> None:
        """Stop allowing a folder. A session working in it stops before its
        next tool call (access_revoked); a command already started is not
        stopped by this."""
        if not self._folders.remove(folder_id, principal=principal):
            raise HarnessError(404, f"no folder with the id {folder_id} was added here. A "
                                    f"folder listed in config.yaml is removed there.")

    def _is_managed_worktree_path(self, path: str | None) -> bool:
        if not path:
            return False
        try:
            wt_base = (self.scratch_root.resolve() / "worktrees").resolve()
            resolved = Path(str(path)).resolve()
            return wt_base in resolved.parents and str(resolved) == str(path)
        except OSError:
            return False

    def _local_root_problem(self, session: dict) -> str | None:
        """Why a LOCAL session's workspace may no longer be used under the
        CURRENT config, else None (always None for other kinds).

        Owner decision 3 ("empty list = local sessions off") and the 20.4
        refusals hold for the life of a session: an admin who empties or
        narrows harness.local_roots, removes a folder in Settings, or makes
        local_sandbox "docker", is obeyed by sessions created before the
        change too (review round 1, conf6)."""
        if session["workspace_kind"] != "local":
            return None
        stored = session.get("workspace_root")
        sub = self.db.get_harness_subagent(session["id"])
        if sub is not None and self._is_managed_worktree_path(stored):
            # Phase 120: a local worktree (or a nested child inheriting it)
            # lives in scratch_root/worktrees/<id>, outside every allowed
            # folder, so validate BOTH path confinement AND that its parent
            # workspace is still in one.
            parent = self.db.get_harness_session(sub["parent_session_id"])
            if parent is None:
                return "parent session for this worktree no longer exists"
            parent_prob = self._local_root_problem(parent)
            if parent_prob is not None:
                return parent_prob
            if session.get("sandbox") == "host" and self.hs.local_sandbox == "docker":
                return ("harness.local_sandbox is now 'docker', but this session runs "
                        "commands on the host")
            return None
        if session["id"] in self._eval_parent_roots and self._is_managed_worktree_path(stored):
            try:
                self._validate_local_root(self._eval_parent_roots[session["id"]])
            except RootRefused as exc:
                return exc.message
            if session.get("sandbox") == "host" and self.hs.local_sandbox == "docker":
                return ("harness.local_sandbox is now 'docker', but this session runs "
                        "commands on the host")
            return None
        try:
            root = self._validate_local_root(stored)
        except RootRefused as exc:
            return exc.message
        if str(root) != stored:
            # The stored root was a real path at creation; if it now
            # resolves elsewhere (replaced by a symlink), it is not the
            # folder this session was given.
            return f"{stored} now resolves to {root}, not the folder this session was given"
        if session.get("sandbox") == "host" and self.hs.local_sandbox == "docker":
            return ("harness.local_sandbox is now 'docker', but this session runs "
                    "commands on the host")
        return None

    def _access_problem(self, session: dict, role: str, *, mcp: bool = True,
                        creator: bool = True) -> tuple[int, str, str] | None:
        """(status, reason, check) when this session may not run now under
        the CURRENT config (its local root, its sandbox, and with `mcp` the
        MCP servers it holds, for a run started by `role`), else None.
        With `creator`, also when its creator's key no longer allows a run
        under that name (approvals.principal_problem). `check` names what
        failed ("principal", "workspace" or "mcp_server") for the audit
        row."""
        if creator:
            # A run acts as the session's creator whoever starts it, so a
            # revoked creator stops every new run (review round 15,
            # contested1). Fork and rollback skip this: a fork is a new
            # session of the caller's, and a rollback is the caller's act.
            problem = principal_problem(self.db, session.get("created_by"))
            if problem is not None:
                return 409, problem, "principal"
        problem = self._local_root_problem(session)
        if problem is not None:
            return 409, problem, "workspace"
        if mcp:
            for name in session.get("mcp_servers") or []:
                found = self._mcp_problem(name, role, existing=True)
                if found is not None:
                    return found[0], found[1], "mcp_server"
        return None

    def _audit_access_refused(self, session: dict, *, actor: str, at: str, check: str,
                              reason: str, by: str | None = None) -> None:
        """One harness_access_refused row. A LOCAL session's row names no
        path (DESIGN 20.6: the audit log is readable by viewers), so its
        reason is left out; the session's own last_error / the caller's 409
        carry it."""
        detail: dict = {"session": session["id"], "check": check, "at": at}
        if session["workspace_kind"] != "local":
            detail["reason"] = ce.display_text(reason[:300])
        if by:
            detail["by"] = by
        try:
            self.db.record_audit(actor, "harness_access_refused",
                                 json.dumps(detail, sort_keys=True))
        except Exception:
            log.exception("audit harness_access_refused failed for %s", session["id"])

    def _require_access(self, session: dict, *, principal: str | None, role: str,
                        at: str, mcp: bool = True, creator: bool = True) -> None:
        """Refuse a control call (HarnessError) when the session may no
        longer run under the current config; audited."""
        found = self._access_problem(session, role, mcp=mcp, creator=creator)
        if found is None:
            return
        status, reason, check = found
        self._audit_access_refused(session, actor=principal or "api", at=at, check=check,
                                   reason=reason)
        raise HarnessError(status, f"session {session['id']} cannot continue: {reason}")

    async def _list_mcp_specs(self, names: list[str]) -> list[McpToolSpec]:
        specs: list[McpToolSpec] = []
        for name in names:
            try:
                specs.extend(await self._mcp.tools(name))
            except McpServerUnavailable as exc:
                raise HarnessError(409, f"MCP server {name}: {exc.reason}") from exc
        return specs

    def _sandbox_request(self, kind: str, wanted, image) -> tuple[str, str]:
        """(where the commands of a new session were asked to run, the image
        to use if that is Docker), from the request's own two fields.
        Naming an image asks for Docker: it means nothing anywhere else."""
        wanted = wanted or "auto"
        if wanted not in HARNESS_LOCAL_SANDBOXES:
            raise HarnessError(422, f"sandbox must be one of "
                                    f"{', '.join(HARNESS_LOCAL_SANDBOXES)}")
        image = str(image or "").strip()
        if kind != "local" and (wanted != "auto" or image):
            raise HarnessError(422, "sandbox and sandbox_image are for a local workspace: "
                                    "they say where on this computer its commands run")
        if not image:
            return wanted, self.hs.sandbox_image
        if wanted == "host":
            raise HarnessError(422, "sandbox_image needs Docker: leave it out, or set "
                                    "sandbox to 'docker'")
        if not SANDBOX_IMAGE_NAME.fullmatch(image):
            raise HarnessError(422, f"{ce.display_text(image[:100])!r} is not a Docker "
                                    f"image name, such as python:3.12 or "
                                    f"ghcr.io/me/tools:1")
        return "docker", image

    async def _local_sandbox(self, wanted: str = "auto") -> str:
        """Where a new local session's commands run ("docker" or "host"), or
        HarnessError with the reason what was asked for cannot be had."""
        policy = self.hs.local_sandbox
        asks_docker = wanted != "host" and policy != "host"
        probe = await self._docker_probe() if asks_docker else None
        try:
            return choose_local_sandbox(policy, probe, wanted)
        except RootRefused as exc:
            raise HarnessError(exc.status, exc.message) from exc

    async def sandbox_options(self) -> dict:
        """What a person starting a local session can pick for where its
        commands run, and why not where they cannot. `default` is what
        "auto" gives now: null when no local session can start."""
        policy = self.hs.local_sandbox
        off = local_workspaces_off(**self._local_workspace_facts())
        probe = await self._docker_probe() if off is None and policy != "host" else None
        options = []
        for wanted in ("docker", "host"):
            problem = off or sandbox_problem(wanted, policy, probe)
            options.append({"id": wanted, "available": problem is None, "reason": problem})
        try:
            default = choose_local_sandbox(policy, probe) if off is None else None
        except RootRefused:
            default = None
        return {"default": default, "options": options, "image": self.hs.sandbox_image}

    async def _open_workspace(self, sid: str, kind: str, root_req, instance_id, *,
                              wanted: str = "auto", image: str | None = None):
        """(root, instance_id, sandbox, adapter) for a new session, or
        HarnessError with the validator's status. `wanted` and `image`: where
        a LOCAL session's commands are to run (_sandbox_request)."""
        if kind == "none":
            if root_req or instance_id:
                raise HarnessError(422, "a session with no workspace takes no "
                                        "workspace_root or instance_id")
            return None, None, "none", NullWorkspace()
        if kind == "local":
            try:
                root = self._validate_local_root(root_req)
            except RootRefused as exc:
                raise HarnessError(exc.status, exc.message) from exc
            sandbox = await self._local_sandbox(wanted)
            row = {"id": sid, "workspace_kind": "local", "workspace_root": str(root),
                   "sandbox": sandbox, "sandbox_image": image, "instance_id": None}
            adapter = self._make_adapter(row)
            if isinstance(adapter, LocalWorkspaceAdapter):
                # Pin the root's identity now, from the validated path and
                # without following any symlink (RootPin): one swapped in
                # since validation (the docker probe awaits) is refused here,
                # never taken as this session's folder (review round 23).
                try:
                    adapter.root_identity()
                except WorkspaceUnavailable as exc:
                    raise HarnessError(409, str(exc)) from exc
            return str(root), None, sandbox, adapter
        # remote_gpu
        if not instance_id:
            raise HarnessError(422, "instance_id is required for a remote_gpu workspace")
        conn = self._connection_for(instance_id)
        if conn is None or conn.ssh_connection() is None:
            raise HarnessError(
                409, f"{self.db.machine_name(instance_id)} is not connected")
        executor = SshExecutor(lambda: self._connection_for(instance_id),
                               instance_id=instance_id, session_id=sid,
                               called=self.db.machine_name(instance_id))
        try:
            real = await validate_remote_root(
                executor, root_req, allowed_roots=self._remote_allowed_roots,
                mount_check=self._mount_check(instance_id))
        except RootRefused as exc:
            if self._mock_mode and isinstance(exc.__cause__, WorkspaceUnavailable):
                raise HarnessError(409, "No agent can work on this machine: it is "
                                        "invented (mock mode), and nothing on it "
                                        "answers.") from exc
            raise HarnessError(exc.status, exc.message) from exc
        except WorkspaceError as exc:
            raise HarnessError(409, str(exc)) from exc
        row = {"id": sid, "workspace_kind": "remote_gpu", "workspace_root": real,
               "sandbox": "remote", "instance_id": instance_id}
        return real, instance_id, "remote", self._make_adapter(row)

    def _mount_check(self, instance_id: str):
        if self._orchestrator is None:
            return None

        async def check(path: str) -> None:
            await self._orchestrator.assert_mounted_path(
                instance_id, path, refusal="The harness session was not created.")
        return check

    def _default_connection(self, instance_id: str):
        if self._orchestrator is None:
            return None
        return self._orchestrator.connections.get(instance_id)

    def _make_adapter(self, session: dict, *, root_pin: RootPin | None = None):
        """The workspace adapter for a session row (built, not cached).
        `root_pin`: a LOCAL fork's parent's pin, so the fork checks the same
        folder its parent does (review round 24)."""
        if self._adapter_factory is not None:
            return self._adapter_factory(session)
        kind = session["workspace_kind"]
        root = session.get("workspace_root")
        # The repository recorded at creation; None (a row from before the
        # pin was stored, or one being created) finds it on first use.
        pin = GitPin(**session["git_pin"]) if session.get("git_pin") else None
        if kind == "local":
            shell = (DockerExecutor(self._sandbox_image_of(session), root, root_pin=root_pin)
                     if session["sandbox"] == "docker" else None)
            return LocalWorkspaceAdapter(root, executor_for_shell=shell, git_pin=pin,
                                         root_pin=root_pin)
        if kind == "remote_gpu":
            iid = session["instance_id"]
            executor = SshExecutor(lambda: self._connection_for(iid), instance_id=iid,
                                   session_id=session["id"],
                                   called=self.db.machine_name(iid))
            return RemoteGpuWorkspaceAdapter(iid, root, executor,
                                             allowed_roots=self._remote_allowed_roots,
                                             touch_activity=self._touch, git_pin=pin)
        return NullWorkspace()

    def _local_root_pin(self, session: dict) -> RootPin | None:
        """The session's root pin when it has a local workspace on the
        built-in adapter (None otherwise), pinned now if it was not yet
        (HarnessError 409 when it cannot be: the root is not reachable from
        "/" without a link right now)."""
        if self._adapter_factory is not None:
            return None                  # a test's own adapters pin as they like
        adapter = self._adapter(session)
        if not isinstance(adapter, LocalWorkspaceAdapter):
            return None
        try:
            adapter.root_identity()
        except WorkspaceUnavailable as exc:
            raise HarnessError(409, str(exc)) from exc
        return adapter.root_pin

    def _adapter(self, session: dict):
        adapter = self._adapters.get(session["id"])
        if adapter is None:
            adapter = self._adapters[session["id"]] = self._make_adapter(session)
        return adapter

    def _touch(self, instance_id: str) -> None:
        if self._dispatcher is None or not instance_id:
            return
        try:
            self._dispatcher.touch_activity(instance_id)
        except Exception:
            log.exception("touch_activity(%s) failed", instance_id)

    async def _read_pinned(self, adapter) -> tuple[list, list]:
        """(pinned, skipped) for the system prompt: harness.pinned_files read
        THROUGH the workspace jail (DESIGN 20.14). A file that is absent is
        simply not pinned; one that resolves outside the root, is binary or
        cannot be read is named with the reason."""
        pinned: list[tuple[str, str]] = []
        skipped: list[tuple[str, str]] = []
        for name in self.hs.pinned_files:
            try:
                facts = await adapter.resolve_facts(name)
            except WorkspaceError as exc:
                skipped.append((ce.display_text(name), ce.display_text(f"not read: {exc}")))
                continue
            if not facts.exists or not facts.is_file:
                continue
            try:
                text, _total, binary = await adapter.read_text(name, max_bytes=PINNED_READ_CAP)
            except (WorkspaceError, OSError) as exc:
                skipped.append((ce.display_text(name), ce.display_text(
                    f"it could not be read ({describe_exception(exc)})")))
                continue
            if binary:
                skipped.append((ce.display_text(name), "it looks binary"))
                continue
            # Frozen into the system prompt, which is stored and sent on every
            # request: it must be storable (review round 4).
            pinned.append((ce.display_text(name), ce.display_text(text)))
        return pinned, skipped

    def _sandbox_image_of(self, session: dict) -> str | None:
        """The image a session's commands run in: its own, or config.yaml's
        for one from before it was recorded. None outside Docker."""
        if session["sandbox"] != "docker":
            return None
        return session.get("sandbox_image") or self.hs.sandbox_image

    def _prompt_workspace(self, kind: str, root, sandbox: str, checkpoints_ok: bool,
                          image: str | None = None) -> dict:
        workspace: dict = {"kind": kind, "root": root, "sandbox": sandbox}
        if kind == "none":
            return workspace
        workspace["checkpoints"] = checkpoints_ok
        if sandbox == "docker":
            workspace["sandbox_image"] = image or self.hs.sandbox_image
            state = docker_sandbox_git(root)
            if state:
                workspace["sandbox_git"] = state
        return workspace

    def _project_brief(self, kind: str, mcp_servers: list[str]) -> str | None:
        """The Autopilot project brief for a new session's system prompt,
        or None when there is none or this session may not take it.

        PUT /project-brief is an operator route, and the system prompt is
        the most authoritative text the model reads. So a session an
        operator may not create, read or message (_admin_only_session)
        takes the brief only when an admin wrote it: an operator's brief
        there would be an operator instructing a session that owner
        decision 2 and DESIGN 20.6 keep them out of (review round 25). A
        brief whose writer was not recorded is treated the same way.
        Every other session takes the brief whoever wrote it, as before."""
        try:
            brief = self.db.get_project_brief()
        except Exception:
            log.exception("reading the project brief failed")
            return None
        content = brief.get("content")
        if not content:
            return None
        if self._admin_only_session(kind, mcp_servers) \
                and brief.get("updated_by_role") != "admin":
            log.info("the project brief was left out of a new %s session: it was not "
                     "written by an admin", kind)
            return None
        return content

    def _admin_only_session(self, kind: str, mcp_servers: list[str]) -> bool:
        """Whether only an admin may create a session of this kind holding
        these MCP servers: a local session (owner decision 2), or one with
        a server whose config does not set "operators": true (DESIGN 20.6).
        A server that cannot be looked up counts as closed to operators."""
        if kind == "local":
            return True
        if not mcp_servers:
            return False
        config = self._mcp.config() if self._mcp is not None else None
        if config is None or config.config_error:
            return True
        for name in mcp_servers:
            cfg = config.get(name)
            if cfg is None or not cfg.operators:
                return True
        return False

    # ==================================================================================
    # model info (DESIGN 11.6)
    # ==================================================================================

    async def resolve_model_info(self, model_ref: str, *, principal: str | None = None,
                                 context_window: int | None = None,
                                 tool_mode: str = "auto") -> dict:
        """{context_window, context_window_source, tool_mode,
        tool_mode_reason, attempt_kind} for a model ref. A RouteError (the
        gateway cannot route it) is a 409 with the gateway's own words."""
        try:
            plan = await self.gateway.plan(model_ref, principal=principal)
        except RouteError as exc:
            raise HarnessError(
                409, f"model {model_ref!r} is not available: {exc.message}") from exc
        if not plan.attempts:
            raise HarnessError(409, f"model {model_ref!r} is not available: no route")
        attempt = plan.attempts[0]
        reported: int | None = None
        tool_calling: bool | None = None
        if self._model_info is not None:
            got = self._model_info(plan)
            if inspect.isawaitable(got):
                got = await got
            got = got or {}
            reported = _int_or_none(got.get("context_window"))
            value = got.get("tool_calling")
            tool_calling = value if isinstance(value, bool) else None
        else:
            if attempt.kind in REPLAY_REASONING_KINDS:
                reported = await self._server_window(attempt)
            tool_calling = await self._probe_verdict(attempt)

        requested = _int_or_none(context_window)
        if requested is not None and reported is not None:
            # Both known: the smaller one, so a user cap is honoured and the
            # model's real limit is never exceeded.
            window, source = ((requested, "request") if requested < reported
                              else (reported, "server"))
        elif reported is not None:
            window, source = reported, "server"
        elif requested is not None:
            window, source = requested, "request"
        else:
            # A frontier API does not say it here. Its models take far more
            # than the default, which is meant for a small one on a GPU.
            window = working_window(attempt.client, attempt.upstream_model or "")
            source = "assumed" if window else "config_default"

        if tool_mode in ("native", "fallback"):
            mode, reason = tool_mode, "requested"
        elif tool_calling is True:
            mode, reason = "native", "agent probe verified tool calling"
        elif tool_calling is False:
            mode, reason = "fallback", "agent probe: no tool calls"
        elif await self._hides_tools(attempt):
            mode, reason = "fallback", "the model's chat template does not show it any tools"
        else:
            mode, reason = "native", "assumed: OpenAI-compatible engine"
        return {"context_window": window, "context_window_source": source,
                "tool_mode": mode, "tool_mode_reason": reason,
                "attempt_kind": attempt.kind}

    @staticmethod
    async def _server_window(attempt) -> int | None:
        """The context length the model server itself reports, or None."""
        try:
            info = await _within(attempt.client.model_info(attempt.port),
                                 MODEL_INFO_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        data = info.get("data") if isinstance(info, dict) else None
        if not isinstance(data, list):
            return None
        for entry in data:
            if not isinstance(entry, dict) or entry.get("id") != attempt.upstream_model:
                continue
            return window_of(entry)
        return None

    @staticmethod
    async def _hides_tools(attempt) -> bool:
        """Whether the server takes the tools of a request and its model never
        sees them, as with Gemma 3 and Phi-4: then a prompt is as long with a
        tool as without one. False when nobody can count: a server that refuses
        tools says so at the first request (_switch_to_fallback)."""
        client = attempt.client
        if attempt.kind not in REPLAY_REASONING_KINDS:
            return False                # an API elsewhere, paid for each question

        async def tokens(more: dict) -> int | None:
            ask = {"model": attempt.upstream_model, **_A_QUESTION, **more}
            if hasattr(client, "count_short_prompt"):
                return await client.count_short_prompt(attempt.port, ask)
            return (await client.tokenize(attempt.port, ask)).get("count")

        try:
            without, with_one = await _within(
                asyncio.gather(tokens({}), tokens(_A_TOOL)), MODEL_INFO_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception:
            return False
        return without is not None and without == with_one

    async def _probe_verdict(self, attempt) -> bool | None:
        """The dispatcher's finished agent probe for an instance endpoint:
        True / False, or None when there is no finished probe."""
        if (attempt.kind != "instance" or self._dispatcher is None
                or not attempt.task_id or not attempt.instance_id):
            return None
        try:
            view = await self._dispatcher.model_ready(
                attempt.instance_id, attempt.task_id, attempt.port, agent_probe=False)
        except asyncio.CancelledError:
            raise
        except Exception:
            return None
        if not isinstance(view, dict) or view.get("agent_probe") != "done":
            return None
        verdict = view.get("tool_calling_verified")
        return verdict if isinstance(verdict, bool) else None

    # ==================================================================================
    # send_message / interrupt / resume
    # ==================================================================================

    async def send_message(self, session_id: str, content: str, *,
                           principal: str | None, role: str) -> dict:
        """Queue a user message. While a run is alive it is a steer,
        consumed at the next safe boundary; otherwise it starts a run.

        While an interrupt is still stopping the run (interrupt() answered
        "running": the run waits for a rollback to end), the message is not
        a steer, because that run will never reach a safe boundary. It
        waits, `deferred`, and starts a new run once the interrupted one
        has stopped (review round 3, cont1). A session being cancelled
        refuses it.

        No await in here: the status read, the inbox write and the run
        start happen in one step of the event loop, so they cannot
        interleave with a run's final inbox check."""
        session = self._control_session(session_id, principal, role)
        if not content or not str(content).strip():
            raise HarnessError(422, "content must not be empty")
        if ce.has_lone_surrogate(str(content)):
            raise HarnessError(422, LONE_SURROGATE_REFUSAL)
        if session["status"] == "cancelled":
            raise HarnessError(409, f"session {session_id} is cancelled")
        if self._stopping:
            raise HarnessError(503, "the backend is shutting down")
        stopping_run = session_id in self._tasks and session_id in self._interrupts
        if stopping_run and self._interrupts[session_id] == "cancel":
            raise HarnessError(409, f"session {session_id} is being cancelled")
        self._require_access(session, principal=principal, role=role, at="send_message")
        inbox_id = self.db.add_harness_inbox(session_id, str(content), kind="user",
                                             created_by=principal)
        if stopping_run:
            self._after_interrupt[session_id] = role
            self.events.publish(session_id, "steer_queued",
                                {"inbox_id": inbox_id, "deferred": True,
                                 "after_interrupt": True})
            return {"queued": True, "started": False, "deferred": True,
                    "after_interrupt": True, "inbox_id": inbox_id}
        if session_id in self._tasks:
            self.events.publish(session_id, "steer_queued", {"inbox_id": inbox_id})
            return {"queued": True, "started": False, "deferred": False,
                    "inbox_id": inbox_id}
        # False while the workspace is being rolled back: the message waits
        # in the inbox and the run starts when the rollback ends. `deferred`
        # tells that apart from a steer into a running session (conf1), and
        # the row's status_reason says it too.
        started = self._start_run(session_id, role=role)
        deferred = not started and session_id in self._deferred_starts
        if not started:
            self.events.publish(session_id, "steer_queued",
                                {"inbox_id": inbox_id, "deferred": deferred})
        return {"queued": True, "started": started, "deferred": deferred,
                "inbox_id": inbox_id}

    async def interrupt(self, session_id: str, *, principal: str | None, role: str,
                        cancel: bool = False, _cascade: bool = True) -> dict:
        """Stop a running session: the reply so far is kept, a running
        command is killed, a pending approval expires, unfinished tool
        calls get honest results. Ends paused/interrupted_by_user, or
        cancelled when `cancel`. When `cancel` and `_cascade` are true, also
        cancels any spawned swarm subagents (Phase 120)."""
        session = self._control_session(session_id, principal, role)
        if session_id in self._deferred_starts and session_id not in self._tasks:
            # A run waiting for a rollback to end (conf1): drop it before it
            # starts. Its message stays in the inbox, so a resume runs it.
            self._deferred_starts.pop(session_id, None)
            status = "cancelled" if cancel else "paused"
            self._settle_deferred(session_id, status, USER_INTERRUPT_CAUSE)
            if cancel and _cascade and self.swarm is not None:
                await self.swarm.cascade_cancel_children(
                    session_id, principal=principal, role_level=role
                )
            after = self._session_or_404(session_id)
            self.db.record_audit(principal or "api", "harness_session_interrupt", json.dumps(
                {"session": session_id, "cancel": bool(cancel), "status": after["status"],
                 "deferred": True}, sort_keys=True))
            return {"session_id": session_id, "status": after["status"],
                    "reason": after["status_reason"]}
        if session["status"] not in BUSY_STATUSES:
            if cancel and _cascade and self.swarm is not None:
                children = self.db.list_harness_subagents(parent_session_id=session_id)
                if children:
                    await self.swarm.cascade_cancel_children(
                        session_id, principal=principal, role_level=role
                    )
                    self.db.set_harness_status(session_id, "cancelled", USER_INTERRUPT_CAUSE)
                    self.events.publish(session_id, "session_status",
                                        {"status": "cancelled", "reason": USER_INTERRUPT_CAUSE})
                    after = self._session_or_404(session_id)
                    return {"session_id": session_id, "status": after["status"],
                            "reason": after["status_reason"]}
            raise HarnessError(409, f"session {session_id} is {session['status']}, "
                                    f"not running")
        task = self._tasks.get(session_id)
        if task is None:
            # The row says running but this process has no run for it (a
            # stale row): settle it directly, with the same honesty.
            self._settle_without_run(session_id, cancel=cancel)
        else:
            # One-way: a plain interrupt that arrives while a `cancel: true`
            # is still stopping the run must not turn it into a resumable
            # pause (review round 26; stop() has kept this rule since
            # round 3).
            if cancel or self._interrupts.get(session_id) != "cancel":
                self._interrupts[session_id] = "cancel" if cancel else "user"
            task.cancel()
            await self._wait_cancelled({session_id: task}, INTERRUPT_WAIT_SECONDS)
        if cancel and _cascade and self.swarm is not None:
            await self.swarm.cascade_cancel_children(
                session_id, principal=principal, role_level=role
            )
        after = self._session_or_404(session_id)
        self.db.record_audit(principal or "api", "harness_session_interrupt", json.dumps(
            {"session": session_id, "cancel": bool(cancel), "status": after["status"]},
            sort_keys=True))
        return {"session_id": session_id, "status": after["status"],
                "reason": after["status_reason"]}

    async def _wait_cancelled(self, tasks: dict[str, asyncio.Task],
                              seconds: float) -> None:
        """Wait up to `seconds` for run tasks the caller has just cancelled
        (session id -> task), cancelling again any that goes on.

        One cancel is not always enough. Python 3.11's asyncio.wait_for
        returns the result and DROPS a cancel that lands just as the call
        it wraps finishes (fixed in 3.12), and the code a run calls waits
        that way in several places (a command's start and its output, an
        SSH command). The run then carried on with its stop accepted and
        audited (review round 25). Dispatcher.stop() cancels again for the
        same reason.

        Never while the run is finishing something on purpose
        (_finishing_after_cancel): there the first cancel did arrive, and a
        second one would only end the run's wait for the outcome. A run is
        cancelled again only when two looks in a row, RECANCEL_SECONDS
        apart, found nothing being finished: the moment one stop ends and
        the run has not yet taken its next step looks the same as nothing
        to finish, and one look could land in it."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        quiet: set[str] = set()      # nothing being finished at the last look
        while True:
            left = {sid: task for sid, task in tasks.items() if not task.done()}
            remaining = deadline - loop.time()
            if not left or remaining <= 0:
                return
            await asyncio.wait(list(left.values()),
                               timeout=min(RECANCEL_SECONDS, remaining))
            for sid, task in left.items():
                if task.done():
                    continue
                if self._finishing_after_cancel(sid):
                    quiet.discard(sid)
                elif sid in quiet:
                    task.cancel()
                else:
                    quiet.add(sid)

    def _finishing_after_cancel(self, sid: str) -> bool:
        """Whether a cancelled run may be waiting, on purpose, for something
        it must not leave half done. Both are tasks of their own that the
        run awaits through asyncio.shield, and a second cancel ends only
        the run's wait, so the result would say less than it could:
        - a git_rollback or a merge of this session (_run_held_tool): the
          call would get "left to finish" in place of its real result;
        - a command's stop (workspace._stop_task: SIGTERM, the grace period,
          SIGKILL; `docker kill`; the remote kill): the result would say the
          stop is unknown. The executors keep those in one set for all
          sessions, so a stop of ANY session holds the second cancel back.
          That errs on the side of waiting, and every stop is bounded.
        A manifold_ops call left to finish is not here: the run does not
        wait for it (the op is its own shielded task), so cancelling the
        run again cannot touch it."""
        if any(claim.holder == sid and claim.task is not None and not claim.task.done()
               for claim in self._rollback_claims.values()):
            return True
        loop = asyncio.get_running_loop()
        return any(not stop.done() and stop.get_loop() is loop
                   for stop in workspace_module._BACKGROUND_STOPS)

    def _stop_if_asked(self, sid: str) -> None:
        """Called by the run before it starts anything: a step of its loop,
        a model request, a tool call, an approval card, and before it
        writes `completed`.

        interrupt() and stop() set the session's mark and cancel the run's
        task in the same step. The cancel normally arrives as a
        CancelledError at whatever the run is waiting on, and none of this
        code is reached. When it was lost on the way (see _wait_cancelled),
        the run comes through here still running: the mark says it was
        asked to stop, so it raises the CancelledError itself and nothing
        new is started. The mark ends with the run (_run), so it never
        speaks for an earlier one."""
        if sid in self._interrupts:
            raise asyncio.CancelledError()

    def _settle_without_run(self, session_id: str, *, cancel: bool) -> None:
        status = "cancelled" if cancel else "paused"
        if not self.db.set_harness_status(session_id, status, USER_INTERRUPT_CAUSE,
                                          only_if=BUSY_STATUSES):
            return
        self._expire_cards(session_id, USER_INTERRUPT_CAUSE)
        try:
            self.store.repair_dangling_tool_calls(session_id, USER_INTERRUPT_CAUSE,
                                                  publish=self.events.publish)
        except Exception:
            log.exception("repairing session %s failed", session_id)
        self.events.publish(session_id, "session_status",
                            {"status": status, "reason": USER_INTERRUPT_CAUSE})

    def _expire_cards(self, session_id: str, reason: str) -> None:
        """Expire the session's pending approval cards and audit each one
        this call expired (review round 1, conf20: these cards used to end
        with no audit row). The store does the work, so restart recovery
        and the runtime write the same row. A failure here must not keep a
        stale row from settling, so it is logged, not raised."""
        session = self.db.get_harness_session(session_id)
        try:
            self.store.expire_session_approvals(
                session_id, reason, by=session.get("created_by") if session else None,
                publish=self.events.publish)
        except Exception:
            log.exception("expiring the approval cards of %s failed", session_id)

    async def resume(self, session_id: str, *, principal: str | None, role: str,
                     token_budget: int | None = None,
                     spend_limit_usd: float | None = None) -> dict:
        """Start a new run of a paused or failed session (or one with a
        pending message). May raise the token budget and spend limit. An
        interrupted reply gets a note asking the model to continue."""
        session = self._control_session(session_id, principal, role)
        if self._stopping:
            raise HarnessError(503, "the backend is shutting down")
        _refuse_unstorable_limits(token_budget, spend_limit_usd)
        status = session["status"]
        if status in BUSY_STATUSES or session_id in self._tasks:
            raise HarnessError(409, f"session {session_id} is already running")
        if status == "cancelled":
            raise HarnessError(409, f"session {session_id} is cancelled")
        self._require_access(session, principal=principal, role=role, at="resume")
        held = self._rollback_holder(session)
        if held is not None:
            raise HarnessError(409, f"a rollback of this workspace is in progress (session "
                                    f"{held}); resume when it has finished")
        turns = ce.active_turns(self.db.list_harness_turns(session_id))
        newest = turns[-1] if turns else None
        interrupted = (newest is not None and newest["role"] == "assistant"
                       and bool(newest["meta"].get("interrupted")))
        answerable = (self.db.pending_harness_inbox(session_id) > 0 or interrupted
                      or (newest is not None and (newest["role"] != "assistant"
                                                  or bool(newest.get("tool_calls")))))
        if not answerable:
            raise HarnessError(409, "nothing to resume; send a message")
        updates: dict = {}
        if token_budget is not None:
            updates["token_budget"] = token_budget
        if spend_limit_usd is not None:
            updates["spend_limit_usd"] = spend_limit_usd
        if updates:
            self.db.update_harness_session(session_id, **updates)
        if interrupted:
            self.db.add_harness_turn(session_id, "user",
                                     content=prompts.INTERRUPTED_CONTINUE_NOTE,
                                     meta={"synthetic": "resume_note"})
        if not self._start_run(session_id, role=role):
            raise HarnessError(409, f"session {session_id} could not be started")
        self.db.record_audit(principal or "api", "harness_session_resume", json.dumps(
            {"session": session_id, "from_status": status, **updates}, sort_keys=True))
        return {"session_id": session_id, "status": "running", "from_status": status}

    def set_limits(self, session_id: str, limits: dict, *, principal: str | None,
                   role: str) -> dict:
        """`limits` holds token_budget, spend_limit_usd or both; None takes one
        away. The limits of the sessions above a helper go on counting."""
        self._control_session(session_id, principal, role)
        if not limits:
            raise HarnessError(422, "send token_budget, spend_limit_usd or both")
        _refuse_unstorable_limits(limits.get("token_budget"), limits.get("spend_limit_usd"))
        self.db.update_harness_session(session_id, **limits)
        self.db.record_audit(principal or "api", "harness_session_limits", json.dumps(
            {"session": session_id, **limits}, sort_keys=True))
        now = self.db.get_harness_session(session_id)
        return {"session_id": session_id, "token_budget": now["token_budget"],
                "spend_limit_usd": now["spend_limit_usd"]}

    async def set_model(self, session_id: str, model: str, *, principal: str | None,
                        role: str, context_window: int | None = None,
                        tool_mode: str = "auto") -> dict:
        """The session goes on with another model (Phase 584), while nothing
        runs in it. Its conversation, tools, folder and limits stay; what
        belongs to a model is asked anew: how much it reads, and whether it
        calls tools itself or writes them as text."""
        session = self._control_session(session_id, principal, role)
        model = (model or "").strip()
        _refuse_lone_surrogates(model=model)
        if not model:
            raise HarnessError(422, "model must not be empty")
        if tool_mode not in TOOL_MODES:
            raise HarnessError(422, f"tool_mode must be one of {', '.join(TOOL_MODES)}")
        self._refuse_another_model(session)
        self._require_access(session, principal=principal, role=role, at="set_model")
        before = session["model_ref"]
        if model == before:
            return self._model_answer(session, before)
        # In the creator's name, as every request of the session.
        info = await self.resolve_model_info(
            model, principal=session.get("created_by"),
            context_window=context_window, tool_mode=tool_mode)
        # No await from here on: a run that began meanwhile has the old one.
        session = self._control_session(session_id, principal, role)
        self._refuse_another_model(session)
        tools = json.loads(session["tools_json"] or "[]")
        prompt, mode, reason = (session["system_prompt"], info["tool_mode"],
                                info["tool_mode_reason"])
        if (session["tool_mode"], mode) == ("native", "fallback"):
            prompt = prompts.with_tool_protocol(prompt, tools)
        elif (session["tool_mode"], mode) == ("fallback", "native"):
            shorter = prompts.without_tool_protocol(prompt, tools)
            if shorter is None:
                mode, reason = "fallback", ("kept: the instructions of this session were "
                                            "written by an older version of Manifold")
            else:
                prompt = shorter
        turns = self.db.list_harness_turns(session_id)
        self.db.update_harness_session(
            session_id, model_ref=model,
            model_since_step=turns[-1]["step_index"] if turns else None,
            system_prompt=prompt, tool_mode=mode, tool_mode_reason=reason,
            system_prompt_hash=system_prompt_hash(prompt, session["tools_json"]),
            context_window=info["context_window"],
            context_window_source=info["context_window_source"],
            # What the old model's server counted says nothing about this one.
            last_prompt_tokens=None, last_call_epoch=None,
            prefix_epoch=session["prefix_epoch"] + 1)
        self._replay_reasoning[session_id] = info["attempt_kind"] in REPLAY_REASONING_KINDS
        policy = self.db.get_harness_tier_policy(session_id)
        if policy is not None and policy["deep_model"] == model:
            # Its deeper model is its own now, so there is nothing to switch to.
            self.db.delete_harness_tier_policy(session_id)
        elif policy is not None:
            self.db.update_harness_tier_policy(session_id, fast_model=model)
        self.events.publish(session_id, "model_changed",
                            {"from": before, "to": model, "tool_mode": mode})
        detail: dict = {"session": session_id, "tool_mode": mode}
        if session["workspace_kind"] != "local":
            detail.update({"from": before, "to": model})
        self.db.record_audit(principal or "api", "harness_session_model",
                             json.dumps(detail, sort_keys=True))
        return self._model_answer(self._session_or_404(session_id), before)

    def _refuse_another_model(self, session: dict) -> None:
        sid = session["id"]
        if self._stopping:
            raise HarnessError(503, "the backend is shutting down")
        if session["status"] in BUSY_STATUSES or sid in self._tasks:
            raise HarnessError(409, f"session {sid} is running: interrupt it first, or wait "
                                    f"until it has answered")
        if session["status"] == "cancelled":
            raise HarnessError(409, f"session {sid} is cancelled")
        if self.db.get_harness_subagent(sid) is not None:
            raise HarnessError(409, f"session {sid} is a helper: the session that started it "
                                    f"chose its model")

    def _model_answer(self, session: dict, before: str) -> dict:
        return {"session_id": session["id"], "model_ref": session["model_ref"],
                "previous_model_ref": before, "tool_mode": session["tool_mode"],
                "context_window": session["context_window"],
                "context_window_source": session["context_window_source"],
                "deep_model": (self.db.get_harness_tier_policy(session["id"])
                               or {}).get("deep_model")}

    # ==================================================================================
    # fork / rollback (DESIGN 11.2 + 20.12)
    # ==================================================================================

    async def fork(self, session_id: str, from_step: int, *, principal: str | None,
                   role: str, title: str | None = None, rollback: bool = False) -> dict:
        """Copy the history through the nearest coherent step into a new
        idle session sharing the frozen prefix. With rollback=True, also
        put the shared workspace back to how it was after that step.

        The fork is a NEW session holding the same workspace and MCP
        servers, so the creation rules apply again, with the forker's role
        and the current config. Its gated classes are the parent's plus the
        current config's. Its sandbox is the parent's (under
        `local_sandbox: docker` a host parent is refused by _require_access).
        Once the fork row exists it is always
        returned and audited, even when its rollback fails (review round 1,
        conf17): the rollback's outcome is in result["rollback"]."""
        session = self._control_session(session_id, principal, role)
        if from_step < 0:
            raise HarnessError(422, "from_step must be 0 or more")
        # Refused before the fork row exists; sqlite's UnicodeEncodeError
        # used to come back as a 409 quoting the codec (review round 4).
        _refuse_lone_surrogates(title=title)
        # creator=False: the fork is the caller's session, created_by the
        # caller, so it never acts under a revoked creator's name.
        self._require_access(session, principal=principal, role=role, at="fork",
                             creator=False)
        # The fork holds the same workspace, so it checks the same folder:
        # its parent's root pin, taken now if the parent has none yet. A fork
        # left to pin on first use pinned whatever folder was at the path
        # then, and acted on a replacement its parent refused (review round
        # 24, contested[3]).
        parent_pin = self._local_root_pin(session)
        target = None
        if rollback:
            effective = coherent_fork_step(self.db.list_harness_turns(session_id), from_step)
            if effective is None:
                raise HarnessError(409, f"session {session_id} has no complete step at "
                                        f"or before step {from_step}")
            # Refused while anything uses the workspace, even when there is
            # no checkpoint to restore: a running session may still add one.
            refused = self._rollback_refusal(session, include_self=True)
            if refused:
                raise HarnessError(409, f"rollback refused: {refused}")
            target = self._checkpoint_after(session_id, effective)
            if target is None:
                # Refused BEFORE the fork exists: with no checkpoint to work
                # from, "rolled back" could not be checked (conf14).
                problem = await self._untracked_changes_problem(session)
                if problem is not None:
                    raise HarnessError(409, (
                        f"rollback refused: {problem}, so the workspace cannot be put "
                        f"back to step {effective}; files this session changed after "
                        f"that step would stay changed. Fork without rollback instead."))
        # Checked again and claimed with no await since the check above, and
        # held to the end of the rollback, so no run can start on this
        # workspace in between (DESIGN 20.12, conf22).
        claim = self._claim_rollback(session, include_self=True) if target is not None else None
        # The fork is a new session, so it gates every class the current
        # config gates, and it keeps every class its parent gated: never
        # fewer than either (review round 16, contested2). Copying the
        # parent's set alone let a fork made after the admin re-gated
        # gpu_spend launch with no card. The parent keeps its own set.
        gated = ordered_classes(effective_gated(self.hs.gated_classes)
                                | set(session["gated_classes"]))
        try:
            try:
                new, effective = self.store.fork(session_id, from_step,
                                                 created_by=principal, title=title,
                                                 gated_classes=gated)
            except SessionNotFound as exc:
                raise HarnessError(404, str(exc)) from exc
            except ValueError as exc:
                raise HarnessError(409, str(exc)) from exc
            if parent_pin is not None:
                self._adapters[new["id"]] = self._make_adapter(new, root_pin=parent_pin)
            result: dict = {"session": None, "effective_step": effective}
            outcome: dict | None = None
            try:
                if rollback and target is None:
                    outcome = {"performed": False,
                               "reason": self._no_later_checkpoint_reason(effective)}
                elif rollback:
                    try:
                        outcome = await self._rollback_workspace(
                            new, target, principal=principal, include_self=True,
                            claim=claim)
                    except HarnessError as exc:
                        # Before its safety checkpoint, so no file changed. The
                        # fork exists; say so instead of a 409 that hides it.
                        outcome = {"performed": False, "error": exc.message}
            finally:
                # The fork exists, so it is audited even when this request is
                # cancelled mid-rollback (the rollback then finishes on its
                # own and writes its own harness_rollback row: performed is
                # unknown here, so None).
                detail = {"session": session_id, "fork": new["id"], "from_step": from_step,
                          "effective_step": effective, "rollback": bool(rollback)}
                if rollback:
                    detail["rollback_performed"] = (outcome["performed"]
                                                    if outcome is not None else None)
                self.db.record_audit(principal or "api", "harness_session_fork",
                                     json.dumps(detail, sort_keys=True))
            if outcome is not None:
                result["rollback"] = outcome
            result["session"] = self._view(self._session_or_404(new["id"]))
            return result
        finally:
            if claim is not None:
                self._release_rollback(claim)

    def _checkpoint_after(self, session_id: str, step: int) -> dict | None:
        """The checkpoint that holds the workspace as it was AFTER `step`:
        the first one taken after it (a checkpoint at step s is made before
        step s changes anything). None when no checkpoint was taken after
        it, which does NOT prove that nothing changed: checkpoints may have
        been unavailable, and some changes never take one (conf14)."""
        later = [row for row in self.db.list_harness_checkpoints(session_id)
                 if row["step_index"] > step and row["kind"] == "auto"]
        return later[0] if later else None

    async def _untracked_changes_problem(self, session: dict) -> str | None:
        """Why the absence of a later checkpoint says nothing about whether
        the session changed files: no workspace, or checkpoints unavailable
        now or at any time in this session (or the sessions it was forked
        from). None when checkpoints were available throughout."""
        if session["workspace_kind"] == "none":
            return "this session has no workspace"
        for sid in self._session_chain(session):
            events = self.db.harness_events_by_kind(sid, ("checkpoint_unavailable",))
            if events:
                reason = (events[-1].get("data") or {}).get("reason") or "unknown reason"
                return f"checkpoints are unavailable for this session's workspace ({reason})"
        try:
            ok, reason = await checkpoint_support(self._adapter(session))
        except WorkspaceError as exc:
            return f"checkpoints are unavailable for this session's workspace ({exc})"
        if not ok:
            return f"checkpoints are unavailable for this session's workspace ({reason})"
        return None

    @staticmethod
    def _no_later_checkpoint_reason(step: int) -> str:
        """Why fork(rollback=True) did nothing. It names only what really
        bypasses checkpoints: this session's own file edits, git_rollback
        and its shell commands from build/test risk up ARE checkpointed
        (shell.py sets mutating for them), so after step N none of them ran
        (review round 2, conf18)."""
        return (f"no checkpoint was taken after step {step}, so there was nothing to roll "
                f"back to. A checkpoint is taken before each of this session's own "
                f"file-changing tool calls (file edits, git_rollback, and shell commands "
                f"that build, test or change files), and none ran after step {step}. "
                f"Changes made in other ways are not tracked and were not undone: MCP "
                f"tools, other sessions, and edits to the folder by people or other "
                f"programs. Files git ignores, files too large to checkpoint and files "
                f"this user may not read are never saved or restored.")

    async def rollback(self, session_id: str, checkpoint_id: str | None = None, *,
                       principal: str | None, role: str) -> dict:
        """Restore the workspace to a checkpoint (the current state is saved
        first) and tell every session sharing the workspace. Without a
        checkpoint_id it goes one step back, and each time one step further
        (checkpoints.one_step_back)."""
        session = self._control_session(session_id, principal, role)
        _refuse_lone_surrogates(checkpoint_id=checkpoint_id)   # sqlite cannot look it up
        # A rollback writes files in the workspace: its root must still be
        # allowed by the current config (conf6). MCP servers play no part.
        # creator=False: the rollback is the caller's own act (audited
        # under the caller), not one taken in the creator's name.
        self._require_access(session, principal=principal, role=role, at="rollback",
                             mcp=False, creator=False)
        if session["status"] in BUSY_STATUSES or session_id in self._tasks:
            raise HarnessError(409, f"session {session_id} is running; interrupt it first")
        claim = self._claim_rollback(session, include_self=False)
        try:
            if checkpoint_id is None:
                row = one_step_back(self.db.list_harness_checkpoints(session_id))
                if row is None:
                    raise HarnessError(409, "There is nothing left to undo in this session: "
                                            "no earlier checkpoint.")
            else:
                row = self.db.get_harness_checkpoint(checkpoint_id)
            if row is None or row["session_id"] != session_id:
                raise HarnessError(404, f"checkpoint {checkpoint_id} not found in session "
                                        f"{session_id}")
            return await self._rollback_workspace(session, row, principal=principal,
                                                  include_self=True, claim=claim)
        finally:
            self._release_rollback(claim)

    # -- the workspace claim (DESIGN 20.12, review round 1 conf22) ----------------------

    def _claim_on(self, session: dict) -> _RollbackClaim | None:
        """The rollback or merge that holds this session's workspace now."""
        if session["workspace_kind"] == "none":
            return None
        key = self._workspace_key(session)
        for claim in self._rollback_claims.values():
            if workspaces_overlap(key, claim.key):
                return claim
        return None

    def _rollback_holder(self, session: dict) -> str | None:
        """The session whose rollback or merge holds this workspace, or None."""
        claim = self._claim_on(session)
        return claim.holder if claim is not None else None

    def _rollback_refusal(self, session: dict, *, include_self: bool) -> str | None:
        """Why the workspace may not be rolled back now, else None: another
        rollback or a merge holds it, or a session sharing it is running or
        waiting for approval (DESIGN 20.12)."""
        held = self._claim_on(session)
        if held is not None:
            return held.in_progress()
        return self._busy_sharer(session, include_self=include_self)

    def _claim_rollback(self, session: dict, *, include_self: bool) -> _RollbackClaim:
        """Check that nobody uses the workspace and claim it, in ONE step of
        the event loop (no await in here). While the claim is held no run
        starts on the workspace (_start_run defers it) and no second
        rollback begins. Pass the claim to _release_rollback."""
        refused = self._rollback_refusal(session, include_self=include_self)
        if refused:
            raise HarnessError(409, f"rollback refused: {refused}")
        claim = _RollbackClaim(key=self._workspace_key(session), holder=session["id"])
        self._rollback_claims[claim.key] = claim
        return claim

    def claim_merge(self, session: dict) -> _RollbackClaim:
        """Claim the workspace for a merge of a helper's work (swarm.py), in
        one step like _claim_rollback. A session running there does not
        stop a merge, as it does not stop a person from saving a file: the
        merge writes only files nobody has changed since it looked
        (worktree.integrate_worktree). Another rollback or merge does."""
        held = self._claim_on(session)
        if held is not None:
            raise HarnessError(409, f"merge refused: {held.in_progress()}; try again when "
                                    f"it has ended")
        claim = _RollbackClaim(key=self._workspace_key(session), holder=session["id"],
                               action="merge")
        self._rollback_claims[claim.key] = claim
        return claim

    def _release_rollback(self, claim: _RollbackClaim) -> None:
        """Free the workspace and start the runs that waited for it.

        Safe to call more than once. Does nothing while the rollback task is
        still running: its waiter may have been interrupted, but the
        rollback goes on writing files, and the task's own done-callback
        releases the claim when it ends (conf15)."""
        if claim.task is not None and not claim.task.done():
            return
        if self._rollback_claims.get(claim.key) is not claim:
            return
        del self._rollback_claims[claim.key]
        for sid, role in list(self._deferred_starts.items()):
            other = self.db.get_harness_session(sid)
            if other is None:
                self._deferred_starts.pop(sid, None)
                continue
            if not workspaces_overlap(self._workspace_key(other), claim.key):
                continue
            if self._rollback_holder(other) is not None:
                # Another rollback that overlaps this session's workspace
                # still holds it (a parent folder can hold two repositories):
                # that rollback's release starts the run (review round 10).
                continue
            self._deferred_starts.pop(sid, None)
            if self.db.pending_harness_inbox(sid) > 0 and self._start_run(sid, role=role):
                continue
            if self._stopping:
                # The backend is shutting down: the run will not start now.
                # Paused by the restart, its message kept, so a resume runs
                # it; never "idle, nothing asked" (conf1).
                self._settle_deferred(sid, "paused", RESTART_CAUSE)
            else:
                self._settle_deferred(sid, None, None)

    def _settle_deferred(self, sid: str, status: str | None, reason: str | None) -> None:
        """A deferred run that will not start after all: replace the
        waiting_for_rollback reason with `status`/`reason` (None: keep the
        status, clear the reason). Only a row that still shows the wait is
        touched; anything that moved it meanwhile wins."""
        row = self.db.get_harness_session(sid)
        if row is None or row["status_reason"] != WAITING_FOR_ROLLBACK_REASON \
                or row["status"] not in REST_STATUSES:
            return
        new_status = status or row["status"]
        if self.db.set_harness_status(sid, new_status, reason, only_if=(row["status"],)):
            self.events.publish(sid, "session_status", {"status": new_status,
                                                        "reason": reason})
            if status is not None:
                self._ring(sid, status, reason)

    def _mark_deferred(self, session: dict) -> None:
        """Show on the row that a run is waiting for a rollback (conf1).
        The status stays what it is (the status set is fixed); the reason
        says a run is coming, and a session_status event tells followers."""
        sid, status = session["id"], session["status"]
        if status not in REST_STATUSES or session.get("status_reason") == \
                WAITING_FOR_ROLLBACK_REASON:
            return
        if self.db.set_harness_status(sid, status, WAITING_FOR_ROLLBACK_REASON,
                                      only_if=(status,)):
            self.events.publish(sid, "session_status",
                                {"status": status, "reason": WAITING_FOR_ROLLBACK_REASON})

    def _spawn_rollback(self, claim: _RollbackClaim, work) -> asyncio.Future:
        """Run a rollback as a task of its own, the way an executor runs a
        stop (workspace._stop_task): awaited through asyncio.shield, an
        interrupt or a cancelled request ends only the WAIT, never the
        rollback. Cutting it in half used to leave files partly restored
        with the safety checkpoint unrecorded and the sharers untold
        (review round 2, conf15). The task is kept in _rollback_tasks
        (stop() waits for it, and the loop keeps only weak references to
        tasks) and its done-callback releases the workspace claim."""
        task = asyncio.ensure_future(work)
        claim.task = task
        self._rollback_tasks.add(task)

        def finished(done: asyncio.Future) -> None:
            self._rollback_tasks.discard(done)
            if not done.cancelled():
                done.exception()        # retrieved: its waiter may be gone
            for hook in claim.on_end:
                try:
                    hook(done)
                except Exception:
                    log.exception("a rollback's end hook failed")
            self._release_rollback(claim)

        task.add_done_callback(finished)
        return task

    @staticmethod
    async def _await_rollback(task: asyncio.Future):
        """The rollback task's result. If the waiter is cancelled, it waits
        on for the rollback to end and only then lets the cancel go on (a
        second cancel ends only that wait)."""
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError:
                    pass       # cancelled again: the rollback finishes alone
            raise

    async def _rollback_workspace(self, session: dict, row: dict, *,
                                  principal: str | None, include_self: bool,
                                  claim: _RollbackClaim) -> dict:
        """Roll the workspace back (the caller holds `claim`), record the
        safety checkpoint, tell the sharers, audit. A rollback that stopped
        part way is a result with ok False and incomplete True, never an
        error: files may already have changed (conf13). The work runs as a
        shielded task (_spawn_rollback), so it always finishes."""
        if session["workspace_kind"] == "none":
            raise HarnessError(409, "this session has no workspace")
        task = self._spawn_rollback(claim, self._rollback_and_record(
            session, row, principal=principal, include_self=include_self))
        return await self._await_rollback(task)

    async def _rollback_and_record(self, session: dict, row: dict, *,
                                   principal: str | None, include_self: bool) -> dict:
        sid = session["id"]
        adapter = self._adapter(session)
        step = max(self._last_step(sid), 0)
        progress = RollbackProgress(on_saved=lambda safety: self.safety_saved(
            sid, step, safety, kind="pre_rollback",
            under_way={"to": row["id"], "by": principal}))
        try:
            result = await rollback_to(adapter, row["commit_sha"], sid, step,
                                       max_file_bytes=self.hs.checkpoint_max_file_bytes,
                                       progress=progress)
        except asyncio.CancelledError:
            # Only an event loop tearing down cancels this task (nothing
            # else holds it). What it did so far is still recorded.
            partial = interrupted_rollback_result(progress)
            if partial is not None:
                self._record_rollback(session, row, partial, step=step, principal=principal,
                                      include_self=include_self)
            raise
        except WorkspaceError as exc:
            # rollback_to raises only before its safety checkpoint exists.
            detail: dict = {"session": sid, "checkpoint_id": row["id"], "ok": False,
                            "performed": False}
            if session["workspace_kind"] != "local":
                detail["error"] = str(exc)[:300]
            self.db.record_audit(principal or "api", "harness_rollback",
                                 json.dumps(detail, sort_keys=True))
            raise HarnessError(409, f"rollback failed and no file was changed: {exc}") from exc
        return self._record_rollback(session, row, result, step=step, principal=principal,
                                     include_self=include_self)

    def _record_rollback(self, session: dict, row: dict, result: dict, *, step: int,
                         principal: str | None, include_self: bool) -> dict:
        """Everything after a route or fork rollback: the safety checkpoint,
        the sharers' note, the event, the audit row, and the result."""
        sid = session["id"]
        safety_id = self._announce_rollback(session, row, result, step=step,
                                            who=principal, include_self=include_self,
                                            by=principal)
        incomplete = bool(result.get("incomplete"))
        # performed False means no file was changed (the same meaning as a
        # fork with nothing to roll back to): conf2.
        performed = rollback_outcome(result) != "unchanged"
        detail = {"session": sid, "checkpoint_id": row["id"], "ok": result["ok"],
                  "incomplete": incomplete, "performed": performed}
        if session["workspace_kind"] != "local":
            detail.update({"restored": len(result["restored_files"]),
                           "removed": len(result["removed_files"]),
                           "uncertain": len(result.get("uncertain_files") or []),
                           "errors": len(result["errors"])})
        self.db.record_audit(principal or "api", "harness_rollback",
                             json.dumps(detail, sort_keys=True))
        # The route answers with these lists of git's names: servable as
        # UTF-8 JSON, each name as git would list it (_listed_names).
        return ce.storable_value({
            "performed": performed, "checkpoint_id": row["id"], "ok": result["ok"],
            "incomplete": incomplete,
            "restored_files": _listed_names(result["restored_files"]),
            "removed_files": _listed_names(result["removed_files"]),
            "uncertain_files": _listed_names(result.get("uncertain_files") or []),
            "kept_ignored": _listed_names(result["kept_ignored"]),
            "skipped_nested": _listed_names(result["skipped_nested"]),
            "skipped_git_dirs": _listed_names(result.get("skipped_git_dirs") or []),
            "errors": _listed_names(result["errors"]),
            "safety_checkpoint_id": safety_id})

    def _announce_rollback(self, session: dict, row: dict, result: dict, *, step: int,
                           who: str | None, include_self: bool, by: str | None) -> str | None:
        """Record the safety checkpoint (how the rollback is undone), add the
        note to every session sharing the workspace (DESIGN 20.12), publish
        the rollback event. Returns the safety checkpoint's id."""
        sid = session["id"]
        outcome = rollback_outcome(result)
        # After one that got only part of the way, the next goes there again.
        there = result["ok"] and not result.get("incomplete")
        safety_id = self.record_safety_checkpoint(
            sid, step, result.get("safety_checkpoint"), kind="pre_rollback",
            rolled_back_to=row["id"] if there else None)
        if outcome != "unchanged":
            self._restore_merged(session, row, whole=outcome == "done")
        self._note_sharers(session, self._rollback_note(row, result, who),
                           include_self=include_self, by=by)
        self.events.publish(sid, "rollback", {
            "checkpoint_id": row["id"],
            "restored_files": _listed_names(result["restored_files"]),
            "removed_files": _listed_names(result["removed_files"]),
            "uncertain_files": _listed_names(result.get("uncertain_files") or []),
            "safety_checkpoint_id": safety_id, "ok": result["ok"],
            "incomplete": bool(result.get("incomplete"))})
        return safety_id

    def record_safety_checkpoint(self, sid: str, step: int, safety: dict | None, *,
                                 kind: str, rolled_back_to: str | None = None) -> str | None:
        """A rollback (kind pre_rollback) or a merge (pre_integrate) has
        ended: the state saved before it is how it is undone. Returns its id."""
        if not safety:
            return None
        for row in self.db.list_harness_checkpoints(sid):
            if row["under_way"] and row["git_ref"] == safety["git_ref"]:
                self.db.end_harness_checkpoint(row["id"], rolled_back_to=rolled_back_to)
                return row["id"]
        return self.safety_saved(sid, step, safety, kind=kind, rolled_back_to=rolled_back_to)

    def safety_saved(self, sid: str, step: int, safety: dict, *, kind: str,
                     rolled_back_to: str | None = None,
                     under_way: dict | None = None) -> str:
        """Record the state saved before a rollback or a merge. `under_way`:
        what is about to change the files ({"to": checkpoint} or {"merge":
        helper}, and "by"). It stands there until record_safety_checkpoint,
        so that a backend that ends in between leaves a trace (_say_what_was_cut)."""
        safety_id = new_checkpoint_id()
        if under_way:
            self._under_way.add(safety_id)
        self.db.add_harness_checkpoint({
            "id": safety_id, "session_id": sid, "step_index": step,
            "git_ref": safety["git_ref"], "base_commit": safety.get("base_commit"),
            "commit_sha": safety["commit_sha"],
            # Shown only (see _checkpoint_before): each name as listed.
            "files_changed": _listed_names(safety.get("files_changed")),
            "kind": kind, "rolled_back_to": rolled_back_to, "under_way": under_way,
            "merged": self._merged_here(self._session_or_404(sid))})
        return safety_id

    def _say_what_was_cut(self) -> None:
        """A rollback or a merge that a dead backend was in the middle of:
        nobody knows how far it got. Tell everybody who works in that folder,
        and how it is finished or undone (Phase 579)."""
        for saved in self.db.harness_checkpoints_under_way():
            if saved["id"] in self._under_way:
                continue                        # this backend's own, still going on
            session = self.db.get_harness_session(saved["session_id"])
            what, who = saved["under_way"], saved["under_way"].get("by") or "an unknown principal"
            back = f"To undo it, go back to checkpoint {saved['id']}, the state before it."
            detail: dict = {"ok": False, "incomplete": True, "reason": RESTART_CAUSE,
                            "safety_checkpoint_id": saved["id"]}
            if what.get("merge"):
                detail |= {"subagent_id": what["merge"], "parent_session": saved["session_id"]}
                title = "A helper's work was merged only in part"
                said = (f"Manifold ended while the work of helper {what['merge']} was being "
                        f"merged in session {saved['session_id']}. Some of its files may be "
                        f"there and others not. Merge it again to finish it, or choose the "
                        f"newest \"Before a helper's work was merged\" under Go back in the "
                        f"Workbench to undo it.")
                note = (f"[Manifold ended while the work of helper {what['merge']} was being "
                        f"merged into the workspace by {who}. Some of its files may be there "
                        f"and others not. To finish it, merge it again. {back}]")
            else:
                detail |= {"session": saved["session_id"], "checkpoint_id": what.get("to")}
                title = "Going back was cut short"
                said = (f"Manifold ended while the files of session {saved['session_id']} "
                        f"went back to an earlier state ({what.get('to')}). Some may be as "
                        f"they were then and others not. Under Go back in the Workbench, "
                        f"choose that state again to finish it, or the newest \"Before going "
                        f"back\" to undo it.")
                note = (f"[Manifold ended while the workspace was being rolled back to "
                        f"checkpoint {what.get('to')} of session {saved['session_id']} by "
                        f"{who}. Some files may be as they were then and others not. To "
                        f"finish it, go back to {what.get('to')} again. {back}]")
            if session is not None:
                self._note_sharers(session, note, include_self=True, by=what.get("by"))
                if not what.get("merge"):
                    self.events.publish(session["id"], "rollback", {
                        "checkpoint_id": what.get("to"), "restored_files": [],
                        "removed_files": [], "uncertain_files": [],
                        "safety_checkpoint_id": saved["id"], "ok": False,
                        "incomplete": True, "reason": RESTART_CAUSE})
            self.db.record_audit(
                "harness", "harness_subagent_integrate" if what.get("merge")
                else "harness_rollback", json.dumps(detail, sort_keys=True))
            # Ids only, no folder and no file name: every role reads the bell.
            self._notifier.notify("undo_cut_short", title, said, ref=saved["session_id"])
            self.db.end_harness_checkpoint(saved["id"])

    # -- which helpers' work the folder holds (phase 134) -----------------------------

    def _merged_here(self, session: dict) -> dict[str, str]:
        """{helper: the state of its copy that was merged last} for every
        helper whose work was merged into this session's folder, by whichever
        session. Saved with each checkpoint of the folder."""
        if session["workspace_kind"] == "none":
            return {}
        key = self._workspace_key(session)
        return {row["helper"]: row["integrated_commit"]
                for row in self.db.merged_harness_subagents()
                if same_folder(key, self._workspace_key(row))}

    def _restore_merged(self, session: dict, checkpoint: dict, *, whole: bool) -> None:
        """A rollback undoes the merges made since its checkpoint, and
        brings back the ones it held. Without this, undone work would count
        as merged: never offered again, and lost with the helper's copy.

        `whole`: the folder is now what the checkpoint holds. After a
        rollback that got only part of the way, no merge it may have touched
        counts: merging work that is there already changes nothing, but work
        wrongly taken for merged would be lost."""
        then, now = checkpoint["merged"], self._merged_here(session)
        for helper in sorted({*then, *now}):
            sub = self.db.get_harness_subagent(helper)
            if (sub is None or sub["worktree_state"] == "cleaned"
                    or then.get(helper) == now.get(helper)):
                continue
            commit = then.get(helper) if whole else None
            self.db.update_harness_subagent(
                helper, integrated_commit=commit,
                worktree_state="integrated" if commit else "active")

    @staticmethod
    def _rollback_note(row: dict, result: dict, principal: str | None) -> str:
        """The inbox note every session sharing the workspace reads. It
        says exactly how far the rollback got (conf13 / conf19), with the
        same truth table as the git_rollback tool (rollback_outcome,
        review round 2 conf2)."""
        def listing(items: list[str]) -> str:
            if not items:
                return "none"
            # Each name as git lists it, so a name holding a newline or a
            # byte that is not UTF-8 stays one readable name in the note.
            shown = ", ".join(ce.display_name(item) for item in items[:20])
            return shown + (f", ... ({len(items)} in all)" if len(items) > 20 else "")
        who = principal or "an unknown principal"
        where = f"checkpoint {row['id']} (step {row['step_index']})"
        if row.get("session_id"):
            # Whose checkpoint it is: a sharer cannot inspect or roll back to
            # another session's checkpoint (conf7).
            where += f" of session {row['session_id']}"
        outcome = rollback_outcome(result)
        if outcome == "done":
            head = f"Workspace rolled back to {where} by {who}."
        elif outcome == "partial":
            head = f"Workspace partly rolled back to {where} by {who}."
        elif outcome == "unknown":
            head = (f"Workspace rollback to {where} by {who} stopped part way after it "
                    f"had started changing files; files may have changed.")
        elif result.get("incomplete"):
            head = (f"Workspace NOT rolled back to {where} by {who}: it stopped before "
                    f"changing any file.")
        else:
            head = f"Workspace NOT rolled back to {where} by {who}: no file was changed."
        text = (f"[{head} Restored: {listing(result['restored_files'])}; removed: "
                f"{listing(result['removed_files'])}.")
        uncertain = result.get("uncertain_files") or []
        if uncertain:
            text += (f" Files that may have been changed (a write failed part way): "
                     f"{listing(uncertain)}.")
        errors = result.get("errors") or []
        if errors:
            shown = "; ".join(
                f"{ce.display_name(e.get('path')) or '(general)'}: {e['error']}"
                for e in errors[:5])
            more = f"; ... ({len(errors)} in all)" if len(errors) > 5 else ""
            text += f" Problems: {shown}{more}."
        return text + "]"

    @staticmethod
    def _workspace_key(session: dict):
        return (session["workspace_kind"], session.get("instance_id"),
                session.get("workspace_root"))

    def _sharers(self, session: dict, *, statuses=None) -> list[dict]:
        """Every session sharing this session's workspace (itself included):
        see workspaces_overlap."""
        if session["workspace_kind"] == "none":
            return []
        key = self._workspace_key(session)
        return [other for other in self.db.list_harness_sessions(limit=None, statuses=statuses)
                if workspaces_overlap(key, self._workspace_key(other))]

    def _busy_sharer(self, session: dict, *, include_self: bool) -> str | None:
        """A reason when a session sharing this workspace is running or
        waiting for approval (DESIGN 20.12), else None."""
        for other in self._sharers(session, statuses=BUSY_STATUSES):
            if other["id"] == session["id"] and not include_self:
                continue
            if other["id"] == session["id"]:
                return f"session {other['id']} is {other['status']}"
            if other.get("instance_id") != session.get("instance_id"):
                # Another box on the same persistent filesystem path: it may
                # see the same files (see workspaces_overlap).
                return (f"session {other['id']} on instance {other.get('instance_id')}, "
                        f"whose workspace may share files with this one, is "
                        f"{other['status']}")
            if other.get("workspace_root") != session.get("workspace_root"):
                return (f"session {other['id']}, whose workspace overlaps this one, is "
                        f"{other['status']}")
            return f"session {other['id']} on the same workspace is {other['status']}"
        return None

    def _note_sharers(self, session: dict, note: str, *, include_self: bool,
                      by: str | None, resting: bool = True) -> None:
        """Add `note` to the inbox of every session sharing the workspace.
        resting=False leaves out the ones that are neither running nor this
        session: a merge changes files the way any session's edits do, and
        those are not announced to every session that ever worked there."""
        # The note lists file names; one that is not UTF-8 must not stop
        # the note from being stored (conf10), and is shown as its bytes so
        # two such names stay apart (round 4).
        note = ce.display_text(note)
        for other in self._sharers(session):
            if other["status"] == "cancelled":
                continue
            if other["id"] == session["id"]:
                if not include_self:
                    continue
            elif not resting and other["status"] not in BUSY_STATUSES:
                continue
            text = note
            where = ce.display_text(ce.display_name(session.get("workspace_root")))
            if other.get("instance_id") != session.get("instance_id"):
                # Another box on a persistent filesystem path: the files are
                # its own only if it mounts the same filesystem, which is not
                # known here, so the note says "may" (review round 11).
                text = (f"[Your workspace may share files with {where} on instance "
                        f"{session.get('instance_id')}, the workspace of session "
                        f"{session['id']}: both are on a persistent filesystem path, "
                        f"which every instance that mounts the same filesystem sees. "
                        f"The file names below are relative to that folder.] {note}")
            elif other.get("workspace_root") != session.get("workspace_root"):
                # The reader's root is a folder inside (or around) the one
                # rolled back, and the note's file names are relative to
                # the rolled-back root, not to the reader's (round 10).
                text = (f"[Your workspace overlaps {where}, the workspace of session "
                        f"{session['id']}; the file names below are relative to that "
                        f"folder.] {note}")
            inbox_id = self.db.add_harness_inbox(other["id"], text, kind="note", created_by=by)
            self.events.publish(other["id"], "steer_queued",
                                {"inbox_id": inbox_id, "kind": "note"})

    def _after_tool_rollback(self, sid: str, row: dict, result: dict) -> None:
        """git_rollback's after_rollback: record the safety checkpoint, tell
        the OTHER sessions sharing the workspace (this session's model reads
        the tool result itself, or, when its run stopped waiting, a note
        with it: _tell_self_after_held_tool), emit the rollback event.

        The note names the session whose agent rolled back. Every reader
        of it is ANOTHER session, so "this session's agent" named the
        reader, telling its model it had rolled back files itself, to a
        checkpoint it does not have (review round 3, conf7)."""
        session = self._session_or_404(sid)
        self._announce_rollback(session, row, result, step=max(self._last_step(sid), 0),
                                who=f"the agent of session {sid}", include_self=False,
                                by=session.get("created_by"))

    def _last_step(self, sid: str) -> int:
        turns = self.db.list_harness_turns(sid)
        return turns[-1]["step_index"] if turns else -1

    # ==================================================================================
    # reading
    # ==================================================================================

    def get(self, session_id: str, *, role: str, turns_after: int | None = None) -> dict:
        """The session, its turns, checkpoints and pending approvals, plus
        spend, context and cache figures (each None when not known)."""
        return self._view(self._visible_session(session_id, role), turns_after=turns_after)

    def list_sessions(self, *, role: str, limit: int = 100) -> list[dict]:
        """Newest first. Local sessions are left out for non-admins."""
        rows = self.db.list_harness_sessions(limit=max(0, limit), include_local=role == "admin")
        out = []
        for row in rows:
            light = {k: v for k, v in row.items() if k not in ("system_prompt", "tools_json")}
            light["running"] = row["id"] in self._tasks
            light["sandbox_image"] = self._sandbox_image_of(row)
            # Servable, like _view: the list is shared by everyone, and one
            # row must never make it answer 500. git_pin is the repository's
            # real path, which on a GPU box can hold bytes that are not
            # UTF-8 (review round 5, conf13). Only this served copy is
            # changed: the stored pin keeps the exact path git needs.
            out.append(ce.storable_value(light))
        return out

    def count_sessions(self, *, role: str) -> int:
        """How many list_sessions would have without a limit."""
        return self.db.count_harness_sessions(include_local=role == "admin")

    async def mcp_servers_view(self, refresh: bool = False) -> dict:
        if self._mcp is None:
            return {"config_path": None, "config_error": None, "servers": []}
        # Tool descriptions and errors are the servers' own text: servable
        # as UTF-8 JSON (review round 4, same class as conf9).
        return ce.storable_value(await self._mcp.view(refresh))

    def did(self, session: dict, turns: list[dict] | None = None) -> dict | None:
        """What the session's latest run did, from its tool results
        (run_record.py). None without a workspace: it has no such tools."""
        if session["workspace_kind"] == "none":
            return None
        if turns is None:
            turns = self.db.list_harness_turns(session["id"])
        return ce.storable_value(what_it_did(turns, root=session["workspace_root"]))

    def _view(self, session: dict, *, turns_after: int | None = None) -> dict:
        sid = session["id"]
        out = dict(session)
        out["sandbox_image"] = self._sandbox_image_of(session)
        tools = json.loads(out.pop("tools_json") or "[]")
        out["tool_names"] = [t.get("function", {}).get("name") for t in tools]
        all_turns = self.db.list_harness_turns(sid)
        out["turns"] = ([t for t in all_turns if t["step_index"] > turns_after]
                        if turns_after is not None else all_turns)
        out["checkpoints"] = [
            {name: value for name, value in row.items() if name not in ("merged", "under_way")}
            for row in self.db.list_harness_checkpoints(sid)]
        out["pending_approvals"] = [a for a in self.db.pending_approvals()
                                    if a["run_id"] == f"harness:{sid}"]
        # Phase 126: the commands that run without asking in this session.
        out["command_allows"] = self._live_command_allows(session)
        out["running"] = sid in self._tasks
        out["did"] = self.did(session, all_turns)
        if len(budgets.with_helpers(self.db, sid)) > 1:
            # What token_budget is compared with; tokens_used is this
            # session's own. Absent when it has no helpers.
            out["tokens_used_with_helpers"], _ = budgets.tokens_used(self.db, sid)
        spend = self._spend(sid)
        if spend is not None:
            out["spend_usd"] = spend.get("spend_usd")
            out["spend_usd_upper"] = spend.get("spend_usd_upper")
            out["spend_launches"] = spend.get("launches")
            out["spend_counts"] = "instances launched by this session"
        tokens, exact = self._context(session, all_turns)
        window = session.get("context_window")
        out["context"] = {
            "tokens": tokens, "exact": exact, "window": window,
            "window_source": session.get("context_window_source"),
            "effective_window": self._window(session),
            "percent": round(100 * tokens / window, 1) if window else None}
        newest_reply = next((t for t in reversed(all_turns) if t["role"] == "assistant"), None)
        out["cache"] = {
            "last_cached_tokens": newest_reply.get("cached_tokens") if newest_reply else None,
            "last_prompt_tokens": session.get("last_prompt_tokens")}
        tier_policy = self.db.get_harness_tier_policy(sid)
        if tier_policy is not None:
            out["tier_policy"] = tier_policy
        # GET /harness/sessions/{id} answers in UTF-8 JSON. Everything the
        # runtime stores is storable already; a row an older build stored
        # with a lone surrogate (in a reminder, a call id, tool data) must not
        # turn the view into a 500 (review round 4, conf9 / conf10).
        return ce.storable_value(out)

    # -- Phase 121: hybrid local <-> cloud-GPU tier policy controls ---------------

    def get_tier_policy(self, session_id: str, *, role: str) -> dict:
        session = self.visible_session(session_id, role=role)
        return {
            "session_id": session_id,
            "fast_model": session["model_ref"],
            "policy": self.db.get_harness_tier_policy(session_id),
        }

    async def _deep_model_problem(self, deep_model: str,
                                  principal: str | None) -> RouteError | None:
        """Why a deeper model could not take a turn now. None: it could, or
        it will in a moment, and the turn waits for that (patience.py)."""
        try:
            await self.gateway.plan(deep_model, principal=principal)
        except RouteError as exc:
            return exc if exc.retry_after is None else None
        return None

    async def _check_deep_model(self, deep_model: str, principal: str | None, *,
                                now: bool) -> None:
        """Refuse a deeper model that can never answer a session (a signed-in
        program, a paid API without an alias for it); with `now` also one that
        is not there at the moment. Without it that is no refusal: its machine
        may be launched later."""
        problem = await self._deep_model_problem(deep_model, principal)
        if problem is not None and (now or problem.status in (400, 403)):
            raise HarnessError(
                409, f"deep_model {deep_model!r} is not available: {problem.message}")

    async def set_tier_policy(
        self,
        session_id: str,
        body: dict,
        *,
        principal: str | None,
        role: str,
    ) -> dict:
        """`body` holds what was sent. A setting that is left out keeps the
        value it has: "the next turn on the deeper model" used to put all the
        others back to their defaults, and with them took away the approval
        that the session's owner had asked for."""
        from app.harness.escalation import (
            POLICY_SETTINGS,
            TierPolicyError,
            request_manual_escalation,
            validate_tier_policy,
        )

        session = self._control_session(session_id, principal, role)
        if body.get("clear"):
            removed = self.db.delete_harness_tier_policy(session_id)
            self.db.record_audit(
                principal or "api",
                "harness_tier_policy_update",
                json.dumps({"session": session_id, "cleared": removed}, sort_keys=True),
            )
            return {
                "session_id": session_id,
                "fast_model": session["model_ref"],
                "policy": None,
            }
        before = self.db.get_harness_tier_policy(session_id) or {}
        sent = {k: v for k, v in body.items() if v is not None}
        try:
            validated = validate_tier_policy(
                {**{k: before[k] for k in POLICY_SETTINGS if k in before}, **sent},
                fast_model=session["model_ref"])
        except TierPolicyError as exc:
            raise HarnessError(422, str(exc)) from exc
        await self._check_deep_model(validated["deep_model"], session.get("created_by"),
                                     now=bool(body.get("escalate_next_turn")))
        saved = self.db.upsert_harness_tier_policy({"session_id": session_id, **validated})
        if body.get("escalate_next_turn"):
            try:
                saved = request_manual_escalation(
                    self.db,
                    session_id,
                    str(body.get("reason") or "operator requested deep-model turn"),
                )
            except TierPolicyError as exc:
                raise HarnessError(409, str(exc)) from exc
        detail: dict = {
            "session": session_id,
            "auto_escalate_after_failures": saved["auto_escalate_after_failures"],
            "max_escalations": saved["max_escalations"],
            "require_approval": saved["require_approval"],
        }
        if session["workspace_kind"] != "local":
            detail["deep_model"] = saved["deep_model"]
        self.db.record_audit(
            principal or "api",
            "harness_tier_policy_update",
            json.dumps(detail, sort_keys=True),
        )
        return {
            "session_id": session_id,
            "fast_model": session["model_ref"],
            "policy": saved,
        }

    # -- Phase 123: Agent Run Capsules & headless eval sessions -------------------

    def _auto_seal_capsule(self, sid: str) -> None:
        if sid in self._skip_auto_seal:
            return
        try:
            from app.agent_capsules import seal_session_capsule
            seal_session_capsule(self.db, sid, spend_fn=self._spend_fn)
        except Exception:
            # The session finished all the same; only its record is missing.
            log.warning("no agent run capsule was written for %s", sid, exc_info=True)

    async def seal_capsule(
        self,
        session_id: str,
        *,
        principal: str | None,
        role: str,
        parent_capsule_id: str | None = None,
        verification_command: str | None = None,
        verification_passed: bool | None = None,
    ) -> dict:
        from app.agent_capsules import seal_session_capsule

        session = self._control_session(session_id, principal, role)
        patch: str | None = None
        git_commit: str | None = None
        if session.get("workspace_kind") == "local" and session.get("workspace_root"):
            # Through the adapter, like every other git call here: a plain
            # `git diff` runs the filter programs the repository's config
            # names, with this process's environment (phase 134).
            try:
                adapter = self._adapter(session)
                head = await adapter.git(["rev-parse", "--verify", "-q", "HEAD"],
                                         acting=False)
                git_commit = head.stdout.strip() or None
                diff = await git_diff(adapter)
                if diff.exit_code == 0 or diff.truncated:
                    patch = diff.stdout_bytes.decode("utf-8", "replace") or None
            except (WorkspaceError, OSError):
                log.info("capsule of %s is sealed without its diff", session_id, exc_info=True)
        capsule = seal_session_capsule(
            self.db,
            session_id,
            created_by=principal,
            parent_capsule_id=parent_capsule_id,
            workspace_git_commit=git_commit,
            final_git_patch=patch,
            verification_command=verification_command,
            verification_passed=verification_passed,
            spend_fn=self._spend_fn,
        )
        self.db.record_audit(
            principal or "api",
            "agent_capsule_seal",
            json.dumps({"capsule_id": capsule["id"], "session": session_id}, sort_keys=True),
        )
        return capsule

    async def create_eval_worktree_session(
        self,
        *,
        parent_workspace_root: str,
        worktree_path: str,
        title: str,
        model: str,
        message: str,
        max_steps: int,
        system_prompt_override: str | None = None,
        principal: str | None,
        role: str,
    ) -> dict:
        """Create & launch a headless evaluation session inside an isolated
        managed git worktree (Phase 123). Scoped to safe file + git read/edit
        tools so headless shootouts never hang waiting on host shell approvals."""
        if self._stopping:
            raise HarnessError(503, "the backend is shutting down")
        if role != "admin":
            raise HarnessError(
                403,
                "local workspace shootout evals require the admin role",
            )
        try:
            self._validate_local_root(parent_workspace_root)
        except RootRefused as exc:
            raise HarnessError(exc.status, exc.message) from exc

        wt_base = (self.scratch_root.resolve() / "worktrees").resolve()
        resolved = Path(worktree_path).resolve()
        if wt_base not in resolved.parents or not resolved.is_dir():
            raise HarnessError(409, "eval worktree path is outside managed worktrees directory")

        sid = new_session_id()
        hs = self.hs
        sandbox = await self._local_sandbox()

        row_tmp = {
            "id": sid, "workspace_kind": "local",
            "workspace_root": str(resolved), "sandbox": sandbox,
            "instance_id": None,
        }
        adapter = self._make_adapter(row_tmp)
        if isinstance(adapter, LocalWorkspaceAdapter):
            try:
                adapter.root_identity()
            except WorkspaceUnavailable as exc:
                raise HarnessError(409, str(exc)) from exc

        try:
            checkpoints_ok, _ = await checkpoint_support(adapter)
            git_pin = dataclasses.asdict(await adapter.git_pin())
        except WorkspaceError as exc:
            raise HarnessError(409, str(exc)) from exc

        eval_tools = frozenset({
            "read_file", "edit_file", "write_file",
            "glob_files", "grep_search", "git_status", "git_diff",
        })
        registry = ToolRegistry.for_session(
            workspace_kind="local",
            manifold_ops=False,
            mcp_specs=[],
            checkpoints_available=checkpoints_ok,
            allowed_tools=eval_tools,
        )
        info = await self.resolve_model_info(model, principal=principal, tool_mode="auto")
        schemas = ce.storable_value(registry.schemas())
        tools_json = ce.canonical_json(schemas)
        pinned, skipped = await self._read_pinned(adapter)
        sys_prompt = prompts.build_system_prompt(
            workspace=self._prompt_workspace("local", str(resolved), sandbox, checkpoints_ok),
            tool_mode=info["tool_mode"],
            tool_names=registry.names(),
            pinned=pinned,
            project_brief=None,
            fallback_tools=schemas if info["tool_mode"] == "fallback" else None,
            pinned_max_bytes=hs.pinned_max_bytes,
            pinned_skipped=skipped,
        )
        if system_prompt_override:
            sys_prompt = sys_prompt + "\n\n## Evaluation Instructions\n" + system_prompt_override.strip()
        sys_prompt = ce.display_text(sys_prompt)

        row = {
            "id": sid, "title": title[:TITLE_MAX], "created_by": principal,
            "workspace_kind": "local", "workspace_root": str(resolved),
            "instance_id": None, "sandbox": sandbox, "git_pin": git_pin,
            "model_ref": model, "status": "idle",
            "system_prompt": sys_prompt, "tools_json": tools_json,
            "system_prompt_hash": system_prompt_hash(sys_prompt, tools_json),
            "tool_mode": info["tool_mode"], "tool_mode_reason": info["tool_mode_reason"],
            "context_window": info["context_window"],
            "context_window_source": info["context_window_source"],
            "max_output_tokens": hs.max_output_tokens,
            "temperature": None,
            "gated_classes": ordered_classes(effective_gated(hs.gated_classes, [])),
            "mcp_servers": [],
            "manifold_ops": False,
            "token_budget": None,
            "spend_limit_usd": None,
        }
        self._skip_auto_seal.add(sid)
        self._eval_parent_roots[sid] = str(Path(parent_workspace_root).resolve())
        self._eval_max_steps[sid] = max(1, int(max_steps))
        self.db.create_harness_session(row)
        self._adapters[sid] = adapter
        self._mcp_specs[sid] = {}
        self._replay_reasoning[sid] = info["attempt_kind"] in REPLAY_REASONING_KINDS
        self.events.publish(sid, "session_status", {"status": "idle", "reason": None})
        self.db.add_harness_inbox(sid, message, kind="user", created_by=principal)
        self._start_run(sid, role=role)
        return self._view(self._session_or_404(sid))

    # ==================================================================================
    # the run loop (DESIGN 11.3 + 20.13)
    # ==================================================================================

    def _start_run(self, sid: str, *, role: str = "admin") -> bool:
        """Claim the session (compare-and-set) and start its run task. No
        await: the caller's decision and the claim are one step.

        `role` is the role of whoever asked for the run; MCP access is
        checked against it for the whole run. While the session's
        workspace is being rolled back the run is not started: it is
        deferred, and starts when the rollback ends (conf22). The row says
        so (status_reason waiting_for_rollback, conf1)."""
        if self._stopping or sid in self._tasks:
            return False
        if self._rollback_claims:
            session = self.db.get_harness_session(sid)
            if session is not None and self._rollback_holder(session) is not None:
                self._deferred_starts[sid] = role
                self._mark_deferred(session)
                return False
        run_seq = self.db.start_harness_run(sid, REST_STATUSES)
        if run_seq is None:
            return False
        # The row now says "running": the task that settles it exists
        # before anything else can raise. The announcement used to come
        # first, and when it could not be written the row stayed "running"
        # with no run behind it (review round 12, same class as conf0).
        # The task's first step comes after this call returns, so the
        # event is still published before anything the run writes.
        task = asyncio.get_running_loop().create_task(self._run(sid, run_seq, role),
                                                      name=f"harness-run-{sid}")
        self._tasks[sid] = task
        task.add_done_callback(
            lambda done, sid=sid, run_seq=run_seq: self._run_task_done(sid, run_seq, done))
        self.events.publish(sid, "session_status", {"status": "running", "reason": None})
        return True

    def _run_task_done(self, sid: str, run_seq: int, task: asyncio.Task) -> None:
        """The safety net under _run's own try/finally (review round 1,
        conf9).

        A task cancelled before its first step never runs its coroutine's
        body at all, so _run's except and finally are skipped: an interrupt
        in the same event-loop iteration as the start (or a shutdown) used
        to leave the row `running` with a dead task in _tasks. When the
        task is still registered here, its finally did not run: settle the
        row the way the cancel path would, then unregister it. On the
        normal path the finally already popped the task and this does
        nothing."""
        if self._tasks.get(sid) is not task:
            return
        try:
            if task.cancelled():
                self._after_cancel(sid, run_seq, None)
            self.events.flush(sid)
            reason = "internal error: the run ended without an outcome"
            if self.db.fail_harness_run_if_current(sid, run_seq, reason):
                self._came_to_rest(sid, "failed", reason)
        except Exception:
            log.exception("harness session %s: settling a run that never started failed",
                          sid)
        finally:
            if self._tasks.get(sid) is task:
                self._tasks.pop(sid, None)
            self._interrupts.pop(sid, None)
            self._start_after_interrupt(sid)

    def _start_after_interrupt(self, sid: str) -> None:
        """Start the run that a message sent during an interrupt asked for
        (review round 3, cont1), now that the interrupted run has stopped
        and its row is at rest. Called right after the task pop, with no
        await. If the run cannot start (the backend is stopping, the
        session was cancelled meanwhile, a rollback holds the workspace and
        defers it), the message stays in the inbox, as any other does."""
        role = self._after_interrupt.pop(sid, None)
        if role is None or self._stopping or sid in self._tasks:
            return
        if self.db.pending_harness_inbox(sid) > 0:
            self._start_run(sid, role=role)

    async def _run(self, sid: str, run_seq: int, role: str = "admin") -> None:
        run: _Run | None = None
        try:
            session = self._session_or_404(sid)
            bind_principal(session.get("created_by"))
            # The owner's decisions hold for the life of the session: a run
            # whose workspace or MCP servers the current config no longer
            # allows never touches them (conf6 / cont0).
            found = self._access_problem(session, role)
            if found is not None:
                self._refuse_run_start(session, run_seq, found)
                return
            run = await self._prepare_run(session, run_seq, role=role)
            self._runs[sid] = run
            await self._loop(run)
        except asyncio.CancelledError:
            # Swallowed on purpose: this is the run's own top-level task,
            # and its cleanup is the run's last word.
            self._after_cancel(sid, run_seq, run)
        except Exception as exc:
            log.exception("harness session %s: the run failed", sid)
            self._after_failure(sid, run_seq, exc)
        finally:
            # Synchronous from here to the pop (DESIGN 20.13).
            if self._runs.get(sid) is run:
                self._runs.pop(sid, None)
            self.events.flush(sid)
            unsaid = "internal error: the run ended without an outcome"
            if self.db.fail_harness_run_if_current(sid, run_seq, unsaid):
                self._came_to_rest(sid, "failed", unsaid)
            if self._tasks.get(sid) is asyncio.current_task():
                self._tasks.pop(sid, None)
                # A stop mark ends with the run it was set for. The cancel
                # path has already taken it; a run that ended another way
                # (its cancel was lost and it finished or failed by itself)
                # used to leave it behind, and the session's later runs
                # then held or refused steers and ended `cancelled` at the
                # next backend stop (review round 25).
                self._interrupts.pop(sid, None)
                self._start_after_interrupt(sid)

    def _refuse_run_start(self, session: dict, run_seq: int,
                          found: tuple[int, str, str]) -> None:
        """Pause a run that may not start under the current config, before
        it builds an adapter or calls anything; audited."""
        sid = session["id"]
        _status, reason, check = found
        self._audit_access_refused(session, actor="harness", at="run_start", check=check,
                                   reason=reason, by=session.get("created_by"))
        self._pause_for_access(sid, run_seq, reason)

    def _pause_for_access(self, sid: str, run_seq: int, reason: str) -> None:
        reason = ce.display_text(reason)     # may quote the MCP config file
        self.db.update_harness_session(sid, last_error=reason[:2000])
        self.events.publish(sid, "access_revoked", {"message": reason[:2000]})
        if self.db.set_harness_status(sid, "paused", ACCESS_REVOKED_REASON,
                                      only_if=BUSY_STATUSES, run_seq=run_seq):
            self._came_to_rest(sid, "paused", ACCESS_REVOKED_REASON)

    @staticmethod
    async def _checkpoint_support(session: dict, adapter) -> tuple[bool, str | None, tuple]:
        """Whether changes can be undone, why not, and the folders of git."""
        if session["workspace_kind"] == "none":
            return False, "this session has no workspace", ()
        try:
            ok, reason = await checkpoint_support(adapter)
            return ok, reason, tuple(await adapter.git_dirs())
        except WorkspaceError as exc:
            return False, str(exc), ()

    async def _prepare_run(self, session: dict, run_seq: int, *,
                           role: str = "admin") -> _Run:
        """The adapter, registry, tool context and approval gate of a run."""
        sid = session["id"]
        adapter = self._adapter(session)
        ok, reason, git_dirs = await self._checkpoint_support(session, adapter)
        specs = await self._session_mcp_specs(session)
        registry = self._registry_for(session, specs)
        audit = audit_writer(self.db, by=session.get("created_by"))
        ctx = ToolContext(
            session=session, adapter=adapter, settings=self.hs,
            scratch_root=self.scratch_root, session_chain=self._session_chain(session),
            checkpoints_available=ok, checkpoints_reason=reason, git_dirs=git_dirs,
            emit_output=lambda _text: None, on_start=lambda _info: None, audit=audit,
            store=self.store, services=self._services(), mcp=self._mcp, mcp_specs=specs,
            rollback_blocked=lambda: self._busy_sharer(self._session_or_404(sid),
                                                       include_self=False),
            after_rollback=lambda row, result: self._after_tool_rollback(sid, row, result),
            rollback_saved=lambda row, step, safety: self.safety_saved(
                sid, step, safety, kind="pre_rollback",
                under_way={"to": row["id"], "by": f"the agent of session {sid}"}),
            local_detail=session["workspace_kind"] != "local",
            swarm=self.swarm, caller_role=role,
            deep_model_problem=lambda model: self._deep_model_problem(
                model, session.get("created_by")))
        run = _Run(sid=sid, run_seq=run_seq, adapter=adapter, registry=registry, ctx=ctx,
                   began=self._clock(),
                   checkpoints_available=ok, checkpoints_reason=reason, role=role)
        gate_kwargs = {}
        if self._approval_now is not None:
            gate_kwargs["now"] = self._approval_now
        run.gate = ApprovalGate(
            self.db, self._notifier, audit=audit,
            publish=lambda s, kind, data: self._gate_publish(run, s, kind, data),
            set_status=lambda s, status: self._gate_status(run, s, status),
            timeout_seconds=self.hs.approval_timeout_seconds, sleep=self._sleep,
            **gate_kwargs)
        # A call left without a result (only possible after an internal
        # error) is closed before the model sees the history again.
        self._close_open_calls(sid, "the previous run ended without recording a result "
                                    "for this call", cause="unrecorded")
        return run

    @staticmethod
    def _registry_for(session: dict, specs: dict[str, McpToolSpec]) -> ToolRegistry:
        """The run's tool registry. It matches the FROZEN tool list (git
        tools, swarm tools, escalation tool, and role allowlists offered iff
        they were offered at creation), whatever the workspace says now."""
        from app.harness.escalation import ESCALATION_TOOL_NAME
        from app.harness.swarm_roles import SWARM_TOOL_NAMES

        frozen = [t.get("function", {}).get("name")
                  for t in json.loads(session["tools_json"] or "[]")]
        frozen_set = {n for n in frozen if isinstance(n, str)}
        has_swarm = any(n in SWARM_TOOL_NAMES for n in frozen_set)
        has_escalation = ESCALATION_TOOL_NAME in frozen_set
        non_mcp = {n for n in frozen_set
                   if not n.startswith("mcp__")
                   and n not in SWARM_TOOL_NAMES
                   and n != ESCALATION_TOOL_NAME}
        return ToolRegistry.for_session(
            workspace_kind=session["workspace_kind"],
            manifold_ops=bool(session["manifold_ops"]),
            mcp_specs=list(specs.values()),
            checkpoints_available="git_status" in frozen_set,
            swarm_tools=has_swarm,
            escalation_tool=has_escalation,
            allowed_tools=non_mcp if frozen_set else None)

    def _max_steps_for(self, session_id: str) -> int:
        if session_id in self._eval_max_steps:
            return min(self.hs.max_steps_per_run, int(self._eval_max_steps[session_id]))
        sub = self.db.get_harness_subagent(session_id)
        if sub is not None and sub.get("max_steps"):
            return min(self.hs.max_steps_per_run, int(sub["max_steps"]))
        return self.hs.max_steps_per_run

    def _session_chain(self, session: dict) -> list[str]:
        chain = [session["id"]]
        parent = session.get("parent_session_id")
        while parent and parent not in chain and len(chain) < SESSION_CHAIN_MAX:
            chain.append(parent)
            row = self.db.get_harness_session(parent)
            parent = row.get("parent_session_id") if row else None
        return chain

    def _services(self) -> ManifoldServices | None:
        if self._orchestrator is None:
            return None
        templates = self._templates() if callable(self._templates) else self._templates
        return ManifoldServices(
            orchestrator=self._orchestrator, queue=self._queue, templates=templates or {},
            gateway=self.gateway, db=self.db, dispatcher=self._dispatcher,
            spend_of_session=self._spend_fn)

    def _spend(self, sid: str) -> dict | None:
        if self._spend_fn is None:
            return None
        try:
            return self._spend_fn(sid)
        except Exception:
            log.exception("spend for session %s could not be computed", sid)
            return None

    async def _session_mcp_specs(self, session: dict) -> dict[str, McpToolSpec]:
        """namespaced -> McpToolSpec for the session's frozen MCP tools.

        The schemas always come from tools_json (frozen at creation). The
        server's own tool name (the name every call is sent by) and its
        hints come from the specs kept since creation. Those live only in
        memory: after a restart, or in a fork, the own name is taken from a
        fresh, COMPLETE listing only when exactly one tool the server lists
        now has this sanitized name, and that tool is offered. Otherwise
        the tool is unresolved (McpToolSpec.unresolved) and its calls are
        refused with the reason: with two namesakes, the one that wins the
        name in the listing would be a guess, and with no listing the
        sanitized name would be one (review round 12, conf3); a listing the
        server cut short cannot show "exactly one" (round 13, conf0); a
        listed tool that cannot be offered has no vetted spec to take its
        hints from (round 13, contested0). An unresolved tool is looked up again
        when the next run starts, in the server's listing as it is then. A
        server's tool list is read once per connection (McpClientManager.
        listing), so while the connection stays up the next run reads the
        same list; it is read again only when Manifold reconnects (review
        round 14: the refusal promised a fresh listing at the next run).
        The refusals say "as read when Manifold connected to it" for that
        reason. What cannot be checked here is that the
        one tool listed now is the tool frozen at creation, not one the
        server renamed in between: the own name is not stored. Its card
        and audit row name the tool that runs, and auto_approve is read
        for that name.

        auto_approved here is the CURRENT config's answer at run start;
        _refresh_auto_approve reads it again before every call, so an
        admin who removes a tool from auto_approve is obeyed at that
        tool's next call (conf7)."""
        sid = session["id"]
        known = {name: spec for name, spec in (self._mcp_specs.get(sid) or {}).items()
                 if spec.unresolved is None}
        frozen = [t for t in json.loads(session["tools_json"] or "[]")
                  if parse_namespaced((t.get("function") or {}).get("name") or "")]
        unresolved: dict[str, str] = {}
        missing: dict[str, list[str]] = {}          # server -> its frozen names to find
        for tool in frozen:
            name = tool["function"]["name"]
            if name not in known:
                missing.setdefault(parse_namespaced(name)[0], []).append(name)
        lost = ("the backend no longer holds the name server {server} gave this tool "
                "(it was restarted, or this session is a fork)")
        for server, names in missing.items():
            listing = None
            if self._mcp is not None:
                try:
                    listing = await _within(self._mcp.listing(server),
                                            MCP_LIST_TIMEOUT_SECONDS)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.info("MCP server %s could not be listed for session %s", server, sid)
            if listing is None:
                for name in names:
                    unresolved[name] = (
                        f"{name} was not called: {lost.format(server=server)}, and "
                        f"{server} could not be listed when this run started to find it "
                        f"again. The next run lists the server again.")
                continue
            by_namespaced = {spec.namespaced: spec for spec in listing.offered}
            # One pass over the listing: sanitized name -> the listed own
            # names that sanitize to it. Comparing every frozen name with
            # every listed name instead was N*M work on the event loop
            # (review round 13, contested1).
            owners_by_namespaced: dict[str, set[str]] = {}
            for own in listing.listed_names:
                owners_by_namespaced.setdefault(namespaced_tool_name(server, own), set()).add(own)
            skip_reasons = {entry["name"]: entry["reason"] for entry in listing.skipped}
            # The listing is the one read when the connection opened, not
            # one read now (review round 14), and the sentences say so.
            as_read = f"{server}'s tool list (as read when Manifold connected to it)"
            for name in names:
                owners = sorted(owners_by_namespaced.get(name, ()))
                live = by_namespaced.get(name)
                if len(owners) > 1:
                    # Conclusive even on a cut listing: two were seen.
                    unresolved[name] = (
                        f"{name} was not called: {lost.format(server=server)}, and "
                        f"{as_read} has more than one tool under this name "
                        f"({', '.join(repr(own) for own in owners)}), so which one this "
                        f"session's tool is cannot be told.")
                elif listing.cut is not None:
                    # The listing stopped early: a namesake (or the frozen
                    # tool itself) may sit past the cut, so neither "exactly
                    # one" nor "none" can be told (review round 13, conf0).
                    # The list is not read again while the connection
                    # lives, so no fresh listing is promised (round 14).
                    unresolved[name] = (
                        f"{name} was not called: {lost.format(server=server)}, and "
                        f"{server}'s tool list was cut when Manifold connected to it "
                        f"({listing.cut}), so whether exactly one listed tool has this "
                        f"name cannot be told. The list is read again only when "
                        f"Manifold reconnects to {server} (for example after its "
                        f"mcp_servers.json entry is edited, after the connection ends, or "
                        f"after a backend restart).")
                elif len(owners) == 1 and live is not None and live.name == owners[0]:
                    known[name] = live
                elif len(owners) == 1:
                    # Listed, but build_tool_specs did not offer it (its
                    # current schema). Still refused: there is no vetted
                    # spec to take its hints from (review round 13, contested0).
                    why = skip_reasons.get(owners[0]) or "it is not offered to the model"
                    unresolved[name] = (
                        f"{name} was not called: {lost.format(server=server)}, and "
                        f"{as_read} has the tool ({owners[0]!r}) but it cannot be "
                        f"offered: {why}.")
                else:
                    unresolved[name] = (f"{name} was not called: {as_read} does not "
                                        f"have this tool.")
        specs: dict[str, McpToolSpec] = {}
        for tool in frozen:
            fn = tool["function"]
            name = fn["name"]
            server, sanitized = parse_namespaced(name)
            live = known.get(name)
            own_name = live.name if live is not None else sanitized   # shown only, never called
            prefix = f"[external tool from MCP server '{server}'] "
            description = fn.get("description") or ""
            if description.startswith(prefix):
                description = description[len(prefix):]
            specs[name] = McpToolSpec(
                server=server, name=own_name, namespaced=name, description=description,
                input_schema=fn.get("parameters") or {"type": "object", "properties": {}},
                hints=dict(live.hints) if live is not None else {},
                auto_approved=live is not None and self._auto_approved(server, own_name),
                unresolved=None if live is not None else unresolved[name])
        self._mcp_specs[sid] = specs
        return specs

    def _auto_approved(self, server: str, tool: str) -> bool:
        if self._mcp is None:
            return False
        cfg = self._mcp.server_config(server)
        return bool(cfg is not None and cfg.valid and cfg.enabled
                    and tool in cfg.auto_approve)

    def _refresh_auto_approve(self, run: _Run) -> None:
        """Owner decision 4 per CALL, not per run (review round 1, conf7):
        re-read each MCP tool's auto_approve from the current config. The
        MCP tools read the flag from their (frozen) spec, so when any flag
        changed the run's registry is rebuilt with updated specs. The
        schemas the model sees are not touched: they come from tools_json."""
        specs = run.ctx.mcp_specs
        if not specs:
            return
        fresh: dict[str, McpToolSpec] = {}
        changed = False
        for name, spec in specs.items():
            # An unresolved tool is never called; its name is only shown.
            live = spec.unresolved is None and self._auto_approved(spec.server, spec.name)
            if live != spec.auto_approved:
                spec = dataclasses.replace(spec, auto_approved=live)
                changed = True
            fresh[name] = spec
        if not changed:
            return
        run.registry = self._registry_for(run.ctx.session, fresh)
        run.ctx = dataclasses.replace(run.ctx, mcp_specs=fresh)
        self._mcp_specs[run.sid] = fresh

    async def _prepare(self, run: _Run, call: ToolCall) -> Prepared:
        """registry.prepare with auto_approve read from the current config.

        A call to a known tool whose arguments were refused for what they
        HOLD (not for their syntax) is answered here, with the reason: the
        registry would call the text "not valid JSON", which 1e999 or a
        long integer is by its grammar. So is valid JSON that is not one
        object ([1, 2], "a.txt", null): it is answered here too (review
        round 7, same class as conf3). Text that is not JSON is left to
        the registry, whatever it holds: validity comes first."""
        raw = call.raw_arguments
        if (call.arguments is None and isinstance(raw, str) and raw
                and run.registry.get(call.name) is not None):
            try:
                ce.loads_arguments(raw)
            except ce.UnholdableArguments as exc:
                return Prepared(call=call, error=(
                    f"invalid arguments for {call.name}: they hold {exc}. The tool "
                    f"was not run. Send the call again with values it can take."))
            except ValueError:
                pass                    # not JSON: the registry says so
            else:
                # Valid JSON, holdable, and still no arguments: so not one
                # object (_parsed_arguments keeps every object).
                return Prepared(call=call, error=(
                    f"invalid arguments for {call.name}: they are JSON but not one JSON "
                    f"object. The tool was not run. Send one JSON object."))
        self._refresh_auto_approve(run)
        return await run.registry.prepare(call, self._batch_ctx(run))

    def _gate_publish(self, run: _Run, sid: str, kind: str, data: dict) -> int:
        if kind == "approval_requested":
            run.approval_ids[data.get("call_id")] = data.get("approval_id")
        return self.events.publish(sid, kind, data)

    def _gate_status(self, run: _Run, sid: str, status: str) -> None:
        if self.db.set_harness_status(sid, status, None, only_if=BUSY_STATUSES,
                                      run_seq=run.run_seq):
            self.events.publish(sid, "session_status", {"status": status, "reason": None})

    def _set_terminal(self, run: _Run, status: str, reason: str | None) -> bool:
        ok = self.db.set_harness_status(run.sid, status, reason, only_if=BUSY_STATUSES,
                                        run_seq=run.run_seq)
        if ok:
            self._came_to_rest(run.sid, status, reason,
                               None if run.began is None else self._clock() - run.began)
        return ok

    def _came_to_rest(self, sid: str, status: str, reason: str | None,
                      seconds: float | None = None) -> None:
        self.events.publish(sid, "session_status", {"status": status, "reason": reason})
        self._ring(sid, status, reason, seconds)

    def _ring(self, sid: str, status: str, reason: str | None,
              seconds: float | None = None) -> None:
        """Whoever gave an agent work and went away hears when it is over, or when it
        needs them (Phase 591). A helper answers to its session, and a run of a
        comparison to the comparison."""
        said = stops.bell(sid, status, reason, seconds)
        if said is None or self.db.get_harness_subagent(sid) or self.db.compares_models(sid):
            return
        title, body = said
        launches = launches_of(self.db, budgets.with_helpers(self.db, sid))
        works_on = (self.db.get_harness_session(sid) or {}).get("instance_id")
        if works_on and all(row["lambda_instance_id"] != works_on for row in launches):
            launches.append(self.db.find_launch_by_instance(works_on))
        on = on_now(launches)
        self.say(title + machines_on(on),
                 f"{body} Still on: {named(on)}." if on else body, ref=sid)

    def say(self, title: str, body: str, *, ref: str) -> None:
        self._notifier.notify("session_stopped", title, body, ref=ref)

    def _pause(self, run: _Run, reason: str) -> None:
        self._set_terminal(run, "paused", reason)

    def _pause_full(self, run: _Run, why: str) -> None:
        """Paused because what must be kept does not fit the model."""
        self.db.update_harness_session(run.sid, last_error=why)
        self._pause(run, "context_exhausted")

    def _fail(self, run: _Run, message: str, *, reason: str = "model_error") -> None:
        # The message quotes the model server's own words, which can hold a
        # lone surrogate (an unpaired escape in its error body); stored
        # as is, it failed the run as an internal error instead (round 4).
        message = ce.storable_text(message)
        self.db.update_harness_session(run.sid, last_error=message[:2000])
        self.events.publish(run.sid, "error", {"message": message[:2000]})
        self._set_terminal(run, "failed", reason)

    def _window(self, session: dict) -> int:
        return session.get("context_window") or self.hs.default_context_window

    async def _ask_the_engine(self, run: _Run, session: dict, attempt) -> bool:
        """Whether the session's window is another one now, because the engine
        said what it gives the model (see loaded_window). Asked before the first
        request of each run: a session that paused for it goes on once the
        number was raised there."""
        ask = getattr(attempt.client, "loaded_window", None)
        if run.window_asked:
            return False
        run.window_asked = True
        if attempt.kind != "local" or ask is None:
            return False
        said = await ask(attempt.upstream_model)
        window = said and said.tokens
        known, source = session.get("context_window"), session.get("context_window_source")
        if window is None or (source == "request" and known and known <= window):
            return False
        run.raise_window = said.raise_it
        if (known, source) == (window, "server"):
            return False
        self.db.update_harness_session(run.sid, context_window=window,
                                       context_window_source="server")
        return True

    async def _window_was_raised(self, run: _Run, session: dict) -> bool:
        """_ask_the_engine before a summary or a pause for which the number of an
        earlier run, or a guess, is the reason."""
        if run.window_asked or session.get("context_window_source") == "request":
            return False
        try:
            plan = await self.gateway.plan(session["model_ref"],
                                           principal=session.get("created_by"))
        except RouteError:
            return False
        return bool(plan.attempts) and await self._ask_the_engine(run, session, plan.attempts[0])

    def _context(self, session: dict, turns: list[dict]) -> tuple[int, bool]:
        """context_engine.context_tokens with the last call's numbers taken
        from the newest assistant turn (the call it answered covered every
        turn before it)."""
        active = ce.active_turns(turns)
        last = next((t for t in reversed(active) if t["role"] == "assistant"), None)
        completion = through = None
        if last is not None:
            through = last["step_index"] - 1
            usage = last.get("usage")
            # The server counted the reply it generated. When its arguments
            # are replayed shortened (conf11), that count is not what the
            # next request holds: estimate the stored turn instead.
            if isinstance(usage, dict) and not last["meta"].get("original_arguments"):
                completion = usage.get("completion_tokens")
        return ce.context_tokens(session, turns, last_completion_tokens=completion,
                                 last_call_through_step=through,
                                 replay_reasoning=self._replay_reasoning.get(session["id"], True))

    async def _loop(self, run: _Run) -> None:
        sid = run.sid
        while True:
            # Before each step, and before any of the pauses below: a run
            # asked to stop ends as asked (paused or cancelled by the user),
            # not on a limit it happened to reach next.
            self._stop_if_asked(sid)
            if self._consume_inbox(sid):
                run.loop_guard.reset()     # the model has something new to go on
            session = self._session_or_404(sid)
            turns = self.db.list_harness_turns(sid)
            active = ce.active_turns(turns)
            newest = active[-1] if active else None
            if newest is None or (newest["role"] == "assistant"
                                  and not newest.get("tool_calls")
                                  and not newest["meta"].get("interrupted")):
                # Nothing for the model to answer.
                if self._finish_if_idle(run):
                    return
                continue
            # Every model call (a summary too) is made in the creator's name:
            # a key revoked during the run stops it here, before the next
            # call (review round 15, contested1).
            problem = principal_problem(self.db, session.get("created_by"))
            if problem is not None:
                self._audit_access_refused(session, actor="harness", at="model_call",
                                           check="principal", reason=problem,
                                           by=session.get("created_by"))
                self._pause_for_access(sid, run.run_seq, problem)
                return
            if self._budget_reached(run):
                return
            if session["steps_this_run"] >= self._max_steps_for(sid):
                self._pause(run, "step_limit_reached")
                return
            if self._stuck_on_one_call(run):
                return
            window = self._window(session)
            tokens, exact = self._context(session, turns)
            full = (tokens + ce.MIN_OUTPUT_TOKENS > window
                    or ce.should_compact(tokens, window, self.hs.compact_threshold))
            if full and await self._window_was_raised(run, session):
                continue
            if run.force_compact or ce.should_compact(tokens, window, self.hs.compact_threshold):
                cause = run.compact_cause or "threshold"
                run.force_compact, run.compact_cause = False, None
                if await self._compact(run, session, turns, tokens=tokens, window=window,
                                       cause=cause):
                    session = self._session_or_404(sid)
                    turns = self.db.list_harness_turns(sid)
                    window = self._window(session)
                    tokens, exact = self._context(session, turns)
                    # The summary was itself a model call and counts against
                    # the token budget: the cap is checked again before the
                    # next call (DESIGN 8.4), not only before the summary.
                    if self._budget_reached(run):
                        return
                elif cause == OVERFLOW_CAUSE:
                    # The server said the request does not fit and nothing
                    # could be summarized: sending it again would fail again.
                    self._pause_full(run, REFUSED_AS_TOO_LONG)
                    return
            if tokens + ce.MIN_OUTPUT_TOKENS > window:
                why = (f"The model reads at most {window:,} tokens, and what this session "
                       f"has to send is about {tokens:,}, before the model writes a word.")
                why += _large_server(session, window)
                if run.raise_window:
                    why += f" {run.raise_window}, and resume this session."
                self._pause_full(run, why)
                return
            await self._attach_reminder(run, session, turns, tokens=tokens, exact=exact)
            outcome = await self._model_turn(run)
            if outcome == "stop":
                return
            if outcome == "final":
                if self._finish_if_idle(run):
                    return

    def _finish_if_idle(self, run: _Run) -> bool:
        """Complete the run unless a message is waiting. Synchronous: the
        inbox check, the status write and (in _run's finally) the task pop
        happen with no await between them."""
        if self.db.pending_harness_inbox(run.sid) > 0:
            return False
        # A run asked to stop ends paused or cancelled, as asked, not
        # `completed` (its cancel was lost on the way: _stop_if_asked).
        self._stop_if_asked(run.sid)
        self._set_terminal(run, "completed", None)
        self._auto_seal_capsule(run.sid)
        return True

    def _consume_inbox(self, sid: str) -> bool:
        """Take every queued message as ONE user turn (DESIGN 20.10). True
        when there was one.

        A take made only of Manifold's notes (a rollback note, a finished
        rollback's result) is marked meta.inbox_note: it is not the user's
        message, so compaction never pins it as "the user's current
        request" in place of the user's real instruction (review round 3,
        conf14). A take holding any message of the user's is the user's."""
        rows = self.db.take_harness_inbox(sid)
        if not rows:
            return False
        parts = [("[note] " + r["content"]) if r["kind"] == "note" else r["content"]
                 for r in rows]
        ids = [r["id"] for r in rows]
        meta: dict = {"inbox_ids": ids}
        if all(r["kind"] == "note" for r in rows):
            meta[ce.INBOX_NOTE_KEY] = True
        turn = self.db.add_harness_turn(sid, "user", content="\n\n".join(parts),
                                        meta=meta)
        self.events.publish(sid, "steer_consumed",
                            {"inbox_ids": ids, "step_index": turn["step_index"]})
        return True

    def _stuck_on_one_call(self, run: _Run) -> bool:
        """Pause when the model keeps sending one failing call
        (loop_guard.py): asking it again would most likely buy the same
        answer. A person can resume (the count starts over), or say what to
        do instead."""
        repeat = run.loop_guard.repeat
        limit = self.hs.max_repeated_failures
        if repeat is None or not limit or repeat.failures < limit:
            return False
        self.db.update_harness_session(run.sid, last_error=ce.storable_text(
            f"The model sent the same {repeat.tool} call {repeat.failures} times and it "
            f"failed every time, with nothing changed in between.")[:2000])
        self._pause(run, "repeated_failure")
        return True

    def _budget_reached(self, run: _Run) -> bool:
        """DESIGN 8.4: pause before a model call once a cap is reached. A
        cap covers the session's helpers too, so a helper stops at its
        coordinator's as well as at its own (budgets.py, phase 134).
        last_error says whose it was."""
        used_up = budgets.reached(self.db, self._spend, run.sid)
        if used_up is None:
            return False
        self.db.update_harness_session(run.sid, last_error=used_up.sentence(run.sid))
        self._pause(run, used_up.reason)
        return True

    # -- the reminder (DESIGN 4.3) ------------------------------------------------------

    async def _attach_reminder(self, run: _Run, session: dict, turns: list[dict], *,
                               tokens: int, exact: bool) -> None:
        if not ce.needs_reminder(turns):
            return
        newest = max(turns, key=lambda t: t["step_index"])
        git_delta, since = await self._git_delta(run)
        # A budget covers the helpers, so the figures beside it do too.
        with_helpers = len(budgets.with_helpers(self.db, run.sid)) > 1
        tokens_used, estimated = budgets.tokens_used(self.db, run.sid)
        spend = (budgets.spend(self.db, self._spend, run.sid)
                 if self._spend_fn is not None else None)
        if (spend is not None and not spend.get("launches")
                and session.get("spend_limit_usd") is None):
            spend = None
        text = prompts.build_reminder(
            step=session["steps_this_run"] + 1, max_steps=self._max_steps_for(run.sid),
            git_delta=git_delta, git_delta_since=since,
            tokens_used=tokens_used, tokens_estimated=estimated,
            with_helpers=with_helpers,
            token_budget=session.get("token_budget"),
            context_tokens=tokens if session.get("context_window") else None,
            context_window=session.get("context_window"), context_exact=exact,
            spend_usd=spend.get("spend_usd") if spend else None,
            spend_usd_upper=spend.get("spend_usd_upper") if spend else None,
            spend_limit_usd=session.get("spend_limit_usd"),
            repeat=run.loop_guard.repeat,
            max_repeated_failures=self.hs.max_repeated_failures)
        # Stored once and repeated in every later request (the prefix rule),
        # so it must be storable AND sendable; a lone surrogate here used to
        # stop every request of the session for good (review round 4, conf9).
        self.db.update_harness_turn_meta(newest["id"], {"reminder": ce.display_text(text)})

    async def _git_delta(self, run: _Run) -> tuple[list[str] | None, str]:
        """Git changes since the session's last checkpoint (or the last
        commit before any). None when there is no git or it failed.

        Git prints names as bytes, and one that is not UTF-8 is decoded
        with surrogateescape. Each name is listed the way git itself lists
        an unusual name (ce.display_name: in double quotes, the byte
        written "\\xe9", a backslash doubled), so the reminder can be
        stored and sent (review round 4, conf9) and two different names
        never read the same, not even a name that really contains the
        characters "\\xe9" (round 5, conf14)."""
        if not run.checkpoints_available:
            return None, "the last checkpoint"
        rows = self.db.list_harness_checkpoints(run.sid)
        try:
            if rows:
                changes = await _within(
                    changes_since(run.adapter, rows[-1]["commit_sha"], seen=run.seen_files,
                                  max_file_bytes=self.hs.checkpoint_max_file_bytes),
                    GIT_DELTA_TIMEOUT_SECONDS)
                return ([f"{c['status']} {ce.display_name(c['path'])}" for c in changes],
                        "the last checkpoint")
            status = await _within(git_status(run.adapter), GIT_DELTA_TIMEOUT_SECONDS)
            return ([f"{e['xy']} {ce.display_name(e['path'])}" for e in status["entries"]],
                    "the last commit")
        except asyncio.CancelledError:
            raise
        except Exception:
            log.info("git delta for session %s unavailable", run.sid, exc_info=True)
            return None, "the last checkpoint"

    # -- one model call (DESIGN 11.3 + 20.7 + 20.9) --------------------------------------

    async def _model_turn(self, run: _Run) -> str:
        """Call the model once (with the sanctioned retries), persist the
        reply, then repair, finish or run its tools. Returns "continue",
        "final" (no tool calls) or "stop" (the run already wrote its
        status)."""
        sid = run.sid
        patience = Patience()
        while True:
            session = self._session_or_404(sid)
            turns = self.db.list_harness_turns(sid)
            try:
                reply = await self._call_model(run, session, turns)
            except _WindowChanged:
                return "continue"       # the loop looks again whether it fits
            except (RouteError, ModelClientError) as raw_exc:
                exc = (raw_exc if isinstance(raw_exc, RouteError)
                       else route_error_from_upstream(raw_exc))
                failed = "model call failed"
                if run.deep_model and exc.code == "context_length_exceeded":
                    # Nothing is summarized for a model that takes one turn.
                    self._back_to_own_model(run, session, exc)
                    return "continue"
                if exc.code == "context_length_exceeded":
                    if run.overflow_retried:
                        self._pause_full(run, REFUSED_AS_TOO_LONG)
                        return "stop"
                    # Compact and retry once, through the loop: it compacts,
                    # checks the budget and the fit, and attaches the
                    # reminder exactly as before any other request. The
                    # retry used to skip the loop and went out with no
                    # <harness_status>, which its turn can never get later
                    # (review round 10, conf4).
                    run.overflow_retried = True
                    run.force_compact = True
                    run.compact_cause = OVERFLOW_CAUSE
                    return "continue"
                if (session["tool_mode"] == "native" and not run.deep_model
                        and tools_unsupported(exc)
                        and not _has_answered(session, turns)):
                    self._switch_to_fallback(run, session, exc.message)
                    continue
            else:
                # The server answered: a later overflow gets its own retry.
                run.overflow_retried = False
                if reply.error is None:
                    return await self._after_reply(run, reply)
                failed = "model stream failed"
                exc = RouteError(502, reply.error, "upstream_error",
                                 lost=reply.broke_off)
            wait = patience.wait_after(exc)
            if wait is None and run.deep_model:
                self._back_to_own_model(run, session, exc)
                return "continue"
            if wait is None:
                again = (f" (asked again {patience.tries} "
                         f"time{'' if patience.tries == 1 else 's'})"
                         if patience.tries else "")
                self._fail(run, f"{failed}: {exc.message}{again}")
                return "stop"
            # A retry is a model call too (DESIGN 8.4): a failed attempt the
            # server began answering was counted, so the cap is checked before
            # another goes out.
            if self._budget_reached(run):
                return "stop"
            self.events.publish(sid, "model_retry", {
                "attempt": patience.tries, "wait_seconds": wait, "code": exc.code,
                "message": exc.message[:500]})
            await self._sleep(wait)

    def _back_to_own_model(self, run: _Run, session: dict, exc: RouteError) -> None:
        """The deeper model gave no answer, so the session goes on with its
        own and is told why. The switch used to stay on: the run failed, and
        so did every later message, until somebody took the policy away."""
        from app.harness.escalation import commit_escalation
        sid, deep, own = run.sid, run.deep_model, session["model_ref"]
        if run.deep_asked:
            commit_escalation(self.db, sid)     # it may have been paid for
        else:
            self.db.update_harness_tier_policy(sid, next_turn_escalated=False,
                                               pending_reason=None)
        run.deep_model = None
        why = exc.message[:500]
        self.events.publish(sid, "tier_escalation_failed", {
            "fast_model": own, "deep_model": deep, "message": why})
        detail: dict = {"session": sid, "ok": False, "asked": run.deep_asked}
        if session["workspace_kind"] != "local":
            detail.update(deep_model=deep, error=why)
        self.db.record_audit(session.get("created_by") or "harness",
                             "harness_tier_escalate", json.dumps(detail, sort_keys=True))
        inbox_id = self.db.add_harness_inbox(
            sid, ce.display_text(f"[The deeper model {deep} did not take this turn: {why} "
                                 f"{own} goes on.]"),
            kind="note", created_by=session.get("created_by"))
        self.events.publish(sid, "steer_queued", {"inbox_id": inbox_id, "kind": "note"})

    async def _call_model(self, run: _Run, session: dict, turns: list[dict]) -> _Reply:
        """Build the request from stored rows, stream the reply, emit its
        deltas. Raises RouteError for the caller's retry rules."""
        from app.harness.escalation import peek_turn_tier

        sid = run.sid
        self._stop_if_asked(sid)        # no model request after a stop
        chosen_model, tier, esc_reason, _policy = peek_turn_tier(
            self.db, sid, session["model_ref"])
        run.deep_model = chosen_model if tier == "deep" else None
        run.deep_asked = False
        plan = await self.gateway.plan(chosen_model,
                                       affinity=affinity_key({}, explicit=sid),
                                       principal=session.get("created_by"))
        run.deep_asked = tier == "deep"
        attempt = plan.attempts[0] if plan.attempts else None
        # Not for a turn that a larger model takes over: the window is this one's.
        if (attempt is not None and chosen_model == session["model_ref"]
                and await self._ask_the_engine(run, session, attempt)):
            raise _WindowChanged
        replay = attempt is not None and attempt.kind in REPLAY_REASONING_KINDS
        self._replay_reasoning[sid] = replay
        messages = ce.build_messages(session, turns, replay_reasoning=replay)
        tokens, _ = self._context(session, turns)
        max_tokens = ce.max_tokens_for_call(session["max_output_tokens"],
                                            session.get("context_window"), tokens)
        payload = ce.request_payload(session, messages, max_tokens=max_tokens)
        if tier == "deep":
            payload["model"] = chosen_model

        def sent_limit() -> int:
            # The limit the model server received. When it refuses a request
            # whose prompt fits but prompt + max_tokens does not, the gateway
            # resends it with a smaller max_tokens and records that number
            # in the plan. The requested number, stored and told to the
            # model as the limit a cut reply hit, was several times too
            # large (review round 11, conf0).
            clamped = plan.clamped_max_tokens
            return clamped if clamped is not None else max_tokens
        step = (turns[-1]["step_index"] + 1) if turns else 0
        seed = f"{sid}:{step}"
        if session["tool_mode"] == "fallback":
            options = MiddlewareOptions(declared_tools=run.registry.declared(),
                                        tools_allowed=True, split_think=True,
                                        repair_tools=True, id_seed=seed)
        else:
            options = MiddlewareOptions.for_chat_payload(payload, id_seed=seed)
        normalizer = ChatStreamNormalizer(options)
        if tier == "deep":
            self.events.publish(sid, "tier_escalated", {
                "step_index": step,
                "fast_model": session["model_ref"],
                "deep_model": chosen_model,
                "reason": esc_reason,
            })
        turn_event: dict = {
            "step_index": step, "model_ref": chosen_model,
            "prefix_epoch": session["prefix_epoch"], "replay_reasoning": replay,
            "tool_mode": session["tool_mode"], "messages": len(messages),
            "system_hash": ce.message_hash(messages[0]),
        }
        if tier is not None:
            turn_event["tier"] = tier
        self.events.publish(sid, "turn_started", turn_event)

        run.partial_content, run.partial_reasoning = [], []
        run.generated_bytes = 0
        run.normalizer = normalizer
        run.stream_payload = payload
        run.stream_label = attempt.label if attempt is not None else None
        run.streaming = True
        raw: list[str] = []
        calls: list = []
        finish: Finish | None = None
        error: str | None = None
        started = self._clock()
        # Whether the model server began answering (a first stream event
        # came). A request that fails after that was read and generated
        # against, so it is counted; one refused before it is not.
        answered = False

        def count_failed() -> None:
            # The request failed after the server began answering: no usage
            # will come, so the prompt and what was streamed are estimated,
            # as for an interrupted reply. Before a retry or the failure, so
            # the token budget sees it (review round 12, conf4). What was
            # streamed is read from the raw stream, so the arguments of a
            # call not yet finished count too (round 17, conf0).
            if answered:
                self._account_unfinished(run, payload, run.generated_bytes)

        thought, said = Circles(IN_THOUGHT), Circles(IN_ANSWER)
        circles = False

        def handle(item) -> None:
            nonlocal finish, error, circles
            if isinstance(item, ReasoningDelta):
                run.partial_reasoning.append(item.text)
                self.events.delta(sid, "reasoning_delta", item.text)
                circles = thought.add(item.text) or circles
            elif isinstance(item, TextDelta):
                run.partial_content.append(item.text)
                self.events.delta(sid, "text_delta", item.text)
                circles = said.add(item.text) or circles
            elif isinstance(item, ToolCallEvent):
                calls.append(item.call)
            elif isinstance(item, Finish):
                finish = item
            elif isinstance(item, StreamError):
                error = item.message

        limit = reply_stream_limit(max_tokens)
        read = 0
        over = False
        stream = self.gateway.chat_stream(plan, payload)
        try:
            async for event_text in stream:
                answered = True
                read += len(event_text)
                if read > limit:
                    # Stop before this event: nothing past the bound is
                    # held. Closing the stream ends the upstream request.
                    over = True
                    break
                content, generated = _raw_parts(event_text)
                raw.append(content)
                run.generated_bytes += len(generated.encode("utf-8", "surrogatepass"))
                for item in _feed(normalizer, event_text):
                    handle(item)
                if circles:
                    break
            if over or circles:
                await _close_stream(stream)
        except asyncio.CancelledError:
            raise       # the partial is kept by the cancel path
        except RecursionError:
            # The gateway parsed a chunk nested too deeply for Python's JSON
            # decoder (the real Gateway reads a stream's first event itself)
            # and the stream is over. The model server sent something
            # unreadable: a model error that says so, never "internal
            # error" (review round 3, conf9).
            run.streaming = False
            run.normalizer = None
            count_failed()
            error = ("the model server sent a stream chunk nested too deeply to "
                     "read, and the stream ended")
            return _Reply(
                content="", reasoning="", calls=[], finish=None, error=error,
                raw_content="", dropped_calls=0, repairs=0,
                latency_ms=int((self._clock() - started) * 1000), payload=payload,
                step=step, label=run.stream_label, replay_reasoning=replay,
                max_tokens=sent_limit(), requested_max_tokens=max_tokens,
                generated_bytes=run.generated_bytes)
        except BaseException as exc:
            # A failed attempt's text is not a reply; a retry starts afresh
            # and a later cancel must not keep this text as one.
            run.streaming = False
            run.normalizer = None
            if isinstance(exc, Exception):
                count_failed()
            raise
        if over:
            return self._reply_over_limit(run, payload, limit=limit, step=step,
                                          started=started, replay=replay,
                                          sent=sent_limit(), requested=max_tokens)
        if circles:
            # What the middleware still holds is more of the same, or a call
            # that nobody can tell was meant.
            run.normalizer = None
            calls, finish, error = [], None, None
        else:
            for item in normalizer.finish():
                handle(item)
        run.streaming = False
        if error is not None:
            # The stream itself said it failed: the caller does not get to
            # _after_reply, so the request is counted here.
            count_failed()
        return _Reply(
            content=said.without("".join(run.partial_content)),
            reasoning=thought.without("".join(run.partial_reasoning)),
            calls=calls, finish=finish, error=error, broke_off=error is not None,
            circles=circles,
            raw_content="".join(raw),
            dropped_calls=normalizer.dropped_calls, repairs=normalizer.repairs,
            latency_ms=int((self._clock() - started) * 1000), payload=payload, step=step,
            label=run.stream_label, replay_reasoning=replay,
            max_tokens=sent_limit(), requested_max_tokens=max_tokens,
            generated_bytes=run.generated_bytes,
            tier=tier,
            escalated_model=chosen_model if tier == "deep" else None,
            escalation_reason=esc_reason)

    def _reply_over_limit(self, run: _Run, payload: dict, *, limit: int,
                          step: int, started: float, replay: bool, sent: int,
                          requested: int) -> _Reply:
        """A reply whose stream passed its bound (reply_stream_limit). What
        was read is kept as an assistant turn marked `reply_size_limit`,
        with no tool calls, and counted (estimated, as no usage came: the
        prompt and everything the stream generated up to the bound, the
        arguments of every call included, finished or not). None of its
        calls run, and the reply comes back as a stream error, so the run
        fails with this reason: a server that ignored max_tokens once is
        not asked again in a loop."""
        kept = self._keep_partial(run, {"reply_size_limit": limit})
        what = ("the text read up to it is kept as the session's last reply"
                if kept else "nothing of it was kept")
        error = (f"the reply passed Manifold's bound of {limit} characters for one "
                 f"streamed reply (the request carried max_tokens {sent}), so reading "
                 f"stopped there; {what}, and none of its tool calls were run")
        return _Reply(
            content="", reasoning="", calls=[], finish=None, error=error,
            raw_content="", dropped_calls=0, repairs=0,
            latency_ms=int((self._clock() - started) * 1000), payload=payload,
            step=step, label=run.stream_label, replay_reasoning=replay,
            max_tokens=sent, requested_max_tokens=requested,
            generated_bytes=run.generated_bytes)

    def _switch_to_fallback(self, run: _Run, session: dict, server_message: str) -> None:
        """The one sanctioned rewrite of messages[0] during a run (DESIGN
        11.3): before the session's model has answered, its server said it
        has no native tool calling. The frozen prompt gains exactly the two sections
        build_system_prompt adds in fallback mode (so the result equals a
        prompt built in fallback mode from the start); tools_json stays as
        it was (fallback requests never send it)."""
        tools = json.loads(session["tools_json"] or "[]")
        prompt = prompts.with_tool_protocol(session["system_prompt"], tools)
        # The server's own words: storable, like any text a server wrote.
        reason = ce.storable_text(
            f"switched after the server refused native tools: {server_message[:300]}")
        self.db.update_harness_session(
            run.sid, system_prompt=prompt, tool_mode="fallback", tool_mode_reason=reason,
            system_prompt_hash=system_prompt_hash(prompt, session["tools_json"]),
            prefix_epoch=session["prefix_epoch"] + 1)
        self.events.publish(run.sid, "tool_mode_switched",
                            {"from": "native", "to": "fallback", "reason": reason})
        audit_writer(self.db, by=session.get("created_by"))(
            "harness_tool_mode_switched", {"session": run.sid, "from": "native",
                                           "to": "fallback"})

    async def _after_reply(self, run: _Run, reply: _Reply) -> str:
        sid = run.sid
        session = self._session_or_404(sid)
        # Small models copy the status block of the newest turn, or write the
        # next one themselves, which kept the call before it from running.
        reply.content = ce.without_reminders(reply.content or "")
        if not reply.reasoning:
            # A call that the model only considered is none, and its thought is
            # not its answer (Phase 377).
            thought, reply.content = ce.unopened_thought(reply.content)
            if thought is not None:
                reply.reasoning = thought
                reply.raw_content = ce.unopened_thought(reply.raw_content)[1]
        stray, text_calls = self._take_text_calls(run, reply)
        calls, synthesized = self._stored_calls(sid, reply)
        finish = reply.finish
        usage = finish.usage if finish is not None else None
        # The server's usage object is its own JSON, kept for the record but
        # not trusted to be storable: a NaN in it (a "tps" field) made the
        # session view and the event feed answer 500 for good, and a field
        # nested 600 deep failed the run (review round 5, conf10 / conf11).
        # Shown, never altered into another number: NaN becomes the text
        # "nan". The counts the runtime USES are read separately, through
        # ce.reported_count (see _account).
        raw_usage = ce.storable_value(finish.raw_usage) if finish is not None else None
        meta: dict = {"finish_reason": finish.finish_reason if finish else None,
                      "prefix_epoch": session["prefix_epoch"],
                      "replay_reasoning": reply.replay_reasoning,
                      "max_tokens": reply.max_tokens}
        if reply.requested_max_tokens != reply.max_tokens:
            # The gateway lowered the request's limit to fit the server's
            # window; what the harness asked for is kept beside it (conf0).
            meta["requested_max_tokens"] = reply.requested_max_tokens
        if reply.label:
            meta["model"] = reply.label
        if reply.tier is not None:
            meta["tier"] = reply.tier
        if reply.tier == "deep":
            from app.harness.escalation import commit_escalation
            meta["escalated_model"] = reply.escalated_model
            if reply.escalation_reason:
                meta["escalation_reason"] = reply.escalation_reason
            updated = commit_escalation(self.db, sid)
            esc_audit: dict = {
                "session": sid,
                "step_index": reply.step,
                "escalations_used": updated["escalations_used"] if updated else None,
            }
            if session["workspace_kind"] != "local":
                esc_audit["deep_model"] = reply.escalated_model
                esc_audit["reason"] = (reply.escalation_reason or "")[:200]
            self.db.record_audit(
                session.get("created_by") or "harness",
                "harness_tier_escalate",
                json.dumps(esc_audit, sort_keys=True),
            )
        if reply.circles:
            meta["circles"] = True
        if synthesized:
            meta["synthesized_ids"] = True
        leaked = sum(1 for c in reply.calls if c.leaked)
        if text_calls:
            meta[TEXT_CALLS_KEY] = text_calls
        elif leaked:
            meta["leaked_calls"] = leaked
        if reply.repairs:
            meta["repairs"] = reply.repairs
        if reply.dropped_calls:
            meta["dropped_calls"] = reply.dropped_calls
        # Oversized arguments are replayed as a shortened copy, decided now
        # and stored, so every later request sends the same bytes (conf11).
        # The call runs with the original, which the row keeps in meta.
        generated = [dict(c) for c in calls]
        originals: dict[str, str] = {}
        for stored in calls:
            shorter = replay_arguments(stored["arguments"], self._over_spill)
            if shorter is not None:
                originals[stored["id"]] = stored["arguments"]
                stored["arguments"] = shorter
        if originals:
            meta["original_arguments"] = originals
        # What the server wants back with a call (Gemini's signature). Beside
        # the calls and not in them: it is long, and no reader needs it.
        extras = {row["id"]: ce.storable_value(call.extra_content)
                  for row, call in zip(calls, reply.calls) if call.extra_content}
        if extras:
            meta["call_extras"] = extras
        turn = self.db.add_harness_turn(
            sid, "assistant", content=ce.storable_text(reply.content) or None,
            reasoning_content=ce.storable_text(reply.reasoning) or None,
            tool_calls=calls or None, usage=raw_usage,
            latency_ms=reply.latency_ms,
            cached_tokens=ce.reported_count(usage.cached_tokens) if usage else None,
            meta=meta)
        self.events.publish(sid, "assistant_turn", {
            "step_index": turn["step_index"], "content": turn["content"],
            "reasoning_content": turn["reasoning_content"], "tool_calls": calls,
            "usage": turn["usage"], "cached_tokens": turn["cached_tokens"],
            "latency_ms": reply.latency_ms})
        self.events.end_turn(sid)
        self._account(run, session, reply, generated)

        if calls and reply.dropped_calls:
            # The reply reached its output token limit inside its last tool
            # call, and the middleware dropped that call. None of the
            # reply's calls is run: each is answered "not run" with the
            # reason, so the model reads why in its next request, and
            # nothing from this reply changes the workspace. In native mode
            # the dropped call used to vanish while the others ran, and the
            # model was never told (review round 10, conf3). Like any call
            # answered with an error, this is bounded by the step limit.
            # A reply cut at its token limit whose calls were all complete
            # (nothing dropped) runs them: it is not this case.
            run.repairs_in_row = 0
            await self._answer_cut_reply(run, turn, reply)
            return "continue"
        if not calls:
            return self._answer_without_calls(run, session, reply, stray)
        run.repairs_in_row = 0
        await self._execute_batch(run, turn)
        if run.revoked is not None:
            # A call was refused because access was revoked mid-run: the
            # model is not asked again; the session waits for an admin.
            self._pause_for_access(run.sid, run.run_seq, run.revoked)
            return "stop"
        return "continue"

    def _answer_without_calls(self, run: _Run, session: dict, reply: _Reply,
                              stray: StrayCalls | None) -> str:
        """What follows a reply Manifold took no call from. Usually it is the
        final answer. When it tried to call a tool (DESIGN 20.9; the same in
        both tool modes), held nothing at all, was cut off (Phase 334) or was
        stopped because it went round in circles (Phase 371), the
        model is told so and asked again, at most MAX_FALLBACK_REPAIRS times
        in a row. Then the run pauses: it used to end "completed", with the
        work not done."""
        native = session["tool_mode"] == "native"
        cut_off = _cut_at_token_limit(reply)
        reason = self._repair_reason(run, reply, native=native)
        # What the pause says when it keeps doing so, and which pause it is.
        what, pause = ("seem to hold a tool call, and none of them could be run",
                       "tool_call_not_run")
        if reply.circles:
            marker = "circles"
            what, pause = "had no usable answer", "no_answer"
            reason = "it went on with the same words over and over, so Manifold stopped it"
            message = prompts.CIRCLES_MESSAGE
        elif reason is not None:
            if native:
                # Native mode is not taught the text format: it is told only
                # what happened; the reason stays in meta (conf5).
                marker = "native_repair"
                message = prompts.native_repair_message(cut_off=cut_off,
                                                        max_tokens=reply.max_tokens)
            else:
                marker, message = "fallback_repair", prompts.fallback_repair_message(reason)
        elif stray is not None and not self._reports_edits(run, stray):
            marker = "text_call"
            reason = stray.problem or "a tool call written as text"
            if cut_off and stray.problem not in (TEXT_AFTER, TEXT_BETWEEN):
                message = prompts.native_repair_message(cut_off=True, max_tokens=reply.max_tokens)
            else:
                # Nothing after a call that cannot be read is looked at, so it
                # is the last one named.
                unreadable = ({} if stray.problem in (None, TEXT_AFTER, TEXT_BETWEEN) else
                              {name: schema for name, schema in run.registry.declared().items()
                               if name == stray.tools[-1]})
                message = prompts.text_call_message(stray.tools, stray.problem, native=native,
                                                    unreadable=unreadable)
        elif not reply.content.strip():
            # Neither an answer nor a call: a small model that stopped at
            # once, or one whose thinking took the whole output limit.
            marker = "empty_reply"
            what, pause = "held no answer and no tool call", "no_answer"
            reason = (f"it reached its limit of {reply.max_tokens} output tokens first"
                      if cut_off else "it was empty")
            message = prompts.empty_reply_message(cut_off=cut_off, max_tokens=reply.max_tokens)
        elif cut_off:
            # Half an answer, often one that was about to call a tool.
            marker = "cut_answer"
            what, pause = "were not finished", "no_answer"
            reason = f"it was cut off at a token limit ({reply.max_tokens} output tokens at most)"
            message = prompts.cut_answer_message(reply.max_tokens)
        else:
            run.repairs_in_row = 0
            return "final"
        if run.repairs_in_row >= MAX_FALLBACK_REPAIRS:
            self.db.update_harness_session(run.sid, last_error=ce.storable_text(
                f"The model's last {run.repairs_in_row + 1} replies {what}. "
                f"The last one: {reason}.")[:2000])
            self._pause(run, pause)
            return "stop"
        run.repairs_in_row += 1
        self.db.add_harness_turn(run.sid, "user", content=ce.storable_text(message),
                                 meta={"synthetic": marker, "reason": ce.storable_text(reason)})
        return "continue"

    def _reports_edits(self, run: _Run, stray: StrayCalls) -> bool:
        """Whether the reply only tells of edits this session has made: it
        has words of its own, and every call in it is an edit that worked.
        Nobody needs the same edit twice, and writing a file's old content
        again could undo a later fix. A read or a command does not count:
        running the tests again after a fix is normal."""
        if not stray.before.strip() and stray.problem not in (TEXT_AFTER, TEXT_BETWEEN):
            return False                     # the reply is nothing but the call
        if len(stray.calls) != len(stray.tools):
            return False                     # one of them could not be read
        turns = self.db.list_harness_turns(run.sid)
        worked = {turn["tool_call_id"] for turn in turns
                  if turn["role"] == "tool" and turn["meta"].get("ok")}
        made = []
        for turn in turns:
            for call in turn.get("tool_calls") or []:
                if call["name"] in ce.FILE_WRITE_TOOLS and call["id"] in worked:
                    try:
                        made.append((call["name"], json.loads(call["arguments"])))
                    except ValueError:
                        pass                 # the model's own text, repaired before it ran
        return all(call in made for call in stray.calls)

    def _take_text_calls(self, run: _Run, reply: _Reply) -> tuple[StrayCalls | None, int]:
        """The calls this reply holds as plain text (stray_calls.py): (what
        was found and does not run, how many were taken as calls).

        The same text can be an example, so the first such reply runs
        nothing and the model is told so. A call it sends again after that
        is meant, and runs like any other call: the same checks, the same
        approvals. A model that writes its calls this way once keeps doing
        so, so in that session a reply ending in one is a call from then on."""
        if reply.calls or reply.dropped_calls or reply.circles:
            return None, 0
        stray = find_stray_calls(reply.content, run.registry.declared())
        if stray is None or stray.problem or _cut_at_token_limit(reply):
            return stray, 0
        if not run.repairs_in_row and not any(
                turn["meta"].get(TEXT_CALLS_KEY) for turn in self.db.list_harness_turns(run.sid)):
            return stray, 0
        if self._reports_edits(run, stray):
            return stray, 0
        reply.content = stray.before
        reply.calls = [
            ModelToolCall(index=i, id=synth_call_id(f"{run.sid}:{reply.step}", i, name),
                          name=name, arguments=json.dumps(arguments, ensure_ascii=False),
                          parsed=arguments, repaired=True, leaked=True)
            for i, (name, arguments) in enumerate(stray.calls)]
        return None, len(reply.calls)

    def _stored_calls(self, sid: str, reply: _Reply) -> tuple[list[dict], bool]:
        """The calls as stored ({id, name, arguments}, the model's own
        argument text) and whether any id was made up.

        The server's id and name are not trusted to be storable (review
        round 4, conf10 / conf11):
        - an id that is empty, repeated in the reply, or not plain printable
          text (_plain_call_id) is replaced by one made from the same seed
          the middleware uses, so every result can be stored and matched;
        - a name holding a lone surrogate is kept in display form (the
          escape the model wrote). No declared tool has such a name, so the
          call is answered "unknown tool" like any other misspelled name.
          Its id is made here too: whatever id came with it may have been
          made from the raw name.
        An id the middleware made for an empty one counts as made up."""
        seed = f"{sid}:{reply.step}"
        rows: list[dict] = []
        seen: set[str] = set()
        synthesized = False
        for call in reply.calls:
            name = ce.display_text(call.name or "")
            name_ok = name == (call.name or "")
            call_id = call.id
            if (name_ok and not call.leaked
                    and call_id == synth_call_id(seed, call.index, name)):
                synthesized = True
            if not name_ok or not _plain_call_id(call_id) or call_id in seen:
                call_id = synth_call_id(f"{seed}:dup", call.index, name)
                synthesized = True
            seen.add(call_id)
            # A lone surrogate (a JSON escape with no other half) is kept as
            # its escape, which decodes to the same value: the call is
            # handled the same, and the row can be stored and sent (conf10).
            rows.append({"id": call_id, "name": name,
                         "arguments": ce.escape_surrogates(call.arguments)})
        return rows, synthesized

    def _account(self, run: _Run, session: dict, reply: _Reply, calls: list[dict]) -> None:
        """tokens_used and the last call's numbers (DESIGN 8.4 + 20.7)."""
        fresh = self._session_or_404(run.sid)
        usage = reply.finish.usage if reply.finish is not None else None
        # reported_count: a count past SQLite's INTEGER is not a count. It
        # reads as "not reported", so the call is estimated and flagged;
        # stored as it came, it failed the run with OverflowError after the
        # reply's tool calls were already recorded (round 5, conf11).
        # A prompt of 0 is not a count either (_int_or_none): every request
        # carries the system prompt. Servers that do not count send 0, and
        # believing it kept tokens_used at 0, marked exact, so the token
        # budget never paused and threshold compaction never fired (review
        # round 6, conf5). The summarizer's count is read the same way.
        # A completion of 0 is read the same way unless the reply holds
        # nothing (ce.completion_count): a reply with text, reasoning or a
        # call cost tokens, and believing 0 for one left the whole reply
        # out of the next fit check (review round 7, conf4). The raw text
        # counts too: a call the middleware dropped was still generated.
        generated = bool(reply.raw_content or reply.content or reply.reasoning
                         or calls or reply.dropped_calls)
        prompt = _int_or_none(usage.prompt_tokens) if usage else None
        completion = (ce.completion_count(usage.completion_tokens, generated=generated)
                      if usage else None)
        estimated = False
        added = 0
        if prompt is None:
            added += estimate_tokens(reply.payload)
            estimated = True
        else:
            added += prompt
        if completion is None:
            # Everything the stream generated, read raw (_raw_parts): a
            # call the middleware dropped (cut at the token limit) was
            # generated too, and counting only the kept text and calls
            # left it out (review round 17, conf0).
            added += ce.estimate_tokens_bytes(reply.generated_bytes)
            estimated = True
        else:
            added += completion
        total, capped = _token_total(fresh["tokens_used"], added)
        updates: dict = {
            "tokens_used": total,
            "tokens_estimated": bool(fresh["tokens_estimated"]) or estimated or capped,
            "last_prompt_tokens": prompt,
            "last_call_epoch": session["prefix_epoch"] if prompt is not None else None,
            "steps_this_run": fresh["steps_this_run"] + 1,
        }
        if (prompt is not None and fresh.get("context_window_source") == "config_default"):
            estimate = estimate_tokens(reply.payload)
            if ce.truncation_suspected(prompt, estimate):
                # DESIGN 20.7 (F12): the server silently cut the prompt (an
                # Ollama-style small num_ctx). Its real window is at most
                # what it read; compact before the next call.
                self.events.publish(run.sid, "context_truncation_suspected",
                                    {"reported": prompt, "estimated": estimate})
                updates.update({"context_window": prompt,
                                "context_window_source": "observed_truncation",
                                "last_prompt_tokens": None, "last_call_epoch": None})
                run.force_compact = True
                run.compact_cause = "observed_truncation"
        self.db.update_harness_session(run.sid, **updates)

    async def _answer_cut_reply(self, run: _Run, turn: dict, reply: _Reply) -> None:
        """Answer every call of a reply whose last call was dropped (see
        _after_reply) with "not run", in call order, one answer per step of
        the event loop, as a batch writes its results. All of them in one
        step froze the whole backend for 5 s for a reply of 20,000 calls
        (review round 17, the class of conf1). A cancel meanwhile writes
        the rest at once before it goes on, so every call is answered
        before the run can end or build another request."""
        text = prompts.cut_reply_not_run_result(reply.max_tokens)
        calls = turn["tool_calls"]
        written = 0
        try:
            while written < len(calls):
                self._write_cut_answer(run, turn, calls[written], text)
                written += 1
                await asyncio.sleep(0)
        except asyncio.CancelledError:
            for stored in calls[written:]:
                self._write_cut_answer(run, turn, stored, text)
            raise

    def _write_cut_answer(self, run: _Run, turn: dict, stored: dict, text: str) -> None:
        """One "not run" answer of _answer_cut_reply."""
        result = self.db.add_harness_turn(
            run.sid, "tool", content=text, tool_call_id=stored["id"],
            tool_name=stored["name"],
            meta={"synthetic": "reply_cut_off", "ok": False, "started": False})
        self.events.publish(run.sid, "tool_result", {
            "call_id": stored["id"], "name": stored["name"], "ok": False,
            "step_index": result["step_index"],
            TOOL_EVENT_STEP_KEY: turn["step_index"],
            "summary": text[:200], "synthetic": "reply_cut_off"})

    def _repair_reason(self, run: _Run, reply: _Reply, *, native: bool) -> str | None:
        """DESIGN 20.9: why a reply that recovered no call needs a repair,
        or None when it is simply a text answer. Nearly the same in both
        modes: the middleware drops a cut call and reads <tool_call> text
        the same way whatever the tool mode.

        One difference (review round 12, contested0, owner decision): in
        native mode a reply needs a repair only for a dropped call or a
        <tool_call> outside a code block, as in round 10. A reply cut at
        its token limit whose only sign of a call is an opening tag cut
        short ("<", "<t", ...) is a text answer there: a native model calls
        tools through the API, and such an ending is far more often markup
        such as <table>. Its repair text would also tell it, flatly, that
        tool calls it never made were not run. The cut-tag rule stays for
        fallback mode, where text is the only way to call."""
        if reply.dropped_calls > 0:
            return ce.DROPPED_CALL_REASON
        _, visible = split_think(reply.raw_content)
        if native and not ce.has_tag_outside_fences(visible or ""):
            return None
        # Cut at the token limit, the middleware drops every leaked call of
        # the unfinished reply without counting it. That explains only
        # calls it would otherwise have taken: a fenced example still needs
        # no repair, and a block that is wrong is still named for what is
        # wrong with it. It once answered "cut off" for any reply holding
        # the text <tool_call> (review round 9, conf3).
        return ce.unrecovered_call_reason(visible or "", run.registry.declared(),
                                          cut_off=_cut_at_token_limit(reply))

    # -- compaction (DESIGN 11.5 + 20.7) ------------------------------------------------

    def _over_spill(self, text: str) -> bool:
        # surrogatepass: this only MEASURES the text, and a lone surrogate
        # must not turn a size check into a failed run (conf10).
        return (len(text.encode("utf-8", "surrogatepass")) > self.hs.spill_threshold_bytes
                or ce.estimate_tokens_text(text) > self.hs.spill_threshold_tokens)

    def _spill_text(self, text: str, write: Callable[[str], str]) -> tuple[str, str | None]:
        hs = self.hs
        return ce.spill(text, threshold_bytes=hs.spill_threshold_bytes,
                        threshold_tokens=hs.spill_threshold_tokens,
                        head_lines=hs.spill_head_lines, tail_lines=hs.spill_tail_lines,
                        write=write)

    def _spill_or_excerpt(self, sid: str, step: int, tool: str,
                          text: str) -> tuple[str, str | None]:
        """(what the model sees, the scratch file's name or None) for one
        tool output. A large output is saved to the session's scratch and
        replaced by its head, tail and a pointer (_spill_text).

        If saving fails (a full disk, an unwritable scratch dir), the same
        head and tail are kept with a note that the rest was not saved and
        why. The tool has finished either way, and its result must say what
        it gave: a failed write used to fail the whole run and label every
        call of the step "whether it ran is unknown" (review round 4,
        conf13). Runs in a worker thread too (_settle_output), so it does
        nothing that belongs to the event loop."""
        def write(saved: str) -> str:
            return write_spill(scratch_dir_for(self.scratch_root, sid), step, tool, saved)

        try:
            return self._spill_text(text, write)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            if not isinstance(exc, (OSError, WorkspaceError)):
                log.exception("saving a tool output of session %s to scratch failed", sid)
            hs = self.hs
            return ce.unsaved_excerpt(text, threshold_bytes=hs.spill_threshold_bytes,
                                      head_lines=hs.spill_head_lines,
                                      tail_lines=hs.spill_tail_lines,
                                      reason=describe_exception(exc)), None

    async def _compact(self, run: _Run, session: dict, turns: list[dict], *,
                       tokens: int, window: int, cause: str) -> bool:
        """Summarize the older active turns and keep a token-bounded tail,
        in ONE transaction. False when there was nothing to summarize."""
        sid = run.sid
        tool_mode = session["tool_mode"]
        replay = self._replay_reasoning.get(sid, True)
        summary_cap = min(session["max_output_tokens"], SUMMARY_MAX_TOKENS)

        def copy_form(turn: dict) -> dict:
            # The form a kept turn takes in the copy: a large tool result is
            # re-spilled (estimated here with a placeholder name).
            if turn["role"] == "tool" and self._over_spill(turn.get("content") or ""):
                text, _ = self._spill_text(turn["content"],
                                           lambda _t: "0000-tool-000000.txt")
                return {**turn, "content": text}
            return turn

        def estimate(turn: dict) -> int:
            return ce.turn_tokens(copy_form(turn), tool_mode=tool_mode,
                                  replay_reasoning=replay)

        plan = ce.plan_compaction(
            turns, keep_recent=self.hs.keep_recent_turns,
            max_tail_tokens=ce.tail_token_budget(session, window, summary_tokens=summary_cap),
            estimate=estimate)
        if plan is None:
            return False
        to_summarize, kept = plan
        summary, source = await self._summarize(run, session, to_summarize, summary_cap,
                                                window)
        covered = ce.compaction_range(to_summarize)
        content = ce.compaction_turn_content(summary, ce.active_files(to_summarize), covered)
        overrides: dict[int, dict] = {}
        for turn in kept:
            if turn["role"] == "tool" and self._over_spill(turn.get("content") or ""):
                # A failed write keeps the excerpt in the copy instead of
                # failing the compaction, and with it the run (round 4).
                text, name = self._spill_or_excerpt(
                    sid, turn["step_index"], turn.get("tool_name") or "tool", turn["content"])
                override: dict = {"content": text}
                if name:
                    override["meta"] = {"spilled_to": name, "respilled": True}
                overrides[turn["id"]] = override
        if kept and kept[-1]["role"] in ("user", "tool") and kept[-1]["meta"].get("reminder"):
            # The newest copy would repeat a stale reminder. Nothing of the
            # new epoch has been sent yet, so clearing it here costs no
            # cached prefix; the loop attaches a fresh one before the call.
            override = overrides.setdefault(kept[-1]["id"], {})
            override["meta"] = {**override.get("meta", {}), "reminder": None}
        after = (ce.estimate_tokens_text(session["system_prompt"])
                 + (ce.estimate_tokens_text(session["tools_json"])
                    if ce.session_tools(session) else 0)
                 + ce.estimate_tokens_text(content) + sum(estimate(t) for t in kept))
        meta = {"covers_from_step": covered[0], "covers_through_step": covered[1],
                "tokens_before": tokens, "tokens_after_estimate": after,
                "summary_source": source, "trigger": cause}
        turn = self.db.add_harness_compaction(sid, content, meta, [t["id"] for t in kept],
                                              overrides=overrides or None)
        self.events.publish(sid, "compaction", {
            "step_index": turn["step_index"], "covers_from_step": covered[0],
            "through_step": covered[1], "tokens_before": tokens,
            "tokens_after_estimate": after, "summary_source": source, "trigger": cause})
        audit_writer(self.db, by=session.get("created_by"))("harness_compaction", {
            "session": sid, "through_step": covered[1], "summary_source": source,
            "tokens_before": tokens, "tokens_after_estimate": after})
        return True

    async def _summarize(self, run: _Run, session: dict, to_summarize: list[dict],
                         cap: int, window: int) -> tuple[str, str]:
        """(summary text, "model" | "fallback"). The model's summary is a
        failure on an error, a cut-off reply or empty text (DESIGN 20.7);
        then the deterministic digest is used."""
        sid = run.sid
        self._stop_if_asked(sid)        # no summary request after a stop
        max_chars = max(4000, int((window - cap - 1024) * 3))
        transcript = ce.render_transcript_for_summary(to_summarize, cap_per_tool=2000,
                                                      max_chars=max_chars)
        payload = {"messages": prompts.compaction_messages(transcript), "max_tokens": cap}
        text = None
        # Whether the request went out: from here an interrupt counts it,
        # as an interrupted main request is counted from the moment its
        # stream is opened (run.streaming).
        sent = False
        try:
            plan = await self.gateway.plan(session["model_ref"],
                                           affinity=affinity_key({}, explicit=sid),
                                           principal=session.get("created_by"))
            sent = True
            if plan.attempts:
                payload["max_tokens"] = limit_with_thinking(plan.attempts[0].client, cap)
            response = await self.gateway.chat_completion(plan, payload)
            choices = response.get("choices") if isinstance(response, dict) else None
            choice = choices[0] if isinstance(choices, list) and choices else {}
            message = choice.get("message") if isinstance(choice, dict) else None
            content = message.get("content") if isinstance(message, dict) else None
            # Storable from here on, like any reply: a lone surrogate in the
            # summary used to fail the run when the compaction turn was
            # measured and stored (review round 4, conf12).
            content = ce.storable_text(content) if isinstance(content, str) else content
            text = ce.summary_from_reply(content, choice.get("finish_reason")
                                         if isinstance(choice, dict) else None)
            if text is not None and len(text) > reply_stream_limit(cap):
                # Longer than any reply that kept to its max_tokens could
                # be: a failed summary, like a cut-off one (review round
                # 15, contested0). It is not stored as the compaction.
                text = None
            generated = _generated_text(message) if isinstance(message, dict) else ""
            self._account_summary(sid, payload, response, generated)
        except asyncio.CancelledError:
            # Interrupted (or the backend is stopping) while the request was
            # out. Its prompt was sent and no usage will come, so the prompt
            # is estimated, the main request's rule (_account_unfinished):
            # each interrupt and resume during a compaction sent another
            # summary prompt the budget never saw (review round 18, conf1).
            # Nothing of the answer was read, so nothing more is added. The
            # main request's last prompt count is left as it is: this
            # request is not the main prefix, and a finished summary leaves
            # it alone too. A failure here must not swallow the cancel.
            if sent:
                try:
                    self._add_estimated_tokens(sid, estimate_tokens(payload))
                except Exception:
                    log.exception("harness session %s: counting an interrupted summary "
                                  "request failed", sid)
            raise
        except Exception as exc:
            # Not counted: the request is not streamed, so nothing shows the
            # server began answering it (round 12, found and not fixed).
            log.info("harness session %s: the summarizer failed (%s)", sid,
                     describe_exception(exc))
        if text:
            return text, "model"
        return ce.fallback_summary(to_summarize), "fallback"

    def _account_summary(self, sid: str, payload: dict, response, generated) -> None:
        """The summarizer's tokens count against the session's budget.
        `generated` is everything its message carried (_generated_text:
        the summary, its reasoning and any tool-call argument); it is what
        the completion is estimated from when no count is believed. Read
        the summary text alone, a reasoning model's thinking was left out
        (review round 18, conf2)."""
        usage = response.get("usage") if isinstance(response, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        prompt = _int_or_none(usage.get("prompt_tokens"))
        # A count, like every other one the runtime adds up: not negative
        # (that would lower tokens_used) and not past SQLite's INTEGER.
        # A 0 is never believed here (generated=True): the reasoning is read
        # only under the middleware's two names, and a server may use
        # another, so the runtime cannot tell that the reply held nothing.
        # The estimate of an empty message is 0 anyway; it is just flagged
        # (review round 7, conf4).
        completion = ce.completion_count(usage.get("completion_tokens"), generated=True)
        estimated = prompt is None or completion is None
        added = (prompt if prompt is not None else estimate_tokens(payload)) + (
            completion if completion is not None
            else ce.estimate_tokens_text(generated if isinstance(generated, str) else ""))
        fresh = self._session_or_404(sid)
        total, capped = _token_total(fresh["tokens_used"], added)
        self.db.update_harness_session(
            sid, tokens_used=total,
            tokens_estimated=bool(fresh["tokens_estimated"]) or estimated or capped)

    # -- tool batches (DESIGN 11.4 + 20.11) -----------------------------------------------

    def _batch_ctx(self, run: _Run) -> ToolContext:
        return dataclasses.replace(
            run.ctx, session=self._session_or_404(run.sid),
            checkpoints_available=run.checkpoints_available,
            checkpoints_reason=run.checkpoints_reason)

    async def _wait_for_its_machine(self, run: _Run) -> bool:
        """Before a tool runs: wait until the machine that the session works
        on answers again (Phase 297). After a change of network that takes a
        minute or two, and meanwhile every tool said "not connected": the
        model gave up, or the session paused because the same call failed
        again and again.

        True when it was away and is back. Once PATIENCE_SECONDS are over the
        tools say so themselves, and the model can tell how far it came."""
        session = run.ctx.session
        if session["workspace_kind"] != "remote_gpu":
            return False
        iid = session["instance_id"]

        def silent():
            """Its connection, while that is being made again. A machine that
            has none was ended, and never comes back."""
            conn = self._connection_for(iid)
            return conn if conn and conn.ssh_connection() is None else None
        conn = silent()
        if conn is None:
            run.machine_given_up = False
        if conn is None or run.machine_given_up:
            return False
        self.events.publish(run.sid, "machine_waiting", {
            "instance_id": iid,
            "message": getattr(conn, "last_error", "") or "no answer"})
        for _ in range(round(PATIENCE_SECONDS / MACHINE_LOOK_SECONDS)):
            await self._sleep(MACHINE_LOOK_SECONDS)
            self._stop_if_asked(run.sid)
            if silent() is None:
                break
        else:
            run.machine_given_up = True
            return False
        # What the run knows of git, if it asked while nobody answered: without
        # checkpoints every further change needs a person's approval.
        run.checkpoints_available, run.checkpoints_reason, git_dirs = (
            await self._checkpoint_support(session, run.adapter))
        run.ctx = dataclasses.replace(run.ctx, git_dirs=git_dirs)
        return True

    async def _its_machine_was_away(self, run: _Run) -> bool:
        """After something went wrong before a tool ran: was it the link, and
        is that back? A silent network shows only when a command is sent."""
        if run.ctx.session["workspace_kind"] != "remote_gpu":
            return False
        await asyncio.sleep(0.1)        # until its connection has noticed too
        return await self._wait_for_its_machine(run)

    async def _execute_batch(self, run: _Run, assistant_turn: dict) -> None:
        """Run the reply's calls: consecutive parallel-safe calls together,
        everything else one at a time, in order. Results are persisted in
        call order. On a cancel the finished results are kept and the rest
        get honest synthetic results before the cancel propagates."""
        step = assistant_turn["step_index"]
        # A call runs with the arguments the model sent, not the shortened
        # copy that later requests replay (conf11).
        originals = (assistant_turn.get("meta") or {}).get("original_arguments") or {}
        items = []
        for c in assistant_turn["tool_calls"]:
            text = originals.get(c["id"], c["arguments"])
            items.append(_CallState(call=ToolCall(
                call_id=c["id"], name=c["name"], arguments=self._parsed_arguments(text),
                raw_arguments=text, step_index=step)))
        # Only the first MAX_TOOL_CALLS_PER_REPLY calls run. The rest are
        # answered "not run" now, before anything is prepared, and written
        # after the calls that ran, so every call keeps one result in call
        # order (the cancel and failure paths below write them too).
        allowed = min(len(items), MAX_TOOL_CALLS_PER_REPLY)
        if allowed < len(items):
            over = _tool_call_limit_text(len(items))
            for item in items[allowed:]:
                item.output = ToolOutput(text=over, ok=False,
                                         data={"tool_call_limit": MAX_TOOL_CALLS_PER_REPLY},
                                         spillable=False)
                item.done = True
        try:
            index = 0
            while index < allowed:
                await self._wait_for_its_machine(run)
                item = items[index]
                if item.prepared is None:
                    item.prepared = await self._prepare(run, item.call)
                    if ((item.prepared.error or item.prepared.approval_class)
                            and await self._its_machine_was_away(run)):
                        item.prepared = None    # what it saw was no machine
                        continue
                if item.prepared.error is None and not item.prepared.parallel_safe:
                    await self._run_sequential(run, item)
                    await self._settle_output(run, item)
                    self._persist_items(run, [item])
                    index += 1
                    continue
                group = [item]
                index += 1
                while index < allowed:
                    following = items[index]
                    following.prepared = await self._prepare(run, following.call)
                    if following.prepared.error is None and not following.prepared.parallel_safe:
                        if following.prepared.mcp_server is not None:
                            # Its auto_approve must be read right before it
                            # runs, not before this group runs (conf7).
                            following.prepared = None
                        break     # it runs after this group
                    group.append(following)
                    index += 1
                await self._run_group(run, group)
                # One result per step of the event loop, in call order: each
                # is already in its small, spilled form (_settle_output), so
                # no step's cost grows with the size of the group (conf12).
                for member in group:
                    self._persist_items(run, [member])
                    await asyncio.sleep(0)
            # The calls past the cap, answered above: one per loop step too.
            for item in items[allowed:]:
                self._persist_items(run, [item])
                await asyncio.sleep(0)
            run.loop_guard.reply_done(map(self._outcome, items[:allowed]))
        except asyncio.CancelledError:
            cause = self._cancel_cause(run.sid)
            for item in items:
                if item.persisted:
                    continue
                if item.done and item.output is not None:
                    self._persist_items(run, [item])
                else:
                    self._persist_synthetic(run, item, cause)
            raise
        except Exception as exc:
            # The run is failing. Every call gets its result here, in call
            # order: a finished call keeps its REAL result, wherever it sits
            # in the batch, and an unfinished one says what is known. This
            # used to stop at the first unfinished call, and the failure path
            # then labelled the finished calls after it "whether this tool ran
            # is unknown" (review round 4, conf13).
            why = f"the run stopped on an internal error ({type(exc).__name__})"
            for item in items:
                if item.persisted:
                    continue
                if item.done and item.output is not None:
                    self._persist_items(run, [item])
                else:
                    self._persist_unfinished(run, item, why)
            raise

    @staticmethod
    def _outcome(item: _CallState) -> Outcome:
        """What the loop guard needs to know about a finished call."""
        call = item.call
        return Outcome(
            tool=call.name,
            arguments=call.raw_arguments if call.arguments is None else call.arguments,
            ok=item.output.ok, read_only=item.prepared.parallel_safe,
            seconds=(item.latency_ms or 0) / 1000)

    @staticmethod
    def _parsed_arguments(text: str):
        """The call's arguments as a dict, or None when they are not one
        JSON object the run can use exactly as written. The call then gets
        an error result without running (DESIGN 11.4): "not valid JSON"
        from the registry, or the reason from _prepare when the text is
        JSON by its grammar but holds NaN, an infinity (1e999), an integer
        of more than 308 digits or absurdly deep nesting, or is not one
        object (ce.loads_arguments; review round 2 conf12, round 5
        conf9/conf10, round 7 conf3).
        Never a crash of the whole batch."""
        try:
            value = ce.loads_arguments(text) if text else {}
        except ValueError:
            return None
        return value if isinstance(value, dict) else None

    async def _run_sequential(self, run: _Run, item: _CallState) -> None:
        """Access, checkpoint (once per step), approval, access again, then
        execute."""
        if self._refused_for_access(run, item):
            return
        prepared = item.prepared
        if prepared.mutating:
            prepared = await self._checkpoint_before(run, item)
            if prepared.error is not None:
                # Prepared again after a failed checkpoint, and now refused.
                item.output = error_output(prepared.error, spillable=False)
                item.done = True
                return
        allow = self._session_allow_for(run, item) if prepared.approval_class else None
        if allow is not None:
            # Phase 126: a person already approved this exact command "for
            # this session", so no card. Said out loud both ways: an event
            # for whoever is watching the session, an audit row (no command
            # in it) for whoever reads the log later.
            self._stop_if_asked(run.sid)
            item.approval = "session_allow"
            self.events.publish(run.sid, "approval_skipped", {
                "call_id": item.call.call_id, "approval_class": prepared.approval_class,
                "reason": "session_allow", "allow_id": allow["id"],
                "granted_by": allow["granted_by"], "granted_at": allow["granted_at"]})
            run.ctx.audit("harness_command_allow_used", {
                "session": run.sid, "allow_id": allow["id"], "tool": item.call.name})
        elif prepared.approval_class:
            self._stop_if_asked(run.sid)     # no approval card after a stop
            # The preview quotes the call's arguments (a command, a path),
            # which can hold a lone surrogate. The gate makes it storable
            # and servable, and notes on the card when that changed how
            # something is shown (ApprovalGate.request; rounds 4 and 5).
            status = await run.gate.request(
                run.sid, item.call.step_index, item.call.call_id, item.call.name,
                prepared.approval_class, prepared.preview or {},
                server=prepared.mcp_server)
            item.approval = status
            if status != "approved":
                if status == "denied":
                    approval_id = run.approval_ids.get(item.call.call_id)
                    approver = approver_of(self.db, approval_id) if approval_id else None
                    text = denied_text(prepared.approval_class, approver)
                else:
                    text = expired_text(run.gate.timeout_seconds)
                item.output = ToolOutput(text=text, ok=False, data={"approval": status},
                                         spillable=False)
                item.done = True
                return
            # An approval can wait for many minutes; the config may have
            # changed meanwhile.
            if self._refused_for_access(run, item):
                return
        await self._execute_item(run, item)

    def _refused_for_access(self, run: _Run, item: _CallState) -> bool:
        """Re-check, right before a call touches the workspace or an MCP
        server, that the CURRENT config still allows it (review round 1,
        conf6 / cont0). On a refusal the call gets a truthful result
        without running, every later call of the batch is refused the same
        way, and the run pauses (ACCESS_REVOKED_REASON) once the batch is
        written. True when this call was refused."""
        if run.revoked is None:
            problem = self._call_access_problem(run, item)
            if problem is None:
                return False
            reason, check = problem
            run.revoked, run.revoked_check = reason, check
            session = run.ctx.session
            self._audit_access_refused(session, actor="harness", at="tool_call",
                                       check=check, reason=reason,
                                       by=session.get("created_by"))
        if run.revoked_check == "principal":
            # A revoked key is never restored; its reason names the way on.
            after = "The session is paused."
        else:
            after = ("The session is paused until an admin restores access (or an "
                     "admin continues it, when the server is only closed to operators).")
        item.output = ToolOutput(
            text=f"Error: not run: {run.revoked}. {after}",
            ok=False, data={"access_revoked": True}, spillable=False)
        item.done = True
        return True

    def _call_access_problem(self, run: _Run, item: _CallState) -> tuple[str, str] | None:
        """(reason, check) when this call may not run under the current
        config: the session's creator's key no longer allows acting under
        that name (every tool: each call acts as the creator), its MCP
        server is no longer usable by the role that started the run, or
        (any other tool but manifold_ops) the session's local root or
        sandbox is no longer allowed."""
        problem = principal_problem(self.db, run.ctx.session.get("created_by"))
        if problem is not None:
            return problem, "principal"
        prepared = item.prepared
        if prepared is not None and prepared.mcp_server is not None:
            found = self._mcp_problem(prepared.mcp_server, run.role, existing=True)
            return (found[1], "mcp_server") if found is not None else None
        if item.call.name == "manifold_ops":
            return None      # Manifold's own guarded paths; no workspace involved
        problem = self._local_root_problem(run.ctx.session)
        return (problem, "workspace") if problem is not None else None

    async def _run_group(self, run: _Run, group: list[_CallState]) -> None:
        """Run a group of parallel-safe calls, at most MAX_PARALLEL_TOOL_CALLS
        at a time (cont1). The caller persists the results in call order,
        whatever order they finish in. A call still waiting for a slot when
        the run is cancelled has not started, and its result says so.

        A call gives up its slot only once its output is settled (spilled,
        off the event loop), so at most MAX_PARALLEL_TOOL_CALLS full outputs
        (each up to 8 MB) are held at once, however many calls the group
        has. Every finished call keeps only the small form the model sees
        (review round 3, conf12: one reply of N read-only calls used to
        hold N full outputs and spill all of them in one block)."""
        slots = asyncio.Semaphore(MAX_PARALLEL_TOOL_CALLS)

        async def one(item: _CallState) -> None:
            if item.prepared.error is not None:
                # error_output cuts an error that quotes a long value the
                # model sent (an unknown tool's name, an unknown argument).
                item.output = error_output(item.prepared.error, spillable=False)
                item.done = True
                return
            async with slots:
                # Checked when the call really starts: a call that waited
                # for a slot must not run on access revoked meanwhile.
                if self._refused_for_access(run, item):
                    return
                await self._execute_item(run, item)
                await self._settle_output(run, item)

        tasks = [asyncio.ensure_future(one(item)) for item in group]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            # gather() hands on the first call's exception at once and leaves
            # the other calls RUNNING: a read-only command went on after its
            # run had failed, unsupervised, writing events into a finished
            # session (review round 4, conf13). Stop them and wait until each
            # has ended, so no call outlives the batch. (On a cancel, gather
            # has already done both; this then returns at once.)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _settle_output(self, run: _Run, item: _CallState) -> None:
        """Turn a finished call's output into what the model will see, in a
        worker thread: lone surrogates made storable, then the spill check
        (a large output is written to the session's scratch and replaced by
        its head, tail and pointer). The full text is dropped afterwards.

        The work is the costly part of a result (an 8 MB output takes tens
        of milliseconds), so it runs off the event loop (conf12). If the run
        is cancelled meanwhile, the item keeps its full output and the
        cancel path settles it on the spot."""
        output = item.output
        if output is None or item.settled or not item.done:
            return
        # display_text: a tool's output lists file names, and one that is
        # not UTF-8 is shown as its bytes, so two names stay apart (round 4).
        if not output.spillable:
            item.output = dataclasses.replace(output, text=ce.display_text(output.text))
            item.settled = True
            return
        sid, step, name = run.sid, item.call.step_index, item.call.name
        full = output.text

        def settle() -> tuple[str, str | None]:      # runs in the worker thread
            return self._spill_or_excerpt(sid, step, name, ce.display_text(full))

        async with self._spill_slot:
            text, spilled = await asyncio.to_thread(settle)
        item.output = dataclasses.replace(output, text=text)
        item.spilled_to = spilled
        item.settled = True

    async def _checkpoint_before(self, run: _Run, item: _CallState) -> Prepared:
        """ONE checkpoint per assistant step, before its first mutating
        call. If it fails, checkpoints count as unavailable for the rest of
        the run and the call is prepared again, so its approval class
        reflects that its change can no longer be undone."""
        step = item.call.step_index
        if step in run.checkpointed_steps:
            return item.prepared
        run.checkpointed_steps.add(step)
        if not run.checkpoints_available:
            self._note_checkpoint_unavailable(run, run.checkpoints_reason or "unavailable")
            return item.prepared
        rows = self.db.list_harness_checkpoints(run.sid)
        previous = rows[-1]["commit_sha"] if rows else None
        # Read before the files are: a merge that ends in between is then
        # offered once more after a rollback, never taken for done.
        merged = self._merged_here(self._session_or_404(run.sid))
        try:
            result = await create_checkpoint(run.adapter, run.sid, step, kind="auto",
                                             previous_commit=previous, seen=run.seen_files,
                                             max_file_bytes=self.hs.checkpoint_max_file_bytes)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if await self._its_machine_was_away(run):
                run.checkpointed_steps.discard(step)
                return await self._checkpoint_before(run, item)
            reason = f"the checkpoint failed: {describe_exception(exc)}"
            run.checkpoints_available, run.checkpoints_reason = False, reason
            self._note_checkpoint_unavailable(run, reason, force=True)
            item.prepared = await self._prepare(run, item.call)
            return item.prepared
        checkpoint_id = new_checkpoint_id()
        # The file lists are git's names, shown, never used to find a file:
        # stored as listed names so the view can serve them (round 4, conf9)
        # and two names never look the same (round 5, conf14).
        files_changed = _listed_names(result["files_changed"])
        self.db.add_harness_checkpoint({
            "id": checkpoint_id, "session_id": run.sid, "step_index": step,
            "git_ref": result["git_ref"], "base_commit": result["base_commit"],
            "commit_sha": result["commit_sha"], "files_changed": files_changed,
            "kind": "auto", "merged": merged})
        data = {"checkpoint_id": checkpoint_id, "step_index": step,
                "git_ref": result["git_ref"], "files_changed": files_changed}
        if result.get("not_checkpointed"):
            data["not_checkpointed"] = _listed_names(result["not_checkpointed"])
        self.events.publish(run.sid, "checkpoint_created", data)
        return item.prepared

    def _note_checkpoint_unavailable(self, run: _Run, reason: str, *,
                                     force: bool = False) -> None:
        """checkpoint_unavailable, once per session (and again when a
        checkpoint that should have worked failed)."""
        if run.unavailable_noted and not force:
            return
        run.unavailable_noted = True
        if not force and self.db.harness_events_by_kind(run.sid, ("checkpoint_unavailable",)):
            return
        self.events.publish(run.sid, "checkpoint_unavailable", {"reason": reason})

    async def _execute_item(self, run: _Run, item: _CallState) -> None:
        sid = run.sid
        self._stop_if_asked(sid)        # no tool call is started after a stop
        call_id = item.call.call_id
        cap = LIVE_OUTPUT_MAX_CHARS
        streamed = 0
        stopped = False

        def emit(text: str) -> None:
            # Live output is capped per call (conf23): past the cap, one
            # marker and nothing more. The tool's result is not affected.
            nonlocal streamed, stopped
            if stopped or not text:
                return
            room = cap - streamed
            if len(text) > room:
                if room > 0:
                    self.events.delta(sid, "tool_output_delta", text[:room], call_id=call_id)
                self.events.delta(sid, "tool_output_delta", live_output_truncated_text(cap),
                                  call_id=call_id)
                streamed, stopped = cap, True
                return
            streamed += len(text)
            self.events.delta(sid, "tool_output_delta", text, call_id=call_id)

        def on_start(info) -> None:
            item.process = info
            # A second tool_started for the same call, now with the process
            # details: restart recovery reads the newest one (DESIGN 20.11).
            self._publish_started(run, item, info)

        claim = None
        action = HELD_TOOLS.get(item.call.name)
        target = self._held_workspace(run, item) if action is not None else None
        if target is not None:
            # The TOOL holds the workspace like the rollback route does
            # (DESIGN 20.12, conf22). While the claim is held no run can
            # start on the workspace, so git_rollback's busy-sharer check
            # (in its own task, a step later) can only find a sharer that
            # was already busy.
            held = self._claim_on(target)
            if held is not None:
                item.output = ToolOutput(
                    text=f"Error: {action} refused: {held.in_progress()}",
                    ok=False, data={}, spillable=False)
                item.done = True
                return
            claim = _RollbackClaim(key=self._workspace_key(target), holder=sid,
                                   action=action)
            self._rollback_claims[claim.key] = claim
        # The finally starts right after the claim: every way out of here
        # releases it. The announcement and the context rebuild below used
        # to sit between the claim and its try, so when one raised, the
        # claim stayed for good and every run, rollback and resume on the
        # workspace waited or was refused until a restart (review round 12,
        # conf0). Their errors still go up and fail the run (conf10).
        try:
            # Announced first, marked started second: if the announcement
            # cannot be written, the failure path must say "not run"
            # (nothing ran), not "whether this tool ran is unknown"
            # (review round 5, conf10).
            self._publish_started(run, item, None)
            item.started = True
            ctx = dataclasses.replace(self._batch_ctx(run), emit_output=emit,
                                      on_start=on_start)
            started = self._clock()
            try:
                if claim is not None:
                    output = await self._run_held_tool(run, item, ctx, claim, started)
                else:
                    output = await run.registry.execute(item.prepared, ctx)
            except asyncio.CancelledError:
                raise
            except Exception as exc:   # execute() should never raise; be safe anyway
                log.exception("harness tool %s raised", item.call.name)
                output = ToolOutput(text=f"Error: {describe_exception(exc)}", ok=False,
                                    data={}, spillable=True)
        finally:
            if claim is not None:
                self._release_rollback(claim)
        item.latency_ms = int((self._clock() - started) * 1000)
        item.output = output
        item.done = True
        session = run.ctx.session
        if session.get("workspace_kind") == "remote_gpu":
            self._touch(session.get("instance_id"))

    def _held_workspace(self, run: _Run, item: _CallState) -> dict | None:
        """The session whose workspace a held tool writes: this one, or for
        a merge the helper's own coordinator, which may be a session below
        this one. None: there is no such helper, and the tool says so."""
        if item.call.name == "git_rollback":
            return self._session_or_404(run.sid)
        arguments = item.prepared.call.arguments or {}
        return (self.swarm.merge_target(arguments.get("subagent_id"), run.sid)
                if self.swarm is not None else None)

    async def _run_held_tool(self, run: _Run, item: _CallState, ctx: ToolContext,
                             claim: _RollbackClaim, started: float) -> ToolOutput:
        """git_rollback, or a merge, as a task of its own that an interrupt
        cannot cut in half (conf15, _spawn_rollback). On an interrupt or a
        shutdown the run waits for it to end, keeps its REAL result as this
        call's result (persisted by the batch's cancel path, with a line
        saying it was interrupted), and then lets the cancel go on. Only if
        the run is cancelled again while it waits does the call get the
        "left to finish" text instead; the safety checkpoint is still
        recorded and the sharers told when it ends."""
        task = self._spawn_rollback(claim, run.registry.execute(item.prepared, ctx))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.cancelled():
                raise       # the loop itself is tearing down; the tool said what it knew
            try:
                if not task.done():
                    await asyncio.wait({task})
            except asyncio.CancelledError:
                pass        # cancelled again: stop waiting (handled below)
            if not task.done():
                # The run stops waiting; the work finishes alone. This call's
                # result says only that (conf16), and the session is told
                # the real result in its inbox when it ends, before any run
                # that waited for the workspace starts (conf8).
                item.prepared.extra["interrupted_text"] = left_to_finish_text(item.call.name)
                claim.on_end.append(lambda done: self._tell_self_after_held_tool(
                    run.sid, item.call, item.prepared, done))
            elif task.exception() is None:
                output = task.result()
                item.output = dataclasses.replace(
                    output, text=output.text + "\n" + interrupted_note(claim.action))
                item.latency_ms = int((self._clock() - started) * 1000)
                item.done = True
            else:
                # execute() never raises; if it ever does, say so.
                item.prepared.extra["interrupted_text"] = (
                    f"The session was interrupted while {item.call.name} was running, "
                    f"and the {claim.action} then failed with an internal error "
                    f"({describe_exception(task.exception())}); whether it changed any "
                    f"file is unknown. Check git_status before relying on the files.")
            raise

    def _tell_self_after_held_tool(self, sid: str, call: ToolCall, prepared: Prepared,
                                   done: asyncio.Future) -> None:
        """A held tool whose run stopped waiting for it has ended: add its
        REAL result to the session's inbox as a note (review round 3,
        conf8). Its tool turn only says the outcome was not known, and the
        sharers' note (_after_tool_rollback) goes to the OTHER sessions, so
        without this the session that ran it was never told what it
        changed. A cancelled session reads nothing, so it gets nothing."""
        session = self.db.get_harness_session(sid)
        if session is None or session["status"] == "cancelled":
            return
        head = (f"The {call.name} call {call.call_id} (step {call.step_index}) was "
                f"still running when this session was interrupted, and has now ended.")
        if done.cancelled():
            # Only an event loop tearing down cancels it. The tool then wrote
            # what its progress showed, when it got as far as its safety
            # checkpoint (git.py); otherwise nothing is known.
            known = prepared.extra.get("interrupted_text")
            body = (known if known and known != left_to_finish_text(call.name) else
                    "It was stopped before it finished (the backend was shutting "
                    "down); what it changed is unknown. Check git_status before "
                    "relying on the files.")
        elif done.exception() is not None:
            body = (f"It failed with an internal error "
                    f"({describe_exception(done.exception())}); whether it changed any "
                    f"file is unknown. Check git_status before relying on the files.")
        else:
            body = "Its result:\n" + done.result().text
        inbox_id = self.db.add_harness_inbox(sid, ce.display_text(f"{head} {body}"),
                                             kind="note", created_by=session.get("created_by"))
        self.events.publish(sid, "steer_queued", {"inbox_id": inbox_id, "kind": "note"})

    def _publish_started(self, run: _Run, item: _CallState, info) -> None:
        prepared = item.prepared
        # prepare() may have dropped optional nulls; show what will run.
        call = prepared.call if prepared is not None else item.call
        arguments = call.arguments if call.arguments is not None else call.raw_arguments
        if call.arguments is not None and call.raw_arguments \
                and "\\ud" in call.raw_arguments.lower() \
                and ce.has_lone_surrogate(json.dumps(call.arguments, ensure_ascii=False)):
            # A decoded lone surrogate cannot be encoded as UTF-8, and the
            # long-poll answers in UTF-8 JSON: show the argument text,
            # which keeps it as its escape (conf10).
            arguments = call.raw_arguments
        data: dict = {"call_id": call.call_id, "name": call.name,
                      "arguments": arguments,
                      TOOL_EVENT_STEP_KEY: call.step_index}
        if prepared is not None and prepared.risk is not None:
            data["risk"] = prepared.risk.level
        if prepared is not None and prepared.approval_class:
            data["approval_class"] = prepared.approval_class
        if info is not None:
            data.update(process_fields(info))
            data["process_started"] = True
        self.events.publish(run.sid, "tool_started", data)

    def _persist_items(self, run: _Run, items: list[_CallState]) -> None:
        """Spill, persist and announce finished results, in the order given."""
        sid = run.sid
        for item in items:
            if item.persisted:
                continue
            output = item.output
            if item.settled:
                # Already spilled, off the event loop (_settle_output).
                text, spilled = output.text, item.spilled_to
            elif output.spillable:
                # Only a result the cancel or failure path keeps gets here
                # unsettled. A failed write keeps the excerpt (conf13).
                text, spilled = self._spill_or_excerpt(
                    sid, item.call.step_index, item.call.name, ce.display_text(output.text))
            else:
                text, spilled = ce.display_text(output.text), None
            meta: dict = {"ok": output.ok}
            if spilled:
                meta["spilled_to"] = spilled
            if item.approval:
                meta["approval"] = item.approval
            prepared = item.prepared
            if prepared is not None and prepared.approval_class:
                meta["approval_class"] = prepared.approval_class
            if prepared is not None and prepared.risk is not None:
                meta["risk"] = prepared.risk.level
            data = {k: v for k, v in (output.data or {}).items() if k != "diff"}
            if data:
                # Tool data lists file names too (git_status's entries): the
                # session view serves it as UTF-8 JSON (round 4, conf9).
                meta["data"] = ce.storable_value(data)
            turn = self.db.add_harness_turn(
                sid, "tool", content=text, tool_call_id=item.call.call_id,
                tool_name=item.call.name, latency_ms=item.latency_ms, meta=meta)
            item.persisted = True
            event = {"call_id": item.call.call_id, "name": item.call.name, "ok": output.ok,
                     "step_index": turn["step_index"],
                     TOOL_EVENT_STEP_KEY: item.call.step_index, "summary": text[:200]}
            if spilled:
                event["spilled_to"] = spilled
            if (output.data or {}).get("diff"):
                event["diff"] = output.data["diff"]
            self.events.publish(sid, "tool_result", event)
            if item.call.name == "verify_workspace" and command_ran(meta):
                from app.harness.escalation import record_verify_outcome
                armed = record_verify_outcome(self.db, sid, output.ok)
                if armed is not None:
                    self.events.publish(sid, "tier_escalation_armed", armed)
                    sess = self.db.get_harness_session(sid)
                    audit_detail: dict = {
                        "session": sid,
                        "trigger": armed["trigger"],
                        "consecutive_failures": armed["consecutive_failures"],
                    }
                    if sess is None or sess.get("workspace_kind") != "local":
                        audit_detail["deep_model"] = armed["deep_model"]
                    self.db.record_audit(
                        (sess or {}).get("created_by") or "harness",
                        "harness_tier_escalate",
                        json.dumps(audit_detail, sort_keys=True),
                    )

    def _persist_unfinished(self, run: _Run, item: _CallState, why: str) -> None:
        """The result of a call the failing run did not finish (see the
        except path of _execute_batch). It did not start: it did not run.
        It started: whether it ran is unknown (the same words
        _close_open_calls writes)."""
        if item.started:
            text = (f"No result: {why}. Whether this tool ran is unknown; check "
                    f"before relying on it or retrying it.")
            ok = None
        else:
            text = f"Not run: {why} before this tool started."
            ok = False
        turn = self.db.add_harness_turn(run.sid, "tool", content=text,
                                        tool_call_id=item.call.call_id,
                                        tool_name=item.call.name,
                                        meta={"synthetic": "internal_error", "ok": ok,
                                              "started": item.started})
        item.persisted = True
        self.events.publish(run.sid, "tool_result", {
            "call_id": item.call.call_id, "name": item.call.name, "ok": ok,
            "step_index": turn["step_index"], TOOL_EVENT_STEP_KEY: item.call.step_index,
            "summary": text[:200], "synthetic": "internal_error"})

    def _persist_synthetic(self, run: _Run, item: _CallState, cause: str) -> None:
        """An interrupted call's honest result (DESIGN 20.11)."""
        text, meta = self._synthetic_result(run, item, cause)
        text = ce.display_text(text)    # it may list file names (conf10)
        turn = self.db.add_harness_turn(run.sid, "tool", content=text,
                                        tool_call_id=item.call.call_id,
                                        tool_name=item.call.name, meta=meta)
        item.persisted = True
        self.events.publish(run.sid, "tool_result", {
            "call_id": item.call.call_id, "name": item.call.name, "ok": meta["ok"],
            "step_index": turn["step_index"], TOOL_EVENT_STEP_KEY: item.call.step_index,
            "summary": text[:200], "synthetic": cause})

    def _synthetic_result(self, run: _Run, item: _CallState, cause: str) -> tuple[str, dict]:
        meta: dict = {"synthetic": cause, "started": item.started}
        prepared = item.prepared
        if not item.started:
            meta["ok"] = False
            return TEXT_NOT_STARTED.format(cause=cause), meta
        if prepared is not None and prepared.mcp_server is not None:
            dispatched = bool(prepared.dispatched)
            meta["ok"] = None if dispatched else False
            if cause == RESTART_CAUSE:
                if dispatched:
                    text = (f"The backend was stopping while this call was running. "
                            f"Manifold stopped waiting for the answer, but the request may "
                            f"already have reached {prepared.mcp_server}, and it may still "
                            f"complete there. Check before relying on it or retrying it.")
                else:
                    text = (f"The backend was stopping before the request was sent to "
                            f"{prepared.mcp_server}; the tool did not run.")
                return text, meta
            return run.registry.interrupted_text(prepared), meta
        # A tool that knows how its own call ended says so (a manifold op
        # that spends or destroys is left to finish, never cut in half).
        known = run.registry.interrupted_text(prepared) if prepared is not None else None
        if known is not None:
            # None (unknown) unless the tool said how its call ended.
            meta["ok"] = prepared.extra.get("interrupted_ok")
            return known, meta
        info = item.process
        confirmed = info.stop_confirmed if info is not None else None
        kind = info.kind if info is not None else None
        if info is not None:
            meta["process"] = process_fields(info)
        if confirmed is not None:
            meta["stop_confirmed"] = confirmed
        escaped = bool(info is not None and getattr(info, "escaped", None))
        if escaped:
            meta["escaped"] = True
        if cause == RESTART_CAUSE:
            meta["ok"] = None
            text = TEXT_RESTARTED_WHILE_RUNNING
            if confirmed:
                text += " " + _killed_at_stop_text(kind)
            return text, meta
        if confirmed and getattr(info, "ended_before_stop", False):
            # Its own process had already exited when the stop reached it,
            # and the tool could not say how (no exit code kept: a start
            # mark still set, a `.refused` mark, an end line not read). Not
            # "stopped while running", and not a failure: unknown (review
            # round 15, conf4).
            meta["ok"] = None
            return TEXT_INTERRUPTED_ENDED_UNKNOWN, meta
        if confirmed:
            # Still running when the stop reached it: it did not finish.
            meta["ok"] = False
            return _stopped_text(kind), meta
        meta["ok"] = None
        if escaped:
            return TEXT_INTERRUPTED_ESCAPED, meta
        return TEXT_INTERRUPTED_STOP_UNKNOWN, meta

    # -- cancel and failure paths ------------------------------------------------------------

    def _cancel_cause(self, sid: str) -> str:
        """Why this run is being cancelled. A cancel nobody asked for (the
        event loop shutting down) counts as a restart."""
        key = self._interrupts.get(sid)
        return USER_INTERRUPT_CAUSE if key in ("user", "cancel") else RESTART_CAUSE

    def _after_cancel(self, sid: str, run_seq: int, run: _Run | None) -> None:
        cause = self._cancel_cause(sid)
        cancel = self._interrupts.pop(sid, None) == "cancel"
        if run is not None:
            self._persist_partial(run)
        try:
            # The batch already wrote its results; this covers a cancel that
            # landed before the batch started tracking its calls.
            self.store.repair_dangling_tool_calls(sid, cause, publish=self.events.publish)
        except Exception:
            log.exception("harness session %s: repairing after a cancel failed", sid)
        # Normally the gate has already expired (and audited) its card;
        # this backstop audits only what IT expires (conf20).
        self._expire_cards(sid, cause)
        self.events.flush(sid)
        status = "cancelled" if cancel else "paused"
        if self.db.set_harness_status(sid, status, cause, only_if=BUSY_STATUSES,
                                      run_seq=run_seq):
            self._came_to_rest(sid, status, cause)

    def _persist_partial(self, run: _Run) -> None:
        """A reply cut by the interrupt is kept as an assistant turn marked
        interrupted, with no tool calls. The prompt was sent, so its tokens
        are counted (estimated)."""
        self._keep_partial(run, {"interrupted": True})

    def _keep_partial(self, run: _Run, marker: dict) -> bool:
        """Keep the reply streamed so far as an assistant turn with no tool
        calls, `marker` in its meta and its assistant_turn event, and count
        it (estimated): the prompt, and everything the raw stream generated
        (run.generated_bytes), which includes what is not kept, such as the
        arguments of a call, finished or not (review round 17, conf0).
        True when a turn was stored (there was text to keep)."""
        if not run.streaming:
            return False
        run.streaming = False
        sid = run.sid
        if run.normalizer is not None:
            # Text the middleware was still holding back (a fragment that
            # might have started a tag) is part of what the model wrote.
            # Calls are not taken: an interrupted reply runs nothing.
            for item in run.normalizer.finish():
                if isinstance(item, TextDelta):
                    run.partial_content.append(item.text)
                    self.events.delta(sid, "text_delta", item.text)
                elif isinstance(item, ReasoningDelta):
                    run.partial_reasoning.append(item.text)
                    self.events.delta(sid, "reasoning_delta", item.text)
            run.normalizer = None
        content = ce.storable_text("".join(run.partial_content))
        reasoning = ce.storable_text("".join(run.partial_reasoning))
        self._account_unfinished(run, run.stream_payload or {}, run.generated_bytes)
        if not content and not reasoning:
            return False
        fresh = self._session_or_404(sid)
        meta: dict = {**marker, "prefix_epoch": fresh["prefix_epoch"]}
        if run.stream_label:
            meta["model"] = run.stream_label
        turn = self.db.add_harness_turn(sid, "assistant", content=content or None,
                                        reasoning_content=reasoning or None, meta=meta)
        self.events.publish(sid, "assistant_turn", {
            "step_index": turn["step_index"], "content": turn["content"],
            "reasoning_content": turn["reasoning_content"], "tool_calls": [],
            "usage": None, "cached_tokens": None, "latency_ms": None, **marker})
        self.events.end_turn(sid)
        return True

    def _account_unfinished(self, run: _Run, payload: dict, generated_bytes: int) -> None:
        """Count a request that ended without a usable reply (interrupted,
        or failed after the server began answering): its prompt was sent
        and `generated_bytes` of output were streamed (_raw_parts), but no
        usage was reported, so both are estimated and the session's tokens
        are flagged as an estimate (DESIGN 8.4). The last call's prompt
        count is not known."""
        self._add_estimated_tokens(
            run.sid, estimate_tokens(payload) + ce.estimate_tokens_bytes(generated_bytes),
            last_prompt_tokens=None, last_call_epoch=None)

    def _add_estimated_tokens(self, sid: str, added: int, **updates) -> None:
        """Add an estimated `added` to tokens_used and flag the session's
        tokens as an estimate, with any other `updates` in the same write."""
        fresh = self._session_or_404(sid)
        self.db.update_harness_session(
            sid, tokens_used=_token_total(fresh["tokens_used"], added)[0],
            tokens_estimated=True, **updates)

    def _after_failure(self, sid: str, run_seq: int, exc: Exception) -> None:
        reason = f"internal error: {type(exc).__name__}"
        self._close_open_calls(sid, f"the run stopped on an internal error "
                                    f"({type(exc).__name__})", cause="internal_error")
        self.events.flush(sid)
        self.db.update_harness_session(sid, last_error=reason)
        self.events.publish(sid, "error", {"message": reason})
        if self.db.fail_harness_run_if_current(sid, run_seq, reason):
            self._came_to_rest(sid, "failed", reason)

    def _close_open_calls(self, sid: str, why: str, *, cause: str) -> None:
        """Give every call of the newest assistant turn that has no result
        one that says what is known: "not run" when the event log shows it
        never started, otherwise that its outcome is unknown. Interrupts
        and restarts write their own, more precise results; this covers
        what is left (an internal error, or a run that ended some other
        way).

        Every call is announced (tool_started) before it is executed, so a
        call with no such event did not run. Saying "whether this tool ran
        is unknown" for it sent the model off to check for effects that
        cannot exist (review round 5, conf11). The lookup is the one
        restart recovery uses; when it cannot place an event it counts it
        as started, so the mistake it can make is "unknown" for "not run",
        never the reverse."""
        turns = self.db.list_harness_turns(sid)
        owner = next((t for t in reversed(turns)
                      if t["role"] == "assistant" and t.get("tool_calls")), None)
        if owner is None:
            return
        started, _finished = self.store.tool_events_for_step(sid, owner["step_index"])
        # Ids and names in display form: a call an older build stored with
        # a lone surrogate in its id could not be answered (sqlite refused
        # the id), so every later run failed right here (review round 4,
        # conf10). build_messages renders the call's id the same way, so
        # the request still pairs the call with this result.
        answered = {ce.display_text(t["tool_call_id"]) for t in turns
                    if t["role"] == "tool" and t["step_index"] > owner["step_index"]}
        for call in owner["tool_calls"]:
            call_id, name = ce.display_text(call.get("id")), ce.display_text(call.get("name"))
            if call_id in answered:
                continue
            if call_id in started:
                text = (f"No result: {why}. Whether this tool ran is unknown; check "
                        f"before relying on it or retrying it.")
                ok = None
            else:
                text = f"Not run: this tool was never started ({why})."
                ok = False
            turn = self.db.add_harness_turn(sid, "tool", content=text,
                                            tool_call_id=call_id, tool_name=name,
                                            meta={"synthetic": cause, "ok": ok,
                                                  "started": call_id in started})
            self.events.publish(sid, "tool_result", {
                "call_id": call_id, "name": name, "ok": ok,
                "step_index": turn["step_index"],
                TOOL_EVENT_STEP_KEY: owner["step_index"], "summary": text[:200],
                "synthetic": cause})

    # -- leftover processes after a restart (DESIGN 20.11) -------------------------------------

    def _kill_leftover(self, started: dict) -> str | None:
        """For HarnessStore.recover_after_restart: kill what a dead backend
        left running for one call, if it is still ours, and say what was
        found. Remote processes cannot be reached at startup: None."""
        parts: list[str] = []
        container = started.get("container")
        if isinstance(container, str) and container:
            parts.append(self._docker_kill(container))
        pid, pgid = started.get("pid"), started.get("pgid")
        if started.get("process_kind") in ("local", "docker") \
                and isinstance(pid, int) and isinstance(pgid, int):
            outcome = self._reap(pid=pid, pgid=pgid, start_time=started.get("lstart"))
            template = _LEFTOVER_TEXT.get(outcome)
            if template:
                parts.append(template.format(pid=pid, pgid=pgid))
        parts = [p for p in parts if p]
        return " ".join(parts) or None

    @staticmethod
    def _default_docker_kill(name: str) -> str:
        docker = which_with_fallback("docker") or "docker"
        try:
            done = subprocess.run([docker, "kill", name], capture_output=True, timeout=15.0,
                                  env=scrubbed_env(), check=False)
        except (OSError, subprocess.TimeoutExpired):
            return (f"Whether its sandbox container {name} is still running is unknown "
                    f"(docker kill could not run).")
        if done.returncode == 0:
            return f"Its sandbox container {name} was still running and was killed."
        if b"no such container" in done.stderr.lower():
            return f"Its sandbox container {name} was no longer running."
        return (f"Whether its sandbox container {name} is still running is unknown "
                f"(docker kill failed).")

    # -- aliases ------------------------------------------------------------------------------

    def list(self, *, role: str, limit: int = 100) -> list[dict]:   # noqa: A003 - DESIGN 11.2 name
        return self.list_sessions(role=role, limit=limit)
