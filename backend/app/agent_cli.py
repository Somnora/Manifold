"""manifold-agent — thin-client interactive terminal coding harness CLI (Phase 122).

HARD ARCHITECTURAL RULE (AST-enforced by tests):
This module talks ONLY over HTTP/SSE to a running Manifold backend. It NEVER
imports anything from `app.*` (no orchestrator, no db, no providers, no config)
so every GPU launch, approval, path jail, spend cap, and rescue-first teardown
passes through the backend's single guarded surface.

Usage:
  manifold-agent                                # interactive REPL in cwd
  manifold-agent --model <id> --auto-gpu        # plan -> confirm -> deploy -> code
  manifold-agent --model <id> --auto-gpu --cloud all   # the same, on any cloud
  manifold-agent --remote <instance_id>         # bind workspace to remote GPU
  manifold-agent --resume <session_id>          # resume a persisted harness session
  manifold-agent -p "fix the bug" --json        # headless CI/scriptable one-shot
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import platform
import re
import select
import signal
import sys
import threading
from pathlib import Path
from typing import Any, Callable, Iterator

import httpx
from dotenv import dotenv_values

# -- discovery (zero app.* imports) --------------------------------------------

DEFAULT_BREADCRUMB_PATH = Path.home() / ".config" / "manifold" / "manifold.json"
REST_STATUSES = frozenset({"idle", "completed", "failed", "paused", "cancelled"})
# How long to go on asking when the connection broke: half a minute in all,
# which is enough for a backend that is started again.
WAITS_AFTER_A_BREAK = (0.5, 1, 2, 4, 8, 15)


@contextlib.contextmanager
def on_ctrl_c(handler: Callable) -> Iterator[None]:
    """What Ctrl-C does meanwhile. asyncio.run by itself cancels the main task
    at the first press, which does not end the wait for a typed line, and ends
    the whole program at the second."""
    if threading.current_thread() is not threading.main_thread():
        yield                       # only the main thread may set it
        return
    before = signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


def stop_this() -> Callable:
    """For on_ctrl_c: every press cancels the task that is running now. Who
    catches the CancelledError and goes on has to call `uncancel`."""
    task, loop = asyncio.current_task(), asyncio.get_running_loop()
    return lambda *_: loop.call_soon_threadsafe(task.cancel)


def discover_api_url(
    explicit: str | None = None,
    *,
    breadcrumb_path: Path | None = None,
) -> str:
    """Resolve the running Manifold backend URL: flag -> env -> breadcrumb -> default."""
    if explicit and explicit.strip():
        return explicit.strip().rstrip("/")
    env_url = os.environ.get("MANIFOLD_API_URL", "").strip()
    if env_url:
        return env_url.rstrip("/")
    crumb = breadcrumb_path if breadcrumb_path is not None else DEFAULT_BREADCRUMB_PATH
    try:
        data = json.loads(crumb.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("api_url"), str) and data["api_url"].strip():
            return data["api_url"].strip().rstrip("/")
    except (OSError, ValueError):
        pass
    port = os.environ.get("MANIFOLD_PORT", "8000").strip() or "8000"
    return f"http://127.0.0.1:{port}"


def _candidate_env_files() -> list[Path]:
    # MANIFOLD_DATA_DIR is the variable the backend reads for its data
    # folder (config.py). When it is set it says where the .env is, so no
    # other folder is searched: a token found in some other installation's
    # .env belongs to a different backend.
    override = os.environ.get("MANIFOLD_DATA_DIR", "").strip()
    if override:
        return [Path(override).expanduser() / ".env"]
    paths: list[Path] = []
    sys_name = platform.system()
    if sys_name == "Darwin":
        paths.append(Path.home() / "Library" / "Application Support" / "Manifold" / ".env")
    elif sys_name == "Windows":
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            paths.append(Path(appdata) / "Manifold" / ".env")
    else:
        paths.append(Path.home() / ".local" / "share" / "manifold" / ".env")
    # Dev checkout fallback beside backend/
    repo_root = Path(__file__).resolve().parent.parent.parent
    paths.append(repo_root / ".env")
    paths.append(Path.cwd() / ".env")
    return paths


def discover_token(env_files: list[Path] | None = None) -> str:
    """Resolve MANIFOLD_API_TOKEN from env or .env. Returned only for the
    Authorization header — NEVER printed or logged."""
    env_tok = os.environ.get("MANIFOLD_API_TOKEN", "").strip()
    if env_tok:
        return env_tok
    for candidate in (env_files if env_files is not None else _candidate_env_files()):
        if not candidate.is_file():
            continue
        try:
            vals = dotenv_values(candidate, encoding="utf-8-sig") or {}
            tok = (vals.get("MANIFOLD_API_TOKEN") or "").strip()
            if tok:
                return tok
        except OSError:
            continue
    return ""


# -- SSE parser (pure, stdlib-only) --------------------------------------------


def parse_sse_blocks(lines: Iterator[str]) -> Iterator[tuple[int | None, dict]]:
    """Parse SSE text lines into `(event_id, json_payload)` pairs.
    Skips comments (`: keep-alive`) and malformed JSON lines gracefully."""
    cur_id: int | None = None
    data_lines: list[str] = []
    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            if data_lines:
                joined = "\n".join(data_lines)
                try:
                    parsed = json.loads(joined)
                    if isinstance(parsed, dict):
                        yield cur_id, parsed
                except ValueError:
                    pass
                cur_id = None
                data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("id:"):
            val = line[3:].strip()
            cur_id = int(val) if val.isdigit() else None
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    if data_lines:
        try:
            parsed = json.loads("\n".join(data_lines))
            if isinstance(parsed, dict):
                yield cur_id, parsed
        except ValueError:
            pass


# -- what to print (pure) ------------------------------------------------------

# The backend takes these from both ends of a saved reply (context_engine.
# without_reminders): a small model sometimes echoes the status block.
_STATUS_ECHO = re.compile(r"^\s*<harness_status>[\s\S]*?</harness_status>\s*")
_STATUS_AT_END = "</harness_status>"

# The argument that says most about a tool call, in the order to look.
_HEADLINE_ARGUMENTS = ("command", "path", "pattern", "goal", "op", "checkpoint_id",
                       "subagent_id", "reason")
COMMAND_SHOWN_CHARS = 2000


def unshown_reply_text(shown: str, content: str | None) -> str:
    """What to print after `shown` so that all of `content` is on screen.

    `shown` is the text deltas printed so far; `content` is the saved reply
    that the assistant_turn event carries. The backend deletes a turn's
    delta rows as soon as the turn is saved (events.py, end_turn), so a
    reader that is a moment behind never receives the last deltas. The
    saved reply is the whole answer, and the deltas are only a preview of
    it. When the two cannot be lined up, the whole reply is printed on a
    new line: text shown twice is better than text never shown."""
    if not content:
        return ""
    if not shown:
        return content
    plain = _STATUS_ECHO.sub("", shown)
    for seen in (shown, plain):
        if content.startswith(seen):
            return content[len(seen):]
    if plain.rstrip().endswith(_STATUS_AT_END) and plain.startswith(content):
        return ""                       # what else was shown is only the echo
    if shown.rstrip().endswith(content.rstrip()):
        return ""                       # the backend took a thought off its front
    return "\n" + content


def _one_line(text: str, limit: int) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def summarize_arguments(arguments: Any) -> str:
    """One line that says what a tool call does: its command, its path, or
    (when it has neither) its arguments as JSON. tool_started carries them
    under `arguments`, as an object or, when they did not parse, as text."""
    if isinstance(arguments, str):
        return _one_line(arguments, 120)
    if not isinstance(arguments, dict) or not arguments:
        return ""
    for key in _HEADLINE_ARGUMENTS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return _one_line(value, 120)
    return _one_line(json.dumps(arguments, ensure_ascii=False, sort_keys=True), 120)


def describe_approval(card: dict) -> tuple[str, list[str], str | None]:
    """(headline, detail lines, diff) of a pending approval card.

    A harness card keeps what will run under args.preview (the *_preview
    functions in harness/approvals.py): a command and where it runs, a path
    and its diff, a GPU and its price, an MCP tool and its arguments. An
    Autopilot card keeps its arguments in args itself. Every field the card
    carries is shown; nothing is invented for a field it lacks."""
    args = card.get("args") if isinstance(card.get("args"), dict) else {}
    preview = args.get("preview") if isinstance(args.get("preview"), dict) else None
    body = preview if preview is not None else args
    used: set[str] = {"diff"}
    headline = ""
    command = body.get("command")
    if isinstance(command, str) and command.strip():
        headline = "$ " + command[:COMMAND_SHOWN_CHARS]
        if len(command) > COMMAND_SHOWN_CHARS:
            headline += (f"\n... ({len(command) - COMMAND_SHOWN_CHARS} more characters; "
                         f"view the full card before deciding)")
        used.add("command")
    elif isinstance(body.get("server"), str) and isinstance(body.get("tool"), str):
        headline = f"MCP {body['server']} / {body['tool']}"
        used.update(("server", "tool"))
    else:
        for key in ("path", "op", "deep_model", "checkpoint_id"):
            value = body.get(key)
            if isinstance(value, str) and value.strip():
                headline = f"{key}: {value}"
                used.add(key)
                break
    details: list[str] = []
    for key, value in body.items():
        if key in used or value is None:
            continue
        if key == "brings" and isinstance(value, list):
            # Files that leave the folder: each one is named, none is cut off.
            details += [f"{key}: {_one_line(str(one), 300)}" for one in value]
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        details.append(f"{key}: {_one_line(value, 300)}")
    if preview is not None:
        notes = args.get("preview_notes")
        if notes:
            details.append("preview_notes: " + _one_line(
                notes if isinstance(notes, str) else json.dumps(notes, ensure_ascii=False), 300))
        if args.get("expires_at"):
            # Undecided, the card is denied at this time: part of the decision.
            details.append(f"auto-denies at: {args['expires_at']}")
    if not headline:
        headline = _one_line(json.dumps(body, ensure_ascii=False, sort_keys=True), 200)
        details = [d for d in details if d.startswith(("preview_notes:", "auto-denies at:"))]
    diff = body.get("diff") if isinstance(body.get("diff"), str) else None
    return headline, details, diff


def describe_context(ctx: dict) -> str:
    """The session view's `context`, in words. The window is None when the
    model server did not report one; the harness then works to an assumed
    window (effective_window), which is said as an assumption, and no
    percentage is made up from it."""
    tokens = ctx.get("tokens")
    if tokens is None:
        return "Context: not measured yet."
    count = f"{tokens}" if ctx.get("exact") else f"about {tokens}"
    window = ctx.get("window")
    if window:
        percent = ctx.get("percent")
        used = f" ({percent}% used)" if percent is not None else ""
        return f"Context: {count} of {window} tokens{used}."
    assumed = ctx.get("effective_window")
    if assumed:
        return (f"Context: {count} tokens. The model server did not report its "
                f"window; Manifold assumes {assumed} tokens.")
    return f"Context: {count} tokens. The model's window is not known."


def _names(files: list, most: int = 6) -> str:
    """File names, or rows that name a file under "path", in one line."""
    names = [str(f.get("path")) if isinstance(f, dict) else str(f) for f in files]
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


def describe_checkpoint(cp: dict) -> str:
    """When a checkpoint was saved, and what had changed by then."""
    if cp.get("kind") == "pre_rollback":
        return "saved before an undo"
    when = ("before a helper's work was merged" if cp.get("kind") == "pre_integrate"
            else f"before step {cp.get('step_index')}")
    files = cp.get("files_changed") or []
    return f"{when}, changed by then: {_names(files)}" if files else when


def describe_rollback(res: dict) -> list[str]:
    """The answer of POST .../rollback in words."""
    checkpoint, whole = res.get("checkpoint_id"), res.get("ok") and not res.get("incomplete")
    if not res.get("performed") and whole:
        lines = [f"Nothing to put back: the files are as they were at {checkpoint}. "
                 "/undo goes one step further."]
    else:
        lines = [f"Went back to checkpoint {checkpoint}." if whole else
                 f"Only a part went back to checkpoint {checkpoint}." if res.get("performed") else
                 f"No file was changed: going back to checkpoint {checkpoint} did not work."]
    for label, key in (("Put back", "restored_files"), ("Removed", "removed_files"),
                       ("Not known whether changed", "uncertain_files"),
                       ("Left alone, ignored by git", "kept_ignored"),
                       ("Left alone, a git repository of its own", "skipped_nested")):
        if res.get(key):
            lines.append(f"  {label}: {_names(res[key])}")
    for error in (res.get("errors") or [])[:6]:
        where = f"{error['path']}: " if error.get("path") else ""
        lines.append(f"  Failed: {where}{error.get('error')}")
    if res.get("performed") and res.get("safety_checkpoint_id"):
        lines.append(f"  To take this back: /undo {res['safety_checkpoint_id']}")
    return lines


def describe_swarm(swarm: dict) -> list[str]:
    """The session and its helpers, one line each, helpers below their own."""
    lines: list[str] = []

    def add(node: dict, depth: int) -> None:
        said = [f"{node.get('role')}, {node.get('model_ref')}: {node.get('status')}"]
        if node.get("tokens_used") is not None:
            said.append(f"{node['tokens_used']} tokens")
        if node.get("unmerged_files"):
            said.append(f"files not merged yet: {node['unmerged_files']}")
        # Before Phase 479 a later run that went well did not clear last_error.
        if node.get("last_error") and node.get("status") in ("failed", "paused"):
            said.append(str(node["last_error"]))
        if node.get("diff_error"):
            said.append(str(node["diff_error"]))
        lines.append(f"{'  ' * depth}- {node.get('session_id')}  {'; '.join(said)}")
        if depth and node.get("title"):
            lines.append(f"{'  ' * depth}    {str(node['title'])[:100]}")
        for child in node.get("children") or []:
            add(child, depth + 1)

    add(swarm.get("tree") or {}, 0)
    if not swarm.get("total_subagents"):
        lines.append("No helpers. /swarm <goal> starts one.")
    return lines


def describe_ended(machine: str, rescue: dict | None) -> str:
    """What became of the files of a machine that was ended."""
    said = f"{machine} has ended. "
    if not rescue:
        return said + "Nothing was saved from its disk."
    if rescue.get("files_found") is None:
        return said + f"Nobody could look at its disk before that: {rescue.get('check_error')}"
    places = [p for p in (rescue.get("synced_to"),
                          rescue.get("local_dir") if rescue.get("downloaded") else None) if p]
    lost = len(rescue.get("unsaved") or [])
    if not places:
        lost += (rescue.get("other_files") or {}).get("count") or 0
    if places:
        said += f"The files of its scratch disk are in {' and '.join(places)}. "
    elif not lost:
        said += "There were no files to save on its scratch disk."
    return (said + (("1 file was" if lost == 1 else f"{lost} files were") + " not saved." if lost else "")).strip()


def describe_allows(view: dict) -> list[str]:
    """One line per command this session may run without asking (the
    session view's `command_allows`), or one line saying there are none.
    Each line starts with the number `/allows revoke <number>` takes."""
    allows = view.get("command_allows")
    if not isinstance(allows, list):
        return ["The backend did not report this session's allowed commands."]
    if not allows:
        return ["No command is allowed for this session."]
    lines = ["Commands that run without asking in this session:"]
    for number, allow in enumerate(allows, start=1):
        if not isinstance(allow, dict):
            continue
        by = f", allowed by {allow['granted_by']}" if allow.get("granted_by") else ""
        lines.append(f"  {number}. $ {allow.get('command')}")
        lines.append(f"       in {allow.get('cwd')} ({allow.get('sandbox')}{by})")
    lines.append("Take one back with /allows revoke <number>.")
    return lines


# Why a paused session stopped, and the way on (docs/agent-harness.md,
# "Statuses"). {error} is the session's last_error.
STOP_TEXT = {
    "interrupted_by_restart": "Paused: the backend stopped while this was running. "
                              "Send a message to go on.",
    "step_limit_reached": "Paused: it reached the most model calls one run may make. "
                          "Send a message to go on.",
    "repeated_failure": "Paused: {error} Say what to try instead.",
    "tool_call_not_run": "Paused: {error} Send a message to let it try again, or use a "
                         "model that is better at calling tools.",
    "no_answer": "Paused: {error} Send a message to go on.",
    "token_budget_reached": "Paused: {error} /limit tokens <number> raises one of this "
                            "session; then send a message to go on.",
    "spend_limit_reached": "Paused: {error} /limit gpu <dollars> raises one of this "
                           "session; then send a message to go on.",
    "context_exhausted": "Paused: the conversation no longer fits the model's context "
                         "window. {error} Go on with a model that reads more (/use <model>), "
                         "or fork it from an earlier step.",
    "access_revoked": "Paused: {error} An admin has to restore that access before it can "
                      "go on, or fork the session when the key that created it was revoked.",
}


def describe_stop(view: dict) -> str | None:
    """Why this session paused, in one line. None when it did not pause, or
    when the person at the keyboard interrupted it. (A failure is printed
    from its own `error` event.)"""
    reason = view.get("status_reason")
    if view.get("status") != "paused" or reason == "interrupted_by_user":
        return None
    if reason not in STOP_TEXT:
        return f"Paused: {reason or 'the backend gave no reason'}."
    error = str(view.get("last_error") or "the backend gave no details").strip()
    return STOP_TEXT[reason].format(error=error if error.endswith(".") else error + ".")


def read_limit(typed: str) -> dict | None:
    """What /limit was given, as the route takes it. None: it makes no sense."""
    words = typed.split()
    if len(words) != 2 or words[0] not in ("tokens", "gpu"):
        return None
    kind, amount = words
    field = "token_budget" if kind == "tokens" else "spend_limit_usd"
    if amount == "off":
        return {field: None}
    try:
        number = int(amount.replace(",", "")) if kind == "tokens" else float(amount.lstrip("$"))
    except ValueError:
        return None
    return {field: number} if 0 < number < float("inf") else None


def describe_tokens(view: dict) -> str:
    """The session's token count against its budget. tokens_used is the one
    total the backend keeps (prompt plus completion of every model call);
    it does not keep input and output apart."""
    used = view.get("tokens_used")
    if used is None:
        text = "Session tokens: not reported"
    else:
        text = f"Session tokens: {used}"
        if view.get("tokens_estimated"):
            text += " (partly estimated: a model call reported no usage)"
        everyone = view.get("tokens_used_with_helpers")
        if everyone is not None and everyone != used:
            text += f"; {everyone} with its helpers"
    budget = view.get("token_budget")
    text += f"; budget {budget}" if budget is not None else "; no token budget"
    if view.get("spend_usd") is not None:
        text += f"; GPU spend ${float(view['spend_usd']):.3f}"
    if view.get("spend_limit_usd") is not None:
        text += f" of at most ${float(view['spend_limit_usd']):.2f}"
    return text + "."


def describe_account_spend(summary: dict) -> str:
    """GET /spend/summary in one line. An amount the answer does not carry
    is left out, never shown as $0."""
    parts: list[str] = []
    for key, label in (("today_usd", "today"), ("month_to_date_usd", "month to date"),
                       ("live_burn_usd_per_hour", "running now")):
        value = summary.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parts.append(f"{label} ${float(value):.2f}" + ("/hr" if key.endswith("per_hour") else ""))
    if not parts:
        return "Account GPU spend: not reported."
    text = "Account GPU spend: " + ", ".join(parts) + "."
    unknown = summary.get("rate_unknown_count")
    if isinstance(unknown, int) and unknown > 0:
        text += f" {unknown} launch(es) with no known rate are not in these amounts."
    return text


# -- ANSI terminal renderer (zero extra dependencies) --------------------------


class Renderer:
    """Crisp ANSI output with dimmed thinking, tool banners, colorized diffs,
    and truthful status footers. Automatically plain text when redirected."""

    def __init__(
        self,
        *,
        output_fn: Callable[[str], None] | None = None,
        use_color: bool | None = None,
        json_mode: bool = False,
    ):
        self._out = output_fn or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        if use_color is None:
            use_color = (
                not json_mode
                and not os.environ.get("NO_COLOR")
                and hasattr(sys.stdout, "isatty")
                and sys.stdout.isatty()
            )
        self.use_color = use_color
        self.json_mode = json_mode
        self._in_thinking = False
        self._unfinished = False        # what was written last ended no line
        # The text deltas printed for the reply now streaming.
        self._shown: list[str] = []
        # Calls whose "-> tool" line is printed and whose result is not.
        self._announced: set[str] = set()

    def _c(self, code: str, text: str) -> str:
        if not self.use_color:
            return text
        return f"\033[{code}m{text}\033[0m"

    def write(self, text: str) -> None:
        if text and not self.json_mode:
            self._out(text)
            self._unfinished = not text.endswith("\n")

    def line(self, text: str = "") -> None:
        """One line of its own, also after a reply that broke off."""
        self.write("\n" * self._unfinished + text + "\n")

    def banner(self, title: str, detail: str = "") -> None:
        head = self._c("1;36", f"[manifold-agent] {title}")
        self.line(f"{head}" + (f"  {self._c('2', detail)}" if detail else ""))

    def error(self, message: str) -> None:
        self.line(self._c("1;31", f"Error: {message}"))

    def warn(self, message: str) -> None:
        self.line(self._c("33", f"Note: {message}"))

    def dim(self, text: str) -> None:
        self.line(self._c("2", text))

    def thinking_delta(self, text: str) -> None:
        if not text:
            return
        if not self._in_thinking:
            self._in_thinking = True
            self.write(self._c("2;3", "\n[thinking] "))
        self.write(self._c("2;3", text))

    def end_thinking(self) -> None:
        if self._in_thinking:
            self._in_thinking = False
            self.write("\n")

    def text_delta(self, text: str) -> None:
        if not text:
            return
        self.end_thinking()
        self._shown.append(text)
        self.write(text)

    def finish_assistant(self, content: str | None) -> None:
        """The reply is saved. Print the part of it the deltas did not show
        (unshown_reply_text says why there is one)."""
        self.end_thinking()
        shown = "".join(self._shown)
        self._shown = []
        rest = unshown_reply_text(shown, content)
        if rest:
            self.write(rest)
        if shown or rest:
            self.write("\n")

    def tool_started(self, name: str, data: dict) -> None:
        # A call that starts a process is announced twice: once when it
        # starts, once more with the process id. One line per call.
        call_id = data.get("call_id")
        if isinstance(call_id, str) and call_id:
            if call_id in self._announced:
                return
            self._announced.add(call_id)
        self.end_thinking()
        if self._shown:
            # A reply cut off before its turn was saved: end its line.
            self.write("\n")
            self._shown = []
        summary = summarize_arguments(data.get("arguments"))
        label = self._c("1;34", f"-> tool: {name}")
        extra = f"  {self._c('2', summary)}" if summary else ""
        self.line(f"{label}{extra}")

    def tool_result(self, name: str, ok: bool | None, summary: str, diff: str | None = None,
                    call_id: str | None = None) -> None:
        if call_id:
            self._announced.discard(call_id)
        if ok is True:
            tag = self._c("32", "ok")
        elif ok is False:
            tag = self._c("31", "failed")
        else:
            tag = self._c("33", "unknown")
        short = (summary or "").strip().splitlines()[0][:140] if summary else ""
        self.line(f"   [{tag}] {name}" + (f": {short}" if short else ""))
        if diff:
            self.render_diff(diff)

    def render_diff(self, diff_text: str) -> None:
        lines = diff_text.splitlines()
        shown = lines[:80]
        for ln in shown:
            if ln.startswith("+++") or ln.startswith("---") or ln.startswith("diff --git"):
                self.line("   " + self._c("1", ln))
            elif ln.startswith("@@"):
                self.line("   " + self._c("36", ln))
            elif ln.startswith("+"):
                self.line("   " + self._c("32", ln))
            elif ln.startswith("-"):
                self.line("   " + self._c("31", ln))
            else:
                self.line("   " + self._c("2", ln))
        if len(lines) > 80:
            self.line(self._c("2", f"   ... ({len(lines) - 80} more diff lines omitted)"))

    def status_footer(
        self,
        view: dict,
        *,
        tok_per_sec: float | None = None,
        hourly_cost_usd: float | None = None,
    ) -> None:
        parts = [f"model: {view.get('model_ref') or '?'}"]
        if tok_per_sec is not None:
            parts.append(f"{tok_per_sec:.1f} tok/s")
        cache = view.get("cache") or {}
        last_prompt = cache.get("last_prompt_tokens")
        last_cached = cache.get("last_cached_tokens")
        if last_prompt and last_cached is not None and last_prompt > 0:
            pct = round(100.0 * float(last_cached) / float(last_prompt), 1)
            parts.append(f"cache: {pct}%")
        ctx = view.get("context") or {}
        if ctx.get("percent") is not None:
            parts.append(f"ctx: {ctx['percent']}%")
        elif ctx.get("tokens") is not None:
            # No window reported by the model server: the count, no percent.
            parts.append(f"ctx: {ctx['tokens']} tok")
        if hourly_cost_usd is not None:
            parts.append(f"gpu: ${hourly_cost_usd:.2f}/hr")
        elif view.get("spend_usd") is not None:
            parts.append(f"spend: ${float(view['spend_usd']):.3f}")
        self.line(self._c("2", "─ " + " | ".join(parts) + " ─"))
        did = view.get("did")
        if did and view.get("status") in ("completed", "failed", "paused"):
            # Manifold's own record, beside what the model just said.
            say = self.warn if did.get("failed_edits") else self.line
            say(f"What this run did: {did['text']}")
        stopped = describe_stop(view)
        if stopped is not None:
            self.warn(stopped)


# -- HTTP thin client ----------------------------------------------------------


class CliHttpError(Exception):
    def __init__(self, status: int, detail: str):
        self.status = status
        self.detail = detail
        super().__init__(f"HTTP {status}: {detail}")


def _refusal(detail: Any) -> Any:
    """A refusal as a sentence. For arguments that a route does not take,
    FastAPI's `detail` is a list of {loc, msg, ...}."""
    if not (isinstance(detail, list) and detail
            and all(isinstance(e, dict) and "msg" in e for e in detail)):
        return detail
    return "; ".join(
        ": ".join(filter(None, (
            ".".join(str(part) for part in e.get("loc", ())
                     if part not in ("body", "query", "path")),
            str(e["msg"]))))
        for e in detail)


def _extract_error(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            detail = _refusal(body.get("detail"))
            if isinstance(detail, str):
                return detail
            if isinstance(body.get("error"), dict) and isinstance(body["error"].get("message"), str):
                return body["error"]["message"]
            if isinstance(body.get("error"), str):
                return body["error"]
    except ValueError:
        pass
    return (resp.text or f"HTTP {resp.status_code}").strip()[:300]


def drop_typed_ahead() -> bool:
    """Throw away what was typed or pasted and not read yet. True when a
    whole line was among it. Only in a terminal: what a program sends through
    a pipe is meant to be read later."""
    if not sys.stdin or not sys.stdin.isatty():
        return False
    try:
        import termios
    except ImportError:             # Windows
        import msvcrt
        typed = ""
        while msvcrt.kbhit():
            typed += msvcrt.getwch()
        return "\r" in typed
    waiting = bool(select.select([sys.stdin], [], [], 0)[0])
    termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return waiting


def use_line_editor() -> Callable[[str], None] | None:
    """Python's own line editor for every question from here on: the arrow
    keys, earlier messages with the up key, and lines of more than 1,024
    characters, which a Mac's terminal does not let through by itself.
    Returns what adds a line to the earlier ones. None on Windows, whose
    console has all this already, and where there is no terminal."""
    if not (sys.stdin and sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    try:
        import readline
    except ImportError:
        return None
    readline.set_auto_history(False)        # not the answers to questions
    return readline.add_history


def rest_of_a_paste() -> str:
    """The other lines of a text that was pasted, also a last one that has no
    line end yet. "" when nothing but empty lines is waiting (Enter pressed
    twice). On Windows it is always "": there each line of a paste is a
    message of its own."""
    if not sys.stdin or not sys.stdin.isatty():
        return ""
    try:
        import termios
        import tty
    except ImportError:
        return ""
    fd, got = sys.stdin.fileno(), b""
    before = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)      # or an unfinished line stays hidden
        while select.select([fd], [], [], 0.05)[0]:
            part = os.read(fd, 65536)
            if not part:
                break
            got += part
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, before)
    text = got.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")
    return text if text.strip() else ""


_MAY_HAPPEN = "What you asked for may still happen: look before you ask again. "


class AgentCLI:
    """Thin-client controller for `manifold-agent` (strictly HTTP/SSE)."""

    def __init__(
        self,
        *,
        api_url: str,
        token: str = "",
        client: httpx.AsyncClient | None = None,
        input_fn: Callable[[str], str] | None = None,
        output_fn: Callable[[str], None] | None = None,
        use_color: bool | None = None,
        json_mode: bool = False,
        use_sse: bool = True,
    ):
        self.api_url = api_url.rstrip("/")
        self._headers: dict[str, str] = {}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"
        self._owns_client = client is None
        self._is_manifold = not self._owns_client
        self._client = client or httpx.AsyncClient(
            base_url=self.api_url,
            timeout=httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0),
        )
        self._read_line = input_fn or input
        self._remember: Callable[[str], None] | None = None
        self.ui = Renderer(output_fn=output_fn, use_color=use_color, json_mode=json_mode)
        self.json_mode = json_mode
        self.use_sse = use_sse
        self.session_id: str | None = None
        self.cursor: int = 0

    def _input(self, prompt: str) -> str:
        with on_ctrl_c(signal.default_int_handler):     # KeyboardInterrupt, here
            return self._read_line(prompt)

    def _next_message(self) -> str:
        """The next line, or all of a text that was pasted. Each of its lines
        used to be a message of its own, so the model was asked about the
        first line of an error, then about the second, and each was paid for."""
        text = self._input("manifold> ")
        rest = "" if text.startswith("/") else rest_of_a_paste()
        if not rest and text.strip() and self._remember:
            self._remember(text)
        while rest:
            self.ui.line(rest.rstrip("\n"))         # the terminal has not shown it
            text += "\n" + rest
            self.ui.dim(f"{len(text.strip().splitlines())} lines pasted. Enter sends them, "
                        "what you type is added, Ctrl-C drops them.")
            try:
                text = text.rstrip("\n") + "\n" + self._input("... ")
            except KeyboardInterrupt:
                self.ui.line("")
                return ""
            rest = rest_of_a_paste()
        return text.strip()

    def _decide(self, question: str) -> str:
        """The answer to a question that spends money or runs something. It
        has to come after the question: a line that was pasted, or typed too
        early, approved a command that nobody had seen."""
        if drop_typed_ahead():
            self.ui.warn("What was typed before this question is not its answer, "
                         "and was dropped.")
        return self._input(question).strip().lower()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _unreachable(self, exc: httpx.HTTPError) -> str:
        return (f"cannot reach Manifold backend at {self.api_url} "
                f"({exc.__class__.__name__}: {exc}). "
                f"Start the backend or run `manifold-doctor`.")

    async def _req(self, method: str, path: str, *, json_body: dict | None = None,
                   params: dict | None = None) -> dict:
        try:
            if not self._is_manifold:
                # Asked without the token: when Manifold does not run, another
                # program may have its port.
                try:
                    health = (await self._client.get("/health", timeout=10.0)).json()
                except ValueError:
                    health = None
                if not isinstance(health, dict) or "mock" not in health:
                    raise CliHttpError(
                        0, f"another program answers at {self.api_url}, not Manifold. "
                           f"Start Manifold, or name its address with --api-url.")
                self._is_manifold = True
            resp = await self._client.request(
                method, path, json=json_body, params=params, headers=self._headers
            )
        except (httpx.ReadTimeout, httpx.WriteTimeout) as exc:
            # Not sent when it hung at the question who is there.
            raise CliHttpError(
                0,
                f"Manifold at {self.api_url} is there but does not answer. "
                + (_MAY_HAPPEN if self._is_manifold else "Nothing was sent. ")
                + "Do not start a second one; `manifold-doctor` says more.",
            ) from exc
        except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError) as exc:
            if method == "GET" or not self._is_manifold:
                raise CliHttpError(0, self._unreachable(exc)) from exc
            raise CliHttpError(
                0, f"Manifold at {self.api_url} was gone before it answered. {_MAY_HAPPEN}"
            ) from exc
        except httpx.HTTPError as exc:
            raise CliHttpError(0, self._unreachable(exc)) from exc
        if resp.status_code >= 400:
            raise CliHttpError(resp.status_code, _extract_error(resp))
        try:
            data = resp.json()
        except ValueError:
            data = {}
        return data if isinstance(data, dict) else {"data": data}

    # -- model selection & --auto-gpu -----------------------------------------

    async def pick_default_model(self) -> str:
        """The first ready model: /v1/models, then /brains (which also has
        the local engines the gateway does not list unless asked to). Never
        one that a paid API may answer: that takes `--model`.

        A backend that cannot be reached, or that refuses the token, is
        reported as that. "No ready model" would send the reader off to
        start a model server when what is missing is Manifold or its token."""
        failures: list[CliHttpError] = []
        paid: list[str] = []
        for path in ("/v1/models", "/brains"):
            try:
                body = await self._req("GET", path)
            except CliHttpError as exc:
                if exc.status in (0, 401, 403):
                    raise
                failures.append(exc)
                continue
            if path == "/v1/models":
                paid = [str(m["id"]) for m in body.get("data") or [] if m.get("paid_api")]
                chosen = self._first_listed(body)
            else:
                chosen = self._first_ready_brain(body)
            if chosen:
                return chosen
        if len(failures) == 2:
            raise failures[0]          # neither list could be read: say why
        if paid:
            raise CliHttpError(
                404,
                f"Every model that is ready can be billed by a paid API: {', '.join(paid)}. "
                f"To use one, name it: `--model {paid[0]}`.",
            )
        raise CliHttpError(
            404,
            "No model is ready. Start a local model (Ollama, LM Studio, or a local runner "
            "from the dashboard's Models page), serve one on a GPU "
            "(`--model <id> --auto-gpu`), or name one with `--model <ref>`.",
        )

    @staticmethod
    def _first_listed(body: dict) -> str | None:
        for item in body.get("data") or []:
            if isinstance(item, dict) and item.get("id") and not item.get("paid_api"):
                return str(item["id"])
        return None

    @staticmethod
    def _first_ready_brain(body: dict) -> str | None:
        for brain in body.get("brains") or []:
            if not (isinstance(brain, dict) and brain.get("ready") and brain.get("ref")):
                continue
            ref = str(brain["ref"])
            # A CLI brain cannot run a harness session, and a paid frontier
            # API is never chosen for the user: both need `--model`.
            if ref.startswith(("cli:", "api:")):
                continue
            return ref
        return None

    async def auto_gpu_deploy(
        self,
        model_id: str,
        *,
        cloud: str | None = None,
        assume_yes: bool = False,
        poll_interval: float = 1.5,
        max_wait_seconds: float = 1800.0,
    ) -> dict:
        """Plan via POST /models/plan -> show the machine & $/hr -> confirm ->
        POST /models/deploy -> wait until the model answers. A machine that
        runs already and has room is used, not a second one paid for. `cloud`:
        where to look, "all" for each one; None is the account's default."""
        plan = await self._req("POST", "/models/plan", json_body={
            "model_id": model_id,
            "workload": "agent",
            **({"provider": cloud} if cloud else {}),
        })
        hw = plan.get("hardware") or {}
        mem = plan.get("memory") or {}
        rate = plan.get("hourly_cost_usd")
        price = f"${float(rate):.2f}/hr" if rate is not None else "an unknown price"
        running = hw.get("instance_id") if hw.get("kind") == "existing" else None
        self.ui.banner("GPU Serving Plan", model_id)
        if hw:
            machine = f"{hw.get('instance_type')} ({hw.get('provider')})"
            if running:
                self.ui.line(f"  machine:   {running}, a {machine} that runs already")
                self.ui.line(f"  est cost:  nothing on top of the {price} it costs now")
            else:
                self.ui.line(f"  machine:   a new {machine}")
                self.ui.line(f"  est cost:  {price}")
            self.ui.line(f"  engine:    {plan.get('engine')}")
        if mem.get("total_required_gb") is not None and mem.get("capacity_gb") is not None:
            self.ui.line(f"  memory:    {mem['total_required_gb']:.0f} GB needed, "
                         f"{mem['capacity_gb']:.0f} GB usable ({mem.get('verdict')})")
        notes = [str(note) for note in plan.get("warnings") or []]
        if not plan.get("deployable"):
            raise CliHttpError(409, "not deployable: " + ("; ".join(notes) or "no machine fits")
                               + ("" if cloud or plan.get("candidates") else
                                  ". --cloud <name> looks at another cloud, "
                                  "--cloud all at each one"))
        for note in notes:
            self.ui.warn(note)

        if not assume_yes:
            try:
                ans = self._decide("Deploy and serve this model? [y/N]: ")
            except EOFError:
                raise CliHttpError(0, "nobody is there to say yes: --yes says it beforehand"
                                   ) from None
            if ans not in ("y", "yes"):
                raise CliHttpError(0, "aborted by user before GPU deployment")

        deploy_body: dict[str, Any] = {
            "model_id": model_id,
            "purpose": f"manifold-agent --auto-gpu ({model_id})",
            "workload": "agent",
        }
        if running:
            deploy_body["target_instance_id"] = running
        else:
            deploy_body.update(auto_launch=True, provider=hw.get("provider"),
                               instance_type=hw.get("instance_type"))
        deployed = await self._req("POST", "/models/deploy", json_body=deploy_body)
        launch_id = (deployed.get("launch") or {}).get("id")
        self.ui.line("  deploy accepted; waiting until the model answers...")
        try:
            async with asyncio.timeout(max_wait_seconds):
                await self._until_it_answers(
                    model_id, deployed["task"]["id"], launch_id, poll_interval)
        except TimeoutError:
            raise CliHttpError(504, f"{model_id} does not answer yet. "
                                    + self._what_runs_on(launch_id, price)) from None
        except asyncio.CancelledError:
            self.ui.warn("No longer waiting. " + self._what_runs_on(launch_id, price))
            raise
        return deployed

    @staticmethod
    def _what_runs_on(launch_id: str | None, price: str) -> str:
        """The deploy goes on without this program, and so does its price."""
        return ("It goes on loading"
                + (f", on a machine at {price} (launch {launch_id})" if launch_id else "")
                + ". Manifold's Machines page shows it and can end it.")

    async def _until_it_answers(self, model_id: str, task_id: str,
                                launch_id: str | None, poll_interval: float) -> None:
        """Returns when the server of this very job answers. Another model
        that is ready says nothing about it."""
        said = None
        while True:
            try:
                if launch_id:
                    launch = await self._req("GET", f"/launches/{launch_id}")
                    if launch.get("status") in ("failed", "terminated"):
                        raise CliHttpError(502, f"the launch of its machine {launch['status']}: "
                                                f"{launch.get('error') or 'no reason on record'}")
                task = await self._req("GET", f"/tasks/{task_id}")
                if task.get("status") in ("failed", "succeeded", "skipped"):
                    raise CliHttpError(502, f"its server ended ({task['status']}): "
                                            f"{task.get('error') or 'no reason on record'}")
                why = task.get("waiting_reason")
                if why and why != said:
                    said = why
                    self.ui.line(f"  {why}")
                if task.get("status") == "running":
                    model = await self._req(
                        "GET", f"/instances/{task['instance_id']}/model",
                        params={"port": (task.get("parameters") or {}).get("port")})
                    if (model.get("task_id") == task_id and model.get("ready")
                            and model.get("agent_probe") == "done"):
                        self.ui.line(f"  ready: {model_id}")
                        if not model.get("agent_ready"):
                            self.ui.warn("it answers, but an agent cannot work with it: "
                                         f"{model.get('probe_error')}")
                        return
            except CliHttpError as exc:
                if 400 <= exc.status < 500 or exc.status == 502:
                    raise
                # No answer this time (Manifold is starting again): ask again.
            await asyncio.sleep(poll_interval)

    # -- session setup & event streaming ---------------------------------------

    async def open_or_resume_session(
        self,
        *,
        model: str | None = None,
        resume_id: str | None = None,
        remote_instance_id: str | None = None,
        workspace_root: str | None = None,
        no_workspace: bool = False,
        initial_message: str | None = None,
        deep_model: str | None = None,
        swarm: bool = False,
        sandbox: str = "auto",
        sandbox_image: str | None = None,
        mcp_servers: list[str] | None = None,
        limits: dict | None = None,
    ) -> dict:
        if resume_id:
            view = await self._req("GET", f"/harness/sessions/{resume_id}")
            self.session_id = view["id"]
            # Advance cursor past existing events so we don't replay stale history.
            ev = await self._req(
                "GET", f"/harness/sessions/{self.session_id}/events",
                params={"stream": "false", "after": 0, "wait_seconds": 0},
            )
            self.cursor = int(ev.get("next_after") or 0)
            if model:
                await self._use_model(model)
            if limits:
                await self._req("PUT", f"/harness/sessions/{self.session_id}/limits",
                                json_body=limits)
            if view.get("status") == "paused":
                view = await self._req("POST", f"/harness/sessions/{self.session_id}/resume", json_body={})
            if initial_message:
                await self._req(
                    "POST", f"/harness/sessions/{self.session_id}/messages",
                    json_body={"content": initial_message},
                )
            return view

        chosen_model = model or await self.pick_default_model()
        if no_workspace:
            wk = "none"
            wroot = None
            iid = None
        elif remote_instance_id:
            wk = "remote_gpu"
            wroot = workspace_root          # without one the backend takes the scratch disk
            iid = remote_instance_id
        else:
            wk = "local"
            wroot = str(Path(workspace_root or os.getcwd()).resolve())
            iid = None

        body: dict[str, Any] = {
            "model": chosen_model,
            "workspace_kind": wk,
            "swarm": swarm,
        }
        if wroot is not None:
            body["workspace_root"] = wroot
        if iid is not None:
            body["instance_id"] = iid
        if initial_message:
            body["message"] = initial_message
        if deep_model:
            body["model_tier_policy"] = {"deep_model": deep_model}
        if sandbox != "auto":
            body["sandbox"] = sandbox
        if sandbox_image:
            body["sandbox_image"] = sandbox_image
        if mcp_servers:
            body["mcp_servers"] = mcp_servers
        body.update(limits or {})

        view = await self._req("POST", "/harness/sessions", json_body=body)
        self.session_id = view["id"]
        self.cursor = 0
        return view

    async def interrupt_session(self, *, cancel: bool = False) -> dict | None:
        if not self.session_id:
            return None
        try:
            return await self._req(
                "POST",
                f"/harness/sessions/{self.session_id}/interrupt",
                json_body={"cancel": cancel},
            )
        except CliHttpError:
            return None

    def _leave_pending(self, cid: str) -> bool:
        self.ui.line(
            f"  Pending approval id={cid}. Approve in the Manifold dashboard "
            f"or resume interactively (`manifold-agent --resume {self.session_id}`)."
        )
        return False

    async def handle_pending_approvals(self, *, interactive: bool) -> bool:
        """Process any pending approval cards for this session.
        Returns True if all cards were decided, False if left pending (headless)."""
        if not self.session_id:
            return True
        pending_resp = await self._req("GET", "/approvals/pending")
        cards = [
            c for c in (pending_resp.get("approvals") or [])
            if isinstance(c, dict) and c.get("run_id") == f"harness:{self.session_id}"
        ]
        if not cards:
            return True
        for card in cards:
            cid = card["id"]
            action = card.get("action") or "action"
            args = card.get("args") if isinstance(card.get("args"), dict) else {}
            tool = args.get("tool")
            headline, details, diff = describe_approval(card)
            self.ui.warn(f"Approval required ({action})" + (f" for {tool}" if tool else "") + ":")
            for text in headline.splitlines():
                self.ui.line(f"    {text}")
            for text in details:
                self.ui.dim(f"    {text}")
            if diff:
                self.ui.render_diff(diff)
            if not interactive:
                return self._leave_pending(cid)
            # Phase 126: the backend says on the card whether this command
            # may be allowed for the rest of the session. No field, no offer.
            can_allow = args.get("session_allow") is True
            if can_allow:
                self.ui.dim("    [s] approves it and stops asking for this exact command in "
                            "this folder for the rest of the session. It then runs whatever "
                            "the files say at that moment, including files the agent changed.")
            prompt = ("[a]pprove once / [s] approve for this session / [d]eny / [v]iew full: "
                      if can_allow else "[a]pprove / [d]eny / [v]iew full: ")
            while True:
                try:
                    choice = self._decide(prompt)
                except EOFError:            # the input is closed: nobody decides here
                    return self._leave_pending(cid)
                if choice in ("v", "view"):
                    self.ui.line(json.dumps(card, indent=2, sort_keys=True))
                    continue
                if choice in ("s", "session"):
                    if not can_allow:
                        self.ui.line("  this command cannot be allowed for the session; "
                                     "enter 'a', 'd', or 'v'")
                        continue
                    await self._req("POST", f"/approvals/{cid}",
                                    json_body={"approve": True, "allow_for_session": True})
                    self.ui.line(f"  approved, and allowed for this session ({cid}). "
                                 "/allows lists and revokes.")
                    break
                if choice in ("a", "approve", "y", "yes"):
                    await self._req("POST", f"/approvals/{cid}", json_body={"approve": True})
                    self.ui.line(f"  approved ({cid})")
                    break
                if choice in ("d", "deny", "n", "no"):
                    await self._req("POST", f"/approvals/{cid}", json_body={"approve": False})
                    self.ui.line(f"  denied ({cid})")
                    break
                self.ui.line("  enter 'a', 's', 'd', or 'v'" if can_allow
                             else "  enter 'a', 'd', or 'v'")
        return True

    def _render_event(self, ev: dict) -> None:
        kind = ev.get("kind") or ""
        data = ev.get("data") or {}
        if kind == "reasoning_delta":
            self.ui.thinking_delta(str(data.get("text") or ""))
        elif kind == "text_delta":
            self.ui.text_delta(str(data.get("text") or ""))
        elif kind == "assistant_turn":
            self.ui.finish_assistant(data.get("content"))
        elif kind == "tool_started":
            self.ui.tool_started(str(data.get("name") or "tool"), data)
        elif kind == "tool_result":
            self.ui.tool_result(
                str(data.get("name") or "tool"),
                data.get("ok"),
                str(data.get("summary") or ""),
                diff=data.get("diff"),
                call_id=data.get("call_id") if isinstance(data.get("call_id"), str) else None,
            )
        elif kind == "approval_skipped":
            # Phase 126: a command ran with no card. Never silently.
            if data.get("reason") == "session_allow":
                self.ui.dim(f"  not asked: allowed for this session by "
                            f"{data.get('granted_by')} (/allows to review)")
        elif kind == "tier_escalated":
            self.ui.warn(
                f"Escalated turn to deep model {data.get('deep_model')} "
                f"({data.get('reason') or 'tier policy'})"
            )
        elif kind == "tier_escalation_failed":
            self.ui.warn(f"The deep model {data.get('deep_model')} did not take the turn: "
                         f"{data.get('message') or ''} {data.get('fast_model')} goes on.")
        elif kind == "tier_escalation_armed":
            self.ui.warn(
                f"Auto-escalation armed for next turn -> {data.get('deep_model')} "
                f"({data.get('reason')})"
            )
        elif kind == "model_retry":
            self.ui.finish_assistant(None)      # the reply starts from the beginning
            self.ui.warn(("The session waits for its model. "
                          if data.get("code") == "model_loading" else
                          "The model gives no answer, and is asked again in "
                          f"{float(data.get('wait_seconds') or 0):.0f}s: ")
                         + str(data.get("message") or ""))
        elif kind == "machine_waiting":
            self.ui.warn(f"The machine does not answer ({data.get('message')}). "
                         f"The session goes on when it does.")
        elif kind == "compaction":
            self.ui.warn("Context compacted to preserve prompt window.")
        elif kind == "error":
            self.ui.error(str(data.get("message") or "session error"))

    async def follow_until_settled(self, *, interactive: bool) -> dict:
        """Stream events for the current session until it settles at rest.
        Handles inline approvals and graceful Ctrl-C interrupts."""
        assert self.session_id is not None
        sid = self.session_id
        try:
            with on_ctrl_c(stop_this()):
                while True:
                    try:
                        if self.use_sse:
                            await self._consume_sse_pass(sid, interactive=interactive)
                        else:
                            settled = await self._consume_poll_pass(sid, interactive=interactive)
                            if settled:
                                break
                        view = await self._req("GET", f"/harness/sessions/{sid}")
                    except (httpx.HTTPError, CliHttpError) as exc:
                        if isinstance(exc, CliHttpError) and exc.status:
                            raise               # an answer, and it was no
                        view = await self._after_a_break(sid)
                    status = view.get("status")
                    if status == "waiting_approval":
                        decided = await self.handle_pending_approvals(interactive=interactive)
                        if not decided:
                            return view
                        continue
                    if status in REST_STATUSES and not view.get("running"):
                        return view
                    await asyncio.sleep(0.05)
        except (KeyboardInterrupt, asyncio.CancelledError):
            asyncio.current_task().uncancel()
            self.ui.warn("Interrupting session cleanly (Ctrl-C)...")
            await self.interrupt_session(cancel=False)
            return await self._req("GET", f"/harness/sessions/{sid}")
        return await self._req("GET", f"/harness/sessions/{sid}")

    async def _after_a_break(self, sid: str) -> dict:
        """The connection broke while a session ran: Manifold was started
        again, or this computer slept. The session is kept there, so ask how
        it is (a broken stream used to end this program with a traceback)."""
        self.ui.warn("The connection to Manifold broke. Trying again.")
        # Another program may have its port by now, and must not get the token.
        self._is_manifold = False
        problem = ""
        for seconds in WAITS_AFTER_A_BREAK:
            await asyncio.sleep(seconds)
            try:
                return await self._req("GET", f"/harness/sessions/{sid}")
            except CliHttpError as exc:
                if exc.status:
                    raise
                problem = exc.detail
        raise CliHttpError(0, f"{problem} The session is kept: go on later with "
                              f"`manifold-agent --resume {sid}`.")

    async def _consume_poll_pass(self, sid: str, *, interactive: bool) -> bool:
        page = await self._req(
            "GET",
            f"/harness/sessions/{sid}/events",
            params={"stream": "false", "after": self.cursor, "wait_seconds": 1.0},
        )
        for ev in page.get("events") or []:
            eid = ev.get("id")
            if isinstance(eid, int) and eid > self.cursor:
                self.cursor = eid
            self._render_event(ev)
        if isinstance(page.get("next_after"), int) and page["next_after"] > self.cursor:
            self.cursor = page["next_after"]
        status = page.get("status")
        if status == "waiting_approval":
            decided = await self.handle_pending_approvals(interactive=interactive)
            if not decided:
                return True
            return False
        if (status in REST_STATUSES
                and page.get("status_reason") != "waiting_for_rollback"
                and not page.get("more")):
            return True
        return False

    async def _consume_sse_pass(self, sid: str, *, interactive: bool) -> None:
        url = f"/harness/sessions/{sid}/events"
        params = {"stream": "true", "after": self.cursor, "max_seconds": 60}
        async with self._client.stream(
            "GET", url, params=params, headers=self._headers
        ) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode(errors="replace")
                raise CliHttpError(resp.status_code, body[:300])
            cur_id: int | None = None
            data_lines: list[str] = []
            async for raw_line in resp.aiter_lines():
                line = raw_line.rstrip("\r\n")
                if not line:
                    if data_lines:
                        try:
                            ev = json.loads("\n".join(data_lines))
                        except ValueError:
                            ev = None
                        if isinstance(ev, dict):
                            if cur_id is not None and cur_id > self.cursor:
                                self.cursor = cur_id
                            elif isinstance(ev.get("id"), int) and ev["id"] > self.cursor:
                                self.cursor = ev["id"]
                            self._render_event(ev)
                            kind = ev.get("kind")
                            status = (ev.get("data") or {}).get("status")
                            if kind == "approval_requested" or (
                                kind == "session_status" and status == "waiting_approval"
                            ):
                                return
                            if kind == "session_status" and status in REST_STATUSES:
                                return
                        cur_id = None
                        data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("id:"):
                    val = line[3:].strip()
                    cur_id = int(val) if val.isdigit() else None
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip(" "))

    async def _use_model(self, model: str) -> None:
        """The session goes on with this model. No change when it has it."""
        res = await self._req("PUT", f"/harness/sessions/{self.session_id}/model",
                              json_body={"model": model})
        if res["model_ref"] != res["previous_model_ref"]:
            self.ui.line(f"This session goes on with {res['model_ref']}, "
                         f"no longer with {res['previous_model_ref']}.")

    # -- REPL slash commands ---------------------------------------------------

    def _name_silent_clouds(self, fleet: dict) -> None:
        """Say which clouds did not answer: "none running" about the others
        must not be read as being about them."""
        for cloud in fleet.get("clouds_not_answering") or []:
            on_record = len(cloud.get("on_record") or [])
            self.ui.warn(
                f"{cloud.get('name') or cloud.get('provider')} did not say what is running there "
                f"({cloud.get('problem')})."
                + (f" {on_record} launch(es) there may be running and billing."
                   if on_record else ""))
        for box in fleet.get("turned_off") or []:
            self.ui.warn(
                f"{box.get('name') or box.get('id')} is turned off, not deleted: "
                f"its disk still costs money, and its files are on it.")

    async def handle_slash_command(self, raw: str) -> str:
        """Execute one REPL slash command. Returns 'exit' to leave the REPL,
        or 'continue' to stay in the loop."""
        parts = raw.strip().split(None, 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit"):
            return "exit"

        if cmd == "/help":
            self.ui.line(
                "Slash commands:\n"
                "  /model [name]         list the models that are ready, or let this one take the next turn\n"
                "  /use <name>           go on with another model from here\n"
                "  /gpu                  show live GPU instances, $/hr, and local runners\n"
                "  /swarm [goal]         list the session's helpers, or start one that writes code\n"
                "  /diff                 show files changed across session checkpoints\n"
                "  /undo [checkpoint_id] undo the last change (again: the one before), or go to a checkpoint\n"
                "  /compact              show context usage and compaction status\n"
                "  /cost                 show session token budget, cache %, and live GPU spend\n"
                "  /limit tokens|gpu N   pause the session after N tokens, or once the GPUs it started\n"
                "                        cost N dollars (off: no limit)\n"
                "  /allows [revoke N]    list the commands allowed for this session, or take one back\n"
                "  /teardown [save-here] saves the files of the session's GPU instance and ends it;\n"
                "                        save-here copies them to the computer that runs Manifold\n"
                "                        (add lose-home-files if those may be deleted)\n"
                "  /clients [name]       print copy-paste wiring for claude-code/codex/opencode/aider/cursor/curl\n"
                "  /exit                 leave manifold-agent (the session is kept: --resume goes on with it)"
            )
            return "continue"

        if cmd == "/model":
            if arg and self.session_id:
                res = await self._req(
                    "PUT",
                    f"/harness/sessions/{self.session_id}/tier-policy",
                    json_body={"deep_model": arg, "escalate_next_turn": True,
                               "reason": "CLI /model escalation"},
                )
                pol = res.get("policy") or {}
                self.ui.line(
                    f"The next turn runs on {pol.get('deep_model')}, "
                    f"the ones after it on {res.get('fast_model')} again."
                )
                return "continue"
            brains = await self._req("GET", "/brains")
            listed = await self._req("GET", "/v1/models")
            # What a session can run on, by the name it takes. A signed-in program
            # cannot, and a paid API only through an alias.
            able = [b for b in brains.get("brains") or []
                    if b.get("kind") in ("instance", "local")]
            aliases = [m for m in listed.get("data") or []
                       if m.get("owned_by") == "manifold:alias"]
            self.ui.line("Models a session can use:" if able or aliases else
                         "No model is running that a session can use.")
            for b in able:
                status = "ready" if b.get("ready") else "loading"
                rate = f" ${b['hourly_cost_usd']:.2f}/hr" if b.get("hourly_cost_usd") is not None else ""
                tps = f" {b['observed_tok_per_sec']:.1f} tok/s" if b.get("observed_tok_per_sec") is not None else ""
                name = b.get("ref") if b.get("kind") == "local" else b.get("model")
                self.ui.line(f"  - {name}  [{status}{rate}{tps}]")
            for m in aliases:
                self.ui.line(f"  - {m['id']}  [alias{', can use a paid API' if m.get('paid_api') else ''}]")
            return "continue"

        if cmd == "/use":
            if not self.session_id or not arg:
                self.ui.error("usage: /use <model>, in a session. /model lists the names."
                              if self.session_id else "no active session")
                return "continue"
            await self._use_model(arg)
            return "continue"

        if cmd == "/gpu":
            insts = await self._req("GET", "/instances")
            items = insts.get("instances") or []
            if items:
                self.ui.line("Cloud GPU instances:")
                for inst in items:
                    iid = inst.get("id")
                    rate = inst.get("hourly_rate_usd")
                    rate_s = f" ${float(rate):.2f}/hr" if rate is not None else ""
                    seen = f"  as of {inst['as_of']}" if inst.get("as_of") else ""
                    self.ui.line(f"  - {iid}  {inst.get('instance_type', '?')}  ({inst.get('status')}){rate_s}{seen}")
            elif not insts.get("clouds_not_answering"):
                self.ui.line("Cloud GPU instances: none running")
            self._name_silent_clouds(insts)
            try:
                lr = await self._req("GET", "/local-runners")
                runners = lr.get("runners") or []
                self.ui.line(f"Managed local runners: {len(runners)}")
                for r in runners:
                    self.ui.line(
                        f"  - {r.get('id')}  {r.get('engine')}  {r.get('served_model')} "
                        f"({r.get('status')}) -> {r.get('brain_ref')}"
                    )
            except CliHttpError:
                pass
            return "continue"

        if cmd == "/swarm":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            if not arg:
                swarm = await self._req("GET", f"/harness/sessions/{self.session_id}/swarm")
                for line in describe_swarm(swarm):
                    self.ui.line(line)
            else:
                res = await self._req(
                    "POST",
                    f"/harness/sessions/{self.session_id}/subagents",
                    json_body={"role": "coder", "goal": arg},
                )
                self.ui.line(
                    f"Started helper {res.get('subagent_id')} (role={res.get('role')}, "
                    f"mode={res.get('workspace_mode')})"
                )
            return "continue"

        if cmd == "/diff":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            view = await self._req("GET", f"/harness/sessions/{self.session_id}")
            cps = view.get("checkpoints") or []
            if not cps:
                self.ui.line("No git checkpoints recorded yet for this session.")
            else:
                self.ui.line(f"Checkpoints ({len(cps)}):")
                for cp in cps[-10:]:
                    self.ui.line(f"  - {cp.get('id')}  {describe_checkpoint(cp)}")
            return "continue"

        if cmd == "/undo":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            res = await self._req(
                "POST",
                f"/harness/sessions/{self.session_id}/rollback",
                json_body={"checkpoint_id": arg} if arg else {},
            )
            for line in describe_rollback(res):
                self.ui.line(line)
            return "continue"

        if cmd == "/compact":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            view = await self._req("GET", f"/harness/sessions/{self.session_id}")
            self.ui.line(
                describe_context(view.get("context") or {})
                + " Older turns are summarized automatically as the window fills."
            )
            return "continue"

        if cmd == "/cost":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            view = await self._req("GET", f"/harness/sessions/{self.session_id}")
            self.ui.status_footer(view)
            self.ui.line(describe_tokens(view))
            try:
                spend = await self._req("GET", "/spend/summary")
            except CliHttpError as exc:
                # Not being able to read it is said, not passed over.
                self.ui.warn(f"Account GPU spend could not be read: {exc.detail}")
                return "continue"
            self.ui.line(describe_account_spend(spend))
            return "continue"

        if cmd == "/limit":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            limit = read_limit(arg)
            if limit is None:
                self.ui.error("usage: /limit tokens 500000, /limit gpu 5.50, or off instead "
                              "of the number")
                return "continue"
            await self._req("PUT", f"/harness/sessions/{self.session_id}/limits",
                            json_body=limit)
            view = await self._req("GET", f"/harness/sessions/{self.session_id}")
            self.ui.line(describe_tokens(view))
            return "continue"

        if cmd == "/allows":
            if not self.session_id:
                self.ui.error("no active session")
                return "continue"
            view = await self._req("GET", f"/harness/sessions/{self.session_id}")
            words = arg.split()
            if not words:
                for text in describe_allows(view):
                    self.ui.line(text)
                return "continue"
            allows = view.get("command_allows") or []
            number = words[1] if len(words) == 2 and words[0] == "revoke" else ""
            if not number.isdigit() or not 1 <= int(number) <= len(allows):
                self.ui.error("usage: /allows, or /allows revoke <number from /allows>")
                return "continue"
            chosen = allows[int(number) - 1]
            await self._req(
                "DELETE",
                f"/harness/sessions/{self.session_id}/command-allows/{chosen['id']}")
            self.ui.line(f"  revoked: $ {chosen.get('command')} asks again from its next run")
            return "continue"

        if cmd == "/teardown":
            words = (arg or "").split()
            said = {"lose-home-files": "lose_home_files", "save-here": "save_here"}
            target_iid: str | None = next((w for w in words if w not in said), None)
            if not target_iid and self.session_id:
                view = await self._req("GET", f"/harness/sessions/{self.session_id}")
                target_iid = view.get("instance_id")
            if not target_iid:
                insts = await self._req("GET", "/instances")
                self._name_silent_clouds(insts)
                active = [
                    i for i in (insts.get("instances") or [])
                    if isinstance(i, dict) and i.get("status") == "active"
                ]
                if len(active) == 1:
                    # Nobody named it: it can be what serves the model, or somebody's training.
                    only = active[0]
                    if self._decide(f"This session has no machine of its own. End "
                                    f"{only.get('name') or only.get('id')} ({only.get('instance_type')}), "
                                    "the only one that runs? [y/N]: ") not in ("y", "yes"):
                        self.ui.line("Nothing was ended.")
                        return "continue"
                    target_iid = only.get("id")
                elif len(active) > 1:
                    self.ui.warn(
                        "Multiple active GPU instances; specify `/teardown <instance_id>`: "
                        + ", ".join(str(i.get("id")) for i in active)
                    )
                    return "continue"
            if not target_iid:
                self.ui.line("No active GPU instance to tear down.")
                return "continue"
            # Always rescue-first (force=false); backend data-safety hook enforces rescue.
            res = await self._req(
                "DELETE",
                f"/instances/{target_iid}",
                params={"force": "false",
                        **{name: "true" for word, name in said.items() if word in words}},
            )
            self.ui.line(describe_ended(target_iid, res.get("rescue")))
            return "continue"

        if cmd == "/clients":
            client_name = arg or "claude-code"
            model_arg = None
            if self.session_id:
                view = await self._req("GET", f"/harness/sessions/{self.session_id}")
                model_arg = view.get("model_ref")
            params = {"client": client_name}
            if model_arg:
                params["model"] = model_arg
            cfg = await self._req("GET", "/gateway/client-config", params=params)
            self.ui.line(f"[{cfg.get('client')}] ({cfg.get('protocol')})")
            if cfg.get("command"):
                self.ui.line("  " + str(cfg["command"]))
            for note in cfg.get("notes") or []:
                self.ui.line(f"  - {note}")
            if cfg.get("config_snippet"):
                self.ui.line(f"\nConfig ({cfg.get('config_path_hint') or 'snippet'}):")
                self.ui.line(str(cfg["config_snippet"]))
            return "continue"

        self.ui.warn(f"Unknown command {cmd!r}. Type /help for available commands.")
        return "continue"

    # -- high-level run modes --------------------------------------------------

    async def run_one_shot(
        self,
        prompt: str,
        *,
        model: str | None = None,
        resume_id: str | None = None,
        remote_instance_id: str | None = None,
        workspace_root: str | None = None,
        no_workspace: bool = False,
        deep_model: str | None = None,
        swarm: bool = False,
        sandbox: str = "auto",
        sandbox_image: str | None = None,
        mcp_servers: list[str] | None = None,
        limits: dict | None = None,
    ) -> int:
        await self.open_or_resume_session(
            model=model,
            resume_id=resume_id,
            remote_instance_id=remote_instance_id,
            workspace_root=workspace_root,
            no_workspace=no_workspace,
            initial_message=prompt,
            deep_model=deep_model,
            swarm=swarm,
            sandbox=sandbox,
            sandbox_image=sandbox_image,
            mcp_servers=mcp_servers,
            limits=limits,
        )
        view = await self.follow_until_settled(interactive=False)
        status = view.get("status")
        assistants = [t for t in (view.get("turns") or []) if t.get("role") == "assistant"]
        last_reply = assistants[-1].get("content") if assistants else None
        if self.json_mode:
            payload = {
                "session_id": view.get("id"),
                "status": status,
                "status_reason": view.get("status_reason"),
                "model": view.get("model_ref"),
                "reply": last_reply,
                "did": view.get("did"),
                "turns": len(view.get("turns") or []),
                "context": view.get("context"),
                "spend_usd": view.get("spend_usd"),
            }
            sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
            sys.stdout.flush()
        else:
            self.ui.status_footer(view)
        if status == "completed":
            return 0
        if status == "waiting_approval":
            return 2
        if status in ("cancelled", "paused"):
            return 130
        return 1

    async def run_repl(
        self,
        *,
        model: str | None = None,
        resume_id: str | None = None,
        remote_instance_id: str | None = None,
        workspace_root: str | None = None,
        no_workspace: bool = False,
        deep_model: str | None = None,
        swarm: bool = False,
        sandbox: str = "auto",
        sandbox_image: str | None = None,
        mcp_servers: list[str] | None = None,
        limits: dict | None = None,
    ) -> int:
        view = await self.open_or_resume_session(
            model=model,
            resume_id=resume_id,
            remote_instance_id=remote_instance_id,
            workspace_root=workspace_root,
            no_workspace=no_workspace,
            deep_model=deep_model,
            swarm=swarm,
            sandbox=sandbox,
            sandbox_image=sandbox_image,
            mcp_servers=mcp_servers,
            limits=limits,
        )
        where = view.get("sandbox_image") or view.get("sandbox")
        self.ui.banner(
            f"session {view['id']}",
            f"model={view.get('model_ref')} workspace={view.get('workspace_kind')}"
            + (f" sandbox={where}" if view.get("workspace_kind") == "local" and where else ""),
        )
        self.ui.line("Type a prompt, or /help for slash commands. Ctrl-C interrupts a running turn.")
        if view.get("status") in ("running", "waiting_approval") or view.get("running"):
            # Resumed in the middle of a turn, usually one a headless run
            # left waiting for approval (its message says to resume here).
            # Show the card now: at the prompt, the next line typed would be
            # sent to the model as a message while the approval ran out.
            try:
                if view.get("status") == "waiting_approval":
                    await self.handle_pending_approvals(interactive=True)
                settled = await self.follow_until_settled(interactive=True)
                self.ui.status_footer(settled)
            except CliHttpError as exc:
                self.ui.error(exc.detail)
        if self._read_line is input:
            self._remember = use_line_editor()
        while True:
            try:
                user_line = self._next_message()
            except (EOFError, KeyboardInterrupt):
                self.ui.line("")
                return 0
            if not user_line:
                continue
            try:
                with on_ctrl_c(stop_this()):
                    if user_line.startswith("/"):
                        if await self.handle_slash_command(user_line) == "exit":
                            return 0
                        continue
                    await self._req(
                        "POST",
                        f"/harness/sessions/{self.session_id}/messages",
                        json_body={"content": user_line},
                    )
                    settled = await self.follow_until_settled(interactive=True)
                    self.ui.status_footer(settled)
            except CliHttpError as exc:
                self.ui.error(exc.detail)
            except asyncio.CancelledError:
                asyncio.current_task().uncancel()
                self.ui.warn("Stopped waiting for Manifold's answer.")


# -- CLI entrypoint ------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="manifold-agent",
        description="Interactive terminal coding agent CLI backed by Manifold's guarded harness.",
    )
    p.add_argument("-m", "--model", help="Model id, gateway alias, or brain ref. "
                   "With --resume the session goes on with this model")
    p.add_argument(
        "--auto-gpu", action="store_true",
        help="Plan, confirm, deploy, and wait for a GPU serving --model before opening the session",
    )
    p.add_argument("--cloud", metavar="NAME",
                   help="Where --auto-gpu looks for a machine: lambda, gcp, shadeform, or all "
                        "(default: the default cloud under Settings)")
    p.add_argument("-y", "--yes", action="store_true", help="Skip --auto-gpu confirmation prompt")
    p.add_argument("--remote", metavar="INSTANCE_ID", help="Bind workspace to a remote GPU instance")
    p.add_argument("--workspace-root", help="Workspace directory path (default: cwd for local, /workspace/ephemeral for remote)")
    p.add_argument("--no-workspace", action="store_true", help="Run with no workspace (chat, GPUs and --mcp servers only)")
    p.add_argument("--sandbox", choices=("auto", "docker", "host"), default="auto",
                   help="Where a new local session runs its commands: docker (a container that "
                        "sees only the folder and has no network) or host (this computer, asking "
                        "first). auto (default): what the backend's config.yaml says")
    p.add_argument("--sandbox-image", metavar="IMAGE",
                   help="Docker image for those commands, such as node:22 (implies --sandbox docker)")
    p.add_argument("--mcp", action="append", metavar="NAME",
                   help="Give a new session this server of mcp_servers.json (may be repeated)")
    p.add_argument("--token-limit", type=int, metavar="N",
                   help="Pause the session after N tokens, its helpers' included. The only limit "
                        "that bounds what a paid API bills")
    p.add_argument("--gpu-limit", type=float, metavar="USD",
                   help="Pause the session once the GPU machines it started have cost this much")
    p.add_argument("--resume", metavar="SESSION_ID", help="Resume an existing durable harness session")
    p.add_argument("-p", "--prompt", help="One-shot headless prompt (exits with truthful status code)")
    p.add_argument("--json", dest="json_mode", action="store_true", help="Emit machine-readable JSON in -p mode")
    p.add_argument("--deep-model", help="Optional hybrid escalation deep model (Phase 121)")
    p.add_argument("--swarm", action="store_true", help="Enable coordinator swarm subagent tools")
    p.add_argument("--api-url", help="Override Manifold backend URL (default: env or ~/.config/manifold/manifold.json)")
    p.add_argument("--poll", action="store_true", help="Use JSON long-poll instead of SSE event streaming")
    return p


async def _async_main(args: argparse.Namespace) -> int:
    api_url = discover_api_url(args.api_url)
    token = discover_token()
    cli = AgentCLI(
        api_url=api_url,
        token=token,
        json_mode=bool(args.json_mode),
        use_sse=not bool(args.poll),
    )
    limits = {field: value for field, value in (("token_budget", args.token_limit),
                                                ("spend_limit_usd", args.gpu_limit))
              if value is not None}
    try:
        if args.auto_gpu:
            if not args.model:
                cli.ui.error("--auto-gpu requires --model <model_id>")
                return 2
            await cli.auto_gpu_deploy(args.model, cloud=args.cloud, assume_yes=bool(args.yes))
        elif args.cloud:
            cli.ui.error("--cloud only counts with --auto-gpu")
            return 2
        if args.prompt is not None:
            return await cli.run_one_shot(
                args.prompt,
                model=args.model,
                resume_id=args.resume,
                remote_instance_id=args.remote,
                workspace_root=args.workspace_root,
                no_workspace=bool(args.no_workspace),
                deep_model=args.deep_model,
                swarm=bool(args.swarm),
                sandbox=args.sandbox,
                sandbox_image=args.sandbox_image,
                mcp_servers=args.mcp,
                limits=limits,
            )
        return await cli.run_repl(
            model=args.model,
            resume_id=args.resume,
            remote_instance_id=args.remote,
            workspace_root=args.workspace_root,
            no_workspace=bool(args.no_workspace),
            deep_model=args.deep_model,
            swarm=bool(args.swarm),
            sandbox=args.sandbox,
            sandbox_image=args.sandbox_image,
            mcp_servers=args.mcp,
            limits=limits,
        )
    except CliHttpError as exc:
        if args.json_mode:
            sys.stdout.write(json.dumps({"error": exc.detail, "status_code": exc.status}) + "\n")
            sys.stdout.flush()
        else:
            cli.ui.error(exc.detail)
        return 1
    finally:
        await cli.aclose()


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        # Into a file or a pipe, Windows takes an encoding that lacks most
        # signs, and a model's first arrow would end the program.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mcp and args.resume:
        parser.error("--mcp is for a new session: one that exists keeps its tools")
    try:
        code = asyncio.run(_async_main(args))
    except KeyboardInterrupt:
        code = 130                  # as a shell counts it
    sys.exit(code)


if __name__ == "__main__":
    main()
