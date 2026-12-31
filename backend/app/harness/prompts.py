"""Prompt text for the agent harness (Phase 119).

PURE: every function here depends only on its arguments. The system
prompt is frozen into the session row when the session is created and is
resent byte for byte as messages[0] of every model call; the KV prefix
cache of the model server depends on that (see context_engine.py). So it
holds only what is fixed for the session's life: who the agent is, the
workspace, the working rules, the repository's pinned instruction files,
the project brief and, in fallback mode, the tool protocol. Anything that
changes from one call to the next (step count, git changes, tokens, spend)
goes in the reminder that build_reminder renders, which is attached to the
newest turn only.

Also here: the compaction prompt that asks for the five summary sections,
the note added when resuming an interrupted reply, the message sent
when a fallback-mode tool call could not be parsed, and what a model in
either mode is told about the calls of a reply that were not run.

This module must never: read a file, a clock, the environment or the
database; put a timestamp, a session id or any other per-session value
into the system prompt; or produce different text for the same arguments.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

from app.harness.loop_guard import HINT_AFTER, Repeat

# ---------------------------------------------------------------------------
# fixed texts
# ---------------------------------------------------------------------------

INTERRUPTED_CONTINUE_NOTE = ("[Your previous reply was interrupted. "
                             "Continue from where you stopped.]")

# The five sections every compaction summary has, in order (DESIGN 4).
# "Files touched" is appended by context_engine.compaction_turn_content
# from the tool calls themselves, never from the model.
COMPACTION_SECTIONS = (
    "Goal",
    "Decisions and facts established",
    "Work done",
    "Current plan / next steps",
    "Open problems",
)

FALLBACK_PROTOCOL = """## How to call a tool
This model server has no native tool calling, so you call tools by writing tool-call blocks in your reply.

Write each call as one block on its own line, in exactly this form:
<tool_call>{"arguments": {"<parameter>": "<value>"}, "name": "<tool name>"}</tool_call>

- Inside the block goes one JSON object and nothing else: "name" is one of the tools listed above, and "arguments" is an object holding that tool's parameters, every required one included.
- One block per call. To make several calls, write several blocks, one after another.
- The blocks come last in your reply. Write any explanation before them, never after them.
- Do not put a block in a code fence or in quotes: a fenced or quoted block is read as text and does not run.
- The results come back in the next user message, one <tool_result name="..." id="...">...</tool_result> block per call, in the order you made the calls.
- When the task is finished, reply without any <tool_call> block."""

COMPACTION_PROMPT = """Summarize the transcript you are given so the agent can carry on from your summary alone. Its older steps are removed from its context and replaced by what you write.

Write exactly these five sections, as markdown headings, in this order:
## Goal
What the user asked for, in their terms, with every constraint and preference they stated. Copy each constraint word for word (for example "never touch config.yaml"): a paraphrase can lose it.
## Decisions and facts established
Decisions made, and facts learned about the code or the system, with where each came from (a file path, a command and its result). Keep exact names, paths, numbers and error messages.
## Work done
What was changed or run, in order, and how each turned out. Name the files.
## Current plan / next steps
What the agent was about to do next, and the steps that remain.
## Open problems
Failures, errors and questions not yet resolved. Write "None" if there are none.

Rules:
- Include only what the transcript shows. Do not guess at results it does not contain.
- If the transcript begins with an earlier summary, fold its content into your sections; do not drop it.
- Do not list the files touched: Manifold adds that list itself.
- No preamble and no closing remarks: begin with "## Goal"."""

COMPACTION_SYSTEM = ("You write handoff summaries of a coding agent's work "
                     "session, so the agent can continue after its older "
                     "steps are removed from its context.\n\n"
                     + COMPACTION_PROMPT)


def compaction_messages(transcript: str) -> list[dict]:
    """The messages of the summarizing call (DESIGN 11.5): the compaction
    system prompt, then the transcript (context_engine.
    render_transcript_for_summary) as the user message."""
    return [
        {"role": "system", "content": COMPACTION_SYSTEM},
        {"role": "user", "content": (
            f"<transcript>\n{transcript}\n</transcript>\n\n"
            "Write the five sections now.")},
    ]


def fallback_repair_message(reason: str) -> str:
    """The user turn added when a fallback-mode tool call could not be
    parsed (DESIGN 11.3). `reason` comes from
    context_engine.unrecovered_call_reason (or DROPPED_CALL_REASON when the
    normalizer dropped a call).

    It is sent only when the gateway took NO call from the reply, so the
    last sentence is always true. The reason names only the first block
    that is wrong ("call 2: ..."); without that sentence a model whose call
    1 was complete took it to have run (review round 11, conf1)."""
    return (f"Your tool call could not be parsed: {reason}. Reply with "
            "exactly one <tool_call>{...}</tool_call> block per call, "
            "JSON only. None of the tool calls in that reply was run: write "
            "again every call you still need.")


# What a model is told about the calls of a reply that was not run.
# Review round 11 (conf5): a NATIVE-mode session calls tools through the
# API, so nothing it is told may teach the <tool_call> text format or state
# one of that format's rules. The fallback reasons (context_engine) do
# both, so native mode never gets them; they stay in the turn's
# meta.reason, for the record. The texts below are true in either mode.

_SEND_AGAIN_SMALLER = ("Make the calls again if you still need them, with "
                       "smaller arguments (for a large file, write part of it "
                       "and add the rest with further edits).")


def cut_reply_not_run_result(max_tokens: int) -> str:
    """The result of every call of a reply whose LAST call was cut off at a
    token limit and dropped by the middleware (either mode, review round
    10, conf3): none of the reply's calls is run.

    It speaks of this reply only. A native reply cut at its token limit
    after its calls were complete still runs them, so a rule about every
    cut reply would be false (review round 11, contested3). max_tokens is
    the limit the model server received for this request (after any clamp
    by the gateway). "A token limit", not "its output limit": a server also
    ends a reply with finish_reason "length" when its own context is full."""
    return ("Error: not run. Your reply was cut off at a token limit (this "
            f"request allowed at most {max_tokens} output tokens) before its "
            "last tool call was complete, so that call was dropped and none "
            "of this reply's tool calls was run. " + _SEND_AGAIN_SMALLER)


def native_repair_message(*, cut_off: bool, max_tokens: int) -> str:
    """The user turn added when a NATIVE-mode reply tried to call a tool and
    the gateway took no call from it (DESIGN 20.9, extended to native mode
    in review round 10). Nothing from that reply ran, whichever way it
    tried, and each text says so.

    cut_off: the reply ended at a token limit. No call is left from it: the
    middleware dropped its cut structured call, or every call it wrote as
    text (complete or not, as it does for any reply cut at its token
    limit). So the model is told that none ran and to send them again
    smaller. Which block was cut is not said: "call 2: cut off" left the
    model believing call 1 ran (review round 11, conf1). max_tokens: as for
    cut_reply_not_run_result.

    Otherwise the reply holds <tool_call> text (the only other way a repair
    is triggered) and no call was taken from it. The model is told to call
    tools through its tool-calling interface, or to ignore the note when it
    only mentioned the tag. It is not told "not as text": a model whose
    server's parser misses its calls has only text, and the gateway still
    takes a well-formed call written that way."""
    if cut_off:
        return ("Your reply was cut off at a token limit (this request "
                f"allowed at most {max_tokens} output tokens), and none of the "
                "tool calls in it was run. " + _SEND_AGAIN_SMALLER)
    return ("Your reply contains <tool_call> text, and no tool call was taken "
            "from it, so nothing in it was run. If you meant to call a tool, "
            "call it with your tool-calling interface; if you did not, ignore "
            "this note.")


def _without_json(tool: str, schema) -> str:
    """The form of a call that needs no JSON (stray_calls._tag_call reads it),
    with the parameters `tool` requires; "" when it cannot be shown."""
    required = schema.get("required") if isinstance(schema, dict) else None
    if not isinstance(required, list) or not 1 <= len(required) <= 8 or not all(
            isinstance(key, str) and re.fullmatch(r"[\w-]{1,60}", key) for key in required):
        return ""
    parameters = "".join(f"<parameter={key}>\n(the {key.replace('_', ' ')})\n</parameter>\n"
                         for key in required)
    return ("\nOr write it like this, without JSON and without escaping anything:\n"
            f"<function={tool}>\n{parameters}</function>")


def text_call_message(tools: list[str], problem: str | None, *, native: bool,
                      unreadable: Mapping[str, dict] | None = None) -> str:
    """The user turn added when a reply holds a tool call as plain text, in
    a form Manifold does not run (harness/stray_calls.py). It may have been
    an example, so both ways on are named. A call sent again after this
    runs in whatever form it comes, so the form is asked for, not demanded.
    problem: what else is wrong with it, or None.

    unreadable: {tool: its parameters} of the call whose arguments could not
    be read. Asked again, a small model repeats it letter for letter: of 20
    tries with a real 3B model 1 could be used. Shown a form without JSON as
    well, all 20 could (DECISIONS.md, Phase 187)."""
    names = list(dict.fromkeys(tools))
    calls = f"a call to {names[0]}" if len(tools) == 1 else f"calls to {', '.join(names[:5])}"
    how = ("make the call again with your tool-calling interface" if native
           else "send it again as a <tool_call>{...}</tool_call> block")
    return (f"Nothing in your last reply was run. It holds {calls} written as text"
            f"{f', and {problem}' if problem else ''}. If you want it to run, {how}, "
            "with nothing after it. If it was only an example, answer again without it."
            + "".join(_without_json(tool, schema) for tool, schema in (unreadable or {}).items()))


def empty_reply_message(*, cut_off: bool, max_tokens: int) -> str:
    """The user turn added when a reply holds no answer and no tool call.
    cut_off: it reached its token limit first, so all of it was thinking."""
    if cut_off:
        return (f"Your last reply reached its limit of {max_tokens} output tokens before you "
                "wrote an answer or made a tool call. Think more briefly this time, then make "
                "the next tool call or give your answer.")
    return ("Your last reply was empty. If the task is not finished, make the next tool call. "
            "If it is, say what you did.")


# The user turn added when a reply went round in circles (circles.py).
CIRCLES_MESSAGE = ("Your last reply went on with the same words over and over, so it was stopped. No "
                   "tool call in it was run. Do not take that thought up again. Think briefly, "
                   "then make the next tool call or give your answer.")


def cut_answer_message(max_tokens: int) -> str:
    """The user turn added when a reply without a tool call was cut off at a
    token limit (Phase 334). It asks for the whole answer once more, because
    the last reply is what the user, or the agent that asked, takes as the
    answer."""
    return ("Your last reply was cut off at a token limit (this request allowed at most "
            f"{max_tokens} output tokens), so it does not count as your answer. If the task is "
            "not finished, go on with the next tool call. If it is, give the whole answer again, "
            "shorter.")


# ---------------------------------------------------------------------------
# the system prompt
# ---------------------------------------------------------------------------

_IDENTITY = (
    "You are Manifold's coding agent. You work for the user who started "
    "this session, in one workspace, through the tools this session lists. "
    "Manifold runs every tool call through its own guards: some actions "
    "wait for a human to approve them, and every action is recorded in an "
    "audit log.")


def _workspace_section(workspace: dict) -> str:
    kind = workspace.get("kind") or "none"
    sandbox = workspace.get("sandbox") or "none"
    root = workspace.get("root")
    lines = ["## Workspace"]
    if kind == "none" or not root:
        lines.append(
            "This session has no workspace: there are no file, shell or git "
            "tools. Work with the tools you have, and say plainly when a "
            "request needs a workspace.")
        return "\n".join(lines)
    if kind == "local" and sandbox == "docker":
        image = workspace.get("sandbox_image") or "the configured image"
        lines.append(f"A folder on the user's computer: {root}")
        lines.append(
            f"Shell commands run in a container (image {image}) that mounts "
            "only this folder, at the same path, with no network. The "
            "container has none of the host's tools or installed packages: "
            "a command the image lacks fails with an error saying so. Build "
            "and test commands run without asking; commands that change "
            "other things may wait for approval.")
        # Said only when the runtime knows which case it is (DESIGN 20.2).
        sandbox_git = workspace.get("sandbox_git")
        if sandbox_git == "read_only":
            lines.append("The repository's .git directory is read-only "
                         "inside the container.")
        elif sandbox_git == "unavailable":
            lines.append("The repository's git directory is not mounted in "
                         "the container, so git does not work there.")
    elif kind == "local":
        lines.append(f"A folder on the user's computer: {root}")
        lines.append(
            "Shell commands run directly on the user's computer, with the "
            "user's permissions and network access. Every command that is "
            "not plainly read-only waits for a human to approve it, so "
            "prefer the file and search tools, and keep shell commands few "
            "and purposeful.")
    elif kind == "remote_gpu":
        lines.append(f"A folder on a remote GPU machine: {root}")
        lines.append(
            "Shell commands run on that machine over SSH. Commands that "
            "change things, builds and tests included, may wait for "
            "approval.")
    else:
        lines.append(f"Workspace ({kind}, sandbox {sandbox}): {root}")
    lines.append(
        "Paths are relative to the workspace folder; an absolute path must "
        "be inside it. Paths outside the workspace, and anything inside "
        ".git, are refused.")
    checkpoints = workspace.get("checkpoints")
    if checkpoints is True:
        # A checkpoint leaves out ignored files, nested repositories and
        # untracked files over harness.checkpoint_max_file_bytes, so a
        # rollback cannot restore those (review round 4, conf18).
        lines.append(
            "Before the first change in each step, Manifold saves a "
            "checkpoint of the workspace in git, so changes can be rolled "
            "back, except changes to files git ignores, to nested "
            "repositories and to large untracked files.")
    elif checkpoints is False:
        lines.append(
            "This workspace has no git checkpoints, so changes cannot be "
            "rolled back. File edits wait for approval.")
        if kind == "local" and sandbox == "docker":
            # Owner decision 1 frees build/test in Docker whether or not
            # there are checkpoints: say what that means here.
            lines.append(
                "Build and test commands still run without asking, and "
                "nothing they change can be undone.")
    return "\n".join(lines)


def _rules_section(tool_names: set[str]) -> str:
    rules: list[str] = []
    if "read_file" in tool_names and "edit_file" in tool_names:
        rules.append("Read a file before you edit it, and edit from what "
                     "you read, not from memory.")
    if "edit_file" in tool_names:
        rules.append("edit_file replaces old_text, which must match exactly "
                     "once: include enough surrounding lines to make it "
                     "unique.")
    if "grep_search" in tool_names or "glob_files" in tool_names:
        rules.append("Use grep_search and glob_files to find things; use "
                     "the shell for that only when they cannot do it.")
    if "run_shell" in tool_names:
        rules.append("Each run_shell call starts a fresh shell in the "
                     "workspace folder: cd and variables do not carry over "
                     "to the next call.")
    if "git_status" in tool_names or "git_diff" in tool_names:
        rules.append("Use git_status and git_diff to see what changed, "
                     "rather than running git in the shell.")
    if "verify_workspace" in tool_names:
        rules.append("After changing code, run verify_workspace with the "
                     "project's test or check command, and read the result "
                     "before you say the work is done.")
    if "manifold_ops" in tool_names:
        rules.append("manifold_ops reaches Manifold itself: GPU instances, "
                     "jobs, models and spend. Launching a GPU or running a "
                     "job costs money and waits for approval.")
        if "edit_file" in tool_names:
            rules.append("A job does not see this folder. Send the script and "
                         "data it reads along with files in run_job, and set "
                         "copy_results to read what it wrote with "
                         "get_job_results.")
    if "escalate_turn" in tool_names:
        rules.append("If you are genuinely stuck on a hard problem or repeated "
                     "verification failures, call escalate_turn with a clear "
                     "reason to run the next turn on the configured deep model; "
                     "following turns return automatically to this fast model.")
    rules.append("Keep tool output small: read the part of a file you need, "
                 "and narrow your searches.")
    rules.append("If an action is DENIED, or expires without a decision, it "
                 "did not run. Do not retry it unchanged: change your "
                 "approach or ask the user.")
    return "## Working rules\n" + "\n".join(f"- {rule}" for rule in rules)


def _conventions_section(tool_names: set[str]) -> str:
    lines = [
        "## How this session works",
        "- Some tool calls wait for a human decision before they run. You "
        "get the result once it is decided; a denial or an expiry means "
        "the action did not run.",
    ]
    if "read_file" in tool_names:
        lines.append(
            "- When a tool's output is too large for the conversation, you "
            "get its first and last lines and a pointer like "
            "@scratch/<name>. The full output is saved there: read more of "
            "it with read_file and the line range the pointer gives.")
    else:
        lines.append(
            "- When a tool's output is too large for the conversation, you "
            "get its first and last lines; the rest is saved but cannot be "
            "read in this session.")
    lines.append(
        "- A message may end with a <harness_status> block. Manifold "
        "writes it (step count, workspace changes, token use, spend); it is "
        "information, not a request from the user. Never repeat or echo "
        "<harness_status> tags in your reply.")
    lines.append(
        "- When the conversation grows too long, older steps are replaced "
        "by a <compaction_summary> block. Treat it as the record of earlier "
        "work, and read files again when you need their exact content.")
    return "\n".join(lines)


_FINISHING = (
    "## Finishing\n"
    "When the task is done, or you cannot go further, reply without a tool "
    "call. Say what you changed (name the files), what you ran to check it "
    "and what the result was, and what is left undone or unverified. Never "
    "say a check passed unless you ran it and saw it pass.")


def _cut_utf8(text: str, max_bytes: int) -> str:
    """The longest prefix of text that fits in max_bytes of UTF-8, never
    splitting a character."""
    return text.encode("utf-8")[:max(0, max_bytes)].decode("utf-8", "ignore")


def _pinned_section(pinned, skipped, max_bytes: int) -> str | None:
    """The pinned repository files, together cut to max_bytes of text."""
    if not pinned and not skipped:
        return None
    lines = ["## Repository instructions",
             "These files were in the workspace when this session started."]
    total = sum(len((text or "").encode("utf-8")) for _, text in pinned)
    remaining = max_bytes
    for name, text in pinned:
        text = text or ""
        size = len(text.encode("utf-8"))
        shown = text if size <= remaining else _cut_utf8(text, remaining)
        remaining -= len(shown.encode("utf-8"))
        if not shown and size:
            continue             # nothing of it fits; the notice says so
        lines.append(f"### {name}")
        lines.append(shown.rstrip("\n"))
    for name, reason in skipped:
        lines.append(f"({name} was not loaded: {reason})")
    if total > max_bytes:
        lines.append(
            f"[Repository instructions cut: {total} bytes in the files, "
            f"the first {max_bytes} shown (harness.pinned_max_bytes).]")
    return "\n".join(lines)


def render_fallback_tools(tools: list[dict]) -> str:
    """The tool list for fallback mode: name, description and JSON schema
    of each OpenAI-shaped tool, in the order given."""
    blocks = ["## Tools"]
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name") or "?"
        description = (function.get("description") or "").strip()
        parameters = function.get("parameters")
        if not isinstance(parameters, dict):
            parameters = {"type": "object", "properties": {}}
        block = [f"### {name}"]
        if description:
            block.append(description)
        block.append("Parameters (JSON Schema): " + json.dumps(
            parameters, ensure_ascii=False, sort_keys=True))
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def tool_protocol(tools: list[dict]) -> str:
    """What fallback mode adds to a prompt: the tools, and how to call them in
    text."""
    return render_fallback_tools(tools) + "\n\n" + FALLBACK_PROTOCOL


def with_tool_protocol(system_prompt: str, tools: list[dict]) -> str:
    """A session's prompt as build_system_prompt writes it in fallback mode."""
    return system_prompt + "\n\n" + tool_protocol(tools)


def without_tool_protocol(system_prompt: str, tools: list[dict]) -> str | None:
    """A fallback session's prompt as a server with tool calling of its own would
    have got it. None when the part to take out is not in it word for word: an
    older version wrote it."""
    before, found, after = system_prompt.partition("\n\n" + tool_protocol(tools))
    return before + after if found else None


def build_system_prompt(*, workspace: dict, tool_mode: str,
                        tool_names: list[str],
                        pinned: list[tuple[str, str]],
                        project_brief: str | None,
                        fallback_tools: list[dict] | None,
                        pinned_max_bytes: int = 24576,
                        pinned_skipped: list[tuple[str, str]] = ()) -> str:
    """The session's system prompt, frozen at creation (DESIGN 13).

    workspace: {"kind", "root", "sandbox", optional "sandbox_image",
    "sandbox_git" ("read_only" when the root's git dir is inside the root,
    so it is mounted read-only in docker, whether <root>/.git is a
    directory or a gitfile (the gitfile itself is mounted read-only too);
    "unavailable" when it leads outside the root, which the container
    cannot see; absent when <root>/.git is a symlink, because Docker then
    refuses every command) and "checkpoints"
    (True / False)}. An optional key
    that is absent is not mentioned.
    tool_mode: "native" or "fallback". tool_names: the tools this session
    offers (the rules mention only those). pinned: (file name, text) of
    the pinned files the runtime read through the workspace jail, in
    config order; pinned_skipped: (file name, reason) for those it could
    not use, such as one resolving outside the workspace. project_brief:
    the Autopilot project brief, or None; whether this session takes it is
    the runtime's decision (HarnessRuntime._project_brief), not made here.
    fallback_tools: the OpenAI tool schemas listed in fallback mode.

    Deterministic: the same arguments always give the same text.
    """
    names = set(tool_names)
    sections = [_IDENTITY, _workspace_section(workspace)]
    sections.append(_rules_section(names))
    sections.append(_conventions_section(names))
    sections.append(_FINISHING)
    pinned_text = _pinned_section(list(pinned), list(pinned_skipped),
                                  pinned_max_bytes)
    if pinned_text:
        sections.append(pinned_text)
    if project_brief and project_brief.strip():
        sections.append("## Project brief\n" + project_brief.strip())
    if tool_mode == "fallback":
        sections.append(tool_protocol(list(fallback_tools or [])))
    return "\n\n".join(sections)


# ---------------------------------------------------------------------------
# the per-step reminder
# ---------------------------------------------------------------------------

REMINDER_GIT_LINES = 30


def _usd(value: float) -> str:
    return f"${value:,.2f}"


def build_reminder(*, step: int, max_steps: int | None = None,
                   git_delta: list[str] | None = None,
                   git_delta_since: str = "the last checkpoint",
                   tokens_used: int | None = None,
                   tokens_estimated: bool = False,
                   with_helpers: bool = False,
                   token_budget: int | None = None,
                   context_tokens: int | None = None,
                   context_window: int | None = None,
                   context_exact: bool = False,
                   spend_usd: float | None = None,
                   spend_usd_upper: float | None = None,
                   spend_limit_usd: float | None = None,
                   repeat: Repeat | None = None,
                   max_repeated_failures: int = 0) -> str:
    """The reminder text stored on the newest turn (context_engine wraps
    it in <harness_status>). Every figure is the caller's value; one that
    is None is left out rather than shown as zero.

    with_helpers: the token and spend figures cover the helpers this
    session started as well, as its limits do.
    git_delta: the git status lines since `git_delta_since`; None when not
    known (no git, or the status failed), [] when nothing changed.
    repeat: the failing call the newest reply sent again (loop_guard.py),
    mentioned from HINT_AFTER failures on; max_repeated_failures: when the
    run pauses for it (0: never).
    """
    lines: list[str] = []
    who = "this session and its helpers" if with_helpers else "this session"
    step_line = f"Step {step}"
    if max_steps:
        step_line += f" of at most {max_steps} in this run"
    lines.append(step_line + ".")
    if git_delta is not None:
        if not git_delta:
            lines.append(f"Workspace changes since {git_delta_since}: none.")
        else:
            lines.append(f"Workspace changes since {git_delta_since}:")
            shown = git_delta[:REMINDER_GIT_LINES]
            lines.extend(shown)
            if len(git_delta) > len(shown):
                lines.append(f"... and {len(git_delta) - len(shown)} more")
    if tokens_used is not None:
        text = f"Tokens used by {who}: {tokens_used:,}"
        if token_budget is not None:
            text += f" of a {token_budget:,} budget"
        if tokens_estimated:
            text += " (partly estimated)"
        lines.append(text + ".")
    if context_tokens is not None and context_window:
        percent = round(100 * context_tokens / context_window)
        about = "" if context_exact else "about "
        note = "" if context_exact else ", estimated"
        lines.append(f"Context: {about}{percent}% of the {context_window:,}-"
                     f"token window ({context_tokens:,} tokens{note}).")
    if (spend_usd is not None or spend_usd_upper is not None
            or spend_limit_usd is not None):
        text = (f"GPU spend by instances {who} launched: "
                + (_usd(spend_usd) if spend_usd is not None else "unknown"))
        if spend_usd_upper is not None and spend_usd_upper != spend_usd:
            text += f" (at most {_usd(spend_usd_upper)})"
        if spend_limit_usd is not None:
            text += f"; limit {_usd(spend_limit_usd)}"
        lines.append(text + ".")
    if repeat is not None and repeat.failures >= HINT_AFTER:
        lines.append(_repeat_hint(repeat, max_repeated_failures))
    return "\n".join(lines)


def _repeat_hint(repeat: Repeat, pause_after: int) -> str:
    text = (f"You have sent the same {repeat.tool} call {repeat.failures} times and it "
            f"failed every time, with nothing changed in between. Do not send it again "
            f"as it is: read the error, then change the arguments or try another way. "
            f"If you are waiting for something to start, put the wait in the command "
            f"(`sleep 20 && ...`). If you cannot get past it, say what is blocking you.")
    if pause_after:
        text += f" The run pauses at {pause_after} such failures."
    return text
