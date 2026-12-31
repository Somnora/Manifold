"""Immutable Agent Run Capsules (Phase 123).

Mirrors `run_capsules.py` for Agent Harness sessions:
- Append-only SQLite rows (`agent_capsules`), never mutated after seal and
  never deleted by operational cleanup.
- SHA-256 integrity hash over canonical JSON of every immutable field,
  verified on every read and export so any tampering in SQLite is detected
  immediately and reported truthfully (`integrity_ok: false`).
- Every metric or verification flag that was NOT actually measured/executed
  is strictly `None` (`null` in JSON) — never fabricated as `0` or `false`.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable

from .run_capsules import canonical_json, sha256_text

AGENT_CAPSULE_SCHEMA_VERSION = 1
MAX_TOOL_OUTPUT_CHARS = 8192
MAX_PATCH_CHARS = 512_000


class AgentCapsuleError(Exception):
    """Actionable failure when sealing or reading an Agent Run Capsule."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_agent_capsule_id() -> str:
    return f"ac_{uuid.uuid4().hex[:12]}"


def _hash_payload(record: dict[str, Any]) -> dict[str, Any]:
    """The exact immutable dictionary hashed by `compute_agent_capsule_sha256`."""
    return {
        "id": record["id"],
        "schema_version": int(record.get("schema_version", AGENT_CAPSULE_SCHEMA_VERSION)),
        "created_at": record["created_at"],
        "created_by": record.get("created_by"),
        "session_id": record["session_id"],
        "parent_capsule_id": record.get("parent_capsule_id"),
        "eval_id": record.get("eval_id"),
        "candidate_label": record.get("candidate_label"),
        "workspace_kind": record.get("workspace_kind", "none"),
        "workspace_git_commit": record.get("workspace_git_commit"),
        "goal_prompt": record["goal_prompt"],
        "model_ref": record["model_ref"],
        "resolved_model": record.get("resolved_model"),
        "hf_commit_sha": record.get("hf_commit_sha"),
        "serving_recipe": record.get("serving_recipe") or {},
        "trajectory": record.get("trajectory") or [],
        "final_git_patch": record.get("final_git_patch"),
        "verification_command": record.get("verification_command"),
        "verification_passed": record.get("verification_passed"),
        "metrics": record.get("metrics") or {},
    }


def compute_agent_capsule_sha256(record: dict[str, Any]) -> str:
    return sha256_text(canonical_json(_hash_payload(record)))


def verify_agent_capsule_integrity(capsule: dict[str, Any]) -> tuple[bool, str | None]:
    """Verify a stored capsule's SHA-256 against its immutable fields."""
    stored = capsule.get("capsule_sha256")
    if not isinstance(stored, str) or len(stored) != 64:
        return False, "capsule is missing a valid 64-hex SHA-256 digest"
    computed = compute_agent_capsule_sha256(capsule)
    if computed != stored:
        return (
            False,
            f"capsule integrity check failed: stored sha256 {stored[:16]}... "
            f"does not match recomputed {computed[:16]}...",
        )
    return True, None


def attach_integrity(capsule: dict[str, Any]) -> dict[str, Any]:
    ok, err = verify_agent_capsule_integrity(capsule)
    out = dict(capsule)
    out["integrity_ok"] = ok
    if err:
        out["integrity_error"] = err
    return out


def summary(capsule: dict[str, Any]) -> dict[str, Any]:
    """A capsule as a list shows it: everything but the two parts that can
    be huge, the trajectory and the patch, whose sizes are given instead.
    One 40-step session is 300,000 characters, and a list has many. Verify
    the capsule first (attach_integrity): without those parts it cannot be."""
    out = {k: v for k, v in capsule.items() if k not in ("trajectory", "final_git_patch")}
    patch = capsule.get("final_git_patch")
    out["trajectory_turns"] = len(capsule.get("trajectory") or [])
    out["final_git_patch_chars"] = None if patch is None else len(patch)
    return out


def _truncate_with_hash(text: str | None, *, limit: int = MAX_TOOL_OUTPUT_CHARS) -> tuple[str | None, str | None, bool, int | None]:
    if text is None:
        return None, None, False, None
    digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    orig_len = len(text)
    if orig_len <= limit:
        return text, digest, False, orig_len
    keep = limit // 2
    clipped = (
        f"{text[:keep]}\n[... {orig_len - 2 * keep} chars truncated; "
        f"sha256={digest[:16]} ...]\n{text[-keep:]}"
    )
    return clipped, digest, True, orig_len


def original_turns(turns) -> list[dict]:
    """The turns without the copies that a compaction writes after its summary:
    each thing that happened, once. For whoever counts or retells a session."""
    return [turn for turn in turns if "copied_from_step" not in (turn.get("meta") or {})]


def _serialize_trajectory(turns: list[dict]) -> list[dict]:
    out: list[dict] = []
    for t in turns:
        role = t.get("role")
        content = t.get("content")
        entry: dict[str, Any] = {
            "step_index": t.get("step_index"),
            "role": role,
            "created_at": t.get("created_at"),
        }
        if role == "tool":
            clipped, digest, truncated, orig_len = _truncate_with_hash(content)
            entry["tool_name"] = t.get("tool_name")
            entry["tool_call_id"] = t.get("tool_call_id")
            entry["content"] = clipped
            if digest:
                entry["content_sha256"] = digest
            if truncated:
                entry["truncated"] = True
                entry["original_chars"] = orig_len
        else:
            entry["content"] = content
            if t.get("reasoning_content"):
                entry["reasoning_content"] = t["reasoning_content"]
            if t.get("tool_calls"):
                entry["tool_calls"] = t["tool_calls"]
        if t.get("usage") is not None:
            entry["usage"] = t["usage"]
        if t.get("cached_tokens") is not None:
            entry["cached_tokens"] = t["cached_tokens"]
        if t.get("latency_ms") is not None:
            entry["latency_ms"] = t["latency_ms"]
        if t.get("meta"):
            entry["meta"] = t["meta"]
        out.append(entry)
    return out


def launched_cost(spend: dict | None) -> float | None:
    """What the instances a session launched cost, from
    manifold_ops.spend_for_session. None when it launched none: what its
    model costs is not measured there, and "$0" would claim it was free."""
    if not spend or spend.get("spend_usd") is None or spend.get("launches") == 0:
        return None
    return round(float(spend["spend_usd"]), 6)


def counts_as_verified(capsule: dict[str, Any]) -> bool:
    """Whether the capsule's passed check says something about the model's
    work: it passed, and is not known to have passed before that work."""
    return (capsule.get("verification_passed") is True
            and (capsule.get("metrics") or {}).get("baseline_passed") is not True)


@dataclass(frozen=True)
class LastCheck:
    """A session's last `verify_workspace` run, as far as it still says
    something about the files. `passed` None: no check ran, how it ended is
    unknown, or files changed after it; `note` then says which of the last
    two it is."""
    command: str | None = None
    passed: bool | None = None
    note: str | None = None


# Tools that write files whenever they did not fail outright, and the
# outcomes a held tool reports when it changed nothing.
_WRITING_TOOLS = ("edit_file", "write_file", "git_rollback", "integrate_subagent_diff")
_CHANGED_NOTHING = ("unchanged", "conflict", "nothing")
# Commands of these risk levels do not change sources (risk.RISKS).
_HARMLESS_RISKS = ("read_only", "build_test")


def command_ran(meta: dict) -> bool | None:
    """Whether the command of a run_shell or verify_workspace result ran,
    from the result's meta. False: it never started, because its arguments
    were wrong or a person did not allow it. None: not known."""
    ok, data = meta.get("ok"), meta.get("data")
    if ok or (isinstance(data, dict) and "exit_code" in data):
        return True
    if ok is None or (meta.get("synthetic") and meta.get("started")):
        return None                         # interrupted: its end was not seen
    return False


def _may_have_changed_files(turn: dict) -> bool:
    """Whether this tool result can mean different files than before it.
    Edits by people, other sessions and MCP tools are not in a session's
    turns, so nothing is claimed about those."""
    meta = turn.get("meta") or {}
    data = meta.get("data") if isinstance(meta.get("data"), dict) else {}
    name, ok = turn.get("tool_name"), meta.get("ok")
    if meta.get("approval") in ("denied", "expired"):
        return False
    if name in _WRITING_TOOLS:
        outcome = data.get("outcome")
        return outcome not in _CHANGED_NOTHING if outcome else ok is not False
    if name == "run_shell":
        return command_ran(meta) is not False and meta.get("risk") not in _HARMLESS_RISKS
    return False


def last_check(turns: list[dict]) -> LastCheck:
    """The last `verify_workspace` call and its result. A result is good
    until the files change: a pass from before the last edit used to be
    reported as the session's, sealed into its capsule and exported as a
    verified training example (phase 134)."""
    commands: dict[str, str] = {}
    check = LastCheck()
    for turn in turns:
        if turn.get("role") == "assistant":
            for tc in turn.get("tool_calls") or []:
                if tc.get("name") != "verify_workspace":
                    continue
                args = tc.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = None
                if isinstance(args, dict) and isinstance(args.get("command"), str):
                    commands[str(tc.get("id") or "")] = args["command"]
        elif turn.get("role") != "tool":
            continue
        elif turn.get("tool_name") == "verify_workspace":
            meta = turn.get("meta") or {}
            ran = command_ran(meta)
            if ran is False:
                continue                # no check: the one before it stands
            ok = meta.get("ok") if ran else None
            check = LastCheck(
                command=(commands.get(str(turn.get("tool_call_id") or ""))
                         or (meta.get("data") or {}).get("command") or check.command),
                passed=ok if isinstance(ok, bool) else None,
                note=None if isinstance(ok, bool) else "how the last check ended is unknown")
        elif check.passed is not None and _may_have_changed_files(turn):
            was = "passed" if check.passed else "failed"
            check = replace(check, passed=None, note=(
                f"files may have changed after the last check, which {was}"))
    return check


def _parse_iso(ts: str | None) -> datetime | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _compute_metrics(
    session: dict,
    turns: list[dict],
    *,
    db: Any = None,
    resolved_model: str | None = None,
    estimated_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Compute strictly truthful metrics; unmeasured quantities stay None."""
    # A copy has the numbers of the turn that it was made from.
    turns = original_turns(turns)
    assistants = [t for t in turns if t.get("role") == "assistant"]
    tool_turns = [t for t in turns if t.get("role") == "tool"]

    prompt_total = 0
    prompt_seen = False
    completion_total = 0
    completion_seen = False
    cached_total = 0
    cached_seen = False
    tps_samples: list[float] = []

    for t in assistants:
        usage = t.get("usage")
        if isinstance(usage, dict):
            pt = usage.get("prompt_tokens")
            ct = usage.get("completion_tokens")
            if isinstance(pt, int) and not isinstance(pt, bool):
                prompt_total += pt
                prompt_seen = True
            if isinstance(ct, int) and not isinstance(ct, bool):
                completion_total += ct
                completion_seen = True
                lat = t.get("latency_ms")
                if isinstance(lat, (int, float)) and lat > 0 and ct > 0:
                    tps_samples.append(ct / (float(lat) / 1000.0))
        c_tok = t.get("cached_tokens")
        if isinstance(c_tok, int) and not isinstance(c_tok, bool):
            cached_total += c_tok
            cached_seen = True

    if not prompt_seen and isinstance(session.get("total_input_tokens"), int) and session["total_input_tokens"] > 0:
        prompt_total = session["total_input_tokens"]
        prompt_seen = True
    if not completion_seen and isinstance(session.get("total_output_tokens"), int) and session["total_output_tokens"] > 0:
        completion_total = session["total_output_tokens"]
        completion_seen = True

    cache_hit_ratio: float | None = None
    if prompt_seen and prompt_total > 0 and cached_seen:
        cache_hit_ratio = round(min(1.0, cached_total / prompt_total), 4)

    # Observed TTFT & tok/s from proxy_requests if available for resolved_model.
    avg_ttft_ms: float | None = None
    avg_tok_per_sec: float | None = (
        round(sum(tps_samples) / len(tps_samples), 2) if tps_samples else None
    )
    if db is not None and resolved_model and hasattr(db, "proxy_request_summary"):
        try:
            for row in db.proxy_request_summary() or []:
                if row.get("resolved_model") == resolved_model:
                    if row.get("ttft_measured") and row.get("avg_ttft_ms") is not None:
                        avg_ttft_ms = round(float(row["avg_ttft_ms"]), 2)
                    if avg_tok_per_sec is None and row.get("speed_measured") and row.get("avg_tokens_per_sec") is not None:
                        avg_tok_per_sec = round(float(row["avg_tokens_per_sec"]), 2)
                    break
        except Exception:
            pass

    tools_total = len(tool_turns)
    tools_failed = sum(
        1 for t in tool_turns if (t.get("meta") or {}).get("ok") is False
    )
    tool_call_error_rate: float | None = (
        round(tools_failed / tools_total, 4) if tools_total > 0 else None
    )

    wall_seconds: float | None = None
    t0 = _parse_iso(session.get("created_at"))
    t1 = _parse_iso(session.get("updated_at"))
    if t0 is not None and t1 is not None:
        wall_seconds = round(max(0.0, (t1 - t0).total_seconds()), 3)

    return {
        "turns": len(assistants),
        "prompt_tokens": prompt_total if prompt_seen else None,
        "cached_tokens": cached_total if cached_seen else None,
        "completion_tokens": completion_total if completion_seen else None,
        "cache_hit_ratio": cache_hit_ratio,
        "avg_ttft_ms": avg_ttft_ms,
        "avg_tok_per_sec": avg_tok_per_sec,
        "tool_calls_total": tools_total,
        "tool_calls_failed": tools_failed,
        "tool_call_error_rate": tool_call_error_rate,
        "wall_seconds": wall_seconds,
        "estimated_cost_usd": estimated_cost_usd,
    }


def _lookup_hf_commit_sha(db: Any, session: dict) -> str | None:
    """Truthfully resolve hf_commit_sha if a serving run capsule recorded it; else None."""
    iid = session.get("instance_id")
    if db is None or not iid or not hasattr(db, "list_tasks"):
        return None
    try:
        for task in db.list_tasks() or []:
            if task.get("instance_id") == iid and task.get("status") == "running" and task.get("capsule_id"):
                cap = db.get_run_capsule(task["capsule_id"])
                ms = ((cap or {}).get("snapshot") or {}).get("model_source") or {}
                sha = ms.get("commit_sha")
                if isinstance(sha, str) and len(sha) >= 7:
                    return sha
    except Exception:
        pass
    return None


def seal_session_capsule(
    db: Any,
    session_id: str,
    *,
    created_by: str | None = None,
    parent_capsule_id: str | None = None,
    eval_id: str | None = None,
    candidate_label: str | None = None,
    workspace_git_commit: str | None = None,
    final_git_patch: str | None = None,
    verification_command: str | None = None,
    verification_passed: bool | None = None,
    baseline_passed: bool | None = None,
    spend_fn: Callable[[str], dict] | None = None,
    cost_usd: float | None = None,
    lora_name: str | None = None,
) -> dict[str, Any]:
    """Build, hash, and append-only persist an immutable Agent Run Capsule.

    baseline_passed: whether the same check passed before the model did
    anything (a model comparison measures that; None: not known). cost_usd:
    what the run cost, when the caller measured it; otherwise spend_fn says
    what the instances the session launched cost.
    """
    session = db.get_harness_session(session_id)
    if session is None:
        raise AgentCapsuleError(404, f"harness session {session_id} not found")
    turns = db.list_harness_turns(session_id)

    first_user = next((t for t in turns if t.get("role") == "user" and t.get("content")), None)
    goal_prompt = (first_user["content"] if first_user else session.get("title") or "").strip()

    assistants = [t for t in turns if t.get("role") == "assistant"]
    last_meta = (assistants[-1].get("meta") or {}) if assistants else {}
    resolved_model = last_meta.get("model") or session["model_ref"]

    git_pin = session.get("git_pin") if isinstance(session.get("git_pin"), dict) else {}
    git_commit = workspace_git_commit or git_pin.get("head") or None

    check = last_check(turns)
    ver_cmd = verification_command if verification_command is not None else check.command
    ver_ok = verification_passed if verification_passed is not None else check.passed

    sub = db.get_harness_subagent(session_id) if hasattr(db, "get_harness_subagent") else None
    tier_policy = (
        db.get_harness_tier_policy(session_id)
        if hasattr(db, "get_harness_tier_policy")
        else None
    )

    serving_recipe: dict[str, Any] = {
        "model_ref": session["model_ref"],
        "resolved_model": resolved_model,
        "tool_mode": session.get("tool_mode"),
        "context_window": session.get("context_window"),
        "context_window_source": session.get("context_window_source"),
        "max_output_tokens": session.get("max_output_tokens"),
        "temperature": session.get("temperature"),
        "lora_name": lora_name or (sub or {}).get("lora_name"),
        "tier_policy": (
            {
                "fast_model": tier_policy["fast_model"],
                "deep_model": tier_policy["deep_model"],
                "escalations_used": tier_policy["escalations_used"],
            }
            if tier_policy
            else None
        ),
    }

    if session.get("model_since_step") is not None:
        # It got the model after this step (Phase 584). Each reply says which
        # one wrote it, under meta.model.
        serving_recipe["model_since_step"] = session["model_since_step"]

    est_cost = cost_usd
    if est_cost is None and spend_fn is not None:
        try:
            est_cost = launched_cost(spend_fn(session_id))
        except Exception:
            est_cost = None

    patch_text = final_git_patch
    if isinstance(patch_text, str) and len(patch_text) > MAX_PATCH_CHARS:
        patch_text = (
            patch_text[:MAX_PATCH_CHARS]
            + f"\n... [patch truncated at {MAX_PATCH_CHARS} chars]"
        )

    trajectory = _serialize_trajectory(turns)
    metrics = _compute_metrics(
        session,
        turns,
        db=db,
        resolved_model=resolved_model,
        estimated_cost_usd=est_cost,
    )
    if verification_passed is None and check.note:
        metrics["verification_note"] = check.note     # why there is no verdict
    if baseline_passed is not None:
        metrics["baseline_passed"] = baseline_passed

    record: dict[str, Any] = {
        "id": new_agent_capsule_id(),
        "schema_version": AGENT_CAPSULE_SCHEMA_VERSION,
        "created_at": _utcnow(),
        "created_by": created_by or session.get("created_by"),
        "session_id": session_id,
        "parent_capsule_id": parent_capsule_id,
        "eval_id": eval_id,
        "candidate_label": candidate_label,
        "workspace_kind": session.get("workspace_kind", "none"),
        "workspace_git_commit": git_commit,
        "goal_prompt": goal_prompt,
        "model_ref": session["model_ref"],
        "resolved_model": resolved_model,
        "hf_commit_sha": _lookup_hf_commit_sha(db, session),
        "serving_recipe": serving_recipe,
        "trajectory": trajectory,
        "final_git_patch": patch_text,
        "verification_command": ver_cmd,
        "verification_passed": ver_ok,
        "metrics": metrics,
    }
    record["capsule_sha256"] = compute_agent_capsule_sha256(record)
    saved = db.insert_agent_capsule(record)
    return attach_integrity(saved)


# So much of one step stands in the Markdown export. The JSON has all of it.
STEP_CHARS = 2000


def _fenced(text: str, language: str = "") -> str:
    """As a block of code, whatever fences the text itself has."""
    longest = max((len(run) for run in re.findall(r"`{3,}", text)), default=2)
    fence = "`" * (longest + 1)
    return f"{fence}{language}\n{text}\n{fence}"


def export_capsule_markdown(capsule: dict[str, Any]) -> str:
    """Render a portable Markdown report of an Agent Run Capsule."""
    verified = attach_integrity(capsule)
    unchanged = "yes" if verified["integrity_ok"] else f"NO ({verified.get('integrity_error')})"
    ver = verified.get("verification_passed")
    m = verified.get("metrics") or {}
    ver_label = ("passed" if ver is True else "failed" if ver is False
                 else "not known" if verified.get("verification_command") else "none was run")

    def _known(v: Any) -> str:
        return f"`{v}`" if v else "not known"

    def _fmt(v: Any) -> str:
        return "not known" if v is None else str(v)

    since = (verified.get("serving_recipe") or {}).get("model_since_step")
    lines = [
        f"# Record of an agent session `{verified['id']}`",
        "",
        f"- **SHA-256 of this record:** `{verified['capsule_sha256']}`",
        f"- **Unchanged since it was written:** {unchanged}",
        f"- **Version of its format:** `{verified['schema_version']}`",
        f"- **Created at:** `{verified['created_at']}` (by `{verified.get('created_by') or 'unknown'}`)",
        f"- **Session:** `{verified['session_id']}`",
        f"- **Model:** `{verified['model_ref']}` (it answered as: {_known(verified.get('resolved_model'))})"
        + (f", since step {since}. Each step below says which model wrote it."
           if since is not None else ""),
        f"- **Folder:** `{verified.get('workspace_kind')}` (git commit: {_known(verified.get('workspace_git_commit'))})",
        f"- **Check at the end:** **{ver_label}**"
        + (f" (`{verified['verification_command']}`)" if verified.get("verification_command") else "")
        + (f": {m['verification_note']}" if m.get("verification_note") else ""),
        "",
        "## Goal",
        "",
        verified.get("goal_prompt") or "_(empty)_",
        "",
        "## Numbers",
        "",
        "| What | Value |",
        "|---|---|",
        f"| Replies of the model | {_fmt(m.get('turns'))} |",
        f"| Tokens read | {_fmt(m.get('prompt_tokens'))} |",
        f"| Of them from the cache | {_fmt(m.get('cached_tokens'))} |",
        f"| Tokens written | {_fmt(m.get('completion_tokens'))} |",
        f"| Share from the cache | {_fmt(m.get('cache_hit_ratio'))} |",
        f"| Average wait for the first token (ms) | {_fmt(m.get('avg_ttft_ms'))} |",
        f"| Average tokens per second | {_fmt(m.get('avg_tok_per_sec'))} |",
        f"| Tool calls (failed) | {_fmt(m.get('tool_calls_total'))} ({_fmt(m.get('tool_calls_failed'))}) |",
        f"| Share of tool calls that failed | {_fmt(m.get('tool_call_error_rate'))} |",
        f"| Time (s) | {_fmt(m.get('wall_seconds'))} |",
        f"| Estimated cost (USD) | {_fmt(m.get('estimated_cost_usd'))} |",
        "",
        f"## What happened ({len(verified.get('trajectory') or [])} turns)",
        "",
    ]
    for t in verified.get("trajectory") or []:
        role = t.get("role", "?")
        step = t.get("step_index", "?")
        if role == "tool":
            lines.append(f"### Step {step}: tool `{t.get('tool_name')}`")
        else:
            wrote = (t.get("meta") or {}).get("model") if since is not None else None
            lines.append(f"### Step {step}: {role}" + (f", by {wrote}" if wrote else ""))
        if t.get("content"):
            text = str(t["content"])
            shown = text[:STEP_CHARS]
            lines.append(_fenced(shown) if role == "tool" else shown)
            if len(text) > STEP_CHARS:
                lines.extend(["", f"_({len(text) - STEP_CHARS:,} more characters are in the "
                                  f"JSON export)_"])
        if t.get("tool_calls"):
            lines.append(_fenced(json.dumps(t["tool_calls"], indent=2, ensure_ascii=False),
                                 "json"))
        lines.append("")

    if verified.get("final_git_patch"):
        lines.extend([
            "## What it changed",
            "",
            _fenced(verified["final_git_patch"], "diff"),
            "",
        ])
    return "\n".join(lines)
