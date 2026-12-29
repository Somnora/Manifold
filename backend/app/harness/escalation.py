"""Explicit hybrid local <-> cloud-GPU escalation for harness sessions (Phase 121).

Design invariants:
- NEVER escalates silently. A session without a `harness_tier_policies` row
  always calls its configured `model_ref`.
- Escalation is strictly single-turn: when armed (either via the `escalate_turn`
  tool, via consecutive `verify_workspace` failures reaching
  `auto_escalate_after_failures`, or via an operator `PUT /tier-policy`),
  the NEXT model turn resolves `deep_model` through the Gateway with full
  session history preserved, and the turn after automatically returns to
  `fast_model`.
- Budgeted by `max_escalations` (1..50). Once `escalations_used >= max_escalations`,
  further escalations are refused with an actionable message.
- `commit_escalation()` is called only after the escalated turn completes, so a
  transient retryable error during `_call_model` never burns budget or silently
  downgrades the retry back to `fast_model`.
"""

from __future__ import annotations

from typing import Any

ESCALATION_TOOL_NAME = "escalate_turn"
DEFAULT_AUTO_ESCALATE_AFTER = 2
DEFAULT_MAX_ESCALATIONS = 5
MAX_AUTO_ESCALATE_THRESHOLD = 20
MAX_ESCALATION_BUDGET = 50


class TierPolicyError(ValueError):
    """Invalid hybrid tier policy or refused escalation."""


def _has_surrogate_or_ctrl(text: str) -> bool:
    for ch in text:
        cp = ord(ch)
        if 0xD800 <= cp <= 0xDFFF or cp < 0x20:
            return True
    return False


# What a policy holds that somebody chose; the rest are counters.
POLICY_SETTINGS = ("deep_model", "auto_escalate_after_failures", "max_escalations",
                   "require_approval")


def validate_tier_policy(raw: dict[str, Any], *, fast_model: str) -> dict[str, Any]:
    """Validate and normalize a hybrid tier policy dict."""
    if not isinstance(raw, dict):
        raise TierPolicyError("model_tier_policy must be an object")
    fast = (fast_model or "").strip()
    deep = str(raw.get("deep_model") or "").strip()
    if not deep:
        raise TierPolicyError("deep_model is required for a hybrid tier policy")
    if len(deep) > 300 or _has_surrogate_or_ctrl(deep):
        raise TierPolicyError("deep_model contains invalid characters or exceeds 300 chars")
    if deep == fast:
        raise TierPolicyError(
            f"deep_model ({deep!r}) must differ from the session's fast model ({fast!r})"
        )

    after_raw = raw.get("auto_escalate_after_failures", DEFAULT_AUTO_ESCALATE_AFTER)
    if isinstance(after_raw, bool) or not isinstance(after_raw, int):
        raise TierPolicyError("auto_escalate_after_failures must be an integer")
    if not (0 <= after_raw <= MAX_AUTO_ESCALATE_THRESHOLD):
        raise TierPolicyError(
            f"auto_escalate_after_failures must be between 0 and {MAX_AUTO_ESCALATE_THRESHOLD}"
        )

    max_raw = raw.get("max_escalations", DEFAULT_MAX_ESCALATIONS)
    if isinstance(max_raw, bool) or not isinstance(max_raw, int):
        raise TierPolicyError("max_escalations must be an integer")
    if not (1 <= max_raw <= MAX_ESCALATION_BUDGET):
        raise TierPolicyError(
            f"max_escalations must be between 1 and {MAX_ESCALATION_BUDGET}"
        )

    req_approval = raw.get("require_approval", False)
    if not isinstance(req_approval, bool):
        raise TierPolicyError("require_approval must be a boolean")

    return {
        "fast_model": fast,
        "deep_model": deep,
        "auto_escalate_after_failures": after_raw,
        "max_escalations": max_raw,
        "require_approval": req_approval,
    }


def request_manual_escalation(db, session_id: str, reason: str) -> dict:
    """Arm next-turn escalation for a session with a configured tier policy."""
    policy = db.get_harness_tier_policy(session_id)
    if policy is None:
        raise TierPolicyError(
            "this session has no hybrid tier policy configured "
            "(configure one via PUT /harness/sessions/{id}/tier-policy)"
        )
    if policy["escalations_used"] >= policy["max_escalations"]:
        raise TierPolicyError(
            f"escalation budget exhausted ({policy['escalations_used']}/"
            f"{policy['max_escalations']} deep turns already used)"
        )
    clean_reason = (reason or "requested deep-model turn").strip()[:500]
    updated = db.update_harness_tier_policy(
        session_id,
        next_turn_escalated=True,
        pending_reason=clean_reason,
    )
    return updated or policy


def record_verify_outcome(db, session_id: str, passed: bool | None) -> dict | None:
    """Track consecutive `verify_workspace` failures and arm auto-escalation
    once the policy's threshold is reached.

    Returns an event payload dict when auto-escalation is armed, else None.
    Respects `require_approval`: never auto-arms when approval is required.
    """
    if passed is None:
        return None
    policy = db.get_harness_tier_policy(session_id)
    if policy is None:
        return None
    if passed:
        if policy["consecutive_failures"] != 0:
            db.update_harness_tier_policy(session_id, consecutive_failures=0)
        return None

    failures = int(policy["consecutive_failures"]) + 1
    threshold = int(policy["auto_escalate_after_failures"])
    can_auto = (
        threshold > 0
        and failures >= threshold
        and policy["escalations_used"] < policy["max_escalations"]
        and not policy["next_turn_escalated"]
        and not policy["require_approval"]
    )
    if can_auto:
        reason = f"auto-escalated after {failures} consecutive verify_workspace failures"
        db.update_harness_tier_policy(
            session_id,
            consecutive_failures=0,
            next_turn_escalated=True,
            pending_reason=reason,
        )
        return {
            "fast_model": policy["fast_model"],
            "deep_model": policy["deep_model"],
            "trigger": "auto_verify_failures",
            "consecutive_failures": failures,
            "reason": reason,
        }
    db.update_harness_tier_policy(session_id, consecutive_failures=failures)
    return None


def peek_turn_tier(
    db, session_id: str, default_model: str
) -> tuple[str, str | None, str | None, dict | None]:
    """Choose the model for the upcoming turn without burning budget yet.

    Returns `(model_ref, tier, reason, policy)`:
    - `(default_model, None, None, None)` when no policy exists.
    - `(default_model, "fast", None, policy)` for normal fast turns.
    - `(deep_model, "deep", reason, policy)` when next-turn escalation is armed
      and within `max_escalations`.
    """
    policy = db.get_harness_tier_policy(session_id)
    if policy is None:
        return default_model, None, None, None
    if not policy["next_turn_escalated"]:
        return default_model, "fast", None, policy
    if policy["escalations_used"] >= policy["max_escalations"]:
        updated = db.update_harness_tier_policy(
            session_id, next_turn_escalated=False, pending_reason=None
        )
        return default_model, "fast", None, updated
    reason = policy.get("pending_reason") or "escalated turn"
    return policy["deep_model"], "deep", reason, policy


def commit_escalation(db, session_id: str) -> dict | None:
    """Finalize one escalated turn after the deep model has answered, returning
    subsequent turns automatically to `fast_model`."""
    policy = db.get_harness_tier_policy(session_id)
    if policy is None:
        return None
    return db.update_harness_tier_policy(
        session_id,
        escalations_used=int(policy["escalations_used"]) + 1,
        next_turn_escalated=False,
        pending_reason=None,
    )
