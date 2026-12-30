"""Pure: what the audit trail says for the short names in it (Phase 543).

The log keeps "task_enqueue" by "mcp": agents, tests and older rows know them.
Whoever reads the page gets "job queued" by "agent", and can look for either.
A name that is plain with its lines taken out ("file upload") is not listed.
"""

ACTIONS = {
    "auto_manage_failed": "job with its own GPU failed",
    "auto_manage_running": "job with its own GPU runs",
    "backend_died_unrecorded": "Manifold had ended without closing",
    "backend_started": "Manifold started",
    "backend_stopped": "Manifold closed",
    "boot_times": "how long the start of a machine took",
    "bootstrap_started": "setup script started",
    "capacity_cross_provider_unverified": "costs at another cloud not known",
    "ceiling_termination": "machine ended at its time limit",
    "connection_redialled": "connected again",
    "data_rescue": "files saved before the end",
    "detached_finished": "background run ended",
    "detached_started": "background run started",
    "external_termination_detected": "machine ended outside Manifold",
    "harness_tier_escalate": "deeper model used",
    "harness_tier_policy_update": "rules for the deeper model changed",
    "ide_attach": "set up for VS Code or Cursor",
    "idle_deferred_gpu_busy": "idle, but kept because its GPU works",
    "idle_termination": "machine ended because it was idle",
    "instance_adopted": "machine found at the cloud",
    "instance_command": "command on a machine",
    "instance_renamed": "machine renamed",
    "instance_terminated": "machine ended",
    "instance_unreachable": "machine does not answer",
    "keep_alive": "idle limit switched off or on",
    "launch_requested": "machine asked for",
    "local_terminal_open": "terminal on this computer opened",
    "machine_left_running": "machine left running in another account",
    "nobody_watched": "Manifold was away while machines ran",
    "orphan_repaired": "machine of a failed launch found",
    "policy_denied": "launch refused by the policy",
    "preferences_update": "settings changed",
    "provisioning_incomplete": "setup of a machine not complete",
    "reconnect_on_startup": "connected again after the start",
    "resume_pending_launches": "launches taken up again",
    "run_detached": "background run",
    "settings_lambda_key": "Lambda's key saved",
    "setup_finished_late": "setup of a machine finished late",
    "sync_ephemeral": "scratch disk saved",
    "task_cancelled": "job cancelled",
    "task_dispatch": "job sent to its machine",
    "task_enqueue": "job queued",
    "task_enqueue_auto": "job with its own GPU queued",
    "task_put_back": "job queued again",
    "task_readopt": "job found running after the start",
    "task_skipped": "job skipped",
    "telemetry_pruned": "old GPU readings deleted",
    "terminate_home_files": "not ended because of the home folder",
    "terminate_home_lost": "home folder given up",
}
ACTORS = {"mcp": "agent", "backend": "Manifold", "autopilot": "Autopilot",
          "harness": "agent session"}


def said(action: str) -> str:
    return ACTIONS.get(action) or action.replace("_", " ")


def meant(text: str, words: dict[str, str]) -> list[str]:
    """The short names whose words hold this text."""
    return [name for name, word in words.items() if text.lower() in word.lower()]
