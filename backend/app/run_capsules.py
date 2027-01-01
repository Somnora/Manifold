"""Immutable, portable execution snapshots for Manifold jobs.

The task table is mutable operational state: rows move from queued to running
to settled and users may clear that history.  A run capsule is the opposite.
Its submission snapshot is inserted once, its terminal result is inserted
once, and neither has an update API.  Replays create a new capsule linked to
their source.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import yaml

from .templates import JobTemplate, render_template


CAPSULE_SCHEMA_VERSION = 1
_DIGEST_RE = re.compile(r"(?:Digest:\s*|@)(sha256:[0-9a-fA-F]{64})")
# A full git commit id. Anything else passed as a HuggingFace revision is a
# branch or a tag, which can move after the capsule is written.
_COMMIT_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")


def canonical_json(value: Any) -> str:
    """The byte representation capsule integrity hashes are defined over."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


UNSTORABLE_TEXT = ("the request contains text that cannot be stored as "
                   "UTF-8 (a lone surrogate character)")


def storable(value: Any) -> bool:
    """Whether a submission can be hashed and stored. JSON can carry half
    of a surrogate pair as an escape ("\\ud800"); Python accepts it as a
    string, but it has no UTF-8 encoding, so the capsule hash and the
    SQLite write both fail on it. Callers refuse such a submission up
    front (UNSTORABLE_TEXT) instead of failing halfway through enqueue."""
    try:
        canonical_json(value).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def capsule_sha256(*, task_id: str, parent_capsule_id: str | None,
                   created_at: str, template_name: str,
                   snapshot: dict) -> str:
    """Hash every immutable submission fact, not only the JSON snapshot."""
    return sha256_text(canonical_json({
        "task_id": task_id,
        "parent_capsule_id": parent_capsule_id,
        "created_at": created_at,
        "template_name": template_name,
        "snapshot": snapshot,
    }))


def image_digest_from_ref(image: str) -> str | None:
    match = re.search(r"@(sha256:[0-9a-fA-F]{64})$", image)
    return match.group(1).lower() if match else None


def image_digest_from_logs(lines: list[dict], image_ref: str) -> str | None:
    """Best observed image digest, without pretending every pull reports one."""
    pinned = image_digest_from_ref(image_ref)
    if pinned:
        return pinned
    for row in lines:
        match = _DIGEST_RE.search(str(row.get("line") or ""))
        if match:
            return match.group(1).lower()
    return None


def template_spec_yaml(template: JobTemplate) -> str:
    """Serialize the validated, still-parameterized template for replay.

    The rendered YAML is the human proof of what was submitted.  This second
    snapshot is the executable specification: it retains parameter schemas
    and placeholders so the dispatcher can reconstruct the same safe
    JobTemplate even if the live template file changes or disappears.
    """
    raw: dict[str, Any] = {
        "name": template.name,
        "description": template.description,
        "image": template.image,
        "command": template.command,
    }
    if template.based_on:
        raw["based_on"] = template.based_on
    if template.parameters:
        raw["parameters"] = [
            {
                "name": p.name,
                "type": p.type,
                "description": p.description,
                **({"default": p.default} if not p.required else {}),
                **({"arg_allowlist": list(p.arg_allowlist)}
                   if p.arg_allowlist else {}),
                **p.limits(),
            }
            for p in template.parameters
        ]
    if template.volumes:
        raw["volumes"] = [
            {
                "host": v.host,
                "container": v.container,
                **({"read_only": True} if v.read_only else {}),
                **({"fallback_ephemeral": True}
                   if v.fallback_ephemeral else {}),
                **({"optional_persistent": True}
                   if v.optional_persistent else {}),
            }
            for v in template.volumes
        ]
    if template.ports:
        raw["ports"] = [
            {"host": p.host, "container": p.container}
            for p in template.ports
        ]
    if template.env:
        raw["env"] = template.env
    if template.gpu:
        raw["gpu"] = template.gpu
    if template.network:
        raw["network"] = template.network
    if template.cluster:
        # Phase 118: without it a frozen mesh spec would not even parse
        # (network: mesh requires the block), so it is never dropped here.
        raw["cluster"] = template.cluster.to_dict()
    if template.user:
        raw["user"] = template.user
    if template.entrypoint:
        raw["entrypoint"] = template.entrypoint
    if template.x86_only:
        raw["x86_only"] = True
    if template.needs_model:
        raw["needs_model"] = template.needs_model.to_dict()
    if template.needs_files:
        raw["needs_files"] = list(template.needs_files)
    # Phase 114. role is written out explicitly so a frozen spec keeps its
    # classification even if the inference rule ever changes; secret_env
    # carries NAMES only (the value is never part of any template).
    raw["role"] = template.role
    if template.secret_env:
        raw["secret_env"] = list(template.secret_env)
    return yaml.safe_dump(raw, sort_keys=False, allow_unicode=True)


def build_capsule_snapshot(
    *,
    template: JobTemplate,
    parameters: dict,
    filesystem: str,
    auto_manage: bool,
    gpu_type: str | None,
    provider: str | None,
    region: str | None,
    target_instance_id: str | None,
    dependency_graph: list[dict],
    created_by: str | None,
    code_revision: str | None,
    input_artifacts: list[dict],
    model_source: dict | None = None,
    target_launch_id: str | None = None,
    group: dict | None = None,
    files: list[dict] | None = None,
    copy_results: bool = False,
) -> dict:
    """The frozen snapshot of a submission.

    model_source (Phase 115, deploys only): where the served model came
    from - its HuggingFace commit sha and whether the server is pinned to
    it. Added only when given, so every other capsule keeps the exact
    shape (and hash inputs) it always had.

    group (Phase 118, cluster group members only): the group this run is
    one member of - its id, the cluster, this member's rank and role, and
    every member's task and capsule id - plus the image every member runs
    and its digest ("not captured" when it was not known at submission).
    Added only when given, for the same reason.

    files, copy_results (Phase 496): what came with the job and that its
    results are wanted here, for a replay. Added only when given."""
    rendered = render_template(template, parameters, filesystem)["rendered"]
    rendered_doc = yaml.safe_load(rendered) or {}
    spec = template_spec_yaml(template)
    snapshot = {
        "schema_version": CAPSULE_SCHEMA_VERSION,
        "template": {
            "name": template.name,
            "spec_yaml": spec,
            "spec_sha256": sha256_text(spec),
            "rendered_yaml": rendered,
            "rendered_sha256": sha256_text(rendered),
            "image_ref": template.image,
            "image_digest": image_digest_from_ref(template.image),
        },
        "parameters": parameters,
        "dependency_graph": dependency_graph,
        "environment": {
            "auto_manage": auto_manage,
            "gpu_type": gpu_type,
            "provider": provider,
            "region": region,
            "filesystem": None if filesystem == "<filesystem>" else filesystem,
            "target_instance_id": target_instance_id,
        },
        "mounts": rendered_doc.get("volumes") or [],
        "code_revision": code_revision or None,
        "input_artifacts": input_artifacts,
        "created_by": created_by,
    }
    if target_launch_id:
        snapshot["environment"]["target_launch_id"] = target_launch_id
    if model_source is not None:
        snapshot["model"] = model_source
    if group is not None:
        snapshot["group"] = group
    if files:
        snapshot["files"] = [{key: file[key] for key in ("path", "sha256", "bytes", "folder")
                              if key in file} for file in files]
    if copy_results:
        snapshot["copy_results"] = True
    return snapshot


GROUP_DIGEST_NOT_CAPTURED = "not captured"


def _group_lines(group: dict | None) -> list[str]:
    if not group:
        return []
    lines = [
        f"- Cluster group: `{group.get('group_id')}` on cluster "
        f"`{group.get('cluster_id')}`, rank {group.get('rank')} of "
        f"{group.get('size')} ({group.get('role')})",
        "- Group members: " + ", ".join(
            f"rank {m.get('rank')} `{m.get('task_id')}`"
            for m in group.get("members") or []),
    ]
    digest = group.get("image_digest")
    lines.append(
        f"- Image every member runs: `{group.get('image_ref')}`"
        + (f" (digest `{digest}`)"
           if digest and digest != GROUP_DIGEST_NOT_CAPTURED
           else " (digest not captured at submission)"))
    return lines


def manual_job_snapshot(*, template: JobTemplate, parameters: dict,
                        launch: dict | None,
                        target_instance_id: str | None,
                        created_by: str | None,
                        files: list[dict] | None = None,
                        copy_results: bool = False) -> dict:
    """The snapshot for a job queued onto connected hardware by a caller
    inside the backend (Autopilot's run_job, the chat tools' run_job).

    It records the same facts POST /tasks records for a manual job. launch
    is the target instance's launch row when the job is pinned to an
    instance and Manifold launched it; otherwise None, and the environment
    stays "not fixed at submission" rather than guessed. parameters must
    already be coerced.
    """
    launch = launch or {}
    return build_capsule_snapshot(
        template=template,
        parameters=parameters,
        filesystem=launch.get("filesystem") or "<filesystem>",
        auto_manage=False,
        gpu_type=launch.get("launched_type"),
        provider=launch.get("provider"),
        region=launch.get("region"),
        target_instance_id=target_instance_id,
        dependency_graph=[],
        created_by=created_by,
        code_revision=None,
        input_artifacts=as_artifacts(files),
        files=files, copy_results=copy_results,
    )


def as_artifacts(files: list[dict] | None) -> list[dict]:
    """The files that came with a job, as the inputs that its record names."""
    return [{key: file[key] for key in ("path", "sha256", "bytes")} for file in files or []]


def is_commit_sha(revision: Any) -> bool:
    return isinstance(revision, str) and bool(
        _COMMIT_SHA_RE.fullmatch(revision))


def model_pin(*, revision: str | None, inspected_sha: str | None,
              local: bool = False) -> dict:
    """What a deploy capsule may say about WHICH commit a server loads.

    revision is what the server is told to load (`--revision`), or None.
    inspected_sha is what the repo's main was when Manifold looked the
    model up. A plan compiled in the same request pins the server to the
    commit it inspected, so the two are equal. A SUPPLIED plan can differ:
    the repo moved after planning, the plan was edited, or the revision is
    a branch name. So the two are recorded under their own names:

    - hf_commit_sha: the commit the server loads, when that is known.
      A commit revision is that commit. A branch or tag is None: what it
      points to when the server downloads it is not known here. With no
      revision the server downloads main, and this is what main was when
      inspected (revision_pinned false says it is not a pin).
    - revision_pinned: true only for a full commit id. A branch or tag
      can move, so it is not a pin.
    - hf_main_sha: what main was when inspected, or None if the lookup
      did not answer. Never presented as what is served.

    local: the model is a path on the instance, not a HuggingFace repo.
    There is no commit to record and nothing to pin.
    """
    revision = revision or None
    if local:
        return {"hf_commit_sha": None, "hf_main_sha": None,
                "revision": revision, "revision_pinned": False}
    pinned = is_commit_sha(revision)
    if pinned:
        served_sha = revision
    elif revision:
        served_sha = None
    else:
        served_sha = inspected_sha or None
    return {
        "hf_commit_sha": served_sha,
        "hf_main_sha": inspected_sha or None,
        "revision": revision,
        "revision_pinned": pinned,
    }


def _model_lines(model: dict | None) -> list[str]:
    if not model:
        return []
    sha = model.get("hf_commit_sha")
    revision = model.get("revision")
    lines = [f"- Model: `{model.get('model_id')}` ({model.get('source')})"]
    # Judged from the revision itself, not from the stored flag, so an
    # export can never call a branch name or another commit "the pin".
    if model.get("source") == "local":
        lines.append("- HuggingFace commit: none (a local path on the "
                     "instance, not a HuggingFace repo)")
    elif is_commit_sha(revision):
        lines.append(f"- HuggingFace commit: `{revision}` "
                     f"(the server is pinned to it)")
    elif revision:
        lines.append(f"- HuggingFace revision: `{revision}` (a branch or "
                     f"tag, not a commit; what it pointed to when the "
                     f"server downloaded it was not recorded)")
    elif sha:
        lines.append(f"- HuggingFace commit: `{sha}` (recorded at "
                     f"planning; the server downloads the repo's main)")
    else:
        lines.append("- HuggingFace commit: unknown")
    return lines


def _yes(value: object) -> str:
    return "yes" if value else "no"


def capsule_markdown(capsule: dict) -> str:
    """Human-portable export. Unknown facts stay explicitly unknown."""
    snapshot = capsule["snapshot"]
    template = snapshot["template"]
    env = snapshot["environment"]
    result = capsule.get("result")
    lines = [
        f"# Run record {capsule['id']}",
        "",
        f"- Task: `{capsule['task_id']}`",
        f"- Created: {capsule['created_at']}",
        f"- Repeats the run: `{capsule['parent_capsule_id']}`"
        if capsule.get("parent_capsule_id") else "- Repeats no other run",
        f"- SHA-256 of this record: `{capsule['capsule_sha256']}`",
        f"- Unchanged since it was written: {_yes(capsule['integrity_verified'])}",
        f"- Template: `{template['name']}`",
        f"- Rendered template SHA-256: `{template['rendered_sha256']}`",
        f"- Image: `{template['image_ref']}`",
        f"- Image digest at submission: `{template['image_digest']}`"
        if template.get("image_digest") else "- Image digest at submission: unknown",
        f"- Provider: `{env['provider']}`" if env.get("provider") else "- Provider: not fixed at submission",
        f"- GPU: `{env['gpu_type']}`" if env.get("gpu_type") else "- GPU: not fixed at submission",
        f"- Region: `{env['region']}`" if env.get("region") else "- Region: not fixed at submission",
        f"- Filesystem: `{env['filesystem']}`" if env.get("filesystem") else "- Filesystem: resolved at dispatch",
        f"- Code revision: `{snapshot['code_revision']}`"
        if snapshot.get("code_revision") else "- Code revision: not supplied",
        *_model_lines(snapshot.get("model")),
        *_group_lines(snapshot.get("group")),
        "",
        "## Settings",
        "",
        "````json",
        json.dumps(snapshot["parameters"], indent=2, sort_keys=True,
                   ensure_ascii=False),
        "````",
        "",
        "## Rendered template",
        "",
        "````yaml",
        template["rendered_yaml"].rstrip(),
        "````",
        "",
        "## Inputs and dependencies",
        "",
        "````json",
        json.dumps({
            "input_artifacts": snapshot.get("input_artifacts") or [],
            "dependency_graph": snapshot.get("dependency_graph") or [],
            "mounts": snapshot.get("mounts") or [],
        }, indent=2, sort_keys=True, ensure_ascii=False),
        "````",
    ]
    if result is None:
        # task_present is False once the task row is gone. A run with no
        # result AND no task can never settle, so "not yet" would be false.
        lines.extend(["", "## Result", "", (
            "The job was removed before its result was written down. What "
            "happened to it is not known, and will not be."
            if capsule.get("task_present") is False else
            "The run has not ended, so there is no result yet.")])
        return "\n".join(lines) + "\n"

    lines.extend([
        "",
        "## Result",
        "",
        f"- Status: `{result['status']}`",
        f"- Started: {result['started_at'] or 'not observed'}",
        f"- Finished: {result['finished_at'] or 'not observed'}",
        f"- Machine: `{result['instance_id']}`" if result.get("instance_id") else "- Machine: none",
        f"- Runtime: {result['runtime_seconds']} seconds"
        if result.get("runtime_seconds") is not None else "- Runtime: unknown",
        f"- Cost: ${result['actual_cost_cents'] / 100:.2f}"
        if result.get("actual_cost_cents") is not None else "- Cost: unknown",
        f"- Resolved image digest: `{result['resolved_image_digest']}`"
        if result.get("resolved_image_digest") else "- Resolved image digest: not observed",
        f"- Logs SHA-256: `{result['logs_sha256']}`",
        f"- Result SHA-256: `{capsule['result_sha256']}`",
        f"- Unchanged since it was written: {_yes(capsule['result_integrity_verified'])}",
    ])
    if result.get("error"):
        lines.extend(["", "### Error", "", result["error"]])
    lines.extend([
        "",
        "### Outputs",
        "",
        *([f"- `{p}`" for p in result.get("output_paths") or []]
          or ["- none recorded"]),
        "",
        "### Logs",
        "",
        "````text",
        *[row["line"] for row in result.get("logs") or []],
        "````",
    ])
    return "\n".join(lines) + "\n"
