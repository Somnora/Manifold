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


def canonical_json(value: Any) -> str:
    """The byte representation capsule integrity hashes are defined over."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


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
    if template.parameters:
        raw["parameters"] = [
            {
                "name": p.name,
                "type": p.type,
                "description": p.description,
                **({"default": p.default} if not p.required else {}),
                **({"arg_allowlist": list(p.arg_allowlist)}
                   if p.arg_allowlist else {}),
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
    if template.user:
        raw["user"] = template.user
    if template.entrypoint:
        raw["entrypoint"] = template.entrypoint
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
) -> dict:
    """The frozen snapshot of a submission.

    model_source (Phase 115, deploys only): where the served model came
    from - its HuggingFace commit sha and whether the server is pinned to
    it. Added only when given, so every other capsule keeps the exact
    shape (and hash inputs) it always had."""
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
    return snapshot


def _model_lines(model: dict | None) -> list[str]:
    if not model:
        return []
    sha = model.get("hf_commit_sha")
    pinned = model.get("revision_pinned")
    return [
        f"- Model: `{model.get('model_id')}` ({model.get('source')})",
        (f"- HuggingFace commit: `{sha}` "
         + ("(the server is pinned to it)" if pinned else
            "(recorded at planning; the server downloads the repo's main)"))
        if sha else "- HuggingFace commit: unknown",
    ]


def capsule_markdown(capsule: dict) -> str:
    """Human-portable export. Unknown facts stay explicitly unknown."""
    snapshot = capsule["snapshot"]
    template = snapshot["template"]
    env = snapshot["environment"]
    result = capsule.get("result")
    lines = [
        f"# Manifold Run Capsule {capsule['id']}",
        "",
        f"- Task: `{capsule['task_id']}`",
        f"- Created: {capsule['created_at']}",
        f"- Parent capsule: `{capsule['parent_capsule_id']}`"
        if capsule.get("parent_capsule_id") else "- Parent capsule: none",
        f"- Capsule SHA-256: `{capsule['capsule_sha256']}`",
        f"- Integrity verified: {str(bool(capsule['integrity_verified'])).lower()}",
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
        "",
        "## Normalized parameters",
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
        lines.extend(["", "## Result", "", "Run not settled; no immutable result exists yet."])
        return "\n".join(lines) + "\n"

    lines.extend([
        "",
        "## Result",
        "",
        f"- Status: `{result['status']}`",
        f"- Started: {result['started_at'] or 'not observed'}",
        f"- Finished: {result['finished_at'] or 'not observed'}",
        f"- Instance: `{result['instance_id']}`" if result.get("instance_id") else "- Instance: none",
        f"- Runtime: {result['runtime_seconds']} seconds"
        if result.get("runtime_seconds") is not None else "- Runtime: unknown",
        f"- Cost: ${result['actual_cost_cents'] / 100:.2f}"
        if result.get("actual_cost_cents") is not None else "- Cost: unknown",
        f"- Resolved image digest: `{result['resolved_image_digest']}`"
        if result.get("resolved_image_digest") else "- Resolved image digest: not observed",
        f"- Logs SHA-256: `{result['logs_sha256']}`",
        f"- Result SHA-256: `{capsule['result_sha256']}`",
        f"- Result integrity verified: {str(bool(capsule['result_integrity_verified'])).lower()}",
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
