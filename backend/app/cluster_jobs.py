"""One distributed run across a cluster's nodes: a cluster group (Phase 118).

A cluster group is N tasks of one network: mesh template, one per node of
a multi-node cluster whose mesh is proven: rank 0 is the head (it serves
the template's ports, if any), every other rank is a worker. This module
makes one:

- member_parameters (pure) fills in, per node, the facts the template's
  `cluster` block names (rank, node count, this node's and the head's mesh
  address, the mesh interface, the role), from the cluster's recorded mesh.
  A caller may not set those: they are the mesh's, not the caller's.
- submit_group puts the whole group in the queue in ONE transaction, each
  member with a run capsule naming its group and every sibling, after the
  same guards every task passes (parameters, remote code) and the mesh
  guard (orchestrator.guard_mesh_task) for each member.

The routes (POST /clusters/{id}/serve and POST /clusters/{id}/jobs) call
submit_group. The dispatcher then starts every member together and stops
the rest when one fails (see Dispatcher._pick_dispatchable and
_finish_task); a lone member is never replayed.

The image. Every member runs the identical image reference: the template's.
When the registry answers with a digest at submission, every member's
frozen spec is pinned to that digest (repo@sha256:...), so no node can pull
a different build than another (vLLM, SGLang, torch and Ray all need the
same version on every rank). When it does not, the tag is kept and the
capsule says the digest was "not captured".
"""

from __future__ import annotations

import dataclasses
import uuid

from . import serving
from .dispatcher import ParameterError, coerce_parameters
from .image_checker import parse_image_ref
from .orchestrator import LaunchRejected
from .run_capsules import (GROUP_DIGEST_NOT_CAPTURED, build_capsule_snapshot,
                           image_digest_from_ref)
from .templates import JobTemplate


def member_parameters(template: JobTemplate, shared: dict,
                      plan: dict) -> list[dict]:
    """Each member's parameters, rank order: `shared` plus the facts.

    Raises LaunchRejected(422) when the caller set a parameter that the
    cluster block says Manifold fills in: an address the caller typed is
    exactly what the mesh guard exists to keep out, and silently
    overwriting it would hide that the caller expected something else."""
    spec = template.cluster
    if spec is None:
        raise LaunchRejected(
            422, f"{template.name} does not declare network: mesh and a "
                 f"cluster block, so it cannot run across a cluster's nodes",
            reason_code="mesh")
    filled = set(spec.facts.values())
    clash = sorted(set(shared or {}) & filled)
    if clash:
        raise LaunchRejected(
            422, f"parameter(s) {', '.join(clash)} are filled in by Manifold "
                 f"for each node from the cluster's proven mesh; leave them "
                 f"out", reason_code="mesh")
    members = plan["members"]
    out = []
    for m in members:
        facts = {"rank": m["rank"], "node_count": len(members),
                 "mesh_ip": m["mesh_ip"],
                 "head_mesh_ip": plan["head_mesh_ip"],
                 "mesh_interface": plan["interface"], "role": m["role"]}
        values = dict(shared or {})
        for fact, pname in spec.facts.items():
            values[pname] = facts[fact]
        out.append(values)
    return out


def pinned_image(image: str, digest: str | None) -> str:
    """`image` pinned to `digest` (repo@sha256:...), or unchanged when there
    is no digest or the reference already carries one."""
    if not digest or image_digest_from_ref(image):
        return image
    if "@" in image:
        return image
    last = image.rsplit("/", 1)[-1]
    name = image.rsplit(":", 1)[0] if ":" in last else image
    return f"{name}@{digest}"


async def resolve_group_image(template: JobTemplate, image_checker
                              ) -> tuple[str, str | None, str]:
    """(image every member runs, its digest or None, where the digest came
    from). A reference already pinned by digest is its own answer. Else the
    registry is asked once, when an image checker is configured; a
    definitive "not found" refuses the group before anything is queued.
    Anything undetermined keeps the tag (the dispatcher's own preflight
    asks again before each member runs)."""
    pinned = image_digest_from_ref(template.image)
    if pinned:
        return template.image, pinned, "pinned in the template"
    if image_checker is None:
        return template.image, None, "no registry check configured"
    try:
        parse_image_ref(template.image)
        check = await image_checker.image_exists(template.image)
    except Exception as exc:   # noqa: BLE001 - a check never blocks
        return template.image, None, f"registry check failed: {exc}"[:200]
    if check.definitely_missing:
        raise LaunchRejected(
            409, f"image {template.image} cannot be pulled: {check.detail}",
            reason_code="image")
    digest = getattr(check, "digest", None)
    if digest:
        return (pinned_image(template.image, digest), digest,
                "registry, at submission")
    return template.image, None, check.detail


async def submit_group(*, orchestrator, queue, db, templates: dict,
                       template: JobTemplate, shared_parameters: dict,
                       cluster_id: str, created_by: str | None,
                       image_checker=None,
                       model_source: dict | None = None,
                       stage: str = "cluster") -> dict:
    """Queue one cluster group: every member and its capsule, or nothing.

    Order matters. The one await (the registry) comes first; every check
    that can refuse runs after it and before the write, with nothing
    awaited in between, so no other submission can take the cluster or the
    head's port in the gap. Raises LaunchRejected with the reason."""
    if not template.is_mesh or template.cluster is None:
        raise LaunchRejected(
            422, f"{template.name} does not run across a cluster's nodes "
                 f"(it declares no network: mesh); run it on one node with "
                 f"POST /tasks and target_instance_id", reason_code="mesh")
    # Early refusal (nothing awaited yet) for a cluster that cannot take a
    # group at all; asked again below, after the registry call.
    orchestrator.cluster_group_plan(cluster_id, new_group=True)
    image, digest, digest_source = await resolve_group_image(
        template, image_checker)

    plan = orchestrator.cluster_group_plan(cluster_id, new_group=True)
    raw = member_parameters(template, shared_parameters, plan)
    frozen = (template if image == template.image
              else dataclasses.replace(template, image=image))
    coerced: list[dict] = []
    for m, values in zip(plan["members"], raw):
        try:
            params = coerce_parameters(frozen, values)
        except ParameterError as exc:
            raise LaunchRejected(422, str(exc)) from None
        # It would wait in the queue for ever (Phase 609).
        why = orchestrator.never_there(frozen, params, m["instance_id"])
        if why:
            raise LaunchRejected(409, why)
        orchestrator.guard_remote_code(
            template_name=template.name, parameters=params,
            created_by=created_by, stage=stage)
        orchestrator.guard_mesh_task(
            template=frozen, parameters=params,
            target_instance_id=m["instance_id"],
            group={"cluster_id": cluster_id, "rank": m["rank"]},
            stage=stage, created_by=created_by)
        coerced.append(params)
    head = plan["members"][0]
    collisions = serving.port_collisions(
        frozen, coerced[0], templates, db, head["instance_id"])
    if collisions:
        raise LaunchRejected(409, "; ".join(collisions))

    group_id = f"grp_{uuid.uuid4().hex[:12]}"
    ids = db.new_task_ids(len(plan["members"]))
    roster = [{"rank": m["rank"], "role": m["role"], "task_id": tid,
               "capsule_id": cid, "instance_id": m["instance_id"]}
              for m, (tid, cid) in zip(plan["members"], ids)]
    members = []
    for m, params, (task_id, capsule_id) in zip(plan["members"], coerced,
                                                 ids):
        launch = db.get_launch(m["launch_id"]) or {}
        group = {
            "group_id": group_id, "cluster_id": cluster_id,
            "rank": m["rank"], "role": m["role"],
            "size": len(plan["members"]), "members": roster,
            "mesh_mode": plan["mode"],
            "image_ref": image,
            "image_digest": digest or GROUP_DIGEST_NOT_CAPTURED,
            "image_digest_source": digest_source,
        }
        snapshot = build_capsule_snapshot(
            template=frozen, parameters=params,
            filesystem=launch.get("filesystem") or "<filesystem>",
            auto_manage=False, gpu_type=launch.get("launched_type"),
            provider=launch.get("provider"), region=launch.get("region"),
            target_instance_id=m["instance_id"], dependency_graph=[],
            created_by=created_by, code_revision=None, input_artifacts=[],
            model_source=model_source, group=group)
        members.append({
            "task_id": task_id, "capsule_id": capsule_id,
            "template": template.name, "parameters": params,
            "target_instance_id": m["instance_id"],
            "created_by": created_by, "capsule_snapshot": snapshot,
            "group_id": group_id, "group_rank": m["rank"],
            "group_role": m["role"]})
    queue.enqueue_group(members)
    return {
        "group_id": group_id,
        "cluster_id": cluster_id,
        "template": template.name,
        "mesh_mode": plan["mode"],
        "image": {"ref": image,
                  "digest": digest or GROUP_DIGEST_NOT_CAPTURED,
                  "digest_source": digest_source},
        "members": roster,
        "tasks": [queue.get(m["task_id"]) for m in members],
    }
