"""A machine that is launched only for one job (`auto_manage`), for everybody
who queues such a job: POST /tasks and its replay, Autopilot and the agent
sessions (Phase 325). What would only cost money there is refused before it is
queued. The dispatcher launches the machine later, through request_launch.
"""

from __future__ import annotations

from .estimates import too_small
from .orchestrator import LaunchRejected
from .providers.base import ProviderError, ProviderUnavailable
from .run_capsules import build_capsule_snapshot
from .templates import model_port

# What a caller names of the machine: a target of the launch options.
MACHINE_ARGS = ("instance_type", "region", "filesystem", "provider")
# What the person reads who is asked for such a job.
ON_THE_CARD = "launched only for this job, and terminated when the job ends"


async def check(orchestrator, template, parameters: dict, *, provider: str,
                gpu_type: str | None, region: str | None,
                filesystem: str | None) -> None:
    """Raise LaunchRejected for a job that would pay a machine in vain. The
    budget, concurrency and policy guards ask when it is launched."""
    if template.is_server:
        # The machine is given back when its job ends, and neither the
        # idle timeout nor the lifetime limit touches it before (Phase 245).
        raise LaunchRejected(
            422, f"Nothing was queued: {template.name} is a server and "
                 f"never ends by itself, so a machine launched only for it "
                 f"would cost money until you cancel the job, without the "
                 f"idle timeout. Deploy the model from the Model Hub "
                 f"(POST /models/deploy with auto_launch), or launch an "
                 f"instance and run {template.name} there without "
                 f"auto_manage.")
    if model_port(template, parameters) is not None:
        # It would pay for the boot, wait 5 minutes and fail (Phase 243).
        elsewhere = template.needs_model.unless
        raise LaunchRejected(
            422, f"Nothing was queued: {template.name} asks a model on its "
                 f"own machine, and one that is launched for a single job "
                 f"serves none. Serve a model first and run this job there, "
                 f"without auto_manage"
                 + (f", or give the address of another model in {elsewhere}."
                    if elsewhere else "."))
    cloud = orchestrator.providers.get_provider(provider)
    if not cloud.filesystem_supported:
        # Its outputs are synced to a filesystem before the machine is
        # terminated, and a scratch-only cloud refuses every launch that names
        # one. Accepted, the job could only fail when it launched.
        raise LaunchRejected(
            422, f"auto-manage cannot run on {provider}: an "
                 f"auto-managed job syncs its outputs to a persistent "
                 f"filesystem before it terminates the machine, and "
                 f"{provider} launches are scratch-only. Launch a "
                 f"{provider} instance yourself (POST /instances) and "
                 f"run the job on it, or auto-manage on a cloud with "
                 f"persistent storage.")
    if not (gpu_type and region and filesystem):
        raise LaunchRejected(422, "auto-manage needs gpu_type (instance_type for an agent), "
                                  "region, and filesystem")
    why = orchestrator.wrong_processor(template, instance_type=gpu_type)
    if why:
        raise LaunchRejected(422, f"Nothing was queued: {why}.")
    try:
        types = {spec.name: spec for spec in await cloud.list_instance_types()}
    except ProviderUnavailable as exc:
        raise LaunchRejected(503, str(exc), "provider") from exc
    except ProviderError as exc:
        raise LaunchRejected(502, str(exc), "provider") from exc
    if gpu_type not in types:
        raise LaunchRejected(400, f"Unknown {provider} instance type '{gpu_type}'")
    why = too_small(template, types[gpu_type])
    if why:
        raise LaunchRejected(
            422, f"Nothing was queued: {why}. Choose a larger machine. If "
                 f"you know that this one is enough, launch it yourself "
                 f"and run the job there without auto_manage.")
    if provider != "lambda":
        # Any other cloud's storage is validated by the guarded launch path
        # itself when the lifecycle fires (GCP volumes: zone + users).
        return
    fs = {fs.name: fs for fs in await cloud.client.list_filesystems()}.get(filesystem)
    if fs is None:
        raise LaunchRejected(400, f"Unknown filesystem '{filesystem}'")
    if fs.region != region:
        raise LaunchRejected(
            400, f"Region mismatch: filesystem '{filesystem}' is in "
                 f"{fs.region}, not {region}. Lambda filesystems are "
                 f"region-locked; pick {fs.region}.")


def misplaced(args: dict) -> str | None:
    """Why these arguments of an agent's run_job cannot count together."""
    if args.get("auto_manage") not in (None, True, False):
        return "auto_manage must be true or false"
    named = [name for name in MACHINE_ARGS if args.get(name)]
    if args.get("auto_manage"):
        return ("a job with auto_manage gets a machine of its own, so instance_id "
                "cannot count: leave one of them out" if args.get("instance_id") else None)
    if named:
        return (f"{', '.join(named)} only counts with auto_manage: true, which launches "
                f"a machine for this job")
    return None


async def queue_for_an_agent(orchestrator, queue, template, parameters: dict,
                             coerced: dict, args: dict, *, created_by: str | None,
                             for_session: str | None = None) -> str:
    """Queue it as POST /tasks does, for Autopilot and the agent sessions.
    `for_session`: the session whose spend limit this machine counts towards.
    The type is the one that a person said yes to, so no other stands in."""
    provider = orchestrator.resolve_provider(args.get("provider") or None)
    where = {"gpu_type": args.get("instance_type"), "region": args.get("region"),
             "filesystem": args.get("filesystem")}
    await check(orchestrator, template, coerced, provider=provider, **where)
    snapshot = build_capsule_snapshot(
        template=template, parameters=coerced, auto_manage=True, provider=provider,
        target_instance_id=None, dependency_graph=[], created_by=created_by,
        code_revision=None, input_artifacts=[], **where)
    task_id = queue.enqueue(
        template=template.name, parameters=parameters, auto_manage=True,
        provider=provider, created_by=created_by, capsule_snapshot=snapshot,
        for_session=for_session, exact_type=True, **where)
    orchestrator.db.record_audit(
        created_by, "task_enqueue_auto",
        f"{task_id} ({template.name}) auto-manage {provider} "
        f"{where['gpu_type']}/{where['region']}/{where['filesystem']}")
    return task_id
