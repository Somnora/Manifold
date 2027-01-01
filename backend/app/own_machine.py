"""A machine that is launched only for one job (`auto_manage`), for everybody
who queues such a job: POST /tasks and its replay, Autopilot and the agent
sessions (Phase 325). What would only cost money there is refused before it is
queued. The dispatcher launches the machine later, through request_launch.
"""

from __future__ import annotations

from .estimates import too_small
from .orchestrator import LaunchRejected
from .providers.base import cloud_name
from .run_capsules import as_artifacts, build_capsule_snapshot
from .templates import model_port

# What a caller names of the machine: a target of the launch options.
MACHINE_ARGS = ("instance_type", "region", "filesystem", "provider")
# What the person reads who is asked for such a job.
ON_THE_CARD = "launched only for this job, and terminated when the job ends"


def suits(orchestrator, template, parameters: dict, spec, provider: str) -> bool:
    """Whether another type of config.yaml's `fallback_instance_types` may stand in
    for the one that a job was queued with. Until Phase 605 any did: the job waited
    for ever on a machine that was rented for it alone."""
    return template is None or not (
        orchestrator.wrong_processor(template, instance_type=spec.name, provider=provider)
        or orchestrator.too_few_gpus(template, parameters, spec=spec)
        or too_small(template, spec))


async def check(orchestrator, template, parameters: dict, *, provider: str | None,
                gpu_type: str | None, region: str | None,
                filesystem: str | None, created_by: str | None,
                brings: list[str] | None = None, follows: bool = False) -> float:
    """What the machine costs per hour. Raises LaunchRejected for a job that
    would pay one in vain, or that could never get one. `provider` as it was
    asked for: None is the default cloud. `brings`: where the files go that come
    with the job. `follows`: it runs after others, which may write what it reads."""
    named, provider = provider, orchestrator.resolve_provider(provider or None, gpu_type)
    if template.is_server:
        # The machine is given back when its job ends, and neither the
        # idle timeout nor the lifetime limit touches it before (Phase 245).
        raise LaunchRejected(
            422, f"Nothing was queued: {template.name} is a server and "
                 f"never ends by itself, so a machine launched only for it "
                 f"would cost money until you cancel the job, without the "
                 f"idle timeout. Deploy the model from the Models page "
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
            422, f"A job cannot have a machine of its own on {provider}: what "
                 f"it wrote is saved to a filesystem before that machine is "
                 f"ended, and {provider} has none. Launch a {provider} "
                 f"instance yourself and run the job there, or choose a "
                 f"cloud with a filesystem.")
    if not (gpu_type and region and filesystem):
        raise LaunchRejected(422, "a machine only for this job (auto_manage) needs "
                                  "gpu_type (instance_type for an agent), region, "
                                  "and filesystem")
    why = orchestrator.wrong_processor(template, instance_type=gpu_type,
                                       provider=provider)
    if why:
        raise LaunchRejected(422, f"Nothing was queued: {why}.")
    types = {spec.name: spec for spec in
             await orchestrator.machine_types(provider, named=bool(named))}
    if gpu_type not in types:
        raise LaunchRejected(400, f"Unknown instance type '{gpu_type}' at {cloud_name(provider)}")
    why = orchestrator.too_few_gpus(template, parameters, spec=types[gpu_type])
    if why:
        raise LaunchRejected(422, f"Nothing was queued: {why}.")
    why = too_small(template, types[gpu_type])
    if why:
        raise LaunchRejected(
            422, f"Nothing was queued: {why}. Choose a larger machine. If "
                 f"you know that this one is enough, launch it yourself "
                 f"and run the job there without auto_manage.")
    # Budget, policy.yaml, the filesystem and its region, the SSH key.
    await orchestrator.check_later_launch(
        instance_type=gpu_type, region=region, filesystem=filesystem,
        provider=provider, created_by=created_by)
    if orchestrator.stored_files is not None and not follows:
        why = await orchestrator.stored_files.not_there(
            template, parameters, filesystem, brings or [])
        if why:
            raise LaunchRejected(422, f"Nothing was queued: {why}")
    return types[gpu_type].price_in(region) / 100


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
                             for_session: str | None = None,
                             files: list[dict] | None = None) -> str:
    """Queue it as POST /tasks does, for Autopilot and the agent sessions.
    `for_session`: the session whose spend limit this machine counts towards.
    `files`: what comes with the job, as its row says it. The type is the one
    that a person said yes to, so no other stands in."""
    provider = orchestrator.resolve_provider(
        args.get("provider") or None, args.get("instance_type"))
    where = {"gpu_type": args.get("instance_type"), "region": args.get("region"),
             "filesystem": args.get("filesystem")}
    await check(orchestrator, template, coerced, provider=args.get("provider"),
                created_by=created_by, brings=[file["path"] for file in files or []], **where)
    snapshot = build_capsule_snapshot(
        template=template, parameters=coerced, auto_manage=True, provider=provider,
        target_instance_id=None, dependency_graph=[], created_by=created_by,
        code_revision=None, input_artifacts=as_artifacts(files), files=files,
        copy_results=bool(args.get("copy_results")), **where)
    task_id = queue.enqueue(
        template=template.name, parameters=parameters, auto_manage=True,
        provider=provider, created_by=created_by, capsule_snapshot=snapshot,
        for_session=for_session, exact_type=True, files=files,
        copy_results=bool(args.get("copy_results")), **where)
    orchestrator.db.record_audit(
        created_by, "task_enqueue_auto",
        f"{task_id} ({template.name}) auto-manage {provider} "
        f"{where['gpu_type']}/{where['region']}/{where['filesystem']}")
    return task_id
