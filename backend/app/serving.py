"""One answer to "which model servers are live, and where" (Phase 114).

Before this module the answer had four authors. main.py's proxy merged
running template servers with registered endpoints (Phase 99); the chat
panel, the brain picker, Autopilot and the subagent registry each asked
agent.find_serving_task (deleted in this phase), which knew nothing about
registered endpoints and read the port off the TEMPLATE (`ports[0].host`, a
hardcoded 8080) instead of off the task that chose it. A hand-started server was routable through
/v1 but invisible to chat; a vllm-serve started with port=9000 was published
on 8080 and probed there.

Everything now reads list_serving_endpoints(). An endpoint is either

    a RUNNING task whose template is a server with a published port: its
    port is resolved from THAT task's parameters against THAT task's frozen
    template (the run capsule's spec when it has one), or

    a REGISTERED endpoint (registered_endpoints table): a hand-started
    server adopted by instance id + loopback port.

Ports are loopback ports ON THE INSTANCE. Nothing here dials them; callers
hand them to a ModelClient that rides the managed SSH connection.

Pure reads over the database and the template registry. No I/O beyond
SQLite, no business decisions: which endpoint a caller prefers (first one,
by model, by port) is the caller's call.
"""

from __future__ import annotations

import logging
import shlex
from collections import OrderedDict
from dataclasses import asdict, dataclass

from .hf_lookup import split_model_ref
from .templates import (JobTemplate, ParameterError, TemplateError,
                        effective_parameters, model_port, parse_template,
                        resolve_ports, served_port)

logger = logging.getLogger("manifold.serving")

# Parsed frozen templates, keyed by capsule id. A capsule is immutable
# (insert-once, no update API), so its parsed template can never go stale -
# this only saves re-parsing the same YAML on every dispatcher tick.
_FROZEN_CACHE: "OrderedDict[str, JobTemplate]" = OrderedDict()
_FROZEN_CACHE_MAX = 512


def registered_task_id(instance_id: str, port: int) -> str:
    """The synthetic task id a registered endpoint rides, so the readiness
    cache keys it like any served model (unchanged from Phase 99)."""
    return f"ep:{instance_id}:{port}"


@dataclass(frozen=True)
class ServingEndpoint:
    instance_id: str
    port: int
    model_id: str
    task_id: str              # real task id, or ep:<instance>:<port>
    template: str | None      # None for a registered endpoint
    registered: bool
    since: str | None         # task started_at / registration created_at
    # What the server was told to LOAD (a template task's model_id / model
    # parameter). Differs from model_id - the name it ANSWERS TO - when the
    # task set served_model_name or an alias. None for a registered
    # endpoint: Manifold did not start it and does not know.
    source_model: str | None = None
    # The bundled job that its template is, or is a copy of: which engine it runs.
    original: str | None = None

    @property
    def key(self) -> str:
        """Stable identity, unique per instance+port (the subagent
        registry's key, and the dispatcher's _served_key)."""
        return f"{self.instance_id}:{self.port}"

    def to_dict(self) -> dict:
        said = asdict(self)
        del said["original"]
        return said


def template_for_task(task: dict, templates: dict[str, JobTemplate],
                      db) -> JobTemplate | None:
    """The template a task actually runs: its frozen run-capsule spec when
    it has one, else the live template (legacy rows predate capsules).

    A capsule whose spec no longer parses returns None, never the live
    template: silently running something other than what was submitted is
    the drift capsules exist to prevent.
    """
    task_id = task.get("id")
    # A task row names its capsule, and a capsule's spec never changes, so
    # a spec already parsed is answered from the cache with no database
    # read at all. The dispatcher asks this for every running and queued
    # task on every tick; loading the capsule first (as this did) parsed
    # and hashed the whole record each time, and for a settled run that
    # record holds its entire log.
    known_id = task.get("capsule_id")
    if isinstance(known_id, str) and known_id in _FROZEN_CACHE:
        _FROZEN_CACHE.move_to_end(known_id)
        return _FROZEN_CACHE[known_id]
    capsule = None
    if task_id and db is not None:
        try:
            capsule = db.get_run_capsule_for_task(task_id)
        except Exception:   # noqa: BLE001 - a lookup must not crash a sweep
            logger.debug("capsule lookup failed for %s", task_id,
                         exc_info=True)
            capsule = None
    # Persisted capsules are dicts. Anything else (a MagicMock db in a unit
    # test, an adapter without capsules) is not evidence of one.
    if isinstance(capsule, dict):
        capsule_id = capsule.get("id")
        cached = _FROZEN_CACHE.get(capsule_id) if capsule_id else None
        if cached is not None:
            _FROZEN_CACHE.move_to_end(capsule_id)
            return cached
        try:
            parsed = parse_template(
                capsule["snapshot"]["template"]["spec_yaml"],
                source=f"run capsule {capsule_id}")
        except (TemplateError, KeyError, TypeError, ValueError):
            logger.exception("invalid frozen template in capsule %s",
                             capsule_id)
            return None
        except Exception:   # noqa: BLE001 - yaml errors and the like
            logger.exception("invalid frozen template in capsule %s",
                             capsule_id)
            return None
        if capsule_id:
            _FROZEN_CACHE[capsule_id] = parsed
            while len(_FROZEN_CACHE) > _FROZEN_CACHE_MAX:
                _FROZEN_CACHE.popitem(last=False)
        return parsed
    return templates.get(task.get("template", ""))


SERVED_NAME_FLAG = "--served-model-name"


def _served_name_in_extra_args(extra_args) -> str | None:
    """The name a `--served-model-name` inside a task's extra_args gives
    the server, or None when the flag is not there.

    Tokenized with shlex, as the dispatcher's validator and the template
    bootstraps do. The server takes the LAST occurrence of the flag and
    answers to every name after it; the first of those is the one it
    reports, so that is the one returned.
    """
    if not isinstance(extra_args, str) or SERVED_NAME_FLAG not in extra_args:
        return None
    try:
        tokens = shlex.split(extra_args)
    except ValueError:
        return None      # unbalanced quote: refused at enqueue, never run
    name = None
    for i, token in enumerate(tokens):
        if token == SERVED_NAME_FLAG:
            following = tokens[i + 1] if i + 1 < len(tokens) else ""
            if following and not following.startswith("-"):
                name = following
        elif token.startswith(SERVED_NAME_FLAG + "="):
            name = token.split("=", 1)[1] or name
    return name


def task_source_model(task: dict) -> str | None:
    """What a server task was told to LOAD: its `model_id` parameter
    (vllm-serve, sglang-serve) or its `model` parameter (llamacpp-serve).
    None when the task names neither."""
    params = task.get("parameters") or {}
    for key in ("model_id", "model"):
        value = params.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def task_model_id(task: dict) -> str:
    """The name a served model ANSWERS TO, which is the only name a request
    may carry upstream.

    It used to be the model_id parameter, always. That is the name the
    server LOADS, and the two differ as soon as a task sets
    `served_model_name` (or `--served-model-name` in extra_args): vLLM then
    answers only to the served name and returns 404 for the HuggingFace id,
    so every route that forced "the registry's model_id" into a request -
    chat, the OpenAI proxy, Autopilot, subagents - failed against a server
    that was up. llama.cpp has no model_id parameter at all, so its
    endpoints were all named "llamacpp-serve" and could not be found by the
    model they serve.

    In the order the servers themselves resolve it:
      1. `--served-model-name` in extra_args (given last on the command
         line, so it wins over the parameter);
      2. the `served_model_name` parameter (vllm-serve, sglang-serve);
      3. the `alias` parameter (llamacpp-serve's --alias);
      4. what it loads (task_source_model): with no name set, vLLM and
         SGLang answer to the model id or path, and llama.cpp accepts any
         name, so the model reference is the one a caller will ask for;
      5. the template name, for a server template that names no model.

    The next phase reads the served ids from the server's own /v1/models;
    until then this is derived from what the task asked the server to do.
    """
    params = task.get("parameters") or {}
    for name in (_served_name_in_extra_args(params.get("extra_args")),
                 params.get("served_model_name"),
                 params.get("alias")):
        if isinstance(name, str) and name.strip():
            return name.strip()
    return task_source_model(task) or task["template"]


def task_endpoint(task: dict, template: JobTemplate | None
                  ) -> tuple[str, int] | None:
    """(model_id, loopback port) a server task exposes, or None.

    None for a batch template, a server that publishes nothing (ray-cluster
    has no API to probe), or parameters whose port cannot be resolved -
    never a guessed port.
    """
    if template is None or not getattr(template, "is_server", False):
        return None
    port = served_port(template, task.get("parameters") or {})
    if port is None:
        return None
    return task_model_id(task), port


def _connected(connections, instance_id: str) -> bool:
    if connections is None:
        return True
    conn = connections.get(instance_id)
    return conn is not None and conn.ssh_connection() is not None


def list_serving_endpoints(templates: dict[str, JobTemplate], db, *,
                           connections=None,
                           instance_id: str | None = None,
                           running_tasks: list[dict] | None = None,
                           ) -> list[ServingEndpoint]:
    """Every live model endpoint: running template servers, then registered
    endpoints. Ordered by when each came up, so "the first one" is stable.

    connections: when given, only instances with a live SSH session are
    included (a dead connection cannot reach anything). When None, the
    caller wants the bookkeeping view regardless of reachability.
    running_tasks: pass the list the caller already fetched to avoid a
    second query in the same sweep.
    """
    tasks = running_tasks if running_tasks is not None else db.running_tasks()
    served: list[ServingEndpoint] = []
    seen: set[tuple[str, int]] = set()
    for task in sorted(tasks, key=lambda t: (t.get("started_at") or "",
                                             t.get("id") or "")):
        iid = task.get("instance_id")
        if task.get("status", "running") != "running" or not iid:
            continue
        if instance_id is not None and iid != instance_id:
            continue
        if not _connected(connections, iid):
            continue
        template = template_for_task(task, templates, db)
        endpoint = task_endpoint(task, template)
        if endpoint is None:
            continue
        model_id, port = endpoint
        if (iid, port) in seen:
            continue
        seen.add((iid, port))
        served.append(ServingEndpoint(
            instance_id=iid, port=port, model_id=model_id,
            task_id=task["id"], template=task["template"],
            registered=False, since=task.get("started_at"),
            source_model=task_source_model(task),
            original=template.original if template else task["template"]))
    for row in db.list_registered_endpoints(instance_id):
        iid, port = row["instance_id"], int(row["port"])
        if not _connected(connections, iid):
            continue
        if (iid, port) in seen:
            # A template server already owns this port; the registration
            # route refuses that collision, this keeps an old row from
            # producing a second route to the same socket.
            continue
        seen.add((iid, port))
        served.append(ServingEndpoint(
            instance_id=iid, port=port, model_id=row["model_id"],
            task_id=registered_task_id(iid, port), template=None,
            registered=True, since=row.get("created_at")))
    return served


@dataclass(frozen=True)
class AskableModel:
    """A model that a job on the same machine can ask (Phase 621)."""
    model_id: str
    port: int
    task_id: str
    instance_id: str | None     # None: queued, and nobody has said for which machine
    running: bool               # False: its server is still in the queue

    def on(self, db) -> str:
        where = f" on {db.machine_name(self.instance_id)}" if self.instance_id else ""
        return f"port {self.port} ({self.model_id}{where})"


def askable_models(templates: dict[str, JobTemplate], db,
                   instance_id: str | None = None) -> list[AskableModel]:
    """The models that run, then the servers in the queue: a job that asks one of those
    waits for it. With `instance_id` only what is or will be on that machine."""
    found = [AskableModel(ep.model_id, ep.port, ep.task_id, ep.instance_id, True)
             for ep in list_serving_endpoints(templates, db, instance_id=instance_id)]
    for task in db.queued_tasks():
        endpoint = task_endpoint(task, template_for_task(task, templates, db))
        where = _bound_instance(task, db)
        if endpoint and (instance_id is None or where in (None, instance_id)):
            found.append(AskableModel(*endpoint, task["id"], where, False))
    return found


def with_port_to_ask(template: JobTemplate, parameters: dict,
                     templates: dict[str, JobTemplate], db,
                     instance_id: str | None = None) -> dict:
    """`parameters` of a job that asks a model on its own machine, with that model's
    port when nobody gave one (Phase 621). The template's default is 8080, and a second
    model has another: the job asked 8080, waited five minutes for nobody and failed.

    A port that was given is never changed. Nothing is changed either when a model is
    at the default port, or when Manifold knows of none: somebody can have started one
    by hand. ParameterError: there are several, and none at the default port."""
    need = template.needs_model
    if need is None or parameters.get(need.port) not in (None, ""):
        return parameters
    default = model_port(template, parameters)
    models = askable_models(templates, db, instance_id) if default is not None else []
    ports = {model.port for model in models}
    if not ports or default in ports:
        return parameters
    if len(ports) > 1:
        raise ParameterError(
            f"Nothing was queued: {template.name} asks a model on its own machine, and "
            f"several run. Say which one with {need.port}: "
            f"{', '.join(model.on(db) for model in models)}.")
    return {**parameters, need.port: ports.pop()}


def find_endpoint(templates: dict[str, JobTemplate], db, instance_id: str, *,
                  model_id: str | None = None, port: int | None = None,
                  connections=None) -> ServingEndpoint | None:
    """One endpoint on an instance: the one matching port / model_id when
    given, else the first to come up.

    model_id matches the name an endpoint answers to first, and failing
    that the model it was loaded from. Someone who deployed
    "Qwen/Qwen3-8B" under the served name "qwen" and asks about either is
    asking about the same server, and "serving: false" would be untrue.

    Last, the repo a llama.cpp server was loaded from, without its quant.
    A deploy of "owner/repo-GGUF" lets the compiler pick the quant, so the
    server loads "owner/repo-GGUF:Q4_K_M"; the caller still asks about the
    id it deployed. This only ever widens a question that named NO quant:
    asking for "owner/repo-GGUF:Q8_0" does not find the Q4_K_M server
    (different weights), and the endpoint that comes back carries the full
    reference, so the caller sees which quant is really loaded.
    """
    candidates = [
        ep for ep in list_serving_endpoints(
            templates, db, connections=connections, instance_id=instance_id)
        if port is None or ep.port == port]
    if model_id is None:
        return candidates[0] if candidates else None
    for ep in candidates:
        if ep.model_id == model_id:
            return ep
    for ep in candidates:
        if ep.source_model == model_id:
            return ep
    for ep in candidates:
        if ep.source_model and \
                split_model_ref(ep.source_model)[0] == model_id:
            return ep
    return None


def _task_ports(task: dict, templates: dict[str, JobTemplate],
                db) -> list[int]:
    """The loopback ports a task publishes (or will publish), resolved from
    its own parameters. Empty when it publishes nothing or its parameters
    do not resolve - never a guessed port."""
    template = template_for_task(task, templates, db)
    if template is None or not template.ports:
        return []
    try:
        return [host for host, _ in resolve_ports(
            template, effective_parameters(
                template, task.get("parameters") or {}))]
    except ValueError:
        return []


def _bound_instance(task: dict, db) -> str | None:
    """The one instance a QUEUED manual task can run on, or None when it
    may land anywhere (or is auto-managed and gets a box of its own).

    A task with target_instance_id runs there and nowhere else; a
    launch-bound task (a deploy with auto_launch) runs on its launch's
    instance, once the cloud has given the launch one.
    """
    if task.get("auto_manage"):
        return None
    if task.get("target_instance_id"):
        return task["target_instance_id"]
    launch_id = task.get("target_launch_id")
    if launch_id:
        launch = db.get_launch(launch_id)
        return (launch or {}).get("lambda_instance_id") or None
    return None


def occupied_ports(templates: dict[str, JobTemplate], db,
                   instance_id: str, *,
                   include_queued: bool = True) -> dict[int, str]:
    """Loopback ports on an instance that are spoken for -> who by, worded
    to finish the sentence "port N is already ...".

    Three holders: a running template server, a registered endpoint, and
    (include_queued) a QUEUED task that is bound to this instance and will
    bind the port the moment it starts. The third is what makes "pick a
    free port" safe to ask twice in a row: with only running tasks counted,
    two deploys to one box a moment apart were both handed 8080, both
    accepted, and the second then sat queued behind a server that never
    exits, with no error anywhere.

    include_queued=False is for the dispatcher's own last check before
    `docker run`. The task being dispatched is still 'queued' at that
    point, and which of two queued tasks runs first was already decided by
    the pick.
    """
    taken: dict[int, str] = {}
    for task in db.running_tasks():
        if task.get("instance_id") != instance_id:
            continue
        for host in _task_ports(task, templates, db):
            taken.setdefault(
                host, f"in use by job {task['id']} ({task['template']})")
    for row in db.list_registered_endpoints(instance_id):
        taken.setdefault(
            int(row["port"]),
            f"in use by registered endpoint {row['model_id']!r}")
    if include_queued:
        for task in db.queued_tasks():
            if _bound_instance(task, db) != instance_id:
                continue
            for host in _task_ports(task, templates, db):
                taken.setdefault(
                    host, f"reserved by queued job {task['id']} "
                          f"({task['template']}), which binds it when it "
                          f"starts")
    return taken


def port_collisions(template: JobTemplate, parameters: dict,
                    templates: dict[str, JobTemplate], db,
                    instance_id: str, *,
                    include_queued: bool = True) -> list[str]:
    """Human sentences, one per port this task would publish that is
    already spoken for on `instance_id` (see occupied_ports). Empty = no
    collision (or nothing published). Parameters must already be coerced."""
    if not template.ports:
        return []
    taken = occupied_ports(templates, db, instance_id,
                           include_queued=include_queued)
    problems = []
    for host, _ in resolve_ports(template, parameters):
        if host in taken:
            problems.append(
                f"port {host} on {db.machine_name(instance_id)} is already "
                f"{taken[host]}. Stop that first. Another `port` only helps when both "
                f"fit on the GPUs there, and a vLLM server without a share of its own "
                f"takes all of their memory")
    return problems
