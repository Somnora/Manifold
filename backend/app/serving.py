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
from collections import OrderedDict
from dataclasses import asdict, dataclass

from .templates import (JobTemplate, TemplateError, effective_parameters,
                        parse_template, resolve_ports, served_port)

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

    @property
    def key(self) -> str:
        """Stable identity, unique per instance+port (the subagent
        registry's key, and the dispatcher's _served_key)."""
        return f"{self.instance_id}:{self.port}"

    def to_dict(self) -> dict:
        return asdict(self)


def template_for_task(task: dict, templates: dict[str, JobTemplate],
                      db) -> JobTemplate | None:
    """The template a task actually runs: its frozen run-capsule spec when
    it has one, else the live template (legacy rows predate capsules).

    A capsule whose spec no longer parses returns None, never the live
    template: silently running something other than what was submitted is
    the drift capsules exist to prevent.
    """
    task_id = task.get("id")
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


def task_model_id(task: dict) -> str:
    """How a served model is named: its model_id parameter, else the
    template name (the convention /v1/models and chat have always used)."""
    return (task.get("parameters") or {}).get("model_id") or task["template"]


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
        endpoint = task_endpoint(task, template_for_task(task, templates, db))
        if endpoint is None:
            continue
        model_id, port = endpoint
        if (iid, port) in seen:
            continue
        seen.add((iid, port))
        served.append(ServingEndpoint(
            instance_id=iid, port=port, model_id=model_id,
            task_id=task["id"], template=task["template"],
            registered=False, since=task.get("started_at")))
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


def find_endpoint(templates: dict[str, JobTemplate], db, instance_id: str, *,
                  model_id: str | None = None, port: int | None = None,
                  connections=None) -> ServingEndpoint | None:
    """One endpoint on an instance: the one matching port / model_id when
    given, else the first to come up."""
    for ep in list_serving_endpoints(templates, db, connections=connections,
                                     instance_id=instance_id):
        if port is not None and ep.port != port:
            continue
        if model_id is not None and ep.model_id != model_id:
            continue
        return ep
    return None


def occupied_ports(templates: dict[str, JobTemplate], db,
                   instance_id: str) -> dict[int, str]:
    """Loopback ports on an instance already taken by a running template
    server or a registered endpoint -> who holds it (for the refusal)."""
    taken: dict[int, str] = {}
    for task in db.running_tasks():
        if task.get("instance_id") != instance_id:
            continue
        template = template_for_task(task, templates, db)
        if template is None or not template.ports:
            continue
        try:
            ports = resolve_ports(template, effective_parameters(
                template, task.get("parameters") or {}))
        except ValueError:
            continue
        for host, _ in ports:
            taken.setdefault(host, f"task {task['id']} ({task['template']})")
    for row in db.list_registered_endpoints(instance_id):
        taken.setdefault(int(row["port"]),
                         f"registered endpoint {row['model_id']!r}")
    return taken


def port_collisions(template: JobTemplate, parameters: dict,
                    templates: dict[str, JobTemplate], db,
                    instance_id: str) -> list[str]:
    """Human sentences, one per port this task would publish that is
    already in use on `instance_id`. Empty = no collision (or nothing
    published). Parameters must already be coerced."""
    if not template.ports:
        return []
    taken = occupied_ports(templates, db, instance_id)
    problems = []
    for host, _ in resolve_ports(template, parameters):
        if host in taken:
            problems.append(
                f"port {host} on {instance_id} is already in use by "
                f"{taken[host]}; pick another `port`")
    return problems
