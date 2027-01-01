"""Job template registry.

A job template is a YAML file in templates/ describing a Docker-based job:
image, command with {{parameter}} placeholders, a parameter schema, volume
mounts, env vars, and GPU requirements.

The volume rule is enforced HERE, at load time: every host mount must live
under one of the two sanctioned roots —

    /workspace/ephemeral        scratch, dies with the instance
    {persistent}                the persistent filesystem; the token is
                                replaced with /lambda/nfs/<name> at dispatch

A template mounting anything else (e.g. /etc, /home) is rejected and never
becomes launchable. Ports, when declared, are always bound to 127.0.0.1 by
the dispatcher — nothing a template says can open a public listener.

Phase 114 adds four template fields, each validated here so a template that
misuses one never loads:

    role                server | batch. Default: server when ports are
                        declared, else batch. The dispatcher's idle, ceiling
                        and concurrency rules key on THIS, not on `ports`
                        (ray-cluster blocks forever and publishes nothing).
    ports[].host        an integer OR "{{param}}" naming a declared integer
                        parameter, resolved per task and range-checked.
    volumes[].fallback_ephemeral / optional_persistent
                        how a {persistent} mount behaves on an instance
                        launched WITHOUT a filesystem (see VolumeMount).
    secret_env          names of backend secrets injected via a 0600
                        env-file at dispatch. Allowlist: HF_TOKEN, and
                        RAY_AUTH_TOKEN (a fresh token the backend makes for
                        each run, Phase 118). SAVING a template that
                        declares it takes the admin role (parse_template's
                        author_role); an operator or an Autopilot brain is
                        refused.

Phase 118 adds two more, for templates that run across the nodes of a
multi-node cluster:

    network: mesh       the container runs with host networking on a
                        cluster node, behind that node's host firewall, so
                        the distributed runtime reaches the other nodes
                        over the private mesh. Its ports are NOT published
                        with -p: the process binds them on 127.0.0.1
                        itself, and they are still the task's served ports.
                        Only when the task is a member of a cluster group
                        on a mesh-ready cluster; anywhere else the same
                        template runs bridged on one machine, as before.
                        Saving one takes the admin role (like secret_env).
    cluster             which parameters carry the facts Manifold fills in
                        per node (rank, node count, mesh addresses, mesh
                        interface, role). Required with network: mesh. Only
                        rank 0 serves the template's ports; the other ranks
                        are portless.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import engine_options
from .hub_links import not_a_name
from .model_compiler import GPU_ARCH_CAPABILITY
from .strict_yaml import as_written, read_yaml, shown, yes_or_no

logger = logging.getLogger("manifold.templates")

EPHEMERAL_ROOT = "/workspace/ephemeral"
PERSISTENT_TOKEN = "{persistent}"

PARAMETER_TYPES = ("string", "integer", "number", "boolean")

PLACEHOLDER_RE = re.compile(r"\{\{(\w+)\}\}")
# A port field that is exactly one placeholder (no prefix/suffix text).
PORT_PLACEHOLDER_RE = re.compile(r"^\{\{(\w+)\}\}$")

TEMPLATE_ROLES = ("server", "batch")

# Loopback ports a task may publish. Below 1024 needs root on the host side
# and collides with system services; above 65535 does not exist.
PORT_MIN = 1024
PORT_MAX = 65535

# Backend secrets a template may ask for by NAME (Phase 114). Never a
# general passthrough of .env: each name here is a deliberate decision that
# the value may leave this machine for a GPU instance, and HF_TOKEN is the
# only one from .env that has a reason to (gated model downloads).
# RAY_AUTH_TOKEN (Phase 118) is not read from .env at all: the dispatcher
# makes a fresh random token for each run (one shared by every member of a
# cluster group), and it exists nowhere but in memory and the members'
# env-files. Ray 2.61 refuses to start a head without one.
SECRET_ENV_ALLOWLIST = ("HF_TOKEN", "RAY_AUTH_TOKEN")

# What `network` may say. "" is docker's bridge, "host" the instance's own
# network namespace for loopback consumers, "mesh" (Phase 118) host
# networking on a cluster node for a distributed runtime.
NETWORK_MODES = ("", "host", "mesh")

# The facts the backend fills in per node when a network: mesh template
# runs as a cluster group, and the type the named parameter must have.
CLUSTER_FACTS = {
    "rank": "integer",           # this node's rank; 0 is the head
    "node_count": "integer",     # how many nodes the group spans
    "mesh_ip": "string",         # this node's mesh address
    "head_mesh_ip": "string",    # rank 0's mesh address
    "mesh_interface": "string",  # wg-manifold or tailscale0
    "role": "string",            # "head" for rank 0, else "worker"
}
# A cluster-block key that names a parameter the CALLER sets, not a fact:
# allow_rdma names a boolean that, when true, lets NCCL use an InfiniBand or
# RoCE fabric (the dispatcher then leaves NCCL_IB_DISABLE unset). Off by
# default: bulk traffic on a fabric does not cross the encrypted mesh.
CLUSTER_OPTIONS = {"allow_rdma": "boolean"}
# The value each fact has on ONE machine: what a run outside a cluster
# group must carry (orchestrator.guard_mesh_task holds it to these).
SINGLE_NODE_VALUES = {"rank": 0, "node_count": 1, "role": "head"}

# Who may SAVE a template that declares secret_env. The allowlist above
# limits WHICH secret can leave; this limits whose command receives it. A
# template's command is whatever its author wrote (`sh -c 'echo $HF_TOKEN'`
# prints the token into a job log every viewer can read), so writing one
# that is handed a secret is handling the secret, and secrets are the admin
# role's. In open mode (no API token configured) the one user is admin.
SECRET_ENV_AUTHOR_ROLE = "admin"
# What the Autopilot save path passes as author_role. Not a role on
# purpose: a brain acts on text it reads (a job log, a README), so it is
# never treated as an admin, whoever started the run.
AUTOPILOT_AUTHOR = "autopilot"

# Cache mounts are the only ones allowed to fall back to scratch: losing a
# cache costs a re-download, losing anything else loses work.
CACHE_PREFIX = PERSISTENT_TOKEN + "/cache/"


def floating_tag_warning(image: str) -> str | None:
    """Return a drift warning if `image` rides an unpinned tag, else None.

    A floating tag (:latest, :main-latest, or no tag at all) is not an error,
    but it drifts under the template: sdxl-generate broke exactly this way
    when its `:latest` base silently dropped the `python` symlink, so a job
    that had worked for weeks began failing after the image pull. We surface
    the risk (in the Jobs page and to any agent reading list_templates)
    without forcing a pin — pinning trades drift for staleness (a frozen base
    misses CUDA/security updates and can fall out of step with the packages a
    template pip-installs at start), so it stays the author's call.

    A tag counts as PINNED when it is a @sha256 digest or contains a digit (a
    version, e.g. 2.4.0-cuda12.4 or 5.5.0-tf2). A digit-less tag (latest,
    main, nightly, stable) or no tag at all floats.
    """
    last = image.rsplit("/", 1)[-1]        # final path component; drops any
    if "@" in last:                        # registry:port on the host part
        return None                        # repo@sha256:... — fully pinned
    tag = last.rsplit(":", 1)[-1] if ":" in last else ""
    if tag == "":
        return ("its image has no version, so the same job can run something else "
                "next month")
    if not any(ch.isdigit() for ch in tag):
        return (f"its image is ':{tag}' and not one version, so the same job can run "
                f"something else next month")
    return None


class TemplateError(Exception):
    """A template file that must not be served or dispatched."""


class ParameterError(Exception):
    """User-supplied task parameters don't satisfy the template schema."""


@dataclass
class TemplateParameter:
    name: str
    type: str
    description: str
    default: object | None = None
    # Phase 96: a passthrough parameter's permitted flags. Empty = an
    # ordinary parameter. Non-empty = the value is a flag string and the
    # backend refuses any flag not named here, with the list in the error.
    # THE ALLOWLIST MATTERS MORE THAN THE PASSTHROUGH (see DECISIONS.md):
    # --max-num-seqs is a tuning knob; --trust-remote-code is supply-chain
    # surface, and a template that passes arguments through verbatim has
    # traded an OOM problem for a worse one.
    # Declaring one on ANY parameter also binds the template's other string
    # parameters: they are values, and no part of a value may start with
    # "-" (parameter_value_problems). Otherwise the allowlist is a locked
    # door beside an open one - a flag simply rides in through model_id.
    arg_allowlist: tuple[str, ...] = ()
    # Phase 311: which values it takes. The scripts asked themselves, and by
    # then a machine was running for a job that ended with one sentence.
    choices: tuple = ()
    min: float | None = None
    max: float | None = None
    # Phase 323: beside its choices it takes any HuggingFace repo.
    or_repo: bool = False

    @property
    def required(self) -> bool:
        return self.default is None

    def limits(self) -> dict:
        """choices, or_repo, min and max as far as there are any, for whoever
        shows this parameter or writes it down."""
        said = {"choices": list(self.choices), "min": self.min, "max": self.max,
                "or_repo": self.or_repo or None}
        return {key: value for key, value in said.items() if value not in (None, [])}

    def refuses(self, value) -> str | None:
        """What to say about a value that it does not take, else None."""
        if self.choices and value not in self.choices:
            if self.or_repo and "/" in str(value):
                return not_a_name(value)
            names = ", ".join(str(choice) or '""' for choice in self.choices)
            repo = " or a HuggingFace repo (owner/name)" if self.or_repo else ""
            return f"takes one of {names}{repo}, not {shown(value)}"
        if ((self.min is None or value >= self.min)
                and (self.max is None or value <= self.max)):
            return None
        if self.max is None:
            return f"takes {self.min} or more, not {shown(value)}"
        if self.min is None:
            return f"takes {self.max} or less, not {shown(value)}"
        return f"takes {self.min} to {self.max}, not {shown(value)}"


@dataclass
class VolumeMount:
    host: str
    container: str
    read_only: bool = False
    # Phase 114, both opt-in and both meaningful ONLY when the instance was
    # launched without a persistent filesystem. With a filesystem attached
    # neither changes anything: the mount goes to /lambda/nfs/<fs> and the
    # mountpoint guard still has to pass.
    #   fallback_ephemeral  a {persistent}/cache/... mount is remapped to
    #                       /workspace/ephemeral/cache/... (weights download
    #                       again next time; nothing of value is lost)
    #   optional_persistent a READ-ONLY {persistent} mount is omitted (there
    #                       is nothing on scratch for it to show)
    fallback_ephemeral: bool = False
    optional_persistent: bool = False


@dataclass
class PortMapping:
    # Always bound to 127.0.0.1 by the dispatcher. An int, or the name of a
    # declared integer parameter written "{{port}}", resolved per task by
    # resolve_ports() (Phase 114: the `port` parameter used to change the
    # server's listen port while the publish stayed 8080:8080).
    host: int | str
    container: int | str


@dataclass
class ClusterSpec:
    """A network: mesh template's `cluster` block (Phase 118): which of its
    parameters carry the facts the backend fills in per node. `facts` maps
    a CLUSTER_FACTS key to a declared parameter name; `rank` is always
    there. `allow_rdma` names a boolean parameter, or is ""."""
    facts: dict[str, str]
    allow_rdma: str = ""

    def parameter(self, fact: str) -> str | None:
        return self.facts.get(fact)

    @property
    def rank_parameter(self) -> str:
        return self.facts["rank"]

    def to_dict(self) -> dict:
        out = {fact: self.facts[fact] for fact in CLUSTER_FACTS
               if fact in self.facts}
        if self.allow_rdma:
            out["allow_rdma"] = self.allow_rdma
        return out


@dataclass(frozen=True)
class NeedsModel:
    """The model server a batch job asks its questions (Phase 240): `port` is
    the parameter with its port on the job's own machine. A value in the
    parameter `unless` names a server somewhere else instead."""
    port: str
    unless: str = ""

    def to_dict(self) -> dict:
        return {"port": self.port,
                **({"unless": self.unless} if self.unless else {})}


@dataclass
class JobTemplate:
    name: str
    description: str
    image: str
    command: str
    parameters: list[TemplateParameter] = field(default_factory=list)
    volumes: list[VolumeMount] = field(default_factory=list)
    ports: list[PortMapping] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    # min_vram_gib, recommended_types, and not_for: the GPU generations that the
    # image has no code for, by the names of GPU_ARCH_CAPABILITY (Phase 604).
    gpu: dict = field(default_factory=dict)
    # "" (default) = docker bridge. "host" = share the instance's network
    # namespace — needed by jobs that CALL a server another job publishes on
    # the host's loopback (e.g. llm-synthesize -> vllm-serve on 127.0.0.1).
    # Safe under the hard rule: host networking lets a container dial
    # loopback, it does not create any new listener. "mesh" (Phase 118) =
    # host networking on a mesh-ready cluster node when the task is a
    # cluster group member (the node's host firewall confines it), and the
    # bridge everywhere else; see the module docstring.
    network: str = ""
    # "" (default) = the image's own user. "root" = force uid 0, undoing an
    # image's USER directive so NFS bind mounts stay writable (see the
    # parse-time comment; LeRobot's uid-1001 user cannot write them).
    user: str = ""
    # "" (default) = the image's own entrypoint. A single binary name
    # (e.g. "python3") overrides it, because an image with an opinionated
    # ENTRYPOINT consumes the template's command as ARGUMENTS: the
    # current vllm-openai image turned our `python3 -c <script>` into
    # `vllm serve ... -c <script>`, feeding the bootstrap into
    # --compilation-config (found at the 2026-08-14 real gate). One token
    # only - flags belong in `command`.
    entrypoint: str = ""
    # True: the image is not made for ARM processors, so the job is kept away
    # from a GH200 (Phase 226). It would end there with "exec format error".
    x86_only: bool = False
    # The bundled job that this one is a copy of (Phase 658). See `original`.
    based_on: str = ""
    # Set: the job stays in the queue while that model is still loading.
    needs_model: NeedsModel | None = None
    # What has to be on the filesystem, written like a mount:
    # "{persistent}/configs/{{config_path}}". See needs_files.py.
    needs_files: tuple[str, ...] = ()
    # Non-fatal advisories surfaced to the Jobs page and list_templates (e.g.
    # a floating image tag that may drift). Computed at parse time.
    warnings: list[str] = field(default_factory=list)
    # "server" (runs until stopped: idle/ceiling judge it as a server, it
    # never pins its instance like a batch job) or "batch" (runs to
    # completion). Always set after parse_template; see infer at load.
    role: str = "batch"
    # Backend secrets injected at dispatch via a 0600 env-file, by name
    # only (SECRET_ENV_ALLOWLIST). The VALUE never enters the template,
    # the task row, a capsule, a log, or the docker argv.
    secret_env: tuple[str, ...] = ()
    # Phase 118: the cluster block of a network: mesh template, else None.
    cluster: ClusterSpec | None = None

    @property
    def is_server(self) -> bool:
        return self.role == "server"

    @property
    def is_mesh(self) -> bool:
        return self.network == "mesh"

    def names_file(self, parameter: str) -> dict:
        """{"names_file": ...} for a parameter that names something on the
        filesystem, for whoever can bring it along; else nothing."""
        place = _named_by(self, parameter)
        return {"names_file": place} if place else {}

    @property
    def original(self) -> str:
        """The bundled job that Manifold treats this one as: its own name, or the one
        that it was copied from. Ask for this wherever a rule goes by a job's name."""
        return self.based_on or self.name

    def to_api(self) -> dict:
        return {
            "name": self.name,
            **({"based_on": self.based_on} if self.based_on else {}),
            "description": self.description,
            "image": self.image,
            "command": self.command,
            "warnings": self.warnings,
            "parameters": [
                {
                    "name": p.name,
                    "type": p.type,
                    "description": p.description,
                    "default": p.default,
                    "required": p.required,
                    # Surfaced so agents and the UI can SEE which flags are
                    # permitted instead of discovering the wall by hitting it.
                    **({"arg_allowlist": list(p.arg_allowlist)}
                       if p.arg_allowlist else {}),
                    **p.limits(),
                    **self.names_file(p.name),
                    **({"names_model": True} if names_model(self, p) else {}),
                }
                for p in self.parameters
            ],
            "volumes": [
                {"host": v.host, "container": v.container, "read_only": v.read_only,
                 **({"fallback_ephemeral": True} if v.fallback_ephemeral else {}),
                 **({"optional_persistent": True} if v.optional_persistent else {})}
                for v in self.volumes
            ],
            "ports": [{"host": p.host, "container": p.container}
                      for p in self.ports],
            "env": self.env,
            "gpu": self.gpu,
            "role": self.role,
            "secret_env": list(self.secret_env),
            # Whether this template can run on an instance launched without
            # a persistent filesystem (every {persistent} mount has a
            # declared scratch behavior).
            "runs_without_filesystem": runs_without_filesystem(self),
            # Phase 118, only when set: a reader can tell a template that
            # runs across a cluster's nodes, and which parameters the
            # backend fills in for each node.
            **({"network": self.network} if self.network else {}),
            **({"cluster": self.cluster.to_dict()} if self.cluster else {}),
            # Phase 621: the form asks which model, and not for a port.
            **({"needs_model": self.needs_model.to_dict()} if self.needs_model else {}),
        }


def mount_escape(host: str, root: str) -> str | None:
    """Why `host` is NOT a path inside `root`, or None when it is.

    The mount jail is a rule about paths, so it is checked as one: a string
    prefix test passes "{persistent}/../../etc" and "/workspace/ephemeral2",
    and docker resolves the first to /etc on the instance. Used twice, on
    the template's own text at load and again on the final path at dispatch
    (after parameters are substituted in), because a parameter can carry
    the ".." the template itself does not.
    """
    if ".." in host.split("/"):
        return "contains a '..' component"
    if host != root and not host.startswith(root + "/"):
        return f"is not under {root}"
    return None


def _validate_mount(host: str, template_name: str) -> None:
    root = (PERSISTENT_TOKEN if host.startswith(PERSISTENT_TOKEN)
            else EPHEMERAL_ROOT)
    if mount_escape(host, root) is not None:
        raise TemplateError(
            f"template '{template_name}': illegal mount '{host}'. Host paths "
            f"must live under {EPHEMERAL_ROOT} (scratch) or {PERSISTENT_TOKEN} "
            f"(persistent filesystem); nothing else on the instance may be "
            f"mounted into a job container."
        )


# Every key a template may have, by the block it stands in. One that is not
# here does nothing, and was left out without a word: with `mounts:` for
# `volumes:` a job wrote its results into its container, and they were gone
# when it ended (Phase 192). `cluster` has its own check.
KNOWN_KEYS = {
    "": ("name", "description", "image", "command", "parameters", "volumes",
         "ports", "env", "gpu", "role", "secret_env", "network", "cluster",
         "user", "entrypoint", "x86_only", "needs_model", "needs_files",
         "based_on"),
    "parameters": ("name", "type", "description", "default", "choices", "min",
                   "max", "or_repo", "arg_allowlist"),
    "volumes": ("host", "container", "read_only", "fallback_ephemeral",
                "optional_persistent"),
    "ports": ("host", "container"),
    "gpu": ("min_vram_gib", "recommended_types", "not_for"),
    "needs_model": ("port", "unless"),
}

# What an entry looks like, for whoever wrote one as Docker Compose has it.
ENTRY_EXAMPLES = {
    "parameters": "- {name: epochs, type: integer, default: 3, "
                  "description: how often}",
    "volumes": '- {host: "{persistent}/outputs", container: /outputs}',
    "ports": "- {host: 8000, container: 8000}",
    "env": "KEY: value",
    "gpu": "min_vram_gib: 24",
    "needs_model": "port: the_parameter_with_its_port",
}


def _check_shape(raw: dict, name: str) -> None:
    """Lists of entries are lists of entries, and so on. Compose's short forms
    ("- /a:/b", "- KEY=value") are the usual mistake."""
    for key in ("parameters", "volumes", "ports"):
        entries = raw.get(key) or []
        if not (isinstance(entries, list)
                and all(isinstance(entry, dict) for entry in entries)):
            raise TemplateError(
                f"template '{name}': '{key}' must be a list of entries like "
                f"this one: {ENTRY_EXAMPLES[key]}")
    for key in ("env", "gpu", "needs_model"):
        if not isinstance(raw.get(key) or {}, dict):
            raise TemplateError(
                f"template '{name}': '{key}' must have lines like this one "
                f"below it: {ENTRY_EXAMPLES[key]}")


def _unknown_keys(raw: dict) -> str:
    """The keys that nothing reads, with those that there are. "" when there
    are none."""
    said = []
    for block, known in KNOWN_KEYS.items():
        value = (raw if not block else raw.get(block)) or {}
        entries = value if isinstance(value, list) else [value]
        unknown = sorted({str(key) for entry in entries for key in entry
                          if key not in known})
        if unknown:
            said.append(
                f"{', '.join(unknown)} {f'in {block} ' if block else ''}"
                f"(known{' there' if block else ''}: {', '.join(known)})")
    return "; ".join(said)


def _not_as_written(raw: dict, written: dict) -> list[str]:
    """Values that would count as something else than what stands there, or as
    nothing (Phase 261). YAML and Python turn each of them into something
    without a word, and a job then runs with it on a machine that costs money:
    Compose's `command: [python, train.py]` was run as "['python', 'train.py']",
    and `read_only: "false"` was a folder that nothing can be written to."""
    wrong = []
    for key in ("image", "command"):
        if isinstance(raw[key], (list, dict)):
            wrong.append(f"{key} must be one text, as you would type it "
                         f"(python train.py --epochs 3), and not a list")
    for number, volume in enumerate(raw.get("volumes") or [], 1):
        for key in ("read_only", "fallback_ephemeral", "optional_persistent"):
            if key in volume and yes_or_no(volume[key]) is not bool(volume[key]):
                wrong.append(f"{key} of volume {number} must be true or false, "
                             f"got {shown(volume[key])}")
    texts = written.get("env") or {}
    for key, value in (raw.get("env") or {}).items():
        if not isinstance(key, str):
            wrong.append(f"env has a name that YAML reads as {key!r}: put the name in quotes")
        elif isinstance(value, (list, dict)):
            wrong.append(f"env {key} must be one text, got {shown(value)}")
        elif value is None:
            wrong.append(f'env {key} has no value and would arrive as "None": '
                         f'write "" for an empty one')
        elif str(value) != texts.get(key, str(value)):
            wrong.append(f"env {key} would arrive as {str(value)!r}: put "
                         f"{texts[key]} in quotes")
    gpu = raw.get("gpu") or {}
    if "min_vram_gib" in gpu:
        needed = gpu["min_vram_gib"]
        if (isinstance(needed, bool) or not isinstance(needed, (int, float))
                or not 0 <= needed < math.inf):
            wrong.append(f"gpu.min_vram_gib must be a number of GB like 24, got "
                         f"{shown(needed)}: no machine would be too small")
    if not isinstance(gpu.get("recommended_types") or [], list):
        wrong.append("gpu.recommended_types must be a list: [gpu_1x_a10]")
    not_for = gpu.get("not_for") or []
    if not isinstance(not_for, list) or not all(
            isinstance(name, str) and name in GPU_ARCH_CAPABILITY for name in not_for):
        wrong.append(f"gpu.not_for must be a list of GPU generations "
                     f"({', '.join(GPU_ARCH_CAPABILITY)}), got {shown(not_for)}")
    for p, texts in zip(raw.get("parameters") or [], written.get("parameters") or []):
        name, default = p.get("name"), p.get("default")
        if not isinstance(p.get("arg_allowlist") or [], list):
            wrong.append(f"arg_allowlist of parameter '{name}' must be a list: [--max-len]")
        wrong += _limits(p, texts)[1]
        if default is None:
            continue
        kind = p.get("type", "string")
        try:
            read_value(kind, default)
        except (TypeError, ValueError, OverflowError):
            wrong.append(f"the default of parameter '{name}' must be {kind}, "
                         f"got {shown(default)}")
            continue
        if kind == "string" and str(default) != texts.get("default", str(default)):
            wrong.append(f"the default of parameter '{name}' would arrive as "
                         f"{str(default)!r}: put {texts['default']} in quotes")
    return wrong


def _limits(p: dict, texts: dict) -> tuple[dict, list[str]]:
    """choices, or_repo, min and max of one parameter, and what is wrong with them. When
    anything is, none of them counts: in a file that is a warning, and a limit
    that is not what its author meant would refuse every job."""
    name, kind = p.get("name"), p.get("type", "string")
    found, wrong = {}, []
    for key in ("choices", "min", "max"):
        given = p.get(key)
        if given is None or kind not in PARAMETER_TYPES:
            continue
        if kind == "boolean" or (kind == "string" and key != "choices"):
            wrong.append(f"{key} of parameter '{name}' does nothing: its type is {kind}")
            continue
        if key == "choices" and not (isinstance(given, list) and given):
            wrong.append(f"choices of parameter '{name}' must be a list: [small, large]")
            continue
        try:
            found[key] = (tuple(read_value(kind, one) for one in given)
                          if key == "choices" else read_value(kind, given))
        except (TypeError, ValueError, OverflowError):
            wrong.append(f"{key} of parameter '{name}' must be {kind}, got {shown(given)}")
            continue
        if key == "choices" and kind == "string":
            wrong += [f"{text} in the choices of parameter '{name}' would arrive as "
                      f"{value!r}: put {text} in quotes"
                      for value, text in zip(found[key], texts.get(key) or [])
                      if value != text]
    if p.get("or_repo") is not None:
        found["or_repo"] = yes_or_no(p["or_repo"])
        if found["or_repo"] is None:
            wrong.append(f"or_repo of parameter '{name}' must be true or false")
        elif kind != "string" or not p.get("choices"):
            wrong.append(f"or_repo of parameter '{name}' does nothing without the "
                         f"choices of a string")
    if not wrong and found:
        if found.get("min", -math.inf) > found.get("max", math.inf):
            wrong.append(f"min of parameter '{name}' is above its max")
        elif p.get("default") is not None:
            try:
                said = TemplateParameter(str(name), kind, "", **found).refuses(
                    read_value(kind, p["default"]))
            except (TypeError, ValueError, OverflowError):
                said = None         # said of the default itself
            if said:
                wrong.append(f"the default of parameter '{name}' is not one of its own "
                             f"values: it {said}")
    return ({} if wrong else found), wrong


def read_value(kind: str, raw):
    """A parameter's value as its type, wherever it comes from. Raises
    TypeError, ValueError or OverflowError when it is not one."""
    if isinstance(raw, (list, dict)):
        raise ValueError(raw)
    if kind == "boolean":
        meant = yes_or_no(raw)
        if meant is None:
            raise ValueError(raw)
        return meant
    if kind not in ("integer", "number"):
        return str(raw)
    if isinstance(raw, bool):
        raise ValueError(raw)
    value = int(raw) if kind == "integer" else float(raw)
    # int() cuts 1.5 to 1, and float() reads the texts "nan" and "inf".
    if not math.isfinite(value) or (isinstance(raw, float) and value != raw):
        raise ValueError(raw)
    return value


def parse_template(text: str, source: str = "<inline>", *,
                   author_role: str | None = None) -> JobTemplate:
    """Validate one template's YAML and build its JobTemplate.

    author_role is the role of whoever is SAVING this text right now: the
    request's role for the Jobs page and the MCP tool, AUTOPILOT_AUTHOR for
    a template an Autopilot brain wrote. Only SECRET_ENV_AUTHOR_ROLE may save
    a template that declares secret_env, and nobody may save one with keys that
    do nothing (KNOWN_KEYS) or values that count as something else than what
    stands there (_not_as_written).

    None means nobody is saving: the text is a file read from disk or a
    spec frozen in a run capsule. Those are not re-judged. A file in the
    custom-templates directory got there through a save that passed this
    check, or was put there by someone who can already read .env beside
    it; a capsule freezes a template that was already loaded. An unknown key
    or such a value in one is a warning.
    """
    raw, lost = read_yaml(text)
    if not isinstance(raw, dict):
        raise TemplateError(f"{source}: not a YAML mapping")

    for required_field in ("name", "description", "image", "command"):
        if not raw.get(required_field):
            raise TemplateError(f"{source}: missing required field '{required_field}'")
    name = str(raw["name"])
    _check_shape(raw, name)
    unknown = _unknown_keys(raw)
    if unknown and author_role is not None:
        raise TemplateError(
            f"template '{name}': unknown key(s): {unknown}. It was not saved, "
            f"because a job would run without what they ask for.")

    if lost and author_role is not None:
        raise TemplateError(
            f"template '{name}': a key stands in it twice, and only the last "
            f"one would count: {', '.join(lost)}. It was not saved.")

    written = as_written(text)
    wrong = _not_as_written(raw, written)
    if wrong and author_role is not None:
        raise TemplateError(f"template '{name}': {'; '.join(wrong)}. It was not saved.")

    parameters = []
    for p, texts in zip(raw.get("parameters") or [], written.get("parameters") or []):
        if not p.get("name") or not p.get("description"):
            raise TemplateError(
                f"template '{name}': every parameter needs a name and a description"
            )
        ptype = p.get("type", "string")
        if ptype not in PARAMETER_TYPES:
            raise TemplateError(
                f"template '{name}': parameter '{p['name']}' has unknown type "
                f"'{ptype}' (valid: {', '.join(PARAMETER_TYPES)})"
            )
        allowlist = p.get("arg_allowlist") or []
        if allowlist and ptype != "string":
            raise TemplateError(
                f"template '{name}': parameter '{p['name']}' has an "
                f"arg_allowlist but type '{ptype}' - only a string can "
                f"carry flags")
        parameters.append(TemplateParameter(
            name=str(p["name"]), type=ptype,
            description=str(p["description"]), default=p.get("default"),
            arg_allowlist=tuple(str(f) for f in allowlist), **_limits(p, texts)[0],
        ))
    declared = {p.name for p in parameters}

    # Every {{placeholder}} in the command must be a declared parameter, so a
    # typo fails at load time instead of dispatching a broken docker command.
    command = str(raw["command"]).strip()
    used = set(PLACEHOLDER_RE.findall(command))
    undeclared = used - declared
    if undeclared:
        raise TemplateError(
            f"template '{name}': command uses undeclared parameter(s): "
            f"{', '.join(sorted(undeclared))}"
        )

    volumes = []
    for v in raw.get("volumes") or []:
        host, container = v.get("host"), v.get("container")
        if not host or not container:
            raise TemplateError(
                f"template '{name}': every volume needs 'host' and 'container'"
            )
        _validate_mount(str(host), name)
        mount = VolumeMount(
            host=str(host), container=str(container),
            read_only=bool(v.get("read_only", False)),
            fallback_ephemeral=bool(v.get("fallback_ephemeral", False)),
            optional_persistent=bool(v.get("optional_persistent", False)),
        )
        _validate_scratch_behavior(mount, name)
        volumes.append(mount)

    integer_params = {p.name for p in parameters if p.type == "integer"}
    ports = []
    for pm in raw.get("ports") or []:
        if not isinstance(pm, dict) or "host" not in pm or "container" not in pm:
            raise TemplateError(
                f"template '{name}': every port needs 'host' and 'container'")
        ports.append(PortMapping(
            host=_parse_port_field(pm["host"], name, integer_params),
            container=_parse_port_field(pm["container"], name,
                                        integer_params),
        ))

    env = {str(k): str(v) for k, v in (raw.get("env") or {}).items()}
    gpu = raw.get("gpu") or {}

    network = str(raw.get("network") or "")
    if network not in NETWORK_MODES:
        raise TemplateError(
            f"template '{name}': network must be omitted, 'host' or "
            f"'mesh', got '{network}'"
        )
    # Phase 118: who may SAVE a mesh template. Its command runs with the
    # host's network stack on a cluster node, beside the distributed
    # runtime's listeners and the mesh itself; that is the admin role's to
    # write, like a command that is handed a secret (SECRET_ENV_AUTHOR_ROLE).
    if (network == "mesh" and author_role is not None
            and author_role != SECRET_ENV_AUTHOR_ROLE):
        raise TemplateError(
            f"template '{name}': network: mesh runs this template's command "
            f"with the host's network on a cluster node, so only an "
            f"{SECRET_ENV_AUTHOR_ROLE} may save a template that declares it "
            f"(this save came from: {author_role}). The bundled "
            f"ray-cluster, vllm-cluster, sglang-cluster and "
            f"deepspeed-cluster already run across a cluster's nodes.")
    cluster = _parse_cluster(raw.get("cluster"), name, network, parameters)

    # Phase 83 (learned at the real gate): images that drop privileges
    # (LeRobot runs as uid 1001) cannot write the NFS bind mounts, which
    # docker's default root user always can - so a training job dies on
    # its first checkpoint. `user: root` restores the fleet-wide default
    # for exactly those images. Only "root" is accepted: the knob exists
    # to UNDO an image's USER directive, not to become a general identity
    # switch (the security boundary is the mount jail, not the container
    # user - every container already gets --gpus all).
    user = str(raw.get("user") or "")
    if user not in ("", "root"):
        raise TemplateError(
            f"template '{name}': user must be omitted or 'root', "
            f"got '{user}'"
        )

    entrypoint = str(raw.get("entrypoint") or "")
    if entrypoint and (any(c.isspace() for c in entrypoint)):
        raise TemplateError(
            f"template '{name}': entrypoint must be a single binary name "
            f"(no spaces - flags belong in `command`), got '{entrypoint}'"
        )
    x86_only = raw.get("x86_only", False)
    if not isinstance(x86_only, bool):
        raise TemplateError(
            f"template '{name}': x86_only must be true or false, got '{x86_only}'")
    if network == "host" and ports:
        raise TemplateError(
            f"template '{name}': 'ports' and 'network: host' are mutually "
            f"exclusive (host networking has no port mappings)"
        )
    # network: mesh MAY declare ports: under host networking they are not
    # published, they are loopback ports the process binds itself, still
    # recorded as the served port (gateway, idle "loading", collisions).

    role = raw.get("role")
    if role is None:
        role = "server" if ports else "batch"
    role = str(role)
    if role not in TEMPLATE_ROLES:
        raise TemplateError(
            f"template '{name}': role must be one of "
            f"{', '.join(TEMPLATE_ROLES)}, got '{role}'")

    needs_model = _parse_needs_model(raw.get("needs_model"), name, role, parameters)

    needs_files = _parse_needs_files(raw.get("needs_files"), name, declared)

    based_on = raw.get("based_on") or ""
    if not isinstance(based_on, str):
        raise TemplateError(
            f"template '{name}': based_on must be the name of a bundled job")

    secret_env = raw.get("secret_env") or []
    if not isinstance(secret_env, list) or not all(
            isinstance(k, str) for k in secret_env):
        raise TemplateError(
            f"template '{name}': secret_env must be a list of names")
    for key in secret_env:
        if key not in SECRET_ENV_ALLOWLIST:
            raise TemplateError(
                f"template '{name}': secret_env '{key}' is not allowed. "
                f"Only {', '.join(SECRET_ENV_ALLOWLIST)} may be injected; "
                f"no other backend secret leaves this machine.")
    # WHO may save one (SECRET_ENV_AUTHOR_ROLE). Saving a template takes
    # only the operator role, and Autopilot's save_template action has no
    # approval gate, so without this anyone able to save a template could
    # have the owner's token delivered to a command they wrote.
    if (secret_env and author_role is not None
            and author_role != SECRET_ENV_AUTHOR_ROLE):
        raise TemplateError(
            f"template '{name}': secret_env hands "
            f"{', '.join(SECRET_ENV_ALLOWLIST)} to this template's command, "
            f"so only an {SECRET_ENV_AUTHOR_ROLE} may save a template that "
            f"declares it (this save came from: {author_role}). Remove "
            f"secret_env, or have an {SECRET_ENV_AUTHOR_ROLE} save the "
            f"template. To serve a gated model, the bundled vllm-serve, "
            f"sglang-serve and llamacpp-serve already receive the token.")
    # A secret written into `env` would travel as plain text in the
    # template, the rendered YAML, the capsule and the docker argv - the
    # exact places secret_env exists to keep it out of.
    for key in env:
        if key in SECRET_ENV_ALLOWLIST:
            raise TemplateError(
                f"template '{name}': '{key}' may not be set in env; declare "
                f"it under secret_env so its value never enters the "
                f"template, the task record, or the docker command")

    image = str(raw["image"])
    warnings = []
    drift = floating_tag_warning(image)
    if drift:
        warnings.append(drift)
    if unknown:
        # A file from before this was refused at the save, or one that somebody
        # put there. It ran until now, so it still does.
        warnings.append(f"unknown key(s), which do nothing: {unknown}")
    if lost:
        warnings.append(f"a key stands in it twice, and only the last one "
                        f"counts: {', '.join(lost)}")
    if wrong:
        warnings.append(f"not what it says: {'; '.join(wrong)}")

    return JobTemplate(
        name=name, description=str(raw["description"]), image=image,
        command=command, parameters=parameters, volumes=volumes, ports=ports,
        env=env, gpu=gpu, network=network, user=user, entrypoint=entrypoint,
        x86_only=x86_only, needs_model=needs_model, warnings=warnings, role=role,
        needs_files=needs_files, based_on=based_on,
        secret_env=tuple(dict.fromkeys(secret_env)),
        cluster=cluster,
    )


def _parse_needs_files(entries, template_name: str, declared: set) -> tuple[str, ...]:
    entries = entries or []
    label = f"template '{template_name}': needs_files"
    if not isinstance(entries, list) or not all(isinstance(e, str) for e in entries):
        raise TemplateError(
            f"{label} must be a list of paths: "
            f'["{PERSISTENT_TOKEN}/configs/{{{{config}}}}"]')
    for path in entries:
        if not path.startswith(f"{PERSISTENT_TOKEN}/") or ".." in path.split("/"):
            raise TemplateError(
                f"{label}: '{path}' must begin with {PERSISTENT_TOKEN}/ and stay "
                f"below it: only the filesystem is there before the job is")
        unknown = set(PLACEHOLDER_RE.findall(path)) - declared
        if unknown:
            raise TemplateError(f"{label}: '{path}' uses undeclared parameter(s): "
                                f"{', '.join(sorted(unknown))}")
    return tuple(entries)


def _named_by(template: JobTemplate, parameter: str) -> dict | None:
    """What this parameter names on the filesystem, by `needs_files`, for whoever
    offers to bring it along (Phase 491): the folder that its value lies in, and
    whether it is a folder itself. None when it names nothing, or only a part
    of a path."""
    for path in template.needs_files:
        below, found, after = path.removeprefix(f"{PERSISTENT_TOKEN}/").partition(
            f"{{{{{parameter}}}}}")
        if found and after in ("", "/") and "{{" not in below:
            return {"below": below, "folder": after == "/"}
    return None


def _parse_needs_model(block, template_name: str, role: str,
                       parameters: list[TemplateParameter]) -> NeedsModel | None:
    if not block:
        return None
    label = f"template '{template_name}': needs_model"
    if role == "server":
        raise TemplateError(f"{label} is for batch jobs, and this is a server")
    types = {p.name: p.type for p in parameters}
    port, unless = str(block.get("port") or ""), str(block.get("unless") or "")
    if types.get(port) != "integer":
        raise TemplateError(
            f"{label}.port must name an integer parameter of this template, "
            f"got '{port}'")
    if unless and unless not in types:
        raise TemplateError(
            f"{label}.unless must name a parameter of this template, got '{unless}'")
    return NeedsModel(port=port, unless=unless)


def _parse_cluster(block, template_name: str, network: str,
                   parameters: list[TemplateParameter]) -> ClusterSpec | None:
    """The `cluster` block (Phase 118). Required with network: mesh and
    refused without it: the block is how the backend knows which rank a
    task is (only rank 0 serves the ports) and which parameters to fill in
    per node, so a mesh template without one could not run as a group."""
    label = f"template '{template_name}'"
    if block is None:
        if network == "mesh":
            raise TemplateError(
                f"{label}: network: mesh needs a 'cluster' block naming at "
                f"least its rank parameter (cluster: {{rank: node_rank}})")
        return None
    if network != "mesh":
        raise TemplateError(
            f"{label}: a 'cluster' block only means something with "
            f"network: mesh")
    if not isinstance(block, dict):
        raise TemplateError(f"{label}: 'cluster' must be a mapping")
    allowed = {**CLUSTER_FACTS, **CLUSTER_OPTIONS}
    unknown = sorted(str(k) for k in block if k not in allowed)
    if unknown:
        raise TemplateError(
            f"{label}: unknown cluster key(s) {', '.join(unknown)} (known: "
            f"{', '.join(allowed)})")
    by_name = {p.name: p for p in parameters}
    facts: dict[str, str] = {}
    used: set[str] = set()
    allow_rdma = ""
    for key, ptype in allowed.items():
        if key not in block:
            continue
        pname = block[key]
        if not isinstance(pname, str) or pname not in by_name:
            raise TemplateError(
                f"{label}: cluster.{key} must name a declared parameter, "
                f"got {pname!r}")
        param = by_name[pname]
        if param.type != ptype:
            raise TemplateError(
                f"{label}: cluster.{key} names '{pname}', which must be of "
                f"type {ptype} (it is {param.type})")
        if param.required:
            # A run outside a cluster group (one machine) never sets these,
            # so each one needs its single-machine value as a default.
            raise TemplateError(
                f"{label}: '{pname}' (cluster.{key}) needs a default, its "
                f"value on a single machine")
        if pname in used:
            raise TemplateError(
                f"{label}: '{pname}' is named twice in the cluster block")
        used.add(pname)
        if key in CLUSTER_OPTIONS:
            allow_rdma = pname
        else:
            facts[key] = pname
    if "rank" not in facts:
        raise TemplateError(
            f"{label}: the cluster block must name the rank parameter "
            f"(cluster: {{rank: node_rank}})")
    for fact, single in SINGLE_NODE_VALUES.items():
        pname = facts.get(fact)
        if pname is not None and by_name[pname].default != single:
            raise TemplateError(
                f"{label}: '{pname}' (cluster.{fact}) must default to "
                f"{single!r}, its value on a single machine")
    return ClusterSpec(facts=facts, allow_rdma=allow_rdma)


def _parse_port_field(value, template_name: str,
                      integer_params: set[str]) -> int | str:
    """A static port (int in range) or exactly "{{param}}" naming a
    declared INTEGER parameter. Anything else fails the load."""
    if isinstance(value, bool):
        raise TemplateError(
            f"template '{template_name}': port {value!r} is not a number")
    if isinstance(value, int):
        # Load accepts any real port; the 1024 floor is enforced per task by
        # resolve_port, so a custom template written before Phase 114 still
        # LOADS (and is listed) and its enqueue refusal says why.
        if not 1 <= value <= PORT_MAX:
            raise TemplateError(
                f"template '{template_name}': port {value} is outside "
                f"1-{PORT_MAX}")
        return value
    text = str(value).strip()
    if text.isdigit():
        return _parse_port_field(int(text), template_name, integer_params)
    match = PORT_PLACEHOLDER_RE.match(text)
    if not match:
        raise TemplateError(
            f"template '{template_name}': port {value!r} must be an integer "
            f"or a single {{{{parameter}}}} placeholder")
    param = match.group(1)
    if param not in integer_params:
        raise TemplateError(
            f"template '{template_name}': port placeholder '{{{{{param}}}}}' "
            f"must name a declared parameter of type integer")
    return "{{" + param + "}}"


def _validate_scratch_behavior(mount: VolumeMount, template_name: str) -> None:
    if not (mount.fallback_ephemeral or mount.optional_persistent):
        return
    label = f"template '{template_name}': volume '{mount.host}'"
    if not mount.host.startswith(PERSISTENT_TOKEN):
        raise TemplateError(
            f"{label} is not a {PERSISTENT_TOKEN} mount, so it has no "
            f"scratch fallback to declare")
    if mount.fallback_ephemeral and mount.optional_persistent:
        raise TemplateError(
            f"{label} cannot be both fallback_ephemeral and "
            f"optional_persistent")
    if mount.fallback_ephemeral and not mount.host.startswith(CACHE_PREFIX):
        raise TemplateError(
            f"{label}: fallback_ephemeral is only for cache mounts under "
            f"{CACHE_PREFIX} - anything else written to scratch dies with "
            f"the instance")
    if mount.optional_persistent and not mount.read_only:
        raise TemplateError(
            f"{label}: optional_persistent requires read_only: true - a "
            f"writable mount that silently disappears would send the job's "
            f"outputs into the container, where they die with it")


# Completes "<machine> ...".
NO_FILESYSTEM = ("was launched without a filesystem, and this job keeps its files "
                 "on one. Launch a machine with a filesystem to run it "
                 "(Shadeform's machines have none), or take a job that needs "
                 "only the machine's own disk.")


def runs_without_filesystem(template: JobTemplate) -> bool:
    """Can this template run on an instance with no persistent filesystem?
    True when every {persistent} mount declares a scratch behavior."""
    return all(
        v.fallback_ephemeral or v.optional_persistent
        for v in template.volumes if v.host.startswith(PERSISTENT_TOKEN))


def effective_parameters(template: JobTemplate, raw: dict) -> dict:
    """A task's parameters as they will be at dispatch, for READERS.

    Task rows store what the caller sent; defaults are applied by
    coerce_parameters only when the job is dispatched. A reader that needs
    a value now - the port a running vllm-serve published, when the caller
    relied on the default - gets declared defaults filled in and integer
    parameters read with the SAME int() coerce_parameters applies at
    dispatch. The two must agree on every value: the container publishes
    the dispatcher's reading, so a reader with a stricter parser ("+9000",
    9000.0 and "9_000" are all 9000 to int()) loses sight of a server
    that is really running - no chat, no port-collision check, no
    still-loading shield from the idle sweep. Never used to validate: a
    value int() refuses stays as sent, and the port resolver then refuses
    it rather than this guessing.
    """
    values = {p.name: p.default for p in template.parameters
              if p.default is not None}
    values.update(raw or {})
    for p in template.parameters:
        if p.type != "integer" or p.name not in values:
            continue
        try:
            values[p.name] = int(values[p.name])
        except (TypeError, ValueError):
            pass
    return values


def model_port(template: JobTemplate | None, raw: dict | None):
    """The port on its own machine where a job with these parameters asks a
    model (`needs_model`). None: it asks none, or one somewhere else."""
    need = template.needs_model if template else None
    if need is None:
        return None
    values = effective_parameters(template, raw or {})
    if need.unless and str(values.get(need.unless) or "").strip():
        return None
    return values.get(need.port)


LITTLE_GPU_MEMORY = 2       # GB: a job that needs less runs beside anything


def gpu_memory_needed(template: JobTemplate | None, raw: dict | None) -> float:
    """The GB of GPU memory that a batch job with these parameters needs for itself
    (Phase 406). 0: none worth speaking of, or nobody can tell. A job that asks the
    server on its own machine has to run beside it."""
    if template is None or template.is_server or model_port(template, raw) is not None:
        return 0
    if effective_parameters(template, raw or {}).get("student_device") == "cpu":
        return 0
    needed = float(template.gpu.get("min_vram_gib") or 0)
    return needed if needed >= LITTLE_GPU_MEMORY else 0


def substitute_parameters(text: str, parameters: dict, quote=None) -> str:
    """Replace every {{name}} in `text` with its parameter value, in ONE
    pass over the template's own text.

    One pass is the point. Replacing one parameter at a time re-reads text
    that earlier values already put there, so a value containing another
    parameter's {{name}} got that parameter pasted INSIDE its own quotes:
    the two layers of quoting cancelled out and the second value reached
    the instance's shell unquoted. Here a value is inserted and never
    looked at again. `quote` (shlex.quote for a command) is applied to each
    value as it goes in; mount paths pass none.
    """
    if not parameters:
        return text
    pattern = re.compile("|".join(
        re.escape("{{" + str(name) + "}}") for name in parameters))

    def value_for(match: re.Match) -> str:
        value = str(parameters[match.group(0)[2:-2]])
        return quote(value) if quote else value

    return pattern.sub(value_for, text)


# The characters shlex.quote leaves alone. A value made only of these goes
# into a command exactly as written, with no quotes added around it.
_PLAIN_VALUE_RE = re.compile(r"[A-Za-z0-9_@%+=:,./-]*")
PLAIN_VALUE_HINT = "letters, digits and _ @ % + = : , . / -"

# The parameter that names the model to serve, in every engine template.
# The remote-code gate (orchestrator.guard_remote_code) reads the same name.
MODEL_ID_PARAMETER = "model_id"
# Others that take a model's name, in the bundled templates. One of your own may
# well want a link in a parameter called `model`.
_MODEL_NAMES = {("vllm-serve", "speculative_model"), ("llamacpp-serve", "model"),
                ("lora-merge", "base_model")}


def names_model(template: JobTemplate, parameter: TemplateParameter) -> bool:
    """Whether the parameter takes the name of a model on Hugging Face."""
    return (parameter.or_repo or parameter.name == MODEL_ID_PARAMETER
            or (template.original, parameter.name) in _MODEL_NAMES)


def quoted_placeholders(command: str) -> set[str]:
    """Names of the parameters whose {{placeholder}} sits INSIDE a quoted
    part of `command`, as the instance's shell reads it.

    Those are the placeholders shell-quoting cannot protect. A value is
    wrapped in single quotes on its way in, which only works where the
    shell is not already inside a string:

        bash -c "echo {{note}}"     the value's quotes are plain characters
                                    in a double-quoted string, so the
                                    instance's shell still runs a $(...)
                                    inside the value
        bash -c 'echo {{note}}'     the value's first quote CLOSES the
                                    string, and the value is left bare

    Outside any quotes (`bash -c 'echo "$1"' manifold {{note}}`) the value
    arrives as one intact argument, whatever it contains. This is a plain
    left-to-right walk over ' and " with backslash escapes; it does not
    follow $(...) or here-documents.
    """
    names = set()
    inside = None          # the quote character we are inside, or None
    i = 0
    while i < len(command):
        ch = command[i]
        if ch == "\\" and inside != "'":
            i += 2         # an escaped character is never a quote
            continue
        if inside is None and ch in "'\"":
            inside = ch
        elif ch == inside:
            inside = None
        elif inside is not None:
            match = PLACEHOLDER_RE.match(command, i)
            if match:
                names.add(match.group(1))
                i = match.end()
                continue
        i += 1
    return names


def is_plain_value(value) -> bool:
    """True when `value` needs no shell quoting at all: the only kind of
    value that is safe in a quoted_placeholders position."""
    return _PLAIN_VALUE_RE.fullmatch(str(value)) is not None


def parameter_value_problems(template: JobTemplate,
                             values: dict) -> list[str]:
    """Problems with parameter VALUES that a type check cannot see. Called
    by coerce_parameters, so every way into the queue (and the dispatcher's
    own re-check) refuses them with the rest.

    1. A flag riding in through a plain value. A template that declares an
       arg_allowlist has said where flags may come from. Every other string
       parameter is then a VALUE, and no part of it may start with "-":
       the serve bootstraps put model_id in the engine's positional slot
       and split lora_paths / lora_modules into separate arguments, so
       "--trust-remote-code" in any of them was read by the engine as a
       real flag - past the allowlist and past the remote-code policy
       gate, which only looks at allow_remote_code.
    2. ".." in a mount path once its parameters are filled in.
       _validate_mount sees the template's text
       ("{persistent}/{{input_dir}}"), not the value, and "../../.." turns
       that mount into the instance's root directory. The check is on the
       filled-in path, not on each value alone: "{{a}}{{b}}" with "." and
       "." is ".." too.
    3. A model_id that starts with "-", in ANY template. Rule 1 covers the
       templates that allowlist flags; vllm-cluster declares no allowlist
       and puts model_id in vLLM's positional slot all the same, where
       "--trust-remote-code" is read as the flag. A model is a repo id or
       a path, and neither starts with "-".
    4. A value that needs shell quoting, in a placeholder that sits inside
       a quoted part of the command (quoted_placeholders). Quoting cannot
       work there, so such a value was run by the instance's own shell,
       outside the container. Only plain values are accepted in those
       positions; a template that wants free text passes it as its own
       argument instead (gpu-smoke shows the shape).
    5. A value that vLLM or SGLang would end with (engine_options.py).
    6. One that the parameter does not take: its `choices`, `min` and `max`.
    7. A link where a model's name belongs (hub_links.py, Phase 511).
    """
    problems = [f"parameter '{p.name}' {said}" for p in template.parameters
                if p.name in values and (said := p.refuses(values[p.name]))]
    problems += engine_options.problems(template.original, values)
    flag_params = [p.name for p in template.parameters if p.arg_allowlist]
    for p in template.parameters:
        if p.type != "string":
            continue
        value = str(values.get(p.name) or "")
        # `refuses` has said it for one with choices.
        if names_model(template, p) and not p.choices and (link := not_a_name(value)):
            problems.append(f"parameter '{p.name}' {link}")
        if flag_params and not p.arg_allowlist:
            flag = next((piece for piece in value.replace(",", " ").split()
                         if piece.startswith("-")), None)
            if flag is not None:
                problems.append(
                    f"parameter '{p.name}': {flag!r} looks like a flag. "
                    f"This template takes flags only through "
                    f"{', '.join(flag_params)} (allowlisted); no part of "
                    f"any other value may start with '-'")
        elif p.name == MODEL_ID_PARAMETER and value.strip().startswith("-"):
            problems.append(
                f"parameter '{p.name}': {value.strip()!r} is a flag, not a "
                f"model. A model id or path never starts with '-'")
    for volume in template.volumes:
        names = PLACEHOLDER_RE.findall(volume.host)
        if not names:
            continue
        filled = substitute_parameters(volume.host, values)
        if ".." in filled.split("/"):
            quoted = ", ".join(f"'{name}'" for name in names)
            problems.append(
                f"parameter {quoted} is part of a mount path "
                f"({volume.host}) and may not put '..' in it: a job "
                f"container only ever sees paths under {EPHEMERAL_ROOT} or "
                f"the persistent filesystem")
    for name in sorted(quoted_placeholders(template.command)):
        if name in values and not is_plain_value(values[name]):
            problems.append(
                f"parameter '{name}': this template writes "
                f"{{{{{name}}}}} inside a quoted string in its command, "
                f"where a value cannot be shell-quoted, so it may hold only "
                f"{PLAIN_VALUE_HINT} (no spaces). To accept any text, the "
                f"template must pass {{{{{name}}}}} outside the quotes, as "
                f"its own argument")
    return problems


def resolve_port(value: int | str, parameters: dict) -> int:
    """One PortMapping field -> an int in PORT_MIN..PORT_MAX. Raises
    ValueError with the reason."""
    if isinstance(value, int):
        if not PORT_MIN <= value <= PORT_MAX:
            raise ValueError(
                f"port {value} is outside the allowed port range "
                f"{PORT_MIN}-{PORT_MAX}")
        return value
    match = PORT_PLACEHOLDER_RE.match(value)
    if not match:
        raise ValueError(f"unresolvable port {value!r}")
    param = match.group(1)
    raw = parameters.get(param)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(
            f"parameter '{param}' must be an integer port, got {raw!r}")
    if not PORT_MIN <= raw <= PORT_MAX:
        raise ValueError(
            f"parameter '{param}' = {raw} is outside the allowed port range "
            f"{PORT_MIN}-{PORT_MAX}")
    return raw


def task_rank(template: JobTemplate, parameters: dict) -> int | None:
    """The cluster rank a task of a network: mesh template runs as (its
    rank parameter, the declared default when the caller left it out), or
    None for a template with no cluster block. Raises ValueError for a
    rank that is not a whole number: never a guessed rank."""
    if template.cluster is None:
        return None
    name = template.cluster.rank_parameter
    if name in (parameters or {}):
        value = parameters[name]
    else:
        value = next((p.default for p in template.parameters
                      if p.name == name), None)
    if isinstance(value, bool):
        raise ValueError(f"parameter '{name}' must be a whole-number rank, "
                         f"got {value!r}")
    try:
        rank = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"parameter '{name}' must be a whole-number rank, "
                         f"got {value!r}") from None
    if rank < 0:
        raise ValueError(f"parameter '{name}' must be 0 or more, got {rank}")
    return rank


def resolve_ports(template: JobTemplate,
                  parameters: dict) -> list[tuple[int, int]]:
    """(host, container) pairs this task publishes on 127.0.0.1, with every
    placeholder resolved from the task's (coerced) parameters. Raises
    ValueError naming the bad parameter.

    Rank-aware (Phase 118): a cluster template's ports belong to rank 0,
    the head that serves the API. Every other rank is portless, so a
    worker neither shows a fake endpoint that never answers (read as
    "loading" forever, which would keep its node from idling out) nor
    holds a port slot it never binds."""
    rank = task_rank(template, parameters)
    if rank is not None and rank != 0:
        return []
    return [(resolve_port(p.host, parameters),
             resolve_port(p.container, parameters))
            for p in template.ports]


def served_port(template: JobTemplate, parameters: dict) -> int | None:
    """The instance-side loopback port a server's API answers on: the first
    published host port. None for a template that publishes nothing, or
    when the task's parameters cannot be resolved (never a guessed port)."""
    if not template.ports:
        return None
    try:
        ports = resolve_ports(
            template, effective_parameters(template, parameters))
    except ValueError:
        return None
    # Empty for a cluster template's worker ranks: only rank 0 serves.
    return ports[0][0] if ports else None


def load_templates(directory: Path) -> tuple[dict[str, JobTemplate], dict[str, str]]:
    """Load every *.yaml in the directory.

    Returns (templates by name, errors by filename). A broken template never
    silently disappears: its error is surfaced through GET /templates.
    """
    templates: dict[str, JobTemplate] = {}
    errors: dict[str, str] = {}
    if not directory.exists():
        return templates, errors
    # Collected, then summarised in ONE line. Emitted per template, these are
    # eleven consecutive WARNINGs before the first INFO - the first thing a
    # new user ever sees from the product, and they read like a broken
    # install during the 90-second demo the README promises. The condition is
    # real and worth stating (a floating tag can change under a reproduced
    # run), but it is a standing property of the bundled recipes, not news
    # about this boot. The detail stays at DEBUG for whoever is chasing a
    # drifted image.
    floating: list[str] = []
    for path in sorted(directory.glob("*.yaml")):
        try:
            template = parse_template(path.read_text(encoding="utf-8"), source=path.name)
            if template.name in templates:
                raise TemplateError(
                    f"duplicate template name '{template.name}' in {path.name}"
                )
            for w in template.warnings:
                logger.debug("template '%s': %s", template.name, w)
            if floating_tag_warning(template.image):
                floating.append(template.name)
            templates[template.name] = template
        except (TemplateError, yaml.YAMLError, UnicodeDecodeError) as exc:
            errors[path.name] = str(exc)
    if floating:
        logger.info(
            "%d of %d job templates use a floating image tag (%s); a rerun "
            "may not get the image the last run got. Pin a digest in the "
            "template to freeze one.",
            len(floating), len(templates), ", ".join(sorted(set(floating))))
    return templates, errors

def render_template(template: JobTemplate, parameters: dict, filesystem: str = "<filesystem>") -> dict:
    """Render a template YAML with parameters substituted, for the UI live preview."""
    import shlex
    import yaml

    rendered_dict = {
        "name": template.name,
        "description": template.description,
        "image": template.image,
    }
    
    persistent_root = f"/lambda/nfs/{filesystem}"
    
    rendered_dict["command"] = substitute_parameters(
        template.command, parameters, quote=shlex.quote)
    
    if template.volumes:
        volumes = []
        for volume in template.volumes:
            host = substitute_parameters(
                volume.host.replace(PERSISTENT_TOKEN, persistent_root),
                parameters)
            v = {"host": host, "container": volume.container}
            if volume.read_only:
                v["read_only"] = True
            if volume.fallback_ephemeral:
                v["fallback_ephemeral"] = True
            if volume.optional_persistent:
                v["optional_persistent"] = True
            volumes.append(v)
        rendered_dict["volumes"] = volumes
        
    if template.ports:
        try:
            rendered_dict["ports"] = [
                {"host": h, "container": c}
                for h, c in resolve_ports(template, parameters)]
        except ValueError:
            # Preview of unresolvable values: show the declaration, never a
            # guessed number.
            rendered_dict["ports"] = [{"host": p.host, "container": p.container}
                                      for p in template.ports]

    if template.role != ("server" if template.ports else "batch"):
        # Only when it differs from what `ports` implies, so existing
        # previews (and capsule hashes of ordinary templates) are unchanged.
        rendered_dict["role"] = template.role

    if template.secret_env:
        # Names only. The value is injected at dispatch and never rendered.
        rendered_dict["secret_env"] = list(template.secret_env)
        
    if template.env:
        rendered_dict["env"] = template.env
        
    if template.gpu:
        rendered_dict["gpu"] = template.gpu
        
    if template.network:
        rendered_dict["network"] = template.network

    if template.cluster:
        # Phase 118, only when set, so no existing capsule hash moves.
        rendered_dict["cluster"] = template.cluster.to_dict()

    if template.user:
        rendered_dict["user"] = template.user

    if template.entrypoint:
        rendered_dict["entrypoint"] = template.entrypoint

    class Dumper(yaml.SafeDumper):
        pass
    def str_presenter(dumper, data):
        if len(data.splitlines()) > 1:
            return dumper.represent_scalar('tag:yaml.org,2002:str', data, style='|')
        return dumper.represent_scalar('tag:yaml.org,2002:str', data)
    Dumper.add_representer(str, str_presenter)
    
    rendered_yaml_str = yaml.dump(rendered_dict, sort_keys=False, Dumper=Dumper)
    
    rendered_lines = rendered_yaml_str.splitlines()
    param_line_mapping = {}
    for p in template.parameters:
        lines = []
        if "{{" + p.name + "}}" in template.command:
            for i, line in enumerate(rendered_lines):
                if line.startswith("command:"):
                    lines.append(i + 1)
                    break
        for v in template.volumes:
            if "{{" + p.name + "}}" in v.host:
                for i, line in enumerate(rendered_lines):
                    if line.startswith("volumes:"):
                        lines.append(i + 1)
                        break
                break
        param_line_mapping[p.name] = lines

    return {
        "template_name": template.name,
        "rendered": rendered_yaml_str,
        "param_line_mapping": param_line_mapping
    }
