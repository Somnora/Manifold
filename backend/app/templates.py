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
                        env-file at dispatch. Allowlist: HF_TOKEN only.
                        SAVING a template that declares it takes the admin
                        role (parse_template's author_role); an operator or
                        an Autopilot brain is refused.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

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
# only one that has a reason to (gated model downloads).
SECRET_ENV_ALLOWLIST = ("HF_TOKEN",)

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
        return "image has no tag (defaults to :latest) and will drift"
    if not any(ch.isdigit() for ch in tag):
        return f"image tag ':{tag}' is floating and may drift"
    return None


class TemplateError(Exception):
    """A template file that must not be served or dispatched."""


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

    @property
    def required(self) -> bool:
        return self.default is None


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
class JobTemplate:
    name: str
    description: str
    image: str
    command: str
    parameters: list[TemplateParameter] = field(default_factory=list)
    volumes: list[VolumeMount] = field(default_factory=list)
    ports: list[PortMapping] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    gpu: dict = field(default_factory=dict)   # min_vram_gib, recommended_types
    # "" (default) = docker bridge. "host" = share the instance's network
    # namespace — needed by jobs that CALL a server another job publishes on
    # the host's loopback (e.g. llm-synthesize -> vllm-serve on 127.0.0.1).
    # Safe under the hard rule: host networking lets a container dial
    # loopback, it does not create any new listener.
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

    @property
    def is_server(self) -> bool:
        return self.role == "server"

    def to_api(self) -> dict:
        return {
            "name": self.name,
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


def parse_template(text: str, source: str = "<inline>", *,
                   author_role: str | None = None) -> JobTemplate:
    """Validate one template's YAML and build its JobTemplate.

    author_role is the role of whoever is SAVING this text right now: the
    request's role for the Jobs page and the MCP tool, AUTOPILOT_AUTHOR for
    a template an Autopilot brain wrote. It decides one thing: only
    SECRET_ENV_AUTHOR_ROLE may save a template that declares secret_env.

    None means nobody is saving: the text is a file read from disk or a
    spec frozen in a run capsule. Those are not re-judged. A file in the
    custom-templates directory got there through a save that passed this
    check, or was put there by someone who can already read .env beside
    it; a capsule freezes a template that was already loaded.
    """
    raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise TemplateError(f"{source}: not a YAML mapping")

    for required_field in ("name", "description", "image", "command"):
        if not raw.get(required_field):
            raise TemplateError(f"{source}: missing required field '{required_field}'")
    name = str(raw["name"])

    parameters = []
    for p in raw.get("parameters") or []:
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
            arg_allowlist=tuple(str(f) for f in allowlist),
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
    if network not in ("", "host"):
        raise TemplateError(
            f"template '{name}': network must be omitted or 'host', "
            f"got '{network}'"
        )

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
    if network == "host" and ports:
        raise TemplateError(
            f"template '{name}': 'ports' and 'network: host' are mutually "
            f"exclusive (host networking has no port mappings)"
        )

    role = raw.get("role")
    if role is None:
        role = "server" if ports else "batch"
    role = str(role)
    if role not in TEMPLATE_ROLES:
        raise TemplateError(
            f"template '{name}': role must be one of "
            f"{', '.join(TEMPLATE_ROLES)}, got '{role}'")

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

    return JobTemplate(
        name=name, description=str(raw["description"]), image=image,
        command=command, parameters=parameters, volumes=volumes, ports=ports,
        env=env, gpu=gpu, network=network, user=user, entrypoint=entrypoint,
        warnings=warnings, role=role,
        secret_env=tuple(dict.fromkeys(secret_env)),
    )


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
    """
    problems = []
    flag_params = [p.name for p in template.parameters if p.arg_allowlist]
    for p in template.parameters:
        if p.type != "string":
            continue
        value = str(values.get(p.name) or "")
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


def resolve_ports(template: JobTemplate,
                  parameters: dict) -> list[tuple[int, int]]:
    """(host, container) pairs this task publishes on 127.0.0.1, with every
    placeholder resolved from the task's (coerced) parameters. Raises
    ValueError naming the bad parameter."""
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
        return resolve_ports(
            template, effective_parameters(template, parameters))[0][0]
    except ValueError:
        return None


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
            template = parse_template(path.read_text(), source=path.name)
            if template.name in templates:
                raise TemplateError(
                    f"duplicate template name '{template.name}' in {path.name}"
                )
            for w in template.warnings:
                floating.append(template.name)
                logger.debug("template '%s': %s", template.name, w)
            templates[template.name] = template
        except (TemplateError, yaml.YAMLError) as exc:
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
