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
    arg_allowlist: tuple[str, ...] = ()

    @property
    def required(self) -> bool:
        return self.default is None


@dataclass
class VolumeMount:
    host: str
    container: str
    read_only: bool = False


@dataclass
class PortMapping:
    host: int          # always bound to 127.0.0.1 by the dispatcher
    container: int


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
                {"host": v.host, "container": v.container, "read_only": v.read_only}
                for v in self.volumes
            ],
            "env": self.env,
            "gpu": self.gpu,
        }


def _validate_mount(host: str, template_name: str) -> None:
    ok = host.startswith(EPHEMERAL_ROOT) or host.startswith(PERSISTENT_TOKEN)
    if not ok:
        raise TemplateError(
            f"template '{template_name}': illegal mount '{host}'. Host paths "
            f"must live under {EPHEMERAL_ROOT} (scratch) or {PERSISTENT_TOKEN} "
            f"(persistent filesystem); nothing else on the instance may be "
            f"mounted into a job container."
        )


def parse_template(text: str, source: str = "<inline>") -> JobTemplate:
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
        volumes.append(VolumeMount(
            host=str(host), container=str(container),
            read_only=bool(v.get("read_only", False)),
        ))

    ports = []
    for pm in raw.get("ports") or []:
        ports.append(PortMapping(host=int(pm["host"]), container=int(pm["container"])))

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

    image = str(raw["image"])
    warnings = []
    drift = floating_tag_warning(image)
    if drift:
        warnings.append(drift)

    return JobTemplate(
        name=name, description=str(raw["description"]), image=image,
        command=command, parameters=parameters, volumes=volumes, ports=ports,
        env=env, gpu=gpu, network=network, user=user, entrypoint=entrypoint,
        warnings=warnings,
    )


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
    
    command = template.command
    for name, value in parameters.items():
        command = command.replace("{{" + name + "}}", shlex.quote(str(value)))
    rendered_dict["command"] = command
    
    if template.volumes:
        volumes = []
        for volume in template.volumes:
            host = volume.host.replace(PERSISTENT_TOKEN, persistent_root)
            for name, value in parameters.items():
                host = host.replace("{{" + name + "}}", str(value))
            v = {"host": host, "container": volume.container}
            if volume.read_only:
                v["read_only"] = True
            volumes.append(v)
        rendered_dict["volumes"] = volumes
        
    if template.ports:
        rendered_dict["ports"] = [{"host": p.host, "container": p.container} for p in template.ports]
        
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
