"""Runtime LoRA adapters: the rules for what may be loaded (Phase 116).

Pure: no I/O. The transport is ModelClient.load_lora_adapter; the routes
(POST /instances/{id}/loras/load and /unload) and the subagent engine both
come through these checks first, so there is one definition of "a name the
gateway will route to" and "a path a model server may be told to read".

Why a jail at all: lora_path is handed to a model server running as root
in a container on the instance, which will open whatever it is given. The
two roots below are where Manifold's own jobs write adapters and models
(axolotl-finetune to /data/outputs, lora-merge to /data/models), and both
are mounted read-only into the serving containers. Anything else on the
box is none of a LoRA load's business.
"""

from __future__ import annotations

import posixpath
import re

LORA_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]{1,64}$")

# Paths as the SERVING CONTAINER sees them.
LORA_ROOTS = ("/data/outputs", "/data/models")

# Which runtime-LoRA dialect a bundled serving template speaks. A template
# that is not here cannot load adapters while running.
TEMPLATE_ENGINES = {
    "vllm-serve": "vllm",
    "sglang-serve": "sglang",
}


class LoraError(ValueError):
    """The adapter name or path is not one Manifold will act on."""


def validate_lora_name(name) -> str:
    """The adapter's name: what a client later puts in `model` to route to
    it, so it has to be safe in a URL, a log line and a model list."""
    if not isinstance(name, str) or not LORA_NAME_RE.fullmatch(name):
        raise LoraError(
            "lora_name must be 1-64 characters from letters, digits, '.', "
            "'_' and '-'")
    return name


def confine_lora_path(path) -> str:
    """The normalised adapter path, or LoraError when it is not strictly
    inside one of LORA_ROOTS.

    Rejected outright rather than cleaned up: a relative path, any '..'
    segment (even one that would normalise back inside), a NUL or newline,
    and the roots themselves (an adapter is a directory or file UNDER a
    root). The check is on the path as written; a symlink on the instance
    is the instance's business, and the serving container only has these
    two trees mounted anyway.
    """
    if not isinstance(path, str) or not path:
        raise LoraError("lora_path is required")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise LoraError("lora_path contains a control character")
    if not path.startswith("/"):
        raise LoraError(
            "lora_path must be an absolute path on the instance, inside "
            + " or ".join(root + "/" for root in LORA_ROOTS))
    if ".." in path.split("/"):
        raise LoraError("lora_path must not contain '..'")
    normal = posixpath.normpath(path)
    for root in LORA_ROOTS:
        if normal.startswith(root + "/"):
            return normal
    raise LoraError(
        "lora_path must be inside "
        + " or ".join(root + "/" for root in LORA_ROOTS)
        + f" (got {path!r})")


def path_for_this_load(path: str, now_ms: int) -> str:
    """`path` for vLLM, spelled as in no load before it (Phase 333).

    vLLM keeps what it computed for a prompt under the adapter's name and
    path, and unloading the adapter does not clear that. An adapter that was
    trained again has both unchanged, so a prompt asked before would go on
    from the old adapter's numbers. The time of the load is therefore added
    in slashes and dots, which name the same folder: "/" is a 0, "/." a 1.
    """
    return path + "".join("/." if bit == "1" else "/"
                          for bit in format(now_ms, "b"))


def engine_for_template(template_name: str | None) -> str | None:
    """'vllm' / 'sglang' for a template that can load adapters at runtime,
    None for one that cannot (llamacpp-serve, a batch job) or that
    Manifold does not know (a registered endpoint: the caller must try)."""
    return TEMPLATE_ENGINES.get(template_name or "")


def takes_loras(template_name: str | None, parameters: dict | None) -> bool | None:
    """Whether a server started from this template takes adapters while it
    runs. None: Manifold did not start it, or does not know the template."""
    if template_name == "llamacpp-serve":
        return False
    if engine_for_template(template_name) is None or parameters is None:
        return None
    # As the templates read it (`on` in vllm-serve.yaml).
    value = str(parameters.get("enable_lora", False)).strip().lower()
    return value in ("true", "1", "yes")


def upstream_model_name(engine: str | None, base: str, adapter: str) -> str:
    """What to put in `model` so the server applies `adapter`.

    vLLM routes on the adapter's own name. SGLang's OpenAI routes take
    "<base>:<adapter>" and treat a bare adapter name as an unknown model.
    """
    if engine == "sglang":
        return f"{base}:{adapter}"
    return adapter
