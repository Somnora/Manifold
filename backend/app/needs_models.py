"""The models that a job loads from HuggingFace, and whether it would get them. For the
dispatcher right before it sends the job (Phase 314), and for whoever queues one that
gets a machine only for itself (Phase 655)."""

import fnmatch

from . import serving
from .hf_lookup import split_model_ref
from .templates import PERSISTENT_TOKEN, JobTemplate

HUGGINGFACE_CACHE = "/cache/huggingface"


def kept_in(template: JobTemplate) -> list[str]:
    """Where this job's containers keep what they download, below the root of the
    filesystem."""
    return [volume.host.removeprefix(PERSISTENT_TOKEN).strip("/")
            for volume in template.volumes
            if volume.host.startswith(f"{PERSISTENT_TOKEN}/cache/")]


def named(template: JobTemplate, parameters: dict) -> list[str]:
    """What the job's own fields name. A training's config names one as well."""
    refs = []
    if any(f"/{folder}".endswith(HUGGINGFACE_CACHE) for folder in kept_in(template)):
        refs.append(parameters.get("base_model"))
        refs += [value for p in template.parameters if p.or_repo
                 and "/" in (value := str(parameters.get(p.name) or ""))]
    if "HF_TOKEN" in template.secret_env:
        refs += [serving.task_source_model({"parameters": parameters}),
                 parameters.get("speculative_model")]
    return [str(ref) for ref in refs if ref]


async def why_refused(lookup, template: JobTemplate, ref: str, token: str) -> str | None:
    """Why the job would not get this model: HuggingFace has none of that name or keeps
    it from our token, or the job is not given that token. A model that is on the
    filesystem already is loaded all the same, so look there before this counts.
    `lookup(ref, token)` is hf_lookup.inspect_model, which may raise."""
    if not ref or ref.startswith("/"):
        return None
    given = "HF_TOKEN" in template.secret_env
    meta = await lookup(ref, token if given else "")
    refused = meta.get("refused")
    if refused and not given:
        if token:
            refused = (await lookup(ref, token)).get("refused")
        if meta.get("gated") or not refused:
            refused = (f"{refused or f'{ref} needs a HuggingFace token'}. {template.name} is "
                       f"not given your token; a copy of it with secret_env: [HF_TOKEN] is")
    return refused


def among(names: list[str], ref: str) -> bool:
    """Whether one of these files, named from a folder of `kept_in`, belongs to the
    model, or is a token of the folder's own: what needs_files.cached_command asks a
    machine."""
    model = "*" + split_model_ref(ref)[0].lower().replace("/", "*") + "*"
    return any(name == "token" or any(fnmatch.fnmatchcase(part, model)
                                      for part in name.lower().split("/")[:3])
               for name in names)
