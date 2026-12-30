"""Pure: links to Hugging Face, as people copy them from its pages (Phase 511).

What runs a model asks for its name, "Qwen/Qwen3-8B". Whoever has the page open copies
the link instead, and vLLM, SGLang and llama.cpp all end at their start with one: after
the machine for them was launched. So a link is refused before that, with the name to
write. The pages write the name themselves (dashboard/lib/modelName.ts)."""
from __future__ import annotations

from urllib.parse import unquote, urlsplit

HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
# What stands where a model's owner does, in links to something else.
NOT_MODELS = ("blog", "collections", "datasets", "docs", "models", "papers", "spaces")


def hub_path(text: str) -> list[str] | None:
    """The parts of the path of a link to the Hub. None: it is no such link."""
    value = (text or "").strip()
    try:
        link = urlsplit(value if "://" in value else f"https://{value}")
        if link.hostname not in HOSTS:
            return None
    except ValueError:          # "https://[": no address at all
        return None
    return unquote(link.path).strip("/").split("/")


def not_a_name(value) -> str | None:
    """Why this link cannot stand for a model's name, to be read behind "parameter
    'model_id'", with what to write instead. None: it is no link."""
    text = str(value or "").strip()
    path = hub_path(text)
    if path is None or len(path) < 2 or path[0] in NOT_MODELS:
        if path is None and not text.startswith(("https://", "http://")):
            return None
        if path is not None and len(path) < 2 and "://" not in text:
            return None         # "hf.co/x" can be a name as well
        return ("is a link, and not one to a model. This takes the model's name on "
                "Hugging Face, owner/name")
    owner, repo, kind, branch, *_ = [*path, "", ""]
    name = f"{owner}/{repo}"
    if kind in ("blob", "resolve", "tree") and branch not in ("", "main"):
        return (f"is a link to the branch {branch!r} of a model. Write its name, {name}: "
                f"that loads the branch main (vllm-serve has `revision` for another one)")
    if path[-1].endswith(".gguf"):
        return (f"is a link to one file. Write the name of its model, and behind it the "
                f"quantization that the file's name has, for example {name}:Q4_K_M")
    return f"is a link, and this takes the model's name. Write {name}"
