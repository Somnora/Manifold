"""Exact model size from the HuggingFace API, for the model-fit preflight.

The name-parse heuristic in estimates.py covers models that state their
size ("Qwen3-8B"), but misses renamed forks and gated repos. The HF model
API reports the exact parameter count and dtype breakdown for any repo the
caller can see - including gated ones when HF_TOKEN (in .env) has accepted
the license.

Strictly advisory and fail-open: any error returns None and the caller
falls back to the name parse. A preflight must never become a wall."""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import re
import time
from typing import Any, Awaitable, Callable

import httpx

from .mistral_params import as_config

logger = logging.getLogger("manifold.hf")

# Bytes per parameter by HF dtype name. F32 intentionally included: some
# repos really do ship fp32 weights and the whole point is honesty.
_DTYPE_BYTES = {
    "F64": 8.0, "F32": 4.0, "BF16": 2.0, "F16": 2.0,
    "I8": 1.0, "U8": 1.0, "F8_E4M3": 1.0, "F8_E5M2": 1.0,
    "I4": 0.5, "U4": 0.5, "F4": 0.5,
    # Phase 115; MXFP4 scales are F8_E8M0.
    "I64": 8.0, "U64": 8.0, "I32": 4.0, "U32": 4.0, "I16": 2.0,
    "U16": 2.0, "BOOL": 1.0, "F8_E8M0": 1.0,
}


# Types that hold several packed parameters per element (AWQ and GPTQ in I32,
# bitsandbytes and MXFP4 in U8). HuggingFace counts the parameters, not the
# elements, so count x size is up to eight times the real size (Phase 221).
_MAY_BE_PACKED = frozenset({"I32", "U32", "U8"})


def _revision(api: dict) -> str:
    """The commit that `api` describes, for reading its files."""
    sha = api.get("sha")
    return sha if isinstance(sha, str) and _SHA_RE.match(sha) else "main"


def _stated_bytes(api: dict) -> int | None:
    """The size of the weights as HuggingFace states it: of the files that the
    repo's index names, or of model.safetensors when it has none."""
    size = (api.get("safetensors") or {}).get("totalFileSize")
    return size if type(size) is int and size > 0 else None


def _weight_files(api: dict) -> dict[str, int | None]:
    """The .safetensors in the repo's first folder with their sizes. Those in
    other folders are copies or draft models."""
    return {name: sibling.get("size") for sibling in api.get("siblings") or []
            if (name := str(sibling.get("rfilename") or "")).endswith(".safetensors")
            and "/" not in name}


def _has_index(api: dict) -> bool:
    return any(sibling.get("rfilename") == INDEX_FILE
               for sibling in api.get("siblings") or [])


def _index_decides(api: dict) -> bool:
    """Whether only the index says which files are loaded: vLLM takes those it
    names, and HuggingFace states the size of model.safetensors alone when
    there is one. The others can be the rest of the model or a copy of it."""
    files = _weight_files(api)
    return ("model.safetensors" in files and len(files) > 1 and _has_index(api)
            and not any(name.startswith("consolidated") for name in files))


async def _read_index(fetch: Fetch, base: str, repo: str, api: dict,
                      headers: dict) -> None:
    """Put the files that the index names into `api`, where it decides."""
    if not _index_decides(api):
        return
    try:
        status, index = await fetch(
            f"{base}/{repo}/resolve/{_revision(api)}/{INDEX_FILE}", headers)
        if status < 400:
            api["indexed_files"] = sorted(set(index["weight_map"].values()))
    except Exception:   # noqa: BLE001 - the size is unknown then
        logger.debug("index of %s not read", repo, exc_info=True)


def _has_python(api: dict) -> bool:
    """Whether Python lies in the repo's first folder."""
    return any(str(sibling.get("rfilename") or "").endswith(".py")
               and "/" not in sibling["rfilename"]
               for sibling in api.get("siblings") or [])


def _has_file(api: dict, name: str) -> bool:
    return any(sibling.get("rfilename") == name for sibling in api.get("siblings") or [])


def _is_gguf(names: list[str]) -> bool:
    """Whether the model in a repo with these files is there for llama.cpp only.

    vLLM and SGLang read a config beside the safetensors. Without one those are a
    LoRA, a voice, a copy in a folder: 35 of the 400 most downloaded GGUF repos
    hold such files (Phase 394)."""
    loads = (any(name.endswith(".safetensors") for name in names)
             and ("config.json" in names or "params.json" in names))
    return not loads and any(name.lower().endswith(".gguf") for name in names)


def _repo_form(names: list[str]) -> str:
    """What an engine finds in a repo with these files. vLLM and SGLang read
    config.json first, or Mistral's params.json, and stop without one (Phase 396)."""
    if _is_gguf(names):
        return "gguf"
    if "config.json" in names or "params.json" in names:
        return "model"
    return ("diffusers" if "model_index.json" in names else
            "adapter" if "adapter_config.json" in names else "no config")


_DRAFTS = re.compile(r"(?i)draft|d-?spark|dspine|d-?flash|eagle|medusa|speculator|mtp|"
                     r"assistant(model|forcausallm)|xpress|dfly")
_SCORES = ("Classification", "ClassificationModel", "RewardModel", "ForRewardModeling")
_EMBEDS = ("feature-extraction", "sentence-similarity")
# Architectures whose name says that they give neither text nor a vector of one:
# DetrForObjectDetection, Wav2Vec2ForCTC, ChronosBoltModelForForecasting (Phase 400).
DOES_SOMETHING_ELSE = re.compile(
    r"For(\w*(Image|Video|Audio|Speech|AudioFrame)Classification|\w*Detection|"
    r"\w*Segmentation|DepthEstimation|PoseEstimation|ImageMatting|CTC|RNNT|TDT|TTS|"
    r"\w*Forecasting|Prediction|QuestionAnswering|MultipleChoice|PreTraining)$")
_ENCODERS = ("bert", "gemma-embedding", "llama-embed", "t5encoder")     # parts of llama.cpp's names


def _gives(repo: str, api: dict, names: list[str], architecture: str) -> str | None:
    """What comes out of the model: "text", "embeddings", "scores" (a classifier, a
    reranker) or "drafts" (it only speeds up another model). None when nothing says.

    vLLM decides it the same way: a modules.json, the file of the
    sentence-transformers library, means embeddings, and so does the name of the
    architecture (Phase 397)."""
    task = api.get("pipeline_tag")
    if _is_gguf(names):
        kind = str((api.get("gguf") or {}).get("architecture") or "")
        models = [group["files"][0] for group in _group_gguf(api["siblings"])]
        if _DRAFTS.search(kind) and all(_DRAFTS.search(name) for name in models):
            return "drafts"
        if task == "text-ranking" or "rerank" in repo.lower():
            return "scores"
        if (task in _EMBEDS or any(part in kind for part in _ENCODERS)
                or "embed" in repo.lower()):
            return "embeddings"
        return "text" if kind else None
    if DOES_SOMETHING_ELSE.search(architecture):
        return None
    if _DRAFTS.search(architecture) and not architecture.endswith("ConditionalGeneration"):
        return "drafts"
    if "config.json" not in names and repo.lower().endswith("-eagle"):
        return "drafts"         # Mistral's: only the name says it, as SGLang goes by it
    if task == "text-ranking" or architecture.endswith(_SCORES):
        return "scores"
    if ("modules.json" in names or (task in _EMBEDS and architecture.endswith("Model"))
            or architecture.endswith("ForMaskedLM")):
        return "embeddings"
    return "text" if architecture else None


async def _read_text_limit(fetch: Fetch, base: str, repo: str, api: dict,
                           headers: dict) -> None:
    """Put the longest text of a sentence-transformers model into `api`. It can be
    shorter than the config says, and vLLM goes by it."""
    name = "sentence_bert_config.json"
    if not any(s.get("rfilename") == name for s in api.get("siblings") or []):
        return
    try:
        status, said = await fetch(
            f"{base}/{repo}/resolve/{_revision(api)}/{name}", headers)
        if status < 400:
            api["text_limit"] = int(said["max_seq_length"])
    except Exception:   # noqa: BLE001 - the config's own limit is shown then
        logger.debug("%s of %s not read", name, repo, exc_info=True)


def _published_bytes(api: dict) -> int | None:
    """The size of the weight files that vLLM loads (Phase 383): Mistral's
    consolidated ones where there are any, else those that the index names, and
    without an index all of them. None when we cannot tell."""
    stated, files = _stated_bytes(api), _weight_files(api)
    if _index_decides(api):
        if not api.get("indexed_files"):
            return None
        loaded = [files.get(name) for name in api["indexed_files"]]
        stated = None                       # of model.safetensors alone
    else:
        loaded = [size for name, size in files.items()
                  if name.startswith("consolidated")]
        if not loaded and not (stated and _has_index(api)):
            loaded = list(files.values())
    if not loaded or any(type(size) is not int for size in loaded):
        return stated
    return max(sum(loaded), stated or 0) or None


async def lookup_weights_gb(model_id: str, token: str = "") -> dict | None:
    """Exact weight footprint for an HF repo, or None (unknown/unreachable).

    Returns {"params_b", "weights_gb", "gated"} on success; params_b is None
    when HuggingFace did not count all of them. `gated` is True
    when the repo needs a license acceptance - useful for the note when the
    lookup succeeds via token but a later download on the instance would
    still need HF_TOKEN in the job environment."""
    if not _REPO_ID_RE.match(model_id or "") or ".." in model_id:
        return None          # a path on the machine or a bare name is asked nowhere
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        status, data = await _httpx_fetch(
            f"{HF_BASE}/api/models/{model_id}?blobs=true", headers)
        if status >= 400 or not isinstance(data, dict):
            return None      # missing, private without token, rate-limited
        if _is_gguf([str(s.get("rfilename") or "") for s in data.get("siblings") or []]):
            return None      # the quant decides, and what is stated is not the model
        await _read_index(_httpx_fetch, HF_BASE, model_id, data, headers)
    except Exception:
        logger.debug("HF lookup for %s failed", model_id, exc_info=True)
        return None
    st = data.get("safetensors") or {}
    per_dtype = st.get("parameters") or {}
    total = st.get("total")
    stated, bytes_total = _stated_bytes(data), _published_bytes(data)
    if bytes_total is None:
        if _index_decides(data):
            return None      # we could not read which files are loaded
        if not total or not isinstance(per_dtype, dict):
            return None      # no safetensors metadata (e.g. GGUF-only repo)
        if _MAY_BE_PACKED & {str(dtype).upper() for dtype in per_dtype}:
            return None      # several times too much is worse than unknown
        try:
            bytes_total = sum(
                _DTYPE_BYTES.get(str(dtype).upper(), 2.0) * int(count)
                for dtype, count in per_dtype.items())
        except (TypeError, ValueError):
            return None
    if stated and bytes_total > 1.05 * stated:
        total = None         # counted in some of the files only
    return {
        "params_b": round(total / 1e9, 2) if total else None,
        "weights_gb": round(bytes_total / 1e9, 1),
        "gated": bool(data.get("gated")),
    }


# -- full model inspection (Phase 115) ----------------------------------------
#
# lookup_weights_gb above answers ONE question (how big are the weights) for
# the model-fit preflight, and stays exactly as it was. The serving compiler
# needs the rest: the attention geometry that sizes the KV cache, the
# expert count that decides expert parallelism, the quantization scheme,
# whether the repo is GGUF, and the commit sha that pins what was planned.
#
# Every field is read or None. Where a value is DERIVED rather than read
# (head_dim from hidden_size / heads, the transformers rule when a config
# omits it), the rule is written into `derived` so no number arrives
# without its provenance. A miss is never filled with a plausible default:
# the compiler decides what an unknown means, and says so.


HF_BASE = "https://huggingface.co"
INSPECT_TTL_SECONDS = 600.0          # metadata barely moves in ten minutes
INSPECT_FAILURE_TTL_SECONDS = 60.0   # an outage or rate limit heals faster
INSPECT_REFUSED_TTL_SECONDS = 10.0   # whoever accepts a license tries again at once
_CACHE_MAX_ENTRIES = 256

# owner/name, both [A-Za-z0-9._-], checked BEFORE the id goes into a URL
# path: "a/../../x" or "a/b?c=d" must never become a request.
_REPO_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
INDEX_FILE = "model.safetensors.index.json"
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Quantization schemes whose safetensors store several parameters per
# element (int4 packed into I32, fp4 packed into U8). HuggingFace has counted
# them both ways: by element, which is too few parameters, and since some time
# in 2026 by parameter, which is too many bytes. The file size tells which.
_PACKED_METHODS = frozenset({"awq", "gptq", "bnb-4bit", "mxfp4", "mxfp6", "nvfp4",
                             "int4", "int4-fp8", "mixed"})

_GGUF_QUANT_RE = re.compile(
    r"(?:^|[-_./])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)"
    r"|Q[2-8]_K(?:_(?:S|M|L|XL))?|P?T?Q[1-8]_[01]"
    r"|MXFP4(?:_MOE)?|NVFP4|BF16|F16|F32))(?=[-_.]|$)", re.I)
_GGUF_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}(?=\.gguf$)", re.I)
# Files beside a model that llama.cpp never takes for the model (Phase 393): what
# it drafts tokens with, and what a quantizer measured. Written as in its
# common/download.cpp, small letters only: a model with the draft part inside is
# called ...-MTP-Q4_K_M.gguf. scripts/check-engine-names.py compares them.
GGUF_HELPERS = ("mmproj", "mtp-", "dflash-", "eagle3-", "dspark-", "imatrix")
# The quant it takes when none is named; then the first file.
GGUF_DEFAULT_TAGS = ("Q4_K_M", "Q4_K", "Q8_0")

METADATA_FIELDS = (
    "params_b", "weights_gb", "gated", "architectures", "model_type",
    "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "head_dim", "hidden_size", "max_position_embeddings",
    "num_local_experts", "num_experts_per_tok", "quantization_config",
    "is_gguf", "gguf_files", "hf_commit_sha",
)


def split_model_ref(model_ref: str) -> tuple[str, str | None]:
    """("owner/repo", "Q4_K_M") from llama.cpp's "owner/repo:Q4_K_M" form.
    The quant is None when absent; local paths pass through untouched."""
    ref = (model_ref or "").strip()
    if ref.startswith("/") or ":" not in ref:
        return ref, None
    repo, _, quant = ref.rpartition(":")
    return repo, (quant.strip() or None)


def gguf_of_tag(entries: list[dict], tag: str | None) -> dict | None:
    """The one of these gguf_files that llama-server loads for owner/repo:TAG, or
    for owner/repo without a tag: the first by name that has the tag in its path."""
    in_order = sorted(entries, key=_first_file)
    for wanted in ((tag,) if tag else GGUF_DEFAULT_TAGS):
        if found := _first_with(in_order, wanted):
            return found
    return in_order[0] if in_order and not tag else None


def _first_file(entry: dict) -> str:
    return entry["files"][0]


def _first_with(in_order: list[dict], tag: str) -> dict | None:
    has_it = re.compile(rf"(?:^|[-./]){re.escape(tag)}[-.]", re.I)
    return next((entry for entry in in_order if has_it.search(_first_file(entry))), None)


def gguf_load_gb(entry: dict) -> float | None:
    """What llama-server loads for one of the gguf_files, with the vision part
    that it takes by itself; None when a size is not known."""
    sizes = [entry["size_gb"]]
    if entry.get("projector"):
        sizes.append(entry["projector"]["size_gb"])
    return None if None in sizes else round(sum(sizes), 2)


def least_download_gb(meta: dict, model_ref: str) -> float | None:
    """What a server downloads of this model at least; None when nobody can
    tell."""
    quant = split_model_ref(model_ref)[1]
    loaded = gguf_of_tag(meta.get("gguf_files") or [], quant)
    sizes = [gguf_load_gb(loaded)] if loaded else []
    if not quant and not meta.get("is_gguf"):
        sizes.append(meta.get("weights_gb"))
    return min(sizes) if sizes and None not in sizes else None


_TAG = re.compile(r"\{[%{#]")
_STRING_OR_END = re.compile(
    r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|[%}]\}""", re.DOTALL)
_TOOLS = re.compile(r"(?<![.\w])tools\b")


def _code_in(template: str) -> str:
    """What stands in the tags of a Jinja template, without strings and comments."""
    code, at = [], 0
    while tag := _TAG.search(template, at):
        at = tag.end()
        if tag.group() == "{#":
            at = template.find("#}", at)
            if at < 0:
                break
            continue
        while part := _STRING_OR_END.search(template, at):
            code.append(template[at:part.start()])
            at = part.end()
            if part.group() in ("%}", "}}"):
                break
        else:
            break
    return " ".join(code)


def _chat_template(api: dict) -> str | None:
    """The model's chat template, which HuggingFace sends along with its page."""
    config = api.get("config") if isinstance(api.get("config"), dict) else {}
    tokenizer = config.get("tokenizer_config")
    template = config.get("chat_template_jinja") or (
        tokenizer.get("chat_template") if isinstance(tokenizer, dict) else None)
    if isinstance(template, list):              # one for tools and one for the rest
        template = "".join(str(one.get("template") or "") for one in template
                           if isinstance(one, dict))
    return template if isinstance(template, str) and template else None


def _template_shows_tools(template: str | None) -> bool | None:
    """Whether the chat template tells the model which tools a request offers
    (Phase 388). None when we have none."""
    return bool(_TOOLS.search(_code_in(template))) if template else None


# What `lora-merge` puts in front of the template of a student that was trained on
# answers without a thought (Phase 668).
_NO_THOUGHTS = re.compile(
    r"\s*(?:\{#.*?#\}\s*)?\{%-?\s*set enable_thinking = false\s*-?%\}",
    re.DOTALL)


# The switch in a chat template that decides whether the model thinks before it
# answers. `llama-server --reasoning off` turns this one, and no other (Phase 669).
THINKING_SWITCH = "enable_thinking"


# How a model writes a tool call, by what stands in its chat template then: in
# the example that it gives the model, or where it writes down earlier calls
# (Phase 391). The first form whose signs are all there counts.
_CALL_FORMS = tuple(
    (form, tuple(re.compile(sign) for sign in signs)) for form, *signs in (
        ("kimi_k2", r"<\|tool_calls_section_begin\|>"),
        ("harmony", r"<\|channel\|>commentary", r"to=|functions\."),
        ("hy_v3", r"<tool_sep>", r"<arg_key>"),
        ("glm", r"<tool_call>", r"<arg_key>", r"<arg_value>"),
        ("qwen3_coder", r"<tool_call>", r"<function=", r"<parameter="),
        ("minicpm5", r"<function name=", r"<param name="),
        ("mistral", r"\[TOOL_CALLS\]"),
        ("lfm2", r"<\|tool_call_start\|>"),
        ("gemma4", r"<\|tool_call>call:"),
        ("nemotron", r"<TOOLCALL>"),
        ("granite", r"<\|tool_call\|>", r"JSON list"),
        # <tool_call> with a list of calls, or with one: {"name": ...}. Between
        # them stand line breaks, and the quotes of the template's own strings.
        ("xlam", r"<tool_call>(?:\\n|\s)*\["),
        ("hermes", r"""<tool_call>(?:\\n|[\s'"+~{}-]){0,40}?\{\s*["']name["']\s*:"""),
    ))
_COMMENT = re.compile(r"\{#.*?#\}", re.DOTALL)


def _template_call_form(template: str | None) -> str | None:
    """The form in which the chat template writes a tool call, by the name of
    the parser or the family that is known for it. None when we have no template
    or do not know its form."""
    text = _COMMENT.sub("", template or "").replace('\\"', '"').replace("\\'", "'")
    return next((form for form, signs in _CALL_FORMS
                 if all(sign.search(text) for sign in signs)), None)


def empty_metadata(model_id: str, source: str, *,
                   error: str | None = None) -> dict:
    """The full key set with nothing known. `reachable` says whether any
    metadata was actually read; `error` says why not. `refused` says why a
    server with our token cannot download this model: None while nobody said
    so, an unreachable HuggingFace included (Phase 314)."""
    return {
        "model_id": model_id,
        "source": source,
        "reachable": False,
        "error": error,
        "refused": None,
        "params_b": None,
        "weights_gb": None,
        "weights_basis": None,
        "gated": None,
        "architectures": None,
        "model_type": None,
        "num_hidden_layers": None,
        "num_attention_heads": None,
        "num_key_value_heads": None,
        "head_dim": None,
        "hidden_size": None,
        "max_position_embeddings": None,
        "reads_at_most": None,        # tokens, as the servers count: _reads_at_most
        "num_local_experts": None,
        "num_experts_per_tok": None,
        "kv_lora_rank": None,
        "qk_rope_head_dim": None,
        "sliding_window": None,
        "kv_layers": None,
        "kv_caches": None,
        "ngram_tables_gb": None,
        "vision_keys": None,          # what is switched on in its vision_config
        "torch_dtype": None,
        "quantization_config": None,
        "is_gguf": None,
        "gguf_files": [],
        "gguf_architecture": None,    # llama.cpp's name for the kind; "": none in the file
        "task": None,                 # what it is for, in HuggingFace's words
        "repo_form": None,            # what an engine finds there: _repo_form
        "gives": None,                # text, embeddings, scores or drafts: _gives
        "hf_commit_sha": None,
        "custom_code": None,          # the repo brings Python for its model
        "custom_tokenizer": None,     # and for its tokenizer
        "template_shows_tools": None,  # the model gets to see a request's tools
        "template_call_form": None,    # and how it writes its calls
        "template_never_thinks": None,  # asks for answers without a thought, always
        "thinking_switch": None,        # whether it can be told not to think
        "config_available": False,
        "derived": [],
        "notes": [],
    }


def local_metadata(path: str) -> dict:
    """A model on a filesystem (/data/models/...) whose files nobody has read
    (own_models.py does, where it can): everything stays unknown, and says so."""
    meta = empty_metadata(path, "local")
    meta["is_gguf"] = path.lower().endswith(".gguf")
    meta["notes"].append(
        "a model on a filesystem whose files could not be read, so its size "
        "and architecture are unknown here")
    return meta


def _int_field(sources: list[dict], *keys: str) -> int | None:
    for src in sources:
        for key in keys:
            value = src.get(key)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, float) and value.is_integer():
                return int(value)
    return None


# Where vLLM looks for the longest text that a model reads.
_LENGTHS = ("max_position_embeddings", "n_positions", "max_seq_len", "seq_length",
            "model_max_length", "max_target_positions", "max_sequence_length",
            "max_seq_length", "seq_len")
# With these the length in the config is the final one; with any other kind of rope
# it is multiplied by its factor.
_LENGTH_IS_FINAL = ("su", "longrope", "llama3", "yarn", "deepseek_yarn",
                    "deepseek_llama_scaling", "proportional")


def _reads_at_most(sources: list[dict]) -> int | None:
    """How many tokens vLLM and SGLang take for this model; with more they do not
    start (Phase 403). None when the config does not say. Read on 2026-12-29 in vLLM
    0.36.0, _get_and_verify_max_len; SGLang 1.0.1 differs in rare configs only."""
    config = next((s for s in sources if _int_field([s], *_LENGTHS)), {})
    lengths = [n for key in _LENGTHS if (n := _int_field([config], key)) and n > 0]
    if not lengths:
        return None
    longest, factor = _int_field([config], "model_max_length") or min(lengths), 1.0
    rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
    if isinstance(rope, dict) and "gemma3" not in str(config.get("model_type")):
        for one in [rope, *(v for v in rope.values() if isinstance(v, dict))]:
            kind, by = one.get("rope_type") or one.get("type"), one.get("factor")
            if kind and kind not in _LENGTH_IS_FINAL and isinstance(by, (int, float)):
                factor = max(factor, float(by))
    return int(longest * factor)


def _mamba_state_bytes(sources: list[dict]) -> int | None:
    """What one Mamba layer keeps of a conversation, or None when the config
    does not give all the sizes. Nemotron and Granite name them differently."""
    for names in (("mamba_num_heads", "mamba_head_dim", "ssm_state_size",
                   "n_groups", "conv_kernel"),
                  ("mamba_n_heads", "mamba_d_head", "mamba_d_state",
                   "mamba_n_groups", "mamba_d_conv")):
        sizes = [_int_field(sources, name) for name in names]
        if all(sizes):
            heads, dim, state, groups, kernel = sizes
            # The state, and the last inputs of the convolution before it.
            # Both in float32: the second may be smaller, and is tiny.
            return 4 * (heads * dim * state
                        + (heads * dim + 2 * groups * state) * (kernel - 1))
    return None


# Nemotron's older configs have one letter for each layer.
_NEMOTRON_LETTERS = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}


def _layer_kinds(sources: list[dict], layers: int) -> list[str] | None:
    for key in ("layer_types", "layers_block_type"):
        for src in sources:
            if isinstance(src.get(key), list):
                return src[key]
    for src in sources:
        pattern = src.get("hybrid_override_pattern")
        if isinstance(pattern, str):
            return [_NEMOTRON_LETTERS.get(letter, letter) for letter in pattern]
        local = src.get("local_layer_ids")
        if isinstance(local, list):     # Inkling gives the windowed ones
            return ["sliding_attention" if i in local else "full_attention"
                    for i in range(layers)]
    interval = _int_field(sources, "full_attention_interval")
    if interval:                        # Qwen3-Next names no layer
        return ["linear_attention" if (i + 1) % interval else "full_attention"
                for i in range(layers)]
    return None


def _ngram_tables_gb(sources: list[dict], per_dtype: dict) -> float | None:
    """The size of the tables in which a model looks up what usually follows
    the last two or three tokens (Phase 382). They are a third of Qwen4-35B-A3B,
    and vLLM leaves them in the machine's ordinary memory. None without such
    tables, and when the config does not say how their numbers are stored."""
    for src in sources:
        layers = src.get("ple_layer_ids") or src.get("engram_layer_ids")
        if not isinstance(layers, list):
            continue
        rows, width = _int_field([src], "ngram_vocab_size_base"), \
            _int_field([src], "ple_embed_dim")
        if rows and width:                      # Qwen3.8-Flash-Next, Qwen4
            numbers = rows * width * len(layers)
        elif isinstance(src.get("engram_num_embeddings"), list):
            numbers = (sum(src["engram_num_embeddings"])        # DeepSeek V4.1
                       * (_int_field([src], "engram_head_dim") or 0))
        elif isinstance(src.get("engram_layer_head_vocab_sizes"), dict):
            heads = _int_field([src], "engram_n_head_per_ngram") or 1
            numbers = sum(                                      # Hy4-flash
                size for groups in src["engram_layer_head_vocab_sizes"].values()
                for group in groups for size in group) * (
                    _int_field([src], "engram_n_embed_per_ngram") or 0) // heads
        else:
            continue
        # The tables are one kind of number, so that kind has as many at least.
        sizes = [_DTYPE_BYTES[dtype] for dtype in ("F8_E4M3", "BF16")
                 if per_dtype.get(dtype, 0) >= numbers > 0]
        if src.get("engram_fp8_embedding") is False:
            sizes = [size for size in sizes if size == 2.0]
        return round(numbers * min(sizes) / 1e9, 2) if sizes else None
    return None


def _loop(sources: list[dict], layers: int) -> tuple[slice, int, int] | None:
    """(the layers that run more than once for each token, how often, and how
    many tokens the later runs keep: 0 for all of them). Every run has a cache
    of its own, in vLLM 0.36.0 and in SGLang (Phase 379). None without a loop,
    and when the config does not say what the runs keep (Dory 2, GLM-5.4)."""
    for src in sources:
        loop = src.get("loop_config")
        if isinstance(loop, dict):                          # Inkling 2 Mini
            start, end, runs = (_int_field([loop], key) for key in (
                "core_start", "core_end", "num_passes"))
            if start is not None and end and (runs or 0) > 1:
                return slice(start, end), runs, 0
        if src.get("recurrent_kv_cache_mode") == "per_loop":        # Dory 1
            start, count, runs = (_int_field([src], key) for key in (
                "n_input_layers", "n_recurrent_layers", "n_recurrent_loops"))
            if start is not None and count and (runs or 0) > 1:
                return slice(start, start + count), runs, 0
    runs = _int_field(sources, "num_loops") or 1            # Nanbeige 4.2
    if runs > 1:
        return slice(0, layers), runs, 0
    runs = _int_field(sources, "loop_num") or 1             # IQuest Coder Loop
    if runs > 1:
        return (slice(0, layers), runs,
                _int_field(sources, "loop_window_size") or 64)
    return None


def _kv_layers(sources: list[dict], layers: int | None) -> dict | None:
    """What the layers keep of a conversation, when they are not all alike
    (Phase 223): `full` layers keep every token, `windowed` ones only the
    last `window`, `state` ones a state of `state_bytes`, however long the
    conversation is. A layer that runs three times for each token counts three
    times. None when all are alike, and when one is of a kind that is not
    known here: the plan then counts every layer in full."""
    loop = _loop(sources, layers) if layers else None
    kinds = _layer_kinds(sources, layers) if layers else None
    if kinds is None and loop and loop[2]:
        kinds = ["full_attention"] * layers
    if kinds is None or len(kinds) < layers:
        return None
    kinds = kinds[:layers]              # what follows are helper layers
    window = _int_field(sources, "sliding_window", "sliding_window_size")
    if loop:
        looped, runs, window_of_later_runs = loop
        again = kinds[looped] * (runs - 1)
        if window_of_later_runs:
            again = ["sliding_attention"] * len(again)
            window = window_of_later_runs
        kinds = kinds + again
    mamba = _mamba_state_bytes(sources)
    if mamba:
        # These models list their MLP and expert layers too, which keep
        # nothing. Elsewhere such a name stays unknown: Dory 2 has it, and
        # does not say what its four runs keep (Phase 229). Dory 1 does.
        names = {"attention": "full", "full_attention": "full",
                 "mamba": "state", "linear_attention": "state",
                 "moe": "nothing", "mlp": "nothing"}
    else:
        names = {"full_attention": "full", "sliding_attention": "windowed",
                 "linear_attention": "state"}
        if loop:
            names["mlp"] = "nothing"
    kept = [names.get(kind) if isinstance(kind, str) else None
            for kind in kinds]
    full, windowed, state = (kept.count(what) for what in (
        "full", "windowed", "state"))
    if None in kept or full == len(kinds):
        return None
    if windowed and not window:
        return None
    state_bytes = 0
    if state:
        sizes = [_int_field(sources, f"linear_{name}") for name in (
            "num_value_heads", "key_head_dim", "value_head_dim")]
        if not mamba and not all(sizes):
            return None
        state_bytes = mamba or 4 * math.prod(sizes)     # kept in float32
    # Qwen4 looks up in an index which tokens matter. Its keys are kept
    # beside the cache of each full layer, one for a few tokens, in 16 bits.
    index_dim = _int_field(sources, "indexer_head_dim") or 0
    return {"full": full, "windowed": windowed, "state": state,
            "state_bytes": state_bytes,
            "window": window if windowed else None,
            # Inkling keeps the inputs of its short convolutions as well.
            "convolutions": bool(_int_field(sources, "sconv_kernel_size")),
            "index_bytes": (2 * index_dim
                            * (_int_field(sources, "indexer_kv_heads") or 1)
                            / (_int_field(sources, "indexer_compress_ratio")
                               or 1)),
            "index_dim": index_dim,
            # Gemma 4 gives its full layers other heads than the rest.
            "full_kv_heads": _int_field(sources, "num_global_key_value_heads"),
            "full_head_dim": _int_field(sources, "global_head_dim")}


def normalize_quantization(raw: Any) -> dict | None:
    """{"method", "quant_method", "bits"} from config.json's
    quantization_config, with the method folded onto the names the
    compiler reasons about (fp8, awq, gptq, mxfp4, nvfp4, bnb-4bit,
    bnb-8bit). An unrecognised scheme keeps its own name: truthful beats
    tidy. "fp8_kv" is there when the files ask for a KV cache in FP8 and vLLM does
    as they say: it reads that in NVIDIA's own files only (Phase 586). "embedding"
    when the list of quantized layers has the one that turns words into numbers."""
    if not isinstance(raw, dict):
        return None
    qm = str(raw.get("quant_method") or "").strip().lower()
    bits = raw.get("bits") if isinstance(raw.get("bits"), int) else None
    method = qm or "unknown"
    if qm in ("fp8", "fbgemm_fp8", "ptpc_fp8"):
        method = "fp8"
    elif qm in ("awq", "awq_marlin"):
        method = "awq"
    elif qm in ("gptq", "gptq_marlin"):
        method = "gptq"
    elif qm == "mxfp4":
        method = "mxfp4"
    elif qm in ("nvfp4", "modelopt_fp4"):
        method = "nvfp4"
    elif qm == "bitsandbytes":
        method = "bnb-4bit" if raw.get("load_in_4bit") else "bnb-8bit"
    elif qm == "modelopt":
        algo = str(raw.get("quant_algo") or "").upper()
        method = ("nvfp4" if "FP4" in algo else
                  "mixed" if "MIXED" in algo else       # NVIDIA's newer NVFP4 files
                  "fp8" if "FP8" in algo else "modelopt")
    elif qm == "compressed-tensors":
        fmt = str(raw.get("format") or "").lower()
        # What the GPU is asked for differs by format, and also when the inputs of
        # a layer are FP8 numbers beside packed 4-bit weights (Phase 598).
        groups = raw.get("config_groups")
        inputs = [group.get("input_activations") for group in groups.values()
                  if isinstance(group, dict)] if isinstance(groups, dict) else []
        method = next((name for name in ("nvfp4", "mxfp4", "mxfp6") if name in fmt), None) or (
            "fp8" if "float" in fmt else
            "compressed-tensors" if "pack" not in fmt else
            "int4-fp8" if any(isinstance(i, dict) and i.get("type") == "float" for i in inputs)
            else "int4")
    kv = raw.get("kv_cache_scheme") or raw.get("kv_cache_quant_algo")
    if isinstance(kv, dict):
        kv = "fp8" if kv.get("num_bits") == 8 and kv.get("type") == "float" else None
    fp8_kv = qm.startswith("modelopt") and str(kv).lower() == "fp8"
    layers = raw.get("quantized_layers")
    embedding = isinstance(layers, dict) and any(
        str(layer).endswith("embed_tokens") for layer in layers)
    return {"method": method, "quant_method": qm or None, "bits": bits,
            **({"fp8_kv": True} if fp8_kv else {}),
            **({"embedding": True} if embedding else {})}


def _group_gguf(siblings: list[dict]) -> list[dict]:
    """One entry per GGUF model, shards summed. A repo that offers a quant
    both as one file and in parts has two entries for it: added up, it was
    twice as large as it is. The files beside a model (GGUF_HELPERS) are left
    out: a plan took a draft of 0.24 GB for a model of 35 (Phase 393).

    `tag` is what makes llama-server load this one as owner/repo:TAG, None when
    it would load another; `projector` the vision part that it takes with it."""
    groups: dict[str, dict] = {}
    projectors: list[tuple[str, float | None]] = []
    for sib in siblings:
        name = str(sib.get("rfilename") or "")
        base = name.rsplit("/", 1)[-1]
        if not name.lower().endswith(".gguf"):
            continue
        if "mmproj" in base.lower():
            projectors.append((name, _size_gb(sib)))
            continue
        if any(word in base for word in GGUF_HELPERS):
            continue
        key = _GGUF_SHARD_RE.sub("-in-parts", name)
        m = None
        for m in _GGUF_QUANT_RE.finditer(name):
            pass                               # the LAST quant-shaped token
        quant = (m.group(1).upper() if m
                 else _GGUF_SHARD_RE.sub("", name).rsplit("/", 1)[-1])
        entry = groups.setdefault(key, {"quant": quant, "files": [], "sizes": []})
        entry["files"].append(name)
        entry["sizes"].append(_size_gb(sib))
    out = []
    for entry in groups.values():
        sizes, files = entry["sizes"], sorted(entry["files"])
        out.append({
            "quant": entry["quant"], "files": files,
            "size_gb": None if None in sizes else round(sum(sizes), 2),
            "projector": _projector_of(files[0], projectors)})
    out.sort(key=_first_file)
    loaded: dict[str, dict | None] = {}
    for entry in out:
        stem = _GGUF_SHARD_RE.sub("", _first_file(entry))[:-len(".gguf")]
        tags = [entry["quant"], *re.findall(r"\w+$", stem, re.ASCII)]
        for tag in tags:
            if tag not in loaded:
                loaded[tag] = _first_with(out, tag)
        entry["tag"] = next((tag for tag in tags if loaded[tag] is entry), None)
    return sorted(out, key=lambda e: (e["size_gb"] is None,
                                      e["size_gb"] or 0, e["quant"]))


def _size_gb(sibling: dict) -> float | None:
    """The size of a file as the Hub lists it."""
    size = sibling.get("size")
    if size is None and isinstance(sibling.get("lfs"), dict):
        size = sibling["lfs"].get("size")
    return size / 1e9 if isinstance(size, int) and size > 0 else None


def _projector_of(model: str, projectors: list[tuple[str, float | None]]) -> dict | None:
    """The vision part that llama-server loads with this model by itself: from the
    model's folder or one above it, the nearest, and with the most similar quant."""
    def bits(path: str) -> int:
        end = re.search(r"[-.]([A-Z0-9_]+)\.gguf$", _GGUF_SHARD_RE.sub("", path), re.I)
        number = re.search(r"\d+", end[1]) if end else None
        return int(number[0]) if number else 0

    folder = model.split("/")[:-1]
    best = None
    for name, size_gb in sorted(projectors):
        above = name.split("/")[:-1]
        if above != folder[:len(above)]:
            continue
        rank = (-len(above), abs(bits(name) - bits(model)))
        if best is None or rank < best[0]:
            best = rank, {"file": name,
                          "size_gb": None if size_gb is None else round(size_gb, 2)}
    return best and best[1]


def _shape_only(config: dict) -> dict:
    """A config.json without what it says about its own files."""
    stored = ("quantization_config", "torch_dtype", "dtype", "auto_map")
    return {key: _shape_only(value) if key == "text_config" and isinstance(value, dict)
            else value for key, value in config.items() if key not in stored}


def _made_from(api: dict) -> str | None:
    """The repo that this one is a quantized copy of, as HuggingFace has it. None
    when it names none or several."""
    prefix = "base_model:quantized:"
    named = {str(tag)[len(prefix):] for tag in api.get("tags") or []
             if str(tag).startswith(prefix)}
    [repo] = named if len(named) == 1 else [""]
    return repo if _REPO_ID_RE.match(repo) and ".." not in repo else None


def parse_model_metadata(model_id: str, api: dict, config: dict | None, *,
                         source: str = "huggingface",
                         config_note: str | None = None,
                         tokenizer: dict | None = None,
                         made_from: tuple[str, dict] | None = None) -> dict:
    """Pure: the HF model API payload (+ config.json when readable, and
    tokenizer_config.json where it was read) -> the metadata dict. No I/O, so
    every branch is a unit test.

    `made_from` is (repo, its config.json) of the model that a repo without a
    config.json is a quantized copy of. Only the shape of the model is read from it:
    how it was stored there says nothing about the copy."""
    meta = empty_metadata(model_id, source)
    meta["reachable"] = True
    sha = api.get("sha")
    meta["hf_commit_sha"] = (sha if isinstance(sha, str)
                             and _SHA_RE.match(sha) else None)
    if "gated" in api:
        meta["gated"] = bool(api.get("gated"))
    tags = [str(t).lower() for t in (api.get("tags") or [])]
    meta["task"] = api.get("pipeline_tag") or None
    template = _chat_template(api)
    meta["template_shows_tools"] = _template_shows_tools(template)
    meta["template_call_form"] = _template_call_form(template)
    meta["template_never_thinks"] = bool(_NO_THOUGHTS.match(template)) if template else None
    gguf = api.get("gguf") if isinstance(api.get("gguf"), dict) else {}
    used = template or gguf.get("chat_template")    # a repo of GGUF files has it there
    meta["thinking_switch"] = THINKING_SWITCH in used if isinstance(used, str) and used else None

    # -- files: safetensors vs GGUF --
    siblings = [s for s in (api.get("siblings") or []) if isinstance(s, dict)]
    names = [str(s.get("rfilename") or "") for s in siblings]
    meta["gguf_files"] = _group_gguf(siblings)
    if siblings:
        meta["is_gguf"] = _is_gguf(names)
        meta["repo_form"] = "model" if isinstance(config, dict) else _repo_form(names)
    elif "gguf" in tags or api.get("gguf"):
        meta["is_gguf"] = True
    # else: no file list in the answer -> stays None (unknown)

    # -- config.json: the architecture --
    cfg = config if isinstance(config, dict) else None
    meta["config_available"] = cfg is not None
    if cfg is None and config_note:
        meta["notes"].append(config_note)
    if cfg is None and made_from:
        repo, whole = made_from
        cfg = _shape_only(whole)
        meta["notes"].append(f"its layers are read from the config.json of {repo}, "
                             "which it was made from")
    if cfg is not None:
        text = cfg.get("text_config") if isinstance(
            cfg.get("text_config"), dict) else {}
        srcs = [text, cfg]          # a multimodal model's LM lives in text_config
        archs = cfg.get("architectures")
        meta["architectures"] = ([str(a) for a in archs]
                                 if isinstance(archs, list) else None)
        mt = cfg.get("model_type")
        meta["model_type"] = str(mt) if mt else None
        meta["num_hidden_layers"] = _int_field(
            srcs, "num_hidden_layers", "n_layer", "num_layers", "n_layers")
        meta["num_attention_heads"] = _int_field(
            srcs, "num_attention_heads", "n_head", "num_heads", "n_heads")
        meta["num_key_value_heads"] = _int_field(
            srcs, "num_key_value_heads", "num_kv_heads", "n_head_kv",
            "multi_query_group_num")
        meta["hidden_size"] = _int_field(srcs, "hidden_size", "n_embd",
                                         "d_model")
        meta["head_dim"] = _int_field(srcs, "head_dim")
        meta["kv_lora_rank"] = _int_field(srcs, "kv_lora_rank")
        meta["qk_rope_head_dim"] = _int_field(srcs, "qk_rope_head_dim")
        if meta["kv_lora_rank"] is not None:
            # Multi-head latent attention (DeepSeek V2/V3, Kimi K2): there
            # is no single head_dim, and hidden_size / heads would invent
            # one (56 for DeepSeek-V3, against real q/k dims of 192).
            meta["notes"].append(
                "multi-head latent attention: the KV cache is a latent of "
                "kv_lora_rank + qk_rope_head_dim per token per layer, so "
                "head_dim is not used")
        elif (meta["head_dim"] is None and meta["hidden_size"]
                and meta["num_attention_heads"]
                and meta["hidden_size"] % meta["num_attention_heads"] == 0):
            meta["head_dim"] = (meta["hidden_size"]
                                // meta["num_attention_heads"])
            meta["derived"].append(
                "head_dim = hidden_size / num_attention_heads (the "
                "transformers rule when config.json omits head_dim)")
        meta["max_position_embeddings"] = _int_field(
            srcs, "max_position_embeddings", "n_positions",
            "max_sequence_length", "seq_length", "model_max_length")
        meta["reads_at_most"] = _reads_at_most(srcs)
        meta["num_local_experts"] = _int_field(
            srcs, "num_local_experts", "num_experts", "n_routed_experts",
            "moe_num_experts")
        meta["num_experts_per_tok"] = _int_field(
            srcs, "num_experts_per_tok", "moe_topk", "num_experts_per_token")
        meta["sliding_window"] = _int_field(srcs, "sliding_window")
        meta["kv_layers"] = _kv_layers(srcs, meta["num_hidden_layers"])
        loop = _loop(srcs, meta["num_hidden_layers"] or 0)
        if loop and meta["num_hidden_layers"]:
            looped = range(meta["num_hidden_layers"])[loop[0]]
            meta["kv_caches"] = (meta["num_hidden_layers"]
                                 + len(looped) * (loop[1] - 1))
        dtype = cfg.get("torch_dtype") or cfg.get("dtype") or text.get(
            "torch_dtype")
        meta["torch_dtype"] = str(dtype) if dtype else None
        vision = cfg.get("vision_config")
        meta["vision_keys"] = (sorted(k for k, v in vision.items() if v is True)
                               if isinstance(vision, dict) else None)
        meta["quantization_config"] = normalize_quantization(
            cfg.get("quantization_config")
            or text.get("quantization_config"))
    if meta["config_available"]:
        meta["custom_tokenizer"] = (
            bool(tokenizer.get("auto_map")) if tokenizer is not None
            else None if _has_python(api) else False)
        meta["custom_code"] = (True if "auto_map" in cfg or "custom_code" in tags
                               else meta["custom_tokenizer"])
    elif "custom_code" in tags:
        meta["custom_code"] = True

    # -- GGUF summary from the API, where config.json is usually absent --
    gguf = api.get("gguf") if isinstance(api.get("gguf"), dict) else {}
    if gguf:
        meta["gguf_architecture"] = gguf.get("architecture") or (
            "" if gguf.get("total") else None)
        if meta["model_type"] is None and gguf.get("architecture"):
            meta["model_type"] = str(gguf["architecture"])
        if ((meta["max_position_embeddings"] is None or made_from)
                and isinstance(gguf.get("context_length"), int)):
            meta["max_position_embeddings"] = gguf["context_length"]
            meta["reads_at_most"] = gguf["context_length"]

    meta["gives"] = _gives(model_id, api, names, (meta["architectures"] or [""])[0])
    if api.get("text_limit"):
        meta["max_position_embeddings"] = meta["reads_at_most"] = api["text_limit"]

    # -- size --
    method = (meta["quantization_config"] or {}).get("method")
    if meta["is_gguf"]:         # what is counted there is not the model
        api = {**api, "safetensors": None, "siblings": []}
    st = api.get("safetensors") if isinstance(api.get("safetensors"),
                                              dict) else {}
    per_dtype = st.get("parameters") if isinstance(st.get("parameters"),
                                                   dict) else {}
    total = st.get("total")
    stated, published = _stated_bytes(api), _published_bytes(api)
    nbytes = 0.0
    if published and not per_dtype:         # Mistral's own files, for example
        meta["weights_gb"] = round(published / 1e9, 2)
        meta["weights_basis"] = "exact: size of the safetensors files"
    elif not per_dtype and not any(name.endswith(".safetensors") for name in names):
        older = [s.get("size") for s in api.get("siblings") or []
                 if re.fullmatch(r"pytorch_model.*\.bin", str(s.get("rfilename")))]
        if older and all(older):
            meta["weights_gb"] = round(sum(older) / 1e9, 2)
            meta["weights_basis"] = "exact: size of the pytorch_model.bin files"
    if per_dtype:
        try:
            nbytes = sum(_DTYPE_BYTES.get(str(d).upper(), 0.0) * int(n)
                         for d, n in per_dtype.items())
            unknown = [d for d in per_dtype
                       if str(d).upper() not in _DTYPE_BYTES]
        except (TypeError, ValueError):
            nbytes, unknown = 0.0, ["(malformed)"]
        if published:
            meta["weights_gb"] = round(published / 1e9, 2)
            meta["weights_basis"] = (
                "exact: size of the safetensors files reported by HuggingFace")
        elif _index_decides(api):
            meta["notes"].append(
                f"weights size withheld: {INDEX_FILE}, which says what files "
                f"are loaded, could not be read")
        elif method in _PACKED_METHODS or (
                _MAY_BE_PACKED & {str(d).upper() for d in per_dtype}):
            meta["notes"].append(
                "weights size withheld: the weights are packed, and "
                "HuggingFace did not say how large the files are")
        elif nbytes and not unknown:
            meta["weights_gb"] = round(nbytes / 1e9, 2)
            meta["weights_basis"] = (
                "exact: safetensors tensor sizes reported by HuggingFace")
        elif unknown:
            meta["notes"].append(
                f"weights size withheld: unrecognised safetensors dtype(s) "
                f"{', '.join(map(str, unknown))}")
    if cfg is not None and meta["weights_gb"]:
        meta["ngram_tables_gb"] = _ngram_tables_gb(srcs, per_dtype)
    if stated and published and published > 1.05 * stated:
        meta["notes"].append(
            f"parameter count withheld: HuggingFace counted {stated / 1e9:.1f} "
            f"of the {published / 1e9:.1f} GB of weight files")
    elif published is None and _index_decides(api):
        pass                                # counted in one file of several
    elif isinstance(total, int) and total > 0:
        counts_parameters = published and nbytes > 1.05 * published
        if method in _PACKED_METHODS and not counts_parameters:
            meta["notes"].append(
                f"parameter count withheld: {method} packs several "
                f"parameters per stored element, so HuggingFace's element "
                f"count ({total / 1e9:.2f}B) under-counts them")
        else:
            meta["params_b"] = round(total / 1e9, 2)
    elif isinstance(gguf.get("total"), int) and gguf["total"] > 0:
        meta["params_b"] = round(gguf["total"] / 1e9, 2)
    if meta["is_gguf"]:
        meta["notes"].append(
            "GGUF repo: weights size depends on the quant chosen "
            "(see gguf_files)")
    return meta


Fetch = Callable[[str, dict], Awaitable[tuple[int, Any]]]


async def _httpx_fetch(url: str, headers: dict) -> tuple[int, Any]:
    """(status, parsed JSON or None). Raises on transport failure."""
    async with httpx.AsyncClient(timeout=10.0) as http:
        resp = await http.get(url, headers=headers, follow_redirects=True)
    if resp.status_code >= 400:
        return resp.status_code, None
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, None


def _api_error(status: int, has_token: bool) -> str:
    if status in (401, 403):
        # It says 401 for a name that does not exist, too.
        return (f"HuggingFace refused the lookup (HTTP {status}): there is no "
                f"such repo, or it is private or gated and "
                + ("HF_TOKEN cannot see it" if has_token
                   else "no HF_TOKEN is configured"))
    if status == 404:
        return "no such model on HuggingFace (HTTP 404)"
    if status == 429:
        return "HuggingFace rate-limited the lookup (HTTP 429); try again"
    return f"HuggingFace answered HTTP {status}"


def _config_error(status: int, *, gated: bool, has_token: bool) -> str:
    if status in (401, 403):
        if gated and not has_token:
            return ("config.json is gated: accept the license on "
                    "HuggingFace and save a token under Settings, Keys for models, to read the "
                    "architecture")
        return f"config.json refused (HTTP {status})"
    if status == 404:
        return "the repo has no config.json"
    return f"config.json not readable (HTTP {status})"


def _no_files(repo: str, *, gated: bool, has_token: bool) -> str:
    """Why nobody with our token can download this model's files."""
    page = f"https://huggingface.co/{repo}"
    if not gated:
        return f"HuggingFace refuses the files of {repo} to " + (
            "the account of HF_TOKEN" if has_token else "whoever has no token")
    if has_token:
        return (f"{repo} is gated, and HF_TOKEN has no access to it: accept its "
                f"license at {page} with the account of that token")
    return (f"{repo} is gated, and no HF_TOKEN is configured: accept its license "
            f"at {page}, and save a token of that account under Settings, Keys for models")


def _token_fingerprint(token: str) -> str:
    """Cache-key material for the token: a short hash, never the value."""
    if not token:
        return ""
    return hashlib.sha256(token.encode()).hexdigest()[:16]


class ModelInspector:
    """inspect(): metadata for a model reference, cached in memory.

    Successes are kept INSPECT_TTL_SECONDS, failures only
    INSPECT_FAILURE_TTL_SECONDS (a rate limit should not pin "unknown" on
    a model for ten minutes). The cache key carries a hash of the token,
    so accepting a gated license and saving a new HF_TOKEN is seen at
    once. `fetch` and `clock` are injectable: tests make zero requests."""

    def __init__(self, *, fetch: Fetch | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 ttl: float = INSPECT_TTL_SECONDS,
                 failure_ttl: float = INSPECT_FAILURE_TTL_SECONDS,
                 base_url: str = HF_BASE):
        self._fetch = fetch or _httpx_fetch
        self._clock = clock
        self._ttl = ttl
        self._failure_ttl = failure_ttl
        self._base = base_url.rstrip("/")
        self._cache: dict[tuple[str, str], tuple[float, dict]] = {}

    async def inspect(self, model_ref: str, token: str = "") -> dict:
        repo, _quant = split_model_ref(model_ref)
        if repo.startswith("/"):
            return local_metadata(repo)
        if not _REPO_ID_RE.match(repo) or ".." in repo:
            return empty_metadata(
                repo, "unavailable",
                error="not a HuggingFace repo id (expected owner/name) or "
                      "a local /data/models path")
        key = (repo, _token_fingerprint(token))
        now = self._clock()
        hit = self._cache.get(key)
        if hit is not None and hit[0] > now:
            result = copy.deepcopy(hit[1])
            result["cached"] = True
            return result
        result, retry_soon = await self._lookup(repo, token)
        ttl = (INSPECT_REFUSED_TTL_SECONDS if result["refused"] else
               self._failure_ttl if retry_soon else self._ttl)
        if len(self._cache) >= _CACHE_MAX_ENTRIES:
            for stale in [k for k, (exp, _) in self._cache.items()
                          if exp <= now] or list(self._cache)[:1]:
                self._cache.pop(stale, None)
        self._cache[key] = (now + ttl, result)
        out = copy.deepcopy(result)
        out["cached"] = False
        return out

    async def _lookup(self, repo: str, token: str) -> tuple[dict, bool]:
        """(metadata, retry_soon). retry_soon keeps the answer for the
        short failure TTL only: the lookup failed, or the repo answered
        but its config.json hit a rate limit, a server error or a
        timeout. That second case is still reachable=True, and cached for
        the full ten minutes it would pin "architecture unknown" on a
        model whose config is one retry away. A config that is truly
        absent or refused (404, 401, 403) is a settled answer."""
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            status, api = await self._fetch(
                f"{self._base}/api/models/{repo}?blobs=true", headers)
        except Exception as exc:   # noqa: BLE001 - advisory, fail open
            logger.debug("HF inspect of %s failed", repo, exc_info=True)
            return empty_metadata(
                repo, "huggingface",
                error=f"HuggingFace unreachable ({type(exc).__name__})"), True
        if status >= 400 or not isinstance(api, dict):
            unknown = empty_metadata(
                repo, "huggingface", error=_api_error(status, bool(token)))
            if status in (401, 403, 404):
                unknown["refused"] = f"{repo} cannot be downloaded. {unknown['error']}"
            return unknown, True
        revision = _revision(api)
        await _read_index(self._fetch, self._base, repo, api, headers)
        await _read_text_limit(self._fetch, self._base, repo, api, headers)
        config, note, refused, made_from = None, None, None, None
        retry_soon = _index_decides(api) and not api.get("indexed_files")
        try:
            # At the pinned sha, not main: the architecture read must be
            # the same commit the plan records and the server will load.
            cstatus, config = await self._fetch(
                f"{self._base}/{repo}/resolve/{revision}/config.json",
                headers)
            if cstatus >= 400 or not isinstance(config, dict):
                note = _config_error(cstatus,
                                     gated=bool(api.get("gated")),
                                     has_token=bool(token))
                config = None
                retry_soon = retry_soon or cstatus == 429 or cstatus >= 500
                if cstatus in (401, 403):
                    refused = _no_files(repo, gated=bool(api.get("gated")),
                                        has_token=bool(token))
                if cstatus == 404 and _has_file(api, "params.json"):
                    pstatus, params = await self._fetch(
                        f"{self._base}/{repo}/resolve/{revision}/params.json", headers)
                    if pstatus < 400 and isinstance(params, dict):
                        config, note = as_config(params), None
                    else:
                        retry_soon = retry_soon or pstatus == 429 or pstatus >= 500
                elif cstatus == 404 and _made_from(api):
                    made_from, again = await self._config_of(_made_from(api), headers)
                    retry_soon = retry_soon or again
        except Exception as exc:   # noqa: BLE001 - config is optional
            note = f"config.json not fetched ({type(exc).__name__})"
            config = None
            retry_soon = True
        tokenizer = None
        if config and _has_python(api):
            # Qwen4 and Carbon bring a tokenizer only (Phase 384).
            try:
                tstatus, tokenizer = await self._fetch(
                    f"{self._base}/{repo}/resolve/{revision}/tokenizer_config.json",
                    headers)
                if tstatus == 404:
                    tokenizer = {}
                elif tstatus >= 400:
                    tokenizer, retry_soon = None, True
            except Exception:   # noqa: BLE001 - custom_code stays unknown
                retry_soon = True
        meta = parse_model_metadata(repo, api, config, source="huggingface",
                                    config_note=note, tokenizer=tokenizer,
                                    made_from=made_from)
        meta["refused"] = refused
        return meta, retry_soon

    async def _config_of(self, repo: str, headers: dict
                         ) -> tuple[tuple[str, dict] | None, bool]:
        """((repo, its config.json) or None, ask again soon) for the model that a
        GGUF repo was made from (Phase 394): GGUF repos have no config.json, and
        without the layers nobody can say how much memory a conversation takes."""
        try:
            status, config = await self._fetch(
                f"{self._base}/{repo}/resolve/main/config.json", headers)
        except Exception:   # noqa: BLE001 - the layers stay unknown
            return None, True
        if status < 400 and isinstance(config, dict):
            return (repo, config), False
        return None, status == 429 or status >= 500


async def read_files(ref: str, fetch: Fetch) -> dict:
    """The same for files that are elsewhere (own_models.py). `fetch` answers what
    HuggingFace would: the page with its list of files, and each JSON file."""
    meta, _again = await ModelInspector(fetch=fetch)._lookup(ref, "")
    return meta


_DEFAULT_INSPECTOR = ModelInspector()


async def inspect_model(model_id: str, token: str = "") -> dict:
    """Full metadata for a model reference (HF repo, "repo:QUANT" GGUF
    form, or a local /data/models path), cached ten minutes. Fail-open:
    an unreachable HF yields reachable=False and an error sentence, never
    an exception."""
    return await _DEFAULT_INSPECTOR.inspect(model_id, token)


class FixtureInspector:
    """Mock mode: deterministic metadata from hf_fixtures, zero network.
    Results say source="fixture" so nothing downstream can mistake them
    for a live HuggingFace answer."""

    def __init__(self, fixtures: dict | None = None):
        if fixtures is None:
            from .hf_fixtures import FIXTURES
            fixtures = FIXTURES
        self._fixtures = fixtures

    async def inspect(self, model_ref: str, token: str = "") -> dict:
        repo, _quant = split_model_ref(model_ref)
        if repo.startswith("/"):
            return local_metadata(repo)
        fixture = self._fixtures.get(repo)
        if fixture is None:
            return empty_metadata(
                repo, "fixture",
                error="not in Manifold's mock model fixtures (mock mode "
                      "makes no network calls)")
        config = fixture.get("config")
        note = fixture.get("config_note")
        refused = None
        if fixture.get("config_gated") and not token:
            config = None
            note = _config_error(403, gated=True, has_token=False)
            refused = _no_files(repo, gated=True, has_token=False)
        meta = parse_model_metadata(repo, copy.deepcopy(fixture["api"]),
                                    copy.deepcopy(config), source="fixture",
                                    config_note=note)
        meta["refused"] = refused
        return meta
