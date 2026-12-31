"""Pure: what value each option of a model server takes (Phase 308).

`extra_args` lets a job add tuning options to vLLM or SGLang, and the template
names which ones. A wrong value passed: `--gpu-memory-utilization 90` for 0.9, or
`--enforce-eager true` for an option that takes none. The server ends at once
with it, on a machine that is paid for by then.

Only what both engines have kept for years is held against them. Names that come
and go with a release (the types of a KV cache, the ways to quantize, the parsers)
are left to the engine, because a new one refused here could not be used at all.
"""

import math
import re
import shlex

_WHOLE = re.compile(r"-?\d+")
_SIZE = re.compile(r"\d+|\d+(\.\d+)?[kKmMgGtT]i?")
_DTYPES = ("auto", "half", "float16", "bfloat16", "float", "float32")


def _number(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return math.nan


# kind: (whether a value is one, what to say when it is not)
KINDS = {
    "whole": (_WHOLE.fullmatch, "takes a whole number"),
    "size": (_SIZE.fullmatch, "takes a whole number, or one like 16k"),
    "number": (lambda value: math.isfinite(_number(value)), "takes a number"),
    "share": (lambda value: 0 < _number(value) <= 1,
              "takes a share of the GPU's memory, above 0 and at most 1 "
              "(0.9 for 90 percent)"),
    "dtype": (lambda value: value in _DTYPES, f"takes one of {', '.join(_DTYPES)}"),
    "text": (bool, "takes a value"),
}

# "switch": it stands alone. An option that is missing here is not looked at.
OPTIONS = {
    "vllm-serve": {
        "--enable-chunked-prefill": "switch",
        "--block-size": "whole",
        "--enable-prefix-caching": "switch",
        "--reasoning-parser": "text",
        "--kv-cache-dtype": "text",
        "--served-model-name": "text",
        "--max-num-seqs": "whole",
        "--gpu-memory-utilization": "share",
        "--max-num-batched-tokens": "size",
        "--dtype": "dtype",
        "--quantization": "text",
        "--enforce-eager": "switch",
        "--seed": "whole",
        "--enable-log-requests": "switch",
        "--cpu-offload-gb": "number",
        "--data-parallel-size": "whole",
        "--enable-expert-parallel": "switch",
    },
    "sglang-serve": {
        "--max-running-requests": "whole",
        "--max-total-tokens": "whole",
        "--chunked-prefill-size": "whole",      # -1 turns it off
        "--max-prefill-tokens": "whole",
        "--schedule-policy": "text",
        "--schedule-conservativeness": "number",
        "--dtype": "dtype",
        "--quantization": "text",
        "--kv-cache-dtype": "text",
        "--disable-radix-cache": "switch",
        "--disable-decode-cuda-graph": "switch",
        "--disable-prefill-cuda-graph": "switch",
        "--cuda-graph-max-bs-decode": "whole",
        "--attention-backend": "text",
        "--dp-size": "whole",
        "--attn-dp-size": "whole",
        "--enable-mixed-chunk": "switch",
        "--enable-torch-compile": "switch",
        "--random-seed": "whole",
    },
}

# How many copies of the model one server runs, each on GPUs of its own: our
# parameter and the engine's option.
COPIES = {"vllm-serve": ("data_parallel", "--data-parallel-size"),
          "sglang-serve": (None, "--dp-size")}

# Parameters of our own that are handed on as such an option.
PARAMETERS = {"mem_fraction_static": "share"}


def pairs(extra_args: str) -> list[tuple[str, str | None]]:
    """Each option with its value, read as the start scripts read them: a word
    without a dash belongs to the option before it."""
    found: list[tuple[str, str | None]] = []
    for word in shlex.split(extra_args):
        if word.startswith("-"):
            name, equals, value = word.partition("=")
            found.append((name, value if equals else None))
        elif found and found[-1][1] is None:
            found[-1] = (found[-1][0], word)
    return found


# Which parameter says how many GPUs a job takes, for whoever has too few of them.
GPUS_COME_FROM = {
    **dict.fromkeys(COPIES, "tensor_parallel says how many the model is shared out over"),
    **dict.fromkeys(("vllm-cluster", "sglang-cluster"),
                    "tensor_parallel times pipeline_parallel, shared out over all machines"),
    "deepspeed-cluster": "nproc_per_node says how many",
}


def gpus(template: str, values: dict) -> int:
    """How many GPUs of its machine a job of this template takes. The servers and
    torchrun end at their start when there are fewer. 1 for every other template:
    what a program does with a machine's GPUs is not known here."""
    if template == "deepspeed-cluster":
        return _count(values.get("nproc_per_node"))
    if template in ("vllm-cluster", "sglang-cluster"):
        # As vLLM 0.36.0 (local_world_size) and SGLang 1.0.1 (engine.py) share out.
        whole = _count(values.get("tensor_parallel")) * _count(values.get("pipeline_parallel"))
        return max(1, whole // _count(values.get("nnodes")))
    if template not in COPIES:
        return 1
    parameter, option = COPIES[template]
    copies = [values.get(parameter), *(value for name, value in pairs(
        str(values.get("extra_args") or "")) if name == option)]
    return _count(values.get("tensor_parallel")) * max(map(_count, copies))


def takes_all_memory(template: str, values: dict) -> bool:
    """Whether this server keeps the memory of its GPUs for itself (Phase 406): vLLM
    takes all that is left unless it is told a share, SGLang is told 88 percent.
    Their cluster templates are the same programs (Phase 614); the one for vLLM
    has no field for a share."""
    if template not in (*COPIES, "vllm-cluster", "sglang-cluster"):
        return False
    options = dict(pairs(str(values.get("extra_args") or "")))
    share = (options.get("--gpu-memory-utilization") if template.startswith("vllm")
             else values.get("mem_fraction_static"))
    try:
        return float(share or 1.0) > 0.8
    except ValueError:
        return False        # it ends at its start


def loads_less(template: str, values: dict) -> bool | None:
    """Whether an option makes the model take less of the GPUs than its files say.
    None for a template whose options are not known here."""
    if template not in OPTIONS:
        return None
    return any(name in ("--quantization", "--dtype", "--cpu-offload-gb")
               for name, _ in pairs(str(values.get("extra_args") or "")))


def _count(value) -> int:
    return max(1, int(value)) if _WHOLE.fullmatch(str(value)) else 1


def wrong(kind: str, value: str | None) -> str | None:
    """What to say about this value, or None when it is all right."""
    if kind == "switch":
        return None if value is None else f"takes no value, and got {value!r}"
    fits, says = KINDS[kind]
    if value is None:
        return f"{says}, and got none"
    return None if fits(value) else f"{says}, not {value!r}"


def problems(template: str, values: dict) -> list[str]:
    """Values that the server would end with, for a job of this template."""
    found = []
    for name, value in pairs(str(values.get("extra_args") or "")):
        kind = OPTIONS.get(template, {}).get(name)
        said = wrong(kind, value) if kind else None
        if said:
            found.append(f"parameter 'extra_args': {name} {said}")
    for name, kind in PARAMETERS.items():
        said = wrong(kind, str(values[name])) if name in values else None
        if said:
            found.append(f"parameter '{name}' {said}")
    return found
