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
