"""Pure: what value each option of a model server takes (Phase 308).

`extra_args` lets a job add tuning options to vLLM or SGLang, and the template
names which ones. A wrong value passed: `--gpu-memory-utilization 90` for 0.9, or
`--enforce-eager true` for an option that takes none. The server ends at once
with it, on a machine that is paid for by then.

Only what both engines have kept for years is held against them. Names that come
and go with a release (the types of a KV cache, the ways to quantize, the parsers)
are left to the engine, because a new one refused here could not be used at all.
A parser that the engine did not have when we looked is named, not refused (Phase 616).
"""

import difflib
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


# The parsers that the engines have, as the files say that `check-engine-names.py`
# reads (Phase 616). Only for a word of advice: a newer image can have more.
PARSERS = {
    "vllm": {
        "version": "0.36.0",
        "tool_call_parser": frozenset((
            "apertus beam cohere_command3 cohere_command4 deepseek_v3 deepseek_v31 "
            "deepseek_v32 deepseek_v4 deepseek_v41 dots ergo ernie45 functiongemma gemma4 "
            "gigachat3 glm45 glm47 granite granite-20b-fc granite4 granite_toolcall_parser "
            "hermes hf hunyuan_a13b "
            "hy_v3 hy_v4 inkling internlm k2_horizon kimi_k2 kimi_k3 lfm2 ling3 llama3_json "
            "llama4_json llama4_pythonic longcat mimo minicpm5 minimax_m2 minimax_m3 "
            "mistral muse muse_glimmer musespark olmo3 openai phi4_mini_json plamo3 "
            "poolside_v1 pythonic qwen3_coder qwen3_json qwen3_xml qwen4 ripple seed_oss "
            "step3 step3p5 step5 xlam zaya zaya_xml"
        ).split()),
        "reasoning_parser": frozenset((
            "beam cohere_command3 cohere_command4 deepseek_r1 deepseek_v3 deepseek_v4 "
            "deepseek_v41 ergo ernie45 gemma4 glm45 glm47 granite granite_thinking_parser "
            "hf holo2 hunyuan_a13b hy_v3 hy_v4 inkling k2_horizon kimi_k2 kimi_k3 ling3 "
            "mimo minicpmv minimax_m2 minimax_m2_append_think minimax_m3 mistral muse "
            "muse_glimmer musespark nemotron_v3 olmo3 openai_gptoss plamo3 poolside_v1 "
            "qwen3 qwen4 ripple seed_oss step3 step3p5 step5 zaya"
        ).split()),
    },
    "sglang": {
        "version": "1.0.1",
        "tool_call_parser": frozenset((
            "apertus2509 beam cohere_command4 deepseekv3 deepseekv31 deepseekv32 deepseekv4 "
            "deepseekv41 dots ergo ernie55 flint gemma4 gigachat3 gigachat35 gigachat4 glm "
            "glm47 gpt-oss granite_toolcall_parser hermes hunyuan inkling inkling2 interns1 "
            "iquest_q1 k2_horizon kimi_k2 kimi_k3 lfm2 ling3 llama3 mimo minicpm5 "
            "minimax-m2 minimax-m3 mistral muse nanbeige poolside_v1 pythonic qwen "
            "qwen3_coder qwen4 response_template spark25 step3 step3p5 step5 trinity "
            "xing4_0 zyphra_xml"
        ).split()),
        "reasoning_parser": frozenset((
            "apertus2509 beam cohere_command4 deepseek-r1 deepseek-v3 deepseek-v4 "
            "deepseek-v41 dots ergo ernie55 flint gemma4 gigachat35 gigachat4 glm45 gpt-oss "
            "granite_thinking_parser hunyuan inkling interns1 iquest_q1 k2_horizon kimi "
            "kimi_k2 kimi_k3 ling3 mimo minimax minimax-append-think minimax-m3 mistral "
            "muse nanbeige nemotron_3 poolside_v1 qwen3 qwen3-thinking qwen4 "
            "response_template step3 step3p5 step5 xing4_0"
        ).split()),
    },
}
# What sglang-serve takes beside them: its start script writes the first two as SGLang
# does, and "auto" goes by the model's chat template.
SGLANG_TAKES_TOO = {"qwen25", "glm45", "auto"}


def unknown_parser(engine: str, name: str, given: str) -> tuple[str, list[str]] | None:
    """(the version of the engine that was read, names there that look like it), when
    that version has no parser called `given`."""
    has = PARSERS[engine][name]
    if given in has or (engine == "sglang" and given in SGLANG_TAKES_TOO):
        return None
    return PARSERS[engine]["version"], difflib.get_close_matches(given, sorted(has), n=3)
