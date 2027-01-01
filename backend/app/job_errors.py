"""What the log of a failed job says about why it failed (Phase 405). Pure.

A job ended as "container exited 1" on its card, in the bell, in the worklog and for
an agent that asked; the reason was somewhere in the last hundred lines of its log.
"""

from __future__ import annotations

import re
from typing import Iterable

from .redact import redact_secrets

LOOK_AT = 400           # lines from the end; vLLM prints a traceback per process
LONGEST = 400           # characters

# What stands in front of a message: colours, vLLM's and Ray's process, torch's rank,
# the time in SGLang and Axolotl, vLLM's level with time and place.
_COLOURS = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_IN_FRONT = re.compile(
    r"^(?:\([^()]* pid=\d+[^()]*\) ?|\[rank\d+\]: ?|\[\d{4}-\d\d-\d\d[^\]]*\] ?"
    r"|\S*/\.manifold/detached/\w+\.sh: "
    r"|(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) \d\d-\d\d [\d:.]+ (?:\[[^\]]*\] ?)?)+")
_LLAMA = re.compile(r"^[\d.]+ E +(.+)$")
_EXCEPTION = re.compile(r"^(?:[A-Za-z_]\w*\.)*([A-Z]\w*(?:Error|Exception|Expired))(?:: ?(.*))?$")
# The rest is of apt, of bash and of curl.
_OTHER = re.compile(r"^(?:docker|error|ERROR|Error|fatal|FATAL|manifold(?: error)?"
                    r"|[\w./-]+(?: [\w-]+)?: error|E|(?:\S+: )?line \d+|curl: \(\d+\)):? \S")
# These only say that something above them failed,
# or, from pip, that packages which are there already do not fit: it goes on.
_SEE_ABOVE = re.compile(r"root cause|CalledProcessError|ChildFailedError"
                        r"|pip's dependency resolver", re.I)
# and these are what the other processes of a job say when one of them has ended.
_FOLLOWS = re.compile(r"^(?:Connection\w*|BrokenPipe|EOF|Dist\w+|Cancelled)Error|aborted", re.I)
# "+ ": a script that shows each of its commands (set -x).
_NO_REASON = re.compile(r"^\++ |\d+%\||docker run --help|resource_tracker|destroy_process_group")


def _error_at(lines: list[str], at: int) -> str | None:
    """The error that this line names, with what pydantic writes below it."""
    line = lines[at]
    if _OTHER.match(line):
        return line
    if (found := _EXCEPTION.match(line)) is None:
        return None
    name, text = found.group(1), (found.group(2) or "").strip()
    if "validation error" in text:
        for below in lines[at + 1:at + 4]:
            if not below.startswith(" ") or "further information" in below:
                break
            text += f": {below.split(' [type=')[0].strip()}"
    return f"{name}: {text}" if text else name


# What NVIDIA's part of Docker says when the driver is older than an image asks for.
_OLD_DRIVER = re.compile(r"unsatisfied condition: (\w+[<>=]+[\d.]+)")


# What torch and llama.cpp say when a job does not fit on its GPU, and what torch
# adds for whoever writes the program.
_GPU_FULL = re.compile(r"cuda.*out of memory|unable to allocate CUDA", re.I)
_FOR_PROGRAMMERS = re.compile(r" (?:Of the allocated memory|If reserved but unallocated) .*")
# What makes a bundled job smaller, by its name (Phase 661).
SMALLER = {
    "axolotl-finetune": "a lower micro_batch_size or sequence_len in its config",
    "deepspeed-cluster": "a lower micro_batch_size or sequence_len in its config",
    "image-generate": "a smaller size",
    "lerobot-act": "a lower batch_size",
    "llamacpp-serve": "fewer n_gpu_layers",
    "llm-eval": "cpu as its student_device",
    "sglang-cluster": "a shorter max_context",
    "sglang-serve": "a shorter max_context",
    "smolvla-finetune": "a lower batch_size",
    "tao-train": "a smaller batch in its spec file",
    "vllm-cluster": "a shorter max_context",
    "vllm-serve": "a shorter max_context",
    "whisper-batch": "a smaller model_size",
}


def what_the_log_says(lines: Iterable[str], exit_code: int, job: str = "") -> str:
    """A sentence for the error of a job whose container ended with this code, or
    "" when its log names nothing. Without an error in the log it is the last line,
    unless the job was ended from outside (137, 143): that line is about its work.
    `job`: which bundled one it is, or is a copy of."""
    said = [_IN_FRONT.sub("", _COLOURS.sub("", line.rstrip().rsplit("\r", 1)[-1]))
            for line in list(lines)[-LOOK_AT:] if not line.startswith("[manifold]")]
    said = [line for line in said if line.strip()]
    if driver := next(filter(None, map(_OLD_DRIVER.search, said)), None):
        return (f". The GPU driver of this machine is too old for the image, which asks "
                f"for {driver[1]}. Run the job on another machine")
    errors = [error for at in range(len(said)) if (error := _error_at(said, at))]
    if not any("root cause" in line for line in said):
        near = said[-60:]
        errors = [error for at in range(len(near)) if (error := _error_at(near, at))]
    errors = [error for error in errors if not _SEE_ABOVE.search(error)]
    first = [error for error in errors if not _FOLLOWS.search(error)]
    full = [error for error in first if "out of memory" in error.lower()]
    marked = [m.group(1) for line in said[-30:] if (m := _LLAMA.match(line))]
    if marked:                          # llama.cpp says the cause first
        how, what = "says", marked[0]
    elif errors:                        # and Python last
        how, what = "says", (full or first or errors)[-1]
    else:
        plain = [line for line in said if not _NO_REASON.search(line)]
        if exit_code > 128 or not plain:
            return ""
        how, what = "ends with", plain[-1].strip()
    helps = ""
    if how == "says" and _GPU_FULL.search(what):
        what = _FOR_PROGRAMMERS.sub("", what).rstrip(".")
        helps = ". What helps: a GPU with more memory" + (
            f", or {SMALLER[job]}" if job in SMALLER else "")
    what = redact_secrets(what)[0]
    return f". Its log {how}: {what[:LONGEST - 1] + '…' if len(what) > LONGEST else what}{helps}"
