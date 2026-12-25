"""The names in Manifold's .env: what nothing reads (Phase 199). Pure.

`HUGGINGFACE_TOKEN=...` looks right and does nothing, because the name that is
read is HF_TOKEN. Nobody heard of it before a paid machine could not download
a gated model.

A name that nothing here knows is no mistake by itself: mcp_servers.json may
use any variable. So only a name that means one of ours is reported, and only
while ours is empty. No value is ever repeated, and neither is a line that
cannot be read: it may be a key without its name.
"""

from __future__ import annotations

import difflib
import io
from collections.abc import Collection

from dotenv.parser import parse_stream

# Words that people add, leave out or mix up.
_FILLING = {"API", "KEY", "TOKEN", "AUTH", "AUTHKEY", "ACCESS", "ID", "HUB",
            "LABS", "CLOUD", "DEFAULT"}
_SAME = {"HUGGINGFACE": "HF", "HUGGINGFACEHUB": "HF", "TS": "TAILSCALE",
         "LAMBDALABS": "LAMBDA", "CLAUDE": "ANTHROPIC", "GOOGLE": "GEMINI",
         "GOOGLEPROJECT": "GCPPROJECT"}
_ALIKE = 0.9        # one or two letters wrong


def without_effect(text: str, read: Collection[str],
                   empty: Collection[str]) -> list[str]:
    """One sentence for each line of the .env `text` that does not do what it
    seems to. `read` are the names that Manifold reads, `empty` those of them
    that have no value, from wherever it could come."""
    said = []
    lines = [(line.key, line.value, _number(line.original))
             for line in parse_stream(io.StringIO(text))
             if line.original.string.strip()
             and not line.original.string.lstrip().startswith("#")]
    last = {key: (value, number) for key, value, number in lines}
    for key, value, number in lines:
        if key is None or value is None:
            said.append(f"line {number}: not NAME=value")
        elif key in read:
            counts, where = last[key]
            if value and value != counts:
                said.append(f"{key} (line {number}): written again in line {where}, "
                            f"{'which counts' if counts else 'where it is empty'}")
        elif value and (meant := _meant(key, read)) in empty:
            said.append(f"{key} (line {number}): Manifold reads {meant}, "
                        f"which is empty")
    return said


def _number(original) -> int:
    """The empty lines before a line count as a part of it."""
    text = original.string
    return original.line + text[:len(text) - len(text.lstrip())].count("\n")


def _meant(name: str, read: Collection[str]) -> str | None:
    name = name.upper()
    if name.startswith("AWS_"):
        return None         # another account, however much it looks like S3_...
    if name in read:
        return name
    if core := _core(name):
        for known in read:
            if _core(known) == core:
                return known
    return next(iter(difflib.get_close_matches(name, read, 1, _ALIKE)), None)


def _core(name: str) -> str:
    """LAMBDA_LABS_KEY and LAMBDA_API_KEY are both LAMBDA."""
    core = "".join(w for w in name.split("_") if w not in _FILLING)
    return _SAME.get(core, core)
