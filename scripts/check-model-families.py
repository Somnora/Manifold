#!/usr/bin/env python3
"""Do the engines' own recipes name other parsers than we do?

vLLM publishes a recipe for each model that it cares about, with the parsers for
its tool calls and its thoughts. We choose them from a table of model families
(RECIPES in app/model_compiler.py). A family that is missing there gets a guess,
and with a wrong guess the server starts and every tool call arrives as text. In
December 2026 that was the case for 125 of the 357 models in these recipes
(Phase 378). check-engine-names.py asks whether our names still exist; this one
asks whether they are the right ones.

Reads the recipes and the config.json of each model. Costs nothing.

    cd backend && uv run python ../scripts/check-model-families.py
"""

import io
import json
import re
import sys
import tarfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.model_compiler import match_recipe, resolve_parsers  # noqa: E402

ARCHIVE = "https://codeload.github.com/vllm-project/recipes/tar.gz/refs/heads/main"

# Their name on the left does what our name on the right does.
SAME_TOOL = {"qwen3_xml": "qwen3_coder"}
SAME_REASONING = {
    "nano_v3": "nemotron_v3",                   # a file to load, now built in
    "minimax_m2": "minimax_m2_append_think",    # vLLM's own guide names ours
}
# Where we differ and mean it: part of the model's name, and why.
ON_PURPOSE = {
    "DeepSeek-V3": "thinks only when it is asked to",
    "MiMo-V2-Flash": "thinks only when it is asked to, and vLLM's qwen3 parser "
                     "would take its answers for thoughts",
    "Macaron-V1": "a GLM-5, whose own recipe names glm47",
    "Nemotron-Nano-9B-v2": "its parser is a file that has to be loaded",
}


def get(url: str) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "check-model-families"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.read()


def named(args: list, option: str) -> str:
    """The value of `option` in a list of arguments, "" when it is not there."""
    args = [str(arg) for arg in args]
    for i, arg in enumerate(args):
        if arg == option and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(option + "="):
            return arg.partition("=")[2]
    return ""


def recipes() -> dict[str, tuple[str, str]]:
    """Each model in their recipes that has a tool parser: (tool, reasoning)."""
    found = {}
    with tarfile.open(fileobj=io.BytesIO(get(ARCHIVE))) as archive:
        for member in archive:
            if not re.search(r"/models/.+\.ya?ml$", member.name):
                continue
            recipe = yaml.safe_load(archive.extractfile(member).read())
            model = recipe["model"]
            args = list(model.get("base_args") or [])
            for feature in (recipe.get("features") or {}).values():
                args += (feature or {}).get("args") or []
            tool = named(args, "--tool-call-parser")
            if not tool:
                continue
            variants = (recipe.get("variants") or {}).values()
            for model_id in (model["model_id"], *(
                    v["model_id"] for v in variants if (v or {}).get("model_id"))):
                found[model_id] = (tool, named(args, "--reasoning-parser"))
    return found


def model_type(model_id: str) -> str | None:
    """From its config.json, as the app reads it. None when it is gated."""
    try:
        config = get(f"https://huggingface.co/{model_id}/resolve/main/config.json")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            return None
        raise
    return json.loads(config).get("model_type")


def main() -> int:
    theirs = recipes()
    if len(theirs) < 100:
        print(f"FAIL  only {len(theirs)} models with a tool parser in vLLM's "
              "recipes. They have moved, or are written differently: correct "
              "this script.")
        return 1
    with ThreadPoolExecutor(8) as pool:
        types = dict(zip(theirs, pool.map(model_type, theirs)))
    failed = meant = unread = 0
    for model_id, (tool, reasoning) in sorted(theirs.items()):
        recipe, known = match_recipe(model_id, types[model_id])
        ours = resolve_parsers(recipe, "vllm", model_id, types[model_id])
        if (SAME_TOOL.get(tool, tool) == ours[0]
                and SAME_REASONING.get(reasoning, reasoning) in ("", ours[1])):
            continue
        if any(part in model_id for part in ON_PURPOSE):
            meant += 1
        elif known != "known" and types[model_id] is None:
            unread += 1     # no config, no name we know: nothing to go by
        else:
            failed += 1
            print(f"FAIL  {model_id} (type {types[model_id]}, our family "
                  f"{recipe.family}): vLLM's recipe has {tool!r} and "
                  f"{reasoning or 'no reasoning parser'!r}, we have {ours[0]!r} and "
                  f"{ours[1] or 'no reasoning parser'!r}")
    print(f"      {len(theirs) - failed - meant - unread} of {len(theirs)} models in "
          f"vLLM's recipes get the parsers named there; {meant} differ on "
          f"purpose, {unread} could not be read")
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
