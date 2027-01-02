#!/usr/bin/env python3
"""Do the engines' own recipes name other parsers than we do?

vLLM publishes a recipe for each model that it cares about, with the parsers for
its tool calls and its thoughts. We choose them from a table of model families
(RECIPES in app/model_compiler.py). A family that is missing there gets a guess,
and with a wrong guess the server starts and every tool call arrives as text. In
December 2026 that was the case for 125 of the 357 models in these recipes
(Phase 378). check-engine-names.py asks whether our names still exist; this one
asks whether they are the right ones.

It looks which of them vLLM shares out over several GPUs by their experts, where
we have to do the same: Ergo has no other way (Phase 586).

It also asks the newest vLLM and SGLang which of these models they have code
for, and compares that with NOT_IN_ENGINE, which decides the engine (Phase 380),
whether vLLM still leaves n-gram tables in ordinary memory (Phase 382), and
whether a plan refuses a model that one of them can load by now (Phase 400).

Reads the recipes, the config.json of each model and the two engines' source
(SGLang's is an archive of 53 MB). Costs nothing.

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

from app.mistral_params import as_config  # noqa: E402
from app.model_compiler import (  # noqa: E402
    ENCODER_DECODERS, NOT_READ_YET, OLD_ENCODERS, SERVED_ANYWAY, cannot_load, engine_has,
    match_recipe, resolve_parsers)

# The recipes had a repository of their own and are moving into vLLM's. Each has
# some that the other lacks; vLLM's is read last, so it wins (Phase 381).
ARCHIVES = [f"https://codeload.github.com/vllm-project/{repo}/tar.gz/refs/heads/main"
            for repo in ("recipes", "vllm")]

# Their name on the left does what our name on the right does.
SAME_TOOL = {"qwen3_xml": "qwen3_coder"}
SAME_REASONING = {
    "nano_v3": "nemotron_v3",                   # a file to load, now built in
    "minimax_m2": "minimax_m2_append_think",    # vLLM's own guide names ours
}
# What an engine may call Mistral 5: vLLM's main branch has the first two.
MISTRAL_5 = {"Mistral5ForCausalLM", "Mistral5ForConditionalGeneration",
             "MistralLarge5ForCausalLM", "MistralLarge5ForConditionalGeneration"}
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


def recipe_files():
    """Every recipe as it stands in its file."""
    for address in ARCHIVES:
        with tarfile.open(fileobj=io.BytesIO(get(address))) as archive:
            for member in archive:
                if re.search(r"^[^/]+/(recipes/)?models/.+\.ya?ml$", member.name):
                    yield yaml.safe_load(archive.extractfile(member).read())


def models_in(recipe: dict) -> list[str]:
    """The model of a recipe and its variants on HuggingFace."""
    variants = (recipe.get("variants") or {}).values()
    return [recipe["model"]["model_id"], *(
        v["model_id"] for v in variants if (v or {}).get("model_id"))]


def recipes() -> tuple[dict[str, tuple[str, str]], set[str]]:
    """Each model in their recipes that has a tool parser: (tool, reasoning). And
    those that their recipe serves with expert parallelism."""
    found, by_experts = {}, set()
    for recipe in recipe_files():
        found |= parsers_in(recipe)
        ways = recipe.get("compatible_strategies") or []
        usual = recipe.get("default_strategy")
        if usual == "single_node_tep" or (
                not usual and "single_node_tep" in ways and "single_node_tp" not in ways):
            by_experts.update(models_in(recipe))
        else:
            by_experts.difference_update(models_in(recipe))     # the later file wins
    return found, by_experts & set(found)


def parsers_in(recipe: dict) -> dict[str, tuple[str, str]]:
    model = recipe["model"]
    args = list(model.get("base_args") or [])
    for feature in (recipe.get("features") or {}).values():
        args += (feature or {}).get("args") or []
    tool = named(args, "--tool-call-parser")
    if not tool:
        return {}
    return {model_id: (tool, named(args, "--reasoning-parser"))
            for model_id in models_in(recipe)}


def newest(repo: str) -> str:
    """The tag of its newest release: where /releases/latest leads."""
    request = urllib.request.Request(
        f"https://github.com/{repo}/releases/latest", method="HEAD",
        headers={"User-Agent": "check-model-families"})
    with urllib.request.urlopen(request, timeout=60) as answer:
        return answer.url.rpartition("/tag/")[2]


def released_parsers() -> set[str]:
    """The tool parsers of the newest vLLM that is out. A recipe can be ahead
    of it, and a server stops at a parser that it does not have."""
    return set(re.findall(r'^\s+"([\w.-]+)":\s*\(', get(
        "https://raw.githubusercontent.com/vllm-project/vllm/"
        f"{newest('vllm-project/vllm')}/vllm/tool_parsers/__init__.py").decode(), re.M))


def check_tables() -> int:
    """Whether the newest vLLM still does what _tables_in_ram counts on, and
    names the tables' layers as _ngram_tables_gb reads them."""
    release = newest("vllm-project/vllm")
    source = get("https://raw.githubusercontent.com/vllm-project/vllm/"
                 f"{release}/vllm/config/engram.py").decode()
    names = set(re.findall(r'^\s+"\w+": "(\w+)",$', source, re.M))
    if "cpu_offload: bool = True" in source and names == {
            "ple_layer_ids", "engram_layer_ids"}:
        print(f"      vllm {release}: leaves n-gram tables in ordinary memory")
        return 0
    print(f"FAIL  vllm {release} stores n-gram tables in another way, or for other "
          f"models ({', '.join(sorted(names)) or 'no names found'}): correct "
          "_tables_in_ram and _ngram_tables_gb")
    return 1


def check_misread() -> int:
    """Whether the newest release still passes over what NOT_READ_YET says it does."""
    failed = 0
    for engine, repo in (("vllm", "vllm-project/vllm"), ("sglang", "sgl-project/sglang")):
        release = newest(repo)
        source = get(f"https://codeload.github.com/{repo}/tar.gz/refs/tags/{release}")
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            code = b" ".join(
                archive.extractfile(member).read() for member in archive
                if member.isfile() and member.name.endswith(".py") and "/tests/" not in member.name)
        for key, last in NOT_READ_YET.items():
            if engine not in last:
                continue
            if key.encode() in code:
                print(f"FAIL  {engine} {release} reads {key} now: take it out of NOT_READ_YET")
                failed += 1
            elif last[engine] != release.removeprefix("v"):
                print(f"FAIL  {engine} {release} passes over {key} too: name it in NOT_READ_YET")
                failed += 1
            else:
                print(f"      {engine} {release} passes over {key}, as we say")
    return failed


def architectures() -> dict[str, tuple[str, set[str]]]:
    """For each engine its newest release and the models it has code for."""
    vllm = newest("vllm-project/vllm")
    registry = get(f"https://raw.githubusercontent.com/vllm-project/vllm/{vllm}"
                   f"/vllm/model_executor/models/registry.py").decode()
    sglang, entries = newest("sgl-project/sglang"), ""
    source = get("https://codeload.github.com/sgl-project/sglang/tar.gz/refs/tags/"
                 + sglang)
    with tarfile.open(fileobj=io.BytesIO(source)) as archive:
        for member in archive:
            if re.search(r"/python/sglang/srt/models/.*\.py$", member.name):
                text = archive.extractfile(member).read().decode()
                entries += " ".join(re.findall(
                    r"^EntryClass\b[^=\n]*=\s*(\[.*?\]|\(.*?\)|\w+)", text,
                    re.M | re.S)) + " "
    return {"vllm": (vllm, set(re.findall(r'^\s+"(\w+)":\s*\(', registry, re.M))),
            "sglang": (sglang, set(re.findall(r"\w+", entries)))}


def check_refusals(engine: str, release: str, has: set[str]) -> int:
    """Whether the engine can load something that a plan refuses by its kind."""
    wrong = [f"{name} is refused by its name" for name in has if cannot_load(
        {"architectures": [name], "repo_form": "model", "config_available": True}, engine)]
    refused = {kind.replace("-", "").replace("_", ""): kind
               for kind in OLD_ENCODERS | ENCODER_DECODERS}
    for name in has:
        kind = refused.get(re.sub(r"(For[A-Z]\w*|\w*Model)$", "", name).lower()
                           or name.removesuffix("Model").lower())
        if kind:
            wrong.append(f"{name}: it has code for {kind}")
    if engine == "vllm":
        wrong += [f"{name} is in SERVED_ANYWAY, and vLLM does not have it"
                  for name in SERVED_ANYWAY - has] + usable_classes()
    for said in sorted(wrong):
        print(f"FAIL  {engine} {release}: {said}: correct model_compiler.py")
    if not wrong:
        print(f"      {engine} {release}: none of its {len(has)} kinds is refused")
    return len(wrong)


def usable_classes() -> list[str]:
    """The older encoders whose class in the newest transformers vLLM can use."""
    library = newest("huggingface/transformers")

    def usable(kind: str) -> bool:
        """As vLLM asks a class of the library whether it can use it."""
        folder = kind.replace("-", "_")
        text = get(f"https://raw.githubusercontent.com/huggingface/transformers/{library}"
                   f"/src/transformers/models/{folder}/modeling_{folder}.py").decode()
        return ("_supports_attention_backend = True" in text
                or "ALL_ATTENTION_FUNCTIONS.get_interface(" in text)

    with ThreadPoolExecutor(4) as pool:
        return [f"{kind}: vLLM can use the class in transformers {library}"
                for kind, now in zip(sorted(OLD_ENCODERS), pool.map(
                    usable, sorted(OLD_ENCODERS))) if now]


def check_engines(kinds: dict[str, tuple[str | None, str]]) -> int:
    """How many types stand on the wrong side of NOT_IN_ENGINE. `kinds` is each
    model's (type, architecture)."""
    failed = 0
    for engine, (release, has) in architectures().items():
        if len(has) < 100:
            print(f"FAIL  only {len(has)} models found in {engine} {release}: its "
                  "list has moved. Correct this script.")
            failed += 1
            continue
        types: dict[str, set[bool]] = {}
        for kind, architecture in kinds.values():
            if kind and architecture and engine_has(engine, kind) is not None:
                names = MISTRAL_5 if kind == "mistral_large5" else {architecture}
                types.setdefault(kind, set()).add(bool(names & has))
        wrong = sorted(kind for kind, found in types.items()
                       if engine_has(engine, kind) not in found)
        for kind in wrong:
            print(f"FAIL  {engine} {release} {'has no' if engine_has(engine, kind) else 'has'} "
                  f"code for {kind}: correct NOT_IN_ENGINE in model_compiler.py")
        failed += len(wrong)
        print(f"      {engine} {release}: {len(types) - len(wrong)} of {len(types)} "
              "model types are as our table says")
        failed += check_refusals(engine, release, has)
    return failed


def model_type(model_id: str) -> tuple[str | None, str]:
    """Its type and architecture from config.json, as the app reads them; Mistral's
    from its own file, which names what the engines have. None when it is gated."""
    for name in (("params.json",) if model_id.startswith("mistralai/") else ()) + ("config.json",):
        try:
            config = json.loads(get(f"https://huggingface.co/{model_id}/resolve/main/{name}"))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                continue
            raise
        config = as_config(config) if name == "params.json" else config
        return config.get("model_type"), (config.get("architectures") or [""])[0]
    return None, ""


def main() -> int:
    theirs, by_experts = recipes()
    if len(theirs) < 100:
        print(f"FAIL  only {len(theirs)} models with a tool parser in vLLM's "
              "recipes. They have moved, or are written differently: correct "
              "this script.")
        return 1
    with ThreadPoolExecutor(8) as pool:
        kinds = dict(zip(theirs, pool.map(model_type, theirs)))
    types = {model_id: kind for model_id, (kind, _) in kinds.items()}
    released = released_parsers()
    if len(released) < 20:
        print(f"FAIL  only {len(released)} tool parsers found in vLLM: its list has "
              "moved. Correct this script.")
        return 1
    failed = meant = unread = 0
    ahead = []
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
        elif tool not in released:
            ahead.append(model_id)
        else:
            failed += 1
            print(f"FAIL  {model_id} (type {types[model_id]}, our family "
                  f"{recipe.family}): vLLM's recipe has {tool!r} and "
                  f"{reasoning or 'no reasoning parser'!r}, we have {ours[0]!r} and "
                  f"{ours[1] or 'no reasoning parser'!r}")
    same = len(theirs) - failed - meant - unread - len(ahead)
    print(f"      {same} of {len(theirs)} models in vLLM's recipes get the parsers "
          f"named there; {meant} differ on purpose, {unread} could not be read")
    if ahead:
        print(f"      their parser comes with the next vLLM: {', '.join(ahead)}")
    other_way = [model_id for model_id in sorted(by_experts) if not match_recipe(
        model_id, types[model_id])[0].prefer_expert_parallel]
    for model_id in other_way:
        print(f"FAIL  {model_id} (type {types[model_id]}): vLLM's recipe shares it out by "
              "its experts: give its family prefer_expert_parallel")
    print(f"      {len(by_experts) - len(other_way)} of {len(by_experts)} models that "
          "vLLM shares out by their experts are served so")
    failed += len(other_way) + check_engines(kinds) + check_tables() + check_misread()
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
