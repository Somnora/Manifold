#!/usr/bin/env python3
"""Which models can the engines only read with the Python from their repo?

Some repos bring a config or a tokenizer as Python files. An engine runs those
only with --trust-remote-code, which Manifold refuses unless policy.yaml permits
it. Many of them do without: transformers or vLLM has a class of its own by now.
NEEDS_REPO_CODE in app/model_compiler.py says which do not, IGNORES_REPO_CODE which
do. A wrong entry blocks a model for no reason; a missing one rents a GPU for a
server that stops at once. In December 2026 Kimi K2.5 to K2.7 were blocked, and
Qwen4 was not (Phase 384).

This script asks the transformers that the newest vLLM accepts to load the
tokenizer of one model of each kind in vLLM's recipes, without the repo's code.
It does the same with every model on the shelves of the Jobs page
(app/model_catalog.py), which promise to start with one click and no token.

Downloads tokenizers, never weights, and deletes each. Costs nothing.

    cd backend && uv run python ../scripts/check-repo-code.py
"""

import ast
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent / "backend"))

from app.model_catalog import MODEL_PRESETS, STUDENT_PRESETS  # noqa: E402
from app.model_compiler import match_recipe, needs_repo_code  # noqa: E402

_spec = importlib.util.spec_from_file_location("families", HERE.parent / "check-model-families.py")
families = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(families)

VLLM = "https://raw.githubusercontent.com/vllm-project/vllm"
TEXT = "Hello, wörld! def f(x): return x**2  # 中文"


def own_configs(release: str) -> set[str]:
    """The model types that vLLM has a config class of its own for."""
    source = families.get(f"{VLLM}/{release}/vllm/transformers_utils/config.py").decode()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_CONFIG_REGISTRY":
            names = set()
            for word in node.value.keywords:
                names |= ({word.arg} if word.arg else
                          {ast.literal_eval(key) for key in word.value.keys})
            return names
    sys.exit("vLLM's list of config classes was not found: correct this script")


def read(model_id: str, name: str) -> dict | None:
    """A JSON file of the repo: {} when it has none or is gated, None when
    HuggingFace did not answer."""
    try:
        return json.loads(families.get(f"https://huggingface.co/{model_id}/resolve/main/{name}"))
    except urllib.error.HTTPError as exc:
        return {} if exc.code in (401, 403, 404) else None
    except (OSError, ValueError):
        return None


def about(model_id: str) -> dict:
    config = read(model_id, "config.json")
    kind = (config or {}).get("model_type")
    recipe, _ = match_recipe(model_id, kind)
    return {"id": model_id, "type": kind, "recipe": recipe, "unread": config is None,
            "config": bool(((config or {}).get("auto_map") or {}).get("AutoConfig"))}


def one_of_each(models: list[dict], shelf: list[str]) -> list[dict]:
    """The models on the shelves and one for each kind of the others: asking for
    all 570 again would be too much for HuggingFace."""
    chosen, seen = [], set()
    for model in models:
        kind = (model["type"], model["recipe"].family, model["config"])
        if model["id"] in shelf or kind not in seen:
            chosen.append(model)
        seen.add(kind)
    return chosen


def why_it_needs_code(model: dict, built_in: set[str], cache: str) -> str | None:
    """What fails without the repo's code, or None. Raises when it was not tried."""
    from transformers import CONFIG_MAPPING, AutoTokenizer, PreTrainedConfig
    known = model["type"] in CONFIG_MAPPING
    if model["config"] and not known and model["type"] not in built_in:
        return "nobody else has its config"
    if not model["tokenizer"]:
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model["id"], trust_remote_code=False, cache_dir=cache,
            **({} if known else {"config": PreTrainedConfig()}))
        if tokenizer.decode(tokenizer.encode(TEXT, add_special_tokens=False)) != TEXT:
            return "its tokenizer changes a text"
        return None
    except ValueError as exc:
        if "custom code" in str(exc) or "instantiate the backend tokenizer" in str(exc):
            return "nobody else has its tokenizer"
        raise
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def main() -> int:
    release = families.newest("vllm-project/vllm")
    if importlib.util.find_spec("transformers") is None:
        wants = re.search(r"^transformers\s*([^#\n]+)",
                          families.get(f"{VLLM}/{release}/requirements/common.txt").decode(), re.M)
        return subprocess.run(
            ["uv", "run", "--with", "transformers" + wants[1].replace(" ", ""),
             "--with", "tiktoken", "--with", "sentencepiece", "python", str(HERE)],
            env={**os.environ, "HF_HUB_DISABLE_TELEMETRY": "1", "TRANSFORMERS_VERBOSITY": "error",
                 "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"},
            check=False).returncode
    import transformers
    print(f"      transformers {transformers.__version__}, vLLM {release}")
    built_in = own_configs(release)
    shelf = [p["model_id"] for p in MODEL_PRESETS + STUDENT_PRESETS]
    with ThreadPoolExecutor(8) as pool:
        models = list(pool.map(about, dict.fromkeys([*shelf, *(
            name for recipe in families.recipe_files() for name in families.models_in(recipe))])))

    unread = [m["id"] for m in models if m["unread"]]
    kinds = one_of_each([m for m in models if not m["unread"]], shelf)
    failed, needing = 0, 0
    with tempfile.TemporaryDirectory() as folder:
        for model in kinds:
            try:
                tokenizer = read(model["id"], "tokenizer_config.json")
                if tokenizer is None:
                    raise OSError("HuggingFace did not answer")
                model["tokenizer"] = bool(tokenizer.get("auto_map"))
                why = why_it_needs_code(model, built_in, folder + "/hub")
            except Exception as exc:  # noqa: BLE001 - one model, not the check
                print(f"      {model['id']} could not be tried: {str(exc)[:120]!r}")
                unread.append(model["id"])
                continue
            needing += bool(why)
            ours = needs_repo_code({
                "model_type": model["type"], "custom_tokenizer": model["tokenizer"],
                "custom_code": model["config"] or model["tokenizer"]}, model["recipe"])
            if model["id"] in shelf and why:
                failed += 1
                print(f"FAIL  {model['id']} is on the shelf and does not start: {why}")
            elif ours is None:              # the plan says that we do not know
                print(f"      {model['id']} ({model['type']}) "
                      f"{'needs' if why else 'does without'} its repo's code, and we "
                      "say that we do not know")
            elif why and not ours:
                failed += 1
                print(f"FAIL  {model['id']} needs its repo's code ({why}): add "
                      f"{str(model['type']).lower()!r} to NEEDS_REPO_CODE")
            elif ours and not why:
                failed += 1
                print(f"FAIL  {model['id']} does without its repo's code: take "
                      f"{str(model['type']).lower()!r} out of NEEDS_REPO_CODE")
    print(f"\n{len(models)} models, {len(kinds)} tried: {needing} need their repo's "
          f"code; {len(unread)} could not be read")
    if len(unread) > 20:
        failed += 1
        print("FAIL  too many could not be read to say anything")
    print("all checks passed" if not failed else f"{failed} checks failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
