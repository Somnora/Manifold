#!/usr/bin/env python3
"""Do the newest vLLM and SGLang still take the parser names that we give them?

Our serve templates use the `latest` images. When an engine drops a name, a
server with it does not start: SGLang 1.0 dropped `qwen25` and `glm45`, and
every Qwen model on it failed for three weeks before anybody asked (Phase 221).
Reads four small files of the engines' newest releases. Costs nothing.

    cd backend && uv run python ../scripts/check-engine-names.py
"""

import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.model_compiler import FALLBACK_RECIPE, RECIPES  # noqa: E402

# engine: its repository, and the file that lists the names of each kind
ENGINES = {
    "vllm": ("vllm-project/vllm", {
        "tool": "vllm/tool_parsers/__init__.py",
        "reasoning": "vllm/reasoning/__init__.py"}),
    "sglang": ("sgl-project/sglang", {
        "tool": "python/sglang/srt/function_call/parser_names.py",
        "reasoning": "python/sglang/srt/parser/reasoning_parser_names.py"}),
}


def get(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "check-engine-names"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read().decode("utf-8")


def main() -> int:
    failed = 0
    for engine, (repo, files) in ENGINES.items():
        tag = json.loads(get(
            f"https://api.github.com/repos/{repo}/releases/latest"))["tag_name"]
        for kind, path in files.items():
            text = get(f"https://raw.githubusercontent.com/{repo}/{tag}/{path}")
            # "name": (...),  or  name="name",  or  "name",
            theirs = set(re.findall(r'^ +(?:name=)?"([\w.-]+)"(?:: \(|,$)', text, re.M))
            if len(theirs) < 10:
                print(f"FAIL  {engine} {tag}: no list of names in {path}. It has "
                      "moved, or is written differently: correct this script.")
                failed += 1
                continue
            if engine == "sglang":
                theirs.add("auto")
            ours = {getattr(recipe, f"{engine}_{kind}_parser")
                    for recipe in (*RECIPES, FALLBACK_RECIPE)} - {""}
            for name in sorted(ours - theirs):
                families = [recipe.family for recipe in (*RECIPES, FALLBACK_RECIPE)
                            if getattr(recipe, f"{engine}_{kind}_parser") == name]
                print(f"FAIL  {engine} {tag} has no {kind} parser {name!r}, "
                      f"which we give to {', '.join(families)}")
            failed += len(ours - theirs)
            print(f"      {engine} {tag}: {len(ours & theirs)} of our {len(ours)} "
                  f"{kind} parser names are there")
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
