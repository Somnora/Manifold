#!/usr/bin/env python3
"""Do the newest vLLM, SGLang and LeRobot still take what our templates give them?

Our serve templates use the `latest` images. When an engine drops a name, a
server with it does not start: SGLang 1.0 dropped `qwen25` and `glm45`, and
every Qwen model on it failed for three weeks before anybody asked (Phase 221).
LeRobot 0.7 dropped `--wandb.enable` in the same way (Phase 222), and six of the
options that a server job may add were gone as well (Phase 284). Looks at the
parser names of the two engines, at every option that our start scripts pass or
allow, llama.cpp's too, and at the options of the two robot trainings. Reads a
few files of the newest releases. Costs nothing.

    cd backend && uv run python ../scripts/check-engine-names.py
"""

import itertools
import re
import sys
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.model_compiler import FALLBACK_RECIPE, RECIPES  # noqa: E402

TEMPLATES = Path(__file__).resolve().parent.parent / "templates"

# engine: its repository, and the file that lists the names of each kind
ENGINES = {
    "vllm": ("vllm-project/vllm", {
        "tool": "vllm/tool_parsers/__init__.py",
        "reasoning": "vllm/reasoning/__init__.py"}),
    "sglang": ("sgl-project/sglang", {
        "tool": "python/sglang/srt/function_call/parser_names.py",
        "reasoning": "python/sglang/srt/parser/reasoning_parser_names.py"}),
}

# The files that name every option of a server. SGLang's tests keep its two
# equal to the program.
OPTIONS = {
    "vllm": ("vllm-project/vllm", (
        "vllm/engine/arg_utils.py", "vllm/entrypoints/common/cli_args.py")),
    "sglang": ("sgl-project/sglang", (
        "docs/docs/advanced_features/server_arguments.mdx",
        "docs/docs/advanced_features/server_arguments_undocumented.txt")),
    "llamacpp": ("ggml-org/llama.cpp", ("common/arg.cpp",)),
}


def get(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "check-engine-names"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read().decode("utf-8")


def newest(repo: str) -> str:
    """The tag that GitHub's page for the newest release leads to. Its API
    answers only 60 questions an hour, and GitHub's own machines share them."""
    request = urllib.request.Request(
        f"https://github.com/{repo}/releases/latest", method="HEAD",
        headers={"User-Agent": "check-engine-names"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        before, found, tag = answer.url.partition("/releases/tag/")
    if not found:
        sys.exit(f"FAIL  {repo}: its newest release is not to be found")
    return tag


def versions(engine: str, repo: str) -> list[str]:
    """The newest one, and the one that the cluster template is fixed to."""
    cluster = TEMPLATES / f"{engine}-cluster.yaml"
    fixed = cluster.exists() and re.search(
        r"^image: \S+:(v[\d.]+)$", cluster.read_text(encoding="utf-8"), re.M)
    return sorted({newest(repo), *(fixed.groups() if fixed else ())})


def check_options() -> int:
    """Every option that a start script passes, and every one that a job may add
    (`arg_allowlist`). A shortened one counts as missing: Python's argparse takes
    `--tp` for `--tp-size` only until a second option begins like that."""
    failed = 0
    for engine, (repo, files) in OPTIONS.items():
        ours = {}
        for path in sorted(TEMPLATES.glob(f"{engine}-*.yaml")):
            template = yaml.safe_load(path.read_text(encoding="utf-8"))
            texts = [template["command"], *template.get("env", {}).values()]
            for parameter in template["parameters"]:
                texts += parameter.get("arg_allowlist", [])
            for option in re.findall(r"(?<![\w-])--[a-z][\w-]+", "\n".join(texts)):
                ours.setdefault(option, set()).add(path.name)
        for tag in versions(engine, repo):
            text = "\n".join(get(f"https://raw.githubusercontent.com/{repo}/{tag}/{path}")
                             for path in files)
            # "--name"  or  `--name`  or  --name  alone on its line; vLLM makes
            # an option from a field as well:  "    name: type"
            theirs = set(re.findall(r"""["`](--[a-z][\w-]+)["`]""", text))
            theirs |= set(re.findall(r"^(--[a-z][\w-]+)$", text, re.M))
            if engine == "vllm":
                fields = {name.replace("_", "-")
                          for name in re.findall(r"^    ([a-z]\w+): ", text, re.M)}
                theirs |= {f"--{no}{name}" for name in fields for no in ("", "no-")}
            if len(theirs) < 50:
                print(f"FAIL  {engine} {tag}: no list of options in {files[0]}. They "
                      "have moved, or are written differently: correct this script.")
                failed += 1
                continue
            gone = sorted(set(ours) - theirs)
            for option in gone:
                print(f"FAIL  {engine} {tag} has no option {option}, "
                      f"which is in {', '.join(sorted(ours[option]))}")
            failed += len(gone)
            print(f"      {engine} {tag}: {len(ours) - len(gone)} of our {len(ours)} "
                  "options are there")
    return failed


def check_lerobot() -> int:
    """Every option of the robot trainings starts with a field of LeRobot's
    settings (`--steps`, `--policy.path`). What is after the dot is not
    looked at, and `--config_path` belongs to LeRobot's reader of the command."""
    tag = newest("huggingface/lerobot")
    path = "src/lerobot/configs/train.py"
    text = get(f"https://raw.githubusercontent.com/huggingface/lerobot/{tag}/{path}")
    settings = text.partition("class TrainPipelineConfig")[2]
    theirs = set(re.findall(r"^    (\w+): ", settings, re.M))
    if not {"steps", "dataset", "policy"} <= theirs:
        print(f"FAIL  lerobot {tag}: no settings in {path}. They have moved, or "
              "are written differently: correct this script.")
        return 1
    failed = 0
    for name in ("lerobot-act", "smolvla-finetune"):
        template = (TEMPLATES / f"{name}.yaml").read_text(encoding="utf-8")
        ours = set(re.findall(r"(?:^|[ \"])--(\w+)[.=]", template, re.M)) - {"config_path"}
        for option in sorted(ours - theirs):
            print(f"FAIL  lerobot {tag} has no option --{option}, "
                  f"which {name}.yaml gives it")
        failed += len(ours - theirs)
        print(f"      lerobot {tag}: {len(ours & theirs)} of the {len(ours)} "
              f"options of {name} are there")
    return failed


def main() -> int:
    failed = check_lerobot() + check_options()
    for engine, (repo, files) in ENGINES.items():
        for tag, (kind, path) in itertools.product(
                versions(engine, repo), files.items()):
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
