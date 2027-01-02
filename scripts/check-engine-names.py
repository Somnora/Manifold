#!/usr/bin/env python3
"""Do the newest vLLM, SGLang, LeRobot and Axolotl still take what we give them?

Our serve templates use the `latest` images. When an engine drops a name, a
server with it does not start: SGLang 1.0 dropped `qwen25` and `glm45`, and
every Qwen model on it failed for three weeks before anybody asked (Phase 221).
LeRobot 0.7 dropped `--wandb.enable` in the same way (Phase 222), and six of the
options that a server job may add were gone as well (Phase 284). Looks at the
parser names of the two engines, at every option that our start scripts pass or
allow, llama.cpp's too, at the options of the two robot trainings, and at the
settings and dataset types of a training with Axolotl: it had dropped `sharegpt`,
which the export of agent runs still named (Phase 286). And whether llama.cpp
still tells the model of a repo from the files beside it as we do (Phase 393). And
which GPUs vLLM and SGLang take for quantized files (Phase 598), and which one is the
oldest that their images have code for (Phase 604), and with which GPU drivers the
images start (Phase 606).
Reads a few files of the newest releases. Costs nothing.

    cd backend && uv run python ../scripts/check-engine-names.py
"""

import ast
import itertools
import json
import re
import sys
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app import distill  # noqa: E402
from app.engine_options import unknown_parser  # noqa: E402
from app.harness import distill_export  # noqa: E402
from app.hf_lookup import GGUF_DEFAULT_TAGS, GGUF_HELPERS  # noqa: E402
from app.image_checker import parse_image_ref  # noqa: E402
from app.model_compiler import (  # noqa: E402
    _READS_FORM, CUDA_DRIVER, ENGINE_MIN_CAPABILITY, FALLBACK_RECIPE, IMAGE_DRIVER, LLAMACPP_HAS, QUANT_MIN_CAPABILITY, QUANT_NOT_READ,
    RECIPES, starts_with_driver)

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

# Where an engine says which GPUs it takes for files that are quantized already:
# the folder, and the file and class for each method of QUANT_MIN_CAPABILITY.
_SCHEMES = "compressed_tensors/schemes/compressed_tensors_"
MINIMUMS = {
    "vllm": ("vllm/model_executor/layers/quantization/", {
        "fp8": ("fp8.py", "Fp8Config"),
        "fbgemm_fp8": ("fbgemm_fp8.py", "FBGEMMFp8Config"),
        "mxfp4": ("mxfp4.py", "Mxfp4Config"),
        "awq": ("auto_awq.py", "AutoAWQConfig"),
        "gptq": ("auto_gptq.py", "AutoGPTQConfig"),
        "compressed-tensors/fp8": (_SCHEMES + "w8a16_fp8.py", "CompressedTensorsW8A16Fp8"),
        "compressed-tensors/int4": (_SCHEMES + "wNa16.py", "CompressedTensorsWNA16"),
        "compressed-tensors/nvfp4": (_SCHEMES + "w4a4_nvfp4.py", "CompressedTensorsW4A4Fp4"),
        "compressed-tensors/mxfp4": (_SCHEMES + "w4a4_mxfp4.py", "CompressedTensorsW4A4Mxfp4"),
        "modelopt/fp8": ("modelopt.py", "ModelOptFp8Config"),
        "modelopt/nvfp4": ("modelopt.py", "ModelOptNvFp4Config"),
        "modelopt/mixed": ("modelopt.py", "ModelOptMixedPrecisionConfig")}),
    "sglang": ("python/sglang/srt/layers/quantization/", {
        "fp8": ("fp8.py", "Fp8Config"),
        "mxfp4": ("mxfp4.py", "Mxfp4Config"),
        "awq": ("awq/awq.py", "AWQConfig"),
        "gptq": ("gptq/gptq.py", "GPTQConfig"),
        "compressed-tensors/int4": (_SCHEMES + "wNa16.py", "CompressedTensorsWNA16"),
        "compressed-tensors/mxfp4": (_SCHEMES + "w4a16_mxfp4.py", "CompressedTensorsW4A16Mxfp4"),
        "modelopt/fp8": ("modelopt_quant.py", "ModelOptFp8Config"),
        "modelopt/nvfp4": ("modelopt_quant.py", "ModelOptFp4Config"),
        # What it says of a mixed file is what it says of an NVFP4 one.
        "modelopt/mixed": ("modelopt_quant.py", "ModelOptFp4Config")}),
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


def names_in(python: str) -> set[str]:
    """The fields of every class in a file, the other names that they go by, and
    what the file itself defines."""
    tree = ast.parse(python)
    fields = [field for one in ast.walk(tree) if isinstance(one, ast.ClassDef)
              for field in one.body if isinstance(field, ast.AnnAssign)]
    found = {field.target.id for field in fields if isinstance(field.target, ast.Name)}
    found |= {given.value.value for field in fields for given in ast.walk(field)
              if isinstance(given, ast.keyword) and given.arg == "alias"
              and isinstance(given.value, ast.Constant)}
    found |= {one.name for one in tree.body if isinstance(one, ast.FunctionDef)}
    return found | {target.id for one in tree.body if isinstance(one, ast.Assign)
                    for target in one.targets if isinstance(target, ast.Name)}


def check_axolotl() -> int:
    """The settings that a generated training config may have, those that come
    with an export of agent runs, and the types of dataset that both name. A
    setting that Axolotl does not know is dropped in silence, a type that it does
    not know ends the job."""
    repo = "axolotl-ai-cloud/axolotl"
    settings = set(distill.ALLOWED_KEYS)
    of_dataset = set(distill.ALLOWED_DATASET_KEYS)
    types = set(distill.DATASET_TYPES)
    for fmt in distill_export.SUPPORTED_FORMATS:
        for stage in distill_export.build_distillation_recipe(
                dataset_name="d.jsonl", fmt=fmt)["stages"][:1]:
            config = yaml.safe_load(stage["axolotl_config_yaml"])
            dataset = config["datasets"][0]
            settings |= set(config)
            of_dataset |= set(dataset)
            types.add(("dpo/" if config.get("rl") == "dpo" else "") + dataset["type"])
    # The job's image is built from `main`, not from a release.
    failed = 0
    for tag in (newest(repo), "main"):
        source = f"https://raw.githubusercontent.com/{repo}/{tag}/src/axolotl"
        theirs = {name: names_in(get(f"{source}/utils/schemas/{name}.py")) for name in (
            "config", "model", "peft", "training", "deprecated", "datasets")}
        data = theirs.pop("datasets")
        gone = [f"setting {name}" for name in sorted(settings - set().union(*theirs.values()))]
        gone += [f"dataset setting {name}" for name in sorted(of_dataset - data)]
        # A few old types stand in this file ("alpaca": ...), every other one is a
        # file of its own.
        old = set(re.findall(r'"(\w+)": ', get(f"{source}/utils/data/wrappers.py")))
        for name in sorted(types - old):
            path, _, function = name.partition(".")
            try:
                there = names_in(get(f"{source}/prompt_strategies/{path}.py"))
            except urllib.error.HTTPError as answer:
                if answer.code != 404:
                    raise
                there = set()
            if (function or "load") not in there:
                gone.append(f"dataset type {name.rpartition('/')[2]}")
        for name in gone:
            print(f"FAIL  axolotl {tag} has no {name}")
        failed += len(gone)
        total = len(settings) + len(of_dataset) + len(types)
        print(f"      axolotl {tag}: {total - len(gone)} of our {total} settings and "
              "dataset types are there")
    return failed


def check_llamacpp_kinds() -> int:
    """Whether our list of what llama.cpp has code for is about as long as its own.
    It learns one every week, and that alone is no fault: a plan refuses only what is
    no language model, and says of the others that it does not know."""
    tag = newest("ggml-org/llama.cpp")
    text = get("https://raw.githubusercontent.com/ggml-org/llama.cpp/"
               f"{tag}/src/llama-arch.cpp")
    theirs = set(re.findall(r'\{ *LLM_ARCH_\w+, *"([\w.-]+)" *\}', text))
    new = sorted(theirs - LLAMACPP_HAS)
    wrong = len(theirs) < 100 or len(new) >= 10
    print(f"{'FAIL ' if wrong else '     '} llamacpp {tag}: has code for {len(theirs)} "
          f"kinds of model" + (f", not in LLAMACPP_HAS: {', '.join(new)}" if new else
                               ", all in LLAMACPP_HAS"))
    return int(wrong)


def check_gguf_files() -> int:
    """Which file of a repo llama-server loads. When it learns of one more kind of
    helper, a plan can count that file as the model."""
    path = "common/download.cpp"
    tag = newest("ggml-org/llama.cpp")
    text = get(f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{tag}/{path}")
    helpers = set(re.findall(r'^ +\{ "\w+", +"([\w-]+)", +(?:true|false),', text, re.M))
    helpers |= set(re.findall(r'filename\.find\("(\w+)"\) == std::string::npos', text))
    tags = re.search(r"^ +tags = \{([^}]+)\};", text, re.M)
    theirs = tuple(re.findall(r'"(\w+)"', tags[1])) if tags else ()
    if helpers == set(GGUF_HELPERS) and theirs == GGUF_DEFAULT_TAGS:
        print(f"      llamacpp {tag}: takes the same files for a model as we do")
        return 0
    print(f"FAIL  llamacpp {tag}: {path} names the helpers {sorted(helpers)} and the "
          f"quants {list(theirs)}, and we have {sorted(GGUF_HELPERS)} and "
          f"{list(GGUF_DEFAULT_TAGS)} in hf_lookup.py")
    return 1


def check_quantized() -> int:
    """Which GPUs an engine takes for files that are quantized already: our numbers
    are the ones in its source. And whether it reads what we say it does not."""
    failed = 0
    for engine, (folder, places) in MINIMUMS.items():
        repo = ENGINES[engine][0]
        ours = QUANT_MIN_CAPABILITY[engine]
        for method in sorted(set(ours) ^ set(places)):
            print(f"FAIL  {engine}: {method} is not in both QUANT_MIN_CAPABILITY and this script")
            failed += 1
        for tag in versions(engine, repo):
            source, right = f"https://raw.githubusercontent.com/{repo}/{tag}/{folder}", 0
            for method in sorted(set(ours) & set(places)):
                path, name = places[method]
                theirs = {number.value
                          for config in ast.walk(ast.parse(get(source + path)))
                          if isinstance(config, ast.ClassDef) and config.name == name
                          for function in config.body
                          if getattr(function, "name", "") == "get_min_capability"
                          for returned in ast.walk(function) if isinstance(returned, ast.Return)
                          for number in ast.walk(returned) if isinstance(number, ast.Constant)}
                if ours[method] in theirs:
                    right += 1
                    continue
                print(f"FAIL  {engine} {tag} wants {sorted(theirs) or 'nothing we can read'} "
                      f"for {method} ({name} in {path}), and we say {ours[method]}")
                failed += 1
            print(f"      {engine} {tag}: {right} of our {len(ours)} GPU minimums for "
                  f"quantized files are right")
            reads = set(re.findall(r'"([\w-]+)"', get(source + "__init__.py"))) & set(
                QUANT_NOT_READ[engine])
            if engine == "sglang":      # it has the code, and wants an option of ours
                reads -= {"bitsandbytes"}
            if reads:
                print(f"FAIL  {engine} {tag} reads {reads} now: take it out of QUANT_NOT_READ")
                failed += 1
    return failed


def check_oldest_gpu() -> int:
    """The oldest GPU that each engine's image has code for. vLLM's Dockerfile lists
    them; SGLang's names its CUDA, and PyTorch for CUDA 13 begins at Turing (7.5)."""
    failed = 0
    for engine, path in (("vllm", "docker/Dockerfile"), ("sglang", "docker/Dockerfile")):
        repo = ENGINES[engine][0]
        for tag in versions(engine, repo):
            text = get(f"https://raw.githubusercontent.com/{repo}/{tag}/{path}")
            listed = re.search(r"^ARG torch_cuda_arch_list='([\d.]+)", text, re.M)
            cuda = re.search(r"^ARG CUDA_VERSION=(\d+)", text, re.M)
            theirs = (round(float(listed[1]) * 10) if listed
                      else 75 if cuda and cuda[1] == "13" else None)
            if theirs == ENGINE_MIN_CAPABILITY[engine]:
                print(f"      {engine} {tag}: its image begins at the GPU we say")
                continue
            print(f"FAIL  {engine} {tag}: its image begins at {theirs or 'a GPU we cannot read'}, "
                  f"and we say {ENGINE_MIN_CAPABILITY[engine]}")
            failed += 1
    return failed


def image_settings(image: str) -> dict[str, str]:
    """The environment that an image sets, read from its registry without a download."""
    host, repo, tag = parse_image_ref(image)
    login = ("https://auth.docker.io/token?service=registry.docker.io&"
             if host == "registry-1.docker.io" else f"https://{host}/"
             f"{'proxy_auth' if host == 'nvcr.io' else 'token'}?")
    token = json.loads(get(f"{login}scope=repository:{repo}:pull"))["token"]

    def ask(what: str) -> dict:
        request = urllib.request.Request(f"https://{host}/v2/{repo}/{what}", headers={
            "Authorization": f"Bearer {token}", "User-Agent": "check-engine-names",
            "Accept": "application/vnd.oci.image.index.v1+json, "
                      "application/vnd.docker.distribution.manifest.list.v2+json, "
                      "application/vnd.oci.image.manifest.v1+json, "
                      "application/vnd.docker.distribution.manifest.v2+json"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            return json.loads(answer.read())
    manifest = ask(f"manifests/{tag}")
    if "manifests" in manifest:
        manifest = ask("manifests/" + next(
            one["digest"] for one in manifest["manifests"]
            if one["platform"]["architecture"] == "amd64"))
    config = ask(f"blobs/{manifest['config']['digest']}")["config"]
    return dict(line.split("=", 1) for line in config.get("Env") or [])


def starts_with(asks: str, cuda: float, driver: int, brand: str) -> bool:
    """NVIDIA's own rule for NVIDIA_REQUIRE_CUDA: one of the parts between spaces has to
    hold, with everything in it that stands between commas."""
    has = {"cuda": cuda, "driver": driver}

    def holds(condition: str) -> bool:
        name, how, value = re.fullmatch(r"(\w+)(>=|<|=)([\w.]+)", condition).groups()
        if name == "brand":
            return value == brand
        return has[name] >= float(value) if how == ">=" else has[name] < float(value)
    return any(all(map(holds, part.split(","))) for part in asks.split())


def check_drivers() -> int:
    """With which GPU drivers the image of each template starts: what it says itself,
    against our table."""
    failed = 0
    images = {yaml.safe_load(path.read_text(encoding="utf-8"))["image"]
              for path in TEMPLATES.glob("*.yaml")}
    for image in sorted(images | {*IMAGE_DRIVER}):
        asks = image_settings(image).get("NVIDIA_REQUIRE_CUDA", "")
        wrong = [f"{driver} on a {card}" for cuda, driver in CUDA_DRIVER.items()
                 for brand, card in (("tesla", "A100"), ("geforcertx", "RTX4090"))
                 if (not asks or starts_with(asks, cuda, driver, brand))
                 != starts_with_driver(image, driver, cuda, card)]
        if wrong or image not in images:
            print(f"FAIL  {image}: " + (
                f"IMAGE_DRIVER is wrong for driver {', '.join(wrong)}" if wrong
                else "no template has this image any more"))
            failed += 1
        else:
            print(f"      {image} starts with the GPU drivers that we say")
    return failed


def main() -> int:
    failed = (check_lerobot() + check_axolotl() + check_options() + check_gguf_files()
              + check_llamacpp_kinds() + check_quantized()
              + check_oldest_gpu() + check_drivers())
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
            if kind == "tool":
                ours |= {pair[engine == "sglang"] for pair in _READS_FORM.values()} - {None}
            for name in sorted(ours - theirs):
                families = [recipe.family for recipe in (*RECIPES, FALLBACK_RECIPE)
                            if getattr(recipe, f"{engine}_{kind}_parser") == name]
                print(f"FAIL  {engine} {tag} has no {kind} parser {name!r}, "
                      "which we give to "
                      f"{', '.join(families) or 'models whose template says so'}")
            failed += len(ours - theirs)
            print(f"      {engine} {tag}: {len(ours & theirs)} of our {len(ours)} "
                  f"{kind} parser names are there")
            # What a person may write beside ours. A release with more is no fault: the
            # advice names the version that it is about.
            listed = "tool_call_parser" if kind == "tool" else "reasoning_parser"
            keys = theirs if engine == "sglang" else set(
                re.findall(r'^ +"([\w.-]+)": \(', text, re.M))
            new = sorted(name for name in keys if unknown_parser(engine, listed, name))
            if new:
                print(f"NEW   {engine} {tag} has parsers that PARSERS in "
                      f"engine_options.py lacks: {', '.join(new)}")
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
