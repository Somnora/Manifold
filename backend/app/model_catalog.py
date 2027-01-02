"""The models on the shelves of the Jobs page: a click fills in the form.

Only models that vLLM's newest release loads with no HuggingFace token are here, so
that a click and a start "just work" the first time. scripts/check-shelf.py asks
HuggingFace about each of them every Monday: whether it is still there and not
gated, and whether it fits its group's card at the context that is filled in (Phase
386). None may need the Python from its repo either, which Manifold refuses by
default: scripts/check-repo-code.py tries all of them on Mondays (Phase 384).

Chosen on 2026-12-31 (Phase 586), when the shelf had fallen a year behind. What a
model has to have to stand here:
- Few active parameters for what it can do. A mixture of experts (MoE) reads all of
  its weights into memory and uses a few of them for each word, so it answers much
  faster than a dense model of the same size.
- Files from whoever made the model, or from NVIDIA or Red Hat, who write the tools
  that vLLM's quantized files are made with.
- A recipe or a card that names vLLM, and files that its group's card can read.
  NVIDIA's NVFP4 files are for Hopper and Blackwell, so the A100 has Int4 instead.

Not here, and why:
- Qwen4-35B-A3B, the most efficient model for one GPU: its tokenizer is Python in
  its repo. It can be typed, and the owner of the launch policy can allow it.
- Kimi K3.1 Pro: larger than eight B200.
- GLM-5.4 and MiniMax M3.1 Flash: not in vLLM's newest release, or not yet tried
  there on a card that we can rent.

A model that fills its card names its own `max_context`. vllm-serve's own is 32768
(Phase 115), and vLLM does not start when one conversation of that length does not
fit beside the weights. No measurement stands behind any of this: it is our planner's
arithmetic (model_compiler.py) over the real configs, and vLLM's own recipes.
"""

from .estimates import parse_vram_gb
from .model_compiler import GPU_ARCH_CAPABILITY, gpu_arch, match_recipe, parsers_by_name

# What each group runs on, the smallest first. `cuda`: the compute capability from
# which on its machines are counted: 80 (A10, A100) for the 16-bit numbers that these
# models have, 90 (H100) where vLLM's recipes name nothing older. An A100 reads FP8
# files too, only slower.
SIZES = [
    {"tier": "A10 24GB", "gpus": 1, "gpu_gb": 24, "like": "A10", "cuda": 80},
    {"tier": "A100 40GB", "gpus": 1, "gpu_gb": 40, "like": "A100", "cuda": 80},
    {"tier": "H100 80GB", "gpus": 1, "gpu_gb": 80, "like": "H100", "cuda": 90},
    {"tier": "8x H100 640GB", "gpus": 8, "gpu_gb": 80, "like": "H100", "cuda": 90},
    {"tier": "8x B200 1.4TB", "gpus": 8, "gpu_gb": 180, "like": "B200", "cuda": 90},
]

# `released`: the month in which these files were published on HuggingFace.
# `recommended`: the one to begin with in its group.
# `vram_gib`: a practical floor for all GPUs together, not a theoretical one.
# `sglang`: it stands on the shelf of sglang-serve too, with what is different there
# (Phase 601). Only what SGLang's own cookbook starts with options that our template
# has, on GPUs like these, read on 2026-12-31. Our planner would let nine more pass.
# But Ergo has an image of its own there, Kimi runs the Python from its repo, the two
# Flash models for eight H100 take options for their experts, gpt-oss 120B gets eight
# GPUs, and nothing is said about the 4-bit files.
MODEL_PRESETS = [
    # -- one GPU with 24 GB ----------------------------------------------------
    {
        "label": "MiniCPM5 15B",
        "model_id": "openbmb/MiniCPM5-15B-A2.5B-GPTQ",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2026-11",
        "license": "Apache-2.0",
        "recommended": True,
        "note": "Fast for what it can do: 15B, of which 2.5B work on each word. "
                "Calls tools.",
    },
    {
        "label": "gpt-oss 20B",
        "model_id": "openai/gpt-oss-20b",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2025-08",
        "license": "Apache-2.0",
        "note": "OpenAI's open model. Older, and very widely used.",
        "sglang": {"recommended": True},
    },
    {
        "label": "Gemma 4 12B",
        "model_id": "google/gemma-4-12B-it-qat-w4a16-ct",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2026-06",
        "license": "Apache-2.0",
        "note": "Google's. Reads pictures too. Google itself made these 4-bit files.",
    },
    {
        "label": "Qwen3.5 4B",
        "model_id": "Qwen/Qwen3.5-4B",
        "vram_gib": 16,
        "tier": "A10 24GB",
        "released": "2026-02",
        "license": "Apache-2.0",
        "note": "Small and quick to load. Reads pictures too.",
        "sglang": {},
    },
    {
        "label": "MiniCPM5 2B",
        "model_id": "openbmb/MiniCPM5-2B",
        "vram_gib": 12,
        "tier": "A10 24GB",
        "released": "2026-09",
        "license": "Apache-2.0",
        "note": "The smallest here that calls tools.",
        "sglang": {},
    },
    # -- one GPU with 40 GB ----------------------------------------------------
    {
        "label": "Qwen3.8 27B (Int4)",
        "model_id": "RedHatAI/Qwen3.8-27B-INT4",
        "vram_gib": 40,
        "tier": "A100 40GB",
        "released": "2026-08",
        "license": "Apache-2.0",
        "recommended": True,
        "note": "Good at code, reads pictures. Red Hat's 4-bit files of Qwen's "
                "27B.",
    },
    {
        "label": "Qwen3.5 35B-A3B (Int4)",
        "model_id": "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
        "vram_gib": 40,
        "tier": "A100 40GB",
        "released": "2026-03",
        "license": "Apache-2.0",
        "note": "Much faster than the 27B, for many requests at once: 3B work on "
                "each word.",
    },
    {
        "label": "Qwen3.5 9B",
        "model_id": "Qwen/Qwen3.5-9B",
        "vram_gib": 40,
        "tier": "A100 40GB",
        "released": "2026-02",
        "license": "Apache-2.0",
        "note": "In full precision, with room for long documents. Reads pictures.",
        "sglang": {"recommended": True},
    },
    # -- one GPU with 80 GB ----------------------------------------------------
    {
        "label": "Qwen3.6 35B-A3B",
        "model_id": "Qwen/Qwen3.6-35B-A3B-FP8",
        "vram_gib": 80,
        "tier": "H100 80GB",
        "released": "2026-04",
        "license": "Apache-2.0",
        "recommended": True,
        "note": "Fast and good at code: 3B of its 35B work on each word. Reads "
                "pictures.",
        "sglang": {},
    },
    {
        "label": "Nemotron Cascade 3 30B",
        "model_id": "nvidia/Nemotron-Labs-Cascade-3-30B-A3B",
        "vram_gib": 80,
        "tier": "H100 80GB",
        "released": "2026-12",
        "license": "OpenMDW-1.1",
        "note": "NVIDIA's newest for coding agents: 3B of its 30B work on each "
                "word.",
    },
    {
        "label": "Qwen3.8 27B",
        "model_id": "Qwen/Qwen3.8-27B",
        "vram_gib": 80,
        "tier": "H100 80GB",
        "released": "2026-08",
        "license": "Apache-2.0",
        "note": "Slower and stronger. In full precision, reads pictures.",
        "sglang": {},
    },
    {
        "label": "gpt-oss 120B",
        "model_id": "openai/gpt-oss-120b",
        "vram_gib": 80,
        "tier": "H100 80GB",
        "released": "2025-08",
        "license": "Apache-2.0",
        "note": "OpenAI's large open model. Older, and very widely used.",
    },
    # -- a machine with 8 GPUs of 80 GB ------------------------------------------
    {
        "label": "GLM-5.3 Flash",
        "model_id": "zai-org/GLM-5.3-Flash",
        "vram_gib": 640,
        "tier": "8x H100 640GB",
        "released": "2026-08",
        "license": "MIT",
        "recommended": True,
        "note": "Z.ai's 320B, of which 18B work on each word. Reads pictures.",
        "parameters": {"tensor_parallel": 8},
    },
    {
        "label": "DeepSeek V4.1 Flash",
        "model_id": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
        "vram_gib": 640,
        "tier": "8x H100 640GB",
        "released": "2026-12",
        "license": "MIT",
        "note": "DeepSeek's newest. 510 GB to download, part of which stays in the "
                "machine's ordinary memory.",
        "parameters": {"tensor_parallel": 8},
    },
    {
        "label": "Qwen3.8 Flash Next",
        "model_id": "Qwen/Qwen3.8-Flash-Next-FP8",
        "vram_gib": 640,
        "tier": "8x H100 640GB",
        "released": "2026-08",
        "license": "Qwen Community 1.0",
        "note": "The fastest of these: 6B work on each word. Reads pictures.",
        "parameters": {"tensor_parallel": 8},
    },
    # -- a machine with 8 GPUs of 180 GB -----------------------------------------
    {
        "label": "Amazon Ergo",
        "model_id": "Amazon-FMR/Ergo",
        "vram_gib": 1440,
        "tier": "8x B200 1.4TB",
        "released": "2026-11",
        "license": "Amazon Ergo Open-Weights",
        "recommended": True,
        "note": "Amazon's 1.1T for code and agents, of which 55B work on each word. "
                "Text only. 626 GB to download.",
        "parameters": {"tensor_parallel": 8},
    },
    {
        "label": "GLM-5.3",
        "model_id": "zai-org/GLM-5.3",
        "vram_gib": 1440,
        "tier": "8x B200 1.4TB",
        "released": "2026-08",
        "license": "GLM-5.3",
        "note": "Z.ai's 753B for code and long tasks. 756 GB to download.",
        "parameters": {"tensor_parallel": 8},
        "sglang": {"recommended": True,
                   "parameters": {"tensor_parallel": 8, "mem_fraction_static": 0.8}},
    },
    {
        "label": "Kimi K2.7 Code",
        "model_id": "moonshotai/Kimi-K2.7-Code",
        "vram_gib": 1440,
        "tier": "8x B200 1.4TB",
        "released": "2026-06",
        "license": "Modified MIT",
        "note": "Moonshot's 1T for code, of which 32B work on each word. Reads "
                "pictures.",
        "parameters": {"tensor_parallel": 8},
    },
]


# The same for llamacpp-serve (Phase 603): GGUF files, whose quant makes a model as
# small as a GPU needs it. `model_id` goes into the job's field `model`.
# `only_here`: vLLM and SGLang do not run it as it is: Qwen4's tokenizer is Python in its
# repo, and the pictures of Muse Glimmer 1.5 they read wrongly (NOT_READ_YET in
# model_compiler.py). Whoever leaves the program to Manifold is shown it as well (Phase 611).
GGUF_PRESETS = [
    {
        "label": "MiniCPM5 15B",
        "model_id": "openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2026-11",
        "license": "Apache-2.0",
        "recommended": True,
        "note": "Fast for what it can do: 15B, of which 2.5B work on each word. "
                "Calls tools.",
    },
    {
        "label": "Muse Glimmer 1.5 30B",
        "model_id": "meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2026-12",
        "license": "Apache-2.0",
        "only_here": True,
        "note": "Meta's, for agents and code. Large for 24 GB, so slower. Reads "
                "pictures. Run by llama.cpp.",
    },
    {
        "label": "Gemma 4 12B",
        "model_id": "google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2026-06",
        "license": "Apache-2.0",
        "note": "Google's own 4-bit files. Reads pictures too.",
    },
    {
        "label": "gpt-oss 20B",
        "model_id": "ggml-org/gpt-oss-20b-GGUF:MXFP4",
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2025-08",
        "license": "Apache-2.0",
        "note": "OpenAI's open model. Older, and very widely used.",
    },
    {
        "label": "Qwen4 35B-A3B",
        "model_id": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
        "vram_gib": 40,
        "tier": "A100 40GB",
        "released": "2026-12",
        "license": "Apache-2.0",
        "recommended": True,
        "only_here": True,
        "note": "New, and fast: 3B of its 35B work on each word. Run by llama.cpp, "
                "not by vLLM or SGLang.",
    },
    {
        "label": "Qwen3.8 27B",
        "model_id": "ggml-org/Qwen3.8-27B-GGUF:Q4_K_M",
        "vram_gib": 40,
        "tier": "A100 40GB",
        "released": "2026-08",
        "license": "Apache-2.0",
        "note": "Careful and slower: all of its 27B work on each word.",
    },
    {
        "label": "Qwen3.6 35B-A3B",
        "model_id": "ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M",
        "vram_gib": 40,
        "tier": "A100 40GB",
        "released": "2026-04",
        "license": "Apache-2.0",
        "note": "Good at code, and fast: 3B of its 35B work on each word.",
    },
    {
        "label": "Qwen4 35B-A3B, 8-bit",
        "model_id": "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0",
        "vram_gib": 80,
        "tier": "H100 80GB",
        "released": "2026-12",
        "license": "Apache-2.0",
        "recommended": True,
        "only_here": True,
        "note": "3B of its 35B work on each word, and 8 bits lose almost nothing. "
                "Run by llama.cpp.",
    },
    {
        "label": "gpt-oss 120B",
        "model_id": "ggml-org/gpt-oss-120b-GGUF:MXFP4",
        "vram_gib": 80,
        "tier": "H100 80GB",
        "released": "2025-08",
        "license": "Apache-2.0",
        "note": "OpenAI's large open model. Older, and very widely used.",
    },
]


def presets(engine: str = "vllm") -> list[dict]:
    """The shelf as the Jobs page fills it in: each model with the parsers of
    its family, the ones that a deployment gives it. vllm-serve alone takes
    hermes for tool calls and none for thoughts. Most of these models think, so
    their thoughts stood in every answer, and the tool calls of 11 of them
    arrived as plain text (Phase 373). A family whose experts vLLM shares out over
    the GPUs gets that too, as in a deployment (Phase 586): Ergo has no other way.

    For SGLang there are fewer models, and it calls the parsers by other names.
    "auto", when Manifold is to choose the program: those of vLLM, and what only
    llama.cpp runs."""
    if engine == "auto":
        return presets("vllm") + [{**preset, "recommended": False}
                                  for preset in only_llamacpp("vllm")]
    if engine == "llamacpp":        # it reads the parsers out of the file itself
        return [{**preset, "parameters": {}} for preset in GGUF_PRESETS]
    shelf = []
    for preset in MODEL_PRESETS:
        different = preset.get("sglang") if engine == "sglang" else {}
        if different is None:
            continue
        listed = {**preset, **different}
        listed.pop("sglang", None)
        shelf.append({**listed, "parameters": {
            **(parsers_by_name(listed["model_id"]) or {}).get(engine, {}),
            **(_shares_experts(listed) if engine == "vllm" else {}),
            **listed.get("parameters", {})}})
    return shelf


def only_llamacpp(engine: str) -> list[dict]:
    """What the shelf of another engine lacks because only llama.cpp runs it. Whoever
    looks for the newest model there is told where it is (Phase 615)."""
    return ([preset for preset in presets("llamacpp") if preset.get("only_here")]
            if engine in ("vllm", "sglang") else [])


def sizes(engine: str = "vllm") -> list[dict]:
    """The groups in which this engine has a model."""
    filled = {preset["tier"] for preset in presets(engine)}
    return [size for size in SIZES if size["tier"] in filled]


def _shares_experts(preset: dict) -> dict:
    several = preset.get("parameters", {}).get("tensor_parallel", 1) > 1
    recipe, _ = match_recipe(preset["model_id"], None)
    return {"enable_expert_parallel": True} if several and recipe.prefer_expert_parallel else {}


# The jobs that have models to start with, and the engine that each one runs.
ENGINE_OF = {"vllm-serve": "vllm", "sglang-serve": "sglang", "llamacpp-serve": "llamacpp"}


def models_to_start_with(template: str) -> dict:
    """The shelf for an agent that reads the list of jobs: the names by the GPUs they
    need, the recommended one first. Without it an agent takes a model that it knows,
    which is a year older than itself (Phase 602). Empty for any other job."""
    if template not in ENGINE_OF:
        return {}
    engine = ENGINE_OF[template]
    shelf = sorted(presets(engine), key=lambda p: not p.get("recommended"))
    return {"models_to_start_with": {
        f"{size['gpus']}x {size['gpu_gb']} GB": [
            p["model_id"] for p in shelf if p["tier"] == size["tier"]]
        for size in sizes(engine)}}


def machines_for(machines: dict[str, dict], engine: str = "vllm") -> dict:
    """What a cloud has for the groups of the shelf (Phase 586): the cheapest machine
    for each, and for each machine the largest group that it can run. `machines` is
    the answer of GET /instance-types for the engine's job. A machine whose memory or
    generation the cloud does not say is left out, and never guessed."""
    cheapest: dict[str, dict] = {}
    largest: dict[str, str] = {}
    for name, machine in machines.items():
        gpus = machine["specs"]["gpus"]
        about = machine["gpu_description"], machine["description"]
        memory = next(filter(None, (parse_vram_gb(name, text, gpus=gpus)
                                    for text in about)), None) if gpus else None
        cuda = GPU_ARCH_CAPABILITY.get(gpu_arch(*about))
        if not memory or not cuda or machine.get("unsuitable"):
            continue
        for size in sizes(engine):
            if (gpus < size["gpus"] or memory / gpus < size["gpu_gb"]
                    or cuda < size["cuda"]):
                continue
            largest[name] = size["tier"]
            price, best = machine["price_usd_per_hour"], cheapest.get(size["tier"])
            if gpus == size["gpus"] and (
                    best is None or price < best["price_usd_per_hour"]):
                cheapest[size["tier"]] = {
                    "instance_type": name, "price_usd_per_hour": price}
    return {"cheapest": cheapest, "largest": largest}


# The other end of the shelf: small open bases to distill INTO, not models
# to serve. A distilled student is only useful if it is cheap to run, so
# every entry here LoRA-trains on a single A10 (24GB) and serves on one
# afterwards. Same key names as MODEL_PRESETS so a client can reuse the
# same type, plus params_b (the size is the whole point when you are
# picking a student).
#
# vram_gib here is the LoRA TRAINING floor at the modest sequence lengths
# these configs default to (weights in bf16 + activations + LoRA optimizer
# state), which is the number that decides whether the run OOMs. Serving
# the merged result needs roughly half of it. These are practical figures
# from the tier, not a fresh benchmark: treat them as "will it fit", not
# as a spec.
#
# The two Qwen3.5 read pictures too. axolotl trains them as the whole model, also on
# rows without any picture, and lora-merge joins them in that form: tried with
# axolotl's own code on a Qwen3.5 of a few MB, and nothing of the picture part had
# changed (Phase 668). Qwen3 4B stays although Qwen3.5 has a 4B: that one thinks
# before each answer, this one never does, and it has no switch to get wrong.
STUDENT_PRESETS = [
    # -- tiny: minutes to train, narrow tasks -------------------------------
    {
        "label": "Qwen3.5 0.8B",
        "model_id": "Qwen/Qwen3.5-0.8B",
        "params_b": 0.9,
        "vram_gib": 10,
        "tier": "A10 24GB",
        "released": "2026-02",
        "license": "Apache-2.0",
        "note": "The smallest student worth training. Good for one narrow "
                "job (tagging, routing, extraction); do not expect "
                "conversation.",
    },
    {
        "label": "MiniCPM5 1B",
        "model_id": "openbmb/MiniCPM5-1B",
        "params_b": 1.1,
        "vram_gib": 10,
        "tier": "A10 24GB",
        "released": "2026-05",
        "license": "Apache-2.0",
        "note": "A safe default when the task needs a sentence back, not just a "
                "label.",
    },
    {
        "label": "Qwen3.5 2B",
        "model_id": "Qwen/Qwen3.5-2B",
        "params_b": 2.3,
        "vram_gib": 15,
        "tier": "A10 24GB",
        "released": "2026-02",
        "license": "Apache-2.0",
        "note": "Start here if the teacher is also a Qwen model: the tokenizer "
                "and style already match.",
    },
    {
        "label": "MiniCPM5 2B",
        "model_id": "openbmb/MiniCPM5-2B",
        "params_b": 2.5,
        "vram_gib": 16,
        "tier": "A10 24GB",
        "released": "2026-09",
        "license": "Apache-2.0",
        "note": "The newest here. Calls tools before you teach it anything.",
    },
    # -- 3B and up: the A10 training ceiling --------------------------------
    {
        "label": "Granite 4.2 3B",
        "model_id": "ibm-granite/granite-4.2-3b",
        "params_b": 3.7,
        "vram_gib": 22,
        "tier": "A10 24GB",
        "released": "2026-08",
        "license": "Apache-2.0",
        "note": "IBM's, made for work with documents and tools. The capable end "
                "of what an A10 trains.",
    },
    {
        "label": "Qwen3 4B Instruct",
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "params_b": 4.0,
        "vram_gib": 24,
        "tier": "A10 24GB",
        "released": "2025-08",
        "license": "Apache-2.0",
        # Also what an export of agent sessions trains unless another is named: it
        # calls tools and reads 262,144 tokens, and such a session is long.
        "note": "The A10 ceiling for LoRA: fits at short sequence lengths "
                "and micro_batch_size 1-2, and OOMs if you push either.",
    },
]


# Models that run on this computer (Phase 587). The forms suggested Qwen2.5-Coder, two
# years old, whatever the computer was. The GGUF files are from whoever made the model or
# from ggml-org, which makes llama.cpp; the MLX ones from mlx-community, where Apple's
# own example files are. mlx-lm reads no pictures yet.
#
# `size_gb` is what is downloaded. `memory_gb` is the computer it needs: a Mac lends
# about two thirds of its memory to a model, and one conversation of 32768 tokens has to
# fit beside the files. scripts/check-shelf.py looks after both every Monday.
LOCAL_PRESETS = [
    {
        "label": "MiniCPM5 2B",
        "engine": "llamacpp",
        "model": "openbmb/MiniCPM5-2B-GGUF:Q4_K_M",
        "size_gb": 1.6,
        "memory_gb": 8,
        "released": "2026-09",
        "note": "The smallest here that calls tools.",
    },
    {
        "label": "Qwen3.5 4B",
        "engine": "llamacpp",
        "model": "ggml-org/Qwen3.5-4B-GGUF:Q4_K_M",
        "size_gb": 3.4,
        "memory_gb": 8,
        "released": "2026-02",
        "note": "Reads pictures too.",
    },
    {
        "label": "MiniCPM5 15B",
        "engine": "llamacpp",
        "model": "openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M",
        "size_gb": 9.1,
        "memory_gb": 16,
        "released": "2026-11",
        "note": "Fast for what it can do: 2.5B of its 15B work on each word.",
    },
    {
        "label": "Gemma 4 12B",
        "engine": "llamacpp",
        "model": "google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0",
        "size_gb": 7.2,
        "memory_gb": 16,
        "released": "2026-06",
        "note": "Google's own 4-bit files. Reads pictures too.",
    },
    {
        "label": "Qwen3.6 35B-A3B",
        "engine": "llamacpp",
        "model": "ggml-org/Qwen3.6-35B-A3B-GGUF:Q4_K_M",
        "size_gb": 21.2,
        "memory_gb": 32,
        "released": "2026-04",
        "note": "Good at code, and fast: 3B of its 35B work on each word.",
    },
    {
        "label": "Qwen4 35B-A3B",
        "engine": "llamacpp",
        "model": "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M",
        "size_gb": 33.5,
        "memory_gb": 64,
        "released": "2026-12",
        "note": "The newest and strongest here.",
    },
    {
        "label": "MiniCPM5 2B",
        "engine": "mlx",
        "model": "mlx-community/MiniCPM5-2B-mlx-4Bit",
        "size_gb": 1.4,
        "memory_gb": 8,
        "released": "2026-09",
        "note": "The smallest here that calls tools.",
    },
    {
        "label": "Qwen3.5 9B",
        "engine": "mlx",
        "model": "mlx-community/Qwen3.5-9B-MLX-4bit",
        "size_gb": 6.0,
        "memory_gb": 16,
        "released": "2026-03",
        "note": "An all-rounder, here without its eyes.",
    },
]
