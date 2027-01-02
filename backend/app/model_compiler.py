"""Model Serving Compiler (Phase 115): model + hardware -> a serving plan.

Pure, like estimates.py and data_safety.py: no I/O, no clock, no network.
The route gathers the facts (HF metadata from hf_lookup, the providers'
catalogs, the connected fleet) and passes them in as plain data; this
module does the arithmetic and the choosing, so every rule here is a unit
test.

Three jobs:
  1. compute_memory_budget  - weights + KV cache + runtime overhead against
                              usable VRAM, with a verdict and its basis
  2. the agent recipe table - which tool-call / reasoning parsers a model
                              family needs on each engine
  3. compile_serving_plan   - engine, template, parallelism, context, KV
                              dtype and a ranked list of machines

Everything returned is ARITHMETIC over published numbers, never a
measurement, and every figure carries the basis it came from. Where an
input is unknown the answer is "unknown" with the reason; a heuristic is
used only where it is labelled one. The readiness probe (dispatcher) is
what turns a plan into a verified fact.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import engine_options
from .estimates import parse_model_params_b, parse_quant_bytes

# -- GPU generations ------------------------------------------------------------

# Checked in order: "RTX PRO 6000" (Blackwell) and "RTX 6000 Ada" must be
# claimed before the Turing "RTX 6000" Lambda still lists. Shadeform writes
# them without the spaces (RTXPro6000, RTX6000Ada; Phase 604).
_GPU_ARCH_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("blackwell", re.compile(
        r"\b(?:GB[23]00|B[123]00|RTX ?PRO ?6000|RTX ?50[6-9]0|Blackwell)\b",
        re.I)),
    ("hopper", re.compile(r"\b(?:GH200|H200|H100|H800|H20)\b", re.I)),
    ("ada", re.compile(
        r"\b(?:L40S|L40|L4|RTX ?[2456]\d00 ?Ada|RTX ?40[6-9]0|Ada)\b", re.I)),
    ("ampere", re.compile(
        r"\b(?:A100|A10G|A10|A40|A30|A16|A800|RTX A[456]000|A[456]000"
        r"|RTX ?30[6-9]0)\b", re.I)),
    ("turing", re.compile(
        r"\b(?:T4|RTX ?6000|RTX ?8000|Quadro RTX|Titan RTX)\b", re.I)),
    ("volta", re.compile(r"\bV100\b", re.I)),
)

# FP8 KV cache needs FP8 hardware: Hopper, Ada and Blackwell. Ampere and
# older are planned in bf16 (the Phase 115 rule; vLLM can STORE fp8 on
# Ampere, but Manifold does not plan on that path).
FP8_KV_ARCHES = frozenset({"hopper", "ada", "blackwell"})

# A checkpoint that is ALREADY quantized needs kernels its engine only has
# from some CUDA compute capability up. Each engine declares that minimum
# per quantization config (get_min_capability) and refuses to start below
# it: "The quantization method ... is not supported for the current GPU".
# Keyed by config.json's own quant_method. Two PACKAGING formats carry
# several schemes under one quant_method (compressed-tensors is how
# llm-compressor publishes its "-FP8-dynamic" repos; modelopt is NVIDIA's),
# so those are keyed "quant_method/scheme", the scheme being the name
# hf_lookup.normalize_quantization folded the config to. For vLLM:
#   compressed-tensors/fp8  7.5: below 8.9 it loads the weights-only
#                           W8A16 scheme, whose own minimum is 7.5
#   compressed-tensors/int4 whole numbers of 2 to 8 bits, packed (WNA16)
#   modelopt/fp8            8.0 (FP8, FP8_PB_WO and MXFP8 alike)
# Read from the source of vLLM 0.36.0 and SGLang 1.0.1, not yet seen on
# hardware; scripts/check-engine-names.py reads it again every Monday (Phase
# 598). A method that is not listed is NOT CHECKED: the candidate says so in a
# note, and it is not blocked.
QUANT_MIN_CAPABILITY: dict[str, dict[str, int]] = {
    "vllm": {"fp8": 75, "fbgemm_fp8": 80, "mxfp4": 80, "awq": 75, "gptq": 60,
             "compressed-tensors/fp8": 75, "compressed-tensors/int4": 75,
             "compressed-tensors/nvfp4": 75, "compressed-tensors/mxfp4": 80,
             "modelopt/fp8": 80, "modelopt/nvfp4": 75, "modelopt/mixed": 75},
    "sglang": {"fp8": 80, "mxfp4": 80, "awq": 75, "gptq": 60,
               "compressed-tensors/int4": 80, "compressed-tensors/mxfp4": 80,
               "modelopt/fp8": 89, "modelopt/nvfp4": 80, "modelopt/mixed": 80},
}
# What an engine cannot read at all as Manifold starts it. Files of bitsandbytes
# are the most downloaded ones that people take for a smaller model.
QUANT_NOT_READ = {
    "vllm": {"bitsandbytes": "which vLLM reads only with a plugin that its image "
                             "does not have",
             "fractional_q4": "a form of Meta's own that vLLM has no code for"},
    "sglang": {"bitsandbytes": "which SGLang reads only with --load-format, an "
                               "option that Manifold does not pass",
               "fractional_q4": "a form of Meta's own that SGLang has no code for"},
}
_QUANT_PACKAGINGS = frozenset({"compressed-tensors", "modelopt"})
# The LOWEST compute capability in each generation gpu_arch recognises
# (major x 10 + minor): V100 7.0, T4 7.5, A100 8.0 (A10 is 8.6), L4/L40S
# 8.9, H100 9.0, B200 10.0.
GPU_ARCH_CAPABILITY = {"volta": 70, "turing": 75, "ampere": 80, "ada": 89,
                       "hopper": 90, "blackwell": 100}

# The oldest GPU that an engine's image has any code for, whatever the model:
# both are built with CUDA 13, which knows nothing before Turing. On Lambda's
# V100 machine a server ended with "no kernel image is available" (Phase 604).
# llama.cpp is built with CUDA 12 and runs on all of them.
ENGINE_MIN_CAPABILITY = {"vllm": 75, "sglang": 75}

# The driver that each CUDA came out with (NVIDIA's table of releases).
CUDA_DRIVER = {12.2: 535, 12.4: 550, 12.5: 555, 12.6: 560, 12.7: 565, 12.8: 570,
               12.9: 575, 13.0: 580, 13.1: 590, 13.2: 595, 13.3: 610, 13.4: 615}
# What the images of our templates ask of the GPU driver (NVIDIA_REQUIRE_CUDA in them):
# the CUDA of the driver, and the older drivers that they start with as well, on cards
# for data centres and workstations. With any other one Docker does not start them:
# "unsatisfied condition: cuda>=13.2", after the download (Phase 606). An image that is
# not here starts with every driver above, or nobody has looked.
ENGINE_IMAGE = {"vllm": "vllm/vllm-openai:latest", "sglang": "lmsysorg/sglang:latest",
                "llamacpp": "ghcr.io/ggml-org/llama.cpp:server-cuda"}
_CUDA_12_8 = (12.8, (535, 550, 560, 565))
_CUDA_13_0 = (13.0, (535, 550, 565, 570, 575))
_CUDA_13_2 = (13.2, (535, 570, 580, 590))
IMAGE_DRIVER = {
    ENGINE_IMAGE["vllm"]: _CUDA_13_2,
    "vllm/vllm-openai:v0.36.0": _CUDA_13_2,
    ENGINE_IMAGE["sglang"]: (13.4, (535, 570, 580, 590, 595, 610)),
    ENGINE_IMAGE["llamacpp"]: _CUDA_12_8,
    "axolotlai/axolotl:main-latest": _CUDA_13_0,
    "axolotlai/axolotl:main-py3.12-cu128-2.10.0": _CUDA_12_8,
    "huggingface/lerobot-gpu:latest": _CUDA_13_0,
}
_GEFORCE = re.compile(r"\b[RG]TX ?\d0[5-9]0\b", re.I)


def gpu_arch(*texts: str | None) -> str | None:
    """The GPU generation named in a catalog GPU type / description, or
    None when none is recognisable (never a default)."""
    for text in texts:
        if not text:
            continue
        text = text.replace("_", " ")       # gpu_1x_b200_sxm6, H100_nvl
        for name, pattern in _GPU_ARCH_PATTERNS:
            if pattern.search(text):
                return name
    return None


# -- workloads --------------------------------------------------------------------


@dataclass(frozen=True)
class WorkloadProfile:
    target_context: int        # tokens per sequence
    concurrency: int           # full-length sequences the KV cache is sized for
    prefix_caching: str        # "on" | "aggressive"


WORKLOADS: dict[str, WorkloadProfile] = {
    # One agent loop plus a sub-call, each carrying a long tool transcript.
    "agent": WorkloadProfile(32768, 2, "on"),
    # Many agents sharing a long system prompt: prefix reuse is the win.
    "swarm": WorkloadProfile(32768, 8, "aggressive"),
    "chat": WorkloadProfile(8192, 4, "on"),
}

# Below this an agent's tool transcript no longer fits; a plan that would
# have to shrink context further is a "no", not a quietly crippled server.
MIN_AGENT_CONTEXT = 8192


# -- engines ---------------------------------------------------------------------


@dataclass(frozen=True)
class EngineMemory:
    utilization: float         # fraction of each GPU the engine may claim
    overhead_gb_per_gpu: float  # HEURISTIC: CUDA context + graphs + activations


ENGINE_MEMORY: dict[str, EngineMemory] = {
    "vllm": EngineMemory(0.90, 2.5),       # its rule before 0.34, kept as headroom
    "sglang": EngineMemory(0.88, 2.5),     # the template's mem_fraction_static
    "llamacpp": EngineMemory(0.95, 1.5),   # no cap; compute buffers only
}

ENGINE_TEMPLATES = {"vllm": "vllm-serve", "sglang": "sglang-serve",
                    "llamacpp": "llamacpp-serve"}
SERVING_TEMPLATES = frozenset(ENGINE_TEMPLATES.values())
# Phase 118: the templates that serve one model across a cluster's nodes.
# llama.cpp has none: it serves one machine.
CLUSTER_TEMPLATES = {"vllm": "vllm-cluster", "sglang": "sglang-cluster"}

# The model types of RECIPES (below) that an engine's newest release has no code
# for: read on 2026-12-28 in the registries of vLLM 0.36.0 and SGLang 1.0.1.
# scripts/check-model-families.py compares them every Monday (Phase 380).
NOT_IN_ENGINE = {
    "vllm": frozenset({"glm_loop", "hy_v4_flash", "mistral_large5"}),
    "sglang": frozenset({
        "deepseek_v41", "glm", "glm_loop", "hy_v4_vl", "minicpm5_moe",
        "mistral_large5", "olmo3", "qwen4_moe", "ricursive", "seed_oss"}),
}
# What a newer model of a kind does in another way than the ones before it: the key in
# its vision_config that says so, and for each engine the last release that passes over
# the key. The server starts, and answers about another picture than the one it was
# sent. vLLM learned with the same change to load files of it whose embedding is
# quantized: cannot_load refuses them as long as the key stands here.
# scripts/check-model-families.py looks for the key every Monday (Phase 667).
NOT_READ_YET = {
    "use_ij_pos_encoding": {"vllm": "0.36.0", "sglang": "1.0.1"},   # Muse Glimmer 1.5
}
# The model types that neither has code for, and whose class in the transformers
# library is no way out (Phase 400): of the older encoders vLLM cannot use it, because
# of how their attention is written; the others it takes, and then never gives the
# decoder an input of its own. Read on 2026-12-29 in vLLM 0.36.0, SGLang 1.0.1 and
# transformers 5.27.1; scripts/check-model-families.py looks again every Monday.
OLD_ENCODERS = frozenset({
    "big_bird", "blip", "canine", "convbert", "deberta", "deberta-v2", "flaubert",
    "fnet", "funnel", "ibert", "luke", "megatron-bert", "mpnet", "nystromformer",
    "perceiver", "rembert", "roformer", "squeezebert", "xlm", "xlnet"})
ENCODER_DECODERS = frozenset({
    "bart", "blenderbot", "florence2", "led", "longt5", "m2m_100", "marian", "mbart",
    "mt5", "pegasus", "prophetnet", "t5", "t5gemma", "umt5", "vision-encoder-decoder"})
# What vLLM does have code for among the models that HuggingFace lists under one of
# _OTHER_TASKS (below).
SERVED_ANYWAY = frozenset({
    "Alpamayo2Edge", "Alpamayo2Super", "BagelForConditionalGeneration", "CLIPModel",
    "Cosmos3EdgeForConditionalGeneration", "Cosmos3ForConditionalGeneration",
    "Lfm3AudioForConditionalGeneration", "Lfm3OmniForConditionalGeneration",
    "MiDashengLMModel", "MossAudioModel", "OpenVLAForActionPrediction",
    "ShieldGemma2ForImageClassification", "Siglip2Model", "SiglipModel", "Terratorch",
    "UltravoxModel"})
# The model types that vLLM and SGLang can only read with the Python that lies in
# the model's repo: a config or a tokenizer that neither they nor transformers
# has. Tried on 2026-12-28 with transformers 5.27.1;
# scripts/check-repo-code.py tries it again every Monday (Phase 384).
NEEDS_REPO_CODE = frozenset({
    "ernie4_5_moe_vl", "ernie5_5_moe", "hunyuan", "intern_s2_preview", "interns1",
    "internvl_chat", "jina_embeddings_v5", "k2_horizon", "kimi_k2", "kimi_k3",
    "kimi_k31", "mimo_v2", "ming_v3_asr", "moondream1", "nemotron_parse",
    "nemotronh_nano_omni_reasoning_v3", "nemotronh_nano_vl_v2", "phi4mm",
    "qwen4_moe"})
# And those that bring such code and do without it.
IGNORES_REPO_CODE = frozenset({
    "bailing_hybrid", "deepseek_vl_v2", "kimi_k25", "kimi_linear", "nemotron_h",
    "nemotron_h_omni", "paddleocr_vl", "phi3", "qwen3_5_moe"})
# Types whose prompt vLLM and SGLang write themselves, whatever the template in the
# repo says (Phase 388): vLLM's tokenizer_mode "auto", vllm/config/model.py.
_OWN_PROMPT = frozenset({"deepseek_v32", "deepseek_v4", "deepseek_v41", "kimi_k3",
                         "qwen4", "qwen4_moe", "hy_v4", "hy_v4_vl"})
# Types that both engines have and that need no recipe.
_PLAIN_TYPES = frozenset({"gemma2", "gemma3", "phi3", "olmo2", "mixtral",
                          "qwen2_moe", "deepseek_v2"})
_ENGINE_NAMES = {"vllm": "vLLM", "sglang": "SGLang"}
# The kinds of model that llama.cpp has code for (general.architecture in a GGUF
# file): src/llama-arch.cpp on 2026-12-29, 1.2.0 and what came after it.
# scripts/check-engine-names.py compares them every Monday (Phase 396).
LLAMACPP_HAS = frozenset("""
    afmoe aion apertus arcee arctic arwkv7 baichuan bailingmoe bailingmoe2
    bailingmoe3 beam bert bienenelfe1 bitnet bloom chameleon chatglm clef
    clef-omni clef2 clip clover_moe codeshell cogvlm cohere2 cohere2moe
    cohere_asr_v2 command-r dbrx deci deepseek deepseek2 deepseek2-ocr
    deepseek32 deepseek4 deepseek41 dflash domynedge dots1 dots3note dream
    eagle3 ergo ernie4_5 ernie4_5-moe eurobert exaone exaone-moe exaone4
    falcon falcon-h1 flint gemma gemma-embedding gemma-embedding2 gemma2
    gemma3 gemma3n gemma4 gemma4-assistant glm-dsa glm-loop glm4 glm4moe
    glm5-next gpt-oss gpt2 gptj gptneox granite granite_swa granitehybrid
    granitemoe graniteswitch grok grovemoe hrm_text hunyuan-dense hunyuan-moe
    hunyuan_vl hy_v3 hy_v4 hy_v4_flash inkling2 inkling2_loop internlm2 jais
    jais2 jamba jina-bert-v2 jina-bert-v3 k2-horizon kimi-k3 kimi-k31
    kimi-linear kokoro kolibri1 laguna lfm2 lfm2moe lfm3 limite llada
    llada-moe llama llama-embed llama4 maincoder maion-coder mamba mamba2
    maple mellum metis16 mimo2 minicpm minicpm3 minicpm5_moe minimax-01
    minimax-m2 minimax-m3 mistral-large4 mistral3 mistral4 modern-bert moshi
    mpt muse-glimmer muse-spark nanbeige nemochonk nemotron nemotron_h
    nemotron_h_moe neo-bert nomic-bert nomic-bert-moe olmo olmo2 olmoe openelm
    orion paddleocr pangu-embedded phi2 phi3 phimoe plamo plamo2 plamo3 plm
    pockettts quark qwen qwen2 qwen2moe qwen2vl qwen3 qwen35 qwen35moe
    qwen3moe qwen3next qwen3tts qwen3vl qwen3vlmoe qwen4exp raon1 refact
    ricursive rnd1 rwkv6 rwkv6qwen2 rwkv7 seed_oss sensenova_u1 smallthinker
    smollm3 spark2_5 stablelm starcoder starcoder2 step35 t5 t5encoder talkie
    tiny-voca vllm-decision2 wavtokenizer-dec xing4_0 xverse zaya1 zonos3
""".split())
# What a chat server is not for, in HuggingFace's words, and the job of ours that is.
_OTHER_TASKS = {
    "text-to-image": "The image-generate job makes images",
    "automatic-speech-recognition": "The whisper-batch job transcribes audio files",
    **dict.fromkeys((
        "image-to-image", "image-text-to-image", "unconditional-image-generation",
        "text-to-video", "image-to-video", "image-text-to-video", "video-to-video",
        "text-to-speech", "text-to-audio", "audio-to-audio", "audio-classification",
        "voice-activity-detection", "text-to-3d", "image-to-3d", "image-classification",
        "zero-shot-image-classification", "image-feature-extraction", "object-detection",
        "zero-shot-object-detection", "image-segmentation", "mask-generation",
        "depth-estimation", "keypoint-detection", "time-series-forecasting",
        "tabular-classification", "tabular-regression", "robotics"), "")}

_KV_DTYPE_BYTES = {
    "auto": 2.0, "bf16": 2.0, "bfloat16": 2.0, "fp16": 2.0, "f16": 2.0,
    "fp8": 1.0, "fp8_e4m3": 1.0, "fp8_e5m2": 1.0,
    "q8_0": 34 / 32, "q4_0": 18 / 32,       # llama.cpp block formats
}
_FP8_KV = frozenset({"fp8", "fp8_e4m3", "fp8_e5m2"})


# -- the agent recipe table -------------------------------------------------------


@dataclass(frozen=True)
class AgentRecipe:
    """Serving flags one model family needs for agent work.

    Matching: the family's model_types, OR a name alias (needed when
    config.json is gated and the type is unknown); then, if
    require_markers is set, the model id must also carry one of them.
    Reasoning is on when the model type is in reasoning_model_types, or
    the id carries a thinking marker, or (mode "unless_instruct") unless
    the id says instruct. Parser names differ per engine, hence the
    pairs."""
    family: str
    model_types: tuple[str, ...] = ()
    name_aliases: tuple[str, ...] = ()
    require_markers: tuple[str, ...] = ()
    vllm_tool_parser: str = ""
    sglang_tool_parser: str = ""
    vllm_reasoning_parser: str = ""
    sglang_reasoning_parser: str = ""
    reasoning: str = "never"     # never | always | markers | unless_instruct
    thinking_markers: tuple[str, ...] = ()
    reasoning_model_types: tuple[str, ...] = ()
    prefer_expert_parallel: bool = False
    gated_hint: bool = False
    note: str = ""


# Where the names come from (Phases 221 and 378): vLLM 0.36's docs/features/
# tool_calling.md and reasoning_outputs.md, vLLM's recipes (its
# recipes/ and github.com/vllm-project/recipes), SGLang 1.0.1's docs/cookbook, and each model's own
# card, config.json and chat template. A wrong name is worse than it looks: the
# engine starts, and every tool call arrives as plain text.
# `scripts/check-engine-names.py` asks the newest versions whether they still
# take these, `scripts/check-model-families.py` whether the engines' own
# recipes name others. A narrower recipe stands before the wider one of its
# type. Where SGLang's cookbook has no page for a family, SGLang is told
# "auto": it reads the format from the chat template.
#
# On vLLM the qwen3 reasoning parser takes an answer without a closing tag for
# a thought. A model that answers directly unless it is asked to think must
# not get it there: MiniCPM-V has its own, and MiMo-V2-Flash and MiniCPM5-2B
# get none.
RECIPES: tuple[AgentRecipe, ...] = (
    # Fine-tunes whose config names the model that they were made from, and that
    # write their calls in their own way (Phase 391).
    AgentRecipe(       # Hermes 4 answers directly unless it is asked to think
        "hermes", model_types=("llama", "mistral", "qwen3", "seed_oss"),
        name_aliases=("hermes-2-pro", "hermes-2-theta", "hermes-3", "hermes-4",
                      "hermes-4.3"),
        require_markers=("hermes-2-pro", "hermes-2-theta", "hermes-3",
                         "hermes-4", "hermes-4.3"),
        vllm_tool_parser="hermes", sglang_tool_parser="hermes"),
    AgentRecipe(
        "xlam", model_types=("llama", "qwen2"), name_aliases=("xlam-2",),
        require_markers=("xlam-2",),
        vllm_tool_parser="xlam", sglang_tool_parser="auto"),
    AgentRecipe(       # 3.0 would need a chat template of vLLM's
        "granite-3", model_types=("granite",),
        name_aliases=("granite-3.1", "granite-3.2", "granite-3.3"),
        require_markers=("granite-3.1", "granite-3.2", "granite-3.3"),
        vllm_tool_parser="granite", sglang_tool_parser="auto"),
    AgentRecipe(
        "kimi_k3", model_types=("kimi_k3", "kimi_k31"),
        name_aliases=("kimi-k3", "kimi-k3.1"),
        vllm_tool_parser="kimi_k3", sglang_tool_parser="kimi_k3",
        vllm_reasoning_parser="kimi_k3", sglang_reasoning_parser="kimi_k3",
        reasoning="always"),
    AgentRecipe(
        "kimi_k2.5", model_types=("kimi_k25",),
        name_aliases=("kimi-k2.5", "kimi-k2.6", "kimi-k2.7"),
        vllm_tool_parser="kimi_k2", sglang_tool_parser="kimi_k2",
        vllm_reasoning_parser="kimi_k2", sglang_reasoning_parser="kimi_k2",
        reasoning="always", prefer_expert_parallel=True),
    AgentRecipe(
        "kimi_k2", model_types=("kimi_k2",), name_aliases=("kimi-k2",),
        vllm_tool_parser="kimi_k2", sglang_tool_parser="kimi_k2",
        vllm_reasoning_parser="kimi_k2", sglang_reasoning_parser="kimi_k2",
        reasoning="markers", thinking_markers=("thinking",),
        prefer_expert_parallel=True),
    AgentRecipe(       # copies of Kimi K2 that say they are a DeepSeek V3
        "kimi_k2", model_types=("deepseek_v3",), require_markers=("kimi-k2",),
        vllm_tool_parser="kimi_k2", sglang_tool_parser="kimi_k2",
        vllm_reasoning_parser="kimi_k2", sglang_reasoning_parser="kimi_k2",
        reasoning="markers", thinking_markers=("thinking",),
        prefer_expert_parallel=True),
    AgentRecipe(       # its config says deepseek_v3 as well
        "gigachat3", model_types=("deepseek_v3",),
        name_aliases=("gigachat3",), require_markers=("gigachat3",),
        vllm_tool_parser="gigachat3", sglang_tool_parser="gigachat3"),
    AgentRecipe(
        "deepseek_v4.1", model_types=("deepseek_v41",),
        name_aliases=("deepseek-v4.1",),
        vllm_tool_parser="deepseek_v41", sglang_tool_parser="deepseekv41",
        vllm_reasoning_parser="deepseek_v41",
        sglang_reasoning_parser="deepseek-v41", reasoning="always"),
    AgentRecipe(
        "deepseek_v4", model_types=("deepseek_v4",),
        name_aliases=("deepseek-v4",),
        vllm_tool_parser="deepseek_v4", sglang_tool_parser="deepseekv4",
        vllm_reasoning_parser="deepseek_v4",
        sglang_reasoning_parser="deepseek-v4", reasoning="always",
        prefer_expert_parallel=True),
    AgentRecipe(
        "deepseek_v3.2", model_types=("deepseek_v32",),
        name_aliases=("deepseek-v3.2",),
        vllm_tool_parser="deepseek_v32", sglang_tool_parser="deepseekv32",
        vllm_reasoning_parser="deepseek_v3",
        sglang_reasoning_parser="deepseek-v3", reasoning="always",
        prefer_expert_parallel=True),
    AgentRecipe(
        "deepseek_v3.1", model_types=("deepseek_v3",),
        name_aliases=("deepseek-v3.1",), require_markers=("v3.1",),
        vllm_tool_parser="deepseek_v31", sglang_tool_parser="deepseekv31",
        vllm_reasoning_parser="deepseek_v3",
        sglang_reasoning_parser="deepseek-v3", reasoning="always",
        prefer_expert_parallel=True),
    AgentRecipe(
        "deepseek", model_types=("deepseek_v3", "deepseek_v2", "deepseek"),
        name_aliases=("deepseek-v3",),
        vllm_tool_parser="deepseek_v3", sglang_tool_parser="deepseekv3",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1",
        reasoning="markers", thinking_markers=("r1", "thinking"),
        prefer_expert_parallel=True),
    AgentRecipe(
        "qwen4", model_types=("qwen4", "qwen4_moe"), name_aliases=("qwen4",),
        vllm_tool_parser="qwen4", sglang_tool_parser="qwen4",
        vllm_reasoning_parser="qwen4", sglang_reasoning_parser="qwen4",
        reasoning="always"),
    # Qwen3.5 to 3.8 write their calls as Qwen3-Coder does, not as Qwen3.
    # qwen4_exp is Qwen3.8-Flash-Next, whatever its type says. vLLM starts its FP8
    # files on several GPUs only with expert parallelism.
    AgentRecipe(
        "qwen3.5", model_types=("qwen4_exp",), name_aliases=("qwen3.8-flash-next",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="always", prefer_expert_parallel=True),
    # The two smallest answer directly unless they are asked to think. vLLM sees in
    # the prompt that there is no thought to come. SGLang 1.0.1 goes by the chat
    # template, does not know the form of this one, and called the whole answer a
    # thought: the reply was empty (Phase 668).
    AgentRecipe(
        "qwen3.5", model_types=("qwen3_5", "qwen3_5_text"),
        name_aliases=("qwen3.5-0.8b", "qwen3.5-2b"),
        require_markers=("qwen3.5-0.8b", "qwen3.5-2b"),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="qwen3", reasoning="always"),
    AgentRecipe(
        "qwen3.5", model_types=("qwen3_5", "qwen3_5_moe", "qwen3_5_text",
                                "qwen3_5_moe_text"),
        name_aliases=("qwen3.5", "qwen3.6", "qwen3.7", "qwen3.8",
                      "ornith-1.0", "ornith-1.5"),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="always"),
    AgentRecipe(
        "qwen3-coder", model_types=("qwen3", "qwen3_moe", "qwen3_next"),
        name_aliases=("qwen3",), require_markers=("coder",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder"),
    AgentRecipe(
        "qwen3", model_types=("qwen3", "qwen3_moe", "qwen3_next", "qwen3_vl",
                              "qwen3_vl_moe"),
        name_aliases=("qwen3",),
        vllm_tool_parser="hermes", sglang_tool_parser="qwen",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="unless_instruct",
        note="this model thinks before it answers; the Qwen3 models with "
             "Instruct in their name do not"),
    AgentRecipe(
        "qwen2.5", model_types=("qwen2", "qwen2_moe"),
        name_aliases=("qwen2.5", "qwq", "deepseek-r1-distill-qwen"),
        vllm_tool_parser="hermes", sglang_tool_parser="qwen",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1",
        reasoning="markers", thinking_markers=("r1", "qwq", "thinking")),
    AgentRecipe(
        "glm-5", model_types=("glm4_moe_lite", "glm_moe_dsa", "glm5_next",
                              "glm_loop"),
        name_aliases=("glm-4.7", "glm-5", "glm-5.1", "glm-5.2", "glm-5.3",
                      "glm-5.4"),
        vllm_tool_parser="glm47", sglang_tool_parser="glm47",
        vllm_reasoning_parser="glm47", sglang_reasoning_parser="glm45",
        reasoning="always"),
    AgentRecipe(       # the type of GLM-4.5, the calls of GLM-5
        "glm-4.7", model_types=("glm4_moe",), require_markers=("glm-4.7",),
        vllm_tool_parser="glm47", sglang_tool_parser="glm47",
        vllm_reasoning_parser="glm47", sglang_reasoning_parser="glm45",
        reasoning="always"),
    AgentRecipe(
        "glm", model_types=("glm4_moe", "glm4v_moe", "glm4", "glm", "chatglm"),
        name_aliases=("glm-4.5", "glm-4.6", "glm-4.5v", "glm-4.6v", "glm-z1"),
        vllm_tool_parser="glm45", sglang_tool_parser="glm",
        vllm_reasoning_parser="glm45", sglang_reasoning_parser="glm45",
        reasoning="markers",
        thinking_markers=("z1", "thinking", "glm-4.5", "glm-4.6", "glm-4.5v",
                          "glm-4.6v"),
        reasoning_model_types=("glm4_moe", "glm4v_moe"),
        note="this model thinks before it answers; the glm45 reasoning "
             "parser, which its maker names, keeps that out of the answer"),
    AgentRecipe(
        "minimax_m3", model_types=("minimax_m3", "minimax_m3_vl"),
        name_aliases=("minimax-m3", "minimax-m3.1"),
        vllm_tool_parser="minimax_m3", sglang_tool_parser="minimax-m3",
        vllm_reasoning_parser="minimax_m3",
        sglang_reasoning_parser="minimax-m3", reasoning="always"),
    AgentRecipe(
        "minimax_m2", model_types=("minimax_m2",),
        name_aliases=("minimax-m2", "minimax-m2.1", "minimax-m2.5",
                      "minimax-m2.7"),
        vllm_tool_parser="minimax_m2", sglang_tool_parser="minimax-m2",
        vllm_reasoning_parser="minimax_m2_append_think",
        sglang_reasoning_parser="minimax-append-think", reasoning="always",
        note="this model needs what it thought back with the next message, "
             "so its answers contain it, between <think> tags"),
    AgentRecipe(
        "gemma4", model_types=("gemma4", "gemma4_unified", "gemma4_text"),
        name_aliases=("gemma-4",),
        vllm_tool_parser="gemma4", sglang_tool_parser="gemma4",
        vllm_reasoning_parser="gemma4", sglang_reasoning_parser="gemma4",
        reasoning="always"),
    AgentRecipe(
        "diffusiongemma", model_types=("diffusion_gemma",),
        name_aliases=("diffusiongemma",),
        vllm_tool_parser="gemma4", sglang_tool_parser="auto",
        vllm_reasoning_parser="gemma4", sglang_reasoning_parser="auto",
        reasoning="always"),
    AgentRecipe(
        "mimo-v2.5", model_types=("mimo_v2",),
        name_aliases=("mimo-v2.5", "mimo-v2.6"),
        require_markers=("mimo-v2.5", "mimo-v2.6"),
        vllm_tool_parser="mimo", sglang_tool_parser="mimo",
        vllm_reasoning_parser="mimo", sglang_reasoning_parser="mimo",
        reasoning="always"),
    AgentRecipe(
        "mimo-v2-flash", model_types=("mimo_v2_flash",),
        name_aliases=("mimo-v2-flash",),
        vllm_tool_parser="mimo", sglang_tool_parser="mimo",
        sglang_reasoning_parser="qwen3", reasoning="always"),
    AgentRecipe(
        "step3.5", model_types=("step3p5", "step3p7"),
        name_aliases=("step-3.5", "step-3.7"),
        vllm_tool_parser="step3p5", sglang_tool_parser="step3p5",
        vllm_reasoning_parser="step3p5", sglang_reasoning_parser="step3p5",
        reasoning="always"),
    AgentRecipe(
        "step5", model_types=("step5_vl",), name_aliases=("step-5",),
        vllm_tool_parser="step5", sglang_tool_parser="step5",
        vllm_reasoning_parser="step5", sglang_reasoning_parser="step5",
        reasoning="always"),
    AgentRecipe(       # nemotron_h is also the type of older ones
        "nemotron_3", model_types=("nemotron_h", "nemotron_h_omni",
                                   "nemotronh_nano_omni_reasoning_v3"),
        name_aliases=("nemotron-3", "nemotron-3.5", "cascade-3"),
        require_markers=("nemotron-3", "nemotron-3.5", "cascade-3"),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="nemotron_v3",
        sglang_reasoning_parser="nemotron_3", reasoning="always"),
    AgentRecipe(       # granite is also the type of 3.x
        "granite-4.2", model_types=("granite",),
        name_aliases=("granite-4.2",), require_markers=("granite-4.2",),
        vllm_tool_parser="granite_toolcall_parser",
        sglang_tool_parser="granite_toolcall_parser",
        vllm_reasoning_parser="granite_thinking_parser",
        sglang_reasoning_parser="granite_thinking_parser",
        reasoning="always"),
    AgentRecipe(       # 4.1 writes its calls word for word as 4.0 does
        "granite-4", model_types=("granite", "granitemoehybrid"),
        name_aliases=("granite-4.0", "granite-4.1"),
        require_markers=("granite-4.0", "granite-4.1"),
        vllm_tool_parser="granite4", sglang_tool_parser="auto"),
    AgentRecipe(
        "muse_glimmer", model_types=("muse_glimmer",),
        name_aliases=("muse-glimmer",),
        vllm_tool_parser="muse_glimmer", sglang_tool_parser="muse",
        vllm_reasoning_parser="muse_glimmer", sglang_reasoning_parser="muse",
        reasoning="always"),
    AgentRecipe(
        "muse_spark", model_types=("muse_spark",),
        name_aliases=("muse-spark",),
        vllm_tool_parser="muse", sglang_tool_parser="muse",
        vllm_reasoning_parser="muse", sglang_reasoning_parser="muse",
        reasoning="always", prefer_expert_parallel=True),
    AgentRecipe(
        "inkling2", model_types=("inkling2", "inkling2_loop"),
        name_aliases=("inkling-2",),
        vllm_tool_parser="inkling", sglang_tool_parser="inkling2",
        vllm_reasoning_parser="inkling", sglang_reasoning_parser="inkling",
        reasoning="always"),
    AgentRecipe(
        "inkling", model_types=("inkling_mm_model",),
        name_aliases=("inkling",),
        vllm_tool_parser="inkling", sglang_tool_parser="inkling",
        vllm_reasoning_parser="inkling", sglang_reasoning_parser="inkling",
        reasoning="always"),
    AgentRecipe(       # bailing_hybrid is also the type of Ling 2.x and Ring
        "ling3", model_types=("bailing_hybrid", "bailing_moe_v3_vl"),
        name_aliases=("ling-3.0", "ling-3.1", "ling-3.2", "ling-3.3"),
        require_markers=("ling-3.0", "ling-3.1", "ling-3.2", "ling-3.3"),
        vllm_tool_parser="ling3", sglang_tool_parser="ling3",
        vllm_reasoning_parser="ling3", sglang_reasoning_parser="ling3",
        reasoning="always", prefer_expert_parallel=True),
    AgentRecipe(
        "laguna", model_types=("laguna",), name_aliases=("laguna",),
        vllm_tool_parser="poolside_v1", sglang_tool_parser="poolside_v1",
        vllm_reasoning_parser="poolside_v1",
        sglang_reasoning_parser="poolside_v1", reasoning="always"),
    AgentRecipe(       # writes its calls as GLM-4.7 does
        "flint", model_types=("flint",), name_aliases=("flint",),
        vllm_tool_parser="glm47", sglang_tool_parser="flint",
        vllm_reasoning_parser="glm47", sglang_reasoning_parser="flint",
        reasoning="always"),
    AgentRecipe(
        "k2_horizon", model_types=("k2_horizon",),
        name_aliases=("k2-horizon", "jais-3"),
        vllm_tool_parser="k2_horizon", sglang_tool_parser="k2_horizon",
        vllm_reasoning_parser="k2_horizon",
        sglang_reasoning_parser="k2_horizon", reasoning="always",
        prefer_expert_parallel=True),
    AgentRecipe(
        "hy3", model_types=("hy_v3",), name_aliases=("hy3",),
        vllm_tool_parser="hy_v3", sglang_tool_parser="hunyuan",
        vllm_reasoning_parser="hy_v3", sglang_reasoning_parser="hunyuan",
        reasoning="always"),
    AgentRecipe(
        "hy4", model_types=("hy_v4", "hy_v4_vl", "hy_v4_flash"),
        name_aliases=("hy4", "hy4.1"),
        vllm_tool_parser="hy_v4", sglang_tool_parser="hunyuan",
        vllm_reasoning_parser="hy_v4", sglang_reasoning_parser="hunyuan",
        reasoning="always"),
    AgentRecipe(
        "hunyuan-a13b", model_types=("hunyuan_v1_moe",),
        name_aliases=("hunyuan-a13b",),
        vllm_tool_parser="hunyuan_a13b", sglang_tool_parser="auto",
        vllm_reasoning_parser="hunyuan_a13b", sglang_reasoning_parser="auto",
        reasoning="always"),
    AgentRecipe(       # the 8B-A1B thinks, though its name does not say so
        "lfm2.5-moe", model_types=("lfm2_moe",),
        name_aliases=("lfm2.5-8b-a1b",), require_markers=("lfm2.5-8b-a1b",),
        vllm_tool_parser="lfm2", sglang_tool_parser="lfm2",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="always"),
    AgentRecipe(
        "lfm2", model_types=("lfm2", "lfm2_moe"),
        name_aliases=("lfm2", "lfm2.5"),
        vllm_tool_parser="lfm2", sglang_tool_parser="lfm2",
        vllm_reasoning_parser="qwen3",
        sglang_reasoning_parser="qwen3-thinking",
        reasoning="markers", thinking_markers=("thinking",)),
    AgentRecipe(
        "lfm3", model_types=("lfm3",), name_aliases=("lfm3",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="always"),
    AgentRecipe(
        "minicpm5-moe", model_types=("minicpm5_moe",),
        name_aliases=("minicpm5-15b",),
        vllm_tool_parser="minicpm5", sglang_tool_parser="minicpm5",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="always"),
    AgentRecipe(       # the small ones say they are a llama
        "minicpm5", model_types=("llama",), name_aliases=("minicpm5",),
        require_markers=("minicpm5",),
        vllm_tool_parser="minicpm5", sglang_tool_parser="minicpm5",
        sglang_reasoning_parser="qwen3", reasoning="always"),
    AgentRecipe(
        "minicpm-v", model_types=("minicpmv4_6", "minicpmv4_7"),
        name_aliases=("minicpm-v-4.6", "minicpm-v-4.7"),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="minicpmv", sglang_reasoning_parser="qwen3",
        reasoning="always"),
    AgentRecipe(
        "intern-s2", model_types=("intern_s2_preview", "interns2_mobius"),
        name_aliases=("intern-s2",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="always"),
    AgentRecipe(
        "intern-s1", model_types=("interns1",), name_aliases=("intern-s1",),
        vllm_tool_parser="internlm", sglang_tool_parser="interns1",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="interns1",
        reasoning="always"),
    AgentRecipe(
        "trinity-large", model_types=("afmoe",),
        name_aliases=("trinity-large-thinking",),
        require_markers=("trinity-large-thinking",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="auto",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1", reasoning="always"),
    AgentRecipe(
        "trinity-mini", model_types=("afmoe",),
        name_aliases=("trinity-mini",), require_markers=("trinity-mini",),
        vllm_tool_parser="hermes", sglang_tool_parser="auto",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1", reasoning="always"),
    AgentRecipe(
        "mellum2", model_types=("mellum",), name_aliases=("mellum2",),
        vllm_tool_parser="hermes", sglang_tool_parser="auto",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="auto",
        reasoning="markers", thinking_markers=("thinking",)),
    AgentRecipe(
        "nanbeige", model_types=("nanbeige",), name_aliases=("nanbeige4.3",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="nanbeige",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="nanbeige",
        reasoning="always"),
    AgentRecipe(
        "olmo3", model_types=("olmo3",), name_aliases=("olmo-3", "olmo-3.1"),
        vllm_tool_parser="olmo3", sglang_tool_parser="auto",
        vllm_reasoning_parser="olmo3", sglang_reasoning_parser="auto",
        reasoning="markers", thinking_markers=("think",)),
    AgentRecipe(
        "ernie-4.5", model_types=("ernie4_5_moe",),
        name_aliases=("ernie-4.5",), require_markers=("thinking",),
        vllm_tool_parser="ernie45", sglang_tool_parser="auto",
        vllm_reasoning_parser="ernie45", sglang_reasoning_parser="auto",
        reasoning="always"),
    AgentRecipe(
        "seed_oss", model_types=("seed_oss",), name_aliases=("seed-oss",),
        vllm_tool_parser="seed_oss", sglang_tool_parser="auto",
        vllm_reasoning_parser="seed_oss", sglang_reasoning_parser="auto",
        reasoning="always"),
    AgentRecipe(
        "dots3", model_types=("dots3_note",), name_aliases=("dots3-note",),
        vllm_tool_parser="dots", sglang_tool_parser="dots",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="dots",
        reasoning="always", prefer_expert_parallel=True),
    AgentRecipe(
        "ergo", model_types=("ergo",), name_aliases=("ergo",),
        vllm_tool_parser="ergo", sglang_tool_parser="ergo",
        vllm_reasoning_parser="ergo", sglang_reasoning_parser="ergo",
        reasoning="always", prefer_expert_parallel=True),
    AgentRecipe(
        "beam", model_types=("beam",), name_aliases=("beam-1.0",),
        vllm_tool_parser="beam", sglang_tool_parser="beam",
        vllm_reasoning_parser="beam", sglang_reasoning_parser="beam",
        reasoning="always"),
    AgentRecipe(
        "zaya", model_types=("zaya",), name_aliases=("zaya1", "zaya1.5"),
        vllm_tool_parser="zaya", sglang_tool_parser="auto",
        vllm_reasoning_parser="zaya", sglang_reasoning_parser="auto",
        reasoning="always"),
    AgentRecipe(
        "ripple", model_types=("ricursive",), name_aliases=("ripple-65b",),
        vllm_tool_parser="ripple", sglang_tool_parser="auto",
        vllm_reasoning_parser="ripple", sglang_reasoning_parser="auto",
        reasoning="always"),
    AgentRecipe(
        "llama4", model_types=("llama4",), name_aliases=("llama-4",),
        vllm_tool_parser="llama4_pythonic", sglang_tool_parser="pythonic",
        gated_hint=True),
    AgentRecipe(
        "llama", model_types=("llama",), name_aliases=("llama",),
        vllm_tool_parser="llama3_json", sglang_tool_parser="llama3",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1",
        reasoning="markers", thinking_markers=("r1", "thinking"),
        gated_hint=True),
    AgentRecipe(
        "mistral", model_types=("mistral", "mixtral", "mistral3",
                                "ministral3", "mistral_large4",
                                "mistral_large5"),
        name_aliases=("mistral", "mixtral", "ministral", "devstral",
                      "magistral"),
        vllm_tool_parser="mistral", sglang_tool_parser="mistral",
        vllm_reasoning_parser="mistral", sglang_reasoning_parser="mistral",
        reasoning="markers",
        thinking_markers=("magistral", "reasoning", "mistral-small-4",
                          "mistral-medium-3.5", "mistral-large-4"),
        reasoning_model_types=("mistral_large4", "mistral_large5")),
    AgentRecipe(
        "gpt_oss", model_types=("gpt_oss",), name_aliases=("gpt-oss",),
        vllm_tool_parser="openai", sglang_tool_parser="gpt-oss",
        vllm_reasoning_parser="openai_gptoss",
        sglang_reasoning_parser="gpt-oss", reasoning="always",
        note="this model thinks before it answers; the reasoning parser "
             "of its family keeps that out of the answer"),
)

# Unknown families: vLLM's hermes parser is the most common tool format
# among fine-tunes; it is a FALLBACK and the plan says so. SGLang reads the
# format from the model's chat template, and turns tool calls off with a line
# in its log when it does not recognize it.
FALLBACK_RECIPE = AgentRecipe(
    "unknown", vllm_tool_parser="hermes", sglang_tool_parser="auto",
    sglang_reasoning_parser="auto", reasoning="always",
    note="Manifold does not know this model's family: how it writes tool "
         "calls is a guess, and is tried once the server runs")

_NO_CHAT = AgentRecipe("embeddings or scores")      # needs no parser at all (Phase 397)

# What reads the calls of a model by the form in its chat template (Phase 391):
# vLLM's parser and SGLang's. None: the engine has none for it. SGLang goes by
# the template itself when it is told "auto", which does not cover the forms
# whose parser is named here.
_READS_FORM: dict[str, tuple[str | None, str | None]] = {
    "hermes": ("hermes", "hermes"),
    "mistral": ("mistral", "mistral"),
    "qwen3_coder": ("qwen3_coder", "auto"),
    "glm": ("glm47", "auto"),
    "kimi_k2": ("kimi_k2", "auto"),
    "minicpm5": ("minicpm5", "auto"),
    "lfm2": ("lfm2", "auto"),
    "gemma4": ("gemma4", "auto"),
    "hy_v3": ("hy_v3", "auto"),
    "granite": ("granite", None),
    "xlam": ("xlam", "hermes"),         # it takes a list between the tags too
    "nemotron": (None, None),
    # vLLM's is for gpt-oss itself: it goes by the ids of its tokens.
    "harmony": (None, "auto"),
}
# The forms that our table counts on for a family whose parser many share.
# A family with a parser of its own keeps it, whatever its template looks like.
_FORM_OF_PARSER = {vllm: form for form, (vllm, _) in _READS_FORM.items() if vllm} | {
    "glm45": "glm", "llama3_json": "llama"}


def _has_marker(name: str, marker: str) -> bool:
    """`marker` as a whole token of the lowercased model id (tokens are
    split on - _ / : and a trailing .gguf). "r1" matches deepseek-r1 but
    not "char1ie"."""
    return re.search(rf"(?:^|[-_/:]){re.escape(marker)}(?:$|[-_/:]|\.gguf$)",
                     name) is not None


def match_recipe(model_id: str, model_type: str | None
                 ) -> tuple[AgentRecipe, str]:
    """(recipe, parser_confidence): "known" for a table hit, "fallback"
    otherwise. A plan can also say "template" (its chat template decided) and
    "none" (no parser reads this model's calls).

    A model type read from config.json decides on its own: a known type
    that no recipe lists is a fallback, never re-guessed from the name
    ("x/llamafied-mistral" is a mistral). Name aliases are consulted only
    when the type is unknown - a gated config, a GGUF repo."""
    name = (model_id or "").lower()
    mt = (model_type or "").lower()

    def markers_ok(recipe: AgentRecipe) -> bool:
        return not recipe.require_markers or any(
            _has_marker(name, m) for m in recipe.require_markers)

    if mt:
        for recipe in RECIPES:
            if mt in recipe.model_types and markers_ok(recipe):
                return recipe, "known"
        return FALLBACK_RECIPE, "fallback"
    for recipe in RECIPES:
        if (any(_has_marker(name, a) for a in recipe.name_aliases)
                and markers_ok(recipe)):
            return recipe, "known"
    return FALLBACK_RECIPE, "fallback"


def needs_repo_code(model: dict, recipe: AgentRecipe) -> bool | None:
    """Whether vLLM and SGLang need the Python from the model's repo. None when
    the repo has some and we do not know whether they have it themselves."""
    if model.get("custom_code") is False:
        return False                        # a copy that was made without it
    kind = (model.get("model_type") or "").lower()
    # Copies of Kimi K2 say that they are a DeepSeek V3.
    if (kind in NEEDS_REPO_CODE or recipe.family == "kimi_k2"
            or not kind and NEEDS_REPO_CODE.intersection(recipe.model_types)):
        return True
    unknown = model.get("custom_tokenizer") or (
        model.get("custom_code") and recipe is FALLBACK_RECIPE)
    return None if unknown and kind not in IGNORES_REPO_CODE else False


def sees_tools(model: dict, recipe: AgentRecipe, engine: str) -> bool | None:
    """Whether the model gets to see the tools of a request. None when the engine
    does not go by the template in the repo: llama.cpp writes the tools into the
    prompt of a model whose template lacks them, and Mistral's own models are
    served with Mistral's tokenizer."""
    if (engine == "llamacpp" or recipe.family == "mistral"
            or (model.get("model_type") or "").lower() in _OWN_PROMPT):
        return None
    return model.get("template_shows_tools")


def _reasoning_on(recipe: AgentRecipe, model_id: str,
                  model_type: str | None) -> bool:
    name = (model_id or "").lower()
    if recipe.reasoning == "always":
        return True
    if model_type and model_type.lower() in recipe.reasoning_model_types:
        return True
    if recipe.reasoning == "unless_instruct":
        return not _has_marker(name, "instruct")
    if recipe.reasoning == "markers":
        return any(_has_marker(name, m) for m in recipe.thinking_markers)
    return False


def resolve_parsers(recipe: AgentRecipe, engine: str, model_id: str,
                    model_type: str | None, never_thinks: bool | None = False
                    ) -> tuple[str, str]:
    """(tool_call_parser, reasoning_parser) for this engine; "" = none.
    llama.cpp needs no parser flags: --jinja applies the model's own chat
    template, tool format included. A student whose template asks for no thought
    has none to take apart, and SGLang would look for one (Phase 668)."""
    if engine == "llamacpp":
        return "", ""
    tool = (recipe.vllm_tool_parser if engine == "vllm"
            else recipe.sglang_tool_parser)
    reasoning = ""
    if _reasoning_on(recipe, model_id, model_type) and not never_thinks:
        reasoning = (recipe.vllm_reasoning_parser if engine == "vllm"
                     else recipe.sglang_reasoning_parser)
    return tool, reasoning


def parser_of_template(model: dict, recipe: AgentRecipe, engine: str
                       ) -> tuple[str | None, bool]:
    """(tool parser, whether the template decides). It does for a family that we
    do not know, and for a fine-tune that writes its calls in another form than
    the family it says it is: Hermes 3 calls itself a llama. A parser for the
    wrong form lets every call through as plain text."""
    form = model.get("template_call_form")
    ours = _FORM_OF_PARSER.get(recipe.vllm_tool_parser)
    if engine == "llamacpp" or not form or not ours or (
            form == ours and recipe is not FALLBACK_RECIPE):
        return None, False
    return _READS_FORM[form][engine != "vllm"], True


def parsers_by_name(model_id: str) -> dict | None:
    """What the template of each engine takes for this model, going by its name
    alone. None when the name says nothing: another family, or a path to
    somebody's own model."""
    recipe, known = match_recipe(model_id, None)
    if known != "known" or model_id.startswith("/") or re.search(
            r"(?i)embed|rerank", model_id):         # Qwen3-Embedding is no Qwen3 to talk to
        return None
    return {engine: dict(zip(("tool_call_parser", "reasoning_parser"),
                             resolve_parsers(recipe, engine, model_id, None)))
            for engine in ("vllm", "sglang")}


def parsers_of(model: dict) -> dict | None:
    """The same for a model whose files were read: somebody's own (Phase 626). Of a
    family that we do not know only what its chat template shows."""
    if not model.get("config_available") or model.get("gives") in (
            "embeddings", "scores", "drafts"):
        return None
    name, kind = model["model_id"], model.get("model_type")
    recipe, known = match_recipe(name, kind)
    found = {}
    for engine in ("vllm", "sglang"):
        tool, reasoning = (resolve_parsers(recipe, engine, name, kind,
                                           model.get("template_never_thinks"))
                           if known == "known" else ("", ""))
        from_template, decides = parser_of_template(model, recipe, engine)
        tool = from_template if decides else tool
        needs = {"tool_call_parser": tool, "reasoning_parser": reasoning}
        found[engine] = {field: parser for field, parser in needs.items() if parser}
    return found if any(found.values()) else None


def _spelled_here(engine: str, name: str, given: str) -> str | None:
    """How this engine writes the parser that was asked for, when it is one of
    ours in another spelling: SGLang has "deepseek-r1", vLLM "deepseek_r1"."""
    ours = {getattr(recipe, f"{engine}_{name.replace('_call', '')}")
            for recipe in (*RECIPES, FALLBACK_RECIPE)} - {""}
    if name == "tool_call_parser":
        ours |= {pair[engine == "sglang"] for pair in _READS_FORM.values()} - {None}

    def bare(text: str) -> str:
        return re.sub(r"[-_. ]", "", text).lower()
    same = sorted(one for one in ours if bare(one) == bare(given))
    return same[0] if len(same) == 1 and given not in ours else None


def parser_advice(template, parameters: dict) -> dict:
    """{"advice": ...} for a server that is started without a parser of its
    model's family, or without the repo code that it needs (Phase 384), or with a
    parser's name as the other engine writes it (Phase 554) or one that this engine
    does not have (Phase 616), else {}. Said to
    whoever queues it and whoever looks at it (Phase 374). Another parser that
    somebody chose is left alone."""
    engine = {"vllm-serve": "vllm", "sglang-serve": "sglang"}.get(template.original)
    title = {"vllm": "vLLM", "sglang": "SGLang"}.get(engine)
    model = str(parameters.get("model_id") or "")
    needs = (parsers_by_name(model) or {}).get(engine) or {}
    flags = str(parameters.get("extra_args") or "")
    lacks, so = [], []
    for name, flag, effect in (
            ("reasoning_parser", "--reasoning-parser", "its thoughts can stand in its answers"),
            ("tool_call_parser", "--tool-call-parser", "its tool calls can arrive as plain text")):
        default = next((p.default for p in template.parameters if p.name == name), "")
        has = parameters.get(name, default)
        if needs.get(name) and has != needs[name] and has in (None, "", default) \
                and flag not in flags:
            lacks.append(f"{name}={needs[name]}")
            so.append(effect)
    said = []
    for name in ("reasoning_parser", "tool_call_parser") if engine else ():
        given = str(parameters.get(name) or "").strip()
        if not given:
            continue
        if right := _spelled_here(engine, name, given):
            said.append(
                f"{title} writes {name}={given} as {right}, and a server with a name that "
                f"it does not know stops while it starts. End the job and queue it "
                f"again with {name}={right}.")
        elif unknown := engine_options.unknown_parser(engine, name, given):
            version, like_it = unknown
            right = needs.get(name)
            said.append(
                f"{title} {version} has no {name} called {given}, and a server with a name "
                f"that it does not know stops while it starts. "
                + (f"Going by its name, {model} needs {name}={right}. " if right else
                   f"Names like it are {', '.join(like_it)}. " if like_it else "")
                + "Unless you know that the image has it, end the job and queue it again "
                  "with another one.")
    if needs and parameters.get("allow_remote_code") in (None, False, "", "false") \
            and needs_repo_code({}, match_recipe(model, None)[0]):
        said.append(
            f"Going by its name, {model} needs allow_remote_code=true, and this job "
            f"was queued without: its server stops while it starts, because it needs "
            f"the Python from the model's repo. policy.yaml has to permit that "
            f"(launch: allow_remote_code: true).")
    if lacks:
        said.append(
            f"Going by its name, {model} needs {' and '.join(lacks)}, and this job was "
            f"queued without: {' and '.join(so)}. To change that, end the job and "
            f"queue it again with {'both' if len(lacks) > 1 else 'this parser'}.")
    return {"advice": " ".join(said)} if said else {}


# -- memory arithmetic ------------------------------------------------------------


def _is_mla(model: dict) -> bool:
    """Multi-head latent attention (DeepSeek V2/V3, Kimi K2): the config
    carries the latent's two dimensions."""
    return bool(model.get("num_hidden_layers") and model.get("kv_lora_rank")
                and model.get("qk_rope_head_dim") is not None)


def _layers_word(model: dict) -> str:
    """"layers", or what the caches belong to when some layers run several
    times for each token."""
    if model.get("kv_caches"):
        return (f"layer runs ({model['num_hidden_layers']} layers that run "
                f"more than once)")
    return "layers"


def kv_bytes_per_token(model: dict, kv_dtype: str
                       ) -> tuple[float | None, str, str]:
    """(KV-cache bytes per token for ONE copy of the whole model, kind,
    basis). Tensor parallelism can store more than one copy: see
    kv_copies_under_tp.

    kind: "exact" (every input read from config.json), "assumed" (one
    documented default applied), "heuristic" (no config: scaled from the
    parameter count) or "unknown"."""
    b = _KV_DTYPE_BYTES.get(kv_dtype, 2.0)
    # A layer that runs twice for each token keeps two caches (Phase 379).
    layers = model.get("kv_caches") or model.get("num_hidden_layers")
    rank, rope = model.get("kv_lora_rank"), model.get("qk_rope_head_dim")
    if _is_mla(model):
        per = layers * (rank + rope) * b
        return per, "exact", (
            f"MLA latent cache: {layers} layers x ({rank} kv_lora_rank + "
            f"{rope} rope dims) x {b:g} bytes")
    heads, kv, hd = (model.get("num_attention_heads"),
                     model.get("num_key_value_heads"), model.get("head_dim"))
    if layers and hd and (kv or heads):
        per = 2 * layers * (kv or heads) * hd * b
        basis = (f"GQA: 2 (K,V) x {layers} {_layers_word(model)} x "
                 f"{kv or heads} KV heads x {hd} head_dim x {b:g} bytes")
        if model.get("sliding_window"):
            basis += ("; an upper bound - sliding-window layers are counted "
                      "at full context")
        if not kv:
            return per, "assumed", basis + (
                " (config.json has no num_key_value_heads: multi-head "
                "attention assumed, the transformers default)")
        return per, "exact", basis
    params_b = model.get("params_b") or parse_model_params_b(
        model.get("model_id") or "")
    if params_b:
        # Fitted on Llama/Qwen GQA geometry: ~130 KB/token at 8B, ~390 at
        # 70B in bf16. A model without grouped-query attention needs ~4x.
        per = 46_000 * math.sqrt(params_b) * (b / 2.0)
        return per, "heuristic", (
            f"heuristic: ~{per / 1024:.0f} KiB/token scaled from "
            f"~{params_b:g}B params (no architecture config; assumes "
            f"grouped-query attention - a multi-head model needs ~4x)")
    return None, "unknown", ("no architecture config and no parameter "
                             "count: the KV cache cannot be sized")


# The architectures whose layers llama.cpp keeps in different ways, as our count
# has them (Phase 395; read in 1.2.0: src/models/*.cpp and create_memory). Any
# other one is counted in full there.
LLAMACPP_LAYERED = frozenset({
    "gemma3", "gemma4", "gpt-oss", "muse-glimmer", "spark2_5",      # windows
    "qwen3next", "qwen35", "qwen35moe", "qwen4exp",                 # states
    "nemotron_h", "nemotron_h_moe", "granitehybrid"})
LLAMACPP_BATCH = 512            # its --ubatch-size, which the template leaves alone


@dataclass(frozen=True)
class KvNeed:
    """What ONE conversation takes in the KV cache, in bytes."""
    per_token: float            # of the layers that keep all of it
    per_window_token: float = 0.0   # of those that keep only its end,
    window: int = 0                 # and how many tokens that is
    fixed: float = 0.0          # of those that keep a state of one size

    def bytes_for(self, tokens: int) -> float:
        return (self.per_token * tokens
                + self.per_window_token * min(tokens, self.window) + self.fixed)

    def tokens_in(self, room: float) -> int:
        """The longest conversation that `room` bytes hold."""
        room -= self.fixed
        if room <= 0:
            return 0
        if room > (self.per_token + self.per_window_token) * self.window:
            room -= self.per_window_token * self.window
            return int(room / self.per_token)
        return int(room / (self.per_token + self.per_window_token))


def _in_equal_groups(full: int, windowed: int) -> tuple[int, int]:
    """vLLM puts the layers of each kind into groups of one size and fills
    the last one up: 12 full and 33 windowed layers take the room of 12 and
    36. With nearly as many of both, all take the room of the larger kind."""
    size, largest = sorted((full, windowed))
    if largest < 1.5 * size:
        size = largest
    return tuple(math.ceil(count / size) * size for count in (full, windowed))


def _inkling_convolutions(model: dict, heads: int, dim: int, tp: int) -> int:
    """Bytes that vLLM 0.36.0 keeps for one token and one cache of Inkling,
    on all ranks together. Each KV head gets a row of a power of two, always
    in 16 bits. Inkling 2 keeps the whole hidden state on every rank."""
    local = max(1, heads // tp)
    whole = str(model.get("model_type") or "").startswith("inkling2")
    row = 2 * dim + 2 * (model["hidden_size"] // (local if whole else heads))
    return tp * local * 2 * (1 << (row - 1).bit_length())


def layered_kv_need(model: dict, kv_dtype: str, engine: str, *,
                    tensor_parallel: int, pipeline_parallel: int,
                    gpu_vram_gb: float | None
                    ) -> tuple[KvNeed, float, str] | None:
    """(need, copies of the full layers, basis) for a model whose layers do
    not all keep the whole conversation; None for every other model, and
    whenever its config.json does not say enough (Phase 223).

    Counted in full, Gemma 4 31B took 32 GB for two conversations of 32k
    tokens; 10 of its 60 layers keep them. Each engine reserves its own way
    (read in vLLM 0.36.0 and SGLang 1.0.1):
      - vLLM: a windowed layer needs the window and the tokens of the
        batches on their way (two, and one more for each further pipeline
        stage; 8,192 tokens each, 16,384 from 160 GB of GPU memory on). A
        state layer needs two states, and a third for the block they share.
      - SGLang: windowed layers are counted in full, because its pool for
        them grows with the other one. With state layers it gives them 0.9
        of what it gives the KV cache.
      - llama.cpp: a windowed layer needs the window and one batch, in
        steps of 256 tokens; a state layer one state, for each slot. It keeps
        two index keys for each token, the key and its group's.
    vLLM keeps the inputs of Inkling's short convolutions like a windowed
    layer, one for each cache and with more bytes than the cache itself: 13 GB
    for one conversation with Inkling 2 Mini, and it does not start without
    (Phase 379)."""
    layers = model.get("kv_layers")
    heads = model.get("num_key_value_heads") or model.get("num_attention_heads")
    dim = model.get("head_dim")
    if not layers or not layers["full"] or not heads or not dim \
            or _is_mla(model) or engine not in ("vllm", "sglang", "llamacpp"):
        return None
    llamacpp = engine == "llamacpp"
    if llamacpp and model.get("gguf_architecture") not in LLAMACPP_LAYERED:
        return None
    b = _KV_DTYPE_BYTES.get(kv_dtype, 2.0)
    # llama.cpp gives whole layers to each GPU, which copies nothing.
    tp = 1 if llamacpp else max(1, int(tensor_parallel or 1))
    full_heads = layers.get("full_kv_heads") or heads
    full_dim = layers.get("full_head_dim") or dim
    # Every rank keeps at least one head: see kv_copies_under_tp.
    copies = max(1.0, tp / full_heads)
    full, windowed = layers["full"], layers["windowed"]
    if windowed and engine == "vllm":
        full, windowed = _in_equal_groups(full, windowed)
    per_token = 2 * full * full_heads * full_dim * b * copies
    caches = model.get("kv_caches") or model["num_hidden_layers"]
    basis = (f"{layers['full']} of {caches} {_layers_word(model)} keep "
             f"every token: 2 (K,V) x {full_heads} KV heads x {full_dim} "
             f"head_dim x {b:g} bytes each")
    if copies > 1:
        basis += (f", x {copies:g}: {full_heads} KV heads on {tp} "
                  f"tensor-parallel ranks, and each rank keeps one")
    index = layers.get("index_bytes") or 0
    if llamacpp:
        index = 2 * b * (layers.get("index_dim") or 0)
    if index:               # every rank keeps the whole index
        per_token += layers["full"] * index * tp
        basis += (f"; and {index:g} bytes for the index of the tokens"
                  + (f" on each of {tp} ranks" if tp > 1 else ""))
    per_window_token, window, fixed = 0.0, 0, 0.0
    if windowed:
        per_window_token = (2 * windowed * heads * dim * b
                            * max(1.0, tp / heads))
        if llamacpp:
            window = 256 * math.ceil((layers["window"] + LLAMACPP_BATCH) / 256)
            basis += (f"; {layers['windowed']} keep the last {layers['window']} "
                      f"and the batch that is being read, {window} at most")
        elif engine == "vllm":
            batch = 16_384 if (gpu_vram_gb or 0) >= 160 else 8_192
            window = (layers["window"]
                      + (max(1, int(pipeline_parallel or 1)) + 1) * batch)
            basis += (f"; {layers['windowed']} keep the last "
                      f"{layers['window']} and what is being worked "
                      f"on, {window} at most")
            if layers["convolutions"]:
                conv = caches * _inkling_convolutions(model, heads, dim, tp)
                per_window_token += conv
                basis += (f"; and {conv / 1024:.0f} KiB for each of those "
                          f"tokens for the short convolutions")
        else:
            per_token += per_window_token
            per_window_token = 0.0
            basis += (f"; an upper bound - {layers['windowed']} "
                      f"sliding-window layers are counted at full context")
    if layers["state"]:
        if engine != "sglang":
            states = 1.0 if llamacpp else 3.0
            fixed = states * layers["state"] * layers["state_bytes"]
            basis += (f"; {layers['state']} keep a state of one size, "
                      f"{fixed / 1e9:.2f} GB for each conversation")
        else:
            per_token *= 1.9
            basis += (f"; x 1.9: SGLang sets 0.9 of that aside for the "
                      f"{layers['state']} layers that keep a state")
    return KvNeed(per_token, per_window_token, window, fixed), copies, basis


def kv_copies_under_tp(model: dict, tensor_parallel: int, engine: str
                       ) -> tuple[float | None, str]:
    """(copies, why): how many copies of the model's KV cache ONE replica
    stores when it is spread over `tensor_parallel` GPUs. copies is None
    when that cannot be told.

    vLLM and SGLang shard the cache by KV HEAD, and every rank keeps at
    least one head. So:
      - enough heads to go round (tp <= KV heads): 1 copy, split evenly;
      - fewer heads than ranks: each rank keeps one, so tp / kv_heads
        copies (Qwen3-235B: 4 KV heads on 8 GPUs = 2 copies);
      - MLA: the latent is one "head" that every rank holds whole, so tp
        copies. (SGLang's --attn-dp-size exists to avoid exactly
        this; the plan does not pass it, so the plan pays for the copies.)
    llama.cpp splits LAYERS across GPUs, which copies nothing.

    With more than one rank and no head counts (config.json was not
    read) the answer is None, not 1: the real figure could be 2 or more.
    The budget then counts the cache once and says that it did."""
    tp = max(1, int(tensor_parallel or 1))
    if tp == 1 or engine == "llamacpp":
        return 1.0, ""
    if _is_mla(model):
        return float(tp), (f"x {tp}: each of the {tp} tensor-parallel ranks "
                           f"holds the whole MLA latent")
    kv = model.get("num_key_value_heads") or model.get("num_attention_heads")
    if not kv:
        return None, (f"the KV-head count is unknown, so how many copies "
                      f"{tp} tensor-parallel ranks store is unknown too: "
                      f"counted ONCE here, and the real cache may be "
                      f"larger")
    if tp > kv:
        return tp / kv, (f"x {tp / kv:g}: {kv} KV heads on {tp} "
                         f"tensor-parallel ranks, and each rank keeps one")
    return 1.0, ""


def compute_memory_budget(*, weights_gb: float | None, model: dict,
                          target_context: int, max_num_seqs: int = 1,
                          tensor_parallel: int = 1,
                          gpu_vram_gb: float | None,
                          gpu_count: int = 1, gpu_arch: str | None = None,
                          kv_dtype: str = "auto", engine: str = "vllm",
                          free_vram_gb: float | None = None,
                          pipeline_parallel: int = 1) -> dict:
    """Will one replica of this model fit, and how much context does it get?

    pipeline_parallel (Phase 118, a cluster plan) splits the model's LAYERS
    into that many stages, each on its own tensor_parallel GPUs: the
    replica then spans tensor_parallel x pipeline_parallel GPUs. Usable
    memory and the per-GPU overhead count all of them; the KV cache is
    sized as before, because each stage keeps only its own layers' cache,
    so the stages together hold one copy (times what tensor parallelism
    replicates).

    gpu_vram_gb is PER GPU; one replica spans `tensor_parallel` of the
    box's `gpu_count` GPUs. KV is sized for `max_num_seqs` sequences of
    `target_context` tokens each, times the copies tensor parallelism
    stores (kv_copies_under_tp).

    free_vram_gb is for an existing box that is running other work: the
    memory free PER GPU, on its busiest card, at the last telemetry
    sample (the telemetry row keeps the maximum used across the cards, so
    this is the one figure it can give). Each engine claims memory its
    own way, so each is sized its own way there:
      - vLLM claims a fraction of each GPU's TOTAL memory and refuses to
        start when less than that is free. The plan lowers the fraction
        to fit, and returns it as `utilization` for the caller to pass
        as --gpu-memory-utilization.
      - SGLang measures what is free BEFORE it loads the weights and
        keeps (1 - mem_fraction_static) of THAT back, so its pool is
        0.88 x free. (Not 0.12 of the card's total: on a busy card that
        would understate the pool by 0.12 x what the other work holds.)
      - llama.cpp has no cap: it gets its usual 0.95 of what is free.
    A free figure LARGER than gpu_vram_gb means the two inputs disagree
    (they do not describe the same card). Nothing is sized from that:
    the verdict is "unknown" and the basis says why.

    Verdict: fits = all max_num_seqs full-length sequences fit; tight =
    at least one does, so the server can start with fewer parallel full
    contexts (vLLM and SGLang do that on their own; llama.cpp allocates
    every slot up front, so the plan must lower its slot count to
    sequences_at_target); no = not even one (vLLM refuses to start at
    that --max-model-len); unknown = a missing input. Catalog VRAM is
    taken at face value as GB, which leaves the ~7% GB/GiB gap as margin."""
    tp = max(1, int(tensor_parallel or 1))
    pp = max(1, int(pipeline_parallel or 1))
    span = tp * pp
    em = ENGINE_MEMORY.get(engine, ENGINE_MEMORY["vllm"])
    per_token, kv_kind, kv_basis = kv_bytes_per_token(model, kv_dtype)
    kv_copies, copies_why = kv_copies_under_tp(model, tp, engine)
    notes: list[str] = []
    if per_token is not None and kv_copies is None:
        # Unknown copies: the cache is counted once, and the reader is told.
        kv_basis = f"{kv_basis}; {copies_why}"
        notes.append(copies_why)
    elif per_token is not None and kv_copies != 1:
        per_token *= kv_copies
        kv_basis = f"{kv_basis}, {copies_why}"
    need = None if per_token is None else KvNeed(per_token)
    layered = layered_kv_need(
        model, kv_dtype, engine, tensor_parallel=tp, pipeline_parallel=pp,
        gpu_vram_gb=gpu_vram_gb)
    if layered is not None:
        need, kv_copies, kv_basis = layered
        kv_kind = "exact"
        # What the reader sees is the average over one full conversation.
        per_token = need.bytes_for(target_context) / target_context
    overhead = round(em.overhead_gb_per_gpu * span, 2)
    if kv_dtype in _FP8_KV and gpu_arch not in FP8_KV_ARCHES:
        notes.append(f"an fp8 KV cache needs Hopper, Ada or Blackwell; "
                     f"this GPU is {gpu_arch or 'unrecognised'}")
    out: dict = {
        "weights_gb": None if weights_gb is None else round(weights_gb, 2),
        "kv_cache_gb": None,
        # For one replica: every copy tensor parallelism stores is in it.
        # kv_copies None = the copies are unknown and ONE is counted.
        "kv_bytes_per_token": None if per_token is None else int(per_token),
        "kv_copies": kv_copies,
        "kv_basis": kv_kind,
        "kv_detail": kv_basis,
        "kv_dtype": kv_dtype,
        "overhead_gb": overhead,
        "overhead_basis": (f"heuristic: {em.overhead_gb_per_gpu:g} GB per "
                           f"GPU for CUDA context, CUDA graphs and peak "
                           f"activations"),
        "total_required_gb": None,
        "capacity_gb": None,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_count": gpu_count,
        "tensor_parallel": tp,
        **({"pipeline_parallel": pp} if pp > 1 else {}),
        "utilization": em.utilization,
        "free_vram_per_gpu_gb": None,
        "target_context": target_context,
        "max_num_seqs": max_num_seqs,
        "max_safe_context": None,
        "sequences_at_target": None,
        "verdict": "unknown",
        "basis": "",
        "notes": notes,
    }
    if not gpu_vram_gb:
        out["basis"] = "this GPU's VRAM is not in the provider catalog"
        return out
    utilization = em.utilization
    capacity = span * gpu_vram_gb * utilization
    sized = f"{span} x {gpu_vram_gb:g} GB at {utilization:.2f}"
    if free_vram_gb is not None and free_vram_gb > gpu_vram_gb:
        # No card has more free than it has. Cutting the free figure down
        # to the card size would make a busy box look idle, so nothing is
        # sized from either number.
        out["basis"] = (
            f"the two memory figures for this GPU disagree: the last "
            f"telemetry sample shows {free_vram_gb:g} GB free on one GPU, "
            f"which is more than the {gpu_vram_gb:g} GB one GPU is said to "
            f"have. The fit cannot be judged from them")
        return out
    if free_vram_gb is not None:
        free = max(0.0, free_vram_gb)
        note = (f"other work holds GPU memory here: sized against the "
                f"{free:.1f} GB free on the busiest GPU at the last "
                f"telemetry sample")
        if engine in ("llamacpp", "sglang"):
            # Both work from what is free. SGLang's slack is a share of the
            # memory that was free before it loaded the weights (read from
            # its KV-pool sizing on main, not yet seen on hardware), so
            # its usual 0.88 applies to the free figure, as llama.cpp's
            # 0.95 does.
            capacity = span * free * utilization
            sized = f"{span} x {free:.1f} GB free at {utilization:.2f}"
        else:
            # Rounded DOWN to the two decimals the flag carries, and never
            # above what an empty GPU is counted with. The same haircut an empty
            # GPU gets (0.90) is taken off what is free, as headroom for
            # the other work growing after the sample.
            utilization = min(utilization, math.floor(round(
                100 * utilization * free / gpu_vram_gb, 6)) / 100)
            capacity = span * gpu_vram_gb * utilization
            sized = f"{span} x {gpu_vram_gb:g} GB at {utilization:.2f}"
            if utilization < em.utilization:
                note += (f"; vLLM must be started with "
                         f"--gpu-memory-utilization {utilization:.2f}, or "
                         f"it takes all the memory that is free and leaves "
                         f"none for the other work to grow")
        notes.append(note)
        out["free_vram_per_gpu_gb"] = round(free, 2)
        out["utilization"] = utilization
    out["capacity_gb"] = round(capacity, 2)
    if weights_gb is None:
        out["basis"] = "the model's weight size is unknown"
        return out
    static = weights_gb + overhead
    if static >= capacity:
        out["max_safe_context"] = 0
        out["sequences_at_target"] = 0
        out["verdict"] = "no"
        out["total_required_gb"] = round(static, 2)
        out["basis"] = (f"arithmetic, not a measurement: {weights_gb:.1f} GB "
                        f"weights + {overhead:g} GB runtime overhead exceed "
                        f"{capacity:.1f} GB usable ({sized})")
        return out
    room = capacity - static
    if per_token is None:
        out["basis"] = (f"the weights fit with {room:.1f} GB to spare, but "
                        f"the KV cache cannot be sized: {kv_basis}")
        return out
    single = need.tokens_in(room * 1e9)
    max_pos = longest_text(model)
    max_safe = min(single, max_pos) if max_pos else single
    out["max_safe_context"] = (max_safe // 1024) * 1024 \
        if max_safe >= 1024 else 0
    if not max_pos:
        notes.append("max_safe_context is the KV room only: the model's "
                     "own context limit is unknown")
    one_gb = need.bytes_for(target_context) / 1e9
    seqs = int(room / one_gb)
    out["sequences_at_target"] = seqs
    kv_gb = one_gb * max_num_seqs
    out["kv_cache_gb"] = round(kv_gb, 2)
    out["total_required_gb"] = round(static + kv_gb, 2)
    out["verdict"] = ("fits" if seqs >= max_num_seqs else
                      "tight" if seqs >= 1 else "no")
    out["basis"] = (
        f"arithmetic, not a measurement: {weights_gb:.1f} GB weights + "
        f"{kv_gb:.1f} GB KV ({max_num_seqs} x {target_context} tokens, "
        f"{kv_dtype}; {kv_kind}) + {overhead:g} GB overhead (heuristic) "
        f"against {capacity:.1f} GB usable ({sized}); room for {seqs} "
        f"full-length sequence{'' if seqs == 1 else 's'}")
    return out


def choose_tensor_parallel(gpu_count: int, num_attention_heads: int | None,
                           num_key_value_heads: int | None
                           ) -> tuple[int, str]:
    """The largest TP size <= gpu_count that vLLM and SGLang accept.

    Their rule (vLLM's QKVParallelLinear; SGLang carries the same layer):
      - the attention heads must split evenly: heads % tp == 0;
      - the KV heads must split evenly too (kv % tp == 0), OR there are
        fewer KV heads than ranks and the ranks are a whole multiple of
        them (tp % kv == 0): each rank then keeps one, replicated.
    So 4 KV heads DO serve on 8 GPUs (Qwen's own card runs Qwen3-235B at
    tensor-parallel 8), at the price of a second copy of the KV cache,
    which kv_copies_under_tp charges. 8 KV heads on 3 GPUs do not.
    GPUs the rule leaves over go to data parallelism."""
    gpu_count = max(1, int(gpu_count or 1))
    if gpu_count == 1:
        return 1, "one GPU"
    if not num_attention_heads:
        return gpu_count, (
            f"attention-head count unknown: tensor_parallel={gpu_count} "
            f"could not be checked against vLLM's divisibility rule")
    kv = num_key_value_heads or num_attention_heads
    for size in range(gpu_count, 0, -1):
        if num_attention_heads % size:
            continue
        if kv % size == 0:
            return size, (f"largest size <= {gpu_count} GPUs dividing both "
                          f"{num_attention_heads} attention heads and {kv} "
                          f"KV heads")
        if size % kv == 0:
            return size, (f"largest size <= {gpu_count} GPUs dividing "
                          f"{num_attention_heads} attention heads; the {kv} "
                          f"KV heads are replicated, one per rank")
    return 1, "no larger size divides the head counts"   # pragma: no cover


def cluster_parallelism(gpus_per_node: int, nodes: int,
                        num_attention_heads: int | None,
                        num_key_value_heads: int | None
                        ) -> tuple[int, int, str]:
    """(tensor_parallel, pipeline_parallel, basis) for one replica spread
    over `nodes` machines of `gpus_per_node` GPUs each (Phase 118).

    Tensor parallelism stays INSIDE a node and pipeline parallelism goes
    ACROSS nodes, as vLLM's and SGLang's docs advise: tensor parallelism
    exchanges activations on every layer, which a socket mesh between
    machines (no InfiniBand, an encrypted tunnel) makes very slow, while
    pipeline stages only pass activations at a stage boundary. Every GPU
    of the cluster is used: TP x PP = gpus_per_node x nodes.

    TP is the largest size that divides gpus_per_node AND passes the
    engines' head rule (choose_tensor_parallel's). Normally that is the
    whole node; when the heads do not divide it, the rest of each node
    becomes more pipeline stages (PP = nodes x gpus_per_node / TP)."""
    gpus_per_node = max(1, int(gpus_per_node or 1))
    nodes = max(1, int(nodes or 1))
    if not num_attention_heads:
        return gpus_per_node, nodes, (
            f"tensor parallel {gpus_per_node} (the GPUs of one node) x "
            f"pipeline parallel {nodes} (one stage per node); the "
            f"attention-head count is unknown, so the engines' "
            f"divisibility rule could not be checked")
    kv = num_key_value_heads or num_attention_heads
    tp = 1
    for size in range(gpus_per_node, 0, -1):
        if gpus_per_node % size or num_attention_heads % size:
            continue
        if kv % size == 0 or size % kv == 0:
            tp = size
            break
    pp = nodes * (gpus_per_node // tp)
    basis = (f"tensor parallel {tp} inside each node, pipeline parallel "
             f"{pp} across the {nodes} nodes: TP x PP = {tp * pp} GPUs")
    if tp < gpus_per_node:
        basis += (f" ({num_attention_heads} attention heads / {kv} KV heads "
                  f"do not split over {gpus_per_node}; each node holds "
                  f"{gpus_per_node // tp} pipeline stages)")
    return tp, pp, basis


# -- hardware options ---------------------------------------------------------------


@dataclass
class HardwareOption:
    """One machine the plan could use, as plain data. kind "existing" is a
    connected instance (instance_id set); "launch" is a catalog type.
    capacity: "available" | "none" | "unknown" (a cloud that does not
    report capacity before a launch is tried). regions_offered is where
    the type is sold; regions_with_capacity only where the cloud says it
    can launch now (empty when it does not say). blocked is the reason
    this machine is refused whatever the memory arithmetic says: by
    something outside the compiler (policy.yaml), or by the engine itself
    (a quantized checkpoint this GPU generation cannot load, which the
    compiler adds to the candidate). A blocked option is ranked but never
    chosen.

    busy says other work runs here. free_vram_gb is then the memory free
    PER GPU on the box's busiest card at the last fresh telemetry sample
    (never a total across the cards), or None when no fresh sample says:
    the verdict is then "unknown", not a figure for an empty GPU.

    storage (Phase 117) is what a launch of this type can attach, as the
    caller worked it out: "persistent" (a filesystem lives where the type
    can launch), "scratch" (nothing persistent there), "unknown" (the
    cloud has volumes the caller could not list), or "" when the caller
    did not look. It is a label; it only moves the ranking when
    the request sets prefer_persistent.

    disk_gb (Phase 317) is the own disk of a machine that would be launched,
    None when the cloud does not say. only_its_disk: that cloud has no
    filesystems, so the model has to fit there."""
    kind: str
    provider: str
    instance_type: str
    gpus: int | None
    vram_per_gpu_gb: float | None
    gpu_arch: str | None
    price_usd_per_hour: float | None
    capacity: str = "unknown"
    regions_with_capacity: list[str] = field(default_factory=list)
    description: str = ""
    instance_id: str | None = None
    free_vram_gb: float | None = None
    busy: bool = False
    busy_note: str = ""
    port: int = 8080
    regions_offered: list[str] = field(default_factory=list)
    blocked: str = ""
    storage: str = ""
    disk_gb: float | None = None
    only_its_disk: bool = False
    # The machine's ordinary memory, None when the cloud does not say.
    ram_gb: float | None = None
    driver_cuda: float | None = None         # see CloudInstanceTypeSpec
    # Phase 118: a multi-node cluster planned as ONE machine of `nodes`
    # identical nodes; gpus and vram_per_gpu_gb are PER NODE, and
    # price_usd_per_hour is per node too (the plan multiplies it).
    nodes: int = 1


@dataclass
class PlanRequest:
    model_id: str
    workload: str = "agent"
    target_context: int | None = None
    engine_preference: str = "auto"
    enable_lora: bool = False
    quant_preference: str = "auto"
    prefix_caching: str = "auto"
    allow_remote_code: bool = False
    max_num_seqs: int | None = None
    # Rank a launch type that can attach persistent storage ahead of a
    # scratch-only one (after fit, before price). Off by default, so the
    # ranking is unchanged unless a caller asks (Phase 117).
    prefer_persistent: bool = False


# UD-Q4_K_M is Unsloth's Q4_K_M, and so are the others.
GGUF_PREFERENCE = ("Q4_K_M", "Q4_K", "Q4_K_XL", "Q5_K_M", "Q6_K", "Q8_0",
                   "Q4_K_S", "IQ4_NL", "IQ4_XS", "Q4_0", "BF16", "F16")
_ONLINE_QUANTS = frozenset({"auto", "none", "fp8"})
_VERDICT_RANK = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
_CAPACITY_RANK = {"available": 0, "unknown": 1, "none": 2}
# "unknown": the cloud has volumes the caller could not list.
_STORAGE_RANK = {"persistent": 0, "unknown": 1, "scratch": 2}
MAX_CANDIDATES = 12
# The images of vLLM and SGLang are 10 to 15 GB to download (December 2026) and
# about twice that on the disk, beside the system and the GPU driver.
ROOM_BESIDE_THE_MODEL_GB = 50
# What the system and the server's own processes take of the ordinary memory.
RAM_BESIDE_THE_TABLES_GB = 8


def engine_has(engine: str, model_type: str | None) -> bool | None:
    """Whether this engine has code for this type of model; None for a type
    that is not known here."""
    mt = (model_type or "").lower()
    if mt in NOT_IN_ENGINE[engine]:
        return False
    if mt in _PLAIN_TYPES or any(mt in recipe.model_types for recipe in RECIPES):
        return True
    return None


def _is_no_text_model(model: dict, engine: str) -> bool:
    """Whether the architecture is one for something else than text (Phase 400): its
    name says so, or HuggingFace does and the engine is not known to have it. Speech
    recognition is left out, because the engines have many models for that."""
    from .hf_lookup import DOES_SOMETHING_ELSE
    name, task = (model.get("architectures") or [""])[0], model.get("task")
    if (not name or name in SERVED_ANYWAY or engine_has(engine, model.get("model_type"))
            or name.endswith(("ForCausalLM", "LMHeadModel", "ChatModel"))):
        return False
    return bool(DOES_SOMETHING_ELSE.search(name)) or (
        task in _OTHER_TASKS and task != "automatic-speech-recognition")


def cannot_load(model: dict, engine: str) -> str | None:
    """Why this engine cannot load the model on any machine (Phase 396). None when
    it can, and when nobody can tell: a new kind of language model is no reason,
    because llama.cpp learns one every week and our list is older."""
    name, task, form = model.get("model_id"), model.get("task"), model.get("repo_form")
    if model.get("gives") == "drafts":
        return (f"{name} cannot be served by itself: it is a draft model, which only "
                f"speeds up another one. Serve that model, and name this one as its "
                f"speculative_model")
    if engine == "llamacpp" and model.get("gives") == "scores":
        why = ("it gives scores, and Manifold starts llama.cpp for text and for "
               "embeddings only")
    elif engine == "llamacpp":
        kind = model.get("gguf_architecture")
        if kind is None or kind in LLAMACPP_HAS or task not in _OTHER_TASKS:
            return None
        why = (f"HuggingFace lists it under {task}, and " + (
            f"llama.cpp has no code for its kind, '{kind}', in a release that Manifold "
            f"knows" if kind else
            "its file does not name a kind of model, as llama.cpp needs"))
    elif form == "adapter":
        return (f"{name} cannot be served by itself: it is a LoRA adapter. Merge it into "
                f"its base model with the lora-merge job, or load it into a server that "
                f"runs that model")
    elif (method := (model.get("quantization_config") or {}).get("quant_method")
          ) in QUANT_NOT_READ[engine]:
        return (f"{name} cannot be served here: its files are quantized with {method}, "
                f"{QUANT_NOT_READ[engine][method]}. Take the model that it was made from, "
                f"or a version of it in AWQ, GPTQ, FP8 or GGUF")
    elif engine == "vllm" and (model.get("quantization_config") or {}).get("embedding") and (
            unread := [key for key in model.get("vision_keys") or [] if key in NOT_READ_YET]):
        return (f"{name} cannot be served here: vLLM {NOT_READ_YET[unread[0]][engine]} has no "
                f"place for the numbers that unpack its vocabulary and its picture part, and "
                f"ends at the start. Take a GGUF version of it, which llama.cpp runs, or the "
                f"model that it was made from")
    elif form in ("diffusers", "no config"):
        why = (f"{_ENGINE_NAMES[engine]} starts from a config.json, and there is none"
               + (": it is a pipeline for the diffusers library" if form == "diffusers"
                  else ""))
    elif (task in _OTHER_TASKS and model.get("config_available")
            and not model.get("architectures")):
        why = (f"HuggingFace lists it under {task}, and its config.json names no "
               f"architecture, as {_ENGINE_NAMES[engine]} needs")
    elif (model.get("model_type") or "") in OLD_ENCODERS | ENCODER_DECODERS:
        why = (f"{_ENGINE_NAMES[engine]} has no code for its kind, "
               f"'{model['model_type']}'" + (
                   ". BAAI/bge-m3 is an embedding model that it does have code for"
                   if model.get("gives") == "embeddings" else ""))
    elif _is_no_text_model(model, engine):
        why = (f"{_ENGINE_NAMES[engine]} serves models that write text or give "
               f"embeddings, and this one is a {model['architectures'][0]}"
               + (f", listed under {task}" if task else ""))
    else:
        return None
    job = _OTHER_TASKS.get(task)
    return f"{name} cannot be served here: {why}" + (f". {job}" if job else "")


def _misread(model: dict, engine: str) -> list[str]:
    """What this engine gets wrong about a model that it has code for."""
    if cannot_load(model, engine):
        return []
    return [f"{_ENGINE_NAMES[engine]} {NOT_READ_YET[key][engine]} reads the pictures of this "
            f"model wrongly: it takes their height for their width. For pictures take a GGUF "
            f"version of it, which llama.cpp runs"
            for key in model.get("vision_keys") or []
            if engine in NOT_READ_YET.get(key, {})]


def select_engine(model: dict, request: PlanRequest
                  ) -> tuple[str, list[str]]:
    """(engine, warnings). GGUF always goes to llama.cpp; otherwise the
    stated preference wins (with a warning when it is a poor match),
    and "auto" picks SGLang for prefix-heavy swarms on a supported
    architecture and for what vLLM cannot serve, vLLM for everything else."""
    warnings: list[str] = []
    model_id = request.model_id
    from .hf_lookup import gguf_of_tag, split_model_ref
    pref = request.engine_preference
    files, quant = model.get("gguf_files") or [], split_model_ref(model_id)[1]
    # A repo that holds the model in both forms: the reference or the preference
    # says that the GGUF file is meant.
    named = bool(files) and (gguf_of_tag(files, quant) is not None if quant
                             else pref == "llamacpp")
    is_gguf = bool(model.get("is_gguf")) or named or model_id.lower().endswith(
        ".gguf")
    if is_gguf:
        if pref in ("vllm", "sglang"):
            warnings.append(f"{pref} does not serve GGUF repos here; "
                            f"llama.cpp it is")
        return "llamacpp", warnings
    if pref == "llamacpp":
        warnings.append("llama.cpp serves GGUF files and this model has "
                        "none; planned on vLLM instead")
        return "vllm", warnings
    mt = (model.get("model_type") or "").lower()
    if model.get("gives") in ("embeddings", "scores"):
        if pref == "sglang":
            warnings.append("Manifold starts SGLang for text only; planned on vLLM instead")
        return "vllm", warnings
    if pref in ("vllm", "sglang"):
        if engine_has(pref, mt) is False:
            warnings.append(f"{_ENGINE_NAMES[pref]} has no code for model type "
                            f"'{mt}' in its newest release that Manifold "
                            f"knows; it may refuse to load")
        elif pref == "sglang" and mt and engine_has(pref, mt) is None:
            warnings.append(f"SGLang support for model type '{mt}' is not "
                            f"in Manifold's known list; it may refuse to "
                            f"load")
        return pref, warnings
    if engine_has("vllm", mt) is False:
        if engine_has("sglang", mt):
            warnings.append(f"vLLM has no code for model type '{mt}' yet: "
                            f"planned on SGLang, which has")
            return "sglang", warnings
        warnings.append(f"neither vLLM nor SGLang has code for model type "
                        f"'{mt}' in a release that Manifold knows. Its maker "
                        f"may name an image that has: see its model card")
        return "vllm", warnings
    prefix = request.prefix_caching
    if request.workload == "swarm" or prefix == "aggressive":
        if engine_has("sglang", mt):
            return "sglang", warnings
        warnings.append(
            f"SGLang's RadixAttention suits this workload, but model type "
            f"'{mt or 'unknown'}' is not in its known list: planned on "
            f"vLLM with prefix caching")
    return "vllm", warnings


def gguf_fit(model: dict, ref: str, machine: list[HardwareOption]
             ) -> tuple[dict | None, str | None]:
    """For the fit check of the Jobs page: the size of the file that llama-server
    loads for this name, and whether it fits this machine as llamacpp-serve starts it.
    A share of the memory says too little: a file of 84% has room for a conversation
    when the model keeps little for each token (Qwen4), and none when it keeps much."""
    if not model.get("is_gguf"):
        return None, None
    plan = compile_serving_plan(
        model, PlanRequest(model_id=ref, workload="chat", target_context=32768,
                           max_num_seqs=1, engine_preference="llamacpp"),
        machine, require_fit=False)
    if not plan["candidates"] or plan.get("weights_gb") is None:
        return None, None
    return ({"params_b": None, "weights_gb": plan["weights_gb"], "gated": bool(model.get("gated"))},
            plan["candidates"][0]["verdict"])


def _gguf_choice(model: dict, request: PlanRequest
                 ) -> tuple[dict | None, list[str]]:
    """(the file that llama-server will load, warnings). Its `tag` is what the
    server is asked for; None leaves the choice to the server."""
    from .hf_lookup import gguf_of_tag, split_model_ref
    files = model.get("gguf_files") or []
    warnings: list[str] = []
    if not files:
        if model.get("is_gguf") and model.get("reachable"):     # else nobody has looked
            warnings.append("this repo has no GGUF file that llama.cpp takes for a "
                            "model, only files that belong beside one: the server "
                            "will not start")
        return None, warnings
    _repo, ref_quant = split_model_ref(request.model_id)
    wanted = ref_quant or (request.quant_preference
                           if request.quant_preference.lower()
                           not in _ONLINE_QUANTS else None)
    if wanted:
        hit = gguf_of_tag(files, wanted)
        if hit:
            return {**hit, "tag": wanted}, warnings
    # A file with less than a tenth of the largest one is no whole model, whatever
    # its name: a LoRA, a draft in a form that llama.cpp does not know as one.
    largest = max((f["size_gb"] or 0 for f in files), default=0)
    whole = [f for f in files if f["tag"]
             and (f["size_gb"] is None or f["size_gb"] >= largest / 10)]
    by_quant = {f["quant"].upper().removeprefix("UD-"): f for f in reversed(whole)}
    known = [quant for quant in GGUF_PREFERENCE if quant in by_quant]
    as_many_bits = [q for q in known if wanted and _bits(q) == _bits(wanted)]
    if known:
        found = by_quant[(as_many_bits or known)[0]]
    elif whole:     # the first by name is the crudest one, as a rule: Q2_K, Q3_K_M
        found = min(whole, key=lambda f: (abs(_bits(f["quant"]) - 4), -(f["size_gb"] or 0)))
    else:
        found = {**gguf_of_tag(files, None), "tag": None}
    if wanted:
        has = ", ".join(sorted({f["quant"] for f in files}))
        warnings.append(f"quant {wanted} is not in this repo (has {has}): "
                        f"planned with {found['quant']} instead")
    return found, warnings


def _bits(quant: str) -> int:
    """About how many bits this quant keeps of each number: 4 for "UD-Q4_K_M"."""
    number = re.search(r"\d+", quant)
    return int(number[0]) if number else 16


def _weights(model: dict, request: PlanRequest, engine: str
             ) -> tuple[float | None, str, dict | None, list[str], bool]:
    """(weights_gb, basis, gguf file entry, warnings, from_name) before
    any online quantization. from_name is True when the size is a guess
    from the model NAME and nothing else."""
    if engine == "llamacpp":
        choice, warnings = _gguf_choice(model, request)
        if choice is not None:
            from .hf_lookup import gguf_load_gb
            size_gb, vision = gguf_load_gb(choice), choice.get("projector")
            if size_gb is None:
                return None, "the GGUF file sizes are not listed", \
                    choice, warnings, False
            return size_gb, (
                f"exact: size of the GGUF files of {choice['quant']}"
                + (f" and of the vision part ({vision['size_gb']:g} GB), which "
                   f"llama-server loads with it" if vision else "")), \
                choice, warnings, False
        if model.get("is_gguf") and model.get("reachable"):
            return None, "unknown: the repo has no GGUF model", None, warnings, False
        return None, "unknown: this file could not be read", None, warnings, False
    if model.get("weights_gb") is not None:
        return float(model["weights_gb"]), (
            model.get("weights_basis") or "exact"), None, [], False
    params_b = model.get("params_b")
    if params_b:
        return round(params_b * 2.0, 2), (
            "estimated: parameter count x 2 bytes (16-bit; the dtype "
            "breakdown was not available)"), None, [], False
    params_b = parse_model_params_b(request.model_id)
    if params_b:
        bytes_pp, label = parse_quant_bytes(request.model_id)
        # A name is the weakest evidence there is, and this number now
        # picks a machine, so the plan says so where it will be read.
        return round(params_b * bytes_pp, 1), (
            f"estimated from the model name ({params_b:g}B, {label}), not "
            f"from the repo"), None, [
            f"the weight size is a guess from the model NAME "
            f"({params_b:g}B parameters, {label}): nothing was read from "
            f"the repo or the disk, so check the real size before a "
            f"machine is launched on this plan"], True
    return None, "unknown: no metadata and no size in the name", None, [], \
        False


def _is_moe(model: dict) -> bool:
    return bool(model.get("num_local_experts"))


def _online_fp8_applies(model: dict, request: PlanRequest, engine: str,
                        arch: str | None) -> bool:
    return (request.quant_preference == "fp8" and engine != "llamacpp"
            and not model.get("quantization_config")
            and arch in FP8_KV_ARCHES)


def _quant_key(quantization_config: dict) -> str | None:
    """The QUANT_MIN_CAPABILITY key for a model's quantization_config (as
    normalize_quantization returns it), or None when config.json did not
    name a method."""
    quant_method = quantization_config.get("quant_method")
    if quant_method in _QUANT_PACKAGINGS:
        return f"{quant_method}/{quantization_config.get('method')}"
    return quant_method


def _quant_block(model: dict, engine: str, arch: str | None
                 ) -> tuple[str, str]:
    """(blocked, note) for a checkpoint that is already quantized.

    blocked: the engine refuses to load it on this GPU generation - a
    fact about the engine, so it holds even when the memory fits. note:
    the rule could NOT be checked, because the generation is unrecognised
    or because no minimum is recorded for this method on this engine. That
    is said out loud: never assumed fine, and never assumed refused.

    llama.cpp is not checked at all: it serves GGUF files and does not
    read config.json's quantization_config."""
    quantization_config = model.get("quantization_config")
    if not quantization_config or engine == "llamacpp":
        return "", ""
    key = _quant_key(quantization_config)
    if key in QUANT_NOT_READ[engine]:       # on no GPU: cannot_load says so
        return "", ""
    label = key or "an unnamed method"
    needs = QUANT_MIN_CAPABILITY.get(engine, {}).get(key)
    if needs is None:
        return "", (f"this checkpoint is already quantized ({label}), and "
                    f"Manifold has no record of which GPUs {engine} needs "
                    f"for that: whether this GPU can load it was not "
                    f"checked")
    has = GPU_ARCH_CAPABILITY.get(arch)
    if has is None:
        return "", (f"{label}-quantized checkpoint: {engine} needs "
                    f"CUDA compute capability {needs / 10:.1f} or newer "
                    f"for it, and this GPU's generation is unrecognised, "
                    f"so that was not checked")
    if has < needs:
        return (f"{engine} cannot load this {label}-quantized "
                f"checkpoint on a {arch} GPU (CUDA compute capability "
                f"{has / 10:.1f}): its {label} kernels need "
                f"{needs / 10:.1f} or newer"), ""
    return "", ""


def _engine_block(engine: str, arch: str | None) -> str:
    """Why the engine does not start on this GPU generation with any model, or
    "" when it does or the generation is unrecognised."""
    needs = ENGINE_MIN_CAPABILITY.get(engine, 0)
    has = GPU_ARCH_CAPABILITY.get(arch, needs)
    if has >= needs:
        return ""
    return (f"{engine} does not run on a {arch} GPU (CUDA compute capability "
            f"{has / 10:.1f}): its image has code for {needs / 10:.1f} and newer")


def starts_with_driver(image: str, driver: int, cuda: float, *gpu: str | None) -> bool:
    """Whether Docker starts the image with this GPU driver, which is one for `cuda`.
    True as well when nobody has looked. `gpu`: the names of the card."""
    needs, older = IMAGE_DRIVER.get(image, (0, ()))
    return cuda >= needs or (
        driver in older and not any(_GEFORCE.search(name) for name in gpu if name))


def driver_refuses(image: str, cuda: float | None, *gpu: str | None) -> str:
    """Why the image would not start with the GPU driver of a machine that is not
    there yet, whose system image is one for `cuda`. "" when it does or nobody knows."""
    driver = CUDA_DRIVER.get(cuda)
    if driver is None or starts_with_driver(image, driver, cuda, *gpu):
        return ""
    return (f"its system image is one for CUDA {cuda}, so its GPU driver should be "
            f"{driver}, and the image {image} does not start with that one"
            + (" on a GeForce card" if starts_with_driver(image, driver, cuda) else ""))


def _busy_without_telemetry(mem: dict) -> dict:
    """The budget for a box that is running other work nobody has
    measured. `mem` was computed as if the GPU were empty, which is only
    an UPPER bound here, so:
      - every figure that depends on how much memory is free is withheld
        (usable capacity, max safe context, sequences that fit);
      - "it does not fit an empty GPU" stays a definite "no": it cannot
        fit a busy one either;
      - anything better than that is "unknown", with the reason."""
    why = ("other work is running here and no recent GPU telemetry shows "
           "how much memory it holds")
    out = {**mem, "capacity_gb": None, "max_safe_context": None,
           "sequences_at_target": None}
    if mem["verdict"] == "no":
        out["basis"] = (f"{why}, and it would not fit this GPU even empty "
                        f"({mem['basis']})")
        return out
    out["verdict"] = "unknown"
    out["basis"] = why if mem["verdict"] != "unknown" else (
        f"{why}; also, {mem['basis']}")
    return out


def _disk(download_gb: float | None, option: HardwareOption) -> tuple[str, str]:
    """(why the model cannot be there, a note) for the machine's own disk,
    which holds the system and the server's image too."""
    if download_gb is None or option.disk_gb is None:
        return "", ""
    disk = f"its own disk of {option.disk_gb:.0f} GB"
    left = option.disk_gb - download_gb
    if left >= ROOM_BESIDE_THE_MODEL_GB:
        return "", ""
    if left > 0:
        return "", (f"the model leaves {left:.0f} GB of {disk} for the system "
                    f"and the server's image"
                    + ("" if option.only_its_disk else
                       ", unless a filesystem is attached"))
    too_large = f"the model is {download_gb:.0f} GB to download, more than {disk}"
    if option.only_its_disk:
        return too_large, ""
    return "", f"{too_large}: launch it with a filesystem that has room for it"


def _tables_in_ram(model: dict, engine: str) -> float:
    """GB of the weights that `engine` leaves in the machine's ordinary memory:
    the n-gram tables of some models (Phase 382). Read in vLLM 0.36.0
    (EngramConfig.cpu_offload) and SGLang 1.0.1 (--ple-offload-embedding)."""
    tables = model.get("ngram_tables_gb") or 0.0
    if engine == "sglang" and (model.get("model_type") != "qwen4_exp"
                               or model.get("quantization_config")):
        return 0.0          # SGLang does it for 16-bit Qwen4-Exp only
    return tables if engine in ("vllm", "sglang") else 0.0


def longest_text(model: dict) -> int | None:
    """How many tokens a server can be told to read at most; None when nobody says."""
    return model.get("reads_at_most") or model.get("max_position_embeddings")


def has_to_start_with(model: dict, engine: str, values: dict) -> dict:
    """What a server of this model needs instead of these `values`, or {} (Phase 403).
    With more context than the model reads, vLLM and SGLang end at their start, and
    the templates ask for 32,768."""
    asked, longest = values.get("max_context"), longest_text(model)
    if type(asked) is not int or asked < 1:
        return {}
    fits = longest is None or asked <= longest
    if engine == "vllm" and model.get("gives") in ("embeddings", "scores"):
        # As a plan starts one (Phase 397).
        return {**({} if fits and longest else {"max_context": -1}),
                **({"enable_prefix_caching": False}
                   if values.get("enable_prefix_caching") else {})}
    return {} if fits else {"max_context": longest}


def too_much_context(model: dict, values: dict, card_gb: float) -> bool:
    """Whether one conversation of `max_context` tokens has no room beside this model
    on GPUs with `card_gb` each, by the plan's arithmetic (Phase 404). vLLM ends at
    its start then. False when nobody can tell. Without --gpu-memory-utilization it
    takes all memory that is left once the model runs (since 0.34)."""
    share = dict(engine_options.pairs(str(values.get("extra_args") or ""))).get(
        "--gpu-memory-utilization")
    card_gb *= float(share or 1.0) / ENGINE_MEMORY["vllm"].utilization
    weights = model.get("weights_gb")
    return values["max_context"] > 0 and compute_memory_budget(
        weights_gb=weights and weights - _tables_in_ram(model, "vllm"), model=model,
        target_context=values["max_context"],
        tensor_parallel=values.get("tensor_parallel") or 1, gpu_vram_gb=card_gb,
        kv_dtype=str(values.get("kv_cache_dtype") or "auto"))["verdict"] == "no"


def least_on_gpu_gb(model: dict, engine: str) -> float | None:
    """What the weights take on the GPUs at least, in GB; None when nobody can tell
    (Phase 402). Lower than what a plan counts with, because a job is refused by
    it: 32-bit weights are loaded as 16-bit ones, and some 5 percent of a repo can
    be layers for guessing ahead, which are only loaded on request."""
    weights, params = model.get("weights_gb"), model.get("params_b")
    names = " ".join(model.get("architectures") or [])
    if not weights or not params or model.get("is_gguf") or "Omni" in names:
        return None             # of an Omni model only the part that listens is loaded
    return 0.95 * (min(weights, 2.0 * params) - _tables_in_ram(model, engine))


def _ram(tables_gb: float, option: HardwareOption) -> tuple[str, str]:
    """(why the tables cannot be there, a note) for the ordinary memory."""
    if not tables_gb:
        return "", ""
    note = (f"{tables_gb:.0f} GB of the model, its n-gram tables, stay in the "
            f"machine's ordinary memory and not on the GPU")
    if option.ram_gb and option.ram_gb < tables_gb + RAM_BESIDE_THE_TABLES_GB:
        return f"{note}, and it has {option.ram_gb:.0f} GB", ""
    return "", note


def _fit_option(model: dict, request: PlanRequest, engine: str,
                recipe: AgentRecipe, option: HardwareOption,
                weights_gb: float | None, target: int,
                concurrency: int, download_gb: float | None = None) -> dict:
    notes: list[str] = []
    tables_gb = _tables_in_ram(model, engine)
    ram_block, ram_note = _ram(tables_gb, option)
    if ram_note:
        notes.append(ram_note)
    disk_block, disk_note = _disk(download_gb, option)
    if disk_note:
        notes.append(disk_note)
    gpus = option.gpus or None
    arch = option.gpu_arch
    nodes = max(1, int(option.nodes or 1))
    pp = 1
    quant_block, quant_note = _quant_block(model, engine, arch)
    if quant_note:
        notes.append(quant_note)
    quant_block = (quant_block or _engine_block(engine, arch) or driver_refuses(
        ENGINE_IMAGE[engine], option.driver_cuda, option.description,
        option.instance_type))
    if engine == "llamacpp":
        tp, tp_basis = (gpus or 1), (
            "llama.cpp splits layers across every GPU on the box")
    elif nodes > 1:
        tp, pp, tp_basis = cluster_parallelism(
            gpus or 1, nodes, model.get("num_attention_heads"),
            model.get("num_key_value_heads"))
        layers = model.get("num_hidden_layers")
        if layers and pp > layers:
            quant_block = "; ".join(b for b in (quant_block, (
                f"{pp} pipeline stages but the model has only {layers} "
                f"layers")) if b)
    else:
        tp, tp_basis = choose_tensor_parallel(
            gpus or 1, model.get("num_attention_heads"),
            model.get("num_key_value_heads"))
    dp = 1
    if engine in ("vllm", "sglang") and nodes == 1 and gpus \
            and gpus // tp > 1:
        dp = gpus // tp
        notes.append(f"{gpus} GPUs, tensor_parallel={tp}: the other "
                     f"{gpus - tp} serve as {dp - 1} more data-parallel "
                     f"replica{'s' if dp > 2 else ''}")
    w = None if weights_gb is None else round(weights_gb - tables_gb, 2)
    online_fp8 = _online_fp8_applies(model, request, engine, arch) \
        and nodes == 1
    if nodes > 1 and request.quant_preference == "fp8":
        notes.append("fp8 weight quantization at load is not planned "
                     "across nodes; the weights are sized as stored")
    if online_fp8 and w is not None:
        w = round(w * 0.55, 2)
        notes.append("fp8 weight quantization at load: ~0.55x the 16-bit "
                     "size (embeddings and norms stay 16-bit)")
    elif online_fp8:
        notes.append("fp8 weight quantization at load is requested; the "
                     "weight size is unknown, so its saving is not costed")
    elif request.quant_preference == "fp8" and engine != "llamacpp" \
            and nodes == 1:
        notes.append(f"fp8 weight quantization not applied on "
                     f"{arch or 'an unrecognised GPU'}"
                     if arch not in FP8_KV_ARCHES else
                     "the model is already quantized; fp8 not re-applied")
    if engine == "llamacpp":
        kv_dtype = "f16"
    elif (arch in FP8_KV_ARCHES and request.quant_preference == "fp8"):
        kv_dtype = "fp8"
    else:
        # Prefer lossless native KV precision when VRAM has headroom; the
        # step-down below automatically switches to fp8 on Hopper/Ada/Blackwell
        # when native KV is tight or would not fit (uncalibrated fp8 KV cache
        # degraded long-context generation quality on live H100 testing).
        kv_dtype = "auto"
        # "auto" is what the files ask for, and vLLM ends at the start when that is
        # FP8 and the GPU has none: "requires SM89+" (Phase 586).
        if (engine == "vllm" and (model.get("quantization_config") or {}).get("fp8_kv")
                and arch and arch not in FP8_KV_ARCHES):
            kv_dtype = "bfloat16"
            notes.append(f"the model's files ask for an FP8 KV cache, which {arch} "
                         "cannot do: it gets one in 16 bits")
    free = option.free_vram_gb if option.busy else None
    # Busy, and nothing measured how busy: the arithmetic below runs as if
    # the GPU were empty, and _busy_without_telemetry then keeps only
    # what that upper bound can honestly say.
    unmeasured = option.busy and option.free_vram_gb is None

    def budget(ctx: int, dtype: str) -> dict:
        return compute_memory_budget(
            weights_gb=w, model=model, target_context=ctx,
            max_num_seqs=concurrency, tensor_parallel=tp,
            gpu_vram_gb=option.vram_per_gpu_gb,
            gpu_count=(gpus or 1) * nodes,
            gpu_arch=arch, kv_dtype=dtype, engine=engine,
            free_vram_gb=free, pipeline_parallel=pp)

    mem = budget(target, kv_dtype)
    smaller = {"auto": "fp8", "f16": "q8_0"}.get(kv_dtype)
    vectors = model.get("gives") in ("embeddings", "scores")
    if (mem["verdict"] in ("no", "tight") and smaller and not vectors
            and (engine == "llamacpp" or arch in FP8_KV_ARCHES)):
        alt = budget(target, smaller)
        if _VERDICT_RANK[alt["verdict"]] < _VERDICT_RANK[mem["verdict"]]:
            mem, kv_dtype = alt, smaller
            notes.append(f"KV cache in {smaller} to make room")
    context, lowered_from = target, None
    floor = (512 if vectors else
             MIN_AGENT_CONTEXT if request.workload != "chat" else 4096)
    if (mem["verdict"] == "no" and mem["max_safe_context"]
            and mem["max_safe_context"] >= floor):
        lowered_from, context = target, mem["max_safe_context"]
        mem = budget(context, kv_dtype)
        notes.append(
            f"context lowered from {target:,} to {context:,} tokens to fit"
            if not unmeasured else
            f"context lowered from {target:,} to {context:,} tokens, the most "
            f"an EMPTY GPU of this kind holds; the other work here may "
            f"leave less")
    # llama.cpp allocates the KV cache of EVERY slot when it starts
    # (ctx_size is context x slots, all of it up front), so a "tight" plan
    # cannot ask for every slot and hope: it asks for the slots that fit.
    # vLLM and SGLang admit sequences as memory allows and need no count.
    slots = concurrency if engine == "llamacpp" else None
    if engine == "llamacpp" and mem["verdict"] == "tight":
        slots = mem["sequences_at_target"]
        notes.append(
            f"llama.cpp allocates every slot's KV cache at startup: "
            f"{slots} of the {concurrency} slots asked for fit at "
            f"{context} tokens each"
            + (" on an EMPTY GPU of this kind; the other work here may "
               "leave less" if unmeasured else ""))
    # vLLM on a busy box: the fraction of each GPU it may claim, lowered
    # to what is free. None = its own default, no flag needed.
    gpu_memory_utilization = None
    if (engine == "vllm" and free is not None
            and mem["utilization"] < ENGINE_MEMORY["vllm"].utilization):
        gpu_memory_utilization = mem["utilization"]
    if unmeasured:
        mem = _busy_without_telemetry(mem)
    if option.busy and option.busy_note:
        notes.append(option.busy_note)
    ep = bool(engine == "vllm" and recipe.prefer_expert_parallel
              and _is_moe(model) and tp * dp > 1)
    price = option.price_usd_per_hour
    if nodes > 1 and price is not None:
        notes.append(f"{nodes} nodes at ${price:.2f}/hr each: "
                     f"${price * nodes:.2f}/hr for the cluster")
        price = round(price * nodes, 4)
    return {
        "kind": option.kind,
        "provider": option.provider,
        "instance_type": option.instance_type,
        "instance_id": option.instance_id,
        "description": option.description,
        "gpus": gpus,
        "vram_per_gpu_gb": option.vram_per_gpu_gb,
        "gpu_arch": arch,
        # A cluster's whole hourly price (every node), so the plan's
        # hourly_cost_usd is what the cluster costs.
        "price_usd_per_hour": price,
        "capacity": option.capacity,
        "regions_with_capacity": list(option.regions_with_capacity),
        "regions_offered": list(option.regions_offered),
        "blocked": "; ".join(
            b for b in (option.blocked, quant_block, disk_block, ram_block)
            if b),
        "disk_gb": option.disk_gb,
        "port": option.port,
        "tensor_parallel": tp,
        "tensor_parallel_basis": tp_basis,
        "data_parallel": dp,
        # Phase 118: present only for a cluster (nodes > 1).
        **({"nodes": nodes, "pipeline_parallel": pp,
            "price_per_node_usd_per_hour": option.price_usd_per_hour}
           if nodes > 1 else {}),
        "enable_expert_parallel": ep,
        "kv_cache_dtype": kv_dtype,
        "online_fp8": online_fp8,
        "parallel_slots": slots,
        "gpu_memory_utilization": gpu_memory_utilization,
        "context": context,
        "context_lowered_from": lowered_from,
        "verdict": mem["verdict"],
        "memory": mem,
        "notes": notes,
        # Present only when the caller labelled the option (Phase 117).
        **({"storage": option.storage} if option.storage else {}),
    }


def fit_rank(c: dict) -> tuple:
    """How well a fitted candidate holds the model, lower is better: the
    verdict, then whether the context had to be cut to get it. Public so
    another ranking (GET /launch-options?provider=all) orders machines by
    fit with this rule instead of a copy of it."""
    return (_VERDICT_RANK.get(c["verdict"], 3),
            # A machine that meets the target context beats one that fits
            # only by cutting it: an agent at 9K is not the agent asked for.
            1 if c["context_lowered_from"] else 0)


def _rank_key(c: dict, prefer_persistent: bool = False) -> tuple:
    usable = c["verdict"] in ("fits", "tight") and not c["blocked"]
    price = c["price_usd_per_hour"]
    # Only when the request asked for persistent storage: a machine that
    # can attach it beats a scratch-only one, after fit and before price.
    # A machine whose storage nobody labelled sorts in the middle.
    storage = 0
    if prefer_persistent and c["kind"] == "launch":
        storage = _STORAGE_RANK.get(c.get("storage"), 1)
    # A machine that is too small helps nobody, one above a limit does once the
    # limit is raised: it used to stand last, below a list of small ones (Phase 590).
    return (0 if (c["kind"] == "existing" and usable) else 1,
            1 if c["verdict"] == "no" else 0,
            1 if c["blocked"] else 0,
            *fit_rank(c),
            _CAPACITY_RANK.get(c["capacity"], 1),
            storage,
            math.inf if price is None else price,
            c["gpus"] or 0, c["instance_type"])


def _parameters(engine: str, model: dict, request: PlanRequest,
                fit: dict, tool: str, reasoning: str,
                gguf: dict | None, prefix_on: bool, concurrency: int
                ) -> dict:
    sha = model.get("hf_commit_sha")
    serve_ref = request.model_id
    revision = sha or ""
    if engine == "llamacpp":
        from .hf_lookup import split_model_ref
        repo, _ = split_model_ref(request.model_id)
        if repo.startswith("/"):
            serve_ref = repo
        elif gguf is not None:
            serve_ref = f"{repo}:{gguf['tag']}" if gguf["tag"] else repo
        # ctx_size is the TOTAL across the slots, all allocated at startup:
        # the slot count is the one the memory budget found room for.
        slots = fit["parallel_slots"] or concurrency
        return {
            "model": serve_ref,
            "ctx_size": fit["context"] * slots,
            "parallel": slots,
            "port": fit["port"],
            "cache_type": "q8_0" if fit["kv_cache_dtype"] == "q8_0"
            else "f16",
            "n_gpu_layers": 999,
            "flash_attn": "auto",
            "alias": "",
            "embeddings": model.get("gives") == "embeddings",
        }
    if (fit.get("nodes") or 1) > 1:
        # Phase 118: vllm-cluster / sglang-cluster. The per-node facts
        # (rank, node count, mesh addresses) are not the plan's: the
        # cluster group fills them in for each node. No LoRA, no data
        # parallel, no extra_args: none of those is planned across nodes.
        cluster = {
            "model_id": serve_ref,
            "max_context": fit["context"],
            "port": fit["port"],
            "tensor_parallel": fit["tensor_parallel"],
            "pipeline_parallel": fit["pipeline_parallel"],
            "tool_call_parser": tool,
            "reasoning_parser": reasoning,
            "served_model_name": "",
            "revision": revision,
            "allow_remote_code": bool(request.allow_remote_code),
            "enable_prefix_caching": prefix_on,
        }
        if engine == "vllm":
            return {**cluster, "tool_call_parser": tool or "hermes",
                    "kv_cache_dtype": fit["kv_cache_dtype"],
                    "enable_expert_parallel": fit["enable_expert_parallel"]}
        return {**cluster,
                "kv_cache_dtype": ("fp8_e4m3"
                                   if fit["kv_cache_dtype"] == "fp8"
                                   else "auto")}
    common = {
        "model_id": serve_ref,
        "max_context": fit["context"],
        "port": fit["port"],
        "tensor_parallel": fit["tensor_parallel"],
        "tool_call_parser": tool,
        "reasoning_parser": reasoning,
        "served_model_name": "",
        "revision": revision,
        "enable_lora": bool(request.enable_lora),
        "allow_remote_code": bool(request.allow_remote_code),
    }
    if engine == "vllm":
        extra = ["--quantization fp8"] if fit["online_fp8"] else []
        if fit.get("gpu_arch") in ("turing", "volta") and not fit["online_fp8"]:
            # Compute capability < 8.0 (RTX 6000, T4, V100) has no hardware
            # bfloat16; modern HF configs default to torch_dtype=bfloat16 and
            # vLLM refuses to boot unless --dtype half is passed.
            extra.append("--dtype half")
        if model.get("gives") in ("embeddings", "scores"):
            # -1: as long as the model takes, which vLLM reads in more files than
            # we do. One token more than that, and it does not start.
            common["max_context"] = -1
        if fit["gpu_memory_utilization"] is not None:
            # A busy box: without the flag vLLM takes everything that is
            # free (since 0.34), and the other work cannot grow. On the
            # template's extra_args allowlist.
            extra.append(f"--gpu-memory-utilization "
                         f"{fit['gpu_memory_utilization']:.2f}")
        return {
            **common,
            "tool_call_parser": tool or "hermes",
            "enable_prefix_caching": prefix_on,
            "kv_cache_dtype": fit["kv_cache_dtype"],
            "data_parallel": fit["data_parallel"],
            "enable_expert_parallel": fit["enable_expert_parallel"],
            "extra_args": " ".join(extra),
        }
    extra = ["--quantization fp8"] if fit["online_fp8"] else []
    if fit.get("gpu_arch") in ("turing", "volta") and not fit["online_fp8"]:
        extra.append("--dtype half")
    if fit["data_parallel"] > 1:
        extra.append(f"--dp-size {fit['data_parallel']}")
    if not prefix_on:
        extra.append("--disable-radix-cache")
    return {
        **common,
        "kv_cache_dtype": ("fp8_e4m3" if fit["kv_cache_dtype"] == "fp8"
                           else "auto"),
        "extra_args": " ".join(extra),
    }


def compile_serving_plan(model: dict, request: PlanRequest,
                         options: list[HardwareOption], *,
                         require_fit: bool = True,
                         max_candidates: int | None = MAX_CANDIDATES
                         ) -> dict:
    """The serving plan for `request.model_id` over these machines.

    Returns the plan dict (engine, template, parameters ready for POST
    /tasks, the chosen machine, its memory budget, warnings, confidence)
    with `candidates`: every option fitted and ranked - existing boxes
    that fit first, then launchable types by verdict, capacity and price.

    require_fit=False is for a machine the caller CHOSE (a named instance
    or type): an "unknown" verdict may then be used, with a warning. A
    "no" is never chosen. Raises ValueError only for a malformed request.

    max_candidates=None returns every candidate instead of the first
    MAX_CANDIDATES: for a caller that needs the verdict on every machine
    (the cross-cloud launch options), not a short list to show."""
    if request.workload not in WORKLOADS:
        raise ValueError(f"workload must be one of "
                         f"{', '.join(sorted(WORKLOADS))}")
    profile = WORKLOADS[request.workload]
    warnings: list[str] = []
    concurrency = max(1, int(request.max_num_seqs or profile.concurrency))

    if model.get("error"):
        warnings.append(f"model metadata unavailable: {model['error']}")
    engine, engine_warnings = select_engine(model, request)
    warnings += engine_warnings + _misread(model, engine)
    # A model that gives embeddings or scores has no conversation to keep (Phase 397).
    vectors = model.get("gives") in ("embeddings", "scores")
    if vectors and engine == "vllm" and not request.max_num_seqs:
        concurrency = 1                     # one text of full length; shorter ones share
    template = ENGINE_TEMPLATES[engine]
    # Phase 118: a cluster (one option of `nodes` > 1 machines) is served
    # by the cluster templates, tensor parallel inside a node and pipeline
    # parallel across nodes.
    cluster_nodes = max((max(1, int(o.nodes or 1)) for o in options),
                        default=1)
    cluster_refusal = ""
    if cluster_nodes > 1:
        if engine == "llamacpp":
            cluster_refusal = (
                "llama.cpp serves one machine, so a GGUF model is not "
                "served across a cluster's nodes; serve a safetensors repo "
                "of it with vLLM or SGLang")
        else:
            template = CLUSTER_TEMPLATES[engine]
        if request.enable_lora:
            warnings.append("multi-LoRA serving is not planned across "
                            "nodes; ignored")
    recipe, parser_confidence = match_recipe(request.model_id,
                                             model.get("model_type"))
    if engine == "llamacpp":
        parser_confidence = "template"
    if vectors:
        recipe, parser_confidence = _NO_CHAT, "not needed"
        warnings.append(
            "this is an embedding model: it answers at /v1/embeddings and cannot chat"
            if model["gives"] == "embeddings" else
            "this model gives scores and no text: its server answers at /score or "
            "/classify on the machine itself, and Manifold's gateway passes on neither")
    never_thinks = model.get("template_never_thinks")
    tool, reasoning = resolve_parsers(recipe, engine, request.model_id,
                                      model.get("model_type"), never_thinks)
    from_template, decides = ((None, False) if vectors else
                              parser_of_template(model, recipe, engine))
    if from_template:
        tool, parser_confidence = from_template, "template"
    if decides and not from_template:
        parser_confidence = "none"
        if request.workload != "chat":
            warnings.append(
                f"{_ENGINE_NAMES[engine]} has no parser for the form in which this model "
                f"writes its tool calls, so they arrive as plain text: Claude Code, Codex "
                f"and other agents cannot work with it"
                + (". An agent session in Manifold can, because it reads them from the "
                   "text" if model["template_call_form"] == "nemotron" else ""))
    elif from_template and recipe is FALLBACK_RECIPE:
        warnings.append(
            "Manifold does not know this model's family: how it writes tool calls was "
            "read from its chat template, and is tried once the server runs")
    elif parser_confidence == "fallback":
        warnings.append(FALLBACK_RECIPE.note)
    elif recipe.note and recipe is not FALLBACK_RECIPE and not (  # llama.cpp: the template
            never_thinks and "thinks before it answers" in recipe.note):
        warnings.append(recipe.note)
    shown = None if vectors else sees_tools(model, recipe, engine)
    if shown is False and request.workload != "chat":
        warnings.append(
            "this model never sees the tools of a request, because its chat template "
            "leaves them out: Claude Code, Codex and other agents cannot work with it. "
            "An agent session in Manifold can, with calls that the model writes as text")
    no_engine = cannot_load(model, engine)
    if no_engine:
        warnings.insert(0, no_engine)       # the rest does not matter then
    elif model.get("task") in _OTHER_TASKS:
        warnings.append(f"HuggingFace lists this repo under {model['task']}: the server "
                        f"may not load it, or not answer a chat")
    elif (engine == "llamacpp" and model.get("gguf_architecture")
            and model["gguf_architecture"] not in LLAMACPP_HAS):
        warnings.append(
            f"HuggingFace calls a file of this repo '{model['gguf_architecture']}', a "
            f"kind of model that llama.cpp has no code for in a release that Manifold "
            f"knows: the server may refuse to load it")
    if model.get("refused"):
        if not model.get("error"):          # said above, in the same words
            warnings.insert(0, model["refused"])
    elif model.get("gated") or (recipe.gated_hint
                                and not model.get("reachable")):
        warnings.append("gated repo: the server downloads it with the HF_TOKEN "
                        "saved under Settings, Keys for models, and the license must be accepted on "
                        "HuggingFace first")

    max_pos = longest_text(model)
    target = int(request.target_context or (
        WORKLOADS["chat"] if vectors else profile).target_context)
    if max_pos and target > max_pos:
        if not vectors:                     # hardly one of those takes 8,192
            warnings.append(f"target context {target} is more than the model "
                            f"reads ({max_pos}); capped")
        target = max_pos

    weights_gb, weights_basis, gguf, weights_warnings, weights_from_name = \
        _weights(model, request, engine)
    warnings += weights_warnings
    prefix = request.prefix_caching
    prefix_on = prefix != "off" and not vectors

    # Only a size that was read; a guess refuses no machine.
    download_gb = (weights_gb if str(weights_basis).startswith("exact")
                   and model.get("source") != "local" else None)
    fitted = [_fit_option(model, request, engine, recipe, opt, weights_gb,
                          target, concurrency, download_gb) for opt in options]
    ranked = sorted(
        fitted, key=lambda c: _rank_key(c, request.prefer_persistent))
    # Candidates a warning names are always shown, even past the cut.
    referenced: list[dict] = []
    usable = ("fits", "tight") if require_fit else ("fits", "tight",
                                                    "unknown")
    best = next((c for c in ranked if c["verdict"] in usable
                 and c["capacity"] != "none" and not c["blocked"]), None)

    repo_code = (needs_repo_code(model, recipe)
                 if engine in ("vllm", "sglang") else False)
    # Not on any machine, also one that the caller names (Phase 314).
    deployable = (best is not None and not cluster_refusal
                  and not model.get("refused") and not no_engine)
    if cluster_refusal:
        warnings.append(cluster_refusal)
    if repo_code and not request.allow_remote_code:
        deployable = False
        warnings.append("this model needs --trust-remote-code, because its "
                        "repo brings Python that the engine cannot do "
                        "without: re-plan with allow_remote_code=true (refused "
                        "unless policy.yaml permits it)")
    elif repo_code is None and not request.allow_remote_code:
        warnings.append("this model's repo brings its own Python, and Manifold "
                        "does not know whether the engine can do without it. "
                        "If the server stops and names trust_remote_code, it "
                        "needs allow_remote_code=true (refused unless "
                        "policy.yaml permits it)")
    if (best is not None and best["kind"] == "launch" and require_fit
            and weights_from_name):
        # A name can be misread (an active-parameter count taken for the
        # size has planned a 61 GB model as 6 GB), and here that guess
        # PICKED a machine that would be launched and paid for. The pick
        # stays in the plan as a suggestion; deploying it is refused. A
        # machine the caller names (require_fit=False) is their choice, as
        # it is for an "unknown" verdict, and a connected box costs
        # nothing new.
        deployable = False
        warnings.append(
            f"Manifold does not launch {best['instance_type']} on a size that is "
            f"guessed from the model name. Choose the machine yourself "
            f"(instance_type over the API), or run it on one that is connected")
    # A person may still name one. The form of the pages let nobody launch one for a
    # model of one's own, whose size only its filesystem can tell (Phase 624).
    choose_machine = (
        require_fit and not deployable
        and not (cluster_refusal or model.get("refused") or no_engine)
        and (repo_code is not True or request.allow_remote_code)
        and any(c["kind"] == "launch" and c["verdict"] != "no" and not c["blocked"]
                and c["capacity"] != "none" for c in fitted))
    if model.get("unread") and (choose_machine or not require_fit):
        warnings.append(model["unread"])
    if best is not None:
        # Said once more where it will be read: the chosen machine was not
        # checked against a quantized checkpoint's GPU requirement.
        quant_unchecked = _quant_block(model, engine, best["gpu_arch"])[1]
        if quant_unchecked:
            warnings.append(f"on {best['instance_type']}: {quant_unchecked}")
        if download_gb and (best["disk_gb"] or math.inf) < download_gb:
            # A deploy without a filesystem is refused there.
            warnings.append(f"on {best['instance_type']}: "
                            + _disk(download_gb, options[fitted.index(best)])[1])
    if best is None:
        if not options:
            warnings.append("no machines to plan against (no connected "
                            "instance and no readable catalog)")
        elif cluster_nodes > 1 and all(c["verdict"] == "no"
                                       for c in fitted):
            # Before the named-machine case below: a cluster is always
            # planned as the one machine it is (require_fit=False), and
            # "plan without instance_id" is advice a cluster caller cannot
            # take.
            warnings.append(
                f"this model does not fit across the cluster's "
                f"{cluster_nodes} nodes (its candidate entry says why): a "
                f"bigger cluster, a quantized variant or a shorter context "
                f"is needed")
        elif all(c["verdict"] == "no" for c in fitted) and not require_fit:
            # Only the machine(s) the caller named were looked at, so
            # nothing can be said about the rest of the catalog.
            warnings.append(
                "this model does not fit the machine that was asked for "
                "(its candidate entry says why); the rest of the catalog "
                "was not looked at - plan without instance_id / "
                "instance_type to rank it")
        elif all(c["verdict"] == "no" for c in fitted):
            warnings.append(
                "no single machine in the catalog fits this model; "
                "Manifold runs one machine per workspace, so a bigger "
                "GPU, a quantized variant or a GGUF quant is needed")
        else:
            fit = next((c for c in ranked
                        if c["verdict"] in ("fits", "tight")), None)
            if fit is not None:
                referenced.append(fit)
            if fit is not None and fit["blocked"]:
                warnings.append(
                    f"{fit['verdict']} on {fit['instance_type']} "
                    f"({fit['provider']}), but {fit['blocked']}")
            elif fit is not None:
                warnings.append(
                    f"{fit['verdict']} on {fit['instance_type']} "
                    f"({fit['provider']}), which reports no capacity "
                    f"right now; a capacity watch can wait for it")
            else:
                warnings.append("whether it fits could not be judged for any "
                                "machine (each candidate's basis says why)")
    elif best["verdict"] == "tight":
        warnings.append(f"tight fit on {best['instance_type']}: "
                        f"{best['memory']['basis']}")
    elif best["verdict"] == "unknown":
        warnings.append(f"the memory verdict on {best['instance_type']} is "
                        f"unknown ({best['memory']['basis']}); planned "
                        f"anyway because that machine was chosen")
    if (best is not None and engine == "llamacpp"
            and best["parallel_slots"] < concurrency):
        # Tight, or a busy box nobody measured (verdict "unknown"): then
        # the count is what the GPU holds EMPTY.
        warnings.append(
            f"llama.cpp allocates every slot's KV cache at startup, so "
            f"the server is planned with {best['parallel_slots']} "
            f"parallel slot{'' if best['parallel_slots'] == 1 else 's'} "
            f"instead of the {concurrency} this workload asks for"
            + ("" if best["verdict"] != "unknown" else
               ": the most its GPU holds when empty, and the other work "
               "there may leave less"))
    if best is not None and best["context_lowered_from"]:
        # An "unknown" verdict with a lowered context is a busy box
        # nobody measured: the figure is what the GPU holds EMPTY.
        warnings.append(
            f"it can read {best['context']:,} tokens at once and not "
            f"{best['context_lowered_from']:,}, "
            + (f"to fit {best['instance_type']}"
               if best["verdict"] != "unknown" else
               f"on {best['instance_type']}: the most its GPU holds when "
               f"empty, and the other work there may leave less"))
    elif best is not None and best["price_usd_per_hour"] is not None:
        cheaper = next((c for c in ranked
                        if c["verdict"] in ("fits", "tight")
                        and not c["blocked"] and c["capacity"] != "none"
                        and c["context_lowered_from"]
                        and c["price_usd_per_hour"] is not None
                        and c["price_usd_per_hour"]
                        < best["price_usd_per_hour"]), None)
        if cheaper is not None:
            referenced.append(cheaper)
            warnings.append(
                f"{cheaper['instance_type']} "
                f"(${cheaper['price_usd_per_hour']:.2f}/hr) is cheaper and "
                f"{'fits' if cheaper['verdict'] == 'fits' else 'just fits'}: "
                f"the model can then read {cheaper['context']:,} tokens at "
                f"once and not {best['context']:,}")

    basis_fit = best or {
        "context": target, "port": 8080, "tensor_parallel": 1,
        "pipeline_parallel": 1, "nodes": cluster_nodes,
        "data_parallel": 1, "enable_expert_parallel": False,
        "kv_cache_dtype": "f16" if engine == "llamacpp" else "auto",
        "online_fp8": False, "memory": None,
        "parallel_slots": concurrency if engine == "llamacpp" else None,
        "gpu_memory_utilization": None,
    }
    parameters = _parameters(engine, model, request, basis_fit, tool,
                             reasoning, gguf, prefix_on, concurrency)
    if request.enable_lora and engine == "llamacpp":
        warnings.append("multi-LoRA serving is planned on vLLM/SGLang only; "
                        "ignored for llama.cpp")
    revision_pinned = bool(engine != "llamacpp"
                           and model.get("hf_commit_sha")
                           and not request.model_id.startswith("/"))
    if engine == "llamacpp" and model.get("hf_commit_sha"):
        warnings.append("llama.cpp downloads the repo's current main: the "
                        "recorded commit is what main was at planning "
                        "time, not a pin")

    weak = 0
    if not str(weights_basis).startswith("exact"):
        weak += 1
    memory = (best or {}).get("memory") or {}
    if memory.get("kv_basis") != "exact":
        weak += 1
    if parser_confidence in ("fallback", "none"):
        weak += 1
    if (best or {}).get("online_fp8"):
        weak += 1      # 0.55x is a rule of thumb, not a size that was read
    if best is None or memory.get("verdict") == "unknown" \
            or weights_gb is None:
        confidence = "low"
    else:
        confidence = "high" if weak == 0 else ("medium" if weak == 1
                                               else "low")

    # The plan's verdict is the CHOSEN machine's. With none chosen it is
    # "no" only when every machine said no; otherwise there is no verdict
    # to give (a machine may fit and be blocked, or out of capacity - the
    # warnings and candidates say which), and a candidate's "fits" is not
    # borrowed for a plan that has no hardware.
    if best is not None:
        verdict = best["verdict"]
    elif fitted and all(c["verdict"] == "no" for c in fitted):
        verdict = "no"
    else:
        verdict = None

    hardware = None
    if best is not None:
        hardware = {k: best[k] for k in (
            "kind", "provider", "instance_type", "instance_id",
            "description", "gpus", "vram_per_gpu_gb", "gpu_arch",
            "price_usd_per_hour", "capacity", "regions_with_capacity",
            "disk_gb", "regions_offered", "tensor_parallel", "tensor_parallel_basis", "data_parallel",
            "enable_expert_parallel", "kv_cache_dtype", "context")}
        if cluster_nodes > 1:
            hardware.update({k: best.get(k) for k in (
                "nodes", "pipeline_parallel",
                "price_per_node_usd_per_hour")})

    if model.get("refused") and model.get("source") == "local":
        warnings = [model["refused"]]       # it is not there, so nothing else is known
    return {
        "model_id": request.model_id,
        "workload": request.workload,
        "model": {k: model.get(k) for k in (
            "source", "filesystem", "reachable", "error", "refused", "hf_commit_sha", "gated",
            "params_b", "weights_gb", "weights_basis", "architectures",
            "model_type", "gives", "task", "is_gguf", "quantization_config",
            "max_position_embeddings", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "num_local_experts", "num_experts_per_tok", "custom_code",
            "config_available", "derived", "notes")},
        "engine": engine,
        "template": template,
        "recipe": {
            "family": recipe.family,
            "tool_call_parser": tool,
            "reasoning_parser": reasoning,
            "parser_confidence": parser_confidence,
            "sees_tools": shown,
            "prefer_expert_parallel": recipe.prefer_expert_parallel,
        },
        "weights_gb": weights_gb,
        "weights_basis": weights_basis,
        "gguf_file": gguf,
        "parameters": parameters,
        "hardware": hardware,
        "memory": (best or {}).get("memory"),
        "verdict": verdict,
        "deployable": deployable,
        "choose_machine": choose_machine,   # not deployable, but for one that is named
        # None: the repo brings code, and we do not know who can do without.
        "requires_remote_code": repo_code,
        "revision_pinned": revision_pinned,
        "hourly_cost_usd": (best or {}).get("price_usd_per_hour"),
        "concurrency": concurrency,
        "target_context": target,
        "prefix_caching": "off" if not prefix_on else (
            "aggressive" if engine == "sglang" else "on"),
        "warnings": warnings,
        "confidence": confidence,
        "basis": ("a plan computed from published metadata and catalog "
                  "figures; the readiness probe verifies it once the "
                  "server is up"),
        "candidates": ranked[:max_candidates] + [
            c for c in referenced if c not in ranked[:max_candidates]],
    }
