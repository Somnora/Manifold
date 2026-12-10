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

from .estimates import parse_model_params_b, parse_quant_bytes

# -- GPU generations ------------------------------------------------------------

# Checked in order: "RTX PRO 6000" (Blackwell) and "RTX 6000 Ada" must be
# claimed before the Turing "RTX 6000" Lambda still lists.
_GPU_ARCH_PATTERNS: tuple[tuple[str, re.Pattern], ...] = (
    ("blackwell", re.compile(
        r"\b(?:GB[23]00|B[123]00|RTX PRO 6000|RTX 50[6-9]0|Blackwell)\b",
        re.I)),
    ("hopper", re.compile(r"\b(?:GH200|H200|H100|H800|H20)\b", re.I)),
    ("ada", re.compile(
        r"\b(?:L40S|L40|L4|RTX 6000 Ada|RTX 40[6-9]0|Ada)\b", re.I)),
    ("ampere", re.compile(
        r"\b(?:A100|A10G|A10|A40|A30|A16|A800|RTX A[456]000|A[456]000"
        r"|RTX 30[6-9]0)\b", re.I)),
    ("turing", re.compile(
        r"\b(?:T4|RTX 6000|RTX 8000|Quadro RTX|Titan RTX)\b", re.I)),
    ("volta", re.compile(r"\bV100\b", re.I)),
)

# FP8 KV cache needs FP8 hardware: Hopper, Ada and Blackwell. Ampere and
# older are planned in bf16 (the Phase 115 rule; vLLM can STORE fp8 on
# Ampere, but Manifold does not plan on that path).
FP8_KV_ARCHES = frozenset({"hopper", "ada", "blackwell"})


def gpu_arch(*texts: str | None) -> str | None:
    """The GPU generation named in a catalog GPU type / description, or
    None when none is recognisable (never a default)."""
    for text in texts:
        if not text:
            continue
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
    "vllm": EngineMemory(0.90, 2.5),       # --gpu-memory-utilization default
    "sglang": EngineMemory(0.88, 2.5),     # the template's mem_fraction_static
    "llamacpp": EngineMemory(0.95, 1.5),   # no cap; compute buffers only
}

ENGINE_TEMPLATES = {"vllm": "vllm-serve", "sglang": "sglang-serve",
                    "llamacpp": "llamacpp-serve"}
SERVING_TEMPLATES = frozenset(ENGINE_TEMPLATES.values())

# Model types SGLang is known to serve. vLLM is the broad default and is
# not gated on a list; an unknown type there is caught by the readiness
# probe, and the plan says its family is unverified.
SGLANG_MODEL_TYPES = frozenset({
    "llama", "llama4", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
    "deepseek_v2", "deepseek_v3", "kimi_k2", "mistral", "mixtral",
    "gemma2", "gemma3", "glm4", "glm4_moe", "gpt_oss", "phi3", "olmo2",
})

_KV_DTYPE_BYTES = {
    "auto": 2.0, "bf16": 2.0, "fp16": 2.0, "f16": 2.0,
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
    needs_remote_code: bool = False
    note: str = ""


RECIPES: tuple[AgentRecipe, ...] = (
    AgentRecipe(
        "kimi_k2", model_types=("kimi_k2",), name_aliases=("kimi-k2",),
        vllm_tool_parser="kimi_k2", sglang_tool_parser="kimi_k2",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1",
        reasoning="markers", thinking_markers=("thinking",),
        prefer_expert_parallel=True, needs_remote_code=True,
        note="Kimi K2 ships its tokenizer as repo code: serving it needs "
             "--trust-remote-code, which policy.yaml must permit"),
    AgentRecipe(
        "deepseek", model_types=("deepseek_v3", "deepseek_v2", "deepseek",
                                 "deepseek_v32"),
        name_aliases=("deepseek-v3",),
        vllm_tool_parser="deepseek_v3", sglang_tool_parser="deepseekv3",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1",
        reasoning="markers", thinking_markers=("r1", "thinking"),
        prefer_expert_parallel=True),
    AgentRecipe(
        "qwen3-coder", model_types=("qwen3", "qwen3_moe"),
        name_aliases=("qwen3",), require_markers=("coder",),
        vllm_tool_parser="qwen3_coder", sglang_tool_parser="qwen3_coder"),
    AgentRecipe(
        "qwen3", model_types=("qwen3", "qwen3_moe"), name_aliases=("qwen3",),
        vllm_tool_parser="hermes", sglang_tool_parser="qwen25",
        vllm_reasoning_parser="qwen3", sglang_reasoning_parser="qwen3",
        reasoning="unless_instruct",
        note="Qwen3 hybrid models think by default; the -Instruct-2507 "
             "variants do not"),
    AgentRecipe(
        "qwen2.5", model_types=("qwen2", "qwen2_moe"),
        name_aliases=("qwen2.5", "qwq"),
        vllm_tool_parser="hermes", sglang_tool_parser="qwen25",
        vllm_reasoning_parser="deepseek_r1",
        sglang_reasoning_parser="deepseek-r1",
        reasoning="markers", thinking_markers=("r1", "qwq", "thinking")),
    AgentRecipe(
        "glm", model_types=("glm4_moe", "glm4", "glm", "chatglm"),
        name_aliases=("glm-4.5", "glm-4.6", "glm-z1"),
        vllm_tool_parser="glm45", sglang_tool_parser="glm45",
        vllm_reasoning_parser="glm45", sglang_reasoning_parser="glm45",
        reasoning="markers", thinking_markers=("z1", "thinking"),
        reasoning_model_types=("glm4_moe",),
        note="GLM-4.5/4.6 reason by default; their model cards name the "
             "glm45 reasoning parser (see DECISIONS.md)"),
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
        "mistral", model_types=("mistral", "mixtral", "mistral3"),
        name_aliases=("mistral", "mixtral", "ministral", "devstral",
                      "magistral"),
        vllm_tool_parser="mistral", sglang_tool_parser="mistral"),
    AgentRecipe(
        "gpt_oss", model_types=("gpt_oss",), name_aliases=("gpt-oss",),
        vllm_tool_parser="openai", sglang_tool_parser="gpt-oss",
        vllm_reasoning_parser="openai_gptoss",
        sglang_reasoning_parser="gpt-oss", reasoning="always",
        note="gpt-oss speaks the harmony format; the openai_gptoss parser "
             "splits its analysis channel into reasoning_content"),
)

# Unknown families: vLLM's hermes parser is the most common tool format
# among fine-tunes; it is a FALLBACK and the plan says so.
FALLBACK_RECIPE = AgentRecipe(
    "unknown", vllm_tool_parser="hermes", sglang_tool_parser="",
    note="unknown model family: tool calling uses the hermes parser as a "
         "fallback and is unverified until the readiness probe runs")


def _has_marker(name: str, marker: str) -> bool:
    """`marker` as a whole token of the lowercased model id (tokens are
    split on - _ / : and a trailing .gguf). "r1" matches deepseek-r1 but
    not "char1ie"."""
    return re.search(rf"(?:^|[-_/:]){re.escape(marker)}(?:$|[-_/:]|\.gguf$)",
                     name) is not None


def match_recipe(model_id: str, model_type: str | None
                 ) -> tuple[AgentRecipe, str]:
    """(recipe, parser_confidence): "known" for a table hit, "fallback"
    otherwise.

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
                    model_type: str | None) -> tuple[str, str]:
    """(tool_call_parser, reasoning_parser) for this engine; "" = none.
    llama.cpp needs no parser flags: --jinja applies the model's own chat
    template, tool format included."""
    if engine == "llamacpp":
        return "", ""
    tool = (recipe.vllm_tool_parser if engine == "vllm"
            else recipe.sglang_tool_parser)
    reasoning = ""
    if _reasoning_on(recipe, model_id, model_type):
        reasoning = (recipe.vllm_reasoning_parser if engine == "vllm"
                     else recipe.sglang_reasoning_parser)
    return tool, reasoning


# -- memory arithmetic ------------------------------------------------------------


def kv_bytes_per_token(model: dict, kv_dtype: str
                       ) -> tuple[float | None, str, str]:
    """(KV-cache bytes per token for the WHOLE model, kind, basis).

    kind: "exact" (every input read from config.json), "assumed" (one
    documented default applied), "heuristic" (no config: scaled from the
    parameter count) or "unknown"."""
    b = _KV_DTYPE_BYTES.get(kv_dtype, 2.0)
    layers = model.get("num_hidden_layers")
    rank, rope = model.get("kv_lora_rank"), model.get("qk_rope_head_dim")
    if layers and rank and rope is not None:
        per = layers * (rank + rope) * b
        return per, "exact", (
            f"MLA latent cache: {layers} layers x ({rank} kv_lora_rank + "
            f"{rope} rope dims) x {b:g} bytes")
    heads, kv, hd = (model.get("num_attention_heads"),
                     model.get("num_key_value_heads"), model.get("head_dim"))
    if layers and hd and (kv or heads):
        per = 2 * layers * (kv or heads) * hd * b
        basis = (f"GQA: 2 (K,V) x {layers} layers x {kv or heads} KV heads "
                 f"x {hd} head_dim x {b:g} bytes")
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


def compute_memory_budget(*, weights_gb: float | None, model: dict,
                          target_context: int, max_num_seqs: int = 1,
                          tensor_parallel: int = 1,
                          gpu_vram_gb: float | None,
                          gpu_count: int = 1, gpu_arch: str | None = None,
                          kv_dtype: str = "auto", engine: str = "vllm",
                          free_vram_gb: float | None = None) -> dict:
    """Will one replica of this model fit, and how much context does it get?

    gpu_vram_gb is PER GPU; one replica spans `tensor_parallel` of the
    box's `gpu_count` GPUs. KV is sized for `max_num_seqs` sequences of
    `target_context` tokens each. free_vram_gb (an existing box running
    other work, from its last telemetry sample) caps the usable memory.

    Verdict: fits = all max_num_seqs full-length sequences fit; tight =
    at least one does (the server starts, with fewer parallel full
    contexts); no = not even one (vLLM refuses to start at that
    --max-model-len); unknown = a missing input. Catalog VRAM is taken at
    face value as GB, which leaves the ~7% GB/GiB gap as margin."""
    tp = max(1, int(tensor_parallel or 1))
    em = ENGINE_MEMORY.get(engine, ENGINE_MEMORY["vllm"])
    per_token, kv_kind, kv_basis = kv_bytes_per_token(model, kv_dtype)
    overhead = round(em.overhead_gb_per_gpu * tp, 2)
    notes: list[str] = []
    if kv_dtype in _FP8_KV and gpu_arch not in FP8_KV_ARCHES:
        notes.append(f"an fp8 KV cache needs Hopper, Ada or Blackwell; "
                     f"this GPU is {gpu_arch or 'unrecognised'}")
    out: dict = {
        "weights_gb": None if weights_gb is None else round(weights_gb, 2),
        "kv_cache_gb": None,
        "kv_bytes_per_token": None if per_token is None else int(per_token),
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
        "utilization": em.utilization,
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
    capacity = tp * gpu_vram_gb * em.utilization
    if free_vram_gb is not None:
        capacity = min(capacity, max(0.0, free_vram_gb) * em.utilization)
        notes.append(f"other work holds GPU memory here: sized against the "
                     f"{free_vram_gb:.1f} GB free at the last telemetry "
                     f"sample")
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
                        f"{capacity:.1f} GB usable ({tp} x {gpu_vram_gb:g} GB "
                        f"at {em.utilization:.2f})")
        return out
    room = capacity - static
    if per_token is None:
        out["basis"] = (f"the weights fit with {room:.1f} GB to spare, but "
                        f"the KV cache cannot be sized: {kv_basis}")
        return out
    per_token_gb = per_token / 1e9
    single = int(room / per_token_gb)
    max_pos = model.get("max_position_embeddings")
    max_safe = min(single, max_pos) if max_pos else single
    out["max_safe_context"] = (max_safe // 1024) * 1024 \
        if max_safe >= 1024 else 0
    if not max_pos:
        notes.append("max_safe_context is the KV room only: the model's "
                     "own context limit is unknown")
    seqs = int(room / (per_token_gb * target_context))
    out["sequences_at_target"] = seqs
    kv_gb = per_token_gb * target_context * max_num_seqs
    out["kv_cache_gb"] = round(kv_gb, 2)
    out["total_required_gb"] = round(static + kv_gb, 2)
    out["verdict"] = ("fits" if seqs >= max_num_seqs else
                      "tight" if seqs >= 1 else "no")
    out["basis"] = (
        f"arithmetic, not a measurement: {weights_gb:.1f} GB weights + "
        f"{kv_gb:.1f} GB KV ({max_num_seqs} x {target_context} tokens, "
        f"{kv_dtype}; {kv_kind}) + {overhead:g} GB overhead (heuristic) "
        f"against {capacity:.1f} GB usable ({tp} x {gpu_vram_gb:g} GB at "
        f"{em.utilization:.2f}); room for {seqs} full-length sequence"
        f"{'' if seqs == 1 else 's'}")
    return out


def choose_tensor_parallel(gpu_count: int, num_attention_heads: int | None,
                           num_key_value_heads: int | None
                           ) -> tuple[int, str]:
    """The largest TP size <= gpu_count dividing BOTH head counts.

    vLLM refuses to start when num_attention_heads % tp != 0, and a TP
    size that does not divide num_key_value_heads is the classic crash on
    GQA models (four KV heads cannot be split eight ways). Requiring both
    can leave GPUs over; the plan gives those to data parallelism."""
    gpu_count = max(1, int(gpu_count or 1))
    if gpu_count == 1:
        return 1, "one GPU"
    if not num_attention_heads:
        return gpu_count, (
            f"attention-head count unknown: tensor_parallel={gpu_count} "
            f"could not be checked against vLLM's divisibility rule")
    kv = num_key_value_heads or num_attention_heads
    common = math.gcd(num_attention_heads, kv)
    for size in range(gpu_count, 0, -1):
        if common % size == 0:
            return size, (f"largest size <= {gpu_count} GPUs dividing both "
                          f"{num_attention_heads} attention heads and {kv} "
                          f"KV heads")
    return 1, "no larger size divides the head counts"   # pragma: no cover


# -- hardware options ---------------------------------------------------------------


@dataclass
class HardwareOption:
    """One machine the plan could use, as plain data. kind "existing" is a
    connected instance (instance_id set); "launch" is a catalog type.
    capacity: "available" | "none" | "unknown" (a cloud that does not
    report capacity before a launch is tried). regions_offered is where
    the type is sold; regions_with_capacity only where the cloud says it
    can launch now (empty when it does not say). blocked is the reason
    something outside the compiler refuses this machine (policy.yaml);
    a blocked option is ranked but never chosen."""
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


GGUF_PREFERENCE = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "UD-Q4_K_XL",
                   "Q4_K_S", "IQ4_XS", "Q4_0", "BF16", "F16")
_ONLINE_QUANTS = frozenset({"auto", "none", "fp8"})
_VERDICT_RANK = {"fits": 0, "tight": 1, "unknown": 2, "no": 3}
_CAPACITY_RANK = {"available": 0, "unknown": 1, "none": 2}
MAX_CANDIDATES = 12


def select_engine(model: dict, request: PlanRequest
                  ) -> tuple[str, list[str]]:
    """(engine, warnings). GGUF always goes to llama.cpp; otherwise the
    stated preference wins (with a warning when it is a poor match),
    and "auto" picks SGLang for prefix-heavy swarms on a supported
    architecture, vLLM for everything else."""
    warnings: list[str] = []
    model_id = request.model_id
    is_gguf = bool(model.get("is_gguf")) or model_id.lower().endswith(
        ".gguf")
    pref = request.engine_preference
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
    if pref == "sglang":
        if mt and mt not in SGLANG_MODEL_TYPES:
            warnings.append(f"SGLang support for model type '{mt}' is not "
                            f"in Manifold's known list; it may refuse to "
                            f"load")
        return "sglang", warnings
    if pref == "vllm":
        return "vllm", warnings
    prefix = request.prefix_caching
    if request.workload == "swarm" or prefix == "aggressive":
        if mt in SGLANG_MODEL_TYPES:
            return "sglang", warnings
        warnings.append(
            f"SGLang's RadixAttention suits this workload, but model type "
            f"'{mt or 'unknown'}' is not in its known list: planned on "
            f"vLLM with prefix caching")
    return "vllm", warnings


def _gguf_choice(model: dict, request: PlanRequest
                 ) -> tuple[dict | None, list[str]]:
    files = model.get("gguf_files") or []
    warnings: list[str] = []
    if not files:
        return None, warnings
    by_quant = {f["quant"].upper(): f for f in files}
    from .hf_lookup import split_model_ref
    _repo, ref_quant = split_model_ref(request.model_id)
    wanted = ref_quant or (request.quant_preference
                           if request.quant_preference.lower()
                           not in _ONLINE_QUANTS else None)
    if wanted:
        hit = by_quant.get(wanted.upper())
        if hit:
            return hit, warnings
        warnings.append(f"quant {wanted} is not in this repo (has "
                        f"{', '.join(sorted(by_quant))}); picked by the "
                        f"default order instead")
    for quant in GGUF_PREFERENCE:
        if quant in by_quant:
            return by_quant[quant], warnings
    return files[0], warnings


def _weights(model: dict, request: PlanRequest, engine: str
             ) -> tuple[float | None, str, dict | None, list[str]]:
    """(weights_gb, basis, gguf file entry, warnings) before any online
    quantization."""
    if engine == "llamacpp":
        choice, warnings = _gguf_choice(model, request)
        if choice is not None:
            if choice.get("size_gb") is None:
                return None, "the GGUF file sizes are not listed", \
                    choice, warnings
            return choice["size_gb"], (
                f"exact: size of {choice['quant']} GGUF file(s)"), \
                choice, warnings
        return None, ("a local GGUF file's size is not readable before "
                      "the server starts"), None, warnings
    if model.get("weights_gb") is not None:
        return float(model["weights_gb"]), (
            model.get("weights_basis") or "exact"), None, []
    params_b = model.get("params_b")
    if params_b:
        return round(params_b * 2.0, 2), (
            "estimated: parameter count x 2 bytes (16-bit; the dtype "
            "breakdown was not available)"), None, []
    params_b = parse_model_params_b(request.model_id)
    if params_b:
        bytes_pp, label = parse_quant_bytes(request.model_id)
        return round(params_b * bytes_pp, 1), (
            f"estimated from the model name ({params_b:g}B, {label}), not "
            f"from the repo"), None, []
    return None, "unknown: no metadata and no size in the name", None, []


def _is_moe(model: dict) -> bool:
    return bool(model.get("num_local_experts"))


def _online_fp8_applies(model: dict, request: PlanRequest, engine: str,
                        arch: str | None) -> bool:
    return (request.quant_preference == "fp8" and engine != "llamacpp"
            and not model.get("quantization_config")
            and arch in FP8_KV_ARCHES)


def _fit_option(model: dict, request: PlanRequest, engine: str,
                recipe: AgentRecipe, option: HardwareOption,
                weights_gb: float | None, target: int,
                concurrency: int) -> dict:
    notes: list[str] = []
    gpus = option.gpus or None
    arch = option.gpu_arch
    if engine == "llamacpp":
        tp, tp_basis = (gpus or 1), (
            "llama.cpp splits layers across every GPU on the box")
    else:
        tp, tp_basis = choose_tensor_parallel(
            gpus or 1, model.get("num_attention_heads"),
            model.get("num_key_value_heads"))
    dp = 1
    if engine in ("vllm", "sglang") and gpus and gpus // tp > 1:
        dp = gpus // tp
        notes.append(f"{gpus} GPUs, tensor_parallel={tp}: the other "
                     f"{gpus - tp} serve as {dp - 1} more data-parallel "
                     f"replica{'s' if dp > 2 else ''}")
    w = weights_gb
    online_fp8 = _online_fp8_applies(model, request, engine, arch)
    if online_fp8 and w is not None:
        w = round(w * 0.55, 2)
        notes.append("fp8 weight quantization at load: ~0.55x the 16-bit "
                     "size (embeddings and norms stay 16-bit)")
    elif request.quant_preference == "fp8" and engine != "llamacpp":
        notes.append(f"fp8 weight quantization not applied on "
                     f"{arch or 'an unrecognised GPU'}"
                     if arch not in FP8_KV_ARCHES else
                     "the model is already quantized; fp8 not re-applied")
    if engine == "llamacpp":
        kv_dtype = "f16"
    elif arch in FP8_KV_ARCHES and target >= 32768:
        kv_dtype = "fp8"
    else:
        kv_dtype = "auto"
    free = option.free_vram_gb if option.busy else None

    def budget(ctx: int, dtype: str) -> dict:
        return compute_memory_budget(
            weights_gb=w, model=model, target_context=ctx,
            max_num_seqs=concurrency, tensor_parallel=tp,
            gpu_vram_gb=option.vram_per_gpu_gb, gpu_count=gpus or 1,
            gpu_arch=arch, kv_dtype=dtype, engine=engine,
            free_vram_gb=free)

    mem = budget(target, kv_dtype)
    smaller = {"auto": "fp8", "f16": "q8_0"}.get(kv_dtype)
    if (mem["verdict"] in ("no", "tight") and smaller
            and (engine == "llamacpp" or arch in FP8_KV_ARCHES)):
        alt = budget(target, smaller)
        if _VERDICT_RANK[alt["verdict"]] < _VERDICT_RANK[mem["verdict"]]:
            mem, kv_dtype = alt, smaller
            notes.append(f"KV cache in {smaller} to make room")
    context, lowered_from = target, None
    floor = MIN_AGENT_CONTEXT if request.workload != "chat" else 4096
    if (mem["verdict"] == "no" and mem["max_safe_context"]
            and mem["max_safe_context"] >= floor):
        lowered_from, context = target, mem["max_safe_context"]
        mem = budget(context, kv_dtype)
        notes.append(f"context lowered from {target} to {context} tokens "
                     f"to fit")
    if option.busy and option.free_vram_gb is None:
        mem = {**mem, "verdict": "unknown",
               "basis": ("other work is running here and no recent GPU "
                         "telemetry shows how much memory it holds")}
    if option.busy and option.busy_note:
        notes.append(option.busy_note)
    ep = bool(engine == "vllm" and recipe.prefer_expert_parallel
              and _is_moe(model) and tp * dp > 1)
    return {
        "kind": option.kind,
        "provider": option.provider,
        "instance_type": option.instance_type,
        "instance_id": option.instance_id,
        "description": option.description,
        "gpus": gpus,
        "vram_per_gpu_gb": option.vram_per_gpu_gb,
        "gpu_arch": arch,
        "price_usd_per_hour": option.price_usd_per_hour,
        "capacity": option.capacity,
        "regions_with_capacity": list(option.regions_with_capacity),
        "regions_offered": list(option.regions_offered),
        "blocked": option.blocked,
        "port": option.port,
        "tensor_parallel": tp,
        "tensor_parallel_basis": tp_basis,
        "data_parallel": dp,
        "enable_expert_parallel": ep,
        "kv_cache_dtype": kv_dtype,
        "online_fp8": online_fp8,
        "context": context,
        "context_lowered_from": lowered_from,
        "verdict": mem["verdict"],
        "memory": mem,
        "notes": notes,
    }


def _rank_key(c: dict) -> tuple:
    usable = c["verdict"] in ("fits", "tight") and not c["blocked"]
    price = c["price_usd_per_hour"]
    return (0 if (c["kind"] == "existing" and usable) else 1,
            1 if c["blocked"] else 0,
            _VERDICT_RANK.get(c["verdict"], 3),
            # A machine that meets the target context beats one that fits
            # only by cutting it: an agent at 9K is not the agent asked for.
            1 if c["context_lowered_from"] else 0,
            _CAPACITY_RANK.get(c["capacity"], 1),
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
            serve_ref = f"{repo}:{gguf['quant']}"
        return {
            "model": serve_ref,
            "ctx_size": fit["context"] * concurrency,
            "parallel": concurrency,
            "port": fit["port"],
            "cache_type": "q8_0" if fit["kv_cache_dtype"] == "q8_0"
            else "f16",
            "n_gpu_layers": 999,
            "flash_attn": "auto",
            "alias": "",
        }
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
                         require_fit: bool = True) -> dict:
    """The serving plan for `request.model_id` over these machines.

    Returns the plan dict (engine, template, parameters ready for POST
    /tasks, the chosen machine, its memory budget, warnings, confidence)
    with `candidates`: every option fitted and ranked - existing boxes
    that fit first, then launchable types by verdict, capacity and price.

    require_fit=False is for a machine the caller CHOSE (a named instance
    or type): an "unknown" verdict may then be used, with a warning. A
    "no" is never chosen. Raises ValueError only for a malformed request."""
    if request.workload not in WORKLOADS:
        raise ValueError(f"workload must be one of "
                         f"{', '.join(sorted(WORKLOADS))}")
    profile = WORKLOADS[request.workload]
    warnings: list[str] = []
    concurrency = max(1, int(request.max_num_seqs or profile.concurrency))

    if model.get("error"):
        warnings.append(f"model metadata unavailable: {model['error']}")
    engine, engine_warnings = select_engine(model, request)
    warnings += engine_warnings
    template = ENGINE_TEMPLATES[engine]
    recipe, parser_confidence = match_recipe(request.model_id,
                                             model.get("model_type"))
    if engine == "llamacpp":
        parser_confidence = "template"
    tool, reasoning = resolve_parsers(recipe, engine, request.model_id,
                                      model.get("model_type"))
    if parser_confidence == "fallback":
        warnings.append(FALLBACK_RECIPE.note)
        if model.get("custom_code"):
            warnings.append("the repo ships its own modeling code "
                            "(auto_map): the engine may need "
                            "--trust-remote-code for this unknown family")
        if engine == "sglang":
            warnings.append("no tool-call parser is known for this family "
                            "on SGLang: tool calling stays off")
    elif recipe.note:
        warnings.append(recipe.note)
    if model.get("gated") or (recipe.gated_hint
                              and not model.get("reachable")):
        warnings.append("gated repo: the server downloads it with HF_TOKEN "
                        "from .env, and the license must be accepted on "
                        "HuggingFace first")

    max_pos = model.get("max_position_embeddings")
    target = int(request.target_context or profile.target_context)
    if max_pos and target > max_pos:
        warnings.append(f"target context {target} exceeds the model's "
                        f"max_position_embeddings ({max_pos}); capped")
        target = max_pos

    weights_gb, weights_basis, gguf, gguf_warnings = _weights(
        model, request, engine)
    warnings += gguf_warnings
    prefix = request.prefix_caching
    prefix_on = prefix != "off"

    fitted = [_fit_option(model, request, engine, recipe, opt, weights_gb,
                          target, concurrency) for opt in options]
    ranked = sorted(fitted, key=_rank_key)
    # Candidates a warning names are always shown, even past the cut.
    referenced: list[dict] = []
    usable = ("fits", "tight") if require_fit else ("fits", "tight",
                                                    "unknown")
    best = next((c for c in ranked if c["verdict"] in usable
                 and c["capacity"] != "none" and not c["blocked"]), None)

    requires_remote_code = recipe.needs_remote_code
    deployable = best is not None
    if requires_remote_code and not request.allow_remote_code:
        deployable = False
        warnings.append("this model needs --trust-remote-code: re-plan "
                        "with allow_remote_code=true (refused unless "
                        "policy.yaml permits it)")
    if best is None:
        if not options:
            warnings.append("no machines to plan against (no connected "
                            "instance and no readable catalog)")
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
                warnings.append("no candidate could be judged (see each "
                                "candidate's basis)")
    elif best["verdict"] == "tight":
        warnings.append(f"tight fit on {best['instance_type']}: "
                        f"{best['memory']['basis']}")
    elif best["verdict"] == "unknown":
        warnings.append(f"the memory verdict on {best['instance_type']} is "
                        f"unknown ({best['memory']['basis']}); planned "
                        f"anyway because that machine was chosen")
    if best is not None and best["context_lowered_from"]:
        warnings.append(f"context lowered from "
                        f"{best['context_lowered_from']} to "
                        f"{best['context']} tokens to fit "
                        f"{best['instance_type']}")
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
                f"(${cheaper['price_usd_per_hour']:.2f}/hr) also "
                f"{'fits' if cheaper['verdict'] == 'fits' else 'fits tightly'}"
                f", at "
                f"{cheaper['context']} tokens of context instead of "
                f"{best['context']}: pass instance_type to choose it")

    basis_fit = best or {
        "context": target, "port": 8080, "tensor_parallel": 1,
        "data_parallel": 1, "enable_expert_parallel": False,
        "kv_cache_dtype": "f16" if engine == "llamacpp" else "auto",
        "online_fp8": False, "memory": None,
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
    if parser_confidence == "fallback":
        weak += 1
    if best is None or memory.get("verdict") == "unknown" \
            or weights_gb is None:
        confidence = "low"
    else:
        confidence = "high" if weak == 0 else ("medium" if weak == 1
                                               else "low")

    hardware = None
    if best is not None:
        hardware = {k: best[k] for k in (
            "kind", "provider", "instance_type", "instance_id",
            "description", "gpus", "vram_per_gpu_gb", "gpu_arch",
            "price_usd_per_hour", "capacity", "regions_with_capacity",
            "regions_offered", "tensor_parallel", "tensor_parallel_basis", "data_parallel",
            "enable_expert_parallel", "kv_cache_dtype", "context")}

    return {
        "model_id": request.model_id,
        "workload": request.workload,
        "model": {k: model.get(k) for k in (
            "source", "reachable", "error", "hf_commit_sha", "gated",
            "params_b", "weights_gb", "weights_basis", "architectures",
            "model_type", "is_gguf", "quantization_config",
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
            "prefer_expert_parallel": recipe.prefer_expert_parallel,
        },
        "weights_gb": weights_gb,
        "weights_basis": weights_basis,
        "gguf_file": gguf,
        "parameters": parameters,
        "hardware": hardware,
        "memory": (best or {}).get("memory"),
        "verdict": (best or (ranked[0] if ranked else {})).get(
            "verdict", "unknown"),
        "deployable": deployable,
        "requires_remote_code": requires_remote_code,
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
        "candidates": ranked[:MAX_CANDIDATES] + [
            c for c in referenced if c not in ranked[:MAX_CANDIDATES]],
    }
