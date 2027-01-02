"""Phase 115: the model serving compiler, pure parts.

HuggingFace metadata parsing (over fixtures and a fake fetch - zero
network), the memory arithmetic, tensor-parallel divisibility, the agent
recipe table, and the three serving templates' bootstraps EXECUTED with a
stubbed exec, so the final argv is what is asserted, not a rendered
string.
"""

import asyncio
import json
import os
import re
import shlex
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from app.dispatcher import ParameterError, coerce_parameters, render_docker_command
from app.estimates import DEFAULT_MINUTES
from app.hf_fixtures import FIXTURES
from app.hf_lookup import (FixtureInspector, ModelInspector,
                           parse_model_metadata, split_model_ref)
from app.model_compiler import (
    FALLBACK_RECIPE, NOT_IN_ENGINE, RECIPES, HardwareOption, PlanRequest,
    choose_tensor_parallel,
    compile_serving_plan, compute_memory_budget, gpu_arch, kv_bytes_per_token,
    match_recipe, resolve_parsers, select_engine,
)
from app.templates import load_templates

BUNDLED = Path(__file__).resolve().parents[2] / "templates"


@pytest.fixture(scope="module")
def templates():
    loaded, errors = load_templates(BUNDLED)
    assert not errors, errors
    return loaded


def meta(model_id: str, token: str = "hf_x") -> dict:
    return asyncio.run(FixtureInspector().inspect(model_id, token=token))


def option(instance_type="gpu_1x_h100_pcie", *, gpus=1, vram=80.0,
           arch="hopper", price=3.29, kind="launch", capacity="available",
           **extra) -> HardwareOption:
    return HardwareOption(kind=kind, provider="lambda",
                          instance_type=instance_type, gpus=gpus,
                          vram_per_gpu_gb=vram, gpu_arch=arch,
                          price_usd_per_hour=price, capacity=capacity,
                          regions_with_capacity=(["us-west-1"]
                                                 if capacity == "available"
                                                 else []),
                          regions_offered=["us-west-1"], **extra)


# =============================================================================
# 1. HuggingFace metadata: truthful or None
# =============================================================================


def test_dense_gqa_model_reads_every_field_from_config():
    m = meta("Qwen/Qwen3-8B")
    assert m["source"] == "fixture" and m["reachable"] is True
    assert m["model_type"] == "qwen3"
    assert m["architectures"] == ["Qwen3ForCausalLM"]
    assert (m["num_hidden_layers"], m["num_attention_heads"],
            m["num_key_value_heads"], m["head_dim"]) == (36, 32, 8, 128)
    assert m["weights_gb"] == 16.38 and m["params_b"] == 8.19
    assert re.fullmatch(r"[0-9a-f]{40}", m["hf_commit_sha"])
    assert m["is_gguf"] is False and m["gguf_files"] == []
    assert m["quantization_config"] is None
    assert m["num_local_experts"] is None      # dense: absent, not 0


def test_moe_expert_counts_are_read():
    m = meta("Qwen/Qwen3-30B-A3B")
    assert m["num_local_experts"] == 128
    assert m["num_experts_per_tok"] == 8
    assert m["num_key_value_heads"] == 4


def test_fp8_mla_model_keeps_head_dim_unknown_and_says_why():
    m = meta("deepseek-ai/DeepSeek-V3")
    assert m["quantization_config"]["method"] == "fp8"
    assert m["kv_lora_rank"] == 512
    # hidden/heads would be 56: a wrong number for MLA, so it stays None.
    assert m["head_dim"] is None
    assert any("MLA" in n or "latent" in n for n in m["notes"])
    per_token, kind, _ = kv_bytes_per_token(m, "auto")
    assert kind == "exact"
    assert per_token == 61 * (512 + 64) * 2     # the compressed latent


def test_a_4_bit_model_is_as_large_as_its_files():
    """HuggingFace counts the packed parameters. Count x element size made
    28.3 GB of these 5.6, and a GPU many times too expensive (Phase 221)."""
    awq = meta("Qwen/Qwen2.5-7B-Instruct-AWQ")
    assert awq["quantization_config"]["method"] == "awq"
    assert awq["weights_gb"] == 5.57 and awq["params_b"] == 7.62
    assert "files" in awq["weights_basis"]
    oss = meta("openai/gpt-oss-20b")
    assert oss["quantization_config"]["method"] == "mxfp4"
    assert oss["weights_gb"] == 13.76 and oss["params_b"] == 20.91


def inspected(monkeypatch, model_id, **safetensors):
    from app import hf_fixtures
    monkeypatch.setitem(hf_fixtures.FIXTURES[model_id]["api"], "safetensors", safetensors)
    return meta(model_id)


def test_the_size_of_packed_weights_is_not_guessed_from_their_count(monkeypatch):
    from app import hf_fixtures
    monkeypatch.setitem(hf_fixtures.FIXTURES["Qwen/Qwen2.5-7B-Instruct-AWQ"]["api"],
                        "siblings", [{"rfilename": "model.safetensors"}])
    m = inspected(monkeypatch, "Qwen/Qwen2.5-7B-Instruct-AWQ",
                  parameters={"I32": 6_525_288_448, "F16": 1_090_328_064},
                  total=7_615_616_512)
    assert m["weights_gb"] is None and m["params_b"] is None
    assert any("weights size withheld" in n for n in m["notes"])


INDEX = {"model.safetensors.index.json": 60_000}


def sized(files, stated, indexed=None):
    """The metadata of a repo with these files, whose model.safetensors or
    index HuggingFace counted as `stated` bytes; `indexed` is what the index
    names, or None when it cannot be read."""
    from app.hf_lookup import ModelInspector
    api = {"sha": "a" * 40, "siblings": [
        {"rfilename": name, "size": size} for name, size in files.items()]}
    if stated:
        api["safetensors"] = {"parameters": {"BF16": 6_030_574_592},
                              "total": 6_030_574_592, "totalFileSize": stated}
    fetch = FakeFetch({"/api/models/": (200, api), "index.json": (
        (200, {"weight_map": dict(enumerate(indexed))}) if indexed else (503, None))})
    return asyncio.run(ModelInspector(fetch=fetch).inspect("someone/model")), [
        url for url, _ in fetch.calls if "index.json" in url]


@pytest.mark.parametrize("files, stated, weights_gb, params_b", [
    # Mistral Large 4 has Mistral's own files only, and HuggingFace says nothing.
    ({"consolidated-00001-of-00002.safetensors": 20_000_000_000,
      "consolidated-00002-of-00002.safetensors": 10_000_000_000}, None, 30.0, None),
    # The same weights in both ways: vLLM takes Mistral's.
    ({"model-00001-of-00001.safetensors": 30_000_000_000, **INDEX,
      "consolidated.safetensors": 30_000_000_000}, 30_000_060_000, 30.0, 6.03),
    # HuggingFace went by the index, and so does vLLM.
    ({"model-00001-of-00001.safetensors": 30_000_000_000, **INDEX,
      "mtp.safetensors": 5_000_000_000}, 30_000_060_000, 30.0, 6.03),
    # Without an index every file is loaded.
    ({"model.safetensors": 12_061_281_600, "dense.safetensors": 13_357_000_000},
     12_061_281_600, 25.42, None),
    # A draft model or a copy in a folder of its own is not.
    ({"model.safetensors": 30_000_000_000, "draft/model.safetensors": 9_000_000_000},
     30_000_000_000, 30.0, 6.03),
    # A file whose size nobody says: what HuggingFace states stays.
    ({"model.safetensors": 30_000_000_000, "second.safetensors": None},
     30_000_000_000, 30.0, 6.03),
])
def test_the_size_is_that_of_the_files_that_are_loaded(files, stated, weights_gb, params_b):
    m, asked = sized(files, stated)
    assert m["weights_gb"] == weights_gb and m["params_b"] == params_b
    assert m["weights_basis"].startswith("exact") and asked == []
    assert (params_b is None and stated is not None) == any(
        "parameter count withheld: HuggingFace counted 12.1 of the 25.4 GB" in n
        for n in m["notes"])


def two(other):
    return {"model.safetensors": 12_061_281_600, **INDEX, "other.safetensors": other}


@pytest.mark.parametrize("other, indexed, weights_gb, params_b", [
    # Inferact/Muse-Glimmer-30B-NVFP4-W4A4: the rest of the model.
    (13_357_338_376, ["model.safetensors", "other.safetensors"], 25.42, None),
    # baidu/Unlimited-OCR: the same weights once more.
    (12_061_300_000, ["other.safetensors"], 12.06, 6.03)])
def test_the_index_says_which_of_two_files_are_loaded(other, indexed, weights_gb, params_b):
    """HuggingFace states the size of model.safetensors when there is one,
    whatever the index names."""
    m, asked = sized(two(other), 12_061_281_600, indexed)
    assert m["weights_gb"] == weights_gb and m["params_b"] == params_b
    assert asked == [f"https://huggingface.co/someone/model/resolve/{'a' * 40}"
                     "/model.safetensors.index.json"]
    assert m["weights_basis"].startswith("exact")


def test_no_size_is_given_when_the_index_cannot_be_read():
    m, _ = sized(two(13_357_338_376), 12_061_281_600)
    assert m["weights_gb"] is None and m["params_b"] is None
    assert any(n.startswith("weights size withheld: model.safetensors.index.json")
               for n in m["notes"])


def test_a_count_of_elements_is_not_given_out_as_the_parameters(monkeypatch):
    # As HuggingFace counted before: eight parameters in one I32.
    m = inspected(monkeypatch, "Qwen/Qwen2.5-7B-Instruct-AWQ",
                  parameters={"I32": 815_661_056, "F16": 1_090_328_064},
                  total=1_905_989_120, totalFileSize=5_570_892_422)
    assert m["weights_gb"] == 5.57 and m["params_b"] is None
    assert any("under-counts" in n for n in m["notes"])


def test_gguf_repo_lists_quants_and_sizes_shards():
    m = meta("bartowski/Qwen_Qwen3-8B-GGUF")
    assert m["is_gguf"] is True
    quants = {g["quant"]: g for g in m["gguf_files"]}
    assert quants["Q4_K_M"]["size_gb"] == 5.03
    assert "Q8_0" in quants
    assert m["config_available"] is False     # GGUF repos ship no config.json


def test_gated_repo_without_token_says_so_instead_of_guessing():
    no_token = meta("meta-llama/Llama-3.1-8B-Instruct", token="")
    assert no_token["gated"]
    assert no_token["config_available"] is False
    assert no_token["num_key_value_heads"] is None
    assert any("HF_TOKEN" in n or "token" in n.lower()
               for n in no_token["notes"])
    with_token = meta("meta-llama/Llama-3.1-8B-Instruct", token="hf_x")
    assert with_token["num_key_value_heads"] == 8


def test_split_model_ref():
    assert split_model_ref("bartowski/X-GGUF:Q4_K_M") == ("bartowski/X-GGUF",
                                                         "Q4_K_M")
    assert split_model_ref("Qwen/Qwen3-8B") == ("Qwen/Qwen3-8B", None)
    assert split_model_ref("/data/models/m.gguf") == ("/data/models/m.gguf",
                                                      None)


class FakeFetch:
    """Records every URL; answers from a dict; never touches a network."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    async def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        for suffix, answer in self.routes.items():
            if url.endswith(suffix) or suffix in url:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return 404, {}


def qwen_routes():
    fx = FIXTURES["Qwen/Qwen3-8B"]
    return {"/api/models/Qwen/Qwen3-8B": (200, fx["api"]),
            "config.json": (200, fx["config"])}


def test_inspector_caches_for_ten_minutes_then_refetches():
    now = [1000.0]
    fetch = FakeFetch(qwen_routes())
    insp = ModelInspector(fetch=fetch, clock=lambda: now[0])
    first = asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert first["cached"] is False and first["num_key_value_heads"] == 8
    calls = len(fetch.calls)
    now[0] += 599
    again = asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert again["cached"] is True and len(fetch.calls) == calls
    now[0] += 2
    asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert len(fetch.calls) == 2 * calls


def test_config_is_read_at_the_commit_the_api_reported():
    fetch = FakeFetch(qwen_routes())
    asyncio.run(ModelInspector(fetch=fetch).inspect("Qwen/Qwen3-8B"))
    sha = FIXTURES["Qwen/Qwen3-8B"]["api"]["sha"]
    assert any(f"/resolve/{sha}/config.json" in url
               for url, _ in fetch.calls)


def test_a_failure_is_cached_briefly_and_never_raises():
    now = [0.0]
    fetch = FakeFetch({"/api/models/": OSError("network down")})
    insp = ModelInspector(fetch=fetch, clock=lambda: now[0])
    out = asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert out["reachable"] is False and out["error"]
    assert out["num_key_value_heads"] is None and out["weights_gb"] is None
    now[0] += 61
    asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert len(fetch.calls) == 2              # 60s failure TTL, not 10 min


def test_the_token_is_sent_but_never_kept_or_returned():
    token = "hf_SECRETsentinel000111222333"
    fetch = FakeFetch(qwen_routes())
    insp = ModelInspector(fetch=fetch)
    out = asyncio.run(insp.inspect("Qwen/Qwen3-8B", token=token))
    assert fetch.calls[0][1].get("Authorization") == f"Bearer {token}"
    assert token not in json.dumps(out)
    assert token not in repr(insp._cache)
    # A different token is a different cache entry (gated access differs).
    asyncio.run(insp.inspect("Qwen/Qwen3-8B", token="hf_other"))
    assert len(insp._cache) == 2


def test_a_non_repo_id_is_refused_without_a_fetch():
    fetch = FakeFetch({})
    out = asyncio.run(ModelInspector(fetch=fetch).inspect("../../etc/passwd"))
    assert out["error"] and fetch.calls == []


def test_fixture_mode_makes_no_network_calls(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise AssertionError("a fixture inspection touched the network")
    monkeypatch.setattr(httpx, "AsyncClient", boom)
    assert meta("Qwen/Qwen3-8B")["reachable"] is True
    unknown = meta("nobody/nothing")
    assert unknown["source"] == "fixture" and unknown["error"]


# =============================================================================
# 2. Memory arithmetic
# =============================================================================


def test_kv_formula_is_the_exact_gqa_product():
    m = meta("meta-llama/Llama-3.1-8B-Instruct")
    per_token, kind, basis = kv_bytes_per_token(m, "auto")
    assert per_token == 2 * 32 * 8 * 128 * 2 and kind == "exact"
    fp8, _, _ = kv_bytes_per_token(m, "fp8")
    assert fp8 == per_token / 2


def test_without_config_the_kv_cost_is_a_labelled_heuristic():
    m = meta("bartowski/Qwen_Qwen3-8B-GGUF")
    _, kind, basis = kv_bytes_per_token(m, "auto")
    assert kind == "heuristic" and "heuristic" in basis


def budget(model, *, vram=24.0, arch="ampere", ctx=8192, seqs=1, tp=1,
           weights=None, **kw):
    return compute_memory_budget(
        weights_gb=model["weights_gb"] if weights is None else weights,
        model=model, target_context=ctx, max_num_seqs=seqs,
        tensor_parallel=tp, gpu_vram_gb=vram, gpu_count=tp, gpu_arch=arch,
        kv_dtype=kw.pop("kv_dtype", "auto"), engine="vllm", **kw)


def test_verdicts_fits_tight_no_unknown():
    m = meta("meta-llama/Llama-3.1-8B-Instruct")
    assert budget(m, vram=80.0, ctx=32768, seqs=2)["verdict"] == "fits"
    # 16 GB of weights on a 24 GB card: one 8K sequence, not four.
    assert budget(m, ctx=8192, seqs=4)["verdict"] == "tight"
    assert budget(m, ctx=131072, seqs=1)["verdict"] == "no"
    assert budget(m, vram=None)["verdict"] == "unknown"


def test_unknown_weights_are_an_unknown_verdict():
    m = dict(meta("Qwen/Qwen3-8B"), weights_gb=None)
    out = compute_memory_budget(
        weights_gb=None, model=m, target_context=8192, max_num_seqs=1,
        tensor_parallel=1, gpu_vram_gb=24.0, gpu_count=1, gpu_arch="ampere",
        kv_dtype="auto", engine="vllm")
    assert out["verdict"] == "unknown"
    assert "weight size is unknown" in out["basis"]   # names what is missing
    known = compute_memory_budget(
        weights_gb=16.4, model=m, target_context=8192, max_num_seqs=1,
        tensor_parallel=1, gpu_vram_gb=24.0, gpu_count=1, gpu_arch="ampere",
        kv_dtype="auto", engine="vllm")
    assert known["basis"].startswith("arithmetic, not a measurement")


def test_max_safe_context_is_floored_and_capped_by_the_model():
    m = meta("Qwen/Qwen3-8B")
    out = budget(m, vram=80.0, arch="hopper", ctx=32768, seqs=1)
    assert out["max_safe_context"] % 1024 == 0
    assert out["max_safe_context"] <= m["max_position_embeddings"]


def test_fp8_kv_only_on_hopper_ada_blackwell():
    m = meta("Qwen/Qwen3-8B")
    # Plenty of VRAM on an 80 GB H100 -> keep lossless native KV cache.
    req = PlanRequest(model_id="Qwen/Qwen3-8B")
    on_h100_roomy = compile_serving_plan(m, req, [option()])
    assert on_h100_roomy["parameters"]["kv_cache_dtype"] == "auto"
    # Tight card (24 GB Ada L4 at 32K) or explicit quant_preference="fp8"
    # on Hopper/Ada/Blackwell steps down to fp8 KV cache.
    l4 = option("g2-standard-4", vram=24.0, arch="ada", price=0.71)
    on_l4_tight = compile_serving_plan(m, req, [l4])
    assert on_l4_tight["parameters"]["kv_cache_dtype"] == "fp8"
    req_fp8 = PlanRequest(model_id="Qwen/Qwen3-8B", quant_preference="fp8")
    on_h100_fp8 = compile_serving_plan(m, req_fp8, [option()])
    assert on_h100_fp8["parameters"]["kv_cache_dtype"] == "fp8"
    # Ampere never gets fp8 KV cache, even when tight or requested.
    a10 = option("gpu_1x_a10", vram=24.0, arch="ampere", price=0.75)
    on_a10 = compile_serving_plan(m, req_fp8, [a10])
    assert on_a10["parameters"]["kv_cache_dtype"] == "auto"
    assert gpu_arch("1x A10 (24 GB PCIe)") == "ampere"
    assert gpu_arch("NVIDIA L4") == "ada"
    assert gpu_arch("8x B200 (180 GB SXM6)") == "blackwell"
    assert gpu_arch("1x GH200 (96 GB)") == "hopper"
    assert gpu_arch("something new") is None


def test_tensor_parallel_divides_heads_and_kv_heads():
    assert choose_tensor_parallel(8, 96, 8)[0] == 8      # GLM-4.5-Air
    # 4 KV heads on 8 GPUs is allowed: each rank keeps one, replicated
    # (the pre-merge fix; test_model_compiler_premerge.py has the detail).
    assert choose_tensor_parallel(8, 32, 4)[0] == 8      # Qwen3-30B-A3B
    assert choose_tensor_parallel(4, 14, 2)[0] == 2      # 14 heads: not 4
    assert choose_tensor_parallel(1, 32, 8)[0] == 1
    tp, basis = choose_tensor_parallel(8, None, None)
    assert tp == 8 and "unknown" in basis


# =============================================================================
# 3. Recipes: the agent parsers per family
# =============================================================================


@pytest.mark.parametrize("model_id,vllm,sglang", [
    ("Qwen/Qwen3-8B", ("hermes", "qwen3"), ("qwen", "qwen3")),
    ("Qwen/Qwen3-Coder-30B-A3B-Instruct", ("qwen3_coder", ""),
     ("qwen3_coder", "")),
    ("meta-llama/Llama-3.1-8B-Instruct", ("llama3_json", ""), ("llama3", "")),
    ("mistralai/Mistral-7B-Instruct-v0.3", ("mistral", ""), ("mistral", "")),
    ("deepseek-ai/DeepSeek-V3", ("deepseek_v3", ""), ("deepseekv3", "")),
    ("moonshotai/Kimi-K2-Instruct", ("kimi_k2", ""), ("kimi_k2", "")),
    ("zai-org/GLM-4.5-Air", ("glm45", "glm45"), ("glm", "glm45")),
    ("openai/gpt-oss-20b", ("openai", "openai_gptoss"),
     ("gpt-oss", "gpt-oss")),
])
def test_parsers_per_family(model_id, vllm, sglang):
    m = meta(model_id)
    recipe, confidence = match_recipe(model_id, m["model_type"])
    assert confidence == "known"
    assert resolve_parsers(recipe, "vllm", model_id, m["model_type"]) == vllm
    assert resolve_parsers(recipe, "sglang", model_id,
                           m["model_type"]) == sglang


# The type is the one in the model's config.json, read on 2026-12-25.
@pytest.mark.parametrize("model_id, model_type, vllm, sglang", [
    ("Qwen/Qwen3-Next-80B-A3B-Instruct", "qwen3_next", ("hermes", ""), ("qwen", "")),
    ("Qwen/Qwen3-Coder-Next", "qwen3_next", ("qwen3_coder", ""), ("qwen3_coder", "")),
    ("Qwen/Qwen3-VL-8B-Thinking", "qwen3_vl", ("hermes", "qwen3"), ("qwen", "qwen3")),
    ("Qwen/Qwen3.5-27B", "qwen3_5", ("qwen3_coder", "qwen3"), ("qwen3_coder", "qwen3")),
    # These two answer directly, and SGLang does not see that in their template.
    ("Qwen/Qwen3.5-0.8B", "qwen3_5", ("qwen3_coder", "qwen3"), ("qwen3_coder", "")),
    ("someone/Qwen3.5-2B-FP8", "qwen3_5", ("qwen3_coder", "qwen3"), ("qwen3_coder", "")),
    ("Qwen/Qwen3.6-35B-A3B", "qwen3_5_moe", ("qwen3_coder", "qwen3"),
     ("qwen3_coder", "qwen3")),
    ("Qwen/Qwen4-35B-A3B", "qwen4_moe", ("qwen4", "qwen4"), ("qwen4", "qwen4")),
    ("zai-org/GLM-4.6", "glm4_moe", ("glm45", "glm45"), ("glm", "glm45")),
    ("zai-org/GLM-4.7", "glm4_moe", ("glm47", "glm47"), ("glm47", "glm45")),
    ("zai-org/GLM-4.7-Flash", "glm4_moe_lite", ("glm47", "glm47"), ("glm47", "glm45")),
    ("zai-org/GLM-5.3", "glm_moe_dsa", ("glm47", "glm47"), ("glm47", "glm45")),
    ("zai-org/GLM-5.3-Flash", "glm5_next", ("glm47", "glm47"), ("glm47", "glm45")),
    ("deepseek-ai/DeepSeek-V3.1", "deepseek_v3", ("deepseek_v31", "deepseek_v3"),
     ("deepseekv31", "deepseek-v3")),
    ("deepseek-ai/DeepSeek-V3.2", "deepseek_v32", ("deepseek_v32", "deepseek_v3"),
     ("deepseekv32", "deepseek-v3")),
    ("deepseek-ai/DeepSeek-V4-Flash", "deepseek_v4", ("deepseek_v4", "deepseek_v4"),
     ("deepseekv4", "deepseek-v4")),
    ("deepseek-ai/DeepSeek-V4.1-Flash", "deepseek_v41",
     ("deepseek_v41", "deepseek_v41"), ("deepseekv41", "deepseek-v41")),
    ("moonshotai/Kimi-K2.6", "kimi_k25", ("kimi_k2", "kimi_k2"), ("kimi_k2", "kimi_k2")),
    ("moonshotai/Kimi-K3", "kimi_k3", ("kimi_k3", "kimi_k3"), ("kimi_k3", "kimi_k3")),
    ("MiniMaxAI/MiniMax-M2.7", "minimax_m2", ("minimax_m2", "minimax_m2_append_think"),
     ("minimax-m2", "minimax-append-think")),
    ("MiniMaxAI/MiniMax-M3", "minimax_m3_vl", ("minimax_m3", "minimax_m3"),
     ("minimax-m3", "minimax-m3")),
    ("google/gemma-4-31B-it", "gemma4", ("gemma4", "gemma4"), ("gemma4", "gemma4")),
    ("XiaomiMiMo/MiMo-V2.6-Flash-RL", "mimo_v2", ("mimo", "mimo"), ("mimo", "mimo")),
    ("stepfun-ai/Step-3.7-Flash", "step3p7", ("step3p5", "step3p5"),
     ("step3p5", "step3p5")),
    ("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nemotron_h",
     ("qwen3_coder", "nemotron_v3"), ("qwen3_coder", "nemotron_3")),
    ("ibm-granite/granite-4.2-8b", "granite",
     ("granite_toolcall_parser", "granite_thinking_parser"),
     ("granite_toolcall_parser", "granite_thinking_parser")),
])
def test_models_of_2026_get_their_own_parsers(model_id, model_type, vllm, sglang):
    """20 of them got another parser on vLLM and all of them on SGLang, and
    their tool calls would have come out as text (Phase 221)."""
    recipe, confidence = match_recipe(model_id, model_type)
    assert confidence == "known"
    assert resolve_parsers(recipe, "vllm", model_id, model_type) == vllm
    assert resolve_parsers(recipe, "sglang", model_id, model_type) == sglang


# Types read on 2026-12-28; the parsers are those of vLLM's recipes, SGLang's
# cookbook, or the maker's own card. "auto": SGLang has no page for it.
@pytest.mark.parametrize("model_id, model_type, vllm, sglang", [
    ("moonshotai/Kimi-K3.1-Pro", "kimi_k31", ("kimi_k3", "kimi_k3"),
     ("kimi_k3", "kimi_k3")),
    ("Qwen/Qwen3.8-Flash-Next", "qwen4_exp", ("qwen3_coder", "qwen3"),
     ("qwen3_coder", "qwen3")),
    ("Qwen/Qwen3.8-2.4T-A95B", "qwen3_5_moe_text", ("qwen3_coder", "qwen3"),
     ("qwen3_coder", "qwen3")),
    ("zai-org/GLM-5.4", "glm_loop", ("glm47", "glm47"), ("glm47", "glm45")),
    ("zai-org/GLM-4.6V", "glm4v_moe", ("glm45", "glm45"), ("glm", "glm45")),
    ("google/gemma-4-12B-it", "gemma4_unified", ("gemma4", "gemma4"),
     ("gemma4", "gemma4")),
    ("google/diffusiongemma-26B-A4B-it", "diffusion_gemma", ("gemma4", "gemma4"),
     ("auto", "auto")),
    ("XiaomiMiMo/MiMo-V2.5-Pro", "mimo_v2", ("mimo", "mimo"), ("mimo", "mimo")),
    ("stepfun-ai/Step-5-Preview", "step5_vl", ("step5", "step5"), ("step5", "step5")),
    ("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
     "NemotronH_Nano_Omni_Reasoning_V3",
     ("qwen3_coder", "nemotron_v3"), ("qwen3_coder", "nemotron_3")),
    ("ibm-granite/granite-4.0-h-small", "granitemoehybrid", ("granite4", ""),
     ("auto", "")),
    ("ibm-granite/granite-4.1-8b", "granite", ("granite4", ""), ("auto", "")),
    ("meta-models/Muse-Glimmer-1.5-30B", "muse_glimmer",
     ("muse_glimmer", "muse_glimmer"), ("muse", "muse")),
    ("meta-models/Muse-Spark-Open-816B-A42B", "muse_spark", ("muse", "muse"),
     ("muse", "muse")),
    ("thinkingmachines/Inkling-2-Mini", "inkling2_loop", ("inkling", "inkling"),
     ("inkling2", "inkling")),
    ("thinkingmachines/Inkling-Small", "inkling_mm_model", ("inkling", "inkling"),
     ("inkling", "inkling")),
    ("inclusionAI/Ling-3.0-tiny", "bailing_hybrid", ("ling3", "ling3"),
     ("ling3", "ling3")),
    ("inclusionAI/Ling-3.3-flash", "bailing_moe_v3_vl", ("ling3", "ling3"),
     ("ling3", "ling3")),
    ("poolside/Laguna-XS-2.1", "laguna", ("poolside_v1", "poolside_v1"),
     ("poolside_v1", "poolside_v1")),
    ("IFM/K2-Horizon-7B", "k2_horizon", ("k2_horizon", "k2_horizon"),
     ("k2_horizon", "k2_horizon")),
    ("tencent/Hy3", "hy_v3", ("hy_v3", "hy_v3"), ("hunyuan", "hunyuan")),
    ("tencent/Hy4-FP8", "hy_v4_vl", ("hy_v4", "hy_v4"),
     ("hunyuan", "hunyuan")),
    ("RecursiveSI/flint-v1.1", "flint", ("glm47", "glm47"),
     ("flint", "flint")),
    ("tencent/Hy4.1-flash", "hy_v4_flash", ("hy_v4", "hy_v4"),
     ("hunyuan", "hunyuan")),
    ("LiquidAI/LFM2.5-1.2B-Instruct", "lfm2", ("lfm2", ""), ("lfm2", "")),
    ("LiquidAI/LFM2.5-1.2B-Thinking", "lfm2", ("lfm2", "qwen3"),
     ("lfm2", "qwen3-thinking")),
    ("LiquidAI/LFM2.5-8B-A1B", "lfm2_moe", ("lfm2", "qwen3"), ("lfm2", "qwen3")),
    ("LiquidAI/LFM2-8B-A1B", "lfm2_moe", ("lfm2", ""), ("lfm2", "")),
    ("LiquidAI/LFM3-1.7B", "lfm3", ("qwen3_coder", "qwen3"),
     ("qwen3_coder", "qwen3")),
    ("openbmb/MiniCPM5-15B-A2.5B", "minicpm5_moe", ("minicpm5", "qwen3"),
     ("minicpm5", "qwen3")),
    ("internlm/Intern-S2-Preview", "intern_s2_preview", ("qwen3_coder", "qwen3"),
     ("qwen3_coder", "qwen3")),
    ("arcee-ai/Trinity-Large-Thinking", "afmoe", ("qwen3_coder", "deepseek_r1"),
     ("auto", "deepseek-r1")),
    ("arcee-ai/Trinity-Mini", "afmoe", ("hermes", "deepseek_r1"),
     ("auto", "deepseek-r1")),
    ("allenai/Olmo-3-32B-Think", "olmo3", ("olmo3", "olmo3"), ("auto", "auto")),
    ("allenai/Olmo-3-7B-Instruct", "olmo3", ("olmo3", ""), ("auto", "")),
    ("baidu/ERNIE-4.5-21B-A3B-Thinking", "ernie4_5_moe", ("ernie45", "ernie45"),
     ("auto", "auto")),
    ("dots-studio/dots3-note-prev", "dots3_note", ("dots", "qwen3"),
     ("dots", "dots")),
    ("mistralai/Mistral-Small-4-119B-2603", "mistral3", ("mistral", "mistral"),
     ("mistral", "mistral")),
    ("mistralai/Ministral-3-8B-Reasoning-2512", "mistral3", ("mistral", "mistral"),
     ("mistral", "mistral")),
    ("mistralai/Ministral-3-14B-Instruct-2512", "mistral3", ("mistral", ""),
     ("mistral", "")),
    ("mistralai/Mistral-Large-4-1T-A52B", "mistral_large4", ("mistral", "mistral"),
     ("mistral", "mistral")),
])
def test_the_families_that_came_after_or_were_left_out(
        model_id, model_type, vllm, sglang):
    """Each of them got the guess, and its calls came out as text (Phase 378)."""
    recipe, confidence = match_recipe(model_id, model_type)
    assert confidence == "known"
    assert resolve_parsers(recipe, "vllm", model_id, model_type) == vllm
    assert resolve_parsers(recipe, "sglang", model_id, model_type) == sglang


@pytest.mark.parametrize("model_id, model_type, tool", [
    ("RedHatAI/Kimi-K2-Thinking-FP8-Block", "deepseek_v3", "kimi_k2"),
    ("ai-sage/GigaChat3-10B-A1.8B", "deepseek_v3", "gigachat3"),
    ("openbmb/MiniCPM5-2B", "llama", "minicpm5")])
def test_a_model_that_borrows_the_type_of_another_keeps_its_own_calls(
        model_id, model_type, tool):
    recipe, _ = match_recipe(model_id, model_type)
    assert recipe.vllm_tool_parser == tool


@pytest.mark.parametrize("model_id, model_type, vllm", [
    ("XiaomiMiMo/MiMo-V2-Flash", "mimo_v2_flash", ""),
    ("openbmb/MiniCPM5-2B", "llama", ""),
    ("openbmb/MiniCPM-V-4.6", "minicpmv4_6", "minicpmv"),
    ("openbmb/MiniCPM-V-4.7-35B-A3B", "minicpmv4_7", "minicpmv")])
def test_a_model_that_answers_directly_does_not_lose_its_answer(
        model_id, model_type, vllm):
    """vLLM's qwen3 parser takes a text without a closing tag for a thought, so
    the answer would be empty. SGLang looks in the chat template whether a model
    thinks unasked, and its own page for MiniCPM5-2B names the parser."""
    recipe, _ = match_recipe(model_id, model_type)
    assert resolve_parsers(recipe, "vllm", model_id, model_type)[1] == vllm
    assert resolve_parsers(recipe, "sglang", model_id, model_type)[1] == "qwen3"


def test_no_family_hides_another_one():
    """A type stands in two recipes only when the first asks for a name as well,
    and each alias leads to a recipe that has it."""
    for i, recipe in enumerate(RECIPES):
        for later in RECIPES[i + 1:]:
            shared = set(recipe.model_types) & set(later.model_types)
            assert not shared or recipe.require_markers, (recipe.family, later.family)
    for recipe in RECIPES:
        for alias in recipe.name_aliases:
            asked = next((m for m in recipe.require_markers if m not in alias
                          and alias not in recipe.require_markers), "")
            found, _ = match_recipe(f"someone/{alias}-{asked or 'x'}", None)
            assert alias in found.name_aliases, (alias, found.family)


@pytest.mark.parametrize("model_id, model_type", [
    ("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "nemotron_h"),
    ("ibm-granite/granite-3.0-8b-instruct", "granite"),
    ("inclusionAI/Ling-2.6-1T", "bailing_hybrid"),
    ("baidu/ERNIE-4.5-21B-A3B-PT", "ernie4_5_moe")])
def test_an_older_model_of_the_same_type_is_not_taken_for_the_new_one(
        model_id, model_type):
    assert match_recipe(model_id, model_type) == (FALLBACK_RECIPE, "fallback")


@pytest.mark.parametrize("model_id, family", [
    ("someone/Qwen3.6-27B-AWQ", "qwen3.5"), ("someone/GLM-4.7-FP8", "glm-5"),
    ("someone/DeepSeek-V3.1", "deepseek_v3.1"), ("someone/DeepSeek-V3", "deepseek"),
    ("someone/Kimi-K2.6", "kimi_k2.5"), ("someone/Qwen3-8B", "qwen3"),
    ("someone/Inkling-2-Mini-FP8", "inkling2"), ("someone/Inkling-FP8", "inkling"),
    ("someone/GLM-4.5-Air-FP8", "glm"), ("ornith-ai/Ornith-1.5-9B", "qwen3.5"),
    ("someone/DeepSeek-R1-Distill-Qwen-32B-AWQ", "qwen2.5")])
def test_the_name_decides_when_the_type_could_not_be_read(model_id, family):
    assert match_recipe(model_id, None)[0].family == family


def test_glm_4_5_thinks_also_when_only_its_name_is_known():
    recipe, _ = match_recipe("someone/GLM-4.5-Air-FP8", None)
    assert resolve_parsers(recipe, "vllm", "someone/GLM-4.5-Air-FP8",
                           None) == ("glm45", "glm45")


def test_thinking_variants_switch_reasoning_on():
    r, _ = match_recipe("deepseek-ai/DeepSeek-R1", "deepseek_v3")
    assert resolve_parsers(r, "vllm", "deepseek-ai/DeepSeek-R1",
                           "deepseek_v3") == ("deepseek_v3", "deepseek_r1")
    r, _ = match_recipe("moonshotai/Kimi-K2-Thinking", "kimi_k2")
    assert resolve_parsers(r, "vllm", "moonshotai/Kimi-K2-Thinking",
                           "kimi_k2")[1] == "kimi_k2"
    # Qwen3 "Instruct-2507" is the non-thinking line.
    r, _ = match_recipe("Qwen/Qwen3-8B-Instruct-2507", "qwen3")
    assert resolve_parsers(r, "vllm", "Qwen/Qwen3-8B-Instruct-2507",
                           "qwen3") == ("hermes", "")


def test_a_known_model_type_beats_a_misleading_name():
    # "llama" in the name, mistral in the config: the config wins.
    recipe, _ = match_recipe("someone/llama-flavoured-mistral", "mistral")
    assert recipe.family == "mistral"


def test_unknown_family_is_a_labelled_fallback_with_a_warning():
    m = meta("example-org/mystery-7b")
    recipe, confidence = match_recipe("example-org/mystery-7b",
                                      m["model_type"])
    assert recipe is FALLBACK_RECIPE and confidence == "fallback"
    plan = compile_serving_plan(m, PlanRequest(model_id="example-org/mystery-7b"),
                                [option()])
    assert plan["recipe"]["parser_confidence"] == "fallback"
    assert plan["parameters"]["tool_call_parser"] == "hermes"
    assert any("does not know this model's family" in w and "is a guess" in w
               for w in plan["warnings"])
    assert plan["confidence"] in ("medium", "low")


# =============================================================================
# 4. compile_serving_plan
# =============================================================================


def test_agent_plan_on_one_h100_is_vllm_pinned_and_high_confidence():
    m = meta("Qwen/Qwen3-8B")
    plan = compile_serving_plan(m, PlanRequest(model_id="Qwen/Qwen3-8B"),
                                [option()])
    assert plan["engine"] == "vllm" and plan["template"] == "vllm-serve"
    p = plan["parameters"]
    assert p["max_context"] == 32768 and p["tool_call_parser"] == "hermes"
    assert p["reasoning_parser"] == "qwen3"
    assert p["enable_prefix_caching"] is True
    assert p["revision"] == m["hf_commit_sha"] and plan["revision_pinned"]
    assert plan["verdict"] == "fits" and plan["deployable"] is True
    assert plan["confidence"] == "high"
    assert plan["hourly_cost_usd"] == 3.29


def test_swarm_on_a_supported_moe_prefers_sglang_with_tp_by_heads():
    m = meta("Qwen/Qwen3-30B-A3B")
    eight = option("gpu_8x_h100_sxm5", gpus=8, price=31.92)
    plan = compile_serving_plan(
        m, PlanRequest(model_id="Qwen/Qwen3-30B-A3B", workload="swarm"),
        [eight])
    assert plan["engine"] == "sglang"
    # 32 heads split 8 ways; the 4 KV heads are replicated, one per rank.
    assert plan["parameters"]["tensor_parallel"] == 8
    assert "--dp-size" not in plan["parameters"]["extra_args"]
    assert plan["prefix_caching"] == "aggressive"
    # 28 attention heads do not split 8 ways: tensor-parallel 4, and the
    # other four GPUs become a second data-parallel replica.
    odd = dict(m, num_attention_heads=28)
    plan = compile_serving_plan(
        odd, PlanRequest(model_id="Qwen/Qwen3-30B-A3B", workload="swarm"),
        [eight])
    assert plan["parameters"]["tensor_parallel"] == 4
    assert "--dp-size 2" in plan["parameters"]["extra_args"]


@pytest.mark.parametrize("model_type, workload, engine, warned", [
    ("qwen3_5_moe", "swarm", "sglang", ""),         # was planned on vLLM
    ("gemma4", "swarm", "sglang", ""), ("gemma3", "swarm", "sglang", ""),
    ("kimi_k3", "swarm", "sglang", ""),
    ("olmo3", "swarm", "vllm", "RadixAttention"),
    ("something_new", "swarm", "vllm", "RadixAttention"),
    ("qwen3_5_moe", "agent", "vllm", ""),
    ("hy_v4_flash", "agent", "sglang", "vLLM has no code"),
    ("glm_loop", "agent", "vllm", "neither vLLM nor SGLang")])
def test_the_engine_is_one_that_has_the_model(model_type, workload, engine, warned):
    """The list of what SGLang serves was 18 types long and a year old, and
    nothing said what vLLM does not serve (Phase 380)."""
    got, warnings = select_engine({"model_type": model_type}, PlanRequest(
        model_id="someone/model", workload=workload))
    assert got == engine
    assert (warned in " ".join(warnings)) if warned else not warnings


@pytest.mark.parametrize("model_type, wanted, warned", [
    ("olmo3", "sglang", "SGLang has no code"), ("olmo3", "vllm", ""),
    ("hy_v4_flash", "vllm", "vLLM has no code"), ("hy_v4_flash", "sglang", ""),
    ("hy_v4_vl", "vllm", ""), ("hy_v4_vl", "sglang", "SGLang has no code"),
    ("something_new", "sglang", "not in Manifold's known list"),
    ("something_new", "vllm", "")])
def test_an_engine_that_was_asked_for_is_kept_and_doubts_are_said(
        model_type, wanted, warned):
    got, warnings = select_engine({"model_type": model_type}, PlanRequest(
        model_id="someone/model", engine_preference=wanted))
    assert got == wanted
    assert (warned in " ".join(warnings)) if warned else not warnings


def test_what_an_engine_lacks_is_a_type_that_a_recipe_has():
    """A type that leaves the table must leave this list as well."""
    known = {kind for recipe in RECIPES for kind in recipe.model_types}
    for engine, types in NOT_IN_ENGINE.items():
        assert types <= known, engine


def test_gguf_compiles_to_llamacpp():
    m = meta("bartowski/Qwen_Qwen3-8B-GGUF")
    a10 = option("gpu_1x_a10", vram=24.0, arch="ampere", price=1.29)
    plan = compile_serving_plan(
        m, PlanRequest(model_id="bartowski/Qwen_Qwen3-8B-GGUF",
                       workload="chat"), [a10])
    assert plan["engine"] == "llamacpp"
    assert plan["template"] == "llamacpp-serve"
    p = plan["parameters"]
    assert p["model"] == "bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M"
    assert p["ctx_size"] == p["parallel"] * plan["hardware"]["context"]
    assert p["n_gpu_layers"] == 999
    assert plan["revision_pinned"] is False
    assert any("not a pin" in w for w in plan["warnings"])


def test_lora_is_planned_on_vllm():
    m = meta("Qwen/Qwen3-8B")
    plan = compile_serving_plan(
        m, PlanRequest(model_id="Qwen/Qwen3-8B", enable_lora=True),
        [option()])
    assert plan["parameters"]["enable_lora"] is True


def test_existing_instances_that_fit_rank_first():
    m = meta("Qwen/Qwen3-8B")
    existing = option("gpu_1x_h100_sxm5", kind="existing", price=4.29,
                      instance_id="i-mine", port=8081)
    cheaper_launch = option("gpu_1x_h100_pcie", price=3.29)
    plan = compile_serving_plan(m, PlanRequest(model_id="Qwen/Qwen3-8B"),
                                [cheaper_launch, existing])
    assert plan["hardware"]["instance_id"] == "i-mine"
    assert plan["parameters"]["port"] == 8081
    assert plan["candidates"][0]["kind"] == "existing"


def test_full_context_beats_a_cheaper_machine_that_must_cut_it():
    m = meta("Qwen/Qwen3-8B")
    a10 = option("gpu_1x_a10", vram=24.0, arch="ampere", price=1.29)
    h100 = option("gpu_1x_h100_pcie", price=3.29)
    plan = compile_serving_plan(m, PlanRequest(model_id="Qwen/Qwen3-8B"),
                                [a10, h100])
    assert plan["hardware"]["instance_type"] == "gpu_1x_h100_pcie"
    assert plan["parameters"]["max_context"] == 32768
    a10_fit = next(c for c in plan["candidates"]
                   if c["instance_type"] == "gpu_1x_a10")
    assert a10_fit["context_lowered_from"] == 32768
    assert any(w.startswith("gpu_1x_a10 ($1.29/hr) is cheaper and just fits: "
                            "the model can then read ")
               and w.endswith(" tokens at once and not 32,768") for w in plan["warnings"])
    # Named in a warning, so shown even past the top-N cut.
    many = [option(f"gpu_1x_h100_{i}", price=3.0 + i / 100)
            for i in range(14)]
    crowded = compile_serving_plan(
        m, PlanRequest(model_id="Qwen/Qwen3-8B"), many + [a10])
    assert any(c["instance_type"] == "gpu_1x_a10"
               for c in crowded["candidates"])
    # Chosen explicitly, the A10 serves at the context it can hold.
    only = compile_serving_plan(m, PlanRequest(model_id="Qwen/Qwen3-8B"),
                                [a10], require_fit=False)
    assert only["parameters"]["max_context"] < 32768
    assert any("tokens at once and not 32,768, to fit gpu_1x_a10" in w
               for w in only["warnings"])


def test_a_type_with_no_capacity_or_blocked_by_policy_is_never_chosen():
    m = meta("Qwen/Qwen3-8B")
    req = PlanRequest(model_id="Qwen/Qwen3-8B")
    none = compile_serving_plan(m, req, [option(capacity="none")])
    assert none["deployable"] is False and none["hardware"] is None
    assert any("capacity" in w for w in none["warnings"])
    blocked = compile_serving_plan(
        m, req, [option(blocked="policy refuses it: not allowed")])
    assert blocked["deployable"] is False
    assert any("policy refuses" in w for w in blocked["warnings"])


def test_a_model_no_single_machine_fits_says_so():
    m = meta("deepseek-ai/DeepSeek-V3")
    plan = compile_serving_plan(
        m, PlanRequest(model_id="deepseek-ai/DeepSeek-V3"),
        [option("gpu_1x_a10", vram=24.0, arch="ampere", price=1.29)])
    assert plan["deployable"] is False and plan["verdict"] == "no"


def repo(model_type, *, files=(), tokenizer=None, tokenizer_status=200, page=None, **config):
    """The metadata of a repo with these further files, and what was asked."""
    fetch = FakeFetch({
        "/api/models/": (200, {"sha": "a" * 40, "config": page or {}, "siblings": [
            {"rfilename": name} for name in ("config.json", *files)]}),
        "tokenizer_config.json": (tokenizer_status, tokenizer),
        "/config.json": (200, {"model_type": model_type, **config})})
    m = asyncio.run(ModelInspector(fetch=fetch).inspect("someone/model"))
    return m, sum("tokenizer_config.json" in url for url, _ in fetch.calls)


OWN_TOKENIZER = {"auto_map": {"AutoTokenizer": ["tokenization_x.XTokenizer", None]}}
OWN_CONFIG = {"auto_map": {"AutoConfig": "configuration_x.XConfig"}}


def code_in_the_plan(m, engine="vllm", name="someone/model", allow=False):
    plan = compile_serving_plan(
        m, PlanRequest(model_id=name, engine_preference=engine, allow_remote_code=allow),
        [option("gpu_8x_b200_sxm6", gpus=8, vram=180.0, arch="blackwell", price=53.52)])
    return plan["requires_remote_code"], [
        w for w in plan["warnings"] if "remote_code" in w]


@pytest.mark.parametrize("model_type, code, needs", [
    ("qwen4_moe", {"files": ["tokenization_x.py"], "tokenizer": OWN_TOKENIZER}, True),
    ("mimo_v2", OWN_CONFIG, True),
    ("NemotronH_Nano_VL_V2", OWN_CONFIG, True),
    # Kimi K2.5 to K2.7: transformers has a class for its config and its tokenizer.
    ("kimi_k25", OWN_CONFIG, False),
    ("minimax_m3_vl", OWN_CONFIG, False),
    # A copy that was made without the code does not need it.
    ("qwen4_moe", {}, False),
    ("qwen3", {}, False),
])
def test_who_needs_the_code_from_the_repo(model_type, code, needs):
    """Phase 384. Kimi K2.5 to K2.7 could not be deployed although they start
    without it, and Qwen4 was deployed and stopped at once."""
    m, _ = repo(model_type, **code)
    required, said = code_in_the_plan(m)
    assert required is needs and len(said) == needs
    assert code_in_the_plan(m, allow=True) == (needs, [])


def test_code_that_we_know_nothing_about_is_said_to_be_unknown():
    # HuggingFaceBio/Carbon-3B is a Llama with a tokenizer of its own.
    for m, _ in (repo("something_new", **OWN_CONFIG),
                 repo("llama", files=["tokenizer.py"], tokenizer=OWN_TOKENIZER)):
        assert m["custom_code"] is True
        required, said = code_in_the_plan(m)
        assert required is None and "does not know whether" in said[0]
    m, _ = repo("kimi_linear", files=["x.py"], tokenizer=OWN_TOKENIZER, **OWN_CONFIG)
    assert m["custom_tokenizer"] is True and code_in_the_plan(m) == (False, [])


def test_a_copy_of_kimi_k2_that_says_deepseek_needs_the_code_too():
    m, _ = repo("deepseek_v3", files=["tokenization_kimi.py"], tokenizer=OWN_TOKENIZER)
    assert code_in_the_plan(m, name="nvidia/Kimi-K2-Thinking-NVFP4")[0] is True
    m, _ = repo("deepseek_v3", **OWN_CONFIG)
    assert code_in_the_plan(m, name="deepseek-ai/DeepSeek-V3")[0] is False


def test_the_tokenizer_is_looked_at_only_where_the_repo_has_python():
    assert repo("qwen3")[1] == 0
    assert repo("qwen3", files=["other/x.py"])[1] == 0
    m, asked = repo("qwen3", files=["x.py"], tokenizer={})
    assert asked == 1 and m["custom_code"] is False
    assert repo("qwen4_moe", files=["x.py"], tokenizer_status=404)[0]["custom_code"] is False


def test_a_tokenizer_that_could_not_be_read_is_unknown_and_not_harmless():
    m, _ = repo("qwen4_moe", files=["x.py"], tokenizer_status=503)
    assert m["custom_code"] is None
    assert code_in_the_plan(m)[0] is True


SHOWS = "{% if tools %}{% for tool in tools %}{{ tool | tojson }}{% endfor %}{% endif %}"
# Phi-4-mini looks for them in a message, where no client puts them, and DeepSeek R1
# only knows the calls that were made.
HIDES = ("{# the tools of a request #}Your tools: {% if 'tools' in message and "
         "message.tools %}{{ message['tools'] }}{% endif %}{{ '}} tools' }}"
         "{% for tool in message['tool_calls'] %}{{ tool }}{% endfor %}")


@pytest.mark.parametrize("page, shown", [
    ({"chat_template_jinja": SHOWS}, True),
    ({"chat_template_jinja": "{%- set tools = none if x else tools -%}"}, True),
    ({"tokenizer_config": {"chat_template": HIDES}}, False),
    ({"tokenizer_config": {"chat_template": HIDES + SHOWS}}, True),
    # The file is the one that counts when a repo has both.
    ({"tokenizer_config": {"chat_template": SHOWS}, "chat_template_jinja": HIDES}, False),
    # Command R has one template for tools and one for the rest.
    ({"tokenizer_config": {"chat_template": [
        {"name": "default", "template": HIDES}, {"name": "tool_use", "template": SHOWS}]}},
     True),
    ({"tokenizer_config": {"chat_template": "{% if 'broken"}}, False),
    ({"tokenizer_config": {}}, None), ({}, None),
])
def test_whether_a_chat_template_shows_the_tools(page, shown):
    m, asked = repo("qwen2", page=page)
    assert m["template_shows_tools"] is shown
    assert asked == 0                           # it comes with the model's page


def test_a_model_that_never_sees_the_tools_is_named_before_it_is_paid_for():
    """DeepSeek-R1-Distill-Qwen-32B was planned like a Qwen2.5, for agents and with
    its parser. Nobody ever told the model that there are tools (Phase 388)."""
    def told(model_type, engine="vllm", workload="agent", page=None, name="someone/model"):
        m, _ = repo(model_type, page=page or {"chat_template_jinja": HIDES})
        plan = compile_serving_plan(
            m, PlanRequest(model_id=name, engine_preference=engine, workload=workload),
            [option()])
        return plan["recipe"]["sees_tools"], sum(
            "never sees the tools" in w for w in plan["warnings"])

    assert told("qwen2") == told("qwen2", "sglang") == told("phi3") == (False, 1)
    assert told("qwen2", workload="chat") == (False, 0)
    assert told("qwen2", page={"chat_template_jinja": SHOWS}) == (True, 0)
    # The engine writes these prompts itself, whatever the template says.
    assert told("deepseek_v32") == told("mistral") == (None, 0)
    gguf = {**meta("bartowski/Qwen_Qwen3-8B-GGUF"), "template_shows_tools": False}
    plan = compile_serving_plan(gguf, PlanRequest(model_id="someone/x-GGUF"), [option()])
    assert (plan["engine"], plan["recipe"]["sees_tools"]) == ("llamacpp", None)


# How the templates of real models write a call, or tell the model to write one.
WRITES = {
    # Hermes 3, and SmolLM3, which only has the example for the model
    "hermes": """'<tool_call>\\n{"name": "' + tool_call.name + '", "arguments": '""",
    "hermes ": r'''"XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args>}"''',
    "qwen3_coder": r"'<tool_call>\n<function=' + tool_call.name + '>\n<parameter='",
    "glm": "'<tool_call>' + tc.name }}{% for k in args %}<arg_key>{{ k }}</arg_key><arg_value>",
    "kimi_k2": "<|tool_calls_section_begin|><|tool_call_begin|>{{ tool_call['id'] }}",
    "minicpm5": """'<function name="' ~ name ~ '">' }}<param name="{{ k }}">""",
    "mistral": "[TOOL_CALLS]{{ name }}[ARGS]{{ arguments }}",
    "lfm2": "<|tool_call_start|>[{{ name }}(",
    "gemma4": "'<|tool_call>call:' + function['name'] + '{'",
    "hy_v3": "'<tool_call>' + name + '<tool_sep>'  <arg_key> <arg_value>",
    "granite": "respond only with <|tool_call|> followed by a JSON list of tools used",
    "xlam": r"""'format:\n<tool_call>\n[\n  {"name": "function_name", "arguments": {}}'""",
    "nemotron": """'<TOOLCALL>[' }}{{ '{"name": "' + call.name""",
    "harmony": """"<|start|>assistant to=" }}{{ "functions." + name + "<|channel|>commentary \"""",
    "": "{# <tool_call><function= and <parameter= #}{{ message['content'] }}",
}


def planned(writes, model_type="mystery", engine="vllm", name="someone/model", workload="agent"):
    m, asked = repo(model_type, page={"chat_template_jinja": SHOWS + "{{ " + writes})
    assert asked == 0
    plan = compile_serving_plan(
        m, PlanRequest(model_id=name, engine_preference=engine, workload=workload), [option()])
    assert plan["engine"] == engine
    assert plan["parameters"]["tool_call_parser"] == plan["recipe"]["tool_call_parser"]
    return m["template_call_form"], plan["recipe"]["tool_call_parser"], \
        plan["recipe"]["parser_confidence"], [w for w in plan["warnings"] if "tool" in w]


@pytest.mark.parametrize("form, vllm, sglang", [
    ("hermes", "hermes", "hermes"), ("hermes ", "hermes", "hermes"),
    ("qwen3_coder", "qwen3_coder", "auto"), ("glm", "glm47", "auto"),
    ("kimi_k2", "kimi_k2", "auto"), ("minicpm5", "minicpm5", "auto"),
    ("mistral", "mistral", "mistral"), ("lfm2", "lfm2", "auto"),
    ("gemma4", "gemma4", "auto"), ("hy_v3", "hy_v3", "auto"),
    ("granite", "granite", None), ("xlam", "xlam", "hermes"),
    ("nemotron", None, None), ("harmony", None, "auto")])
def test_a_model_of_an_unknown_family_gets_the_parser_of_its_template(form, vllm, sglang):
    """Each of them was given vLLM's hermes parser as a guess. With any other form
    every call arrives as plain text (Phase 391)."""
    for engine, parser in (("vllm", vllm), ("sglang", sglang)):
        read, chosen, how, said = planned(WRITES[form], engine=engine)
        assert read == form.strip()
        if parser:
            assert (chosen, how) == (parser, "template")
            assert len(said) == 1 and "was read from its chat template" in said[0]
        else:
            assert how == "none"
            assert len(said) == 1 and "has no parser for the form" in said[0]


def test_without_a_template_or_a_form_we_know_the_guess_stays_a_guess():
    assert planned(WRITES[""])[:3] == (None, "hermes", "fallback")
    m = meta("example-org/mystery-7b")
    assert m["template_call_form"] is None


def test_a_fine_tune_that_writes_other_calls_than_its_family():
    """Hermes 3 is a llama by its config and was given Llama's parser."""
    assert planned(WRITES["hermes"], "llama")[1:] == ("hermes", "template", [])
    assert planned(WRITES["xlam"], "llama", "sglang")[1:3] == ("hermes", "template")
    assert planned(WRITES["hermes"], "qwen3_5_moe")[1:3] == ("hermes", "template")
    assert planned(WRITES["nemotron"], "llama")[2] == "none"
    # The person only chats with it.
    assert planned(WRITES["nemotron"], "llama", workload="chat")[3] == []


@pytest.mark.parametrize("model_type, writes, parser", [
    ("qwen3", "hermes", "hermes"), ("qwen3_5_moe", "qwen3_coder", "qwen3_coder"),
    ("glm4_moe", "glm", "glm45"), ("llama", "", "llama3_json"),
    # Families with a parser of their own, which look like another one's.
    ("step3p5", "qwen3_coder", "step3p5"), ("granitemoehybrid", "hermes", "granite4"),
    ("ricursive", "hermes", "ripple"), ("laguna", "glm", "poolside_v1"),
    ("gpt_oss", "harmony", "openai"), ("k2_horizon", "minicpm5", "k2_horizon")])
def test_a_known_family_keeps_its_parser(model_type, writes, parser):
    name = "ibm-granite/granite-4.0-h-micro" if "granite" in model_type else "someone/model"
    assert planned(WRITES[writes], model_type, name=name)[1:3] == (parser, "known")


def test_llama_cpp_goes_by_the_template_itself():
    gguf = {**meta("bartowski/Qwen_Qwen3-8B-GGUF"), "template_call_form": "nemotron"}
    plan = compile_serving_plan(gguf, PlanRequest(model_id="someone/x-GGUF"), [option()])
    assert plan["engine"] == "llamacpp" and plan["recipe"]["tool_call_parser"] == ""
    assert not any("tool calls" in w for w in plan["warnings"])


@pytest.mark.parametrize("model_id, model_type, vllm", [
    ("NousResearch/Hermes-3-Llama-3.1-8B", "llama", "hermes"),
    ("NousResearch/Hermes-2-Pro-Mistral-7B", "mistral", "hermes"),
    ("NousResearch/Hermes-4.3-36B", "seed_oss", "hermes"),
    ("Salesforce/Llama-xLAM-2-8b-fc-r", "llama", "xlam"),
    ("Salesforce/xLAM-2-3b-fc-r", "qwen2", "xlam"),
    ("ibm-granite/granite-3.3-8b-instruct", "granite", "granite")])
def test_fine_tunes_with_their_own_calls_are_known_by_name(model_id, model_type, vllm):
    for kind in (model_type, None):         # the Jobs page has only the name
        recipe, known = match_recipe(model_id, kind)
        assert (recipe.vllm_tool_parser, known) == (vllm, "known")
        assert resolve_parsers(recipe, "vllm", model_id, kind) == (vllm, "")


def test_hermes_4_answers_directly_and_keeps_its_answer():
    """It is a qwen3 by its config, whose parser takes an answer without a closing
    tag for a thought."""
    for model_id, kind in (("NousResearch/Hermes-4-14B", "qwen3"),
                           ("NousResearch/Hermes-4-70B", "llama")):
        recipe, _ = match_recipe(model_id, kind)
        assert resolve_parsers(recipe, "vllm", model_id, kind) == ("hermes", "")


def test_llama_cpp_never_needs_the_code_from_the_repo():
    m = meta("bartowski/Qwen_Qwen3-8B-GGUF")
    m = {**m, "model_type": "kimi_k3", "custom_code": True}
    plan = compile_serving_plan(m, PlanRequest(model_id="someone/Kimi-K3-GGUF"), [
        option("gpu_1x_a10", vram=24.0, arch="ampere", price=1.29)])
    assert plan["engine"] == "llamacpp" and plan["requires_remote_code"] is False


def test_remote_code_models_are_not_deployable_without_the_opt_in():
    m = meta("moonshotai/Kimi-K2-Instruct")
    b200 = option("gpu_8x_b200_sxm6", gpus=8, vram=180.0, arch="blackwell",
                  price=53.52)
    plan = compile_serving_plan(
        m, PlanRequest(model_id="moonshotai/Kimi-K2-Instruct"), [b200])
    assert plan["requires_remote_code"] is True
    assert plan["deployable"] is False
    assert any("allow_remote_code" in w for w in plan["warnings"])


def test_an_explicitly_chosen_machine_may_be_unknown_but_never_no():
    m = meta("Qwen/Qwen3-8B")
    unknown_box = option(kind="existing", instance_id="i-busy", busy=True,
                         busy_note="already running: x")
    req = PlanRequest(model_id="Qwen/Qwen3-8B")
    assert compile_serving_plan(m, req, [unknown_box])["hardware"] is None
    chosen = compile_serving_plan(m, req, [unknown_box], require_fit=False)
    assert chosen["hardware"]["instance_id"] == "i-busy"
    assert chosen["verdict"] == "unknown" and chosen["confidence"] == "low"


def test_metadata_failure_is_reported_not_hidden():
    from app.hf_lookup import empty_metadata
    m = empty_metadata("Qwen/Qwen3-8B", "unavailable", error="network down")
    plan = compile_serving_plan(m, PlanRequest(model_id="Qwen/Qwen3-8B"),
                                [option()])
    assert any("network down" in w for w in plan["warnings"])
    assert plan["confidence"] == "low"


# =============================================================================
# 5. Templates, executed
# =============================================================================


def bootstrap(template, params, *, env=None):
    """Run a python3 bootstrap exactly as the container would, capturing
    the final execvp argv and the environment it set."""
    m = re.match(r"-c '(.*)' \{\{", template.command, re.DOTALL)
    assert m
    coerced = coerce_parameters(template, params)
    values = [str(coerced[p.name]) for p in template.parameters]
    captured = {}
    real_argv, real_execvp = sys.argv, os.execvp
    saved_env = dict(os.environ)
    sys.argv = ["-c"] + values
    os.execvp = lambda f, a: captured.update(
        args=list(a), env=dict(os.environ))
    try:
        exec(compile(m.group(1), template.name, "exec"), {})
    finally:
        sys.argv, os.execvp = real_argv, real_execvp
        os.environ.clear()
        os.environ.update(saved_env)
    return captured


def flag(args, name):
    return args[args.index(name) + 1]


def test_vllm_serve_renders_every_compiler_knob(templates):
    t = templates["vllm-serve"]
    sha = "a" * 40
    got = bootstrap(t, {
        "model_id": "Qwen/Qwen3-30B-A3B", "reasoning_parser": "qwen3",
        "kv_cache_dtype": "fp8", "served_model_name": "qwen",
        "data_parallel": 2, "enable_expert_parallel": True,
        "tensor_parallel": 4, "revision": sha,
        "extra_args": "--max-num-seqs 8 --gpu-memory-utilization 0.85"})
    a = got["args"]
    assert flag(a, "--reasoning-parser") == "qwen3"
    assert flag(a, "--kv-cache-dtype") == "fp8"
    assert flag(a, "--served-model-name") == "qwen"
    assert flag(a, "--data-parallel-size") == "2"
    assert "--enable-expert-parallel" in a
    assert flag(a, "--revision") == sha
    assert flag(a, "--tokenizer-revision") == sha
    # An extra_args value is glued to its flag, so it can never be read
    # as a bare word (the positional model slot).
    assert "--max-num-seqs=8" in a and "--gpu-memory-utilization=0.85" in a
    assert "--trust-remote-code" not in a
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING" not in got["env"]


def test_vllm_serve_lora_sets_runtime_updating_before_exec(templates):
    t = templates["vllm-serve"]
    got = bootstrap(t, {"model_id": "m/m", "enable_lora": True})
    assert "--enable-lora" in got["args"]
    assert got["env"]["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"


def test_vllm_serve_prefix_caching_can_be_turned_off(templates):
    got = bootstrap(templates["vllm-serve"],
                    {"model_id": "m/m", "enable_prefix_caching": False})
    assert "--no-enable-prefix-caching" in got["args"]


def test_remote_code_flag_only_through_its_own_parameter(templates):
    t = templates["vllm-serve"]
    assert "--trust-remote-code" in bootstrap(
        t, {"model_id": "m/m", "allow_remote_code": True})["args"]
    for name in ("vllm-serve", "sglang-serve"):
        with pytest.raises(ParameterError, match="trust-remote-code"):
            coerce_parameters(templates[name], {
                "model_id": "m/m", "extra_args": "--trust-remote-code"})


@pytest.mark.parametrize("extra", [
    "--max-num-seqs '8",                # unbalanced quote
    "--max-num-seqs 8; rm -rf /",       # a value outside the charset
    "--host 0.0.0.0",                   # not allowlisted
])
def test_extra_args_are_shlex_split_and_allowlisted(templates, extra):
    with pytest.raises(ParameterError):
        coerce_parameters(templates["vllm-serve"],
                          {"model_id": "m/m", "extra_args": extra})


@pytest.mark.parametrize("saved, passed", [
    ("qwen25", "qwen"), ("glm45", "glm"), ("mistral", "mistral")])
def test_a_saved_job_gets_the_parser_name_that_sglang_still_takes(
        templates, saved, passed):
    """SGLang 1.0 removed two names and does not start with them (Phase 221)."""
    got = bootstrap(templates["sglang-serve"],
                    {"model_id": "m/m", "tool_call_parser": saved})
    assert flag(got["args"], "--tool-call-parser") == passed


def test_sglang_serve_has_parity(templates):
    t = templates["sglang-serve"]
    sha = "b" * 40
    got = bootstrap(t, {
        "model_id": "Qwen/Qwen3-8B", "tool_call_parser": "qwen",
        "reasoning_parser": "qwen3", "served_model_name": "q",
        "kv_cache_dtype": "fp8_e4m3", "revision": sha,
        "extra_args": "--dp-size 2 --disable-radix-cache"})
    a = got["args"]
    assert flag(a, "--tool-call-parser") == "qwen"
    assert flag(a, "--reasoning-parser") == "qwen3"
    assert flag(a, "--served-model-name") == "q"
    assert flag(a, "--kv-cache-dtype") == "fp8_e4m3"
    assert flag(a, "--revision") == sha
    assert "--dp-size=2" in a and "--disable-radix-cache" in a
    assert "--trust-remote-code" not in a
    assert t.secret_env == ("HF_TOKEN",)
    assert coerce_parameters(t, {"model_id": "m/m"})["max_context"] == 32768


# -- llamacpp-serve: a /bin/sh script, run under a real shell ----------------


def run_llamacpp(template, params, tmp_path):
    fake = tmp_path / "llama-server"
    fake.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    cmd = render_docker_command(template, coerce_parameters(template, params),
                                filesystem="fs", task_id="t1")
    tokens = shlex.split(cmd)
    rest = tokens[tokens.index(template.image) + 1:]
    assert rest[0] == "-c"
    script = rest[1].replace("/app/llama-server", str(fake))
    proc = subprocess.run(["/bin/sh", "-c", script] + rest[2:],
                          capture_output=True, text=True, timeout=10)
    return proc, cmd


def test_llamacpp_serve_shape(templates):
    t = templates["llamacpp-serve"]
    assert t.entrypoint == "/bin/sh" and t.role == "server"
    assert t.secret_env == ("HF_TOKEN",)
    assert t.image == "ghcr.io/ggml-org/llama.cpp:server-cuda"
    assert "llamacpp-serve" in DEFAULT_MINUTES
    assert DEFAULT_MINUTES["llamacpp-serve"] is None
    cmd = render_docker_command(
        t, coerce_parameters(t, {"model": "a/b:Q4_K_M", "port": 8090}),
        filesystem="fs", task_id="t1")
    assert "-p 127.0.0.1:8090:8090" in cmd       # loopback only


def test_llamacpp_serves_a_hub_quant(templates, tmp_path):
    proc, _ = run_llamacpp(templates["llamacpp-serve"], {
        "model": "bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M", "parallel": 2,
        "ctx_size": 65536, "cache_type": "q8_0"}, tmp_path)
    assert proc.returncode == 0, proc.stderr
    a = proc.stdout.splitlines()
    assert flag(a, "-hf") == "bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M"
    assert flag(a, "--ctx-size") == "65536" and flag(a, "--parallel") == "2"
    assert flag(a, "--n-gpu-layers") == "999"
    assert flag(a, "--cache-type-k") == "q8_0"
    assert flag(a, "--cache-type-v") == "q8_0"
    assert "--jinja" in a and flag(a, "--flash-attn") == "auto"


def test_llamacpp_serves_a_local_gguf(templates, tmp_path):
    proc, _ = run_llamacpp(templates["llamacpp-serve"], {
        "model": "/data/models/qwen3-8b-Q4_K_M.gguf", "alias": "qwen"},
        tmp_path)
    assert proc.returncode == 0, proc.stderr
    a = proc.stdout.splitlines()
    assert flag(a, "-m") == "/data/models/qwen3-8b-Q4_K_M.gguf"
    assert flag(a, "--alias") == "qwen"


@pytest.mark.parametrize("params,needle", [
    ({"model": "/etc/passwd"}, "under /data/models"),
    ({"model": "/data/models/../secrets.gguf"}, ".."),
    ({"model": "not-a-repo"}, "owner/repo"),
    ({"model": "a/b", "cache_type": "f32"}, "cache_type"),
    ({"model": "a/b", "flash_attn": "maybe"}, "flash_attn"),
])
def test_llamacpp_refuses_what_it_cannot_serve_safely(templates, tmp_path,
                                                      params, needle):
    proc, _ = run_llamacpp(templates["llamacpp-serve"], params, tmp_path)
    assert proc.returncode == 64
    assert needle in proc.stderr


def test_turing_and_volta_compile_dtype_half_for_vllm_and_sglang():
    """Field hardening: GPUs with compute capability < 8.0 (RTX 6000, T4, V100)
    have no hardware bfloat16; vLLM and SGLang must receive --dtype half."""
    model = {
        "model_id": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "params_b": 7.62,
        "weights_gb": 15.23,
        "weights_basis": "exact",
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "max_position_embeddings": 32768,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "config_available": True,
    }
    turing = HardwareOption(
        kind="launch", provider="lambda", instance_type="gpu_1x_rtx6000",
        gpus=1, vram_per_gpu_gb=24.0, gpu_arch="turing",
        price_usd_per_hour=0.69, capacity="available",
    )
    ampere = HardwareOption(
        kind="launch", provider="lambda", instance_type="gpu_1x_a6000",
        gpus=1, vram_per_gpu_gb=48.0, gpu_arch="ampere",
        price_usd_per_hour=1.09, capacity="available",
    )
    plan_vllm = compile_serving_plan(
        model, PlanRequest(model_id=model["model_id"], engine_preference="vllm"),
        [turing],
    )
    assert "--dtype half" in plan_vllm["parameters"]["extra_args"]

    plan_sglang = compile_serving_plan(
        model, PlanRequest(model_id=model["model_id"], engine_preference="sglang"),
        [turing],
    )
    assert "--dtype half" in plan_sglang["parameters"]["extra_args"]

    plan_ampere = compile_serving_plan(
        model, PlanRequest(model_id=model["model_id"], engine_preference="vllm"),
        [ampere],
    )
    assert "--dtype half" not in plan_ampere["parameters"]["extra_args"]
