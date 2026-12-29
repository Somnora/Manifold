"""How much memory a conversation takes with a GGUF model (Phase 395).

GGUF repos hold no config.json, so the plan guessed the cache from the number of
parameters. The config of the model that the repo was made from says it, and
llama.cpp keeps each kind of layer in its own way. What it reserves stands here as
the real `llama-fit-params` (1.1.1) printed it, for the real models named beside it
and two conversations of 32,768 tokens.
"""

import pytest

from app.hf_lookup import ModelInspector, parse_model_metadata
from app.model_compiler import LLAMACPP_LAYERED, PlanRequest, compile_serving_plan, layered_kv_need
from tests.test_model_compiler import FakeFetch, option


def linear(heads):
    return {"linear_num_value_heads": heads, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "full_attention_interval": 4}


def windows(full, windowed, size):
    return {"layer_types": ["full_attention"] * full + ["sliding_attention"] * windowed,
            "sliding_window": size}


QWEN38 = {"model_type": "qwen3_5_text", "num_hidden_layers": 64, "num_attention_heads": 24,
          "num_key_value_heads": 4, "head_dim": 256, **linear(48)}
QWEN4 = {"model_type": "qwen4_moe_text", "num_hidden_layers": 40, "num_attention_heads": 16,
         "num_key_value_heads": 2, "head_dim": 256, "indexer_head_dim": 128,
         "indexer_kv_heads": 1, "indexer_compress_ratio": 4, **linear(32)}
GEMMA4 = {"model_type": "gemma4_text", "num_hidden_layers": 60, "num_attention_heads": 32,
          "num_key_value_heads": 16, "head_dim": 256, "num_global_key_value_heads": 4,
          "global_head_dim": 512, **windows(10, 50, 1024)}
MUSE = {"model_type": "muse_glimmer_text", "num_hidden_layers": 52, "num_attention_heads": 32,
        "num_key_value_heads": 2, "head_dim": 128, **windows(13, 39, 2048)}
GPT_OSS = {"model_type": "gpt_oss", "num_hidden_layers": 24, "num_attention_heads": 64,
           "num_key_value_heads": 8, "head_dim": 64, **windows(12, 12, 128)}
GRANITE = {"model_type": "granitemoehybrid", "num_hidden_layers": 40, "num_attention_heads": 32,
           "num_key_value_heads": 8, "hidden_size": 4096, "mamba_n_heads": 128,
           "mamba_d_head": 64, "mamba_d_state": 128, "mamba_n_groups": 1, "mamba_d_conv": 4,
           "layer_types": ["mamba"] * 36 + ["attention"] * 4}
NEMOTRON = {"model_type": "nemotron_h", "num_hidden_layers": 52, "num_attention_heads": 32,
            "num_key_value_heads": 2, "head_dim": 128, "mamba_num_heads": 64,
            "mamba_head_dim": 64, "ssm_state_size": 128, "n_groups": 8, "conv_kernel": 4,
            "layer_types": ["mamba"] * 23 + ["moe"] * 23 + ["attention"] * 6}

REAL = [                                                     # MiB, and in full
    ("qwen35", QWEN38, 4395), ("qwen4exp", QWEN4, 1726),     # 16384, 5120
    ("gemma4", GEMMA4, 7520), ("muse-glimmer", MUSE, 1027),  # 61440, 3328
    ("gpt-oss", GPT_OSS, 1572), ("granitehybrid", GRANITE, 1318),
    ("nemotron_h_moe", NEMOTRON, 479)]


def api(architecture, gb=17.0, tags=("gguf", "base_model:org/m", "base_model:quantized:org/m")):
    return {"siblings": [{"rfilename": "m-Q4_K_M.gguf", "size": round(gb * 1e9)}],
            "tags": list(tags), "gguf": {"architecture": architecture, "context_length": 131_072,
                                         "total": 27_000_000_000}}


def model(architecture, config, **more):
    return parse_model_metadata("org/m-GGUF", api(architecture, **more), None,
                                made_from=("org/m", config))


def reserved_mib(meta, engine="llamacpp", dtype="f16"):
    found = layered_kv_need(meta, dtype, engine, tensor_parallel=2, pipeline_parallel=1,
                            gpu_vram_gb=24.0)
    return found and 2 * found[0].bytes_for(32_768) / 2**20


@pytest.mark.parametrize("architecture, config, mib", REAL, ids=[r[0] for r in REAL])
def test_the_count_is_what_the_real_llama_cpp_reserves(architecture, config, mib):
    assert reserved_mib(model(architecture, config)) == pytest.approx(mib, rel=0.01)


def test_a_shorter_cache_type_leaves_the_states_as_they_are():
    whole, half = (reserved_mib(model("qwen35", QWEN38), dtype=d) for d in ("f16", "q8_0"))
    assert whole == pytest.approx(4096 + 288) and half == pytest.approx(4096 * 17 / 32 + 288)


def test_a_kind_that_was_not_looked_up_is_counted_in_full():
    assert "inkling2_loop" not in LLAMACPP_LAYERED
    assert reserved_mib(model("inkling2_loop", GEMMA4)) is None
    assert reserved_mib(parse_model_metadata("org/m", {}, GEMMA4)) is None      # no GGUF


def plan(meta, **asked):
    return compile_serving_plan(meta, PlanRequest(model_id="org/m-GGUF", workload="chat", **asked), [
        option("gpu_1x_a10", vram=24.0, price=1.29), option("gpu_1x_a100", vram=40.0, price=1.99)])


def test_a_model_goes_on_the_smaller_machine_that_holds_it():
    """Qwen3.8 27B with Q4_K_M is the plan that this changes most often."""
    guessed = parse_model_metadata("org/m-GGUF", api("qwen35", gb=17.5), None)
    known = model("qwen35", QWEN38, gb=17.5)
    assert plan(guessed)["hardware"]["instance_type"] == "gpu_1x_a100"
    got = plan(known)
    assert got["hardware"]["instance_type"] == "gpu_1x_a10"
    assert got["candidates"][0]["memory"]["kv_basis"] == "exact"


# -- the config of the model that it was made from ---------------------------

def test_only_the_shape_is_taken_from_it():
    config = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
              "auto_map": {"AutoModel": "x.Y"}, "torch_dtype": "bfloat16",
              "quantization_config": {"quant_method": "fp8"},
              "text_config": {**QWEN38, "max_position_embeddings": 262_144, "dtype": "bfloat16",
                              "quantization_config": {"quant_method": "fp8"}}}
    meta = model("qwen35", config)
    assert (meta["num_hidden_layers"], meta["model_type"]) == (64, "qwen3_5")
    assert meta["gguf_architecture"] == "qwen35"
    assert meta["max_position_embeddings"] == 131_072           # the file's own
    assert (meta["quantization_config"], meta["torch_dtype"]) == (None, None)
    assert meta["custom_code"] is None and meta["config_available"] is False
    assert any("read from the config.json of org/m," in note for note in meta["notes"])


def routes(tags=("base_model:quantized:org/m",), config=(200, QWEN38), own=(404, None)):
    return FakeFetch({"/api/models/org/m-GGUF": (200, api("qwen35", tags=tags)),
                      "org/m-GGUF/resolve": own, "org/m/resolve/main/config.json": config})


async def test_a_gguf_repo_is_read_with_the_config_of_its_model():
    fetch = routes()
    meta = await ModelInspector(fetch=fetch).inspect("org/m-GGUF:Q4_K_M", "secret")
    assert meta["num_hidden_layers"] == 64 and meta["refused"] is None
    assert len(fetch.calls) == 3


@pytest.mark.parametrize("tags", [
    (), ("base_model:org/m",), ("base_model:finetune:org/m",),
    ("base_model:quantized:org/m", "base_model:quantized:org/other"),
    ("base_model:quantized:../../x",), ("base_model:quantized:org/m?x=1",)])
async def test_nothing_is_asked_without_one_model_that_it_was_made_from(tags):
    fetch = routes(tags)
    meta = await ModelInspector(fetch=fetch).inspect("org/m-GGUF")
    assert meta["num_hidden_layers"] is None and len(fetch.calls) == 2


@pytest.mark.parametrize("answer, again", [
    ((401, None), False), ((403, None), False), ((404, None), False), ((200, "text"), False),
    ((429, None), True), ((503, None), True), (OSError("gone"), True)])
async def test_a_config_that_cannot_be_read_leaves_the_layers_unknown(answer, again):
    """The original can ask for a license while its copy does not: no refusal."""
    now = [0.0]
    fetch = routes(config=answer)
    inspector = ModelInspector(fetch=fetch, clock=lambda: now[0])
    meta = await inspector.inspect("org/m-GGUF")
    assert (meta["num_hidden_layers"], meta["refused"], meta["reachable"]) == (None, None, True)
    now[0] = 61.0
    await inspector.inspect("org/m-GGUF")
    assert len(fetch.calls) == (6 if again else 3)


async def test_a_repo_with_its_own_config_is_read_with_that():
    fetch = routes(own=(200, {**QWEN38, "num_hidden_layers": 8}))
    meta = await ModelInspector(fetch=fetch).inspect("org/m-GGUF")
    assert meta["num_hidden_layers"] == 8 and len(fetch.calls) == 2
