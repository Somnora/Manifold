"""Phase 599: many repos of Mistral have a params.json and no config.json. Nobody read
it: the newest model of Mistral, 60,000 downloads in two weeks, was planned on eight
A100 for 22 dollars an hour as a model of unknown kind, and no vLLM has code for it."""

import pytest

from app.hf_lookup import ModelInspector, parse_model_metadata
from app.mistral_params import as_config
from app.model_compiler import HardwareOption, PlanRequest, compile_serving_plan

MEDIUM = {"dim": 12288, "n_layers": 88, "head_dim": 128, "hidden_dim": 28672, "n_heads": 96,
          "n_kv_heads": 8, "vocab_size": 131072, "max_position_embeddings": 262144,
          "qk_rope_head_dim": None, "kv_lora_rank": None, "moe": None,
          "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_act": "TENSOR"},
          "vision_encoder": {"hidden_size": 1664}}
SMALL_4 = {"dim": 4096, "n_layers": 36, "head_dim": 128, "n_heads": 32, "n_kv_heads": 32,
           "max_position_embeddings": 1048576, "qk_rope_head_dim": 64, "qk_nope_head_dim": 64,
           "kv_lora_rank": 256, "vision_encoder": {"hidden_size": 1024},
           "moe": {"num_experts": 128, "num_experts_per_tok": 4, "num_shared_experts": 1},
           "quantization_config": {"quant_method": "compressed-tensors",
                                   "format": "nvfp4-pack-quantized"}}
NANO_5 = {"dim": 3072, "n_layers": 72, "head_dim": 256, "n_heads": 16, "n_kv_heads": 1,
          "max_position_embeddings": 1048576, "dsa": {"topk": 2048},
          "moe": {"num_experts": 512, "num_experts_per_tok": 10, "num_shared_experts": 1},
          "hybrid_layer_pattern":
              "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
          "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64},
          "quantization": {"qformat_weight": "fp8_e4m3"},
          "converted": {"PackMxfp4RoutedExperts": True}, "vision_encoder": {"hidden_size": 2048}}
H100 = HardwareOption(kind="launch", provider="lambda", instance_type="h100", gpus=1,
                      vram_per_gpu_gb=80, gpu_arch="hopper", price_usd_per_hour=3.29,
                      capacity="available", ram_gb=200)


def looked_up(repo, answers):
    """What Manifold knows of a repo whose files answer like this."""
    asked = []

    async def fetch(url, headers):
        name = url.rsplit("/", 1)[-1]
        asked.append(name)
        if "/api/models/" in url:
            return 200, {"sha": "a" * 40, "siblings": [
                {"rfilename": "params.json"}, {"rfilename": "tekken.json"},
                {"rfilename": "consolidated.safetensors", "size": 63_290_000_000}]}
        return answers.get(name, (404, None))
    return ModelInspector(fetch=fetch)._lookup(repo, ""), asked


@pytest.mark.parametrize("params, theirs", [
    # The same models as Mistral describes them in a config.json, where it has both.
    (MEDIUM, {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"],
              "num_hidden_layers": 88, "num_attention_heads": 96,
              "num_key_value_heads": 8, "hidden_size": 12288, "head_dim": 128,
              "max_position_embeddings": 262144, "quantization_config": {"quant_method": "fp8"}}),
    (SMALL_4, {"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"],
               "num_hidden_layers": 36, "num_attention_heads": 32,
               "num_key_value_heads": 32, "hidden_size": 4096, "head_dim": 128,
               "kv_lora_rank": 256, "qk_rope_head_dim": 64, "num_local_experts": 128,
               "num_experts_per_tok": 4, "max_position_embeddings": 1048576,
               "quantization_config": SMALL_4["quantization_config"]}),
])
def test_both_files_say_the_same_of_a_model(params, theirs):
    ours, config = (parse_model_metadata("mistralai/x", {"siblings": []}, c)
                    for c in (as_config(params), theirs))
    assert {key for key in config if ours[key] != config[key]} == {"architectures"}


async def test_the_newest_mistral_is_known_as_one_that_no_engine_has():
    looking, _ = looked_up("mistralai/NemoChonk-Nano-95B-A7B-Preview",
                           {"params.json": (200, NANO_5)})
    meta, again = await looking
    assert not again and meta["model_type"] == "mistral_large5" and meta["repo_form"] == "model"
    # 8 of its 40 layers keep every token, the others a state; the experts keep nothing.
    assert (meta["kv_layers"]["full"], meta["kv_layers"]["state"]) == (8, 32)
    assert meta["quantization_config"]["method"] == "mxfp4" and meta["weights_gb"] == 63.29
    assert not any("no config.json" in note for note in meta["notes"])
    plan = compile_serving_plan(meta, PlanRequest(model_id=meta["model_id"]), [H100])
    assert "neither vLLM nor SGLang has code for model type 'mistral_large5'" in plan["warnings"][0]
    assert not any("does not know this model's family" in w for w in plan["warnings"])


async def test_a_draft_model_of_mistral_is_not_served_by_itself():
    looking, _ = looked_up("mistralai/Mistral-Medium-3.5-128B-EAGLE",
                           {"params.json": (200, {**MEDIUM, "n_layers": 2})})
    meta, _ = await looking
    plan = compile_serving_plan(meta, PlanRequest(model_id=meta["model_id"]), [H100])
    assert plan["deployable"] is False and "it is a draft model" in plan["warnings"][0]


@pytest.mark.parametrize("answer, again", [((404, None), False), ((429, None), True),
                                           ((503, None), True)])
async def test_a_file_that_cannot_be_read_is_asked_for_again_only_when_that_can_help(answer, again):
    looking, asked = looked_up("mistralai/x", {"params.json": answer})
    meta, soon = await looking
    assert soon is again and meta["model_type"] is None and asked[-1] == "params.json"


def test_llama_cpp_goes_by_the_template_so_nothing_is_a_guess():
    """25 of the 162 models that are downloaded or talked about most said it was."""
    meta = parse_model_metadata("someone/New-9B-GGUF", {
        "siblings": [{"rfilename": "New-9B-Q4_K_M.gguf", "size": 5_000_000_000}],
        "gguf": {"architecture": "qwen35", "total": 9_000_000_000}}, None)
    plan = compile_serving_plan(meta, PlanRequest(model_id=meta["model_id"], workload="agent"),
                                [H100])
    assert plan["engine"] == "llamacpp" and plan["recipe"]["family"] == "unknown"
    assert not any("is a guess" in w for w in plan["warnings"])


def test_speech_is_not_taken_for_a_language_model():
    config = as_config({"dim": 3072, "n_layers": 26, "model_type": "voxtral_tts",
                        "multimodal": {"audio_model_args": {}}})
    assert config["model_type"] == "voxtral_tts" and config["architectures"] is None
