"""A model that a server starts and then reads wrongly (Phase 667).

Muse Glimmer 1.5 calls itself what 1.0 did, so vLLM and SGLang start it. One key in
its config says that it counts the places in a picture the other way round, and their
newest releases pass over that key. Nothing failed: the answers were about another
picture."""

import pytest

from app.hf_lookup import parse_model_metadata
from app.model_catalog import presets
from app.model_compiler import PlanRequest, compile_serving_plan

from tests.test_model_compiler_premerge import option

MUSE = "meta-models/Muse-Glimmer-1.5-30B"
CONFIG = {
    "architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
    "text_config": {"hidden_size": 6656, "num_hidden_layers": 52, "num_attention_heads": 32,
                    "num_key_value_heads": 2, "head_dim": 128, "sliding_window": 2048,
                    "max_position_embeddings": 1048576},
    "vision_config": {"patch_size": 14, "use_ij_pos_encoding": True}}


def plan(config: dict, engine: str = "auto") -> dict:
    facts = {"id": MUSE, "gated": False,
             "siblings": [{"rfilename": "model.safetensors", "size": 20 * 10**9}],
             "safetensors": {"parameters": {"BF16": 29_776_626_688}, "total": 29_776_626_688}}
    return compile_serving_plan(
        parse_model_metadata(MUSE, facts, config),
        PlanRequest(model_id=MUSE, engine_preference=engine), [option()])


@pytest.mark.parametrize("engine, name", [
    ("auto", "vLLM 0.36.0"), ("vllm", "vLLM 0.36.0"), ("sglang", "SGLang 1.0.1")])
def test_the_plan_says_that_its_pictures_are_misread(engine, name):
    made = plan(CONFIG, engine)
    assert made["deployable"]                       # it writes text, so it may be rented for
    told = [w for w in made["warnings"] if "reads the pictures of this model wrongly" in w]
    assert len(told) == 1 and told[0].startswith(name) and "llama.cpp" in told[0]


@pytest.mark.parametrize("vision", [
    {"patch_size": 14}, {"patch_size": 14, "use_ij_pos_encoding": False}, None])
def test_the_one_before_it_is_read_as_it_should_be(vision):
    made = plan({**CONFIG, "vision_config": vision})
    assert made["deployable"] and not any("pictures" in w for w in made["warnings"])


@pytest.mark.parametrize("engine, name", [("auto", "vLLM"), ("sglang", "SGLang")])
def test_metas_own_four_bit_files_are_refused_before_a_machine_is_rented(engine, name):
    """Neither has a word for their form, and both end at the start with "Unknown
    quantization method". The plan said that it had not checked, and rented."""
    made = plan({**CONFIG, "quantization_config": {
        "quant_method": "fractional_q4", "format": "packed", "bits": 4}}, engine)
    assert made["deployable"] is False
    assert f"Meta's own that {name} has no code for" in made["warnings"][0]
    assert not any("pictures" in w for w in made["warnings"])   # nobody gets that far


def test_metas_nvfp4_files_are_refused_for_vllm_as_long_as_it_cannot_load_them():
    """vLLM 0.36.0 makes the embedding and the picture part without their scales, and
    ends with "There is no module or parameter named". SGLang 1.0.1 has them."""
    packed = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {
        "model.language_model.embed_tokens": {"quant_algo": "W4A16_NVFP4"},
        "lm_head": {"quant_algo": "W4A16_NVFP4"}}}
    made = plan({**CONFIG, "quantization_config": packed})
    assert made["deployable"] is False and "vLLM 0.36.0 has no place" in made["warnings"][0]
    assert plan({**CONFIG, "quantization_config": packed}, "sglang")["deployable"]
    # Files that leave the embedding as it was are not meant, nor is another model.
    del packed["quantized_layers"]["model.language_model.embed_tokens"]
    assert plan({**CONFIG, "quantization_config": packed})["deployable"]


def test_the_shelf_has_the_files_that_are_read_right():
    (muse,) = [p for p in presets("llamacpp") if "Muse" in p["label"]]
    assert muse["model_id"] == f"{MUSE}-GGUF:Q4_K"
    # Not among vLLM's, where its pictures would be misread.
    assert not any("Muse" in p["label"] for p in presets("vllm") + presets("sglang"))
