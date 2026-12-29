"""Phase 382: part of a model can stay in the machine's ordinary memory.

Qwen4, Qwen3.8-Flash-Next, Hy4-flash and DeepSeek V4.1 look up what usually
follows two or three tokens in tables that are up to a third of the model. vLLM
leaves them in ordinary memory. They were counted on the GPU, so Qwen4-35B-A3B
was planned on 80 GB where vLLM's own recipe names 48. The configs and the
counts are the ones on HuggingFace of 2026-12-28.
"""

import pytest

from app.hf_lookup import parse_model_metadata
from app.model_compiler import PlanRequest, compile_serving_plan
from tests.test_model_compiler import option
from tests.test_model_deploy import deploy_client

QWEN4 = {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"],
         "text_config": {
             "num_hidden_layers": 40, "num_attention_heads": 16,
             "num_key_value_heads": 2, "head_dim": 256, "hidden_size": 2048,
             "max_position_embeddings": 1048576, "full_attention_interval": 4,
             "linear_num_value_heads": 32, "linear_key_head_dim": 128,
             "linear_value_head_dim": 128, "ngram_size": 3, "heads_per_ngram": 8,
             "ngram_vocab_size_base": 10_000_000, "ple_embed_dim": 2048,
             "ple_layer_ids": [2],
             "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10}}
FLASH_NEXT = {**QWEN4, "model_type": "qwen4_exp", "text_config": {
    **QWEN4["text_config"], "ngram_vocab_size_base": 20_000_000,
    "ple_embed_dim": 2560}}
FP8 = {"quantization_config": {"quant_method": "fp8"}}
QWEN4_FP8 = ({"F8_E4M3": 53_498_019_840, "BF16": 3_325_241_968}, 60_173_121_247)
QWEN4_BF16 = ({"BF16": 56_823_261_808}, 113_646_872_640)
NEXT_FP8 = ({"F8_E4M3": 174_512_783_360, "BF16": 5_487_198_064}, 185_540_727_598)
NEXT_BF16 = ({"BF16": 179_999_981_424}, 360_000_363_614)


def read(config, files):
    counts, size = files
    return parse_model_metadata("someone/model", {
        "sha": "a" * 40, "safetensors": {
            "parameters": counts, "total": sum(counts.values()),
            "totalFileSize": size}}, config)


def planned(model, engine="vllm", **machine):
    plan = compile_serving_plan(
        model, PlanRequest(model_id="someone/model", engine_preference=engine),
        [option(**{"vram": 48.0, "arch": "ada", **machine})])
    return plan["candidates"][0], plan


@pytest.mark.parametrize("config, files, tables, on_the_gpu", [
    ({**QWEN4, **FP8}, QWEN4_FP8, 20.48, 39.69),        # vLLM says 39.7 and 20.5
    (QWEN4, QWEN4_BF16, 40.96, 72.69),                  # vLLM says 72.7 and 41
    ({**FLASH_NEXT, **FP8}, NEXT_FP8, 51.2, 134.34),
    (FLASH_NEXT, NEXT_BF16, 102.4, 257.6),
])
def test_vllm_leaves_the_tables_in_ordinary_memory(config, files, tables, on_the_gpu):
    model = read(config, files)
    assert model["ngram_tables_gb"] == tables
    machine, plan = planned(model)
    assert machine["memory"]["weights_gb"] == on_the_gpu
    assert plan["weights_gb"] == round(files[1] / 1e9, 2)       # all is downloaded
    assert (f"{tables:.0f} GB of the model, its n-gram tables, stay in the machine's "
            "ordinary memory and not on the GPU") in machine["notes"]


def test_qwen4_is_planned_on_48_gb():
    machine, _ = planned(read({**QWEN4, **FP8}, QWEN4_FP8))
    assert machine["verdict"] in ("fits", "tight") and machine["context"] == 32768


def test_sglang_does_it_for_the_16_bit_qwen4_exp_only():
    for config, files, on_the_gpu in (({**FLASH_NEXT, **FP8}, NEXT_FP8, 185.54),
                                      (FLASH_NEXT, NEXT_BF16, 257.6),
                                      (QWEN4, QWEN4_BF16, 113.65)):
        machine, _ = planned(read(config, files), "sglang")
        assert machine["memory"]["weights_gb"] == on_the_gpu


def hy4(**text):
    """Four layers with two sets of eight tables, each of about 10,312,000 rows."""
    return {"model_type": "hy_v4_flash", "text_config": {
        "num_hidden_layers": 40, "num_attention_heads": 32, "num_key_value_heads": 4,
        "head_dim": 128, "hidden_size": 4096, "max_position_embeddings": 1048576,
        "engram_layer_ids": [2, 12, 22, 32], "engram_n_embed_per_ngram": 768,
        "engram_n_head_per_ngram": 8, "engram_max_ngram_size": 3,
        "engram_layer_head_vocab_sizes": {
            layer: [[10_312_600] * 8] * 2 for layer in ("2", "12", "22", "32")},
        **text}}


@pytest.mark.parametrize("fp8, counts, tables", [
    (False, {"BF16": 220_000_000_000}, 126.72),         # vLLM says 127
    # Experts in FP8 and the tables still in BF16, as the config says.
    (False, {"F8_E4M3": 150_000_000_000, "BF16": 70_000_000_000}, 126.72),
    (True, {"F8_E4M3": 220_000_000_000}, 63.36),
    # Nobody says how they are stored: the smaller size, so more on the GPU.
    (None, {"F8_E4M3": 150_000_000_000, "BF16": 70_000_000_000}, 63.36),
    # Packed in a way that we do not know: all of it counts on the GPU.
    (None, {"U8": 220_000_000_000, "BF16": 1_000_000_000}, None),
])
def test_the_tables_of_hy4_flash(fp8, counts, tables):
    config = hy4(**({} if fp8 is None else {"engram_fp8_embedding": fp8}))
    assert read(config, (counts, 300_000_000_000))["ngram_tables_gb"] == tables


def test_the_tables_of_deepseek_v41():
    model = read({"model_type": "deepseek_v41", "engram_layer_ids": [1, 14],
                  "engram_num_embeddings": [384_006_168, 384_016_682],
                  "engram_head_dim": 256, "num_hidden_layers": 61},
                 ({"BF16": 1_976_441_856, "F8_E4M3": 204_015_223_296,
                   "I8": 557_171_343_360}, 510_304_183_238))
    assert model["ngram_tables_gb"] == 196.61           # vLLM says 183 GiB


def test_a_model_without_tables_is_counted_as_before():
    plain = {**QWEN4, "text_config": {k: v for k, v in QWEN4["text_config"].items()
                                      if "ngram" not in k and "ple" not in k}}
    for config in (plain, {**QWEN4, "text_config": {
            **QWEN4["text_config"], "ple_layer_ids": []}}):
        model = read(config, QWEN4_BF16)
        machine, _ = planned(model)
        assert model["ngram_tables_gb"] is None
        assert machine["memory"]["weights_gb"] == 113.65
        assert "ordinary memory" not in " ".join(machine["notes"])


@pytest.mark.parametrize("ram_gb, refused", [(28, True), (29, False), (None, False)])
def test_a_machine_needs_the_ordinary_memory(ram_gb, refused):
    machine, plan = planned(read({**QWEN4, **FP8}, QWEN4_FP8), vram=80.0, ram_gb=ram_gb)
    assert plan["deployable"] is not refused
    assert machine["blocked"] == (
        "20 GB of the model, its n-gram tables, stay in the machine's ordinary "
        "memory and not on the GPU, and it has 28 GB" if refused else "")


def test_the_clouds_say_how_much_a_machine_has(tmp_path, monkeypatch):
    seen = []
    import app.main as main
    real = main.compile_serving_plan
    monkeypatch.setattr(main, "compile_serving_plan", lambda model, request, options, **k: (
        seen.extend(options), real(model, request, options, **k))[1])
    with deploy_client(tmp_path) as client:
        assert client.post("/models/plan", json={"model_id": "Qwen/Qwen3-8B"}).is_success
    assert {o.instance_type: o.ram_gb for o in seen}["gpu_1x_a10"] == 200
