"""Phase 223: a model whose layers do not all keep the whole conversation.

Every layer was counted in full. Gemma 4 31B, where 10 of 60 layers keep it,
was planned on eight GPUs for $31.90 an hour where one for $2.29 is enough.
The numbers here are worked out by hand from the models' config.json and from
what vLLM 0.36.0 and SGLang 1.0.1 reserve.
"""

import pytest

from app.hf_lookup import parse_model_metadata
from app.model_compiler import (PlanRequest, compile_serving_plan,
                                compute_memory_budget, kv_bytes_per_token,
                                layered_kv_need)
from tests.test_model_compiler import option

GEMMA = {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
         "text_config": {
             "num_hidden_layers": 60, "num_attention_heads": 32,
             "num_key_value_heads": 16, "head_dim": 256, "hidden_size": 5376,
             "num_global_key_value_heads": 4, "global_head_dim": 512,
             "sliding_window": 1024, "max_position_embeddings": 262144,
             "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 10}}
QWEN = {"architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "text_config": {
            "num_hidden_layers": 40, "num_attention_heads": 16,
            "num_key_value_heads": 2, "head_dim": 256, "hidden_size": 2048,
            "max_position_embeddings": 262144, "full_attention_interval": 4,
            "linear_num_value_heads": 32, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10}}

# Nemotron 3 Super: one letter for each layer (Phase 229).
SUPER = ("MEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*EMEMEMEMEM*"
         "EMEMEMEM*EMEMEMEME")
NEMOTRON = {"architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
            "text_config": {
                "num_hidden_layers": 88, "num_attention_heads": 32,
                "num_key_value_heads": 2, "head_dim": 128, "hidden_size": 4096,
                "max_position_embeddings": 262144, "sliding_window": None,
                "mamba_num_heads": 128, "mamba_head_dim": 64,
                "ssm_state_size": 128, "n_groups": 8, "conv_kernel": 4,
                "hybrid_override_pattern": SUPER}}
GRANITE = {"architectures": ["GraniteMoeHybridForCausalLM"],
           "model_type": "granitemoehybrid",
           "text_config": {
               "num_hidden_layers": 40, "num_attention_heads": 32,
               "num_key_value_heads": 8, "hidden_size": 4096,
               "max_position_embeddings": 131072, "mamba_n_heads": 128,
               "mamba_d_head": 64, "mamba_d_state": 128, "mamba_n_groups": 1,
               "mamba_d_conv": 4,
               "layer_types": (["mamba"] * 9 + ["attention"]) * 4}}


def read(config: dict, gigabytes: float = 62.5, **text) -> dict:
    config = {**config, "text_config": {**config["text_config"], **text}}
    size = int(gigabytes * 1e9)
    return parse_model_metadata("someone/model", {
        "sha": "a" * 40, "safetensors": {
            "parameters": {"BF16": size // 2}, "total": size // 2}}, config)


def need(model, engine="vllm", *, dtype="auto", tp=1, pp=1, vram=96.0):
    return layered_kv_need(model, dtype, engine, tensor_parallel=tp,
                           pipeline_parallel=pp, gpu_vram_gb=vram)


def test_the_layers_are_read_from_the_config():
    gemma = read(GEMMA)["kv_layers"]
    assert (gemma["full"], gemma["windowed"], gemma["state"]) == (10, 50, 0)
    assert (gemma["full_kv_heads"], gemma["full_head_dim"]) == (4, 512)
    qwen = read(QWEN)["kv_layers"]
    assert (qwen["full"], qwen["windowed"], qwen["state"]) == (10, 0, 30)
    assert qwen["state_bytes"] == 32 * 128 * 128 * 4
    # Qwen3-Next gives the interval and no list.
    assert read(QWEN, layer_types=None)["kv_layers"] == qwen
    # What the list has beyond the layers are helpers (Step 3.5 has three).
    longer = GEMMA["text_config"]["layer_types"] + ["full_attention"] * 3
    assert read(GEMMA, layer_types=longer)["kv_layers"] == gemma


@pytest.mark.parametrize("config, text", [
    (GEMMA, {"layer_types": ["full_attention"] * 60}),          # all alike
    (GEMMA, {"layer_types": None}),                             # not said
    (GEMMA, {"layer_types": ["full_attention"] * 12}),          # not of all
    (GEMMA, {"layer_types": ["mamba"] * 50 + ["full_attention"] * 10}),
    (GEMMA, {"sliding_window": None}),
    (QWEN, {"linear_key_head_dim": None}),
    (NEMOTRON, {"ssm_state_size": None}),
    (NEMOTRON, {"hybrid_override_pattern": SUPER.replace("*", "?")}),
    (NEMOTRON, {"hybrid_override_pattern": SUPER[:52]}),
    (GRANITE, {"layer_types": ["attention"] * 40}),
    (GRANITE, {"layer_types": ["mamba"] * 30 + ["hybrid"] * 10}),
    # Dory 2 lists its MLP layers as Nemotron does, and runs through its
    # layers four times. Nothing here knows what it keeps of each time.
    (QWEN, {"n_recurrent_loops": 4, "layer_types": (
        ["linear_attention", "mlp"] * 3 + ["full_attention", "mlp"]) * 5}),
])
def test_what_the_config_does_not_say_is_counted_in_full(config, text):
    model = read(config, **text)
    assert model["kv_layers"] is None and need(model) is None


def test_vllm_keeps_the_window_and_the_batches_on_their_way():
    kv, copies, basis = need(read(GEMMA))
    assert copies == 1
    assert kv.per_token == 2 * 10 * 4 * 512 * 2
    assert kv.per_window_token == 2 * 50 * 16 * 256 * 2
    assert kv.window == 1024 + 2 * 8192
    assert "10 of 60 layers keep every token" in basis
    # One batch more for each further stage, and larger ones on a B200.
    assert need(read(GEMMA), pp=2)[0].window == 1024 + 3 * 8192
    assert need(read(GEMMA), vram=180.0)[0].window == 1024 + 2 * 16_384
    # A conversation shorter than the window is counted in full.
    assert kv.bytes_for(1000) == 1000 * (kv.per_token + kv.per_window_token)


@pytest.mark.parametrize("full, windowed, room", [
    (12, 33, (12, 36)),         # Step 3.5
    (13, 12, (13, 13)),         # as many of both, but for one
    (18, 18, (18, 18)),         # gpt-oss-120b
    (10, 50, (10, 50)),         # Gemma 4 31B
    (30, 4, (32, 4)),
])
def test_vllm_fills_its_groups_of_layers_up(full, windowed, room):
    kinds = ["full_attention"] * full + ["sliding_attention"] * windowed
    model = read(GEMMA, layer_types=kinds, num_hidden_layers=full + windowed)
    kv, _, _ = need(model)
    assert kv.per_token == 2 * room[0] * 4 * 512 * 2
    assert kv.per_window_token == 2 * room[1] * 16 * 256 * 2


def test_a_state_costs_the_same_however_long_the_conversation_is():
    kv, _, basis = need(read(QWEN))
    assert kv.per_token == 2 * 10 * 2 * 256 * 2
    assert kv.fixed == 3 * 30 * 32 * 128 * 128 * 4
    assert kv.bytes_for(200_000) - kv.bytes_for(100_000) == 100_000 * kv.per_token
    assert "30 keep a state" in basis


def test_the_layers_of_nemotron_and_granite_are_read():
    """Nemotron 3 Super was counted with 88 layers that keep everything. 8 do."""
    model = read(NEMOTRON)
    layers = model["kv_layers"]
    assert (layers["full"], layers["windowed"], layers["state"]) == (8, 0, 40)
    state = 4 * (128 * 64 * 128 + (128 * 64 + 2 * 8 * 128) * 3)
    assert layers["state_bytes"] == state
    kv, _, _ = need(model)
    assert kv.per_token == 2 * 8 * 2 * 128 * 2 and kv.fixed == 3 * 40 * state
    # Newer configs have the names, NVIDIA's own and those of transformers 5.13.
    names = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
    for key, others in (("layers_block_type", {}), ("layer_types", {
            "M": "linear_attention", "*": "full_attention"})):
        kinds = [{**names, **others}[letter] for letter in SUPER]
        again = read(NEMOTRON, hybrid_override_pattern=None, **{key: kinds})
        assert again["kv_layers"] == layers

    granite = read(GRANITE)["kv_layers"]
    assert (granite["full"], granite["windowed"], granite["state"]) == (4, 0, 36)
    assert granite["state_bytes"] == 4 * (
        128 * 64 * 128 + (128 * 64 + 2 * 1 * 128) * 3)


# Phase 379: models that run some layers several times for each token.
INKLING = {"architectures": ["Inkling2LoopForConditionalGeneration"],
           "model_type": "inkling2_loop",
           "text_config": {
               "num_hidden_layers": 24, "num_attention_heads": 24,
               "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 2304,
               "model_max_length": 1048576, "sliding_window_size": 1024,
               "local_layer_ids": [i for i in range(24) if i % 6 != 5],
               "sconv_kernel_size": 4,
               "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3,
                               "gate_rank": 64, "is_varloop": False}}}
NANBEIGE = {"architectures": ["NanbeigeForCausalLM"], "model_type": "nanbeige",
            "text_config": {
                "num_hidden_layers": 22, "num_attention_heads": 48,
                "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 3072,
                "max_position_embeddings": 524288, "num_loops": 2}}
IQUEST = {"architectures": ["IQuestLoopCoderForCausalLM"],
          "model_type": "iquestloopcoder",
          "text_config": {
              "num_hidden_layers": 80, "num_attention_heads": 40,
              "num_key_value_heads": 8, "head_dim": 128, "hidden_size": 5120,
              "max_position_embeddings": 131072, "loop_num": 2,
              "loop_window_size": 64}}
DORY = {"architectures": ["DoryForCausalLM"], "model_type": "dory",
        "text_config": {
            "num_hidden_layers": 72, "num_attention_heads": 16,
            "num_key_value_heads": 4, "head_dim": 256, "hidden_size": 2048,
            "max_position_embeddings": 262144, "sliding_window": 1024,
            "n_input_layers": 16, "n_recurrent_layers": 40,
            "n_output_layers": 16, "n_recurrent_loops": 2,
            "recurrent_kv_cache_mode": "per_loop",
            "layer_types": (["sliding_attention", "mlp"] * 3
                            + ["full_attention", "mlp"]) * 9}}


def test_a_layer_that_runs_three_times_keeps_three_caches():
    """Inkling 2 Mini: layers 6 to 17 run three times, and of six layers one
    keeps everything. It was counted as 24 layers that do."""
    model = read(INKLING, 19.5)
    layers = model["kv_layers"]
    assert model["kv_caches"] == 48 and model["num_hidden_layers"] == 24
    assert (layers["full"], layers["windowed"]) == (1 + 2 * 3 + 1, 5 + 10 * 3 + 5)
    assert model["max_position_embeddings"] == 1048576
    kv, _, basis = need(model)
    assert kv.per_token == 2 * 8 * 8 * 128 * 2
    assert kv.window == 1024 + 2 * 8192
    assert "8 of 48 layer runs (24 layers that run more than once)" in basis


def test_the_short_convolutions_of_inkling_take_room_too():
    """vLLM keeps their inputs for every token that is being worked on: K, V
    and two streams of the hidden state, a power of two for each head."""
    windows = 2 * 40 * 8 * 128 * 2
    row = 1024                          # 2 x 128 + 2 x 2304 / 8 = 832
    assert need(read(INKLING))[0].per_window_token == windows + 48 * 8 * row * 2
    # On two GPUs each has half of the heads and the whole hidden state.
    row = 2048                          # 2 x 128 + 2 x 2304 / 4 = 1408
    assert need(read(INKLING), tp=2)[0].per_window_token == (
        windows + 48 * 2 * 4 * row * 2)
    # The first Inkling divides that as well.
    first = {**INKLING, "model_type": "inkling_mm_model"}
    assert need(read(first), tp=2)[0].per_window_token == (
        windows + 48 * 2 * 4 * 1024 * 2)
    # SGLang has another way, and its windows are counted in full.
    assert need(read(INKLING), "sglang")[0].per_token == 2 * 48 * 8 * 128 * 2


def test_inkling_2_mini_is_not_planned_where_vllm_does_not_start():
    """20 GB of weights fit on a 24 GB GPU, but one conversation takes 17 GB."""
    def verdict(vram):
        return compute_memory_budget(
            weights_gb=19.5, model=read(INKLING, 19.5), target_context=32768,
            max_num_seqs=1, gpu_vram_gb=vram)["verdict"]
    assert [verdict(vram) for vram in (24.0, 32.0, 48.0)] == ["no", "no", "fits"]


def test_two_runs_through_all_layers_need_twice_the_room():
    """Nanbeige was counted once, so the context that was promised was twice as
    long as the one that vLLM has room for."""
    model = read(NANBEIGE, 8.3)
    assert model["kv_layers"] is None and model["kv_caches"] == 44
    per_token, kind, basis = kv_bytes_per_token(model, "auto")
    assert (per_token, kind) == (2 * 44 * 8 * 128 * 2, "exact")
    assert "44 layer runs (22 layers that run more than once)" in basis
    once = read(NANBEIGE, 8.3, num_loops=1)
    assert once["kv_caches"] is None
    assert kv_bytes_per_token(once, "auto")[0] == per_token / 2


def test_the_second_run_of_iquest_keeps_only_a_window():
    model = read(IQUEST, 79.6)
    kv, _, _ = need(model)
    assert (model["kv_layers"]["full"], model["kv_layers"]["windowed"]) == (80, 80)
    assert kv.per_token == kv.per_window_token == 2 * 80 * 8 * 128 * 2
    assert kv.window == 64 + 2 * 8192


def test_dory_1_says_what_its_runs_keep():
    """36 of its 72 layers are MLPs; 20 of the other 36 run twice."""
    layers = read(DORY, 8.0)["kv_layers"]
    assert (layers["full"], layers["windowed"]) == (4 + 2 * 5, 12 + 2 * 15)
    # Another mode is not known here.
    assert read(DORY, 8.0, recurrent_kv_cache_mode="last_loop")["kv_layers"] is None


def test_the_index_of_qwen4_is_counted():
    qwen4 = read(QWEN, indexer_head_dim=128, indexer_kv_heads=1,
                 indexer_compress_ratio=4)
    kv, _, basis = need(qwen4)
    assert kv.per_token == 10 * (2 * 2 * 256 * 2 + 128 * 2 / 4)
    assert "64 bytes for the index" in basis
    # Each of two ranks has one KV head, and all of the index.
    assert need(qwen4, tp=2)[0].per_token == 10 * (2 * 2 * 256 * 2 + 2 * 64)


def test_sglang_is_counted_its_own_way():
    kv, _, basis = need(read(GEMMA), "sglang")
    assert kv.window == 0 and "upper bound" in basis
    assert kv.per_token == 2 * (10 * 4 * 512 + 50 * 16 * 256) * 2
    kv, _, _ = need(read(QWEN), "sglang")
    assert kv.fixed == 0 and kv.per_token == pytest.approx(1.9 * 20_480)


def test_llama_cpp_and_ordinary_models_are_counted_as_before():
    assert need(read(GEMMA), "llamacpp") is None
    model = read(GEMMA, layer_types=None)
    answer = compute_memory_budget(
        weights_gb=62.5, model=model, target_context=32768, gpu_vram_gb=192.0)
    assert answer["kv_bytes_per_token"] == 2 * 60 * 16 * 256 * 2


def test_each_rank_keeps_a_head_of_the_full_layers():
    """Gemma's full layers have 4 KV heads and the others 16: on 8 GPUs only
    the full ones are kept twice."""
    one, _, _ = need(read(GEMMA))
    eight, copies, _ = need(read(GEMMA), tp=8)
    assert copies == 2 and eight.per_token == 2 * one.per_token
    assert eight.per_window_token == one.per_window_token


@pytest.mark.parametrize("config", [GEMMA, QWEN, NEMOTRON, GRANITE])
@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("room", [1e6, 1e8, 5e9, 2.5e10, 3e11])
def test_the_longest_conversation_is_the_longest_that_fits(config, engine, room):
    kv, _, _ = need(read(config), engine)
    tokens = kv.tokens_in(room)
    assert tokens == 0 or kv.bytes_for(tokens) <= room * (1 + 1e-9)
    assert kv.bytes_for(tokens + 1) > room


def test_the_budget_adds_up():
    answer = compute_memory_budget(
        weights_gb=62.5, model=read(GEMMA), target_context=32768,
        max_num_seqs=2, gpu_vram_gb=96.0, gpu_arch="hopper", kv_dtype="fp8")
    one = 2 * (10 * 4 * 512 * 32768 + 50 * 16 * 256 * 17408)
    assert answer["kv_cache_gb"] == round(2 * one / 1e9, 2) == 16.94
    assert answer["kv_bytes_per_token"] == one // 32768
    assert answer["verdict"] == "fits" and answer["kv_basis"] == "exact"


def test_gemma_4_is_planned_on_one_gpu():
    plan = compile_serving_plan(
        read(GEMMA), PlanRequest(model_id="google/gemma-4-31B-it"),
        [option("gpu_1x_gh200", vram=96.0, price=2.29),
         option("gpu_8x_h100_sxm5", gpus=8, price=31.90)])
    assert plan["verdict"] == "fits"
    assert plan["hourly_cost_usd"] == 2.29


def test_nemotron_super_is_planned_on_one_gpu():
    """With 131k tokens the old count wanted eight GPUs for $31.90 an hour."""
    plan = compile_serving_plan(
        read(NEMOTRON, 80.33), PlanRequest(
            model_id="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
            target_context=131_072),
        [option("gpu_1x_gh200", vram=96.0, price=2.29),
         option("gpu_8x_h100_sxm5", gpus=8, price=31.90)])
    assert plan["hourly_cost_usd"] == 2.29
