"""Pre-merge fixes to the model serving compiler (Phase 115 review).

One section per defect the review found. Each test fails on the code as
it was reviewed: the plan said "fits" or "deployable" for a server that
could not have started, or carried a figure nobody had measured. Pure
functions over fixtures: zero network, zero spend.
"""

import asyncio
from pathlib import Path

import pytest

from app.dispatcher import coerce_parameters
from app.estimates import parse_model_params_b
from app.hf_fixtures import FIXTURES
from app.hf_lookup import (FixtureInspector, ModelInspector, empty_metadata,
                           local_metadata, normalize_quantization)
from app.model_compiler import (
    ENGINE_MEMORY, HardwareOption, PlanRequest, choose_tensor_parallel,
    compile_serving_plan, compute_memory_budget, kv_bytes_per_token,
    kv_copies_under_tp,
)
from app.templates import load_templates

BUNDLED = Path(__file__).resolve().parents[2] / "templates"
GGUF = "bartowski/Qwen_Qwen3-8B-GGUF"


@pytest.fixture(scope="module")
def templates():
    loaded, errors = load_templates(BUNDLED)
    assert not errors, errors
    return loaded


def meta(model_id: str, token: str = "hf_x") -> dict:
    return asyncio.run(FixtureInspector().inspect(model_id, token=token))


def option(instance_type="gpu_1x_h100_pcie", *, gpus=1, vram=80.0,
           arch="hopper", price=3.29, kind="launch", capacity="available",
           provider="lambda", **extra) -> HardwareOption:
    return HardwareOption(kind=kind, provider=provider,
                          instance_type=instance_type, gpus=gpus,
                          vram_per_gpu_gb=vram, gpu_arch=arch,
                          price_usd_per_hour=price, capacity=capacity,
                          regions_with_capacity=(["us-west-1"]
                                                 if capacity == "available"
                                                 else []),
                          regions_offered=["us-west-1"], **extra)


def a10(**extra) -> HardwareOption:
    return option("gpu_1x_a10", vram=24.0, arch="ampere", price=1.29, **extra)


def busy_h100(free, **extra) -> HardwareOption:
    """A connected 1x H100 (85.52 GB by telemetry) running another task.
    free=None is "no fresh telemetry"."""
    return option("gpu_1x_h100_pcie", vram=85.52, kind="existing",
                  instance_id="i-busy", busy=True, free_vram_gb=free,
                  busy_note="already running: whisper-batch (t1)", **extra)


# =============================================================================
# llama.cpp allocates every slot's KV cache at startup
# (compiler-math#1, truthfulness#6)
# =============================================================================


def llamacpp_allocation_gb(plan: dict) -> float:
    """What llama-server takes at startup with the plan's own parameters
    and the plan's own per-token figure: weights + the WHOLE ctx_size of
    KV + overhead."""
    mem = plan["memory"]
    kv = mem["kv_bytes_per_token"] * plan["parameters"]["ctx_size"] / 1e9
    return mem["weights_gb"] + kv + mem["overhead_gb"]


def test_llamacpp_tight_plan_asks_only_for_the_slots_that_fit():
    # A swarm wants 8 x 32K. An A10 has room for 3 of them after a Q4_K_M
    # 8B model. vLLM would start and run 3 at a time; llama-server would
    # try to allocate all 8 x 32K up front (34.5 GB on a 24 GB card).
    plan = compile_serving_plan(
        meta(GGUF), PlanRequest(model_id=GGUF, workload="swarm"), [a10()])
    assert plan["verdict"] == "tight" and plan["deployable"] is True
    p, mem = plan["parameters"], plan["memory"]
    assert mem["sequences_at_target"] == 3
    assert p["parallel"] == 3                       # not the 8 asked for
    assert p["ctx_size"] == 3 * 32768
    assert llamacpp_allocation_gb(plan) <= mem["capacity_gb"]
    assert plan["concurrency"] == 8                 # what was asked stays true
    assert any("3 parallel slots instead of the 8" in w
               for w in plan["warnings"])


def test_llamacpp_context_lowered_to_fit_is_one_slot_not_two():
    # Q8_0 (8.71 GB) on a 12 GB card: not even one 32K sequence fits, so
    # the context drops to what ONE slot can hold. Multiplying that by the
    # two agent slots again (16384 tokens) overflowed the card.
    small = option("gpu_12gb", vram=12.0, arch="ampere", price=0.5)
    plan = compile_serving_plan(
        meta(GGUF), PlanRequest(model_id=f"{GGUF}:Q8_0"), [small],
        require_fit=False)
    assert plan["verdict"] == "tight"
    assert plan["hardware"]["context"] == 8192
    p = plan["parameters"]
    assert (p["parallel"], p["ctx_size"]) == (1, 8192)
    assert llamacpp_allocation_gb(plan) <= plan["memory"]["capacity_gb"]


def test_llamacpp_that_fits_keeps_every_slot():
    plan = compile_serving_plan(
        meta(GGUF), PlanRequest(model_id=GGUF, workload="chat"), [a10()])
    assert plan["verdict"] == "fits"
    assert plan["parameters"]["parallel"] == 4
    assert plan["parameters"]["ctx_size"] == 4 * 8192


# =============================================================================
# Tensor parallel: few KV heads are replicated, not refused (compiler-math#2)
# =============================================================================


def qwen3_235b() -> dict:
    """Qwen3-235B-A22B's published geometry: 64 heads, 4 KV heads."""
    return dict(meta("Qwen/Qwen3-30B-A3B"), num_attention_heads=64,
                num_key_value_heads=4, num_hidden_layers=94,
                weights_gb=470.0, params_b=235.0,
                max_position_embeddings=262144)


def test_fewer_kv_heads_than_gpus_is_a_valid_tensor_parallel_size():
    tp, basis = choose_tensor_parallel(8, 64, 4)      # Qwen3-235B-A22B
    assert tp == 8 and "replicated" in basis
    assert choose_tensor_parallel(8, 16, 2)[0] == 8   # Qwen3-Next-80B
    # Still refused: heads that do not split, and ranks that are not a
    # whole multiple of the KV heads.
    assert choose_tensor_parallel(3, 32, 8)[0] == 2
    assert choose_tensor_parallel(6, 24, 4)[0] == 4   # 6 % 4 != 0
    assert choose_tensor_parallel(4, 14, 2)[0] == 2


def test_replicated_kv_heads_are_paid_for_in_the_budget():
    model = qwen3_235b()
    assert kv_copies_under_tp(model, 4, "vllm")[0] == 1     # 4 heads, 4 ranks
    assert kv_copies_under_tp(model, 8, "vllm")[0] == 2     # one head each
    assert kv_copies_under_tp(model, 8, "llamacpp")[0] == 1  # layers, not heads
    one_copy, _, _ = kv_bytes_per_token(model, "auto")
    out = compute_memory_budget(
        weights_gb=470.0, model=model, target_context=32768, max_num_seqs=2,
        tensor_parallel=8, gpu_vram_gb=80.0, gpu_count=8, gpu_arch="hopper",
        kv_dtype="auto", engine="vllm")
    assert out["kv_copies"] == 2
    assert out["kv_bytes_per_token"] == 2 * one_copy
    assert "each rank keeps one" in out["kv_detail"]


def test_unknown_head_counts_under_tensor_parallel_are_not_one_copy():
    # config.json was not read: the head counts are unknown, so nobody
    # can say how many copies 8 ranks store. That is null, not 1 - the
    # real figure is 2 on Qwen3-235B.
    model = dict(empty_metadata("someone/Big-70B", "unavailable"),
                 model_id="someone/Big-70B")
    assert model["num_key_value_heads"] is None
    assert choose_tensor_parallel(8, None, None)[0] == 8
    copies, why = kv_copies_under_tp(model, 8, "vllm")
    assert copies is None and "unknown" in why
    assert kv_copies_under_tp(model, 8, "sglang")[0] is None
    # Known to be 1: one GPU, and llama.cpp (it splits layers).
    assert kv_copies_under_tp(model, 1, "vllm")[0] == 1
    assert kv_copies_under_tp(model, 8, "llamacpp")[0] == 1
    out = compute_memory_budget(
        weights_gb=140.0, model=model, target_context=32768, max_num_seqs=2,
        tensor_parallel=8, gpu_vram_gb=80.0, gpu_count=8, gpu_arch="hopper",
        kv_dtype="auto", engine="vllm")
    assert out["kv_copies"] is None
    assert out["kv_basis"] == "heuristic"
    # The cache is counted once, and both the detail and a note say so.
    one_copy, _, _ = kv_bytes_per_token(model, "auto")
    assert out["kv_bytes_per_token"] == int(one_copy)
    assert "counted ONCE" in out["kv_detail"]
    assert any("counted ONCE" in n for n in out["notes"])
    # With the head counts read, the same box is a known number again.
    known = dict(model, num_attention_heads=64, num_key_value_heads=8,
                 num_hidden_layers=80, head_dim=128)
    assert kv_copies_under_tp(known, 8, "vllm")[0] == 1


def test_qwen3_235b_is_served_on_eight_h100s_not_sent_to_b200s():
    # At tp=4 (the old gcd rule) 470 GB "did not fit" 4 x 80 GB, and the
    # plan paid $53.52/hr for B200s. Qwen's card serves it at tp=8 on
    # 8 x 80 GB.
    h100 = option("gpu_8x_h100_sxm5", gpus=8, price=23.92)
    b200 = option("gpu_8x_b200_sxm6", gpus=8, vram=180.0, arch="blackwell",
                  price=53.52)
    plan = compile_serving_plan(
        qwen3_235b(),
        PlanRequest(model_id="Qwen/Qwen3-235B-A22B-Instruct-2507"),
        [b200, h100])
    assert plan["hardware"]["instance_type"] == "gpu_8x_h100_sxm5"
    assert plan["verdict"] == "fits"
    assert plan["parameters"]["tensor_parallel"] == 8
    assert plan["hardware"]["data_parallel"] == 1


# =============================================================================
# MLA: every tensor-parallel rank holds the whole latent (compiler-math#3)
# =============================================================================


def deepseek_v2() -> dict:
    return dict(empty_metadata("deepseek-ai/DeepSeek-V2", "test"),
                reachable=True, model_type="deepseek_v2",
                num_hidden_layers=60, num_attention_heads=128,
                num_key_value_heads=128, kv_lora_rank=512,
                qk_rope_head_dim=64, weights_gb=471.5,
                weights_basis="exact", max_position_embeddings=163840)


def test_mla_latent_is_not_shared_out_across_tensor_parallel_ranks():
    model = deepseek_v2()
    assert kv_copies_under_tp(model, 8, "vllm")[0] == 8
    assert kv_copies_under_tp(model, 8, "sglang")[0] == 8
    assert kv_copies_under_tp(model, 1, "vllm")[0] == 1
    out = compute_memory_budget(
        weights_gb=471.5, model=model, target_context=163840, max_num_seqs=2,
        tensor_parallel=8, gpu_vram_gb=80.0, gpu_count=8, gpu_arch="ampere",
        kv_dtype="auto", engine="vllm")
    # One rank: 80 x 0.90 - 471.5 / 8 - 2.5 = 10.56 GB for a latent that
    # costs 60 x 576 x 2 bytes a token. That is 152,850 tokens: LESS than
    # one 163,840-token sequence. The old arithmetic said "7 sequences".
    per_rank_gb = 80.0 * 0.90 - 471.5 / 8 - 2.5
    per_rank_tokens = int(per_rank_gb * 1e9 / (60 * (512 + 64) * 2))
    assert per_rank_tokens < 163840
    assert out["verdict"] == "no" and out["sequences_at_target"] == 0
    assert out["max_safe_context"] == (per_rank_tokens // 1024) * 1024
    assert "whole MLA latent" in out["kv_detail"]


def test_an_mla_plan_never_promises_more_context_than_one_rank_holds():
    a100 = option("gpu_8x_a100_80gb_sxm4", gpus=8, arch="ampere", price=14.32)
    plan = compile_serving_plan(
        deepseek_v2(), PlanRequest(model_id="deepseek-ai/DeepSeek-V2",
                                   target_context=163840, max_num_seqs=1),
        [a100])
    assert plan["parameters"]["tensor_parallel"] == 8
    # The old plan said "fits" at the full 163840. One rank holds 152,850
    # tokens, so the context is lowered to that, and the plan says so.
    assert plan["parameters"]["max_context"] == 152576
    assert plan["candidates"][0]["context_lowered_from"] == 163840
    assert any("it can read 152,576 tokens at once and not 163,840, to fit" in w
               for w in plan["warnings"])


# =============================================================================
# A busy box with telemetry: each engine sized the way it claims memory
# (compiler-math#4, truthfulness#8)
# =============================================================================


def test_vllm_on_a_busy_box_is_told_how_much_of_the_card_it_may_claim(
        templates):
    # 30 GB of the card is held by another task. Without a number vLLM takes
    # the other 55.52 GB, all of them (since 0.34).
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"), PlanRequest(model_id="Qwen/Qwen3-8B"),
        [busy_h100(55.52)])
    assert plan["verdict"] == "fits" and plan["deployable"] is True
    extra = plan["parameters"]["extra_args"]
    assert extra == "--gpu-memory-utilization 0.58"
    assert 0.58 * 85.52 <= 55.52                  # the claim fits what is free
    mem = plan["memory"]
    assert mem["utilization"] == 0.58
    assert mem["free_vram_per_gpu_gb"] == 55.52
    assert mem["capacity_gb"] == round(85.52 * 0.58, 2)
    # The basis names the fraction the budget really used, not 0.90.
    assert "at 0.58" in mem["basis"] and "at 0.90" not in mem["basis"]
    (note,) = [n for n in mem["notes"] if "--gpu-memory-utilization 0.58" in n]
    assert "takes all the memory that is free" in note
    assert "refuses to start" not in note
    # And the flag is one the template accepts.
    coerced = coerce_parameters(templates["vllm-serve"], plan["parameters"])
    assert "--gpu-memory-utilization 0.58" in coerced["extra_args"]


def test_vllm_flag_is_added_only_when_other_work_holds_memory():
    idle = option()
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"), PlanRequest(model_id="Qwen/Qwen3-8B"), [idle])
    assert plan["parameters"]["extra_args"] == ""
    # Busy with a task that holds no GPU memory: vLLM's default stands.
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"), PlanRequest(model_id="Qwen/Qwen3-8B"),
        [busy_h100(85.52)])
    assert plan["parameters"]["extra_args"] == ""
    assert plan["memory"]["utilization"] == ENGINE_MEMORY["vllm"].utilization


def test_vllm_utilization_joins_the_other_extra_args():
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"),
        PlanRequest(model_id="Qwen/Qwen3-8B", quant_preference="fp8"),
        [busy_h100(55.52)])
    assert plan["parameters"]["extra_args"] == (
        "--quantization fp8 --gpu-memory-utilization 0.58")


def test_sglang_on_a_busy_box_keeps_its_fraction_of_what_was_free():
    # SGLang measures free memory before it loads the weights and keeps
    # (1 - 0.88) of THAT back: its pool is 0.88 x free. The first fix took
    # 0.12 of the whole card off instead, which is not SGLang's rule.
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"),
        PlanRequest(model_id="Qwen/Qwen3-8B", engine_preference="sglang"),
        [busy_h100(55.52)])
    mem = plan["memory"]
    assert mem["capacity_gb"] == round(0.88 * 55.52, 2)
    assert "55.5 GB free at 0.88" in mem["basis"]
    assert mem["free_vram_per_gpu_gb"] == 55.52
    assert "--gpu-memory-utilization" not in plan["parameters"]["extra_args"]


def test_sglang_on_a_busy_box_is_not_cut_below_what_sglang_would_serve():
    # An H100 with 30 GB free. SGLang's own budget: 0.88 x 30 = 26.4 GB,
    # minus 16.4 GB of weights and 2.5 GB of overhead leaves room for the
    # two 32768-token sequences an agent asks for. Sized as 30 - 0.12 x
    # 85.52 the plan said "tight" and cut the context to 11264 tokens.
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"),
        PlanRequest(model_id="Qwen/Qwen3-8B", engine_preference="sglang"),
        [busy_h100(30.0)])
    mem = plan["memory"]
    assert mem["capacity_gb"] == round(0.88 * 30.0, 2)
    assert plan["verdict"] == "fits"
    assert plan["parameters"]["max_context"] == 32768
    assert plan["hardware"]["context"] == 32768
    assert plan["candidates"][0]["context_lowered_from"] is None
    assert not any("tokens at once and not" in w for w in plan["warnings"])


def test_free_memory_larger_than_the_card_is_not_cut_down_to_look_idle():
    # The two figures must describe one card. 22.61 GB free on a card said
    # to hold 10.69 GB (a per-card total wrongly divided by the GPU count)
    # used to be clamped to 10.69: the busy box then read as idle, vLLM
    # got no --gpu-memory-utilization, and 10.69 was reported as measured.
    box = option("gpu_8x_h100_sxm5", gpus=8, vram=10.69, kind="existing",
                 instance_id="i-busy", busy=True, free_vram_gb=22.61,
                 busy_note="already running: whisper-batch (t1)")
    req = PlanRequest(model_id="Qwen/Qwen3-8B", engine_preference="vllm")
    plan = compile_serving_plan(meta("Qwen/Qwen3-8B"), req, [box])
    cand = plan["candidates"][0]
    assert cand["verdict"] == "unknown"
    assert plan["hardware"] is None and plan["deployable"] is False
    mem = cand["memory"]
    assert mem["free_vram_per_gpu_gb"] is None
    assert mem["capacity_gb"] is None and mem["sequences_at_target"] is None
    assert "disagree" in mem["basis"]
    assert "22.61" in mem["basis"] and "10.69" in mem["basis"]
    assert not any("free on the busiest GPU" in n for n in mem["notes"])
    # The same box with the per-card total is sized against what is free.
    box.vram_per_gpu_gb = 85.52
    plan = compile_serving_plan(meta("Qwen/Qwen3-8B"), req, [box])
    assert plan["verdict"] == "fits"
    assert plan["memory"]["free_vram_per_gpu_gb"] == 22.61
    assert plan["parameters"]["extra_args"] == "--gpu-memory-utilization 0.23"
    # Every engine: none of them is sized from figures that disagree.
    for engine in ("vllm", "sglang", "llamacpp"):
        out = compute_memory_budget(
            weights_gb=5.0, model=meta("Qwen/Qwen3-8B"), target_context=8192,
            gpu_vram_gb=24.0, engine=engine, free_vram_gb=24.5)
        assert out["verdict"] == "unknown" and out["capacity_gb"] is None


def test_llamacpp_on_a_busy_box_gets_what_is_free():
    plan = compile_serving_plan(
        meta(GGUF), PlanRequest(model_id=GGUF, workload="chat"),
        [busy_h100(20.0)])
    assert plan["memory"]["capacity_gb"] == round(20.0 * 0.95, 2)


def test_a_busy_box_with_too_little_free_is_a_no_even_when_chosen():
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"), PlanRequest(model_id="Qwen/Qwen3-8B"),
        [busy_h100(5.0)], require_fit=False)
    assert plan["verdict"] == "no" and plan["hardware"] is None
    assert plan["deployable"] is False


# =============================================================================
# A busy box WITHOUT telemetry: unknown means the figures are absent
# (truthfulness#7)
# =============================================================================


def test_busy_box_without_telemetry_withholds_what_depends_on_free_memory():
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"), PlanRequest(model_id="Qwen/Qwen3-8B"),
        [busy_h100(None)], require_fit=False)
    assert plan["verdict"] == "unknown" and plan["confidence"] == "low"
    mem = plan["memory"]
    assert "no recent GPU telemetry" in mem["basis"]
    # These were 77 GB / 40960 tokens / 24 sequences: an EMPTY GPU's.
    assert mem["capacity_gb"] is None
    assert mem["max_safe_context"] is None
    assert mem["sequences_at_target"] is None
    # What is about the model, not the box, is still said.
    assert mem["weights_gb"] == 16.38 and mem["kv_bytes_per_token"]
    assert plan["parameters"]["extra_args"] == ""


def test_busy_box_without_telemetry_keeps_a_definite_no():
    # 689 GB of weights do not fit a 24 GB card, busy or not. Rewriting
    # that "no" to "unknown" made the box choosable.
    box = a10(kind="existing", instance_id="i-busy", busy=True)
    plan = compile_serving_plan(
        meta("deepseek-ai/DeepSeek-V3"),
        PlanRequest(model_id="deepseek-ai/DeepSeek-V3"), [box],
        require_fit=False)
    assert plan["verdict"] == "no"
    assert plan["hardware"] is None and plan["deployable"] is False
    mem = plan["candidates"][0]["memory"]
    assert mem["verdict"] == "no" and mem["capacity_gb"] is None
    assert "even empty" in mem["basis"]


def test_busy_box_without_telemetry_labels_a_lowered_context_as_a_ceiling():
    # 16-bit Llama-3.1-8B holds about 22K of context on an EMPTY A10.
    box = a10(kind="existing", instance_id="i-busy", busy=True)
    plan = compile_serving_plan(
        meta("meta-llama/Llama-3.1-8B-Instruct"),
        PlanRequest(model_id="meta-llama/Llama-3.1-8B-Instruct"), [box],
        require_fit=False)
    assert plan["verdict"] == "unknown"
    assert plan["hardware"]["context"] < 32768
    said = plan["warnings"] + plan["candidates"][0]["notes"]
    assert not any("tokens to fit" in s for s in said)
    assert any("empty" in w and "may leave less" in w
               for w in plan["warnings"])
    assert any("EMPTY GPU" in n for n in plan["candidates"][0]["notes"])


def test_busy_llamacpp_box_without_telemetry_labels_its_slot_count_too():
    # The slot count is the same kind of figure: what an empty A10 holds.
    box = a10(kind="existing", instance_id="i-busy", busy=True)
    plan = compile_serving_plan(
        meta(GGUF), PlanRequest(model_id=GGUF, workload="swarm"), [box],
        require_fit=False)
    assert plan["verdict"] == "unknown"
    assert plan["memory"]["sequences_at_target"] is None
    assert plan["parameters"]["parallel"] == 3
    assert any("3 parallel slots instead of the 8" in w
               and "may leave less" in w for w in plan["warnings"])
    assert any("EMPTY GPU" in n for n in plan["candidates"][0]["notes"])


# =============================================================================
# MoE names: the active-parameter token is not the size (compiler-math#5)
# =============================================================================


def test_moe_names_are_sized_by_their_total_not_their_active_count():
    assert parse_model_params_b("Qwen/Qwen3-30B-A3B") == 30
    assert parse_model_params_b("Qwen/Qwen3-235B-A22B-Instruct-2507") == 235
    assert parse_model_params_b("Qwen/Qwen3-Next-80B-A3B-Instruct") == 80
    assert parse_model_params_b("/data/models/qwen3-30b-a3b-merged") == 30
    # "17B-16E": 17B ACTIVE over 16 experts. The total (109B) is not in
    # the name, so there is no size to read - not 17.
    assert parse_model_params_b(
        "meta-llama/Llama-4-Scout-17B-16E-Instruct") is None
    assert parse_model_params_b(
        "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8") is None
    # Unchanged.
    assert parse_model_params_b("mistralai/Mixtral-8x7B-v0.1") == 56
    assert parse_model_params_b("meta-llama/Llama-3.1-8B-Instruct") == 8


def test_a_local_moe_model_is_not_planned_onto_an_a10():
    # A merged model on disk has no metadata: the name is all there is.
    # Read as "3B" it was 6.3 GB, "fits" an A10, and could be launched.
    path = "/data/models/qwen3-30b-a3b-merged"
    plan = compile_serving_plan(local_metadata(path),
                                PlanRequest(model_id=path),
                                [a10(), option()])
    assert plan["weights_gb"] == 63.0
    assert plan["hardware"]["instance_type"] == "gpu_1x_h100_pcie"
    small = next(c for c in plan["candidates"]
                 if c["instance_type"] == "gpu_1x_a10")
    assert small["verdict"] == "no"
    assert plan["confidence"] == "low"
    assert any("guess from the model NAME" in w for w in plan["warnings"])


def test_a_machine_is_not_launched_on_a_size_guessed_from_a_name():
    # The parser cannot read every name: "30ba3b" (no separator) is still
    # taken for 3B, so a 61 GB model is planned as 6.3 GB on an A10. The
    # plan may SUGGEST that machine; it may not be deployable, because
    # /models/deploy launches whatever a deployable plan picked.
    path = "/data/models/qwen3-30ba3b"
    assert parse_model_params_b(path) == 3        # the misread, pinned
    req = PlanRequest(model_id=path)
    plan = compile_serving_plan(local_metadata(path), req, [a10(), option()])
    assert plan["weights_gb"] == 6.3
    assert plan["hardware"]["instance_type"] == "gpu_1x_a10"   # suggested
    assert plan["hardware"]["kind"] == "launch"
    assert plan["deployable"] is False
    assert any("guessed from the model name" in w
               for w in plan["warnings"])
    # Any name guess, not only a misread one: nothing was read from disk.
    honest = "/data/models/my-qwen3-8b-merged"
    plan = compile_serving_plan(local_metadata(honest),
                                PlanRequest(model_id=honest), [a10()])
    assert plan["hardware"]["instance_type"] == "gpu_1x_a10"
    assert plan["deployable"] is False


def test_a_name_guess_still_deploys_where_nothing_new_is_launched():
    path = "/data/models/my-qwen3-8b-merged"
    req = PlanRequest(model_id=path)
    # A connected box: no machine is launched, so the plan is deployable
    # (and still carries the warning about the guess).
    box = a10(kind="existing", instance_id="i-1")
    plan = compile_serving_plan(local_metadata(path), req, [box, option()])
    assert plan["hardware"]["instance_id"] == "i-1"
    assert plan["deployable"] is True
    assert any("guess from the model NAME" in w for w in plan["warnings"])
    assert not any("does not launch" in w for w in plan["warnings"])
    # A machine the caller NAMED (require_fit=False) is their choice, the
    # same as it is for an "unknown" verdict.
    plan = compile_serving_plan(local_metadata(path), req, [a10()],
                                require_fit=False)
    assert plan["deployable"] is True
    assert not any("does not launch" in w for w in plan["warnings"])
    # And a size that was READ launches as before.
    plan = compile_serving_plan(
        meta("Qwen/Qwen3-8B"), PlanRequest(model_id="Qwen/Qwen3-8B"),
        [option()])
    assert plan["hardware"]["kind"] == "launch"
    assert plan["deployable"] is True


def test_deploy_does_not_auto_launch_on_a_name_guessed_size(tmp_path, monkeypatch):
    # The same rule end to end, through the route (mocks only): before,
    # POST /models/deploy with auto_launch answered 202 with a launch in
    # progress for a machine picked from a misread name.
    from app import own_models
    from tests.test_model_deploy import counts, deploy_client

    async def nobody_can_read_it(storage, path):
        raise own_models.NoKeys
    monkeypatch.setattr(own_models, "look", nobody_can_read_it)
    path = "/data/models/qwen3-30ba3b"
    with deploy_client(tmp_path) as client:
        before = counts(client)
        resp = client.post("/models/deploy", json={
            "model_id": path, "purpose": "p", "auto_launch": True,
            "max_active_seconds": 3600})
        assert resp.status_code == 409, resp.text
        assert "guessed from the model name" in resp.json()["detail"]
        assert "not deployable: " in resp.json()["detail"]
        assert counts(client) == before       # nothing launched or queued
        # Naming the machine is the caller's own decision: that launches.
        resp = client.post("/models/deploy", json={
            "model_id": path, "purpose": "p", "auto_launch": True,
            "max_active_seconds": 3600, "filesystem": "manifold-data",
            "instance_type": "gpu_1x_h100_pcie"})
        assert resp.status_code == 202, resp.text
        assert counts(client) == (before[0] + 1, before[1] + 1)


def test_a_name_with_only_an_active_count_gives_no_size_and_no_machine():
    model_id = "meta-llama/Llama-4-Scout-17B-16E-Instruct"
    m = empty_metadata(model_id, "unavailable", error="network down")
    plan = compile_serving_plan(m, PlanRequest(model_id=model_id),
                                [a10(), option()])
    assert plan["weights_gb"] is None
    assert plan["hardware"] is None and plan["deployable"] is False


# =============================================================================
# Quantized checkpoints need a GPU generation that can load them
# (compiler-math#6)
# =============================================================================


def quantized(quant_method: str) -> dict:
    """A small checkpoint that is already quantized: 5 GB, so memory is
    never the reason a GPU is refused."""
    return dict(meta("Qwen/Qwen3-8B"), weights_gb=5.0,
                quantization_config={"method": quant_method,
                                     "quant_method": quant_method,
                                     "bits": None})


def packaged(quant_method: str, method: str) -> dict:
    """A quantized checkpoint in a PACKAGING format, as
    normalize_quantization folds its config: quant_method names the
    packaging, method the scheme inside it."""
    return dict(meta("Qwen/Qwen3-8B"), weights_gb=5.0,
                quantization_config={"method": method,
                                     "quant_method": quant_method,
                                     "bits": None})


def t4() -> HardwareOption:
    return option("n1-standard-4-t4", vram=16.0, arch="turing", price=0.54,
                  capacity="unknown", provider="gcp")


def v100() -> HardwareOption:
    return option("gpu_8x_v100", gpus=8, vram=16.0, arch="volta", price=4.4)


def test_an_mxfp4_checkpoint_is_never_planned_on_a_turing_gpu():
    l4 = option("g2-standard-4", vram=24.0, arch="ada", price=0.71,
                capacity="unknown", provider="gcp")
    req = PlanRequest(model_id="someone/small-mxfp4", workload="chat")
    plan = compile_serving_plan(quantized("mxfp4"), req, [t4(), l4])
    # The T4 is cheaper and the memory fits; vLLM refuses mxfp4 below
    # compute capability 8.0, and a T4 is 7.5.
    assert plan["hardware"]["instance_type"] == "g2-standard-4"
    blocked = next(c for c in plan["candidates"]
                   if c["instance_type"] == "n1-standard-4-t4")
    assert "mxfp4" in blocked["blocked"] and "turing" in blocked["blocked"]
    assert blocked["verdict"] == "fits"       # the memory verdict stays true
    # Alone, and even when named outright, it is not deployable.
    for require_fit in (True, False):
        only = compile_serving_plan(quantized("mxfp4"), req, [t4()],
                                    require_fit=require_fit)
        assert only["hardware"] is None and only["deployable"] is False
        assert any("cannot load this mxfp4-quantized checkpoint" in w
                   for w in only["warnings"])


def test_the_bundled_mxfp4_model_is_blocked_on_volta_and_not_on_ampere():
    oss = meta("openai/gpt-oss-20b")
    assert oss["quantization_config"]["quant_method"] == "mxfp4"
    req = PlanRequest(model_id="openai/gpt-oss-20b", workload="chat")
    plan = compile_serving_plan(oss, req, [v100()])
    assert plan["hardware"] is None
    assert "volta" in plan["candidates"][0]["blocked"]
    on_a10 = compile_serving_plan(oss, req, [a10()])
    assert on_a10["candidates"][0]["blocked"] == ""
    assert on_a10["hardware"]["instance_type"] == "gpu_1x_a10"


def test_fp8_checkpoints_follow_each_engines_own_minimum():
    # vLLM serves an fp8 checkpoint from compute capability 7.5 (a T4,
    # through its Marlin kernels) and refuses a V100 (7.0). SGLang's fp8
    # needs 8.0, so the same T4 is refused there.
    def blocked(model, option_, engine="auto"):
        return compile_serving_plan(
            model, PlanRequest(model_id="someone/small-fp8", workload="chat",
                               engine_preference=engine),
            [option_])["candidates"][0]["blocked"]

    assert blocked(quantized("fp8"), t4()) == ""
    assert "volta" in blocked(quantized("fp8"), v100())
    assert "sglang cannot load" in blocked(quantized("fp8"), t4(), "sglang")
    assert "8.0 or newer" in blocked(quantized("fbgemm_fp8"), t4())
    assert blocked(quantized("fp8"), a10(), "sglang") == ""


def test_quant_rule_adds_to_a_policy_block_and_spares_other_cases():
    req = PlanRequest(model_id="someone/small-mxfp4", workload="chat")
    refused = t4()
    refused.blocked = "policy refuses it: not allowed"
    cand = compile_serving_plan(quantized("mxfp4"), req,
                                [refused])["candidates"][0]
    assert cand["blocked"].startswith("policy refuses it")
    assert "mxfp4-quantized" in cand["blocked"]
    # An unrecognised GPU is not refused - and not waved through silently.
    unknown = option("mystery-gpu", vram=24.0, arch=None, price=1.0)
    cand = compile_serving_plan(quantized("mxfp4"), req,
                                [unknown])["candidates"][0]
    assert cand["blocked"] == ""
    assert any("not checked" in n for n in cand["notes"])
    # Unquantized models and GGUF on llama.cpp have nothing to check.
    plain = compile_serving_plan(
        dict(meta("Qwen/Qwen3-8B"), weights_gb=5.0),
        PlanRequest(model_id="Qwen/Qwen3-8B", workload="chat"), [t4()])
    assert plain["candidates"][0]["blocked"] == ""
    assert not any("not checked" in n
                   for n in plain["candidates"][0]["notes"])
    gguf = compile_serving_plan(
        meta(GGUF), PlanRequest(model_id=GGUF, workload="chat"), [t4()])
    assert gguf["candidates"][0]["blocked"] == ""
    assert not any("not checked" in n
                   for n in gguf["candidates"][0]["notes"])


def test_a_quant_method_with_no_recorded_minimum_says_it_was_not_checked():
    # Not in the table is not the same as fine: the candidate and the
    # plan both say the GPU requirement was not checked.
    req = PlanRequest(model_id="someone/small-quark", workload="chat")
    plan = compile_serving_plan(quantized("quark"), req, [t4()])
    cand = plan["candidates"][0]
    assert cand["blocked"] == ""                      # not refused either
    assert any("quark" in n and "not checked" in n for n in cand["notes"])
    assert plan["hardware"]["instance_type"] == "n1-standard-4-t4"
    assert any("quark" in w and "not checked" in w for w in plan["warnings"])
    # A method a table lists for one engine is unlisted for the other.
    sglang = compile_serving_plan(
        quantized("fbgemm_fp8"),
        PlanRequest(model_id="someone/small-fp8", workload="chat",
                    engine_preference="sglang"), [a10()])["candidates"][0]
    assert sglang["blocked"] == ""
    assert any("not checked" in n for n in sglang["notes"])
    # config.json with a quantization_config that names no method.
    unnamed = dict(quantized("x"), quantization_config={
        "method": "unknown", "quant_method": None, "bits": None})
    cand = compile_serving_plan(unnamed, req, [t4()])["candidates"][0]
    assert any("unnamed method" in n and "not checked" in n
               for n in cand["notes"])
    # A method that IS listed and passes carries no such note.
    cand = compile_serving_plan(quantized("fp8"), req, [a10()])["candidates"][0]
    assert not any("not checked" in n for n in cand["notes"])


@pytest.mark.parametrize("raw, engine, runs, refuses", [
    ({"quant_method": "awq", "bits": 4}, "vllm", t4, v100),
    ({"quant_method": "gptq", "bits": 4}, "vllm", t4, None),
    ({"quant_method": "compressed-tensors", "format": "pack-quantized"}, "vllm", t4, v100),
    ({"quant_method": "compressed-tensors", "format": "pack-quantized"}, "sglang", a10, t4),
    ({"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}, "vllm", a10, t4),
    ({"quant_method": "modelopt", "quant_algo": "NVFP4"}, "vllm", t4, v100),
    ({"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}, "sglang", a10, t4),
])
def test_four_bit_files_are_checked_against_the_gpu(raw, engine, runs, refuses):
    """Phase 598: five models of our own shelf said "whether this GPU can load it
    was not checked", also the ones that we recommend."""
    model = dict(quantized("x"), quantization_config=normalize_quantization(raw))
    req = PlanRequest(model_id="someone/small-4bit", workload="chat", engine_preference=engine)
    plan = compile_serving_plan(model, req, [runs()])
    assert plan["hardware"] and not any("not checked" in w for w in plan["warnings"])
    if refuses:
        refused = compile_serving_plan(model, req, [refuses()])["candidates"][0]["blocked"]
        assert f"{engine} cannot load" in refused


def test_fp8_inputs_beside_packed_weights_are_not_taken_for_plain_int4():
    """vLLM's kernels for them want a Hopper card, and what it does on others was not
    read: said to be unchecked, and counted as packed files all the same."""
    folded = normalize_quantization({
        "quant_method": "compressed-tensors", "format": "pack-quantized", "config_groups": {
            "group_0": {"weights": {"num_bits": 4, "type": "int"},
                        "input_activations": {"num_bits": 8, "type": "float"}}}})
    assert folded["method"] == "int4-fp8"
    plan = compile_serving_plan(dict(quantized("x"), quantization_config=folded),
                                PlanRequest(model_id="someone/small", workload="chat"), [a10()])
    assert any("not checked" in w for w in plan["warnings"])


@pytest.mark.parametrize("engine, why", [("auto", "a plugin that its image does not have"),
                                         ("sglang", "--load-format")])
def test_files_of_bitsandbytes_are_refused_before_a_machine_is_rented(engine, why):
    """vLLM took them out in August 2026, and hundreds of thousands download such a
    model each month. The server would have ended after the machine was there."""
    model = dict(quantized("x"), quantization_config=normalize_quantization(
        {"quant_method": "bitsandbytes", "load_in_4bit": True}))
    plan = compile_serving_plan(model, PlanRequest(
        model_id="unsloth/Qwen3-8B-unsloth-bnb-4bit", engine_preference=engine), [a10()])
    assert plan["deployable"] is False
    assert why in plan["warnings"][0] and "Take the model that it was made from" in plan["warnings"][0]
    assert not any("not checked" in w for w in plan["warnings"])


def test_fp8_in_a_packaging_format_is_checked_by_its_scheme():
    # llm-compressor's "-FP8-dynamic" repos say quant_method
    # "compressed-tensors", format "float-quantized". Manifold folds that
    # to fp8; vLLM loads it as W8A16 below capability 8.9, and that
    # scheme's minimum is 7.5. So a V100 (7.0) is refused and a T4 is not.
    folded = normalize_quantization({
        "quant_method": "compressed-tensors", "format": "float-quantized"})
    assert folded == {"method": "fp8", "quant_method": "compressed-tensors",
                      "bits": None}
    ct = packaged("compressed-tensors", "fp8")
    req = PlanRequest(model_id="RedHatAI/small-FP8-dynamic", workload="chat")
    plan = compile_serving_plan(ct, req, [v100()])
    assert plan["hardware"] is None and plan["deployable"] is False
    blocked = plan["candidates"][0]["blocked"]
    assert "vllm cannot load" in blocked and "volta" in blocked
    assert "7.5 or newer" in blocked
    assert plan["candidates"][0]["verdict"] == "fits"   # memory is not why
    on_t4 = compile_serving_plan(ct, req, [t4()])["candidates"][0]
    assert on_t4["blocked"] == ""
    assert not any("not checked" in n for n in on_t4["notes"])
    # NVIDIA's modelopt packaging with an FP8 algo needs 8.0 on vLLM:
    # refused on a T4 and on a V100, served on an A10.
    folded = normalize_quantization({"quant_method": "modelopt",
                                     "quant_algo": "FP8"})
    assert folded["method"] == "fp8"
    mo = packaged("modelopt", "fp8")
    for refused in (t4(), v100()):
        cand = compile_serving_plan(mo, req, [refused])["candidates"][0]
        assert "8.0 or newer" in cand["blocked"]
    assert compile_serving_plan(mo, req, [a10()])["candidates"][0][
        "blocked"] == ""
    # Another scheme in the same packaging, and the same one on SGLang, have no
    # recorded minimum: not blocked, and said to be unchecked.
    for model, engine in ((packaged("modelopt", "modelopt"), "vllm"),
                          (ct, "sglang")):
        cand = compile_serving_plan(
            model, PlanRequest(model_id="someone/small", workload="chat",
                               engine_preference=engine),
            [t4()])["candidates"][0]
        assert cand["blocked"] == ""
        assert any("not checked" in n for n in cand["notes"])


@pytest.mark.parametrize("engine, runs", [("vllm", False), ("sglang", False), ("llamacpp", True)])
def test_an_engine_is_planned_on_no_gpu_that_its_image_has_no_code_for(engine, runs):
    """Phase 604: Lambda's V100 machine was recommended for Qwen3.5 9B."""
    model = dict(quantized("x"), quantization_config=None)
    if engine == "llamacpp":
        model["gguf_files"] = [{"filename": "m-Q4_K_M.gguf", "size_gb": 5.0,
                                "quant": "Q4_K_M", "tag": "Q4_K_M"}]
    plan = compile_serving_plan(
        model, PlanRequest(model_id="someone/small", workload="chat", engine_preference=engine),
        [v100()])
    blocked = plan["candidates"][0]["blocked"]
    assert plan["engine"] == engine and (plan["hardware"] is not None) is runs
    assert blocked == "" if runs else (
        f"{engine} does not run on a volta GPU (CUDA compute capability 7.0)" in blocked)


# =============================================================================
# Smaller truths (the review's optional findings)
# =============================================================================


def test_plan_verdict_is_the_chosen_machines_or_absent():
    # truthfulness#14: a blocked machine's "fits" is not the plan's verdict.
    m = meta("Qwen/Qwen3-8B")
    req = PlanRequest(model_id="Qwen/Qwen3-8B")
    blocked = compile_serving_plan(
        m, req, [option(blocked="policy refuses it: not allowed")])
    assert blocked["hardware"] is None and blocked["verdict"] is None
    assert blocked["candidates"][0]["verdict"] == "fits"
    assert compile_serving_plan(m, req, [])["verdict"] is None
    nothing_fits = compile_serving_plan(
        meta("deepseek-ai/DeepSeek-V3"),
        PlanRequest(model_id="deepseek-ai/DeepSeek-V3"), [a10()])
    assert nothing_fits["verdict"] == "no"


def test_a_chosen_machine_that_does_not_fit_makes_no_claim_about_the_catalog():
    # truthfulness#12: only the named machine was looked at.
    v3 = meta("deepseek-ai/DeepSeek-V3")
    req = PlanRequest(model_id="deepseek-ai/DeepSeek-V3")
    chosen = compile_serving_plan(v3, req, [a10()], require_fit=False)
    assert not any("in the catalog" in w for w in chosen["warnings"])
    assert any("machine that was asked for" in w for w in chosen["warnings"])
    searched = compile_serving_plan(v3, req, [a10()])
    assert any("no single machine in the catalog" in w
               for w in searched["warnings"])


def test_online_fp8_with_unknown_weights_does_not_say_already_quantized():
    # compiler-math#10: the note contradicted the --quantization fp8 flag.
    m = empty_metadata("someone/renamed-model", "unavailable",
                       error="network down")
    plan = compile_serving_plan(
        m, PlanRequest(model_id="someone/renamed-model",
                       quant_preference="fp8"), [option()],
        require_fit=False)
    cand = plan["candidates"][0]
    assert cand["online_fp8"] is True
    assert plan["parameters"]["extra_args"] == "--quantization fp8"
    assert not any("already quantized" in n for n in cand["notes"])
    assert any("not costed" in n for n in cand["notes"])


def test_online_fp8_is_a_rule_of_thumb_and_lowers_confidence():
    # compiler-math#8 (the part that holds whatever vLLM does at load):
    # 0.55x is not a size anyone read, so "high" confidence was a claim
    # the plan could not back.
    m = meta("Qwen/Qwen3-8B")
    plain = compile_serving_plan(
        m, PlanRequest(model_id="Qwen/Qwen3-8B"), [option()])
    fp8 = compile_serving_plan(
        m, PlanRequest(model_id="Qwen/Qwen3-8B", quant_preference="fp8"),
        [option()])
    assert plain["confidence"] == "high"
    assert fp8["candidates"][0]["online_fp8"] is True
    assert fp8["confidence"] == "medium"


class FakeFetch:
    """Answers from a dict by URL fragment; never touches a network."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    async def __call__(self, url, headers):
        self.calls.append(url)
        for fragment, answer in self.routes.items():
            if fragment in url:
                if isinstance(answer, Exception):
                    raise answer
                return answer
        return 404, {}


@pytest.mark.parametrize("config_answer", [
    (429, None), (503, None), TimeoutError("slow")])
def test_a_config_that_failed_to_load_is_retried_after_the_short_ttl(
        config_answer):
    # compiler-math#13: the repo answered, config.json did not. That was
    # reachable=True, so "architecture unknown" was cached ten minutes.
    fx = FIXTURES["Qwen/Qwen3-8B"]
    now = [0.0]
    fetch = FakeFetch({"/api/models/": (200, fx["api"]),
                       "config.json": config_answer})
    insp = ModelInspector(fetch=fetch, clock=lambda: now[0])
    first = asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert first["reachable"] is True
    assert first["config_available"] is False
    assert first["num_key_value_heads"] is None
    fetch.routes["config.json"] = (200, fx["config"])      # HF recovers
    now[0] += 30
    assert asyncio.run(insp.inspect("Qwen/Qwen3-8B"))["cached"] is True
    now[0] += 31                                            # past 60 s
    healed = asyncio.run(insp.inspect("Qwen/Qwen3-8B"))
    assert healed["cached"] is False
    assert healed["num_key_value_heads"] == 8


def test_a_repo_with_no_config_is_a_settled_answer_for_the_full_ttl():
    # A GGUF repo has no config.json (404): nothing to retry.
    fx = FIXTURES[GGUF]
    now = [0.0]
    fetch = FakeFetch({"/api/models/": (200, fx["api"]),
                       "config.json": (404, None)})
    insp = ModelInspector(fetch=fetch, clock=lambda: now[0])
    asyncio.run(insp.inspect(GGUF))
    calls = len(fetch.calls)
    now[0] += 300
    assert asyncio.run(insp.inspect(GGUF))["cached"] is True
    assert len(fetch.calls) == calls
