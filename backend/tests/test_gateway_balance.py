"""Replica choice (Phase 116): /metrics parsing, prefix affinity,
rendezvous hashing and load shedding. Pure."""

import pytest

from app import gateway_balance as gb

ReplicaLoad = gb.ReplicaLoad

VLLM = """
# HELP vllm:num_requests_running Number of requests currently running on GPU.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="Qwen/Qwen3-8B"} 3.0
# TYPE vllm:num_requests_waiting gauge
vllm:num_requests_waiting{engine="0",model_name="Qwen/Qwen3-8B"} 1.0
# TYPE vllm:kv_cache_usage_perc gauge
vllm:kv_cache_usage_perc{engine="0",model_name="Qwen/Qwen3-8B"} 0.42
vllm:prompt_tokens_total{engine="0",model_name="Qwen/Qwen3-8B"} 123456.0
"""

VLLM_DP = """
vllm:num_requests_running{engine="0",model_name="m"} 2.0
vllm:num_requests_running{engine="1",model_name="m"} 5.0
vllm:num_requests_waiting{engine="0",model_name="m"} 0.0
vllm:num_requests_waiting{engine="1",model_name="m"} 4.0
vllm:gpu_cache_usage_perc{engine="0",model_name="m"} 0.10
vllm:gpu_cache_usage_perc{engine="1",model_name="m"} 0.95
"""

SGLANG = """
sglang:num_running_reqs{model_name="m"} 7.0
sglang:num_queue_reqs{model_name="m"} 12.0
sglang:token_usage{model_name="m"} 0.88
sglang:cache_hit_rate{model_name="m"} 0.5
"""

LLAMACPP = """
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
llamacpp:kv_cache_usage_ratio 0.25 1700000000000
"""


def test_parse_vllm_sglang_and_llamacpp_pages():
    assert gb.parse_prometheus_load(VLLM) == ReplicaLoad(3.0, 1.0, 0.42)
    assert gb.parse_prometheus_load(SGLANG) == ReplicaLoad(7.0, 12.0, 0.88)
    assert gb.parse_prometheus_load(LLAMACPP) == ReplicaLoad(1.0, 0.0, 0.25)


def test_several_engines_sum_requests_and_take_the_fullest_cache():
    assert gb.parse_prometheus_load(VLLM_DP) == ReplicaLoad(7.0, 4.0, 0.95)


@pytest.mark.parametrize("text", ["", "   \n", "# only comments\n",
                                  "unrelated_metric 5\n", "garbage{ 1\n",
                                  "vllm:num_requests_running NaN\n",
                                  "vllm:num_requests_waiting +Inf\n",
                                  "vllm:num_requests_waiting\n"])
def test_a_page_that_says_nothing_yields_unknown_not_zero(text):
    load = gb.parse_prometheus_load(text)
    assert load == ReplicaLoad(None, None, None)
    assert load.known is False


def test_a_usage_value_that_is_not_a_fraction_is_dropped_not_rescaled():
    load = gb.parse_prometheus_load(
        "vllm:num_requests_waiting 0\nvllm:kv_cache_usage_perc 87.5\n")
    assert load == ReplicaLoad(None, 0.0, None)
    assert load.known is True            # the waiting count is still real


def test_none_text_is_unknown():
    assert gb.parse_prometheus_load(None) == ReplicaLoad()


# -- affinity ---------------------------------------------------------------------


def payload(system="You are an agent.", first="fix the bug", extra=(),
            tools=("Read", "Bash")):
    return {"model": "m",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": first},
                         *extra],
            "tools": [{"type": "function", "function": {"name": t}}
                      for t in tools]}


def test_affinity_is_stable_across_the_turns_of_one_session():
    turn1 = payload()
    turn2 = payload(extra=[{"role": "assistant", "content": "looking"},
                           {"role": "user", "content": "and the tests?"}])
    assert gb.affinity_key(turn1) == gb.affinity_key(turn2)


def test_affinity_differs_between_sessions_and_setups():
    base = gb.affinity_key(payload())
    assert gb.affinity_key(payload(first="write docs")) != base
    assert gb.affinity_key(payload(system="You are a poet.")) != base
    assert gb.affinity_key(payload(tools=("Read",))) != base


def test_an_explicit_client_key_wins():
    a = gb.affinity_key(payload(), explicit="conv-1")
    b = gb.affinity_key(payload(first="something else"), explicit="conv-1")
    assert a == b != gb.affinity_key(payload())
    assert gb.affinity_key(payload(), explicit="conv-2") != a


def test_affinity_reads_content_parts_and_survives_junk():
    parts = payload(first=[{"type": "text", "text": "fix the bug"},
                           {"type": "image_url", "image_url": {"url": "u"}}])
    assert gb.affinity_key(parts) == gb.affinity_key(payload())
    assert gb.affinity_key({}) == gb.affinity_key({"messages": ["x", None]})


# -- rendezvous -----------------------------------------------------------------------


REPLICAS = ["i-a:8080", "i-b:8080", "i-c:8080"]


def test_home_is_deterministic_and_order_independent():
    key = gb.affinity_key(payload())
    assert gb.home_replica(key, REPLICAS) == gb.home_replica(
        key, list(reversed(REPLICAS)))


def test_removing_a_replica_only_moves_its_own_sessions():
    keys = [gb.affinity_key(payload(first=f"task {i}")) for i in range(200)]
    before = {k: gb.home_replica(k, REPLICAS) for k in keys}
    assert set(before.values()) == set(REPLICAS)       # sessions spread out
    survivors = REPLICAS[:2]
    for k in keys:
        if before[k] in survivors:
            assert gb.home_replica(k, survivors) == before[k]


# -- the decision ----------------------------------------------------------------------


def key_homed_on(replica):
    for i in range(1000):
        key = gb.affinity_key(payload(first=f"probe {i}"))
        if gb.home_replica(key, REPLICAS) == replica:
            return key
    raise AssertionError("no key found")


IDLE = ReplicaLoad(0.0, 0.0, 0.10)


def test_single_replica_is_the_only_choice():
    b = gb.choose_replica(["i-a:8080"], "k", {})
    assert b.order == ("i-a:8080",) and not b.spilled


def test_healthy_home_keeps_the_session():
    key = key_homed_on("i-b:8080")
    b = gb.choose_replica(REPLICAS, key, {r: IDLE for r in REPLICAS})
    assert b.order[0] == b.home == "i-b:8080"
    assert not b.spilled and b.reason == "prefix affinity"
    assert set(b.order) == set(REPLICAS) and len(b.order) == 3


def test_waiting_queue_spills_to_the_least_loaded_replica():
    key = key_homed_on("i-a:8080")
    loads = {"i-a:8080": ReplicaLoad(8.0, 5.0, 0.50),
             "i-b:8080": ReplicaLoad(4.0, 1.0, 0.30),
             "i-c:8080": ReplicaLoad(1.0, 0.0, 0.20)}
    b = gb.choose_replica(REPLICAS, key, loads)
    assert b.spilled and b.home == "i-a:8080"
    assert b.order[0] == "i-c:8080"
    assert "5 requests waiting" in b.reason
    assert set(b.order) == set(REPLICAS)


def test_kv_pressure_spills_even_with_an_empty_queue():
    key = key_homed_on("i-a:8080")
    loads = {"i-a:8080": ReplicaLoad(2.0, 0.0, 0.97),
             "i-b:8080": ReplicaLoad(2.0, 0.0, 0.40),
             "i-c:8080": ReplicaLoad(2.0, 0.0, 0.60)}
    b = gb.choose_replica(REPLICAS, key, loads)
    assert b.spilled and b.order[0] == "i-b:8080"
    assert "KV cache 97% full" in b.reason


def test_thresholds_are_parameters():
    key = key_homed_on("i-a:8080")
    loads = {"i-a:8080": ReplicaLoad(1.0, 1.0, 0.50),
             "i-b:8080": IDLE, "i-c:8080": IDLE}
    assert not gb.choose_replica(REPLICAS, key, loads).spilled
    assert gb.choose_replica(REPLICAS, key, loads, shed_waiting=1.0).spilled
    assert gb.choose_replica(REPLICAS, key, loads,
                             shed_kv_usage=0.5).spilled


def test_unknown_metrics_never_trigger_or_receive_a_spill():
    key = key_homed_on("i-a:8080")
    # Home unreadable: nothing says it is saturated, so it keeps the session.
    b = gb.choose_replica(REPLICAS, key, {"i-a:8080": None,
                                          "i-b:8080": IDLE, "i-c:8080": IDLE})
    assert b.order[0] == "i-a:8080" and not b.spilled
    # Home saturated, the others unreadable: they are not assumed idle.
    busy = ReplicaLoad(9.0, 9.0, 0.99)
    b = gb.choose_replica(REPLICAS, key, {"i-a:8080": busy})
    assert b.order[0] == "i-a:8080" and not b.spilled
    assert "no other replica is known to be in better shape" in b.reason
    b = gb.choose_replica(REPLICAS, key, {
        "i-a:8080": busy, "i-b:8080": ReplicaLoad(3.0, None, None),
        "i-c:8080": None})
    assert not b.spilled          # a running count alone is not a shed signal


def test_a_saturated_replica_is_not_a_spill_target():
    key = key_homed_on("i-a:8080")
    busy = ReplicaLoad(9.0, 9.0, 0.50)
    b = gb.choose_replica(REPLICAS, key, {
        "i-a:8080": busy, "i-b:8080": busy, "i-c:8080": IDLE})
    assert b.spilled and b.order[0] == "i-c:8080"
    b = gb.choose_replica(REPLICAS, key, {r: busy for r in REPLICAS})
    assert not b.spilled and b.order[0] == "i-a:8080"


def test_a_spilled_session_goes_to_the_same_place_each_time():
    key = key_homed_on("i-a:8080")
    loads = {"i-a:8080": ReplicaLoad(9.0, 9.0, 0.50),
             "i-b:8080": IDLE, "i-c:8080": IDLE}
    first = gb.choose_replica(REPLICAS, key, loads).order[0]
    assert all(gb.choose_replica(list(reversed(REPLICAS)), key,
                                 loads).order[0] == first for _ in range(5))


def test_saturated_explains_itself_and_ignores_unknown():
    assert gb.saturated(None, shed_waiting=2, shed_kv_usage=0.9) is None
    assert gb.saturated(ReplicaLoad(5.0, None, None), shed_waiting=2,
                        shed_kv_usage=0.9) is None
    assert gb.saturated(ReplicaLoad(None, 2.0, None), shed_waiting=2,
                        shed_kv_usage=0.9) == "2 requests waiting (limit 2)"


def test_choose_replica_needs_a_replica():
    with pytest.raises(ValueError):
        gb.choose_replica([], "k", {})
