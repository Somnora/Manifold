"""Which file of a GGUF repo is the model (Phase 393).

The most downloaded one, unsloth/Qwen4-35B-A3B-GGUF, holds beside its model small
files that llama.cpp drafts tokens with. A plan took one of them, 0.24 GB with
Q4_K_M in its name, for the model of 35 GB, and chose the machine by that. In 17
of the 60 most downloaded repos the plan and llama-server meant different files,
and in 12 of these the server would have ended at once, on a machine that costs
money. The names and sizes here are from these repos (December 2026).
"""

import time

import pytest

from app import hf_lookup
from app.hf_lookup import _group_gguf, gguf_of_tag, least_download_gb, parse_model_metadata
from app.model_compiler import PlanRequest, _gguf_choice, compile_serving_plan
from tests.test_model_compiler import option


def siblings(**sizes_gb):
    return [{"rfilename": name.replace("|", "/") + ".gguf",
             "size": None if gb is None else round(gb * 1e9)} for name, gb in sizes_gb.items()]


def repo(sizes_gb, **more):
    return parse_model_metadata("org/m-GGUF", {
        "siblings": siblings(**sizes_gb), "tags": ["gguf"],
        "gguf": {"architecture": "qwen4_moe", "context_length": 262_144}, **more}, None)


def choice(sizes_gb, model_id="org/m-GGUF", **asked):
    return _gguf_choice(repo(sizes_gb), PlanRequest(model_id=model_id, **asked))


QWEN4 = {
    "BF16/Qwen4-35B-A3B-BF16-00001-of-00002": 71.85, "BF16/Qwen4-35B-A3B-BF16-00002-of-00002": 40.96,
    "MTP/dflash-Qwen4-35B-A3B-Q4_K_M": 0.24, "MTP/mtp-Qwen4-35B-A3B-BF16": 3.76,
    "MTP/mtp-Qwen4-35B-A3B-Q8_0": 2.01,
    "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002": 38.23, "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002": 21.76,
    "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S": 21.89,
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002": 23.66,
    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002": 11.52,
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL": 36.62,
    "mmproj-BF16": 0.9, "mmproj-F32": 1.79}


def test_the_plan_takes_the_model_and_not_what_is_beside_it():
    plan = compile_serving_plan(
        repo(QWEN4), PlanRequest(model_id="unsloth/Qwen4-35B-A3B-GGUF", workload="chat"),
        [option("gpu_1x_a10", vram=24.0, price=1.29), option("gpu_1x_h100_pcie", vram=80.0, price=3.29)])
    assert plan["parameters"]["model"] == "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M"
    assert {c["instance_type"]: c["verdict"] for c in plan["candidates"]}["gpu_1x_a10"] == "no"
    # Both parts, and the vision part that llama-server loads by itself.
    assert plan["weights_gb"] == pytest.approx(35.18 + 0.9)
    assert "the vision part (0.9 GB)" in plan["weights_basis"]


@pytest.mark.parametrize("name", [
    "mtp-M-Q8_0", "MTP/mtp-M-Q8_0", "dflash-M-Q8_0", "eagle3-M-Q8_0", "dspark/dspark-M-Q8_0",
    "imatrix-swiftfn-v1mix", "mmproj-M-Q8_0", "MMPROJ-Q8_0"])
def test_what_llama_cpp_never_takes_for_a_model_is_no_choice(name):
    assert _group_gguf(siblings(**{name: 2.0})) == []


def test_a_model_with_the_draft_part_inside_is_a_model():
    found, _ = choice({"M-MTP-Q4_K_M": 18.5, "M-FastMTP-32K-Q8_0": 30.0, "RVN-BF16-mtp": 55.0})
    assert (found["quant"], found["tag"], found["size_gb"]) == ("Q4_K_M", "Q4_K_M", 18.5)


@pytest.mark.parametrize("files, quant, tag", [
    ({"Muse-Glimmer-1.5-30B-NVFP4": 16.4}, "NVFP4", "NVFP4"),
    ({"M-UD-Q2_0-00001-of-00002": 40.0, "M-UD-Q2_0-00002-of-00002": 26.0}, "UD-Q2_0", "UD-Q2_0"),
    ({"Ternary-Bonsai-2-9B-PQ2_0": 2.7}, "PQ2_0", "PQ2_0"),
    # No quant in the name: the file is named, and asked for by its last word.
    ({"Ingot-II-Affine-9B": 6.0}, "Ingot-II-Affine-9B.gguf", "9B"),
    ({"Qwen3.8-27B-Ridge-3.7bpw": 12.0}, "Qwen3.8-27B-Ridge-3.7bpw.gguf", "7bpw"),
    ({"model.q4k": 5.0}, "model.q4k.gguf", "q4k"),
    ({"qwen2.5-7b_q4_k_m": 5.0}, "Q4_K_M", "7b_q4_k_m"),
    ({"birefnet": 0.4}, "birefnet.gguf", "birefnet"),
])
def test_the_server_is_asked_for_a_tag_that_it_finds(files, quant, tag):
    """A file whose quant we did not know was asked for as org/m:<file>.gguf, and
    llama-server found none and ended."""
    found, warnings = choice(files)
    assert (found["quant"], found["tag"], warnings) == (quant, tag, [])
    entries = repo(files)["gguf_files"]
    assert gguf_of_tag(entries, tag) is entries[0]


def test_of_two_files_with_one_quant_the_first_is_what_the_server_loads():
    files = {"base/ace-step-base-q8_0": 6.19, "dramabox/dramabox-q8_0": 18.94,
             "ace-step-q4_0": 3.0}
    tags = {e["files"][0]: e["tag"] for e in repo(files)["gguf_files"]}
    assert tags == {"base/ace-step-base-q8_0.gguf": "Q8_0", "ace-step-q4_0.gguf": "Q4_0",
                    "dramabox/dramabox-q8_0.gguf": None}
    assert choice(files)[0]["size_gb"] == 6.19


@pytest.mark.parametrize("asked", [
    {"model_id": "org/m-GGUF:Q4_K_M"}, {"model_id": "org/m-GGUF:q4_k_m"},
    {"quant_preference": "Q4_K_M"}])
def test_a_quant_that_is_asked_for_is_read_as_the_server_reads_it(asked):
    """Q4_K_M loads Unsloth's UD-Q4_K_M. We said that it is not in the repo."""
    found, warnings = choice(QWEN4, **asked)
    assert found["size_gb"] == 35.18 and found["tag"].upper() == "Q4_K_M" and not warnings


def test_a_quant_that_is_not_there_is_said():
    found, (warning,) = choice(QWEN4, model_id="org/m-GGUF:Q6_K")
    assert found["quant"] == "UD-Q4_K_M"
    assert warning.startswith("quant Q6_K is not in this repo (has BF16, Q8_0, UD-IQ1_S,")


def test_a_draft_under_another_name_is_not_picked_by_default():
    """llama.cpp would take it for the model, so its size is what gives it away."""
    files = {"Ternary-Bonsai-2-9B-DFlash2-Q8_0": 0.2, "Ternary-Bonsai-2-9B-PQ2_0": 2.7}
    assert choice(files)[0]["tag"] == "PQ2_0"
    found, _ = choice(files, model_id="org/m-GGUF:Q8_0")
    assert found["size_gb"] == 0.2                # asked for, and that is what loads


@pytest.mark.parametrize("model, others, file", [
    ("M-Q4_K_M", {"mmproj-BF16": 0.9, "mmproj-F32": 1.8}, "mmproj-BF16.gguf"),
    ("M-Q4_K_M", {"mmproj-M-BF16": 3.85, "mmproj-M-Q4_K_M": 1.66}, "mmproj-M-Q4_K_M.gguf"),
    ("M-BF16", {"mmproj-M-BF16": 3.85, "mmproj-M-Q4_K_M": 1.66}, "mmproj-M-BF16.gguf"),
    ("q4/M-Q4_K_M", {"mmproj-Q4_K_M": 1.0, "q4/mmproj-F16": 0.9}, "q4/mmproj-F16.gguf"),
    ("M-Q4_K_M", {"other/mmproj-F16": 0.9}, None),
])
def test_the_vision_part_is_the_one_that_the_server_takes(model, others, file):
    [entry] = _group_gguf(siblings(**{model: 16.0}, **others))
    assert (entry["projector"] and entry["projector"]["file"]) == file


def test_a_vision_part_of_unknown_size_leaves_the_sum_unknown():
    meta = repo({"M-Q4_K_M": 16.0, "mmproj-F16": None})
    assert least_download_gb(meta, "org/m-GGUF:Q4_K_M") is None
    plan = compile_serving_plan(meta, PlanRequest(model_id="org/m-GGUF"), [option()])
    assert plan["weights_gb"] is None


def test_a_repo_with_nothing_but_helpers_is_said():
    meta = repo({"mtp-M-Q8_0": 2.0})
    assert meta["is_gguf"] is True
    plan = compile_serving_plan(meta, PlanRequest(model_id="org/m-GGUF"), [option()])
    assert plan["engine"] == "llamacpp" and plan["weights_gb"] is None
    assert any("the server will not start" in w for w in plan["warnings"])


@pytest.mark.parametrize("ref, gb", [
    ("org/m", 36.08), ("org/m:Q4_K_M", 36.08), ("org/m:UD-Q4_K_XL", 37.52), ("org/m:Q2_K", None)])
def test_what_the_server_downloads(ref, gb):
    assert least_download_gb(repo(QWEN4), ref) == gb


def test_a_repo_with_thousands_of_files_is_read_quickly():
    many = siblings(**{f"v{i}/M-part{i}-Q{i % 7 + 2}_K_M": 1.0 for i in range(3_000)})
    started = time.process_time()
    assert len(_group_gguf(many)) == 3_000
    assert time.process_time() - started < 5


# -- a GGUF repo that holds other files as well (Phase 394) ------------------

def beside(*names, **sizes_gb):
    """The metadata of a repo with these files beside its GGUF ones."""
    meta = parse_model_metadata("org/m-GGUF", {
        "siblings": siblings(**sizes_gb) + [{"rfilename": n, "size": 60_000_000} for n in names],
        "safetensors": {"parameters": {"BF16": 30_000_000}, "total": 30_000_000},
        "gguf": {"architecture": "qwen4exp", "total": 56_000_000_000, "context_length": 262_144}},
        None)
    return meta, lambda **asked: compile_serving_plan(
        meta, PlanRequest(**{"model_id": "org/m-GGUF", **asked}),
        [option("gpu_1x_h100_pcie", vram=80.0, price=3.29)])


@pytest.mark.parametrize("name", [
    "adapter_model.safetensors", "bf16/model-00001-of-00033.safetensors",
    "dflash2/model.safetensors", "default-voice.safetensors"])
def test_a_safetensors_file_beside_the_model_does_not_make_it_one_for_vllm(name):
    """The second most downloaded GGUF repo holds a LoRA. The plan was a vLLM server
    with 0.06 GB of weights, and vLLM finds no config.json there and ends."""
    meta, plan = beside(name, "README.md", **{"M-Q4_K_M": 38.58})
    assert meta["is_gguf"] is True
    assert (meta["weights_gb"], meta["params_b"]) == (None, 56.0)    # and not the LoRA's
    got = plan()
    assert (got["engine"], got["weights_gb"]) == ("llamacpp", 38.58)
    assert got["parameters"]["model"] == "org/m-GGUF:Q4_K_M"


@pytest.mark.parametrize("config", ["config.json", "params.json"])
def test_a_repo_with_both_forms_is_served_by_vllm_unless_the_gguf_is_asked_for(config):
    meta, plan = beside(config, "model.safetensors", **{"M-Q4_K_M": 38.58})
    assert meta["is_gguf"] is False
    assert plan()["engine"] == "vllm"
    for asked in ({"model_id": "org/m-GGUF:Q4_K_M"}, {"engine_preference": "llamacpp"}):
        got = plan(**asked)
        assert (got["engine"], got["weights_gb"]) == ("llamacpp", 38.58)
        assert got["parameters"]["model"] == "org/m-GGUF:Q4_K_M"
        assert not any("has none" in w for w in got["warnings"])


@pytest.mark.parametrize("extra, gb", [([], None), (["config.json"], 0.1)])
async def test_the_size_in_the_launch_form_is_not_that_of_a_lora(extra, gb, monkeypatch):
    names = ["M-Q4_K_M.gguf", "adapter_model.safetensors", *extra]

    async def fetch(url, headers):
        return 200, {"siblings": [{"rfilename": n, "size": 100_000_000} for n in names],
                     "safetensors": {"parameters": {"BF16": 50_000_000}, "total": 50_000_000}}
    monkeypatch.setattr(hf_lookup, "_httpx_fetch", fetch)
    found = await hf_lookup.lookup_weights_gb("org/m-GGUF")
    assert (found and found["weights_gb"]) == gb


def test_a_repo_without_any_gguf_stays_what_it_was():
    meta, plan = beside("config.json", "model.safetensors")
    assert meta["is_gguf"] is False and plan()["engine"] == "vllm"
    got = plan(engine_preference="llamacpp")
    assert got["engine"] == "vllm" and any("has none" in w for w in got["warnings"])


@pytest.mark.parametrize("files, model_id, quant", [
    # GLM-5.3 Flash: whoever named none got Q2_K_S, the crudest one of the three.
    ({"M-Q2_K_S": 110.0, "M-Q2_K": 133.8, "M-Q4_K": 181.4}, "org/m-GGUF", "Q4_K"),
    ({"M-Q2_K_S": 110.0, "M-Q2_K": 133.8, "M-Q4_K": 181.4}, "org/m-GGUF:Q4_K_M", "Q4_K"),
    # Qwen3.8 Flash Next: 8 bits for somebody who asked for 4.
    ({"M-IQ4_NL": 102.0, "M-NVFP4": 128.6, "M-Q2_K": 83.1, "M-Q8_0": 162.6},
     "org/m-GGUF:Q4_K_M", "IQ4_NL"),
    ({"M-Q2_K": 10.0, "M-Q3_K_L": 14.0, "M-Q3_K_S": 12.0}, "org/m-GGUF", "Q3_K_L"),
    ({"M-Q2_K": 10.0, "M-Q3_K_S": 12.0}, "org/m-GGUF:Q8_0", "Q3_K_S"),
    ({"M-Q4_K_M": 5.0, "M-Q5_K_M": 6.0, "M-F16": 16.0}, "org/m-GGUF:BF16", "F16")])
def test_the_nearest_size_is_taken_and_not_the_first_by_name(files, model_id, quant):
    """Phase 603."""
    found, warnings = choice(files, model_id)
    assert found["quant"] == quant
    assert bool(warnings) == (":" in model_id)
