"""The shelf of the Jobs page (Phase 586): a year old, without Amazon's Ergo, and
eighteen chips in a heap that did not say what they cost."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from app import localmodels, mcp_server
from app.dispatcher import coerce_parameters
from app.harness.tools import manifold_ops
from app.estimates import model_fit
from app.hf_lookup import FixtureInspector, normalize_quantization, parse_model_metadata
from app.local_runners import validate_model_spec
from app.main import create_app
from app.model_catalog import (
    LOCAL_PRESETS, MODEL_PRESETS, SIZES, STUDENT_PRESETS, machines_for,
    models_to_start_with, presets, sizes)
from app.model_compiler import (
    RECIPES, HardwareOption, PlanRequest, compile_serving_plan, gguf_fit, match_recipe)
from app.templates import load_templates
from tests.conftest import make_settings
from tests.test_premerge_bridge import bridge  # noqa: F401 - a fixture
from tests.test_provider_toggle import use_mock_gcp

REPO = Path(__file__).parents[2]


def test_every_group_has_a_model_to_begin_with():
    assert {p["tier"] for p in MODEL_PRESETS} == {s["tier"] for s in SIZES}
    for size in SIZES:
        group = [p for p in MODEL_PRESETS if p["tier"] == size["tier"]]
        assert [p.get("recommended", False) for p in group] == [
            True] + [False] * (len(group) - 1), size["tier"]
        for preset in group:
            assert preset.get("parameters", {}).get("tensor_parallel", 1) == size["gpus"]


def test_what_stands_beside_a_model_is_short_and_dated():
    for preset in MODEL_PRESETS + STUDENT_PRESETS:
        assert re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", preset["released"]), preset["label"]
        assert preset["license"]
    for preset in MODEL_PRESETS:        # it is read on the page, not in a tooltip
        assert len(preset["note"]) <= 100, preset["label"]
    ids = [p["model_id"] for p in MODEL_PRESETS]
    assert len(set(ids)) == len(ids) and "Amazon-FMR/Ergo" in ids


def test_what_vllm_shares_out_by_experts_is_filled_in_so():
    """Ergo has no other way, and the FP8 files of Qwen3.8 Flash Next do not start
    without it."""
    shared = {p["model_id"] for p in presets()
              if p["parameters"].get("enable_expert_parallel")}
    assert shared == {"Amazon-FMR/Ergo", "Qwen/Qwen3.8-Flash-Next-FP8",
                      "moonshotai/Kimi-K2.7-Code"}


def test_qwen_flash_next_is_known_by_its_type_and_by_its_name():
    for name, kind in (("somebody/copy", "qwen4_exp"), ("Qwen/Qwen3.8-Flash-Next", None)):
        assert match_recipe(name, kind)[0].prefer_expert_parallel
    assert not match_recipe("Qwen/Qwen3.8-27B", "qwen3_5")[0].prefer_expert_parallel
    assert not match_recipe("Qwen/Qwen3.8-27B", None)[0].prefer_expert_parallel
    assert sum("qwen4_exp" in recipe.model_types for recipe in RECIPES) == 1


# -- the same shelf for SGLang (Phase 601) ---------------------------------------


def test_sglang_has_only_what_its_own_cookbook_starts():
    shelf = presets("sglang")
    names = {p["model_id"] for p in shelf}
    assert "openai/gpt-oss-20b" in names and names < {p["model_id"] for p in presets()}
    # An image of its own, the Python from its repo, eight GPUs, no word about it.
    assert not names & {"Amazon-FMR/Ergo", "moonshotai/Kimi-K2.7-Code", "openai/gpt-oss-120b",
                        "RedHatAI/Qwen3.8-27B-INT4", "openbmb/MiniCPM5-15B-A2.5B-GPTQ"}
    assert not any("sglang" in p for p in shelf + presets())
    for size in sizes("sglang"):
        group = [p for p in shelf if p["tier"] == size["tier"]]
        assert [p["model_id"] for p in group if p.get("recommended")][1:] == [], size
        assert any(p.get("recommended") for p in group), size
        for preset in group:
            assert preset["parameters"].get("tensor_parallel", 1) == size["gpus"]
    assert len(sizes("sglang")) == 4 and sizes() == SIZES


def test_a_click_fills_in_what_sglang_calls_it():
    template = load_templates(REPO / "templates")[0]["sglang-serve"]
    said = {}
    for preset in presets("sglang"):
        coerce_parameters(template, {"model_id": preset["model_id"], **preset["parameters"]})
        said[preset["model_id"]] = preset["parameters"]
    assert said["openai/gpt-oss-20b"] == {
        "tool_call_parser": "gpt-oss", "reasoning_parser": "gpt-oss"}
    assert said["zai-org/GLM-5.3"] == {
        "tool_call_parser": "glm47", "reasoning_parser": "glm45", "tensor_parallel": 8,
        "mem_fraction_static": 0.8}


def test_the_page_asks_about_one_engine(client):
    shelf = client.get("/model-presets?engine=sglang").json()
    assert {p["tier"] for p in shelf["presets"]} == {s["tier"] for s in shelf["sizes"]}
    told = client.get("/model-presets/machines?engine=sglang").json()
    assert set(told["largest"].values()) <= {s["tier"] for s in shelf["sizes"]}
    # Eight H100 have no group of their own there, and run what one of them runs.
    eight = {"h100": machine("H100 (80 GB SXM5)", 8, 31.92)}
    assert machines_for(eight)["largest"] == {"h100": "8x H100 640GB"}
    assert machines_for(eight, "sglang")["largest"] == {"h100": "H100 80GB"}
    assert client.get("/model-presets?engine=ollama").status_code == 422


# -- and for llama.cpp (Phase 603) -------------------------------------------------


def test_llama_cpp_has_files_that_name_their_size():
    template = load_templates(REPO / "templates")[0]["llamacpp-serve"]
    shelf = presets("llamacpp")
    for preset in shelf:
        assert "GGUF" in preset["model_id"].upper() and preset["model_id"].count(":") == 1
        coerce_parameters(template, {"model": preset["model_id"], **preset["parameters"]})
        assert len(preset["note"]) <= 100 and preset["license"]
        assert re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", preset["released"])
    for size in sizes("llamacpp"):
        group = [p for p in shelf if p["tier"] == size["tier"]]
        assert [p.get("recommended", False) for p in group] == [True] + [False] * (len(group) - 1)
    assert [s["tier"] for s in sizes("llamacpp")] == ["A10 24GB", "A100 40GB", "H100 80GB"]


def test_whoever_leaves_the_program_to_manifold_sees_what_only_llama_cpp_runs(client):
    """Phase 611: the form that rents a machine had the models of vLLM only, so the
    newest one for a single GPU stood under one job, where nobody looks for it."""
    whole = client.get("/model-presets?engine=auto").json()
    added = whole["presets"][len(presets()):]
    assert whole["presets"][:len(presets())] == presets()
    assert [p["model_id"] for p in added] == [
        "meta-models/Muse-Glimmer-1.5-30B-GGUF:Q4_K",
        "ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M", "ggml-org/Qwen4-35B-A3B-GGUF:Q8_0"]
    # One is recommended in each group, as on every shelf, and each says what runs it.
    assert not any(p["recommended"] for p in added)
    assert all("llama.cpp" in p["note"] for p in added)
    # Whatever vLLM's shelf has under another name is not shown twice.
    names = {p["label"].split(" (")[0].split(",")[0] for p in presets()}
    assert not names & {p["label"].split(",")[0] for p in added}
    assert whole["sizes"] == client.get("/model-presets").json()["sizes"]
    # The shelf of one program says what it lacks because only llama.cpp runs it (Phase 615).
    for engine, lacks in (("vllm", 3), ("sglang", 3), ("llamacpp", 0), ("auto", 0)):
        shelf = client.get(f"/model-presets?engine={engine}").json()
        assert len(shelf["only_llamacpp"]) == lacks
        # Each stands below a group of that shelf, or nobody would see it.
        assert {p["tier"] for p in shelf["only_llamacpp"]} <= {s["tier"] for s in shelf["sizes"]}
    machines = "/model-presets/machines?provider=lambda&engine="
    assert client.get(f"{machines}auto").json() == client.get(f"{machines}vllm").json()


def test_the_form_checks_the_file_and_not_the_name(tmp_path):
    """A guess from "8B" said nothing about the quant that was chosen, and a share of
    the memory nothing about the conversation beside it."""
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env",
                     hf_inspect_fn=FixtureInspector().inspect)
    client = TestClient(app)

    def said(model):
        return client.get("/estimate/model-fit", params={
            "model": model, "instance_type": "gpu_1x_a10"}).json()

    small = said("bartowski/Qwen_Qwen3-8B-GGUF:Q4_K_M")
    assert small["verdict"] == "fits" and small["est_weights_gb"] == pytest.approx(5.0, abs=0.1)
    assert small["basis"].startswith("exact")
    large = said("bartowski/Qwen_Qwen3-8B-GGUF:Q8_0")
    assert large["est_weights_gb"] > 8
    # 84% of 40 GB. A share of the memory called that tight, and it holds a conversation.
    machine = HardwareOption(kind="launch", provider="lambda", instance_type="a100", gpus=1,
                             vram_per_gpu_gb=40, gpu_arch="ampere", price_usd_per_hour=2,
                             capacity="available", ram_gb=200)
    moe = parse_model_metadata("org/m-GGUF", {
        "siblings": [{"rfilename": "m-Q4_K_M.gguf", "size": 33_500_000_000}], "tags": ["gguf"],
        "gguf": {"architecture": "qwen4_moe", "context_length": 262_144}}, None)
    exact, verdict = gguf_fit(moe, "org/m-GGUF:Q4_K_M", [machine])
    # Nobody knows what this one keeps for each token, so the share decides after all.
    assert (exact["weights_gb"], verdict) == (33.5, "unknown")
    told = model_fit("org/m-GGUF:Q4_K_M", "a100", "A100 (40 GB)", exact=exact, vram_gb=40,
                     verdict=verdict)
    assert told["verdict"] == "tight"
    told = model_fit("org/m-GGUF:Q4_K_M", "a100", "A100 (40 GB)", exact=exact, vram_gb=40,
                     verdict="fits")
    assert (told["verdict"], told["note"]) == ("fits", "")
    # A file on the machine has no size that we could read from here.
    assert said("/data/models/mine-Q4_K_M.gguf")["verdict"] == "unknown"


# -- agents choose from it too (Phase 602) -------------------------------------


async def test_an_agent_that_names_no_model_is_told_the_current_ones(bridge):
    """It took one it knew, which is as old as what it learned."""
    told = await mcp_server.plan_model_deployment()
    assert [m["model_id"] for m in told["models"]] == [p["model_id"] for p in presets("auto")]
    first = told["models"][0]
    assert first["gpus"] == "1x 24 GB (like A10)" and first["recommended"] and first["about"]
    assert "plan_model_deployment" in told["next"] and len(json.dumps(told)) < 6_000
    for engine in ("vllm", "sglang", "llamacpp"):
        of_one = await mcp_server.plan_model_deployment(engine_preference=engine)
        assert [m["model_id"] for m in of_one["models"]] == [
            p["model_id"] for p in presets(engine)]


async def test_a_list_that_did_not_come_is_not_an_empty_one(monkeypatch):
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(500, json={"detail": "broken"})),
        base_url="http://test"))
    told = await mcp_server.plan_model_deployment()
    assert "broken" in told["error"] and "models" not in told


def test_the_list_of_jobs_names_them_for_agent_sessions_and_autopilot():
    named = models_to_start_with("vllm-serve")["models_to_start_with"]
    assert list(named) == ["1x 24 GB", "1x 40 GB", "1x 80 GB", "8x 80 GB", "8x 180 GB"]
    for size, models in zip(SIZES, named.values()):
        first = next(p for p in presets() if p["model_id"] == models[0])
        assert first["recommended"] and first["tier"] == size["tier"]
    assert sum(map(len, named.values())) == len(MODEL_PRESETS)
    assert models_to_start_with("sglang-serve")["models_to_start_with"]["1x 24 GB"][0] == (
        "openai/gpt-oss-20b")
    assert models_to_start_with("whisper-batch") == {}


async def test_both_lists_of_jobs_carry_them(client):
    autopilot = client.app.state.autopilot
    of_autopilot = await autopilot._act_list_templates({})
    ctx = SimpleNamespace(services=SimpleNamespace(templates=autopilot.templates))
    of_sessions = await manifold_ops._list_templates(ctx, {}, "owner")
    for told in (of_autopilot, of_sessions):
        with_models = {t["name"] for t in told["templates"] if "models_to_start_with" in t}
        assert with_models == {"vllm-serve", "sglang-serve", "llamacpp-serve"}


def machine(about, gpus, price, **more):
    return {"gpu_description": about, "description": f"{gpus}x {about}",
            "price_usd_per_hour": price, "specs": {"gpus": gpus}, **more}


def test_each_group_names_the_cheapest_machine_that_runs_it():
    told = machines_for({
        "a10": machine("A10 (24 GB PCIe)", 1, 1.29),
        "a100": machine("A100 (40 GB SXM4)", 1, 1.99),
        "a100-80": machine("A100 (80 GB SXM4)", 1, 2.79),
        "h100": machine("H100 (80 GB PCIe)", 1, 3.29),
        "arm": machine("GH200 (96 GB)", 1, 1.49, unsuitable="its processor is ARM"),
        "two": machine("A10 (24 GB PCIe)", 2, 1.00),
        "eight": machine("H100 (80 GB SXM5)", 8, 31.92),
        "none": machine("N/A", 0, 0.10),
        "old": machine("RTX 6000 (24 GB)", 1, 0.69),
        "unsaid": machine("Mystery", 1, 0.01)})
    assert {tier: m["instance_type"] for tier, m in told["cheapest"].items()} == {
        "A10 24GB": "a10", "A100 40GB": "a100",
        # vLLM's recipes for this group begin with the H100.
        "H100 80GB": "h100", "8x H100 640GB": "eight"}
    assert told["largest"] == {
        "a10": "A10 24GB", "a100": "A100 40GB", "a100-80": "A100 40GB",
        "h100": "H100 80GB", "two": "A10 24GB", "eight": "8x H100 640GB"}


def test_the_page_is_told_for_the_cloud_that_it_asks_about(client):
    shelf = client.get("/model-presets").json()
    assert [s["tier"] for s in shelf["sizes"]] == [s["tier"] for s in SIZES]
    of_lambda = client.get("/model-presets/machines").json()
    # An RTX A6000 has 48 GB and costs less than an A10.
    assert of_lambda["cheapest"]["A10 24GB"] == {
        "instance_type": "gpu_1x_a6000", "price_usd_per_hour": 1.09, "over_limit": None}
    assert of_lambda["largest"]["gpu_1x_a10"] == "A10 24GB"
    assert of_lambda["largest"]["gpu_1x_a6000"] == "A100 40GB"
    use_mock_gcp(client)
    of_google = client.get("/model-presets/machines?provider=gcp").json()
    assert of_google["cheapest"] and not set(of_google["largest"]) & set(of_lambda["largest"])


# -- models for this computer (Phase 587) -------------------------------------------


def test_what_is_offered_here_can_be_started_and_fits_a_computer():
    for preset in LOCAL_PRESETS:
        assert validate_model_spec(preset["model"]) == preset["model"]
        assert (preset["engine"] == "llamacpp") == (":" in preset["model"])
        assert preset["memory_gb"] in (8, 16, 32, 64) and len(preset["note"]) <= 80
        # A Mac lends about two thirds of its memory to a model.
        assert preset["size_gb"] < preset["memory_gb"] * 1.0737 * 0.7
    for engine in ("llamacpp", "mlx"):      # there is one for the smallest Mac
        assert min(p["memory_gb"] for p in LOCAL_PRESETS if p["engine"] == engine) == 8


def test_the_forms_are_told_how_much_memory_there_is(client, monkeypatch):
    monkeypatch.setattr(localmodels, "memory_gb", lambda: None)
    assert client.get("/local-presets").json() == {
        "presets": LOCAL_PRESETS, "memory_gb": None}


# -- a KV cache that the GPU cannot do ----------------------------------------------


@pytest.mark.parametrize("raw, asks", [
    ({"quant_method": "modelopt", "quant_algo": "NVFP4",
      "kv_cache_scheme": {"dynamic": False, "num_bits": 8, "type": "float"}}, True),
    ({"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8"}, True),
    ({"quant_method": "modelopt", "quant_algo": "NVFP4", "kv_cache_quant_algo": None}, False),
    # vLLM does not go by what stands there in files of any other kind.
    ({"quant_method": "compressed-tensors", "format": "pack-quantized",
      "kv_cache_scheme": {"num_bits": 8, "type": "float"}}, False)])
def test_whether_the_files_ask_for_an_fp8_kv_cache(raw, asks):
    assert normalize_quantization(raw).get("fp8_kv", False) is asks


@pytest.mark.parametrize("arch, kind", [
    ("ampere", "bfloat16"), ("hopper", "auto"), (None, "auto")])
def test_a_card_without_fp8_gets_the_cache_in_16_bits(arch, kind):
    """vLLM 0.36.0 ends at the start otherwise: "FP8 KV cache is not supported by the
    Triton attention backend [...] requires SM89+"."""
    model = {"model_id": "nvidia/x-NVFP4", "model_type": "qwen3_5_moe", "weights_gb": 20.0,
             "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
             "num_key_value_heads": 2, "head_dim": 256, "reachable": True,
             "quantization_config": {"method": "nvfp4", "quant_method": "modelopt",
                                     "bits": None, "fp8_kv": True}}
    plan = compile_serving_plan(
        model, PlanRequest(model_id=model["model_id"], engine_preference="vllm"),
        [HardwareOption(kind="launch", provider="lambda", instance_type="x", gpus=1,
                        vram_per_gpu_gb=80.0, gpu_arch=arch, price_usd_per_hour=1.0,
                        capacity="available")], require_fit=False)
    assert plan["candidates"][0]["kv_cache_dtype"] == kind


def test_an_export_of_agent_sessions_trains_a_student_from_the_list():
    """Four places name it, and all of them had a model of 2024 (Phase 589)."""
    import inspect

    from app import main, mcp_server
    from app.harness.distill_export import build_distillation_recipe
    named = {
        inspect.signature(build_distillation_recipe).parameters["student_base_model"].default,
        inspect.signature(mcp_server.export_capsules_to_dataset).parameters["student_base_model"].default,
        main.ExportDatasetRequest.model_fields["student_base_model"].default}
    page = (Path(__file__).resolve().parents[2] / "dashboard/components/ShootoutCapsulesPanel.tsx"
            ).read_text(encoding="utf-8")
    student, = named
    assert f'useState("{student}")' in page
    assert student in [s["model_id"] for s in STUDENT_PRESETS]


def test_a_model_above_the_limit_names_the_machine_that_would_run_it(tmp_path):
    """Amazon's Ergo needs a machine for $30 an hour. With a limit of $4 the list began
    with a dozen that are too small, and the one that fits was cut off (Phase 590)."""
    app = create_app(make_settings(tmp_path), mock=True, env_path=tmp_path / ".env")
    with TestClient(app) as client:
        plan = client.post("/models/plan", json={
            "model_id": "Amazon-FMR/Ergo", "workload": "agent", "provider": "all"}).json()
    assert plan["hardware"] is None and plan["deployable"] is False
    verdicts = [c["verdict"] for c in plan["candidates"]]
    assert verdicts[0] == "fits" and set(verdicts[1:]) >= {"no"}
    assert verdicts == sorted(verdicts, key=lambda v: v == "no")
    assert "over the hourly spend limit" in plan["candidates"][0]["blocked"]


def test_the_shelf_says_which_group_is_above_the_limit(client):
    cheapest = client.get("/model-presets/machines?provider=lambda").json()["cheapest"]
    for tier, machine in cheapest.items():
        said = machine["over_limit"]
        # The limit of these tests is $4 an hour.
        assert (said is None) == (machine["price_usd_per_hour"] <= 4.0), tier
        if said:
            assert f"${machine['price_usd_per_hour']:.2f}/hr" in said


def test_an_example_names_a_model_that_is_on_a_shelf():
    """The pages and guides went on with models from spring 2025 after the shelf had
    this year's (Phase 592). An example is what gets copied."""
    shelves = ({p["model_id"] for p in MODEL_PRESETS + STUDENT_PRESETS}
               | {p["model"].partition(":")[0] for p in LOCAL_PRESETS})
    texts = [*(REPO / "dashboard/app").rglob("*.tsx"), *(REPO / "dashboard/components").glob("*.tsx"),
             *(REPO / "docs").glob("*.md"), REPO / "config.yaml",
             REPO / "templates/llamacpp-serve.yaml", REPO / "backend/app/mcp_server.py"]
    example = re.compile(r'''(?:placeholder=|model_(?:id|ref)"?: |"model": |e\.g\. |quant \()"?'''
                         r"([A-Za-z][\w.-]+/[\w.-]*\w)")
    named = {(path.name, name) for path in texts
             for name in example.findall(path.read_text(encoding="utf-8"))
             if not name.startswith(("manifold/", "local/", "org/", "owner/", "outputs/"))}
    assert len(named) > 5
    assert {(where, name) for where, name in named if name not in shelves} == set()
