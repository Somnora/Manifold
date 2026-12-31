"""Model-fit preflight: weights-vs-VRAM sanity check from the model name.
Advisory only. Born from a 27B Int4 checkpoint OOMing a 24 GB A10."""

import pytest

from app.estimates import (
    model_fit,
    parse_model_params_b,
    parse_quant_bytes,
    parse_vram_gb,
)


def test_parse_params_from_common_names():
    assert parse_model_params_b("Qwen/Qwen3.5-27B-GPTQ-Int4") == 27
    assert parse_model_params_b("meta-llama/Llama-3.1-8B-Instruct") == 8
    assert parse_model_params_b("Qwen/Qwen2.5-0.5B-Instruct") == 0.5
    assert parse_model_params_b("mistralai/Mixtral-8x7B-v0.1") == 56
    assert parse_model_params_b("openai/whisper-large-v3") is None
    assert parse_model_params_b("gpt2") is None


def test_parse_quant_markers():
    assert parse_quant_bytes("Qwen3.5-27B-GPTQ-Int4")[1] == "4-bit"
    assert parse_quant_bytes("Llama-3.1-8B-AWQ")[1] == "4-bit"
    assert parse_quant_bytes("model-FP8-dynamic")[1] == "8-bit"
    assert parse_quant_bytes("Llama-3.1-8B-Instruct")[1] == "fp16/bf16"


def test_parse_vram_from_catalog_count_and_description():
    # Lambda shape: the catalog carries the count, the description the size.
    assert parse_vram_gb("gpu_1x_a10", "A10 (24 GB PCIe)", gpus=1) == 24
    assert parse_vram_gb("gpu_8x_a100_sxm4", "A100 (40 GB SXM4)",
                         gpus=8) == 320
    # GCP shape: the catalog carries both, no text needed.
    assert parse_vram_gb("a2-highgpu-8g", "", gpus=8, gpu_ram_gb=40) == 320
    # A count at the head of a description is read when the catalog is
    # silent; the instance-type NAME is never parsed (Phase 114).
    assert parse_vram_gb("anything", "8x A100 (40 GB SXM4)") == 320
    assert parse_vram_gb("cpu_4x_general", "4x CPU General (16 GiB)") is None


def test_the_type_name_is_never_parsed_for_a_gpu_count():
    """gpu_(N)x was Lambda's naming scheme read as a fact about hardware.
    With no catalog count and no count in the text the total is UNKNOWN -
    never quietly one GPU's worth."""
    assert parse_vram_gb("gpu_8x_a100_sxm4", "A100 (40 GB SXM4)") is None
    assert parse_vram_gb("a2-highgpu-8g", "A100 (40 GB)") is None


def test_vram_from_each_provider_catalog_shape():
    from app.estimates import vram_from_spec
    from app.providers.base import CloudInstanceTypeSpec
    from app.providers.gcp_provider import shelf_spec
    from app.providers import gcp_catalog

    lam = CloudInstanceTypeSpec(
        name="gpu_8x_a100_sxm4", description="8x A100 (40 GB SXM4)",
        vcpus=124, ram_gb=1800, gpus=8, gpu_type="A100 (40 GB SXM4)",
        gpu_ram_gb=0, price_cents_per_hour=1032, regions_available=[])
    assert vram_from_spec(lam) == 320
    g2_48 = shelf_spec(gcp_catalog.BY_NAME["g2-standard-48"], [])
    assert vram_from_spec(g2_48) == 4 * 24


def test_the_night_we_lost_27b_int4_does_not_fit_an_a10():
    fit = model_fit("Qwen/Qwen3.5-27B-GPTQ-Int4", "gpu_1x_a10",
                    "A10 (24 GB PCIe)", gpus=1)
    assert fit["verdict"] in ("tight", "no")
    assert fit["note"].endswith("The size is estimated from the model's name, so take this "
                                "as a hint.")
    assert "estimated from the model name" in fit["basis"]


def test_small_model_fits_and_says_nothing():
    fit = model_fit("Qwen/Qwen2.5-0.5B-Instruct", "gpu_1x_a10",
                    "A10 (24 GB PCIe)", gpus=1)
    assert fit["verdict"] == "fits"
    assert fit["note"] == ""


def test_27b_int4_fits_an_a100_40gb():
    fit = model_fit("Qwen/Qwen3.5-27B-GPTQ-Int4", "gpu_1x_a100_sxm4",
                    "A100 (40 GB SXM4)", gpus=1)
    assert fit["verdict"] == "fits"


def test_fp16_8b_on_a10_is_flagged_tight_or_fits():
    # 8B fp16 is ~17 GB in 24 GB: workable for batch, cramped for serving.
    fit = model_fit("meta-llama/Llama-3.1-8B-Instruct", "gpu_1x_a10",
                    "A10 (24 GB PCIe)", gpus=1)
    assert fit["verdict"] == "tight"


def test_unknown_size_or_gpu_gives_unknown_verdict():
    assert model_fit("openai/whisper-large-v3", "gpu_1x_a10",
                     "A10 (24 GB PCIe)", gpus=1)["verdict"] == "unknown"
    assert model_fit("Llama-3.1-8B", "gpu_1x_a10", "")["verdict"] == "unknown"


def test_route_reads_the_gcp_catalog_when_asked(client):
    """Phase 114: the route used to ask the Lambda client only, so every
    GCP type came back "unknown". The mock GCP shelf answers here."""
    from app.providers.gcp_provider import MockGCPProvider
    client.app.state.orchestrator.providers.register("gcp", MockGCPProvider())
    body = client.get("/estimate/model-fit", params={
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "instance_type": "g2-standard-4", "provider": "gcp",
    }).json()
    assert body["provider"] == "gcp"
    assert body["vram_gb"] == 24
    assert body["verdict"] == "fits"
    est = client.get("/estimate", params={
        "template": "gpu-smoke", "instance_type": "g2-standard-4",
        "provider": "gcp"}).json()
    assert est["provider"] == "gcp"
    # Priced from the GCP shelf (71c/hr) - this was always None before.
    assert est["cost_usd"] is not None


def test_route_refuses_an_unknown_provider(client):
    resp = client.get("/estimate/model-fit", params={
        "model": "x", "instance_type": "y", "provider": "azure"})
    assert resp.status_code == 400
    assert "azure" in resp.json()["detail"]


def test_route_resolves_gpu_description(client):
    resp = client.get("/estimate/model-fit", params={
        "model": "Qwen/Qwen3.5-27B-GPTQ-Int4",
        "instance_type": "gpu_1x_a10",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["verdict"] in ("tight", "no")

    unknown = client.get("/estimate/model-fit", params={
        "model": "some-model", "instance_type": "gpu_1x_a10",
    }).json()
    assert unknown["verdict"] == "unknown"


# -- exact sizes from the HF repo (gated-model coverage) --------------------------


def test_exact_override_beats_the_name_parse():
    from app.estimates import model_fit
    # The name says nothing ("my-cool-fork"), but the HF metadata does.
    fit = model_fit("acme/my-cool-fork", "gpu_1x_a10", "A10 (24 GB PCIe)",
                    gpus=1, exact={"params_b": 70.0, "weights_gb": 140.0,
                           "gated": True})
    assert fit["verdict"] == "no"
    assert fit["params_b"] == 70.0
    assert fit["est_weights_gb"] == 140.0
    assert "exact" in fit["basis"]


def test_a_size_without_a_parameter_count_is_enough():
    from app.estimates import model_fit
    fit = model_fit("acme/two-files", "gpu_1x_a10", "A10 (24 GB PCIe)", gpus=1,
                    exact={"params_b": None, "weights_gb": 25.4, "gated": False})
    assert fit["verdict"] == "no" and fit["params_b"] is None
    # The page said "estimated from the model name" below this one as well (Phase 593).
    assert fit["note"] == (
        "This model takes about 25 GB, and the machine has 24 GB of GPU memory. It will not "
        "start there. Choose a larger machine, or a smaller model or version of it.")


def test_no_exact_falls_back_to_name_parse():
    from app.estimates import model_fit
    fit = model_fit("Qwen/Qwen3-4B", "gpu_1x_a10", "A10 (24 GB PCIe)",
                    gpus=1, exact=None)
    assert fit["verdict"] == "fits"
    assert "estimated from the model name" in fit["basis"]


@pytest.mark.parametrize("safetensors, expected", [
    ({"parameters": {"BF16": 8_000_000_000, "F32": 1_000_000_000},
      "total": 9_000_000_000}, {"params_b": 9.0, "weights_gb": 20.0, "gated": True}),
    # Qwen3-32B-AWQ. Count x 4 bytes made 128 GB of it.
    ({"parameters": {"I32": 31_205_621_760, "BF16": 1_556_501_504},
      "total": 32_762_123_264, "totalFileSize": 19_325_613_342},
     {"params_b": 32.76, "weights_gb": 19.3, "gated": True}),
    ({"parameters": {"I32": 31_205_621_760}, "total": 31_205_621_760}, None),
    # Two files and no index: HuggingFace looks at the first only (Phase 383).
    ({"parameters": {"BF16": 6_030_574_592}, "total": 6_030_574_592,
      "totalFileSize": 12_061_281_600, "files": {
          "model.safetensors": 12_061_281_600, "dense.safetensors": 13_357_000_000}},
     {"params_b": None, "weights_gb": 25.4, "gated": True}),
    # The index would say which of them are loaded, and it cannot be read.
    ({"parameters": {"BF16": 6_030_574_592}, "total": 6_030_574_592,
      "totalFileSize": 12_061_281_600, "files": {
          "model.safetensors": 12_061_281_600, "dense.safetensors": 13_357_000_000,
          "model.safetensors.index.json": 215_459}}, None),
    # Mistral's own files only: HuggingFace states no size.
    ({"files": {"consolidated.safetensors": 48_000_000_000}},
     {"params_b": None, "weights_gb": 48.0, "gated": True})])
def test_hf_dtype_math(safetensors, expected):
    """The lookup takes the size of the files, or counts bytes where a count
    means something."""
    import asyncio
    import httpx
    from app import hf_lookup

    payload = {"gated": "auto", "safetensors": safetensors, "siblings": [
        {"rfilename": name, "size": size}
        for name, size in safetensors.get("files", {}).items()]}

    class FakeClient:
        def __init__(self, *a, **k): ...
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url, **kw):
            return httpx.Response(200, json=payload,
                                  request=httpx.Request("GET", url))

    orig = hf_lookup.httpx.AsyncClient
    hf_lookup.httpx.AsyncClient = FakeClient
    try:
        out = asyncio.run(hf_lookup.lookup_weights_gb("meta/gated-model"))
    finally:
        hf_lookup.httpx.AsyncClient = orig
    assert out == expected


@pytest.mark.parametrize("name, asked", [
    ("/data/models/merged", 0), ("merged", 0), ("", 0), ("a/../../x", 0), ("a/b?c=d", 0),
    ("org/model", 1)])
async def test_only_a_repo_is_looked_up(monkeypatch, name, asked):
    """A path has a slash too: it was sent to HuggingFace, with the token, whose
    "not found" looked like not having asked (Phase 448)."""
    from app import hf_lookup
    urls = []

    async def fetch(url, headers):
        urls.append(url)
        return 404, None
    monkeypatch.setattr(hf_lookup, "_httpx_fetch", fetch)
    assert await hf_lookup.lookup_weights_gb(name, "hf_x") is None
    assert len(urls) == asked
