"""An embedding model is planned and started as one (Phase 397)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.hf_lookup import ModelInspector, parse_model_metadata
from app.model_compiler import PlanRequest, compile_serving_plan, parsers_by_name
from app.templates import load_templates
from tests.test_model_compiler import flag, option, run_llamacpp

A10 = option("gpu_1x_a10", vram=24.0, arch="ada", price=1.29)
A100 = option("gpu_1x_a100", vram=40.0, arch="ampere", price=1.99)
WEIGHTS = {"rfilename": "model.safetensors", "size": 15_134_000_000}
QWEN3 = {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096,
         "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
         "head_dim": 128, "max_position_embeddings": 40960}
BERT = {"architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384,
        "num_hidden_layers": 6, "num_attention_heads": 12, "max_position_embeddings": 512}


def repo(name, *files, config=None, task=None, **api) -> dict:
    siblings = [f if isinstance(f, dict) else {"rfilename": f, "size": 90} for f in files]
    if config:
        siblings.append({"rfilename": "config.json", "size": 90})
    return parse_model_metadata(name, {"siblings": siblings, "pipeline_tag": task,
                                       "tags": [], **api}, config)


def gguf(name, kind, *files, task=None) -> dict:
    return repo(name, *({"rfilename": f, "size": 80_000_000} for f in files), task=task,
                gguf={"architecture": kind, "total": 137_000_000, "context_length": 2048})


def plan(model: dict, workload="agent", **asked) -> dict:
    return compile_serving_plan(model, PlanRequest(
        model_id=model["model_id"], workload=workload, **asked), [A10, A100])


@pytest.mark.parametrize("model, gives", [
    (repo("o/m", WEIGHTS, "modules.json", config=QWEN3, task="feature-extraction"), "embeddings"),
    (repo("o/m", WEIGHTS, "modules.json", config=QWEN3), "embeddings"),
    (repo("o/m", WEIGHTS, config=BERT, task="sentence-similarity"), "embeddings"),
    (repo("o/m", WEIGHTS, config=QWEN3, task="text-generation"), "text"),
    (repo("o/m", WEIGHTS, config=QWEN3), "text"),
    # A chat model whose architecture is called ...Model.
    (repo("o/m", WEIGHTS, config={**BERT, "architectures": ["ChatGLMModel"]},
          task="text-generation"), "text"),
    (repo("o/m", WEIGHTS, config={**BERT, "architectures": ["BertForSequenceClassification"]},
          task="text-ranking"), "scores"),
    (repo("o/m", WEIGHTS, config={**BERT, "architectures": ["DFlash2DraftModel"]}), "drafts"),
    (repo("o/m", WEIGHTS, config={**BERT, "architectures": [
        "Eagle2_5_VLForConditionalGeneration"]}), "text"),
    (repo("o/m", WEIGHTS), None),
    (gguf("o/nomic", "nomic-bert", "n.Q4_K_M.gguf"), "embeddings"),
    (gguf("Qwen/Qwen3-Embedding-8B-GGUF", "qwen3", "Qwen3-Embedding-8B-Q4_K_M.gguf"), "embeddings"),
    (gguf("o/Qwen3-8B-GGUF", "qwen3", "Qwen3-8B-Q4_K_M.gguf"), "text"),
    (gguf("o/bge-reranker-v2-m3-GGUF", "bert", "b-Q4_K_M.gguf"), "scores"),
    (gguf("o/DFlash2-GGUF", "dflash", "Qwen3.8-27B-DFlash2-Q8_0.gguf"), "drafts"),
    # HuggingFace read the draft, and the model lies beside it.
    (gguf("o/Bonsai", "dflash", "B-DFlash2-Q8_0.gguf", "B-Q2_0.gguf"), "text"),
])
def test_what_a_model_gives(model, gives):
    assert model["gives"] == gives


def test_vllm_starts_it_as_an_embedding_model():
    made = plan(repo("Qwen/Qwen3-Embedding-8B", WEIGHTS, "modules.json", config=QWEN3,
                     task="feature-extraction"))
    asked = made["parameters"]
    assert made["engine"] == "vllm" and made["deployable"] is True
    # vLLM: "may cause the engine to crash or produce incorrect outputs".
    assert asked["enable_prefix_caching"] is False and made["prefix_caching"] == "off"
    assert asked["max_context"] == -1
    assert asked["kv_cache_dtype"] == "auto"
    assert asked["reasoning_parser"] == ""
    assert made["hardware"]["instance_type"] == "gpu_1x_a10"
    assert made["model"]["gives"] == "embeddings"
    assert made["warnings"] == [
        "this is an embedding model: it answers at /v1/embeddings and cannot chat"]


def test_a_chat_model_keeps_all_of_that():
    made = plan(repo("Qwen/Qwen3-8B", WEIGHTS, config=QWEN3, task="text-generation"),
                workload="chat")
    assert made["parameters"]["enable_prefix_caching"] is True
    assert made["parameters"]["max_context"] == 8192
    assert made["parameters"]["reasoning_parser"] == "qwen3"


@pytest.mark.parametrize("asked", [{"engine_preference": "sglang"}, {"workload": "swarm"}])
def test_sglang_is_not_started_for_it(asked):
    made = plan(repo("o/m", WEIGHTS, "modules.json", config=QWEN3), **asked)
    assert made["engine"] == "vllm"


def test_a_reranker_says_that_the_gateway_has_no_place_for_it():
    made = plan(repo("BAAI/bge-reranker-v2-m3", WEIGHTS, task="text-ranking",
                     config={**BERT, "architectures": ["XLMRobertaForSequenceClassification"]}))
    assert made["parameters"]["enable_prefix_caching"] is False
    assert any("gives scores" in w for w in made["warnings"])
    there = plan(gguf("o/bge-reranker-GGUF", "bert", "b-Q4_K_M.gguf"))
    assert there["deployable"] is False and "gives scores" in there["warnings"][0]


@pytest.mark.parametrize("model", [
    repo("o/DFlash", WEIGHTS, config={**QWEN3, "architectures": ["DFlashDraftModel"]}),
    gguf("o/DFlash2-GGUF", "dflash", "Qwen3.8-27B-DFlash2-Q8_0.gguf")])
def test_a_draft_model_is_not_served_by_itself(model):
    made = plan(model)
    assert made["deployable"] is False
    assert "speculative_model" in made["warnings"][0]


def test_a_picture_classifier_without_an_architecture():
    made = plan(repo("timm/vit", WEIGHTS, config={"num_classes": 1000}, task="image-classification"))
    assert made["deployable"] is False
    assert "names no architecture" in made["warnings"][0]


def test_the_size_of_a_repo_with_the_older_files_only():
    """BAAI/bge-m3 has no safetensors."""
    model = repo("BAAI/bge-m3", {"rfilename": "pytorch_model.bin", "size": 2_271_145_830},
                 {"rfilename": "onnx/model.bin", "size": 9_000_000_000}, "modules.json",
                 config={**BERT, "architectures": ["XLMRobertaModel"]}, task="sentence-similarity")
    assert model["weights_gb"] == 2.27 and model["weights_basis"].startswith("exact")
    assert plan(model)["deployable"] is True


@pytest.mark.parametrize("limit, seen", [
    ((200, {"max_seq_length": 256}), 256), ((404, None), 512), ((200, {}), 512)])
async def test_the_longest_text_is_the_library_s(limit, seen):
    """all-MiniLM-L6-v2: 512 in its config, 256 in the file that vLLM goes by."""
    answers = {
        "https://huggingface.co/api/models/o/m?blobs=true": (200, {
            "siblings": [{"rfilename": n, "size": 9} for n in (
                "config.json", "modules.json", "sentence_bert_config.json", "model.safetensors")]}),
        "https://huggingface.co/o/m/resolve/main/config.json": (200, BERT),
        "https://huggingface.co/o/m/resolve/main/sentence_bert_config.json": limit}

    async def fetch(url, headers):
        return answers[url]

    model = await ModelInspector(fetch=fetch).inspect("o/m", "")
    assert model["gives"] == "embeddings"
    assert model["max_position_embeddings"] == seen


def test_its_name_asks_for_no_parser():
    assert parsers_by_name("Qwen/Qwen3-8B") is not None
    assert parsers_by_name("Qwen/Qwen3-Embedding-8B") is None


def test_llamacpp_is_told(tmp_path):
    """Without the switch it answers 501, and without the batch size 500 to a text of
    more than 512 tokens (tried with llama.cpp 1.1.1)."""
    templates, errors = load_templates(Path(__file__).parents[2] / "templates")
    assert not errors
    serve = next(t for t in (templates.values() if isinstance(templates, dict) else templates)
                 if t.name == "llamacpp-serve")
    made = plan(gguf("nomic-ai/nomic-embed-text-v1.5-GGUF", "nomic-bert", "n.Q4_K_M.gguf"),
                workload="chat")
    assert made["deployable"] is True or made["memory"] is None
    asked = {**made["parameters"], "ctx_size": 8192, "parallel": 4}
    assert asked["embeddings"] is True
    done, _ = run_llamacpp(serve, asked, tmp_path)
    args = done.stdout.splitlines()
    assert done.returncode == 0, done.stderr
    assert "--embeddings" in args
    assert flag(args, "--batch-size") == flag(args, "--ubatch-size") == "2048"
    plain, _ = run_llamacpp(serve, {"model": "o/m:Q4_K_M"}, tmp_path)
    assert "--embeddings" not in plain.stdout and "--ubatch-size" not in plain.stdout
