"""A model for something else than text, or of a kind that no server has code for, gets
no machine (Phase 400)."""

from __future__ import annotations

import pytest

from app.model_compiler import cannot_load
from tests.test_models_no_server_loads import WEIGHTS, plan, repo

CONFIG = {"rfilename": "config.json", "size": 900}


def model(architecture, kind=None, task=None, *files) -> dict:
    return repo(WEIGHTS, CONFIG, *files, task=task, config={
        "architectures": [architecture], "model_type": kind, "hidden_size": 768,
        "num_hidden_layers": 12, "num_attention_heads": 12, "max_position_embeddings": 514})


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("architecture, kind, task", [
    ("DetrForObjectDetection", "detr", "object-detection"),
    ("RTDetrV2ForObjectDetection", "rt_detr_v2", None),             # its name is enough
    ("ViTForImageClassification", "vit", "image-classification"),
    ("SegformerForSemanticSegmentation", "segformer", "image-segmentation"),
    ("Wav2Vec2ForCTC", "wav2vec2", "automatic-speech-recognition"),
    ("ChronosBoltModelForForecasting", "t5", "time-series-forecasting"),
    ("RobertaForQuestionAnswering", "roberta", "question-answering"),
    ("Dinov2Model", "dinov2", "image-feature-extraction"),          # HuggingFace says it
    ("Qwen3TTSForConditionalGeneration", "qwen3_tts", "text-to-speech")])
def test_a_model_for_something_else(engine, architecture, kind, task):
    made = plan(model(architecture, kind, task), engine_preference=engine)
    assert made["deployable"] is False
    assert made["warnings"][0].startswith("org/m cannot be served here")
    assert architecture in made["warnings"][0] or f"'{kind}'" in made["warnings"][0]


@pytest.mark.parametrize("architecture, kind, task", [
    ("T5ForConditionalGeneration", "t5", "translation"),
    ("BartForConditionalGeneration", "bart", "summarization"),
    ("DebertaV2ForSequenceClassification", "deberta-v2", "text-classification")])
def test_a_kind_that_no_server_has_code_for(architecture, kind, task):
    made = plan(model(architecture, kind, task))
    assert made["deployable"] is False and f"'{kind}'" in made["warnings"][0]
    assert "bge-m3" not in made["warnings"][0]


def test_the_best_known_embedding_model_names_another_one():
    """sentence-transformers/all-mpnet-base-v2"""
    made = plan(model("MPNetForMaskedLM", "mpnet", "sentence-similarity", "modules.json"))
    assert made["deployable"] is False
    assert "'mpnet'" in made["warnings"][0] and "BAAI/bge-m3" in made["warnings"][0]


@pytest.mark.parametrize("architecture, kind, task", [
    ("Qwen3ForCausalLM", "qwen3", "text-generation"),
    ("LlamaForCausalLM", "llama", "text-to-speech"),                # Orpheus: vLLM runs it
    ("BrandNewForCausalLM", "brand_new", "robotics"),               # and a wrong label
    ("Qwen3_5ForConditionalGeneration", "qwen3_5", "object-detection"),
    ("BrandNewForConditionalGeneration", "brand_new", "image-text-to-text"),
    ("WhisperForConditionalGeneration", "whisper", "automatic-speech-recognition"),
    ("BrandNewAsrForConditionalGeneration", "new_asr", "automatic-speech-recognition"),
    ("CLIPModel", "clip", "zero-shot-image-classification"),
    ("OpenVLAForActionPrediction", "openvla", "robotics"),
    ("ShieldGemma2ForImageClassification", "shieldgemma2", "image-classification"),
    ("XLMRobertaModel", "xlm-roberta", "sentence-similarity"),
    ("BertForSequenceClassification", "bert", "text-classification")])
def test_what_vllm_has_code_for_is_not_refused(architecture, kind, task):
    assert cannot_load(model(architecture, kind, task), "vllm") is None


@pytest.mark.parametrize("architecture, gives", [
    ("DetrForObjectDetection", None), ("ViTForImageClassification", None),
    ("BertForSequenceClassification", "scores"), ("BertForTokenClassification", "scores"),
    ("BertForMaskedLM", "embeddings"), ("Qwen3ForCausalLM", "text")])
def test_what_it_gives_is_said_only_when_it_is_known(architecture, gives):
    assert model(architecture)["gives"] == gives
