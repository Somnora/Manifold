"""Pure: params.json, Mistral's own description of a model, in the words of a
config.json (Phase 599). Many of its repos have only that, and vLLM and SGLang read
it. Without it nobody knew the kind of the model, its layers or how it calls tools.

What becomes what was read on 2026-12-31 in vLLM (configs/mistral.py) and compared
with the seven repos of Mistral that have both files."""

_SAME = {
    "dim": "hidden_size", "n_layers": "num_hidden_layers", "n_heads": "num_attention_heads",
    "n_kv_heads": "num_key_value_heads", "hidden_dim": "intermediate_size",
    "head_dim": "head_dim", "kv_lora_rank": "kv_lora_rank", "vocab_size": "vocab_size",
    "qk_rope_head_dim": "qk_rope_head_dim", "sliding_window": "sliding_window",
    "max_position_embeddings": "max_position_embeddings", "max_seq_len": "max_seq_len",
    "model_max_length": "model_max_length",
}
# One letter for each step of a block of Mistral 5. The experts and the plain layers
# keep nothing of a conversation, so they are left out here as vLLM does.
_LETTERS = {"M": "linear_attention", "*": "full_attention"}


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def as_config(params: dict) -> dict:
    """The fields of a config.json that Manifold reads, from a params.json."""
    config = {ours: params[theirs] for theirs, ours in _SAME.items()
              if params.get(theirs) is not None}
    moe, gdp, stored = (_dict(params.get(key)) for key in ("moe", "gdp", "quantization"))
    if moe:
        config["num_local_experts"] = moe.get("num_experts")
        config["num_experts_per_tok"] = moe.get("num_experts_per_tok")
    pattern = params.get("hybrid_layer_pattern")

    if _dict(params.get("multimodal")):         # speech: the engines have few of these
        kind, name = params.get("model_type") or "voxtral", None
    elif gdp and isinstance(pattern, str):
        kind, name = "mistral_large5", "Mistral5ForCausalLM"
        layers = [_LETTERS[letter] for letter in pattern if letter in _LETTERS]
        config.update({
            "layer_types": layers, "num_hidden_layers": len(layers),
            "linear_num_value_heads": gdp.get("n_v_heads"),
            "linear_key_head_dim": gdp.get("qk_head_dim"),
            "linear_value_head_dim": gdp.get("v_head_dim")})
    elif params.get("dsa"):
        kind, name = "mistral_large4", "MistralLarge4ForCausalLM"
    elif moe.get("num_shared_experts"):
        kind, name = "mistral3", "MistralLarge3ForCausalLM"
    elif moe:
        kind, name = "mixtral", "MixtralForCausalLM"
    else:
        kind = "mistral3" if params.get("vision_encoder") else "mistral"
        name = "MistralForCausalLM"
    config.update({"model_type": kind, "architectures": [name] if name else None})

    # The files say how they are stored in one of three places.
    if _dict(params.get("converted")).get("PackMxfp4RoutedExperts"):
        config["quantization_config"] = {"quant_method": "mxfp4"}
    elif _dict(params.get("quantization_config")):
        config["quantization_config"] = params["quantization_config"]
    elif stored.get("quant_method"):
        config["quantization_config"] = stored
    elif str(stored.get("qformat_weight")).startswith("fp8"):
        config["quantization_config"] = {"quant_method": "fp8"}
    return config
