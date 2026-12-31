"""Deterministic HuggingFace metadata for mock mode and tests (Phase 115).

Shaped exactly like the real answers - the /api/models/<id>?blobs=true
payload and the repo's config.json - and run through the SAME parser
(hf_lookup.parse_model_metadata), so mock mode exercises the real parsing
path instead of a parallel fake. Every result made from these says
source="fixture".

The commit shas are deliberately synthetic (all zeros plus a counter) so
nobody can mistake one for a real commit of the real repo. Sizes and
architecture numbers follow the published configs closely enough for the
compiler's arithmetic to be realistic; they are demo data, not a record.
"""

from __future__ import annotations


def _sha(n: int) -> str:
    return f"{n:040x}"


def _shards(prefix: str, count: int, total_bytes: int) -> list[dict]:
    per = total_bytes // count
    return [{"rfilename": f"{prefix}-{i:05d}-of-{count:05d}.safetensors",
             "size": per} for i in range(1, count + 1)] + [
                 {"rfilename": f"{prefix}.safetensors.index.json", "size": 62_662}]


_QWEN3_8B = {
    "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
    "hidden_size": 4096, "num_hidden_layers": 36,
    "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
    "max_position_embeddings": 40960, "torch_dtype": "bfloat16",
}

_QWEN3_30B_A3B = {
    "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
    "hidden_size": 2048, "num_hidden_layers": 48,
    "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
    "num_experts": 128, "num_experts_per_tok": 8,
    "max_position_embeddings": 40960, "torch_dtype": "bfloat16",
}

_DEEPSEEK_V3 = {
    "architectures": ["DeepseekV3ForCausalLM"], "model_type": "deepseek_v3",
    "hidden_size": 7168, "num_hidden_layers": 61,
    "num_attention_heads": 128, "num_key_value_heads": 128,
    "kv_lora_rank": 512, "qk_rope_head_dim": 64, "qk_nope_head_dim": 128,
    "v_head_dim": 128, "n_routed_experts": 256, "num_experts_per_tok": 8,
    "max_position_embeddings": 163840, "torch_dtype": "bfloat16",
    "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                            "activation_scheme": "dynamic",
                            "weight_block_size": [128, 128]},
}

_HYBRID = ["linear_attention"] * 3

FIXTURES: dict[str, dict] = {
    # What the Jobs page recommends for each size of GPU (Phase 586).
    "openbmb/MiniCPM5-15B-A2.5B-GPTQ": {
        "api": {
            "id": "openbmb/MiniCPM5-15B-A2.5B-GPTQ", "sha": _sha(0xA010),
            "gated": False, "tags": ["transformers", "safetensors", "minicpm5_moe"],
            "safetensors": {"parameters": {"BF16": 543_737_856,
                                           "I32": 14_458_814_464, "F32": 4_320},
                            "total": 15_002_556_640,
                            "totalFileSize": 8_604_124_656},
            "siblings": [{"rfilename": "config.json", "size": 1_200},
                         {"rfilename": "model.safetensors", "size": 8_604_124_656}],
        },
        "config": {
            "architectures": ["MiniCPM5MoEForCausalLM"], "model_type": "minicpm5_moe",
            "hidden_size": 2048, "num_hidden_layers": 28,
            "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
            "n_routed_experts": 160, "num_experts_per_tok": 16,
            "max_position_embeddings": 524288, "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "awq", "bits": 4,
                                    "group_size": 128, "version": "gemm"},
        },
    },
    "RedHatAI/Qwen3.8-27B-INT4": {
        "api": {
            "id": "RedHatAI/Qwen3.8-27B-INT4", "sha": _sha(0xA011), "gated": False,
            "tags": ["transformers", "safetensors", "qwen3_5", "int4", "vllm"],
            "pipeline_tag": "image-text-to-text",
            "safetensors": {"parameters": {"I32": 24_326_963_200,
                                           "BF16": 3_029_765_392},
                            "total": 27_356_728_592,
                            "totalFileSize": 18_603_387_656},
            "siblings": [{"rfilename": "config.json", "size": 24_000},
                         {"rfilename": "model.safetensors", "size": 18_603_387_656}],
        },
        "config": {
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 5120,
                "num_hidden_layers": 64, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256,
                "layer_types": (_HYBRID + ["full_attention"]) * 16,
                "max_position_embeddings": 262144, "dtype": "bfloat16"},
            "quantization_config": {"quant_method": "compressed-tensors",
                                    "format": "pack-quantized"},
        },
    },
    "Qwen/Qwen3.6-35B-A3B-FP8": {
        "api": {
            "id": "Qwen/Qwen3.6-35B-A3B-FP8", "sha": _sha(0xA012), "gated": False,
            "tags": ["transformers", "safetensors", "qwen3_5_moe"],
            "pipeline_tag": "image-text-to-text",
            "safetensors": {"parameters": {"BF16": 1_498_761_072,
                                           "F8_E4M3": 34_453_061_632},
                            "total": 35_951_822_704,
                            "totalFileSize": 37_469_991_383},
            "siblings": [{"rfilename": "config.json", "size": 40_000}]
            + _shards("model", 42, 37_463_662_160),
        },
        "config": {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text", "hidden_size": 2048,
                "num_hidden_layers": 40, "num_attention_heads": 16,
                "num_key_value_heads": 2, "head_dim": 256,
                "layer_types": (_HYBRID + ["full_attention"]) * 10,
                "num_experts": 256, "num_experts_per_tok": 8,
                "max_position_embeddings": 262144, "dtype": "bfloat16"},
            "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                                    "activation_scheme": "dynamic",
                                    "weight_block_size": [128, 128]},
        },
    },
    "zai-org/GLM-5.3-Flash": {
        "api": {
            "id": "zai-org/GLM-5.3-Flash", "sha": _sha(0xA013), "gated": False,
            "tags": ["transformers", "safetensors", "glm5_next"],
            "pipeline_tag": "image-text-to-text",
            "safetensors": {"parameters": {"BF16": 6_926_096_640,
                                           "F8_E4M3": 314_396_639_232},
                            "total": 321_322_735_872,
                            "totalFileSize": 328_345_862_285},
            "siblings": [{"rfilename": "config.json", "size": 90_000}]
            + _shards("model", 62, 328_337_455_672),
        },
        "config": {
            "architectures": ["Glm5NextForConditionalGeneration"],
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text", "hidden_size": 4096,
                "num_hidden_layers": 45, "num_attention_heads": 64,
                "num_key_value_heads": 64, "kv_lora_rank": 512,
                "qk_rope_head_dim": 0, "qk_nope_head_dim": 256, "v_head_dim": 256,
                "index_head_dim": 128, "index_kpool": 4,
                "layer_types": ((_HYBRID + ["deepseek_sparse_attention"]) * 12)[:45],
                "n_routed_experts": 288, "num_experts_per_tok": 8,
                "max_position_embeddings": 1048576, "dtype": "bfloat16"},
            "quantization_config": {"quant_method": "fp8", "fmt": "e4m3",
                                    "activation_scheme": "dynamic",
                                    "weight_block_size": [128, 128]},
        },
    },
    "Amazon-FMR/Ergo": {
        "api": {
            "id": "Amazon-FMR/Ergo", "sha": _sha(0xA014), "gated": False,
            "tags": ["transformers", "safetensors", "ergo", "moe"],
            "safetensors": {"parameters": {"F32": 2_283_306_752,
                                           "BF16": 20_935_868_416,
                                           "U8": 1_082_331_758_592},
                            "total": 1_105_550_933_760,
                            "totalFileSize": 626_061_969_131},
            "siblings": [{"rfilename": "config.json", "size": 1_600}]
            + _shards("model", 65, 626_061_868_552),
        },
        "config": {
            "architectures": ["ErgoForCausalLM"], "model_type": "ergo",
            "hidden_size": 8192, "num_hidden_layers": 64,
            "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
            "global_attention_every_n_layers": 4, "local_attention_window": 512,
            "num_experts": 256, "num_experts_per_tok": 8,
            "max_position_embeddings": 1048576, "torch_dtype": "bfloat16",
            "quantization_config": {"quant_method": "mxfp4"},
        },
    },
    # Dense GQA, the everyday agent model.
    "Qwen/Qwen3-8B": {
        "api": {
            "id": "Qwen/Qwen3-8B", "sha": _sha(0xA001), "gated": False,
            "library_name": "transformers",
            "tags": ["transformers", "safetensors", "qwen3"],
            "safetensors": {"parameters": {"BF16": 8_190_735_360},
                            "total": 8_190_735_360},
            "siblings": [{"rfilename": "config.json", "size": 728}]
            + _shards("model", 5, 16_381_470_720),
        },
        "config": _QWEN3_8B,
    },
    # MoE with few KV heads: TP is capped by num_key_value_heads=4.
    "Qwen/Qwen3-30B-A3B": {
        "api": {
            "id": "Qwen/Qwen3-30B-A3B", "sha": _sha(0xA002), "gated": False,
            "tags": ["transformers", "safetensors", "qwen3_moe"],
            "safetensors": {"parameters": {"BF16": 30_532_122_624},
                            "total": 30_532_122_624},
            "siblings": [{"rfilename": "config.json", "size": 963}]
            + _shards("model", 16, 61_064_245_248),
        },
        "config": _QWEN3_30B_A3B,
    },
    "Qwen/Qwen3-Coder-30B-A3B-Instruct": {
        "api": {
            "id": "Qwen/Qwen3-Coder-30B-A3B-Instruct", "sha": _sha(0xA003),
            "gated": False, "tags": ["transformers", "safetensors"],
            "safetensors": {"parameters": {"BF16": 30_532_122_624},
                            "total": 30_532_122_624},
            "siblings": [{"rfilename": "config.json", "size": 963}]
            + _shards("model", 16, 61_064_245_248),
        },
        "config": {**_QWEN3_30B_A3B, "max_position_embeddings": 262144},
    },
    # Gated: the API answers without a token; config.json does not.
    "meta-llama/Llama-3.1-8B-Instruct": {
        "api": {
            "id": "meta-llama/Llama-3.1-8B-Instruct", "sha": _sha(0xA004),
            "gated": "manual", "tags": ["transformers", "safetensors"],
            "safetensors": {"parameters": {"BF16": 8_030_261_248},
                            "total": 8_030_261_248},
            "siblings": [{"rfilename": "config.json", "size": 855}]
            + _shards("model", 4, 16_060_522_496),
        },
        "config": {
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 4096, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8,
            "max_position_embeddings": 131072, "torch_dtype": "bfloat16",
        },
        "config_gated": True,
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "api": {
            "id": "mistralai/Mistral-7B-Instruct-v0.3", "sha": _sha(0xA005),
            "gated": "auto", "tags": ["transformers", "safetensors"],
            "safetensors": {"parameters": {"BF16": 7_248_023_552},
                            "total": 7_248_023_552},
            "siblings": [{"rfilename": "config.json", "size": 601}]
            + _shards("model", 3, 14_496_047_104),
        },
        "config": {
            "architectures": ["MistralForCausalLM"], "model_type": "mistral",
            "hidden_size": 4096, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "max_position_embeddings": 32768,
            "torch_dtype": "bfloat16",
        },
    },
    # MLA + FP8 + MoE: the KV cache is a latent, not 2 x heads x dim.
    "deepseek-ai/DeepSeek-V3": {
        "api": {
            "id": "deepseek-ai/DeepSeek-V3", "sha": _sha(0xA006),
            "gated": False, "tags": ["transformers", "safetensors",
                                     "custom_code"],
            "safetensors": {"parameters": {"BF16": 3_918_786_560,
                                           "F8_E4M3": 680_571_043_840,
                                           "F32": 41_555_600},
                            "total": 684_531_386_000},
            "siblings": [{"rfilename": "config.json", "size": 1686}]
            + _shards("model", 163, 688_633_064_160),
        },
        "config": {**_DEEPSEEK_V3, "auto_map": {
            "AutoConfig": "configuration_deepseek.DeepseekV3Config"}},
    },
    # Kimi K2 ships its tokenizer as repo code: serving it needs
    # --trust-remote-code, which policy.yaml must permit.
    "moonshotai/Kimi-K2-Instruct": {
        "api": {
            "id": "moonshotai/Kimi-K2-Instruct", "sha": _sha(0xA007),
            "gated": False, "tags": ["transformers", "safetensors",
                                     "custom_code"],
            "safetensors": {"parameters": {"BF16": 14_680_064_000,
                                           "F8_E4M3": 1_011_642_826_752,
                                           "F32": 61_442_048},
                            "total": 1_026_384_332_800},
            "siblings": [{"rfilename": "config.json", "size": 3125}]
            + _shards("model", 61, 1_041_248_324_096),
        },
        "config": {**_DEEPSEEK_V3, "model_type": "kimi_k2",
                   "num_attention_heads": 64, "num_key_value_heads": 64,
                   "n_routed_experts": 384, "max_position_embeddings": 131072,
                   "auto_map": {"AutoConfig":
                                "configuration_deepseek.DeepseekV3Config"}},
    },
    "zai-org/GLM-4.5-Air": {
        "api": {
            "id": "zai-org/GLM-4.5-Air", "sha": _sha(0xA008), "gated": False,
            "tags": ["transformers", "safetensors", "glm4_moe"],
            "safetensors": {"parameters": {"BF16": 110_468_824_832},
                            "total": 110_468_824_832},
            "siblings": [{"rfilename": "config.json", "size": 1236}]
            + _shards("model", 47, 220_937_649_664),
        },
        "config": {
            "architectures": ["Glm4MoeForCausalLM"], "model_type": "glm4_moe",
            "hidden_size": 4096, "num_hidden_layers": 46,
            "num_attention_heads": 96, "num_key_value_heads": 8,
            "head_dim": 128, "n_routed_experts": 128,
            "num_experts_per_tok": 8, "max_position_embeddings": 131072,
            "torch_dtype": "bfloat16",
        },
    },
    # MXFP4: fp4 packed in U8. HuggingFace counts the parameters, so the
    # size is what it says about the files, not the count x 1 byte.
    "openai/gpt-oss-20b": {
        "api": {
            "id": "openai/gpt-oss-20b", "sha": _sha(0xA009), "gated": False,
            "tags": ["transformers", "safetensors", "gpt_oss"],
            "safetensors": {"parameters": {"BF16": 1_804_459_584,
                                           "U8": 19_110_297_600},
                            "total": 20_914_757_184,
                            "totalFileSize": 13_761_353_259},
            "siblings": [{"rfilename": "config.json", "size": 1806}]
            + _shards("model", 3, 13_759_134_848),
        },
        "config": {
            "architectures": ["GptOssForCausalLM"], "model_type": "gpt_oss",
            "hidden_size": 2880, "num_hidden_layers": 24,
            "num_attention_heads": 64, "num_key_value_heads": 8,
            "head_dim": 64, "num_local_experts": 32,
            "num_experts_per_tok": 4, "max_position_embeddings": 131072,
            "sliding_window": 128,
            "layer_types": ["sliding_attention", "full_attention"] * 12,
            "quantization_config": {"quant_method": "mxfp4"},
            "torch_dtype": "bfloat16",
        },
    },
    # AWQ: int4 packed into I32, eight parameters in each.
    "Qwen/Qwen2.5-7B-Instruct-AWQ": {
        "api": {
            "id": "Qwen/Qwen2.5-7B-Instruct-AWQ", "sha": _sha(0xA00A),
            "gated": False, "tags": ["transformers", "safetensors", "awq"],
            "safetensors": {"parameters": {"I32": 6_525_288_448,
                                           "F16": 1_090_328_064},
                            "total": 7_615_616_512,
                            "totalFileSize": 5_570_892_422},
            "siblings": [{"rfilename": "config.json", "size": 912}]
            + _shards("model", 2, 5_570_829_760),
        },
        "config": {
            "architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
            "hidden_size": 3584, "num_hidden_layers": 28,
            "num_attention_heads": 28, "num_key_value_heads": 4,
            "max_position_embeddings": 32768, "torch_dtype": "float16",
            "quantization_config": {"quant_method": "awq", "bits": 4,
                                    "group_size": 128},
        },
    },
    # GGUF-only repo: no config.json, sizes per quant from the file list.
    "bartowski/Qwen_Qwen3-8B-GGUF": {
        "api": {
            "id": "bartowski/Qwen_Qwen3-8B-GGUF", "sha": _sha(0xA00B),
            "gated": False, "tags": ["gguf", "text-generation"],
            "gguf": {"total": 8_190_735_360, "architecture": "qwen3",
                     "context_length": 40960},
            "siblings": [
                {"rfilename": "README.md", "size": 9_000},
                {"rfilename": "Qwen_Qwen3-8B-Q4_K_M.gguf",
                 "size": 5_027_783_488},
                {"rfilename": "Qwen_Qwen3-8B-Q5_K_M.gguf",
                 "size": 5_851_116_352},
                {"rfilename": "Qwen_Qwen3-8B-Q6_K.gguf",
                 "size": 6_725_900_096},
                {"rfilename": "Qwen_Qwen3-8B-Q8_0.gguf",
                 "size": 8_709_519_168},
                {"rfilename": "Qwen_Qwen3-8B-bf16.gguf",
                 "size": 16_388_044_096},
            ],
        },
        "config": None,
        "config_note": "the repo has no config.json",
    },
    # A family the recipe table does not know: the plan must say so.
    "example-org/mystery-7b": {
        "api": {
            "id": "example-org/mystery-7b", "sha": _sha(0xA00C),
            "gated": False, "tags": ["transformers", "safetensors"],
            "safetensors": {"parameters": {"BF16": 7_000_000_000},
                            "total": 7_000_000_000},
            "siblings": [{"rfilename": "config.json", "size": 500}]
            + _shards("model", 3, 14_000_000_000),
        },
        "config": {
            "architectures": ["MysteryForCausalLM"], "model_type": "mystery",
            "hidden_size": 4096, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 32,
            "max_position_embeddings": 32768, "torch_dtype": "bfloat16",
        },
    },
}
