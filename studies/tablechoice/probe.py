"""Run independent compatibility probes using the vendor's preinstalled Python."""

import hashlib
import json
from pathlib import Path

ARCH = "Qwen4MoeForConditionalGeneration"
TYPE = "qwen4_moe"
CONFIG_PROFILES = {
    "fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f": "fp8",
    "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba": "bf16",
}


def check_config(config_path: Path) -> dict:
    """Register compatible classes only within this preflight Python process."""
    from transformers import AutoConfig
    from vllm.config import ModelConfig
    from vllm.platforms import current_platform
    from vllm.model_executor.models import ModelRegistry
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        Qwen4ExpForConditionalGenerationConfig,
    )
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm_metax.models.qwen4_exp.config import Qwen4ExpConfig, Qwen4ExpTextConfig

    class MoeTextConfig(Qwen4ExpTextConfig):
        model_type = "qwen4_moe_text"

    class MoeVisionConfig(Qwen4ExpConfig.sub_configs["vision_config"]):
        model_type = "qwen4_moe_vision"

    class MoeConfig(Qwen4ExpConfig):
        model_type = TYPE
        sub_configs = {"text_config": MoeTextConfig, "vision_config": MoeVisionConfig}

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            result = super().from_dict(config_dict, **kwargs)
            config = result[0] if isinstance(result, tuple) else result
            for key, nested_type in cls.sub_configs.items():
                nested = getattr(config, key)
                if isinstance(nested, dict):
                    setattr(config, key, nested_type(**nested))
            # The pinned official index contains routed-expert weights in all
            # 40 text layers. The old vendor constructor expects this explicit
            # interval, which the published Qwen4MoE config omits.
            if not hasattr(config.text_config, "decoder_sparse_step"):
                config.text_config.decoder_sparse_step = 1
            return result

    raw = config_path.read_bytes()
    config_sha = hashlib.sha256(raw).hexdigest()
    profile = CONFIG_PROFILES.get(config_sha)
    if profile is None:
        raise ValueError(
            "this compatibility mapping requires an audited official revision"
        )
    source = json.loads(raw)
    if source.get("model_type") != TYPE or source.get("architectures") != [ARCH]:
        raise ValueError("preflight requires the official Qwen4 MoE config")
    quant = source.get("quantization_config")
    if profile == "fp8" and (
        quant["quant_method"] != "fp8" or quant["weight_block_size"] != [128, 128]
    ):
        raise ValueError("preflight requires the official block-128 FP8 format")
    if profile == "bf16" and (
        quant is not None or source["text_config"]["dtype"] != "bfloat16"
    ):
        raise ValueError("preflight requires the official BF16 format")
    was_registered = ARCH in ModelRegistry.get_supported_archs()
    for cls in (MoeTextConfig, MoeVisionConfig, MoeConfig):
        AutoConfig.register(cls.model_type, cls)
        _CONFIG_REGISTRY[cls.model_type] = cls
    MODELS_CONFIG_MAP[ARCH] = Qwen4ExpForConditionalGenerationConfig
    registered_model = "vllm_metax.models.qwen4_exp:Qwen4ExpForConditionalGeneration"
    if was_registered:
        raise RuntimeError(
            "runtime already registers official architecture; skip the experimental shim"
        )
    ModelRegistry.register_model(ARCH, registered_model)
    model_config = ModelConfig(
        model=str(config_path.parent),
        model_impl="vllm",
        max_model_len=4096,
        language_model_only=True,
        skip_tokenizer_init=True,
    )
    cfg = model_config.hf_config
    if cfg.architectures != [ARCH] or cfg.model_type != TYPE:
        raise ValueError("original architecture identity changed")
    if cfg.vision_config.out_hidden_size != source["vision_config"]["out_hidden_size"]:
        raise ValueError("bridge changed official vision hidden size")
    text = cfg.text_config
    if text.model_type != MoeTextConfig.model_type:
        raise ValueError("nested text config has the wrong type")
    core_fields = (
        "hidden_size",
        "num_hidden_layers",
        "num_experts",
        "indexer_budget",
        "indexer_compress_ratio",
        "vocab_size",
        "layer_types",
    )
    for name in core_fields:
        if getattr(text, name) != source["text_config"][name]:
            raise ValueError(f"bridge changed official text_config.{name}")
    model, registered_arch = ModelRegistry.resolve_model_cls([ARCH], model_config)
    if registered_arch != ARCH or not model.__module__.startswith("vllm_metax."):
        raise ValueError(
            f"unexpected implementation {model.__module__}.{model.__name__}"
        )
    return {
        "config_sha256": config_sha,
        "precision": profile,
        "platform": current_platform.device_name,
        "model_type": cfg.model_type,
        "architecture": registered_arch,
        "resolved_implementation": f"{model.__module__}.{model.__name__}",
        "text_config": {name: getattr(text, name) for name in core_fields},
        "body_weights_loaded": False,
    }
