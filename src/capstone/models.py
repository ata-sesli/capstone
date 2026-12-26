"""Loads the frozen base models at fixed revisions."""

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

GENERAL = ("IFM/K2-Horizon-7B", "5f69be4e0de6f98024536b997f19ec19b547d852")
RUNTIME = ("IFM/K2-Horizon-0.9B", "d667db32e733f611f7451679bda97bbd1baa710f")


def _accept_new_cache_name(model: nn.Module) -> nn.Module:
    """Make `generate` work with K2-Horizon's own code.

    Newer versions of transformers pass the cache as `cache`, but that code only knows `past_key_values` and ignores
    the new name. Without this, G forgets everything before the last token while it writes, and no error is shown.
    """

    def rename(_module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        if "cache" in kwargs:
            kwargs["past_key_values"] = kwargs.pop("cache")
        return args, kwargs

    model.register_forward_pre_hook(rename, with_kwargs=True)
    return model


def load(name: tuple[str, str], device: str = "cuda", four_bit: bool = False):
    """Return the tokenizer and the model in BF16, or in 4-bit NF4."""
    repo, revision = name
    quantization = None
    if four_bit:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        revision=revision,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": device},
        quantization_config=quantization,
        use_kernels=False,  # otherwise GPU code is fetched from the Hub at an unpinned version
    )
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, trust_remote_code=True)
    return tokenizer, _accept_new_cache_name(model)


def tiny(name: tuple[str, str], hidden: int, layers: int, seed: int = 0) -> nn.Module:
    """Build a small random model from the real model code. It only shows that code runs."""
    repo, revision = name
    config = AutoConfig.from_pretrained(repo, revision=revision, trust_remote_code=True)
    config.update(
        {
            "hidden_size": hidden,
            "intermediate_size": 2 * hidden,
            "num_hidden_layers": layers,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 256,
            "pad_token_id": 0,
        }
    )
    torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, dtype=torch.float32)
    return _accept_new_cache_name(model)
