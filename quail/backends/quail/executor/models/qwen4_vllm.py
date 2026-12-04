"""The vLLM model class that loads a Qwen4 MoE checkpoint's text model.

vLLM imports this module by name after ``qwen4.register_model()``. It
builds Qwen3.5-MoE's modules, which hold the mixers and experts, and
adds the hyper-connection and n-gram tensors Qwen4 puts beside them.
"""

from __future__ import annotations

import re

import torch
from torch import nn
from vllm.model_executor.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration

SHARD = re.compile(r".*\.ngram_embedding\.shard_(\d+)\.weight$")
SKIPPED = ("mtp.", "model.visual.")


def _weights(**shapes) -> nn.Module:
    """A module holding one zero bf16 ``weight`` per named child."""
    module = nn.Module()
    for name, shape in shapes.items():
        child = nn.Module()
        child.weight = nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16),
                                    requires_grad=False)
        setattr(module, name, child)
    return module


def hyper_connection(config, inject: bool = True) -> nn.Module:
    """The parameters of one hyper-connection, named as in the checkpoint."""
    width = config.hc_count * config.hidden_size
    shapes = dict(hc_norm=(width,),
                  input_mix_weight_down=(config.hc_lowrank, width),
                  input_mix_weight_up=(width, config.hc_lowrank))
    if inject:
        shapes["block_inject_weight"] = (config.hc_count, width)
    return _weights(**shapes)


def ngram_layer(config, table_rows: int) -> nn.Module:
    """The parameters of the n-gram layer, named as in the checkpoint.

    The table is a plain tensor, not a buffer, so it stays in host
    memory when the model moves to a GPU.
    """
    width = config.hc_count * config.hidden_size
    heads = (config.ngram_size - 1) * config.heads_per_ngram
    module = _weights(
        key_proj=(width, config.ple_embed_dim),
        value_proj=(config.hidden_size, config.ple_embed_dim),
        norm_key=(width,), norm_query=(width,), norm_conv=(width,),
        conv1d=(width, 1, config.ple_conv_kernel_size))
    embedding = nn.Module()
    embedding.register_buffer(
        "layer_multipliers", torch.zeros(config.ngram_size, dtype=torch.long))
    embedding.register_buffer(
        "ngram_heads_offsets", torch.zeros(heads, dtype=torch.long))
    embedding.register_buffer(
        "ngram_heads_vocab_sizes", torch.zeros(heads, dtype=torch.long))
    table = nn.Module()
    table.weight = torch.zeros(
        (table_rows, config.ple_embed_dim // heads), dtype=torch.float8_e4m3fn,
        device="cpu")
    table.register_buffer("weight_scale", torch.ones(1, dtype=torch.bfloat16))
    embedding.ngram_embedding = table
    module.ple_embedding = embedding
    return module


class Qwen4MoeQuailForConditionalGeneration(Qwen3_5MoeForConditionalGeneration):
    """Qwen3.5-MoE's modules with Qwen4's hyper-connections and n-gram layer.

    The vision tower and MTP head are not loaded, nor the sparse
    attention indexer, which only reads documents longer than its budget.
    """

    def __init__(self, *, vllm_config, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_text_config
        text = self.language_model.model
        for index, layer in enumerate(text.layers):
            layer.attn_hyper_connection = hyper_connection(config)
            layer.mlp_hyper_connection = hyper_connection(config)
            if index + 1 in config.ple_layer_ids:
                layer.ple = ngram_layer(config, config.quail_ngram_rows)
        text.hyper_connection_mixer = hyper_connection(config, inject=False)
        self.quail_ngram_shard_rows = (config.quail_ngram_rows
                                       // config.split_ngram_parts)

    def _qwen4_tensors(self) -> dict:
        """Qwen4's added tensors by checkpoint name."""
        text = self.language_model.model
        found = {}
        for index, layer in enumerate(text.layers):
            prefix = f"model.language_model.layers.{index}."
            for part in ("attn_hyper_connection", "mlp_hyper_connection", "ple"):
                module = getattr(layer, part, None)
                if module is None:
                    continue
                for name, tensor in [*module.named_parameters(),
                                     *module.named_buffers()]:
                    found[f"{prefix}{part}.{name}"] = tensor
            if hasattr(layer, "ple"):
                table = layer.ple.ple_embedding.ngram_embedding
                found[f"{prefix}ple.ple_embedding.ngram_embedding.weight"] = (
                    table.weight)
        for name, tensor in text.hyper_connection_mixer.named_parameters():
            found[f"model.language_model.hyper_connection_mixer.{name}"] = tensor
        return found

    def load_weights(self, weights):
        added = self._qwen4_tensors()
        rows = self.quail_ngram_shard_rows

        def rest():
            for name, tensor in weights:
                if name.startswith(SKIPPED) or ".indexer." in name:
                    continue
                shard = SHARD.match(name)
                if shard is not None:
                    table = added[name[:name.rindex(".shard_")] + ".weight"]
                    first = int(shard.group(1)) * rows
                    table[first:first + rows].copy_(tensor)
                elif name in added:
                    added[name].copy_(tensor)
                else:
                    yield name, tensor

        return super().load_weights(rest()) | set(added)
