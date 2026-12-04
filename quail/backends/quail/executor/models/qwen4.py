"""Qwen4 MoE forward pass: Qwen3.5's mixers and experts in hyper-connections.

The residual is four streams of the hidden width. Before each token
mixer and each expert block, a hyper-connection norms the streams,
mixes them into one input through a rank-256 projection, and after the
block adds its output back into every stream by a learned weight. A
last mix replaces the final norm.

Before layer 1, an n-gram layer hashes each token's bigram and trigram
into an fp8 table, gates the lookup by each stream, and adds it with a
convolution dilated by three rows. Each sequence keeps its last two
tokens and nine convolution columns in its checkpoint slot.

vLLM 0.29 has no Qwen4 class: ``vllm_checkpoint`` writes a config vLLM
reads as Qwen3.5-MoE, and ``qwen4_vllm`` adds Qwen4's tensors.
"""

import json
import math
import tempfile
from pathlib import Path
from types import SimpleNamespace

from quail.backends.quail.executor.attention import Engine
from quail.backends.quail.executor.models.qwen3_5 import Qwen35Pipeline
from quail.backends.quail.executor.models.qwen4_kernels import (
    hc_inject_norm,
    hc_mix,
    ngram_conv,
    ngram_embed,
    ngram_gate,
)

ARCHITECTURE = "Qwen4MoeForConditionalGeneration"
VLLM_ARCHITECTURE = "Qwen4MoeQuailForConditionalGeneration"
VLLM_MODULE = "quail.backends.quail.executor.models.qwen4_vllm"
TOKENIZER_FOLDER = "tokenizer-compat"
QUANTIZATION_KEYS = ("quant_method", "activation_scheme", "weight_block_size",
                     "modules_to_not_convert")


def is_qwen4(path) -> bool:
    """Return whether the checkpoint at path is a Qwen4 MoE model."""
    config = Path(path) / "config.json"
    return config.is_file() and json.loads(config.read_text()).get(
        "architectures") == [ARCHITECTURE]


def register_model() -> None:
    """Register the Qwen4 class with vLLM's model registry."""
    from vllm import ModelRegistry

    if VLLM_ARCHITECTURE not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            VLLM_ARCHITECTURE, f"{VLLM_MODULE}:{VLLM_ARCHITECTURE}")


def _is_prime(value: int) -> bool:
    if value % 2 == 0:
        return value == 2
    return all(value % divisor for divisor in range(3, math.isqrt(value) + 1, 2))


def ngram_table_rows(text: dict) -> int:
    """Return the n-gram table's rows: one prime-sized part per hash head, padded."""
    heads = (text["ngram_size"] - 1) * text["heads_per_ngram"]
    total, prime = 0, text["ngram_vocab_size_base"] - 1
    for _ in range(heads):
        prime += 1
        while not _is_prime(prime):
            prime += 1
        total += prime
    divisor = text["make_ngram_vocab_size_divisible_by"]
    return -(-total // divisor) * divisor


def vllm_checkpoint(path) -> str:
    """Return a directory vLLM 0.29 loads the Qwen4 checkpoint at path from.

    The directory links every file of the checkpoint, the Hugging Face
    tokenizer files in place of the tiktoken ones, and holds a
    config.json naming Qwen3.5-MoE's model types and the Qwen4 class.
    """
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    text = config["text_config"]
    config["architectures"] = [VLLM_ARCHITECTURE]
    config["model_type"] = "qwen3_5_moe"
    config["vision_config"]["model_type"] = "qwen3_5_moe"
    text["model_type"] = "qwen3_5_moe_text"
    text["attn_output_gate"] = True
    text["quail_ngram_rows"] = ngram_table_rows(text)
    config["quantization_config"] = {
        key: value for key, value in config["quantization_config"].items()
        if key in QUANTIZATION_KEYS}
    target = Path(tempfile.gettempdir()) / "quail-qwen4" / path.name
    target.mkdir(parents=True, exist_ok=True)
    files = {file.name: file for file in path.iterdir()}
    compat = path / TOKENIZER_FOLDER
    if compat.is_dir():
        files |= {file.name: file for file in compat.iterdir()}
    files.pop("config.json")
    for name, file in files.items():
        link = target / name
        link.unlink(missing_ok=True)
        link.symlink_to(file.resolve())
    (target / "config.json").write_text(json.dumps(config))
    return str(target)


def _joined(torch, *modules):
    """Join the modules' weights row-wise, zero-padded to a multiple of 8 rows.

    Each module's weight becomes a view; cuBLAS runs a padded width of
    264 rows over three times faster than 260.
    """
    weights = [module.weight.data for module in modules]
    rows = sum(weight.shape[0] for weight in weights)
    weights.append(weights[0].new_zeros(-rows % 8, weights[0].shape[1]))
    joined = torch.cat(weights)
    start = 0
    for module in modules:
        rows = module.weight.shape[0]
        module.weight.data = joined[start:start + rows]
        start += rows
    return joined


def _connection(torch, module):
    """One hyper-connection's norm weight, joined down and inject projection, and up."""
    parts = [module.input_mix_weight_down]
    if hasattr(module, "block_inject_weight"):
        parts.append(module.block_inject_weight)
    return SimpleNamespace(norm=module.hc_norm.weight,
                           projection=_joined(torch, *parts),
                           up=module.input_mix_weight_up.weight)


def _ngram(torch, module):
    """The n-gram layer's table, hash constants, projections, norms, and filter."""
    embedding = module.ple_embedding
    conv = module.conv1d.weight
    return SimpleNamespace(
        table=embedding.ngram_embedding.weight,
        scale=embedding.ngram_embedding.weight_scale,
        multipliers=embedding.layer_multipliers,
        vocab_sizes=embedding.ngram_heads_vocab_sizes,
        offsets=embedding.ngram_heads_offsets,
        kv=_joined(torch, module.key_proj, module.value_proj),
        key=module.norm_key.weight, query=module.norm_query.weight,
        conv_norm=module.norm_conv.weight,
        conv=conv.view(conv.shape[0], conv.shape[2]))


class Qwen4Pipeline(Qwen35Pipeline):
    """Forward passes for Qwen4 MoE checkpoints."""

    masks = ("causal",)

    def __init__(self, model, arena, *, spec, kernels="quail",
                 engine_class=Engine):
        import torch

        super().__init__(model, arena, spec=spec, kernels=kernels,
                         engine_class=engine_class)
        text = getattr(model, "language_model", model)
        config = self.vllm_config.model_config.hf_text_config
        self.streams, self.rank = config.hc_count, config.hc_lowrank
        self.eps = config.rms_norm_eps
        self.heads_per_ngram = config.heads_per_ngram
        eos = config.eos_token_id
        self.reset_token = eos[0] if isinstance(eos, list) else eos
        self.connections = tuple(
            (_connection(torch, layer.attn_hyper_connection),
             _connection(torch, layer.mlp_hyper_connection))
            for layer in self.layers)
        self.final_mix = _connection(torch, text.model.hyper_connection_mixer)
        self.ngrams = {index: _ngram(torch, layer.ple)
                       for index, layer in enumerate(self.layers)
                       if hasattr(layer, "ple")}
        if any(not hasattr(self.layers[index], "linear_attn")
               for index in self.ngrams):
            raise ValueError("an n-gram layer must be a Gated DeltaNet layer")

    def _mixed(self, connection, x, y, inject, *, final=False):
        """Inject y into the streams, then mix them into the next block's input."""
        import torch.nn.functional as F

        normed = hc_inject_norm(x, connection.norm, self.eps, self.streams,
                                y, inject)
        projected = F.linear(normed, connection.projection)
        return hc_mix(normed, projected, connection.up, self.streams,
                      self.rank, inject=not final)

    def _ngram_layer(self, ngram, x, ids, phases):
        """Add the n-gram layer's output to x, keeping each sequence's state."""
        import torch
        import torch.nn.functional as F

        arena = self.arena
        delta = torch.zeros_like(x)
        context = self.spec.ngram_size - 1
        width = arena.ngram_state.shape[1]
        for phase in phases:
            rows = phase.rows
            count, total = len(phase.lengths), rows.numel()
            bounds = phase.cu_seqlens.long()
            lengths = bounds[1:] - bounds[:-1]
            sequences = torch.repeat_interleave(
                torch.arange(count, device=x.device), lengths, output_size=total)
            starts = bounds[:-1][sequences]
            index = torch.arange(total, device=x.device)
            position = index - starts
            ids_in = ids.index_select(0, rows)
            if phase.read_slots is None:
                tokens = ids_in.new_full((count, context), self.reset_token)
                history = None
            else:
                tokens = arena.ngram_tokens[phase.read_slots].long()
                history = arena.ngram_state[phase.read_slots]
            back1 = ids_in[(index - 1).clamp_min(0)]
            back2 = ids_in[(index - 2).clamp_min(0)]
            prev1 = torch.where(position >= 1, back1, tokens[sequences, 1])
            prev2 = torch.where(position >= 2, back2, torch.where(
                position == 1, tokens[sequences, 1], tokens[sequences, 0]))
            prev2 = torch.where(prev1 == self.reset_token, self.reset_token, prev2)
            embedded = ngram_embed(
                ids_in, prev1, prev2, ngram.multipliers, ngram.vocab_sizes,
                ngram.offsets, ngram.table, ngram.scale, self.heads_per_ngram)
            kv = F.linear(embedded, ngram.kv)
            gated, normed = ngram_gate(
                kv, x.index_select(0, rows), ngram.key, ngram.query,
                ngram.conv_norm, self.eps, self.streams)
            target, target_rows = ((delta, rows) if phase.output
                                   else (torch.empty_like(gated), index))
            ngram_conv(normed, gated, ngram.conv, history, starts, sequences,
                       target, target_rows, self.spec.ngram_size)
            if phase.write_slots is None:
                continue
            ends = bounds[1:]
            last2 = torch.where(lengths >= 2, ids_in[(ends - 2).clamp_min(0)],
                                tokens[:, 1])
            arena.ngram_tokens[phase.write_slots] = torch.stack(
                [last2, ids_in[ends - 1]], dim=1).to(arena.ngram_tokens.dtype)
            source = ends[:, None] - width + torch.arange(width, device=x.device)
            inside = source >= bounds[:-1, None]
            kept = normed[source.clamp_min(0)]
            if history is None:
                past = torch.zeros_like(kept)
            else:
                column = width + source - ends[:, None] + lengths[:, None]
                past = history.gather(1, column.clamp(0, width - 1)[..., None]
                                      .expand(-1, -1, history.shape[2]))
                past = past * (column >= 0)[..., None]
            arena.ngram_state[phase.write_slots] = torch.where(
                inside[..., None], kept, past)
        x += delta

    def _forward(self, chunk):
        phases = chunk.meta["gdn"]
        if phases is None:
            raise ValueError(
                "a Qwen4 chunk needs its Gated DeltaNet phases; the arena "
                "has no checkpoint slots")
        phases = [phase for phase in phases if phase is not None]
        hidden = self.embed(chunk.input_ids)
        x = hidden.repeat(1, self.streams)
        rotary = getattr(chunk, "rotary", None)
        positions = chunk.positions if rotary is None else rotary
        y = inject = None
        for index, layer in enumerate(self.layers):
            if index in self.ngrams:
                if y is not None:
                    hc_inject_norm(x, self.connections[index][0].norm, self.eps,
                                   self.streams, y, inject)
                    y = inject = None
                self._ngram_layer(self.ngrams[index], x, chunk.input_ids, phases)
            before, after = self.connections[index]
            mixed, weights = self._mixed(before, x, y, inject)
            if hasattr(layer, "linear_attn"):
                inputs = self._gdn_inputs(layer.linear_attn, mixed)
            else:
                inputs = self._attention_inputs(layer.self_attn, mixed, positions)
            chunk.meta["layer"] = index
            y, inject = self._mixer_from_inputs(index, inputs, chunk), weights
            mixed, weights = self._mixed(after, x, y, inject)
            y, inject = self.feed_forwards[index](mixed), weights
        final = chunk.final_indices
        mixed, _ = self._mixed(
            self.final_mix, x.index_select(0, final), y.index_select(0, final),
            inject.index_select(0, final), final=True)
        return mixed

    def boundary(self, num_tokens, device):
        """Qwen3.5's mixer tensors, the stream residual, and the inject weights."""
        import torch

        return dict(
            super().boundary(num_tokens, device),
            residual=torch.zeros((num_tokens, self.spec.residual_width),
                                 dtype=torch.bfloat16, device=device),
            inject=torch.zeros((num_tokens, self.streams), dtype=torch.float32,
                               device=device))

    def piece(self, index, buffers):
        """Finish the previous layer, then mix the next mixer's inputs.

        The previous mixer's output projection, its expert block, and
        both injections; then the next layer's mix and input
        projections. Before an n-gram layer the piece stops at the
        injection, and the mixer runs the rest eagerly.
        """
        x = buffers.residual
        y = inject = None
        if index == 0:
            x.copy_(self.embed(buffers.ids).repeat(1, self.streams))
        else:
            layer = self.layers[index - 1]
            if hasattr(layer, "linear_attn"):
                y = self._gdn_output(layer.linear_attn, buffers.core, buffers.z)
            else:
                y = self._attention_output(
                    layer.self_attn, buffers.attention, buffers.gate)
            mixed, inject = self._mixed(
                self.connections[index - 1][1], x, y, buffers.inject)
            y = self.feed_forwards[index - 1](mixed)
        if index == len(self.layers):
            mixed, _ = self._mixed(self.final_mix, x, y, inject, final=True)
            buffers.output.copy_(mixed)
            return
        before = self.connections[index][0]
        if index in self.ngrams:
            hc_inject_norm(x, before.norm, self.eps, self.streams, y, inject)
            return
        mixed, weights = self._mixed(before, x, y, inject)
        buffers.inject.copy_(weights)
        layer = self.layers[index]
        if hasattr(layer, "linear_attn"):
            inputs = self._gdn_inputs(layer.linear_attn, mixed)
        else:
            inputs = self._attention_inputs(
                layer.self_attn, mixed, buffers.positions,
                targets=dict(q_out=buffers.q, k_out=buffers.k, v_out=buffers.v,
                             gate_out=buffers.gate))
        for name, tensor in inputs.items():
            target = getattr(buffers, name)
            if target is not tensor:
                target.copy_(tensor)
        if not hasattr(layer, "linear_attn"):
            buffers.write_kv(self.engine, buffers.k, buffers.v, index)

    def mixer(self, index, buffers, chunk):
        """The layer's token mixer; an n-gram layer and its mix run first."""
        if index in self.ngrams:
            rows = chunk.tokens
            x = buffers.residual[:rows]
            phases = [phase for phase in chunk.meta["gdn"] if phase is not None]
            self._ngram_layer(self.ngrams[index], x, chunk.input_ids, phases)
            mixed, weights = self._mixed(self.connections[index][0], x, None, None)
            buffers.inject[:rows].copy_(weights)
            inputs = self._gdn_inputs(self.layers[index].linear_attn, mixed)
            for name, tensor in inputs.items():
                getattr(buffers, name)[:rows].copy_(tensor)
        super().mixer(index, buffers, chunk)
