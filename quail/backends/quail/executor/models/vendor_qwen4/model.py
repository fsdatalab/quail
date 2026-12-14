# SPDX-License-Identifier: Apache-2.0
# Copyright contributors to the vLLM project.
"""Vendored Qwen4 MoE model and host-offloaded weight loader for vLLM 0.29.

Adapted from vllm-project/vllm@937ab3837e (PR #71659):
- vllm/models/qwen4_exp/nvidia/model.py
- vllm/models/qwen4_exp/nvidia/ple_layer.py
- vllm/models/qwen4_exp/nvidia/ngram_embedding.py
- vllm/models/qwen4_exp/common/ngram_embedding.py
- vllm/models/qwen4_exp/nvidia/qsa.py
- vllm/models/qwen4_exp/nvidia/hyperconnection.py

Quail keeps the n-gram embedding table in pinned CPU memory for CUDA
reads with BF16, FP8, and mixed NVFP4 checkpoints.

Delete this package once Quail bumps vLLM to a release containing PR #71659.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5Model
from vllm.model_executor.models.qwen3_next import Qwen3NextMLP
from vllm.model_executor.models.qwen3_vl import Qwen3_VisionTransformer
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_layers,
    maybe_prefix,
)
from vllm.models.qwen4_exp.common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpNGramEmbedding

from .config import Qwen4MoeTextConfig

_IGNORED_SUFFIXES = [
    ".bias",
    "_bias",
    ".k_scale",
    "_k_scale",
    ".v_scale",
    "_v_scale",
    "_weight_scale",
    "_input_scale",
]

_EXTRA_WEIGHTS_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        "hyper_connection.input_mix_weight_down.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            0,
        ),
        "hyper_connection.block_inject_weight.weight": (
            "hyper_connection.input_mix_weight_down_block_inject.weight",
            1,
        ),
        "ple.key_proj": ("ple.kv_proj", 0),
        "ple.value_proj": ("ple.kv_proj", 1),
    }
)


def _is_ple_fp8(quant_config, prefix: str) -> bool:
    if isinstance(quant_config, ModelOptMixedPrecisionConfig):
        return quant_config._resolve_quant_algo(prefix) == "FP8"
    if not isinstance(quant_config, Fp8Config):
        return False
    if not quant_config.is_checkpoint_fp8_serialized:
        return False
    ignored = quant_config.ignored_layers
    if is_layer_skipped(
        prefix,
        ignored,
        quant_config.packed_modules_mapping,
        match_mode=quant_config.ignored_layers_match_mode,
    ):
        return False
    shard_prefix = f"{prefix}.shard_"
    return not any(name.startswith(shard_prefix) for name in ignored)


class Qwen4MoePinnedHostEmbedding(nn.Module):
    """Host-offloaded PLE N-gram table stored in pinned CPU RAM with UVA view."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        is_fp8: bool,
        params_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.org_vocab_size = num_embeddings
        self.embedding_dim = embedding_dim
        self.is_fp8 = is_fp8
        weight_dtype = torch.float8_e4m3fn if is_fp8 else params_dtype
        use_pin = torch.cuda.is_available()
        table = torch.empty(
            num_embeddings,
            embedding_dim,
            dtype=weight_dtype,
            device="cpu",
            pin_memory=use_pin,
        )
        self.register_buffer("host_weight", table, persistent=False)
        self.uva_weight = None
        if use_pin:
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

            self.uva_weight = get_accelerator_view_from_cpu_tensor(self.host_weight)
        if is_fp8:
            self.weight_scale = nn.Parameter(
                torch.ones(1, dtype=torch.float32),
                requires_grad=False,
            )
        else:
            self.weight_scale = None

    def load_shard(self, start: int, loaded_weight: torch.Tensor) -> None:
        rows = loaded_weight.shape[0]
        target = self.host_weight[start:start + rows]
        target.copy_(loaded_weight.to(device="cpu", dtype=self.host_weight.dtype))

    def load_scale(self, loaded_weight: torch.Tensor) -> None:
        if self.weight_scale is None:
            return
        scale = loaded_weight.reshape(1).to(
            device=self.weight_scale.device, dtype=torch.float32
        )
        self.weight_scale.data.copy_(scale)


class Qwen4MoeNGramEmbedding(nn.Module):
    """Hash buffers and host-offloaded sharded N-gram table for one PLE layer."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        embedding_dim: int,
        ple_dense_layer_id: int,
        *,
        prefix: str,
        quant_config=None,
        params_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.ngram_size = int(config.ngram_size)
        self.heads_per_ngram = int(config.heads_per_ngram)
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.head_dim = embedding_dim // self.ngram_heads
        self.eos_token_id = int(config.eos_token_id)
        self.split_ngram_parts = int(getattr(config, "split_ngram_parts", 512))
        multipliers = Qwen4ExpNGramEmbedding._make_layer_multipliers(
            ngram_size=self.ngram_size,
            unigram_vocab_size=int(config.vocab_size),
            seed=int(getattr(config, "seed", 1234)),
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "layer_multipliers",
            torch.tensor(multipliers, dtype=torch.long),
            persistent=True,
        )
        sizes, offsets, total_vocab = Qwen4ExpNGramEmbedding._make_vocab_layout(
            ngram_vocab_size_base=int(config.ngram_vocab_size_base),
            ngram_heads=self.ngram_heads,
            ple_dense_layer_id=ple_dense_layer_id,
        )
        self.register_buffer(
            "ngram_heads_vocab_sizes",
            torch.tensor(sizes, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "ngram_heads_offsets",
            torch.tensor(offsets, dtype=torch.long),
            persistent=True,
        )
        divisor = int(config.make_ngram_vocab_size_divisible_by)
        padded_vocab = ((total_vocab + divisor - 1) // divisor) * divisor
        embedding_prefix = f"{prefix}.ngram_embedding"
        self.ngram_embedding = Qwen4MoePinnedHostEmbedding(
            padded_vocab,
            self.head_dim,
            is_fp8=_is_ple_fp8(quant_config, embedding_prefix),
            params_dtype=params_dtype,
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        buffers = {
            "layer_multipliers": self.layer_multipliers,
            "ngram_heads_offsets": self.ngram_heads_offsets,
            "ngram_heads_vocab_sizes": self.ngram_heads_vocab_sizes,
        }
        loaded: set[str] = set()
        shard_prefix = "ngram_embedding.shard_"
        embedding = self.ngram_embedding
        shard_size = (
            embedding.org_vocab_size + self.split_ngram_parts - 1
        ) // self.split_ngram_parts
        for name, weight in weights:
            leaf = name.rsplit(".", 1)[-1]
            if leaf.startswith("hashstats_") or leaf == "token_lookup":
                continue
            if name in buffers:
                buf = buffers[name]
                buf.copy_(weight.to(device=buf.device, dtype=buf.dtype))
                loaded.add(name)
                continue
            if name == "ngram_embedding.weight_scale":
                embedding.load_scale(weight)
                loaded.add(name)
                continue
            if name == "ngram_embedding.weight":
                embedding.load_shard(0, weight)
                loaded.add(name)
                continue
            if name.startswith(shard_prefix) and name.endswith(".weight"):
                shard_text = name[len(shard_prefix):-len(".weight")]
                if shard_text.isdigit():
                    shard_index = int(shard_text)
                    embedding.load_shard(shard_index * shard_size, weight)
                    loaded.add("ngram_embedding.weight")
                    continue
            raise ValueError(f"unexpected PLE embedding weight {name!r}")
        return loaded


class Qwen4MoePLELayer(nn.Module):
    """Per-layer N-gram embedding, gating norms, and dilated short convolution."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        vllm_config: VllmConfig,
        ple_dense_layer_id: int,
        prefix: str = "",
    ) -> None:
        super().__init__()
        dtype = vllm_config.model_config.dtype
        quant_config = vllm_config.quant_config
        num_streams = int(getattr(config, "hc_count", 4))
        self.hidden_size = int(config.hidden_size)
        self.num_streams = num_streams
        self.hc_hidden_size = self.hidden_size * num_streams
        self.conv_kernel_size = int(config.ple_conv_kernel_size)
        self.short_conv_dilation = int(config.ngram_size)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.short_conv_dilation
        self.ple_embedding = Qwen4MoeNGramEmbedding(
            config,
            int(config.ple_embed_dim),
            ple_dense_layer_id,
            prefix=f"{prefix}.ple_embedding",
            quant_config=quant_config,
            params_dtype=dtype,
        )
        self.kv_proj = MergedColumnParallelLinear(
            int(config.ple_embed_dim),
            [self.hc_hidden_size, self.hidden_size],
            bias=False,
            params_dtype=dtype,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_proj",
            disable_tp=True,
        )
        norm_args = (
            self.hc_hidden_size,
            config.rms_norm_eps,
            self.hidden_size,
            dtype,
        )
        self.norm_key = GroupedGemmaRMSNorm(*norm_args)
        self.norm_query = GroupedGemmaRMSNorm(*norm_args)
        self.norm_conv = GroupedGemmaRMSNorm(*norm_args)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            self.conv_kernel_size,
            groups=self.hc_hidden_size,
            padding=self.conv_state_len,
            dilation=self.short_conv_dilation,
            bias=False,
            dtype=dtype,
        )


class Qwen4MoeGatedResidual(nn.Module):
    """Learnable low-rank 4-stream gated residual weights."""

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        num_streams = config.hc_count
        self.num_streams = num_streams
        self.hc_lowrank = config.hc_lowrank
        self.hidden_size = config.hidden_size
        self.hyper_hidden_size = num_streams * config.hidden_size
        self.rms_norm_eps = config.rms_norm_eps
        self.use_combine = use_combine
        self.hc_norm = GroupedGemmaRMSNorm(
            self.hyper_hidden_size,
            eps=config.rms_norm_eps,
            group_size=config.hidden_size,
            dtype=config.params_dtype,
        )
        self.pad_size = (-(self.hc_lowrank + num_streams)) % 16 if use_combine else 0
        if use_combine:
            sizes = [self.hc_lowrank, num_streams]
            if self.pad_size:
                sizes.append(self.pad_size)
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                sizes,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )


class Qwen4MoeQSAIndexer(nn.Module):
    """QSA token-block indexer projection and Gemma layer norms."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.index_num_heads = int(config.indexer_n_heads)
        self.index_kv_heads = int(config.indexer_kv_heads)
        self.index_head_dim = int(config.indexer_head_dim)
        self.token_topk = int(config.indexer_budget)
        self.compress_ratio = int(config.indexer_compress_ratio)
        self.block_topk = self.token_topk // self.compress_ratio
        self.index_qk_proj = ReplicatedLinear(
            int(config.hidden_size),
            (self.index_num_heads + self.index_kv_heads) * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "index_qk_proj"),
        )
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.q_layernorm = GemmaRMSNorm(self.index_head_dim, eps=eps)
        self.k_layernorm = GemmaRMSNorm(self.index_head_dim, eps=eps)


class Qwen4MoeQSAAttention(nn.Module):
    """Qwen Sparse Attention weights: Q/gate, K, V, O, norms, RoPE, and indexer."""

    def __init__(
        self,
        config: Qwen4MoeTextConfig,
        vllm_config: VllmConfig,
        prefix: str = "",
    ) -> None:
        super().__init__()
        quant_config = vllm_config.quant_config
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.num_heads * 2,
            self.num_kv_heads,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "qkv_proj"),
        )
        self.o_proj = RowParallelLinear(
            self.q_size,
            self.hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "o_proj"),
        )
        eps = float(getattr(config, "rms_norm_eps", 1e-6))
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=eps)
        rope_parameters = dict(config.rope_parameters or {})
        rope_parameters.setdefault("rope_theta", config.rope_theta)
        rope_parameters.setdefault(
            "partial_rotary_factor", getattr(config, "partial_rotary_factor", 0.25)
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=rope_parameters,
            dual_chunk_attention_config=getattr(
                config, "dual_chunk_attention_config", None
            ),
        )
        self.indexer = Qwen4MoeQSAIndexer(
            config,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "indexer"),
        )


class Qwen4MoeSparseMoeBlock(nn.Module):
    """Routed MoE experts plus a BF16 gated shared expert."""

    def __init__(self, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4MoeTextConfig = vllm_config.model_config.hf_text_config
        quant_config = vllm_config.quant_config
        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "gate"),
        )
        self.shared_expert_gate = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            quant_config=None,
            prefix=maybe_prefix(prefix, "shared_expert_gate"),
        )
        self.shared_expert = Qwen3NextMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.shared_expert_intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            reduce_results=False,
            expert_gate=self.shared_expert_gate,
            prefix=maybe_prefix(prefix, "shared_expert"),
        )
        self.experts = FusedMoEFactory(
            shared_experts=None,
            gate=self.gate,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=getattr(config, "norm_topk_prob", True),
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "experts"),
        )


class Qwen4MoeDecoderLayer(nn.Module):
    """One Qwen4 decoder layer: optional PLE, GDN or QSA mixer, MoE, and HCs."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_type: str,
        prefix: str = "",
    ) -> None:
        super().__init__()
        config: Qwen4MoeTextConfig = vllm_config.model_config.hf_text_config
        self.layer_type = layer_type
        self.layer_index = extract_layer_index(prefix)
        self.ple: Qwen4MoePLELayer | None = None
        ple_ids = sorted(set(config.ple_layer_ids))
        if (self.layer_index + 1) in ple_ids:
            dense_id = ple_ids.index(self.layer_index + 1)
            self.ple = Qwen4MoePLELayer(
                config,
                vllm_config=vllm_config,
                ple_dense_layer_id=dense_id,
                prefix=maybe_prefix(prefix, "ple"),
            )
        if layer_type == "linear_attention":
            self.linear_attn = QwenGatedDeltaNetAttention(
                config,
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "linear_attn"),
                gqa_interleaved_layout=False,
            )
        elif layer_type in ("full_attention", "indexed_attention"):
            self.self_attn = Qwen4MoeQSAAttention(
                config,
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "self_attn"),
            )
        else:
            raise ValueError(f"unsupported Qwen4 layer type {layer_type!r}")
        self.mlp = Qwen4MoeSparseMoeBlock(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "mlp"),
        )
        hc_config = HyperConnectionConfig(
            hc_count=int(getattr(config, "hc_count", 4)),
            hidden_size=int(config.hidden_size),
            params_dtype=torch.bfloat16,
            hc_lowrank=int(config.hc_lowrank),
            rms_norm_eps=float(config.rms_norm_eps),
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = Qwen4MoeGatedResidual(
            hc_config,
            use_combine=True,
            prefix=maybe_prefix(prefix, "attn_hyper_connection"),
        )
        self.mlp_hyper_connection = Qwen4MoeGatedResidual(
            hc_config,
            use_combine=True,
            prefix=maybe_prefix(prefix, "mlp_hyper_connection"),
        )


class Qwen4MoeModel(nn.Module):
    """Qwen4 MoE text backbone with 4-stream hyper-connection mixer."""

    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper | _EXTRA_WEIGHTS_MAPPER

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4MoeTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size, config.hidden_size
        )

        def build_layer(prefix: str) -> Qwen4MoeDecoderLayer:
            index = extract_layer_index(prefix)
            return Qwen4MoeDecoderLayer(
                vllm_config,
                layer_type=config.layer_types[index],
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, build_layer, prefix=maybe_prefix(prefix, "layers")
        )
        hc_config = HyperConnectionConfig(
            hc_count=int(getattr(config, "hc_count", 4)),
            hidden_size=int(config.hidden_size),
            params_dtype=torch.bfloat16,
            hc_lowrank=int(config.hc_lowrank),
            rms_norm_eps=float(config.rms_norm_eps),
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = Qwen4MoeGatedResidual(
            hc_config,
            use_combine=False,
            prefix=maybe_prefix(prefix, "hyper_connection_mixer"),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        skip = (
            "hashstats_",
            "token_lookup",
            "hyper_connection_mixer.block_inject_weight",
        )
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_substr={part: None for part in skip}
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_IGNORED_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


class Qwen4MoeForCausalLM(nn.Module):
    """Language-model wrapper with LM head for Qwen4 MoE checkpoints."""

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
        "kv_proj": ["key_proj", "value_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
        "input_mix_weight_down_block_inject": [
            "input_mix_weight_down",
            "block_inject_weight",
            "_input_mix_padding",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Qwen4MoeTextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        self.model = Qwen4MoeModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_IGNORED_SUFFIXES.copy(),
        )
        return loader.load_weights(weights)


class Qwen4MoeForConditionalGeneration(nn.Module):
    """Multimodal Qwen4 MoE model loaded via vLLM's weight loader."""

    is_text_generation_model = True
    packed_modules_mapping = Qwen4MoeForCausalLM.packed_modules_mapping
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.visual.": "visual.",
            "lm_head.": "language_model.lm_head.",
            "model.language_model.": "language_model.model.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        mm_config = vllm_config.model_config.multimodal_config
        load_visual = (
            mm_config is None
            or mm_config.get_limit_per_prompt("image") > 0
            or mm_config.get_limit_per_prompt("video") > 0
        )
        self.visual = (
            Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config.vision_config, "rms_norm_eps", 1e-6),
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "visual"),
            )
            if load_visual else None
        )
        self.language_model = Qwen4MoeForCausalLM(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "language_model"),
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.language_model.model.embed_tokens(input_ids)

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None):
        del input_ids, positions, intermediate_tensors, inputs_embeds
        raise NotImplementedError("Quail runs Qwen4 through Qwen4Pipeline")

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.language_model.lm_head(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        prefixes = {"mtp.": None}
        if self.visual is None:
            prefixes["visual."] = None
        mapper = self.hf_to_vllm_mapper | WeightsMapper(
            orig_to_new_prefix=prefixes
        )
        loader = AutoWeightsLoader(
            self,
            ignore_unexpected_suffixes=_IGNORED_SUFFIXES.copy(),
        )
        return loader.load_weights(weights, mapper=mapper)


__all__ = [
    "Qwen4MoeForCausalLM",
    "Qwen4MoeForConditionalGeneration",
    "Qwen4MoeGatedResidual",
    "Qwen4MoeModel",
    "Qwen4MoeNGramEmbedding",
    "Qwen4MoePLELayer",
    "Qwen4MoePinnedHostEmbedding",
    "Qwen4MoeQSAAttention",
    "Qwen4MoeQSAIndexer",
    "Qwen4MoeSparseMoeBlock",
]
