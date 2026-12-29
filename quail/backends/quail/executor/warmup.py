"""Compile kernel shapes once and load cached kernels in each GPU process."""

import time
from contextlib import ExitStack

from quail.backends.quail.executor.model_loading import full_output_head
from quail.backends.quail.executor.readout import AsyncSlotMargins
from quail.backends.quail.executor.stage_executor import StageExecutor
from quail.backends.quail.executor.stages import Stage, filter_stages
from quail.progress import Progress, logger, quiet

WARMUP_VERSION = 19

ROW_CLASSES = ((1, 1), (32, 1), (32, 16), (32, 17),
               (33, 1), (33, 16), (33, 17))
ROW_CLASS_CACHED = 64


def _warm_inputs(budget, question_tokens=16):
    """Generate synthetic document and question tokens for kernel warmup.

    Cycled to any length the passes need. Fixed small ids; only the
    counts matter to the kernels.
    """
    document = [10 + (i % 500) for i in range(512)]
    question = [10 + (i % 500) for i in range(question_tokens)]
    q_max = len(question)
    warm_documents, used = [], 0
    while used + len(document) + q_max <= budget:
        warm_documents.append(document)
        used += len(document) + q_max
    return warm_documents or [document[:max(8, budget - q_max)]], question, document


def _warm_convolutions(torch, pipeline, budget):
    """Compile and load convolution kernels for every private state capacity."""
    from quail.backends.quail.executor.gdn import GdnPhase, causal_conv_kernel

    largest = 1 << (budget - 1).bit_length()
    for weight, bias, activate in pipeline.convolutions():
        channels, width = weight.shape
        history = weight.new_empty((largest, width - 1, channels))
        history[:1].zero_()
        x = weight.new_zeros((2, channels))
        phase = GdnPhase(
            rows=None, lengths=(2,), cu_seqlens=torch.tensor(
                [0, 2], dtype=torch.int32, device=weight.device))
        for power in range(largest.bit_length()):
            causal_conv_kernel(x, weight, phase, history[:1 << power],
                               bias, activate)


def _warm_recurrent(torch, arena, pipeline):
    """Compile the recurrent decode kernels on the arena's state rows.

    The one sequence names state row 0, which holds no checkpoint, so the
    launch leaves every checkpoint as it was.
    """
    from types import SimpleNamespace

    from quail.backends.quail.executor.gdn import (
        GdnPhase,
        _decode_conv_kernel,
        copy_slots,
        gdn_decode_step,
    )

    spec = getattr(pipeline, "spec", None)
    if (getattr(arena, "gdn_state_rows", None) is None
            or not getattr(spec, "gdn_value_heads", 0)):
        return
    device = arena.gdn_state_rows.device
    heads, dim = spec.gdn_key_heads, spec.gdn_key_dim
    value_heads, value_dim = spec.gdn_value_heads, spec.gdn_value_dim
    conv_out = torch.zeros((1, 2 * heads * dim + value_heads * value_dim),
                           dtype=torch.bfloat16, device=device)
    gate = torch.zeros((1, value_heads), dtype=torch.bfloat16, device=device)
    params = torch.zeros(value_heads, dtype=torch.float32, device=device)
    row = torch.zeros(1, dtype=torch.int64, device=device)
    decode_out = torch.empty(
        (1, value_heads, value_dim), dtype=torch.bfloat16, device=device)
    for out_rows in (None, row):
        gdn_decode_step(
            conv_out, gate, gate, params, params, arena.gdn_state_rows[:, 0],
            row, decode_out, num_key_heads=heads, scale=dim ** -0.5,
            out_rows=out_rows)
    copy_slots(arena.gdn_state_rows[:, 0], row, row)
    copy_slots(arena.conv_state[:, 0], row, row)
    phase = GdnPhase(
        rows=None, lengths=(1,),
        cu_seqlens=torch.tensor([0, 1], dtype=torch.int32, device=device),
        state_rows=row,
        write_slots_i32=torch.zeros(1, dtype=torch.int32, device=device))
    for weight, bias, _ in pipeline.convolutions():
        channels, width = weight.shape
        scratch = SimpleNamespace(
            conv_state=weight.new_zeros((1, 1, width - 1, channels)))
        _decode_conv_kernel(weight.new_zeros((1, channels)), weight, bias,
                            scratch, phase, 0)
    if getattr(spec, "arch", None) == "qwen4":
        from quail.backends.quail.executor.models.qwen4_kernels import (
            ensure_gvr2_initialized,
            gdn_decode_conv_silu,
            gdn_decode_fused,
            gdn_fused_gather_conv_prep,
            gdn_scatter_gated_norm,
            gdn_suffix1_readonly,
            ple_conv_phase,
            qsa_flashinfer_primts_prefill,
            qsa_grouped_sparse_paged_attention,
            qsa_index_q_norm_rope,
            qsa_select_blocks,
            qsa_sparse_paged_attention,
            qsa_update_indexer_cache,
        )

        ensure_gvr2_initialized(device)
        qkv = torch.zeros((2, 2 * heads * dim + value_heads * value_dim),
                          dtype=torch.bfloat16, device=device)
        gate2 = torch.zeros((2, value_heads), dtype=torch.bfloat16, device=device)
        z = torch.zeros((2, value_heads * value_dim),
                        dtype=torch.bfloat16, device=device)
        norm_w = torch.ones(value_dim, dtype=torch.bfloat16, device=device)
        conv_w = torch.zeros((qkv.shape[1], spec.conv_width),
                             dtype=torch.bfloat16, device=device)
        conv_scratch = torch.zeros((2, spec.conv_width - 1, qkv.shape[1]),
                                   dtype=torch.bfloat16, device=device)
        gdn_scratch = torch.zeros((2, value_heads, value_dim, dim),
                                  dtype=arena.gdn_state.dtype, device=device)
        out = torch.empty_like(z)
        rows2 = torch.tensor([0, 1], dtype=torch.int64, device=device)
        cu2 = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        slots2_i32 = torch.tensor([0, 1], dtype=torch.int32, device=device)
        qwen_phase = GdnPhase(
            rows=rows2, lengths=(1, 1), cu_seqlens=cu2,
            read_slots=rows2, write_slots=rows2, output=True,
            contiguous_from_zero=True,
            state_rows=rows2, write_slots_i32=slots2_i32,
            same_unique_slots=True)
        for has_rows in (False, True):
            qwen_phase.contiguous_from_zero = not has_rows
            for output_flag in (True, False):
                qwen_phase.output = output_flag
                gdn_decode_fused(
                    qkv, gate2, gate2, qwen_phase, conv_w, conv_scratch, params,
                    params, gdn_scratch, z, norm_w, out,
                    num_k_heads=heads, num_v_heads=value_heads,
                    head_k_dim=dim, head_v_dim=value_dim, eps=1e-6)
            qwen_phase.output = True
            gdn_suffix1_readonly(
                qkv, gate2, gate2, qwen_phase, conv_w, conv_scratch, params,
                params, gdn_scratch, z, norm_w, out,
                num_k_heads=heads, num_v_heads=value_heads,
                head_k_dim=dim, head_v_dim=value_dim, eps=1e-6)
            gdn_decode_conv_silu(qkv, qwen_phase, conv_w, conv_scratch)
            for has_read, write_state in (
                    (False, False), (False, True), (True, False), (True, True)):
                prep_phase = GdnPhase(
                    rows=rows2, lengths=(1, 1), cu_seqlens=cu2,
                    read_slots=rows2 if has_read else None,
                    write_slots=rows2 if write_state else None,
                    output=True, contiguous_from_zero=not has_rows,
                    same_unique_slots=has_read and write_state)
                gdn_fused_gather_conv_prep(
                    qkv, gate2, gate2, prep_phase, conv_w, params, params,
                    num_k_heads=heads, num_v_heads=value_heads,
                    head_k_dim=dim, head_v_dim=value_dim,
                    conv_state_pool=conv_scratch)
        for scatter_rows in (2, 528):
            core_w = torch.zeros(
                (scatter_rows, value_heads, value_dim),
                dtype=torch.bfloat16, device=device)
            z_w = torch.zeros(
                (scatter_rows, value_heads * value_dim),
                dtype=torch.bfloat16, device=device)
            out_w = torch.empty_like(z_w)
            rows_w = torch.arange(scatter_rows, dtype=torch.int64, device=device)
            for row_map in (None, rows_w):
                gdn_scatter_gated_norm(
                    core_w, row_map, z_w, norm_w, 1e-6, out_w)
        ple_layers = getattr(pipeline, "ple_layers", None)
        if ple_layers:
            ple = next(iter(ple_layers.values()))
            ple_c = ple.hc_hidden_size
            ple_in = torch.zeros((2, ple_c), dtype=torch.bfloat16, device=device)
            ple_g = torch.zeros_like(ple_in)
            ple_st = torch.zeros((2, ple_c, ple.conv_state_len),
                                 dtype=torch.bfloat16, device=device)
            ple_w = ple.conv1d.weight.squeeze(1).contiguous()
            for has_rows in (False, True):
                for has_read in (False, True):
                    p_ple = GdnPhase(
                        rows=rows2, lengths=(1, 1), cu_seqlens=cu2,
                        read_slots=rows2 if has_read else None,
                        write_slots=rows2, output=True,
                        contiguous_from_zero=not has_rows,
                        same_unique_slots=has_read)
                    ple_conv_phase(
                        ple_in, ple_g, ple_in, ple_st, ple_w, p_ple,
                        dilation=ple.short_conv_dilation)
        attn = getattr(getattr(pipeline, "attention_layer", None), "self_attn", None)
        if attn is not None:
            ensure_qsa = getattr(pipeline, "_ensure_qsa_cache", None)
            if ensure_qsa is not None:
                ensure_qsa(device)
            indexer = attn.indexer
            pages = max(
                2, (indexer.token_topk + arena.page_tokens) // arena.page_tokens)
            max_seq = pages * arena.page_tokens
            kp = torch.zeros(
                (pages, arena.page_tokens, attn.num_kv_heads, attn.head_dim),
                dtype=torch.bfloat16, device=device)
            index_heads = getattr(indexer, "index_n_heads", None)
            if index_heads is None:
                index_heads = indexer.index_num_heads
            raw_cache = torch.zeros(
                (pages * arena.page_tokens, indexer.index_head_dim),
                dtype=torch.bfloat16, device=device)
            page_blocks = arena.page_tokens // indexer.compress_ratio
            comp_dtype = (
                pipeline.qsa_compressed_k[0].dtype
                if getattr(pipeline, "qsa_compressed_k", None)
                else torch.bfloat16)
            comp_cache = torch.zeros(
                (pages, page_blocks, indexer.index_head_dim),
                dtype=comp_dtype, device=device)
            q_s = torch.zeros((1, attn.num_heads, attn.head_dim),
                              dtype=torch.bfloat16, device=device)
            g_s = torch.zeros_like(q_s)
            block_indices = torch.zeros((1, indexer.block_topk),
                                        dtype=torch.int32, device=device)
            positions = torch.tensor([max_seq - 1],
                                     dtype=torch.int64, device=device)
            table = torch.arange(pages, dtype=torch.int32,
                                 device=device).view(1, pages)
            token_to_req = torch.zeros(1, dtype=torch.int32, device=device)
            q_index_raw = torch.zeros(
                (1, index_heads, indexer.index_head_dim),
                dtype=torch.bfloat16, device=device)
            k_index_raw = torch.zeros(
                (1, indexer.index_head_dim),
                dtype=torch.bfloat16, device=device)
            qsa_update_indexer_cache(
                k_index_raw, positions, raw_cache,
                comp_cache.view(-1, indexer.index_head_dim),
                row, row, row, row,
                indexer.k_layernorm.weight, attn.rotary_emb,
                indexer.k_layernorm.variance_epsilon,
                compress_ratio=indexer.compress_ratio)
            q_index = qsa_index_q_norm_rope(
                q_index_raw, positions, indexer.q_layernorm.weight,
                attn.rotary_emb, indexer.q_layernorm.variance_epsilon,
                out_dtype=comp_dtype)
            visible = torch.tensor(
                [max_seq // indexer.compress_ratio],
                dtype=torch.int32, device=device)
            qsa_select_blocks(
                q_index, comp_cache, table,
                torch.tensor([0, 1], dtype=torch.int32, device=device),
                visible, max_query_len=1, max_seq_len=max_seq,
                block_topk=indexer.block_topk,
                compress_ratio=indexer.compress_ratio)
            qsa_sparse_paged_attention(
                q_s, kp, kp, block_indices, positions, table, token_to_req,
                gate=g_s, compress_ratio=indexer.compress_ratio,
                softmax_scale=attn.scaling)
            nosplit_rows = ((512 // attn.num_kv_heads + 16) // 16) * 16
            for warm_rows in sorted({16, nosplit_rows, max(nosplit_rows, 528)}):
                q_w = torch.zeros((warm_rows, attn.num_heads, attn.head_dim),
                                  dtype=torch.bfloat16, device=device)
                indices_w = torch.zeros((warm_rows, indexer.block_topk),
                                        dtype=torch.int32, device=device)
                positions_w = torch.full((warm_rows,), max_seq - 1,
                                         dtype=torch.int64, device=device)
                t2r_w = torch.zeros(warm_rows, dtype=torch.int32, device=device)
                qsa_sparse_paged_attention(
                    q_w, kp, kp, indices_w, positions_w, table, t2r_w,
                    gate=q_w, compress_ratio=indexer.compress_ratio,
                    softmax_scale=attn.scaling)
            if torch.cuda.get_device_capability(device)[0] == 10:
                from flashinfer.attention.prims_ts import (
                    make_q_token_kv_block_sparse_qo_indptr,
                )

                seq_lens_g = torch.tensor([max_seq], dtype=torch.int32,
                                          device=device)
                for group_size in (8, 16):
                    q_g = torch.zeros(
                        (group_size, attn.num_heads, attn.head_dim),
                        dtype=torch.bfloat16, device=device)
                    g_g = torch.zeros(
                        (group_size, attn.num_heads * attn.head_dim),
                        dtype=torch.bfloat16, device=device)
                    group_indices = torch.zeros(
                        (group_size, indexer.block_topk),
                        dtype=torch.int32, device=device)
                    group_positions = torch.arange(
                        max_seq - group_size, max_seq,
                        dtype=torch.int64, device=device)
                    cu_g_cpu = torch.tensor([0, group_size], dtype=torch.int32)
                    qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
                        cu_g_cpu, group_size, group_size=group_size).to(device)
                    t2r_g = torch.zeros(
                        group_size, dtype=torch.int32, device=device)
                    qsa_flashinfer_primts_prefill(
                        q_g, kp, kp, group_indices, group_positions, table,
                        t2r_g, qo_indptr, seq_lens_g,
                        max_seq_len=max_seq,
                        compress_ratio=indexer.compress_ratio,
                        softmax_scale=attn.scaling, gate=g_g,
                        workspace_cache=pipeline._qsa_primts_workspace,
                        group_size=group_size)
            else:
                q_g = torch.zeros((8, attn.num_heads, attn.head_dim),
                                  dtype=torch.bfloat16, device=device)
                g_g = torch.zeros_like(q_g)
                group_indices = torch.zeros((8, indexer.block_topk),
                                            dtype=torch.int32, device=device)
                group_positions = torch.arange(max_seq - 8, max_seq,
                                               dtype=torch.int64, device=device)
                cu_g_cpu = torch.tensor([0, 8], dtype=torch.int32)
                qsa_grouped_sparse_paged_attention(
                    q_g, kp, kp, group_indices, group_positions, table,
                    cu_g_cpu, gate=g_g, compress_ratio=indexer.compress_ratio,
                    max_seq_len=max_seq, softmax_scale=attn.scaling,
                    workspace_cache=pipeline._qsa_select_workspace,
                    group_size=8)


def _warm_short_attention(torch, arena, pipeline):
    """Compile both split regimes of the Triton short-query attention kernel.

    Single-split (one page) and multi-split (two pages) cover every batch
    size, query length, and alignment.
    """
    from quail.backends.quail.executor.attention import supports_splitkv_decode

    engine = getattr(pipeline, "engine", None)
    attn = getattr(getattr(pipeline, "attention_layer", None), "self_attn", None)
    if (engine is None or attn is None
            or not supports_splitkv_decode(
                engine.fa_version, attn.head_dim, arena.page_tokens,
                attn.num_heads, attn.num_kv_heads, causal=True, max_q=1)):
        return
    device = (arena.k[0].device if getattr(arena, "k", None)
              else (arena.conv_state.device
                    if getattr(arena, "conv_state", None) is not None
                    else "cuda"))
    pages = torch.zeros((2, arena.page_tokens, attn.num_kv_heads, attn.head_dim),
                        dtype=torch.bfloat16, device=device)
    q = torch.zeros((1, attn.num_heads, attn.head_dim),
                    dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    windows = (
        (None, (arena.window - 1, 0))
        if getattr(arena, "has_sliding", False)
        else (None,)
    )
    for window in windows:
        for num_pages in (1, 2):
            used_tokens = num_pages * arena.page_tokens
            table = torch.arange(num_pages, dtype=torch.int32, device=device).view(
                1, num_pages)
            engine.triton_paged(
                q, pages, pages, cu, 1,
                torch.tensor([used_tokens], dtype=torch.int32, device=device),
                used_tokens, table, window=window)


def _warm_unpaged_decider(torch, arena, pipeline, budget):
    """Run unpaged single-question and multi-question Decider passes."""
    from types import SimpleNamespace

    from quail.backends.quail.executor.locate import DeciderPass, packed

    warm_state = SimpleNamespace(
        loaded_model=SimpleNamespace(
            arena=arena, pipeline=pipeline, input_staging=None),
        torch=torch, chunk_tokens=budget)
    length = min(512, max(16, budget - 64))
    prefix = [10 + (i % 500) for i in range(length)]
    question = [10 + (i % 500) for i in range(16)]
    for questions in ([question], [question, question]):
        with packed(warm_state, [DeciderPass(0, prefix, questions)]) as chunk:
            pipeline.forward_chunk(chunk)


def _warm_locate(torch, arena, head, budget):
    """Run one unpaged Locate forward pass and span head readout."""
    from types import SimpleNamespace

    from quail.backends.quail.executor.locate import Document, packed

    warm_state = SimpleNamespace(
        loaded_model=SimpleNamespace(
            arena=arena, pipeline=head.pipeline, input_staging=None),
        torch=torch, chunk_tokens=budget)
    length = min(128, max(16, budget - 64))
    prefix = [10 + (i % 500) for i in range(length)]
    question = [10 + (i % 500) for i in range(15)] + [head.marker]
    document = Document(
        0, prefix, [question, question], "", list(range(length)),
        [(i, i + 1) for i in range(length)], (0, 1))
    with packed(warm_state, [document]) as chunk:
        markers = chunk.meta["locate_markers"] = chunk.final_indices
        chunk.final_indices = None
        hidden = head.pipeline.forward_chunk(chunk)
        labels = hidden.index_select(0, markers)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            head.predict_batch(hidden, labels, [document], chunk.row_spans)


def _warm_run(*args, **kwargs):
    """Run warm-up stages; their log lines say warm-up, not a query stage."""
    return StageExecutor(*args, label="kernel warmup", summary=False, **kwargs).run()


def _warm_media(torch, pipeline):
    """Run the loaded media projectors and audio tower once before queries."""
    from quail.backends.quail.executor.images import (
        module_device,
        module_dtype,
        unified_embeddings,
    )

    spec = getattr(pipeline, "spec", None)
    if getattr(spec, "image_encoder", None) == "gemma4_unified":
        device = module_device(pipeline.visual)
        side = spec.image_patch_pixels * spec.image_merge
        pixels = torch.zeros((16, side * side * 3), dtype=torch.uint8, device=device)
        positions = torch.zeros((16, 2), dtype=torch.long, device=device)
        unified_embeddings(pipeline.visual, pixels, positions)
    if spec is None or not getattr(spec, "audio_tower", False):
        return
    if spec.audio_encoder == "gemma4_unified":
        encoder = getattr(pipeline, "audio_embed", None)
        if encoder is None:
            return
        sample = torch.zeros(
            (16, spec.audio_samples_per_token),
            dtype=module_dtype(encoder),
            device=module_device(encoder),
        )
        encoder(sample)
    elif spec.audio_encoder == "qwen3_omni":
        encoder = getattr(pipeline, "audio_tower", None)
        if encoder is None:
            return
        sample = torch.zeros(
            (128, 200),
            dtype=module_dtype(encoder),
            device=module_device(encoder),
        )
        encoder(
            sample,
            feature_lens=torch.tensor([200], dtype=torch.long),
            aftercnn_lens=torch.tensor([26], dtype=torch.long),
        )


def _forward_warm(torch, arena, pipeline, async_ans, budget, *,
                  join_chunk):
    """Run real forward passes over every attention path.

    Runs each attention path the model has with arena writes, then the
    unpaged causal fast path. join_chunk adds a join chunk and a
    classification chunk.
    """
    _warm_media(torch, pipeline)
    _warm_convolutions(torch, pipeline, budget)
    spec = getattr(pipeline, "spec", None)
    if spec is not None and not getattr(spec, "uses_kv_arena", True):
        _warm_unpaged_decider(torch, arena, pipeline, budget)
        return
    _warm_recurrent(torch, arena, pipeline)
    _warm_short_attention(torch, arena, pipeline)
    trailing = 1 if async_ans is None else async_ans.trailing_rows
    warm_documents, question, document = _warm_inputs(budget, max(16, trailing))
    q_max = len(question)
    modes = ("unified", "tree") if pipeline.tree_attention else ("unified",)
    for mode in modes:
        logger.debug("kernels: warming %s attention, full chunk", mode)
        _warm_run(
            torch, arena, pipeline,
            filter_stages([question], async_ans), warm_documents, budget,
            attention_mode=mode)
        for count in (2, 8):
            if arena.num_state_slots >= count and len(warm_documents) >= count:
                _warm_run(
                    torch, arena, pipeline,
                    [Stage(suffixes=[question], readout=async_ans,
                           decide=lambda _, row: True),
                     Stage(suffixes=[question], readout=async_ans)],
                    warm_documents[:count], budget, attention_mode=mode)
        for t in pipeline.warm_tokens:
            if t >= budget:
                continue
            logger.debug("kernels: warming %s attention, %s tokens", mode, t)
            body = (document * (t // len(document) + 1))[:max(8, t - q_max)]
            _warm_run(
                torch, arena, pipeline,
                filter_stages([question], async_ans), [body], budget,
                attention_mode=mode)
        if not pipeline.canvas_ids and getattr(
                pipeline, "warm_row_classes", True):
            logger.debug("kernels: warming %s attention row classes", mode)
            _warm_row_classes(torch, arena, pipeline, mode)
    join_chunk = join_chunk and getattr(pipeline, "warm_joins", True)
    if join_chunk:
        logger.debug("kernels: warming join forward pass")
        _warm_run(
            torch, arena, pipeline,
            [Stage(suffixes=[question] * 8, readout=async_ans)], warm_documents, budget)
    if join_chunk and trailing == 1:
        logger.debug("kernels: warming classification forward pass")
        labels = [question[:1 + i % 6] for i in range(26)]
        _warm_run(
            torch, arena, pipeline,
            [Stage(suffixes=labels, readout=async_ans, frame=question)],
            warm_documents, budget)
    if pipeline.whole_sequences and async_ans is not None:
        logger.debug("kernels: warming a set-attention pass of two questions")
        half = len(question) // 2
        _warm_run(
            torch, arena, pipeline,
            [Stage(suffixes=[question], readout=AsyncSlotMargins(
                torch, async_ans.rows), questions=((half, len(question) - half),),
                decide=lambda _, row: True)],
            warm_documents, budget, paged=False)
    logger.debug("kernels: warming filter without KV writes")
    _warm_run(
        torch, arena, pipeline,
        filter_stages([question], async_ans), warm_documents, budget,
        paged=False, default_attention="unified")


def _warm_row_classes(torch, arena, pipeline, attention_mode):
    """Run one chunk for each row-count class pair in ROW_CLASSES.

    Each chunk holds m one-token rows that read a cached document and
    keep their token's KV, as greedy decode rounds do, and one fresh
    filler document that brings the chunk to n rows. A hybrid model
    whose arena has too few checkpoint slots for the warm documents skips
    the passes, and a query compiles the kernels when it first runs them.

    Args:
        torch: The torch module.
        arena: The KV arena the passes write.
        pipeline: The model pipeline.
        attention_mode: The attention path, "tree" or "unified".
    """
    from quail.backends.quail.executor.chunk import pack_chunk
    from quail.backends.quail.executor.stage_executor import forward_chunk

    cached = ROW_CLASS_CACHED
    readers = max(m for _, m in ROW_CLASSES)
    needed = 2 * readers + 1
    slots = getattr(arena, "num_state_slots", 0)
    if slots and slots < needed:
        logger.debug("kernels: %d checkpoint slots, %d needed for the row "
                     "classes; skipping", slots, needed)
        return
    keys = [("warm-rows", index) for index in range(readers)]
    prefix = list(range(10, 10 + cached))
    with ExitStack() as resources:
        for key in keys:
            got = arena.acquire(key, cached + 1, tokens=cached, extension=True)
            if got is None:
                return
            resources.callback(arena.release, got[0])
        forward_chunk(pipeline, arena, pack_chunk(
            torch, arena, [dict(key=key, prefix=prefix, f=cached, suffixes=[[11]])
                           for key in keys],
            attention_mode=attention_mode, resources=resources))
        for n, m in ROW_CLASSES:
            groups = [dict(key=key, prefix=None, f=cached, suffixes=[[11]],
                           write_suffix_tokens=1, single=True)
                      for key in keys[:m]]
            filler = ("warm-rows", "filler", n, m)
            with ExitStack() as batch:
                if n > m:
                    got = arena.acquire(filler, n - m)
                    if got is None:
                        continue
                    batch.callback(arena.release, got[0])
                    groups.append(dict(key=filler, prefix=prefix[:n - m],
                                       f=n - m, suffixes=[]))
                forward_chunk(pipeline, arena, pack_chunk(
                    torch, arena, groups, attention_mode=attention_mode,
                    resources=batch))


def warm_label_readout(torch, head):
    """Run the label readout in each form, at several row and target counts.

    Loads the readout's kernels into the process: the head projection,
    log-sum-exp, the target selection, and the row scatter of a
    many-row answer.

    Args:
        torch: The torch module.
        head: The model's whole output head.
    """
    from quail.backends.quail.executor.readout import AsyncLabelLogprobs

    block = AsyncLabelLogprobs.BLOCK_ROWS
    hidden = torch.zeros((block + 300, head.shape[1]), dtype=torch.bfloat16,
                         device=head.device)
    for targets in (16, 128):
        for normalize, rows in ((True, 1), (True, 4), (False, 1)):
            readout = AsyncLabelLogprobs(torch, torch.nn.functional, head,
                                         list(range(targets)), rows=rows,
                                         normalize=normalize)
            for count in (1, 37, 200, block, block + 300):
                readout.result(readout.submit(
                    hidden[:count],
                    rows_per_answer=[1] * count if rows > 1 else None))


def _triton_warmup_m_values(budget: int) -> list[int]:
    """Token counts that compile the Ada block-FP8 GEMM tiles."""
    return sorted({min(n, budget) for n in (1, 16, 64, 256, 1024, budget)})


def compile_kernels(torch, arena, pipeline, async_ans, budget):
    """Build every GEMM kernel configuration, then warm every path.

    On DeepGEMM devices, uses vLLM's warmup heuristic to list every
    token count up to the budget at which the chosen GEMM
    configuration changes. On L40S, walks a few token counts through
    the same Triton block-FP8 kernel Engine.gemm uses. A pipeline
    without gemm_warmup skips the GEMM sweep. Runs once per (software
    stack, GPU, model, budget).
    """
    if not pipeline.gemm_warmup:
        _forward_warm(torch, arena, pipeline, async_ans, budget,
                      join_chunk=True)
        return
    linears = pipeline.linears()
    if pipeline.engine.use_deep_gemm:
        from vllm.model_executor.warmup.deep_gemm_warmup import (
            _generate_optimal_warmup_m_values,
        )
        work = [(m, lin) for lin in linears
                for m in _generate_optimal_warmup_m_values(
                    budget, lin.weight.shape[0], torch.device("cuda"))]
    else:
        counts = _triton_warmup_m_values(budget)
        work = [(m, lin) for lin in linears for m in counts]
    progress = Progress("kernels: GEMM warmup", total=len(work),
                        unit="configurations", emit=logger.info)
    logger.info("warming up %s matrix multiply shapes", len(work))
    with torch.inference_mode():
        cur, buf = None, None
        for done, (m, lin) in enumerate(work, 1):
            if lin is not cur:
                buf = torch.randn(budget, lin.weight.shape[1],
                                  device="cuda",
                                  dtype=torch.bfloat16)
                cur = lin
            q, s = pipeline.engine.quant(buf[:m])
            pipeline.engine.gemm(q, s, lin)
            progress.update(done)
        buf = None
        torch.cuda.synchronize()
    progress.finish("kernels: GEMM warmup done")
    logger.info("warming up the forward pass kernels")
    _forward_warm(torch, arena, pipeline, async_ans, budget,
                  join_chunk=True)


def touch_kernels(torch, arena, pipeline, async_ans, budget):
    """Run each hot kernel once per GPU process.

    Cached binaries then load at boot instead of mid-run.
    """
    _forward_warm(torch, arena, pipeline, async_ans, budget,
                  join_chunk=True)


def _marker_path(model_name, budget):
    import os
    root = os.path.expanduser(os.environ.get(
        "QUAIL_CACHE_DIR", "~/.cache/quail/kernels"))
    safe = model_name.replace("/", "--")
    return os.path.join(root, f"quail-warm-{safe}-{int(budget)}.json")


def _marker_identity(torch, model_name, budget):
    try:
        import vllm
        vllm_version = vllm.__version__
    except ImportError:
        vllm_version = None
    return dict(warmup_version=WARMUP_VERSION, model=model_name,
                budget=int(budget), vllm=vllm_version,
                torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name())


def warm_kernels(torch, arena, pipeline, async_ans, budget, *,
                 model_name, force_compile=False, model=None):
    """Compile once under a file lock, then warm each GPU process.

    Args:
        torch: The torch module.
        arena: The KV arena the warm passes write.
        pipeline: The model pipeline.
        async_ans: The TRUE/FALSE readout of the warm passes.
        budget: Chunk token budget.
        model_name: The model's name, for the compile marker.
        force_compile: Run the compile pass even when the marker matches.
        model: The loaded model; when given, its label readout is
            warmed too.

    Returns:
        A dict with tier ("compile" or "touch"), warm_s (warmup
        seconds), and wait_s (seconds spent waiting for the lock).
    """
    import fcntl
    import json
    import os

    with quiet():
        path = _marker_path(model_name, budget)
        identity = _marker_identity(torch, model_name, budget)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        t0 = time.perf_counter()
        tier = "touch"
        with open(path + ".lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                logger.info("waiting for another worker to compile the kernels")
                fcntl.flock(lock, fcntl.LOCK_EX)
            wait_s = time.perf_counter() - t0
            on_disk = None
            try:
                with open(path) as f:
                    on_disk = json.load(f)
            except (OSError, ValueError):
                pass
            if force_compile or on_disk != identity:
                logger.info("compiling the kernels")
                compile_kernels(torch, arena, pipeline, async_ans, budget)
                torch.cuda.synchronize()
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(identity, f, indent=1)
                os.replace(tmp, path)
                tier = "compile"
        if tier == "touch":
            logger.info("loading the compiled kernels from the cache")
            touch_kernels(torch, arena, pipeline, async_ans, budget)
        if model is not None:
            warm_label_readout(torch, full_output_head(model))
            if getattr(model, "locate", None) is not None:
                _warm_locate(torch, arena, model.locate, budget)
        torch.cuda.synchronize()
        warm_s = round(time.perf_counter() - t0 - wait_s, 2)
        wait_s = round(wait_s, 2)
        logger.info("kernels ready in %s s (%s pass, %s s waiting for compilation)",
                    warm_s, tier, wait_s)
        return dict(tier=tier, warm_s=warm_s, wait_s=wait_s)


