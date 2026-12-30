---
name: gpu-executor-review
description: Design, implement, profile, review, and test in-process GPU LLM inference code. Use before editing or reviewing CUDA graphs, Triton or CUDA kernels, FP8 or NVFP4 quantization, MoE or DeepGEMM paths, paged or sparse attention, hybrid recurrent state models (GDN, Mamba, conv1d), async H2D/D2H or host KV offloading, profiling and roofline tuning, weight loading and vLLM upgrades, KV and HBM budgets, or model warmup in Quail or other in-process inference engines.
---

# GPU executor design, profiling, and review

GPU inference failures divide into silent numerical corruption, asynchronous memory hazards, scale-only regressions hidden on small fixtures, and unmeasured optimizations chasing the wrong bottleneck. Complete the invariant table before writing code, audit every touched domain below during review, triage findings by blast radius, and distill confirmed Tier 1 or Tier 2 bugs into durable rules.

## 1. Pre-implementation invariant table

Fill out every row below before editing `quail/backends/quail/executor/`, `quail/backends/quail/worker.py`, or any in-process GPU inference kernel. Naming exact profiler evidence, address lifecycles, byte formulas, and fallback parity up front prevents speculative kernels and parallel code paths bypassing a single lifecycle manager.

| Dimension | Required specification before coding |
| --- | --- |
| Profiler evidence & bottleneck regime | For any optimization, cite the `nsys` or `torch.profiler` trace identifying the bottleneck (HBM bandwidth, tensor-core FLOPs, CPU/launch overhead, or sync stall), the predicted end-to-end gain, and the exact steady-state benchmark confirming it. |
| Baked virtual addresses & graph lifecycle | Name the single lifecycle manager (`PiecewiseGraphs`), the capture pool, every tensor whose raw virtual address (VA) a graph bakes, how workspaces are pre-allocated and locked before capture, and every condition triggering invalidation or eager fallback. |
| Padding, `torch.empty`, & null-slot isolation | Name every padded buffer, how unused rows are zeroed or overwritten before quantization or grouped GEMMs, and how padded lanes are blocked from writing to page 0 or state slot 0 or evaluating `0 * NaN`. |
| Async staging, host KV, & stream barriers | List every `non_blocking=True` transfer, pinned host slab or buffer, and side stream; name the exact CUDA event or `wait_stream` + `record_stream` edge protecting every read and arena-recycled write, plus the per-host RAM cap if KV offloads to CPU. |
| Kernel indexing, specialization, & PDL | Confirm `tl.int64` pointer arithmetic, `cdiv` and `next_power_of_2` bounds, which arguments stay specialized for 128-bit vector loads, and `gdc_wait()` placement before any producer read in every Programmatic Dependent Launch (PDL) consumer. |
| Hardware targets, weights, precision, & fallbacks | List every supported architecture (`SM89` Ada, `SM90` Hopper, `SM100` Blackwell), weight-loading and scale-layout invariants, `fp32` accumulation boundaries, and fallback paths (FlashInfer vs Triton, `bf16` vs `fp32` state). |
| Worst-case HBM formula vs `POOL_FRACTION` | Write the exact byte formula for every persistent workspace, staging buffer, and graph pool at worst-case `chunk_budget * max_seq_len` (or `max_num_seqs * max_pages`), and confirm agreement with `crates/quail-planner/src/budgets.rs`. |

## 2. In-process GPU inference review checklist

Audit every section touched by a change. Treat any unverified assumption as a defect until disproved by code, a profiler trace, or a GPU run.

### 2.1 CUDA graphs and graph-pool lifecycle

- **Single lifecycle manager:** Route every full and piecewise graph capture, bucket lookup, memory-reserve check, invalidation, and eager fallback through `PiecewiseGraphs`. Reject parallel dicts or ad-hoc per-model caches bypassing reserve accounting or invalidation on arena resize.
- **External-to-pool workspace use-after-free (UAF):** PyTorch's caching allocator preserves only allocations made inside a graph's private capture pool. Pre-size and lock every external scratch buffer (split-KV metadata, FlashInfer plan workspaces, MoE intermediates, sparse selection buffers) at maximum capacity before capture; never reallocate or grow an external buffer when a later, larger batch arrives while an earlier graph still holds the old VA. Initialize any lazy module-global CUDA tensor (such as `init_gvr2` buffers) eagerly before capture and guard lazy initialization with `not torch.cuda.is_current_stream_capturing()` so persistent globals are never allocated inside a private graph pool freed on `invalidate()`.
- **Capture-order fragmentation and failure rollback:** Capture graph buckets from largest to smallest so one pool segment serves smaller captures without fragmenting reserved HBM. Drop partial or failed recordings immediately so an incomplete graph never enters service, and never let a full reserve permanently pin a bucket to eager mode when a larger or smaller already-captured bucket can serve it.
- **Capture-stable layout, strides, and preconditions:** Confirm tensor strides, page-table widths, and metadata offsets stay identical between capture and replay; batch-dependent widths baked at capture time silently read wrong addresses on replay. Gate graph dispatch on every runtime toggle (decode vs prefill, dense vs sparse, tail copy active, recurrent state active, sequence count bounds).
- **Stream-wait ordering:** Issue `capture_stream.wait_stream(current_stream)` after every staging copy, mask fill, and metadata write on `current_stream`, never before. Confirm `expandable_segments:True` is compatible with the active CUDA graph pool and any inter-process sharing before enabling it.

### 2.2 Triton and custom CUDA kernels

- **Signed `int32` pointer-offset overflow:** Cast `tl.program_id(...)`, batch, token, page, and slot indices to `tl.int64` before multiplying by strides. Long contexts and large KV arenas exceed `2^31 - 1` elements and wrap silently into negative offsets.
- **Dirty-allocator padding and cross-row `NaN` leakage:** Assume every `torch.empty` buffer contains `NaN` from freed prior allocations. Early-returning on padded lanes (`slot < 0`) leaves stale `NaN` values in output rows; downstream FP8 or NVFP4 grouped quantization (`silu_and_mul_scaled_nvfp4_experts_quantize`, `scaled_fp4_grouped_quantize`) and `grouped_gemm_nt_masked` can leak `NaN` across rows into live tokens as wrong finite numbers. Zero or explicitly write every padding row before quantization or grouped GEMM.
- **Immutable null block (`page 0`) and dummy state slot (`slot 0`):** Zero page 0 and state slot 0 once at arena creation and forbid every kernel from storing into slot 0 on padded lanes (including dummy capture passes with `state_rows = 0`, which poison slot 0 at capture time before the first replay). Mask invalid lanes on loads (`mask=..., other=0.0`) before multiplying by scales, weights, or `tl.dot` operands so `0.0 * NaN = NaN` never enters an accumulation.
- **Grid math and non-power-of-two dimensions:** Compute grids with `triton.cdiv(n, BLOCK)` rather than floor division. Size `tl.arange` with `triton.next_power_of_2(D)` and guard loads and stores with explicit `offs < D` masks when head or state dimensions are not powers of two (such as 192).
- **`do_not_specialize` vs 128-bit vector loads:** Keep row strides, hidden sizes, head dimensions, and vocab sizes specialized so the compiler proves 16-byte alignment and emits `ld.global.v4` vectorized loads. Unspecialize only runtime-varying counts (`num_rows`, `page_table_width`, `num_splits`, `max_blocks`); unspecializing strides causes 1.3x to 2.6x memory-bandwidth regressions.
- **Programmatic Dependent Launch (PDL) on `SM90+`:** Under CUDA PTX, `griddepcontrol.launch_dependents` lets the dependent grid start its independent prologue concurrently while `griddepcontrol.wait` blocks until the entire producer kernel completes and flushes global memory. Verify every consumer launched with PDL (`launch_pdl=True` or `cudaLaunchAttributeProgrammaticStreamSerialization`) emits `griddepcontrol.wait` in compiled PTX (watch for CUTLASS builds compiling `wait_on_dependent_grids()` to a no-op), executes `gdc_wait()` before reading any producer output (including TMA loads), and never skips `gdc_wait()` when a zero-grid intermediate kernel is omitted by the launcher.

### 2.3 FP8, NVFP4 quantization, scales, and MoE / DeepGEMM

- **Architecture and layout divergence:** Check kernel dispatch across `SM89` (Ada / Triton linear), `SM90` (Hopper / DeepGEMM / FP8), `SM100` (Blackwell / NVFP4 / UE8M0 block scales), and `SM120` (workstation Blackwell lacking `tcgen05`). Verify repacked weight formats (such as Marlin) never enter raw FP8 GEMMs, and gate FP4 expert paths strictly on `SM100` / `device.fp4_flops` rather than `major >= 10`.
- **Scale validity and dtype boundaries:** Guard against zero or uncalibrated expert global scales (`input_global_scale == 0` produces `1/0 = inf` and `NaN` logits). Verify post-quantization tensor dtypes at every kernel boundary (`float8_e4m3fn` vs `bfloat16`), probe `out_dtype=torch.float32` separately per op (`mm` vs `bmm`), and confirm accumulation remains `float32` inside reductions.
- **MoE workspace locking and routing bounds:** Pre-allocate and lock shared MoE workspaces at `max_batched_tokens` before CUDA graph capture. Validate top-k expert indices, empty-expert behavior (zero tokens routed to an expert), and router bias/sigmoid precision.

### 2.4 Paged, sparse, and sliding-window attention, LSE, KV accounting, and readout

- **Zero-KV sequences and LSE stability:** Handle `seqused_k == 0` without writing out-of-bounds log-sum-exp (LSE) entries. During split-KV LSE merges, mask inactive splits before `exp2` or use finite sentinels (`-1e20`) so `-inf - (-inf)` never produces `NaN`.
- **Page-size and tile-size invariants:** Confirm every key tile never walks past a single page (`BN <= page_tokens` or per-token page-table lookup), `page_tokens` divides `compress_ratio`, and tile divisibility holds across both H100/L40S (`page_tokens=16`) and B200 (`page_tokens=128`).
- **Tail copies, prefix sharing, KV rewind, and deferred-free draining:** Execute partial-page `tail_src -> tail_dst` copies before writing fresh KV or reading attention, and include tail-copy state in graph dispatch keys. Verify `SequenceHandle` writer exclusivity and `trim_window` origin rounding on sliding-window layers. For async deferred-free queues (`_draining`), base reclamation progress on draining-queue shrinkage rather than `freed_pages > 0` (shared pages free 0), and ensure draining keys never silently no-op `free_key` or leak into subsequent operators' `is_resident` checks.
- **Readout and structured-output logit masks:** Compute raw logprobs for `AI.IF`, `AI.SCORE`, and `AI.CLASSIFY` before applying grammar or vocabulary masks. Validate bitmask dimensions against padded vocabulary sizes to prevent out-of-bounds mask writes.

### 2.5 Hybrid and recurrent state models (GDN, Mamba, conv1d, PLE)

- **State-slot aliasing and destructive copy order:** Verify `same_unique_slots`, `moves_in_place`, and `disjoint_rw` before running in-place state transitions. Snapshot conv1d inputs into a dedicated read buffer (`conv_read_pool`) whenever multi-tile kernels (`seq_len > BLOCK_T`) read and write the same slot so thread blocks cannot race intra-sequence. Whenever a parallel writeback kernel allows request A to read slot `S` while request B writes slot `S` (`not (same_unique_slots or moves_in_place)`), snapshot `pool[read_slots].contiguous()` into a separate `read_state_ptr`, and mark decode-graph phases `same_unique_slots=True` so graphs never allocate or negative-index a snapshot. Break cyclic slot permutations with gather-before-scatter.
- **State precision, scratch OOMs, and planner parity:** Accumulate recurrence math in `float32` even when storing `bf16` recurrent state, and cast initial state explicitly via `.float()` on every Triton or FLA fallback path. On SM90 FlashInfer `chunk_gated_delta_rule`, never pass `state_indices != None` with `output_state=None` (which allocates a full pool-sized `float32` scratch tensor per call); pass `output_final_state=True, output_state=pool, output_state_indices=full(-1)` for read-only or transient calls to enter `slot_mode` with zero scratch and zero writes. Keep Rust planner state byte sizing (`crates/quail-planner/src/specs.rs`, `budgets.rs`) identical to runtime `KVArena` state dtypes.
- **Chunked prefill, prefix trees, and decode parity:** Verify checkpoint restore (`answer_replays`) and recurrent state continuity across chunk boundaries, prefix reuse, and single-token decode. Never allocate or expose unwritten intermediate `share_slots` for a resident or host-restored prefix-tree parent skipping prefix execution.

### 2.6 Async H2D/D2H, pinned staging, host KV offloading, multi-stream lifetimes, and HBM budgets

- **Reusable pinned host buffers and host KV slabs:** Never mutate or recycle a persistent `pin_memory=True` buffer or host KV slab while an earlier `copy_(non_blocking=True)` DMA may still read or write it (bidirectional D2H save vs H2D restore on separate streams runs concurrently over PCIe). Fence reuse behind a CUDA event (`event.synchronize()` or `stream.wait_event(event)`), never call `pin_memory=True` (`cudaHostAlloc`) inside a hot decode loop, and bound total pinned host RAM across all `gpus` workers so multi-GPU runs cannot exhaust host memory.
- **Cross-stream reads and arena-recycled writes:** Whenever a side stream (D2H save/readout, H2D restore/prefetch, overlapped expert compute) reads a compute-stream tensor OR writes into arena-recycled pages/slots whose reuse assumes single-stream FIFO ordering on `compute_stream`, execute `side_stream.wait_stream(compute_stream)` (plus `tensor.record_stream(side_stream)` for reads before dropping Python references). Synchronize every side stream on `free_all`, query failure paths, and `arena.resize()`.
- **Hidden host-device synchronizations:** Eliminate `.item()`, `.cpu()`, `.nonzero()`, synchronous pageable `.to(device)` copies, and data-dependent Python branches from hot decode loops; audit with `VLLM_GPU_SYNC_CHECK=error` or `nsys` timeline gaps.
- **Startup phase ordering, in-place resize, and HBM math:** Check memory across all four startup phases: free-memory check, weight loading, KV and state arena allocation (`arena_pages`), and warmup plus CUDA graph capture. Account for every persistent workspace and staging buffer at worst-case `chunk_budget * max_seq_len` against `POOL_FRACTION`. During in-place `arena.resize()`, drop every KV and state tensor and view, then flush the CUDA cache before allocating replacement pools. A failed rebuild must release partial pools and report no capacity.
  **Falsifiable test:** Fail a state allocation after KV allocation, keep the traceback alive, and retry the same sizes. Check for live pool tensors at each cache flush and verify the retry rebuilds every pool.

### 2.7 In-process model loading, warmup parity, and cache isolation

- **Warmup-vs-runtime parity:** Exercise every compiled specialization during startup warmup (`IS_SPLIT` True and False, `WRITE_OUT` True and False, `PDL` True and False, `tail_src != None`, every `group_size`, `has_rows` True and False, dense and sparse paths) by calling the same runtime wrapper helpers rather than duplicating third-party op calls with omitted defaults. Synchronize streams before freeing temporary warmup tensors.
- **Per-GPU kernel cache isolation:** Scope disk cache directories (`FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`) idempotently per device or worker so concurrent multi-GPU processes never corrupt shared compiled artifacts. Never hardcode `cuda:0`.
- **Deterministic teardown:** Release graphs, arenas, weights, and worker handles inside `ExitStack` or `closing()` on both success and failure paths, confirming freed GPU memory returns to baseline.

### 2.8 Profiling and performance diligence

- **Run `nsys` or `profile_query.py` first, `ncu` second, never guess:** Capture a scoped timeline trace (`experiments/cells/profile_query.py::profile` with `--modes plain,timeline,trace,verify` on Modal, `nsys` skipping boot and warmup via `-y`/`-d` or `cudaProfilerStart`/`Stop`, or `torch.profiler` with `with_stack=True`) before writing any custom kernel, fusion, or CUDA graph optimization. Open Nsight Compute (`ncu`) only on the single kernel the timeline flags as the bottleneck.
- **Name the true bottleneck regime and re-profile after each edit:** Classify GPU idle gaps and slow phases into one of five regimes: tensor-core compute-bound, HBM-bandwidth-bound, launch-overhead-bound (kernels under 10 us separated by 40+ us CPU dispatch gaps), CPU-starvation/tokenization/Python-dispatch contention, or explicit GPU-CPU sync stalls. Every optimization moves the bottleneck rather than removing it, so capture a fresh trace after every change (using `QUAIL_BEFORE_SOURCE` in `profile_query.py` for alternating-order before/after runs on the same GPU).
- **Separate exposed kernel time from end-to-end throughput:** Never extrapolate a kernel's exposed-time drop on a trace (or a batch-1 microbenchmark) into query speedup. Report steady-state warm latency and `input_tokens_per_second` separately from cold-start/warmup time, test both low concurrency (launch-bound) and full `chunk_budget` (bandwidth/compute-bound), and verify decode optimizations do not regress prefill (or vice versa).
- **Roofline and Speed-of-Light (SoL) sanity check:** Compare achieved HBM bandwidth and FLOPs against device peaks and `quail.speed_of_light_estimate`. Investigate wide SoL gaps for uncoalesced loads, register spills to local memory, low warp occupancy, non-vectorized loads caused by `do_not_specialize` on strides, or split-K reduction overhead at small M.
- **Graph-mode trace attribution:** When profiling CUDA graphs, retain capture-time op metadata alongside replay traces so kernels executing inside `graph.replay()` remain attributable to model layers.

### 2.9 Weight loading, checkpoints, and upstream vLLM upgrades

- **Zero silent skipped weights:** Never allow a weight loader (`strict=False`, misnamed `quantization_config.ignore` entries, or fused-projection renames such as `in_proj_qkvz` / `in_proj_ba`) to leave model parameters uninitialized or zeroed while logging only a warning. Assert every expected model parameter loads and every checkpoint tensor is consumed or explicitly allowlisted.
- **Mandatory post-load processing:** Ensure weight repacking, FP8/NVFP4 scale transformation, MLA weight absorption, and fused QKV or gate-up sharding always run after loading or reloading weights and never leave derived buffers stale.
- **Upstream vLLM upgrade audit:** On every vLLM version upgrade, inspect private vLLM hooks (`ForwardContext`, custom op names, quantization method signatures, sampling defaults, and per-rank cache folders) and verify every supported model family still dispatches to the expected linear, MoE, and attention backends.

### 2.10 Numerical stability, long-context precision, and parity verification

- **Float32 math at precision-sensitive boundaries:** Compute RoPE frequencies and `cos`/`sin` tables, RMSNorm/LayerNorm variance, attention softmax/LSE, router sigmoid/topk, and recurrent state updates in `float32`. Avoid `bf16` RoPE tables at long contexts (`32K+`) and avoid `bf16 -> fp16` activation casts risking overflow.
- **Batch-invariance and long-decode stability:** Check whether kernels introduce batch-size-dependent numerical drift or accumulated recurrent-state drift over long decode horizons (`256+` tokens).
- **Quantitative parity over cherry-picked strings:** Validate kernel and backend changes with logit `allclose`, max-abs-diff, KL divergence, and top-1 agreement across varied batch sizes, sequence lengths, and every token-count dispatch threshold (both `<=` and `>` thresholds such as `FUSED_MIN_TOKENS`), not a single short greedy prompt or single-layer cosine check. Check boundary inputs (`max_tokens=1`, single-token chunks, prompts matching `chunk_budget`, BOS/EOS and stop-token handling).

## 3. Severity triage, Quail workload blast radius, and stop rule

Classify every finding into one of four tiers before debating fixes. Fix Tier 1 and Tier 2 before merge; fix or gate Tier 3; stop chasing Tier 4.

| Tier | Failure class | Quail workload blast radius | Action |
| --- | --- | --- | --- |
| **Tier 1** | Silent wrong answers, skipped/zeroed weights, `NaN` propagation, CUDA illegal memory access (IMA), graph VA use-after-free, async H2D/D2H or host-KV race, cross-stream UAF, slot-0 / page-0 clobber | Any `AI.MAP` or `AI.EXTRACT` decode graph replay, mixed-length batches, hybrid state reuse, host-KV offload, or multi-worker query | **Block merge.** Fix cleanly at the single lifecycle boundary and add a falsifiable GPU test. |
| **Tier 2** | Scale-dependent OOM (`POOL_FRACTION` breach at full `chunk_budget * max_seq_len`, double-arena resize OOM, or unbounded host KV RAM), unbounded graph cache growth, permanent eager fallback cliff, missing warmup JIT stall, unverified perf regression on prefill or high concurrency | Passes `scale_factor=0.1` (`IMDB-1`, short prompts) but fails or stalls on `CUAD-*`, `AGENT-5`, long-document `AI.MAP`, or `scale_factor=1.0` | **Block merge** for production paths. Bound memory explicitly, align Python with Rust budgets, and confirm gains on a profiler trace. |
| **Tier 3** | Deterministic error or precision drift on a secondary GPU (`SM89`, `SM90`, `SM100`, `SM120`), fallback kernel (Triton vs FlashInfer), or secondary dtype (`bf16` vs `fp32` state) | Fails deterministically on the affected hardware or fallback configuration | **Fix or explicitly gate** with an assertion or capability check so failure is loud, never silent. |
| **Tier 4** | Hypothetical race requiring an impossible planner state, speculative micro-optimization lacking a profiler trace, or cosmetic style nit | Zero reachable user queries | **Stop.** Do not add code, complexity, or runbook rules. |

**Multi-pass review stop rule:** Run at most two structured review passes on a change. Pass 1 audits all Tier 1 and Tier 2 mechanisms from Section 2. Pass 2 verifies only the fixes from Pass 1 and confirms no secondary code path was left behind. Stop reviewing once a pass produces only Tier 4 findings or once every Tier 1 through Tier 3 finding has a verified fix and falsifiable test.

## 4. Falsifiable GPU verification patterns

Happy-path unit tests miss dirty memory, VA invalidation, fallback drift, and false speedups. Run targeted GPU tests on Modal across every affected GPU target (`uv run modal run experiments/run_gpu_tests.py --keyword "<filter>" --device <h100-sxm|b200> 2>&1 | tee "$run_log"`) and use the five patterns below to falsify executor changes on real hardware:

1. **NaN-poisoned allocator + partial-bucket capture/replay:** Allocate a large temporary GPU tensor filled with `float('nan')`, delete it without calling `torch.cuda.empty_cache()`, then run graph capture and replay with unaligned partial batch sizes (1, 3, 7, 17 rows inside a 32-row bucket). Assert quantitative logit parity with eager execution, zero `NaN` outputs, and bit-identical zeros in page 0 and state slot 0.
2. **Ascending-bucket capture + earlier-bucket replay:** Capture small bucket `B1`, execute and capture larger bucket `B2 > B1` (exercising workspace growth and pool reuse), then replay `B1`. Assert no IMA, no stale VA read, and parity against eager mode.
3. **Forced fallback, multi-page-size, threshold, and weight-load matrix:** Run end-to-end logit parity (`allclose`, max-abs-diff, top-1 agreement) against an eager `float32` reference across forced FlashInfer vs Triton fallback, `IS_SPLIT` True and False, `bf16` vs `fp32` recurrent state, `seqused_k == 0`, non-power-of-two head dimensions (`192`), every supported device `page_tokens` (`16` and `128`, never hardcoding one GPU's page size), every token-count dispatch threshold (`<=` and `>` `FUSED_MIN_TOKENS`), and strict zero-skipped-parameter checkpoint loading.
4. **Before/after steady-state profiler verification:** Run `uv run modal run --detach experiments/cells/profile_query.py::profile --queries "<queries>" --modes plain,timeline,trace,verify` (with `QUAIL_BEFORE_SOURCE` for same-GPU A/B comparison and `VLLM_GPU_SYNC_CHECK=error` in `env`) to verify steady-state latency, Perfetto trace bottlenecks, graph/eager parity, and `quail.speed_of_light_estimate` across low concurrency and full `chunk_budget`.
5. **Shared-module test-at-HEAD:** Whenever a change touches `arena.py`, `attention.py`, `cuda_graphs.py`, `gdn.py`, `warmup.py`, or `worker.py`, run `experiments/run_gpu_tests.py` on the final HEAD commit before merging.

## 5. Postmortem distillation

After fixing a confirmed Tier 1 or Tier 2 bug, distill the root cause into one durable rule in `AGENTS.md` (if cross-cutting) or Section 2 above (if domain-specific):

```markdown
- **<Mechanism>:** <Exact hardware or runtime invariant, stated as a present-tense rule.>
  **Falsifiable test:** <Minimal test setup reproducing the bug when the rule is broken.>
```

Apply the anti-bloat gate to every postmortem edit:
- Promote only Tier 1 and Tier 2 mechanisms; skip Tier 3 one-offs and Tier 4 hypotheticals.
- Generalize or replace an overlapping existing bullet instead of appending a duplicate.
- Never mention pull request numbers, issue numbers, commit hashes, or past workarounds.
