"""Roofline estimates for packed Qwen3.5 extraction passes."""

from dataclasses import dataclass

from quail.api.sol import ComponentLatency, SpeedOfLight
from quail.common.work import Work, triangle
from quail.specs import DeviceSpec, ModelSpec


@dataclass(frozen=True)
class ExtractionPass:
    """Count one document prefix and its question or verification lengths.

    All lengths are token counts. Prefix excludes tokens already in KV.
    Document counts selectable source positions for Locate only.
    """

    prefix: int
    suffixes: tuple[int, ...]
    cached: int = 0
    document: int = 0

    def work(self, locate: bool, *, two_block: bool = False) -> Work:
        """Count the visible pairs under the executor's actual attention mask."""
        p, q = self.prefix, self.suffixes
        if (not q or min(q) < 1 or min(p, self.cached, self.document) < 0
                or self.document > p or (locate and (self.cached or not self.document))
                or (not locate and (self.document or len(q) != 1))):
            raise ValueError("Invalid extraction lengths")
        tokens = p + sum(q)
        if locate:
            pairs = p * (p if two_block else tokens) + sum(n * (p + n) for n in q)
            return Work(tokens=tokens, pairs=pairs,
                        kv_written=tokens if two_block else 0,
                        state_read=len(q) if len(q) > 1 else 0,
                        state_written=int(len(q) > 1))
        pairs = triangle(p) + self.cached * p
        pairs += sum(triangle(n) + (p + self.cached) * n for n in q)
        return Work(tokens=tokens, pairs=pairs, kv_read=self.cached,
                    kv_written=tokens, state_read=int(self.cached > 0),
                    state_written=1)


def extraction_speed_of_light(model: ModelSpec, device: DeviceSpec,
                              groups: list[ExtractionPass], *,
                              readout_rows: int = 0, checkpoints=None,
                              adapter_rank: int | None = None, span_width: int = 128,
                              proposals: int = 128) -> SpeedOfLight:
    """Price a packed forward pass from tensor shapes and published peaks.

    Sum the rooflines of the listed operations for a materialized schedule.
    Fused or cached execution can beat the logical traffic estimate. Count
    direct recurrence math, excluding implementation-specific chunk padding,
    scalar nonlinearities, sorting, grammar construction and CPU dispatch.

    Args:
        model: Decider or Clairic spec.
        device: Target device. Calibration rates never enter the estimate.
        groups: Prefixes with the questions sharing each prefix.
        readout_rows: Clairic vocabulary rows, including speculative checks.
        checkpoints: Optional actual (reads, writes) from the packed GDN phases.
        adapter_rank: Rank of a separate Locate adapter, zero after merging.
            Defaults to 64 for both Decider precisions.
        span_width: Width of the Locate projections.
        proposals: Maximum start and end candidates per marker.
    """
    locate = model.readout == "locate"
    if not groups or model.readout not in ("locate", "clairic"):
        raise ValueError("Expected a nonempty Decider or Clairic forward pass")
    if adapter_rank is None:
        adapter_rank = 64 if locate else 0
    if (adapter_rank < 0 or min(span_width, proposals) < 1
            or (not locate and adapter_rank) or (locate and readout_rows)):
        raise ValueError("Invalid extraction head")
    two_block = model.decider_attention == "two_block"
    work = sum((g.work(locate, two_block=two_block) for g in groups), Work())
    reads, writes = checkpoints if checkpoints is not None else (
        work.state_read, work.state_written)
    if min(reads, writes) < 0:
        raise ValueError("Negative checkpoint count")
    proposals_checked = 0
    if not locate:
        if not len(groups) <= readout_rows <= sum(g.suffixes[0] for g in groups):
            raise ValueError("Expected one vocabulary row per token to verify")
        proposals_checked = readout_rows - len(groups)
    work = Work(tokens=work.tokens, pairs=work.pairs, kv_read=work.kv_read,
                kv_written=work.kv_written - proposals_checked,
                state_read=reads, state_written=writes)
    t, h = work.tokens, model.hidden
    att, gdn = len(model.attention_layers), len(model.gdn_layers)
    q, kv = model.num_q_heads * model.d_head, model.num_kv_heads * model.d_head
    v = model.gdn_value_heads * model.gdn_value_dim
    c, m = model.conv_channels, model.intermediate
    precision = model.weight_precision
    components = []

    def add(name, math, traffic, dtype="bf16", layers=1):
        flops, moved = math * layers, traffic * layers
        compute = flops / device.arithmetic_bandwidth(dtype)
        memory = moved / device.hbm_bw
        components.append(ComponentLatency(
            name, dtype, flops, moved, compute, memory, max(compute, memory),
            "compute" if compute >= memory else "memory"))

    def linear(name, source, outputs, layers, dtype=precision):
        width = sum(outputs)
        weights = source * width
        if dtype == "fp8":
            size = weights * (1 + 4 / 128**2)
            inputs = t * source * (1 + 4 / 128)
            add(name + ".quantize", 0, 2 * t * source + inputs, "fp32", layers)
        else:
            size, inputs = 2 * weights, 2 * t * source
        add(name, 2 * t * weights, size + inputs + 2 * t * width, dtype, layers)
        if adapter_rank:
            params = adapter_rank * (source * len(outputs) + width)
            add(name + ".adapter", 2 * t * params,
                2 * (params + t * (source + 2 * adapter_rank * len(outputs)
                                   + 2 * width)), "bf16", layers)

    linear("mlp.up", h, (m, m), model.layers)
    add("mlp.silu", 2 * t * m, 6 * t * m, "fp32", model.layers)
    linear("mlp.down", m, (h,), model.layers)
    add("norm", 5 * t * h, 8 * t * h, "fp32", 2 * model.layers)
    linear("attention_in", h, (2 * q, kv, kv), att)
    add("attention", 4 * work.pairs * q,
        4 * (t * q + (t + work.kv_read + work.kv_written) * kv),
        model.attention_precision, att)
    linear("attention_out", q, (h,), att)
    linear("gdn_in.qkvz", h, (c, v), gdn)
    heads = model.gdn_value_heads
    linear("gdn_in.ba", h, (heads, heads), gdn, "bf16")
    add("gdn_core.prepare", 2 * t * (model.conv_width * c + c - v),
        t * (4 * c + 12 * heads), "fp32", gdn)
    add("gdn_core.recurrence", 6 * t * v * model.gdn_key_dim,
        t * (2 * (c + v) + 8 * heads), "bf16", gdn)
    add("gdn_core.checkpoint", 0, (reads + writes) * model.checkpoint_bytes)
    linear("gdn_out", v, (h,), gdn)
    if locate:
        d = sum(g.document for g in groups)
        markers = sum(len(g.suffixes) for g in groups)
        dots = sum(len(g.suffixes) * g.document for g in groups)
        grids = sum(len(g.suffixes) * min(proposals, g.document)**2 for g in groups)
        w = span_width
        add("span", 2 * h * (2 * d * w + markers * (3 * w + 3))
            + 2 * w * (2 * dots + grids),
            2 * (h * (5 * w + 3) + (d + markers) * h + 2 * d * w + 2 * dots))
    else:
        rows, vocab = readout_rows, model.vocab
        add("vocab", 2 * rows * h * vocab, 2 * (h * vocab + rows * (h + vocab)))
        add("mask", 0, rows * (2 * vocab + 4 * ((vocab + 31) // 32) + 8))
    return SpeedOfLight(work, 1, tuple(components))
