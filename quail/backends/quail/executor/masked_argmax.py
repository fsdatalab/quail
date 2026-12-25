"""Greedy vocabulary readout under packed XGrammar masks."""

import torch
import triton
import triton.language as tl


@triton.jit
def _best(logits, mask, scores, ids, width: tl.constexpr, words: tl.constexpr,
          block: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * block + tl.arange(0, block)
    bits = tl.load(mask + row * words + cols // 32, cols < width, other=0)
    allowed = ((bits >> (cols % 32)) & 1) != 0
    val = tl.load(logits + row * width + cols, allowed & (cols < width),
                  other=-float("inf")).to(tl.float32)
    score, position = tl.max(val, 0, return_indices=True,
                             return_indices_tie_break_left=True)
    i = row * tl.num_programs(1) + tile
    tl.store(scores + i, score)
    tl.store(ids + i, tile * block + position)


@triton.jit
def _choose(scores, ids, out, tiles: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    offsets = tl.arange(0, block)
    values = tl.load(scores + row * tiles + offsets, offsets < tiles,
                     other=-float("inf"))
    best = tl.argmax(values, 0, tie_break_left=True)
    tl.store(out + row, tl.load(ids + row * tiles + best))


def masked_argmax(logits, mask, block=4096):
    """Return the first allowed maximum without a masked logits tensor."""
    n, vocab = logits.shape
    tiles = triton.cdiv(vocab, block)
    assert logits.is_contiguous() and mask.is_contiguous()
    assert mask.shape == (n, triton.cdiv(vocab, 32))
    scores = logits.new_empty((n, tiles), dtype=torch.float32)
    ids = logits.new_empty((n, tiles), dtype=torch.int32)
    out = ids.new_empty((n,))
    _best[n, tiles](logits, mask, scores, ids, vocab, mask.shape[1], block)
    _choose[n,](scores, ids, out, tiles, triton.next_power_of_2(tiles), num_warps=1)
    return out
