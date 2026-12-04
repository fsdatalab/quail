"""Qwen4's n-gram layer state and its checkpoint config, on the CPU."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

STREAMS, HIDDEN, HEADS_PER_NGRAM, DIM = 2, 8, 2, 4
RESET = 0


def _ngram():
    from quail.backends.quail.executor.models.qwen4 import _ngram

    generator = torch.Generator().manual_seed(0)
    width, heads = STREAMS * HIDDEN, 2 * HEADS_PER_NGRAM
    vocab_sizes = torch.tensor([7, 11, 13, 17])

    def weight(*shape):
        return SimpleNamespace(weight=(torch.randn(*shape, generator=generator)
                                       * 0.3).to(torch.bfloat16))

    embedding = SimpleNamespace(
        ngram_embedding=SimpleNamespace(
            weight=torch.randn(int(vocab_sizes.sum()), DIM, generator=generator)
            .to(torch.float8_e4m3fn),
            weight_scale=torch.tensor([0.5], dtype=torch.bfloat16)),
        layer_multipliers=torch.tensor([3, 5, 9]),
        ngram_heads_vocab_sizes=vocab_sizes,
        ngram_heads_offsets=torch.cumsum(vocab_sizes, 0) - vocab_sizes)
    module = SimpleNamespace(
        ple_embedding=embedding, conv1d=weight(width, 1, 4),
        key_proj=weight(width, heads * DIM), value_proj=weight(HIDDEN, heads * DIM),
        norm_key=weight(width), norm_query=weight(width), norm_conv=weight(width))
    return _ngram(torch, module)


def _pipeline(slots=2):
    from quail.backends.quail.executor.arena import KVArena
    from quail.backends.quail.executor.models.qwen4 import Qwen4Pipeline

    arena = KVArena(num_layers=1, num_pages=4, page_tokens=16, num_kv_heads=1,
                    d_head=8, device="cpu", num_state_slots=slots,
                    gdn_state_shape=(1, 1, 1, 1), conv_state_shape=(1, 1, 1),
                    ngram_state_shape=(9, STREAMS * HIDDEN, 2))
    pipeline = Qwen4Pipeline.__new__(Qwen4Pipeline)
    pipeline.arena, pipeline.spec = arena, SimpleNamespace(ngram_size=3)
    pipeline.reset_token, pipeline.heads_per_ngram = RESET, HEADS_PER_NGRAM
    pipeline.eps, pipeline.streams = 1e-6, STREAMS
    return pipeline


def _phase(lengths, reads=None, writes=None):
    from quail.backends.quail.executor.gdn import GdnPhase

    bounds = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()],
                          dtype=torch.int32)
    return GdnPhase(rows=torch.arange(sum(lengths)), cu_seqlens=bounds,
                    lengths=tuple(lengths),
                    read_slots=None if reads is None else torch.tensor(reads),
                    write_slots=None if writes is None else torch.tensor(writes))


@pytest.mark.parametrize("split", [1, 5, 13, 19])
def test_a_document_split_across_chunks_gets_the_ngram_output_of_one_pass(split):
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(1, 50, (20,), generator=generator)
    ids[7] = RESET
    x = torch.randn(20, STREAMS * HIDDEN, generator=generator).to(torch.bfloat16)
    ngram = _ngram()

    whole = x.clone()
    _pipeline()._ngram_layer(ngram, whole, ids, [_phase([20])])

    pipeline = _pipeline()
    first, second = x[:split].clone(), x[split:].clone()
    pipeline._ngram_layer(ngram, first, ids[:split],
                          [_phase([split], writes=[0])])
    pipeline._ngram_layer(ngram, second, ids[split:],
                          [_phase([20 - split], reads=[0], writes=[1])])

    assert torch.equal(torch.cat([first, second]), whole)
    assert pipeline.arena.ngram_tokens[1].tolist() == ids[-2:].tolist()


def test_two_questions_read_one_documents_ngram_state_without_changing_it():
    generator = torch.Generator().manual_seed(2)
    document, question = (torch.randint(1, 50, (n,), generator=generator)
                          for n in (12, 5))
    ids = torch.cat([document, question])
    x = torch.randn(17, STREAMS * HIDDEN, generator=generator).to(torch.bfloat16)
    ngram = _ngram()
    whole = x.clone()
    _pipeline()._ngram_layer(ngram, whole, ids, [_phase([17])])

    pipeline = _pipeline()
    pipeline._ngram_layer(ngram, x[:12].clone(), document,
                          [_phase([12], writes=[0])])
    kept = pipeline.arena.ngram_state[0].clone()
    asked = torch.cat([x[12:], x[12:]]).clone()
    pipeline._ngram_layer(ngram, asked, torch.cat([question, question]),
                          [_phase([5, 5], reads=[0, 0])])

    assert torch.equal(asked[:5], whole[12:]) and torch.equal(asked[5:], whole[12:])
    assert torch.equal(pipeline.arena.ngram_state[0], kept)


def test_the_ngram_table_has_one_prime_part_per_hash_head_padded():
    from quail.backends.quail.executor.models.qwen4 import ngram_table_rows

    text = dict(ngram_size=3, heads_per_ngram=8,
                ngram_vocab_size_base=10_000_000,
                make_ngram_vocab_size_divisible_by=512)
    assert ngram_table_rows(text) == 128 * 1_250_028
