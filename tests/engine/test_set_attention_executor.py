"""Set-attention executor pieces: pass building, readouts, and the set mask."""

from types import SimpleNamespace

import numpy as np
import pytest

from quail.specs import D1_2B_BF16


def test_locate_merges_the_adapter_at_each_projections_precision():
    pytest.importorskip("vllm")
    import torch

    from quail.backends.quail.executor.models.decider import (
        merge_projection,
        projections,
    )

    name = "language_model.layers.0.mlp.up_proj.weight"
    weight = torch.ones(256, 256).to(torch.float8_e4m3fn)
    scales = torch.tensor([[1., 2.], [3., 4.]])
    parts = [(name, weight), (name + "_scale_inv", scales)]
    for pair in (parts, reversed(parts)):
        [(key, matrix, factors)] = projections(pair)
        assert key == name and matrix is weight and factors is scales
    with pytest.raises(ValueError, match="Incomplete"):
        list(projections(parts[:1]))
    a, b = torch.ones(1, 256), torch.ones(256, 1)
    quantized, updated = merge_projection(weight, scales, a, b, 2)
    restored = quantized.float().view(2, 128, 2, 128) * updated[:, None, :, None]
    expected = (scales + 2)[:, None, :, None].expand_as(restored)
    torch.testing.assert_close(restored, expected)
    gates = torch.ones(48, 256, dtype=torch.bfloat16)
    merged, factors = merge_projection(gates, None, a, b[:48], 2)
    assert factors is None
    torch.testing.assert_close(merged, gates * 3)


def test_an_anchor_without_partners_at_the_next_join_settles_unmatched():
    from quail.backends.quail.executor.operators.join import settled_rows

    # anchor 0 matches at join 0, then has no partner to ask at join 1;
    # anchor 1 matches at both; anchor 2 matches nothing at join 0
    every = [{0: [True], 1: [True], 2: [False]}, {1: [False, True]}]
    asked = [[0, 1, 2], [0, 1]]

    assert settled_rows(every, asked) == {0: [], 1: [False, True], 2: [False]}


class _Pieces:
    """A tokenizer of fixed pieces, longest first: a mark joins a blank line."""

    pieces = {1: "a", 2: ".", 3: "\n\n", 4: ".\n\n", 5: "Q"}

    def __init__(self):
        self.calls = 0

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def __call__(self, text):
        self.calls += 1
        ids = []
        while text:
            i, piece = max(((i, p) for i, p in self.pieces.items()
                            if text.startswith(p)), key=lambda e: len(e[1]))
            ids.append(i)
            text = text[len(piece):]
        return ids


def test_a_mixed_pass_decodes_codes_and_a_pointer_read_takes_the_likeliest_span():
    from quail.backends.quail.executor.pass_groups import (
        SetQuestion,
        _decode,
        _layout,
    )

    yes_no = SetQuestion("yes_no", (), (), (1,), ())
    choice = SetQuestion("choice", (), (), (2,), (), spellings=((5,), (6,)))
    read = SetQuestion("read", (), (), (3,), (), slots=(-2, 0))
    targets = [5, 6, 20, 30]               # options A and B, then yes and no
    kinds, places, width, reads = _layout([yes_no, choice, read], [0, 1, 2],
                                          [20], [30], targets)
    # two documents: code logits of the two code slots, then the read
    values = np.array([[0, 0, 3, 1,   9, 1, 0, 0,   4, 6, 0.9],
                       [0, 0, 1, 3,   1, 9, 0, 0,   0, 0, 0.1]], dtype=float)

    margins, probabilities, spans = _decode(values, places, width, 4, 1.0)

    assert kinds == ["code", "code", "start", "end"] and reads == 1
    assert margins.tolist() == [2.0, -2.0]
    assert probabilities.argmax(-1).tolist() == [0, 1]
    assert spans.tolist() == [[4, 6, 0.9], [0, 0, 0.1]]

    # a pointer read takes the likeliest span or nothing
    torch = pytest.importorskip("torch")
    from quail.backends.quail.executor.readout import pointer_spans

    width = 4
    state = torch.zeros(5, width)
    state[2, 0] = state[3, 1] = 1.0   # rows 2 and 3 answer the first read
    state[0, 2] = 1.0                 # row 0 stands for nothing
    slots = torch.zeros(4, width)
    slots[0, 0] = slots[1, 1] = 40.0  # read 1: start at row 2, end at row 3
    slots[2, 2] = slots[3, 2] = 40.0  # read 2: both slots on row 0
    # one chunk: the same answer twice, then one of four document rows
    rows = torch.cat((state, slots, state, slots, state[:4], slots))
    firsts, states = np.array([0, 9, 18]), np.array([5, 5, 4])
    slot_rows = (firsts + states)[:, None] + np.arange(4)

    spans = pointer_spans(torch, torch.nn.functional, rows,
                          rows[torch.from_numpy(slot_rows.reshape(-1))],
                          np.repeat(firsts, 2), np.repeat(states, 2), 512)

    assert spans[0, :2].tolist() == [2.0, 3.0] and spans[0, 2] > 0.99
    assert spans[1, :2].tolist() == [0.0, 0.0] and spans[1, 2] < 0.01
    assert torch.equal(spans[2:4], spans[0:2])
    assert spans[4, :2].tolist() == [2.0, 3.0]


def _varlen_attention(torch):
    """FlashAttention's varlen call, in plain torch, returning (out, lse)."""
    def fa(q, k, v, cu_q, cu_k, max_q, max_k, causal, window=None):
        outs, lses = [], []
        groups = q.shape[1] // k.shape[1]
        for i in range(len(cu_q) - 1):
            qi = q[cu_q[i]:cu_q[i + 1]].float()
            ki = k[cu_k[i]:cu_k[i + 1]].float().repeat_interleave(groups, 1)
            vi = v[cu_k[i]:cu_k[i + 1]].float().repeat_interleave(groups, 1)
            scores = torch.einsum("thd,shd->hts", qi, ki) / qi.shape[-1] ** 0.5
            outs.append(torch.einsum("hts,shd->thd", scores.softmax(-1), vi))
            lses.append(scores.logsumexp(-1))
        return torch.cat(outs), torch.cat(lses, dim=1)
    return fa


def merge_reference(out, rows, over_state, lse_state, own, lse_own):
    """lfm3_kernels.merge_questions in plain torch."""
    a, b = lse_state.transpose(0, 1)[:, :, None], lse_own.transpose(0, 1)[:, :, None]
    top = a.maximum(b)
    wa, wb = (a - top).exp(), (b - top).exp()
    merged = (over_state.float() * wa + own.float() * wb) / (wa + wb)
    out.index_copy_(0, rows, merged.to(out.dtype))
    return out


@pytest.mark.parametrize("heads", [16, 24])
def test_decider_merges_every_attention_head_on_the_requested_rows(monkeypatch, heads):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from quail.backends.quail.executor.models import lfm3_kernels

    monkeypatch.setenv("TRITON_INTERPRET", "1")
    monkeypatch.setattr(lfm3_kernels, "_KERNELS", {})
    generator = torch.Generator().manual_seed(377)
    rows = torch.tensor([5, 2, 1, 6])
    out = torch.randn(8, heads, 256, generator=generator)
    a, b = torch.randn(2, len(rows), heads, 256, generator=generator)
    u, v = torch.randn(2, heads, len(rows), generator=generator)
    expected = merge_reference(out.clone(), rows, a, u, b, v)
    actual = lfm3_kernels.merge_questions(out, rows, a, u, b, v)
    torch.testing.assert_close(actual, expected)


def test_set_attention_lets_the_state_read_every_question_and_each_question_itself(
        monkeypatch):
    torch = pytest.importorskip("torch")
    from quail.backends.quail.executor.models import lfm3_kernels
    from quail.backends.quail.executor.models.set_attention import (
        plan_set_rows,
        set_attention,
    )

    monkeypatch.setattr(lfm3_kernels, "merge_questions", merge_reference)

    torch.manual_seed(0)
    # pass 0: rows 0-4 state, questions of 2, 3, and 1 rows; pass 1: 4
    # rows, one question of 2 rows
    passes = ((0, 5, (2, 3, 1)), (11, 13, (2,)))
    group = [-1] * 5 + [1, 1, 2, 2, 2, 3] + [-1] * 2 + [1, 1]
    sequence = [0] * 11 + [1] * 4
    rows, heads, kv_heads, dim = 15, 4, 2, 8
    q = torch.randn(rows, heads, dim)
    k, v = torch.randn(rows, kv_heads, dim), torch.randn(rows, kv_heads, dim)
    engine = SimpleNamespace(torch=torch, _fa=_varlen_attention(torch))
    meta = dict(passes=passes, cu_a=torch.tensor([0, 11, 15]), max_a=11)
    chunk = SimpleNamespace(input_ids=torch.zeros(rows, dtype=torch.long))
    meta["set_rows"] = plan_set_rows(engine, chunk, meta)

    out = set_attention(engine, q, k, v, meta)

    sees = torch.tensor([[sequence[i] == sequence[j] and (
        group[i] == -1 or group[j] == -1 or group[i] == group[j])
        for j in range(rows)] for i in range(rows)])
    scores = torch.einsum("thd,shd->hts", q, k.repeat_interleave(2, 1)) / dim ** 0.5
    weights = scores.masked_fill(~sees, float("-inf")).softmax(-1)
    expected = torch.einsum("hts,shd->thd", weights, v.repeat_interleave(2, 1))
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


class _OneGroup:
    """Asks a pass group by handing back answers given in advance."""

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def group(self, pass_group, kept):
        self.asked.append(len(kept))
        return self.answers


def test_a_label_or_score_packed_with_another_step_answers_the_rows_that_step_keeps():
    from quail.backends.quail.executor import pipeline
    from quail.backends.quail.executor.pass_groups import GroupAnswers
    from quail.physical import AiClassify, AiFilter, ClassifySpec

    spec = ClassifySpec(query_template="", arguments=(), expected_rows=4,
                        estimated_seconds=0.0, name="mood", aliases=("r",),
                        labels=("happy", "sad"), prompt_token_parts=((), ()),
                        scoring="set_choice", label_token_ids=((5,), (6,)))
    nodes = (AiFilter(node_id="f", alias="r", pass_group=0),
             AiClassify(node_id="c", spec=spec, pass_group=0))
    # the filter passes rows 0 and 2; the label is answered for all four
    ask = _OneGroup(GroupAnswers(np.arange(4), [
        np.array([1.0, -1.0, 2.0, -3.0]),
        np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.6, 0.4]])],
        [4, 4], tokens=100))
    state = SimpleNamespace(loaded_model=SimpleNamespace(model_spec=D1_2B_BF16))

    results = pipeline.set_steps(state, nodes, [10, 11, 12, 13], [[0]] * 4, ask)

    labels = results["c"].outputs["rows:r"]
    assert ask.asked == [4]
    assert results["f"].outputs["rows:r"].ids["r"].to_pylist() == [10, 12]
    assert labels.ids["r"].to_pylist() == [10, 12]
    assert labels.column("mood").to_pylist() == ["happy", "sad"]
    assert (results["f"].metrics.fresh_tokens, results["c"].metrics.fresh_tokens) \
        == (100, 0)

    # a score packed with a label reads its answers for every row
    from quail.backends.quail.executor import pipeline
    from quail.backends.quail.executor.pass_groups import GroupAnswers
    from quail.physical import AiClassify, AiScore, ClassifySpec, ScoreSpec

    score = ScoreSpec(query_template="", arguments=(), expected_rows=3,
                      estimated_seconds=0.0, name="fun", aliases=("r",),
                      prompt_token_parts=((), ()), state_tail_tokens=1)
    label = ClassifySpec(query_template="", arguments=(), expected_rows=3,
                         estimated_seconds=0.0, name="mood", aliases=("r",),
                         labels=("happy", "sad"), prompt_token_parts=((), ()),
                         scoring="set_choice", label_token_ids=((5,), (6,)))
    nodes = (AiScore(node_id="s", spec=score, pass_group=0),
             AiClassify(node_id="c", spec=label, pass_group=0))

    ask = _OneGroup(GroupAnswers(np.arange(3), [
        np.array([0.9, 0.2, 0.3]),
        np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4]])], [3, 3], tokens=100))
    state = SimpleNamespace(loaded_model=SimpleNamespace(model_spec=D1_2B_BF16))

    results = pipeline.set_steps(state, nodes, [10, 11, 12], [[0]] * 3, ask)

    scored = results["s"].outputs["rows:r"]
    assert scored.ids["r"].to_pylist() == [10, 11, 12]
    assert scored.column("fun").to_pylist() == pytest.approx([0.9, 0.2, 0.3])
    assert results["c"].outputs["rows:r"].column("mood").to_pylist() \
        == ["happy", "sad", "happy"]
    assert (results["s"].metrics.fresh_tokens, results["c"].metrics.fresh_tokens) \
        == (100, 0)


def test_a_pass_group_asks_only_the_rows_a_precondition_of_its_members_accepts():
    import pyarrow as pa
    from helpers.conditions import condition

    from quail.backends.quail.executor import pipeline
    from quail.backends.quail.executor.pass_groups import GroupAnswers
    from quail.common.pairs import columns_key
    from quail.execution.rows import Rows
    from quail.execution.runner import ExecutionContext
    from quail.physical import AiClassify, ClassifySpec, PortRef, input_ports

    def label(name, labels, when):
        spec = ClassifySpec(query_template="", arguments=(), expected_rows=4,
                            estimated_seconds=0.0, name=name, aliases=("r",),
                            labels=labels, prompt_token_parts=((), ()),
                            scoring="set_choice", label_token_ids=((5,), (6,)))
        return AiClassify(
            node_id=name, spec=spec, pass_group=0,
            inputs=input_ports((PortRef("input:r", "rows:r"),)),
            precondition=condition(when, {"long": pa.bool_()}, "r", "reviews"))

    nodes = (label("mood", ("happy", "sad"), "long"),
             label("size", ("big", "small"), "long IS NOT FALSE"))
    rows = Rows({"r": pa.array([0, 1, 2, 3], pa.int32())})
    inputs = {node.node_id: {node.inputs[0].name: rows} for node in nodes}
    columns = pa.table({"long": [True, False, None, True]})
    context = ExecutionContext(runtimes={}, sources={columns_key("r"): columns})
    # row 1 is long to neither member; the passes answer rows 0, 2, and 3
    ask = _OneGroup(GroupAnswers(np.arange(3), [
        np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]]),
        np.array([[0.1, 0.9], [0.7, 0.3], [0.6, 0.4]])], [3, 3], tokens=100))
    state = SimpleNamespace(loaded_model=SimpleNamespace(model_spec=D1_2B_BF16))

    results = pipeline.set_steps(state, nodes, [0, 1, 2, 3], [[0]] * 4, ask,
                                 inputs=inputs, context=context)

    assert ask.asked == [3]
    moods, sizes = (results[name].outputs["rows:r"] for name in ("mood", "size"))
    assert moods.ids["r"].to_pylist() == sizes.ids["r"].to_pylist() == [0, 1, 2, 3]
    assert moods.column("mood").to_pylist() == ["happy", None, None, "sad"]
    assert sizes.column("size").to_pylist() == ["small", None, "big", "big"]


def test_a_later_step_asks_only_the_documents_the_step_before_kept(monkeypatch):
    from helpers.fakes import (
        fake_pack,
        fake_pipeline,
        fake_readout,
        fake_torch,
        plain_arena,
    )

    from quail.backends.quail.executor import chunk
    from quail.backends.quail.executor.set_passes import (
        Passes,
        own_stage,
        run_passes,
    )
    from quail.backends.quail.executor.stages import Stage, StageRequests

    monkeypatch.setattr(chunk, "pack_chunk", fake_pack)

    def forward_chunk(packed):
        # a pass's answer: whether its document token is even, then, at
        # the second step, whether it is a multiple of four
        return [int(spec["prefix"][0]) % (2 if suffix[0] == 7 else 4) == 0
                for spec in packed.specs for suffix in spec["suffixes"]]

    state = SimpleNamespace(
        torch=fake_torch(), chunk_tokens=8, gpu_timing=False,
        loaded_model=SimpleNamespace(
            arena=plain_arena(64), input_staging=None,
            pipeline=fake_pipeline(whole_sequences=True,
                                   forward_chunk=forward_chunk)))
    readout = fake_readout()
    documents = [[10], [11], [12], [13], [16]]

    first = run_passes(state, [Stage(suffixes=[[7]], readout=readout)], Passes(
        stages=[0] * 5, states=documents, suffix_tokens=[1] * 5,
        owners=list(range(5))), label="first step")
    kept = [index for index, value in zip(first.owners, first.values) if value]
    second = Passes(stages=[0] * len(kept), states=[documents[i] for i in kept],
                    suffix_tokens=[2] * len(kept), owners=kept,
                    requests=[StageRequests([[8, 9]]) for _ in kept])
    run_passes(state, [own_stage(state, readout, "second step", second)], second,
               label="second step")

    assert {index: bool(value) for index, value in
            zip(second.owners, second.values)} == {0: False, 2: True, 4: True}
    # each of the three kept documents' passes: one state token, two asked
    assert second.tokens == 3 * (1 + 2)


def test_grouped_followups_wait_for_room_for_every_question():
    from quail.backends.quail.executor.admission import JoinAdmission

    scheduler = JoinAdmission([4, 4], [[1], [3, 3]], 16, 8, 4, together=[1],
                              temporary_suffix_pages=True)
    assert scheduler.next_chunk(8) == [(0, 0, 0, 1, True), (1, 0, 0, 1, True)]
    scheduler.report(0, 0, 0, 1, [False])
    scheduler.report(1, 0, 0, 1, [True])
    assert scheduler.next_chunk(7, room=5) == []
    assert scheduler.next_chunk(1) == []
    assert scheduler.blocked_pages == 1
    assert scheduler.next_chunk(2, room=6) == [(1, 1, 0, 2, False)]
    scheduler.report(1, 1, 0, 2, [True, True])
    assert scheduler.done()


def test_grouped_questions_must_fit_one_pass():
    from quail.backends.quail.executor.admission import JoinAdmission

    with pytest.raises(ValueError, match="chunk budget"):
        JoinAdmission([4], [[1], [3, 3]], 5, 8, 4, together=[1])
    with pytest.raises(ValueError, match="KV arena"):
        JoinAdmission([4], [[1], [3, 3]], 16, 2, 4, together=[1],
                      temporary_suffix_pages=True)
