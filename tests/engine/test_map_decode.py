"""AI.MAP's decode rows on a model that checks every KV read.

The model gives each row a hash of its token and of the KV it reads,
as tests/helpers/kv_checker.py does, and chooses the row's next token
from that hash. An answer comes out right only if every decode row
read its own prompt and answer so far at the right positions and
wrote its KV where the next row reads it.
"""

import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import torch
from helpers.conditions import condition as sql_condition
from helpers.fakes import cpu_staging, fake_pipeline, named
from helpers.kv_checker import HashModel, Setup, chain, cpu_torch, make_arena

from quail.backends.quail.executor.admission import pages_for
from quail.backends.quail.executor.answer_admission import (
    HeadroomAdmission,
    _allocate,
    admission_cost,
    allocate_headroom,
)
from quail.backends.quail.executor.map_decoder import MapDecoder
from quail.backends.quail.executor.model_operator import gated_stages
from quail.backends.quail.executor.operators.classify import ClassifyOperator
from quail.backends.quail.executor.operators.filter import ConditionGate, FilterOperator
from quail.backends.quail.executor.operators.map import MapOperator
from quail.backends.quail.executor.stage_executor import StageExecutor
from quail.backends.quail.executor.stages import Stage
from quail.common.budgets import chunk_budget
from quail.common.decode import DecodeCost
from quail.common.tokens import prefix_tree
from quail.execution.answer_stops import answer_stop
from quail.specs import DEVICES, QWEN3_4B_FP8

VOCABULARY = 1024
STOP = VOCABULARY - 1


def next_token(h: int) -> int:
    """The token the model chooses after a row whose hash is h."""
    return STOP if h % 5 == 0 else 10 + h % 900


class TokenModel(HashModel):
    """Answer each read row with a one-hot of the token its hash chooses."""

    def __init__(self, arena):
        super().__init__(arena, answers={}, canvas=())
        self.shared_reads = 0   # passes whose rows read shared pages together
        self.admitted = set()
        self.decode_slots = []

    def forward_chunk(self, chunk):
        self.admitted.update(chunk.fresh_keys)
        if chunk.decode_rows is not None:
            self.decode_slots.append(set(chunk.decode_rows.slots.tolist()))
        ids = chunk.input_ids.tolist()
        positions = chunk.positions.tolist()
        hashes = [None] * len(ids)
        if chunk.attention_mode == "unified":
            self._unified(self._whole(chunk.meta), ids, positions, hashes)
        else:
            self._tree(chunk.meta, ids, positions, hashes)
        self._check_state(chunk.meta, ids, positions, hashes)
        rows = chunk.final_indices.tolist()
        out = torch.zeros(len(rows), VOCABULARY)
        out[torch.arange(len(rows)),
            torch.tensor([next_token(hashes[row]) for row in rows])] = 1.0
        return out


    def _whole(self, meta):
        """Reconstruct each sequence's full context with shared pages first."""
        unified, shared = meta["unified"], meta["shared"]
        if shared is None:
            return unified
        self.shared_reads += 1
        cu = unified["cu_q"].tolist()
        sequence = {row: i for i, (start, end) in enumerate(zip(cu, cu[1:]))
                    for row in range(start, end)}
        table = [list(row) for row in unified["table"].tolist()]
        used = unified["used"].tolist()
        rows, groups = shared["rows"].tolist(), shared["cu_q"].tolist()
        tokens = shared["used"].tolist()
        for g, pages in enumerate(shared["table"].tolist()):
            pages = pages[:-(-tokens[g] // self.page)]
            for i in {sequence[row] for row in rows[groups[g]:groups[g + 1]]}:
                table[i] = pages + table[i]
                used[i] += tokens[g]
        width = max(map(len, table))
        return dict(unified, used=torch.tensor(used), table=torch.tensor(
            [row + [0] * (width - len(row)) for row in table]))


class Bits:
    """A filter readout: a row passes when its chosen token is odd."""

    dtype = None
    trailing_rows = 1
    normalize = False

    @staticmethod
    def submit(normed):
        return (normed.argmax(dim=1) % 2).tolist()

    @staticmethod
    def result(handle):
        return handle


def greedy(prompt, limit):
    """The answer greedy decoding writes after a prompt."""
    tokens = []
    while len(tokens) < limit:
        token = next_token(chain(prompt + tokens))
        if token == STOP:
            break
        tokens.append(token)
    return tokens


def map_node(name, tail, limit, attention=""):
    return SimpleNamespace(attention=attention, spec=SimpleNamespace(
        name=name, prompt_token_parts=((), tuple(tail)), max_answer_tokens=limit,
        expected_answer_tokens=min(64, limit), aliases=("d",),
        output_columns=("d", name)))


def events_torch(lag):
    """CPU torch whose events report done only after lag queries."""
    torch_ = cpu_torch()

    def event(**kw):
        asked = []

        def query():
            asked.append(True)
            return len(asked) > lag

        return SimpleNamespace(record=lambda: None, query=query,
                               synchronize=lambda: None,
                               elapsed_time=lambda other: 1.0)

    torch_.cuda.Event = event
    return torch_


def classification_and_condition(ids):
    labels = [None] * len(ids)

    def classify(anchor, row):
        labels[anchor] = "keep" if row[0] else "drop"
        return True

    classification = ClassifyOperator(
        SimpleNamespace(spec=SimpleNamespace(name="label", aliases=("d",),
                                              output_columns=("d", "label"))), ids,
        SimpleNamespace(labels=labels, stages=[Stage(
            suffixes=[[702]], frame=[700, 701], single=True,
            readout=Bits(), decide=classify)]))

    condition = ConditionGate(SimpleNamespace(
        node_id="condition", tested_columns=("label",),
        predicate=sql_condition("label = 'keep'", {"label": pa.string()}, "d")),
        {"label": classification}, classification, None)
    return classification, condition


def check_map_answers_equal_greedy_decoding(monkeypatch, budget, question, lag,
                                           path):
    cpu_staging(monkeypatch)
    rng = np.random.default_rng(0)
    documents = [rng.integers(20, 900, size=int(n)).tolist()
                 for n in rng.integers(3, 30, size=12)]
    tails = [[500, 501, 502], [600, 601]]
    limits = [6, 4]
    setup = Setup(path=path, pages=200, budget=budget)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk,
                             tree_attention=True, canvas_ids=())
    torch_ = events_torch(lag)
    ids = list(range(len(documents)))
    maps = MapOperator(None, [map_node("a", tails[0], limits[0]),
                          map_node("b", tails[1], limits[1])], ids, 0)
    parts = [maps]
    if question is not None:
        node = SimpleNamespace(question_token_ids=question, negated=False)
        parts = [FilterOperator(node, ids, Bits(), 0), maps]
    stages = gated_stages(parts)
    prefixes, keys, tree, dependencies = maps.branch_inputs(
        documents, [("d", i) for i in ids], None, setup.page_tokens, len(stages) - 1)
    decoder = MapDecoder(torch_, torch.eye(VOCABULARY), len(prefixes), limits,
                         [STOP], setup.page_tokens)
    maps.decoder = decoder
    stats = {}
    StageExecutor(torch_, arena, pipeline, stages, prefixes, budget,
               anchor_keys=keys, attention_mode=path, prefix_tree=tree,
               decoder=decoder, dependencies=dependencies, stats=stats).run()
    passed = [question is None
              or next_token(chain(document + question)) % 2 == 1
              for document in documents]
    for q, (tail, limit) in enumerate(zip(tails, limits)):
        assert maps.asked[q].tolist() == passed
        asked = np.flatnonzero(maps.asked[q])
        got = [answer.tolist() for answer in decoder.answers(q, maps._slots(q, asked))]
        want = [greedy(documents[d] + tail, limit) for d in asked]
        assert got == want, f"map {q}"
        # answers that stop early and answers cut at the limit
        assert {len(answer) == limit for answer in want} == {True, False}
    dropped = np.flatnonzero(~np.asarray(passed))
    for q in range(len(tails)):
        slots = maps._slots(q, dropped)
        assert not decoder.fed[slots].any()
        assert all(not decoded.intersection(slots) for decoded in model.decode_slots)
        if q:
            assert all(keys[a] not in model.admitted for a in slots)
    assert any(set(maps.slots[:, d]).issubset(decoded)
               for d in np.flatnonzero(passed) for decoded in model.decode_slots)
    assert stats["borrowed_tokens"] > 0
    assert decoder.rows_fed.min() > 0
    assert (question is None) == all(passed)
    assert not decoder.active
    assert not arena.accounting.owned


def test_map_answers_equal_greedy_decoding(monkeypatch):
    for budget, question, lag, path in [
        (40, None, 0, "unified"),
        (400, [700, 701], 3, "tree"),
    ]:
        named(
            f"budget={budget} question={question} lag={lag} path={path}",
            check_map_answers_equal_greedy_decoding,
            monkeypatch=monkeypatch, budget=budget, question=question, lag=lag,
            path=path)


def check_conditions_gate_all_branches_and_limits_wait_for_every_answer(
        monkeypatch, pages, limit, lag):
    cpu_staging(monkeypatch)
    rng = np.random.default_rng(7)
    documents = [rng.integers(20, 900, size=24).tolist() for _ in range(12)]
    documents.sort(
        key=lambda document: next_token(chain(document + [700, 701, 702])) % 2)
    ids = list(range(len(documents)))
    tails, limits = [[500, 501], [600, 601], [650, 651]], [1, 7, 9]
    setup = Setup(path="unified", pages=pages, budget=200)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=())
    torch_ = events_torch(lag)
    classification, condition = classification_and_condition(ids)
    labels = classification.plan.labels
    maps = MapOperator(None, [map_node(f"m{q}", tail, answer_limit, "tree")
                          for q, (tail, answer_limit) in enumerate(zip(tails, limits))],
                   ids, 0)
    stages = gated_stages([classification, condition, maps])
    assert len(stages) == 2
    prefixes, keys, tree, dependencies = maps.branch_inputs(
        documents, [("d", i) for i in ids], None, setup.page_tokens, 1)
    decoder = MapDecoder(torch_, torch.eye(VOCABULARY), len(prefixes), limits,
                         [STOP], setup.page_tokens)
    maps.decoder = decoder
    survivors = []

    def settled(anchor, survived, row):
        if anchor < len(documents) and survived:
            survivors.append(anchor)

    stats = {}
    StageExecutor(torch_, arena, pipeline, stages, prefixes, setup.budget,
               anchor_keys=keys, prefix_tree=tree, dependencies=dependencies,
               decoder=decoder, on_settled=settled, stats=stats,
               limit=limit, survival=1.0).run()
    # a branch settles at its own end, so documents in flight when the
    # limit is reached still finish; the limit counts whole documents
    assert (len(survivors) == labels.count("keep") if limit is None
            else limit <= len(survivors) <= labels.count("keep"))
    assert "drop" in labels
    for q, (tail, answer_limit) in enumerate(zip(tails, limits)):
        assert set(np.flatnonzero(maps.asked[q])) == set(survivors)
        got = [answer.tolist() for answer in decoder.answers(
            q, maps._slots(q, survivors))]
        assert got == [greedy(documents[d] + tail, answer_limit) for d in survivors]
        for d, label in enumerate(labels):
            if label != "keep":
                slot = maps.slots[q, d]
                assert decoder.fed[slot] == 0
                if q:
                    assert keys[slot] not in model.admitted
    assert stats["borrowed_tokens"] > 0
    assert not decoder.active
    assert not arena.accounting.owned


def test_conditions_gate_all_branches_and_limits_wait_for_every_answer(monkeypatch):
    for pages, limit, lag in [(6, 2, 3), (300, None, 0)]:
        named(
            f"pages={pages} limit={limit} lag={lag}",
            check_conditions_gate_all_branches_and_limits_wait_for_every_answer,
            monkeypatch=monkeypatch, pages=pages, limit=limit, lag=lag)


def check_fused_document_operators_equal_running_each_operator_alone(
        monkeypatch, num_maps, limit, pages):
    cpu_staging(monkeypatch)
    rng = np.random.default_rng(11)
    documents = [rng.integers(20, 900, size=24).tolist() for _ in range(20)]
    ids = list(range(len(documents)))
    nodes = [map_node(f"m{q}", tail, answer_limit, "tree")
             for q, (tail, answer_limit) in enumerate(zip(
                 [[500, 501], [600, 601], [650, 651]], [1, 7, 9]))][:num_maps]
    setup = Setup(path="unified", pages=pages, budget=200)
    question = SimpleNamespace(question_token_ids=[750, 751], negated=False)

    def run(parts, ids, limit=None):
        arena = make_arena(setup)
        model = TokenModel(arena)
        pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=())
        torch_ = events_torch(3)
        stages = gated_stages(parts)
        prefixes, keys = [documents[d] for d in ids], [("d", d) for d in ids]
        maps = next((part for part in parts if isinstance(part, MapOperator)), None)
        decoder, tree, dependencies = None, None, {}
        if maps is not None:
            prefixes, keys, tree, dependencies = maps.branch_inputs(
                prefixes, keys, tree, setup.page_tokens, len(stages) - 1)
            decoder = MapDecoder(torch_, torch.eye(VOCABULARY), len(prefixes),
                                 maps.answer_limits, [STOP], setup.page_tokens)
            maps.decoder = decoder
        every, _, _ = StageExecutor(
            torch_, arena, pipeline, stages, prefixes, setup.budget,
            anchor_keys=keys, prefix_tree=tree, dependencies=dependencies,
            decoder=decoder, limit=limit, survival=1.0).run()
        assert not arena.accounting.owned
        return every

    classification, condition = classification_and_condition(ids)
    maps = MapOperator(None, nodes, ids, 0)
    run([FilterOperator(question, ids, Bits()), classification, condition, maps],
        ids, limit)
    kept = np.flatnonzero(maps.asked[0]).tolist()
    fused = [{"id": ids[d], "label": classification.plan.labels[d], **{
        node.spec.name: maps.decoder.answers(q, maps._slots(q, [d]))[0].tolist()
        for q, node in enumerate(nodes)}} for d in kept]
    assert all(np.flatnonzero(asked).tolist() == kept for asked in maps.asked)

    every = run([FilterOperator(question, ids, Bits())], ids)
    survivors = [ids[d] for d in sorted(every[0]) if every[0][d][0]]
    classification, condition = classification_and_condition(survivors)
    run([classification], survivors)
    separate = [{"id": d, "label": classification.plan.labels[a]}
                for a, d in enumerate(survivors)
                if condition.gate(("d", d)) is not Stage.DROP]
    survivors = [row["id"] for row in separate]
    for node in nodes:
        maps = MapOperator(None, [node], survivors, 0)
        run([maps], survivors)
        for a, row in enumerate(separate):
            answer = maps.decoder.answers(0, [a])[0].tolist()
            assert answer == greedy(documents[row["id"]]
                                    + list(node.spec.prompt_token_parts[1]),
                                    node.spec.max_answer_tokens)
            row[node.spec.name] = answer
    assert len(separate) > 2
    assert fused == separate[:limit]


def test_fused_document_operators_equal_running_each_operator_alone(monkeypatch):
    for num_maps, limit, pages in [
    (1, None, 300), (2, None, 6), (3, 2, 6)]:
        named(
            f"num_maps={num_maps} limit={limit} pages={pages}",
            check_fused_document_operators_equal_running_each_operator_alone,
            monkeypatch=monkeypatch, num_maps=num_maps, limit=limit, pages=pages)


def batch_decode(tokens, skip_special_tokens=True):
    return [" ".join(str(int(token)) for token in answer) for answer in tokens]


def map_state(setup, arena, forward_chunk):
    pipeline = fake_pipeline(forward_chunk=forward_chunk, canvas_ids=())
    return SimpleNamespace(
        torch=events_torch(3), chunk_tokens=setup.budget, async_answers=Bits(),
        loaded_model=SimpleNamespace(
            arena=arena, pipeline=pipeline, input_staging=None,
            model_spec=QWEN3_4B_FP8,
            model=SimpleNamespace(quail_full_head=torch.eye(VOCABULARY)),
            tokenizer=SimpleNamespace(stop_ids=[STOP], decode_batch=batch_decode)))


# every setting appears in some case
def check_evicted_answers_recompute_exactly_with_gates_and_limits(
        monkeypatch, num_maps, limit, lag, budget, stop_modulus, path,
        state_slots=0, window=None):
    cpu_staging(monkeypatch)
    monkeypatch.setattr(__name__ + ".next_token", lambda h: (
        STOP if stop_modulus and h % stop_modulus == 0 else 10 + h % 900))
    rng = np.random.default_rng(19)
    documents = [[20, 21, 22, 23] + rng.integers(20, 400, size=4).tolist()
                 for _ in range(12)]
    ids = list(range(len(documents)))
    tails = [[500, 501], [600, 601], [650, 651]][:num_maps]
    limits = [24, 20, 28][:num_maps]
    setup = Setup(path=path, pages=16, page_tokens=4, budget=budget,
                  state_slots=state_slots, window=window, sliding_pages=16)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=(),
                             tree_attention=True)
    torch_ = events_torch(lag)
    classification, condition = classification_and_condition(ids)
    maps = MapOperator(None, [map_node(f"m{q}", tail, answer_limit, "tree")
                          for q, (tail, answer_limit) in enumerate(zip(tails, limits))],
                   ids, 0)
    stages = gated_stages([classification, condition, maps])
    prefixes, keys, tree, dependencies = maps.branch_inputs(
        documents, [("d", i) for i in ids], prefix_tree(documents, setup.page_tokens),
        setup.page_tokens, 1)
    # A one-token prior predicts no growth, so answers outgrow their
    # initial pages and the tight arena evicts some.
    decoder = MapDecoder(torch_, torch.eye(VOCABULARY), len(prefixes), limits,
                         [STOP], setup.page_tokens,
                         expected_tokens=[1] * len(limits))
    maps.decoder = decoder
    stats = {}
    StageExecutor(torch_, arena, pipeline, stages, prefixes, budget,
               anchor_keys=keys, prefix_tree=tree, dependencies=dependencies,
               decoder=decoder, stats=stats, limit=limit, attention_mode=path).run()
    asked = np.flatnonzero(maps.asked[0])
    assert len(asked) >= (limit or 1)
    assert all(classification.plan.labels[a] == "keep" for a in asked)
    for q, (tail, answer_limit) in enumerate(zip(tails, limits)):
        np.testing.assert_array_equal(maps.asked[q], maps.asked[0])
        got = [answer.tolist() for answer in decoder.answers(q, maps._slots(q, asked))]
        assert got == [greedy(documents[a] + tail, answer_limit) for a in asked]
    # one map in a roomy pass can finish within what the arena frees;
    # several always outgrow it
    if num_maps > 1:
        assert stats["num_evictions"] > 0
    # an evicted answer whose last token in flight ends it needs no recompute
    assert stats["recomputed_tokens"] == 0 or stats["num_evictions"] > 0
    if state_slots:
        assert stats["recomputed_tokens"] > 0
        assert model.state_starts.max() > 1
        assert len(arena.accounting.free_slots) == state_slots
    assert not decoder.active
    assert not arena.accounting.owned


def test_evicted_answers_recompute_exactly_with_gates_and_limits(monkeypatch):
    for num_maps, limit, lag, budget, stop_modulus, path, state_slots, window in [
        (3, None, 3, 20, 0, "tree", 0, None),
        (1, 2, 0, 200, 19, "tree", 0, None),
        (2, 2, 0, 20, 0, "unified", 0, None),
        # hybrid models recompute from checkpoint slots and reuse them
        (3, None, 0, 20, 0, "unified", 24, 5),
        (3, None, 3, 200, 0, "unified", 24, None),
    ]:
        named(
            f"num_maps={num_maps} limit={limit} lag={lag} budget={budget} "
            f"stop_modulus={stop_modulus} path={path} "
            f"state_slots={state_slots} window={window}",
            check_evicted_answers_recompute_exactly_with_gates_and_limits,
            monkeypatch=monkeypatch, num_maps=num_maps, limit=limit, lag=lag,
            budget=budget, stop_modulus=stop_modulus, path=path,
            state_slots=state_slots, window=window)


def test_eviction_takes_the_answers_with_the_most_tokens_left_to_write():
    decoder = MapDecoder(events_torch(0), torch.eye(VOCABULARY), 4,
                         [24, 6], [STOP], 4, expected_tokens=[12, 3])
    decoder.answer_slots = {0: np.arange(2), 1: np.arange(2, 4)}
    for a, q in enumerate([0, 0, 1, 1]):
        decoder.start(a, q, 8, [0, 1, 2])
    decoder.written[0][:2] = [2, 23]
    decoder.written[1][2:] = [1, 5]
    order = decoder.eviction_order().tolist()
    assert order[0] == 0
    assert order.index(2) < order.index(1)
    assert order.index(2) < order.index(3)
    decoder.pause(0)
    assert 0 not in decoder.eviction_order()

    # short prompts end after 3 tokens, long ones run to the limit; two
    # answers that wrote 2 tokens each differ only in their prompt length
    num_documents = 20
    decoder = MapDecoder(events_torch(0), torch.eye(VOCABULARY), num_documents,
                         [24], [STOP], 4, expected_tokens=[12])
    decoder.answer_slots = {0: np.arange(num_documents)}
    prefixes = [8] * 10 + [2000] * 10
    for a in [*range(2, 10), *range(12, 20)]:
        decoder.lengths[0][a] = decoder.written[0][a] = 3 if a < 10 else 24
    admission = HeadroomAdmission(decoder, prefixes, 6, {}, [0] * num_documents,
                                  lambda tokens: pages_for(tokens, 4),
                                  choose_headroom=False, bucket_answers=1)
    decoder.start(0, 0, 14, [0, 1, 2, 3])
    decoder.start(10, 0, 2006, [4, 5, 6, 7])
    decoder.written[0][[0, 10]] = 2
    assert decoder.eviction_order()[0] == 0
    assert admission.eviction_order()[0] == 10


def test_recomputed_documents_keep_shared_reads_correct_at_later_map_stages(
        monkeypatch):
    cpu_staging(monkeypatch)
    monkeypatch.setattr(__name__ + ".next_token", lambda h: 10 + h % 900)
    documents = [list(range(20, 24)) + list(range(30 + a, 34 + a))
                 for a in range(8)]
    ids = list(range(len(documents)))
    setup = Setup(path="unified", pages=20, page_tokens=4, budget=24)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=())
    torch_ = events_torch(3)
    tails = [[500, 501], [600, 601], [650, 651], [670, 671]]
    limits = [16, 28, 20, 24]
    nodes = [map_node(f"m{q}", tail, answer_limit, "tree")
             for q, (tail, answer_limit) in enumerate(zip(tails, limits))]
    first = MapOperator(None, nodes[:2], ids, 0)
    second = MapOperator(None, nodes[2:], ids, 2)
    question = [750, 751]
    node = SimpleNamespace(question_token_ids=question, negated=False)
    parts = [first, FilterOperator(node, ids, Bits(), 0), second]
    stages = gated_stages(parts)
    prefixes, keys, tree, dependencies = first.branch_inputs(
        documents, [("d", a) for a in ids], prefix_tree(documents, 4), 4, 0)
    prefixes, keys, tree, added = second.branch_inputs(prefixes, keys, tree, 4, 2)
    dependencies.update(added)
    decoder = MapDecoder(torch_, torch.eye(VOCABULARY), len(prefixes), limits,
                         [STOP], 4)
    first.decoder = second.decoder = decoder
    stats = {}
    StageExecutor(torch_, arena, pipeline, stages, prefixes, setup.budget,
               anchor_keys=keys, prefix_tree=tree, dependencies=dependencies,
               decoder=decoder, stats=stats).run()
    passed = [bool(next_token(chain(document + question)) % 2)
              for document in documents]
    for q, (tail, answer_limit) in enumerate(zip(tails, limits)):
        part, index = (first, q) if q < 2 else (second, q - 2)
        np.testing.assert_array_equal(part.asked[index], True if q < 2 else passed)
        asked = np.flatnonzero(part.asked[index])
        got = [answer.tolist() for answer in decoder.answers(
            q, part._slots(index, asked))]
        assert got == [greedy(documents[a] + tail, answer_limit) for a in asked]
    assert stats["num_evictions"] > 0
    assert not arena.accounting.owned


def run_maps_under_eviction(monkeypatch, mode, num_maps, budget, lag, path):
    """Run maps over twelve documents in a 20-page pool.

    Returns:
        The run's stats, the token model, and each map's answers, after
        checking every answer equals greedy decoding.
    """
    cpu_staging(monkeypatch)
    monkeypatch.setenv("QUAIL_ANSWER_ADMISSION", mode)
    monkeypatch.setattr(__name__ + ".next_token", lambda h: (
        STOP if h % 7 == 0 else 10 + h % 900))
    rng = np.random.default_rng(23)
    documents = [[20, 21, 22, 23] + rng.integers(20, 400, size=4 + 4 * (i % 3)).tolist()
                 for i in range(12)]
    ids = list(range(len(documents)))
    tails = [[500, 501], [600, 601], [650, 651]][:num_maps]
    limits = [24, 20, 28][:num_maps]
    setup = Setup(path=path, pages=20, page_tokens=4, budget=budget)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=(),
                             tree_attention=True)
    maps = MapOperator(None, [map_node(f"m{q}", tail, answer_limit, "tree")
                          for q, (tail, answer_limit) in enumerate(zip(tails, limits))],
                   ids, 0)
    prefixes, keys, tree, dependencies = maps.branch_inputs(
        documents, [("d", i) for i in ids], prefix_tree(documents, setup.page_tokens),
        setup.page_tokens, 0)
    decoder = MapDecoder(events_torch(lag), torch.eye(VOCABULARY), len(prefixes),
                         limits, [STOP], setup.page_tokens,
                         expected_tokens=[1] * len(limits))
    maps.decoder = decoder
    stats = {}
    StageExecutor(events_torch(lag), arena, pipeline, gated_stages([maps]), prefixes,
               budget, anchor_keys=keys, prefix_tree=tree, dependencies=dependencies,
               decoder=decoder, stats=stats, attention_mode=path,
               decode_cost=DecodeCost.from_specs(QWEN3_4B_FP8,
                                                 DEVICES["h100-sxm"])).run()
    answers = []
    for q, (tail, answer_limit) in enumerate(zip(tails, limits)):
        got = [answer.tolist() for answer in decoder.answers(q, maps._slots(q, ids))]
        assert got == [greedy(documents[a] + tail, answer_limit) for a in ids]
        answers.append(got)
    assert not decoder.active
    assert not arena.accounting.owned
    return stats, model, answers


def check_headroom_admission_answers_equal_greedy_decoding_under_eviction(
        monkeypatch, mode, num_maps, budget, lag, path):
    stats, model, _ = run_maps_under_eviction(monkeypatch, mode, num_maps, budget,
                                              lag, path)
    assert stats["answer_admission"] == mode
    work = stats["pass_work"]
    assert work["replay_tokens"] == stats["recomputed_tokens"]
    assert work["decode_rows"] == sum(len(slots) for slots in model.decode_slots)
    assert work["sol_s"] > 0


def test_headroom_admission_answers_equal_greedy_decoding_under_eviction(
        monkeypatch, tmp_path):
    for mode, num_maps, budget, lag, path in [
        ("headroom", 3, 20, 0, "tree"),
        ("headroom=0", 1, 200, 3, "unified"),
    ]:
        named(
            f"mode={mode} num_maps={num_maps} budget={budget} lag={lag} "
            f"path={path}",
            check_headroom_admission_answers_equal_greedy_decoding_under_eviction,
            monkeypatch=monkeypatch, mode=mode, num_maps=num_maps, budget=budget,
            lag=lag, path=path)

    # the trace is written only once the run returns
    monkeypatch.setenv("QUAIL_HEADROOM_TRACE", str(tmp_path))
    arenas = []
    built = make_arena

    def kept_arena(setup):
        arenas.append(built(setup))
        return arenas[-1]

    monkeypatch.setattr(__name__ + ".make_arena", kept_arena)
    _, model, _ = run_maps_under_eviction(monkeypatch, "headroom", 3, 20, 2, "tree")
    assert not list(tmp_path.iterdir())
    (arena,) = arenas
    arena.write_trace_files()
    (path,) = tmp_path.iterdir()
    trace = json.loads(path.read_text())
    assert trace["rebuilds"] and trace["page_tokens"] == 4
    assert not arena.trace_files

    # twelve documents, three maps each: map 0 is the document's own slot
    slots = np.vstack((np.arange(12), np.arange(12, 36).reshape(12, 2).T))
    first_pass = {}
    for index, decoding in enumerate(model.decode_slots):
        for slot in decoding:
            first_pass.setdefault(slot, index)
    starts = [{first_pass[int(slot)] for slot in slots[:, document]}
              for document in range(12)]
    assert any(len(passes) > 1 for passes in starts)


def headroom_admission(written=0, ended=(), expected_tokens=16, limit=32,
                       num_documents=3, prefix_tokens=8):
    decoder = MapDecoder(events_torch(0), torch.eye(VOCABULARY), num_documents,
                         [limit], [STOP], 4, expected_tokens=[expected_tokens])
    decoder.answer_slots = {0: np.arange(num_documents)}
    for a, length in ended:
        decoder.lengths[0][a] = length
        decoder.written[0][a] = length
    cost = DecodeCost.from_specs(QWEN3_4B_FP8, DEVICES["h100-sxm"])
    admission = HeadroomAdmission(decoder, [prefix_tokens] * num_documents, 6, {},
                                  [0] * num_documents,
                                  lambda tokens: pages_for(tokens, 4), cost)
    return decoder, admission


def test_headroom_admission_admits_a_document_whose_prompt_and_headroom_fit():
    # without chosen headroom, a prompt that fits is admitted unless replays wait
    decoder = MapDecoder(events_torch(0), torch.eye(VOCABULARY), 2,
                         [32], [STOP], 4, expected_tokens=[16])
    decoder.answer_slots = {0: np.arange(2)}
    decoder.start(0, 0, 10, [0, 1, 2, 3])
    admission = HeadroomAdmission(decoder, [8, 8], 6, {}, [0, 0],
                                  lambda tokens: pages_for(tokens, 4),
                                  choose_headroom=False)
    admission.refresh(np.array([0, -1]))
    assert admission.allows(1, 4, 4)
    assert not admission.allows(1, 3, 4)
    decoder.pause(0)
    admission.refresh(np.array([0, -1]), replay_pages=4)
    assert not admission.allows(1, 4, 4)
    assert admission.allows(1, 8, 4)
    assert admission.waits()

    # a new document leaves running headroom alone when pages are ample
    decoder, admission = headroom_admission(ended=[(2, 30)], prefix_tokens=8000)
    decoder.start(0, 0, 8006, list(range(2003)))
    admission.refresh(np.array([0, -1, -2]), free_pages=1000)
    held = int(admission._remaining(np.array([0]))[0])
    assert held > 0
    assert not admission.allows(1, 3, 4)
    for prompt_pages in (4, 1):
        assert admission.allows(1, 1000, prompt_pages)
        assert admission._remaining(np.array([0]))[0] == held
    admission.admit(1)
    assert admission._remaining(np.array([0]))[0] == held
    assert admission.headroom_pages + 4 <= 1000

    # a second document in a round shrinks the first one's headroom to fit
    decoder, admission = headroom_admission(prefix_tokens=8, limit=128,
                                            expected_tokens=64)
    admission.refresh(np.array([-1, -1, -1]), free_pages=30)
    assert admission.allows(0, 30, 4)
    admission.admit(0)
    first = admission.headroom_pages
    assert first == 30 - 4
    assert admission.allows(1, 26, 4)
    admission.admit(1)
    assert admission.headroom_pages < first
    assert admission.headroom_pages <= 30 - 8

    # survival curves match a full recount after answers end unseen
    decoder, admission = headroom_admission(num_documents=60, limit=32,
                                            expected_tokens=8)
    admission.curves.bucket_answers = 1
    stages = np.full(60, -1)
    admission.refresh(stages, free_pages=1000)
    rng = np.random.default_rng(5)
    for a in range(40):
        decoder.start(a, 0, 14, [4 * a, 4 * a + 1, 4 * a + 2, 4 * a + 3])
        decoder.written[0][a] = rng.integers(0, 20)
    admission.refresh(stages, free_pages=1000)
    # half end as a settle ends them; slot 50 starts and ends between refreshes
    for a in [*range(0, 40, 2), 50]:
        decoder.lengths[0][a] = decoder.written[0][a] = rng.integers(1, 32)
        decoder.map[a] = -1
        decoder.ended_log.append(np.array([a]))
    decoder.written[0][1] += 3
    admission.refresh(stages, free_pages=1000)
    recount = HeadroomAdmission(decoder, [8] * 60, 6, {}, [0] * 60,
                                lambda tokens: pages_for(tokens, 4),
                                admission.decode_cost, bucket_answers=1)
    recount.refresh(stages, free_pages=1000)
    assert np.array_equal(admission.curves.map_counts, recount.curves.map_counts)
    assert np.allclose(admission.curves.whole, recount.curves.whole)
    assert np.allclose(admission.curves.buckets, recount.curves.buckets)


def test_headroom_admission_reserves_pages_under_high_kv_read_decode_load():
    device = DEVICES["h100-sxm"]
    cost = DecodeCost.from_specs(QWEN3_4B_FP8, device)
    page_tokens = device.page_tokens
    num_documents = 260
    num_maps = 3
    num_slots = num_documents * num_maps
    limits = [1024] * num_maps
    decoder = MapDecoder(
        events_torch(0), torch.eye(4), num_slots, limits, [3], page_tokens,
        expected_tokens=[200] * num_maps,
    )
    decoder.answer_slots = {
        m: np.arange(m * num_documents, (m + 1) * num_documents)
        for m in range(num_maps)
    }
    for m in range(num_maps):
        for d in range(251, num_documents):
            slot = m * num_documents + d
            length = 200 + 75 * (d - 251)
            decoder.lengths[m][slot] = length
            decoder.written[m][slot] = length

    prefixes = [295] * num_slots
    dependencies = {}
    shared = [0] * num_slots
    for d in range(num_documents):
        for m in range(1, num_maps):
            slot = m * num_documents + d
            dependencies[slot] = (d, 0)
            shared[slot] = 288
    admission = HeadroomAdmission(
        decoder, prefixes, 16, dependencies, shared,
        lambda tokens: pages_for(tokens, page_tokens),
        decode_cost=cost, chunk_tokens=chunk_budget(QWEN3_4B_FP8, device),
    )
    stages = np.full(num_slots, -1)
    page = 1
    for d in range(251):
        for m in range(num_maps):
            slot = m * num_documents + d
            origin = 295 + 16
            written = 150
            num_pages = pages_for(origin + written, page_tokens)
            decoder.start(slot, m, origin, list(range(page, page + num_pages)))
            page += num_pages
            decoder.written[m][slot] = written
            decoder.fed[slot] = written
            stages[slot] = 0
    for d in range(251, num_documents):
        for m in range(num_maps):
            stages[m * num_documents + d] = -2

    admission.refresh(stages, free_pages=4000)
    assert admission.work.tokens == 753
    assert admission.work.kv_read > 300_000
    assert admission.held_risk[:, 0].min() > 0
    assert admission.headroom_pages > 0
    assert (admission.held_pages > 0).any()
    assert admission.price is not None and admission.price > 0

    # CUAD-22 / long-prompt regime keeps reserving headroom and pricing risk
    num_cuad_documents = 25
    cuad_decoder = MapDecoder(
        events_torch(0), torch.eye(4), num_cuad_documents, [256], [3], page_tokens,
        expected_tokens=[128],
    )
    cuad_decoder.answer_slots = {0: np.arange(num_cuad_documents)}
    for d in range(20, num_cuad_documents):
        cuad_decoder.lengths[0][d] = cuad_decoder.written[0][d] = 200
    cuad_admission = HeadroomAdmission(
        cuad_decoder, [8000] * num_cuad_documents, 16, {}, [0] * num_cuad_documents,
        lambda tokens: pages_for(tokens, page_tokens),
        decode_cost=cost, chunk_tokens=chunk_budget(QWEN3_4B_FP8, device),
    )
    cuad_stages = np.full(num_cuad_documents, -2)
    page = 1
    for d in range(20):
        origin = 8016
        num_pages = pages_for(origin + 32, page_tokens)
        cuad_decoder.start(d, 0, origin, list(range(page, page + num_pages)))
        page += num_pages
        cuad_decoder.written[0][d] = 32
        cuad_decoder.fed[d] = 32
        cuad_stages[d] = 0
    cuad_stages[19] = -1
    cuad_decoder.map[19] = -1
    cuad_admission.refresh(cuad_stages, free_pages=1000)
    assert cuad_admission.held_risk[:, 0].min() > 0
    assert cuad_admission.headroom_pages > 0
    assert not cuad_admission.allows(19, 100, pages_for(8016, page_tokens))


def test_headroom_goes_to_the_answers_whose_rebuild_risk_it_lowers_most():
    # headroom that pays off only after two pages is taken whole or not at all
    risk = np.array([[10.0, 10.0, 0.0], [5.0, 4.0, 4.0]])
    assert allocate_headroom(risk, 2).tolist() == [2, 0]
    assert allocate_headroom(risk, 1).tolist() == [0, 1]
    assert allocate_headroom(risk, 0).tolist() == [0, 0]

    # a search from a nearby price matches a search from scratch
    rng = np.random.default_rng(3)
    for _ in range(50):
        # rows of falling risk, inf past each row's limit
        risk = np.cumsum(-rng.exponential(1.0, size=(40, 17)), axis=1)
        risk = risk - risk.min(axis=1, keepdims=True)
        limits = rng.integers(4, 17, size=40)
        risk[np.arange(17) > limits[:, None]] = np.inf
        budget = int(rng.integers(0, 200))
        chosen, price = _allocate(risk, budget)
        assert price is not None and chosen.sum() <= budget
        assert np.array_equal(allocate_headroom(risk, budget), chosen)
        for hint in (price / 3, price, price * 3):
            assert np.array_equal(_allocate(risk, budget, hint)[0], chosen)

    # admitting a document costs the rebuild risk it pushes onto held answers
    held = np.array([[100.0, 80.0, 0.0]])
    candidate = np.array([[3.0, 3.0, 3.0]])
    extra, chosen = admission_cost(held, np.array([2]), candidate, 1)
    assert extra == 80.0
    assert chosen.tolist() == [1, 0]
    extra, _ = admission_cost(held, np.array([2]), candidate, 2)
    assert extra == 0.0

    # the quick bound never exceeds the rebuild seconds admission adds
    _, admission = headroom_admission(num_documents=60)
    rng = np.random.default_rng(4)

    def grids(rows):
        risk = np.cumsum(-rng.exponential(1.0, size=(rows, 17)), axis=1)
        risk = risk - risk.min(axis=1, keepdims=True)
        risk[np.arange(17) > rng.integers(4, 17, size=rows)[:, None]] = np.inf
        return risk

    for _ in range(50):
        admission.held_slots = np.arange(40)
        admission.held_base = np.zeros(40, dtype=np.int64)
        admission.held_risk = grids(40)
        budget = int(rng.integers(20, 200))
        admission._hold(admission._allocate_held(budget), budget)
        candidate = grids(int(rng.integers(1, 5)))
        left = budget - int(rng.integers(0, 20))
        extra, _ = admission_cost(admission.held_risk, admission.held_pages,
                                  candidate, left)
        bound = admission._least_extra(admission._held_bound(), candidate, left)
        assert bound <= extra + 1e-9


def test_a_borrowed_prefix_is_not_counted_twice_in_attention_pairs():
    from quail.backends.quail.executor.stage_executor import StageExecutor

    keys = ("passes", "decode_rows", "replay_tokens", "prefill_tokens", "pairs",
            "kv_read", "sol_s")
    executor = SimpleNamespace(
        prefix_lengths=[10, 10], decode_cost=None, pass_work=dict.fromkeys(keys, 0),
        borrowing=SimpleNamespace(shared=lambda a: 4 if a == 0 else 0),
        _entry_rows=lambda a, j, start, end, carried: (10 if carried else 0) + 2)
    # document 0 computes tokens 4..11 over 4 borrowed ones: keys 5..12
    StageExecutor._count_pass(executor, [(0, 0, 0, 1, True)], 8, None, ())
    assert executor.pass_work["pairs"] == sum(range(5, 13))
    assert executor.pass_work["kv_read"] == 4
    # a later suffix of document 1 follows its 10 prompt tokens: keys 11 and 12
    StageExecutor._count_pass(executor, [(1, 1, 0, 1, False)], 2, None, ())
    assert executor.pass_work["pairs"] == sum(range(5, 13)) + 11 + 12


class LetterTokenizer:
    """Write token t as the letter t mod 26, so a test can read answers as text."""

    @staticmethod
    def decode_batch(batch):
        return ["".join(chr(97 + int(token) % 26) for token in tokens)
                for tokens in batch]


class SpacedTokenizer(LetterTokenizer):
    """Start each answer with a space, as a model's first token does."""

    @staticmethod
    def decode_batch(batch):
        return [" " + text if text else text
                for text in LetterTokenizer.decode_batch(batch)]


def _tested_map(monkeypatch, when_true):
    """Run a map whose answer is tested to start with its commonest letter.

    Returns the answers greedy decoding writes, as tokens and as text,
    that letter, the answers the map wrote, and its decoder.
    """
    cpu_staging(monkeypatch)
    rng = np.random.default_rng(3)
    documents = [rng.integers(20, 900, size=int(n)).tolist()
                 for n in rng.integers(3, 30, size=16)]
    tail, limit = [500, 501, 502], 8
    wanted = [greedy(document + tail, limit) for document in documents]
    text = LetterTokenizer.decode_batch(wanted)
    # the letter most answers start with; the others are rejected at once
    first = max(set(found[0] for found in text if found), key=[
        found[:1] for found in text].count)
    test = sql_condition(f"a LIKE '{first}%'", {"a": pa.string()}, "d")
    setup = Setup(path="unified", pages=200, budget=400)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=())
    torch_ = events_torch(2)
    ids = list(range(len(documents)))
    node = map_node("a", tail, limit)
    node.stop_tests, node.stop_when_true = (test,), when_true
    maps = MapOperator(None, [node], ids, 0)
    stages = gated_stages([maps])
    prefixes, keys, tree, dependencies = maps.branch_inputs(
        documents, [("d", i) for i in ids], None, setup.page_tokens, 0)
    decoder = MapDecoder(torch_, torch.eye(VOCABULARY), len(prefixes), [limit],
                         [STOP], setup.page_tokens)
    decoder.tokenizer = SpacedTokenizer()
    decoder.answer_stops[0] = answer_stop(node)
    maps.decoder = decoder
    StageExecutor(torch_, arena, pipeline, stages, prefixes, 400, anchor_keys=keys,
               prefix_tree=tree, decoder=decoder, dependencies=dependencies).run()
    got = [answer.tolist() for answer in decoder.answers(0, maps._slots(0, ids))]
    assert not decoder.active
    assert not arena.accounting.owned
    return wanted, text, first, got, decoder


def test_a_map_answer_stops_once_its_test_is_decided(monkeypatch):
    wanted, _, _, got, decoder = _tested_map(monkeypatch, when_true=True)
    # an answer the test settles stops after its first token, either way
    assert got == [want[:1] for want in wanted]
    assert decoder.stopped_early[0] == sum(1 for want in wanted if want)
    assert decoder.rows_fed[0] < sum(map(len, wanted))


def test_a_test_reads_a_map_answer_without_the_space_it_starts_with(monkeypatch):
    wanted, text, first, got, _ = _tested_map(monkeypatch, when_true=False)
    # an answer that passes is written in full: the query returns it
    assert got == [want if found.startswith(first) else want[:1]
                   for want, found in zip(wanted, text)]
    assert any(found.startswith(first) and len(found) > 1 for found in text)


def test_an_answers_text_so_far_is_its_tokens_decoded_from_the_first():
    class ByteTokenizer:
        """Decode token t as byte t, so a character may span tokens."""

        calls = []

        def decode_batch(self, batch):
            self.calls.extend(len(tokens) for tokens in batch)
            return [bytes(int(token) for token in tokens).decode(
                "utf-8", errors="replace") for tokens in batch]

    answer = "naïve café ☕ costs 3€, déjà vu".encode()
    tokenizer = ByteTokenizer()
    decoder = SimpleNamespace(
        partial_texts={}, tokenizer=tokenizer,
        tokens=[np.array([list(answer)])], written=[np.zeros(1, dtype=np.int64)])
    for written in range(1, len(answer) + 1):
        decoder.written[0][0] = written
        ((text, length),) = MapDecoder._partial_texts(decoder, 0, [0])
        # the longest prefix of the tokens that ends on a whole character
        whole = max(n for n in range(written + 1)
                    if not answer[:n].decode("utf-8", errors="replace").endswith("�"))
        assert (text, length) == (answer[:whole].decode(), whole), written
    # each step decodes the new tokens and the piece before them, not
    # the answer from its first token
    assert max(tokenizer.calls) <= 8


def test_a_replay_that_cannot_reserve_lets_resident_replays_go_on():
    arena = make_arena(Setup(path="unified", pages=7, page_tokens=2))
    decoder = SimpleNamespace(
        map=np.array([0, 0]), inflight=np.array([0, 0]),
        copy_pending=np.array([True, False]),
        written={0: np.array([3, 3])}, origin=np.array([4, 4]),
        limits=np.array([8]),
        kv=SimpleNamespace(set_pages=lambda a, pages: None))
    executor = SimpleNamespace(
        decoder=decoder, arena=arena, keys=[("m", 0), ("m", 1)],
        prefix_lengths=[4, 4], capacity_extra=2, _extends=False,
        recomputing={0: 0, 1: 0}, writers={})
    replays = StageExecutor._replays.__get__(executor)
    try:
        for a, _, end in replays(3)[0]:
            executor.recomputing[a] = end
        decoder.copy_pending[:] = False
        assert replays(3)[0] == [(1, 3, 6)]
    finally:
        for handle in executor.writers.values():
            arena.release(handle)


def _assert_tree_coverage(kv, rows, running, positions):
    """Verify shared segments plus own suffix exactly partition [0, pos + 1)."""
    page_tokens = kv.page_tokens
    cu = rows.shared_cu.tolist()
    shared_rows = rows.shared_rows.tolist()
    shared_table = rows.shared_table.tolist()
    shared_used = rows.shared_used.tolist()
    per_row = [[] for _ in range(len(running))]
    for seg in range(len(shared_used)):
        members = shared_rows[cu[seg]:cu[seg + 1]]
        assert len({int(running[r]) for r in members}) >= 2
        tokens = shared_used[seg]
        assert tokens > 0 and tokens % page_tokens == 0
        seg_pages = shared_table[seg][:tokens // page_tokens]
        for r in members:
            per_row[r].append((seg_pages, tokens))
    for r, (slot, position) in enumerate(zip(running.tolist(), positions.tolist())):
        own_len = int(rows.own_lengths[r])
        assert own_len >= 1
        shared_toks = sum(tokens for _, tokens in per_row[r])
        assert shared_toks + own_len == position + 1
        ordered_shared = [
            page for seg_pages, _ in reversed(per_row[r]) for page in seg_pages
        ]
        assert len(ordered_shared) == len(set(ordered_shared))
        own_pages_needed = -(-own_len // page_tokens)
        own_pages = rows.own_table[r, :own_pages_needed].tolist()
        assert not set(ordered_shared).intersection(own_pages)
        expected_pages = kv.pages[slot, :position // page_tokens + 1].tolist()
        assert ordered_shared + own_pages == expected_pages


def _assert_csr_matches_shared_rows(shared, num_tokens, decode_row0, decode_rows):
    """Verify pack_chunk CSR offsets and indices match shared_rows exactly."""
    rows = (decode_row0 + decode_rows.shared_rows).tolist()
    expected = [[] for _ in range(num_tokens)]
    for out_b_row, chunk_row in enumerate(rows):
        expected[chunk_row].append(out_b_row)
    max_depth = max(map(len, expected), default=0)
    if max_depth <= 1:
        assert shared["src_offsets"] is None
        source = shared["source"].tolist()
        for t, hits in enumerate(expected):
            assert source[t] == (hits[0] if hits else -1)
    else:
        assert shared["source"] is None
        offsets = shared["src_offsets"].tolist()
        indices = shared["src_indices"].tolist()
        assert len(offsets) == num_tokens + 1
        for t, hits in enumerate(expected):
            assert indices[offsets[t]:offsets[t + 1]] == hits


def test_one_level_tree_keeps_exact_decode_groups_fallback(monkeypatch):
    from contextlib import ExitStack

    from quail.backends.quail.executor.chunk import decode_groups, pack_chunk
    from quail.backends.quail.executor.groups import FullAttentionGroup

    cpu_staging(monkeypatch)
    page_tokens = 4
    kv = FullAttentionGroup(num_slots=7, page_tokens=page_tokens)
    kv.start(0, [10, 11, 12], parent=None, shared_tokens=0)
    kv.start(1, [10, 11, 13], parent=0, shared_tokens=8)
    kv.start(2, [10, 11, 14], parent=0, shared_tokens=8)
    kv.start(3, [20, 21, 22, 23], parent=None, shared_tokens=0)
    kv.start(4, [20, 21, 22, 24], parent=3, shared_tokens=12)
    kv.start(5, [30, 31], parent=None, shared_tokens=0)
    assert kv.has_multi_level is False

    running = np.array([0, 1, 2, 3, 4, 5], dtype=np.int64)
    positions = np.array([9, 10, 11, 13, 14, 6], dtype=np.int64)
    rows = kv.rows(running, positions, share=True)
    _assert_tree_coverage(kv, rows, running, positions)

    groups, shared = decode_groups(running, kv.parent, kv.borrowed, kv.lead)
    together = shared > 0
    skip = np.where(together, shared // page_tokens, 0)
    np.testing.assert_array_equal(
        rows.own_lengths, positions + 1 - np.where(together, shared, 0))
    member = np.flatnonzero(together)
    order = member[np.argsort(groups[member], kind="stable")]
    starts = np.flatnonzero(np.r_[True, np.diff(groups[order]) != 0])
    np.testing.assert_array_equal(rows.shared_rows, order)
    np.testing.assert_array_equal(
        rows.shared_cu, np.r_[starts, len(order)].astype(np.int32))
    np.testing.assert_array_equal(rows.shared_used, shared[order[starts]])
    assert skip.tolist() == [2, 2, 2, 3, 3, 0]

    arena = make_arena(Setup(path="unified", pages=64, page_tokens=page_tokens))
    with ExitStack() as resources:
        chunk = pack_chunk(
            cpu_torch(), arena, [], attention_mode="unified",
            resources=resources, decode=rows)
    _assert_csr_matches_shared_rows(chunk.meta["shared"], chunk.tokens, 0, rows)


def test_multilevel_tree_decode_covers_every_page_without_overlap_or_gaps(
        monkeypatch):
    from contextlib import ExitStack

    from quail.backends.quail.executor.chunk import pack_chunk
    from quail.backends.quail.executor.groups import FullAttentionGroup

    cpu_staging(monkeypatch)
    page_tokens = 4

    # 2-level fan-out with different borrow lengths from the same parent
    kv2 = FullAttentionGroup(num_slots=4, page_tokens=page_tokens)
    kv2.start(0, [10, 11, 12, 13], parent=None, shared_tokens=0)
    kv2.start(1, [10, 11, 12, 14], parent=0, shared_tokens=12)
    kv2.start(2, [10, 11, 15, 16], parent=0, shared_tokens=8)
    kv2.start(3, [10, 11, 15, 17], parent=2, shared_tokens=12)
    assert kv2.has_multi_level is True
    running2 = np.array([0, 1, 2, 3], dtype=np.int64)
    positions2 = np.array([13, 14, 13, 15], dtype=np.int64)
    rows2 = kv2.rows(running2, positions2, share=True)
    _assert_tree_coverage(kv2, rows2, running2, positions2)
    assert len(rows2.shared_used) == 3

    # 3-level tree with singleton unshared slot and repeated copy-draft rows
    kv3 = FullAttentionGroup(num_slots=6, page_tokens=page_tokens)
    kv3.start(0, [1, 2, 3, 4], parent=None, shared_tokens=0)
    kv3.start(1, [1, 2, 5, 6, 7], parent=0, shared_tokens=8)
    kv3.start(2, [1, 2, 5, 6, 8], parent=1, shared_tokens=16)
    kv3.start(3, [1, 2, 5, 9, 10], parent=1, shared_tokens=12)
    kv3.start(4, [50, 51], parent=None, shared_tokens=0)
    assert kv3.has_multi_level is True
    running3 = np.array([2, 2, 2, 0, 1, 3, 4], dtype=np.int64)
    positions3 = np.array([16, 17, 18, 12, 17, 16, 6], dtype=np.int64)
    rows3 = kv3.rows(running3, positions3, share=True)
    _assert_tree_coverage(kv3, rows3, running3, positions3)
    assert rows3.own_lengths[-1] == 7

    # 5-level AGENT-6 trajectory: s0 <- s1 <- s2 <- s3 <- s4 with 3 maps each
    kv5 = FullAttentionGroup(num_slots=15, page_tokens=page_tokens)
    next_page = 100
    step_pages = []
    for level in range(5):
        base = step_pages[-1] if step_pages else []
        added = list(range(next_page, next_page + 4))
        next_page += 4
        prefix = base + added
        step_pages.append(prefix)
        root_slot = level * 3
        parent = None if level == 0 else (level - 1) * 3
        parent_shared = 0 if level == 0 else len(base) * page_tokens
        kv5.start(root_slot, prefix + [next_page], parent, parent_shared)
        next_page += 1
        for branch in (1, 2):
            kv5.start(
                root_slot + branch, prefix + [next_page],
                root_slot, len(prefix) * page_tokens)
            next_page += 1
    assert kv5.has_multi_level is True
    running5 = np.arange(15, dtype=np.int64)
    positions5 = np.array(
        [(level + 1) * 4 * page_tokens + branch
         for level in range(5) for branch in range(3)],
        dtype=np.int64)
    rows5 = kv5.rows(running5, positions5, share=True)
    _assert_tree_coverage(kv5, rows5, running5, positions5)
    assert len(rows5.shared_used) == 5
    assert int(rows5.shared_used.sum()) == 20 * page_tokens
    assert sorted(np.diff(rows5.shared_cu).tolist()) == [3, 6, 9, 12, 15]

    # Verify pack_chunk CSR with preceding prefill rows (decode_row0 > 0)
    arena = make_arena(Setup(path="unified", pages=128, page_tokens=page_tokens))
    with ExitStack() as resources:
        got = arena.acquire(("prefill", 0), 8, tokens=8)
        assert got is not None
        resources.callback(arena.release, got[0])
        spec = dict(key=("prefill", 0), prefix=[1, 2, 3, 4, 5, 6], f=6,
                    suffixes=[[7, 8]])
        chunk = pack_chunk(
            cpu_torch(), arena, [spec], attention_mode="unified",
            resources=resources, decode=rows5)
    decode_row0 = chunk.meta["unified"]["decode_row0"]
    assert decode_row0 == 8
    _assert_csr_matches_shared_rows(
        chunk.meta["shared"], chunk.tokens, decode_row0, rows5)
    assert chunk.meta["shared"]["src_offsets"][:decode_row0 + 1].tolist() == [0] * 9

    # Full end-to-end 5-level AGENT-6 trajectory through StageExecutor + HashModel
    documents = []
    prefix_tokens = []
    for level in range(5):
        prefix_tokens = prefix_tokens + [
            100 * (level + 1) + k for k in range(4 * page_tokens)]
        documents.append(list(prefix_tokens))
    ids = list(range(len(documents)))
    tails = [[500, 501], [600, 601], [650, 651]]
    limits = [6, 7, 8]
    setup = Setup(path="unified", pages=256, page_tokens=page_tokens, budget=400)
    arena = make_arena(setup)
    model = TokenModel(arena)
    pipeline = fake_pipeline(forward_chunk=model.forward_chunk, canvas_ids=())
    maps = MapOperator(None, [map_node(f"m{q}", tail, limit, "tree")
                              for q, (tail, limit) in enumerate(zip(tails, limits))],
                       ids, 0)
    stages = gated_stages([maps])
    prefixes, keys, tree, dependencies = maps.branch_inputs(
        documents, [("d", i) for i in ids], prefix_tree(documents, page_tokens),
        page_tokens, 0)
    decoder = MapDecoder(events_torch(0), torch.eye(VOCABULARY), len(prefixes),
                         limits, [STOP], page_tokens)
    maps.decoder = decoder
    StageExecutor(
        events_torch(0), arena, pipeline, stages, prefixes, setup.budget,
        anchor_keys=keys, prefix_tree=tree, dependencies=dependencies,
        decoder=decoder, attention_mode="unified").run()
    assert decoder.kv.has_multi_level is True
    assert model.shared_reads > 0
    reads = decoder.read_tokens
    assert reads["alone"] + reads["own"] + reads["shared"] < reads["all"]
    for q, (tail, limit) in enumerate(zip(tails, limits)):
        got = [answer.tolist() for answer in decoder.answers(q, maps._slots(q, ids))]
        assert got == [greedy(documents[d] + tail, limit) for d in ids]
    assert not decoder.active
    assert not arena.accounting.owned


def test_multilevel_tree_decode_invalidates_cache_on_mutations():
    from quail.backends.quail.executor.groups import FullAttentionGroup

    page_tokens = 4
    kv = FullAttentionGroup(num_slots=6, page_tokens=page_tokens)
    kv.start(0, [10, 11, 12], parent=None, shared_tokens=0)
    kv.start(1, [10, 11, 20, 21], parent=0, shared_tokens=8)
    kv.start(2, [10, 11, 20, 22], parent=1, shared_tokens=12)
    kv.start(3, [10, 11, 20, 23], parent=1, shared_tokens=12)
    assert kv.has_multi_level is True

    running = np.array([0, 1, 2, 3], dtype=np.int64)
    positions = np.array([8, 12, 12, 12], dtype=np.int64)
    first = kv.rows(running, positions, share=True)
    _assert_tree_coverage(kv, first, running, positions)

    # Cache hit across advancing positions and private page growth
    kv.add_pages(np.array([0, 1, 2, 3], dtype=np.int64),
                 np.array([40, 41, 42, 43], dtype=np.int32))
    second = kv.rows(running, positions + 4, share=True)
    assert second.shared_rows is first.shared_rows
    _assert_tree_coverage(kv, second, running, positions + 4)

    # Adding a new sibling bumps generation and invalidates cache
    gen_before = kv.generation
    kv.start(4, [10, 11, 30, 31], parent=0, shared_tokens=8)
    assert kv.generation > gen_before
    running_with_4 = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    positions_with_4 = np.array([12, 16, 16, 16, 12], dtype=np.int64)
    third = kv.rows(running_with_4, positions_with_4, share=True)
    _assert_tree_coverage(kv, third, running_with_4, positions_with_4)

    # Detaching/pausing parent slot 1 invalidates cache without corrupting siblings
    gen_before = kv.generation
    kv.detach(1)
    assert kv.generation > gen_before
    survivors = np.array([0, 2, 3, 4], dtype=np.int64)
    survivor_positions = np.array([12, 16, 16, 12], dtype=np.int64)
    fourth = kv.rows(survivors, survivor_positions, share=True)
    _assert_tree_coverage(kv, fourth, survivors, survivor_positions)
    assert len(fourth.shared_used) == 2

    # Even if detached slot 1 is still passed, it reads its own pages cleanly
    with_detached = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    fifth = kv.rows(with_detached, positions_with_4, share=True)
    _assert_tree_coverage(kv, fifth, with_detached, positions_with_4)
    assert int(fifth.own_lengths[1]) == int(positions_with_4[1]) + 1

    # Resuming slot 1 with brand-new pages via set_pages invalidates cache cleanly
    gen_before = kv.generation
    kv.set_pages(1, [70, 71, 72, 73, 74])
    assert kv.generation > gen_before
    sixth = kv.rows(with_detached, positions_with_4, share=True)
    _assert_tree_coverage(kv, sixth, with_detached, positions_with_4)
    assert int(sixth.own_lengths[1]) == int(positions_with_4[1]) + 1

    # MapDecoder.pause invalidates cache and keeps remaining siblings valid
    decoder = MapDecoder(events_torch(0), torch.eye(VOCABULARY), 4,
                         [16], [STOP], page_tokens)
    decoder.share = True
    decoder.start(0, 0, 8, [10, 11, 12])
    decoder.start(1, 0, 12, [10, 11, 20, 21], parent=0, shared_tokens=8)
    decoder.start(2, 0, 12, [10, 11, 20, 22], parent=1, shared_tokens=12)
    decoder.start(3, 0, 12, [10, 11, 20, 23], parent=1, shared_tokens=12)
    before_pause = decoder.rows()
    assert before_pause is not None
    _assert_tree_coverage(
        decoder.kv, before_pause, before_pause.slots, before_pause.positions)
    gen_before = decoder.kv.generation
    decoder.pause(1)
    assert decoder.kv.generation > gen_before
    after_pause = decoder.rows()
    assert after_pause is not None and 1 not in after_pause.slots
    _assert_tree_coverage(
        decoder.kv, after_pause, after_pause.slots, after_pause.positions)


def test_multilevel_lse_merge_matches_direct_full_sequence_attention():
    torch.manual_seed(42)
    heads, dim = 8, 128
    scale = dim ** -0.5

    def sdpa_with_lse(q_row, k_seq, v_seq):
        logits = torch.einsum("hd,shd->hs", q_row.float(), k_seq.float()) * scale
        lse = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        out = torch.einsum("hs,shd->hd", probs, v_seq.float())
        return out, lse

    def merge_multi_reference(out_a, lse_a, out_b, lse_b, src_offsets, src_indices,
                              *, quant=False, ue8m0=False):
        n = out_a.shape[0]
        merged = torch.empty((n, heads, dim), dtype=torch.float32)
        for t in range(n):
            acc = out_a[t].float().clone()
            start = int(src_offsets[t])
            end = int(src_offsets[t + 1])
            if start < end:
                lse = lse_a[t].float().clone()
                for entry in range(start, end):
                    source = int(src_indices[entry])
                    b2 = out_b[source].float()
                    lb = lse_b[source].float()
                    top = torch.maximum(lse, lb)
                    w_a = torch.exp(lse - top)
                    w_b = torch.exp(lb - top)
                    denom = w_a + w_b
                    acc = (acc * w_a[:, None] + b2 * w_b[:, None]) / denom[:, None]
                    lse = top + torch.log(denom)
            merged[t] = acc
        if not quant:
            return merged.to(torch.bfloat16), None
        amax = merged.abs().amax(dim=-1)
        q_scale = torch.maximum(amax, torch.tensor(1e-10)) / 448.0
        if ue8m0:
            q_scale = torch.exp2(torch.ceil(torch.log2(q_scale)))
        q = torch.clamp(merged / q_scale[:, :, None], -448.0, 448.0)
        q_fp8 = q.to(torch.float8_e4m3fn)
        return q_fp8, q_scale

    # Shared segments representing a 5-level tree plus varied depths (0, 1, 2, 3, 5)
    segment_lengths = [16, 20, 12, 24, 16]
    segment_kv = [
        (torch.randn(length, heads, dim, dtype=torch.bfloat16) * 2.5,
         torch.randn(length, heads, dim, dtype=torch.bfloat16))
        for length in segment_lengths
    ]
    row_segments = [
        [],
        [0],
        [1, 0],
        [2, 1, 0],
        [4, 3, 2, 1, 0],
        [4, 3, 2, 1, 0],
    ]
    own_lengths = [11, 1, 5, 7, 1, 9]
    num_rows = len(row_segments)
    q = torch.randn(num_rows, heads, dim, dtype=torch.bfloat16) * 2.0

    out_a = torch.empty((num_rows, heads, dim), dtype=torch.float32)
    lse_a = torch.empty((num_rows, heads), dtype=torch.float32)
    out_b_list, lse_b_list = [], []
    src_offsets = [0]
    src_indices = []
    direct_ref = torch.empty((num_rows, heads, dim), dtype=torch.float32)

    for t, (segs, own_len) in enumerate(zip(row_segments, own_lengths)):
        own_k = torch.randn(own_len, heads, dim, dtype=torch.bfloat16) * 2.5
        own_v = torch.randn(own_len, heads, dim, dtype=torch.bfloat16)
        oa, la = sdpa_with_lse(q[t], own_k, own_v)
        out_a[t] = oa
        lse_a[t] = la
        all_k, all_v = [], []
        for seg in segs:
            sk, sv = segment_kv[seg]
            ob, lb = sdpa_with_lse(q[t], sk, sv)
            src_indices.append(len(out_b_list))
            out_b_list.append(ob)
            lse_b_list.append(lb)
            all_k.append(sk)
            all_v.append(sv)
        src_offsets.append(len(src_indices))
        all_k.append(own_k)
        all_v.append(own_v)
        full_out, _ = sdpa_with_lse(q[t], torch.cat(all_k, dim=0),
                                    torch.cat(all_v, dim=0))
        direct_ref[t] = full_out

    out_b = torch.stack(out_b_list, dim=0)
    lse_b = torch.stack(lse_b_list, dim=0)
    offsets_t = torch.tensor(src_offsets, dtype=torch.int32)
    indices_t = torch.tensor(src_indices, dtype=torch.int32)

    # Exact FP32 parity before BF16 cast
    for t in range(num_rows):
        acc = out_a[t].clone()
        start, end = int(offsets_t[t]), int(offsets_t[t + 1])
        if start < end:
            lse = lse_a[t].clone()
            for entry in range(start, end):
                source = int(indices_t[entry])
                b2 = out_b[source]
                lb = lse_b[source]
                top = torch.maximum(lse, lb)
                w_a = torch.exp(lse - top)
                w_b = torch.exp(lb - top)
                denom = w_a + w_b
                acc = (acc * w_a[:, None] + b2 * w_b[:, None]) / denom[:, None]
                lse = top + torch.log(denom)
        torch.testing.assert_close(acc, direct_ref[t], rtol=1e-5, atol=1e-5)

    # Exact FP32 merge -> BF16 output
    bf16_out, scales = merge_multi_reference(
        out_a, lse_a, out_b, lse_b, offsets_t, indices_t, quant=False)
    assert scales is None
    torch.testing.assert_close(bf16_out.float(), direct_ref, rtol=1e-2, atol=1e-2)

    # BF16 partial outputs (as FlashAttention returns) stay tightly aligned
    bf16_from_bf16, _ = merge_multi_reference(
        out_a.to(torch.bfloat16), lse_a, out_b.to(torch.bfloat16), lse_b,
        offsets_t, indices_t, quant=False)
    torch.testing.assert_close(
        bf16_from_bf16.float(), direct_ref, rtol=2e-2, atol=2e-2)

    # FP8 E4M3 quantization parity with both standard and UE8M0 scales
    for ue8m0 in (False, True):
        q_fp8, q_scale = merge_multi_reference(
            out_a.to(torch.bfloat16), lse_a, out_b.to(torch.bfloat16), lse_b,
            offsets_t, indices_t, quant=True, ue8m0=ue8m0)
        dequant = q_fp8.float() * q_scale[:, :, None]
        torch.testing.assert_close(dequant, direct_ref, rtol=1.5e-1, atol=8e-2)

    # Verify Engine.attention_shared dispatches 1-level vs multi-level cleanly
    from quail.backends.quail.executor.attention import Engine

    dispatched = []

    def fake_fa(q_in, kp, vp, cu_q, cu_k, max_q, max_k, *, causal,
                block_table, seqused_k):
        return (torch.zeros_like(q_in),
                torch.zeros(q_in.shape[1], q_in.shape[0], dtype=torch.float32))

    fake_engine = SimpleNamespace(
        write_kv=lambda k3, v3, meta: None,
        arena=SimpleNamespace(paged_kv=lambda layer: (None, None)),
        _fa=fake_fa,
        merge_attn_quant=lambda *args, **kw: (
            dispatched.append("single") or (args[0], None)),
        merge_attn_multi_quant=lambda *args, **kw: (
            dispatched.append("multi") or (args[0], None)),
    )
    unified_meta = dict(
        cu_q=torch.tensor([0, 1, 2], dtype=torch.int32), max_q=1, max_used=4,
        table=torch.zeros((2, 1), dtype=torch.int32),
        used=torch.tensor([4, 4], dtype=torch.int32))
    shared_base = dict(
        rows=torch.tensor([0, 1], dtype=torch.int64),
        cu_q=torch.tensor([0, 2], dtype=torch.int32),
        max_q=2, table=torch.zeros((1, 1), dtype=torch.int32),
        used=torch.tensor([4], dtype=torch.int32), max_used=4)
    q_dummy = torch.zeros((2, heads, dim), dtype=torch.bfloat16)
    Engine.attention_shared(
        fake_engine, q_dummy, None, None,
        dict(layer=0, unified=unified_meta,
             shared=dict(shared_base, source=torch.tensor([0, 1]),
                         src_offsets=None)))
    Engine.attention_shared(
        fake_engine, q_dummy, None, None,
        dict(layer=0, unified=unified_meta,
             shared=dict(shared_base, source=None,
                         src_offsets=torch.tensor([0, 1, 2]),
                         src_indices=torch.tensor([0, 1]))))
    assert dispatched == ["single", "multi"]

