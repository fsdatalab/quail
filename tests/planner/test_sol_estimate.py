"""CPU checks for the public speed of light estimate."""

import json
from dataclasses import replace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from helpers.sessions import TOKENIZER, encoder

import quail
from quail.api.config import EngineConfig
from quail.catalog import DocumentProvider
from quail.physical import decode_plan_value
from quail.specs import DIFFUSION_GEMMA_26B_FP8, H100_USD_PER_HOUR, MODELS

FILTER = "Judge the review.\n\n{0}\nAnswer TRUE or FALSE."
JOIN = "Judge the pair.\n\n{0}\nAspect: {1}\nAnswer TRUE or FALSE."


REVIEWS = ["good film", "bad film", "good acting"]


def _lengths(texts) -> list[int]:
    return [len(encoder()(text)) for text in texts]


def _common_prefix(left: str, right: str) -> int:
    """The tokens two texts share at their start, short of the last token."""
    a, b = encoder()(left), encoder()(right)
    shared = next((index for index, (x, y) in enumerate(zip(a, b)) if x != y),
                  min(len(a), len(b)))
    return min(shared, len(b) - 1)


def _session(tmp_path):
    pq.write_table(pa.table({
        "id": ["r0", "r1", "r2"],
        "body": REVIEWS,
    }), tmp_path / "reviews.parquet")
    pq.write_table(pa.table({
        "id": ["a0", "a1"],
        "aspect": ["acting", "ending"],
    }), tmp_path / "aspects.parquet")
    sess = quail.Session(
        EngineConfig(gpus=1, model="qwen3-4b-fp8", device="h100-sxm"),
        tokenizer=TOKENIZER,
    )
    sess.register("reviews", DocumentProvider.from_parquet(
        str(tmp_path / "reviews.parquet"), id_col="id"))
    sess.register("aspects", DocumentProvider.from_parquet(
        str(tmp_path / "aspects.parquet"), id_col="id"))
    return sess


def _quoted(text):
    return "'" + text.replace("'", "''") + "'"


def _answer(prompt, assignment):
    if len(prompt.args) == 1:
        return assignment["r"] != 1
    return (assignment["r"], assignment["a"]) == (0, 0)


def test_a_bidirectional_model_reads_each_document_block_whole(tmp_path):
    causal = MODELS["qwen3.5-4b-bf16"]
    bidirectional = replace(causal, attention_mask="document_isolated")
    with _session(tmp_path) as sess:
        query = sess.sql(
            f"SELECT r.id FROM reviews r "
            f"WHERE AI_FILTER(PROMPT({_quoted(FILTER)}, r.body))")
        lowered = quail.lower_prompt(_filter_prompt(query, "r"), sess.tokenizer)
        unshared = quail.speed_of_light_estimate(
            query, _answer, model=causal, credit_shared_prefixes=False)
        block = quail.speed_of_light_estimate(query, _answer,
                                              model=bidirectional)
        with pytest.raises(ValueError, match="no prefix is shared"):
            quail.speed_of_light_estimate(query, _answer, model=bidirectional,
                                          credit_shared_prefixes=True)

    # no sharing across documents; each document block and each question
    # block reads all of its keys, not the causal half
    def extra(tokens):
        return tokens * (tokens - 1) / 2

    question = lowered.tail_tokens
    blocks = sum(extra(lowered.preamble_tokens + length) + extra(question)
                 for length in _lengths(REVIEWS))
    assert not block.credit_shared_prefixes
    assert block.fresh_tokens == unshared.fresh_tokens
    assert block.work.pairs == unshared.work.pairs + blocks
    assert block.seconds >= unshared.seconds


def test_distinct_prefix_estimates_for_filters_and_joins(tmp_path):
    with _session(tmp_path) as sess:
        query = sess.sql(
            f"SELECT r.id FROM reviews r "
            f"WHERE AI_FILTER(PROMPT({_quoted(FILTER)}, r.body))")
        lowered = quail.lower_prompt(_filter_prompt(query, "r"), sess.tokenizer)
        question, preamble = lowered.tail_tokens, lowered.preamble_tokens
        distinct = quail.speed_of_light_estimate(query, _answer)
        per_document = quail.speed_of_light_estimate(
            query, _answer, credit_shared_prefixes=False)
        query = sess.sql(
            f"SELECT r.id, a.id FROM reviews r JOIN aspects a "
            f"ON AI_FILTER(PROMPT({_quoted(JOIN)}, r.body, a.aspect)) "
            f"WHERE AI_FILTER(PROMPT({_quoted(FILTER)}, r.body))")
        estimate = quail.speed_of_light_estimate(query, _answer)
        canvas, one_row = (quail.speed_of_light_estimate(
            query, _answer,
            model=replace(DIFFUSION_GEMMA_26B_FP8, canvas_tokens=rows))
            for rows in (8, 1))

    # "good film" and "good acting" share the preamble and the tokens of "good"
    assert per_document.fresh_tokens == (3 * (preamble + question)
                                         + sum(_lengths(REVIEWS)))
    assert distinct.fresh_tokens == (per_document.fresh_tokens - preamble
                                     - _common_prefix("good acting", "good film"))
    assert distinct.filter_stages[0]["evaluated"] == 3
    assert distinct.filter_stages[0]["passed"] == 2
    assert distinct.post_filter_counts == {"r": 2}
    assert distinct.join_stages == ()
    assert distinct.seconds > 0
    assert distinct.usd_per_query == (
        distinct.seconds * H100_USD_PER_HOUR / 3600)
    assert distinct.model == "qwen3-4b-fp8"
    assert distinct.device == "h100-sxm"

    assert len(estimate.join_stages) == 1
    stage = estimate.join_stages[0]
    assert stage["evaluated_pairs"] == 2 * 2
    assert stage["passing_pairs"] == 1
    assert stage["anchor"] in {"r", "a"}
    assert set(estimate.relation_order) == {"r", "a"}
    assert estimate.join_pair_evaluations == 4
    assert estimate.input_document_rows == 5
    assert estimate.search["dp_final_records"] >= 1
    assert estimate.assumptions()["persistent_kv_capacity"] == "unlimited"
    record = json.loads(json.dumps(estimate.as_dict()))
    assert record["sol_s"] == estimate.seconds
    assert record["join_stages"][0]["template"] == stage["template"]
    # three filter evaluations and four join pairs each carry the
    # canvas rows; the anchor frames carry none
    assert canvas.fresh_tokens == one_row.fresh_tokens + (8 - 1) * (3 + 4)


def test_planner_and_estimate_price_hybrid_queries_and_prefix_reuse(tmp_path):
    pq.write_table(pa.table({
        "id": ["r0", "r1"], "body": ["shared " * 1030 + s for s in ("a", "b")],
    }), tmp_path / "reviews.parquet")
    pq.write_table(pa.table({
        "id": ["q0", "q1"], "body": ["one two", "three four"],
    }), tmp_path / "questions.parquet")
    with quail.Session(config=quail.EngineConfig(
            model="diffusion-gemma-26b-a4b-fp8", device="h100-sxm"),
            tokenizer=TOKENIZER) as session:
        for name in ("reviews", "questions"):
            session.register(name, quail.DocumentProvider.from_parquet(
                str(tmp_path / f"{name}.parquet"), id_col="id"))
        query = session.sql("""
            SELECT r.id, q.id FROM reviews r
            JOIN questions q
              ON AI_FILTER(PROMPT('Compare {0} and {1}', r.body, q.body),
                           {'selectivity': 1.0})
            WHERE AI_FILTER(PROMPT('First: {0}', r.body), {'selectivity': 1.0})
              AND AI_FILTER(PROMPT('Second: {0}', r.body), {'selectivity': 1.0})
        """)
        exact = quail.speed_of_light_estimate(
            query, lambda *_: True, credit_shared_prefixes=False)
        shared = quail.speed_of_light_estimate(query, lambda *_: True)
        planned = query.plan()
        pre = quail.lower_prompt(_filter_prompt(query, "r"),
                                 session.tokenizer).preamble_tokens
    assert exact.join_stages[0]["anchor"] == "r"
    # the plan credits the shared prefix as the estimate does, and prices
    # it by component as latency does; the two differ only in packing the
    # filters' and the join's passes
    assert shared.latency.seconds < exact.latency.seconds
    assert planned.estimated_seconds == pytest.approx(shared.latency.seconds,
                                                      rel=0.05)
    assert exact.work.sliding_pairs < exact.work.pairs
    assert exact.work.sliding_kv_read < exact.work.kv_read
    common = _common_prefix("shared " * 1030 + "a", "shared " * 1030 + "b")
    assert exact.work.pairs - shared.work.pairs == sum(range(1, pre + common + 1))
    assert exact.work.sliding_pairs - shared.work.sliding_pairs == sum(
        min(position, 1024) for position in range(1, pre + common + 1))
    assert shared.as_dict()["sliding_pairs"] == shared.work.sliding_pairs


CLASSIFY = "Judge the review's tone.\n\n{0}"


def _label(prompt, assignment):
    return "good" if assignment["r"] == 0 else "bad"


def _filter_prompt(query, alias):
    """Return the first AI.IF prompt on one table's documents."""
    return decode_plan_value(json.dumps(query.facts()["prompts"]["filters"][alias][0]))


def _classification_prompt(query):
    """Return the prompt of the query's one classification."""
    (classify,) = query.facts()["prompts"]["classifies"].values()
    return decode_plan_value(json.dumps(classify["prompt"]))


def test_classifications_and_label_filters_price_like_filters(tmp_path):
    with _session(tmp_path) as sess:
        tone_call = (f"AI.CLASSIFY(PROMPT({_quoted(CLASSIFY)}, r.body), "
                     "['good', 'bad'])")
        tone = f"{tone_call} AS tone"
        query = sess.sql(f"SELECT r.id, {tone} FROM reviews r")
        lowered = quail.lower_prompt(_classification_prompt(query), sess.tokenizer)
        tail, preamble = lowered.tail_tokens, lowered.preamble_tokens
        distinct = quail.speed_of_light_estimate(query, _answer, label=_label)
        per_document = quail.speed_of_light_estimate(
            query, _answer, label=_label, credit_shared_prefixes=False)
        with pytest.raises(ValueError, match="label="):
            quail.speed_of_light_estimate(query, _answer)

        # an AI.IF filter first, then the classification over its
        # survivors, then the label filter, then the join over the
        # label's survivors
        query = sess.sql(
            f"SELECT r.id, a.id, {tone} FROM reviews r JOIN aspects a "
            f"ON AI_FILTER(PROMPT({_quoted(JOIN)}, r.body, a.aspect)) "
            f"WHERE AI_FILTER(PROMPT({_quoted(FILTER)}, r.body)) "
            f"AND {tone_call} IN ('good')")
        question = quail.lower_prompt(_filter_prompt(query, "r"),
                                      sess.tokenizer).tail_tokens
        estimate = quail.speed_of_light_estimate(
            query, _answer, label=_label, credit_shared_prefixes=False)

    # one question per document: the reference tail over each document
    assert per_document.fresh_tokens == (3 * (preamble + tail)
                                         + sum(_lengths(REVIEWS)))
    assert distinct.fresh_tokens == (per_document.fresh_tokens - preamble
                                     - _common_prefix("good acting", "good film"))
    assert [stage["operator"] for stage in distinct.filter_stages] == [
        "AI.CLASSIFY"]
    assert distinct.filter_stages[0]["name"] == "tone"
    assert distinct.filter_stages[0]["evaluated"] == 3
    assert distinct.classification_evaluations == 3
    assert distinct.filter_evaluations == 0
    assert distinct.post_filter_counts == {"r": 3}
    assert distinct.as_dict()["classification_evaluations"] == 3

    # one readout row per classified document
    assert distinct.filter_stages[0]["answer_rows"] == 3
    assert distinct.latency.component("readout").seconds > 0

    stages = estimate.filter_stages
    assert [stage["operator"] for stage in stages] == [
        "AI.IF", "AI.CLASSIFY", "IN"]
    assert [(stage["evaluated"], stage["passed"]) for stage in stages] == [
        (3, 2), (2, 2), (2, 1)]
    assert stages[2]["accepted"] == ["good"]
    assert stages[2]["fresh_tokens"] == 0
    # the filter scans every document; the classification asks its tail
    # of the two survivors over their resident prefixes
    assert stages[0]["fresh_tokens"] == (3 * (preamble + question)
                                         + sum(_lengths(REVIEWS)))
    assert stages[1]["fresh_tokens"] == 2 * tail
    assert estimate.post_filter_counts == {"r": 1, "a": 2}
    # the join pairs only the label's survivor with every aspect
    assert estimate.join_pair_evaluations == 1 * 2
    assert estimate.join_stages[0]["classifications"] == []
    assert estimate.fresh_tokens == (
        stages[0]["fresh_tokens"] + stages[1]["fresh_tokens"]
        + estimate.join_stages[0]["fresh_tokens"])



def test_map_answers_decode_one_pass_per_token_and_share_their_document(tmp_path):
    # tokens each answer writes, by map and row
    written = {"plot": {0: 5, 1: 2, 2: 1}, "names": {0: 3, 1: 4, 2: 1}}
    with _session(tmp_path) as sess:
        query = sess.sql(
            "SELECT r.id, AI.MAP(r.body, 'Retell the plot.') AS plot, "
            "AI.MAP(r.body, 'List the names.') AS names FROM reviews r")
        maps = {decode_plan_value(json.dumps(column["call"]["prompt"])): column["name"]
                for column in json.loads(query.operators)["maps"]}
        lowered = {name: quail.lower_prompt(prompt, sess.tokenizer)
                   for prompt, name in maps.items()}

        def estimate(lengths, shared):
            def answer(prompt, assignment):
                # "yes" and " yes" are one token each
                return " ".join(["yes"] * lengths[maps[prompt]][assignment["r"]])
            return quail.speed_of_light_estimate(
                query, answer, credit_shared_prefixes=shared)

        one_token = {name: {row: 1 for row in range(3)} for name in written}
        estimates = {shared: (estimate(written, shared), estimate(one_token, shared))
                     for shared in (True, False)}
    # the longest answer writes 5 tokens: its first from the prompt, then
    # 4 fed back, one pass each
    assert estimates[True][0].latency.passes == 4
    assert sum(stage["answer_rows"]
               for stage in estimates[True][0].filter_stages) == 16
    # each fed token reads its document, its map's tail, and the answer
    # before it; the maps of one review read the review once per pass
    # with the shared prefix credit, once per answer without it
    head = lowered["plot"].preamble_tokens
    expected = {True: 0.0, False: 0.0}
    for row in range(3):
        document = head + _lengths(REVIEWS)[row]
        fed = {name: written[name][row] - 1 for name in written}
        answer_reads = sum(count * lowered[name].tail_tokens + count * (count - 1) / 2
                  for name, count in fed.items())
        expected[True] += document * max(fed.values()) + answer_reads
        expected[False] += document * sum(fed.values()) + answer_reads
    for shared, (full, base) in estimates.items():
        assert full.work.kv_read - base.work.kv_read == expected[shared]




def _stand_in_answer(prompt, assignment):
    """A fixed answer per prompt and rows: a bool, a label, or a span of text."""
    import zlib

    seed = zlib.crc32(f"{prompt.template}|{sorted(assignment.items())}".encode())
    if prompt.kind == "label":
        return prompt.categories[seed % len(prompt.categories)]
    if prompt.kind in ("extract", "map"):
        missing = prompt.kind == "extract" and seed % 4 == 0
        return None if missing else f"span {seed % 7}"
    return seed % 3 != 0


def test_every_quail_b_query_gets_an_estimate_or_names_what_it_cannot_price():
    from helpers.check_queries import check_query_entries
    from helpers.sessions import check_table

    from quail_b.queries import queries

    config = EngineConfig(model="qwen3-4b-fp8", device="h100-sxm")
    estimated, refused = 0, set()
    for entry in check_query_entries(list(queries(include_draft=True))):
        with quail.Session(config, tokenizer=TOKENIZER) as session:
            for name, columns in entry["tables"].items():
                session.register(name, DocumentProvider.from_table(
                    check_table(columns), id_col="id"))
            query = session.sql(entry["sql"])
            try:
                estimate = quail.speed_of_light_estimate(
                    query, _stand_in_answer, label=_stand_in_answer)
            except NotImplementedError as error:
                refused.add(str(error).split(";")[0])
                continue
            # a table whose plain filters keep none of the stand-in rows
            # leaves the model nothing to read
            empty = any(
                count == 0
                for region in (estimate.regions or (estimate,))
                for count in region.documents_by_alias.values()
            )
            assert estimate.seconds > 0 or empty
            estimated += 1
    assert estimated >= 40, (estimated, sorted(refused))


def test_independent_model_regions_sum_to_their_separate_estimates(tmp_path):
    with _session(tmp_path) as sess:
        first_sql = (
            f"SELECT r.id FROM reviews r "
            f"WHERE AI.IF(PROMPT({_quoted(FILTER)}, r.body))")
        second_sql = (
            "SELECT a.id FROM aspects a "
            "WHERE AI.IF(PROMPT('Important aspect? {0}', a.aspect))")
        first_query = sess.sql(first_sql)
        second_query = sess.sql(second_sql)
        both_query = sess.sql(f"{first_sql} UNION ALL {second_sql}")

        def answer(prompt, assignment):
            if "r" in assignment:
                return assignment["r"] != 1
            return assignment["a"] == 0

        first = quail.speed_of_light_estimate(first_query, answer)
        second = quail.speed_of_light_estimate(second_query, answer)
        both = quail.speed_of_light_estimate(both_query, answer)

    assert both_query.num_regions == 2
    assert first.regions == ()
    assert "regions" not in first.as_dict()
    assert len(both.regions) == 2
    assert both.work == first.work + second.work
    assert both.seconds == first.seconds + second.seconds
    assert both.latency.passes == first.latency.passes + second.latency.passes
    assert both.latency.seconds == first.latency.seconds + second.latency.seconds
    assert both.usd_per_query == pytest.approx(
        first.usd_per_query + second.usd_per_query)
    assert both.filter_evaluations == (
        first.filter_evaluations + second.filter_evaluations)
    assert both.input_document_rows == (
        first.input_document_rows + second.input_document_rows)
    record = json.loads(json.dumps(both.as_dict()))
    assert len(record["regions"]) == 2
    assert record["sol_s"] == both.seconds


def test_chained_model_regions_price_later_regions_over_earlier_survivors(tmp_path):
    titles = ["drama review", "short note", "acting review"]
    reviews = pa.table({
        "id": ["r0", "r1", "r2"],
        "title": titles,
        "body": REVIEWS,
    })
    kept_reviews = pa.table({
        "id": ["r0", "r2"],
        "body": [REVIEWS[0], REVIEWS[2]],
    })
    products = pa.table({
        "id": ["p0", "p1", "p2", "p3"],
        "body": ["shoe", "shirt", "bag", "watch"],
        "price": [None, 600, 500, 501],
    })
    with quail.Session(
        EngineConfig(gpus=1, model="qwen3-4b-fp8", device="h100-sxm"),
        tokenizer=TOKENIZER,
    ) as sess:
        sess.register("reviews", DocumentProvider.from_table(reviews, id_col="id"))
        sess.register("kept", DocumentProvider.from_table(kept_reviews, id_col="id"))
        sess.register("products", DocumentProvider.from_table(products, id_col="id"))

        chained_query = sess.sql(
            "SELECT r.id FROM reviews r "
            "WHERE AI.IF(PROMPT('Title: {0}', r.title)) "
            "AND AI.IF(PROMPT('Body: {0}', r.body))")
        title_only = sess.sql(
            "SELECT r.id FROM reviews r "
            "WHERE AI.IF(PROMPT('Title: {0}', r.title))")
        body_on_survivors = sess.sql(
            "SELECT r.id FROM kept r "
            "WHERE AI.IF(PROMPT('Body: {0}', r.body))")

        asked = []

        def chain_answer(prompt, assignment):
            asked.append((prompt.template, dict(assignment)))
            if "Title:" in prompt.template:
                return assignment["r"] != 1
            return assignment["r"] == 2

        chained = quail.speed_of_light_estimate(chained_query, chain_answer)
        first = quail.speed_of_light_estimate(
            title_only, lambda _p, assignment: assignment["r"] != 1)
        second = quail.speed_of_light_estimate(
            body_on_survivors, lambda _p, assignment: assignment["r"] == 1)

        self_join_query = sess.sql(
            "WITH items AS (SELECT * FROM products) "
            "SELECT a.id, b.id, c.id FROM items a, items b, items c "
            "WHERE c.price <= 500 "
            "AND AI.IF(PROMPT('shoe: {0}', a.body)) "
            "AND AI.IF(PROMPT('shirt: {0}', b.body)) "
            "AND AI.IF(PROMPT('accessory: {0}', c.body)) "
            "AND AI.IF(PROMPT('match: {0} {1}', a.body, b.body)) "
            "AND AI.IF(PROMPT('match: {0} {1}', b.body, c.body))")
        join_asked = []

        def self_join_answer(prompt, assignment):
            if len(assignment) == 2:
                join_asked.append(dict(assignment))
                return True
            row = next(iter(assignment.values()))
            accepted = {"shoe": {0}, "shirt": {1}, "accessory": {2, 3}}
            for key, rows in accepted.items():
                if f"{key}:" in prompt.template:
                    return row in rows
            raise AssertionError(prompt.template)

        self_join = quail.speed_of_light_estimate(self_join_query, self_join_answer)

    assert chained_query.num_regions == 2
    assert [assignment for template, assignment in asked if "Body:" in template] == [
        {"r": 0}, {"r": 2}]
    assert chained.filter_evaluations == 3 + 2
    assert chained.work == first.work + second.work
    assert chained.seconds == first.seconds + second.seconds
    assert chained.latency.passes == first.latency.passes + second.latency.passes

    assert self_join_query.num_regions == 2
    assert len(self_join.regions) == 2
    assert self_join.join_pair_evaluations == 2
    assert join_asked == [{"a": 0, "b": 1}, {"b": 1, "c": 2}]


def test_multi_region_estimate_checks_unpriced_operators_and_zero_regions(tmp_path):
    with _session(tmp_path) as sess:
        plain = sess.sql("SELECT r.id FROM reviews r")
        zero = quail.speed_of_light_estimate(plain, lambda *_: True)

        with_score = sess.sql(
            "WITH kept AS (SELECT r.id, r.body FROM reviews r "
            "WHERE AI.IF(PROMPT('keep: {0}', r.body))) "
            "SELECT k.id, AI.SCORE(PROMPT('score: {0}', k.body)) AS sc FROM kept k")
        with pytest.raises(NotImplementedError, match="score column"):
            quail.speed_of_light_estimate(with_score, lambda *_: True)

        with_classify = sess.sql(
            "WITH kept AS (SELECT r.id, r.body FROM reviews r "
            "WHERE AI.IF(PROMPT('keep: {0}', r.body))) "
            "SELECT k.id, AI.CLASSIFY(PROMPT('tone: {0}', k.body), ['a', 'b']) AS c "
            "FROM kept k")
        with pytest.raises(ValueError, match="label="):
            quail.speed_of_light_estimate(with_classify, lambda *_: True)

    assert zero.seconds == 0.0
    assert zero.fresh_tokens == 0.0
    assert zero.latency.passes == 0
    assert zero.regions == ()
