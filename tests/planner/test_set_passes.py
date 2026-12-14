"""PackSetPasses: the pass groups a set-attention plan prices and explains."""

from helpers.oracle import question_text
from helpers.sessions import TOKENIZER, encoder


def test_two_ai_filters_on_d1_2b_share_one_pass(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import quail
    from quail.api.config import EngineConfig
    from quail.catalog import DocumentProvider
    from quail.physical import AiFilter

    # documents much longer than a question, so one pass costs less
    body = " ".join(["word"] * 300)
    pq.write_table(pa.table({"id": [1, 2, 3], "body": [body] * 3}),
                   tmp_path / "reviews.parquet")
    session = quail.Session(EngineConfig(model="d1-2b-bf16", device="h100-sxm"),
                            tokenizer=TOKENIZER)
    session.register("reviews", DocumentProvider.from_parquet(
        str(tmp_path / "reviews.parquet"), id_col="id"))

    plan = session.sql(
        "SELECT r.id FROM reviews r WHERE AI_FILTER(r.body, 'Is it kind?') "
        "AND AI_FILTER(r.body, 'Is it short?')").plan()

    filters = [node for node in plan.nodes if isinstance(node, AiFilter)]
    assert [node.pass_group for node in filters] == [0, 0]
    assert all(question_text(node.question_header_token_ids) == "QUESTION:\n"
               for node in filters)
    # the filters of one pass read the same state tail after the document
    assert len({node.state_tail_tokens for node in filters}) == 1
    assert filters[0].state_tail_tokens >= len(filters[0].question_header_token_ids)
    session.close()


def _forty_reviews_session(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import quail
    from quail.api.config import EngineConfig
    from quail.catalog import DocumentProvider

    body = " ".join(["word"] * 300)
    pq.write_table(pa.table({"id": list(range(40)), "body": [body] * 40}),
                   tmp_path / "reviews.parquet")
    session = quail.Session(EngineConfig(model="d1-2b-bf16", device="h100-sxm"),
                            tokenizer=TOKENIZER)
    session.register("reviews", DocumentProvider.from_parquet(
        str(tmp_path / "reviews.parquet"), id_col="id"))
    return session


def test_two_d1_classifications_share_a_pass_the_plan_prices_and_explains(tmp_path):
    from quail.physical import AiClassify

    session = _forty_reviews_session(tmp_path)
    query = session.sql(
        "SELECT r.id, AI.CLASSIFY(r.body, ARRAY['happy', 'sad'], {'task_description': "
        "'Which mood?'}) AS mood, AI.CLASSIFY(r.body, ARRAY['short', 'long'], "
        "{'task_description': 'Which size?'}) AS size FROM reviews r")

    plan = query.plan()
    first, second = [node.node_id for node in plan.nodes
                     if isinstance(node, AiClassify)]
    text = query.explain()

    assert plan.estimates[first]["pass_members"] == (first, second)
    assert plan.estimates[first]["seconds"] > 0
    assert "seconds" not in plan.estimates[second]
    assert f"Passes on r: [{first}, {second}]" in text
    assert "paged KV" not in text and "admission budget" not in text

    plan = session.sql(
        "SELECT r.id, AI.CLASSIFY(r.body, ARRAY['short', 'long'], "
        "{'task_description': 'Which size?'}) AS size FROM reviews r WHERE "
        "AI.CLASSIFY(r.body, ARRAY['happy', 'sad'], {'task_description': 'Which "
        "mood?'}) = 'happy'").plan()

    labels = [node for node in plan.nodes if isinstance(node, AiClassify)]
    groups = {node.pass_group for node in labels}
    # the condition asks the model nothing, so both labels share a pass;
    # the executor applies the condition after it, and the second label
    # keeps only the rows the condition accepts
    assert len(labels) == 2 and len(groups) == 1 and -1 not in groups
    assert plan.estimates[labels[0].node_id]["pass_members"] == tuple(
        node.node_id for node in labels)
    session.close()


def test_a_d1_classification_shares_a_pass_with_a_filter_or_score_of_its_table(
        tmp_path):
    from quail.physical import AiClassify, AiFilter, AiScore

    session = _forty_reviews_session(tmp_path)
    query = session.sql(
        "SELECT r.id, AI.CLASSIFY(r.body, ARRAY['happy', 'sad'], {'task_description': "
        "'Which mood?'}) AS mood FROM reviews r "
        "WHERE AI_FILTER(r.body, 'Is it kind?')")

    plan = query.plan()
    (kind,) = [node for node in plan.nodes if isinstance(node, AiFilter)]
    (label,) = [node for node in plan.nodes if isinstance(node, AiClassify)]

    # the filter keeps 20% of the 300-token reviews; asking the 4-token
    # mood question of every review costs less than reading the kept
    # reviews again
    assert kind.pass_group == label.pass_group >= 0
    assert plan.estimates[kind.node_id]["pass_members"] == (kind.node_id,
                                                           label.node_id)
    assert f"Passes on r: [{kind.node_id}, {label.node_id}]" in query.explain()

    query = session.sql(
        "SELECT r.id, AI.SCORE(r.body, 'Is it funny?') AS fun, "
        "AI.CLASSIFY(r.body, ARRAY['happy', 'sad'], {'task_description': 'Which "
        "mood?'}) "
        "AS mood FROM reviews r ORDER BY fun DESC LIMIT 5")

    plan = query.plan()
    (score,) = [node for node in plan.nodes if isinstance(node, AiScore)]
    (label,) = [node for node in plan.nodes if isinstance(node, AiClassify)]
    members = plan.estimates[score.node_id].get("pass_members") or \
        plan.estimates[label.node_id]["pass_members"]

    assert score.spec.state_tail_tokens == label.spec.state_tail_tokens > 0
    assert score.pass_group == label.pass_group >= 0
    assert sorted(members) == sorted((score.node_id, label.node_id))
    session.close()


def test_a_d1_filter_ends_each_document_joined_with_its_question(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    import quail
    from quail.api.config import EngineConfig
    from quail.catalog import DocumentProvider
    from quail.physical import AiFilter

    pq.write_table(pa.table({"id": [1, 2], "body": ["a kind note", "a short one"]}),
                   tmp_path / "reviews.parquet")
    session = quail.Session(EngineConfig(model="d1-2b-bf16", device="h100-sxm"),
                            tokenizer=TOKENIZER)
    session.register("reviews", DocumentProvider.from_parquet(
        str(tmp_path / "reviews.parquet"), id_col="id"))

    query = session.sql(
        "SELECT r.id FROM reviews r WHERE AI_FILTER(r.body, 'Is it kind?')")
    # the first plan estimates lengths; the plan over exact tokens ends documents
    query.plan()
    plan = query.plan()

    (node,) = [node for node in plan.nodes if isinstance(node, AiFilter)]
    ((alias, tail, joins),) = node.document_ends
    ends = dict(joins)
    assert alias == "r"
    last = {encoder()(text)[-1] for text in ("a kind note", "a short one")}
    assert last <= set(ends)
    for token in last:
        # a last token read with the tail as one text keeps its own tokens
        assert ends[token] == tuple(encoder()(question_text([token, *tail])))
    session.close()
