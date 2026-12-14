"""A pair AI.SCORE and a pair AI.CLASSIFY over a key join, on qwen3-4b-fp8.

Each query filters the topics with AI.IF. The pair call runs in the
filter's pipeline and asks each kept topic's reviews after the topic's
KV.

Run on Modal with ``experiments/run_gpu_tests.py --keyword pair_pipeline``.
"""

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

THINGS = ("acting", "plot", "music", "pacing", "dialogue", "ending", "cast",
          "camera work")
TONES = ("great", "awful", "moving", "dull", "fun", "boring", "superb", "weak")
GUIDE_TEXT = (
    " A reviewer covers the subject when the review judges it, names the"
    " people who made it, or compares it with the same part of another movie."
    " A passing mention, a list of credits, or a remark about the theater"
    " does not count.")
TOPICS = pa.table({
    "id": [f"q{index}" for index in range(len(THINGS))],
    "k": list(range(len(THINGS))),
    "body": [f"Reviews that discuss the {thing} of a movie. The editor marked the "
             f"subject {'urgent' if index % 2 else 'routine'}.{GUIDE_TEXT * 4}"
             for index, thing in enumerate(THINGS)]})
REVIEWS = pa.table({
    "id": [f"r{index}" for index in range(len(THINGS) * len(TONES))],
    "k": [index % len(THINGS) for index in range(len(THINGS) * len(TONES))],
    "body": [f"The {THINGS[(index + index // len(THINGS)) % len(THINGS)]} was "
             f"{TONES[index // len(THINGS)]}, and I would tell a friend so."
             for index in range(len(THINGS) * len(TONES))]})
URGENT = "AI.IF(q.body, 'Did the editor mark the subject urgent?')"
CALLS = {
    "score": ("AI.SCORE(q.body, r.body, "
              "'Does the review cover the subject?\n{0}\n{1}')"),
    "classify": ("AI.CLASSIFY(q.body, r.body, ['praise', 'complaint'], "
                 "{'task_description': "
                 "'How does the review judge the subject?\n{0}\n{1}'})"),
}
TOLERANCE = 0.05


def _sql(call, filtered) -> str:
    return (f"SELECT q.id AS topic, r.id AS review, {call} AS answer "
            "FROM topics q JOIN reviews r ON q.k = r.k"
            + (f" WHERE {URGENT}" if filtered else ""))


def _run(session, sql):
    """Return the answers by (topic, review), and the fresh tokens by node."""
    result = session.sql(sql).run()
    rows = {(row["topic"], row["review"]): row["answer"]
            for row in result.collect().to_pylist()}
    fresh = {node: found.get("fresh_tokens", 0)
             for node, found in result.report["node_metrics"].items()}
    return rows, fresh


@pytest.mark.parametrize("kind", list(CALLS))
def test_a_pair_call_over_a_key_join_reads_the_kv_of_the_filter_before_it(kind):
    import quail

    config = quail.EngineConfig(model="qwen3-4b-fp8", device="h100-sxm")
    node = {"score": "ai-score:0", "classify": "ai-classify:0"}[kind]
    with quail.Session(config) as session:
        for name, table in (("topics", TOPICS), ("reviews", REVIEWS)):
            session.register(name, quail.DocumentProvider.from_table(
                table, id_col="id"))
        explain = session.sql(_sql(CALLS[kind], True)).explain()
        alone, alone_fresh = _run(session, _sql(CALLS[kind], False))
        rows, fresh = _run(session, _sql(CALLS[kind], True))
    print(explain)
    print(f"alone: {len(alone)} pairs, fresh tokens {alone_fresh}")
    print(f"after the filter: {len(rows)} pairs, fresh tokens {fresh}")
    assert f"Pipeline on q: ai_filter:q -> {node}" in explain
    assert explain.count("ModelRegionExec") == 1
    assert len(alone) == len(REVIEWS)
    topics = {topic for topic, _ in rows}
    assert 0 < len(topics) < len(THINGS)
    assert set(rows) == {pair for pair in alone if pair[0] in topics}
    if kind == "score":
        worst = max(abs(rows[pair] - alone[pair]) for pair in rows)
        print(f"largest difference from the score alone {worst:.4f}")
        assert worst <= TOLERANCE
    else:
        same = sum(rows[pair] == alone[pair] for pair in rows)
        print(f"{same} of {len(rows)} labels equal the labels alone")
        assert same >= 0.95 * len(rows)
    assert fresh[node] < alone_fresh[node] * (len(topics) + 1) / len(THINGS)
