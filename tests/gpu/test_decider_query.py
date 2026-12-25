"""Exercise both Decider heads in one Quail session."""

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

QUESTION = "Was the package delivered? {0}"


@pytest.mark.parametrize("mode", ["native", "two_block"])
def test_decider_filters_then_classifies_and_scores_with_the_same_weights(mode):
    import quail

    device = "b200" if torch.cuda.get_device_capability()[0] == 10 else "h100-sxm"
    config = quail.EngineConfig(model="pplx-decider-flash-v1.3-bf16",
                                device=device, decider_attention=mode)
    bodies = ["The package was delivered to Alex on Friday.",
              "The package has not shipped yet. No delivery has been made."]
    sql = f"""
        SELECT t.id, AI.CLASSIFY(PROMPT('Who received the package? {{0}}', t.body),
                                 ['Alex', 'Kim']) AS recipient,
               AI.SCORE(PROMPT('{QUESTION}', t.body)) AS delivered
        FROM traces t WHERE AI.IF(PROMPT('{QUESTION}', t.body))
    """
    with quail.Session(config) as session:
        session.register("traces", pa.table({"id": [0, 1], "body": bodies}),
                         id_col="id")
        first = session.sql(sql).run()
        rows = first.collect()
        assert rows.column(0).to_pylist() == [0]
        assert rows.column(1).to_pylist() == ["Alex"]
        assert rows.column(2)[0].as_py() > 0.5
        assert (first.report["cached_tokens"] > 0) == (mode == "two_block")
        quotes = session.sql(f"""
            SELECT t.id, AI.EXTRACT(t.body, {{'name': 'Who received the package?'}})
            AS evidence FROM traces t WHERE AI.IF(PROMPT('{QUESTION}', t.body))
        """).collect()
        assert quotes.column(0).to_pylist() == [0]
        assert quotes.column(1)[0].as_py()["name"] == "Alex"
        assert session.sql(sql).collect().equals(rows)

        combined_sql = f"""
            SELECT t.id,
                   AI.CLASSIFY(PROMPT('Who received the package? {{0}}', t.body),
                               ['Alex', 'Kim']) AS recipient,
                   AI.SCORE(PROMPT('{QUESTION}', t.body)) AS delivered,
                   AI.EXTRACT(t.body, {{'name': 'Who received the package?',
                                       'day': 'On which day was it delivered?'}})
                       AS evidence
            FROM traces t WHERE AI.IF(PROMPT('{QUESTION}', t.body))
                     AND AI.IF(PROMPT('Was it delivered to Alex? {{0}}', t.body))
        """
        combined = session.sql(combined_sql).collect()
        assert combined.column(0).to_pylist() == [0]
        assert combined.column(1).to_pylist() == ["Alex"]
        assert combined.column(2)[0].as_py() > 0.5
        assert set(combined.column(3)[0].as_py()) == {"name", "day"}
