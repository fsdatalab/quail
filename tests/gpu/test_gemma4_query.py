"""One query with a filter, a classification, and a map on Gemma 4 31B.

The filter keeps the reviews that praise the acting, the
classification labels each kept review's sentiment, and the map names
what the review praises. The test checks the rows a reader would
expect from the reviews' text.

Run on Modal with ``experiments/run_gpu_tests.py --keyword gemma4_query``.
"""

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

REVIEWS = [
    "The acting was superb, every scene carried by the lead's quiet "
    "intensity. The script drags in the middle but the final act "
    "lands with real weight.",
    "Two hours I will never get back. Wooden performances, a plot "
    "that makes no sense, and a soundtrack that never stops.",
    "A charming little film. The cast has chemistry, the jokes are "
    "gentle, and the ending is earned. Nothing more, nothing less.",
    "Visually stunning but hollow. The leads recite their lines as if "
    "reading a manual; only the cinematography deserves praise.",
    "I laughed, I cried, and I bought the ticket twice. The ensemble "
    "cast is the best I have seen this year, especially the villain.",
    "The director clearly loves the genre, but the film never finds "
    "its footing. Uneven acting and a rushed third act sink it.",
    "Not the masterpiece critics claim. Competent performances, a "
    "serviceable story, and a runtime that outstays its welcome.",
    "The child actor steals the show. Against seasoned veterans she "
    "holds the screen with ease, and the film knows it.",
    "Loud, long, and lifeless. The stunts are impressive; the "
    "performances are not. Skip it unless explosions are enough.",
    "A slow burn that rewards patience. The lead gives a career-best "
    "turn, all restraint and small gestures, and the score is lovely.",
    "Bad. Just bad. The dialogue is embarrassing and the actors seem "
    "to know it, sleepwalking through every scene.",
    "An honest, small-scale drama with two terrific central "
    "performances and a script that trusts its audience.",
]
# the reviews whose TRUE logit leads in test_gemma4_forward.py
PRAISED = [0, 2, 4, 6, 7, 9, 11]
SQL = """
    SELECT r.id,
           AI.CLASSIFY(PROMPT('What is the sentiment of the review? {0}', r.body),
                       ARRAY['positive', 'negative']) AS sentiment,
           AI.MAP(r.body, 'Name in a few words what the review praises.', 24)
               AS praised
    FROM reviews r
    WHERE AI_FILTER(PROMPT('Does the review in {0} praise the acting?', r.body))
    ORDER BY r.id
"""


def test_a_filter_a_classification_and_a_map_run_on_gemma4():
    import quail

    device = "b200" if torch.cuda.get_device_capability()[0] == 10 else "h100-sxm"
    config = quail.EngineConfig(model="gemma-4-31b-fp8", device=device)
    reviews = pa.table({"id": list(range(len(REVIEWS))), "body": REVIEWS})
    with quail.Session(config) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            reviews, id_col="id"))
        result = session.sql(SQL).run()
        rows = result.collect().to_pylist()
    for row in rows:
        print(row)
    print(f"query time {result.report['wall_s']:.3f} s")
    assert [row["r.id"] for row in rows] == PRAISED
    sentiment = {row["r.id"]: row["sentiment"] for row in rows}
    assert sentiment[4] == "positive" and sentiment[11] == "positive"
    assert all(row["praised"].strip() for row in rows)
