"""AI.SCORE queries on qwen3-4b-fp8.

Three scores share one pipeline. The first prefills each review and each
later score computes its question alone after the review's KV.

Run on Modal with ``experiments/run_gpu_tests.py --keyword score_pipeline``
on H100 or ``--device l40s --keyword fp8_on_ada`` on L40S.
"""

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

TONES = ("great", "awful", "moving", "dull", "fun", "boring", "superb", "weak",
         "lovely", "tedious", "brilliant", "clumsy", "charming", "bland",
         "gripping", "messy")
THINGS = ("acting", "plot", "score", "pacing", "dialogue", "ending", "cast",
          "camera work")
SETTING_TEXT = (
    " I saw it on a rainy evening in a small theater near the station, with a"
    " friend who had read the book, and we talked about it on the long walk"
    " home past the closed shops, the bakery, the old library, and the park"
    " where the lamps were already lit and the benches were wet.")
BODIES = [f"The {thing} was {tone}, said viewer {copy}.{SETTING_TEXT * 3}"
          for copy in range(4) for tone in TONES for thing in THINGS]
REVIEWS = pa.table({"id": [f"r{index}" for index in range(len(BODIES))],
                    "body": BODIES})
QUESTIONS = {
    "praise": "Does the review praise the movie?",
    "craft": "Is the review about the acting or the cast?",
    "weather": "Does the review mention rain?",
}
TOLERANCE = 0.05


def _sql(names) -> str:
    scores = ", ".join(f"AI.SCORE(PROMPT('{QUESTIONS[name]}\n{{0}}', r.body)) AS {name}"
                       for name in names)
    return f"SELECT r.id, {scores} FROM reviews r"


def _run(session, names):
    """Return the scores by review id, the fresh tokens, and the model seconds."""
    result = session.sql(_sql(names)).run()
    rows = {next(iter(row.values())): row for row in result.collect().to_pylist()}
    fresh = sum(found.get("fresh_tokens", 0)
                for found in result.report["node_metrics"].values())
    return rows, fresh, result.report["wall_s"]


def test_three_scores_of_one_table_prefill_each_review_once():
    import quail
    from quail.physical import AiScore

    config = quail.EngineConfig(model="qwen3-4b-fp8", device="h100-sxm")
    names = list(QUESTIONS)
    with quail.Session(config) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            REVIEWS, id_col="id"))
        query = session.sql(_sql(names))
        explain = query.explain()
        questions = {node.spec.name: len(node.spec.prompt_token_parts[1])
                     for node in query.plan().nodes if isinstance(node, AiScore)}
        _run(session, names[:1])
        alone = {name: _run(session, [name]) for name in names}
        rows, fresh, seconds = _run(session, names)
    print(explain)
    for name, (_, tokens, wall) in alone.items():
        print(f"{name} alone: {tokens} fresh tokens, {wall:.3f} s")
    print(f"three scores: {fresh} fresh tokens, {seconds:.3f} s")
    assert "Pipeline on r: ai-score:0 -> ai-score:1 -> ai-score:2" in explain
    assert len(rows) == len(BODIES)
    assert fresh in {alone[name][1] + len(rows) * (
        sum(questions.values()) - questions[name]) for name in names}
    for name in names:
        worst = max(abs(rows[review][name] - alone[name][0][review][name])
                    for review in rows)
        print(f"{name}: largest difference from the score alone {worst:.4f}")
        assert worst <= TOLERANCE
    assert seconds < sum(wall for _, _, wall in alone.values())


def test_qwen3_scores_reviews_with_block_fp8_on_ada():
    import quail
    from quail.specs import L40S, RTX_4090

    gpu = torch.cuda.get_device_name()
    device = next((spec.name for spec in (L40S, RTX_4090)
                   if spec.cuda_name in gpu), None)
    if device is None:
        pytest.skip("needs an L40S or RTX 4090")
    config = quail.EngineConfig(model="qwen3-4b-fp8", device=device)
    reviews = pa.table({"id": ["good", "bad"],
                        "body": ["I loved the movie.", "I hated the movie."]})
    with quail.Session(config) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            reviews, id_col="id"))
        rows, _, _ = _run(session, ["praise"])
    assert rows["good"]["praise"] > rows["bad"]["praise"]
