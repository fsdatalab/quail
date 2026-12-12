"""Quail's OneJev 1.7g 31B scores and labels against transformers, on a GPU.

Quail runs one query with an AI.SCORE and an AI.CLASSIFY over the
reviews, on the checkpoint's weights quantized to fp8. The reference
renders each prompt as the checkpoint's decision_config.json does:
the header of both questions, the review, then one question with its
options, through the chat template with thinking off. The reference
runs the bf16 checkpoint in transformers and reads its capped logits
of the option letters at the prompt's last row.

Quail's fp8 weights and kernels differ from the reference's bf16, and
Quail tokenizes a document apart from its question, so the
probabilities differ slightly.

Skipped without a CUDA device; runs through
`uv run modal run experiments/run_gpu_tests.py --keyword onejev_gemma`.
"""

import gc

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

MODEL = "onejev-1.7g-31b-fp8"
QUESTION = "Does the review praise the acting?"
TONE = "What is the overall sentiment of the review?"
TONES = ("positive", "negative", "mixed")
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
    "Loud, long, and lifeless. The stunts are impressive; the "
    "performances are not. Skip it unless explosions are enough.",
]
# Quail lists the classification's header before the score's
HEADS_TEXT = f"Question: {TONE}\n\nQuestion: {QUESTION}\n\n"
NOUL_TEXT = (
    f"Question: {QUESTION}\nOptions:\n"
    "A. yes: the statement is true / the answer is yes\n"
    "B. no: the statement is false / the answer is no\n"
    "Answer with one letter.")
CHOICE_TEXT = (
    f"Question: {TONE}\nOptions:\nA. positive\nB. negative\nC. mixed\n"
    "Answer with one letter.")
# the largest difference between Quail's probability and the reference's
PROBABILITY_TOLERANCE = 0.05
# a reference probability this far above the next label's decides the label
LABEL_MARGIN = 0.1
SQL = f"""
    SELECT r.id,
           AI.SCORE(PROMPT('{QUESTION} {{0}}', r.body)) AS praise,
           AI.CLASSIFY(PROMPT('{TONE} {{0}}', r.body),
                       ARRAY['positive', 'negative', 'mixed']) AS tone
    FROM reviews r ORDER BY r.id
"""


def _quail_rows():
    import quail

    config = quail.EngineConfig(model=MODEL, device="h100-sxm")
    reviews = pa.table({"id": list(range(len(REVIEWS))), "body": REVIEWS})
    with quail.Session(config) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            reviews, id_col="id"))
        return session.sql(SQL).run().collect().to_pylist()


def _reference():
    """Per review, P(yes) and the probability of each tone."""
    from pathlib import Path

    import transformers
    from huggingface_hub import hf_hub_download

    from quail.specs import MODELS as SPECS
    from quail.specs.files import resolve_model_path

    spec = SPECS[MODEL]
    path = resolve_model_path(spec.hf_name, spec.revision)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    # Quail downloads the weights and the tokenizer, not the chat template
    tokenizer.chat_template = Path(hf_hub_download(
        spec.hf_name, "chat_template.jinja",
        revision=spec.revision)).read_text()
    # the text model alone: transformers 5.15 cannot build the vision tower
    config = transformers.AutoConfig.from_pretrained(path).get_text_config()
    network, loading = transformers.AutoModelForCausalLM.from_pretrained(
        path, config=config, dtype=torch.bfloat16, output_loading_info=True,
        key_mapping={r"^model\.language_model\.": "model."})
    assert not loading["missing_keys"]
    network = network.cuda().eval()

    def probabilities(review, question, letters):
        text = tokenizer.apply_chat_template(
            [{"role": "user",
              "content": f"{HEADS_TEXT}{review}\n\n{question}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor(
            [tokenizer.encode(text, add_special_tokens=False)], device="cuda")
        logits = network(input_ids=ids).logits[0, -1].float()
        slots = [tokenizer.encode(letter, add_special_tokens=False)[0]
                 for letter in letters]
        return torch.softmax(logits[slots], 0).tolist()

    with torch.inference_mode():
        return [(probabilities(review, NOUL_TEXT, "AB")[0],
                 probabilities(review, CHOICE_TEXT, "ABC"))
                for review in REVIEWS]


def test_onejev_gemma_scores_and_labels_match_transformers():
    # the reference runs first: Quail's arena then takes the whole GPU
    reference = _reference()
    gc.collect()
    torch.cuda.empty_cache()
    rows = _quail_rows()
    assert len(rows) == len(REVIEWS)
    decided = 0
    for row, (p_yes, tones) in zip(rows, reference):
        print(f"review {row['r.id']}: Quail {row['praise']:.4f} "
              f"{row['tone']}, transformers {p_yes:.4f} "
              f"{[round(tone, 3) for tone in tones]}")
        assert abs(row["praise"] - p_yes) <= PROBABILITY_TOLERANCE
        ranked = sorted(tones, reverse=True)
        if ranked[0] - ranked[1] >= LABEL_MARGIN:
            decided += 1
            assert row["tone"] == TONES[tones.index(ranked[0])]
    assert decided
    assert max(p_yes for p_yes, _ in reference) > 0.5 > min(
        p_yes for p_yes, _ in reference)
