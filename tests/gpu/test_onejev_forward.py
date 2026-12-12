"""Quail's OneJev 1.6 scores and labels against transformers, on a GPU.

Quail runs one query with an AI.SCORE and an AI.CLASSIFY over the
reviews. The reference renders each prompt as OneJev's qev/prompt.py
does, through the checkpoint's chat template with thinking off, and
runs the checkpoint's text model in transformers under the causal
mask. The reference reads the output head's logits of the option
letters at the prompt's last row, as qev/engine.py does.

The two sides run different attention and convolution kernels in bf16,
and Quail tokenizes a document apart from its question, so the
probabilities differ slightly.

Skipped without a CUDA device. Quail keeps the GPU's memory after a
session ends, so run one model per call:
`uv run modal run experiments/run_gpu_tests.py --keyword "onejev and 9b"`.
"""

import gc

import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

MODELS = ("onejev-1.6-0.8b-bf16", "onejev-1.6-4b-bf16", "onejev-1.6-9b-bf16",
          "onejev-1.6-27b-bf16")
SYSTEM_TEXT = (
    "Apply the question to the state. Choose exactly one of the listed "
    "options. Respond with only its uppercase letter, with no explanation "
    "or reasoning.")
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
NOUL_TEXT = (
    f"Question: {QUESTION}\n\nOptions:\n"
    "A. yes: the statement is true / the answer is yes\n"
    "B. no: the statement is false / the answer is no\n\n"
    "Answer with one letter: A, B.")
CHOICE_TEXT = (
    f"Question: {TONE}\n\nOptions:\nA. positive\nB. negative\nC. mixed\n\n"
    "Answer with one letter: A, B, C.")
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


def _quail_rows(model):
    import quail

    config = quail.EngineConfig(model=model, device="h100-sxm")
    reviews = pa.table({"id": list(range(len(REVIEWS))), "body": REVIEWS})
    with quail.Session(config) as session:
        session.register("reviews", quail.DocumentProvider.from_table(
            reviews, id_col="id"))
        return session.sql(SQL).run().collect().to_pylist()


def _reference(model):
    """Per review, P(yes) and the probability of each tone."""
    from pathlib import Path

    import transformers
    from huggingface_hub import hf_hub_download

    from quail.specs import MODELS as SPECS
    from quail.specs.files import resolve_model_path

    spec = SPECS[model]
    path = resolve_model_path(spec.hf_name, spec.revision)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    # Quail downloads the weights and the tokenizer, not the chat template
    tokenizer.chat_template = Path(hf_hub_download(
        spec.hf_name, "chat_template.jinja",
        revision=spec.revision)).read_text()
    config = transformers.AutoConfig.from_pretrained(path).get_text_config()
    network = transformers.AutoModelForCausalLM.from_pretrained(
        path, config=config, dtype=torch.bfloat16).cuda().eval()
    head = network.get_output_embeddings().weight

    def probabilities(review, question, letters):
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_TEXT},
             {"role": "user",
              "content": f"<state>\n{review}\n</state>\n\n{question}"}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = torch.tensor(
            [tokenizer.encode(text, add_special_tokens=False)], device="cuda")
        last = network.model(input_ids=ids).last_hidden_state[0, -1]
        slots = [tokenizer.encode(letter, add_special_tokens=False)[0]
                 for letter in letters]
        return torch.softmax(last.float() @ head[slots].float().T, 0).tolist()

    with torch.inference_mode():
        return [(probabilities(review, NOUL_TEXT, "AB")[0],
                 probabilities(review, CHOICE_TEXT, "ABC"))
                for review in REVIEWS]


@pytest.mark.parametrize("model", MODELS)
def test_onejev_scores_and_labels_match_transformers(model):
    # the reference runs first: Quail's arena then takes the whole GPU
    reference = _reference(model)
    gc.collect()
    torch.cuda.empty_cache()
    rows = _quail_rows(model)
    assert len(rows) == len(REVIEWS)
    decided = 0
    for row, (p_yes, tones) in zip(rows, reference):
        print(f"{model} review {row['r.id']}: Quail {row['praise']:.4f} "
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
