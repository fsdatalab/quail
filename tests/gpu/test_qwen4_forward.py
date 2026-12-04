"""Quail's Qwen4-35B-A3B forward pass against the checkpoint's own code, on a GPU.

The checkpoint's code needs transformers 5.26, newer than the project
pins, so it runs in a child process with that version on its path, from
a folder the GPU test image installs it into. It runs each review and
question as one whole prompt and records the logits of the TRUE and
FALSE spellings at the last row. Every prompt is shorter than the
sparse attention budget, so its attention reads every row, as Quail's.

Quail runs the same prompts through its stage executor in chunks of
256 tokens: the long review spans several chunks, and both questions
read each review's checkpoint, so the n-gram state crosses chunks and
slots, eagerly and then replaying CUDA graphs. The two sides run
different kernels in bf16 and fp8, and the
model amplifies their rounding: Quail's own margin for one prompt moves
from -2.5 to -4.25 between chunk layouts. The test checks that the
TRUE-against-FALSE margins agree in sign, and in value within that
spread.

Skipped without a CUDA device; runs through
`uv run modal run experiments/run_gpu_tests.py --keyword qwen4`.
"""

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

MODEL = "qwen4-35b-a3b-fp8"
BUDGET = 256
REFERENCE_PACKAGES = "/opt/qwen4-reference"
QUESTIONS = ["Does the review praise the acting? {0}",
             "Does the reviewer recommend the film? {0}"]
REVIEWS = [
    "The acting was superb, every scene carried by the lead's quiet "
    "intensity. The script drags in the middle but the final act "
    "lands with real weight.",
    "Two hours I will never get back. Wooden performances, a plot "
    "that makes no sense, and a soundtrack that never stops.",
    "Visually stunning but hollow. The leads recite their lines as if "
    "reading a manual; only the cinematography deserves praise.",
    " ".join(f"In scene {number} the cast trades quick lines, the camera "
             f"lingers on the harbor, and the score swells again."
             for number in range(1, 40)) + " I would gladly watch it twice.",
]
MEAN_MARGIN_TOLERANCE = 1.25
MARGIN_TOLERANCE = 3.0


def _spec():
    from quail.specs import MODELS

    return MODELS[MODEL]


def _tokenizer():
    from quail.common.tokens import Tokenizer
    from quail.specs.files import tokenizer_directory

    return Tokenizer(tokenizer_directory(_spec()))


def _lowered():
    """Per question, the lowered prompt around the review."""
    from quail.api.prompts import bind_prompt
    from quail.common.expressions import ColumnRef
    from quail.physical.lowering import lower_prompt

    spec, ids = _spec(), _tokenizer()
    body = ColumnRef(alias="d", provider="documents", column="body")
    return [lower_prompt(bind_prompt(question, (body,), turn=spec.turn,
                                     layout=spec.prompt_layout), ids)
            for question in QUESTIONS]


def reference_main(request_path, out_path):
    """Write the checkpoint's own TRUE and FALSE logits for each prompt."""
    from transformers import AutoModelForImageTextToText

    request = json.loads(open(request_path).read())
    model = AutoModelForImageTextToText.from_pretrained(
        request["hf_name"], revision=request["revision"],
        dtype=torch.bfloat16, device_map="cuda").eval()
    rows = []
    with torch.inference_mode():
        for ids in request["prompts"]:
            logits = model(input_ids=torch.tensor([ids], device="cuda"),
                           logits_to_keep=1).logits[0, -1].float()
            rows.append(logits[request["answer_ids"]].tolist())
    with open(out_path, "w") as f:
        json.dump(rows, f)


@pytest.fixture(scope="module")
def answer_ids():
    from quail.physical.lowering import answer_ids as ids

    return ids(_spec(), _tokenizer())


@pytest.fixture(scope="module")
def prompts():
    """Each question's lowered prompt, and per review and question the whole ids."""
    ids, lowered = _tokenizer(), _lowered()
    whole = [[*prompt.preamble_token_ids, *ids(review), *prompt.tail_token_ids]
             for review in REVIEWS for prompt in lowered]
    assert max(map(len, whole)) < 2048
    assert max(map(len, whole)) > 3 * BUDGET
    return lowered, whole


@pytest.fixture(scope="module")
def reference(prompts, answer_ids, tmp_path_factory):
    spec = _spec()
    if not os.path.isdir(REFERENCE_PACKAGES):
        pytest.fail(f"Qwen4's reference needs transformers 5.26 in "
                    f"{REFERENCE_PACKAGES}; run through run_gpu_tests.py")
    folder = tmp_path_factory.mktemp("qwen4")
    request, out = folder / "request.json", folder / "reference.json"
    request.write_text(json.dumps(dict(
        hf_name=spec.hf_name, revision=spec.revision, prompts=prompts[1],
        answer_ids=list(answer_ids[0]) + list(answer_ids[1]))))
    subprocess.run([sys.executable, __file__, str(request), str(out)],
                   check=True, env=dict(os.environ, PYTHONPATH=REFERENCE_PACKAGES))
    return json.loads(out.read_text())


@pytest.fixture(scope="module")
def quail(prompts, answer_ids, reference):
    """Per review and question, Quail's TRUE and FALSE logits, eager and replayed.

    Loaded after the reference, so the two copies never share the GPU.
    The second run replays CUDA graphs between the token mixers.
    """
    import numpy as np

    from quail.backends.quail.executor.arena import KVArena
    from quail.backends.quail.executor.cuda_graphs import PiecewiseGraphs
    from quail.backends.quail.executor.model_loading import (
        full_output_head,
        load_model,
    )
    from quail.backends.quail.executor.models import build_pipeline
    from quail.backends.quail.executor.readout import AsyncLabelLogprobs
    from quail.backends.quail.executor.stage_executor import StageExecutor
    from quail.backends.quail.executor.stages import Stage
    from quail.backends.quail.worker import checkpoint_arena_args
    from quail.common import budgets
    from quail.specs import H100_SXM

    spec, device = _spec(), H100_SXM
    targets = list(answer_ids[0]) + list(answer_ids[1])
    model = load_model(spec.hf_name, revision=spec.revision,
                       answer_token_ids=targets, max_batched_tokens=BUDGET,
                       moe_backend=spec.moe_backend)
    full, _ = budgets.arena_pages(spec, device, BUDGET)
    arena = KVArena(num_layers=spec.layers, num_pages=full,
                    page_tokens=device.page_tokens,
                    num_kv_heads=spec.num_kv_heads, d_head=spec.d_head,
                    dtype=torch.bfloat16, layer_kv=spec.kv_shapes,
                    **checkpoint_arena_args(spec, device, BUDGET, full))
    pipeline = build_pipeline(spec, model, arena)
    readout = AsyncLabelLogprobs(torch, torch.nn.functional,
                                 full_output_head(model), targets,
                                 normalize=False)
    ids, (lowered, _) = _tokenizer(), prompts
    documents = [[*lowered[0].preamble_token_ids, *ids(review)]
                 for review in REVIEWS]
    stage = Stage(suffixes=[list(prompt.tail_token_ids) for prompt in lowered],
                  readout=readout)

    def run():
        answers, _, _ = StageExecutor(torch, arena, pipeline, [stage], documents,
                                      BUDGET, paged=True).run()
        return [np.asarray(answers[0][document])[question].tolist()
                for document in range(len(REVIEWS))
                for question in range(len(QUESTIONS))]

    eager = run()
    graphs = PiecewiseGraphs.for_specs(pipeline, spec, device)
    graphs.prepare()
    pipeline.piecewise_graphs = graphs
    replayed = run()
    assert graphs.replays == graphs.passes > 0
    return eager, replayed


def _margins(rows, answer_ids):
    true = len(answer_ids[0])
    return [max(row[:true]) - max(row[true:]) for row in rows]


def test_the_preamble_is_the_same_for_every_question(prompts):
    lowered, _ = prompts
    assert lowered[0].preamble_token_ids == lowered[1].preamble_token_ids


def test_each_question_answers_as_the_checkpoints_own_model(
        answer_ids, reference, quail):
    expected, found = _margins(reference, answer_ids), _margins(quail[0], answer_ids)
    print("reference margins", [round(value, 3) for value in expected])
    print("quail margins    ", [round(value, 3) for value in found])
    assert [value > 0 for value in found] == [value > 0 for value in expected]
    gaps = [abs(a - b) for a, b in zip(found, expected)]
    assert sum(gaps) / len(gaps) <= MEAN_MARGIN_TOLERANCE
    assert max(gaps) <= MARGIN_TOLERANCE


def test_replayed_graphs_answer_as_the_eager_pass(answer_ids, quail):
    eager, replayed = (_margins(rows, answer_ids) for rows in quail)
    print("replayed margins ", [round(value, 3) for value in replayed])
    assert [value > 0 for value in replayed] == [value > 0 for value in eager]
    gaps = [abs(a - b) for a, b in zip(replayed, eager)]
    assert sum(gaps) / len(gaps) <= MEAN_MARGIN_TOLERANCE
    assert max(gaps) <= MARGIN_TOLERANCE


if __name__ == "__main__":
    reference_main(*sys.argv[1:])
