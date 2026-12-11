"""Quail's Gemma 4 31B forward pass against stock vLLM's, on a GPU.

Stock vLLM runs the same fp8 checkpoint in a child process and records
the last layer's hidden state of every prompt row from its prefill
pass. Quail packs the same prompts into one chunk and reads the same
rows.

Both sides quantize activations to fp8 with 3 mantissa bits, at
different points, and run different attention kernels, so the rows
differ slightly. The test checks that each prompt's last row points
the same way on both sides and that the TRUE-minus-FALSE logits agree.
Skipped without a CUDA device; runs through
`uv run modal run experiments/run_gpu_tests.py --keyword gemma4`.
"""

import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(),
                                reason="needs a CUDA device")

MODEL = "gemma-4-31b-fp8"
QUESTION = "Does the review in {0} praise the acting?"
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
STOCK_ROWS = "stock_rows.pt"
# the smallest cosine between the two sides' last rows this test accepts
ROW_COSINE = 0.98
# the largest difference between the two sides' TRUE-minus-FALSE logits,
# as a share of stock vLLM's
MARGIN_TOLERANCE = 0.1


def _device():
    from quail.specs import B200, H100_SXM

    return B200 if torch.cuda.get_device_capability()[0] == 10 else H100_SXM


def _prompt_ids():
    from quail.api.prompts import bind_prompt
    from quail.common.expressions import ColumnRef
    from quail.common.tokens import Tokenizer
    from quail.physical.lowering import lower_prompt
    from quail.specs import MODELS
    from quail.specs.files import resolve_model_path

    spec = MODELS[MODEL]
    ids = Tokenizer(resolve_model_path(spec.hf_name, spec.revision))

    body = ColumnRef(alias="d", provider="documents", column="body")
    prompt = lower_prompt(bind_prompt(QUESTION, (body,), turn=spec.turn), ids)
    return [[*prompt.preamble_token_ids, *ids(review), *prompt.tail_token_ids]
            for review in REVIEWS]


def stock_rows_main(out_path):
    """Record stock vLLM's last-layer hidden state of every prompt row."""
    import os

    # keep the engine in this process so the hook sees the forward
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    from quail.specs import MODELS

    prompts = _prompt_ids()
    spec = MODELS[MODEL]
    # vLLM uses 64-token hybrid KV groups, which FA4 head-256 rejects.
    llm = LLM(model=spec.hf_name, revision=spec.revision,
              gpu_memory_utilization=0.9, block_size=_device().page_tokens,
              attention_config=({"backend": "TRITON_ATTN"}
                                if _device().name == "b200" else {}),
              enforce_eager=True, enable_prefix_caching=False,
              max_model_len=8192, disable_log_stats=True)
    captured = []

    def record(module, args, output):
        captured.append(output[0].detach().clone())

    llm.apply_model(lambda model: getattr(
        model, "language_model", model).model.layers[-1].register_forward_hook(
            record))
    rows = []
    for ids in prompts:
        captured.clear()
        # the prompt prefills in the first forward
        llm.generate([dict(prompt_token_ids=ids)],
                     SamplingParams(max_tokens=1), use_tqdm=False)
        rows.append(captured[0][:len(ids)].float().cpu())
    torch.save(rows, out_path)


@pytest.fixture(scope="module")
def prompts():
    return _prompt_ids()


@pytest.fixture(scope="module")
def stock_rows(tmp_path_factory):
    """Per prompt, stock vLLM's rows after the last layer."""
    path = tmp_path_factory.mktemp("stock") / STOCK_ROWS
    subprocess.run([sys.executable, __file__, str(path)], check=True)
    return torch.load(path)


@pytest.fixture(scope="module")
def quail(prompts, stock_rows):
    """Quail's rows after the last layer for the same prompts, plus the model.

    Built after the stock rows so the two model copies never share
    the GPU.
    """
    from quail.backends.quail.executor.arena import KVArena
    from quail.backends.quail.executor.chunk import pack_chunk
    from quail.backends.quail.executor.model_loading import load_model
    from quail.backends.quail.executor.models import build_pipeline
    from quail.common.tokens import Tokenizer, model_answers
    from quail.specs import MODELS
    from quail.specs.files import resolve_model_path

    device = _device()
    spec = MODELS[MODEL]
    # the worker loads the TRUE and FALSE rows the plan carries
    true_ids, false_ids, _ = model_answers(
        spec, Tokenizer(resolve_model_path(spec.hf_name, spec.revision)))
    model = load_model(spec.hf_name, spec.revision, max_batched_tokens=8192,
                       answer_token_ids=sorted(true_ids) + sorted(false_ids))
    arena = KVArena(num_layers=spec.layers, num_pages=2048,
                    page_tokens=device.page_tokens, num_kv_heads=spec.num_kv_heads,
                    d_head=spec.d_head, dtype=torch.bfloat16,
                    layer_kv=spec.kv_shapes,
                    sliding_layers=spec.sliding_layer_set,
                    sliding_window=spec.sliding_window,
                    num_sliding_pages=2048)
    pipeline = build_pipeline(spec, model, arena)
    groups = []
    for index, ids in enumerate(prompts):
        key = ("review", index)
        # the last eight tokens go in as the suffix, the rest as the
        # kept document prefix
        split = len(ids) - 8
        arena.activate(key, len(ids), capacity_tokens=len(ids) + 64,
                       base_tokens=split)
        groups.append(dict(key=key, prefix=ids[:split], f=split,
                           suffixes=[ids[split:]]))
    chunk = pack_chunk(torch, arena, groups, attention_mode="unified")
    with torch.inference_mode():
        hidden = pipeline.backbone_rows(chunk).float().cpu()
    rows, offset = [], 0
    for ids in prompts:
        rows.append(hidden[offset:offset + len(ids)])
        offset += len(ids)
    return rows, model, pipeline


def test_last_rows_and_answers_agree_with_stock_vllm(stock_rows, quail):
    from quail.common.tokens import Tokenizer, model_answers
    from quail.specs import MODELS
    from quail.specs.files import resolve_model_path

    rows, model, pipeline = quail
    spec = MODELS[MODEL]
    true_ids, false_ids, _ = model_answers(
        spec, Tokenizer(resolve_model_path(spec.hf_name, spec.revision)))
    true_ids, false_ids = sorted(true_ids), sorted(false_ids)
    columns = list(model.quail_answer_token_ids)
    weights = model.quail_answer_weights.float().cpu()
    norm = pipeline.final_norm
    weight = norm.weight.float().cpu()

    def margin(hidden):
        last = hidden[-1]
        normed = last * torch.rsqrt(last.pow(2).mean() + norm.variance_epsilon)
        logits = (normed * weight) @ weights.T
        true = max(logits[columns.index(i)] for i in true_ids if i in columns)
        false = max(logits[columns.index(i)] for i in false_ids if i in columns)
        return (true - false).item()

    cosines = [torch.cosine_similarity(stock[-1], ours[-1], dim=0).item()
               for stock, ours in zip(stock_rows, rows)]
    margins = [(margin(stock), margin(ours))
               for stock, ours in zip(stock_rows, rows)]
    print("cosine of the last rows, stock vs Quail:",
          [round(value, 4) for value in cosines])
    print("TRUE minus FALSE logit at the last row, stock vs Quail:",
          [(round(a, 2), round(b, 2)) for a, b in margins])
    assert min(cosines) >= ROW_COSINE
    assert all((a > 0) == (b > 0) for a, b in margins)
    assert max(abs(a - b) / abs(a) for a, b in margins) <= MARGIN_TOLERANCE


if __name__ == "__main__":
    stock_rows_main(sys.argv[1])
