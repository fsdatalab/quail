"""Compare Gemma 4 image and mixed image/audio prompts with stock vLLM."""

import io
import subprocess
import sys
from contextlib import ExitStack, closing

import numpy as np
import pyarrow as pa
import pytest

torch = pytest.importorskip("torch")
from media_forward import (  # noqa: E402
    LAYER0_COSINE,
    ROW_COSINE,
    SAMPLE_RATE,
    compare_rows,
    media_chunk,
    quail_model,
    stock_rows,
    wav_and_samples,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
MODEL = "gemma-4-12b-fp8"


def _images():
    from PIL import Image

    for width, height, color in [(521, 273, "red"), (289, 427, "blue")]:
        image = Image.new("RGB", (width, height), color)
        image.paste("white", (0, 0, width // 3, height // 2))
        yield image


def _stock(path):
    from quail.specs import MODELS

    spec = MODELS[MODEL]
    _, samples = wav_and_samples(2.0, 440.0)
    image, mixed = _images()
    requests = []
    for question, data in [
        ("Is the image <|image|> mostly red?", {"image": image}),
        (
            "Is the image <|image|> mostly blue and is there a tone in <|audio|>?",
            {"image": mixed, "audio": (samples, SAMPLE_RATE)},
        ),
    ]:
        prompt = (
            spec.turn_prefix + question + "\nAnswer TRUE or FALSE." + spec.turn_suffix
        )
        requests.append(dict(prompt=prompt, multi_modal_data=data))
    torch.save(stock_rows(MODEL, requests, images=True), path)


def _quail(path):
    from _quail_native import AUDIO_TOKEN_BASE, IMAGE_TOKEN_BASE

    from quail.backends.quail.executor.audio import RegionAudio
    from quail.backends.quail.executor.images import RegionImages

    stock_last, stock_l0, prompts = torch.load(path)
    with ExitStack() as resources:
        model, spec, device, tokenizer, true_ids, false_ids = resources.enter_context(
            quail_model(MODEL)
        )
        (image_id,) = tokenizer("<|image|>")
        (audio_id,) = tokenizer("<|audio|>")
        first = IMAGE_TOKEN_BASE
        images = []
        for prompt, image in zip(prompts, _images(), strict=True):
            with io.BytesIO() as buffer:
                image.save(buffer, format="PNG")
                images.append(buffer.getvalue())
            start = prompt.index(image_id)
            count = prompt.count(image_id)
            prompt[start : start + count] = range(first, first + count)
            first += count
        mixed = prompts[1]
        start = mixed.index(audio_id)
        count = mixed.count(audio_id)
        mixed[start : start + count] = range(AUDIO_TOKEN_BASE, AUDIO_TOKEN_BASE + count)
        wav, _ = wav_and_samples(2.0, 440.0)
        columns = {
            "s": pa.table({"__quail_images": images, "__quail_audio": [None, wav]})
        }
        documents = {"s": [np.asarray(prompt, dtype=np.int64) for prompt in prompts]}
        pipeline, _, chunk = media_chunk(model, spec, device, prompts, resources)
        pipeline.images = resources.enter_context(
            closing(RegionImages(documents, columns, spec))
        )
        pipeline.audio = resources.enter_context(
            closing(RegionAudio(documents, columns, spec))
        )
        for index, prompt in enumerate(prompts):
            key = ("s", index)
            assert pipeline.images.key_images(key)[0].tokens == sum(
                IMAGE_TOKEN_BASE <= token < AUDIO_TOKEN_BASE for token in prompt
            )
        with torch.inference_mode():
            embeddings = pipeline.embedded_rows(chunk).float().cpu()
            rows = pipeline.forward_chunk(chunk).float().cpu()
        offset = 0
        for prompt, reference in zip(prompts, stock_l0, strict=True):
            actual = embeddings[offset : offset + len(prompt)]
            offset += len(prompt)
            tokens = torch.tensor(prompt)
            for mask in [
                (tokens >= IMAGE_TOKEN_BASE) & (tokens < AUDIO_TOKEN_BASE),
                tokens >= AUDIO_TOKEN_BASE,
            ]:
                if mask.any():
                    cosine = torch.cosine_similarity(
                        actual[mask].flatten(), reference[mask].flatten(), dim=0
                    ).item()
                    assert cosine >= LAYER0_COSINE, f"media embedding cosine: {cosine}"
        cosines, margins = compare_rows(
            model, MODEL, true_ids, false_ids, stock_last, rows
        )
        assert min(cosines) >= ROW_COSINE, f"low cosine: {cosines}"
        assert all((a > 0) == (b > 0) for a, b in margins), f"sign flip: {margins}"


def test_gemma4_image_and_mixed_audio_forward_match_stock_vllm(tmp_path):
    path = tmp_path / "stock.pt"
    for runner in ("stock", "quail"):
        subprocess.run([sys.executable, __file__, runner, str(path)], check=True)


if __name__ == "__main__":
    (_stock if sys.argv[1] == "stock" else _quail)(sys.argv[2])
