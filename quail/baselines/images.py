from __future__ import annotations

import io

from _quail_native import IMAGE_TOKEN_BASE

from quail.backends.quail.executor.images import RegionImages


class ImagePrompts:
    def __init__(self, images: RegionImages, pad_id: int):
        self.images = images
        self.pad_id = pad_id

    def prompt(self, prompt):
        if not isinstance(prompt, dict) or "prompt_token_ids" not in prompt:
            return prompt
        ids, pictures = [], []
        for token in prompt["prompt_token_ids"]:
            if token < IMAGE_TOKEN_BASE:
                ids.append(token)
                continue
            image = self.images.image_of(token)
            if token == image.first:
                ids.append(self.pad_id)
                pictures.append(_picture(image.encoded))
        if not pictures:
            return prompt
        return {**prompt, "prompt_token_ids": ids,
                "multi_modal_data": {"image": pictures}}


def _picture(encoded: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(encoded)) as opened:
        return opened.convert("RGB")
