"""Local files for one model revision."""

import os
from functools import lru_cache
from pathlib import Path


def scope_cute_dsl_cache(device: str) -> str | None:
    """Scope FLASH_ATTENTION_CUTE_DSL_CACHE_DIR idempotently per device."""
    cute_cache = os.environ.get("FLASH_ATTENTION_CUTE_DSL_CACHE_DIR")
    if not cute_cache or not device:
        return cute_cache
    trimmed = cute_cache.rstrip("/")
    suffix = f"/{device}"
    if not trimmed.endswith(suffix):
        trimmed = f"{trimmed}{suffix}"
        os.environ["FLASH_ATTENTION_CUTE_DSL_CACHE_DIR"] = trimmed
    return trimmed


@lru_cache(maxsize=16)
def resolve_model_path(model_name: str, revision: str | None = None, *,
                       include_weights: bool = True) -> str:
    """Return the local directory holding one model revision.

    Args:
        model_name: A local directory or a Hugging Face repository id.
        revision: The repository revision; None uses its default branch.
        include_weights: Whether to download the weights beside the
            tokenizer and config files.
    """
    path = Path(model_name).expanduser()
    if path.is_dir():
        return str(path.resolve())
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.model", "*.txt", "*.tiktoken"]
    if include_weights:
        patterns.append("*.safetensors")
    return snapshot_download(repo_id=model_name, revision=revision or None,
                             allow_patterns=patterns)


def tokenizer_file_in(directory: str | Path) -> str:
    """Return the path of a checkpoint directory's ``tokenizer.json``."""
    root = Path(directory)
    direct = root / "tokenizer.json"
    if direct.is_file():
        return str(direct)
    compat = root / "tokenizer-compat" / "tokenizer.json"
    if compat.is_file():
        return str(compat)
    return str(direct)
