"""Codec methods for bench.py: name -> (compress, decompress, asset bytes)."""

import os

import pyppmd
import shredcodec
import tracecodec
from corpus import DATA


def _codec(assets=None, backend="ppmd"):
    asset = 0
    if assets:
        directory = f"{DATA}/assets/{assets}"
        tracecodec.load_assets(directory)
        asset = sum(
            os.path.getsize(os.path.join(directory, name))
            for name in os.listdir(directory)
        )
    else:
        tracecodec._router.clear()
    return (
        (lambda raw: tracecodec.compress(raw, backend=backend)),
        tracecodec.decompress,
        asset,
    )


METHODS = {
    "ppmd-raw": lambda: (
        lambda raw: pyppmd.compress(raw, **tracecodec.PPMD),
        lambda blob: pyppmd.decompress(blob, **tracecodec.PPMD),
        0,
    ),
    "tracecodec-ppmd": lambda: _codec("lines"),
    "tracecodec-zstd": lambda: _codec("lines", backend="zstd"),
    "tracecodec-ppmd-small-assets": lambda: _codec("lines-0.05"),
    "tracecodec-ppmd-no-assets": lambda: _codec(),
    "shred-ppmd": lambda: (shredcodec.compress, shredcodec.decompress, 0),
    "shred-zstd": lambda: (
        lambda raw: shredcodec.compress(raw, backend="zstd"),
        shredcodec.decompress,
        0,
    ),
}
