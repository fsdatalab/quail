"""Baseline per-trace compressors: name -> (compress, decompress, asset bytes)."""

import lzma
import os

import brotli
import zstandard
from corpus import DATA


def _zstd(level, long=False, dictionary=None):
    params = zstandard.ZstdCompressionParameters.from_level(
        level, **({"window_log": 27, "enable_ldm": True} if long else {})
    )
    asset = 0
    kwargs = {}
    if dictionary:
        path = f"{DATA}/assets/zstd-{dictionary}.dict"
        asset = os.path.getsize(path)
        with open(path, "rb") as handle:
            kwargs["dict_data"] = zstandard.ZstdCompressionDict(handle.read())
        kwargs["dict_data"].precompute_compress(compression_params=params)
    compressor = zstandard.ZstdCompressor(compression_params=params, **kwargs)
    decompressor = zstandard.ZstdDecompressor(max_window_size=1 << 27, **kwargs)
    return compressor.compress, decompressor.decompress, asset


METHODS = {
    "zstd-3": lambda: _zstd(3),
    "zstd-19": lambda: _zstd(19),
    "zstd-19-long": lambda: _zstd(19, long=True),
    "zstd-19-dict-112k": lambda: _zstd(19, dictionary="112k"),
    "zstd-19-dict-1m": lambda: _zstd(19, dictionary="1m"),
    "zstd-19-dict-4m": lambda: _zstd(19, dictionary="4m"),
    "xz-9e": lambda: (
        lambda raw: lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME),
        lzma.decompress,
        0,
    ),
    "brotli-11": lambda: (
        lambda raw: brotli.compress(raw, quality=11, lgwin=24),
        brotli.decompress,
        0,
    ),
}
