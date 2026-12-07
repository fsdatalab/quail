from __future__ import annotations

import _quail_native
import pyarrow as pa
from _quail_native import (
    Alias,
    ColumnRef,
    Expression,
    GetField,
    ModelCall,
    Prompt,
    ScoreTest,
)
from pyarrow import compute as pc

__all__ = [
    "Alias", "ColumnRef", "Expression", "GetField", "ModelCall", "Prompt",
    "ScoreTest",
]

DEFAULT_SELECTIVITY = _quail_native.DEFAULT_SELECTIVITY
SCORE_COMPARISONS = ("<", "<=", ">", ">=")
LABEL_PREFIX = _quail_native.LABEL_PREFIX
PROBABILITIES_SUFFIX = _quail_native.PROBABILITIES_SUFFIX
SPAN_SUFFIX = _quail_native.SPAN_SUFFIX
FEATURE_LIST = pa.list_(
    pa.struct([("feature", pa.int32()), ("strength", pa.float32())]))


class CompileError(ValueError):
    pass


class SimilarCallWarning(UserWarning):
    pass


def effective_selectivity(selectivity: float | None) -> float:
    return DEFAULT_SELECTIVITY if selectivity is None else selectivity


def parse_expression(sql: str, rows, alias: str = "", provider: str = ""):
    found, message = _quail_native.parse_expression(sql, rows, alias, provider)
    if message is not None:
        raise CompileError(message)
    return found


def accepted_rows(mask) -> pa.Array:
    mask = pc.fill_null(mask, False)
    return mask.combine_chunks() if isinstance(mask, pa.ChunkedArray) else mask


def accepts(condition, rows, *, qualified: bool = False) -> pa.Array:
    return accepted_rows(condition.evaluate(rows, qualified=qualified))
