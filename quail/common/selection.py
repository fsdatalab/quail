import numpy as np
import pyarrow as pa
from pyarrow import compute as pc

from quail.common.expressions import accepted_rows


def selected_rows(columns, predicates) -> pa.Array:
    mask = None
    for predicate in predicates:
        test = predicate.evaluate(columns)
        mask = test if mask is None else pc.and_kleene(mask, test)
    return pc.indices_nonzero(accepted_rows(mask))


def equality_keys(values, *, nan_equal: bool):
    if pa.types.is_dictionary(values.type):
        values = values.cast(values.type.value_type)
    if pa.types.is_floating(values.type):
        zero = pa.scalar(0, values.type)
        nan = pa.scalar(float("nan") if nan_equal else None, values.type)
        values = pc.if_else(pc.equal(values, zero), zero, values)
        values = pc.if_else(pc.is_nan(values), nan, values)
    return values


def document_positions(ids) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    positions = np.full(int(ids.max()) + 1 if len(ids) else 0, -1, dtype=np.int32)
    positions[ids] = np.arange(len(ids), dtype=np.int32)
    return positions
