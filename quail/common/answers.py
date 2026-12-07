import _quail_native
import numpy as np


def _array(found: bytes, dtype) -> np.ndarray:
    return np.frombuffer(bytearray(found), dtype)


def _int64(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.int64)


def _float64(values) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float64)


def prior_survival(expected_tokens: float, limit: int) -> np.ndarray:
    return _array(
        _quail_native.prior_survival(float(expected_tokens), int(limit)), np.float64)


def survival_rows(counts, events, prior, limits) -> np.ndarray:
    counts = _int64(counts)
    found = _quail_native.survival_rows(
        counts, _int64(events), _float64(prior), _int64(limits), counts.shape[1])
    return _array(found, np.float64).reshape(counts.shape)


def remaining_tokens(survival) -> np.ndarray:
    return _array(_quail_native.remaining_tokens(_float64(survival)), np.float64)
