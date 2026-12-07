import _quail_native
import numpy as np

from quail.common.answers import _array, _float64, _int64

LIVE_BUCKETS = tuple(_quail_native.LIVE_BUCKETS)


def live_buckets(num_streams) -> np.ndarray:
    counts = _int64(num_streams)
    found = _array(_quail_native.live_buckets(counts.ravel()), np.int64)
    return found.reshape(counts.shape)


def source_odds(num_streams, trials, accepts) -> np.ndarray:
    return _array(_quail_native.source_odds(
        _int64(num_streams), _int64(trials), _int64(accepts)), np.float64)


def draft_lengths(cap, limit, survival, written, num_streams, rho, trials,
                  accepts) -> np.ndarray:
    return _array(_quail_native.draft_lengths(
        int(cap), int(limit), _float64(survival), _int64(written),
        _int64(num_streams), _float64(rho), _int64(trials), _int64(accepts)),
        np.int64)


def draft_gains(cap, limit, survival, written, num_streams, trials,
                accepts) -> np.ndarray:
    written = _int64(written)
    found = _quail_native.draft_gains(
        int(cap), int(limit), _float64(survival), written, _int64(num_streams),
        _int64(trials), _int64(accepts))
    return _array(found, np.float64).reshape(len(written), int(cap))


def fit_drafts(gains, drafts, room) -> np.ndarray:
    gains = _float64(gains)
    return _array(_quail_native.fit_drafts(
        gains.ravel(), gains.shape[1], _int64(drafts), int(room)), np.int64)
