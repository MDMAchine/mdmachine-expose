"""DIFFERENCE mode reference model: Return - aligned Send, inspection gain, brickwall.

Signal path (textbook signal processing only):

1. Alignment from the MATCH reference (`match.estimate_alignment`): latency
   (integer + fractional) and polarity. The Send is delayed with the same
   band-limited phase-ramp delay and multiplied by the polarity.
   The static gain is deliberately NOT compensated: a level change made by the
   chain (for example a +0.75 dB trim) must stay audible in the delta. The gain
   offset is reported separately (slice 11).
   If the estimated delay rounds to an integer that nulls at least as well as
   the fractional estimate, the integer delay is used: an integer delay is an
   exact sample shift, so an identical chain nulls to numerical zero instead of
   leaving the tiny residual of a 1e-6 sample phase ramp.
2. delta = Return - aligned Send.
3. Inspection gain: 0, +12 or +24 dB only.
4. Safety brickwall at a sample-peak ceiling (default -1 dBFS): a feed-forward
   peak limiter with instant attack (gain <= ceiling / |x| on every sample) and
   exponential release, followed by a hard clip at the ceiling so the boosted
   delta can never exceed it, whatever the input.

Sample peak only: a true-peak (oversampled) ceiling is a C++ port concern.
"""
from dataclasses import dataclass

import numpy as np

from .match import Alignment, estimate_alignment, fractional_delay

INSPECTION_GAINS_DB = (0.0, 12.0, 24.0)
DEFAULT_CEILING_DBFS = -1.0
DEFAULT_RELEASE_MS = 50.0


@dataclass
class DiffResult:
    delta: np.ndarray       # Return - aligned Send, unity gain, unlimited
    monitor: np.ndarray     # delta * inspection gain, after the brickwall
    alignment: Alignment    # the MATCH estimate used
    delay_used: float       # delay actually applied to the Send (samples)


def db_to_lin(db):
    return 10.0 ** (db / 20.0)


def rms_dbfs(x, floor_db=-300.0):
    """RMS level in dBFS (full scale = 1.0 sample value), floored for silence."""
    x = np.asarray(x, dtype=np.float64)
    r = np.sqrt(np.mean(x * x)) if len(x) else 0.0
    return float(20.0 * np.log10(r)) if r > 0 else floor_db


def peak_dbfs(x, floor_db=-300.0):
    x = np.asarray(x, dtype=np.float64)
    p = float(np.max(np.abs(x))) if len(x) else 0.0
    return float(20.0 * np.log10(p)) if p > 0 else floor_db


def aligned_send(send, alignment, align_polarity=True, ret=None):
    """Send delayed (and polarity-flipped) per `alignment`.

    If `ret` is given, an integer delay is preferred when it nulls at least as
    well as the fractional estimate (see module docstring). Returns
    (aligned, delay_used).
    """
    x = np.asarray(send, dtype=np.float64)
    pol = float(alignment.polarity) if align_polarity else 1.0
    d = float(alignment.delay_samples)
    cand = fractional_delay(x, d) * pol
    if ret is None:
        return cand, d
    di = float(np.round(d))
    if di == d:
        return cand, d
    y = np.asarray(ret, dtype=np.float64)
    integer = fractional_delay(x, di) * pol
    # Compare on the interior only: the first |d| samples have no Send history
    # in either candidate and would swamp the comparison.
    margin = int(np.ceil(abs(d))) + 256
    sl = slice(margin, len(x) - margin) if 2 * margin < len(x) else slice(None)
    if np.sum((y[sl] - integer[sl]) ** 2) <= np.sum((y[sl] - cand[sl]) ** 2):
        return integer, di
    return cand, d


def brickwall(x, fs, ceiling_dbfs=DEFAULT_CEILING_DBFS, release_ms=DEFAULT_RELEASE_MS):
    """Sample-peak brickwall: output never exceeds the ceiling.

    Instant attack: the gain on sample n is at most ceiling / |x[n]|, so the
    product is bounded by the ceiling. Release: the gain recovers toward 1 with
    a one-pole time constant of `release_ms`. A final hard clip guards against
    float rounding.
    """
    if ceiling_dbfs > 0.0:
        raise ValueError("ceiling must be at or below 0 dBFS")
    x = np.asarray(x, dtype=np.float64)
    c = db_to_lin(ceiling_dbfs)
    rel = np.exp(-1.0 / (max(release_ms, 1e-3) * 1e-3 * fs))
    a = np.abs(x)
    target = np.where(a > c, c / np.maximum(a, 1e-300), 1.0)
    g = np.empty_like(x)
    cur = 1.0
    for n in range(len(x)):
        recovered = 1.0 - (1.0 - cur) * rel
        cur = min(target[n], recovered)
        g[n] = cur
    return np.clip(x * g, -c, c)


def difference(send, ret, fs, inspection_gain_db=0.0,
               ceiling_dbfs=DEFAULT_CEILING_DBFS, release_ms=DEFAULT_RELEASE_MS,
               align_polarity=True, alignment=None, max_lag=4800):
    """DIFFERENCE mode: delta = Return - aligned Send, boosted and brickwalled."""
    if float(inspection_gain_db) not in INSPECTION_GAINS_DB:
        raise ValueError("inspection gain must be one of 0, +12, +24 dB")
    x = np.asarray(send, dtype=np.float64)
    y = np.asarray(ret, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("send and ret must be 1-D arrays of equal length")
    if alignment is None:
        alignment = estimate_alignment(x, y, max_lag=max_lag)
    xa, d_used = aligned_send(x, alignment, align_polarity=align_polarity, ret=y)
    delta = y - xa
    boosted = delta * db_to_lin(float(inspection_gain_db))
    monitor = brickwall(boosted, fs, ceiling_dbfs=ceiling_dbfs, release_ms=release_ms)
    return DiffResult(delta=delta, monitor=monitor, alignment=alignment, delay_used=d_used)
