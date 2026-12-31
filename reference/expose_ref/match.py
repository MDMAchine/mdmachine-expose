"""MATCH mode reference model: latency, polarity and static gain alignment.

Given the signal leaving `EXPOSE Send` and the signal arriving at `EXPOSE Return`
after a processing chain, estimate:

* delay_samples: integer + fractional latency of Return relative to Send,
* polarity: +1 or -1,
* gain_db: static gain of Return relative to the delayed Send.

Method (textbook signal processing only):

1. Integer lag from the peak of the FFT cross-correlation (largest |value|,
   its sign gives polarity).
2. Fractional lag by maximising the normalised projection of Return onto a
   band-limited (frequency-domain phase ramp) delayed copy of Send, with a
   golden-section search over [L - 1, L + 1].
3. Least-squares gain of Return onto the aligned Send.

This is the golden model the C++ plugins will be tested against.
"""
from dataclasses import dataclass

import numpy as np

_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


@dataclass
class Alignment:
    delay_samples: float  # Return lags Send by this many samples (integer + fraction)
    polarity: int         # +1 or -1
    gain_db: float        # static gain of Return relative to Send


def _next_pow2(n):
    return 1 << int(np.ceil(np.log2(max(int(n), 1))))


def fractional_delay(x, delay):
    """Delay `x` by `delay` samples (may be fractional or negative).

    Band-limited (ideal sinc) delay via a linear phase ramp on a zero-padded FFT.
    Output has the same length as the input; samples with no input history are
    near zero.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    nfft = _next_pow2(2 * n + 2 * int(np.ceil(abs(delay))) + 64)
    k = np.arange(nfft // 2 + 1)
    spec = np.fft.rfft(x, nfft) * np.exp(-2j * np.pi * k * delay / nfft)
    if delay != np.round(delay):
        spec[-1] = 0.0  # Nyquist bin has no well-defined fractional phase
    return np.fft.irfft(spec, nfft)[:n]


def _integer_lag(x, y, max_lag):
    n = len(x)
    nfft = _next_pow2(2 * n)
    c = np.fft.irfft(np.fft.rfft(y, nfft) * np.conj(np.fft.rfft(x, nfft)), nfft)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    vals = np.concatenate([c[: max_lag + 1], c[nfft - max_lag:]])
    i = int(np.argmax(np.abs(vals)))
    return int(lags[i])


def estimate_alignment(send, ret, max_lag=4800):
    """Estimate latency, polarity and static gain of `ret` relative to `send`."""
    x = np.asarray(send, dtype=np.float64)
    y = np.asarray(ret, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("send and ret must be 1-D arrays of equal length")
    n = len(x)
    max_lag = int(min(max_lag, n // 4))
    if n < 64 or not np.any(x) or not np.any(y):
        raise ValueError("signals too short or silent")

    lag = _integer_lag(x, y, max_lag)
    margin = abs(lag) + 128
    if 2 * margin >= n:
        raise ValueError("signal too short for this lag")
    sl = slice(margin, n - margin)
    ys = y[sl]

    def score(d):
        xd = fractional_delay(x, d)[sl]
        den = np.dot(xd, xd)
        return (np.dot(ys, xd) ** 2) / den if den > 0 else 0.0

    lo, hi = lag - 1.0, lag + 1.0
    a = hi - _GOLDEN * (hi - lo)
    b = lo + _GOLDEN * (hi - lo)
    fa, fb = score(a), score(b)
    while hi - lo > 1e-5:
        if fa > fb:
            hi, b, fb = b, a, fa
            a = hi - _GOLDEN * (hi - lo)
            fa = score(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + _GOLDEN * (hi - lo)
            fb = score(b)
    d = 0.5 * (lo + hi)

    xd = fractional_delay(x, d)[sl]
    g = np.dot(ys, xd) / np.dot(xd, xd)
    polarity = 1 if g >= 0 else -1
    return Alignment(delay_samples=float(d), polarity=polarity,
                     gain_db=float(20.0 * np.log10(abs(g))))
