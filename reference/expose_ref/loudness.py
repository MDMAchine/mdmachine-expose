"""Slice 8 reference model: gated loudness and latched static trim.

Implements ITU-R BS.1770-4 (10/2015), Annex 1 and Annex 2, from the published
equations only:

* K-weighting: pre-filter (high-frequency shelf, Annex 1 Table 1) followed by
  the RLB high-pass (Annex 1 Table 2). The standard gives coefficients for
  48 kHz only.
* Mean square per channel over 400 ms gating blocks with 75 % overlap
  (100 ms hop), block loudness l_j = -0.691 + 10 log10(sum_i G_i z_ij).
* Absolute gate at -70 LKFS, then a relative gate 10 LU below the loudness of
  the blocks that passed the absolute gate; integrated loudness is the
  loudness of the blocks that pass both gates.
* Channel weights G_i: 1.0 for L, R, C and 1.41 for Ls, Rs (Annex 1 Table 3).

Other sample rates (re-derivation, no fitted constants):
A second-order section built by the pre-warped bilinear transform from an
analog prototype with normalised variable p = s / w0,

    H(p) = (n0 + n1 p + n2 p^2) / (1 + p / Q + p^2),   K = tan(pi f0 / fs),

has digital coefficients

    A0 = 1 + K/Q + K^2
    b  = [n0 K^2 + n1 K + n2,  2 (n0 K^2 - n2),  n0 K^2 - n1 K + n2] / A0
    a  = [1,  2 (K^2 - 1) / A0,  (1 - K/Q + K^2) / A0].

That map is one-to-one, so each 48 kHz table section is inverted exactly to
(f0, Q, n0, n1, n2) and then transformed again at the target rate. At 48 kHz
this reproduces the table to rounding error; at 44.1 kHz or 96 kHz it keeps the
same analog response (and so the same -0.691 calibration).

Latched static trim: the trim that matches Return loudness to Send loudness
over one user-triggered 3 to 5 s window, quantised to 0.01 dB and then held
fixed. It is never recomputed while audio runs (no gain riding).

EBU Tech 3341 (V4) cases 1 to 6 are the conformance signals synthesised in
tests/test_loudness.py.
"""
from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy.signal import lfilter

ABS_GATE_LUFS = -70.0
REL_GATE_LU = -10.0
BLOCK_S = 0.4
HOP_S = 0.1  # 75 % overlap
OFFSET_DB = -0.691
TRIM_STEP_DB = 0.01
WINDOW_MIN_S = 3.0
WINDOW_MAX_S = 5.0

_TABLE_FS = 48000.0
# ITU-R BS.1770-4, Annex 1, Table 1 (pre-filter, 48 kHz).
_SHELF_B48 = (1.53512485958697, -2.69169618940638, 1.19839281085285)
_SHELF_A48 = (1.0, -1.69065929318241, 0.73248077421585)
# ITU-R BS.1770-4, Annex 1, Table 2 (RLB high-pass, 48 kHz).
_HP_B48 = (1.0, -2.0, 1.0)
_HP_A48 = (1.0, -1.99004745483398, 0.99007225036621)


def _section_to_prototype(b, a, fs):
    """Invert one pre-warped bilinear biquad to (f0, Q, n0, n1, n2)."""
    _, a1, a2 = a
    # With x = K/Q, y = K^2:  a1 (1+x+y) = 2y - 2,  a2 (1+x+y) = 1 - x + y.
    m = np.array([[a1, a1 - 2.0], [a2 + 1.0, a2 - 1.0]])
    x, y = np.linalg.solve(m, np.array([-2.0 - a1, 1.0 - a2]))
    k = math.sqrt(y)
    q = k / x
    big_a0 = 1.0 + x + y
    b0, b1, b2 = b
    n0 = big_a0 * (b0 + b1 + b2) / (4.0 * y)
    n1 = big_a0 * (b0 - b2) / (2.0 * k)
    n2 = big_a0 * (b0 - b1 + b2) / 4.0
    f0 = fs * math.atan(k) / math.pi
    return f0, q, n0, n1, n2


def _prototype_to_section(f0, q, n0, n1, n2, fs):
    k = math.tan(math.pi * f0 / fs)
    y = k * k
    big_a0 = 1.0 + k / q + y
    b = (
        (n0 * y + n1 * k + n2) / big_a0,
        2.0 * (n0 * y - n2) / big_a0,
        (n0 * y - n1 * k + n2) / big_a0,
    )
    a = (1.0, 2.0 * (y - 1.0) / big_a0, (1.0 - k / q + y) / big_a0)
    return b, a


_SHELF_PROTO = _section_to_prototype(_SHELF_B48, _SHELF_A48, _TABLE_FS)
_HP_PROTO = _section_to_prototype(_HP_B48, _HP_A48, _TABLE_FS)


def k_weighting_coeffs(fs):
    """Return ((shelf_b, shelf_a), (hp_b, hp_a)) for sample rate fs."""
    if fs == _TABLE_FS:
        return (_SHELF_B48, _SHELF_A48), (_HP_B48, _HP_A48)
    return (
        _prototype_to_section(*_SHELF_PROTO, fs),
        _prototype_to_section(*_HP_PROTO, fs),
    )


def k_weight(x, fs):
    """Apply K-weighting along the last axis."""
    (sb, sa), (hb, ha) = k_weighting_coeffs(fs)
    return lfilter(hb, ha, lfilter(sb, sa, np.asarray(x, dtype=np.float64), axis=-1), axis=-1)


def _as_channels(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[np.newaxis, :]
    if x.ndim != 2:
        raise ValueError("audio must be (n,) or (channels, n)")
    return x


def block_mean_squares(x, fs, start_s=None, end_s=None):
    """K-weighted mean square per channel per gating block, shape (channels, blocks).

    The filter runs over the whole signal (as it would in a running plugin) and
    the blocks are then taken from the [start_s, end_s) window. Only complete
    blocks count.
    """
    y = k_weight(_as_channels(x), fs)
    n = y.shape[1]
    lo = 0 if start_s is None else int(round(start_s * fs))
    hi = n if end_s is None else int(round(end_s * fs))
    lo, hi = max(0, lo), min(n, hi)
    y = y[:, lo:hi]
    block = int(round(BLOCK_S * fs))
    hop = int(round(HOP_S * fs))
    if y.shape[1] < block:
        return np.zeros((y.shape[0], 0))
    count = (y.shape[1] - block) // hop + 1
    csum = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y * y, axis=1)], axis=1)
    starts = np.arange(count) * hop
    return (csum[:, starts + block] - csum[:, starts]) / block


def _loudness(weighted_power):
    with np.errstate(divide="ignore"):
        return OFFSET_DB + 10.0 * np.log10(weighted_power)


def integrated_loudness(x, fs, start_s=None, end_s=None, channel_weights=None):
    """Gated integrated loudness in LUFS over [start_s, end_s); -inf if nothing passes."""
    z = block_mean_squares(x, fs, start_s, end_s)
    g = np.ones(z.shape[0]) if channel_weights is None else np.asarray(channel_weights, dtype=np.float64)
    if g.shape != (z.shape[0],):
        raise ValueError("one channel weight per channel")
    power = g @ z  # sum_i G_i z_ij, per block
    lj = _loudness(power)
    abs_pass = lj > ABS_GATE_LUFS
    if not np.any(abs_pass):
        return -math.inf
    rel_gate = float(_loudness(np.mean(power[abs_pass]))) + REL_GATE_LU
    both = abs_pass & (lj > rel_gate)
    if not np.any(both):
        return -math.inf
    return float(_loudness(np.mean(power[both])))


def quantize_trim_db(trim_db):
    """Round to 0.01 dB, halves away from zero (decimal, so 0.745 -> 0.75)."""
    d = Decimal(repr(float(trim_db))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return float(d)


def measure_static_trim(send, ret, fs, start_s, length_s, channel_weights=None):
    """Trim in dB (0.01 dB steps) that brings Return to Send loudness over one window."""
    if not WINDOW_MIN_S <= length_s <= WINDOW_MAX_S:
        raise ValueError(f"window must be {WINDOW_MIN_S} to {WINDOW_MAX_S} s, got {length_s}")
    end_s = start_s + length_s
    ls = integrated_loudness(send, fs, start_s, end_s, channel_weights)
    lr = integrated_loudness(ret, fs, start_s, end_s, channel_weights)
    if not (math.isfinite(ls) and math.isfinite(lr)):
        raise ValueError("window is below the absolute gate on Send or Return")
    return quantize_trim_db(ls - lr)


class LatchedTrim:
    """Static trim that changes only on an explicit latch(); apply() never adapts."""

    def __init__(self):
        self.trim_db = 0.0

    def latch(self, trim_db):
        self.trim_db = quantize_trim_db(trim_db)
        return self.trim_db

    @property
    def gain(self):
        return 10.0 ** (self.trim_db / 20.0)

    def apply(self, x):
        return np.asarray(x, dtype=np.float64) * self.gain
