"""4-way residual readout reference model (slice 11).

From an aligned Send / Return pair, report what the chain did, split four ways:

(a) static gain offset (dB): the broadband level change,
(b) linear EQ / tilt curve: smoothed transfer-function magnitude in octave
    bands, with the static gain removed,
(c) stereo / phase correlation: per-channel Send-to-Return correlation at the
    aligned lag (polarity NOT compensated, so an inverted channel reads -1) and
    the left/right correlation of Send and of Return (phase-correlation meter),
(d) nonlinear residual (dBFS): RMS of what is left of the Return after removing
    the best linear fit of the aligned Send.

Method (textbook signal processing only):

1. Alignment per channel from the MATCH reference (`match.estimate_alignment`)
   and the DIFFERENCE reference's integer-or-fractional delay choice
   (`diff.aligned_send`).
2. Transfer function by the H1 estimator H = Sxy / Sxx with Welch averaging
   (Hann window, 50 % overlap), as in Bendat and Piersol, "Random Data:
   Analysis and Measurement Procedures". Octave-band magnitude is the
   Send-power-weighted mean of |H|^2 over the band's bins:
   sum(|Sxy|^2 / Sxx) / sum(Sxx). Bands are exact base-2 octaves centred on
   1 kHz (31.25 Hz to 16 kHz), edges at fc * 2^(+-1/2), cut at Nyquist.
   Bands whose Send power is more than `band_floor_db` below the strongest band
   are not measured (no excitation, no estimate).
3. Static gain (a) = mean over measured octave bands of the band magnitude in
   dB (one weight per octave), so a tilt that is antisymmetric in log
   frequency about the band centre reads 0 dB and a pure trim reads the trim.
   The least-squares broadband gain (MATCH's definition) is reported alongside
   as `ls_gain_db`.
4. EQ curve (b) = band magnitude (dB) - static gain.
5. Nonlinear residual (d): least-squares two-sided FIR fit (taps -P..+P) of the
   aligned Send onto the Return by the covariance method (exact rows, no
   zero padding), i.e. the finite-length Wiener solution (see Haykin,
   "Adaptive Filter Theory"). Residual = Return - fit, measured as RMS dBFS on
   the interior (full scale = 1.0). Anything a +-P tap linear filter cannot
   model counts as residual; raise `fir_half_taps` for chains with long linear
   tails.
6. Correlation (c): zero-lag normalised correlation
   sum(a b) / sqrt(sum(a^2) sum(b^2)) on the interior.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .diff import aligned_send, rms_dbfs
from .match import estimate_alignment

OCTAVE_CENTERS_HZ = tuple(1000.0 * 2.0 ** k for k in range(-5, 5))  # 31.25 .. 16000
DEFAULT_NFFT = 8192
DEFAULT_FIR_HALF_TAPS = 128
DEFAULT_BAND_FLOOR_DB = 60.0


@dataclass
class ChannelResidual:
    delay_samples: float          # delay applied to the Send for this channel
    polarity: int                 # MATCH polarity estimate (+1 / -1)
    gain_db: float                # (a) static gain offset, mean of octave-band dB
    ls_gain_db: float             # least-squares broadband gain (MATCH definition)
    band_db: List[float]          # (b) raw octave-band magnitude, NaN = not measured
    eq_db: List[float]            # (b) band_db - gain_db, NaN = not measured
    correlation: float            # (c) Send vs Return at the aligned lag, polarity kept
    nonlinear_dbfs: float         # (d) RMS of Return - best linear fit, dBFS
    nonlinear_rel_db: float       # (d) same, relative to the Return RMS on the interior


@dataclass
class ResidualReport:
    band_centers_hz: List[float]
    channels: List[ChannelResidual] = field(default_factory=list)
    stereo_correlation_send: Optional[float] = None    # (c) L/R of Send, None if mono
    stereo_correlation_return: Optional[float] = None  # (c) L/R of Return, None if mono


def correlation(a, b):
    """Zero-lag normalised correlation, 0.0 if either signal is silent."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if den > 0 else 0.0


def _welch_cross(x, y, nfft):
    """Welch auto/cross spectra (Hann, 50 % overlap): (Sxx, Sxy) one-sided."""
    hop = nfft // 2
    w = np.hanning(nfft)
    sxx = np.zeros(nfft // 2 + 1)
    sxy = np.zeros(nfft // 2 + 1, dtype=np.complex128)
    count = 0
    for start in range(0, len(x) - nfft + 1, hop):
        X = np.fft.rfft(x[start:start + nfft] * w)
        Y = np.fft.rfft(y[start:start + nfft] * w)
        sxx += (X.conj() * X).real
        sxy += X.conj() * Y
        count += 1
    if count == 0:
        raise ValueError("signal shorter than one analysis frame")
    return sxx / count, sxy / count


def octave_bands(x, y, fs, nfft=DEFAULT_NFFT, band_floor_db=DEFAULT_BAND_FLOOR_DB):
    """Octave-band |H1| in dB of y relative to x; NaN where not measurable."""
    sxx, sxy = _welch_cross(x, y, nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    nyq = fs / 2.0
    powers, mags = [], []
    for fc in OCTAVE_CENTERS_HZ:
        lo, hi = fc * 2.0 ** -0.5, min(fc * 2.0 ** 0.5, nyq)
        sel = (f >= lo) & (f < hi) & (sxx > 0)
        if lo >= nyq or not np.any(sel):
            powers.append(0.0)
            mags.append(np.nan)
            continue
        p = float(np.sum(sxx[sel]))
        h2 = float(np.sum(np.abs(sxy[sel]) ** 2 / sxx[sel])) / p
        powers.append(p)
        mags.append(10.0 * np.log10(h2) if h2 > 0 else np.nan)
    powers = np.asarray(powers)
    mags = np.asarray(mags, dtype=np.float64)
    pmax = powers.max() if len(powers) else 0.0
    if pmax <= 0:
        return mags * np.nan
    weak = powers < pmax * 10.0 ** (-band_floor_db / 10.0)
    mags[weak] = np.nan
    return mags


def linear_fit_residual(x, y, sl, half_taps=DEFAULT_FIR_HALF_TAPS):
    """Return - least-squares two-sided FIR fit of x, on rows `sl` (covariance method).

    Row n uses x[n - k] for k in -half_taps..+half_taps, all real samples, so the
    caller's slice must keep half_taps samples of margin on both sides.
    """
    p = int(half_taps)
    start, stop = sl.start, sl.stop
    if start - p < 0 or stop + p > len(x):
        raise ValueError("slice leaves no room for the FIR taps")
    m = 2 * p + 1
    seg = np.asarray(x[start - p:stop + p], dtype=np.float64)
    target = np.asarray(y[start:stop], dtype=np.float64)
    w = len(target)
    # Design matrix (never formed): row i = seg[i : i + m], i.e. x[n - p .. n + p]
    # for n = start + i; column j = seg[j : j + w].
    # Gram G[j, k] = sum_i seg[i + j] seg[i + k] (exact covariance method):
    # first row by direct correlation, then the shift recursion
    # G[j + 1, k + 1] = G[j, k] + seg[j + w] seg[k + w] - seg[j] seg[k].
    first = np.correlate(seg, seg[:w], mode="valid")  # first[d] = G[0, d]
    gram = np.empty((m, m))
    for d in range(m):
        t = np.arange(m - 1 - d)
        step = seg[w + t] * seg[w + t + d] - seg[t] * seg[t + d]
        diag = first[d] + np.concatenate(([0.0], np.cumsum(step)))
        idx = np.arange(m - d)
        gram[idx, idx + d] = diag
        gram[idx + d, idx] = diag
    rhs = np.correlate(seg, target, mode="valid")     # X^T y
    # lstsq on the small system so a band-limited Send (singular Gram) still
    # gets the minimum-norm least-squares answer.
    h, *_ = np.linalg.lstsq(gram, rhs, rcond=1e-13)
    fit = np.correlate(seg, h, mode="valid")          # X h
    return target - fit


def _channel(x, y, fs, nfft, half_taps, band_floor_db, max_lag):
    al = estimate_alignment(x, y, max_lag=max_lag)
    xa, d_used = aligned_send(x, al, align_polarity=True, ret=y)
    x_nopol = xa * float(al.polarity)          # delayed only, polarity as received
    n = len(x)
    margin = int(np.ceil(abs(d_used))) + 256 + half_taps
    if 2 * margin + nfft > n:
        raise ValueError("signal too short for this delay / analysis length")
    sl = slice(margin, n - margin)

    band = octave_bands(xa[sl], y[sl], fs, nfft=nfft, band_floor_db=band_floor_db)
    measured = band[np.isfinite(band)]
    gain = float(np.mean(measured)) if len(measured) else float("nan")
    eq = band - gain

    g_ls = np.dot(y[sl], xa[sl]) / np.dot(xa[sl], xa[sl])
    resid = linear_fit_residual(xa, y, sl, half_taps=half_taps)
    nl = rms_dbfs(resid)
    return ChannelResidual(
        delay_samples=float(d_used),
        polarity=int(al.polarity),
        gain_db=gain,
        ls_gain_db=float(20.0 * np.log10(abs(g_ls))) if g_ls != 0 else float("-inf"),
        band_db=[float(v) for v in band],
        eq_db=[float(v) for v in eq],
        correlation=correlation(x_nopol[sl], y[sl]),
        nonlinear_dbfs=nl,
        nonlinear_rel_db=nl - rms_dbfs(y[sl]),
    ), sl


def residual_report(send, ret, fs, nfft=DEFAULT_NFFT, fir_half_taps=DEFAULT_FIR_HALF_TAPS,
                    band_floor_db=DEFAULT_BAND_FLOOR_DB, max_lag=4800):
    """4-way residual readout. `send` / `ret`: shape (N,) mono or (N, C) channels."""
    x = np.asarray(send, dtype=np.float64)
    y = np.asarray(ret, dtype=np.float64)
    if x.shape != y.shape or x.ndim not in (1, 2):
        raise ValueError("send and ret must be equal-shape (N,) or (N, C) arrays")
    if x.ndim == 1:
        x, y = x[:, None], y[:, None]
    report = ResidualReport(band_centers_hz=list(OCTAVE_CENTERS_HZ))
    slices = []
    for c in range(x.shape[1]):
        ch, sl = _channel(x[:, c], y[:, c], fs, nfft, int(fir_half_taps), band_floor_db, max_lag)
        report.channels.append(ch)
        slices.append(sl)
    if x.shape[1] == 2:
        start = max(s.start for s in slices)
        stop = min(s.stop for s in slices)
        report.stereo_correlation_send = correlation(x[start:stop, 0], x[start:stop, 1])
        report.stereo_correlation_return = correlation(y[start:stop, 0], y[start:stop, 1])
    return report
