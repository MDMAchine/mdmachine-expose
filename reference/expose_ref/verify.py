"""VERIFY sweeps reference model (slice 13).

Two measurements, kept deliberately separate:

* THD (harmonic distortion): a stepped 1 kHz sine is pushed through the
  device; for every step the true harmonics 2 to 10 that lie below Nyquist are
  measured at their own frequencies and summed in power,
  THD = sqrt(sum_{h=2..10} P_h) / sqrt(P_1), reported as a ratio, in percent
  (100 * ratio) and in dB (20 * log10(ratio)).

* Inharmonic foldback floor (aliasing): a high probe tone (16.5 kHz and
  19.1 kHz) has no in-band harmonics at 44.1 kHz or 48 kHz, so anything the
  device adds below Nyquist that is not DC, the probe itself, or a true
  harmonic is inharmonic. Distortion products k * f0 above Nyquist that were
  generated without oversampling fold back to
  f_alias = |((k * f0 + fs / 2) mod fs) - fs / 2|.
  The floor is reported in dBFS (AES17 convention: a full-scale sine reads
  0 dBFS) as the total inharmonic power and as the single largest component.

A 1 kHz tone at 48 kHz cannot separate the two (48 kHz is a multiple of
1 kHz, so every alias lands on a harmonic bin); that is why the foldback floor
comes from the high probes and THD from the 1 kHz steps.

Method (textbook spectral analysis only):

* Coherent sampling: every analysis window is exactly fs samples (1 s), so
  every integer-Hz frequency sits on a DFT bin (1 Hz resolution). Probe and
  step frequencies are integer Hz.
* Window: 4-term Blackman-Harris (Harris, "On the Use of Windows for Harmonic
  Analysis with the Discrete Fourier Transform", Proc. IEEE 66(1), 1978),
  periodic form, so a coherent tone occupies exactly bins k-3 .. k+3.
* Component power: sum of |X|^2 over +-`half_width` bins, normalised by the
  window energy so a sine of peak amplitude A reads mean square A^2 / 2
  (Parseval). Level in dBFS = 10 * log10(P / 0.5).
* Each step / probe starts with a settle segment (and ends with a tail) that
  is not analysed, so systems with memory, or with resampling filters, are
  measured in steady state.

`oversampled(process, factor)` is a reference oversampling wrapper (polyphase
resampling, Kaiser-windowed FIR, scipy `resample_poly`) used to show that the
same nonlinearity run at a higher internal rate leaves far less foldback.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.signal import firwin, resample_poly

THD_FREQ_HZ = 1000
PROBE_FREQS_HZ = (16500, 19100)
PROBE_RATES_HZ = (44100, 48000)
DEFAULT_STEP_LEVELS_DBFS = (-40.0, -30.0, -20.0, -12.0, -6.0, -3.0, -1.0)
HARMONICS = tuple(range(2, 11))  # 2 .. 10
HALF_WIDTH = 6  # bins summed either side of a component (BH4 main lobe is +-4)

# Periodic 4-term Blackman-Harris coefficients (Harris 1978, -92 dB sidelobes).
_BH4 = (0.35875, 0.48829, 0.14128, 0.01168)

Process = Callable[[np.ndarray], np.ndarray]


def bh4_window(n: int) -> np.ndarray:
    """Periodic 4-term Blackman-Harris window of length n."""
    t = 2.0 * np.pi * np.arange(n) / n
    a0, a1, a2, a3 = _BH4
    return a0 - a1 * np.cos(t) + a2 * np.cos(2 * t) - a3 * np.cos(3 * t)


def db_to_amp(db: float) -> float:
    return 10.0 ** (db / 20.0)


def fold_hz(f: float, fs: float) -> float:
    """Frequency at which a component at f appears after sampling at fs."""
    r = math.fmod(f, fs)
    if r < 0:
        r += fs
    return fs - r if r > fs / 2.0 else r


def predicted_alias_hz(f0: float, fs: float, orders: Sequence[int]) -> list[tuple[int, float]]:
    """(order, folded frequency) for every order k with k * f0 above Nyquist."""
    return [(k, fold_hz(k * f0, fs)) for k in orders if k * f0 > fs / 2.0]


@dataclass
class Spectrum:
    fs: int
    n: int
    power: np.ndarray  # per-bin mean-square contribution (sums to signal power)

    def band_ms(self, f_hz: float, half_width: int = HALF_WIDTH) -> float:
        """Mean-square power of the component at f_hz (sum over +-half_width bins)."""
        k = int(round(f_hz * self.n / self.fs))
        lo = max(0, k - half_width)
        hi = min(len(self.power) - 1, k + half_width)
        return float(np.sum(self.power[lo:hi + 1]))


def spectrum(x: np.ndarray, fs: int) -> Spectrum:
    """One-sided windowed power spectrum normalised so a sine of peak A sums to A^2 / 2."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    w = bh4_window(n)
    X = np.fft.rfft(x * w)
    p = np.abs(X) ** 2 / (n * np.sum(w * w))
    p[1:] *= 2.0
    if n % 2 == 0:
        p[-1] /= 2.0
    return Spectrum(fs=fs, n=n, power=p)


def ms_to_dbfs(ms: float) -> float:
    return 10.0 * math.log10(ms / 0.5) if ms > 0 else -math.inf


@dataclass
class ThdResult:
    f0: float
    fundamental_dbfs: float
    harmonic_db: dict  # order -> level dB re fundamental (only orders below Nyquist)
    thd_ratio: float | None
    thd_pct: float | None
    thd_db: float | None


def measure_thd(x: np.ndarray, fs: int, f0: float, harmonics: Sequence[int] = HARMONICS) -> ThdResult:
    """THD of one coherent window: true harmonics 2..10 below Nyquist only."""
    sp = spectrum(x, fs)
    p1 = sp.band_ms(f0)
    nyq = fs / 2.0
    in_band = [h for h in harmonics if h * f0 < nyq - HALF_WIDTH * fs / sp.n]
    ph = {h: sp.band_ms(h * f0) for h in in_band}
    harmonic_db = {h: (10.0 * math.log10(ph[h] / p1) if ph[h] > 0 else -math.inf) for h in in_band}
    if not in_band:
        ratio = pct = db = None
    else:
        ratio = math.sqrt(sum(ph.values()) / p1)
        pct = 100.0 * ratio
        db = 20.0 * math.log10(ratio) if ratio > 0 else -math.inf
    return ThdResult(f0=f0, fundamental_dbfs=ms_to_dbfs(p1), harmonic_db=harmonic_db,
                     thd_ratio=ratio, thd_pct=pct, thd_db=db)


@dataclass
class FoldbackResult:
    f0: float
    fs: int
    fundamental_dbfs: float
    thd: ThdResult
    floor_total_dbfs: float
    floor_peak_dbfs: float
    floor_peak_hz: float
    alias_dbfs: dict = field(default_factory=dict)  # order -> (folded Hz, level dBFS)


def measure_foldback(x: np.ndarray, fs: int, f0: float, alias_orders: Sequence[int] = range(2, 16)) -> FoldbackResult:
    """Inharmonic floor: everything except DC, the probe and all of its true harmonics below Nyquist."""
    sp = spectrum(x, fs)
    thd = measure_thd(x, fs, f0)
    bin_hz = fs / sp.n
    mask = np.ones(len(sp.power), dtype=bool)

    def _exclude(f_hz: float) -> None:
        k = int(round(f_hz / bin_hz))
        mask[max(0, k - HALF_WIDTH):min(len(mask), k + HALF_WIDTH + 1)] = False

    _exclude(0.0)
    _exclude(f0)
    h = 2
    while h * f0 < fs / 2.0:  # every true in-band harmonic, not just 2..10
        _exclude(h * f0)
        h += 1
    rest = np.where(mask, sp.power, 0.0)
    total = float(np.sum(rest))
    kpk = int(np.argmax(rest))  # strongest inharmonic bin, then its +-HALF_WIDTH band
    peak = float(np.sum(rest[max(0, kpk - HALF_WIDTH):kpk + HALF_WIDTH + 1]))
    aliases = {k: (fa, ms_to_dbfs(sp.band_ms(fa))) for k, fa in predicted_alias_hz(f0, fs, alias_orders)}
    return FoldbackResult(f0=f0, fs=fs, fundamental_dbfs=ms_to_dbfs(sp.band_ms(f0)), thd=thd,
                          floor_total_dbfs=ms_to_dbfs(total), floor_peak_dbfs=ms_to_dbfs(peak),
                          floor_peak_hz=kpk * bin_hz, alias_dbfs=aliases)


def stepped_sine(fs: int, f0: float = THD_FREQ_HZ, levels_dbfs: Sequence[float] = DEFAULT_STEP_LEVELS_DBFS,
                 settle: int | None = None) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Phase-continuous sine whose level steps through `levels_dbfs`.

    Each step is `settle` samples (default fs / 10) followed by an fs-sample
    analysis window. Returns the signal and the (start, stop) analysis window of
    every step.
    """
    settle = fs // 10 if settle is None else settle
    step = settle + fs
    n = step * len(levels_dbfs)
    t = np.arange(n) / fs
    env = np.repeat([db_to_amp(l) for l in levels_dbfs], step)
    windows = [(i * step + settle, i * step + settle + fs) for i in range(len(levels_dbfs))]
    return env * np.sin(2.0 * np.pi * f0 * t), windows


def thd_sweep(process: Process, fs: int = 48000, f0: float = THD_FREQ_HZ,
              levels_dbfs: Sequence[float] = DEFAULT_STEP_LEVELS_DBFS) -> list[tuple[float, ThdResult]]:
    """Run the stepped sine through `process`; THD per step as (input dBFS, result)."""
    x, windows = stepped_sine(fs, f0, levels_dbfs)
    y = np.asarray(process(x), dtype=np.float64)
    return [(lvl, measure_thd(y[a:b], fs, f0)) for lvl, (a, b) in zip(levels_dbfs, windows)]


def foldback_probe(process: Process, fs: int, f0: float, level_dbfs: float = -1.0) -> FoldbackResult:
    """Single probe tone: fs / 10 settle, fs analysed, fs / 10 tail."""
    pad = fs // 10
    n = pad + fs + pad
    x = db_to_amp(level_dbfs) * np.sin(2.0 * np.pi * f0 * np.arange(n) / fs)
    y = np.asarray(process(x), dtype=np.float64)
    return measure_foldback(y[pad:pad + fs], fs, f0)


def verify_report(process: Process, levels_dbfs: Sequence[float] = DEFAULT_STEP_LEVELS_DBFS,
                  probe_level_dbfs: float = -1.0) -> dict:
    """THD sweep at 48 kHz plus 16.5 / 19.1 kHz probes at 44.1 / 48 kHz, as plain numbers."""
    steps = [{"input_dbfs": lvl, "thd_pct": r.thd_pct, "thd_db": r.thd_db}
             for lvl, r in thd_sweep(process, 48000, THD_FREQ_HZ, levels_dbfs)]
    probes = []
    for fs in PROBE_RATES_HZ:
        for f0 in PROBE_FREQS_HZ:
            r = foldback_probe(process, fs, f0, probe_level_dbfs)
            probes.append({"fs": fs, "f0": f0, "floor_total_dbfs": r.floor_total_dbfs,
                           "floor_peak_dbfs": r.floor_peak_dbfs, "floor_peak_hz": r.floor_peak_hz})
    return {"thd_steps": steps, "foldback_probes": probes}


def oversampled(process: Process, factor: int = 8, beta: float = 12.0, taps_per_phase: int = 256,
                cutoff: float = 0.93) -> Process:
    """Run a memoryless `process` at factor x the rate (polyphase up, process, down).

    Interpolation and decimation share one Kaiser-windowed sinc FIR with its
    cutoff at `cutoff` x the original Nyquist, long enough (taps_per_phase per
    polyphase branch) that images of a 19.1 kHz probe at 44.1 kHz are gone
    before the nonlinearity sees them.
    """
    h = firwin(taps_per_phase * factor + 1, cutoff / factor, window=("kaiser", beta))

    def run(x: np.ndarray) -> np.ndarray:
        up = resample_poly(x, factor, 1, window=h)
        return resample_poly(process(up), 1, factor, window=h)
    return run
