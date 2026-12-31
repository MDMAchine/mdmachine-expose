"""Deterministic Phase 2 fixture generator (slice 12).

Builds Send / Return pairs for four known chains so the merged references
(MATCH alignment, BS.1770 trim, DIFFERENCE delta, 4-way residual) can be
checked end to end against closed-form expectations:

- ``trim``   : Return = Send * 10^(+0.75 / 20)            (static +0.75 dB)
- ``delay``  : Return = Send delayed by 13.4 samples      (pure latency)
- ``invert`` : Return = -Send                             (polarity flip)
- ``tanh``   : Return = tanh(drive * Send) / drive        (memoryless waveshaper)

Method (textbook only): the Send is zero-mean Gaussian noise band-limited to
``cutoff`` * fs, synthesised in the frequency domain (independent complex
normal bins, Hermitian by construction via ``irfft``) on a buffer ``PAD``
samples longer than the output at both ends. A fractional delay is an exact
linear phase ramp exp(-j 2 pi k d / N) on that periodic band-limited buffer
(Oppenheim and Schafer, "Discrete-Time Signal Processing", DFT shift theorem).
The chain is applied to the long buffer and both signals are then cropped, so
the cropped Return has real input history and no edge transients.

Everything is a pure function of (name, seed, fs, seconds): same arguments,
bit-identical arrays.
"""
from dataclasses import dataclass, field

import numpy as np

FIXTURE_NAMES = ("trim", "delay", "invert", "tanh")

TRIM_DB = 0.75
DELAY_SAMPLES = 13.4
TANH_DRIVE = 2.0

DEFAULT_FS = 48000
DEFAULT_SECONDS = 3.5
DEFAULT_RMS = 0.25       # Send RMS, linear full scale (about -12 dBFS)
DEFAULT_CUTOFF = 0.45    # band edge as a fraction of fs
PAD = 4096


@dataclass
class Fixture:
    name: str
    send: np.ndarray
    ret: np.ndarray
    fs: int
    params: dict = field(default_factory=dict)


def band_limited_noise(n, seed, rms=DEFAULT_RMS, cutoff=DEFAULT_CUTOFF, delay=0.0, pad=PAD):
    """Seeded band-limited Gaussian noise of length n, optionally delayed by `delay` samples.

    Returns (undelayed, delayed), both cropped from the same padded periodic
    buffer, scaled together so the undelayed crop has exactly `rms`.
    """
    total = int(n) + 2 * int(pad)
    rng = np.random.default_rng(seed)
    nb = total // 2 + 1
    spec = rng.standard_normal(nb) + 1j * rng.standard_normal(nb)
    k = np.arange(nb)
    spec[k > cutoff * total] = 0.0
    spec[0] = 0.0
    if total % 2 == 0:
        spec[-1] = 0.0  # keep the Nyquist bin empty so the phase ramp stays real-valued
    base = np.fft.irfft(spec, total)
    shifted = np.fft.irfft(spec * np.exp(-2j * np.pi * k * float(delay) / total), total)
    sl = slice(pad, pad + int(n))
    x, xd = base[sl], shifted[sl]
    scale = rms / np.sqrt(np.mean(x * x))
    return x * scale, xd * scale


def make_fixture(name, seed=1215, fs=DEFAULT_FS, seconds=DEFAULT_SECONDS, rms=DEFAULT_RMS):
    """Build one named fixture. See module docstring for the chains."""
    if name not in FIXTURE_NAMES:
        raise ValueError(f"unknown fixture {name!r}; expected one of {FIXTURE_NAMES}")
    n = int(round(fs * seconds))
    delay = DELAY_SAMPLES if name == "delay" else 0.0
    x, xd = band_limited_noise(n, seed, rms=rms, delay=delay)
    if name == "trim":
        y = x * 10.0 ** (TRIM_DB / 20.0)
        params = {"trim_db": TRIM_DB}
    elif name == "delay":
        y = xd
        params = {"delay_samples": DELAY_SAMPLES}
    elif name == "invert":
        y = -x
        params = {"polarity": -1}
    else:
        y = np.tanh(TANH_DRIVE * x) / TANH_DRIVE
        params = {"drive": TANH_DRIVE}
    params.update(seed=int(seed), rms=float(rms))
    return Fixture(name=name, send=x, ret=y, fs=int(fs), params=params)


def make_suite(seed=1215, fs=DEFAULT_FS, seconds=DEFAULT_SECONDS):
    """All four fixtures, keyed by name."""
    return {nm: make_fixture(nm, seed=seed, fs=fs, seconds=seconds) for nm in FIXTURE_NAMES}
