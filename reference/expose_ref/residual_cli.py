"""Command-line entrypoint for the slice 11 4-way residual readout reference.

    python -m expose_ref.residual_cli SEND.wav RETURN.wav [--nfft N]
        [--fir-half-taps P] [--band-floor-db D] [--max-lag N]

Reads two PCM WAV files (16, 24 or 32 bit integer, same sample rate and
channel count), crops them to their common length, runs
`residual.residual_report` on every channel and prints one JSON object on
stdout:

    {"sample_rate": .., "channels": .., "frames": ..,
     "band_centers_hz": [..],
     "stereo_correlation_send": .. | null, "stereo_correlation_return": .. | null,
     "channels_report": [{"delay_samples", "polarity", "gain_db", "ls_gain_db",
                          "band_db", "eq_db", "correlation",
                          "nonlinear_dbfs", "nonlinear_rel_db"}, ..]}

Octave bands that were not measured (no Send excitation) are null in band_db
and eq_db (JSON has no NaN).

Exit codes: 0 ok, 2 bad input (unreadable file, sample-rate or channel-count
mismatch, silent or too-short signal).
"""
import argparse
import json
import math
import sys
import wave
from dataclasses import asdict

from .match_cli import read_wav_frames
from .residual import (DEFAULT_BAND_FLOOR_DB, DEFAULT_FIR_HALF_TAPS, DEFAULT_NFFT,
                       residual_report)


def _clean(v):
    """Replace non-finite floats (NaN = band not measured) with None, recursively."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (list, tuple)):
        return [_clean(e) for e in v]
    if isinstance(v, dict):
        return {k: _clean(e) for k, e in v.items()}
    if hasattr(v, "item"):  # numpy scalar
        return _clean(v.item())
    return v


def run(a):
    x, fs_x = read_wav_frames(a.send)
    y, fs_y = read_wav_frames(a.ret)
    if fs_x != fs_y:
        raise ValueError(f"sample rate mismatch: Send {fs_x} Hz, Return {fs_y} Hz")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"channel count mismatch: Send {x.shape[1]}, Return {y.shape[1]}")
    n = min(x.shape[0], y.shape[0])
    if n < 2 * a.nfft:
        raise ValueError(f"signal too short: {n} frames, need at least {2 * a.nfft}")
    r = residual_report(x[:n], y[:n], fs_x, nfft=a.nfft, fir_half_taps=a.fir_half_taps,
                        band_floor_db=a.band_floor_db, max_lag=a.max_lag)
    return _clean({"sample_rate": fs_x, "channels": x.shape[1], "frames": n,
                   "band_centers_hz": r.band_centers_hz,
                   "stereo_correlation_send": r.stereo_correlation_send,
                   "stereo_correlation_return": r.stereo_correlation_return,
                   "channels_report": [asdict(c) for c in r.channels]})


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="expose_ref.residual_cli",
        description="4-way residual readout: gain, octave EQ curve, correlation, nonlinear residual.")
    ap.add_argument("send")
    ap.add_argument("ret")
    ap.add_argument("--nfft", type=int, default=DEFAULT_NFFT)
    ap.add_argument("--fir-half-taps", type=int, default=DEFAULT_FIR_HALF_TAPS)
    ap.add_argument("--band-floor-db", type=float, default=DEFAULT_BAND_FLOOR_DB)
    ap.add_argument("--max-lag", type=int, default=4800)
    a = ap.parse_args(argv)
    try:
        out = run(a)
    except (OSError, EOFError, wave.Error, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
