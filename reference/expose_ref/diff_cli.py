"""Command-line entrypoint for the slice 10 DIFFERENCE mode reference model.

    python -m expose_ref.diff_cli SEND.wav RETURN.wav OUT.wav
        [--gain 0|12|24] [--ceiling DBFS] [--release MS]
        [--channel C] [--max-lag N] [--no-polarity]

Writes OUT.wav (24-bit PCM): the monitor signal, delta = Return - aligned
Send, boosted by the inspection gain and brickwalled at the sample-peak
ceiling (default -1 dBFS). Alignment (latency and polarity, from MATCH) is
estimated once on --channel (default 0) and applied to every channel, so all
channels get the same delay. The static gain is not compensated (see diff.py).

Prints one JSON object on stdout:
    {"out": .., "sample_rate": .., "channels": .., "frames": ..,
     "delay_samples": .., "delay_used": .., "polarity": .., "gain_db": ..,
     "inspection_gain_db": .., "ceiling_dbfs": ..,
     "delta_rms_dbfs": .., "delta_peak_dbfs": .., "monitor_peak_dbfs": ..}
delta_* describe the unboosted, unlimited delta over all channels;
monitor_peak_dbfs is the written signal before 24-bit quantisation.

SEND and RETURN must share sample rate and channel count; they are cropped to
their common length. Reads 16, 24 or 32 bit integer PCM.

Exit codes: 0 ok, 2 bad input (unreadable file, sample-rate or channel-count
mismatch, inspection gain not 0/12/24, ceiling above 0 dBFS, bad channel).
"""
import argparse
import json
import sys
import wave

import numpy as np

from .abx_cli import _write_wav24
from .diff import (DEFAULT_CEILING_DBFS, DEFAULT_RELEASE_MS, INSPECTION_GAINS_DB,
                   difference, peak_dbfs, rms_dbfs)
from .match import Alignment, estimate_alignment
from .match_cli import read_wav_frames


def run(a):
    if float(a.gain) not in INSPECTION_GAINS_DB:
        raise ValueError("inspection gain must be one of 0, +12, +24 dB")
    if a.ceiling > 0.0:
        raise ValueError("ceiling must be at or below 0 dBFS")
    x, fs_x = read_wav_frames(a.send)
    y, fs_y = read_wav_frames(a.ret)
    if fs_x != fs_y:
        raise ValueError(f"sample rate mismatch: SEND {fs_x} Hz, RETURN {fs_y} Hz")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"channel count mismatch: SEND {x.shape[1]}, RETURN {y.shape[1]}")
    nch = x.shape[1]
    if not 0 <= a.channel < nch:
        raise ValueError(f"channel {a.channel} out of range (files have {nch})")
    n = min(x.shape[0], y.shape[0])
    x, y = x[:n], y[:n]

    est = estimate_alignment(x[:, a.channel], y[:, a.channel], max_lag=a.max_lag)
    ref = difference(x[:, a.channel], y[:, a.channel], fs_x, inspection_gain_db=a.gain,
                     ceiling_dbfs=a.ceiling, release_ms=a.release,
                     align_polarity=not a.no_polarity, alignment=est)
    # Every channel gets the delay chosen on the analysis channel.
    fixed = Alignment(delay_samples=ref.delay_used, polarity=est.polarity, gain_db=est.gain_db)
    delta = np.empty_like(x)
    monitor = np.empty_like(x)
    for c in range(nch):
        r = ref if c == a.channel else difference(
            x[:, c], y[:, c], fs_x, inspection_gain_db=a.gain, ceiling_dbfs=a.ceiling,
            release_ms=a.release, align_polarity=not a.no_polarity, alignment=fixed)
        delta[:, c] = r.delta
        monitor[:, c] = r.monitor
    _write_wav24(a.out, monitor, fs_x)
    return {"out": str(a.out), "sample_rate": fs_x, "channels": nch, "frames": n,
            "delay_samples": float(est.delay_samples), "delay_used": float(ref.delay_used),
            "polarity": int(est.polarity), "gain_db": float(est.gain_db),
            "inspection_gain_db": float(a.gain), "ceiling_dbfs": float(a.ceiling),
            "delta_rms_dbfs": rms_dbfs(delta), "delta_peak_dbfs": peak_dbfs(delta),
            "monitor_peak_dbfs": peak_dbfs(monitor)}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.diff_cli",
                                 description="DIFFERENCE mode: Return - aligned Send, boosted and brickwalled.")
    ap.add_argument("send")
    ap.add_argument("ret", metavar="return")
    ap.add_argument("out")
    ap.add_argument("--gain", type=float, default=0.0, help="inspection gain, dB: 0, 12 or 24")
    ap.add_argument("--ceiling", type=float, default=DEFAULT_CEILING_DBFS,
                    help="brickwall sample-peak ceiling, dBFS (default -1)")
    ap.add_argument("--release", type=float, default=DEFAULT_RELEASE_MS,
                    help="brickwall release, ms (default 50)")
    ap.add_argument("--channel", type=int, default=0, help="channel the alignment is estimated on")
    ap.add_argument("--max-lag", type=int, default=4800, help="largest lag searched, samples")
    ap.add_argument("--no-polarity", action="store_true", help="do not flip the Send on inverted polarity")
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
