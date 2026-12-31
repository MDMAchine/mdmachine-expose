"""Command-line entrypoint for the slice 12 Phase 2 fixture generator.

    python -m expose_ref.fixtures_cli OUTDIR
        [--names trim,delay,invert,tanh] [--seed N] [--fs HZ]
        [--seconds S] [--rms LIN]

Writes, for each named fixture, OUTDIR/<name>_send.wav and
OUTDIR/<name>_return.wav (mono, 24-bit PCM), plus OUTDIR/manifest.json, so
the other entrypoints (match_cli, loudness_cli, diff_cli, abx_cli) can be
driven on known chains from files. The chains and the method are in
fixtures.py; same arguments give bit-identical files.

--rms defaults to 0.1 (about -20 dBFS), not the in-memory 0.25: at 0.25 the
Gaussian Send peaks pass full scale and a WAV would clip. Any fixture whose
Send or Return would reach full scale is refused (exit 2) rather than
clipped, and nothing is written.

Prints one JSON object on stdout (also saved as manifest.json):
    {"outdir": .., "seed": .., "sample_rate": .., "frames": .., "rms": ..,
     "fixtures": [{"name": .., "send": .., "return": .., "params": {..},
                   "send_rms_dbfs": .., "send_peak_dbfs": ..,
                   "return_rms_dbfs": .., "return_peak_dbfs": ..}, ..]}
File names in the manifest are relative to OUTDIR.

Exit codes: 0 ok, 2 bad input (unknown fixture name, non-positive fs,
seconds or rms, a level that would clip, OUTDIR not writable).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

from .abx_cli import _write_wav24
from .fixtures import FIXTURE_NAMES, make_fixture

DEFAULT_WAV_RMS = 0.1
FULL_SCALE = 1.0 - 2.0 ** -23  # largest positive 24-bit code


def _db(v):
    return 20.0 * math.log10(v) if v > 0.0 else float("-inf")


def run(a):
    names = [s.strip() for s in a.names.split(",") if s.strip()]
    if not names:
        raise ValueError("no fixture names given")
    for nm in names:
        if nm not in FIXTURE_NAMES:
            raise ValueError(f"unknown fixture {nm!r}; expected one of {', '.join(FIXTURE_NAMES)}")
    if a.fs <= 0 or a.seconds <= 0.0 or a.rms <= 0.0:
        raise ValueError("fs, seconds and rms must be positive")

    # Build and check everything before touching the disk.
    fixtures = [make_fixture(nm, seed=a.seed, fs=a.fs, seconds=a.seconds, rms=a.rms) for nm in names]
    for f in fixtures:
        pk = max(float(np.max(np.abs(f.send))), float(np.max(np.abs(f.ret))))
        if pk >= FULL_SCALE:
            raise ValueError(f"fixture {f.name!r} peaks at {_db(pk):+.2f} dBFS at rms {a.rms}: "
                             "it would clip in 24-bit PCM; lower --rms")

    os.makedirs(a.outdir, exist_ok=True)
    rows = []
    for f in fixtures:
        send_name, ret_name = f"{f.name}_send.wav", f"{f.name}_return.wav"
        _write_wav24(os.path.join(a.outdir, send_name), f.send[:, None], f.fs)
        _write_wav24(os.path.join(a.outdir, ret_name), f.ret[:, None], f.fs)
        rows.append({
            "name": f.name, "send": send_name, "return": ret_name, "params": f.params,
            "send_rms_dbfs": _db(float(np.sqrt(np.mean(f.send ** 2)))),
            "send_peak_dbfs": _db(float(np.max(np.abs(f.send)))),
            "return_rms_dbfs": _db(float(np.sqrt(np.mean(f.ret ** 2)))),
            "return_peak_dbfs": _db(float(np.max(np.abs(f.ret)))),
        })
    out = {"outdir": str(a.outdir), "seed": int(a.seed), "sample_rate": int(a.fs),
           "frames": int(len(fixtures[0].send)), "rms": float(a.rms), "fixtures": rows}
    with open(os.path.join(a.outdir, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.fixtures_cli",
                                 description="Write the Phase 2 Send/Return fixture pairs as 24-bit WAVs.")
    ap.add_argument("outdir")
    ap.add_argument("--names", default=",".join(FIXTURE_NAMES),
                    help="comma-separated fixture names (default: all four)")
    ap.add_argument("--seed", type=int, default=1215)
    ap.add_argument("--fs", type=int, default=48000, help="sample rate, Hz")
    ap.add_argument("--seconds", type=float, default=3.5)
    ap.add_argument("--rms", type=float, default=DEFAULT_WAV_RMS,
                    help="Send RMS, linear full scale (default 0.1, about -20 dBFS)")
    a = ap.parse_args(argv)
    try:
        out = run(a)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
