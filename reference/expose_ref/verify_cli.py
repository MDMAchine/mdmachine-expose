"""Command-line entrypoint for the slice 13 VERIFY sweeps reference.

The real VERIFY workflow is play-through: write the stimulus files, run them
through the device under test (plugin, hardware loop, offline render), then
measure what came back. Two subcommands do exactly that:

    python -m expose_ref.verify_cli gen OUTDIR [--levels L ...] [--probe-level D]
    python -m expose_ref.verify_cli measure RETURNDIR [--levels L ...] [--latency N]

`gen` writes 32-bit PCM mono WAVs into OUTDIR:

    thd_stepped_48000.wav            phase-continuous stepped 1 kHz sine at 48 kHz
    probe_<f0>_<fs>.wav              16.5 / 19.1 kHz probes at 44.1 / 48 kHz
    verify_manifest.json             levels, windows and probe settings used

and prints the manifest on stdout. `measure` reads files with the same names
from RETURNDIR (the device's output, latency-compensated or with --latency N
samples to skip), and prints one JSON object:

    {"thd_steps": [{"input_dbfs", "fundamental_dbfs", "thd_pct", "thd_db",
                    "harmonic_db": {"2": .., ..}}, ..],
     "foldback_probes": [{"fs", "f0", "fundamental_dbfs", "thd_pct", "thd_db",
                          "floor_total_dbfs", "floor_peak_dbfs", "floor_peak_hz",
                          "alias_dbfs": {"3": [folded_hz, dbfs], ..}}, ..]}

THD (harmonics 2 to 10 below Nyquist, % and dB) is reported separately from
the inharmonic foldback floor (dBFS). Non-finite values are null.

Exit codes: 0 ok, 2 bad input (missing or unreadable file, wrong sample rate,
signal too short for the analysis windows).
"""
import argparse
import json
import math
import os
import sys
import wave

import numpy as np

from .match_cli import read_wav_frames
from .verify import (DEFAULT_STEP_LEVELS_DBFS, PROBE_FREQS_HZ, PROBE_RATES_HZ, THD_FREQ_HZ,
                     db_to_amp, measure_foldback, measure_thd, stepped_sine)

THD_FS = 48000
MANIFEST = "verify_manifest.json"


def thd_name():
    return f"thd_stepped_{THD_FS}.wav"


def probe_name(f0, fs):
    return f"probe_{int(f0)}_{int(fs)}.wav"


def _clean(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {str(k): _clean(e) for k, e in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(e) for e in v]
    if hasattr(v, "item"):  # numpy scalar
        return _clean(v.item())
    return v


def write_wav32(path, x, fs):
    q = np.clip(np.round(np.asarray(x, dtype=np.float64) * float(1 << 31)),
                -(1 << 31), (1 << 31) - 1).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(4)
        w.setframerate(int(fs))
        w.writeframes(q.tobytes())


def _probe_signal(fs, f0, level_dbfs):
    pad = fs // 10
    n = pad + fs + pad
    return db_to_amp(level_dbfs) * np.sin(2.0 * np.pi * f0 * np.arange(n) / fs), (pad, pad + fs)


def gen(a):
    if any(l > 0.0 for l in a.levels) or a.probe_level > 0.0:
        raise ValueError("levels must be at or below 0 dBFS")
    os.makedirs(a.outdir, exist_ok=True)
    x, windows = stepped_sine(THD_FS, THD_FREQ_HZ, a.levels)
    write_wav32(os.path.join(a.outdir, thd_name()), x, THD_FS)
    probes = []
    for fs in PROBE_RATES_HZ:
        for f0 in PROBE_FREQS_HZ:
            p, win = _probe_signal(fs, f0, a.probe_level)
            write_wav32(os.path.join(a.outdir, probe_name(f0, fs)), p, fs)
            probes.append({"file": probe_name(f0, fs), "fs": fs, "f0": f0, "window": list(win)})
    manifest = {"thd": {"file": thd_name(), "fs": THD_FS, "f0": THD_FREQ_HZ,
                        "levels_dbfs": list(a.levels), "windows": [list(w) for w in windows]},
                "probe_level_dbfs": a.probe_level, "probes": probes}
    with open(os.path.join(a.outdir, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def _read_mono(path, want_fs):
    if not os.path.isfile(path):
        raise ValueError(f"missing return file: {path}")
    frames, fs = read_wav_frames(path)
    if fs != want_fs:
        raise ValueError(f"{path}: sample rate {fs} Hz, expected {want_fs} Hz")
    return frames[:, 0]


def _need(y, stop, path):
    if len(y) < stop:
        raise ValueError(f"{path}: {len(y)} frames, need at least {stop} for the analysis window")


def measure(a):
    lat = a.latency
    tpath = os.path.join(a.retdir, thd_name())
    y = _read_mono(tpath, THD_FS)
    _, windows = stepped_sine(THD_FS, THD_FREQ_HZ, a.levels)
    _need(y, windows[-1][1] + lat, tpath)
    steps = []
    for lvl, (s, e) in zip(a.levels, windows):
        r = measure_thd(y[s + lat:e + lat], THD_FS, THD_FREQ_HZ)
        steps.append({"input_dbfs": lvl, "fundamental_dbfs": r.fundamental_dbfs,
                      "thd_pct": r.thd_pct, "thd_db": r.thd_db, "harmonic_db": r.harmonic_db})
    probes = []
    for fs in PROBE_RATES_HZ:
        for f0 in PROBE_FREQS_HZ:
            ppath = os.path.join(a.retdir, probe_name(f0, fs))
            p = _read_mono(ppath, fs)
            s, e = fs // 10 + lat, fs // 10 + fs + lat
            _need(p, e, ppath)
            r = measure_foldback(p[s:e], fs, f0)
            probes.append({"fs": fs, "f0": f0, "fundamental_dbfs": r.fundamental_dbfs,
                           "thd_pct": r.thd.thd_pct, "thd_db": r.thd.thd_db,
                           "floor_total_dbfs": r.floor_total_dbfs,
                           "floor_peak_dbfs": r.floor_peak_dbfs, "floor_peak_hz": r.floor_peak_hz,
                           "alias_dbfs": {k: list(v) for k, v in r.alias_dbfs.items()}})
    return _clean({"thd_steps": steps, "foldback_probes": probes})


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.verify_cli",
                                 description="VERIFY sweeps: stepped 1 kHz THD and Nyquist foldback probes.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="write stimulus WAVs and a manifest")
    g.add_argument("outdir")
    g.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_STEP_LEVELS_DBFS))
    g.add_argument("--probe-level", type=float, default=-1.0)
    m = sub.add_parser("measure", help="measure the device's returned WAVs")
    m.add_argument("retdir")
    m.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_STEP_LEVELS_DBFS))
    m.add_argument("--latency", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        out = gen(a) if a.cmd == "gen" else measure(a)
    except (OSError, EOFError, wave.Error, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    json.dump(out, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
