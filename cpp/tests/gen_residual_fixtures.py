"""Build 4-way residual (slice 11) fixtures and the Python reference numbers.

    python gen_residual_fixtures.py --out <dir>

Writes the slice 12 Phase 2 fixtures (``expose_ref.fixtures.make_suite``:
+0.75 dB trim, 13.4 sample delay, inverted polarity, tanh waveshaper; mono,
48 kHz, 3.5 s, seed 1215) plus one stereo pair so the L/R correlation is
exercised: Send L = noise A, Send R = 0.6 A + 0.8 B (seed 1216), Return L =
tanh(2 L) / 2, Return R = -(R delayed 13.4 samples); and one low-passed pair
(Send band-limited to 0.08 fs, Return = +0.75 dB trim) so the 8 k and 16 k
octaves have no excitation and must read as unmeasured; and one long-delay
pair (Return = Send delayed 300.4 samples, -3 dB) whose delay is beyond the
+-128 tap FIR, so the residual only nulls if the alignment feeds the fit.

Each case is ``<case>_send.f64`` / ``<case>_ret.f64``: little-endian float64,
channel-interleaved, so the C++ test reads the exact samples Python analysed.
``manifest.txt`` holds one ``case`` line per case, one ``ref`` line per channel
with ``expose_ref.residual.residual_report`` output, and a ``stereo`` line for
two-channel cases. NaN (unmeasured band) is written as ``nan``.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref.fixtures import TANH_DRIVE, band_limited_noise, make_suite  # noqa: E402
from expose_ref.residual import residual_report  # noqa: E402

FS = 48000
SECONDS = 3.5


def _fmt(v):
    v = float(v)
    if np.isnan(v):
        return "nan"
    return repr(v)


def stereo_case(seed=1215, fs=FS, seconds=SECONDS):
    n = int(round(fs * seconds))
    a, _ = band_limited_noise(n, seed)
    b, _ = band_limited_noise(n, seed + 1)
    sl_ = a
    sr = 0.6 * a + 0.8 * b
    # the delayed R comes from the same padded buffers so it has real history
    _, ad = band_limited_noise(n, seed, delay=13.4)
    _, bd = band_limited_noise(n, seed + 1, delay=13.4)
    rl = np.tanh(TANH_DRIVE * sl_) / TANH_DRIVE
    rr = -(0.6 * ad + 0.8 * bd)
    return np.stack([sl_, sr], axis=1), np.stack([rl, rr], axis=1)


def lowpass_case(seed=1217, fs=FS, seconds=SECONDS):
    n = int(round(fs * seconds))
    x, _ = band_limited_noise(n, seed, cutoff=0.08)
    return x, x * 10.0 ** (0.75 / 20.0)


def longdelay_case(seed=1218, fs=FS, seconds=SECONDS):
    n = int(round(fs * seconds))
    x, xd = band_limited_noise(n, seed, delay=300.4)
    return x, xd * 10.0 ** (-3.0 / 20.0)


def write_case(out, name, send, ret, fs, lines):
    send = np.asarray(send, dtype=np.float64)
    ret = np.asarray(ret, dtype=np.float64)
    if send.ndim == 1:
        send, ret = send[:, None], ret[:, None]
    send.astype("<f8").tofile(os.path.join(out, f"{name}_send.f64"))
    ret.astype("<f8").tofile(os.path.join(out, f"{name}_ret.f64"))
    n, c = send.shape
    lines.append(f"case {name} {c} {n} {fs}")
    rep = residual_report(send if c > 1 else send[:, 0], ret if c > 1 else ret[:, 0], fs)
    for i, ch in enumerate(rep.channels):
        vals = [ch.delay_samples, ch.polarity, ch.gain_db, ch.ls_gain_db, ch.correlation,
                ch.nonlinear_dbfs, ch.nonlinear_rel_db] + list(ch.band_db)
        lines.append(f"ref {name} {i} " + " ".join(_fmt(v) for v in vals))
    if c == 2:
        lines.append(f"stereo {name} {_fmt(rep.stereo_correlation_send)} {_fmt(rep.stereo_correlation_return)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    lines = []
    for name, fx in make_suite(fs=FS, seconds=SECONDS).items():
        write_case(args.out, name, fx.send, fx.ret, fx.fs, lines)
    s, r = stereo_case()
    write_case(args.out, "stereo", s, r, FS, lines)
    x, y = lowpass_case()
    write_case(args.out, "lowpass", x, y, FS, lines)
    x, y = longdelay_case()
    write_case(args.out, "longdelay", x, y, FS, lines)
    with open(os.path.join(args.out, "manifest.txt"), "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
