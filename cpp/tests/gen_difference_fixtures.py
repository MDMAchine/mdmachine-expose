"""Build DIFFERENCE (slice 10) fixtures with the Python reference.

    python gen_difference_fixtures.py --out <dir>

Writes raw little-endian float64 files (no header) plus ``manifest.txt``
(``key value`` lines) for ``test_difference run <dir>``:

* ``send.bin``: 2 s at 48 kHz of seeded Gaussian noise, band-limited to
  0.40 fs (FFT brick), -12 dBFS RMS.
* Per trim case, a Return made with a +0.75 dB trim:
  ``trim_d0``: Return = g * Send (no latency, polarity +1);
  ``trim_d13p4_neg``: Return = -g * Send delayed 13.4 samples by the slice 1
  band-limited phase-ramp delay (``expose_ref.match.fractional_delay``).
  For each case the Python reference ``expose_ref.diff.difference`` is run
  with the true alignment at 0 dB and +24 dB inspection gain; the manifest
  records the interior delta RMS (dBFS), the interior +24 dB monitor RMS and
  peak (dBFS), the analytic expectation rms(Send) + 20 log10(g - 1), and the
  sample arrays ``<case>_delta.bin`` / ``<case>_mon24.bin``.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref.diff import difference, peak_dbfs, rms_dbfs  # noqa: E402
from expose_ref.match import Alignment, fractional_delay  # noqa: E402

FS = 48000
N = 2 * FS
EDGE = 2048          # interior = [EDGE, N - EDGE)
TRIM_DB = 0.75
SEND_RMS_DBFS = -12.0
BAND_EDGE = 0.40     # fraction of fs
SEED = 10


def _write(path, x):
    np.asarray(x, dtype="<f8").tofile(path)


def make_send():
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal(N)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(N, d=1.0 / FS)
    spec[f > BAND_EDGE * FS] = 0.0
    x = np.fft.irfft(spec, N)
    x *= 10.0 ** (SEND_RMS_DBFS / 20.0) / np.sqrt(np.mean(x * x))
    return x


def build(out):
    os.makedirs(out, exist_ok=True)
    send = make_send()
    _write(os.path.join(out, "send.bin"), send)
    g = 10.0 ** (TRIM_DB / 20.0)
    sl = slice(EDGE, N - EDGE)
    lines = [f"fs {FS}", f"n {N}", f"edge {EDGE}", f"trim_db {TRIM_DB}",
             f"send_rms_dbfs {rms_dbfs(send[sl]):.9f}"]
    cases = [("trim_d0", 0.0, 1), ("trim_d13p4_neg", 13.4, -1)]
    for name, d, pol in cases:
        ret = pol * g * fractional_delay(send, d)
        _write(os.path.join(out, f"ret_{name}.bin"), ret)
        al = Alignment(delay_samples=d, polarity=pol, gain_db=TRIM_DB)
        r0 = difference(send, ret, FS, inspection_gain_db=0.0, alignment=al)
        r24 = difference(send, ret, FS, inspection_gain_db=24.0, alignment=al)
        _write(os.path.join(out, f"{name}_delta.bin"), r0.delta)
        _write(os.path.join(out, f"{name}_mon24.bin"), r24.monitor)
        expected = rms_dbfs(send[sl]) + 20.0 * np.log10(g - 1.0)
        lines += [
            f"case {name} {d!r} {pol}",
            f"{name}.delay_used {r0.delay_used!r}",
            f"{name}.py_delta_rms_dbfs {rms_dbfs(r0.delta[sl]):.9f}",
            f"{name}.analytic_delta_rms_dbfs {expected:.9f}",
            f"{name}.py_mon24_rms_dbfs {rms_dbfs(r24.monitor[sl]):.9f}",
            f"{name}.py_mon24_peak_dbfs {peak_dbfs(r24.monitor):.9f}",
        ]
    with open(os.path.join(out, "manifest.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    build(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
