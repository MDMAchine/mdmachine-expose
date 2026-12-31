"""Compare a C++ FracDelay output WAV against the slice 1 Python reference delay.

    python frac_delay_ref.py SEND.wav RETURN.wav TOTAL_DELAY [--margin N] [--lagrange ORDER]

Delays SEND by TOTAL_DELAY samples with expose_ref.match.fractional_delay
(ideal band-limited phase-ramp delay), or with --lagrange an order-N Lagrange
FIR built here in numpy (taps centred on the fractional point, the same
placement FracDelay.h documents), crops `margin` samples at both ends
(edge history differs by design: the C++ line starts from silence with a
finite window) and prints JSON: error RMS relative to the reference RMS in dB,
and the largest absolute sample error. Exit 2 on bad input.

Run with PYTHONPATH pointing at the repo's reference/ folder.
"""
import argparse
import json
import sys

import numpy as np

from expose_ref.match import fractional_delay
from expose_ref.match_cli import read_wav


def lagrange_delay(x, delay, order):
    """Order-N Lagrange fractional delay; integer delays are an exact shift."""
    d_int = int(np.floor(delay))
    frac = delay - d_int
    if frac == 0.0:
        h, first = np.array([1.0]), d_int
    else:
        first = d_int - (order - 1) // 2
        m = np.arange(first, first + order + 1, dtype=np.float64)
        h = np.array([np.prod(np.delete(delay - m, j) / np.delete(m[j] - m, j)) for j in range(order + 1)])
    y = np.convolve(x, h)[: len(x)]
    return np.concatenate([np.zeros(first), y[: len(x) - first]])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("send")
    ap.add_argument("ret")
    ap.add_argument("total_delay", type=float)
    ap.add_argument("--margin", type=int, default=2048)
    ap.add_argument("--lagrange", type=int, default=0, help="odd Lagrange order (0 = ideal delay)")
    a = ap.parse_args(argv)
    try:
        x, fs_x = read_wav(a.send)
        y, fs_y = read_wav(a.ret)
        n = min(len(x), len(y))
        if fs_x != fs_y or n <= 2 * a.margin + 64:
            raise ValueError("rate mismatch or too short")
    except (OSError, EOFError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    ref = lagrange_delay(x[:n], a.total_delay, a.lagrange) if a.lagrange else fractional_delay(x[:n], a.total_delay)
    sl = slice(a.margin, n - a.margin)
    err = y[:n][sl] - ref[sl]
    rms_ref = float(np.sqrt(np.mean(ref[sl] ** 2)))
    rms_err = float(np.sqrt(np.mean(err ** 2)))
    err_db = 20.0 * np.log10(rms_err / rms_ref) if rms_err > 0 else -400.0
    print(json.dumps({"err_db": round(float(err_db), 3),
                      "max_abs": float(np.max(np.abs(err))),
                      "frames": int(sl.stop - sl.start)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
