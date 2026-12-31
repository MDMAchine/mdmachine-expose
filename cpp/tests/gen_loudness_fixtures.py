"""Build slice 8 loudness fixtures for cpp/tests/test_loudness.cpp from the Python reference.

    python gen_loudness_fixtures.py --out <dir>

Writes three seeded Send / Return pairs as raw little-endian float64, planar
(channel 0 samples, then channel 1, ...): ``<name>_send.f64`` and
``<name>_ret.f64``. ``manifest.txt`` holds one line per pair:

    name fs channels samples win_start win_len weights(comma) L_send L_ret trim_db

where the loudness values come from ``expose_ref.loudness.integrated_loudness``
over [win_start, win_start + win_len) samples and ``trim_db`` from
``measure_static_trim``, all on the exact samples written. It also writes
``coeffs.txt``: the reference K-weighting coefficients at 44.1 / 48 / 96 kHz.

Pairs (each window has blocks removed by the gates, so gating errors show):
* n48: 48 kHz stereo, 1st-order low-passed noise alternating -20 / -38 dBFS
  every 0.7 s; Return = 0.7 x Send through a gentle tilt plus -70 dBFS noise.
* n44: 44.1 kHz stereo, noise bursts with digital-silence gaps (absolute gate);
  Return = Send x 1.3 delayed 37 samples. 3.0 s window.
* m96: 96 kHz 5.0 (L R C Ls Rs, surround weight 1.41), tones plus noise with
  slow AM and a -45 dBFS stretch; Return gains differ per channel. 5.0 s window.
"""
import argparse
import os
import sys

import numpy as np
from scipy.signal import lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref.loudness import (  # noqa: E402
    integrated_loudness,
    k_weighting_coeffs,
    measure_static_trim,
)


def _db(d):
    return 10.0 ** (d / 20.0)


def _pair_n48(rng):
    fs, n = 48000, int(6.0 * 48000)
    x = lfilter([0.3], [1.0, -0.7], rng.standard_normal((2, n)), axis=1)
    x /= np.sqrt(np.mean(x * x))
    seg = int(0.7 * fs)
    env = np.where((np.arange(n) // seg) % 2 == 0, _db(-20.0), _db(-38.0))
    send = x * env
    tilt = lfilter([0.8, 0.15], [1.0, -0.05], send, axis=1)
    ret = 0.7 * tilt + _db(-70.0) * rng.standard_normal((2, n))
    return "n48", fs, send, ret, int(1.0 * fs), int(4.0 * fs), [1.0, 1.0]


def _pair_n44(rng):
    fs, n = 44100, int(5.0 * 44100)
    x = rng.standard_normal((2, n)) * _db(-18.0)
    t = np.arange(n) / fs
    gate = ((t % 1.6) < 0.9).astype(float)  # 0.9 s on, 0.7 s digital silence
    send = x * gate
    ret = np.zeros_like(send)
    ret[:, 37:] = 1.3 * send[:, :-37]
    return "n44", fs, send, ret, int(0.5 * fs), int(3.0 * fs), [1.0, 1.0]


def _pair_m96(rng):
    fs, n = 96000, int(6.0 * 96000)
    t = np.arange(n) / fs
    freqs = [220.0, 1000.0, 3150.0, 60.0, 8000.0]
    levels = [-24.0, -26.0, -22.0, -30.0, -31.0]
    chans = []
    for f, lv in zip(freqs, levels):
        tone = np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        noise = 0.5 * rng.standard_normal(n)
        am = 1.0 + 0.5 * np.sin(2 * np.pi * 0.37 * t + rng.uniform(0, 2 * np.pi))
        chans.append(_db(lv) * am * (tone + noise))
    send = np.stack(chans)
    quiet = (t >= 2.5) & (t < 3.3)
    send[:, quiet] *= _db(-21.0)  # about -45 dBFS: dropped by the relative gate
    g = np.array([_db(-1.2), _db(-0.4), _db(2.1), _db(-3.0), _db(0.6)])[:, None]
    ret = send * g
    return "m96", fs, send, ret, int(0.25 * fs), int(5.0 * fs), [1.0, 1.0, 1.0, 1.41, 1.41]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []
    for seed, maker in ((1, _pair_n48), (2, _pair_n44), (3, _pair_m96)):
        name, fs, send, ret, w0, wl, wts = maker(np.random.default_rng(seed))
        send = np.ascontiguousarray(send, dtype="<f8")
        ret = np.ascontiguousarray(ret, dtype="<f8")
        send.tofile(os.path.join(args.out, f"{name}_send.f64"))
        ret.tofile(os.path.join(args.out, f"{name}_ret.f64"))
        s0, s1 = w0 / fs, (w0 + wl) / fs
        ls = integrated_loudness(send, fs, s0, s1, wts)
        lr = integrated_loudness(ret, fs, s0, s1, wts)
        trim = measure_static_trim(send, ret, fs, s0, wl / fs, wts)
        lines.append(
            f"{name} {fs} {send.shape[0]} {send.shape[1]} {w0} {wl} "
            f"{','.join(repr(w) for w in wts)} {ls!r} {lr!r} {trim!r}"
        )
        print(f"{name}: fs {fs} ch {send.shape[0]} L_send {ls:.4f} L_ret {lr:.4f} trim {trim:+.2f} dB")
    with open(os.path.join(args.out, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "coeffs.txt"), "w") as f:
        for fs in (44100, 48000, 96000):
            (sb, sa), (hb, ha) = k_weighting_coeffs(fs)
            vals = list(sb) + list(sa[1:]) + list(hb) + list(ha[1:])
            f.write(f"{fs} " + " ".join(repr(float(v)) for v in vals) + "\n")


if __name__ == "__main__":
    main()
