"""Build slice 9 ABX fixtures for cpp/tests/test_abx.cpp from the Python reference.

    python gen_abx_fixtures.py --out <dir>

Writes, all from ``expose_ref.abx``:

* ``pvals.txt``: one line per (n, k) for n = 1..30 and k = 0..n:
  ``n k numerator denominator float_hex`` where numerator / denominator is the
  reduced ``binomial_p_value_exact(k, n)`` and float_hex is
  ``binomial_p_value(k, n).hex()``.
* ``order.txt``: ``seed xs`` per seed, xs = the hidden X of 1000 consecutive
  ``AbxSession(seed).new_trial()`` calls (each answered "A") as one A/B string.
* ``log.txt``: ``seed index x guess correct correct_so_far p_hex`` for 60
  trials per seed, where the simulated listener answers X right except on
  every 4th trial and every 7th trial (so the live p-value moves both ways).
* ``xf_<name>_{a,b,y}.f64``: raw little-endian float64 mono signals with
  ``y = crossfade(a, b, start, length)``; ``xfade.txt`` holds
  ``name samples start length`` per case.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref.abx import (  # noqa: E402
    AbxSession,
    binomial_p_value,
    binomial_p_value_exact,
    crossfade,
)

SEEDS = [0, 1, 42, 1215, 2**32 + 7, 2**64 - 1]


def _guess(i, x):
    wrong = (i % 4 == 0) or (i % 7 == 0)
    if wrong:
        return "B" if x == "A" else "A"
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(args.out, "pvals.txt"), "w") as f:
        for n in range(1, 31):
            for k in range(0, n + 1):
                fr = binomial_p_value_exact(k, n)
                f.write(f"{n} {k} {fr.numerator} {fr.denominator} {binomial_p_value(k, n).hex()}\n")

    with open(os.path.join(args.out, "order.txt"), "w") as f:
        for seed in SEEDS:
            s = AbxSession(seed)
            xs = []
            for _ in range(1000):
                xs.append(s.new_trial())
                s.answer("A")
            f.write(f"{seed} {''.join(xs)}\n")

    with open(os.path.join(args.out, "log.txt"), "w") as f:
        for seed in SEEDS:
            s = AbxSession(seed)
            for i in range(1, 61):
                x = s.new_trial()
                e = s.answer(_guess(i, x))
                f.write(f"{seed} {e.index} {e.x} {e.guess} {int(e.correct)} {e.correct_so_far} {e.p_value.hex()}\n")

    rng = np.random.default_rng(91215)
    fs = 48000
    cases = []
    n = 9600
    t = np.arange(n) / fs
    cases.append(("tone_noise", 0.5 * np.sin(2 * np.pi * 1000.0 * t), 0.3 * rng.standard_normal(n), 2000, 2400))
    cases.append(("short", rng.standard_normal(n), rng.standard_normal(n), 4321, 2))
    cases.append(("odd", 0.8 * np.cos(2 * np.pi * 440.0 * t), 0.8 * np.sin(2 * np.pi * 1000.0 * t), 17, 4801))
    with open(os.path.join(args.out, "xfade.txt"), "w") as f:
        for name, a, b, start, length in cases:
            y = crossfade(a, b, start, length)
            for tag, arr in (("a", a), ("b", b), ("y", y)):
                np.asarray(arr, dtype="<f8").tofile(os.path.join(args.out, f"xf_{name}_{tag}.f64"))
            f.write(f"{name} {n} {start} {length}\n")
    print(f"wrote ABX fixtures to {args.out}")


if __name__ == "__main__":
    main()
