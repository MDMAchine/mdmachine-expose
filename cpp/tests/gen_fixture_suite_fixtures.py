"""Build the slice 12 fixture-suite manifest for cpp/tests/test_fixture_suite.cpp.

    python gen_fixture_suite_fixtures.py --out <dir> [--seed N]

For each Phase 2 fixture (``expose_ref.fixtures.make_suite``: +0.75 dB trim,
13.4 sample delay, inverted polarity, tanh waveshaper; mono, 48 kHz, 3.5 s,
seed 1215 unless --seed is given) this writes, as little-endian float64:

- ``<name>_normals.f64``: the exact numpy draws behind the fixture
  (``standard_normal(nb)`` real parts, then imaginary parts), so the C++
  ``makeFixtureFromNormals`` runs the same pipeline on the same numbers;
- ``<name>_send.f64`` / ``<name>_ret.f64``: the Python arrays it must match.

``manifest.txt`` holds ``fixture <name> <n> <nb>`` and ``ref <name> <key>
<value>`` lines with the Python reference numbers: MATCH alignment
(``estimate_alignment``), BS.1770 integrated loudness of Send and Return,
DIFFERENCE delta RMS over the window [4800, n - 4800), and the 4-way residual
(channel 0 of ``residual_report``).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref.diff import difference, rms_dbfs  # noqa: E402
from expose_ref.fixtures import FIXTURE_NAMES, PAD, make_fixture  # noqa: E402
from expose_ref.loudness import integrated_loudness  # noqa: E402
from expose_ref.match import estimate_alignment  # noqa: E402
from expose_ref.residual import residual_report  # noqa: E402

SEED = 1215
EDGE = 4800  # DIFFERENCE window guard, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = []
    for name in FIXTURE_NAMES:
        fx = make_fixture(name, seed=args.seed)
        n = len(fx.send)
        total = n + 2 * PAD
        nb = total // 2 + 1
        rng = np.random.default_rng(args.seed)
        re = rng.standard_normal(nb)
        im = rng.standard_normal(nb)
        np.concatenate([re, im]).astype("<f8").tofile(os.path.join(args.out, f"{name}_normals.f64"))
        fx.send.astype("<f8").tofile(os.path.join(args.out, f"{name}_send.f64"))
        fx.ret.astype("<f8").tofile(os.path.join(args.out, f"{name}_ret.f64"))
        lines.append(f"fixture {name} {n} {nb}")

        al = estimate_alignment(fx.send, fx.ret)
        dr = difference(fx.send, fx.ret, fx.fs)
        rep = residual_report(fx.send, fx.ret, fx.fs)
        ch = rep.channels[0]
        refs = {
            "cal_delay": al.delay_samples,
            "cal_polarity": al.polarity,
            "lufs_send": integrated_loudness(fx.send, fx.fs),
            "lufs_ret": integrated_loudness(fx.ret, fx.fs),
            "delta_rms_dbfs": rms_dbfs(dr.delta[EDGE:n - EDGE]),
            "res_gain_db": ch.gain_db,
            "res_ls_gain_db": ch.ls_gain_db,
            "res_corr": ch.correlation,
            "res_nl_rel_db": ch.nonlinear_rel_db,
        }
        for k, v in refs.items():
            lines.append(f"ref {name} {k} {float(v):.17g}")
    with open(os.path.join(args.out, "manifest.txt"), "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
