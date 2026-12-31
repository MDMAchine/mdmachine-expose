"""Build VERIFY (slice 13) fixtures with the Python reference.

    python gen_verify_fixtures.py --out <dir>

Writes ``manifest.txt`` (``key value`` lines, floats as repr, -inf / nan
spelled out) for ``test_verify <dir>``, from ``expose_ref.verify``:

* For each chain (identity, tanh(2 x), hard clip at +-0.3, naive cubic soft
  clipper 1.5 x - 0.5 x^3 on x clipped to +-1, no oversampling):
  ``thd.<chain>.<i>.{in,fund,pct,db}`` for the 7 default 1 kHz steps at
  48 kHz, and per probe (44.1k / 48k x 16.5k / 19.1k at -1 dBFS)
  ``fb.<chain>.<fs>.<f0>.{fund,total,peak,peak_hz}`` plus
  ``fb.<chain>.<fs>.<f0>.alias.<k> <hz> <dbfs>`` at each predicted fold bin.
* ``stim.48000.*``: the stepped-sine stimulus and its windows, and a probe
  stimulus, written as raw float64 (``stim_steps.bin``, ``stim_probe.bin``)
  so the C++ generator is checked sample by sample.
* ``thd3k.*``: tanh at f0 = 3 kHz / 48 kHz, where only harmonics 2..7 lie
  below the Nyquist guard (checks the in-band harmonic cut).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref import verify as V  # noqa: E402

CHAINS = {
    "identity": lambda x: np.array(x, dtype=np.float64),
    "tanh": lambda x: np.tanh(2.0 * x),
    "hardclip": lambda x: np.clip(x, -0.3, 0.3),
    "cubic": lambda x: (lambda c: 1.5 * c - 0.5 * c ** 3)(np.clip(x, -1.0, 1.0)),
}


def _f(v):
    if v is None:
        return "nan"
    return repr(float(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lines = []
    for name, proc in CHAINS.items():
        for i, (lvl, r) in enumerate(V.thd_sweep(proc, 48000)):
            lines.append(f"thd.{name}.{i} {_f(lvl)} {_f(r.fundamental_dbfs)} {_f(r.thd_pct)} {_f(r.thd_db)}")
        for fs in V.PROBE_RATES_HZ:
            for f0 in V.PROBE_FREQS_HZ:
                r = V.foldback_probe(proc, fs, f0, -1.0)
                key = f"fb.{name}.{fs}.{f0}"
                lines.append(f"{key} {_f(r.fundamental_dbfs)} {_f(r.floor_total_dbfs)} "
                             f"{_f(r.floor_peak_dbfs)} {_f(r.floor_peak_hz)}")
                for k, (hz, db) in sorted(r.alias_dbfs.items()):
                    lines.append(f"{key}.alias.{k} {_f(hz)} {_f(db)}")
    (r3,) = [r for _, r in V.thd_sweep(CHAINS["tanh"], 48000, 3000, (-6.0,))]
    lines.append(f"thd3k {_f(r3.thd_pct)} {_f(r3.thd_db)} {len(r3.harmonic_db)} {max(r3.harmonic_db)}")
    x, wins = V.stepped_sine(48000)
    x.astype("<f8").tofile(os.path.join(a.out, "stim_steps.bin"))
    lines.append("stim.windows " + " ".join(f"{s}:{e}" for s, e in wins))
    p = V.db_to_amp(-1.0) * np.sin(2.0 * np.pi * 19100 * np.arange(44100 + 2 * 4410) / 44100)
    p.astype("<f8").tofile(os.path.join(a.out, "stim_probe.bin"))
    with open(os.path.join(a.out, "manifest.txt"), "w", encoding="ascii") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} manifest lines to {a.out}")


if __name__ == "__main__":
    main()
