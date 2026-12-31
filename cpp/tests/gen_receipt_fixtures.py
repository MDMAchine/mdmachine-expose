"""Build Verification Receipt (slice 15, JSON half) fixtures with the Python reference.

    python gen_receipt_fixtures.py --out <dir>

For each case writes ``<case>.send.bin`` / ``<case>.ret.bin`` (float64,
channel-major: all of channel 0 then channel 1) and the Python
``receipt_json`` result as ``<case>.json`` plus a flattened form in
``manifest.txt``:

    case <name> <channels> <frames> <sr> <process>
    leaf <name> <path> <type> <value>

where ``path`` joins dict keys and list indices with '/', ``type`` is
``n`` (null), ``i`` (int), ``f`` (float, repr), ``s`` (string, rest of line).
Leaves come in the dict's insertion order, so equal path lists mean equal
keys in equal order.

Cases (slice 12 fixtures, seed 1215, 48 kHz, 3.5 s):
* ``trim``   +0.75 dB, process = the same trim (VERIFY measured, linear)
* ``delay``  13.4 samples, recorded pair (VERIFY not_measured)
* ``invert`` polarity flip, recorded pair
* ``tanh``   tanh(2 x) / 2, process = the same waveshaper (VERIFY measured)
* ``lp_stereo`` stereo: ch0 = trim pair, Send and Return brick-wall low-passed at
  0.08 fs (upper octave bands unmeasured -> null deltas), ch1 = inverted Return
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref import fixtures as F  # noqa: E402
from expose_ref.receipt import receipt_json  # noqa: E402

TRIM_GAIN = 10.0 ** (F.TRIM_DB / 20.0)
PROCESSES = {
    "trim": lambda x: np.asarray(x, dtype=np.float64) * TRIM_GAIN,
    "tanh": lambda x: np.tanh(F.TANH_DRIVE * np.asarray(x, dtype=np.float64)) / F.TANH_DRIVE,
}


def _lowpass(y, frac):
    spec = np.fft.rfft(y)
    k = np.arange(len(spec))
    spec[k > frac * len(y)] = 0.0
    return np.fft.irfft(spec, len(y))


def _flatten(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{path}/{k}" if path else k, out)
    elif isinstance(obj, list):
        if not obj:
            out.append((path, "a", "[]"))
        for i, v in enumerate(obj):
            _flatten(v, f"{path}/{i}", out)
    elif obj is None:
        out.append((path, "n", "null"))
    elif isinstance(obj, bool):
        raise TypeError(f"bool at {path}")
    elif isinstance(obj, int):
        out.append((path, "i", str(obj)))
    elif isinstance(obj, float):
        out.append((path, "f", repr(obj)))
    elif isinstance(obj, str):
        out.append((path, "s", obj))
    else:
        raise TypeError(f"unexpected {type(obj)} at {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    suite = F.make_suite()
    fs = suite["trim"].fs
    cases = []
    for nm in F.FIXTURE_NAMES:
        fx = suite[nm]
        cases.append((nm, np.asarray(fx.send)[:, None], np.asarray(fx.ret)[:, None], PROCESSES.get(nm)))
    x = np.asarray(suite["trim"].send)
    lp_x = _lowpass(x, 0.08)
    lp = _lowpass(np.asarray(suite["trim"].ret), 0.08)
    cases.append(("lp_stereo", np.stack([lp_x, x], axis=1),
                  np.stack([lp, np.asarray(suite["invert"].ret)], axis=1), None))

    lines = []
    for nm, send, ret, proc in cases:
        rec = receipt_json(send if send.shape[1] > 1 else send[:, 0],
                           ret if ret.shape[1] > 1 else ret[:, 0], fs, f"fixture {nm}", process=proc)
        text = json.dumps(rec, indent=2, allow_nan=False)
        with open(os.path.join(a.out, f"{nm}.json"), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        np.ascontiguousarray(send.T).astype("<f8").tofile(os.path.join(a.out, f"{nm}.send.bin"))
        np.ascontiguousarray(ret.T).astype("<f8").tofile(os.path.join(a.out, f"{nm}.ret.bin"))
        lines.append(f"case {nm} {send.shape[1]} {send.shape[0]} {fs} {'none' if proc is None else nm}")
        leaves = []
        _flatten(rec, "", leaves)
        for p, t, v in leaves:
            lines.append(f"leaf {nm} {p} {t} {v}")
    with open(os.path.join(a.out, "manifest.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {len(cases)} cases, {len(lines)} manifest lines to {a.out}")


if __name__ == "__main__":
    main()
