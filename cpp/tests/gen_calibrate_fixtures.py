"""Build CALIBRATE (slice 7) fixtures from the C++ burst with the Python reference.

    python gen_calibrate_fixtures.py --burst burst.wav --out <dir>

Reads the burst written by ``test_calibrate write-burst``, pads it (1024 samples
before, 2048 after) into ``send.wav`` and writes one ``ret_<case>.wav`` per case:
delay 0, 13, 256 (integer buffer offset), 13.4 and 256.25 samples (band-limited
phase-ramp delay, ``expose_ref.match.fractional_delay``), polarity +1 / -1,
clean or with seeded -60 dBFS RMS white Gaussian noise. All files are mono
32-bit float. ``manifest.txt`` lists, per case, the truth and the slice 1
reference estimate (``expose_ref.match.estimate_alignment``) computed on the
exact float32 samples the C++ test reads.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "reference"))
from expose_ref.match import estimate_alignment, fractional_delay  # noqa: E402

PRE_PAD = 1024
POST_PAD = 2048
NOISE_RMS = 1e-3  # -60 dBFS RMS
DELAYS = (0.0, 13.0, 256.0, 13.4, 256.25)


def _write_f32(path, x, fs):
    data = np.asarray(x, dtype="<f4").tobytes()
    hdr = b"RIFF" + (36 + len(data)).to_bytes(4, "little") + b"WAVE"
    hdr += b"fmt " + (16).to_bytes(4, "little") + (3).to_bytes(2, "little") + (1).to_bytes(2, "little")
    hdr += fs.to_bytes(4, "little") + (fs * 4).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little")
    hdr += b"data" + len(data).to_bytes(4, "little")
    with open(path, "wb") as f:
        f.write(hdr + data)


def _read_f32(path):
    raw = open(path, "rb").read()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF/WAVE file")
    pos, fs, fmt = 12, None, None
    while pos + 8 <= len(raw):
        cid, size = raw[pos:pos + 4], int.from_bytes(raw[pos + 4:pos + 8], "little")
        body = raw[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = (int.from_bytes(body[0:2], "little"), int.from_bytes(body[2:4], "little"),
                   int.from_bytes(body[14:16], "little"))
            fs = int.from_bytes(body[4:8], "little")
        elif cid == b"data":
            if fmt != (3, 1, 32):
                raise ValueError(f"{path}: need mono float32, got {fmt}")
            return np.frombuffer(body, dtype="<f4").astype(np.float64), fs
        pos += 8 + size + (size & 1)
    raise ValueError(f"{path}: no data chunk")


def case_name(d, pol, noisy):
    return f"d{d:g}_{'pos' if pol > 0 else 'neg'}_{'n60' if noisy else 'clean'}"


def build(burst, fs, out):
    os.makedirs(out, exist_ok=True)
    n = PRE_PAD + len(burst) + POST_PAD
    send = np.zeros(n)
    send[PRE_PAD:PRE_PAD + len(burst)] = burst
    send32 = send.astype(np.float32)
    _write_f32(os.path.join(out, "send.wav"), send32, fs)
    send64 = send32.astype(np.float64)
    lines = ["# name truth_delay truth_pol py_delay py_pol"]
    seed = 1215
    for d in DELAYS:
        if d == int(d):
            base = np.zeros(n)
            base[PRE_PAD + int(d):PRE_PAD + int(d) + len(burst)] = burst
        else:
            base = fractional_delay(send, d)
        for pol in (1, -1):
            for noisy in (False, True):
                ret = pol * base
                if noisy:
                    ret = ret + NOISE_RMS * np.random.default_rng(seed).standard_normal(n)
                    seed += 1
                ret32 = ret.astype(np.float32)
                name = case_name(d, pol, noisy)
                _write_f32(os.path.join(out, f"ret_{name}.wav"), ret32, fs)
                a = estimate_alignment(send64, ret32.astype(np.float64))
                lines.append(f"{name} {d:.6f} {pol:d} {a.delay_samples:.9f} {a.polarity:d}")
    with open(os.path.join(out, "manifest.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines) - 1


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--burst", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    burst, fs = _read_f32(a.burst)
    count = build(burst, fs, a.out)
    print(f"wrote {count} cases to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
