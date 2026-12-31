"""Command-line entrypoint for the slice 15 Verification Receipt JSON reference.

    python -m expose_ref.receipt_cli SEND.wav RETURN.wav --chain-name NAME -o RECEIPT.json
        [--max-lag N]

Reads two PCM WAV files (16, 24 or 32 bit integer, same sample rate and
channel count), crops them to their common length, builds
`receipt.receipt_json` and writes it to the output file as UTF-8 JSON
(strict: no NaN / Infinity). A recorded pair cannot drive VERIFY's test tones,
so the file-based receipt reports `verify.status = "not_measured"`.

Exit codes: 0 ok, 2 bad input (unreadable file, sample-rate or channel-count
mismatch, silent or too-short signal, empty chain name, unwritable output).
"""
import argparse
import json
import os
import sys
import wave

from .match_cli import read_wav_frames
from .receipt import receipt_json


def run(a):
    x, fs_x = read_wav_frames(a.send)
    y, fs_y = read_wav_frames(a.ret)
    if fs_x != fs_y:
        raise ValueError(f"sample rate mismatch: Send {fs_x} Hz, Return {fs_y} Hz")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"channel count mismatch: Send {x.shape[1]}, Return {y.shape[1]}")
    n = min(x.shape[0], y.shape[0])
    return receipt_json(x[:n], y[:n], fs_x, a.chain_name, max_lag=a.max_lag)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="expose_ref.receipt_cli",
        description="Verification Receipt JSON: latency, gain offset, response delta, residual.")
    ap.add_argument("send")
    ap.add_argument("ret")
    ap.add_argument("--chain-name", required=True)
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--max-lag", type=int, default=4800)
    a = ap.parse_args(argv)
    try:
        out = run(a)
        text = json.dumps(out, indent=2, allow_nan=False)
        tmp = a.out + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        os.replace(tmp, a.out)
    except (OSError, EOFError, wave.Error, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
