"""Command-line entrypoint for the slice 9 A / B / X reference model.

    python -m expose_ref.abx_cli fade A.wav B.wav OUT.wav --start S [--length L]
    python -m expose_ref.abx_cli session --guesses ABBA.. [--seed N]

Prints one JSON object on stdout.

fade: switch from A to B with the equal-power (sin / cos) crossfade over
    [start, start + length) seconds (length default 0.02 s), A held before and
    B held after, and write OUT.wav as 24-bit PCM.
    {"out": .., "sample_rate": .., "channels": .., "frames": ..,
     "start_frame": .., "length_frames": ..}
    A and B must share sample rate and channel count; they are cropped to
    their common length. Reads 16, 24 or 32 bit integer PCM.

session: run one blind trial per guess letter (A or B) on a seeded
    AbxSession; X is drawn before each answer. Prints the full trial log
    (hidden X revealed, for the post-test readout) with the live p-value.
    {"seed": .., "trials": .., "correct": .., "p_value": .., "p_exact": "k/2^n",
     "log": [{"index", "x", "guess", "correct", "correct_so_far", "p_value"}, ..]}

Exit codes: 0 ok, 2 bad input (unreadable file, sample-rate or channel-count
mismatch, fade outside the signal, guess not A or B).
"""
import argparse
import json
import sys
import wave
from dataclasses import asdict

import numpy as np

from .abx import AbxSession, binomial_p_value_exact, crossfade
from .match_cli import read_wav_frames


def _write_wav24(path, frames, fs):
    """frames: (n, channels) float in [-1, 1]."""
    q = np.clip(np.round(frames * (2 ** 23 - 1)), -(2 ** 23), 2 ** 23 - 1).astype("<i4")
    raw = q.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(frames.shape[1])
        w.setsampwidth(3)
        w.setframerate(fs)
        w.writeframes(raw)


def _fade(a):
    x, fs_x = read_wav_frames(a.a)
    y, fs_y = read_wav_frames(a.b)
    if fs_x != fs_y:
        raise ValueError(f"sample rate mismatch: A {fs_x} Hz, B {fs_y} Hz")
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"channel count mismatch: A {x.shape[1]}, B {y.shape[1]}")
    n = min(x.shape[0], y.shape[0])
    start = int(round(a.start * fs_x))
    length = int(round(a.length * fs_x))
    out = crossfade(x[:n], y[:n], start, length)  # raises if the fade is outside the signal
    _write_wav24(a.out, out, fs_x)
    return {"out": str(a.out), "sample_rate": fs_x, "channels": x.shape[1], "frames": n,
            "start_frame": start, "length_frames": length}


def _session(a):
    guesses = a.guesses.strip().upper()
    if not guesses or any(g not in "AB" for g in guesses):
        raise ValueError("guesses must be a non-empty string of A and B")
    s = AbxSession(seed=a.seed)
    for g in guesses:
        s.new_trial()
        s.answer(g)
    p = binomial_p_value_exact(s.correct, s.trials)
    return {"seed": a.seed, "trials": s.trials, "correct": s.correct,
            "p_value": float(p), "p_exact": f"{p.numerator}/{p.denominator}",
            "log": [asdict(e) for e in s.log]}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.abx_cli",
                                 description="Blind A/B/X: equal-power crossfade and scored trial log.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fade", help="equal-power switch from A to B, written to OUT")
    f.add_argument("a")
    f.add_argument("b")
    f.add_argument("out")
    f.add_argument("--start", type=float, required=True, help="fade start, s")
    f.add_argument("--length", type=float, default=0.02, help="fade length, s (default 0.02)")
    t = sub.add_parser("session", help="score a run of blind trials")
    t.add_argument("--guesses", required=True, help="one letter A or B per trial")
    t.add_argument("--seed", type=int, default=None, help="PRNG seed for the hidden X draws")
    a = ap.parse_args(argv)
    try:
        out = _fade(a) if a.cmd == "fade" else _session(a)
    except (OSError, EOFError, wave.Error, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
