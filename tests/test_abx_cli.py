"""Integration test for the slice 9 A / B / X switcher's live entrypoint: the command line.

Drives `python -m expose_ref.abx_cli` in a real subprocess. WAV files are
written and read here with the stdlib `wave` module, and expected values are
computed here from the textbook formulas (independent of the code under test):

* `fade A.wav B.wav OUT.wav --start S --length L`, with A = (0.5, 0) and
  B = (0, 0.5) as constant stereo frames, must write a file whose two
  channels are 0.5 cos(theta) and 0.5 sin(theta) through the fade, so
  L^2 + R^2 = 0.25 at every sample (equal power; a linear fade dips to
  0.125, -3 dB, mid-fade), with A held before and B held after.
* `session --seed N --guesses ...` must log hidden X per trial, count the
  correct answers and print the exact one-sided binomial p-value; replaying
  the same seed with the revealed X sequence must score n / n with
  p = 1 / 2^n exactly.
* Bad input (fade past the end, sample-rate mismatch, guess not A/B) exits 2.
"""
import json
import math
import os
import subprocess
import sys
import wave
from fractions import Fraction

import numpy as np

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
FS = 48000
Q24 = 1.0 / (1 << 23)


def _write_wav24(path, x, fs=FS):
    """x: (channels, n) float in [-1, 1)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    q = np.clip(np.round(x.T * (2 ** 23 - 1)), -(2 ** 23), 2 ** 23 - 1).astype("<i4")
    b = q.reshape(-1).tobytes()
    raw = b"".join(b[i:i + 3] for i in range(0, len(b), 4))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(3)
        w.setframerate(fs)
        w.writeframes(raw)


def _read_wav24(path):
    """Return ((channels, n) float, fs) for a 24-bit PCM file."""
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 3
        nch, fs = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    return (v.astype(np.float64) / float(1 << 23)).reshape(-1, nch).T, fs


def _run(*args):
    env = dict(os.environ, PYTHONPATH=REF_DIR)
    return subprocess.run([sys.executable, "-m", "expose_ref.abx_cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=120)


def test_fade_is_equal_power_and_clickless_from_wav(tmp_path):
    n = FS  # 1 s
    one, zero = np.full(n, 0.5), np.zeros(n)
    a, b, out = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "out.wav"
    _write_wav24(a, np.vstack([one, zero]))
    _write_wav24(b, np.vstack([zero, one]))
    p = _run("fade", a, b, out, "--start", 0.25, "--length", 0.02)
    print("rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    info = json.loads(p.stdout)
    s0, length = info["start_frame"], info["length_frames"]
    assert (s0, length) == (12000, 960)
    assert info["frames"] == n and info["channels"] == 2 and info["sample_rate"] == FS

    y, fs = _read_wav24(out)
    assert fs == FS and y.shape == (2, n)
    held = 0.5 * (2 ** 23 - 1) / (1 << 23)  # 0.5 after 24-bit quantisation
    pre_err = max(np.max(np.abs(y[0, :s0] - held)), np.max(np.abs(y[1, :s0])))
    post_err = max(np.max(np.abs(y[0, s0 + length:])), np.max(np.abs(y[1, s0 + length:] - held)))

    theta = (math.pi / 2) * np.arange(length) / (length - 1)
    fade = y[:, s0:s0 + length]
    shape_err = max(np.max(np.abs(fade[0] - 0.5 * np.cos(theta))),
                    np.max(np.abs(fade[1] - 0.5 * np.sin(theta))))
    power = fade[0] ** 2 + fade[1] ** 2
    power_dev_db = float(np.max(np.abs(10 * np.log10(power / 0.25))))
    steps = np.max(np.abs(np.diff(y, axis=1)))
    step_bound = 0.5 * math.pi / (2 * (length - 1))
    print(f"pre {pre_err:.2e}, post {post_err:.2e}, shape {shape_err:.2e}, "
          f"power min {power.min():.6f} max {power.max():.6f} (want 0.25), "
          f"dev {power_dev_db:.5f} dB, max step {steps:.6f} (bound {step_bound:.6f})")
    assert pre_err <= 2 * Q24 and post_err <= 2 * Q24
    assert shape_err <= 2 * Q24
    assert power_dev_db < 0.001          # a linear fade reads 3.01 dB here
    assert steps <= step_bound * 1.01    # no step at either end of the fade


def test_session_logs_trials_and_exact_p_value(tmp_path):
    guesses = "A" * 16
    p = _run("session", "--seed", 1215, "--guesses", guesses)
    print("rc", p.returncode, "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    out = json.loads(p.stdout)
    xs = "".join(e["x"] for e in out["log"])
    k = sum(g == x for g, x in zip(guesses, xs))
    want = Fraction(sum(math.comb(16, i) for i in range(k, 17)), 2 ** 16)
    print(f"hidden X {xs}, correct {out['correct']}/{out['trials']} (want {k}/16), "
          f"p {out['p_exact']} = {out['p_value']:.6f} (want {want})")
    assert out["trials"] == 16 and len(out["log"]) == 16
    assert set(xs) == {"A", "B"}
    assert out["correct"] == k
    assert Fraction(out["p_exact"]) == want
    assert abs(out["p_value"] - float(want)) < 1e-12
    running = 0
    for i, e in enumerate(out["log"], 1):
        running += e["x"] == e["guess"]
        assert e["index"] == i and e["correct_so_far"] == running
        assert e["correct"] == (e["x"] == e["guess"])
        live = Fraction(sum(math.comb(i, j) for j in range(running, i + 1)), 2 ** i)
        assert abs(e["p_value"] - float(live)) < 1e-12

    # Same seed, answering with the revealed X: a perfect listener, p = 2^-16.
    p2 = _run("session", "--seed", 1215, "--guesses", xs)
    out2 = json.loads(p2.stdout)
    print(f"replay correct {out2['correct']}/16, p {out2['p_exact']}")
    assert "".join(e["x"] for e in out2["log"]) == xs
    assert out2["correct"] == 16
    assert Fraction(out2["p_exact"]) == Fraction(1, 65536)


def test_bad_input_exits_2(tmp_path):
    x = np.zeros((2, FS // 10))  # 0.1 s
    a, b, c, out = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav", tmp_path / "o.wav"
    _write_wav24(a, x)
    _write_wav24(b, x)
    _write_wav24(c, x, fs=44100)
    past = _run("fade", a, b, out, "--start", 0.09, "--length", 0.02)
    rate = _run("fade", a, c, out, "--start", 0.0, "--length", 0.02)
    bad = _run("session", "--seed", 1, "--guesses", "ABC")
    for name, r in (("past end", past), ("rate", rate), ("guess", bad)):
        print(name, "rc", r.returncode, "stderr", r.stderr.strip()[-200:])
    assert past.returncode == 2 and "inside" in past.stderr
    assert rate.returncode == 2 and "sample rate" in rate.stderr.lower()
    assert bad.returncode == 2 and "guess" in bad.stderr.lower()
    assert not out.exists()
