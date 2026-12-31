"""Integration test for the slice 8 loudness verifier's live entrypoint: the command line.

Drives `python -m expose_ref.loudness_cli` in a real subprocess on WAV files
written here with the stdlib `wave` module (independent of the code under
test):

* `measure FILE.wav` on EBU Tech 3341 case 1 (stereo 1 kHz sine at -23 dBFS)
  must print -23.0 LUFS +/- 0.1.
* `trim SEND.wav RETURN.wav --start S --length L` on a Return that is the Send
  scaled by -1.37 dB must print a latched trim of exactly +1.37 dB, and the
  trimmed Return must measure within 0.01 LU of the Send.
* A window outside 3 to 5 s, and a sample-rate mismatch, must exit 2.
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
FS = 48000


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


def _run(*args):
    env = dict(os.environ, PYTHONPATH=REF_DIR)
    return subprocess.run([sys.executable, "-m", "expose_ref.loudness_cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=120)


def _music_like(seconds=8.0, seed=11):
    """Stereo pink-ish noise with a slow level envelope (exercises both gates)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    white = rng.standard_normal((2, n))
    spec = np.fft.rfft(white, axis=1)
    f = np.fft.rfftfreq(n, 1.0 / FS)
    spec[:, 1:] /= np.sqrt(f[1:])
    spec[:, 0] = 0.0
    x = np.fft.irfft(spec, n, axis=1)
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 0.5 * np.arange(n) / FS)
    x *= env
    return 0.25 * x / np.max(np.abs(x))


def test_measure_ebu3341_case1_from_wav(tmp_path):
    t = np.arange(20 * FS) / FS
    a = 10 ** (-23.0 / 20.0)
    sine = a * np.sin(2 * np.pi * 1000.0 * t)
    path = tmp_path / "case1.wav"
    _write_wav24(path, np.vstack([sine, sine]))
    p = _run("measure", path)
    print("rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    out = json.loads(p.stdout)
    print(f"integrated {out['integrated_lufs']:.4f} LUFS (want -23.0 +/- 0.1), "
          f"channels {out['channels']}, fs {out['sample_rate']}")
    assert abs(out["integrated_lufs"] - (-23.0)) <= 0.1
    assert out["channels"] == 2
    assert out["sample_rate"] == FS


def test_trim_latches_send_return_offset_from_wav(tmp_path):
    send = _music_like()
    ret = send * 10 ** (-1.37 / 20.0)
    s, r = tmp_path / "send.wav", tmp_path / "return.wav"
    _write_wav24(s, send)
    _write_wav24(r, ret)
    p = _run("trim", s, r, "--start", 2.0, "--length", 4.0)
    print("rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    out = json.loads(p.stdout)
    print(f"trim {out['trim_db']} dB (want 1.37), send {out['send_lufs']:.4f}, "
          f"return {out['return_lufs']:.4f}, trimmed return {out['return_trimmed_lufs']:.4f}")
    assert out["trim_db"] == 1.37
    assert abs(out["send_lufs"] - out["return_lufs"] - 1.37) < 0.005
    assert abs(out["return_trimmed_lufs"] - out["send_lufs"]) < 0.01
    assert math.isfinite(out["send_lufs"]) and out["send_lufs"] < -10.0


def test_trim_rejects_window_outside_3_to_5_s(tmp_path):
    send = _music_like()
    s, r = tmp_path / "send.wav", tmp_path / "return.wav"
    _write_wav24(s, send)
    _write_wav24(r, send)
    p = _run("trim", s, r, "--start", 1.0, "--length", 2.0)
    print("rc", p.returncode, "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 2
    assert "window" in p.stderr.lower()


def test_trim_rejects_sample_rate_mismatch(tmp_path):
    send = _music_like()
    s, r = tmp_path / "send.wav", tmp_path / "return.wav"
    _write_wav24(s, send, fs=48000)
    _write_wav24(r, send, fs=44100)
    p = _run("trim", s, r, "--start", 1.0, "--length", 4.0)
    print("rc", p.returncode, "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 2
    assert "sample rate" in p.stderr.lower()
