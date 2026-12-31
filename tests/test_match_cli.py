"""Integration test for the MATCH verifier's live entrypoint: the command line.

Drives `python -m expose_ref.match_cli SEND.wav RETURN.wav` in a real subprocess
on WAV files written here with the stdlib `wave` module (independent of the
code under test), and checks the JSON it prints against the known fixture
latency, polarity and gain.
"""
import json
import os
import subprocess
import sys
import wave

import numpy as np

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
FS = 48000
N = FS
PAD = 4096


def _pair(delay, gain_db, polarity, seed=7, cutoff=0.45):
    """Band-limited noise and a true fractional-delayed, scaled copy of it."""
    rng = np.random.default_rng(seed)
    total = N + 2 * PAD
    spec = rng.standard_normal(total // 2 + 1) + 1j * rng.standard_normal(total // 2 + 1)
    k = np.arange(total // 2 + 1)
    spec[k > cutoff * total] = 0.0
    spec[0] = 0.0
    spec[-1] = 0.0
    x_long = np.fft.irfft(spec, total)
    y_long = np.fft.irfft(spec * np.exp(-2j * np.pi * k * delay / total), total)
    send = x_long[PAD:PAD + N]
    ret = polarity * 10 ** (gain_db / 20.0) * y_long[PAD:PAD + N]
    peak = max(np.max(np.abs(send)), np.max(np.abs(ret)))
    return 0.5 * send / peak, 0.5 * ret / peak


def _write_wav24(path, x, fs=FS, channels=1):
    q = np.clip(np.round(x * (2 ** 23 - 1)), -(2 ** 23), 2 ** 23 - 1).astype(np.int32)
    if channels > 1:
        q = np.repeat(q[:, None], channels, axis=1).reshape(-1)
    b = q.astype("<i4").tobytes()
    raw = b"".join(b[i:i + 3] for i in range(0, len(b), 4))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(3)
        w.setframerate(fs)
        w.writeframes(raw)


def _run(*args):
    env = dict(os.environ, PYTHONPATH=REF_DIR)
    return subprocess.run([sys.executable, "-m", "expose_ref.match_cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=120)


def test_cli_recovers_spec_case_from_wav_files(tmp_path):
    send, ret = _pair(delay=13.4, gain_db=0.75, polarity=-1)
    s, r = tmp_path / "send.wav", tmp_path / "return.wav"
    _write_wav24(s, send)
    _write_wav24(r, ret, channels=2)  # Return bounced as stereo: channel 0 is used
    p = _run(s, r)
    print("rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    out = json.loads(p.stdout)
    print(f"delay {out['delay_samples']:.4f} (want 13.4), polarity {out['polarity']} (want -1), "
          f"gain {out['gain_db']:.4f} dB (want 0.75), fs {out['sample_rate']}")
    assert abs(out["delay_samples"] - 13.4) < 0.02
    assert out["polarity"] == -1
    assert abs(out["gain_db"] - 0.75) < 0.02
    assert out["sample_rate"] == FS
    assert abs(out["delay_ms"] - 13.4 / FS * 1000.0) < 0.001


def test_cli_rejects_sample_rate_mismatch(tmp_path):
    send, ret = _pair(delay=3.0, gain_db=0.0, polarity=1)
    s, r = tmp_path / "send.wav", tmp_path / "return.wav"
    _write_wav24(s, send, fs=48000)
    _write_wav24(r, ret, fs=44100)
    p = _run(s, r)
    print("rc", p.returncode, "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 2
    assert "sample rate" in p.stderr.lower()
