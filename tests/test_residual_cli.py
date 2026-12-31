"""Integration test for the slice 11 residual readout's live entrypoint: the command line.

Drives `python -m expose_ref.residual_cli` in a real subprocess. WAV files are
written here with the stdlib `wave` module and expected values come from how
the Return was built (independent of the code under test):

* Stereo Send = noise band-limited to 0.45 fs; Return L = Send L delayed 37 samples, x0.5
  (-6.02 dB); Return R = Send R delayed 37 samples, polarity inverted, x0.5.
  The readout must report delay 37, gain -6.02 dB on both channels, a flat EQ
  curve, per-channel correlation +1 / -1 and a nonlinear residual at the
  24-bit quantisation floor (below -90 dB relative).
* Same Send through tanh(3x)/3 instead: the nonlinear residual must rise by
  more than 20 dB over the linear chain.
* Bad input (sample-rate mismatch, channel-count mismatch, too short) exits 2.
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
N = 2 * FS
DELAY = 37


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
    return subprocess.run([sys.executable, "-m", "expose_ref.residual_cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=300)


def _send_long():
    """Independent noise per channel, band-limited to 0.45 fs (as in test_residual.py):
    a fractional-delay interpolator cannot model content right at Nyquist."""
    rng = np.random.default_rng(11)
    total = N + DELAY
    k = np.arange(total // 2 + 1)
    out = []
    for _ in range(2):
        spec = rng.standard_normal(len(k)) + 1j * rng.standard_normal(len(k))
        spec[k > 0.45 * total] = 0.0
        spec[0] = 0.0
        x = np.fft.irfft(spec, total)
        out.append(x * (0.1 / np.sqrt(np.mean(x * x))))
    return np.clip(np.array(out), -0.45, 0.45)


def _pair(tmp_path, shaper):
    s = _send_long()
    send = s[:, DELAY:]
    ret = shaper(s[:, :N])  # Return[n] = f(Send[n - DELAY])
    a, b = tmp_path / "send.wav", tmp_path / "ret.wav"
    _write_wav24(a, send)
    _write_wav24(b, ret)
    p = _run(a, b)
    print("rc", p.returncode, "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    return json.loads(p.stdout)


def test_gain_delay_polarity_read_back_from_wav(tmp_path):
    lin = lambda x: np.vstack([0.5 * x[0], -0.5 * x[1]])
    out = _pair(tmp_path, lin)
    assert out["sample_rate"] == FS and out["channels"] == 2 and out["frames"] == N
    assert len(out["band_centers_hz"]) == 10
    want_db = 20 * math.log10(0.5)
    chans = out["channels_report"]
    assert len(chans) == 2
    for c, pol in zip(chans, (1, -1)):
        eq = [e for e in c["eq_db"] if e is not None]
        print(f"ch delay {c['delay_samples']:.5f} pol {c['polarity']} gain {c['gain_db']:.4f} "
              f"ls {c['ls_gain_db']:.4f} eq span {max(eq) - min(eq):.4f} corr {c['correlation']:.6f} "
              f"nl_rel {c['nonlinear_rel_db']:.1f} dB, measured bands {len(eq)}")
        assert abs(c["delay_samples"] - DELAY) < 0.01
        assert c["polarity"] == pol
        assert abs(c["gain_db"] - want_db) < 0.05
        assert abs(c["ls_gain_db"] - want_db) < 0.05
        assert len(eq) >= 9 and max(abs(e) for e in eq) < 0.1
        assert abs(c["correlation"] - pol) < 1e-3
        assert c["nonlinear_rel_db"] < -90.0
    # independent white noise per channel: L/R correlation near 0, inverted R flips sign
    print("stereo corr send", out["stereo_correlation_send"], "return", out["stereo_correlation_return"])
    assert abs(out["stereo_correlation_send"]) < 0.05
    assert abs(out["stereo_correlation_return"] + out["stereo_correlation_send"]) < 1e-3


def test_tanh_raises_nonlinear_residual_over_20_db(tmp_path):
    lin = _pair(tmp_path, lambda x: 0.5 * x)["channels_report"][0]["nonlinear_rel_db"]
    nl = _pair(tmp_path, lambda x: np.tanh(3.0 * x) / 3.0)["channels_report"][0]["nonlinear_rel_db"]
    print(f"nonlinear_rel_db linear {lin:.1f} tanh {nl:.1f} rise {nl - lin:.1f} dB")
    assert nl - lin > 20.0
    assert nl > -60.0


def test_bad_input_exits_2(tmp_path):
    s = _send_long()[:, :N]
    a, b48, b44, mono, short = (tmp_path / f for f in ("a.wav", "b48.wav", "b44.wav", "m.wav", "s.wav"))
    _write_wav24(a, s)
    _write_wav24(b44, s, fs=44100)
    _write_wav24(mono, s[0])
    _write_wav24(short, s[:, :1000])
    for other, why in ((b44, "sample rate"), (mono, "channel count"), (short, "too short")):
        p = _run(a, other)
        print(why, "rc", p.returncode, p.stderr.strip()[-200:])
        assert p.returncode == 2 and why in p.stderr
    p = _run(a, tmp_path / "missing.wav")
    assert p.returncode == 2
