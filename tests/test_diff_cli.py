"""Integration test for the slice 10 DIFFERENCE mode's live entrypoint: the command line.

Drives `python -m expose_ref.diff_cli SEND.wav RETURN.wav OUT.wav` in a real
subprocess. WAV files are written and read here with the stdlib `wave`
module, and expected values are computed here from the read-back samples
(independent of the code under test):

* A chain that delays by 37 samples and trims +0.75 dB must give
  delta = Return - Send shifted by 37 samples on every channel, so the
  monitor at 0 dB inspection is (g - 1) * Send, about -20.9 dB under the
  Send, and the gain trim is NOT compensated. +12 dB inspection must read
  exactly 12 dB hotter.
* An identical chain must null to digital silence (exact integer shift).
* A loud delta boosted +24 dB must come out with its sample peak at or
  under the ceiling (-1 dBFS default, -6 dBFS when asked), while the
  unlimited boosted delta would be above 0 dBFS.
* Bad input (inspection gain not 0/12/24, sample-rate or channel-count
  mismatch, ceiling above 0 dBFS) exits 2 and writes nothing.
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
Q24 = 1.0 / (1 << 23)
DELAY = 37
TRIM_DB = 0.75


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
    return subprocess.run([sys.executable, "-m", "expose_ref.diff_cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=120)


def _rms_db(x):
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x)))))


def _noise(n, rms, seed):
    rng = np.random.default_rng(seed)
    return np.clip(rng.standard_normal((2, n)) * rms, -0.95, 0.95)


def _delayed_trimmed_chain(tmp_path):
    n = FS  # 1 s stereo
    send = _noise(n + DELAY, 0.1, 1215)
    # Fade in: the first 37 Return samples have no Send history, so the delta
    # there is the whole Return; keep it quiet so +12 dB never reaches the
    # brickwall (whose release would otherwise bleed into the interior).
    send[:, :2048] *= np.linspace(0.0, 1.0, 2048)
    g = 10 ** (TRIM_DB / 20)
    s_path, r_path = tmp_path / "send.wav", tmp_path / "ret.wav"
    _write_wav24(s_path, send[:, DELAY:])        # Send = x[n]
    _write_wav24(r_path, g * send[:, :n])        # Return = g * x[n - 37]
    s, _ = _read_wav24(s_path)
    r, _ = _read_wav24(r_path)
    return s_path, r_path, s, r, g


def test_delta_is_return_minus_aligned_send_with_trim_kept(tmp_path):
    s_path, r_path, s, r, g = _delayed_trimmed_chain(tmp_path)
    out0, out12 = tmp_path / "d0.wav", tmp_path / "d12.wav"
    p0 = _run(s_path, r_path, out0, "--gain", 0)
    p12 = _run(s_path, r_path, out12, "--gain", 12)
    for name, p in (("0 dB", p0), ("+12 dB", p12)):
        print(name, "rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-400:])
    assert p0.returncode == 0 and p12.returncode == 0
    info0, info12 = json.loads(p0.stdout), json.loads(p12.stdout)
    assert info0["channels"] == 2 and info0["sample_rate"] == FS and info0["frames"] == s.shape[1]
    assert info0["delay_used"] == float(DELAY) and info0["polarity"] == 1

    # Expected delta from the read-back files: Return - Send shifted 37 samples
    # (the first 37 samples have no Send history, so the Send there is zero).
    shifted = np.zeros_like(s)
    shifted[:, DELAY:] = s[:, :-DELAY]
    want = r - shifted
    y0, fs = _read_wav24(out0)
    y12, _ = _read_wav24(out12)
    assert fs == FS and y0.shape == s.shape
    m = 256  # skip the edges; the interior must match to the quantisation step
    err0 = float(np.max(np.abs(y0[:, m:-m] - want[:, m:-m])))
    send_db = _rms_db(s[:, m:-m])
    d0_db, d12_db = _rms_db(y0[:, m:-m]), _rms_db(y12[:, m:-m])
    want_rel = 20 * math.log10(g - 1)
    err12 = float(np.max(np.abs(y12[:, m:-m] - want[:, m:-m] * 10 ** (12 / 20))))
    print(f"err0 {err0:.2e} (Q24 {Q24:.2e}), send {send_db:.3f} dBFS, delta {d0_db:.3f} dBFS, "
          f"rel {d0_db - send_db:.3f} dB (want {want_rel:.3f}), +12 reads {d12_db - d0_db:.4f} dB, "
          f"err12 {err12:.2e}, json delta_rms {info0['delta_rms_dbfs']:.3f}")
    assert err0 <= 3 * Q24
    assert abs((d0_db - send_db) - want_rel) < 0.05   # trim kept: -20.9 dB, not a null
    assert d0_db - send_db > -25.0                     # gain-compensated would be ~-130 dB
    assert abs((d12_db - d0_db) - 12.0) < 0.01
    assert err12 <= 6 * Q24
    assert abs(info0["delta_rms_dbfs"] - d0_db) < 0.05
    assert abs(info12["delta_rms_dbfs"] - info0["delta_rms_dbfs"]) < 1e-6  # delta itself is unboosted


def test_identical_chain_nulls_to_silence(tmp_path):
    x = _noise(FS // 2, 0.2, 7)
    s_path, r_path, out = tmp_path / "s.wav", tmp_path / "r.wav", tmp_path / "o.wav"
    _write_wav24(s_path, x)
    _write_wav24(r_path, x)
    p = _run(s_path, r_path, out, "--gain", 24)
    print("rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-400:])
    assert p.returncode == 0
    info = json.loads(p.stdout)
    y, _ = _read_wav24(out)
    peak = float(np.max(np.abs(y)))
    print(f"null peak {peak:.3e}, delay_used {info['delay_used']}, json peak {info['delta_peak_dbfs']}")
    assert info["delay_used"] == 0.0
    assert peak == 0.0
    assert info["delta_peak_dbfs"] <= -300.0


def test_boosted_delta_is_brickwalled_at_the_ceiling(tmp_path):
    x = _noise(FS // 2, 0.15, 99)
    s_path, r_path = tmp_path / "s.wav", tmp_path / "r.wav"
    _write_wav24(s_path, x)
    _write_wav24(r_path, 0.5 * x)   # delta = -0.5 x, peak about -9 dBFS; +24 dB is far over 0 dBFS
    s, _ = _read_wav24(s_path)
    r, _ = _read_wav24(r_path)
    unlimited_db = 20 * math.log10(float(np.max(np.abs(r - s))) * 10 ** (24 / 20))
    for ceiling in (None, -6.0):
        out = tmp_path / f"o{ceiling}.wav"
        args = [s_path, r_path, out, "--gain", 24] + ([] if ceiling is None else ["--ceiling", ceiling])
        p = _run(*args)
        print("ceiling", ceiling, "rc", p.returncode, "stdout", p.stdout.strip(), "stderr", p.stderr.strip()[-300:])
        assert p.returncode == 0
        info = json.loads(p.stdout)
        y, _ = _read_wav24(out)
        c = -1.0 if ceiling is None else ceiling
        peak_db = 20 * math.log10(float(np.max(np.abs(y))))
        print(f"  unlimited peak {unlimited_db:+.2f} dBFS, out peak {peak_db:+.4f} dBFS, ceiling {c} "
              f"(json monitor peak {info['monitor_peak_dbfs']:+.4f}, ceiling {info['ceiling_dbfs']})")
        assert unlimited_db > 6.0
        assert peak_db <= c + 1e-4
        assert peak_db > c - 0.5        # it is limited, not muted
        assert info["ceiling_dbfs"] == c and info["inspection_gain_db"] == 24.0
        assert info["monitor_peak_dbfs"] <= c + 1e-9


def test_bad_input_exits_2(tmp_path):
    x = _noise(FS // 10, 0.1, 3)
    s, r, mono, r44, out = (tmp_path / n for n in ("s.wav", "r.wav", "m.wav", "r44.wav", "o.wav"))
    _write_wav24(s, x)
    _write_wav24(r, x)
    _write_wav24(mono, x[:1])
    _write_wav24(r44, x, fs=44100)
    gain = _run(s, r, out, "--gain", 6)
    rate = _run(s, r44, out)
    chans = _run(s, mono, out)
    ceil = _run(s, r, out, "--ceiling", 1.0)
    for name, p in (("gain", gain), ("rate", rate), ("channels", chans), ("ceiling", ceil)):
        print(name, "rc", p.returncode, "stderr", p.stderr.strip()[-200:])
    assert gain.returncode == 2 and "inspection gain" in gain.stderr
    assert rate.returncode == 2 and "sample rate" in rate.stderr.lower()
    assert chans.returncode == 2 and "channel" in chans.stderr.lower()
    assert ceil.returncode == 2 and "ceiling" in ceil.stderr.lower()
    assert not out.exists()
