"""Integration test: the C++ 4-way residual port (cpp/expose/Residual.h) against
the slice 11 live entrypoint, `python -m expose_ref.residual_cli`.

For each case this test:
1. writes a SEND / RETURN pair of 24-bit WAVs (the Return is the Send through
   a known chain: delay + polarity + trim, a tanh waveshaper, a one-pole
   low-pass);
2. runs the live entrypoint in a real subprocess and parses its JSON report;
3. compiles cpp/tests/residual_parity_driver.cpp (MSVC, /std:c++17) and runs
   Residual.h on the exact samples residual_cli read (24-bit codes / 2^23);
4. compares every field of the two reports.

Pass bar: delay within 1e-6 samples, polarity and the unmeasured (null) band
pattern exact, gain / band / EQ within 0.01 dB, correlations within 1e-6,
nonlinear residual within 0.1 dB. Each case also checks a real magnitude
against the known chain (trim near -0.75 dB, tanh residual far above the
linear floor, low-pass EQ tilt over 6 dB), so a near-zero comparison cannot
pass. The test fails if Residual.h is missing or does not build.
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import wave

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REF_DIR = os.path.join(ROOT, "reference")
DRIVER_SRC = os.path.join(ROOT, "cpp", "tests", "residual_parity_driver.cpp")
FS = 48000
N = 72000
Q = 2 ** 23 - 1
NFFT, FIR_HALF, FLOOR_DB, MAX_LAG = 8192, 128, 60.0, 4800

TOL_DB = 0.01
TOL_CORR = 1e-6
TOL_DELAY = 1e-6
TOL_NL_DB = 0.1


def _find_vcvars():
    vswhere = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                           "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if os.path.exists(vswhere):
        r = subprocess.run([vswhere, "-latest", "-products", "*", "-property", "installationPath"],
                           capture_output=True, text=True)
        for line in r.stdout.splitlines():
            p = os.path.join(line.strip(), "VC", "Auxiliary", "Build", "vcvars64.bat")
            if os.path.exists(p):
                return p
    p = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    return p if os.path.exists(p) else None


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    vcvars = _find_vcvars()
    if vcvars is None and shutil.which("cl") is None:
        pytest.skip("no MSVC toolchain on this machine")
    build = tmp_path_factory.mktemp("residual_cpp_build")
    exe = build / "residual_parity_driver.exe"
    bat = build / "build.bat"
    setup = f'call "{vcvars}" >nul\r\n' if vcvars else ""
    bat.write_text(
        "@echo off\r\n" + setup +
        f'cl /nologo /std:c++17 /O2 /EHsc /W4 /I"{os.path.join(ROOT, "cpp", "expose")}" '
        f'/Fo"{build}\\\\" /Fe"{exe}" "{DRIVER_SRC}"\r\n'
        "exit /b %ERRORLEVEL%\r\n")
    r = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and exe.exists(), \
        f"Residual.h parity driver failed to build:\n{r.stdout[-3000:]}\n{r.stderr[-2000:]}"
    return exe


def _write_wav24(path, x):
    """x: (channels, n) float."""
    q = np.clip(np.round(np.asarray(x).T * Q), -(2 ** 23), 2 ** 23 - 1).astype("<i4")
    raw = q.reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[0])
        w.setsampwidth(3)
        w.setframerate(FS)
        w.writeframes(raw)


def _read_frames(path):
    """(n, channels) float64, decoded exactly as residual_cli does (code / 2^23)."""
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 3
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    return v.reshape(-1, nch).astype(np.float64) / float(1 << 23)


def _noise(nch, seed, rms=0.12):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal(N)
    x = np.stack([0.7 * common + 0.7 * rng.standard_normal(N) for _ in range(nch)])
    # gentle 2-tap smoothing so the top octave is excited but not white
    x[:, 1:] = 0.8 * x[:, 1:] + 0.2 * x[:, :-1]
    return np.clip(x * rms / x.std(), -0.9, 0.9)


def _delay(x, d):
    y = np.zeros_like(x)
    y[:, d:] = x[:, :-d]
    return y


def _one_pole_lp(x, a):
    y = np.zeros_like(x)
    acc = np.zeros(x.shape[0])
    for i in range(x.shape[1]):
        acc = (1 - a) * x[:, i] + a * acc
        y[:, i] = acc
    return y


def _case(name):
    if name == "trim_delay_invert":
        s = _noise(2, 11)
        return s, -(10 ** (-0.75 / 20)) * _delay(s, 37)
    if name == "tanh":
        s = _noise(1, 12, rms=0.3)
        return s, 0.5 * np.tanh(2.0 * _delay(s, 13))
    if name == "lowpass":
        s = _noise(2, 13)
        return s, _one_pole_lp(_delay(s, 5), 0.85)
    raise KeyError(name)


def _cli(sp, rp):
    env = dict(os.environ, PYTHONPATH=REF_DIR)
    r = subprocess.run([sys.executable, "-m", "expose_ref.residual_cli", str(sp), str(rp),
                        "--nfft", str(NFFT), "--fir-half-taps", str(FIR_HALF),
                        "--band-floor-db", str(FLOOR_DB), "--max-lag", str(MAX_LAG)],
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _cpp(driver, tmp_path, sp, rp):
    s, r = _read_frames(sp), _read_frames(rp)
    n = min(s.shape[0], r.shape[0])
    nch = s.shape[1]
    blob = struct.pack("<iiq", FS, nch, n)
    blob += np.ascontiguousarray(s[:n].T).astype("<f8").tobytes()
    blob += np.ascontiguousarray(r[:n].T).astype("<f8").tobytes()
    inp = tmp_path / "in.bin"
    inp.write_bytes(blob)
    d = subprocess.run([str(driver), str(inp), str(NFFT), str(FIR_HALF), repr(FLOOR_DB), str(MAX_LAG)],
                       capture_output=True, text=True, timeout=300)
    assert d.returncode == 0, d.stderr
    return json.loads(d.stdout)


def _close(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= tol


def _compare(py, cpp):
    """Return (list of mismatch strings, worst deltas dict)."""
    bad, worst = [], {"delay": 0.0, "db": 0.0, "corr": 0.0, "nl_db": 0.0}
    for k in ("sample_rate", "channels", "frames"):
        if py[k] != cpp[k]:
            bad.append(f"{k}: py {py[k]} cpp {cpp[k]}")
    for k in ("stereo_correlation_send", "stereo_correlation_return"):
        if not _close(py[k], cpp[k], TOL_CORR):
            bad.append(f"{k}: py {py[k]} cpp {cpp[k]}")
        elif py[k] is not None:
            worst["corr"] = max(worst["corr"], abs(py[k] - cpp[k]))
    if len(py["channels_report"]) != len(cpp["channels_report"]):
        bad.append("channel report count differs")
        return bad, worst
    for c, (p, q) in enumerate(zip(py["channels_report"], cpp["channels_report"])):
        if p["polarity"] != q["polarity"]:
            bad.append(f"ch{c} polarity: py {p['polarity']} cpp {q['polarity']}")
        checks = [("delay_samples", TOL_DELAY, "delay"), ("gain_db", TOL_DB, "db"),
                  ("ls_gain_db", TOL_DB, "db"), ("correlation", TOL_CORR, "corr"),
                  ("nonlinear_dbfs", TOL_NL_DB, "nl_db"), ("nonlinear_rel_db", TOL_NL_DB, "nl_db")]
        for k, tol, w in checks:
            if not _close(p[k], q[k], tol):
                bad.append(f"ch{c} {k}: py {p[k]} cpp {q[k]}")
            else:
                worst[w] = max(worst[w], abs(p[k] - q[k]))
        for k in ("band_db", "eq_db"):
            for b, (u, v) in enumerate(zip(p[k], q[k])):
                if not _close(u, v, TOL_DB):
                    bad.append(f"ch{c} {k}[{b}]: py {u} cpp {v}")
                elif u is not None:
                    worst["db"] = max(worst["db"], abs(u - v))
    return bad, worst


def _magnitude_ok(name, rep):
    """Known-chain sanity on the Python report (both sides agree once _compare passes)."""
    ch = rep["channels_report"]
    if name == "trim_delay_invert":
        return all(c["polarity"] == -1 and abs(c["delay_samples"] - 37) < 0.01
                   and abs(c["ls_gain_db"] + 0.75) < 0.05 and c["nonlinear_rel_db"] < -80 for c in ch)
    if name == "tanh":
        return ch[0]["polarity"] == 1 and ch[0]["nonlinear_rel_db"] > -40
    if name == "lowpass":
        def spread(c):
            e = [v for v in c["eq_db"] if v is not None]
            return max(e) - min(e)
        return all(spread(c) > 6.0 for c in ch) and rep["stereo_correlation_send"] is not None
    return False


@pytest.mark.parametrize("name", ["trim_delay_invert", "tanh", "lowpass"])
def test_residual_cpp_matches_live_cli(tmp_path, driver, name):
    send, ret = _case(name)
    sp, rp = tmp_path / "send.wav", tmp_path / "return.wav"
    _write_wav24(sp, send)
    _write_wav24(rp, np.clip(ret, -0.99, 0.99))
    py = _cli(sp, rp)
    cpp = _cpp(driver, tmp_path, sp, rp)
    bad, worst = _compare(py, cpp)
    c0 = py["channels_report"][0]
    print(f"\n[{name}] py ch0 delay {c0['delay_samples']:.6f} pol {c0['polarity']} "
          f"gain {c0['gain_db']:.4f} dB nl {c0['nonlinear_dbfs']:.3f} dBFS ({c0['nonlinear_rel_db']:.3f} rel) | "
          f"worst |cpp-py| delay {worst['delay']:.2e} dB {worst['db']:.2e} corr {worst['corr']:.2e} "
          f"nl {worst['nl_db']:.2e} | mismatches {len(bad)}")
    assert not bad, "C++ vs live residual_cli:\n" + "\n".join(bad[:20])
    assert _magnitude_ok(name, py), f"known-chain magnitude check failed for {name}: {json.dumps(py)[:800]}"
