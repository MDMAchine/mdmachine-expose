"""Integration test: the C++ DIFFERENCE port (cpp/expose/Difference.h) against
the slice 10 live entrypoint, `python -m expose_ref.diff_cli`.

For each case this test:
1. writes a SEND / RETURN pair of 24-bit stereo WAVs (the Return is the Send
   through a known chain: integer delay, optional polarity flip, gain trim);
2. runs the live entrypoint in a real subprocess, which estimates the
   alignment itself and writes OUT.wav plus a JSON report;
3. compiles cpp/tests/diff_parity_driver.cpp (MSVC, /std:c++17) and runs
   Difference.h on the same read-back samples with the alignment diff_cli
   reported, in odd-sized blocks;
4. quantises the C++ monitor exactly as diff_cli writes OUT.wav and compares
   the integer 24-bit codes sample by sample.

Pass bar: every sample within 1 LSB (24-bit) of OUT.wav, the monitor is far
from silent (so a near-zero comparison cannot pass), and on the +24 dB case
the limiter actually engages (C++ peak at the ceiling, unlimited delta well
above 0 dBFS). The test fails if Difference.h is missing or does not build.
"""
import json
import math
import os
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
REF_DIR = os.path.join(ROOT, "reference")
CPP_TESTS = os.path.join(ROOT, "cpp", "tests")
DRIVER_SRC = os.path.join(CPP_TESTS, "diff_parity_driver.cpp")
FS = 48000
Q = 2 ** 23 - 1  # diff_cli's writer scale
DELAY = 37
TRIM_DB = 0.75
BLOCK = 517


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
    build = tmp_path_factory.mktemp("diff_cpp_build")
    exe = build / "diff_parity_driver.exe"
    bat = build / "build.bat"
    setup = f'call "{vcvars}" >nul\r\n' if vcvars else ""
    bat.write_text(
        "@echo off\r\n" + setup +
        f'cl /nologo /std:c++17 /O2 /EHsc /W4 /I"{os.path.join(ROOT, "cpp", "expose")}" '
        f'/Fo"{build}\\\\" /Fe"{exe}" "{DRIVER_SRC}"\r\n'
        "exit /b %ERRORLEVEL%\r\n")
    r = subprocess.run(["cmd", "/d", "/c", str(bat)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and exe.exists(), \
        f"Difference.h parity driver failed to build:\n{r.stdout[-3000:]}\n{r.stderr[-2000:]}"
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


def _read_codes(path):
    """Return (n, channels) int32 24-bit codes."""
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 3
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    v = np.where(v >= 1 << 23, v - (1 << 24), v)
    return v.reshape(-1, nch)


def _chain(n, rms, polarity, seed):
    rng = np.random.default_rng(seed)
    send = np.clip(rng.standard_normal((2, n)) * rms, -0.95, 0.95)
    fade = np.minimum(1.0, np.arange(n) / 2000.0)  # quiet start: no Send history there
    send *= fade
    g = 10 ** (TRIM_DB / 20.0)
    ret = np.zeros_like(send)
    ret[:, DELAY:] = polarity * g * send[:, :-DELAY]
    return send, np.clip(ret, -0.99, 0.99)


def _run_case(tmp_path, driver, *, rms, polarity, gain, ceiling, seed):
    send, ret = _chain(FS // 2, rms, polarity, seed)
    sp, rp, op = tmp_path / "send.wav", tmp_path / "return.wav", tmp_path / "out.wav"
    _write_wav24(sp, send)
    _write_wav24(rp, ret)

    env = dict(os.environ, PYTHONPATH=REF_DIR)
    r = subprocess.run([sys.executable, "-m", "expose_ref.diff_cli", str(sp), str(rp), str(op),
                        "--gain", str(gain), "--ceiling", str(ceiling)],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    rep = json.loads(r.stdout)
    py_codes = _read_codes(op)

    # Feed C++ exactly the samples diff_cli read (24-bit codes / 2^23).
    s_in = _read_codes(sp).astype(np.float64) / float(1 << 23)
    r_in = _read_codes(rp).astype(np.float64) / float(1 << 23)
    n, nch = s_in.shape
    (tmp_path / "send.bin").write_bytes(s_in.astype("<f8").tobytes())
    (tmp_path / "ret.bin").write_bytes(r_in.astype("<f8").tobytes())
    out_bin = tmp_path / "cpp_out.bin"
    d = subprocess.run([str(driver), str(tmp_path / "send.bin"), str(tmp_path / "ret.bin"),
                        str(out_bin), str(n), str(nch), str(FS), repr(rep["delay_used"]),
                        str(rep["polarity"]), str(gain), str(ceiling), "50", str(BLOCK)],
                       capture_output=True, text=True, timeout=120)
    assert d.returncode == 0, d.stderr
    cpp = np.frombuffer(out_bin.read_bytes(), dtype="<f8").reshape(n, nch)
    cpp_codes = np.clip(np.round(cpp * Q), -(2 ** 23), 2 ** 23 - 1).astype(np.int64)
    err = np.abs(cpp_codes - py_codes.astype(np.int64))
    stats = {"delay_used": rep["delay_used"], "polarity": rep["polarity"],
             "max_err_lsb": int(err.max()), "mean_err_lsb": float(err.mean()),
             "cpp_peak_dbfs": 20 * math.log10(max(float(np.abs(cpp).max()), 1e-12)),
             "cpp_rms_dbfs": 20 * math.log10(max(float(np.sqrt(np.mean(cpp ** 2))), 1e-12)),
             "py_monitor_peak_dbfs": rep["monitor_peak_dbfs"],
             "delta_peak_dbfs": rep["delta_peak_dbfs"]}
    print(f"\n[{gain:+g} dB pol {polarity:+d}] " + json.dumps(stats))
    return stats


def test_cpp_matches_diff_cli_trim_residual(tmp_path, driver):
    s = _run_case(tmp_path, driver, rms=0.1, polarity=1, gain=0, ceiling=-1.0, seed=1215)
    assert s["delay_used"] == DELAY and s["polarity"] == 1
    assert s["max_err_lsb"] <= 1, s
    # Residual of a +0.75 dB trim on -20 dBFS noise is about -40.9 dBFS: far from silence.
    assert -46.0 < s["cpp_rms_dbfs"] < -36.0, s


def test_cpp_matches_diff_cli_inverted_polarity_plus12(tmp_path, driver):
    s = _run_case(tmp_path, driver, rms=0.1, polarity=-1, gain=12, ceiling=-1.0, seed=7)
    assert s["delay_used"] == DELAY and s["polarity"] == -1
    assert s["max_err_lsb"] <= 1, s
    assert -34.0 < s["cpp_rms_dbfs"] < -24.0, s


def test_cpp_matches_diff_cli_brickwall_plus24(tmp_path, driver):
    s = _run_case(tmp_path, driver, rms=0.3, polarity=1, gain=24, ceiling=-6.0, seed=99)
    assert s["max_err_lsb"] <= 1, s
    # The unlimited boosted delta would be over 0 dBFS (6+ dB above the ceiling);
    # the limiter holds -6 dBFS.
    assert s["delta_peak_dbfs"] + 24.0 > 0.0, s
    assert -6.05 < s["cpp_peak_dbfs"] <= -6.0 + 1e-9, s
