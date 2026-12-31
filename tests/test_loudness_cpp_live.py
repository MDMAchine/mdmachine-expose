"""Integration test for the slice 8 C++ loudness port's live entrypoint.

`cpp/expose/Loudness.h` is header-only with no plugin target yet, so its live
caller is the standalone exe `cpp/tests/test_loudness.cpp`. This test drives
that whole path the way a person would:

1. compile `test_loudness.cpp` with the real compiler (MSVC via vcvars64, or
   g++ / clang++ when MSVC is absent; skipped only when no compiler exists),
2. run `cpp/tests/gen_loudness_fixtures.py --out DIR` in a subprocess,
3. run `test_loudness DIR` and require exit 0 with every check passing
   (at least 36 checks),
4. independently of the exe's own verdict, parse the C++ numbers it prints and
   check them against `expose_ref.loudness` recomputed here from the raw
   fixture samples:
   * EBU Tech 3341 rows: every C++ error within 0.1 LU of spec,
   * per fixture pair: C++ L_send / L_return within 1e-3 LU of the Python
     reference, C++ latched trim within 0.005 dB of `measure_static_trim`,
   * the Return scaled by the C++ trim lands within 0.01 LU of the Send,
5. run the exe again on a gate-edge pair built here (quiet blocks 12.2 dB
   under loud ones, kept by a -10 LU relative gate, dropped by -9 LU) and
   require C++ to match the Python reference on it too.

A missing header or test source is a FAIL, not a skip.
"""
import glob
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CPP_TESTS = os.path.join(ROOT, "cpp", "tests")
HEADER = os.path.join(ROOT, "cpp", "expose", "Loudness.h")
SRC = os.path.join(CPP_TESTS, "test_loudness.cpp")
GEN = os.path.join(CPP_TESTS, "gen_loudness_fixtures.py")
REF_DIR = os.path.join(ROOT, "reference")

sys.path.insert(0, REF_DIR)
from expose_ref.loudness import integrated_loudness, measure_static_trim  # noqa: E402


def _find_vcvars():
    pats = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
    ]
    for p in pats:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[-1]
    return None


def _compile(src, exe, workdir):
    """Build src into exe. Returns (ok, log); skips when no compiler is found."""
    if os.name == "nt" and (shutil.which("cl") or _find_vcvars()):
        vc = _find_vcvars()
        bat = os.path.join(workdir, "build_loudness.bat")
        with open(bat, "w") as f:
            f.write("@echo off\n")
            if not shutil.which("cl"):
                f.write(f'call "{vc}" >nul || exit /b 9\n')
            f.write(f'cl /nologo /std:c++17 /O2 /EHsc /W4 /Fe:"{exe}" "{src}"\n')
        r = subprocess.run(["cmd", "/c", bat], cwd=workdir, capture_output=True, text=True, timeout=600)
        return r.returncode == 0 and os.path.exists(exe), r.stdout + r.stderr
    for cxx in ("g++", "clang++"):
        if shutil.which(cxx):
            r = subprocess.run([cxx, "-std=c++17", "-O2", "-o", exe, src],
                               cwd=workdir, capture_output=True, text=True, timeout=600)
            return r.returncode == 0 and os.path.exists(exe), r.stdout + r.stderr
    pytest.skip("no C++ compiler (MSVC, g++ or clang++) on this machine")


def _read_manifest(fx):
    pairs = []
    with open(os.path.join(fx, "manifest.txt")) as f:
        for line in f:
            if not line.strip():
                continue
            name, fs, nch, n, w0, wl, wts, ls, lr, trim = line.split()
            pairs.append(dict(name=name, fs=int(fs), nch=int(nch), n=int(n), w0=int(w0), wl=int(wl),
                              wts=[float(w) for w in wts.split(",")]))
    return pairs


def _load(fx, name, kind, nch, n):
    return np.fromfile(os.path.join(fx, f"{name}_{kind}.f64"), dtype="<f8").reshape(nch, n)


def test_cpp_loudness_exe_end_to_end(tmp_path):
    assert os.path.isfile(HEADER), f"C++ loudness port missing: {HEADER}"
    assert os.path.isfile(SRC), f"C++ loudness test entrypoint missing: {SRC}"
    assert os.path.isfile(GEN), f"fixture generator missing: {GEN}"

    exe = str(tmp_path / ("test_loudness.exe" if os.name == "nt" else "test_loudness"))
    ok, log = _compile(SRC, exe, str(tmp_path))
    assert ok, "compile failed:\n" + log[-3000:]

    fx = str(tmp_path / "fx")
    g = subprocess.run([sys.executable, GEN, "--out", fx], capture_output=True, text=True, timeout=600)
    assert g.returncode == 0, g.stdout + g.stderr

    r = subprocess.run([exe, fx], capture_output=True, text=True, timeout=600)
    out = r.stdout
    print(out)
    m = re.search(r"(\d+) / (\d+) checks passed", out)
    assert m, "no summary line from test_loudness:\n" + out + r.stderr
    passed, total = int(m.group(1)), int(m.group(2))
    assert r.returncode == 0 and passed == total, f"C++ exe: {passed}/{total} checks passed, exit {r.returncode}"
    assert total >= 36, f"only {total} checks ran"
    assert not re.search(r"^FAIL ", out, re.M)

    # EBU Tech 3341 rows printed by the exe: every error within 0.1 LU.
    errs = [float(e) for e in re.findall(r"\(spec -?\d+\.\d+, err (-?\d+\.\d+)\)", out)]
    assert len(errs) >= 6, f"expected >= 6 EBU 3341 rows, got {len(errs)}"
    assert max(abs(e) for e in errs) <= 0.1, f"EBU 3341 errors {errs}"

    # Per pair: C++ numbers vs the Python reference recomputed here from the samples.
    pairs = _read_manifest(fx)
    assert len(pairs) == 3
    for p in pairs:
        nm = re.escape(p["name"])
        ms = re.search(nm + r" fs \d+ ch \d+: C\+\+ (-?\d+\.\d+)", out)
        mr = re.search(r"^PASS\s+C\+\+ vs Python L_return.*?" + nm + r": C\+\+ (-?\d+\.\d+)", out, re.M)
        mt = re.search(nm + r": C\+\+ ([+-]\d+\.\d+) dB", out)
        assert ms and mr and mt, f"{p['name']}: C++ numbers not found in exe output"
        c_send, c_ret, c_trim = float(ms.group(1)), float(mr.group(1)), float(mt.group(1))

        send = _load(fx, p["name"], "send", p["nch"], p["n"])
        ret = _load(fx, p["name"], "ret", p["nch"], p["n"])
        s0, s1 = p["w0"] / p["fs"], (p["w0"] + p["wl"]) / p["fs"]
        py_send = integrated_loudness(send, p["fs"], s0, s1, p["wts"])
        py_ret = integrated_loudness(ret, p["fs"], s0, s1, p["wts"])
        py_trim = measure_static_trim(send, ret, p["fs"], s0, p["wl"] / p["fs"], p["wts"])
        assert abs(c_send - py_send) <= 1e-3, f"{p['name']} L_send C++ {c_send} vs Py {py_send}"
        assert abs(c_ret - py_ret) <= 1e-3, f"{p['name']} L_ret C++ {c_ret} vs Py {py_ret}"
        assert abs(c_trim - py_trim) <= 0.005, f"{p['name']} trim C++ {c_trim} vs Py {py_trim}"
        trimmed = integrated_loudness(ret * 10.0 ** (c_trim / 20.0), p["fs"], s0, s1, p["wts"])
        assert abs(trimmed - py_send) <= 0.01, f"{p['name']} trimmed Return {trimmed} vs Send {py_send}"

    # Gate-edge pair (the generator's pairs sit far from the relative gate, so a
    # gate moved by 1 LU slipped through): 1 kHz sine alternating 1 s loud /
    # 1 s quiet at -12.2 dB. Mean power over the window is about -2.7 dB re
    # loud, so a -10 LU gate sits near -12.7 dB (quiet blocks kept) and a -9 LU
    # gate near -11.7 dB (quiet blocks dropped, L moves about 2.4 LU).
    fs, nch, n = 48000, 2, 5 * 48000
    t = np.arange(n) / fs
    amp = np.where((np.arange(n) // fs) % 2 == 0, 0.25, 0.25 * 10.0 ** (-12.2 / 20.0))
    send = np.ascontiguousarray(np.vstack([amp * np.sin(2 * np.pi * 1000.0 * t)] * nch), dtype="<f8")
    ret = np.ascontiguousarray(send * 0.8, dtype="<f8")
    w0, wl, wts = fs // 2, 4 * fs, [1.0, 1.0]
    s0, s1 = w0 / fs, (w0 + wl) / fs
    py_send = integrated_loudness(send, fs, s0, s1, wts)
    py_ret = integrated_loudness(ret, fs, s0, s1, wts)
    py_trim = measure_static_trim(send, ret, fs, s0, wl / fs, wts)
    loud_only = integrated_loudness(send[:, :fs], fs)
    assert py_send < loud_only - 2.0, f"gate pair does not exercise the gate: {py_send} vs loud {loud_only}"

    gx = str(tmp_path / "fx_gate")
    os.makedirs(gx)
    shutil.copy(os.path.join(fx, "coeffs.txt"), gx)
    send.tofile(os.path.join(gx, "gate_send.f64"))
    ret.tofile(os.path.join(gx, "gate_ret.f64"))
    with open(os.path.join(gx, "manifest.txt"), "w") as f:
        f.write(f"gate {fs} {nch} {n} {w0} {wl} {','.join(repr(w) for w in wts)} "
                f"{py_send!r} {py_ret!r} {py_trim!r}\n")
    r2 = subprocess.run([exe, gx], capture_output=True, text=True, timeout=600)
    out2 = r2.stdout
    print(out2)
    fails = [ln for ln in out2.splitlines() if ln.startswith("FAIL ")]
    # The exe expects exactly its 3 generator pairs; with 1 pair only that row may fail.
    assert len(fails) == 1 and "fixture pairs present" in fails[0], "gate-edge run failures:\n" + "\n".join(fails)
    ms = re.search(r"gate fs \d+ ch \d+: C\+\+ (-?\d+\.\d+)", out2)
    mt = re.search(r"gate: C\+\+ ([+-]\d+\.\d+) dB", out2)
    assert ms and mt, "gate pair numbers not found in exe output"
    assert abs(float(ms.group(1)) - py_send) <= 1e-3, f"gate L_send C++ {ms.group(1)} vs Py {py_send}"
    assert abs(float(mt.group(1)) - py_trim) <= 0.005, f"gate trim C++ {mt.group(1)} vs Py {py_trim}"
