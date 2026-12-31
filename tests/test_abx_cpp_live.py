"""Integration test for the slice 9 C++ ABX port's live entrypoint.

`cpp/expose/Abx.h` is header-only with no plugin target yet, so its live
caller is the standalone exe `cpp/tests/test_abx.cpp`. This test drives that
whole path the way a person would:

1. compile `test_abx.cpp` with the real compiler (MSVC via vcvars64, or
   g++ / clang++ when MSVC is absent; skipped only when no compiler exists),
2. run `cpp/tests/gen_abx_fixtures.py --out DIR` in a subprocess and run
   `test_abx DIR`: exit 0, every check passing, at least 14 checks,
3. build a second fixture set here, straight from `expose_ref.abx`, with seeds,
   a simulated listener and crossfade cases the generator never uses, and
   require the exe to pass every check on it too (so the C++ port matches the
   Python reference beyond the generator's hand-picked cases),
4. tamper with that second set (one X flipped in a 1000-trial order, one
   correct_so_far bumped in the trial log, one crossfade sample nudged by
   1e-9, one exact p numerator off by one) and require exactly the matching
   rows to FAIL while the rest still PASS, so the exe's comparisons are shown
   to read and check the Python numbers rather than pass blindly.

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
HEADER = os.path.join(ROOT, "cpp", "expose", "Abx.h")
SRC = os.path.join(CPP_TESTS, "test_abx.cpp")
GEN = os.path.join(CPP_TESTS, "gen_abx_fixtures.py")
REF_DIR = os.path.join(ROOT, "reference")

sys.path.insert(0, REF_DIR)
from expose_ref.abx import AbxSession, crossfade  # noqa: E402

# Different from gen_abx_fixtures.SEEDS = [0, 1, 42, 1215, 2**32 + 7, 2**64 - 1].
FRESH_SEEDS = [7, 99, 31337, 2**31 - 1, 2**40 + 3, 123456789012345678]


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
        bat = os.path.join(workdir, "build_abx.bat")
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


def _run(exe, fx):
    r = subprocess.run([exe, fx], capture_output=True, text=True, timeout=600)
    out = r.stdout
    print(out)
    m = re.search(r"(\d+)/(\d+) checks passed", out)
    assert m, "no summary line from test_abx:\n" + out + r.stderr
    # Table rows are "%-6s %-46s %s"; long names overflow the column, so keep whole lines.
    rows = [(ln[:4], ln[7:]) for ln in out.splitlines() if ln.startswith(("PASS ", "FAIL "))]
    return r.returncode, int(m.group(1)), int(m.group(2)), rows


def _guess(i, x):
    # Not the generator's listener (wrong on i%4 / i%7): wrong on i%3 and i%5.
    wrong = (i % 3 == 0) or (i % 5 == 0)
    return ("B" if x == "A" else "A") if wrong else x


def _write_fresh(src_fx, fx):
    """Second fixture set from expose_ref.abx with new seeds, listener and fades."""
    os.makedirs(fx)
    shutil.copy(os.path.join(src_fx, "pvals.txt"), fx)
    with open(os.path.join(fx, "order.txt"), "w") as f:
        for seed in FRESH_SEEDS:
            s = AbxSession(seed)
            xs = []
            for _ in range(1000):
                xs.append(s.new_trial())
                s.answer("A")
            f.write(f"{seed} {''.join(xs)}\n")
    with open(os.path.join(fx, "log.txt"), "w") as f:
        for seed in FRESH_SEEDS:
            s = AbxSession(seed)
            for i in range(1, 61):
                x = s.new_trial()
                e = s.answer(_guess(i, x))
                f.write(f"{seed} {e.index} {e.x} {e.guess} {int(e.correct)} {e.correct_so_far} {e.p_value.hex()}\n")
    rng = np.random.default_rng(20261215)
    fs, n = 44100, 7000
    t = np.arange(n) / fs
    cases = [
        ("chirp_noise", 0.7 * np.sin(2 * np.pi * (200.0 + 3000.0 * t) * t), 0.2 * rng.standard_normal(n), 300, 1500),
        ("min_len", 0.9 * rng.standard_normal(n), 0.9 * rng.standard_normal(n), 6000, 2),
        ("long", 0.6 * np.cos(2 * np.pi * 97.0 * t), 0.6 * np.sin(2 * np.pi * 5003.0 * t), 1, 5000),
    ]
    with open(os.path.join(fx, "xfade.txt"), "w") as f:
        for name, a, b, start, length in cases:
            y = crossfade(a, b, start, length)
            for tag, arr in (("a", a), ("b", b), ("y", y)):
                np.asarray(arr, dtype="<f8").tofile(os.path.join(fx, f"xf_{name}_{tag}.f64"))
            f.write(f"{name} {n} {start} {length}\n")
    return cases


def _tamper(fx):
    # 1. order: flip the 500th X of the 3rd seed.
    p = os.path.join(fx, "order.txt")
    lines = open(p).read().splitlines()
    seed, xs = lines[2].split()
    xs = xs[:499] + ("B" if xs[499] == "A" else "A") + xs[500:]
    lines[2] = f"{seed} {xs}"
    open(p, "w").write("\n".join(lines) + "\n")
    # 2. log: bump correct_so_far on row 100.
    p = os.path.join(fx, "log.txt")
    lines = open(p).read().splitlines()
    parts = lines[99].split()
    parts[5] = str(int(parts[5]) + 1)
    lines[99] = " ".join(parts)
    open(p, "w").write("\n".join(lines) + "\n")
    # 3. crossfade: nudge one mid-fade output sample by 1e-9 (limit is 1e-12).
    p = os.path.join(fx, "xf_chirp_noise_y.f64")
    y = np.fromfile(p, dtype="<f8")
    y[1000] += 1e-9
    y.tofile(p)
    # 4. p-values: exact numerator off by one on the (16, 12) row.
    p = os.path.join(fx, "pvals.txt")
    lines = open(p).read().splitlines()
    for i, ln in enumerate(lines):
        n, k, num, den, hx = ln.split()
        if (n, k) == ("16", "12"):
            lines[i] = f"{n} {k} {int(num) + 1} {den} {hx}"
    open(p, "w").write("\n".join(lines) + "\n")


def test_cpp_abx_exe_end_to_end(tmp_path):
    assert os.path.isfile(HEADER), f"C++ ABX port missing: {HEADER}"
    assert os.path.isfile(SRC), f"C++ ABX test entrypoint missing: {SRC}"
    assert os.path.isfile(GEN), f"fixture generator missing: {GEN}"

    exe = str(tmp_path / ("test_abx.exe" if os.name == "nt" else "test_abx"))
    ok, log = _compile(SRC, exe, str(tmp_path))
    assert ok, "compile failed:\n" + log[-3000:]

    # 1. Generator fixtures: every check passes.
    fx = str(tmp_path / "fx")
    g = subprocess.run([sys.executable, GEN, "--out", fx], capture_output=True, text=True, timeout=600)
    assert g.returncode == 0, g.stdout + g.stderr
    rc, passed, total, rows = _run(exe, fx)
    assert rc == 0 and passed == total, f"C++ exe on generator fixtures: {passed}/{total}, exit {rc}"
    assert total >= 14, f"only {total} checks ran"
    assert len(rows) == total and all(st == "PASS" for st, _ in rows), rows

    # 2. Fresh fixtures built here from the Python reference: still all pass.
    fresh = str(tmp_path / "fx_fresh")
    cases = _write_fresh(fx, fresh)
    for name, a, b, start, length in cases:
        y = crossfade(a, b, start, length)
        assert np.max(np.abs(y - a)) > 0.1, f"{name}: fade does not change the signal"
    rc, passed, total2, rows = _run(exe, fresh)
    assert rc == 0 and passed == total2 == total, f"C++ exe on fresh Python fixtures: {passed}/{total2}, exit {rc}"

    # 3. Tampered fresh fixtures: exactly the touched rows fail.
    bad = str(tmp_path / "fx_bad")
    shutil.copytree(fresh, bad)
    _tamper(bad)
    rc, passed, total3, rows = _run(exe, bad)
    expect_fail = {
        "seeded X order == Python (6 seeds x 1000)",
        "trial log == Python (6 seeds x 60, p bitwise)",
        "offline crossfade == Python (3 cases)",
        "streaming fader == Python (blk 1/64/517)",
        "exact p rational == Python, n=1..30 all k",
    }
    fail_lines = [txt for st, txt in rows if st == "FAIL"]
    failed = {name for name in expect_fail if any(txt.startswith(name) for txt in fail_lines)}
    assert rc != 0, "exe exited 0 on tampered fixtures"
    assert len(rows) == total3 == total, f"tampered run printed {len(rows)} rows of {total3}"
    assert failed == expect_fail and len(fail_lines) == len(expect_fail),         f"tampered run FAIL rows {fail_lines}, expected {sorted(expect_fail)}"
    assert passed == total3 - len(expect_fail), f"tampered run {passed}/{total3}"
