"""Integration test for the slice 13 C++ VERIFY port's live entrypoint.

`cpp/expose/Verify.h` is header-only with no plugin target yet, so its live
caller is the standalone exe `cpp/tests/test_verify.cpp`. This test drives that
whole path the way a person would:

1. compile `test_verify.cpp` with the real compiler (MSVC via vcvars64, or
   g++ / clang++ when MSVC is absent; skipped only when no compiler exists),
2. run `cpp/tests/gen_verify_fixtures.py --out DIR` in a subprocess and run
   `test_verify DIR`: exit 0, every check passing, at least 20 checks,
3. read the C++ numbers the exe prints (THD dB at -1 dBFS per chain, foldback
   floor total / peak dBFS and peak Hz at the 19.1 kHz / 44.1 kHz probe) and
   compare them with values computed here straight from `expose_ref.verify`,
   not through the generator manifest, with magnitude checks (tanh(2x) THD over
   1 %, naive cubic 19.1k floor above -60 dBFS, identity floor below -200 dBFS),
4. tamper with the fixtures (THD dB of one tanh step +0.05 dB, one cubic floor
   total +1 dB, one tanh fold-bin level +1 dB, one probe stimulus sample +1e-9,
   the 3 kHz harmonic order count +1) and require exactly the 5 matching rows to
   FAIL while the other rows still PASS, so the exe is shown to read and check
   the Python numbers rather than pass blindly.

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
HEADER = os.path.join(ROOT, "cpp", "expose", "Verify.h")
SRC = os.path.join(CPP_TESTS, "test_verify.cpp")
GEN = os.path.join(CPP_TESTS, "gen_verify_fixtures.py")
REF_DIR = os.path.join(ROOT, "reference")

sys.path.insert(0, REF_DIR)
from expose_ref import verify as V  # noqa: E402

CHAINS = {
    "identity": lambda x: np.array(x, dtype=np.float64),
    "tanh": lambda x: np.tanh(2.0 * x),
    "hardclip": lambda x: np.clip(x, -0.3, 0.3),
    "cubic": lambda x: (lambda c: 1.5 * c - 0.5 * c ** 3)(np.clip(x, -1.0, 1.0)),
}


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
        bat = os.path.join(workdir, "build_verify.bat")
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
    m = re.search(r"RESULT (\d+)/(\d+)", out)
    assert m, "no RESULT line from test_verify:\n" + out + r.stderr
    rows = {}
    for ln in out.splitlines():
        if ln.startswith(("PASS ", "FAIL ")):
            name = ln[5:].split()[0]
            rows[name] = (ln[:4], ln)
    return r.returncode, int(m.group(1)), int(m.group(2)), rows


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    assert os.path.isfile(HEADER), f"missing {HEADER}"
    assert os.path.isfile(SRC), f"missing {SRC}"
    assert os.path.isfile(GEN), f"missing {GEN}"
    work = str(tmp_path_factory.mktemp("verify_cpp_live"))
    exe = os.path.join(work, "test_verify.exe" if os.name == "nt" else "test_verify")
    ok, log = _compile(SRC, exe, work)
    assert ok, "compile failed:\n" + log
    fx = os.path.join(work, "fx")
    g = subprocess.run([sys.executable, GEN, "--out", fx], capture_output=True, text=True, timeout=600)
    assert g.returncode == 0, g.stdout + g.stderr
    rc, npass, ntot, rows = _run(exe, fx)
    return {"work": work, "exe": exe, "fx": fx, "rc": rc, "npass": npass, "ntot": ntot, "rows": rows}


def test_exe_passes_generator_fixtures(built):
    assert built["rc"] == 0, f"exe exit {built['rc']}"
    assert built["ntot"] >= 20, f"only {built['ntot']} checks"
    assert built["npass"] == built["ntot"], f"{built['npass']}/{built['ntot']}"
    fails = [n for n, (s, _) in built["rows"].items() if s != "PASS"]
    assert not fails, fails


def test_exe_numbers_match_fresh_python_reference(built):
    rows = built["rows"]
    table = []
    for chain, proc in CHAINS.items():
        # THD at the last (-1 dBFS) 1 kHz / 48 kHz step, straight from expose_ref.verify.
        _, r = V.thd_sweep(proc, 48000)[-1]
        m = re.search(r"@-1dBFS cpp (\S+) dB / (\S+) %", rows["thd." + chain][1])
        assert m, rows["thd." + chain][1]
        cpp_db, cpp_pct = float(m.group(1)), float(m.group(2))
        if r.thd_db is not None and r.thd_db > -200.0:
            # exe prints %.4f; real C++ vs Python gap is under 2e-5 dB.
            assert abs(cpp_db - r.thd_db) <= 1e-4, (chain, cpp_db, r.thd_db)
            assert abs(cpp_pct / r.thd_pct - 1.0) <= 1e-3, (chain, cpp_pct, r.thd_pct)
        else:
            assert not (cpp_db > -200.0), (chain, cpp_db, r.thd_db)
        # Foldback probe 19.1 kHz at 44.1 kHz.
        fb = V.foldback_probe(proc, 44100, 19100, -1.0)
        m = re.search(r"cpp tot (\S+) pk (\S+) @(\S+) Hz", rows["floor_total." + chain][1])
        assert m, rows["floor_total." + chain][1]
        tot, pk, hz = float(m.group(1)), float(m.group(2)), float(m.group(3))
        if fb.floor_total_dbfs > -200.0:
            assert abs(tot - fb.floor_total_dbfs) <= 0.006, (chain, tot, fb.floor_total_dbfs)
            assert abs(pk - fb.floor_peak_dbfs) <= 0.006, (chain, pk, fb.floor_peak_dbfs)
            assert hz == round(fb.floor_peak_hz), (chain, hz, fb.floor_peak_hz)
        else:
            assert tot < -200.0, (chain, tot, fb.floor_total_dbfs)
        table.append((chain, cpp_db, r.thd_db, tot, fb.floor_total_dbfs, hz, fb.floor_peak_hz))
    for row in table:
        print("%-9s THD cpp %10.4f py %s | floor cpp %8.2f py %8.2f | peak Hz cpp %s py %s" % row)
    t = {c[0]: c for c in table}
    # Magnitudes from how the chains are built, not just "differs".
    _, rt = V.thd_sweep(CHAINS["tanh"], 48000)[-1]
    assert rt.thd_pct > 1.0
    assert t["cubic"][3] > -60.0, t["cubic"]
    # 3rd-order product of 19.1 kHz folds to 3*19100 - 44100 = 13200 Hz.
    assert t["cubic"][5] == 13200.0, t["cubic"]
    assert t["identity"][3] < -200.0, t["identity"]
    assert t["cubic"][3] - t["identity"][3] > 100.0


def _edit_manifest(path, key, fn):
    lines = open(path, encoding="ascii").read().splitlines()
    hit = 0
    for i, ln in enumerate(lines):
        tok = ln.split()
        if tok and tok[0] == key:
            lines[i] = " ".join([tok[0]] + fn(tok[1:]))
            hit += 1
    assert hit == 1, (key, hit)
    open(path, "w", encoding="ascii").write("\n".join(lines) + "\n")


def test_tampered_fixtures_fail_exactly_the_matching_rows(built):
    fx = os.path.join(built["work"], "fx_tampered")
    shutil.copytree(built["fx"], fx)
    man = os.path.join(fx, "manifest.txt")
    # 1. THD dB of the -1 dBFS tanh step +0.05 dB (tol 0.01).
    _edit_manifest(man, "thd.tanh.6", lambda t: t[:3] + [repr(float(t[3]) + 0.05)])
    # 2. cubic floor total at 19.1k / 44.1k +1 dB (tol 0.5).
    _edit_manifest(man, "fb.cubic.44100.19100", lambda t: [t[0], repr(float(t[1]) + 1.0)] + t[2:])
    # 3. one tanh fold-bin level +1 dB (tol 0.5): the first above the -200 dB floor.
    keys = [ln.split() for ln in open(man, encoding="ascii") if ln.startswith("fb.tanh.48000.19100.alias.")]
    key = next(k[0] for k in keys if float(k[2]) > -150.0)
    _edit_manifest(man, key, lambda t: [t[0], repr(float(t[1]) + 1.0)])
    # 4. probe stimulus sample 1000 +1e-9 (tol 1e-12).
    pb = os.path.join(fx, "stim_probe.bin")
    p = np.fromfile(pb, dtype="<f8")
    p[1000] += 1e-9
    p.astype("<f8").tofile(pb)
    # 5. 3 kHz in-band harmonic order count +1.
    _edit_manifest(man, "thd3k", lambda t: t[:2] + [str(int(t[2]) + 1)] + t[3:])

    rc, npass, ntot, rows = _run(built["exe"], fx)
    expect_fail = {"thd.tanh", "floor_total.cubic", "alias_bins.tanh", "stimulus.probe", "thd3k.harmonic_cut"}
    got_fail = {n for n, (s, _) in rows.items() if s == "FAIL"}
    print(f"tampered {key}; RESULT {npass}/{ntot}; FAIL rows {sorted(got_fail)}")
    assert rc == 1
    assert got_fail == expect_fail, (sorted(got_fail), sorted(expect_fail))
    assert ntot == built["ntot"] and npass == ntot - len(expect_fail)
