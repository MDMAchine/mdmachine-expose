"""Integration test for the slice 12 C++ fixture suite's live entrypoints.

`cpp/expose/Fixtures.h` is header-only with no plugin target yet, so its live
caller is the standalone exe `cpp/tests/test_fixture_suite.cpp`, and the live
Python entrypoint for the same fixtures is `python -m expose_ref.fixtures_cli`.
This test drives both the way a person would:

1. compile `test_fixture_suite.cpp` with the real compiler (MSVC via vcvars64,
   or g++ / clang++ when MSVC is absent; skipped only when no compiler exists),
2. run `cpp/tests/gen_fixture_suite_fixtures.py --out DIR` in a subprocess and
   run `test_fixture_suite DIR`: exit 0, every check passing, at least 62,
3. run the generator again with a seed it does not use by default and require
   the exe to pass every check on it too (Fixtures.h tracks the Python
   pipeline on new numbers, not just on the seed it was tuned on),
4. run the live CLI `python -m expose_ref.fixtures_cli` on that same seed and
   require its 24-bit WAVs to carry the very Send/Return the C++ exe just
   reproduced (scaled from rms 0.25 to the CLI's 0.1, within 24-bit
   quantisation), while a CLI run one seed off is far away (> 0.05),
5. tamper with the fresh set (one Return sample nudged by 1e-8, one Python
   calibrate delay +0.5, one polarity flipped, one Send LUFS +0.05) and require
   exactly those four rows to FAIL while the rest still PASS, so the exe is
   shown to read and check the Python numbers rather than pass blindly.

A missing header, test source or generator is a FAIL, not a skip.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CPP_TESTS = os.path.join(ROOT, "cpp", "tests")
HEADER = os.path.join(ROOT, "cpp", "expose", "Fixtures.h")
SRC = os.path.join(CPP_TESTS, "test_fixture_suite.cpp")
GEN = os.path.join(CPP_TESTS, "gen_fixture_suite_fixtures.py")
REF_DIR = os.path.join(ROOT, "reference")

sys.path.insert(0, REF_DIR)
from expose_ref.match_cli import read_wav  # noqa: E402

NAMES = ("trim", "delay", "invert", "tanh")
FRESH_SEED = 4242          # the generator's default is 1215
EXE_RMS, CLI_RMS = 0.25, 0.1
TANH_DRIVE = 2.0
Q24 = 2.0 ** -23           # one 24-bit step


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
    inc = os.path.join(ROOT, "cpp")
    if os.name == "nt" and (shutil.which("cl") or _find_vcvars()):
        vc = _find_vcvars()
        bat = os.path.join(workdir, "build_fixture_suite.bat")
        with open(bat, "w") as f:
            f.write("@echo off\n")
            if not shutil.which("cl"):
                f.write(f'call "{vc}" >nul || exit /b 9\n')
            f.write(f'cl /nologo /std:c++17 /O2 /EHsc /I "{inc}" /Fe:"{exe}" "{src}"\n')
        r = subprocess.run(["cmd", "/c", bat], cwd=workdir, capture_output=True, text=True, timeout=900)
        return r.returncode == 0 and os.path.exists(exe), r.stdout + r.stderr
    for cxx in ("g++", "clang++"):
        if shutil.which(cxx):
            r = subprocess.run([cxx, "-std=c++17", "-O2", "-I", inc, "-o", exe, src],
                               cwd=workdir, capture_output=True, text=True, timeout=900)
            return r.returncode == 0 and os.path.exists(exe), r.stdout + r.stderr
    pytest.skip("no C++ compiler (MSVC, g++ or clang++) on this machine")


def _gen(out, seed=None):
    cmd = [sys.executable, GEN, "--out", out] + ([] if seed is None else ["--seed", str(seed)])
    g = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    assert g.returncode == 0, g.stdout + g.stderr


def _run(exe, fx):
    r = subprocess.run([exe, fx], capture_output=True, text=True, timeout=900)
    out = r.stdout
    print(out)
    m = re.search(r"RESULT (\d+)/(\d+) PASS", out)
    assert m, "no RESULT line from test_fixture_suite:\n" + out + r.stderr
    # Rows are "%-4s %-34s got=..."; the check name is everything before " got=".
    rows = [(ln[:4], ln[5:].split(" got=")[0].strip())
            for ln in out.splitlines() if ln.startswith(("PASS ", "FAIL "))]
    return r.returncode, int(m.group(1)), int(m.group(2)), rows


def _f64(path):
    return np.fromfile(path, dtype="<f8")


def _set_ref(fx, name, key, fn):
    p = os.path.join(fx, "manifest.txt")
    lines = open(p).read().splitlines()
    hits = 0
    for i, ln in enumerate(lines):
        parts = ln.split()
        if parts[:3] == ["ref", name, key]:
            lines[i] = f"ref {name} {key} {fn(float(parts[3])):.17g}"
            hits += 1
    assert hits == 1, f"ref {name} {key} not found once in manifest"
    with open(p, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def _cli(out, seed):
    r = subprocess.run([sys.executable, "-m", "expose_ref.fixtures_cli", out, "--seed", str(seed)],
                       cwd=REF_DIR, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)


def _cli_vs_exe_arrays(cli_dir, man, fx):
    """Max |CLI WAV - expected| per (fixture, side), expected from the exe-verified f64 arrays."""
    errs = {}
    rows = {row["name"]: row for row in man["fixtures"]}
    for name in NAMES:
        send = _f64(os.path.join(fx, f"{name}_send.f64"))
        ret = _f64(os.path.join(fx, f"{name}_ret.f64"))
        k = CLI_RMS / EXE_RMS
        want_send = k * send
        # trim/delay/invert are linear in the Send level; tanh is not, so its
        # Return is rebuilt from the (verified) Send at the CLI level.
        want_ret = np.tanh(TANH_DRIVE * want_send) / TANH_DRIVE if name == "tanh" else k * ret
        s, fs_s = read_wav(os.path.join(cli_dir, rows[name]["send"]))
        r, fs_r = read_wav(os.path.join(cli_dir, rows[name]["return"]))
        assert fs_s == fs_r == man["sample_rate"] == 48000
        assert len(s) == len(r) == len(send) == man["frames"], (name, len(s), len(send))
        errs[(name, "send")] = float(np.max(np.abs(s - want_send)))
        errs[(name, "ret")] = float(np.max(np.abs(r - want_ret)))
    return errs


def test_cpp_fixture_suite_exe_and_cli_end_to_end(tmp_path):
    assert os.path.isfile(HEADER), f"C++ fixture port missing: {HEADER}"
    assert os.path.isfile(SRC), f"C++ fixture-suite entrypoint missing: {SRC}"
    assert os.path.isfile(GEN), f"fixture generator missing: {GEN}"

    exe = str(tmp_path / ("test_fixture_suite.exe" if os.name == "nt" else "test_fixture_suite"))
    ok, log = _compile(SRC, exe, str(tmp_path))
    assert ok, "compile failed:\n" + log[-3000:]

    # 2. Generator fixtures (default seed): every check passes.
    fx = str(tmp_path / "fx")
    _gen(fx)
    rc, passed, total, rows = _run(exe, fx)
    assert rc == 0 and passed == total, f"C++ exe on generator fixtures: {passed}/{total}, exit {rc}"
    assert total >= 62, f"only {total} checks ran"
    assert len(rows) == total and all(st == "PASS" for st, _ in rows), rows

    # 3. A seed the generator never uses by default: still all pass, and the data really changed.
    fresh = str(tmp_path / "fx_fresh")
    _gen(fresh, FRESH_SEED)
    moved = float(np.max(np.abs(_f64(os.path.join(fresh, "trim_send.f64")) - _f64(os.path.join(fx, "trim_send.f64")))))
    assert moved > 0.1, f"seed {FRESH_SEED} gave the same Send as the default seed (max diff {moved})"
    rc, passed, total2, rows = _run(exe, fresh)
    assert rc == 0 and passed == total2 == total, f"C++ exe on seed {FRESH_SEED}: {passed}/{total2}, exit {rc}"

    # 4. Live CLI on the same seed writes the arrays the exe just reproduced.
    cli_dir = str(tmp_path / "cli")
    man = _cli(cli_dir, FRESH_SEED)
    assert [row["name"] for row in man["fixtures"]] == list(NAMES)
    params = {row["name"]: row["params"] for row in man["fixtures"]}
    assert params["trim"]["trim_db"] == 0.75 and params["tanh"]["drive"] == TANH_DRIVE, params
    errs = _cli_vs_exe_arrays(cli_dir, man, fresh)
    for key, e in errs.items():
        print(f"CLI vs exe-verified array {key}: max |diff| = {e:.3g} (limit {2 * Q24:.3g})")
    worst = max(errs.values())
    assert worst <= 2 * Q24, f"CLI WAVs differ from the exe-verified arrays by {worst:.3g}: {errs}"
    off = str(tmp_path / "cli_off")
    man_off = _cli(off, FRESH_SEED + 1)
    errs_off = _cli_vs_exe_arrays(off, man_off, fresh)
    print(f"CLI one seed off: min max|diff| = {min(errs_off.values()):.3g}")
    assert min(errs_off.values()) > 0.05, f"CLI comparison cannot tell seeds apart: {errs_off}"

    # 5. Tampered fresh fixtures: exactly the touched rows fail.
    bad = str(tmp_path / "fx_bad")
    shutil.copytree(fresh, bad)
    p = os.path.join(bad, "delay_ret.f64")
    y = _f64(p)
    y[1000] += 1e-8                      # limit is 1e-9
    y.tofile(p)
    _set_ref(bad, "invert", "cal_delay", lambda v: v + 0.5)      # limit 0.02
    _set_ref(bad, "tanh", "cal_polarity", lambda v: -v)
    _set_ref(bad, "trim", "lufs_send", lambda v: v + 0.05)       # limit 0.01
    rc, passed, total3, rows = _run(exe, bad)
    expect_fail = {
        "delay ret == python",
        "invert cal delay vs python",
        "tanh cal polarity",
        "trim lufs send vs python",
    }
    failed = {name for st, name in rows if st == "FAIL"}
    assert rc != 0, "exe exited 0 on tampered fixtures"
    assert len(rows) == total3 == total, f"tampered run printed {len(rows)} rows of {total3}"
    assert failed == expect_fail, f"tampered run FAIL rows {sorted(failed)}, expected {sorted(expect_fail)}"
    assert passed == total3 - len(expect_fail), f"tampered run {passed}/{total3}"
