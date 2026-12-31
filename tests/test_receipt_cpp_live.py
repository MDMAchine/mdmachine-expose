"""Integration test for the slice 15 C++ Verification Receipt JSON port's live entrypoint.

`cpp/expose/Receipt.h` is header-only with no plugin target yet, so its live
caller is the standalone exe `cpp/tests/test_receipt.cpp`. This test drives
that whole path the way a person would:

1. compile `test_receipt.cpp` with the real compiler (MSVC via vcvars64, or
   g++ / clang++ when MSVC is absent; skipped only when no compiler exists),
2. run `cpp/tests/gen_receipt_fixtures.py --out DIR` in a subprocess and run
   `test_receipt DIR`: exit 0, every check passing, at least 17 checks,
3. build a second fixture set here, straight from `expose_ref.receipt`, with a
   seed (777), length (2.5 s) and an extra 44.1 kHz recorded pair the generator
   never uses, and require the exe to pass every check on it too,
4. read the receipt JSON files the exe itself writes (`<case>.cpp.json`) and
   compare them to Python's `receipt_json` with `json.loads`: same keys in the
   same order, same value types, same strings, headline numbers in tolerance,
5. tamper with that second set's Python leaves (chain_name string changed,
   delay latency +0.05 samples, one invert key renamed, tanh THD +0.01 %) and
   require exactly the matching rows to FAIL while the rest still PASS, so the
   exe's comparisons are shown to read and check the Python numbers.

A missing header or test source is a FAIL, not a skip.
"""
import glob
import importlib.util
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
HEADER = os.path.join(ROOT, "cpp", "expose", "Receipt.h")
SRC = os.path.join(CPP_TESTS, "test_receipt.cpp")
GEN = os.path.join(CPP_TESTS, "gen_receipt_fixtures.py")
REF_DIR = os.path.join(ROOT, "reference")

sys.path.insert(0, REF_DIR)
from expose_ref import fixtures as F  # noqa: E402
from expose_ref.receipt import receipt_json  # noqa: E402

FRESH_SEED = 777          # generator uses 1215
FRESH_SECONDS = 2.5       # generator uses 3.5
CANON = ("trim", "delay", "invert", "tanh", "lp_stereo")
ROW_RE = re.compile(r"^(PASS|FAIL)\s+(\S+)")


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
        bat = os.path.join(workdir, "build_receipt.bat")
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
    r = subprocess.run([exe, fx], capture_output=True, text=True, timeout=900)
    rows = {}
    for line in r.stdout.splitlines():
        m = ROW_RE.match(line)
        if m:
            rows[m.group(2)] = m.group(1)
    return r.returncode, rows, r.stdout + r.stderr


def _load_gen():
    spec = importlib.util.spec_from_file_location("gen_receipt_fixtures", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fresh_cases(gen):
    """(name, send[n,ch], ret[n,ch], fs, process_key or None) built from expose_ref, not the generator's cases."""
    out = []
    suite = F.make_suite(seed=FRESH_SEED, seconds=FRESH_SECONDS)
    fs = suite["trim"].fs
    for nm in F.FIXTURE_NAMES:
        fx = suite[nm]
        out.append((nm, np.asarray(fx.send)[:, None], np.asarray(fx.ret)[:, None], fs,
                    nm if nm in gen.PROCESSES else None))
    x = np.asarray(suite["trim"].send)
    lp_x = gen._lowpass(x, 0.08)
    lp = gen._lowpass(np.asarray(suite["trim"].ret), 0.08)
    out.append(("lp_stereo", np.stack([lp_x, x], axis=1),
                np.stack([lp, np.asarray(suite["invert"].ret)], axis=1), fs, None))
    d44 = F.make_fixture("delay", seed=31337, fs=44100, seconds=2.0)
    out.append(("delay44k", np.asarray(d44.send)[:, None], np.asarray(d44.ret)[:, None], d44.fs, None))
    return out


def _write_fixtures(gen, cases, out_dir, tamper=None):
    """Write cases in gen_receipt_fixtures.py's format. Returns {case: python receipt dict}."""
    os.makedirs(out_dir, exist_ok=True)
    lines, recs = [], {}
    for nm, send, ret, fs, pk in cases:
        proc = gen.PROCESSES[pk] if pk else None
        rec = receipt_json(send if send.shape[1] > 1 else send[:, 0],
                           ret if ret.shape[1] > 1 else ret[:, 0], fs, f"fixture {nm}", process=proc)
        recs[nm] = rec
        np.ascontiguousarray(send.T).astype("<f8").tofile(os.path.join(out_dir, f"{nm}.send.bin"))
        np.ascontiguousarray(ret.T).astype("<f8").tofile(os.path.join(out_dir, f"{nm}.ret.bin"))
        lines.append(f"case {nm} {send.shape[1]} {send.shape[0]} {fs} {pk or 'none'}")
        leaves = []
        gen._flatten(rec, "", leaves)
        for p, t, v in leaves:
            if tamper:
                p, t, v = tamper(nm, p, t, v)
            lines.append(f"leaf {nm} {p} {t} {v}")
    with open(os.path.join(out_dir, "manifest.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return recs


def _leaves(gen, obj):
    out = []
    gen._flatten(obj, "", out)
    return out


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    assert os.path.exists(HEADER), f"missing {HEADER}"
    assert os.path.exists(SRC), f"missing {SRC}"
    assert os.path.exists(GEN), f"missing {GEN}"
    wd = str(tmp_path_factory.mktemp("receipt_cpp_live"))
    exe = os.path.join(wd, "test_receipt.exe" if os.name == "nt" else "test_receipt")
    ok, log = _compile(SRC, exe, wd)
    assert ok, f"compile failed:\n{log[-3000:]}"
    return wd, exe, _load_gen()


def test_receipt_cpp_live(built):
    wd, exe, gen = built

    # 1. generator fixtures through the compiled exe
    gfx = os.path.join(wd, "gen_fx")
    g = subprocess.run([sys.executable, GEN, "--out", gfx], capture_output=True, text=True, timeout=900)
    assert g.returncode == 0, g.stdout + g.stderr
    rc, rows, out = _run(exe, gfx)
    print(out)
    fails = sorted(k for k, v in rows.items() if v != "PASS")
    assert rc == 0 and not fails and len(rows) >= 17, f"generator set: rc={rc} rows={len(rows)} fails={fails}"

    # 2. fresh python-reference fixtures (seed 777, 2.5 s, plus a 44.1 kHz recorded pair)
    cases = _fresh_cases(gen)
    ffx = os.path.join(wd, "fresh_fx")
    recs = _write_fixtures(gen, cases, ffx)
    rc, rows, out = _run(exe, ffx)
    print(out)
    fails = sorted(k for k, v in rows.items() if v != "PASS")
    want_rows = {f"{r}.{c}" for c in [c[0] for c in cases] for r in ("keys", "types+strings", "numbers")}
    want_rows |= {"serialise.null+float", "magnitudes"}
    assert rc == 0 and not fails and want_rows <= set(rows), \
        f"fresh set: rc={rc} fails={fails} missing={sorted(want_rows - set(rows))}"

    # 3. the JSON files the exe writes, read back with json.loads, against python receipt_json
    for nm, rec in recs.items():
        path = os.path.join(ffx, f"{nm}.cpp.json")
        assert os.path.exists(path), f"exe wrote no {path}"
        with open(path, encoding="utf-8") as fh:
            cj = json.load(fh)
        cl, pl = _leaves(gen, cj), _leaves(gen, rec)
        assert [p for p, _, _ in cl] == [p for p, _, _ in pl], f"{nm}: key order differs"
        for (p, tc, vc), (_, tp, vp) in zip(cl, pl):
            if tc != tp:
                other = float(vp) if tc == "n" else float(vc)
                assert "n" in (tc, tp) and other < -100.0, f"{nm} {p}: type {tc} vs {tp} ({vc} / {vp})"
            elif tc in ("s", "n", "a"):
                assert vc == vp, f"{nm} {p}: '{vc}' vs '{vp}'"
        for ch_c, ch_p in zip(cj["match"], rec["match"]):
            assert abs(ch_c["latency_samples"]["value"] - ch_p["latency_samples"]["value"]) <= 0.01, nm
            assert ch_c["polarity"]["value"] == ch_p["polarity"]["value"], nm
        for ch_c, ch_p in zip(cj["residual"], rec["residual"]):
            assert abs(ch_c["gain_offset"]["value"] - ch_p["gain_offset"]["value"]) <= 0.01, nm
            assert abs(ch_c["correlation"]["value"] - ch_p["correlation"]["value"]) <= 0.001, nm
        assert cj["verify"]["status"] == rec["verify"]["status"], nm
        assert cj["chain_name"] == f"fixture {nm}"

    # magnitudes in the exe's own JSON: fresh delay is 13.4 samples, invert flips, tanh distorts
    with open(os.path.join(ffx, "delay.cpp.json"), encoding="utf-8") as fh:
        assert abs(json.load(fh)["match"][0]["latency_samples"]["value"] - F.DELAY_SAMPLES) < 0.01
    with open(os.path.join(ffx, "delay44k.cpp.json"), encoding="utf-8") as fh:
        d44 = json.load(fh)
        assert d44["signal"]["sample_rate"]["value"] == 44100
        assert abs(d44["match"][0]["latency_samples"]["value"] - F.DELAY_SAMPLES) < 0.01
    with open(os.path.join(ffx, "invert.cpp.json"), encoding="utf-8") as fh:
        assert json.load(fh)["match"][0]["polarity"]["value"] == -1
    with open(os.path.join(ffx, "tanh.cpp.json"), encoding="utf-8") as fh:
        assert json.load(fh)["verify"]["thd"]["thd_pct"]["value"] > 1.0

    # 4. tampered python leaves: exactly the matching rows must FAIL
    def tamper(nm, p, t, v):
        if nm == "trim" and p == "chain_name":
            return p, t, "fixture trimmed"
        if nm == "delay" and p == "match/0/latency_samples/value":
            return p, t, repr(float(v) + 0.05)
        if nm == "invert" and p == "match/0/polarity/unit":
            return "match/0/polarity/units", t, v
        if nm == "tanh" and p == "verify/thd/thd_pct/value":
            return p, t, repr(float(v) + 0.01)
        return p, t, v

    tfx = os.path.join(wd, "tampered_fx")
    _write_fixtures(gen, cases, tfx, tamper=tamper)
    rc, rows, out = _run(exe, tfx)
    print(out)
    fails = {k for k, v in rows.items() if v == "FAIL"}
    expect = {"types+strings.trim", "numbers.delay", "keys.invert", "types+strings.invert",
              "numbers.invert", "numbers.tanh"}
    assert rc == 1 and fails == expect, f"tampered: rc={rc} fails={sorted(fails)} expected={sorted(expect)}"
