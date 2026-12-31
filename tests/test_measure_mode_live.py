"""Live test for Mode 03 MEASURE glue on the compiled binaries.

Runs plugin/test/MeasureModeTest.cpp's exe (ExposeMeasureTest), which plays the slice 13 VERIFY
stimulus (stepped 1 kHz THD, 16.5k/19.1k foldback probes) out of the real EXPOSE Send processor,
through a software chain, into the real EXPOSE Return processor. Every number it prints is
re-checked here against values computed independently in Python:

  * unity chain, delay 37: THD under -100 dB at every step, fundamental within 0.02 dB of the
    step level, foldback floor under -100 dBFS, latency exactly 37 samples;
  * cubic chain y = x + 0.1 x^3: a sine of peak A gives H1 = A + 0.075 A^3 and H3 = 0.025 A^3, so
    THD = 20 log10(H3 / H1) (checked to 0.05 dB from -20 dBFS up); every probe's H3 folds to an
    inharmonic bin, so the floor total is 20 log10(0.025 A^3) at A = -1 dBFS (to 0.1 dB); at 48 and
    44.1 kHz, Return processed before Send and after Send (the trigger and the signal both slip one
    block when Return runs first, so the reported chain latency is 37 samples either way);
  * muted chain: NO SIGNAL; Send reports Done for every run.

    python tests/test_measure_mode_live.py

EXPOSE_BUILD_DIR is the cmake build dir (default <repo>/build/plugin). A missing binary FAILS every check,
except under pytest when no build tree is configured at all (EXPOSE_BUILD_DIR unset and no ExposeMeasureTest
under <repo>/build/plugin, as in a fresh CI merge worktree): that skips with the reason. EXPOSE_BUILD_DIR set
but the exe missing still FAILS.
"""
import glob
import math
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
BUILD = os.environ.get("EXPOSE_BUILD_DIR", os.path.join(ROOT, "build", "plugin"))
LEVELS = [-40.0, -30.0, -20.0, -12.0, -6.0, -3.0, -1.0]
PROBES = [16500, 19100]
RUNS = [("48000", "unity", 0), ("48000", "cubic", 0), ("44100", "cubic", 0)]  # (fs, chain, extra latency)
DONE, NO_SIGNAL = 4, 5
_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))


def cubic_thd_db(level):
    a = 10.0 ** (level / 20.0)
    return 20.0 * math.log10(0.025 * a ** 3 / (a + 0.075 * a ** 3))


def cubic_fund_dbfs(level):
    a = 10.0 ** (level / 20.0)
    return 20.0 * math.log10(a + 0.075 * a ** 3)


def cubic_floor_dbfs(level=-1.0):
    return 20.0 * math.log10(0.025 * (10.0 ** (level / 20.0)) ** 3)


def find_exe():
    hits = glob.glob(os.path.join(BUILD, "**", "ExposeMeasureTest*.exe"), recursive=True)
    return hits[0] if hits else None


def parse(out):
    meas, steps, probes = {}, {}, {}
    for line in out.splitlines():
        kv = dict(re.findall(r"(\w+)=(\S+)", line))
        if line.startswith("MEAS "):
            meas[(kv["fs"], kv["chain"])] = kv
        elif line.startswith("STEP "):
            steps[(kv["fs"], kv["chain"], float(kv["level"]))] = (float(kv["thd_db"]), float(kv["fund_dbfs"]))
        elif line.startswith("PROBE "):
            probes[(kv["fs"], kv["chain"], int(float(kv["f0"])))] = (float(kv["total_dbfs"]), float(kv["peak_dbfs"]))
    return meas, steps, probes


def main():
    exe = find_exe()
    out = ""
    if exe:
        out = subprocess.run([exe], capture_output=True, text=True, timeout=600).stdout
    print("exe: %s" % (exe or "MISSING under %s" % BUILD))
    meas, steps, probes = parse(out)

    for fs, chain, extra in RUNS:
        m = meas.get((fs, chain))
        ok = m is not None and int(m["state"]) == DONE and int(m["send_state"]) == DONE
        check("%s %s: Return MEASURED, Send Done" % (fs, chain), ok, m and "state=%s send=%s" % (m["state"], m["send_state"]))
        lat = float(m["lat"]) if m else float("nan")
        check("%s %s: latency %d samples" % (fs, chain, 37 + extra), abs(lat - (37 + extra)) < 0.01, "lat=%.3f" % lat)
        for lv in LEVELS:
            thd, fund = steps.get((fs, chain, lv), (float("nan"), float("nan")))
            if chain == "unity":
                check("%s unity %+g dBFS: THD < -100 dB, fund = level" % (fs, lv), thd < -100.0 and abs(fund - lv) < 0.02,
                      "thd=%.2f fund=%.4f" % (thd, fund))
            else:
                want, tol = cubic_thd_db(lv), (0.05 if lv >= -20 else 1.0)
                check("%s cubic %+g dBFS: THD %.4f dB" % (fs, lv, want),
                      abs(thd - want) <= tol and abs(fund - cubic_fund_dbfs(lv)) < 0.02,
                      "got thd=%.4f fund=%.4f (want %.4f)" % (thd, fund, cubic_fund_dbfs(lv)))
        for f0 in PROBES:
            tot, pk = probes.get((fs, chain, f0), (float("nan"), float("nan")))
            if chain == "unity":
                check("%s unity probe %d: floor < -100 dBFS" % (fs, f0), tot < -100.0, "total=%.2f peak=%.2f" % (tot, pk))
            else:
                want = cubic_floor_dbfs()
                check("%s cubic probe %d: floor %.4f dBFS" % (fs, f0, want), abs(tot - want) <= 0.1, "total=%.4f peak=%.4f" % (tot, pk))
    m = meas.get(("48000", "mute"))
    check("48000 mute: NO SIGNAL", m is not None and int(m["state"]) == NO_SIGNAL, m and "state=%s" % m["state"])

    passed = sum(_results)
    print("\nMEASURE live: %d/%d passed" % (passed, len(_results)))
    return 0 if passed == len(_results) else 1


def test_measure_mode_live():
    if find_exe() is None and not os.environ.get("EXPOSE_BUILD_DIR"):
        import pytest  # noqa: PLC0415 (script mode runs without pytest)
        pytest.skip("no JUCE build tree: set EXPOSE_BUILD_DIR to a cmake build with target ExposeMeasureTest")
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
