"""Live test for slice 6, Mode 02 DIFFERENCE, on the compiled binaries.

1. Runs plugin/test/DifferenceModeTest.cpp's exe (ExposeDifferenceTest), which drives the real
   EXPOSE Send and EXPOSE Return processors block by block. Every check must PASS and the
   numbers it prints are re-checked here against values computed independently in Python:
   unity chains under -90 dB, a +1 dB chain at 20*log10(10**(1/20) - 1) dB, a -6.0206 dB
   chain at -6.0206 dB, a calibrated -6.0206 dB chain under -90 dB, muted chain NO SIGNAL.
2. Decodes the editor snapshots and gates them as real UI frames (blank white / black / grey /
   theme-only frames must FAIL the gate), then measures the residual meter in pixels: the fill
   edge of the +1 dB frame must sit where meter_fill() puts it, the unity frame must have none.
3. Cross-process: launches the real Return Standalone and Send Standalone, posts a click on
   DIFFERENCE in Send and checks both windows changed. Standalone input is muted by JUCE, so
   Return ends at NO SIGNAL there, which is the expected terminal state.

    python tests/test_difference_mode_live.py

EXPOSE_BUILD_DIR is the cmake build dir (default <repo>/build/plugin). Missing binaries FAIL.
"""
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)
import test_calibrate_mode_live as base  # noqa: E402  (image decode + frame gate helpers)

BUILD = os.environ.get("EXPOSE_BUILD_DIR", os.path.join(ROOT, "build", "plugin"))
SHOTS = os.environ.get("EXPOSE_SHOT_DIR", os.path.join(ROOT, "_tmp", "slice6"))
ACCENT = base.ACCENT

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def expected_residual_db(gain_db):
    return 20.0 * math.log10(abs(10.0 ** (gain_db / 20.0) - 1.0))


def meter_fill(residual_db):
    return min(1.0, max(0.0, (residual_db + 100.0) / 100.0))


def self_test_gate():
    w, h = 720, 360
    for label, c in (("white", (255, 255, 255)), ("black", (0, 0, 0)), ("grey", (128, 128, 128)),
                     ("theme-bg-only", base.BG)):
        rep = base.frame_report(w, h, base.solid(w, h, c))
        check("gate rejects blank %s frame" % label, not base.real_frame(rep),
              "luma_std=%.2f distinct=%d accent=%d bg=%d" % (rep["luma_std"], rep["distinct"], rep["accent"], rep["bg"]))


def run_console():
    exe = os.path.join(BUILD, "ExposeDifferenceTest_artefacts", "Release", "ExposeDifferenceTest.exe")
    if not check("ExposeDifferenceTest exe exists", os.path.isfile(exe), exe):
        return None
    os.makedirs(SHOTS, exist_ok=True)
    p = subprocess.run([exe, SHOTS], capture_output=True, text=True, timeout=900)
    print(p.stdout.rstrip())
    lines = p.stdout.splitlines()
    fails = [l for l in lines if l.startswith("FAIL")]
    passes = [l for l in lines if l.startswith("PASS")]
    check("console exe exit 0, no FAIL line, at least 42 checks", p.returncode == 0 and not fails and len(passes) >= 42,
          "exit=%d pass=%d fail=%d" % (p.returncode, len(passes), len(fails)))
    return lines


def num(line, key):
    m = re.search(key + r" ([+-]?[0-9.]+)", line)
    return float(m.group(1)) if m else float("nan")


def numbers(lines):
    unity = [l for l in lines if "unity chain" in l and "residual under -90 dB" in l]
    res = [num(l, "residual") for l in unity]
    check("six unity runs (3 rates, 6 block / order mixes) all under -90 dB", len(res) == 6 and all(r < -90.0 for r in res),
          "residuals dB %s" % res)
    delayed = [l for l in lines if "37 sample delay + inverted" in l]
    check("delayed + inverted chain under -90 dB", bool(delayed) and num(delayed[0], "residual") < -90.0,
          "residual %.4f dB" % (num(delayed[0], "residual") if delayed else float("nan")))
    want1 = expected_residual_db(1.0)
    for key in ("+1 dB chain after a clean CALIBRATE", "+1 dB chain, no CALIBRATE"):
        l = [x for x in lines if key in x]
        got = num(l[0], "got") if l else float("nan")
        exp = num(l[0], "expected") if l else float("nan")
        check("%s: got equals the independent prediction %.4f dB" % (key, want1), abs(got - want1) <= 0.05 and abs(exp - want1) <= 0.001,
              "python expected %.4f dB, exe expected %.4f dB, exe got %.4f dB" % (want1, exp, got))
    want6 = expected_residual_db(-6.0206)
    l = [x for x in lines if "-6.02 dB chain, no CALIBRATE" in x]
    got = num(l[0], "got") if l else float("nan")
    check("-6.02 dB chain, no CALIBRATE: got equals the independent prediction %.4f dB" % want6, abs(got - want6) <= 0.05,
          "python expected %.4f dB, exe got %.4f dB" % (want6, got))
    l = [x for x in lines if "calibrated first" in x]
    check("-6.02 dB chain calibrated first nulls under -90 dB", bool(l) and num(l[0], "residual") < -90.0 and
          abs(num(l[0], "cal gain") + 6.0206) <= 0.01, l[0].split("|")[1].strip() if l else "missing")
    check("muted chain reports NO SIGNAL", any("NO SIGNAL" in l and l.startswith("PASS") for l in lines))
    check("noise-only chain reports NO BURST FOUND", any("noise-only" in l and l.startswith("PASS") for l in lines))
    check("rate mismatch reported", any("RATE MISMATCH" in l and l.startswith("PASS") for l in lines))


def accent_extent(w, rgb, x0, x1, y0, y1):
    """(count, min x, max x) of accent-coloured pixels inside the box."""
    cnt, lo, hi = 0, None, None
    for y in range(y0, y1):
        for x in range(x0, x1):
            i = (y * w + x) * 3
            if abs(rgb[i] - ACCENT[0]) <= 2 and abs(rgb[i + 1] - ACCENT[1]) <= 2 and abs(rgb[i + 2] - ACCENT[2]) <= 2:
                cnt += 1
                lo = x if lo is None else min(lo, x)
                hi = x if hi is None else max(hi, x)
    return cnt, lo, hi


def shots_gate():
    reps = {}
    for name in ("ret_diff_idle", "ret_diff_unity", "ret_diff_p1db", "ret_diff_nosignal", "send_diff_ready", "send_diff_sent"):
        path = os.path.join(SHOTS, name + ".png")
        if not check("%s.png exists" % name, os.path.isfile(path), path):
            continue
        w, h, rgb = base.read_png_any(path)
        rep = base.frame_report(w, h, rgb)
        reps[name] = (w, h, rgb)
        check("%s is a real UI frame" % name, base.real_frame(rep) and (w, h) == (720, 360),
              "%dx%d luma_std=%.1f distinct=%d nonwhite=%.3f accent=%d bg=%d" % (
                  w, h, rep["luma_std"], rep["distinct"], rep["nonwhite"], rep["accent"], rep["bg"]))
    if "ret_diff_p1db" in reps and "ret_diff_unity" in reps and "ret_diff_idle" in reps:
        w, _, p1 = reps["ret_diff_p1db"]
        _, _, un = reps["ret_diff_unity"]
        _, _, idle = reps["ret_diff_idle"]
        # meter track: x 381..679 inside the outline (outline at 380 and 679), y 296..316
        c1, lo1, hi1 = accent_extent(w, p1, 381, 679, 296, 316)
        c0, _, _ = accent_extent(w, un, 381, 679, 296, 316)
        want_edge = 381 + 298 * meter_fill(expected_residual_db(1.0))
        check("+1 dB meter fill edge sits at the predicted x", c1 > 500 and lo1 is not None and abs(hi1 - want_edge) <= 3.0,
              "fill px=%d x %s..%s predicted right edge %.1f (residual %.2f dB)" % (c1, lo1, hi1, want_edge, expected_residual_db(1.0)))
        check("unity meter has no fill (residual under -100 dB)", c0 == 0, "fill px=%d" % c0)
        d1 = base.diff_px(idle, un)
        d2 = base.diff_px(un, p1)
        check("idle vs measured Return frames differ in the readout rows", d1 >= 600, "changed_px=%d" % d1)
        check("unity vs +1 dB Return frames differ (residual number and meter are drawn)", d2 >= 1500, "changed_px=%d" % d2)
    if "ret_diff_nosignal" in reps and "ret_diff_idle" in reps:
        d = base.diff_px(reps["ret_diff_idle"][2], reps["ret_diff_nosignal"][2])
        check("NO SIGNAL Return frame differs from idle", d >= 100, "changed_px=%d" % d)
    if "send_diff_ready" in reps and "send_diff_sent" in reps:
        d = base.diff_px(reps["send_diff_ready"][2], reps["send_diff_sent"][2])
        check("Send ready vs sent frames differ", d >= 100, "changed_px=%d" % d)


def standalone_cross_process():
    import window_shot as ws
    send = os.path.join(BUILD, "ExposeSend_artefacts", "Release", "Standalone", "EXPOSE Send.exe")
    ret = os.path.join(BUILD, "ExposeReturn_artefacts", "Release", "Standalone", "EXPOSE Return.exe")
    if not (check("Send Standalone exists", os.path.isfile(send), send) and
            check("Return Standalone exists", os.path.isfile(ret), ret)):
        return
    ws._dpi_aware()
    pr = ps = None
    try:
        pr = subprocess.Popen([ret], cwd=os.path.dirname(ret))
        hr = ws.find_main_window(pr.pid)
        time.sleep(2.0)
        w, h, rgb = ws.capture(hr)
        ws.write_png(os.path.join(SHOTS, "sa_return_waiting.png"), w, h, rgb)
        ps = subprocess.Popen([send], cwd=os.path.dirname(send))
        hs = ws.find_main_window(ps.pid)
        time.sleep(2.0)
        w1, h1, rgb1 = ws.capture(hs)
        ws.write_png(os.path.join(SHOTS, "sa_send_ready.png"), w1, h1, rgb1)
        ws._post_click(hs, w1, h1, (455, 222))  # DIFFERENCE button centre at 1x
        time.sleep(4.0)
        w2, h2, rgb2 = ws.capture(hs)
        ws.write_png(os.path.join(SHOTS, "sa_send_sent.png"), w2, h2, rgb2)
        w3, h3, rgb3 = ws.capture(hr)
        ws.write_png(os.path.join(SHOTS, "sa_return_after.png"), w3, h3, rgb3)
    finally:
        for pp in (ps, pr):
            if pp is not None:
                pp.terminate()
                try:
                    pp.wait(10)
                except subprocess.TimeoutExpired:
                    pp.kill()
    rep = base.frame_report(w, h, rgb)
    check("Return Standalone WAITING frame is a real UI frame", base.real_frame(rep),
          "%dx%d luma_std=%.1f accent=%d" % (w, h, rep["luma_std"], rep["accent"]))
    ds = base.diff_px(rgb1, rgb2) if (w1, h1) == (w2, h2) else -1
    check("Send Standalone: DIFFERENCE click changes the frame (BURST SENT)", ds >= 100, "changed_px=%d" % ds)
    dr = base.diff_px(rgb, rgb3) if (w, h) == (w3, h3) else -1
    check("Return Standalone left WAITING FOR SEND after Send's DIFFERENCE burst (link crossed processes)", dr >= 100,
          "changed_px=%d" % dr)


def main():
    self_test_gate()
    lines = run_console()
    if lines:
        numbers(lines)
        shots_gate()
    standalone_cross_process()
    passed = sum(_results)
    print("%d/%d checks" % (passed, len(_results)))
    return 0 if passed == len(_results) and _results else 1


if __name__ == "__main__":
    sys.exit(main())
