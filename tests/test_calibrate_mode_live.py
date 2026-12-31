"""Live test for slice 5, Mode 01 CALIBRATE, on the compiled binaries.

1. Runs plugin/test/CalibrateModeTest.cpp's exe (ExposeCalibrateTest) which drives the real
   EXPOSE Send and EXPOSE Return processors block by block: every check must PASS, and the
   numbers it prints are re-checked here (unity chain received level within 0.1 dB of the
   sent level, a -6.02 dB chain within 0.1 dB of -6.02, inverted polarity, no burst found).
2. Decodes the editor snapshots it wrote and gates them: a real dark-theme frame with text
   (luma std, colour count, non-white fraction), idle vs detected Return frames must differ
   in the value rows, and blank white / black / grey / theme-only frames must FAIL the gate.
3. Cross-process: launches the real Return Standalone and the real Send Standalone, posts a
   click on CALIBRATE in Send and checks Return's window left WAITING FOR SEND (the shared
   link carried the trigger; Standalone input is muted by JUCE, so Return reports NO BURST
   FOUND, which is the expected terminal state here).

    python tests/test_calibrate_mode_live.py

EXPOSE_BUILD_DIR is the cmake build dir (default <repo>/build/plugin). Missing binaries FAIL.
"""
import math
import os
import re
import struct
import subprocess
import sys
import time
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
BUILD = os.environ.get("EXPOSE_BUILD_DIR", os.path.join(ROOT, "build", "plugin"))
SHOTS = os.environ.get("EXPOSE_SHOT_DIR", os.path.join(ROOT, "_tmp", "slice5"))
BG = (14, 15, 18)
ACCENT = (255, 184, 0)

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def read_png_any(path):
    """8-bit RGB / RGBA PNG with any scanline filter. Returns (w, h, rgb bytes)."""
    b = open(path, "rb").read()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat = 8, b""
    while pos < len(b):
        n, t = struct.unpack(">I4s", b[pos:pos + 8])
        d = b[pos + 8:pos + 8 + n]
        if t == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", d[:10])
            assert depth == 8 and ctype in (2, 6), (depth, ctype)
        elif t == b"IDAT":
            idat += d
        pos += 12 + n
    bpp = 3 if ctype == 2 else 4
    raw = zlib.decompress(idat)
    stride = w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - bpp] if i >= bpp else 0
            up = prev[i]
            c = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line[i] = (line[i] + a) & 255
            elif f == 2:
                line[i] = (line[i] + up) & 255
            elif f == 3:
                line[i] = (line[i] + ((a + up) >> 1)) & 255
            elif f == 4:
                p = a + up - c
                pa, pb, pc = abs(p - a), abs(p - up), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (up if pb <= pc else c)
                line[i] = (line[i] + pr) & 255
        rows.append(bytes(line))
        prev = line
    if bpp == 4:
        rows = [b"".join(r[i:i + 3] for i in range(0, len(r), 4)) for r in rows]
    return w, h, b"".join(rows)


def frame_report(w, h, rgb):
    n = w * h
    s = sq = 0.0
    colours, accent, bg, nonwhite = set(), 0, 0, 0
    for i in range(0, n * 3, 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        s += y
        sq += y * y
        colours.add((r, g, b))
        if (r, g, b) != (255, 255, 255):
            nonwhite += 1
        if abs(r - ACCENT[0]) <= 2 and abs(g - ACCENT[1]) <= 2 and abs(b - ACCENT[2]) <= 2:
            accent += 1
        if (r, g, b) == BG:
            bg += 1
    mean = s / n
    return {"luma_std": math.sqrt(max(0.0, sq / n - mean * mean)), "distinct": len(colours),
            "nonwhite": nonwhite / n, "accent": accent, "bg": bg}


def real_frame(rep):
    return (rep["luma_std"] >= 15.0 and rep["distinct"] >= 8 and rep["nonwhite"] >= 0.5 and
            rep["accent"] >= 200 and rep["bg"] >= 20000)


def solid(w, h, c):
    return bytes(c) * (w * h)


def diff_px(a, b):
    return sum(1 for i in range(0, len(a), 3) if a[i:i + 3] != b[i:i + 3])


def self_test_gate():
    w, h = 720, 360
    for label, c in (("white", (255, 255, 255)), ("black", (0, 0, 0)), ("grey", (128, 128, 128)),
                     ("theme-bg-only", BG)):
        rep = frame_report(w, h, solid(w, h, c))
        check("gate rejects blank %s frame" % label, not real_frame(rep),
              "luma_std=%.2f distinct=%d accent=%d bg=%d" % (rep["luma_std"], rep["distinct"], rep["accent"], rep["bg"]))


def run_console():
    exe = os.path.join(BUILD, "ExposeCalibrateTest_artefacts", "Release", "ExposeCalibrateTest.exe")
    if not check("ExposeCalibrateTest exe exists", os.path.isfile(exe), exe):
        return None
    os.makedirs(SHOTS, exist_ok=True)
    p = subprocess.run([exe, SHOTS], capture_output=True, text=True, timeout=900)
    print(p.stdout.rstrip())
    lines = p.stdout.splitlines()
    fails = [l for l in lines if l.startswith("FAIL")]
    passes = [l for l in lines if l.startswith("PASS")]
    check("console exe exit 0, no FAIL line, at least 25 checks", p.returncode == 0 and not fails and len(passes) >= 25,
          "exit=%d pass=%d fail=%d" % (p.returncode, len(passes), len(fails)))
    return lines


def numbers(lines):
    unity = [l for l in lines if "unity chain" in l and "within 0.1 dB" in l]
    deltas = [float(re.search(r"delta ([+-][0-9.]+) dB", l).group(1)) for l in unity]
    check("six unity runs (3 rates, 6 block / order mixes) all within 0.1 dB", len(deltas) == 6 and all(abs(d) <= 0.1 for d in deltas),
          "deltas dB %s" % deltas)
    m6 = [l for l in lines if "-6.02 dB chain" in l]
    d6 = float(re.search(r"delta ([+-][0-9.]+) dB", m6[0]).group(1)) if m6 else float("nan")
    check("-6.02 dB chain delta within 0.1 dB of -6.0206", abs(d6 + 6.0206) <= 0.1, "delta %.4f dB" % d6)
    check("inverted polarity reported", any("polarity=-1" in l and l.startswith("PASS") for l in lines))
    check("muted / noise-only chains report no burst", sum(1 for l in lines if "NO BURST FOUND" in l and l.startswith("PASS")) == 2)
    check("rate mismatch reported", any("RATE MISMATCH" in l and l.startswith("PASS") for l in lines))


def shots_gate():
    reps = {}
    for name in ("ret_idle", "ret_done_unity", "ret_done_m6", "ret_notfound", "send_ready", "send_sent"):
        path = os.path.join(SHOTS, name + ".png")
        if not check("%s.png exists" % name, os.path.isfile(path), path):
            continue
        w, h, rgb = read_png_any(path)
        rep = frame_report(w, h, rgb)
        reps[name] = (w, h, rgb)
        check("%s is a real UI frame" % name, real_frame(rep) and (w, h) == (720, 360),
              "%dx%d luma_std=%.1f distinct=%d nonwhite=%.3f accent=%d bg=%d" % (
                  w, h, rep["luma_std"], rep["distinct"], rep["nonwhite"], rep["accent"], rep["bg"]))
    if "ret_idle" in reps and "ret_done_unity" in reps and "ret_done_m6" in reps:
        a, b, c = reps["ret_idle"][2], reps["ret_done_unity"][2], reps["ret_done_m6"][2]
        d1, d2 = diff_px(a, b), diff_px(b, c)
        check("idle vs detected Return frames differ in the readout rows", d1 >= 600, "changed_px=%d" % d1)
        check("unity vs -6 dB Return frames differ (the numbers are drawn)", d2 >= 100, "changed_px=%d" % d2)
    if "send_ready" in reps and "send_sent" in reps:
        d = diff_px(reps["send_ready"][2], reps["send_sent"][2])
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
        before = os.path.join(SHOTS, "sa_return_waiting.png")
        ws.write_png(before, w, h, rgb)
        ps = subprocess.Popen([send], cwd=os.path.dirname(send))
        hs = ws.find_main_window(ps.pid)
        time.sleep(2.0)
        w1, h1, rgb1 = ws.capture(hs)
        ws.write_png(os.path.join(SHOTS, "sa_send_ready.png"), w1, h1, rgb1)
        ws._post_click(hs, w1, h1, (105, 222))  # CALIBRATE button centre at 1x
        time.sleep(4.0)
        w2, h2, rgb2 = ws.capture(hs)
        ws.write_png(os.path.join(SHOTS, "sa_send_sent.png"), w2, h2, rgb2)
        w3, h3, rgb3 = ws.capture(hr)
        after = os.path.join(SHOTS, "sa_return_after.png")
        ws.write_png(after, w3, h3, rgb3)
    finally:
        for pp in (ps, pr):
            if pp is not None:
                pp.terminate()
                try:
                    pp.wait(10)
                except subprocess.TimeoutExpired:
                    pp.kill()
    rep = frame_report(w, h, rgb)
    check("Return Standalone WAITING frame is a real UI frame", real_frame(rep),
          "%dx%d luma_std=%.1f accent=%d" % (w, h, rep["luma_std"], rep["accent"]))
    ds = diff_px(rgb1, rgb2) if (w1, h1) == (w2, h2) else -1
    check("Send Standalone: CALIBRATE click changes the frame (BURST SENT)", ds >= 100, "changed_px=%d" % ds)
    dr = diff_px(rgb, rgb3) if (w, h) == (w3, h3) else -1
    check("Return Standalone left WAITING FOR SEND after Send's burst (link crossed processes)", dr >= 100,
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
