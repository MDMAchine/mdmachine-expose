"""Live test for slice 4: the compiled EXPOSE Send / EXPOSE Return Standalones.

Launches each real built exe, captures its real window (tools/window_shot.py),
and checks the pixels with a non-white / non-black variance gate that a blank
frame cannot pass. A missing binary is a FAIL, not a skip.

Build first (see plugin/CMakeLists.txt), then point EXPOSE_BUILD_DIR at the build
directory (default: <repo>/build/plugin):

    python tests/test_plugin_standalone_live.py

Screenshots are written under EXPOSE_SHOT_DIR (default <repo>/_tmp/slice4, git
ignored) so a person can open and look at them.
"""
import math
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import window_shot  # noqa: E402

BUILD = os.environ.get("EXPOSE_BUILD_DIR", os.path.join(ROOT, "build", "plugin"))
SHOTS = os.environ.get("EXPOSE_SHOT_DIR", os.path.join(ROOT, "_tmp", "slice4"))
ACCENT = (255, 184, 0)  # Theme::accent, the masthead badge
BG = (14, 15, 18)       # Theme::bg
DRAWER = (30, 33, 41)   # Theme::drawer

PLUGINS = [
    ("ExposeSend", "EXPOSE Send", "send"),
    ("ExposeReturn", "EXPOSE Return", "ret"),
]

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def exe_path(target, product):
    return os.path.join(BUILD, target + "_artefacts", "Release", "Standalone", product + ".exe")


def frame_report(w, h, rgb):
    """Numbers a real UI frame must clear and a blank frame cannot."""
    n = w * h
    luma_sum = luma_sq = 0.0
    colours = {}
    accent = bg = drawer = nonwhite = 0
    for i in range(0, n * 3, 3):
        r, g, b = rgb[i], rgb[i + 1], rgb[i + 2]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        luma_sum += y
        luma_sq += y * y
        colours[(r, g, b)] = colours.get((r, g, b), 0) + 1
        if r < 250 or g < 250 or b < 250:
            nonwhite += 1
        if abs(r - ACCENT[0]) <= 2 and abs(g - ACCENT[1]) <= 2 and abs(b - ACCENT[2]) <= 2:
            accent += 1
        if (r, g, b) == BG:
            bg += 1
        if (r, g, b) == DRAWER:
            drawer += 1
    mean = luma_sum / n
    return {
        "luma_std": math.sqrt(max(0.0, luma_sq / n - mean * mean)),
        "distinct": len(colours),
        "nonwhite_frac": nonwhite / n,
        "accent_px": accent,
        "bg_px": bg,
        "drawer_px": drawer,
    }


def real_frame(rep):
    """True when the report looks like the real EXPOSE editor drawn on the dark theme."""
    return (rep["luma_std"] >= 15.0 and rep["distinct"] >= 12 and rep["nonwhite_frac"] >= 0.5 and
            rep["accent_px"] >= 1000 and rep["bg_px"] >= 20000)


def solid(w, h, c):
    return bytes(c) * (w * h)


def self_test_gate():
    """The gate has teeth: blank white, blank black and flat grey frames must fail it."""
    w, h = 722, 418
    for label, c in (("white", (255, 255, 255)), ("black", (0, 0, 0)), ("grey", (128, 128, 128)),
                     ("theme-bg-only", BG)):
        rep = frame_report(w, h, solid(w, h, c))
        check("gate rejects blank %s frame" % label, not real_frame(rep),
              "luma_std=%.2f distinct=%d accent_px=%d bg_px=%d" % (
                  rep["luma_std"], rep["distinct"], rep["accent_px"], rep["bg_px"]))


def main():
    self_test_gate()
    os.makedirs(SHOTS, exist_ok=True)
    for target, product, tag in PLUGINS:
        exe = exe_path(target, product)
        if not check("%s exe exists" % product, os.path.isfile(exe), exe):
            continue
        prefix = os.path.join(SHOTS, tag)
        try:
            paths = window_shot.shots(exe, prefix, about=True)
        except Exception as e:  # noqa: BLE001
            check("%s launches and shows a window" % product, False, repr(e))
            continue
        check("%s launches and shows a window" % product, len(paths) == 2, ", ".join(paths))
        w1, h1, c1 = window_shot.read_png_rgb(paths[0])
        w2, h2, c2 = window_shot.read_png_rgb(paths[1])
        r1, r2 = frame_report(w1, h1, c1), frame_report(w2, h2, c2)
        for label, rep, w, h in (("closed", r1, w1, h1), ("about", r2, w2, h2)):
            check("%s %s frame is a real UI frame" % (product, label), real_frame(rep),
                  "%dx%d luma_std=%.1f distinct=%d nonwhite=%.3f accent_px=%d bg_px=%d drawer_px=%d" % (
                      w, h, rep["luma_std"], rep["distinct"], rep["nonwhite_frac"], rep["accent_px"],
                      rep["bg_px"], rep["drawer_px"]))
        check("%s closed frame has no drawer, about frame has one" % product,
              r1["drawer_px"] == 0 and r2["drawer_px"] >= 10000,
              "drawer_px closed=%d about=%d" % (r1["drawer_px"], r2["drawer_px"]))
        # the click on ABOUT must change the picture (a posted click that did nothing fails here)
        same = (w1, h1) == (w2, h2)
        diff = sum(1 for i in range(0, len(c1), 3) if c1[i:i + 3] != c2[i:i + 3]) if same else -1
        check("%s ABOUT click changes the frame" % product, same and diff >= 20000, "changed_px=%d" % diff)

    passed = sum(_results)
    print("%d/%d checks" % (passed, len(_results)))
    return 0 if passed == len(_results) and _results else 1


if __name__ == "__main__":
    sys.exit(main())
