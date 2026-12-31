"""Render the Return frame with the Mode 03 MEASURE panel in Done state through the real compose().

The live Standalone could not be driven to Capturing/Done (see docs/screenshots/mode03/), so this
compiles a tiny driver against the real plugin/src/ExposeFrame.h, feeds expose::frame::compose a
Done MeasView with realistic THD numbers (lastMode 3, as ExposeEditor::paint passes it), and writes
the frame plus a caption strip "RENDERED BY FRAME HARNESS" to
docs/screenshots/mode03/frame_return_measure_done_rendered_by_frame_harness.png.

    python tools/render_return_measure_done.py [out.png]
"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FRAME = os.path.join(ROOT, "plugin", "src", "ExposeFrame.h")
OUT = os.path.join(ROOT, "docs", "screenshots", "mode03", "frame_return_measure_done_rendered_by_frame_harness.png")
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, HERE)
from test_abx_cpp_live import _compile  # noqa: E402
from window_shot import write_png  # noqa: E402

DRIVER = r'''
#include "%(frame)s"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace expose;
int main(int, char** argv) {
    frame::MeasView v;
    v.state = frame::MeasState::Done;
    v.fs = 48000;
    const double lv[7] = {-40, -30, -20, -12, -6, -3, -1};
    const double thd[7] = {-96.8, -94.1, -88.6, -79.3, -68.2, -58.7, -47.5};  // a mildly saturating chain
    for (int j = 0; j < 7; ++j) {
        v.levels[j] = lv[j];
        v.thdDb[j] = thd[j];
        v.thdPct[j] = 100.0 * std::pow(10.0, thd[j] / 20.0);
        v.fundamentalDbfs[j] = lv[j] - 3.01;  // sine RMS
    }
    v.probeHz[0] = 16500; v.probeHz[1] = 19100;
    v.floorTotalDbfs[0] = -112.4; v.floorTotalDbfs[1] = -98.7;
    v.floorPeakDbfs[0] = -121.0; v.floorPeakDbfs[1] = -104.3;
    v.correlation = 0.9987;
    v.haveLatency = true; v.latencySamples = 64; v.latencyMs = 64.0 / 48.0;
    const int W = frame::kWidth, H = frame::kHeight, CAP = 28;
    ui::Theme t;
    ui::Canvas cv(W, H, t.bg);
    frame::compose(cv, ui::UiState{}, 1.0, frame::Role::Return, t, frame::CalView{}, frame::DiffView{}, v, 3);
    ui::Canvas cap(W, CAP, t.bg);
    { ui::Path p; ui::addText(p, "RENDERED BY FRAME HARNESS", 12.0, 8.0, 2.0); cap.fill(p, t.link); }
    FILE* f = std::fopen(argv[1], "wb");
    if (!f) return 2;
    std::fwrite(cv.rgba().data(), 1, cv.rgba().size(), f);
    std::fwrite(cap.rgba().data(), 1, cap.rgba().size(), f);
    std::fclose(f);
    std::printf("W=%%d H=%%d CAP=%%d\n", W, H, CAP);
    return 0;
}
'''


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    work = os.path.join(HERE, "_probe_tmp", "render_return_measure_done_%d" % os.getpid())
    os.makedirs(work)
    try:
        src = os.path.join(work, "render.cpp")
        with open(src, "w", encoding="utf-8") as f:
            f.write(DRIVER % {"frame": FRAME.replace("\\", "/")})
        exe = os.path.join(work, "render.exe" if os.name == "nt" else "render")
        ok, log = _compile(src, exe, work)
        if not ok:
            print(log[-3000:])
            return 1
        raw = os.path.join(work, "frame.rgba")
        r = subprocess.run([exe, raw], capture_output=True, text=True, timeout=120)
        print(r.stdout.strip())
        if r.returncode != 0:
            return r.returncode
        w, h, cap = (int(kv.split("=")[1]) for kv in r.stdout.split())
        rgba = open(raw, "rb").read()
        rows = h + cap
        assert len(rgba) == w * rows * 4, (len(rgba), w, rows)
        rgb = bytearray(w * rows * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = rgba[0::4], rgba[1::4], rgba[2::4]
        write_png(out, w, rows, bytes(rgb))
        print("wrote %s (%dx%d)" % (out, w, rows))
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
