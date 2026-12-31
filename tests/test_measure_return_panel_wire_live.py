"""Mode 03 MEASURE Return panel is driven by the live editor entrypoint, ExposeEditor::paint.

The live caller of the Return results panel is ExposeEditor::paint: it reads proc_.measView(),
keys its repaint cache on it, and passes it to expose::frame::compose. This test does not
re-type that code: it lifts the real statements out of plugin/src/ExposeEditor.cpp (from the
calView() read through the compose(...) call, and the cache* = ...; assignments), drops them
into a JUCE-free editor stub whose proc_ returns a scripted MeasView, compiles it against the
real plugin/src/ExposeFrame.h and runs one MEASURE run through it:

  * Return, Idle -> same Idle: one compose, then a cache hit (no repaint churn);
  * Return, Capturing: the editor recomposes and the right column changes;
  * Return, Done: recomposes again, the panel paints > 2000 px in the right column, 0 px left;
  * Return, Done with one THD step moved 0.01 dB: recomposes and the value text changes;
  * Send, Done: nothing on the Send frame changes (the panel is Return-only).

If paint stops reading measView(), drops it from the cache key, or stops passing it to
compose, the panel never reaches the screen and this test fails with the counts.
EXPOSE_PANEL_ROOT=<tree> points it at another checkout (fail-first on master).
No compiler FAILS (never skips).

    python -m pytest tests/test_measure_return_panel_wire_live.py -q
"""
import os
import re
import subprocess
import sys

ROOT = os.environ.get("EXPOSE_PANEL_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRAME = os.path.join(ROOT, "plugin", "src", "ExposeFrame.h")
EDITOR = os.path.join(ROOT, "plugin", "src", "ExposeEditor.cpp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_abx_cpp_live import _compile  # noqa: E402


def _paint_parts():
    src = open(EDITOR, encoding="utf-8").read()
    body = src[src.index("void ExposeEditor::paint("):src.index("void ExposeEditor::mouseUp")]
    start = body.index("const expose::frame::CalView cal")
    call = body.index("expose::frame::compose(", start)
    head = body[start:body.index("\n", call)]
    assigns = "\n".join(l for l in body.splitlines()
                        if re.match(r"\s*cache[A-Z]\w*_\s*=\s*[^=].*;\s*$", l))
    return head, assigns


DRIVER = r'''
#include "%(frame)s"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace expose;
struct Proc {
    frame::Role r = frame::Role::Return;
    frame::MeasView mv;
    frame::Role role() const { return r; }
    frame::CalView calView() const { return frame::CalView{}; }
    frame::DiffView diffView() const { return frame::DiffView{}; }
    frame::MeasView measView() const { return mv; }
    int lastRunMode() const { return 3; }
};
struct Editor {
    Proc& proc_;
    ui::UiState state_;
    bool cacheValid_ = false;
    int cacheW_ = 0, cacheH_ = 0;
    double cacheScale_ = 0.0;
    bool cacheAbout_ = false;
    frame::CalView cacheCal_;
    frame::DiffView cacheDiff_;
    frame::MeasView cacheMeas_;
    int cacheLastMode_ = 0;
    int selMode_ = 1;
    int cacheSelMode_ = 0;
    std::vector<std::uint8_t> shown;
    int composed = 0;
    explicit Editor(Proc& p) : proc_(p) {}
    void paint() {
        const double scale = 1.0;
        const int pw = frame::kWidth, ph = frame::kHeight;
        // ---- lifted from ExposeEditor::paint ----
%(head)s
        // ---- stub: what paint copies into the JUCE image ----
        shown = cv.rgba();
        ++composed;
        // ---- lifted cache assignments ----
%(assigns)s
        }
    }
};
static frame::MeasView doneView() {
    frame::MeasView v;
    v.state = frame::MeasState::Done;
    v.fs = 48000;
    const double lv[7] = {-40, -30, -20, -12, -6, -3, -1};
    for (int j = 0; j < 7; ++j) { v.levels[j] = lv[j]; v.thdDb[j] = -72.1 + j; v.thdPct[j] = 0.025 * (j + 1); }
    v.probeHz[0] = 16500; v.probeHz[1] = 19100;
    v.floorTotalDbfs[0] = -110.2; v.floorTotalDbfs[1] = -104.5;
    return v;
}
static void diff(const char* tag, const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b, int composed) {
    long right = 0, left = 0;
    for (int y = 0; y < frame::kHeight; ++y)
        for (int x = 0; x < frame::kWidth; ++x) {
            const size_t i = (static_cast<size_t>(y) * frame::kWidth + x) * 4;
            if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2]) { if (x >= 370) ++right; else ++left; }
        }
    std::printf("STEP %%s composed=%%d right=%%ld left=%%ld\n", tag, composed, right, left);
}
int main() {
    Proc p;
    Editor ed(p);
    ed.paint();
    const std::vector<std::uint8_t> idle = ed.shown;
    std::printf("STEP idle composed=%%d right=0 left=0\n", ed.composed);
    ed.paint();
    diff("idle_again", idle, ed.shown, ed.composed);
    p.mv = doneView(); p.mv.state = frame::MeasState::Capturing;
    ed.paint();
    diff("capturing", idle, ed.shown, ed.composed);
    p.mv = doneView();
    ed.paint();
    const std::vector<std::uint8_t> done = ed.shown;
    diff("done", idle, done, ed.composed);
    p.mv.thdDb[3] += 0.01;
    ed.paint();
    diff("thd_moved", done, ed.shown, ed.composed);
    Proc s; s.r = frame::Role::Send;
    Editor es(s);
    es.paint();
    const std::vector<std::uint8_t> sendIdle = es.shown;
    s.mv = doneView();
    es.paint();
    diff("send_done", sendIdle, es.shown, es.composed);
    return 0;
}
'''


def test_paint_drives_return_measure_panel(tmp_path):
    head, assigns = _paint_parts()
    print("lifted paint head:\n%s\nlifted assigns:\n%s" % (head, assigns))
    src = tmp_path / "panel_wire.cpp"
    src.write_text(DRIVER % {"frame": FRAME.replace("\\", "/"), "head": head, "assigns": assigns})
    exe = str(tmp_path / ("panel_wire.exe" if os.name == "nt" else "panel_wire"))
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile ok=%s root=%s" % (ok, ROOT))
    assert ok, "lifted ExposeEditor::paint failed to compile against ExposeFrame.h:\n" + log[-3000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    print(r.stdout, "rc=%d" % r.returncode)
    assert r.returncode == 0, r.stderr
    steps = {m[0]: (int(m[1]), int(m[2]), int(m[3]))
             for m in re.findall(r"STEP (\w+) composed=(\d+) right=(\d+) left=(\d+)", r.stdout)}
    assert steps["idle"][0] == 1, steps
    assert steps["idle_again"][0] == 1, "paint recomposed with nothing changed: %s" % (steps,)
    cap_n, cap_r, cap_l = steps["capturing"]
    assert cap_n == 2 and cap_r > 500 and cap_l == 0, "Capturing never reached the Return frame: %s" % (steps,)
    done_n, done_r, done_l = steps["done"]
    assert done_n == 3, "paint did not recompose on MEASURE Done: %s" % (steps,)
    assert done_r > 2000, "MEASURE panel barely painted through paint(): %d px" % done_r
    assert done_l == 0, "MEASURE panel touched the left column: %d px" % done_l
    thd_n, thd_r, thd_l = steps["thd_moved"]
    assert thd_n == 4 and thd_r > 0 and thd_l == 0, "a THD change did not repaint: %s" % (steps,)
    assert steps["send_done"][1] == 0 and steps["send_done"][2] == 0, "panel leaked onto Send: %s" % (steps,)
