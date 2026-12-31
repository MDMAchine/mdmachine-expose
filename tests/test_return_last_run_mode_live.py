"""Return right column shows whichever of DIFFERENCE / MEASURE ran last, through the live paint path.

Before this fix compose() showed the MEASURE panel whenever measView().state != Idle, and only
prepareToPlay resets that, so after one MEASURE run a later DIFFERENCE run stayed hidden behind
the stale MEASURE panel. The processor now tracks the last-run mode (lastRunMode(), an atomic set
when a Mode 02/03 run starts), ExposeEditor::paint keys its repaint cache on it and passes it to
compose.

Like tests/test_measure_return_panel_wire_live.py this lifts the real statements out of
plugin/src/ExposeEditor.cpp::paint (calView() read through the compose(...) call, plus the
cache* = ...; assignments) into a JUCE-free stub editor, compiles it against the real
plugin/src/ExposeFrame.h and drives one session:

  1. Return idle;
  2. MEASURE run Done (last=3): MEASURE panel paints > 2000 px in the right column;
  3. DIFFERENCE run Capturing (last=2, MEASURE view still Done): right column must equal a
     DIFFERENCE-only reference frame (0 px off) and differ from the MEASURE Done frame;
  4. DIFFERENCE Done: same check;
  5. last-run mode flips back to 3 with no view change: the editor must recompose (cache key)
     and match a fresh compose of the same inputs.

EXPOSE_PANEL_ROOT=<tree> points it at another checkout (fail-first on master).
No compiler FAILS (never skips).

    python -m pytest tests/test_return_last_run_mode_live.py -q -s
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
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace expose;
struct Proc {
    frame::Role r = frame::Role::Return;
    frame::DiffView dv;
    frame::MeasView mv;
    int last = 0;
    frame::Role role() const { return r; }
    frame::CalView calView() const { return frame::CalView{}; }
    frame::DiffView diffView() const { return dv; }
    frame::MeasView measView() const { return mv; }
    int lastRunMode() const { return last; }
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
        shown = cv.rgba();
        ++composed;
        // ---- lifted cache assignments ----
%(assigns)s
        }
    }
};
static frame::MeasView measDone() {
    frame::MeasView v;
    v.state = frame::MeasState::Done;
    v.fs = 48000;
    const double lv[7] = {-40, -30, -20, -12, -6, -3, -1};
    for (int j = 0; j < 7; ++j) { v.levels[j] = lv[j]; v.thdDb[j] = -72.1 + j; v.thdPct[j] = 0.025 * (j + 1); }
    v.probeHz[0] = 16500; v.probeHz[1] = 19100;
    v.floorTotalDbfs[0] = -110.2; v.floorTotalDbfs[1] = -104.5;
    return v;
}
static frame::DiffView diffDone() {
    frame::DiffView d;
    d.state = frame::DiffState::Done;
    d.residualDb = -38.4; d.levelDbfs = -18.0; d.correlation = 0.9991;
    return d;
}
static std::vector<std::uint8_t> fresh(Proc p) { Editor e(p); e.paint(); return e.shown; }
static void cmp(const char* tag, const char* ref, const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b, int composed) {
    long right = 0, left = 0;
    for (int y = 0; y < frame::kHeight; ++y)
        for (int x = 0; x < frame::kWidth; ++x) {
            const size_t i = (static_cast<size_t>(y) * frame::kWidth + x) * 4;
            if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2]) { if (x >= 370) ++right; else ++left; }
        }
    std::printf("STEP %%s vs %%s composed=%%d right=%%ld left=%%ld\n", tag, ref, composed, right, left);
}
int main() {
    Proc p;
    Editor ed(p);
    ed.paint();
    const std::vector<std::uint8_t> idle = ed.shown;
    // MEASURE run Done
    p.last = 3; p.mv = measDone();
    ed.paint();
    const std::vector<std::uint8_t> mdone = ed.shown;
    cmp("meas_done", "idle", mdone, idle, ed.composed);
    // DIFFERENCE run Capturing; MEASURE view keeps its Done results until prepareToPlay
    p.last = 2; p.dv.state = frame::DiffState::Capturing;
    ed.paint();
    { Proc q = p; q.mv = frame::MeasView{}; cmp("diff_capturing", "diffonly", ed.shown, fresh(q), ed.composed); }
    cmp("diff_capturing", "meas_done", ed.shown, mdone, ed.composed);
    // DIFFERENCE Done
    p.dv = diffDone();
    ed.paint();
    { Proc q = p; q.mv = frame::MeasView{}; cmp("diff_done", "diffonly", ed.shown, fresh(q), ed.composed); }
    cmp("diff_done", "meas_done", ed.shown, mdone, ed.composed);
    // last-run mode alone flips back to MEASURE: the cache must notice
    p.last = 3;
    ed.paint();
    cmp("flip_only", "fresh", ed.shown, fresh(p), ed.composed);
    { Proc q = p; q.dv = frame::DiffView{}; q.last = 2; q.mv = frame::MeasView{}; q.dv = diffDone();
      cmp("flip_only", "diffonly", ed.shown, fresh(q), ed.composed); }
    return 0;
}
'''


def test_return_right_column_follows_last_run(tmp_path):
    head, assigns = _paint_parts()
    print("lifted paint head:\n%s\nlifted assigns:\n%s" % (head, assigns))
    src = tmp_path / "last_mode.cpp"
    src.write_text(DRIVER % {"frame": FRAME.replace("\\", "/"), "head": head, "assigns": assigns})
    exe = str(tmp_path / ("last_mode.exe" if os.name == "nt" else "last_mode"))
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile ok=%s root=%s" % (ok, ROOT))
    assert ok, "lifted ExposeEditor::paint failed to compile against ExposeFrame.h:\n" + log[-3000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    print(r.stdout, "rc=%d" % r.returncode)
    assert r.returncode == 0, r.stderr
    s = {(m[0], m[1]): (int(m[2]), int(m[3]), int(m[4]))
         for m in re.findall(r"STEP (\w+) vs (\w+) composed=(\d+) right=(\d+) left=(\d+)", r.stdout)}
    n, right, left = s[("meas_done", "idle")]
    assert n == 2 and right > 2000, "MEASURE Done panel not painted: %s" % (s,)
    for step in ("diff_capturing", "diff_done"):
        n, right, left = s[(step, "diffonly")]
        assert right == 0, "%s: right column is not the DIFFERENCE panel (%d px off a DIFFERENCE-only frame): %s" % (step, right, s)
        assert s[(step, "meas_done")][1] > 500, "%s: right column still looks like MEASURE Done: %s" % (step, s)
    assert s[("diff_capturing", "diffonly")][0] == 3 and s[("diff_done", "diffonly")][0] == 4, s
    n, right, left = s[("flip_only", "fresh")]
    assert n == 5, "last-run mode change alone did not recompose (not in the cache key): %s" % (s,)
    assert right == 0 and left == 0, "flip_only frame differs from a fresh compose: %s" % (s,)
    assert s[("flip_only", "diffonly")][1] > 500, "flip back to MEASURE still shows DIFFERENCE: %s" % (s,)
