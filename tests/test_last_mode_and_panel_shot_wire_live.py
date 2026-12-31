"""Wire test for card expose-v1-mode03-last-mode-and-panel-shot-1216: the live entrypoints, not stubs.

tests/test_return_last_run_mode_live.py drives the real ExposeEditor::paint statements but feeds
lastRunMode() from a stub int, and nothing ran tools/render_return_measure_done.py. This file closes
both gaps:

  1. test_processor_last_run_mode_live: lifts the real ExposeProcessor::setModeState body and the
     lastRunMode() accessor out of plugin/src/ExposeProcessor.h, plus every lastMode_ statement in
     ExposeProcessor::prepareToPlay, into a JUCE-free stub. It drives the call order the
     workerLoop/startCapture callers use (MEASURE Sending -> Capturing -> Done, DIFFERENCE Capturing,
     CALIBRATE Capturing, prepareToPlay). Expected lastRunMode(): 3,3,3,2,2,0.
  2. test_processor_feeds_compose_live: the same lifted processor (driven through setModeState,
     the way the real callers set it) feeds expose::frame::compose(..., lastRunMode()). After a
     MEASURE Done run followed by DIFFERENCE Capturing, the right column must equal a DIFFERENCE-only
     frame (0 px off) and not the MEASURE Done panel.
  3. test_render_tool_cli_live: runs the real CLI `python tools/render_return_measure_done.py <png>`
     as a subprocess. Its output must be 720x(360+28), carry a MEASURE panel in the right column
     (> 2000 px off background), a caption strip, and be pixel-identical to the committed
     docs/screenshots/mode03/frame_return_measure_done_rendered_by_frame_harness.png.

EXPOSE_PANEL_ROOT=<tree> points it at another checkout (fail-first on master). No compiler FAILS.

    python -m pytest tests/test_last_mode_and_panel_shot_wire_live.py -q -s
"""
import os
import re
import subprocess
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXPOSE_PANEL_ROOT") or os.path.abspath(os.path.join(HERE, ".."))
FRAME = os.path.join(ROOT, "plugin", "src", "ExposeFrame.h")
PROC_H = os.path.join(ROOT, "plugin", "src", "ExposeProcessor.h")
PROC_CPP = os.path.join(ROOT, "plugin", "src", "ExposeProcessor.cpp")
TOOL = os.path.join(ROOT, "tools", "render_return_measure_done.py")
SHOT = os.path.join(ROOT, "docs", "screenshots", "mode03", "frame_return_measure_done_rendered_by_frame_harness.png")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
from test_abx_cpp_live import _compile  # noqa: E402
from window_shot import read_png_rgb  # noqa: E402


def _lift():
    h = open(PROC_H, encoding="utf-8").read()
    i = h.index("void setModeState(")
    j = h.index("\n    }\n", i) + len("\n    }\n")
    set_mode = h[i:j]
    m = re.search(r"^\s*int lastRunMode\(\) const \{.*\}\s*$", h, re.M)
    accessor = m.group(0) if m else "int lastRunMode() const { return 0; }  // absent in this tree"
    cpp = open(PROC_CPP, encoding="utf-8").read()
    k = cpp.index("void ExposeProcessor::prepareToPlay(")
    body = cpp[k:cpp.index("\n}\n", k)]
    reset = "\n".join(l for l in body.splitlines() if "lastMode_" in l)
    return set_mode, accessor, reset


PROC_STUB = r'''
#include <atomic>
#include <cstdio>
enum class DState { Idle = 0, Sending, Capturing, Analysing, Done, RateMismatch };
using State = DState;
using CalState = DState;
struct Proc {
    std::atomic<int> lastMode_{0};
    int meas = 0, diff = 0, cal = 0;
    void setMeas(DState s) { meas = static_cast<int>(s); }
    void setDiff(DState s) { diff = static_cast<int>(s); }
    void setState(State s) { cal = static_cast<int>(s); }
    // ---- lifted from plugin/src/ExposeProcessor.h ----
    %(set_mode)s
    %(accessor)s
    // ---- lifted lastMode_ statements of ExposeProcessor::prepareToPlay ----
    void prepare() {
%(reset)s
    }
};
'''

DRIVER_MODES = PROC_STUB + r'''
int main() {
    Proc p;
    p.lastMode_.store(3);  // a previous run, so a missing prepareToPlay reset shows up
    p.prepare();
    std::printf("STEP prepare0 %%d\n", p.lastRunMode());
    p.setModeState(3, DState::Sending, CalState::Sending);    std::printf("STEP m3_send %%d\n", p.lastRunMode());
    p.setModeState(3, DState::Capturing, CalState::Capturing); std::printf("STEP m3_cap %%d\n", p.lastRunMode());
    p.setModeState(3, DState::Done, CalState::Done);           std::printf("STEP m3_done %%d\n", p.lastRunMode());
    p.setModeState(2, DState::Capturing, CalState::Capturing); std::printf("STEP m2_cap %%d\n", p.lastRunMode());
    p.setModeState(1, DState::Capturing, CalState::Capturing); std::printf("STEP m1_cap %%d\n", p.lastRunMode());
    p.prepare();                                               std::printf("STEP prepare %%d\n", p.lastRunMode());
    std::printf("STATES meas=%%d diff=%%d cal=%%d\n", p.meas, p.diff, p.cal);
    return 0;
}
'''

DRIVER_COMPOSE = '#include "%(frame)s"\n#include <cstdint>\n#include <vector>\nusing namespace expose;\n' + PROC_STUB + r'''
static std::vector<std::uint8_t> shot(const frame::DiffView& d, const frame::MeasView& m, int last) {
    ui::Theme t;
    ui::Canvas cv(frame::kWidth, frame::kHeight, t.bg);
    frame::compose(cv, ui::UiState{}, 1.0, frame::Role::Return, t, frame::CalView{}, d, m, last);
    return cv.rgba();
}
static long right(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    long n = 0;
    for (int y = 0; y < frame::kHeight; ++y)
        for (int x = 370; x < frame::kWidth; ++x) {
            const size_t i = (static_cast<size_t>(y) * frame::kWidth + x) * 4;
            if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2]) ++n;
        }
    return n;
}
int main() {
    Proc p;
    p.prepare();
    frame::MeasView mv;
    frame::DiffView dv;
    const std::vector<std::uint8_t> idle = shot(dv, mv, p.lastRunMode());
    // MEASURE run: the caller sets Capturing then Done through setModeState
    p.setModeState(3, DState::Capturing, CalState::Capturing);
    mv.state = frame::MeasState::Done; mv.fs = 48000;
    const double lv[7] = {-40, -30, -20, -12, -6, -3, -1};
    for (int j = 0; j < 7; ++j) { mv.levels[j] = lv[j]; mv.thdDb[j] = -72.1 + j; mv.thdPct[j] = 0.025 * (j + 1); }
    mv.probeHz[0] = 16500; mv.probeHz[1] = 19100; mv.floorTotalDbfs[0] = -110.2; mv.floorTotalDbfs[1] = -104.5;
    p.setModeState(3, DState::Done, CalState::Done);
    const std::vector<std::uint8_t> mdone = shot(dv, mv, p.lastRunMode());
    std::printf("CMP meas_done_vs_idle %%ld last=%%d\n", right(mdone, idle), p.lastRunMode());
    // DIFFERENCE run starts; MEASURE view keeps its Done results (only prepareToPlay clears it)
    p.setModeState(2, DState::Capturing, CalState::Capturing);
    dv.state = frame::DiffState::Capturing;
    const std::vector<std::uint8_t> live = shot(dv, mv, p.lastRunMode());
    std::printf("CMP diff_vs_diffonly %%ld last=%%d\n", right(live, shot(dv, frame::MeasView{}, 2)), p.lastRunMode());
    std::printf("CMP diff_vs_measdone %%ld\n", right(live, mdone));
    return 0;
}
'''


def _run(tmp_path, name, code):
    src = tmp_path / (name + ".cpp")
    src.write_text(code)
    exe = str(tmp_path / (name + (".exe" if os.name == "nt" else "")))
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile %s ok=%s root=%s" % (name, ok, ROOT))
    assert ok, "lifted ExposeProcessor code failed to compile:\n" + log[-3000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    print(r.stdout, "rc=%d" % r.returncode)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_processor_last_run_mode_live(tmp_path):
    set_mode, accessor, reset = _lift()
    print("lifted setModeState:\n%s\naccessor: %s\nprepareToPlay reset: %r" % (set_mode, accessor.strip(), reset))
    out = _run(tmp_path, "proc_modes", DRIVER_MODES % {"set_mode": set_mode, "accessor": accessor, "reset": reset})
    got = dict(re.findall(r"STEP (\w+) (-?\d+)", out))
    want = {"prepare0": "0", "m3_send": "3", "m3_cap": "3", "m3_done": "3", "m2_cap": "2", "m1_cap": "2", "prepare": "0"}
    print("PASS/FAIL per step:", {k: ("PASS" if got.get(k) == v else "FAIL got %s want %s" % (got.get(k), v)) for k, v in want.items()})
    assert got == want, "lastRunMode() sequence through the real setModeState/prepareToPlay: got %s want %s" % (got, want)
    assert "STATES meas=4 diff=2 cal=2" in out, "setModeState no longer routes the view states: " + out


def test_processor_feeds_compose_live(tmp_path):
    set_mode, accessor, reset = _lift()
    out = _run(tmp_path, "proc_compose", DRIVER_COMPOSE % {"frame": FRAME.replace("\\", "/"), "set_mode": set_mode,
                                                         "accessor": accessor, "reset": reset})
    c = {m[0]: int(m[1]) for m in re.findall(r"CMP (\w+) (\d+)", out)}
    assert c["meas_done_vs_idle"] > 2000, "MEASURE Done panel not painted (%d px): %s" % (c["meas_done_vs_idle"], c)
    assert c["diff_vs_diffonly"] == 0, "after DIFFERENCE starts the right column is %d px off a DIFFERENCE-only frame: %s" % (c["diff_vs_diffonly"], c)
    assert c["diff_vs_measdone"] > 500, "right column still shows MEASURE Done: %s" % (c,)


def _non_bg(w, rgb, x0, x1, y0, y1):
    px = [rgb[(y * w + x) * 3:(y * w + x) * 3 + 3] for y in range(y0, y1) for x in range(x0, x1)]
    bg = Counter(px).most_common(1)[0][0]
    return sum(1 for p in px if p != bg)


def test_render_tool_cli_live(tmp_path):
    assert os.path.exists(TOOL), "BLOCKER_MISSING_INPUT: %s absent" % TOOL
    assert os.path.exists(SHOT), "BLOCKER_MISSING_INPUT: %s absent" % SHOT
    out = str(tmp_path / "rendered.png")
    r = subprocess.run([sys.executable, TOOL, out], cwd=ROOT, capture_output=True, text=True, timeout=900)
    print(r.stdout[-2000:], r.stderr[-2000:], "rc=%d" % r.returncode)
    assert r.returncode == 0 and os.path.exists(out), "render tool failed"
    w, h, rgb = read_png_rgb(out)
    cw, ch, crgb = read_png_rgb(SHOT)
    right = _non_bg(w, rgb, 370, w, 0, 360)
    kh = int(re.search(r"constexpr int kHeight = (\d+);", open(os.path.join(ROOT, "plugin", "src", "ExposeFrame.h"), encoding="utf-8").read()).group(1))
    caption = _non_bg(w, rgb, 0, w, kh, h)
    diff = sum(1 for i in range(0, min(len(rgb), len(crgb)), 3) if rgb[i:i + 3] != crgb[i:i + 3])
    print("render %dx%d committed %dx%d right_non_bg=%d caption_non_bg=%d px_differ_vs_committed=%d"
          % (w, h, cw, ch, right, caption, diff))
    assert (w, h) == (720, kh + 28), (w, h)
    assert right > 2000, "no MEASURE panel in the right column (%d px)" % right
    assert caption > 100, "caption strip blank (%d px)" % caption
    assert (cw, ch) == (w, h) and diff == 0, "committed PNG is not what the tool renders (%d px differ)" % diff
