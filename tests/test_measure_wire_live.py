"""Mode 03 MEASURE is reachable from the live editor, not only from the ExposeMeasureTest harness.

The live caller of a mode is ExposeEditor::mouseUp: it lays out the frame, asks
expose::frame::handleClick which button was hit, and calls the processor's request method.
This test compiles a driver against the real plugin/src/ExposeFrame.h (JUCE-free) and runs
that same path:

  * Send role: a click at the centre of the MEASURE button sets measClick and no other flag;
    the button lies fully inside the 720 x 360 frame and is painted in the accent colour;
  * Return role: the same point sets nothing (the Return only listens);
  * about drawer open: the button is inert;
  * clicks on CALIBRATE / DIFFERENCE still report only their own flag;
  * ExposeEditor.cpp passes &measClick to handleClick and calls proc_.requestMeasure().

No compiler FAILS (never skips): the wiring is unverified without it.

    python -m pytest tests/test_measure_wire_live.py -q
"""
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRAME = os.path.join(ROOT, "plugin", "src", "ExposeFrame.h")
EDITOR = os.path.join(ROOT, "plugin", "src", "ExposeEditor.cpp")
sys.path.insert(0, os.path.dirname(__file__))
from test_abx_cpp_live import _compile  # noqa: E402

DRIVER = r'''
#include "%s"
#include <cstdio>
using namespace expose;
static void click(const char* tag, frame::Role role, bool aboutOpen, double x, double y) {
    ui::UiState st; st.aboutOpen = aboutOpen;
    const frame::FrameLayout F = frame::layoutFrame(frame::kWidth, frame::kHeight, 1.0, role);
    bool site = false, cal = false, diff = false, meas = false;
    frame::handleClick(st, F, x, y, site, &cal, role, &diff, &meas);
    std::printf("CLICK tag=%%s cal=%%d diff=%%d meas=%%d\n", tag, cal ? 1 : 0, diff ? 1 : 0, meas ? 1 : 0);
}
int main() {
    const frame::FrameLayout F = frame::layoutFrame(frame::kWidth, frame::kHeight, 1.0, frame::Role::Send);
    const ui::Rect b = F.measButton;
    std::printf("RECT x=%%.1f y=%%.1f r=%%.1f btm=%%.1f W=%%d H=%%d\n", b.x, b.y, b.x + b.w, b.bottom(), frame::kWidth, frame::kHeight);
    std::fflush(stdout);
    if (b.x < 0 || b.y < 0 || b.x + b.w > frame::kWidth || b.bottom() > frame::kHeight) return 3;  // off-frame
    const double cx = b.x + b.w * 0.5, cy = b.y + b.h * 0.5;
    click("send_meas", frame::Role::Send, false, cx, cy);
    click("return_meas", frame::Role::Return, false, cx, cy);
    click("send_meas_about", frame::Role::Send, true, cx, cy);
    click("send_cal", frame::Role::Send, false, F.calButton.x + 4.0, F.calButton.y + 4.0);
    click("send_diff", frame::Role::Send, false, F.diffButton.x + 4.0, F.diffButton.y + 4.0);
    const ui::Theme t{};
    std::fflush(stdout);
    for (int r = 0; r < 2; ++r) {
        const frame::Role role = r == 0 ? frame::Role::Send : frame::Role::Return;
        ui::Canvas cv(frame::kWidth, frame::kHeight, t.bg);
        frame::compose(cv, ui::UiState{}, 1.0, role, t);
        // sample just inside the button's top-left corner (clear of the label glyphs)
        const int px = static_cast<int>(b.x) + 3, py = static_cast<int>(b.y) + 3;
        const unsigned char* q = cv.rgba().data() + (static_cast<size_t>(py) * frame::kWidth + px) * 4;
        std::printf("PIX role=%%s r=%%d g=%%d b=%%d\n", r == 0 ? "send" : "return", q[0], q[1], q[2]);
    }
    return 0;
}
'''

ACCENT = (255, 184, 0)


def _run(tmp_path):
    src = tmp_path / "meas_wire.cpp"
    src.write_text(DRIVER % FRAME.replace("\\", "/"))
    exe = str(tmp_path / ("meas_wire.exe" if os.name == "nt" else "meas_wire"))
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile ok=%s" % ok)
    assert ok, "driver failed to compile against ExposeFrame.h (no measClick wiring?):\n" + log[-3000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    out = r.stdout
    print(out, "rc=%d" % r.returncode)
    assert r.returncode == 0 and out.strip(), "driver rc %d (3 = MEASURE button off-frame)" % r.returncode
    clicks = {m[0]: (int(m[1]), int(m[2]), int(m[3]))
              for m in re.findall(r"CLICK tag=(\w+) cal=(\d) diff=(\d) meas=(\d)", out)}
    rect = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([\d.]+)", out.splitlines()[0]))
    pix = {m[0]: tuple(int(v) for v in m[1:]) for m in re.findall(r"PIX role=(\w+) r=(\d+) g=(\d+) b=(\d+)", out)}
    return clicks, rect, pix


def test_frame_measure_click_and_paint(tmp_path):
    clicks, rect, pix = _run(tmp_path)
    assert clicks["send_meas"] == (0, 0, 1), clicks
    assert clicks["return_meas"] == (0, 0, 0), clicks
    assert clicks["send_meas_about"] == (0, 0, 0), clicks
    assert clicks["send_cal"] == (1, 0, 0), clicks
    assert clicks["send_diff"] == (0, 1, 0), clicks
    assert 0 <= rect["x"] and rect["r"] <= rect["W"] and 0 <= rect["y"] and rect["btm"] <= rect["H"], rect
    assert pix["send"] == ACCENT, pix
    assert pix["return"] != ACCENT, pix


def test_editor_forwards_measure_click():
    src = open(EDITOR, encoding="utf-8").read()
    body = src[src.index("ExposeEditor::mouseUp"):src.index("ExposeEditor::mouseMove")]
    has_arg = re.search(r"handleClick\([^;]*&measClick\s*\)", body, re.S) is not None
    has_call = re.search(r"if\s*\(\s*measClick\s*\)\s*proc_\.requestMeasure\(\)", body) is not None
    print("handleClick(&measClick)=%s requestMeasure()=%s" % (has_arg, has_call))
    assert has_arg and has_call
