"""Mode 03 MEASURE results panel on the Return (card expose-v1-mode03-return-panel-1216).

Compiles a driver against the real plugin/src/ExposeFrame.h (JUCE-free) and checks:
  * measRows(Return, Done) gives STATE + 7 per-step THD rows + the 16.5k / 19.1k floor rows,
    with the formatted values; a running state reads N-A for every value;
  * compose(Return, meas Done) paints the panel in the right column (a large pixel change vs
    meas Idle) and the last row ends inside the 720 x 360 frame;
  * MeasView::operator== sees a single THD change (the editor repaint cache depends on it).
Static checks: ExposeEditor.cpp reads proc_.measView() into the cache key, and
ExposeProcessor::measView() never reads meas_ (rebuilt in prepareToPlay).

EXPOSE_PANEL_ROOT=<tree> points the test at another checkout (fail-first on master).
No compiler FAILS (never skips).

    python -m pytest tests/test_measure_return_panel_live.py -q
"""
import os
import re
import subprocess
import sys

ROOT = os.environ.get("EXPOSE_PANEL_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FRAME = os.path.join(ROOT, "plugin", "src", "ExposeFrame.h")
EDITOR = os.path.join(ROOT, "plugin", "src", "ExposeEditor.cpp")
PROC = os.path.join(ROOT, "plugin", "src", "ExposeProcessor.cpp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_abx_cpp_live import _compile  # noqa: E402

DRIVER = r'''
#include "%s"
#include <cstdio>
using namespace expose;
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
int main() {
    const frame::MeasView d = doneView();
    const auto rows = frame::measRows(frame::Role::Return, d);
    std::printf("ROWS %%d\n", static_cast<int>(rows.size()));
    for (size_t i = 0; i < rows.size(); ++i) std::printf("ROW %%d|%%s|%%s\n", static_cast<int>(i), rows[i].label.c_str(), rows[i].value.c_str());
    frame::MeasView run = d; run.state = frame::MeasState::Capturing;
    int na = 0;
    for (const auto& r : frame::measRows(frame::Role::Return, run)) if (r.value == "N-A") ++na;
    std::printf("RUN_NA %%d\n", na);
    frame::MeasView d2 = d; d2.thdDb[3] += 0.01;
    std::printf("EQ same=%%d changed=%%d\n", (d == doneView()) ? 1 : 0, (d == d2) ? 1 : 0);
    ui::Theme t;
    ui::UiState st;
    ui::Canvas a(frame::kWidth, frame::kHeight, t.bg), b(frame::kWidth, frame::kHeight, t.bg);
    frame::compose(a, st, 1.0, frame::Role::Return, t, frame::CalView{}, frame::DiffView{}, frame::MeasView{});
    const frame::FrameLayout F = frame::compose(b, st, 1.0, frame::Role::Return, t, frame::CalView{}, frame::DiffView{}, d);
    long right = 0, left = 0;
    for (int y = 0; y < frame::kHeight; ++y)
        for (int x = 0; x < frame::kWidth; ++x) {
            const size_t i = (static_cast<size_t>(y) * frame::kWidth + x) * 4;
            const bool diff = a.rgba()[i] != b.rgba()[i] || a.rgba()[i + 1] != b.rgba()[i + 1] || a.rgba()[i + 2] != b.rgba()[i + 2];
            if (diff) { if (x >= 370) ++right; else ++left; }
        }
    const double lastBottom = F.measRowsRect.y + 9 * F.measStep + 7.0 * F.measCell;
    std::printf("PIX right=%%ld left=%%ld last_bottom=%%.1f H=%%d\n", right, left, lastBottom, frame::kHeight);
    return 0;
}
'''


def _run(tmp_path):
    src = tmp_path / "panel_driver.cpp"
    src.write_text(DRIVER % FRAME.replace("\\", "/"))
    exe = str(tmp_path / "panel_driver.exe")
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile ok=%s root=%s" % (ok, ROOT))
    assert ok, "driver failed to compile against ExposeFrame.h (no measRows / compose MeasView?):\n" + log[-2000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    print(r.stdout)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_return_measure_panel(tmp_path):
    out = _run(tmp_path)
    rows = dict((int(m[0]), (m[1], m[2])) for m in re.findall(r"ROW (\d+)\|([^|]*)\|(.*)", out))
    assert len(rows) == 10, rows
    assert rows[0] == ("STATE", "THD MEASURED"), rows[0]
    assert rows[1] == ("THD -40.0 DBFS", "-72.10 DB 0.025%"), rows[1]
    assert rows[7] == ("THD -1.0 DBFS", "-66.10 DB 0.175%"), rows[7]
    assert rows[8] == ("FLOOR 16.5K", "-110.20 DBFS"), rows[8]
    assert rows[9] == ("FLOOR 19.1K", "-104.50 DBFS"), rows[9]
    assert int(re.search(r"RUN_NA (\d+)", out).group(1)) == 9
    m = re.search(r"EQ same=(\d) changed=(\d)", out)
    assert (m.group(1), m.group(2)) == ("1", "0"), m.group(0)
    p = re.search(r"PIX right=(\d+) left=(\d+) last_bottom=([\d.]+) H=(\d+)", out)
    right, left, bottom, h = int(p.group(1)), int(p.group(2)), float(p.group(3)), int(p.group(4))
    assert right > 2000, "panel barely painted: %d px changed in the right column" % right
    assert left == 0, "MEASURE panel touched the left column: %d px" % left
    assert bottom <= h, "last MEASURE row ends at %.1f, frame is %d" % (bottom, h)


def test_editor_cache_watches_measview_and_measview_is_safe():
    ed = open(EDITOR, encoding="utf-8").read()
    proc = open(PROC, encoding="utf-8").read()
    body = re.search(r"MeasView ExposeProcessor::measView\(\) const \{(.*?)\n\}", proc, re.S).group(1)
    n_meas_view = ed.count("proc_.measView()")
    n_cache = len(re.findall(r"meas == cacheMeas_", ed))
    n_unsafe = len(re.findall(r"\bmeas_\.", body))
    print("editor measView()=%d cache_key=%d  measView meas_ reads=%d" % (n_meas_view, n_cache, n_unsafe))
    assert n_meas_view == 1 and n_cache == 1, "editor repaint cache does not watch measView()"
    assert n_unsafe == 0, "measView() still reads meas_ (rebuilt in prepareToPlay)"
