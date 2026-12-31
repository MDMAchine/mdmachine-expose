"""The plugin editor (VST3 / CLAP / Standalone all share ExposeEditor) has a clickable control strip.

Card expose-v1-editor-controls-shots-1216 (Alex review 2026-12-16): the Send showed big empty space
and the Return had no interactive controls. The frame now ends in a 56 px control strip with mode
tabs 01 CALIBRATE | 02 DIFFERENCE | 03 MEASURE on both roles and FIRE BURST on the Send, which
plays the selected mode's stimulus. On the Return the 02 / 03 tab picks the right column.

Like tests/test_return_last_run_mode_live.py this lifts the real statements out of
plugin/src/ExposeEditor.cpp (paint: calView() read through compose(...) plus the cache*
assignments; mouseUp: the strip block from "const int hit" up to "bool openSite") into a
JUCE-free stub editor, compiles it against the real plugin/src/ExposeFrame.h and checks:

  1. the frame has a strip band below the 360 px content (kHeight >= 400);
  2. Send: the band paints > 3000 px (tabs + FIRE BURST); Return: > 2000 px (tabs);
  3. clicks through the lifted mouseUp: tab 02 then FIRE BURST requests DIFFERENCE once,
     tab 03 then FIRE BURST requests MEASURE once, tab 01 then FIRE BURST requests CALIBRATE once;
     a tab click recomposes the frame (cache key); FIRE BURST on the Return requests nothing;
  4. Return with MEASURE Done but a later DIFFERENCE run (last=2): tab 03 shows the MEASURE
     panel (> 2000 px change in the right column vs tab 01).

EXPOSE_PANEL_ROOT=<tree> points it at another checkout (fail-first on master).
No compiler FAILS (never skips).

    python -m pytest tests/test_editor_control_strip_live.py -q -s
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


def _parts():
    src = open(EDITOR, encoding="utf-8").read()
    body = src[src.index("void ExposeEditor::paint("):src.index("void ExposeEditor::mouseUp")]
    start = body.index("const expose::frame::CalView cal")
    call = body.index("expose::frame::compose(", start)
    head = body[start:body.index("\n", call)]
    assigns = "\n".join(l for l in body.splitlines()
                        if re.match(r"\s*cache[A-Z]\w*_\s*=\s*[^=].*;\s*$", l))
    mu = src[src.index("void ExposeEditor::mouseUp"):src.index("void ExposeEditor::mouseMove")]
    if "const int hit" in mu:
        click = mu[mu.index("const int hit"):mu.index("bool openSite")]
    else:
        click = "(void)e; return;  // no control strip in this tree\n"
    return head, assigns, click


DRIVER = r'''
#include "%(frame)s"
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace expose;
struct Proc {
    frame::Role r = frame::Role::Send;
    frame::DiffView dv;
    frame::MeasView mv;
    int last = 0, cal = 0, dif = 0, mea = 0;
    frame::Role role() const { return r; }
    frame::CalView calView() const { return frame::CalView{}; }
    frame::DiffView diffView() const { return dv; }
    frame::MeasView measView() const { return mv; }
    int lastRunMode() const { return last; }
    void requestCalibrate() { ++cal; }
    void requestDifference() { ++dif; }
    void requestMeasure() { ++mea; }
};
struct Pt { double x, y; };
struct Ev { Pt position; };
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
    int getWidth() const { return frame::kWidth; }
    int getHeight() const { return frame::kHeight; }
    void repaint() {}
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
    void mouseUp(const Ev& e) {
        // ---- lifted from ExposeEditor::mouseUp ----
%(click)s
    }
};
static long band(const std::vector<std::uint8_t>& a) {  // non-background px below the 360 px content
    const ui::Theme t;
    long n = 0;
    for (int y = 360; y < frame::kHeight; ++y)
        for (int x = 0; x < frame::kWidth; ++x) {
            const size_t i = (static_cast<size_t>(y) * frame::kWidth + x) * 4;
            ui::Canvas probe(1, 1, t.bg);
            const std::vector<std::uint8_t>& b = probe.rgba();
            if (a[i] != b[0] || a[i + 1] != b[1] || a[i + 2] != b[2]) ++n;
        }
    return n;
}
static long rightDiff(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    long n = 0;
    for (int y = 0; y < 360 && y < frame::kHeight; ++y)
        for (int x = 370; x < frame::kWidth; ++x) {
            const size_t i = (static_cast<size_t>(y) * frame::kWidth + x) * 4;
            if (a[i] != b[i] || a[i + 1] != b[i + 1] || a[i + 2] != b[i + 2]) ++n;
        }
    return n;
}
static Ev at(const ui::Rect& r) { return Ev{Pt{r.x + r.w * 0.5, r.y + r.h * 0.5}}; }
int main() {
    std::printf("HEIGHT %%d\n", frame::kHeight);
    Proc s; Editor es(s); es.paint();
    Proc r; r.r = frame::Role::Return; Editor er(r); er.paint();
    std::printf("BAND send=%%ld return=%%ld\n", band(es.shown), band(er.shown));
#ifdef EXPOSE_FRAME_CONTROLS
    const frame::ControlStrip S = frame::layoutStrip(frame::kWidth, frame::kHeight, 1.0);
    const int n0 = es.composed;
    es.mouseUp(at(S.tab[1])); es.paint();
    const int recomposed = es.composed - n0;
    es.mouseUp(at(S.fire));
    std::printf("FIRE02 cal=%%d dif=%%d mea=%%d recomposed=%%d\n", s.cal, s.dif, s.mea, recomposed);
    es.mouseUp(at(S.tab[2])); es.mouseUp(at(S.fire));
    std::printf("FIRE03 cal=%%d dif=%%d mea=%%d\n", s.cal, s.dif, s.mea);
    es.mouseUp(at(S.tab[0])); es.mouseUp(at(S.fire));
    std::printf("FIRE01 cal=%%d dif=%%d mea=%%d\n", s.cal, s.dif, s.mea);
    er.mouseUp(at(S.fire));
    std::printf("RETFIRE cal=%%d dif=%%d mea=%%d\n", r.cal, r.dif, r.mea);
    // Return: MEASURE Done, then a DIFFERENCE run started (last=2): tab 03 brings MEASURE back
    r.mv.state = frame::MeasState::Done; r.mv.fs = 48000; r.last = 2; r.dv.state = frame::DiffState::Capturing;
    er.paint();
    const std::vector<std::uint8_t> tab1 = er.shown;
    er.mouseUp(at(S.tab[2])); er.paint();
    std::printf("RETTAB03 right=%%ld\n", rightDiff(er.shown, tab1));
#else
    std::printf("FIRE02 cal=0 dif=0 mea=0 recomposed=0\nFIRE03 cal=0 dif=0 mea=0\nFIRE01 cal=0 dif=0 mea=0\n");
    std::printf("RETFIRE cal=0 dif=0 mea=0\nRETTAB03 right=0\n");
#endif
    return 0;
}
'''


def test_editor_control_strip(tmp_path):
    head, assigns, click = _parts()
    src = tmp_path / "strip.cpp"
    src.write_text(DRIVER % {"frame": FRAME.replace("\\", "/"), "head": head, "assigns": assigns, "click": click})
    exe = str(tmp_path / ("strip.exe" if os.name == "nt" else "strip"))
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile ok=%s root=%s" % (ok, ROOT))
    assert ok, "lifted ExposeEditor failed to compile against ExposeFrame.h:\n" + log[-3000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=120)
    print(r.stdout, "rc=%d" % r.returncode)
    assert r.returncode == 0, r.stderr
    o = r.stdout
    num = lambda pat: tuple(int(v) for v in re.search(pat, o).groups())
    (h,) = num(r"HEIGHT (\d+)")
    bs, br = num(r"BAND send=(\d+) return=(\d+)")
    f2 = num(r"FIRE02 cal=(\d+) dif=(\d+) mea=(\d+) recomposed=(\d+)")
    f3 = num(r"FIRE03 cal=(\d+) dif=(\d+) mea=(\d+)")
    f1 = num(r"FIRE01 cal=(\d+) dif=(\d+) mea=(\d+)")
    rf = num(r"RETFIRE cal=(\d+) dif=(\d+) mea=(\d+)")
    (rt,) = num(r"RETTAB03 right=(\d+)")
    assert h >= 400, "no control strip band below the 360 px content (kHeight=%d)" % h
    assert bs > 3000 and br > 2000, "control strip not painted: send=%d return=%d px" % (bs, br)
    assert f2 == (0, 1, 0, 1), "tab 02 + FIRE BURST must request DIFFERENCE once and recompose: %s" % (f2,)
    assert f3 == (0, 1, 1), "tab 03 + FIRE BURST must request MEASURE once: %s" % (f3,)
    assert f1 == (1, 1, 1), "tab 01 + FIRE BURST must request CALIBRATE once: %s" % (f1,)
    assert rf == (0, 0, 0), "FIRE BURST on the Return must request nothing: %s" % (rf,)
    assert rt > 2000, "Return tab 03 did not bring the MEASURE panel into the right column (%d px)" % rt
