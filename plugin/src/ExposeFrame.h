// EXPOSE slice 4: the editor frame, composed on the slice 14 CPU vector UI.
//
// Header-only C++17, standard library plus cpp/expose/VectorUi.h only (no JUCE
// here), so the frame is testable without a window. The plugin editor renders
// this canvas and blits it; nothing is drawn through a GPU API.
//   - the slice 14 masthead (accent EXPOSE V1.0 badge, ABOUT link, About drawer)
//   - the role title (EXPOSE SEND or EXPOSE RETURN) under the masthead
//   - inside the open About drawer, an underlined MDMACHINE.AUDIO link; a click
//     on it asks the host to open kSiteUrl
// Allocates; UI thread only.
#pragma once

#include "../../cpp/expose/VectorUi.h"

#include <cstdio>
#include <string>
#include <vector>

namespace expose {
namespace frame {

enum class Role { Send, Return };

// Mode 01 CALIBRATE view model, filled by the editor from the processor.
enum class CalState { Idle = 0, Sending, Capturing, Analysing, Done, NotFound, RateMismatch };

struct CalView {
    CalState state = CalState::Idle;
    double sentDb = 0.0, receivedDb = 0.0, deltaDb = 0.0, correlation = 0.0;
    int polarity = 1;
    bool haveSent = false;
    // Matched-filter chain latency (burst position in the capture minus Send's lead-in).
    bool haveLatency = false;
    double latencySamples = 0.0, latencyMs = 0.0;
    bool operator==(const CalView& o) const {
        return state == o.state && sentDb == o.sentDb && receivedDb == o.receivedDb && deltaDb == o.deltaDb &&
               correlation == o.correlation && polarity == o.polarity && haveSent == o.haveSent &&
               haveLatency == o.haveLatency && latencySamples == o.latencySamples && latencyMs == o.latencyMs;
    }
};

// Mode 02 DIFFERENCE view model.
enum class DiffState { Idle = 0, Sending, Capturing, Analysing, Done, NoSignal, NotFound, RateMismatch };

struct DiffView {
    DiffState state = DiffState::Idle;
    double residualDb = 0.0, levelDbfs = 0.0, calGainDb = 0.0, correlation = 0.0;
    bool usedCal = false;
    bool haveLatency = false;
    double latencySamples = 0.0, latencyMs = 0.0;
    bool operator==(const DiffView& o) const {
        return state == o.state && residualDb == o.residualDb && levelDbfs == o.levelDbfs && calGainDb == o.calGainDb &&
               correlation == o.correlation && usedCal == o.usedCal && haveLatency == o.haveLatency &&
               latencySamples == o.latencySamples && latencyMs == o.latencyMs;
    }
};

// Mode 03 MEASURE view model (the state machine is the DIFFERENCE one).
using MeasState = DiffState;
constexpr int kMeasSteps = 7, kMeasProbes = 2;
struct MeasView {
    MeasState state = MeasState::Idle;
    int fs = 0;
    double levels[kMeasSteps] = {}, thdDb[kMeasSteps] = {}, thdPct[kMeasSteps] = {}, fundamentalDbfs[kMeasSteps] = {};
    double probeHz[kMeasProbes] = {}, floorTotalDbfs[kMeasProbes] = {}, floorPeakDbfs[kMeasProbes] = {};
    double correlation = 0.0;
    bool haveLatency = false;
    double latencySamples = 0.0, latencyMs = 0.0;
    bool operator==(const MeasView& o) const {
        if (state != o.state || fs != o.fs || correlation != o.correlation || haveLatency != o.haveLatency ||
            latencySamples != o.latencySamples || latencyMs != o.latencyMs)
            return false;
        for (int j = 0; j < kMeasSteps; ++j)
            if (levels[j] != o.levels[j] || thdDb[j] != o.thdDb[j] || thdPct[j] != o.thdPct[j] ||
                fundamentalDbfs[j] != o.fundamentalDbfs[j])
                return false;
        for (int p = 0; p < kMeasProbes; ++p)
            if (probeHz[p] != o.probeHz[p] || floorTotalDbfs[p] != o.floorTotalDbfs[p] || floorPeakDbfs[p] != o.floorPeakDbfs[p])
                return false;
        return true;
    }
};

inline std::string fmtDb(double v, bool sign) {
    char b[32];
    if (v > -0.005 && v < 0.005) v = 0.0;  // never print a negative zero
    std::snprintf(b, sizeof b, sign ? "%+.2f DB" : "%.2f DB", v);
    return b;
}

// "37.0 SMP" and "0.77 MS" (never a negative zero).
inline std::string fmtLatSamples(double samples) {
    if (samples > -0.05 && samples < 0.05) samples = 0.0;
    char b[32];
    std::snprintf(b, sizeof b, "%.1f SMP", samples);
    return b;
}
inline std::string fmtLatMs(double ms) {
    if (ms > -0.005 && ms < 0.005) ms = 0.0;
    char b[32];
    std::snprintf(b, sizeof b, "%.2f MS", ms);
    return b;
}

// One label / value row of the CALIBRATE panel.
struct CalRow {
    std::string label, value;
};

inline const char* calStateText(Role r, CalState s) {
    switch (s) {
        case CalState::Idle: return r == Role::Send ? "READY" : "WAITING FOR SEND";
        case CalState::Sending: return "SENDING BURST";
        case CalState::Capturing: return "CAPTURING";
        case CalState::Analysing: return "ANALYSING";
        case CalState::Done: return r == Role::Send ? "BURST SENT" : "BURST DETECTED";
        case CalState::NotFound: return "NO BURST FOUND";
        case CalState::RateMismatch: return "RATE MISMATCH";
    }
    return "";
}

inline std::vector<CalRow> calRows(Role r, const CalView& v) {
    std::vector<CalRow> rows;
    rows.push_back({"STATE", calStateText(r, v.state)});
    if (r == Role::Send) {
        rows.push_back({"SENT", v.haveSent ? fmtDb(v.sentDb, false) + " RMS" : "N-A"});
        return rows;
    }
    const bool det = v.state == CalState::Done;
    rows.push_back({"SENT", v.haveSent ? fmtDb(v.sentDb, false) + " RMS" : "N-A"});
    rows.push_back({"RECEIVED", det ? fmtDb(v.receivedDb, false) + " RMS" : "N-A"});
    rows.push_back({"DELTA", det ? fmtDb(v.deltaDb, true) : "N-A"});
    rows.push_back({"POLARITY", det ? (v.polarity < 0 ? "INVERTED" : "NORMAL") : "N-A"});
    char b[32];
    std::snprintf(b, sizeof b, "%.3f", v.correlation);
    rows.push_back({"MATCH", (det || v.state == CalState::NotFound) ? std::string(b) : std::string("N-A")});
    return rows;
}

inline const char* diffStateText(Role r, DiffState s) {
    switch (s) {
        case DiffState::Idle: return r == Role::Send ? "READY" : "WAITING FOR SEND";
        case DiffState::Sending: return "SENDING BURST";
        case DiffState::Capturing: return "CAPTURING";
        case DiffState::Analysing: return "NULLING";
        case DiffState::Done: return r == Role::Send ? "BURST SENT" : "NULL MEASURED";
        case DiffState::NoSignal: return "NO SIGNAL";
        case DiffState::NotFound: return "NO BURST FOUND";
        case DiffState::RateMismatch: return "RATE MISMATCH";
    }
    return "";
}

// Residual meter: 0 = a perfect null (-100 dB or lower), 1 = nothing nulled (0 dB or higher).
constexpr double kMeterFloorDb = -100.0;
inline double meterFill(const DiffView& v) {
    if (v.state != DiffState::Done) return 0.0;
    const double f = (v.residualDb - kMeterFloorDb) / (0.0 - kMeterFloorDb);
    return f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
}

inline std::vector<CalRow> diffRows(Role r, const DiffView& v) {
    std::vector<CalRow> rows;
    rows.push_back({"STATE", diffStateText(r, v.state)});
    if (r == Role::Send) return rows;
    const bool done = v.state == DiffState::Done;
    rows.push_back({"RESIDUAL", done ? fmtDb(v.residualDb, true) : "N-A"});
    rows.push_back({"LEVEL", done ? fmtDb(v.levelDbfs, true) + "FS" : "N-A"});
    rows.push_back({"ALIGN GAIN", done ? (v.usedCal ? "CAL " + fmtDb(v.calGainDb, true) : std::string("UNITY")) : "N-A"});
    return rows;
}

// Mode 03 MEASURE rows (Return): STATE, one THD row per step level, one floor row per probe.
// Values read N-A until the state is Done (same state machine and texts as DIFFERENCE).
inline std::vector<CalRow> measRows(Role r, const MeasView& v) {
    std::vector<CalRow> rows;
    const char* st = diffStateText(r, v.state);
    if (v.state == MeasState::Analysing) st = "MEASURING";
    if (v.state == MeasState::Done && r == Role::Return) st = "THD MEASURED";
    rows.push_back({"STATE", st});
    if (r == Role::Send) return rows;
    const bool done = v.state == MeasState::Done;
    char b[64];
    for (int j = 0; j < kMeasSteps; ++j) {
        const double lv = (v.levels[j] > -0.05 && v.levels[j] < 0.05) ? 0.0 : v.levels[j];
        std::snprintf(b, sizeof b, "THD %+.1f DBFS", lv);
        std::string val = "N-A";
        if (done) {
            char p[32];
            std::snprintf(p, sizeof p, " %.3f%%", v.thdPct[j]);
            val = fmtDb(v.thdDb[j], true) + p;
        }
        rows.push_back({b, val});
    }
    for (int p = 0; p < kMeasProbes; ++p) {
        std::snprintf(b, sizeof b, "FLOOR %.1fK", v.probeHz[p] / 1000.0);
        rows.push_back({b, done ? fmtDb(v.floorTotalDbfs[p], true) + "FS" : std::string("N-A")});
    }
    return rows;
}

// Return's LATENCY readout (top right, beside the title): the matched-filter delay of the most recent
// capture, from whichever mode ran it. Two rows (samples, then ms) so a 5 digit value still fits.
inline std::vector<CalRow> latencyRows(Role r, const CalView& c, const DiffView& d) {
    std::vector<CalRow> rows;
    if (r == Role::Send) return rows;
    if (c.haveLatency) {
        rows.push_back({"LATENCY", fmtLatSamples(c.latencySamples)});
        rows.push_back({"", fmtLatMs(c.latencyMs)});
    } else if (d.haveLatency) {
        rows.push_back({"LATENCY", fmtLatSamples(d.latencySamples)});
        rows.push_back({"", fmtLatMs(d.latencyMs)});
    } else {
        rows.push_back({"LATENCY", "N-A"});
    }
    return rows;
}

constexpr const char* kSiteUrl = "https://mdmachine.audio";
constexpr const char* kSiteText = "MDMACHINE.AUDIO";
constexpr int kWidth = 720;
constexpr int kHeight = 416;  // 360 content + 56 control strip (mode tabs, FIRE BURST)

inline const char* roleTitle(Role r) { return r == Role::Send ? "EXPOSE SEND" : "EXPOSE RETURN"; }
inline const char* roleLine(Role r) {
    return r == Role::Send ? "SIGNAL TAP BEFORE THE CHAIN" : "SIGNAL TAP AFTER THE CHAIN";
}

constexpr const char* kCalTitle = "MODE 01 CALIBRATE";
constexpr const char* kCalButton = "CALIBRATE";
constexpr const char* kDiffTitle = "MODE 02 DIFFERENCE";
constexpr const char* kDiffButton = "DIFFERENCE";
constexpr const char* kMeasButton = "MEASURE";
constexpr const char* kMeasTitle = "MODE 03 MEASURE";

struct FrameLayout {
    ui::Layout ui;
    ui::Rect title, line, url;
    ui::Rect calTitle, calButton, calButtonText, rows;
    ui::Rect diffTitle, diffButton, diffButtonText, diffRowsRect, meter, latency;
    ui::Rect measButton, measButtonText;  // Mode 03 MEASURE (Send: beside DIFFERENCE, same row)
    // Return: once a MEASURE run has started, its results take the right column (title at diffTitle,
    // rows from measRowsRect in a 1.5x cell so all 10 rows fit the 360 px frame).
    ui::Rect measRowsRect;
    double measCell = 1.5, measStep = 15.0, measValueDx = 132.0;
    double rowStep = 22.0, labelCell = 2.0, valueX = 140.0;
};

inline FrameLayout layoutFrame(int w, int h, double s, Role role) {
    FrameLayout F;
    F.ui = ui::layoutUi(w, h, s);
    const double tcell = 4.0 * s;
    F.title = ui::Rect{24.0 * s, F.ui.bar.h + 32.0 * s, ui::textWidth(roleTitle(role), tcell), 7.0 * tcell};
    const double lcell = 2.0 * s;
    F.line = ui::Rect{24.0 * s, F.title.bottom() + 20.0 * s, ui::textWidth(roleLine(role), lcell), 7.0 * lcell};
    const double ucell = 2.0 * s;
    const double uw = ui::textWidth(kSiteText, ucell);
    F.url = ui::Rect{F.ui.drawer.x + 20.0 * s, F.ui.drawer.y + 84.0 * s, uw, 7.0 * ucell + 6.0 * s};
    F.calTitle = ui::Rect{24.0 * s, F.line.bottom() + 24.0 * s, ui::textWidth(kCalTitle, 2.0 * s), 14.0 * s};
    const double bcell = 2.0 * s;
    const double bw = ui::textWidth(kCalButton, bcell);
    F.calButton = ui::Rect{24.0 * s, F.calTitle.bottom() + 16.0 * s, bw + 32.0 * s, 36.0 * s};
    F.calButtonText = ui::Rect{F.calButton.x + 16.0 * s, F.calButton.y + (F.calButton.h - 7.0 * bcell) * 0.5, bw, 7.0 * bcell};
    F.rows = ui::Rect{24.0 * s, F.calTitle.bottom() + 16.0 * s, 0.0, 0.0};
    const double dx = 380.0 * s;
    F.diffTitle = ui::Rect{dx, F.calTitle.y, ui::textWidth(kDiffTitle, 2.0 * s), 14.0 * s};
    const double dw = ui::textWidth(kDiffButton, bcell);
    F.diffButton = ui::Rect{dx, F.calButton.y, dw + 32.0 * s, 36.0 * s};
    F.diffButtonText = ui::Rect{F.diffButton.x + 16.0 * s, F.diffButton.y + (F.diffButton.h - 7.0 * bcell) * 0.5, dw, 7.0 * bcell};
    F.diffRowsRect = ui::Rect{dx, F.rows.y, 0.0, 0.0};
    F.meter = ui::Rect{dx, F.rows.y + 4.0 * 22.0 * s + 8.0 * s, 300.0 * s, 14.0 * s};
    F.latency = ui::Rect{dx, F.title.y + 4.0 * s, 0.0, 0.0};
    const double mw = ui::textWidth(kMeasButton, bcell);
    F.measButton = ui::Rect{F.diffButton.x + F.diffButton.w + 16.0 * s, F.diffButton.y, mw + 32.0 * s, 36.0 * s};
    F.measButtonText = ui::Rect{F.measButton.x + 16.0 * s, F.measButton.y + (F.measButton.h - 7.0 * bcell) * 0.5, mw, 7.0 * bcell};
    F.measRowsRect = ui::Rect{dx, F.rows.y, 340.0 * s, (1 + kMeasSteps + kMeasProbes) * 15.0 * s};
    F.measCell = 1.5 * s;
    F.measStep = 15.0 * s;
    F.measValueDx = 132.0 * s;
    F.rowStep = 22.0 * s;
    F.labelCell = 2.0 * s;
    F.valueX = 24.0 * s + 11.0 * 6.0 * 2.0 * s;
    return F;
}

// Control strip (bottom band, both roles): mode tabs 01 CALIBRATE | 02 DIFFERENCE | 03 MEASURE,
// plus FIRE BURST on the Send, which plays the selected mode's stimulus. On the Return the
// 02 / 03 tab picks which panel the right column shows. Hidden while the About drawer is open.
#define EXPOSE_FRAME_CONTROLS 1
constexpr double kStripH = 56.0;
constexpr const char* kTabText[3] = {"01 CALIBRATE", "02 DIFFERENCE", "03 MEASURE"};
constexpr const char* kFireButton = "FIRE BURST";

struct ControlStrip {
    ui::Rect band, tab[3], tabText[3], fire, fireText;
};

inline ControlStrip layoutStrip(int w, int h, double s) {
    ControlStrip S;
    S.band = ui::Rect{0.0, h - kStripH * s, static_cast<double>(w), kStripH * s};
    const double cell = 1.5 * s, th = 7.0 * cell;
    double x = 24.0 * s;
    const double y = S.band.y + 12.0 * s, bh = 32.0 * s;
    for (int i = 0; i < 3; ++i) {
        const double tw = ui::textWidth(kTabText[i], cell);
        S.tab[i] = ui::Rect{x, y, tw + 20.0 * s, bh};
        S.tabText[i] = ui::Rect{x + 10.0 * s, y + (bh - th) * 0.5, tw, th};
        x += S.tab[i].w + 8.0 * s;
    }
    const double fw = ui::textWidth(kFireButton, 2.0 * s);
    S.fire = ui::Rect{w - 24.0 * s - (fw + 32.0 * s), y, fw + 32.0 * s, bh};
    S.fireText = ui::Rect{S.fire.x + 16.0 * s, y + (bh - 14.0 * s) * 0.5, fw, 14.0 * s};
    return S;
}

inline void drawStrip(ui::Canvas& cv, const ControlStrip& S, double s, Role role, int selMode, const ui::Theme& t) {
    ui::Path sep;
    sep.addRect(ui::Rect{0.0, S.band.y, S.band.w, s});
    cv.fill(sep, t.link);
    for (int i = 0; i < 3; ++i) {
        const bool on = selMode == i + 1;
        const ui::Rect r = S.tab[i];
        ui::Path bg;
        bg.addRect(r);
        cv.fill(bg, on ? t.accent : t.link);
        if (!on) {
            ui::Path in;
            in.addRect(ui::Rect{r.x + s, r.y + s, r.w - 2.0 * s, r.h - 2.0 * s});
            cv.fill(in, t.bar);
        }
        ui::Path tx;
        ui::addText(tx, kTabText[i], S.tabText[i].x, S.tabText[i].y, 1.5 * s);
        cv.fill(tx, on ? t.ink : t.text);
    }
    if (role == Role::Send) {
        ui::Path bg;
        bg.addRect(S.fire);
        cv.fill(bg, t.accent);
        ui::Path tx;
        ui::addText(tx, kFireButton, S.fireText.x, S.fireText.y, 2.0 * s);
        cv.fill(tx, t.ink);
    }
}

// Strip hit test: 0 none, 1..3 mode tab, 4 FIRE BURST (Send only). Nothing while About is open.
inline int stripClick(const ControlStrip& S, const ui::UiState& st, Role role, double x, double y) {
    if (st.aboutOpen) return 0;
    for (int i = 0; i < 3; ++i)
        if (S.tab[i].contains(x, y)) return i + 1;
    if (role == Role::Send && S.fire.contains(x, y)) return 4;
    return 0;
}

inline FrameLayout compose(ui::Canvas& cv, const ui::UiState& st, double s, Role role,
                           const ui::Theme& t = ui::Theme{}, const CalView& cal = CalView{},
                           const DiffView& dif = DiffView{}, const MeasView& meas = MeasView{},
                           int lastMode = 0, int selMode = 0) {
    FrameLayout F = layoutFrame(cv.width(), cv.height(), s, role);
    // Return: the 02 / 03 tab picks the right column (0 or 1 = follow the last-run mode)
    if (role == Role::Return && (selMode == 2 || selMode == 3)) lastMode = selMode;
    ui::render(cv, st, s, t);
    {
        ui::Path p;
        ui::addText(p, roleTitle(role), F.title.x, F.title.y, 4.0 * s);
        cv.fill(p, t.text);
    }
    {
        ui::Path p;
        ui::addText(p, roleLine(role), F.line.x, F.line.y, 2.0 * s);
        cv.fill(p, t.link);
    }
    {
        ui::Path p;
        ui::addText(p, kCalTitle, F.calTitle.x, F.calTitle.y, 2.0 * s);
        cv.fill(p, t.text);
    }
    double ry = F.rows.y;
    if (role == Role::Send) {
        ui::Path bg;
        bg.addRect(F.calButton);
        cv.fill(bg, t.accent);
        ui::Path tx;
        ui::addText(tx, kCalButton, F.calButtonText.x, F.calButtonText.y, 2.0 * s);
        cv.fill(tx, t.ink);
        ry = F.calButton.bottom() + 20.0 * s;
    }
    for (const CalRow& row : calRows(role, cal)) {
        ui::Path lp, vp;
        ui::addText(lp, row.label, F.calTitle.x, ry, F.labelCell);
        ui::addText(vp, row.value, F.valueX, ry, F.labelCell);
        cv.fill(lp, t.link);
        cv.fill(vp, row.label == "STATE" ? t.accent : t.text);
        ry += F.rowStep;
    }
    {
        double ly = F.latency.y;
        for (const CalRow& row : latencyRows(role, cal, dif)) {
            ui::Path lp, vp;
            ui::addText(lp, row.label, F.latency.x, ly, F.labelCell);
            ui::addText(vp, row.value, F.latency.x + 96.0 * s, ly, F.labelCell);
            cv.fill(lp, t.link);
            cv.fill(vp, t.text);
            ly += F.rowStep;
        }
    }
    // Mode 03 MEASURE: the Send plays the VERIFY stimulus on click
    if (role == Role::Send) {
        ui::Path bg;
        bg.addRect(F.measButton);
        cv.fill(bg, t.accent);
        ui::Path tx;
        ui::addText(tx, kMeasButton, F.measButtonText.x, F.measButtonText.y, 2.0 * s);
        cv.fill(tx, t.ink);
    }
    // Return, Mode 03 MEASURE results: replace the DIFFERENCE column once a MEASURE run has started,
    // unless a DIFFERENCE run came after it (lastMode 2; 0 = caller does not track it)
    if (role == Role::Return && meas.state != MeasState::Idle && lastMode != 2) {
        ui::Path tp;
        ui::addText(tp, kMeasTitle, F.diffTitle.x, F.diffTitle.y, 2.0 * s);
        cv.fill(tp, t.text);
        double my = F.measRowsRect.y;
        for (const CalRow& row : measRows(role, meas)) {
            ui::Path lp, vp;
            ui::addText(lp, row.label, F.measRowsRect.x, my, F.measCell);
            ui::addText(vp, row.value, F.measRowsRect.x + F.measValueDx, my, F.measCell);
            cv.fill(lp, t.link);
            cv.fill(vp, row.label == "STATE" ? t.accent : t.text);
            my += F.measStep;
        }
    } else {
    // Mode 02 DIFFERENCE panel (right column)
    {
        ui::Path p;
        ui::addText(p, kDiffTitle, F.diffTitle.x, F.diffTitle.y, 2.0 * s);
        cv.fill(p, t.text);
    }
    double dy = F.diffRowsRect.y;
    if (role == Role::Send) {
        ui::Path bg;
        bg.addRect(F.diffButton);
        cv.fill(bg, t.accent);
        ui::Path tx;
        ui::addText(tx, kDiffButton, F.diffButtonText.x, F.diffButtonText.y, 2.0 * s);
        cv.fill(tx, t.ink);
        dy = F.diffButton.bottom() + 20.0 * s;
    }
    for (const CalRow& row : diffRows(role, dif)) {
        ui::Path lp, vp;
        ui::addText(lp, row.label, F.diffTitle.x, dy, F.labelCell);
        ui::addText(vp, row.value, F.diffTitle.x + 132.0 * s, dy, F.labelCell);
        cv.fill(lp, t.link);
        cv.fill(vp, row.label == "STATE" ? t.accent : t.text);
        dy += F.rowStep;
    }
    if (role == Role::Return) {
        // meter: drawer-coloured track with a text-coloured outline, accent fill grows with the residual
        const ui::Rect m = F.meter;
        ui::Path outline;
        outline.addRect(m);
        cv.fill(outline, t.text);
        ui::Path track;
        track.addRect(ui::Rect{m.x + s, m.y + s, m.w - 2.0 * s, m.h - 2.0 * s});
        cv.fill(track, t.bar);  // not t.drawer: the About-drawer pixel gates count that colour
        const double fill = meterFill(dif);
        if (fill > 0.0) {
            ui::Path bar;
            bar.addRect(ui::Rect{m.x + s, m.y + s, (m.w - 2.0 * s) * fill, m.h - 2.0 * s});
            cv.fill(bar, t.accent);
        }
        ui::Path lbl;
        ui::addText(lbl, "-100 DB", m.x, m.bottom() + 6.0 * s, 2.0 * s);
        ui::addText(lbl, "0 DB", m.right() - ui::textWidth("0 DB", 2.0 * s), m.bottom() + 6.0 * s, 2.0 * s);
        cv.fill(lbl, t.link);
    }
    }  // DIFFERENCE column
    if (selMode > 0 && !st.aboutOpen) drawStrip(cv, layoutStrip(cv.width(), cv.height(), s), s, role, selMode, t);
    if (st.aboutOpen && F.ui.drawer.w > 0.0 && F.ui.drawer.h > 0.0) {
        ui::Path p;
        ui::addText(p, kSiteText, F.url.x, F.url.y, 2.0 * s);
        p.addRect(ui::Rect{F.url.x, F.url.y + 7.0 * 2.0 * s + 3.0 * s, F.url.w, s});
        cv.fill(p, t.link);
    }
    return F;
}

// Click routing. Returns true when the UI state changed (repaint). Sets
// openSite when the click landed on the drawer's site link (drawer open only).
inline bool handleClick(ui::UiState& st, const FrameLayout& F, double x, double y, bool& openSite,
                        bool* calClick = nullptr, Role role = Role::Return, bool* diffClick = nullptr,
                        bool* measClick = nullptr) {
    openSite = false;
    if (calClick) *calClick = false;
    if (diffClick) *diffClick = false;
    if (measClick) *measClick = false;
    if (measClick && role == Role::Send && !st.aboutOpen && F.measButton.contains(x, y)) {
        *measClick = true;
        return false;
    }
    if (diffClick && role == Role::Send && !st.aboutOpen && F.diffButton.contains(x, y)) {
        *diffClick = true;
        return false;
    }
    if (calClick && role == Role::Send && !st.aboutOpen && F.calButton.contains(x, y)) {
        *calClick = true;
        return false;
    }
    if (st.aboutOpen && F.url.contains(x, y)) {
        openSite = true;
        return false;
    }
    return ui::onClick(st, F.ui, x, y);
}

}  // namespace frame
}  // namespace expose
