// EXPOSE slice 6 live test: Mode 02 DIFFERENCE through the real processors.
//
// Console exe that builds an EXPOSE Send and an EXPOSE Return processor (the same classes
// the plugins use), pushes audio blocks Send -> test chain -> Return the way a host does,
// and checks the residual Return reports after nulling the chain output against the Send
// reference (delay + polarity from the matched filter, gain from the CALIBRATE match).
// Also snapshots the real editors to PNG.
//
//   ExposeDifferenceTest OUT_DIR
//
// Prints one line per check ("PASS|FAIL name | numbers") and exits non-zero on any FAIL.
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>

#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "../../cpp/expose/CalibrateMode.h"
#include "../src/ExposeProcessor.h"

using expose::frame::CalState;
using expose::frame::DiffState;
using expose::frame::DiffView;
using expose::frame::Role;

namespace {

int g_fail = 0, g_total = 0;

void check(bool ok, const char* name, const char* fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    ++g_total;
    if (!ok) ++g_fail;
    std::printf("%s %s | %s\n", ok ? "PASS" : "FAIL", name, buf);
}

struct Chain {
    double gainDb = 0.0;
    int delay = 0;
    bool invert = false;
    int mode = 0;  // 0 apply gain/delay/invert, 1 mute, 2 white noise at gainDb
};

bool diffTerminal(DiffState s) {
    return s == DiffState::Done || s == DiffState::NoSignal || s == DiffState::NotFound || s == DiffState::RateMismatch;
}
bool calTerminal(CalState s) { return s == CalState::Done || s == CalState::NotFound || s == CalState::RateMismatch; }

// Pushes blocks until Return reaches a result for the requested mode (1 CALIBRATE, 2 DIFFERENCE).
// `reused` = the pair already ran a capture: a terminal state only counts once Return changed state since this call began.
void runPair(ExposeProcessor& snd, ExposeProcessor& ret, const Chain& ch, int block, bool returnFirst, int mode, bool reused = false) {
    const std::uint32_t v0 = ret.calVersion();
    const double g = std::pow(10.0, ch.gainDb / 20.0) * (ch.invert ? -1.0 : 1.0);
    std::vector<float> delayLine(static_cast<size_t>(std::max(1, ch.delay)) + 1, 0.0f);
    size_t dpos = 0;
    juce::Random rng(1234);
    juce::AudioBuffer<float> sb(2, block), rb(2, block);
    juce::MidiBuffer midi;
    if (mode == 2) snd.requestDifference();
    else snd.requestCalibrate();
    auto done = [&] {
        if (reused && ret.calVersion() == v0) return false;
        return mode == 2 ? diffTerminal(ret.diffView().state) : calTerminal(ret.calView().state);
    };
    const int maxBlocks = static_cast<int>(6.0 * 96000.0 / block) + 8;
    std::vector<float> prevChainOut(static_cast<size_t>(block), 0.0f);
    for (int b = 0; b < maxBlocks; ++b) {
        sb.clear();
        auto produce = [&](juce::AudioBuffer<float>& dst) {
            for (int i = 0; i < block; ++i) {
                float x = sb.getSample(0, i);
                float y;
                if (ch.mode == 1) y = 0.0f;
                else if (ch.mode == 2) y = static_cast<float>((rng.nextFloat() * 2.0f - 1.0f) * g);
                else {
                    delayLine[dpos] = x;
                    const size_t rp = (dpos + delayLine.size() - static_cast<size_t>(ch.delay)) % delayLine.size();
                    y = static_cast<float>(delayLine[rp] * g);
                    dpos = (dpos + 1) % delayLine.size();
                }
                dst.setSample(0, i, y);
                dst.setSample(1, i, y);
            }
        };
        if (returnFirst) {
            for (int i = 0; i < block; ++i) {
                rb.setSample(0, i, prevChainOut[static_cast<size_t>(i)]);
                rb.setSample(1, i, prevChainOut[static_cast<size_t>(i)]);
            }
            ret.processBlock(rb, midi);
            snd.processBlock(sb, midi);
            juce::AudioBuffer<float> tmp(2, block);
            produce(tmp);
            for (int i = 0; i < block; ++i) prevChainOut[static_cast<size_t>(i)] = tmp.getSample(0, i);
        } else {
            snd.processBlock(sb, midi);
            produce(rb);
            ret.processBlock(rb, midi);
        }
        if (done()) break;
        if (b > 0 && b % 16 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // the analysis runs on a worker thread; give it time (keep feeding silence)
    for (int w = 0; w < 4000 && !done(); ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        rb.clear();
        ret.processBlock(rb, midi);
    }
}

void prepare(ExposeProcessor& p, double fs, int block) {
    p.setPlayConfigDetails(2, 2, fs, block);
    p.prepareToPlay(fs, block);
}

bool writePng(juce::Component& c, const juce::File& f) {
    juce::Image img = c.createComponentSnapshot(c.getLocalBounds(), true, 1.0f);
    f.deleteFile();
    juce::FileOutputStream os(f);
    if (!os.openedOk()) return false;
    juce::PNGImageFormat png;
    return png.writeImageToStream(img, os);
}

// What a +x dB flat gain leaves after a null: |10^(x/20) - 1| relative to the reference.
double expectedResidualDb(double gainDb) { return 20.0 * std::log10(std::fabs(std::pow(10.0, gainDb / 20.0) - 1.0)); }

void snap(juce::AudioProcessor& p, const juce::File& out, const char* file, const char* label) {
    juce::AudioProcessorEditor* e = p.createEditor();
    check(writePng(*e, out.getChildFile(file)), label, "%s", file);
    delete e;
}

}  // namespace

int main(int argc, char** argv) {
    juce::ScopedJuceInitialiser_GUI gui;
    const juce::File out = argc > 1 ? juce::File(juce::String(argv[1])) : juce::File::getCurrentWorkingDirectory();
    out.createDirectory();

    // ---- idle pass-through is untouched --------------------------------------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        juce::Random rng(7);
        juce::AudioBuffer<float> a(2, 512), b(2, 512);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < 512; ++i) {
                const float v = rng.nextFloat() * 2.0f - 1.0f;
                a.setSample(ch, i, v);
                b.setSample(ch, i, v);
            }
        juce::MidiBuffer m;
        s.processBlock(a, m);
        r.processBlock(b, m);
        int diffS = 0, diffR = 0;
        juce::Random rng2(7);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < 512; ++i) {
                const float v = rng2.nextFloat() * 2.0f - 1.0f;
                diffS += a.getSample(ch, i) != v;
                diffR += b.getSample(ch, i) != v;
            }
        check(diffS == 0 && diffR == 0, "idle Send and Return pass audio bit for bit", "differing samples send=%d return=%d", diffS, diffR);
    }

    // ---- unity chain: residual under -90 dB at several rates, blocks, host orders ---------
    struct Cfg { double fs; int block; bool retFirst; };
    const Cfg cfgs[] = {{48000, 512, false}, {48000, 512, true}, {44100, 64, false},
                        {96000, 2048, false}, {48000, 2048, true}, {44100, 256, true}};
    for (const Cfg& c : cfgs) {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, c.fs, c.block);
        prepare(r, c.fs, c.block);
        runPair(s, r, Chain{}, c.block, c.retFirst, 2);
        const DiffView v = r.diffView();
        char nm[128];
        std::snprintf(nm, sizeof nm, "unity chain %.0f Hz block %d %s: residual under -90 dB", c.fs, c.block,
                      c.retFirst ? "Return first" : "Send first");
        check(v.state == DiffState::Done && v.residualDb < -90.0, nm, "state=%d residual %+.4f dB (limit -90) level %+.4f dBFS",
              static_cast<int>(v.state), v.residualDb, v.levelDbfs);
    }

    // ---- delayed and inverted chain at unity gain: alignment finds delay and polarity -----
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.delay = 37;
        ch.invert = true;
        runPair(s, r, ch, 512, false, 2);
        const DiffView v = r.diffView();
        check(v.state == DiffState::Done && v.residualDb < -90.0, "37 sample delay + inverted chain: residual under -90 dB",
              "state=%d residual %+.4f dB corr %.4f", static_cast<int>(v.state), v.residualDb, v.correlation);
    }

    // ---- known gain change: +1 dB after a CALIBRATE on the clean chain -------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        runPair(s, r, Chain{}, 512, false, 1);  // CALIBRATE on the clean chain
        const CalState calState = r.calView().state;
        Chain ch;
        ch.gainDb = 1.0;
        runPair(s, r, ch, 512, false, 2);
        const DiffView v = r.diffView();
        const double want = expectedResidualDb(1.0);
        check(calState == CalState::Done && v.state == DiffState::Done && std::fabs(v.residualDb - want) <= 0.05 && v.usedCal,
              "+1 dB chain after a clean CALIBRATE: residual equals its predicted value",
              "expected %+.4f dB got %+.4f dB (tol 0.05) cal gain %+.4f dB used=%d", want, v.residualDb, v.calGainDb, v.usedCal ? 1 : 0);
        snap(r, out, "ret_diff_p1db.png", "snapshot Return editor after the +1 dB run");
        snap(s, out, "send_diff_sent.png", "snapshot Send editor after the DIFFERENCE burst");
        check(s.diffView().state == DiffState::Done && s.calView().state == CalState::Done, "Send reports BURST SENT for both modes",
              "diff state=%d cal state=%d", static_cast<int>(s.diffView().state), static_cast<int>(s.calView().state));
    }

    // ---- known gain change with no CALIBRATE: gain stays in the residual ------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.gainDb = 1.0;
        runPair(s, r, ch, 512, false, 2);
        const DiffView v = r.diffView();
        const double want = expectedResidualDb(1.0);
        check(v.state == DiffState::Done && std::fabs(v.residualDb - want) <= 0.05 && !v.usedCal,
              "+1 dB chain, no CALIBRATE (unity gain alignment): residual equals its predicted value",
              "expected %+.4f dB got %+.4f dB (tol 0.05) used=%d", want, v.residualDb, v.usedCal ? 1 : 0);
        Chain ch2;
        ch2.gainDb = -6.0206;
        ExposeProcessor s2(Role::Send), r2(Role::Return);
        prepare(s2, 48000.0, 512);
        prepare(r2, 48000.0, 512);
        runPair(s2, r2, ch2, 512, false, 2);
        const DiffView v2 = r2.diffView();
        const double want2 = expectedResidualDb(-6.0206);
        check(v2.state == DiffState::Done && std::fabs(v2.residualDb - want2) <= 0.05,
              "-6.02 dB chain, no CALIBRATE: residual equals its predicted value",
              "expected %+.4f dB got %+.4f dB (tol 0.05)", want2, v2.residualDb);
    }

    // ---- gain alignment comes from the CALIBRATE match: a -6.02 dB chain calibrated first nulls ----
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.gainDb = -6.0206;
        ch.delay = 37;
        runPair(s, r, ch, 512, false, 1);
        runPair(s, r, ch, 512, false, 2);
        const DiffView v = r.diffView();
        check(v.state == DiffState::Done && v.usedCal && v.residualDb < -90.0 && std::fabs(v.calGainDb - (-6.0206)) <= 0.01,
              "-6.02 dB chain calibrated first: gain alignment from CALIBRATE nulls it under -90 dB",
              "residual %+.4f dB (limit -90) cal gain %+.4f dB (expected -6.0206)", v.residualDb, v.calGainDb);
    }

    // ---- no signal / no burst / rate mismatch ---------------------------------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.mode = 1;
        runPair(s, r, ch, 512, false, 2);
        check(r.diffView().state == DiffState::NoSignal, "muted chain: NO SIGNAL", "state=%d (5 = no signal)", static_cast<int>(r.diffView().state));
        snap(r, out, "ret_diff_nosignal.png", "snapshot Return editor after a muted chain");
    }
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.mode = 2;
        ch.gainDb = -12.0;
        runPair(s, r, ch, 512, false, 2);
        check(r.diffView().state == DiffState::NotFound, "noise-only chain: NO BURST FOUND", "state=%d (6 = not found) corr %.4f",
              static_cast<int>(r.diffView().state), r.diffView().correlation);
    }
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 44100.0, 512);
        runPair(s, r, Chain{}, 512, false, 2);
        check(r.diffView().state == DiffState::RateMismatch, "48 kHz Send into 44.1 kHz Return: RATE MISMATCH", "state=%d", static_cast<int>(r.diffView().state));
    }

    // ---- LATENCY readout: matched-filter delay in samples and ms, both modes ---------------
    {
        struct L { double fs; int block; bool retFirst; int delay; int mode; };
        const L ls[] = {{44100, 512, false, 37, 1},  {44100, 512, false, 480, 1}, {48000, 512, false, 37, 1},
                        {48000, 512, false, 480, 1}, {96000, 512, false, 37, 1},  {96000, 512, false, 480, 1},
                        {44100, 512, false, 37, 2},  {44100, 512, false, 480, 2}, {48000, 512, false, 37, 2},
                        {48000, 512, false, 480, 2}, {96000, 512, false, 37, 2},  {96000, 512, false, 480, 2},
                        {48000, 256, true, 37, 1},   {48000, 256, true, 480, 2},  {44100, 64, false, 480, 1},
                        {96000, 2048, true, 37, 2}};
        for (const L& c : ls) {
            ExposeProcessor s(Role::Send), r(Role::Return);
            prepare(s, c.fs, c.block);
            prepare(r, c.fs, c.block);
            Chain ch;
            ch.delay = c.delay;
            runPair(s, r, ch, c.block, c.retFirst, c.mode);
            const bool done = c.mode == 2 ? r.diffView().state == DiffState::Done : r.calView().state == CalState::Done;
            const bool have = c.mode == 2 ? r.diffView().haveLatency : r.calView().haveLatency;
            const double smp = c.mode == 2 ? r.diffView().latencySamples : r.calView().latencySamples;
            const double ms = c.mode == 2 ? r.diffView().latencyMs : r.calView().latencyMs;
            const double wantMs = 1000.0 * c.delay / c.fs;
            const bool otherClear = c.mode == 2 ? !r.calView().haveLatency : !r.diffView().haveLatency;
            const auto rows = expose::frame::latencyRows(Role::Return, r.calView(), r.diffView());
            const std::string text = expose::frame::fmtLatSamples(smp) + " | " + expose::frame::fmtLatMs(ms);
            std::string rowText = "(no LATENCY rows)";
            if (rows.size() == 2 && rows[0].label == "LATENCY") rowText = rows[0].value + " | " + rows[1].value;
            char nm[160];
            std::snprintf(nm, sizeof nm, "latency %s %.0f Hz block %d %s delay %d: exact to the sample",
                          c.mode == 2 ? "DIFFERENCE" : "CALIBRATE", c.fs, c.block, c.retFirst ? "Return first" : "Send first", c.delay);
            check(done && have && std::fabs(smp - c.delay) < 0.05 && std::fabs(ms - wantMs) < 0.001 && rowText == text && otherClear, nm,
                  "done=%d have=%d got %.4f samples (want %d) %.4f ms (want %.4f) row '%s'", done ? 1 : 0, have ? 1 : 0, smp,
                  c.delay, ms, wantMs, rowText.c_str());
        }
        // a muted chain reports no latency
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain mute;
        mute.mode = 1;
        runPair(s, r, mute, 512, false, 2);
        const auto mr = expose::frame::latencyRows(Role::Return, r.calView(), r.diffView());
        check(!r.diffView().haveLatency && mr.size() == 1 && mr[0].value == "N-A", "muted chain: LATENCY reads N-A",
              "have=%d rows=%d", r.diffView().haveLatency ? 1 : 0, static_cast<int>(mr.size()));
        check(expose::frame::latencyRows(Role::Send, expose::frame::CalView{}, expose::frame::DiffView{}).empty(),
              "Send has no LATENCY readout", "rows=0");
    }

    // ---- repeated job handoff on one pair: 24 back-to-back captures, alternating modes ---------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 64);
        prepare(r, 48000.0, 64);
        const int n = 24;
        int good = 0;
        double worst = 0.0;
        for (int i = 0; i < n; ++i) {
            const int mode = 1 + (i & 1);
            Chain ch;
            ch.delay = 37 + 11 * (i % 5);
            runPair(s, r, ch, 64, (i % 3) == 0, mode, i > 0);
            const bool done = mode == 2 ? r.diffView().state == DiffState::Done : r.calView().state == CalState::Done;
            const double lat = mode == 2 ? r.diffView().latencySamples : r.calView().latencySamples;
            const double err = std::fabs(lat - ch.delay);
            worst = std::max(worst, err);
            good += (done && err < 0.05) ? 1 : 0;
        }
        check(good == n, "24 back-to-back captures on one pair all complete with the exact latency",
              "good %d/%d worst latency error %.4f samples", good, n, worst);
    }

    // ---- editors ------------------------------------------------------------------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        snap(r, out, "ret_diff_idle.png", "snapshot idle Return editor");
        snap(s, out, "send_diff_ready.png", "snapshot ready Send editor");
        runPair(s, r, Chain{}, 512, false, 2);
        snap(r, out, "ret_diff_unity.png", "snapshot Return editor after the unity run");
        {
            ExposeProcessor s2(Role::Send), r2(Role::Return);
            prepare(s2, 48000.0, 512);
            prepare(r2, 48000.0, 512);
            Chain d;
            d.delay = 480;
            runPair(s2, r2, d, 512, false, 2);
            snap(r2, out, "ret_diff_latency480.png", "snapshot Return editor after a 480 sample chain");
        }
    }

    std::printf("%d/%d checks\n", g_total - g_fail, g_total);
    return g_fail == 0 ? 0 : 1;
}
