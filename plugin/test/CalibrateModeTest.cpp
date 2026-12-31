// EXPOSE slice 5 live test: Mode 01 CALIBRATE through the real processors.
//
// Console exe that builds an EXPOSE Send and an EXPOSE Return processor (the same classes
// the plugins use), pushes audio blocks Send -> test chain -> Return the way a host does,
// and checks what Return reports. Also snapshots the real editors to PNG.
//
//   ExposeCalibrateTest OUT_DIR
//
// Prints one line per check ("PASS|FAIL name | numbers") and exits non-zero on any FAIL.
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_basics/juce_gui_basics.h>

#include <chrono>
#include <cstdarg>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "../../cpp/expose/CalibrateMode.h"
#include "../src/ExposeProcessor.h"

using expose::frame::CalState;
using expose::frame::CalView;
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

// What the Return reported plus what the chain looked like.
struct Run {
    CalView view;
    int blocks = 0;
};

bool terminal(CalState s) {
    return s == CalState::Done || s == CalState::NotFound || s == CalState::RateMismatch;
}

// Pushes blocks until Return reaches a result (or gives up). Optionally processes Return
// before Send inside each block cycle (host order is not fixed).
Run runPair(ExposeProcessor& snd, ExposeProcessor& ret, const Chain& ch, int block, bool returnFirst,
            std::vector<float>* sendOut = nullptr) {
    Run r;
    const double g = std::pow(10.0, ch.gainDb / 20.0) * (ch.invert ? -1.0 : 1.0);
    std::vector<float> delayLine(static_cast<size_t>(std::max(1, ch.delay)) + 1, 0.0f);
    size_t dpos = 0;
    juce::Random rng(1234);
    juce::AudioBuffer<float> sb(2, block), rb(2, block);
    juce::MidiBuffer midi;
    snd.requestCalibrate();
    const int maxBlocks = static_cast<int>(6.0 * 96000.0 / block) + 8;
    std::vector<float> prevChainOut(static_cast<size_t>(block), 0.0f);
    for (int b = 0; b < maxBlocks; ++b, ++r.blocks) {
        sb.clear();
        // Return's input this cycle: the chain output of the Send block of THIS cycle when
        // Send runs first, or of the previous cycle when Return runs first.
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
            if (sendOut) for (int i = 0; i < block; ++i) sendOut->push_back(sb.getSample(0, i));
            juce::AudioBuffer<float> tmp(2, block);
            produce(tmp);
            for (int i = 0; i < block; ++i) prevChainOut[static_cast<size_t>(i)] = tmp.getSample(0, i);
        } else {
            snd.processBlock(sb, midi);
            if (sendOut) for (int i = 0; i < block; ++i) sendOut->push_back(sb.getSample(0, i));
            produce(rb);
            ret.processBlock(rb, midi);
        }
        if (terminal(ret.calView().state)) break;
        if (b > 0 && b % 16 == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // the analysis runs on a worker thread; give it time (keep feeding silence)
    for (int w = 0; w < 4000 && !terminal(ret.calView().state); ++w) {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        rb.clear();
        ret.processBlock(rb, midi);
    }
    r.view = ret.calView();
    return r;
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

}  // namespace

int main(int argc, char** argv) {
    juce::ScopedJuceInitialiser_GUI gui;
    const juce::File out = argc > 1 ? juce::File(juce::String(argv[1])) : juce::File::getCurrentWorkingDirectory();
    out.createDirectory();

    // ---- pass-through: neither plugin touches audio outside a calibration ---------------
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

    // ---- unity chain at several rates and block sizes, both host orders -----------------
    struct Cfg { double fs; int block; bool retFirst; };
    const Cfg cfgs[] = {{48000, 512, false}, {48000, 512, true}, {44100, 64, false},
                        {96000, 2048, false}, {48000, 2048, true}, {44100, 256, true}};
    for (const Cfg& c : cfgs) {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, c.fs, c.block);
        prepare(r, c.fs, c.block);
        const Run run = runPair(s, r, Chain{}, c.block, c.retFirst);
        const double sentExpect = expose::calmode::burstRmsDb(c.fs);
        char nm[96];
        std::snprintf(nm, sizeof nm, "unity chain %.0f Hz block %d %s: burst detected", c.fs, c.block,
                      c.retFirst ? "Return first" : "Send first");
        check(run.view.state == CalState::Done, nm, "state=%d (4 = detected) corr=%.4f", static_cast<int>(run.view.state), run.view.correlation);
        std::snprintf(nm, sizeof nm, "unity chain %.0f Hz block %d %s: received level within 0.1 dB of sent", c.fs, c.block,
                      c.retFirst ? "Return first" : "Send first");
        check(run.view.state == CalState::Done && std::fabs(run.view.receivedDb - run.view.sentDb) <= 0.1 &&
                  std::fabs(run.view.sentDb - sentExpect) <= 1e-9,
              nm, "sent %.4f dBFS received %.4f dBFS delta %+.4f dB (expected sent %.4f)", run.view.sentDb,
              run.view.receivedDb, run.view.deltaDb, sentExpect);
    }

    // ---- a chain that attenuates 6.02 dB, delays 37 samples and flips polarity -------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.gainDb = -6.0206;
        ch.delay = 37;
        ch.invert = true;
        const Run run = runPair(s, r, ch, 512, false);
        check(run.view.state == CalState::Done && std::fabs(run.view.deltaDb - (-6.0206)) <= 0.1, "-6.02 dB chain: delta within 0.1 dB of the chain gain",
              "state=%d delta %+.4f dB sent %.4f received %.4f", static_cast<int>(run.view.state), run.view.deltaDb, run.view.sentDb, run.view.receivedDb);
        check(run.view.state == CalState::Done && run.view.polarity == -1, "inverting chain reports inverted polarity", "polarity=%d corr=%.4f", run.view.polarity, run.view.correlation);
        juce::AudioProcessorEditor* ed = r.createEditor();
        check(writePng(*ed, out.getChildFile("ret_done_m6.png")), "snapshot Return editor after the -6 dB run", "ret_done_m6.png");
        delete ed;
    }

    // ---- no burst: a muted chain and a noise-only chain report NO BURST FOUND -------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.mode = 1;
        const Run run = runPair(s, r, ch, 512, false);
        check(run.view.state == CalState::NotFound, "muted chain: NO BURST FOUND", "state=%d corr=%.4f", static_cast<int>(run.view.state), run.view.correlation);
        juce::AudioProcessorEditor* ed = r.createEditor();
        check(writePng(*ed, out.getChildFile("ret_notfound.png")), "snapshot Return editor after a muted chain", "ret_notfound.png");
        delete ed;
    }
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        Chain ch;
        ch.mode = 2;
        ch.gainDb = -12.0;
        const Run run = runPair(s, r, ch, 512, false);
        check(run.view.state == CalState::NotFound, "noise-only chain: NO BURST FOUND", "state=%d corr=%.4f", static_cast<int>(run.view.state), run.view.correlation);
    }

    // ---- a Return at another sample rate than the Send refuses the burst -------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 44100.0, 512);
        const Run run = runPair(s, r, Chain{}, 512, false);
        check(run.view.state == CalState::RateMismatch, "48 kHz Send into 44.1 kHz Return: RATE MISMATCH", "state=%d", static_cast<int>(run.view.state));
    }

    // ---- editors: idle Return, ready Send, sent Send, detected Return ----------------------
    {
        ExposeProcessor s(Role::Send), r(Role::Return);
        prepare(s, 48000.0, 512);
        prepare(r, 48000.0, 512);
        {
            juce::AudioProcessorEditor* e = r.createEditor();
            check(writePng(*e, out.getChildFile("ret_idle.png")), "snapshot idle Return editor", "ret_idle.png");
            delete e;
            e = s.createEditor();
            check(writePng(*e, out.getChildFile("send_ready.png")), "snapshot ready Send editor", "send_ready.png");
            delete e;
        }
        const Run run = runPair(s, r, Chain{}, 512, false);
        juce::AudioProcessorEditor* e = r.createEditor();
        check(writePng(*e, out.getChildFile("ret_done_unity.png")), "snapshot Return editor after the unity run", "ret_done_unity.png");
        delete e;
        e = s.createEditor();
        check(writePng(*e, out.getChildFile("send_sent.png")), "snapshot Send editor after the burst", "send_sent.png");
        delete e;
        check(run.view.state == CalState::Done, "editor run reached a detection", "state=%d", static_cast<int>(run.view.state));
    }

    std::printf("%d/%d checks\n", g_total - g_fail, g_total);
    return g_fail == 0 ? 0 : 1;
}
