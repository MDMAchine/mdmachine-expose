// EXPOSE Mode 03 MEASURE live test: drives the real EXPOSE Send and EXPOSE Return processors
// block by block through software chains and prints one machine line per result, which
// tests/test_measure_mode_live.py re-checks against values it computes independently.
//   MEAS fs=<hz> chain=<name> state=<n> lat=<samples> corr=<c>
//   STEP fs=<hz> chain=<name> level=<dBFS> thd_db=<dB> fund_dbfs=<dBFS>
//   PROBE fs=<hz> chain=<name> f0=<hz> total_dbfs=<dBFS> peak_dbfs=<dBFS>
// Chains: unity (delay 37), cubic y = x + 0.1 x^3 (delay 37, Return processed first), mute.
#include <juce_audio_processors/juce_audio_processors.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

#include "../src/ExposeProcessor.h"

using expose::frame::MeasState;
using expose::frame::Role;

namespace {

struct Chain { const char* name; int kind; int delay; };  // kind 0 unity, 1 cubic, 2 mute

bool terminal(MeasState s) {
    return s == MeasState::Done || s == MeasState::NoSignal || s == MeasState::NotFound || s == MeasState::RateMismatch;
}

void run(double fs, const Chain& ch, bool returnFirst, int block) {
    ExposeProcessor snd(Role::Send), ret(Role::Return);
    for (ExposeProcessor* p : {&snd, &ret}) {
        p->setPlayConfigDetails(2, 2, fs, block);
        p->prepareToPlay(fs, block);
    }
    std::vector<float> dl(static_cast<size_t>(ch.delay) + 1, 0.0f), prev(static_cast<size_t>(block), 0.0f);
    size_t dpos = 0;
    juce::AudioBuffer<float> sb(2, block), rb(2, block);
    juce::MidiBuffer midi;
    auto chain = [&](float x) {
        dl[dpos] = x;
        const float d = dl[(dpos + 1) % dl.size()];  // ch.delay samples old
        dpos = (dpos + 1) % dl.size();
        if (ch.kind == 2) return 0.0f;
        if (ch.kind == 1) return static_cast<float>(d + 0.1 * static_cast<double>(d) * d * d);
        return d;
    };
    snd.requestMeasure();
    const int maxBlocks = static_cast<int>(16.0 * fs / block);
    for (int b = 0; b < maxBlocks && !terminal(ret.measView().state); ++b) {
        sb.clear();
        if (returnFirst) {
            for (int i = 0; i < block; ++i) rb.setSample(0, i, prev[static_cast<size_t>(i)]), rb.setSample(1, i, prev[static_cast<size_t>(i)]);
            ret.processBlock(rb, midi);
            snd.processBlock(sb, midi);
            for (int i = 0; i < block; ++i) prev[static_cast<size_t>(i)] = chain(sb.getSample(0, i));
        } else {
            snd.processBlock(sb, midi);
            for (int i = 0; i < block; ++i) { const float y = chain(sb.getSample(0, i)); rb.setSample(0, i, y); rb.setSample(1, i, y); }
            ret.processBlock(rb, midi);
        }
    }
    for (int w = 0; w < 5000 && !terminal(ret.measView().state); ++w) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const expose::frame::MeasView v = ret.measView();
    std::printf("MEAS fs=%.0f chain=%s state=%d send_state=%d lat=%.3f corr=%.4f\n", fs, ch.name, static_cast<int>(v.state),
                static_cast<int>(snd.measView().state), v.latencySamples, v.correlation);
    if (v.state != MeasState::Done) return;
    for (int j = 0; j < expose::frame::kMeasSteps; ++j)
        std::printf("STEP fs=%.0f chain=%s level=%.1f thd_db=%.4f fund_dbfs=%.4f\n", fs, ch.name, v.levels[j], v.thdDb[j], v.fundamentalDbfs[j]);
    for (int p = 0; p < expose::frame::kMeasProbes; ++p)
        std::printf("PROBE fs=%.0f chain=%s f0=%.0f total_dbfs=%.4f peak_dbfs=%.4f\n", fs, ch.name, v.probeHz[p], v.floorTotalDbfs[p], v.floorPeakDbfs[p]);
}

}  // namespace

int main() {
    juce::ScopedJuceInitialiser_GUI juceInit;
    run(48000.0, {"unity", 0, 37}, false, 512);
    run(48000.0, {"cubic", 1, 37}, true, 480);
    run(44100.0, {"cubic", 1, 37}, false, 256);
    run(48000.0, {"mute", 2, 0}, false, 512);
    std::printf("DONE\n");
    return 0;
}
