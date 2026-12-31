// MeasureMode.h -- EXPOSE v1 Mode 03 MEASURE glue (header-only C++17).
//
// Wires the slice 13 VERIFY core (Verify.h) into the Send playout and Return capture.
// Send plays one stimulus after its lead-in silence:
//
//   [CALIBRATE burst][gap fs/10][stepped 1 kHz sine, 7 levels][16.5 kHz probe][19.1 kHz probe][gap fs/10]
//
// The burst is only the alignment mark: Return finds it with the same matched filter as
// CALIBRATE, and every analysis window is placed relative to it, so chain latency and the
// host's Send/Return block order do not matter. Each analysis window is fs samples of a
// sine with a whole number of cycles, so a whole-sample offset keeps it coherent.
// Probes run at the session rate (a live session has one rate; the offline VERIFY report
// covers 44.1 and 48 kHz). Offline analysis on the worker thread: allocates.
#pragma once

#include "CalibrateMode.h"
#include "Verify.h"

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace expose {
namespace measmode {

constexpr int kSteps = 7;
constexpr int kProbes = 2;
constexpr double kProbeLevelDbfs = -1.0;
constexpr double kNoSignalDbfs = -120.0;  // whole-capture RMS below this = NO SIGNAL

struct Stimulus {
    int fs = 48000;
    std::vector<double> x;  // the whole stimulus, starting with the burst
    std::size_t burstLen = 0;
    double levels[kSteps] = {};
    std::pair<std::size_t, std::size_t> thdWin[kSteps];    // [start, stop) relative to x[0]
    std::pair<std::size_t, std::size_t> probeWin[kProbes];  // [start, stop) relative to x[0]
};

inline Stimulus makeStimulus(double sampleRate) {
    Stimulus s;
    s.fs = static_cast<int>(std::lround(sampleRate));
    s.x = calibrate::makeBurst(sampleRate);
    s.burstLen = s.x.size();
    const std::size_t gap = static_cast<std::size_t>(s.fs / 10);
    s.x.resize(s.x.size() + gap, 0.0);

    const std::vector<double> levels(std::begin(verify::kDefaultStepLevelsDbfs), std::end(verify::kDefaultStepLevelsDbfs));
    const verify::SteppedSine st = verify::steppedSine(s.fs, verify::kThdFreqHz, levels);
    std::size_t base = s.x.size();
    for (int j = 0; j < kSteps; ++j) {
        s.levels[j] = levels[static_cast<std::size_t>(j)];
        s.thdWin[j] = {base + st.windows[static_cast<std::size_t>(j)].first, base + st.windows[static_cast<std::size_t>(j)].second};
    }
    s.x.insert(s.x.end(), st.x.begin(), st.x.end());

    const std::size_t pad = static_cast<std::size_t>(s.fs / 10);
    for (int p = 0; p < kProbes; ++p) {
        const std::vector<double> t = verify::probeTone(s.fs, verify::kProbeFreqsHz[p], kProbeLevelDbfs);
        base = s.x.size();
        s.probeWin[p] = {base + pad, base + pad + static_cast<std::size_t>(s.fs)};
        s.x.insert(s.x.end(), t.begin(), t.end());
    }
    s.x.resize(s.x.size() + gap, 0.0);
    return s;
}

// Samples Return records after the trigger: lead-in, the stimulus, plus the CALIBRATE chain headroom.
inline std::size_t captureLength(const Stimulus& s, int leadIn) {
    return calmode::captureLength(static_cast<double>(s.fs), leadIn) - s.burstLen + s.x.size();
}

struct Result {
    bool detected = false;   // burst found and every window inside the capture
    bool noSignal = false;
    double correlation = 0.0;
    double lagSamples = 0.0;  // burst position in the capture
    double thdDb[kSteps] = {}, thdPct[kSteps] = {}, fundamentalDbfs[kSteps] = {};
    double floorTotalDbfs[kProbes] = {}, floorPeakDbfs[kProbes] = {}, floorPeakHz[kProbes] = {};
};

inline Result analyse(const float* cap, std::size_t n, const Stimulus& s, double sentDb, int leadIn) {
    Result r;
    double ms = 0.0;
    for (std::size_t i = 0; i < n; ++i) ms += static_cast<double>(cap[i]) * cap[i];
    if (n == 0 || 10.0 * std::log10(ms / static_cast<double>(n) + 1e-300) < kNoSignalDbfs) {
        r.noSignal = true;
        return r;
    }
    const std::vector<double> burst(s.x.begin(), s.x.begin() + static_cast<std::ptrdiff_t>(s.burstLen));
    const std::size_t head = std::min(n, calmode::captureLength(static_cast<double>(s.fs), leadIn));
    const calmode::ModeResult m = calmode::analyse(cap, head, burst, sentDb);
    r.correlation = m.correlation;
    r.lagSamples = m.lagSamples;
    if (!m.detected) return r;
    const long long off = std::llround(m.lagSamples);
    if (off < 0 || static_cast<std::size_t>(off) + s.x.size() > n) return r;

    std::vector<double> w(static_cast<std::size_t>(s.fs));
    auto take = [&](std::pair<std::size_t, std::size_t> win) {
        const float* p = cap + off + static_cast<long long>(win.first);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = p[i];
    };
    for (int j = 0; j < kSteps; ++j) {
        take(s.thdWin[j]);
        const verify::ThdResult t = verify::measureThd(w.data(), w.size(), s.fs, verify::kThdFreqHz);
        r.thdDb[j] = t.db;
        r.thdPct[j] = t.pct;
        r.fundamentalDbfs[j] = t.fundamentalDbfs;
    }
    for (int p = 0; p < kProbes; ++p) {
        take(s.probeWin[p]);
        const verify::FoldbackResult f = verify::measureFoldback(w.data(), w.size(), s.fs, verify::kProbeFreqsHz[p]);
        r.floorTotalDbfs[p] = f.floorTotalDbfs;
        r.floorPeakDbfs[p] = f.floorPeakDbfs;
        r.floorPeakHz[p] = f.floorPeakHz;
    }
    r.detected = true;
    return r;
}

}  // namespace measmode
}  // namespace expose
