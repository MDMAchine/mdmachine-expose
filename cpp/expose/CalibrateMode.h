// EXPOSE slice 5 (Mode 01 CALIBRATE): the link between EXPOSE Send and EXPOSE Return and the
// Return-side burst analysis.
//
// Header-only C++17. Standard library plus Calibrate.h (slice 7) and, on Windows,
// SharedMemWin.h (slice 5 mapping wrapper). No JUCE, no allocation in the link.
//
// Flow: Send publishes one record in a named shared-memory block (sample rate, burst
// length, lead-in silence, the sent RMS level in dBFS) and bumps a serial number, then
// plays `leadIn` samples of silence followed by the slice 7 burst. Return sees the new
// serial in any order Send and Return are processed in (the lead-in covers a few blocks
// of host ordering), records its input, then calls analyse(): the matched filter of
// slice 7 (solveLatency) decides whether the burst is there, and the received level is
// the burst's RMS measured over the matched window, to be compared with the sent level.
#pragma once

#include "Calibrate.h"
#include "Difference.h"

#ifdef _WIN32
#include "SharedMemWin.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace expose {
namespace calmode {

constexpr double kMinCorrelation = 0.3;   // |normalised correlation| below this: no burst found
constexpr double kMaxChainSeconds = 0.25;  // longest chain latency the capture window allows
constexpr int kMinLeadIn = 8192;           // Send silence before the burst, samples

inline int leadInFor(int blockSize) { return std::max(kMinLeadIn, 3 * std::max(1, blockSize)); }

inline std::size_t captureLength(double fs, int leadIn) {
    return static_cast<std::size_t>(leadIn) + calibrate::burstLength(fs) +
           static_cast<std::size_t>(std::ceil(kMaxChainSeconds * fs)) + 2048u;
}

inline double rmsDb(const double* x, std::size_t n, std::size_t denom) {
    double e = 0.0;
    for (std::size_t i = 0; i < n; ++i) e += x[i] * x[i];
    const double r = std::sqrt(e / static_cast<double>(std::max<std::size_t>(1, denom)));
    return r > 1e-12 ? 20.0 * std::log10(r) : -240.0;
}

// RMS of the sent burst over its own length, dBFS.
inline double burstRmsDb(double fs) {
    const std::vector<double> b = calibrate::makeBurst(fs);
    return rmsDb(b.data(), b.size(), b.size());
}

struct ModeResult {
    bool detected = false;
    double sentDb = 0.0;      // dBFS RMS of the burst as sent
    double receivedDb = 0.0;  // dBFS RMS of the burst as received
    double deltaDb = 0.0;     // received minus sent
    double correlation = 0.0;
    int polarity = 1;
    double lagSamples = 0.0;  // burst position in the capture (capture start is not Send's start)
};

// `cap` is Return's recorded input from the first block after the trigger. `burst` is
// the reference for the received sample rate (makeBurst(fs)); sentDb is what Send published.
inline ModeResult analyse(const float* cap, std::size_t n, const std::vector<double>& burst, double sentDb) {
    ModeResult r;
    r.sentDb = sentDb;
    if (cap == nullptr || n < burst.size() + 64) return r;
    const int maxLag = static_cast<int>(n - burst.size());
    std::vector<double> capd(cap, cap + n);  // solveLatency takes one sample type for both sides
    const calibrate::CalibrateResult c = calibrate::solveLatency(burst.data(), burst.size(), capd.data(), n, maxLag);
    if (!c.valid) return r;
    r.correlation = c.correlation;
    r.polarity = c.polarity;
    r.lagSamples = c.latencySamples;
    if (c.correlation < kMinCorrelation) return r;
    const long lo = std::max<long>(0, static_cast<long>(c.integerSamples) - 64);
    const long hi = std::min<long>(static_cast<long>(n), static_cast<long>(c.integerSamples) +
                                                             static_cast<long>(burst.size()) + 64);
    std::vector<double> win;
    win.reserve(static_cast<std::size_t>(std::max<long>(0, hi - lo)));
    for (long i = lo; i < hi; ++i) win.push_back(static_cast<double>(cap[i]));
    r.receivedDb = rmsDb(win.data(), win.size(), burst.size());
    r.deltaDb = r.receivedDb - r.sentDb;
    r.detected = true;
    return r;
}

// ---- Mode 02 DIFFERENCE ----------------------------------------------------
struct DiffResult {
    bool noSignal = false;     // the capture is silent (below kSilenceRms)
    bool detected = false;     // the burst was found and the null was measured
    double residualDb = 0.0;   // RMS of (Return - aligned Send) relative to the aligned Send RMS, dB
    double residualDbfs = 0.0; // the same residual against full scale, dBFS
    double calGainDb = 0.0;    // gain alignment that was applied (from the CALIBRATE match), dB
    bool usedCal = false;      // a CALIBRATE match was available for the gain
    double correlation = 0.0;
    int polarity = 1;
    double lagSamples = 0.0;
};

constexpr double kSilenceRms = 1e-5;  // capture RMS under this (-100 dBFS): NO SIGNAL

// Mode 02 DIFFERENCE analysis, run on Return's worker thread (allocates).
//
// `cap` is Return's recorded input (same capture as CALIBRATE), `burst` the reference for
// this sample rate (makeBurst(fs)); Send plays exactly that burst, so Return rebuilds the
// reference locally and nothing but the mode tag crosses the link. Alignment:
//   delay + polarity: the slice 7 matched filter on this capture (the same match CALIBRATE
//                     runs; a capture offset is not portable between runs, so it is re-taken),
//   gain:             the level delta of the last CALIBRATE match (calGainDb) when there was
//                     one, else unity. A gain change made after that CALIBRATE stays in the
//                     residual, which is the point of the mode.
// The null itself is the slice 10 Difference engine: Return minus the Send reference
// delayed by the measured latency (sinc FracDelay, bit exact for whole samples) times the
// polarity. residualDb is the RMS of that delta relative to the RMS of the aligned reference
// over the burst window (burst plus 64 samples either side); residualDbfs is the same delta
// against full scale.
inline DiffResult analyseDifference(const float* cap, std::size_t n, const std::vector<double>& burst, double fs,
                                    double calGainDb, bool haveCal) {
    DiffResult r;
    r.usedCal = haveCal;
    r.calGainDb = haveCal ? calGainDb : 0.0;
    if (cap == nullptr || n < burst.size() + 64) return r;
    double e = 0.0;
    for (std::size_t i = 0; i < n; ++i) e += static_cast<double>(cap[i]) * static_cast<double>(cap[i]);
    if (std::sqrt(e / static_cast<double>(n)) < kSilenceRms) {
        r.noSignal = true;
        return r;
    }
    std::vector<double> capd(cap, cap + n);
    const int maxLag = static_cast<int>(n - burst.size());
    const calibrate::CalibrateResult c = calibrate::solveLatency(burst.data(), burst.size(), capd.data(), n, maxLag);
    if (!c.valid) return r;
    r.correlation = c.correlation;
    r.polarity = c.polarity;
    r.lagSamples = c.latencySamples;
    if (c.correlation < kMinCorrelation) return r;

    Difference diff;
    diff.prepare(fs, static_cast<double>(n));
    diff.setAlignment(c);
    const int k = diff.latencySamples();
    const std::size_t total = n + static_cast<std::size_t>(k) + 64u;
    const double gainLin = std::pow(10.0, r.calGainDb / 20.0);
    std::vector<double> send(total, 0.0), ret(total, 0.0), delta(total, 0.0), mon(total, 0.0);
    for (std::size_t i = 0; i < burst.size(); ++i) send[i] = burst[i] * gainLin;
    for (std::size_t i = 0; i < n; ++i) ret[i] = capd[i];
    for (std::size_t base = 0; base < total; base += 512) {
        const int m = static_cast<int>(std::min<std::size_t>(512, total - base));
        diff.process(send.data() + base, ret.data() + base, mon.data() + base, m, delta.data() + base);
    }
    // delta[t] is aligned input time t - k. The aligned reference is the burst at lag.
    const long lo = std::max<long>(0, static_cast<long>(c.integerSamples) - 64);
    const long hi = std::min<long>(static_cast<long>(n), static_cast<long>(c.integerSamples) +
                                                             static_cast<long>(burst.size()) + 64);
    double dEnergy = 0.0, rEnergy = 0.0;
    for (long t = lo; t < hi; ++t) {
        const double d = delta[static_cast<std::size_t>(t + k)];
        dEnergy += d * d;
        const long ri = t - c.integerSamples;  // reference sample index (whole-sample lag; fraction is sub-sample)
        if (ri >= 0 && ri < static_cast<long>(burst.size())) {
            const double v = burst[static_cast<std::size_t>(ri)] * gainLin;
            rEnergy += v * v;
        }
    }
    const double len = static_cast<double>(std::max<long>(1, hi - lo));
    const double dRms = std::sqrt(dEnergy / len), rRms = std::sqrt(rEnergy / len);
    if (!(rRms > 1e-12)) return r;
    r.residualDb = dRms > 1e-12 ? 20.0 * std::log10(dRms / rRms) : -240.0;
    r.residualDbfs = dRms > 1e-12 ? 20.0 * std::log10(dRms) : -240.0;
    r.detected = true;
    return r;
}

// ---- Send <-> Return link --------------------------------------------------
struct LinkData {
    std::atomic<std::uint32_t> serial;  // bumped after the fields below are written
    std::uint32_t burstLen;
    std::uint32_t leadIn;
    std::uint32_t mode;  // 1 = CALIBRATE, 2 = DIFFERENCE (0 from an older Send reads as 1)
    double sampleRate;
    double sentRmsDb;
};

struct LinkSnapshot {
    std::uint32_t serial = 0;
    std::uint32_t burstLen = 0;
    std::uint32_t leadIn = 0;
    std::uint32_t mode = 1;
    double sampleRate = 0.0;
    double sentRmsDb = 0.0;
};

// One block per user session ("Local\" namespace). A fresh pagefile mapping is zeroed, so
// no formatting is needed. Off Windows the link is process-local. Open on a message
// thread; publish() and read() are lock-free and safe on the audio thread.
class Link {
public:
    Link() {
#ifdef _WIN32
        if (region_.create(L"Local\\MDMachine_Expose_CalLink_v1", sizeof(LinkData)))
            data_ = static_cast<LinkData*>(region_.data());
#endif
        if (!data_) data_ = local();
    }

    bool shared() const { return data_ != local(); }

    void publish(double fs, double sentDb, std::uint32_t burstLen, std::uint32_t leadIn, std::uint32_t mode = 1) {
        data_->sampleRate = fs;
        data_->sentRmsDb = sentDb;
        data_->burstLen = burstLen;
        data_->leadIn = leadIn;
        data_->mode = mode;
        data_->serial.fetch_add(1, std::memory_order_release);
    }

    LinkSnapshot read() const {
        LinkSnapshot s;
        for (int tries = 0; tries < 4; ++tries) {
            const std::uint32_t a = data_->serial.load(std::memory_order_acquire);
            s.sampleRate = data_->sampleRate;
            s.sentRmsDb = data_->sentRmsDb;
            s.burstLen = data_->burstLen;
            s.leadIn = data_->leadIn;
            s.mode = data_->mode == 0 ? 1u : data_->mode;
            if (data_->serial.load(std::memory_order_acquire) == a) {
                s.serial = a;
                return s;
            }
        }
        s.serial = data_->serial.load(std::memory_order_acquire);
        return s;
    }

private:
    static LinkData* local() {
        static LinkData d{};
        return &d;
    }
#ifdef _WIN32
    SharedMemoryRegion region_;
#endif
    LinkData* data_ = nullptr;
};

}  // namespace calmode
}  // namespace expose
