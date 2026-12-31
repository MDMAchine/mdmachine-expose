// Difference.h -- EXPOSE v1, slice 10: DIFFERENCE mode (Return minus aligned Send).
//
// Plain C++17, header only, no framework dependency.
//
//   expose::Difference d;
//   d.prepare(sampleRate, maxDelaySamples);      // allocates; call off the audio thread
//   d.setAlignment(cal.latencySamples, cal.polarity);   // or d.setAlignment(cal)
//   d.setInspectionGainDb(12.0);                 // 0, +12 or +24 dB only
//   d.process(send, ret, monitor, n);            // block based, no allocation
//
// Signal path (textbook signal processing only, mirrors reference/expose_ref/diff.py):
//  1. The Send is delayed by the measured latency with the slice 6 FracDelay
//     (integer + fractional) and multiplied by the slice 7 polarity (+1 / -1).
//     The static gain is deliberately NOT compensated: a level change made by
//     the chain (for example a +0.75 dB trim) stays audible in the delta.
//  2. The Return goes through a second FracDelay set to 0 samples: an exact
//     integer copy delayed by the same fixed interpolator latency K, so both
//     paths stay time aligned. Total plugin latency = latencySamples() = K.
//  3. delta = Return - aligned Send.
//  4. Inspection gain: 0, +12 or +24 dB only (anything else is rejected).
//  5. Safety brickwall at a sample-peak ceiling (default -1 dBFS): feed-forward
//     limiter with instant attack (gain <= ceiling / |x| on every sample) and a
//     one-pole exponential release toward unity, then a hard clip at the ceiling
//     so the monitor output can never exceed it, whatever the input.
//
// Sample peak only (true-peak oversampling is not part of this slice).
// Not thread safe: call the setters from the thread that calls process, or
// between blocks under the host's own lock.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

#include "Calibrate.h"
#include "FracDelay.h"

namespace expose {

class Difference {
public:
    static constexpr double kDefaultCeilingDbfs = -1.0;
    static constexpr double kDefaultReleaseMs = 50.0;

    static bool isValidInspectionGain(double db)
    {
        return db == 0.0 || db == 12.0 || db == 24.0;
    }

    static double dbToLin(double db) { return std::pow(10.0, db / 20.0); }

    // Allocates both delay lines. maxDelaySamples is the largest latency
    // setAlignment() will accept.
    void prepare(double sampleRate, double maxDelaySamples,
                 FracDelay::Mode mode = FracDelay::Mode::Sinc)
    {
        if (!(sampleRate > 0.0))
            throw std::invalid_argument("Difference::prepare: sample rate must be > 0");
        fs_ = sampleRate;
        send_.prepare(maxDelaySamples);
        send_.setMode(mode);
        ret_.prepare(0.0);
        ret_.setDelay(0.0);
        updateRelease();
        prepared_ = true;
        reset();
        setAlignment(delay_, polarity_);
    }

    void reset()
    {
        send_.reset();
        ret_.reset();
        gain_ = 1.0;
    }

    // delaySamples: Return lags Send by this much. polarity: +1 or -1 (sign only).
    void setAlignment(double delaySamples, int polarity)
    {
        delay_ = delaySamples;
        polarity_ = polarity < 0 ? -1 : 1;
        if (prepared_) send_.setDelay(delaySamples);
    }

    void setAlignment(const calibrate::CalibrateResult& r)
    {
        setAlignment(r.latencySamples, r.polarity);
    }

    void setInspectionGainDb(double db)
    {
        if (!isValidInspectionGain(db))
            throw std::invalid_argument("Difference: inspection gain must be 0, +12 or +24 dB");
        inspectionDb_ = db;
        inspectionLin_ = dbToLin(db);
    }

    void setCeilingDbfs(double db)
    {
        if (!(db <= 0.0))
            throw std::invalid_argument("Difference: ceiling must be at or below 0 dBFS");
        ceilingDb_ = db;
        ceilingLin_ = dbToLin(db);
    }

    void setReleaseMs(double ms)
    {
        releaseMs_ = ms;
        updateRelease();
    }

    int latencySamples() const { return send_.latencySamples(); }
    double delaySamples() const { return send_.delay(); }
    int polarity() const { return polarity_; }
    double inspectionGainDb() const { return inspectionDb_; }
    double ceilingDbfs() const { return ceilingDb_; }
    double currentLimiterGain() const { return gain_; }

    // monitor = brickwall(delta * inspection gain). deltaOut (optional) gets the
    // raw unity-gain delta for metering. Any of the buffers may alias each
    // other. No allocation, no locks.
    template <typename T>
    void process(const T* send, const T* ret, T* monitor, int n, T* deltaOut = nullptr)
    {
        constexpr int kChunk = 128;
        double s[kChunk];
        double r[kChunk];
        const double pol = static_cast<double>(polarity_);
        const double ig = inspectionLin_;
        const double c = ceilingLin_;
        const double rel = release_;
        double g = gain_;
        for (int base = 0; base < n; base += kChunk) {
            const int m = std::min(kChunk, n - base);
            for (int i = 0; i < m; ++i) {
                s[i] = static_cast<double>(send[base + i]);
                r[i] = static_cast<double>(ret[base + i]);
            }
            send_.process(s, s, m);
            ret_.process(r, r, m);
            for (int i = 0; i < m; ++i) {
                const double delta = r[i] - pol * s[i];
                const double x = delta * ig;
                const double a = std::fabs(x);
                const double target = a > c ? c / a : 1.0;
                const double recovered = 1.0 - (1.0 - g) * rel;
                g = std::min(target, recovered);
                const double y = std::clamp(x * g, -c, c);
                if (deltaOut) deltaOut[base + i] = static_cast<T>(delta);
                monitor[base + i] = static_cast<T>(y);
            }
        }
        gain_ = g;
    }

private:
    void updateRelease()
    {
        const double ms = std::max(releaseMs_, 1e-3);
        release_ = fs_ > 0.0 ? std::exp(-1.0 / (ms * 1e-3 * fs_)) : 0.0;
    }

    FracDelay send_;
    FracDelay ret_;
    double fs_ = 0.0;
    double delay_ = 0.0;
    int polarity_ = 1;
    double inspectionDb_ = 0.0;
    double inspectionLin_ = 1.0;
    double ceilingDb_ = kDefaultCeilingDbfs;
    double ceilingLin_ = 0.8912509381337456;  // 10^(-1/20)
    double releaseMs_ = kDefaultReleaseMs;
    double release_ = 0.0;
    double gain_ = 1.0;
    bool prepared_ = false;
};

}  // namespace expose
