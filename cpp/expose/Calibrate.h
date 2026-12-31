// EXPOSE CALIBRATE (slice 7): deterministic 500 ms burst + latency / polarity solver.
//
// Plain C++17, header only, no dependencies beyond the standard library.
//
// Burst (makeBurst): one 500 ms buffer holding
//   1. a band-limited impulse: Blackman-windowed sinc, cutoff 0.45 fs, 129 taps,
//      centred at 4 ms, peak 0.5 (-6 dBFS);
//   2. an exponential (logarithmic) sine sweep, 20 Hz to 0.4 fs, from 10 ms to
//      495 ms, amplitude 0.5, raised-cosine fade in (10 ms) and out (5 ms).
// It is a pure function of the sample rate: same rate, bit-identical buffer.
//
// Solver (solveLatency): textbook cross-correlation.
//   1. Cross-spectrum S_k = Y_k conj(X_k) on a zero-padded radix-2 FFT
//      (linear, not circular, correlation). Integer lag = argmax |c[t]| over
//      [-maxLag, maxLag]; the sign of c at that lag gives polarity.
//   2. Fractional lag: the correlation is band-limited, so it is evaluated
//      exactly between integers from the cross-spectrum,
//      c(t) = (1/N) [S_0 + 2 sum_{k=1}^{N/2-1} Re(S_k e^{j 2 pi k t / N})]
//      (Nyquist bin excluded, same convention as the Python slice 1 reference),
//      and polarity * c(t) is maximised by golden-section search on [L-1, L+1].
// References: Oppenheim and Schafer, "Discrete-Time Signal Processing" (DFT
// shift theorem, correlation via DFT); Farina, "Simultaneous measurement of
// impulse response and distortion with a swept-sine technique" (AES 2000).
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

namespace expose {
namespace calibrate {

constexpr double kPi = 3.14159265358979323846;

constexpr double kBurstSeconds = 0.5;
constexpr double kImpulseCentreSeconds = 0.004;
constexpr int kImpulseHalfTaps = 64;
constexpr double kImpulseCutoff = 0.45;  // fraction of fs
constexpr double kImpulsePeak = 0.5;
constexpr double kSweepStartSeconds = 0.010;
constexpr double kSweepTailSeconds = 0.005;  // silence after the sweep
constexpr double kSweepF1Hz = 20.0;
constexpr double kSweepF2Fraction = 0.4;  // of fs
constexpr double kSweepAmplitude = 0.5;
constexpr double kSweepFadeInSeconds = 0.010;
constexpr double kSweepFadeOutSeconds = 0.005;

inline std::size_t burstLength(double sampleRate) {
    return static_cast<std::size_t>(std::lround(kBurstSeconds * sampleRate));
}

inline std::vector<double> makeBurst(double sampleRate) {
    const std::size_t n = burstLength(sampleRate);
    std::vector<double> out(n, 0.0);
    if (n == 0 || !(sampleRate > 0.0)) return out;

    // 1. band-limited impulse
    const long c0 = std::lround(kImpulseCentreSeconds * sampleRate);
    const double twoFc = 2.0 * kImpulseCutoff;
    std::vector<double> imp(2 * kImpulseHalfTaps + 1);
    double peak = 0.0;
    for (int m = -kImpulseHalfTaps; m <= kImpulseHalfTaps; ++m) {
        const double x = twoFc * m;
        const double sinc = (m == 0) ? 1.0 : std::sin(kPi * x) / (kPi * x);
        const double u = static_cast<double>(m + kImpulseHalfTaps) / (2.0 * kImpulseHalfTaps);
        const double w = 0.42 - 0.5 * std::cos(2.0 * kPi * u) + 0.08 * std::cos(4.0 * kPi * u);
        const double v = twoFc * sinc * w;
        imp[static_cast<std::size_t>(m + kImpulseHalfTaps)] = v;
        peak = std::max(peak, std::fabs(v));
    }
    for (int m = -kImpulseHalfTaps; m <= kImpulseHalfTaps; ++m) {
        const long i = c0 + m;
        if (i >= 0 && static_cast<std::size_t>(i) < n)
            out[static_cast<std::size_t>(i)] = kImpulsePeak * imp[static_cast<std::size_t>(m + kImpulseHalfTaps)] / peak;
    }

    // 2. exponential sine sweep
    const long s0 = std::lround(kSweepStartSeconds * sampleRate);
    const long s1 = static_cast<long>(n) - std::lround(kSweepTailSeconds * sampleRate);
    if (s1 <= s0) return out;
    const long len = s1 - s0;
    const double T = static_cast<double>(len) / sampleRate;
    const double f1 = kSweepF1Hz;
    const double f2 = kSweepF2Fraction * sampleRate;
    const double r = std::log(f2 / f1);
    const long fadeIn = std::lround(kSweepFadeInSeconds * sampleRate);
    const long fadeOut = std::lround(kSweepFadeOutSeconds * sampleRate);
    for (long i = 0; i < len; ++i) {
        const double t = static_cast<double>(i) / sampleRate;
        double v = kSweepAmplitude * std::sin(2.0 * kPi * f1 * T / r * (std::exp(t / T * r) - 1.0));
        if (i < fadeIn) v *= 0.5 - 0.5 * std::cos(kPi * static_cast<double>(i) / fadeIn);
        const long fromEnd = len - 1 - i;
        if (fromEnd < fadeOut) v *= 0.5 - 0.5 * std::cos(kPi * static_cast<double>(fromEnd) / fadeOut);
        out[static_cast<std::size_t>(s0 + i)] += v;
    }
    return out;
}

namespace detail {

inline std::size_t nextPow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// In-place iterative radix-2 FFT. inverse=true applies e^{+j} and no 1/N scale.
inline void fft(std::vector<std::complex<double>>& a, bool inverse) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = (inverse ? 2.0 : -2.0) * kPi / static_cast<double>(len);
        const std::size_t half = len / 2;
        std::vector<std::complex<double>> tw(half);
        for (std::size_t k = 0; k < half; ++k)
            tw[k] = std::complex<double>(std::cos(ang * k), std::sin(ang * k));
        for (std::size_t i = 0; i < n; i += len) {
            for (std::size_t k = 0; k < half; ++k) {
                const std::complex<double> u = a[i + k];
                const std::complex<double> v = a[i + k + half] * tw[k];
                a[i + k] = u + v;
                a[i + k + half] = u - v;
            }
        }
    }
}

}  // namespace detail

struct CalibrateResult {
    bool valid = false;
    int integerSamples = 0;   // floor(latencySamples)
    double fraction = 0.0;    // latencySamples - integerSamples, in [0, 1)
    double latencySamples = 0.0;  // Return lags Send by this many samples
    int polarity = 1;         // +1 or -1
    double correlation = 0.0; // |normalised correlation| at the peak, 0..1
};

// Solve the latency and polarity of `ret` (recorded return) relative to `send`
// (the burst as sent, same time origin). Lengths may differ.
template <typename T>
CalibrateResult solveLatency(const T* send, std::size_t nSend, const T* ret, std::size_t nRet,
                             int maxLag = 4800) {
    CalibrateResult res;
    if (send == nullptr || ret == nullptr || nSend < 64 || nRet < 64 || maxLag < 1) return res;

    double ex = 0.0, ey = 0.0;
    for (std::size_t i = 0; i < nSend; ++i) ex += static_cast<double>(send[i]) * send[i];
    for (std::size_t i = 0; i < nRet; ++i) ey += static_cast<double>(ret[i]) * ret[i];
    if (!(ex > 0.0) || !(ey > 0.0)) return res;

    const std::size_t n = detail::nextPow2(nSend + nRet);
    const std::size_t half = n / 2;
    std::vector<std::complex<double>> X(n), Y(n);
    for (std::size_t i = 0; i < nSend; ++i) X[i] = static_cast<double>(send[i]);
    for (std::size_t i = 0; i < nRet; ++i) Y[i] = static_cast<double>(ret[i]);
    detail::fft(X, false);
    detail::fft(Y, false);

    // Cross-spectrum, Nyquist bin excluded; Hermitian so c[t] is real.
    std::vector<std::complex<double>> S(half);
    for (std::size_t k = 0; k < half; ++k) S[k] = Y[k] * std::conj(X[k]);
    std::vector<std::complex<double>> Z(n, std::complex<double>(0.0, 0.0));
    Z[0] = S[0];
    for (std::size_t k = 1; k < half; ++k) {
        Z[k] = S[k];
        Z[n - k] = std::conj(S[k]);
    }
    detail::fft(Z, true);

    const long lim = std::min<long>(maxLag, static_cast<long>(half) - 1);
    long bestLag = 0;
    double bestAbs = -1.0, bestVal = 0.0;
    for (long t = -lim; t <= lim; ++t) {
        const std::size_t idx = t >= 0 ? static_cast<std::size_t>(t) : n - static_cast<std::size_t>(-t);
        const double v = Z[idx].real() / static_cast<double>(n);
        if (std::fabs(v) > bestAbs) {
            bestAbs = std::fabs(v);
            bestVal = v;
            bestLag = t;
        }
    }
    const int pol = bestVal >= 0.0 ? 1 : -1;

    // Band-limited correlation between integers, straight from the cross-spectrum.
    const double nd = static_cast<double>(n);
    auto corr = [&](double t) {
        double acc = S[0].real();
        for (std::size_t k = 1; k < half; ++k) {
            const double ph = 2.0 * kPi * std::fmod(static_cast<double>(k) * t, nd) / nd;
            acc += 2.0 * (S[k].real() * std::cos(ph) - S[k].imag() * std::sin(ph));
        }
        return acc / nd;
    };
    auto score = [&](double t) { return pol * corr(t); };

    const double g = (std::sqrt(5.0) - 1.0) / 2.0;
    double lo = bestLag - 1.0, hi = bestLag + 1.0;
    double a = hi - g * (hi - lo), b = lo + g * (hi - lo);
    double fa = score(a), fb = score(b);
    while (hi - lo > 1e-7) {
        if (fa > fb) {
            hi = b; b = a; fb = fa;
            a = hi - g * (hi - lo);
            fa = score(a);
        } else {
            lo = a; a = b; fa = fb;
            b = lo + g * (hi - lo);
            fb = score(b);
        }
    }
    const double d = 0.5 * (lo + hi);
    const double peakVal = corr(d);

    res.valid = true;
    res.latencySamples = d;
    res.integerSamples = static_cast<int>(std::floor(d));
    res.fraction = d - res.integerSamples;
    res.polarity = pol;
    res.correlation = std::min(1.0, std::fabs(peakVal) / std::sqrt(ex * ey));
    return res;
}

}  // namespace calibrate
}  // namespace expose
