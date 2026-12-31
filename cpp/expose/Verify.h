// Verify.h -- EXPOSE v1 slice 13: VERIFY sweeps (header-only C++17).
//
// Port of reference/expose_ref/verify.py. Two measurements kept separate:
//
//  * THD: a phase-continuous stepped 1 kHz sine (settle segment, then a
//    coherent fs-sample analysis window per step) goes through the device;
//    THD = sqrt(sum P_h, h = 2..10 below Nyquist) / sqrt(P_1), reported as a
//    ratio, in percent and in dB.
//  * Inharmonic foldback floor: 16.5 / 19.1 kHz probes at 44.1 / 48 kHz have
//    no in-band harmonics, so everything except DC, the probe and its true
//    in-band harmonics is inharmonic (aliasing). Reported as total and peak
//    dBFS (a full-scale sine reads 0 dBFS) plus the levels at the predicted
//    fold bins f_alias = |((k f0 + fs/2) mod fs) - fs/2|.
//
// Method: coherent 1 s windows (1 Hz bins), periodic 4-term Blackman-Harris
// window (Harris 1978), one-sided power spectrum normalised by the window
// energy so a sine of peak A sums to A^2 / 2; a component is the sum over
// +-kHalfWidth bins. The DFT is a mixed-radix Cooley-Tukey (any length; fast
// for the 2/3/5/7-smooth lengths 44100 and 48000). Offline analysis: allocates.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace expose {
namespace verify {

constexpr double kThdFreqHz = 1000.0;
constexpr double kProbeFreqsHz[2] = {16500.0, 19100.0};
constexpr int kProbeRatesHz[2] = {44100, 48000};
constexpr double kDefaultStepLevelsDbfs[7] = {-40.0, -30.0, -20.0, -12.0, -6.0, -3.0, -1.0};
constexpr int kHarmonicLo = 2, kHarmonicHi = 10;
constexpr int kHalfWidth = 6;  // bins summed either side (BH4 main lobe is +-4)
constexpr double kPi = 3.141592653589793238462643383279502884;

using cplx = std::complex<double>;
using Process = std::function<std::vector<double>(const std::vector<double>&)>;

inline double dbToAmp(double db) { return std::pow(10.0, db / 20.0); }

inline double msToDbfs(double ms) {
    return ms > 0.0 ? 10.0 * std::log10(ms / 0.5) : -std::numeric_limits<double>::infinity();
}

// Periodic 4-term Blackman-Harris window of length n.
inline std::vector<double> bh4Window(std::size_t n) {
    const double a0 = 0.35875, a1 = 0.48829, a2 = 0.14128, a3 = 0.01168;
    std::vector<double> w(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double t = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(n);
        w[i] = a0 - a1 * std::cos(t) + a2 * std::cos(2.0 * t) - a3 * std::cos(3.0 * t);
    }
    return w;
}

// Frequency at which a component at f appears after sampling at fs.
inline double foldHz(double f, double fs) {
    double r = std::fmod(f, fs);
    if (r < 0) r += fs;
    return r > fs / 2.0 ? fs - r : r;
}

// (order, folded Hz) for every order k in [kLo, kHi] with k f0 above Nyquist.
inline std::vector<std::pair<int, double>> predictedAliasHz(double f0, double fs, int kLo = 2, int kHi = 15) {
    std::vector<std::pair<int, double>> out;
    for (int k = kLo; k <= kHi; ++k)
        if (k * f0 > fs / 2.0) out.emplace_back(k, foldHz(k * f0, fs));
    return out;
}

namespace detail {

// Mixed-radix decimation-in-time DFT, forward (e^{-j}), no scaling.
class Dft {
public:
    explicit Dft(std::size_t n) : n_(n), tw_(n) {
        for (std::size_t j = 0; j < n; ++j) {
            const double a = -2.0 * kPi * static_cast<double>(j) / static_cast<double>(n);
            tw_[j] = cplx(std::cos(a), std::sin(a));
        }
    }
    std::vector<cplx> run(const std::vector<cplx>& in) const {
        if (in.size() != n_) throw std::invalid_argument("Dft: length mismatch");
        std::vector<cplx> out(n_), scratch;
        rec(in.data(), 1, n_, out.data(), scratch);
        return out;
    }

private:
    static std::size_t smallestFactor(std::size_t n) {
        for (std::size_t p = 2; p * p <= n; ++p)
            if (n % p == 0) return p;
        return n;
    }
    void rec(const cplx* in, std::size_t stride, std::size_t n, cplx* out, std::vector<cplx>& tmp) const {
        if (n == 1) { out[0] = in[0]; return; }
        const std::size_t p = smallestFactor(n), m = n / p, step = n_ / n;
        for (std::size_t r = 0; r < p; ++r) rec(in + r * stride, stride * p, m, out + r * m, tmp);
        tmp.resize(std::max(tmp.size(), p));
        std::vector<cplx> col(p);
        for (std::size_t k = 0; k < m; ++k) {
            for (std::size_t r = 0; r < p; ++r) col[r] = out[r * m + k];
            for (std::size_t q = 0; q < p; ++q) {
                const std::size_t kk = k + q * m;
                cplx acc = col[0];
                for (std::size_t r = 1; r < p; ++r) acc += col[r] * tw_[((r * kk) % n) * step];
                out[kk] = acc;
            }
        }
    }
    std::size_t n_;
    std::vector<cplx> tw_;
};

}  // namespace detail

struct Spectrum {
    int fs = 0;
    std::size_t n = 0;
    std::vector<double> power;  // per-bin mean square, sums to signal power

    // Mean-square power of the component at f_hz (sum over +-halfWidth bins).
    double bandMs(double fHz, int halfWidth = kHalfWidth) const {
        const long long k = std::llround(fHz * static_cast<double>(n) / fs);
        const long long lo = std::max(0LL, k - halfWidth);
        const long long hi = std::min(static_cast<long long>(power.size()) - 1, k + halfWidth);
        double s = 0.0;
        for (long long i = lo; i <= hi; ++i) s += power[static_cast<std::size_t>(i)];
        return s;
    }
};

// One-sided windowed power spectrum normalised so a sine of peak A sums to A^2 / 2.
inline Spectrum spectrum(const double* x, std::size_t n, int fs) {
    const std::vector<double> w = bh4Window(n);
    std::vector<cplx> xw(n);
    double wsq = 0.0;
    for (std::size_t i = 0; i < n; ++i) { xw[i] = cplx(x[i] * w[i], 0.0); wsq += w[i] * w[i]; }
    const std::vector<cplx> X = detail::Dft(n).run(xw);
    Spectrum sp;
    sp.fs = fs;
    sp.n = n;
    sp.power.resize(n / 2 + 1);
    const double norm = static_cast<double>(n) * wsq;
    for (std::size_t k = 0; k < sp.power.size(); ++k) sp.power[k] = std::norm(X[k]) / norm;
    for (std::size_t k = 1; k < sp.power.size(); ++k) sp.power[k] *= 2.0;
    if (n % 2 == 0) sp.power.back() /= 2.0;
    return sp;
}

struct ThdResult {
    double f0 = 0.0;
    double fundamentalDbfs = 0.0;
    std::vector<std::pair<int, double>> harmonicDb;  // order -> dB re fundamental (in-band orders only)
    bool valid = false;                              // false when no harmonic lies below Nyquist
    double ratio = std::numeric_limits<double>::quiet_NaN();
    double pct = std::numeric_limits<double>::quiet_NaN();
    double db = std::numeric_limits<double>::quiet_NaN();
};

inline ThdResult thdFromSpectrum(const Spectrum& sp, double f0) {
    ThdResult r;
    r.f0 = f0;
    const double p1 = sp.bandMs(f0);
    r.fundamentalDbfs = msToDbfs(p1);
    const double nyq = sp.fs / 2.0;
    const double guard = kHalfWidth * static_cast<double>(sp.fs) / static_cast<double>(sp.n);
    double sum = 0.0;
    for (int h = kHarmonicLo; h <= kHarmonicHi; ++h) {
        if (!(h * f0 < nyq - guard)) continue;
        const double ph = sp.bandMs(h * f0);
        sum += ph;
        r.harmonicDb.emplace_back(h, ph > 0 ? 10.0 * std::log10(ph / p1) : -std::numeric_limits<double>::infinity());
    }
    if (!r.harmonicDb.empty()) {
        r.valid = true;
        r.ratio = std::sqrt(sum / p1);
        r.pct = 100.0 * r.ratio;
        r.db = r.ratio > 0 ? 20.0 * std::log10(r.ratio) : -std::numeric_limits<double>::infinity();
    }
    return r;
}

// THD of one coherent window: true harmonics 2..10 below Nyquist only.
inline ThdResult measureThd(const double* x, std::size_t n, int fs, double f0) {
    return thdFromSpectrum(spectrum(x, n, fs), f0);
}

struct AliasLevel { int order; double hz; double dbfs; };

struct FoldbackResult {
    double f0 = 0.0;
    int fs = 0;
    double fundamentalDbfs = 0.0;
    ThdResult thd;
    double floorTotalDbfs = 0.0;
    double floorPeakDbfs = 0.0;
    double floorPeakHz = 0.0;
    std::vector<AliasLevel> aliases;  // predicted fold bins, orders 2..15 above Nyquist
};

// Inharmonic floor: everything except DC, the probe and all true in-band harmonics.
inline FoldbackResult measureFoldback(const double* x, std::size_t n, int fs, double f0) {
    const Spectrum sp = spectrum(x, n, fs);
    FoldbackResult r;
    r.f0 = f0;
    r.fs = fs;
    r.thd = thdFromSpectrum(sp, f0);
    const double binHz = static_cast<double>(fs) / static_cast<double>(n);
    const long long len = static_cast<long long>(sp.power.size());
    std::vector<char> keep(sp.power.size(), 1);
    auto exclude = [&](double fHz) {
        const long long k = std::llround(fHz / binHz);
        for (long long i = std::max(0LL, k - kHalfWidth); i < std::min(len, k + kHalfWidth + 1); ++i)
            keep[static_cast<std::size_t>(i)] = 0;
    };
    exclude(0.0);
    exclude(f0);
    for (int h = 2; h * f0 < fs / 2.0; ++h) exclude(h * f0);  // every true in-band harmonic
    std::vector<double> rest(sp.power.size());
    double total = 0.0;
    std::size_t kpk = 0;
    for (std::size_t i = 0; i < rest.size(); ++i) {
        rest[i] = keep[i] ? sp.power[i] : 0.0;
        total += rest[i];
        if (rest[i] > rest[kpk]) kpk = i;  // first maximum, as numpy argmax
    }
    double peak = 0.0;
    for (long long i = std::max(0LL, static_cast<long long>(kpk) - kHalfWidth);
         i < std::min(len, static_cast<long long>(kpk) + kHalfWidth + 1); ++i)
        peak += rest[static_cast<std::size_t>(i)];
    r.fundamentalDbfs = msToDbfs(sp.bandMs(f0));
    r.floorTotalDbfs = msToDbfs(total);
    r.floorPeakDbfs = msToDbfs(peak);
    r.floorPeakHz = static_cast<double>(kpk) * binHz;
    for (const auto& a : predictedAliasHz(f0, fs)) r.aliases.push_back({a.first, a.second, msToDbfs(sp.bandMs(a.second))});
    return r;
}

struct SteppedSine {
    std::vector<double> x;
    std::vector<std::pair<std::size_t, std::size_t>> windows;  // [start, stop) analysis window per step
};

// Phase-continuous sine whose level steps through levels; each step is settle
// samples (default fs / 10) followed by an fs-sample analysis window.
inline SteppedSine steppedSine(int fs, double f0, const std::vector<double>& levelsDbfs, long settle = -1) {
    const std::size_t s = settle < 0 ? static_cast<std::size_t>(fs / 10) : static_cast<std::size_t>(settle);
    const std::size_t step = s + static_cast<std::size_t>(fs);
    SteppedSine out;
    out.x.resize(step * levelsDbfs.size());
    for (std::size_t j = 0; j < levelsDbfs.size(); ++j) {
        const double a = dbToAmp(levelsDbfs[j]);
        for (std::size_t i = j * step; i < (j + 1) * step; ++i) {
            const double t = static_cast<double>(i) / fs;
            out.x[i] = a * std::sin(2.0 * kPi * f0 * t);
        }
        out.windows.emplace_back(j * step + s, j * step + s + static_cast<std::size_t>(fs));
    }
    return out;
}

struct ThdStep { double inputDbfs; ThdResult result; };

inline std::vector<ThdStep> thdSweep(const Process& process, int fs = 48000, double f0 = kThdFreqHz,
                                     std::vector<double> levelsDbfs = {std::begin(kDefaultStepLevelsDbfs),
                                                                       std::end(kDefaultStepLevelsDbfs)}) {
    const SteppedSine st = steppedSine(fs, f0, levelsDbfs);
    const std::vector<double> y = process(st.x);
    if (y.size() < st.x.size()) throw std::runtime_error("thdSweep: process shortened the signal");
    std::vector<ThdStep> out;
    for (std::size_t j = 0; j < levelsDbfs.size(); ++j) {
        const auto& w = st.windows[j];
        out.push_back({levelsDbfs[j], measureThd(y.data() + w.first, w.second - w.first, fs, f0)});
    }
    return out;
}

// Probe tone: fs / 10 settle, fs analysed, fs / 10 tail.
inline std::vector<double> probeTone(int fs, double f0, double levelDbfs) {
    const std::size_t pad = static_cast<std::size_t>(fs / 10), n = 2 * pad + static_cast<std::size_t>(fs);
    const double a = dbToAmp(levelDbfs);
    std::vector<double> x(n);
    for (std::size_t i = 0; i < n; ++i) x[i] = a * std::sin(2.0 * kPi * f0 * static_cast<double>(i) / fs);
    return x;
}

inline FoldbackResult foldbackProbe(const Process& process, int fs, double f0, double levelDbfs = -1.0) {
    const std::vector<double> x = probeTone(fs, f0, levelDbfs);
    const std::vector<double> y = process(x);
    if (y.size() < x.size()) throw std::runtime_error("foldbackProbe: process shortened the signal");
    const std::size_t pad = static_cast<std::size_t>(fs / 10);
    return measureFoldback(y.data() + pad, static_cast<std::size_t>(fs), fs, f0);
}

struct VerifyReport {
    std::vector<ThdStep> thdSteps;          // 1 kHz at 48 kHz
    std::vector<FoldbackResult> probes;     // (44.1k, 16.5k), (44.1k, 19.1k), (48k, 16.5k), (48k, 19.1k)
};

inline VerifyReport verifyReport(const Process& process,
                                 std::vector<double> levelsDbfs = {std::begin(kDefaultStepLevelsDbfs),
                                                                   std::end(kDefaultStepLevelsDbfs)},
                                 double probeLevelDbfs = -1.0) {
    VerifyReport rep;
    rep.thdSteps = thdSweep(process, 48000, kThdFreqHz, std::move(levelsDbfs));
    for (int fs : kProbeRatesHz)
        for (double f0 : kProbeFreqsHz) rep.probes.push_back(foldbackProbe(process, fs, f0, probeLevelDbfs));
    return rep;
}

}  // namespace verify
}  // namespace expose
