// Residual.h -- 4-way residual readout (slice 11), header-only C++17.
//
// Offline analysis of an aligned-or-not Send / Return pair. Runs off the audio
// thread and allocates freely. Port of reference/expose_ref/residual.py with the
// slice 1 alignment (expose_ref.match.estimate_alignment) and the slice 10
// integer-or-fractional delay choice (expose_ref.diff.aligned_send) it uses.
//
// Per channel it reports:
//   (a) static gain offset (dB)   = mean over measured octave bands of |H1| dB,
//                                   plus the least-squares broadband gain;
//   (b) linear EQ / tilt curve    = octave-band |H1| dB minus (a), NaN where the
//                                   Send has no energy in the band;
//   (c) correlation               = Send vs Return at the aligned lag, polarity
//                                   kept; plus L/R correlation of Send and Return;
//   (d) nonlinear residual (dBFS) = RMS of Return minus the least-squares
//                                   +-P tap FIR fit of the aligned Send.
//
// Method (textbook signal processing only):
//   * H1 = Sxy / Sxx by Welch averaging, Hann window, 50 % overlap (Bendat and
//     Piersol, "Random Data"). Octave magnitude = sum(|Sxy|^2 / Sxx) / sum(Sxx)
//     over bins in [fc 2^-1/2, fc 2^1/2), fc = 1 kHz * 2^k, k = -5..4.
//   * FIR fit by the covariance method (exact rows, no zero padding): normal
//     equations G h = X^T y, solved as a minimum-norm least-squares problem via
//     the symmetric eigendecomposition of G (cyclic Jacobi), discarding
//     eigenvalues below rcond * max (Haykin, "Adaptive Filter Theory").
//   * Fractional delay = linear phase ramp on a zero-padded FFT (DFT shift
//     theorem, Oppenheim and Schafer); alignment = integer cross-correlation
//     peak refined by golden-section search on the least-squares fit power.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace expose {
namespace residual {

constexpr int kNumBands = 10;                 // 31.25 Hz .. 16 kHz
constexpr std::size_t kDefaultNfft = 8192;
constexpr int kDefaultFirHalfTaps = 128;
constexpr double kDefaultBandFloorDb = 60.0;
constexpr long kDefaultMaxLag = 4800;
constexpr double kRcond = 1e-13;

inline double bandCenterHz(int b) { return 1000.0 * std::pow(2.0, static_cast<double>(b - 5)); }

struct ChannelResidual {
    double delaySamples = 0.0;     // delay applied to the Send
    int polarity = 1;              // +1 / -1
    double gainDb = 0.0;           // (a) mean of measured octave-band dB
    double lsGainDb = 0.0;         // (a) least-squares broadband gain
    double bandDb[kNumBands] = {}; // (b) raw octave magnitude, NaN = not measured
    double eqDb[kNumBands] = {};   // (b) bandDb - gainDb
    double correlation = 0.0;      // (c) Send vs Return, polarity kept
    double nonlinearDbfs = 0.0;    // (d) residual RMS, dBFS
    double nonlinearRelDb = 0.0;   // (d) residual RMS relative to Return RMS
};

struct ResidualReport {
    std::vector<ChannelResidual> channels;
    bool stereo = false;
    double stereoCorrelationSend = 0.0;    // (c) valid when stereo
    double stereoCorrelationReturn = 0.0;
};

struct Options {
    std::size_t nfft = kDefaultNfft;
    int firHalfTaps = kDefaultFirHalfTaps;
    double bandFloorDb = kDefaultBandFloorDb;
    long maxLag = kDefaultMaxLag;
};

namespace detail {

constexpr double kPi = 3.14159265358979323846;
using cvec = std::vector<std::complex<double>>;

inline std::size_t nextPow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// In-place iterative radix-2 FFT. inverse=true uses e^{+j} and no 1/N scale.
inline void fft(cvec& a, bool inverse) {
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
        cvec tw(half);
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

inline cvec forwardReal(const double* x, std::size_t n, std::size_t nfft) {
    cvec a(nfft, std::complex<double>(0.0, 0.0));
    for (std::size_t i = 0; i < n && i < nfft; ++i) a[i] = x[i];
    fft(a, false);
    return a;
}

inline double dot(const double* a, const double* b, std::size_t n) {
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline double rmsDbfs(const double* x, std::size_t n, double floorDb = -300.0) {
    if (n == 0) return floorDb;
    const double r = std::sqrt(dot(x, x, n) / static_cast<double>(n));
    return r > 0.0 ? 20.0 * std::log10(r) : floorDb;
}

// Band-limited delay of x by d samples (match.fractional_delay). The forward
// spectrum is computed once so the alignment search only pays for the inverse.
class FracDelayer {
public:
    explicit FracDelayer(const std::vector<double>& x, double maxAbsDelay)
        : x_(x), nfft_(sizeFor(x.size(), maxAbsDelay)), spec_(forwardReal(x.data(), x.size(), nfft_)) {}

    static std::size_t sizeFor(std::size_t n, double d) {
        return nextPow2(2 * n + 2 * static_cast<std::size_t>(std::ceil(std::fabs(d))) + 64);
    }

    std::vector<double> delayed(double d) const {
        // Python sizes the FFT from |d|; use exactly that size.
        if (sizeFor(x_.size(), d) != nfft_) return FracDelayer(x_, std::fabs(d)).delayed(d);
        const std::size_t n_ = x_.size();
        const std::size_t half = nfft_ / 2;
        cvec y(nfft_);
        const double w = -2.0 * kPi * d / static_cast<double>(nfft_);
        y[0] = std::complex<double>(spec_[0].real(), 0.0);
        for (std::size_t k = 1; k < half; ++k) {
            const std::complex<double> v = spec_[k] * std::polar(1.0, w * static_cast<double>(k));
            y[k] = v;
            y[nfft_ - k] = std::conj(v);
        }
        if (d != std::round(d))
            y[half] = 0.0;
        else
            y[half] = std::complex<double>((spec_[half] * std::polar(1.0, w * static_cast<double>(half))).real(), 0.0);
        fft(y, true);
        std::vector<double> out(n_);
        const double inv = 1.0 / static_cast<double>(nfft_);
        for (std::size_t i = 0; i < n_; ++i) out[i] = y[i].real() * inv;
        return out;
    }

private:
    std::vector<double> x_;
    std::size_t nfft_;
    cvec spec_;
};

struct Alignment {
    double delaySamples = 0.0;
    int polarity = 1;
};

// match._integer_lag: lag of max |xcorr| over [-maxLag, maxLag], positive first.
inline long integerLag(const std::vector<double>& x, const std::vector<double>& y, long maxLag) {
    const std::size_t n = x.size();
    const std::size_t nfft = nextPow2(2 * n);
    cvec X = forwardReal(x.data(), n, nfft);
    cvec Y = forwardReal(y.data(), n, nfft);
    for (std::size_t k = 0; k < nfft; ++k) Y[k] *= std::conj(X[k]);
    fft(Y, true);
    long best = 0;
    double bestV = -1.0;
    for (long l = 0; l <= maxLag; ++l) {
        const double v = std::fabs(Y[static_cast<std::size_t>(l)].real());
        if (v > bestV) { bestV = v; best = l; }
    }
    for (long l = -maxLag; l < 0; ++l) {
        const double v = std::fabs(Y[nfft + static_cast<std::size_t>(l)].real());
        if (v > bestV) { bestV = v; best = l; }
    }
    return best;
}

// match.estimate_alignment (delay + polarity).
inline Alignment estimateAlignment(const std::vector<double>& x, const std::vector<double>& y, long maxLag) {
    const std::size_t n = x.size();
    if (y.size() != n) throw std::invalid_argument("send and ret must have equal length");
    maxLag = std::min<long>(maxLag, static_cast<long>(n / 4));
    bool anyX = false, anyY = false;
    for (std::size_t i = 0; i < n; ++i) { anyX |= x[i] != 0.0; anyY |= y[i] != 0.0; }
    if (n < 64 || !anyX || !anyY) throw std::invalid_argument("signals too short or silent");

    const long lag = integerLag(x, y, maxLag);
    const std::size_t margin = static_cast<std::size_t>(std::labs(lag)) + 128;
    if (2 * margin >= n) throw std::invalid_argument("signal too short for this lag");
    const std::size_t w = n - 2 * margin;
    const double* ys = y.data() + margin;
    const FracDelayer fd(x, static_cast<double>(std::labs(lag)) + 1.0);

    auto score = [&](double d) {
        const std::vector<double> xd = fd.delayed(d);
        const double den = dot(xd.data() + margin, xd.data() + margin, w);
        const double num = dot(ys, xd.data() + margin, w);
        return den > 0.0 ? num * num / den : 0.0;
    };
    const double golden = (std::sqrt(5.0) - 1.0) / 2.0;
    double lo = static_cast<double>(lag) - 1.0, hi = static_cast<double>(lag) + 1.0;
    double a = hi - golden * (hi - lo), b = lo + golden * (hi - lo);
    double fa = score(a), fb = score(b);
    while (hi - lo > 1e-5) {
        if (fa > fb) {
            hi = b; b = a; fb = fa;
            a = hi - golden * (hi - lo);
            fa = score(a);
        } else {
            lo = a; a = b; fa = fb;
            b = lo + golden * (hi - lo);
            fb = score(b);
        }
    }
    const double d = 0.5 * (lo + hi);
    const std::vector<double> xd = fd.delayed(d);
    const double g = dot(ys, xd.data() + margin, w) / dot(xd.data() + margin, xd.data() + margin, w);
    Alignment al;
    al.delaySamples = d;
    al.polarity = g >= 0.0 ? 1 : -1;
    return al;
}

// diff.aligned_send with ret given: integer delay preferred when it nulls at
// least as well on the interior. Returns the aligned (polarity-applied) Send.
inline std::vector<double> alignedSend(const std::vector<double>& x, const std::vector<double>& y,
                                       const Alignment& al, double& dUsed) {
    const double pol = static_cast<double>(al.polarity);
    const double d = al.delaySamples;
    const FracDelayer fd(x, std::fabs(d) + 1.0);
    std::vector<double> cand = fd.delayed(d);
    for (double& v : cand) v *= pol;
    dUsed = d;
    const double di = std::round(d);
    if (di == d) return cand;
    std::vector<double> integer = fd.delayed(di);
    for (double& v : integer) v *= pol;
    const std::size_t n = x.size();
    const std::size_t margin = static_cast<std::size_t>(std::ceil(std::fabs(d))) + 256;
    std::size_t s0 = 0, s1 = n;
    if (2 * margin < n) { s0 = margin; s1 = n - margin; }
    double ei = 0.0, ec = 0.0;
    for (std::size_t i = s0; i < s1; ++i) {
        const double a = y[i] - integer[i], b = y[i] - cand[i];
        ei += a * a;
        ec += b * b;
    }
    if (ei <= ec) { dUsed = di; return integer; }
    return cand;
}

// Welch auto / cross spectra, one-sided, Hann (symmetric, np.hanning), 50 %.
inline void welchCross(const double* x, const double* y, std::size_t len, std::size_t nfft,
                       std::vector<double>& sxx, cvec& sxy) {
    const std::size_t nb = nfft / 2 + 1, hop = nfft / 2;
    sxx.assign(nb, 0.0);
    sxy.assign(nb, std::complex<double>(0.0, 0.0));
    std::vector<double> win(nfft);
    for (std::size_t i = 0; i < nfft; ++i)
        win[i] = 0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(nfft - 1));
    std::size_t count = 0;
    cvec X(nfft), Y(nfft);
    for (std::size_t start = 0; start + nfft <= len; start += hop) {
        for (std::size_t i = 0; i < nfft; ++i) {
            X[i] = x[start + i] * win[i];
            Y[i] = y[start + i] * win[i];
        }
        fft(X, false);
        fft(Y, false);
        for (std::size_t k = 0; k < nb; ++k) {
            sxx[k] += std::norm(X[k]);
            sxy[k] += std::conj(X[k]) * Y[k];
        }
        ++count;
    }
    if (count == 0) throw std::invalid_argument("signal shorter than one analysis frame");
    for (std::size_t k = 0; k < nb; ++k) {
        sxx[k] /= static_cast<double>(count);
        sxy[k] /= static_cast<double>(count);
    }
}

// residual.octave_bands: octave |H1| dB of y relative to x, NaN = not measured.
inline void octaveBands(const double* x, const double* y, std::size_t len, double fs, std::size_t nfft,
                        double bandFloorDb, double out[kNumBands]) {
    std::vector<double> sxx;
    cvec sxy;
    welchCross(x, y, len, nfft, sxx, sxy);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double nyq = fs / 2.0;
    double powers[kNumBands];
    for (int b = 0; b < kNumBands; ++b) {
        const double fc = bandCenterHz(b);
        const double lo = fc * std::pow(2.0, -0.5), hi = std::min(fc * std::pow(2.0, 0.5), nyq);
        double p = 0.0, h = 0.0;
        bool any = false;
        if (lo < nyq) {
            for (std::size_t k = 0; k < sxx.size(); ++k) {
                const double f = static_cast<double>(k) * fs / static_cast<double>(nfft);
                if (f >= lo && f < hi && sxx[k] > 0.0) {
                    any = true;
                    p += sxx[k];
                    h += std::norm(sxy[k]) / sxx[k];
                }
            }
        }
        if (!any) {
            powers[b] = 0.0;
            out[b] = nan;
            continue;
        }
        const double h2 = h / p;
        powers[b] = p;
        out[b] = h2 > 0.0 ? 10.0 * std::log10(h2) : nan;
    }
    double pmax = 0.0;
    for (double p : powers) pmax = std::max(pmax, p);
    if (pmax <= 0.0) {
        for (int b = 0; b < kNumBands; ++b) out[b] = nan;
        return;
    }
    const double thr = pmax * std::pow(10.0, -bandFloorDb / 10.0);
    for (int b = 0; b < kNumBands; ++b)
        if (powers[b] < thr) out[b] = nan;
}

// Cyclic Jacobi eigendecomposition of a symmetric m x m matrix (row-major).
// On return a's diagonal holds the eigenvalues, v's columns the eigenvectors.
inline void jacobiEigen(std::vector<double>& a, std::vector<double>& v, int m) {
    v.assign(static_cast<std::size_t>(m) * m, 0.0);
    for (int i = 0; i < m; ++i) v[static_cast<std::size_t>(i) * m + i] = 1.0;
    auto A = [&](int r, int c) -> double& { return a[static_cast<std::size_t>(r) * m + c]; };
    auto V = [&](int r, int c) -> double& { return v[static_cast<std::size_t>(r) * m + c]; };
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int p = 0; p < m; ++p) {
            diag += A(p, p) * A(p, p);
            for (int q = p + 1; q < m; ++q) off += A(p, q) * A(p, q);
        }
        if (off <= 1e-30 * diag || off == 0.0) break;
        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                const double apq = A(p, q);
                if (apq == 0.0) continue;
                const double app = A(p, p), aqq = A(q, q);
                if (std::fabs(apq) < 1e-300) { A(p, q) = A(q, p) = 0.0; continue; }
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (int k = 0; k < m; ++k) {
                    const double akp = A(k, p), akq = A(k, q);
                    A(k, p) = c * akp - s * akq;
                    A(k, q) = s * akp + c * akq;
                }
                for (int k = 0; k < m; ++k) {
                    const double apk = A(p, k), aqk = A(q, k);
                    A(p, k) = c * apk - s * aqk;
                    A(q, k) = s * apk + c * aqk;
                }
                A(p, q) = A(q, p) = 0.0;
                for (int k = 0; k < m; ++k) {
                    const double vkp = V(k, p), vkq = V(k, q);
                    V(k, p) = c * vkp - s * vkq;
                    V(k, q) = s * vkp + c * vkq;
                }
            }
        }
    }
}

// residual.linear_fit_residual: Return rows [start, stop) minus the
// least-squares two-sided FIR fit of x (taps -p..+p), covariance method.
inline std::vector<double> linearFitResidual(const std::vector<double>& x, const std::vector<double>& y,
                                             std::size_t start, std::size_t stop, int p) {
    if (start < static_cast<std::size_t>(p) || stop + p > x.size())
        throw std::invalid_argument("slice leaves no room for the FIR taps");
    const int m = 2 * p + 1;
    const double* seg = x.data() + (start - p);
    const double* target = y.data() + start;
    const std::size_t w = stop - start;

    std::vector<double> gram(static_cast<std::size_t>(m) * m);
    for (int d = 0; d < m; ++d) {
        double g = dot(seg + d, seg, w);  // G[0, d]
        for (int i = 0; i + d < m; ++i) {
            if (i > 0) {
                const std::size_t t = static_cast<std::size_t>(i - 1);
                g += seg[w + t] * seg[w + t + d] - seg[t] * seg[t + d];
            }
            gram[static_cast<std::size_t>(i) * m + i + d] = g;
            gram[static_cast<std::size_t>(i + d) * m + i] = g;
        }
    }
    std::vector<double> rhs(m);
    for (int j = 0; j < m; ++j) rhs[j] = dot(seg + j, target, w);

    std::vector<double> vecs;
    jacobiEigen(gram, vecs, m);
    double lmax = 0.0;
    for (int i = 0; i < m; ++i) lmax = std::max(lmax, std::fabs(gram[static_cast<std::size_t>(i) * m + i]));
    std::vector<double> h(m, 0.0);
    for (int i = 0; i < m; ++i) {
        const double lam = gram[static_cast<std::size_t>(i) * m + i];
        if (std::fabs(lam) <= kRcond * lmax || lam == 0.0) continue;
        double proj = 0.0;
        for (int k = 0; k < m; ++k) proj += vecs[static_cast<std::size_t>(k) * m + i] * rhs[k];
        proj /= lam;
        for (int k = 0; k < m; ++k) h[k] += proj * vecs[static_cast<std::size_t>(k) * m + i];
    }
    std::vector<double> res(w);
    for (std::size_t i = 0; i < w; ++i) res[i] = target[i] - dot(seg + i, h.data(), static_cast<std::size_t>(m));
    return res;
}

inline double correlation(const double* a, const double* b, std::size_t n) {
    const double den = std::sqrt(dot(a, a, n) * dot(b, b, n));
    return den > 0.0 ? dot(a, b, n) / den : 0.0;
}

}  // namespace detail

inline double correlation(const std::vector<double>& a, const std::vector<double>& b) {
    return detail::correlation(a.data(), b.data(), std::min(a.size(), b.size()));
}

// One channel. Reports the analysis slice [start, stop) for the L/R step.
inline ChannelResidual analyseChannel(const std::vector<double>& x, const std::vector<double>& y, double fs,
                                      const Options& o, std::size_t& start, std::size_t& stop) {
    const detail::Alignment al = detail::estimateAlignment(x, y, o.maxLag);
    double dUsed = 0.0;
    const std::vector<double> xa = detail::alignedSend(x, y, al, dUsed);
    const std::size_t n = x.size();
    const std::size_t margin =
        static_cast<std::size_t>(std::ceil(std::fabs(dUsed))) + 256 + static_cast<std::size_t>(o.firHalfTaps);
    if (2 * margin + o.nfft > n) throw std::invalid_argument("signal too short for this delay / analysis length");
    start = margin;
    stop = n - margin;
    const std::size_t w = stop - start;
    const double* xs = xa.data() + start;
    const double* yv = y.data() + start;

    ChannelResidual ch;
    ch.delaySamples = dUsed;
    ch.polarity = al.polarity;
    detail::octaveBands(xs, yv, w, fs, o.nfft, o.bandFloorDb, ch.bandDb);
    double sum = 0.0;
    int cnt = 0;
    for (double v : ch.bandDb)
        if (std::isfinite(v)) { sum += v; ++cnt; }
    ch.gainDb = cnt ? sum / cnt : std::numeric_limits<double>::quiet_NaN();
    for (int b = 0; b < kNumBands; ++b) ch.eqDb[b] = ch.bandDb[b] - ch.gainDb;

    const double gls = detail::dot(yv, xs, w) / detail::dot(xs, xs, w);
    ch.lsGainDb = gls != 0.0 ? 20.0 * std::log10(std::fabs(gls)) : -std::numeric_limits<double>::infinity();

    std::vector<double> xnp(xs, xs + w);  // delayed only, polarity as received
    for (double& v : xnp) v *= static_cast<double>(al.polarity);
    ch.correlation = detail::correlation(xnp.data(), yv, w);

    const std::vector<double> res = detail::linearFitResidual(xa, y, start, stop, o.firHalfTaps);
    ch.nonlinearDbfs = detail::rmsDbfs(res.data(), res.size());
    ch.nonlinearRelDb = ch.nonlinearDbfs - detail::rmsDbfs(yv, w);
    return ch;
}

// 4-way readout. send[c] / ret[c] are channel buffers of equal length.
inline ResidualReport analyse(const std::vector<std::vector<double>>& send,
                              const std::vector<std::vector<double>>& ret, double fs, const Options& o = {}) {
    if (send.size() != ret.size() || send.empty())
        throw std::invalid_argument("send and ret need the same non-zero channel count");
    ResidualReport r;
    std::size_t s0 = 0, s1 = std::numeric_limits<std::size_t>::max();
    for (std::size_t c = 0; c < send.size(); ++c) {
        if (send[c].size() != ret[c].size() || send[c].size() != send[0].size())
            throw std::invalid_argument("all channel buffers must have equal length");
        std::size_t a = 0, b = 0;
        r.channels.push_back(analyseChannel(send[c], ret[c], fs, o, a, b));
        s0 = std::max(s0, a);
        s1 = std::min(s1, b);
    }
    if (send.size() == 2) {
        r.stereo = true;
        const std::size_t w = s1 > s0 ? s1 - s0 : 0;
        r.stereoCorrelationSend = detail::correlation(send[0].data() + s0, send[1].data() + s0, w);
        r.stereoCorrelationReturn = detail::correlation(ret[0].data() + s0, ret[1].data() + s0, w);
    }
    return r;
}

}  // namespace residual
}  // namespace expose
