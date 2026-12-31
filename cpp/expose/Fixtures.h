// Fixtures.h -- C++17 port of reference/expose_ref/fixtures.py (slice 12).
//
// Deterministic Phase 2 Send / Return pairs for four known chains:
//   trim   : Return = Send * 10^(+0.75 / 20)
//   delay  : Return = Send delayed by 13.4 samples (exact phase ramp)
//   invert : Return = -Send
//   tanh   : Return = tanh(2 Send) / 2
//
// Method (textbook only, same as the Python reference): zero-mean Gaussian
// noise band-limited to cutoff * fs, built in the frequency domain from
// independent complex normal bins on a buffer PAD samples longer than the
// output at both ends, then inverse real DFT (Hermitian by construction). A
// fractional delay is the DFT shift theorem: multiply bin k by
// exp(-j 2 pi k d / N) on the periodic band-limited buffer (Oppenheim and
// Schafer). Both signals are cropped from the padded buffer and scaled together
// so the undelayed crop has exactly the requested RMS.
//
// The buffer length (n + 2 PAD = 176192 at 48 kHz / 3.5 s) is not a power of
// two, so the inverse DFT uses Bluestein's chirp-z identity
// kn = (k^2 + n^2 - (k - n)^2) / 2 over a radix-2 convolution.
//
// Random source: numpy's default_rng (PCG64 + ziggurat normals) is not ported.
// makeFixture() draws its normals from a portable SplitMix64 + Box-Muller
// stream, so it is bit-identical per seed across runs of this header.
// makeFixtureFromNormals() takes the normal draws from outside (for example
// the exact draws numpy used) and runs the identical pipeline; with numpy's
// draws it matches the Python arrays to within 1e-9.
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace expose {
namespace fixtures {

constexpr double kTrimDb = 0.75;
constexpr double kDelaySamples = 13.4;
constexpr double kTanhDrive = 2.0;
constexpr int kDefaultFs = 48000;
constexpr double kDefaultSeconds = 3.5;
constexpr double kDefaultRms = 0.25;
constexpr double kDefaultCutoff = 0.45;
constexpr int kPad = 4096;
constexpr unsigned long long kDefaultSeed = 1215ULL;

inline const std::vector<std::string>& fixtureNames() {
    static const std::vector<std::string> names{"trim", "delay", "invert", "tanh"};
    return names;
}

struct Fixture {
    std::string name;
    std::vector<double> send;
    std::vector<double> ret;
    int fs = kDefaultFs;
    double trimDb = 0.0;        // trim fixture
    double delaySamples = 0.0;  // delay fixture
    int polarity = 1;           // invert fixture: -1
    double drive = 0.0;         // tanh fixture
};

namespace detail {

using cvec = std::vector<std::complex<double>>;
constexpr double kPi = 3.14159265358979323846;

inline std::size_t nextPow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

// In-place iterative radix-2 FFT, exponent sign -1 (forward) or +1, no scaling.
inline void fftPow2(cvec& a, int sign) {
    const std::size_t n = a.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1) {
        const double ang = sign * 2.0 * kPi / static_cast<double>(len);
        const std::size_t h = len / 2;
        for (std::size_t i = 0; i < n; i += len) {
            for (std::size_t k = 0; k < h; ++k) {
                // Per-twiddle cos/sin (no recurrence) keeps the error at a few ulp.
                const std::complex<double> w(std::cos(ang * k), std::sin(ang * k));
                const std::complex<double> u = a[i + k];
                const std::complex<double> v = a[i + k + h] * w;
                a[i + k] = u + v;
                a[i + k + h] = u - v;
            }
        }
    }
}

// Unscaled DFT of any length: out[n] = sum_k x[k] exp(sign j 2 pi k n / N).
inline cvec dftAnyLength(const cvec& x, int sign) {
    const std::size_t n = x.size();
    if (n == 0) return {};
    if ((n & (n - 1)) == 0) {
        cvec a = x;
        fftPow2(a, sign);
        return a;
    }
    // Chirp w[k] = exp(sign j pi k^2 / N); k^2 reduced mod 2N in integers.
    const unsigned long long twoN = 2ULL * n;
    cvec w(n);
    for (std::size_t k = 0; k < n; ++k) {
        const unsigned long long kk = (static_cast<unsigned long long>(k) * k) % twoN;
        const double ang = sign * kPi * static_cast<double>(kk) / static_cast<double>(n);
        w[k] = std::complex<double>(std::cos(ang), std::sin(ang));
    }
    const std::size_t m = nextPow2(2 * n - 1);
    cvec a(m, {0.0, 0.0}), b(m, {0.0, 0.0});
    for (std::size_t k = 0; k < n; ++k) a[k] = x[k] * w[k];
    b[0] = std::conj(w[0]);
    for (std::size_t k = 1; k < n; ++k) b[k] = b[m - k] = std::conj(w[k]);
    fftPow2(a, -1);
    fftPow2(b, -1);
    for (std::size_t i = 0; i < m; ++i) a[i] *= b[i];
    fftPow2(a, +1);
    const double inv = 1.0 / static_cast<double>(m);
    cvec out(n);
    for (std::size_t k = 0; k < n; ++k) out[k] = w[k] * a[k] * inv;
    return out;
}

// numpy.fft.irfft(spec, total): Hermitian extension, inverse DFT, 1/N scale.
// Imaginary parts of the DC (and even-N Nyquist) bins are ignored, as numpy does.
inline std::vector<double> irfft(const cvec& spec, std::size_t total) {
    cvec full(total, {0.0, 0.0});
    const std::size_t nb = spec.size();
    for (std::size_t k = 0; k < nb && k < total; ++k) full[k] = spec[k];
    full[0] = std::complex<double>(full[0].real(), 0.0);
    if (total % 2 == 0 && total / 2 < nb) full[total / 2] = std::complex<double>(spec[total / 2].real(), 0.0);
    for (std::size_t k = 1; k < nb; ++k) {
        const std::size_t mirror = total - k;
        if (mirror > k && mirror < total) full[mirror] = std::conj(spec[k]);
    }
    const cvec t = dftAnyLength(full, +1);
    std::vector<double> out(total);
    const double inv = 1.0 / static_cast<double>(total);
    for (std::size_t i = 0; i < total; ++i) out[i] = t[i].real() * inv;
    return out;
}

// Portable seeded normal stream: SplitMix64 -> 53-bit uniforms -> Box-Muller.
class NormalStream {
public:
    explicit NormalStream(unsigned long long seed) : state_(seed) {}
    double next() {
        if (haveSpare_) { haveSpare_ = false; return spare_; }
        double u1 = 0.0;
        do { u1 = uniform(); } while (u1 <= 0.0);
        const double u2 = uniform();
        const double r = std::sqrt(-2.0 * std::log(u1));
        spare_ = r * std::sin(2.0 * kPi * u2);
        haveSpare_ = true;
        return r * std::cos(2.0 * kPi * u2);
    }
private:
    std::uint64_t splitmix() {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(splitmix() >> 11) * (1.0 / 9007199254740992.0); }
    std::uint64_t state_;
    double spare_ = 0.0;
    bool haveSpare_ = false;
};

}  // namespace detail

inline std::size_t paddedLength(std::size_t n, int pad = kPad) { return n + 2 * static_cast<std::size_t>(pad); }
inline std::size_t numBins(std::size_t n, int pad = kPad) { return paddedLength(n, pad) / 2 + 1; }

// band_limited_noise() with the normal draws supplied: re / im hold the two
// standard_normal(nb) arrays in draw order. Returns (undelayed, delayed).
inline std::pair<std::vector<double>, std::vector<double>>
bandLimitedNoiseFromNormals(std::size_t n, const std::vector<double>& re, const std::vector<double>& im,
                            double rms = kDefaultRms, double cutoff = kDefaultCutoff, double delay = 0.0,
                            int pad = kPad) {
    const std::size_t total = paddedLength(n, pad);
    const std::size_t nb = total / 2 + 1;
    if (re.size() != nb || im.size() != nb)
        throw std::invalid_argument("bandLimitedNoiseFromNormals: re/im must hold total/2+1 draws each");
    detail::cvec spec(nb), shifted(nb);
    for (std::size_t k = 0; k < nb; ++k) {
        spec[k] = (static_cast<double>(k) > cutoff * static_cast<double>(total))
                      ? std::complex<double>(0.0, 0.0)
                      : std::complex<double>(re[k], im[k]);
    }
    spec[0] = {0.0, 0.0};
    if (total % 2 == 0) spec[nb - 1] = {0.0, 0.0};  // empty Nyquist keeps the ramp real-valued
    for (std::size_t k = 0; k < nb; ++k) {
        const double ang = -2.0 * detail::kPi * static_cast<double>(k) * delay / static_cast<double>(total);
        shifted[k] = spec[k] * std::complex<double>(std::cos(ang), std::sin(ang));
    }
    const std::vector<double> base = detail::irfft(spec, total);
    const std::vector<double> late = (delay == 0.0) ? base : detail::irfft(shifted, total);
    std::vector<double> x(base.begin() + pad, base.begin() + pad + static_cast<long>(n));
    std::vector<double> xd(late.begin() + pad, late.begin() + pad + static_cast<long>(n));
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double scale = rms / std::sqrt(ss / static_cast<double>(n));
    for (double& v : x) v *= scale;
    for (double& v : xd) v *= scale;
    return {std::move(x), std::move(xd)};
}

// Same, drawing the normals from the portable seeded stream (all re, then all im).
inline std::pair<std::vector<double>, std::vector<double>>
bandLimitedNoise(std::size_t n, unsigned long long seed, double rms = kDefaultRms, double cutoff = kDefaultCutoff,
                 double delay = 0.0, int pad = kPad) {
    const std::size_t nb = numBins(n, pad);
    detail::NormalStream g(seed);
    std::vector<double> re(nb), im(nb);
    for (double& v : re) v = g.next();
    for (double& v : im) v = g.next();
    return bandLimitedNoiseFromNormals(n, re, im, rms, cutoff, delay, pad);
}

inline std::size_t fixtureLength(int fs = kDefaultFs, double seconds = kDefaultSeconds) {
    return static_cast<std::size_t>(std::llround(fs * seconds));
}

// Apply the named chain to an (undelayed, delayed) noise pair.
inline Fixture applyChain(const std::string& name, std::pair<std::vector<double>, std::vector<double>> xs, int fs) {
    Fixture f;
    f.name = name;
    f.fs = fs;
    f.send = std::move(xs.first);
    if (name == "trim") {
        const double g = std::pow(10.0, kTrimDb / 20.0);
        f.ret.resize(f.send.size());
        for (std::size_t i = 0; i < f.send.size(); ++i) f.ret[i] = f.send[i] * g;
        f.trimDb = kTrimDb;
    } else if (name == "delay") {
        f.ret = std::move(xs.second);
        f.delaySamples = kDelaySamples;
    } else if (name == "invert") {
        f.ret.resize(f.send.size());
        for (std::size_t i = 0; i < f.send.size(); ++i) f.ret[i] = -f.send[i];
        f.polarity = -1;
    } else {
        f.ret.resize(f.send.size());
        for (std::size_t i = 0; i < f.send.size(); ++i) f.ret[i] = std::tanh(kTanhDrive * f.send[i]) / kTanhDrive;
        f.drive = kTanhDrive;
    }
    return f;
}

inline void checkName(const std::string& name) {
    for (const auto& nm : fixtureNames())
        if (nm == name) return;
    throw std::invalid_argument("unknown fixture '" + name + "'; expected trim, delay, invert or tanh");
}

// make_fixture() with externally supplied normal draws (re, im: nb each).
inline Fixture makeFixtureFromNormals(const std::string& name, const std::vector<double>& re,
                                      const std::vector<double>& im, int fs = kDefaultFs,
                                      double seconds = kDefaultSeconds, double rms = kDefaultRms) {
    checkName(name);
    const double delay = (name == "delay") ? kDelaySamples : 0.0;
    return applyChain(name, bandLimitedNoiseFromNormals(fixtureLength(fs, seconds), re, im, rms, kDefaultCutoff, delay),
                      fs);
}

// make_fixture() with the portable seeded stream: bit-identical per seed.
inline Fixture makeFixture(const std::string& name, unsigned long long seed = kDefaultSeed, int fs = kDefaultFs,
                           double seconds = kDefaultSeconds, double rms = kDefaultRms) {
    checkName(name);
    const double delay = (name == "delay") ? kDelaySamples : 0.0;
    return applyChain(name, bandLimitedNoise(fixtureLength(fs, seconds), seed, rms, kDefaultCutoff, delay), fs);
}

inline std::vector<Fixture> makeSuite(unsigned long long seed = kDefaultSeed, int fs = kDefaultFs,
                                      double seconds = kDefaultSeconds) {
    std::vector<Fixture> out;
    for (const auto& nm : fixtureNames()) out.push_back(makeFixture(nm, seed, fs, seconds));
    return out;
}

}  // namespace fixtures
}  // namespace expose
