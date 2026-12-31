// Slice 8: ITU-R BS.1770-4 gated loudness and a latched static trim.
// Header-only C++17, no framework. Port of reference/expose_ref/loudness.py.
//
// * K-weighting: pre-filter shelf (BS.1770-4 Annex 1 Table 1) then the RLB
//   high-pass (Table 2). The tables are for 48 kHz; for any other rate each
//   section is inverted exactly to its analog prototype (f0, Q, n0, n1, n2)
//   and re-made by the pre-warped bilinear transform at the target rate, the
//   same derivation as the Python reference (no fitted constants).
// * Gating blocks of 400 ms with 75 % overlap (100 ms hop). The meter keeps one
//   K-weighted energy sum per channel per 100 ms hop; a block is four
//   consecutive hops. Absolute gate -70 LUFS, relative gate -10 LU.
// * Channel weights G_i (1.0 for L/R/C, 1.41 for Ls/Rs) are set by the caller.
// * StaticTrim measures Send and Return over one user-triggered 3 to 5 s
//   window, quantises Send minus Return to 0.01 dB and latches it. The gain is
//   a single constant that changes only at the latch, never per sample.
//
// prepare() allocates; process(), beginWindow(), result() and the trim
// processing path never allocate.
#pragma once

#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace expose {
namespace loudness {

constexpr double kAbsGateLufs = -70.0;
constexpr double kRelGateLu = -10.0;
constexpr double kBlockS = 0.4;
constexpr double kHopS = 0.1;
constexpr double kOffsetDb = -0.691;
constexpr double kWindowMinS = 3.0;
constexpr double kWindowMaxS = 5.0;
constexpr int kMaxChannels = 8;

struct Biquad {
    double b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
};

namespace detail {

constexpr double kTableFs = 48000.0;
// ITU-R BS.1770-4, Annex 1, Table 1 (pre-filter, 48 kHz).
constexpr Biquad kShelf48{1.53512485958697, -2.69169618940638, 1.19839281085285,
                          -1.69065929318241, 0.73248077421585};
// ITU-R BS.1770-4, Annex 1, Table 2 (RLB high-pass, 48 kHz).
constexpr Biquad kHp48{1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621};

struct Prototype {
    double f0, q, n0, n1, n2;
};

// Invert one pre-warped bilinear biquad. With x = K/Q, y = K^2:
//   a1 (1+x+y) = 2y - 2,  a2 (1+x+y) = 1 - x + y.
inline Prototype toPrototype(const Biquad& s, double fs) {
    const double m00 = s.a1, m01 = s.a1 - 2.0, m10 = s.a2 + 1.0, m11 = s.a2 - 1.0;
    const double r0 = -2.0 - s.a1, r1 = 1.0 - s.a2;
    const double det = m00 * m11 - m01 * m10;
    const double x = (r0 * m11 - m01 * r1) / det;
    const double y = (m00 * r1 - r0 * m10) / det;
    const double k = std::sqrt(y);
    const double bigA0 = 1.0 + x + y;
    Prototype p;
    p.q = k / x;
    p.n0 = bigA0 * (s.b0 + s.b1 + s.b2) / (4.0 * y);
    p.n1 = bigA0 * (s.b0 - s.b2) / (2.0 * k);
    p.n2 = bigA0 * (s.b0 - s.b1 + s.b2) / 4.0;
    p.f0 = fs * std::atan(k) / 3.14159265358979323846;
    return p;
}

inline Biquad toSection(const Prototype& p, double fs) {
    const double k = std::tan(3.14159265358979323846 * p.f0 / fs);
    const double y = k * k;
    const double bigA0 = 1.0 + k / p.q + y;
    Biquad s;
    s.b0 = (p.n0 * y + p.n1 * k + p.n2) / bigA0;
    s.b1 = 2.0 * (p.n0 * y - p.n2) / bigA0;
    s.b2 = (p.n0 * y - p.n1 * k + p.n2) / bigA0;
    s.a1 = 2.0 * (y - 1.0) / bigA0;
    s.a2 = (1.0 - k / p.q + y) / bigA0;
    return s;
}

inline double toLufs(double power) {
    return power > 0.0 ? kOffsetDb + 10.0 * std::log10(power)
                       : -std::numeric_limits<double>::infinity();
}

}  // namespace detail

struct KWeighting {
    Biquad shelf, hp;
};

inline KWeighting kWeightingCoeffs(double fs) {
    if (fs == detail::kTableFs) return {detail::kShelf48, detail::kHp48};
    return {detail::toSection(detail::toPrototype(detail::kShelf48, detail::kTableFs), fs),
            detail::toSection(detail::toPrototype(detail::kHp48, detail::kTableFs), fs)};
}

// Round to 0.01 dB, halves away from zero on the shortest decimal form of the
// double (so 0.745 -> 0.75, like Decimal(repr(x)) ROUND_HALF_UP in Python).
inline double quantizeTrimDb(double db) {
    if (!std::isfinite(db)) return db;
    char buf[64];
    const auto res = std::to_chars(buf, buf + sizeof buf, db, std::chars_format::fixed);
    if (res.ec != std::errc()) return std::round(db * 100.0) / 100.0;
    const char* p = buf;
    const char* end = res.ptr;
    const bool neg = (*p == '-');
    if (neg) ++p;
    long long cents = 0;
    while (p < end && *p != '.') cents = cents * 10 + (*p++ - '0');
    int third = 0;
    for (int i = 0; i < 3; ++i) {
        int d = 0;
        if (p < end && *p == '.') ++p;
        if (p < end) d = *p++ - '0';
        if (i < 2) cents = cents * 10 + d; else third = d;
    }
    if (third >= 5) ++cents;  // half up on the magnitude = half away from zero
    const double v = static_cast<double>(cents) / 100.0;
    return neg ? -v : v;
}

// Streaming gated loudness meter. The K-filter runs on every sample; energy is
// collected per 100 ms hop only while a window is open.
class Meter {
public:
    // maxWindowSeconds sets the capacity (5 s for the trim; longer for
    // whole-programme conformance runs). Allocates.
    void prepare(double fs, int numChannels, double maxWindowSeconds = kWindowMaxS) {
        fs_ = fs;
        nch_ = numChannels < 1 ? 1 : (numChannels > kMaxChannels ? kMaxChannels : numChannels);
        k_ = kWeightingCoeffs(fs);
        hop_ = static_cast<long long>(std::llround(kHopS * fs));
        block_ = static_cast<long long>(std::llround(kBlockS * fs));
        hopsPerBlock_ = static_cast<int>(block_ / hop_);  // 4 at every supported rate
        maxHops_ = static_cast<std::size_t>(std::llround(maxWindowSeconds * fs)) / static_cast<std::size_t>(hop_) + 1;
        hopEnergy_.assign(maxHops_ * static_cast<std::size_t>(nch_), 0.0);
        blockPower_.assign(maxHops_, 0.0);
        weights_.fill(1.0);
        reset();
    }

    void setChannelWeight(int ch, double g) { if (ch >= 0 && ch < kMaxChannels) weights_[ch] = g; }

    void reset() {
        for (auto& s : st_) s = {};
        open_ = false;
        done_ = false;
        result_ = -std::numeric_limits<double>::infinity();
    }

    // Open a window of lengthSamples starting at the next processed sample.
    // Returns false if it does not fit the prepared capacity.
    bool beginWindow(long long lengthSamples) {
        if (lengthSamples <= 0 || static_cast<std::size_t>(lengthSamples / hop_) > maxHops_) return false;
        windowLen_ = lengthSamples;
        windowPos_ = 0;
        hopsDone_ = 0;
        hopFill_ = 0;
        for (int c = 0; c < nch_; ++c) acc_[c] = 0.0;
        open_ = true;
        done_ = false;
        result_ = -std::numeric_limits<double>::infinity();
        return true;
    }

    // Planar input, numChannels pointers. Never allocates.
    template <typename T>
    void process(const T* const* in, long long n) {
        for (long long i = 0; i < n; ++i) {
            for (int c = 0; c < nch_; ++c) {
                const double y = step(st_[c], static_cast<double>(in[c][i]));
                if (open_) acc_[c] += y * y;
            }
            if (open_) advance();
        }
    }

    bool windowOpen() const { return open_; }
    long long samplesLeft() const { return open_ ? windowLen_ - windowPos_ : 0; }
    bool windowDone() const { return done_; }
    // Integrated loudness of the last finished window (LUFS, -inf if gated out).
    double result() const { return result_; }
    long long blockSamples() const { return block_; }
    long long hopSamples() const { return hop_; }

private:
    struct State {
        double s1 = 0, s2 = 0, h1 = 0, h2 = 0;  // transposed direct form II
    };

    double step(State& s, double x) const {
        const Biquad& a = k_.shelf;
        const double u = a.b0 * x + s.s1;
        s.s1 = a.b1 * x - a.a1 * u + s.s2;
        s.s2 = a.b2 * x - a.a2 * u;
        const Biquad& h = k_.hp;
        const double y = h.b0 * u + s.h1;
        s.h1 = h.b1 * u - h.a1 * y + s.h2;
        s.h2 = h.b2 * u - h.a2 * y;
        return y;
    }

    void advance() {
        ++windowPos_;
        if (++hopFill_ == hop_) {
            for (int c = 0; c < nch_; ++c) {
                hopEnergy_[hopsDone_ * static_cast<std::size_t>(nch_) + static_cast<std::size_t>(c)] = acc_[c];
                acc_[c] = 0.0;
            }
            ++hopsDone_;
            hopFill_ = 0;
        }
        if (windowPos_ == windowLen_) finish();
    }

    void finish() {
        open_ = false;
        done_ = true;
        result_ = -std::numeric_limits<double>::infinity();
        if (hopsDone_ < static_cast<std::size_t>(hopsPerBlock_)) return;
        const std::size_t blocks = hopsDone_ - static_cast<std::size_t>(hopsPerBlock_) + 1;
        const double inv = 1.0 / static_cast<double>(block_);
        double absSum = 0.0;
        std::size_t absN = 0;
        for (std::size_t j = 0; j < blocks; ++j) {
            double p = 0.0;
            for (int c = 0; c < nch_; ++c) {
                double e = 0.0;
                for (int h = 0; h < hopsPerBlock_; ++h)
                    e += hopEnergy_[(j + static_cast<std::size_t>(h)) * static_cast<std::size_t>(nch_) + static_cast<std::size_t>(c)];
                p += weights_[c] * e * inv;
            }
            blockPower_[j] = p;
            if (detail::toLufs(p) > kAbsGateLufs) { absSum += p; ++absN; }
        }
        if (absN == 0) return;
        const double relGate = detail::toLufs(absSum / static_cast<double>(absN)) + kRelGateLu;
        double sum = 0.0;
        std::size_t cnt = 0;
        for (std::size_t j = 0; j < blocks; ++j) {
            const double l = detail::toLufs(blockPower_[j]);
            if (l > kAbsGateLufs && l > relGate) { sum += blockPower_[j]; ++cnt; }
        }
        if (cnt == 0) return;
        result_ = detail::toLufs(sum / static_cast<double>(cnt));
    }

    double fs_ = 48000.0;
    int nch_ = 1;
    KWeighting k_{};
    long long hop_ = 4800, block_ = 19200;
    int hopsPerBlock_ = 4;
    std::size_t maxHops_ = 0;
    std::array<State, kMaxChannels> st_{};
    std::array<double, kMaxChannels> acc_{};
    std::array<double, kMaxChannels> weights_{};
    std::vector<double> hopEnergy_;   // [hop][channel]
    std::vector<double> blockPower_;  // scratch for gating
    bool open_ = false, done_ = false;
    long long windowLen_ = 0, windowPos_ = 0, hopFill_ = 0;
    std::size_t hopsDone_ = 0;
    double result_ = -std::numeric_limits<double>::infinity();
};

// Latched static trim for the Return path. trigger() opens one 3 to 5 s window
// on both meters; when it closes, trim = quantise(L_send - L_return) is latched.
// The applied gain is one constant: it changes only at that latch, never
// inside the window and never afterwards on its own.
class StaticTrim {
public:
    void prepare(double fs, int numChannels) {
        fs_ = fs;
        send_.prepare(fs, numChannels, kWindowMaxS);
        ret_.prepare(fs, numChannels, kWindowMaxS);
        nch_ = numChannels < 1 ? 1 : (numChannels > kMaxChannels ? kMaxChannels : numChannels);
    }

    void setChannelWeight(int ch, double g) { send_.setChannelWeight(ch, g); ret_.setChannelWeight(ch, g); }

    // Starts at the next processed sample. False if the length is outside 3 to 5 s.
    bool trigger(double lengthSeconds) {
        if (!(lengthSeconds >= kWindowMinS && lengthSeconds <= kWindowMaxS)) return false;
        const long long n = std::llround(lengthSeconds * fs_);
        return send_.beginWindow(n) && ret_.beginWindow(n);
    }

    // Meters Send and Return, writes Return * gain to out (may alias ret).
    // Never allocates.
    template <typename T>
    void process(const T* const* send, const T* const* ret, T* const* out, long long n) {
        long long i = 0;
        while (i < n) {
            // Run up to the window end so a latch lands on an exact sample.
            long long chunk = n - i;
            const bool wasOpen = send_.windowOpen();
            if (wasOpen) {
                const long long left = send_.samplesLeft();
                if (left < chunk) chunk = left;
            }
            const T* s[kMaxChannels];
            const T* r[kMaxChannels];
            for (int c = 0; c < nch_; ++c) { s[c] = send[c] + i; r[c] = ret[c] + i; }
            send_.process(s, chunk);
            ret_.process(r, chunk);
            const T g = static_cast<T>(gain_);
            for (int c = 0; c < nch_; ++c)
                for (long long k = 0; k < chunk; ++k) out[c][i + k] = ret[c][i + k] * g;
            i += chunk;
            if (wasOpen && send_.windowDone() && ret_.windowDone()) latchFromMeters();
        }
    }

    double trimDb() const { return trimDb_; }
    double gain() const { return gain_; }
    bool lastWindowValid() const { return lastValid_; }
    double lastSendLufs() const { return send_.result(); }
    double lastReturnLufs() const { return ret_.result(); }
    long long latchCount() const { return latches_; }

private:
    void latchFromMeters() {
        const double ls = send_.result(), lr = ret_.result();
        lastValid_ = std::isfinite(ls) && std::isfinite(lr);
        if (lastValid_) {
            trimDb_ = quantizeTrimDb(ls - lr);
            gain_ = std::pow(10.0, trimDb_ / 20.0);
            ++latches_;
        }
    }

    double fs_ = 48000.0;
    int nch_ = 1;
    Meter send_, ret_;
    double trimDb_ = 0.0;
    double gain_ = 1.0;
    bool lastValid_ = false;
    long long latches_ = 0;
};

}  // namespace loudness
}  // namespace expose
