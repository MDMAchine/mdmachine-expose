// Slice 9: blind A / B / X switcher, header-only C++17 port of
// reference/expose_ref/abx.py. No JUCE, no allocation in Crossfader::process().
//
// Textbook math only (see abx.py for the references):
//  * Equal-power crossfade, sine / cosine law: over a fade of N samples with
//    theta_n = (pi / 2) * n / (N - 1), g_out = cos(theta_n), g_in = sin(theta_n),
//    so g_out^2 + g_in^2 = 1. End points are pinned to exactly 1 / 0 so the
//    fade joins the held signals with no step.
//  * ABX trial (fair coin per trial for the hidden X) with an exact one-sided
//    binomial p-value P(X >= k), X ~ Binomial(n, 1/2), in integer arithmetic.
//  * The trial coin uses the Mersenne Twister MT19937 (Matsumoto & Nishimura,
//    1998) seeded by its published init_by_array routine with the seed split
//    into 32-bit words, and a 53-bit double from two draws (a >> 5, b >> 6),
//    which is the layout Python's random.Random uses, so a seeded C++ session
//    gives the same hidden X order as the Python reference.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace expose {
namespace abx {

constexpr double kHalfPi = 3.14159265358979323846 / 2.0;

enum class Source : int { A = 0, B = 1 };

inline char sourceChar(Source s) { return s == Source::A ? 'A' : 'B'; }

// ------------------------------------------------------------------ crossfade

// Gains at fade sample n (0 <= n < length) for an equal-power fade of `length`
// samples; g_out runs 1 -> 0 and g_in 0 -> 1, both ends included and pinned.
inline void equalPowerGains(long long n, long long length, double& gOut, double& gIn) noexcept {
    if (n <= 0) { gOut = 1.0; gIn = 0.0; return; }
    if (n >= length - 1) { gOut = 0.0; gIn = 1.0; return; }
    // Same operation order as numpy: (pi / 2) * n, then / (length - 1).
    const double theta = (kHalfPi * static_cast<double>(n)) / static_cast<double>(length - 1);
    gOut = std::cos(theta);
    gIn = std::sin(theta);
}

// Offline switch from a to b, mono: a before `start`, the fade over
// [start, start + length), then b. Mirrors abx.crossfade().
inline void crossfade(const double* a, const double* b, double* y, long long numSamples, long long start,
                      long long length) {
    if (length < 2) throw std::invalid_argument("crossfade length must be at least 2 samples");
    if (start < 0 || start + length > numSamples)
        throw std::invalid_argument("fade [start, start + length) must lie inside the signal");
    for (long long i = 0; i < start; ++i) y[i] = a[i];
    for (long long k = 0; k < length; ++k) {
        double go, gi;
        equalPowerGains(k, length, go, gi);
        y[start + k] = go * a[start + k] + gi * b[start + k];
    }
    for (long long i = start + length; i < numSamples; ++i) y[i] = b[i];
}

// Streaming two-input switcher. select() requests a source; the fade starts on
// the next processed sample. A request made during a fade is held and starts
// when the running fade ends (the last request wins), so the gain is never cut.
// process() does no allocation and no locking.
class Crossfader {
public:
    explicit Crossfader(long long fadeLength = 480, Source initial = Source::A) {
        setLength(fadeLength);
        reset(initial);
    }

    // Length in samples (>= 2) of fades started after this call.
    void setLength(long long length) {
        if (length < 2) throw std::invalid_argument("crossfade length must be at least 2 samples");
        length_ = length;
    }
    long long length() const noexcept { return length_; }

    // Jump to `s` with no fade (stream start / transport reset only).
    void reset(Source s) noexcept {
        current_ = target_ = pending_ = s;
        fading_ = false;
        pos_ = 0;
    }

    void select(Source s) noexcept {
        pending_ = s;
        if (!fading_ && s != current_) startFade();
    }

    Source current() const noexcept { return current_; }   // source held (or being left)
    Source target() const noexcept { return target_; }     // source being faded to
    bool fading() const noexcept { return fading_; }

    // out[c][i] from a[c][i] / b[c][i]; any of out may alias a or b.
    template <typename T>
    void process(const T* const* a, const T* const* b, T* const* out, int numChannels,
                 long long numSamples) noexcept {
        for (long long i = 0; i < numSamples; ++i) {
            if (!fading_) {
                const T* const* src = (current_ == Source::A) ? a : b;
                for (int c = 0; c < numChannels; ++c) out[c][i] = src[c][i];
                continue;
            }
            double go, gi;
            equalPowerGains(pos_, fadeLen_, go, gi);
            const T* const* from = (current_ == Source::A) ? a : b;
            const T* const* to = (target_ == Source::A) ? a : b;
            for (int c = 0; c < numChannels; ++c)
                out[c][i] = static_cast<T>(go * static_cast<double>(from[c][i]) +
                                           gi * static_cast<double>(to[c][i]));
            if (++pos_ >= fadeLen_) {
                fading_ = false;
                current_ = target_;
                if (pending_ != current_) startFade();
            }
        }
    }

private:
    void startFade() noexcept {
        target_ = pending_;
        fadeLen_ = length_;
        pos_ = 0;
        fading_ = true;
    }

    long long length_ = 480;
    long long fadeLen_ = 480;
    long long pos_ = 0;
    bool fading_ = false;
    Source current_ = Source::A, target_ = Source::A, pending_ = Source::A;
};

// -------------------------------------------------------------------- p-value

// Exact P(X >= correct), X ~ Binomial(trials, 1/2), as numerator / 2^trials
// (not reduced). Exact for trials <= 63; uses a stack Pascal row, no allocation.
struct BinomialTail {
    std::uint64_t numerator = 0;
    int trials = 0;   // denominator is 2^trials
    double value() const noexcept {
        // numerator is exact in double up to 2^53; above that one rounding,
        // and the power-of-two scale is exact, so this is the correctly rounded
        // value of the rational (the same double Python's float(Fraction) gives).
        return std::ldexp(static_cast<double>(numerator), -trials);
    }
};

inline BinomialTail binomialPValueExact(int correct, int trials) {
    if (trials < 0 || correct < 0 || correct > trials)
        throw std::invalid_argument("need 0 <= correct <= trials");
    if (trials > 63) throw std::out_of_range("exact binomial tail limited to 63 trials");
    std::uint64_t row[64] = {1};
    for (int n = 1; n <= trials; ++n) {
        row[n] = 1;
        for (int i = n - 1; i >= 1; --i) row[i] += row[i - 1];
    }
    BinomialTail t;
    t.trials = trials;
    for (int i = correct; i <= trials; ++i) t.numerator += row[i];
    return t;
}

// Float view. Exact (correctly rounded) up to 63 trials; beyond that the terms
// are summed in log space (relative error around 1e-13), for long sessions only.
inline double binomialPValue(int correct, int trials) {
    if (trials <= 63) return binomialPValueExact(correct, trials).value();
    if (correct < 0 || correct > trials) throw std::invalid_argument("need 0 <= correct <= trials");
    const double ln2n = static_cast<double>(trials) * std::log(2.0);
    double sum = 0.0;
    for (int i = trials; i >= correct; --i)
        sum += std::exp(std::lgamma(trials + 1.0) - std::lgamma(i + 1.0) - std::lgamma(trials - i + 1.0) - ln2n);
    return sum > 1.0 ? 1.0 : sum;
}

// --------------------------------------------------------------------- PRNG

// MT19937 with init_by_array seeding and the 53-bit random() layout used by
// Python's random.Random(seed) for a non-negative integer seed.
class PyCompatMt {
public:
    explicit PyCompatMt(std::uint64_t seed) { seed64(seed); }

    void seed64(std::uint64_t seed) {
        std::uint32_t key[2];
        int keyLen = 1;
        key[0] = static_cast<std::uint32_t>(seed & 0xffffffffu);
        key[1] = static_cast<std::uint32_t>(seed >> 32);
        if (key[1] != 0) keyLen = 2;
        initByArray(key, keyLen);
    }

    std::uint32_t next32() noexcept {
        static constexpr std::uint32_t mag01[2] = {0x0u, 0x9908b0dfu};
        if (mti_ >= kN) {
            int kk = 0;
            for (; kk < kN - kM; ++kk) {
                const std::uint32_t y = (mt_[kk] & kUpper) | (mt_[kk + 1] & kLower);
                mt_[kk] = mt_[kk + kM] ^ (y >> 1) ^ mag01[y & 0x1u];
            }
            for (; kk < kN - 1; ++kk) {
                const std::uint32_t y = (mt_[kk] & kUpper) | (mt_[kk + 1] & kLower);
                mt_[kk] = mt_[kk + (kM - kN)] ^ (y >> 1) ^ mag01[y & 0x1u];
            }
            const std::uint32_t y = (mt_[kN - 1] & kUpper) | (mt_[0] & kLower);
            mt_[kN - 1] = mt_[kM - 1] ^ (y >> 1) ^ mag01[y & 0x1u];
            mti_ = 0;
        }
        std::uint32_t y = mt_[mti_++];
        y ^= (y >> 11);
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        y ^= (y >> 18);
        return y;
    }

    // Uniform double in [0, 1) with 53 random bits.
    double random() noexcept {
        const std::uint32_t a = next32() >> 5, b = next32() >> 6;
        return (static_cast<double>(a) * 67108864.0 + static_cast<double>(b)) * (1.0 / 9007199254740992.0);
    }

private:
    static constexpr int kN = 624, kM = 397;
    static constexpr std::uint32_t kUpper = 0x80000000u, kLower = 0x7fffffffu;

    void initGenrand(std::uint32_t s) noexcept {
        mt_[0] = s;
        for (mti_ = 1; mti_ < kN; ++mti_)
            mt_[mti_] = 1812433253u * (mt_[mti_ - 1] ^ (mt_[mti_ - 1] >> 30)) + static_cast<std::uint32_t>(mti_);
    }

    void initByArray(const std::uint32_t* key, int keyLen) noexcept {
        initGenrand(19650218u);
        int i = 1, j = 0;
        for (int k = (kN > keyLen ? kN : keyLen); k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1664525u)) + key[j] + static_cast<std::uint32_t>(j);
            ++i; ++j;
            if (i >= kN) { mt_[0] = mt_[kN - 1]; i = 1; }
            if (j >= keyLen) j = 0;
        }
        for (int k = kN - 1; k; --k) {
            mt_[i] = (mt_[i] ^ ((mt_[i - 1] ^ (mt_[i - 1] >> 30)) * 1566083941u)) - static_cast<std::uint32_t>(i);
            ++i;
            if (i >= kN) { mt_[0] = mt_[kN - 1]; i = 1; }
        }
        mt_[0] = 0x80000000u;
        mti_ = kN;
    }

    std::uint32_t mt_[kN];
    int mti_ = kN + 1;
};

// ---------------------------------------------------------------- trial log

struct TrialEntry {
    int index = 0;          // 1-based trial number
    Source x = Source::A;   // hidden assignment
    Source guess = Source::A;
    bool correct = false;
    int correctSoFar = 0;
    double pValue = 1.0;    // live p-value after this trial
};

// Trial counter and log with a live exact binomial p-value (message thread,
// not the audio thread). newTrial() draws the hidden X and returns it so the
// host can route audio; the UI must not show it. answer() closes the trial.
class Session {
public:
    explicit Session(std::uint64_t seed) : rng_(seed) {}

    Source newTrial() {
        if (open_) throw std::logic_error("previous trial has not been answered");
        x_ = (rng_.random() < 0.5) ? Source::A : Source::B;
        open_ = true;
        return x_;
    }

    const TrialEntry& answer(Source guess) {
        if (!open_) throw std::logic_error("no trial is open");
        TrialEntry e;
        e.index = static_cast<int>(log_.size()) + 1;
        e.x = x_;
        e.guess = guess;
        e.correct = (guess == x_);
        correct_ += e.correct ? 1 : 0;
        e.correctSoFar = correct_;
        e.pValue = binomialPValue(correct_, e.index);
        log_.push_back(e);
        open_ = false;
        return log_.back();
    }

    int trials() const noexcept { return static_cast<int>(log_.size()); }
    int correct() const noexcept { return correct_; }
    bool trialOpen() const noexcept { return open_; }
    double pValue() const { return binomialPValue(correct_, trials()); }
    const std::vector<TrialEntry>& log() const noexcept { return log_; }

private:
    PyCompatMt rng_;
    std::vector<TrialEntry> log_;
    Source x_ = Source::A;
    bool open_ = false;
    int correct_ = 0;
};

}  // namespace abx
}  // namespace expose
