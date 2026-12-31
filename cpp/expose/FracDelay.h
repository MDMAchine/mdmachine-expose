// FracDelay.h -- EXPOSE v1, slice 6: integer + fractional sample delay line.
//
// Plain C++17, header only, no framework dependency.
//
//   expose::FracDelay d;
//   d.prepare(maxDelaySamples);          // allocates; call off the audio thread
//   d.setMode(expose::FracDelay::Mode::Sinc);   // or Mode::Lagrange (cheap)
//   d.setDelay(13.4);                    // recomputes taps, never allocates
//   d.process(in, out, n);               // block based, in == out allowed, no allocation
//
// Total delay = setDelay() value + latencySamples(). A symmetric interpolator
// needs K samples of look-ahead to place a fractional tap, so the line always
// adds a fixed integer latency K (the sinc half-width) in BOTH modes. Report it
// to the host once and switching modes never moves the time alignment.
//
// Methods (textbook, published):
//  * Windowed sinc: h[j] = sinc(t_j) * kaiser(t_j), t_j = m_j - D_total, 2K taps
//    around the fractional point, Kaiser window with shape beta
//    (Laakso, Valimaki, Karjalainen, Laine, "Splitting the unit delay",
//    IEEE Signal Processing Magazine, 1996; Kaiser 1974), taps scaled to unit DC gain.
//  * Lagrange: order-N maximally flat FIR, N+1 taps centred on the fractional
//    point, h[j] = prod_{i != j} (D_total - m_i) / (m_j - m_i) (same paper, sec. 3).
//  * Integer delays bypass interpolation: one unit tap, bit-exact copy.
//  * The ring buffer is stored twice (x written at w and w + size) so every tap
//    read is one contiguous descending run without index masking.
//
// setDelay() swaps taps at once (no crossfade): EXPOSE latches the measured
// delay, it never rides it. Not thread safe: call setDelay/setMode from the
// thread that calls process, or between blocks under the host's own lock.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace expose {

class FracDelay {
public:
    enum class Mode { Sinc, Lagrange };

    static constexpr int kDefaultHalfTaps = 32;      // K: sinc taps per side
    static constexpr int kDefaultLagrangeOrder = 3;  // odd order, N + 1 taps
    static constexpr double kDefaultKaiserBeta = 8.0;

    // Allocates the ring buffer and tap storage. maxDelaySamples is the largest
    // value setDelay() will accept (excluding the fixed latency).
    void prepare(double maxDelaySamples,
                 int halfTaps = kDefaultHalfTaps,
                 int lagrangeOrder = kDefaultLagrangeOrder,
                 double kaiserBeta = kDefaultKaiserBeta)
    {
        if (!(maxDelaySamples >= 0.0) || halfTaps < 1 || lagrangeOrder < 1 ||
            (lagrangeOrder % 2) == 0 || lagrangeOrder > 2 * halfTaps - 1 || !(kaiserBeta >= 0.0))
            throw std::invalid_argument("FracDelay::prepare: bad parameters");
        halfTaps_ = halfTaps;
        lagrangeOrder_ = lagrangeOrder;
        beta_ = kaiserBeta;
        maxDelay_ = maxDelaySamples;
        const std::size_t need = static_cast<std::size_t>(std::ceil(maxDelaySamples)) +
                                 static_cast<std::size_t>(3 * halfTaps) + 2;
        size_ = 1;
        while (size_ < need) size_ <<= 1;
        buf_.assign(2 * size_, 0.0);
        taps_.assign(static_cast<std::size_t>(2 * halfTaps), 0.0);
        w_ = 0;
        prepared_ = true;
        computeTaps();
    }

    void reset()
    {
        std::fill(buf_.begin(), buf_.end(), 0.0);
        w_ = 0;
    }

    void setMode(Mode m)
    {
        mode_ = m;
        if (prepared_) computeTaps();
    }

    // Clamped to [0, maxDelaySamples]. Never allocates.
    void setDelay(double delaySamples)
    {
        if (!(delaySamples >= 0.0)) delaySamples = 0.0;  // also catches NaN
        delay_ = std::min(delaySamples, maxDelay_);
        if (prepared_) computeTaps();
    }

    Mode mode() const { return mode_; }
    double delay() const { return delay_; }
    int latencySamples() const { return halfTaps_; }
    double totalDelay() const { return delay_ + halfTaps_; }
    int numTaps() const { return numTaps_; }

    // Block process. in and out may alias. No allocation, no locks.
    template <typename T>
    void process(const T* in, T* out, int n)
    {
        const std::size_t mask = size_ - 1;
        const double* h = taps_.data();
        const int nt = numTaps_;
        for (int i = 0; i < n; ++i) {
            const double x = static_cast<double>(in[i]);
            buf_[w_] = x;
            buf_[w_ + size_] = x;
            // newest tap first: read index for tap j is w + size - off - j
            const double* r = buf_.data() + (w_ + size_ - off_);
            double acc = 0.0;
            for (int j = 0; j < nt; ++j) acc += h[j] * r[-j];
            out[i] = static_cast<T>(acc);
            w_ = (w_ + 1) & mask;
        }
    }

private:
    static double besselI0(double x)
    {
        // power series, converges fast for the beta range used here (< 20)
        double sum = 1.0, term = 1.0;
        const double q = 0.25 * x * x;
        for (int k = 1; k < 64; ++k) {
            term *= q / (static_cast<double>(k) * k);
            sum += term;
            if (term < 1e-17 * sum) break;
        }
        return sum;
    }

    void computeTaps()
    {
        const double total = delay_ + halfTaps_;
        const double dInt = std::floor(total);
        const double frac = total - dInt;
        const int iInt = static_cast<int>(dInt);
        std::fill(taps_.begin(), taps_.end(), 0.0);

        if (frac == 0.0) {  // integer: one unit tap, exact copy
            numTaps_ = 1;
            off_ = static_cast<std::size_t>(iInt);
            taps_[0] = 1.0;
            return;
        }

        if (mode_ == Mode::Sinc) {
            const int K = halfTaps_;
            numTaps_ = 2 * K;
            const int first = iInt - K + 1;            // smallest tap delay m_0
            off_ = static_cast<std::size_t>(first);
            const double pi = 3.14159265358979323846;
            const double i0b = besselI0(beta_);
            double sum = 0.0;
            for (int j = 0; j < numTaps_; ++j) {
                const double t = static_cast<double>(first + j) - total;  // in (-K, K)
                const double s = std::sin(pi * t) / (pi * t);
                const double u = t / K;
                const double win = besselI0(beta_ * std::sqrt(std::max(0.0, 1.0 - u * u))) / i0b;
                taps_[static_cast<std::size_t>(j)] = s * win;
                sum += taps_[static_cast<std::size_t>(j)];
            }
            for (int j = 0; j < numTaps_; ++j) taps_[static_cast<std::size_t>(j)] /= sum;
        } else {
            const int N = lagrangeOrder_;
            numTaps_ = N + 1;
            const int first = iInt - (N - 1) / 2;      // fractional point in the middle interval
            off_ = static_cast<std::size_t>(first);
            for (int j = 0; j <= N; ++j) {
                double c = 1.0;
                const double mj = static_cast<double>(first + j);
                for (int i = 0; i <= N; ++i) {
                    if (i == j) continue;
                    const double mi = static_cast<double>(first + i);
                    c *= (total - mi) / (mj - mi);
                }
                taps_[static_cast<std::size_t>(j)] = c;
            }
        }
    }

    std::vector<double> buf_;
    std::vector<double> taps_;
    std::size_t size_ = 0;
    std::size_t w_ = 0;
    std::size_t off_ = 0;
    int numTaps_ = 1;
    int halfTaps_ = kDefaultHalfTaps;
    int lagrangeOrder_ = kDefaultLagrangeOrder;
    double beta_ = kDefaultKaiserBeta;
    double maxDelay_ = 0.0;
    double delay_ = 0.0;
    Mode mode_ = Mode::Sinc;
    bool prepared_ = false;
};

}  // namespace expose
