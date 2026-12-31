// Standalone test for cpp/expose/Abx.h (slice 9). No JUCE, no framework.
//
//   test_abx <fixture_dir>
//
// <fixture_dir> comes from cpp/tests/gen_abx_fixtures.py (exact binomial
// p-values, seeded trial order and logs, crossfade outputs, all from
// reference/expose_ref/abx.py). Every other signal is synthesised here.
// Build: cl /std:c++17 /O2 /EHsc /W4 test_abx.cpp
// Exit code 0 only when every check passes; a PASS / FAIL table is printed.
#include "../expose/Abx.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <new>
#include <sstream>
#include <string>
#include <vector>

// ---- allocation counter (proves process() never allocates) -----------------
static std::atomic<long long> g_allocs{0};
void* operator new(std::size_t n) {
    ++g_allocs;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace expose::abx;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kFs = 48000.0;
constexpr double kPowerTolDb = 0.01;   // card: power constant within 0.01 dB
constexpr double kStepLimitDb = -90.0; // card: no step above -90 dBFS at the switch
constexpr double kPyTol = 1e-12;       // C++ vs numpy crossfade (CRT vs numpy cos / sin ulps)

int g_pass = 0, g_fail = 0;
void check(bool ok, const char* what, const std::string& detail) {
    std::printf("%-6s %-46s %s\n", ok ? "PASS" : "FAIL", what, detail.c_str());
    (ok ? g_pass : g_fail)++;
}

std::string fmt(const char* f, double a, double b = 0.0, double c = 0.0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

double toDb(double lin) { return 20.0 * std::log10(lin + 1e-300); }

std::vector<double> readF64(const std::string& path, long long n) {
    std::vector<double> v(static_cast<std::size_t>(n));
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "missing %s\n", path.c_str()); std::exit(2); }
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 8));
    if (f.gcount() != n * 8) { std::fprintf(stderr, "short %s\n", path.c_str()); std::exit(2); }
    return v;
}

// Run a streaming Crossfader from A, select B at sample `start`, in blocks of
// `block` samples (split at `start` so the request is sample accurate).
// Optional second request (back to A) at `start2` (>= 0), to exercise a request
// made mid-fade.
void runStream(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b,
               std::vector<std::vector<double>>& y, long long start, long long length, long long block,
               long long start2 = -1) {
    const int nch = static_cast<int>(a.size());
    const long long n = static_cast<long long>(a[0].size());
    Crossfader xf(length, Source::A);
    const double* pa[8];
    const double* pb[8];
    double* py[8];
    long long i = 0;
    while (i < n) {
        if (i == start) xf.select(Source::B);
        if (i == start2) xf.select(Source::A);
        long long end = std::min(n, i + block);
        if (i < start && end > start) end = start;
        if (start2 >= 0 && i < start2 && end > start2) end = start2;
        for (int c = 0; c < nch; ++c) {
            pa[c] = a[static_cast<std::size_t>(c)].data() + i;
            pb[c] = b[static_cast<std::size_t>(c)].data() + i;
            py[c] = y[static_cast<std::size_t>(c)].data() + i;
        }
        xf.process(pa, pb, py, nch, end - i);
        i = end;
    }
}

// ---------------------------------------------------------------- power
void checkPower() {
    // Gain law itself.
    double worst = 0.0;
    for (long long len : {2LL, 3LL, 64LL, 480LL, 2400LL, 48000LL}) {
        for (long long k = 0; k < len; ++k) {
            double go, gi;
            equalPowerGains(k, len, go, gi);
            worst = std::max(worst, std::fabs(10.0 * std::log10(go * go + gi * gi)));
        }
    }
    check(worst <= kPowerTolDb, "gain law g_out^2+g_in^2 = 1 (6 lengths)", fmt("worst %.3e dB (limit 0.01)", worst));

    // Signal power through the streaming fader: orthogonal stereo programmes
    // A = (sin, cos), B = (cos, -sin) at 1 kHz, each with total power 1 per
    // sample and A . B = 0 per sample, so output power per sample is exactly
    // g_out^2 + g_in^2; any dip / bump inside the fade shows directly.
    const long long n = 60000;
    std::vector<std::vector<double>> a(2, std::vector<double>(n)), b = a, y = a;
    for (long long i = 0; i < n; ++i) {
        const double w = 2.0 * kPi * 1000.0 * static_cast<double>(i) / kFs;
        a[0][i] = std::sin(w); a[1][i] = std::cos(w);
        b[0][i] = std::cos(w); b[1][i] = -std::sin(w);
    }
    double worstSig = 0.0, mid = 0.0;
    for (long long len : {64LL, 480LL, 4800LL, 48000LL}) {
        runStream(a, b, y, 1000, len, 517);
        for (long long i = 0; i < n; ++i) {
            const double p = y[0][i] * y[0][i] + y[1][i] * y[1][i];
            worstSig = std::max(worstSig, std::fabs(10.0 * std::log10(p)));
        }
        const long long m = 1000 + len / 2;
        mid = 10.0 * std::log10(y[0][m] * y[0][m] + y[1][m] * y[1][m]);
    }
    check(worstSig <= kPowerTolDb, "programme power through fade (stream, 4 lengths)",
          fmt("worst %.3e dB, mid-fade %.4f dB (limit 0.01)", worstSig, mid));
}

// ---------------------------------------------------------------- step
void checkStep() {
    // 0 dBFS 1 kHz tones, A = sin, B = cos. Switch at sample 12 + 48 m where A
    // is at +1 and B at 0: a hard switch there drops by a full 0 dBFS step.
    const long long n = 20000, start = 12 + 48 * 20;
    std::vector<std::vector<double>> a(1, std::vector<double>(n)), b = a, y = a;
    for (long long i = 0; i < n; ++i) {
        const double w = 2.0 * kPi * 1000.0 * static_cast<double>(i) / kFs;
        a[0][i] = std::sin(w);
        b[0][i] = std::cos(w);
    }
    const double hardStep = std::fabs(a[0][start] - b[0][start]);
    double worstStep = 0.0, worstGainJump = 0.0, worstGainRatio = 0.0;
    for (long long len : {64LL, 480LL, 2400LL}) {
        for (long long block : {1LL, 64LL, 517LL}) {
            // second request back to A lands mid-fade; it must wait for the end
            const long long start2 = start + len / 3;
            runStream(a, b, y, start, len, block, start2);
            const long long end1 = start + len, end2 = end1 + len;
            double step = 0.0;
            for (long long i = 0; i < n; ++i) {
                double held;  // exact source the output must equal outside the fades
                if (i <= start) held = a[0][i];                       // incl. first fade sample
                else if (i >= end1 - 1 && i <= end1) held = b[0][i];  // last of fade 1, first of fade 2
                else if (i >= end2 - 1) held = a[0][i];               // last of fade 2 onward
                else continue;
                step = std::max(step, std::fabs(y[0][i] - held));
            }
            worstStep = std::max(worstStep, step);
            // largest per-sample change of the gain pair vs the sin / cos bound
            for (long long k = 1; k < len; ++k) {
                double go0, gi0, go1, gi1;
                equalPowerGains(k - 1, len, go0, gi0);
                equalPowerGains(k, len, go1, gi1);
                const double jump = std::max(std::fabs(go1 - go0), std::fabs(gi1 - gi0));
                worstGainJump = std::max(worstGainJump, jump);
                worstGainRatio = std::max(worstGainRatio, jump / (kPi / (2.0 * static_cast<double>(len - 1))));
            }
        }
    }
    check(toDb(worstStep) <= kStepLimitDb, "no step at switch, 1 kHz 0 dBFS (3 len x 3 blk)",
          fmt("step %.1f dBFS (limit -90; hard switch %.1f dBFS)", toDb(worstStep), toDb(hardStep)));
    check(worstGainRatio <= 1.0 + 1e-9, "per-sample gain change <= pi/(2(N-1))",
          fmt("worst %.4e, ratio to bound %.6f", worstGainJump, worstGainRatio));
}

// ------------------------------------------------------- crossfade vs Python
void checkCrossfadeVsPython(const std::string& dir) {
    std::ifstream man(dir + "/xfade.txt");
    if (!man) { check(false, "crossfade fixtures", "missing xfade.txt"); return; }
    std::string name;
    long long n, start, len;
    int cases = 0;
    double worstOff = 0.0, worstStream = 0.0;
    while (man >> name >> n >> start >> len) {
        const auto a = readF64(dir + "/xf_" + name + "_a.f64", n);
        const auto b = readF64(dir + "/xf_" + name + "_b.f64", n);
        const auto ref = readF64(dir + "/xf_" + name + "_y.f64", n);
        std::vector<double> y(static_cast<std::size_t>(n));
        crossfade(a.data(), b.data(), y.data(), n, start, len);
        for (long long i = 0; i < n; ++i) worstOff = std::max(worstOff, std::fabs(y[i] - ref[i]));
        std::vector<std::vector<double>> A{a}, B{b}, Y{y};
        for (long long block : {1LL, 64LL, 517LL}) {
            runStream(A, B, Y, start, len, block);
            for (long long i = 0; i < n; ++i) worstStream = std::max(worstStream, std::fabs(Y[0][i] - ref[i]));
        }
        ++cases;
    }
    check(cases == 3 && worstOff <= kPyTol, "offline crossfade == Python (3 cases)",
          fmt("max |diff| %.3e (limit 1e-12), cases %.0f", worstOff, cases));
    check(cases == 3 && worstStream <= kPyTol, "streaming fader == Python (blk 1/64/517)",
          fmt("max |diff| %.3e (limit 1e-12)", worstStream));
}

// ----------------------------------------------------------------- p-values
void checkPValues(const std::string& dir) {
    std::ifstream f(dir + "/pvals.txt");
    if (!f) { check(false, "p-value fixtures", "missing pvals.txt"); return; }
    int n, k, rows = 0, ratBad = 0, bitBad = 0;
    unsigned long long num, den;
    std::string hex;
    double worstRel = 0.0;
    while (f >> n >> k >> num >> den >> hex) {
        const double py = std::strtod(hex.c_str(), nullptr);
        const BinomialTail t = binomialPValueExact(k, n);
        // C++ tail / 2^n == num / den  <=>  tail * den == num * 2^n (fits: n <= 30)
        if (t.numerator * den != num * (1ULL << n)) ++ratBad;
        const double c = binomialPValue(k, n);
        if (std::memcmp(&c, &py, sizeof c) != 0) ++bitBad;
        worstRel = std::max(worstRel, std::fabs(c - py) / py);
        ++rows;
    }
    check(rows == 495 && ratBad == 0, "exact p rational == Python, n=1..30 all k",
          fmt("%.0f rows, %.0f rational mismatches", rows, ratBad));
    check(rows == 495 && bitBad == 0, "p-value double bit-equal to Python",
          fmt("%.0f bit mismatches, worst rel %.3e", bitBad, worstRel));
    // spot values and range edges
    const bool spot = binomialPValueExact(0, 63).numerator == (1ULL << 63) &&
                      binomialPValueExact(63, 63).numerator == 1ULL &&
                      binomialPValue(12, 16) == 2517.0 / 65536.0 &&
                      // n = 64 log-space fallback vs Python exact rational
                      std::fabs(binomialPValue(30, 64) / 0.7338456119860789 - 1.0) < 1e-12 &&
                      std::fabs(binomialPValue(40, 64) / 0.029970594783499616 - 1.0) < 1e-12;
    check(spot, "p edges (n=63 exact, 12/16, n=64 fallback 1e-12)",
          fmt("p(30,64) rel err %.2e, p(40,64) rel err %.2e",
              std::fabs(binomialPValue(30, 64) / 0.7338456119860789 - 1.0),
              std::fabs(binomialPValue(40, 64) / 0.029970594783499616 - 1.0)));
}

// ---------------------------------------------------------------- trials
void checkTrials(const std::string& dir) {
    std::ifstream f(dir + "/order.txt");
    if (!f) { check(false, "trial order fixtures", "missing order.txt"); return; }
    std::string seedStr, xs;
    int seeds = 0, bad = 0, firstBadSeed = -1;
    while (f >> seedStr >> xs) {
        Session s(std::stoull(seedStr));
        std::string got;
        for (int i = 0; i < 1000; ++i) {
            got += sourceChar(s.newTrial());
            s.answer(Source::A);
        }
        if (got != xs) { ++bad; if (firstBadSeed < 0) firstBadSeed = seeds; }
        ++seeds;
    }
    check(seeds == 6 && bad == 0, "seeded X order == Python (6 seeds x 1000)",
          fmt("%.0f seeds, %.0f differ (first bad idx %.0f)", seeds, bad, firstBadSeed));

    std::ifstream g(dir + "/log.txt");
    std::string line;
    int rows = 0, logBad = 0;
    std::string curSeed;
    Session* s = nullptr;
    std::vector<Session> keep;
    keep.reserve(8);
    while (std::getline(g, line)) {
        std::istringstream ls(line);
        std::string seed, x, guess, pHex;
        int idx, corr, sofar;
        ls >> seed >> idx >> x >> guess >> corr >> sofar >> pHex;
        if (seed != curSeed) { keep.emplace_back(std::stoull(seed)); s = &keep.back(); curSeed = seed; }
        const Source sx = s->newTrial();
        const TrialEntry& e = s->answer(guess == "A" ? Source::A : Source::B);
        const double py = std::strtod(pHex.c_str(), nullptr);
        if (e.index != idx || sourceChar(sx) != x[0] || sourceChar(e.x) != x[0] || int(e.correct) != corr ||
            e.correctSoFar != sofar || std::memcmp(&e.pValue, &py, sizeof py) != 0)
            ++logBad;
        ++rows;
    }
    check(rows == 360 && logBad == 0, "trial log == Python (6 seeds x 60, p bitwise)",
          fmt("%.0f rows, %.0f differ", rows, logBad));

    // state guards
    Session t(7);
    bool guards = false;
    try { t.answer(Source::A); } catch (const std::logic_error&) { guards = true; }
    t.newTrial();
    bool g2 = false;
    try { t.newTrial(); } catch (const std::logic_error&) { g2 = true; }
    check(guards && g2, "trial state guards (answer w/o trial, double open)", guards && g2 ? "throws" : "no throw");
}

// ------------------------------------------------------------- allocation
void checkNoAlloc() {
    const long long n = 4096;
    std::vector<std::vector<float>> a(2, std::vector<float>(n, 0.25f)), b(2, std::vector<float>(n, -0.5f)),
        y(2, std::vector<float>(n));
    Crossfader xf(300, Source::A);
    const float* pa[2] = {a[0].data(), a[1].data()};
    const float* pb[2] = {b[0].data(), b[1].data()};
    float* py[2] = {y[0].data(), y[1].data()};
    const long long before = g_allocs.load();
    for (int rep = 0; rep < 50; ++rep) {
        xf.select(rep % 2 ? Source::A : Source::B);
        xf.process(pa, pb, py, 2, 256);
        xf.select(rep % 3 ? Source::B : Source::A);   // mid-fade request
        xf.process(pa, pb, py, 2, n);
    }
    const long long allocs = g_allocs.load() - before;
    check(allocs == 0, "0 allocations in select + process (float)", fmt("%.0f allocations", static_cast<double>(allocs)));

    bool threw = false;
    try { Crossfader bad(1); } catch (const std::invalid_argument&) { threw = true; }
    check(threw, "fade length < 2 rejected", threw ? "throws" : "no throw");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: test_abx <fixture_dir>\n");
        return 2;
    }
    const std::string dir = argv[1];
    checkPower();
    checkStep();
    checkCrossfadeVsPython(dir);
    checkPValues(dir);
    checkTrials(dir);
    checkNoAlloc();
    std::printf("\n%d/%d checks passed\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
