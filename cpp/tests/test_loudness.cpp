// Standalone test for cpp/expose/Loudness.h (slice 8). No JUCE, no framework.
//
//   test_loudness <fixture_dir>
//
// <fixture_dir> comes from cpp/tests/gen_loudness_fixtures.py (three seeded
// Send / Return pairs plus the Python reference loudness, trim and K-weighting
// coefficients). Every other signal is synthesised here.
// Build: cl /std:c++17 /O2 /EHsc /W4 test_loudness.cpp
// Exit code 0 only when every check passes; a PASS / FAIL table is printed.
#include "../expose/Loudness.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

using expose::loudness::kWeightingCoeffs;
using expose::loudness::Meter;
using expose::loudness::quantizeTrimDb;
using expose::loudness::StaticTrim;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTol3341 = 0.1;   // EBU Tech 3341 integrated loudness tolerance (LU)
constexpr double kTolPy = 0.01;    // C++ vs Python reference (LU)

int g_pass = 0, g_fail = 0;
void check(bool ok, const char* what, const char* detail) {
    std::printf("%-6s %-44s %s\n", ok ? "PASS" : "FAIL", what, detail);
    (ok ? g_pass : g_fail)++;
}

double dbToLin(double d) { return std::pow(10.0, d / 20.0); }

// Same synthesis as tests/test_loudness.py: each segment is a 1 kHz sine at a
// peak level in dBFS, n = round(seconds * fs), phase restarting at 0.
struct Segment { double seconds, dbfs; };

// Feed a sequence of segments (per channel level offsets) through a meter in
// 4096-sample chunks without storing the whole programme.
double measureProgramme(double fs, const std::vector<Segment>& segs, const std::vector<double>& chanDb,
                        const std::vector<double>& weights) {
    const int nch = static_cast<int>(chanDb.size());
    long long total = 0;
    for (const auto& s : segs) total += std::llround(s.seconds * fs);
    Meter m;
    m.prepare(fs, nch, static_cast<double>(total) / fs + 1.0);
    for (int c = 0; c < nch; ++c) m.setChannelWeight(c, weights[static_cast<std::size_t>(c)]);
    m.beginWindow(total);
    constexpr long long kChunk = 4096;
    std::vector<std::vector<double>> buf(static_cast<std::size_t>(nch), std::vector<double>(kChunk));
    std::vector<const double*> ptr(static_cast<std::size_t>(nch));
    for (const auto& s : segs) {
        const long long n = std::llround(s.seconds * fs);
        for (long long i0 = 0; i0 < n; i0 += kChunk) {
            const long long len = (n - i0 < kChunk) ? n - i0 : kChunk;
            for (int c = 0; c < nch; ++c) {
                const double a = dbToLin(s.dbfs + chanDb[static_cast<std::size_t>(c)]);
                for (long long k = 0; k < len; ++k)
                    buf[static_cast<std::size_t>(c)][static_cast<std::size_t>(k)] =
                        a * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i0 + k) / fs);
                ptr[static_cast<std::size_t>(c)] = buf[static_cast<std::size_t>(c)].data();
            }
            m.process(ptr.data(), len);
        }
    }
    return m.windowDone() ? m.result() : std::nan("");
}

void test3341() {
    char d[160];
    const std::vector<double> st{0.0, 0.0}, w2{1.0, 1.0};
    for (double fs : {44100.0, 48000.0, 96000.0}) {
        const double l = measureProgramme(fs, {{20.0, -23.0}}, st, w2);
        std::snprintf(d, sizeof d, "fs %.0f: %.4f LUFS (spec -23.0, err %.4f)", fs, l, l + 23.0);
        check(std::fabs(l + 23.0) <= kTol3341, "EBU 3341 case 1 stereo -23 dBFS", d);
    }
    {
        const double l = measureProgramme(48000.0, {{20.0, -33.0}}, st, w2);
        std::snprintf(d, sizeof d, "fs 48000: %.4f LUFS (spec -33.0, err %.4f)", l, l + 33.0);
        check(std::fabs(l + 33.0) <= kTol3341, "EBU 3341 case 2 stereo -33 dBFS", d);
    }
    for (double fs : {44100.0, 48000.0, 96000.0}) {
        const double l = measureProgramme(fs, {{10.0, -36.0}, {60.0, -23.0}, {10.0, -36.0}}, st, w2);
        std::snprintf(d, sizeof d, "fs %.0f: %.4f LUFS (spec -23.0, err %.4f)", fs, l, l + 23.0);
        check(std::fabs(l + 23.0) <= kTol3341, "EBU 3341 case 3 relative gate", d);
    }
    {
        const double l = measureProgramme(
            48000.0, {{10.0, -72.0}, {10.0, -36.0}, {60.0, -23.0}, {10.0, -36.0}, {10.0, -72.0}}, st, w2);
        std::snprintf(d, sizeof d, "fs 48000: %.4f LUFS (spec -23.0, err %.4f)", l, l + 23.0);
        check(std::fabs(l + 23.0) <= kTol3341, "EBU 3341 case 4 abs + rel gate", d);
    }
    {
        const double l = measureProgramme(48000.0, {{20.0, -26.0}, {20.1, -20.0}, {20.0, -26.0}}, st, w2);
        std::snprintf(d, sizeof d, "fs 48000: %.4f LUFS (spec -23.0, err %.4f)", l, l + 23.0);
        check(std::fabs(l + 23.0) <= kTol3341, "EBU 3341 case 5 mixed levels", d);
    }
    {
        // L, R, C at 0 / 0 / +4 dB and Ls, Rs at -2 dB relative to -28 dBFS.
        const double l = measureProgramme(48000.0, {{20.0, -28.0}}, {0.0, 0.0, 4.0, -2.0, -2.0},
                                          {1.0, 1.0, 1.0, 1.41, 1.41});
        std::snprintf(d, sizeof d, "fs 48000 5.0: %.4f LUFS (spec -23.0, err %.4f)", l, l + 23.0);
        check(std::fabs(l + 23.0) <= kTol3341, "EBU 3341 case 6 five channels", d);
    }
}

void testCoeffs(const std::string& dir) {
    char d[160];
    std::ifstream f(dir + "/coeffs.txt");
    if (!f) { check(false, "K-weighting coeffs vs Python", "missing coeffs.txt"); return; }
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        double fs; double v[10];
        is >> fs;
        for (double& x : v) is >> x;
        const auto k = kWeightingCoeffs(fs);
        const double c[10] = {k.shelf.b0, k.shelf.b1, k.shelf.b2, k.shelf.a1, k.shelf.a2,
                              k.hp.b0, k.hp.b1, k.hp.b2, k.hp.a1, k.hp.a2};
        double err = 0;
        for (int i = 0; i < 10; ++i) err = std::fmax(err, std::fabs(c[i] - v[i]));
        std::snprintf(d, sizeof d, "fs %.0f: max abs diff %.3e", fs, err);
        check(err < 1e-12, "K-weighting coeffs vs Python", d);
    }
}

bool readF64(const std::string& path, std::vector<double>& out, std::size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(count);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(double)));
    return static_cast<std::size_t>(f.gcount()) == count * sizeof(double);
}

void testFixtures(const std::string& dir) {
    char d[200];
    std::ifstream mf(dir + "/manifest.txt");
    if (!mf) { check(false, "C++ vs Python fixtures", "missing manifest.txt"); return; }
    std::string line;
    int pairs = 0;
    while (std::getline(mf, line)) {
        if (line.empty()) continue;
        std::istringstream is(line);
        std::string name, wts;
        double fs, pyS, pyR, pyTrim;
        int nch; long long n, w0, wl;
        is >> name >> fs >> nch >> n >> w0 >> wl >> wts >> pyS >> pyR >> pyTrim;
        std::vector<double> weights;
        {
            std::istringstream ws(wts);
            std::string t;
            while (std::getline(ws, t, ',')) weights.push_back(std::stod(t));
        }
        std::vector<double> send, ret;
        const std::size_t cnt = static_cast<std::size_t>(nch) * static_cast<std::size_t>(n);
        if (!readF64(dir + "/" + name + "_send.f64", send, cnt) || !readF64(dir + "/" + name + "_ret.f64", ret, cnt)) {
            check(false, name.c_str(), "read f64");
            continue;
        }
        ++pairs;
        std::vector<double> out(cnt, 0.0);
        std::vector<const double*> ps(static_cast<std::size_t>(nch)), pr(static_cast<std::size_t>(nch));
        std::vector<double*> po(static_cast<std::size_t>(nch));

        StaticTrim tr;
        tr.prepare(fs, nch);
        for (int c = 0; c < nch; ++c) tr.setChannelWeight(c, weights[static_cast<std::size_t>(c)]);
        // Odd host block size; the trigger lands inside a block on purpose.
        const long long kBlock = 1031;
        const double lenS = static_cast<double>(wl) / fs;
        long long pos = 0;
        bool triggered = false;
        const long long allocsBefore = g_allocs.load();
        while (pos < n) {
            long long len = n - pos < kBlock ? n - pos : kBlock;
            if (!triggered && pos < w0 && pos + len > w0) len = w0 - pos;  // split at the trigger sample
            if (!triggered && pos == w0) { tr.trigger(lenS); triggered = true; }
            for (int c = 0; c < nch; ++c) {
                const std::size_t off = static_cast<std::size_t>(c) * static_cast<std::size_t>(n) + static_cast<std::size_t>(pos);
                ps[static_cast<std::size_t>(c)] = send.data() + off;
                pr[static_cast<std::size_t>(c)] = ret.data() + off;
                po[static_cast<std::size_t>(c)] = out.data() + off;
            }
            tr.process(ps.data(), pr.data(), po.data(), len);
            pos += len;
        }
        const long long allocsDuring = g_allocs.load() - allocsBefore;
        // Applied gain sample by sample: before the latch exactly 1, after it
        // exactly the latched gain; the latch lands at w0 + wl.
        const double g = tr.gain();
        long long badBefore = 0, badAfter = 0;
        for (int c = 0; c < nch; ++c) {
            for (long long i = 0; i < n; ++i) {
                const std::size_t k = static_cast<std::size_t>(c) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i);
                const double expect = ret[k] * (i < w0 + wl ? 1.0 : g);
                if (out[k] != expect) (i < w0 + wl ? badBefore : badAfter)++;
            }
        }
        const double cS = tr.lastSendLufs(), cR = tr.lastReturnLufs();
        std::snprintf(d, sizeof d, "%s fs %.0f ch %d: C++ %.5f  Py %.5f  diff %.2e LU", name.c_str(), fs, nch, cS, pyS, cS - pyS);
        check(std::fabs(cS - pyS) <= kTolPy, "C++ vs Python L_send (window)", d);
        std::snprintf(d, sizeof d, "%s: C++ %.5f  Py %.5f  diff %.2e LU", name.c_str(), cR, pyR, cR - pyR);
        check(std::fabs(cR - pyR) <= kTolPy, "C++ vs Python L_return (window)", d);
        const double t = tr.trimDb();
        std::snprintf(d, sizeof d, "%s: C++ %+.2f dB  Py %+.2f dB  latches %lld", name.c_str(), t, pyTrim, tr.latchCount());
        check(std::fabs(t - pyTrim) < 0.005 && tr.latchCount() == 1, "C++ vs Python latched trim", d);
        const double cents = t * 100.0;
        std::snprintf(d, sizeof d, "%s: trim*100 = %.9f, gain %.12f vs 10^(t/20) %.12f", name.c_str(), cents, g,
                      std::pow(10.0, t / 20.0));
        check(std::fabs(cents - std::round(cents)) < 1e-9 && g == std::pow(10.0, t / 20.0), "trim quantised to 0.01 dB", d);
        std::snprintf(d, sizeof d, "%s: off-gain samples in window %lld, after latch %lld", name.c_str(), badBefore, badAfter);
        check(badBefore == 0 && badAfter == 0, "gain constant across window, exact latch", d);
        std::snprintf(d, sizeof d, "%s: %lld allocations in trigger+process", name.c_str(), allocsDuring);
        check(allocsDuring == 0, "no allocation in process", d);
    }
    std::snprintf(d, sizeof d, "%d pairs read", pairs);
    check(pairs == 3, "fixture pairs present", d);
}

// The trim must not ride: once latched it holds while the Return level moves,
// and a sub-gate window leaves it unchanged.
void testNoRiding() {
    char d[200];
    const double fs = 48000.0;
    const long long n = static_cast<long long>(14 * fs);
    std::vector<double> s(static_cast<std::size_t>(n)), r(static_cast<std::size_t>(n)), o(static_cast<std::size_t>(n));
    for (long long i = 0; i < n; ++i) {
        const double x = 0.1 * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / fs);
        s[static_cast<std::size_t>(i)] = x;
        // Return 3.37 dB low for the first 6 s, then 6 dB lower still.
        r[static_cast<std::size_t>(i)] = x * dbToLin(i < 6 * 48000 ? -3.37 : -9.37);
    }
    StaticTrim tr;
    tr.prepare(fs, 1);
    const double* ps = s.data(); const double* pr = r.data(); double* po = o.data();
    tr.trigger(4.0);
    tr.process(&ps, &pr, &po, n);
    long long changed = 0;
    for (long long i = static_cast<long long>(4 * fs); i < n; ++i)
        if (o[static_cast<std::size_t>(i)] != r[static_cast<std::size_t>(i)] * tr.gain()) ++changed;
    std::snprintf(d, sizeof d, "trim %+.2f dB (expect +3.37), off-gain samples after level drop %lld", tr.trimDb(), changed);
    check(std::fabs(tr.trimDb() - 3.37) < 0.005 && changed == 0 && tr.latchCount() == 1, "latched trim holds while Return moves", d);

    // Window edges: 2.99 s and 5.01 s refused, 3.0 and 5.0 accepted.
    StaticTrim e;
    e.prepare(fs, 1);
    const bool a = e.trigger(2.99), b = e.trigger(5.01), c3 = e.trigger(3.0), c5 = e.trigger(5.0);
    std::snprintf(d, sizeof d, "2.99 s %d, 5.01 s %d, 3.0 s %d, 5.0 s %d", a, b, c3, c5);
    check(!a && !b && c3 && c5, "window length limited to 3 to 5 s", d);

    // A window under the absolute gate (-75 dBFS Return) keeps the old trim.
    std::vector<double> q(static_cast<std::size_t>(5 * 48000));
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = dbToLin(-75.0) * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / fs);
    std::vector<double> oq(q.size());
    const double before = tr.trimDb();
    const double* pq = q.data(); double* poq = oq.data();
    tr.trigger(3.0);
    tr.process(&ps, &pq, &poq, static_cast<long long>(q.size()));
    std::snprintf(d, sizeof d, "valid %d, trim %+.2f -> %+.2f, latches %lld", tr.lastWindowValid(), before, tr.trimDb(), tr.latchCount());
    check(!tr.lastWindowValid() && tr.trimDb() == before && tr.latchCount() == 1, "sub-gate window keeps previous trim", d);
}

void testQuantize() {
    char d[200];
    struct Q { double in, out; };
    const Q qs[] = {{0.745, 0.75}, {-0.745, -0.75}, {0.744999, 0.74}, {1.005, 1.01}, {-2.675, -2.68}, {3.37, 3.37}, {0.004999, 0.0}};
    int bad = 0;
    std::string s;
    for (const auto& q : qs) {
        const double v = quantizeTrimDb(q.in);
        if (v != q.out) ++bad;
        char b[48];
        std::snprintf(b, sizeof b, "%g->%.2f ", q.in, v);
        s += b;
    }
    std::snprintf(d, sizeof d, "%s", s.c_str());
    check(bad == 0, "0.01 dB rounding = Python half-up", d);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_loudness <fixture_dir>\n"); return 2; }
    const std::string dir = argv[1];
    std::printf("%-6s %-44s %s\n", "RESULT", "CHECK", "NUMBERS");
    testCoeffs(dir);
    test3341();
    testFixtures(dir);
    testNoRiding();
    testQuantize();
    std::printf("\n%d / %d checks passed\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
