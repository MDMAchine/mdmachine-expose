// test_difference.cpp -- EXPOSE v1 slice 10: standalone test for cpp/expose/Difference.h
//
//   test_difference run <fixture_dir>
//
// <fixture_dir> comes from cpp/tests/gen_difference_fixtures.py (float64 .bin
// files + manifest.txt from the Python reference reference/expose_ref/diff.py).
// Prints one PASS/FAIL line per check with numbers, then RESULT pass/total.
//
// Checks:
//  * null: identical chains (0, 37 with polarity -1, 13.4 fractional) null
//    below -100 dBFS sample peak, on the raw delta and on the +24 dB monitor;
//  * trim: a +0.75 dB trim leaves a residual within 0.05 dB of Python diff.py
//    and of the analytic rms(Send) + 20 log10(g - 1), at 0 dB and +24 dB;
//  * brickwall: full-scale fixtures at +24 dB never exceed the ceiling
//    (-1, -6 and 0 dBFS) and do reach it;
//  * blocks: block sizes 1 / 64 / 517 give bit-identical output to one block;
//  * api: only 0 / +12 / +24 dB accepted, ceiling above 0 dBFS rejected.
#include "../expose/Difference.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using expose::Difference;
using expose::FracDelay;

namespace {

constexpr double kFs = 48000.0;
constexpr double kNullDbfs = -100.0;
constexpr double kTolDb = 0.05;

int g_pass = 0, g_total = 0;

void check(bool ok, const char* name, const std::string& detail)
{
    ++g_total;
    if (ok) ++g_pass;
    std::printf("%-4s %-40s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

template <typename... A>
std::string fmt(const char* f, A... a)
{
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a...);
    return buf;
}

double toDb(double v) { return v > 0.0 ? 20.0 * std::log10(v) : -300.0; }

double peakDb(const std::vector<double>& x, std::size_t b = 0, std::size_t e = 0)
{
    if (e == 0) e = x.size();
    double p = 0.0;
    for (std::size_t i = b; i < e; ++i) p = std::max(p, std::fabs(x[i]));
    return toDb(p);
}

double peakLin(const std::vector<double>& x)
{
    double p = 0.0;
    for (double v : x) p = std::max(p, std::fabs(v));
    return p;
}

double rmsDb(const std::vector<double>& x, std::size_t b, std::size_t e)
{
    double s = 0.0;
    for (std::size_t i = b; i < e; ++i) s += x[i] * x[i];
    return e > b ? toDb(std::sqrt(s / static_cast<double>(e - b))) : -300.0;
}

std::vector<double> noise(std::size_t n, double amp, unsigned seed)
{
    std::mt19937 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<double> x(n);
    for (auto& v : x) v = amp * nd(rng);
    return x;
}

struct Out {
    std::vector<double> monitor, delta;
};

// Runs Difference over the whole signal in blocks of `block` samples.
Out runDiff(const std::vector<double>& send, const std::vector<double>& ret, double delay, int pol,
            double inspectionDb, int block = 0, double ceilingDb = Difference::kDefaultCeilingDbfs)
{
    Difference d;
    d.prepare(kFs, 600.0);
    d.setAlignment(delay, pol);
    d.setInspectionGainDb(inspectionDb);
    d.setCeilingDbfs(ceilingDb);
    Out o;
    o.monitor.assign(send.size(), 0.0);
    o.delta.assign(send.size(), 0.0);
    const int n = static_cast<int>(send.size());
    if (block <= 0) block = n;
    for (int b = 0; b < n; b += block) {
        const int m = std::min(block, n - b);
        d.process(send.data() + b, ret.data() + b, o.monitor.data() + b, m, o.delta.data() + b);
    }
    return o;
}

// ---------------------------------------------------------------- self-contained

void nullChecks()
{
    const std::size_t n = 48000;
    const auto send = noise(n, 0.25, 7);  // -12 dBFS RMS
    // 1) straight wire
    {
        const auto o0 = runDiff(send, send, 0.0, 1, 0.0);
        const auto o24 = runDiff(send, send, 0.0, 1, 24.0);
        const double p0 = peakDb(o0.delta), p24 = peakDb(o24.monitor);
        check(p0 < kNullDbfs && p24 < kNullDbfs, "null d=0 pol+1 (delta, +24 monitor)",
              fmt("peak %.1f / %.1f dBFS (limit %.0f)", p0, p24, kNullDbfs));
    }
    // 2) integer latency 37 with polarity flip
    {
        std::vector<double> ret(n, 0.0);
        for (std::size_t i = 37; i < n; ++i) ret[i] = -send[i - 37];
        const auto o0 = runDiff(send, ret, 37.0, -1, 0.0);
        const auto o24 = runDiff(send, ret, 37.0, -1, 24.0);
        const double p0 = peakDb(o0.delta), p24 = peakDb(o24.monitor);
        check(p0 < kNullDbfs && p24 < kNullDbfs, "null d=37 pol-1 (delta, +24 monitor)",
              fmt("peak %.1f / %.1f dBFS (limit %.0f)", p0, p24, kNullDbfs));
    }
    // 3) fractional 13.4: the chain is the same FracDelay, latency K removed.
    //    Removing K makes the test chain see K samples ahead, which no causal
    //    chain can; a 64-sample silent lead-in keeps it causal so the null is
    //    checked over the whole output, start-up included.
    {
        std::vector<double> lead(noise(n, 0.25, 7));
        std::fill(lead.begin(), lead.begin() + 64, 0.0);
        FracDelay fd;
        fd.prepare(64.0);
        fd.setDelay(13.4);
        std::vector<double> tmp(n + 64, 0.0), ret(n, 0.0);
        std::vector<double> src(lead);
        src.resize(n + 64, 0.0);
        fd.process(src.data(), tmp.data(), static_cast<int>(src.size()));
        const int K = fd.latencySamples();
        for (std::size_t i = 0; i < n; ++i) ret[i] = tmp[i + K];
        const auto o0 = runDiff(lead, ret, 13.4, 1, 0.0);
        const auto o24 = runDiff(lead, ret, 13.4, 1, 24.0);
        const double p0 = peakDb(o0.delta), p24 = peakDb(o24.monitor);
        check(p0 < kNullDbfs && p24 < kNullDbfs, "null d=13.4 pol+1 (delta, +24 monitor)",
              fmt("peak %.1f / %.1f dBFS (limit %.0f)", p0, p24, kNullDbfs));
    }
}

void brickwallChecks()
{
    const std::size_t n = 48000;
    std::vector<double> sine(n), neg(n);
    const double pi = 3.14159265358979323846;
    for (std::size_t i = 0; i < n; ++i) {
        sine[i] = std::sin(2.0 * pi * 1000.0 * static_cast<double>(i) / kFs);  // 0 dBFS peak
        neg[i] = -sine[i];
    }
    // delta = 2 x full scale (+6 dBFS), boosted +24 dB -> about +30 dBFS into the wall
    for (double ceil : {-1.0, -6.0, 0.0}) {
        const auto o = runDiff(sine, neg, 0.0, 1, 24.0, 0, ceil);
        const double c = Difference::dbToLin(ceil);
        const double p = peakLin(o.monitor);
        const double in = peakDb(o.delta) + 24.0;
        check(p <= c && p >= c * 0.999, fmt("brickwall sine +24 dB ceil %.0f", ceil).c_str(),
              fmt("in %.2f dBFS -> peak %.6f dBFS (ceiling %.1f, over by %.3g)", in, toDb(p), ceil,
                  p - c));
    }
    // full-scale uniform noise, polarity mismatch
    {
        std::mt19937 rng(3);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        std::vector<double> x(n), y(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = u(rng);
            y[i] = -x[i];
        }
        x[100] = 1.0;
        y[100] = -1.0;
        const auto o = runDiff(x, y, 0.0, 1, 24.0);
        const double c = Difference::dbToLin(-1.0);
        const double p = peakLin(o.monitor);
        check(p <= c && p >= c * 0.999, "brickwall FS noise +24 dB ceil -1",
              fmt("in %.2f dBFS -> peak %.6f dBFS (over by %.3g)", peakDb(o.delta) + 24.0, toDb(p),
                  p - c));
    }
}

void apiChecks()
{
    Difference d;
    d.prepare(kFs, 100.0);
    int rejected = 0, accepted = 0;
    for (double g : {0.0, 12.0, 24.0}) {
        try { d.setInspectionGainDb(g); ++accepted; } catch (const std::invalid_argument&) {}
    }
    for (double g : {6.0, -12.0, 18.0, 36.0, 12.0001}) {
        try { d.setInspectionGainDb(g); } catch (const std::invalid_argument&) { ++rejected; }
    }
    check(accepted == 3 && rejected == 5, "api inspection gain 0/12/24 only",
          fmt("accepted %d/3, rejected %d/5", accepted, rejected));
    bool ceilRejected = false;
    try { d.setCeilingDbfs(0.5); } catch (const std::invalid_argument&) { ceilRejected = true; }
    check(ceilRejected && d.latencySamples() == FracDelay::kDefaultHalfTaps,
          "api ceiling > 0 rejected, latency = K", fmt("rejected=%d latency=%d", ceilRejected ? 1 : 0, d.latencySamples()));
}

// ---------------------------------------------------------------- fixtures

bool readBin(const std::string& path, std::vector<double>& out)
{
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const auto sz = static_cast<std::size_t>(f.tellg());
    if (sz % sizeof(double)) return false;
    out.resize(sz / sizeof(double));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(sz));
    return static_cast<bool>(f);
}

void fixtureChecks(const std::string& dir)
{
    std::ifstream mf(dir + "/manifest.txt");
    if (!mf) { check(false, "read manifest.txt", dir); return; }
    std::map<std::string, std::string> kv;
    std::vector<std::vector<std::string>> cases;
    std::string line;
    while (std::getline(mf, line)) {
        std::istringstream ss(line);
        std::string k, v;
        ss >> k;
        if (k == "case") {
            std::vector<std::string> c(3);
            ss >> c[0] >> c[1] >> c[2];
            cases.push_back(c);
        } else if (ss >> v) {
            kv[k] = v;
        }
    }
    const double fs = std::atof(kv["fs"].c_str());
    const auto edge = static_cast<std::size_t>(std::atol(kv["edge"].c_str()));
    if (fs != kFs) { check(false, "fixture fs", fmt("fs=%.0f", fs)); return; }
    std::vector<double> send;
    if (!readBin(dir + "/send.bin", send)) { check(false, "read send.bin", dir); return; }
    const std::size_t n = send.size();
    const std::size_t K = FracDelay::kDefaultHalfTaps;
    const std::size_t b = edge, e = n - edge;

    for (const auto& c : cases) {
        const std::string name = c[0];
        const double d = std::atof(c[1].c_str());
        const int pol = std::atoi(c[2].c_str());
        std::vector<double> ret, pyDelta, pyMon;
        if (!readBin(dir + "/ret_" + name + ".bin", ret) || !readBin(dir + "/" + name + "_delta.bin", pyDelta) ||
            !readBin(dir + "/" + name + "_mon24.bin", pyMon)) {
            check(false, name.c_str(), "read fixture bins");
            continue;
        }
        const auto o0 = runDiff(send, ret, d, pol, 0.0);
        const auto o24 = runDiff(send, ret, d, pol, 24.0);
        // C++ output is K samples late: cpp[i + K] lines up with python[i].
        std::vector<double> cd(n, 0.0), cm(n, 0.0);
        for (std::size_t i = 0; i + K < n; ++i) {
            cd[i] = o0.delta[i + K];
            cm[i] = o24.monitor[i + K];
        }
        const double cppDb = rmsDb(cd, b, e);
        const double pyDb = std::atof(kv[name + ".py_delta_rms_dbfs"].c_str());
        const double anDb = std::atof(kv[name + ".analytic_delta_rms_dbfs"].c_str());
        const double sendDb = std::atof(kv["send_rms_dbfs"].c_str());
        check(std::fabs(cppDb - pyDb) <= kTolDb && std::fabs(cppDb - anDb) <= kTolDb,
              ("trim +0.75 dB residual " + name).c_str(),
              fmt("cpp %.4f py %.4f analytic %.4f dBFS (|cpp-py| %.5f dB, send %.2f)", cppDb, pyDb, anDb,
                  std::fabs(cppDb - pyDb), sendDb));
        const double cppM = rmsDb(cm, b, e);
        const double pyM = std::atof(kv[name + ".py_mon24_rms_dbfs"].c_str());
        const double cPk = peakLin(o24.monitor);
        const double ceil = Difference::dbToLin(Difference::kDefaultCeilingDbfs);
        check(std::fabs(cppM - pyM) <= kTolDb && cPk <= ceil, ("trim +24 dB monitor " + name).c_str(),
              fmt("cpp %.4f py %.4f dBFS rms (|d| %.5f), peak %.4f dBFS", cppM, pyM, std::fabs(cppM - pyM),
                  toDb(cPk)));
        double maxErr = 0.0, maxErrM = 0.0;
        for (std::size_t i = b; i < e; ++i) {
            maxErr = std::max(maxErr, std::fabs(cd[i] - pyDelta[i]));
            maxErrM = std::max(maxErrM, std::fabs(cm[i] - pyMon[i]));
        }
        // integer delays are exact copies in both models; fractional ones differ
        // by sinc vs phase-ramp interpolation, well under the residual itself
        const double lim = (d == std::floor(d)) ? 1e-9 : 1e-3;
        check(maxErr <= lim && maxErrM <= lim * 16.0, ("trim sample match vs py " + name).c_str(),
              fmt("max |cpp-py| delta %.2e (%.1f dBFS), mon24 %.2e (limit %.0e)", maxErr, toDb(maxErr), maxErrM, lim));
    }
    check(cases.size() >= 2, "fixture case count", fmt("cases=%d", static_cast<int>(cases.size())));

    // block sizes: limiter engaged (+24 dB) on the fractional trim fixture
    if (!cases.empty()) {
        const auto& c = cases.back();
        std::vector<double> ret;
        readBin(dir + "/ret_" + c[0] + ".bin", ret);
        const double d = std::atof(c[1].c_str());
        const int pol = std::atoi(c[2].c_str());
        const auto ref = runDiff(send, ret, d, pol, 24.0, 0);
        for (int blk : {1, 64, 517}) {
            const auto o = runDiff(send, ret, d, pol, 24.0, blk);
            double md = 0.0;
            for (std::size_t i = 0; i < n; ++i)
                md = std::max(md, std::max(std::fabs(o.monitor[i] - ref.monitor[i]), std::fabs(o.delta[i] - ref.delta[i])));
            check(md == 0.0, fmt("block size %d == one block (+24 dB)", blk).c_str(),
                  fmt("max diff %.1e over %d samples", md, static_cast<int>(n)));
        }
    }
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc >= 3 && std::strcmp(argv[1], "run") == 0) {
        nullChecks();
        brickwallChecks();
        apiChecks();
        fixtureChecks(argv[2]);
        std::printf("RESULT %d/%d %s\n", g_pass, g_total, g_pass == g_total ? "PASS" : "FAIL");
        return g_pass == g_total ? 0 : 1;
    }
    std::fprintf(stderr, "usage: test_difference run <fixture_dir>\n");
    return 2;
}
