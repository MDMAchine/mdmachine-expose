// test_fixture_suite.cpp -- slice 12: C++ Phase 2 fixture suite end to end.
//
//   python cpp/tests/gen_fixture_suite_fixtures.py --out <dir>
//   cl /std:c++17 /O2 /EHsc /I cpp cpp/tests/test_fixture_suite.cpp
//   test_fixture_suite.exe <dir>
//
// 1. Fixtures.h fed numpy's exact normal draws reproduces the Python Send and
//    Return arrays to within 1e-9 (trim, 13.4 sample delay, invert, tanh).
// 2. Each C++-built fixture runs through Calibrate.h (latency + polarity),
//    Loudness.h (BS.1770 integrated, +0.75 dB trim read back), Difference.h
//    (delta RMS) and Residual.h (4-way residual), checked against the Python
//    reference numbers in manifest.txt and the closed-form chain values.
// 3. The portable seeded makeFixture() is bit-identical per seed and holds
//    the requested Send RMS.
// All four headers are included in one translation unit on purpose.
#include "expose/Calibrate.h"
#include "expose/Difference.h"
#include "expose/Fixtures.h"
#include "expose/Loudness.h"
#include "expose/Residual.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fx = expose::fixtures;

static int gPass = 0, gFail = 0;

static void check(bool ok, const std::string& what, double got, double want, double tol) {
    std::printf("%-4s %-34s got=% .12g want=% .12g tol=%.3g\n", ok ? "PASS" : "FAIL", what.c_str(), got, want, tol);
    (ok ? gPass : gFail)++;
}
static void near(const std::string& what, double got, double want, double tol) {
    check(std::isfinite(got) && std::fabs(got - want) <= tol, what, got, want, tol);
}
static void below(const std::string& what, double got, double ceiling) {
    check(got <= ceiling, what, got, ceiling, 0.0);
}

static std::vector<double> readF64(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    const std::streamsize bytes = f.tellg();
    std::vector<double> v(static_cast<std::size_t>(bytes) / sizeof(double));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
    return v;
}

static double maxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return INFINITY;
    double m = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]));
    return m;
}

static double rmsDbfs(const double* x, std::size_t n) {
    double ss = 0.0;
    for (std::size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const double r = std::sqrt(ss / static_cast<double>(n));
    return r > 0.0 ? 20.0 * std::log10(r) : -300.0;
}

static double lufs(const std::vector<double>& x, double fs) {
    expose::loudness::Meter m;
    m.prepare(fs, 1);
    m.beginWindow(static_cast<long long>(x.size()));
    for (std::size_t i = 0; i < x.size(); i += 4096) {
        const double* p = x.data() + i;
        const long long len = static_cast<long long>(std::min<std::size_t>(4096, x.size() - i));
        m.process(&p, len);
    }
    return m.windowDone() ? m.result() : std::nan("");
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_fixture_suite <fixture dir>\n"); return 2; }
    const std::string dir = argv[1];
    const int kEdge = 4800;

    std::map<std::string, std::map<std::string, double>> ref;
    std::map<std::string, std::size_t> nbOf;
    {
        std::ifstream mf(dir + "/manifest.txt");
        if (!mf) { std::fprintf(stderr, "no manifest.txt in %s\n", dir.c_str()); return 2; }
        std::string line;
        while (std::getline(mf, line)) {
            std::istringstream ss(line);
            std::string tag, name;
            ss >> tag >> name;
            if (tag == "fixture") { std::size_t n = 0, nb = 0; ss >> n >> nb; nbOf[name] = nb; }
            else if (tag == "ref") { std::string k; double v = 0; ss >> k >> v; ref[name][k] = v; }
        }
    }

    for (const auto& name : fx::fixtureNames()) {
        if (!nbOf.count(name)) { check(false, name + " in manifest", 0, 1, 0); continue; }
        auto& r = ref[name];
        const std::size_t nb = nbOf[name];
        const std::vector<double> normals = readF64(dir + "/" + name + "_normals.f64");
        const std::vector<double> re(normals.begin(), normals.begin() + static_cast<long>(nb));
        const std::vector<double> im(normals.begin() + static_cast<long>(nb), normals.end());
        const fx::Fixture f = fx::makeFixtureFromNormals(name, re, im);
        const double fs = f.fs;
        const std::size_t n = f.send.size();

        // 1. generator parity vs the Python arrays
        near(name + " send == python", maxAbsDiff(f.send, readF64(dir + "/" + name + "_send.f64")), 0.0, 1e-9);
        near(name + " ret == python", maxAbsDiff(f.ret, readF64(dir + "/" + name + "_ret.f64")), 0.0, 1e-9);

        // 2a. Calibrate.h: latency + polarity
        const auto cal = expose::calibrate::solveLatency(f.send.data(), n, f.ret.data(), n, 4800);
        near(name + " cal delay vs python", cal.latencySamples, r["cal_delay"], 0.02);
        near(name + " cal delay vs chain", cal.latencySamples, f.delaySamples, 0.02);
        near(name + " cal polarity", cal.polarity, r["cal_polarity"], 0.0);
        near(name + " cal polarity vs chain", cal.polarity, f.polarity, 0.0);

        // 2b. Loudness.h: integrated loudness, trim read back
        const double ls = lufs(f.send, fs), lr = lufs(f.ret, fs);
        near(name + " lufs send vs python", ls, r["lufs_send"], 0.01);
        near(name + " lufs ret vs python", lr, r["lufs_ret"], 0.01);
        if (name == "trim") near("trim lufs ret - send vs +0.75", lr - ls, fx::kTrimDb, 0.01);

        // 2c. Difference.h: delta RMS in the guarded window
        expose::Difference d;
        d.prepare(fs, 64.0);
        d.setAlignment(cal);
        std::vector<double> mon(n), delta(n);
        d.process(f.send.data(), f.ret.data(), mon.data(), static_cast<int>(n), delta.data());
        const std::size_t lat = static_cast<std::size_t>(d.latencySamples());
        const double drms = rmsDbfs(delta.data() + kEdge + lat, n - 2 * kEdge);
        if (r["delta_rms_dbfs"] > -60.0) near(name + " delta rms vs python", drms, r["delta_rms_dbfs"], 0.1);
        else below(name + " delta rms nulls", drms, -60.0);

        // 2d. Residual.h: 4-way residual, channel 0
        const auto rep = expose::residual::analyse({f.send}, {f.ret}, fs);
        const auto& ch = rep.channels[0];
        near(name + " res gain vs python", ch.gainDb, r["res_gain_db"], 0.01);
        near(name + " res ls gain vs python", ch.lsGainDb, r["res_ls_gain_db"], 0.01);
        near(name + " res corr vs python", ch.correlation, r["res_corr"], 1e-4);
        if (r["res_nl_rel_db"] > -100.0) near(name + " res nonlinear vs python", ch.nonlinearRelDb, r["res_nl_rel_db"], 0.1);
        else below(name + " res nonlinear nulls", ch.nonlinearRelDb, -80.0);
        if (name == "trim") near("trim res gain vs +0.75", ch.gainDb, fx::kTrimDb, 0.01);

        // 3. portable seeded generator: bit-identical per seed, exact RMS
        const fx::Fixture a = fx::makeFixture(name, 1215), b = fx::makeFixture(name, 1215), c = fx::makeFixture(name, 1216);
        const bool same = a.send.size() == b.send.size() && a.ret.size() == b.ret.size() &&
                          std::memcmp(a.send.data(), b.send.data(), a.send.size() * sizeof(double)) == 0 &&
                          std::memcmp(a.ret.data(), b.ret.data(), a.ret.size() * sizeof(double)) == 0;
        check(same && maxAbsDiff(a.send, c.send) > 0.01, name + " seeded bit-identical", same, 1, 0);
        near(name + " seeded send rms", rmsDbfs(a.send.data(), n), 20.0 * std::log10(fx::kDefaultRms), 1e-9);
    }
    std::printf("\nRESULT %d/%d PASS\n", gPass, gPass + gFail);
    return gFail == 0 ? 0 : 1;
}
