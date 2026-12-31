// Standalone test for cpp/expose/Residual.h (slice 11). No JUCE, no framework.
//
//   test_residual <fixture_dir>
//
// <fixture_dir> comes from cpp/tests/gen_residual_fixtures.py: per case
// <case>_send.f64 / <case>_ret.f64 (float64, channel-interleaved) and
// manifest.txt with the Python reference (expose_ref.residual.residual_report).
// Tolerances vs Python: 0.01 dB on gain / band / EQ values, 0.001 on
// correlation, 0.1 dB on the nonlinear residual, 0.01 samples on delay,
// polarity and the unmeasured-band (NaN) pattern exact. A Python residual
// below kFloorDbfs is numerical noise of a linear chain, so there the C++
// residual must also sit below the floor. A few closed-form truth checks ride
// along. Exit code 0 only when every check passes.
#include "../expose/Residual.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace res = expose::residual;

namespace {

constexpr double kTolDb = 0.01;
constexpr double kTolCorr = 0.001;
constexpr double kTolResidualDb = 0.1;
constexpr double kTolDelay = 0.01;
constexpr double kFloorDbfs = -120.0;

struct RefChannel {
    double delay = 0, polarity = 0, gain = 0, lsGain = 0, corr = 0, nl = 0, nlRel = 0;
    double band[res::kNumBands] = {};
};

struct Case {
    std::string name;
    int channels = 0;
    std::size_t n = 0;
    double fs = 0;
    std::vector<RefChannel> ref;
    bool hasStereo = false;
    double stereoSend = 0, stereoRet = 0;
};

int g_pass = 0, g_fail = 0;

void check(const std::string& what, bool ok, const std::string& detail) {
    std::printf("%-44s %-4s %s\n", what.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    (ok ? g_pass : g_fail)++;
}

std::string fmt(const char* f, double a, double b) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b);
    return buf;
}

double parseNum(const std::string& s) {
    if (s == "nan") return std::nan("");
    if (s == "inf") return INFINITY;
    if (s == "-inf") return -INFINITY;
    return std::stod(s);
}

bool readF64(const std::string& path, std::size_t count, std::vector<double>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(count);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(count * sizeof(double)));
    return static_cast<std::size_t>(f.gcount()) == count * sizeof(double);
}

std::vector<std::vector<double>> deinterleave(const std::vector<double>& v, int c, std::size_t n) {
    std::vector<std::vector<double>> out(static_cast<std::size_t>(c), std::vector<double>(n));
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < c; ++k) out[static_cast<std::size_t>(k)][i] = v[i * c + k];
    return out;
}

bool loadManifest(const std::string& dir, std::vector<Case>& cases) {
    std::ifstream f(dir + "/manifest.txt");
    if (!f) return false;
    std::map<std::string, std::size_t> idx;
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string tag, name;
        is >> tag >> name;
        if (tag == "case") {
            Case c;
            c.name = name;
            is >> c.channels >> c.n >> c.fs;
            idx[name] = cases.size();
            cases.push_back(c);
        } else if (tag == "ref") {
            int ch;
            is >> ch;
            std::vector<double> v;
            std::string tok;
            while (is >> tok) v.push_back(parseNum(tok));
            if (v.size() != 7 + res::kNumBands) return false;
            RefChannel r;
            r.delay = v[0]; r.polarity = v[1]; r.gain = v[2]; r.lsGain = v[3];
            r.corr = v[4]; r.nl = v[5]; r.nlRel = v[6];
            for (int b = 0; b < res::kNumBands; ++b) r.band[b] = v[7 + b];
            cases[idx.at(name)].ref.push_back(r);
        } else if (tag == "stereo") {
            std::string a, b;
            is >> a >> b;
            Case& c = cases[idx.at(name)];
            c.hasStereo = true;
            c.stereoSend = parseNum(a);
            c.stereoRet = parseNum(b);
        }
    }
    return !cases.empty();
}

void compareChannel(const std::string& tag, const res::ChannelResidual& got, const RefChannel& ref) {
    check(tag + " delay", std::fabs(got.delaySamples - ref.delay) <= kTolDelay,
          fmt("cpp %.6f py %.6f", got.delaySamples, ref.delay));
    check(tag + " polarity", got.polarity == static_cast<int>(ref.polarity),
          fmt("cpp %+.0f py %+.0f", got.polarity, ref.polarity));
    check(tag + " gain_db", std::fabs(got.gainDb - ref.gain) <= kTolDb,
          fmt("cpp %.6f py %.6f", got.gainDb, ref.gain));
    check(tag + " ls_gain_db", std::fabs(got.lsGainDb - ref.lsGain) <= kTolDb,
          fmt("cpp %.6f py %.6f", got.lsGainDb, ref.lsGain));

    bool pattern = true;
    double worstBand = 0.0, worstEq = 0.0;
    int measured = 0;
    for (int b = 0; b < res::kNumBands; ++b) {
        const bool pn = std::isnan(ref.band[b]), cn = std::isnan(got.bandDb[b]);
        if (pn != cn || cn != std::isnan(got.eqDb[b])) { pattern = false; continue; }
        if (pn) continue;
        ++measured;
        worstBand = std::max(worstBand, std::fabs(got.bandDb[b] - ref.band[b]));
        worstEq = std::max(worstEq, std::fabs(got.eqDb[b] - (ref.band[b] - ref.gain)));
    }
    check(tag + " band NaN pattern", pattern, fmt("measured %.0f of %.0f", measured, res::kNumBands));
    check(tag + " band_db worst", pattern && worstBand <= kTolDb, fmt("|d| %.3g dB tol %.3g", worstBand, kTolDb));
    check(tag + " eq_db worst", pattern && worstEq <= kTolDb, fmt("|d| %.3g dB tol %.3g", worstEq, kTolDb));
    check(tag + " correlation", std::fabs(got.correlation - ref.corr) <= kTolCorr,
          fmt("cpp %.7f py %.7f", got.correlation, ref.corr));

    if (ref.nl < kFloorDbfs) {
        check(tag + " nonlinear_dbfs (floor)", got.nonlinearDbfs < kFloorDbfs,
              fmt("cpp %.2f py %.2f dBFS", got.nonlinearDbfs, ref.nl));
        check(tag + " nonlinear_rel_db (floor)", got.nonlinearRelDb < kFloorDbfs + 20.0,
              fmt("cpp %.2f py %.2f dB", got.nonlinearRelDb, ref.nlRel));
    } else {
        check(tag + " nonlinear_dbfs", std::fabs(got.nonlinearDbfs - ref.nl) <= kTolResidualDb,
              fmt("cpp %.4f py %.4f dBFS", got.nonlinearDbfs, ref.nl));
        check(tag + " nonlinear_rel_db", std::fabs(got.nonlinearRelDb - ref.nlRel) <= kTolResidualDb,
              fmt("cpp %.4f py %.4f dB", got.nonlinearRelDb, ref.nlRel));
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_residual <fixture_dir>\n");
        return 2;
    }
    const std::string dir = argv[1];
    std::vector<Case> cases;
    if (!loadManifest(dir, cases)) {
        std::fprintf(stderr, "cannot read %s/manifest.txt\n", dir.c_str());
        return 2;
    }
    std::map<std::string, res::ResidualReport> reports;
    for (const Case& c : cases) {
        std::vector<double> s, r;
        const std::size_t count = c.n * static_cast<std::size_t>(c.channels);
        if (!readF64(dir + "/" + c.name + "_send.f64", count, s) || !readF64(dir + "/" + c.name + "_ret.f64", count, r)) {
            std::fprintf(stderr, "cannot read samples for %s\n", c.name.c_str());
            return 2;
        }
        res::ResidualReport rep;
        try {
            rep = res::analyse(deinterleave(s, c.channels, c.n), deinterleave(r, c.channels, c.n), c.fs);
        } catch (const std::exception& e) {
            check(c.name + " analyse", false, e.what());
            continue;
        }
        if (rep.channels.size() != c.ref.size()) {
            check(c.name + " channel count", false, fmt("cpp %.0f py %.0f", static_cast<double>(rep.channels.size()),
                                                        static_cast<double>(c.ref.size())));
            continue;
        }
        for (std::size_t k = 0; k < c.ref.size(); ++k)
            compareChannel(c.name + "[" + std::to_string(k) + "]", rep.channels[k], c.ref[k]);
        if (c.hasStereo) {
            check(c.name + " L/R corr send", rep.stereo && std::fabs(rep.stereoCorrelationSend - c.stereoSend) <= kTolCorr,
                  fmt("cpp %.7f py %.7f", rep.stereoCorrelationSend, c.stereoSend));
            check(c.name + " L/R corr return", rep.stereo && std::fabs(rep.stereoCorrelationReturn - c.stereoRet) <= kTolCorr,
                  fmt("cpp %.7f py %.7f", rep.stereoCorrelationReturn, c.stereoRet));
        }
        reports[c.name] = rep;
    }

    // Closed-form truth on the slice 12 chains.
    auto ch0 = [&](const char* nm) -> const res::ChannelResidual* {
        auto it = reports.find(nm);
        return it == reports.end() || it->second.channels.empty() ? nullptr : &it->second.channels[0];
    };
    if (const auto* t = ch0("trim"))
        check("truth trim gain = +0.75 dB", std::fabs(t->gainDb - 0.75) <= kTolDb, fmt("cpp %.6f truth %.2f", t->gainDb, 0.75));
    if (const auto* t = ch0("delay"))
        check("truth delay = 13.4 samples", std::fabs(t->delaySamples - 13.4) <= kTolDelay,
              fmt("cpp %.6f truth %.1f", t->delaySamples, 13.4));
    if (const auto* t = ch0("invert"))
        check("truth invert polarity -1, corr -1", t->polarity == -1 && std::fabs(t->correlation + 1.0) <= kTolCorr,
              fmt("pol %+.0f corr %.7f", t->polarity, t->correlation));
    if (const auto* t = ch0("tanh"))
        check("truth tanh residual above floor", t->nonlinearDbfs > -60.0 && t->nonlinearRelDb > -30.0,
              fmt("%.2f dBFS, %.2f dB rel", t->nonlinearDbfs, t->nonlinearRelDb));
    if (const auto* t = ch0("lowpass"))
        check("truth lowpass 8k/16k unmeasured", std::isnan(t->bandDb[8]) && std::isnan(t->bandDb[9]) &&
                                                     std::fabs(t->gainDb - 0.75) <= kTolDb,
              fmt("band8 %.3f gain %.6f", t->bandDb[8], t->gainDb));

    std::printf("\n%d/%d checks passed\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
