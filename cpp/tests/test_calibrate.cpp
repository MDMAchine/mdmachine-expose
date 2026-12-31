// Standalone test for cpp/expose/Calibrate.h (slice 7). No JUCE, no framework.
//
//   test_calibrate write-burst <out.wav> [fs]   write the burst (mono float32 WAV)
//   test_calibrate run <fixture_dir>             run every check, print a table
//
// <fixture_dir> comes from cpp/tests/gen_calibrate_fixtures.py: send.wav, one
// ret_<case>.wav per case and manifest.txt with the truth and the Python slice 1
// reference (expose_ref.match.estimate_alignment) for each case.
// Exit code 0 only when every check passes.
#include "../expose/Calibrate.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using expose::calibrate::CalibrateResult;
using expose::calibrate::makeBurst;
using expose::calibrate::solveLatency;

namespace {

constexpr double kFs = 48000.0;
constexpr double kTolSamples = 0.01;
constexpr std::size_t kPrePad = 1024;
constexpr std::size_t kPostPad = 2048;
constexpr double kNoiseRms = 1e-3;  // -60 dBFS RMS white noise

void put32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void put16(std::ofstream& f, uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); }

bool writeWavF32(const std::string& path, const std::vector<double>& x, uint32_t fs) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    const uint32_t data = static_cast<uint32_t>(x.size() * 4);
    f.write("RIFF", 4); put32(f, 36 + data); f.write("WAVE", 4);
    f.write("fmt ", 4); put32(f, 16); put16(f, 3); put16(f, 1); put32(f, fs);
    put32(f, fs * 4); put16(f, 4); put16(f, 32);
    f.write("data", 4); put32(f, data);
    for (double v : x) { float s = static_cast<float>(v); f.write(reinterpret_cast<const char*>(&s), 4); }
    return static_cast<bool>(f);
}

bool readWavF32(const std::string& path, std::vector<double>& out, uint32_t& fs) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char id[4]; uint32_t sz = 0;
    f.read(id, 4); f.read(reinterpret_cast<char*>(&sz), 4);
    if (std::memcmp(id, "RIFF", 4) != 0) return false;
    f.read(id, 4);
    if (std::memcmp(id, "WAVE", 4) != 0) return false;
    uint16_t fmt = 0, ch = 0, bits = 0;
    while (f.read(id, 4) && f.read(reinterpret_cast<char*>(&sz), 4)) {
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::vector<char> b(sz);
            f.read(b.data(), sz);
            std::memcpy(&fmt, &b[0], 2); std::memcpy(&ch, &b[2], 2);
            std::memcpy(&fs, &b[4], 4); std::memcpy(&bits, &b[14], 2);
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (fmt != 3 || ch != 1 || bits != 32) return false;
            out.resize(sz / 4);
            for (auto& v : out) { float s; f.read(reinterpret_cast<char*>(&s), 4); v = s; }
            return static_cast<bool>(f);
        } else {
            f.seekg(sz + (sz & 1), std::ios::cur);
        }
    }
    return false;
}

// Deterministic Gaussian noise: splitmix64 + Box-Muller (portable, unlike std::normal_distribution).
struct Noise {
    uint64_t s;
    explicit Noise(uint64_t seed) : s(seed) {}
    double u01() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        return (static_cast<double>(z >> 11) + 0.5) / 9007199254740992.0;
    }
    double gauss() {
        const double a = u01(), b = u01();
        return std::sqrt(-2.0 * std::log(a)) * std::cos(2.0 * expose::calibrate::kPi * b);
    }
};

int g_pass = 0, g_total = 0;

void check(bool ok, const char* name, const std::string& detail) {
    ++g_total;
    if (ok) ++g_pass;
    std::printf("%-4s %-34s %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}

std::string fmt(const char* f, double a, double b = 0, double c = 0, double d = 0) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b, c, d);
    return buf;
}

std::vector<double> paddedSend(const std::vector<double>& burst) {
    std::vector<double> s(kPrePad + burst.size() + kPostPad, 0.0);
    for (std::size_t i = 0; i < burst.size(); ++i) s[kPrePad + i] = burst[i];
    return s;
}

void burstChecks() {
    const auto b1 = makeBurst(kFs), b2 = makeBurst(kFs);
    check(b1.size() == 24000, "burst length 500 ms @48k", fmt("n=%.0f", static_cast<double>(b1.size())));
    check(b1 == b2, "burst bit-identical on repeat", "");
    double pk = 0, e = 0;
    for (double v : b1) { pk = std::max(pk, std::fabs(v)); e += v * v; }
    const double rmsDb = 20 * std::log10(std::sqrt(e / b1.size()));
    check(pk > 0.49 && pk <= 0.5 + 1e-12, "burst peak -6 dBFS, no clip", fmt("peak=%.6f rms=%.2f dBFS", pk, rmsDb));
    const auto b96 = makeBurst(96000.0);
    check(b96.size() == 48000, "burst length 500 ms @96k", fmt("n=%.0f", static_cast<double>(b96.size())));
}

void integerOffsetChecks() {
    const auto burst = makeBurst(kFs);
    const auto send = paddedSend(burst);
    const int delays[] = {0, 13, 256};
    uint64_t seed = 7;
    for (int d : delays)
        for (int pol : {1, -1})
            for (int noisy : {0, 1}) {
                std::vector<double> ret(send.size(), 0.0);
                for (std::size_t i = 0; i < burst.size(); ++i) ret[kPrePad + d + i] = pol * burst[i];
                if (noisy) { Noise nz(seed++); for (auto& v : ret) v += kNoiseRms * nz.gauss(); }
                const CalibrateResult r = solveLatency(send.data(), send.size(), ret.data(), ret.size());
                const double err = r.latencySamples - d;
                char name[64];
                std::snprintf(name, sizeof name, "int d=%d pol=%+d %s", d, pol, noisy ? "-60dB" : "clean");
                check(r.valid && std::fabs(err) <= kTolSamples && r.polarity == pol, name,
                      fmt("got=%.6f (int %.0f + frac %.6f) err=%+.2e", r.latencySamples, r.integerSamples, r.fraction, err) +
                          fmt(" pol=%+.0f corr=%.4f", r.polarity, r.correlation));
            }
}

void fixtureChecks(const std::string& dir) {
    std::vector<double> send; uint32_t fs = 0;
    if (!readWavF32(dir + "/send.wav", send, fs)) { check(false, "read send.wav", dir); return; }
    // The fixtures must have been built from this exact burst.
    const auto burst = makeBurst(fs);
    double maxDiff = 0;
    bool shape = send.size() == kPrePad + burst.size() + kPostPad;
    for (std::size_t i = 0; shape && i < send.size(); ++i) {
        const double want = (i >= kPrePad && i < kPrePad + burst.size()) ? static_cast<float>(burst[i - kPrePad]) : 0.0;
        maxDiff = std::max(maxDiff, std::fabs(send[i] - want));
    }
    check(shape && maxDiff == 0.0, "fixture send == C++ burst", fmt("fs=%.0f maxdiff=%.1e", fs, maxDiff));

    std::ifstream man(dir + "/manifest.txt");
    if (!man) { check(false, "read manifest.txt", dir); return; }
    std::string line;
    int cases = 0;
    while (std::getline(man, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        std::string name; double truth, pyD; int truthPol, pyPol;
        if (!(ss >> name >> truth >> truthPol >> pyD >> pyPol)) { check(false, "manifest line", line); continue; }
        std::vector<double> ret; uint32_t rfs = 0;
        if (!readWavF32(dir + "/ret_" + name + ".wav", ret, rfs) || rfs != fs) { check(false, name.c_str(), "read ret wav"); continue; }
        ++cases;
        const CalibrateResult r = solveLatency(send.data(), send.size(), ret.data(), ret.size());
        const double eT = r.latencySamples - truth, eP = r.latencySamples - pyD;
        const bool ok = r.valid && std::fabs(eT) <= kTolSamples && std::fabs(eP) <= kTolSamples &&
                        r.polarity == truthPol && pyPol == truthPol;
        check(ok, ("wav " + name).c_str(),
              fmt("truth=%.4f got=%.6f err=%+.2e vsPy=%+.2e", truth, r.latencySamples, eT, eP) +
                  fmt(" pol=%+.0f/%+.0f py=%.6f", r.polarity, truthPol, pyD));
    }
    check(cases >= 20, "fixture case count", fmt("cases=%.0f", cases));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "write-burst") == 0) {
        const double fs = argc >= 4 ? std::atof(argv[3]) : kFs;
        if (!writeWavF32(argv[2], makeBurst(fs), static_cast<uint32_t>(fs))) { std::fprintf(stderr, "write failed\n"); return 2; }
        return 0;
    }
    if (argc >= 3 && std::strcmp(argv[1], "run") == 0) {
        std::printf("tolerance %.2f samples vs truth and vs Python slice 1 reference\n", kTolSamples);
        burstChecks();
        integerOffsetChecks();
        fixtureChecks(argv[2]);
        std::printf("RESULT %d/%d %s\n", g_pass, g_total, g_pass == g_total ? "PASS" : "FAIL");
        return g_pass == g_total ? 0 : 1;
    }
    std::fprintf(stderr, "usage: test_calibrate write-burst <out.wav> [fs] | run <fixture_dir>\n");
    return 2;
}
