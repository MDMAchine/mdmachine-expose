// test_frac_delay.cpp -- EXPOSE v1, slice 6 standalone test exe (no JUCE).
//
//   test_frac_delay --python <python.exe> --ref <repo>/reference --work <scratch dir>
//
// Synthetic loopback: seeded band-limited Gaussian noise (band edge 0.45 fs,
// like reference/expose_ref/fixtures.py) goes through expose::FracDelay at
// delays 0, 13.4, 37.0 and 511.75 samples. Each Send / Return pair is written as
// 32-bit PCM WAV and measured by the slice 1 MATCH reference
// (python -m expose_ref.match_cli), and the output is compared sample by sample
// with the Python ideal delay (cpp/tests/frac_delay_ref.py). Also checks
// integer delays are bit exact, block-size invariance, in-place processing
// and zero heap allocations inside process(). Prints a PASS/FAIL table, exit 0 / 1.
//
// Build: cl /std:c++17 /O2 /EHsc /W4 /I..\expose test_frac_delay.cpp

#include "FracDelay.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <vector>

#ifdef _WIN32
#define POPEN _popen
#define PCLOSE _pclose
#else
#define POPEN popen
#define PCLOSE pclose
#endif

// ---- heap allocation counter (proves process() never allocates) ----
static std::atomic<long> g_allocs{0};
void* operator new(std::size_t n)
{
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using expose::FracDelay;

// Stated tolerances.
constexpr double kDriftTol = 0.005;        // samples, MATCH delay vs requested + latency
constexpr double kGainTolDb = 0.01;        // dB, MATCH static gain
constexpr double kSincRefTolDb = -60.0;    // dB, sinc output vs Python ideal delay (error RMS / signal RMS)
// Lagrange (cheap mode) is maximally flat at DC and rolls off toward Nyquist, so on
// noise reaching 0.45 fs order 3 cannot meet the sinc bounds (numpy: order 31 still
// drifts 0.0065 samples). Stated cheap-mode bound, plus a sample-level check against
// an independent numpy Lagrange so the implementation itself has teeth.
constexpr double kLagDriftTol = 0.1;       // samples
constexpr double kLagGainTolDb = 2.5;      // dB
constexpr double kLagRefTolDb = -100.0;    // dB, vs numpy Lagrange of the same order

constexpr int kFs = 48000;
constexpr int kN = 168000;                 // 3.5 s, like the slice 12 fixtures
constexpr double kRms = 0.1;               // -20 dBFS: Gaussian peaks stay well under full scale (checked)
constexpr double kMaxDelay = 1024.0;
const double kDelays[] = {0.0, 13.4, 37.0, 511.75};

struct Row { std::string name; std::string value; bool pass; };
std::vector<Row> g_rows;

void check(const std::string& name, bool pass, const char* fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    g_rows.push_back({name, buf, pass});
}

// Band-limited noise: white Gaussian through a 4095-tap Kaiser windowed-sinc
// low-pass (cutoff 0.45 fs, beta 12, transition about +-0.002 fs, stopband about -120 dB).
std::vector<float> bandLimitedNoise(int n, uint64_t seed)
{
    const int L = 4095, half = L / 2;
    const double fc = 0.45, beta = 12.0, pi = 3.14159265358979323846;
    auto i0 = [](double x) { double s = 1, t = 1, q = 0.25 * x * x;
        for (int k = 1; k < 200; ++k) { t *= q / (double(k) * k); s += t; if (t < 1e-17 * s) break; } return s; };
    std::vector<double> h(L);
    for (int k = 0; k < L; ++k) {
        const double t = k - half, u = t / half;
        const double s = t == 0 ? 2 * fc : std::sin(2 * pi * fc * t) / (pi * t);
        h[k] = s * i0(beta * std::sqrt(std::max(0.0, 1 - u * u))) / i0(beta);
    }
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(1e-300, 1.0);
    std::vector<double> w(n + L);
    for (auto& v : w) {  // Box-Muller, implementation independent
        v = std::sqrt(-2 * std::log(uni(rng))) * std::cos(2 * pi * uni(rng));
    }
    std::vector<double> y(n);
    double ss = 0;
    for (int i = 0; i < n; ++i) {
        double a = 0;
        for (int k = 0; k < L; ++k) a += h[k] * w[i + L - 1 - k];
        y[i] = a; ss += a * a;
    }
    const double g = kRms / std::sqrt(ss / n);
    std::vector<float> out(n);
    for (int i = 0; i < n; ++i) out[i] = float(y[i] * g);
    return out;
}

bool writeWav32(const std::string& path, const std::vector<float>& x)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto u32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
    auto u16 = [&](uint16_t v) { std::fwrite(&v, 2, 1, f); };
    const uint32_t bytes = uint32_t(x.size() * 4);
    std::fwrite("RIFF", 1, 4, f); u32(36 + bytes); std::fwrite("WAVE", 1, 4, f);
    std::fwrite("fmt ", 1, 4, f); u32(16); u16(1); u16(1); u32(kFs); u32(kFs * 4); u16(4); u16(32);
    std::fwrite("data", 1, 4, f); u32(bytes);
    for (float v : x) {
        double s = std::round(double(v) * 2147483648.0);
        s = std::min(2147483647.0, std::max(-2147483648.0, s));
        int32_t i = int32_t(s);
        std::fwrite(&i, 4, 1, f);
    }
    std::fclose(f);
    return true;
}

std::string runCapture(const std::string& cmd)
{
    std::string out;
#ifdef _WIN32
    const std::string full = "\"" + cmd + "\"";  // cmd.exe /c strips one outer quote pair
#else
    const std::string full = cmd;
#endif
    FILE* p = POPEN(full.c_str(), "r");
    if (!p) return out;
    char buf[512];
    while (std::fgets(buf, sizeof buf, p)) out += buf;
    PCLOSE(p);
    return out;
}

bool jsonNum(const std::string& s, const char* key, double& v)
{
    const std::string k = std::string("\"") + key + "\":";
    const auto pos = s.find(k);
    if (pos == std::string::npos) return false;
    v = std::strtod(s.c_str() + pos + k.size(), nullptr);
    return true;
}

std::vector<float> runDelay(const std::vector<float>& x, FracDelay::Mode mode, double d, int block)
{
    FracDelay fd;
    fd.prepare(kMaxDelay);
    fd.setMode(mode);
    fd.setDelay(d);
    std::vector<float> y(x.size());
    for (std::size_t i = 0; i < x.size(); i += block) {
        const int n = int(std::min<std::size_t>(block, x.size() - i));
        fd.process(x.data() + i, y.data() + i, n);
    }
    return y;
}

std::string fmtD(double d) { char b[32]; std::snprintf(b, sizeof b, "%g", d); return b; }

}  // namespace

int main(int argc, char** argv)
{
    std::string py, ref, work;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--python")) py = argv[i + 1];
        else if (!std::strcmp(argv[i], "--ref")) ref = argv[i + 1];
        else if (!std::strcmp(argv[i], "--work")) work = argv[i + 1];
    }
    if (py.empty() || ref.empty() || work.empty()) {
        std::fprintf(stderr, "usage: test_frac_delay --python <exe> --ref <repo/reference> --work <dir>\n");
        return 2;
    }
    const std::string helper = ref + "/../cpp/tests/frac_delay_ref.py";
#ifdef _WIN32
    _putenv_s("PYTHONPATH", ref.c_str());
#else
    setenv("PYTHONPATH", ref.c_str(), 1);
#endif

    const std::vector<float> x = bandLimitedNoise(kN, 1215);
    const std::string sendWav = work + "/send.wav";
    if (!writeWav32(sendWav, x)) { std::fprintf(stderr, "cannot write %s\n", sendWav.c_str()); return 2; }

    float peak = 0.0f;
    for (float v : x) peak = std::max(peak, std::fabs(v));
    check("send peak below full scale (no clipping)", peak < 0.9f, "peak %.4f", peak);

    FracDelay probe;
    probe.prepare(kMaxDelay);
    const int L = probe.latencySamples();

    struct ModeSpec { FracDelay::Mode m; const char* name; double drift, gain; };
    const ModeSpec modes[] = {{FracDelay::Mode::Sinc, "sinc", kDriftTol, kGainTolDb},
                              {FracDelay::Mode::Lagrange, "lagrange3", kLagDriftTol, kLagGainTolDb}};

    for (const auto& ms : modes) {
        for (double d : kDelays) {
            const std::vector<float> y = runDelay(x, ms.m, d, 512);
            const std::string tag = std::string(ms.name) + " d=" + fmtD(d);
            const std::string retWav = work + "/ret_" + ms.name + "_" + fmtD(d) + ".wav";
            writeWav32(retWav, y);
            const double want = d + L;

            const std::string js = runCapture("\"" + py + "\" -m expose_ref.match_cli \"" + sendWav +
                                              "\" \"" + retWav + "\"");
            double md = NAN, mg = NAN, mp = 0;
            const bool ok = jsonNum(js, "delay_samples", md) && jsonNum(js, "gain_db", mg) &&
                            jsonNum(js, "polarity", mp);
            const double drift = md - want;
            check("MATCH drift " + tag, ok && std::fabs(drift) <= ms.drift && mp == 1,
                  "meas %.6f want %.2f drift %+.6f (tol %.3f)", md, want, drift, ms.drift);
            check("MATCH gain  " + tag, ok && std::fabs(mg) <= ms.gain,
                  "%+.6f dB (tol %.3f)", mg, ms.gain);

            if (std::floor(d) == d) {  // integer: must be an exact copy shifted by d + L
                const int s = int(d) + L;
                long bad = 0;
                for (int i = 0; i < kN; ++i) {
                    const float e = i >= s ? x[i - s] : 0.0f;
                    if (y[i] != e) ++bad;
                }
                check("bit-exact   " + tag, bad == 0, "%ld of %d samples differ", bad, kN);
            }
            {
                const bool sinc = ms.m == FracDelay::Mode::Sinc;
                const double tol = sinc ? kSincRefTolDb : kLagRefTolDb;
                const std::string rj = runCapture("\"" + py + "\" \"" + helper + "\" \"" + sendWav +
                                                  "\" \"" + retWav + "\" " + fmtD(want) +
                                                  (sinc ? "" : " --lagrange 3"));
                double edb = NAN, emax = NAN;
                const bool rok = jsonNum(rj, "err_db", edb) && jsonNum(rj, "max_abs", emax);
                check("vs Python   " + tag, rok && edb <= tol,
                      "err %.2f dB, max|e| %.2e (tol %.0f dB)", edb, emax, tol);
            }
        }
    }

    // block-size invariance and in-place processing (sinc, fractional)
    {
        const std::vector<float> whole = runDelay(x, FracDelay::Mode::Sinc, 13.4, kN);
        long bad = 0;
        for (int b : {1, 7, 64, 517}) {
            const auto y = runDelay(x, FracDelay::Mode::Sinc, 13.4, b);
            for (int i = 0; i < kN; ++i) bad += (y[i] != whole[i]);
        }
        check("block sizes 1/7/64/517 vs one block", bad == 0, "%ld samples differ", bad);

        FracDelay fd;
        fd.prepare(kMaxDelay);
        fd.setDelay(13.4);
        std::vector<float> io = x;
        for (int i = 0; i < kN; i += 256) fd.process(io.data() + i, io.data() + i, std::min(256, kN - i));
        long badIp = 0;
        for (int i = 0; i < kN; ++i) badIp += (io[i] != whole[i]);
        check("in-place == out-of-place", badIp == 0, "%ld samples differ", badIp);
    }

    // zero heap allocations inside process() and setDelay()/setMode()
    {
        FracDelay fd;
        fd.prepare(kMaxDelay);
        std::vector<float> out(512);
        const long before = g_allocs.load();
        for (int k = 0; k < 200; ++k) {
            fd.setMode(k & 1 ? FracDelay::Mode::Lagrange : FracDelay::Mode::Sinc);
            fd.setDelay(0.37 * k);
            fd.process(x.data() + 512 * k, out.data(), 512);
        }
        const long n = g_allocs.load() - before;
        check("allocations in process/setDelay/setMode", n == 0, "%ld", n);
    }

    int pass = 0;
    std::printf("\n%-44s %-6s %s\n", "check", "result", "numbers");
    for (const auto& r : g_rows) {
        std::printf("%-44s %-6s %s\n", r.name.c_str(), r.pass ? "PASS" : "FAIL", r.value.c_str());
        pass += r.pass;
    }
    std::printf("\n%d/%zu PASS (latency %d samples, sinc 2x%d taps, Lagrange order 3)\n",
                pass, g_rows.size(), L, L);
    return pass == int(g_rows.size()) ? 0 : 1;
}
