// test_verify.cpp -- EXPOSE v1 slice 13: standalone test for cpp/expose/Verify.h
//
//   test_verify <fixture_dir>
//
// <fixture_dir> comes from cpp/tests/gen_verify_fixtures.py (Python reference
// reference/expose_ref/verify.py). Prints one PASS/FAIL line per check with
// numbers, then RESULT pass/total.
//
// Checks:
//  * stimulus: C++ stepped sine (and its windows) and probe tone equal the
//    Python arrays within 1e-12;
//  * per chain (identity, tanh(2x), hard clip +-0.3, naive cubic): THD per
//    1 kHz step and fundamental within 0.01 dB of Python; foldback floor total
//    and peak within 0.5 dB, peak bin Hz exact; level at every predicted fold
//    bin within 0.5 dB and at the same Hz. Python values under -200 dB are the
//    numeric floor: C++ must also read under -200 dB there;
//  * thd3k: at 3 kHz / 48 kHz only harmonics 2..7 are in band;
//  * magnitudes: the measurements mean something (tanh THD over 1 %, naive
//    cubic 19.1 kHz floor over -60 dBFS, identity floor under -200 dBFS).
#include "../expose/Verify.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace V = expose::verify;

static int g_pass = 0, g_total = 0;
static void check(bool ok, const std::string& name, const std::string& detail) {
    ++g_total;
    if (ok) ++g_pass;
    std::printf("%s %-28s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

static std::map<std::string, std::vector<std::string>> loadManifest(const std::string& path) {
    std::map<std::string, std::vector<std::string>> m;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        std::istringstream is(line);
        std::string key, tok;
        is >> key;
        while (is >> tok) m[key].push_back(tok);
    }
    return m;
}
static double num(const std::string& s) { return std::strtod(s.c_str(), nullptr); }
static std::vector<double> loadBin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    std::vector<double> v(static_cast<std::size_t>(f.tellg()) / sizeof(double));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
    return v;
}

constexpr double kFloorDb = -200.0;
// |cpp - py| in dB, numeric-floor aware: returns 0 if both are under the floor, +inf if only one is.
static double dbErr(double cpp, double py) {
    const bool pf = !(py > kFloorDb), cf = !(cpp > kFloorDb);
    if (pf && cf) return 0.0;
    if (pf != cf) return INFINITY;
    return std::fabs(cpp - py);
}

static std::vector<double> runChain(const std::string& name, const std::vector<double>& x) {
    std::vector<double> y(x);
    for (double& v : y) {
        if (name == "tanh") v = std::tanh(2.0 * v);
        else if (name == "hardclip") v = std::min(0.3, std::max(-0.3, v));
        else if (name == "cubic") { const double c = std::min(1.0, std::max(-1.0, v)); v = 1.5 * c - 0.5 * c * c * c; }
    }
    return y;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_verify <fixture_dir>\n"); return 2; }
    const std::string dir = argv[1];
    auto M = loadManifest(dir + "/manifest.txt");
    if (M.empty()) { std::fprintf(stderr, "no manifest in %s\n", dir.c_str()); return 2; }
    char buf[512];

    {   // stimulus
        const auto st = V::steppedSine(48000, V::kThdFreqHz, {std::begin(V::kDefaultStepLevelsDbfs), std::end(V::kDefaultStepLevelsDbfs)});
        const auto py = loadBin(dir + "/stim_steps.bin");
        double err = py.size() == st.x.size() ? 0.0 : INFINITY;
        for (std::size_t i = 0; err < INFINITY && i < py.size(); ++i) err = std::max(err, std::fabs(py[i] - st.x[i]));
        std::string wins;
        for (const auto& w : st.windows) wins += (wins.empty() ? "" : " ") + std::to_string(w.first) + ":" + std::to_string(w.second);
        std::string pyw;
        for (const auto& t : M["stim.windows"]) pyw += (pyw.empty() ? "" : " ") + t;
        std::snprintf(buf, sizeof buf, "n=%zu max|d|=%.3g windows %s", st.x.size(), err, wins == pyw ? "equal" : "DIFFER");
        check(err < 1e-12 && wins == pyw, "stimulus.steps", buf);
        const auto pr = V::probeTone(44100, 19100.0, -1.0);
        const auto pp = loadBin(dir + "/stim_probe.bin");
        double e2 = pp.size() == pr.size() ? 0.0 : INFINITY;
        for (std::size_t i = 0; e2 < INFINITY && i < pp.size(); ++i) e2 = std::max(e2, std::fabs(pp[i] - pr[i]));
        std::snprintf(buf, sizeof buf, "n=%zu max|d|=%.3g", pr.size(), e2);
        check(e2 < 1e-12, "stimulus.probe", buf);
    }

    double tanhThdPctAtM1 = 0, cubicFloor191 = -INFINITY, identityFloor = INFINITY;
    for (const std::string chain : {"identity", "tanh", "hardclip", "cubic"}) {
        const V::Process proc = [&](const std::vector<double>& x) { return runChain(chain, x); };
        const auto rep = V::verifyReport(proc);
        // THD + fundamental per step
        double worstThd = 0, worstFund = 0, worstPct = 0;
        std::string ex;
        for (std::size_t i = 0; i < rep.thdSteps.size(); ++i) {
            const auto& t = M["thd." + chain + "." + std::to_string(i)];
            const auto& r = rep.thdSteps[i].result;
            const double e = dbErr(r.db, num(t[3]));
            worstThd = std::max(worstThd, e);
            worstFund = std::max(worstFund, dbErr(r.fundamentalDbfs, num(t[1])));
            if (num(t[3]) > kFloorDb) worstPct = std::max(worstPct, std::fabs(r.pct / num(t[2]) - 1.0));
            if (i == rep.thdSteps.size() - 1) {
                std::snprintf(buf, sizeof buf, " @-1dBFS cpp %.4f dB / %.4g %% py %s dB", r.db, r.pct, t[3].c_str());
                ex = buf;
                if (chain == "tanh") tanhThdPctAtM1 = r.pct;
            }
        }
        std::snprintf(buf, sizeof buf, "worst |dTHD| %.2e dB |dfund| %.2e dB rel pct %.1e;%s", worstThd, worstFund, worstPct, ex.c_str());
        check(worstThd <= 0.01 && worstFund <= 0.01 && worstPct <= 0.0012, "thd." + chain, buf);
        // foldback probes
        double wTot = 0, wPk = 0, wAl = 0;
        bool hzOk = true;
        int nAl = 0;
        std::string ex2;
        for (const auto& fb : rep.probes) {
            char key[96];
            std::snprintf(key, sizeof key, "fb.%s.%d.%d", chain.c_str(), fb.fs, static_cast<int>(fb.f0));
            const auto& t = M[key];
            wTot = std::max(wTot, dbErr(fb.floorTotalDbfs, num(t[1])));
            wPk = std::max(wPk, dbErr(fb.floorPeakDbfs, num(t[2])));
            if (num(t[2]) > kFloorDb && fb.floorPeakHz != num(t[3])) hzOk = false;
            for (const auto& a : fb.aliases) {
                const auto& at = M[std::string(key) + ".alias." + std::to_string(a.order)];
                if (at.size() < 2 || a.hz != num(at[0])) { hzOk = false; continue; }
                wAl = std::max(wAl, dbErr(a.dbfs, num(at[1])));
                ++nAl;
            }
            if (fb.fs == 44100 && fb.f0 == 19100.0) {
                std::snprintf(buf, sizeof buf, " [44.1k/19.1k cpp tot %.2f pk %.2f @%.0f Hz, py %.2f / %.2f @%s]",
                              fb.floorTotalDbfs, fb.floorPeakDbfs, fb.floorPeakHz, num(t[1]), num(t[2]), t[3].c_str());
                ex2 = buf;
                if (chain == "cubic") cubicFloor191 = fb.floorTotalDbfs;
                if (chain == "identity") identityFloor = fb.floorTotalDbfs;
            }
        }
        std::snprintf(buf, sizeof buf, "worst |dtotal| %.2e dB%s", wTot, ex2.c_str());
        check(wTot <= 0.5, "floor_total." + chain, buf);
        std::snprintf(buf, sizeof buf, "worst |dpeak| %.2e dB, peak Hz %s", wPk, hzOk ? "equal" : "DIFFER");
        check(wPk <= 0.5 && hzOk, "floor_peak." + chain, buf);
        std::snprintf(buf, sizeof buf, "%d fold bins, worst |dlevel| %.2e dB, Hz %s", nAl, wAl, hzOk ? "equal" : "DIFFER");
        check(nAl > 0 && wAl <= 0.5 && hzOk, "alias_bins." + chain, buf);
    }

    {   // in-band harmonic cut at 3 kHz
        const auto& t = M["thd3k"];
        const auto st = V::thdSweep([](const std::vector<double>& x) { return runChain("tanh", x); }, 48000, 3000.0, {-6.0});
        const auto& r = st[0].result;
        const int maxOrder = r.harmonicDb.empty() ? 0 : r.harmonicDb.back().first;
        std::snprintf(buf, sizeof buf, "orders %zu (max %d) py %s (max %s); THD cpp %.4f py %s dB",
                      r.harmonicDb.size(), maxOrder, t[2].c_str(), t[3].c_str(), r.db, t[1].c_str());
        check(static_cast<int>(r.harmonicDb.size()) == static_cast<int>(num(t[2])) && maxOrder == static_cast<int>(num(t[3])) &&
              dbErr(r.db, num(t[1])) <= 0.01, "thd3k.harmonic_cut", buf);
    }
    std::snprintf(buf, sizeof buf, "tanh THD@-1 %.2f %% (>1), cubic floor 19.1k@44.1k %.2f dBFS (>-60), identity floor %.1f dBFS (<-200)",
                  tanhThdPctAtM1, cubicFloor191, identityFloor);
    check(tanhThdPctAtM1 > 1.0 && cubicFloor191 > -60.0 && identityFloor < -200.0, "magnitudes", buf);

    std::printf("RESULT %d/%d\n", g_pass, g_total);
    return g_pass == g_total ? 0 : 1;
}
