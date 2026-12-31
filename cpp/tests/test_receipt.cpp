// EXPOSE slice 15 (JSON half): Receipt.h against the Python receipt_json.
//
//   python cpp/tests/gen_receipt_fixtures.py --out fx
//   test_receipt fx
//
// Per case: the flattened C++ receipt must list the same leaf paths, in the
// same order, with the same JSON types as Python (keys identical), and every
// number must sit within the owning slice's tolerance (latency 0.01 samples,
// gain / response 0.01 dB, correlation 0.001, nonlinear residual 0.1 dB,
// THD 0.01 dB / 0.0012 %, foldback floor 0.5 dB; values at the numeric floor
// on both sides count as equal). Also writes <case>.cpp.json for a JSON parse.
#include "../expose/Receipt.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using expose::receipt::Json;

static int g_pass = 0, g_fail = 0;

static void check(bool ok, const std::string& name, const std::string& detail) {
    (ok ? g_pass : g_fail)++;
    std::printf("%-6s %-26s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

struct Leaf { std::string path, type, value; };

static void flatten(const Json& j, const std::string& path, std::vector<Leaf>& out) {
    switch (j.type) {
        case Json::Type::Obj:
            for (const auto& kv : j.obj) flatten(kv.second, path.empty() ? kv.first : path + "/" + kv.first, out);
            break;
        case Json::Type::Arr:
            if (j.arr.empty()) out.push_back({path, "a", "[]"});
            for (std::size_t k = 0; k < j.arr.size(); ++k) flatten(j.arr[k], path + "/" + std::to_string(k), out);
            break;
        case Json::Type::Null: out.push_back({path, "n", "null"}); break;
        case Json::Type::Int: out.push_back({path, "i", std::to_string(j.i)}); break;
        case Json::Type::Num: out.push_back({path, "f", expose::receipt::detail::formatDouble(j.d)}); break;
        case Json::Type::Str: out.push_back({path, "s", j.s}); break;
    }
}

static std::vector<double> loadBin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const std::streamsize bytes = f.tellg();
    std::vector<double> v(static_cast<std::size_t>(bytes) / sizeof(double));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(double)));
    return v;
}

static bool endsWith(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}
static bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// Tolerance and numeric floor for a leaf path (floor: both below it = equal).
static void toleranceFor(const std::string& p, double sr, double& tol, double& floorDb) {
    tol = 1e-9; floorDb = -1e300;
    if (has(p, "latency_samples")) tol = 0.01;
    else if (has(p, "latency_ms")) tol = 0.01 * 1000.0 / sr;
    else if (has(p, "gain_offset") || has(p, "ls_gain") || has(p, "/delta/") || has(p, "max_abs_delta")) tol = 0.01;
    else if (has(p, "correlation")) tol = 0.001;
    else if (has(p, "nonlinear_residual_rel")) { tol = 0.1; floorDb = -100.0; }
    else if (has(p, "nonlinear_residual")) { tol = 0.1; floorDb = -120.0; }
    else if (has(p, "thd_pct")) tol = 0.0012;
    else if (has(p, "thd_db")) tol = 0.01;
    else if (has(p, "floor_peak_frequency")) tol = 0.0;
    else if (has(p, "floor_") || has(p, "worst_")) { tol = 0.5; floorDb = -150.0; }
    else if (has(p, "duration")) tol = 1e-12;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_receipt <fixture dir>\n"); return 2; }
    const std::string dir = argv[1];
    std::ifstream mf(dir + "/manifest.txt");
    if (!mf) { std::fprintf(stderr, "no manifest in %s\n", dir.c_str()); return 2; }

    struct Case { std::string name, process; int ch = 0; long frames = 0; int sr = 0; std::vector<Leaf> py; };
    std::vector<Case> cases;
    std::string line;
    while (std::getline(mf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream is(line);
        std::string tag, name;
        is >> tag >> name;
        if (tag == "case") {
            Case c; c.name = name;
            is >> c.ch >> c.frames >> c.sr >> c.process;
            cases.push_back(c);
        } else if (tag == "leaf" && !cases.empty()) {
            Leaf l; is >> l.path >> l.type;
            std::getline(is, l.value);
            if (!l.value.empty() && l.value.front() == ' ') l.value.erase(0, 1);
            cases.back().py.push_back(l);
        }
    }
    if (cases.empty()) { std::fprintf(stderr, "manifest has no cases\n"); return 2; }

    const double trimGain = std::pow(10.0, 0.75 / 20.0);
    std::map<std::string, expose::verify::Process> procs = {
        {"trim", [trimGain](const std::vector<double>& x) { std::vector<double> y(x); for (double& v : y) v *= trimGain; return y; }},
        {"tanh", [](const std::vector<double>& x) { std::vector<double> y(x.size()); for (std::size_t i = 0; i < x.size(); ++i) y[i] = std::tanh(2.0 * x[i]) / 2.0; return y; }},
    };

    double tanhThdPct = 0.0, delayLat = 0.0;
    long long invertPol = 0;
    int lpNullDeltas = 0;
    std::string trimStatus, delayStatus;
    for (const Case& c : cases) {
        const std::vector<double> s = loadBin(dir + "/" + c.name + ".send.bin");
        const std::vector<double> r = loadBin(dir + "/" + c.name + ".ret.bin");
        const std::size_t n = static_cast<std::size_t>(c.frames);
        if (s.size() != n * c.ch || r.size() != n * c.ch) { check(false, "load." + c.name, "bin size mismatch"); continue; }
        std::vector<std::vector<double>> send(c.ch), ret(c.ch);
        for (int k = 0; k < c.ch; ++k) {
            send[k].assign(s.begin() + k * n, s.begin() + (k + 1) * n);
            ret[k].assign(r.begin() + k * n, r.begin() + (k + 1) * n);
        }
        const expose::verify::Process* proc = nullptr;
        auto it = procs.find(c.process);
        if (it != procs.end()) proc = &it->second;
        const Json rec = expose::receipt::receiptJson(send, ret, c.sr, "fixture " + c.name, proc);
        { std::ofstream jf(dir + "/" + c.name + ".cpp.json"); jf << expose::receipt::toJsonString(rec, 2) << "\n"; }
        std::vector<Leaf> cpp;
        flatten(rec, "", cpp);

        // keys + types
        bool keysOk = cpp.size() == c.py.size();
        std::string firstKeyDiff;
        for (std::size_t k = 0; keysOk && k < cpp.size(); ++k) {
            if (cpp[k].path != c.py[k].path) { keysOk = false; firstKeyDiff = cpp[k].path + " vs " + c.py[k].path; }
        }
        int typeDiffs = 0;
        std::string firstTypeDiff;
        double worstRatio = 0.0, worstDiff = 0.0;
        std::string worstPath;
        int numeric = 0;
        if (keysOk) {
            for (std::size_t k = 0; k < cpp.size(); ++k) {
                const Leaf &a = cpp[k], &b = c.py[k];
                double tol, floorDb;
                toleranceFor(a.path, c.sr, tol, floorDb);
                const bool aNum = a.type == "f" || a.type == "i", bNum = b.type == "f" || b.type == "i";
                if (a.type != b.type) {
                    // -inf (null) on one side vs a value at the numeric floor on the other
                    const bool floorPair = (a.type == "n" && bNum && std::stod(b.value) < floorDb) ||
                                           (b.type == "n" && aNum && std::stod(a.value) < floorDb);
                    if (!floorPair) { if (!typeDiffs++) firstTypeDiff = a.path + " " + a.type + "/" + b.type; }
                    continue;
                }
                if (a.type == "s" || a.type == "n" || a.type == "a") {
                    if (a.value != b.value) { if (!typeDiffs++) firstTypeDiff = a.path + " '" + a.value + "' vs '" + b.value + "'"; }
                    continue;
                }
                ++numeric;
                const double va = std::stod(a.value), vb = std::stod(b.value);
                if (va < floorDb && vb < floorDb) continue;
                if (has(a.path, "floor_peak_frequency")) {
                    // peak bin of a floor that sits at numeric noise is itself noise
                    const std::string pk = a.path.substr(0, a.path.size() - std::string("_frequency/value").size()) + "/value";
                    double pyPk = 0.0;
                    for (const Leaf& l : c.py) if (l.path == pk && l.type == "f") pyPk = std::stod(l.value);
                    if (pyPk < -150.0) continue;
                }
                const double d = std::fabs(va - vb);
                const double ratio = tol > 0 ? d / tol : (d > 0 ? 1e9 : 0.0);
                if (ratio > worstRatio || worstPath.empty()) { worstRatio = ratio; worstDiff = d; worstPath = a.path; }
            }
        }
        char buf[256];
        std::snprintf(buf, sizeof buf, "%zu leaves cpp / %zu py %s", cpp.size(), c.py.size(), firstKeyDiff.c_str());
        check(keysOk, "keys." + c.name, buf);
        std::snprintf(buf, sizeof buf, "%d mismatches %s", typeDiffs, firstTypeDiff.c_str());
        check(keysOk && typeDiffs == 0, "types+strings." + c.name, buf);
        std::snprintf(buf, sizeof buf, "%d numbers, worst %s diff %.3g (%.3g of tol)", numeric, worstPath.c_str(), worstDiff, worstRatio);
        check(keysOk && numeric > 0 && worstRatio <= 1.0, "numbers." + c.name, buf);

        for (const Leaf& l : cpp) {
            if (c.name == "tanh" && l.path == "verify/thd/thd_pct/value") tanhThdPct = std::stod(l.value);
            if (c.name == "delay" && l.path == "match/0/latency_samples/value") delayLat = std::stod(l.value);
            if (c.name == "invert" && l.path == "match/0/polarity/value") invertPol = std::stoll(l.value);
            if (c.name == "lp_stereo" && has(l.path, "residual/0/response_delta/delta/") && l.type == "n") ++lpNullDeltas;
            if (c.name == "trim" && l.path == "verify/status") trimStatus = l.value;
            if (c.name == "delay" && l.path == "verify/status") delayStatus = l.value;
        }
    }

    // serialiser: non-finite -> null, floats keep a decimal point, stamp present
    Json probe = Json::object();
    probe.add("a", expose::receipt::q(std::nan(""), "dB")).add("b", expose::receipt::q(-INFINITY, "dB"))
        .add("c", expose::receipt::q(1000.0, "Hz")).add("d", expose::receipt::qi(48000, "Hz"));
    const std::string txt = expose::receipt::toJsonString(probe, 0);
    const std::string want = "{\"a\": {\"value\": null, \"unit\": \"dB\"}, \"b\": {\"value\": null, \"unit\": \"dB\"}, "
                             "\"c\": {\"value\": 1000.0, \"unit\": \"Hz\"}, \"d\": {\"value\": 48000, \"unit\": \"Hz\"}}";
    check(txt == want, "serialise.null+float", txt);

    char buf[256];
    std::snprintf(buf, sizeof buf, "tanh THD %.3f %%, delay %.4f smp, invert pol %lld, lp null deltas %d, status %s/%s",
                  tanhThdPct, delayLat, invertPol, lpNullDeltas, trimStatus.c_str(), delayStatus.c_str());
    check(tanhThdPct > 1.0 && std::fabs(delayLat - 13.4) < 0.01 && invertPol == -1 && lpNullDeltas >= 1 &&
              trimStatus == "measured" && delayStatus == "not_measured",
          "magnitudes", buf);

    std::printf("\n%d/%d PASS\n", g_pass, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
