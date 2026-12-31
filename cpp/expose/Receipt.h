// EXPOSE slice 15, JSON half: Verification Receipt in C++.
//
// Header-only C++17 port of reference/expose_ref/receipt.py `receipt_json`.
// It measures nothing new; every figure comes from the header that owns it:
//
//   * latency / polarity per channel: residual::detail::estimateAlignment
//     (the C++ port of match.estimate_alignment, slice 1 / 11)
//   * gain offset, LS gain, octave response delta, correlation, nonlinear
//     residual: residual::analyse (slice 11)
//   * 1 kHz THD at -1 dBFS and the 16.5 / 19.1 kHz foldback floor at
//     44.1 / 48 kHz: verify::verifyReport (slice 13)
//
// VERIFY drives its own tones, so it needs the chain as a callable. A recorded
// Send / Return pair cannot be re-driven: with no process the receipt carries
// verify.status = "not_measured" and null THD / floor blocks.
//
// Every number is a {"value": v, "unit": u} pair; non-finite values become
// null (JSON has no NaN / infinity). Key names and order follow
// SCHEMA_VERSION 1.0 exactly as the Python reference emits them.
//
// Calibrate.h and Loudness.h are included so a plugin TU that pulls in the
// whole measurement set compiles them together with this header (no symbol
// collisions); the receipt numbers themselves come from Residual.h and
// Verify.h, as in the Python reference. Offline use only: allocates.
// The PNG card is out of scope here (C++ UI, slice 14 / 15 UI half).
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "Calibrate.h"
#include "Loudness.h"
#include "Residual.h"
#include "Verify.h"

namespace expose {
namespace receipt {

constexpr const char* kSchemaVersion = "1.0";
constexpr const char* kStamp = "MEASURED WITH MDMACHINE EXPOSE v1.0";
constexpr double kThdLevelDbfs = -1.0;
constexpr double kProbeLevelDbfs = -1.0;
constexpr long kDefaultMaxLag = 4800;

// Minimal ordered JSON value: objects keep insertion order like a Python dict.
struct Json {
    enum class Type { Null, Int, Num, Str, Arr, Obj };
    Type type = Type::Null;
    long long i = 0;
    double d = 0.0;
    std::string s;
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    static Json null() { return Json{}; }
    static Json integer(long long v) { Json j; j.type = Type::Int; j.i = v; return j; }
    // Non-finite doubles become null, like receipt.py _num.
    static Json number(double v) {
        if (!std::isfinite(v)) return Json{};
        Json j; j.type = Type::Num; j.d = v; return j;
    }
    static Json string(std::string v) { Json j; j.type = Type::Str; j.s = std::move(v); return j; }
    static Json array() { Json j; j.type = Type::Arr; return j; }
    static Json object() { Json j; j.type = Type::Obj; return j; }

    Json& add(const std::string& key, Json v) { obj.emplace_back(key, std::move(v)); return *this; }
    Json& push(Json v) { arr.push_back(std::move(v)); return *this; }
    const Json* get(const std::string& key) const {
        for (const auto& kv : obj) if (kv.first == key) return &kv.second;
        return nullptr;
    }
};

// One number with its unit.
inline Json q(double value, const char* unit) {
    return Json::object().add("value", Json::number(value)).add("unit", Json::string(unit));
}
inline Json qi(long long value, const char* unit) {
    return Json::object().add("value", Json::integer(value)).add("unit", Json::string(unit));
}
inline Json qnull(const char* unit) {
    return Json::object().add("value", Json::null()).add("unit", Json::string(unit));
}
inline Json qlist(const std::vector<double>& values, const char* unit) {
    Json a = Json::array();
    for (double v : values) a.push(Json::number(v));
    return Json::object().add("value", std::move(a)).add("unit", Json::string(unit));
}

namespace detail {

// Shortest round-trip text for a finite double, always carrying a '.' or an
// exponent so a reader sees a float (Python repr style: 1000.0, 1e-05).
inline std::string formatDouble(double v) {
    char buf[40];
    for (int prec = 15; prec <= 17; ++prec) {
        std::snprintf(buf, sizeof buf, "%.*g", prec, v);
        if (std::strtod(buf, nullptr) == v) break;
    }
    std::string out(buf);
    if (out.find_first_of(".eEn") == std::string::npos) out += ".0";
    return out;
}

inline void escape(const std::string& s, std::string& out) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char u[8];
                    std::snprintf(u, sizeof u, "\\u%04x", c);
                    out += u;
                } else {
                    out += static_cast<char>(c);  // UTF-8 passes through
                }
        }
    }
    out += '"';
}

inline void dump(const Json& j, std::string& out, int indent, int depth) {
    auto nl = [&](int d) {
        if (indent <= 0) return;
        out += '\n';
        out.append(static_cast<std::size_t>(indent * d), ' ');
    };
    switch (j.type) {
        case Json::Type::Null: out += "null"; break;
        case Json::Type::Int: out += std::to_string(j.i); break;
        case Json::Type::Num: out += formatDouble(j.d); break;
        case Json::Type::Str: escape(j.s, out); break;
        case Json::Type::Arr:
            if (j.arr.empty()) { out += "[]"; break; }
            out += '[';
            for (std::size_t k = 0; k < j.arr.size(); ++k) {
                if (k) out += indent > 0 ? "," : ", ";
                nl(depth + 1);
                dump(j.arr[k], out, indent, depth + 1);
            }
            nl(depth);
            out += ']';
            break;
        case Json::Type::Obj:
            if (j.obj.empty()) { out += "{}"; break; }
            out += '{';
            for (std::size_t k = 0; k < j.obj.size(); ++k) {
                if (k) out += indent > 0 ? "," : ", ";
                nl(depth + 1);
                escape(j.obj[k].first, out);
                out += ": ";
                dump(j.obj[k].second, out, indent, depth + 1);
            }
            nl(depth);
            out += '}';
            break;
    }
}

inline bool blank(const std::string& s) {
    for (char c : s)
        if (!(c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v')) return false;
    return true;
}

inline Json verifyBlock(const verify::Process* process) {
    Json v = Json::object();
    if (process == nullptr || !*process) {
        v.add("status", Json::string("not_measured")).add("thd", Json::null()).add("aliasing_floor", Json::null());
        return v;
    }
    const verify::VerifyReport rep = verify::verifyReport(*process, {kThdLevelDbfs}, kProbeLevelDbfs);
    if (rep.thdSteps.empty() || rep.probes.empty()) throw std::runtime_error("verifyReport returned no data");
    const verify::ThdStep& step = rep.thdSteps.front();
    double worstTotal = rep.probes.front().floorTotalDbfs, worstPeak = rep.probes.front().floorPeakDbfs;
    for (const auto& p : rep.probes) {
        if (p.floorTotalDbfs > worstTotal) worstTotal = p.floorTotalDbfs;
        if (p.floorPeakDbfs > worstPeak) worstPeak = p.floorPeakDbfs;
    }
    Json thd = Json::object();
    thd.add("input_level", q(step.inputDbfs, "dBFS"))
        .add("frequency", qi(static_cast<long long>(verify::kThdFreqHz), "Hz"))  // int, like THD_FREQ_HZ
        .add("sample_rate", qi(48000, "Hz"))
        .add("thd_pct", q(step.result.pct, "%"))
        .add("thd_db", q(step.result.db, "dB"));
    Json probes = Json::array();
    std::size_t k = 0;
    for (int fs : verify::kProbeRatesHz) {
        for (double f0 : verify::kProbeFreqsHz) {
            const verify::FoldbackResult& p = rep.probes.at(k++);
            probes.push(Json::object()
                            .add("sample_rate", qi(fs, "Hz"))
                            .add("frequency", qi(static_cast<long long>(f0), "Hz"))  // int, like PROBE_FREQS_HZ
                            .add("floor_total", q(p.floorTotalDbfs, "dBFS"))
                            .add("floor_peak", q(p.floorPeakDbfs, "dBFS"))
                            .add("floor_peak_frequency", q(p.floorPeakHz, "Hz")));
        }
    }
    Json alias = Json::object();
    alias.add("input_level", q(kProbeLevelDbfs, "dBFS"))
        .add("worst_total", q(worstTotal, "dBFS"))
        .add("worst_peak", q(worstPeak, "dBFS"))
        .add("probes", std::move(probes));
    v.add("status", Json::string("measured")).add("thd", std::move(thd)).add("aliasing_floor", std::move(alias));
    return v;
}

}  // namespace detail

// Serialise like json.dumps(obj, indent=indent); indent <= 0 gives one line.
inline std::string toJsonString(const Json& j, int indent = 2) {
    std::string out;
    detail::dump(j, out, indent, 0);
    return out;
}

// Verification Receipt. send / ret are per-channel sample vectors
// (send[c][n]); `process` (optional) is the chain as a callable for VERIFY.
inline Json receiptJson(const std::vector<std::vector<double>>& send,
                        const std::vector<std::vector<double>>& ret, int sampleRate,
                        const std::string& chainName, const verify::Process* process = nullptr,
                        long maxLag = kDefaultMaxLag) {
    if (chainName.empty() || detail::blank(chainName))
        throw std::invalid_argument("chain_name must be a non-empty string");
    if (sampleRate <= 0) throw std::invalid_argument("sample rate must be positive");
    if (send.empty() || send.size() != ret.size())
        throw std::invalid_argument("send / ret channel count mismatch");
    const std::size_t n = send.front().size();
    for (std::size_t c = 0; c < send.size(); ++c)
        if (send[c].size() != n || ret[c].size() != n)
            throw std::invalid_argument("send / ret shape mismatch");
    const std::size_t nch = send.size();
    const double sr = static_cast<double>(sampleRate);

    Json match = Json::array();
    for (std::size_t c = 0; c < nch; ++c) {
        const residual::detail::Alignment al = residual::detail::estimateAlignment(send[c], ret[c], maxLag);
        match.push(Json::object()
                       .add("channel", Json::integer(static_cast<long long>(c)))
                       .add("latency_samples", q(al.delaySamples, "samples"))
                       .add("latency_ms", q(1000.0 * al.delaySamples / sr, "ms"))
                       .add("polarity", qi(al.polarity, "sign")));
    }

    residual::Options opt;
    opt.maxLag = maxLag;
    const residual::ResidualReport rep = residual::analyse(send, ret, sr, opt);
    std::vector<double> centers(residual::kNumBands);
    for (int b = 0; b < residual::kNumBands; ++b) centers[static_cast<std::size_t>(b)] = residual::bandCenterHz(b);
    Json resid = Json::array();
    for (std::size_t c = 0; c < rep.channels.size(); ++c) {
        const residual::ChannelResidual& ch = rep.channels[c];
        std::vector<double> eq(ch.eqDb, ch.eqDb + residual::kNumBands);
        bool anyFinite = false;
        double maxAbs = 0.0;
        for (double e : eq) {
            if (!std::isfinite(e)) continue;
            anyFinite = true;
            if (std::fabs(e) > maxAbs) maxAbs = std::fabs(e);
        }
        Json rd = Json::object();
        rd.add("band_centers", qlist(centers, "Hz"))
            .add("delta", qlist(eq, "dB"))
            .add("max_abs_delta", anyFinite ? q(maxAbs, "dB") : qnull("dB"));
        resid.push(Json::object()
                       .add("channel", Json::integer(static_cast<long long>(c)))
                       .add("gain_offset", q(ch.gainDb, "dB"))
                       .add("ls_gain", q(ch.lsGainDb, "dB"))
                       .add("response_delta", std::move(rd))
                       .add("correlation", q(ch.correlation, "ratio"))
                       .add("nonlinear_residual", q(ch.nonlinearDbfs, "dBFS"))
                       .add("nonlinear_residual_rel", q(ch.nonlinearRelDb, "dB")));
    }

    Json signal = Json::object();
    signal.add("sample_rate", qi(sampleRate, "Hz"))
        .add("channels", qi(static_cast<long long>(nch), "count"))
        .add("frames", qi(static_cast<long long>(n), "samples"))
        .add("duration", q(static_cast<double>(n) / sr, "s"));

    Json r = Json::object();
    r.add("schema_version", Json::string(kSchemaVersion))
        .add("stamp", Json::string(kStamp))
        .add("chain_name", Json::string(chainName))
        .add("signal", std::move(signal))
        .add("match", std::move(match))
        .add("residual", std::move(resid))
        .add("verify", detail::verifyBlock(process));
    return r;
}

}  // namespace receipt
}  // namespace expose
