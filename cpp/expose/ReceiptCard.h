// EXPOSE slice 15, card half: the dark PNG Verification Receipt card.
//
// Header-only C++17. Takes the slice 15 receipt JSON tree (Receipt.h
// receiptJson, schema_version 1.0) and draws it offscreen with the slice 14
// CPU vector UI (VectorUi.h): no GPU, no OS window, no font file.
//
// Rows (label column + value, all upper case, 5 x 7 vector glyphs):
//   VERIFICATION RECEIPT            title, accent
//   CHAIN       <chain name>
//   LATENCY     <samples> SMP <ms> MS          per channel, joined " / "
//   GAIN OFFSET <+dB> DB                       per channel
//   RESPONSE    MAX <dB> DB                    max |octave response delta|
//   THD         <pct>% <dB> DB AT <f> HZ       or NOT MEASURED
//   ALIASING    <dBFS> DBFS WORST FLOOR        or NOT MEASURED
//   MEASURED WITH MDMACHINE EXPOSE V1.0        the receipt stamp, accent
//
// A null JSON value (non-finite measurement) prints N-A. Characters outside
// the glyph set print as spaces, so cardLines() is exactly what is drawn.
// Text sits on whole pixels with an integer cell, so every lit glyph cell is
// fully covered: ink per row = litCells(text) * cell^2 pixels (tests use it).
// Allocates; message / UI thread or offline only, never the audio thread.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "Receipt.h"
#include "VectorUi.h"

namespace expose {
namespace receipt {
namespace card {

constexpr const char* kTitle = "VERIFICATION RECEIPT";
constexpr const char* kNotMeasured = "NOT MEASURED";
constexpr const char* kNa = "N-A";
constexpr int kLabelChars = 12;
constexpr int kMaxChainChars = 40;
constexpr int kMargin = 32;
constexpr int kMinWidth = 720;
constexpr int kTitleCell = 3;
constexpr int kRowCell = 2;
constexpr int kRowPitch = 28;

struct CardTheme {
    ui::Color bg{14, 15, 18, 255};
    ui::Color strip{255, 184, 0, 255};
    ui::Color title{255, 184, 0, 255};
    ui::Color rule{46, 50, 60, 255};
    ui::Color label{140, 148, 165, 255};
    ui::Color value{220, 224, 232, 255};
    ui::Color stamp{255, 184, 0, 255};
};

enum class Role { Title, Label, Value, Stamp };

struct CardText {
    std::string text;
    Role role;
    int x, y, cell;
};

struct CardLayout {
    int width = 0, height = 0;
    std::vector<std::string> lines;  // title, 6 rows (label padded + value), stamp
    std::vector<CardText> texts;     // every drawn string with its position
    int ruleTop = 0, ruleBottom = 0;
};

namespace detail {

inline const Json* at(const Json& j, const char* key) {
    return j.type == Json::Type::Obj ? j.get(key) : nullptr;
}

// {"value": v, "unit": u} -> v as double; false when null or missing.
inline bool num(const Json* q, double& out) {
    if (!q) return false;
    const Json* v = at(*q, "value");
    if (!v) return false;
    if (v->type == Json::Type::Num) { out = v->d; return true; }
    if (v->type == Json::Type::Int) { out = static_cast<double>(v->i); return true; }
    return false;
}

inline std::string fmt(const char* f, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), f, v);
    std::string s = buf;
    // A tiny negative that rounds to zero prints "-0.00": show it unsigned
    // ("0.00", or "+0.00" for a signed format).
    if (!s.empty() && s[0] == '-' && s.find_first_of("123456789") == std::string::npos)
        s = (std::string(f).find('+') != std::string::npos ? "+" : "") + s.substr(1);
    return s;
}

inline std::string fmtOr(const Json* q, const char* f) {
    double v = 0.0;
    return num(q, v) ? fmt(f, v) : std::string(kNa);
}

inline bool drawable(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' ||
           c == '%' || c == '/' || c == ' ';
}

// Upper case; anything the glyph set cannot draw becomes a space; long names
// keep 38 characters plus "..".
inline std::string cleanName(const std::string& s) {
    std::string o;
    for (char c : s) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        o += drawable(u) ? u : ' ';
    }
    if (static_cast<int>(o.size()) > kMaxChainChars) o = o.substr(0, kMaxChainChars - 2) + "..";
    return o;
}

inline std::string joinChannels(const Json* arr, std::string (*one)(const Json&)) {
    if (!arr || arr->type != Json::Type::Arr || arr->arr.empty()) return kNa;
    std::string o;
    for (size_t i = 0; i < arr->arr.size(); ++i) {
        if (i) o += " / ";
        o += one(arr->arr[i]);
    }
    return o;
}

inline std::string latencyOne(const Json& ch) {
    return fmtOr(at(ch, "latency_samples"), "%.2f") + " SMP " + fmtOr(at(ch, "latency_ms"), "%.3f") + " MS";
}
inline std::string gainOne(const Json& ch) { return fmtOr(at(ch, "gain_offset"), "%+.2f") + " DB"; }
inline std::string responseOne(const Json& ch) {
    const Json* rd = at(ch, "response_delta");
    return "MAX " + fmtOr(rd ? at(*rd, "max_abs_delta") : nullptr, "%.2f") + " DB";
}

inline bool measured(const Json& r) {
    const Json* v = at(r, "verify");
    const Json* st = v ? at(*v, "status") : nullptr;
    return st && st->type == Json::Type::Str && st->s == "measured";
}

inline std::string thdValue(const Json& r) {
    if (!measured(r)) return kNotMeasured;
    const Json* thd = at(*at(r, "verify"), "thd");
    if (!thd || thd->type != Json::Type::Obj) return kNotMeasured;
    double f = 0.0;
    const std::string hz = num(at(*thd, "frequency"), f) ? fmt("%.0f", f) : std::string(kNa);
    return fmtOr(at(*thd, "thd_pct"), "%.3f") + "% " + fmtOr(at(*thd, "thd_db"), "%.2f") + " DB AT " + hz + " HZ";
}

inline std::string aliasValue(const Json& r) {
    if (!measured(r)) return kNotMeasured;
    const Json* a = at(*at(r, "verify"), "aliasing_floor");
    if (!a || a->type != Json::Type::Obj) return kNotMeasured;
    return fmtOr(at(*a, "worst_total"), "%.2f") + " DBFS WORST FLOOR";
}

inline std::string pad(const std::string& s, int n) {
    return static_cast<int>(s.size()) >= n ? s + " " : s + std::string(static_cast<size_t>(n) - s.size(), ' ');
}

}  // namespace detail

// The six label / value rows, in card order.
inline std::vector<std::pair<std::string, std::string>> cardRows(const Json& r) {
    const Json* name = detail::at(r, "chain_name");
    std::vector<std::pair<std::string, std::string>> rows;
    rows.emplace_back("CHAIN", name && name->type == Json::Type::Str ? detail::cleanName(name->s) : std::string(kNa));
    rows.emplace_back("LATENCY", detail::joinChannels(detail::at(r, "match"), detail::latencyOne));
    rows.emplace_back("GAIN OFFSET", detail::joinChannels(detail::at(r, "residual"), detail::gainOne));
    rows.emplace_back("RESPONSE", detail::joinChannels(detail::at(r, "residual"), detail::responseOne));
    rows.emplace_back("THD", detail::thdValue(r));
    rows.emplace_back("ALIASING", detail::aliasValue(r));
    return rows;
}

inline std::string stampText(const Json& r) {
    const Json* st = detail::at(r, "stamp");
    return detail::cleanName(st && st->type == Json::Type::Str ? st->s : std::string(kStamp));
}

inline CardLayout layoutCard(const Json& r) {
    CardLayout L;
    const auto rows = cardRows(r);
    const std::string stamp = stampText(r);
    const int cw = 6 * kRowCell;  // advance per character at the row cell
    int y = kMargin;
    L.texts.push_back(CardText{kTitle, Role::Title, kMargin, y, kTitleCell});
    L.lines.push_back(kTitle);
    y += 7 * kTitleCell + 12;
    L.ruleTop = y;
    y += 2 + 18;
    size_t maxChars = 0;
    for (const auto& row : rows) {
        const std::string label = detail::pad(row.first, kLabelChars);
        L.texts.push_back(CardText{row.first, Role::Label, kMargin, y, kRowCell});
        L.texts.push_back(CardText{row.second, Role::Value, kMargin + static_cast<int>(label.size()) * cw, y, kRowCell});
        L.lines.push_back(label + row.second);
        maxChars = std::max(maxChars, label.size() + row.second.size());
        y += kRowPitch;
    }
    y += 4;
    L.ruleBottom = y;
    y += 2 + 18;
    L.texts.push_back(CardText{stamp, Role::Stamp, kMargin, y, kRowCell});
    L.lines.push_back(stamp);
    maxChars = std::max(maxChars, stamp.size());
    y += 7 * kRowCell + kMargin;
    const int titleW = static_cast<int>(std::ceil(ui::textWidth(kTitle, kTitleCell)));
    const int textW = static_cast<int>(maxChars) * cw - kRowCell;
    L.width = std::max(kMinWidth, 2 * kMargin + std::max(titleW, textW));
    L.height = y;
    return L;
}

inline ui::Color roleColor(Role role, const CardTheme& t) {
    switch (role) {
        case Role::Title: return t.title;
        case Role::Label: return t.label;
        case Role::Value: return t.value;
        default: return t.stamp;
    }
}

// Offscreen render of the receipt card.
inline ui::Canvas renderCard(const Json& r, const CardTheme& t = CardTheme{}) {
    const CardLayout L = layoutCard(r);
    ui::Canvas cv(L.width, L.height, t.bg);
    { ui::Path p; p.addRect(ui::Rect{0.0, 0.0, 6.0, static_cast<double>(L.height)}); cv.fill(p, t.strip); }
    for (int ry : {L.ruleTop, L.ruleBottom}) {
        ui::Path p;
        p.addRect(ui::Rect{static_cast<double>(kMargin), static_cast<double>(ry),
                           static_cast<double>(L.width - 2 * kMargin), 2.0});
        cv.fill(p, t.rule);
    }
    for (const CardText& ct : L.texts) {
        ui::Path p;
        ui::addText(p, ct.text, ct.x, ct.y, ct.cell);
        cv.fill(p, roleColor(ct.role, t));
    }
    return cv;
}

inline bool writeCardPng(const Json& r, const std::string& path, const CardTheme& t = CardTheme{}) {
    return ui::writePng(renderCard(r, t), path);
}

}  // namespace card
}  // namespace receipt
}  // namespace expose
