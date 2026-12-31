// EXPOSE slice 15 card half: dark PNG Verification Receipt card, offscreen.
//
// Build: cl /std:c++17 /O2 /EHsc test_receipt_card.cpp   (or g++ -std=c++17 -O2)
// Run:   test_receipt_card OUTDIR
//
// Builds four receipts with Receipt.h receiptJson on synthetic signals (trim
// +0.75 dB / 13 samples measured through its chain, tanh(2x) measured, a
// recorded stereo pair, the trim receipt with a null gain offset) plus a long
// chain name, renders each card with ReceiptCard.h, and checks the row text,
// per-row ink (lit glyph cells x cell^2, no stray partial pixels), the dark
// background, layout bounds, determinism and the PNG bytes. Writes
// <case>.json, <case>.png and <case>.rgba to OUTDIR and prints every card line
// as "LINE <case> <i> |<text>|" so tests/test_receipt_card_cpp_live.py can
// rebuild the lines from the JSON in Python and decode the PNG.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "../expose/ReceiptCard.h"

using expose::receipt::Json;
namespace card = expose::receipt::card;
namespace ui = expose::ui;

static int g_pass = 0, g_total = 0;

static void check(bool ok, const std::string& name, const std::string& detail) {
    ++g_total;
    if (ok) ++g_pass;
    std::printf("%-6s %-34s %s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.c_str());
}

static std::vector<double> noise(size_t n, std::uint64_t seed, double amp) {
    std::vector<double> x(n);
    std::uint64_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s += 0x9E3779B97F4A7C15ull;
        std::uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        x[i] = amp * (static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0);
    }
    return x;
}

static std::vector<double> delayed(const std::vector<double>& x, size_t d, double g) {
    std::vector<double> y(x.size(), 0.0);
    for (size_t i = d; i < x.size(); ++i) y[i] = g * x[i - d];
    return y;
}

static bool contains(const std::string& s, const std::string& sub) { return s.find(sub) != std::string::npos; }

static std::string fmt(const char* f, double v) {
    char b[64];
    std::snprintf(b, sizeof(b), f, v);
    return b;
}

// Render, check and write one card. Returns the rendered lines.
static std::vector<std::string> runCard(const std::string& name, const Json& r, const std::string& out) {
    const card::CardLayout L = card::layoutCard(r);
    const ui::Canvas cv = card::renderCard(r);
    const card::CardTheme t;
    for (size_t i = 0; i < L.lines.size(); ++i) std::printf("LINE %s %zu |%s|\n", name.c_str(), i, L.lines[i].c_str());

    // Ink per drawn string: exactly litCells * cell^2 pixels of its colour and
    // nothing else but background inside its box.
    long worst = 0;
    bool allOk = true;
    for (const card::CardText& ct : L.texts) {
        const ui::Color c = card::roleColor(ct.role, t);
        const int w = static_cast<int>(ui::textWidth(ct.text, ct.cell)), h = 7 * ct.cell;
        long ink = 0, stray = 0;
        for (int y = ct.y; y < ct.y + h; ++y)
            for (int x = ct.x; x < ct.x + w; ++x) {
                const ui::Color p = cv.pixel(x, y);
                if (p == c) ++ink;
                else if (p != t.bg) ++stray;
            }
        const long want = static_cast<long>(ui::litCells(ct.text)) * ct.cell * ct.cell;
        if (ink != want || stray != 0) {
            allOk = false;
            std::printf("      ink %s '%s': %ld px (want %ld), stray %ld\n", name.c_str(), ct.text.c_str(), ink, want, stray);
        }
        worst = std::max(worst, std::labs(ink - want) + stray);
    }
    check(allOk, name + ": per-string ink exact", "worst |ink-want|+stray " + std::to_string(worst) + " px over " +
                                                      std::to_string(L.texts.size()) + " strings");

    std::string blank;
    for (const card::CardText& ct : L.texts)
        for (char ch : ct.text)
            if (ch != ' ' && ui::litCells(std::string(1, ch)) == 0 && blank.find(ch) == std::string::npos) blank += ch;
    check(blank.empty(), name + ": every drawn char has a glyph", blank.empty() ? "all lit" : "blank glyphs '" + blank + "'");

    bool inBounds = cv.width() == L.width && cv.height() == L.height && L.width >= card::kMinWidth;
    for (const card::CardText& ct : L.texts)
        inBounds = inBounds && ct.x + ui::textWidth(ct.text, ct.cell) <= L.width - card::kMargin &&
                   ct.y + 7 * ct.cell <= L.height - card::kMargin;
    check(inBounds, name + ": text inside margins", std::to_string(L.width) + " x " + std::to_string(L.height));

    const ui::Color corner = cv.pixel(cv.width() - 1, cv.height() - 1), strip = cv.pixel(2, cv.height() / 2);
    const double luma = 0.2126 * corner.r + 0.7152 * corner.g + 0.0722 * corner.b;
    check(corner == t.bg && luma < 20.0 && strip == t.strip && cv.pixel(cv.width() / 2, L.ruleTop) == t.rule &&
              cv.pixel(cv.width() / 2, L.ruleBottom + 1) == t.rule,
          name + ": dark card, strip, rules", "corner luma " + fmt("%.2f", luma));

    const std::vector<std::uint8_t> png = ui::encodePng(cv), png2 = ui::encodePng(card::renderCard(r));
    check(png == png2 && png.size() > static_cast<size_t>(cv.width()) * cv.height() * 4,
          name + ": deterministic PNG", std::to_string(png.size()) + " bytes");
    const bool wrote = ui::writeFile(out + "/" + name + ".png", png) &&
                       ui::writeFile(out + "/" + name + ".rgba", cv.rgba());
    std::ofstream(out + "/" + name + ".json", std::ios::binary) << expose::receipt::toJsonString(r);
    check(wrote, name + ": wrote png / rgba / json", out);
    return L.lines;
}

static Json* field(Json& j, const char* key) {
    for (auto& kv : j.obj) if (kv.first == key) return &kv.second;
    return nullptr;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_receipt_card OUTDIR\n"); return 2; }
    const std::string out = argv[1];
    const int fs = 48000;
    const size_t n = 24000;
    const double g075 = std::pow(10.0, 0.75 / 20.0);

    // 1. Trim +0.75 dB with 13 samples latency, measured through its chain.
    const std::vector<double> s1 = noise(n, 1, 0.3);
    expose::verify::Process trim = [g075](const std::vector<double>& x) {
        std::vector<double> y(x);
        for (double& v : y) v *= g075;
        return y;
    };
    const Json rTrim = expose::receipt::receiptJson({s1}, {delayed(s1, 13, g075)}, fs, "Trim +0.75 dB", &trim);
    const auto lt = runCard("trim", rTrim, out);
    check(lt.size() == 8 && lt[0] == "VERIFICATION RECEIPT" && lt[7] == "MEASURED WITH MDMACHINE EXPOSE V1.0",
          "trim: title and stamp rows", lt.size() == 8 ? lt[7] : "rows " + std::to_string(lt.size()));
    check(lt.size() == 8 && lt[1] == "CHAIN       TRIM +0.75 DB" && lt[2] == "LATENCY     13.00 SMP 0.271 MS" &&
              lt[3] == "GAIN OFFSET +0.75 DB" && contains(lt[4], "RESPONSE    MAX 0.0"),
          "trim: chain / latency / gain / response", lt.size() == 8 ? lt[3] + " | " + lt[4] : "");
    check(lt.size() == 8 && contains(lt[5], "THD         0.000% -") && contains(lt[5], " DB AT 1000 HZ") &&
              contains(lt[6], "ALIASING    -") && contains(lt[6], " DBFS WORST FLOOR"),
          "trim: linear THD / floor measured", lt.size() == 8 ? lt[5] + " | " + lt[6] : "");

    // 2. tanh(2x), measured: THD row carries a real distortion figure.
    expose::verify::Process sat = [](const std::vector<double>& x) {
        std::vector<double> y(x);
        for (double& v : y) v = std::tanh(2.0 * v);
        return y;
    };
    std::vector<double> rt(s1);
    for (double& v : rt) v = std::tanh(2.0 * v);
    const Json rSat = expose::receipt::receiptJson({s1}, {rt}, fs, "Tanh Drive", &sat);
    const auto ls = runCard("tanh", rSat, out);
    const Json* thd = rSat.get("verify")->get("thd");
    const double pct = thd->get("thd_pct")->get("value")->d, db = thd->get("thd_db")->get("value")->d;
    check(ls.size() == 8 && pct > 10.0 && ls[5] == "THD         " + fmt("%.3f", pct) + "% " + fmt("%.2f", db) + " DB AT 1000 HZ",
          "tanh: THD row = receipt thd_pct / thd_db", ls.size() == 8 ? ls[5] : "");

    // 3. Recorded stereo pair (no chain callable): VERIFY rows say NOT MEASURED.
    const std::vector<double> sl = noise(n, 7, 0.25), sr = noise(n, 8, 0.25);
    const Json rRec = expose::receipt::receiptJson({sl, sr}, {delayed(sl, 5, 1.0), delayed(sr, 5, -0.5)}, fs,
                                                   "Bus_Comp (v2)");
    const auto lr = runCard("recorded", rRec, out);
    check(lr.size() == 8 && lr[1] == "CHAIN       BUS COMP  V2 " &&
              lr[2] == "LATENCY     5.00 SMP 0.104 MS / 5.00 SMP 0.104 MS" &&
              lr[3] == "GAIN OFFSET +0.00 DB / -6.02 DB",
          "recorded: stereo rows joined", lr.size() == 8 ? lr[2] + " | " + lr[3] : "");
    check(lr.size() == 8 && lr[5] == "THD         NOT MEASURED" && lr[6] == "ALIASING    NOT MEASURED",
          "recorded: THD / aliasing NOT MEASURED", lr.size() == 8 ? lr[5] : "");

    // 4. Null value (non-finite measurement) prints N-A.
    Json rNull = rTrim;
    Json* resid0 = &field(rNull, "residual")->arr[0];
    *field(*field(*resid0, "gain_offset"), "value") = Json::null();
    const auto ln = runCard("nullgain", rNull, out);
    check(ln.size() == 8 && ln[3] == "GAIN OFFSET N-A DB", "nullgain: null value prints N-A", ln.size() == 8 ? ln[3] : "");

    // 5. Long chain name is cut to 40 characters.
    const auto lg = card::cardRows(expose::receipt::receiptJson(
        {s1}, {delayed(s1, 13, g075)}, fs, "Mastering chain with a very long descriptive name abc"));
    check(lg[0].second == "MASTERING CHAIN WITH A VERY LONG DESCR.." && lg[0].second.size() == 40,
          "long name cut to 40 chars", lg[0].second);

    std::printf("SUMMARY %d/%d\n", g_pass, g_total);
    return g_pass == g_total ? 0 : 1;
}
