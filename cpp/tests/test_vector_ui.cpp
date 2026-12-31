// Slice 14 test: CPU vector UI (cpp/expose/VectorUi.h).
// Usage: test_vector_ui OUT_DIR   (writes PNG + raw RGBA renders for the pytest side)
// Prints one PASS/FAIL line per check with the measured numbers, then SUMMARY p/n.
#include "../expose/VectorUi.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace expose::ui;

static int g_pass = 0, g_total = 0;
static void check(const char* name, bool ok, const std::string& detail) {
    ++g_total;
    if (ok) ++g_pass;
    std::printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, detail.c_str());
}
static std::string fmt(const char* f, double a, double b = 0, double c = 0) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), f, a, b, c);
    return buf;
}
static const Color kWhite{255, 255, 255, 255}, kBlack{0, 0, 0, 255};

static int countColor(const Canvas& cv, const Rect& r, Color c) {
    int n = 0;
    for (int y = static_cast<int>(r.y); y < static_cast<int>(std::ceil(r.bottom())); ++y)
        for (int x = static_cast<int>(r.x); x < static_cast<int>(std::ceil(r.right())); ++x)
            if (x >= 0 && y >= 0 && x < cv.width() && y < cv.height() && cv.pixel(x, y) == c) ++n;
    return n;
}
static std::uint64_t fnv(const std::vector<std::uint8_t>& v) {
    std::uint64_t h = 1469598103934665603ull;
    for (auto b : v) { h ^= b; h *= 1099511628211ull; }
    return h;
}
static bool writeRaw(const Canvas& cv, const std::string& path) { return writeFile(path, cv.rgba()); }

int main(int argc, char** argv) {
    const std::string out = argc > 1 ? argv[1] : ".";

    {   // 1, 2: fractional rect, exact area and edge coverage
        Canvas cv(64, 32, kBlack);
        Path p; p.addRect(Rect{10.25, 5.5, 20.5, 10.25});
        cv.fill(p, kWhite);
        const double a = cv.lastCoverage();
        check("rect_area", std::fabs(a - 210.125) < 1e-9, fmt("coverage %.9f px^2, expected 210.125", a));
        const Color e = cv.pixel(10, 8), top = cv.pixel(20, 5), bot = cv.pixel(20, 15);
        check("rect_edge_pixels", e.r == 191 && top.r == 128 && bot.r == 191,
              fmt("left edge %g (0.75 -> 191), top %g (0.5 -> 128)", e.r, top.r) + fmt(", bottom %g (0.75 -> 191)", bot.r));
    }
    {   // 3: circle area
        Canvas cv(128, 96, kBlack);
        Path p; p.addCircle(50.3, 40.7, 20.0);
        cv.fill(p, kWhite);
        const double a = cv.lastCoverage(), ref = kPi * 400.0, rel = std::fabs(a - ref) / ref;
        check("circle_area", rel < 0.003, fmt("coverage %.4f vs pi r^2 %.4f, rel err %.2e (tol 3e-3)", a, ref, rel));
    }
    {   // 4: nonzero winding unions overlapping shapes (even-odd would give 100)
        Canvas cv(32, 32, kBlack);
        Path p; p.addRect(Rect{2, 2, 10, 10}); p.addRect(Rect{7, 2, 10, 10});
        cv.fill(p, kWhite);
        const double a = cv.lastCoverage();
        check("nonzero_union", std::fabs(a - 150.0) < 1e-9, fmt("union area %.6f, expected 150", a));
    }
    // 5: layout at two widths and scales
    for (double s : {1.0, 2.0}) {
        const int w = static_cast<int>(720 * s), h = static_cast<int>(400 * s);
        const Layout L = layoutUi(w, h, s);
        const bool ok = L.badge.x >= 0 && L.badge.bottom() <= L.bar.bottom() && L.about.bottom() <= L.bar.bottom() &&
                        L.badge.right() + 16 * s < L.about.x && std::fabs(L.about.right() - (w - 16 * s)) < 1e-9 &&
                        std::fabs(L.drawer.right() - w) < 1e-9 && std::fabs(L.drawer.y - L.bar.bottom()) < 1e-9;
        check(s == 1.0 ? "layout_s1" : "layout_s2", ok,
              fmt("badge [%.1f..%.1f], about x %.1f", L.badge.x, L.badge.right(), L.about.x) +
              fmt(", about right %.1f of w %.0f", L.about.right(), w));
    }
    // 6, 7: badge accent and text ink, exact cell coverage at both scales
    int ink[2] = {0, 0};
    for (int k = 0; k < 2; ++k) {
        const double s = k + 1.0;
        Canvas cv(static_cast<int>(720 * s), static_cast<int>(400 * s), kBlack);
        const Layout L = render(cv, UiState{}, s);
        ink[k] = countColor(cv, L.badgeText, Theme{}.ink);
        if (k == 0) {
            const Color c = cv.pixel(static_cast<int>(L.badge.x + 4), static_cast<int>(L.badge.y + 16));
            check("badge_accent", c == Theme{}.accent, fmt("pixel (%g,%g,%g), accent (255,184,0)", c.r, c.g, c.b));
            const int lk = countColor(cv, L.about, Theme{}.link), want = litCells(kAboutText) * 4 + 58;
            check("about_link_pixels", lk == want, fmt("link pixels %g, expected %g (ABOUT cells x4 + 58 underline)", lk, want));
        }
    }
    const int cells = litCells(kBadgeText);
    check("badge_text_ink", ink[0] == cells * 4 && ink[1] == cells * 16 && cells > 0,
          fmt("ink px s1 %g, s2 %g, lit cells %g (expect x4, x16)", ink[0], ink[1], cells));

    // 8-10: About hit test
    {
        UiState st;
        const Layout L = layoutUi(720, 400, 1.0);
        const double ax = L.about.x + L.about.w / 2, ay = L.about.y + L.about.h / 2;
        const bool c1 = onClick(st, L, ax, ay); const bool o1 = st.aboutOpen;
        const bool c2 = onClick(st, L, ax, ay); const bool o2 = st.aboutOpen;
        check("about_toggle", c1 && o1 && c2 && !o2, fmt("click1 open=%g, click2 open=%g", o1, o2));
        const bool c3 = onClick(st, L, 360, 28);
        check("click_bar_closed_noop", !c3 && !st.aboutOpen, fmt("changed=%g open=%g", c3, st.aboutOpen));
        onClick(st, L, ax, ay);
        const bool c4 = onClick(st, L, L.drawer.x + 100, L.drawer.y + 100); const bool o4 = st.aboutOpen;
        const bool c5 = onClick(st, L, 100, 200); const bool o5 = st.aboutOpen;
        check("drawer_click_rules", !c4 && o4 && c5 && !o5,
              fmt("inside drawer: open=%g; outside: changed=%g open=%g", o4, c5, o5));
    }
    // 11, 12: drawer render, determinism, files
    {
        Canvas closed(720, 400, kBlack), open(720, 400, kBlack), open2(720, 400, kBlack);
        UiState st;
        render(closed, st, 1.0);
        st.aboutOpen = true;
        const Layout L = render(open, st, 1.0);
        render(open2, st, 1.0);
        int inside = 0, outside = 0;
        for (int y = 0; y < 400; ++y)
            for (int x = 0; x < 720; ++x)
                if (closed.pixel(x, y) != open.pixel(x, y)) (L.drawer.contains(x + 0.5, y + 0.5) ? inside : outside)++;
        const int cx = static_cast<int>(L.drawer.x + L.drawer.w / 2), cy = static_cast<int>(L.drawer.y + L.drawer.h / 2);
        check("drawer_render", inside > 50000 && outside == 0 && open.pixel(cx, cy) == Theme{}.drawer &&
                                   closed.pixel(cx, cy) == Theme{}.bg,
              fmt("changed px inside drawer %g, outside %g, center open=drawer %g", inside, outside,
                  open.pixel(cx, cy) == Theme{}.drawer));
        const std::uint64_t h1 = fnv(open.rgba()), h2 = fnv(open2.rgba());
        check("deterministic", h1 == h2, fmt("fnv %.0f vs %.0f", static_cast<double>(h1), static_cast<double>(h2)));

        Canvas big(1440, 800, kBlack);
        render(big, st, 2.0);
        const bool wrote = writePng(closed, out + "/ui_closed_s1.png") && writeRaw(closed, out + "/ui_closed_s1.rgba") &&
                           writePng(open, out + "/ui_open_s1.png") && writeRaw(open, out + "/ui_open_s1.rgba") &&
                           writePng(big, out + "/ui_open_s2.png") && writeRaw(big, out + "/ui_open_s2.rgba");
        check("files_written", wrote, "ui_closed_s1 / ui_open_s1 / ui_open_s2 .png + .rgba in " + out);
    }
    {   // 13: checksum vectors
        const char* a = "IEND"; const char* b = "123456789"; const char* c = "Wikipedia";
        const std::uint32_t c1 = crc32(reinterpret_cast<const std::uint8_t*>(a), 4);
        const std::uint32_t c2 = crc32(reinterpret_cast<const std::uint8_t*>(b), 9);
        const std::uint32_t c3 = adler32(reinterpret_cast<const std::uint8_t*>(c), 9);
        check("checksums", c1 == 0xAE426082u && c2 == 0xCBF43926u && c3 == 0x11E60398u,
              fmt("crc(IEND) %08X, crc(123456789) %08X, adler(Wikipedia) %08X", 0, 0, 0).substr(0, 0) +
              "crc(IEND)=" + std::to_string(c1) + " crc(123456789)=" + std::to_string(c2) + " adler=" + std::to_string(c3));
    }
    std::printf("SUMMARY %d/%d\n", g_pass, g_total);
    return g_pass == g_total ? 0 : 1;
}
