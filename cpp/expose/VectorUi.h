// EXPOSE slice 14: CPU-rendered 2D vector UI, masthead badge, About drawer link.
//
// Header-only C++17, standard library only: no GPU API, no OS window, no font
// file. Everything is drawn into an RGBA8 buffer on the CPU:
//   - Path: closed polygon contours (rect, rounded rect, circle, arcs flattened
//     to a fixed 0.02 px tolerance), filled with the nonzero winding rule.
//   - Canvas::fill: scanline rasteriser, 16 sub-scanlines per pixel row with
//     exact horizontal span coverage, source-over blend onto an opaque canvas.
//   - Text: a 5 x 7 cell vector glyph set (A-Z, 0-9, '.', '-', '+', '%', '/',
//     ' '), each lit
//     run is a rectangle in one path, so a string is one fill with no seams.
//   - render(): dark masthead bar, accent badge "EXPOSE V1.0", an "ABOUT" link
//     at the right, and the About drawer when UiState::aboutOpen is set.
//     onClick() is the hit test: the link toggles the drawer, a click outside
//     an open drawer closes it.
//   - encodePng(): RGBA8 PNG (zlib stored blocks, CRC-32, Adler-32), so the
//     same pixels can be written offscreen (slice 15's receipt card uses it).
// Allocates; meant for the message / UI thread, never the audio thread.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace expose {
namespace ui {

struct Color {
    std::uint8_t r = 0, g = 0, b = 0, a = 255;
};
inline bool operator==(Color x, Color y) { return x.r == y.r && x.g == y.g && x.b == y.b && x.a == y.a; }
inline bool operator!=(Color x, Color y) { return !(x == y); }

struct Rect {
    double x = 0, y = 0, w = 0, h = 0;
    double right() const { return x + w; }
    double bottom() const { return y + h; }
    bool contains(double px, double py) const { return px >= x && px < x + w && py >= y && py < y + h; }
};

struct Pt {
    double x, y;
};

constexpr double kPi = 3.14159265358979323846;

// Closed contours. Shapes are wound clockwise on screen (y down), so shapes
// added to one path union under the nonzero rule.
class Path {
public:
    std::vector<std::vector<Pt>> contours;

    void moveTo(double x, double y) { contours.push_back({Pt{x, y}}); }
    void lineTo(double x, double y) {
        if (contours.empty()) moveTo(x, y);
        else contours.back().push_back(Pt{x, y});
    }
    void addRect(const Rect& r) {
        moveTo(r.x, r.y);
        lineTo(r.right(), r.y);
        lineTo(r.right(), r.bottom());
        lineTo(r.x, r.bottom());
    }
    // Appends points on the arc from a0 to a1 (radians; increasing = clockwise on screen).
    void addArc(double cx, double cy, double rad, double a0, double a1, double tol = 0.02) {
        int n = 4;
        if (rad > tol) {
            const double step = 2.0 * std::acos(1.0 - tol / rad);
            n = std::max(1, static_cast<int>(std::ceil(std::fabs(a1 - a0) / step)));
        }
        for (int i = 0; i <= n; ++i) {
            const double a = a0 + (a1 - a0) * i / n;
            lineTo(cx + rad * std::cos(a), cy + rad * std::sin(a));
        }
    }
    void addCircle(double cx, double cy, double rad) {
        moveTo(cx + rad, cy);
        addArc(cx, cy, rad, 0.0, 2.0 * kPi);
    }
    void addRoundRect(const Rect& r, double rad) {
        rad = std::max(0.0, std::min(rad, std::min(r.w, r.h) * 0.5));
        if (rad <= 0.0) { addRect(r); return; }
        moveTo(r.x + rad, r.y);
        addArc(r.right() - rad, r.y + rad, rad, -0.5 * kPi, 0.0);
        addArc(r.right() - rad, r.bottom() - rad, rad, 0.0, 0.5 * kPi);
        addArc(r.x + rad, r.bottom() - rad, rad, 0.5 * kPi, kPi);
        addArc(r.x + rad, r.y + rad, rad, kPi, 1.5 * kPi);
    }
};

class Canvas {
public:
    static constexpr int kSub = 16;  // sub-scanlines per pixel row

    Canvas(int w, int h, Color bg)
        : w_(std::max(0, w)), h_(std::max(0, h)),
          px_(static_cast<size_t>(w_) * static_cast<size_t>(h_) * 4u), cov_(static_cast<size_t>(w_) + 2u) {
        clear(bg);
    }
    int width() const { return w_; }
    int height() const { return h_; }
    const std::vector<std::uint8_t>& rgba() const { return px_; }
    // Sum of clamped per-pixel coverage of the last fill() (its area in px^2).
    double lastCoverage() const { return lastCov_; }

    void clear(Color c) {
        for (size_t i = 0; i < px_.size(); i += 4) {
            px_[i] = c.r; px_[i + 1] = c.g; px_[i + 2] = c.b; px_[i + 3] = 255;
        }
    }
    Color pixel(int x, int y) const {
        const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(x)) * 4u;
        return Color{px_[i], px_[i + 1], px_[i + 2], px_[i + 3]};
    }

    // Nonzero-winding anti-aliased fill.
    void fill(const Path& p, Color c) {
        lastCov_ = 0.0;
        struct Edge { double x0, y0, x1, y1; int dir; };
        std::vector<Edge> edges;
        double ymin = 1e300, ymax = -1e300;
        for (const auto& pts : p.contours) {
            const size_t n = pts.size();
            if (n < 2) continue;
            for (size_t i = 0; i < n; ++i) {
                Pt a = pts[i], b = pts[(i + 1) % n];
                if (a.y == b.y) continue;
                int dir = 1;
                if (a.y > b.y) { std::swap(a, b); dir = -1; }
                edges.push_back(Edge{a.x, a.y, b.x, b.y, dir});
                ymin = std::min(ymin, a.y);
                ymax = std::max(ymax, b.y);
            }
        }
        if (edges.empty() || w_ == 0) return;
        const int r0 = std::max(0, static_cast<int>(std::floor(ymin)));
        const int r1 = std::min(h_, static_cast<int>(std::ceil(ymax)));
        std::vector<std::pair<double, int>> xs;
        for (int y = r0; y < r1; ++y) {
            std::fill(cov_.begin(), cov_.end(), 0.0);
            for (int s = 0; s < kSub; ++s) {
                const double sy = y + (s + 0.5) / kSub;
                xs.clear();
                for (const Edge& e : edges)
                    if (sy >= e.y0 && sy < e.y1)
                        xs.emplace_back(e.x0 + (sy - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0), e.dir);
                std::sort(xs.begin(), xs.end());
                int wind = 0;
                double start = 0.0;
                for (const auto& xe : xs) {
                    const int before = wind;
                    wind += xe.second;
                    if (before == 0 && wind != 0) start = xe.first;
                    else if (before != 0 && wind == 0) addSpan(start, xe.first);
                }
            }
            for (int x = 0; x < w_; ++x) {
                const double cv = std::min(cov_[static_cast<size_t>(x)], 1.0);
                if (cv <= 0.0) continue;
                lastCov_ += cv;
                blend(x, y, cv, c);
            }
        }
    }

private:
    void addSpan(double xa, double xb) {
        xa = std::max(xa, 0.0);
        xb = std::min(xb, static_cast<double>(w_));
        if (xb <= xa) return;
        const double k = 1.0 / kSub;
        const int ia = static_cast<int>(std::floor(xa)), ib = static_cast<int>(std::floor(xb));
        if (ia == ib) { cov_[static_cast<size_t>(ia)] += (xb - xa) * k; return; }
        cov_[static_cast<size_t>(ia)] += (ia + 1 - xa) * k;
        for (int i = ia + 1; i < ib; ++i) cov_[static_cast<size_t>(i)] += k;
        if (ib < w_) cov_[static_cast<size_t>(ib)] += (xb - ib) * k;
    }
    void blend(int x, int y, double cv, Color c) {
        const double a = cv * c.a / 255.0;
        const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w_) + static_cast<size_t>(x)) * 4u;
        const std::uint8_t src[3] = {c.r, c.g, c.b};
        for (int k = 0; k < 3; ++k) {
            const double d = px_[i + k];
            px_[i + k] = static_cast<std::uint8_t>(std::lround(d + (src[k] - d) * a));
        }
        px_[i + 3] = 255;
    }

    int w_, h_;
    std::vector<std::uint8_t> px_;
    std::vector<double> cov_;
    double lastCov_ = 0.0;
};

// ---- 5 x 7 vector glyphs ---------------------------------------------------
inline const std::uint8_t* glyph(char ch) {
    static const char kChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-+%/";
    static const std::uint8_t kG[][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, {0x1E,0x11,0x11,0x11,0x11,0x11,0x1E},
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, {0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
        {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, {0x07,0x02,0x02,0x02,0x02,0x12,0x0C},
        {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, {0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, {0x11,0x11,0x19,0x15,0x13,0x11,0x11},
        {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
        {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, {0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
        {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
        {0x11,0x11,0x11,0x15,0x15,0x15,0x0A}, {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
        {0x11,0x11,0x11,0x0A,0x04,0x04,0x04}, {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}, {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
        {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}, {0x00,0x00,0x00,0x1F,0x00,0x00,0x00},
        {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}, {0x18,0x19,0x02,0x04,0x08,0x13,0x03},
        {0x01,0x01,0x02,0x04,0x08,0x10,0x10},
    };
    static const std::uint8_t kBlank[7] = {0, 0, 0, 0, 0, 0, 0};
    if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    for (size_t i = 0; i + 1 < sizeof(kChars); ++i)
        if (kChars[i] == ch) return kG[i];
    return kBlank;
}

inline double textWidth(const std::string& s, double cell) {
    return s.empty() ? 0.0 : (static_cast<double>(s.size()) * 6.0 - 1.0) * cell;
}

// Number of lit 5 x 7 cells in a string (for coverage checks).
inline int litCells(const std::string& s) {
    int n = 0;
    for (char ch : s) {
        const std::uint8_t* g = glyph(ch);
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 5; ++c) n += (g[r] >> (4 - c)) & 1;
    }
    return n;
}

inline void addText(Path& p, const std::string& s, double x, double y, double cell) {
    for (size_t i = 0; i < s.size(); ++i) {
        const std::uint8_t* g = glyph(s[i]);
        const double gx = x + static_cast<double>(i) * 6.0 * cell;
        for (int r = 0; r < 7; ++r) {
            int c = 0;
            while (c < 5) {
                if (!((g[r] >> (4 - c)) & 1)) { ++c; continue; }
                const int c0 = c;
                while (c < 5 && ((g[r] >> (4 - c)) & 1)) ++c;
                p.addRect(Rect{gx + c0 * cell, y + r * cell, (c - c0) * cell, cell});
            }
        }
    }
}

// ---- masthead, badge, About drawer -----------------------------------------
constexpr const char* kBadgeText = "EXPOSE V1.0";
constexpr const char* kAboutText = "ABOUT";
constexpr const char* kDrawerTitle = "MDMACHINE EXPOSE V1.0";
constexpr const char* kDrawerLine = "CPU VECTOR UI - NO GPU";

struct Theme {
    Color bg{14, 15, 18, 255};
    Color bar{22, 24, 29, 255};
    Color accent{255, 184, 0, 255};
    Color ink{14, 15, 18, 255};
    Color link{120, 190, 255, 255};
    Color drawer{30, 33, 41, 255};
    Color text{220, 224, 232, 255};
};

struct UiState {
    bool aboutOpen = false;
};

struct Layout {
    Rect bar, badge, badgeText, about, aboutText, drawer;
    double scale = 1.0;
};

inline Layout layoutUi(int w, int h, double s) {
    Layout L;
    L.scale = s;
    const double cell = 2.0 * s;
    L.bar = Rect{0.0, 0.0, static_cast<double>(w), 56.0 * s};
    const double tw = textWidth(kBadgeText, cell);
    L.badge = Rect{16.0 * s, 12.0 * s, tw + 24.0 * s, 32.0 * s};
    L.badgeText = Rect{L.badge.x + 12.0 * s, L.badge.y + (L.badge.h - 7.0 * cell) * 0.5, tw, 7.0 * cell};
    const double aw = textWidth(kAboutText, cell);
    L.about = Rect{w - 16.0 * s - aw - 16.0 * s, 12.0 * s, aw + 16.0 * s, 32.0 * s};
    L.aboutText = Rect{L.about.x + 8.0 * s, L.about.y + (L.about.h - 7.0 * cell) * 0.5, aw, 7.0 * cell};
    const double dw = std::min(320.0 * s, static_cast<double>(w));
    L.drawer = Rect{w - dw, L.bar.h, dw, std::max(0.0, h - L.bar.h)};
    return L;
}

// Hit test. Returns true when the click changed the state.
inline bool onClick(UiState& st, const Layout& L, double x, double y) {
    if (L.about.contains(x, y)) { st.aboutOpen = !st.aboutOpen; return true; }
    if (st.aboutOpen && !L.drawer.contains(x, y)) { st.aboutOpen = false; return true; }
    return false;
}

inline Layout render(Canvas& cv, const UiState& st, double s, const Theme& t = Theme{}) {
    const Layout L = layoutUi(cv.width(), cv.height(), s);
    const double cell = 2.0 * s;
    cv.clear(t.bg);
    { Path p; p.addRect(L.bar); cv.fill(p, t.bar); }
    { Path p; p.addRoundRect(L.badge, 8.0 * s); cv.fill(p, t.accent); }
    { Path p; addText(p, kBadgeText, L.badgeText.x, L.badgeText.y, cell); cv.fill(p, t.ink); }
    {
        Path p;
        addText(p, kAboutText, L.aboutText.x, L.aboutText.y, cell);
        p.addRect(Rect{L.aboutText.x, L.aboutText.bottom() + 3.0 * s, L.aboutText.w, cell * 0.5});
        cv.fill(p, t.link);
    }
    if (st.aboutOpen && L.drawer.w > 0.0 && L.drawer.h > 0.0) {
        { Path p; p.addRect(L.drawer); cv.fill(p, t.drawer); }
        { Path p; p.addRect(Rect{L.drawer.x, L.drawer.y, 2.0 * s, L.drawer.h}); cv.fill(p, t.accent); }
        { Path p; addText(p, kDrawerTitle, L.drawer.x + 20.0 * s, L.drawer.y + 24.0 * s, cell); cv.fill(p, t.text); }
        { Path p; addText(p, kDrawerLine, L.drawer.x + 20.0 * s, L.drawer.y + 52.0 * s, 1.5 * s); cv.fill(p, t.link); }
    }
    return L;
}

// ---- PNG (RGBA8, zlib stored blocks) ----------------------------------------
inline std::uint32_t crc32(const std::uint8_t* d, size_t n, std::uint32_t c = 0) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t v = i;
            for (int k = 0; k < 8; ++k) v = (v & 1u) ? (0xEDB88320u ^ (v >> 1)) : (v >> 1);
            t[i] = v;
        }
        return t;
    }();
    c = ~c;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ d[i]) & 0xFFu] ^ (c >> 8);
    return ~c;
}

inline std::uint32_t adler32(const std::uint8_t* d, size_t n) {
    std::uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; ++i) { a = (a + d[i]) % 65521u; b = (b + a) % 65521u; }
    return (b << 16) | a;
}

inline std::vector<std::uint8_t> encodePng(const Canvas& cv) {
    const size_t w = static_cast<size_t>(cv.width()), h = static_cast<size_t>(cv.height());
    std::vector<std::uint8_t> raw;
    raw.reserve(h * (w * 4 + 1));
    for (size_t y = 0; y < h; ++y) {
        raw.push_back(0);  // filter: none
        raw.insert(raw.end(), cv.rgba().begin() + static_cast<std::ptrdiff_t>(y * w * 4),
                   cv.rgba().begin() + static_cast<std::ptrdiff_t>((y + 1) * w * 4));
    }
    std::vector<std::uint8_t> z = {0x78, 0x01};
    size_t off = 0;
    do {
        const size_t len = std::min<size_t>(65535, raw.size() - off);
        const bool last = off + len == raw.size();
        z.push_back(last ? 1 : 0);
        z.push_back(static_cast<std::uint8_t>(len & 0xFF));
        z.push_back(static_cast<std::uint8_t>(len >> 8));
        z.push_back(static_cast<std::uint8_t>(~len & 0xFF));
        z.push_back(static_cast<std::uint8_t>((~len >> 8) & 0xFF));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                 raw.begin() + static_cast<std::ptrdiff_t>(off + len));
        off += len;
    } while (off < raw.size());
    const std::uint32_t ad = adler32(raw.data(), raw.size());
    for (int k = 3; k >= 0; --k) z.push_back(static_cast<std::uint8_t>(ad >> (8 * k)));

    std::vector<std::uint8_t> out = {137, 80, 78, 71, 13, 10, 26, 10};
    auto be32 = [](std::vector<std::uint8_t>& v, std::uint32_t x) {
        for (int k = 3; k >= 0; --k) v.push_back(static_cast<std::uint8_t>(x >> (8 * k)));
    };
    auto chunk = [&](const char* type, const std::vector<std::uint8_t>& data) {
        be32(out, static_cast<std::uint32_t>(data.size()));
        std::vector<std::uint8_t> td(type, type + 4);
        td.insert(td.end(), data.begin(), data.end());
        out.insert(out.end(), td.begin(), td.end());
        be32(out, crc32(td.data(), td.size()));
    };
    std::vector<std::uint8_t> ihdr;
    be32(ihdr, static_cast<std::uint32_t>(w));
    be32(ihdr, static_cast<std::uint32_t>(h));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});  // 8-bit RGBA, deflate, adaptive filter, no interlace
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    return out;
}

inline bool writeFile(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const size_t n = std::fwrite(bytes.data(), 1, bytes.size(), f);
    return std::fclose(f) == 0 && n == bytes.size();
}

inline bool writePng(const Canvas& cv, const std::string& path) { return writeFile(path, encodePng(cv)); }

}  // namespace ui
}  // namespace expose
