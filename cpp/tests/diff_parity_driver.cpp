// diff_parity_driver.cpp -- EXPOSE v1 slice 10: runs cpp/expose/Difference.h on
// raw sample files so tests/test_diff_cpp_parity.py can compare it against the
// live Python entrypoint (python -m expose_ref.diff_cli).
//
//   diff_parity_driver SEND.bin RETURN.bin OUT.bin FRAMES CHANNELS FS
//                      DELAY POLARITY GAIN_DB CEILING_DBFS RELEASE_MS BLOCK
//
// SEND.bin / RETURN.bin: float64 little-endian, interleaved, FRAMES x CHANNELS.
// OUT.bin: the monitor signal in the same layout, latency-compensated: the
// fixed FracDelay latency both paths carry is flushed with zeros and the first
// latencySamples() outputs are dropped, so OUT lines up with diff_cli's OUT.wav.
// Every channel gets the same alignment (as diff_cli does). Processes in blocks
// of BLOCK frames. Prints "latency <n>" on stdout. Exit 0 ok, 2 bad input.
//
// Build: cl /std:c++17 /O2 /EHsc /W4 /I..\expose diff_parity_driver.cpp
#include "../expose/Difference.h"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <string>
#include <vector>

namespace {

bool readAll(const char* path, std::vector<double>& v, size_t count)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    v.resize(count);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(count * sizeof(double)));
    return static_cast<size_t>(f.gcount()) == count * sizeof(double);
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc != 13) {
        std::fprintf(stderr, "usage: diff_parity_driver SEND.bin RETURN.bin OUT.bin FRAMES CHANNELS FS "
                             "DELAY POLARITY GAIN_DB CEILING_DBFS RELEASE_MS BLOCK\n");
        return 2;
    }
    try {
        const size_t frames = std::stoul(argv[4]);
        const int nch = std::stoi(argv[5]);
        const double fs = std::stod(argv[6]);
        const double delay = std::stod(argv[7]);
        const int polarity = std::stoi(argv[8]);
        const double gainDb = std::stod(argv[9]);
        const double ceilingDb = std::stod(argv[10]);
        const double releaseMs = std::stod(argv[11]);
        const int block = std::stoi(argv[12]);
        if (nch < 1 || block < 1) throw std::invalid_argument("channels and block must be >= 1");

        std::vector<double> send, ret;
        if (!readAll(argv[1], send, frames * nch) || !readAll(argv[2], ret, frames * nch)) {
            std::fprintf(stderr, "error: short or unreadable input\n");
            return 2;
        }

        std::vector<double> out(frames * nch, 0.0);
        int latency = 0;
        for (int c = 0; c < nch; ++c) {
            expose::Difference d;
            d.prepare(fs, delay + 64.0);
            d.setAlignment(delay, polarity);
            d.setInspectionGainDb(gainDb);
            d.setCeilingDbfs(ceilingDb);
            d.setReleaseMs(releaseMs);
            latency = d.latencySamples();

            const size_t n = frames + static_cast<size_t>(latency);
            std::vector<double> s(n, 0.0), r(n, 0.0), m(n, 0.0);
            for (size_t i = 0; i < frames; ++i) {
                s[i] = send[i * nch + c];
                r[i] = ret[i * nch + c];
            }
            for (size_t base = 0; base < n; base += static_cast<size_t>(block)) {
                const int len = static_cast<int>(std::min<size_t>(block, n - base));
                d.process(s.data() + base, r.data() + base, m.data() + base, len);
            }
            for (size_t i = 0; i < frames; ++i)
                out[i * nch + c] = m[i + static_cast<size_t>(latency)];
        }

        std::ofstream f(argv[3], std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()),
                static_cast<std::streamsize>(out.size() * sizeof(double)));
        if (!f) {
            std::fprintf(stderr, "error: cannot write %s\n", argv[3]);
            return 2;
        }
        std::printf("latency %d\n", latency);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 2;
    }
}
