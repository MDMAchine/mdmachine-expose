// Parity driver for tests/test_residual_cpp_parity.py.
//
// Runs cpp/expose/Residual.h on the exact float64 samples the live
// `python -m expose_ref.residual_cli` entrypoint read from the WAV pair, and
// prints a JSON object shaped like residual_cli's output (NaN -> null).
//
// usage: residual_parity_driver <in.bin> <nfft> <fir_half_taps> <band_floor_db> <max_lag>
// in.bin: int32 fs, int32 channels, int64 frames, then Send planar float64
//         (channels * frames), then Return planar float64.
#include "Residual.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

namespace {

void num(double v) {
    if (std::isfinite(v))
        std::printf("%.17g", v);
    else
        std::printf("null");
}

bool readPlanar(std::FILE* f, std::vector<std::vector<double>>& out, int ch, std::int64_t n) {
    out.assign(static_cast<std::size_t>(ch), std::vector<double>(static_cast<std::size_t>(n)));
    for (auto& c : out)
        if (std::fread(c.data(), sizeof(double), c.size(), f) != c.size()) return false;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s in.bin nfft fir_half_taps band_floor_db max_lag\n", argv[0]);
        return 2;
    }
    std::FILE* f = std::fopen(argv[1], "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 2;
    }
    std::int32_t fs = 0, ch = 0;
    std::int64_t n = 0;
    std::vector<std::vector<double>> send, ret;
    const bool ok = std::fread(&fs, 4, 1, f) == 1 && std::fread(&ch, 4, 1, f) == 1 &&
                    std::fread(&n, 8, 1, f) == 1 && ch > 0 && n > 0 && readPlanar(f, send, ch, n) &&
                    readPlanar(f, ret, ch, n);
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "bad input file\n");
        return 2;
    }

    expose::residual::Options o;
    o.nfft = static_cast<std::size_t>(std::atoll(argv[2]));
    o.firHalfTaps = std::atoi(argv[3]);
    o.bandFloorDb = std::atof(argv[4]);
    o.maxLag = std::atol(argv[5]);

    expose::residual::ResidualReport r;
    try {
        r = expose::residual::analyse(send, ret, static_cast<double>(fs), o);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    std::printf("{\"sample_rate\": %d, \"channels\": %d, \"frames\": %lld, \"band_centers_hz\": [", fs, ch,
                static_cast<long long>(n));
    for (int b = 0; b < expose::residual::kNumBands; ++b) {
        if (b) std::printf(", ");
        num(expose::residual::bandCenterHz(b));
    }
    std::printf("], \"stereo_correlation_send\": ");
    if (r.stereo) num(r.stereoCorrelationSend); else std::printf("null");
    std::printf(", \"stereo_correlation_return\": ");
    if (r.stereo) num(r.stereoCorrelationReturn); else std::printf("null");
    std::printf(", \"channels_report\": [");
    for (std::size_t c = 0; c < r.channels.size(); ++c) {
        const auto& x = r.channels[c];
        if (c) std::printf(", ");
        std::printf("{\"delay_samples\": "); num(x.delaySamples);
        std::printf(", \"polarity\": %d", x.polarity);
        std::printf(", \"gain_db\": "); num(x.gainDb);
        std::printf(", \"ls_gain_db\": "); num(x.lsGainDb);
        std::printf(", \"band_db\": [");
        for (int b = 0; b < expose::residual::kNumBands; ++b) { if (b) std::printf(", "); num(x.bandDb[b]); }
        std::printf("], \"eq_db\": [");
        for (int b = 0; b < expose::residual::kNumBands; ++b) { if (b) std::printf(", "); num(x.eqDb[b]); }
        std::printf("], \"correlation\": "); num(x.correlation);
        std::printf(", \"nonlinear_dbfs\": "); num(x.nonlinearDbfs);
        std::printf(", \"nonlinear_rel_db\": "); num(x.nonlinearRelDb);
        std::printf("}");
    }
    std::printf("]}\n");
    return 0;
}
