<p align="center">
  <img src="assets/expose_header_animated.svg" alt="MDMAchine EXPOSE - Offline Send + Return Audio Verification Bench" width="100%"/>
</p>

<p align="center">
  <a href="https://github.com/MDMAchine/mdmachine-expose/releases/latest"><img src="https://img.shields.io/badge/release-v1.0.0-f59e0b?style=flat-square" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/license-AGPL--3.0-10b981?style=flat-square" alt="AGPL-3.0"/>
  <img src="https://img.shields.io/badge/formats-VST3%20%7C%20CLAP%20%7C%20AU%20%7C%20Standalone-38bdf8?style=flat-square" alt="VST3 CLAP AU Standalone"/>
  <img src="https://img.shields.io/badge/pluginval-strictness%2010%20PASS-22c55e?style=flat-square" alt="pluginval strictness 10 PASS"/>
  <img src="https://img.shields.io/badge/telemetry-ZERO-64748b?style=flat-square" alt="Zero Telemetry"/>
</p>

**MDMAchine EXPOSE** is an independent, offline, clean-room audio verification bench: a **`Send`** + **`Return`** plugin pair (**VST3 / CLAP / Standalone** on Windows, plus **AU Universal `arm64 + x86_64`** on macOS) that measures what any plugin or processing chain actually does to your audio.

Drop **EXPOSE Send** before your chain, drop **EXPOSE Return** after your chain, hit **FIRE BURST**, and get exact numbers instead of marketing claims: integer + fractional sample latency, polarity inversion, static gain offset, EQ tilt, stereo/phase correlation, nonlinear null residual, THD, and Nyquist aliasing foldback.

* **Zero telemetry, zero network access, zero licensing dongles, deterministic output.**
* **Public signal-processing math only:** cross-correlation, fractional delay alignment, ITU-R BS.1770 loudness, and Fourier analysis.
* **Clean-room AGPL-3.0 codebase:** built from scratch on JUCE 8 (AGPLv3) + `clap-juce-extensions` (MIT), verified against Python golden reference models in `reference/expose_ref/`.

---

## Live UI Capture

<p align="center">
  <img src="docs/screenshots/mode03/frame_return_measure_done_rendered_by_frame_harness.png" alt="EXPOSE Return Mode 03 Measure readout" width="88%"/>
</p>

---

## Download Ready-to-Run Binaries

Grab the latest verified Windows x64 bundle (VST3 + CLAP + Standalone `.exe` + `SHA256SUMS.txt`) directly from **[GitHub Releases](https://github.com/MDMAchine/mdmachine-expose/releases/latest)**.

1. Copy `EXPOSE Send.vst3` and `EXPOSE Return.vst3` into `C:\Program Files\Common Files\VST3\` (or `.clap` into `C:\Program Files\Common Files\CLAP\`).
2. Insert **EXPOSE Send** before the plugin or bus chain you want to test.
3. Insert **EXPOSE Return** after the chain, pick Mode **01 MATCH**, **02 DIFF**, or **03 MEASURE**, and click **FIRE BURST**.

---

<details>
<summary><strong>Measurement Modes &amp; Metrics (01 MATCH / 02 DIFF / 03 MEASURE)</strong></summary>

| Mode | Purpose | Measured Outputs |
| :--- | :--- | :--- |
| **01 · MATCH** | Precision time, polarity &amp; level alignment | Integer + subsample fractional latency (samples &amp; ms), polarity (`+1` / `-1`), static gain delta (dB), confidence lock |
| **02 · DIFF** | Gain- &amp; latency-compensated null test | Residual RMS / peak depth (dBFS), EQ spectral tilt across bands, stereo L/R phase correlation delta |
| **03 · MEASURE** | Nonlinear distortion &amp; foldback bench | Harmonic distortion (THD), intermodulation / Nyquist aliasing foldback, nonlinear residual floor |

</details>

<details>
<summary><strong>Cross-Platform Validation Scoreboard (Windows x64 &amp; macOS Universal)</strong></summary>

| Platform | Format | Validator | EXPOSE Send | EXPOSE Return |
| :--- | :--- | :--- | :--- | :--- |
| **Windows x64** | VST3 | `pluginval` strictness 10 (with GUI tests) | **PASS** (exit 0) | **PASS** (exit 0) |
| **Windows x64** | CLAP | `clap-validator` state + lifecycle suite | **PASS** (13/13) | **PASS** (13/13) |
| **macOS Universal** (`arm64 + x86_64`) | AU | `auval -v aufx Exsd/Exrt Mdma` | **VALIDATION SUCCEEDED** | **VALIDATION SUCCEEDED** |
| **macOS Universal** (`arm64 + x86_64`) | VST3 / AU | `pluginval` strictness 10 (25 test groups) | **PASS** (exit 0) | **PASS** (exit 0) |
| **macOS Universal** (`arm64 + x86_64`) | Standalone | Headless launch &amp; stability probe | **ALIVE** | **ALIVE** |

Full macOS build &amp; validation recipe lives in [`docs/MAC_VALIDATION.md`](docs/MAC_VALIDATION.md).

</details>

<details>
<summary><strong>Repository Layout &amp; Building from Source</strong></summary>

| Path | Contents |
| :--- | :--- |
| `reference/expose_ref/` | Python golden reference models for every measurement (the C++ engine is verified against these) |
| `cpp/` | Pure C++ measurement DSP core + unit test suite |
| `plugin/` | JUCE 8 + `clap-juce-extensions` Send &amp; Return plugin targets (VST3, CLAP, AU, Standalone) |
| `tests/` | Automated Python &amp; clean-room verification tests |
| `docs/` | Delivery slices (`docs/SLICES.md`), macOS Universal build guide (`docs/MAC_VALIDATION.md`), UI captures |

### Build (CMake + JUCE 8)

```bash
cmake -S plugin -B build -DCMAKE_BUILD_TYPE=Release -DEXPOSE_JUCE_DIR=/path/to/JUCE
cmake --build build --config Release
```

* Requires CMake 3.25+, a C++17 compiler (MSVC 2022 / Xcode 15+ / Clang), and a local JUCE 8 checkout passed via `-DEXPOSE_JUCE_DIR`.
* `clap-juce-extensions` (MIT) is fetched automatically at configure time.
* Full licensing and clean-room third-party declaration: [`SUBMISSION_DECLARATION.md`](SUBMISSION_DECLARATION.md).

</details>

---

## MDMAchine Open Ecosystem

Built by **Alexander Allan ([MDMAchine](https://mdmachine.audio))** — independent studio audio software, open verification tooling, and DSP research.

| Project | Description |
| :--- | :--- |
| **[mdmachine.audio](https://mdmachine.audio)** | MDMAchine Audio Studio — native C++17 DSP instruments, dynamics &amp; mastering tools |
| **[MDMAchine/mdmachine-expose](https://github.com/MDMAchine/mdmachine-expose)** | Offline Send + Return null, latency, phase &amp; aliasing verification bench (this repo) |
| **[MDMAchine/BALANCE](https://github.com/MDMAchine/BALANCE)** | Freeware ITU-R BS.1770 loudness, true-peak &amp; reference LTAS metering plugin |
| **[MDMAchine/BOUNCE](https://github.com/MDMAchine/BOUNCE)** | Mobile &amp; studio A/B mix check reference tool |
| **[MDMAchine/HOT-Step-CPP](https://github.com/MDMAchine/HOT-Step-CPP)** | High-speed C++ local audio generation engine &amp; DAW backend |
| **[MDMAchine/ComfyUI_MD_Nodes](https://github.com/MDMAchine/ComfyUI_MD_Nodes)** | 71 custom precision nodes for ComfyUI audio, diffusion &amp; workflow engineering |
| **[MDMAchine/MD-Wave-Suite](https://github.com/MDMAchine/MD-Wave-Suite)** | Open-source audio &amp; spectral DSP utilities |
| **[MDMAchine/MD-Diffusion-Suite](https://github.com/MDMAchine/MD-Diffusion-Suite)** | Diffusion scheduling &amp; trajectory research tools |

Licensed under **AGPL-3.0** — see [`LICENSE`](LICENSE).
