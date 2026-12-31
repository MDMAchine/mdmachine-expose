# Submission Declaration (Plugin Jam Rule 4)

Status: FINAL for the framework lock (slice 3, 2026-12-16). Re-read before the
submission push (slice 21).

* **Framework:** JUCE 8 (8.0.12) under its AGPLv3 option for the open-source Jam
  window. iPlug2 was the alternative and was not taken: the repository licence is
  already AGPL-3.0, the Windows toolchain here already builds JUCE 8, and the
  VST3, CLAP (through clap-juce-extensions) and AU targets come from one CMake
  project. The commercial JUCE licence is not used for this repository.
* **License:** AGPL-3.0 for all code in this repository. Sole copyright is held by
  MDMAchine. Linking JUCE under AGPLv3 means any binary built from this tree is
  distributed with its complete corresponding source, which is this repository.
* **New source:** every file in this repository was written new for this project.
  No code, headers, DSP modules or internal tools were copied or imported from any
  other repository or product.
* **Third-party code (build-time dependencies, none vendored into this tree):**
  * JUCE 8.0.12, AGPLv3 option (https://juce.com). Found through the CMake
    cache variable `EXPOSE_JUCE_DIR` (a JUCE checkout); not copied here.
  * clap-juce-extensions (MIT, Paul Walker and contributors,
    https://github.com/free-audio/clap-juce-extensions), fetched by CMake at
    configure time. It brings the CLAP headers (MIT, Alexandre Bique) and
    clap-helpers as submodules.
  * The VST3 interface headers are used only through JUCE's own bundled copy and
    under the terms JUCE ships them with.
* **Not used:** no GPU API, no telemetry, no network access at run time, no
  third-party fonts (the UI draws its own 5 x 7 vector glyphs), no samples or
  audio assets.
