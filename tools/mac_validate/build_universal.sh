#!/bin/bash
# Universal (arm64 + x86_64) build of EXPOSE Send and Return: VST3, AU, CLAP, Standalone.
# Usage: build_universal.sh <JUCE 8 checkout> ; run from the folder that holds src/ (a copy of this repo).
# CLAP comes from clap-juce-extensions at the pinned commit in plugin/CMakeLists.txt, fetched pristine.
# Do not point FETCHCONTENT_SOURCE_DIR_CLAP-JUCE-EXTENSIONS at a modified checkout: a patched wrapper
# changes state-load behaviour and makes the state-reproducibility checks fail (seen 2026-12-16).
set -e
export PATH=/usr/local/bin:$PATH
JUCE=${1:?JUCE 8 checkout}
cmake -S src/plugin -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64" -DCMAKE_OSX_DEPLOYMENT_TARGET=10.15 -DEXPOSE_JUCE_DIR="$JUCE"
nice -n 10 cmake --build build --config Release -j4
