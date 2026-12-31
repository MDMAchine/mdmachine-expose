# EXPOSE slice 4: EXPOSE Send and EXPOSE Return plugin skeletons.
#
# JUCE 8 under its AGPLv3 option (see SUBMISSION_DECLARATION.md). Targets:
#   ExposeSend   -> VST3, CLAP, Standalone (AU also declared when building on Apple)
#   ExposeReturn -> VST3, CLAP, Standalone (AU also declared when building on Apple)
#
# Configure (Windows example, build outside the source tree):
#   cmake -S plugin -B <build dir> -DEXPOSE_JUCE_DIR=<path to a JUCE 8 checkout>
#   cmake --build <build dir> --config Release --target ExposeSend_Standalone ExposeReturn_Standalone
#
# CLAP comes from clap-juce-extensions, fetched at configure time. To build
# offline, point FETCHCONTENT_SOURCE_DIR_CLAP-JUCE-EXTENSIONS at a local checkout.
cmake_minimum_required(VERSION 3.22)
project(EXPOSE VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(EXPOSE_JUCE_DIR "" CACHE PATH "JUCE 8 checkout (AGPLv3 option). Required.")
if(NOT EXISTS "${EXPOSE_JUCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Set -DEXPOSE_JUCE_DIR=<JUCE 8 checkout>; '${EXPOSE_JUCE_DIR}' has no CMakeLists.txt")
endif()

include(FetchContent)
FetchContent_Declare(clap-juce-extensions
    GIT_REPOSITORY https://github.com/free-audio/clap-juce-extensions
    GIT_TAG        55525c9858d4b25687be7759a5e0f70eccef218e)
FetchContent_MakeAvailable(clap-juce-extensions)

add_subdirectory("${EXPOSE_JUCE_DIR}" "${CMAKE_BINARY_DIR}/juce")

set(EXPOSE_FORMATS VST3 Standalone CLAP)
if(APPLE)
    list(APPEND EXPOSE_FORMATS AU)
endif()

# expose_add_plugin(<target> <product name> <plugin code> <clap id> <return 0|1>)
function(expose_add_plugin TARGET PRODUCT CODE CLAP_ID IS_RETURN)
    juce_add_plugin(${TARGET}
        COMPANY_NAME             "MDMAchine"
        PLUGIN_MANUFACTURER_CODE Mdma
        PLUGIN_CODE              ${CODE}
        FORMATS                  ${EXPOSE_FORMATS}
        PRODUCT_NAME             "${PRODUCT}"
        IS_SYNTH                 FALSE
        NEEDS_MIDI_INPUT         FALSE
        NEEDS_MIDI_OUTPUT        FALSE
        IS_MIDI_EFFECT           FALSE
        COPY_PLUGIN_AFTER_BUILD  FALSE
        VST3_CATEGORIES          Fx Analyzer
        AU_MAIN_TYPE             kAudioUnitType_Effect)

    clap_juce_extensions_plugin(TARGET ${TARGET}
        CLAP_ID       ${CLAP_ID}
        CLAP_FEATURES audio-effect analyzer utility)

    target_sources(${TARGET} PRIVATE
        src/ExposeEntry.cpp
        src/ExposeProcessor.cpp
        src/ExposeEditor.cpp)

    target_compile_definitions(${TARGET} PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_DISPLAY_SPLASH_SCREEN=0
        EXPOSE_ROLE_RETURN=${IS_RETURN})

    target_link_libraries(${TARGET}
        PRIVATE
            juce::juce_audio_utils
            juce::juce_gui_basics
        PUBLIC
            juce::juce_recommended_config_flags
            juce::juce_recommended_lto_flags
            juce::juce_recommended_warning_flags)
endfunction()

expose_add_plugin(ExposeSend   "EXPOSE Send"   Exsd "audio.mdmachine.expose.send"   0)
expose_add_plugin(ExposeReturn "EXPOSE Return" Exrt "audio.mdmachine.expose.return" 1)

# Slice 5 live test: drives the real Send and Return processors (and snapshots their editors)
# in one console exe. Not part of the default build:
#   cmake --build <build dir> --config Release --target ExposeCalibrateTest
juce_add_console_app(ExposeCalibrateTest PRODUCT_NAME "ExposeCalibrateTest")
set_target_properties(ExposeCalibrateTest PROPERTIES EXCLUDE_FROM_ALL ON)
target_sources(ExposeCalibrateTest PRIVATE
    test/CalibrateModeTest.cpp
    src/ExposeProcessor.cpp
    src/ExposeEditor.cpp)
target_compile_definitions(ExposeCalibrateTest PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    EXPOSE_ROLE_RETURN=0)
target_link_libraries(ExposeCalibrateTest
    PRIVATE
        juce::juce_audio_utils
        juce::juce_gui_basics
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)

# Slice 6 live test: Mode 02 DIFFERENCE through the real Send and Return processors.
#   cmake --build <build dir> --config Release --target ExposeDifferenceTest
juce_add_console_app(ExposeDifferenceTest PRODUCT_NAME "ExposeDifferenceTest")
set_target_properties(ExposeDifferenceTest PROPERTIES EXCLUDE_FROM_ALL ON)
target_sources(ExposeDifferenceTest PRIVATE
    test/DifferenceModeTest.cpp
    src/ExposeProcessor.cpp
    src/ExposeEditor.cpp)
target_compile_definitions(ExposeDifferenceTest PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    EXPOSE_ROLE_RETURN=0)
target_link_libraries(ExposeDifferenceTest
    PRIVATE
        juce::juce_audio_utils
        juce::juce_gui_basics
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)

# Mode 03 MEASURE live test: the VERIFY stimulus through the real Send and Return processors.
#   cmake --build <build dir> --config Release --target ExposeMeasureTest
juce_add_console_app(ExposeMeasureTest PRODUCT_NAME "ExposeMeasureTest")
set_target_properties(ExposeMeasureTest PROPERTIES EXCLUDE_FROM_ALL ON)
target_sources(ExposeMeasureTest PRIVATE
    test/MeasureModeTest.cpp
    src/ExposeProcessor.cpp
    src/ExposeEditor.cpp)
target_compile_definitions(ExposeMeasureTest PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    EXPOSE_ROLE_RETURN=0)
target_link_libraries(ExposeMeasureTest
    PRIVATE
        juce::juce_audio_utils
        juce::juce_gui_basics
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags)
