// EXPOSE slice 4: plugin editor. Paints through the slice 14 CPU vector UI
// (plugin/src/ExposeFrame.h) and blits the RGBA canvas; no GPU API, no font file.
#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

#include "ExposeProcessor.h"

class ExposeEditor : public juce::AudioProcessorEditor {
public:
    explicit ExposeEditor(ExposeProcessor& p);
    ~ExposeEditor() override = default;

    void paint(juce::Graphics& g) override;
    void mouseUp(const juce::MouseEvent& e) override;
    void mouseMove(const juce::MouseEvent& e) override;

    static constexpr const char* kVersion = "1.0.0";

private:
    ExposeProcessor& proc_;
    expose::ui::UiState state_;
    juce::Image cache_;
    int cacheW_ = 0, cacheH_ = 0;
    double cacheScale_ = 0.0;
    bool cacheAbout_ = false;
    bool cacheValid_ = false;
    expose::frame::CalView cacheCal_;
    expose::frame::DiffView cacheDiff_;
    expose::frame::MeasView cacheMeas_;
    int cacheLastMode_ = 0;
    int selMode_ = 1;  // control strip tab: 1 CALIBRATE, 2 DIFFERENCE, 3 MEASURE
    int cacheSelMode_ = 0;
    std::uint32_t seenVersion_ = 0;
    juce::VBlankAttachment vblank_;
};
