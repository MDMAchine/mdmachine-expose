#include "ExposeEditor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

ExposeEditor::ExposeEditor(ExposeProcessor& p)
    : juce::AudioProcessorEditor(&p), proc_(p), vblank_(this, [this] {
          const std::uint32_t v = proc_.calVersion();
          if (v != seenVersion_) {
              seenVersion_ = v;
              repaint();
          }
      }) {
    // setSize last: it triggers the first resized()/paint.
    setSize(expose::frame::kWidth, expose::frame::kHeight);
}

void ExposeEditor::paint(juce::Graphics& g) {
    const double scale = std::max(1.0, static_cast<double>(g.getInternalContext().getPhysicalPixelScaleFactor()));
    const int pw = std::max(1, static_cast<int>(std::lround(getWidth() * scale)));
    const int ph = std::max(1, static_cast<int>(std::lround(getHeight() * scale)));

    const expose::frame::CalView cal = proc_.calView();
    const expose::frame::DiffView dif = proc_.diffView();
    const expose::frame::MeasView meas = proc_.measView();
    const int lastMode = proc_.lastRunMode();
    if (!cacheValid_ || !(cal == cacheCal_) || !(dif == cacheDiff_) || !(meas == cacheMeas_) || lastMode != cacheLastMode_ || selMode_ != cacheSelMode_ || pw != cacheW_ || ph != cacheH_ || scale != cacheScale_ || state_.aboutOpen != cacheAbout_) {
        expose::ui::Canvas cv(pw, ph, expose::ui::Theme{}.bg);
        expose::frame::compose(cv, state_, scale, proc_.role(), expose::ui::Theme{}, cal, dif, meas, lastMode, selMode_);

        cache_ = juce::Image(juce::Image::ARGB, pw, ph, false);
        juce::Image::BitmapData bd(cache_, juce::Image::BitmapData::writeOnly);
        const std::vector<std::uint8_t>& rgba = cv.rgba();
        for (int y = 0; y < ph; ++y) {
            std::uint8_t* dst = bd.getLinePointer(y);
            const std::uint8_t* src = rgba.data() + static_cast<size_t>(y) * static_cast<size_t>(pw) * 4u;
            for (int x = 0; x < pw; ++x) {  // canvas is opaque RGBA, JUCE ARGB is BGRA in memory
                dst[x * 4 + 0] = src[x * 4 + 2];
                dst[x * 4 + 1] = src[x * 4 + 1];
                dst[x * 4 + 2] = src[x * 4 + 0];
                dst[x * 4 + 3] = 255;
            }
        }
        cacheW_ = pw;
        cacheH_ = ph;
        cacheScale_ = scale;
        cacheAbout_ = state_.aboutOpen;
        cacheCal_ = cal;
        cacheDiff_ = dif;
        cacheMeas_ = meas;
        cacheLastMode_ = lastMode;
        cacheSelMode_ = selMode_;
        cacheValid_ = true;
    }
    g.drawImage(cache_, getLocalBounds().toFloat());
}

void ExposeEditor::mouseUp(const juce::MouseEvent& e) {
    const expose::frame::FrameLayout F =
        expose::frame::layoutFrame(getWidth(), getHeight(), 1.0, proc_.role());
    const int hit = expose::frame::stripClick(expose::frame::layoutStrip(getWidth(), getHeight(), 1.0), state_,
                                              proc_.role(), e.position.x, e.position.y);
    if (hit >= 1 && hit <= 3) {
        if (hit != selMode_) {
            selMode_ = hit;
            repaint();
        }
        return;
    }
    if (hit == 4) {  // FIRE BURST: play the selected mode's stimulus (Send)
        if (selMode_ == 1) proc_.requestCalibrate();
        if (selMode_ == 2) proc_.requestDifference();
        if (selMode_ == 3) proc_.requestMeasure();
        return;
    }
    bool openSite = false, calClick = false, diffClick = false, measClick = false;
    const bool changed = expose::frame::handleClick(state_, F, e.position.x, e.position.y, openSite, &calClick,
                                                    proc_.role(), &diffClick, &measClick);
    if (calClick) proc_.requestCalibrate();
    if (diffClick) proc_.requestDifference();
    if (measClick) proc_.requestMeasure();
    if (openSite) juce::URL(expose::frame::kSiteUrl).launchInDefaultBrowser();
    if (changed) repaint();
}

void ExposeEditor::mouseMove(const juce::MouseEvent& e) {
    const expose::frame::FrameLayout F =
        expose::frame::layoutFrame(getWidth(), getHeight(), 1.0, proc_.role());
    const bool link = F.ui.about.contains(e.position.x, e.position.y) ||
                      (state_.aboutOpen && F.url.contains(e.position.x, e.position.y));
    setMouseCursor(link ? juce::MouseCursor::PointingHandCursor : juce::MouseCursor::NormalCursor);
}
