// EXPOSE slice 4: plugin skeleton processor (shared by EXPOSE Send and EXPOSE Return).
// The skeleton passes audio through untouched; the measurement chain (slices 5 to 13)
// is wired in later slices. Stereo or mono in equals out.
#pragma once

#include <juce_audio_processors/juce_audio_processors.h>

#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

#include "../../cpp/expose/CalibrateMode.h"
#include "../../cpp/expose/MeasureMode.h"
#include "ExposeFrame.h"

class ExposeProcessor : public juce::AudioProcessor {
public:
    explicit ExposeProcessor(expose::frame::Role role);
    ~ExposeProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return name_; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    // EXPOSE has no user parameters. The state is a small versioned blob (magic, version, role)
    // so a host or the CLAP state tests get a stable, deterministic round trip; a blob that is
    // not ours (wrong magic, version or role) is ignored.
    void getStateInformation(juce::MemoryBlock&) override;
    void setStateInformation(const void*, int) override;

    expose::frame::Role role() const { return role_; }

    // Mode 01 CALIBRATE. Send: requestCalibrate() (message thread) plays the burst.
    // Return: calView() reports what it detected. calVersion() changes on every update.
    void requestCalibrate() { calRequested_.store(true, std::memory_order_release); }
    expose::frame::CalView calView() const;
    // Mode 02 DIFFERENCE. Send: requestDifference() plays the same burst as the reference.
    // Return: diffView() reports the null of the captured chain output against that reference.
    void requestDifference() { diffRequested_.store(true, std::memory_order_release); }
    expose::frame::DiffView diffView() const;
    // Mode 03 MEASURE. Send: requestMeasure() plays the VERIFY stimulus (stepped 1 kHz THD, 16.5k/19.1k probes).
    // Return: measView() reports THD per step and the inharmonic foldback floor per probe.
    void requestMeasure() { measRequested_.store(true, std::memory_order_release); }
    expose::frame::MeasView measView() const;
    // Return right column: which of DIFFERENCE (2) / MEASURE (3) ran last since prepareToPlay (0 = neither).
    int lastRunMode() const { return lastMode_.load(std::memory_order_acquire); }
    std::uint32_t calVersion() const { return version_.load(std::memory_order_acquire); }

private:
    using State = expose::frame::CalState;
    using DState = expose::frame::DiffState;
    void setState(State s) {
        state_.store(static_cast<int>(s), std::memory_order_release);
        version_.fetch_add(1, std::memory_order_release);
    }
    void setDiff(DState s) {
        dstate_.store(static_cast<int>(s), std::memory_order_release);
        version_.fetch_add(1, std::memory_order_release);
    }
    void setMeas(DState s) {
        mstate_.store(static_cast<int>(s), std::memory_order_release);
        version_.fetch_add(1, std::memory_order_release);
    }
    void setModeState(int mode, DState d, State c) {
        if (mode == 2 || mode == 3) lastMode_.store(mode, std::memory_order_release);  // before the state, so a reader of the new state sees the new mode
        if (mode == 3) setMeas(d);
        else if (mode == 2) setDiff(d);
        else setState(c);
    }
    // Return capture flow: 0 idle, 1 capturing, 2 analysing (the views above hold the user-facing state).
    enum Flow { kIdle = 0, kCapturing = 1, kAnalysing = 2 };
    void startCapture(const expose::calmode::LinkSnapshot& snap, const juce::AudioBuffer<float>& buffer);
    void workerLoop();
    void storeLatency(std::atomic<double>& smp, std::atomic<double>& ms, std::atomic<bool>& have, double lagSamples);

    expose::frame::Role role_;
    juce::String name_;
    expose::calmode::Link link_;

    // Shared view (written by the audio thread or the worker, read by the editor).
    std::atomic<int> state_{0};
    std::atomic<std::uint32_t> version_{0};
    std::atomic<double> sentDb_{0.0}, receivedDb_{0.0}, deltaDb_{0.0}, corr_{0.0};
    std::atomic<int> polarity_{1};
    std::atomic<bool> haveSent_{false};
    std::atomic<int> dstate_{0};
    std::atomic<double> dResidualDb_{0.0}, dLevelDbfs_{0.0}, dCalGainDb_{0.0}, dCorr_{0.0};
    std::atomic<bool> dUsedCal_{false};
    // Matched-filter latency of the last result per mode (samples, ms); written by the worker only.
    std::atomic<double> calLatSmp_{0.0}, calLatMs_{0.0}, dLatSmp_{0.0}, dLatMs_{0.0};
    std::atomic<bool> calHaveLat_{false}, dHaveLat_{false};
    // Mode 03 MEASURE results (worker writes, editor reads).
    std::atomic<int> mstate_{0};
    std::atomic<int> lastMode_{0};  // 0 none, 2 DIFFERENCE, 3 MEASURE (setModeState writes, editor reads)
    std::atomic<double> mThdDb_[expose::measmode::kSteps], mThdPct_[expose::measmode::kSteps], mFundDbfs_[expose::measmode::kSteps];
    std::atomic<double> mFloorTotal_[expose::measmode::kProbes], mFloorPeak_[expose::measmode::kProbes];
    std::atomic<double> mCorr_{0.0}, mLatSmp_{0.0}, mLatMs_{0.0};
    // measView() snapshot of the stimulus header (meas_ is rebuilt in prepareToPlay, so the
    // message thread never reads meas_ itself).
    std::atomic<double> mLevel_[expose::measmode::kSteps];
    std::atomic<int> mFs_{0};
    std::atomic<bool> mHaveLat_{false};
    expose::measmode::Stimulus meas_;  // built in prepareToPlay (both roles); read-only afterwards; never read on the worker thread (it rebuilds its own from mFs_)
    std::vector<float> measX_;         // Send: the stimulus as played
    // Gain alignment taken from the last CALIBRATE match on this Return (received minus sent, dB).
    std::atomic<double> calGainDb_{0.0};
    std::atomic<bool> haveCal_{false};

    double fs_ = 48000.0;
    int block_ = 512;
    int leadIn_ = expose::calmode::kMinLeadIn;

    // Send: burst playout (everything allocated in prepareToPlay).
    std::atomic<bool> calRequested_{false};
    std::atomic<bool> diffRequested_{false};
    std::atomic<bool> measRequested_{false};
    int sendMode_ = 1;
    std::vector<float> burst_;
    double burstDb_ = 0.0;
    bool sending_ = false;
    std::size_t sendPos_ = 0;

    // Return: capture buffer and the analysis worker.
    std::uint32_t lastSerial_ = 0;
    std::atomic<int> flow_{0};
    int mode_ = 1;  // 1 CALIBRATE, 2 DIFFERENCE, 3 MEASURE: what the running capture is for
    std::vector<float> cap_;
    std::size_t capPos_ = 0, capLen_ = 0;
    expose::calmode::LinkSnapshot trig_;
    std::thread worker_;
    // Audio-thread to worker handoff: atomic flags only, the audio thread never locks or notifies.
    // job_ is set (release) by the audio thread once cap_, trig_ and mode_ are written; the worker
    // polls it, raises busy_ before it lowers job_, and prepareToPlay (message thread) reads job_
    // then busy_, so "no job and not busy" really means the capture buffer is free.
    std::atomic<bool> job_{false}, quit_{false}, busy_{false};
};
