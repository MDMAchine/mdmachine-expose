#include "ExposeProcessor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include "ExposeEditor.h"

using expose::frame::CalState;

namespace {
constexpr std::uint32_t kStateMagic = 0x53505845u;  // "EXPS" little endian
constexpr std::uint32_t kStateVersion = 1u;
}  // namespace

void ExposeProcessor::getStateInformation(juce::MemoryBlock& dest) {
    juce::MemoryOutputStream out(dest, false);
    out.writeInt(static_cast<int>(kStateMagic));
    out.writeInt(static_cast<int>(kStateVersion));
    out.writeInt(static_cast<int>(role_));
}

void ExposeProcessor::setStateInformation(const void* data, int size) {
    if (data == nullptr || size < 12) return;
    juce::MemoryInputStream in(data, static_cast<size_t>(size), false);
    const auto magic = static_cast<std::uint32_t>(in.readInt());
    const auto version = static_cast<std::uint32_t>(in.readInt());
    const auto role = in.readInt();
    if (magic != kStateMagic || version != kStateVersion || role != static_cast<int>(role_)) return;
    // Nothing else to restore: EXPOSE keeps no user settings, results are per capture.
}

ExposeProcessor::ExposeProcessor(expose::frame::Role role)
    : juce::AudioProcessor(BusesProperties()
                               .withInput("Input", juce::AudioChannelSet::stereo(), true)
                               .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      role_(role),
      name_(role == expose::frame::Role::Send ? "EXPOSE Send" : "EXPOSE Return") {
    if (role_ == expose::frame::Role::Return) worker_ = std::thread([this] { workerLoop(); });
}

ExposeProcessor::~ExposeProcessor() {
    quit_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
}

void ExposeProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    // Wait for a running analysis before the capture buffer is touched.
    while (job_.load() || busy_.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    fs_ = sampleRate > 0.0 ? sampleRate : 48000.0;
    block_ = std::max(1, samplesPerBlock);
    leadIn_ = expose::calmode::leadInFor(block_);
    sending_ = false;
    sendPos_ = 0;
    capPos_ = capLen_ = 0;
    calRequested_.store(false);
    diffRequested_.store(false);
    measRequested_.store(false);
    mstate_.store(0);
    mHaveLat_.store(false);
    meas_ = expose::measmode::makeStimulus(fs_);
    for (int j = 0; j < expose::measmode::kSteps; ++j) mLevel_[j].store(meas_.levels[j]);
    mFs_.store(meas_.fs);
    flow_.store(kIdle);
    haveCal_.store(false);
    calGainDb_.store(0.0);
    dstate_.store(0);
    calHaveLat_.store(false);
    dHaveLat_.store(false);
    if (role_ == expose::frame::Role::Send) {
        const std::vector<double> b = expose::calibrate::makeBurst(fs_);
        burst_.resize(b.size());
        for (std::size_t i = 0; i < b.size(); ++i) burst_[i] = static_cast<float>(b[i]);
        burstDb_ = expose::calmode::rmsDb(b.data(), b.size(), b.size());
        measX_.resize(meas_.x.size());
        for (std::size_t i = 0; i < meas_.x.size(); ++i) measX_[i] = static_cast<float>(meas_.x[i]);
        sentDb_.store(burstDb_);
        haveSent_.store(true);
    } else {
        cap_.assign(std::max(expose::calmode::captureLength(fs_, 65536), expose::measmode::captureLength(meas_, 65536)), 0.0f);
        lastSerial_ = link_.read().serial;  // ignore bursts sent before this prepare
        haveSent_.store(false);
    }
    setState(CalState::Idle);
    lastMode_.store(0, std::memory_order_release);
    setDiff(DState::Idle);
    setMeas(DState::Idle);
}

bool ExposeProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto out = layouts.getMainOutputChannelSet();
    if (out != juce::AudioChannelSet::mono() && out != juce::AudioChannelSet::stereo()) return false;
    return out == layouts.getMainInputChannelSet();
}

void ExposeProcessor::startCapture(const expose::calmode::LinkSnapshot& snap, const juce::AudioBuffer<float>&) {
    trig_ = snap;
    lastSerial_ = snap.serial;
    mode_ = (snap.mode == 2 || snap.mode == 3) ? static_cast<int>(snap.mode) : 1;
    sentDb_.store(snap.sentRmsDb);
    haveSent_.store(true);
    if (std::fabs(snap.sampleRate - fs_) > 0.5) {
        setModeState(mode_, DState::RateMismatch, CalState::RateMismatch);
        return;
    }
    calHaveLat_.store(false, std::memory_order_release);  // the readout always belongs to the latest capture
    dHaveLat_.store(false, std::memory_order_release);
    mHaveLat_.store(false, std::memory_order_release);
    capLen_ = std::min(cap_.size(), mode_ == 3 ? expose::measmode::captureLength(meas_, static_cast<int>(snap.leadIn))
                                               : expose::calmode::captureLength(fs_, static_cast<int>(snap.leadIn)));
    capPos_ = 0;
    flow_.store(kCapturing, std::memory_order_release);
    setModeState(mode_, DState::Capturing, CalState::Capturing);
}

void ExposeProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) {
    juce::ScopedNoDenormals noDenormals;
    const int numIn = getTotalNumInputChannels();
    const int numOut = getTotalNumOutputChannels();
    const int n = buffer.getNumSamples();
    for (int ch = numIn; ch < numOut; ++ch) buffer.clear(ch, 0, n);

    if (role_ == expose::frame::Role::Send) {
        // Idle: pass-through, the buffer is left bit for bit as the host gave it.
        int want = 0;
        if (!sending_) {
            if (calRequested_.exchange(false, std::memory_order_acq_rel)) want = 1;
            else if (diffRequested_.exchange(false, std::memory_order_acq_rel)) want = 2;
            else if (measRequested_.exchange(false, std::memory_order_acq_rel)) want = 3;
        }
        if (want != 0 && !burst_.empty()) {
            link_.publish(fs_, burstDb_, static_cast<std::uint32_t>(burst_.size()), static_cast<std::uint32_t>(leadIn_),
                          static_cast<std::uint32_t>(want));
            sending_ = true;
            sendMode_ = want;
            sendPos_ = 0;
            setModeState(want, DState::Sending, CalState::Sending);
        }
        if (sending_) {
            const std::vector<float>& play = sendMode_ == 3 ? measX_ : burst_;
            const std::size_t total = static_cast<std::size_t>(leadIn_) + play.size();
            for (int i = 0; i < n; ++i) {
                float v = 0.0f;
                if (sendPos_ >= static_cast<std::size_t>(leadIn_) && sendPos_ < total)
                    v = play[sendPos_ - static_cast<std::size_t>(leadIn_)];
                for (int ch = 0; ch < numOut; ++ch) buffer.setSample(ch, i, v);
                if (sendPos_ < total) ++sendPos_;
            }
            if (sendPos_ >= total) {
                sending_ = false;
                setModeState(sendMode_, DState::Done, CalState::Done);
            }
        }
        return;
    }

    // Return: pass-through always; listen for a burst on the link and record channel 0.
    if (flow_.load(std::memory_order_acquire) == kIdle) {
        const expose::calmode::LinkSnapshot snap = link_.read();
        if (snap.serial != lastSerial_) startCapture(snap, buffer);
    }
    if (flow_.load(std::memory_order_acquire) == kCapturing && numIn > 0) {
        const float* in = buffer.getReadPointer(0);
        const int take = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(n), capLen_ - capPos_));
        std::copy(in, in + take, cap_.begin() + static_cast<std::ptrdiff_t>(capPos_));
        capPos_ += static_cast<std::size_t>(take);
        if (capPos_ >= capLen_) {
            flow_.store(kAnalysing, std::memory_order_release);
            setModeState(mode_, DState::Analysing, State::Analysing);
            job_.store(true, std::memory_order_seq_cst);  // lock-free handoff; the worker polls it
        }
    }
}

// Chain latency = where the matched filter found the burst in the capture, minus the lead-in silence
// Send played before it. Exact when Send and Return process the same host cycle (one chain); the
// worker thread only.
void ExposeProcessor::storeLatency(std::atomic<double>& smp, std::atomic<double>& ms, std::atomic<bool>& have,
                                   double lagSamples) {
    const double lat = lagSamples - static_cast<double>(trig_.leadIn);
    smp.store(lat);
    ms.store(1000.0 * lat / fs_);
    have.store(true, std::memory_order_release);
}

void ExposeProcessor::workerLoop() {
    while (!quit_.load(std::memory_order_acquire)) {
        if (!job_.load(std::memory_order_seq_cst)) {
            // Idle: a short poll costs nothing against an analysis that only starts after a multi-second
            // capture, and keeps every blocking primitive off the audio thread.
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            continue;
        }
        busy_.store(true, std::memory_order_seq_cst);  // raised before job_ drops (see the header)
        job_.store(false, std::memory_order_seq_cst);
        if (mode_ == 3) {
            // Own copy of the stimulus, rebuilt from the mFs_ snapshot (deterministic from fs, like
            // makeBurst below): prepareToPlay may rewrite the member stimulus while this runs.
            const expose::measmode::Stimulus stim = expose::measmode::makeStimulus(static_cast<double>(mFs_.load()));
            const expose::measmode::Result m =
                expose::measmode::analyse(cap_.data(), capLen_, stim, trig_.sentRmsDb, static_cast<int>(trig_.leadIn));
            mCorr_.store(m.correlation);
            if (m.detected) {
                for (int j = 0; j < expose::measmode::kSteps; ++j) {
                    mThdDb_[j].store(m.thdDb[j]);
                    mThdPct_[j].store(m.thdPct[j]);
                    mFundDbfs_[j].store(m.fundamentalDbfs[j]);
                }
                for (int p = 0; p < expose::measmode::kProbes; ++p) {
                    mFloorTotal_[p].store(m.floorTotalDbfs[p]);
                    mFloorPeak_[p].store(m.floorPeakDbfs[p]);
                }
                storeLatency(mLatSmp_, mLatMs_, mHaveLat_, m.lagSamples);
            }
            flow_.store(kIdle, std::memory_order_release);
            setMeas(m.noSignal ? DState::NoSignal : (m.detected ? DState::Done : DState::NotFound));
            busy_.store(false, std::memory_order_seq_cst);
            continue;
        }
        const std::vector<double> ref = expose::calibrate::makeBurst(fs_);
        if (mode_ == 2) {
            const expose::calmode::DiffResult d = expose::calmode::analyseDifference(
                cap_.data(), capLen_, ref, fs_, calGainDb_.load(), haveCal_.load());
            dCorr_.store(d.correlation);
            if (d.detected) {
                dResidualDb_.store(d.residualDb);
                dLevelDbfs_.store(d.residualDbfs);
                dCalGainDb_.store(d.calGainDb);
                dUsedCal_.store(d.usedCal);
                storeLatency(dLatSmp_, dLatMs_, dHaveLat_, d.lagSamples);
            }
            flow_.store(kIdle, std::memory_order_release);
            setDiff(d.noSignal ? DState::NoSignal : (d.detected ? DState::Done : DState::NotFound));
        } else {
            const expose::calmode::ModeResult r = expose::calmode::analyse(cap_.data(), capLen_, ref, trig_.sentRmsDb);
            corr_.store(r.correlation);
            polarity_.store(r.polarity);
            if (r.detected) {
                receivedDb_.store(r.receivedDb);
                deltaDb_.store(r.deltaDb);
                calGainDb_.store(r.deltaDb);  // gain alignment for later DIFFERENCE runs
                haveCal_.store(true);
                storeLatency(calLatSmp_, calLatMs_, calHaveLat_, r.lagSamples);
            }
            flow_.store(kIdle, std::memory_order_release);
            setState(r.detected ? CalState::Done : CalState::NotFound);
        }
        busy_.store(false, std::memory_order_seq_cst);
    }
}

expose::frame::CalView ExposeProcessor::calView() const {
    expose::frame::CalView v;
    v.state = static_cast<CalState>(state_.load(std::memory_order_acquire));
    v.haveSent = haveSent_.load();
    v.sentDb = sentDb_.load();
    v.receivedDb = receivedDb_.load();
    v.deltaDb = deltaDb_.load();
    v.correlation = corr_.load();
    v.polarity = polarity_.load();
    v.haveLatency = calHaveLat_.load(std::memory_order_acquire);
    v.latencySamples = calLatSmp_.load();
    v.latencyMs = calLatMs_.load();
    return v;
}

expose::frame::DiffView ExposeProcessor::diffView() const {
    expose::frame::DiffView v;
    v.state = static_cast<DState>(dstate_.load(std::memory_order_acquire));
    v.residualDb = dResidualDb_.load();
    v.levelDbfs = dLevelDbfs_.load();
    v.calGainDb = dCalGainDb_.load();
    v.correlation = dCorr_.load();
    v.usedCal = dUsedCal_.load();
    v.haveLatency = dHaveLat_.load(std::memory_order_acquire);
    v.latencySamples = dLatSmp_.load();
    v.latencyMs = dLatMs_.load();
    return v;
}

expose::frame::MeasView ExposeProcessor::measView() const {
    expose::frame::MeasView v;
    v.state = static_cast<DState>(mstate_.load(std::memory_order_acquire));
    v.fs = mFs_.load();
    for (int j = 0; j < expose::measmode::kSteps; ++j) {
        v.levels[j] = mLevel_[j].load();
        v.thdDb[j] = mThdDb_[j].load();
        v.thdPct[j] = mThdPct_[j].load();
        v.fundamentalDbfs[j] = mFundDbfs_[j].load();
    }
    for (int p = 0; p < expose::measmode::kProbes; ++p) {
        v.probeHz[p] = expose::verify::kProbeFreqsHz[p];
        v.floorTotalDbfs[p] = mFloorTotal_[p].load();
        v.floorPeakDbfs[p] = mFloorPeak_[p].load();
    }
    v.correlation = mCorr_.load();
    v.haveLatency = mHaveLat_.load(std::memory_order_acquire);
    v.latencySamples = mLatSmp_.load();
    v.latencyMs = mLatMs_.load();
    return v;
}

juce::AudioProcessorEditor* ExposeProcessor::createEditor() { return new ExposeEditor(*this); }
