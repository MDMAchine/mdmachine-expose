"""Mode 03 MEASURE worker snapshot, driven through the live entrypoint ExposeProcessor::workerLoop.

The live caller of the MEASURE analysis is the worker thread's workerLoop(). This test does not
re-type it: it lifts the real `if (mode_ == 3) { ... }` block out of plugin/src/ExposeProcessor.cpp,
drops it into a JUCE-free processor stub with the same member names, compiles it against the real
cpp/expose/MeasureMode.h and runs one analysis through it.

The interleaving it replays is reachable today: prepareToPlay() assigns meas_ (the new-rate
stimulus) BEFORE it stores mFs_. A host re-prepare from 48 kHz to 44.1 kHz that lands while the worker
is starting an analysis of a 48 kHz capture leaves meas_ at 44.1 kHz and mFs_ still at 48 kHz. A
worker that reads meas_ analyses the 48 kHz capture against the 44.1 kHz stimulus (wrong windows,
wrong tone bin); a worker that rebuilds its stimulus from the mFs_ snapshot measures it correctly.

Capture: the real 48 kHz MEASURE stimulus through a unity chain, burst at leadIn + 37 samples.
Expected: Done, THD under -100 dB at every step, fundamental within 0.02 dB of each step level,
lag exactly leadIn + 37.
EXPOSE_WORKER_ROOT=<tree> points it at another checkout (fail-first on master).
No compiler FAILS (never skips).

    python -m pytest tests/test_measure_worker_snapshot_live.py -q -s
"""
import os
import re
import subprocess
import sys

ROOT = os.environ.get("EXPOSE_WORKER_ROOT") or os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROC = os.path.join(ROOT, "plugin", "src", "ExposeProcessor.cpp")
MEAS = os.path.join(ROOT, "cpp", "expose", "MeasureMode.h")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_abx_cpp_live import _compile  # noqa: E402

DELAY = 37


def _mode3_block():
    src = open(PROC, encoding="utf-8").read()
    fn = src[src.index("void ExposeProcessor::workerLoop("):]
    i = fn.index("if (mode_ == 3) {")
    depth = 0
    for k in range(fn.index("{", i), len(fn)):
        if fn[k] == "{":
            depth += 1
        elif fn[k] == "}":
            depth -= 1
            if depth == 0:
                return fn[i:k + 1]
    raise AssertionError("unbalanced mode 3 block in workerLoop")


DRIVER = r'''
#include "%(meas)s"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <vector>

namespace ms = expose::measmode;
enum class DState { Idle, Capturing, Analysing, Done, NotFound, NoSignal };
constexpr int kIdle = 0;

struct Proc {
    int mode_ = 3;
    std::vector<float> cap_;
    std::size_t capLen_ = 0;
    expose::calmode::LinkSnapshot trig_;
    ms::Stimulus meas_;
    std::atomic<int> mFs_{0};
    std::atomic<double> mThdDb_[ms::kSteps], mThdPct_[ms::kSteps], mFundDbfs_[ms::kSteps];
    std::atomic<double> mFloorTotal_[ms::kProbes], mFloorPeak_[ms::kProbes];
    std::atomic<double> mCorr_{0.0}, mLatSmp_{0.0}, mLatMs_{0.0};
    std::atomic<bool> mHaveLat_{false}, busy_{true};
    std::atomic<int> flow_{1};
    DState state = DState::Analysing;
    void setMeas(DState s) { state = s; }
    template <class A, class B, class C>
    void storeLatency(A& smp, B&, C& have, double lag) { smp.store(lag); have.store(true); }

    void workerOnce() {
        do {
%(block)s
        } while (false);
    }
};

int main() {
    const double capFs = 48000.0, newFs = 44100.0;
    const int leadIn = expose::calmode::leadInFor(512);
    const ms::Stimulus played = ms::makeStimulus(capFs);
    Proc p;
    // prepareToPlay(48k) earlier: both meas_ and mFs_ at 48k; the 48k capture is recorded.
    p.trig_.leadIn = static_cast<std::uint32_t>(leadIn);
    p.trig_.sentRmsDb = expose::calmode::burstRmsDb(capFs);
    p.capLen_ = ms::captureLength(played, leadIn);
    p.cap_.assign(p.capLen_, 0.0f);
    for (std::size_t i = 0; i < played.x.size() && leadIn + %(delay)d + i < p.capLen_; ++i)
        p.cap_[leadIn + %(delay)d + i] = static_cast<float>(played.x[i]);
    p.mFs_.store(played.fs);
    // Host re-prepare to 44.1k caught between "meas_ = makeStimulus(fs_)" and "mFs_.store(meas_.fs)".
    p.meas_ = ms::makeStimulus(newFs);
    p.workerOnce();
    std::printf("STATE %%d\n", static_cast<int>(p.state));
    std::printf("LAG %%.3f EXPECT %%d\n", p.mLatSmp_.load(), leadIn + %(delay)d);
    for (int j = 0; j < ms::kSteps; ++j)
        std::printf("STEP %%d level=%%.2f thd=%%.2f fund=%%.4f\n", j, played.levels[j], p.mThdDb_[j].load(), p.mFundDbfs_[j].load());
    return 0;
}
'''


def test_worker_loop_measures_through_reprepare(tmp_path):
    block = _mode3_block()
    print("lifted workerLoop mode 3 block (%s):\n%s" % (PROC, block))
    src = tmp_path / "worker_snapshot.cpp"
    src.write_text(DRIVER % {"meas": MEAS.replace("\\", "/"), "block": block, "delay": DELAY})
    exe = str(tmp_path / ("worker_snapshot.exe" if os.name == "nt" else "worker_snapshot"))
    ok, log = _compile(str(src), exe, str(tmp_path))
    print("compile ok=%s root=%s" % (ok, ROOT))
    assert ok, "lifted workerLoop block failed to compile against MeasureMode.h:\n" + log[-3000:]
    r = subprocess.run([exe], capture_output=True, text=True, timeout=300)
    print(r.stdout, "rc=%d" % r.returncode)
    assert r.returncode == 0, r.stderr
    state = int(re.search(r"STATE (\d+)", r.stdout).group(1))
    lag, expect = re.search(r"LAG ([-\d.]+) EXPECT (\d+)", r.stdout).groups()
    steps = [(float(a), float(b), float(c)) for a, b, c in
             re.findall(r"STEP \d+ level=([-\d.]+) thd=([-\d.na]+) fund=([-\d.na]+)", r.stdout)]
    assert state == 3, "worker did not report Done (state %d: 4=NotFound 5=NoSignal)" % state
    assert abs(float(lag) - int(expect)) < 0.5, "lag %s, expected %s" % (lag, expect)
    assert len(steps) == 7, steps
    bad_thd = [(lv, t) for lv, t, _ in steps if not t < -100.0]
    bad_fund = [(lv, f) for lv, _, f in steps if not abs(f - lv) < 0.02]
    assert not bad_thd, "THD not under -100 dB on a unity chain: %s" % bad_thd
    assert not bad_fund, "fundamental off its step level by >= 0.02 dB: %s" % bad_fund
