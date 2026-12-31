"""Integration test for the slice 13 VERIFY sweeps' live entrypoint: the command line.

Drives `python -m expose_ref.verify_cli gen` and `... measure` in real
subprocesses, the play-through workflow a user runs: write the stimulus, pass
it through a "device" (done here in the test with the stdlib `wave` module and
numpy), measure the return. Expected values come from how the device was built:

* Clean device (identity): THD below -100 dB at every step of the sweep and an
  inharmonic floor below -120 dBFS on every probe.
* tanh(2x) device: harmonic levels re the fundamental match an independent
  dense-DFT Fourier series of one period of tanh(2 A sin) within 0.5 dB.
* Naive cubic clipper x - x^3/3 at 19.1 kHz / 44.1 kHz: the 3rd-order product
  folds to 3*19100 - 44100 = 13200 Hz; the CLI must report the floor peak
  there, well above the clean floor, and the 8x oversampled version of the
  same clipper must read at least 30 dB lower.
* Bad input (missing return file, wrong sample rate, truncated file) exits 2.
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

REF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference"))
if REF_DIR not in sys.path:
    sys.path.insert(0, REF_DIR)

LEVELS = [-30.0, -12.0, -6.0, -1.0]


def _run(*args):
    env = dict(os.environ, PYTHONPATH=REF_DIR)
    return subprocess.run([sys.executable, "-m", "expose_ref.verify_cli", *map(str, args)],
                          capture_output=True, text=True, env=env, timeout=300)


def _read32(path):
    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 4 and w.getnchannels() == 1
        fs = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i4").astype(np.float64) / 2.0 ** 31
    return x, fs


def _write32(path, x, fs):
    q = np.clip(np.round(x * 2.0 ** 31), -2 ** 31, 2 ** 31 - 1).astype("<i4")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(4)
        w.setframerate(fs)
        w.writeframes(q.tobytes())


def _device(stim, ret, fn, skip=()):
    os.makedirs(ret, exist_ok=True)
    for name in os.listdir(stim):
        if name.endswith(".wav") and name not in skip:
            x, fs = _read32(os.path.join(stim, name))
            _write32(os.path.join(ret, name), fn(x), fs)


def _gen(tmp_path):
    stim = tmp_path / "stim"
    r = _run("gen", stim, "--levels", *LEVELS)
    assert r.returncode == 0, r.stderr
    man = json.loads(r.stdout)
    return stim, man


def _measure(ret, *extra):
    r = _run("measure", ret, "--levels", *LEVELS, *extra)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_gen_writes_stimulus_and_clean_device_reads_clean(tmp_path):
    stim, man = _gen(tmp_path)
    names = sorted(os.listdir(stim))
    print("gen files:", names)
    assert "thd_stepped_48000.wav" in names and "verify_manifest.json" in names
    assert {p["file"] for p in man["probes"]} == {
        "probe_16500_44100.wav", "probe_19100_44100.wav", "probe_16500_48000.wav", "probe_19100_48000.wav"}
    ret = tmp_path / "ret_clean"
    _device(stim, ret, lambda x: x)
    out = _measure(ret)
    for s in out["thd_steps"]:
        print(f"clean step {s['input_dbfs']:+.0f} dBFS: fund {s['fundamental_dbfs']:.2f} dBFS, THD {s['thd_db']:.1f} dB")
        assert s["thd_db"] < -100.0
    for p in out["foldback_probes"]:
        print(f"clean probe {p['f0']} @ {p['fs']}: floor total {p['floor_total_dbfs']:.1f} dBFS")
        assert p["floor_total_dbfs"] < -120.0
    # fundamental reads back at the level gen wrote (steps 6 dB apart reproduce)
    f = [s["fundamental_dbfs"] for s in out["thd_steps"]]
    assert abs((f[-1] - f[0]) - (LEVELS[-1] - LEVELS[0])) < 0.05


def _tanh_harmonics_db(amp, drive, orders):
    n = 1 << 14
    y = np.tanh(drive * amp * np.sin(2.0 * np.pi * np.arange(n) / n))
    c = np.abs(np.fft.rfft(y))
    return {h: 20.0 * math.log10(c[h] / c[1]) for h in orders}


def test_tanh_device_matches_analytic_harmonics(tmp_path):
    stim, _ = _gen(tmp_path)
    ret = tmp_path / "ret_tanh"
    _device(stim, ret, lambda x: np.tanh(2.0 * x))
    out = _measure(ret)
    step = next(s for s in out["thd_steps"] if s["input_dbfs"] == -6.0)
    want = _tanh_harmonics_db(10 ** (-6.0 / 20.0), 2.0, (3, 5, 7))
    for h, w in want.items():
        got = step["harmonic_db"][str(h)]
        print(f"tanh(2x) @ -6 dBFS H{h}: CLI {got:.2f} dB, analytic {w:.2f} dB")
        assert abs(got - w) < 0.5
    assert step["thd_db"] > -40.0


def test_naive_cubic_folds_to_predicted_bin_and_oversampling_cleans_it(tmp_path):
    from expose_ref.verify import oversampled

    stim, _ = _gen(tmp_path)
    cubic = lambda x: x - x ** 3 / 3.0
    _device(stim, tmp_path / "ret_clean", lambda x: x)
    _device(stim, tmp_path / "ret_naive", cubic)
    _device(stim, tmp_path / "ret_os", oversampled(cubic, factor=8))
    pick = lambda out: next(p for p in out["foldback_probes"] if p["fs"] == 44100 and p["f0"] == 19100)
    clean = pick(_measure(tmp_path / "ret_clean"))
    naive = pick(_measure(tmp_path / "ret_naive"))
    ovs = pick(_measure(tmp_path / "ret_os"))
    print(f"19.1k@44.1k floor total: clean {clean['floor_total_dbfs']:.1f}, naive {naive['floor_total_dbfs']:.1f}, "
          f"8x {ovs['floor_total_dbfs']:.1f} dBFS; naive peak {naive['floor_peak_hz']:.1f} Hz, "
          f"alias3 {naive['alias_dbfs']['3']}")
    assert naive["alias_dbfs"]["3"][0] == 13200.0
    assert abs(naive["floor_peak_hz"] - 13200.0) < 5.0
    assert naive["alias_dbfs"]["3"][1] > -40.0
    assert naive["floor_total_dbfs"] - clean["floor_total_dbfs"] > 60.0
    assert naive["floor_total_dbfs"] - ovs["floor_total_dbfs"] >= 30.0
    # the probe's own true harmonics are above Nyquist: THD has nothing to count
    assert naive["thd_db"] is None


def test_bad_input_exits_2(tmp_path):
    stim, _ = _gen(tmp_path)
    missing = tmp_path / "ret_missing"
    _device(stim, missing, lambda x: x, skip=("probe_19100_48000.wav",))
    r1 = _run("measure", missing, "--levels", *LEVELS)
    wrong = tmp_path / "ret_rate"
    _device(stim, wrong, lambda x: x)
    x, _ = _read32(wrong / "thd_stepped_48000.wav")
    _write32(wrong / "thd_stepped_48000.wav", x, 44100)
    r2 = _run("measure", wrong, "--levels", *LEVELS)
    short = tmp_path / "ret_short"
    _device(stim, short, lambda x: x[: len(x) // 2])
    r3 = _run("measure", short, "--levels", *LEVELS)
    r4 = _run("gen", tmp_path / "hot", "--levels", "3.0")
    codes = [r1.returncode, r2.returncode, r3.returncode, r4.returncode]
    print("bad-input exit codes:", codes, [r.stderr.strip()[:80] for r in (r1, r2, r3, r4)])
    assert codes == [2, 2, 2, 2]
