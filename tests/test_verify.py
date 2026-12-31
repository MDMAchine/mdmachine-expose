"""VERIFY sweeps tests: stepped 1 kHz THD and 16.5 / 19.1 kHz foldback probes.

Expected values come from closed forms computed here, independently of the
code under test:

* Chebyshev polynomials: T_n(cos t) = cos(n t), so y = x + sum c_n T_n(x) on a
  full-scale sine has harmonic n at exactly amplitude c_n.
* tanh(g sin t): odd harmonics b_n = (2 / pi) * integral_0^pi tanh(g sin t)
  sin(n t) dt (Fourier series of an odd, half-wave-symmetric function),
  evaluated by adaptive quadrature.
* Cubic soft clipper y = 1.5 x - 0.5 x^3 (|x| <= 1): with x = A sin t,
  x^3 = A^3 (3 sin t - sin 3t) / 4, so the only distortion product is the 3rd
  harmonic at amplitude A^3 / 8, which folds to |3 f0 - fs| when 3 f0 > fs / 2.
"""
import math
import os
import sys

import numpy as np
import pytest
from numpy.polynomial import chebyshev as C
from scipy.integrate import quad

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.verify import (  # noqa: E402
    DEFAULT_STEP_LEVELS_DBFS,
    foldback_probe,
    measure_thd,
    oversampled,
    predicted_alias_hz,
    spectrum,
    stepped_sine,
    thd_sweep,
    verify_report,
)

PROBES = [(fs, f0) for fs in (44100, 48000) for f0 in (16500, 19100)]


def cubic_clip(x):
    x = np.clip(x, -1.0, 1.0)
    return 1.5 * x - 0.5 * x ** 3


def tanh_b(n, g):
    return (2.0 / math.pi) * quad(lambda t: math.tanh(g * math.sin(t)) * math.sin(n * t), 0.0, math.pi,
                                  limit=200, epsabs=1e-13, epsrel=1e-10)[0]


# ---- stepped sine ---------------------------------------------------------

def test_stepped_sine_levels_and_windows():
    fs = 48000
    x, win = stepped_sine(fs, 1000, (-20.0, -6.0))
    assert len(win) == 2
    for (a, b), lvl in zip(win, (-20.0, -6.0)):
        assert b - a == fs
        peak = np.max(np.abs(x[a:b]))
        print(f"step {lvl} dBFS: peak {20 * math.log10(peak):.4f} dBFS")
        assert abs(20 * math.log10(peak) - lvl) < 0.001


# ---- THD ------------------------------------------------------------------

@pytest.mark.parametrize("name,proc", [
    ("identity", lambda x: x),
    ("24-bit quantiser", lambda x: np.round(x * 2 ** 23) / 2 ** 23),
])
def test_clean_path_thd_below_minus_100_db(name, proc):
    for lvl, r in thd_sweep(proc, 48000):
        print(f"{name} {lvl:6.1f} dBFS: THD {r.thd_db:.1f} dB ({r.thd_pct:.2e} %)")
        assert r.thd_db < -100.0


def test_chebyshev_harmonics_2_to_10_only():
    coeffs = {2: 1e-2, 5: 3e-3, 10: 2e-3, 11: 5e-2}
    c = np.zeros(12)
    c[1] = 1.0
    for n, v in coeffs.items():
        c[n] = v
    (_, r), = thd_sweep(lambda x: C.chebval(x, c), 48000, 1000, (0.0,))
    expect = math.sqrt(sum(v * v for n, v in coeffs.items() if 2 <= n <= 10))
    print(f"Chebyshev THD measured {r.thd_ratio:.6f} expected {expect:.6f} "
          f"({r.thd_db:.3f} vs {20 * math.log10(expect):.3f} dB)")
    assert abs(r.thd_db - 20 * math.log10(expect)) < 0.01
    assert abs(r.thd_pct - 100 * expect) < 1e-3
    for n in (2, 5, 10):
        assert abs(r.harmonic_db[n] - 20 * math.log10(coeffs[n])) < 0.01
    assert 11 not in r.harmonic_db
    assert abs(r.fundamental_dbfs) < 0.01


@pytest.mark.parametrize("drive", [1.0, 4.0])
def test_tanh_matches_analytic_harmonics(drive):
    worst = 0.0
    for lvl, r in thd_sweep(lambda x: np.tanh(drive * x), 48000):
        g = drive * 10 ** (lvl / 20)
        b1 = tanh_b(1, g)
        hs = {n: tanh_b(n, g) for n in range(2, 11)}
        thd_exp = math.sqrt(sum(v * v for v in hs.values())) / abs(b1)
        for n in (3, 5, 7, 9):
            exp_db = 20 * math.log10(abs(hs[n]) / abs(b1))
            if exp_db > -130:
                worst = max(worst, abs(r.harmonic_db[n] - exp_db))
                assert abs(r.harmonic_db[n] - exp_db) < 0.5, (lvl, n, r.harmonic_db[n], exp_db)
        for n in (2, 4, 6, 8, 10):
            assert r.harmonic_db[n] < -150
        print(f"drive {drive} step {lvl:6.1f}: THD {r.thd_db:8.3f} dB / {r.thd_pct:.4f} % "
              f"expected {20 * math.log10(thd_exp):8.3f} dB / {100 * thd_exp:.4f} %")
        assert abs(r.thd_db - 20 * math.log10(thd_exp)) < 0.5
        assert abs(r.thd_pct / (100 * thd_exp) - 1) < 0.06
    print(f"worst harmonic error {worst:.4f} dB")


# ---- foldback probes ------------------------------------------------------

def test_predicted_fold_frequencies():
    got = {(fs, f0): dict(predicted_alias_hz(f0, fs, [2, 3])) for fs, f0 in PROBES}
    assert got[(44100, 19100)] == {2: 5900.0, 3: 13200.0}
    assert got[(48000, 19100)] == {2: 9800.0, 3: 9300.0}
    assert got[(44100, 16500)] == {2: 11100.0, 3: 5400.0}
    assert got[(48000, 16500)] == {2: 15000.0, 3: 1500.0}


@pytest.mark.parametrize("fs,f0", PROBES)
def test_naive_cubic_aliases_at_predicted_bins_oversampled_30db_lower(fs, f0):
    level = -1.0
    a = 10 ** (level / 20)
    exp3 = 20 * math.log10(a ** 3 / 8)
    fold3 = abs(3 * f0 - fs)
    naive = foldback_probe(cubic_clip, fs, f0, level)
    over = foldback_probe(oversampled(cubic_clip, 8), fs, f0, level)
    print(f"fs {fs} f0 {f0}: alias k=3 at {naive.alias_dbfs[3][0]:.0f} Hz {naive.alias_dbfs[3][1]:.3f} dBFS "
          f"(expect {fold3} Hz {exp3:.3f}); floor naive {naive.floor_total_dbfs:.2f} "
          f"oversampled {over.floor_total_dbfs:.2f} dBFS (gap {naive.floor_total_dbfs - over.floor_total_dbfs:.1f} dB)")
    assert naive.alias_dbfs[3][0] == fold3
    assert abs(naive.alias_dbfs[3][1] - exp3) < 0.1
    assert naive.floor_peak_hz == fold3
    assert abs(naive.floor_peak_dbfs - exp3) < 0.1
    assert abs(naive.floor_total_dbfs - exp3) < 0.1
    # THD is separate: the probe has no in-band harmonics, so no THD figure
    assert naive.thd.thd_ratio is None and naive.thd.harmonic_db == {}
    assert naive.floor_total_dbfs - over.floor_total_dbfs >= 30.0
    assert over.alias_dbfs[3][1] <= exp3 - 30.0
    assert abs(over.fundamental_dbfs - naive.fundamental_dbfs) < 0.1


def test_hard_clipping_peaks_all_on_predicted_bins():
    fs, f0 = 44100, 19100
    naive = foldback_probe(cubic_clip, fs, f0, +6.0)  # drives into the clip
    folds = {f for _, f in predicted_alias_hz(f0, fs, range(3, 200, 2))}
    for k in (3, 5, 7):
        print(f"order {k}: {naive.alias_dbfs[k][0]:.0f} Hz {naive.alias_dbfs[k][1]:.2f} dBFS")
        assert naive.alias_dbfs[k][1] > -60.0
    # every bin above -100 dBFS that is not the probe sits on a predicted odd-order fold
    x = 10 ** (6 / 20) * np.sin(2 * np.pi * f0 * np.arange(fs + fs // 5) / fs)
    y = cubic_clip(x)[fs // 10:fs // 10 + fs]
    p = spectrum(y, fs).power
    hot = [k for k in range(len(p)) if 10 * math.log10(p[k] / 0.5 + 1e-300) > -100 and abs(k - f0) > 6]
    off = [k for k in hot if min(abs(k - f) for f in folds) > 6]
    print(f"bins above -100 dBFS: {len(hot)}, off predicted folds: {len(off)}")
    assert hot and not off


def test_thd_and_foldback_are_separate_at_1khz():
    # 1 kHz tanh at 44.1 kHz: big THD, all of it on true harmonics; folded
    # products of a mild tanh are hundreds of dB down, so the floor stays clean
    r = foldback_probe(lambda x: np.tanh(x), 44100, 1000, -1.0)
    print(f"tanh 1 kHz @44.1k: THD {r.thd.thd_db:.2f} dB, foldback floor {r.floor_total_dbfs:.1f} dBFS")
    assert r.thd.thd_db > -30.0
    assert r.floor_total_dbfs < -150.0


def test_verify_report_shape_and_clean_floor():
    rep = verify_report(lambda x: x)
    assert [s["input_dbfs"] for s in rep["thd_steps"]] == list(DEFAULT_STEP_LEVELS_DBFS)
    assert all(s["thd_db"] < -100 for s in rep["thd_steps"])
    assert {(p["fs"], p["f0"]) for p in rep["foldback_probes"]} == set(PROBES)
    for p in rep["foldback_probes"]:
        print(f"clean probe {p['fs']} {p['f0']}: floor {p['floor_total_dbfs']:.1f} dBFS")
        assert p["floor_total_dbfs"] < -140


def test_measure_thd_skips_harmonics_above_nyquist():
    fs = 44100
    x = np.sin(2 * np.pi * 3000 * np.arange(fs) / fs)
    r = measure_thd(np.tanh(2 * x), fs, 3000)
    assert sorted(r.harmonic_db) == [2, 3, 4, 5, 6, 7]  # 7 * 3 kHz = 21 kHz < 22.05 kHz, 8th is above
