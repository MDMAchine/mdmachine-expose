"""Slice 12 Phase 2 fixture suite: end-to-end chain of the merged references.

Each fixture from `expose_ref.fixtures` runs through MATCH alignment
(`match.estimate_alignment`), the BS.1770 static trim
(`loudness.measure_static_trim`), the DIFFERENCE delta (`diff.difference`) and
the 4-way residual readout (`residual.residual_report`). Every readout is
checked against a closed-form expectation with a stated tolerance:

- trim  +0.75 dB : gain 0.75 dB, trim -0.75 dB, delta = (10^(0.75/20) - 1) * Send.
- delay 13.4 smp : delay 13.4 samples, unity gain, aligned delta below -60 dB.
- invert         : polarity -1, correlation -1, aligned delta null, unaligned delta +6.02 dB.
- tanh waveshaper: Gaussian input, so Bussgang's theorem (J. J. Bussgang, MIT RLE
  Tech. Rep. 216, 1952) gives the best linear gain c = E[x f(x)] / E[x^2] and a
  residual f(x) - c x uncorrelated with x at every lag. Expectations are
  evaluated by Gauss-Hermite quadrature, independent of the code under test.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.diff import DEFAULT_CEILING_DBFS, difference, peak_dbfs, rms_dbfs  # noqa: E402
from expose_ref.fixtures import (  # noqa: E402
    DEFAULT_RMS, DELAY_SAMPLES, FIXTURE_NAMES, TANH_DRIVE, TRIM_DB, make_fixture, make_suite,
)
from expose_ref.loudness import measure_static_trim  # noqa: E402
from expose_ref.match import estimate_alignment  # noqa: E402
from expose_ref.residual import residual_report  # noqa: E402

WIN_START_S = 0.25
WIN_LEN_S = 3.0
EDGE = 2048 + 64  # interior for delta RMS: clear of the FFT delay's circular edges


@pytest.fixture(scope="module")
def suite():
    return make_suite()


@pytest.fixture(scope="module")
def reports(suite):
    return {nm: residual_report(f.send, f.ret, f.fs).channels[0] for nm, f in suite.items()}


def _bussgang(s=DEFAULT_RMS, drive=TANH_DRIVE, order=200):
    z, w = np.polynomial.hermite_e.hermegauss(order)
    w = w / w.sum()
    x = s * z
    f = np.tanh(drive * x) / drive
    ef2 = float(np.sum(w * f * f))
    exf = float(np.sum(w * x * f))
    c = exf / s ** 2
    return {
        "gain_db": 20.0 * np.log10(c),
        "power_ratio_db": 10.0 * np.log10(s ** 2 / ef2),          # Send / Return power
        "nl_rel_db": 10.0 * np.log10((ef2 - exf ** 2 / s ** 2) / ef2),
        "delta_rel_db": 10.0 * np.log10(float(np.sum(w * (f - x) ** 2)) / s ** 2),
        "correlation": exf / (s * np.sqrt(ef2)),
    }


def _delta_rel_db(f, delta):
    sl = slice(EDGE, len(f.send) - EDGE)
    return rms_dbfs(delta[sl]) - rms_dbfs(f.send[sl])


# ---- generator ---------------------------------------------------------------

def test_generator_is_deterministic_and_seeded():
    for nm in FIXTURE_NAMES:
        a, b = make_fixture(nm, seed=7), make_fixture(nm, seed=7)
        assert np.array_equal(a.send, b.send) and np.array_equal(a.ret, b.ret), nm
        c = make_fixture(nm, seed=8)
        assert not np.array_equal(a.send, c.send), nm
    f = make_fixture("trim")
    assert abs(np.sqrt(np.mean(f.send ** 2)) - DEFAULT_RMS) < 1e-12
    assert len(f.send) == int(round(48000 * 3.5))


def test_generator_rejects_unknown_name():
    with pytest.raises(ValueError):
        make_fixture("reverb")


# ---- MATCH alignment -----------------------------------------------------------

def test_match_trim(suite):
    a = estimate_alignment(suite["trim"].send, suite["trim"].ret)
    print(f"trim: delay {a.delay_samples:+.6f} pol {a.polarity} gain {a.gain_db:+.6f} dB")
    assert abs(a.delay_samples) < 0.01 and a.polarity == 1
    assert abs(a.gain_db - TRIM_DB) < 0.005


def test_match_delay(suite):
    a = estimate_alignment(suite["delay"].send, suite["delay"].ret)
    print(f"delay: delay {a.delay_samples:+.6f} pol {a.polarity} gain {a.gain_db:+.6f} dB")
    assert abs(a.delay_samples - DELAY_SAMPLES) < 0.005 and a.polarity == 1
    assert abs(a.gain_db) < 0.01


def test_match_invert(suite):
    a = estimate_alignment(suite["invert"].send, suite["invert"].ret)
    print(f"invert: delay {a.delay_samples:+.6f} pol {a.polarity} gain {a.gain_db:+.6f} dB")
    assert abs(a.delay_samples) < 0.01 and a.polarity == -1
    assert abs(a.gain_db) < 0.01


def test_match_tanh(suite):
    a = estimate_alignment(suite["tanh"].send, suite["tanh"].ret)
    exp = _bussgang()["gain_db"]
    print(f"tanh: delay {a.delay_samples:+.6f} pol {a.polarity} gain {a.gain_db:+.4f} dB (Bussgang {exp:+.4f})")
    assert abs(a.delay_samples) < 0.01 and a.polarity == 1
    assert abs(a.gain_db - exp) < 0.05


# ---- BS.1770 static trim -------------------------------------------------------

@pytest.mark.parametrize("name,expected,tol", [
    ("trim", -TRIM_DB, 0.0),        # exact: gain is the only change, quantised to 0.01 dB
    ("delay", 0.0, 0.0),
    ("invert", 0.0, 0.0),
    ("tanh", None, 0.05),           # near-white spectrum: K-weighted ratio ~ broadband power ratio
])
def test_loudness_trim(suite, name, expected, tol):
    f = suite[name]
    t = measure_static_trim(f.send, f.ret, f.fs, WIN_START_S, WIN_LEN_S)
    if expected is None:
        expected = _bussgang()["power_ratio_db"]
    print(f"{name}: trim {t:+.2f} dB expected {expected:+.4f} tol {tol}")
    assert abs(t - expected) <= tol + 1e-9


# ---- DIFFERENCE delta ----------------------------------------------------------

def test_diff_trim(suite):
    f = suite["trim"]
    rel = _delta_rel_db(f, difference(f.send, f.ret, f.fs).delta)
    exp = 20.0 * np.log10(10.0 ** (TRIM_DB / 20.0) - 1.0)
    print(f"trim: delta {rel:+.4f} dB re Send, expected {exp:+.4f}")
    assert abs(rel - exp) < 0.01


def test_diff_delay(suite):
    f = suite["delay"]
    r = difference(f.send, f.ret, f.fs)
    rel = _delta_rel_db(f, r.delta)
    print(f"delay: delta {rel:+.2f} dB re Send, delay used {r.delay_used:.6f}")
    assert abs(r.delay_used - DELAY_SAMPLES) < 0.005
    assert rel < -60.0


def test_diff_invert(suite):
    f = suite["invert"]
    aligned = _delta_rel_db(f, difference(f.send, f.ret, f.fs).delta)
    raw = difference(f.send, f.ret, f.fs, inspection_gain_db=24.0, align_polarity=False)
    unaligned = _delta_rel_db(f, raw.delta)
    pk = peak_dbfs(raw.monitor)
    print(f"invert: aligned delta {aligned:+.2f} dB, unaligned {unaligned:+.4f} dB, +24 dB monitor peak {pk:+.3f} dBFS")
    assert aligned < -100.0
    assert abs(unaligned - 20.0 * np.log10(2.0)) < 0.01
    assert pk <= DEFAULT_CEILING_DBFS + 1e-9


def test_diff_tanh(suite):
    f = suite["tanh"]
    rel = _delta_rel_db(f, difference(f.send, f.ret, f.fs).delta)
    exp = _bussgang()["delta_rel_db"]
    print(f"tanh: delta {rel:+.4f} dB re Send, Bussgang {exp:+.4f}")
    assert abs(rel - exp) < 0.1


# ---- 4-way residual readout ----------------------------------------------------

def test_residual_trim(reports):
    r = reports["trim"]
    eq = np.nanmax(np.abs(r.eq_db))
    print(f"trim: gain {r.gain_db:+.4f} eq {eq:.2e} corr {r.correlation:.6f} nl {r.nonlinear_rel_db:+.1f} dB")
    assert abs(r.gain_db - TRIM_DB) < 0.01 and eq < 0.01
    assert r.correlation > 0.99999 and r.nonlinear_rel_db < -100.0


def test_residual_delay(reports):
    r = reports["delay"]
    print(f"delay: d {r.delay_samples:.6f} gain {r.gain_db:+.4f} corr {r.correlation:.6f} nl {r.nonlinear_rel_db:+.1f} dB")
    assert abs(r.delay_samples - DELAY_SAMPLES) < 0.005 and abs(r.gain_db) < 0.01
    assert r.correlation > 0.99999 and r.nonlinear_rel_db < -100.0


def test_residual_invert(reports):
    r = reports["invert"]
    print(f"invert: pol {r.polarity} gain {r.gain_db:+.4f} corr {r.correlation:+.6f} nl {r.nonlinear_rel_db:+.1f} dB")
    assert r.polarity == -1 and abs(r.gain_db) < 0.01
    assert abs(r.correlation + 1.0) < 1e-6 and r.nonlinear_rel_db < -100.0


def test_residual_tanh(reports):
    r = reports["tanh"]
    b = _bussgang()
    eq = np.nanmax(np.abs(r.eq_db))
    print(f"tanh: ls gain {r.ls_gain_db:+.4f} (Bussgang {b['gain_db']:+.4f}) eq {eq:.3f} "
          f"corr {r.correlation:.5f} ({b['correlation']:.5f}) nl {r.nonlinear_rel_db:+.3f} dB ({b['nl_rel_db']:+.3f})")
    assert r.polarity == 1 and abs(r.delay_samples) < 0.01
    assert abs(r.ls_gain_db - b["gain_db"]) < 0.05
    assert eq < 0.15  # memoryless: no linear EQ beyond estimator scatter
    assert abs(r.correlation - b["correlation"]) < 0.002
    assert abs(r.nonlinear_rel_db - b["nl_rel_db"]) < 0.3
