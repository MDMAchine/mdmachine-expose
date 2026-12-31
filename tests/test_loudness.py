"""Slice 8 loudness reference tests (ITU-R BS.1770-4, EBU Tech 3341 style cases).

Every fixture is synthesised here from first principles (sines at a stated peak
level in dBFS), independent of the code under test. The EBU Tech 3341 cases
that need authentic programme material are not reproducible offline and are
not claimed; the synthetic ones (cases 1 to 6) are.

Numbers are printed so `pytest -s` shows the measured values.
"""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.loudness import (  # noqa: E402
    LatchedTrim,
    integrated_loudness,
    k_weighting_coeffs,
    measure_static_trim,
    quantize_trim_db,
)

TOL_LU = 0.1  # EBU Tech 3341 tolerance for integrated loudness

# ITU-R BS.1770-4, Annex 1, Tables 1 and 2 (48 kHz).
TABLE_SHELF_B = (1.53512485958697, -2.69169618940638, 1.19839281085285)
TABLE_SHELF_A = (1.0, -1.69065929318241, 0.73248077421585)
TABLE_HP_B = (1.0, -2.0, 1.0)
TABLE_HP_A = (1.0, -1.99004745483398, 0.99007225036621)


def _sine(fs, seconds, dbfs, freq=1000.0):
    n = int(round(seconds * fs))
    t = np.arange(n) / fs
    return 10.0 ** (dbfs / 20.0) * np.sin(2.0 * np.pi * freq * t)


def _stereo(segments, fs):
    """segments: list of (seconds, dbfs). Same sine on L and R, in phase."""
    mono = np.concatenate([_sine(fs, s, d) for s, d in segments])
    return np.stack([mono, mono])


def _resp_db(b, a, f, fs):
    z = np.exp(-2j * np.pi * f / fs)
    num = b[0] + b[1] * z + b[2] * z * z
    den = a[0] + a[1] * z + a[2] * z * z
    return 20.0 * np.log10(np.abs(num / den))


def test_k_weighting_48k_equals_standard_table():
    (sb, sa), (hb, ha) = k_weighting_coeffs(48000)
    err = max(
        np.max(np.abs(np.asarray(sb) - TABLE_SHELF_B)),
        np.max(np.abs(np.asarray(sa) - TABLE_SHELF_A)),
        np.max(np.abs(np.asarray(hb) - TABLE_HP_B)),
        np.max(np.abs(np.asarray(ha) - TABLE_HP_A)),
    )
    print(f"\n48k coeff max abs error vs BS.1770-4 table: {err:.3e}")
    assert err < 1e-12


@pytest.mark.parametrize("fs", [44100, 96000])
def test_k_weighting_rederived_response_matches_48k(fs):
    (sb48, sa48), (hb48, ha48) = k_weighting_coeffs(48000)
    (sb, sa), (hb, ha) = k_weighting_coeffs(fs)
    freqs = np.array([25.0, 50.0, 100.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0])
    ref = _resp_db(sb48, sa48, freqs, 48000) + _resp_db(hb48, ha48, freqs, 48000)
    got = _resp_db(sb, sa, freqs, fs) + _resp_db(hb, ha, freqs, fs)
    print(f"\nK-weighting {fs} Hz vs 48 kHz (dB):")
    for f, r, g in zip(freqs, ref, got):
        print(f"  {f:7.0f} Hz  48k {r:+.4f}  {fs} {g:+.4f}  delta {g - r:+.4f}")
    # The table coefficients must not be reused verbatim at another rate.
    assert np.max(np.abs(np.asarray(sa) - TABLE_SHELF_A)) > 1e-3
    assert np.max(np.abs(got - ref)) < 0.1


@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_ebu3341_case1_stereo_1k_minus23(fs):
    x = _stereo([(20.0, -23.0)], fs)
    lufs = integrated_loudness(x, fs)
    print(f"\ncase 1 @ {fs}: {lufs:.3f} LUFS (expect -23.0)")
    assert abs(lufs - (-23.0)) <= TOL_LU


def test_ebu3341_case2_stereo_1k_minus33():
    fs = 48000
    lufs = integrated_loudness(_stereo([(20.0, -33.0)], fs), fs)
    print(f"\ncase 2: {lufs:.3f} LUFS (expect -33.0)")
    assert abs(lufs - (-33.0)) <= TOL_LU


def test_mono_1k_minus23_reads_minus26():
    fs = 48000
    lufs = integrated_loudness(_sine(fs, 20.0, -23.0), fs)
    print(f"\nmono -23 dBFS: {lufs:.3f} LUFS (expect -26.0)")
    assert abs(lufs - (-26.0)) <= TOL_LU


@pytest.mark.parametrize("fs", [44100, 48000, 96000])
def test_ebu3341_case3_relative_gate(fs):
    x = _stereo([(10.0, -36.0), (60.0, -23.0), (10.0, -36.0)], fs)
    lufs = integrated_loudness(x, fs)
    print(f"\ncase 3 @ {fs}: {lufs:.3f} LUFS (expect -23.0)")
    assert abs(lufs - (-23.0)) <= TOL_LU


def test_ebu3341_case4_absolute_and_relative_gate():
    fs = 48000
    x = _stereo([(10.0, -72.0), (10.0, -36.0), (60.0, -23.0), (10.0, -36.0), (10.0, -72.0)], fs)
    lufs = integrated_loudness(x, fs)
    print(f"\ncase 4: {lufs:.3f} LUFS (expect -23.0)")
    assert abs(lufs - (-23.0)) <= TOL_LU


def test_ebu3341_case5_mixed_levels():
    fs = 48000
    x = _stereo([(20.0, -26.0), (20.1, -20.0), (20.0, -26.0)], fs)
    lufs = integrated_loudness(x, fs)
    print(f"\ncase 5: {lufs:.3f} LUFS (expect -23.0)")
    assert abs(lufs - (-23.0)) <= TOL_LU


def test_ebu3341_case6_five_channel_weights():
    fs = 48000
    levels = [-28.0, -28.0, -24.0, -30.0, -30.0]  # L, R, C, Ls, Rs
    x = np.stack([_sine(fs, 20.0, d) for d in levels])
    lufs = integrated_loudness(x, fs, channel_weights=[1.0, 1.0, 1.0, 1.41, 1.41])
    print(f"\ncase 6: {lufs:.3f} LUFS (expect -23.0)")
    assert abs(lufs - (-23.0)) <= TOL_LU


def test_absolute_gate_silence_and_sub_gate_signal():
    fs = 48000
    silent = integrated_loudness(np.zeros((2, 5 * fs)), fs)
    quiet = integrated_loudness(_stereo([(5.0, -75.0)], fs), fs)
    print(f"\nsilence: {silent}  -75 dBFS stereo: {quiet}")
    assert silent == -math.inf
    assert quiet == -math.inf


def test_user_window_selects_segment():
    fs = 48000
    x = _stereo([(10.0, -36.0), (10.0, -23.0)], fs)
    loud = integrated_loudness(x, fs, start_s=12.0, end_s=16.0)
    soft = integrated_loudness(x, fs, start_s=2.0, end_s=6.0)
    print(f"\nwindow 12-16 s: {loud:.3f} (expect -23.0)  window 2-6 s: {soft:.3f} (expect -36.0)")
    assert abs(loud - (-23.0)) <= TOL_LU
    assert abs(soft - (-36.0)) <= TOL_LU


def test_quantize_trim_to_hundredths():
    cases = [(0.004, 0.0), (0.756, 0.76), (-1.234, -1.23), (0.745, 0.75), (-0.745, -0.75), (2.0, 2.0)]
    for raw, want in cases:
        got = quantize_trim_db(raw)
        print(f"  quantize {raw:+.4f} -> {got:+.2f} (want {want:+.2f})")
        assert got == pytest.approx(want, abs=1e-12)


def test_static_trim_recovers_gain_offset_and_latches():
    fs = 48000
    send = _stereo([(6.0, -20.0)], fs)
    ret = send * 10.0 ** (-0.75 / 20.0)
    trim = measure_static_trim(send, ret, fs, start_s=1.0, length_s=4.0)
    print(f"\nmeasured static trim: {trim:+.2f} dB (expect +0.75)")
    assert trim == pytest.approx(0.75, abs=1e-12)

    latch = LatchedTrim()
    assert latch.trim_db == 0.0
    latch.latch(trim)
    louder = ret * 4.0
    out = latch.apply(louder)
    applied_db = 20.0 * np.log10(np.max(np.abs(out)) / np.max(np.abs(louder)))
    print(f"latched {latch.trim_db:+.2f} dB, applied to a +12 dB louder input: {applied_db:+.4f} dB")
    assert latch.trim_db == pytest.approx(0.75, abs=1e-12)
    assert applied_db == pytest.approx(0.75, abs=1e-9)  # static: does not chase the new level


@pytest.mark.parametrize("length_s", [2.0, 5.5])
def test_static_trim_window_must_be_3_to_5_seconds(length_s):
    fs = 48000
    x = _stereo([(8.0, -20.0)], fs)
    with pytest.raises(ValueError):
        measure_static_trim(x, x, fs, start_s=0.0, length_s=length_s)
