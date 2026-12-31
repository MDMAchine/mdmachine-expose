"""DIFFERENCE mode tests on synthetic fixtures with known delay, polarity and gain.

Fixtures are built independently of the code under test (same method as
test_match.py): band-limited noise generated in the frequency domain, delayed by
an exact phase ramp on a longer periodic buffer, then cropped so the result is a
true (non-circular) fractional delay. Levels are measured on an interior window
so the band-limited delay's edge transients (no input history) are excluded.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.diff import difference, rms_dbfs, peak_dbfs  # noqa: E402

FS = 48000
N = FS  # 1 s
PAD = 4096
EDGE = 2048  # interior window margin, samples
INNER = slice(EDGE, N - EDGE)


def _pair(delay, seed=3, cutoff=0.45, peak=0.5):
    """(send, send delayed by `delay` samples), both scaled by one common factor."""
    rng = np.random.default_rng(seed)
    total = N + 2 * PAD
    spec = rng.standard_normal(total // 2 + 1) + 1j * rng.standard_normal(total // 2 + 1)
    k = np.arange(total // 2 + 1)
    spec[k > cutoff * total] = 0.0
    spec[0] = 0.0
    base = np.fft.irfft(spec, total)
    shifted = np.fft.irfft(spec * np.exp(-2j * np.pi * k * delay / total), total)
    s = peak / np.max(np.abs(base[PAD:PAD + N]))
    return s * base[PAD:PAD + N], s * shifted[PAD:PAD + N]


@pytest.mark.parametrize("delay", [0, 37])
def test_identical_chain_nulls_below_minus_120_dbfs(delay):
    send, ret = _pair(delay)
    r = difference(send, ret, FS)
    region = slice(None) if delay == 0 else INNER
    lvl_rms = rms_dbfs(r.delta[region])
    lvl_pk = peak_dbfs(r.delta[region])
    print(f"\nidentical chain delay={delay}: send rms {rms_dbfs(send[region]):.2f} dBFS, "
          f"delta rms {lvl_rms:.2f} dBFS, delta peak {lvl_pk:.2f} dBFS, "
          f"delay_used {r.delay_used:.6f}")
    assert lvl_pk < -120.0
    assert lvl_rms < -120.0


@pytest.mark.parametrize("delay", [0.0, 13.4])
def test_trim_plus_0p75_db_gives_expected_delta_level(delay):
    send, shifted = _pair(delay)
    g = 10.0 ** (0.75 / 20.0)
    ret = g * shifted
    r = difference(send, ret, FS)
    # Expected: delta = (g - 1) * aligned send, so level = send level + 20 log10(g - 1).
    expected = rms_dbfs(shifted[INNER]) + 20.0 * np.log10(g - 1.0)
    got = rms_dbfs(r.delta[INNER])
    print(f"\n+0.75 dB trim delay={delay}: send rms {rms_dbfs(shifted[INNER]):.3f} dBFS, "
          f"expected delta {expected:.3f} dBFS, got {got:.3f} dBFS, "
          f"err {got - expected:+.4f} dB")
    assert abs(got - expected) < 0.1


@pytest.mark.parametrize("ceiling", [-1.0, -6.0])
def test_plus24_on_hot_delta_never_exceeds_ceiling(ceiling):
    send, _ = _pair(0.0, peak=1.0)
    ret = np.tanh(3.0 * send)  # heavy waveshaper: hot nonlinear delta
    r = difference(send, ret, FS, inspection_gain_db=24.0, ceiling_dbfs=ceiling)
    boosted_pk = peak_dbfs(r.delta) + 24.0
    out_pk = peak_dbfs(r.monitor)
    c = 10.0 ** (ceiling / 20.0)
    print(f"\n+24 dB hot delta, ceiling {ceiling} dBFS: delta peak {peak_dbfs(r.delta):.2f} dBFS, "
          f"boosted peak {boosted_pk:.2f} dBFS, monitor peak {out_pk:.4f} dBFS, "
          f"max|monitor| {np.max(np.abs(r.monitor)):.6f} vs ceiling {c:.6f}")
    assert boosted_pk > ceiling + 12.0  # the limiter really had work to do
    assert np.max(np.abs(r.monitor)) <= c
    assert out_pk > ceiling - 1.0  # ceiling is reached, not a blanket mute


def test_13p4_sample_delay_is_aligned_before_subtraction():
    send, ret = _pair(13.4)
    r = difference(send, ret, FS)
    send_lvl = rms_dbfs(send[INNER])
    naive = rms_dbfs((ret - send)[INNER])
    integer_only = rms_dbfs((ret - np.roll(send, 13))[INNER])
    got = rms_dbfs(r.delta[INNER])
    print(f"\n13.4 sample delay: send rms {send_lvl:.2f} dBFS, unaligned delta {naive:.2f} dBFS, "
          f"integer-13 delta {integer_only:.2f} dBFS, aligned delta {got:.2f} dBFS "
          f"({got - send_lvl:.1f} dB re send), delay_used {r.delay_used:.5f}")
    assert abs(r.delay_used - 13.4) < 0.01
    assert got - send_lvl < -60.0


def test_inverted_polarity_chain_nulls():
    send, shifted = _pair(13.4)
    ret = -shifted
    r = difference(send, ret, FS)
    rel = rms_dbfs(r.delta[INNER]) - rms_dbfs(send[INNER])
    print(f"\ninverted chain: polarity {r.alignment.polarity}, delta {rel:.1f} dB re send")
    assert r.alignment.polarity == -1
    assert rel < -60.0


@pytest.mark.parametrize("gain_db", [0.0, 12.0, 24.0])
def test_inspection_gain_is_exact_below_ceiling(gain_db):
    send, shifted = _pair(0.0, peak=0.1)
    ret = 1.01 * shifted  # quiet delta, peak about -60 dBFS
    r = difference(send, ret, FS, inspection_gain_db=gain_db)
    ratio = np.dot(r.monitor, r.delta) / np.dot(r.delta, r.delta)
    got_db = 20.0 * np.log10(ratio)
    print(f"\ninspection gain {gain_db:+.0f} dB: measured {got_db:+.6f} dB, "
          f"monitor peak {peak_dbfs(r.monitor):.2f} dBFS")
    assert abs(got_db - gain_db) < 1e-6
    assert np.allclose(r.monitor, r.delta * 10.0 ** (gain_db / 20.0), rtol=0, atol=1e-15)


@pytest.mark.parametrize("bad", [6.0, -12.0, 18.0])
def test_inspection_gain_must_be_0_12_or_24(bad):
    send, ret = _pair(0.0)
    with pytest.raises(ValueError):
        difference(send, ret, FS, inspection_gain_db=bad)
