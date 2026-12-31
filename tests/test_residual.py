"""4-way residual readout tests on synthetic chains with known gain, EQ, polarity and nonlinearity.

Fixtures are built independently of the code under test: band-limited noise is
generated in the frequency domain on a buffer longer than the analysed window,
the chain (delay by exact phase ramp, gain, first-order tilt EQ by bilinear
transform, tanh waveshaper) is applied to the long buffer, then both signals are
cropped, so the cropped Return has real input history and no edge transients.
"""
import os
import sys

import numpy as np
import pytest
from scipy.signal import lfilter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.residual import residual_report, OCTAVE_CENTERS_HZ  # noqa: E402

FS = 48000
N = FS  # 1 s
PAD = 4096
PIVOT_HZ = 1000.0 * 2.0 ** -0.5  # geometric centre of the 31.25 Hz .. 16 kHz octave centres


def _noise(seed, cutoff=0.45, total=N + 2 * PAD):
    rng = np.random.default_rng(seed)
    spec = rng.standard_normal(total // 2 + 1) + 1j * rng.standard_normal(total // 2 + 1)
    k = np.arange(total // 2 + 1)
    spec[k > cutoff * total] = 0.0
    spec[0] = 0.0
    return np.fft.irfft(spec, total)


def _delay_long(x, delay):
    total = len(x)
    k = np.arange(total // 2 + 1)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * k * delay / total), total)


def _crop(x):
    return x[PAD:PAD + N]


def _tilt(x, span_db=6.0, pivot_hz=PIVOT_HZ):
    """First-order tilt: -span/2 dB at DC, +span/2 dB at HF, 0 dB at the pivot.

    Analog H(s) = (r s + w0) / (s + r w0), r = 10^(span/40); bilinear transform
    pre-warped at the pivot.
    """
    r = 10.0 ** (span_db / 40.0)
    w0 = 2.0 * np.pi * pivot_hz
    K = w0 / np.tan(np.pi * pivot_hz / FS)
    b = np.array([r * K + w0, w0 - r * K])
    a = np.array([K + r * w0, r * w0 - K])
    return lfilter(b / a[0], a / a[0], x)


def _send(seed=5, cutoff=0.45, peak=0.5):
    base = _noise(seed, cutoff)
    return base * (peak / np.max(np.abs(_crop(base))))


def _chain(send_long, gain_db=0.0, delay=0.0, tilt_db=None, tanh_drive=None, polarity=1.0):
    y = send_long * 10.0 ** (gain_db / 20.0)
    if tilt_db is not None:
        y = _tilt(y, tilt_db)
    if tanh_drive is not None:
        y = np.tanh(tanh_drive * y) / tanh_drive
    if delay:
        y = _delay_long(y, delay)
    return polarity * y


def _mono(**chain):
    s = _send()
    return residual_report(_crop(s), _crop(_chain(s, **chain)), FS).channels[0]


def _measured(values):
    v = np.asarray(values)
    return v[np.isfinite(v)]


@pytest.mark.parametrize("delay", [0.0, 13.4])
def test_pure_gain_reads_0p75_db_flat_eq_and_floor_residual(delay):
    ch = _mono(gain_db=0.75, delay=delay)
    eq = _measured(ch.eq_db)
    print(f"delay={delay} gain={ch.gain_db:.5f} ls={ch.ls_gain_db:.5f} "
          f"max|eq|={np.max(np.abs(eq)):.5f} nl={ch.nonlinear_dbfs:.1f} dBFS corr={ch.correlation:.6f}")
    assert len(eq) == len(OCTAVE_CENTERS_HZ)
    assert abs(ch.gain_db - 0.75) < 0.02
    assert abs(ch.ls_gain_db - 0.75) < 0.02
    assert np.max(np.abs(eq)) < 0.02
    assert ch.nonlinear_dbfs < -100.0
    assert ch.correlation > 0.999
    assert abs(ch.delay_samples - delay) < 0.01


def test_tilt_eq_shows_in_curve_with_gain_near_zero():
    ch = _mono(tilt_db=6.0)
    eq = np.asarray(ch.eq_db)
    print(f"tilt gain={ch.gain_db:.4f} eq=" + " ".join(f"{v:+.2f}" for v in eq)
          + f" nl={ch.nonlinear_dbfs:.1f} dBFS")
    assert np.all(np.isfinite(eq))
    assert abs(ch.gain_db) < 0.25
    assert np.all(np.diff(eq) > 0.0)          # rises monotonically with frequency
    assert eq[0] < -2.5 and eq[-1] > 2.5      # about -3 dB low, +3 dB high
    assert eq[-1] - eq[0] > 5.0
    assert ch.nonlinear_dbfs < -100.0         # a linear filter leaves no nonlinear residual


def test_tanh_waveshaper_raises_nonlinear_residual_by_over_20_db():
    linear = [_mono(gain_db=0.75).nonlinear_dbfs,
              _mono(gain_db=0.75, delay=13.4).nonlinear_dbfs,
              _mono(tilt_db=6.0).nonlinear_dbfs]
    shaped = _mono(tanh_drive=2.0)
    ret = _crop(_chain(_send(), tanh_drive=2.0))
    ret_dbfs = 20.0 * np.log10(np.sqrt(np.mean(ret ** 2)))
    print(f"linear nl={[round(v, 1) for v in linear]} tanh nl={shaped.nonlinear_dbfs:.1f} dBFS "
          f"rel={shaped.nonlinear_rel_db:.2f} dB return={ret_dbfs:.2f} dBFS "
          f"margin={shaped.nonlinear_dbfs - max(linear):.1f} dB")
    assert shaped.nonlinear_dbfs - max(linear) > 20.0
    assert shaped.nonlinear_dbfs > -60.0      # an audible residual, not a rounding effect
    # relative figure = residual dBFS - Return RMS dBFS (interior vs whole: within 0.2 dB)
    assert abs(shaped.nonlinear_rel_db - (shaped.nonlinear_dbfs - ret_dbfs)) < 0.2


def _stereo_send():
    a, b, c = _noise(11), _noise(12), _noise(13)
    left, right = a + 0.5 * b, a + 0.5 * c
    s = 0.5 / np.max(np.abs(_crop(left)))
    return np.stack([left * s, right * s], axis=1)


@pytest.mark.parametrize("delay", [0.0, 13.4])
def test_inverted_polarity_in_one_channel_flips_correlation(delay):
    s = _stereo_send()
    ident = np.stack([_chain(s[:, 0], delay=delay), _chain(s[:, 1], delay=delay)], axis=1)
    flip = np.stack([_chain(s[:, 0], delay=delay), _chain(s[:, 1], delay=delay, polarity=-1.0)], axis=1)
    r0 = residual_report(_crop(s), _crop(ident), FS)
    r1 = residual_report(_crop(s), _crop(flip), FS)
    print(f"delay={delay} send LR={r0.stereo_correlation_send:+.4f} "
          f"return LR ident={r0.stereo_correlation_return:+.4f} flip={r1.stereo_correlation_return:+.4f} "
          f"chan ident={[round(c.correlation, 4) for c in r0.channels]} "
          f"flip={[round(c.correlation, 4) for c in r1.channels]} "
          f"flip gains={[round(c.gain_db, 4) for c in r1.channels]} "
          f"flip nl={[round(c.nonlinear_dbfs, 1) for c in r1.channels]}")
    assert r0.stereo_correlation_send > 0.6
    assert abs(r0.stereo_correlation_return - r0.stereo_correlation_send) < 0.01
    assert r1.stereo_correlation_return < -0.6
    assert abs(r1.stereo_correlation_return + r0.stereo_correlation_send) < 0.01
    assert [c.correlation > 0.999 for c in r0.channels] == [True, True]
    assert r1.channels[0].correlation > 0.999
    assert r1.channels[1].correlation < -0.999
    assert r1.channels[1].polarity == -1
    # polarity is a linear, gain-neutral change: (a), (b) and (d) do not move
    for c in r1.channels:
        assert abs(c.gain_db) < 0.02
        assert np.max(np.abs(_measured(c.eq_db))) < 0.02
        assert c.nonlinear_dbfs < -100.0


def test_unexcited_bands_are_not_measured():
    s = _send(cutoff=0.05)  # content up to 2.4 kHz only
    ch = residual_report(_crop(s), _crop(_chain(s, gain_db=0.75)), FS).channels[0]
    band = np.asarray(ch.band_db)
    print(f"band_db={[None if not np.isfinite(v) else round(v, 3) for v in band]} gain={ch.gain_db:.4f}")
    assert np.all(np.isfinite(band[:6]))      # 31.25 Hz .. 1 kHz excited
    assert np.all(~np.isfinite(band[-2:]))    # 8 kHz and 16 kHz carry no Send power
    assert abs(ch.gain_db - 0.75) < 0.02


def test_mono_has_no_stereo_correlation_and_bad_shapes_raise():
    s = _crop(_send())
    r = residual_report(s, s * 0.5, FS)
    assert r.stereo_correlation_send is None and r.stereo_correlation_return is None
    assert len(r.channels) == 1
    with pytest.raises(ValueError):
        residual_report(s, s[:-1], FS)
    with pytest.raises(ValueError):
        residual_report(np.zeros((4, 4, 4)), np.zeros((4, 4, 4)), FS)
