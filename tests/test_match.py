"""MATCH alignment tests on synthetic fixtures with known delay, polarity and gain.

Fixtures are built independently of the code under test: band-limited noise is
generated in the frequency domain, delayed by an exact phase ramp on a longer
periodic buffer, and the middle is cropped so the result is a true (non-circular)
fractional delay.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.match import estimate_alignment, fractional_delay  # noqa: E402

FS = 48000
N = FS  # 1 s analysis window
PAD = 4096

DELAY_TOL = 0.01   # samples
GAIN_TOL = 0.01    # dB (latched trim resolution in the spec)


def _bandlimited_pair(delay, gain_db=0.0, polarity=1, seed=1, cutoff=0.45):
    """Return (send, ret, clean_send_delayed) where ret = polarity * gain * send delayed."""
    rng = np.random.default_rng(seed)
    total = N + 2 * PAD
    spec = rng.standard_normal(total // 2 + 1) + 1j * rng.standard_normal(total // 2 + 1)
    k = np.arange(total // 2 + 1)
    spec[k > cutoff * total] = 0.0
    spec[0] = 0.0
    base = np.fft.irfft(spec, total)
    shifted = np.fft.irfft(spec * np.exp(-2j * np.pi * k * delay / total), total)
    base /= np.max(np.abs(base))
    shifted /= np.max(np.abs(np.fft.irfft(spec, total)))
    g = polarity * 10.0 ** (gain_db / 20.0)
    send = base[PAD:PAD + N]
    ret = g * shifted[PAD:PAD + N]
    return send, ret, shifted[PAD:PAD + N]


@pytest.mark.parametrize(
    "delay,gain_db,polarity",
    [
        (37.0, 0.0, 1),       # integer latency, unity
        (13.4, 0.75, -1),     # spec Phase 2 fixture: 13.4 samples, +0.75 dB, inverted
        (2.25, -3.0, 1),      # small fractional latency, cut
        (511.5, 6.0, -1),     # half-sample, longer latency, boost, inverted
    ],
)
def test_alignment_recovers_known_chain(delay, gain_db, polarity):
    send, ret, _ = _bandlimited_pair(delay, gain_db, polarity)
    a = estimate_alignment(send, ret)
    print(f"\n  true d={delay:.4f} g={gain_db:+.3f}dB p={polarity:+d} | "
          f"est d={a.delay_samples:.4f} g={a.gain_db:+.4f}dB p={a.polarity:+d} | "
          f"err d={abs(a.delay_samples - delay):.5f} g={abs(a.gain_db - gain_db):.5f}")
    assert a.polarity == polarity
    assert abs(a.delay_samples - delay) < DELAY_TOL
    assert abs(a.gain_db - gain_db) < GAIN_TOL


def test_alignment_with_noise_40db_snr():
    send, ret, _ = _bandlimited_pair(13.4, 0.75, -1, seed=7)
    rng = np.random.default_rng(99)
    noise = rng.standard_normal(N)
    noise *= np.sqrt(np.mean(ret ** 2) / np.mean(noise ** 2)) * 10 ** (-40 / 20)
    a = estimate_alignment(send, ret + noise)
    print(f"\n  40 dB SNR: est d={a.delay_samples:.4f} g={a.gain_db:+.4f}dB p={a.polarity:+d}")
    assert a.polarity == -1
    assert abs(a.delay_samples - 13.4) < 0.05
    assert abs(a.gain_db - 0.75) < 0.05


def test_fractional_delay_matches_exact_shift():
    send, _, exact = _bandlimited_pair(13.4)
    got = fractional_delay(send, 13.4)
    m = 256  # ignore edges, where the input has no history
    err = got[m:-m] - exact[m:-m]
    err_db = 10 * np.log10(np.mean(err ** 2) / np.mean(exact[m:-m] ** 2))
    print(f"\n  fractional_delay 13.4 residual = {err_db:.1f} dB")
    assert err_db < -60.0


def test_aligned_null_is_deep():
    """After applying the estimate, Return - aligned Send must null (the DIFFERENCE premise)."""
    send, ret, _ = _bandlimited_pair(13.4, 0.75, -1)
    a = estimate_alignment(send, ret)
    aligned = a.polarity * 10 ** (a.gain_db / 20) * fractional_delay(send, a.delay_samples)
    m = 256
    resid = ret[m:-m] - aligned[m:-m]
    null_db = 10 * np.log10(np.mean(resid ** 2) / np.mean(ret[m:-m] ** 2))
    print(f"\n  null depth = {null_db:.1f} dB")
    assert null_db < -60.0
