"""Slice 9 A / B / X reference tests: equal-power crossfade, trial log, exact
one-sided binomial p-value.

Expected p-values are written as literal integer ratios over 2^16, summed by
hand from Pascal's triangle row 16 (1 16 120 560 1820 4368 8008 11440 12870 ...),
independent of the code under test.

Numbers are printed so `pytest -s` shows the measured values.
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reference"))
from expose_ref.abx import (  # noqa: E402
    AbxSession,
    binomial_p_value,
    binomial_p_value_exact,
    crossfade,
    equal_power_gains,
)

POWER_TOL_DB = 0.01
STEP_LIMIT_DB = -60.0
FADE_LEN = 4096  # about 85 ms at 48 kHz


def _db(x):
    return 20.0 * math.log10(max(abs(x), 1e-300))


# ---------------------------------------------------------------- crossfade --

@pytest.mark.parametrize("length", [2, 64, 1024, FADE_LEN])
def test_gains_constant_power(length):
    g_out, g_in = equal_power_gains(length)
    assert g_out.shape == (length,) and g_in.shape == (length,)
    power_db = 10.0 * np.log10(g_out ** 2 + g_in ** 2)
    worst = float(np.max(np.abs(power_db)))
    mid = length // 2
    print(f"\nlen={length}: worst power dev {worst:.6f} dB, "
          f"mid power {power_db[mid]:+.4f} dB (tol {POWER_TOL_DB} dB)")
    assert worst <= POWER_TOL_DB


def test_gains_endpoints_and_monotone():
    g_out, g_in = equal_power_gains(FADE_LEN)
    print(f"\nendpoints g_out {g_out[0]:.6f}->{g_out[-1]:.6f}, "
          f"g_in {g_in[0]:.6f}->{g_in[-1]:.6f}")
    assert g_out[0] == pytest.approx(1.0, abs=1e-12)
    assert g_in[0] == pytest.approx(0.0, abs=1e-12)
    assert g_out[-1] == pytest.approx(0.0, abs=1e-12)
    assert g_in[-1] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(g_in) > 0.0) and np.all(np.diff(g_out) < 0.0)


@pytest.mark.parametrize("from_level,to_level", [(1.0, 0.0), (0.0, 1.0), (1.0, -1.0)])
def test_crossfade_no_step(from_level, to_level):
    """Full-scale DC into another DC level: the output must have no sample-to-
    sample jump above -60 dBFS anywhere, including at fade entry and exit."""
    n = FADE_LEN + 2000
    a = np.full(n, from_level)
    b = np.full(n, to_level)
    start = 1000
    y = crossfade(a, b, start=start, length=FADE_LEN)
    assert y.shape == (n,)
    assert np.all(y[:start] == from_level)
    assert np.all(y[start + FADE_LEN:] == to_level)
    worst = float(np.max(np.abs(np.diff(y))))
    # A hard switch would jump |to - from| (0 dB or +6 dB).
    print(f"\n{from_level:+.0f}->{to_level:+.0f}: worst step {_db(worst):.2f} dBFS "
          f"(limit {STEP_LIMIT_DB} dBFS, hard switch {_db(to_level - from_level):+.2f})")
    assert _db(worst) <= STEP_LIMIT_DB


def test_crossfade_uncorrelated_power_constant():
    """Two uncorrelated equal-RMS signals (sine / cosine at one frequency, an
    integer number of cycles per window): windowed output power stays flat."""
    fs, f = 48000, 1000.0
    n = 3 * FADE_LEN
    t = np.arange(n) / fs
    a = np.sin(2 * np.pi * f * t)
    b = np.cos(2 * np.pi * f * t)
    start = FADE_LEN
    y = crossfade(a, b, start=start, length=FADE_LEN)
    win = 48  # one period at 1 kHz
    ref = 10 * np.log10(np.mean(a[:win] ** 2))
    devs = []
    for i in range(start - win, start + FADE_LEN + win, win // 2):
        devs.append(10 * np.log10(np.mean(y[i:i + win] ** 2)) - ref)
    worst = float(np.max(np.abs(devs)))
    print(f"\nwindowed power through fade: worst dev {worst:.4f} dB "
          f"over {len(devs)} windows")
    # Gains move by < 2 % across one 48-sample window, so the residual
    # sin*cos cross-term leaves well under 0.05 dB.
    assert worst <= 0.05


def test_crossfade_length_param():
    n = 600
    y = crossfade(np.ones(n), np.zeros(n), start=100, length=200)
    moving = np.nonzero((y > 0.0) & (y < 1.0))[0]
    print(f"\nfade samples strictly between levels: {moving[0]}..{moving[-1]}")
    # Gains are exactly 1 at sample 100 and exactly 0 at sample 299.
    assert moving[0] == 101 and moving[-1] == 298
    assert y[100] == 1.0 and y[299] == 0.0
    with pytest.raises(ValueError):
        equal_power_gains(1)
    with pytest.raises(ValueError):
        crossfade(np.ones(10), np.zeros(10), start=5, length=8)


# ------------------------------------------------------------------ p-value --

# P(X >= k), X ~ Binomial(16, 1/2), as k-tail sums of row 16 over 65536.
EXACT_16 = {
    16: Fraction(1, 65536),
    12: Fraction(1 + 16 + 120 + 560 + 1820, 65536),             # 2517
    9: Fraction(1 + 16 + 120 + 560 + 1820 + 4368 + 8008 + 11440, 65536),  # 26333
    8: Fraction(26333 + 12870, 65536),                           # 39203
    0: Fraction(1),
}


@pytest.mark.parametrize("k", sorted(EXACT_16))
def test_p_value_exact_fraction(k):
    got = binomial_p_value_exact(k, 16)
    print(f"\n{k}/16: got {got} = {float(got):.6f}, want {EXACT_16[k]} = {float(EXACT_16[k]):.6f}")
    assert got == EXACT_16[k]


@pytest.mark.parametrize("k,n,want", [(12, 16, 0.0384), (9, 16, 0.4018),
                                      (16, 16, 0.0000153), (14, 20, 0.0577)])
def test_p_value_float(k, n, want):
    got = binomial_p_value(k, n)
    print(f"\n{k}/{n}: p = {got:.6f} (want {want})")
    if want >= 1e-4:
        assert round(got, 4) == want
    else:
        assert got == pytest.approx(want, rel=0.01)


def test_p_value_bad_input():
    for k, n in [(-1, 16), (17, 16), (0, -1)]:
        with pytest.raises(ValueError):
            binomial_p_value_exact(k, n)
    assert binomial_p_value_exact(0, 0) == 1


# ---------------------------------------------------------------- trial log --

def test_session_log_and_live_p():
    s = AbxSession(seed=1234)
    pattern = [True] * 12 + [False] * 4  # 12 of 16 correct
    xs = []
    for i, right in enumerate(pattern):
        x = s.new_trial()
        assert x in ("A", "B")
        xs.append(x)
        guess = x if right else ("B" if x == "A" else "A")
        entry = s.answer(guess)
        assert entry.index == i + 1 and entry.x == x and entry.guess == guess
        assert entry.correct is right
        assert entry.p_value == pytest.approx(binomial_p_value(entry.correct_so_far, i + 1))
    print(f"\nsession: {s.correct}/{s.trials}, p = {s.p_value():.4f}, "
          f"X=A {xs.count('A')} / X=B {xs.count('B')}")
    assert (s.trials, s.correct) == (16, 12)
    assert round(s.p_value(), 4) == 0.0384
    assert len(s.log) == 16 and [e.index for e in s.log] == list(range(1, 17))
    # Seeded and reproducible; both hidden assignments occur.
    s2 = AbxSession(seed=1234)
    xs2 = []
    for _ in range(16):
        xs2.append(s2.new_trial())
        s2.answer("A")
    assert xs2 == xs
    assert 0 < xs.count("A") < 16


def test_session_protocol_errors():
    s = AbxSession(seed=1)
    with pytest.raises(RuntimeError):
        s.answer("A")  # no trial open
    s.new_trial()
    with pytest.raises(RuntimeError):
        s.new_trial()  # previous trial unanswered
    with pytest.raises(ValueError):
        s.answer("X")
    assert s.p_value() == 1.0
