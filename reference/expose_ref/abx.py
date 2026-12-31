"""Slice 9 reference model: blind A / B / X switching.

Textbook math only:

* Equal-power (constant-power) crossfade, the sine / cosine law used for
  constant-power panning (C. Roads, "The Computer Music Tutorial", MIT Press
  1996, ch. on spatialisation; F. R. Moore, "Elements of Computer Music",
  1990). Over a fade of N samples with phase theta_n = (pi / 2) * n / (N - 1),

      g_out[n] = cos(theta_n),   g_in[n] = sin(theta_n),

  so g_out^2 + g_in^2 = 1 exactly: the summed power of two uncorrelated
  programmes is constant through the fade. Both gains are C-infinity inside
  the fade and hit exactly 1 / 0 at the ends, so the switch has no step; the
  largest per-sample gain change is about pi / (2 (N - 1)).

* ABX double-blind comparison (D. Clark, "High-Resolution Subjective Testing
  Using a Double-Blind Comparator", J. Audio Eng. Soc. 30(5), 1982): on each
  trial X is secretly A or B with probability 1/2 and the listener names it.

* Significance: exact one-sided binomial test of H0 "guessing" (p = 1/2),
  p-value = P(X >= k) for X ~ Binomial(n, 1/2) = sum_{i=k}^{n} C(n, i) / 2^n
  (see L. Leventhal, "Type 1 and Type 2 Errors in the Statistical Analysis
  of Listening Tests", J. Audio Eng. Soc. 34(6), 1986). Computed in exact
  rational arithmetic; no normal approximation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

__all__ = [
    "equal_power_gains",
    "crossfade",
    "binomial_p_value_exact",
    "binomial_p_value",
    "TrialEntry",
    "AbxSession",
]


# ---------------------------------------------------------------- crossfade --

def equal_power_gains(length: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (g_out, g_in) for an equal-power fade of `length` samples.

    g_out runs 1 -> 0 and g_in 0 -> 1, sample 0 and sample length-1 included.
    """
    length = int(length)
    if length < 2:
        raise ValueError("crossfade length must be at least 2 samples")
    theta = (np.pi / 2.0) * np.arange(length) / (length - 1)
    g_out = np.cos(theta)
    g_in = np.sin(theta)
    # Pin the end points exactly so the fade joins the held signals with no step.
    g_out[0], g_in[0] = 1.0, 0.0
    g_out[-1], g_in[-1] = 0.0, 1.0
    return g_out, g_in


def crossfade(a: np.ndarray, b: np.ndarray, start: int, length: int) -> np.ndarray:
    """Switch from `a` to `b`: `a` before `start`, an equal-power fade over
    samples [start, start + length), then `b`. Works on 1-D or (n, ch) arrays.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    n = a.shape[0]
    start = int(start)
    if start < 0 or start + int(length) > n:
        raise ValueError("fade [start, start + length) must lie inside the signal")
    g_out, g_in = equal_power_gains(length)
    if a.ndim > 1:
        g_out = g_out.reshape((-1,) + (1,) * (a.ndim - 1))
        g_in = g_in.reshape((-1,) + (1,) * (a.ndim - 1))
    y = np.empty_like(a)
    end = start + int(length)
    y[:start] = a[:start]
    y[start:end] = g_out * a[start:end] + g_in * b[start:end]
    y[end:] = b[end:]
    return y


# ------------------------------------------------------------------ p-value --

def binomial_p_value_exact(correct: int, trials: int) -> Fraction:
    """Exact one-sided p-value P(X >= correct), X ~ Binomial(trials, 1/2)."""
    correct, trials = int(correct), int(trials)
    if trials < 0 or correct < 0 or correct > trials:
        raise ValueError("need 0 <= correct <= trials")
    tail = sum(math.comb(trials, i) for i in range(correct, trials + 1))
    return Fraction(tail, 2 ** trials)


def binomial_p_value(correct: int, trials: int) -> float:
    """Float view of binomial_p_value_exact."""
    return float(binomial_p_value_exact(correct, trials))


# ---------------------------------------------------------------- trial log --

@dataclass(frozen=True)
class TrialEntry:
    index: int            # 1-based trial number
    x: str                # hidden assignment, "A" or "B"
    guess: str            # listener's answer, "A" or "B"
    correct: bool
    correct_so_far: int
    p_value: float        # live p-value after this trial


class AbxSession:
    """Trial counter and log with a live exact binomial p-value.

    new_trial() draws the hidden X (fair coin from a seedable PRNG) and returns
    it to the host so it can route audio; the UI must not show it. answer()
    closes the open trial and appends a TrialEntry.
    """

    def __init__(self, seed: int | None = None):
        self._rng = random.Random(seed)
        self._open: str | None = None
        self.log: list[TrialEntry] = []
        self.correct = 0

    @property
    def trials(self) -> int:
        return len(self.log)

    def new_trial(self) -> str:
        if self._open is not None:
            raise RuntimeError("previous trial has not been answered")
        self._open = "A" if self._rng.random() < 0.5 else "B"
        return self._open

    def answer(self, guess: str) -> TrialEntry:
        if self._open is None:
            raise RuntimeError("no trial is open")
        if guess not in ("A", "B"):
            raise ValueError("guess must be 'A' or 'B'")
        right = guess == self._open
        self.correct += int(right)
        entry = TrialEntry(
            index=len(self.log) + 1,
            x=self._open,
            guess=guess,
            correct=right,
            correct_so_far=self.correct,
            p_value=binomial_p_value(self.correct, len(self.log) + 1),
        )
        self.log.append(entry)
        self._open = None
        return entry

    def p_value(self) -> float:
        return binomial_p_value(self.correct, self.trials)
