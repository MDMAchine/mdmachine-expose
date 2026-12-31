"""Slice 5: SPSC slot ring reference model, and the C++ port diffed against it.

Expected values are worked out by hand here from the ring's rules (counter &
(capacity - 1) addressing, all-or-nothing push, partial pop with zero fill,
sticky flags), independent of the code under test.

`test_cpp_trace_matches_reference` runs only when EXPOSE_RING_EXE names a
built `test_slot_ring.exe`; it diffs the exe's `--trace` output against
`ring_cli --trace` line by line with zero tolerance (all state is integer).
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REF = Path(__file__).resolve().parents[1] / "reference"
sys.path.insert(0, str(REF))
from expose_ref.ring import (OVERRUN, SLOT_NAMES, UNDERRUN, Lcg, SlotRingModel,  # noqa: E402
                             SlotRingSetModel, trace_lines)


def test_push_pop_wraps_in_order():
    r = SlotRingModel(16)
    k = 0
    seen = []
    for n in (5, 9, 13, 7, 16, 1, 11):
        assert r.push(list(range(k, k + n)))
        k += n
        got, out = r.pop(n)
        assert got == n
        seen += out
    assert seen == list(range(k))
    assert r.write_count == r.read_count == 62 and r.seq == 7


def test_overrun_is_all_or_nothing_and_flagged():
    r = SlotRingModel(16)
    assert r.push(list(range(12)))
    assert not r.push([99] * 5)          # 5 > 4 free: refused whole
    assert r.write_count == 12 and r.seq == 1 and r.dropped == 5
    assert r.take_flags() == OVERRUN and r.take_flags() == 0
    got, out = r.pop(12)
    assert got == 12 and out == list(range(12))   # unread data intact


def test_underrun_partial_pop_zero_fills():
    r = SlotRingModel(16)
    r.push([7, 8, 9])
    got, out = r.pop(6)
    assert got == 3 and out == [7, 8, 9, 0, 0, 0]
    assert r.take_flags() == UNDERRUN
    assert r.pop(2) == (0, [0, 0]) and r.take_flags() == UNDERRUN


def test_slots_are_isolated():
    s = SlotRingSetModel(32)
    for i in range(100):
        s.slot("A").push([i] * 20)
        s.slot("A").pop(20)
    for name in SLOT_NAMES[1:]:
        b = s.slot(name)
        assert (b.write_count, b.read_count, b.seq, b.dropped) == (0, 0, 0, 0)
        assert set(b.data) == {0}


def test_bad_capacity_rejected():
    for cap in (0, 8, 100, 1 << 25):
        with pytest.raises(ValueError):
            SlotRingModel(cap)


def test_lcg_matches_mmix_constants():
    g = Lcg(1)
    x = (1 * 6364136223846793005 + 1442695040888963407) % (1 << 64)
    assert g.next() == x >> 33


def test_trace_is_deterministic_and_exercises_every_path():
    a = trace_lines(12345, 8000, 2048)
    assert a == trace_lines(12345, 8000, 2048) and len(a) == 8000
    ops = [ln.split() for ln in a]
    assert any(o[1] == "P" and o[3] == "0" for o in ops)          # refused push
    assert any(o[1] == "R" and int(o[3]) < int(o[2]) for o in ops)  # short pop
    assert any(o[1] == "F" and int(o[3]) & OVERRUN for o in ops)
    assert any(o[1] == "F" and int(o[3]) & UNDERRUN for o in ops)


def test_cli_trace_and_bad_capacity():
    env = dict(os.environ, PYTHONPATH=str(REF))
    p = subprocess.run([sys.executable, "-m", "expose_ref.ring_cli", "--trace", "--steps", "50"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 0 and p.stdout.splitlines() == trace_lines(12345, 50, 2048)
    p = subprocess.run([sys.executable, "-m", "expose_ref.ring_cli", "--trace", "--capacity", "100"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == 2


@pytest.mark.skipif(not os.environ.get("EXPOSE_RING_EXE"), reason="EXPOSE_RING_EXE not set")
def test_cpp_trace_matches_reference():
    exe = os.environ["EXPOSE_RING_EXE"]
    for seed, cap in ((12345, 2048), (777, 4096), (3, 64)):
        p = subprocess.run([exe, "--trace", str(seed), "8000", str(cap)], capture_output=True, text=True)
        assert p.returncode == 0
        cpp = p.stdout.splitlines()
        ref = trace_lines(seed, 8000, cap)
        bad = [i for i, (x, y) in enumerate(zip(cpp, ref)) if x != y]
        assert len(cpp) == len(ref) and not bad, f"seed {seed}: {len(bad)} lines differ, first {bad[:3]}"
