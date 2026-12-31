"""Command line for the slice 5 ring reference model.

    python -m expose_ref.ring_cli --trace [--seed S] [--steps N] [--capacity C]

prints the deterministic state trace (see `ring.trace_lines`), one line per
op, in the exact format `test_slot_ring.exe --trace` prints. Exit 2 on a bad
capacity.
"""

import argparse
import sys

from .ring import is_valid_capacity, trace_lines


def main(argv=None):
    ap = argparse.ArgumentParser(prog="expose_ref.ring_cli")
    ap.add_argument("--trace", action="store_true", required=True)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--capacity", type=int, default=2048)
    a = ap.parse_args(argv)
    if not is_valid_capacity(a.capacity) or a.steps < 0:
        print("error: capacity must be a power of two in [16, 2^24]", file=sys.stderr)
        return 2
    sys.stdout.write("\n".join(trace_lines(a.seed, a.steps, a.capacity)) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
