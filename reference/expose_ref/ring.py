"""Slice 5 reference model: per-slot single-producer / single-consumer ring.

Pure-Python, single-threaded model of the semantics `cpp/expose/SlotRing.h`
implements, so the C++ port can be diffed against it op by op:

* eight independent slots A..H, each a power-of-two ring of `capacity`
  samples addressed by monotonic write / read counters (index = counter &
  (capacity - 1));
* push is all-or-nothing: a block that does not fit is refused, the overrun
  flag is raised and its length is added to `dropped`; a committed block adds
  its length to `write_count` and 1 to `seq`;
* pop returns up to n samples, zero-fills the rest and raises the underrun
  flag when it came up short;
* take_flags returns overrun (1) | underrun (2) and clears them.

`trace_lines` runs a seeded deterministic op schedule (a 64-bit LCG with
Knuth's MMIX constants, easy to reproduce bit-exactly in C++) and prints the
full ring state after every op; the C++ test exe prints the same lines with
`--trace`, and the two must match exactly (integer state, zero tolerance).
"""

SLOT_NAMES = "ABCDEFGH"
OVERRUN = 1
UNDERRUN = 2

_MASK64 = (1 << 64) - 1
LCG_MUL = 6364136223846793005
LCG_INC = 1442695040888963407


def is_valid_capacity(cap):
    return 16 <= cap <= (1 << 24) and (cap & (cap - 1)) == 0


class SlotRingModel:
    def __init__(self, capacity):
        if not is_valid_capacity(capacity):
            raise ValueError("capacity must be a power of two in [16, 2^24]")
        self.capacity = capacity
        self.data = [0] * capacity
        self.write_count = 0
        self.read_count = 0
        self.seq = 0
        self.dropped = 0
        self.overrun = False
        self.underrun = False

    def write_available(self):
        return self.capacity - (self.write_count - self.read_count)

    def read_available(self):
        return self.write_count - self.read_count

    def push(self, block):
        n = len(block)
        if n > self.write_available():
            self.dropped += n
            self.overrun = True
            return False
        mask = self.capacity - 1
        for j, v in enumerate(block):
            self.data[(self.write_count + j) & mask] = v
        self.write_count += n
        self.seq += 1
        return True

    def pop(self, n):
        got = min(n, self.read_available())
        mask = self.capacity - 1
        out = [self.data[(self.read_count + j) & mask] for j in range(got)] + [0] * (n - got)
        if got < n:
            self.underrun = True
        self.read_count += got
        return got, out

    def take_flags(self):
        f = (OVERRUN if self.overrun else 0) | (UNDERRUN if self.underrun else 0)
        self.overrun = False
        self.underrun = False
        return f


class SlotRingSetModel:
    def __init__(self, capacity):
        self.slots = [SlotRingModel(capacity) for _ in SLOT_NAMES]

    def slot(self, name):
        return self.slots[SLOT_NAMES.index(name)]


class Lcg:
    def __init__(self, seed):
        self.state = seed & _MASK64

    def next(self):
        self.state = (self.state * LCG_MUL + LCG_INC) & _MASK64
        return self.state >> 33


def trace_lines(seed=12345, steps=8000, capacity=2048, max_block=2048):
    """Deterministic op schedule on one slot; one state line per op.

    Line: `i op n ret write_count read_count seq dropped sum` where op is
    P (push of n consecutive offered sample numbers, ret = 1 committed / 0
    refused), R (pop n, ret = samples got, sum = sum of the got values) or
    F (take_flags, ret = flag bits).
    """
    ring = SlotRingModel(capacity)
    rng = Lcg(seed)
    offered = 0
    lines = []
    for i in range(steps):
        op = rng.next() % 4
        n = 1 + rng.next() % max_block
        total = 0
        if op < 2:
            ret = 1 if ring.push(list(range(offered, offered + n))) else 0
            offered += n
            tag = "P"
        elif op == 2:
            ret, out = ring.pop(n)
            total = sum(out[:ret])
            tag = "R"
        else:
            ret = ring.take_flags()
            n = 0
            tag = "F"
        lines.append(f"{i} {tag} {n} {ret} {ring.write_count} {ring.read_count} "
                     f"{ring.seq} {ring.dropped} {total}")
    return lines
