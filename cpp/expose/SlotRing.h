// SlotRing.h -- EXPOSE v1, slice 5.
//
// Single-producer / single-consumer lock-free sample rings, one per slot A..H,
// laid out inside a caller-supplied memory block (heap, or a shared-memory
// mapping from SharedMemWin.h so a Send and a Return instance in different
// processes can talk).
//
// Textbook SPSC design: each slot keeps two monotonic 64-bit sample counters,
// writeCount (owned by the producer) and readCount (owned by the consumer).
// fill = writeCount - readCount, capacity is a power of two, and the buffer
// index is counter & (capacity - 1). The producer publishes with a release
// store after copying the samples; the consumer reads the counter with an
// acquire load before copying (and vice versa for freeing space).
//
// Audio-side calls (push, pop, *Available, takeFlags, counters) take no locks,
// never allocate and never block. format() / attach() are setup calls.
//
// Policies:
//   push  is all-or-nothing: if the block does not fit, nothing is written,
//         the overrun flag is raised and the block length is added to
//         dropped(). The writer's offered-sample position is the caller's job;
//         producerCounter() counts committed samples only.
//   pop   returns as many samples as are available (up to n), zero-fills the
//         rest of dst and raises the underrun flag when it came up short.
//   flags are sticky until the consumer calls takeFlags().
//
// Header layout (all offsets fixed, so two processes agree on it):
//   [RegionHeader 64 B][SlotHeader x 8, 192 B each][slot data x 8, cap floats]

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>

namespace expose {

constexpr uint32_t kNumSlots = 8;  // A..H
constexpr uint32_t kRingMagic = 0x52505845u;  // "EXPR" little-endian
constexpr uint32_t kRingVersion = 1;
constexpr uint32_t kMinCapacity = 16;
constexpr uint32_t kMaxCapacity = 1u << 24;

enum RingFlag : uint32_t { kOverrun = 1u, kUnderrun = 2u };

static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomics must be lock-free");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "32-bit atomics must be lock-free");

struct alignas(64) RegionHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t numSlots;
    uint32_t capacity;
    char pad[48];
};

// Producer-owned and consumer-owned words sit on separate cache lines.
struct alignas(64) SlotHeader {
    std::atomic<uint64_t> writeCount;  // producer: samples committed, monotonic
    char pad0[56];
    std::atomic<uint64_t> readCount;   // consumer: samples consumed, monotonic
    std::atomic<uint32_t> underrun;    // consumer sets and clears
    char pad1[52];
    std::atomic<uint64_t> seq;         // producer: blocks committed, monotonic
    std::atomic<uint64_t> dropped;     // producer: samples refused on overrun
    std::atomic<uint32_t> overrun;     // producer sets, consumer clears
    char pad2[44];
};

static_assert(sizeof(RegionHeader) == 64, "RegionHeader layout");
static_assert(sizeof(SlotHeader) == 192, "SlotHeader layout");

inline bool isValidCapacity(uint32_t cap) {
    return cap >= kMinCapacity && cap <= kMaxCapacity && (cap & (cap - 1u)) == 0;
}

class SlotWriter {
public:
    SlotWriter() = default;
    SlotWriter(SlotHeader* h, float* data, uint32_t cap) : h_(h), data_(data), cap_(cap) {}
    bool valid() const { return h_ != nullptr; }

    uint32_t writeAvailable() const {
        const uint64_t w = h_->writeCount.load(std::memory_order_relaxed);
        const uint64_t r = h_->readCount.load(std::memory_order_acquire);
        return cap_ - static_cast<uint32_t>(w - r);
    }

    bool push(const float* src, uint32_t n) {
        const uint64_t w = h_->writeCount.load(std::memory_order_relaxed);
        const uint64_t r = h_->readCount.load(std::memory_order_acquire);
        const uint64_t freeSamples = cap_ - (w - r);
#if EXPOSE_RING_MUTANT == 1
        (void)freeSamples;  // mutant 1: no free-space check (overwrites unread data)
#else
        if (n > freeSamples) {
            h_->dropped.store(h_->dropped.load(std::memory_order_relaxed) + n,
                              std::memory_order_release);
            h_->overrun.store(1u, std::memory_order_release);
            return false;
        }
#endif
        const uint32_t idx = static_cast<uint32_t>(w) & (cap_ - 1u);
        const uint32_t first = (n < cap_ - idx) ? n : cap_ - idx;
        std::memcpy(data_ + idx, src, sizeof(float) * first);
        if (n > first) std::memcpy(data_, src + first, sizeof(float) * (n - first));
        h_->writeCount.store(w + n, std::memory_order_release);
        h_->seq.store(h_->seq.load(std::memory_order_relaxed) + 1u, std::memory_order_release);
        return true;
    }

    uint64_t producerCounter() const { return h_->writeCount.load(std::memory_order_relaxed); }
    uint64_t sequence() const { return h_->seq.load(std::memory_order_relaxed); }
    uint64_t dropped() const { return h_->dropped.load(std::memory_order_relaxed); }

private:
    SlotHeader* h_ = nullptr;
    float* data_ = nullptr;
    uint32_t cap_ = 0;
};

class SlotReader {
public:
    SlotReader() = default;
    SlotReader(SlotHeader* h, const float* data, uint32_t cap) : h_(h), data_(data), cap_(cap) {}
    bool valid() const { return h_ != nullptr; }

    uint32_t readAvailable() const {
        const uint64_t w = h_->writeCount.load(std::memory_order_acquire);
        const uint64_t r = h_->readCount.load(std::memory_order_relaxed);
        return static_cast<uint32_t>(w - r);
    }

    // Returns samples copied; dst[got..n) is zero-filled.
    uint32_t pop(float* dst, uint32_t n) {
        const uint64_t r = h_->readCount.load(std::memory_order_relaxed);
        const uint64_t w = h_->writeCount.load(std::memory_order_acquire);
        const uint32_t avail = static_cast<uint32_t>(w - r);
        const uint32_t got = n < avail ? n : avail;
        const uint32_t idx = static_cast<uint32_t>(r) & (cap_ - 1u);
        const uint32_t first = (got < cap_ - idx) ? got : cap_ - idx;
        std::memcpy(dst, data_ + idx, sizeof(float) * first);
        if (got > first) std::memcpy(dst + first, data_, sizeof(float) * (got - first));
        if (got < n) {
            std::memset(dst + got, 0, sizeof(float) * (n - got));
            h_->underrun.store(1u, std::memory_order_relaxed);
        }
#if EXPOSE_RING_MUTANT == 2
        // mutant 2: consumer frees one sample too few (re-reads the last one)
        h_->readCount.store(r + got - (got > 1 ? 1u : 0u), std::memory_order_release);
#else
        h_->readCount.store(r + got, std::memory_order_release);
#endif
        return got;
    }

    // Returns kOverrun / kUnderrun bits seen since the last call and clears them.
    uint32_t takeFlags() {
        uint32_t f = 0;
        if (h_->overrun.exchange(0u, std::memory_order_acq_rel)) f |= kOverrun;
        if (h_->underrun.exchange(0u, std::memory_order_relaxed)) f |= kUnderrun;
        return f;
    }

    uint64_t readCounter() const { return h_->readCount.load(std::memory_order_relaxed); }
    uint64_t producerCounter() const { return h_->writeCount.load(std::memory_order_acquire); }
    uint64_t sequence() const { return h_->seq.load(std::memory_order_acquire); }
    uint64_t dropped() const { return h_->dropped.load(std::memory_order_acquire); }

private:
    SlotHeader* h_ = nullptr;
    const float* data_ = nullptr;
    uint32_t cap_ = 0;
};

class SlotRingSet {
public:
    static constexpr size_t requiredBytes(uint32_t cap) {
        return sizeof(RegionHeader) + sizeof(SlotHeader) * kNumSlots +
               sizeof(float) * static_cast<size_t>(cap) * kNumSlots;
    }

    // Setup call (not real-time): zeroes the block and writes the layout.
    // mem must be 64-byte aligned (a mapping view or an aligned allocation).
    bool format(void* mem, size_t bytes, uint32_t cap) {
        if (!mem || !isValidCapacity(cap) || bytes < requiredBytes(cap) ||
            (reinterpret_cast<uintptr_t>(mem) & 63u) != 0)
            return false;
        std::memset(mem, 0, requiredBytes(cap));
        auto* rh = static_cast<RegionHeader*>(mem);
        rh->version = kRingVersion;
        rh->numSlots = kNumSlots;
        rh->capacity = cap;
        auto* sh = reinterpret_cast<SlotHeader*>(rh + 1);
        for (uint32_t i = 0; i < kNumSlots; ++i) {
            SlotHeader* s = new (&sh[i]) SlotHeader;
            s->writeCount.store(0, std::memory_order_relaxed);
            s->readCount.store(0, std::memory_order_relaxed);
            s->underrun.store(0, std::memory_order_relaxed);
            s->seq.store(0, std::memory_order_relaxed);
            s->dropped.store(0, std::memory_order_relaxed);
            s->overrun.store(0, std::memory_order_relaxed);
        }
        std::atomic_thread_fence(std::memory_order_release);
        rh->magic = kRingMagic;  // written last: attach() refuses a half-formatted block
        return bindTo(mem, bytes);
    }

    // Attach to a block another instance already formatted.
    bool attach(void* mem, size_t bytes) {
        if (!mem || bytes < sizeof(RegionHeader) || (reinterpret_cast<uintptr_t>(mem) & 63u) != 0)
            return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        return bindTo(mem, bytes);
    }

    bool valid() const { return slots_ != nullptr; }
    uint32_t capacity() const { return cap_; }

    SlotWriter writer(uint32_t slot) const {
        return slot < kNumSlots && slots_ ? SlotWriter(&slots_[slot], slotData(slot), cap_) : SlotWriter();
    }
    SlotReader reader(uint32_t slot) const {
        return slot < kNumSlots && slots_ ? SlotReader(&slots_[slot], slotData(slot), cap_) : SlotReader();
    }

    // Raw view of a slot's sample storage (tests and diagnostics only).
    float* slotData(uint32_t slot) const {
#if EXPOSE_RING_MUTANT == 3
        (void)slot;  // mutant 3: every slot aliases slot A's storage
        return data_;
#else
        return data_ + static_cast<size_t>(slot) * cap_;
#endif
    }

private:
    bool bindTo(void* mem, size_t bytes) {
        auto* rh = static_cast<RegionHeader*>(mem);
        if (rh->magic != kRingMagic || rh->version != kRingVersion || rh->numSlots != kNumSlots ||
            !isValidCapacity(rh->capacity) || bytes < requiredBytes(rh->capacity))
            return false;
        cap_ = rh->capacity;
        slots_ = reinterpret_cast<SlotHeader*>(rh + 1);
        data_ = reinterpret_cast<float*>(slots_ + kNumSlots);
        return true;
    }

    SlotHeader* slots_ = nullptr;
    float* data_ = nullptr;
    uint32_t cap_ = 0;
};

}  // namespace expose
