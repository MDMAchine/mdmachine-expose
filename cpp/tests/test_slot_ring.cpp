// test_slot_ring.cpp -- EXPOSE v1, slice 5 standalone test exe (no JUCE).
//
//   test_slot_ring            run all checks, print a PASS/FAIL table, exit 0 / 1
//   test_slot_ring --trace [seed steps capacity]
//                             print the deterministic op trace that
//                             reference/expose_ref/ring_cli.py --trace prints
//
// Build: cl /std:c++17 /O2 /EHsc /W4 /I..\expose test_slot_ring.cpp
// Mutant builds for the teeth check: add /DEXPOSE_RING_MUTANT=1|2|3.

#include "SlotRing.h"
#ifdef _WIN32
#include "SharedMemWin.h"
#endif

#include <cstdarg>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace expose;
using Clock = std::chrono::steady_clock;

namespace {

constexpr uint32_t kSampleRate = 48000;
constexpr uint32_t kSeconds = 10;
constexpr uint32_t kTotal = kSampleRate * kSeconds;  // 480000 numbered samples
constexpr uint32_t kMaxBlock = 2048;

struct Lcg {  // same constants as reference/expose_ref/ring.py
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33);
    }
};

struct AlignedBlock {
    explicit AlignedBlock(size_t bytes) : raw(bytes + 64) {
        uintptr_t p = reinterpret_cast<uintptr_t>(raw.data());
        ptr = reinterpret_cast<void*>((p + 63u) & ~uintptr_t(63u));
        size = bytes;
    }
    std::vector<unsigned char> raw;
    void* ptr;
    size_t size;
};

struct Row {
    std::string name;
    bool pass;
    std::string detail;
};
std::vector<Row> g_rows;
void record(const std::string& name, bool pass, const std::string& detail) {
    g_rows.push_back({name, pass, detail});
}

// Stream accounting: expected next value, lost (gaps), duplicated (repeats).
struct StreamCheck {
    uint64_t expected = 0, lost = 0, dup = 0, received = 0;
    void see(float f) {
        const uint64_t v = static_cast<uint64_t>(f);
        ++received;
        if (v == expected) {
            ++expected;
        } else if (v > expected) {
            lost += v - expected;
            expected = v + 1;
        } else {
            ++dup;
        }
    }
};

// Producer waits for space (never overruns); consumer reads random sizes.
struct LosslessResult {
    StreamCheck sc;
    uint32_t overrunSeen = 0;
    uint64_t seq = 0, counter = 0;
    bool timedOut = false;
};
LosslessResult runLossless(const SlotRingSet& set, uint32_t slot, float base, uint32_t total,
                           uint64_t seedP, uint64_t seedC) {
    LosslessResult res;
    SlotWriter w = set.writer(slot);
    SlotReader r = set.reader(slot);
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    std::thread prod([&] {
        Lcg rng(seedP);
        std::vector<float> blk(kMaxBlock);
        uint32_t k = 0;
        while (k < total) {
            uint32_t n = 1 + rng.next() % kMaxBlock;
            if (n > total - k) n = total - k;
            for (uint32_t j = 0; j < n; ++j) blk[j] = base + static_cast<float>(k + j);
            while (w.writeAvailable() < n) {
                if (Clock::now() > deadline) return;
                std::this_thread::yield();
            }
            w.push(blk.data(), n);
            k += n;
        }
    });
    Lcg rng(seedC);
    std::vector<float> buf(kMaxBlock);
    StreamCheck& sc = res.sc;
    while (sc.expected < total) {
        if (Clock::now() > deadline) { res.timedOut = true; break; }
        const uint32_t n = 1 + rng.next() % kMaxBlock;
        const uint32_t got = r.pop(buf.data(), n);
        for (uint32_t j = 0; j < got; ++j) sc.see(buf[j] - base);
        if (got == 0) std::this_thread::yield();
        if (r.takeFlags() & kOverrun) ++res.overrunSeen;
    }
    prod.join();
    res.seq = r.sequence();
    res.counter = r.producerCounter();
    return res;
}

std::string fmt(const char* f, ...) {
    char b[512];
    va_list ap;
    va_start(ap, f);
    vsnprintf(b, sizeof b, f, ap);
    va_end(ap);
    return b;
}

void testLossless() {
    AlignedBlock mem(SlotRingSet::requiredBytes(4096));
    SlotRingSet set;
    const bool ok = set.format(mem.ptr, mem.size, 4096);
    LosslessResult r = runLossless(set, 0, 0.f, kTotal, 1, 2);
    const bool pass = ok && !r.timedOut && r.sc.expected == kTotal && r.sc.lost == 0 && r.sc.dup == 0 &&
                      r.sc.received == kTotal && r.overrunSeen == 0 && r.counter == kTotal;
    record("lossless 10s@48k slot A, blocks 1..2048", pass,
           fmt("received=%llu/%u lost=%llu dup=%llu overrun=%u seq=%llu counter=%llu",
               (unsigned long long)r.sc.received, kTotal, (unsigned long long)r.sc.lost,
               (unsigned long long)r.sc.dup, r.overrunSeen, (unsigned long long)r.seq,
               (unsigned long long)r.counter));
}

// Deterministic: consumer never reads while 5 x 1024 blocks go into 4096.
void testOverrunDeterministic() {
    AlignedBlock mem(SlotRingSet::requiredBytes(4096));
    SlotRingSet set;
    set.format(mem.ptr, mem.size, 4096);
    SlotWriter w = set.writer(0);
    SlotReader r = set.reader(0);
    std::vector<float> blk(1024);
    int refused = 0;
    for (uint32_t b = 0; b < 5; ++b) {
        for (uint32_t j = 0; j < 1024; ++j) blk[j] = static_cast<float>(b * 1024 + j);
        if (!w.push(blk.data(), 1024)) ++refused;
    }
    const uint32_t f1 = r.takeFlags();
    const uint32_t f2 = r.takeFlags();
    std::vector<float> out(4096);
    const uint32_t got = r.pop(out.data(), 4096);
    uint32_t bad = 0;
    for (uint32_t j = 0; j < got; ++j) bad += (out[j] != static_cast<float>(j));
    const bool pass = refused == 1 && (f1 & kOverrun) && f2 == 0 && w.dropped() == 1024 &&
                      w.producerCounter() == 4096 && w.sequence() == 4 && got == 4096 && bad == 0;
    record("overrun flag on stalled consumer (exact)", pass,
           fmt("refused=%d flags=%u then %u dropped=%llu counter=%llu seq=%llu got=%u corrupt=%u", refused,
               f1, f2, (unsigned long long)w.dropped(), (unsigned long long)w.producerCounter(),
               (unsigned long long)w.sequence(), got, bad));
}

// Threaded: non-blocking producer (audio-thread style), consumer stalls 100 ms.
// Every gap the consumer sees must be accounted for by dropped(); no duplicates.
void testOverrunThreaded() {
    AlignedBlock mem(SlotRingSet::requiredBytes(4096));
    SlotRingSet set;
    set.format(mem.ptr, mem.size, 4096);
    SlotWriter w = set.writer(0);
    SlotReader r = set.reader(0);
    std::atomic<bool> done{false};
    std::atomic<uint32_t> lastValue{0};
    std::thread prod([&] {
        Lcg rng(7);
        std::vector<float> blk(kMaxBlock);
        uint32_t k = 0;
        while (k < kTotal) {
            uint32_t n = 1 + rng.next() % kMaxBlock;
            if (n > kTotal - k) n = kTotal - k;
            for (uint32_t j = 0; j < n; ++j) blk[j] = static_cast<float>(k + j);
            w.push(blk.data(), n);  // never waits: refused blocks are dropped
            k += n;
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        done.store(true);
    });
    Lcg rng(8);
    std::vector<float> buf(kMaxBlock);
    StreamCheck sc;
    uint32_t overrunSeen = 0;
    const auto stallAt = Clock::now() + std::chrono::milliseconds(50);
    bool stalled = false;
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    for (;;) {
        if (!stalled && Clock::now() > stallAt) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            stalled = true;
        }
        const bool fin = done.load();
        const uint32_t got = r.pop(buf.data(), 1 + rng.next() % kMaxBlock);
        for (uint32_t j = 0; j < got; ++j) sc.see(buf[j]);
        if (r.takeFlags() & kOverrun) ++overrunSeen;
        if ((fin && r.readAvailable() == 0) || Clock::now() > deadline) break;
        if (got == 0) std::this_thread::yield();
    }
    prod.join();
    // Trailing refused blocks never show up as a gap; add them back.
    const uint64_t tailDropped = kTotal - sc.expected;
    const bool pass = overrunSeen > 0 && r.dropped() > 0 && sc.dup == 0 &&
                      sc.lost + tailDropped == r.dropped() && sc.received == r.producerCounter();
    record("overrun accounting, threaded 100 ms stall", pass,
           fmt("overrun_seen=%u dropped=%llu gaps=%llu tail=%llu dup=%llu received=%llu counter=%llu", overrunSeen,
               (unsigned long long)r.dropped(), (unsigned long long)sc.lost, (unsigned long long)tailDropped,
               (unsigned long long)sc.dup, (unsigned long long)sc.received,
               (unsigned long long)r.producerCounter()));
}

void testUnderrun() {
    AlignedBlock mem(SlotRingSet::requiredBytes(64));
    SlotRingSet set;
    set.format(mem.ptr, mem.size, 64);
    SlotWriter w = set.writer(2);
    SlotReader r = set.reader(2);
    float in[10];
    for (int i = 0; i < 10; ++i) in[i] = 100.f + i;
    w.push(in, 10);
    float out[32];
    std::memset(out, 0x7f, sizeof out);
    const uint32_t got = r.pop(out, 32);
    uint32_t bad = 0;
    for (uint32_t i = 0; i < 32; ++i) bad += (out[i] != (i < 10 ? 100.f + i : 0.f));
    const uint32_t f = r.takeFlags();
    const uint32_t got2 = r.pop(out, 4);
    const uint32_t f2 = r.takeFlags();
    const bool pass = got == 10 && bad == 0 && f == kUnderrun && got2 == 0 && f2 == kUnderrun;
    record("underrun: partial pop zero-fills + flags", pass,
           fmt("got=%u wrong=%u flags=%u empty_got=%u flags=%u", got, bad, f, got2, f2));
}

void testIsolation() {
    const uint32_t cap = 1024;
    AlignedBlock mem(SlotRingSet::requiredBytes(cap));
    SlotRingSet set;
    set.format(mem.ptr, mem.size, cap);
    // Many wraps through A alone; B..H must stay untouched.
    SlotWriter w = set.writer(0);
    SlotReader r = set.reader(0);
    Lcg rng(99);
    std::vector<float> blk(cap), out(cap);
    uint32_t k = 0;
    while (k < 200000) {
        const uint32_t n = 1 + rng.next() % cap;
        for (uint32_t j = 0; j < n; ++j) blk[j] = 1.f + static_cast<float>(k + j);
        w.push(blk.data(), n);
        r.pop(out.data(), n);
        k += n;
    }
    uint64_t touched = 0, counters = 0;
    for (uint32_t s = 1; s < kNumSlots; ++s) {
        const float* d = set.slotData(s);
        for (uint32_t j = 0; j < cap; ++j) touched += (d[j] != 0.f);
        SlotReader rs = set.reader(s);
        counters += rs.producerCounter() + rs.readCounter() + rs.sequence() + rs.readAvailable() + rs.takeFlags();
    }
    // Concurrent A and B with different number bases, 2 s each.
    AlignedBlock mem2(SlotRingSet::requiredBytes(4096));
    SlotRingSet set2;
    set2.format(mem2.ptr, mem2.size, 4096);
    LosslessResult ra, rb;
    std::thread tb([&] { rb = runLossless(set2, 1, 4000000.f, 2 * kSampleRate, 21, 22); });
    ra = runLossless(set2, 0, 0.f, 2 * kSampleRate, 11, 12);
    tb.join();
    const bool clean = ra.sc.lost == 0 && ra.sc.dup == 0 && rb.sc.lost == 0 && rb.sc.dup == 0 &&
                       ra.sc.expected == 2 * kSampleRate && rb.sc.expected == 2 * kSampleRate;
    record("slot isolation: A writes never reach B..H", touched == 0 && counters == 0 && clean,
           fmt("B..H nonzero samples=%llu counters=%llu | concurrent A lost=%llu dup=%llu, B lost=%llu dup=%llu",
               (unsigned long long)touched, (unsigned long long)counters, (unsigned long long)ra.sc.lost,
               (unsigned long long)ra.sc.dup, (unsigned long long)rb.sc.lost, (unsigned long long)rb.sc.dup));
}

#ifdef _WIN32
void testSharedMapping() {
    const uint32_t cap = 4096;
    const size_t bytes = SlotRingSet::requiredBytes(cap);
    wchar_t name[96];
    swprintf(name, 96, L"Local\\expose_slot_ring_test_%lu", GetCurrentProcessId());
    SharedMemoryRegion send, ret;
    bool existed = true;
    const bool c = send.create(name, bytes, &existed);
    const bool o = ret.open(name, bytes);
    SlotRingSet a, b;
    const bool fa = c && a.format(send.data(), send.size(), cap);
    const bool fb = o && b.attach(ret.data(), ret.size());
    bool pass = c && o && !existed && fa && fb && send.data() != ret.data();
    std::string detail = fmt("create=%d open=%d existed=%d format=%d attach=%d distinct_views=%d", c, o, existed,
                             fa, fb, send.data() != ret.data());
    if (pass) {
        // Producer on view 1, consumer on view 2, slot H.
        LosslessResult res;
        SlotWriter w = a.writer(7);
        SlotReader r = b.reader(7);
        std::thread prod([&] {
            Lcg rng(31);
            std::vector<float> blk(kMaxBlock);
            uint32_t k = 0;
            const uint32_t total = 2 * kSampleRate;
            while (k < total) {
                uint32_t n = 1 + rng.next() % kMaxBlock;
                if (n > total - k) n = total - k;
                for (uint32_t j = 0; j < n; ++j) blk[j] = static_cast<float>(k + j);
                while (w.writeAvailable() < n) std::this_thread::yield();
                w.push(blk.data(), n);
                k += n;
            }
        });
        Lcg rng(32);
        std::vector<float> buf(kMaxBlock);
        const auto deadline = Clock::now() + std::chrono::seconds(60);
        while (res.sc.expected < 2 * kSampleRate && Clock::now() < deadline) {
            const uint32_t got = r.pop(buf.data(), 1 + rng.next() % kMaxBlock);
            for (uint32_t j = 0; j < got; ++j) res.sc.see(buf[j]);
            if (got == 0) std::this_thread::yield();
        }
        prod.join();
        pass = res.sc.expected == 2 * kSampleRate && res.sc.lost == 0 && res.sc.dup == 0;
        detail += fmt(" | 2s via mapping slot H: expected=%llu lost=%llu dup=%llu",
                      (unsigned long long)res.sc.expected, (unsigned long long)res.sc.lost,
                      (unsigned long long)res.sc.dup);
    }
    record("shared mapping: format on view 1, attach on view 2", pass, detail);
}
#endif

int runTrace(uint64_t seed, uint32_t steps, uint32_t cap) {
    if (!isValidCapacity(cap)) return 2;
    AlignedBlock mem(SlotRingSet::requiredBytes(cap));
    SlotRingSet set;
    set.format(mem.ptr, mem.size, cap);
    SlotWriter w = set.writer(0);
    SlotReader r = set.reader(0);
    Lcg rng(seed);
    uint64_t offered = 0;
    std::vector<float> blk(kMaxBlock), out(kMaxBlock);
    for (uint32_t i = 0; i < steps; ++i) {
        const uint32_t op = rng.next() % 4;
        uint32_t n = 1 + rng.next() % kMaxBlock;
        uint32_t ret = 0;
        long long total = 0;
        char tag;
        if (op < 2) {
            for (uint32_t j = 0; j < n; ++j) blk[j] = static_cast<float>(offered + j);
            ret = w.push(blk.data(), n) ? 1u : 0u;
            offered += n;
            tag = 'P';
        } else if (op == 2) {
            ret = r.pop(out.data(), n);
            for (uint32_t j = 0; j < ret; ++j) total += static_cast<long long>(out[j]);
            tag = 'R';
        } else {
            ret = r.takeFlags();
            n = 0;
            tag = 'F';
        }
        std::printf("%u %c %u %u %llu %llu %llu %llu %lld\n", i, tag, n, ret,
                    (unsigned long long)r.producerCounter(), (unsigned long long)r.readCounter(),
                    (unsigned long long)r.sequence(), (unsigned long long)r.dropped(), total);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--trace") == 0) {
        const uint64_t seed = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 12345;
        const uint32_t steps = argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 10)) : 8000;
        const uint32_t cap = argc > 4 ? static_cast<uint32_t>(std::strtoul(argv[4], nullptr, 10)) : 2048;
        return runTrace(seed, steps, cap);
    }
#ifdef EXPOSE_RING_MUTANT
    std::printf("MUTANT BUILD %d\n", EXPOSE_RING_MUTANT);
#endif
    testLossless();
    testOverrunDeterministic();
    testOverrunThreaded();
    testUnderrun();
    testIsolation();
#ifdef _WIN32
    testSharedMapping();
#endif
    int passed = 0;
    std::printf("%-48s | %-4s | %s\n", "check", "res", "numbers");
    for (const Row& r : g_rows) {
        passed += r.pass;
        std::printf("%-48s | %-4s | %s\n", r.name.c_str(), r.pass ? "PASS" : "FAIL", r.detail.c_str());
    }
    std::printf("TOTAL %d/%d\n", passed, static_cast<int>(g_rows.size()));
    return passed == static_cast<int>(g_rows.size()) ? 0 : 1;
}
