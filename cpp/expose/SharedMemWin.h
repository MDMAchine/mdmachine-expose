// SharedMemWin.h -- EXPOSE v1, slice 5.
//
// Minimal RAII wrapper over a named, pagefile-backed Windows file mapping
// (CreateFileMappingW / OpenFileMappingW / MapViewOfFile), sized for a
// SlotRingSet. MapViewOfFile returns views on allocation-granularity
// boundaries (64 KiB), so the 64-byte alignment SlotRingSet needs holds.
// Setup calls only; never call these from the audio thread.

#pragma once

#ifdef _WIN32

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstddef>
#include <cstdint>

namespace expose {

class SharedMemoryRegion {
public:
    SharedMemoryRegion() = default;
    ~SharedMemoryRegion() { close(); }
    SharedMemoryRegion(const SharedMemoryRegion&) = delete;
    SharedMemoryRegion& operator=(const SharedMemoryRegion&) = delete;

    // Creates (or opens, if it already exists) a mapping of at least `bytes`.
    // alreadyExisted tells the caller whether to format() or attach().
    bool create(const wchar_t* name, size_t bytes, bool* alreadyExisted = nullptr) {
        close();
        const uint64_t sz = static_cast<uint64_t>(bytes);
        mapping_ = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                      static_cast<DWORD>(sz >> 32), static_cast<DWORD>(sz & 0xFFFFFFFFu), name);
        if (!mapping_) return false;
        if (alreadyExisted) *alreadyExisted = (GetLastError() == ERROR_ALREADY_EXISTS);
        return mapView(bytes);
    }

    // Opens an existing mapping by name.
    bool open(const wchar_t* name, size_t bytes) {
        close();
        mapping_ = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name);
        if (!mapping_) return false;
        return mapView(bytes);
    }

    void close() {
        if (view_) UnmapViewOfFile(view_);
        if (mapping_) CloseHandle(mapping_);
        view_ = nullptr;
        mapping_ = nullptr;
        size_ = 0;
    }

    void* data() const { return view_; }
    size_t size() const { return size_; }

private:
    bool mapView(size_t bytes) {
        view_ = MapViewOfFile(mapping_, FILE_MAP_ALL_ACCESS, 0, 0, bytes);
        if (!view_) {
            close();
            return false;
        }
        size_ = bytes;
        return true;
    }

    HANDLE mapping_ = nullptr;
    void* view_ = nullptr;
    size_t size_ = 0;
};

}  // namespace expose

#endif  // _WIN32
