#pragma once

#include <cstdint>
#include <cstdio>
#include <cstddef>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace magatama {

static inline int mgtm_fseek64(std::FILE* fp, int64_t offset, int origin) {
#ifdef _WIN32
    return _fseeki64(fp, offset, origin);
#else
    return fseeko(fp, static_cast<off_t>(offset), origin);
#endif
}

static inline int64_t mgtm_ftell64(std::FILE* fp) {
#ifdef _WIN32
    return static_cast<int64_t>(_ftelli64(fp));
#else
    return static_cast<int64_t>(ftello(fp));
#endif
}

// Unified read-only OS file mapping with sequential prefetch hints:
// - Windows: CreateFileMappingA + MapViewOfFile (64 KiB aligned) + PrefetchVirtualMemory
// - Linux/POSIX: mmap(PROT_READ, MAP_SHARED | MAP_POPULATE) + madvise(MADV_WILLNEED | MADV_SEQUENTIAL)
class MappedFile {
public:
    MappedFile() = default;
    ~MappedFile() { close(); }

    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    MappedFile(MappedFile&& other) noexcept { move_from(other); }
    MappedFile& operator=(MappedFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(other);
        }
        return *this;
    }

    bool open_slice(const char* path, uint64_t offset, uint64_t length, bool prefetch = true) {
        close();
        if (!path || length == 0) return false;

#ifdef _WIN32
        HANDLE hFile = CreateFileA(
            path, GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
        );
        if (hFile == INVALID_HANDLE_VALUE) return false;

        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(hFile, &fsz) || fsz.QuadPart < 0 ||
            offset > static_cast<uint64_t>(fsz.QuadPart) ||
            length > static_cast<uint64_t>(fsz.QuadPart) - offset) {
            CloseHandle(hFile);
            return false;
        }

        HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hMap) {
            CloseHandle(hFile);
            return false;
        }

        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const uint64_t gran = si.dwAllocationGranularity ? static_cast<uint64_t>(si.dwAllocationGranularity) : 65536ULL;
        const uint64_t map_off = (offset / gran) * gran;
        const uint64_t delta = offset - map_off;
        const SIZE_T map_len = static_cast<SIZE_T>(delta + length);

        void* base = MapViewOfFile(
            hMap, FILE_MAP_READ,
            static_cast<DWORD>(map_off >> 32),
            static_cast<DWORD>(map_off & 0xFFFFFFFFULL),
            map_len
        );
        if (!base) {
            CloseHandle(hMap);
            CloseHandle(hFile);
            return false;
        }

        file_handle_ = hFile;
        map_handle_ = hMap;
        map_base_ = static_cast<uint8_t*>(base);
        map_size_ = static_cast<size_t>(map_len);
        view_ptr_ = map_base_ + delta;
        view_size_ = static_cast<size_t>(length);

        if (prefetch) {
            struct Win32MemRange { void* VirtualAddress; SIZE_T NumberOfBytes; };
            using PFN_PrefetchVirtualMemory = BOOL (WINAPI*)(HANDLE, ULONG_PTR, Win32MemRange*, ULONG);
            if (auto pfn = reinterpret_cast<PFN_PrefetchVirtualMemory>(
                    GetProcAddress(GetModuleHandleA("kernel32.dll"), "PrefetchVirtualMemory"))) {
                Win32MemRange rng{ const_cast<uint8_t*>(view_ptr_), static_cast<SIZE_T>(view_size_) };
                pfn(GetCurrentProcess(), 1, &rng, 0);
            }
        }
        return true;
#else
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;

        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0 ||
            offset > static_cast<uint64_t>(st.st_size) ||
            length > static_cast<uint64_t>(st.st_size) - offset) {
            ::close(fd);
            return false;
        }

        long pg = ::sysconf(_SC_PAGESIZE);
        const uint64_t gran = (pg > 0) ? static_cast<uint64_t>(pg) : 4096ULL;
        const uint64_t map_off = (offset / gran) * gran;
        const uint64_t delta = offset - map_off;
        const size_t map_len = static_cast<size_t>(delta + length);

        int flags = MAP_SHARED;
#ifdef MAP_POPULATE
        if (prefetch) flags |= MAP_POPULATE;
#endif
        void* base = ::mmap(nullptr, map_len, PROT_READ, flags, fd, static_cast<off_t>(map_off));
        if (base == MAP_FAILED) {
            // Retry without MAP_POPULATE in case kernel/fs rejects populate flag
            base = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, static_cast<off_t>(map_off));
            if (base == MAP_FAILED) {
                ::close(fd);
                return false;
            }
        }

        if (prefetch) {
#ifdef MADV_SEQUENTIAL
            ::madvise(base, map_len, MADV_SEQUENTIAL);
#endif
#ifdef MADV_WILLNEED
            ::madvise(base, map_len, MADV_WILLNEED);
#endif
        }

        fd_ = fd;
        map_base_ = static_cast<uint8_t*>(base);
        map_size_ = map_len;
        view_ptr_ = map_base_ + delta;
        view_size_ = static_cast<size_t>(length);
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (map_base_) { UnmapViewOfFile(map_base_); map_base_ = nullptr; }
        if (map_handle_) { CloseHandle(map_handle_); map_handle_ = nullptr; }
        if (file_handle_) { CloseHandle(file_handle_); file_handle_ = nullptr; }
#else
        if (map_base_) { ::munmap(map_base_, map_size_); map_base_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        map_size_ = 0;
        view_ptr_ = nullptr;
        view_size_ = 0;
    }

    const uint8_t* data() const { return view_ptr_; }
    size_t size() const { return view_size_; }
    bool is_open() const { return view_ptr_ != nullptr; }

private:
    void move_from(MappedFile& o) noexcept {
#ifdef _WIN32
        file_handle_ = o.file_handle_; o.file_handle_ = nullptr;
        map_handle_ = o.map_handle_; o.map_handle_ = nullptr;
#else
        fd_ = o.fd_; o.fd_ = -1;
#endif
        map_base_ = o.map_base_; o.map_base_ = nullptr;
        map_size_ = o.map_size_; o.map_size_ = 0;
        view_ptr_ = o.view_ptr_; o.view_ptr_ = nullptr;
        view_size_ = o.view_size_; o.view_size_ = 0;
    }

#ifdef _WIN32
    HANDLE file_handle_ = nullptr;
    HANDLE map_handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    uint8_t* map_base_ = nullptr;
    size_t map_size_ = 0;
    const uint8_t* view_ptr_ = nullptr;
    size_t view_size_ = 0;
};

} // namespace magatama
