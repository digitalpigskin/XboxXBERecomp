// the log's opening lines: what the game runs on and with which settings
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cstdio>
#include <windows.h>
#include <intrin.h>
#else
#include <cpuid.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <thread>
#endif

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"

// sha256 of a file, for the log header (identifies the exact host binary)
static std::string Sha256File(const char* path) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
    FILE* f = std::fopen(path, "rb");
    if (!f) return "?";
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    uint8_t block[64];
    size_t n = 0, i = 0;
    uint64_t total = 0;
    bool done = false;
    while (!done) {
        n = std::fread(block, 1, 64, f);
        total += n;
        if (n < 64) {
            block[n++] = 0x80;
            if (n > 56) { while (n < 64) block[n++] = 0; }
            while (n < 56) block[n++] = 0;
            const uint64_t bits = total * 8;
            for (int b = 0; b < 8; ++b) block[56 + b] = uint8_t(bits >> (56 - 8 * b));
            done = true;
        }
        uint32_t w[64];
        for (i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[i*4]) << 24) | (uint32_t(block[i*4+1]) << 16) |
                   (uint32_t(block[i*4+2]) << 8) | uint32_t(block[i*4+3]);
        for (i = 16; i < 64; ++i) {
            const uint32_t s0 = (w[i-15] >> 7 | w[i-15] << 25) ^ (w[i-15] >> 18 | w[i-15] << 14) ^ (w[i-15] >> 3);
            const uint32_t s1 = (w[i-2] >> 17 | w[i-2] << 15) ^ (w[i-2] >> 19 | w[i-2] << 13) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0],b=h[1],c=h[2],d=h[3],e=h[4],ff=h[5],g=h[6],hh=h[7];
        for (i = 0; i < 64; ++i) {
            const uint32_t S1 = (e >> 6 | e << 26) ^ (e >> 11 | e << 21) ^ (e >> 25 | e << 7);
            const uint32_t ch = (e & ff) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = (a >> 2 | a << 30) ^ (a >> 13 | a << 19) ^ (a >> 22 | a << 10);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = ff; ff = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=ff; h[6]+=g; h[7]+=hh;
    }
    std::fclose(f);
    char out[65];
    for (i = 0; i < 8; ++i) std::snprintf(out + i * 8, 9, "%08x", h[i]);
    return std::string(out, 64);
}


#if defined(_WIN32)
#pragma comment(lib, "advapi32.lib")
#endif

namespace app {

namespace {

#if defined(_WIN32)

std::string RegString(HKEY key, const char* name) {
    char text[256] = {};
    DWORD size = sizeof(text) - 1;
    if (RegQueryValueExA(key, name, nullptr, nullptr, reinterpret_cast<LPBYTE>(text), &size) != ERROR_SUCCESS) return {};
    return text;
}

std::string OsVersion() {
    HKEY key = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", 0, KEY_READ | KEY_WOW64_64KEY,
                      &key) != ERROR_SUCCESS)
        return "unknown";
    std::string name = RegString(key, "ProductName"), display = RegString(key, "DisplayVersion"),
                build = RegString(key, "CurrentBuildNumber");
    DWORD ubr = 0, size = sizeof(ubr);
    RegQueryValueExA(key, "UBR", nullptr, nullptr, reinterpret_cast<LPBYTE>(&ubr), &size);
    RegCloseKey(key);
    // Windows 11 still names itself Windows 10 here, its build number tells
    if (auto ten = name.find("Windows 10"); ten != std::string::npos && std::atoi(build.c_str()) >= 22000)
        name.replace(ten, 10, "Windows 11");
    if (!display.empty()) name += " " + display;
    if (!build.empty()) name += " (build " + build + "." + std::to_string(ubr) + ")";
    using WineVersion = const char*(__cdecl*)();
    if (auto wine = reinterpret_cast<WineVersion>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version"))))
        name += std::string(" on Wine ") + wine();
    return name;
}

std::string CpuName() {
    int r[4] = {};
    __cpuid(r, int(0x80000000));
    if (uint32_t(r[0]) < 0x80000004) return "unknown";
    char brand[49] = {};
    for (int i = 0; i < 3; i++) {
        __cpuid(r, int(0x80000002 + i));
        std::memcpy(brand + i * 16, r, 16);
    }
    std::string s = brand;
    s.erase(0, s.find_first_not_of(' '));
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

#else

// The distribution's own name for itself (PRETTY_NAME in /etc/os-release), with the
// running kernel behind it: the counterpart of the Windows product name and build.
std::string OsVersion() {
    utsname u{};
    if (uname(&u) != 0) return "Linux (uname failed)";
    std::string pretty;
    std::ifstream f("/etc/os-release");
    for (std::string line; std::getline(f, line);) {
        if (line.rfind("PRETTY_NAME=", 0) != 0) continue;
        std::string v = line.substr(12);
        if (v.size() >= 2 && (v.front() == '"' || v.front() == '\'') && v.back() == v.front()) {
            char quote = v.front();
            v = v.substr(1, v.size() - 2);
            if (quote == '"') {  // os-release double quoting backslash-escapes the next char
                std::string un;
                for (size_t i = 0; i < v.size(); i++) {
                    if (v[i] == '\\' && i + 1 < v.size()) i++;
                    un += v[i];
                }
                v = un;
            }
        }
        pretty = v;
        break;
    }
    std::string out = pretty.empty() ? std::string(u.sysname) + " " + u.release : pretty;
    out += " (kernel ";
    out += u.release;
    out += ' ';
    out += u.machine;
    out += ')';
    return out;
}

// The same CPUID brand leaves the Windows path reads (0x80000002..4), through
// <cpuid.h>'s __get_cpuid instead of MSVC's __cpuid intrinsic.
std::string CpuName() {
    if (__get_cpuid_max(0x80000000, nullptr) < 0x80000004) return "unknown";
    char brand[49] = {};
    for (unsigned i = 0; i < 3; i++) {
        unsigned int r[4] = {};
        if (!__get_cpuid(0x80000002 + i, &r[0], &r[1], &r[2], &r[3])) return "unknown";
        std::memcpy(brand + i * 16, r, 16);
    }
    std::string s = brand;
    size_t first = s.find_first_not_of(' ');
    if (first == std::string::npos) return "unknown";
    s.erase(0, first);
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

// This process's own executable, resolved the way ExeDir resolves it in main_sdl.cpp.
std::string ExePath() {
    char self[4096] = {};
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) return {};
    return {self, size_t(n)};
}

// Windows enumerates a GPU line per display adapter; Linux has no equivalent list to
// read before the renderer starts (the Vulkan backend logs its "Vulkan adapter: ..."
// line when it picks a device), so the honest fact here is the display server this
// session is running on, named by the environment every compositor sets.
std::string DisplayStack() {
    if (const char* w = std::getenv("WAYLAND_DISPLAY"); w && w[0])
        return std::string("Wayland (WAYLAND_DISPLAY=") + w + ")";
    if (const char* x = std::getenv("DISPLAY"); x && x[0]) return std::string("X11 (DISPLAY=") + x + ")";
    return "no display server in the environment (neither WAYLAND_DISPLAY nor DISPLAY is set)";
}

#endif

}  // namespace

void LogSystem() {
    std::time_t now = std::time(nullptr);
    char date[32] = {};
    std::strftime(date, sizeof(date), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
    LOGR("%ls (%s), %s", kGame.title, IMAGE_XBE, date);
#if defined(_WIN32)
    LOGR("Path: %ls", ExeDir().c_str());
#else
    LOGR("Path: %s", ExeDir().string().c_str());
    std::string exe = ExePath();
    if (exe.empty()) {
        
LOGR("Exe: /proc/self/exe could not be read");
    } else {
        std::error_code ec;
        uintmax_t size = std::filesystem::file_size(exe, ec);
        if (ec) LOGR("Exe: %s", exe.c_str());
        else LOGR("Exe: %s (%llu bytes) sha256 %s", exe.c_str(), (unsigned long long)size,
                  Sha256File(exe.c_str()).c_str());
    }
#endif
    LOGR("OS: %s", OsVersion().c_str());
#if defined(_WIN32)
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    LOGR("CPU: %s (%lu threads)", CpuName().c_str(), si.dwNumberOfProcessors);
    MEMORYSTATUSEX mem{sizeof(mem)};
    GlobalMemoryStatusEx(&mem);
    LOGR("RAM: %.1f GB", mem.ullTotalPhys / 1073741824.0);
    // one line per adapter, each monitor reports its own
    std::vector<std::string> seen;
    for (DWORD i = 0;; i++) {
        DISPLAY_DEVICEA dd{sizeof(dd)};
        if (!EnumDisplayDevicesA(nullptr, i, &dd, 0)) break;
        if (std::find(seen.begin(), seen.end(), dd.DeviceString) != seen.end()) continue;
        seen.emplace_back(dd.DeviceString);
        LOGR("GPU %zu: %s%s", seen.size(), dd.DeviceString, (dd.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE) ? " (primary)" : "");
    }
#else
    unsigned threads = std::thread::hardware_concurrency();
    if (threads) LOGR("CPU: %s (%u threads)", CpuName().c_str(), threads);
    else LOGR("CPU: %s (thread count unavailable)", CpuName().c_str());
    long pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && page_size > 0)
        LOGR("RAM: %.1f GB", double(uint64_t(pages) * uint64_t(page_size)) / 1073741824.0);
    else
        LOGR("RAM: unknown (sysconf reported no physical memory)");
    LOGR("Display: %s", DisplayStack().c_str());
#endif
    Mode desk = Desktop();
    LOGR("Desktop: %ux%u", desk.width, desk.height);
    LogSettings();
}

uint64_t ThreadCpuNs() {
#if defined(_WIN32)
    // GetThreadTimes counts in scheduler ticks (15.625 ms by default), too coarse for one frame. The thread's
    // cycle count is exact; it counts TSC ticks, turned into ns by the TSC rate measured once against the
    // performance counter (the first call sleeps 20 ms for it; diagnostics only).
    static const double ns_per_cycle = [] {
        LARGE_INTEGER f, q0, q1;
        QueryPerformanceFrequency(&f);
        QueryPerformanceCounter(&q0);
        const uint64_t t0 = __rdtsc();
        Sleep(20);
        QueryPerformanceCounter(&q1);
        const uint64_t t1 = __rdtsc();
        return t1 > t0 ? double(q1.QuadPart - q0.QuadPart) * 1e9 / double(f.QuadPart) / double(t1 - t0) : 0.0;
    }();
    ULONG64 cycles = 0;
    if (!QueryThreadCycleTime(GetCurrentThread(), &cycles)) return 0;
    return uint64_t(double(cycles) * ns_per_cycle);
#else
    timespec ts{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec);
#endif
}

}  // namespace app
