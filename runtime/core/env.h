#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
extern "C" char** environ;
#endif

namespace xbe {

// getenv for paths that run per draw or per call. Many diagnostics read their switch on every
// draw, and the C runtime's getenv is slow on every platform: the UCRT's takes the CRT environment
// lock and compares every name with locale-aware case folding (on Windows that lock, contended
// between the render thread and the guest thread, was about half of both threads' time), and
// glibc's scans the whole environment with a string compare per entry (on Linux, with a 220-entry
// environment, that scan was about 40% of both threads' time on the field). This reads the
// environment once, on first use: a change to it after that is not seen. A title sets its own
// defaults during static initialisation (NCAA's XBE_VK_ZLESS_AS_LEQUAL), so don't call this at
// namespace scope: a read there could take the snapshot before the title's default is in it. Use
// std::getenv there. Names are case-insensitive on Windows, as there, and exact elsewhere.
inline const char* Getenv(const char* name) {
#ifdef _WIN32
    constexpr bool kFold = true;
#else
    constexpr bool kFold = false;
#endif
    struct Snapshot {
        std::vector<std::string> owned;  // "NAME=value", NAME upper-cased on Windows
        std::unordered_map<std::string_view, const char*> values;
    };
    static const Snapshot env = [] {
        Snapshot s;
#ifdef _WIN32
        (void)std::getenv("PATH");  // makes the UCRT build its narrow environment
        char** list = _environ;
#else
        char** list = environ;
#endif
        for (char** e = list; e && *e; ++e) {
            const char* eq = std::strchr(*e + 1, '=');  // Windows: skip "=C:=..." drive entries
            if (**e == '=' || !eq) continue;
            std::string entry(*e);
            if (kFold)
                for (size_t i = 0; i < size_t(eq - *e); ++i)
                    if (entry[i] >= 'a' && entry[i] <= 'z') entry[i] = char(entry[i] - 'a' + 'A');
            s.owned.push_back(std::move(entry));
        }
        for (const std::string& entry : s.owned) {
            const size_t eq = entry.find('=');
            s.values.emplace(std::string_view(entry.data(), eq), entry.c_str() + eq + 1);  // first wins, as getenv
        }
        return s;
    }();
    // Most callers pass a string literal and call per draw, and most switches are unset: a small
    // per-thread cache keyed by the name's address answers those without hashing. It keeps its own
    // copy of the name and confirms a hit by comparing it, so a reused buffer that now holds
    // another name is looked up again. Absent names are cached too.
    struct Hit { const char* ptr = nullptr; const char* value = nullptr; char name[48] = {}; };
    static thread_local Hit cache[64];
    Hit& slot = cache[(reinterpret_cast<uintptr_t>(name) >> 3) & 63];
    if (slot.ptr == name && std::strcmp(slot.name, name) == 0) return slot.value;
    char key[128];
    size_t n = 0;
    for (; name[n] && n < sizeof(key); ++n)
        key[n] = (kFold && name[n] >= 'a' && name[n] <= 'z') ? char(name[n] - 'a' + 'A') : name[n];
    if (name[n]) return std::getenv(name);  // longer than any name the runtime uses
    const auto it = env.values.find(std::string_view(key, n));
    const char* value = it == env.values.end() ? nullptr : it->second;
    if (n < sizeof(slot.name)) {
        slot.ptr = name; slot.value = value;
        std::memcpy(slot.name, name, n + 1);
    }
    return value;
}

}  // namespace xbe

// XBE_GETENV("NAME"): xbe::Getenv read once per call site into a function-local static, so a switch
// checked on every draw costs one load. Getenv's snapshot is fixed after its first use anyway, so the
// answer is the same; like Getenv, don't use it at namespace scope (see above). NAME must be a literal.
#define XBE_GETENV(name) ([]() -> const char* { static const char* const xbe_env_value = ::xbe::Getenv(name); return xbe_env_value; }())
