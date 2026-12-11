#pragma once
#include <cstdlib>

#ifdef _WIN32
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
#endif

namespace xbe {

#ifdef _WIN32
// getenv for paths that run per draw or per call. The UCRT's getenv takes the CRT environment
// lock and compares every name with locale-aware case folding on each call. Many diagnostics
// read their switch on every draw, so on Windows that lock (contended between the render thread
// and the guest thread) was about half of both threads' time. This reads the environment once,
// on first use: a change to it after that is not seen. A title sets its own defaults during static
// initialisation (NCAA's XBE_VK_ZLESS_AS_LEQUAL), so don't call this at namespace scope: a read
// there could take the snapshot before the title's default is in it. Use std::getenv there.
inline const char* Getenv(const char* name) {
    struct Snapshot {
        std::vector<std::string> owned;  // "NAME=value" with NAME upper-cased
        std::unordered_map<std::string_view, const char*> values;
    };
    static const Snapshot env = [] {
        Snapshot s;
        (void)std::getenv("PATH");  // makes the UCRT build its narrow environment
        for (char** e = _environ; e && *e; ++e) {
            const char* eq = std::strchr(*e + 1, '=');  // skip "=C:=..." drive entries
            if (**e == '=' || !eq) continue;
            std::string entry(*e);
            for (size_t i = 0; i < size_t(eq - *e); ++i)
                if (entry[i] >= 'a' && entry[i] <= 'z') entry[i] = char(entry[i] - 'a' + 'A');
            s.owned.push_back(std::move(entry));
        }
        for (const std::string& entry : s.owned) {
            const size_t eq = entry.find('=');
            s.values.emplace(std::string_view(entry.data(), eq), entry.c_str() + eq + 1);
        }
        return s;
    }();
    char key[128];
    size_t n = 0;
    for (; name[n] && n < sizeof(key); ++n)
        key[n] = (name[n] >= 'a' && name[n] <= 'z') ? char(name[n] - 'a' + 'A') : name[n];
    if (name[n]) return std::getenv(name);  // longer than any name the runtime uses
    const auto it = env.values.find(std::string_view(key, n));
    return it == env.values.end() ? nullptr : it->second;
}
#else
inline const char* Getenv(const char* name) { return std::getenv(name); }
#endif

}  // namespace xbe
