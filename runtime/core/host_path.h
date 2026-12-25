#pragma once
#include <cstdio>
#include <filesystem>
#include <string>

// Host paths outside std::filesystem. On Windows path::string() is the ANSI code page: a path beyond ASCII comes
// out as bytes nothing else here reads as UTF-8, and one the code page cannot spell throws.
namespace host_path {

inline std::string Utf8(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(u.begin(), u.end());
}

inline std::FILE* Open(const std::filesystem::path& p, const char* mode) {
#if defined(_WIN32)
    return _wfopen(p.c_str(), std::wstring(mode, mode + std::char_traits<char>::length(mode)).c_str());
#else
    return std::fopen(p.c_str(), mode);
#endif
}

}  // namespace host_path
