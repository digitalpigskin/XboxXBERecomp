// The game in assets: its files, or a disc image (.iso or .xiso) with this executable's xbe on it. The xbe must be the one
// this executable was recompiled from; another release's would run its own data under this code.
// One implementation serves both platforms: all path and byte work goes through std::filesystem and
// std::ifstream, and kernel::Disc streams the image (pread/overlapped reads per entry), so a 2 GB .iso is
// never loaded whole -- only the xbe entry (a few MB) is read for the SHA-1 check. The only platform
// branch left is the modal prompt at the end, which has no portable form.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <SDL3/SDL.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/crypto.h"
#include "kernel/disc.h"

extern const char kImageSha1[];      // the xbe recompiled into this executable, written by CMake
extern const uint32_t kImageTitleId;  // its certificate's title ID, from the game's config (0 unknown)

namespace app {

namespace {

namespace fs = std::filesystem;

// Case folding for file names, on purpose rather than by accident: Windows compares paths
// case-insensitively and Linux does not, so an extracted game whose files landed as
// DEFAULT.XBE, Data/ or an .ISO image must be found the same way on both. The game disc's own
// file names are ASCII, so ASCII folding is the whole job.
std::string Fold(std::string s) {
    for (char& c : s) c = char(std::tolower(uint8_t(c)));
    return s;
}

bool FoldEqual(std::string_view a, std::string_view b) { return Fold(std::string(a)) == Fold(std::string(b)); }

// kGame's strings are wchar_t: UTF-16 on Windows, UTF-32 on Linux. They only ever reach the
// log and the terminal on Linux, so convert them to UTF-8 at that boundary; app.h's
// signatures stay exactly as they are.
std::string WideToUtf8(const wchar_t* wide) {
    if (!wide) return {};
    std::wstring in(wide);
    std::string out;
    for (size_t i = 0; i < in.size(); i++) {
        char32_t c = char32_t(in[i]);
        if constexpr (sizeof(wchar_t) == 2) {
            // UTF-16: join a surrogate pair, replace a lone surrogate.
            uint32_t unit = uint32_t(uint16_t(in[i]));
            if (unit >= 0xD800 && unit <= 0xDBFF && i + 1 < in.size()) {
                uint32_t lo = uint32_t(uint16_t(in[i + 1]));
                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                    c = char32_t(0x10000 + ((unit - 0xD800) << 10) + (lo - 0xDC00));
                    i++;
                } else {
                    c = 0xFFFD;
                }
            } else if (unit >= 0xD800 && unit <= 0xDFFF) {
                c = 0xFFFD;
            }
        }
        if (c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) c = 0xFFFD;
        if (c < 0x80) {
            out += char(c);
        } else if (c < 0x800) {
            out += char(0xC0 | (c >> 6));
            out += char(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            out += char(0xE0 | (c >> 12));
            out += char(0x80 | ((c >> 6) & 0x3F));
            out += char(0x80 | (c & 0x3F));
        } else {
            out += char(0xF0 | (c >> 18));
            out += char(0x80 | ((c >> 12) & 0x3F));
            out += char(0x80 | ((c >> 6) & 0x3F));
            out += char(0x80 | (c & 0x3F));
        }
    }
    return out;
}

// assets beside the exe or in any folder above it (the build output)
fs::path FindAssets() {
    auto dir = ExeDir();
    for (int i = 0; i < 6; i++) {
        std::error_code ec;
        if (fs::is_directory(dir / "assets", ec)) return dir / "assets";
        // On a case-sensitive file system the folder may be spelled Assets or ASSETS; on
        // Windows the check above has already matched it whatever its case.
        for (const auto& e : fs::directory_iterator(dir, ec))
            if (e.is_directory(ec) && FoldEqual(Utf8(e.path().filename()), "assets")) return e.path();
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
    }
    return {};
}

// this executable's xbe among the extracted files, whatever case its name landed in
fs::path FindXbe(const fs::path& assets) {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(assets, ec))
        if (e.is_regular_file(ec) && FoldEqual(Utf8(e.path().filename()), IMAGE_XBE)) return e.path();
    return {};
}

std::string Sha1(const std::vector<uint8_t>& data) {
    alignas(8) uint8_t ctx[128];
    uint8_t digest[20];
    crypto::ShaInit(ctx);
    crypto::ShaUpdate(ctx, data.data(), data.size());
    crypto::ShaFinal(ctx, digest);
    std::string hex;
    for (uint8_t b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

// R13: an XBE is a few MB (this title's is under 8); a wrong or multi-GB file in its place is
// refused by size before anything is read or hashed
constexpr uintmax_t kMaxHostXbe = 256ull << 20;

bool ReadHostFile(const fs::path& path, std::vector<uint8_t>& out) {
    std::error_code ec;
    uintmax_t size = fs::file_size(path, ec);
    if (ec) return false;
    if (size > kMaxHostXbe) {
        LOGE("game: %s is %llu bytes, over the %llu-byte limit for an XBE; ignoring it", Utf8(path).c_str(),
             (unsigned long long)size, (unsigned long long)kMaxHostXbe);
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(size_t(size));
    if (size && !f.read(reinterpret_cast<char*>(out.data()), std::streamsize(size))) {
        out.clear();
        return false;
    }
    return true;
}

// Host artefacts that may sit beside (or inside) an assets folder but are never game data:
// log and crash folders, the shader cache, the hard-disk image folder, settings and the boot
// splash. A folder is only a usable extracted game copy when, besides the XBE, it holds at
// least one real game data file; the XBE alone (plus any disc image or host file) is the
// normal state of a development tree, because the build needs assets/<xbe> there, and mounting
// such a folder as D: leaves every game data open to fail, which the title reports as a dirty
// or damaged disc.
bool IsHostArtefactDir(const fs::path& part) {
    std::string name = Fold(Utf8(part.filename()));
    return name == "logs" || name == "log" || name == "shadercache" || name == "shader_cache" ||
           name == "hdd" || name == "crashdumps" || name == "settings";
}

// a disc image by its name: .iso, or .xiso, the name the trimmed-image tools give theirs
bool IsDiscImageName(const fs::path& path) {
    const std::string ext = Fold(Utf8(path.extension()));
    return ext == ".iso" || ext == ".xiso";
}

bool IsHostArtefactFile(const fs::path& path) {
    std::string name = Fold(Utf8(path.filename()));
    std::string ext = Fold(Utf8(path.extension()));
    if (ext == ".log" || ext == ".dmp") return true;
    if (kGame.settings && name == Fold(std::string(kGame.settings))) return true;
    if (name == "settings.toml") return true;
    std::string stem = Fold(Utf8(path.stem()));
    if (stem == "splash") return true;
    if (kGame.splash && stem == Fold(WideToUtf8(kGame.splash))) return true;
    return false;
}

// Real game data files in an extracted folder, counted recursively: every regular file that
// is not the XBE, not a disc image and not a host artefact (above). This is a count of what
// is actually on disk, never a list of names this particular game is expected to have.
uint64_t CountGameFiles(const fs::path& assets) {
    uint64_t count = 0;
    std::error_code ec;
    fs::recursive_directory_iterator it(assets, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        const fs::directory_entry& e = *it;
        std::error_code ec2;
        if (e.is_directory(ec2)) {
            if (IsHostArtefactDir(e.path())) it.disable_recursion_pending();
            continue;
        }
        if (!e.is_regular_file(ec2)) continue;
        // Belt and braces for artefact folders the iterator was already inside. Folders only: the
        // file's own name is not a folder, so a data file named "log" or "settings" still counts.
        bool in_artefact = false;
        for (const auto& part : e.path().lexically_relative(assets).parent_path())
            if (IsHostArtefactDir(part)) in_artefact = true;
        if (in_artefact || IsHostArtefactFile(e.path())) continue;
        if (FoldEqual(Utf8(e.path().filename()), IMAGE_XBE)) continue;
        if (IsDiscImageName(e.path())) continue;
        count++;
    }
    // the count is advisory, but a walk cut short by an I/O error undercounts; say so
    if (ec) LOGW("game: counting files in %s stopped early (%s)", Utf8(assets).c_str(), ec.message().c_str());
    return count;
}

// Files held by a disc image, counted from its own directory tree (folders are not files).
uint64_t CountDiscFiles(const kernel::Disc::Entry* entry) {
    if (!entry) return 0;
    if (!entry->dir) return 1;
    uint64_t count = 0;
    for (const auto& child : entry->children) count += CountDiscFiles(&child);
    return count;
}


// The two prompts below are the only platform-specific code in this file: a modal box is a
// Win32 window on Windows. On Linux there is no window -- or even an SDL video subsystem --
// yet at the point main() calls FindGame, so the Linux branch initialises SDL video itself
// (main's later SDL_Init simply raises the refcount) and asks with SDL's message box; the
// log and stderr copy stays either way, which is where a headless start surfaces it.
void ShowMissingGame() {
#if defined(_WIN32)
    MessageBoxW(nullptr, kGame.missing, kGame.short_title, MB_ICONERROR);
#else
    std::string title = WideToUtf8(kGame.short_title), text = WideToUtf8(kGame.missing);
    LOGE("game: %s", text.c_str());
    std::fprintf(stderr, "%s: %s\n", title.c_str(), text.c_str());
    if (SDL_InitSubSystem(SDL_INIT_VIDEO))
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, title.c_str(), text.c_str(), nullptr);
#endif
}

// true: start the different release anyway. Both boxes default to No (MB_DEFBUTTON2 on
// Windows, the escape/return-key button here), and when no box can be shown at all the
// Linux path keeps that safe answer rather than silently starting a release this build
// was not recompiled from.
bool ConfirmDifferentRelease(const fs::path& name) {
#if defined(_WIN32)
    std::wstring text = name.filename().wstring() +
                        L" is a different release of the game than this build was made from, and will most likely "
                        L"crash.\n\nStart it anyway?";
    return MessageBoxW(nullptr, text.c_str(), kGame.short_title, MB_ICONWARNING | MB_YESNO | MB_DEFBUTTON2) == IDYES;
#else
    std::string title = WideToUtf8(kGame.short_title);
    std::string text = Utf8(name.filename()) +
                       " is a different release of the game than this build was made from, and will most likely "
                       "crash.\n\nStart it anyway?";
    if (SDL_InitSubSystem(SDL_INIT_VIDEO)) {
        const SDL_MessageBoxButtonData buttons[] = {
            {SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT | SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT, 0, "No"},
            {0, 1, "Yes"}};
        const SDL_MessageBoxData data{SDL_MESSAGEBOX_WARNING, nullptr, title.c_str(), text.c_str(),
                                      int(std::size(buttons)), buttons, nullptr};
        int button = 0;
        if (SDL_ShowMessageBox(&data, &button)) return button == 1;
    }
    LOGE("game: %s Not starting it (no message box available: %s)", text.c_str(), SDL_GetError());
    std::fprintf(stderr, "%s: %s\n", title.c_str(), text.c_str());
    return false;
#endif
}

}  // namespace

std::string Sha1Hex(const std::vector<uint8_t>& data) { return Sha1(data); }

namespace {

// What one place holds: a folder (its xbe and the disc images in it), a disc image, or an xbe (its folder).
// Nothing is mounted or asked here; FindGame and ProbeGame decide what to do with it.
struct Search {
    GameMatch match = GameMatch::None;
    fs::path name;                       // the folder or image the match came from
    GameFiles files;
    std::unique_ptr<kernel::Disc> disc;  // the image to mount as D:, null for an extracted folder
    uint64_t incomplete_files = 0;       // Incomplete: the game data files the folder holds besides its xbe
    std::string problem, fix;            // None (and Other): what was found instead, and what to do
};

void Note(Search& s, std::string problem, std::string fix) {
    if (s.problem.empty()) s.problem = std::move(problem), s.fix = std::move(fix);
}

// A file's first bytes, for telling archives and other image containers from an Xbox disc image
std::string Sniff(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    char b[16] = {};
    if (!f.read(b, sizeof b) && f.gcount() == 0) return {};
    return std::string(b, size_t(f.gcount()));
}

struct Container { const char* magic; size_t size; const char* name; bool archive; };
constexpr Container kContainers[] = {
    {"PK\x03\x04", 4, "a .zip archive", true},       {"7z\xBC\xAF\x27\x1C", 6, "a .7z archive", true},
    {"Rar!\x1A\x07", 6, "a .rar archive", true},     {"\x1F\x8B", 2, "a .gz archive", true},
    {"\xFD" "7zXZ", 5, "an .xz archive", true},       {"CISO", 4, "a compressed .cso image", false},
    {"MComprHD", 8, "a .chd image", false},             {"WBFS", 4, "a .wbfs image", false},
};

// The certificate in an xbe: its title ID, title name and region flags
struct Certificate { uint32_t title_id = 0; std::string name; uint32_t region = 0; bool ok = false; };
Certificate ReadCertificate(const std::vector<uint8_t>& x) {
    Certificate c;
    auto u32 = [&](size_t at) {
        uint32_t v = 0;
        if (at + 4 <= x.size()) std::memcpy(&v, x.data() + at, 4);
        return v;
    };
    if (x.size() < 0x180 || std::memcmp(x.data(), "XBEH", 4) != 0) return c;
    const uint32_t base = u32(0x104), cert = u32(0x118);
    if (cert < base || size_t(cert - base) + 0xB0 > x.size()) return c;
    const size_t at = cert - base;
    c.title_id = u32(at + 0x8);
    for (size_t i = 0; i < 40; i++) {  // UTF-16LE, ASCII in practice
        const uint16_t ch = uint16_t(x[at + 0xC + i * 2] | (x[at + 0xD + i * 2] << 8));
        if (!ch) break;
        c.name += ch < 0x80 ? char(ch) : '?';
    }
    c.region = u32(at + 0xA0);
    c.ok = true;
    return c;
}

std::string RegionWords(uint32_t r) {
    std::string out;
    auto add = [&](const char* w) { out += out.empty() ? w : std::string(" and ") + w; };
    if (r & 1) add("North America");
    if (r & 2) add("Japan");
    if (r & 4) add("Europe and elsewhere");
    return out.empty() ? "another region" : out;
}

Search SearchFor(const fs::path& where, int depth = 0) {
    Search out;
    std::error_code ec;
    fs::path folder;
    std::vector<fs::path> isos;
    std::vector<fs::path> subfolders;  // looked into when this folder holds nothing (a parent of the game)
    if (fs::is_directory(where, ec)) {
        folder = where;
        for (auto& e : fs::directory_iterator(where, ec)) {
            if (IsDiscImageName(e.path()) && e.is_regular_file(ec)) isos.push_back(e.path());
            else if (e.is_directory(ec) && !e.is_symlink(ec)) subfolders.push_back(e.path());
        }
        std::sort(isos.begin(), isos.end());
        std::sort(subfolders.begin(), subfolders.end());
        if (ec) Note(out, "This folder can't be read (" + ec.message() + ").",
                      "Check its permissions, or choose another folder.");
    } else if (fs::is_regular_file(where, ec)) {
        if (Fold(Utf8(where.extension())) == ".xbe") {
            folder = where.parent_path();
        } else {
            // any other file is tried as a disc image (.iso, .xiso, .img, a renamed file...), unless it's plainly not one
            if (!std::ifstream(where, std::ios::binary)) {
                Note(out, "This file can't be read (permission denied or in use).",
                     "Check its permissions, or copy it to a folder of your own.");
                return out;
            }
            const std::string head = Sniff(where);
            for (const Container& k : kContainers)
                if (head.size() >= k.size && std::memcmp(head.data(), k.magic, k.size) == 0) {
                    Note(out, std::string("This is ") + k.name + ", not a disc image.",
                         k.archive ? "Extract it first, then choose the .iso inside."
                                   : "Convert it to a plain .iso first, then choose that.");
                    return out;
                }
            isos.push_back(where);
        }
    } else {
        Note(out, "Nothing is there now.", "If it's on a drive that isn't connected, connect it; otherwise choose the game again.");
        return out;
    }

    // The first copy with this xbe wins, a complete extracted folder before any image; an incomplete
    // extracted folder (the XBE and nothing else game-shaped) loses to a disc image carrying the right
    // XBE, because mounting it would leave the title with no data files. Another release is kept to offer.
    Search other, incomplete;
    auto consider = [&](const fs::path& name, const fs::path& dir, std::vector<uint8_t> xbe,
                        std::unique_ptr<kernel::Disc> disc, bool defer_match) {
        std::string sha = Sha1(xbe);
        bool match = sha == kImageSha1;
        LOGR("Game: %s in %s, sha1 %s%s", IMAGE_XBE, Utf8(name).c_str(), sha.c_str(), match ? "" : ", another release");
        if (match && defer_match) {
            incomplete.match = GameMatch::Incomplete;
            incomplete.name = name;
            incomplete.files = {dir, std::move(xbe)};
            return false;
        }
        if (match) {
            if (incomplete.match == GameMatch::Incomplete)
                LOGR("game: %s is incomplete: it holds %llu game data file(s) besides %s (disc images and host files not counted), so disc image %s is being used instead",
                     Utf8(incomplete.name).c_str(), (unsigned long long)incomplete.incomplete_files, IMAGE_XBE,
                     Utf8(name).c_str());
            out.match = GameMatch::This;
            out.name = name;
            out.files = {dir, std::move(xbe)};
            out.disc = std::move(disc);
            return true;
        }
        const Certificate cert = ReadCertificate(xbe);
        if (cert.ok && kImageTitleId && cert.title_id != kImageTitleId) {
            // another title altogether: nothing to offer, only to say what it is
            LOGR("game: %s is title %08X (%s), not %08X", Utf8(name).c_str(), cert.title_id, cert.name.c_str(), kImageTitleId);
            Note(out, "This is a different game" + (cert.name.empty() ? std::string() : " (" + cert.name + ")") + ".",
                 "Choose your copy of this game instead.");
            return false;
        }
        if (other.match == GameMatch::None) {
            other.match = GameMatch::Other;
            other.name = name;
            other.files = {dir, std::move(xbe)};
            other.disc = std::move(disc);
            if (cert.ok) other.problem = "for " + RegionWords(cert.region);
            other.fix = "This build was made from one release; another release may not run. Play anyway, or choose that release.";
        }
        return false;
    };

    std::vector<uint8_t> xbe;
    fs::path host_xbe = folder.empty() ? fs::path{} : FindXbe(folder);
    if (!host_xbe.empty()) {
        uint64_t files = CountGameFiles(folder);
        incomplete.incomplete_files = files;
        if (ReadHostFile(host_xbe, xbe) && consider(folder, folder, std::move(xbe), nullptr, files == 0)) return out;
    }
    for (const fs::path& iso : isos) {
        auto disc = std::make_unique<kernel::Disc>();
        std::string error;
        if (!disc->Open(iso, error)) {
            LOGW("game: %s: %s", Utf8(iso).c_str(), error.c_str());
            if (error == "cannot open the file")
                Note(out, "This file can't be read (permission denied or in use).",
                     "Check its permissions, or copy it to a folder of your own.");
            else
                Note(out, "This isn't an original Xbox disc image.",
                     "Choose the game's disc image (.iso), or the folder of an extracted copy.");
            continue;
        }
        LOGR("game: %s holds %llu file(s)", Utf8(iso).c_str(),
             (unsigned long long)CountDiscFiles(disc->Find(std::vector<std::string>{})));
        if (!disc->Load(IMAGE_XBE, xbe)) {
            LOGW("game: %s has no %s", Utf8(iso).c_str(), IMAGE_XBE);
            Note(out, std::string("This disc image has no ") + IMAGE_XBE + ".", "Choose the game's own disc image.");
            continue;
        }
        if (consider(iso, iso.parent_path(), std::move(xbe), std::move(disc), false)) return out;
    }
    if (incomplete.match == GameMatch::Incomplete) return incomplete;
    if (other.match == GameMatch::Other) return other;
    // a folder that holds the game one level down (the folder an archive was extracted into, say)
    if (depth == 0 && host_xbe.empty() && isos.empty()) {
        for (const fs::path& sub : subfolders) {
            Search inner = SearchFor(sub, 1);
            if (inner.match != GameMatch::None) return inner;
            if (out.problem.empty() && !inner.problem.empty()) out.problem = inner.problem, out.fix = inner.fix;
        }
        if (out.problem.empty() && !folder.empty())
            Note(out, "There's no disc image or default.xbe in this folder.",
                 "Choose the disc image itself (.iso), or the folder holding the extracted game.");
    }
    return out;
}

}  // namespace

std::filesystem::path PathFromUtf8(const std::string& utf8) {
    return fs::path(std::u8string(utf8.begin(), utf8.end()));
}

std::string Utf8(const std::filesystem::path& path) {
    std::u8string u = path.u8string();
    return std::string(u.begin(), u.end());
}

std::filesystem::path AssetsDir() { return FindAssets(); }

GameProbe ProbeGame(const std::filesystem::path& where) {
    Search found = SearchFor(where);
    GameProbe probe{found.match, found.name};
    switch (found.match) {
    case GameMatch::This: probe.what = found.disc ? "disc image" : "extracted game folder"; break;
    case GameMatch::Incomplete: probe.what = "game folder without its data files"; break;
    case GameMatch::Other: probe.what = "a different release of the game"; break;
    case GameMatch::None: probe.what = found.problem.empty() ? "no game found here" : found.problem; break;
    }
    if (found.match != GameMatch::This) probe.fix = found.fix;
    if (found.match == GameMatch::Other && !found.problem.empty()) probe.what += ", " + found.problem;
    return probe;
}

bool FindGame(GameFiles& game) {
    // the command line's --game, else the game the launcher chose, else the assets folder beside the executable
    std::vector<fs::path> places;
    if (std::string arg = GameArgument(); !arg.empty()) places.push_back(PathFromUtf8(arg));
    else if (!Get().game.empty()) places.push_back(PathFromUtf8(Get().game));
    if (fs::path assets = FindAssets(); !assets.empty()) places.push_back(assets);

    Search fallback;  // the first incomplete folder or other release, offered when nothing matches
    for (const fs::path& place : places) {
        Search found = SearchFor(place);
        if (found.match == GameMatch::None && place != places.back())
            LOGW("game: nothing usable at %s, looking further", Utf8(place).c_str());
        if (found.match == GameMatch::This) {
            game = std::move(found.files);
            kernel::MountDisc(std::move(found.disc));
            return true;
        }
        if (found.match == GameMatch::Incomplete && fallback.match != GameMatch::Incomplete) fallback = std::move(found);
        else if (found.match == GameMatch::Other && fallback.match == GameMatch::None) fallback = std::move(found);
    }

    if (fallback.match == GameMatch::Incomplete) {
        LOGR("game: using incomplete extracted folder %s anyway: it holds %llu game data file(s) besides %s (disc images and host files not counted) and no disc image with this %s was found",
             Utf8(fallback.name).c_str(), (unsigned long long)fallback.incomplete_files, IMAGE_XBE, IMAGE_XBE);
        LOGR("game: the game's data files are missing from %s, so the title will report a disc error (dirty or damaged disc)",
             Utf8(fallback.name).c_str());
        LOGR("game: fix: run python3 tools/xiso_extract.py extract <image> assets, or put the .iso in assets/ and leave it there");
        game = std::move(fallback.files);
        kernel::MountDisc(nullptr);
        return true;
    }
    if (fallback.match == GameMatch::None) {
        ShowMissingGame();
        return false;
    }
    if (!ConfirmDifferentRelease(fallback.name)) return false;
    game = std::move(fallback.files);
    kernel::MountDisc(std::move(fallback.disc));
    return true;
}

}  // namespace app
