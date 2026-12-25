// Texture packs (texture_pack.h): the dump that names a title's textures and the pack that replaces them.
#include "gpu/texture_pack.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>

#include "app/app.h"
#include "core/host_path.h"
#include "core/log.h"
#include "gpu/shaders.h"

#define STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STBI_ONLY_PNG
#define STBI_NO_STDIO_WARNINGS
#include "stb_image.h"
#define STBIW_WINDOWS_UTF8
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include "stb_image_write.h"

namespace gpu::texture_pack {
namespace fs = std::filesystem;

namespace {

std::mutex g_lock;

fs::path PackDir() { return app::ExeDir() / "textures"; }
fs::path DumpDir() { return PackDir() / "dump"; }

const char* FormatTag(uint32_t f) {
    switch (f) {
        case 0x02: return "a1r5g5b5";
        case 0x03: return "x1r5g5b5";
        case 0x04: return "a4r4g4b4";
        case 0x05: return "r5g6b5";
        case 0x06: return "a8r8g8b8";
        case 0x07: return "x8r8g8b8";
        case 0x0B: return "p8";
        case 0x0C: return "dxt1";
        case 0x0E: return "dxt3";
        case 0x0F: return "dxt5";
        default: return "tex";
    }
}

// the pack's files by hash: the 16 hex digits before ".png", whatever comes before them
std::unordered_map<uint64_t, fs::path> g_index;
bool g_indexed = false;
std::unordered_map<uint64_t, std::shared_ptr<const Image>> g_loaded;
std::unordered_set<uint64_t> g_failed;

void IndexPack() {
    g_indexed = true;
    g_index.clear();
    std::error_code ec;
    if (!fs::is_directory(PackDir(), ec)) {
        LOGI("texture pack: no %s folder", host_path::Utf8(PackDir()).c_str());
        return;
    }
    for (fs::recursive_directory_iterator it(PackDir(), ec), end; !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec) && it->path().filename() == "dump") {
            it.disable_recursion_pending();  // the dump is what the title has, not what replaces it
            continue;
        }
        const fs::path& p = it->path();
        std::string ext = host_path::Utf8(p.extension());
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        std::string stem = host_path::Utf8(p.stem());
        if (ext != ".png" || stem.size() < 16) continue;
        uint64_t h = 0;
        bool hex = true;
        for (char c : stem.substr(stem.size() - 16)) {
            int v = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
            if (v < 0) { hex = false; break; }
            h = h << 4 | uint64_t(v);
        }
        if (hex) g_index[h] = p;
    }
    LOGI("texture pack: %zu replacement image(s) in %s", g_index.size(), host_path::Utf8(PackDir()).c_str());
}

// a box-filtered half of a BGRA8 level (an odd edge repeats its last texel)
std::vector<uint8_t> Half(const std::vector<uint8_t>& src, uint32_t w, uint32_t h, uint32_t& ow, uint32_t& oh) {
    ow = std::max(1u, w / 2);
    oh = std::max(1u, h / 2);
    std::vector<uint8_t> out(size_t(ow) * oh * 4);
    for (uint32_t y = 0; y < oh; y++)
        for (uint32_t x = 0; x < ow; x++) {
            uint32_t x0 = std::min(w - 1, x * 2), x1 = std::min(w - 1, x * 2 + 1);
            uint32_t y0 = std::min(h - 1, y * 2), y1 = std::min(h - 1, y * 2 + 1);
            for (int c = 0; c < 4; c++) {
                uint32_t s = src[(size_t(y0) * w + x0) * 4 + c] + src[(size_t(y0) * w + x1) * 4 + c] +
                             src[(size_t(y1) * w + x0) * 4 + c] + src[(size_t(y1) * w + x1) * 4 + c];
                out[(size_t(y) * ow + x) * 4 + c] = uint8_t((s + 2) / 4);
            }
        }
    return out;
}

std::shared_ptr<const Image> Load(const fs::path& p, bool mipped) {
    int w = 0, h = 0, n = 0;
    FILE* f = nullptr;
#if defined(_WIN32)
    f = _wfopen(p.c_str(), L"rb");
#else
    f = std::fopen(p.c_str(), "rb");
#endif
    if (!f) return nullptr;
    stbi_uc* rgba = stbi_load_from_file(f, &w, &h, &n, 4);
    std::fclose(f);
    if (!rgba) {
        LOGW("texture pack: %s is not a PNG this reader takes (%s)", host_path::Utf8(p).c_str(), stbi_failure_reason());
        return nullptr;
    }
    auto img = std::make_shared<Image>();
    img->width = uint32_t(w);
    img->height = uint32_t(h);
    std::vector<uint8_t> level(size_t(w) * h * 4);
    for (size_t i = 0; i < size_t(w) * h; i++) {  // RGBA to the renderer's BGRA
        level[i * 4 + 0] = rgba[i * 4 + 2];
        level[i * 4 + 1] = rgba[i * 4 + 1];
        level[i * 4 + 2] = rgba[i * 4 + 0];
        level[i * 4 + 3] = rgba[i * 4 + 3];
    }
    stbi_image_free(rgba);
    img->levels.push_back(std::move(level));
    for (uint32_t lw = img->width, lh = img->height; mipped && (lw > 1 || lh > 1);) {
        uint32_t ow, oh;
        img->levels.push_back(Half(img->levels.back(), lw, lh, ow, oh));
        lw = ow;
        lh = oh;
    }
    return img;
}

// DXT1/3/5 level 0 to straight BGRA8
void Color565(uint16_t c, uint8_t* o) {
    o[2] = uint8_t((c >> 11 & 31) * 255 / 31);
    o[1] = uint8_t((c >> 5 & 63) * 255 / 63);
    o[0] = uint8_t((c & 31) * 255 / 31);
    o[3] = 255;
}
void DecodeDxt(const TextureDesc& d, const uint8_t* src, std::vector<uint8_t>& out) {
    const uint32_t w = d.width, h = d.height, bw = (w + 3) / 4, bh = (h + 3) / 4;
    const bool dxt1 = d.format == 0x0C;
    const uint32_t blockBytes = dxt1 ? 8 : 16;
    out.assign(size_t(w) * h * 4, 0);
    for (uint32_t by = 0; by < bh; by++)
        for (uint32_t bx = 0; bx < bw; bx++) {
            const uint8_t* b = src + (size_t(by) * bw + bx) * blockBytes;
            const uint8_t* cb = dxt1 ? b : b + 8;
            uint16_t c0, c1;
            std::memcpy(&c0, cb, 2);
            std::memcpy(&c1, cb + 2, 2);
            uint8_t pal[4][4];
            Color565(c0, pal[0]);
            Color565(c1, pal[1]);
            if (c0 > c1 || !dxt1) {
                for (int c = 0; c < 3; c++) {
                    pal[2][c] = uint8_t((2 * pal[0][c] + pal[1][c]) / 3);
                    pal[3][c] = uint8_t((pal[0][c] + 2 * pal[1][c]) / 3);
                }
                pal[2][3] = pal[3][3] = 255;
            } else {
                for (int c = 0; c < 3; c++) pal[2][c] = uint8_t((pal[0][c] + pal[1][c]) / 2);
                pal[2][3] = 255;
                pal[3][0] = pal[3][1] = pal[3][2] = pal[3][3] = 0;
            }
            uint32_t idx;
            std::memcpy(&idx, cb + 4, 4);
            uint8_t alpha[16];
            if (d.format == 0x0E) {  // DXT3: 4 bits a texel
                for (int i = 0; i < 16; i++) alpha[i] = uint8_t((b[i / 2] >> (i % 2 * 4) & 15) * 17);
            } else if (d.format == 0x0F) {  // DXT5: two endpoints and 3-bit indices
                uint8_t a[8] = {b[0], b[1]};
                if (a[0] > a[1])
                    for (int i = 1; i < 7; i++) a[i + 1] = uint8_t(((7 - i) * a[0] + i * a[1]) / 7);
                else {
                    for (int i = 1; i < 5; i++) a[i + 1] = uint8_t(((5 - i) * a[0] + i * a[1]) / 5);
                    a[6] = 0;
                    a[7] = 255;
                }
                uint64_t bits = 0;
                for (int i = 0; i < 6; i++) bits |= uint64_t(b[2 + i]) << (8 * i);
                for (int i = 0; i < 16; i++) alpha[i] = a[bits >> (3 * i) & 7];
            }
            for (uint32_t py = 0; py < 4; py++)
                for (uint32_t px = 0; px < 4; px++) {
                    uint32_t x = bx * 4 + px, y = by * 4 + py;
                    if (x >= w || y >= h) continue;
                    int i = int(py * 4 + px);
                    uint8_t* o = &out[(size_t(y) * w + x) * 4];
                    std::memcpy(o, pal[idx >> (2 * i) & 3], 4);
                    if (!dxt1) o[3] = alpha[i];
                }
        }
}

struct Seen {
    uint64_t hash = 0;
    std::chrono::steady_clock::time_point at{};
    bool dynamic = false;
};
std::unordered_map<uint32_t, Seen> g_seen;  // by address, for the dump
std::unordered_set<uint64_t> g_dumped;
uint32_t g_dumpCount = 0;

}  // namespace

bool Eligible(const TextureDesc& d) {
    switch (d.format) {
        case 0x02: case 0x03: case 0x04: case 0x05: case 0x06: case 0x07: case 0x0B: case 0x0C: case 0x0E: case 0x0F:
            return !d.linear && !d.cube && d.depth <= 1 && d.width >= 4 && d.height >= 4;
        default:
            return false;
    }
}

uint64_t ContentHash(const TextureDesc& d, const uint8_t* guest, const uint32_t* palette) {
    const uint32_t shape[4] = {d.format, d.width, d.height, d.levels > 1 ? 1u : 0u};
    uint64_t h = HashBulk(shape, sizeof shape);
    h = HashBulk(guest, LevelSize(d, 0), h);
    if (palette) h = HashBulk(palette, 256 * sizeof(uint32_t), h);
    return h;
}

uint32_t Generation() {
    static std::atomic<uint32_t> gen{0};
    static std::atomic<bool> last{false};
    // a relaxed load each bind; the lock and the bump only when the setting has changed
    const bool on = app::Get().texture_pack;
    if (on != last.load(std::memory_order_relaxed) && on != last.exchange(on)) {
        std::lock_guard<std::mutex> lock(g_lock);
        g_indexed = false;  // a pack turned on again is read again, so files added since are found
        g_loaded.clear();
        g_failed.clear();
        gen++;
        LOGI("texture pack: %s", on ? "on" : "off");
    }
    return gen.load();
}

std::shared_ptr<const Image> Find(uint64_t hash, bool mipped) {
    if (!app::Get().texture_pack) return nullptr;
    std::lock_guard<std::mutex> lock(g_lock);
    if (!g_indexed) IndexPack();
    auto it = g_index.find(hash);
    if (it == g_index.end() || g_failed.count(hash)) return nullptr;
    if (auto l = g_loaded.find(hash); l != g_loaded.end()) return l->second;
    auto img = Load(it->second, mipped);
    if (!img) {
        g_failed.insert(hash);
        return nullptr;
    }
    LOG_FIRST(64, "texture pack: %s replaces %016llX (%ux%u, %zu level(s))", host_path::Utf8(it->second.filename()).c_str(),
              (unsigned long long)hash, img->width, img->height, img->levels.size());
    g_loaded[hash] = img;
    return img;
}

void Dump(uint64_t hash, uint32_t address, const TextureDesc& d, const uint8_t* guest, const uint32_t* palette) {
    if (!app::Get().texture_dump) return;
    std::lock_guard<std::mutex> lock(g_lock);
    // a texture the title rewrites within half a second (a render target, a video, a scrolling surface)
    // would fill the folder with one file a frame: its address is left out from then on
    const auto now = std::chrono::steady_clock::now();
    Seen& s = g_seen[address];
    if (s.hash && s.hash != hash && now - s.at < std::chrono::milliseconds(500)) s.dynamic = true;
    s.hash = hash;
    s.at = now;
    if (s.dynamic || g_dumped.count(hash)) return;
    g_dumped.insert(hash);
    std::vector<uint8_t> bgra;
    if (d.format == 0x0C || d.format == 0x0E || d.format == 0x0F) {
        DecodeDxt(d, guest, bgra);
    } else {
        uint32_t pitch = 0;
        DecodeLevel(d, 0, 0, guest, palette, bgra, pitch);
    }
    if (bgra.size() < size_t(d.width) * d.height * 4) return;
    std::vector<uint8_t> rgba(size_t(d.width) * d.height * 4);
    for (size_t i = 0; i < size_t(d.width) * d.height; i++) {
        rgba[i * 4 + 0] = bgra[i * 4 + 2];
        rgba[i * 4 + 1] = bgra[i * 4 + 1];
        rgba[i * 4 + 2] = bgra[i * 4 + 0];
        rgba[i * 4 + 3] = bgra[i * 4 + 3];
    }
    std::error_code ec;
    fs::create_directories(DumpDir(), ec);
    char name[96];
    std::snprintf(name, sizeof name, "%s_%ux%u_%016llX.png", FormatTag(d.format), d.width, d.height, (unsigned long long)hash);
    const fs::path p = DumpDir() / name;
    if (fs::exists(p, ec)) return;
    if (!stbi_write_png(host_path::Utf8(p).c_str(), int(d.width), int(d.height), 4, rgba.data(), int(d.width) * 4)) {
        LOGW("texture dump: could not write %s", host_path::Utf8(p).c_str());
        return;
    }
    if (++g_dumpCount % 100 == 1) LOGI("texture dump: %u written to %s", g_dumpCount, host_path::Utf8(DumpDir()).c_str());
}

}  // namespace gpu::texture_pack
