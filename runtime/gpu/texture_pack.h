#pragma once
// Texture packs: replacement images for a title's textures, and the dump that names them.
//
// A texture is named by a hash of what it holds (level 0's bytes, its format and size, and the palette a P8
// texture looks up), never by its address, so a name stays the same across runs, saves and machines.
//   settings.toml texture_dump = true: each colour texture the title draws is written once, as
//       textures/dump/<name>.png beside the executable (straight RGBA, its first level).
//   settings.toml texture_pack = true: a textures/<name>.png (any size, a multiple of nothing) is drawn in
//       its place, with a mip chain of its own when the title's texture has mips.
// Both are off by default. Only 2D colour textures the title samples with normalized coordinates take part:
// A1R5G5B5, X1R5G5B5, A4R4G4B4, R5G6B5, A8R8G8B8, X8R8G8B8, P8 and DXT1/3/5, swizzled or compressed.
// Linear (render-target style) textures and luminance or alpha formats are left to the title.
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu/texture.h"

namespace gpu::texture_pack {

struct Image {
    uint32_t width = 0, height = 0;
    std::vector<std::vector<uint8_t>> levels;  // BGRA8, level 0 first, each halved down to 1x1 when mipped
};

// true when the texture is one a pack may replace or a dump may write
bool Eligible(const TextureDesc& d);

// The name hash of a texture's contents. palette: the 256 colours of a P8 texture, else null.
uint64_t ContentHash(const TextureDesc& d, const uint8_t* guest, const uint32_t* palette);

// The pack's image for a hash, loaded on first use and kept; null when the pack is off or has none.
// mipped: the title's texture has mips, so the image gets a full chain.
std::shared_ptr<const Image> Find(uint64_t hash, bool mipped);

// With texture_dump on, writes the texture once under its hash. address: where the title keeps it, to leave
// out textures the title rewrites every few frames (render targets, animated surfaces).
void Dump(uint64_t hash, uint32_t address, const TextureDesc& d, const uint8_t* guest, const uint32_t* palette);

// Bumped when texture_pack changes, so a renderer uploads every texture again
uint32_t Generation();

}  // namespace gpu::texture_pack
