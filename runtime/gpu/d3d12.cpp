// The title's Direct3D 8 calls drawn with Direct3D 12
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>

#include <imgui.h>

#include "app/imgui_frame.h"
#include <backends/imgui_impl_dx12.h>

#include "app/app.h"
#include "app/platform.h"  // app::HostAspect, for the full-width frame factor
#include "core/diag.h"
#include "core/env.h"
#include "core/host_path.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/ext.h"
#include "gpu/shaders.h"
#include "gpu/taau.h"
#include "gpu/texture.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kStaleFrames = 8;  // frames a target may go unused and still be read back
constexpr uint64_t kUploadSize = 64ull << 20;
// a draw starting with less than this left in the frame's ring waits for the GPU and starts the ring over
constexpr uint64_t kUploadReserve = 8ull << 20;
constexpr uint32_t kSrvCount = 3 * 32768;
constexpr uint32_t kSamplerCount = 2048;
constexpr uint32_t kRtvCount = 1024;
constexpr uint32_t kDsvCount = 256;
constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;

// perf diagnostic: where a frame's time goes, logged once a second with diag::Perf
using PerfClock = std::chrono::steady_clock;
double PerfMs(PerfClock::time_point t) {
    return std::chrono::duration<double, std::milli>(PerfClock::now() - t).count();
}
struct Perf {
    // milliseconds
    double draw = 0;
    double assemble = 0;
    double bind = 0;
    double sig = 0;
    double texup = 0;
    double compile = 0;
    double clear = 0;
    double copy = 0;
    double present = 0;
    double wait = 0;
    double swap = 0;
    double sync = 0;
    // of draw: targets, shader/pso lookup, constants, views/samplers, geometry upload + draw call
    double tgt = 0;
    double pso = 0;
    double consts = 0;
    double views = 0;
    double geom = 0;
    // counts and bytes
    uint64_t draws = 0;
    uint64_t verts = 0;
    uint64_t upload = 0;
    uint64_t overflow = 0;
    uint64_t sigs = 0;
    uint64_t sig_bytes = 0;
    uint64_t texups = 0;
    uint64_t texup_bytes = 0;
    uint64_t newtex = 0;
    uint64_t targets = 0;
    uint64_t rtups = 0;
    uint64_t shrinks = 0;
    uint64_t syncs = 0;
    uint64_t psos = 0;
    uint64_t shaders = 0;
    uint64_t raw = 0;
    uint64_t lates = 0;
};
Perf g_perf;
struct PerfScope {
    double& acc;
    PerfClock::time_point t = PerfClock::now();
    ~PerfScope() { acc += PerfMs(t); }
};

// F3 captures only with diag::CaptureDir set
bool CaptureOn() {
    if (diag::CaptureDir().empty()) LOG_FIRST(1, "capture: set XBE_CAPTURE_DIR");
    return !diag::CaptureDir().empty();
}

// XBE_CAPTURE_PROBE: clears and draws one capture probes at most, a placement aligned readback slot each
constexpr uint32_t kProbeSlots = 8192;
constexpr uint32_t kVisQueries = 512;  // occlusion queries for the guest's visibility tests, reused in turn
constexpr uint32_t kProbeSlotBytes = D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;

const char* kBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    float4 c = 0;
    int n = max((int)opts.z, 1);
    float2 px = fwidth(i.uv);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    if (opts.w < 0) {  // the motion view: red right, green down, blue the length
        float2 m = c.rg * -opts.w;
        return float4(saturate(0.5 + m), saturate(length(m) * 2), 1);
    }
    c.rgb *= opts.w;
    if (opts.x > 0) c.rgb = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
)";

// MSAA: a multisampled depth buffer's sample 0, written as depth
const char* kDepthResolveHlsl = R"(
Texture2DMS<float> img : register(t0);
struct O { float4 p : SV_Position; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 uv = float2((id << 1) & 2, id & 2);
    o.p = float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float psmain(O i) : SV_Depth { return img.Load(int2(i.p.xy), 0); }
)";
const char* kDepthHlsl = R"(
Texture2D<float> img : register(t0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float psmain(O i) : SV_Depth { return img.SampleLevel(ps, i.uv, 0); }
)";

// HDR output is FP16 scRGB (linear, BT.709 primaries, 1.0 = 80 nits), not 10 bit PQ with BT.2020 primaries. The game is
// 8 bit sRGB in BT.709: into scRGB it is decoded and multiplied, where PQ adds a primaries matrix and an encode, two more
// places for hues or tones to slip. And DWM takes scRGB to any display: one Windows runs in SDR shows its 0 to 1 and
// clips the rest (Microsoft, "Use DirectX with Advanced Color on high/standard dynamic range displays"), so the window
// dragged onto an SDR display shows a sane picture until the swap chain follows it, where a PQ swap chain is meant for
// HDR displays only. The cost, 8 bytes a pixel against 4, is one write a pixel a frame.
constexpr DXGI_FORMAT kHdrFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
constexpr DXGI_COLOR_SPACE_TYPE kHdrSpace = DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709;
constexpr float kScrgbNits = 80;  // scRGB 1.0

// HDR output's pass (DrawHdr): the SDR composite, the frame through the title's gamma ramp with the overlay and the HUD
// drawn over it, exactly what the SDR swap chain shows, into scRGB.
// - Decoded with a 2.2 power, as an SDR display shows those 8 bit values: the sRGB curve's straight toe puts the darkest
//   steps several times higher (code 10: 0.0030 against 0.0008) and greys the blacks. On a display Windows runs in SDR
//   (tone.y 0) the sRGB curve instead, so DWM's encode back to SDR gives the SDR picture unchanged.
// - Multiplied by tone.x, which puts SDR white on the paper white. Nothing is expanded or saturated: the picture has the
//   game's own detail and colours, at a chosen brightness.
// - Kept inside the peak when the paper white is past it: the brightest channel rolls off along BT.2390's shoulder,
//   shaped in PQ, and the other two follow it, so a colour keeps its hue. tone.z is where the shoulder starts and roll.x
//   where it ends at the peak, as PQ over the paper white's PQ (tone.w); tone.z of 1 or more is no shoulder.
const char* kHdrHlsl = R"(
cbuffer B : register(b1) { float4 tone; float4 roll; };
Texture2D img : register(t0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
static const float m1 = 0.1593017578125, m2 = 78.84375, c1 = 0.8359375, c2 = 18.8515625, c3 = 18.6875;
float Pq(float nits) {
    float y = pow(nits / 10000, m1);
    return pow((c1 + c2 * y) / (1 + c3 * y), m2);
}
float Nits(float e) {
    float x = pow(e, 1 / m2);
    return 10000 * pow(max(x - c1, 0) / (c2 - c3 * x), 1 / m1);
}
float4 psmain(O i) : SV_Target {
    float3 c = img.Load(int3(i.p.xy, 0)).rgb;
    float3 l = tone.y > 0 ? pow(c, 2.2) : (c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4));
    l *= tone.x;
    if (tone.z < 1) {
        float m = max(l.r, max(l.g, l.b));
        float e = Pq(m * 80) / tone.w;
        if (e > tone.z) {
            float t = (e - tone.z) / (1 - tone.z), t2 = t * t, t3 = t2 * t;
            e = (2 * t3 - 3 * t2 + 1) * tone.z + (t3 - 2 * t2 + t) * (1 - tone.z) + (3 * t2 - 2 * t3) * roll.x;
            l *= Nits(e * tone.w) / (m * 80);
        }
    }
    return float4(l, 1);
}
)";

// SMPTE ST 2084, nits to PQ's 0 to 1 signal: kHdrHlsl's Pq
float Pq(float nits) {
    constexpr float m1 = 2610.0f / 16384, m2 = 2523.0f / 4096 * 128;
    constexpr float c1 = 3424.0f / 4096, c2 = 2413.0f / 4096 * 32, c3 = 2392.0f / 4096 * 32;
    float y = std::pow(nits / 10000, m1);
    return std::pow((c1 + c2 * y) / (1 + c3 * y), m2);
}

// the colour space DXGI reports for a display Windows runs in HDR
bool IsPq(DXGI_COLOR_SPACE_TYPE c) {
    return c == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020 || c == DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020;
}

const char* SpaceName(DXGI_COLOR_SPACE_TYPE c) {
    switch (c) {
        case DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709: return "sRGB, SDR";
        case DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: return "PQ BT.2020, HDR";
        case DXGI_COLOR_SPACE_RGB_STUDIO_G2084_NONE_P2020: return "PQ BT.2020 studio range, HDR";
        default: return "other";
    }
}

const char* const kHdrModeNames[] = {"off", "auto", "on"};  // app::HdrMode's order, as the settings file has them

// the output showing the monitor, from any of the factory's adapters; null when none does
ComPtr<IDXGIOutput> FindOutput(IDXGIFactory1* f, HMONITOR monitor) {
    ComPtr<IDXGIAdapter1> a;
    for (UINT i = 0; SUCCEEDED(f->EnumAdapters1(i, a.ReleaseAndGetAddressOf())); i++) {
        ComPtr<IDXGIOutput> o;
        for (UINT k = 0; SUCCEEDED(a->EnumOutputs(k, o.ReleaseAndGetAddressOf())); k++) {
            DXGI_OUTPUT_DESC d;
            if (SUCCEEDED(o->GetDesc(&d)) && d.Monitor == monitor) return o;
        }
    }
    return nullptr;
}

float Bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

void Color(uint32_t argb, float* o) {
    o[0] = ((argb >> 16) & 255) / 255.0f;
    o[1] = ((argb >> 8) & 255) / 255.0f;
    o[2] = (argb & 255) / 255.0f;
    o[3] = (argb >> 24) / 255.0f;
}

// D3DBLEND, the console uses GL values
constexpr uint32_t kBlendDestColor = 0x306;  // D3DBLEND_DESTCOLOR

D3D12_BLEND Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return D3D12_BLEND_ZERO;
        case 1: return D3D12_BLEND_ONE;
        case 0x300: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case 0x301: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case 0x302: return D3D12_BLEND_SRC_ALPHA;
        case 0x303: return D3D12_BLEND_INV_SRC_ALPHA;
        case 0x304: return D3D12_BLEND_DEST_ALPHA;
        case 0x305: return D3D12_BLEND_INV_DEST_ALPHA;
        case kBlendDestColor: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case 0x307: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case 0x308: return D3D12_BLEND_SRC_ALPHA_SAT;
        case 0x8001: case 0x8003: return D3D12_BLEND_BLEND_FACTOR;
        case 0x8002: case 0x8004: return D3D12_BLEND_INV_BLEND_FACTOR;
        default: return D3D12_BLEND_ONE;
    }
}

// D3DBLENDOP, GL values
D3D12_BLEND_OP BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return D3D12_BLEND_OP_SUBTRACT;
        case 0x800B: return D3D12_BLEND_OP_REV_SUBTRACT;
        case 0x8007: return D3D12_BLEND_OP_MIN;
        case 0x8008: return D3D12_BLEND_OP_MAX;
        default: return D3D12_BLEND_OP_ADD;
    }
}

// D3DCMP_NEVER 0x200 to D3DCMP_ALWAYS 0x207, D3D12's order from 1
D3D12_COMPARISON_FUNC Cmp(uint32_t v) {
    uint32_t n = v >= 0x200 && v <= 0x207 ? v - 0x200 : 7;
    return D3D12_COMPARISON_FUNC(n + 1);
}

// Reversed depth, as the Vulkan renderer does it (on by default; XBE_VK_REVERSED_Z=0 turns it off for both): the host
// depth buffer holds 1 - z (near 1, far 0). Titles keep their depths a few 24-bit steps from the far plane, where a
// float32 step is as large as a console one, so the clip and divide arithmetic flipped coplanar layers drawn 2 steps
// apart (the turf flashes); near 0 float32 has precision to spare. Vertex shaders write the reversed depth
// (XBE_VS_REVERSED_DEPTH), ordered depth tests swap direction, depth clears store 1 - z, depth bias changes sign, and
// shadow compares flip their reference (XBE_PS_REVERSED_DEPTH) and swap direction. A depth copy (DepthCopy) moves the
// stored values as they are, and depth is never read back to guest memory.
bool ReversedDepth() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_REVERSED_Z"); return !(v && *v == '0'); }();
    return on;
}
float HostDepth(float z) { return ReversedDepth() ? 1.0f - z : z; }
// LESS <-> GREATER, LESS_EQUAL <-> GREATER_EQUAL; the rest keep their meaning
D3D12_COMPARISON_FUNC DepthCmp(D3D12_COMPARISON_FUNC f) {
    if (!ReversedDepth()) return f;
    switch (f) {
        case D3D12_COMPARISON_FUNC_LESS: return D3D12_COMPARISON_FUNC_GREATER;
        case D3D12_COMPARISON_FUNC_LESS_EQUAL: return D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        case D3D12_COMPARISON_FUNC_GREATER: return D3D12_COMPARISON_FUNC_LESS;
        case D3D12_COMPARISON_FUNC_GREATER_EQUAL: return D3D12_COMPARISON_FUNC_LESS_EQUAL;
        default: return f;
    }
}

// D3DSTENCILOP, GL values
D3D12_STENCIL_OP StencilOp(uint32_t v) {
    switch (v) {
        case 0: return D3D12_STENCIL_OP_ZERO;
        case 0x1E01: return D3D12_STENCIL_OP_REPLACE;
        case 0x1E02: return D3D12_STENCIL_OP_INCR_SAT;
        case 0x1E03: return D3D12_STENCIL_OP_DECR_SAT;
        case 0x150A: return D3D12_STENCIL_OP_INVERT;
        case 0x8507: return D3D12_STENCIL_OP_INCR;
        case 0x8508: return D3D12_STENCIL_OP_DECR;
        default: return D3D12_STENCIL_OP_KEEP;
    }
}

// D3DTADDRESS: 1 wrap, 2 mirror, 3 clamp, 4 border, 5 clamp to edge
D3D12_TEXTURE_ADDRESS_MODE Address(uint32_t v) {
    switch (v) {
        case 2: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        case 3: case 5: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        case 4: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        default: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    }
}

DXGI_FORMAT HostFormat(Host h) {
    switch (h) {
        case Host::BC1: return DXGI_FORMAT_BC1_UNORM;
        case Host::BC2: return DXGI_FORMAT_BC2_UNORM;
        case Host::BC3: return DXGI_FORMAT_BC3_UNORM;
        case Host::R32F: return DXGI_FORMAT_R32_FLOAT;
        default: return DXGI_FORMAT_B8G8R8A8_UNORM;
    }
}

constexpr uint32_t kFmtD16 = 0x2C;     // D3DFMT_D16
constexpr uint32_t kFmtLinD16 = 0x30;  // D3DFMT_LIN_D16

// TexInfo::shadow of a depth texture
uint8_t ShadowDepthKind(uint32_t format) { return format == kFmtD16 || format == kFmtLinD16 ? 2 : 1; }

// bytes per row of a 32 bit surface in guest memory, rounded to 64
uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }

// A read-back writes GuestPitch(gw) rows of gh into guest memory. Targets are found by address alone, so a smaller
// surface the title allocated where a freed target lived would take the old target's size: refused when the title's
// own size for the surface is smaller. size 0 is unknown (a swizzled container) and is written as before.
bool ReadBackFits(uint32_t data, uint32_t gw, uint32_t gh, uint32_t size) {
    uint64_t bytes = uint64_t(GuestPitch(gw)) * gh;
    if (!size || bytes <= size) return true;
    static std::mutex m;
    static std::unordered_set<uint32_t> refused;
    bool first;
    {
        std::lock_guard lock(m);
        first = refused.insert(data).second;
    }
    if (first) {
        LOG_FIRST(32, "d3d12: read-back of %08X refused, its %ux%u target needs %llu bytes, the surface has %u", data, gw,
                  gh, (unsigned long long)bytes, size);
    }
    return false;
}

// Low physical memory (the first megabyte) holds the host's kernel variables, never a
// surface: a surface whose data pointer came back physical 0 (its allocation failed)
// must not take a read-back there, or the pixels land on kernel data.
bool LowPhysical(uint32_t data) {
    return data >= mem::kContiguousBase && data < mem::kContiguousBase + mem::kKernelDataSize;
}

// rows of a texture upload start D3D12_TEXTURE_DATA_PITCH_ALIGNMENT apart
uint32_t UploadPitch(uint32_t row_bytes) { return (row_bytes + 255) & ~255u; }

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return bd;
}

// one level, one sample: callers set Flags where they differ
D3D12_RESOURCE_DESC Texture2DDesc(DXGI_FORMAT fmt, uint64_t w, uint32_t h) {
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    return td;
}

// MemSig hashes a surface up to kSigWholeMax bytes whole, a bigger one as evenly spaced samples
constexpr uint32_t kSigWholeMax = 65536;
constexpr uint32_t kSigSamples = 64;
constexpr uint32_t kSigSampleBytes = 64;

uint64_t MemSig(uint32_t data, uint32_t total) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    uint64_t sig = Hash(&total, sizeof(total));
    g_perf.sigs++;
    g_perf.sig_bytes += total <= kSigWholeMax ? total : kSigSamples * kSigSampleBytes;
    if (total <= kSigWholeMax) return HashBulk(p, total, sig);
    for (uint32_t i = 0; i < kSigSamples; i++) {
        const uint8_t* sample = p + uint64_t(total - kSigSampleBytes) * i / (kSigSamples - 1);
        sig = Hash(sample, kSigSampleBytes, sig);
    }
    return sig;
}

// MemSig samples a big surface and misses small writes (XFONT text): after a Sync every byte is compared
bool Changed(const Target& t) {
    if (t.drawn || t.read.empty()) return false;
    uint32_t row = t.gw * 4;
    uint32_t pitch = GuestPitch(t.gw);
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++) {
        if (std::memcmp(p + size_t(y) * pitch, &t.read[size_t(y) * row], row)) return true;
    }
    return false;
}

// a lock alone proves nothing, reads lock too: only changed bytes mean the CPU wrote it
bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !Changed(t)) return false;
    t.sig = sig;
    return true;
}

// a range of one of the texture heaps, heap -1 for a committed resource
struct TexRange {
    int heap = -1;
    uint64_t off = 0;
    uint64_t size = 0;
};

struct Tex {
    ComPtr<ID3D12Resource> res;
    TexRange range;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;  // hash of the colours a P8 texture was decoded with
    uint8_t flags = 0;  // Extension::Decoded's
};

// XBE_VK_DEBUG_MOTION=1: present each pixel's motion in place of the frame (red right, green down). Implies
// XBE_VK_MOTION.
bool MotionView() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_DEBUG_MOTION"); return v && *v && *v != '0'; }();
    return on;
}
// XBE_VK_MOTION=1, as the Vulkan renderer reads it: the frame-sized colour targets get a second render target, each
// pixel's motion since the last frame (shaders.cpp, XBE_MOTION), written by the draws that write depth. Off by default.
bool MotionAsked() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_MOTION"); return v && *v && *v != '0'; }();
    return on || MotionView() || TaauAsked() || app::Get().temporal_upscaling;
}
constexpr DXGI_FORMAT kMotionFormat = DXGI_FORMAT_R16G16_FLOAT;  // UV units of the target, from where a pixel is to where it was
constexpr DXGI_FORMAT kHistoryFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;  // temporal upscaling's history and shown image

struct PsoKey {
    uint64_t vs;
    uint64_t ps;
    uint32_t regs;
    uint32_t topo;
    uint32_t has_rt;
    uint32_t has_ds;
    uint32_t elements[16];  // per register: DXGI format, buffer << 8, offset << 16
    uint32_t blend;
    uint32_t src;
    uint32_t dst;
    uint32_t op;
    uint32_t wmask;
    uint32_t zen;
    uint32_t zwrite;
    uint32_t zfunc;
    uint32_t sten;
    uint32_t sfunc;
    uint32_t smask;
    uint32_t swmask;
    uint32_t sfail;
    uint32_t szfail;
    uint32_t spass;
    uint32_t cull;
    uint32_t ccw;
    uint32_t fill;
    int32_t zbias;
    float zslope;
    uint32_t rtfmt;
    uint32_t samples;
    uint32_t motion;  // the motion target is bound as the second render target
};

// Blit's settings past the source and its rectangle
struct BlitOptions {
    bool gamma = false;       // through the gamma lookup
    bool alpha = false;       // the source's alpha, else 1
    uint32_t taps = 1;        // n x n box filter per pixel
    float mul = 1;            // colour scale
    DXGI_FORMAT rtv = kBgra;  // the target's format
    bool over = false;        // premultiplied over the target, which keeps its alpha
    uint32_t samples = 1;     // the target's
};

// Shrink's settings past the source and the size
struct ShrinkOptions {
    uint32_t taps = 1;
    // into: a copy from an earlier call to draw over again, in state into_state
    ID3D12Resource* into = nullptr;
    D3D12_RESOURCE_STATES into_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    float mul = 1;
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures {
    TexInfo info[4];
    D3D12_SHADER_RESOURCE_VIEW_DESC sv[4];
    ID3D12Resource* res[4];
    bool rt[4] = {};            // stage samples a render target
    float k[4] = {1, 1, 1, 1};  // Extension::Sample's k
    float wide[4] = {};         // host texels per console texel of a target read into a smaller one, 0 otherwise
};

// a draw's shaders: what they are made from, their cache keys, the hashes Compile returned and the compiled blobs
struct DrawShaders {
    bool prog = false;  // a vertex program, else the fixed function pipeline
    bool quad = false;
    bool fixed_transform = false;  // fixed function on untransformed vertices: the shader reads matrices and lights
    FixedKey fk;
    uint64_t vkey = 0;
    uint64_t vh = 0;
    uint64_t pkey = 0;
    uint64_t ph = 0;
    ID3DBlob* vs_code = nullptr;
    ID3DBlob* ps_code = nullptr;
};

// the render target's console size in pixels, or the depth buffer's without one
struct GuestExtent {
    uint32_t w;
    uint32_t h;
    float dx = 0;  // guest x of the console frame's left edge inside a widened frame, 0 for every other target
};

class D3D12Backend final : public Backend, public Context {
public:
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data, uint32_t size) override;
    bool DeliverLate(uint32_t data, uint32_t size) override;
    void RecordLate(uint32_t data) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;

    ID3D12Device* Device() override { return dev_.Get(); }
    ID3D12GraphicsCommandList* List() override { return cl_.Get(); }
    void Release(ComPtr<ID3D12Resource> r) override { CurrentFrame().garbage.push_back(std::move(r)); }
    void VisibilityClear() override;
    void VisibilityReport(uint32_t guest_addr, uint32_t test_index) override;
    D3D12_CPU_DESCRIPTOR_HANDLE View(const Target& t) override { return Cpu(rtv_heap_.Get(), t.view, rtv_inc_); }
    void Unbind() override { bound_rt_ = bound_ds_ = nullptr; }
    void Capture(Target& t, const char* tag, float mul) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    struct Frame {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12Resource> upload;
        uint8_t* map = nullptr;
        uint64_t used = 0;
        uint64_t fence = 0;
        std::vector<ComPtr<ID3D12Resource>> garbage;
        std::vector<TexRange> freed;  // texture-heap ranges of resources in garbage, free once the GPU is past them
        uint32_t srv = 0;
        bool timed = false;  // the submitted segment carries a timestamp pair
    };
    // two timestamps per frame slot (segment start, segment end), resolved into
    // gpu_time_rb_ at the slot's 16 bytes and read once the slot's fence has signalled
    ComPtr<ID3D12QueryHeap> gpu_time_heap_;
    ComPtr<ID3D12Resource> gpu_time_rb_;
    double gpu_tick_ns_ = 0.0;
    void InitGpuTime();
    void StartGpuTime();
    void ReadGpuTime(Frame& f);
    // Textures are placed in shared heaps rather than each made committed: a committed texture took about
    // 0.6 ms to make, and a scene change makes 100-170 at once (a 100-250 ms hitch). First fit over each
    // heap's free ranges, which merge with their neighbours when freed (as Vulkan's sub-allocation)
    struct TexHeap {
        ComPtr<ID3D12Heap> heap;
        std::map<uint64_t, uint64_t> free;  // offset to size
    };
    static constexpr uint64_t kTexHeapSize = 64ull << 20;
    std::vector<TexHeap> tex_heaps_;
    bool PlaceTexture(const D3D12_RESOURCE_DESC& td, Tex& tx);
    void FreeTexRange(const TexRange& r);
    void RetireTexture(Tex& tx);
    void FreeFrameRanges(Frame& f) {
        for (const TexRange& r : f.freed) FreeTexRange(r);
        f.freed.clear();
    }
    struct Alloc {
        ID3D12Resource* res;
        uint64_t off;
        uint8_t* cpu;
        D3D12_GPU_VIRTUAL_ADDRESS gpu;
    };

    Alloc Upload(uint64_t size, uint64_t align = 256);
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    uint32_t AllocSrvSlots(uint32_t n);
    D3D12_CPU_DESCRIPTOR_HANDLE Cpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto c = h->GetCPUDescriptorHandleForHeapStart();
        c.ptr += size_t(i) * inc;
        return c;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE Gpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto g = h->GetGPUDescriptorHandleForHeapStart();
        g.ptr += uint64_t(i) * inc;
        return g;
    }
    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) override;
    void Begin();
    void Submit(bool wait);
    void WaitFence(uint64_t value);
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h);
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], bool gamma, bool alpha, uint32_t taps = 1,
              float mul = 1, DXGI_FORMAT rtv = kBgra) override {
        Blit(src, fmt, uvrect, BlitOptions{.gamma = gamma, .alpha = alpha, .taps = taps, .mul = mul, .rtv = rtv});
    }
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o);
    uint32_t EnsureBlitSamplers();
    void DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                        std::optional<uint32_t> sampler_slot = {});
    ID3D12Resource* Feedback(Target& t) override;
    void Resolve(Target& t) {
        MsResolve(t);
        if (t.range != 1 && ext_) ext_->Resolve(*this, t);
    }
    // MSAA: samples of a draw into these targets, 1 unless each one bound has a multisampled image
    uint32_t SamplesFor(const Target* rt, const Target* ds) const;
    // the view a draw into t goes to, in the state for it: the multisampled one when ms, else res, resolved first
    D3D12_CPU_DESCRIPTOR_HANDLE DrawView(Target& t, bool ms);
    // res brought up to date with the multisampled draws
    void MsResolve(Target& t);
    void DropMs(Target& t);
    uint32_t msaa_ = 1;
    uint64_t msaa_bytes_ = 0;
    uint32_t bound_samples_ = 1;
    // Pass, then its step
    void Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh, uint32_t w,
              uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3], const float p[8],
              float blend) override;
    ID3D12PipelineState* EnsurePassPipeline(const char* hlsl, const char* entry, DXGI_FORMAT rtv, float blend);
    // Draw, in call order, each callee right after its caller
    bool DepthCopy(const State& s);
    ID3D12PipelineState* EnsureDepthCopyPipeline(uint32_t samples = 1);
    void DrawDepthCopy(Target& src, Target& dst, ID3D12PipelineState* pso);
    bool AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices,
                      Assembled& a);
    // a draw the title made and this one does not: a capture line, and logged the first times
    void SkippedDraw(const State& s, uint32_t prim, uint32_t count, const char* why);
    bool BindTargets(const State& s);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    ID3D12Resource* BindTexture(const State& s, int stage, DrawTextures& stages);
    ID3D12Resource* BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                      DrawTextures& stages);
    ID3D12Resource* BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                     DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours,
                       bool same);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    void KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k);
    ID3D12PipelineState* EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    void FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const;
    void UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                         GuestExtent size, DrawConstants& c, uint64_t motion_key);
    uint64_t MotionKey(const State& s, uint32_t prim, uint32_t start, uint32_t count);
    void FillTextureConstants(const State& s, const DrawTextures& stages, DrawConstants& c);
    void FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c);
    void CaptureDraw(const State& s, uint32_t prim, uint32_t count, const PsoKey& k, const DrawConstants& c,
                     const DrawTextures& stages);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    void EndDrawCapture(const State& s, const Assembled& a, uint32_t count, const DrawConstants& c);
    void CaptureInputs(const State& s, const Assembled& a, const DrawConstants& c);
    void CaptureShaders(const State& s, const Assembled& a, const DrawShaders& sh, const PixelKey& pk);
    void CaptureShader(const char* kind, uint64_t key, const std::string& src);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages);
    uint32_t EnsureStageSamplers(const State& s, const DrawTextures& stages, bool clamp);
    // returns the scissor it set
    D3D12_RECT SetViewportScissor(const State& s, GuestExtent size);
    void SetBlendFactorStencilRef(const State& s);
    void DrawGeometry(const Assembled& a);
    bool UploadVertexBuffers(const Assembled& a);
    // shaders by source hash: Compile returns the bytecode and sets hash
    ID3DBlob* Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    // Blit's pipeline
    ID3D12PipelineState* EnsureBlitPipeline(DXGI_FORMAT rtv, bool over = false, uint32_t samples = 1);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps, DXGI_FORMAT rtv) const;
    // Init, in order, each callee right after its caller
    bool CreateDevice();
    bool CreateSwapChain(HWND hwnd);
    void CreateHeaps();
    uint32_t CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible, ComPtr<ID3D12DescriptorHeap>& out);
    void CreateBackBufferViews();
    bool CreateRootSignature();
    void CreateFrames();
    void CreateGammaLut();
    void LoadSettings();
    // Present, in call order, each callee right after its caller; DrawFrame runs Compose, which runs the two after it,
    // and DrawHdr
    void FinishCapture(const Surface& front);
    void StartCapture();
    void ResizeSwap();
    // ResizeSwap's HDR output steps, in call order (Init runs QueryDisplay and ReportOutput with HDR off)
    bool DisplayChanged(HWND hwnd) const;
    static uint32_t SwapHeight(HWND hwnd, const RECT& client);
    void RemakeSwap(HWND hwnd, uint32_t w, uint32_t h, app::HdrMode want);
    void ReleaseComposite();
    bool QueryDisplay(HWND hwnd);
    IDXGIFactory1* CurrentFactory();
    bool MakeComposite(uint32_t w, uint32_t h);
    void ReportOutput(app::HdrMode want, bool known, const char* why, HRESULT hr);
    void MappingText(char* out, size_t n) const;
    void UploadGammaRamp();
    void DrawFrame(Target* t, uint32_t bi);
    void Compose(Target* t, D3D12_CPU_DESCRIPTOR_HANDLE rh);
    void BlitFrame(Target& t);
    // temporal upscaling (taau.h): the front target joined to the history at the output resolution, then sharpened
    // into taa_[2], which BlitFrame shows; false leaves the front target to be shown
    bool Upscale(Target& t);
    void TaaPass(const char* hlsl, uint32_t rtv_slot, uint32_t w, uint32_t h, ID3D12Resource* const src[3],
                 const DXGI_FORMAT fmt[3], const float* p, size_t n);
    void DrainDebugMessages();
    void RenderUi();
    void DrawHdr(D3D12_CPU_DESCRIPTOR_HANDLE rh);
    void ReleaseOldTextures();
    void ResetFrame();
    void CountFps();
    void ApplySettings();
    ComPtr<ID3D12Resource> Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt, uint32_t w,
                                  uint32_t h, const ShrinkOptions& o = {});
    bool ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    void CapStep(const Surface& rt);
    // a resource CapSave shrinks to w x h and writes, in state *state, colour times mul
    struct CapImage {
        ID3D12Resource* res;
        D3D12_RESOURCE_STATES* state;
        DXGI_FORMAT fmt;
        uint32_t w;
        uint32_t h;
        float mul = 1;
    };
    void CapSave(const CapImage& img, const char* name);
    void CapSave(Target& t, const char* name);
    bool SaveBmp(const CapImage& img, const std::filesystem::path& file, bool opaque);
    void PeriodicCapture(Target& front);
    // XBE_CAPTURE_PROBE: the probed pixel after a capture's clear or draw into a frame sized target (true when it took a
    // slot), whether the draw's triangles reach that pixel, then the story of both at the capture's end
    bool ProbeTarget(Target& t, bool clear);
    void ProbeCover(const PsoKey& k, const DrawShaders& sh, const Assembled& a, ID3D12PipelineState* pso,
                    const D3D12_RECT& scissor);
    void FinishProbe(const Target* front);
    // a surface's place in targets_: its key, console size and entry, end when it has none
    struct TargetSlot {
        uint32_t data;
        uint64_t key;
        uint32_t gw;
        uint32_t gh;
        std::unordered_map<uint64_t, Target>::iterator it;
        bool sized;  // the entry is there at the surface's size
    };
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    // EnsureTarget's steps, in call order
    TargetSlot FindTargetSlot(const Surface& s, bool depth, uint64_t alt);
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    bool TargetStale(uint32_t data) const;
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    // the main frame is drawn wider than the console's so an ultrawide display shows more world at the sides
    uint32_t WidenedGuestWidth() const;
    bool IsFrameTarget(const Target& t) const;
    GuestExtent BoundExtent(const Surface& s) const;
    bool CreateTargetResource(Target& t, const Surface& s);
    bool CreateTargetView(Target& t);
    // UploadTarget, then its step
    void UploadTarget(Target& t, const Surface& s);
    ComPtr<ID3D12Resource> CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    // Clear's arguments past the state
    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
    };
    void CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                    const CopyList& l);
    void CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                      const CopyList& l);
    // the target as a guest sized BGRA copy source, and the shrunk copy that holds it when it is not one already
    struct CopySource {
        ID3D12Resource* res;
        ComPtr<ID3D12Resource> down;
    };
    CopySource PrepareCopySource(Target& t, const ShrinkOptions& o);
    // RecordLate's steps, under late_lock_
    struct Late;
    void ResetLate(Late& l, const Target& t);
    ID3D12Resource* PrepareLateSource(Target& t, Late& l);
    void RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src);

    ComPtr<IDXGIFactory4> factory_;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<IDXGISwapChain3> swap_;
    ComPtr<ID3D12Resource> bb_[kFrames];
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    uint64_t fence_value_ = 0;
    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    ComPtr<ID3D12GraphicsCommandList> cl_;
    ComPtr<ID3D12DescriptorHeap> srv_heap_;
    ComPtr<ID3D12DescriptorHeap> smp_heap_;
    ComPtr<ID3D12DescriptorHeap> rtv_heap_;
    ComPtr<ID3D12DescriptorHeap> dsv_heap_;
    ComPtr<ID3D12DescriptorHeap> ui_heap_;
    uint32_t srv_inc_ = 0;
    uint32_t smp_inc_ = 0;
    uint32_t rtv_inc_ = 0;
    uint32_t dsv_inc_ = 0;
    std::vector<uint32_t> free_rtv_;
    std::vector<uint32_t> free_dsv_;
    ComPtr<ID3D12RootSignature> root_;
    std::unordered_map<uint64_t, ComPtr<ID3DBlob>> blobs_;
    // compiled shaders kept on disk between runs (shadercache/d3d12-dxbc-v1 beside the exe), like
    // Vulkan's SPIR-V cache: D3DCompile otherwise takes about 1.4 s a run, in half-second hitches
    std::filesystem::path dxbc_dir_;
    bool dxbc_dir_ready_ = false;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> psos_;
    std::unordered_map<uint64_t, uint32_t> samplers_;
    uint32_t smp_used_ = 0;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, uint64_t> target_used_;  // target address to the frame it was last used
    std::unordered_map<uint64_t, Tex> textures_;  // by data address, a P8 texture's with its palette's above
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> blit_psos_;
    Extension* ext_ = nullptr;
    // one frame capture: every draw in a text file, each target as the frame leaves it, the textures it read
    FILE* cap_ = nullptr;
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    uint32_t cap_rt_ = 0;
    std::unordered_set<uint32_t> cap_seen_;
    std::unordered_set<uint64_t> cap_sh_;
    struct CapTex {
        ComPtr<ID3D12Resource> res;
        DXGI_FORMAT fmt;
        uint32_t data;
        uint32_t w;
        uint32_t h;
        std::string guest;  // GuestTextureBytes at its first bind
        bool zero;          // every byte of it zero in guest memory then
    };
    std::vector<CapTex> cap_tex_;
    // XBE_CAPTURE_PROBE: one readback slot per probed clear or draw, in the order they were recorded
    struct Probe {
        uint32_t index;  // its number in frame.txt
        uint32_t rt;     // the target's data address
        bool clear;
    };
    ComPtr<ID3D12Resource> probe_rb_;  // the pixels, a slot each, then the coverage results, 8 bytes each
    ComPtr<ID3D12QueryHeap> probe_q_;  // a binary occlusion query per slot
    ComPtr<ID3D12QueryHeap> vis_q_;    // visibility tests: an occlusion query per counted draw
    ComPtr<ID3D12Resource> vis_rb_;    // their counts, read back at a report
    std::vector<uint32_t> vis_counted_;  // the slots counted since the last clear
    uint32_t vis_next_ = 0;
    // XBE_VIS_ASYNC: a report waits here, unwritten, until the fence of the segment that counted its draws passes
    struct VisPending {
        uint32_t guest_addr = 0, test_index = 0;
        std::vector<uint32_t> slots;
        double spp = 1.0;
        uint64_t fence = 0;
    };
    std::vector<VisPending> vis_pending_;
    std::vector<uint16_t> vis_busy_;  // per slot: pending reports that still have to read it
    bool vis_async_ = false;
    uint32_t NextVisSlot();
    void WriteVisReport(const VisPending& r, uint64_t total);
    uint64_t SumVisSlots(const std::vector<uint32_t>& slots);
    void DeliverVisReports(bool all);
public:
    bool VisibilityAsync() const override { return vis_async_; }
private:
    std::vector<Probe> probes_;
    uint32_t probe_x_ = 0;  // the pixel last probed, in its target's pixels
    uint32_t probe_y_ = 0;
    ComPtr<ID3D12Resource> lut_;
    D3D12_RESOURCE_STATES lut_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    bool bound_motion_ = false;  // bound_rt_'s motion target is bound too
    // XBE_VK_MOTION: frame-sized colour targets get a motion target (Target::mv), as on Vulkan. Each draw's vertex
    // constants by MotionKey, this frame's and the last frame's
    bool motion_ = false;
    bool taau_ = false;           // temporal_upscaling or XBE_VK_TAAU, with motion vectors
    ComPtr<ID3D12Resource> taa_[3];  // the history twice (ping-pong), then the image shown
    D3D12_RESOURCE_STATES taa_state_[3] = {};
    uint32_t taa_view_[3] = {};
    bool taa_views_ = false;      // taa_view_ hold RTV slots
    uint32_t taa_i_ = 0;          // the history read this present
    bool taa_valid_ = false;      // taa_[taa_i_] holds a history
    bool taa_shown_ = false;      // this present shows taa_[2]
    ComPtr<ID3D12InfoQueue> info_q_;  // XBE_D3D12_DEBUG: the debug layer's messages, logged at each present
    std::unordered_map<uint64_t, std::array<std::array<float, 4>, 192>> motion_cur_, motion_prev_;
    std::unordered_map<uint64_t, uint32_t> motion_seen_;
    uint64_t motion_frame_ = ~0ull;
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's copy is drawn
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;
    float scale_ = 1.0f;
    float widen_ = 1.0f;  // the frame target's width over the console's, latched with scale_
    // Frame-sized targets are this much wider than scale_ makes them: the title projects a 16:9 picture into its
    // 4:3 buffer (anamorphic), so the buffer is rendered at that picture's full width instead of being stretched
    // to it at present. 1 for a 4:3 picture, a widened (Hor+) frame, or XBE_FULL_WIDTH=0.
    float anamorphic_ = 1.0f;
    float AnamorphicX() const;
    // surfaces locked without a wait: copies in flight, the newest finished one goes to guest memory
    struct Late {
        ComPtr<ID3D12Resource> rb[kFrames];
        ComPtr<ID3D12Resource> down;
        D3D12_RESOURCE_STATES down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        uint64_t fence[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t row_pitch = 0;
        uint32_t next = 0;
    };
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;                      // DeliverLate runs on the title's thread
    std::atomic<uint64_t> presents_seen_{0};    // presents_ for DeliverLate
    Assembled asm_;  // kept between draws for its buffers
    bool tearing_ = false;
    // HDR output (RemakeSwap): the setting the swap chain was last made for and what came of it
    app::HdrMode hdr_wanted_ = app::HdrMode::Off;
    bool hdr_ = false;        // the swap chain is kHdrFormat in kHdrSpace: DrawFrame composes into sdr_ for DrawHdr
    bool hdr_sdr_ = false;    // ... forced on a display Windows runs in SDR, whose own white is scRGB 1.0
    bool space_set_ = false;  // SetColorSpace1 set kHdrSpace: an 8 bit swap chain gets sRGB set back
    DXGI_OUTPUT_DESC1 display_{};               // the window's display as DXGI last described it, zero when unknown
    HMONITOR window_monitor_ = nullptr;         // the window's monitor then
    IDXGIFactory1* display_factory_ = nullptr;  // the factory display_ came from, factory_ or outputs_
    bool display_current_ = false;              // ... and it was current then
    ComPtr<IDXGIFactory1> outputs_;             // a fresh factory once factory_ is stale (CurrentFactory)
    ComPtr<ID3D12Resource> sdr_;                // the SDR composite, back buffer sized, kBgra
    D3D12_RESOURCE_STATES sdr_state_ = D3D12_RESOURCE_STATE_RENDER_TARGET;
    uint32_t sdr_view_ = 0;
    uint32_t map_white_ = 0;  // PaperWhiteNits and PeakNits as last logged
    uint32_t map_peak_ = 0;
    std::string output_log_;  // ReportOutput's lines as last logged
    uint64_t presents_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

bool D3D12Backend::Init(uint32_t width, uint32_t height) {
    guest_w_ = width;
    guest_h_ = height;
    HWND hwnd = static_cast<HWND>(app::NativeWindowHandle());
    if (!CreateDevice()) return false;
    if (!CreateSwapChain(hwnd)) return false;
    CreateHeaps();
    CreateBackBufferViews();
    if (!CreateRootSignature()) return false;
    CreateFrames();
    CreateGammaLut();
    ImGui_ImplDX12_Init(dev_.Get(), kFrames, DXGI_FORMAT_B8G8R8A8_UNORM, ui_heap_.Get(),
                        ui_heap_->GetCPUDescriptorHandleForHeapStart(), ui_heap_->GetGPUDescriptorHandleForHeapStart());
    LoadSettings();
    InitGpuTime();
    StartGpuTime();
    Begin();
    // HDR off: the swap chain stays as made and the display is only looked at; wanted, the first present remakes it
    if (app::HdrWanted() == app::HdrMode::Off) {
        ReportOutput(app::HdrMode::Off, QueryDisplay(hwnd), "turned off in settings", S_OK);
    }
    LOGI("d3d12: %ux%u guest, %ux%u window, render scale %.3f, frame width x%.3f", width, height, bb_w_, bb_h_, scale_, anamorphic_);
    return true;
}

bool D3D12Backend::CreateDevice() {
    if (GetEnvironmentVariableW(L"XBE_D3D12_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) {
            dbg->EnableDebugLayer();
            LOGI("d3d12: XBE_D3D12_DEBUG: debug layer enabled");
        } else {
            LOGW("d3d12: XBE_D3D12_DEBUG: no debug layer (Windows' Graphics Tools optional feature not installed?)");
        }
    }
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;
    // dedicated GPU first on hybrid laptops
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory_.As(&f6))) {
        f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    }
    if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_))) &&
        FAILED(D3D12CreateDevice((adapter = nullptr).Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
        LOGE("d3d12: no device");
        return false;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) adapter->GetDesc1(&ad);
    LOGR("D3D12 adapter: %ls", adapter ? ad.Description : L"default");
    if (GetEnvironmentVariableW(L"XBE_D3D12_DEBUG", nullptr, 0) && SUCCEEDED(dev_.As(&info_q_))) {
        LOGI("d3d12: XBE_D3D12_DEBUG: the debug layer's messages go to this log at each present");
    } else {
        info_q_.Reset();
    }
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_));
    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear;
    return true;
}

bool D3D12Backend::CreateSwapChain(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    bb_w_ = std::max<LONG>(rc.right - rc.left, 1);
    bb_h_ = SwapHeight(hwnd, rc);
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Scaling = DXGI_SCALING_NONE;  // a back buffer a row short of the window (SwapHeight) is shown 1:1, not stretched
    sd.Width = bb_w_;
    sd.Height = bb_h_;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrames;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    sd.Flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        LOGE("d3d12: no swap chain");
        return false;
    }
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swap_);
    return true;
}

uint32_t D3D12Backend::CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible,
                                  ComPtr<ID3D12DescriptorHeap>& out) {
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = t;
    hd.NumDescriptors = n;
    hd.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out));
    return dev_->GetDescriptorHandleIncrementSize(t);
}

void D3D12Backend::CreateBackBufferViews() {
    for (int i = 0; i < kFrames; i++) {
        swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]));
        dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Cpu(rtv_heap_.Get(), kRtvCount + i, rtv_inc_));
    }
}

void D3D12Backend::CreateHeaps() {
    srv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCount, true, srv_heap_);
    smp_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerCount, true, smp_heap_);
    rtv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRtvCount + kFrames, false, rtv_heap_);
    dsv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsv_heap_);
    CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true, ui_heap_);
    for (uint32_t i = kRtvCount; i-- > 0;) free_rtv_.push_back(i);
    for (uint32_t i = kDsvCount; i-- > 0;) free_dsv_.push_back(i);
}

bool D3D12Backend::CreateRootSignature() {
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 4;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    ranges[1].NumDescriptors = 4;
    D3D12_ROOT_PARAMETER params[4] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    for (int i = 0; i < 2; i++) {
        params[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2 + i].DescriptorTable.NumDescriptorRanges = 1;
        params[2 + i].DescriptorTable.pDescriptorRanges = &ranges[i];
        params[2 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 4;
    rsd.pParameters = params;
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rs;
    ComPtr<ID3DBlob> err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, &err))) return false;
    dev_->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(), IID_PPV_ARGS(&root_));
    return true;
}

void D3D12Backend::CreateFrames() {
    for (auto& f : frames_) {
        dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc));
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
        D3D12_RESOURCE_DESC bd = BufferDesc(kUploadSize);
        dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                      IID_PPV_ARGS(&f.upload));
        f.upload->Map(0, nullptr, reinterpret_cast<void**>(&f.map));
    }
    dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_));
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc.Get(), nullptr, IID_PPV_ARGS(&cl_));
    D3D12_QUERY_HEAP_DESC vq{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kVisQueries, 0};
    D3D12_HEAP_PROPERTIES rh{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC rd = BufferDesc(kVisQueries * sizeof(uint64_t));
    if (FAILED(dev_->CreateQueryHeap(&vq, IID_PPV_ARGS(&vis_q_))) ||
        FAILED(dev_->CreateCommittedResource(&rh, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&vis_rb_)))) {
        vis_q_.Reset();
        vis_rb_.Reset();
        LOGE("d3d12: visibility queries not made; reports stay pending");
    } else {
        // Each visibility report is written once the GPU is past its draws, instead of submitting and waiting for
        // it at the report; until then the title sees the report pending (college-football-2004#8). XBE_VIS_ASYNC=0 waits as before.
        const char* async = XBE_GETENV("XBE_VIS_ASYNC");  // XBE_VIS_ASYNC=0: visibility reports wait for the GPU, as before college-football-2004#8
        vis_async_ = !(async && async[0] == '0');
        vis_busy_.assign(kVisQueries, 0);
        if (vis_async_) LOGI("d3d12: visibility reports delivered once the GPU is past them (XBE_VIS_ASYNC)");
    }
}

// gamma ramp as a 256 x 1 lookup
void D3D12Backend::CreateGammaLut() {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1);
    dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                  IID_PPV_ARGS(&lut_));
}

// A draw's identity from one frame to the next, as on Vulkan: its shader, vertices, indices, target and range,
// and how many draws with all of those came before it this frame.
uint64_t D3D12Backend::MotionKey(const State& s, uint32_t prim, uint32_t start, uint32_t count) {
    if (motion_frame_ != presents_) {
        motion_prev_.swap(motion_cur_);
        motion_cur_.clear();
        motion_seen_.clear();
        motion_frame_ = presents_;
    }
    const uint32_t id[7] = {s.vs_handle, s.streams[0].vb, s.streams[1].vb, s.index_data, prim, start, count};
    const uint64_t base = Hash(id, sizeof(id));
    return Hash(&motion_seen_[base], sizeof(uint32_t), base) + motion_seen_[base]++;
}

void D3D12Backend::LoadSettings() {
    scale_ = app::RenderScale(guest_h_);
    widen_ = app::AspectWiden();
    anamorphic_ = AnamorphicX();
    ext_ = g_extension.get();
    if (ext_) {
        ext_->Settings();
        ext_->Reset(*this);
    }
    if (uint32_t want = app::Get().msaa; want > 1 && msaa_ == 1) {
        if (ext_) LOGI("d3d12: msaa off: an extension draws these targets");  // it may read res directly
        else {
            uint32_t n = 1;
            for (uint32_t c = 2; c <= std::min(want, 8u); c *= 2) {
                bool ok = true;
                for (DXGI_FORMAT f : {kBgra, DXGI_FORMAT_D24_UNORM_S8_UINT}) {
                    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q{f, c};
                    ok = ok && SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof(q))) && q.NumQualityLevels > 0;
                }
                if (ok) n = c;
            }
            msaa_ = n;
            LOGI("d3d12: msaa %ux for the frame-sized targets (asked for %u)", msaa_, want);
        }
    }
    // before any shader: g_vs_motion adds the last frame's position to vertex programs
    if (MotionAsked()) {
        if (msaa_ > 1) LOGW("d3d12: motion vectors need msaa 1 (it is %u): off", msaa_);
        else if (ext_) LOGW("d3d12: motion vectors off: an extension draws these targets");
        else {
            motion_ = g_vs_motion = true;
            taau_ = TaauAsked() || app::Get().temporal_upscaling;
            LOGI("d3d12: motion vectors in a second render target of the frame-sized targets%s%s", MotionView() ? ", presented (XBE_VK_DEBUG_MOTION)" : "",
                 taau_ ? ", temporal upscaling" : "");
        }
    }
}

void D3D12Backend::Begin() {
    ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get(), smp_heap_.Get()};
    cl_->SetDescriptorHeaps(2, heaps);
    cl_->SetGraphicsRootSignature(root_.Get());
    bound_rt_ = bound_ds_ = nullptr;
}

void D3D12Backend::Submit(bool wait) {
    if (gpu_time_heap_) {
        const UINT q = UINT(&CurrentFrame() - frames_) * 2;
        cl_->EndQuery(gpu_time_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q + 1);
        cl_->ResolveQueryData(gpu_time_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, q, 2, gpu_time_rb_.Get(), uint64_t(q) * 8);
        CurrentFrame().timed = true;
    }
    cl_->Close();
    ID3D12CommandList* lists[] = {cl_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    Frame& f = CurrentFrame();
    f.fence = fence_value_;
    if (wait) {
        WaitFence(fence_value_);
        ReadGpuTime(f);
        f.alloc->Reset();
        f.garbage.clear();
        FreeFrameRanges(f);
        f.used = 0;
        f.srv = 0;
        cl_->Reset(f.alloc.Get(), nullptr);
        StartGpuTime();
        Begin();
    }
}

void D3D12Backend::Flush() { Submit(true); }

void D3D12Backend::WaitFence(uint64_t value) {
    fence_->SetEventOnCompletion(value, event_);
    // A vsynced flip swap chain covering the whole monitor can stop being taken by the compositor about 8 frames in
    // (seen on Windows 11 with an AMD Vega 8, about half of all boots in borderless): the queue waits for a back buffer
    // that never comes back, the GPU idles, and the game stands still until the window changes. A frame not
    // done after a second is that stall: the window is made a pixel shorter, which ends it, and set back once the
    // frame is done. Moved to the same place, or shrunk and set back at once, it stays. Asynchronous, so this thread
    // never waits on the window thread.
    HWND hwnd = nullptr;
    RECT r{};
    bool shrunk = false;
    const UINT flags = SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_ASYNCWINDOWPOS;
    while (WaitForSingleObject(event_, 1000) == WAIT_TIMEOUT) {
        if (!hwnd) {
            hwnd = static_cast<HWND>(app::NativeWindowHandle());
            GetWindowRect(hwnd, &r);
        }
        LOGW("d3d12: frame %llu not finished after 1 s (the GPU at %llu), the window is resized to restart presents",
             (unsigned long long)value, (unsigned long long)fence_->GetCompletedValue());
        if (!hwnd) continue;  // no window to resize (none made yet): only wait
        shrunk = !shrunk;
        SetWindowPos(hwnd, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top - (shrunk ? 1 : 0), flags);
    }
    if (shrunk) SetWindowPos(hwnd, nullptr, r.left, r.top, r.right - r.left, r.bottom - r.top, flags);
}

void D3D12Backend::SetFullViewport(uint32_t w, uint32_t h) {
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT scissor{0, 0, LONG(w), LONG(h)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
}

// one w x h colour target for a Blit, the draw's bound targets forgotten
void D3D12Backend::SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h) {
    cl_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(w, h);
}

D3D12Backend::Alloc D3D12Backend::Upload(uint64_t size, uint64_t align) {
    Frame& f = CurrentFrame();
    g_perf.upload += size;
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= kUploadSize) {
        f.used = o + size;
        return {f.upload.Get(), o, f.map + o, f.upload->GetGPUVirtualAddress() + o};
    }
    // too big for the ring: a buffer of its own, released with the frame
    g_perf.overflow++;
    ComPtr<ID3D12Resource> r;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    constexpr uint64_t kOwnAlign = 0x10000;  // a committed buffer's size granularity
    D3D12_RESOURCE_DESC bd = BufferDesc((size + kOwnAlign - 1) & ~(kOwnAlign - 1));
    HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                               nullptr, IID_PPV_ARGS(&r));
    uint8_t* p = nullptr;
    if (SUCCEEDED(hr)) hr = r->Map(0, nullptr, reinterpret_cast<void**>(&p));
    if (SUCCEEDED(hr)) {
        f.garbage.push_back(r);
        return {r.Get(), 0, p, r->GetGPUVirtualAddress()};
    }
    static std::atomic<int> logged{0};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
        LOGE("d3d12: upload buffer of %llu bytes not made, hr %08lX, device removed reason %08lX",
             (unsigned long long)size, (unsigned long)hr, (unsigned long)dev_->GetDeviceRemovedReason());
    }
    // the ring again from its start: draws already recorded this frame may read bytes written over (a garbled frame,
    // not a null pointer); a request bigger than the whole ring gets no memory, cpu null, and its caller skips it
    if (size > kUploadSize) return {nullptr, 0, nullptr, 0};
    f.used = size;
    return {f.upload.Get(), 0, f.map, f.upload->GetGPUVirtualAddress()};
}

uint32_t D3D12Backend::AllocSrvSlots(uint32_t n) {
    Frame& f = CurrentFrame();
    const uint32_t per = kSrvCount / kFrames;
    if (f.srv + n > per) {
        LOG_FIRST(4, "d3d12: descriptor ring wrapped within a frame");
        f.srv = 0;
    }
    uint32_t i = uint32_t(frame_ % kFrames) * per + f.srv;
    f.srv += n;
    return i;
}

void D3D12Backend::Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) {
    if (cur == want) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = want;
    cl_->ResourceBarrier(1, &b);
    cur = want;
}

// a resized target gives back its view and its resources
void D3D12Backend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (bound_rt_ == &it->second || bound_ds_ == &it->second) bound_rt_ = bound_ds_ = nullptr;
    (it->second.depth ? free_dsv_ : free_rtv_).push_back(it->second.view);
    if (it->second.ms) {
        (it->second.depth ? free_dsv_ : free_rtv_).push_back(it->second.ms_view);
        CurrentFrame().garbage.push_back(it->second.ms);
    }
    if (it->second.mv) {
        free_rtv_.push_back(it->second.mv_view);
        CurrentFrame().garbage.push_back(it->second.mv);
    }
    CurrentFrame().garbage.push_back(it->second.res);
    if (it->second.fb) CurrentFrame().garbage.push_back(it->second.fb);
    targets_.erase(it);
}

// the console's frame drawn wider so an ultrawide display shows more world; every other target keeps its size,
// so shadow maps and post-process chains are untouched
uint32_t D3D12Backend::WidenedGuestWidth() const {
    return std::max(guest_w_, uint32_t(std::lround(guest_w_ * widen_)));
}

bool D3D12Backend::IsFrameTarget(const Target& t) const { return t.gw == guest_w_ && t.gh == guest_h_; }

float D3D12Backend::AnamorphicX() const {
    static const bool off = [] { const char* v = XBE_GETENV("XBE_FULL_WIDTH"); return v && v[0] == '0'; }();
    if (off || app::HostAspect() > 0.0f || !guest_w_ || !guest_h_) return 1.0f;
    // what the title projects (16:9 or 4:3) over the buffer's shape, never narrower than the buffer
    float picture = app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;
    return std::max(1.0f, picture * float(guest_h_) / float(guest_w_));
}

// the guest pixel space a draw maps onto: the surface's own, widened and centred when the frame target is bound
GuestExtent D3D12Backend::BoundExtent(const Surface& s) const {
    GuestExtent e;
    SurfaceSize(s, e.w, e.h);
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (t && t->dx != 0 && t->gw == e.w && t->gh == e.h) {
        e.dx = t->dx;
        e.w = t->gw + uint32_t(std::lround(t->dx * 2));
    }
    return e;
}

// the host texture of a new target, at render scale or the extension's
bool D3D12Backend::CreateTargetResource(Target& t, const Surface& s) {
    float sc = scale_;
    if (ext_) ext_->MakeTarget(s, t.depth, t.gw, t.gh, sc, t.fmt);
    // the frame keeps its guest extent: only the pixels behind it grow, and the viewport fold's offset moves
    // the world to the new centre, which leaves the console's 640 x 480 view of itself untouched
    uint32_t gw = IsFrameTarget(t) ? WidenedGuestWidth() : t.gw;
    t.dx = (gw - t.gw) / 2.0f;
    const float ax = IsFrameTarget(t) && t.dx == 0 ? anamorphic_ : 1.0f;
    t.w = std::max(1u, uint32_t(std::lround(gw * sc * ax)));
    t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_UNKNOWN, t.w, t.h);
    D3D12_CLEAR_VALUE cv{};
    if (t.depth) {
        td.Format = DXGI_FORMAT_R24G8_TYPELESS;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        cv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        cv.DepthStencil.Depth = HostDepth(1);
        t.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    } else {
        td.Format = t.fmt;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        cv.Format = td.Format;
        t.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    }
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.state, &cv, IID_PPV_ARGS(&t.res))))
        return false;
    if (msaa_ > 1 && IsFrameTarget(t) && (t.depth || t.fmt == kBgra)) {
        td.SampleDesc.Count = msaa_;
        t.ms_state = t.state;
        if (SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.ms_state, &cv, IID_PPV_ARGS(&t.ms)))) {
            msaa_bytes_ += uint64_t(t.w) * t.h * 4 * msaa_;
            LOGI("d3d12: msaa %ux %s target %ux%u, %.1f MiB multisampled so far", msaa_, t.depth ? "depth" : "colour", t.w, t.h,
                 msaa_bytes_ / 1048576.0);
        } else {
            t.ms.Reset();
            LOG_FIRST(4, "d3d12: msaa image %ux%u not created; this target draws single-sampled", t.w, t.h);
        }
    }
    if (motion_ && !t.depth && t.fmt == kBgra && IsFrameTarget(t)) {
        D3D12_RESOURCE_DESC md = Texture2DDesc(kMotionFormat, t.w, t.h);
        md.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE mc{};
        mc.Format = kMotionFormat;
        t.mv_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &md, t.mv_state, &mc, IID_PPV_ARGS(&t.mv)))) {
            t.mv.Reset();
            LOG_FIRST(4, "d3d12: motion target %ux%u not created; this target has no motion", t.w, t.h);
        } else {
            LOG_FIRST(4, "d3d12: motion target %ux%u", t.w, t.h);
        }
    }
    return true;
}

// a view from the free pool, cleared; false when the pool is empty
bool D3D12Backend::CreateTargetView(Target& t) {
    auto& pool = t.depth ? free_dsv_ : free_rtv_;
    if (pool.empty()) return false;
    t.view = pool.back();
    pool.pop_back();
    if (t.ms) {
        if (pool.empty()) t.ms.Reset();
        else { t.ms_view = pool.back(); pool.pop_back(); }
    }
    if (t.ms && t.depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DMS;
        dev_->CreateDepthStencilView(t.ms.Get(), &dv, Cpu(dsv_heap_.Get(), t.ms_view, dsv_inc_));
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.ms_view, dsv_inc_), D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL,
                                   HostDepth(1), 0, 0, nullptr);
    } else if (t.ms) {
        dev_->CreateRenderTargetView(t.ms.Get(), nullptr, Cpu(rtv_heap_.Get(), t.ms_view, rtv_inc_));
        float black[4] = {0, 0, 0, 0};
        cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.ms_view, rtv_inc_), black, 0, nullptr);
    }
    if (t.depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = DXGI_FORMAT_D24_UNORM_S8_UINT;
        dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.res.Get(), &dv, Cpu(dsv_heap_.Get(), t.view, dsv_inc_));
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_),
                                   D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, HostDepth(1), 0, 0, nullptr);
    } else {
        dev_->CreateRenderTargetView(t.res.Get(), nullptr, Cpu(rtv_heap_.Get(), t.view, rtv_inc_));
        float black[4] = {0, 0, 0, 0};
        cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), black, 0, nullptr);
    }
    if (t.mv) {
        if (pool.empty()) {
            t.mv.Reset();
        } else {
            t.mv_view = pool.back();
            pool.pop_back();
            dev_->CreateRenderTargetView(t.mv.Get(), nullptr, Cpu(rtv_heap_.Get(), t.mv_view, rtv_inc_));
            float zero[4] = {0, 0, 0, 0};
            cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.mv_view, rtv_inc_), zero, 0, nullptr);
        }
    }
    return true;
}

// targets_ key of a surface's colour or depth target
uint64_t TargetMapKey(uint32_t data, bool depth) { return uint64_t(data) << 1 | (depth ? 1 : 0); }

// a smaller depth surface's console size, above the address bits
constexpr int kKeyWidthShift = 34;
constexpr int kKeyHeightShift = 48;

// a smaller depth surface laid on the depth buffer's memory is a target of its own
uint64_t D3D12Backend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | uint64_t(gw) << kKeyWidthShift | uint64_t(gh) << kKeyHeightShift;
}

// alt: the extension's bits of the key
D3D12Backend::TargetSlot D3D12Backend::FindTargetSlot(const Surface& s, bool depth, uint64_t alt) {
    TargetSlot slot;
    slot.data = mem::VirtualFromPhysical(s.data);
    SurfaceSize(s, slot.gw, slot.gh);
    slot.key = SizedTargetKey(slot.data, depth, slot.gw, slot.gh) | alt;
    slot.it = targets_.find(slot.key);
    slot.sized = slot.it != targets_.end() && slot.it->second.gw == slot.gw && slot.it->second.gh == slot.gh;
    return slot;
}

// the surface's target at its size, null when there is none
Target* D3D12Backend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (ext_ && !ext_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    if (!slot.sized) return nullptr;
    target_used_[slot.data] = frame_;
    return &slot.it->second;
}

// the surface's target, made again at its size when that changed
Target* D3D12Backend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (ext_ && !ext_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    target_used_[slot.data] = frame_;
    if (slot.sized) return &slot.it->second;
    if (slot.it != targets_.end()) ReleaseTarget(slot.it);
    Target t;
    t.depth = depth;
    t.gw = slot.gw;
    t.gh = slot.gh;
    if (!CreateTargetResource(t, s)) return nullptr;
    g_perf.targets++;
    // an empty pool drops the new resource with t
    if (!CreateTargetView(t)) return nullptr;
    t.data = slot.data;
    t.bytes = GuestPitch(slot.gw) * slot.gh;
    if (depth) t.bytes = slot.gw * slot.gh * 4;
    t.epoch = DirtyEpoch(slot.data);
    t.sig = MemSig(slot.data, t.bytes);
    auto& ref = targets_[slot.key] = std::move(t);
    return &ref;
}

bool D3D12Backend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h)) ds = nullptr;
    if (!rt && !ds) return false;
    if (rt && LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
    if (rt && ds && msaa_ > 1 && bool(rt->ms) != bool(ds->ms)) {
        // one sample count per draw: the multisampled one of the pair draws single-sampled from now on
        LOG_FIRST(8, "d3d12: msaa: a draw pairs a multisampled and a single-sampled target (%ux%u, %ux%u); both stay single-sampled",
                  rt->w, rt->h, ds->w, ds->h);
        DropMs(*rt);
        DropMs(*ds);
    }
    uint32_t n = SamplesFor(rt, ds);
    // every draw: the views' states, and which image is newer, follow it
    D3D12_CPU_DESCRIPTOR_HANDLE rh = rt ? DrawView(*rt, n > 1) : D3D12_CPU_DESCRIPTOR_HANDLE{};
    D3D12_CPU_DESCRIPTOR_HANDLE dh = ds ? DrawView(*ds, n > 1) : D3D12_CPU_DESCRIPTOR_HANDLE{};
    if (rt) rt->drawn = true;
    if (ds) ds->drawn = true;
    // the motion target, second: written by the draws that write depth, kept by the rest (FillPipelineDesc)
    const bool motion = rt && rt->mv && n == 1;
    if (motion) Transition(rt->mv.Get(), rt->mv_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (rt != bound_rt_ || ds != bound_ds_ || n != bound_samples_ || motion != bound_motion_) {
        D3D12_CPU_DESCRIPTOR_HANDLE rts[2] = {rh, motion ? Cpu(rtv_heap_.Get(), rt->mv_view, rtv_inc_) : rh};
        cl_->OMSetRenderTargets(rt ? (motion ? 2 : 1) : 0, rt ? rts : nullptr, FALSE, ds ? &dh : nullptr);
        bound_rt_ = rt;
        bound_ds_ = ds;
        bound_samples_ = n;
        bound_motion_ = motion;
    }
    return true;
}

uint32_t D3D12Backend::SamplesFor(const Target* rt, const Target* ds) const {
    if (msaa_ < 2 || (!rt && !ds)) return 1;
    // A/B (diagnostic): single-sampled on even blocks of n presents; a block's first frames may show the
    // other mode's leftovers where the title draws over last frame without clearing
    static const uint64_t ab = [] { const char* v = XBE_GETENV("XBE_MSAA_AB"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
    if (ab && (presents_ / ab) % 2 == 0) return 1;
    if ((rt && !rt->ms) || (ds && !ds->ms)) return 1;
    return msaa_;
}

D3D12_CPU_DESCRIPTOR_HANDLE D3D12Backend::DrawView(Target& t, bool ms) {
    D3D12_RESOURCE_STATES want = t.depth ? D3D12_RESOURCE_STATE_DEPTH_WRITE : D3D12_RESOURCE_STATE_RENDER_TARGET;
    ID3D12DescriptorHeap* heap = t.depth ? dsv_heap_.Get() : rtv_heap_.Get();
    uint32_t inc = t.depth ? dsv_inc_ : rtv_inc_;
    if (ms && t.ms) {
        Transition(t.ms.Get(), t.ms_state, want);
        t.ms_newer = true;
        return Cpu(heap, t.ms_view, inc);
    }
    MsResolve(t);  // a single-sampled draw continues res
    Transition(t.res.Get(), t.state, want);
    return Cpu(heap, t.view, inc);
}

void D3D12Backend::DropMs(Target& t) {
    if (!t.ms) return;
    MsResolve(t);
    (t.depth ? free_dsv_ : free_rtv_).push_back(t.ms_view);
    CurrentFrame().garbage.push_back(t.ms);
    t.ms.Reset();
    if (bound_rt_ == &t || bound_ds_ == &t) bound_rt_ = bound_ds_ = nullptr;
}

void D3D12Backend::MsResolve(Target& t) {
    if (!t.ms || !t.ms_newer) return;
    t.ms_newer = false;
    if (!t.depth) {
        Transition(t.ms.Get(), t.ms_state, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        cl_->ResolveSubresource(t.res.Get(), 0, t.ms.Get(), 0, t.fmt);
        return;
    }
    // depth has no fixed-function resolve: sample 0 drawn as depth. Stencil keeps res's
    LOG_FIRST(1, "d3d12: msaa: a multisampled depth buffer was read; its stencil is not carried over");
    auto& pso = blit_psos_[~0ull - 100];  // beside DepthCopy's in blit_psos_
    if (!pso) {
        uint64_t h;
        ID3DBlob* vs = Compile(kDepthResolveHlsl, "vs", "vs_5_0", h);
        ID3DBlob* ps = Compile(kDepthResolveHlsl, "psmain", "ps_5_0", h);
        if (!vs || !ps) return;
        D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
        p.pRootSignature = root_.Get();
        p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
        p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
        p.SampleMask = UINT_MAX;
        p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        p.RasterizerState.DepthClipEnable = TRUE;
        p.DepthStencilState.DepthEnable = TRUE;
        p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        p.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        p.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
        p.SampleDesc.Count = 1;
        if (FAILED(dev_->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&pso)))) return;
    }
    Transition(t.ms.Get(), t.ms_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    D3D12_CPU_DESCRIPTOR_HANDLE dh = Cpu(dsv_heap_.Get(), t.view, dsv_inc_);
    cl_->OMSetRenderTargets(0, nullptr, FALSE, &dh);
    SetFullViewport(t.w, t.h);
    uint32_t slot = AllocSrvSlots(1);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    dev_->CreateShaderResourceView(t.ms.Get(), &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    Alloc cb = Upload(256, 256);
    DrawFullScreen(pso.Get(), cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
}

constexpr uint64_t kDepthCopyKey = ~0ull;  // DepthCopy's pipeline in blit_psos_

// DepthCopy's pipeline, kept in blit_psos_: writes depth only, always passing; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureDepthCopyPipeline(uint32_t samples) {
    auto& pso = blit_psos_[kDepthCopyKey - (samples > 1 ? samples : 0)];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(kDepthHlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(kDepthHlsl, "psmain", "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = root_.Get();
    p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    p.SampleMask = UINT_MAX;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.RasterizerState.DepthClipEnable = TRUE;
    p.DepthStencilState.DepthEnable = TRUE;
    p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    p.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.DSVFormat = DXGI_FORMAT_D24_UNORM_S8_UINT;
    p.SampleDesc.Count = std::max(samples, 1u);
    if (FAILED(dev_->CreateGraphicsPipelineState(&p, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

// src's depth drawn into dst's depth buffer
void D3D12Backend::DrawDepthCopy(Target& src, Target& dst, ID3D12PipelineState* pso) {
    if (cap_) fprintf(cap_, "%04u depth copy %08X to %08X\n", cap_i_++, src.data, dst.data);
    MsResolve(src);
    Transition(src.res.Get(), src.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    D3D12_CPU_DESCRIPTOR_HANDLE dh = DrawView(dst, SamplesFor(nullptr, &dst) > 1);
    cl_->OMSetRenderTargets(0, nullptr, FALSE, &dh);
    SetFullViewport(dst.w, dst.h);
    uint32_t slot = AllocSrvSlots(1);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src.res.Get(), &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    Alloc cb = Upload(256, 256);
    DrawFullScreen(pso, cb.gpu, slot);
    dst.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool D3D12Backend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1) {
        return false;
    }
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s.rt, gw, gh);
    auto di = targets_.find(SizedTargetKey(mem::VirtualFromPhysical(s.rt.data), true, gw, gh));
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    Target& dst = di->second;
    Target& src = si->second;
    ID3D12PipelineState* pso = EnsureDepthCopyPipeline(SamplesFor(nullptr, &dst));
    if (!pso) return false;
    DrawDepthCopy(src, dst, pso);
    return true;
}

// the pixels the CPU changed since the last Sync, opaque, the rest 0; t.read takes them
std::vector<uint8_t> LatchCpuChanges(Target& t) {
    std::vector<uint8_t> px(t.read.size(), 0);
    uint32_t guest_pitch = GuestPitch(t.gw);
    const uint8_t* guest = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++) {
        for (uint32_t x = 0; x < t.gw; x++) {
            const uint8_t* c = guest + size_t(y) * guest_pitch + x * 4;
            size_t i = (size_t(y) * t.gw + x) * 4;
            if (!std::memcmp(c, &t.read[i], 4)) continue;
            std::memcpy(&t.read[i], c, 4);
            std::memcpy(&px[i], c, 3);
            px[i + 3] = 255;
        }
    }
    return px;
}

// BGRA pixels into a new w x h texture, left as a shader resource; null when the texture or its upload is not made
ComPtr<ID3D12Resource> D3D12Backend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w,
                                                        uint32_t h) {
    ComPtr<ID3D12Resource> tex;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    HRESULT hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                               IID_PPV_ARGS(&tex));
    if (FAILED(hr)) {
        static std::atomic<int> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
            LOGE("d3d12: %ux%u pixel texture not made, hr %08lX, device removed reason %08lX", w, h, (unsigned long)hr,
                 (unsigned long)dev_->GetDeviceRemovedReason());
        }
        return nullptr;
    }
    uint32_t row = UploadPitch(w * 4);
    Alloc a = Upload(uint64_t(row) * h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    if (!a.cpu) return nullptr;
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * row, &px[size_t(y) * pitch], w * 4);
    D3D12_TEXTURE_COPY_LOCATION dst{tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = a.off;
    src.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, w, h, 1, row};
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tex.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return tex;
}

// CPU pixels of a color surface into its host target, scaled
void D3D12Backend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        LOG_FIRST(4, "d3d12: CPU pixels drawn over target %08X", t.data);
        pitch = t.gw * 4;
        px = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    }
    ComPtr<ID3D12Resource> tex = CreatePixelTexture(px, pitch, d.width, d.height);
    if (!tex) return;  // logged; the target keeps its picture
    uint32_t n = SamplesFor(&t, nullptr);
    SetBlitTarget(DrawView(t, n > 1), t.w, t.h);
    float uv[4] = {0, 0, 1, 1};
    float mul = 1 / t.range;
    Blit(tex.Get(), kBgra, uv, {.alpha = true, .mul = mul, .rtv = t.fmt, .over = over, .samples = n});
    CurrentFrame().garbage.push_back(tex);
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// samplers_ key of the full screen passes' samplers, apart from the stage samplers' hashed keys
constexpr uint64_t kBlitSamplerKey = 0xB117;

// four clamp samplers: linear at slot 0, point at slots 1 to 3
uint32_t D3D12Backend::EnsureBlitSamplers() {
    uint64_t key = kBlitSamplerKey;
    auto it = samplers_.find(key);
    uint32_t si;
    if (it == samplers_.end()) {
        if (smp_used_ + 4 > kSamplerCount) {
            samplers_.clear();
            smp_used_ = 0;
        }
        si = smp_used_;
        smp_used_ += 4;
        for (int i = 0; i < 4; i++) {
            D3D12_SAMPLER_DESC sd{};
            sd.Filter = i == 0 ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            sd.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&sd, Cpu(smp_heap_.Get(), si + i, smp_inc_));
        }
        samplers_[key] = si;
    } else {
        si = it->second;
    }
    return si;
}

// the full screen triangle: cb at b0 and b1, views at srv_slot; without a sampler slot EnsureBlitSamplers gives it
void D3D12Backend::DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                                  std::optional<uint32_t> sampler_slot) {
    cl_->SetPipelineState(pso);
    cl_->SetGraphicsRootConstantBufferView(0, cb);
    cl_->SetGraphicsRootConstantBufferView(1, cb);
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), srv_slot, srv_inc_));
    // without a slot the passes take the blit samplers, looked up at this point as they always were
    uint32_t si = sampler_slot ? *sampler_slot : EnsureBlitSamplers();
    cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), si, smp_inc_));
    cl_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cl_->DrawInstanced(3, 1, 0, 0);
}

void D3D12Backend::Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o) {
    uint32_t slot = AllocSrvSlots(2);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = fmt;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    sv.Format = kBgra;
    dev_->CreateShaderResourceView(lut_.Get(), &sv, Cpu(srv_heap_.Get(), slot + 1, srv_inc_));
    uint32_t si = EnsureBlitSamplers();
    Alloc cb = Upload(256, 256);
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                  o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    std::memcpy(cb.cpu, c, sizeof(c));
    DrawFullScreen(EnsureBlitPipeline(o.rtv, o.over, o.samples), cb.gpu, slot, si);
}

ID3DBlob* D3D12Backend::Compile(const std::string& src_in, const char* entry, const char* profile, uint64_t& hash) {
    // with motion vectors the title's shaders write them (shaders.cpp, XBE_MOTION); the define is part of the
    // source, so the hash and the disk cache keep the two kinds apart
    const std::string src = motion_ ? "#define XBE_MOTION 1\n" + src_in : src_in;
    // one source can hold several entry points
    uint64_t profile_seed = Hash(profile, std::strlen(profile));
    uint64_t entry_seed = Hash(entry, std::strlen(entry), profile_seed);
    hash = Hash(src.data(), src.size(), entry_seed);
    auto it = blobs_.find(hash);
    if (it != blobs_.end()) return it->second.Get();
    ComPtr<ID3DBlob> code;
    ComPtr<ID3DBlob> err;
    PerfScope perf_compile{g_perf.compile};
    // the title's shaders read these (shaders.cpp); the renderer's own passes don't
    static const D3D_SHADER_MACRO reversed[] = {{"XBE_VS_REVERSED_DEPTH", "1"}, {"XBE_PS_REVERSED_DEPTH", "1"}, {nullptr, nullptr}};
    constexpr UINT kFlags = D3DCOMPILE_OPTIMIZATION_LEVEL1;
    // the file name carries everything the output depends on: source, entry and profile (hash),
    // the reversed-depth macro, the flags and, against a collision, the source's length
    std::filesystem::path file;
    if (!dxbc_dir_ready_) {
        dxbc_dir_ready_ = true;
        std::error_code ec;
        std::filesystem::path dir = app::ExeDir() / "shadercache" / "d3d12-dxbc-v1";
        std::filesystem::create_directories(dir, ec);
        if (!ec) dxbc_dir_ = dir;
    }
    if (!dxbc_dir_.empty()) {
        char name[96];
        std::snprintf(name, sizeof(name), "%016llx-%x-%x-%zu.dxbc", static_cast<unsigned long long>(hash),
                      ReversedDepth() ? 1u : 0u, kFlags, src.size());
        file = dxbc_dir_ / name;
        if (std::ifstream f(file, std::ios::binary | std::ios::ate); f) {
            std::streamoff n = f.tellg();
            // a DXBC container starts with its magic and holds its own total size at byte 24
            if (n >= 32 && SUCCEEDED(D3DCreateBlob(SIZE_T(n), &code))) {
                f.seekg(0);
                auto* p = static_cast<char*>(code->GetBufferPointer());
                uint32_t total = 0;
                if (f.read(p, n) && std::memcmp(p, "DXBC", 4) == 0 && (std::memcpy(&total, p + 24, 4), total == uint32_t(n))) {
                    blobs_[hash] = code;
                    return code.Get();
                }
            }
            code.Reset();
        }
    }
    g_perf.shaders++;
    HRESULT hr = D3DCompile(src.data(), src.size(), nullptr, ReversedDepth() ? reversed : nullptr, nullptr, entry, profile,
                            kFlags, 0, &code, &err);
    if (SUCCEEDED(hr) && !file.empty()) {
        // written aside and renamed, so a run cut short never leaves half a file under the real name
        std::filesystem::path tmp = file;
        tmp += ".tmp";
        bool written = false;
        if (std::ofstream f(tmp, std::ios::binary | std::ios::trunc); f)
            written = bool(f.write(static_cast<const char*>(code->GetBufferPointer()), std::streamsize(code->GetBufferSize())));
        std::error_code ec;
        if (written) std::filesystem::rename(tmp, file, ec);
        if (!written || ec) std::filesystem::remove(tmp, ec);
    }
    if (FAILED(hr)) {
        LOGE("d3d12: %s compile failed: %s", profile, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        LOGE("%s", src.c_str());
        blobs_[hash] = nullptr;
        return nullptr;
    }
    blobs_[hash] = code;
    return code.Get();
}

// a full screen pass's pipeline: solid, no culling, one target, writing all channels; callers set the blend
D3D12_GRAPHICS_PIPELINE_STATE_DESC D3D12Backend::FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps,
                                                                        DXGI_FORMAT rtv) const {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = 1;
    return d;
}

ID3D12PipelineState* D3D12Backend::EnsureBlitPipeline(DXGI_FORMAT rtv, bool over, uint32_t samples) {
    auto& pso = blit_psos_[uint64_t(rtv) | uint64_t(over) << 32 | uint64_t(samples > 1 ? samples : 0) << 40];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(kBlitHlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(kBlitHlsl, "psmain", "ps_5_0", h);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv);
    d.SampleDesc.Count = std::max(samples, 1u);
    if (over) {
        auto& blend = d.BlendState.RenderTarget[0];
        // premultiplied colour, the target keeps its alpha
        blend.BlendEnable = TRUE;
        blend.SrcBlend = D3D12_BLEND_ONE;
        blend.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        blend.SrcBlendAlpha = D3D12_BLEND_ZERO;
        blend.DestBlendAlpha = D3D12_BLEND_ONE;
        blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso));
    return pso.Get();
}

// Pass's pipeline for the shader, kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsurePassPipeline(const char* hlsl, const char* entry, DXGI_FORMAT rtv,
                                                      float blend) {
    uint64_t seed = uint64_t(rtv) << 1 | (blend >= 0 ? 1 : 0);
    uint64_t source_seed = Hash(hlsl, std::strlen(hlsl), seed);
    auto& pso = blit_psos_[Hash(entry, std::strlen(entry), source_seed)];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(hlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(hlsl, entry, "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv);
    if (blend >= 0) {
        auto& b = d.BlendState.RenderTarget[0];
        b.BlendEnable = TRUE;
        b.SrcBlend = b.SrcBlendAlpha = D3D12_BLEND_BLEND_FACTOR;
        b.DestBlend = b.DestBlendAlpha = D3D12_BLEND_INV_BLEND_FACTOR;
        b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) return nullptr;
    return pso.Get();
}

void D3D12Backend::Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh,
                        uint32_t w, uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3],
                        const float p[8], float blend) {
    ID3D12PipelineState* pso = EnsurePassPipeline(hlsl, entry, rtv, blend);
    if (!pso) return;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = i < 3 && src[i] ? fmt[i] : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(i < 3 ? src[i] : nullptr, &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, p, 8 * sizeof(float));
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    SetFullViewport(w, h);
    if (blend >= 0) {
        float f[4] = {blend, blend, blend, blend};
        cl_->OMSetBlendFactor(f);
    }
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
}

// a copy of the target to read while drawing to it
ID3D12Resource* D3D12Backend::Feedback(Target& t) {
    if (!t.fb) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = t.res->GetDesc();
        td.Flags = D3D12_RESOURCE_FLAG_NONE;
        t.fb_state = D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.fb_state, nullptr,
                                                 IID_PPV_ARGS(&t.fb)))) {
            return nullptr;
        }
    }
    MsResolve(t);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_COPY_DEST);
    cl_->CopyResource(t.fb.Get(), t.res.Get());
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return t.fb.Get();
}

// the key's vertex attributes, ATTR0 to ATTR15 in register order; returns how many
uint32_t FillInputLayout(const PsoKey& k, D3D12_INPUT_ELEMENT_DESC el[16]) {
    uint32_t n = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        el[n++] = {"ATTR", r, DXGI_FORMAT(e & 0xFF), (e >> 8) & 0xFF, e >> 16,
                   D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
    }
    return n;
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE TopologyType(uint32_t topo) {
    switch (topo) {
        case 0: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        case 1: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        default: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    }
}

constexpr uint32_t kFillWireframe = 0x1B01;  // D3DFILL_WIREFRAME
constexpr uint32_t kCullCw = 0x900;          // D3DCULL_CW

void FillDepthStencilDesc(const PsoKey& k, D3D12_DEPTH_STENCIL_DESC& ds) {
    ds.DepthEnable = k.zen;
    ds.DepthWriteMask = k.zwrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = DepthCmp(Cmp(k.zfunc));
    ds.StencilEnable = k.sten;
    ds.StencilReadMask = UINT8(k.smask);
    ds.StencilWriteMask = UINT8(k.swmask);
    D3D12_DEPTH_STENCILOP_DESC so{StencilOp(k.sfail), StencilOp(k.szfail), StencilOp(k.spass), Cmp(k.sfunc)};
    ds.FrontFace = ds.BackFace = so;
}

// everything of the pipeline but its input layout
void D3D12Backend::FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps,
                                    D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const {
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    auto& b = d.BlendState.RenderTarget[0];
    b.BlendEnable = k.blend;
    b.SrcBlend = Blend(k.src, false);
    b.DestBlend = Blend(k.dst, false);
    b.BlendOp = BlendOp(k.op);
    b.SrcBlendAlpha = Blend(k.src, true);
    b.DestBlendAlpha = Blend(k.dst, true);
    b.BlendOpAlpha = BlendOp(k.op);
    b.RenderTargetWriteMask = UINT8(k.wmask);
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = k.fill == kFillWireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = k.cull ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = k.ccw;
    // a push back is toward 0 in reversed depth
    d.RasterizerState.DepthBias = ReversedDepth() ? -k.zbias : k.zbias;
    d.RasterizerState.SlopeScaledDepthBias = ReversedDepth() ? -k.zslope : k.zslope;
    d.RasterizerState.DepthClipEnable = TRUE;
    FillDepthStencilDesc(k, d.DepthStencilState);
    d.PrimitiveTopologyType = TopologyType(k.topo);
    d.NumRenderTargets = k.has_rt ? 1 : 0;
    d.RTVFormats[0] = k.has_rt ? DXGI_FORMAT(k.rtfmt) : DXGI_FORMAT_UNKNOWN;
    if (k.has_rt && k.motion) {
        // the motion target: written as is by the draws that write depth (opaque geometry), kept by the rest
        d.NumRenderTargets = 2;
        d.RTVFormats[1] = kMotionFormat;
        d.BlendState.IndependentBlendEnable = TRUE;
        d.BlendState.RenderTarget[1].RenderTargetWriteMask =
            k.zen && k.zwrite ? UINT8(D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN) : UINT8(0);
    }
    d.DSVFormat = k.has_ds ? DXGI_FORMAT_D24_UNORM_S8_UINT : DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = std::max(k.samples, 1u);
}

ID3D12PipelineState* D3D12Backend::EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = psos_.find(h);
    if (it != psos_.end()) return it->second.Get();
    D3D12_INPUT_ELEMENT_DESC el[16];
    uint32_t n = FillInputLayout(k, el);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.InputLayout = {el, n};
    FillPipelineDesc(k, vs, ps, d);
    ComPtr<ID3D12PipelineState> pso;
    g_perf.psos++;
    if (FAILED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso)))) LOGE("d3d12: pipeline creation failed");
    psos_[h] = pso;
    return pso.Get();
}

TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

constexpr float kUpscaledMin = 1.01f;  // host texels per console texel past rounding: the target is upscaled

ID3D12Resource* D3D12Backend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                                DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    if (&t == draw_ds_) {
        LOG_FIRST(8, "d3d12: stage %d samples the depth buffer %08X it draws with, the stage reads nothing", stage, t.data);
        return nullptr;
    }
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    // a pass shrinking it averages each tap over a console texel, else upscaled taps skip texels and ghost
    Target* rt = FindTarget(s.rt, false);
    float k = float(t.h) / (t.gh * stages.k[stage]);  // the vertical ratio: a full-width frame target is wider still
    if (!t.depth && box && k > kUpscaledMin && rt && rt != &t && (t.gw > rt->gw || t.gh > rt->gh)) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    if (ext_) ext_->Sampled(d, &t, 0, info);
    sv.Format = t.depth ? DXGI_FORMAT_R24_UNORM_X8_TYPELESS : t.fmt;
    // the console reads the pixels it is about to overwrite: give the draw a copy
    if (feedback) return Feedback(t);
    MsResolve(t);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    info.kind = kTex2D;
    return t.res.Get();
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.res && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// false when the texture could not be made, its entry dropped
bool D3D12Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    RetireTexture(tx);
    tx = Tex{};
    tx.d = d;
    tx.fmt = HostFormat(fi.host);
    bool bc = fi.compressed;
    uint32_t w = d.width;
    uint32_t h = d.height;
    tx.levels = d.levels;
    if (bc && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td{};
    td.Dimension = d.depth > 1 ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = UINT16(d.cube ? 6 : d.depth);
    td.MipLevels = UINT16(tx.levels);
    td.Format = tx.fmt;
    td.SampleDesc.Count = 1;
    HRESULT hr = S_OK;
    if (!PlaceTexture(td, tx))
        hr = dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                           IID_PPV_ARGS(&tx.res));
    if (FAILED(hr)) {
        LOG_FIRST(8, "d3d12: %ux%u texture %08X format %X not made, hr %08lX, the stages it is on read nothing", w, h,
                  d.data, d.format, (unsigned long)hr);
        textures_.erase(key);
        return false;
    }
    return true;
}

// the texture made in a range of a shared heap; false leaves it to a committed resource (too big, no room)
bool D3D12Backend::PlaceTexture(const D3D12_RESOURCE_DESC& desc, Tex& tx) {
    D3D12_RESOURCE_DESC td = desc;
    // small textures may sit on 4 KiB boundaries; the runtime says which can
    td.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    D3D12_RESOURCE_ALLOCATION_INFO ai = dev_->GetResourceAllocationInfo(0, 1, &td);
    if (ai.Alignment != D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
        td.Alignment = 0;
        ai = dev_->GetResourceAllocationInfo(0, 1, &td);
    }
    if (ai.SizeInBytes == UINT64_MAX || ai.SizeInBytes > kTexHeapSize / 2) return false;
    const uint64_t align = ai.Alignment;
    const uint64_t size = (ai.SizeInBytes + align - 1) & ~(align - 1);
    auto try_heap = [&](int h) -> bool {
        auto& fr = tex_heaps_[size_t(h)].free;
        for (auto it = fr.begin(); it != fr.end(); ++it) {
            uint64_t start = (it->first + align - 1) & ~(align - 1);
            uint64_t end = it->first + it->second;
            if (start + size > end) continue;
            ComPtr<ID3D12Resource> r;
            if (FAILED(dev_->CreatePlacedResource(tex_heaps_[size_t(h)].heap.Get(), start, &td,
                                                  D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&r))))
                return false;
            uint64_t head = it->first;
            fr.erase(it);
            if (start > head) fr[head] = start - head;
            if (end > start + size) fr[start + size] = end - (start + size);
            tx.res = std::move(r);
            tx.range = {h, start, size};
            return true;
        }
        return false;
    };
    for (int h = 0; h < int(tex_heaps_.size()); h++)
        if (try_heap(h)) return true;
    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = kTexHeapSize;
    hd.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
    TexHeap th;
    if (FAILED(dev_->CreateHeap(&hd, IID_PPV_ARGS(&th.heap)))) return false;
    th.free[0] = kTexHeapSize;
    tex_heaps_.push_back(std::move(th));
    LOG_FIRST(16, "d3d12: texture heap %zu made (%llu MiB each)", tex_heaps_.size(),
              static_cast<unsigned long long>(kTexHeapSize >> 20));
    return try_heap(int(tex_heaps_.size()) - 1);
}

void D3D12Backend::FreeTexRange(const TexRange& r) {
    if (r.heap < 0 || size_t(r.heap) >= tex_heaps_.size()) return;
    auto& fr = tex_heaps_[size_t(r.heap)].free;
    uint64_t off = r.off, size = r.size;
    auto next = fr.lower_bound(off);
    if (next != fr.end() && next->first == off + size) {
        size += next->second;
        next = fr.erase(next);
    }
    if (next != fr.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == off) {
            prev->second += size;
            return;
        }
    }
    fr[off] = size;
}

// the texture's resource goes with this frame's garbage, and its heap range is free once the GPU is past the frame
void D3D12Backend::RetireTexture(Tex& tx) {
    if (!tx.res) return;
    Frame& f = CurrentFrame();
    f.garbage.push_back(std::move(tx.res));
    if (tx.range.heap >= 0) f.freed.push_back(tx.range);
    tx.range = {};
}

void CopyLevelRows(uint8_t* out, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, UINT rows, UINT64 row_size,
                   const std::vector<uint8_t>& px, uint32_t pitch) {
    uint32_t slices = fp.Footprint.Depth;
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t* dst = out + (size_t(z) * rows + y) * fp.Footprint.RowPitch;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
            } else {
                std::memset(dst, 0, size_t(row_size));
            }
        }
    }
}

void D3D12Backend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                      uint32_t pitch) {
    D3D12_RESOURCE_DESC rd = tx.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    uint32_t sub = f * tx.levels + l;
    dev_->GetCopyableFootprints(&rd, sub, 1, 0, &fp, &rows, &row_size, &bytes);
    Alloc a = Upload(bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    if (!a.cpu) return;  // logged by Upload; the level keeps what it had
    CopyLevelRows(a.cpu, fp, rows, row_size, px, pitch);
    fp.Offset = a.off;
    D3D12_TEXTURE_COPY_LOCATION dl{tx.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dl.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint = fp;
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

void D3D12Backend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                 const uint32_t* colours, bool same) {
    D3D12_RESOURCE_STATES st = same ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
    uint32_t faces = d.cube ? 6 : 1;
    std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            DecodeLevel(d, l, f, p, colours, px, pitch);
            if (ext_) ext_->Decoded(d, fi, f, l, px, pitch, tx.flags);
            UploadTextureLevel(tx, f, l, px, pitch);
        }
    }
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

void FillTextureView(const Tex& tx, const TextureDesc& d, D3D12_SHADER_RESOURCE_VIEW_DESC& sv) {
    sv.Format = tx.fmt;
    if (d.cube) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = tx.levels;
    } else if (d.depth > 1) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        sv.Texture3D.MipLevels = tx.levels;
    } else {
        sv.Texture2D.MipLevels = tx.levels;
    }
}

// a P8 texture's palette: its colours, their address (part of the texture's key) and their hash, all 0 without one
struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

// a P8 texture is decoded with the stage's palette: 256 colours, fewer by the size code in the top two bits
void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    constexpr uint32_t kFmtP8 = 0x0B;          // D3DFMT_P8
    constexpr uint32_t kPaletteCommon = 0;     // D3DPalette: Common, its top two bits the size code
    constexpr uint32_t kPaletteData = 4;       // D3DPalette: Data, physical address of the colours
    constexpr uint32_t kPaletteSizeShift = 30;
    if (d.format != kFmtP8 || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + kPaletteData));
    uint32_t size_code = kernel::R32(header + kPaletteCommon) >> kPaletteSizeShift;
    size_t bytes = (std::size(palette.colours) >> size_code) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = HashBulk(palette.colours, sizeof(palette.colours));
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
ID3D12Resource* D3D12Backend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                               DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return nullptr;
    // cheap change check once per frame: lock epochs plus a sample of the bytes
    if (tx.frame != presents_ + 1 || !same || tx.palette != palette.hash) {
        tx.frame = presents_ + 1;
        tx.palette = palette.hash;
        const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
        auto perf_t = PerfClock::now();
        uint64_t sig = MemSig(d.data, total) ^ DirtyEpoch(d.data) ^ palette.hash;
        g_perf.sig += PerfMs(perf_t);
        if (sig != tx.sig || !same) {
            PerfScope perf_up{g_perf.texup};
            g_perf.texups++;
            g_perf.texup_bytes += total;
            tx.sig = sig;
            UploadTexture(tx, d, fi, p, palette.va ? palette.colours : nullptr, same);
        }
    }
    FillTextureView(tx, d, stages.sv[stage]);
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    if (ext_) ext_->Sampled(d, nullptr, tx.flags, info);
    return tx.res.Get();
}

ID3D12Resource* D3D12Backend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    info = {};
    sv = {};
    stages.rt[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sv.Texture2D.MipLevels = 1;
    TextureDesc d;
    uint32_t header = s.textures[size_t(stage)];
    if (!header) return nullptr;
    if (!Describe(header, d)) {
        LOG_FIRST(8, "d3d12: stage %d texture %08X is no texture or surface (common %08X), the stage reads nothing", stage,
                  header, kernel::R32(header));
        return nullptr;
    }
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;

    // rendered by the GPU: sample the target itself; DXT data loaded over a target's memory is not it
    uint64_t alt = 0;
    bool box = true;
    if (ext_) ext_->Sample(d.data, fi.depth, stage, alt, stages.k[stage], box);
    auto tit = targets_.find(SizedTargetKey(d.data, fi.depth, d.width, d.height) | alt);
    if (tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed) {
        // a texture loaded where a target lived shares its address: named, since it reads the target
        static std::unordered_set<uint32_t> named;
        if (TargetStale(d.data) && named.insert(d.data).second) {
            LOG_FIRST(32, "d3d12: texture %08X (format %X, %ux%u) reads target %08X (%ux%u), not drawn to for over %llu frames",
                      d.data, d.format, d.width, d.height, tit->second.data, tit->second.gw, tit->second.gh,
                      (unsigned long long)kStaleFrames);
        }
        return BindTargetTexture(s, stage, d, tit->second, box, stages);
    }
    return BindGuestTexture(s, stage, d, fi, stages);
}

// D3DTEXF: 1 point, 2 linear, 3 anisotropic
constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;
// D3DTADDRESS values the samplers test
constexpr uint32_t kTaddressWrap = 1;
constexpr uint32_t kTaddressClamp = 3;

D3D12_SAMPLER_DESC StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, uint32_t aniso) {
    D3D12_SAMPLER_DESC sd = {};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    D3D12_FILTER_TYPE fmin = lin(min) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmag = lin(mag) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmip = mip == kTexfLinear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    sd.Filter = D3D12_FILTER(fmin << 4 | fmag << 2 | fmip);
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // forced where the title asks for anisotropy or filters across mip levels the texture has; the setting
    // is a floor, never lowering the title's own request
    if (aniso && (anisotropic || (lin(min) && mip && stages.sv[i].Texture2D.MipLevels > 1)) && !stages.info[i].shadow) an = std::max(an, aniso);
    if (an > 1) {
        sd.Filter = D3D12_FILTER_ANISOTROPIC;
        sd.MaxAnisotropy = std::min<uint32_t>(an, 16);
    }
    // clamp: the draw's coordinates all lie in 0..1 (UnitTexcoords), so wrap is read as clamp
    sd.AddressU = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.AddressV = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.AddressW = Address(t[kTssAddressW]);
    sd.MipLODBias = Bits(t[kTssMipLodBias]);
    sd.MinLOD = float(t[kTssMaxMipLevel]);
    sd.MaxLOD = mip ? D3D12_FLOAT32_MAX : sd.MinLOD;
    Color(t[kTssBorderColor], sd.BorderColor);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, D3D12 tests r OP texel
        static const uint8_t swap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        sd.Filter = lin(min) || lin(mag) ? D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
                                         : D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
        // reference and stored value are both 1 - z in reversed depth
        sd.ComparisonFunc = DepthCmp(D3D12_COMPARISON_FUNC(swap[Cmp(s.rs[kRsShadowFunc]) - 1] + 1));
        sd.MaxAnisotropy = 0;
    }
    return sd;
}

uint32_t D3D12Backend::EnsureStageSamplers(const State& s, const DrawTextures& stages, bool clamp) {
    D3D12_SAMPLER_DESC sd[4];
    uint32_t aniso = app::Get().aniso;
    for (int i = 0; i < 4; i++) sd[i] = StageSampler(s, i, stages, clamp, aniso);
    uint64_t key = Hash(sd, sizeof(sd));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;
    if (smp_used_ + 4 > kSamplerCount) {
        samplers_.clear();
        smp_used_ = 0;
    }
    uint32_t base = smp_used_;
    smp_used_ += 4;
    for (int i = 0; i < 4; i++) dev_->CreateSampler(&sd[i], Cpu(smp_heap_.Get(), base + i, smp_inc_));
    samplers_[key] = base;
    return base;
}

uint32_t SimpleState(const State& s, uint32_t method) {
    return s.simple[method >> 2];
}

constexpr uint32_t kQuadVertices = 6;  // a quad drawn as two triangles

DrawShaders ClassifyShaders(const State& s, const Assembled& a, uint32_t count) {
    DrawShaders sh;
    // a shader made from a declaration alone (no program) is the fixed function pipeline on those inputs
    sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    // up to a quad with no depth test: it may be a pass over the whole target, see QuadHlsl
    sh.quad = count <= kQuadVertices && !s.rs[kRsZEnable];
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    if (!sh.prog) sh.fk = MakeFixedKey(s);
    return sh;
}

// the program's hash is cached in the guest shader object
void EnsureProgramHash(const State& s) {
    if (!s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
}

// vertex shader cache key salts
constexpr uint64_t kDeclarationSalt = 0x10000;    // fixed function seed, above the 16 bit register mask
constexpr uint64_t kPretransformedSalt = 0x5A5A;  // screen space fixed function vertices, apart from untransformed
constexpr uint64_t kQuadSalt = 0xC3C30000;        // the QuadHlsl variant, apart from the plain shader

uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh) {
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : Hash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = Hash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (sh.quad) vkey ^= kQuadSalt;
    if (!sh.prog) vkey = Hash(&sh.fk, sizeof(sh.fk), vkey);
    return vkey;
}

std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh) {
    if (sh.prog) return VertexProgramHlsl(s.vs->program, a.regs, a.decode);
    return FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
}

// sets sh.vh and sh.vs_code, compiling the shader on a cache miss
void D3D12Backend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit != shader_src_.end()) {
        sh.vs_code = blobs_[vit->second].Get();
        sh.vh = vit->second;
        return;
    }
    std::string src = VertexHlsl(s, a, sh);
    sh.vs_code = Compile(sh.quad ? QuadHlsl(std::move(src)) : src, "main", "vs_5_0", sh.vh);
    shader_src_[sh.vkey] = sh.vh;
}

bool D3D12Backend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    auto perf_t = PerfClock::now();
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    for (int i = 0; i < 4; i++) stages.res[i] = BindTexture(s, i, stages);
    g_perf.bind += PerfMs(perf_t);
    // textures may have recorded copies that unbound the targets
    return BindTargets(s);
}

constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

// sets sh.ph and sh.ps_code, compiling the shader on a cache miss
void D3D12Backend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    auto pit = shader_src_.find(sh.pkey ^ kPixelKeySalt);
    if (pit != shader_src_.end()) {
        sh.ps_code = blobs_[pit->second].Get();
        sh.ph = pit->second;
        return;
    }
    sh.ps_code = Compile(PixelHlsl(pk), "main", "ps_5_0", sh.ph);
    shader_src_[sh.pkey ^ kPixelKeySalt] = sh.ph;
}

void KeyBlend(const State& s, PsoKey& k) {
    k.blend = SimpleState(s, kMBlendEnable) != 0;
    if (k.blend) {
        k.src = SimpleState(s, kMSrcBlend);
        k.dst = SimpleState(s, kMDestBlend);
        k.op = SimpleState(s, kMBlendOp);
    }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    // console ARGB bytes to D3D12 RGBA bits
    k.wmask = ((cw >> 16) & 1) | ((cw >> 8) & 1) << 1 | (cw & 1) << 2 | ((cw >> 24) & 1) << 3;
}

constexpr float kDepth24Max = 16777215.0f;  // 2^24 minus 1: a 24 bit depth buffer's units per 1.0

void D3D12Backend::KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k) {
    k.zen = s.rs[kRsZEnable] != 0;
    if (k.zen) {
        k.zwrite = SimpleState(s, kMZWriteEnable) != 0;
        k.zfunc = SimpleState(s, kMZFunc);
    }
    k.sten = s.rs[kRsStencilEnable] != 0;
    if (k.sten) {
        k.sfunc = SimpleState(s, kMStencilFunc);
        k.smask = SimpleState(s, kMStencilMask) & 0xFF;
        k.swmask = SimpleState(s, kMStencilWriteMask) & 0xFF;
        k.sfail = s.rs[kRsStencilFail];
        k.szfail = SimpleState(s, kMStencilZFail);
        k.spass = SimpleState(s, kMStencilPass);
    }
    // polygon offset: bias in depth buffer units, the target is always 24 bit; the slope is per console pixel,
    // and an upscaled target's pixels are smaller
    if (a.topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable)) {
        k.zbias = int32_t(std::lround(Bits(SimpleState(s, kMDepthOffset)) * kDepth24Max / s.zscale));
        k.zslope = Bits(SimpleState(s, kMSlopeScale)) * (bound_ds_ ? float(bound_ds_->h) / bound_ds_->gh : 1.0f);
    }
}

void KeyRasterizer(const State& s, const Assembled& a, PsoKey& k) {
    uint32_t cull = s.rs[kRsCullMode];
    k.cull = cull != 0 && a.topology == Topology::Triangles;
    k.ccw = cull == kCullCw;  // culling clockwise leaves counter clockwise as the front
    k.fill = s.rs[kRsFillMode];
}

void D3D12Backend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = vh;
    k.ps = ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++) {
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    }
    k.topo = uint32_t(a.topology);
    k.has_rt = bound_rt_ != nullptr;
    k.has_ds = bound_ds_ != nullptr;
    k.rtfmt = bound_rt_ ? bound_rt_->fmt : 0;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, k);
    KeyRasterizer(s, a, k);
}

// alpha test off: compare always, in Cmp() minus 1 terms like the enabled test
constexpr float kAlphaTestAlways = float(D3D12_COMPARISON_FUNC_ALWAYS - 1);

// D3DRS_FOGTABLEMODE values
constexpr uint32_t kFogTableNone = 0;
constexpr float kFogTableLinear = 3.0f;

// table mode none under a vertex program: oFog is the blend factor, passed on as linear fog from 1 to 0
void FillFogConstants(const State& s, bool vertex_program, DrawConstants& c) {
    if (!s.rs[kRsFogEnable]) return;
    if (vertex_program && s.rs[kRsFogTableMode] == kFogTableNone) {
        c.fog[0] = 1.0f;
        c.fog[1] = 0.0f;
        c.fog[2] = 0.0f;
        c.fog[3] = kFogTableLinear;
        return;
    }
    c.fog[0] = Bits(s.rs[kRsFogStart]);
    c.fog[1] = Bits(s.rs[kRsFogEnd]);
    c.fog[2] = Bits(s.rs[kRsFogDensity]);
    c.fog[3] = float(s.rs[kRsFogTableMode]);
}

// a vertex program's screen space positions are the render target's pixels, SuperSampleScale of them to each of the
// frame's on a supersampled back buffer; fixed function and pretransformed positions stay in the frame's
void FillSurfaceConstants(const State& s, GuestExtent size, bool vertex_program, DrawConstants& c) {
    c.surf[0] = float(size.w) * (vertex_program ? s.super_x : 1.0f);
    c.surf[1] = float(size.h) * (vertex_program ? s.super_y : 1.0f);
    c.surf[2] = 1.0f / s.zscale;
    c.surf[3] = s.zscale;  // a console_depth pixel shader rounds depth to zscale steps
    Color(s.rs[kRsFogColor], c.fog_color);
    c.misc[0] = float(SimpleState(s, kMAlphaRef) & 0xFF);
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(Cmp(SimpleState(s, kMAlphaFunc)) - 1) : kAlphaTestAlways;
    c.misc[2] = float(Cmp(s.rs[kRsShadowFunc]) - 1);
    c.misc[3] = s.rs[kRsSpecularEnable] ? 1.0f : 0.0f;
}

void FillCombinerConstants(const State& s, DrawConstants& c) {
    for (int i = 0; i < 8; i++) {
        Color(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]);
        Color(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]);
    }
    Color(SimpleState(s, kMPsFinalConstant0), c.pc[16]);
    Color(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
    Color(s.rs[kRsTextureFactor], c.tfactor);
}

constexpr float kGlowBoxTexels = 3.0f;  // console texels across the box each wide tap averages

void D3D12Backend::FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c) {
    c.texsize[i][0] = float(d.width);
    c.texsize[i][1] = float(d.height);
    // the console samples pixels at integer positions, D3D12 half a pixel on: targets are read half a texel back
    if (!stages.rt[i]) return;
    float k = stages.k[i];
    c.texsize[i][2] = -0.5f / (float(d.width) * k);
    c.texsize[i][3] = -0.5f / (float(d.height) * k);
    // a 3 console texel box per tap keeps the console chain's glow width and brightness
    if (stages.wide[i] > 0) {
        float n = std::ceil(kGlowBoxTexels * stages.wide[i] * 0.5f);
        c.spread[i][0] = kGlowBoxTexels / (n * float(d.width) * k);
        c.spread[i][1] = kGlowBoxTexels / (n * float(d.height) * k);
        c.spread[i][2] = n;
    }
}

void D3D12Backend::FillTextureConstants(const State& s, const DrawTextures& stages, DrawConstants& c) {
    for (int i = 0; i < 4; i++) {
        TextureDesc d;
        if (s.textures[size_t(i)] && Describe(s.textures[size_t(i)], d)) FillTexelConstants(i, d, stages, c);
        const auto& t = s.tss[size_t(i)];
        c.bump[i][0] = Bits(t[kTssBumpEnvMat00]);
        c.bump[i][1] = Bits(t[kTssBumpEnvMat01]);
        c.bump[i][2] = Bits(t[kTssBumpEnvMat10]);
        c.bump[i][3] = Bits(t[kTssBumpEnvMat11]);
        c.bumpl[i][0] = Bits(t[kTssBumpEnvLScale]);
        c.bumpl[i][1] = Bits(t[kTssBumpEnvLOffset]);
    }
}

void MatMul(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) {
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
        }
    }
}

// HLSL mul(row vector, matrix) with column major packing wants the transpose
void Transpose(const float* m, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
    }
}

void InverseTranspose3x3(const float* wv, float* n) {
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++) {
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3;
            int r2 = (r + 2) % 3;
            int c1 = (col + 1) % 3;
            int c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
    }
}

// D3DTRANSFORMSTATETYPE indices into s.transforms
constexpr size_t kTsView = 2;
constexpr size_t kTsProjection = 3;
constexpr size_t kTsTexture0 = 16;
constexpr size_t kTsWorld = 256;

void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c) {
    uint32_t gw = size.w;
    uint32_t gh = size.h;
    // world, view, projection, then the viewport inside the target
    float wv[16];
    float wvp[16];
    MatMul(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
    MatMul(wv, s.transforms[kTsProjection].data(), wvp);
    const auto& v = s.viewport;
    float sx = float(v.w) / gw;
    float sy = float(v.h) / gh;
    float ox = (2.0f * (v.x + size.dx) + v.w) / gw - 1;
    float oy = 1 - (2.0f * v.y + v.h) / gh;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul(wvp, vpm, full);
    Transpose(full, c.wvp);
    Transpose(wv, c.wv);
    // normals take the inverse transpose of the upper 3x3
    float n[16] = {};
    InverseTranspose3x3(wv, n);
    Transpose(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose(s.transforms[kTsTexture0 + size_t(t)].data(), c.tm[t]);
}

// D3DLIGHT8 as floats: Type, Diffuse[4], Specular[4], Ambient[4], Position[3], Direction[3], Range, Falloff,
// Attenuation0 to 2, Theta, Phi
constexpr int kLightFloats = 26;
constexpr int kLightDiffuse = 1;
constexpr int kLightSpecular = 5;
constexpr int kLightAmbient = 9;
constexpr int kLightPosition = 13;
constexpr int kLightDirection = 16;
constexpr int kLightRange = 19;
constexpr int kLightFalloff = 20;
constexpr int kLightAttenuation0 = 21;
constexpr int kLightAttenuation1 = 22;
constexpr int kLightAttenuation2 = 23;
constexpr int kLightTheta = 24;
constexpr int kLightPhi = 25;

void LightToView(const std::array<uint32_t, kLightFloats>& l, const float* vm, float (&o)[7][4]) {
    float f[kLightFloats];
    std::memcpy(f, l.data(), sizeof(f));
    for (int j = 0; j < 4; j++) {
        o[0][j] = f[kLightDiffuse + j];
        o[1][j] = f[kLightSpecular + j];
        o[2][j] = f[kLightAmbient + j];
    }
    const float* pos = f + kLightPosition;
    const float* dir = f + kLightDirection;
    for (int j = 0; j < 3; j++) {
        o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
        o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
    }
    o[3][3] = f[kLightRange];
    o[4][3] = f[kLightFalloff];
    o[5][0] = f[kLightAttenuation0];
    o[5][1] = f[kLightAttenuation1];
    o[5][2] = f[kLightAttenuation2];
    o[6][0] = std::cos(f[kLightTheta] * 0.5f);
    o[6][1] = std::cos(f[kLightPhi] * 0.5f);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    // lights to view space
    const float* vm = s.transforms[kTsView].data();
    for (int i = 0; i < 8; i++) {
        if (!((fk.types >> (i * 2)) & 3)) continue;
        LightToView(s.lights[size_t(i)], vm, c.lt[i]);
    }
}

void D3D12Backend::UploadConstants(const State& s, const DrawShaders& sh, const PsoKey& k, const DrawTextures& stages,
                                   GuestExtent size, DrawConstants& c, uint64_t motion_key) {
    // with motion vectors: this frame's constants, then the ones the same draw had last frame (or these again: no motion)
    Alloc vc = Upload(sizeof(s.vsc) * (motion_ ? 2 : 1), 256);
    std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
    if (motion_) {
        auto prev = motion_prev_.find(motion_key);
        std::memcpy(static_cast<uint8_t*>(vc.cpu) + sizeof(s.vsc), prev != motion_prev_.end() ? prev->second.data() : s.vsc.data(), sizeof(s.vsc));
        std::memcpy(motion_cur_[motion_key].data(), s.vsc.data(), sizeof(s.vsc));
    }
    Alloc dc = Upload(sizeof(DrawConstants), 256);
    FillSurfaceConstants(s, size, sh.prog, c);
    FillFogConstants(s, sh.prog, c);
    FillCombinerConstants(s, c);
    // every draw, as on Vulkan: a stage's coordinates are scaled by 1 unless something sets otherwise. Set only with the
    // fixed function transforms, a vertex program's draws sampled with texscale 0, every texel at its corner
    for (int t = 0; t < 4; t++) c.texscale[t][0] = c.texscale[t][1] = c.texscale[t][2] = c.texscale[t][3] = 1.0f;
    if (ext_) ext_->Constants(reinterpret_cast<float(*)[4]>(vc.cpu), c.ext, bound_rt_, k.blend ? k.src : 1);
    FillTextureConstants(s, stages, c);
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c);
        FillLightConstants(s, sh.fk, c);
    }
    // temporal upscaling: the frame's jitter, in clip space of the whole target, for depth-tested draws into a target
    // with motion only: a full screen pass that copies or filters an already jittered frame would move it again
    if (taau_ && bound_rt_ && bound_motion_ && k.zen) {
        const auto j = Jitter(presents_);
        bound_rt_->jit[0] = j[0];  // what Upscale compensates: the frame shown can be one drawn a present earlier
        bound_rt_->jit[1] = j[1];
        c.jitter[0] = 2 * j[0] / float(bound_rt_->w);
        c.jitter[1] = -2 * j[1] / float(bound_rt_->h);
    }
    std::memcpy(dc.cpu, &c, sizeof(c));
    cl_->SetGraphicsRootConstantBufferView(0, vc.gpu);
    cl_->SetGraphicsRootConstantBufferView(1, dc.gpu);
}

// bytes of level 0 a capture lists for a texture: two DXT1 blocks, one DXT3 or DXT5 block, four 32 bit texels
constexpr uint32_t kCapHeadBytes = 16;

// A dumped texture as guest memory holds it at its first bind of the capture, over the span it is uploaded from: how many
// of its levels are all zero and how level 0 begins. tex_<address>.bmp is what the GPU sampled, so the two tell a texture
// the title left zero from bytes the renderer decoded wrong. zero: every level is all zero
std::string GuestTextureBytes(const TextureDesc& d, bool& zero) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    uint32_t zero_levels = 0;
    for (uint32_t l = 0; l < d.levels; l++) {
        const uint8_t* level = p + LevelOffset(d, l);
        if (std::all_of(level, level + LevelSize(d, l), [](uint8_t b) { return b == 0; })) zero_levels++;
    }
    zero = zero_levels == d.levels;
    char text[160];
    snprintf(text, sizeof(text), "fmt %X %s %ux%u levels %u: %u guest bytes, %u of the levels all zero, level 0 begins",
             d.format, Format(d.format).name, d.width, d.height, d.levels, TotalSize(d), zero_levels);
    std::string s = text;
    uint32_t head = std::min(kCapHeadBytes, LevelSize(d, 0));
    for (uint32_t i = 0; i < head; i++) {
        snprintf(text, sizeof(text), " %02X", p[i]);
        s += text;
    }
    return s;
}

void D3D12Backend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        ID3D12Resource* res = stages.res[i];
        TextureDesc d;
        uint32_t header = s.textures[size_t(i)];
        if (!header) continue;
        if (!Describe(header, d)) {
            fprintf(cap_, " | t%d %08X no texture (common %08X)", i, header, kernel::R32(header));
            continue;
        }
        bool tg = targets_.count(SizedTargetKey(d.data, Format(d.format).depth, d.width, d.height));
        fprintf(cap_, " | t%d %08X fmt %X %ux%u%s%s", i, d.data, d.format, d.width, d.height, tg ? " target" : "",
                res ? "" : " unbound");
        if (res && !tg && stages.info[i].kind == kTex2D && cap_seen_.insert(d.data).second) {
            bool zero;
            std::string guest = GuestTextureBytes(d, zero);
            cap_tex_.push_back({res, stages.sv[i].Format, d.data, d.width, d.height, std::move(guest), zero});
        }
    }
}

// s.vsc holds the 192 vertex shader constants in hardware order: D3D register + 96
constexpr int kVsConstants = 192;
constexpr int kVsConstantBias = 96;

void D3D12Backend::CaptureInputs(const State& s, const Assembled& a, const DrawConstants& c) {
    fprintf(cap_, "\n     verts");
    uint32_t n = 0;
    for (int r = 0; r < 16; r++) n += (a.regs >> r) & 1;
    for (size_t v = 0; v < std::min<size_t>(4, n ? a.vertices.size() / (n * 4) : 0); v++) {
        fprintf(cap_, " [");
        for (uint32_t k = 0; k < n * 4; k++) fprintf(cap_, " %g", a.vertices[v * n * 4 + k]);
        fprintf(cap_, " ]");
    }
    for (int r = 0; r < kVsConstants; r++) {
        const auto& v = s.vsc[r];
        if (v[0] || v[1] || v[2] || v[3]) {
            fprintf(cap_, "\n     c%d %g %g %g %g", r - kVsConstantBias, v[0], v[1], v[2], v[3]);
        }
    }
    fprintf(cap_, "\n     pc");
    for (size_t r = 0; r < std::size(c.pc); r++) {
        fprintf(cap_, " (%.3f %.3f %.3f %.3f)", c.pc[r][0], c.pc[r][1], c.pc[r][2], c.pc[r][3]);
    }
}

// the draw's line: its state, then its textures
void D3D12Backend::CaptureDraw(const State& s, uint32_t prim, uint32_t count, const PsoKey& k, const DrawConstants& c,
                               const DrawTextures& stages) {
    fprintf(cap_,
            "%04u draw rt %08X ds %08X prim %u count %u vs %08X ps %08X blend %u %X %X zen %u %X zwrite %u "
            "zbias %d %.2f cull %u cw %X c0 %.3f %.3f %.3f %.3f sten %u %X %X %X atest %.0f %.0f",
            cap_i_++, s.rt.data, bound_ds_ ? s.zs.data : 0, prim, count, s.vs_handle, s.ps ? s.ps->handle : 0, k.blend,
            k.src, k.dst, k.zen, k.zfunc, k.zwrite, k.zbias, k.zslope, k.cull, k.wmask, c.pc[0][0], c.pc[0][1],
            c.pc[0][2], c.pc[0][3], k.sten, k.sfunc, k.smask, k.spass, c.misc[1], c.misc[0]);
    CaptureTextures(s, stages);
}

// small draws, and every draw while XBE_CAPTURE_PROBE is on: their inputs and constants; then ends the draw's line
void D3D12Backend::EndDrawCapture(const State& s, const Assembled& a, uint32_t count, const DrawConstants& c) {
    if (count <= kQuadVertices || probe_rb_) CaptureInputs(s, a, c);
    fputc('\n', cap_);
}

// each shader's file once, as translated; every draw names the ones it used
void D3D12Backend::CaptureShader(const char* kind, uint64_t key, const std::string& src) {
    char name[48];
    snprintf(name, sizeof(name), "%s_%016llX.hlsl", kind, (unsigned long long)key);
    if (cap_sh_.insert(key).second) {
        if (FILE* f = _wfopen((cap_dir_ / name).c_str(), L"w")) {
            fwrite(src.data(), 1, src.size(), f);
            fclose(f);
        }
    }
    fprintf(cap_, "     %s\n", name);
}

void D3D12Backend::CaptureShaders(const State& s, const Assembled& a, const DrawShaders& sh, const PixelKey& pk) {
    std::string src = VertexHlsl(s, a, sh);
    CaptureShader("vs", sh.vkey, sh.quad ? QuadHlsl(std::move(src)) : src);
    CaptureShader("ps", sh.pkey, PixelHlsl(pk));
}

D3D12_SRV_DIMENSION NullViewDimension(uint8_t kind) {
    if (kind == kTexCube) return D3D12_SRV_DIMENSION_TEXTURECUBE;
    if (kind == kTex3D) return D3D12_SRV_DIMENSION_TEXTURE3D;
    return D3D12_SRV_DIMENSION_TEXTURE2D;
}

// A small draw whose every float2 input lies in 0..1: sprites, HUD pieces, text, full screen passes. The console's
// pixel centres sample such a quad from its first texel to half a texel short of its far edge; upscaled, the far
// edge's last half texel is drawn too, and wrapped it blends in the opposite edge (thin dark lines on HUD sprites).
// Clamped, it takes the edge texel instead, which a wrapped texture used once over 0..1 has there anyway.
bool UnitTexcoords(const Assembled& a) {
    constexpr float kLo = -1e-4f;
    constexpr float kHi = 1.0001f;
    constexpr uint32_t kSmallDrawVertices = 4096;  // most vertices a small draw has
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > kSmallDrawVertices) return false;
    bool any = false;
    for (int r = 0; r < 16; r++) {
        const VertexElement& e = a.elements[size_t(r)];
        if (!(a.regs >> r & 1) || e.format != DXGI_FORMAT_R32G32_FLOAT) continue;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        for (uint32_t v = 0; v < a.vertex_count; v++) {
            float uv[2];
            std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
            if (!(uv[0] >= kLo && uv[0] <= kHi && uv[1] >= kLo && uv[1] <= kHi)) return false;
        }
        any = true;
    }
    return any;
}

// One input register's texcoord rect over an unindexed draw's vertices, in the units the guest
// wrote them (texels for a linear texture, 0..1 otherwise). False when the vertices cannot be
// read safely, so the stage keeps its unclamped sampling.
bool TexcoordRect(const Assembled& a, int reg, float lo[2], float hi[2]) {
    constexpr uint32_t kSmallDrawVertices = 4096;  // most vertices a small draw has
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > kSmallDrawVertices) return false;
    if (!(a.regs >> reg & 1)) return false;
    const VertexElement& e = a.elements[size_t(reg)];
    if (e.format != DXGI_FORMAT_R32G32_FLOAT && e.format != DXGI_FORMAT_R32G32B32A32_FLOAT) return false;
    const VertexBuffer& vb = a.buffers[e.buffer];
    if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
    const uint32_t in_buffer = vb.bytes / vb.stride;
    lo[0] = lo[1] = 3.4028235e38f;
    hi[0] = hi[1] = -3.4028235e38f;
    auto read = [&](uint32_t v) {
        float uv[2];
        std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
        if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) return false;
        lo[0] = std::min(lo[0], uv[0]);
        lo[1] = std::min(lo[1], uv[1]);
        hi[0] = std::max(hi[0], uv[0]);
        hi[1] = std::max(hi[1], uv[1]);
        return true;
    };
    if (!a.indices.empty()) {
        if (a.indices.size() > 3 * kSmallDrawVertices) return false;
        for (uint32_t idx : a.indices) {
            if (idx >= in_buffer || !read(idx)) return false;
        }
    } else {
        for (uint32_t v = 0; v < a.vertex_count; v++)
            if (!read(v)) return false;
    }
    return hi[0] > lo[0] && hi[1] > lo[1];
}

// Per stage, the draw's own texcoord rect inset by half a texel, for the pixel shader's uvclamp:
// a sprite or glyph drawn from one cell of an atlas (the 512x512 font atlas is the menu case)
// must not blend the texels past its cell at render scale, where the edge pixels land between
// texel centres instead of on them as they do on the console. Only single-quad draws qualify:
// one quadlist of four vertices, a single-level 2D stage, and a texcoord register that is
// certain - the fixed pipeline's set register, or a programmable draw with exactly one
// float texcoord register past the position (this title's 2D shader reads it from v4 and
// copies it to oT0 untransformed, vs_34D65A7B2F448866 in the menu capture; a draw with more
// candidates, like the wheel's fan triangles, could be reading any of them, so it is left
// alone). Tiled coordinates (outside the texture), render-target stages (their own
// texsize.zw correction applies) and shadow stages keep exactly the sampling they had.
void FillUvRectConstants(const State& s, uint32_t prim, uint32_t count, const Assembled& a, const DrawShaders& sh,
                         const DrawTextures& stages, DrawConstants& c) {
    // XBE_NO_UVRECT=1: leave every stage unclamped, for bisecting a seam against the stock sampling
    static const bool kOff = std::getenv("XBE_NO_UVRECT") != nullptr;
    if (kOff) return;
    constexpr uint32_t kPrimQuadList = 8;  // D3DPT_QUADLIST: the 2D sprite system's one quad
    if (prim != kPrimQuadList || count != 4 || a.vertex_count != 4) return;

    int candidate = -1;
    if (!sh.prog) {
        candidate = -2;  // per stage below: the fixed pipeline's texcoord set register
    } else {
        for (int r = 1; r < 16; r++) {
            if (!(a.regs >> r & 1)) continue;
            const VertexElement& e = a.elements[size_t(r)];
            if (e.format != DXGI_FORMAT_R32G32_FLOAT && e.format != DXGI_FORMAT_R32G32B32A32_FLOAT) continue;
            if (candidate >= 0) return;  // a second float register: no longer certain which is read
            candidate = r;
        }
        if (candidate < 0) return;
    }

    for (int i = 0; i < 4; i++) {
        if (!stages.res[i] || stages.rt[i] || stages.info[i].kind != kTex2D || stages.info[i].shadow ||
            (stages.info[i].flags & kTexWide) || !s.textures[size_t(i)])
            continue;
        TextureDesc d;
        if (!Describe(s.textures[size_t(i)], d) || !d.width || !d.height || d.levels != 1) continue;
        // generated texture coordinates are not the input's rect in the shader's space
        if (!sh.prog && ((sh.fk.tex[i] >> 4) & 7)) continue;
        const int reg = candidate >= 0 ? candidate : 9 + int(sh.fk.tex[i] & 3);
        float lo[2], hi[2];
        if (!TexcoordRect(a, reg, lo, hi)) continue;
        const float w = float(d.width), h = float(d.height);
        // inset by half a texel: the sample range is the rect's edge texel centres, as on the console
        constexpr float kInset = 0.5f;
        float l, t, r, b;
        if (stages.info[i].rect) {  // texel units: the rect's edge texels are lo..hi-1
            if (lo[0] < -0.5f || lo[1] < -0.5f || hi[0] > w + 0.5f || hi[1] > h + 0.5f) continue;
            l = (lo[0] + kInset) / w;
            r = (hi[0] - kInset) / w;
            t = (lo[1] + kInset) / h;
            b = (hi[1] - kInset) / h;
        } else {  // 0..1 over the whole texture
            if (lo[0] < -1e-4f || lo[1] < -1e-4f || hi[0] > 1.0001f || hi[1] > 1.0001f) continue;
            l = lo[0] + kInset / w;
            r = hi[0] - kInset / w;
            t = lo[1] + kInset / h;
            b = hi[1] - kInset / h;
        }
        if (r <= l) { l = r = (l + r) * 0.5f; r += 1e-7f; }
        if (b <= t) { t = b = (t + b) * 0.5f; b += 1e-7f; }
        c.uvrect[i][0] = l;
        c.uvrect[i][1] = t;
        c.uvrect[i][2] = r;
        c.uvrect[i][3] = b;
    }
}

// a stage without a texture gets a null view of its kind; the samplers read the views after
void D3D12Backend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, DrawTextures& stages) {
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[i];
        if (!stages.res[i]) {
            sv.ViewDimension = NullViewDimension(stages.info[i].kind);
            sv.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
        }
        dev_->CreateShaderResourceView(stages.res[i], &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), slot, srv_inc_));
    uint32_t samplers = EnsureStageSamplers(s, stages, UnitTexcoords(a));
    cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), samplers, smp_inc_));
}

// viewport covers the target, the guest viewport is in the shader; scissor clips to it
D3D12_RECT D3D12Backend::SetViewportScissor(const State& s, GuestExtent size) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    D3D12_VIEWPORT vp{0, 0, W, H, 0, 1};
    cl_->RSSetViewports(1, &vp);
    float sc = W / size.w, sy = H / size.h;  // separate: a full-width frame target is wider than it is tall
    LONG x0 = LONG((s.viewport.x + size.dx) * sc);
    LONG y0 = LONG(s.viewport.y * sy);
    LONG x1 = LONG((s.viewport.x + s.viewport.w + size.dx) * sc);
    LONG y1 = LONG((s.viewport.y + s.viewport.h) * sy);
    if (s.scissor_count) {
        x0 = std::max(x0, LONG((s.scissors[0] + size.dx) * sc));
        y0 = std::max(y0, LONG(s.scissors[1] * sy));
        x1 = std::min(x1, LONG((s.scissors[2] + size.dx) * sc));
        y1 = std::min(y1, LONG(s.scissors[3] * sy));
    }
    // the widened frame: what reaches the console frame's sides reaches the target's, or the extra width the
    // geometry now covers would be clipped away again
    if (size.dx != 0) {
        if (x0 <= LONG(size.dx * sc)) x0 = 0;
        if (x1 >= LONG((float(size.w) - size.dx) * sc)) x1 = LONG(W);
    }
    D3D12_RECT rect{std::clamp<LONG>(x0, 0, LONG(W)), std::clamp<LONG>(y0, 0, LONG(H)),
                    std::clamp<LONG>(x1, 0, LONG(W)), std::clamp<LONG>(y1, 0, LONG(H))};
    cl_->RSSetScissorRects(1, &rect);
    return rect;
}

void D3D12Backend::SetBlendFactorStencilRef(const State& s) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    cl_->OMSetBlendFactor(bf);
    cl_->OMSetStencilRef(SimpleState(s, kMStencilRef) & 0xFF);
}

D3D_PRIMITIVE_TOPOLOGY PrimitiveTopology(const Assembled& a) {
    if (a.topology == Topology::Points) return D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
    if (a.topology == Topology::Lines) {
        return a.strip ? D3D_PRIMITIVE_TOPOLOGY_LINESTRIP : D3D_PRIMITIVE_TOPOLOGY_LINELIST;
    }
    return a.strip ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
}

// false when a buffer got no upload memory (logged by Upload): the draw is skipped
bool D3D12Backend::UploadVertexBuffers(const Assembled& a) {
    D3D12_VERTEX_BUFFER_VIEW vbv[16];
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        if (!vb.cpu) return false;
        std::memcpy(vb.cpu, b.src, b.bytes);
        vbv[i] = {vb.gpu, b.bytes, b.stride};
    }
    cl_->IASetVertexBuffers(0, a.buffer_count, vbv);
    return true;
}

void D3D12Backend::DrawGeometry(const Assembled& a) {
    if (!UploadVertexBuffers(a)) return;
    cl_->IASetPrimitiveTopology(PrimitiveTopology(a));
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
        Alloc ib = Upload(ibytes, 4);
        if (!ib.cpu) return;
        std::memcpy(ib.cpu, a.index_src, ibytes);
        D3D12_INDEX_BUFFER_VIEW ibv{ib.gpu, ibytes, a.index16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
        cl_->IASetIndexBuffer(&ibv);
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
}

// calls the extension's EndDraw on every return from Draw once made
struct DrawEnd {
    Extension* e;
    ~DrawEnd() {
        if (e) e->EndDraw();
    }
};

// Assemble, timed and counted
bool D3D12Backend::AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count,
                                const uint8_t* indices, Assembled& a) {
    auto perf_t = PerfClock::now();
    bool assembled = Assemble(s, prim, start, count, indices, a);
    g_perf.assemble += PerfMs(perf_t);
    g_perf.verts += a.vertex_count;
    g_perf.raw += a.vertices.empty();
    return assembled;
}

void D3D12Backend::SkippedDraw(const State& s, uint32_t prim, uint32_t count, const char* why) {
    if (cap_) {
        fprintf(cap_, "%04u draw skipped, %s: rt %08X prim %u count %u vs %08X ps %08X\n", cap_i_++, why, s.rt.data, prim,
                count, s.vs_handle, s.ps ? s.ps->handle : 0);
    }
    LOG_FIRST(16, "d3d12: draw skipped, %s: rt %08X prim %u count %u vs %08X", why, s.rt.data, prim, count, s.vs_handle);
}

void D3D12Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    PerfScope perf_draw{g_perf.draw};
    g_perf.draws++;
    if (cap_) CapStep(s.rt);
    if (DepthCopy(s)) return;
    DrawEnd draw_end{ext_};
    if (ext_) ext_->BeginDraw(s);
    Assembled& a = asm_;
    if (!AssembleDraw(s, prim, start, count, indices, a)) {
        if (count) SkippedDraw(s, prim, count, "nothing to assemble");
        return;
    }
    // past the ring every upload is a buffer of its own: seconds lost on a frame that draws a whole level once
    if (CurrentFrame().used > kUploadSize - kUploadReserve) Submit(true);
    {
        PerfScope perf_targets{g_perf.tgt};
        if (!BindTargets(s)) return SkippedDraw(s, prim, count, "no target");
        if (ext_ && ext_->Bound(*this, s, bound_rt_, bound_ds_, a.pretransformed) && !BindTargets(s)) {
            return SkippedDraw(s, prim, count, "no target");
        }
    }

    // vertex shader
    DrawShaders sh;
    {
        PerfScope perf_pso{g_perf.pso};
        sh = ClassifyShaders(s, a, count);
        if (sh.prog) EnsureProgramHash(s);
        sh.vkey = VertexKey(s, a, sh);
        EnsureVertexShader(s, a, sh);
    }
    // stage textures, then the pixel shader made for them
    DrawTextures stages;
    if (!BindStageTexturesAndTargets(s, stages)) return SkippedDraw(s, prim, count, "no target");
    PsoKey k;
    PixelKey pk;
    ID3D12PipelineState* pso = nullptr;
    {
        PerfScope perf_pso{g_perf.pso};
        pk = MakePixelKey(s, stages.info);
        pk.quad = sh.quad;
        // as on Vulkan: a blended draw that writes depth (the game's flattened shadow meshes, one plane at one
        // depth) rounds its depth to the console's integer steps, so the LESS test rejects every later triangle
        // over a shaded pixel and overlaps darken once. Interpolated depths otherwise land on different D24 steps
        // and the overlaps darkened again in a speckle
        pk.console_depth = bound_ds_ && s.rs[kRsZEnable] && SimpleState(s, kMZWriteEnable) &&
                           SimpleState(s, kMBlendEnable) && s.zscale >= 1.0f && s.zscale <= 16777215.0f;
        sh.pkey = Hash(&pk, sizeof(pk));
        EnsurePixelShader(pk, sh);
        if (!sh.vs_code || !sh.ps_code) return SkippedDraw(s, prim, count, "no shader");
        BuildPipelineKey(s, a, sh.vh, sh.ph, k);
        k.samples = bound_samples_;
        k.motion = bound_motion_;
        pso = EnsurePipeline(k, sh.vs_code, sh.ps_code);
    }
    if (!pso) return SkippedDraw(s, prim, count, "no pipeline");
    cl_->SetPipelineState(pso);

    // constants
    GuestExtent size = BoundExtent(bound_rt_ ? s.rt : s.zs);
    DrawConstants c{};
    FillUvRectConstants(s, prim, count, a, sh, stages, c);
    {
        PerfScope perf_consts{g_perf.consts};
        UploadConstants(s, sh, k, stages, size, c, motion_ ? MotionKey(s, prim, start, count) : 0);
    }

    if (cap_) {
        CaptureDraw(s, prim, count, k, c, stages);
        EndDrawCapture(s, a, count, c);
        CaptureShaders(s, a, sh, pk);
    }

    // texture views and samplers, viewport and scissor, blend factor and stencil reference
    D3D12_RECT scissor;
    {
        PerfScope perf_views{g_perf.views};
        SetTextureViewsAndSamplers(s, a, stages);
        scissor = SetViewportScissor(s, size);
        SetBlendFactorStencilRef(s);
    }

    // geometry
    // a visibility test counts the pixels its draws pass while count enable is set
    uint32_t vis_slot = UINT32_MAX;
    if (vis_q_ && SimpleState(s, kMCountEnable)) {
        vis_slot = NextVisSlot();
        cl_->BeginQuery(vis_q_.Get(), D3D12_QUERY_TYPE_OCCLUSION, vis_slot);
    }
    { PerfScope perf_geom{g_perf.geom}; DrawGeometry(a); }
    if (vis_slot != UINT32_MAX) {
        cl_->EndQuery(vis_q_.Get(), D3D12_QUERY_TYPE_OCCLUSION, vis_slot);
        cl_->ResolveQueryData(vis_q_.Get(), D3D12_QUERY_TYPE_OCCLUSION, vis_slot, 1, vis_rb_.Get(),
                              vis_slot * sizeof(uint64_t));
        vis_counted_.push_back(vis_slot);
    }
    if (cap_ && bound_rt_ && ProbeTarget(*bound_rt_, false)) ProbeCover(k, sh, a, pso, scissor);
}

// a guest rect scaled to the target and clamped to it; the frame target is wider than the console's frame, so
// the rect moves to its centre and one that spans the console's frame spans the widened target
D3D12_RECT ScaledRect(const Target& t, int x0, int y0, int x1, int y1) {
    float gw = float(t.gw) + t.dx * 2;
    float sc = float(t.w) / gw, sy = float(t.h) / float(t.gh);
    LONG rx0 = LONG((x0 + t.dx) * sc);
    LONG rx1 = LONG((x1 + t.dx) * sc);
    if (t.dx != 0) {
        if (x0 <= 0) rx0 = 0;
        if (x1 >= int(t.gw)) rx1 = LONG(t.w);
    }
    return {std::clamp<LONG>(rx0, 0, t.w), std::clamp<LONG>(LONG(y0 * sy), 0, t.h),
            std::clamp<LONG>(rx1, 0, t.w), std::clamp<LONG>(LONG(y1 * sy), 0, t.h)};
}

// rs: the rects buffer, reused across targets
void D3D12Backend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs) {
    rs.clear();
    if (c.count && c.rects) {
        for (uint32_t i = 0; i < c.count; i++) {
            int32_t r[4];
            std::memcpy(r, c.rects + size_t(i) * sizeof(r), sizeof(r));
            rs.push_back(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        rs.push_back(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    if (t.depth) {
        D3D12_CPU_DESCRIPTOR_HANDLE dh = DrawView(t, SamplesFor(nullptr, &t) > 1);
        D3D12_CLEAR_FLAGS cf = D3D12_CLEAR_FLAGS(((c.flags & kClearZ) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                                                 ((c.flags & kClearStencil) ? D3D12_CLEAR_FLAG_STENCIL : 0));
        cl_->ClearDepthStencilView(dh, cf, HostDepth(std::clamp(c.z, 0.0f, 1.0f)),
                                   UINT8(c.stencil), UINT(rs.size()), rs.data());
    } else {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        D3D12_CPU_DESCRIPTOR_HANDLE rh = DrawView(t, SamplesFor(&t, nullptr) > 1);
        float col[4];
        Color(c.color, col);
        for (int i = 0; t.range != 1 && i < 3; i++) col[i] /= t.range;
        cl_->ClearRenderTargetView(rh, col, UINT(rs.size()), rs.data());
        if (t.mv) {  // a cleared pixel has not moved
            Transition(t.mv.Get(), t.mv_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
            float zero[4] = {0, 0, 0, 0};
            cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.mv_view, rtv_inc_), zero, UINT(rs.size()), rs.data());
        }
    }
    t.drawn = true;
}

void D3D12Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                         uint32_t stencil) {
    PerfScope perf_clear{g_perf.clear};
    if (cap_) {
        CapStep(s.rt);
        fprintf(cap_, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", cap_i_++, s.rt.data, s.zs.data, flags,
                color, z);
    }
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(rt ? s.rt : s.zs, gw, gh);
    std::vector<D3D12_RECT> rs;
    ClearArgs c{.count = count, .rects = rects, .flags = flags, .color = color, .z = z, .stencil = stencil};
    for (Target* t : {rt, ds}) {
        if (t) ClearTarget(*t, s, c, rs);
    }
    if (cap_ && rt) ProbeTarget(*rt, true);
}

// CopyRects' guest lists: src_rects RECTs, dst_points POINTs, all int32
constexpr uint32_t kGuestRectBytes = 16;
constexpr uint32_t kRectLeft = 0;
constexpr uint32_t kRectTop = 4;
constexpr uint32_t kRectRight = 8;
constexpr uint32_t kRectBottom = 12;
constexpr uint32_t kGuestPointBytes = 8;
constexpr uint32_t kPointX = 0;
constexpr uint32_t kPointY = 4;

struct GuestRect {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
};

struct GuestPoint {
    int32_t x;
    int32_t y;
};

GuestRect ReadGuestRect(uint32_t rects, uint32_t i) {
    uint32_t r = rects + i * kGuestRectBytes;
    GuestRect g;
    g.left = int32_t(kernel::R32(r + kRectLeft));
    g.top = int32_t(kernel::R32(r + kRectTop));
    g.right = int32_t(kernel::R32(r + kRectRight));
    g.bottom = int32_t(kernel::R32(r + kRectBottom));
    return g;
}

GuestPoint ReadGuestPoint(uint32_t points, uint32_t i) {
    uint32_t p = points + i * kGuestPointBytes;
    GuestPoint g;
    g.x = int32_t(kernel::R32(p + kPointX));
    g.y = int32_t(kernel::R32(p + kPointY));
    return g;
}

// a drawn copy's rect in guest pixels: the source corners and where it lands
struct DrawnRect {
    float x0 = 0;
    float y0 = 0;
    float x1 = 0;
    float y1 = 0;
    float dx = 0;
    float dy = 0;
};

// without dst_points the rect lands where it is
DrawnRect ReadDrawnRect(uint32_t src_rects, uint32_t dst_points, uint32_t i) {
    GuestRect g = ReadGuestRect(src_rects, i);
    DrawnRect r;
    r.x0 = float(g.left);
    r.y0 = float(g.top);
    r.x1 = float(g.right);
    r.y1 = float(g.bottom);
    r.dx = r.x0;
    r.dy = r.y0;
    if (dst_points) {
        GuestPoint p = ReadGuestPoint(dst_points, i);
        r.dx = float(p.x);
        r.dy = float(p.y);
    }
    return r;
}

// a guest coordinate read as unsigned, times the host scale
UINT ScaleUnsigned(int32_t v, float sc) { return UINT(uint32_t(v) * sc); }

// a drawn copy's taps round down a ratio a hair over a whole number
constexpr float kTapsSlack = 1e-3f;

// one Blit per rect: for formats that differ
void D3D12Backend::CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                              Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    uint32_t samples = SamplesFor(&dst_t, nullptr);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = DrawView(dst_t, samples > 1);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    float src_scale = float(src_t.w) / src_t.gw;
    float dst_scale = float(dst_t.w) / dst_t.gw;
    float src_scale_y = float(src_t.h) / src_t.gh;  // a full-width frame target's x and y scales differ
    float dst_scale_y = float(dst_t.h) / dst_t.gh;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        float whole_w = float(std::min(src_t.gw, dst_t.gw));
        float whole_h = float(std::min(src_t.gh, dst_t.gh));
        DrawnRect r{.x0 = 0, .y0 = 0, .x1 = whole_w, .y1 = whole_h};
        if (listed) r = ReadDrawnRect(l.src_rects, l.dst_points, i);
        if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
        D3D12_VIEWPORT vp{r.dx * dst_scale, r.dy * dst_scale_y, (r.x1 - r.x0) * dst_scale, (r.y1 - r.y0) * dst_scale_y,
                          0, 1};
        LONG right = std::min(LONG(vp.TopLeftX + vp.Width), LONG(dst_t.w));
        LONG bottom = std::min(LONG(vp.TopLeftY + vp.Height), LONG(dst_t.h));
        D3D12_RECT scissor{LONG(vp.TopLeftX), LONG(vp.TopLeftY), right, bottom};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        cl_->RSSetViewports(1, &vp);
        cl_->RSSetScissorRects(1, &scissor);
        float uv[4] = {r.x0 / src_t.gw, r.y0 / src_t.gh, (r.x1 - r.x0) / src_t.gw, (r.y1 - r.y0) / src_t.gh};
        uint32_t taps = uint32_t(std::ceil(std::max(src_scale / dst_scale, 1.0f) - kTapsSlack));
        float mul = 1 / dst_t.range;
        BlitOptions o{.alpha = true, .taps = taps, .mul = mul, .rtv = dst_t.fmt, .samples = samples};
        Blit(src_res, src_t.fmt, uv, o);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

// one CopyTextureRegion per rect, clamped to both targets
void D3D12Backend::CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                                Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{dst_t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{src_res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    float src_scale = float(src_t.w) / src_t.gw;
    float dst_scale = float(dst_t.w) / dst_t.gw;
    float src_scale_y = float(src_t.h) / src_t.gh;  // a full-width frame target's x and y scales differ
    float dst_scale_y = float(dst_t.h) / dst_t.gh;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        D3D12_BOX b{0, 0, 0, std::min(src_t.w, dst_t.w), std::min(src_t.h, dst_t.h), 1};
        uint32_t dx = 0;
        uint32_t dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            // the source box is in the source's texels, the destination point in the destination's:
            // scaling the box by dst_scale read the wrong region whenever the two scales differed
            b.left = ScaleUnsigned(r.left, src_scale);
            b.top = ScaleUnsigned(r.top, src_scale_y);
            b.right = std::min(ScaleUnsigned(r.right, src_scale), src_t.w);
            b.bottom = std::min(ScaleUnsigned(r.bottom, src_scale_y), src_t.h);
            dx = ScaleUnsigned(r.left, dst_scale);
            dy = ScaleUnsigned(r.top, dst_scale_y);
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = ScaleUnsigned(p.x, dst_scale);
                dy = ScaleUnsigned(p.y, dst_scale_y);
            }
        }
        if (b.right <= b.left || b.bottom <= b.top || dx >= dst_t.w || dy >= dst_t.h) continue;
        b.right = std::min<UINT>(b.right, b.left + dst_t.w - dx);
        b.bottom = std::min<UINT>(b.bottom, b.top + dst_t.h - dy);
        cl_->CopyTextureRegion(&dl, dx, dy, 0, &sl, &b);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

void D3D12Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points) {
    PerfScope perf_copy{g_perf.copy};
    Target* src_t = FindTarget(src, false);
    if (cap_) {
        const char* from = "memory";
        if (src_t) from = src_t->drawn ? "target" : "idle target";
        fprintf(cap_, "%04u copy %08X %s to %08X\n", cap_i_++, src.data, from, dst.data);
    }
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "d3d12: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Resolve(*src_t);
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points};
    if (src_t->fmt != dst_t->fmt || dst_t->ms) {
        // formats differ: drawn across. A multisampled destination too: a copy into res would be lost at its next resolve
        CopyByDraw(*src_t, src_t->res.Get(), src_t->state, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, src_t->res.Get(), src_t->state, *dst_t, l);
    if (cap_) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_i_, dst_t->data);
        CapSave(*dst_t, name);
    }
}

void D3D12Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::NativeWindowHandle());
    RECT rc;
    GetClientRect(hwnd, &rc);
    uint32_t w = std::max<LONG>(rc.right - rc.left, 1);
    uint32_t h = SwapHeight(hwnd, rc);
    // remade for a new HDR setting too, and while HDR is wanted for the window's display; with HDR off only a new size
    // gets past here, as before
    app::HdrMode want = app::HdrWanted();
    bool same = w == bb_w_ && h == bb_h_ && want == hdr_wanted_;
    if (same && (want == app::HdrMode::Off || !DisplayChanged(hwnd))) return;
    Flush();
    for (auto& f : frames_) {
        if (f.fence) WaitFence(f.fence);
    }
    for (auto& b : bb_) b.Reset();
    RemakeSwap(hwnd, w, h, want);
    CreateBackBufferViews();
    bb_w_ = w;
    bb_h_ = h;
}

// The back buffer's height for a window whose client area is `client`: the client's, except a row short when the
// client covers its whole monitor (borderless, or a window as large as the display). A swap chain the size of the
// monitor is promoted by Windows to independent flip, and on some drivers that switch stalls presents: about 8
// frames in, Present blocks for some 2 s, then frame 9 waits on a back buffer that doesn't come back until
// WaitFence's watchdog resizes the window, about 5 s in all (6 of 20 windowed 1920x1080 starts and 4 of
// 21 borderless on one machine, none on Vulkan). A row short, the desktop compositor keeps drawing the window and
// that switch never happens (0 in 60 such starts, and 90 s runs). The window itself still covers the monitor, so the
// taskbar stays hidden (a window a pixel short shows it); the missing bottom row is black (DXGI_SCALING_NONE).
// The cost: a composed window gets neither independent flip's tearing (V-sync off can't tear at full screen) nor
// variable refresh in borderless, which matters on a high-refresh or VRR display; the title's own frame lock (30
// or 60) keeps it from running past 60 either way, and switching to a full buffer later would only move the stall.
uint32_t D3D12Backend::SwapHeight(HWND hwnd, const RECT& client) {
    const LONG w = client.right - client.left, h = client.bottom - client.top;
    MONITORINFO mi{sizeof mi};
    if (h > 1 && GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mi) &&
        w >= mi.rcMonitor.right - mi.rcMonitor.left && h >= mi.rcMonitor.bottom - mi.rcMonitor.top)
        return uint32_t(h - 1);
    return uint32_t(std::max<LONG>(h, 1));
}

// the window went to another monitor, or DXGI's displays changed since display_ was read (HDR switched in Windows, a
// display plugged, moved or set to another mode): Microsoft's Advanced Color guide has a desktop render loop ask
// IsCurrent each frame for that. A factory already stale when display_ was read (no fresh one could be made) is not.
bool D3D12Backend::DisplayChanged(HWND hwnd) const {
    if (MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) != window_monitor_) return true;
    return display_current_ && !display_factory_->IsCurrent();
}

// the swap chain, its back buffers released, remade w x h in the format and colour space the HDR setting and the
// window's display ask for: on always tries HDR, auto on a display Windows runs in HDR. A step failing leaves it SDR,
// saying why. With HDR off this is the ResizeBuffers it always was, the display only looked at.
void D3D12Backend::RemakeSwap(HWND hwnd, uint32_t w, uint32_t h, app::HdrMode want) {
    hdr_wanted_ = want;
    ReleaseComposite();
    bool known = QueryDisplay(hwnd);
    bool pq = known && IsPq(display_.ColorSpace);
    UINT flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0;
    const char* why = want == app::HdrMode::Off ? "turned off in settings"
                      : known                   ? "this display is SDR or has HDR off in Windows"
                                                : "the display could not be queried";
    HRESULT hr = S_OK;
    UINT support = 0;
    hdr_ = false;
    if (want == app::HdrMode::On || (want == app::HdrMode::Auto && pq)) {
        if (!MakeComposite(w, h)) {
            why = "the HDR pass could not be set up";
        } else if (FAILED(hr = swap_->ResizeBuffers(kFrames, w, h, kHdrFormat, flags))) {
            why = "the HDR swap chain could not be made";
        } else if (FAILED(hr = swap_->CheckColorSpaceSupport(kHdrSpace, &support)) ||
                   !(support & DXGI_SWAP_CHAIN_COLOR_SPACE_SUPPORT_FLAG_PRESENT) ||
                   FAILED(hr = swap_->SetColorSpace1(kHdrSpace))) {
            why = "the swap chain refused the HDR colour space";
        } else {
            hdr_ = space_set_ = true;
        }
    }
    hdr_sdr_ = hdr_ && known && !pq;
    if (!hdr_) {
        ReleaseComposite();
        swap_->ResizeBuffers(kFrames, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, flags);
        // set back explicitly: ResizeBuffers is not documented to undo what SetColorSpace1 set
        if (space_set_ && SUCCEEDED(swap_->SetColorSpace1(DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709))) space_set_ = false;
    }
    ReportOutput(want, known, why, hr);
}

// sdr_'s view back to the pool, the texture released with the frame as a target's is
void D3D12Backend::ReleaseComposite() {
    if (!sdr_) return;
    free_rtv_.push_back(sdr_view_);
    CurrentFrame().garbage.push_back(std::move(sdr_));
}

// the window's display as DXGI describes it now, into display_: the swap chain's containing output while the factory
// that made the swap chain is current (CurrentFactory), else the output showing the window's monitor; false, display_
// zero, when there is none
bool D3D12Backend::QueryDisplay(HWND hwnd) {
    window_monitor_ = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
    display_factory_ = CurrentFactory();
    display_current_ = display_factory_->IsCurrent();
    ComPtr<IDXGIOutput> out;
    if (display_factory_ == factory_.Get()) swap_->GetContainingOutput(&out);
    if (!out) out = FindOutput(display_factory_, window_monitor_);
    ComPtr<IDXGIOutput6> o6;
    if (out && SUCCEEDED(out.As(&o6)) && SUCCEEDED(o6->GetDesc1(&display_))) return true;
    display_ = {};
    return false;
}

// a factory whose outputs describe the displays as they are. DXGI keeps output descriptions in the factory, and once
// IsCurrent turns false its outputs, the swap chain's containing output among them, describe the displays as they
// were; Microsoft's Advanced Color guide reads them from a fresh factory then, where remaking the swap chain for a
// fresh containing output would blank the screen. factory_ stays: the device and the swap chain came from it.
IDXGIFactory1* D3D12Backend::CurrentFactory() {
    if (factory_->IsCurrent()) return factory_.Get();
    if (!outputs_ || !outputs_->IsCurrent()) {
        outputs_.Reset();
        CreateDXGIFactory2(0, IID_PPV_ARGS(&outputs_));
    }
    return outputs_ ? outputs_.Get() : factory_.Get();
}

// sdr_ w x h with its view, HDR output's pipeline made first: false when any of them cannot be
bool D3D12Backend::MakeComposite(uint32_t w, uint32_t h) {
    if (!EnsurePassPipeline(kHdrHlsl, "psmain", kHdrFormat, -1) || free_rtv_.empty()) return false;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(kBgra, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = kBgra;
    cv.Color[3] = 1;  // Compose's black
    sdr_state_ = D3D12_RESOURCE_STATE_RENDER_TARGET;
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, sdr_state_, &cv, IID_PPV_ARGS(&sdr_)))) {
        return false;
    }
    sdr_view_ = free_rtv_.back();
    free_rtv_.pop_back();
    dev_->CreateRenderTargetView(sdr_.Get(), nullptr, Cpu(rtv_heap_.Get(), sdr_view_, rtv_inc_));
    return true;
}

// what the swap chain made of the HDR setting on the window's display: told to the UI, and the display and the outcome
// logged when either changed, so a resize that changes neither logs nothing
void D3D12Backend::ReportOutput(app::HdrMode want, bool known, const char* why, HRESULT hr) {
    bool pq = known && IsPq(display_.ColorSpace);
    const char* status = !hdr_   ? why
                         : pq    ? ""
                         : known ? "forced on, but this display is SDR or has HDR off in Windows"
                                 : "forced on, the display could not be queried";
    app::SetHdr({hdr_, pq, uint32_t(std::lround(display_.MaxLuminance)), status});
    char shown[256];
    if (known) {
        const RECT& r = display_.DesktopCoordinates;
        snprintf(shown, sizeof(shown),
                 "d3d12: display %ls %ldx%ld, colour space %d (%s), luminance min %.4f max %.1f full frame %.1f nits",
                 display_.DeviceName, r.right - r.left, r.bottom - r.top, int(display_.ColorSpace),
                 SpaceName(display_.ColorSpace), display_.MinLuminance, display_.MaxLuminance,
                 display_.MaxFullFrameLuminance);
    } else {
        snprintf(shown, sizeof(shown), "d3d12: display: DXGI has no output for the window");
    }
    char made[320];
    const char* mode = kHdrModeNames[uint32_t(want)];
    if (!hdr_) {
        int n = std::min(snprintf(made, sizeof(made), "d3d12: HDR off (setting %s): %s, B8G8R8A8_UNORM swap chain",
                                  mode, why),
                         int(sizeof(made)) - 1);
        if (FAILED(hr)) snprintf(made + n, sizeof(made) - n, ", hr %08lX", (unsigned long)hr);
    } else if (hdr_sdr_) {
        snprintf(made, sizeof(made),
                 "d3d12: HDR on (setting %s): R16G16B16A16_FLOAT scRGB swap chain on a display in SDR, game white at "
                 "the display's own white",
                 mode);
    } else {
        int n = std::min(snprintf(made, sizeof(made), "d3d12: HDR on (setting %s): R16G16B16A16_FLOAT scRGB swap chain, ",
                                  mode),
                         int(sizeof(made)) - 1);
        MappingText(made + n, sizeof(made) - n);
        map_white_ = app::PaperWhiteNits();
        map_peak_ = app::PeakNits();
    }
    std::string lines = std::string(shown) + '\n' + made;
    if (lines == output_log_) return;
    output_log_ = std::move(lines);
    LOGR("%s", shown);
    LOGR("%s", made);
}

// the HDR mapping the settings and the display give now, for the log
void D3D12Backend::MappingText(char* out, size_t n) const {
    uint32_t white = app::PaperWhiteNits();
    uint32_t setting = app::PeakNits();
    float peak = setting ? float(setting) : display_.MaxLuminance;
    const char* roll = peak > 0 && float(white) > peak ? ", the top of the range rolled off into it" : "";
    if (setting) {
        snprintf(out, n, "game white %u nits, peak %u nits (hdr_peak)%s", white, setting, roll);
    } else if (peak > 0) {
        snprintf(out, n, "game white %u nits, peak %.1f nits (the display's)%s", white, peak, roll);
    } else {
        snprintf(out, n, "game white %u nits, no peak (the display reports none)", white);
    }
}

void D3D12Backend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    Target* f = FindTarget(front, false);
    if (f) CapSave(*f, "final");
    // each dumped texture as the title held it: after the draws, ahead of the probe's story that ends the file
    fprintf(cap_, "textures as guest memory held them at their first bind, tex_<address>.bmp is what the draws sampled\n");
    std::string zero;
    size_t zeros = 0;
    for (auto& t : cap_tex_) {
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        CapSave({.res = t.res.Get(), .state = &st, .fmt = t.fmt, .w = t.w, .h = t.h}, name);
        fprintf(cap_, "tex %08X %s\n", t.data, t.guest.c_str());
        if (t.zero) {
            zeros++;
            zero += ' ';
            zero += name + 4;  // the address
        }
    }
    LOGI("d3d12: capture: %zu of %zu dumped textures are all zero in guest memory%s", zeros, cap_tex_.size(),
         zero.c_str());
    FinishProbe(f);
    fclose(cap_);
    cap_ = nullptr;
    cap_tex_.clear();
    LOGI("d3d12: frame captured to %s", host_path::Utf8(cap_dir_).c_str());
}

void D3D12Backend::StartCapture() {
    SYSTEMTIME tm;
    GetLocalTime(&tm);
    char stamp[32];
    snprintf(stamp, sizeof(stamp), "%02u%02u%02u", tm.wHour, tm.wMinute, tm.wSecond);
    std::error_code ec;
    cap_dir_ = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir() / stamp, ec);
    std::filesystem::create_directories(cap_dir_, ec);
    cap_ = _wfopen((cap_dir_ / "frame.txt").c_str(), L"w");
    cap_i_ = cap_rt_ = 0;
    cap_seen_.clear();
    cap_sh_.clear();
    probes_.clear();
    probe_rb_.Reset();
    probe_q_.Reset();
    float fx;
    float fy;
    if (!diag::CaptureProbe(fx, fy)) return;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(uint64_t(kProbeSlots) * (kProbeSlotBytes + sizeof(uint64_t)));
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kProbeSlots, 0};
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&probe_rb_))) ||
        FAILED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&probe_q_)))) {
        probe_rb_.Reset();
        probe_q_.Reset();
        LOGE("d3d12: capture probe buffers not made, the capture probes nothing");
        return;
    }
    LOGI("d3d12: capture probe at %.3f,%.3f of the picture", fx, fy);
}

// the probed pixel of a frame sized colour target into the next slot, under the number frame.txt just gave the clear or
// draw; recorded after it, so the GPU copies what it left
bool D3D12Backend::ProbeTarget(Target& t, bool clear) {
    MsResolve(t);
    float fx;
    float fy;
    if (!probe_rb_ || t.depth || !IsFrameTarget(t) || t.fmt != kBgra || probes_.size() >= kProbeSlots ||
        !diag::CaptureProbe(fx, fy)) {
        return false;
    }
    // the point is on the picture as presented, which may be some of the frame's rows (BlitFrame)
    float fv = fy;
    if (app::kGame.picture_height && guest_h_) {
        fv = (float(app::kGame.picture_top) + fy * float(app::kGame.picture_height)) / float(guest_h_);
    }
    probe_x_ = std::min(uint32_t(fx * float(t.w)), t.w - 1);
    probe_y_ = std::min(uint32_t(fv * float(t.h)), t.h - 1);
    uint32_t slot = uint32_t(probes_.size());
    D3D12_TEXTURE_COPY_LOCATION dst{probe_rb_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dst.PlacedFootprint.Offset = uint64_t(slot) * kProbeSlotBytes;
    dst.PlacedFootprint.Footprint = {kBgra, 1, 1, 1, D3D12_TEXTURE_DATA_PITCH_ALIGNMENT};
    D3D12_TEXTURE_COPY_LOCATION src{t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_BOX box{probe_x_, probe_y_, 0, probe_x_ + 1, probe_y_ + 1, 1};
    D3D12_RESOURCE_STATES was = t.state;
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, &box);
    Transition(t.res.Get(), t.state, was);
    probes_.push_back({cap_i_ - 1, t.data, clear});
    // every slot is resolved, so every slot's query is ended: a clear's is empty
    if (clear) {
        cl_->BeginQuery(probe_q_.Get(), D3D12_QUERY_TYPE_BINARY_OCCLUSION, slot);
        cl_->EndQuery(probe_q_.Get(), D3D12_QUERY_TYPE_BINARY_OCCLUSION, slot);
    }
    return true;
}

// the draw again over the probed pixel alone, writing nothing and testing neither depth nor stencil: whether its
// triangles reach that pixel at all, what its pixel shader discards (alpha test, alpha kill) left out
void D3D12Backend::ProbeCover(const PsoKey& k, const DrawShaders& sh, const Assembled& a, ID3D12PipelineState* pso,
                              const D3D12_RECT& scissor) {
    uint32_t slot = uint32_t(probes_.size() - 1);
    PsoKey cover = k;
    cover.blend = cover.src = cover.dst = cover.op = 0;
    cover.wmask = 0;
    cover.zen = cover.zwrite = cover.zfunc = 0;
    cover.sten = cover.sfunc = cover.smask = cover.swmask = cover.sfail = cover.szfail = cover.spass = 0;
    cover.zbias = 0;
    cover.zslope = 0;
    D3D12_RECT px{LONG(probe_x_), LONG(probe_y_), LONG(probe_x_) + 1, LONG(probe_y_) + 1};
    bool inside = px.left >= scissor.left && px.right <= scissor.right && px.top >= scissor.top &&
                  px.bottom <= scissor.bottom;
    ID3D12PipelineState* reach = inside ? EnsurePipeline(cover, sh.vs_code, sh.ps_code) : nullptr;
    cl_->BeginQuery(probe_q_.Get(), D3D12_QUERY_TYPE_BINARY_OCCLUSION, slot);
    if (reach) {
        cl_->SetPipelineState(reach);
        cl_->RSSetScissorRects(1, &px);
        DrawGeometry(a);
        cl_->RSSetScissorRects(1, &scissor);
        cl_->SetPipelineState(pso);
    }
    cl_->EndQuery(probe_q_.Get(), D3D12_QUERY_TYPE_BINARY_OCCLUSION, slot);
}

// frame.txt ends with every clear and draw that changed the probed pixel or reached it, per target. The log names the
// presented frame's last change, the draw whose colour the picture shows there (a clear when no draw coloured it), and
// the draws that reached the pixel after it and left it as it was: behind it, or drawing nothing that shows
void D3D12Backend::FinishProbe(const Target* front) {
    float fx;
    float fy;
    if (!probe_rb_ || !diag::CaptureProbe(fx, fy)) return;
    ComPtr<ID3D12Resource> rb = std::move(probe_rb_);
    ComPtr<ID3D12QueryHeap> q = std::move(probe_q_);
    const uint64_t reach_at = uint64_t(kProbeSlots) * kProbeSlotBytes;  // where the coverage results start
    fprintf(cap_,
            "\nprobe %.3f,%.3f of the picture, pixel %u,%u: each clear or draw that changed it (B G R A after it) or whose "
            "triangles reach it, depth and stencil untested\n",
            fx, fy, probe_x_, probe_y_);
    if (probes_.empty()) {
        fprintf(cap_, "nothing drew into a frame sized target\n");
        LOGI("d3d12: capture probe %.3f,%.3f: nothing drew into a frame sized target", fx, fy);
        return;
    }
    cl_->ResolveQueryData(q.Get(), D3D12_QUERY_TYPE_BINARY_OCCLUSION, 0, UINT(probes_.size()), rb.Get(), reach_at);
    Flush();
    uint8_t* p = nullptr;
    D3D12_RANGE read{0, SIZE_T(reach_at + probes_.size() * sizeof(uint64_t))};
    if (FAILED(rb->Map(0, &read, reinterpret_cast<void**>(&p)))) {
        LOGE("d3d12: capture probe results not read");
        return;
    }
    constexpr uint32_t kListed = 16;  // draws the log names after the last change, frame.txt has them all
    std::unordered_map<uint32_t, uint32_t> value;  // each target's pixel as last read
    const Probe* last = nullptr;                    // the presented frame's last change
    uint32_t last_value = 0;
    uint32_t changes = 0;
    uint32_t reached = 0;
    uint32_t after = 0;
    std::string listed;
    for (size_t i = 0; i < probes_.size(); i++) {
        const Probe& pr = probes_[i];
        uint32_t v;
        uint64_t hit;
        std::memcpy(&v, p + i * kProbeSlotBytes, sizeof(v));
        std::memcpy(&hit, p + reach_at + i * sizeof(uint64_t), sizeof(hit));
        auto [it, first] = value.try_emplace(pr.rt, v);
        bool changed = first || it->second != v;
        it->second = v;
        if (!changed && !hit) continue;
        fprintf(cap_, "%04u %-5s rt %08X %02X %02X %02X %02X%s%s\n", pr.index, pr.clear ? "clear" : "draw", pr.rt,
                v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF, v >> 24, changed ? " changed" : "", hit ? " reaches" : "");
        if (!front || pr.rt != front->data) continue;
        if (hit) reached++;
        if (changed) {
            last = &pr;
            last_value = v;
            changes++;
            after = 0;
            listed.clear();
        } else if (after++ < kListed) {
            char n[8];
            snprintf(n, sizeof(n), " %04u", pr.index);
            listed += n;
        }
    }
    D3D12_RANGE none{0, 0};
    rb->Unmap(0, &none);
    if (!last) {
        LOGI("d3d12: capture probe %.3f,%.3f: the presented frame was not probed, frame.txt lists the targets that were",
             fx, fy);
        return;
    }
    if (after > kListed) listed += " ...";
    LOGI("d3d12: capture probe %.3f,%.3f (pixel %u,%u of %08X): %u changes, the last by %s %04u to B G R A %02X %02X %02X "
         "%02X; %u draws reach it, %u of them after that change left it as it was:%s",
         fx, fy, probe_x_, probe_y_, last->rt, changes, last->clear ? "clear" : "draw", last->index, last_value & 0xFF,
         (last_value >> 8) & 0xFF, (last_value >> 16) & 0xFF, last_value >> 24, reached, after,
         listed.empty() ? " none" : listed.c_str());
}

// ramp_ holds the red, green and blue ramps, 256 entries each
constexpr int kRampRed = 0;
constexpr int kRampGreen = 256;
constexpr int kRampBlue = 512;

void D3D12Backend::UploadGammaRamp() {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_dirty_ = false;
    Alloc a = Upload(kRampBytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        uint8_t* p = a.cpu + i * 4;
        p[0] = ramp_[kRampBlue + i];
        p[1] = ramp_[kRampGreen + i];
        p[2] = ramp_[kRampRed + i];
        p[3] = 255;
        identity &= ramp_[kRampRed + i] == i && ramp_[kRampGreen + i] == i && ramp_[kRampBlue + i] == i;
    }
    gamma_ = !identity;
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{lut_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint.Offset = a.off;
    sl.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1, 1, kRampBytes};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

void D3D12Backend::BlitFrame(Target& t) {
    MsResolve(t);
    // the frame is already drawn at the shape it is shown at: 16:9 widened to the output, or 4:3
    float aspect = app::TargetAspect();
    float w = float(bb_w_);
    float h = float(bb_h_);
    float vw = std::min(w, h * aspect);
    float vh = vw / aspect;
    // only the rows the title draws into: uv is origin and size, so a game that renders a shorter
    // picture inside the console frame has its dead rows left behind instead of shown as bars
    float v0 = 0.0f, dv = 1.0f;
    if (app::kGame.picture_height && guest_h_) {
        v0 = float(app::kGame.picture_top) / float(guest_h_);
        dv = float(app::kGame.picture_height) / float(guest_h_);
    }
    float uv[4] = {0, v0, 1, dv};
    D3D12_VIEWPORT vp{(w - vw) / 2, (h - vh) / 2, vw, vh, 0, 1};
    const float gy0 = v0 * float(guest_h_);
    app::SetPicture({vp.TopLeftX, vp.TopLeftY, vw, vh, -t.dx, gy0, float(guest_w_) + t.dx, gy0 + dv * float(guest_h_)});
    D3D12_RECT scissor{0, 0, LONG(bb_w_), LONG(bb_h_)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    if (MotionView() && t.mv) {  // XBE_VK_DEBUG_MOTION: the motion target instead, full colour at 1/32 of the view
        Transition(t.mv.Get(), t.mv_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Blit(t.mv.Get(), kMotionFormat, uv, {.mul = -16.0f});
        return;
    }
    if (taa_shown_) {  // temporal upscaling: the upscaled frame, at the output resolution
        Transition(taa_[2].Get(), taa_state_[2], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        Blit(taa_[2].Get(), kHistoryFormat, uv, {.gamma = gamma_});
        return;
    }
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Blit(t.res.Get(), t.fmt, uv, {.gamma = gamma_});
}

bool D3D12Backend::Upscale(Target& t) {
    const float ratio = 100.0f / float(std::max(app::Get().render_percent, 1u));
    const uint32_t w = std::max(1u, uint32_t(std::lround(t.w * ratio))), h = std::max(1u, uint32_t(std::lround(t.h * ratio)));
    if (!taa_views_) {
        if (free_rtv_.size() < 3) return false;
        for (uint32_t& v : taa_view_) {
            v = free_rtv_.back();
            free_rtv_.pop_back();
        }
        taa_views_ = true;
    }
    if (!taa_[0] || taa_[0]->GetDesc().Width != w || taa_[0]->GetDesc().Height != h) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = Texture2DDesc(kHistoryFormat, w, h);
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        D3D12_CLEAR_VALUE cv{};
        cv.Format = kHistoryFormat;
        for (int i = 0; i < 3; i++) {
            if (taa_[i]) CurrentFrame().garbage.push_back(taa_[i]);
            taa_[i].Reset();
            taa_state_[i] = D3D12_RESOURCE_STATE_RENDER_TARGET;
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, taa_state_[i], &cv, IID_PPV_ARGS(&taa_[i])))) {
                taa_[0].Reset();
                LOG_FIRST(4, "d3d12: taau images %ux%u not created", w, h);
                return false;
            }
            dev_->CreateRenderTargetView(taa_[i].Get(), nullptr, Cpu(rtv_heap_.Get(), taa_view_[i], rtv_inc_));
        }
        taa_valid_ = false;
        LOGI("d3d12: taau %ux%u to %ux%u", t.w, t.h, w, h);
    }
    const uint32_t prev = taa_i_, next = taa_i_ ^ 1;
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(t.mv.Get(), t.mv_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(taa_[prev].Get(), taa_state_[prev], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(taa_[next].Get(), taa_state_[next], D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12Resource* const src[3] = {t.res.Get(), t.mv.Get(), taa_[prev].Get()};
    const DXGI_FORMAT fmt[3] = {t.fmt, kMotionFormat, kHistoryFormat};
    // render w h 1/w 1/h; the jitter the target was drawn with; history valid, blend
    const float cc[12] = {float(t.w), float(t.h), 1.0f / float(t.w), 1.0f / float(t.h), t.jit[0], t.jit[1], 0, 0,
                          taa_valid_ ? 1.0f : 0.0f, 0.1f, 0, 0};
    TaaPass(kTaauHlsl, taa_view_[next], w, h, src, fmt, cc, std::size(cc));
    taa_i_ = next;
    taa_valid_ = true;
    Transition(taa_[next].Get(), taa_state_[next], D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(taa_[2].Get(), taa_state_[2], D3D12_RESOURCE_STATE_RENDER_TARGET);
    ID3D12Resource* const shown[3] = {taa_[next].Get(), nullptr, nullptr};
    const DXGI_FORMAT sfmt[3] = {kHistoryFormat, kBgra, kBgra};
    const float sc[4] = {kTaauSharpness, 0, 0, 0};
    TaaPass(kTaauSharpenHlsl, taa_view_[2], w, h, shown, sfmt, sc, std::size(sc));
    return true;
}

// Pass with more constants: hlsl's vs and psmain into the RTV at rtv_slot, src at t0 to t2, p (n floats) at b1
void D3D12Backend::TaaPass(const char* hlsl, uint32_t rtv_slot, uint32_t w, uint32_t h, ID3D12Resource* const src[3],
                           const DXGI_FORMAT fmt[3], const float* p, size_t n) {
    ID3D12PipelineState* pso = EnsurePassPipeline(hlsl, "psmain", kHistoryFormat, -1);
    if (!pso) return;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = i < 3 && src[i] ? fmt[i] : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(i < 3 ? src[i] : nullptr, &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, p, std::min<size_t>(n, 64) * sizeof(float));
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), rtv_slot, rtv_inc_);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    SetFullViewport(w, h);
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
}

// XBE_D3D12_DEBUG: the debug layer's stored messages into the log, each message ID the first 4 times
void D3D12Backend::DrainDebugMessages() {
    static std::unordered_map<int, int> seen;
    const UINT64 n = info_q_->GetNumStoredMessages();
    for (UINT64 i = 0; i < n; i++) {
        SIZE_T size = 0;
        if (FAILED(info_q_->GetMessage(i, nullptr, &size)) || !size) continue;
        std::vector<uint8_t> buf(size);
        auto* m = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
        if (FAILED(info_q_->GetMessage(i, m, &size))) continue;
        if (seen[int(m->ID)]++ < 4) LOGW("d3d12 debug: severity %d id %d: %.*s", int(m->Severity), int(m->ID), int(m->DescriptionByteLength), m->pDescription);
    }
    info_q_->ClearStoredMessages();
}

void D3D12Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX12_NewFrame();
    app::UiPlatformNewFrame();  // SDL3 or Win32, whichever host made the window
    app::ImGuiNewFrame();  // app/imgui_frame.h
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
    cl_->SetDescriptorHeaps(1, uh);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cl_.Get());
}

void D3D12Backend::DrawFrame(Target* t, uint32_t bi) {
    D3D12_RESOURCE_STATES bs = D3D12_RESOURCE_STATE_PRESENT;
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), kRtvCount + bi, rtv_inc_);
    if (hdr_) {
        // HDR: composed in SDR into sdr_, ImGui and all, exactly as into an SDR back buffer, then mapped into this one:
        // the game, a movie, the overlay and the HUD reach HDR through the one mapping, SDR white on the paper white
        Transition(sdr_.Get(), sdr_state_, D3D12_RESOURCE_STATE_RENDER_TARGET);
        Compose(t, Cpu(rtv_heap_.Get(), sdr_view_, rtv_inc_));
        DrawHdr(rh);
    } else {
        Compose(t, rh);
    }
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
}

// the picture the SDR swap chain shows, into rh: cleared black, the frame, the overlay and the HUD over it
void D3D12Backend::Compose(Target* t, D3D12_CPU_DESCRIPTOR_HANDLE rh) {
    float black[4] = {0, 0, 0, 1};
    cl_->ClearRenderTargetView(rh, black, 0, nullptr);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    if (t) BlitFrame(*t);
    RenderUi();
}

// HDR output: sdr_ into the back buffer through kHdrHlsl, with the settings as they are this present, so the panel's
// paper white and peak show at once
void D3D12Backend::DrawHdr(D3D12_CPU_DESCRIPTOR_HANDLE rh) {
    float k[8] = {1, 0, 2, 0, 0, 0, 0, 0};  // on a display in SDR: its own white at scRGB 1.0, the sRGB curve
    if (!hdr_sdr_) {
        uint32_t white = app::PaperWhiteNits();
        uint32_t setting = app::PeakNits();
        if (white != map_white_ || setting != map_peak_) {
            map_white_ = white;
            map_peak_ = setting;
            char text[160];
            MappingText(text, sizeof(text));
            LOGR("d3d12: HDR %s", text);
        }
        float peak = setting ? float(setting) : display_.MaxLuminance;
        k[0] = float(white) / kScrgbNits;
        k[1] = 1;
        if (peak > 0 && float(white) > peak) {
            float pw = Pq(float(white));
            float end = Pq(peak) / pw;
            k[2] = std::max(1.5f * end - 0.5f, 0.0f);  // BT.2390's KS
            k[3] = pw;
            k[4] = end;
        }
    }
    Begin();  // RenderUi left ImGui's descriptor heap and root signature bound
    Transition(sdr_.Get(), sdr_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    ID3D12Resource* const src[3] = {sdr_.Get(), nullptr, nullptr};
    const DXGI_FORMAT fmt[3] = {kBgra, kBgra, kBgra};
    Pass(kHdrHlsl, "psmain", kHdrFormat, rh, bb_w_, bb_h_, src, fmt, k, -1);
}

void D3D12Backend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;    // presents between sweeps
    constexpr size_t kTexturesKept = 2048;  // no sweep below this many
    constexpr uint64_t kIdleFrames = 600;
    // textures unused for ten seconds go, levels stream theirs in and out
    if (presents_ % kSweepEvery != 0 || textures_.size() <= kTexturesKept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + kIdleFrames < presents_) {
            RetireTexture(it->second);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void D3D12Backend::ResetFrame() {
    Frame& f = CurrentFrame();
    if (f.fence && fence_->GetCompletedValue() < f.fence) {
        auto perf_wait = PerfClock::now();
        WaitFence(f.fence);
        g_perf.wait += PerfMs(perf_wait);
    }
    ReadGpuTime(f);
    f.alloc->Reset();
    f.garbage.clear();
    FreeFrameRanges(f);
    f.used = 0;
    f.srv = 0;
    cl_->Reset(f.alloc.Get(), nullptr);
    StartGpuTime();
    Begin();
}

// GPU time of the segment whose fence has signalled, summed for the pacing line (TracePacingLines)
static std::atomic<uint64_t> g_gpuTimeNs{0}, g_gpuSegments{0}, g_gpuMaxSegNs{0};
static std::atomic<bool> g_gpuTimeOn{false};

// Every submitted segment is timed on the GPU with a pair of timestamps, for the last game's summary (app/last_game.h).
// Read back only after the segment's fence has signalled, so it adds no stall.
// Diagnostic: XBE_D3D12_TRACE_GPU_TIME=1 (with XBE_VK_TRACE_PACING=1) also adds the GPU busy time per present to the
// pacing line, in Vulkan's format (XBE_VK_TRACE_GPU_TIME). Off by default.
void D3D12Backend::InitGpuTime() {
    UINT64 freq = 0;
    if (SUCCEEDED(queue_->GetTimestampFrequency(&freq)) && freq) {
        D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2 * kFrames, 0};
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = 2 * kFrames * sizeof(uint64_t);
        bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (SUCCEEDED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&gpu_time_heap_))) &&
            SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    IID_PPV_ARGS(&gpu_time_rb_)))) {
            gpu_tick_ns_ = 1e9 / double(freq);
        } else {
            gpu_time_heap_.Reset();
            gpu_time_rb_.Reset();
        }
    }
    g_gpuTimeOn = gpu_time_heap_ && XBE_GETENV("XBE_D3D12_TRACE_GPU_TIME");  // XBE_D3D12_TRACE_GPU_TIME=1 (with XBE_VK_TRACE_PACING=1): GPU ms per present on the pacing line
    LOGI("d3d12-gpu-time: %s (tick %.3f ns)", gpu_time_heap_ ? "on" : "unavailable on this queue", gpu_tick_ns_);
}

void D3D12Backend::StartGpuTime() {
    if (gpu_time_heap_) cl_->EndQuery(gpu_time_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, UINT(&CurrentFrame() - frames_) * 2);
}

void D3D12Backend::ReadGpuTime(Frame& f) {
    if (!f.timed) return;
    f.timed = false;
    const size_t off = size_t(&f - frames_) * 2 * sizeof(uint64_t);
    D3D12_RANGE r{off, off + 2 * sizeof(uint64_t)};
    void* p = nullptr;
    if (FAILED(gpu_time_rb_->Map(0, &r, &p))) return;
    uint64_t ts[2];
    memcpy(ts, static_cast<uint8_t*>(p) + off, sizeof(ts));
    D3D12_RANGE none{0, 0};
    gpu_time_rb_->Unmap(0, &none);
    if (ts[1] < ts[0]) return;
    const uint64_t ns = uint64_t(double(ts[1] - ts[0]) * gpu_tick_ns_);
    g_gpuTimeNs.fetch_add(ns, std::memory_order_relaxed);
    g_gpu_busy_ns.fetch_add(ns, std::memory_order_relaxed);
    g_gpuSegments.fetch_add(1, std::memory_order_relaxed);
    uint64_t m = g_gpuMaxSegNs.load(std::memory_order_relaxed);
    while (ns > m && !g_gpuMaxSegNs.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {}
}

void D3D12Backend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

// XBE_VK_TRACE_PACING=1, as the Vulkan renderer writes it (the name is kept so tools/run_check.py and
// docs/testing.md read either renderer's log): about once a second the host time between presents, their
// count, mean and longest, and how many took over 20 ms; each interval over 20 ms on its own line with
// what that frame did (counter deltas since the previous present). Off by default.
void TracePacingLines(uint64_t presents) {
    static const bool pacing = XBE_GETENV("XBE_VK_TRACE_PACING") != nullptr;
    if (!pacing) return;
    static int64_t last = 0, windowStart = 0;
    static int count = 0, slow = 0;
    static double sumMs = 0.0, maxMs = 0.0;
    static Perf prevPerf;
    static uint64_t prevWait = 0;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    if (last) {
        const double ms = double(now - last) / 1e6;
        sumMs += ms; maxMs = std::max(maxMs, ms); count++;
        if (ms > 20.0) {
            slow++;
            const Perf& p = g_perf;
            // LogPerf (XBE_PERF) zeroes the counters once a second: a counter below its last value has
            // been reset, so its delta is the counter itself
            auto d = [](auto cur, auto prev) { return cur >= prev ? cur - prev : cur; };
            const uint64_t wait = g_perf_wait_ns.load(std::memory_order_relaxed);
            LOGI("vk-pacing: slow present %llu: %.2f ms | this frame: %llu draws, %llu shaders, %llu psos, "
                 "%llu tex uploads (%llu new, upload %.2f ms), %.2f MB upload, host draw %.2f ms, present %.2f ms, title waited %.2f ms",
                 (unsigned long long)presents, ms, (unsigned long long)d(p.draws, prevPerf.draws),
                 (unsigned long long)d(p.shaders, prevPerf.shaders), (unsigned long long)d(p.psos, prevPerf.psos),
                 (unsigned long long)d(p.texups, prevPerf.texups), (unsigned long long)d(p.newtex, prevPerf.newtex),
                 d(p.texup, prevPerf.texup), double(d(p.upload, prevPerf.upload)) / 1048576.0, d(p.draw, prevPerf.draw),
                 d(p.present, prevPerf.present), double(d(wait, prevWait)) / 1e6);
        }
    } else {
        windowStart = now;
    }
    last = now;
    prevPerf = g_perf;
    prevWait = g_perf_wait_ns.load(std::memory_order_relaxed);
    if (now - windowStart >= 1000000000 && count) {
        if (g_gpuTimeOn) {
            const uint64_t gns = g_gpuTimeNs.exchange(0, std::memory_order_relaxed);
            const uint64_t segs = g_gpuSegments.exchange(0, std::memory_order_relaxed);
            const uint64_t gmax = g_gpuMaxSegNs.exchange(0, std::memory_order_relaxed);
            LOGI("vk-pacing: present %llu: %d frames, mean %.2f ms, max %.2f ms, %d over 20 ms | gpu %.2f ms/present, "
                 "%llu segments, longest segment %.2f ms",
                 (unsigned long long)presents, count, sumMs / count, maxMs, slow, double(gns) / 1e6 / count,
                 (unsigned long long)segs, double(gmax) / 1e6);
        } else {
            LOGI("vk-pacing: present %llu: %d frames, mean %.2f ms, max %.2f ms, %d over 20 ms",
                 (unsigned long long)presents, count, sumMs / count, maxMs, slow);
        }
        windowStart = now; count = slow = 0; sumMs = maxMs = 0.0;
    }
}

void LogPerf() {
    static PerfClock::time_point perf_start = PerfClock::now();
    static uint64_t perf_frames = 0;
    perf_frames++;
    double el = PerfMs(perf_start);
    if (el >= 1000.0) {
        Perf& p = g_perf;
        double n = double(perf_frames);
        double host = p.draw + p.clear + p.copy + p.present + p.sync;
        LOGI("perf: %.1f fps %.2f ms/frame | host %.2f (draw %.2f: assemble %.2f bind %.2f [check %.2f, upload %.2f] "
             "compile %.2f; clear %.2f copy %.2f sync %.2f present %.2f [swap %.2f wait %.2f]) other %.2f",
             n * 1000.0 / el, el / n, host / n, p.draw / n, p.assemble / n, p.bind / n, p.sig / n, p.texup / n,
             p.compile / n, p.clear / n, p.copy / n, p.sync / n, p.present / n, p.swap / n, p.wait / n,
             (el - host) / n);
        LOGI("perf: title thread per frame: recording %.2f ms, waiting %.2f ms (%.1f waits: read-back %.2f "
             "resource %.2f fence %.2f flush %.2f copy %.2f, next frame %.2f) | in XDK draws %.2f (of it sendstate %.2f) | read-backs waited for: %.1f lock, "
             "%.1f NOOVERWRITE",
             g_perf_capture_ns.exchange(0) / n / 1e6, g_perf_wait_ns.exchange(0) / n / 1e6,
             g_perf_waits.exchange(0) / n, g_perf_wait_kind_ns[0].exchange(0) / n / 1e6,
             g_perf_wait_kind_ns[1].exchange(0) / n / 1e6, g_perf_wait_kind_ns[2].exchange(0) / n / 1e6,
             g_perf_wait_kind_ns[3].exchange(0) / n / 1e6, g_perf_wait_kind_ns[4].exchange(0) / n / 1e6,
             g_perf_wait_kind_ns[5].exchange(0) / n / 1e6, g_perf_hle_ns.exchange(0) / n / 1e6,
             g_perf_sendstate_ns.exchange(0) / n / 1e6, g_perf_sync_block.exchange(0) / n,
             g_perf_sync_late.exchange(0) / n);
        LOGI("perf: render draw split: targets %.2f pso %.2f consts %.2f views %.2f geom %.2f (assemble %.2f bind %.2f)",
             p.tgt / n, p.pso / n, p.consts / n, p.views / n, p.geom / n, p.assemble / n, p.bind / n);
        LOGI("perf: per frame %.0f draws (%.0f raw) %.0fk verts %.1f MB upload %.1f overflow | %.0f checks %.2f MB "
             "hashed | %.1f tex uploads %.2f MB, %.1f new tex, %.1f new targets, %.1f target uploads, %.1f shrinks, "
             "%.1f read-backs %.1f late | %llu shaders %llu psos this second",
             p.draws / n, p.raw / n, p.verts / n / 1000.0, p.upload / n / 1048576.0, p.overflow / n, p.sigs / n,
             p.sig_bytes / n / 1048576.0, p.texups / n, p.texup_bytes / n / 1048576.0, p.newtex / n,
             p.targets / n, p.rtups / n, p.shrinks / n, p.syncs / n, p.lates / n,
             (unsigned long long)p.shaders, (unsigned long long)p.psos);
        g_perf = Perf{};
        perf_start = PerfClock::now();
        perf_frames = 0;
    }
}

void TracePacingLines(uint64_t presents);  // XBE_VK_TRACE_PACING, below

void D3D12Backend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    TracePacingLines(presents_);
    if (cap_) {
        FinishCapture(front);
    } else if (g_capture.exchange(false) && CaptureOn()) {
        StartCapture();
    }
    ResizeSwap();
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (t) Resolve(*t);
    if (t) PeriodicCapture(*t);
    // XBE_MSAA_FORCE_DEPTH=1 (diagnostic): resolve every multisampled depth buffer at each present, for titles that
    // never read one, so the pass can run under the debug layer (XBE_D3D12_DEBUG). The picture doesn't change
    if (XBE_GETENV("XBE_MSAA_FORCE_DEPTH")) {
        for (auto& [key, target] : targets_)
            if (target.depth) MsResolve(target);
    }
    if (ramp_dirty_) UploadGammaRamp();
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    taa_shown_ = t && taau_ && t->mv && !MotionView() && Upscale(*t);
    uint32_t bi = swap_->GetCurrentBackBufferIndex();
    DrawFrame(t, bi);
    Submit(false);
    // While the game clock runs faster than real time (kernel::SetTimeScale above 1), frames aren't shown, as on
    // Vulkan: a present is held to the display's rate (vsync, or the compositor without tearing), so waits counted
    // in frames would take real time. The frame's work is submitted; without a present the back buffer index stays,
    // and the window keeps the last frame shown.
    if (kernel::TimeScale() <= 1.0) {
        bool vsync = app::Get().vsync;
        auto perf_swap = PerfClock::now();
        swap_->Present(vsync ? 1 : 0, !vsync && tearing_ ? DXGI_PRESENT_ALLOW_TEARING : 0);
        g_perf.swap += PerfMs(perf_swap);
    }

    presents_++;
    presents_seen_.store(presents_);
    frame_++;
    ReleaseOldTextures();
    ResetFrame();
    if (vis_async_) DeliverVisReports(false);  // ResetFrame may have waited past some
    CountFps();
    if (diag::Perf()) LogPerf();
    if (info_q_) DrainDebugMessages();
    ApplySettings();
}

void D3D12Backend::VisibilityClear() {
    vis_counted_.clear();
    if (!vis_async_) vis_next_ = 0;  // asynchronous: slots a pending report reads must not be reused at once
    if (XBE_GETENV("XBE_TRACE_VISIBILITY")) LOGI("visibility clear");
}

// as on Vulkan: the report (time, 0, count, then 0 for done at +0x0C) is written once the GPU is past the counted
// draws. The console counts its own pixels, so host fragments are scaled back down; a test that drew any host
// fragment was visible, though a one-pixel probe (a sun or light flare) covers fewer host fragments than spp.
void D3D12Backend::VisibilityReport(uint32_t guest_addr, uint32_t test_index) {
    if (!vis_q_) return;
    VisPending r;
    r.guest_addr = guest_addr;
    r.test_index = test_index;
    // host fragments per console pixel of the bound target, read before the flush forgets it
    if (bound_rt_ && bound_rt_->gw && bound_rt_->gh)
        r.spp = double(bound_rt_->w) * double(bound_rt_->h) / (double(bound_rt_->gw) * double(bound_rt_->gh));
    r.spp *= bound_samples_;  // the query counts samples
    if (!(r.spp > 0.0)) r.spp = 1.0;
    if (vis_async_) {
        // the counted draws and their resolves are in the open segment, which the next Submit signals as
        // fence_value_ + 1; their slots stay reserved until the report has read them
        DeliverVisReports(false);
        r.slots = vis_counted_;
        r.fence = fence_value_ + 1;
        for (uint32_t slot : r.slots) vis_busy_[slot]++;
        vis_pending_.push_back(std::move(r));
        return;
    }
    Flush();  // submit and wait: the counted draws and their resolves have executed
    r.slots = vis_counted_;
    WriteVisReport(r, SumVisSlots(r.slots));
}

uint32_t D3D12Backend::NextVisSlot() {
    uint32_t slot = vis_next_++ % kVisQueries;
    if (vis_busy_[slot]) {
        // a pending report still has to read this slot: finish every report first (rare; the ring is 512 deep)
        Flush();
        DeliverVisReports(true);
    }
    return slot;
}

uint64_t D3D12Backend::SumVisSlots(const std::vector<uint32_t>& slots) {
    uint64_t total = 0;
    if (slots.empty()) return 0;
    void* m = nullptr;
    D3D12_RANGE read{0, kVisQueries * sizeof(uint64_t)};
    if (SUCCEEDED(vis_rb_->Map(0, &read, &m))) {
        const uint8_t* p = static_cast<const uint8_t*>(m);
        for (uint32_t slot : slots) {
            uint64_t v;
            std::memcpy(&v, p + slot * sizeof(uint64_t), sizeof(v));
            total += v;
        }
        D3D12_RANGE none{0, 0};
        vis_rb_->Unmap(0, &none);
    }
    return total;
}

void D3D12Backend::WriteVisReport(const VisPending& r, uint64_t total) {
    uint32_t count = uint32_t(double(total) / r.spp + 0.5);
    if (total && !count) count = 1;
    if (r.guest_addr) {
        uint32_t* rp = static_cast<uint32_t*>(kernel::HostPtr(r.guest_addr));
        rp[0] = uint32_t(presents_);
        rp[1] = 0;
        rp[2] = count;
        std::atomic_thread_fence(std::memory_order_release);
        rp[3] = 0;
    }
    if (XBE_GETENV("XBE_TRACE_VISIBILITY"))
        LOGI("visibility report test=%u report=%08X counted=%zu pixels=%llu spp=%.3f count=%u%s", r.test_index, r.guest_addr,
             r.slots.size(), (unsigned long long)total, r.spp, count, vis_async_ ? " (delivered)" : "");
}

// XBE_VIS_ASYNC: writes the pending reports whose segment the GPU has finished (all of them after a Flush), in order
void D3D12Backend::DeliverVisReports(bool all) {
    if (vis_pending_.empty()) return;
    const uint64_t done = fence_->GetCompletedValue();
    size_t n = 0;
    while (n < vis_pending_.size() && (all || vis_pending_[n].fence <= done)) {
        const VisPending& r = vis_pending_[n];
        WriteVisReport(r, SumVisSlots(r.slots));
        for (uint32_t slot : r.slots) vis_busy_[slot]--;
        n++;
    }
    vis_pending_.erase(vis_pending_.begin(), vis_pending_.begin() + n);
}

void D3D12Backend::ApplySettings() {
    if (app::Paused()) return;  // the paused frame is shown again from its targets: rebuilding them waits for the resume
    float want = app::RenderScale(guest_h_);
    float wide = app::AspectWiden();
    float ana = AnamorphicX();
    bool remake = ext_ && ext_->Settings();
    if (std::fabs(want - scale_) > 1e-4f || std::fabs(wide - widen_) > 1e-4f || std::fabs(ana - anamorphic_) > 1e-4f || remake) {
        Flush();
        for (auto& [key, tg] : targets_) {
            (tg.depth ? free_dsv_ : free_rtv_).push_back(tg.view);
            if (tg.mv) free_rtv_.push_back(tg.mv_view);
        }
        targets_.clear();
        scale_ = want;
        widen_ = wide;
        anamorphic_ = ana;
        if (ext_) ext_->Reset(*this);
        bound_rt_ = bound_ds_ = nullptr;
        taa_valid_ = false;
    }
}

// the target resolved, then shrunk with o when it is not guest sized BGRA; res null on failure
D3D12Backend::CopySource D3D12Backend::PrepareCopySource(Target& t, const ShrinkOptions& o) {
    Resolve(t);
    CopySource out{t.res.Get(), nullptr};
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) {
        out.down = Shrink(t.res.Get(), t.state, t.fmt, t.gw, t.gh, o);
        out.res = out.down.Get();
    } else {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    return out;
}

// long unused: the title freed it and other data is at this address now
bool D3D12Backend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return frame_ - used > kStaleFrames;
}

// the CPU reads a surface the GPU drew: bring the pixels back
void D3D12Backend::Sync(uint32_t data, uint32_t size) {
    if (LowPhysical(data)) {
        LOG_FIRST(8, "d3d12: read-back to low physical %08X refused (surface data allocation failed?)", data);
        return;
    }
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    if (!ReadBackFits(data, it->second.gw, it->second.gh, size)) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    if (diag::Perf()) {
        LOG_FIRST(16, "perf: read-back of %08X (%ux%u guest, %ux%u host)", data, it->second.gw, it->second.gh,
                  it->second.w, it->second.h);
    }
    Target& t = it->second;
    // src.down, when there is one, stays alive until ReadBack is done
    CopySource src = PrepareCopySource(t, {});
    if (!src.res) return;
    std::vector<uint8_t> px;
    if (!ReadBack(src.res, t.gw, t.gh, px)) return;
    // color targets are 32 bit linear in guest memory, the pitch rounds to 64 bytes
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

// A NOOVERWRITE lock: the console reads whatever the GPU has finished, so a surface locked every frame gets the newest
// finished copy (a frame or two old) and the CPU never waits on the GPU; one locked now and then still waits in Sync
void D3D12Backend::SyncLate(uint32_t data, uint32_t size) {
    if (!DeliverLate(data, size)) Sync(data, size);
    RecordLate(data);
}

bool D3D12Backend::DeliverLate(uint32_t data, uint32_t size) {
    std::lock_guard lock(late_lock_);
    if (LowPhysical(data)) return false;
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    // copies of an older, larger target at this address: Sync then reads the surface's current target, if it fits
    if (!ReadBackFits(data, l.gw, l.gh, size)) return false;
    uint64_t done = fence_->GetCompletedValue();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.fence[i] > l.fence[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) {
        if (diag::Perf()) {
            LOG_FIRST(16, "perf: late %08X nothing finished: done %llu now %llu, slots %llu/%llu %llu/%llu %llu/%llu",
                      data, (unsigned long long)done, (unsigned long long)now, (unsigned long long)l.fence[0],
                      (unsigned long long)l.frame[0], (unsigned long long)l.fence[1], (unsigned long long)l.frame[1],
                      (unsigned long long)l.fence[2], (unsigned long long)l.frame[2]);
        }
        return false;
    }
    if (l.fence[best] > l.delivered) {
        uint8_t* p = nullptr;
        // the last row is not padded to the pitch: a range to the end of the pitch fails to map
        D3D12_RANGE rr{0, size_t(l.row_pitch) * (l.gh - 1) + l.gw * 4};
        if (FAILED(l.rb[best]->Map(0, &rr, reinterpret_cast<void**>(&p)))) return false;
        uint32_t pitch = GuestPitch(l.gw);
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.row_pitch, l.gw * 4);
        D3D12_RANGE none{0, 0};
        l.rb[best]->Unmap(0, &none);
        l.delivered = l.fence[best];
    }
    return true;
}

// a slot set for another size: its buffers go with the frame
void D3D12Backend::ResetLate(Late& l, const Target& t) {
    auto& garbage = CurrentFrame().garbage;
    for (auto& r : l.rb) {
        if (r) garbage.push_back(r);
    }
    if (l.down) garbage.push_back(l.down);
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// the target as a guest sized BGRA copy source, shrunk into l.down when it is not one already
ID3D12Resource* D3D12Backend::PrepareLateSource(Target& t, Late& l) {
    ShrinkOptions reuse{.into = l.down.Get(), .into_state = l.down_state};
    CopySource src = PrepareCopySource(t, reuse);
    if (src.down) {
        l.down = src.down;
        l.down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    }
    return src.res;
}

// src into the readback buffer of the slot, made on first use
void D3D12Backend::RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src) {
    D3D12_RESOURCE_DESC rd = src->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    if (!l.rb[slot]) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&l.rb[slot])))) {
            return;
        }
    }
    D3D12_TEXTURE_COPY_LOCATION dl{l.rb[slot].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    l.row_pitch = fp.Footprint.RowPitch;
    l.fence[slot] = fence_value_ + 1;  // the next Submit carries it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

void D3D12Backend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return;
    Target& t = it->second;
    PerfScope perf_sync{g_perf.sync};
    g_perf.lates++;
    // what DeliverLate or Sync left in guest memory is no CPU write to upload back
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) {
        if (diag::Perf()) LOG_FIRST(16, "perf: late %08X ring reset, %ux%u -> %ux%u", data, l.gw, l.gh, t.gw, t.gh);
        ResetLate(l, t);
    }
    // a copy for a later lock, unless the GPU is a whole ring behind
    uint32_t slot = l.next;
    if (l.fence[slot] > fence_->GetCompletedValue()) return;
    ID3D12Resource* src = PrepareLateSource(t, l);
    if (!src) return;
    RecordLateCopy(l, slot, src);
}

// filters src into a new w x h target, left as a copy source
ComPtr<ID3D12Resource> D3D12Backend::Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt,
                                            uint32_t w, uint32_t h, const ShrinkOptions& o) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = td.Format;
    ComPtr<ID3D12Resource> down = o.into;
    D3D12_RESOURCE_STATES down_state = o.into ? o.into_state : D3D12_RESOURCE_STATE_RENDER_TARGET;
    g_perf.shrinks++;
    if (free_rtv_.empty()) return nullptr;
    if (down) {
        Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    } else if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                    D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&down)))) {
        return nullptr;
    }
    // borrows the next free view without taking it, only for this recording
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), free_rtv_.back(), rtv_inc_);
    dev_->CreateRenderTargetView(down.Get(), nullptr, rh);
    Transition(src, st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    SetBlitTarget(rh, w, h);
    float uv[4] = {0, 0, 1, 1};
    Blit(src, fmt, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    return down;
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
bool D3D12Backend::ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    D3D12_RESOURCE_DESC rd = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    ComPtr<ID3D12Resource> rb;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&rb)))) {
        return false;
    }
    D3D12_TEXTURE_COPY_LOCATION dl{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    Flush();
    uint8_t* p = nullptr;
    rb->Map(0, nullptr, reinterpret_cast<void**>(&p));
    out.resize(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&out[size_t(y) * w * 4], p + size_t(y) * fp.Footprint.RowPitch, w * 4);
    rb->Unmap(0, nullptr);
    return true;
}

// BMP file and info header: byte offsets of the fields CapSave writes
constexpr int kBmpHeaderBytes = 54;
constexpr int kBmpFileSize = 2;
constexpr int kBmpPixelOffset = 10;
constexpr int kBmpInfoSize = 14;
constexpr int kBmpWidth = 18;
constexpr int kBmpHeight = 22;  // negative: rows top down
constexpr int kBmpPlanes = 26;
constexpr int kBmpBitCount = 28;
constexpr int kBmpImageSize = 34;
constexpr uint32_t kBmpInfoBytes = 40;

void D3D12Backend::CapSave(const CapImage& img, const char* name) {
    SaveBmp(img, cap_dir_ / (std::string(name) + ".bmp"), false);
}

// img at img.w x img.h as a top-down 32-bit BMP; opaque sets alpha to 255 (a display ignores the front buffer's
// alpha, image viewers do not)
bool D3D12Backend::SaveBmp(const CapImage& img, const std::filesystem::path& file, bool opaque) {
    ComPtr<ID3D12Resource> down = Shrink(img.res, *img.state, img.fmt, img.w, img.h, {.mul = img.mul});
    std::vector<uint8_t> px;
    if (!down || !ReadBack(down.Get(), img.w, img.h, px)) return false;
    if (opaque)
        for (size_t i = 3; i < px.size(); i += 4) px[i] = 0xFF;
    FILE* f = _wfopen(file.c_str(), L"wb");
    if (!f) return false;
    uint8_t hd[kBmpHeaderBytes] = {'B', 'M'};  // BITMAPFILEHEADER and BITMAPINFOHEADER, top down 32 bit
    auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
    put(kBmpFileSize, kBmpHeaderBytes + uint32_t(px.size()));
    put(kBmpPixelOffset, kBmpHeaderBytes);
    put(kBmpInfoSize, kBmpInfoBytes);
    put(kBmpWidth, img.w);
    put(kBmpHeight, uint32_t(-int32_t(img.h)));
    hd[kBmpPlanes] = 1;
    hd[kBmpBitCount] = 32;
    put(kBmpImageSize, uint32_t(px.size()));
    fwrite(hd, 1, kBmpHeaderBytes, f);
    fwrite(px.data(), 1, px.size(), f);
    fclose(f);
    return true;
}

// XBE_VK_CAPTURE_EVERY=<n> with XBE_CAPTURE_DIR: every n-th present, the front buffer as front_<present>.bmp
// (guest size) and front_<present>_host.bmp (render size), as the Vulkan renderer writes them (the names are
// kept so tools/probe_mode.py --capture-every and the frame checks read either renderer's captures).
// XBE_VK_CAPTURE_FROM=<present> skips the presents before it. Off by default.
void D3D12Backend::PeriodicCapture(Target& front) {
    MsResolve(front);
    static const uint32_t every = [] { const char* v = XBE_GETENV("XBE_VK_CAPTURE_EVERY"); return v ? uint32_t(std::strtoul(v, nullptr, 10)) : 0u; }();
    static const uint64_t from = [] { const char* v = XBE_GETENV("XBE_VK_CAPTURE_FROM"); return v ? uint64_t(std::strtoull(v, nullptr, 10)) : 0ull; }();
    if (!every || diag::CaptureDir().empty() || front.depth) return;
    if (presents_ < from || presents_ % every != 0) return;
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir(), ec);
    std::filesystem::create_directories(dir, ec);
    char name[64], hname[64];
    std::snprintf(name, sizeof(name), "front_%05llu.bmp", (unsigned long long)presents_);
    std::snprintf(hname, sizeof(hname), "front_%05llu_host.bmp", (unsigned long long)presents_);
    const CapImage guest{.res = front.res.Get(), .state = &front.state, .fmt = front.fmt, .w = front.gw, .h = front.gh, .mul = front.range};
    const CapImage host{.res = front.res.Get(), .state = &front.state, .fmt = front.fmt, .w = front.w, .h = front.h, .mul = front.range};
    const bool ok = SaveBmp(guest, dir / name, true) && SaveBmp(host, dir / hname, true);
    LOGI("d3d12: periodic front capture %s (present %llu, guest %ux%u host %ux%u drawn=%d)%s", host_path::Utf8(dir / name).c_str(),
         (unsigned long long)presents_, front.gw, front.gh, front.w, front.h, int(front.drawn), ok ? "" : " failed");
}

void D3D12Backend::CapSave(Target& t, const char* name) {
    MsResolve(t);
    DXGI_FORMAT fmt = t.depth ? DXGI_FORMAT_R24_UNORM_X8_TYPELESS : t.fmt;
    float mul = t.depth ? 1 : t.range;
    CapSave({.res = t.res.Get(), .state = &t.state, .fmt = fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

// the frame moves to another target: save the one it leaves
void D3D12Backend::CapStep(const Surface& rt) {
    uint32_t d = rt.header ? mem::VirtualFromPhysical(rt.data) : 0;
    if (d == cap_rt_) return;
    auto it = targets_.find(TargetMapKey(cap_rt_, false));
    if (cap_rt_ && it != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X", cap_i_, cap_rt_);
        CapSave(it->second, name);
    }
    auto z = targets_.find(TargetMapKey(cap_rt_, true));
    if (cap_rt_ && z != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X_z", cap_i_, cap_rt_);
        CapSave(z->second, name);
    }
    cap_rt_ = d;
}

void D3D12Backend::Capture(Target& t, const char* tag, float mul) {
    MsResolve(t);
    if (!cap_) return;
    char name[32];
    snprintf(name, sizeof(name), "%04u_%s_%08X", cap_i_, tag, t.data);
    CapSave({.res = t.res.Get(), .state = &t.state, .fmt = t.fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

void D3D12Backend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    // A title that plays video through the console's YUV overlay blanks the framebuffer's ramp while
    // it runs, because the overlay is shown instead of the framebuffer. This renderer has no overlay:
    // it draws the video into the framebuffer, so an all black ramp would hide the picture. Keep the
    // identity ramp for it; every ramp with any output in it is applied as the title asked.
    bool black = true;
    for (uint8_t v : ramp_)
        if (v != 0) {
            black = false;
            break;
        }
    if (black) {
        LOG_FIRST(4, "d3d12: all black gamma ramp ignored, the title blanks it for the overlay");
        for (int i = 0; i < 256; i++) ramp_[kRampRed + i] = ramp_[kRampGreen + i] = ramp_[kRampBlue + i] = uint8_t(i);
    }
    {
        static int last_mean = -1, last_max = -1;
        long sum = 0;
        int mx = 0;
        for (uint8_t v : ramp_) {
            sum += v;
            mx = std::max(mx, int(v));
        }
        int mean = int(sum / 768);
        if (mean != last_mean || mx != last_max) {
            last_mean = mean;
            last_max = mx;
            LOGI("d3d12: gamma ramp mean=%d max=%d (after all-black handling)", mean, mx);
        }
    }
    ramp_dirty_ = true;
}

}  // namespace

std::unique_ptr<Backend> CreateD3D12Backend() { return std::make_unique<D3D12Backend>(); }

bool D3D12Available() {
    // the device CreateDevice would make, on the same adapters, made and dropped
    ComPtr<IDXGIFactory2> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)))) return false;
    ComPtr<IDXGIFactory6> f6;
    ComPtr<IDXGIAdapter1> adapter;
    if (SUCCEEDED(factory.As(&f6))) f6->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter));
    ComPtr<ID3D12Device> dev;
    return SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev))) ||
           SUCCEEDED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev)));
}

}  // namespace gpu
