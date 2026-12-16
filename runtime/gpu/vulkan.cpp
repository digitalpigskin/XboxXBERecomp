// The title's Direct3D 8 calls drawn with Vulkan 1.2: the native Linux backend behind
// gpu::Backend, matching d3d12.cpp's observable behaviour (same surfaces, read-back rules,
// clear mask, gamma at present, internal-resolution scaling) on the Vulkan API instead.
// Built everywhere; on Windows it is one of the two renderers (gpu/backend_select.cpp).

#include "gpu/vulkan.h"
#include "xdk/hle.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if __has_include(<imgui.h>)
#include <imgui.h>
#if __has_include(<backends/imgui_impl_vulkan.h>)
#include <backends/imgui_impl_vulkan.h>
#define XBE_VK_IMGUI 1
#endif
#if __has_include(<backends/imgui_impl_sdl3.h>)
#include <backends/imgui_impl_sdl3.h>
#define XBE_VK_IMGUI_SDL3 1
#endif
#endif

#include "app/app.h"
#include "app/platform.h"
#include "core/diag.h"
#include "core/env.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "gpu/shot.h"
#include "gpu/shaders.h"
#include "gpu/spirv.h"
#include "gpu/texture.h"
#include "gpu/texture_pack.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace gpu {
namespace {

constexpr int kFrames = 3;
constexpr uint64_t kStaleFrames = 8;
constexpr uint64_t kUploadSize = 64ull << 20;
constexpr uint64_t kUploadReserve = 8ull << 20;
// Descriptor sets one recording segment can allocate: one per draw, blit or depth
// copy (a household frame is ~2200). EnsureSetRoom submits the segment before it
// runs out, so no draw or blit is ever dropped for want of a set.
constexpr uint32_t kSetsPerSegment = 8192;
constexpr VkFormat kBgra = VK_FORMAT_B8G8R8A8_UNORM;

std::mutex g_handover_lock;
VkInstance g_instance = VK_NULL_HANDLE;
VkSurfaceKHR g_surface = VK_NULL_HANDLE;
std::vector<std::string> g_extension_storage;
std::vector<const char*> g_extensions;
VulkanHandles g_handles;
// ---- perf (mirrors d3d12.cpp's Perf/LogPerf; logged once a second under diag::Perf()) ----
using VkPerfClock = std::chrono::steady_clock;
double VkPerfMs(VkPerfClock::time_point t) { return std::chrono::duration<double, std::milli>(VkPerfClock::now() - t).count(); }
struct VkPerf {
    double draw = 0, present = 0, clear = 0, copy = 0, texDecode = 0;
    uint64_t draws = 0, skipped = 0, nopipeline = 0, nopipeShader = 0, nopipePso = 0, nopipeSet = 0, staleAlloc = 0, verts = 0, raw = 0;
    uint64_t upload = 0, overflow = 0, texups = 0, texupBytes = 0, newtex = 0;
    uint64_t targets = 0, rtups = 0, syncs = 0, shaders = 0, psos = 0, clears = 0, copies = 0;
};
VkPerf g_vkPerf;
struct VkPerfScope {
    double& acc;
    VkPerfClock::time_point t = VkPerfClock::now();
    ~VkPerfScope() { acc += VkPerfMs(t); }
};
// ---- XBE_VK_DEBUG: validation layer + debug-utils messenger (mirrors XBE_D3D12_DEBUG) ----
bool VkDebugEnabled() { static const bool on = XBE_GETENV("XBE_VK_DEBUG") != nullptr; return on; }
VkDebugUtilsMessengerEXT g_vkMessenger = VK_NULL_HANDLE;
VKAPI_ATTR VkBool32 VKAPI_CALL VkDebugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                               VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void*) {
    if (!data || !data->pMessage) return VK_FALSE;
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) LOGE("vk-validation: %s", data->pMessage);
    else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) LOGW("vk-validation: %s", data->pMessage);
    else LOGI("vk-validation: %s", data->pMessage);
    return VK_FALSE;
}
void DestroyVkMessenger() {
    if (g_vkMessenger && g_instance) {
        auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(g_instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (fn) fn(g_instance, g_vkMessenger, nullptr);
    }
    g_vkMessenger = VK_NULL_HANDLE;
}
// The window's real drawable size in pixels. On Wayland the WSI reports
// currentExtent as {UINT32_MAX, UINT32_MAX} ("the client chooses"), and the
// swapchain extent IS the window size once presented - so the swapchain must
// follow the window, never app::Output() (the settings/desktop size).
// platform::ClientSize() is SDL_GetWindowSizeInPixels cached on the window
// thread by main_sdl's resize/pixel-size event handling; {0,0} before the
// window exists, where app::Output() is the only fallback.
VkExtent2D DrawableExtent() {
    app::platform::Size s = app::platform::ClientSize();
    if (s.width && s.height) return {s.width, s.height};
    auto out = app::OutputPixels();
    return {out.width, out.height};
}



float BitsF(uint32_t v) { float f; std::memcpy(&f, &v, 4); return f; }
void ColorF(uint32_t argb, float* o) {
    o[0] = ((argb >> 16) & 255) / 255.0f; o[1] = ((argb >> 8) & 255) / 255.0f;
    o[2] = (argb & 255) / 255.0f; o[3] = (argb >> 24) / 255.0f;
}
// DXGI_FORMAT values Assembled::elements carries (harness/compat/dxgiformat.h)
enum : uint8_t { kDxgiRgba32f = 2, kDxgiRgb32f = 6, kDxgiRgba16Snorm = 13, kDxgiRgba16Sint = 14, kDxgiRg32f = 16,
    kDxgiRgba8 = 28, kDxgiRg16Snorm = 37, kDxgiRg16Sint = 38, kDxgiR32f = 41, kDxgiR32u = 42,
    kDxgiRg8 = 49, kDxgiR16Snorm = 58, kDxgiR16Sint = 59, kDxgiR8 = 61, kDxgiBgra8 = 87 };
VkFormat VkFormatForDxgi(uint8_t f) {
    switch (f) {
        case kDxgiRgba32f: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case kDxgiRgb32f: return VK_FORMAT_R32G32B32_SFLOAT;
        case kDxgiRg32f: return VK_FORMAT_R32G32_SFLOAT;
        case kDxgiR32f: return VK_FORMAT_R32_SFLOAT;
        case kDxgiR32u: return VK_FORMAT_R32_UINT;
        case kDxgiBgra8: return VK_FORMAT_B8G8R8A8_UNORM;
        case kDxgiRgba8: return VK_FORMAT_R8G8B8A8_UNORM;
        case kDxgiRgba16Snorm: return VK_FORMAT_R16G16B16A16_SNORM;
        case kDxgiRgba16Sint: return VK_FORMAT_R16G16B16A16_SINT;
        case kDxgiRg16Snorm: return VK_FORMAT_R16G16_SNORM;
        case kDxgiRg16Sint: return VK_FORMAT_R16G16_SINT;
        case kDxgiR16Snorm: return VK_FORMAT_R16_SNORM;
        case kDxgiR16Sint: return VK_FORMAT_R16_SINT;
        case kDxgiRg8: return VK_FORMAT_R8G8_UNORM;
        case kDxgiR8: return VK_FORMAT_R8_UNORM;
        default: return VK_FORMAT_R32G32B32A32_SFLOAT;
    }
}
VkBlendFactor BlendFactor(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 0x306: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: case 0x8003: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        default: return VK_BLEND_FACTOR_ONE;
    }
}
VkBlendOp BlendOpVk(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}
VkCompareOp CmpOp(uint32_t v) { return VkCompareOp(v >= 0x200 && v <= 0x207 ? v - 0x200 : 7); }
// XBE_VK_REVERSED_Z=0 turns off reversed depth (Vulkan backend only; on by default; D3D12 keeps normal depth):
// the host depth buffer holds 1 - z (near 1, far 0). Titles keep
// their depths a few 24-bit steps from the far plane, where a float32 step is as large as a console one, so the
// clip and divide arithmetic flipped coplanar layers drawn 2 steps apart (#81); near 0 float32 has precision to
// spare. Vertex shaders write the reversed depth (XBE_VS_REVERSED_DEPTH), ordered depth tests swap direction,
// depth clears store 1 - z, depth bias changes sign, and shadow compares flip their reference
// (XBE_PS_REVERSED_DEPTH) and swap direction. Depth is never read back to guest memory.
bool ReversedDepth() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_REVERSED_Z"); return !(v && *v == '0'); }();  // XBE_VK_REVERSED_Z=0: normal depth; Vulkan only, reversed by default (#81)
    return on;
}
// XBE_VK_DEBUG_MOTION=1: present each pixel's motion since the last frame in place of the frame: red right, green
// down (grey still), blue its length. Implies XBE_VK_MOTION.
bool MotionView() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_DEBUG_MOTION"); return v && *v && *v != '0'; }();
    return on;
}
// XBE_VK_MOTION=1: the frame-sized colour targets get a second attachment, each pixel's motion since the last frame
// (shaders.cpp, XBE_MOTION), written by the draws that write depth: the input a temporal upscaler needs.
// Single-sampled only.
bool MotionAsked() {
    const char* v = XBE_GETENV("XBE_VK_MOTION");
    return (v && *v && *v != '0') || MotionView();
}
// the motion attachment: UV units of the target, from where a pixel is to where it was
constexpr VkFormat kMotionFormat = VK_FORMAT_R16G16_SFLOAT;
// XBE_VK_TAAU=1: temporal upscaling. Transformed geometry is drawn a sub-pixel jitter apart from one frame to the
// next; at present each frame joins a history at the output resolution, moved along the motion attachment and
// clamped to the frame's own colours, so a lower render resolution comes out near the output's. Implies
// XBE_VK_MOTION.
bool TaauAsked() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_TAAU"); return v && *v && *v != '0'; }();
    return on;
}
constexpr VkFormat kHistoryFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr float kTaauSharpness = 0.5f;  // of the sharpen pass, 0..1
// the frame's jitter in render pixels, -0.5..0.5: Halton 2, 3 over 8 frames
std::array<float, 2> Jitter(uint64_t frame) {
    auto halton = [](uint32_t i, uint32_t b) { float f = 1, r = 0; for (; i; i /= b) { f /= float(b); r += f * float(i % b); } return r; };
    const uint32_t i = uint32_t(frame % 8) + 1;
    return {halton(i, 2) - 0.5f, halton(i, 3) - 0.5f};
}
// the resolve: each output pixel from the 3x3 render pixels around it (a Gaussian of their jittered distance), and
// the history where the pixel was, clamped to those pixels' range (YCoCg)
const char* kTaauHlsl = R"(
cbuffer T : register(b1) { float4 size; float4 jit; float4 opts; };  // render w h 1/w 1/h; jitter px; history valid, blend
Texture2D cur : register(t0); Texture2D mot : register(t1); Texture2D hist : register(t2);
SamplerState ls : register(s0); SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) { O o; o.uv = float2((id << 1) & 2, id & 2); o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1); return o; }
float3 ycc(float3 c) { return float3(dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25))); }
float3 rgb(float3 y) { return float3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z); }
// the history at uv, Catmull-Rom in 5 bilinear taps: bilinear alone blurs a little more every frame
float3 histAt(float2 uv) {
    float2 hs; hist.GetDimensions(hs.x, hs.y);
    float2 p = uv * hs - 0.5, f = frac(p), c = (floor(p) + 0.5) / hs;
    float2 w0 = f * (-0.5 + f * (1 - 0.5 * f)), w1 = 1 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2, t0 = c - 1 / hs, t3 = c + 2 / hs, t12 = c + w2 / w12 / hs;
    float3 r = hist.SampleLevel(ls, float2(t12.x, t0.y), 0).rgb * (w12.x * w0.y)
             + hist.SampleLevel(ls, float2(t0.x, t12.y), 0).rgb * (w0.x * w12.y)
             + hist.SampleLevel(ls, t12, 0).rgb * (w12.x * w12.y)
             + hist.SampleLevel(ls, float2(t3.x, t12.y), 0).rgb * (w3.x * w12.y)
             + hist.SampleLevel(ls, float2(t12.x, t3.y), 0).rgb * (w12.x * w3.y);
    return r / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y);
}
float4 psmain(O i) : SV_Target {
    float2 rp = i.uv * size.xy;  // in render pixels; pixel k shows the scene at k + 0.5 - jitter
    int2 k0 = int2(floor(rp + jit.xy));
    float3 sum = 0, wide = 0, mn = 1e9, mx = -1e9; float ws = 0, ww = 0, wmax = 0; float2 m = 0; float ml = -1;
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) {
        int2 k = clamp(k0 + int2(x, y), int2(0, 0), int2(size.xy) - 1);
        float2 d = rp - (float2(k) + 0.5 - jit.xy);
        float w = exp(-1.2 * dot(d, d));
        float3 c = ycc(cur.Load(int3(k, 0)).rgb);
        sum += c * w; ws += w; wmax = max(wmax, w);
        float v2 = exp(-0.8 * dot(d, d)); wide += c * v2; ww += v2;  // a wider filter, for where there is no history
        mn = min(mn, c); mx = max(mx, c);
        float2 v = mot.Load(int3(k, 0)).rg; float l = dot(v, v);
        if (l > ml) { ml = l; m = v; }  // the longest motion near: edges of moving things keep it
    }
    float3 now = sum / max(ws, 1e-5);
    float2 huv = i.uv + m;
    bool valid = opts.x > 0 && all(huv >= 0) && all(huv <= 1);
    if (!valid) return float4(rgb(wide / max(ww, 1e-5)), 1);
    float3 h = clamp(ycc(histAt(huv)), mn, mx);
    float a = opts.y * lerp(0.5, 1.5, wmax);  // more of this frame where a render pixel sits close
    return float4(rgb(lerp(h, now, saturate(a))), 1);
}
)";
// what is shown of the history: contrast adaptive sharpening of the 4 nearest pixels, less where the
// neighbourhood already has contrast, to give back some of the detail the resolve's filter softens
const char* kTaauSharpenHlsl = R"(
cbuffer T : register(b1) { float4 opts; };  // x: sharpness 0..1
Texture2D img : register(t0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) { O o; o.uv = float2((id << 1) & 2, id & 2); o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1); return o; }
float4 psmain(O i) : SV_Target {
    int2 k = int2(i.p.xy); int2 hi; img.GetDimensions(hi.x, hi.y); hi -= 1;
    float3 e = img.Load(int3(k, 0)).rgb;
    float3 b = img.Load(int3(clamp(k + int2(0, -1), 0, hi), 0)).rgb, d = img.Load(int3(clamp(k + int2(-1, 0), 0, hi), 0)).rgb;
    float3 f = img.Load(int3(clamp(k + int2(1, 0), 0, hi), 0)).rgb, h = img.Load(int3(clamp(k + int2(0, 1), 0, hi), 0)).rgb;
    float3 mn = min(e, min(min(b, d), min(f, h))), mx = max(e, max(max(b, d), max(f, h)));
    float3 amp = sqrt(saturate(min(mn, 1 - mx) / max(mx, 1e-4)));
    float3 w = -amp * lerp(0.125, 0.2, opts.x);
    return float4(saturate((e + w * (b + d + f + h)) / (1 + 4 * w)), 1);
}
)";
VkCompareOp DepthCmpOp(uint32_t v) {
    const VkCompareOp op = CmpOp(v);
    if (!ReversedDepth()) return op;
    switch (op) {
    case VK_COMPARE_OP_LESS: return VK_COMPARE_OP_GREATER;
    case VK_COMPARE_OP_LESS_OR_EQUAL: return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case VK_COMPARE_OP_GREATER: return VK_COMPARE_OP_LESS;
    case VK_COMPARE_OP_GREATER_OR_EQUAL: return VK_COMPARE_OP_LESS_OR_EQUAL;
    default: return op;
    }
}
float HostDepth(float z) { return ReversedDepth() ? 1.0f - z : z; }
uint32_t CmpIndex(uint32_t v) { return v >= 0x200 && v <= 0x207 ? v - 0x200 : 7; }
VkStencilOp StencilOpVk(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}
VkSamplerAddressMode AddressMode(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3: case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}
VkFormat HostFormatVk(Host h) {
    switch (h) {
        case Host::BC1: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case Host::BC2: return VK_FORMAT_BC2_UNORM_BLOCK;
        case Host::BC3: return VK_FORMAT_BC3_UNORM_BLOCK;
        case Host::R32F: return VK_FORMAT_R32_SFLOAT;
        case Host::R16Unorm: return VK_FORMAT_R16_UNORM;
        default: return VK_FORMAT_B8G8R8A8_UNORM;
    }
}
uint8_t ShadowDepthKind(uint32_t format) { return format == 0x2C || format == 0x30 ? 2 : 1; }
uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }
bool ReadBackFits(uint32_t data, uint32_t gw, uint32_t gh, uint32_t size) {
    uint64_t bytes = uint64_t(GuestPitch(gw)) * gh;
    if (!size || bytes <= size) return true;
    static std::mutex m; static std::unordered_set<uint32_t> refused; bool first;
    { std::lock_guard lock(m); first = refused.insert(data).second; }
    if (first) LOG_FIRST(32, "vulkan: read-back of %08X refused, its %ux%u target needs %llu bytes, the surface has %u",
                         data, gw, gh, (unsigned long long)bytes, size);
    return false;
}
// Low physical memory holds kernel variables, never a surface: no read-back lands below 0x80100000.
bool LowPhysical(uint32_t data) { return data >= mem::kContiguousBase && data < mem::kContiguousBase + mem::kKernelDataSize; }
uint64_t MemSig(uint32_t data, uint32_t total) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    uint64_t sig = Hash(&total, sizeof(total));
    if (total <= 65536) return HashBulk(p, total, sig);
    for (uint32_t i = 0; i < 64; i++) sig = Hash(p + uint64_t(total - 64) * i / 63, 64, sig);
    return sig;
}
struct ImageRes {
    VkImage image = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE, srvView = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED; VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t w = 0, h = 0, layers = 1;
    // Pooled images (sampled textures) live in a shared block instead of owning mem:
    // block indexes texBlocks_, and [offset, offset + size) is theirs.
    uint32_t block = UINT32_MAX; VkDeviceSize offset = 0, size = 0;
    VkImageView SampleView() const { return srvView ? srvView : view; }
    bool Valid() const { return image != VK_NULL_HANDLE; }
};
struct Target {
    ImageRes res, fb; bool depth = false;
    ImageRes ms;           // multisampled image drawn in; resolved into res, which everything else reads
    std::array<float, 2> jit{};  // XBE_VK_TAAU: the jitter its draws had, in render pixels
    ImageRes mv;           // XBE_VK_MOTION: each pixel's motion (kMotionFormat), the pass's second colour attachment
    bool msNewer = false;  // ms holds draws res lacks: Resolved() before reading res
    uint32_t gw = 0, gh = 0, w = 0, h = 0; float dx = 0;
    uint32_t data = 0, bytes = 0; uint64_t epoch = 0, sig = 0;
    bool drawn = false; std::vector<uint8_t> read;
};
struct Tex {
    ImageRes res; TextureDesc d; VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t levels = 1; uint64_t sig = 0, frame = 0, palette = 0; uint8_t flags = 0;
    uint64_t repl = 0;  // the texture pack image in the place of the title's (its content hash), 0 for none
    uint32_t gen = 0;   // texture_pack::Generation at the last upload
};
bool ChangedTarget(const Target& t) {
    if (t.drawn || t.read.empty()) return false;
    uint32_t row = t.gw * 4, pitch = GuestPitch(t.gw);
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++) if (std::memcmp(p + size_t(y) * pitch, &t.read[size_t(y) * row], row)) return true;
    return false;
}
bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !ChangedTarget(t)) return false;
    t.sig = sig; return true;
}
bool HasStencil(VkFormat f) { return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT; }
uint64_t TargetMapKey(uint32_t data, bool depth) { return uint64_t(data) << 1 | (depth ? 1 : 0); }
static uint64_t Fnv1a64(const void* ptr, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(ptr);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
struct DrawTextures {
    TexInfo info[4]; VkImageView view[4] = {}; TextureDesc desc[4]; bool hasDesc[4] = {};
    bool rt[4] = {}; float k[4] = {1,1,1,1}; float wide[4] = {};
};
struct DrawShaders {
    bool prog = false, quad = false, fixed_transform = false; FixedKey fk;
    uint64_t vkey = 0, vh = 0, pkey = 0, ph = 0;
    VkShaderModule vs = VK_NULL_HANDLE, ps = VK_NULL_HANDLE;
};
struct GuestExtent { uint32_t w, h; float dx = 0; };
struct PsoKey {
    uint64_t vs, ps; uint32_t regs, topo, strip, has_rt, has_ds; uint32_t elements[16], strides[16];
    uint32_t blend, src, dst, op, wmask, zen, zwrite, zfunc, sten, sfunc, smask, swmask, sfail, szfail, spass, cull, ccw, fill;
    int32_t zbias; float zslope; uint32_t rtfmt; uint32_t sref;
    uint32_t samples;
    uint32_t motion;  // the pass has the motion attachment
};
uint32_t SimpleState(const State& s, uint32_t method) { return s.simple[method >> 2]; }
const char* kBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; };
Texture2D img : register(t0); Texture2D lut : register(t1);
SamplerState ls : register(s0); SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) { O o; float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1); o.uv = uvrect.xy + t * uvrect.zw; return o; }
float4 psmain(O i) : SV_Target { float4 c = 0; int n = max((int)opts.z, 1); float2 px = fwidth(i.uv);
    for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    if (opts.w < 0) { float2 m = c.rg * -opts.w; return float4(saturate(0.5 + m), saturate(length(m) * 2), 1); }  // motion view
    c.rgb *= opts.w;
    if (opts.x > 0) c.rgb = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return float4(c.rgb, opts.y > 0 ? c.a : 1); }
)";
const char* kDepthHlsl = R"(
Texture2D<float> img : register(t0); SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) { O o; o.uv = float2((id << 1) & 2, id & 2); o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1); return o; }
float psmain(O i) : SV_Depth { return img.SampleLevel(ps, i.uv, 0); }
)";

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override { Destroy(); }
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z, uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points) override;
    void Present(const Surface& front) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data, uint32_t size) override;
    bool DeliverLate(uint32_t data, uint32_t size) override;
    void RecordLate(uint32_t data) override;
    void Flush() override;
    void SetGamma(const uint8_t* ramp) override;
    void VisibilityClear() override;
    void VisibilityBegin() override;
    void VisibilityEnd() override;
    void VisibilityReport(uint32_t guest_addr, uint32_t test_index) override;
    bool WidensFrame() const override { return app::HostAspect() > 0.0f; }
private:
    struct Frame {
        VkCommandBuffer cmd = VK_NULL_HANDLE; VkFence fence = VK_NULL_HANDLE; bool fencePending = false;
        VkBuffer upload = VK_NULL_HANDLE; VkDeviceMemory uploadMem = VK_NULL_HANDLE; uint8_t* map = nullptr;
        // D6: uploadCoherent=false when the ring fell back to HOST_VISIBLE only; its mapped
        // range (and any non-coherent overflow allocation in uploadFlushMems) is flushed in
        // Submit before the queue sees it.
        bool uploadCoherent = true;
        std::vector<VkDeviceMemory> uploadFlushMems;
        uint64_t used = 0; VkDescriptorPool pool = VK_NULL_HANDLE; uint32_t sets = 0; uint64_t gen = 0;
        VkSemaphore imageAvailable = VK_NULL_HANDLE, renderFinished = VK_NULL_HANDLE;
        std::vector<std::function<void()>> garbage;
        bool timed = false;  // XBE_VK_TRACE_GPU_TIME: the submitted segment carries a timestamp pair
    };
    struct Alloc { VkBuffer buffer = VK_NULL_HANDLE; uint64_t off = 0; uint8_t* cpu = nullptr; };
    struct Late {
        ImageRes down; VkBuffer rb[kFrames] = {}; VkDeviceMemory rbm[kFrames] = {};
        // D2/D3: fence[i] is the submission number RecordLate predicts for the copy in rb[i],
        // submitFence[i] the VkFence that submission signals (Cur().fence, resolved on the
        // render thread while recording), rbCoherent[i] whether rbm[i] needs an invalidate
        // before a CPU read. A slot is finished only when its number has actually been
        // submitted (submitCounter_ reached it) and that fence signalled; a recorded but
        // unsubmitted copy is not finished.
        uint64_t fence[kFrames] = {}, frame[kFrames] = {}, delivered = 0;
        VkFence submitFence[kFrames] = {};
        bool rbCoherent[kFrames] = {true, true, true};
        uint32_t gw = 0, gh = 0, next = 0;
    };
    bool CreateDeviceAndSwap();
    bool CreateSwapchain();
    void DestroySwapchain();
    void ResizeSwapIfNeeded(bool force = false);
    uint32_t FindMemory(uint32_t typeBits, VkMemoryPropertyFlags props) const;
    // D6: host-visible memory for uploads/read-backs: coherent if there is any, else
    // HOST_VISIBLE only (coherent=false; caller flushes/invalidates explicitly).
    // UINT32_MAX when neither exists.
    uint32_t FindHostMemory(uint32_t typeBits, bool& coherent) const;
    // D7: a segment that never reached the queue leaves its RecordLate copies
    // recorded-but-never-submitted; drop their stamps so they are never delivered.
    void DiscardRecordedLate();
    ImageRes CreateImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                         uint32_t layers = 1, VkImageType type = VK_IMAGE_TYPE_2D, uint32_t mips = 1, bool pooled = false,
                         VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT);
    // Sampled textures are sub-allocated from 64 MiB device-local blocks: a scene cut creates
    // 70-160 new textures, and a vkAllocateMemory for each cost ~0.45 ms (most of the
    // cut's hitch). Every image in a block is optimal-tiling, so bufferImageGranularity does
    // not apply between neighbours. First fit; freed ranges merge with free neighbours.
    struct TexBlock { VkDeviceMemory mem = VK_NULL_HANDLE; uint32_t type = 0; std::map<VkDeviceSize, VkDeviceSize> free; };
    std::vector<TexBlock> texBlocks_;
    bool TexSubAlloc(uint32_t type, VkDeviceSize size, VkDeviceSize align, ImageRes& r);
    void TexSubFree(ImageRes& r);
    VkImageView MakeView(VkImage image, VkFormat fmt, VkImageViewType type, VkImageAspectFlags aspect, uint32_t levels, uint32_t layers);
    void DestroyImage(ImageRes& r);
    void DeferDestroyImage(ImageRes r);
    VkRenderPass RenderPassFor(VkFormat color, VkFormat depth, bool hasColor, bool hasDepth, bool motion = false);
    Frame& Cur() { return frames_[frame_ % kFrames]; }
    void EnsureRecording();
    void CheckAllocGeneration(const char* what);
    void EnsureSetRoom();
    void Submit(bool wait, VkSemaphore waitSem = VK_NULL_HANDLE, VkSemaphore signalSem = VK_NULL_HANDLE);
    void WaitFrame(Frame& f);
    void RunGarbage(Frame& f);
    Alloc UploadAlloc(uint64_t size, uint64_t align = 256);
    void Transition(ImageRes& r, VkImageLayout want);
    void TransitionRaw(VkImage image, VkImageLayout& cur, VkImageLayout want, VkImageAspectFlags aspect);
    VkCommandBuffer Cmd() { EnsureRecording(); return Cur().cmd; }
    uint32_t WidenedGuestWidth() const;
    bool IsFrameTarget(const Target& t) const { return t.gw == guestW_ && t.gh == guestH_; }
    GuestExtent BoundExtent(const Surface& s) const;
    struct TargetSlot { uint32_t data; uint64_t key; uint32_t gw, gh; std::unordered_map<uint64_t, Target>::iterator it; bool sized; };
    TargetSlot FindTargetSlot(const Surface& s, bool depth, uint64_t alt);
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    bool TargetStale(uint32_t data) const;
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    bool BindTargets(const State& s);
    void UploadTarget(Target& t, const Surface& s);
    ImageRes CreatePixelImage(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    VkShaderModule CompileModule(const std::string& src, const char* entry, bool fragment, uint64_t& hash);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh);
    VkPipeline EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps);
    VkPipeline EnsureBlitPipeline(VkFormat rtv, bool over, bool depthWrite = false, bool swap = false, uint32_t samples = 1, bool motion = false);
    // MSAA (#145): samples of a pass into these targets, 1 unless every one bound has a multisampled image
    uint32_t PassSamples(const Target* rt, const Target* ds) const;
    VkRenderPass MsRenderPassFor(VkFormat color, VkFormat depth, bool hasColor, bool hasDepth, uint32_t samples, bool resolve = false);
    ImageRes& Resolved(Target& t);
    uint32_t msaa_ = 1;  // samples the frame-sized targets are drawn with
    bool independentBlend_ = false;
    bool taau_ = false;  // XBE_VK_TAAU
    ImageRes taaHist_[2]; uint32_t taaI_ = 0; bool taaValid_ = false; VkPipeline taaPipe_ = VK_NULL_HANDLE;
    ImageRes taaOut_; VkPipeline taaSharpPipe_ = VK_NULL_HANDLE;  // the history as shown, sharpened
    VkPipeline FullscreenPipeline(const char* hlsl, VkRenderPass rp);
    bool FullscreenPass(VkPipeline pipe, ImageRes& dst, const DrawTextures& stages, const float* consts, size_t n);
    ImageRes* Upscale(Target& t);
    bool motion_ = false;  // XBE_VK_MOTION: frame-sized colour targets carry a motion attachment (Target::mv)
    uint64_t msaaBytes_ = 0;
    VkSampler GetSampler(const VkSamplerCreateInfo& ci);
    VkSampler StageSamplerFor(const State& s, int i, const DrawTextures& stages, bool clampCoords);
    bool BindStageTextures(const State& s, DrawTextures& stages);
    VkImageView BindTexture(const State& s, int stage, DrawTextures& stages);
    VkImageView BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box, DrawTextures& stages);
    VkImageView BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi, DrawTextures& stages);
    bool CreateTexImage(Tex& tx, const TextureDesc& d, const FormatInfo& fi);
    void UploadTexImage(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours);
    bool UploadReplacement(Tex& tx, const TextureDesc& d, const texture_pack::Image& img, uint64_t hash);
    ImageRes Feedback(Target& t);
    void FillConstants(const State& s, const DrawShaders& sh, const DrawTextures& stages, GuestExtent size, DrawConstants& c);
    VkDescriptorSet AllocDrawSet(VkBuffer vcBuf, uint64_t vcOff, VkBuffer dcBuf, uint64_t dcOff,
                                 const DrawTextures& stages, const std::array<VkSampler, 4>& samplers);
    void SetViewportScissor(const State& s, GuestExtent size, uint32_t targetW, uint32_t targetH);
    void DrawGeometry(const Assembled& a);
    void LogDraw(const State& s, uint32_t prim, uint32_t count, const Assembled& a, const DrawShaders& sh, const DrawTextures& stages,
                 const DrawConstants& c, GuestExtent size);
    void BeginTargetPass(Target* rt, Target* ds, VkFramebuffer& fbOut);
    void FlushPass();
    void PrepareBlitSource(ImageRes& src, bool gamma);
    void BlitInto(Target& dst, ImageRes& src, const float uv[4], bool gamma, bool alpha, uint32_t taps, float mul, bool over);
    void BlitToImage(VkFormat rtvFormat, uint32_t w, uint32_t h, ImageRes& src, const float uv[4],
                     bool gamma, bool alpha, uint32_t taps, float mul, bool over, const std::array<float, 4>* viewportRect,
                     bool swap = false);
    ImageRes ShrinkImage(ImageRes& src, uint32_t w, uint32_t h, uint32_t taps, float mul, ImageRes* reuse = nullptr);
    bool ReadBackImage(ImageRes& src, uint32_t w, uint32_t h, std::vector<uint8_t>& out, uint32_t bpp = 4);
    bool SaveShown(ImageRes& img, const std::filesystem::path& file);
    std::filesystem::path shownCapture_;  // where this present's capture saves the upscaled frame as shown
    ImageRes PrepareCopySource(Target& t, ImageRes* reuseDown);
    bool DepthCopyDraw(const State& s);
    void UploadGammaRamp();
    void BlitFrame(Target& t, uint32_t w, uint32_t h, ImageRes* shown = nullptr);
    void RenderUi(VkCommandBuffer cmd);
    void ApplySettings();
    void ReleaseOldTextures();
    void CountFps();
    void LogPerf();
    void PeriodicCapture(Target* front);
    void SavePipelineCache();
    void CapSaveColor(Target& t, const char* name);
    bool CapSaveColorAs(Target& t, const std::filesystem::path& file, bool opaque = false);
    void CapStep(const Surface& rt);
    void Destroy();

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t qfamily_ = 0;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapFormat_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swapExtent_{};
    std::vector<VkImage> swapImages_;
    std::vector<VkImageView> swapViews_;
    std::vector<VkFramebuffer> swapFbs_;
    VkRenderPass swapPass_ = VK_NULL_HANDLE;
    bool swapVsync_ = true;
    bool swapStale_ = false;  // acquire/present said SUBOPTIMAL: recreate at the next present boundary
    ImageRes offscreen_;
    VkFramebuffer offscreenFb_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    Frame frames_[kFrames];
    uint64_t frame_ = 0, presents_ = 0;
    uint64_t stepTarget_ = UINT64_MAX;
    uint32_t stepIndex_ = 0;
    bool recording_ = false; uint64_t segmentGen_ = 0;  // bumped every time EnsureRecording opens a segment
    // The open render pass. BeginTargetPass leaves it open and reuses it for the next draw on the same
    // attachments; FlushPass ends it, and every command that may not be recorded inside a render pass
    // calls FlushPass first. Beginning one per draw - with the framebuffer each needs - cost 8 ms a
    // frame of the arena's 13,000 draws.
    bool passOpen_ = false; Target* passRt_ = nullptr; Target* passDs_ = nullptr; VkFramebuffer passFb_ = VK_NULL_HANDLE; uint32_t passSamples_ = 1; bool passMotion_ = false;
    // The constants and descriptor set the last draw of this segment used. The arena submits thousands
    // of draws of about five vertices each, and long runs of them belong to one object, so they repeat
    // the same 3 KB constant block, the same per draw constants and the same textures. Re-uploading and
    // re-allocating a set for every one cost 10 ms a frame. EnsureRecording clears these: an allocation
    // is only valid in the segment that records its use.
    std::array<std::array<float, 4>, 192> vscLast_{}; Alloc vscAlloc_{}; bool vscValid_ = false;
    // XBE_VK_MOTION: each draw's vertex constants by draw key (MotionKey), this frame's and the last frame's
    using VsConstants = std::array<std::array<float, 4>, 192>;
    std::unordered_map<uint64_t, VsConstants> motionCur_, motionPrev_;
    std::unordered_map<uint64_t, uint32_t> motionSeen_;
    uint64_t motionFrame_ = ~0ull;
    std::array<uint32_t, 4> motionStat_{}; float motionSum_ = 0, motionMax_ = 0;  // XBE_VK_TRACE_MOTION: draws, matched, moved, over 50 px
    uint64_t MotionKey(const State& s, uint32_t prim, uint32_t start, uint32_t count);
    DrawConstants dcLast_{}; Alloc dcAlloc_{}; bool dcValid_ = false;
    std::array<VkImageView, 4> viewLast_{}; std::array<VkSampler, 4> samplerLast_{};
    VkDescriptorSet setLast_ = VK_NULL_HANDLE; bool setValid_ = false;
    // What is already bound in the open command buffer. Vulkan keeps a binding until something
    // replaces it, and consecutive draws of one object repeat all of it, so re-recording each bind
    // per draw is pure cost. InvalidateBinds forgets it: a reset command buffer holds no bindings,
    // and the blit and depth-copy paths bind their own pipeline, set, viewport and scissor.
    VkPipeline boundPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet boundSet_ = VK_NULL_HANDLE;
    float boundBlend_[4] = {-1, -1, -1, -1};
    VkViewport boundViewport_{}; VkRect2D boundScissor_{}; bool boundVpValid_ = false, boundScValid_ = false;
    // The geometry the last draw uploaded. The arena's draws are a few vertices each and runs of them
    // repeat one buffer, so re-uploading and re-binding it per draw cost 5 ms a frame.
    // The comparison reads a CPU copy of what was uploaded, not the upload ring: the ring is host-visible
    // memory, write-combined and uncached on AMD, where reading it back cost ~3 ms a field frame on a
    // Ryzen 2200G (Vega 8).
    struct VbCache { const void* src = nullptr; uint32_t bytes = 0; Alloc alloc{}; std::vector<uint8_t> copy; };
    std::array<VbCache, 16> vbLast_{}; uint32_t vbCount_ = 0; bool vbValid_ = false;
    void InvalidateBinds() {
        boundPipeline_ = VK_NULL_HANDLE; boundSet_ = VK_NULL_HANDLE;
        boundBlend_[0] = boundBlend_[1] = boundBlend_[2] = boundBlend_[3] = -1;
        boundVpValid_ = boundScValid_ = false; vbValid_ = false;
    }
    // D2: submissions successfully queued, published by Submit (render thread) after
    // vkQueueSubmit and read by DeliverLate (title thread). This atomic counter, plus
    // the VkFence each Late slot resolved at record time, replaces the old submitFences_
    // unordered_map that DeliverLate find()ed while Submit inserted/erased it: there is
    // no shared mutable container left to race, and Submit pays one atomic store per
    // segment, nothing per draw.
    std::atomic<uint64_t> submitCounter_{0};
    // D3D8 visibility tests: while the count-enable state is set every draw gets an
    // occlusion query of its own; ClearReport forgets them and GetReport sums them
    // into the 16-byte hardware report. The pool is reset when a command segment
    // opens (vkCmdResetQueryPool is illegal inside a render pass).
    VkQueryPool visPool_ = VK_NULL_HANDLE;
    // XBE_VK_TRACE_GPU_TIME: two timestamps per frame slot (segment start, segment end).
    VkQueryPool gpuTimePool_ = VK_NULL_HANDLE;
    double gpuTickNs_ = 0.0;
    void ReadGpuTime(Frame& f);
    static constexpr uint32_t kVisQueries = 512;
    uint32_t visNext_ = 0;
    std::vector<uint32_t> visCounted_;
    // Visibility reports (#160; XBE_VIS_ASYNC=0 turns this off): a report is written once the GPU is past its draws instead of
    // submitting and waiting at the report. Each segment copies the slots it counted into its frame's
    // readback buffer when it is submitted (the next segment's pool reset clears them); a report waits,
    // unwritten (the title sees it pending), until that segment's fence has signalled.
    struct VisPending {
        uint32_t guest_addr = 0, test_index = 0;
        std::vector<uint32_t> slots;
        double spp = 1.0;
        int frame = -1;       // the frame whose readback buffer holds the last slot, -1: no slots
        uint64_t gen = 0;     // the segment that counted the last slot
        bool submitted = false;
    };
    bool visAsync_ = false;
    std::vector<VisPending> visPending_;
    std::vector<uint32_t> visSegSlots_;  // slots counted in the open segment, copied when it is submitted
    uint64_t visSlotGen_[kVisQueries] = {};
    int visSlotFrame_[kVisQueries] = {};
    uint16_t visBusy_[kVisQueries] = {};  // pending reports that still have to read the slot
    VkBuffer visRb_[kFrames] = {};
    VkDeviceMemory visRbm_[kFrames] = {};
    const uint64_t* visRbMap_[kFrames] = {};
    bool visRbCoherent_[kFrames] = {};
    double VisSpp() const;
    void WriteVisReport(uint32_t guest_addr, uint32_t test_index, size_t counted, uint64_t total, double spp);
    void DeliverVisReports();
public:
    bool VisibilityAsync() const override { return visAsync_; }
private:
    // diagnostic counters: draws/vertices counted since the last clear
    uint32_t visDraws_ = 0, visVerts_ = 0;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;
    std::filesystem::path pipelineCacheFile_;
    VkDescriptorPool imguiPool_ = VK_NULL_HANDLE;
    VkFormat depthFormat_ = VK_FORMAT_D24_UNORM_S8_UINT;
    bool anisotropy_ = false, fillNonSolid_ = false, bc_ = false;
    std::unordered_map<uint64_t, VkShaderModule> modules_;
    // D4: hashes whose HLSL failed to compile this run (kept out of modules_, which
    // never holds a null module); a vkCreateShaderModule failure is not put here, so
    // the next bind retries it instead of caching the failure.
    std::unordered_set<uint64_t> failedModules_;
    std::unordered_map<uint64_t, uint64_t> shaderSrc_;
    std::unordered_map<uint64_t, VkPipeline> pipelines_, blitPipelines_;
    std::unordered_map<uint64_t, VkRenderPass> passes_;
    std::unordered_map<uint64_t, VkSampler> samplers_;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, uint64_t> targetUsed_;
    std::unordered_map<uint64_t, Tex> textures_;
    std::unordered_map<uint32_t, Late> late_;
    // Recursive because Submit (which can run nested inside RecordLate's
    // PrepareCopySource flush) may need it on its D7 failure path while RecordLate
    // already holds it.
    std::recursive_mutex lateLock_;
    std::atomic<uint64_t> presentsSeen_{0};
    Target* boundRt_ = nullptr;
    Target* boundDs_ = nullptr;
    Target* drawRt_ = nullptr;
    Target* drawDs_ = nullptr;
    uint32_t guestW_ = 640, guestH_ = 480, bbW_ = 0, bbH_ = 0;
    float scale_ = 1.0f, widen_ = 1.0f, hostAspect_ = 0.0f;
    ImageRes lut_;
    uint8_t ramp_[768] = {};
    bool rampDirty_ = false, gamma_ = false;
    ImageRes nullImage_;
    VkSampler nullSampler_ = VK_NULL_HANDLE;
    Assembled asm_;
    FILE* cap_ = nullptr;
    std::filesystem::path capDir_;
    uint32_t capI_ = 0, capRt_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fpsT_ = std::chrono::steady_clock::now();
    uint64_t fpsN_ = 0;
    VkPerfClock::time_point perfT_ = VkPerfClock::now();
    uint64_t perfFrames_ = 0;
    uint64_t presentLogged_ = 0;
    bool destroyed_ = false;
};
}  // namespace

// The handover functions of vulkan.h: external, in gpu::, over the anonymous state above.
void SetVulkanInstanceExtensions(const char* const* extensions, uint32_t count) {
    std::lock_guard lock(g_handover_lock);
    g_extension_storage.clear(); g_extensions.clear();
    for (uint32_t i = 0; i < count; i++) g_extension_storage.emplace_back(extensions[i]);
    for (auto& e : g_extension_storage) g_extensions.push_back(e.c_str());
}
VkInstance VulkanInstance() {
    std::lock_guard lock(g_handover_lock);
    if (g_instance) return g_instance;
    std::vector<const char*> exts = g_extensions;
    auto add = [&](const char* name) {
        if (std::find_if(exts.begin(), exts.end(), [&](const char* e) { return !std::strcmp(e, name); }) == exts.end()) exts.push_back(name);
    };
    add(VK_KHR_SURFACE_EXTENSION_NAME);
    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> avail(count);
    vkEnumerateInstanceExtensionProperties(nullptr, &count, avail.data());
    for (auto& a : avail) if (!std::strcmp(a.extensionName, VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME)) add(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
    std::vector<const char*> layers;
    if (VkDebugEnabled()) {
        uint32_t lcount = 0; vkEnumerateInstanceLayerProperties(&lcount, nullptr);
        std::vector<VkLayerProperties> lavail(lcount); vkEnumerateInstanceLayerProperties(&lcount, lavail.data());
        bool haveLayer = false;
        for (auto& l : lavail) if (!std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation")) haveLayer = true;
        if (haveLayer) layers.push_back("VK_LAYER_KHRONOS_validation");
        else LOGW("vulkan: XBE_VK_DEBUG set but VK_LAYER_KHRONOS_validation is not available");
        bool haveDebug = false;
        for (auto& a : avail) if (!std::strcmp(a.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) haveDebug = true;
        if (haveDebug) add(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        else LOGW("vulkan: XBE_VK_DEBUG set but VK_EXT_debug_utils is not available");
    }
    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "xbe-recomp"; appInfo.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &appInfo; ci.enabledExtensionCount = uint32_t(exts.size()); ci.ppEnabledExtensionNames = exts.data();
    ci.enabledLayerCount = uint32_t(layers.size()); ci.ppEnabledLayerNames = layers.data();
    VkDebugUtilsMessengerCreateInfoEXT msgCi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    if (VkDebugEnabled() && !layers.empty()) {
        msgCi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        msgCi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        msgCi.pfnUserCallback = VkDebugCallback;
        ci.pNext = &msgCi;
    }
    if (vkCreateInstance(&ci, nullptr, &g_instance) != VK_SUCCESS) { LOGE("vulkan: vkCreateInstance failed"); g_instance = VK_NULL_HANDLE; return g_instance; }
    if (VkDebugEnabled() && !layers.empty() && g_instance) {
        auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(g_instance, "vkCreateDebugUtilsMessengerEXT"));
        if (fn && fn(g_instance, &msgCi, nullptr, &g_vkMessenger) != VK_SUCCESS) g_vkMessenger = VK_NULL_HANDLE;
        LOGI("vulkan: XBE_VK_DEBUG validation layer + debug utils enabled (messenger %p)", (void*)g_vkMessenger);
    }
    return g_instance;
}
void SetVulkanSurface(VkInstance instance, VkSurfaceKHR surface) {
    std::lock_guard lock(g_handover_lock);
    g_instance = instance; g_surface = surface;
    g_handles.instance = instance; g_handles.surface = surface;
}
VkSurfaceKHR VulkanSurface() { std::lock_guard lock(g_handover_lock); return g_surface; }
const VulkanHandles& GetVulkanHandles() { return g_handles; }

namespace {
uint32_t VulkanBackend::FindMemory(uint32_t typeBits, VkMemoryPropertyFlags props) const {
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(physical_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((typeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) return i;
    // D6: no match is UINT32_MAX, never type 0: type 0 may not be in typeBits at all, and
    // every caller now bails on the sentinel instead of binding/mapping through it.
    return UINT32_MAX;
}
uint32_t VulkanBackend::FindHostMemory(uint32_t typeBits, bool& coherent) const {
    coherent = true;
    uint32_t t = FindMemory(typeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (t != UINT32_MAX) return t;
    // D6: fall back to HOST_VISIBLE alone, not to an arbitrary type; the caller then
    // flushes before GPU reads and invalidates before CPU reads.
    coherent = false;
    return FindMemory(typeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
}
VkImageView VulkanBackend::MakeView(VkImage image, VkFormat fmt, VkImageViewType type, VkImageAspectFlags aspect, uint32_t levels, uint32_t layers) {
    VkImageViewCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ci.image = image; ci.viewType = type; ci.format = fmt;
    ci.subresourceRange.aspectMask = aspect; ci.subresourceRange.levelCount = levels; ci.subresourceRange.layerCount = layers;
    VkImageView view = VK_NULL_HANDLE; vkCreateImageView(device_, &ci, nullptr, &view); return view;
}
constexpr VkDeviceSize kTexBlockSize = 64ull << 20;
bool VulkanBackend::TexSubAlloc(uint32_t type, VkDeviceSize size, VkDeviceSize align, ImageRes& r) {
    if (size > kTexBlockSize / 4) return false;  // big images keep a dedicated allocation
    align = std::max<VkDeviceSize>(align, 1);
    auto fit = [&](uint32_t bi) {
        TexBlock& b = texBlocks_[bi];
        for (auto it = b.free.begin(); it != b.free.end(); ++it) {
            const VkDeviceSize start = it->first, len = it->second;
            const VkDeviceSize at = (start + align - 1) / align * align;
            if (at + size > start + len) continue;
            b.free.erase(it);
            if (at > start) b.free[start] = at - start;
            if (at + size < start + len) b.free[at + size] = start + len - (at + size);
            r.block = bi; r.offset = at; r.size = size;
            return true;
        }
        return false;
    };
    for (uint32_t bi = 0; bi < texBlocks_.size(); bi++)
        if (texBlocks_[bi].mem && texBlocks_[bi].type == type && fit(bi)) return true;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = kTexBlockSize; ai.memoryTypeIndex = type;
    TexBlock nb; nb.type = type;
    if (vkAllocateMemory(device_, &ai, nullptr, &nb.mem) != VK_SUCCESS) return false;  // caller falls back
    nb.free[0] = kTexBlockSize;
    texBlocks_.push_back(std::move(nb));
    return fit(uint32_t(texBlocks_.size() - 1));
}
void VulkanBackend::TexSubFree(ImageRes& r) {
    if (r.block >= texBlocks_.size()) return;
    auto& fl = texBlocks_[r.block].free;
    VkDeviceSize start = r.offset, len = r.size;
    auto next = fl.lower_bound(start);
    if (next != fl.end() && start + len == next->first) { len += next->second; next = fl.erase(next); }
    if (next != fl.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == start) { start = prev->first; len += prev->second; fl.erase(prev); }
    }
    fl[start] = len;
    r.block = UINT32_MAX;
}
ImageRes VulkanBackend::CreateImage(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                                    uint32_t layers, VkImageType type, uint32_t mips, bool pooled, VkSampleCountFlagBits samples) {
    ImageRes r; r.format = fmt; r.w = std::max(w, 1u); r.h = std::max(h, 1u); r.layers = layers;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = type; ci.format = fmt; ci.extent = {r.w, r.h, type == VK_IMAGE_TYPE_3D ? layers : 1};
    ci.mipLevels = mips; ci.arrayLayers = type == VK_IMAGE_TYPE_3D ? 1 : layers; ci.samples = samples;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL; ci.usage = usage; ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (layers == 6 && type == VK_IMAGE_TYPE_2D) ci.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (vkCreateImage(device_, &ci, nullptr, &r.image) != VK_SUCCESS) return r;
    VkMemoryRequirements mr; vkGetImageMemoryRequirements(device_, r.image, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size; ai.memoryTypeIndex = FindMemory(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    // D6: bail cleanly (destroying the partial image) when no type fits, allocation
    // fails, or the bind fails, instead of handing out an image bound to nothing.
    if (ai.memoryTypeIndex == UINT32_MAX) { vkDestroyImage(device_, r.image, nullptr); r.image = VK_NULL_HANDLE; return r; }
    if (pooled && TexSubAlloc(ai.memoryTypeIndex, mr.size, mr.alignment, r)) {
        if (vkBindImageMemory(device_, r.image, texBlocks_[r.block].mem, r.offset) != VK_SUCCESS) { DestroyImage(r); return r; }
    } else {
        if (vkAllocateMemory(device_, &ai, nullptr, &r.mem) != VK_SUCCESS) {
            vkDestroyImage(device_, r.image, nullptr); r.image = VK_NULL_HANDLE; return r;
        }
        if (vkBindImageMemory(device_, r.image, r.mem, 0) != VK_SUCCESS) { DestroyImage(r); return r; }
    }
    VkImageViewType vt = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : layers == 6 ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D;
    r.view = MakeView(r.image, fmt, vt, aspect, mips, type == VK_IMAGE_TYPE_3D ? 1 : layers);
    if (!r.view) { DestroyImage(r); return r; }
    if ((aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && samples == VK_SAMPLE_COUNT_1_BIT) {
        r.srvView = MakeView(r.image, fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1);
        if (!r.srvView) { DestroyImage(r); return r; }
    }
    return r;
}
void VulkanBackend::DestroyImage(ImageRes& r) {
    if (!device_) return;
    if (r.srvView) vkDestroyImageView(device_, r.srvView, nullptr);
    if (r.view) vkDestroyImageView(device_, r.view, nullptr);
    if (r.image) vkDestroyImage(device_, r.image, nullptr);
    if (r.mem) vkFreeMemory(device_, r.mem, nullptr);
    if (r.block != UINT32_MAX) TexSubFree(r);
    r = ImageRes{};
}
void VulkanBackend::DeferDestroyImage(ImageRes r) { if (r.image) Cur().garbage.push_back([this, r]() mutable { DestroyImage(r); }); }
void VulkanBackend::TransitionRaw(VkImage image, VkImageLayout& cur, VkImageLayout want, VkImageAspectFlags aspect) {
    if (cur == want) return;
    FlushPass();  // a barrier may not be recorded inside a render pass
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout = cur; b.newLayout = want; b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image; b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS; b.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
    auto stageAccess = [](VkImageLayout l, VkAccessFlags& a, VkPipelineStageFlags& s) {
        switch (l) {
            case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: a = VK_ACCESS_TRANSFER_WRITE_BIT; s = VK_PIPELINE_STAGE_TRANSFER_BIT; break;
            case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: a = VK_ACCESS_TRANSFER_READ_BIT; s = VK_PIPELINE_STAGE_TRANSFER_BIT; break;
            case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL: a = VK_ACCESS_SHADER_READ_BIT; s = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT; break;
            case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: a = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT; s = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT; break;
            case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: a = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT; s = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT; break;
            case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: a = 0; s = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT; break;
            default: a = 0; s = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT; break;
        }
    };
    VkAccessFlags sa, da; VkPipelineStageFlags ss, ds; stageAccess(cur, sa, ss); stageAccess(want, da, ds);
    b.srcAccessMask = sa; b.dstAccessMask = da;
    vkCmdPipelineBarrier(Cmd(), ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
    cur = want;
}
void VulkanBackend::Transition(ImageRes& r, VkImageLayout want) {
    bool depth = r.format == VK_FORMAT_D24_UNORM_S8_UINT || r.format == VK_FORMAT_D32_SFLOAT_S8_UINT || r.format == VK_FORMAT_D32_SFLOAT || r.format == VK_FORMAT_D16_UNORM;
    VkImageAspectFlags aspect = depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | (r.format == VK_FORMAT_D24_UNORM_S8_UINT || r.format == VK_FORMAT_D32_SFLOAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT);
    TransitionRaw(r.image, r.layout, want, aspect);
}
VkRenderPass VulkanBackend::RenderPassFor(VkFormat color, VkFormat depth, bool hasColor, bool hasDepth, bool motion) {
    motion = motion && hasColor;
    uint64_t key = (uint64_t(hasColor) << 63) | (uint64_t(hasDepth) << 62) | (uint64_t(motion) << 61) | (uint64_t(color) << 20) | uint64_t(depth);
    auto it = passes_.find(key); if (it != passes_.end()) return it->second;
    VkAttachmentDescription at[3]{}; VkAttachmentReference refs[3]{}; uint32_t n = 0;
    const VkAttachmentReference* colorRef = nullptr; const VkAttachmentReference* depthRef = nullptr;
    if (hasColor) {
        at[n].format = color; at[n].samples = VK_SAMPLE_COUNT_1_BIT; at[n].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        at[n].storeOp = VK_ATTACHMENT_STORE_OP_STORE; at[n].initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        at[n].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL; refs[n] = {n, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        colorRef = &refs[n]; n++;
        if (motion) {  // right after the colour: pColorAttachments is refs[0..1]
            at[n] = at[n - 1]; at[n].format = kMotionFormat; refs[n] = {n, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}; n++;
        }
    }
    if (hasDepth) {
        at[n].format = depth; at[n].samples = VK_SAMPLE_COUNT_1_BIT; at[n].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        at[n].storeOp = VK_ATTACHMENT_STORE_OP_STORE; at[n].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        at[n].stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE; at[n].initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        at[n].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL; refs[n] = {n, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        depthRef = &refs[n]; n++;
    }
    VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = hasColor ? (motion ? 2 : 1) : 0; sub.pColorAttachments = colorRef; sub.pDepthStencilAttachment = depthRef;
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL; dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = dep.srcStageMask;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = n; ci.pAttachments = at; ci.subpassCount = 1; ci.pSubpasses = &sub; ci.dependencyCount = 1; ci.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE; vkCreateRenderPass(device_, &ci, nullptr, &rp); passes_[key] = rp; return rp;
}
void VulkanBackend::EnsureRecording() {
    if (recording_) return;
    Frame& f = Cur();
    if (f.fencePending) WaitFrame(f);
    if (visAsync_) DeliverVisReports();  // this frame's last segment is done: its reports before its buffer is reused
    vkResetCommandBuffer(f.cmd, 0); vkResetDescriptorPool(device_, f.pool, 0); f.used = 0; f.sets = 0; f.gen = ++segmentGen_; f.uploadFlushMems.clear();
    passOpen_ = false;  // the reset command buffer holds no pass
    vscValid_ = dcValid_ = setValid_ = false;  // and none of the last segment's allocations
    InvalidateBinds();                         // nor any of its bindings
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkBeginCommandBuffer(f.cmd, &bi); recording_ = true;
    if (visPool_) vkCmdResetQueryPool(f.cmd, visPool_, 0, kVisQueries);
    if (gpuTimePool_) {
        const uint32_t q = uint32_t(&f - frames_) * 2;
        vkCmdResetQueryPool(f.cmd, gpuTimePool_, q, 2);
        vkCmdWriteTimestamp(f.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, gpuTimePool_, q);
    }
}
// An allocation is only valid in the segment that will record its use: it must be
// handed out while that segment is open, stamped with its generation. Anything
// handed out before EnsureRecording opens the segment is reset away by it - the
// upload ring offset is reused and the descriptor set freed - which is the stale
// case this counts. Both allocators call EnsureRecording first, so this stays 0;
// it fires if that ordering is ever broken again.
void VulkanBackend::CheckAllocGeneration(const char* what) {
    Frame& f = Cur();
    if (recording_ && f.gen == segmentGen_) return;
    g_vkPerf.staleAlloc++;
    LOG_FIRST(16, "vulkan: stale %s allocation: no open segment (frame gen %llu, segment gen %llu, present %llu)", what, (unsigned long long)f.gen, (unsigned long long)segmentGen_, (unsigned long long)presents_);
}
// Outside any render pass, before work that allocates a descriptor set (and before
// its uploads, since a flush restarts the upload ring as well): a segment that has
// used its pool is submitted here, because inside a pass it cannot be.
void VulkanBackend::EnsureSetRoom() { if (recording_ && Cur().sets >= kSetsPerSegment) Flush(); }
void VulkanBackend::RunGarbage(Frame& f) { for (auto& fn : f.garbage) fn(); f.garbage.clear(); }
void VulkanBackend::WaitFrame(Frame& f) {
    if (f.fencePending) { vkWaitForFences(device_, 1, &f.fence, VK_TRUE, UINT64_MAX); f.fencePending = false; ReadGpuTime(f); }
    RunGarbage(f);
}
// GPU time of the segment whose fence has just signalled, summed into g_gpuTimeNs for the pacing line.
static std::atomic<uint64_t> g_gpuTimeNs{0}, g_gpuSegments{0}, g_gpuMaxSegNs{0};
void VulkanBackend::ReadGpuTime(Frame& f) {
    if (!f.timed) return;
    f.timed = false;
    uint64_t ts[2] = {};
    const uint32_t q = uint32_t(&f - frames_) * 2;
    if (vkGetQueryPoolResults(device_, gpuTimePool_, q, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return;
    if (ts[1] < ts[0]) return;
    const uint64_t ns = uint64_t(double(ts[1] - ts[0]) * gpuTickNs_);
    g_gpuTimeNs.fetch_add(ns, std::memory_order_relaxed);
    g_gpuSegments.fetch_add(1, std::memory_order_relaxed);
    uint64_t m = g_gpuMaxSegNs.load(std::memory_order_relaxed);
    while (ns > m && !g_gpuMaxSegNs.compare_exchange_weak(m, ns, std::memory_order_relaxed)) {}
}
void VulkanBackend::DiscardRecordedLate() {
    // D7/D3: called only when a segment never reached the queue. Every Late slot
    // stamped ahead of submitCounter_ was recorded into that segment and will never
    // run, so clear its stamp: DeliverLate must not deliver its buffer, and
    // RecordLate may reuse the slot (the GPU never wrote it).
    std::lock_guard lock(lateLock_);
    uint64_t submitted = submitCounter_.load(std::memory_order_acquire);
    for (auto& [data, l] : late_) {
        (void)data;
        for (int i = 0; i < kFrames; i++)
            if (l.fence[i] > submitted) { l.fence[i] = 0; l.submitFence[i] = VK_NULL_HANDLE; }
    }
}
void VulkanBackend::Submit(bool wait, VkSemaphore waitSem, VkSemaphore signalSem) {
    if (!recording_) { if (wait && device_) vkQueueWaitIdle(queue_); return; }
    FlushPass();  // a segment may not end inside a render pass
    Frame& f = Cur();
    if (visAsync_ && !visSegSlots_.empty()) {
        // XBE_VIS_ASYNC: this segment's counts, kept past the next segment's pool reset
        const int fi = int(&f - frames_);
        for (uint32_t slot : visSegSlots_)
            vkCmdCopyQueryPoolResults(f.cmd, visPool_, slot, 1, visRb_[fi], slot * sizeof(uint64_t), sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(f.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
        visSegSlots_.clear();
    }
    if (gpuTimePool_) vkCmdWriteTimestamp(f.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpuTimePool_, uint32_t(&f - frames_) * 2 + 1);
    // D7: every result is checked. On any failure the fence is left not pending and
    // submitCounter_ does not advance, so the next WaitFrame cannot block forever
    // on a fence that was reset but never submitted; the failure is logged loudly
    // here, once, at its cause (the backend interface returns void).
    VkResult endR = vkEndCommandBuffer(f.cmd); recording_ = false;
    // The ended segment's descriptor sets and upload allocations die with it: the next
    // EnsureRecording resets the pool and ring. Forget them now, or a draw whose state
    // matches the last one reuses the cached set and binds it after that reset (a freed
    // set: VUID "Invalid VkDescriptorSet"; what it reads depends on the driver).
    vscValid_ = dcValid_ = setValid_ = false;
    InvalidateBinds();
    if (endR != VK_SUCCESS) {
        LOGE("vulkan: vkEndCommandBuffer failed %d; segment dropped, fence not marked pending", int(endR));
        DiscardRecordedLate();
        return;
    }
    VkResult resetR = vkResetFences(device_, 1, &f.fence);
    if (resetR != VK_SUCCESS) {
        LOGE("vulkan: vkResetFences failed %d; segment not submitted, fence not marked pending", int(resetR));
        DiscardRecordedLate();
        return;
    }
    // D6: non-coherent upload memory must be flushed before the queue reads it.
    if (!f.uploadCoherent && f.uploadMem) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = f.uploadMem; range.offset = 0; range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(device_, 1, &range);
    }
    for (VkDeviceMemory mem : f.uploadFlushMems) {
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = mem; range.offset = 0; range.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(device_, 1, &range);
    }
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &f.cmd;
    if (waitSem) { si.waitSemaphoreCount = 1; si.pWaitSemaphores = &waitSem; si.pWaitDstStageMask = &stage; }
    if (signalSem) { si.signalSemaphoreCount = 1; si.pSignalSemaphores = &signalSem; }
    VkResult submitR = vkQueueSubmit(queue_, 1, &si, f.fence);
    if (submitR != VK_SUCCESS) {
        LOGE("vulkan: vkQueueSubmit failed %d; fence left unsignalled and not marked pending, submission not counted", int(submitR));
        DiscardRecordedLate();
        return;
    }
    f.fencePending = true;
    f.timed = gpuTimePool_ != VK_NULL_HANDLE;
    if (visAsync_)
        for (VisPending& r : visPending_)
            if (r.frame == int(&f - frames_) && r.gen == f.gen) r.submitted = true;
    // D2: publish the submission only after vkQueueSubmit succeeded; DeliverLate
    // (title thread) reads this atomic and the per-slot VkFence, never a shared map.
    submitCounter_.fetch_add(1, std::memory_order_release);
    if (wait) { WaitFrame(f); f.used = 0; }
}
void VulkanBackend::Flush() { Submit(true); }
// Visibility tests (hardware model): the title sets kMCountEnable while its test
// geometry draws, so Draw wraps each of those draws in an occlusion query and
// records it. ClearReport forgets them; GetReport writes the 16-byte report
// (time, count at +8, then 0 for done at +0x0C) once the GPU is past the draws.
// The console counts its own pixels, so host fragments are scaled back down.
void VulkanBackend::VisibilityBegin() {}
void VulkanBackend::VisibilityEnd() {}
void VulkanBackend::VisibilityClear() {
    visCounted_.clear();
    if (!visAsync_) visNext_ = 0;  // asynchronous: a pending report may still read the first slots
    visDraws_ = 0;
    visVerts_ = 0;
    if (XBE_GETENV("XBE_TRACE_VISIBILITY")) LOGI("visibility clear");
}
void VulkanBackend::VisibilityReport(uint32_t guest_addr, uint32_t test_index) {
    if (!visPool_) return;
    // XBE_VIS_LEGACY=1 (diagnostic) leaves every report pending, the pre-fix
    // behaviour, to A/B whether delivered counts changed the title's decisions.
    static const bool legacyPending = XBE_GETENV("XBE_VIS_LEGACY") != nullptr;
    if (legacyPending) {
        if (XBE_GETENV("XBE_TRACE_VISIBILITY")) LOGI("visibility report legacy pending report=%08X", guest_addr);
        return;
    }
    if (visAsync_) {
        DeliverVisReports();
        VisPending r;
        r.guest_addr = guest_addr;
        r.test_index = test_index;
        r.slots = visCounted_;
        r.spp = VisSpp();
        r.submitted = true;  // no slots: nothing to wait for
        for (uint32_t slot : r.slots) {
            visBusy_[slot]++;
            if (visSlotGen_[slot] >= r.gen) { r.gen = visSlotGen_[slot]; r.frame = visSlotFrame_[slot]; }
        }
        // the last slot's segment is submitted unless it is the one still recording
        if (r.frame >= 0) r.submitted = !(recording_ && frames_[r.frame].gen == r.gen);
        visPending_.push_back(std::move(r));
        DeliverVisReports();
        return;
    }
    Flush();  // submit and wait: the counted draws have executed
    uint64_t total = 0;
    unsigned ready = 0;
    for (uint32_t slot : visCounted_) {
        uint64_t value = 0;
        const VkResult r = vkGetQueryPoolResults(device_, visPool_, slot, 1, sizeof(value), &value,
                                                 sizeof(value), 0);
        if (r == VK_SUCCESS) { total += value; ++ready; }
        else if (XBE_GETENV("XBE_TRACE_VISIBILITY"))
            LOGI("visibility report query %u not ready r=%d", slot, int(r));
    }
    double spp = 1.0;
    if (boundRt_ && boundRt_->gw && boundRt_->gh)
        spp = double(boundRt_->w) * double(boundRt_->h) / (double(boundRt_->gw) * double(boundRt_->gh));
    if (boundRt_ && boundRt_->ms.Valid()) spp *= msaa_;  // the query counts samples
    if (!(spp > 0.0)) spp = 1.0;
    uint32_t count = uint32_t(double(total) / spp + 0.5);
    // A test that drew any host fragment was visible: a one-pixel probe (a sun or
    // light flare test) covers fewer host fragments than spp, and rounding it to 0
    // would report it hidden.
    if (total && !count) count = 1;
    if (guest_addr) {
        uint32_t* rp = static_cast<uint32_t*>(kernel::HostPtr(guest_addr));
        rp[0] = uint32_t(presents_);
        rp[1] = 0;
        rp[2] = count;
        std::atomic_thread_fence(std::memory_order_release);
        rp[3] = 0;
    }
    if (XBE_GETENV("XBE_TRACE_VISIBILITY"))
        LOGI("visibility report test=%u report=%08X counted=%zu ready=%u pixels=%llu spp=%.3f count=%u",
             test_index, guest_addr, visCounted_.size(), ready, (unsigned long long)total, spp, count);
}
double VulkanBackend::VisSpp() const {
    double spp = 1.0;
    if (boundRt_ && boundRt_->gw && boundRt_->gh)
        spp = double(boundRt_->w) * double(boundRt_->h) / (double(boundRt_->gw) * double(boundRt_->gh));
    if (boundRt_ && boundRt_->ms.Valid()) spp *= msaa_;  // the query counts samples
    return spp > 0.0 ? spp : 1.0;
}
void VulkanBackend::WriteVisReport(uint32_t guest_addr, uint32_t test_index, size_t counted, uint64_t total, double spp) {
    uint32_t count = uint32_t(double(total) / spp + 0.5);
    if (total && !count) count = 1;  // a one-pixel probe drew: visible (see VisibilityReport)
    if (guest_addr) {
        uint32_t* rp = static_cast<uint32_t*>(kernel::HostPtr(guest_addr));
        rp[0] = uint32_t(presents_);
        rp[1] = 0;
        rp[2] = count;
        std::atomic_thread_fence(std::memory_order_release);
        rp[3] = 0;
    }
    if (XBE_GETENV("XBE_TRACE_VISIBILITY"))
        LOGI("visibility report test=%u report=%08X counted=%zu pixels=%llu spp=%.3f count=%u (delivered)",
             test_index, guest_addr, counted, (unsigned long long)total, spp, count);
}
// XBE_VIS_ASYNC: writes, in order, the pending reports whose last segment the GPU has finished
void VulkanBackend::DeliverVisReports() {
    size_t n = 0;
    bool invalidated[kFrames] = {};
    while (n < visPending_.size()) {
        const VisPending& r = visPending_[n];
        if (r.frame >= 0) {
            const Frame& f = frames_[r.frame];
            if (!r.submitted) break;
            if (f.gen == r.gen && f.fencePending && vkGetFenceStatus(device_, f.fence) != VK_SUCCESS) break;
        }
        uint64_t total = 0;
        for (uint32_t slot : r.slots) {
            const int fi = visSlotFrame_[slot];
            if (!visRbCoherent_[fi] && !invalidated[fi]) {
                VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
                range.memory = visRbm_[fi]; range.offset = 0; range.size = VK_WHOLE_SIZE;
                vkInvalidateMappedMemoryRanges(device_, 1, &range);
                invalidated[fi] = true;
            }
            total += visRbMap_[fi][slot];
            visBusy_[slot]--;
        }
        WriteVisReport(r.guest_addr, r.test_index, r.slots.size(), total, r.spp);
        n++;
    }
    visPending_.erase(visPending_.begin(), visPending_.begin() + n);
}
VulkanBackend::Alloc VulkanBackend::UploadAlloc(uint64_t size, uint64_t align) {
    // The ring belongs to the open segment: allocating after a submit but before the
    // next segment starts would hand out space that segment's reset then reuses.
    EnsureRecording(); CheckAllocGeneration("upload");
    Frame& f = Cur();
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= kUploadSize) { f.used = o + size; g_vkPerf.upload += size; return {f.upload, o, f.map + o}; }
    g_vkPerf.overflow++;
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = std::max<uint64_t>(size, 1);
    ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (vkCreateBuffer(device_, &ci, nullptr, &buf) != VK_SUCCESS) return {};
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(device_, buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    // D6: no suitable host memory, a failed allocate/bind, or a failed map hands out
    // nothing (callers already drop the draw on a null cpu) instead of arithmetic on null.
    bool coherent = true;
    ai.allocationSize = mr.size; ai.memoryTypeIndex = FindHostMemory(mr.memoryTypeBits, coherent);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &ai, nullptr, &mem) != VK_SUCCESS) { vkDestroyBuffer(device_, buf, nullptr); return {}; }
    if (vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS) { vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); return {}; }
    void* p = nullptr;
    if (vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p) { vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); return {}; }
    if (!coherent) f.uploadFlushMems.push_back(mem);  // D6: flushed in Submit
    f.garbage.push_back([this, buf, mem] { vkUnmapMemory(device_, mem); vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); });
    g_vkPerf.upload += size;
    return {buf, 0, static_cast<uint8_t*>(p)};
}
// ---- Init ----
bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    guestW_ = width; guestH_ = height;
    { std::lock_guard lock(g_handover_lock); instance_ = g_instance ? g_instance : VulkanInstance(); surface_ = g_surface; }
    if (!instance_) return false;
    if (!CreateDeviceAndSwap()) return false;
    {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_OCCLUSION;
        qi.queryCount = kVisQueries;
        if (vkCreateQueryPool(device_, &qi, nullptr, &visPool_) != VK_SUCCESS) {
            visPool_ = VK_NULL_HANDLE;
            LOGE("vulkan: visibility query pool creation failed; reports stay pending");
        }
    }
    // Each visibility report is written once the GPU is past its draws, instead of submitting and waiting
    // for it at the report; until then the title sees it pending (#160). XBE_VIS_ASYNC=0 waits as before.
    const char* visAsyncEnv = XBE_GETENV("XBE_VIS_ASYNC");  // XBE_VIS_ASYNC=0: visibility reports wait for the GPU, as before #160
    if (visPool_ && !(visAsyncEnv && visAsyncEnv[0] == '0')) {
        visAsync_ = true;
        for (int i = 0; i < kFrames && visAsync_; i++) {
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = kVisQueries * sizeof(uint64_t);
            bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            void* p = nullptr;
            VkMemoryRequirements mr{};
            VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            if (vkCreateBuffer(device_, &bi, nullptr, &visRb_[i]) != VK_SUCCESS) { visAsync_ = false; break; }
            vkGetBufferMemoryRequirements(device_, visRb_[i], &mr);
            ai.allocationSize = mr.size;
            ai.memoryTypeIndex = FindHostMemory(mr.memoryTypeBits, visRbCoherent_[i]);
            if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &ai, nullptr, &visRbm_[i]) != VK_SUCCESS ||
                vkBindBufferMemory(device_, visRb_[i], visRbm_[i], 0) != VK_SUCCESS ||
                vkMapMemory(device_, visRbm_[i], 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p) {
                visAsync_ = false;
                break;
            }
            visRbMap_[i] = static_cast<const uint64_t*>(p);
        }
        if (visAsync_) LOGI("vulkan: visibility reports delivered once the GPU is past them (XBE_VIS_ASYNC)");
        else LOGW("vulkan: XBE_VIS_ASYNC readback buffers failed; visibility reports stay synchronous");
    }
    // Diagnostic: XBE_VK_TRACE_GPU_TIME=1 (with XBE_VK_TRACE_PACING=1) times every submitted
    // segment on the GPU with a pair of timestamps and adds the GPU busy time per present to the
    // pacing line. Read back only after the segment's fence has signalled, so it adds no stall.
    // Off by default.
    if (XBE_GETENV("XBE_VK_TRACE_GPU_TIME")) {
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(physical_, &props);
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(physical_, &nq, nullptr);
        std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(physical_, &nq, qf.data());
        if (qfamily_ < nq && qf[qfamily_].timestampValidBits && props.limits.timestampPeriod > 0.0f) {
            VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            qi.queryType = VK_QUERY_TYPE_TIMESTAMP; qi.queryCount = 2 * kFrames;
            if (vkCreateQueryPool(device_, &qi, nullptr, &gpuTimePool_) == VK_SUCCESS) gpuTickNs_ = props.limits.timestampPeriod;
            else gpuTimePool_ = VK_NULL_HANDLE;
        }
        LOGI("vk-gpu-time: %s (tick %.3f ns)", gpuTimePool_ ? "on" : "unavailable on this queue", gpuTickNs_);
    }
    {
        VkDescriptorSetLayoutBinding b[10]{};
        for (int i = 0; i < 10; i++) { b[i].binding = uint32_t(i); b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT; }
        b[0].descriptorType = b[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        for (int i = 2; i < 6; i++) b[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        for (int i = 6; i < 10; i++) b[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = 10; ci.pBindings = b;
        vkCreateDescriptorSetLayout(device_, &ci, nullptr, &setLayout_);
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1; li.pSetLayouts = &setLayout_;
        vkCreatePipelineLayout(device_, &li, nullptr, &pipelineLayout_);
    }
    {
        VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; ci.queueFamilyIndex = qfamily_;
        vkCreateCommandPool(device_, &ci, nullptr, &pool_);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (auto& f : frames_) {
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = pool_; ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ai.commandBufferCount = 1;
            vkAllocateCommandBuffers(device_, &ai, &f.cmd);
            VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
            vkCreateFence(device_, &fi, nullptr, &f.fence);
            vkCreateSemaphore(device_, &si, nullptr, &f.imageAvailable);
            vkCreateSemaphore(device_, &si, nullptr, &f.renderFinished);
            // kSetsPerSegment sets of the one layout (2 uniform + 4 combined + 4
            // sampler descriptors each), so the set count is the only limit
            VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2 * kSetsPerSegment}, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * kSetsPerSegment}, {VK_DESCRIPTOR_TYPE_SAMPLER, 4 * kSetsPerSegment}};
            VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
            di.maxSets = kSetsPerSegment; di.poolSizeCount = 3; di.pPoolSizes = sizes;
            vkCreateDescriptorPool(device_, &di, nullptr, &f.pool);
            VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bi.size = kUploadSize;
            bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
            // D6: a ring that cannot be created, allocated, bound or mapped fails Init
            // outright; otherwise UploadAlloc would hand out f.map + o on a null map and
            // the first draw's memcpy would fault. Partial handles are destroyed and
            // nulled so Destroy does not touch them again.
            if (vkCreateBuffer(device_, &bi, nullptr, &f.upload) != VK_SUCCESS) {
                LOGE("vulkan: upload ring buffer creation failed; Init fails (D6)");
                return false;
            }
            VkMemoryRequirements mr; vkGetBufferMemoryRequirements(device_, f.upload, &mr);
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            mai.allocationSize = mr.size; mai.memoryTypeIndex = FindHostMemory(mr.memoryTypeBits, f.uploadCoherent);
            if (mai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &mai, nullptr, &f.uploadMem) != VK_SUCCESS) {
                LOGE("vulkan: upload ring allocation failed (no host-visible memory type or out of memory); Init fails (D6)");
                vkDestroyBuffer(device_, f.upload, nullptr); f.upload = VK_NULL_HANDLE;
                return false;
            }
            if (vkBindBufferMemory(device_, f.upload, f.uploadMem, 0) != VK_SUCCESS ||
                vkMapMemory(device_, f.uploadMem, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&f.map)) != VK_SUCCESS || !f.map) {
                LOGE("vulkan: upload ring bind/map failed; Init fails (D6)");
                f.map = nullptr;
                vkDestroyBuffer(device_, f.upload, nullptr); f.upload = VK_NULL_HANDLE;
                vkFreeMemory(device_, f.uploadMem, nullptr); f.uploadMem = VK_NULL_HANDLE;
                return false;
            }
        }
    }
    nullImage_ = CreateImage(1, 1, kBgra, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    {
        Transition(nullImage_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; VkClearColorValue black{};
        vkCmdClearColorImage(Cmd(), nullImage_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
        Transition(nullImage_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; si.magFilter = si.minFilter = VK_FILTER_NEAREST;
        vkCreateSampler(device_, &si, nullptr, &nullSampler_);
    }
    lut_ = CreateImage(256, 1, kBgra, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    for (int i = 0; i < 256; i++) ramp_[i] = ramp_[256 + i] = ramp_[512 + i] = uint8_t(i);
    rampDirty_ = true;
    scale_ = app::RenderScale(guestH_); widen_ = app::AspectWiden(); hostAspect_ = app::HostAspect();
    {
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(physical_, &props);
        char key[192];
        std::snprintf(key, sizeof(key), "%04x-%04x-drv%u.%u.%u-%02x%02x%02x%02x", props.vendorID, props.deviceID,
                      VK_VERSION_MAJOR(props.driverVersion), VK_VERSION_MINOR(props.driverVersion), VK_VERSION_PATCH(props.driverVersion),
                      props.pipelineCacheUUID[0], props.pipelineCacheUUID[1], props.pipelineCacheUUID[2], props.pipelineCacheUUID[3]);
        std::filesystem::path cacheDir = app::ExeDir() / "shadercache";
        SetSpirvCacheDir(cacheDir, key);
        pipelineCacheFile_ = cacheDir / key / "pipeline.bin";
        std::vector<uint8_t> blob;
        if (std::ifstream f(pipelineCacheFile_, std::ios::binary | std::ios::ate); f) {
            std::streamsize n = f.tellg();
            if (n > 0) { blob.resize(size_t(n)); f.seekg(0); f.read(reinterpret_cast<char*>(blob.data()), n); }
        }
        VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        ci.initialDataSize = blob.size(); ci.pInitialData = blob.data();
        if (vkCreatePipelineCache(device_, &ci, nullptr, &pipelineCache_) != VK_SUCCESS) pipelineCache_ = VK_NULL_HANDLE;
        LOGR("Vulkan adapter: %s (vendor %04x device %04x, driver %u)", props.deviceName, props.vendorID, props.deviceID, props.driverVersion);
        VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1024}, {VK_DESCRIPTOR_TYPE_SAMPLER, 1024}};
        VkDescriptorPoolCreateInfo di{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        di.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; di.maxSets = 1024; di.poolSizeCount = 2; di.pPoolSizes = ps;
        vkCreateDescriptorPool(device_, &di, nullptr, &imguiPool_);
        g_handles.instance = instance_; g_handles.physicalDevice = physical_; g_handles.device = device_;
        g_handles.graphicsQueue = queue_; g_handles.graphicsQueueFamily = qfamily_;
        g_handles.descriptorPool = imguiPool_; g_handles.pipelineCache = pipelineCache_;
        g_handles.renderPass = swapPass_; g_handles.dynamicRendering = false; g_handles.colorFormat = swapFormat_;
        g_handles.minImageCount = std::max<uint32_t>(uint32_t(swapImages_.size()), 2);
        g_handles.imageCount = uint32_t(swapImages_.size()); g_handles.msaaSamples = VK_SAMPLE_COUNT_1_BIT; g_handles.surface = surface_;
    }
    LOGI("vulkan: %ux%u guest, %ux%u window, render scale %.3f, HLSL->SPIR-V by %s", width, height, bbW_, bbH_, scale_, SpirvBackendName());
    return true;
}
bool VulkanBackend::CreateDeviceAndSwap() {
    uint32_t count = 0; vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count); vkEnumeratePhysicalDevices(instance_, &count, devices.data());
    int bestScore = -1; uint32_t bestFamily = 0;
    for (auto dev : devices) {
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(dev, &props);
        uint32_t qcount = 0; vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qcount); vkGetPhysicalDeviceQueueFamilyProperties(dev, &qcount, qfs.data());
        for (uint32_t i = 0; i < qcount; i++) {
            if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
            if (surface_) { VkBool32 present = VK_FALSE; vkGetPhysicalDeviceSurfaceSupportKHR(dev, i, surface_, &present); if (!present) continue; }
            int score = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 30 : props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 20 : 10;
            VkPhysicalDeviceFeatures feats; vkGetPhysicalDeviceFeatures(dev, &feats);
            if (feats.textureCompressionBC) score += 5;
            if (score > bestScore) { bestScore = score; physical_ = dev; bestFamily = i; }
            break;
        }
    }
    if (!physical_) { LOGE("vulkan: no physical device with a graphics queue"); return false; }
    qfamily_ = bestFamily;
    VkPhysicalDeviceFeatures feats; vkGetPhysicalDeviceFeatures(physical_, &feats);
    anisotropy_ = feats.samplerAnisotropy; fillNonSolid_ = feats.fillModeNonSolid; bc_ = feats.textureCompressionBC;
    std::vector<const char*> exts;
    if (surface_) exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = qfamily_; qi.queueCount = 1; qi.pQueuePriorities = &prio;
    VkPhysicalDeviceFeatures want{}; want.samplerAnisotropy = anisotropy_; want.fillModeNonSolid = fillNonSolid_; want.textureCompressionBC = bc_; want.depthClamp = feats.depthClamp;
    want.independentBlend = independentBlend_ = feats.independentBlend;  // the motion attachment blends unlike the colour
    VkDeviceCreateInfo ci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    ci.queueCreateInfoCount = 1; ci.pQueueCreateInfos = &qi; ci.enabledExtensionCount = uint32_t(exts.size()); ci.ppEnabledExtensionNames = exts.data(); ci.pEnabledFeatures = &want;
    if (vkCreateDevice(physical_, &ci, nullptr, &device_) != VK_SUCCESS) { LOGE("vulkan: vkCreateDevice failed"); return false; }
    vkGetDeviceQueue(device_, qfamily_, 0, &queue_);
    for (VkFormat f : {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D16_UNORM}) {
        VkFormatProperties fp; vkGetPhysicalDeviceFormatProperties(physical_, f, &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) { depthFormat_ = f; break; }
    }
    if (uint32_t want = app::Get().msaa; want > 1) {
        VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(physical_, &props);
        VkSampleCountFlags ok = props.limits.framebufferColorSampleCounts & props.limits.framebufferDepthSampleCounts & props.limits.framebufferStencilSampleCounts;
        uint32_t n = 1; while (n * 2 <= std::min(want, 8u) && (ok & (n * 2))) n *= 2;
        msaa_ = n;
        LOGI("vulkan: msaa %ux for the frame-sized targets (asked for %u)", msaa_, want);
    }
    const bool taauWanted = TaauAsked() || app::Get().temporal_upscaling;
    if (MotionAsked() || taauWanted) {  // before any shader: g_vs_motion adds the last frame's position to vertex programs
        if (msaa_ > 1) LOGW("vulkan: motion vectors need msaa 1 (it is %u): off", msaa_);
        else if (!independentBlend_) LOGW("vulkan: motion vectors need the independentBlend feature, which this GPU lacks: off");
        else {
            motion_ = g_vs_motion = true; taau_ = taauWanted;
            LOGI("vulkan: motion vectors in a second attachment of the frame-sized targets%s%s", MotionView() ? ", presented (XBE_VK_DEBUG_MOTION)" : "",
                 taau_ ? ", temporal upscaling" : "");
        }
    }
    if (surface_) return CreateSwapchain();
    bbW_ = guestW_; bbH_ = guestH_; swapExtent_ = {bbW_, bbH_}; swapFormat_ = kBgra;
    swapPass_ = RenderPassFor(swapFormat_, VK_FORMAT_UNDEFINED, true, false);
    // headless: the swap pass above loads; the offscreen present still works, nothing is shown
    offscreen_ = CreateImage(bbW_, bbH_, swapFormat_, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fi.renderPass = swapPass_; fi.attachmentCount = 1; fi.pAttachments = &offscreen_.view; fi.width = bbW_; fi.height = bbH_; fi.layers = 1;
    vkCreateFramebuffer(device_, &fi, nullptr, &offscreenFb_);
    return true;
}
bool VulkanBackend::CreateSwapchain() {
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps) != VK_SUCCESS) return false;
    uint32_t fcount = 0; vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &fcount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fcount); vkGetPhysicalDeviceSurfaceFormatsKHR(physical_, surface_, &fcount, formats.data());
    VkSurfaceFormatKHR chosen = formats.empty() ? VkSurfaceFormatKHR{kBgra, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR} : formats[0];
    for (auto& f : formats) if (f.format == kBgra && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) chosen = f;
    swapFormat_ = chosen.format; swapExtent_ = caps.currentExtent;
    if (swapExtent_.width == UINT32_MAX) {
        // Wayland: currentExtent is undefined and the swapchain extent becomes
        // the window size, so it must be the window's drawable size in pixels.
        VkExtent2D drawable = DrawableExtent();
        swapExtent_ = {std::clamp(drawable.width, caps.minImageExtent.width, caps.maxImageExtent.width),
                       std::clamp(drawable.height, caps.minImageExtent.height, caps.maxImageExtent.height)};
    }
    swapVsync_ = app::Get().vsync;
    uint32_t pcount = 0; vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &pcount, nullptr);
    std::vector<VkPresentModeKHR> modes(pcount); vkGetPhysicalDeviceSurfacePresentModesKHR(physical_, surface_, &pcount, modes.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if (!swapVsync_) { for (auto m : modes) if (m == VK_PRESENT_MODE_MAILBOX_KHR) mode = m; for (auto m : modes) if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) mode = m; }
    uint32_t imageCount = std::max<uint32_t>(kFrames, caps.minImageCount);
    if (caps.maxImageCount) imageCount = std::min(imageCount, caps.maxImageCount);
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = surface_; ci.minImageCount = imageCount; ci.imageFormat = chosen.format; ci.imageColorSpace = chosen.colorSpace;
    ci.imageExtent = swapExtent_; ci.imageArrayLayers = 1; ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE; ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR; ci.presentMode = mode; ci.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(device_, &ci, nullptr, &swapchain_) != VK_SUCCESS) { LOGE("vulkan: no swapchain"); return false; }
    uint32_t n = 0; vkGetSwapchainImagesKHR(device_, swapchain_, &n, nullptr);
    swapImages_.resize(n); vkGetSwapchainImagesKHR(device_, swapchain_, &n, swapImages_.data());
    if (!swapPass_) {
        VkAttachmentDescription at{}; at.format = swapFormat_; at.samples = VK_SAMPLE_COUNT_1_BIT;
        at.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; at.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        at.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED; at.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS; sub.colorAttachmentCount = 1; sub.pColorAttachments = &ref;
        // External dependencies make the UNDEFINED->COLOR_ATTACHMENT->PRESENT transitions
        // synchronised with the acquire semaphore (waited on at COLOR_ATTACHMENT_OUTPUT)
        // and with the present engine's read. Without them the layout transition is
        // unsynchronised and the presented image can be read while it is written.
        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL; deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT; deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].srcAccessMask = 0; deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].srcSubpass = 0; deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT; deps[1].dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT; deps[1].dstAccessMask = 0;
        VkRenderPassCreateInfo ri{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        ri.attachmentCount = 1; ri.pAttachments = &at; ri.subpassCount = 1; ri.pSubpasses = &sub;
        ri.dependencyCount = 2; ri.pDependencies = deps;
        vkCreateRenderPass(device_, &ri, nullptr, &swapPass_);
    }
    swapViews_.assign(n, VK_NULL_HANDLE); swapFbs_.assign(n, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < n; i++) {
        swapViews_[i] = MakeView(swapImages_[i], swapFormat_, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fi.renderPass = swapPass_; fi.attachmentCount = 1; fi.pAttachments = &swapViews_[i]; fi.width = swapExtent_.width; fi.height = swapExtent_.height; fi.layers = 1;
        vkCreateFramebuffer(device_, &fi, nullptr, &swapFbs_[i]);
    }
    bbW_ = swapExtent_.width; bbH_ = swapExtent_.height;
    { app::platform::Size drawable = app::platform::ClientSize();
      LOGI("vulkan: swapchain %ux%u (window drawable %ux%u, surface currentExtent %ux%u)", bbW_, bbH_, drawable.width, drawable.height, caps.currentExtent.width, caps.currentExtent.height); }
    return true;
}
void VulkanBackend::DestroySwapchain() {
    if (!device_) return;
    for (auto fb : swapFbs_) if (fb) vkDestroyFramebuffer(device_, fb, nullptr);
    for (auto v : swapViews_) if (v) vkDestroyImageView(device_, v, nullptr);
    swapFbs_.clear(); swapViews_.clear(); swapImages_.clear();
    if (swapchain_) vkDestroySwapchainKHR(device_, swapchain_, nullptr);
    swapchain_ = VK_NULL_HANDLE;
}
void VulkanBackend::ResizeSwapIfNeeded(bool force) {
    if (!surface_ || !swapchain_) return;
    VkSurfaceCapabilitiesKHR caps;
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_, surface_, &caps) != VK_SUCCESS) return;
    bool vsync = app::Get().vsync; VkExtent2D want = caps.currentExtent;
    if (want.width == UINT32_MAX) want = DrawableExtent();  // Wayland: the window size is the authority, every time
    if (!want.width || !want.height) return;  // no window yet, or minimised to zero
    want = {std::clamp(want.width, caps.minImageExtent.width, caps.maxImageExtent.width),
            std::clamp(want.height, caps.minImageExtent.height, caps.maxImageExtent.height)};
    if (!force && want.width == swapExtent_.width && want.height == swapExtent_.height && vsync == swapVsync_) return;
    Flush(); vkDeviceWaitIdle(device_); DestroySwapchain(); CreateSwapchain();
    g_handles.renderPass = swapPass_; g_handles.colorFormat = swapFormat_;
    g_handles.imageCount = uint32_t(swapImages_.size()); g_handles.minImageCount = std::max<uint32_t>(uint32_t(swapImages_.size()), 2);
}
// ---- targets ----
// Hor+ ultrawide widening: at app::HostAspect() (wider than 16:9, ultrawide on)
// the frame target is built wider than the guest's buffer by that aspect at the
// same height, so the guest's projection (overridden to the same aspect in
// src/game/hooks.cpp) shows more world at the sides at an unchanged vertical
// field of view. The gained columns sit half on each side (Target::dx); the
// XDK layer centres both the 3-D fold and the 2-D screen matrix by the same dx
// (sdk/runtime/xdk/d3d8.cpp FrameCentreShift), and BlitFrame presents the
// widened target whole. Off (aspect 0) every number here is the console's.
uint32_t VulkanBackend::WidenedGuestWidth() const {
    float aspect = app::HostAspect();
    if (aspect <= 0.0f) return guestW_;
    return std::max(guestW_, uint32_t(std::lround(float(guestH_) * aspect)));
}
GuestExtent VulkanBackend::BoundExtent(const Surface& s) const {
    GuestExtent e{}; SurfaceSize(s, e.w, e.h);
    const Target* t = boundRt_ ? boundRt_ : boundDs_;
    if (t && t->dx != 0 && t->gw == e.w && t->gh == e.h) { e.dx = t->dx; e.w = t->gw + uint32_t(std::lround(t->dx * 2)); }
    return e;
}
uint64_t VulkanBackend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    if (!(depth && (gw != guestW_ || gh != guestH_))) return key;
    return key | uint64_t(gw) << 34 | uint64_t(gh) << 48;
}
VulkanBackend::TargetSlot VulkanBackend::FindTargetSlot(const Surface& s, bool depth, uint64_t alt) {
    TargetSlot slot{}; slot.data = mem::VirtualFromPhysical(s.data); SurfaceSize(s, slot.gw, slot.gh);
    slot.key = SizedTargetKey(slot.data, depth, slot.gw, slot.gh) | alt;
    slot.it = targets_.find(slot.key);
    slot.sized = slot.it != targets_.end() && slot.it->second.gw == slot.gw && slot.it->second.gh == slot.gh;
    return slot;
}
Target* VulkanBackend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, 0);
    if (!slot.sized) return nullptr;
    targetUsed_[slot.data] = frame_; return &slot.it->second;
}
void VulkanBackend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (boundRt_ == &it->second || boundDs_ == &it->second) boundRt_ = boundDs_ = nullptr;
    DeferDestroyImage(it->second.res); DeferDestroyImage(it->second.fb); DeferDestroyImage(it->second.ms); DeferDestroyImage(it->second.mv); targets_.erase(it);
}
Target* VulkanBackend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, 0);
    targetUsed_[slot.data] = frame_;
    if (slot.sized) return &slot.it->second;
    if (slot.it != targets_.end()) ReleaseTarget(slot.it);
    Target t; t.depth = depth; t.gw = slot.gw; t.gh = slot.gh;
    uint32_t gw = IsFrameTarget(t) ? WidenedGuestWidth() : t.gw;
    t.dx = (gw - t.gw) / 2.0f;
    t.w = std::max(1u, uint32_t(std::lround(gw * scale_))); t.h = std::max(1u, uint32_t(std::lround(t.gh * scale_)));
    if (depth) t.res = CreateImage(t.w, t.h, depthFormat_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
    else t.res = CreateImage(t.w, t.h, kBgra, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!t.res.Valid()) return nullptr;
    if (motion_ && !depth && IsFrameTarget(t)) {
        t.mv = CreateImage(t.w, t.h, kMotionFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        if (t.mv.Valid()) {
            Transition(t.mv, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; VkClearColorValue zero{};
            vkCmdClearColorImage(Cmd(), t.mv.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
            Transition(t.mv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            LOG_FIRST(4, "vulkan: motion attachment %ux%u", t.w, t.h);
        } else LOG_FIRST(4, "vulkan: motion image %ux%u not created; this target has no motion", t.w, t.h);
    }
    if (msaa_ > 1 && IsFrameTarget(t)) {
        VkSampleCountFlagBits n = VkSampleCountFlagBits(msaa_);
        if (depth) t.ms = CreateImage(t.w, t.h, depthFormat_, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(depthFormat_) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)), 1, VK_IMAGE_TYPE_2D, 1, false, n);
        else t.ms = CreateImage(t.w, t.h, kBgra, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_TYPE_2D, 1, false, n);
        if (t.ms.Valid()) {
            msaaBytes_ += uint64_t(t.w) * t.h * 4 * msaa_;
            LOGI("vulkan: msaa %ux %s target %ux%u, %.1f MiB multisampled so far", msaa_, depth ? "depth" : "colour", t.w, t.h, msaaBytes_ / 1048576.0);
        } else LOG_FIRST(4, "vulkan: msaa image %ux%u not created; this target draws single-sampled", t.w, t.h);
    }
    t.data = slot.data; t.bytes = depth ? slot.gw * slot.gh * 4 : GuestPitch(slot.gw) * slot.gh;
    if (depth) {
        Transition(t.res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange range{VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT), 0, 1, 0, 1}; VkClearDepthStencilValue v{HostDepth(1.0f), 0};
        vkCmdClearDepthStencilImage(Cmd(), t.res.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range);
        Transition(t.res, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        if (t.ms.Valid()) {
            Transition(t.ms, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            vkCmdClearDepthStencilImage(Cmd(), t.ms.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, 1, &range);
            Transition(t.ms, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        }
    } else {
        Transition(t.res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}; VkClearColorValue black{};
        vkCmdClearColorImage(Cmd(), t.res.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
        Transition(t.res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (t.ms.Valid()) {
            Transition(t.ms, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            vkCmdClearColorImage(Cmd(), t.ms.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &range);
            Transition(t.ms, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
    }
    t.epoch = DirtyEpoch(slot.data); t.sig = MemSig(slot.data, t.bytes);
    g_vkPerf.targets++;
    auto& ref = targets_[slot.key] = std::move(t); return &ref;
}
bool VulkanBackend::TargetStale(uint32_t data) const {
    auto it = targetUsed_.find(data); uint64_t used = it == targetUsed_.end() ? 0 : it->second;
    return frame_ - used > kStaleFrames;
}
bool VulkanBackend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h)) ds = nullptr;
    if (!rt && !ds) return false;
    if (rt) { if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt); Transition(rt->res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL); rt->drawn = true; }
    if (ds) { Transition(ds->res, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL); ds->drawn = true; }
    boundRt_ = rt; boundDs_ = ds; return true;
}
// ---- shaders / pipelines ----
VkShaderModule VulkanBackend::CompileModule(const std::string& hlsl, const char* entry, bool fragment, uint64_t& hash) {
    // A vertex shader drawn as a point list must write PointSize (VUID-VkGraphicsPipelineCreateInfo-topology-08773).
    // 1 pixel, as on the D3D12 path; shaders.cpp adds the output under this define, so pixel shaders are unchanged.
    const std::string src = std::string(motion_ ? "#define XBE_MOTION 1\n" : "") +
                            (fragment ? (ReversedDepth() ? "#define XBE_PS_REVERSED_DEPTH 1\n" + hlsl : hlsl)
                                      : std::string("#define XBE_VS_POINTSIZE 1\n") +
                                            (ReversedDepth() ? "#define XBE_VS_REVERSED_DEPTH 1\n" : "") + hlsl);
    uint64_t seed = Hash(entry, std::strlen(entry), fragment ? 0x7073ull : 0x7673ull);
    hash = Hash(src.data(), src.size(), seed);
    auto it = modules_.find(hash); if (it != modules_.end()) return it->second;
    if (failedModules_.count(hash)) return VK_NULL_HANDLE;  // D4: known HLSL compile failure this run
    std::vector<uint32_t> words; std::string error; VkShaderModule mod = VK_NULL_HANDLE;
    if (CompileHlslToSpirv(src, entry, fragment, words, &error) && !words.empty()) {
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = words.size() * 4; ci.pCode = words.data();
        // D4: a failed create (e.g. SPIR-V from a truncated cache file that passed the
        // old magic-only check) is logged with the shader hash, the on-disk cache entry
        // is discarded so the next run recompiles it, and the null module is never
        // cached: the next bind retries instead of skipping every draw forever.
        VkResult r = vkCreateShaderModule(device_, &ci, nullptr, &mod);
        if (r != VK_SUCCESS) {
            LOGE("vulkan: vkCreateShaderModule failed %d for %s shader %016llx; discarding its shader-cache entry (D4)", int(r), fragment ? "ps" : "vs", (unsigned long long)hash);
            DiscardCachedSpirv(src, entry, fragment);
            return VK_NULL_HANDLE;
        }
    } else {
        LOGE("vulkan: %s shader compile failed: %s", fragment ? "ps" : "vs", error.c_str()); LOGE("%s", src.c_str());
        failedModules_.insert(hash);
        return VK_NULL_HANDLE;
    }
    if (mod) g_vkPerf.shaders++;
    modules_[hash] = mod; return mod;
}
void VulkanBackend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    auto it = shaderSrc_.find(sh.vkey);
    if (it != shaderSrc_.end()) {
        // D4: modules_ never holds null; a missing entry means a device-side create
        // failure, which falls through and retries instead of reading a cached null.
        auto mit = modules_.find(it->second);
        if (mit != modules_.end()) { sh.vs = mit->second; sh.vh = it->second; return; }
        if (failedModules_.count(it->second)) { sh.vs = VK_NULL_HANDLE; sh.vh = it->second; return; }
    }
    std::string src = sh.prog ? VertexProgramHlsl(s.vs->program, a.regs, a.decode) : FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
    if (sh.quad) src = QuadHlsl(std::move(src));
    sh.vs = CompileModule(src, "main", false, sh.vh); shaderSrc_[sh.vkey] = sh.vh;
}
void VulkanBackend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh) {
    constexpr uint64_t kSalt = 0x9E3779B97F4A7C15ull;
    auto it = shaderSrc_.find(sh.pkey ^ kSalt);
    if (it != shaderSrc_.end()) {
        auto mit = modules_.find(it->second);
        if (mit != modules_.end()) { sh.ps = mit->second; sh.ph = it->second; return; }
        if (failedModules_.count(it->second)) { sh.ps = VK_NULL_HANDLE; sh.ph = it->second; return; }
    }
    sh.ps = CompileModule(PixelHlsl(pk), "main", true, sh.ph); shaderSrc_[sh.pkey ^ kSalt] = sh.ph;
}
VkSampler VulkanBackend::GetSampler(const VkSamplerCreateInfo& ci) {
    uint64_t key = Hash(&ci, sizeof(ci));
    auto it = samplers_.find(key); if (it != samplers_.end()) return it->second;
    VkSampler s = VK_NULL_HANDLE; vkCreateSampler(device_, &ci, nullptr, &s); samplers_[key] = s; return s;
}
VkPipeline VulkanBackend::EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = pipelines_.find(h); if (it != pipelines_.end()) return it->second;
    VkVertexInputAttributeDescription attrs[16]; VkVertexInputBindingDescription binds[16];
    uint32_t na = 0, nb = 0; bool used[16] = {};
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        // SPIR-V location is NOT the guest register number: DXC/glslang number the
        // shader's ATTR<r> inputs sequentially (0,1,2,...) in declaration order
        // (VsInputs declares them in ascending register order, as this loop walks).
        // Using r here left every non-contiguous register set (e.g. regs 0,3,9)
        // reading undefined (0) attributes: positions survived (register 0 is
        // first) but texcoords were all zero, so textured draws sampled texel
        // (0,0) and the frame was the texture's corner colour, changing per frame.
        attrs[na].location = na; attrs[na].binding = (e >> 8) & 0xFF; attrs[na].format = VkFormatForDxgi(uint8_t(e & 0xFF)); attrs[na].offset = e >> 16; na++;
        used[attrs[na - 1].binding] = true;
    }
    // Unlike D3D12, Vulkan bakes each binding's stride into the pipeline. Use
    // the same keyed strides for creation and lookup, even across later draws.
    for (uint32_t b = 0; b < 16; b++) if (used[b]) { binds[nb].binding = b; binds[nb].stride = k.strides[b]; binds[nb].inputRate = VK_VERTEX_INPUT_RATE_VERTEX; nb++; }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = nb; vi.pVertexBindingDescriptions = binds; vi.vertexAttributeDescriptionCount = na; vi.pVertexAttributeDescriptions = attrs;
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = k.topo == 0 ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST : k.topo == 1 ? (k.strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST) : (k.strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = (k.fill == 0x1B01 && fillNonSolid_) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.cullMode = k.cull ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    rs.frontFace = k.ccw ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE; rs.lineWidth = 1.0f;
    rs.depthClampEnable = VK_FALSE;
    // k.zbias is the title's constant offset in 24-bit depth steps. Vulkan scales depthBiasConstantFactor
    // by the attachment's minimum resolvable difference r, which is one such step for D24 (2^-24) and for
    // D32F at the depths a scene uses (z in [0.5, 1): r = 2^-24), and 256 of them for a D16 fallback.
    if (k.zbias || k.zslope != 0) {
        rs.depthBiasEnable = VK_TRUE;
        const float sign = ReversedDepth() ? -1.0f : 1.0f;  // a push back is toward 0 in reversed depth
        rs.depthBiasConstantFactor = sign * float(k.zbias) / (depthFormat_ == VK_FORMAT_D16_UNORM ? 256.0f : 1.0f);
        rs.depthBiasSlopeFactor = sign * k.zslope;
    }
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VkSampleCountFlagBits(k.samples > 1 ? k.samples : 1);
    VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    dss.depthTestEnable = k.zen; dss.depthWriteEnable = k.zwrite; dss.depthCompareOp = DepthCmpOp(k.zfunc); dss.stencilTestEnable = k.sten;
    VkStencilOpState sop{}; sop.failOp = StencilOpVk(k.sfail); sop.depthFailOp = StencilOpVk(k.szfail); sop.passOp = StencilOpVk(k.spass);
    sop.compareOp = CmpOp(k.sfunc); sop.compareMask = k.smask; sop.writeMask = k.swmask; sop.reference = k.sref;
    dss.front = dss.back = sop;
    VkPipelineColorBlendAttachmentState cb{};
    cb.blendEnable = k.blend; cb.srcColorBlendFactor = BlendFactor(k.src, false); cb.dstColorBlendFactor = BlendFactor(k.dst, false);
    cb.colorBlendOp = BlendOpVk(k.op); cb.srcAlphaBlendFactor = BlendFactor(k.src, true); cb.dstAlphaBlendFactor = BlendFactor(k.dst, true);
    cb.alphaBlendOp = BlendOpVk(k.op); cb.colorWriteMask = VkColorComponentFlags(k.wmask & 0xF);
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    // the motion attachment: written as is by the draws that write depth (opaque geometry), kept by the rest
    VkPipelineColorBlendAttachmentState cbm[2] = {cb, {}};
    cbm[1].colorWriteMask = k.zen && k.zwrite ? VkColorComponentFlags(VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT) : 0;
    cbs.attachmentCount = k.has_rt ? (k.motion ? 2 : 1) : 0; cbs.pAttachments = cbm;
    cbs.blendConstants[0] = cbs.blendConstants[1] = cbs.blendConstants[2] = cbs.blendConstants[3] = 0;
    VkDynamicState dyn[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    VkPipelineDynamicStateCreateInfo dyns{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO}; dyns.dynamicStateCount = 3; dyns.pDynamicStates = dyn;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "main";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = ps; stages[1].pName = "main";
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount = 2; ci.pStages = stages; ci.pVertexInputState = &vi; ci.pInputAssemblyState = &ia; ci.pViewportState = &vp;
    ci.pRasterizationState = &rs; ci.pMultisampleState = &ms; ci.pDepthStencilState = &dss; ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dyns; ci.layout = pipelineLayout_;
    ci.renderPass = k.samples > 1 ? MsRenderPassFor(VkFormat(k.rtfmt), depthFormat_, k.has_rt != 0, k.has_ds != 0, k.samples)
                                  : RenderPassFor(VkFormat(k.rtfmt), depthFormat_, k.has_rt != 0, k.has_ds != 0, k.motion != 0); ci.subpass = 0;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult pr = vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &ci, nullptr, &pipe);
    if (pr != VK_SUCCESS) LOGE("vulkan: pipeline creation failed: VkResult %d vs %llx ps %llx", int(pr), (unsigned long long)k.vs, (unsigned long long)k.ps);
    if (pipe) g_vkPerf.psos++;
    pipelines_[h] = pipe; return pipe;
}
VkPipeline VulkanBackend::EnsureBlitPipeline(VkFormat rtv, bool over, bool depthWrite, bool swap, uint32_t samples, bool motion) {
    motion = motion && !depthWrite && !swap;
    uint64_t key = (uint64_t(samples) << 56) | (uint64_t(motion) << 50) | (uint64_t(rtv) << 3) | (over ? 1 : 0) | (depthWrite ? 2 : 0) | (swap ? 4 : 0);
    auto it = blitPipelines_.find(key); if (it != blitPipelines_.end()) return it->second;
    uint64_t h; VkShaderModule vs = CompileModule(depthWrite ? kDepthHlsl : kBlitHlsl, "vs", false, h);
    VkShaderModule ps = CompileModule(depthWrite ? kDepthHlsl : kBlitHlsl, "psmain", true, h);
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vs && ps) {
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO}; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; vp.viewportCount = 1; vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VkSampleCountFlagBits(samples);
        VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        if (depthWrite) { dss.depthTestEnable = VK_TRUE; dss.depthWriteEnable = VK_TRUE; dss.depthCompareOp = VK_COMPARE_OP_ALWAYS; }
        VkPipelineColorBlendAttachmentState cb{}; cb.colorWriteMask = 0xF;
        if (over) { cb.blendEnable = VK_TRUE; cb.srcColorBlendFactor = VK_BLEND_FACTOR_ONE; cb.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA; cb.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO; cb.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; }
        VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO}; VkPipelineColorBlendAttachmentState cbm[2] = {cb, {}};  // a blit leaves the motion attachment as it is
        cbs.attachmentCount = depthWrite ? 0 : (motion ? 2 : 1); cbs.pAttachments = cbm;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyns{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO}; dyns.dynamicStateCount = 2; dyns.pDynamicStates = dyn;
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "vs";
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = ps; stages[1].pName = "psmain";
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        ci.stageCount = 2; ci.pStages = stages; ci.pVertexInputState = &vi; ci.pInputAssemblyState = &ia; ci.pViewportState = &vp;
        ci.pRasterizationState = &rs; ci.pMultisampleState = &ms; ci.pDepthStencilState = &dss; ci.pColorBlendState = &cbs;
        ci.pDynamicState = &dyns; ci.layout = pipelineLayout_;
        ci.renderPass = samples > 1 ? MsRenderPassFor(depthWrite ? VK_FORMAT_UNDEFINED : rtv, depthFormat_, !depthWrite, depthWrite, samples)
                      : depthWrite ? RenderPassFor(VK_FORMAT_UNDEFINED, depthFormat_, false, true)
                                   : swap ? swapPass_ : RenderPassFor(rtv, VK_FORMAT_UNDEFINED, true, false, motion);
        ci.subpass = 0;
        vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &ci, nullptr, &pipe);
    }
    if (pipe) g_vkPerf.psos++;
    blitPipelines_[key] = pipe; return pipe;
}
// ---- textures ----
TexKind TextureKindOf(const TextureDesc& d) { if (d.cube) return kTexCube; if (d.depth > 1) return kTex3D; return kTex2D; }
bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.res.Valid() && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height && tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}
bool VulkanBackend::CreateTexImage(Tex& tx, const TextureDesc& d, const FormatInfo& fi) {
    if (tx.res.Valid()) DeferDestroyImage(tx.res);
    tx = Tex{}; tx.d = d; tx.fmt = HostFormatVk(fi.host);
    uint32_t w = d.width, h = d.height; tx.levels = d.levels;
    if (fi.compressed && ((w & 3) || (h & 3))) { w = (w + 3) & ~3u; h = (h + 3) & ~3u; tx.levels = 1; }
    VkImageType type = d.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    uint32_t layers = d.cube ? 6 : (type == VK_IMAGE_TYPE_3D ? d.depth : 1);
    tx.res = CreateImage(w, h, tx.fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT, layers, type, tx.levels, true);
    if (tx.res.Valid()) g_vkPerf.newtex++;
    return tx.res.Valid();
}
void VulkanBackend::UploadTexImage(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours) {
    Transition(tx.res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    uint32_t faces = d.cube ? 6 : 1; std::vector<uint8_t> px;
    for (uint32_t f = 0; f < faces; f++) for (uint32_t l = 0; l < tx.levels; l++) {
        uint32_t pitch = 0;
        { VkPerfScope ps{g_vkPerf.texDecode}; DecodeLevel(d, l, f, p, colours, px, pitch); }
        if (px.empty()) continue;
        g_vkPerf.texups++; g_vkPerf.texupBytes += px.size();
        uint32_t lw = std::max(1u, d.width >> l), lh = std::max(1u, d.height >> l);
        if (fi.compressed) { lw = (lw + 3) & ~3u; lh = (lh + 3) & ~3u; }
        Alloc a = UploadAlloc(px.size(), 16); if (!a.cpu) return;
        std::memcpy(a.cpu, px.data(), px.size());
        VkBufferImageCopy region{}; region.bufferOffset = a.off;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.mipLevel = l;
        region.imageSubresource.baseArrayLayer = d.depth > 1 ? 0 : f; region.imageSubresource.layerCount = 1;
        region.imageExtent = {lw, lh, d.depth > 1 ? std::max(1u, d.depth >> l) : 1};
        vkCmdCopyBufferToImage(Cmd(), a.buffer, tx.res.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    Transition(tx.res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}
// a texture pack image in the place of the title's texture: BGRA8 at the image's own size, its own levels. tx.d
// stays the title's, so the texture is still known by its address and shape.
bool VulkanBackend::UploadReplacement(Tex& tx, const TextureDesc& d, const texture_pack::Image& img, uint64_t hash) {
    if (tx.repl == hash && tx.res.Valid()) return true;
    const uint64_t frame = tx.frame, palette = tx.palette, sig = tx.sig; const uint32_t gen = tx.gen;
    if (tx.res.Valid()) DeferDestroyImage(tx.res);
    tx = Tex{}; tx.d = d; tx.fmt = VK_FORMAT_B8G8R8A8_UNORM; tx.levels = uint32_t(img.levels.size());
    tx.res = CreateImage(img.width, img.height, tx.fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                         VK_IMAGE_ASPECT_COLOR_BIT, 1, VK_IMAGE_TYPE_2D, tx.levels, true);
    if (!tx.res.Valid()) return false;
    g_vkPerf.newtex++;
    tx.frame = frame; tx.palette = palette; tx.sig = sig; tx.gen = gen; tx.repl = hash;
    Transition(tx.res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    for (uint32_t l = 0; l < tx.levels; l++) {
        const std::vector<uint8_t>& px = img.levels[l];
        Alloc a = UploadAlloc(px.size(), 16); if (!a.cpu) return false;
        std::memcpy(a.cpu, px.data(), px.size());
        g_vkPerf.texups++; g_vkPerf.texupBytes += px.size();
        VkBufferImageCopy region{}; region.bufferOffset = a.off;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.mipLevel = l;
        region.imageSubresource.layerCount = 1;
        region.imageExtent = {std::max(1u, img.width >> l), std::max(1u, img.height >> l), 1};
        vkCmdCopyBufferToImage(Cmd(), a.buffer, tx.res.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    Transition(tx.res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return true;
}
struct StagePalette { uint32_t colours[256] = {}; uint32_t va = 0; uint64_t hash = 0; };
void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    if (d.format != 0x0B || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + 4));
    uint32_t sizeCode = kernel::R32(header) >> 30;
    size_t bytes = (std::size(palette.colours) >> sizeCode) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = HashBulk(palette.colours, sizeof(palette.colours));
    if (XBE_GETENV("XBE_VK_DEBUG_TEX")) {
        static int n = 0;
        if (n++ < 8)
            LOGI("vulkan: palette stage %d header %08X va %08X sizeCode %u c0 %08X c1 %08X c2 %08X c3 %08X", stage, header,
                 palette.va, sizeCode, palette.colours[0], palette.colours[1], palette.colours[2], palette.colours[3]);
    }
}
VkImageView VulkanBackend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette; ReadStagePalette(s, stage, d, palette);
    if (const char* fa = XBE_GETENV("XBE_TRACE_FONT_PALETTE")) {
        uint32_t want = uint32_t(std::strtoul(fa, nullptr, 16));
        if (d.data == want)
            LOGI("font-palette tex %08X fmt %02X %ux%u palVA %08X h %08llX c0 %08X c1 %08X c2 %08X c3 %08X c4 %08X c5 %08X c15 %08X",
                 d.data, d.format, d.width, d.height, palette.va, (unsigned long long)palette.hash,
                 palette.colours[0], palette.colours[1], palette.colours[2], palette.colours[3],
                 palette.colours[4], palette.colours[5], palette.colours[15]);
    }
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d); bool same = SameTexture(tx, d);
    if (!same && !CreateTexImage(tx, d, fi)) { textures_.erase(key); return VK_NULL_HANDLE; }
    const uint32_t packGen = texture_pack::Generation();
    if (tx.frame != presents_ + 1 || !same || tx.palette != palette.hash || tx.gen != packGen) {
        tx.frame = presents_ + 1; tx.palette = palette.hash;
        const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
        uint64_t sig = MemSig(d.data, total) ^ DirtyEpoch(d.data) ^ palette.hash;
        if (sig != tx.sig || !same || tx.gen != packGen) {
            tx.sig = sig; tx.gen = packGen;
            const uint32_t* colours = palette.va ? palette.colours : nullptr;
            bool replaced = false;
            // texture packs (texture_pack.h): the content hash names the texture for the dump and the pack
            if ((app::Get().texture_pack || app::Get().texture_dump) && texture_pack::Eligible(d)) {
                const uint64_t h = texture_pack::ContentHash(d, p, colours);
                texture_pack::Dump(h, d.data, d, p, colours);
                if (auto img = texture_pack::Find(h, d.levels > 1)) replaced = UploadReplacement(tx, d, *img, h);
            }
            if (!replaced) {
                if (tx.repl || !tx.res.Valid()) {  // back from a pack image to the title's own shape
                    if (!CreateTexImage(tx, d, fi)) { textures_.erase(key); return VK_NULL_HANDLE; }
                    tx.frame = presents_ + 1; tx.palette = palette.hash; tx.sig = sig; tx.gen = packGen;
                }
                UploadTexImage(tx, d, fi, p, colours);
            }
        }
        if (XBE_GETENV("XBE_VK_DUMP_TEX") && !fi.depth && !fi.compressed && d.depth >= 1) {
            uint32_t fw = 0, fh = 0;
            if (const char* f = XBE_GETENV("XBE_DUMP_TEX_SIZE")) std::sscanf(f, "%ux%u", &fw, &fh);
            if ((fw && (d.width != fw || d.height != fh))) goto skip_dump;
            if (const char* a = XBE_GETENV("XBE_DUMP_TEX_ADDR")) {
                if (d.data != uint32_t(std::strtoul(a, nullptr, 0))) goto skip_dump;
            }
            {
            static std::unordered_set<uint32_t> dumped;
            uint32_t dump_limit = 200;
            if (const char* l = XBE_GETENV("XBE_DUMP_TEX_LIMIT")) dump_limit = uint32_t(std::strtoul(l, nullptr, 0));
            if (dumped.size() < dump_limit && dumped.insert(d.data).second) {
                LOGI("tex-dump %zu %08X fmt=%02X %s %ux%u pal=%08X",
                     dumped.size() - 1, d.data, d.format, Format(d.format).name,
                     d.width, d.height, palette.va);
                std::vector<uint8_t> rgba; uint32_t pitch = 0;
                DecodeLevel(d, 0, 0, p, palette.va ? palette.colours : nullptr, rgba, pitch);
                if (!rgba.empty()) {
                    char path[160];
                    std::snprintf(path, sizeof path, "/tmp/ncaa_tex_%02zu_%08X.ppm", dumped.size() - 1, d.data);
                    if (FILE* f = std::fopen(path, "wb")) {
                        std::fprintf(f, "P6\n%u %u\n255\n", d.width, d.height);
                        for (uint32_t y = 0; y < d.height; y++)
                            for (uint32_t x = 0; x < d.width; x++) {
                                const uint8_t* q = &rgba[size_t(y) * pitch + size_t(x) * 4];
                                uint8_t rgb[3] = {q[0], q[1], q[2]};
                                std::fwrite(rgb, 1, 3, f);
                            }
                        std::fclose(f);
                    }
                    std::snprintf(path, sizeof path, "/tmp/ncaa_tex_%02zu_%08X.raw", dumped.size() - 1, d.data);
                    if (FILE* f = std::fopen(path, "wb")) { std::fwrite(p, 1, total, f); std::fclose(f); }
                    if (XBE_GETENV("XBE_DUMP_TEX_ALPHA")) {
                        std::snprintf(path, sizeof path, "/tmp/ncaa_tex_%02zu_%08X.alpha.pgm", dumped.size() - 1, d.data);
                        if (FILE* f = std::fopen(path, "wb")) {
                            std::fprintf(f, "P5\n%u %u\n255\n", d.width, d.height);
                            for (uint32_t y = 0; y < d.height; y++)
                                for (uint32_t x = 0; x < d.width; x++)
                                    std::fputc(rgba[size_t(y) * pitch + size_t(x) * 4 + 3], f);
                            std::fclose(f);
                        }
                    }
                    std::snprintf(path, sizeof path, "/tmp/ncaa_tex_%02zu_%08X.pal", dumped.size() - 1, d.data);
                    if (FILE* f = std::fopen(path, "wb")) { std::fwrite(palette.colours, 4, 256, f); std::fclose(f); }
                    LOGI("vulkan: dumped texture %08X fmt %02X %ux%u linear %d palette %08X to /tmp/ncaa_tex_%02zu_%08X.ppm",
                         d.data, d.format, d.width, d.height, int(d.linear), palette.va, dumped.size() - 1, d.data);
                }
            }
            }
        }
skip_dump:;
    }
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    return tx.res.SampleView();
}
ImageRes VulkanBackend::Feedback(Target& t) {
    Resolved(t);
    if (!t.fb.Valid()) {
        t.fb = CreateImage(t.res.w, t.res.h, t.res.format, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           t.depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT), 1);
        if (!t.fb.Valid()) return t.fb;
    }
    VkImageLayout was = t.res.layout;
    Transition(t.res, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL); Transition(t.fb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageCopy region{};
    region.srcSubresource.aspectMask = region.dstSubresource.aspectMask = t.depth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT) : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT);
    region.srcSubresource.layerCount = region.dstSubresource.layerCount = 1; region.extent = {t.res.w, t.res.h, 1};
    vkCmdCopyImage(Cmd(), t.res.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.fb.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    Transition(t.fb, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); Transition(t.res, was);
    return t.fb;
}
VkImageView VulkanBackend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == drawDs_) { LOG_FIRST(8, "vulkan: stage %d samples the depth buffer it draws with, reads nothing", stage); return VK_NULL_HANDLE; }
    bool feedback = &t == drawRt_; stages.rt[stage] = true;
    if (!t.depth && LatchCpuWrite(t)) { Surface su; su.header = s.textures[size_t(stage)]; UploadTarget(t, su); }
    info.kind = kTex2D;
    Target* rt = FindTarget(s.rt, false);
    float k = float(t.w) / (t.gw * stages.k[stage]);
    if (!t.depth && box && k > 1.01f && rt && rt != &t && (t.gw > rt->gw || t.gh > rt->gh)) { stages.wide[stage] = k; info.flags |= kTexWide; }
    if (feedback) { ImageRes fb = Feedback(t); return fb.Valid() ? fb.SampleView() : VK_NULL_HANDLE; }
    Resolved(t);
    Transition(t.res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    info.kind = kTex2D; return t.res.SampleView();
}
VkImageView VulkanBackend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage]; info = {};
    stages.rt[stage] = false; stages.k[stage] = 1; stages.wide[stage] = 0; stages.hasDesc[stage] = false;
    TextureDesc d; uint32_t header = s.textures[size_t(stage)];
    if (!header) return VK_NULL_HANDLE;
    if (!Describe(header, d)) { LOG_FIRST(8, "vulkan: stage %d texture %08X is no texture, reads nothing", stage, header); return VK_NULL_HANDLE; }
    stages.desc[stage] = d; stages.hasDesc[stage] = true;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKindOf(d); info.rect = d.linear;
    auto tit = targets_.find(SizedTargetKey(d.data, fi.depth, d.width, d.height));
    static const bool noSurfaceCache = XBE_GETENV("XBE_NO_SURFACE_CACHE") != nullptr;
    static const bool traceSurfaceCache = XBE_GETENV("XBE_TRACE_SURFACE_CACHE") != nullptr;
    const bool surfaceHit = tit != targets_.end() && !d.cube && d.depth == 1 && !fi.compressed;
    if (surfaceHit) {
        if (traceSurfaceCache) {
            static int n = 0;
            if (n++ < 200) {
                const Target& t = tit->second;
                auto used = targetUsed_.find(t.data);
                LOGI("surface-cache hit stage=%d tex=%08X fmt=%02X %ux%u levels=%u pitch=%u linear=%u key=%016llX target=%08X %ux%u bytes=%u drawn=%d target_frame=%llu frame=%llu bypass=%d",
                     stage, d.data, d.format, d.width, d.height, d.levels, d.pitch, unsigned(d.linear),
                     (unsigned long long)tit->first, t.data, t.gw, t.gh, t.bytes, int(t.drawn),
                     used == targetUsed_.end() ? 0ull : (unsigned long long)used->second,
                     (unsigned long long)frame_, int(noSurfaceCache));
                static std::unordered_set<uint32_t> dumped;
                if (dumped.insert(d.data).second) {
                    const uint32_t rawSize = TotalSize(d);
                    char name[96];
                    std::snprintf(name, sizeof(name), "surface_hit_%08X.raw", d.data);
                    auto file = std::filesystem::path(diag::CaptureDir()) / name;
                    std::ofstream out(file, std::ios::binary);
                    if (out) out.write(static_cast<const char*>(kernel::HostPtr(d.data)), rawSize);
                    LOGI("surface-cache raw tex=%08X bytes=%u written=%u: %s", d.data, rawSize,
                         unsigned(bool(out)), file.string().c_str());
                }
            }
        }
        if (!noSurfaceCache) return BindTargetTexture(s, stage, d, tit->second, true, stages);
    }
    return BindGuestTexture(s, stage, d, fi, stages);
}
bool VulkanBackend::BindStageTextures(const State& s, DrawTextures& stages) {
    drawRt_ = boundRt_; drawDs_ = boundDs_;
    for (int i = 0; i < 4; i++) stages.view[i] = BindTexture(s, i, stages);
    return BindTargets(s);
}
VkSampler VulkanBackend::StageSamplerFor(const State& s, int i, const DrawTextures& stages, bool clampCoords) {
    const auto& t = s.tss[size_t(i)];
    auto lin = [](uint32_t f) { return f >= 2; };
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = lin(t[kTssMagFilter]) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.minFilter = lin(t[kTssMinFilter]) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.mipmapMode = t[kTssMipFilter] == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.addressModeU = AddressMode(clampCoords && t[kTssAddressU] == 1 ? 3 : t[kTssAddressU]);
    ci.addressModeV = AddressMode(clampCoords && t[kTssAddressV] == 1 ? 3 : t[kTssAddressV]);
    ci.addressModeW = AddressMode(t[kTssAddressW]);
    ci.mipLodBias = BitsF(t[kTssMipLodBias]); ci.minLod = float(t[kTssMaxMipLevel]);
    ci.maxLod = t[kTssMipFilter] ? VK_LOD_CLAMP_NONE : ci.minLod;
    float bc[4]; ColorF(t[kTssBorderColor], bc);
    ci.borderColor = (bc[0] || bc[1] || bc[2] || bc[3]) ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    bool anisoWanted = t[kTssMinFilter] == 3 || t[kTssMagFilter] == 3;
    uint32_t an = anisoWanted ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // the setting is a floor: it raises the title's own request too, never lowers it
    if (app::Get().aniso && (anisoWanted || (lin(t[kTssMinFilter]) && t[kTssMipFilter])) && !stages.info[i].shadow) an = std::max(an, app::Get().aniso);
    if (an > 1 && anisotropy_) { ci.anisotropyEnable = VK_TRUE; ci.maxAnisotropy = std::min<uint32_t>(an, 16); }
    if (stages.info[i].shadow) {
        static const uint8_t swap[8] = {0, 4, 2, 6, 1, 5, 3, 7};
        ci.compareEnable = VK_TRUE; ci.compareOp = DepthCmpOp(0x200 + swap[CmpIndex(s.rs[kRsShadowFunc])]);  // reference and stored value are both 1 - z
        ci.magFilter = ci.minFilter = (lin(t[kTssMinFilter]) || lin(t[kTssMagFilter])) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.anisotropyEnable = VK_FALSE;
    }
    return GetSampler(ci);
}
// ---- constants ----
void FillFog(const State& s, bool prog, DrawConstants& c) {
    if (!s.rs[kRsFogEnable]) return;
    if (prog && s.rs[kRsFogTableMode] == 0) { c.fog[0] = 1; c.fog[1] = 0; c.fog[2] = 0; c.fog[3] = 3.0f; return; }
    c.fog[0] = BitsF(s.rs[kRsFogStart]); c.fog[1] = BitsF(s.rs[kRsFogEnd]); c.fog[2] = BitsF(s.rs[kRsFogDensity]); c.fog[3] = float(s.rs[kRsFogTableMode]);
}
void MatMulC(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++) for (int col = 0; col < 4; col++) o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] + x[r * 4 + 3] * y[12 + col];
}
void TransposeC(const float* m, float* o) { for (int r = 0; r < 4; r++) for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col]; }
void VulkanBackend::FillConstants(const State& s, const DrawShaders& sh, const DrawTextures& stages, GuestExtent size, DrawConstants& c) {
    // a vertex program's screen space positions are the render target's pixels, SuperSampleScale of them to each of
    // the frame's on a supersampled back buffer; fixed function and pretransformed positions stay in the frame's
    c.surf[0] = float(size.w) * (sh.prog ? s.super_x : 1.0f); c.surf[1] = float(size.h) * (sh.prog ? s.super_y : 1.0f); c.surf[2] = 1.0f / s.zscale; c.surf[3] = s.zscale;
    for (int i = 0; i < 4; i++) c.texscale[i][0] = c.texscale[i][1] = c.texscale[i][2] = c.texscale[i][3] = 1.0f;
    ColorF(s.rs[kRsFogColor], c.fog_color);
    c.misc[0] = float(SimpleState(s, kMAlphaRef) & 0xFF);
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(CmpIndex(SimpleState(s, kMAlphaFunc))) : 7.0f;
    c.misc[2] = float(CmpIndex(s.rs[kRsShadowFunc])); c.misc[3] = s.rs[kRsSpecularEnable] ? 1.0f : 0.0f;
    FillFog(s, sh.prog, c);
    for (int i = 0; i < 8; i++) { ColorF(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]); ColorF(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]); }
    ColorF(SimpleState(s, kMPsFinalConstant0), c.pc[16]); ColorF(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
    ColorF(s.rs[kRsTextureFactor], c.tfactor);
    for (int i = 0; i < 4; i++) {
        if (stages.hasDesc[i]) {
            const TextureDesc& d = stages.desc[i];
            c.texsize[i][0] = float(d.width); c.texsize[i][1] = float(d.height);
            if (stages.rt[i]) {
                float k = stages.k[i];
                c.texsize[i][2] = -0.5f / (float(d.width) * k); c.texsize[i][3] = -0.5f / (float(d.height) * k);
                if (stages.wide[i] > 0) { float n = std::ceil(3.0f * stages.wide[i] * 0.5f); c.spread[i][0] = 3.0f / (n * float(d.width) * k); c.spread[i][1] = 3.0f / (n * float(d.height) * k); c.spread[i][2] = n; }
            }
        }
        const auto& t = s.tss[size_t(i)];
        c.bump[i][0] = BitsF(t[kTssBumpEnvMat00]); c.bump[i][1] = BitsF(t[kTssBumpEnvMat01]); c.bump[i][2] = BitsF(t[kTssBumpEnvMat10]); c.bump[i][3] = BitsF(t[kTssBumpEnvMat11]);
        c.bumpl[i][0] = BitsF(t[kTssBumpEnvLScale]); c.bumpl[i][1] = BitsF(t[kTssBumpEnvLOffset]);
    }
    if (sh.fixed_transform) {
        constexpr size_t kTsView = 2, kTsProj = 3, kTsTex0 = 16, kTsWorld = 256;
        float wv[16], wvp[16], full[16];
        MatMulC(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
        MatMulC(wv, s.transforms[kTsProj].data(), wvp);
        if (XBE_GETENV("XBE_FONT_SCREEN_LOCAL") && stages.hasDesc[0] &&
            (stages.desc[0].data == 0x80A6E000u || stages.desc[0].data == 0x80A56000u)) {
            static const float ident[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            MatMulC(s.transforms[kTsWorld].data(), ident, wv);
            MatMulC(wv, ident, wvp);
        }
        if (XBE_GETENV("XBE_FONT_SCREEN_OFFSET") && stages.hasDesc[0] &&
            (stages.desc[0].data == 0x80A6E000u || stages.desc[0].data == 0x80A56000u)) {
            static const float ident[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            float wo[16]; std::memcpy(wo, s.transforms[kTsWorld].data(), sizeof(wo));
            wo[12] += 320.0f; wo[13] += 240.0f;
            MatMulC(wo, ident, wv);
            MatMulC(wv, ident, wvp);
        }
        const auto& v = s.viewport;
        float sx = float(v.w + size.dx * 2) / size.w, sy = float(v.h) / size.h;
        float ox = (2.0f * (v.x + size.dx) + v.w) / size.w - 1, oy = 1 - (2.0f * v.y + v.h) / size.h;
        float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
        MatMulC(wvp, vpm, full); TransposeC(full, c.wvp); TransposeC(wv, c.wv);
        float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) + wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
        float id = det != 0 ? 1.0f / det : 0; float nrm[16] = {};
        for (int r = 0; r < 3; r++) for (int col = 0; col < 3; col++) { int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (col + 1) % 3, c2 = (col + 2) % 3; nrm[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id; }
        TransposeC(nrm, c.wvn);
        for (int t = 0; t < 4; t++) TransposeC(s.transforms[kTsTex0 + size_t(t)].data(), c.tm[t]);
        std::memcpy(c.mat, s.material.data(), sizeof(float) * 16); c.mat[4][0] = s.material[16];
        ColorF(s.rs[kRsAmbient], c.amb);
        const float* vm = s.transforms[kTsView].data();
        for (int i = 0; i < 8; i++) {
            if (!((sh.fk.types >> (i * 2)) & 3)) continue;
            float f[26]; std::memcpy(f, s.lights[size_t(i)].data(), sizeof(f)); auto& o = c.lt[i];
            for (int j = 0; j < 4; j++) { o[0][j] = f[1 + j]; o[1][j] = f[5 + j]; o[2][j] = f[9 + j]; }
            for (int j = 0; j < 3; j++) { o[3][j] = f[13] * vm[j] + f[14] * vm[4 + j] + f[15] * vm[8 + j] + vm[12 + j]; o[4][j] = f[16] * vm[j] + f[17] * vm[4 + j] + f[18] * vm[8 + j]; }
            o[3][3] = f[19]; o[4][3] = f[20]; o[5][0] = f[21]; o[5][1] = f[22]; o[5][2] = f[23];
            o[6][0] = std::cos(f[24] * 0.5f); o[6][1] = std::cos(f[25] * 0.5f);
        }
    }
}
bool TexcoordRectOf(const Assembled& a, int reg, float lo[2], float hi[2]) {
    if (!a.vertex_count || a.vertex_count > 4096 || !(a.regs >> reg & 1)) return false;
    const VertexElement& e = a.elements[size_t(reg)];
    if (e.format != kDxgiRg32f && e.format != kDxgiRgba32f) return false;
    const VertexBuffer& vb = a.buffers[e.buffer];
    if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
    const uint32_t inBuffer = vb.bytes / vb.stride;
    lo[0] = lo[1] = 3.4028235e38f; hi[0] = hi[1] = -3.4028235e38f;
    auto read = [&](uint32_t v) { float uv[2]; std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
        if (!std::isfinite(uv[0]) || !std::isfinite(uv[1])) return false;
        lo[0] = std::min(lo[0], uv[0]); lo[1] = std::min(lo[1], uv[1]); hi[0] = std::max(hi[0], uv[0]); hi[1] = std::max(hi[1], uv[1]); return true; };
    if (!a.indices.empty()) { if (a.indices.size() > 12288) return false; for (uint32_t idx : a.indices) if (idx >= inBuffer || !read(idx)) return false; }
    else for (uint32_t v = 0; v < a.vertex_count; v++) if (!read(v)) return false;
    return hi[0] > lo[0] && hi[1] > lo[1];
}
void FillUvRect(const State& s, uint32_t prim, uint32_t count, const Assembled& a, const DrawShaders& sh, const DrawTextures& stages, DrawConstants& c) {
    static const bool kOff = XBE_GETENV("XBE_NO_UVRECT") != nullptr;
    if (kOff || prim != 8 || count != 4 || a.vertex_count != 4) return;
    int candidate = -1;
    if (!sh.prog) candidate = -2;
    else { for (int r = 1; r < 16; r++) { if (!(a.regs >> r & 1)) continue; const VertexElement& e = a.elements[size_t(r)]; if (e.format != kDxgiRg32f && e.format != kDxgiRgba32f) continue; if (candidate >= 0) return; candidate = r; } if (candidate < 0) return; }
    for (int i = 0; i < 4; i++) {
        if (!stages.view[i] || stages.rt[i] || stages.info[i].kind != kTex2D || stages.info[i].shadow || (stages.info[i].flags & kTexWide) || !s.textures[size_t(i)] || !stages.hasDesc[i]) continue;
        const TextureDesc& d = stages.desc[i];
        if (!d.width || !d.height || d.levels != 1) continue;
        if (!sh.prog && ((sh.fk.tex[i] >> 4) & 7)) continue;
        const int reg = candidate >= 0 ? candidate : 9 + int(sh.fk.tex[i] & 3);
        float lo[2], hi[2]; if (!TexcoordRectOf(a, reg, lo, hi)) continue;
        const float w = float(d.width), hgt = float(d.height); float l, t, r, b;
        if (stages.info[i].rect) { if (lo[0] < -0.5f || lo[1] < -0.5f || hi[0] > w + 0.5f || hi[1] > hgt + 0.5f) continue; l = (lo[0] + 0.5f) / w; r = (hi[0] - 0.5f) / w; t = (lo[1] + 0.5f) / hgt; b = (hi[1] - 0.5f) / hgt; }
        else { if (lo[0] < -1e-4f || lo[1] < -1e-4f || hi[0] > 1.0001f || hi[1] > 1.0001f) continue; l = lo[0] + 0.5f / w; r = hi[0] - 0.5f / w; t = lo[1] + 0.5f / hgt; b = hi[1] - 0.5f / hgt; }
        if (r <= l) { l = r = (l + r) * 0.5f; r += 1e-7f; } if (b <= t) { t = b = (t + b) * 0.5f; b += 1e-7f; }
        c.uvrect[i][0] = l; c.uvrect[i][1] = t; c.uvrect[i][2] = r; c.uvrect[i][3] = b;
    }
}
// A program can emit texture coordinates in texels (the 2D UI does: v3 = 50, 52, 100 for a
// 512-wide atlas). D3D's sampler takes normalised 0..1, so scale only draws whose coordinate range
// leaves that interval; normalised draws keep 1. Fixed-function already gets tm[] above.
// The vertex input a program copies into oT<stage>, if that instruction reads one directly.
// The UI shader's declaration is three float4s (v0 position, v2 diffuse, v3 UV), so the type
// cannot identify the texcoord; the program's oT0 write names it (the C operand, v3).
int TexcoordInputOf(const VertexShader& vs, int stage) {
    const uint32_t target = uint32_t(9 + stage);
    for (size_t n = 0; n + 3 < vs.program.size(); n += 4) {
        const uint32_t* t = &vs.program[n];
        uint32_t omask = (t[3] >> 12) & 0xF, oreg = (t[3] >> 3) & 0xF, owrite = (t[3] >> 11) & 1;
        if (!owrite || !omask || (oreg ? oreg : 12) != target) continue;
        auto src = [&](int which) -> int {
            uint32_t mux = which == 0 ? (t[2] >> 26) & 3 : which == 1 ? (t[2] >> 11) & 3 : (t[3] >> 28) & 3;
            return mux == 2 ? int((t[1] >> 9) & 0xF) : -1;
        };
        for (int w = 0; w < 3; w++) { int r = src(w); if (r >= 0) return r; }
    }
    return -1;
}
void FillUvScale(const State& s, const Assembled& a, const DrawShaders& sh, const DrawTextures& stages, DrawConstants& c) {
    static const bool enabled = XBE_GETENV("XBE_UV_TEXEL_SCALE") != nullptr;
    if (!enabled || !sh.prog || !s.vs) return;
    for (int i = 0; i < 4; i++) {
        if (!stages.hasDesc[i] || stages.rt[i] || stages.desc[i].width <= 16 || stages.desc[i].height <= 16) continue;
        int reg = TexcoordInputOf(*s.vs, i);
        if (reg < 0) continue;
        float lo[2], hi[2];
        if (!TexcoordRectOf(a, reg, lo, hi)) continue;
        if (!(lo[0] < -4.0f || lo[1] < -4.0f || hi[0] > 4.0f || hi[1] > 4.0f)) continue;
        c.texscale[i][0] = 1.0f / float(stages.desc[i].width);
        c.texscale[i][1] = 1.0f / float(stages.desc[i].height);
        LOG_FIRST(16, "uv-scale: shader %08X stage %d reg %d lo (%.2f,%.2f) hi (%.2f,%.2f) tex %08X %ux%u", s.vs_handle, i, reg,
                  double(lo[0]), double(lo[1]), double(hi[0]), double(hi[1]), stages.desc[i].data, stages.desc[i].width,
                  stages.desc[i].height);
    }
}
bool UnitTexcoordsOf(const Assembled& a) {
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > 4096) return false;
    bool any = false;
    for (int r = 0; r < 16; r++) {
        const VertexElement& e = a.elements[size_t(r)];
        if (!(a.regs >> r & 1) || e.format != kDxgiRg32f) continue;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) return false;
        for (uint32_t v = 0; v < a.vertex_count; v++) { float uv[2]; std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv)); if (!(uv[0] >= -1e-4f && uv[0] <= 1.0001f && uv[1] >= -1e-4f && uv[1] <= 1.0001f)) return false; }
        any = true;
    }
    return any;
}
VkDescriptorSet VulkanBackend::AllocDrawSet(VkBuffer vcBuf, uint64_t vcOff, VkBuffer dcBuf, uint64_t dcOff, const DrawTextures& stages, const std::array<VkSampler, 4>& samplers) {
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    EnsureRecording(); CheckAllocGeneration("descriptor set");  // as UploadAlloc: the set must come from the open segment's pool
    ai.descriptorPool = Cur().pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &setLayout_;
    VkResult ar = vkAllocateDescriptorSets(device_, &ai, &set);
    if (ar != VK_SUCCESS) { LOG_FIRST(16, "vulkan: vkAllocateDescriptorSets failed: VkResult %d (%u sets in this segment)", int(ar), Cur().sets); return VK_NULL_HANDLE; }
    Cur().sets++;
    VkDescriptorBufferInfo bi[2] = {{vcBuf, vcOff, sizeof(float) * 4 * 192 * (motion_ ? 2 : 1)}, {dcBuf, dcOff, sizeof(DrawConstants)}};
    VkDescriptorImageInfo ii[8]{}; VkWriteDescriptorSet w[10]{};
    for (int i = 0; i < 10; i++) { w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; w[i].dstSet = set; w[i].dstBinding = uint32_t(i); w[i].descriptorCount = 1; }
    w[0].descriptorType = w[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER; w[0].pBufferInfo = &bi[0]; w[1].pBufferInfo = &bi[1];
    for (int i = 0; i < 4; i++) {
        ii[i].sampler = samplers[i] ? samplers[i] : nullSampler_; ii[i].imageView = stages.view[i] ? stages.view[i] : nullImage_.SampleView(); ii[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        w[2 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; w[2 + i].pImageInfo = &ii[i];
        ii[4 + i].sampler = ii[i].sampler; w[6 + i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER; w[6 + i].pImageInfo = &ii[4 + i];
    }
    vkUpdateDescriptorSets(device_, 10, w, 0, nullptr); return set;
}
uint32_t VulkanBackend::PassSamples(const Target* rt, const Target* ds) const {
    if (msaa_ < 2 || (!rt && !ds)) return 1;
    static const uint64_t ab = [] { const char* v = XBE_GETENV("XBE_MSAA_AB"); return v ? std::strtoull(v, nullptr, 10) : 0ull; }();
    // A/B (diagnostic): single-sampled on even blocks of n presents; a block's first frames may show the
    // other mode's leftovers where the title draws over last frame without clearing
    if (ab && (presents_ / ab) % 2 == 0) return 1;
    if ((rt && !rt->ms.Valid()) || (ds && !ds->ms.Valid())) return 1;
    return msaa_;
}
VkRenderPass VulkanBackend::MsRenderPassFor(VkFormat color, VkFormat depth, bool hasColor, bool hasDepth, uint32_t samples, bool resolve) {
    // the multisampled attachments load and store, so a later pass continues them. Draws use the pass without
    // resolve attachments; Resolved() runs an empty pass with them (depth and stencil from sample 0). With one
    // subpass the two are compatible, so one pipeline serves both.
    uint64_t key = (uint64_t(hasColor) << 63) | (uint64_t(hasDepth) << 62) | (uint64_t(resolve) << 61) | (uint64_t(samples) << 56) | (uint64_t(color) << 20) | uint64_t(depth);
    auto it = passes_.find(key); if (it != passes_.end()) return it->second;
    VkAttachmentDescription2 at[4]{}; VkAttachmentReference2 refs[4]{}; uint32_t n = 0;
    for (auto& a : at) a.sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
    for (auto& r : refs) r.sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2;
    int ci = -1, di = -1, cr = -1, dr = -1;
    auto add = [&](VkFormat f, VkSampleCountFlagBits s, bool isDepth, bool resolve) {
        VkAttachmentDescription2& a = at[n]; a.format = f; a.samples = s;
        a.loadOp = resolve ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD; a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = isDepth && !resolve ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = isDepth ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE;
        VkImageLayout l = isDepth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.initialLayout = a.finalLayout = l;
        refs[n].attachment = n; refs[n].layout = l;
        refs[n].aspectMask = isDepth ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT | (HasStencil(f) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0)) : VK_IMAGE_ASPECT_COLOR_BIT;
        return int(n++);
    };
    if (hasColor) ci = add(color, VkSampleCountFlagBits(samples), false, false);
    if (hasDepth) di = add(depth, VkSampleCountFlagBits(samples), true, false);
    if (hasColor && resolve) cr = add(color, VK_SAMPLE_COUNT_1_BIT, false, true);
    if (hasDepth && resolve) dr = add(depth, VK_SAMPLE_COUNT_1_BIT, true, true);
    VkSubpassDescriptionDepthStencilResolve dsr{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE};
    dsr.depthResolveMode = dsr.stencilResolveMode = VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
    VkSubpassDescription2 sub{VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2}; sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    if (hasColor) { sub.colorAttachmentCount = 1; sub.pColorAttachments = &refs[ci]; if (resolve) sub.pResolveAttachments = &refs[cr]; }
    if (hasDepth) { sub.pDepthStencilAttachment = &refs[di]; if (resolve) { dsr.pDepthStencilResolveAttachment = &refs[dr]; sub.pNext = &dsr; } }
    VkSubpassDependency2 dep{VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL; dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    dep.dstStageMask = dep.srcStageMask;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo2 rci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2};
    rci.attachmentCount = n; rci.pAttachments = at; rci.subpassCount = 1; rci.pSubpasses = &sub; rci.dependencyCount = 1; rci.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    if (vkCreateRenderPass2(device_, &rci, nullptr, &rp) != VK_SUCCESS) LOG_FIRST(4, "vulkan: msaa render pass not created");
    passes_[key] = rp; return rp;
}
ImageRes& VulkanBackend::Resolved(Target& t) {
    if (!t.ms.Valid() || !t.msNewer) return t.res;
    FlushPass();
    EnsureRecording();  // before the framebuffer joins the segment's garbage: opening a segment retires the last one's
    VkRenderPass rp = t.depth ? MsRenderPassFor(VK_FORMAT_UNDEFINED, depthFormat_, false, true, msaa_, true)
                              : MsRenderPassFor(kBgra, VK_FORMAT_UNDEFINED, true, false, msaa_, true);
    VkImageLayout l = t.depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    Transition(t.ms, l); Transition(t.res, l);
    VkImageView views[2] = {t.ms.view, t.res.view};
    VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fi.renderPass = rp; fi.attachmentCount = 2; fi.pAttachments = views; fi.width = t.res.w; fi.height = t.res.h; fi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE; vkCreateFramebuffer(device_, &fi, nullptr, &fb);
    Cur().garbage.push_back([this, fb] { if (fb) vkDestroyFramebuffer(device_, fb, nullptr); });
    VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    bi.renderPass = rp; bi.framebuffer = fb; bi.renderArea = {{0, 0}, {t.res.w, t.res.h}};
    vkCmdBeginRenderPass(Cmd(), &bi, VK_SUBPASS_CONTENTS_INLINE); vkCmdEndRenderPass(Cmd());
    t.msNewer = false; return t.res;
}
void VulkanBackend::BeginTargetPass(Target* rt, Target* ds, VkFramebuffer& fbOut) {
    uint32_t samples = PassSamples(rt, ds);
    const bool motion = samples == 1 && rt && rt->mv.Valid();
    if (passOpen_ && passRt_ == rt && passDs_ == ds && passSamples_ == samples && passMotion_ == motion) { fbOut = passFb_; return; }  // already drawing there
    FlushPass();
    if (samples == 1) { if (rt) Resolved(*rt); if (ds) Resolved(*ds); }  // a single-sampled pass continues res
    if (samples == 1 && msaa_ > 1 && rt && ds && rt->ms.Valid() != ds->ms.Valid()) {
        // one sample count per pass: the multisampled one of the pair draws single-sampled from now on, since a
        // later multisampled pass would continue its older samples
        LOG_FIRST(8, "vulkan: msaa: a pass pairs a multisampled and a single-sampled target (%ux%u, %ux%u); both stay single-sampled",
                  rt->w, rt->h, ds->w, ds->h);
        for (Target* t : {rt, ds}) if (t->ms.Valid()) { DeferDestroyImage(t->ms); t->ms = ImageRes{}; }
    }
    VkRenderPass rp = samples > 1 ? MsRenderPassFor(rt ? kBgra : VK_FORMAT_UNDEFINED, depthFormat_, rt != nullptr, ds != nullptr, samples)
                                  : RenderPassFor(rt ? kBgra : VK_FORMAT_UNDEFINED, depthFormat_, rt != nullptr, ds != nullptr, motion);
    VkImageView views[3]; uint32_t n = 0;
    if (samples > 1) {
        // drawn multisampled; res catches up in Resolved() when something reads it
        if (rt) { Transition(rt->ms, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL); views[n++] = rt->ms.view; rt->msNewer = true; }
        if (ds) { Transition(ds->ms, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL); views[n++] = ds->ms.view; ds->msNewer = true; }
    } else {
        if (rt) { Transition(rt->res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL); views[n++] = rt->res.view; }
        if (motion) { Transition(rt->mv, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL); views[n++] = rt->mv.view; }
        if (ds) { Transition(ds->res, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL); views[n++] = ds->res.view; }
    }
    uint32_t w = rt ? rt->res.w : ds->res.w, h = rt ? rt->res.h : ds->res.h;
    EnsureRecording();  // as in Resolved(): the framebuffer must join the garbage of the segment that uses it
    VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fi.renderPass = rp; fi.attachmentCount = n; fi.pAttachments = views; fi.width = w; fi.height = h; fi.layers = 1;
    fbOut = VK_NULL_HANDLE; vkCreateFramebuffer(device_, &fi, nullptr, &fbOut);
    Cur().garbage.push_back([this, fb = fbOut] { if (fb) vkDestroyFramebuffer(device_, fb, nullptr); });
    VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    bi.renderPass = rp; bi.framebuffer = fbOut; bi.renderArea = {{0, 0}, {w, h}};
    vkCmdBeginRenderPass(Cmd(), &bi, VK_SUBPASS_CONTENTS_INLINE);
    passOpen_ = true; passRt_ = rt; passDs_ = ds; passFb_ = fbOut; passSamples_ = samples; passMotion_ = motion;
}
void VulkanBackend::FlushPass() {
    if (!passOpen_) return;
    passOpen_ = false;
    vkCmdEndRenderPass(Cmd());
}
void VulkanBackend::SetViewportScissor(const State& s, GuestExtent size, uint32_t targetW, uint32_t targetH) {
    float W = float(targetW), H = float(targetH);
    VkViewport vp{0, H, W, -H, 0, 1};  // negative height: shaders emit D3D clip space
    if (!boundVpValid_ || std::memcmp(&boundViewport_, &vp, sizeof(vp)) != 0) { vkCmdSetViewport(Cmd(), 0, 1, &vp); boundViewport_ = vp; boundVpValid_ = true; }
    float sc = W / size.w;
    int32_t x0 = int32_t((s.viewport.x + size.dx) * sc), y0 = int32_t(s.viewport.y * sc);
    int32_t x1 = int32_t((s.viewport.x + s.viewport.w + size.dx) * sc), y1 = int32_t((s.viewport.y + s.viewport.h) * sc);
    if (s.scissor_count) { x0 = std::max(x0, int32_t((s.scissors[0] + size.dx) * sc)); y0 = std::max(y0, int32_t(s.scissors[1] * sc)); x1 = std::min(x1, int32_t((s.scissors[2] + size.dx) * sc)); y1 = std::min(y1, int32_t(s.scissors[3] * sc)); }
    if (size.dx != 0) { if (x0 <= int32_t(size.dx * sc)) x0 = 0; if (x1 >= int32_t((float(size.w) - size.dx) * sc)) x1 = int32_t(W); }
    int32_t cx0 = std::clamp<int32_t>(x0, 0, int32_t(W)), cy0 = std::clamp<int32_t>(y0, 0, int32_t(H));
    int32_t cx1 = std::clamp<int32_t>(x1, 0, int32_t(W)), cy1 = std::clamp<int32_t>(y1, 0, int32_t(H));
    VkRect2D rect{{cx0, cy0}, {uint32_t(std::max(0, cx1 - cx0)), uint32_t(std::max(0, cy1 - cy0))}};
    if (!boundScValid_ || std::memcmp(&boundScissor_, &rect, sizeof(rect)) != 0) { vkCmdSetScissor(Cmd(), 0, 1, &rect); boundScissor_ = rect; boundScValid_ = true; }
}
void VulkanBackend::DrawGeometry(const Assembled& a) {
    // Runs of draws share one buffer: when every binding is the same bytes from the same source as the
    // last draw's, its upload is still live in this segment and still bound, so neither is repeated.
    bool sameVb = vbValid_ && vbCount_ == a.buffer_count;
    for (uint32_t i = 0; sameVb && i < a.buffer_count; i++)
        sameVb = vbLast_[i].src == a.buffers[i].src && vbLast_[i].bytes == a.buffers[i].bytes &&
                 std::memcmp(vbLast_[i].copy.data(), a.buffers[i].src, a.buffers[i].bytes) == 0;
    if (!sameVb) {
        VkBuffer bufs[16]; VkDeviceSize offs[16]{};
        for (uint32_t i = 0; i < a.buffer_count; i++) {
            Alloc vb = UploadAlloc(a.buffers[i].bytes, 16); if (!vb.cpu) { vbValid_ = false; return; }
            std::memcpy(vb.cpu, a.buffers[i].src, a.buffers[i].bytes); bufs[i] = vb.buffer; offs[i] = vb.off;
            VbCache& c = vbLast_[i];
            c.src = a.buffers[i].src; c.bytes = a.buffers[i].bytes; c.alloc = vb;
            c.copy.assign(static_cast<const uint8_t*>(a.buffers[i].src), static_cast<const uint8_t*>(a.buffers[i].src) + a.buffers[i].bytes);
        }
        if (a.buffer_count) vkCmdBindVertexBuffers(Cmd(), 0, a.buffer_count, bufs, offs);
        vbCount_ = a.buffer_count; vbValid_ = true;
    }
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
        Alloc ib = UploadAlloc(ibytes, 4); if (!ib.cpu) return;
        std::memcpy(ib.cpu, a.index_src, ibytes);
        vkCmdBindIndexBuffer(Cmd(), ib.buffer, ib.off, a.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexed(Cmd(), a.index_count, 1, 0, a.base_vertex, 0);
    } else vkCmdDraw(Cmd(), a.draw_count, 1, 0, 0);
}
DrawShaders ClassifyShaders(const State& s, const Assembled& a, uint32_t count) {
    DrawShaders sh; sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    sh.quad = count <= 6 && !s.rs[kRsZEnable]; if (XBE_GETENV("XBE_NO_QUAD")) sh.quad = false;
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    if (!sh.prog) sh.fk = MakeFixedKey(s); return sh;
}
uint64_t VertexKeyOf(const State& s, const Assembled& a, const DrawShaders& sh) {
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : Hash(&s.vs_handle, 4, a.regs | 0x10000ull);
    uint64_t vkey = Hash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= 0x5A5Aull;
    if (sh.quad) vkey ^= 0xC3C30000ull;
    if (!sh.prog) vkey = Hash(&sh.fk, sizeof(sh.fk), vkey);
    return vkey;
}
void BuildPsoKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, Target* rt, Target* ds, PsoKey& k) {
    std::memset(&k, 0, sizeof(k)); k.vs = vh; k.ps = ph; k.regs = a.regs;
    for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) {
        const VertexElement& e = a.elements[size_t(r)];
        k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        k.strides[e.buffer] = a.buffers[e.buffer].stride;
    }
    k.topo = uint32_t(a.topology); k.strip = a.strip; k.has_rt = rt != nullptr; k.has_ds = ds != nullptr; k.rtfmt = rt ? uint32_t(kBgra) : 0;
    k.sref = SimpleState(s, kMStencilRef) & 0xFF;
    k.blend = SimpleState(s, kMBlendEnable) != 0;
    if (k.blend) { k.src = SimpleState(s, kMSrcBlend); k.dst = SimpleState(s, kMDestBlend); k.op = SimpleState(s, kMBlendOp); }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    k.wmask = ((cw >> 16) & 1) | ((cw >> 8) & 1) << 1 | (cw & 1) << 2 | ((cw >> 24) & 1) << 3;
    if (k.has_ds) {
        k.zen = s.rs[kRsZEnable] != 0;
        if (k.zen) { k.zwrite = SimpleState(s, kMZWriteEnable) != 0; k.zfunc = SimpleState(s, kMZFunc); }
        // XBE_VK_ZLESS_AS_LEQUAL=1 (experiment): ties pass, to test coplanar z-fighting.
        static const bool lessAsLequal = [] { const char* v = XBE_GETENV("XBE_VK_ZLESS_AS_LEQUAL"); return v && *v == '1'; }();
        if (lessAsLequal && k.zen && k.zfunc == 0x201) k.zfunc = 0x203;
        k.sten = s.rs[kRsStencilEnable] != 0;
        if (k.sten) { k.sfunc = SimpleState(s, kMStencilFunc); k.smask = SimpleState(s, kMStencilMask) & 0xFF; k.swmask = SimpleState(s, kMStencilWriteMask) & 0xFF; k.sfail = s.rs[kRsStencilFail]; k.szfail = SimpleState(s, kMStencilZFail); k.spass = SimpleState(s, kMStencilPass); }
        if (a.topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable)) {
            k.zbias = int32_t(std::lround(BitsF(SimpleState(s, kMDepthOffset)) * 16777215.0f / s.zscale));
            k.zslope = BitsF(SimpleState(s, kMSlopeScale)) * (ds ? float(ds->w) / ds->gw : 1.0f);
        }
        // XBE_VK_ZBIAS_INDEXED=<index count>:<steps>[,...]: push a triangle draw with exactly that many
        // indices back by <steps> depth steps (the units of k.zbias) when it tests LESS or LEQUAL and
        // writes depth. This is for a base layer that later coplanar layers must cover: different
        // meshes on one plane round to different depths on a host GPU, and the base can win by under a
        // step. Off unless set; a title may set it as a default for one known mesh.
        static const std::vector<std::pair<uint32_t, int32_t>> indexedBias = [] {
            std::vector<std::pair<uint32_t, int32_t>> v;
            for (const char* p = std::getenv("XBE_VK_ZBIAS_INDEXED"); p && *p;) {
                char* end = nullptr;
                const unsigned long n = std::strtoul(p, &end, 0);
                if (end == p || *end != ':') break;
                p = end + 1;
                const long steps = std::strtol(p, &end, 0);
                if (end == p) break;
                v.emplace_back(uint32_t(n), int32_t(steps));
                LOGI("vulkan: depth bias %ld steps on %lu-index triangle draws (XBE_VK_ZBIAS_INDEXED)", steps, n);
                p = *end == ',' ? end + 1 : end;
                if (end == p) break;
            }
            return v;
        }();
        if (!indexedBias.empty() && k.zen && k.zwrite && (k.zfunc == 0x201 || k.zfunc == 0x203) &&
            a.topology == Topology::Triangles)
            for (const auto& [n, steps] : indexedBias)
                if (a.index_count == n) { k.zbias += steps; break; }
    }
    uint32_t cull = s.rs[kRsCullMode]; k.cull = cull != 0 && a.topology == Topology::Triangles; k.ccw = cull == 0x900; k.fill = s.rs[kRsFillMode];
}
// ---- XBE_VK_DEBUG_DRAW: one draw in full, every 60th present ----
// The vertex stage worked on the CPU the way the generated HLSL does it (VertexProgramHlsl's microcode
// fields, FixedVertexHlsl's pretransformed path, kVsEpilogue's pixel to clip step), so the log states
// where a draw lands and what it samples instead of leaving it to be guessed from a picture.
uint32_t VsField(const uint32_t* t, int sub, int bit, int len) { return (t[sub] >> bit) & ((1u << len) - 1); }
void VsWrite(float* dst, const float* src, uint32_t mask) { for (int i = 0; i < 4; i++) if ((mask >> (3 - i)) & 1) dst[i] = src[i]; }
float VsMagClamp(float v) { float m = std::clamp(std::fabs(v), 5.42101e-20f, 1.84467e+19f); return v < 0 ? -m : m; }
// out: by output register, 0 oPos, 3 oD0, 4 oD1, 5 oFog, 6 oPts, 7 oB0, 8 oB1, 9 to 12 oT0 to oT3
void EvalVertexProgram(const std::vector<uint32_t>& prog, uint16_t regs, const float (&v)[16][4], const std::array<std::array<float, 4>, 192>& c,
                       float (&out)[16][4], std::vector<int>& reads) {
    float R[13][4] = {};  // R0 to R11, R12 is oPos
    std::memset(out, 0, sizeof(out));
    for (int o : {3, 7, 9, 10, 11, 12}) out[o][3] = 1;
    out[6][0] = out[6][1] = out[6][2] = out[6][3] = 1;
    int a0 = 0;
    auto operand = [&](const uint32_t* t, int which, float (&o)[4]) {
        uint32_t neg, sw[4], reg, mux;
        if (which == 0) { neg = VsField(t, 1, 8, 1); sw[0] = VsField(t, 1, 6, 2); sw[1] = VsField(t, 1, 4, 2); sw[2] = VsField(t, 1, 2, 2); sw[3] = VsField(t, 1, 0, 2); reg = VsField(t, 2, 28, 4); mux = VsField(t, 2, 26, 2); }
        else if (which == 1) { neg = VsField(t, 2, 25, 1); sw[0] = VsField(t, 2, 23, 2); sw[1] = VsField(t, 2, 21, 2); sw[2] = VsField(t, 2, 19, 2); sw[3] = VsField(t, 2, 17, 2); reg = VsField(t, 2, 13, 4); mux = VsField(t, 2, 11, 2); }
        else {
            neg = VsField(t, 2, 10, 1); sw[0] = VsField(t, 2, 8, 2); sw[1] = VsField(t, 2, 6, 2); sw[2] = VsField(t, 2, 4, 2); sw[3] = VsField(t, 2, 2, 2);
            reg = VsField(t, 2, 0, 2) << 2 | VsField(t, 3, 30, 2); mux = VsField(t, 3, 28, 2);
            uint32_t ilu = VsField(t, 1, 25, 3); if (ilu >= 2 && ilu <= 6) sw[1] = sw[2] = sw[3] = sw[0];
        }
        const float one[4] = {1, 1, 1, 1}, unit[4] = {0, 0, 0, 1}; const float* base;
        if (mux == 1) base = R[std::min<uint32_t>(reg, 12)];
        else if (mux == 2) { uint32_t vi = VsField(t, 1, 9, 4); base = (regs >> vi) & 1 ? v[vi] : vi == 3 ? one : unit; }
        else { uint32_t cr = VsField(t, 1, 13, 8); int idx = VsField(t, 3, 1, 1) ? std::clamp(a0 + int(cr), 0, 191) : int(cr); base = c[size_t(idx)].data(); reads.push_back(idx); }
        for (int i = 0; i < 4; i++) o[i] = neg ? -base[sw[i]] : base[sw[i]];
    };
    for (size_t n = 0; n + 4 <= prog.size(); n += 4) {
        const uint32_t* t = &prog[n];
        uint32_t mac = VsField(t, 1, 21, 4), ilu = VsField(t, 1, 25, 3);
        if (mac || ilu) {
            float A[4], B[4], C[4], mr[4] = {}, ir[4] = {};
            operand(t, 0, A); operand(t, 1, B); operand(t, 2, C);
            auto mul = [](float x, float y) { return x == 0 || y == 0 ? 0.0f : x * y; };
            switch (mac) {
                case 1: case 13: std::memcpy(mr, A, sizeof(mr)); break;
                case 2: for (int i = 0; i < 4; i++) mr[i] = mul(A[i], B[i]); break;
                case 3: for (int i = 0; i < 4; i++) mr[i] = A[i] + C[i]; break;
                case 4: for (int i = 0; i < 4; i++) mr[i] = mul(A[i], B[i]) + C[i]; break;
                case 5: mr[0] = mr[1] = mr[2] = mr[3] = A[0] * B[0] + A[1] * B[1] + A[2] * B[2]; break;
                case 6: mr[0] = mr[1] = mr[2] = mr[3] = A[0] * B[0] + A[1] * B[1] + A[2] * B[2] + B[3]; break;
                case 7: mr[0] = mr[1] = mr[2] = mr[3] = A[0] * B[0] + A[1] * B[1] + A[2] * B[2] + A[3] * B[3]; break;
                case 8: mr[0] = 1; mr[1] = A[1] * B[1]; mr[2] = A[2]; mr[3] = B[3]; break;
                case 9: for (int i = 0; i < 4; i++) mr[i] = std::min(A[i], B[i]); break;
                case 10: for (int i = 0; i < 4; i++) mr[i] = std::max(A[i], B[i]); break;
                case 11: for (int i = 0; i < 4; i++) mr[i] = A[i] < B[i] ? 1.0f : 0.0f; break;
                case 12: for (int i = 0; i < 4; i++) mr[i] = A[i] >= B[i] ? 1.0f : 0.0f; break;
                default: break;
            }
            float x = C[0], whole = std::floor(x), mag = std::fabs(x), l2 = std::log2(mag), ex = std::floor(l2);
            switch (ilu) {
                case 1: std::memcpy(ir, C, sizeof(ir)); break;
                case 2: ir[0] = ir[1] = ir[2] = ir[3] = 1.0f / x; break;
                case 3: ir[0] = ir[1] = ir[2] = ir[3] = VsMagClamp(1.0f / x); break;
                case 4: ir[0] = ir[1] = ir[2] = ir[3] = x == 0 ? INFINITY : 1.0f / std::sqrt(mag); break;
                case 5: ir[0] = std::exp2(whole); ir[1] = x - whole; ir[2] = std::exp2(x); ir[3] = 1; break;
                case 6: if (mag == 0) { ir[0] = ir[2] = -INFINITY; ir[1] = ir[3] = 1; } else { ir[0] = ex; ir[1] = mag / std::exp2(ex); ir[2] = l2; ir[3] = 1; } break;
                case 7: { const float cap = 127.99609375f; float d = std::max(C[0], 0.0f);
                          ir[0] = 1; ir[1] = d; ir[2] = d > 0 ? std::exp2(std::clamp(C[3], -cap, cap) * std::log2(std::max(C[1], 0.0f))) : 0; ir[3] = 1; break; }
                default: break;
            }
            uint32_t r = VsField(t, 3, 20, 4), omask = VsField(t, 3, 12, 4);
            if (mac == 13) a0 = int(std::floor(mr[0] + 1e-3f));
            else if (mac) { uint32_t m = VsField(t, 3, 24, 4); if (ilu && r == 1) m = 0; if (m && r <= 12) VsWrite(R[r], mr, m); }
            if (ilu) { uint32_t m = VsField(t, 3, 16, 4), d = mac ? 1 : r; if (m && d <= 12) VsWrite(R[d], ir, m); }
            bool useIlu = VsField(t, 3, 2, 1) == 1;
            if (omask && VsField(t, 3, 11, 1) && ((useIlu && ilu) || (!useIlu && mac && mac != 13))) {
                uint32_t o = VsField(t, 3, 3, 8) & 0xF;
                VsWrite(o == 0 ? R[12] : out[o], useIlu ? ir : mr, omask);
            }
        }
        if (VsField(t, 3, 0, 1)) break;
    }
    std::memcpy(out[0], R[12], sizeof(out[0]));
}
// one register of one vertex as the shader reads it: the element's components, (0, 0, 0, 1) behind them, then
// the decode the vertex shader finishes a raw element with
void ReadVertexRegister(const Assembled& a, int r, uint32_t vtx, float (&o)[4]) {
    o[0] = o[1] = o[2] = 0; o[3] = 1;
    const VertexElement& e = a.elements[size_t(r)]; const VertexBuffer& vb = a.buffers[e.buffer];
    if (!vb.src || !vb.stride || uint64_t(vtx + 1) * vb.stride > vb.bytes) return;
    const uint8_t* p = vb.src + size_t(vtx) * vb.stride + e.offset;
    auto f32 = [&](int n) { std::memcpy(o, p, size_t(n) * 4); };
    auto i16 = [&](int n, float div) { for (int i = 0; i < n; i++) { int16_t x; std::memcpy(&x, p + i * 2, 2); o[i] = div ? std::max(x / div, -1.0f) : float(x); } };
    auto u8 = [&](int n) { for (int i = 0; i < n; i++) o[i] = p[i] / 255.0f; };
    switch (e.format) {
        case kDxgiRgba32f: f32(4); break; case kDxgiRgb32f: f32(3); break; case kDxgiRg32f: f32(2); break; case kDxgiR32f: f32(1); break;
        case kDxgiR32u: { uint32_t u; std::memcpy(&u, p, 4); o[0] = float(u); break; }
        case kDxgiRgba16Snorm: i16(4, 32767); break; case kDxgiRg16Snorm: i16(2, 32767); break; case kDxgiR16Snorm: i16(1, 32767); break;
        case kDxgiRgba16Sint: i16(4, 0); break; case kDxgiRg16Sint: i16(2, 0); break; case kDxgiR16Sint: i16(1, 0); break;
        case kDxgiRgba8: u8(4); break; case kDxgiRg8: u8(2); break; case kDxgiR8: u8(1); break;
        case kDxgiBgra8: o[0] = p[2] / 255.0f; o[1] = p[1] / 255.0f; o[2] = p[0] / 255.0f; o[3] = p[3] / 255.0f; break;
        default: break;
    }
    switch (uint32_t(a.decode >> (r * 4)) & 15) {
        case kDecodeW1: case kDecodeIntW1: o[3] = 1; break;
        case kDecodePacked: { uint32_t u; std::memcpy(&u, p, 4);
            o[0] = std::max(float(int32_t(u << 21) >> 21) / 1023.0f, -1.0f); o[1] = std::max(float(int32_t(u << 10) >> 21) / 1023.0f, -1.0f);
            o[2] = std::max(float(int32_t(u) >> 22) / 511.0f, -1.0f); o[3] = 1; break; }
        case kDecodeFloat2H: o[3] = o[2]; o[2] = 0; break;
        default: break;
    }
}
void VulkanBackend::LogDraw(const State& s, uint32_t prim, uint32_t count, const Assembled& a, const DrawShaders& sh, const DrawTextures& stages,
                            const DrawConstants& c, GuestExtent size) {
    const Target* rt = boundRt_ ? boundRt_ : boundDs_;
    const uint32_t W = rt ? rt->w : 0, H = rt ? rt->h : 0;
    LOGI("vk-draw: present %llu rt %08X prim %u count %u | %u vertices, %u indices, draw count %u, topology %u strip %d",
         (unsigned long long)presents_, s.rt.data, prim, count, a.vertex_count, a.index_count, a.draw_count, uint32_t(a.topology), int(a.strip));
    LOGI("vk-draw:  vertex shader %08X: %s, pretransformed %d, quad %d, registers %04X, decode %llX",
         s.vs_handle, sh.prog ? "program" : "fixed function", int(a.pretransformed), int(sh.quad), a.regs, (unsigned long long)a.decode);
    if (s.vs && (s.vs_handle & 1)) {
        std::string decl; char tok[16];
        for (uint32_t d : s.vs->decl) { std::snprintf(tok, sizeof(tok), " %08X", d); decl += tok; }
        LOGI("vk-draw:  declaration%s | program %zu instructions", decl.c_str(), s.vs->program.size() / 4);
    }
    const auto& v = s.viewport;
    std::string sc; char buf[96];
    for (uint32_t i = 0; i < s.scissor_count; i++) { std::snprintf(buf, sizeof(buf), " (%u,%u)-(%u,%u)", s.scissors[i * 4], s.scissors[i * 4 + 1], s.scissors[i * 4 + 2], s.scissors[i * 4 + 3]); sc += buf; }
    LOGI("vk-draw:  viewport (%u,%u %ux%u z %.3f..%.3f) scissors %u%s | screen space offset (%.5f,%.5f) zscale %.0f | multisample antialias %u mask %08X mode %u rendertarget mode %u",
         v.x, v.y, v.w, v.h, double(v.min_z), double(v.max_z), s.scissor_count, sc.c_str(), double(s.ss_offset_x), double(s.ss_offset_y), double(s.zscale),
         s.rs[kRsMultiSampleAntiAlias], s.rs[kRsMultiSampleMask], s.rs[kRsMultiSampleMode], s.rs[kRsMultiSampleRenderTargetMode]);
    LOGI("vk-draw:  target guest %ux%u host %ux%u (render scale %.3f) | guest extent %ux%u dx %.1f supersample %.0fx%.0f | surf (%.1f, %.1f, %.3g)",
         rt ? rt->gw : 0, rt ? rt->gh : 0, W, H, double(scale_), size.w, size.h, double(size.dx), double(s.super_x), double(s.super_y),
         double(c.surf[0]), double(c.surf[1]), double(c.surf[2]));
    for (int i = 0; i < 4; i++) {
        if (!stages.hasDesc[i]) continue;
        const TextureDesc& d = stages.desc[i];
        LOGI("vk-draw:  stage %d texture %08X format %02X %s %ux%u depth %u levels %u pitch %u linear %d cube %d, %u bytes | target %d kind %u rect %u | texsize (%.0f, %.0f, %.6f, %.6f) uvrect (%.5f,%.5f)-(%.5f,%.5f)",
             i, d.data, d.format, Format(d.format).name, d.width, d.height, d.depth, d.levels, d.pitch, int(d.linear), int(d.cube), TotalSize(d),
             int(stages.rt[i]), stages.info[i].kind, stages.info[i].rect, double(c.texsize[i][0]), double(c.texsize[i][1]), double(c.texsize[i][2]), double(c.texsize[i][3]),
             double(c.uvrect[i][0]), double(c.uvrect[i][1]), double(c.uvrect[i][2]), double(c.uvrect[i][3]));
    }
    {
        static int st = 0;
        const char* frame = XBE_GETENV("XBE_VK_DEBUG_PRESENT");
        if ((frame && *frame && presents_ == std::strtoull(frame, nullptr, 0)) || presents_ == stepTarget_ || st++ < 24)
            LOGI("vk-draw:  states alpha_test %u func %u ref %u blend %u src %u dst %u op %u | colorop %u args %u/%u/%u alphaop %u args %u/%u/%u result %u | cull %u zen %u zfunc %u zwrite %u",
                 SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef),
                 SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend), SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp),
                 s.tss[0][kTssColorOp], s.tss[0][kTssColorArg0], s.tss[0][kTssColorArg1], s.tss[0][kTssColorArg2],
                 s.tss[0][kTssAlphaOp], s.tss[0][kTssAlphaArg0], s.tss[0][kTssAlphaArg1], s.tss[0][kTssAlphaArg2],
                 s.tss[0][kTssResultArg], s.rs[kRsCullMode], s.rs[kRsZEnable], SimpleState(s, kMZFunc), SimpleState(s, kMZWriteEnable));
        for (int i = 1; i < 4; i++)
            LOGI("vk-draw:  stage %d combiner colorop %u args %u/%u/%u alphaop %u args %u/%u/%u result %u tex %08X",
                 i, s.tss[i][kTssColorOp], s.tss[i][kTssColorArg0], s.tss[i][kTssColorArg1], s.tss[i][kTssColorArg2],
                 s.tss[i][kTssAlphaOp], s.tss[i][kTssAlphaArg0], s.tss[i][kTssAlphaArg1], s.tss[i][kTssAlphaArg2],
                 s.tss[i][kTssResultArg], s.textures[i]);
    }
    for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) {
        const VertexElement& e = a.elements[size_t(r)];
        LOGI("vk-draw:  register %d: format %u, buffer %u offset %u stride %u", r, e.format, e.buffer, e.offset, a.buffers[e.buffer].stride);
    }
    {
        const float* t0 = s.transforms[16].data();
        LOGI("vk-draw:  texture0 transform [%.4f %.4f %.4f %.4f] [%.4f %.4f %.4f %.4f] [%.4f %.4f %.4f %.4f] [%.4f %.4f %.4f %.4f]",
             double(t0[0]), double(t0[1]), double(t0[2]), double(t0[3]), double(t0[4]), double(t0[5]), double(t0[6]), double(t0[7]),
             double(t0[8]), double(t0[9]), double(t0[10]), double(t0[11]), double(t0[12]), double(t0[13]), double(t0[14]), double(t0[15]));
    }
    std::vector<int> reads;
    // XBE_VK_DRAW_BBOX=1: one host-pixel bbox over every vertex in the draw.
    // Log-only diagnostic; the sampled vertex lines below only cover the first four.
    {
        static const bool drawBBox = XBE_GETENV("XBE_VK_DRAW_BBOX") != nullptr;
        if (drawBBox && a.vertex_count) {
            float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
            float nz0 = 1e30f, nz1 = -1e30f;
            float wx0 = 1e30f, wy0 = 1e30f, wz0 = 1e30f, wx1 = -1e30f, wy1 = -1e30f, wz1 = -1e30f;
            for (uint32_t vtx = 0; vtx < a.vertex_count; vtx++) {
                float in[16][4] = {}, out[16][4] = {};
                for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) ReadVertexRegister(a, r, vtx, in[r]);
                wx0 = std::min(wx0, in[0][0]); wy0 = std::min(wy0, in[0][1]); wz0 = std::min(wz0, in[0][2]);
                wx1 = std::max(wx1, in[0][0]); wy1 = std::max(wy1, in[0][1]); wz1 = std::max(wz1, in[0][2]);
                float p[4];
                if (sh.prog) { EvalVertexProgram(s.vs->program, a.regs, in, s.vsc, out, reads); std::memcpy(p, out[0], sizeof(p)); }
                else if (a.pretransformed) { p[0] = in[0][0]; p[1] = in[0][1]; p[2] = in[0][2] / c.surf[2]; p[3] = in[0][3] == 0 ? 1 : 1 / in[0][3]; std::memcpy(out[9], in[9], sizeof(out[9])); }
                else {
                    float cp[4]; for (int i = 0; i < 4; i++) cp[i] = in[0][0] * c.wvp[i * 4] + in[0][1] * c.wvp[i * 4 + 1] + in[0][2] * c.wvp[i * 4 + 2] + c.wvp[i * 4 + 3];
                    p[0] = (cp[0] / cp[3] + 1) * 0.5f * c.surf[0]; p[1] = (1 - cp[1] / cp[3]) * 0.5f * c.surf[1]; p[2] = cp[2] / cp[3] / c.surf[2]; p[3] = cp[3];
                    std::memcpy(out[9], in[9], sizeof(out[9]));
                }
                float px = std::fabs(p[0] - (c.surf[0] - 0.5f)) < 1e-3f ? c.surf[0] : p[0], py = std::fabs(p[1] - (c.surf[1] - 0.5f)) < 1e-3f ? c.surf[1] : p[1];
                float nx = px * 2 / c.surf[0] - 1, ny = 1 - py * 2 / c.surf[1];
                float hx = (nx + 1) * 0.5f * float(W), hy = (1 - ny) * 0.5f * float(H);
                x0 = std::min(x0, hx); y0 = std::min(y0, hy); x1 = std::max(x1, hx); y1 = std::max(y1, hy);
                const float nz = p[2] * c.surf[2];
                nz0 = std::min(nz0, nz); nz1 = std::max(nz1, nz);
            }
            LOGI("vk-draw:  bbox host (%.1f,%.1f)-(%.1f,%.1f) over %u verts nz %.6f..%.6f",
                 double(x0), double(y0), double(x1), double(y1), a.vertex_count, double(nz0), double(nz1));
            LOGI("vk-draw:  bbox world (%.1f,%.1f,%.1f)-(%.1f,%.1f,%.1f) over %u verts",
                 double(wx0), double(wy0), double(wz0), double(wx1), double(wy1), double(wz1), a.vertex_count);
            {
                const VertexBuffer& vb = a.buffers[a.elements[0].buffer];
                if (vb.src && vb.stride) {
                    uint32_t rawPos = 0, rawColor = 0; int cr = -1;
                    std::memcpy(&rawPos, vb.src + a.elements[0].offset, 4);
                    for (int r = 0; r < 16; r++)
                        if ((a.regs >> r) & 1 && a.elements[r].format == kDxgiBgra8) {
                            cr = r; std::memcpy(&rawColor, vb.src + a.elements[r].offset, 4); break;
                        }
                    LOGI("vk-draw:  raw v0 pos=%08X colorReg=%d color=%08X (stride %u)", rawPos, cr, rawColor, vb.stride);
                }
            }
        }
    }
    for (uint32_t vtx = 0; vtx < std::min(a.vertex_count, 4u); vtx++) {
        float in[16][4] = {}, out[16][4] = {};
        std::string regs;
        for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) {
            ReadVertexRegister(a, r, vtx, in[r]);
            std::snprintf(buf, sizeof(buf), " v%d (%.4f, %.4f, %.4f, %.4f)", r, double(in[r][0]), double(in[r][1]), double(in[r][2]), double(in[r][3])); regs += buf;
        }
        LOGI("vk-draw:  vertex %u:%s", vtx, regs.c_str());
        float p[4];
        if (sh.prog) { EvalVertexProgram(s.vs->program, a.regs, in, s.vsc, out, reads); std::memcpy(p, out[0], sizeof(p)); }
        else if (a.pretransformed) { p[0] = in[0][0]; p[1] = in[0][1]; p[2] = in[0][2] / c.surf[2]; p[3] = in[0][3] == 0 ? 1 : 1 / in[0][3]; std::memcpy(out[9], in[9], sizeof(out[9])); }
        else {
            // FillConstants' wvp already holds the viewport: clip space straight out, shown here as the pixel that is
            float cp[4]; for (int i = 0; i < 4; i++) cp[i] = in[0][0] * c.wvp[i * 4] + in[0][1] * c.wvp[i * 4 + 1] + in[0][2] * c.wvp[i * 4 + 2] + c.wvp[i * 4 + 3];
            p[0] = (cp[0] / cp[3] + 1) * 0.5f * c.surf[0]; p[1] = (1 - cp[1] / cp[3]) * 0.5f * c.surf[1]; p[2] = cp[2] / cp[3] / c.surf[2]; p[3] = cp[3];
            std::memcpy(out[9], in[9], sizeof(out[9]));
        }
        if (sh.prog && (XBE_GETENV("XBE_VK_DEBUG_PRESENT") || presents_ == stepTarget_))
            LOGI("vk-draw:  vertex %u: oD0 (%.4f, %.4f, %.4f, %.4f) oD1 (%.4f, %.4f, %.4f, %.4f)",
                 vtx, double(out[3][0]), double(out[3][1]), double(out[3][2]), double(out[3][3]),
                 double(out[4][0]), double(out[4][1]), double(out[4][2]), double(out[4][3]));
        // kVsEpilogue: a pass ending half a pixel short of the far edges is pulled out to them, then pixels to clip
        float px = std::fabs(p[0] - (c.surf[0] - 0.5f)) < 1e-3f ? c.surf[0] : p[0], py = std::fabs(p[1] - (c.surf[1] - 0.5f)) < 1e-3f ? c.surf[1] : p[1];
        float nx = px * 2 / c.surf[0] - 1, ny = 1 - py * 2 / c.surf[1], nz = p[2] * c.surf[2];
        float hx = (nx + 1) * 0.5f * float(W), hy = (1 - ny) * 0.5f * float(H);
        const float* tc = out[9]; float uv[2] = {tc[0], tc[1]};
        if (sh.prog && tc[3] != 0) { uv[0] /= tc[3]; uv[1] /= tc[3]; }
        if (stages.hasDesc[0] && stages.info[0].rect) { uv[0] /= c.texsize[0][0]; uv[1] /= c.texsize[0][1]; }
        uv[0] += c.texsize[0][2]; uv[1] += c.texsize[0][3];
        LOGI("vk-draw:  vertex %u: oPos (%.4f, %.4f, %.4f, %.4f) -> clip (%.5f, %.5f, %.5f) -> host pixel (%.2f, %.2f) = guest pixel (%.3f, %.3f) | oT0 (%.4f, %.4f, %.4f, %.4f) -> uv (%.5f, %.5f)",
             vtx, double(p[0]), double(p[1]), double(p[2]), double(p[3]), double(nx), double(ny), double(nz), double(hx), double(hy),
             double(W ? hx * float(size.w) / float(W) : 0), double(H ? hy * float(size.h) / float(H) : 0),
             double(tc[0]), double(tc[1]), double(tc[2]), double(tc[3]), double(uv[0]), double(uv[1]));
    }
    std::sort(reads.begin(), reads.end()); reads.erase(std::unique(reads.begin(), reads.end()), reads.end());
    for (int r : reads) LOGI("vk-draw:  c[%d] (D3D c%d) = (%.4f, %.4f, %.4f, %.4f)", r, r - 96, double(s.vsc[size_t(r)][0]), double(s.vsc[size_t(r)][1]), double(s.vsc[size_t(r)][2]), double(s.vsc[size_t(r)][3]));
}
// A draw's identity from one frame to the next: its shader, vertices, indices, target and range, and how many
// draws with all of those came before it this frame.
uint64_t VulkanBackend::MotionKey(const State& s, uint32_t prim, uint32_t start, uint32_t count) {
    if (motionFrame_ != presents_) {
        if (motionStat_[0])  // XBE_VK_TRACE_MOTION
            LOGI("motion present %llu: %u program draws, %u matched, %u moved, %u over 50 px, mean %.2f px, max %.1f px",
                 (unsigned long long)motionFrame_, motionStat_[0], motionStat_[1], motionStat_[2], motionStat_[3],
                 motionStat_[1] ? double(motionSum_ / float(motionStat_[1])) : 0.0, double(motionMax_));
        motionStat_ = {}; motionSum_ = motionMax_ = 0;
        motionPrev_.swap(motionCur_); motionCur_.clear(); motionSeen_.clear();
        motionFrame_ = presents_;
    }
    const uint32_t id[7] = {s.vs_handle, s.streams[0].vb, s.streams[1].vb, s.index_data, prim, start, count};
    const uint64_t base = Hash(id, sizeof(id));
    return Hash(&motionSeen_[base], sizeof(uint32_t), base) + motionSeen_[base]++;
}
void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    // XBE_FAST_UNTIL=<present>: preamble fast-forward. Skip all host draw work
    // (uploads, pipelines, targets, diagnostics) before the target present to
    // cut boot/menu wall time; the tiny visibility-test draws are still
    // executed so the title's visibility-gated UI/object logic stays intact.
    static const uint64_t fastUntil = [] {
        const char* v = XBE_GETENV("XBE_FAST_UNTIL");
        return v ? std::strtoull(v, nullptr, 10) : 0ull;
    }();
    if (fastUntil && presents_ < fastUntil && s.simple[kMCountEnable >> 2] == 0) return;
    VkPerfScope perfDraw{g_vkPerf.draw};
    g_vkPerf.draws++;
    // XBE_PROBE_READS="name@0xVA,name@0xVA,...": generic guest-RAM probe (u32 per
    // entry), logged at XBE_PROBE_AT=<present> once or every XBE_PROBE_EVERY=<n>
    // presents. The same VAs are the xbased oracle manifest (tools/tandem.py), so
    // a retail savestate and a recomp run answer the same questions.
    {
        static const char* spec = XBE_GETENV("XBE_PROBE_READS");
        static const uint32_t every = [] {
            const char* v = XBE_GETENV("XBE_PROBE_EVERY");
            return v ? uint32_t(std::strtoul(v, nullptr, 0)) : 60u;
        }();
        static const uint64_t at = [] {
            const char* v = XBE_GETENV("XBE_PROBE_AT");
            return v ? std::strtoull(v, nullptr, 0) : 0ull;
        }();
        static uint64_t lastProbe = ~0ull;
        if (spec && *spec && presents_ != lastProbe &&
            ((at && presents_ == at) || (!at && every && presents_ % every == 0))) {
            lastProbe = presents_;
            char line[1024];
            int off = std::snprintf(line, sizeof(line), "PROBE present=%llu", (unsigned long long)presents_);
            for (const char* p = spec; *p && off > 0 && off < int(sizeof(line)) - 80;) {
                const char* q = std::strchr(p, '@');
                if (!q) break;
                const std::string name(p, size_t(q - p));
                const uint32_t va = uint32_t(std::strtoul(q + 1, nullptr, 0));
                off += std::snprintf(line + off, sizeof(line) - size_t(off), " %s=%08X",
                                     name.c_str(), *reinterpret_cast<const uint32_t*>(kernel::HostPtr(va)));
                const char* comma = std::strchr(q + 1, ',');
                if (!comma) break;
                p = comma + 1;
            }
            LOGI("%s", line);
        }
    }
    // Per-present draw index and the delta since the 192-index far-LOD patch,
    // for the field-state A/B (the retail fan-out shows the patch first and the
    // field meshes later; the recomp must be compared in order).
    static uint64_t drawPresent = ~0ull;
    static uint32_t drawInPresent = 0;
    static uint32_t last192Draw = 0;
    static uint64_t last192Present = ~0ull;
    if (presents_ != drawPresent) { drawPresent = presents_; drawInPresent = 0; }
    const uint32_t thisDraw = drawInPresent++;
    const int d192 = (last192Present == presents_) ? int(thisDraw) - int(last192Draw) : -1;
    // Optional draw-prefix captures for a single present. The numbers in the
    // comma-separated list are zero-based Draw calls, captured before the call.
    static const char* stepPresent = XBE_GETENV("XBE_VK_STEP_PRESENT");
    static const char* stepList = XBE_GETENV("XBE_VK_STEP_DRAWS");
    static const char* stepOnCount = XBE_GETENV("XBE_VK_STEP_ON_COUNT");
    if (stepOnCount && *stepOnCount && count == std::strtoul(stepOnCount, nullptr, 0)) {
        stepTarget_ = presents_;
        LOGI("vk-step: count %u armed present %llu", count, (unsigned long long)stepTarget_);
    }
    bool stepFrame = (stepPresent && *stepPresent && presents_ == std::strtoull(stepPresent, nullptr, 0)) ||
                     presents_ == stepTarget_;
    if (stepFrame && stepList && *stepList && !diag::CaptureDir().empty()) {
        const uint32_t current = stepIndex_++;
        const char* p = stepList;
        while (*p) {
            char* end = nullptr;
            unsigned long value = std::strtoul(p, &end, 10);
            if (end == p) break;
            if (value == current) {
                if (Target* target = FindTarget(s.rt, false)) {
                    std::error_code ec;
                    auto dir = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir(), ec);
                    std::filesystem::create_directories(dir, ec);
                    char name[64];
                    std::snprintf(name, sizeof(name), "before_p%05llu_draw_%05u.bmp", (unsigned long long)presents_, current);
                    if (CapSaveColorAs(*target, dir / name))
                        LOGI("vk-step: present %llu before draw %u rt %08X prim %u count %u: %s",
                             (unsigned long long)presents_, current, s.rt.data, prim, count, (dir / name).string().c_str());
                    else LOGW("vk-step: failed to capture present %llu before draw %u", (unsigned long long)presents_, current);
                }
                break;
            }
            if (*end != ',') break;
            p = end + 1;
        }
    }
    if (cap_) CapStep(s.rt);
    if (DepthCopyDraw(s)) return;
    Assembled& a = asm_;
    if (!Assemble(s, prim, start, count, indices, a)) { g_vkPerf.skipped++; if (count) LOG_FIRST(16, "vulkan: draw skipped, nothing to assemble: rt %08X prim %u count %u", s.rt.data, prim, count); return; }
    g_vkPerf.verts += a.vertex_count; g_vkPerf.raw += a.vertices.empty() ? 1 : 0;
    if (recording_ && Cur().used > kUploadSize - kUploadReserve) Submit(true);  // Cur().used is only meaningful in the open segment
    if (!BindTargets(s)) { g_vkPerf.skipped++; return; }
    DrawShaders sh = ClassifyShaders(s, a, count);
    if (sh.prog && !s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
    sh.vkey = VertexKeyOf(s, a, sh); EnsureVertexShader(s, a, sh);
    DrawTextures stages; if (!BindStageTextures(s, stages)) { g_vkPerf.skipped++; return; }
    PixelKey pk = MakePixelKey(s, stages.info); pk.quad = sh.quad;
    // A blended draw that also writes depth relies on the console's integer depth: a game lays flattened
    // shadow meshes on one plane at one depth, and the LESS test then rejects every later triangle over a
    // pixel already shaded, so overlaps darken once. Float depth after the host's divide differs by an ulp
    // between triangles, and overlaps darkened again in a polygon pattern that shimmered (#107). Those draws
    // round their depth to the console's steps; other draws keep early depth tests.
    pk.console_depth = boundDs_ && s.rs[kRsZEnable] && SimpleState(s, kMZWriteEnable) && SimpleState(s, kMBlendEnable) &&
                       s.zscale >= 1.0f && s.zscale <= 16777215.0f;
    sh.pkey = Hash(&pk, sizeof(pk)); EnsurePixelShader(pk, sh);
    if (!sh.vs || !sh.ps) { g_vkPerf.skipped++; g_vkPerf.nopipeline++; g_vkPerf.nopipeShader++; LOG_FIRST(16, "vulkan: draw skipped, no shader: rt %08X", s.rt.data); return; }
    PsoKey k; BuildPsoKey(s, a, sh.vh, sh.ph, boundRt_, boundDs_, k); k.samples = PassSamples(boundRt_, boundDs_);
    k.motion = k.samples == 1 && boundRt_ && boundRt_->mv.Valid();
    if (const char* fontAddr = XBE_GETENV("XBE_FONT_ZALWAYS")) {
        uint32_t want = uint32_t(std::strtoul(fontAddr, nullptr, 16));
        if (stages.hasDesc[0] && stages.desc[0].data == want) { k.zen = 1; k.zfunc = 0x207; }
    }
    if (XBE_GETENV("XBE_VK_TRACE_PSO_STRIDES")) {
        // Compare the old key (which omitted strides) throughout a run. Report
        // actual conflicting draws, rather than inferring them from a sample.
        struct Seen { PsoKey key; uint64_t present; };
        static std::unordered_map<uint64_t, Seen> first;
        static std::unordered_set<uint64_t> reported;
        static unsigned reports = 0;
        PsoKey legacy = k; std::memset(legacy.strides, 0, sizeof(legacy.strides));
        uint64_t h = Hash(&legacy, sizeof(legacy));
        auto [it, inserted] = first.try_emplace(h, Seen{k, presents_});
        if (!inserted && reports < 64) {
            PsoKey old = it->second.key; std::memset(old.strides, 0, sizeof(old.strides));
            if (!std::memcmp(&legacy, &old, sizeof(old))) {
                for (unsigned b = 0; b < 16; b++) if (k.strides[b] != it->second.key.strides[b]) {
                    if (reported.insert(Hash(k.strides, sizeof(k.strides), h)).second) {
                        LOGI("vk-pso-stride: present %llu buffer %u stride %u previously %u at present %llu regs %04X vs %llX ps %llX",
                             (unsigned long long)presents_, b, k.strides[b], it->second.key.strides[b],
                             (unsigned long long)it->second.present, k.regs, (unsigned long long)k.vs, (unsigned long long)k.ps);
                        reports++;
                    }
                    break;
                }
            }
        }
    }
    VkPipeline pso = EnsurePipeline(k, sh.vs, sh.ps);
    if (!pso) { g_vkPerf.skipped++; g_vkPerf.nopipeline++; g_vkPerf.nopipePso++; LOG_FIRST(16, "vulkan: draw skipped, no pipeline: rt %08X vs %llx ps %llx", s.rt.data, (unsigned long long)sh.vh, (unsigned long long)sh.ph); return; }
    GuestExtent size = BoundExtent(boundRt_ ? s.rt : s.zs);
    DrawConstants c{}; FillUvRect(s, prim, count, a, sh, stages, c); FillUvScale(s, a, sh, stages, c); FillConstants(s, sh, stages, size, c);
    if (stepFrame && stepIndex_) {
        const uint32_t all = stepIndex_ - 1;
        LOGI("vk-step-draw index=%u prim=%u count=%u verts=%u vs=%08X ps=%08X rt=%08X zs=%08X blend=%u/%u/%u/%u cw=%u",
             all, prim, a.index_count, a.vertex_count, s.vs_handle, s.ps ? s.ps->handle : 0u,
             s.rt.data, s.zs.data, SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend),
             SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp), SimpleState(s, kMColorWriteEnable));
        for (int i = 0; i < 4; i++) {
            if (!stages.hasDesc[i]) continue;
            const TextureDesc& d = stages.desc[i];
            const uint32_t rawSize = TotalSize(d);
            const uint64_t rawHash = Fnv1a64(kernel::HostPtr(d.data), rawSize);
            LOGI("vk-step-tex index=%u stage=%d data=%08X fmt=%02X w=%u h=%u levels=%u pitch=%u linear=%u rt=%u rawbytes=%u rawhash=%016llX",
                 all, i, d.data, d.format, d.width, d.height, d.levels, d.pitch,
                 unsigned(d.linear), unsigned(stages.rt[i]), rawSize, (unsigned long long)rawHash);
        }
    }
    // XBE_VK_DUMP_POS_COUNTS=3526,190: once per listed index count, write each vertex's input
    // position and vertex-program output to pos_count_<n>.txt in the capture directory.
    if (static const char* posCounts = XBE_GETENV("XBE_VK_DUMP_POS_COUNTS"); posCounts && *posCounts && sh.prog && s.vs &&
        !diag::CaptureDir().empty()) {
        static std::unordered_set<uint32_t> done;
        bool want = false;
        for (const char* p = posCounts; *p;) {
            char* end = nullptr; unsigned long v = std::strtoul(p, &end, 10);
            if (end == p) break;
            if (v == a.index_count) want = true;
            if (*end != ',') break;
            p = end + 1;
        }
        if (want && done.insert(a.index_count).second) {
            char pname[64]; std::snprintf(pname, sizeof(pname), "pos_count_%u.txt", a.index_count);
            std::error_code ec; std::filesystem::create_directories(app::ExeDir() / diag::CaptureDir(), ec);
            if (FILE* pf = std::fopen((app::ExeDir() / diag::CaptureDir() / pname).string().c_str(), "w")) {
                for (uint32_t vtx = 0; vtx < a.vertex_count; vtx++) {
                    float in[16][4] = {}, out[16][4] = {};
                    for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) ReadVertexRegister(a, r, vtx, in[r]);
                    std::vector<int> rd;
                    EvalVertexProgram(s.vs->program, a.regs, in, s.vsc, out, rd);
                    std::fprintf(pf, "%u %.6f %.6f %.6f  %.4f %.4f %.4f %.6f\n", vtx, double(in[0][0]), double(in[0][1]), double(in[0][2]),
                                 double(out[0][0]), double(out[0][1]), double(out[0][2]), double(out[0][3]));
                }
                std::fclose(pf);
                LOGI("pos-dump: count %u, %u vertices, present %llu", a.index_count, a.vertex_count, (unsigned long long)presents_);
            }
        }
    }
    // Optional deeper diagnostics for individual zero-based draw prefixes. The
    // ordinary step log only samples four vertices and omits shader source.
    if (const char* details = XBE_GETENV("XBE_VK_STEP_DETAIL_DRAWS"); stepFrame && stepIndex_ && details && *details) {
        const uint32_t current = stepIndex_ - 1;
        bool selected = false;
        for (const char* p = details; *p;) {
            char* end = nullptr;
            unsigned long value = std::strtoul(p, &end, 10);
            if (end == p) break;
            if (value == current) { selected = true; break; }
            if (*end != ',') break;
            p = end + 1;
        }
        if (selected) {
            LOGI("vk-step-draw index=%u prim=%u count=%u verts=%u vs=%08X ps=%08X rt=%08X zs=%08X blend=%u/%u/%u/%u cw=%u",
                 current, prim, a.index_count, a.vertex_count, s.vs_handle, s.ps ? s.ps->handle : 0u,
                 s.rt.data, s.zs.data, SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend),
                 SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp), SimpleState(s, kMColorWriteEnable));
            for (int i = 0; i < 4; i++) {
                if (!stages.hasDesc[i]) continue;
                const TextureDesc& d = stages.desc[i];
                const uint32_t rawSize = TotalSize(d);
                const uint64_t rawHash = Fnv1a64(kernel::HostPtr(d.data), rawSize);
                LOGI("vk-step-tex index=%u stage=%d data=%08X fmt=%02X w=%u h=%u levels=%u pitch=%u linear=%u rt=%u rawbytes=%u rawhash=%016llX",
                     current, i, d.data, d.format, d.width, d.height, d.levels, d.pitch,
                     unsigned(d.linear), unsigned(stages.rt[i]), rawSize, (unsigned long long)rawHash);
            }
            LOGI("vk-step-detail: draw %u vs_program %u ps_program %u vs_hash %llX ps_hash %llX fog %u mode %u fogp (%g,%g,%g,%g) fogcolor (%g,%g,%g,%g)",
                 current, unsigned(sh.prog), pk.programmable, (unsigned long long)sh.vh, (unsigned long long)sh.ph,
                 s.rs[kRsFogEnable], s.rs[kRsFogTableMode], double(c.fog[0]), double(c.fog[1]), double(c.fog[2]), double(c.fog[3]),
                 double(c.fog_color[0]), double(c.fog_color[1]), double(c.fog_color[2]), double(c.fog_color[3]));
            LOGI("vk-step-detail: draw %u depth zen %u zfunc %X zwrite %u solidoffset %u depthoffset %g slopescale %g zscale %g -> zbias %d zslope %g topology %u cull %X",
                 current, s.rs[kRsZEnable], SimpleState(s, kMZFunc), SimpleState(s, kMZWriteEnable), SimpleState(s, kMSolidOffsetEnable),
                 double(BitsF(SimpleState(s, kMDepthOffset))), double(BitsF(SimpleState(s, kMSlopeScale))), double(s.zscale),
                 k.zbias, double(k.zslope), unsigned(a.topology), s.rs[kRsCullMode]);
            LOGI("vk-step-detail: draw %u stencil en %u func %X ref %u mask %X wmask %X fail %X zfail %X pass %X alphatest %u func %X ref %u",
                 current, unsigned(k.sten), k.sfunc, k.sref, k.smask, k.swmask, k.sfail, k.szfail, k.spass,
                 SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef));
            if (sh.prog && s.vs) {  // input position and vertex-program output position per vertex
                char pname[80]; std::snprintf(pname, sizeof(pname), "step_draw_%05u_pos.txt", current);
                if (FILE* pf = std::fopen((std::filesystem::path(diag::CaptureDir()) / pname).string().c_str(), "w")) {
                    for (uint32_t vtx = 0; vtx < a.vertex_count; vtx++) {
                        float in[16][4] = {}, out[16][4] = {};
                        for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) ReadVertexRegister(a, r, vtx, in[r]);
                        std::vector<int> rd;
                        EvalVertexProgram(s.vs->program, a.regs, in, s.vsc, out, rd);
                        std::fprintf(pf, "%u %.6f %.6f %.6f  %.4f %.4f %.4f %.6f\n", vtx, double(in[0][0]), double(in[0][1]), double(in[0][2]),
                                     double(out[0][0]), double(out[0][1]), double(out[0][2]), double(out[0][3]));
                    }
                    std::fclose(pf);
                }
            }
            auto vs = sh.prog ? VertexProgramHlsl(s.vs->program, a.regs, a.decode) : FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
            auto ps = PixelHlsl(pk);
            for (const auto& [stage, source] : {std::pair{"vs", &vs}, std::pair{"ps", &ps}}) {
                char name[80]; std::snprintf(name, sizeof(name), "step_draw_%05u_%s.hlsl", current, stage);
                auto file = std::filesystem::path(diag::CaptureDir()) / name;
                std::ofstream out(file); if (out) out << *source;
                LOGI("vk-step-detail: draw %u %s HLSL %zu bytes written %u: %s", current, stage, source->size(), unsigned(bool(out)), file.string().c_str());
            }
            for (int i = 0; i < 4; i++) {
                const auto& t = s.tss[size_t(i)];
                LOGI("vk-step-detail: draw %u stage %d colorop %u args %u/%u/%u alphaop %u args %u/%u/%u result %u kind %u rect %u",
                     current, i, t[kTssColorOp], t[kTssColorArg0], t[kTssColorArg1], t[kTssColorArg2],
                     t[kTssAlphaOp], t[kTssAlphaArg0], t[kTssAlphaArg1], t[kTssAlphaArg2], t[kTssResultArg], stages.info[i].kind, stages.info[i].rect);
                if (!stages.hasDesc[i] || stages.rt[i]) continue;
                const TextureDesc& d = stages.desc[i]; const FormatInfo& fi = Format(d.format);
                if (fi.compressed || fi.depth || fi.host != Host::BGRA8 || d.depth != 1 || d.cube) continue;
                StagePalette pal; ReadStagePalette(s, i, d, pal);
                std::vector<uint8_t> px; uint32_t pitch = 0;
                DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), pal.va ? pal.colours : nullptr, px, pitch);
                char name[80]; std::snprintf(name, sizeof(name), "step_draw_%05u_tex%d.bgra", current, i);
                auto file = std::filesystem::path(diag::CaptureDir()) / name;
                std::ofstream out(file, std::ios::binary); if (out) out.write(reinterpret_cast<const char*>(px.data()), std::streamsize(px.size()));
                const uint32_t rawSize = TotalSize(d);
                std::snprintf(name, sizeof(name), "step_draw_%05u_tex%d.raw", current, i);
                auto rawFile = std::filesystem::path(diag::CaptureDir()) / name;
                std::ofstream rawOut(rawFile, std::ios::binary);
                if (rawOut) rawOut.write(static_cast<const char*>(kernel::HostPtr(d.data)), rawSize);
                LOGI("vk-step-detail: draw %u stage %d texture %08X %ux%u levels %u pitch %u linear %u palette %08X decoded pitch %u bytes %zu raw bytes %u written %u: %s",
                     current, i, d.data, d.width, d.height, d.levels, d.pitch, unsigned(d.linear), pal.va, pitch, px.size(), rawSize, unsigned(bool(out && rawOut)), rawFile.string().c_str());
            }
        }
    }
    if (stepFrame && stepIndex_ == 1) {
        const auto& t = s.tss[0];
        LOGI("vk-step-state: vs_program %u ps_program %u vs_hash %llX ps_hash %llX fixed_light %08X types %08X tex0_key %08X fog %u mode %u range %u shade %u specular %u",
             unsigned(sh.prog), pk.programmable, (unsigned long long)sh.vh, (unsigned long long)sh.ph, sh.fk.light, sh.fk.types, sh.fk.tex[0],
             s.rs[kRsFogEnable], s.rs[kRsFogTableMode], s.rs[kRsRangeFogEnable], SimpleState(s, kMShadeMode), s.rs[kRsSpecularEnable]);
        LOGI("vk-step-state: stage0 coord %08X transform %08X address %u/%u/%u filter %u/%u/%u border %08X clamp_override %u | pixel proj %08X flat %u two_sided %u",
             t[kTssTexCoordIndex], t[kTssTextureTransformFlags], t[kTssAddressU], t[kTssAddressV], t[kTssAddressW],
             t[kTssMagFilter], t[kTssMinFilter], t[kTssMipFilter], t[kTssBorderColor], unsigned(UnitTexcoordsOf(a)), pk.proj, pk.flat, pk.two_sided);
        for (int i = 0; i < 4; i++)
            LOGI("vk-step-state: pixel stage %d colorop %u alphaop %u texkind %u rect %u", i, pk.ff[i][0], pk.ff[i][4], pk.tex[i].kind, pk.tex[i].rect);
        for (int r : {3, 9}) if ((a.regs >> r) & 1) {
            float lo[4] = {INFINITY, INFINITY, INFINITY, INFINITY};
            float hi[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            for (uint32_t v = 0; v < a.vertex_count; v++) {
                float x[4]; ReadVertexRegister(a, r, v, x);
                for (int j = 0; j < 4; j++) { lo[j] = std::min(lo[j], x[j]); hi[j] = std::max(hi[j], x[j]); }
            }
            LOGI("vk-step-state: v%d range (%g,%g,%g,%g)..(%g,%g,%g,%g) over %u vertices", r,
                 double(lo[0]), double(lo[1]), double(lo[2]), double(lo[3]), double(hi[0]), double(hi[1]), double(hi[2]), double(hi[3]), a.vertex_count);
        }
        if (stages.hasDesc[0] && !stages.rt[0]) {
            const TextureDesc& d = stages.desc[0]; const FormatInfo& fi = Format(d.format);
            if (!fi.compressed && !fi.depth && fi.host == Host::BGRA8 && d.depth == 1 && !d.cube) {
                StagePalette pal; ReadStagePalette(s, 0, d, pal);
                std::vector<uint8_t> px; uint32_t pitch = 0;
                DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), pal.va ? pal.colours : nullptr, px, pitch);
                auto file = std::filesystem::path(diag::CaptureDir()) / "step_draw_00000_tex0.bgra";
                std::ofstream out(file, std::ios::binary); if (out) out.write(reinterpret_cast<const char*>(px.data()), std::streamsize(px.size()));
                LOGI("vk-step-state: decoded texture0 %08X %ux%u BGRA pitch %u bytes %zu written %u: %s",
                     d.data, d.width, d.height, pitch, px.size(), unsigned(bool(out)), file.string().c_str());
            }
        }
    }
    if (const char* fontAddr = XBE_GETENV("XBE_FONT_Z0")) {
        uint32_t want = uint32_t(std::strtoul(fontAddr, nullptr, 16));
        if (!sh.prog && stages.hasDesc[0] && stages.desc[0].data == want) {
            c.wvp[2] = c.wvp[6] = c.wvp[10] = c.wvp[14] = 0;
        }
    }
    // Field-surface detector (log-only): the 2026-11-02 proof turf blob has a
    // content hash that survives per-boot address changes, so any draw bound to
    // that texture is the field surface wherever it is submitted. The stadium
    // board texture (1611e4ec...) shares the format and dimensions but not the
    // hash. Its stage-0 palette and first colours are logged with the draw.
    // Off by default: XBE_TRACE_FIELD_MESH=1 logs the field-family draws and the ground material.
    static const bool traceField = XBE_GETENV("XBE_TRACE_FIELD_MESH") != nullptr;
    static const bool traceFieldTex = XBE_GETENV("XBE_TRACE_FIELD_TEX") != nullptr;
    bool fieldTex = false;
    if ((traceField || traceFieldTex) && stages.hasDesc[0] && stages.desc[0].format == 0x0B &&
        stages.desc[0].width == 64 && stages.desc[0].height == 64) {
        const uint64_t th = gpu::Hash(kernel::HostPtr(stages.desc[0].data), 4096);
        fieldTex = th == 0xb14d7b5ac7c9e777ull;
        if (traceFieldTex) {
            static std::vector<uint32_t> seen;
            bool first = std::find(seen.begin(), seen.end(), stages.desc[0].data) == seen.end();
            if (first) {
                seen.push_back(stages.desc[0].data);
                LOGI("p8-64 draw tex=%08X hash=%016llX%s", stages.desc[0].data,
                     (unsigned long long)th, fieldTex ? " FIELD" : "");
            }
        }
    }
    if (a.index_count == 192) { last192Draw = thisDraw; last192Present = presents_; }
    // Field-mesh palette trace: also on the proof turf texture, and on the known
    // field-family index counts (proof 1464, kickoff 1242, play-window 828/716).
    // index counts of the field/board family (the proof's field was 1464 verts
    // / 2196 indices; the far field is 1808 verts / 2712 indices; boards
    // 716/1074 and 828/1242):
    if (traceField) if (fieldTex || a.index_count == 2196 || a.index_count == 2712 || a.index_count == 1242 ||
        a.index_count == 1074 || a.index_count == 3526 || a.index_count == 2158 ||
        a.index_count == 1222 || a.index_count == 934 || a.index_count == 192 ||
        (stages.hasDesc[0] && stages.desc[0].data == 0x8A30E300u) ||
        (a.index_count == 4 && s.vs_handle == 0xB0164901u)) {
        StagePalette fieldPal;
        if (stages.hasDesc[0]) ReadStagePalette(s, 0, stages.desc[0], fieldPal);
        // Full active render state at the field draws, for the normal vs
        // keep-gate A/B: fog (deferred block), combiner stages, texture factor,
        // colour write, z/cull, viewport depth, draw index relative to the 192
        // far-LOD patch, and sample vertex colours across the strip. Logged on
        // any change and as a heartbeat so a steady mode-4 frame is covered.
        {
            static uint64_t stKey = ~0ull, stN = 0;
            ++stN;
            uint64_t k2 = 0;
            auto mx = [&k2](uint64_t v) { k2 = k2 * 1000003ull ^ v; };
            for (int r : {kRsFogEnable, kRsFogTableMode, kRsFogStart, kRsFogEnd, kRsFogDensity,
                          kRsRangeFogEnable, kRsFogColor, kRsTextureFactor, kRsZEnable, kRsCullMode})
                mx(s.rs[size_t(r)]);
            mx(SimpleState(s, kMAlphaTestEnable)); mx(SimpleState(s, kMAlphaFunc)); mx(SimpleState(s, kMAlphaRef));
            mx(SimpleState(s, kMBlendEnable)); mx(SimpleState(s, kMSrcBlend));
            mx(SimpleState(s, kMDestBlend)); mx(SimpleState(s, kMBlendOp));
            mx(SimpleState(s, kMZFunc)); mx(SimpleState(s, kMZWriteEnable)); mx(SimpleState(s, kMColorWriteEnable));
            for (int i = 0; i < 4; i++)
                for (int t : {kTssColorOp, kTssColorArg0, kTssColorArg1, kTssColorArg2,
                              kTssAlphaOp, kTssAlphaArg0, kTssAlphaArg1, kTssAlphaArg2, kTssResultArg})
                    mx(s.tss[size_t(i)][size_t(t)]);
            uint32_t vz0, vz1;
            std::memcpy(&vz0, &s.viewport.min_z, 4);
            std::memcpy(&vz1, &s.viewport.max_z, 4);
            mx(vz0); mx(vz1);
            for (int i = 0; i < 16; i++)
                for (int j = 0; j < 4; j++) mx(uint64_t(int64_t(s.psc[size_t(i)][size_t(j)] * 1000.0f)));
            mx(s.light_enable);
            for (int i = 0; i < 17; i++) mx(uint64_t(int64_t(s.material[size_t(i)] * 1000.0f)));
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 26; j++) mx(s.lights[size_t(i)][size_t(j)]);
            if (k2 != stKey || stN % 600 == 0) {
                stKey = k2;
                float fs, fe, fd;
                std::memcpy(&fs, &s.rs[kRsFogStart], 4);
                std::memcpy(&fe, &s.rs[kRsFogEnd], 4);
                std::memcpy(&fd, &s.rs[kRsFogDensity], 4);
                LOGI("field-state n=%llu draw=%u/%llu d192=%d fog=%u/%u range=%u start=%.2f end=%.2f dens=%.4g fogc=%08X tf=%08X atest=%u/%u/%u blend=%u/%u/%u/%u z=%u/%u/%u cull=%u cw=%u vpz=%.4f..%.4f zs=%.0f vs=%08X ps=%08X tex0=%08X",
                     (unsigned long long)stN, thisDraw, (unsigned long long)presents_, d192,
                     s.rs[kRsFogEnable], s.rs[kRsFogTableMode], s.rs[kRsRangeFogEnable],
                     double(fs), double(fe), double(fd), s.rs[kRsFogColor], s.rs[kRsTextureFactor],
                     SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef),
                     SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend), SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp),
                     s.rs[kRsZEnable], SimpleState(s, kMZFunc), SimpleState(s, kMZWriteEnable), s.rs[kRsCullMode],
                     SimpleState(s, kMColorWriteEnable),
                     double(s.viewport.min_z), double(s.viewport.max_z), double(s.zscale),
                     s.vs_handle, s.ps ? s.ps->handle : 0u, s.textures[0]);
                LOGI("field-state2 tss0=%u/%u,%u,%u/a%u/%u,%u,%u r%u tss1=%u/%u,%u,%u/a%u/%u,%u,%u r%u tss2=%u/%u,%u,%u/a%u/%u,%u,%u r%u tss3=%u/%u,%u,%u/a%u/%u,%u,%u r%u psc0=(%.3f,%.3f,%.3f,%.3f) psc1=(%.3f,%.3f,%.3f,%.3f) psc2=(%.3f,%.3f,%.3f,%.3f)",
                     s.tss[0][kTssColorOp], s.tss[0][kTssColorArg0], s.tss[0][kTssColorArg1], s.tss[0][kTssColorArg2],
                     s.tss[0][kTssAlphaOp], s.tss[0][kTssAlphaArg0], s.tss[0][kTssAlphaArg1], s.tss[0][kTssAlphaArg2], s.tss[0][kTssResultArg],
                     s.tss[1][kTssColorOp], s.tss[1][kTssColorArg0], s.tss[1][kTssColorArg1], s.tss[1][kTssColorArg2],
                     s.tss[1][kTssAlphaOp], s.tss[1][kTssAlphaArg0], s.tss[1][kTssAlphaArg1], s.tss[1][kTssAlphaArg2], s.tss[1][kTssResultArg],
                     s.tss[2][kTssColorOp], s.tss[2][kTssColorArg0], s.tss[2][kTssColorArg1], s.tss[2][kTssColorArg2],
                     s.tss[2][kTssAlphaOp], s.tss[2][kTssAlphaArg0], s.tss[2][kTssAlphaArg1], s.tss[2][kTssAlphaArg2], s.tss[2][kTssResultArg],
                     s.tss[3][kTssColorOp], s.tss[3][kTssColorArg0], s.tss[3][kTssColorArg1], s.tss[3][kTssColorArg2],
                     s.tss[3][kTssAlphaOp], s.tss[3][kTssAlphaArg0], s.tss[3][kTssAlphaArg1], s.tss[3][kTssAlphaArg2], s.tss[3][kTssResultArg],
                     double(s.psc[0][0]), double(s.psc[0][1]), double(s.psc[0][2]), double(s.psc[0][3]),
                     double(s.psc[1][0]), double(s.psc[1][1]), double(s.psc[1][2]), double(s.psc[1][3]),
                     double(s.psc[2][0]), double(s.psc[2][1]), double(s.psc[2][2]), double(s.psc[2][3]));
                int cr2 = -1;
                for (int r = 0; r < 16; r++)
                    if (((a.regs >> r) & 1) && a.elements[r].format == kDxgiBgra8) { cr2 = r; break; }
                if (cr2 >= 0 && a.vertex_count) {
                    const VertexBuffer& vbc = a.buffers[a.elements[cr2].buffer];
                    const uint32_t samples[5] = {0, a.vertex_count / 4, a.vertex_count / 2,
                                                 3 * a.vertex_count / 4, a.vertex_count - 1};
                    uint32_t cs[5] = {};
                    for (int i = 0; i < 5 && vbc.src; i++)
                        std::memcpy(&cs[i], vbc.src + size_t(samples[i]) * vbc.stride + a.elements[cr2].offset, 4);
                    auto asf = [](uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; };
                LOGI("field-state lights len=%u matD=(%.3f,%.3f,%.3f,%.3f) matA=(%.3f,%.3f,%.3f,%.3f) matE=(%.3f,%.3f,%.3f,%.3f) l0t=%u l0d=(%.3f,%.3f,%.3f) l0p=(%.1f,%.1f,%.1f) l1t=%u l1d=(%.3f,%.3f,%.3f)",
                     s.light_enable,
                     double(s.material[0]), double(s.material[1]), double(s.material[2]), double(s.material[3]),
                     double(s.material[4]), double(s.material[5]), double(s.material[6]), double(s.material[7]),
                     double(s.material[12]), double(s.material[13]), double(s.material[14]), double(s.material[15]),
                     s.lights[0][0],
                     double(asf(s.lights[0][1])), double(asf(s.lights[0][2])), double(asf(s.lights[0][3])),
                     double(asf(s.lights[0][13])), double(asf(s.lights[0][14])), double(asf(s.lights[0][15])),
                     s.lights[1][0],
                     double(asf(s.lights[1][1])), double(asf(s.lights[1][2])), double(asf(s.lights[1][3])));
                LOGI("field-state vcols v%u=%08X v%u=%08X v%u=%08X v%u=%08X v%u=%08X",
                         samples[0], cs[0], samples[1], cs[1], samples[2], cs[2], samples[3], cs[3], samples[4], cs[4]);
                }
            }
        }
        static uint64_t fieldN = 0;
        static uint32_t fieldKey = 0;
        const uint32_t tex = stages.hasDesc[0] ? stages.desc[0].data : 0;
        const uint32_t key = tex ^ fieldPal.va ^ a.index_count ^ (fieldTex ? 0x80000000u : 0u);
        if (fieldN < 40 || key != fieldKey) {
            ++fieldN;
            fieldKey = key;
            LOGI("field-mesh draw count=%u verts=%u tex=%08X fmt=%02X pal=%08X c=%08X %08X %08X %08X fieldtex=%d",
                 a.index_count, a.vertex_count, tex,
                 stages.hasDesc[0] ? uint32_t(stages.desc[0].format) : 0u, fieldPal.va,
                 fieldPal.colours[0], fieldPal.colours[1], fieldPal.colours[2], fieldPal.colours[3],
                 fieldTex ? 1 : 0);
            uint32_t cols[4] = {};
            int cr = -1;
            for (int r = 0; r < 16; r++)
                if (((a.regs >> r) & 1) && a.elements[r].format == kDxgiBgra8) { cr = r; break; }
            if (cr >= 0) {
                const VertexBuffer& vbc = a.buffers[a.elements[cr].buffer];
                for (uint32_t vtx = 0; vtx < 4 && vtx < a.vertex_count && vbc.src; vtx++)
                    std::memcpy(&cols[vtx], vbc.src + size_t(vtx) * vbc.stride + a.elements[cr].offset, 4);
            }
            float p0[4] = {}, p1[4] = {};
            if (a.vertex_count && a.buffers[a.elements[0].buffer].src) {
                ReadVertexRegister(a, 0, 0, p0);
                ReadVertexRegister(a, 0, std::min(1u, a.vertex_count - 1u), p1);
            }
            LOGI("field-mesh state fog=%u/%u fogc=%08X cr=%d col=%08X %08X %08X %08X pos0=%.2f,%.2f,%.2f pos1=%.2f,%.2f,%.2f atest=%u/%u/%u blend=%u %u/%u op%u z=%u/%u/%u cull=%u",
                 s.rs[kRsFogEnable], s.rs[kRsFogTableMode], s.rs[kRsFogColor],
                 cr, cols[0], cols[1], cols[2], cols[3],
                 double(p0[0]), double(p0[1]), double(p0[2]), double(p1[0]), double(p1[1]), double(p1[2]),
                 SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef),
                 SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend), SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp),
                 s.rs[kRsZEnable], SimpleState(s, kMZFunc), SimpleState(s, kMZWriteEnable), s.rs[kRsCullMode]);
            {
                static uint64_t lastKey2 = ~0ull;
                uint64_t k = 0;
                for (int r : {96, 97, 98, 173, 174, 175, 176, 187, 188, 189, 190})
                    for (int j = 0; j < 4; j++) k = k * 1000003ull ^ (uint64_t)(int64_t)(s.vsc[size_t(r)][j] * 1000.0f);
                if (k != lastKey2) {
                    lastKey2 = k;
                    char kb[400]; int off = 0;
                    for (int r : {96, 97, 98, 99, 173, 174, 187, 188})
                        off += std::snprintf(kb + off, sizeof(kb) - size_t(off), " c%d=(%.2f,%.2f,%.2f,%.2f)", r,
                                             double(s.vsc[size_t(r)][0]), double(s.vsc[size_t(r)][1]),
                                             double(s.vsc[size_t(r)][2]), double(s.vsc[size_t(r)][3]));
                    LOGI("field-mesh consts changed%s", kb);
                }
            }
            {
                static const bool kh = XBE_GETENV("XBE_TRACE_FIELDGATE") != nullptr;
                if (kh) {
                    auto fnv = [](const uint8_t* p, size_t n) {
                        uint32_t h = 2166136261u;
                        for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u;
                        return h;
                    };
                    const uint32_t vk = fnv(reinterpret_cast<const uint8_t*>(&s.vsc[0][0]), 192 * 16);
                    const uint8_t* ib = indices;
                    const uint32_t ik = (ib && count) ? fnv(ib, size_t(count) * 2u) : 0;
                    LOGI("field-mesh khash=%04x ihash=%04x count=%u prim=%u", vk & 0xFFFF, ik & 0xFFFF, count, prim);
                }
            }
            if (fieldN <= 4 && a.vertex_count) {
                float wx0 = 1e30f, wy0 = 1e30f, wz0 = 1e30f, wx1 = -1e30f, wy1 = -1e30f, wz1 = -1e30f;
                float cx0 = 1e30f, cy0 = 1e30f, cz0 = 1e30f, cx1 = -1e30f, cy1 = -1e30f, cz1 = -1e30f;
                float o0[4] = {};
                static FILE* vertFile = nullptr;
                static bool vertDone = false;
                const char* vertPath = XBE_GETENV("XBE_VK_DUMP_FIELD_VERTS");
                const bool wantVerts = !vertDone && vertPath && a.index_count == 3526;
                for (uint32_t vtx = 0; vtx < a.vertex_count; vtx++) {
                    float in[16][4] = {}, out[16][4] = {};
                    for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) ReadVertexRegister(a, r, vtx, in[r]);
                    wx0 = std::min(wx0, in[0][0]); wy0 = std::min(wy0, in[0][1]); wz0 = std::min(wz0, in[0][2]);
                    wx1 = std::max(wx1, in[0][0]); wy1 = std::max(wy1, in[0][1]); wz1 = std::max(wz1, in[0][2]);
                    if (s.vs) {
                        std::vector<int> rd;
                        EvalVertexProgram(s.vs->program, a.regs, in, s.vsc, out, rd);
                        const float w = out[0][3] != 0 ? out[0][3] : 1;
                        cx0 = std::min(cx0, out[0][0] / w); cy0 = std::min(cy0, out[0][1] / w); cz0 = std::min(cz0, out[0][2] / w);
                        cx1 = std::max(cx1, out[0][0] / w); cy1 = std::max(cy1, out[0][1] / w); cz1 = std::max(cz1, out[0][2] / w);
                        if (wantVerts) {
                            if (!vertFile) vertFile = std::fopen(vertPath, "w");
                            if (vertFile) {
                                const float sx = out[0][0] * float(size.w) / c.surf[0];
                                const float sy = out[0][1] * float(size.h) / c.surf[1];
                                std::fprintf(vertFile, "%u %.4f %.4f %.4f %.4f\n", vtx,
                                             double(sx), double(sy), double(out[0][2]), double(out[0][3]));
                            }
                        }
                        if (vtx == 0) std::memcpy(o0, out[9], sizeof(o0));
                    }
                    if (wantVerts && vertFile && vtx + 1 == a.vertex_count) {
                        std::fclose(vertFile);
                        vertFile = nullptr;
                        vertDone = true;
                    }
                }
                LOGI("field-mesh bbox world (%.1f,%.1f,%.1f)-(%.1f,%.1f,%.1f) clip (%.2f,%.2f,%.2f)-(%.2f,%.2f,%.2f) oD0=%.3f,%.3f,%.3f,%.3f vs=%08X over %u verts",
                     double(wx0), double(wy0), double(wz0), double(wx1), double(wy1), double(wz1),
                     double(cx0), double(cy0), double(cz0), double(cx1), double(cy1), double(cz1),
                     double(o0[0]), double(o0[1]), double(o0[2]), double(o0[3]), s.vs_handle, a.vertex_count);
                std::string cr2;
                {
                    std::vector<int> rd;
                    float in0[16][4] = {}, out0[16][4] = {};
                    for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) ReadVertexRegister(a, r, 0, in0[r]);
                    if (s.vs) EvalVertexProgram(s.vs->program, a.regs, in0, s.vsc, out0, rd);
                    for (size_t i = 0; i < rd.size() && i < 12; i++) {
                        int r = rd[i];
                        char cb[96];
                        std::snprintf(cb, sizeof(cb), " c%d=(%.3f,%.3f,%.3f,%.3f)", r,
                                      double(s.vsc[size_t(r)][0]), double(s.vsc[size_t(r)][1]),
                                      double(s.vsc[size_t(r)][2]), double(s.vsc[size_t(r)][3]));
                        cr2 += cb;
                    }
                }
                LOGI("field-mesh consts%s", cr2.c_str());
            }
        }
    }
    // Ground-draw material/light trace (log-only): the in-play ground is the
    // 192-index plane whose white noise texture is modulated by the fixed-
    // function material/lighting; log those colours on change to see whether
    // the white field comes from the material/light or the texture.
    if (traceField && a.index_count == 192) {
        auto fl = [](uint32_t u) { float v; std::memcpy(&v, &u, 4); return v; };
        const uint32_t tex = stages.hasDesc[0] ? stages.desc[0].data : 0;
        const uint32_t key = tex ^ (uint32_t)std::lround(s.material[0] * 255) ^ ((uint32_t)s.light_enable << 24);
        static uint64_t gN = 0; static uint32_t gKey = 0;
        if (gN < 40 || key != gKey) {
            ++gN; gKey = key;
            LOGE("ground mat tex=%08X D=%.3f,%.3f,%.3f,%.3f A=%.3f,%.3f,%.3f,%.3f en=%02X l0=%.3f,%.3f,%.3f,%.3f",
                 tex, s.material[0], s.material[1], s.material[2], s.material[3],
                 s.material[4], s.material[5], s.material[6], s.material[7], s.light_enable,
                 fl(s.lights[0][1]), fl(s.lights[0][2]), fl(s.lights[0][3]), fl(s.lights[0][4]));
        }
    }
    if (gpu::PeekGateShot() && stepTarget_ == UINT64_MAX) {
        static const uint64_t gateDelay = [] {
            const char* v = XBE_GETENV("XBE_VK_GATE_DELAY");
            return v ? std::strtoull(v, nullptr, 0) : 0ull;
        }();
        stepTarget_ = presents_ + gateDelay;
    }
    static const bool debugDraw = XBE_GETENV("XBE_VK_DEBUG_DRAW") != nullptr;
    static const char* debugPresent = XBE_GETENV("XBE_VK_DEBUG_PRESENT");
    // XBE_VK_CAPTURE_FROM also gates XBE_VK_DEBUG_DRAW, so a late scene can be logged at full speed until then.
    static const uint64_t debugFrom = [] { const char* v = XBE_GETENV("XBE_VK_CAPTURE_FROM"); return v ? uint64_t(std::strtoull(v, nullptr, 10)) : 0ull; }();
    if ((debugDraw && presents_ >= debugFrom && presents_ % 60 == 0) || presents_ == stepTarget_ ||
        (debugPresent && *debugPresent && presents_ == std::strtoull(debugPresent, nullptr, 0)))
        LogDraw(s, prim, count, a, sh, stages, c, size);
    // Diagnostic: log every draw with at least N vertices (large meshes; field,
    // stands) to test per-frame submission. Log-only, off by default.
    static const char* minVerts = XBE_GETENV("XBE_VK_TRACE_DRAW_MINVERTS");
    static const char* minVertsPresent = XBE_GETENV("XBE_VK_TRACE_MIN_PRESENT");
    static uint32_t minVertsHits = 0;
    if (minVerts && *minVerts && minVertsHits < 3000 &&
        presents_ >= (minVertsPresent ? std::strtoull(minVertsPresent, nullptr, 0) : 0) &&
        a.vertex_count >= uint32_t(std::strtoul(minVerts, nullptr, 0))) {
        ++minVertsHits;
        LOGI("vk-draw: MINVERTS hit %u present %llu prim %u count %u verts %u idx %u",
             minVertsHits, (unsigned long long)presents_, prim, count,
             a.vertex_count, a.index_count);
        LogDraw(s, prim, count, a, sh, stages, c, size);
    }
    // Diagnostic: log every draw with a given index count (e.g. the proof field
    // mesh, 1464 indices) to test per-frame submission. Log-only, off by default.
    static const char* traceCount = XBE_GETENV("XBE_VK_TRACE_DRAW_COUNT");
    static uint32_t traceCountHits = 0;
    // XBE_VK_TRACE_DRAW_COUNT accepts a comma-separated list of index counts
    // Per draw: a match before XBE_VK_TRACE_MIN_PRESENT must not carry over to a later draw.
    bool traceCountHit = false;
    if (traceCount && *traceCount) {
        const char* p = traceCount;
        while (*p) {
            char* end = nullptr;
            const unsigned long want = std::strtoul(p, &end, 0);
            if (end == p) break;
            if (a.index_count == uint32_t(want)) traceCountHit = true;
            p = (*end == ',') ? end + 1 : end;
        }
    }
    if (traceCountHit && traceCountHits < 200000 &&
        presents_ >= (minVertsPresent ? std::strtoull(minVertsPresent, nullptr, 0) : 0)) {
        ++traceCountHits;
        LOGI("vk-draw: TRACECOUNT hit %u present %llu prim %u count %u verts %u idx %u src=%s",
             traceCountHits, (unsigned long long)presents_, prim, count,
             a.vertex_count, a.index_count, ::hle::rec::SourceTag());
        LogDraw(s, prim, count, a, sh, stages, c, size);
    }
    if (const char* fd = XBE_GETENV("XBE_TRACE_FONT_DRAW")) {
        uint32_t want = uint32_t(std::strtoul(fd, nullptr, 16));
        static int shown = 0;
        if (shown < 1 && presents_ > 5000 && stages.hasDesc[0] && stages.desc[0].data == want) {
            shown++;
            LogDraw(s, prim, count, a, sh, stages, c, size);
        }
    }
    if (const char* fontAddr = XBE_GETENV("XBE_TRACE_FONT")) {
        uint32_t want = uint32_t(std::strtoul(fontAddr, nullptr, 16));
        if (stages.hasDesc[0] && stages.desc[0].data == want)
            LOGI("font-draw prim %u count %u vt %u rt %08X | colorop %u args %u/%u/%u alphaop %u args %u/%u/%u result %u | test %u func %u ref %u | blend %u src %u dst %u op %u | zen %u zfunc %u zwrite %u",
                 prim, count, a.vertex_count, s.rt.data,
                 s.tss[0][kTssColorOp], s.tss[0][kTssColorArg0], s.tss[0][kTssColorArg1], s.tss[0][kTssColorArg2],
                 s.tss[0][kTssAlphaOp], s.tss[0][kTssAlphaArg0], s.tss[0][kTssAlphaArg1], s.tss[0][kTssAlphaArg2],
                 s.tss[0][kTssResultArg], SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef),
                 SimpleState(s, kMBlendEnable), SimpleState(s, kMSrcBlend), SimpleState(s, kMDestBlend), SimpleState(s, kMBlendOp),
                 s.rs[kRsZEnable], SimpleState(s, kMZFunc), SimpleState(s, kMZWriteEnable));
    }
    Alloc vc, dc;
    bool sameVsc, sameDc;
    EnsureSetRoom();  // before the constants: a flush here restarts the upload ring
    sameVsc = vscValid_ && std::memcmp(vscLast_.data(), s.vsc.data(), sizeof(s.vsc)) == 0;
    if (motion_) {
        // this frame's constants, then the ones the same draw had last frame (or these again: no motion)
        sameVsc = false;
        vc = UploadAlloc(sizeof(s.vsc) * 2, 256);
        if (!vc.cpu) { g_vkPerf.skipped++; return; }
        const uint64_t key = MotionKey(s, prim, start, count);
        auto prev = motionPrev_.find(key);
        std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
        std::memcpy(static_cast<uint8_t*>(vc.cpu) + sizeof(s.vsc), prev != motionPrev_.end() ? prev->second.data() : s.vsc.data(), sizeof(s.vsc));
        motionCur_[key] = s.vsc;
        vscValid_ = false;
        // XBE_VK_TRACE_MOTION=1: per frame, how many vertex program draws found last frame's, and how far their first
        // vertex moved (in console pixels, evaluated on the CPU)
        static const bool traceMotion = XBE_GETENV("XBE_VK_TRACE_MOTION") != nullptr;
        if (traceMotion && sh.prog && a.vertex_count) {
            motionStat_[0]++;
            if (prev != motionPrev_.end()) {
                motionStat_[1]++;
                float in[16][4] = {}, o0[16][4] = {}, o1[16][4] = {}; std::vector<int> rd;
                for (int r = 0; r < 16; r++) if ((a.regs >> r) & 1) ReadVertexRegister(a, r, 0, in[r]);
                EvalVertexProgram(s.vs->program, a.regs, in, s.vsc, o0, rd);
                EvalVertexProgram(s.vs->program, a.regs, in, prev->second, o1, rd);
                float dx = o0[0][0] - o1[0][0], dy = o0[0][1] - o1[0][1], d = std::sqrt(dx * dx + dy * dy);
                if (d > 0.01f) motionStat_[2]++;
                if (d > 50) motionStat_[3]++;
                motionMax_ = std::max(motionMax_, d); motionSum_ += d;
            }
        }
    } else if (sameVsc) vc = vscAlloc_;
    else {
        vc = UploadAlloc(sizeof(s.vsc), 256);
        if (!vc.cpu) { g_vkPerf.skipped++; return; }
        std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
        std::memcpy(vscLast_.data(), s.vsc.data(), sizeof(s.vsc));
        vscAlloc_ = vc; vscValid_ = true;
    }
    // the frame's jitter, in clip space of the whole target, for depth-tested draws only: a full screen pass that
    // copies or filters an already jittered frame would move it a second time
    if (taau_ && boundRt_ && boundRt_->mv.Valid() && k.zen) {
        const auto j = Jitter(presents_);
        boundRt_->jit = j;  // what Upscale compensates: the frame shown can be one drawn a present earlier
        c.jitter[0] = 2 * j[0] / float(boundRt_->w); c.jitter[1] = -2 * j[1] / float(boundRt_->h);
    } else c.jitter[0] = c.jitter[1] = 0;
    sameDc = dcValid_ && std::memcmp(&dcLast_, &c, sizeof(c)) == 0;
    if (sameDc) dc = dcAlloc_;
    else {
        dc = UploadAlloc(sizeof(DrawConstants), 256);
        if (!dc.cpu) { g_vkPerf.skipped++; return; }
        std::memcpy(dc.cpu, &c, sizeof(c));
        dcLast_ = c; dcAlloc_ = dc; dcValid_ = true;
    }
    float bf[4]; ColorF(SimpleState(s, kMBlendColor), bf);
    std::array<VkSampler, 4> samplers; bool clampCoords = UnitTexcoordsOf(a);
    for (int i = 0; i < 4; i++) samplers[i] = StageSamplerFor(s, i, stages, clampCoords);
    VkDescriptorSet set;
    // Nothing the set describes changed, so the previous one still describes it.
    bool same = setValid_ && sameVsc && sameDc && samplers == samplerLast_;
    for (int i = 0; same && i < 4; i++) same = stages.view[i] == viewLast_[i];
    if (same) set = setLast_;
    else {
        set = AllocDrawSet(vc.buffer, vc.off, dc.buffer, dc.off, stages, samplers);
        for (int i = 0; i < 4; i++) viewLast_[i] = stages.view[i];
        samplerLast_ = samplers; setLast_ = set; setValid_ = set != VK_NULL_HANDLE;
    }
    if (!set) { g_vkPerf.skipped++; g_vkPerf.nopipeline++; g_vkPerf.nopipeSet++; LOG_FIRST(16, "vulkan: draw skipped, no descriptor set: rt %08X present %llu", s.rt.data, (unsigned long long)presents_); return; }
    VkFramebuffer fb; BeginTargetPass(boundRt_, boundDs_, fb);
    if (pso != boundPipeline_) { vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pso); boundPipeline_ = pso; }
    if (set != boundSet_) { vkCmdBindDescriptorSets(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &set, 0, nullptr); boundSet_ = set; }
    if (std::memcmp(boundBlend_, bf, sizeof(bf)) != 0) { vkCmdSetBlendConstants(Cmd(), bf); std::memcpy(boundBlend_, bf, sizeof(bf)); }
    SetViewportScissor(s, size, boundRt_ ? boundRt_->w : boundDs_->w, boundRt_ ? boundRt_->h : boundDs_->h);
    uint32_t visQuery = UINT32_MAX;
    if (visPool_ && SimpleState(s, kMCountEnable)) {
        visQuery = visNext_++ % kVisQueries;
        // XBE_VIS_ASYNC: skip slots a pending report has still to read (the ring is 512 deep, reports wait a frame or two)
        for (uint32_t n = 0; visAsync_ && visBusy_[visQuery] && n < kVisQueries; n++) visQuery = visNext_++ % kVisQueries;
        vkCmdBeginQuery(Cmd(), visPool_, visQuery, 0);
        ++visDraws_;
        visVerts_ += a.vertex_count;
    }
    DrawGeometry(a);
    if (visQuery != UINT32_MAX) {
        vkCmdEndQuery(Cmd(), visPool_, visQuery);
        visCounted_.push_back(visQuery);
        if (visAsync_) {
            visSegSlots_.push_back(visQuery);
            visSlotGen_[visQuery] = segmentGen_;
            visSlotFrame_[visQuery] = int(&Cur() - frames_);
        }
    }
    if (XBE_GETENV("XBE_TRACE_VISIBILITY") && s.vs && s.vs->pretransformed) {
        static uint64_t immediate = 0;
        ++immediate;
        if (immediate <= 8 || immediate % 500 == 0)
            LOGI("visibility Vulkan immediate calls=%llu present=%llu pretransformed=%u regs=%04X prim=%u count=%u",
                 (unsigned long long)immediate, (unsigned long long)presents_, unsigned(a.pretransformed), a.regs, prim, count);
    }
    // the depth and alpha-test state ride along, so a capture can tell an overlay's depth offset (z-fighting) from alpha-test edges
    if (cap_) std::fprintf(cap_, "%04u draw rt %08X ds %08X prim %u count %u vs %08X | z en %u func %X write %u offset %u %g slope %g | alphatest %u func %X ref %u | tex0 %08X\n",
                           capI_++, s.rt.data, boundDs_ ? s.zs.data : 0, prim, count, s.vs_handle,
                           s.rs[kRsZEnable], SimpleState(s, kMZFunc), SimpleState(s, kMZWriteEnable), SimpleState(s, kMSolidOffsetEnable),
                           double(BitsF(SimpleState(s, kMDepthOffset))), double(BitsF(SimpleState(s, kMSlopeScale))),
                           SimpleState(s, kMAlphaTestEnable), SimpleState(s, kMAlphaFunc), SimpleState(s, kMAlphaRef), s.textures[0]);
}
// ---- Clear ----
struct ScaledRectI { int32_t x0, y0, x1, y1; };
ScaledRectI ScaledRectOf(const Target& t, int x0, int y0, int x1, int y1) {
    float gw = float(t.gw) + t.dx * 2; float sc = float(t.w) / gw;
    int32_t rx0 = int32_t((x0 + t.dx) * sc), rx1 = int32_t((x1 + t.dx) * sc);
    if (t.dx != 0) { if (x0 <= 0) rx0 = 0; if (x1 >= int(t.gw)) rx1 = int32_t(t.w); }
    return {std::clamp<int32_t>(rx0, 0, int32_t(t.w)), std::clamp<int32_t>(int32_t(y0 * sc), 0, int32_t(t.h)),
            std::clamp<int32_t>(rx1, 0, int32_t(t.w)), std::clamp<int32_t>(int32_t(y1 * sc), 0, int32_t(t.h))};
}
void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z, uint32_t stencil) {
    VkPerfScope perfClear{g_vkPerf.clear}; g_vkPerf.clears++;
    if (cap_) { CapStep(s.rt); std::fprintf(cap_, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", capI_++, s.rt.data, s.zs.data, flags, color, z); }
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    for (Target* t : {rt, ds}) {
        if (!t) continue;
        std::vector<ScaledRectI> rs;
        if (count && rects) for (uint32_t i = 0; i < count; i++) { int32_t r[4]; std::memcpy(r, rects + size_t(i) * sizeof(r), sizeof(r)); rs.push_back(ScaledRectOf(*t, r[0], r[1], r[2], r[3])); }
        else { const auto& v = s.viewport; rs.push_back(ScaledRectOf(*t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h))); }
        if (!t->depth && LatchCpuWrite(*t)) UploadTarget(*t, s.rt);
        VkFramebuffer fb; BeginTargetPass(t->depth ? nullptr : t, t->depth ? t : nullptr, fb);
        std::vector<VkClearRect> vrs;
        for (auto& r : rs) if (r.x1 > r.x0 && r.y1 > r.y0) { VkClearRect cr{}; cr.rect.offset = {r.x0, r.y0}; cr.rect.extent = {uint32_t(r.x1 - r.x0), uint32_t(r.y1 - r.y0)}; cr.baseArrayLayer = 0; cr.layerCount = 1; vrs.push_back(cr); }
        if (!vrs.empty()) {
            VkClearAttachment a{};
            if (t->depth) {
                if (flags & kClearZ) a.aspectMask |= VK_IMAGE_ASPECT_DEPTH_BIT;
                if (flags & kClearStencil) a.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
                a.clearValue.depthStencil = {HostDepth(std::clamp(z, 0.0f, 1.0f)), stencil & 0xFF};
            } else {
                // kClearTarget (0xF0) is the full ARGB mask; a partial mask clear is done as a
                // full clear here (ClearAttachments has no channel mask) - the full mask is
                // what titles pass, per backend.h.
                float col[4]; ColorF(color, col);
                a.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; std::memcpy(a.clearValue.color.float32, col, sizeof(col));
            }
            vkCmdClearAttachments(Cmd(), 1, &a, uint32_t(vrs.size()), vrs.data());
            if (!t->depth && passMotion_) {  // a cleared pixel has not moved
                VkClearAttachment m{}; m.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; m.colorAttachment = 1;
                vkCmdClearAttachments(Cmd(), 1, &m, uint32_t(vrs.size()), vrs.data());
            }
        }
        t->drawn = true;
    }
}
// ---- pixel images, blits, shrink, read-back ----
ImageRes VulkanBackend::CreatePixelImage(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h) {
    ImageRes tex = CreateImage(w, h, kBgra, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
    if (!tex.Valid()) return tex;
    Transition(tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    Alloc a = UploadAlloc(uint64_t(pitch) * h, 16);
    if (a.cpu) {
        std::memcpy(a.cpu, px.data(), std::min<uint64_t>(px.size(), uint64_t(pitch) * h));
        VkBufferImageCopy region{}; region.bufferOffset = a.off; region.bufferRowLength = pitch / 4;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.layerCount = 1; region.imageExtent = {w, h, 1};
        vkCmdCopyBufferToImage(Cmd(), a.buffer, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
    Transition(tex, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); return tex;
}
void VulkanBackend::UploadTarget(Target& t, const Surface& s) {
    TextureDesc d; if (!Describe(s.header, d) || Format(d.format).depth) return;
    std::vector<uint8_t> px; uint32_t pitch;
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        pitch = t.gw * 4; px.assign(t.read.size(), 0);
        uint32_t guestPitch = GuestPitch(t.gw); const uint8_t* guest = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
        for (uint32_t y = 0; y < t.gh; y++) for (uint32_t x = 0; x < t.gw; x++) {
            const uint8_t* cc = guest + size_t(y) * guestPitch + x * 4; size_t i = (size_t(y) * t.gw + x) * 4;
            if (!std::memcmp(cc, &t.read[i], 4)) continue;
            std::memcpy(&t.read[i], cc, 4); std::memcpy(&px[i], cc, 3); px[i + 3] = 255;
        }
    } else DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, px, pitch);
    ImageRes tex = CreatePixelImage(px, pitch, d.width, d.height);
    if (!tex.Valid()) return;
    float uv[4] = {0, 0, 1, 1};
    if (t.dx != 0) {
        // Guest pixels are the console's width: they land in the widened
        // target's central columns, not stretched across the whole target.
        float sc = float(t.w) / (float(t.gw) + t.dx * 2);
        std::array<float, 4> vp{t.dx * sc, 0, float(t.gw) * sc, float(t.h)};
        PrepareBlitSource(tex, false);
        VkFramebuffer fb; BeginTargetPass(&t, nullptr, fb);
        BlitToImage(kBgra, t.w, t.h, tex, uv, false, true, 1, 1.0f, over, &vp);
        t.drawn = true; boundRt_ = boundDs_ = nullptr;
    } else BlitInto(t, tex, uv, false, true, 1, 1.0f, over);
    DeferDestroyImage(tex);
    t.epoch = DirtyEpoch(t.data); t.sig = MemSig(t.data, t.bytes);
}
void VulkanBackend::PrepareBlitSource(ImageRes& src, bool /*gamma: lut_ is made readable either way*/) {
    // Layout transitions are image barriers: they MUST be recorded outside any render
    // pass. BlitToImage is called from inside the destination pass (its caller has
    // already begun it), so the source transition happens here, before that pass
    // begins. Recording it inside the pass is a validation error and, on RADV, leaves
    // the source in COLOR_ATTACHMENT_OPTIMAL while the shader reads it as
    // SHADER_READ_ONLY - the read then returns stale/DCC-garbage colours. The same
    // holds for the descriptor set BlitToImage allocates inside that pass: its room
    // is made here, where submitting a full segment is still possible.
    EnsureSetRoom();
    Transition(src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    // BlitToImage binds lut_ whether or not gamma is on, and a blit can come before the first present uploads
    // the ramp: a bound image must be in the layout its descriptor names (VUID-vkCmdDraw-None-09600)
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}
void VulkanBackend::BlitToImage(VkFormat rtvFormat, uint32_t w, uint32_t h, ImageRes& src, const float uv[4], bool gamma, bool alpha, uint32_t taps, float mul, bool over, const std::array<float, 4>* viewportRect, bool swap) {
    // Caller has begun the destination render pass and called PrepareBlitSource.
    VkPipeline pipe = EnsureBlitPipeline(rtvFormat, over, false, swap, swap ? 1 : passSamples_, !swap && passMotion_); if (!pipe) return;
    DrawTextures stages; stages.view[0] = src.SampleView(); stages.view[1] = lut_.SampleView();
    std::array<VkSampler, 4> samplers{nullSampler_, nullSampler_, nullSampler_, nullSampler_};
    { VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; si.magFilter = si.minFilter = VK_FILTER_LINEAR; si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; si.maxLod = VK_LOD_CLAMP_NONE; samplers[0] = GetSampler(si);
      si.magFilter = si.minFilter = VK_FILTER_NEAREST; si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; samplers[1] = GetSampler(si); }
    Alloc cb = UploadAlloc(256, 256); if (!cb.cpu) return;
    float cc[8] = {uv[0], uv[1], uv[2], uv[3], gamma ? 1.0f : 0, alpha ? 1.0f : 0, float(taps), mul};
    std::memcpy(cb.cpu, cc, sizeof(cc));
    VkDescriptorSet set = AllocDrawSet(cb.buffer, cb.off, cb.buffer, cb.off, stages, samplers); if (!set) { LOG_FIRST(16, "vulkan: blit dropped, no descriptor set (rtv %d %ux%u present %llu)", int(rtvFormat), w, h, (unsigned long long)presents_); return; }
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &set, 0, nullptr);
    if (viewportRect) {
        VkViewport vp{(*viewportRect)[0], (*viewportRect)[1] + (*viewportRect)[3], (*viewportRect)[2], -(*viewportRect)[3], 0, 1};
        vkCmdSetViewport(Cmd(), 0, 1, &vp); VkRect2D sc{{0, 0}, {w, h}}; vkCmdSetScissor(Cmd(), 0, 1, &sc);
    } else { VkViewport vp{0, float(h), float(w), -float(h), 0, 1}; vkCmdSetViewport(Cmd(), 0, 1, &vp); VkRect2D sc{{0, 0}, {w, h}}; vkCmdSetScissor(Cmd(), 0, 1, &sc); }
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
    InvalidateBinds();
}
void VulkanBackend::BlitInto(Target& dst, ImageRes& src, const float uv[4], bool gamma, bool alpha, uint32_t taps, float mul, bool over) {
    PrepareBlitSource(src, gamma);
    VkFramebuffer fb; BeginTargetPass(&dst, nullptr, fb);
    BlitToImage(kBgra, dst.w, dst.h, src, uv, gamma, alpha, taps, mul, over, nullptr);
    dst.drawn = true; boundRt_ = boundDs_ = nullptr;
}
ImageRes VulkanBackend::ShrinkImage(ImageRes& src, uint32_t w, uint32_t h, uint32_t taps, float mul, ImageRes* reuse) {
    ImageRes down;
    if (reuse && reuse->Valid() && reuse->w == w && reuse->h == h) down = *reuse;
    else { down = CreateImage(w, h, kBgra, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT); if (!down.Valid()) return down; }
    Target tmp; tmp.res = down; tmp.w = down.w; tmp.h = down.h; tmp.gw = w; tmp.gh = h;
    float uv[4] = {0, 0, 1, 1}; BlitInto(tmp, src, uv, false, true, taps, mul, false);
    FlushPass();  // tmp is stack-local and must not remain the current pass target
    down = tmp.res; if (reuse) *reuse = down; return down;
}
void HostReadBarrier(VkCommandBuffer cmd, VkBuffer buf) {
    VkBufferMemoryBarrier b{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf; b.offset = 0; b.size = VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
}
bool VulkanBackend::ReadBackImage(ImageRes& src, uint32_t w, uint32_t h, std::vector<uint8_t>& out, uint32_t bpp) {
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; ci.size = uint64_t(w) * h * bpp; ci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    // D6: every step is checked; a failure returns false with nothing mapped, instead
    // of memcpy'ing from a null map of memory bound through a guessed type 0.
    if (vkCreateBuffer(device_, &ci, nullptr, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(device_, buf, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = mr.size;
    bool coherent = true;
    ai.memoryTypeIndex = FindHostMemory(mr.memoryTypeBits, coherent);
    if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &ai, nullptr, &mem) != VK_SUCCESS) { vkDestroyBuffer(device_, buf, nullptr); return false; }
    if (vkBindBufferMemory(device_, buf, mem, 0) != VK_SUCCESS) { vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); return false; }
    FlushPass();  // Transition may be a no-op; the copy still cannot be in a pass
    Transition(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy region{}; region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.layerCount = 1; region.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(Cmd(), src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buf, 1, &region);
    HostReadBarrier(Cmd(), buf);
    Flush();
    void* p = nullptr;
    if (vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p) { vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); return false; }
    if (!coherent) {  // D6: HOST_VISIBLE-only memory needs an invalidate before the CPU read
        VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
        range.memory = mem; range.offset = 0; range.size = VK_WHOLE_SIZE;
        if (vkInvalidateMappedMemoryRanges(device_, 1, &range) != VK_SUCCESS) { vkUnmapMemory(device_, mem); vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); return false; }
    }
    out.resize(size_t(w) * h * bpp); std::memcpy(out.data(), p, out.size());
    vkUnmapMemory(device_, mem); vkDestroyBuffer(device_, buf, nullptr); vkFreeMemory(device_, mem, nullptr); return true;
}
// the upscaled frame (kHistoryFormat, RGBA half floats) as a 32-bit BMP, as it is shown before the gamma ramp
bool VulkanBackend::SaveShown(ImageRes& img, const std::filesystem::path& file) {
    std::vector<uint8_t> raw;
    if (!ReadBackImage(img, img.w, img.h, raw, 8)) return false;
    auto half = [](uint16_t v) {
        const uint32_t e = (v >> 10) & 31, m = v & 1023;
        const float f = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? 1.0f : std::ldexp(float(m | 1024), int(e) - 25);
        return (v & 0x8000) ? 0.0f : f;
    };
    std::vector<uint8_t> px(size_t(img.w) * img.h * 4);
    for (size_t i = 0; i < px.size() / 4; i++) {
        uint16_t c[4]; std::memcpy(c, &raw[i * 8], 8);
        for (int k = 0; k < 3; k++) px[i * 4 + 2 - k] = uint8_t(std::lround(std::min(half(c[k]), 1.0f) * 255.0f));  // RGBA to BGRA
        px[i * 4 + 3] = 0xFF;
    }
    FILE* f = std::fopen(file.string().c_str(), "wb"); if (!f) return false;
    uint8_t hd[54] = {'B', 'M'}; auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
    put(2, 54 + uint32_t(px.size())); put(10, 54); put(14, 40); put(18, img.w); put(22, uint32_t(-int32_t(img.h))); hd[26] = 1; hd[28] = 32; put(34, uint32_t(px.size()));
    const bool written = std::fwrite(hd, 1, 54, f) == 54 && std::fwrite(px.data(), 1, px.size(), f) == px.size();
    return std::fclose(f) == 0 && written;
}
ImageRes VulkanBackend::PrepareCopySource(Target& t, ImageRes* reuseDown) {
    Resolved(t);
    if (t.dx != 0) {
        // A widened frame target holds more world at the sides; guest memory is
        // still the console's width, so a read-back (Sync, captures) delivers the
        // central guest columns, never the squeezed widened picture.
        ImageRes down;
        if (reuseDown && reuseDown->Valid() && reuseDown->w == t.gw && reuseDown->h == t.gh) down = *reuseDown;
        else {
            down = CreateImage(t.gw, t.gh, kBgra, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
            if (!down.Valid()) return down;
        }
        Target tmp; tmp.res = down; tmp.w = down.w; tmp.h = down.h; tmp.gw = t.gw; tmp.gh = t.gh;
        float wide = float(t.gw) + t.dx * 2;
        float uv[4] = {t.dx / wide, 0, float(t.gw) / wide, 1};
        BlitInto(tmp, t.res, uv, false, true, 1, 1.0f, false);
        FlushPass();  // tmp must not outlive its stack frame as the pass target
        down = tmp.res; if (reuseDown) *reuseDown = down; return down;
    }
    if (t.w != t.gw || t.h != t.gh) return ShrinkImage(t.res, t.gw, t.gh, 1, 1.0f, reuseDown);
    return t.res;
}
// ---- Copy ----
struct GuestRectI { int32_t left, top, right, bottom; };
GuestRectI ReadGuestRect(uint32_t rects, uint32_t i) { uint32_t r = rects + i * 16; return {int32_t(kernel::R32(r)), int32_t(kernel::R32(r + 4)), int32_t(kernel::R32(r + 8)), int32_t(kernel::R32(r + 12))}; }
struct GuestPointI { int32_t x, y; };
GuestPointI ReadGuestPoint(uint32_t points, uint32_t i) { uint32_t p = points + i * 8; return {int32_t(kernel::R32(p)), int32_t(kernel::R32(p + 4))}; }
void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t srcRects, uint32_t dstPoints) {
    VkPerfScope perfCopy{g_vkPerf.copy}; g_vkPerf.copies++;
    Target* srcT = FindTarget(src, false);
    if (!srcT || !srcT->drawn) {
        if (!CopySurfaceMemory(src, dst, count, srcRects, dstPoints)) LOG_FIRST(8, "vulkan: CopyRects %08X to %08X skipped", src.data, dst.data);
        else if (Target* dstT = FindTarget(dst, false)) UploadTarget(*dstT, dst);
        return;
    }
    Target* dstT = EnsureTarget(dst, false);
    if (!dstT || srcT == dstT) return;
    if (cap_) std::fprintf(cap_, "%04u copy %08X to %08X\n", capI_++, src.data, dst.data);
    bool listed = count && srcRects; uint32_t n = listed ? count : 1;
    Resolved(*srcT);
    // Host pixels per guest pixel across the whole (possibly widened) target;
    // a guest x lands at (x + dx) * scale inside a widened frame target.
    float srcScale = float(srcT->w) / (float(srcT->gw) + srcT->dx * 2), dstScale = float(dstT->w) / (float(dstT->gw) + dstT->dx * 2);
    // a multisampled destination takes the copy as a draw: a transfer into res would be lost at its next resolve
    if (srcT->w == dstT->w && srcT->h == dstT->h && !dstT->ms.Valid()) {
        Transition(srcT->res, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL); Transition(dstT->res, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        for (uint32_t i = 0; i < n; i++) {
            VkImageCopy region{};
            region.srcSubresource.aspectMask = region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.srcSubresource.layerCount = region.dstSubresource.layerCount = 1;
            region.extent = {std::min(srcT->w, dstT->w), std::min(srcT->h, dstT->h), 1};
            if (listed) {
                GuestRectI r = ReadGuestRect(srcRects, i);
                region.srcOffset = {int32_t((r.left + srcT->dx) * srcScale), int32_t(uint32_t(r.top) * srcScale), 0};
                region.dstOffset = {int32_t((r.left + dstT->dx) * dstScale), int32_t(uint32_t(r.top) * dstScale), 0};
                if (dstPoints) { GuestPointI p = ReadGuestPoint(dstPoints, i); region.dstOffset = {int32_t((p.x + dstT->dx) * dstScale), int32_t(uint32_t(p.y) * dstScale), 0}; }
                region.extent.width = std::min(uint32_t(std::max<int32_t>(0, r.right - r.left)) * uint32_t(srcScale), srcT->w);
                region.extent.height = std::min(uint32_t(std::max<int32_t>(0, r.bottom - r.top)) * uint32_t(srcScale), srcT->h);
                if (!region.extent.width || !region.extent.height) continue;
                if (region.dstOffset.x < 0 || region.dstOffset.y < 0) continue;
                region.extent.width = std::min(region.extent.width, dstT->w - uint32_t(region.dstOffset.x));
                region.extent.height = std::min(region.extent.height, dstT->h - uint32_t(region.dstOffset.y));
            }
            vkCmdCopyImage(Cmd(), srcT->res.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dstT->res.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }
        Transition(dstT->res, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    } else {
        for (uint32_t i = 0; i < n; i++) {
            float x0 = 0, y0 = 0, x1 = float(std::min(srcT->gw, dstT->gw)), y1 = float(std::min(srcT->gh, dstT->gh)), dx = 0, dy = 0;
            if (listed) { GuestRectI r = ReadGuestRect(srcRects, i); x0 = float(r.left); y0 = float(r.top); x1 = float(r.right); y1 = float(r.bottom); dx = x0; dy = y0; if (dstPoints) { GuestPointI p = ReadGuestPoint(dstPoints, i); dx = float(p.x); dy = float(p.y); } }
            if (x1 <= x0 || y1 <= y0) continue;
            float srcWide = float(srcT->gw) + srcT->dx * 2;
            float uv[4] = {(x0 + srcT->dx) / srcWide, y0 / srcT->gh, (x1 - x0) / srcWide, (y1 - y0) / srcT->gh};
            std::array<float, 4> vp{(dx + dstT->dx) * dstScale, dy * dstScale, (x1 - x0) * dstScale, (y1 - y0) * dstScale};
            PrepareBlitSource(srcT->res, false);
            VkFramebuffer fb; BeginTargetPass(dstT, nullptr, fb);
            BlitToImage(kBgra, dstT->w, dstT->h, srcT->res, uv, false, true, uint32_t(std::ceil(std::max(srcScale / dstScale, 1.0f) - 1e-3f)), 1.0f, false, &vp);
        }
    }
    dstT->drawn = true; boundRt_ = boundDs_ = nullptr;
}
bool VulkanBackend::DepthCopyDraw(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube || d.depth != 1) return false;
    uint32_t gw, gh; SurfaceSize(s.rt, gw, gh);
    auto di = targets_.find(SizedTargetKey(mem::VirtualFromPhysical(s.rt.data), true, gw, gh));
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    Target& dst = di->second; Target& src = si->second;
    Resolved(src);
    VkPipeline pipe = EnsureBlitPipeline(VK_FORMAT_UNDEFINED, false, true, false, PassSamples(nullptr, &dst)); if (!pipe) return false;
    EnsureSetRoom();  // outside the pass and before the set's constants, as in Draw
    Transition(src.res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    DrawTextures stages; stages.view[0] = src.res.SampleView();
    std::array<VkSampler, 4> samplers{nullSampler_, nullSampler_, nullSampler_, nullSampler_};
    Alloc cb = UploadAlloc(256, 256);
    VkDescriptorSet set = cb.cpu ? AllocDrawSet(cb.buffer, cb.off, cb.buffer, cb.off, stages, samplers) : VK_NULL_HANDLE;
    if (!set) { g_vkPerf.skipped++; LOG_FIRST(16, "vulkan: depth copy skipped, no descriptor set: rt %08X present %llu", s.rt.data, (unsigned long long)presents_); return true; }
    VkFramebuffer fb; BeginTargetPass(nullptr, &dst, fb);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &set, 0, nullptr);
    VkViewport vp{0, float(dst.h), float(dst.w), -float(dst.h), 0, 1}; vkCmdSetViewport(Cmd(), 0, 1, &vp);
    VkRect2D sc{{0, 0}, {dst.w, dst.h}}; vkCmdSetScissor(Cmd(), 0, 1, &sc);
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
    InvalidateBinds();
    dst.drawn = true; boundRt_ = boundDs_ = nullptr; return true;
}
// ---- Present ----
void VulkanBackend::UploadGammaRamp() {
    rampDirty_ = false;
    Alloc a = UploadAlloc(256 * 4, 16); if (!a.cpu) return;
    bool identity = true;
    for (int i = 0; i < 256; i++) { uint8_t* p = a.cpu + i * 4; p[0] = ramp_[512 + i]; p[1] = ramp_[256 + i]; p[2] = ramp_[i]; p[3] = 255; identity &= ramp_[i] == i && ramp_[256 + i] == i && ramp_[512 + i] == i; }
    gamma_ = !identity;
    Transition(lut_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy region{}; region.bufferOffset = a.off; region.bufferRowLength = 256;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.layerCount = 1; region.imageExtent = {256, 1, 1};
    vkCmdCopyBufferToImage(Cmd(), a.buffer, lut_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}
// The aspect an unwidened title picture is shown at.
//
// "auto" is the output's own aspect, not 4:3. The title is already projecting
// widescreen whenever the host answers ExQueryNonVolatileSetting index 8 with
// the widescreen bit (kernel/xboxkrnl.cpp, VideoFlags() when app::Widescreen()),
// which is any output 3:2 or wider - so a 640x448 buffer on a 16:9 window holds
// a 16:9 picture and presenting it at 4:3 was pillarboxing a picture that
// already filled the frame. app::TargetAspect() is the same signal the widescreen
// flag is derived from, so present and projection read one source and cannot
// drift: 16:9 on a 1920x1080 window, the display's aspect on an ultrawide, 4:3
// on an output narrower than 3:2, where the title projects 4:3 too.
//
// An explicit aspect_ratio still wins, so 4:3 remains available for anyone who
// wants the pillarboxed console shape.
//
// auto presents the aspect the guest is ACTUALLY projecting, which is not the
// same as the window's shape whenever host widening is off. The title projects
// 16:9 on any output 3:2 or wider (the widescreen bit the host answers), and
// only the Hor+ path makes it project wider than that. Presenting a 16:9-
// projected frame at a 21:9 window would stretch it 1.34x - the artifact the
// Hor+ gate exists to avoid - so with widening off a wider display gets 16:9
// pillarboxed, and once widening is on it gets the widened aspect and fills.
float PresentSrcAspect() {
    const std::string& ar = app::Get().aspect_ratio;
    if (ar == "4:3") return 4.0f / 3.0f;
    if (ar == "16:9") return 16.0f / 9.0f;
    if (ar == "16:10") return 16.0f / 10.0f;
    if (ar == "21:9") return 21.0f / 9.0f;
    if (ar == "32:9") return 32.0f / 9.0f;
    float host = app::HostAspect();
    if (host > 0.0f) return host;                                  // widened: the frame really is this shape
    return app::Widescreen() ? 16.0f / 9.0f : 4.0f / 3.0f;         // what the title is projecting
}
// XBE_VK_TAAU: the front target's frame joined to the history at the output resolution; the new history is shown,
// sharpened (kTaauSharpenHlsl) into taaOut_
ImageRes* VulkanBackend::Upscale(Target& t) {
    const float ratio = 100.0f / float(std::max(app::Get().render_percent, 1u));
    const uint32_t w = std::max(1u, uint32_t(std::lround(t.w * ratio))), h = std::max(1u, uint32_t(std::lround(t.h * ratio)));
    if (!taaHist_[0].Valid() || taaHist_[0].w != w || taaHist_[0].h != h) {
        for (auto& img : taaHist_) {
            if (img.Valid()) DeferDestroyImage(img);
            img = CreateImage(w, h, kHistoryFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        taaValid_ = false;
        if (!taaHist_[0].Valid() || !taaHist_[1].Valid()) { LOG_FIRST(4, "vulkan: taau history %ux%u not created", w, h); return nullptr; }
        LOGI("vulkan: taau %ux%u to %ux%u", t.w, t.h, w, h);
    }
    VkRenderPass rp = RenderPassFor(kHistoryFormat, VK_FORMAT_UNDEFINED, true, false);
    if (!taaPipe_ && !(taaPipe_ = FullscreenPipeline(kTaauHlsl, rp))) return nullptr;
    if (!taaSharpPipe_ && !(taaSharpPipe_ = FullscreenPipeline(kTaauSharpenHlsl, rp))) return nullptr;
    ImageRes& prev = taaHist_[taaI_]; ImageRes& next = taaHist_[taaI_ ^ 1];
    FlushPass(); EnsureSetRoom();
    Transition(t.res, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); Transition(t.mv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    Transition(prev, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); Transition(next, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    Transition(lut_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    EnsureRecording();
    DrawTextures stages; stages.view[0] = t.res.SampleView(); stages.view[1] = t.mv.SampleView(); stages.view[2] = prev.SampleView(); stages.view[3] = lut_.SampleView();
    const auto j = t.jit;  // the jitter the target was drawn with
    const float cc[12] = {float(t.w), float(t.h), 1.0f / float(t.w), 1.0f / float(t.h), j[0], j[1], 0, 0, taaValid_ ? 1.0f : 0.0f, 0.1f, 0, 0};
    if (!FullscreenPass(taaPipe_, next, stages, cc, std::size(cc))) return nullptr;
    taaI_ ^= 1; taaValid_ = true;
    if (!taaOut_.Valid() || taaOut_.w != w || taaOut_.h != h) {
        if (taaOut_.Valid()) DeferDestroyImage(taaOut_);
        taaOut_ = CreateImage(w, h, kHistoryFormat, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_IMAGE_ASPECT_COLOR_BIT);
        if (!taaOut_.Valid()) return &next;
    }
    FlushPass(); EnsureSetRoom();
    Transition(next, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL); Transition(taaOut_, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    EnsureRecording();
    DrawTextures sharp = stages; sharp.view[0] = next.SampleView();
    const float sc[4] = {kTaauSharpness, 0, 0, 0};
    return FullscreenPass(taaSharpPipe_, taaOut_, sharp, sc, std::size(sc)) ? &taaOut_ : &next;
}
bool VulkanBackend::FullscreenPass(VkPipeline pipe, ImageRes& dst, const DrawTextures& stages, const float* consts, size_t n) {
    const uint32_t w = dst.w, h = dst.h;
    VkRenderPass rp = RenderPassFor(kHistoryFormat, VK_FORMAT_UNDEFINED, true, false);
    std::array<VkSampler, 4> samplers{nullSampler_, nullSampler_, nullSampler_, nullSampler_};
    { VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO}; si.magFilter = si.minFilter = VK_FILTER_LINEAR; si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE; si.maxLod = VK_LOD_CLAMP_NONE; samplers[0] = GetSampler(si);
      si.magFilter = si.minFilter = VK_FILTER_NEAREST; si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST; samplers[1] = GetSampler(si); }
    Alloc cb = UploadAlloc(256, 256); if (!cb.cpu) return false;
    std::memcpy(cb.cpu, consts, n * sizeof(float));
    VkDescriptorSet set = AllocDrawSet(cb.buffer, cb.off, cb.buffer, cb.off, stages, samplers); if (!set) return false;
    VkFramebufferCreateInfo fi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fi.renderPass = rp; fi.attachmentCount = 1; fi.pAttachments = &dst.view; fi.width = w; fi.height = h; fi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE; if (vkCreateFramebuffer(device_, &fi, nullptr, &fb) != VK_SUCCESS) return false;
    Cur().garbage.push_back([this, fb] { vkDestroyFramebuffer(device_, fb, nullptr); });
    VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO}; bi.renderPass = rp; bi.framebuffer = fb; bi.renderArea = {{0, 0}, {w, h}};
    vkCmdBeginRenderPass(Cmd(), &bi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(Cmd(), VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout_, 0, 1, &set, 0, nullptr);
    VkViewport vpt{0, float(h), float(w), -float(h), 0, 1};  // negative height, as the blits: uv 0 at the top
    vkCmdSetViewport(Cmd(), 0, 1, &vpt);
    VkRect2D sc{{0, 0}, {w, h}}; vkCmdSetScissor(Cmd(), 0, 1, &sc);
    vkCmdDraw(Cmd(), 3, 1, 0, 0);
    vkCmdEndRenderPass(Cmd());
    InvalidateBinds();
    return true;
}
VkPipeline VulkanBackend::FullscreenPipeline(const char* hlsl, VkRenderPass rp) {
    uint64_t hv, hp; VkShaderModule vs = CompileModule(hlsl, "vs", false, hv), ps = CompileModule(hlsl, "psmain", true, hp);
    if (!vs || !ps) return VK_NULL_HANDLE;
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO}; ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO}; vp.viewportCount = 1; vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL; rs.cullMode = VK_CULL_MODE_NONE; rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE; rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO}; ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo dss{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cb{}; cb.colorWriteMask = 0xF;
    VkPipelineColorBlendStateCreateInfo cbs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO}; cbs.attachmentCount = 1; cbs.pAttachments = &cb;
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyns{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO}; dyns.dynamicStateCount = 2; dyns.pDynamicStates = dyn;
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT; stages[0].module = vs; stages[0].pName = "vs";
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT; stages[1].module = ps; stages[1].pName = "psmain";
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount = 2; ci.pStages = stages; ci.pVertexInputState = &vi; ci.pInputAssemblyState = &ia; ci.pViewportState = &vp;
    ci.pRasterizationState = &rs; ci.pMultisampleState = &ms; ci.pDepthStencilState = &dss; ci.pColorBlendState = &cbs;
    ci.pDynamicState = &dyns; ci.layout = pipelineLayout_; ci.renderPass = rp;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &ci, nullptr, &pipe) != VK_SUCCESS) { LOGE("vulkan: taau pipeline not created"); return VK_NULL_HANDLE; }
    g_vkPerf.psos++;
    return pipe;
}
void VulkanBackend::BlitFrame(Target& t, uint32_t w, uint32_t h, ImageRes* shown) {
    // Fit the picture inside the window at its own aspect, centred: black
    // bars wherever the window is a different shape, never a crop and never
    // a stretch to the window's aspect. A widened frame target (dx != 0) is
    // presented whole at its own widened aspect; anything else at the chosen
    // aspect the title authored (PresentSrcAspect).
    float srcAspect = t.dx != 0 ? (float(t.gw) + t.dx * 2) / float(t.gh) : PresentSrcAspect(); float fw = float(w), fh = float(h);
    float vh = std::min(fh, fw / srcAspect), vw = vh * srcAspect;
    float v0 = 0, dv = 1;
    if (app::kGame.picture_height && guestH_) { v0 = float(app::kGame.picture_top) / float(guestH_); dv = float(app::kGame.picture_height) / float(guestH_); }
    float uv[4] = {0, v0, 1, dv};
    std::array<float, 4> vp{(fw - vw) / 2, (fh - vh) / 2, vw, vh};
    const float gy0 = v0 * float(guestH_);
    app::SetPicture({vp[0], vp[1], vp[2], vp[3], -t.dx, gy0, float(t.gw) + t.dx, gy0 + dv * float(guestH_)});
    // XBE_VK_DEBUG_MOTION: the motion attachment instead, a negative mul to the blit shader (full colour at 1/32 of the view)
    if (MotionView() && t.mv.Valid()) BlitToImage(swapFormat_, w, h, t.mv, uv, false, false, 1, -16.0f, false, &vp, true);
    else BlitToImage(swapFormat_, w, h, shown ? *shown : t.res, uv, gamma_, false, 1, 1.0f, false, &vp, true);
}
void VulkanBackend::RenderUi(VkCommandBuffer cmd) {
#ifdef XBE_VK_IMGUI
    if (!ImGui::GetCurrentContext()) return;
    if (!ImGui::GetIO().BackendRendererUserData) return;  // ImGui_ImplVulkan_Init has not run yet
    std::lock_guard lock(app::UiLock());
    ImGui_ImplVulkan_NewFrame();
#ifdef XBE_VK_IMGUI_SDL3
    ImGui_ImplSDL3_NewFrame();
#endif
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
#else
    (void)cmd;
#endif
}
void VulkanBackend::LogPerf() {
    perfFrames_++;
    double el = VkPerfMs(perfT_);
    if (el < 1000.0) return;
    VkPerf& p = g_vkPerf;
    double n = double(perfFrames_);
    double host = p.draw + p.present + p.clear + p.copy;
    LOGI("perf: %.1f fps %.2f ms/frame | host %.2f (draw %.2f clear %.2f copy %.2f present %.2f) other %.2f",
         n * 1000.0 / el, el / n, host / n, p.draw / n, p.clear / n, p.copy / n, p.present / n, (el - host) / n);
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
    LOGI("perf: per frame %.0f draws (%.0f raw) %.0f skipped %.0f nopipeline (shader %.0f pso %.0f set %.0f) stalealloc %llu %.0fk verts %.1f MB upload %.1f overflow | "
         "%.1f tex uploads %.2f MB, %.1f new tex, %.1f new targets, %.1f target uploads, %.1f read-backs | %llu shaders %llu psos this second | %.0f clears %.0f copies per frame",
         p.draws / n, p.raw / n, p.skipped / n, p.nopipeline / n, p.nopipeShader / n, p.nopipePso / n, p.nopipeSet / n, (unsigned long long)p.staleAlloc, p.verts / n / 1000.0, p.upload / n / 1048576.0, p.overflow / n,
         p.texups / n, p.texupBytes / n / 1048576.0, p.newtex / n, p.targets / n, p.rtups / n, p.syncs / n,
         (unsigned long long)p.shaders, (unsigned long long)p.psos, p.clears / n, p.copies / n);
    g_vkPerf = VkPerf{};
    perfT_ = VkPerfClock::now();
    perfFrames_ = 0;
}
void VulkanBackend::PeriodicCapture(Target* front) {
    static const uint32_t every = [] { const char* v = XBE_GETENV("XBE_VK_CAPTURE_EVERY"); return v ? uint32_t(std::strtoul(v, nullptr, 10)) : 0u; }();
    // XBE_VK_CAPTURE_FROM=<present>: skip periodic captures before that present,
    // so a dense capture of a late scene (a replay) does not fill the disk.
    static const uint64_t from = [] { const char* v = XBE_GETENV("XBE_VK_CAPTURE_FROM"); return v ? uint64_t(std::strtoull(v, nullptr, 10)) : 0ull; }();
    if (!every || diag::CaptureDir().empty() || !front) return;
    if (presents_ < from || presents_ % every != 0) return;
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir(), ec);
    std::filesystem::create_directories(dir, ec);
    char name[64]; std::snprintf(name, sizeof(name), "front_%05llu.bmp", (unsigned long long)presents_);
    // A display ignores the front buffer's alpha; image viewers do not, and a
    // partly transparent capture looks washed out over a light background.
    CapSaveColorAs(*front, dir / name, true);
    {   // the host-resolution target as well: the guest dump above shrinks the
        // (possibly widened) target to guest size and hides the widening geometry
        std::vector<uint8_t> px;
        if (ReadBackImage(Resolved(*front), front->w, front->h, px)) {
            for (size_t i = 3; i < px.size(); i += 4) px[i] = 0xFF;
            char hname[64]; std::snprintf(hname, sizeof(hname), "front_%05llu_host.bmp", (unsigned long long)presents_);
            FILE* f = std::fopen((dir / hname).string().c_str(), "wb");
            if (f) {
                uint8_t hd[54] = {'B', 'M'}; auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
                put(2, 54 + uint32_t(px.size())); put(10, 54); put(14, 40); put(18, front->w); put(22, uint32_t(-int32_t(front->h))); hd[26] = 1; hd[28] = 32; put(34, uint32_t(px.size()));
                std::fwrite(hd, 1, 54, f); std::fwrite(px.data(), 1, px.size(), f); std::fclose(f);
            }
        }
    }
    if (front->mv.Valid()) {  // XBE_VK_MOTION: the motion attachment as XBE_VK_DEBUG_MOTION shows it, red right, green down
        std::vector<uint8_t> px;
        if (ReadBackImage(front->mv, front->w, front->h, px)) {
            auto half = [](uint16_t h) {
                uint32_t e = (h >> 10) & 31, m = h & 1023; float v = e ? std::ldexp(float(m | 1024), int(e) - 25) : std::ldexp(float(m), -24);
                return (h & 0x8000) ? -v : v;
            };
            for (size_t i = 0; i < px.size(); i += 4) {
                uint16_t r, g; std::memcpy(&r, &px[i], 2); std::memcpy(&g, &px[i + 2], 2);
                float mx = half(r) * 16, my = half(g) * 16;
                px[i + 2] = uint8_t(std::clamp(0.5f + mx, 0.0f, 1.0f) * 255); px[i + 1] = uint8_t(std::clamp(0.5f + my, 0.0f, 1.0f) * 255);
                px[i] = uint8_t(std::clamp(std::sqrt(mx * mx + my * my) * 2, 0.0f, 1.0f) * 255); px[i + 3] = 0xFF;
            }
            char mname[64]; std::snprintf(mname, sizeof(mname), "front_%05llu_motion.bmp", (unsigned long long)presents_);
            if (FILE* f = std::fopen((dir / mname).string().c_str(), "wb")) {
                uint8_t hd[54] = {'B', 'M'}; auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
                put(2, 54 + uint32_t(px.size())); put(10, 54); put(14, 40); put(18, front->w); put(22, uint32_t(-int32_t(front->h))); hd[26] = 1; hd[28] = 32; put(34, uint32_t(px.size()));
                std::fwrite(hd, 1, 54, f); std::fwrite(px.data(), 1, px.size(), f); std::fclose(f);
            }
        }
    }
    char sname[64]; std::snprintf(sname, sizeof(sname), "front_%05llu_shown.bmp", (unsigned long long)presents_);
    shownCapture_ = dir / sname;  // the upscaled frame, once Upscale has drawn it
    LOGI("vulkan: periodic front capture %s (present %llu, guest %ux%u host %ux%u drawn=%d)", (dir / name).string().c_str(), (unsigned long long)presents_, front->gw, front->gh, front->w, front->h, int(front->drawn));
}
void VulkanBackend::Present(const Surface& front) {
    VkPerfScope perfPresent{g_vkPerf.present};
    shownCapture_.clear();  // set below by this present's captures only
    if (visAsync_) DeliverVisReports();
    // Diagnostic: XBE_VK_TRACE_PACING=1 logs, about once a second, the host time between presents:
    // how many, their mean and longest, and how many took over 20 ms (a missed 60 Hz frame), and
    // each interval over 20 ms on its own line.
    // Off by default.
    if (static const bool pacing = XBE_GETENV("XBE_VK_TRACE_PACING") != nullptr; pacing) {
        static int64_t last = 0, windowStart = 0;
        static int count = 0, slow = 0;
        static double sumMs = 0.0, maxMs = 0.0;
        static VkPerf prevPerf; static uint64_t prevWait = 0;
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        if (last) {
            const double ms = double(now - last) / 1e6;
            sumMs += ms; maxMs = std::max(maxMs, ms); count++;
            // each slow one is logged too, with the log's timestamp, to line it up with what the game did
            // each slow one is logged too, with the log's timestamp and what that frame did (counter
            // deltas since the previous present), to line it up with what the game did
            if (ms > 20.0) {
                slow++;
                const VkPerf& p = g_vkPerf;
                // LogPerf (XBE_PERF) zeroes the counters once a second: a counter below its last
                // value has been reset, so its delta is the counter itself
                auto d = [](auto cur, auto prev) { return cur >= prev ? cur - prev : cur; };
                const uint64_t wait = g_perf_wait_ns.load(std::memory_order_relaxed);
                LOGI("vk-pacing: slow present %llu: %.2f ms | this frame: %llu draws, %llu shaders, %llu psos, "
                     "%llu tex uploads (%llu new, decode %.2f ms), %.2f MB upload, host draw %.2f ms, present %.2f ms, title waited %.2f ms",
                     (unsigned long long)presents_, ms, (unsigned long long)d(p.draws, prevPerf.draws),
                     (unsigned long long)d(p.shaders, prevPerf.shaders), (unsigned long long)d(p.psos, prevPerf.psos),
                     (unsigned long long)d(p.texups, prevPerf.texups), (unsigned long long)d(p.newtex, prevPerf.newtex), d(p.texDecode, prevPerf.texDecode),
                     double(d(p.upload, prevPerf.upload)) / 1048576.0, d(p.draw, prevPerf.draw),
                     d(p.present, prevPerf.present), double(d(wait, prevWait)) / 1e6);
            }
        } else {
            windowStart = now;
        }
        last = now;
        prevPerf = g_vkPerf; prevWait = g_perf_wait_ns.load(std::memory_order_relaxed);
        if (now - windowStart >= 1000000000 && count) {
            if (gpuTimePool_) {
                const uint64_t gns = g_gpuTimeNs.exchange(0, std::memory_order_relaxed);
                const uint64_t segs = g_gpuSegments.exchange(0, std::memory_order_relaxed);
                const uint64_t gmax = g_gpuMaxSegNs.exchange(0, std::memory_order_relaxed);
                LOGI("vk-pacing: present %llu: %d frames, mean %.2f ms, max %.2f ms, %d over 20 ms | gpu %.2f ms/present, "
                     "%llu segments, longest segment %.2f ms",
                     (unsigned long long)presents_, count, sumMs / count, maxMs, slow, double(gns) / 1e6 / count,
                     (unsigned long long)segs, double(gmax) / 1e6);
            } else {
                LOGI("vk-pacing: present %llu: %d frames, mean %.2f ms, max %.2f ms, %d over 20 ms",
                     (unsigned long long)presents_, count, sumMs / count, maxMs, slow);
            }
            windowStart = now; count = slow = 0; sumMs = maxMs = 0.0;
        }
    }
    // Diagnostic: XBE_DUMP_RAM_PATH=<file> + XBE_DUMP_RAM_PRESENT=<n> writes the
    // 64 MiB guest physical RAM (VA 0x80000000) once at that present for offline
    // texture/asset scanning. Off by default, log-only.
    if (const char* rp = XBE_GETENV("XBE_DUMP_RAM_PATH")) {
        static const char* ra = XBE_GETENV("XBE_DUMP_RAM_PRESENT");
        static bool dumped = false;
        if (!dumped && ra && presents_ == std::strtoull(ra, nullptr, 0)) {
            dumped = true;
            if (FILE* f = std::fopen(rp, "wb")) {
                std::fwrite(kernel::HostPtr(0x80000000u), 1, 64u << 20, f);
                std::fclose(f);
                LOGE("ram dump: wrote 64 MiB guest RAM to %s at present %llu", rp,
                     (unsigned long long)presents_);
            }
        }
    }
    // XBE_FAST_UNTIL=<present>: skip the host present, front-target upload and
    // all captures before the target present. Nothing normal was recorded (Draw
    // skipped); close any tiny segment and keep the guest frame count.
    static const uint64_t fastUntilP = [] {
        const char* v = XBE_GETENV("XBE_FAST_UNTIL");
        return v ? std::strtoull(v, nullptr, 10) : 0ull;
    }();
    if (fastUntilP && presents_ < fastUntilP) {
        if (recording_) Submit(true);
        presents_++; presentsSeen_.store(presents_); frame_++;
        if (diag::Perf() && presents_ % 600 == 0) LogPerf();
        return;
    }
    if (cap_) {
        CapStep(Surface{});
        if (Target* f = FindTarget(front, false)) CapSaveColor(*f, "final");
        shownCapture_ = capDir_ / "final_shown.bmp";  // the upscaled frame, once Upscale has drawn it
        std::fclose(cap_); cap_ = nullptr;
        LOGI("vulkan: frame captured to %s", capDir_.string().c_str());
    } else if (g_capture.exchange(false) && !diag::CaptureDir().empty()) {
        std::error_code ec; auto t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
        char stamp[32]; std::strftime(stamp, sizeof(stamp), "%H%M%S", std::localtime(&t));
        capDir_ = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir() / stamp, ec);
        std::filesystem::create_directories(capDir_, ec);
        cap_ = std::fopen((capDir_ / "frame.txt").string().c_str(), "w"); capI_ = capRt_ = 0;
    }
    ResizeSwapIfNeeded();
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) { UploadTarget(*t, front); g_vkPerf.rtups++; }
    PeriodicCapture(t);
    if (t && presents_ == stepTarget_ && !diag::CaptureDir().empty()) {
        std::error_code ec;
        auto dir = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir(), ec);
        std::filesystem::create_directories(dir, ec);
        char name[64];
        std::snprintf(name, sizeof(name), "step_present_%05llu.bmp", (unsigned long long)presents_);
        if (const char* ram = XBE_GETENV("XBE_DUMP_RAM_ON_STEP")) {
            if (FILE* f = std::fopen(ram, "wb")) {
                std::fwrite(kernel::HostPtr(0x80000000u), 1, 64u << 20, f);
                std::fclose(f);
                LOGI("ram dump: wrote 64 MiB guest RAM to %s at step present %llu", ram, (unsigned long long)presents_);
            }
        }
        if (CapSaveColorAs(*t, dir / name))
            LOGI("vk-step: present %llu complete: %s", (unsigned long long)presents_, (dir / name).string().c_str());
        else LOGW("vk-step: failed to capture completed present %llu", (unsigned long long)presents_);
        // XBE_VK_SHOT_TARGETS=1: also save every offscreen color target drawn this
        // frame (the 3D field-detail scene lives there, not in the UI front).
        if (XBE_GETENV("XBE_VK_SHOT_TARGETS")) {
            for (auto& kv : targets_) {
                Target& tt = kv.second;
                if (!tt.drawn || tt.depth || !tt.data || !tt.gw || !tt.gh) continue;
                char nm[64];
                std::snprintf(nm, sizeof(nm), "rt_%08X_%05llu.bmp", tt.data, (unsigned long long)presents_);
                if (CapSaveColorAs(tt, dir / nm))
                    LOGI("vk-step: target %08X present %llu saved", tt.data, (unsigned long long)presents_);
            }
        }
        // XBE_VK_GATE_CAPTURE: arm the next gate flash capture after a completed one.
        if (XBE_GETENV("XBE_VK_GATE_CAPTURE")) { gpu::TakeGateShot(); stepTarget_ = UINT64_MAX; }
    }
    if (rampDirty_) UploadGammaRamp();
    uint32_t imageIndex = 0; VkSemaphore waitSem = VK_NULL_HANDLE; bool haveSwap = swapchain_ != VK_NULL_HANDLE;
    // While the game clock runs faster than real time (kernel::SetTimeScale above 1), frames aren't shown: a vsynced
    // swapchain would hold the game to the display's rate, and waits counted in frames would take real time. The
    // window keeps the last frame shown. The frame's work is submitted as when an acquire fails.
    if (haveSwap && kernel::TimeScale() > 1.0) {
        if (recording_) Submit(true);
        presents_++; presentsSeen_.store(presents_); frame_++; if (diag::Perf()) LogPerf(); return;
    }
    if (haveSwap) {
        VkResult r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, Cur().imageAvailable, VK_NULL_HANDLE, &imageIndex);
        if (r == VK_ERROR_OUT_OF_DATE_KHR) { ResizeSwapIfNeeded(true); if (swapchain_) r = vkAcquireNextImageKHR(device_, swapchain_, UINT64_MAX, Cur().imageAvailable, VK_NULL_HANDLE, &imageIndex); }
        if (r == VK_SUBOPTIMAL_KHR) swapStale_ = true;  // still usable this frame; recreate at the boundary below
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) {
            LOGW("vulkan: vkAcquireNextImageKHR failed %d", int(r));
            // D1: the frame's draws/uploads are already recorded into this slot's open
            // segment. Submit it (waited) while frame_ still names that slot, so the
            // segment is closed, its garbage retires, and its fence state stays
            // coherent, instead of advancing frame_ and leaving the next frame to
            // record into a never-begun command buffer and reset a pending fence.
            // This is also the routine VK_ERROR_OUT_OF_DATE_KHR-after-resize path;
            // the acquire failed, so its semaphore was not signalled and this submit
            // must not wait on it.
            if (recording_) Submit(true);
            presents_++; presentsSeen_.store(presents_); frame_++; if (diag::Perf()) LogPerf(); return;
        }
        if (imageIndex >= swapFbs_.size()) {
            LOGE("vulkan: acquire returned image %u of %zu", imageIndex, swapFbs_.size());
            // D1: same desync as above, except this acquire did signal
            // Cur().imageAvailable: the closing submit must wait on (consume) it, or
            // the next acquire of this slot re-signals a binary semaphore whose
            // signal is still pending. EnsureRecording opens an (empty) segment
            // when none is open so there is a submission to consume it with.
            if (!recording_) EnsureRecording();
            Submit(true, Cur().imageAvailable);
            presents_++; presentsSeen_.store(presents_); frame_++; return;
        }
        waitSem = Cur().imageAvailable;
    }
    ImageRes* shown = t && taau_ && t->mv.Valid() && !MotionView() ? Upscale(*t) : nullptr;
    if (!shownCapture_.empty()) {  // a capture this present: with temporal upscaling, the frame as shown as well
        if (shown && SaveShown(*shown, shownCapture_)) LOGI("vulkan: upscaled frame captured to %s", shownCapture_.string().c_str());
        shownCapture_.clear();
    }
    if (t) PrepareBlitSource(shown ? *shown : MotionView() && t->mv.Valid() ? t->mv : Resolved(*t), gamma_);
    EnsureRecording();
    VkFramebuffer fb = haveSwap ? swapFbs_[imageIndex] : offscreenFb_;
    // headless: swapPass_ is a RenderPassFor pass, which expects the image in COLOR_ATTACHMENT_OPTIMAL; offscreen_
    // starts UNDEFINED (the first present's VUID-vkCmdDraw-None-09600). A no-op after the first present.
    if (!haveSwap) Transition(offscreen_, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    // The guest's last target pass may still be open: FlushPass otherwise runs only as a side effect of a
    // layout transition, and when the front target and the present image are already in the layouts above
    // none is recorded (vkCmdBeginRenderPass inside an active pass, then a crash in the driver's submit).
    FlushPass();
    VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    bi.renderPass = swapPass_; bi.framebuffer = fb; bi.renderArea = {{0, 0}, {bbW_, bbH_}};
    VkClearValue clear{}; clear.color.float32[3] = 1; bi.clearValueCount = 1; bi.pClearValues = &clear;
    vkCmdBeginRenderPass(Cmd(), &bi, VK_SUBPASS_CONTENTS_INLINE);
    if (t) BlitFrame(*t, bbW_, bbH_, shown);
    else LOG_FIRST(8, "vulkan: present with no guest front target, clearing swap image %u only", imageIndex);
    RenderUi(Cmd());
    vkCmdEndRenderPass(Cmd());
    Submit(false, waitSem, haveSwap ? Cur().renderFinished : VK_NULL_HANDLE);
    if (haveSwap) {
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &Cur().renderFinished; pi.swapchainCount = 1; pi.pSwapchains = &swapchain_; pi.pImageIndices = &imageIndex;
        VkResult r = vkQueuePresentKHR(queue_, &pi);
        if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) swapStale_ = true;
        else if (r != VK_SUCCESS) LOGW("vulkan: vkQueuePresentKHR failed %d (image %u)", int(r), imageIndex);
    }
    if (swapStale_) { swapStale_ = false; ResizeSwapIfNeeded(true); }
    if (diag::Perf() && t && presents_ % 60 == 0) {
        float aspect = t->dx != 0 ? (float(t->gw) + t->dx * 2) / float(t->gh) : PresentSrcAspect(); float vh = std::min(float(bbH_), float(bbW_) / aspect), vw = vh * aspect;
        float v0 = app::kGame.picture_height && guestH_ ? float(app::kGame.picture_top) / float(guestH_) : 0.0f;
        float dv = app::kGame.picture_height && guestH_ ? float(app::kGame.picture_height) / float(guestH_) : 1.0f;
        float sx = 0, sy = v0 * float(t->h), sw = float(t->w), sh = dv * float(t->h);
        LOGI("vulkan: present %llu image %u front %08X guest %ux%u target %ux%u scale %.3f widen %.3f targetAspect %.3f srcAspect %.3f window %ux%u srcPx (%.0f,%.0f %.0fx%.0f) srcUv (0,%.3f)-(1,%.3f) dst (%.0f,%.0f %.0fx%.0f) gamma=%d",
             (unsigned long long)presents_, imageIndex, t->data, t->gw, t->gh, t->w, t->h, scale_, widen_, app::TargetAspect(), aspect, bbW_, bbH_, sx, sy, sw, sh, v0, dv, (float(bbW_) - vw) / 2, (float(bbH_) - vh) / 2, vw, vh, int(gamma_));
    }
    if (stepTarget_ == UINT64_MAX) {
        if (const char* trigger = XBE_GETENV("XBE_VK_STEP_TRIGGER")) {
            std::error_code ec;
            if (*trigger && std::filesystem::exists(trigger, ec)) {
                stepTarget_ = presents_ + 1;
                stepIndex_ = 0;
                std::filesystem::remove(trigger, ec);
                LOGI("vk-step: trigger observed; capturing present %llu", (unsigned long long)stepTarget_);
            }
        }
    }
    presents_++; presentsSeen_.store(presents_); frame_++;
    ReleaseOldTextures();
    { Frame& f = Cur(); if (f.fencePending) WaitFrame(f); }
    CountFps(); ApplySettings();
    if (diag::Perf()) LogPerf();
    if (pipelineCache_ && presents_ % 300 == 0) SavePipelineCache();
}
void VulkanBackend::SavePipelineCache() {
    size_t bytes = 0;
    if (vkGetPipelineCacheData(device_, pipelineCache_, &bytes, nullptr) != VK_SUCCESS || !bytes) return;
    std::vector<uint8_t> blob(bytes);
    if (vkGetPipelineCacheData(device_, pipelineCache_, &bytes, blob.data()) != VK_SUCCESS) return;
    std::error_code ec; std::filesystem::create_directories(pipelineCacheFile_.parent_path(), ec);
    std::ofstream f(pipelineCacheFile_, std::ios::binary | std::ios::trunc);
    if (f) f.write(reinterpret_cast<const char*>(blob.data()), std::streamsize(bytes));
}
void VulkanBackend::ReleaseOldTextures() {
    if (presents_ % 60 != 0 || textures_.size() <= 2048) return;
    for (auto it = textures_.begin(); it != textures_.end();)
        if (it->second.frame + 600 < presents_) { DeferDestroyImage(it->second.res); it = textures_.erase(it); } else ++it;
}
void VulkanBackend::CountFps() {
    fpsN_++; auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fpsT_).count();
    if (el >= 0.5) { fps_ = fpsN_ / el; fpsN_ = 0; fpsT_ = now; }
}
void VulkanBackend::ApplySettings() {
    float want = app::RenderScale(guestH_); float wide = app::AspectWiden(); float aspect = app::HostAspect();
    if (std::fabs(want - scale_) > 1e-4f || std::fabs(wide - widen_) > 1e-4f || std::fabs(aspect - hostAspect_) > 1e-4f) {
        Flush();
        for (auto& [key, tg] : targets_) { DeferDestroyImage(tg.res); DeferDestroyImage(tg.fb); DeferDestroyImage(tg.ms); DeferDestroyImage(tg.mv); }
        targets_.clear(); scale_ = want; widen_ = wide; hostAspect_ = aspect; boundRt_ = boundDs_ = nullptr; taaValid_ = false;
    }
}
bool VulkanBackend::CapSaveColorAs(Target& t, const std::filesystem::path& file, bool opaque) {
    ImageRes src = PrepareCopySource(t, nullptr); if (!src.Valid()) return false;
    // PrepareCopySource returns the target by value at native scale. Transition
    // the owned image in that case, so the next draw sees its actual layout.
    ImageRes& readSrc = src.image == t.res.image ? t.res : src;
    std::vector<uint8_t> px; bool ok = ReadBackImage(readSrc, t.gw, t.gh, px);
    if (src.image != t.res.image) DeferDestroyImage(src);
    if (!ok) return false;
    if (opaque) for (size_t i = 3; i < px.size(); i += 4) px[i] = 0xFF;
    FILE* f = std::fopen(file.string().c_str(), "wb"); if (!f) return false;
    uint8_t hd[54] = {'B', 'M'}; auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
    put(2, 54 + uint32_t(px.size())); put(10, 54); put(14, 40); put(18, t.gw); put(22, uint32_t(-int32_t(t.gh))); hd[26] = 1; hd[28] = 32; put(34, uint32_t(px.size()));
    bool written = std::fwrite(hd, 1, 54, f) == 54 && std::fwrite(px.data(), 1, px.size(), f) == px.size();
    return std::fclose(f) == 0 && written;
}
void VulkanBackend::CapSaveColor(Target& t, const char* name) { CapSaveColorAs(t, capDir_ / (std::string(name) + ".bmp")); }
void VulkanBackend::CapStep(const Surface& rt) {
    uint32_t d = rt.header ? mem::VirtualFromPhysical(rt.data) : 0;
    if (d == capRt_) return;
    auto it = targets_.find(TargetMapKey(capRt_, false));
    if (capRt_ && it != targets_.end()) { char name[32]; std::snprintf(name, sizeof(name), "%04u_%08X", capI_, capRt_); CapSaveColor(it->second, name); }
    capRt_ = d;
}
// ---- Sync / late read-back ----
void VulkanBackend::Sync(uint32_t data, uint32_t size) {
    g_vkPerf.syncs++;
    if (LowPhysical(data)) { LOG_FIRST(8, "vulkan: read-back to low physical %08X refused", data); return; }
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    if (!ReadBackFits(data, it->second.gw, it->second.gh, size)) return;
    Target& t = it->second;
    ImageRes src = PrepareCopySource(t, nullptr); if (!src.Valid()) return;
    ImageRes& readSrc = src.image == t.res.image ? t.res : src;
    std::vector<uint8_t> px; bool ok = ReadBackImage(readSrc, t.gw, t.gh, px);
    if (src.image != t.res.image) DeferDestroyImage(src);
    if (!ok) return;
    uint32_t pitch = GuestPitch(t.gw); uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px); t.drawn = false; t.sig = MemSig(t.data, t.bytes);
}
void VulkanBackend::SyncLate(uint32_t data, uint32_t size) { if (!DeliverLate(data, size)) Sync(data, size); RecordLate(data); }
bool VulkanBackend::DeliverLate(uint32_t data, uint32_t size) {
    std::lock_guard lock(lateLock_);
    if (LowPhysical(data)) return false;
    auto it = late_.find(data); if (it == late_.end()) return false;
    Late& l = it->second;
    if (!ReadBackFits(data, l.gw, l.gh, size)) return false;
    uint64_t now = presentsSeen_.load(); int best = -1;
    // D2: this runs on the title thread while Submit runs on the render thread. It
    // touches no shared container: l is under lateLock_, and "finished" is the atomic
    // submitCounter_ (published by Submit after vkQueueSubmit) plus the VkFence this
    // slot resolved at record time. The old submitFences_ unordered_map, find()ed
    // here while Submit inserted/erased it, is gone.
    uint64_t submitted = submitCounter_.load(std::memory_order_acquire);
    for (int i = 0; i < kFrames; i++) {
        if (!l.fence[i] || !l.submitFence[i]) continue;
        // D3: a stamp ahead of the submitted counter was recorded into a segment
        // that has not been submitted yet: it is not finished, however the buffer
        // looks, and it must not be marked delivered below.
        bool finished = l.fence[i] <= submitted && vkGetFenceStatus(device_, l.submitFence[i]) == VK_SUCCESS;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.fence[i] > l.fence[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) return false;
    if (l.fence[best] > l.delivered && l.rb[best]) {
        void* p = nullptr; if (vkMapMemory(device_, l.rbm[best], 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p) return false;
        if (!l.rbCoherent[best]) {  // D6: invalidate HOST_VISIBLE-only memory before reading it
            VkMappedMemoryRange range{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE};
            range.memory = l.rbm[best]; range.offset = 0; range.size = VK_WHOLE_SIZE;
            if (vkInvalidateMappedMemoryRanges(device_, 1, &range) != VK_SUCCESS) { vkUnmapMemory(device_, l.rbm[best]); return false; }
        }
        uint32_t pitch = GuestPitch(l.gw); uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data)); const uint8_t* sp = static_cast<const uint8_t*>(p);
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, sp + size_t(y) * l.gw * 4, l.gw * 4);
        vkUnmapMemory(device_, l.rbm[best]); l.delivered = l.fence[best];
    }
    return true;
}
void VulkanBackend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return;
    Target& t = it->second; t.sig = MemSig(t.data, t.bytes); t.read.clear();
    std::lock_guard lock(lateLock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) {
        for (int i = 0; i < kFrames; i++) if (l.rb[i]) { VkBuffer rb = l.rb[i]; VkDeviceMemory rbm = l.rbm[i]; Cur().garbage.push_back([this, rb, rbm] { vkDestroyBuffer(device_, rb, nullptr); vkFreeMemory(device_, rbm, nullptr); }); }
        if (l.down.Valid()) DeferDestroyImage(l.down);
        l = Late{}; l.gw = t.gw; l.gh = t.gh;
    }
    uint32_t slot = l.next;
    if (l.fence[slot]) {
        // D3: reuse only a slot whose copy is known finished: a stamp ahead of the
        // submitted counter is still sitting in an unsubmitted segment, and a
        // submitted stamp needs its resolved fence signalled. Missing state never
        // counts as finished.
        if (l.fence[slot] > submitCounter_.load(std::memory_order_acquire)) return;
        if (l.submitFence[slot] && vkGetFenceStatus(device_, l.submitFence[slot]) != VK_SUCCESS) return;
    }
    ImageRes src = PrepareCopySource(t, &l.down); if (!src.Valid()) return;
    if (!l.rb[slot]) {
        VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; ci.size = uint64_t(l.gw) * l.gh * 4; ci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(device_, &ci, nullptr, &l.rb[slot]) != VK_SUCCESS) return;
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(device_, l.rb[slot], &mr);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = mr.size;
        // D6: sentinel/allocate/bind failures destroy the partial buffer and record
        // nothing, instead of binding through a guessed type 0.
        ai.memoryTypeIndex = FindHostMemory(mr.memoryTypeBits, l.rbCoherent[slot]);
        if (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(device_, &ai, nullptr, &l.rbm[slot]) != VK_SUCCESS) { vkDestroyBuffer(device_, l.rb[slot], nullptr); l.rb[slot] = VK_NULL_HANDLE; return; }
        if (vkBindBufferMemory(device_, l.rb[slot], l.rbm[slot], 0) != VK_SUCCESS) { vkDestroyBuffer(device_, l.rb[slot], nullptr); l.rb[slot] = VK_NULL_HANDLE; vkFreeMemory(device_, l.rbm[slot], nullptr); l.rbm[slot] = VK_NULL_HANDLE; return; }
    }
    // The source is either the original target or the reusable downsampled
    // image; in both cases the owning layout must follow the recorded barrier.
    ImageRes& readSrc = src.image == t.res.image ? t.res : l.down;
    FlushPass();  // Transition may be a no-op while another pass is open
    Transition(readSrc, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy region{}; region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT; region.imageSubresource.layerCount = 1; region.imageExtent = {l.gw, l.gh, 1};
    vkCmdCopyImageToBuffer(Cmd(), src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l.rb[slot], 1, &region);
    HostReadBarrier(Cmd(), l.rb[slot]);
    // D2/D3: stamp the slot recorded-but-unsubmitted, with the fence the next Submit
    // of this segment will signal resolved now, on the render thread.
    l.fence[slot] = submitCounter_.load(std::memory_order_relaxed) + 1; l.submitFence[slot] = Cur().fence; l.frame[slot] = presents_; l.next = (slot + 1) % kFrames;
}
void VulkanBackend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    bool black = true; for (uint8_t v : ramp_) if (v != 0) { black = false; break; }
    if (black) { LOG_FIRST(4, "vulkan: all black gamma ramp ignored, the title blanks it for the overlay"); for (int i = 0; i < 256; i++) ramp_[i] = ramp_[256 + i] = ramp_[512 + i] = uint8_t(i); }
    {
        static int lastMean = -1, lastMax = -1, logged = 0;
        long sum = 0; int mx = 0; for (uint8_t v : ramp_) { sum += v; mx = std::max(mx, int(v)); }
        int mean = int(sum / 768);
        if (mean != lastMean || mx != lastMax || logged < 4) {
            lastMean = mean; lastMax = mx; logged++;
            LOGI("vulkan: gamma ramp mean=%d max=%d R[0]=%u R[255]=%u G[0]=%u G[255]=%u B[0]=%u B[255]=%u (after all-black handling)", mean, mx, ramp_[0], ramp_[255], ramp_[256], ramp_[511], ramp_[512], ramp_[767]);
        }
    }
    rampDirty_ = true;
}
void VulkanBackend::Destroy() {
    if (destroyed_ || !device_) return;
    destroyed_ = true; vkDeviceWaitIdle(device_);
    for (auto& f : frames_) RunGarbage(f);
    for (auto& [k, t] : targets_) { DestroyImage(t.res); DestroyImage(t.fb); DestroyImage(t.ms); DestroyImage(t.mv); }
    targets_.clear();
    for (auto& [k, tx] : textures_) DestroyImage(tx.res);
    textures_.clear();
    for (auto& [k, l] : late_) { DestroyImage(l.down); for (int i = 0; i < kFrames; i++) if (l.rb[i]) { vkDestroyBuffer(device_, l.rb[i], nullptr); vkFreeMemory(device_, l.rbm[i], nullptr); } }
    DestroyImage(lut_); DestroyImage(nullImage_);
    for (auto& img : taaHist_) DestroyImage(img);
    DestroyImage(taaOut_);
    for (VkPipeline p : {taaPipe_, taaSharpPipe_}) if (p) vkDestroyPipeline(device_, p, nullptr);
    for (auto& b : texBlocks_) if (b.mem) vkFreeMemory(device_, b.mem, nullptr);
    texBlocks_.clear();
    if (offscreenFb_) vkDestroyFramebuffer(device_, offscreenFb_, nullptr);
    DestroyImage(offscreen_); DestroySwapchain();
    if (swapPass_ && surface_) vkDestroyRenderPass(device_, swapPass_, nullptr);  // headless: swapPass_ is in passes_
    for (auto& [k, rp] : passes_) vkDestroyRenderPass(device_, rp, nullptr);
    for (auto& [k, p] : pipelines_) if (p) vkDestroyPipeline(device_, p, nullptr);
    for (auto& [k, p] : blitPipelines_) if (p) vkDestroyPipeline(device_, p, nullptr);
    for (auto& [k, m] : modules_) if (m) vkDestroyShaderModule(device_, m, nullptr);
    for (auto& [k, s] : samplers_) if (s) vkDestroySampler(device_, s, nullptr);
    if (nullSampler_) vkDestroySampler(device_, nullSampler_, nullptr);
    if (pipelineCache_) { SavePipelineCache(); vkDestroyPipelineCache(device_, pipelineCache_, nullptr); }
    if (imguiPool_) vkDestroyDescriptorPool(device_, imguiPool_, nullptr);
    for (auto& f : frames_) {
        vkDestroyDescriptorPool(device_, f.pool, nullptr); vkUnmapMemory(device_, f.uploadMem);
        vkDestroyBuffer(device_, f.upload, nullptr); vkFreeMemory(device_, f.uploadMem, nullptr);
        vkDestroySemaphore(device_, f.imageAvailable, nullptr); vkDestroySemaphore(device_, f.renderFinished, nullptr); vkDestroyFence(device_, f.fence, nullptr);
    }
    if (visPool_) { vkDestroyQueryPool(device_, visPool_, nullptr); visPool_ = VK_NULL_HANDLE; }
    for (int i = 0; i < kFrames; i++) {
        if (visRbm_[i]) { if (visRbMap_[i]) vkUnmapMemory(device_, visRbm_[i]); vkFreeMemory(device_, visRbm_[i], nullptr); }
        if (visRb_[i]) vkDestroyBuffer(device_, visRb_[i], nullptr);
        visRb_[i] = VK_NULL_HANDLE; visRbm_[i] = VK_NULL_HANDLE; visRbMap_[i] = nullptr;
    }
    if (gpuTimePool_) { vkDestroyQueryPool(device_, gpuTimePool_, nullptr); gpuTimePool_ = VK_NULL_HANDLE; }
    vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr); vkDestroyDescriptorSetLayout(device_, setLayout_, nullptr);
    vkDestroyCommandPool(device_, pool_, nullptr); vkDestroyDevice(device_, nullptr); device_ = VK_NULL_HANDLE;
    if (surface_) { vkDestroySurfaceKHR(instance_, surface_, nullptr); surface_ = VK_NULL_HANDLE; std::lock_guard lock(g_handover_lock); g_surface = VK_NULL_HANDLE; }
    if (instance_) { DestroyVkMessenger(); vkDestroyInstance(instance_, nullptr); instance_ = VK_NULL_HANDLE; std::lock_guard lock(g_handover_lock); g_instance = VK_NULL_HANDLE; g_handles = VulkanHandles{}; }
}
}  // namespace
std::unique_ptr<Backend> CreateVulkanBackend() { return std::make_unique<VulkanBackend>(); }
}  // namespace gpu
