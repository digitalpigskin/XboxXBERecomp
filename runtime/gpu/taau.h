#pragma once
// Temporal upscaling, shared by the Vulkan and D3D12 renderers: the switch, the jitter sequence and the two
// full-screen passes (HLSL, compiled by each renderer). Each renderer keeps its own targets and history images.
#include <array>
#include <cstdint>

#include "core/env.h"

namespace gpu {

// XBE_VK_TAAU=1: temporal upscaling. Transformed geometry is drawn a sub-pixel jitter apart from one frame to the
// next; at present each frame joins a history at the output resolution, moved along the motion attachment and
// clamped to the frame's own colours, so a lower render resolution comes out near the output's. Implies
// XBE_VK_MOTION.
inline bool TaauAsked() {
    static const bool on = [] { const char* v = XBE_GETENV("XBE_VK_TAAU"); return v && *v && *v != '0'; }();
    return on;
}
inline constexpr float kTaauSharpness = 0.5f;  // of the sharpen pass, 0..1
// the frame's jitter in render pixels, -0.5..0.5: Halton 2, 3 over 8 frames
inline std::array<float, 2> Jitter(uint64_t frame) {
    auto halton = [](uint32_t i, uint32_t b) { float f = 1, r = 0; for (; i; i /= b) { f /= float(b); r += f * float(i % b); } return r; };
    const uint32_t i = uint32_t(frame % 8) + 1;
    return {halton(i, 2) - 0.5f, halton(i, 3) - 0.5f};
}
// the resolve: each output pixel from the 3x3 render pixels around it (a Gaussian of their jittered distance), and
// the history where the pixel was, clamped to those pixels' range (YCoCg)
inline const char* kTaauHlsl = R"(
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
inline const char* kTaauSharpenHlsl = R"(
cbuffer T : register(b1) { float4 opts; };  // x: sharpness 0..1
Texture2D img : register(t0);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) { O o; o.uv = float2((id << 1) & 2, id & 2); o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1); return o; }
float4 psmain(O i) : SV_Target {
    int2 k = int2(i.p.xy); uint2 dim; img.GetDimensions(dim.x, dim.y); int2 hi = int2(dim) - 1;
    float3 e = img.Load(int3(k, 0)).rgb;
    float3 b = img.Load(int3(clamp(k + int2(0, -1), 0, hi), 0)).rgb, d = img.Load(int3(clamp(k + int2(-1, 0), 0, hi), 0)).rgb;
    float3 f = img.Load(int3(clamp(k + int2(1, 0), 0, hi), 0)).rgb, h = img.Load(int3(clamp(k + int2(0, 1), 0, hi), 0)).rgb;
    float3 mn = min(e, min(min(b, d), min(f, h))), mx = max(e, max(max(b, d), max(f, h)));
    float3 amp = sqrt(saturate(min(mn, 1 - mx) / max(mx, 1e-4)));
    float3 w = -amp * lerp(0.125, 0.2, opts.x);
    return float4(saturate((e + w * (b + d + f + h)) / (1 + 4 * w)), 1);
}
)";

}  // namespace gpu
