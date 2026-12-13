#pragma once
#include <cstdio>
#include <cstring>
#include <functional>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "image_symbols.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

// Symbols are named in config/<image>.toml; the recompiler writes their addresses to image_symbols.h
#define X86_CAT_(a, b) a##b
#define X86_CAT(a, b) X86_CAT_(a, b)
#define SYM(name) X86_CAT(0x, SYM_##name)                 // address
#define GUEST(name) X86_CAT(sub_, SYM_##name)             // the function, a host override if there is one
#define GUEST_ORIG(name) X86_CAT(__imp__sub_, SYM_##name)  // the recompiled body

// Argument maps. A library built with link time code generation may take a function's arguments in registers. The
// config's [abi] says where each API argument of such a function is, image_symbols.h lists the maps as IMAGE_ABI,
// and the macros below read arguments and pop the stack by them. A name without a map keeps the declared convention.
#ifndef IMAGE_ABI
#define IMAGE_ABI(X)
#endif
namespace hle {
enum Loc : uint8_t { stack, eax, ecx, edx, ebx, esi, edi, ebp };
constexpr int kMaxArgs = 16;
struct Map {
    bool mapped = false;
    uint8_t n = 0, pops = 0;  // API arguments, stack slots the callee pops
    uint8_t loc[kMaxArgs] = {}, slot[kMaxArgs] = {};
};
constexpr Map Make(std::initializer_list<Loc> locs) {
    Map m;
    m.mapped = true;
    for (Loc l : locs) {
        m.loc[m.n] = l;
        m.slot[m.n++] = m.pops;
        if (l == stack) m.pops++;
    }
    return m;
}
struct Row {
    std::string_view name;
    Map map;
};
#define HLE_ABI_ROW(name, ...) {#name, Make({__VA_ARGS__})},
inline constexpr Row kRows[] = {IMAGE_ABI(HLE_ABI_ROW) {"", {}}};
#undef HLE_ABI_ROW
constexpr Map Find(std::string_view name, Map declared = {}) {
    for (const Row& r : kRows)
        if (r.name == name) return r.map;
    return declared;
}
// __fastcall: ecx, edx, then the stack
constexpr Map Fastcall(int stack_args) {
    Map m = Make({ecx, edx});
    for (int i = 0; i < stack_args; i++) {
        m.loc[m.n] = stack;
        m.slot[m.n++] = m.pops++;
    }
    return m;
}
// by Loc
inline constexpr uint32_t X86Context::* kReg[] = {nullptr, &X86Context::eax, &X86Context::ecx, &X86Context::edx,
                                                 &X86Context::ebx, &X86Context::esi, &X86Context::edi, &X86Context::ebp};
// API argument i at the function's entry, 0 past the map
inline uint32_t Read(const X86Context& ctx, const Map& m, int i) {
    if (i >= m.n) return 0;
    return m.loc[i] == stack ? ::kernel::R32(ctx.esp + 4 + 4 * uint32_t(m.slot[i])) : ctx.*kReg[m.loc[i]];
}
// S::map is the function's map
template <class S>
struct Args {
    X86Context& ctx;
    uint32_t operator[](int i) const { return Read(ctx, S::map, i); }
};
// calls a mapped guest function: registers loaded, stack arguments pushed, every register put back
inline uint32_t Call(X86Context& ctx, uint32_t fn, const Map& m, std::initializer_list<uint32_t> args) {
    if (args.size() != m.n) x86_trap(ctx, fn, "host call and [abi] map differ in argument count");
    uint32_t saved[8] = {0, ctx.eax, ctx.ecx, ctx.edx, ctx.ebx, ctx.esi, ctx.edi, ctx.ebp};
    uint32_t pushed[kMaxArgs] = {}, n = 0, i = 0;
    for (uint32_t v : args) {
        if (m.loc[i] == stack) pushed[n++] = v;
        else ctx.*kReg[m.loc[i]] = v;
        i++;
    }
    uint32_t r = ::kernel::CallGuest(ctx, fn, pushed, n);
    for (int k = 1; k < 8; k++) ctx.*kReg[k] = saved[k];
    return r;
}
}  // namespace hle

// Host-side record/replay of the title's push-buffer batches. While the guest
// records a batch (its push context is redirected into one of its own buffers)
// every state or draw call is appended to a host list keyed by that buffer's
// base address instead of being executed; the batch's replay call then runs the
// list in order. Arguments are kept as guest addresses, so vertex, index and
// texture data are read again at replay time, as the hardware would.
namespace hle {
namespace rec {
struct Call {
    std::function<uint32_t(X86Context&)> fn;
    bool draw = false;
};
inline uint32_t& Base() { static uint32_t v = 0; return v; }      // guest buffer base being recorded
inline bool& Replaying() { static bool v = false; return v; }
inline std::unordered_map<uint32_t, std::vector<Call>>& Lists() {
    static std::unordered_map<uint32_t, std::vector<Call>> v;
    return v;
}
inline uint32_t& Scratch() { static uint32_t v = 0; return v; }   // guest stack for a rebuilt call

// the "state or draw" entry points; everything else (creation, queries, blocking,
// swap/present, fences, push-space) keeps running live
inline const char* const kRecorded[] = {
    "D3DDevice_DrawVertices", "D3DDevice_DrawIndexedVertices", "D3DDevice_DrawVerticesUP",
    "D3DDevice_Begin", "D3DDevice_End", "D3DDevice_Clear",
    "D3DDevice_SetRenderState_Simple", "D3DDevice_SetRenderStateNotInline",
    "D3DDevice_SetTextureState_TexCoordIndex", "D3DDevice_SetTextureState_BumpEnv",
    "D3DDevice_SetTextureState_BorderColor", "D3DDevice_SetTextureState_ColorKeyColor",
    "D3DDevice_SetTextureStageStateNotInline", "D3DDevice_SetTransform", "D3DDevice_SetMaterial",
    "D3DDevice_SetTexture", "D3DDevice_SetPalette", "D3DDevice_SwitchTexture",
    "D3DDevice_SetStreamSource", "D3DDevice_SetIndices", "D3DDevice_SetVertexShader",
    "D3DDevice_SetVertexShaderConstant1Fast", "D3DDevice_SetVertexShaderConstant1",
    "D3DDevice_SetVertexShaderConstant4", "D3DDevice_SetVertexShaderConstantNotInlineFast",
    "D3DDevice_LoadVertexShader", "D3DDevice_SelectVertexShader", "D3DDevice_SetShaderConstantMode",
    "D3DDevice_SetPixelShader", "D3DDevice_SetPixelShaderConstant",
    "D3DDevice_SetViewport", "D3DDevice_SetScissors", "D3DDevice_SetScreenSpaceOffset",
    "D3DDevice_SetRenderTarget", "D3DDevice_SetTile",
};
inline const char* const kRecordedDraws[] = {
    "D3DDevice_DrawVertices", "D3DDevice_DrawIndexedVertices", "D3DDevice_DrawVerticesUP",
    "D3DDevice_Begin", "D3DDevice_End", "D3DDevice_Clear",
};
inline bool NameIs(std::string_view name, const char* const* list, size_t count) {
    if (name.size() > 4 && name.compare(0, 4, "hle_") == 0) name.remove_prefix(4);
    for (size_t i = 0; i < count; ++i)
        if (name == list[i]) return true;
    return false;
}
// name is the HLE body name, e.g. hle_D3DDevice_DrawIndexedVertices
// Every D3DDevice_SetRenderState_<name> setter (CullMode, FrontFace, ZEnable, FillMode, ...)
// writes its methods into the push buffer like the listed calls, so a batch that changes one
// must change it again on every replay. Without them, NCAA 2004's field batch turned culling off
// for the yard-line and hash-mark meshes only in its recording frame; every replay culled them.
inline bool IsRecorded(std::string_view name) {
    std::string_view bare = name;
    if (bare.size() > 4 && bare.compare(0, 4, "hle_") == 0) bare.remove_prefix(4);
    if (bare.rfind("D3DDevice_SetRenderState_", 0) == 0) return true;
    return NameIs(name, kRecorded, sizeof(kRecorded) / sizeof(*kRecorded));
}
inline bool IsDraw(std::string_view name) {
    return NameIs(name, kRecordedDraws, sizeof(kRecordedDraws) / sizeof(*kRecordedDraws));
}
inline bool Active() { return Base() != 0 && !Replaying(); }
inline uint32_t& ReplayBase() { static uint32_t v = 0; return v; }
// where the call currently executing came from: live, capture or replay:<base>
inline const char* SourceTag() {
    static char tag[32];
    if (Base() && !Replaying()) return "capture";
    if (Replaying()) { std::snprintf(tag, sizeof(tag), "replay:%08X", ReplayBase()); return tag; }
    return "live";
}
// State a recorded draw reads from title memory rather than from its arguments (D3D8's deferred
// render and texture states, which the hardware flushes into the push buffer at draw time). When
// set, it is called as a draw is captured and returns what to run around the replayed draw:
// (true) before it, (false) after it; empty when the draw needs nothing. Set by the D3D8 HLE.
using DrawStateFn = std::function<void(bool)>;
inline std::function<DrawStateFn(std::string_view)>& DrawState() {
    static std::function<DrawStateFn(std::string_view)> v;
    return v;
}
inline DrawStateFn CaptureDrawState(std::string_view name, bool draw) {
    return draw && DrawState() ? DrawState()(name) : DrawStateFn{};
}
inline void Capture(std::function<uint32_t(X86Context&)> fn, bool draw) {
    Lists()[Base()].push_back(Call{std::move(fn), draw});
}
// write vals[0..n) where the ABI expects them: registers, or a scratch guest stack
inline void SetupArgs(X86Context& ctx, const Map& m, const uint32_t* vals, int n) {
    if (!Scratch()) Scratch() = ::mem::AllocSystem(4 * (kMaxArgs + 2));
    const uint32_t sp = Scratch();
    ::kernel::W32(sp, 0);  // fake return address
    for (int i = 0; i < n; ++i) {
        if (!m.mapped || m.loc[i] == stack) {
            const uint32_t slot = m.mapped ? m.slot[i] : uint32_t(i);
            ::kernel::W32(sp + 4 + 4 * slot, vals[i]);
        } else {
            ctx.*kReg[m.loc[i]] = vals[i];
        }
    }
    ctx.esp = sp;
}
// argument map of an argument type, for rebuilding the call at replay time
template <class A> struct AbiMap { static constexpr Map map = Map{}; };
template <class S> struct AbiMap<Args<S>> { static constexpr Map map = S::map; };

// Guest copies made by Snapshot, per recorded buffer base; freed when that base re-records.
inline std::unordered_map<uint32_t, std::vector<uint32_t>>& Owned() {
    static std::unordered_map<uint32_t, std::vector<uint32_t>> v;
    return v;
}
// The hardware copies a state call's data into the push buffer when it is recorded, so a
// replay sees the values from record time. Calls that pass that data by pointer (matrices,
// constants, viewport, material, rects, user vertex data) would otherwise be re-read at
// replay time from buffers the title has since reused. Copy the pointed-to bytes into a
// private guest allocation and capture that address instead. Resource handles (textures,
// vertex/index buffers, surfaces, shaders) stay by reference, as on the hardware.
// `vals` holds the logical arguments in the HLE body's a[] order.
inline void Snapshot(std::string_view name, uint32_t* vals, int n) {
    if (name.size() > 4 && name.compare(0, 4, "hle_") == 0) name.remove_prefix(4);
    int arg = -1;
    uint64_t size = 0;
    auto v = [&](int i) -> uint64_t { return i < n ? vals[i] : 0; };
    if (name == "D3DDevice_SetTransform") { arg = 1; size = 64; }
    else if (name == "D3DDevice_SetMaterial") { arg = 0; size = 17 * 4; }
    else if (name == "D3DDevice_SetViewport") { arg = 0; size = 6 * 4; }
    else if (name == "D3DDevice_SetVertexShaderConstant1Fast" ||
             name == "D3DDevice_SetVertexShaderConstant1") { arg = 1; size = 16; }
    else if (name == "D3DDevice_SetVertexShaderConstant4") { arg = 1; size = 64; }
    else if (name == "D3DDevice_SetVertexShaderConstantNotInlineFast") { arg = 1; size = v(2) * 4; }
    else if (name == "D3DDevice_SetPixelShaderConstant") { arg = 1; size = v(2) * 16; }
    else if (name == "D3DDevice_SetScissors") { arg = 2; size = v(0) * 16; }
    else if (name == "D3DDevice_Clear") { arg = 1; size = v(0) * 16; }
    else if (name == "D3DDevice_DrawVerticesUP") { arg = 2; size = v(1) * v(3); }
    if (arg < 0 || arg >= n || vals[arg] == 0 || size == 0 || size > (1u << 20)) return;
    const uint32_t copy = ::mem::AllocSystem(uint32_t(size));
    if (!copy) return;
    std::memcpy(::kernel::HostPtr(copy), ::kernel::HostPtr(vals[arg]), size_t(size));
    Owned()[Base()].push_back(copy);
    vals[arg] = copy;
}
}  // namespace rec
}  // namespace hle

// S::map is the function's map and A its argument type: plain stack arguments unless the image maps the name
#define HLE_ABI_(S, A, text, declared, counted)                                                \
    struct S {                                                                                 \
        static constexpr ::hle::Map map = ::hle::Find(text, declared);                         \
    };                                                                                         \
    static_assert(counted, "[abi] " text " does not have the argument count of the function"); \
    using A = std::conditional_t<S::map.mapped, ::hle::Args<S>, ::kernel::Args>;

#define HLE_BODY_(fn, guest, A, pops, nargs)                                         \
    static uint32_t fn(X86Context& ctx, const A& a);                                 \
    X86_FUNC(guest) {                                                                \
        (void)base;                                                                  \
        A args{ctx};                                                                 \
        if ((nargs) > 0 && ::hle::rec::Active() && ::hle::rec::IsRecorded(#fn)) {    \
            uint32_t vals[::hle::kMaxArgs] = {};                                     \
            const int n = (nargs) < ::hle::kMaxArgs ? (nargs) : ::hle::kMaxArgs;     \
            for (int i = 0; i < n; ++i) vals[i] = args[i];                           \
            ::hle::rec::Snapshot(#fn, vals, n);                                      \
            const bool draw_ = ::hle::rec::IsDraw(#fn);                              \
            ::hle::rec::Capture(                                                    \
                [vals, n, st = ::hle::rec::CaptureDrawState(#fn, draw_)](X86Context& c) -> uint32_t { \
                    ::hle::rec::SetupArgs(c, ::hle::rec::AbiMap<A>::map, vals, n);   \
                    A a2{c};                                                         \
                    if (st) st(true);                                                \
                    const uint32_t r_ = fn(c, a2);                                   \
                    if (st) st(false);                                               \
                    return r_;                                                       \
                },                                                                   \
                draw_);                                                              \
            ::kernel::Return(ctx, 0, pops);                                          \
            return;                                                                  \
        }                                                                            \
        uint32_t r = fn(ctx, args);                                                  \
        ::kernel::Return(ctx, r, pops);                                              \
    }                                                                                \
    static uint32_t fn([[maybe_unused]] X86Context& ctx, [[maybe_unused]] const A& a)

// Host implementation of a guest function: the strong definition replaces the recompiled weak one.
// a[i] is API argument i.
#define HLE_STDCALL(name, nargs)                                                \
    HLE_ABI_(hle_abi_##name, hle_args_##name, #name, ::hle::Map{},              \
             !hle_abi_##name::map.mapped || hle_abi_##name::map.n == (nargs))   \
    HLE_BODY_(hle_##name, GUEST(name), hle_args_##name,                         \
              hle_abi_##name::map.mapped ? hle_abi_##name::map.pops : (nargs), (nargs))

// __fastcall: first two arguments in ecx and edx, the rest on the stack
#define HLE_FASTCALL(name, stack_args)                                                                   \
    HLE_ABI_(hle_abi_##name, hle_args_##name, #name, ::hle::Fastcall(stack_args),                        \
             hle_abi_##name::map.n == 2 + (stack_args) || (hle_abi_##name::map.n == 1 && !(stack_args))) \
    HLE_BODY_(hle_##name, GUEST(name), hle_args_##name, hle_abi_##name::map.pops, 2 + (stack_args))

// __cdecl: the caller pops the arguments
#define HLE_CDECL(name)                                                       \
    HLE_ABI_(hle_abi_##name, hle_args_##name, #name, ::hle::Map{}, true)      \
    HLE_BODY_(hle_##name, GUEST(name), hle_args_##name, hle_abi_##name::map.mapped ? hle_abi_##name::map.pops : 0, 0)

// Runs before the recompiled function, which then sees its arguments untouched
#define HLE_WRAP_(fn, guest, orig, A)                \
    X86_EXTERN_FUNC(orig);                           \
    static void fn(X86Context& ctx, const A& a);     \
    X86_FUNC(guest) {                                \
        fn(ctx, A{ctx});                             \
        orig(ctx, base);                             \
    }                                                \
    static void fn([[maybe_unused]] X86Context& ctx, [[maybe_unused]] const A& a)
#define HLE_WRAP(name, nargs)                                                   \
    HLE_ABI_(hle_abi_##name, hle_args_##name, #name, ::hle::Map{},              \
             !hle_abi_##name::map.mapped || hle_abi_##name::map.n == (nargs))   \
    HLE_WRAP_(hle_##name, GUEST(name), GUEST_ORIG(name), hle_args_##name)

// Calls a guest function by name with its API arguments: GUEST_CALL(name, ctx, {a, b})
#define GUEST_CALL(name, ctx, ...)                                                           \
    ([&]() -> uint32_t {                                                                     \
        static constexpr ::hle::Map map_ = ::hle::Find(#name);                               \
        if constexpr (!map_.mapped) return ::kernel::CallGuest(ctx, SYM(name), __VA_ARGS__); \
        else return ::hle::Call(ctx, SYM(name), map_, __VA_ARGS__);                          \
    }())

// float arguments
template <class A>
inline float ArgF(const A& a, int i) {
    uint32_t v = a[i];
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
inline float GF(uint32_t va) {
    float f;
    std::memcpy(&f, ::kernel::HostPtr(va), 4);
    return f;
}
