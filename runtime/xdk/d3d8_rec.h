#pragma once
// Host-side record/replay of the title's push-buffer batches.
//
// The field/stadium batches record their draws once into one of the title's own
// buffers (0x23CD0 redirects the push context, 0x23D40 ends the recording) and
// replay them every later frame (0x222950 -> 0x23A30). The recomp HLEs D3D8 at
// the API level, so the recorded buffer never receives method words and the
// replay's segment records are never consumed. Instead, while a batch records,
// every state or draw call is appended to a host list keyed by the guest
// buffer's base address; the batch's replay call runs that list in order.
// Arguments are kept as guest addresses, so vertex, index and texture data are
// read again at replay time, as the hardware would.
#include <cstdint>
#include <functional>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "kernel/kernel.h"
#include "xdk/d3d8.h"
#include "xdk/hle.h"


namespace d3d {

inline void RecBegin(uint32_t base) {
    std::lock_guard<std::recursive_mutex> lock(d3d::Lock());
    hle::rec::Base() = base;
    if (base) {
        hle::rec::Lists()[base].clear();
        for (uint32_t copy : hle::rec::Owned()[base]) ::mem::FreeSystem(copy);
        hle::rec::Owned()[base].clear();
    }
}
inline void RecEnd(uint32_t base) {
    std::lock_guard<std::recursive_mutex> lock(d3d::Lock());
    (void)base;
    hle::rec::Base() = 0;
}
// runs the list for `base` in order; false when nothing was ever recorded for it
inline bool RecReplay(X86Context& ctx, uint32_t base, uint32_t* calls, uint32_t* draws) {
    std::lock_guard<std::recursive_mutex> lock(d3d::Lock());
    uint32_t ncalls = 0, ndraws = 0;
    auto& lists = hle::rec::Lists();
    auto it = lists.find(base);
    if (base && it != lists.end() && !it->second.empty()) {
        hle::rec::Replaying() = true;
        hle::rec::ReplayBase() = base;
        const uint32_t saved[8] = {ctx.eax, ctx.ecx, ctx.edx, ctx.ebx,
                                   ctx.esi, ctx.edi, ctx.ebp, ctx.esp};
        for (hle::rec::Call& c : it->second) {
            c.fn(ctx);
            ++ncalls;
            if (c.draw) ++ndraws;
        }
        ctx.eax = saved[0]; ctx.ecx = saved[1]; ctx.edx = saved[2]; ctx.ebx = saved[3];
        ctx.esi = saved[4]; ctx.edi = saved[5]; ctx.ebp = saved[6]; ctx.esp = saved[7];
        hle::rec::Replaying() = false;
        if (calls) *calls = ncalls;
        if (draws) *draws = ndraws;
        return true;
    }
    if (calls) *calls = 0;
    if (draws) *draws = 0;
    return false;
}

}  // namespace d3d
