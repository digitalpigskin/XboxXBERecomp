#pragma once
#include <atomic>
#include <cstdint>
#include <memory>

#include "gpu/state.h"

namespace gpu {

// D3DCLEAR flags as the XDK defines them
enum : uint32_t {
    kClearTarget = 0xF0,  // ARGB channels
    kClearZ = 0x01,
    kClearStencil = 0x02,
};

class Backend {
public:
    virtual ~Backend() = default;
    // the title's back buffer size, the output window may differ
    virtual bool Init(uint32_t width, uint32_t height) = 0;
    // rects: count D3DRECTs (4 x int32), null for the whole viewport
    virtual void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                       uint32_t stencil) = 0;
    // indices: the title's 16 bit indices, null for non indexed draws, then start is the first vertex
    virtual void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) = 0;
    virtual void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
                      uint32_t dst_points_va) = 0;
    virtual void Present(const Surface& front) = 0;
    // the CPU is about to touch this resource's memory: write GPU results back first. size: the surface's bytes in
    // guest memory, 0 when unknown; a read-back that would write more than size is refused
    virtual void Sync(uint32_t data_va, uint32_t size) = 0;
    // a lock that does not wait for the GPU (NOOVERWRITE): a result a frame or two old is what the console gives too
    virtual void SyncLate(uint32_t data_va, uint32_t size) = 0;
    // SyncLate in two for the render thread: DeliverLate (any thread) writes the newest finished copy to guest memory,
    // false when there is none recent; RecordLate (in order with the draws) starts a copy for a later lock
    virtual bool DeliverLate(uint32_t /*data_va*/, uint32_t /*size*/) { return false; }
    virtual void RecordLate(uint32_t) {}
    virtual void Flush() = 0;
    virtual void SetGamma(const uint8_t* ramp /*3 x 256*/) = 0;
    // D3D8 visibility tests (occlusion queries). The default is to do nothing:
    // a backend that cannot report keeps the title's result polls pending.
    // visibility tests: draws count passing pixels while kMCountEnable is set; ClearReport forgets the counted
    // draws, GetReport writes the 16-byte report (time, count, then 0 for done) once the GPU is past them
    virtual void VisibilityClear() {}
    virtual void VisibilityBegin() {}
    virtual void VisibilityEnd() {}
    virtual void VisibilityReport(uint32_t /*guest_addr*/, uint32_t /*test_index*/) {}
    // true when VisibilityReport returns without waiting on the GPU and writes the report once it is done, so a
    // caller on another thread need not wait for it either (XBE_VIS_ASYNC)
    virtual bool VisibilityAsync() const { return false; }
    // the frame target is drawn app::AspectWiden() wider for an ultrawide output (Hor+): the XDK layer then moves the
    // title's horizontal centre to the widened frame's centre. False draws the console's width and moves nothing.
    // Asked of the backend CreateBackend made, once, before the render thread's wrapper takes it.
    virtual bool WidensFrame() const { return true; }

    // the XDK's fences and busy checks against the render thread; a backend that draws at once is never behind
    virtual uint32_t Fence() { return ++fence_; }
    virtual bool FencePending(uint32_t) { return false; }
    virtual void WaitFence(uint32_t) {}
    virtual bool Busy(uint32_t /*resource*/) { return false; }
    virtual void WaitResource(uint32_t /*resource*/) {}

private:
    uint32_t fence_ = 0;
};

// the renderer the host chose (app::ActiveRenderer): Vulkan off Windows; Windows builds both and the settings
// pick one (gpu/backend_select.cpp)
std::unique_ptr<Backend> CreateBackend();
std::unique_ptr<Backend> CreateVulkanBackend();  // gpu/vulkan.cpp
std::unique_ptr<Backend> CreateD3D12Backend();   // gpu/d3d12.cpp
bool D3D12Available();                           // a Direct3D 12 device can be made (gpu/d3d12.cpp)
// the same backend driven from a thread of its own: calls return once recorded
std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner);

// perf diagnostic: the title's thread recording for the render thread, and waiting on it
inline std::atomic<uint64_t> g_perf_capture_ns{0}, g_perf_wait_ns{0}, g_perf_waits{0};
// GPU busy time since the start, from the timestamps around every submitted segment (app/last_game.h); stays 0 where
// the queue has none
inline std::atomic<uint64_t> g_gpu_busy_ns{0};
inline std::atomic<uint64_t> g_perf_sendstate_ns{0};  // of the capture time: state deltas + header copies per command
inline std::atomic<uint64_t> g_perf_hle_ns{0};        // title time inside the XDK draw calls (Walk, state, backend)
inline std::atomic<uint64_t> g_perf_wait_kind_ns[6];  // read-back, resource, fence, flush, copy, next frame
inline std::atomic<uint64_t> g_perf_sync_late{0}, g_perf_sync_block{0};  // read-backs the title waited for, by cause

// F3: save the next frame, every draw and target, under diag::CaptureDir
inline std::atomic<bool> g_capture{false};

}  // namespace gpu
