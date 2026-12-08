// XBE_VK_GATE_CAPTURE: a guest-side hook can ask the render thread to treat the
// current frame as the step-capture target (log its draws and save its front).
#pragma once
#include <atomic>
namespace gpu {
extern std::atomic<bool> g_gateShot;
inline void RequestGateShot() { g_gateShot.store(true, std::memory_order_release); }
inline bool TakeGateShot() { return g_gateShot.exchange(false, std::memory_order_acq_rel); }
inline bool PeekGateShot() { return g_gateShot.load(std::memory_order_acquire); }
}
