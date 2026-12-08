#pragma once
#include <cstdint>
#include <mutex>

#include "gpu/state.h"

struct X86Context;

namespace d3d {

// read-only: the XDK entry points write it and mark what they wrote for the render thread (gpu::State::Mark)
const gpu::State& State();
std::recursive_mutex& Lock();

// Host-side record/replay of the title's push-buffer batches lives in xdk/d3d8_rec.h
// (d3d::RecBegin / RecEnd / RecReplay, keyed by the guest buffer base address).

}  // namespace d3d
