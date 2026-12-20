#pragma once
#include <cstdint>
#include <functional>

namespace audio {

constexpr uint32_t kRate = 48000;

// the platform output pulls interleaved stereo float frames from render
void StartOutput(std::function<void(float* out, uint32_t frames)> render);
// the in-game panel: silence goes out and the mixer isn't pulled, so the game's sound carries on from where it was
void SetPaused(bool paused);

}  // namespace audio
