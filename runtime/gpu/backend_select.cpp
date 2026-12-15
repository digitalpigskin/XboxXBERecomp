// gpu::CreateBackend: the renderer the host chose. Off Windows it is always Vulkan; Windows builds Vulkan and
// Direct3D 12 and takes the one app::ActiveRenderer names (main_sdl.cpp settles it at start, falling back to
// the other when the chosen one cannot start).
#include "app/app.h"
#include "gpu/backend.h"

namespace gpu {

std::unique_ptr<Backend> CreateBackend() {
#ifdef _WIN32
    return app::ActiveRenderer() == app::Renderer::D3D12 ? CreateD3D12Backend() : CreateVulkanBackend();
#else
    return CreateVulkanBackend();
#endif
}

}  // namespace gpu
