// gpu::CreateBackend: the renderer the host chose. Off Windows it is always Vulkan; the Windows SDL host
// builds Vulkan and Direct3D 12 and takes the one app::ActiveRenderer names (main_sdl.cpp settles it at
// start, falling back to the other when the chosen one cannot start); the Win32 host builds only D3D12.
#include "app/app.h"
#include "gpu/backend.h"

namespace gpu {

std::unique_ptr<Backend> CreateBackend() {
#if defined(_WIN32) && defined(XBE_HOST_SDL)
    return app::ActiveRenderer() == app::Renderer::D3D12 ? CreateD3D12Backend() : CreateVulkanBackend();
#elif defined(_WIN32)
    return CreateD3D12Backend();
#else
    return CreateVulkanBackend();
#endif
}

}  // namespace gpu
