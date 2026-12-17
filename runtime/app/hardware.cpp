// What the machine has, for recommending settings before the game starts (a launcher's first run, Detect again).
// Read locally and only logged: nothing is sent anywhere.
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <SDL3/SDL.h>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "app/app.h"
#include "core/log.h"

namespace app {
namespace {

uint64_t RamMiB() {
#if defined(_WIN32)
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    return GlobalMemoryStatusEx(&m) ? m.ullTotalPhys >> 20 : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && size > 0 ? (uint64_t(pages) * uint64_t(size)) >> 20 : 0;
#endif
}

// The best graphics device Vulkan lists (a discrete one first), from a short-lived instance of its own: the
// renderer hasn't started yet. Its memory is the largest device-local heap; on an integrated GPU that heap is
// shared with the system.
void ReadGpu(Hardware& hw) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
#if defined(__APPLE__)
    ci.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
#endif
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ci, nullptr, &instance) != VK_SUCCESS) return;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devices(n);
    if (n) vkEnumeratePhysicalDevices(instance, &n, devices.data());
    auto rank = [](VkPhysicalDeviceType t) {
        switch (t) {
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 3;
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 2;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 1;
        default: return 0;
        }
    };
    int best = -1;
    for (VkPhysicalDevice d : devices) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(d, &p);
        if (rank(p.deviceType) <= best) continue;
        best = rank(p.deviceType);
        VkPhysicalDeviceMemoryProperties m{};
        vkGetPhysicalDeviceMemoryProperties(d, &m);
        uint64_t heap = 0;
        for (uint32_t i = 0; i < m.memoryHeapCount; i++)
            if (m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) heap = std::max<uint64_t>(heap, m.memoryHeaps[i].size);
        hw.gpu = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU     ? Hardware::Gpu::Discrete
                 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? Hardware::Gpu::Integrated
                 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU            ? Hardware::Gpu::Software
                                                                          : Hardware::Gpu::Unknown;
        hw.gpu_name = p.deviceName;
        hw.gpu_mib = heap >> 20;
    }
    vkDestroyInstance(instance, nullptr);
}

bool EnvIs(const char* name, const char* value) {
    const char* v = std::getenv(name);
    return v && std::strcmp(v, value) == 0;
}

}  // namespace

Hardware DetectHardware() {
    Hardware hw;
    ReadGpu(hw);
    hw.ram_mib = RamMiB();
    hw.cpus = std::thread::hardware_concurrency();
    if (const SDL_DisplayMode* m = SDL_GetCurrentDisplayMode(SDL_GetPrimaryDisplay())) {
        const float density = m->pixel_density > 0 ? m->pixel_density : 1.0f;
        hw.display_w = uint32_t(float(m->w) * density + 0.5f);
        hw.display_h = uint32_t(float(m->h) * density + 0.5f);
        hw.refresh = m->refresh_rate;
    }
    // Steam sets these: SteamDeck=1 on a Steam Deck, SteamTenfoot=1 in Big Picture and the Deck's game mode
    hw.steam_deck = EnvIs("SteamDeck", "1");
    hw.big_picture = EnvIs("SteamTenfoot", "1") || EnvIs("SteamGamepadUI", "1");
    static const char* kKinds[] = {"unknown", "discrete", "integrated", "software"};
    LOGR("hardware: GPU %s (%s, %llu MiB), %llu MiB RAM, %u threads, display %ux%u at %.0f Hz%s%s", hw.gpu_name.c_str(),
         kKinds[int(hw.gpu)], (unsigned long long)hw.gpu_mib, (unsigned long long)hw.ram_mib, hw.cpus, hw.display_w,
         hw.display_h, double(hw.refresh), hw.steam_deck ? ", Steam Deck" : "", hw.big_picture ? ", Big Picture" : "");
    return hw;
}

}  // namespace app
