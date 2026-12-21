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
#include <fstream>
#include <string>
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

bool EnvSet(const char* name) {
    const char* v = std::getenv(name);
    return v && *v;
}

// the machine's maker, product and version, as its firmware (SMBIOS) names them
struct Product {
    std::string vendor, name, version;
};

#if defined(_WIN32)
std::string BiosValue(const wchar_t* value) {
    wchar_t buf[256]{};
    DWORD size = sizeof buf - sizeof(wchar_t);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\BIOS", value, RRF_RT_REG_SZ, nullptr, buf, &size) !=
        ERROR_SUCCESS)
        return {};
    char out[512]{};
    WideCharToMultiByte(CP_UTF8, 0, buf, -1, out, int(sizeof out) - 1, nullptr, nullptr);
    return out;
}
Product ReadProduct() { return {BiosValue(L"SystemManufacturer"), BiosValue(L"SystemProductName"), BiosValue(L"SystemVersion")}; }
#else
std::string DmiValue(const char* name) {
    std::ifstream f(std::string("/sys/class/dmi/id/") + name);
    std::string v;
    std::getline(f, v);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\r')) v.pop_back();
    return v;
}
Product ReadProduct() { return {DmiValue("sys_vendor"), DmiValue("product_name"), DmiValue("product_version")}; }
#endif

// PC handhelds by their firmware's names (vendor, product or version), kept as data: one word that names the line
constexpr const char* kHandhelds[] = {"ROG Ally", "Legion Go", "Claw", "AYANEO", "AYA NEO", "OneXPlayer", "ONEXPLAYER"};

bool IsHandheld(const Product& p) {
    for (const char* h : kHandhelds)
        for (const std::string* s : {&p.vendor, &p.name, &p.version})
            if (s->find(h) != std::string::npos) return true;
    return false;
}

Device Detect() {
    const Product p = ReadProduct();
    // Steam sets SteamDeck=1 on a Deck; its firmware says Valve, Jupiter (LCD) or Galileo (OLED)
    const bool deck = EnvIs("SteamDeck", "1") || (p.vendor == "Valve" && (p.name == "Jupiter" || p.name == "Galileo"));
    // a gamescope session: the Deck's Gaming Mode and the same on other handhelds and TV boxes
    const bool gamescope = EnvIs("XDG_CURRENT_DESKTOP", "gamescope") || EnvSet("GAMESCOPE_WAYLAND_DISPLAY");
    const bool big_picture = EnvIs("SteamGamepadUI", "1") || EnvIs("SteamTenfoot", "1");
    const bool handheld = IsHandheld(p);
    Device d = Device::Desktop;
    if (deck) d = gamescope ? Device::DeckGaming : Device::DeckDesktop;
    else if (handheld && (gamescope || big_picture)) d = Device::Handheld;
#if defined(_WIN32)
    else if (handheld) d = Device::Handheld;  // a Windows handheld: the same pad-first menu as the Deck's Gaming Mode
#endif
    else if (gamescope || big_picture) d = Device::Tv;
    LOGR("device: %s (product \"%s\" \"%s\" \"%s\"%s%s%s%s)", DeviceName(d), p.vendor.c_str(), p.name.c_str(),
         p.version.c_str(), EnvIs("SteamDeck", "1") ? ", SteamDeck=1" : "", gamescope ? ", gamescope" : "",
         big_picture ? ", Big Picture" : "", handheld ? ", a known handheld" : "");
    return d;
}

}  // namespace

const char* DeviceName(Device d) {
    switch (d) {
    case Device::Tv: return "TV / Big Picture";
    case Device::DeckGaming: return "Steam Deck, Gaming Mode";
    case Device::DeckDesktop: return "Steam Deck, Desktop Mode";
    case Device::Handheld: return "Handheld";
    default: return "Desktop";
    }
}

Device DetectedDevice() {
    static const Device d = Detect();
    return d;
}

Device ActiveDevice() {
    const std::string& m = Get().interface_mode;
    if (m == "desktop") return Device::Desktop;
    if (m == "tv") return Device::Tv;
    if (m == "handheld") {
        const Device d = DetectedDevice();
        return d == Device::DeckGaming || d == Device::DeckDesktop ? Device::DeckGaming : Device::Handheld;
    }
    return DetectedDevice();
}

bool PadFirst(Device d) { return d == Device::DeckGaming || d == Device::Handheld; }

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
    // Steam sets SteamTenfoot=1 in Big Picture and the Deck's game mode; a Deck is the detected device (Detect)
    hw.steam_deck = DetectedDevice() == Device::DeckGaming || DetectedDevice() == Device::DeckDesktop;
    hw.big_picture = EnvIs("SteamTenfoot", "1") || EnvIs("SteamGamepadUI", "1");
    static const char* kKinds[] = {"unknown", "discrete", "integrated", "software"};
    LOGR("hardware: GPU %s (%s, %llu MiB), %llu MiB RAM, %u threads, display %ux%u at %.0f Hz%s%s", hw.gpu_name.c_str(),
         kKinds[int(hw.gpu)], (unsigned long long)hw.gpu_mib, (unsigned long long)hw.ram_mib, hw.cpus, hw.display_w,
         hw.display_h, double(hw.refresh), hw.steam_deck ? ", Steam Deck" : "", hw.big_picture ? ", Big Picture" : "");
    return hw;
}

}  // namespace app
