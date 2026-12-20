// The host on Linux: SDL3 window, event loop and boot; the game is described
// by app::kGame exactly as on Windows (app/main.cpp). The whole file is the
// non-Windows counterpart of main.cpp and defines the same app:: symbols, so
// exactly one of the two is ever linked (see cmake/XbeRecomp.cmake).

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>

#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstring>
#include <string>
#include <thread>

#if defined(_WIN32)
// Windows: SDL_main.h supplies WinMain for the
// WIN32-subsystem executable and calls main() below.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <timeapi.h>
#include <cwchar>
#include <SDL3/SDL_main.h>
#else
#include <sys/prctl.h>
#include <unistd.h>
#include <ucontext.h>
#endif

#include "app/app.h"
#include "app/platform.h"
#include "core/input.h"
#include "core/log.h"
#include "gpu/backend.h"  // gpu::g_capture (F3)
#include "gpu/vulkan.h"
#include "image_symbols.h"
#include "audio/audio.h"
#include "kernel/kernel.h"
#include "kernel/memory.h"

namespace app {

namespace {

SDL_Window* g_window = nullptr;
char** g_argv = nullptr;
int g_argc = 0;
// Written on the window thread (creation, resize events, ApplyNow), read on
// any thread: SDL video calls belong to the main thread, guest threads do not.
std::atomic<uint32_t> g_client_w{0}, g_client_h{0};
std::atomic<bool> g_focus{false};
std::atomic<bool> g_imgui_vulkan{false};
// Cross-thread requests to the window thread, mirroring main.cpp's
// kApplyDisplay / kOpenWindow window messages.
Uint32 g_apply_event = 0, g_open_event = 0;

std::string Narrow(const wchar_t* wide) {
    std::string out;
    if (!wide) return out;
#if defined(_WIN32)
    // wchar_t is UTF-16 on Windows
    int n = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
    if (n > 1) {
        out.resize(size_t(n - 1));
        WideCharToMultiByte(CP_UTF8, 0, wide, -1, out.data(), n, nullptr, nullptr);
    }
    return out;
#endif
    for (const wchar_t* p = wide; *p; p++) {
        char32_t c = char32_t(*p);  // wchar_t is one UTF-32 code unit on Linux
        if (c < 0x80) {
            out += char(c);
        } else if (c < 0x800) {
            out += char(0xC0 | (c >> 6));
            out += char(0x80 | (c & 0x3F));
        } else if (c < 0x10000) {
            out += char(0xE0 | (c >> 12));
            out += char(0x80 | ((c >> 6) & 0x3F));
            out += char(0x80 | (c & 0x3F));
        } else {
            out += char(0xF0 | (c >> 18));
            out += char(0x80 | ((c >> 12) & 0x3F));
            out += char(0x80 | ((c >> 6) & 0x3F));
            out += char(0x80 | (c & 0x3F));
        }
    }
    return out;
}

bool Relaunched() {
    for (int i = 1; i < g_argc; i++)
        if (g_argv[i] && std::strstr(g_argv[i], "--relaunched")) return true;
    return false;
}

// D11: window thread only. SDL_GetMouseState is main-thread-only, so it is sampled
// here, in the event loop, and handed to the game's GameInfo::mouse; guest polling
// threads read the game's cache and never call SDL_GetMouseState themselves.
void CacheMouseState() {
    if (!app::kGame.mouse) return;
    float x = 0.0f, y = 0.0f;
    SDL_MouseButtonFlags buttons = SDL_GetMouseState(&x, &y);
    app::kGame.mouse(x, y, (buttons & SDL_BUTTON_MASK(SDL_BUTTON_RIGHT)) != 0,
                     (buttons & SDL_BUTTON_MASK(SDL_BUTTON_MIDDLE)) != 0);
}

void CacheClientSize() {
    if (!g_window) return;
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(g_window, &w, &h);
    g_client_w = uint32_t(std::max(w, 0));
    g_client_h = uint32_t(std::max(h, 0));
}

// F3, as on Windows: dump every guest thread's stack and capture the frame.
void DumpThreads() {
    gpu::g_capture = true;
    for (auto& t : kernel::Threads())
        if (t->ctx) {
            LOGI("thread %X", t->id);
            kernel::LogGuestStack(*t->ctx, 32);
        }
}

// No minidump on Linux: the guest registers and return addresses go to the
// log, then the process dies with the signal, as the Windows filter leaves
// it to the system after writing its dump.
// No minidump on Linux: the guest registers and return addresses go to the
// log, then the process dies with the signal, as the Windows filter leaves
// it to the system after writing its dump. The fault address is logged too:
// a guest register dump alone cannot say whether a bad pointer is guest
// memory (and therefore the title's own fault) or a host pointer the runtime
// handed back, and two of this port's early crashes needed that distinction.
// A guest address is printed as its offset into the 4 GB guest reservation.
// Requires SA_SIGINFO, so it is installed with sigaction below rather than
// std::signal.
// Stop signals. SDL turns SIGTERM/SIGINT into SDL_EVENT_QUIT, which the window loop handles.
// Once, in a 100-minute headless run, that took 12 s. This handler chains to SDL's and notes the
// time. A watchdog exits the process if the quit has not been handled 3 s later, logging how long
// ago the window loop last turned over (stale: the loop was blocked; fresh: no quit event came).
std::atomic<int64_t> g_loop_at{0};
#if defined(_WIN32)
int64_t MonoNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// No POSIX stop signals on Windows: closing the window is SDL_EVENT_QUIT.
void InstallStopWatchdog() {}

// As main.cpp's filter: the guest registers and return addresses go to the log, the fault
// address is named as guest or host, and a minidump goes to CrashDumps beside the exe.
LONG WINAPI CrashFilter(EXCEPTION_POINTERS* e) {
    if (e && e->ExceptionRecord) {
        auto* r = e->ExceptionRecord;
        LOGE("exception %08lX at %p", r->ExceptionCode, r->ExceptionAddress);
        if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(r->ExceptionInformation[1]);
            const uint8_t* base = mem::Base();
            if (base && p >= base && p < base + (size_t{1} << 32))
                LOGE("  %s guest address %08X (host %p)", r->ExceptionInformation[0] ? "write" : "read",
                     uint32_t(p - base), static_cast<const void*>(p));
            else
                LOGE("  %s host %p", r->ExceptionInformation[0] ? "write" : "read", static_cast<const void*>(p));
        }
    }
    if (kernel::Thread* t = kernel::Current(); t && t->ctx) {
        LOGE("on guest thread %X", t->id);
        kernel::LogGuestStack(*t->ctx, 256);
    }
    std::filesystem::path dir = ExeDir() / "CrashDumps";
    CreateDirectoryW(dir.c_str(), nullptr);
    SYSTEMTIME st;
    GetLocalTime(&st);
    wchar_t name[64];
    swprintf(name, 64, L"%ls.%04u.%02u.%02u_%02u.%02u.%02u.dmp", kGame.name, st.wYear, st.wMonth, st.wDay, st.wHour,
             st.wMinute, st.wSecond);
    HANDLE f = CreateFileW((dir / name).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f != INVALID_HANDLE_VALUE) {
        MINIDUMP_EXCEPTION_INFORMATION info{GetCurrentThreadId(), e, FALSE};
        MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                          MINIDUMP_TYPE(MiniDumpWithDataSegs | MiniDumpWithHandleData | MiniDumpWithThreadInfo |
                                        MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory),
                          e ? &info : nullptr, nullptr, nullptr);
        CloseHandle(f);
    }
    logx::Flush();
    return EXCEPTION_CONTINUE_SEARCH;
}
#else
struct sigaction g_prev_stop[2];
std::atomic<int64_t> g_stop_at{0};
std::atomic<int> g_stop_sig{0};
int64_t MonoNs() {
    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);  // async-signal-safe
    return int64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}
void StopHandler(int sig) {
    int64_t zero = 0;
    if (g_stop_at.compare_exchange_strong(zero, MonoNs())) g_stop_sig.store(sig);
    const struct sigaction& prev = g_prev_stop[sig == SIGINT ? 1 : 0];
    if (prev.sa_handler != SIG_DFL && prev.sa_handler != SIG_IGN) prev.sa_handler(sig);
    else if (prev.sa_handler == SIG_DFL) _exit(128 + sig);
}
void InstallStopWatchdog() {
    struct sigaction sa{};
    sa.sa_handler = &StopHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGTERM, &sa, &g_prev_stop[0]);
    sigaction(SIGINT, &sa, &g_prev_stop[1]);
    std::thread([] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const int64_t at = g_stop_at.load();
            if (!at || MonoNs() - at < 3000000000) continue;
            LOGE("quit: signal %d not handled after 3 s (window loop last turned over %.1f s ago); exiting",
                 g_stop_sig.load(), double(MonoNs() - g_loop_at.load()) / 1e9);
            kernel::Shutdown(0);
        }
    }).detach();
}

void CrashHandler(int sig, siginfo_t* info, void* uc) {
    const void* at = info ? info->si_addr : nullptr;
    const uint8_t* base = mem::Base();
    if (at && base) {
        const uint8_t* p = static_cast<const uint8_t*>(at);
        if (p >= base && p < base + (size_t{1} << 32))
            LOGE("fault at guest address %08X (host %p)", uint32_t(p - base), at);
    }
    if (uc) LOGE("host faulting instruction %p", reinterpret_cast<void*>(uintptr_t(reinterpret_cast<ucontext_t*>(uc)->uc_mcontext.gregs[REG_RIP])));
    if (kernel::Thread* t = kernel::Current(); t && t->ctx) {
        LOGE("signal %d on guest thread %X", sig, t->id);
        kernel::LogGuestStack(*t->ctx, 256);
    } else {
        LOGE("signal %d", sig);
    }
    logx::Flush();
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigaction(sig, &dfl, nullptr);
    std::raise(sig);
    _exit(128 + sig);
}
#endif  // defined(_WIN32)

// Window thread only: put the settings' display mode on the SDL window.
// Visibility is preserved: a window held back for a splash or handover
// stays hidden until OpenGameWindow shows it.
void ApplyNow() {
    if (!g_window) return;
    const Settings& s = Get();
    Mode out = Output();
    platform::Size desk = platform::DesktopSize();
    bool hidden = (SDL_GetWindowFlags(g_window) & SDL_WINDOW_HIDDEN) != 0;
    const char* mode_name = s.display_mode == DisplayMode::Fullscreen ? "fullscreen"
                            : s.display_mode == DisplayMode::Borderless ? "borderless" : "windowed";
    bool mode_set = true;
    if (s.display_mode == DisplayMode::Fullscreen) {
        SDL_DisplayMode mode{};
        mode.w = int(s.width ? s.width : desk.width);
        mode.h = int(s.height ? s.height : desk.height);
        mode_set = SDL_SetWindowFullscreenMode(g_window, (s.width && s.height) ? &mode : nullptr);
        SDL_SetWindowFullscreen(g_window, true);
    } else if (s.display_mode == DisplayMode::Borderless) {
        SDL_SetWindowFullscreen(g_window, false);
        SDL_SetWindowBordered(g_window, false);
        SDL_Rect bounds{};
        if (SDL_GetDisplayBounds(SDL_GetDisplayForWindow(g_window), &bounds)) {
            SDL_SetWindowPosition(g_window, bounds.x, bounds.y);
            SDL_SetWindowSize(g_window, bounds.w, bounds.h);
        } else {
            SDL_SetWindowSize(g_window, int(desk.width), int(desk.height));
        }
    } else {  // Windowed
        SDL_SetWindowFullscreen(g_window, false);
        SDL_SetWindowBordered(g_window, true);
        SDL_SetWindowSize(g_window, int(std::max(out.width, 1u)), int(std::max(out.height, 1u)));
        SDL_SetWindowPosition(g_window, SDL_WINDOWPOS_CENTERED_DISPLAY(SDL_GetDisplayForWindow(g_window)),
                              SDL_WINDOWPOS_CENTERED_DISPLAY(SDL_GetDisplayForWindow(g_window)));
    }
    if (hidden) SDL_HideWindow(g_window);
    CacheClientSize();
    // What was asked for, and what the window reports right after asking. On Wayland a
    // size change lands through the compositor's configure, so the drawable here can
    // still be the old size: the SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED log below and the
    // backend's "swapchain %ux%u (window drawable ...)" line are the settled answer.
    Mode px = OutputPixels();
    LOGI("display: %s, settings %ux%u, output %ux%u (%ux%u pixels), fullscreen mode set %d, window drawable now %ux%u",
         mode_name, s.width, s.height, out.width, out.height, px.width, px.height, int(mode_set),
         g_client_w.load(std::memory_order_relaxed), g_client_h.load(std::memory_order_relaxed));
}

struct OpenRequest {
    bool apply;
    SDL_Semaphore* done;
};

void DoOpenGameWindow(bool apply) {
    CloseSplash();
    if (apply) ApplyNow();
    if (g_window) { SDL_ShowWindow(g_window); SDL_RaiseWindow(g_window); }
}

// The Vulkan backend owns the device; once its Init has run (on a guest
// thread), finish the ImGui Vulkan backend on this thread under UiLock.
static std::atomic<bool> g_imgui_sdl{false};

void TryInitImGuiVulkan() {
    if (ActiveRenderer() != Renderer::Vulkan) return;  // Direct3D 12 sets up its own ImGui renderer in Init
    if (g_imgui_vulkan.load(std::memory_order_relaxed) || !ImGui::GetCurrentContext()) return;
    const gpu::VulkanHandles& h = gpu::GetVulkanHandles();
    if (h.device == VK_NULL_HANDLE || h.renderPass == VK_NULL_HANDLE) return;
    if (h.imageCount < 2) return;  // headless: no swapchain images, no ImGui

    std::lock_guard lock(UiLock());
    if (g_imgui_vulkan.load(std::memory_order_relaxed)) return;
    ImGui_ImplVulkan_InitInfo info{};
    info.Instance = h.instance;
    info.PhysicalDevice = h.physicalDevice;
    info.Device = h.device;
    info.QueueFamily = h.graphicsQueueFamily;
    info.Queue = h.graphicsQueue;
    info.PipelineCache = h.pipelineCache;
    info.DescriptorPool = h.descriptorPool;
    info.RenderPass = h.renderPass;
    info.Subpass = 0;
    info.MinImageCount = h.minImageCount;
    info.ImageCount = h.imageCount;
    info.MSAASamples = h.msaaSamples;
    info.UseDynamicRendering = false;
    ImGui_ImplVulkan_Init(&info);
    g_imgui_vulkan.store(true, std::memory_order_relaxed);
    LOGI("imgui: Vulkan backend ready (%u images)", h.imageCount);
}

// Why there is no HDR: the Vulkan renderer has no HDR swap chain (Direct3D 12 reports its own state).
const char* NoHdrWhy() {
#if defined(_WIN32)
    return "HDR needs the Direct3D 12 renderer";
#else
    return "HDR is not available on Linux";
#endif
}

#if defined(_WIN32)
// The renderer for this run, settled before the window is made: the setting, or XBE_RENDERER=vulkan|d3d12
// (a per-run override of the setting, for tests), then Vulkan when Direct3D 12 cannot run here.
void ChooseRenderer(bool headless) {
    Renderer want = Get().renderer == "d3d12" ? Renderer::D3D12 : Renderer::Vulkan;
    const char* from = "settings";
    const char* asked = Get().renderer.c_str();
    if (const char* e = std::getenv("XBE_RENDERER"); e && *e) {
        if (std::strcmp(e, "vulkan") == 0 || std::strcmp(e, "d3d12") == 0) {
            want = std::strcmp(e, "d3d12") == 0 ? Renderer::D3D12 : Renderer::Vulkan;
            from = "XBE_RENDERER";
            asked = e;
        } else {
            LOGW("renderer: XBE_RENDERER=%s is not vulkan or d3d12; ignored", e);
        }
    }
    if (want == Renderer::D3D12 && headless) {
        LOGW("renderer: d3d12 has no headless mode; using vulkan");
        want = Renderer::Vulkan;
    } else if (want == Renderer::D3D12 && !gpu::D3D12Available()) {
        LOGW("renderer: d3d12 failed to start (no Direct3D 12 device); falling back to vulkan");
        want = Renderer::Vulkan;
    }
    SetActiveRenderer(want);
    LOGR("renderer: %s (asked for %s in %s)", RendererName(want), asked, from);
}
#endif

bool HandleEvent(const SDL_Event& e) {  // window thread; true: quit
    // ImGui first, under the same lock the renderer builds its frame with,
    // as ImGui_ImplWin32_WndProcHandler is in main.cpp's WndProc.
    if (ImGui::GetCurrentContext() && g_imgui_sdl.load(std::memory_order_relaxed)) {
        std::lock_guard lock(UiLock());
        ImGui_ImplSDL3_ProcessEvent(&e);
    }
    // GameInfo::message is a Win32-message hook; there are no window
    // messages to offer it here, and games leave it null off Windows.
    if (e.type == g_apply_event) {
        ApplyNow();
        return false;
    }
    if (e.type == g_open_event) {
        auto* req = static_cast<OpenRequest*>(e.user.data1);
        DoOpenGameWindow(req->apply);
        SDL_SignalSemaphore(req->done);
        return false;
    }
    if (e.type == SDL_EVENT_GAMEPAD_ADDED || e.type == SDL_EVENT_GAMEPAD_REMOVED || e.type == SDL_EVENT_JOYSTICK_ADDED) {
        input::OnDeviceEvent(e.type, e.gdevice.which);  // gdevice and jdevice share their layout
        return false;
    }
    if (e.type == SDL_EVENT_QUIT) return true;
    if (e.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && g_window && e.window.windowID == SDL_GetWindowID(g_window))
        return !(app::close_requested && app::close_requested());  // the game's confirm, where it has one
    // Pixel size / display scale changes refresh the cached drawable size; the
    // Vulkan backend polls it (platform::ClientSize) in ResizeSwapIfNeeded and
    // recreates the swapchain at the new size - on Wayland the swapchain
    // extent is the window size, so this event is what drives fullscreen.
    if (e.type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || e.type == SDL_EVENT_WINDOW_RESIZED ||
        e.type == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED) {
        uint32_t was_w = g_client_w.load(std::memory_order_relaxed), was_h = g_client_h.load(std::memory_order_relaxed);
        CacheClientSize();
        if (g_client_w.load(std::memory_order_relaxed) != was_w || g_client_h.load(std::memory_order_relaxed) != was_h)
            LOGI("display: window drawable now %ux%u", g_client_w.load(std::memory_order_relaxed),
                 g_client_h.load(std::memory_order_relaxed));
    }
    if (e.type == SDL_EVENT_WINDOW_FOCUS_GAINED) g_focus = true;
    if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) g_focus = false;
    if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
        if (e.key.scancode == SDL_SCANCODE_F3) {
            DumpThreads();
        } else if (e.key.key == SDLK_RETURN && (e.key.mod & SDL_KMOD_ALT)) {
            // Alt+Enter: desktop fullscreen and back, without rewriting the
            // saved display mode (the F1 panel owns that setting).
            if (g_window) SDL_SetWindowFullscreen(g_window, (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) == 0);
            CacheClientSize();
        }
        // F1/F2 need no host handling: ImGui has the key from ProcessEvent
        // above and the overlay toggles itself in GameInfo::ui.
    }
    return false;
}

}  // namespace

std::string GameArgument() {
    for (int i = 1; i < g_argc; i++) {
        if (!g_argv[i]) continue;
        if (std::strcmp(g_argv[i], "--game") == 0 && i + 1 < g_argc && g_argv[i + 1]) return g_argv[i + 1];
        if (std::strncmp(g_argv[i], "--game=", 7) == 0) return g_argv[i] + 7;
    }
    return {};
}

std::filesystem::path ExeDir() {
#if defined(_WIN32)
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    return std::filesystem::path(p).parent_path();
#else
    char self[4096] = {};
    ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    if (n <= 0) return std::filesystem::current_path();
    return std::filesystem::path(std::string(self, size_t(n))).parent_path();
#endif
}

int Instance() {
    static const int n = [] {
        auto clamp = [](int v) { return std::max(0, std::min(8, v)); };
        for (int i = 1; i < g_argc; i++) {
            if (!g_argv[i]) continue;
            // D10: the documented forms are "--instance 2" (two argv entries) and
            // "--instance=2"; the old strstr(p + 10) read the empty string / "=2"
            // for both and silently yielded instance 0. The glued "--instance2"
            // that used to be the only working form is still accepted.
            if (std::strcmp(g_argv[i], "--instance") == 0) {
                if (i + 1 < g_argc && g_argv[i + 1]) return clamp(std::atoi(g_argv[i + 1]));
                return 0;
            }
            if (std::strncmp(g_argv[i], "--instance=", 11) == 0) return clamp(std::atoi(g_argv[i] + 11));
            if (std::strncmp(g_argv[i], "--instance", 10) == 0 && g_argv[i][10] >= '0' && g_argv[i][10] <= '9')
                return clamp(std::atoi(g_argv[i] + 10));
        }
        return 0;
    }();
    return n;
}

void* Window() { return g_window; }

void* NativeWindowHandle() {
#if defined(_WIN32)
    if (!g_window) return nullptr;
    return SDL_GetPointerProperty(SDL_GetWindowProperties(g_window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr);
#else
    return g_window;
#endif
}

void UiPlatformNewFrame() { ImGui_ImplSDL3_NewFrame(); }

void RequestQuit() {
    SDL_Event e{};
    e.type = SDL_EVENT_QUIT;
    SDL_PushEvent(&e);
}

namespace {
std::atomic<bool> g_paused{false};
}  // namespace

std::function<bool()> close_requested;

bool Paused() { return g_paused.load(std::memory_order_acquire); }

void SetPaused(bool paused) {
    if (g_paused.exchange(paused, std::memory_order_acq_rel) == paused) return;
    kernel::PauseClock(paused);
    audio::SetPaused(paused);
    input::Withhold(paused);
    LOGR("app: %s", paused ? "paused" : "resumed");
}

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void ApplyDisplay() {
    if (!g_window || !g_apply_event) return;
    SDL_Event e{};
    e.type = g_apply_event;
    SDL_PushEvent(&e);
}

void OpenGameWindow(bool apply) {
    if (!g_window) return;
    if (!g_open_event) {
        DoOpenGameWindow(apply);
        return;
    }
    // SendMessage on Windows: returns once the window is up.
    SDL_Semaphore* done = SDL_CreateSemaphore(0);
    OpenRequest req{apply, done};
    SDL_Event e{};
    e.type = g_open_event;
    e.user.data1 = &req;
    if (!SDL_PushEvent(&e)) {
        DoOpenGameWindow(apply);
        SDL_DestroySemaphore(done);
        return;
    }
    SDL_WaitSemaphore(done);
    SDL_DestroySemaphore(done);
}

void Pace(uint32_t vblanks) {
    using clock = std::chrono::steady_clock;
    static clock::time_point next = clock::now();
    uint32_t cap = Get().fps_cap;
    auto now = clock::now();
    if (!cap) {
        next = now;
        return;
    }
    // XBE_TIME_SCALE: the cap is in game frames; the host period divides by the
    // virtual clock speed so, e.g., cap 60 at scale 2 runs 120 host fps.
    const double scale = kernel::TimeScale();
    // a title presenting every second vblank (D3DRS_PRESENTATIONINTERVAL 2) holds each frame for two periods
    auto period = std::chrono::nanoseconds(uint64_t(1000000000ull * std::max<uint32_t>(vblanks, 1) / (cap * scale)));
    next += period;
    if (next < now - period) next = now;
    while (clock::now() + std::chrono::milliseconds(2) < next) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    while (clock::now() < next) std::this_thread::yield();
}

namespace platform {

NativeWindow NativeHandle() { return g_window; }

SDL_Window* SdlWindow() { return g_window; }

Size ClientSize() { return {g_client_w.load(std::memory_order_relaxed), g_client_h.load(std::memory_order_relaxed)}; }

Size DesktopSize() {
    SDL_DisplayID display = g_window ? SDL_GetDisplayForWindow(g_window) : SDL_GetPrimaryDisplay();
    if (const SDL_DisplayMode* mode = SDL_GetCurrentDisplayMode(display)) return {uint32_t(mode->w), uint32_t(mode->h)};
    return {1280, 720};
}

bool HasFocus() { return g_focus.load(std::memory_order_relaxed); }

bool IsVisible() { return g_window && (SDL_GetWindowFlags(g_window) & SDL_WINDOW_HIDDEN) == 0; }

bool IsMinimized() { return g_window && (SDL_GetWindowFlags(g_window) & SDL_WINDOW_MINIMIZED) != 0; }

void SetVisible(bool visible) {
    if (!g_window) return;
    if (visible) SDL_ShowWindow(g_window);
    else SDL_HideWindow(g_window);
}

void Raise() {
    if (g_window) SDL_RaiseWindow(g_window);
}

void SetCursorVisible(bool visible) {
    if (visible) SDL_ShowCursor();
    else SDL_HideCursor();
}

bool CursorVisible() { return SDL_CursorVisible(); }

HdrInfo QueryHdr() {
    // No HDR swap chain exists in the Vulkan renderer; say so, never pretend.
    return {false, false, 0, NoHdrWhy()};
}

}  // namespace platform

}  // namespace app

int main(int argc, char** argv) {
    app::g_argc = argc;
    app::g_argv = argv;
#if defined(_WIN32)
    SetUnhandledExceptionFilter(app::CrashFilter);
    std::signal(SIGABRT, [](int) { app::CrashFilter(nullptr); });
    timeBeginPeriod(1);  // Pace sleeps in 1 ms steps
#else
    // SA_SIGINFO so CrashHandler receives the fault address (see above); sigaction rather than
    // std::signal, because only the former can ask for it.
    struct sigaction crash{};
    crash.sa_sigaction = &app::CrashHandler;
    crash.sa_flags = SA_SIGINFO;
    for (int sig : {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE}) sigaction(sig, &crash, nullptr);
    // XBE_ALLOW_PTRACE=1 (diagnostic, off by default): let any process of this user attach
    // (eu-stack, gdb, perf with call stacks) under Yama ptrace_scope 1, which otherwise allows
    // only an ancestor. For sampling where the time goes without running as root.
    if (const char* v = std::getenv("XBE_ALLOW_PTRACE"); v && *v == '1')
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
#endif
    // One log a session: a relaunch into another image carries on its predecessor's.
    bool relaunched = app::Relaunched();
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    logx::Init((app::ExeDir() / "logs").string(), log, relaunched);
    app::Load();
    if (app::kGame.init) app::kGame.init();
    if (relaunched && !logx::kVerbose) LOGR("Relaunched: %s", IMAGE_XBE);
    else app::LogSystem();

    if (!relaunched && !app::RunLauncher()) return 0;
    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
#ifdef X86_SPLIT_HOST
    // the recompiled code: built from this game's xbe on the first start, loaded on every start
    if (!app::PrepareGameModule(game, [](int done, int total) {
            std::fprintf(stderr, "\rPreparing the game from your disc: %d/%d", done, total);
            if (done == total) std::fprintf(stderr, "\n");
        }))
        return 1;
#endif

    bool splash = app::OpenSplash(), handover = app::StartHandover();

    if (!SDL_Init(SDL_INIT_VIDEO)) {
        LOGE("sdl: video failed to start: %s", SDL_GetError());
        return 1;
    }
    app::InstallStopWatchdog();  // after SDL_Init, so it chains to SDL's quit handler
    app::g_apply_event = SDL_RegisterEvents(2);
    app::g_open_event = app::g_apply_event + 1;

    // XBE_HEADLESS=1 (with SDL_VIDEODRIVER=dummy): no window, no surface,
    // no swapchain; the backend renders to its offscreen target only.
    // NCAA_HEADLESS is the older name and still works.
    const bool headless = std::getenv("XBE_HEADLESS") != nullptr || std::getenv("NCAA_HEADLESS") != nullptr;
#if defined(_WIN32)
    app::ChooseRenderer(headless);
#else
    LOGR("renderer: vulkan");
#endif
    app::Mode out = app::Output();
    if (!headless) {
        // Direct3D 12 makes its swap chain on the window's HWND; only Vulkan needs SDL's Vulkan window
        SDL_WindowFlags flags = app::ActiveRenderer() == app::Renderer::Vulkan ? SDL_WINDOW_VULKAN : SDL_WindowFlags(0);
        // full-resolution pixels on a scaled display, as the launcher's window already asks for
        flags |= SDL_WINDOW_HIGH_PIXEL_DENSITY;
        if (app::Get().display_mode == app::DisplayMode::Windowed) flags |= SDL_WINDOW_RESIZABLE;
        else if (app::Get().display_mode == app::DisplayMode::Borderless) flags |= SDL_WINDOW_BORDERLESS;
        if (splash || handover) flags |= SDL_WINDOW_HIDDEN;
        std::string title = app::Narrow(app::kGame.title);
        app::g_window = SDL_CreateWindow(title.c_str(), int(std::max(out.width, 1u)), int(std::max(out.height, 1u)), flags);
#if defined(_WIN32)
        // a Vulkan window needs a working Vulkan loader and driver; without one, Direct3D 12 takes a plain window
        if (!app::g_window && (flags & SDL_WINDOW_VULKAN) && gpu::D3D12Available()) {
            LOGW("renderer: vulkan failed to start (window: %s); falling back to d3d12", SDL_GetError());
            app::SetActiveRenderer(app::Renderer::D3D12);
            LOGR("renderer: d3d12 (fallback)");
            flags &= ~SDL_WindowFlags(SDL_WINDOW_VULKAN);
            app::g_window = SDL_CreateWindow(title.c_str(), int(std::max(out.width, 1u)), int(std::max(out.height, 1u)), flags);
        }
#endif
        if (!app::g_window) {
            LOGE("sdl: window failed: %s", SDL_GetError());
            return 1;
        }
        SDL_SetWindowPosition(app::g_window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    }
    app::CacheClientSize();
    app::g_focus = !headless && SDL_GetKeyboardFocus() == app::g_window;
    // Vulkan handshake: the backend owns the instance; SDL names the
    // extensions it needs, the backend creates it, SDL makes the surface.
    // XBE_HEADLESS=1 (with SDL_VIDEODRIVER=dummy): no swapchain, the backend
    // renders to its offscreen target and the frame loop free-runs.
    auto start_vulkan = [&]() -> bool {
        uint32_t ext_count = 0;
        char const* const* exts = nullptr;
        if (!headless) {
            exts = SDL_Vulkan_GetInstanceExtensions(&ext_count);
            if (!exts) {
                LOGE("sdl: no Vulkan instance extensions: %s", SDL_GetError());
                return false;
            }
        }
        gpu::SetVulkanInstanceExtensions(exts, ext_count);
        VkInstance instance = gpu::VulkanInstance();
        if (instance == VK_NULL_HANDLE) return false;
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        if (!headless && !SDL_Vulkan_CreateSurface(app::g_window, instance, nullptr, &surface)) {
            LOGE("vulkan: surface failed: %s", SDL_GetError());
            return false;
        }
        if (headless) LOGI("vulkan: headless (no surface): offscreen present only");
        gpu::SetVulkanSurface(instance, surface);
        return true;
    };
    if (app::ActiveRenderer() == app::Renderer::Vulkan && !start_vulkan()) {
#if defined(_WIN32)
        if (headless || !gpu::D3D12Available()) return 1;
        LOGW("renderer: vulkan failed to start; falling back to d3d12");
        app::SetActiveRenderer(app::Renderer::D3D12);
        LOGR("renderer: d3d12 (fallback)");
#else
        return 1;
#endif
    }
    // HDR: the Vulkan renderer has none, from the start; Direct3D 12 reports its own once it looks at the display.
    if (app::ActiveRenderer() == app::Renderer::Vulkan) app::SetHdr({false, false, 0, app::NoHdrWhy()});

    // The game window's close button is handled below (WINDOW_CLOSE_REQUESTED, which a game may take for its own
    // confirm): SDL must not also queue a quit for the last window closing. A quit from the system still quits.
    SDL_SetHint(SDL_HINT_QUIT_ON_LAST_WINDOW_CLOSE, "0");
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    if (!headless && app::g_window) {
        if (app::ActiveRenderer() == app::Renderer::D3D12) ImGui_ImplSDL3_InitForD3D(app::g_window);
        else ImGui_ImplSDL3_InitForVulkan(app::g_window);
        ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_AutoAll);  // any player's pad drives the panel
        app::g_imgui_sdl.store(true, std::memory_order_relaxed);
    }
    // ImGui_ImplVulkan_Init waits for the backend's device: TryInitImGuiVulkan
    // in the loop below, once gpu::GetVulkanHandles() is valid.

    input::Init(/*host_pumps_events=*/true);  // the loop below alone drains SDL's queue
    if (app::kGame.window) app::kGame.window(app::g_window);
    std::string hdd = app::Instance() > 1 ? "hdd" + std::to_string(app::Instance()) : "hdd";
    if (app::Instance() && app::g_window) SDL_SetWindowTitle(app::g_window, (app::Narrow(app::kGame.title) + " [" + std::to_string(app::Instance()) + "]").c_str());
    // Behind a splash the window stays hidden until the game's first frame;
    // handed over, it is set up hidden.
    if (handover) {
        app::ApplyNow();
    } else if (!splash) {
        app::ApplyNow();
        SDL_ShowWindow(app::g_window);
    }
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, app::Utf8(game.dir), app::Utf8(app::ExeDir() / hdd))) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, app::Narrow(app::kGame.short_title).c_str(),
                                 "The game failed to start, see the log in the logs folder.", app::g_window);
        return 1;
    }

    bool quit = false;
    while (!quit) {
        app::g_loop_at.store(app::MonoNs(), std::memory_order_relaxed);
        SDL_Event e;
        if (SDL_WaitEventTimeout(&e, 16)) {
            if (app::HandleEvent(e)) quit = true;
            while (!quit && SDL_PollEvent(&e))
                if (app::HandleEvent(e)) quit = true;
        }
        app::CacheMouseState();  // D11: sample SDL mouse state here, on the window thread
        app::TryInitImGuiVulkan();
    }
    // No ImGui teardown here: the render thread keeps presenting, and draws the
    // UI under UiLock, until kernel::Shutdown's _Exit below ends the process.
    // Shutting ImGui down from this thread (as an earlier version did, to keep
    // vkDestroyPipeline off in-flight command buffers) freed the context and
    // ImGui's Vulkan objects while the render thread could still be using them,
    // and about one windowed quit in four logged a segfault on the render
    // thread. Nothing destroyed, nothing to race; the OS reclaims it all.
    // The instance and surface belong to the Vulkan backend and die with it
    // in kernel::Shutdown; the window is the process's, exiting with it.
    logx::Flush();
    kernel::Shutdown(0);
}

